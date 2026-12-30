"""Native preview of foreign fractions, entropy and accounts. CPU only, no A2."""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
import time

import numpy as np
import torch

from .adapters import make_adapter
from .entstehung_block import Table, book, calibration, donors, estimates, native
from .entstehung_io import CHECKPOINTS, LAYER, destination, documents, ledger, load, snapshot
from .entstehung_prefix import MODES, prefix
from .gegenereignis_tokens import Vocab, WINDOW_SHA
from .measure import entropy_from_logits
from .precision import measurement_mode
from .utils import atomic_save_npz, sha256_file, write_json


class Attention:
    """Float64 log-softmax KL. Cache P and sum P log P for all comparisons.

    Blocks of queries omit keys to the right of the last query. A finite
    sentinel avoids 0 * -inf in the inner product (exp(-1e30) is exactly 0).
    """

    def __init__(self, adapter, y):
        self.ad = adapter
        self.n = y.shape[0] * y.shape[1] * y.shape[3]
        self.prob = []
        self.plogp = torch.zeros((), dtype=torch.float64)
        for lp in self.log_patterns(y):
            p = lp.exp()
            self.prob.append(p)
            self.plogp += torch.dot(p, lp)
        length = y.shape[1]
        self.uniform = float(self.plogp / self.n) + np.log(np.arange(1, length + 1)).mean()

    def log_patterns(self, y):
        q, k = y.unbind(-3)
        q, k = self.ad.rope(q).transpose(1, 2), self.ad.rope(k).transpose(1, 2)
        for start in range(0, y.shape[1], 128):
            stop = min(y.shape[1], start + 128)
            scores = (q[:, :, start:stop] @ k[:, :, :stop].transpose(-1, -2)) * self.ad.geometry.scaling
            future = torch.arange(stop)[None, :] > torch.arange(start, stop)[:, None]
            scores.masked_fill_(future, -1e30)
            yield scores.double().log_softmax(-1).flatten()

    def __call__(self, y):
        entropy = sum(torch.dot(p, lp) for p, lp in zip(self.prob, self.log_patterns(y)))
        return float((self.plogp - entropy) / self.n)


def evaluate(model, ids, fit, vocab, layer=LAYER):
    adapter = make_adapter(model, layer)
    table = Table(fit)
    for index, tokens in enumerate(fit.split(1)):
        table.add(tokens, native(adapter, prefix(model, tokens, layer=layer)))
        if index % 16 == 0:
            print("fit", index, flush=True)
    table.finish()
    ys, rows = [], []
    for i, tokens in enumerate(ids.split(1)):
        record = adapter.capture_native(model, tokens)
        y = native(adapter, record["x"])
        ys.append(y)
        logits = record["logits"][0]
        doc = tokens[0].tolist()
        mass = book(logits, doc, vocab.book(doc))
        h = sum(float(entropy_from_logits(x).sum()) for x in logits.split(128)) / len(doc)
        rows.append(dict(entropy=h, accounts=mass))
        del logits, record
        if i % 8 == 0:
            print("native", i, flush=True)
    outputs = torch.cat(ys)
    del ys
    # With attention only to self, the normalized state depends on the ID
    # alone. Evaluate each distinct ID once, keeping the original mask.
    distinct, inverse = ids.unique(return_inverse=True)
    lookup = torch.cat([native(adapter, prefix(model, group[None], "self", layer=layer))[0]
                        for group in distinct.split(ids.shape[1])])
    for i, tokens in enumerate(ids.split(1)):
        y = outputs[i:i + 1]
        attention = Attention(adapter, y)
        value, eligible = table.lookup(tokens, y)
        rows[i].update(uniform=attention.uniform, all=attention(y), table=attention(value),
                       coverage=float(eligible.float().mean()), self=attention(lookup[inverse[i:i + 1]]))
        for mode in ("no_zero", "zero_self"):
            changed = prefix(model, tokens, mode, layer=layer)
            rows[i][mode] = attention(native(adapter, changed))
        for key, value in calibration(y, table, eligible, donors(outputs, i)):
            rows[i][key] = attention(value)
        if i % 4 == 0:
            print("KA", i, flush=True)
    data = {key: np.asarray([r[key] for r in rows]) for key in rows[0]}
    if not all(np.isfinite(a).all() for a in data.values()) or np.max(np.abs(data["all"])) > 1e-10:
        raise ValueError("Invalid native measurement")
    return data


def summary(data):
    return dict(**{key: data[key].mean(0) for key in ("entropy", "accounts", "uniform", "coverage")},
                **estimates(data, MODES))


def run(out, data_root, models, steps):
    import transformers
    from transformers import AutoTokenizer

    dest = destination(out)
    chain = ledger(dest)
    ids = torch.from_numpy(documents(data_root)).long()
    tokenizer = AutoTokenizer.from_pretrained(models / "143000", local_files_only=True)
    vocab = Vocab.from_tokenizer(tokenizer)
    spec = dict(window0=WINDOW_SHA, docs=64, fit=[64, 199], torch=str(torch.__version__), numpy=np.__version__,
                transformers=transformers.__version__, threads=torch.get_num_threads(), precision="float32",
                code={k: sha256_file(Path(__file__).with_name(f"entstehung_{k}.py"))
                      for k in ("cpu", "io", "block", "prefix", "stats", "models")},
                tokenizer=sha256_file(models / "143000" / "tokenizer.json"))
    if not chain.get("native_plan"):
        chain.append("native_plan", **spec)
    elif chain.get("native_plan") != [spec]:
        raise ValueError("CPU inputs changed")
    done = {r["step"]: r for r in chain.get("native")}
    for step in steps:
        path, raw = dest / f"native_{step}.json", dest / f"native_{step}.npz"
        if step in done:
            if sha256_file(path) != done[step]["sha256"] or sha256_file(raw) != done[step]["raw"]:
                raise ValueError(f"Changed measurement at {step}")
            continue
        start = time.monotonic()
        folder, meta = snapshot(step, models)
        model = load(folder)
        print("step", step, flush=True)
        with measurement_mode():
            data = evaluate(model, ids[:64], ids[64:], vocab)
        write_json(path, dict(step=step, **meta, **summary(data)))
        atomic_save_npz(raw, **data)
        chain.append("native", step=step, **meta, raw=sha256_file(raw), sha256=sha256_file(path),
                     seconds=round(time.monotonic()-start, 2))
        del model
        gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "data-root", "models"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--steps", nargs="+", type=int, choices=CHECKPOINTS, default=list(CHECKPOINTS))
    run(**vars(parser.parse_args()))
