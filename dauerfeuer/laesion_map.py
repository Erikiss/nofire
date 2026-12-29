"""Key and query marginals, common-prefix controls and a nonempty KN reference."""

from __future__ import annotations

import numpy as np
import torch

from . import measure
from .entropie_stats import draws, interval
from .nullpunkt_measure import SCALE, SPLIT_ATOL, _replace, _scaled, key_terms
from .nullpunkt_stats import REPS
from .utils import atomic_save_npz, sha256_file

STAGES = ("A1", *SCALE, "dense_0", "sparse_0", "dense_1", "sparse_1")
EARLY_KEYS = 32
CONTROL = dict(stages=list(STAGES), random_keys=EARLY_KEYS, offset="T//2",
               same_queries="T//2 + T//16 through T-1", conditional="queries and keys >= 1",
               baseline="native mean probabilities on even prefixes; CE in bits on odd targets "
                        "vs EOS only, uniform and full context")


def attention_map(native, changed, control=False):
    """[B,H,T,T] -> [B,H,key], [B,H,query], [B,H,query at key zero].

    Compute in float64, one document at a time. A causal mask contributes zero,
    so each column sum divided by T has the same denominator as the grid.
    """
    length = native.size(-1)
    width = min(EARLY_KEYS, length)
    offset = length // 2
    start = offset + length // 16
    rows = []
    for p, q in zip(native, changed, strict=True):
        terms = key_terms(p, q)[0]
        kl = measure.pattern_kl64(p, q)
        if not torch.allclose(terms.sum(-1), kl, rtol=0, atol=SPLIT_ATOL):
            raise ValueError("Key contributions do not reproduce the native KL")
        row = dict(keys=terms.mean(1), query=kl, sink=terms[..., 0].clone(),
                   early=terms[:, width-1:, :width].mean(1))
        if control:
            # Exclude the empty row before softmax. Conditioning is not subtraction.
            rest = measure.pattern_kl64(p[:, 1:, 1:], q[:, 1:, 1:])
            row.update(conditional=rest.mean(1), original_total=kl[:, start:].mean(1),
                       original_sink=terms[:, start:, 0].mean(1),
                       original_middle=terms[:, start:, offset].mean(1))
        rows.append(row)
        del terms
    return {k: torch.stack([r[k] for r in rows]).cpu().numpy() for k in rows[0]}


def shifted(model, ad, grid, block):
    """The very same final queries, with the first half of the input removed."""
    length = block.size(1)
    x = ad.capture_x(model, block[:, length // 2:])
    v = ad.native_v(x)
    p = ad.attend_native(x)["logp"]
    start = length // 16
    rows = {}
    for stage in ("0", "1"):
        q = _replace(ad, grid.a2, grid.masks, _scaled(grid.means, stage), x, v)["logp"]
        data = attention_map(p, q)
        rows[stage] = {f"shifted_{name}": data[field][..., start:].mean(-1)
                       for field, name in (("query", "total"), ("sink", "sink"))}
    return {k: rows["1"][k] - rows["0"][k] for k in rows["0"]}


class Baseline:
    """Fit a single probability vector using only even, nonempty, unlesioned contexts."""

    def __init__(self):
        self.mass = None
        self.count = 0
        self.losses = []

    def fit(self, logits):
        for document in logits:
            values = document[:-1].double().softmax(-1).sum(0)
            self.mass = values if self.mass is None else self.mass + values
            self.count += len(document) - 1

    def freeze(self, model, ad, eos):
        if self.mass is None or not self.count:
            raise ValueError("Missing even prefixes")
        self.log_marginal = (self.mass / self.count).log()
        ids = torch.tensor([[eos]], device=ad.device)
        self.log_eos = measure.logp64(model(input_ids=ids, use_cache=False).logits[0, 0])

    def score(self, logits, block):
        for row, ids in zip(logits, block, strict=True):
            target = ids[1:]
            native = measure.logp64(row[:-1]).gather(1, target[:, None])
            losses = torch.stack([native.mean(), self.log_eos[target].mean(), self.log_marginal[target].mean()])
            self.losses.append(-losses.cpu().numpy() / np.log(2))

    def summary(self):
        loss = np.array(self.losses)
        if not np.isfinite(loss).all():
            raise ValueError("Invalid reference loss")
        return dict(prefixes=self.count, uniform=float(np.log2(len(self.mass))),
                    **dict(zip(("context", "eos", "marginal"), loss.mean(0).tolist())))


class Atlas:
    """Stream one fold of one seed. Retain float64 for inference, float32 for map display."""

    def __init__(self, dest, seed, parity, baseline):
        self.path = dest / f"karte_{seed}_{parity}.npz"
        self.parity = parity
        self.baseline = baseline
        self.local = {}
        self.maps = {}
        self.reduced = {}
        self.controls = {}

    def begin(self, model, ad, grid, block, sl, native, size):
        self.local.clear()
        self.size = size
        self.sl = sl
        if self.baseline is not None:
            if self.parity:
                self.baseline.score(native["logits"], block)
            else:
                self.baseline.fit(native["logits"])
        if self.parity:
            for key, values in shifted(model, ad, grid, block).items():
                self.controls.setdefault(key, []).append(values)

    def capture(self, stage, native, changed):
        row = attention_map(native, changed, self.parity and stage in ("0", "1"))
        if stage == "A2":
            self.local["A2"] = row
        else:
            data = {k: row[k] - self.local["A2"][k] for k in ("keys", "early", "query", "sink")}
            record = self.reduced.setdefault(stage, {"keys": [], "early": []})
            for field in record:
                record[field].append(data[field].mean(1))
            for field in ("keys", "query", "sink"):
                name = stage + "_" + field
                if name not in self.maps:
                    self.maps[name] = np.empty((self.size, *data[field].shape[1:]), np.float32)
                self.maps[name][self.sl] = data[field]
        if stage == "0":
            self.local["0"] = row
        if self.parity and stage == "1":
            for key in ("original_middle", "original_sink", "original_total", "conditional"):
                self.controls.setdefault(key, []).append(row[key] - self.local["0"][key])
        sink = row["keys"][..., 0]
        return np.stack([sink, row["keys"][..., 1:].sum(-1), row["query"].mean(-1)], axis=-1)

    def finish(self, documents):
        reduced = {}
        for stage in STAGES:
            kn = documents[stage]["kn"] - documents["A2"]["kn"]
            self.maps[stage + "_kn"] = kn
            reduced[stage] = {k: np.concatenate(x) for k, x in self.reduced[stage].items()}
            reduced[stage]["kn"] = kn[:, :-1]
        if not all(np.isfinite(v).all() for v in self.maps.values()):
            raise ValueError("Non-finite lesion map")
        atomic_save_npz(self.path, **self.maps)
        self.maps.clear()
        controls = {k: np.concatenate(x).mean(1) for k, x in self.controls.items()}
        return reduced, controls, {self.path.name: sha256_file(self.path)}


def summarize_controls(rows):
    controls = {k: np.mean([r[k] for r in rows], axis=0) for k in rows[0]}
    controls["sink_change"] = controls["shifted_sink"] - controls["original_sink"]
    controls["same_key_change"] = controls["shifted_sink"] - controls["original_middle"]
    weights = draws(len(controls["conditional"]), REPS, 0)
    return {k: interval(weights @ x) for k, x in controls.items()}
