"""GPU handoff. One offline command, one exclusive output directory, window zero only."""

from __future__ import annotations

import argparse
import fcntl
import gc
import json
from pathlib import Path
import time

import numpy as np
import torch

from . import communities_llama as llama
from . import gegenereignis_dense as dense
from .communities import versions
from .communities_io import MANIFEST, RELEASE, release
from .communities_model import REVISION, snapshot
from .gegenereignis_cpu import ledger
from .gegenereignis_llama import Communities, absence
from .gegenereignis_run import Reader
from .gegenereignis_stats import SEED, summarize
from .gegenereignis_tokens import Vocab, align_targets, choose
from .precision import measurement_mode
from .utils import atomic_save_npz, log, sha256_file, write_json


class Control:
    """Re-encode complete text, including unchanged bytes after the tested suffix."""

    def __init__(self, tokenizer, vocab, ids):
        from .gegenereignis_audit import reencode

        self.ids = list(map(int, ids))
        self.restore = lambda seq: reencode(tokenizer, vocab, seq)
        self.reference = self.restore(self.ids)
        # A right-edge mismatch may not change the intervention or the C observations.
        if self.reference[:-3] != self.ids[:len(self.reference[:-3])] or self.reference[:640] != self.ids[:640]:
            raise ValueError("Noncanonical input before the window edge")
        self.cuts = []
        self.resets = 0

    def word(self, target, variants):
        i = target.start
        before, after = self.ids[:i], self.ids[i + target.width:]
        for j, (whole, split) in enumerate(zip(variants[::2], variants[1::2])):
            original = before + list(whole) + after
            phantom = before + list(split) + after
            expected = self.reference if not j else self.restore(original)
            canonical = before + list(whole) + self.reference[i + target.width:]
            if expected != canonical or self.restore(phantom) != expected:
                raise ValueError("Failed word round trip")
            self.cuts.append(dict(row=i, kind=target.kind, replacement=bool(j), whole=whole, split=split))

    def stack(self, paths):
        for i, seq, _ in paths:
            if self.restore(self.ids[:i] + list(seq) + self.ids[640:]) != self.reference:
                raise ValueError("Failed stack reset")
            self.resets += 1


def _collect(dest, name, reader, tokenizer, source, docs, record):
    rows, tops, risks, favorites, controls = [], [], [], [], []
    previous = {(item["model"], item["doc"]): item["sha256"] for item in record.get("messung")}
    for index, original in enumerate(docs):
        path = dest / name / f"{index:03d}.npz"
        if (name, index) in previous:
            if previous[name, index] != sha256_file(path):
                raise ValueError(f"Changed result {path}")
            with np.load(path, allow_pickle=False) as f:
                row = dict(f)
        else:
            candidates = list(source.targets(original))
            targets = choose(candidates, SEED + index)
            ids = original
            if reader.groups:
                ids, _ = llama.encode_window(tokenizer, source.raw(original))
                targets = align_targets(targets, source, original, reader.vocab, ids)
                candidates = align_targets(candidates, source, original, reader.vocab, ids)
            control = Control(tokenizer, reader.vocab, ids)
            row, attribution = reader.document(ids, targets, candidates, control)
            if attribution is not None:
                top, mass = attribution
                row.update(top=top, risk=mass[:, 1] + mass[:, 2], favorite=mass[:, 4].astype(bool))

            row["controls"] = np.array(json.dumps(dict(cuts=control.cuts, resets=control.resets,
                                                       edge=control.ids != control.reference)))
            atomic_save_npz(path, **row)
            record.append("messung", model=name, doc=index, sha256=sha256_file(path))

        controls.append(json.loads(str(row.pop("controls"))))
        if reader.groups:
            tops.append(row.pop("top"))
            risks.append(row.pop("risk"))
            favorites.append(row.pop("favorite"))
        rows.append(row)
        if (index + 1) % 10 == 0:
            log(f"{name} {index + 1}/{len(docs)}")
    summary, traces = summarize(rows)
    atomic_save_npz(dest / name / "traces.npz", **traces)
    write_json(dest / name / "controls.json", controls)
    if name == "pythia" and len(rows) >= 64:
        # Direct numerical check of the bfloat16 CPU series with the GPU float32 model.
        matched, _ = summarize(rows[:64])
        write_json(dest / name / "first64.json", matched)
    write_json(dest / name / "summary.json", summary)
    return summary, (tops, risks, favorites)


def run(out, data_root, release_path, dest, model_path=None):
    start = time.monotonic()
    record = ledger(dest)
    rows, detail, _ = release(release_path)
    folder, hashes = snapshot(model_path)
    settings = dict(versions=versions(), release=RELEASE, manifest=sha256_file(MANIFEST),
                    llama_revision=REVISION, llama_files=hashes, seed=SEED,
                    code={p.name: sha256_file(p) for p in Path(__file__).parent.glob("gegenereignis*.py")})
    check_dest = dest / "restart" if record.get("inputs") else dest
    pythia, tokenizer, docs, dense_reader, check = dense.prepare(out, data_root, check_dest)
    model, ll_tokenizer = llama.load_model(folder)
    kat = llama.known_answer(model, ll_tokenizer, detail)
    settings["pythia"] = {key: check[key] for key in ("hashes", "weights_sha256", "summary_sha256")}
    settings = json.loads(json.dumps(settings))  # Normalize integer seed keys across restarts.
    if record.get("inputs") and record.get("inputs") != [settings]:
        raise ValueError("Cannot resume with different inputs or code")
    if not record.get("inputs"):
        record.append("inputs", **settings)
    record.append("checks", llama=kat, pythia=sha256_file(check_dest / "pythia_checks.json"))
    source = Vocab.from_tokenizer(tokenizer)
    with measurement_mode():
        p, _ = _collect(dest, "pythia", Reader(pythia, source, dense=dense_reader),
                        tokenizer, source, docs, record)
    del pythia, dense_reader
    gc.collect()
    torch.cuda.empty_cache()
    groups = Communities(rows)
    ll, tables = _collect(dest, "llama", Reader(model, Vocab.from_tokenizer(ll_tokenizer), groups=groups),
                          ll_tokenizer, source, docs, record)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    a = absence(groups, *tables)
    result = dict(exploratory=True, offset=0, A=a, pythia=p, llama=ll, known_answer=kat,
                  elapsed_seconds=time.monotonic() - start, peak_gpu_bytes=torch.cuda.max_memory_allocated())
    write_json(dest / "summary.json", result)
    record.append("summary", sha256=sha256_file(dest / "summary.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "data-root", "release"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--model", type=Path, help="Local pinned Llama snapshot instead of HF cache")
    args = parser.parse_args()
    dest = args.out / "explorativ" / "communities" / "gegenereignis"
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.out, args.data_root, args.release, dest, args.model)


if __name__ == "__main__":
    main()
