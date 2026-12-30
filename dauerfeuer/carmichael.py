"""Reproduce V18/V19 on CPU from the repository root."""

from __future__ import annotations

import argparse
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .carmichael_components import FINAL, load, reference
from .carmichael_data import documents
from .carmichael_probe import ablations, failures, reduced_ablations
from .carmichael_stats import SEED, classify
from .gegenereignis_tokens import WINDOW_SHA
from .utils import atomic_save_npz, sha256_file, write_json

LEDGER = "e4358f637de572369a52b0fcc3135926469a9f74"
LEDGER_SHA = "8fffade4897a0f4e7b1311f866d7136bcbb7055d16d855f2af673a3a16aefb41"
DEST = Path("checks/carmichael")


def run(size, dest, cached=None):
    if sha256_file("ledger.md") != LEDGER_SHA:
        raise ValueError("Ledger differs from " + LEDGER)
    docs = documents()
    started = perf_counter()
    model = load(size)
    if cached is None:
        rows = reference(model, docs[:64])
        elapsed = perf_counter() - started
    else:
        with np.load(cached) as f:
            rows = dict(f)
        elapsed = float(rows.pop("seconds"))
    start = perf_counter()
    fit = classify(rows)
    times = dict(reference=elapsed, fit=perf_counter() - start)
    result = dict(A=fit, seconds=times, ledger=LEDGER, seed=SEED, threads=torch.get_num_threads(),
                  window_sha256=WINDOW_SHA, snapshot=FINAL[size],
                  versions={k: version(k) for k in ("numpy", "torch", "transformers", "scikit-learn", "diptest")})

    def save():
        write_json(dest / f"{size}.json", result)
        atomic_save_npz(dest / f"{size}.npz", **rows)
    save()
    print(size, fit, flush=True)
    start = perf_counter()
    result["B"] = ablations(model, docs, rows, Path("data") / f"{size}_progress.json")
    times["B"] = perf_counter() - start
    save()
    start = perf_counter()
    result["C"] = failures(model, size, docs, rows)
    times["C"] = perf_counter() - start
    save()
    start = perf_counter()
    result["supplement"] = reduced_ablations(model, docs, rows, Path("data") / f"{size}_subset.json")
    times["supplement"] = perf_counter() - start
    save()
    print(size, times, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEST)
    parser.add_argument("--model", choices=FINAL)
    parser.add_argument("--plots", action="store_true")
    args = parser.parse_args()
    if args.plots:
        from .carmichael_plot import plot
        plot(args.out)
    else:
        for key in ([args.model] if args.model else FINAL):
            run(key, args.out)
