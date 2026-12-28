"""Exploratory sequence-token comparison on the frozen Pythia grid.

    python -m dauerfeuer.sequenzen --out OUT --data-root DATA
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np

from .config import load_config
from .entropie import CONFIG, _documents
from .entropie_stats import draws
from .paths import RunPaths
from .pool import MANIFEST_FILE
from .semantik import _pool
from .sequenzen_measure import prepare
from .sequenzen_report import render
from .sequenzen_select import KINDS, LIMIT, MIN_TOKENS, select
from .sequenzen_stats import MIN_AA_TOKENS, analyze
from .utils import atomic_write_text, log, pick_device, provenance, read_json, sha256_file, write_json

MIN_DOCS = 10
BOOTSTRAP_SEED = 0


def _groups(rows, measure_ids, classes, edges, reps):
    """Measure a shared window only once. Suppress unsupported groups before fitting."""
    groups, eligible, unique = {}, {}, {}
    for kind in KINDS:
        candidates = rows[kind]
        # At t=0 there is no native S or prior entropy. A contrast needs both
        # classes of token in the same document after that exclusion.
        paired = [r for r in candidates if not r.masks[kind][1:].all()]
        groups[kind] = dict(documents=len(candidates), paired_documents=len(paired))
        log(f"{kind}: {len(candidates)} selected documents, {len(paired)} paired")
        if len(paired) < MIN_DOCS:
            continue
        eligible[kind] = paired
        for row in paired:
            unique[row.file, row.index] = row
    if not unique:
        return groups

    log(f"Measuring {len(unique)} distinct sequence windows")
    native, seeds = measure_ids(np.stack([r.ids for r in unique.values()]))
    index = {key: i for i, key in enumerate(unique)}
    for kind, selected in eligible.items():
        group = groups[kind]
        idx = [index[r.file, r.index] for r in selected]
        mask = np.stack([r.masks[kind] for r in selected])
        letters = np.stack([r.letters for r in selected]) if kind == "aminosaeure" else None
        group["windows"] = [dict(file=r.file, index=r.index, offset=r.offset, in_train_range=r.in_train_range,
                                 matched_tokens=int(r.masks[kind].sum())) for r in selected]
        group["tokens"] = int(mask[:, 1:].sum())
        group["other_tokens"] = int((~mask[:, 1:]).sum())
        weights = draws(len(idx), reps, BOOTSTRAP_SEED)
        states = {k: a[idx] for k, a in native.items()}
        group["seeds"] = {}
        for seed, arrays in seeds.items():
            log(f"{kind}, seed {seed}: paired document bootstrap")
            fit = analyze(states, {k: a[idx] for k, a in arrays.items()}, classes, mask, edges, weights, letters)
            if (fit["docs"], fit["tokens"], fit["other_tokens"]) != (
                    len(idx), group["tokens"], group["other_tokens"]):
                raise ValueError("Missing predicted tokens in sequence comparison")
            group["seeds"][str(seed)] = fit["outcomes"]
    return groups


def run(cfg, out, data_root=None, device="auto", batch_docs=None, reps=2000):
    """Read the original pool and entropy artifacts. Only write under explorativ/sequenzen."""
    start = time.monotonic()
    paths = RunPaths.make(out, cfg.name)
    dest = paths.out_root / "explorativ" / "sequenzen"
    pool = _pool(cfg, paths, data_root)
    docs, digest = _documents(cfg, paths, pool)
    manifest = read_json(pool / MANIFEST_FILE)
    dev = pick_device(device)
    batch = batch_docs or (cfg.eval.batch_docs if dev.type == "cuda" else min(2, cfg.eval.batch_docs))
    log(f"Exploratory sequence analysis on {dev}, batch {batch}. Checking entropy references")
    tokenizer, measure_ids, check = prepare(cfg, paths, dev, batch, docs, digest)
    result = dict(exploratory=True, experiment=cfg.name, model=cfg.model.name, revision=cfg.model.revision,
                  layer=cfg.model.layer, dataset=cfg.data.dataset, dataset_revision=cfg.data.revision,
                  length=cfg.data.seq_len, position_edges=list(cfg.eval.early_pos_edges), device=dev.type,
                  batch_docs=batch, provenance=provenance(), eval_docs_sha256=digest,
                  manifest_sha256=sha256_file(pool / MANIFEST_FILE), check=check, reps=reps,
                  bootstrap_seed=BOOTSTRAP_SEED, min_docs=MIN_DOCS, min_tokens=MIN_TOKENS,
                  min_aa_tokens=MIN_AA_TOKENS, limit=LIMIT)
    if check["passed"]:
        rows, result["scan"] = select(cfg, tokenizer, manifest)
        result["groups"] = _groups(rows, measure_ids, check["head_classes"], cfg.eval.early_pos_edges, reps)
    result["seconds"] = time.monotonic() - start
    dest.mkdir(parents=True, exist_ok=True)
    write_json(dest / "summary.json", result)
    atomic_write_text(dest / "bericht.md", render(result))
    if not check["passed"]:
        raise RuntimeError("Entropy comparison exceeded tolerances. See explorativ/sequenzen/bericht.md")
    log(f"Exploratory report written to {dest / 'bericht.md'}")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Root of the completed Pythia and entropy runs")
    parser.add_argument("--data-root", type=Path, help="Prepared pool root or pool directory")
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--batch-docs", type=int, help="Documents per model pass")
    parser.add_argument("--reps", type=int, default=2000, help="Document bootstrap replicates")
    args = parser.parse_args(argv)
    if args.reps <= 0 or (args.batch_docs is not None and args.batch_docs <= 0):
        parser.error("--reps and --batch-docs must be positive")
    run(load_config(CONFIG), **vars(args))


if __name__ == "__main__":
    main()
