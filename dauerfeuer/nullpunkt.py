"""Exploratory A2 ablation baselines. Run with --out OUT --data-root DATA."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from . import precision
from .adapters import freeze, make_adapter
from .communities_io import Ledger
from .config import load_config
from .entropie import CONFIG, _documents, _head_classes
from .nullpunkt_grid import load_seed
from .nullpunkt_measure import FIT, GRID_ATOL, SCALE, SPLIT_ATOL, fit_even, measure_seed, reproduce
from .nullpunkt_report import render
from .nullpunkt_stats import PREDICTIONS, REPS, RULES, analyze
from .paths import RunPaths
from .session import config_sha
from .utils import atomic_write_text, log, pick_device, provenance, sha256_file, write_json

# docs/befund.md at c0b7164, introduction and section 5. KN is a seed mean.
CONFIG_SHA = "eeab6cee3fe79e4d92dd7f662a06ec28821708cde3eccef35018f7185aa99313"
REFERENCE = {"KA": {"0": [3.72, 3.73, 3.73], "1": [3.91, 3.98, 3.95]},
             "KN": {"0": .215, "1": .10}}
# Allow half a unit of the last printed digit plus the measurement tolerance.
ATOL = {"KA": {"0": .0051, "1": .0051}, "KN": {"0": .0006, "1": .0051}}
# docs/befund.md §1 (E1) and docs/charakterisierung.md (layer 10, heads 0..15).
DENSE_COUNTS = [[158, 136], [161, 137], [163, 143]]
HEADS = {"content": [0, 3, 4, 7, 9], "positional": [1, 5, 10, 11, 14], "mixed": [2, 6, 8, 12, 13, 15]}


def check_reference(checks):
    """Test every published number, keeping the seed order explicit."""
    for metric, stages in REFERENCE.items():
        for stage, ref in stages.items():
            observed = [checks[str(seed)][metric]["damage"][stage] for seed in range(3)]
            if metric == "KN":
                observed = float(np.mean(observed))
            tol = ATOL[metric][stage]
            if not np.allclose(observed, ref, rtol=0, atol=tol):
                raise ValueError(f"docs/befund.md mismatch: {metric} lambda={stage}, "
                                 f"got {observed}, expected {ref} within {tol}")


def _model(cfg, device):
    """The pinned main-grid snapshot is already in the grid machine's HF cache."""
    from transformers import AutoModelForCausalLM

    options = dict(revision=cfg.model.revision, local_files_only=True, use_safetensors=True)
    try:
        try:
            model = AutoModelForCausalLM.from_pretrained(cfg.model.name, dtype=torch.float32, **options)
        except TypeError:  # same compatibility path as adapters.load_model
            model = AutoModelForCausalLM.from_pretrained(cfg.model.name, torch_dtype=torch.float32, **options)
    except OSError as exc:
        raise RuntimeError(f"Need cached {cfg.model.name} at {cfg.model.revision} "
                           "(config.json and model.safetensors)") from exc
    return freeze(model).to(device)


def _run(cfg, paths, data_root, device, ledger, plan, plan_hash):
    start = time.monotonic()
    if config_sha(cfg) != CONFIG_SHA or list(cfg.seeds) != [0, 1, 2]:
        raise ValueError("Expected the unmodified main grid from docs/befund.md")
    docs, digest = _documents(cfg, paths, data_root)
    ids = torch.from_numpy(docs[:, :cfg.data.seq_len].astype(np.int64))
    classes, heads_hash = _head_classes(cfg, paths.out_root)
    model = _model(cfg, device)
    ad = make_adapter(model, cfg.model.layer).to(device)
    if len(classes) != ad.geometry.n_q_heads or any(
            [h for h, c in enumerate(classes) if c == group] != indices for group, indices in HEADS.items()):
        raise ValueError("Missing or inconsistent head classes")
    grids = {str(s): load_seed(paths, cfg, s, device, ad.geometry, digest) for s in cfg.seeds}
    sizes = [[int(g.masks[s].sum()) for s in ("q", "k")] for g in grids.values()]
    if sizes != DENSE_COUNTS:
        raise ValueError(f"A2 masks disagree with docs/befund.md: {sizes}")
    inputs = dict(model=cfg.model.name, revision=cfg.model.revision, layer=cfg.model.layer,
                  experiment=cfg.name, config_sha256=config_sha(cfg), eval_docs_sha256=digest,
                  heads_sha256=heads_hash, head_classes=classes, documents=len(ids), length=ids.shape[1],
                  dense_counts=sizes, grid={s: g.hashes for s, g in grids.items()})
    ledger.append("eingaben", **inputs)
    checks, baselines = {}, {}
    with precision.measurement_mode():
        adapter_check = ad.self_check(model, ids[:2].to(device))
        for s, grid in grids.items():
            log(f"Seed {s}: reproducing the main grid")
            checks[s], baselines[s] = reproduce(model, ad, ids, grid, plan["batch"])
    ledger.append("messung_abgleich", checks=checks, adapter=adapter_check)
    check_reference(checks)
    ledger.append("abgleich_bestanden")
    log("All reproduction checks passed")

    training, measurements = {}, {}
    for seed, grid in grids.items():
        log(f"Seed {seed}: fitting on even rows")
        fits, training[seed] = fit_even(model, ad, ids, grid.a2, grid.masks, grid.means)
        log(f"Seed {seed}: measuring interventions")
        with precision.measurement_mode():
            measurements[seed] = measure_seed(model, ad, ids, grid, classes, fits, baselines[seed], plan["batch"])
    log(f"Bootstrap: {REPS} whole-document draws")
    results = analyze(measurements, cfg.eval.bootstrap_seed)
    return dict(exploratory=True, plan=plan, plan_sha256=plan_hash, inputs=inputs, adapter=adapter_check,
                checks=checks, fits=training, results=results, elapsed_seconds=time.monotonic() - start,
                peak_cuda_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None)


def run(out, data_root):
    cfg = load_config(CONFIG)
    paths = RunPaths.make(out, cfg.name)
    dest = paths.out_root / "explorativ" / "nullpunkt"
    dest.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(dest)
    device = pick_device()
    plan = dict(predictions=PREDICTIONS, rules=RULES, scale=list(SCALE.values()), fit=FIT,
                fit_split="even", test_split="odd", zero_based=True, offset=0,
                bootstrap_seed=cfg.eval.bootstrap_seed, reps=REPS, reference=REFERENCE,
                atol=ATOL, grid_atol=GRID_ATOL, split_atol=SPLIT_ATOL,
                batch=cfg.eval.batch_docs if device.type == "cuda" else 2,
                device=str(device), provenance=provenance())
    # Ledger.append fsyncs the canonical, chained SHA-256 record before any grid inputs are read.
    ledger.append("vorhersagen", **plan)
    plan_hash = ledger.head
    summary, report = dest / "summary.json", dest / "bericht.md"
    report.unlink(missing_ok=True)
    summary.unlink(missing_ok=True)
    try:
        result = _run(cfg, paths, data_root, device, ledger, plan, plan_hash)
        text = render(result)
        write_json(summary, result)
        atomic_write_text(report, text)
        ledger.append("abschluss", plan_sha256=plan_hash, summary_sha256=sha256_file(summary),
                      report_sha256=sha256_file(report))
    except Exception as exc:
        ledger.append("abbruch", plan_sha256=plan_hash, error=type(exc).__name__)
        raise
    log(f"Done: {report}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    args = parser.parse_args()
    run(args.out, args.data_root)


if __name__ == "__main__":
    main()
