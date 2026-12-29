"""Explore V5/V6 on the local Nullpunkt grid. Run with --out OUT --data-root DATA."""

from __future__ import annotations

import argparse
from dataclasses import replace
from functools import partial
from pathlib import Path
import time

import numpy as np
import torch

from . import laesion_coordinates, laesion_map, laesion_rules, precision
from . import nullpunkt as np0, nullpunkt_laesion_measure as lm, nullpunkt_tasks as tasks
from .adapters import make_adapter
from .communities_io import Ledger
from .config import load_config
from .entropie import CONFIG, _documents, _head_classes
from .entropie_stats import MIN_DOCUMENTS, MIN_SWITCHES
from .evaluate import _check_weights
from .neurons import load_folded
from .nullpunkt_grid import load_seed
from .nullpunkt_laesion_report import render
from .nullpunkt_laesion_stats import PREDICTIONS, REPS, RULES, analyze
from .nullpunkt_lexicon import SETTINGS
from .nullpunkt_measure import GRID_ATOL, SCALE, SPLIT_ATOL, reproduce
from .paths import RunPaths
from .session import config_sha
from .train import _weights_metadata
from .utils import atomic_save_npz, atomic_write_text, log, pick_device, provenance, sha256_file, write_json

# Fixed after the native CPU capability screen, before any A2 or lesion scores.
ELIGIBLE = ("copy", "base64_copy", "fon_copy", "upper", "switch", "stay")
BATTERY_SHA = "08f9e2c9984ae0aa5c0be75528050cc3d9c02d673b5ae86622d260b004ee4353"
LANGUAGE_MIN = 21
DEST = Path("explorativ/communities/nullpunkt_laesion")


def _tokenizer(cfg):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(cfg.model.name, revision=cfg.model.revision, local_files_only=True)


def _a1(paths, cfg, seed, device, geometry):
    file = paths.weights(seed, "A1")
    arm, meta = load_folded(str(file), device)
    _check_weights(arm, cfg.arm("A1"), geometry)
    ref = _weights_metadata(paths.weights(seed, "A2"))
    if (meta.get("arm") != "A1" or any(meta.get(k) != ref.get(k) for k in (
            "experiment", "seed", "config_sha256", "pool_sha256", "settings_sha256", "student_format"))
            or any(t.dtype != torch.float32 for t in arm.state().values())):
        raise ValueError(f"{file}: A1 incompatible with A2")
    return arm, sha256_file(file)


def _load_grid(cfg, paths, data_root, device, model, ledger, plan):
    docs, digest = _documents(cfg, paths, data_root)
    ids = torch.from_numpy(docs[:, :cfg.data.seq_len].astype(np.int64))
    classes, head_hash = _head_classes(cfg, paths.out_root)
    ad = make_adapter(model, cfg.model.layer).to(device)
    if len(classes) != ad.geometry.n_q_heads or any(
            [i for i, x in enumerate(classes) if x == c] != idx for c, idx in np0.HEADS.items()):
        raise ValueError("Inconsistent head classes")
    grids, caps, hashes = {}, {}, {}
    for seed in cfg.seeds:
        s = str(seed)
        grids[s] = load_seed(paths, cfg, seed, device, ad.geometry, digest)
        caps[s], a1_hash = _a1(paths, cfg, seed, device, ad.geometry)
        hashes[s] = dict(grids[s].hashes, A1=a1_hash)
    sizes = [[int(g.masks[k].sum()) for k in ("q", "k")] for g in grids.values()]
    if sizes != np0.DENSE_COUNTS:
        raise ValueError("Unexpected dense masks")
    inputs = dict(heads_sha256=head_hash, head_classes=classes, eval_docs_sha256=digest,
                  dense_counts=sizes, grid=hashes, documents=len(ids), length=ids.shape[1])
    ledger.append("eingaben", **inputs)
    check = ad.self_check(model, ids[:2].to(device))
    checks, baselines = {}, {}
    for s, grid in grids.items():
        log(f"Seed {s}: reproducing primary/both")
        checks[s], baselines[s] = reproduce(model, ad, ids, grid, plan["batch"])
    ledger.append("messung_abgleich", adapter=check, checks=checks)
    np0.check_reference(checks)
    ledger.append("abgleich_bestanden")
    return docs, ids, ad, grids, caps, inputs, checks, baselines


def _free(rows, model, ad, grid, a1, stage, tokenizer, batch):
    forward = partial(lm.greedy_forward, model, ad, grid, a1, stage)
    return tasks.generate(rows, tokenizer, forward, next(model.parameters()).device, batch)


def _select(items, tokenizer, model, device, batch, ad=None, grids=None):
    log("Testing native and available intact A2 baselines on screening items only")
    replacements = None if grids is None else partial(lm.intact_outputs, model, ad, grids)
    screen = tasks.screen(items, model, device, batch, replacements)
    for task, result in screen.items():
        threshold = LANGUAGE_MIN if task in tasks.LANGUAGE_TASKS else tasks.MIN_EXACT
        result.update(minimum=threshold, keep=task in ELIGIBLE and min(result["hits"].values()) >= threshold)
    free = {}
    for task, label in zip(tasks.LANGUAGE_TASKS, ("de", "en")):
        if task not in screen or not screen[task]["keep"]:
            continue
        hits = {}
        for key, grid in [("native", None), *(grids or {}).items()]:
            stage = "native" if grid is None else "A2"
            labels = _free(items[task][:tasks.N], model, ad, grid, None, stage, tokenizer, batch)
            hits[key] = int((labels == label).sum())
        free[task] = dict(hits=hits, keep=min(hits.values()) >= LANGUAGE_MIN, target=label)
    return dict(tasks=screen, free=free)


def _documents_by_fold(model, ad, grids, caps, ids, baselines, batch, masks, coords, eos, ledger):
    baseline = laesion_map.Baseline()
    files = {}
    selected = None
    for parity in (0, 1):
        fold = slice(parity, None, 2)
        regions, controls, rows, audits = [], [], {}, {}
        for seed, grid in grids.items():
            log(f"Seed {seed}: lesion maps on fold {parity}")
            atlas = laesion_map.Atlas(ledger.dest, seed, parity, baseline if seed == "0" else None)
            ref = {k: v[fold] for k, v in baselines[seed].items()}
            part = replace(grid, ka=grid.ka[:, fold], kn=grid.kn[:, fold])
            doc, delta, dose = lm.measure_documents(model, ad, part, caps[seed], ids[fold], batch, ref, atlas)
            features, checks, hashes = atlas.finish(doc)
            regions.append(features)
            controls.append(checks)
            files.update(hashes)
            rows[seed] = dict(documents=doc, delta=delta)
            audits[seed] = {"documents": dose}
        if parity == 0:
            selected = laesion_rules.evaluate(regions, masks, coords)
            baseline.freeze(model, ad, eos)
            ledger.append("regelauswahl", selected=selected, maps=dict(files), prefixes=baseline.count)
    rules = laesion_rules.evaluate(regions, masks, coords, selected)
    details = dict(rules=rules, controls=laesion_map.summarize_controls(controls), baseline=baseline.summary())
    return rows, audits, files, details


def _tasks(items, tokenizer, model, ad, grids, caps, selection, batch, rows, audits):
    for seed, grid in grids.items():
        a1 = caps[seed]
        panel, free = {}, {}
        for task, info in selection["tasks"].items():
            if not info["keep"]:
                continue
            log(f"Seed {seed}: {task}")
            panel[task], audits[seed][task] = lm.measure_task(model, ad, grid, a1, items[task], batch)
            if selection["free"].get(task, {}).get("keep"):
                free[task] = {}
                for stage in ("native", "A2", "A1", "0", "1"):
                    labels = _free(items[task][tasks.N:], model, ad, grid, a1, stage, tokenizer, batch)
                    free[task][stage] = {k: (labels == k).astype(float) for k in ("en", "de", "mixed", "unknown")}
        rows[seed].update(tasks=panel, free=free)


def _run(cfg, paths, data_root, device, ledger, plan):
    if config_sha(cfg) != np0.CONFIG_SHA or list(cfg.seeds) != [0, 1, 2]:
        raise ValueError("Expected the unmodified main grid from docs/befund.md")
    tokenizer = _tokenizer(cfg)
    items = tasks.battery(tokenizer)
    if tasks.battery_hash(items) != BATTERY_SHA:
        raise ValueError("Tokenized probes differ from the CPU screen")
    model = np0._model(cfg, device)
    with precision.measurement_mode():
        if plan["screen_only"]:
            selection = _select(items, tokenizer, model, device, plan["batch"])
            ledger.append("grundleistung", **selection)
            return dict(selection=selection)
        docs, ids, ad, grids, caps, inputs, checks, baselines = _load_grid(
            cfg, paths, data_root, device, model, ledger, plan)
        masks, matching, coords = laesion_coordinates.coordinates(tokenizer, docs, ids.shape[1])
        file = ledger.dest / "koordinaten.npz"
        atomic_save_npz(file, **masks, **coords, head_class=np.array(inputs["head_classes"]),
                        target_positions=np.arange(1, ids.shape[1]), key_positions=np.arange(ids.shape[1]))
        inputs = dict(inputs, coordinate_sha256=sha256_file(file))
        selection = _select(items, tokenizer, model, device, plan["batch"], ad, grids)
        ledger.append("grundleistung", **selection, matching=matching, coordinates=inputs["coordinate_sha256"])
        rows, audits, files, details = _documents_by_fold(
            model, ad, grids, caps, ids, baselines, plan["batch"], masks, coords, tokenizer.eos_token_id, ledger)
        _tasks(items, tokenizer, model, ad, grids, caps, selection, plan["batch"], rows, audits)
    files[file.name] = inputs["coordinate_sha256"]
    profiles = {**masks, **{k: a for k, a in coords.items() if a.dtype == bool}}
    results = analyze(rows, inputs["head_classes"], {k: m[1::2] for k, m in profiles.items()}, plan["bootstrap_seed"])
    return dict(inputs=inputs, checks=checks, selection=selection, matching=matching, dose=audits,
                results=results, files=files, **details)


def run(out, data_root=None, screen_only=False):
    start = time.monotonic()
    cfg = load_config(CONFIG)
    paths = RunPaths.make(out, cfg.name)
    dest = paths.out_root / DEST
    if screen_only:
        dest /= "cpu"
    dest.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(dest)
    device = torch.device("cpu") if screen_only else pick_device()
    plan = dict(predictions=PREDICTIONS, rules=RULES, model=cfg.model.name, revision=cfg.model.revision,
                layer=cfg.model.layer, config_sha256=np0.CONFIG_SHA, seeds=list(cfg.seeds), offset=0,
                reference=np0.REFERENCE, atol=np0.ATOL, grid_atol=GRID_ATOL, split_atol=SPLIT_ATOL,
                scale=SCALE, alpha=lm.ALPHA, match=list(lm.MATCH), norm_atol=lm.NORM_ATOL,
                norm_rtol=lm.NORM_RTOL, dose="min(norm(dense - lambda * mean), norm(non_dense)) per vector",
                tasks=list(tasks.TASKS), eligible=list(ELIGIBLE), battery_sha256=BATTERY_SHA, n=tasks.N,
                min_exact=tasks.MIN_EXACT, min_language=LANGUAGE_MIN, steps=tasks.STEPS, markers=tasks.LANGUAGE,
                symbolic=laesion_rules.PLAN, coordinates=laesion_coordinates.SETTINGS,
                controls=laesion_map.CONTROL, lexical=SETTINGS, min_docs=MIN_DOCUMENTS, min_tokens=MIN_SWITCHES,
                bootstrap_seed=cfg.eval.bootstrap_seed, reps=REPS, batch=cfg.eval.batch_docs,
                screen_only=screen_only, device=str(device), provenance=provenance())
    ledger.append("vorhersagen", **plan)
    digest = ledger.head
    summary, report = dest / "summary.json", dest / "bericht.md"
    try:
        summary.unlink(missing_ok=True)
        report.unlink(missing_ok=True)
        figure = dest / "laesion.png"
        figure.unlink(missing_ok=True)
        result = _run(cfg, paths, data_root, device, ledger, plan)
        if not screen_only:
            from .laesion_report import plot
            plot(figure, result)
            result["files"][figure.name] = sha256_file(figure)
        result.update(exploratory=True, plan=plan, plan_sha256=digest, elapsed_seconds=time.monotonic() - start,
                      peak_cuda_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None)
        text = render(result)
        write_json(summary, result)
        atomic_write_text(report, text)
        ledger.append("abschluss", plan_sha256=digest, summary_sha256=sha256_file(summary),
                      report_sha256=sha256_file(report), files=result.get("files", {}))
    except Exception as exc:
        ledger.append("abbruch", plan_sha256=digest, error=type(exc).__name__)
        raise
    log(f"Done: {report}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--screen-only", action="store_true", help="Repeat only the native CPU capability check")
    args = parser.parse_args()
    if not args.screen_only and args.data_root is None:
        parser.error("--data-root is required for the grid")
    run(args.out, args.data_root, args.screen_only)


if __name__ == "__main__":
    main()
