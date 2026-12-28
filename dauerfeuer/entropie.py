"""Exploratory Pythia analysis, independent of the main grid's decision and output files.

    python -m dauerfeuer.entropie --out OUT --data-root DATA

Reads only the evaluation documents, the frozen LM, head classes and trained grid artifacts.
The model is shared across seeds. Each window is evaluated with its own causal context.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
import torch

from . import evaluate, measure, precision
from .adapters import load_model, make_adapter
from .config import load_config
from .data import check_pool
from .entropie_context import context_effects
from .entropie_measure import native_batch, seed_batch
from .entropie_qwen import qwen_analysis
from .entropie_report import render
from .entropie_script import event_groups, script_events
from .entropie_stats import (BUDGET, MIN_DOCUMENTS, MIN_SWITCHES, PATHS, SIDES, analyze_window,
                             draws, native_states, switch_controls)
from .neurons import load_folded
from .paths import RunPaths
from .pool import EVAL_DOCS_FILE, MANIFEST_FILE
from .session import config_sha, data_tag
from .utils import (atomic_save_npz, atomic_write_text, log, pick_device, provenance, read_json,
                    sha256_file, write_json)

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "pythia410m_core.yaml"


def _documents(cfg, paths, data_root):
    """Use the original manifest checks without opening training or stream files."""
    if data_root is None:
        root = paths.data_root
        if not (root / data_tag(cfg) / MANIFEST_FILE).exists():
            root = paths.out_root / "pools_ohne_training"
    else:
        root = Path(data_root)
    pool = root if (root / MANIFEST_FILE).exists() else root / data_tag(cfg)
    check_pool(cfg, pool)
    manifest = read_json(pool / MANIFEST_FILE)
    file = pool / EVAL_DOCS_FILE
    digest = sha256_file(file)
    if manifest["content_sha256"]["eval_docs"] != digest:
        raise ValueError("eval_docs.npy does not match the manifest")
    docs = np.load(file, allow_pickle=False)
    if (docs.shape != (cfg.data.eval_docs, cfg.data.eval_min_tokens)
            or docs.dtype != np.int32 or docs.min() < 0 or manifest["seq_len"] != cfg.data.seq_len):
        raise ValueError("Incompatible evaluation documents")
    return docs, digest


def _head_classes(cfg, out):
    file = RunPaths.make(out, cfg.design.characterization).characterize_dir / "heads.json"
    rec = read_json(file)
    choice = rec["choice"]
    classes = choice["head_classes"]
    if (rec["model"] != cfg.model.name or rec["revision"] != cfg.model.revision
            or choice["layer"] != cfg.model.layer or not isinstance(classes, list)
            or not set(classes) <= {"content", "mixed", "positional"}):
        raise ValueError("heads.json does not match the experiment")
    return classes, sha256_file(file)


def _load_seed(paths, cfg, seed, device, geometry, digest):
    """Read fixed masks and, when available, the grid's head-averaged KA for a cross-check."""
    weights, masks, sources, ka = {}, {}, {}, {}
    shape = (len(cfg.data.eval_offsets), cfg.data.eval_docs, cfg.data.seq_len)
    for arm in ("A1", *BUDGET, *PATHS):
        file = paths.weights(seed, arm)
        folded, meta = load_folded(str(file), device)
        evaluate._check_weights(folded, cfg.arm(arm), geometry)
        expected = dict(seed=str(seed), arm=arm, experiment=cfg.name, config_sha256=config_sha(cfg))
        if any(meta[k] != v for k, v in expected.items() if k in meta):
            raise ValueError(f"Wrong weight metadata for {seed}/{arm}")
        if "pool_sha256" in meta and json.loads(meta["pool_sha256"])["eval_docs"] != digest:
            raise ValueError(f"Weight file from a different evaluation pool for {seed}/{arm}")
        weights[arm] = folded
        hashes = sources[arm] = {"weights_sha256": sha256_file(file)}
        if arm in PATHS:
            continue
        file = paths.eval_npz(seed, arm)
        hashes["npz_sha256"] = sha256_file(file)
        sidecar = paths.eval_json(seed, arm)
        if sidecar.exists():
            record = read_json(sidecar)
            checks = dict(hashes, seed=seed, arm=arm, offsets=list(cfg.data.eval_offsets),
                          config_sha256=expected["config_sha256"], experiment=cfg.name)
            if (any(record[k] != v for k, v in checks.items())
                    or record["pool_sha256"]["eval_docs"] != digest):
                raise ValueError(f"Evaluation metadata mismatch for {seed}/{arm}")
        with np.load(file, allow_pickle=False) as arrays:
            if arm in BUDGET:
                masks[arm] = {}
                for side in SIDES:
                    rate = arrays["rate_" + side]
                    if (rate.shape != (shape[0], *folded.side(side).b.shape)
                            or not np.isfinite(rate).all() or rate.min() < 0 or rate.max() > 1):
                        raise ValueError(f"Invalid rates for {seed}/{arm}/{side}")
                    # Same primary-window float32 -> float64 comparison as evaluate._evaluate.
                    masks[arm][side] = rate[0].astype(np.float64) >= cfg.eval.dense_primary
            if arm in ("A1", "A2") and "kl_attn_tok" in arrays:
                ka[arm] = arrays["kl_attn_tok"].astype(np.float64)
                if ka[arm].shape != shape or not np.isfinite(ka[arm]).all():
                    raise ValueError(f"Invalid reference KA for {seed}/{arm}")
    ref = ka["A1"] - ka["A2"] if len(ka) == 2 else None
    return weights, masks, sources, ref


def _measure(model, adapter, ids, device, batch, params):
    """Keep only one window's CPU results. Do not retain logits or patterns between batches."""
    h, s = (np.empty(ids.shape, dtype=np.float32) for _ in range(2))
    tokens = {seed: {} for seed in params}
    with precision.measurement_mode():
        for sl, block in measure.batches(torch.from_numpy(ids).long(), batch, device):
            x, logp, entropy, surprisal = native_batch(model, adapter, block)
            h[sl], s[sl] = entropy.cpu().numpy(), surprisal.cpu().numpy()
            for seed, (weights, dense) in params.items():
                values = seed_batch(adapter, x, logp, weights, dense)
                for key, tensor in values.items():
                    a = tensor.cpu().numpy()
                    if a.ndim == 1:  # variable number of active neurons per batch
                        tokens[seed].setdefault(key, []).append(a)
                        continue
                    if key not in tokens[seed]:
                        tokens[seed][key] = np.empty((*ids.shape, a.shape[-1]), dtype=a.dtype)
                    tokens[seed][key][sl] = a
            del x, logp
            if sl.stop == len(ids) or sl.stop // batch % 10 == 0:
                log(f"  {sl.stop}/{len(ids)} documents")
    return h, s, tokens


def _save_tokens(file, arrays):
    # Avoid minutes of DEFLATE on the per-head arrays. Close before replacing the output.
    for key, a in arrays.items():
        if isinstance(a, list):
            arrays[key] = np.concatenate(a)
    tmp = file.with_suffix(".npz.tmp")
    with tmp.open("wb") as stream:
        np.savez(stream, **arrays)
    tmp.replace(file)


def _native_errors(paths, oi, state):
    """Optional consistency check only. Never substitute saved baselines for native logits."""
    if not paths.baselines_npz.exists():
        return None
    errors = {}
    with np.load(paths.baselines_npz, allow_pickle=False) as data:
        for key, stored in (("surprisal", "surprisal"), ("prior_h", "prior_entropy")):
            if stored in data:
                ref = data[stored][oi]
                if ref.shape != state[key].shape or not np.isfinite(ref[:, 1:]).all():
                    raise ValueError(f"Invalid grid baseline for {stored}")
                err = np.abs(state[key][:, 1:].astype(np.float64) - ref[:, 1:])
                errors[key] = dict(mean=float(err.mean()), max=float(err.max()))
    return errors


def run(cfg, out, data_root=None, device="auto", reps=2000, batch_docs=None):
    """Run all seeds. The final German report marks a complete exploratory analysis."""
    start = time.monotonic()
    paths = RunPaths.make(out, cfg.name)
    dest = paths.out_root / "explorativ" / "entropie"
    docs, digest = _documents(cfg, paths, data_root)
    classes, class_hash = _head_classes(cfg, out)
    dev = pick_device(device)
    batch = batch_docs or (cfg.eval.batch_docs if dev.type == "cuda" else min(2, cfg.eval.batch_docs))
    n, length = len(docs), cfg.data.seq_len
    offsets = list(cfg.data.eval_offsets)
    if offsets[0] != 0 or offsets != sorted(set(offsets)) or offsets[-1] + length > docs.shape[1]:
        raise ValueError("Expected ordered evaluation offsets starting at zero")
    bootstrap = draws(n, reps, cfg.eval.bootstrap_seed)
    log(f"Exploratory entropy analysis on {dev}, {n} documents, batch {batch}")
    model, tokenizer = load_model(cfg.model.name, cfg.model.revision, dev)
    adapter = make_adapter(model, cfg.model.layer).to(dev)
    if len(classes) != adapter.geometry.n_q_heads:
        raise ValueError("Wrong number of head classes")
    onsets, split = script_events(tokenizer, docs)
    result = dict(exploratory=True, experiment=cfg.name, model=cfg.model.name, revision=cfg.model.revision,
                  layer=cfg.model.layer, head_classes=classes, heads_sha256=class_hash, config_sha256=config_sha(cfg),
                  eval_docs_sha256=digest, provenance=provenance(), device=dev.type, batch_docs=batch,
                  documents=n, length=length, offsets=offsets, dense_threshold=cfg.eval.dense_primary,
                  position_edges=list(cfg.eval.early_pos_edges), bootstrap_seed=cfg.eval.bootstrap_seed,
                  reps=reps, switches=int(onsets.sum()), min_switches=MIN_SWITCHES, min_documents=MIN_DOCUMENTS,
                  u_assumption="(z(prior_h) + z(surprisal)) / 2 per offset", windows={}, seeds={})
    params, masks, refs, totals = {}, {}, {}, {}
    for seed in cfg.seeds:
        weights, masks[seed], sources, refs[seed] = _load_seed(paths, cfg, seed, dev, adapter.geometry, digest)
        dense = {a: {s: torch.as_tensor(m, device=dev) for s, m in sides.items()}
                 for a, sides in masks[seed].items()}
        params[seed] = weights, dense
        totals[seed] = defaultdict(lambda: defaultdict(lambda: np.zeros((n, 2))))
        sizes = {f"{a}_{s}": m.sum(-1) for a, sides in masks[seed].items() for s, m in sides.items()}
        result["seeds"][seed] = dict(sources=sources, dense_sizes=sizes, windows={})

    dest.mkdir(parents=True, exist_ok=True)
    (dest / "bericht.md").unlink(missing_ok=True)
    (dest / "summary.json").unlink(missing_ok=True)
    for seed in cfg.seeds:
        atomic_save_npz(dest / f"seed{seed}_masks.npz",
                        **{f"{a}_{s}": m for a, sides in masks[seed].items() for s, m in sides.items()})
    counts = defaultdict(lambda: np.zeros(n, dtype=np.int64))
    covered = 0
    for oi, offset in enumerate(offsets):
        log(f"Offset {offset}")
        directory = dest / f"offset{offset}"
        window = slice(offset, offset + length)
        h, s, tokens = _measure(model, adapter, docs[:, window], dev, batch, params)
        state, threshold = native_states(h, s, onsets[:, window])
        # Count a switch once, with the longest available left context in a single window.
        events = state["switch"].copy()
        events[:, :max(1, covered - offset)] = False
        covered = offset + length
        groups = event_groups(tokenizer, docs[:, window], events, split[:, window])
        for name, mask in groups.items():
            counts[name] += mask.sum(1)
        atomic_save_npz(directory / "native.npz", **state, switch_pair=events,
                        switch_complete=groups["complete"], switch_colon=groups["colon"])
        result["windows"][offset] = dict(u_p70=threshold, n_high=int(state["high_u"].sum()),
                                         switch_pairs=int(events.sum()),
                                         native_abs_error=_native_errors(paths, oi, state))
        for seed in cfg.seeds:
            log(f"  Seed {seed}: document bootstrap and token output")
            data = tokens.pop(seed)
            stats = analyze_window(state, data, masks[seed], classes, cfg.eval.early_pos_edges,
                                   bootstrap, groups, totals[seed])
            stats["fixed_count"] = context_effects(state, data, masks[seed], cfg.eval.early_pos_edges, bootstrap)
            if refs[seed] is not None:
                err = np.abs(data["ka_gap"].mean(-1, dtype=np.float64) - refs[seed][oi])
                stats["grid_abs_error"] = dict(mean=float(err.mean()), max=float(err.max()))
            result["seeds"][seed]["windows"][offset] = stats
            _save_tokens(directory / f"seed{seed}.npz", data)
            del data
    for seed in cfg.seeds:
        result["seeds"][seed]["switch"] = switch_controls(totals[seed], counts, bootstrap)
    result["qwen"] = qwen_analysis(out, reps)
    result["seconds"] = time.monotonic() - start
    report = render(result)
    write_json(dest / "summary.json", result)
    atomic_write_text(dest / "bericht.md", report)
    log(f"Exploratory report written to {dest / 'bericht.md'}")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Root of the completed Pythia grid")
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
