"""Exploratory sequence measurements and comparison with the saved entropy run."""

from __future__ import annotations

import numpy as np
import torch

from . import evaluate, measure, precision
from .adapters import load_model, make_adapter
from .entropie import _head_classes
from .entropie_measure import _pattern, native_batch
from .entropie_stats import BUDGET, SIDES
from .neurons import load_folded
from .paths import RunPaths
from .session import config_sha
from .utils import log, read_json, sha256_file

# Exploratory numerical tolerances for changed float32 kernels or batch sizes.
# The difference of two pattern KLs can amplify rounding. ReLUs can cross zero,
# so allow an isolated one-neuron change, never a systematic count discrepancy.
_TOL = dict(native_nats=0.002, ka_nats=0.005, dense_count=1, mismatch_fraction=0.001)
_DENSE = tuple(f"{arm}_{side}" for arm in BUDGET for side in SIDES)


def _load_seed(paths, cfg, directory, seed, record, geometry, device):
    """Use only the three required weights and the original entropy run's fixed masks."""
    weights, masks, hashes = {}, {}, {}
    for arm in ("A1", *BUDGET):
        file = paths.weights(seed, arm)
        hashes[arm] = sha256_file(file)
        if hashes[arm] != record["sources"][arm]["weights_sha256"]:
            raise ValueError(f"Different weights for seed {seed}, arm {arm}")
        weights[arm], meta = load_folded(str(file), device)
        evaluate._check_weights(weights[arm], cfg.arm(arm), geometry)
        if meta.get("seed", str(seed)) != str(seed) or meta.get("arm", arm) != arm:
            raise ValueError(f"Wrong weight metadata for seed {seed}, arm {arm}")
    with np.load(directory / f"seed{seed}_masks.npz", allow_pickle=False) as stored:
        for arm in BUDGET:
            for side in SIDES:
                key = f"{arm}_{side}"
                mask = stored[key]
                if (mask.dtype != np.bool_ or mask.shape != weights[arm].side(side).b.shape
                        or not np.array_equal(mask.sum(-1), record["dense_sizes"][key])):
                    raise ValueError(f"Invalid entropy mask for seed {seed}, {key}")
                masks[key] = torch.as_tensor(mask, device=device)
    return (weights, masks), hashes


def _seed_batch(adapter, x, native_logp, weights, masks):
    """Use the entropy run's pattern arithmetic, retaining only dense firing percentages."""
    ka, values = {}, {}
    for arm in ("A1", *BUDGET):
        raw = {}
        for side in SIDES:
            layer = weights[arm].side(side)
            if arm == "A2dense":
                z = layer.acts(x)
            else:
                z, raw[side], _ = layer.forward_parts(x)
            if arm in BUDGET:
                key = f"{arm}_{side}"
                mask = masks[key]
                count = ((z > 0) & mask).sum(-1, dtype=torch.float32)
                # Empty heads deliberately yield NaN (0/0), not zero firing.
                values[key] = (100 * count / mask.sum(-1)).cpu().numpy()
            del z
        if arm != "A2dense":
            logp = _pattern(adapter, raw["q"], raw["k"])
            ka[arm] = evaluate._by_rows(measure.pattern_kl64, native_logp, logp, axis=2)
            del logp
    values["ka_gap"] = (ka["A1"] - ka["A2"]).transpose(1, 2).float().cpu().numpy()
    return values


def _measure(model, adapter, params, device, batch, ids):
    """Return native [D,T] and seed-specific [D,T,H] arrays, using one LM pass per batch."""
    if ids.ndim != 2 or ids.shape[1] < 2 or ids.dtype.kind not in "iu":
        raise ValueError("Expected integer token windows [document, time], at least two tokens")
    h, s = (np.empty(ids.shape, dtype=np.float32) for _ in range(2))
    shape = (*ids.shape, adapter.geometry.n_q_heads)
    seeds = {seed: {k: np.empty(shape, dtype=np.float32) for k in ("ka_gap", *_DENSE)} for seed in params}
    with precision.measurement_mode():
        for sl, block in measure.batches(torch.from_numpy(ids).long(), batch, device):
            x, logp, entropy, surprisal = native_batch(model, adapter, block)
            h[sl], s[sl] = entropy.cpu().numpy(), surprisal.cpu().numpy()
            for seed, (weights, masks) in params.items():
                for key, values in _seed_batch(adapter, x, logp, weights, masks).items():
                    seeds[seed][key][sl] = values
            del x, logp
            if sl.stop == len(ids) or sl.stop // batch % 10 == 0:
                log(f"  {sl.stop}/{len(ids)} windows")
    prior = np.full_like(h, np.nan)
    prior[:, 1:] = h[:, :-1]
    if (not np.isfinite(h).all() or not np.isfinite(s[:, 1:]).all()
            or any(not np.isfinite(row["ka_gap"]).all() for row in seeds.values())):
        raise ValueError("Non-finite sequence measurements")
    return dict(h=h, prior_h=prior, surprisal=s), seeds


def _compare(folder, cfg, params, native, seeds):
    """Compare the first three primary windows, reporting worst errors across seeds."""
    shape = (cfg.data.eval_docs, cfg.data.seq_len)
    head_shape = (*shape, seeds[cfg.seeds[0]]["ka_gap"].shape[-1])
    max_abs, mismatch = {}, {}
    passed = True

    def reference(data, key, expected):
        a = data[key]
        if a.shape != expected:
            raise ValueError(f"Invalid shape of entropy reference {key}")
        return a[:3]

    with np.load(folder / "native.npz", allow_pickle=False) as data:
        for key, values in native.items():
            ref = reference(data, key, shape)
            start = 0 if key == "h" else 1
            if (start and not np.isnan(ref[:, 0]).all()) or not np.isfinite(ref[:, start:]).all():
                raise ValueError(f"Invalid entropy reference {key}")
            max_abs[key] = float(np.abs(values[:3, start:] - ref[:, start:]).max())
            passed &= max_abs[key] <= _TOL["native_nats"]
    for seed, row in seeds.items():
        with np.load(folder / f"seed{seed}.npz", allow_pickle=False) as data:
            gap = reference(data, "ka_gap", head_shape)
            if not np.isfinite(gap).all():
                raise ValueError("Non-finite entropy KA reference")
            err = float(np.abs(row["ka_gap"][:3] - gap).max())
            max_abs["ka_gap"] = max(max_abs.get("ka_gap", 0), err)
            passed &= err <= _TOL["ka_nats"]
            for key, mask in params[seed][1].items():
                size = mask.sum(-1).cpu().numpy()
                counts = reference(data, key + "_dense_count", head_shape)
                if counts.dtype.kind not in "iu" or (counts < 0).any() or (counts > size).any():
                    raise ValueError(f"Invalid entropy count for seed {seed}, {key}")
                keep = size > 0
                actual = row[key][:3, :, keep]
                diff = np.abs(np.rint(actual * size[keep] / 100) - counts[..., keep])
                error = float((diff * 100 / size[keep]).max(initial=0))
                fraction = float(np.count_nonzero(diff) / max(1, diff.size))
                max_abs[key] = max(max_abs.get(key, 0), error)
                mismatch[key] = max(mismatch.get(key, 0), fraction)
                passed &= int(diff.max(initial=0)) <= _TOL["dense_count"] and fraction <= _TOL["mismatch_fraction"]
    return dict(passed=bool(passed), max_abs=max_abs, mismatch_fraction=mismatch, tolerances=_TOL.copy(),
                documents=[0, 1, 2], offset=0)


def prepare(cfg, paths: RunPaths, device: torch.device, batch: int, docs: np.ndarray, digest: str):
    """Return tokenizer, reusable measurement function and three-document preflight record."""
    directory = paths.out_root / "explorativ" / "entropie"
    file = directory / "summary.json"
    summary = read_json(file)
    classes, class_hash = _head_classes(cfg, paths.out_root)
    expected = dict(exploratory=True, experiment=cfg.name, config_sha256=config_sha(cfg),
                    model=cfg.model.name, revision=cfg.model.revision, layer=cfg.model.layer,
                    eval_docs_sha256=digest, documents=cfg.data.eval_docs, length=cfg.data.seq_len,
                    offsets=list(cfg.data.eval_offsets), dense_threshold=cfg.eval.dense_primary,
                    position_edges=list(cfg.eval.early_pos_edges), head_classes=classes, heads_sha256=class_hash)
    if (batch < 1 or len(docs) < 3 or docs.shape != (cfg.data.eval_docs, cfg.data.eval_min_tokens)
            or set(summary["seeds"]) != set(map(str, cfg.seeds))):
        raise ValueError("Incompatible documents, batch size or seeds")
    for key, value in expected.items():
        if summary[key] != value:
            raise ValueError(f"Mismatch in entropy summary: {key}")
    model, tokenizer = load_model(cfg.model.name, cfg.model.revision, device)
    adapter = make_adapter(model, cfg.model.layer).to(device)
    if not len(classes) == adapter.geometry.n_q_heads == adapter.geometry.n_k_heads:
        raise ValueError("Expected equal Q and K head counts matching the characterization")
    params, hashes = {}, {}
    for seed in cfg.seeds:
        params[seed], hashes[seed] = _load_seed(paths, cfg, directory, seed, summary["seeds"][str(seed)],
                                               adapter.geometry, device)

    def measure_ids(ids):
        return _measure(model, adapter, params, device, batch, ids)

    # Keep normal batches, using real subsequent documents to complete the last one.
    rows = ((3 + batch - 1) // batch) * batch
    native, seeds = measure_ids(docs[:rows, :cfg.data.seq_len])
    check = _compare(directory / "offset0", cfg, params, native, seeds)
    check.update(head_classes=classes, heads_sha256=class_hash, weights_sha256=hashes,
                 masks_sha256={s: sha256_file(directory / f"seed{s}_masks.npz") for s in cfg.seeds},
                 summary_sha256=sha256_file(file))
    return tokenizer, measure_ids, check
