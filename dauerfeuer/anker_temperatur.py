"""Frozen grid replay at Pythia layer 10. No suffix, training data or KN passes."""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import torch

from . import entstehung_io, precision
from .adapters import make_adapter
from .anker_kl import decompose
from .anker_temperatur_stats import ARMS, FIELDS, GROUPS, SEEDS, key_switches, render, summarize
from .characterize import attention_maps
from .config import load_config
from .entropie import CONFIG
from .entstehung_prefix import prefix as causal_prefix
from .evaluate import _check_weights
from .gegenereignis_tokens import WINDOW_SHA
from .laesion_scaling import HEADS
from .neurons import load_folded
from .nullpunkt import CONFIG_SHA, DENSE_COUNTS
from .nullpunkt_measure import GRID_ATOL
from .paths import RunPaths
from .session import config_sha
from .utils import (atomic_save_npz, atomic_write_text, log, pick_device, provenance, read_json,
                    sha256_file, write_json)


def _arm(paths, cfg, seed, name, geometry, device, digest):
    """Use only the primary offset from the main grid or its extracted archive."""
    weights = paths.weights(seed, name)
    archive, sidecar = paths.eval_npz(seed, name), paths.eval_json(seed, name)
    hashes = dict(weights_sha256=sha256_file(weights), npz_sha256=sha256_file(archive))
    record = read_json(sidecar)
    identity = dict(experiment=cfg.name, config_sha256=config_sha(cfg), arm=name)
    expected = dict(**identity, **hashes, seed=seed, offsets=list(cfg.data.eval_offsets),
                    seq_len=cfg.data.seq_len, n_docs=cfg.data.eval_docs)
    if (any(record.get(k) != v for k, v in expected.items())
            or record["pool_sha256"]["eval_docs"] != digest):
        raise ValueError(f"Wrong grid record for {seed}/{name}")
    folded, meta = load_folded(str(weights), device)
    _check_weights(folded, cfg.arm(name), geometry)
    if (any(meta.get(k) != v for k, v in dict(**identity, seed=str(seed)).items())
            or json.loads(meta["pool_sha256"]) != record["pool_sha256"]
            or any(x.dtype != torch.float32 for x in folded.state().values())):
        raise ValueError(f"Wrong grid weights for {seed}/{name}")
    with np.load(archive, allow_pickle=False) as data:
        ka = data["kl_attn_doc_head"][0].astype(np.float64)
        if ka.shape != (cfg.data.eval_docs, geometry.n_q_heads) or not np.isfinite(ka).all():
            raise ValueError(f"Invalid KA reference for {seed}/{name}")
        dense = None
        if name == "A2":
            rate = data["rate_k"][0].astype(np.float64)
            if (rate.shape != folded.k.b.shape or not np.isfinite(rate).all()
                    or rate.min() < 0 or rate.max() > 1):
                raise ValueError(f"Invalid key rates for {seed}/{name}")
            dense = rate >= cfg.eval.dense_primary
            if dense.sum() != DENSE_COUNTS[seed][1]:
                raise ValueError(f"A2 dense key count mismatch for seed {seed}")
    return folded, ka, dense, dict(**hashes, json_sha256=sha256_file(sidecar))


def _grid(root, cfg, adapter):
    paths = RunPaths.make(root, cfg.name)
    digest = read_json(HEADS)["pool_sha256"]["eval_docs"]
    arms, hashes, reference, dense = {}, {}, [], []
    for seed in SEEDS:
        row = []
        for name in ARMS:
            arm, ref, mask, info = _arm(paths, cfg, seed, name, adapter.geometry, adapter.device, digest)
            arms[seed, name] = arm
            hashes[f"{seed}/{name}"] = info
            row.append(ref)
            if name == "A2":
                dense.append(mask)
        reference.append(np.stack(row, axis=1))
    return arms, np.stack(reference, axis=1), np.stack(dense), hashes


def _pattern(adapter, q, k, open_first):
    scores, logp, *_ = attention_maps(adapter, q, k)
    if open_first:
        # Use the same mask in layer 10 as in the intervened prefix, on both sides.
        logp[..., 0, :] = scores[..., 0, :].log_softmax(-1)
    return logp


def _document(adapter, x, arms, index, draws, min_query_pos, open_first=False):
    """Keep one native and one replacement pattern. Use common signs across arms."""
    native = _pattern(adapter, adapter.native_q(x), adapter.native_k(x), open_first)
    rows, key_status = [], []
    for seed in SEEDS:
        row = []
        for name in ARMS:
            arm = arms[seed, name]
            acts, key, extra = arm.k.forward_parts(x)
            if name == "A2":
                key_status.append(acts[0, 0] > 0)
            other = _pattern(adapter, arm.q(x), key if extra is None else key + extra, open_first)
            parts = decompose(native, other, seed=index, draws=draws, open_first=open_first)
            parts["temp_beta_gt_one"] = parts["temperature"] * (parts["beta"] > 1)
            for k in ("sink_p", "sink_q"):
                parts[k + "_late"] = parts[k][..., min_query_pos:]
            row.append(torch.stack([parts[k][0].mean(-1) for k in FIELDS], dim=-1))
            del other, parts
        rows.append(torch.stack(row))
    return torch.stack(rows).cpu().numpy(), torch.stack(key_status).cpu().numpy()


def check_grid(values, reference):
    """Absolute tolerance by document AND head. Compare the split, not just direct KA."""
    ka, d, t, r, null = np.moveaxis(values[..., :5], -1, 0)
    total = d + (t - null) + (r + null)
    if total.shape != reference.shape or not np.allclose(total, ka, rtol=0, atol=1e-10):
        raise ArithmeticError("KA components do not close")
    result = {}
    for s in SEEDS:
        for i, name in enumerate(ARMS):
            split = total[:, s, i]
            grid = reference[:, s, i]
            error = float(np.abs(split - grid).max())
            if not error <= GRID_ATOL:
                raise ValueError(f"Grid KA mismatch for {s}/{name}: {error} > {GRID_ATOL}")
            result[f"{s}/{name}"] = dict(max_error=error, split=float(split.mean()), grid=float(grid.mean()))
    return result


def _measure(ledger, case, model, adapter, ids, arms, reference, min_query_pos, intervention=None):
    """Resume whole blocks only after matching their SHA and the ledger's input record."""
    blocks = {r["name"]: r["sha256"] for r in ledger.get("temperatur_block")}
    values, states = [], []
    draws = 0 if case == "abgleich" else 8
    opened = intervention is not None and intervention["name"] == "open"
    for start in range(0, len(ids), 10):
        stop = min(start + 10, len(ids))
        name = f"temperatur/{case}_{start:03d}.npz"
        path = ledger.dest / name
        if name in blocks:
            if sha256_file(path) != blocks[name]:
                raise ValueError(f"Changed block {name}")
            with np.load(path, allow_pickle=False) as archive:
                data, keys = archive["values"], archive["keys"]
        else:
            batch = []
            for i in range(start, stop):
                tokens = ids[i:i+1].to(adapter.device)
                if intervention is None:
                    x = causal_prefix(model, tokens)
                else:
                    from .anker_model import prefix

                    x = prefix(model, tokens, intervention)
                batch.append(_document(adapter, x, arms, i, draws, min_query_pos, opened))
            data, keys = (np.stack(items) for items in zip(*batch))
            if intervention is None:
                check_grid(data, reference[start:stop])
            atomic_save_npz(path, values=data, keys=keys, fields=np.array(FIELDS))
            ledger.append("temperatur_block", name=name, sha256=sha256_file(path))
            log(f"{case}: {stop}/{len(ids)} documents")
        values.append(data)
        states.append(keys)
    return np.concatenate(values), np.concatenate(states)


def run(out: Path, data_root: Path, models, device, ledger, *, intervention=None, grid_root=None):
    """First reproduce the entire grid without resampling, then run the two comparisons."""
    start = time.monotonic()
    cfg = load_config(CONFIG)
    if config_sha(cfg) != CONFIG_SHA:
        raise ValueError("Expected the unchanged Pythia-410m core grid")
    device = pick_device(device)
    ids = torch.from_numpy(entstehung_io.documents(data_root)).long()
    folder, snapshot = entstehung_io.snapshot("main", models)
    model = entstehung_io.load(folder, device)
    adapter = make_adapter(model, cfg.model.layer).to(device)
    arms, reference, dense, hashes = _grid(grid_root or out, cfg, adapter)
    env = provenance()
    min_query_pos = cfg.eval.link_min_query_pos
    if not 0 < min_query_pos < ids.size(1):
        raise ValueError("Missing late queries for the characterization sink")
    inputs = dict(experiment=cfg.name, config_sha256=CONFIG_SHA, window_sha256=WINDOW_SHA,
                  snapshot=snapshot, grid=hashes, intervention=intervention, min_query_pos=min_query_pos,
                  device=str(device), torch=str(torch.__version__), transformers=env["transformers"],
                  threads=torch.get_num_threads(),
                  code={p.name: sha256_file(p) for p in Path(__file__).parent.glob("anker*.py")})
    previous = ledger.get("temperatur_eingaben")
    if previous and previous != [inputs]:
        raise ValueError("Temperature inputs or code changed since the first run")
    if not previous:
        ledger.append("temperatur_eingaben", **inputs)
    args = model, adapter, ids, arms, reference, min_query_pos
    with precision.measurement_mode():
        initial, _ = _measure(ledger, "abgleich", *args)
        checks = check_grid(initial, reference)
        ledger.append("temperatur_abgleich", checks=checks, atol=GRID_ATOL)
        base, before = _measure(ledger, "basis", *args)
        check_grid(base, reference)
        changed = None
        files = ["temperatur.json", "temperatur.md"]
        if intervention is not None:
            changed, after = _measure(ledger, "eingriff", *args, intervention=intervention)
            rows = key_switches(before, after, dense)
            table = ["Seed\tHead\tNeuron\tAktiv vorher\tAktiv nachher\tAus zu an\tAn zu aus"]
            table += ["\t".join(map(str, row)) for row in rows]
            atomic_write_text(ledger.dest / "anker_keys.tsv", "\n".join(table) + "\n")
            files.append("anker_keys.tsv")
    record = dict(exploratory=True, inputs=inputs, provenance=env, head_groups=GROUPS,
                  grid_check=checks, grid_atol=GRID_ATOL, results=summarize(base, changed),
                  documents=len(ids), length=ids.shape[1], seconds_this_call=time.monotonic() - start)
    write_json(ledger.dest / "temperatur.json", record)
    atomic_write_text(ledger.dest / "temperatur.md", render(record))
    ledger.append("temperatur_ende", sha256={f: sha256_file(ledger.dest / f) for f in files})
    return record
