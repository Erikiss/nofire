"""Window-zero replay for Punkt and Zug, including class-specific KN interventions."""

from __future__ import annotations

from dataclasses import replace
import json

import numpy as np
import torch

from . import anker_kl, evaluate, gates, measure, precision, train
from .decompose import _fixed_output
from .neurons import load_folded
from .nullpunkt import HEADS
from .nullpunkt_measure import GRID_ATOL
from .utils import atomic_save_npz, read_json, sha256_file, write_json
from .zug_training import PULL_FORMAT

GROUPS = {"all": list(range(16)), **HEADS}
SIDES = ("q", "k")
PARTS = anker_kl.PARTS


def _class_output(ad, native, q, k, heads):
    """Only the chosen heads see the replacement. Pythia has one key per query."""
    x = native["x"]
    if ad.geometry.n_q_heads != ad.geometry.n_k_heads:
        raise ValueError("Class intervention requires one key head per query head")
    mask = torch.zeros(q.shape[-2], dtype=torch.bool, device=x.device)
    mask[heads] = True
    return ad.attend(x, torch.where(mask[:, None], q, ad.native_q(x)),
                     torch.where(mask[:, None], k, ad.native_k(x)), v=native["v"])["out"]


def batch(sess, folded, ids, start, groups=GROUPS, split=True):
    native = measure.native_pass(sess.model, sess.adapter, ids)
    x = native["x"]
    zq, q, pq = folded.q.forward_parts(x)
    zk, k, pk = folded.k.forward_parts(x)
    q, k = q if pq is None else q + pq, k if pk is None else k + pk
    att = sess.adapter.attend(x, q, k, v=native["v"])
    result = {"rate_q": (zq > 0).double().mean(1), "rate_k": (zk > 0).double().mean(1)}
    if split:
        # The same document always sees the same eight sign draws across arms and seeds.
        rows = []
        for i in range(len(ids)):
            p = anker_kl.decompose(native["logp"][i:i+1], att["logp"][i:i+1], seed=start + i, draws=8)
            rows.append(torch.stack([p[key][0].mean(-1) for key in ("ka", *PARTS, "null")]))
        result.update(zip(("ka", *PARTS, "null"), torch.stack(rows, dim=1)))
        result["temperature"] -= result["null"]
        result["reorder"] += result["null"]
    else:
        result["ka"] = evaluate._by_rows(measure.pattern_kl64, native["logp"], att["logp"], axis=2).mean(-1)
    for group, heads in groups.items():
        out = att["out"] if group == "all" else _class_output(sess.adapter, native, q, k, heads)
        logits = measure.logits_with(sess.model, sess.adapter, ids, _fixed_output(x, out))
        result[f"kn_{group}"] = evaluate._by_rows(measure.kl_from_logits, native["logits"], logits, axis=1).mean(1)
        del logits
    return {key: v.cpu().numpy() for key, v in result.items()}


def sparse_links(sess, folded, rates):
    """E5 on sparse × sparse pairs. Exclude dense rows, path terms and their cross terms."""
    sides = {}
    dense = {}
    for key in SIDES:
        side = folded.side(key)
        dense[key] = torch.as_tensor(rates[key] >= sess.cfg.eval.dense_primary, device=side.dec.device)
        sides[key] = replace(side, dec=side.dec.masked_fill(dense[key][..., None], 0.),
                             dp_bias=None, dp_A=None, dp_B=None)
    sparse = replace(folded, **sides)
    links = evaluate._native_link_list(sess)
    result = dict(link_doc=links["link_doc"], link_id=np.array(evaluate.links_sha256(links)))
    for arm, prefix in ((sparse, ""), (folded, "all_")):
        _, pairs = evaluate._credit_pass(sess, arm, dense["q"], dense["k"], links)
        result.update(_pair_values(pairs, prefix))
        del pairs
    return result


def _pair_values(pairs, prefix):
    """Match the archived E5 treatment of undefined and zero link mass."""
    n80 = pairs["link_n80"].astype(float)
    total = np.abs(pairs["link_total"].astype(float))
    cancel = np.divide(pairs["link_abs"].astype(float), total,
                       out=np.full_like(total, np.nan), where=total > 0)
    return {prefix + "n80": np.where(n80 < 0, np.nan, n80), prefix + "cancellation": cancel}


def _cached(path, identity, run):
    """Each complete block can be resumed only for the recorded inputs."""
    stamp = path.with_suffix(".json")
    if stamp.exists():
        saved = read_json(stamp)
        if saved["inputs"] != identity or sha256_file(path) != saved["sha256"]:
            raise ValueError(f"Changed measurement or inputs: {path}")
        with np.load(path, allow_pickle=False) as archive:
            return dict(archive)
    data = run()
    atomic_save_npz(path, **data)
    write_json(stamp, dict(inputs=identity, sha256=sha256_file(path)))
    return data


def replay(sess, folded, folder, identity, *, split=True, links=False, groups=GROUPS):
    blocks = []
    with precision.measurement_mode():
        for sl, ids in measure.batches(sess.pool.eval_windows(0), sess.cfg.eval.batch_docs, sess.device):
            key = dict(identity, start=sl.start, count=len(ids), groups=groups, split=split)
            blocks.append(_cached(folder / f"{sl.start:04}.npz", key,
                                  lambda: batch(sess, folded, ids, sl.start, groups, split)))
        values = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
        if not all(np.isfinite(v).all() for v in values.values()):
            raise ValueError("Nonfinite fidelity or rates")
        if split:
            np.testing.assert_allclose(sum(values[k] for k in PARTS), values["ka"], atol=1e-10, rtol=0.)
        rates = {k: values.pop(f"rate_{k}").mean(0) for k in SIDES}
        if links:
            values.update(_cached(folder / "links.npz", identity, lambda: sparse_links(sess, folded, rates)))
    threshold = sess.cfg.eval.dense_primary
    for k in SIDES:
        side = folded.side(k)
        values[f"rate_{k}"] = rates[k]
        values[f"dense_{k}"] = rates[k] >= threshold
        wnorm = side.W.double().norm(dim=-1)
        if (wnorm[torch.as_tensor(values[f"dense_{k}"], device=wnorm.device)] == 0).any():
            raise ArithmeticError("Dense encoder with zero norm")
        values[f"bias_{k}"] = (side.b / wnorm).cpu().numpy()
    return values


def dense_summary(values, groups=GROUPS):
    summary = {}
    for name, heads in groups.items():
        summary[name] = {}
        for side in SIDES:
            dense = values[f"dense_{side}"][heads]
            ratios = values[f"bias_{side}"][heads][dense]
            summary[name][side] = dict(count=int(dense.sum()),
                                       median=float(np.median(ratios)) if ratios.size else None)
    return summary


def budget(values, reference, meta):
    """Stream target and matched evaluation parity, separately for Q and K."""
    result = {}
    for k in SIDES:
        target = np.asarray(meta["budget"][k]["target"])
        actual = np.asarray(meta["heldout_rates"][k]["rate_head"])
        ref, current = (data[f"rate_{k}"].mean(1) for data in (reference, values))
        if any(v.shape != ref.shape or not np.isfinite(v).all() or (v < 0).any()
               for v in (target, actual, ref, current)) or (target <= 0).any() or ref.sum() <= 0:
            raise ValueError("Missing or invalid firing rate or budget")
        stream = actual.sum() / target.sum()
        peak = (actual / target).max()
        window = current.sum() / ref.sum()
        result[k] = dict(stream=stream - 1, worst_head=peak - 1, window=window - 1,
                         heads=actual / target - 1, used=bool(stream >= gates.ACTIVE_RATIO_STREAM_MIN),
                         within=bool(stream <= gates.ACTIVE_RATIO_STREAM and peak <= gates.HEAD_RATIO
                                     and window <= 1.05))
    return result


def count(values):
    return sum(int(values[f"dense_{k}"].sum()) for k in SIDES)


def check_control(values, reference, label):
    delta = abs(float(values["ka"].mean() - reference["ka"].mean()))
    observed, expected = count(values), count(reference)
    if not (delta <= .003 + 1e-14 and abs(observed - expected) <= .1 * expected):
        raise RuntimeError(f"{label} failed: |ΔKA|={delta}, dense {observed} vs {expected}. Stop.")
    return dict(delta_ka=delta, dense=observed, expected=expected)


def verify_grid(values, path):
    with np.load(path, allow_pickle=False) as archive:
        for k, expected in (("ka", archive["kl_attn_doc_head"][0]),
                            ("kn_all", archive["kl_next_tok"][0].astype(float).mean(1))):
            np.testing.assert_allclose(values[k], expected, atol=GRID_ATOL, rtol=0.)
        for side in SIDES:
            np.testing.assert_array_equal(values[f"dense_{side}"], archive[f"rate_{side}"][0] >= .2)


def trained(sess, seed, name):
    paths = sess.paths
    weight = paths.weights(seed, name)
    meta = read_json(paths.arm_meta(seed, name))
    folded, header = load_folded(str(weight), sess.device)
    evaluate._check_weights(folded, sess.cfg.arm(name), sess.adapter.geometry)
    expected = dict(experiment=sess.cfg.name, config_sha256=sess.sha, seed=seed, arm=name,
                    steps=sess.cfg.training_steps(),
                    trainer_format=PULL_FORMAT if name.startswith("L") else train.TRAINER_FORMAT)
    if (any(meta.get(k) != v or header.get(k) != str(v) for k, v in expected.items())
            or meta.get("pool_sha256") != sess.stamp()["pool_sha256"]
            or json.loads(header["pool_sha256"]) != meta["pool_sha256"]):
        raise ValueError(f"Unexpected training record for {seed}/{name}")
    return folded, meta
