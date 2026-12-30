"""A2 interventions for F3 and V12 on frozen, preselected neuron sets."""

from __future__ import annotations

import numpy as np
import torch

from . import decompose, measure, precision
from .entropie_stats import SIDES, interval
from .nullpunkt_measure import GRID_ATOL
from .nullpunkt_laesion_measure import NORM_ATOL, NORM_RTOL, audit_result, changed_logits, matched_steps

N_RANDOM = 8


def _plans(candidates, a2, seed, device):
    """One union per head and side. Draw alternative splits once for all documents."""
    plans = {}
    for c in candidates:
        side = c["side"]
        if side not in SIDES:
            raise ValueError("Unknown side")
        H, M = a2.side(side).b.shape
        h = c["head"]
        if not isinstance(h, (int, np.integer)) or not 0 <= h < H:
            raise ValueError("Invalid head")
        if side not in plans:
            plans[side] = {k: np.zeros((H, M), bool) for k in ("first", "second", "control")}
            plans[side]["random"] = np.zeros((N_RANDOM, H, M), bool)
        masks = plans[side]
        if masks["first"][h].any():
            raise ValueError("Multiple selections in one head and side")
        taken = set()
        for name in ("first", "second", "control"):
            ids = list(c.get(name, []))
            if any(not isinstance(i, (int, np.integer)) or not 0 <= i < M for i in ids):
                raise ValueError("Invalid neuron")
            if len(set(ids)) != len(ids) or taken.intersection(ids):
                raise ValueError("Overlapping or duplicate neurons")
            masks[name][h, ids] = True
            taken.update(ids)

        first, second = masks["first"][h], masks["second"][h]
        if not first.any():
            raise ValueError("Empty first part")
        union = np.flatnonzero(first | second)
        if not second.any() or len(union) == 2:
            # No genuinely different bipartition with these sizes.
            continue
        rng = np.random.default_rng([int(seed), SIDES.index(side), int(h)])
        for split in masks["random"][:, h]:
            while True:
                chosen = rng.choice(union, size=first.sum(), replace=False)
                if not (first[chosen].all() or (first.sum() == second.sum() and second[chosen].all())):
                    split[chosen] = True
                    break
    return {s: {k: torch.as_tensor(m, device=device) for k, m in p.items()} for s, p in plans.items()}


def _pair_errors(both, first, second, random):
    """Signed damages in nats. Never allow opposite interactions to cancel across heads."""
    observed = (both - first - second).abs()
    null = torch.stack([(both - left - right).abs() for left, right in random]).mean(0)
    return observed, null


def _batch(model, ad, a2, block, plans, audit):
    """Recompute the intact reference for the test window, using the same prefix for each edit."""
    nat = measure.native_pass(model, ad, block)
    nat = {k: nat[k] for k in ("x", "logp", "v", "logits")}
    x = nat["x"]
    z = {s: a2.side(s).acts(x) for s in SIDES}

    def decode(side, keep=None):
        activations = z[side] if keep is None else z[side] * keep
        return torch.einsum("bthm,hmd->bthd", activations, a2.side(side).dec)

    full = {s: decode(s) for s in SIDES}

    def score(q, k):
        att = ad.attend(x, q, k, v=nat["v"])
        ka = decompose._attn_kl(nat["logp"], att["logp"]).mean(-1)
        logits = changed_logits(model, ad, block, nat, att)
        return ka, decompose._next_kl(nat["logits"], logits).mean(-1)

    intact_ka, intact_kn = score(**full)
    output = {}
    for s, masks in plans.items():
        def damage(value):
            ka, kn = score(**{**full, s: value})
            return ka - intact_ka, kn - intact_kn

        first = masks["first"]
        ka, kn = damage(decode(s, ~first))
        row = {"ka": ka[:, first.any(-1)].mean(-1), "kn": kn}
        d, r = decode(s, first), decode(s, masks["control"])
        left, right, want, common = matched_steps(d, r)
        audit.setdefault(s, np.zeros(5))
        audit[s] += [want.square().sum().item(), common.square().sum().item(),
                     (want > 0).sum().item(), (want > common).sum().item(),
                     ((want > 0) & (common == 0)).sum().item()]
        matched = masks["control"].any(-1)
        if matched.any():
            for key, change in (("flow", left), ("control", right)):
                value = full[s] - change
                size = torch.linalg.vector_norm((full[s] - value).double(), dim=-1, keepdim=True)
                if not torch.allclose(size, common, atol=NORM_ATOL, rtol=NORM_RTOL):
                    raise ValueError("Dose changed after float32 subtraction")
                mka, mkn = damage(value)
                row[key + "_ka"], row[key + "_kn"] = mka[:, matched].mean(-1), mkn

        # KA of disjoint heads is additive by construction. Compare two sets in the
        # same head, with the same union and sizes across all randomizations.
        eligible = masks["random"][0].any(-1)
        if eligible.any():
            union = first | masks["second"]
            native = nat["logp"][:, eligible]
            fixed = {k: ad.post(k, v)[0][:, :, eligible] for k, v in full.items() if k != s}

            def ablate(mask):
                # Only the attention pattern is needed for V12.
                changed = ad.post(s, decode(s, ~mask))[0][:, :, eligible]
                maps = {**fixed, s: changed}
                logp = ad.log_pattern(ad.scores(maps["q"], maps["k"]))
                return decompose._attn_kl(native, logp).mean(-1) - intact_ka[:, eligible]

            both, second = ablate(union), ablate(masks["second"])
            random = ((ablate(a), ablate(union & ~a)) for a in masks["random"])
            obs, null = _pair_errors(both, ka[:, eligible], second, random)
            row.update(observed=obs.mean(-1), random=null.mean(-1),
                       first_ka=ka[:, eligible].mean(-1), second_ka=second.mean(-1),
                       joint_ka=both.mean(-1))
        output[s] = {k: v.cpu().numpy() for k, v in row.items()}
    return output, (intact_ka.cpu().numpy(), intact_kn.cpu().numpy())


def measure_effects(model, adapter, a2, ids, candidates, weights, *, seed, batch=1, reference=None):
    """Return the side summaries and [observed, bootstrap...] V12 contrasts for one seed.

    The caller supplies only test documents and bootstrap weights (no point row).
    Candidate dicts have side, head, first, optional second, optional control. These
    are neuron indices selected before the test window. KN removes one side at a time,
    simultaneously across selected heads, leaving the opposite side on A2.
    """
    weights = np.asarray(weights, float)
    if (weights.ndim != 2 or weights.shape[1] != len(ids) or not len(ids) or batch < 1
            or not np.isfinite(weights).all() or (weights < 0).any() or (weights.sum(1) <= 0).any()):
        raise ValueError("Invalid document weights or batch size")
    w = np.vstack([np.full(len(ids), 1 / len(ids)), weights / weights.sum(1, keepdims=True)])
    if not candidates:
        return {}, np.full(len(w), np.nan)
    ids = torch.as_tensor(ids, dtype=torch.long)
    g = adapter.geometry
    if g.n_q_heads != g.n_k_heads or g.q_to_k != tuple(range(g.n_q_heads)) or any(
            side.dp_bias is not None or side.dp_A is not None for side in (a2.q, a2.k)):
        raise ValueError("Expected one key per query head and a neuron-only A2")
    plans = _plans(candidates, a2, seed, adapter.device)
    audit, rows, contrasts = {}, [], []
    errors = {}
    with precision.measurement_mode():
        check = adapter.self_check(model, ids[:1].to(adapter.device))
        for sl, block in measure.batches(ids, batch, adapter.device):
            row, intact = _batch(model, adapter, a2, block, plans, audit)
            if reference is not None:
                for metric, actual, stored in zip(("ka", "kn"), intact, reference):
                    target = stored[sl]
                    gap = float(np.abs(actual - target).max()) if actual.shape == target.shape else np.inf
                    if not gap <= GRID_ATOL:
                        raise ValueError(f"Intact A2 {metric} mismatch in test window: {gap}")
                    errors[metric] = max(errors.get(metric, 0.), gap)
            rows.append(row)

    summary = {"adapter_check": check, "intact_grid_max_error": errors or None}
    for side, masks in plans.items():
        samples = {k: w @ np.concatenate([row[side][k] for row in rows]) for k in rows[0][side]}
        if not all(np.isfinite(v).all() for v in samples.values()):
            raise ValueError("Non-finite intervention result")

        def heads(mask):
            return torch.where(mask.any(-1))[0].tolist()

        dose = audit_result(audit)[side]
        result = dict(heads=heads(masks["first"]), matched_heads=heads(masks["control"]),
                      paired_heads=heads(masks["random"][0]), dose=dose, matched=None, v12=None,
                      full={m: interval(samples[m]) for m in ("ka", "kn")})
        if dose["common_energy"] > 0:
            matched = {k: {m: interval(samples[k + "_" + m]) for m in ("ka", "kn")}
                       for k in ("flow", "control")}
            matched["flow_minus_control"] = {
                m: interval(samples["flow_" + m] - samples["control_" + m]) for m in ("ka", "kn")}
            result["matched"] = matched
        if "observed" in samples:
            contrast = samples["random"] - samples["observed"]
            contrasts.append(contrast)
            result["v12"] = {k: interval(samples[k]) for k in (
                "observed", "random", "first_ka", "second_ka", "joint_ka")}
            result["v12"]["random_minus_observed"] = interval(contrast)
        summary[side] = result
    return summary, np.mean(contrasts, axis=0) if contrasts else np.full(len(w), np.nan)
