"""Fixed Q/K interventions and measurements shared by the document and prompt panels."""

from __future__ import annotations

import numpy as np
import torch

from . import decompose, measure
from .laesion_map import STAGES
from .nullpunkt_measure import GRID_ATOL, SCALE, SIDES, SPLIT_ATOL, key_terms
from .nullpunkt_tasks import N, batches, exact

ALPHA = {**SCALE, "2": 2.}
MATCH = ("0", "1")
NORM_ATOL, NORM_RTOL = 1e-5, 1e-5


def partition(native, other):
    """Per document and head, sum key terms before averaging queries (including t=0)."""
    rows = []
    for p, q in zip(native, other, strict=True):
        terms = key_terms(p, q)[0]
        kl = measure.pattern_kl64(p, q)
        sink, rest = terms[..., 0], terms[..., 1:].sum(-1)
        if not torch.allclose(sink + rest, kl, rtol=0, atol=SPLIT_ATOL):
            raise ValueError("Key zero and remaining keys do not close")
        rows.append(torch.stack([sink, rest, kl], dim=-1).mean(1))
    return torch.stack(rows)


def matched_steps(change, sparse):
    """Same possible displacement in both directions, per token, head and side.

    'change' is D - lambda * mu. Move toward the proposed replacement or
    attenuate S. Never reverse S or interpolate past the requested endpoint.
    """
    def norm(x):
        return torch.linalg.vector_norm(x.double(), dim=-1, keepdim=True)

    want, available = norm(change), norm(sparse)
    common = torch.minimum(want, available)

    def step(x, size):
        return x * (common / torch.where(size > 0, size, 1.)).to(x.dtype)

    left, right = step(change, want), step(sparse, available)
    if not all(torch.allclose(norm(x), common, atol=NORM_ATOL, rtol=NORM_RTOL) for x in (left, right)):
        raise ValueError("Unequal control dose")
    return left, right, want, common


def interventions(grid, a1, x, audit, valid):
    """Yield one pair at a time. No scaling of the frozen value or output maps."""
    def pair(arm, masks):
        return [arm.side(s)(x, masks[s]) for s in SIDES]

    full = pair(grid.a2, dict.fromkeys(SIDES))
    yield "A2", full
    yield "A1", pair(a1, dict.fromkeys(SIDES))
    dense = pair(grid.a2, grid.masks)
    sparse = pair(grid.a2, {s: ~grid.masks[s] for s in SIDES})
    mu = [grid.means[s] for s in SIDES]
    for key, scale in SCALE.items():
        yield key, [r + scale * m for r, m in zip(sparse, mu)]
    # alpha=0 is already measured as lambda=0. Anchoring at the actual A2
    # makes alpha=1 an independent forward-pass check with identical inputs.
    for key, scale in ALPHA.items():
        if scale:
            yield "alpha_" + key, [f + (scale - 1) * d for f, d in zip(full, dense)]
    for key in MATCH:
        left, right = [], []
        for side, f, d, m, r in zip(SIDES, full, dense, mu, sparse):
            a, b, want, common = matched_steps(d - SCALE[key] * m, r)
            left.append(f - a)
            right.append(f - b)
            # Verify the actual float32 changes as well, including cancellation.
            for value in (left[-1], right[-1]):
                size = torch.linalg.vector_norm((f - value).double(), dim=-1, keepdim=True)
                if not torch.allclose(size, common, rtol=NORM_RTOL, atol=NORM_ATOL):
                    raise ValueError("Dose changed in float32 subtraction")
            w, c = want[valid], common[valid]
            entry = audit.setdefault(key + "_" + side, np.zeros(5))
            entry += [w.square().sum().item(), c.square().sum().item(), (w > 0).sum().item(),
                      (w > c).sum().item(), ((w > 0) & (c == 0)).sum().item()]
        yield "dense_" + key, left
        yield "sparse_" + key, right


def audit_result(audit):
    return {key: dict(requested_energy=w, common_energy=c, fraction=c / w if w else None,
                      requested=int(n), reduced=int(small), unavailable=int(empty))
            for key, (w, c, n, small, empty) in audit.items()}


def changed_logits(model, ad, block, nat, att):
    return measure.logits_with(model, ad, block, decompose._fixed_output(nat["x"], att["out"]))


def intact_outputs(model, ad, grids, block):
    """No A1 or dense replacements during capability selection."""
    x = ad.capture_x(model, block)
    for seed, grid in grids.items():
        att = grid.a2.attend(ad, x)
        yield "A2_" + seed, changed_logits(model, ad, block, {"x": x}, att)


def score_answers(native, logits, mask, targets, part):
    """Equal weight per item. Teacher forcing only on the answer span."""
    count = mask.sum(1)
    kl = measure.kl_from_logits(native[mask], logits[mask])
    values = torch.zeros(mask.shape, dtype=kl.dtype, device=kl.device)
    values[mask] = kl
    scores = dict(kn=values.sum(1) / count, exact=exact(logits, mask, targets),
                  first_kn=values.gather(1, mask.long().argmax(1, keepdim=True)).flatten())
    if part[0][2]:
        alt = torch.tensor([other[0] for _, _, other in part], device=logits.device)
        first = logits[mask]
        scores["intrusion"] = first.argmax(-1) == alt
        scores["log_odds"] = first.gather(1, targets[mask][:, None]).flatten() - first.gather(1, alt[:, None]).flatten()
    return {k: v.double().cpu().numpy() for k, v in scores.items()}


def _collect(output, stage, row):
    store = output.setdefault(stage, {})
    for key, value in row.items():
        if not np.isfinite(value).all():
            raise ValueError(f"Non-finite {stage}/{key}")
        store.setdefault(key, []).append(value)


def _finish(output):
    result = {s: {k: np.concatenate(v) for k, v in row.items()} for s, row in output.items()}
    for name, value in result["A2"].items():
        if not np.allclose(result["alpha_1"][name], value, rtol=0, atol=GRID_ATOL):
            raise ValueError(f"Alpha=1 changed {name}")
    return result


def measure_task(model, ad, grid, a1, rows, batch):
    output, audit = {}, {}
    for block, mask, targets, part in batches(rows[N:], batch, ad.device):
        nat = measure.native_pass(model, ad, block)
        valid = torch.arange(block.shape[1], device=ad.device)[None, :] <= (
            mask.long().argmax(1) + mask.sum(1) - 1)[:, None]
        _collect(output, "native", score_answers(nat["logits"], nat["logits"], mask, targets, part))
        for stage, (q, k) in interventions(grid, a1, nat["x"], audit, valid):
            att = ad.attend(nat["x"], q, k, v=nat["v"])
            logits = changed_logits(model, ad, block, nat, att)
            _collect(output, stage, score_answers(nat["logits"], logits, mask, targets, part))
            del logits, att
        del nat
    return _finish(output), audit_result(audit)


def next_nll(logits, block):
    """Observed target loss, kept separate from distributional KN."""
    return torch.stack([-measure.logp64(x[:-1]).gather(1, ids[1:, None]).flatten()
                        for x, ids in zip(logits, block, strict=True)])


def measure_documents(model, ad, grid, a1, ids, batch, baselines, atlas=None):
    output, audit, parts = {}, {}, {"0": [], "1": []}
    for sl, block in measure.batches(ids, batch, ad.device):
        nat = measure.native_pass(model, ad, block)
        # Only x, v, logp and logits are needed for the following interventions.
        nat = {k: nat[k] for k in ("x", "v", "logp", "logits")}
        if atlas is not None:
            atlas.begin(model, ad, grid, block, sl, nat, len(ids))
        valid = torch.ones_like(block, dtype=torch.bool)
        for stage, (q, k) in interventions(grid, a1, nat["x"], audit, valid):
            att = ad.attend(nat["x"], q, k, v=nat["v"])
            if atlas is not None and (stage == "A2" or stage in STAGES):
                split = atlas.capture(stage, nat["logp"], att["logp"])
                ka = split[..., 2]
            elif stage in parts:
                split = partition(nat["logp"], att["logp"]).cpu().numpy()
                ka = split[..., 2]
            else:
                ka = decompose._attn_kl(nat["logp"], att["logp"]).mean(-1).cpu().numpy()
            logits = changed_logits(model, ad, block, nat, att)
            if stage in parts:
                parts[stage].append(split)
            kn = decompose._next_kl(nat["logits"], logits).cpu().numpy()
            if stage in baselines:
                idx = ("A2", "0", "1").index(stage)
                if not (np.allclose(kn, baselines[stage][sl], rtol=0, atol=GRID_ATOL) and
                        np.allclose(ka, grid.ka[idx, sl], rtol=0, atol=GRID_ATOL)):
                    raise ValueError(f"Replayed {stage} disagrees with the grid")
            _collect(output, stage, dict(ka=ka, kn=kn, nll=next_nll(logits, block).cpu().numpy()))
            del att, logits
        del nat
    delta = np.concatenate(parts["1"]) - np.concatenate(parts["0"])
    return _finish(output), delta, audit_result(audit)


def greedy_forward(model, ad, grid, a1, stage, block):
    """Recompute the intervention on its own growing prefix at every step."""
    if stage == "native":
        return model(input_ids=block, use_cache=False).logits
    x = ad.capture_x(model, block)
    if stage in ("A1", "A2"):
        att = (a1 if stage == "A1" else grid.a2).attend(ad, x)
    else:
        from .nullpunkt_measure import _replace, _scaled

        att = _replace(ad, grid.a2, grid.masks, _scaled(grid.means, stage), x, ad.native_v(x))
    return changed_logits(model, ad, block, {"x": x}, att)
