"""A2 interventions in raw Q/K space. All document indices refer to window zero."""

from __future__ import annotations

import math

import numpy as np
import torch

from . import decompose, measure, precision
from .nullpunkt_grid import Grid
from .utils import log

SCALE = {"0": 0., "0.25": .25, "0.5": .5, "0.75": .75, "1": 1., "1.5": 1.5}
BASE = ("A2", "0", "1")
TEST = ("fit_KA", "fit_KN", "A3")
GROUPS = ("all", "positional", "mixed", "content")
SIDES = ("q", "k")
FIT = dict(epochs=6, batch=2, lr=.05, final_lr=.0025, shuffle_seed=0)
GRID_ATOL = 1e-4
SPLIT_ATOL = 1e-10


def key_terms(logp, logq):
    """Nonnegative contributions, including the p=0 limit. Normalize as in pattern_kl64.

    Use the log ratio directly even when exp(logq) underflows. Shared causal
    masks (-inf, -inf) and exact ties contribute zero. Never floor q.
    """
    a, b = measure.logp64(logp), measure.logp64(logq)
    p, q = a.exp(), b.exp()
    term = p * torch.where(p > 0, a - b, 0.) - p + q
    return term.clamp_min(0.), b < a, b > a


def split_ka(native, other, kl):
    """Sum over keys, one document at a time. Verify every head and query."""
    under, over = [], []
    for p, q in zip(native, other):
        terms, low, high = key_terms(p, q)
        under.append((terms * low).sum(-1))
        over.append((terms * high).sum(-1))
    under, over = torch.stack(under), torch.stack(over)
    if not torch.allclose(under + over, kl, atol=SPLIT_ATOL, rtol=0):
        raise RuntimeError("Per-key contributions do not reproduce the native KL")
    return under, over


def _replace(ad, a2, masks, constants, x, v):
    return a2.attend(ad, x, q_mask=~masks["q"], k_mask=~masks["k"],
                     q_add=constants["q"][None, None], k_add=constants["k"][None, None], v=v)


def _scaled(means, stage):
    return {s: SCALE[stage] * means[s] for s in SIDES}


def _kn(model, ad, ids, nat, out):
    logits = measure.logits_with(model, ad, ids, decompose._fixed_output(nat["x"], out))
    return decompose._next_kl(nat["logits"], logits)


@torch.no_grad()
def reproduce(model, ad, ids, grid: Grid, batch):
    """Recompute intact, zero and stream mean on the entire primary window first."""
    ka = np.empty_like(grid.ka)
    kn = {stage: np.empty(tuple(ids.shape)) for stage in BASE}
    for sl, block in measure.batches(ids, batch, ad.device):
        nat = measure.native_pass(model, ad, block)
        for i, stage in enumerate(BASE):
            if stage == "A2":
                att = grid.a2.attend(ad, nat["x"], v=nat["v"])
            else:
                att = _replace(ad, grid.a2, grid.masks, _scaled(grid.means, stage), nat["x"], nat["v"])
            ka[i, sl] = decompose._attn_kl(nat["logp"], att["logp"]).mean(-1).cpu().numpy()
            kn[stage][sl] = _kn(model, ad, block, nat, att["out"]).cpu().numpy()
            del att
        del nat
    kn_doc = np.stack([kn[s].mean(1) for s in BASE])
    check = {}
    for metric, actual, ref in (("KA", ka, grid.ka), ("KN", kn_doc, grid.kn)):
        error = float(np.abs(actual - ref).max())
        if not error <= GRID_ATOL:
            raise ValueError(f"{metric} mismatch with main grid: max absolute error {error} > {GRID_ATOL}")
        damage = {s: float((actual[i] - actual[0]).mean()) for i, s in enumerate(BASE) if i}
        check[metric] = dict(max_error=error, damage=damage)
    return check, kn


def _objective(model, ad, block, a2, masks, constants, metric):
    """Gradient only through the inserted vectors. KN also traverses the frozen suffix."""
    if metric == "KA":
        x = ad.capture_x(model, block)
        target = ad.attend_native(x)["logp"]
        att = _replace(ad, a2, masks, constants, x, ad.native_v(x))
        return measure.pattern_kl64(target, att["logp"]).mean()
    native = ad.capture_native(model, block)
    x = native["x"]
    att = _replace(ad, a2, masks, constants, x, ad.native_v(x))
    # measure.logits_with is inference-only. Use its original hook with autograd.
    with ad.replaced(decompose._fixed_output(x, att["out"])):
        logits = model(input_ids=block, use_cache=False).logits.float()
    return measure.kl_from_logits(native["logits"], logits).mean()


def _optimize(model, ad, train, a2, masks, means, metric):
    """A separate Adam trajectory per metric, with no validation-driven stopping."""
    if metric not in ("KA", "KN") or model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Expected KA or KN and a frozen model in evaluation mode")
    rng = torch.Generator().manual_seed(FIT["shuffle_seed"])
    batch, epochs = FIT["batch"], FIT["epochs"]
    params = {s: means[s].detach().clone().requires_grad_() for s in SIDES}
    active = {s: masks[s].any(1, keepdim=True).expand_as(means[s]).clone() for s in SIDES}
    # docs/quellenpruefung.md §6: a constant on the unrotated K coordinates
    # shifts all logits equally. Do not let Adam chase round-off in those directions.
    active["k"][:, ad.geometry.rotary_dims:] = False

    def vectors():
        return {s: torch.where(active[s], params[s], means[s]) for s in SIDES}

    opt = torch.optim.Adam(params.values(), lr=FIT["lr"])
    total = epochs * math.ceil(len(train) / batch)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total, eta_min=FIT["final_lr"])
    history = []
    for epoch in range(epochs):
        order = torch.randperm(len(train), generator=rng)
        running = 0.
        for _, block in measure.batches(train[order], batch, ad.device):
            opt.zero_grad(set_to_none=True)
            loss = _objective(model, ad, block, a2, masks, vectors(), metric)
            loss.backward()
            if not all(torch.isfinite(p.grad).all() for p in params.values()):
                raise RuntimeError(f"Invalid {metric} gradient")
            opt.step()
            schedule.step()
            running += loss.item() * len(block)
        history.append(running / len(train))
        log(f"  {metric} epoch {epoch + 1}/{epochs}, online KL {history[-1]:.6g}")
    candidate = {s: value.detach() for s, value in vectors().items()}
    # Compare the endpoint against both fixed baselines on training documents only.
    options = {"fit": candidate, "0": _scaled(means, "0"), "1": means}
    scores = dict.fromkeys(options, 0.)
    with torch.no_grad():
        for _, block in measure.batches(train, batch, ad.device):
            for name, values in options.items():
                loss = _objective(model, ad, block, a2, masks, values, metric)
                scores[name] += loss.item() * len(block) / len(train)
    if not np.isfinite([*history, *scores.values()]).all():
        raise RuntimeError(f"Invalid {metric} training KL")
    best = min(scores, key=scores.get)
    return options[best], dict(online_kl=history, training_kl=scores, selected=best)


def fit_even(model, ad, ids, a2, masks, means):
    """Only a private copy of even rows enters either fit. No grid scores or holdout views."""
    train = ids[::2].clone()
    fits, details = {}, {}
    with precision.ieee_float32(), torch.enable_grad():
        for metric in ("KA", "KN"):
            values, record = _optimize(model, ad, train, a2, masks, means, metric)
            fits["fit_" + metric] = values
            details[metric] = dict(**record, constants={s: v.cpu().tolist() for s, v in values.items()})
    return fits, details


def _class_out(ad, base, other, v, selected):
    """Use the candidate's attention in selected heads only, before the output projection."""
    pattern = torch.where(selected[None, :, None, None], other, base)
    return ad.mix(pattern.exp(), v)


@torch.no_grad()
def measure_seed(model, ad, ids, grid, classes, fits, baseline_kn, batch):
    """Raw KL by group and stage. Holdout-only stages have half as many rows."""
    heads = {g: torch.tensor([g == "all" or c == g for c in classes], device=ad.device) for g in GROUPS}
    rows = {g: {"KA": {}, "KN": {}, "under": {}} for g in GROUPS}

    def save(g, metric, stage, sl, values):
        size = len(ids) // 2 if stage in TEST else len(ids)
        store = rows[g][metric]
        if stage not in store:
            store[stage] = np.empty((size, *values.shape[1:]))
        store[stage][sl] = values.cpu().numpy()

    # When the training rule retained a baseline, use its exact held-out
    # scores. A batch-dependent rounding change must not decide V2.
    same = {k: s for k, fit in fits.items() for s in ("0", "1")
            if all(torch.equal(fit[w], SCALE[s] * grid.means[w]) for w in SIDES)}
    test = [k for k in TEST if k not in same]
    for held_out, stages in ((False, ("A2", *SCALE)), (True, test)):
        source = ids[1::2] if held_out else ids
        for sl, block in measure.batches(source, batch, ad.device):
            nat = measure.native_pass(model, ad, block)
            x, v = nat["x"], nat["v"]
            base = grid.a2.attend(ad, x, v=v)["logp"]
            for stage in stages:
                if stage == "A2":
                    att = {"logp": base}
                elif stage == "A3":
                    att = grid.a3.attend(ad, x, v=v)
                else:
                    const = fits[stage] if held_out else _scaled(grid.means, stage)
                    att = _replace(ad, grid.a2, grid.masks, const, x, v)
                ka = decompose._attn_kl(nat["logp"], att["logp"])
                if stage in BASE:
                    under = split_ka(nat["logp"], att["logp"], ka)[0]
                for group, selected in heads.items():
                    by_token = ka[:, selected].mean(1)
                    save(group, "KA", stage, sl, by_token if stage in BASE else by_token.mean(1))
                    if stage in BASE:
                        save(group, "under", stage, sl, under[:, selected].mean((1, 2)))
                        if group == "all" or stage == "A2":
                            rows[group]["KN"][stage] = baseline_kn[stage]
                            continue
                    out = (att["out"] if group == "all" else
                           _class_out(ad, base, att["logp"], v, selected))
                    kn = _kn(model, ad, block, nat, out)
                    save(group, "KN", stage, sl, kn if stage in BASE else kn.mean(1))
                del att
            del nat, base
    for data in rows.values():
        for metric in ("KA", "KN"):
            for k, s in same.items():
                data[metric][k] = data[metric][s][1::2].mean(1)
    return rows
