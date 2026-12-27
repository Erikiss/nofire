"""Training objective of one arm.

Fidelity (local, as in the source's single-layer comparison: "matching both the layer's
attention pattern and its value-weighted attention block output, without seeing next-token
logits"; the exact loss forms and weights are not published, see docs/entscheidungen.md):

* ``pattern_kl``:  KL(native pattern || replacement pattern), mean over heads and queries;
* ``output_nmse``: squared error of the attention block output relative to the native one.

Sparsity pressure:

* ``cap_hinge``:    sum_j ReLU(r_j - cap)^2 over the neurons of a side (per-neuron cap);
* ``budget_hinge``: sum_h M * ReLU(mean_j r_hj - B_h)^2 (cap on the mean rate of a head).

The firing rate ``r`` is a hard count over the whole batch.  Its straight-through gradient
is taken with respect to the neuron's threshold only: ``d r_j / d b_j := 1``.  With that
convention both hinges push a threshold with force ``2 * ReLU(excess)``, so a per-neuron
cap and a budget at the same excess are equally strong per neuron.
"""

from __future__ import annotations

import torch


def pattern_kl(logp_native: torch.Tensor, logp: torch.Tensor) -> torch.Tensor:
    """KL(native || other) per query position, shape ``[B, H, T]``.

    Inputs are causal log-patterns ``[B, H, T, T]`` with ``-inf`` at masked keys."""
    p = logp_native.exp()
    diff = torch.where(p > 0, logp_native - logp, torch.zeros_like(logp))
    return (p * diff).sum(-1)


def output_nmse(out: torch.Tensor, out_native: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Mean squared error of the block output divided by the native mean squared norm."""
    num = (out - out_native).pow(2).sum(-1).mean()
    den = out_native.pow(2).sum(-1).mean().clamp_min(eps)
    return num / den


def firing_rates(fired: torch.Tensor) -> torch.Tensor:
    """Fraction of tokens on which each neuron fires: ``[B, T, H, M]`` bool -> ``[H, M]``."""
    return fired.float().mean(dim=(0, 1))


def cap_hinge(rates: torch.Tensor, bias: torch.Tensor, cap: float) -> torch.Tensor:
    """Per-neuron cap ``sum_j relu(r_j - cap)^2``.  ``rates`` ``[H, M]`` (hard firing rates;
    no gradient needed); ``bias`` ``[H, M]``: the tensor that carries the straight-through
    gradient, ``d r_st / d bias := 1``.  Training passes ``train._carrier``: with
    ``train.hinge_carrier: threshold`` (recipe B, docs/nachtrag.md, 27.12.2026) the threshold
    ``enc_b`` on every side, so the hinge moves the thresholds only; with "preact", on a side
    without pinning the mean pre-activation of each neuron over the tokens of the batch
    (``pre.mean((0, 1))``), the identity straight-through estimator of
    ``r_j = mean_t 1[pre_jt > 0]``, whose gradient reaches the threshold and the encoder
    weights (along the batch mean of the input), so the weights cannot rebuild an offset the
    hinge removes from the threshold; on a pinned side the threshold ``enc_b`` itself, because
    the batch standardisation already removes any mean shift the weights could make (over the
    standardised positions the mean pre-activation is the threshold)."""
    r_st = rates.detach() + (bias - bias.detach())
    return torch.relu(r_st - cap).pow(2).sum()


def budget_hinge(rates: torch.Tensor, bias: torch.Tensor, budget: torch.Tensor,
                 two_sided: bool = False) -> torch.Tensor:
    """Budget on the mean firing rate per head: ``sum_h m * relu(rbar_h - budget_h)^2``, or
    with ``two_sided`` ``sum_h m * (rbar_h - budget_h)^2`` (the mean rate is held AT the
    budget, from above and from below).  ``rates``, ``bias`` as in :func:`cap_hinge`
    (``[H, M]``; training passes the same carrier, ``train._carrier``), ``budget`` ``[H]``,
    ``m`` = neurons per head."""
    m = rates.shape[-1]
    rbar_st = rates.detach().mean(-1) + (bias - bias.detach()).mean(-1)
    gap = rbar_st - budget
    return (m * (gap if two_sided else torch.relu(gap)).pow(2)).sum()


def budget_at(step: int, total_steps: int, target: torch.Tensor, start: torch.Tensor,
              ramp_frac: float) -> torch.Tensor:
    """Budget in force at ``step``: linear descent from ``start`` (the rate the arm has at
    initialisation) to ``target`` over the first ``ramp_frac`` of training, then ``target``.
    With ``ramp_frac == 0`` the target applies from the first step."""
    if ramp_frac <= 0:
        return target
    w = max(0.0, 1.0 - step / max(1.0, ramp_frac * total_steps))
    return target + w * torch.clamp(start - target, min=0.0)
