"""Exploratory Q2. Compare firing at fixed total activity in one head and side.

The margin control in neuron-communities (graph/census.py) motivates the question.
Here the observed total is a categorical fixed effect. This is a descriptive
regression, with no Curveball randomization or transfer of Llama annotations.
"""

from __future__ import annotations

import numpy as np

from .entropie_stats import BUDGET, SIDES, _ratio, interval


def _within(x, dense, group, scale):
    """Per-document cross products and tokens in cells with predictor variation."""
    g = group.ravel()
    n = np.bincount(g)[g]
    # Subtract a cell member first so that constant floating-point cells
    # (including singletons) have exactly zero centered sum of squares.
    reference = np.full(g.max(initial=0) + 1, -np.inf)
    np.maximum.at(reference, g, x.ravel())
    dx = x.ravel() - reference[g]
    dx -= np.bincount(g, weights=dx)[g] / n
    # At fixed total C, 100*(D/n_dense - (C-D)/n_sparse) after centering
    # is exactly (D - cell_mean(D)) * (100/n_dense + 100/n_sparse).
    d = dense.ravel()
    dy = (d - np.bincount(g, weights=d)[g] / n) * scale
    xx = dx * dx
    informative = np.bincount(g, weights=xx)[g] > 0
    return ((dx * dy).reshape(x.shape).sum(1), xx.reshape(x.shape).sum(1),
            informative.reshape(x.shape))


def _fit(x, base, total, dense, sizes, weights):
    """Average head slopes equally, holding the set of estimable heads fixed."""
    support = np.zeros(x.shape, dtype=bool)
    by_head, contributing, products = {}, [], []
    for head, scale in sizes.items():
        group = base + total[..., head]
        xy, xx, active = _within(x, dense[..., head], group, scale)
        support |= active
        by_head[str(head)] = dict(tokens=int(active.sum()), documents=int((xx > 0).sum()), estimate=None)
        if xx.any():
            contributing.append(str(head))
            products.extend([xy, xx])

    estimate = None
    if contributing:
        sums = weights @ np.column_stack(products)
        slopes = _ratio(sums[:, ::2], sums[:, 1::2])
        for head, values in zip(contributing, slopes.T):
            by_head[head]["estimate"] = interval(values)
        # A draw missing all variation in one contributing head has no paired mean.
        estimate = interval(slopes.mean(axis=1))
    return dict(estimate=estimate, heads=len(contributing), documents=int(support.any(axis=1).sum()),
                tokens=int(support.sum()), head_tokens=sum(h["tokens"] for h in by_head.values()),
                per_head=by_head)


def context_effects(state, tokens, masks, edges, weights):
    """Two separate fixed-effect regressions per budget arm and side, in percentage points."""
    h = state["h"]
    high = state["high_u"][:, 1:]  # Only u lacks an observation at the first position.
    if not np.isfinite(h).all() or not np.isfinite(state["u"][:, 1:]).all():
        raise ValueError("Non-finite context predictor")
    docs, length = h.shape
    strata = np.searchsorted(edges, np.arange(length), side="right")
    cells = np.arange(docs)[:, None] * (len(edges) + 1) + strata
    result = {}
    for arm in BUDGET:
        for side in SIDES:
            key = f"{arm}_{side}"
            mask = masks[arm][side]
            width = mask.shape[-1]
            sizes = {i: 100 / n + 100 / (width - n)
                     for i, n in enumerate(mask.sum(axis=1)) if 0 < n < width}
            base = cells * (width + 1)
            total = tokens[key + "_count"]
            dense = tokens[key + "_dense_count"]
            result[key] = dict(
                eligible_heads=len(sizes),
                beta_h=_fit(h, base, total, dense, sizes, weights),
                delta_u=_fit(high, base[:, 1:], total[:, 1:], dense[:, 1:], sizes, weights))
    return result
