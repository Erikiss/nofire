"""Search in neuron coordinates. Verify conditional currents, not additivity of norms."""
from __future__ import annotations

import numpy as np

from .fliessgleichgewicht_mass import cross, ratio
from .entropie_stats import interval


def find_parts(lag, reference=None, *, heads=None):
    """Two disjoint local candidates. Grow the strongest edge to at most three bits."""
    size = int(lag.ids.max(initial=-1)) + 1
    score = lag.edges(size)
    if reference is not None:
        width = max(size, int(reference.ids.max(initial=-1)) + 1)
        score -= reference.edges(width)[:size, :size]
    live = np.zeros(size, bool)
    live[lag.ids] = True
    groups = []
    for _ in range(2):
        allowed = live[:, None] & live[None, :] & np.triu(np.ones_like(score, bool), 1)
        if heads is not None:
            allowed &= heads[:size, None] != heads[None, :size]
        if not allowed.any():
            groups.append([])
            continue
        i, j = np.unravel_index(np.argmax(np.where(allowed, score, -np.inf)), score.shape)
        group = [int(i), int(j)]
        live[group] = False
        rest = np.where(live, score[i] + score[j], -np.inf)
        if rest.max() > 0 and not (len(groups) == 0 and live.sum() == 2):
            group.append(int(rest.argmax()))
            live[group[-1]] = False
        groups.append(sorted(group))
    return tuple(groups)


def _codes(bits, pairs, group):
    k = 2**len(group)
    state = pairs.take(bits[..., group] > 0).astype(np.int32) @ (1 << np.arange(len(group)))
    return k, k * state[pairs.left] + state[pairs.right]


def interference(bits, pairs, first, second, weights=None):
    """Squared modulation of each signed edge by the other part's complete transition.

    For each document estimate the covariance of signed edge indicators in A
    with transition indicators in B, and conversely. Keep simultaneous moves.
    """
    if weights is None:
        weights = np.ones((1, len(bits)))
    if not first or not second:
        return np.full(len(weights), np.nan)
    a, i = _codes(bits, pairs, first)
    b, j = _codes(bits, pairs, second)
    table = np.zeros((len(bits), a*a, b*b))
    for d in np.flatnonzero(pairs.n):
        sl = pairs.slices[d]
        h = np.bincount(i[sl]*b*b + j[sl], minlength=(a*b)**2).reshape(a*a, b*b)
        table[d] = h - np.outer(h.sum(1), h.sum(0)) / pairs.n[d]
    t = table.reshape(len(bits), a, a, b, b)
    gram = 0
    for axis in (1, 3):
        signed = (t - t.swapaxes(axis, axis+1)).reshape(len(bits), -1)
        gram += signed @ signed.T / 4  # count each edge once, then average directions
    return cross(gram, pairs.n, weights)


def excess(lag, random, ids, w):
    if not ids:
        return np.full(len(w), np.nan)
    return cross(lag.gram(ids) - random.gram(ids), lag.n, w)


def select(z, lag, random, reference, heads=None):
    """Identical search for learned and random readers against a second random panel."""
    actual, null = (find_parts(x, reference, heads=heads) for x in (lag, random))
    w = np.ones((1, len(z)))
    values = [excess(lag, random, g, w)[0] for g in actual]
    positive = [g for g, v in zip(actual, values) if v > 0]
    control = []
    if positive and heads is None:
        # Search disjoint equal-sized alternatives in decreasing activity order.
        pool = np.setdiff1d(lag.ids, np.concatenate(actual))
        order = pool[np.argsort(-(z[..., pool] > 0).sum((0, 1)))]
        k = len(positive[0])
        for start in range(len(order)-k+1):
            group = order[start:start+k].tolist()
            if excess(lag, random, group, w)[0] <= 0:
                control = group
                break
    return dict(parts=actual, null_parts=null, selection_excess=[float(v) if np.isfinite(v) else None for v in values],
                control=control,
                first=positive[0] if positive else [], second=positive[1] if len(positive) > 1 else [])


def evaluate(z, r, pairs, lag, random, selection, weights):
    actual, null = selection["parts"], selection["null_parts"]
    real = interference(z, pairs, *actual, weights)
    baseline = interference(r, pairs, *null, weights)
    effect = baseline - real
    own = [excess(lag, random, g, weights) for g in actual]
    result = dict(selection=selection, excess=[interval(t) for t in own],
                  control_excess=interval(excess(lag, random, selection["control"], weights)),
                  interference=interval(real), random=interval(baseline), v11=interval(effect))
    return result, effect


def signature(z, groups):
    """Local directed area along the current fitted at offset 0, on aligned tokens."""
    out, directions = {}, []
    for o in (0, 1024):
        rows = []
        for k, group in enumerate(groups):
            x = (z[o][..., group] > 0).astype(np.float64)
            x -= x.mean(axis=1, keepdims=True)
            if o == 0:
                c = (x[:, :-1].swapaxes(1, 2) @ x[:, 1:]).sum(0)
                directions.append(c - c.T)
            rows.append(np.einsum("dti,dti->dt", x[:, :-1] @ directions[k], x[:, 1:]))
        out[o] = np.stack(rows, axis=2).astype(np.float32)
    return out


def _aligned(a, b, weights):
    """Align the two candidates on selection data, score only on unseen tokens."""
    def moments(o):
        u, v = a[o].astype(float), b[o].astype(float)
        return u.swapaxes(1, 2) @ v, (u*u).sum(1), (v*v).sum(1)

    uv, uu, vv = moments(0)
    sim = ratio(uv.sum(0), np.sqrt(np.outer(uu.sum(0), vv.sum(0))))
    swap = np.nansum(np.diag(sim[:, ::-1])) > np.nansum(np.diag(sim))
    order = [1, 0] if swap else [0, 1]
    uv, uu, vv = moments(1024)
    test = [ratio(weights @ uv[:, i, j], np.sqrt((weights @ uu[:, i]) * (weights @ vv[:, j])))
            for i, j in enumerate(order)]
    return order, test


def compare(a, b, weights):
    order, test = _aligned(a, b, weights)
    return dict(order=order, cosine=[interval(v) for v in test])


def recurrence(runs, weights):
    """Align both later seeds to seed zero, then take the weakest held-out pair."""
    a, b, c = runs
    ab, x = _aligned(a, b, weights)
    ac, y = _aligned(a, c, weights)
    u, v = b[1024][..., ab].astype(float), c[1024][..., ac].astype(float)
    z = ratio(weights @ (u*v).sum(1), np.sqrt((weights @ (u*u).sum(1)) * (weights @ (v*v).sum(1))))
    return dict(order_seed1=ab, order_seed2=ac,
                weakest=[interval(np.minimum(np.minimum(x[i], y[i]), z[:, i])) for i in (0, 1)])
