"""Paired document inference, fixed effects and balanced KA accounts."""

from __future__ import annotations

import numpy as np

from .entropie_stats import interval
from .semantik import Fit, _cells, _solve

EDGES = (32, 128)
TOL = 1e-8
ALPHA = 0.05


def holm(p):
    """Keep unestimable hypotheses in the family but never reject them."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    return np.minimum(1, adjusted[np.argsort(order)])


def pvalue(r):
    """Conservative two-sided sign-tail test, counting failed draws in both tails."""
    if not np.isfinite(r[0]) or len(r) < 2:
        return np.nan
    tail = r[1:]
    return min(1., 2 * (len(r) - max((tail > 0).sum(), (tail < 0).sum())) / len(r))


def _sum(w, a):
    return (w @ a.reshape(len(a), -1)).reshape(len(w), *a.shape[1:])


def _cross(a, b):
    return a.swapaxes(-2, -1) @ b


def _divide(x, denom):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denom > 0, x / denom, np.nan)


def _parts(x):
    return np.split(x, EDGES, axis=1)


def _totals(x):
    return np.stack([part.sum(axis=1) for part in _parts(x)], axis=1)


def _position(shape):
    return np.broadcast_to(np.arange(shape[1]), shape)


def _between_controls(shape):
    t = _position(shape)
    return {"Niveau": np.ones(shape), "Position 32–127": (t >= 32) & (t < 128),
            "Position ab 128": t >= 128}


class Partial:
    """Partial Pearson r for many separate X columns against the same set of Y's.

    Schur complements of document-weighted moments refit all nuisance slopes
    for every replicate. Between-cell fits use sqrt(cell size) times cell means.
    """

    def __init__(self, valid, controls, y, weights, between=False):
        self.valid = valid
        self.w = weights
        self.between = between
        self.n = np.maximum(_totals(valid), 1)[..., None]
        if between:
            controls = {**_between_controls(valid.shape), **controls}
        self.y = self.transform(y)
        self.c = self.transform(np.stack(list(controls.values()), axis=-1))
        self.c = self.c[..., (self.c ** 2).sum((0, 1)) > 0]
        g = _sum(weights, _cross(self.c, self.c))
        good = (np.linalg.matrix_rank(g) == g.shape[-1] if g.shape[-1]
                else np.ones(len(g), bool))
        self.inv = np.full_like(g, np.nan)
        self.inv[good] = np.linalg.inv(g[good])
        cy = _sum(weights, _cross(self.c, self.y))
        self.by = self.inv @ cy
        self.vy = self.variance(self.y, cy, self.by)

    def transform(self, x):
        x = np.where(self.valid[..., None], x, 0.).astype(float, copy=False)
        sums = _totals(x)
        if self.between:
            return sums / np.sqrt(self.n)
        for i, (part, mask) in enumerate(zip(_parts(x), _parts(self.valid))):
            part -= mask[..., None] * (sums[:, i] / self.n[:, i])[:, None]
        return x

    def variance(self, x, cx, b):
        total = _sum(self.w, np.einsum("dtk,dtk->dk", x, x))
        var = total - (cx * b).sum(1)
        return np.where(var > 1e-12 * total, var, np.nan)

    def score(self, x):
        """[replicate, signal, outcome]. The first replicate is the point estimate."""
        x = self.transform(x)
        cx = _sum(self.w, _cross(self.c, x))
        xy = _sum(self.w, _cross(x, self.y)) - _cross(cx, self.by)
        vx = self.variance(x, cx, self.inv @ cx)
        return np.clip(_divide(xy, np.sqrt(vx[..., None] * self.vy[:, None])), -1., 1.)


def _check(a, b):
    if not np.allclose(a, b, atol=TOL, rtol=0):
        raise ValueError("Unbalanced KA accounts")


def check_books(observed, entries, valid, labels):
    """Check individual entries and independent aggregates, including intersections."""
    total = sum(entries)
    _check(observed[valid], total[valid])
    for mask in [valid, *(valid & (labels == k) for k in range(3))]:
        def subtotal(x):
            return np.where(mask, x, 0.).sum(1)

        by_doc = sum(subtotal(x) for x in entries)
        _check(subtotal(observed), by_doc)
        _check(observed[mask].sum(), by_doc.sum())


def _difference(x, valid, labels, w):
    def mean(k):
        m = valid & (labels == k)
        return _divide(w @ np.where(m, x, 0.).sum(1), w @ m.sum(1))
    return mean(2) - mean(0)


def accounts(y, controls, between, valid, labels, w):
    """Return paired replicates of the full upper-minus-lower accounts.

    Keep the original Fit definition of composition. Regress that component
    separately on cell means and document balances. No between predictor
    (in particular no end-of-document balance) enters a token-level fit.
    """
    if not all(np.any(valid & (labels == k)) for k in (0, 2)):
        return None
    cells = _cells(*valid.shape, EDGES)
    fit = Fit(y, list(controls.values()), cells, valid, w)
    with np.errstate(divide="ignore", invalid="ignore"):
        split = fit.split(labels)
    within = dict(zip(np.array(list(controls))[fit.keep].tolist(), split["contrib"].T))
    # The cell-mean regression remains identifiable even if a within-cell
    # predictor is collinear. Still check the raw cell partition in that case.
    residue, terms = fit.yc, []
    if np.isfinite(fit.beta[0]).all():
        residue = fit.residual()
        terms = [fit.x[..., i] * b for i, b in enumerate(fit.beta[0])]
        _check(_difference(residue, valid, labels, w[:1]), split["within"][:1])
    check_books(y, [*terms, fit.ycell, residue], valid, labels)

    # Exactly three rows per document suffice even when some cells are empty.
    cols = {**_between_controls(valid.shape), **between}
    n = _totals(valid)
    means = np.stack([_totals(np.where(valid, a, 0.)) / np.maximum(n, 1)
                      for a in cols.values()], axis=-1)
    keep = (means ** 2).sum((0, 1)) > 0
    means = means[..., keep]
    gram = _sum(w, _cross(means, n[..., None] * means))
    rhs = _sum(w, (means * _totals(np.where(valid, y, 0.))[..., None]).sum(1))
    beta = _solve(gram, rhs)
    result = dict(observed=split["obs"], within=within, composition=split["comp"],
                  unexplained=split["within"], between={}, unassigned=None)
    if not np.isfinite(beta[0]).all():
        return result

    def avg(k):
        counts = _totals(valid & (labels == k))
        return _divide(_sum(w, (counts[..., None] * means).sum(1)), (w @ counts.sum(1))[:, None])

    parts = (avg(2) - avg(0)) * beta
    result["between"] = dict(zip(np.array(list(cols))[keep].tolist(), parts.T))
    result["unassigned"] = split["comp"] - parts.sum(1)
    fitted = means * beta[0]
    cell_pred = fitted.sum(-1).ravel()[cells]
    left = fit.ycell - cell_pred
    check_books(fit.ycell, [*(a.ravel()[cells] for a in np.moveaxis(fitted, -1, 0)), left],
                valid, labels)
    _check(_difference(left, valid, labels, w[:1]), result["unassigned"][:1])
    check_books(y, [*terms, residue, cell_pred, left], valid, labels)
    return result


def intervals(obj):
    if obj is None:
        return None
    if isinstance(obj, dict):
        return {k: intervals(v) for k, v in obj.items()}
    return interval(obj)


def balances(counts):
    """Strict prefixes, with each document starting a new chain."""
    d, t, p = counts.shape
    active = counts >= 2
    prior = active.cumsum(axis=1) - active
    pos = np.arange(t)[None, :, None]
    last = np.maximum.accumulate(np.where(active, pos, -1), axis=1)
    last = np.concatenate([np.full((d, 1, p), -1), last[:, :-1]], axis=1)
    age = np.where(last < 0, 0, pos - last)
    return prior, age, active.sum(1)


def history(counts):
    prior, age, statement = balances(counts)
    d, t, _ = counts.shape
    active = counts >= 2
    # Empty signatures carry no evidence for repeated community pairs.
    codes = np.packbits(active, axis=-1)
    pairs = np.zeros((d, t), bool)
    for row, flags in zip(codes, pairs):
        seen = set()
        prev = None
        for j, code in enumerate(row):
            current = code.tobytes()
            if prev and any(current):
                flags[j] = (prev, current) in seen
                seen.add((prev, current))
            prev = current if any(current) else None
    return prior, age, pairs, statement


def history_columns(ids, counts):
    prior, age, repeat, statement = history(counts)
    t = np.maximum(1, np.arange(counts.shape[1]))
    features = {"Signaturpaar": repeat}
    statements = {}
    for i, cid in enumerate(ids):
        features[f"Stand {cid}"] = prior[..., i] / t
        features[f"Alter {cid}"] = age[..., i] / t
        statements[f"Auszug {cid}"] = np.broadcast_to(statement[:, i, None], repeat.shape)
    return features, statements


def variant_rows(groups, seed):
    """A within-subset derangement. Singleton subsets have no valid donor."""
    rng = np.random.default_rng(seed)
    donors = np.arange(len(groups))
    ok = np.zeros(len(groups), bool)
    for group in np.unique(groups):
        rows = rng.permutation(np.flatnonzero(groups == group))
        if len(rows) > 1:
            donors[rows] = np.roll(rows, 1)
            ok[rows] = True
    return donors, ok
