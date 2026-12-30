"""V13: compare pooled and condition-specific linear replacements on unseen documents."""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .rrr import MAX_CONDITION


def _endpoints(mask):
    """Count each token in at least one eligible adjacent pair exactly once."""
    pair = mask[:, :-1] & mask[:, 1:]
    used = np.zeros_like(mask, dtype=bool)
    used[:, :-1] |= pair
    used[:, 1:] |= pair
    return used


def _batches(x, y, mask):
    # Bound temporary float64 copies when x is a memory-mapped native layer input.
    docs, pos = np.nonzero(mask)
    for start in range(0, len(docs), 4096):
        span = slice(start, start + 4096)
        i = (docs[span], pos[span])
        yield i, x[i].astype(np.float64, copy=False), y[i].astype(np.float64, copy=False)


def _fit(x, y, mask, ridge):
    """The full-rank branch of rrr.fit_rrr, solving all heads together.

    No rank truncation or in-sample R² is requested, so neither a target
    covariance nor its eigendecomposition is needed. The factor n cancels
    out of the normal equations, including the trace-scaled ridge.
    """
    m = x.shape[-1]
    d = y.shape[-1]
    xx, xy = np.zeros((m, m)), np.zeros((m, d))
    xm, ym = np.zeros(m), np.zeros(d)
    n = 0
    for _, a, b in _batches(x, y, mask):
        # Merge centred batch moments, retaining between-batch differences.
        k = len(a)
        u, v = a.mean(0), b.mean(0)
        a -= u
        b -= v
        du, dv = u - xm, v - ym
        xx += a.T @ a + (k * n / (k + n)) * np.outer(du, du)
        xy += a.T @ b + (k * n / (k + n)) * np.outer(du, dv)
        n += k
        xm += k / n * du
        ym += k / n * dv

    xx.flat[::m + 1] += ridge * np.trace(xx) / m
    try:
        factor = cho_factor(xx, lower=True)
    except np.linalg.LinAlgError:
        return None
    pivots = np.diag(factor[0])
    if pivots.min() ** 2 <= pivots.max() ** 2 / MAX_CONDITION:
        return None
    return xm, ym, cho_solve(factor, xy)


def _errors(x, y, mask, fit):
    xm, ym, coef = fit
    errors = np.zeros(mask.shape)
    for i, a, b in _batches(x, y, mask):
        residual = (a - xm) @ coef + ym - b
        errors[i] = np.einsum("ij,ij->i", residual, residual)
    return errors


def gains(x, y, conditions, weights, ridge):
    """Return held-out relative reductions in squared error for V13.

    x and y map window offset to [document, token, channel] native inputs
    and raw dense contributions, respectively. Fit both replacements on even
    documents in window 0. Evaluate both on the same odd documents at 1024.
    weights contains document multiplicities, including an all-ones first row.
    Fits and eligibility are fixed throughout the bootstrap. Singular solves,
    absent test support and zero denominators give NaN, never imputed zeros.
    """
    if not np.isfinite(ridge) or ridge < 0:
        raise ValueError("invalid ridge")
    xt, yt = x[0][::2], y[0][::2]
    xv, yv = x[1024][1::2], y[1024][1::2]
    w = np.asarray(weights, dtype=np.float64)[:, 1::2]
    train = {}
    for name, mask in conditions[0].items():
        if name == "alle":
            continue
        use = _endpoints(mask[::2])
        if use.any(axis=1).sum() >= 2 and use.sum() > xt.shape[-1]:
            train[name] = use

    out = {name: np.full(len(w), np.nan) for name in train}
    if not train:
        return out
    common = _fit(xt, yt, np.ones(xt.shape[:2], bool), ridge)
    if common is None:
        return out
    error = _errors(xv, yv, np.ones(xv.shape[:2], bool), common)
    energy = np.einsum("dti,dti->dt", yv, yv, dtype=np.float64)
    for name, use in train.items():
        test = _endpoints(conditions[1024][name][1::2])
        if not test.any():
            continue
        specific = _fit(xt, yt, use, ridge)
        if specific is None:
            continue
        delta = (error * test - _errors(xv, yv, test, specific)).sum(axis=1)
        denom = w @ (energy * test).sum(axis=1)
        np.divide(w @ delta, denom, out=out[name], where=denom > 0)
    return out
