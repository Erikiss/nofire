"""Damage calibration and paired, document-level inference for V13 and V14."""

from __future__ import annotations

import math

import numpy as np

FRACTIONS = (0., .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.)
REPS, SEED = 2000, 1314


def mix(y, mu, other, f):
    """Use the same donor position for all components, including Q and K."""
    if not 0 <= f <= 1:
        raise ValueError("Fraction outside [0, 1]")
    if f == 0:
        return y
    return mu + (1 - f) * (y - mu) + math.sqrt(f * (1 - f)) * (other - mu)


def _inverse(curve, damage):
    """First and last crossing of the piecewise linear curve, by bootstrap draw.

    Include both ends of a flat segment. Outside the observed range report a
    saturated reading (0 or 1), never extrapolate. Without a positive endpoint
    contrast there is no reliable scale, even at damage zero.
    """
    x = np.asarray(FRACTIONS)
    a, b = curve[:, :-1], curve[:, 1:]
    target = damage[:, None]
    hit = (np.minimum(a, b) <= target) & (target <= np.maximum(a, b))
    slope = np.divide(target - a, b - a, out=np.zeros_like(a), where=a != b)
    f = x[:-1] + slope * np.diff(x)
    first = np.where(hit, f, np.inf).min(1)
    last = np.where(hit, np.where(a == b, x[1:], f), -np.inf).max(1)
    below, above = damage < curve.min(1), damage > curve.max(1)
    first[below] = last[below] = 0.
    first[above] = last[above] = 1.
    valid = curve[:, -1] > curve[:, 0]
    first[~valid] = last[~valid] = np.nan
    return first, last, below, above


def _number(x):
    return float(x) if np.isfinite(x) else None


def summarize(curve, cases):
    """One metric, seed and eligibility mask. Inputs are damage per document.

    curve is [document, fraction], cases maps labels to [document]. All rows
    have the same token count. Keep donor assignments and the learned table
    fixed. Redraw documents jointly for every case, dose, metric and seed.
    """
    curve = np.asarray(curve, dtype=float)
    if curve.ndim != 2 or curve.shape[1] != len(FRACTIONS) or not len(curve):
        raise ValueError("Expected a nonempty document-by-fraction array")
    n = len(curve)
    arrays = [np.asarray(x, dtype=float) for x in cases.values()]
    if any(x.shape != (n,) for x in arrays):
        raise ValueError("Expected one damage per document")
    docs = np.column_stack([curve, *arrays])
    if not np.isfinite(docs).all():
        raise ValueError("Non-finite damage")
    draws = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), size=REPS)
    means = np.vstack([np.ones(n), draws]) @ docs / n
    curves = means[:, :len(FRACTIONS)]
    result = {}
    for name, damage in zip(cases, means[:, len(FRACTIONS):].T):
        first, last, below, above = _inverse(curves, damage)
        # Report the first solution and the full range. Widen the interval to
        # include ambiguity, and do not silently drop an undefined draw.
        lo, hi = None, None
        if np.isfinite(first).all():
            lo = float(np.quantile(first[1:], .025))
            hi = float(np.quantile(last[1:], .975))
        result[name] = dict(
            S=dict(value=float(damage[0]), lo=float(np.quantile(damage[1:], .025)),
                   hi=float(np.quantile(damage[1:], .975))),
            f=dict(value=_number(first[0]), lo=lo, hi=hi, last=_number(last[0])),
            outside="below" if below[0] else "above" if above[0] else None,
            draws_outside=int((below | above)[1:].sum()),
            draws_undefined=int(np.isnan(first[1:]).sum()),
        )
    return dict(fractions=list(FRACTIONS), curve=curves[0].tolist(), cases=result)


def _all_seeds(intervals, threshold, sign):
    if len(intervals) != 3:
        raise ValueError("Expected the final seeds 0, 1 and 2")
    verdicts = []
    for row in intervals:
        bounds = [row["lo"], row["hi"]]
        if any(v is None or not np.isfinite(v) for v in bounds):
            verdicts.append("offen")
            continue
        margins = [sign * (v - threshold) for v in bounds]
        verdicts.append("bestätigt" if min(margins) > 0 else "widerlegt" if max(margins) < 0 else "offen")
    if "widerlegt" in verdicts:
        return "widerlegt"
    return "offen" if "offen" in verdicts else "bestätigt"


def decide(table, heads):
    """Only final-model KA fraction intervals enter these two decisions."""
    return dict(V13=_all_seeds(table, .5, 1),
                V14="nicht prüfbar" if heads is None else _all_seeds(heads, .1, -1))
