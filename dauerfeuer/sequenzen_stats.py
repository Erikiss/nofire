"""Exploratory language-model associations for tokens in sequence-like text.

The unit of observation is a token. Each bootstrap row resamples entire documents,
jointly for both sides of the comparison, every outcome and the letter analysis.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

from .entropie_stats import interval
from .semantik import Fit, _cells, _center

MIN_AA_TOKENS = 2000
ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
# Kyte & Doolittle (1982), doi:10.1016/0022-2836(82)90515-0.
# Fixed reference for comparing ranks of LM coefficients, not a biological prediction.
KYTE_DOOLITTLE = dict(A=1.8, C=2.5, D=-3.5, E=-3.5, F=2.8, G=-0.4, H=-3.2, I=4.5,
                      K=-3.9, L=3.8, M=1.9, N=-3.5, P=-1.6, Q=-3.5, R=-4.5, S=-0.8,
                      T=-0.7, V=4.2, W=-0.9, Y=-1.3)


def _spearman(coefficients):
    """Spearman's rho across all 20 letters, recomputing midranks in each draw."""
    ref = rankdata([KYTE_DOOLITTLE[a] for a in ALPHABET])
    ref -= ref.mean()
    rho = np.full(len(coefficients), np.nan)
    ok = np.isfinite(coefficients).all(axis=1) & (np.ptp(coefficients, axis=1) > 0)
    if ok.any():
        ranks = rankdata(coefficients[ok], axis=1)
        ranks -= ranks.mean(axis=1, keepdims=True)
        rho[ok] = (ranks @ ref) / (np.linalg.norm(ranks, axis=1) * np.linalg.norm(ref))
    return interval(rho)


def _fit(y, xs, cells, valid, weights):
    # Fit drops constant columns. Avoid sending a zero-dimensional design to its solver.
    if not valid.any() or not any(_center(x, cells, valid)[0].any() for x in xs):
        return None
    return Fit(y, xs, cells, valid, weights)


def _letter_fit(y, xs, cells, target, weights, letters):
    if letters is None:
        return None
    out = dict(status="unidentified", spearman=None, coefficients=dict.fromkeys(ALPHABET))
    if target.sum() < MIN_AA_TOKENS:
        return dict(out, status="too_few")
    if y is None:
        return dict(out, status="no_heads")
    fit = _fit(y, xs + list(np.moveaxis(letters, -1, 0)), cells, target, weights)
    if fit is not None:
        # Keep the original letter order even when Fit dropped one or more columns.
        beta = np.full((len(weights), len(ALPHABET)), np.nan)
        beta[:, fit.keep[len(xs):]] = fit.beta[:, fit.keep[:len(xs)].sum():]
        out["coefficients"] = {a: interval(row) for a, row in zip(ALPHABET, beta.T)}
        out["spearman"] = _spearman(beta)
        if out["spearman"] is not None:
            out["status"] = "ok"
    return out


def _comparison(target, other):
    return dict(target=interval(target), other=interval(other), difference=interval(target - other))


def _outcomes(measured, classes):
    gap = measured["ka_gap"]
    yield "gap_inhalt", gap[..., np.asarray(classes) == "content"]
    yield "gap_alle", gap
    for key in ("A2_q", "A2_k", "A2dense_q", "A2dense_k"):
        values = measured[key]
        # All-NaN heads have no dense neurons. Every other head has equal weight.
        yield "dicht_q" if key == "A2_q" else key, values[..., ~np.isnan(values).all(axis=(0, 1))]


def analyze(native, measured, classes, mask, edges, weights, letters=None):
    """One seed. Compare a target with its complement in the same documents.

    Supply entropie_stats.draws for the input document rows. Rows without both
    categories have zero contribution. Adjusted means are means of residuals from
    the pooled fit on both groups, following semantik.Fit.mask_mean.
    """
    xs = [native[k] for k in ("surprisal", "prior_h", "h")]
    valid = np.isfinite(xs[0]) & np.isfinite(xs[1]) & np.isfinite(xs[2])
    valid[:, 0] = False
    paired = (mask & valid).any(axis=1) & (~mask & valid).any(axis=1)
    valid &= paired[:, None]
    target, other = mask & valid, ~mask & valid
    cells = _cells(*valid.shape, edges)
    if letters is not None and letters.shape != valid.shape + (len(ALPHABET),):
        raise ValueError("Expected 20 letter counts per token")
    out = dict(docs=int(paired.sum()), tokens=int(target.sum()), other_tokens=int(other.sum()), outcomes={})
    for name, values in _outcomes(measured, classes):
        empty = dict(target=None, other=None, difference=None)
        rec = dict(heads=values.shape[-1], raw=empty.copy(), adjusted=empty.copy())
        y = None
        if rec["heads"] and paired.any():
            y = np.where(valid, values.mean(axis=-1, dtype=np.float64), 0.0)
            if not np.isfinite(y).all():
                raise ValueError(f"Non-finite measurement in {name}")
            fit = _fit(y, xs, cells, valid, weights)
            if fit is not None:
                rec["raw"] = _comparison(fit.mask_mean(target, False), fit.mask_mean(other, False))
                rec["adjusted"] = _comparison(fit.mask_mean(target), fit.mask_mean(other))
            else:
                # The raw comparison is still defined with no varying controls.
                def raw(group):
                    n = weights @ group.sum(axis=1)
                    total = weights @ (group * y).sum(axis=1)
                    return np.divide(total, n, out=np.full_like(total, np.nan), where=n > 0)
                rec["raw"] = _comparison(raw(target), raw(other))
        if name == "dicht_q":
            rec["letters"] = _letter_fit(y, xs, cells, target, weights, letters)
        out["outcomes"][name] = rec
    return out
