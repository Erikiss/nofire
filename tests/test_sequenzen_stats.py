"""Offline checks for exploratory LM token statistics on synthetic numbers."""

import numpy as np
import pytest
from scipy.stats import spearmanr

from dauerfeuer import sequenzen_stats as seq
from dauerfeuer.entropie_stats import draws


def _sample(docs=6, length=20):
    rng = np.random.default_rng(42)
    x = rng.uniform(size=(docs, length, 3))
    native = {k: x[..., i].copy() for i, k in enumerate(("surprisal", "prior_h", "h"))}
    native["prior_h"][:, 0] = native["surprisal"][:, 0] = np.nan
    y = rng.normal(size=(docs, length)) + x @ np.array([3., 1., -2.])
    measured = {k: np.stack([y, 2 * y], axis=-1)
                for k in ("ka_gap", "A2_q", "A2_k", "A2dense_q", "A2dense_k")}
    return native, measured, ["content", "mixed"]


def _check(ci, values):
    lo, hi = np.quantile(values[1:], [.025, .975])
    assert ci == pytest.approx(dict(value=values[0], lo=lo, hi=hi, n_boot=len(values) - 1))


def test_same_document_complement_matches_explicit_refits():
    native, data, classes = _sample()
    y = data["ka_gap"][..., 0]
    data["A2_k"][..., 1] = np.nan
    data["A2dense_k"][:] = np.nan
    t = np.arange(y.shape[1])
    mask = t[None, :] <= np.array([1, 2, 4, 8, 0, 20])[:, None]
    # The last two documents have only one category after excluding t=0.
    weights = draws(len(mask), 30, 17)
    result = seq.analyze(native, data, classes, mask, [8], weights)
    assert (result["docs"], result["tokens"], result["other_tokens"]) == (4, 15, 61)
    outcomes = result["outcomes"]
    assert set(outcomes) == {"gap_inhalt", "gap_alle", "dicht_q", "A2_k", "A2dense_q", "A2dense_k"}
    assert outcomes["A2dense_k"]["heads"] == 0
    assert outcomes["A2dense_k"]["raw"]["target"] is None
    assert outcomes["A2_k"] == outcomes["gap_inhalt"]
    assert outcomes["dicht_q"]["raw"] == outcomes["A2dense_q"]["raw"] == outcomes["gap_alle"]["raw"]

    raw, adjusted = [], []
    for row in weights:
        docs = np.repeat(np.arange(len(mask)), np.rint(row * len(mask)).astype(int))
        idx = docs[docs < 4]
        group = mask[idx, 1:].ravel()
        values = y[idx, 1:].ravel()
        cell = (idx[:, None] * 2 + (t[1:] >= 8)).ravel()
        design = np.column_stack([np.eye(8)[cell], *(x[idx, 1:].ravel() for x in native.values())])
        residual = values - design @ np.linalg.lstsq(design, values, rcond=None)[0]
        for table, a in ((raw, values), (adjusted, residual)):
            table.append([a[group].mean(), a[~group].mean()])
    for name, table in (("raw", raw), ("adjusted", adjusted)):
        target, other = np.array(table).T
        rec = outcomes["gap_inhalt"][name]
        _check(rec["target"], target)
        _check(rec["other"], other)
        _check(rec["difference"], target - other)
        _check(outcomes["gap_alle"][name]["difference"], 1.5 * (target - other))


def test_token_letter_slopes_and_spearman_with_ties():
    native, data, classes = _sample(10, 203)
    mask = np.zeros((10, 203), bool)
    mask[:, 1:201] = True
    counts = np.random.default_rng(3).poisson(0.2, (*mask.shape, 20))
    counts[~mask] = 0
    beta = np.arange(20, dtype=float) / 10
    y = counts @ beta + native["h"] + np.arange(10)[:, None]
    y[~mask] = 1000  # Complement observations must not change the letter fit.
    data["A2_q"][:] = y[..., None]
    weights = draws(10, 20, 2)
    result = seq.analyze(native, data, classes, mask, [50], weights, counts)
    letter = result["outcomes"]["dicht_q"]["letters"]
    assert letter["status"] == "ok" and result["tokens"] == 2000
    for a, b in zip(seq.ALPHABET, beta):
        _check(letter["coefficients"][a], [b] * len(weights))
    ref = [seq.KYTE_DOOLITTLE[a] for a in seq.ALPHABET]
    _check(letter["spearman"], [spearmanr(beta, ref).statistic] * len(weights))
    tied = np.repeat([1., 2., 3., 4.], 5)
    expected = spearmanr(tied, ref).statistic
    rec = seq._spearman(np.stack([tied, tied, -tied, np.ones(20)]))
    _check(rec, [expected, expected, -expected])


def test_unsupported_estimates_are_not_zeroes():
    native, data, classes = _sample(10, 202)
    weights = draws(10, 10, 0)
    mask = np.ones((10, 202), bool)
    mask[:, -1] = False
    counts = np.zeros((*mask.shape, 20), dtype=int)
    native["h"] = native["surprisal"].copy()  # Singular after centering.
    rec = seq.analyze(native, data, classes, mask, [], weights, counts)["outcomes"]["dicht_q"]
    assert rec["adjusted"]["difference"] is None and rec["raw"]["difference"] is not None
    assert rec["letters"]["status"] == "unidentified" and rec["letters"]["spearman"] is None

    mask[0, 1] = False
    for x in native.values():
        x[:] = 1.
    rec = seq.analyze(native, data, classes, mask, [], weights, counts)["outcomes"]["dicht_q"]
    assert rec["letters"]["status"] == "too_few"
    assert rec["raw"]["difference"] is not None and rec["adjusted"]["difference"] is None
