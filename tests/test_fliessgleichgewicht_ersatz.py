"""Held-out condition-specific replacements, independent of the model download."""

import numpy as np
import torch

from dauerfeuer.fliessgleichgewicht_ersatz import _endpoints, _fit, gains
from dauerfeuer.rrr import fit_rrr


def test_endpoints_include_runs_once_and_never_cross_documents():
    mask = np.array([[1, 1, 1, 0, 1], [1, 0, 1, 1, 0]], bool)
    np.testing.assert_array_equal(_endpoints(mask), [[1, 1, 1, 0, 0], [0, 0, 1, 1, 0]])


def test_pooled_solution_matches_decompose_full_rank_over_multiple_batches():
    rng = np.random.default_rng(135)
    x = rng.normal(size=(11, 1024, 9)) + 1.8
    y = x @ rng.normal(size=(9, 6)) + 2.1
    y[..., 0] = 5
    valid = rng.random(x.shape[:2]) > .2
    a = torch.from_numpy(x[valid])
    b = torch.from_numpy(y[valid])
    a -= a.mean(0)
    b -= b.mean(0)
    n = len(a)
    ridge = 2e-4
    expected = fit_rrr(a.T @ a / n, a.T @ b / n, b.T @ b / n, [], ridge)
    xm, ym, coef = _fit(x, y, valid, ridge)
    np.testing.assert_allclose(xm, x[valid].mean(0))
    np.testing.assert_allclose(ym, y[valid].mean(0))
    np.testing.assert_allclose(coef, expected["A"]["lin"].T, atol=1e-12)


def _example():
    # y = 2x in the first span, -2x in the second. The pooled fit is zero.
    x = {o: np.tile([1., -1., 1., -1.], (6, 1))[..., None] for o in (0, 1024)}
    y = {o: v * np.array([2., 2., -2., -2.])[None, :, None] for o, v in x.items()}
    masks = {o: {"alle": np.ones((6, 4), bool),
                 "left": np.tile([True, True, False, False], (6, 1))}
             for o in (0, 1024)}
    return x, y, masks


def test_specialization_and_paired_bootstrap_are_evaluated_only_on_unseen_docs():
    x, y, masks = _example()
    # Poison the unused halves, including the condition flags.
    for o, unused in [(0, slice(1, None, 2)), (1024, slice(None, None, 2))]:
        x[o][unused] = np.nan
        y[o][unused] = np.nan
        masks[o]["left"][unused] = False
    # One test document has the opposite rule, one has no support.
    y[1024][3] *= -1
    masks[1024]["left"][5] = False
    weights = np.array([[1] * 6, [2, 2, 0, 1, 1, 0], [1, 0, 1, 0, 1, 3]])
    result = gains(x, y, masks, weights, ridge=0)
    assert set(result) == {"left"}
    # Individual-doc gains are +1 and -3, with equal target energy.
    np.testing.assert_allclose(result["left"], [-1, -1 / 3, np.nan])


def test_selection_only_uses_training_support_and_keeps_undefined_gains_open():
    x, y, masks = _example()
    masks[0]["few"] = masks[0]["left"].copy()
    masks[0]["few"][2:] = False
    masks[1024]["left"][:] = False
    result = gains(x, y, masks, np.ones((1, 6)), ridge=0)
    assert set(result) == {"left"} and np.isnan(result["left"][0])
    masks[1024]["left"][:] = True
    x[0][:] = 1
    assert np.isnan(gains(x, y, masks, np.ones((1, 6)), 1e-6)["left"][0])
    x, y, masks = _example()
    y[1024][:] = 0
    assert np.isnan(gains(x, y, masks, np.ones((1, 6)), 1e-6)["left"][0])
