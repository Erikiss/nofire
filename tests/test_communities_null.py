"""Offline comparisons with explicit shuffles and document-wise cross-validation."""

import numpy as np
import pytest

from dauerfeuer import communities_null as null
from dauerfeuer.entropie_stats import draws


def test_matching_preserves_layer_and_excludes_hubs_and_members():
    w = null.D_MLP
    freq = np.zeros(w * null.N_LAYERS)
    ids = [7, 2 * w + 1, 2 * w + 2]
    hub = 2 * w + null.HUBS[2]
    freq[ids] = [.1, .12, .12]
    freq[hub] = .12
    freq[100:120] = np.arange(1, 21) / 200
    freq[2 * w + 100:2 * w + 140] = .12
    matched = np.array(null.matched_sets(freq, ids, np.random.default_rng(1)))
    assert matched.shape == (20, 3)
    assert np.all(matched // w == np.array(ids) // w)
    assert np.unique(matched).size == matched.size
    assert not np.intersect1d(matched, ids + [hub]).size
    assert set(matched[:, 0]) == set(range(100, 120))
    assert np.all(freq[matched[:, 1:]] == .12)
    np.testing.assert_array_equal(matched, null.matched_sets(freq, ids, np.random.default_rng(1)))


def test_curveball_preserves_both_margins_and_binary_entries():
    row = np.array([[0, 1, 2], [0, 1, -1], [0, 3, 4], [4, 5, -1],
                    [0, -1, -1], [4, -1, -1], [2, -1, -1]])
    shuffled = row.copy()
    null._trade(shuffled, np.random.default_rng(42))
    assert (shuffled != row).any()
    np.testing.assert_array_equal(np.sort(row.ravel()), np.sort(shuffled.ravel()))
    np.testing.assert_array_equal(row >= 0, shuffled >= 0)
    for r in shuffled:
        assert len(np.unique(r[r >= 0])) == (r >= 0).sum()


def test_curveball_per_layer_moves_members_across_tokens_and_leaves_other_rows_fixed():
    w = null.D_MLP
    top = np.array([[[0, 3], [1, 3], [3, 4], [0, 1]]] * 4)
    top = np.stack((top, top + w), axis=2)
    original = top.copy()
    sims = np.array(list(null.curveball(top, [0, w], np.random.default_rng(7),
                                        controls=[[1, 1 + w]])))
    assert sims.shape == (20, 4, 4)
    assert set(sims.ravel()) == {0., .5, 1.}
    assert np.all(sims.sum((1, 2)) == 8)
    assert np.all(sims[:, :, 2] == 0)
    assert np.all(sims[:, :, 3] == 1)
    assert (sims[:, :, 1] > 0).any()  # Nonmembers must participate in trades.
    np.testing.assert_array_equal(top, original)


def test_curveball_rejects_unusable_comparison_pool():
    with pytest.raises(ValueError, match="exclude"):
        next(null.curveball(np.array([[[[0, 1]]]]), [0], np.random.default_rng(7), [[0]]))


def _naive_cv(x, y, mask, weights):
    """Explicitly repeat each sampled document, including all its eligible rows."""
    sse, sst = 0., 0.
    copies = np.repeat(np.arange(len(x)), np.rint(weights * len(x)).astype(int))
    for fold in np.array_split(np.random.default_rng(0).permutation(len(x)), 5):
        test = np.isin(copies, fold)
        train_ids, test_ids = copies[~test], copies[test]
        a = x[train_ids][mask[train_ids]]
        b = y[train_ids][mask[train_ids]]
        if not len(a):
            return np.nan
        mx, my = a.mean(0), b.mean(0)
        g = (a - mx).T @ (a - mx)
        lam = 1e-6 * np.trace(g) / len(g) + 1e-12
        w = np.linalg.solve(g + lam * np.eye(len(g)), (a - mx).T @ (b - my))
        pred = (x[test_ids][mask[test_ids]] - mx) @ w
        target = y[test_ids][mask[test_ids]] - my
        sse += ((target - pred) ** 2).sum()
        sst += (target ** 2).sum()
    return np.clip(1 - sse / sst, 0, 1)


def test_hs_matches_full_refits_in_both_directions():
    rng = np.random.default_rng(20)
    x = rng.normal(size=(17, 13, 3)) + 4
    y = x @ rng.normal(size=(3, 2)) + rng.normal(size=(17, 13, 2))
    keep = rng.uniform(size=(17, 13)) > .2
    x[~keep] = y[~keep] = np.nan
    weights = draws(17, 20, 6)
    actual = null.hs(x, y, keep, weights)
    a = np.array([_naive_cv(x, y, keep, row) for row in weights])
    b = np.array([_naive_cv(y, x, keep, row) for row in weights])
    np.testing.assert_allclose(actual["forward"], a)
    np.testing.assert_allclose(actual["reverse"], b)
    np.testing.assert_allclose(actual["hs"], 2 * a * b / (a + b))


def test_hs_dead_site_zero_and_missing_training_data_undefined():
    y = np.arange(20).reshape(10, 2, 1)
    x = np.full(y.shape, 200 / 3)
    mask = np.ones(y.shape[:2], bool)
    weights = np.stack([np.full(10, .1), np.eye(10)[0]])
    for v in null.hs(x, y, mask, weights).values():
        assert v[0] == 0 and np.isnan(v[1])
    for v in null.hs(x, y, ~mask, weights).values():
        assert np.isnan(v).all()
