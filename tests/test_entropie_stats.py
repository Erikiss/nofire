"""Offline checks for exploratory within-context effects and paired document intervals."""

import numpy as np
import pytest

from dauerfeuer import entropie_stats as es


def _check_interval(result, values):
    valid = np.array([v for v in values[1:] if np.isfinite(v)])
    lo, hi = np.quantile(valid, [0.025, 0.975])
    assert result == pytest.approx(dict(value=values[0], lo=lo, hi=hi, n_boot=len(valid)))


def _indices(weights):
    n = weights.shape[1]
    return [np.repeat(np.arange(n), np.rint(w * n).astype(int)) for w in weights]


def test_dense_minus_sparse_paired_within_head_and_context():
    # A separate shift for every (document, position stratum). Only the binary
    # fluctuation inside each stratum should contribute to the slopes.
    bit = np.tile([0, 1, 0, 1, 1, 0, 1, 0], (3, 1))
    h = bit + np.arange(6).reshape(3, 2).repeat(4, axis=1)
    use = np.zeros_like(bit, bool)
    design_state = dict(h=h, prior_h=h, high_u=use, u=h)
    mask = np.array([[1, 0, 0], [1, 1, 0], [0, 0, 0], [1, 1, 1]], bool)
    ones, zeros = np.ones_like(bit), np.zeros_like(bit)
    d = np.stack([bit, ones, zeros, ones], axis=2)
    s = np.stack([ones, (1 - bit) * (h < 4), ones, zeros], axis=2)
    tokens = {f"{arm}_{side}_norm": d for arm in es.PATHS for side in es.SIDES}
    tokens.update(ka_gap=d, A1_q_count=d, A1_k_count=d, A2_q_count=d + s,
                  A2_q_dense_count=d, A2_q_sparse_count=s)
    # The first eligible head has a changing dense rate, the second a changing sparse rate.
    weights = es.draws(3, 50, 0)
    design = es._design(design_state, [4], weights)
    measurements = es.series(tokens, {"A2": {"q": mask}})
    y, heads = next((y, idx) for name, y, idx in measurements if name == "A2_q_diff_rate")
    assert list(heads) == [0, 1]
    assert np.allclose(y[..., 0], 100 * bit - 50)
    assert np.allclose(y[..., 1], np.where(h < 4, 100 * bit - 50, 50))
    effects = es._effects(y, heads, design, weights)
    _check_interval(effects["0"]["beta_h"], [100.] * len(weights))
    _check_interval(effects["all"]["beta_h"], 100 - 50 * weights[:, 2])
    assert effects["all"]["delta_u"] is None


def test_document_bootstrap_refits_slope_and_ratio_of_token_totals():
    h = np.array([[2, 1, 3, 6], [7, 9, 8, 7], [5, 6, 8, 6]], float)
    s = h.copy()
    s[:, 0] = np.nan
    state, _ = es.native_states(h, s, np.zeros_like(h, bool))
    high = np.array([[0, 0, 0, 0], [0, 1, 1, 0], [0, 1, 0, 0]], bool)
    state["high_u"] = high
    y = np.array([[1000, 3, 1, 5], [1000, 6, 9, 5], [1000, 2, 8, 7]], float)
    weights = es.draws(3, 150, 6)
    assert np.array_equal(weights, es.draws(3, 150, 6))
    result = es._effects(y[..., None], [0], es._design(state, [], weights), weights)["all"]
    slopes, differences = [], []
    for docs in _indices(weights):
        x = h[docs, :-1]
        z, flag = y[docs, 1:], high[docs, 1:]
        xc = x - x.mean(1, keepdims=True)
        slopes.append((xc * z).sum() / (xc ** 2).sum())
        differences.append(z[flag].mean() - z[~flag].mean() if flag.any() else np.nan)
    _check_interval(result["beta_prior"], slopes)
    _check_interval(result["delta_u"], differences)
    assert result["delta_u"]["n_boot"] < 150


def test_ka_partial_slopes_by_class_and_rank_deficiency():
    rng = np.random.default_rng(42)
    h = rng.uniform(size=(5, 18))
    prior = np.roll(h, 1, axis=1)
    s = prior + rng.uniform(size=h.shape)
    intercept = rng.uniform(size=(5, 2)).repeat(9, axis=1)
    gap = np.stack([2 * prior - s, 4 * prior - s, h], axis=2) + intercept[..., None]
    gap[:, 0] = 1000  # No prediction at this query. It must not enter any KA comparison.
    prior[:, 0] = s[:, 0] = np.nan
    classes = ["mixed", "mixed", "content"]
    weights = es.draws(5, 100, 1)
    state = dict(h=h, prior_h=prior, surprisal=s)
    result = es.ka_analysis(state, gap, classes, [9], weights)
    mixed = result["fits"]["prior_and_surprisal"]["mixed"]
    _check_interval(mixed["prior_h"], [3.] * len(weights))
    _check_interval(mixed["surprisal"], [-1.] * len(weights))
    full = result["fits"]["with_current"]
    _check_interval(full["content"]["h"], [1.] * len(weights))
    _check_interval(full["all"]["h"], [1 / 3] * len(weights))
    for split in result["terciles"].values():
        assert sum(split["counts"]) == h.size - len(h)
    split = result["terciles"]["residual"]
    assert split["edges"] == pytest.approx(np.nanquantile(s - prior, [1 / 3, 2 / 3]))
    lower = (s - prior) < split["edges"][0]
    assert split["groups"]["mixed"]["means"][0]["value"] == pytest.approx(gap[lower, :2].mean())
    trend = result["surprisal_trend"]["mixed"]
    upper = result["terciles"]["surprisal"]["groups"]["mixed"]["upper_minus_lower"]
    assert sum(trend[k]["value"] for k in ("prior_h", "surprisal", "remainder")) == pytest.approx(upper["value"])
    assert trend["difference"]["value"] == pytest.approx(trend["prior_h"]["value"] - trend["surprisal"]["value"])
    state["surprisal"] = 2 * prior
    singular = es.ka_analysis(state, gap, classes, [9], weights)
    assert singular["fits"]["prior_and_surprisal"]["all"]["surprisal"] is None


def test_switch_support_and_paired_document_bootstrap():
    counts = np.array([1, 2, 3, 4, 5] * 2 + [0, 0])
    weights = es.draws(len(counts), 100, 13)
    for rare in (np.array([3] * 9 + [2, 0, 0]), np.array([4] * 9 + [0] * 3)):
        report = es.switch_analysis({"h": np.column_stack([rare, 2 * rare])}, rare, weights)
        assert report == dict(n=rare.sum(), documents=np.count_nonzero(rare), estimates={})
    y = np.arange(len(counts))[:, None] * np.arange(6)[None, :]
    events = np.arange(6)[None, :] <= counts[:, None]  # Includes t=0, which cannot form a pair.
    pairs = es.switch_sums(y, events)
    result = es.switch_analysis({"h": pairs}, counts, weights)
    assert result["n"] == 30 and result["documents"] == 10
    deltas = [np.repeat(docs, counts[docs]).mean() for docs in _indices(weights)]
    _check_interval(result["estimates"]["h"]["delta"], deltas)


def test_switch_subgroup_difference_uses_paired_draws_and_separate_support():
    from dauerfeuer.entropie_report import _switches

    n = np.full(10, 3)
    weights = es.draws(len(n), 100, 8)
    # Changes are perfectly correlated across groups. Only paired draws
    # yield the same difference in every bootstrap replicate.
    by_doc = np.arange(len(n))
    for missing in (0, 1):
        tagged = n.copy()
        tagged[0] -= missing
        counts = dict(all=n + tagged, complete=n + tagged, colon=tagged, other=n)
        a = np.column_stack([tagged, tagged * (3 + by_doc)])
        b = np.column_stack([n, n * (1 + by_doc)])
        totals = dict(all={"h": a + b}, complete={"h": a + b}, colon={"h": a}, other={"h": b})
        result = es.switch_controls(totals, counts, weights)
        lines = []
        _switches(lines, result)
        assert result["estimates"] == result["groups"]["complete"]["estimates"]
        assert result["groups"]["other"]["estimates"]
        if missing:
            assert not result["groups"]["colon"]["estimates"]
            assert not result["colon_minus_other"]
        else:
            _check_interval(result["colon_minus_other"]["h"], [2.] * len(weights))
            assert "Δ mit − Δ ohne" in "\n".join(lines)
