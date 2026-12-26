"""Document bootstrap, p-values, Holm families, medians over links and the seed criterion."""

from __future__ import annotations

import numpy as np
import pytest

from dauerfeuer import stats


# --------------------------------------------------------------------------- bootstrap weights
def test_bootstrap_weights_are_document_resamples():
    W = stats.bootstrap_weights(7, 500, seed=3)
    assert W.shape == (500, 7) and np.allclose(W.sum(1), 1.0)
    assert np.allclose(W * 7, np.round(W * 7))                 # integer counts
    assert np.array_equal(W, stats.bootstrap_weights(7, 500, seed=3))
    assert not np.array_equal(W, stats.bootstrap_weights(7, 500, seed=4))
    assert abs(W.mean() - 1 / 7) < 1e-12
    assert abs((W == 0).mean() - (6 / 7) ** 7) < 0.03          # share of documents not drawn


def test_fewer_replicates_are_a_prefix_of_the_same_draws():
    big = stats.bootstrap_weights(11, 9000, seed=0)            # spans more than two internal blocks
    for reps in (1, 100, 4096, 4097, 8192):
        assert np.array_equal(stats.bootstrap_weights(11, reps, seed=0), big[:reps])


def test_boot_mean_and_ratio_match_explicit_resampling():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(9, 3)), rng.uniform(1, 2, size=9)
    W = stats.bootstrap_weights(9, 50, seed=1)
    means, ratios = stats.boot_mean(x, W), stats.boot_ratio(x[:, 0], y, W)
    counts = np.round(W * 9).astype(int)
    for r in (0, 17, 49):
        idx = np.repeat(np.arange(9), counts[r])
        assert np.allclose(means[r], x[idx].mean(0))
        assert np.isclose(ratios[r], x[idx, 0].sum() / y[idx].sum())


def test_boot_mean_refuses_missing_documents():
    W = stats.bootstrap_weights(4, 10, seed=0)
    with pytest.raises(ValueError, match="NaN"):
        stats.boot_mean(np.array([1.0, np.nan, 2.0, 3.0]), W)
    with pytest.raises(ValueError, match="documents"):
        stats.boot_mean(np.ones(5), W)


def test_boot_ratio_is_nan_where_the_denominator_vanishes():
    W = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])
    out = stats.boot_ratio(np.array([1.0, 2.0]), np.array([0.0, 4.0]), W)
    assert np.isnan(out[0]) and np.isclose(out[1], 0.5) and np.isclose(out[2], 0.75)


# --------------------------------------------------------------------------- estimates
def test_estimate_percentile_p_value_by_hand():
    boot = np.arange(1.0, 100.0)                               # 99 replicates 1..99
    est = stats.estimate(50.0, boot, null=3.0)
    assert est.n_boot == 99 and est.n_invalid == 0
    assert np.isclose(est.p, 2 * (3 + 1) / 100)                # three replicates <= 3
    assert np.isclose(est.p, est.p_percentile) and np.isnan(est.p_t)
    assert est.lo < 50 < est.hi
    assert stats.estimate(50.0, boot, null=-5.0).p == pytest.approx(2 * 1 / 100)   # +1 correction, never 0
    assert stats.estimate(50.0, boot, null=50.0).p == 1.0


def test_invalid_replicates_count_in_both_tails():
    boot = np.concatenate([np.full(95, 10.0), np.full(5, np.nan)])
    est = stats.estimate(10.0, boot, null=0.0)
    assert est.n_invalid == 5 and est.n_boot == 100
    assert np.isclose(est.p, 2 * (0 + 5 + 1) / 101)
    clean = stats.estimate(10.0, np.full(100, 10.0), null=0.0)
    assert clean.p < est.p


def test_estimate_without_value_or_null_is_not_computable():
    for est in (stats.estimate(float("nan"), np.ones(10)), stats.estimate(1.0, np.ones(10), null=float("nan")),
                stats.estimate(1.0, np.array([])), stats.estimate(1.0, np.full(10, np.nan))):
        assert np.isnan(est.p) and est.n_boot == 0


def test_estimate_ratio_is_the_larger_of_two_p_values():
    rng = np.random.default_rng(5)
    num, den = rng.normal(0.3, 1.0, 60), rng.uniform(0.5, 1.5, 60)
    W = stats.bootstrap_weights(60, 2000, seed=0)
    est = stats.estimate_ratio(num, den, W, null=0.0)
    assert np.isclose(est.value, num.mean() / den.mean())
    assert est.p == max(est.p_percentile, est.p_t) and est.n_boot == 2000
    # the percentile part is what estimate() gives for the same replicates
    plain = stats.estimate(est.value, stats.boot_ratio(num, den, W), null=0.0)
    assert np.isclose(est.p_percentile, plain.p) and np.isclose(est.lo, plain.lo) and np.isclose(est.hi, plain.hi)
    # the t part, recomputed explicitly for the mean (denominator 1)
    mean_est = stats.estimate_ratio(num, None, W, null=0.1)
    n = num.size
    se = np.sqrt(np.mean((num - num.mean()) ** 2) / n)
    mb = W @ num
    seb = np.sqrt((W @ (num * num) - mb ** 2) / n)
    tb, t0 = (mb - num.mean()) / seb, (num.mean() - 0.1) / se
    p_t = min(1.0, 2 * min((np.sum(tb <= t0) + 1) / 2001, (np.sum(tb >= t0) + 1) / 2001))
    assert np.isclose(mean_est.p_t, p_t)


def test_estimate_ratio_detects_a_clear_effect_and_keeps_a_null():
    rng = np.random.default_rng(1)
    W = stats.bootstrap_weights(200, 4000, seed=0)
    clear = stats.estimate_ratio(rng.normal(1.0, 1.0, 200), None, W, null=0.0)
    assert clear.p < 0.01 and clear.lo > 0
    null = stats.estimate_ratio(rng.normal(0.0, 1.0, 200), None, W, null=0.0)
    assert null.p > 0.05 and null.lo < 0 < null.hi


def test_estimate_ratio_edge_cases():
    W = stats.bootstrap_weights(5, 200, seed=0)
    const = stats.estimate_ratio(np.zeros(5), np.ones(5), W, null=0.05)     # e.g. no dense credit at all
    # standard error zero: the percentile p-value alone (section 4, "p-Wert")
    assert const.value == 0.0 and const.p == pytest.approx(2 / 201) and const.p == const.p_percentile
    assert np.isnan(const.p_t)
    assert np.isnan(stats.estimate_ratio(np.ones(5), np.zeros(5), W).p)      # no denominator
    assert np.isnan(stats.estimate_ratio(np.ones(5), None, W, null=float("nan")).p)
    with pytest.raises(ValueError, match="NaN"):
        stats.estimate_ratio(np.array([1, 2, np.nan, 4, 5.0]), None, W)
    with pytest.raises(ValueError, match="number of documents"):
        stats.estimate_ratio(np.ones(4), None, W)
    with pytest.raises(ValueError, match="vector"):
        stats.estimate_ratio(np.ones((5, 2)), None, W)


def test_standard_error_at_the_level_of_rounding_counts_as_zero():
    # section 4, "p-Wert": "Ist der Standardfehler einer Größe null oder kleiner als 1e-12 des mittleren
    # Betrags ihrer Dokumentwerte, gilt der Perzentil-p-Wert allein."  A constant mean and a ratio whose
    # numerator is the same multiple of the denominator on every document, once exactly and once with
    # rounding-sized wobble: the p-value must not depend on the rounding.
    W = stats.bootstrap_weights(50, 400, seed=0)
    rng = np.random.default_rng(3)
    den = rng.uniform(0.5, 2.0, 50)
    for wobble in (0.0, 1e-15, 1e-14):
        x = np.full(50, 0.3) * (1 + wobble * rng.standard_normal(50))
        mean = stats.estimate_ratio(x, None, W, null=0.10)
        ratio = stats.estimate_ratio(0.3 * den * (1 + wobble * rng.standard_normal(50)), den, W, null=0.10)
        for est in (mean, ratio):
            assert est.value == pytest.approx(0.3, rel=1e-12)
            assert est.p == est.p_percentile == pytest.approx(2 / 401) and np.isnan(est.p_t), wobble
    # above the floor the bootstrap-t p-value takes part again (here: 1e-9 of the mean absolute value)
    x = np.full(50, 0.3) * (1 + 1e-9 * rng.standard_normal(50))
    est = stats.estimate_ratio(x, None, W, null=0.10)
    assert np.isfinite(est.p_t) and est.p == max(est.p_percentile, est.p_t)
    # the floor is relative to the mean absolute document value, on the scale of the quantity
    se = np.sqrt(np.mean((x - x.mean()) ** 2) / 50)
    assert se > stats.SE_FLOOR_REL * np.mean(np.abs(x))


@pytest.mark.parametrize("rel_se", [1.1e-12, 1e-11, 1e-10, 1e-9, 1e-6])
@pytest.mark.parametrize("ratio", [False, True], ids=["mean", "ratio"])
def test_bootstrap_t_just_above_the_floor_does_not_depend_on_rounding(rel_se, ratio):
    # section 4, "p-Wert": above 1e-12 of the mean absolute document value the bootstrap-t p-value takes part.
    # Its replicate standard errors must be the ones of the exact formula, not rounding noise: a quantity
    # 1/rel_se standard errors away from the null has the smallest bootstrap-t p-value, 2 / (reps + 1),
    # as the per-replicate (two-pass) computation gives it.
    n, reps = 200, 2000
    W = stats.bootstrap_weights(n, reps, seed=0)
    rng = np.random.default_rng(3)
    z = rng.standard_normal(n)
    z = (z - z.mean()) / z.std()
    den = rng.uniform(1.0, 2.0, n) if ratio else np.ones(n)
    num = 0.3 * den * (1 + rel_se * np.sqrt(n) * z)
    est = stats.estimate_ratio(num, den if ratio else None, W, null=0.1)
    theta = num.mean() / den.mean()
    se = np.sqrt(np.mean((num - theta * den) ** 2) / n) / den.mean()
    assert se > stats.SE_FLOOR_REL * np.mean(np.abs(num)) / den.mean()
    tb = (W @ num) / (W @ den)
    seb = np.sqrt((W * (num[None, :] - tb[:, None] * den[None, :]) ** 2).sum(axis=1) / n) / (W @ den)
    t, t0 = (tb - theta) / seb, (theta - 0.1) / se
    p_t = min(1.0, 2 * min((np.sum(t <= t0) + 1) / (reps + 1), (np.sum(t >= t0) + 1) / (reps + 1)))
    assert p_t == pytest.approx(2 / (reps + 1))
    assert est.p_t == pytest.approx(p_t) and est.p == pytest.approx(2 / (reps + 1)), (est.p_t, p_t)


def test_bootstrap_t_guards_a_weak_denominator():
    """A ratio whose denominator is barely away from zero: the bootstrap-t test alone rejects far
    too often there, the percentile test alone for skewed means; the larger p-value is at least
    as large as either."""
    rng = np.random.default_rng(2)
    W = stats.bootstrap_weights(80, 1500, seed=0)
    for _ in range(20):
        num, den = rng.normal(0.05, 1.0, 80), rng.normal(0.1, 1.0, 80)
        est = stats.estimate_ratio(num, den, W, null=0.5)
        assert est.p >= est.p_percentile and est.p >= est.p_t


# --------------------------------------------------------------------------- Holm
def test_holm_uses_the_planned_family_size():
    out = stats.holm({"a": 0.0005, "b": 0.02, "c": 0.03}, family_size=52)
    assert np.isclose(out["a"]["p_adj"], 52 * 0.0005) and out["a"]["reject"]
    assert np.isclose(out["b"]["p_adj"], 1.0) and not out["b"]["reject"]     # 51 * 0.02 capped at 1
    small = stats.holm({"a": 0.0005, "b": 0.02, "c": 0.03}, family_size=3)
    assert small["b"]["reject"] and small["c"]["reject"]                     # the same p-values in a family of 3
    with pytest.raises(TypeError):
        stats.holm({"a": 0.01})                                              # the family size is never implied
    with pytest.raises(ValueError, match="family"):
        stats.holm({"a": 0.01, "b": 0.02}, family_size=1)


def test_holm_keeps_tests_that_could_not_be_computed():
    out = stats.holm({"a": 0.001, "b": float("nan"), "c": None}, family_size=3)
    assert out["a"]["reject"] and np.isclose(out["a"]["p_adj"], 0.003)       # still multiplied by 3
    assert not out["b"]["reject"] and np.isnan(out["b"]["p_adj"]) and not out["c"]["reject"]


def test_holm_is_strict_and_monotone():
    assert not stats.holm({"a": 0.05 / 4}, family_size=4)["a"]["reject"]     # p_adj == alpha does not reject
    assert stats.holm({"a": 0.049 / 4}, family_size=4)["a"]["reject"]
    out = stats.holm({"a": 0.01, "b": 0.011, "c": 0.5}, family_size=3)
    assert out["a"]["p_adj"] <= out["b"]["p_adj"] <= out["c"]["p_adj"]
    assert np.isclose(out["b"]["p_adj"], 0.03)                               # max(3 * 0.01, 2 * 0.011)
    tie = stats.holm({"y": 0.01, "x": 0.01}, family_size=2)                  # ties broken by key, same result
    assert np.isclose(tie["x"]["p_adj"], 0.02) and np.isclose(tie["y"]["p_adj"], 0.02)


def test_established_needs_rejection_and_the_claimed_side():
    est = stats.Estimate(0.2, 0.1, 0.3, 0.001, 0.05, 1000)
    row = {"reject": True}
    assert stats.established(est, row, ">") and not stats.established(est, row, "<")
    assert not stats.established(est, {"reject": False}, ">")
    assert not stats.established(stats.not_computable(), row, ">")
    with pytest.raises(ValueError):
        stats.established(est, row, ">=")


# --------------------------------------------------------------------------- medians over links
def test_lower_median():
    assert stats.lower_median(np.array([3.0, 1.0, 2.0])) == 2.0
    assert stats.lower_median(np.array([4.0, 1.0, 3.0, 2.0])) == 2.0         # even count: the lower middle value
    assert stats.lower_median(np.array([1.0, 2.0, 3.0]), np.array([1.0, 1.0, 5.0])) == 3.0
    assert stats.lower_median(np.array([1.0, np.inf, np.nan, 2.0])) == 1.0   # undefined values are ignored
    assert stats.lower_median(np.array([5.0, 1.0]), np.array([0.0, 1.0])) == 1.0
    assert np.isnan(stats.lower_median(np.array([np.nan])))


def test_boot_median_over_links_resamples_documents():
    rng = np.random.default_rng(3)
    n_docs, n_links = 12, 400
    values = rng.integers(1, 40, n_links).astype(float)         # counts, as n80
    values[::37] = np.nan                                       # undefined on some links
    link_doc = rng.integers(0, n_docs, n_links)
    W = stats.bootstrap_weights(n_docs, 300, seed=0)
    point, reps = stats.boot_median_over_links(values, link_doc, W)
    assert point == stats.lower_median(values) and reps.shape == (300,)
    counts = np.round(W * n_docs).astype(int)
    for r in (0, 99, 299):
        assert reps[r] == stats.lower_median(values, counts[r][link_doc].astype(float))


def test_boot_median_with_more_distinct_values_than_bins():
    rng = np.random.default_rng(4)
    n_docs, n_links = 20, 20000
    values, link_doc = rng.lognormal(0, 1, n_links), rng.integers(0, n_docs, n_links)
    W = stats.bootstrap_weights(n_docs, 50, seed=0)
    point, reps = stats.boot_median_over_links(values, link_doc, W, max_bins=512)
    exact = stats.lower_median(values)
    rank = lambda v: (values <= v).mean()                       # noqa: E731
    assert abs(rank(point) - rank(exact)) <= 1 / 512 + 1e-9     # exact up to one bin
    counts = np.round(W * n_docs).astype(int)
    for r in (0, 49):
        w = counts[r][link_doc].astype(float)
        ref = stats.lower_median(values, w)
        assert abs(rank(reps[r]) - rank(ref)) <= 2 / 512


def test_boot_median_edge_cases():
    W = stats.bootstrap_weights(3, 20, seed=0)
    point, reps = stats.boot_median_over_links(np.array([np.nan, np.inf]), np.array([0, 1]), W)
    assert np.isnan(point) and np.isnan(reps).all()
    with pytest.raises(ValueError, match="document index"):
        stats.boot_median_over_links(np.array([1.0]), np.array([3]), W)
    point, reps = stats.boot_median_over_links(np.array([1.0, 2.0]), np.array([0, 0]), W)   # links in one document
    assert point == 1.0
    never = np.round(W[:, 0] * 3) == 0
    assert np.isnan(reps[never]).all() and (reps[~never] == 1.0).all()


# --------------------------------------------------------------------------- seeds
def test_t_critical():
    assert stats.t_critical(2) == 4.303 and stats.t_critical(4) == 2.776 and stats.t_critical(1000) == 1.960
    with pytest.raises(ValueError):
        stats.t_critical(0)


def test_seed_criterion_needs_all_three_parts():
    met = stats.seed_criterion([0.200, 0.205, 0.195], [0.170, 0.176, 0.166])
    assert met["met"] and met["consistent_sign"] and met["exceeds_within_sd"] and met["paired_t"]
    assert met["n_seeds"] == 3 and np.isclose(met["diff"], 0.0293333333)
    # a gap of 0.02 in every seed, but the seeds differ among themselves by more (wording of the brief)
    spread = stats.seed_criterion([0.200, 0.230, 0.260], [0.180, 0.210, 0.240])
    assert spread["consistent_sign"] and not spread["exceeds_within_sd"] and spread["met"] is False
    assert np.isclose(spread["sd_within"], 0.03)
    # one seed points the other way
    sign = stats.seed_criterion([1.0, 1.0, 1.0], [0.0, 0.0, 1.5])
    assert not sign["consistent_sign"] and sign["met"] is False
    # large mean difference, but the seed differences scatter too much for the paired test
    noisy = stats.seed_criterion([1.00, 1.01, 0.99], [0.95, 0.60, 0.90])
    assert noisy["consistent_sign"] and noisy["exceeds_within_sd"] is not None and noisy["paired_t"] is False
    assert noisy["met"] is False


def test_seed_criterion_is_symmetric_and_reports_what_it_cannot_evaluate():
    a, b = [0.200, 0.205, 0.195], [0.170, 0.176, 0.166]
    assert stats.seed_criterion(b, a)["met"] and stats.seed_criterion(b, a)["diff"] < 0
    one = stats.seed_criterion([1.0], [0.0])
    assert one["met"] is None and one["n_seeds"] == 1 and one["diff"] == 1.0
    assert stats.seed_criterion([1.0, np.nan], [0.0, 0.0])["met"] is None
    assert stats.seed_criterion([1.0, 1.0], [1.0, 1.0])["met"] is False      # no difference at all
    with pytest.raises(ValueError):
        stats.seed_criterion([1.0, 2.0], [1.0])


def test_seed_criterion_mode_vorzeichen_t_drops_only_the_wording_of_the_brief():
    # section 13, "Seed-Kriterium": "nur Vorzeichen und gepaarter t-Test".  A gap of 0.02 in every
    # seed, seeds 0.03 apart: d = 0.02 per seed, so sd(d) = 0 and the paired t-test holds, while
    # |mean(d)| = 0.02 < sd_within = sqrt((0.03² + 0.03²) / 2) = 0.03 fails the wording of the brief
    a, b = [0.200, 0.230, 0.260], [0.180, 0.210, 0.240]
    plus, t = stats.seed_criterion(a, b), stats.seed_criterion(a, b, mode="vorzeichen_t")
    for res in (plus, t):              # all three parts are reported in both modes, with the same values
        assert res["consistent_sign"] is True and res["exceeds_within_sd"] is False and res["paired_t"] is True
        assert np.isclose(res["sd_within"], 0.03) and np.isclose(res["diff"], 0.02)
    assert plus["mode"] == "wortlaut_plus" and plus["met"] is False
    assert t["mode"] == "vorzeichen_t" and t["met"] is True
    assert stats.seed_criterion(a, b, mode="wortlaut_plus") == plus
    # the other two parts still count: one seed the other way, or a paired test that fails
    sign = stats.seed_criterion([1.0, 1.0, 1.0], [0.0, 0.0, 1.5], mode="vorzeichen_t")
    assert sign["consistent_sign"] is False and sign["met"] is False
    noisy = stats.seed_criterion([1.00, 1.01, 0.99], [0.95, 0.60, 0.90], mode="vorzeichen_t")
    assert noisy["paired_t"] is False and noisy["met"] is False
    # a criterion that cannot be evaluated stays None
    one = stats.seed_criterion([1.0], [0.0], mode="vorzeichen_t")
    assert one["met"] is None and one["mode"] == "vorzeichen_t"
    with pytest.raises(ValueError, match="wortlaut_plus.*vorzeichen_t"):
        stats.seed_criterion(a, b, mode="t")


def test_seed_criterion_mode_vorzeichen_t_keeps_the_sign_where_the_paired_test_holds():
    # section 13, "Seed-Kriterium": "nur Vorzeichen und gepaarter t-Test" drops clause 2 alone; the sign
    # clause stays (review of wave 3b, R-T1).  With three seeds one difference of the other sign always fails the
    # paired test as well; with five it need not.  a = [1, 1, 1, 1, 0], b = [0, 0, 0, 0, 0.01]: d = [1, 1, 1, 1,
    # -0.01], mean(d) = 0.798, sd(d) = sqrt(0.81608 / 4) = 0.45168..., and the paired test holds:
    # 0.798 > t(0.975, 4) * 0.45168 / sqrt(5) = 2.776 * 0.20200 = 0.5608.  The pooled within-SD is
    # sqrt((0.2 + 0.00002) / 2) = 0.31624 < 0.798.  Only the sign fails, so the criterion is not met in either mode.
    a, b = [1.0, 1.0, 1.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.01]
    for mode in stats.SEED_CRITERION_MODES:
        res = stats.seed_criterion(a, b, mode=mode)
        assert res["n_seeds"] == 5 and res["mode"] == mode
        assert np.isclose(res["diff"], 0.798, rtol=0, atol=1e-12)
        assert np.isclose(res["sd_paired"], np.sqrt(0.81608 / 4), rtol=1e-12)
        assert np.isclose(res["sd_within"], np.sqrt((0.2 + 0.00002) / 2), rtol=1e-12)
        assert res["t_critical"] == 2.776
        assert res["consistent_sign"] is False and res["exceeds_within_sd"] is True and res["paired_t"] is True
        assert res["met"] is False, res
    # the same differences without the one of the other sign: met in both modes
    for mode in stats.SEED_CRITERION_MODES:
        assert stats.seed_criterion(a[:4], b[:4], mode=mode)["met"] is True


def test_seed_criterion_false_positive_rate_is_bounded():
    rng = np.random.default_rng(0)
    hits = sum(bool(stats.seed_criterion(rng.normal(size=3), rng.normal(size=3))["met"]) for _ in range(4000))
    assert hits / 4000 < 0.07                                   # simulated value: 0.043


def test_every_seed():
    assert stats.every_seed([0.2, 0.3], ">", 0.1) is True
    assert stats.every_seed([0.2, 0.05], ">", 0.1) is False
    assert stats.every_seed([0.2, 0.3], "<", [0.25, 0.35]) is True
    assert stats.every_seed([0.1], ">=", 0.1) is True and stats.every_seed([0.1], ">", 0.1) is False
    assert stats.every_seed([0.2, np.nan], ">", 0.1) is None and stats.every_seed([], ">", 0.1) is None
    with pytest.raises(ValueError):
        stats.every_seed([0.2], "==", 0.1)
