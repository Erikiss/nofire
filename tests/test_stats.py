"""Bootstrap, Holm, seed criterion and the decision rule."""

from __future__ import annotations

import numpy as np
import pytest

from dauerfeuer import stats, verdict
from dauerfeuer.stats import FAIL, NA, PASS, UNCLEAR


def test_bootstrap_weights_are_document_resamples():
    W = stats.bootstrap_weights(7, 500, seed=3)
    assert W.shape == (500, 7) and np.allclose(W.sum(1), 1.0)
    assert np.allclose(W * 7, np.round(W * 7))                 # integer counts
    assert np.array_equal(W, stats.bootstrap_weights(7, 500, seed=3))
    assert not np.array_equal(W, stats.bootstrap_weights(7, 500, seed=4))
    assert abs(W.mean() - 1 / 7) < 1e-12
    assert abs((W == 0).mean() - (6 / 7) ** 7) < 0.03          # share of documents not drawn


def test_boot_mean_matches_explicit_resampling():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(9, 3))
    W = stats.bootstrap_weights(9, 50, seed=1)
    got = stats.boot_mean(x, W)
    counts = np.round(W * 9).astype(int)
    for r in (0, 17, 49):
        idx = np.repeat(np.arange(9), counts[r])
        assert np.allclose(got[r], x[idx].mean(0))
    with pytest.raises(ValueError):
        stats.boot_mean(x[:5], W)


def test_boot_ratio_shares_the_resample_between_numerator_and_denominator():
    num, den = np.array([1.0, 2.0, 3.0, 4.0]), np.array([2.0, 4.0, 6.0, 8.0])
    W = stats.bootstrap_weights(4, 200, seed=0)
    assert np.allclose(stats.boot_ratio(num, den, W), 0.5)     # exact in every replicate
    assert np.isnan(stats.boot_ratio(num, np.zeros(4), W)).all()


def test_estimate_interval_and_p_value():
    rng = np.random.default_rng(1)
    boot = rng.normal(1.0, 0.1, size=9999)
    e = stats.estimate(1.0, boot)
    assert 0.78 < e.lo < 0.83 and 1.17 < e.hi < 1.22 and e.p == pytest.approx(2 / 10000)
    assert stats.estimate(1.0, boot, null=1.0).p > 0.9
    assert stats.estimate(1.0, boot, null=0.5).p == pytest.approx(2 / 10000)
    assert 0.01 < stats.estimate(1.0, boot, null=0.8).p < 0.08          # two-sided, about 2 sigma
    empty = stats.estimate(float("nan"), np.array([np.nan]))
    assert np.isnan(empty.lo) and empty.n_boot == 0


def test_weighted_median_and_link_bootstrap():
    assert stats.weighted_median(np.array([3.0, 1.0, 2.0]), np.ones(3)) == 2.0
    assert stats.weighted_median(np.array([3.0, 1.0, 2.0]), np.array([5.0, 1.0, 1.0])) == 3.0
    assert np.isnan(stats.weighted_median(np.array([1.0]), np.array([0.0])))
    values = np.array([1.0, 1.0, 1.0, 10.0, 10.0, np.nan])
    link_doc = np.array([0, 0, 0, 1, 1, 1])
    W = stats.bootstrap_weights(2, 400, seed=0)
    med = stats.boot_median_over_links(values, link_doc, W)
    counts = np.round(W * 2).astype(int)
    expect = np.where(counts[:, 0] * 3 >= counts[:, 1] * 2, 1.0, 10.0)   # weight 3c0 on 1.0 vs 2c1 on 10.0
    assert np.array_equal(med, expect) and set(med) == {1.0, 10.0}
    assert stats.boot_median_over_links(values, link_doc, W, max_cells=50).shape == (10,)


def test_holm_step_down():
    out = stats.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": float("nan")})
    assert out["a"]["p_adj"] == pytest.approx(0.03) and out["a"]["reject"]
    assert out["c"]["p_adj"] == pytest.approx(0.06) and not out["c"]["reject"]
    assert out["b"]["p_adj"] == pytest.approx(0.06) and not out["b"]["reject"]       # monotone
    assert out["d"]["reject"] is None
    strict = stats.holm({"a": 0.01, "b": 0.04}, family_size=10)
    assert strict["a"]["p_adj"] == pytest.approx(0.10) and not strict["a"]["reject"]


def test_seed_criterion():
    ok = stats.seed_criterion(np.array([1.0, 1.1, 0.9]), np.array([0.5, 0.6, 0.45]))
    assert ok["state"] == PASS and ok["consistent_sign"] and ok["diff"] == pytest.approx(0.4833333)
    noisy = stats.seed_criterion(np.array([1.0, 2.0, 0.0]), np.array([0.5, 1.6, 0.2]))
    assert noisy["state"] == FAIL and not noisy["consistent_sign"]
    small = stats.seed_criterion(np.array([1.0, 2.0, 3.0]), np.array([0.9, 1.9, 2.9]))
    assert small["state"] == FAIL and small["consistent_sign"] and not small["exceeds"]   # 0.1 << 2 * 1.0
    assert small["sd_paired"] == pytest.approx(0.0, abs=1e-12)
    assert stats.seed_criterion(np.array([1.0]), np.array([0.5]))["state"] == NA


def _all(keys, state=PASS, **over):
    return {k: over.get(k, state) for k in keys}


def test_decision_rule():
    C, K, R = verdict.CHAIN, verdict.CONDITIONS, verdict.ROBUSTNESS
    assert verdict.decide(_all(C), _all(K), _all(R))["verdict"] == verdict.JA
    # the measuring chain comes first, whatever the conditions say
    for state in (FAIL, UNCLEAR, NA):
        out = verdict.decide(_all(C, calibration=state), _all(K), _all(R))
        assert out["verdict"] == verdict.UNDECIDED and "Kalibrierung" in out["reasons"][0]
        assert verdict.decide(_all(C, noise_floor=state), _all(K, gap=FAIL), _all(R))["verdict"] == verdict.UNDECIDED
    # one confidently failed condition is a "nein"; downstream conditions are then "na"
    out = verdict.decide(_all(C), _all(K, NA, dauerfeuer=FAIL), _all(R))
    assert out["verdict"] == verdict.NEIN and len(out["reasons"]) == 1
    assert verdict.decide(_all(C), _all(K, beats_capacity=FAIL), _all(R))["verdict"] == verdict.NEIN
    assert verdict.decide(_all(C), _all(K, same_subspace=FAIL, recovery=UNCLEAR), _all(R))["verdict"] == verdict.NEIN
    # unclear without any failure is not a "ja"
    assert verdict.decide(_all(C), _all(K, recovery=UNCLEAR), _all(R))["verdict"] == verdict.UNDECIDED
    assert verdict.decide(_all(C), _all(K, same_subspace=NA), _all(R))["verdict"] == verdict.UNDECIDED
    # a contradiction under other thresholds undoes both a "ja" and a "nein"
    assert verdict.decide(_all(C), _all(K), _all(R, thresholds=FAIL))["verdict"] == verdict.UNDECIDED
    assert verdict.decide(_all(C), _all(K, gap=FAIL), _all(R, windows=FAIL))["verdict"] == verdict.UNDECIDED
    # robustness checks that were not run are caveats, not vetoes
    out = verdict.decide(_all(C), _all(K), _all(R, thresholds=NA))
    assert out["verdict"] == verdict.JA and len(out["caveats"]) == 1
    with pytest.raises(ValueError):
        verdict.decide(_all(C), _all(K[:-1]), _all(R))
    with pytest.raises(ValueError):
        verdict.decide(_all(C), _all(K, gap="maybe"), _all(R))


def test_all_states():
    assert stats.all_states([PASS, PASS]) == PASS and stats.all_states([PASS, UNCLEAR]) == UNCLEAR
    assert stats.all_states([PASS, NA]) == UNCLEAR and stats.all_states([UNCLEAR, FAIL]) == FAIL
    assert stats.all_states([]) == NA
