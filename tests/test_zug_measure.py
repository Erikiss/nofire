"""Known answers for the replay and for the two stop rules."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from conftest import make_arm_weights, make_session
from dauerfeuer import evaluate, precision
from dauerfeuer.zug_measure import (batch, budget, check_control, count, dense_summary,
                                    replay, sparse_links)


def test_window_zero_matches_reference_and_resumes(tmp_path):
    sess = make_session(tmp_path)
    arm = make_arm_weights(sess, 0, sess.cfg.arm("A3"))
    groups = {"all": [0, 1, 2, 3], "same": [0, 1, 2, 3], "no": [], "two": [1, 3]}
    path = tmp_path / "check"
    result = replay(sess, arm, path, {}, links=True, groups=groups)
    with precision.measurement_mode():
        ref = evaluate._fidelity_batch(sess, arm, sess.pool.eval_windows(0))
    np.testing.assert_allclose(result["kn_all"], ref["kl_next"].mean(-1), atol=1e-6)
    np.testing.assert_allclose(result["ka"], ref["kl_attn"].mean(-1), atol=1e-6)
    np.testing.assert_allclose(result["kn_same"], result["kn_all"], atol=1e-10)
    np.testing.assert_allclose(result["kn_no"], 0., atol=1e-8)
    assert (result["kn_two"] > 0.).all()
    assert result["n80"].size > 0
    assert len(result["n80"]) == len(result["cancellation"])
    summary = dense_summary(result, {"all": groups["all"]})
    assert sum(s["count"] for s in summary["all"].values()) == count(result)
    with precision.measurement_mode():
        masked = sparse_links(sess, arm, {s: np.ones_like(result["rate_" + s]) for s in ("q", "k")})
        direct = batch(sess, arm, sess.pool.eval_windows(0), 0, groups, split=False)
    assert np.isnan(masked["n80"]).all() and np.isnan(masked["cancellation"]).all()
    np.testing.assert_allclose(direct["ka"], result["ka"], atol=1e-6)
    again = replay(sess, arm, path, {}, links=True, groups=groups)
    for key in result:
        np.testing.assert_array_equal(again[key], result[key])
    with pytest.raises(ValueError, match="Changed"):
        replay(sess, arm, path, {"changed": 1}, groups=groups)
    (path / "0000.npz").write_bytes(b"oops")
    with pytest.raises(ValueError, match="Changed"):
        replay(sess, arm, path, {}, groups=groups)


def test_control_and_budget():
    ref = dict(ka=np.array([.10, .20]), dense_q=np.ones(5), dense_k=np.ones(5),
               rate_q=np.full((2, 10), .1), rate_k=np.full((2, 10), .1))
    at_limit = dict(ref, ka=ref["ka"] + .003, dense_q=np.ones(4))
    check_control(at_limit, ref, "A2")
    for bad in [dict(ref, ka=ref["ka"] + .003001), dict(ref, dense_k=np.ones(7))]:
        with pytest.raises(RuntimeError, match="Stop"):
            check_control(bad, ref, "L0")
    meta = dict(budget={s: dict(target=[.1, .1]) for s in "qk"},
                heldout_rates={s: dict(rate_head=[.09, .1]) for s in "qk"})
    values = dict(ref, rate_q=ref["rate_q"] * 1.06)
    result = budget(values, ref, meta)
    assert not result["q"]["within"] and result["k"]["within"]
    assert result["q"]["window"] == pytest.approx(.06)
    assert result["k"]["stream"] == pytest.approx(-.05)
    meta["heldout_rates"]["k"]["rate_head"] = [.08, .111]
    assert not budget(values, ref, meta)["k"]["within"]
