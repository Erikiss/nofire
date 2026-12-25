"""Losses, measurement numerics, token pool and session plumbing."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from conftest import make_pool, make_session, tiny_cfg
from dauerfeuer import losses, measure
from dauerfeuer.pool import TokenPool


def test_pattern_kl_zero_and_positive():
    T = 6
    mask = torch.ones(T, T, dtype=torch.bool).tril()
    a = torch.log_softmax(torch.randn(2, 3, T, T).masked_fill(~mask, float("-inf")), -1)
    b = torch.log_softmax(torch.randn(2, 3, T, T).masked_fill(~mask, float("-inf")), -1)
    assert losses.pattern_kl(a, a).abs().max() < 1e-6
    kl = losses.pattern_kl(a, b)
    assert kl.shape == (2, 3, T) and (kl >= -1e-6).all() and kl[..., 0].abs().max() < 1e-6
    assert torch.allclose(measure.pattern_kl64(a, b).float(), kl, atol=1e-5)


def test_hinges_have_equal_force_per_neuron():
    H, M = 2, 5
    rates = torch.full((H, M), 0.3)
    bias = torch.zeros(H, M, requires_grad=True)
    losses.cap_hinge(rates, bias, 0.1).backward()
    g_cap = bias.grad.clone()
    assert torch.allclose(g_cap, torch.full((H, M), 2 * 0.2))
    bias.grad = None
    losses.budget_hinge(rates, bias, torch.full((H,), 0.1)).backward()
    assert torch.allclose(bias.grad, g_cap)
    # below the limit nothing is pushed
    bias.grad = None
    (losses.cap_hinge(rates, bias, 0.5) + losses.budget_hinge(rates, bias, torch.full((H,), 0.5))).backward()
    assert bias.grad.abs().max() == 0


def test_budget_hinge_allows_dense_neurons_within_budget():
    rates = torch.tensor([[0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])  # mean 0.09
    bias = torch.zeros(1, 10, requires_grad=True)
    assert float(losses.budget_hinge(rates, bias, torch.tensor([0.1]))) == 0.0
    assert float(losses.cap_hinge(rates, bias, 0.1)) == pytest.approx(0.64)


def test_two_sided_budget_pulls_from_below():
    rates = torch.tensor([[0.0, 0.0, 0.1, 0.1], [0.2, 0.2, 0.2, 0.2]])  # head means 0.05 and 0.2
    bias = torch.zeros(2, 4, requires_grad=True)
    budget = torch.tensor([0.1, 0.1])
    assert float(losses.budget_hinge(rates, bias, budget)) == pytest.approx(4 * 0.1 ** 2)
    two = losses.budget_hinge(rates, bias, budget, two_sided=True)
    assert float(two) == pytest.approx(4 * (0.05 ** 2 + 0.1 ** 2))
    two.backward()
    # d/d bias_j = 2 (rbar - budget): the head under its budget is pushed up, the other down
    assert torch.allclose(bias.grad[0], torch.full((4,), -0.1))
    assert torch.allclose(bias.grad[1], torch.full((4,), 0.2))


def test_identity_straight_through_reaches_the_weights_along_the_input_mean():
    """With the mean pre-activation as the carrier of the straight-through gradient, an
    over-cap neuron's weights get the gradient 2 (r - cap) * mean(x): the weights cannot
    rebuild the offset that the hinge takes out of the threshold."""
    torch.manual_seed(0)
    N, d, H, M = 64, 6, 1, 3
    x = torch.randn(N, d) + torch.tensor([2.0, -1.0, 0.0, 0.5, 0.0, 1.0])
    W = torch.randn(H * M, d, requires_grad=True)
    b = torch.zeros(H * M, requires_grad=True)
    pre = (x @ W.T + b).view(1, N, H, M)  # [B, T, H, M]
    rates = torch.tensor([[0.3, 0.05, 0.2]])
    losses.cap_hinge(rates, pre.mean((0, 1)), 0.1).backward()
    xbar = x.mean(0)
    assert torch.allclose(W.grad[0], 2 * 0.2 * xbar, atol=1e-6)
    assert W.grad[1].abs().max() == 0
    assert torch.allclose(W.grad[2], 2 * 0.1 * xbar, atol=1e-6)
    assert torch.allclose(b.grad, torch.tensor([0.4, 0.0, 0.2]), atol=1e-6)


def test_budget_ramp():
    tgt, start = torch.tensor([0.05]), torch.tensor([0.5])
    assert float(losses.budget_at(0, 100, tgt, start, 0.0)) == pytest.approx(0.05)
    assert float(losses.budget_at(0, 100, tgt, start, 0.5)) == pytest.approx(0.5)
    assert float(losses.budget_at(25, 100, tgt, start, 0.5)) == pytest.approx(0.275)
    assert float(losses.budget_at(50, 100, tgt, start, 0.5)) == pytest.approx(0.05)
    assert float(losses.budget_at(99, 100, tgt, start, 0.5)) == pytest.approx(0.05)


def test_kl_from_logits_matches_definition():
    a, b = torch.randn(2, 4, 11), torch.randn(2, 4, 11)
    kl = measure.kl_from_logits(a, b)
    pa, pb = torch.softmax(a.double(), -1), torch.softmax(b.double(), -1)
    assert torch.allclose(kl, (pa * (pa / pb).log()).sum(-1), atol=1e-12)
    assert measure.kl_from_logits(a, a).abs().max() == 0


def test_surprisal_and_entropy_alignment():
    logits = torch.randn(1, 5, 7)
    ids = torch.randint(0, 7, (1, 5))
    s, h = measure.surprisal_and_prior_entropy(logits, ids)
    assert torch.isnan(s[0, 0]) and torch.isnan(h[0, 0])
    lp = torch.log_softmax(logits.double(), -1)
    assert float(s[0, 3]) == pytest.approx(float(-lp[0, 2, ids[0, 3]]))
    assert float(h[0, 3]) == pytest.approx(float(-(lp[0, 2].exp() * lp[0, 2]).sum()))


def test_centered_scores():
    s = torch.randn(2, 5, 5)
    c, mask = measure.centered(s)
    assert mask.sum() == 15
    assert c.sum(-1).abs().max() < 1e-5 and (c[..., ~mask] == 0).all()
    c1, mask1 = measure.centered(s, key_min=1)
    assert (c1[..., 0, :] == 0).all() and (c1[..., :, 0] == 0).all() and c1.sum(-1).abs().max() < 1e-5


def test_strong_links_filter():
    T = 12
    logp = torch.full((1, 2, T, T), -20.0)
    logp[0, 0, 10, 3] = np.log(0.5)   # counts
    logp[0, 0, 4, 2] = np.log(0.9)    # query too early
    logp[0, 1, 11, 0] = np.log(0.9)   # sink position
    logp[0, 1, 9, 8] = np.log(0.29)   # too weak
    links = measure.strong_links(logp, 0.3, 8, True)
    assert links.tolist() == [[0, 0, 10, 3]]
    assert len(measure.strong_links(logp, 0.3, 8, False)) == 2


def test_pool_roundtrip_and_orders(tmp_path):
    pool = make_pool()
    pool.save(tmp_path / "p")
    back = TokenPool.load(tmp_path / "p")
    assert back.n_train == pool.n_train and np.array_equal(np.asarray(back.train), pool.train)
    idx = np.array([5, 1, 9])
    assert torch.equal(back.train_batch(idx), torch.from_numpy(pool.train[idx].astype(np.int64)))
    assert back.eval_windows(16).shape == (5, 32)
    assert torch.equal(back.eval_windows(16)[:, 0], torch.from_numpy(pool.eval_docs[:, 16].astype(np.int64)))
    with pytest.raises(ValueError):
        back.eval_windows(40)
    assert sorted(pool.order(0).tolist()) == list(range(pool.n_train))
    assert not np.array_equal(pool.order(0), pool.order(1)) and np.array_equal(pool.order(3), pool.order(3))
    assert len(set(pool.calib_indices(0, 8).tolist())) == 8


def test_session_and_xstats(tmp_path):
    sess = make_session(tmp_path)
    ids = sess.pool.stream_val_ids()
    st = measure.load_or_compute_xstats(sess.paths.xstats_npz, sess.model, sess.adapter, ids, batch=4)
    x = sess.adapter.capture_x(sess.model, ids).double().reshape(-1, sess.adapter.geometry.d_model)
    assert np.allclose(st["mean"], x.mean(0).numpy(), atol=1e-8)
    assert np.allclose(st["cov"], np.cov(x.numpy().T, bias=True), atol=1e-8)
    again = measure.load_or_compute_xstats(sess.paths.xstats_npz, sess.model, sess.adapter, ids)
    assert np.array_equal(again["cov"], st["cov"])
    nat = measure.native_pass(sess.model, sess.adapter, ids[:2])
    out2 = measure.logits_with(sess.model, sess.adapter, ids[:2], lambda x_: sess.adapter.attend_native(x_)["out"])
    assert float(measure.kl_from_logits(nat["logits"], out2).max()) < 1e-8


def test_config_mismatch_is_refused(tmp_path):
    from dauerfeuer.session import record_config

    sess = make_session(tmp_path)
    other = tiny_cfg(seeds=(0,))
    with pytest.raises(RuntimeError):
        record_config(other, sess.paths)


def test_pool_content_hash_and_data_root_override(tmp_path, monkeypatch):
    from conftest import make_pool
    from dauerfeuer.paths import DATA_ROOT_ENV, RunPaths
    from dauerfeuer.pool import TokenPool

    pool = make_pool()
    pool.save(tmp_path / "p")
    loaded = TokenPool.load(tmp_path / "p")
    h = loaded.manifest["content_sha256"]
    assert set(h) == {"train", "stream_val", "eval_docs"} and all(len(v) == 64 for v in h.values())
    other = make_pool(seed=1)
    other.save(tmp_path / "q")
    assert TokenPool.load(tmp_path / "q").manifest["content_sha256"]["eval_docs"] != h["eval_docs"]
    paths = RunPaths.make(tmp_path / "out", "x")
    assert paths.data_root == tmp_path / "out" / "data"
    monkeypatch.setenv(DATA_ROOT_ENV, str(tmp_path / "elsewhere"))
    assert paths.data_root == tmp_path / "elsewhere"


def _design_cfg(**design):
    from conftest import tiny_arms, tiny_cfg
    from dauerfeuer.config import DesignCfg

    cfg = tiny_cfg(arms=tiny_arms())
    cfg.design = DesignCfg(**design)
    return cfg


def test_design_roles_are_checked_against_the_arm_definitions():
    from dauerfeuer.config import ConfigError

    good = dict(cap="A1", budget="A2", budget_dense_start="A2dense", bias="A3", path={2: "A4r2"},
                capacity={2: "K2"}, linear="LIN")
    cfg = _design_cfg(**good)
    cfg.validate()
    assert cfg.design.path == {2: "A4r2"} and set(cfg.design.named_arms()) == set(a.name for a in cfg.arms)
    for bad in (dict(good, cap="A3"),                    # the cap arm must not carry a dense path
                dict(good, budget="A2dense", budget_dense_start=None),   # a dense start is not "Arm 2"
                dict(good, bias="A4r2", path={}, capacity={}),            # rank-2 arm is not the bias arm
                dict(good, path={4: "A4r2"}, capacity={}),                # wrong rank
                dict(good, capacity={2: "A4r2"}, path={2: "A4r2"}),       # one arm, two roles
                dict(good, capacity={4: "K2"}),                           # no path arm of that rank
                dict(good, linear="A1", cap="A1"),
                dict(good, budget="nope"),
                dict(budget="A2"),                                        # roles need the cap arm
                dict(good, alt_cap="A1")):                                # pair incomplete
        with pytest.raises(ConfigError):
            _design_cfg(**bad).validate()


def test_design_survives_yaml_and_capacity_arithmetic(tmp_path):
    from dauerfeuer.config import config_to_dict, load_config

    (tmp_path / "c.yaml").write_text("""
name: d
model: {name: m, layer: 1}
data: {dataset: ds}
arms:
  - {name: A1, rate_cap: 0.07}
  - {name: A3, rate_cap: 0.07, static_bias: true}
  - {name: A4r1, rate_cap: 0.07, static_bias: true, dense_rank: 1}
  - {name: K0, rate_cap: 0.07, extra_neurons: 1}
  - {name: K1, rate_cap: 0.07, extra_neurons: 2}
  - {name: A1c5, rate_cap: 0.05}
  - {name: A2c5, rate_cap: null, budget_from: A1c5}
design: {cap: A1, bias: A3, path: {1: A4r1}, capacity: {0: K0, 1: K1}, alt_cap: A1c5, alt_budget: A2c5}
""")
    cfg = load_config(tmp_path / "c.yaml")
    assert cfg.design.capacity == {0: "K0", 1: "K1"} and cfg.design.alt_budget == "A2c5"
    assert config_to_dict(cfg)["design"]["path"] == {1: "A4r1"}
    # pythia-410m: d_model 1024, d_head 64
    assert cfg.neuron_parameters(1024, 64) == 1089
    assert [cfg.path_parameters(r, 1024, 64) for r in (0, 1, 2, 4, 8)] == [64, 1152, 2240, 4416, 8768]


def test_design_pilot_groups_and_reference():
    from dauerfeuer.config import ConfigError, DesignCfg

    cfg = _design_cfg(pilot_groups={"cap": ["A1", "K2"]}, reference={"kl_next": 0.0062, "tolerance_factor": 3},
                      calibration="other_experiment")
    cfg.validate()
    assert cfg.design.reference == {"kl_next": 0.0062, "tolerance_factor": 3.0}
    with pytest.raises(ConfigError):
        _design_cfg(pilot_groups={"cap": ["A1", "missing"]}).validate()
    with pytest.raises(ConfigError):
        DesignCfg(pilot_groups={"cap": []})
    with pytest.raises(ConfigError):
        DesignCfg(reference={"kl_next": "small"})
