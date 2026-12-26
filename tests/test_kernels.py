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
design: {kind: exploratory, cap: A1, bias: A3, path: {1: A4r1}, capacity: {0: K0, 1: K1}, alt_cap: A1c5, alt_budget: A2c5}
""")
    cfg = load_config(tmp_path / "c.yaml")
    assert cfg.design.capacity == {0: "K0", 1: "K1"} and cfg.design.alt_budget == "A2c5"
    assert config_to_dict(cfg)["design"]["path"] == {1: "A4r1"}
    # pythia-410m: d_model 1024, d_head 64
    assert cfg.neuron_parameters(1024, 64) == 1089
    assert [cfg.path_parameters(r, 1024, 64) for r in (0, 1, 2, 4, 8)] == [64, 1152, 2240, 4416, 8768]


def test_design_reference_and_calibration():
    from dauerfeuer.config import ConfigError, DesignCfg

    cfg = _design_cfg(reference={"kl_next": 0.0062, "tolerance_factor": 3}, calibration="other_experiment")
    cfg.validate()
    assert cfg.design.reference == {"kl_next": 0.0062, "tolerance_factor": 3.0}
    assert cfg.design.calibration == "other_experiment"
    with pytest.raises(ConfigError):
        DesignCfg(reference={"kl_next": "small"})


# ---------------------------------------------------------------------------- adapter self-check (wave 2b)
def _counting_adapters(monkeypatch, calls: list):
    """``session.make_adapter`` whose adapters count their ``self_check`` calls in ``calls``."""
    from dauerfeuer import session as S

    real_make = S.make_adapter

    def make(model, layer):
        ad = real_make(model, layer)
        real = ad.self_check

        def counted(m, ids):
            calls.append(tuple(ids.shape))
            return real(m, ids)

        ad.self_check = counted
        return ad

    monkeypatch.setattr(S, "make_adapter", make)


def _saved_pool(path, seed: int = 0, fingerprint: str | None = None):
    """A tiny token pool of ``tiny_cfg``'s sizes, saved (so that its manifest holds the content hashes)."""
    pool = make_pool(seq_len=32, eval_len=64, n_docs=5, n_val=6, n_train=24, seed=seed)
    if fingerprint is not None:
        pool.manifest["fingerprint"] = fingerprint
    pool.save(path)
    return pool


def test_the_self_check_carries_the_session_stamp_and_is_rerun_for_other_inputs(tmp_path, monkeypatch):
    """``selfcheck.json`` holds the adapter self-check and the session's stamp (experiment, config hash,
    pool hashes, pool fingerprint where the pool records one, provenance).  ``open_session`` runs the
    self-check when the file is missing and again whenever one of experiment, config hash, pool hashes
    or pool fingerprint differs from the session's (another pool, a recorded cut of the config, a file
    without the stamp as earlier code wrote it, an unreadable file); otherwise it leaves the file as it
    is.  Known answer: the number of self-check runs and the stamp in the file."""
    from conftest import make_tiny_gptneox
    from dauerfeuer import data as D
    from dauerfeuer import session as S
    from dauerfeuer.session import SELFCHECK_STAMP, open_session
    from dauerfeuer.utils import read_json, write_json

    model = make_tiny_gptneox()
    current = {"pool": _saved_pool(tmp_path / "pool_a")}
    monkeypatch.setattr(S, "load_model", lambda name, revision, device: (model, None))
    monkeypatch.setattr(D, "load_pool", lambda cfg, pool_dir: current["pool"])
    calls: list = []
    _counting_adapters(monkeypatch, calls)
    cfg = tiny_cfg()
    out = tmp_path / "out"

    def opened():
        sess = open_session(cfg, out, device="cpu")
        doc = read_json(sess.paths.selfcheck_json)
        stamp = sess.stamp()
        assert {k: doc.get(k) for k in SELFCHECK_STAMP} == {k: stamp.get(k) for k in SELFCHECK_STAMP}
        assert {"rel_err_attn_out", "rel_err_hook", "kl_native_vs_rehooked", "provenance"} <= set(doc)
        return sess, sess.paths.selfcheck_json.read_bytes()

    sess, first = opened()
    assert calls == [(2, 32)]  # the first two evaluation windows (offset 0, data.seq_len tokens)
    assert read_json(sess.paths.selfcheck_json)["experiment"] == "tiny"
    assert read_json(sess.paths.selfcheck_json)["pool_sha256"] == current["pool"].manifest["content_sha256"]
    assert "pool_fingerprint" not in read_json(sess.paths.selfcheck_json)  # the pool records none
    _, again = opened()
    assert len(calls) == 1 and again == first  # nothing differs: left as it is

    current["pool"] = _saved_pool(tmp_path / "pool_b", seed=1)  # other tokens
    _, other_pool = opened()
    assert len(calls) == 2 and other_pool != first
    current["pool"] = _saved_pool(tmp_path / "pool_c", seed=1, fingerprint="fp-1")  # a fingerprint recorded
    sess, _ = opened()
    assert len(calls) == 3 and read_json(sess.paths.selfcheck_json)["pool_fingerprint"] == "fp-1"
    current["pool"] = _saved_pool(tmp_path / "pool_d", seed=1, fingerprint="fp-2")
    opened()
    assert len(calls) == 4

    cfg.seeds = [0]  # a cut before the first training step: the config hash changes
    cfg.validate()
    sess, _ = opened()
    assert len(calls) == 5 and read_json(sess.paths.config_json)["history"]
    doc = read_json(sess.paths.selfcheck_json)
    write_json(sess.paths.selfcheck_json, {k: v for k, v in doc.items() if k not in SELFCHECK_STAMP})  # earlier code
    opened()
    assert len(calls) == 6
    sess.paths.selfcheck_json.write_text("{not json", encoding="utf-8")
    opened()
    assert len(calls) == 7
    # without the model nothing is checked and nothing is written
    sess.paths.selfcheck_json.unlink()
    open_session(cfg, out, device="cpu", need_model=False)
    assert len(calls) == 7 and not sess.paths.selfcheck_json.exists()


# ---------------------------------------------------------------------------- cuts of the main grid (wave 2b)
def _main_grid(kind: str = "main_grid"):
    """The roles of the main grid in miniature (``configs/pythia410m_core.yaml``: every arm of
    docs/praeregistrierung.md, section 12, structurally as there; tiny caps), seeds 0 to 2."""
    from dauerfeuer.config import ArmSpec, DesignCfg

    arms = [ArmSpec(name="A1", rate_cap=0.2), ArmSpec(name="A3", rate_cap=0.2, static_bias=True),
            *[ArmSpec(name=f"A4r{r}", rate_cap=0.2, static_bias=True, dense_rank=r) for r in (1, 2, 4, 8)],
            *[ArmSpec(name=f"K{r}", rate_cap=0.2, extra_neurons=n) for r, n in ((0, 1), (1, 2), (2, 3), (4, 5), (8, 9))],
            ArmSpec(name="A1c5", rate_cap=0.05),
            ArmSpec(name="LIN", activation="identity", init="random", rate_cap=None),
            ArmSpec(name="A2", rate_cap=None, budget_from="A1"),
            ArmSpec(name="A2c5", rate_cap=None, budget_from="A1c5"),
            ArmSpec(name="A2dense", rate_cap=None, budget_from="A1", init="ica_identity", budget_ramp_frac=0.5)]
    cfg = tiny_cfg(name="grid", arms=arms, seeds=(0, 1, 2))
    cfg.design = DesignCfg(kind=kind, cap="A1", budget="A2", budget_dense_start="A2dense", bias="A3",
                           path={1: "A4r1", 2: "A4r2", 4: "A4r4", 8: "A4r8"},
                           capacity={0: "K0", 1: "K1", 2: "K2", 4: "K4", 8: "K8"}, linear="LIN", alt_cap="A1c5",
                           alt_budget="A2c5", calibration="cal" if kind == "main_grid" else None)
    cfg.validate()
    return cfg


def _cut(cfg, seeds_of: dict | None = None, leave_out=()):
    """``cfg`` with the planned seeds ``seeds_of`` (arm -> seeds) and without the arms ``leave_out``
    (and their entries in design.path / design.capacity); validated."""
    import copy

    cfg = copy.deepcopy(cfg)
    for name, seeds in (seeds_of or {}).items():
        cfg.arm(name).seeds = list(seeds)
    cfg.arms = [a for a in cfg.arms if a.name not in leave_out]
    cfg.design.path = {r: a for r, a in cfg.design.path.items() if a not in leave_out}
    cfg.design.capacity = {r: a for r, a in cfg.design.capacity.items() if a not in leave_out}
    cfg.validate()
    return cfg


# the former cut 1 of section 12 (wave 2b): A1c5 and A2c5 to one seed.  Since wave 3b R.7 section 12 never cuts
# them ("Nie gekürzt werden A1, A2, A2dense, A3, K0, A4r1, K1, A4r8, K8, LIN, A1c5 und A2c5"), so it is refused
CUT_1 = {"A1c5": [0], "A2c5": [0]}
RANKS_2_4 = ("A4r2", "A4r4", "K2", "K4")


def _never_cut(arm: str, role: str, seeds: str) -> str:
    """The reason of ``endpoints.cuts_not_allowed`` for a never-cut arm planned for fewer seeds, as a regex."""
    return (rf"{arm} \({role}\) is planned for the seeds \[{seeds}\], not for every seed \[0, 1, 2\]; section 12 "
            r"never cuts it")


def test_the_section_12_cut_of_the_main_grid_is_recorded(tmp_path):
    """docs/praeregistrierung.md, section 12 (wave 3b R.7): the one cut it allows, the ranks 2 and 4 (A4r2, A4r4,
    K2, K4, all four together), is recorded by the experiment's own session; config.json keeps the edit in its
    history.  Section 12 never cuts A1c5 and A2c5, so there is no cut before it."""
    from dauerfeuer.session import open_session
    from dauerfeuer.utils import read_json

    full = _main_grid()
    open_session(full, tmp_path, need_model=False, need_pool=False)
    cut = _cut(full, leave_out=RANKS_2_4)
    sess = open_session(cut, tmp_path, need_model=False, need_pool=False)
    doc = read_json(sess.paths.config_json)
    assert doc["config_sha256"] == sess.sha
    assert [h["replaced_by"]["changes"] for h in doc["history"]] == [["arms left out: A4r2, A4r4, K2, K4"]]
    # a main grid with that cut is also recorded as the first config of a directory
    open_session(cut, tmp_path / "fresh", need_model=False, need_pool=False)


@pytest.mark.parametrize("make, reason", [
    (lambda full: _cut(full, leave_out=("K0",)), r"capacity\[0\] has no arm in the configuration; section 12 never cuts it"),
    (lambda full: _cut(full, {"LIN": [0, 1]}), r"LIN \(linear\) is planned for the seeds \[0, 1\], not for every seed "
                                               r"\[0, 1, 2\]; section 12 never cuts it"),
    (lambda full: _cut(full, {"A2dense": [0]}), r"A2dense \(budget_dense_start\) is planned for the seeds \[0\]"),
    (lambda full: _cut(full, leave_out=("A4r2", "K2")), r"the ranks 2 and 4 are cut in part"),
    (lambda full: _cut(full, CUT_1), _never_cut("A1c5", "alt_cap", "0") + "; " + _never_cut("A2c5", "alt_budget", "0")),
    (lambda full: _cut(full, {"A1c5": [0, 1], "A2c5": [0]}),
     _never_cut("A1c5", "alt_cap", "0, 1") + "; " + _never_cut("A2c5", "alt_budget", "0")),
    (lambda full: _cut(full, {"A1c5": [0, 1], "A2c5": [0, 1]}),
     _never_cut("A1c5", "alt_cap", "0, 1") + "; " + _never_cut("A2c5", "alt_budget", "0, 1")),
], ids=["K0_left_out", "LIN_two_seeds", "A2dense_one_seed", "ranks_2_and_4_in_part", "A1c5_and_A2c5_to_one_seed",
        "A1c5_two_seeds_A2c5_one_seed", "A1c5_and_A2c5_two_seeds"])
def test_a_cut_that_section_12_does_not_allow_is_refused_before_it_is_recorded(tmp_path, make, reason):
    """A never-cut arm left out or planned for fewer seeds (A1c5 and A2c5 among them: section 12 never cuts them,
    wave 3b R.7, so the former cut 1, both to one seed, is refused), and the ranks 2 and 4 cut in part (section 12
    cuts all four arms together): ``open_session`` of the main grid refuses the cut with the reasons of
    ``endpoints.cuts_not_allowed`` and section 12 named; config.json stays as it was.  The same plan is also refused
    as the first config of a directory; a design that is not the main grid's (kind exploratory) records the same cut
    (section 12 cuts only the main grid)."""
    from dauerfeuer.session import open_session

    full = _main_grid()
    sess = open_session(full, tmp_path, need_model=False, need_pool=False)
    before = sess.paths.config_json.read_bytes()
    bad = make(full)
    with pytest.raises(RuntimeError, match=r"docs/praeregistrierung\.md, section 12 allows, so it is not recorded: "
                                           rf".*{reason}"):
        open_session(bad, tmp_path, need_model=False, need_pool=False)
    assert sess.paths.config_json.read_bytes() == before
    with pytest.raises(RuntimeError, match=rf"the plan of the main grid is not one that .*{reason}"):
        open_session(bad, tmp_path / "fresh", need_model=False, need_pool=False)
    assert not (tmp_path / "fresh" / "runs" / "grid" / "config.json").exists()
    explore = _main_grid("exploratory")
    open_session(explore, tmp_path / "explore", need_model=False, need_pool=False)
    cut = _cut(explore, {a.name: a.seeds for a in bad.arms if a.seeds is not None},
               leave_out=[a.name for a in full.arms if a.name not in {b.name for b in bad.arms}])
    open_session(cut, tmp_path / "explore", need_model=False, need_pool=False)


def test_the_5_percent_pair_on_two_different_single_seeds_is_refused_when_the_config_is_built():
    """A2c5 on another seed than A1c5 is refused already by the config (a budget arm's seeds are planned for its
    source), before any session sees it; that section 12 never cuts the pair (wave 3b R.7) is checked by the
    session (test_a_cut_that_section_12_does_not_allow_is_refused_before_it_is_recorded)."""
    from dauerfeuer.config import ConfigError

    with pytest.raises(ConfigError, match=r"arms\[A2c5\]\.seeds: seeds \[1\] are not planned for its budget source A1c5"):
        _cut(_main_grid(), {"A1c5": [0], "A2c5": [1]})
