"""Known-answer tests of the multi-arm trainer (tiny random models, no network)."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import math
import re
import shutil
import types

import pytest
import torch

from conftest import make_arm_weights, make_pool, make_session, tiny_arms, tiny_cfg
from dauerfeuer import gates, losses, measure, neurons, pilot, pins, precision, train
from dauerfeuer.config import ArmSpec, ConfigError, DesignCfg, PilotCfg, TrainCfg
from dauerfeuer.init_ica import build_student, fit_basis
from dauerfeuer.neurons import PIN_EPS, STUDENT_FORMAT, FoldedQK, FoldedSide, load_folded, save_folded
from dauerfeuer.paths import RunPaths
from dauerfeuer.session import Session, record_config
from dauerfeuer.utils import as_float, atomic_torch_save, read_json, sha256_file, torch_load, write_json

SIDES = ("q", "k")
# what run_training returns besides seeds, phases, trained and skipped when every arm ran
NOTHING_NOT_RUN = {"diverged": {}, "not_trained": {}}


def _model(arch, tiny_neox, tiny_qwen):
    return tiny_neox if arch == "neox" else tiny_qwen


def _stream_x(sess):
    """Layer inputs of the whole held-out stream, captured in one batch (the trainer uses several)."""
    return sess.adapter.capture_x(sess.model, sess.pool.stream_val_ids())


def _rates(folded, x):
    """Brute force: fraction of tokens on which each neuron fires, float64 [H, M] per side."""
    return {"q": (folded.q.acts(x) > 0).double().mean(dim=(0, 1)),
            "k": (folded.k.acts(x) > 0).double().mean(dim=(0, 1))}


def _count_steps(monkeypatch):
    """List of (step, arm) of every optimiser step the trainer takes from now on."""
    steps = []
    real_step = train._arm_step

    def counting(arm, *args):
        steps.append((args[6], arm.spec.name))
        return real_step(arm, *args)

    monkeypatch.setattr(train, "_arm_step", counting)
    return steps


def _snapshot(sess):
    """Relative path -> SHA-256 of the bytes, for every file of the run directory."""
    return {str(p.relative_to(sess.paths.root)): sha256_file(p) for p in sess.paths.root.rglob("*") if p.is_file()}


def _fake_pool_hashes(pool, letter):
    """Give an in-memory pool the content hashes a pool on disk has (one letter per pool)."""
    pool.manifest["content_sha256"] = {name: letter * 64 for name in ("train", "stream_val", "eval_docs")}
    return pool


def _two_phase_cfg(**train_fields):
    """A1 (cap 0.2) and the budget arm A2 started dense (its hinge is active), one seed."""
    arms = [ArmSpec(name="A1", rate_cap=0.2), ArmSpec(name="A2", rate_cap=None, budget_from="A1", init_rate=0.5)]
    cfg = tiny_cfg(arms=arms, seeds=(0,))
    for name, value in train_fields.items():
        setattr(cfg.train, name, value)
    return cfg


def _n_parameters(geometry, spec):
    """Parameter count from the architecture: per head and side M * (d_model + 1 + d_head) + 1
    (encoder, threshold, decoder, gain), plus d_head (static bias) and r * (d_model + d_head)."""
    m = 2 * geometry.d_head + spec.extra_neurons
    per_head = m * (geometry.d_model + 1 + geometry.d_head) + 1
    per_head += geometry.d_head * spec.static_bias + spec.dense_rank * (geometry.d_model + geometry.d_head)
    return (geometry.n_q_heads + geometry.n_k_heads) * per_head


# ---------------------------------------------------------------------------- a complete run
@pytest.fixture(scope="module", params=["neox", "qwen"])
def full_run(request, tmp_path_factory, tiny_neox, tiny_qwen):
    """Phase 1 + 2 of the standard tiny experiment (7 arms, 2 seeds, 4 steps)."""
    cfg = tiny_cfg()
    sess = make_session(tmp_path_factory.mktemp(f"full_{request.param}"), arch=request.param, cfg=cfg,
                        model=_model(request.param, tiny_neox, tiny_qwen))
    result = train.run_training(sess)
    return sess, result


def test_full_run_writes_all_outputs(full_run):
    sess, result = full_run
    cfg, paths, g = sess.cfg, sess.paths, sess.adapter.geometry
    assert result == {"seeds": [0, 1], "phases": [1, 2], "skipped": [],
                      "trained": ["seed0/phase1", "seed0/phase2", "seed1/phase1", "seed1/phase2"], **NOTHING_NOT_RUN}
    steps, tokens = 4, 4 * cfg.train.batch_seqs * cfg.data.seq_len
    settings_sha = train.resolve_settings(sess, cfg.arms)[1]["sha256"]
    for seed in cfg.seeds:
        assert paths.basis(seed).exists() and paths.budgets(seed).exists()
        # the basis file records the inputs it was fitted from (next to the state of the basis); not the
        # settings of the arms, which it does not depend on
        stored_basis = torch_load(paths.basis(seed))
        assert set(stored_basis) == {"M_k", "D_k", "M_q", "D_q", "info", "experiment", "config_sha256", "pool_sha256",
                                     "student_format"}
        assert (stored_basis["experiment"], stored_basis["config_sha256"], stored_basis["pool_sha256"]) == (
            cfg.name, sess.sha, None)
        assert stored_basis["student_format"] == STUDENT_FORMAT
        sources_sha = read_json(paths.budgets(seed))["weights_sha256"]
        for phase in (1, 2):
            names = [a.name for a in cfg.arms_in_phase(phase)]
            done = read_json(paths.train_done(seed, phase))
            assert done["arms"] == names and done["steps"] == steps and done["tokens_seen"] == tokens
            assert done["seed"] == seed and done["phase"] == phase and done["config_sha256"] == sess.sha
            assert done["experiment"] == cfg.name and done["pool_sha256"] is None
            assert (done["student_format"], done["settings_sha256"]) == (STUDENT_FORMAT, settings_sha)
            assert done["trainer_format"] == train.TRAINER_FORMAT == "pinned-carrier-1"
            assert done["diverged"] == {} and done["not_trained"] == {}  # every arm ran
            # checkpoint: exactly the documented layout, plain data (weights_only load)
            ckpt = torch_load(paths.train_ckpt(seed, phase))
            assert set(ckpt) == {"step", "arm_steps", "diverged", "seed", "phase", "experiment", "config_sha256",
                                 "pool_sha256", "student_format", "settings_sha256", "trainer_format",
                                 "budget_sources_sha256", "wall_seconds", "arms"}
            assert ckpt["diverged"] == {}
            assert ckpt["arm_steps"] == {name: steps for name in ckpt["arms"]}  # every arm at the end
            assert (ckpt["student_format"], ckpt["settings_sha256"]) == (STUDENT_FORMAT, settings_sha)
            assert ckpt["trainer_format"] == train.TRAINER_FORMAT
            assert (ckpt["step"], ckpt["seed"], ckpt["phase"], ckpt["config_sha256"]) == (steps, seed, phase, sess.sha)
            assert (ckpt["experiment"], ckpt["pool_sha256"]) == (cfg.name, None)
            assert ckpt["budget_sources_sha256"] == (sources_sha if phase == 2 else None)
            assert sorted(ckpt["arms"]) == sorted(names)
            assert all(set(entry) == {"model", "opt"} for entry in ckpt["arms"].values())
            # log: one record per step and arm (log_every = 1), in step order
            records = train.read_log(paths.train_log(seed, phase))
            assert [(r["step"], r["arm"]) for r in records] == [(s, n) for s in range(steps) for n in names]
            for r in records:
                assert set(r) == {"step", "arm", "lr_schedule", "lr_scale", "coef", "loss", "loss_pattern",
                                  "loss_output", "hinge_q", "hinge_k", "grad_norm", "q", "k", "tokens_per_s"}
                spec = cfg.arm(r["arm"])  # the arm's own factor and coefficient (no pilot: the config's)
                assert r["lr_scale"] == spec.lr_scale == 1.0
                assert r["coef"] == (None if spec.activation != "relu" else cfg.train.cap_coef)
                assert all(set(r[s]) == {"rate_mean", "rate_max", "n_over", "budget_gap_min", "n_dead", "n_dense"}
                           for s in SIDES)
                assert r["tokens_per_s"] > 0 and r["grad_norm"] > 0 and math.isfinite(r["loss"])
        for spec in cfg.arms:
            folded, st_meta = load_folded(str(paths.weights(seed, spec.name)))
            meta = read_json(paths.arm_meta(seed, spec.name))
            want_params = _n_parameters(g, spec)
            assert st_meta["arm"] == spec.name and st_meta["seed"] == str(seed)
            assert st_meta["n_parameters"] == str(want_params) and st_meta["steps"] == str(steps)
            assert st_meta["activation"] == spec.activation and st_meta["config_sha256"] == sess.sha
            assert st_meta["experiment"] == cfg.name and st_meta["pool_sha256"] == "null"  # JSON of None
            assert (st_meta["student_format"], st_meta["settings_sha256"]) == (STUDENT_FORMAT, settings_sha)
            assert st_meta["trainer_format"] == train.TRAINER_FORMAT
            assert folded.q.W.shape == (g.n_q_heads, 2 * g.d_head + spec.extra_neurons, g.d_model)
            assert folded.k.W.shape == (g.n_k_heads, 2 * g.d_head + spec.extra_neurons, g.d_model)
            assert (folded.q.dp_bias is not None) == spec.static_bias
            assert (folded.q.dp_A is not None) == (spec.dense_rank > 0)
            assert meta["seed"] == seed and meta["arm"] == spec.name and meta["phase"] == spec.phase
            assert meta["experiment"] == cfg.name and meta["config_sha256"] == sess.sha and "provenance" in meta
            assert meta["arm_spec"]["name"] == spec.name and meta["arm_spec"]["rate_cap"] == spec.rate_cap
            # without a pilot the settings are the config's own: lr_scale and train.cap_coef (no coefficient
            # for the linear control, which has no hinge)
            coef = None if spec.activation != "relu" else 10.0
            assert meta["settings"] == {"lr_factor": 1.0, "coef": coef, "source": "config", "entry": "config",
                                        "file": None, "blockers_accepted": []}
            assert (meta["arm_spec"]["lr_scale"], meta["arm_spec"]["cap_coef"]) == (1.0, coef)
            assert (meta["student_format"], meta["settings_sha256"]) == (STUDENT_FORMAT, settings_sha)
            assert meta["trainer_format"] == train.TRAINER_FORMAT
            assert meta["steps"] == steps and meta["tokens_seen"] == tokens and meta["n_parameters"] == want_params
            assert meta["optimizer"] == "adamw" and meta["lr"] == {"matrices": 1e-2, "vectors": 1e-2}
            assert meta["cap_coef"] == 10.0 and meta["wall_seconds"] > 0 and meta["pool_sha256"] is None
            assert meta["prefix_autocast"] == "float32" and meta["matmul_tf32"] is False
            assert meta["heldout_matmul_tf32"] is False
            assert meta["sparsity"] == ("cap" if spec.rate_cap is not None
                                        else "budget" if spec.budget_from else "none")
            assert meta["constraint"]["kind"] == meta["sparsity"]
            if spec.budget_from:  # the budget-source weights this arm was trained against
                assert meta["budget"]["source_weights_sha256"] == sources_sha[spec.budget_from]
            assert meta["last_log"] == [r for r in train.read_log(paths.train_log(seed, spec.phase))
                                        if r["arm"] == spec.name][-1]
            assert meta["last_log"]["step"] == steps - 1
            assert ("q_init_rate" in meta["init"]) == (spec.activation == "relu") and "q_gain_mean" in meta["init"]
    # seeds are different runs
    a, _ = load_folded(str(paths.weights(0, "A1")))
    b, _ = load_folded(str(paths.weights(1, "A1")))
    assert not torch.allclose(a.q.W, b.q.W)


def test_arms_of_a_seed_start_from_the_same_point(full_run):
    """Capacity-control neurons (zero decoder) and the dense path (zero at init) do not change
    the initial function, and all arms see the same batch and the same native targets: at
    step 0 the fidelity terms of A1, A3, A4r2 and K2 are identical."""
    sess, _ = full_run
    for seed in sess.cfg.seeds:
        first = {r["arm"]: r for r in train.read_log(sess.paths.train_log(seed, 1)) if r["step"] == 0}
        for name in ("A3", "A4r2", "K2"):
            assert first[name]["loss_pattern"] == pytest.approx(first["A1"]["loss_pattern"], rel=1e-5)
            assert first[name]["loss_output"] == pytest.approx(first["A1"]["loss_output"], rel=1e-5)
        assert first["LIN"]["loss_pattern"] != pytest.approx(first["A1"]["loss_pattern"], rel=1e-3)
        # the linear control has no firing rates and no hinge
        assert first["LIN"]["hinge_q"] == 0.0 and first["LIN"]["hinge_k"] == 0.0
        assert all(math.isnan(as_float(v)) for s in SIDES for v in first["LIN"][s].values())
        # n_over: a count of neurons for cap arms, the largest budget excess of a head for budget arms
        assert all(isinstance(first["A1"][s]["n_over"], int) and first["A1"][s]["n_over"] >= 0 for s in SIDES)
        second = {r["arm"]: r for r in train.read_log(sess.paths.train_log(seed, 2)) if r["step"] == 0}
        assert all(isinstance(second["A2"][s]["n_over"], float) and abs(second["A2"][s]["n_over"]) < 1 for s in SIDES)


def test_budget_equals_stream_val_rates_of_the_source_arm(full_run):
    sess, _ = full_run
    cfg, paths = sess.cfg, sess.paths
    x = _stream_x(sess)
    for seed in cfg.seeds:
        budgets = read_json(paths.budgets(seed))
        assert set(budgets) == {"A1", "seed", "n_tokens", "weights_sha256", "matmul_tf32", "student_format",
                                "settings_sha256", "trainer_format", *sess.stamp()}
        assert budgets["trainer_format"] == train.TRAINER_FORMAT
        assert budgets["seed"] == seed and budgets["n_tokens"] == x.shape[0] * x.shape[1]
        assert budgets["matmul_tf32"] is False
        assert set(budgets["weights_sha256"]) == {"A1"} and len(budgets["weights_sha256"]["A1"]) == 64
        folded, _ = load_folded(str(paths.weights(seed, "A1")))
        want = _rates(folded, x)
        for side in SIDES:
            entry = budgets["A1"][side]
            assert torch.tensor(entry["rate_head"], dtype=torch.float64).shape == (folded.side(side).n_heads,)
            assert entry["rate_head"] == pytest.approx(want[side].mean(dim=1).tolist(), abs=1e-12)
            assert entry["rate_mean"] == pytest.approx(float(want[side].mean()), abs=1e-12)
            for arm in ("A2", "A2dense"):  # what the budget arms were trained against
                meta = read_json(paths.arm_meta(seed, arm))
                assert meta["budget"]["source"] == "A1"
                assert meta["budget"][side]["target"] == pytest.approx(entry["rate_head"], abs=1e-7)
        assert read_json(paths.arm_meta(seed, "A1"))["budget"] is None
        # start of the ramp: the arm's own mean rate per head at initialisation (calibration tokens)
        meta = read_json(paths.arm_meta(seed, "A2"))
        assert meta["budget"]["ramp_frac"] == 0.0
        for side in SIDES:  # quantile init at the default 7 %
            assert meta["budget"][side]["start"] == pytest.approx([0.07] * len(meta["budget"][side]["start"]), abs=0.01)
        dense = read_json(paths.arm_meta(seed, "A2dense"))
        assert dense["budget"]["ramp_frac"] == 0.5
        for side in SIDES:  # identity init: every +/- pair fires on complementary halves
            start = dense["budget"][side]["start"]
            assert start == pytest.approx([0.5] * len(start), abs=0.02)


def test_heldout_numbers_match_brute_force(full_run):
    sess, _ = full_run
    cfg, paths, ad = sess.cfg, sess.paths, sess.adapter
    x = _stream_x(sess)
    nat = ad.attend_native(x)
    for seed in cfg.seeds:
        for spec in cfg.arms:
            folded, _ = load_folded(str(paths.weights(seed, spec.name)))
            meta = read_json(paths.arm_meta(seed, spec.name))
            att = folded.attend(ad, x)
            kl = float(measure.pattern_kl64(nat["logp"], att["logp"]).mean())  # all sequences, heads, positions
            nmse = float((att["out"] - nat["out"]).double().pow(2).sum() / nat["out"].double().pow(2).sum())
            assert meta["heldout_n_tokens"] == x.shape[0] * x.shape[1]
            # float64 KL as in every measurement (a float32 KL is off by about 1e-7 relative)
            assert meta["heldout_pattern_kl"] == pytest.approx(kl, rel=1e-12)
            assert meta["heldout_output_nmse"] == pytest.approx(nmse, rel=1e-5)
            assert meta["heldout_loss"] == pytest.approx(cfg.train.w_pattern * kl + cfg.train.w_output * nmse, rel=1e-5)
            assert meta["dense_threshold"] == cfg.eval.dense_primary and meta["cap_tolerance"] == 1.15
            rates = _rates(folded, x)
            constraint = meta["constraint"]
            if spec.activation != "relu":
                assert constraint["kind"] == "none" and constraint["met"] is None
                assert all(math.isnan(as_float(v)) for v in [constraint["tolerance"],
                                                             *constraint["max_ratio"].values()])
            else:  # the worst neuron against 1.15 x its cap, or the worst head against 1.10 x its budget
                if spec.rate_cap is not None:
                    ratio, tolerance = {side: float(rates[side].max()) / spec.rate_cap for side in SIDES}, 1.15
                else:
                    ratio = {side: float((rates[side].mean(dim=1)
                                          / torch.tensor(meta["budget"][side]["target"], dtype=torch.float64)).max())
                             for side in SIDES}
                    tolerance = 1.10
                assert constraint["max_ratio"] == pytest.approx(ratio, rel=1e-12)
                assert constraint["tolerance"] == tolerance
                assert constraint["met"] == (max(ratio.values()) <= tolerance)
            for side in SIDES:
                got, r = meta["heldout_rates"][side], rates[side]
                assert got["n_neurons"] == r.numel()
                if spec.activation != "relu":
                    undefined = [got[k] for k in ("rate_mean", "rate_max", "frac_over_cap", "n_dense")]
                    assert all(math.isnan(as_float(v)) for v in undefined + got["rate_head"])
                    assert len(got["rate_head"]) == r.shape[0]
                    continue
                assert got["rate_mean"] == pytest.approx(float(r.mean()), abs=1e-12)
                assert got["rate_max"] == pytest.approx(float(r.max()), abs=1e-12)
                assert got["rate_head"] == pytest.approx(r.mean(dim=1).tolist(), abs=1e-12)
                assert got["n_dense"] == int((r >= cfg.eval.dense_primary).sum())
                if spec.rate_cap is None:
                    assert math.isnan(as_float(got["frac_over_cap"]))
                else:
                    over = float((r > 1.15 * spec.rate_cap).double().mean())
                    assert got["frac_over_cap"] == pytest.approx(over, abs=1e-12)


def test_finished_phases_are_skipped_and_force_retrains(tmp_path, tiny_neox, monkeypatch):
    cfg = tiny_cfg(arms=[a for a in tiny_arms() if a.name in ("A1", "A2")], seeds=(0,))
    sess = make_session(tmp_path, cfg=cfg, model=tiny_neox)
    assert train.run_training(sess, phases=(1,))["trained"] == ["seed0/phase1"]
    assert not sess.paths.train_done(0, 2).exists()
    assert train.run_training(sess, phases=[2, 1]) == {"seeds": [0], "phases": [1, 2], "skipped": ["seed0/phase1"],
                                                       "trained": ["seed0/phase2"], **NOTHING_NOT_RUN}
    before = {name: load_folded(str(sess.paths.weights(0, name)))[0] for name in ("A1", "A2")}
    basis_before = sess.paths.basis(0).read_bytes()
    steps_run = []
    real_step = train._arm_step
    monkeypatch.setattr(train, "_arm_step", lambda arm, *args: (steps_run.append((args[6], arm.spec.name)),
                                                                real_step(arm, *args))[1])
    assert train.run_training(sess)["trained"] == [] and steps_run == []
    again = train.run_training(sess, force=True)
    assert again["trained"] == ["seed0/phase1", "seed0/phase2"] and again["skipped"] == []
    assert steps_run == [(s, "A1") for s in range(4)] + [(s, "A2") for s in range(4)]  # from step 0
    assert sess.paths.basis(0).read_bytes() == basis_before  # the basis of a seed is kept
    for name in ("A1", "A2"):  # training is deterministic
        after = load_folded(str(sess.paths.weights(0, name)))[0]
        assert torch.equal(after.q.W, before[name].q.W) and torch.equal(after.k.dec, before[name].k.dec)
    assert len(train.read_log(sess.paths.train_log(0, 1))) == 4  # the log was restarted, not appended
    # phase 1 alone trained again with the same result: its phase 2 stays valid
    assert train.run_training(sess, phases=(1,), force=True)["trained"] == ["seed0/phase1"]
    assert train.run_training(sess)["skipped"] == ["seed0/phase1", "seed0/phase2"]
    # a forced retraining that crashes leaves the phase unfinished (no done marker of the old run);
    # the next call continues it from its checkpoint after step 2
    with pytest.raises(train.TrainingInterrupted):
        train.run_training(sess, phases=(1,), force=True, _stop_after=3)
    assert not sess.paths.train_done(0, 1).exists()
    steps_run.clear()
    assert train.run_training(sess, phases=(1,))["trained"] == ["seed0/phase1"]
    assert steps_run == [(2, "A1"), (3, "A1")] and sess.paths.train_done(0, 1).exists()
    assert torch.equal(load_folded(str(sess.paths.weights(0, "A1")))[0].q.W, before["A1"].q.W)
    # a phase with a missing result file is not finished: finalised again from its last checkpoint,
    # and the weight file, which already holds exactly these weights, keeps its bytes
    steps_run.clear()
    file_before = sha256_file(sess.paths.weights(0, "A2"))
    sess.paths.arm_meta(0, "A2").unlink()
    assert train.run_training(sess) == {"seeds": [0], "phases": [1, 2], "skipped": ["seed0/phase1"],
                                        "trained": ["seed0/phase2"], **NOTHING_NOT_RUN}
    assert steps_run == [] and sess.paths.arm_meta(0, "A2").exists()
    assert torch.equal(load_folded(str(sess.paths.weights(0, "A2")))[0].q.W, before["A2"].q.W)
    assert sha256_file(sess.paths.weights(0, "A2")) == file_before
    with pytest.raises(ValueError):
        train.run_training(sess, seeds=[5])
    with pytest.raises(ValueError):
        train.run_training(sess, phases=(3,))


# ---------------------------------------------------------------------------- the procedure, a second time
MATRICES = ("enc_w", "dec", "dp_A", "dp_B")  # parameter group of the work-package text; the rest are vectors


def _fold_by_hand(student):
    """Inference weights written out: a pinned side has ``W = enc_w / sqrt(pin_var + eps)`` and
    ``b = enc_b - pin_mean / sqrt(pin_var + eps)`` (EMA statistics, ``eps = neurons.PIN_EPS``),
    a side without pinning ``W = enc_w`` and ``b = enc_b - enc_w x_center`` (its encoder reads
    ``x - x_center``), every side ``dec = dec * gain``; the dense path is copied."""
    sides = {}
    for name in SIDES:
        sd = student.side(name)
        W, b = sd.enc_w.detach().clone(), sd.enc_b.detach().clone()
        if sd.pin:
            c = 1.0 / torch.sqrt(sd.pin_var + PIN_EPS)
            W, b = W * c[..., None], b - sd.pin_mean * c
        else:
            b = b - torch.einsum("hmd,d->hm", W, sd.x_center.detach())
        sides[name] = FoldedSide(W=W, b=b, dec=sd.dec.detach() * sd.gain.detach()[:, None, None],
                                 activation=student.spec.activation,
                                 dp_bias=sd.dp_bias.detach().clone() if sd.static_bias else None,
                                 dp_A=sd.dp_A.detach().clone() if sd.dense_rank > 0 else None,
                                 dp_B=sd.dp_B.detach().clone() if sd.dense_rank > 0 else None)
    return FoldedQK(q=sides["q"], k=sides["k"], activation=student.spec.activation)


def _side_output_by_hand(f, x):
    """``(y [B, T, H, d_head], pre-activations [B, T, H, M])`` of hand-folded tensors."""
    pre = torch.einsum("btm,hnm->bthn", x, f.W) + f.b
    z = torch.relu(pre) if f.activation == "relu" else pre
    y = torch.einsum("bthn,hnd->bthd", z, f.dec)
    if f.dp_bias is not None:
        y = y + f.dp_bias
    if f.dp_A is not None:
        y = y + torch.einsum("bthr,hdr->bthd", torch.einsum("btm,hrm->bthr", x, f.dp_A), f.dp_B)
    return y, pre


def _heldout_by_hand(ad, folded, x):
    """Held-out numbers of hand-folded weights on the whole stream (one batch): float64 KL from
    the scores (masked, log_softmax in float64), float64 output NMSE, firing rates [H, M]."""
    yq, pre_q = _side_output_by_hand(folded.q, x)
    yk, pre_k = _side_output_by_hand(folded.k, x)
    nat = ad.attend(x, ad.native_q(x), ad.native_k(x))
    att = ad.attend(x, yq, yk)
    T = x.shape[1]
    causal = torch.ones(T, T, dtype=torch.bool).tril()
    a = torch.log_softmax(nat["scores"].double().masked_fill(~causal, -math.inf), dim=-1)
    b = torch.log_softmax(att["scores"].double().masked_fill(~causal, -math.inf), dim=-1)
    kl = float((a.exp() * (a - b).masked_fill(~causal, 0.0)).sum(-1).mean())
    nmse = float((att["out"] - nat["out"]).double().pow(2).sum() / nat["out"].double().pow(2).sum())
    return {"kl": kl, "nmse": nmse, "q": (pre_q > 0).double().mean(dim=(0, 1)), "k": (pre_k > 0).double().mean(dim=(0, 1))}


def _carrier_grad(side, x):
    """Derivative of a neuron's straight-through carrier with respect to its encoder row,
    ``[H, M, d_model]``, written out.  Side without pinning (``pre = W (x - c) + b``; carrier =
    mean pre-activation over all tokens of the batch): the batch mean of ``x - c``.  Pinned side
    (training mode, ``pre = (raw - mu) / s + b`` with ``raw = W x``, mean ``mu`` and ``s =
    sqrt(var + eps)`` over the tokens at positions >= 1; carrier = mean pre-activation over the
    same tokens): the mean of ``(raw - mu) / s`` over the tokens of its own statistics is 0 for
    every ``W``, so the derivative is 0 and the hinge moves only the threshold."""
    W = side.enc_w.detach()
    if side.pin:
        return torch.zeros_like(W)
    return (x - side.x_center).mean(dim=(0, 1)).expand(*W.shape[:2], -1)


def test_hinge_carrier_modes_and_cap_margin():
    """``train.hinge_carrier`` (docs/nachtrag.md, 27.12.2026): "preact" carries the hinge of a
    side without pinning by the mean pre-activation, "threshold" by the threshold alone, so the
    hinge moves no encoder row; a pinned side gets its threshold in both modes; an unknown mode
    is refused.  ``train.cap_margin``: the cap hinge aims at ``rate_cap / cap_margin``."""
    from dauerfeuer.adapters.base import Geometry

    geometry = Geometry(arch="test", layer=0, n_layers=1, d_model=12, d_head=4, n_q_heads=3, n_k_heads=2,
                        q_to_k=(0, 0, 1), scaling=0.5, rotary_dims=0, rope_base=10000.0, qk_norm=False,
                        native_qk_bias=False)
    spec = ArmSpec(name="A1", rate_cap=0.2)
    student = neurons.QKNeurons(geometry, spec)
    gen = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for p in student.parameters():
            p.copy_(torch.randn(p.shape, generator=gen))
    student.train()
    qo, ko = student(torch.randn(2, 8, 12, generator=gen))
    q, k = student.side("q"), student.side("k")
    assert not q.pin and k.pin
    assert train._carrier(q, qo.pre, "threshold") is q.enc_b
    assert train._carrier(k, ko.pre, "threshold") is k.enc_b and train._carrier(k, ko.pre, "preact") is k.enc_b
    assert torch.equal(train._carrier(q, qo.pre, "preact"), qo.pre.mean(dim=(0, 1)))
    with pytest.raises(ValueError):
        train._carrier(q, qo.pre, "weights")
    losses.cap_hinge(losses.firing_rates(qo.fired), train._carrier(q, qo.pre, "threshold"), 0.0).backward()
    assert q.enc_w.grad is None and float(q.enc_b.grad.abs().sum()) > 0
    arm = types.SimpleNamespace(spec=spec)
    r = torch.tensor([[0.10, 0.17, 0.25]])
    carrier = torch.zeros_like(r, requires_grad=True)
    got, budget = train._side_hinge(arm, "q", r, carrier, 0, 10, cap_margin=1.25)
    assert budget is None
    assert float(got) == pytest.approx((0.17 - 0.16) ** 2 + (0.25 - 0.16) ** 2, rel=1e-4)
    assert float(train._side_hinge(arm, "q", r, carrier, 0, 10)[0]) == pytest.approx((0.25 - 0.2) ** 2, rel=1e-4)


def test_recipe_switches_are_validated():
    TrainCfg(lr_threshold=1e-2, hinge_carrier="threshold", cap_margin=1.15)
    for bad in (dict(lr_threshold=0.0), dict(lr_threshold=-1e-3), dict(hinge_carrier="weights"),
                dict(cap_margin=0.9), dict(cap_margin=float("inf")), dict(cap_margin=float("nan"))):
        with pytest.raises(ConfigError):
            TrainCfg(**bad)


def _reference_training(sess, seed, specs, budgets, factors):
    """The training procedure of the work-package text written out plainly, independently of
    ``train.py``, ``optim.py`` and ``losses.py``.  Shared are only the forward pass of the
    student, its initialisation (ICA basis, ``build_student``) and the attention arithmetic of
    the adapter.  Written out here: calibration tokens and data order, KL and NMSE, the hinge
    VALUES and their straight-through GRADIENTS added by hand (:func:`_carrier_grad`): a cap
    pushes neuron j with the force ``2 coef relu(r_j - cap)``, a budget every neuron of head h
    with ``2 coef gap_h``, ``gap_h = mean_j r_hj - budget_h`` (budget_mode "equal", two-sided)
    or ``2 coef relu(gap_h)`` ("max"); the force times the derivative of the neuron's carrier
    reaches its threshold (derivative 1) and its encoder row (unpinned side: the batch mean of
    ``x - x_center``; pinned side: 0), the budget ramp, the gradient norm and clipping
    (``scale = min(1, clip / (norm + 1e-6))``), AdamW (bias-corrected moments, decoupled weight
    decay on the matrices, eps 1e-8), the retraction to the initial per-head norms and the fold.
    Recipe switches of the config (docs/nachtrag.md, 27.12.2026): ``train.cap_margin`` divides
    the cap the hinge aims at (the logged ``n_over`` still counts against the cap itself);
    ``train.hinge_carrier == "threshold"`` leaves out the encoder-row part of every hinge
    gradient; ``train.lr_threshold`` is the learning rate of the thresholds of ReLU arms.

    ``factors`` are the hand-computed learning-rate factors of the steps.  Returns the
    hand-folded final weights, the final ``state_dict`` (parameters and buffers) and one record
    per (step, arm)."""
    cfg, t, ad, pool, model = sess.cfg, sess.cfg.train, sess.adapter, sess.pool, sess.model
    B = t.batch_seqs
    idx = pool.calib_indices(seed, t.calib_seqs)
    xc = ad.capture_x(model, pool.train_batch(idx))[:, t.calib_min_pos:].reshape(-1, ad.geometry.d_model)
    basis = fit_basis(ad, xc, seed)
    total = len(factors)
    order = pool.order(seed)
    causal = torch.ones(pool.seq_len, pool.seq_len, dtype=torch.bool).tril()
    b1, b2 = t.betas
    lr_vec = t.lr if t.lr_vec is None else t.lr_vec
    state = []
    for spec in specs:
        s, _ = build_student(spec, ad, basis, xc, seed, t.pin_momentum)
        start = None
        if spec.budget_from:
            s.eval()
            with torch.no_grad():
                qo, ko = s(xc[None])
            start = {"q": qo.fired.float().mean(dim=(0, 1)).mean(dim=1),
                     "k": ko.fired.float().mean(dim=(0, 1)).mean(dim=1)}
            s.train()
        radius = {(side, n): getattr(s.side(side), n).detach().flatten(1).norm(dim=1).clone()
                  for side in SIDES for n in ("enc_w", "dec")}
        state.append((spec, s, start, radius, {}))
    records = {}
    for step in range(total):
        ids = pool.train_batch(order[step * B:(step + 1) * B])
        x = ad.capture_x(model, ids)
        nat = ad.attend_native(x)
        p_nat = nat["logp"].exp()
        for spec, s, start, radius, adam in state:
            relu = spec.activation == "relu"
            coef = t.cap_coef if spec.cap_coef is None else spec.cap_coef
            qo, ko = s(x)
            att = ad.attend(x, qo.y, ko.y)
            diff = (nat["logp"] - att["logp"]).masked_fill(~causal, 0.0)
            kl = (p_nat * diff).sum(-1).mean()
            nmse = (att["out"] - nat["out"]).pow(2).sum(-1).mean() / nat["out"].pow(2).sum(-1).mean()
            params = dict(s.named_parameters())
            for p in params.values():
                p.grad = None
            (t.w_pattern * kl + t.w_output * nmse).backward()
            hinge, stats = {}, {}
            for side, so in (("q", qo), ("k", ko)):
                if not relu:
                    hinge[side] = 0.0
                    stats[side] = {k: math.nan for k in ("rate_mean", "rate_max", "n_over", "budget_gap_min",
                                                         "n_dead", "n_dense")}
                    continue
                r = so.fired.float().mean(dim=(0, 1))  # batch firing rates [H, M]
                if spec.rate_cap is not None:
                    excess = torch.relu(r - spec.rate_cap / t.cap_margin)
                    hinge[side] = float(excess.double().pow(2).sum())
                    force = 2.0 * coef * excess
                    n_over, gap_min = int((r > spec.rate_cap).sum()), math.nan
                else:
                    limit = budgets[spec.budget_from][side]
                    if spec.budget_ramp_frac > 0:
                        w = max(0.0, 1.0 - step / (spec.budget_ramp_frac * total))
                        limit = limit + w * (start[side] - limit).clamp(min=0)
                    gap = r.mean(dim=1) - limit  # per head
                    pushed = gap if spec.budget_mode == "equal" else torch.relu(gap)
                    hinge[side] = float((r.shape[1] * pushed.double().pow(2)).sum())
                    force = (2.0 * coef * pushed)[:, None].expand_as(r)
                    n_over, gap_min = float(gap.max()), float(gap.min())
                params[f"{side}.enc_b"].grad += force
                if t.hinge_carrier == "preact":
                    params[f"{side}.enc_w"].grad += force[..., None] * _carrier_grad(s.side(side), x)
                stats[side] = {"rate_mean": float(r.mean()), "rate_max": float(r.max()), "n_over": n_over,
                               "budget_gap_min": gap_min, "n_dead": int((r == 0).sum()),
                               "n_dense": int((r >= cfg.eval.dense_primary).sum())}
            norm = math.sqrt(sum(float(p.grad.double().pow(2).sum()) for p in params.values()))
            if t.grad_clip:
                scale = min(1.0, t.grad_clip / (norm + 1e-6))
                for p in params.values():
                    p.grad.mul_(scale)
            n = step + 1
            with torch.no_grad():
                for name, p in params.items():
                    matrix = name.split(".")[-1] in MATRICES
                    threshold = relu and name.split(".")[-1] == "enc_b" and t.lr_threshold is not None
                    lr = (t.lr if matrix else t.lr_threshold if threshold else lr_vec) * spec.lr_scale * factors[step]
                    m = adam.setdefault(f"{name}.m", torch.zeros_like(p)).mul_(b1).add_((1 - b1) * p.grad)
                    v = adam.setdefault(f"{name}.v", torch.zeros_like(p)).mul_(b2).add_((1 - b2) * p.grad * p.grad)
                    p.mul_(1.0 - lr * (t.weight_decay if matrix else 0.0))
                    p.sub_(lr * (m / (1 - b1 ** n)) / ((v / (1 - b2 ** n)).sqrt() + 1e-8))
                if t.retract:
                    for (side, key), rad in radius.items():
                        p = getattr(s.side(side), key)
                        p.mul_((rad / p.flatten(1).norm(dim=1))[:, None, None])
            records[(step, spec.name)] = {
                "lr_schedule": factors[step], "lr_scale": spec.lr_scale, "coef": coef if relu else None,
                "loss": float(t.w_pattern * kl + t.w_output * nmse) + coef * (
                    hinge["q"] + hinge["k"]), "loss_pattern": float(kl), "loss_output": float(nmse),
                "hinge_q": hinge["q"], "hinge_k": hinge["k"], "grad_norm": norm, **stats}
    for _, s, _, _, _ in state:
        s.eval()
    return ({spec.name: _fold_by_hand(s) for spec, s, _, _, _ in state},
            {spec.name: s.state_dict() for spec, s, _, _, _ in state}, records)


def _same(a, b, rel):
    a, b = as_float(a), as_float(b)
    return (math.isnan(a) and math.isnan(b)) or a == pytest.approx(b, rel=rel, abs=1e-9)


def _assert_close_weights(got, want, name, null_dims):
    """``got`` equals the reference ``want`` up to float32 rounding of two implementations as
    Adam amplifies it: ``||got - want||_F <= 1e-3 ||want||_F`` and ``max |got - want| <= 1e-6 +
    1e-2 max |want|``.  Adam (eps 1e-8) turns a rounding difference of a gradient element that is
    zero up to rounding into a step of up to lr in either direction, which then shifts the later
    steps of the arm a little.  Measured (5 steps, the four configurations of the test): at most
    3.6e-5 relative in the Frobenius norm and 1.6e-4 of the largest element.  Without the
    encoder-row part of the hinge gradient on the sides without pinning (a carrier that reaches
    only the thresholds everywhere) the logged gradient norms of the first step already differ
    (17.3 against 39.7 on the tiny NeoX), and the test fails there.  ``null_dims`` (NeoX: the head dimensions
    without rotation) are left out of the static bias of the keys: a constant added to every key
    of a head shifts all scores of a query equally, so their gradient is zero up to rounding --
    a value without function."""
    if name.endswith("k.dp_bias") and null_dims:
        got, want = got[:, :-null_dims], want[:, :-null_dims]
    assert got.shape == want.shape, name
    if not got.numel():
        return
    diff = (got - want).double()
    fro = float(diff.norm() / want.double().norm().clamp_min(1e-30))
    assert fro <= 1e-3, (name, fro)
    assert float(diff.abs().max()) <= 1e-6 + 1e-2 * float(want.abs().max()), (name, float(diff.abs().max()))


@pytest.mark.parametrize("arch, grad_clip, retract, recipe_b", [
    ("neox", 1.0, True, False), ("qwen", 1.0, True, False), ("neox", 1e-7, True, False), ("qwen", None, False, False),
    ("neox", 1.0, True, True), ("qwen", 1.0, True, True)])
def test_training_equals_the_procedure_written_out_plainly(tmp_path, tiny_neox, tiny_qwen, arch, grad_clip, retract,
                                                           recipe_b):
    """Five steps of every kind of arm against the independent re-implementation above: data
    order, shared targets, loss weights, hinge values and straight-through gradients with the
    per-arm coefficient, two budget sources and the ramp, gradient clipping (1e-7 makes the
    Adam update depend on the clipping threshold), the schedule (hand-computed factors),
    per-group learning rates and weight decay, AdamW, retraction, folding, budgets and held-out
    numbers.  ``recipe_b``: the recipe of docs/nachtrag.md (27.12.2026) -- hinges on the
    thresholds only, a learning rate of their own, a cap margin."""
    arms = [
        ArmSpec(name="A1", rate_cap=0.2),
        ArmSpec(name="A1c", rate_cap=0.1, lr_scale=0.5),
        ArmSpec(name="A4", rate_cap=0.2, static_bias=True, dense_rank=2, extra_neurons=3, lr_scale=2.0, cap_coef=3.0),
        ArmSpec(name="QP", rate_cap=0.2, q_pin=True, k_pin=False),
        ArmSpec(name="QK", rate_cap=0.2, q_pin=True),  # recipe C: both sides pinned
        ArmSpec(name="LIN", activation="identity", init="random", rate_cap=None),
        ArmSpec(name="A2", rate_cap=None, budget_from="A1", init_rate=0.5),
        ArmSpec(name="A2c", rate_cap=None, budget_from="A1c", init_rate=0.4, extra_neurons=2),
        ArmSpec(name="A2d", rate_cap=None, budget_from="A1", init="ica_identity", budget_ramp_frac=0.5),
        ArmSpec(name="A2q", rate_cap=None, budget_from="QK", q_pin=True, init_rate=0.5),  # recipe C budget arm
    ]
    cfg = tiny_cfg(arms=arms, seeds=(1,))
    t = cfg.train
    # no value the trainer reads from the config is left at its default
    t.max_steps, t.warmup_frac, t.decay_start_frac = 5, 0.5, 0.6
    t.lr_vec, t.weight_decay, t.w_output, t.grad_clip, t.retract = 3e-2, 0.01, 0.5, grad_clip, retract
    t.pin_momentum, t.betas, t.cap_coef, t.w_pattern = 0.3, (0.8, 0.95), 7.0, 1.5
    t.batch_seqs = 4 if arch == "neox" else 3
    if recipe_b:
        t.hinge_carrier, t.lr_threshold, t.cap_margin = "threshold", 5e-2, 1.3
    cfg.eval.dense_primary = 0.10
    sess = make_session(tmp_path, arch=arch, cfg=cfg, model=_model(arch, tiny_neox, tiny_qwen))
    g = sess.adapter.geometry
    null_dims = g.d_head - g.rotary_dims if arch == "neox" else 0
    train.run_training(sess)
    # warm-up over 2.5 steps: 1/2.5, 2/2.5, then 1; decay from f = 0.6: at f = 0.8 u = 0.5
    factors = [0.4, 0.8, 1.0, 1.0, math.sqrt(0.6 / 0.8) * (1 - math.sqrt(0.5))]
    x_val = _stream_x(sess)
    n_tokens = x_val.shape[0] * x_val.shape[1]
    budgets = None
    every_record = {}
    for phase in (1, 2):
        specs = cfg.arms_in_phase(phase)
        want_weights, want_state, want_records = _reference_training(sess, 1, specs, budgets, factors)
        every_record.update(want_records)
        got_records = {(r["step"], r["arm"]): r for r in train.read_log(sess.paths.train_log(1, phase))}
        assert set(got_records) == set(want_records)
        for key, want in want_records.items():
            got = got_records[key]
            assert (got["lr_scale"], got["coef"]) == (want["lr_scale"], want["coef"]), key
            for name in ("lr_schedule", "loss", "loss_pattern", "loss_output", "hinge_q", "hinge_k", "grad_norm"):
                assert _same(got[name], want[name], 1e-4), (key, name, got[name], want[name])
            for side in SIDES:
                for name, value in want[side].items():
                    assert _same(got[side][name], value, 1e-5), (key, side, name, got[side][name], value)
        ckpt = torch_load(sess.paths.train_ckpt(1, phase))
        for spec in specs:
            # raw state after the last step (parameters and pinning buffers), and the stored folded weights
            got_state = ckpt["arms"][spec.name]["model"]
            assert set(got_state) == set(want_state[spec.name])
            for name, value in want_state[spec.name].items():
                _assert_close_weights(got_state[name], value, f"{spec.name}.{name}", null_dims)
            got, _ = load_folded(str(sess.paths.weights(1, spec.name)))
            want_fold = want_weights[spec.name]
            assert set(got.state()) == set(want_fold.state())
            for name, value in want_fold.state().items():
                _assert_close_weights(got.state()[name], value, f"{spec.name}.{name}", null_dims)
            # held-out numbers against the reference's own weights, measured by hand
            meta = read_json(sess.paths.arm_meta(1, spec.name))
            held = _heldout_by_hand(sess.adapter, want_fold, x_val)
            assert meta["heldout_pattern_kl"] == pytest.approx(held["kl"], rel=1e-4)
            assert meta["heldout_output_nmse"] == pytest.approx(held["nmse"], rel=1e-4)
            assert meta["heldout_loss"] == pytest.approx(1.5 * held["kl"] + 0.5 * held["nmse"], rel=1e-4)
            if spec.activation == "relu":  # equal up to a few tokens at the threshold
                for side in SIDES:
                    rate_max = as_float(meta["heldout_rates"][side]["rate_max"])
                    assert abs(rate_max - float(held[side].max())) <= 3.0 / n_tokens
            assert meta["cap_coef"] == (3.0 if spec.name == "A4" else 7.0) and meta["dense_threshold"] == 0.10
            want_lr = {"matrices": 1e-2 * spec.lr_scale, "vectors": 3e-2 * spec.lr_scale}
            if recipe_b and spec.activation == "relu":
                want_lr["thresholds"] = 5e-2 * spec.lr_scale
            assert meta["lr"] == pytest.approx(want_lr)
            assert meta["tokens_seen"] == 5 * t.batch_seqs * 32
        if phase == 1:  # the budgets of phase 2: held-out head rates of the reference's own A1, A1c and QK
            stored = read_json(sess.paths.budgets(1))
            budgets = {}
            for source in ("A1", "A1c", "QK"):
                held = _heldout_by_hand(sess.adapter, want_weights[source], x_val)
                budgets[source] = {side: held[side].mean(dim=1).float() for side in SIDES}
                for side in SIDES:
                    assert torch.allclose(torch.tensor(stored[source][side]["rate_head"], dtype=torch.float64),
                                          held[side].mean(dim=1), rtol=0, atol=3.0 / n_tokens)
            # the two sources differ, so a budget taken from the wrong one is visible
            assert float((budgets["A1"]["q"] - budgets["A1c"]["q"]).abs().max()) > 0.05
    # the hinges of the budget arms were really active in this run (otherwise the test is blind to them)
    assert want_records[(0, "A2")]["hinge_q"] > 0.1 and want_records[(4, "A2d")]["hinge_k"] > 0.1
    assert want_records[(0, "A2c")]["hinge_q"] > 0.1 and want_records[(0, "A2c")]["hinge_k"] > 0.1
    assert want_records[(0, "A2d")]["hinge_q"] < want_records[(4, "A2d")]["hinge_q"]  # the ramp tightens
    # the cap hinges were active in this run (otherwise the test is blind to the target they aim at)
    assert sum(every_record[(step, "A1")]["hinge_q"] + every_record[(step, "A1")]["hinge_k"] for step in range(5)) > 0


@pytest.mark.parametrize("arch", ["neox", "qwen"])
def test_the_hinges_alone_push_threshold_and_encoder_row_along_the_batch_mean_input(tmp_path, tiny_neox, tiny_qwen,
                                                                                     arch):
    """Known answer (identity straight-through estimator, carrier ``train._carrier``; two-sided
    budget).  Without the fidelity terms (w_pattern = w_output = 0), weight decay, clipping and
    retraction, the only gradient of one step is the hinge's: a force per neuron -- cap arm
    ``2 coef relu(r_j - cap)``; budget arm ``2 coef gap_h`` with ``gap_h`` = mean batch rate of
    head h - its budget (budget_mode "equal": a head BELOW its budget is pushed up as well) or
    ``2 coef relu(gap_h)`` ("max": left alone below) -- times the derivative of the neuron's
    carrier: 1 for the threshold; for the encoder row the batch mean of ``x - x_center`` on the
    unpinned query side (the row moves along the batch-mean input), and 0 on the pinned key
    side, whose batch standardisation removes any shift the row could rebuild
    (:func:`_carrier_grad`; ``train._carrier``: over the positions the pinning standardises, the
    mean pre-activation of a neuron is its threshold).  The gradient is read from the first AdamW moment of the
    checkpoint (``exp_avg = (1 - beta1) g``).  The first step moves every parameter element by
    ``lr g / (|g| + 1e-8)`` and leaves decoders and gains bit-identical."""
    from dauerfeuer.optim import build_optimizer

    arms = [ArmSpec(name="A1", rate_cap=0.2, init_rate=0.2, lr_scale=0.5),
            ArmSpec(name="A2", rate_cap=None, budget_from="A1", init_rate=0.2),
            ArmSpec(name="A2max", rate_cap=None, budget_from="A1", init_rate=0.2, budget_mode="max")]
    cfg = tiny_cfg(arms=arms, seeds=(0,))
    t = cfg.train
    t.max_steps, t.w_pattern, t.w_output, t.weight_decay = 1, 0.0, 0.0, 0.0
    t.grad_clip, t.retract, t.lr_vec, t.warmup_frac = None, False, 0.05, 0.0
    sess = make_session(tmp_path, arch=arch, cfg=cfg, model=_model(arch, tiny_neox, tiny_qwen))
    train.run_training(sess)
    ad = sess.adapter
    x_calib = train.calibration_inputs(sess, 0)
    basis = train.load_or_fit_basis(sess, 0, x_calib)
    x = ad.capture_x(sess.model, sess.pool.train_batch(sess.pool.order(0)[:t.batch_seqs]))
    budgets = read_json(sess.paths.budgets(0))["A1"]
    beta1 = t.betas[0]
    below_seen, pinned_pushed = False, set()
    for name, phase in (("A1", 1), ("A2", 2), ("A2max", 2)):
        spec = cfg.arm(name)
        student, _ = build_student(spec, ad, basis, x_calib, 0, t.pin_momentum)
        before = {k: v.clone() for k, v in student.state_dict().items()}
        carrier = {side: _carrier_grad(student.side(side), x) for side in SIDES}  # at the weights before the step
        qo, ko = student(x)  # the forward of the step: batch rates and the pinning statistics it updates
        ckpt = torch_load(sess.paths.train_ckpt(0, phase))["arms"][name]
        opt = build_optimizer(student, t, spec)
        opt.load_state_dict(ckpt["opt"])
        after = ckpt["model"]
        grads = {k: opt.state[p]["exp_avg"] / (1 - beta1) for k, p in student.named_parameters() if p in opt.state}
        for side, so in (("q", qo), ("k", ko)):
            r = so.fired.float().mean(dim=(0, 1))
            if name == "A1":
                force = 2 * t.cap_coef * torch.relu(r - 0.2)
            else:
                gap = r.mean(dim=1) - torch.tensor(budgets[side]["rate_head"])
                below_seen |= bool((gap < 0).any())
                force = (2 * t.cap_coef * (gap if spec.budget_mode == "equal" else torch.relu(gap)))[:, None]
                force = force.expand_as(r)
            assert torch.allclose(grads[f"{side}.enc_b"], force, rtol=1e-5, atol=1e-6), (name, side)
            # unpinned (query) side: force x the batch mean of x - x_center, i.e. along the batch-mean input
            want_w = force[..., None] * carrier[side]
            assert torch.allclose(grads[f"{side}.enc_w"], want_w, rtol=1e-4, atol=1e-6), (name, side)
            if student.side(side).pin and float(force.abs().max()) > 0.1:
                # pinned (key) side: the carrier is the threshold itself, so the encoder rows get
                # no gradient at all (measured: exactly 0 on both models).  A carrier averaged over
                # the standardised positions gives rounding (up to 8e-7 of the threshold gradient,
                # Frobenius norms), which AdamW turns into steps of up to the learning rate; one
                # averaged over ALL positions keeps the term of position 0, which the batch
                # statistics (positions >= 1) do not remove: 0.11 to 0.16 of it.
                ratio = float(grads[f"{side}.enc_w"].norm() / grads[f"{side}.enc_b"].norm())
                assert ratio <= 1e-3, (name, side, ratio)
                assert not grads[f"{side}.enc_w"].any(), (name, side)
                pinned_pushed.add(name)
            # first AdamW step: every element by lr g / (|g| + eps); untouched where g = 0
            for key, lr in ((f"{side}.enc_b", 0.05), (f"{side}.enc_w", t.lr)):
                g = grads[key]
                want = before[key] - lr * spec.lr_scale * g / (g.abs() + 1e-8)
                assert torch.allclose(after[key], want, rtol=0, atol=1e-6), (name, key)
                assert torch.equal(after[key][g == 0], before[key][g == 0])
            pushed_up = force < 0  # below the budget: the threshold rises (more firing) only with "equal"
            if name == "A2":
                assert torch.all(after[f"{side}.enc_b"][pushed_up] > before[f"{side}.enc_b"][pushed_up])
            if name == "A2max":
                assert not pushed_up.any()
                low = (gap < 0)[:, None].expand_as(r)
                assert torch.equal(after[f"{side}.enc_b"][low], before[f"{side}.enc_b"][low])
        params = {k for k, _ in student.named_parameters()}
        for key, value in student.state_dict().items():
            if key not in ("q.enc_b", "k.enc_b", "q.enc_w", "k.enc_w"):  # untouched; buffers as after the forward
                assert torch.equal(after[key], value if key not in params else before[key]), (name, key)
    assert below_seen  # a head below its budget was present: "equal" and "max" were told apart
    assert pinned_pushed == {"A1", "A2"}  # the hinge pushed the pinned side of the cap and the "equal" budget arm


@pytest.mark.parametrize("arch", ["neox", "qwen"])
def test_a_larger_hinge_coefficient_does_not_raise_the_held_out_key_rates(tmp_path, tiny_neox, tiny_qwen, arch):
    """Two cap arms (cap 0.1) that differ only in the hinge coefficient, 1 and 100, 30 steps.  On
    the held-out stream (folded weights: the running statistics of the key pinning) the arm with
    the larger coefficient has no more key neurons above 1.15 x cap, no more dense key neurons
    and no higher mean key rate (small tolerances).  Measured: tiny NeoX key frac_over 0.32 and
    0.32, n_dense 5 and 4, rate_mean 0.097 and 0.095; tiny Qwen3 0.39 and 0.23, 0 and 0, 0.110
    and 0.097.  With a carrier averaged over all positions, whose gradient pushed the pinned key
    encoder rows along the input at position 0 (hidden by the batch statistics of training), the
    tiny NeoX gave 0.56 and 0.95, 44 and 104, 0.17 and 0.32: the larger coefficient made the
    key side worse."""
    arms = [ArmSpec(name="c1", rate_cap=0.1, cap_coef=1.0), ArmSpec(name="c100", rate_cap=0.1, cap_coef=100.0)]
    cfg = tiny_cfg(arms=arms, seeds=(0,))
    steps = 30
    cfg.data.train_tokens = steps * cfg.train.batch_seqs * cfg.data.seq_len
    cfg.train.max_steps, cfg.train.ckpt_every = steps, 1000
    sess = make_session(tmp_path, arch=arch, cfg=cfg, model=_model(arch, tiny_neox, tiny_qwen))
    train.run_training(sess)
    k = {name: read_json(sess.paths.arm_meta(0, name))["heldout_rates"]["k"] for name in ("c1", "c100")}
    assert k["c100"]["frac_over_cap"] <= k["c1"]["frac_over_cap"] + 0.05, k
    assert k["c100"]["n_dense"] <= k["c1"]["n_dense"] + 2, k
    assert k["c100"]["rate_mean"] <= k["c1"]["rate_mean"] + 0.01, k


@pytest.mark.parametrize("arch", ["neox", "qwen"])
def test_hinge_logs_and_meta_record_the_budget_mode(tmp_path, tiny_neox, tiny_qwen, arch):
    """``budget_gap_min`` in the log is the smallest (mean batch rate of a head - budget in
    force) of a budget arm and NaN for a cap arm; the meta file records the budget mode."""
    arms = [ArmSpec(name="A1", rate_cap=0.2), ArmSpec(name="A2", rate_cap=None, budget_from="A1"),
            ArmSpec(name="A2max", rate_cap=None, budget_from="A1", budget_mode="max")]
    sess = make_session(tmp_path, arch=arch, cfg=tiny_cfg(arms=arms, seeds=(0,)), model=_model(arch, tiny_neox, tiny_qwen))
    train.run_training(sess)
    for record in train.read_log(sess.paths.train_log(0, 1)):
        assert all(math.isnan(as_float(record[side]["budget_gap_min"])) for side in SIDES)
    for record in train.read_log(sess.paths.train_log(0, 2)):
        for side in SIDES:
            assert as_float(record[side]["budget_gap_min"]) <= as_float(record[side]["n_over"])
    for name, mode in (("A2", "equal"), ("A2max", "max")):
        assert read_json(sess.paths.arm_meta(0, name))["budget"]["mode"] == mode


# ---------------------------------------------------------------------------- the constraints act
@pytest.fixture(scope="module", params=["neox", "qwen"])
def behaviour_run(request, tmp_path_factory, tiny_neox, tiny_qwen):
    """100 steps of: A1 (cap 0.2, usual start); two cap arms started dense (every neuron fires
    on half of the tokens) with hinge coefficient 0 and 100; the linear control; two budget
    arms started dense with coefficient 100 and 0."""
    steps = 100
    arms = [ArmSpec(name="A1", rate_cap=0.2),
            ArmSpec(name="free", rate_cap=0.2, init_rate=0.5, cap_coef=0.0),
            ArmSpec(name="capped", rate_cap=0.2, init_rate=0.5, cap_coef=100.0),
            ArmSpec(name="LIN", activation="identity", init="random", rate_cap=None),
            ArmSpec(name="B", rate_cap=None, budget_from="A1", init_rate=0.5, cap_coef=100.0),
            ArmSpec(name="B0", rate_cap=None, budget_from="A1", init_rate=0.5, cap_coef=0.0)]
    cfg = tiny_cfg(arms=arms, seeds=(0,))
    cfg.data.train_tokens = steps * cfg.train.batch_seqs * cfg.data.seq_len
    cfg.train.max_steps, cfg.train.lr_vec, cfg.train.ckpt_every = steps, 5e-2, 1000
    sess = make_session(tmp_path_factory.mktemp(f"behaviour_{request.param}"), arch=request.param, cfg=cfg,
                        model=_model(request.param, tiny_neox, tiny_qwen))
    train.run_training(sess)
    return request.param, sess


def test_the_cap_acts(behaviour_run):
    arch, sess = behaviour_run
    first = {r["arm"]: r for r in train.read_log(sess.paths.train_log(0, 1)) if r["step"] == 0}
    free, capped = first["free"], first["capped"]
    # same start: every neuron 0.3 over the cap.  Coefficient 0: the hinge is logged, not trained on
    for side in ("hinge_q", "hinge_k"):
        assert free[side] == pytest.approx(capped[side], rel=1e-6) and free[side] > 1.0
    assert free["loss"] == pytest.approx(free["loss_pattern"] + free["loss_output"], rel=1e-6)
    assert capped["loss"] == pytest.approx(capped["loss_pattern"] + capped["loss_output"]
                                           + 100.0 * (capped["hinge_q"] + capped["hinge_k"]), rel=1e-6)
    assert free["q"]["n_over"] == capped["q"]["n_over"] == free["q"]["n_dense"] > 0  # cap = dense threshold = 0.2
    over = {name: {side: read_json(sess.paths.arm_meta(0, name))["heldout_rates"][side]["frac_over_cap"]
                   for side in SIDES} for name in ("free", "capped")}
    # held-out fraction of neurons above 1.15 x cap after training
    assert over["free"]["k"] > 0.9 and over["capped"]["k"] < 0.1
    assert over["capped"]["q"] < over["free"]["q"] - 0.05
    assert sum(over["capped"].values()) < 0.5 * sum(over["free"].values())
    # also on the query side of the tiny NeoX layer (|mean x| / rms|x| = 0.7), since its encoder
    # reads x - x_center: before, the weights rebuilt the offset along mean x (capped q 0.60)
    assert over["free"]["q"] > 0.9 and over["capped"]["q"] < 0.1
    # the constraint record of a cap arm: kept exactly when no neuron is above 1.15 x cap
    for name in ("A1", "free", "capped"):
        meta = read_json(sess.paths.arm_meta(0, name))
        frac = [meta["heldout_rates"][side]["frac_over_cap"] for side in SIDES]
        assert meta["constraint"]["kind"] == "cap" and meta["constraint"]["met"] == (max(frac) == 0)
    assert read_json(sess.paths.arm_meta(0, "free"))["constraint"]["met"] is False


def test_budget_arm_approaches_the_budget_per_head_not_per_neuron(behaviour_run):
    arch, sess = behaviour_run
    x = _stream_x(sess)
    with_hinge, _ = load_folded(str(sess.paths.weights(0, "B")))
    without, _ = load_folded(str(sess.paths.weights(0, "B0")))
    rates, rates_free = _rates(with_hinge, x), _rates(without, x)
    meta = read_json(sess.paths.arm_meta(0, "B"))
    assert meta["budget"]["mode"] == "equal"
    for side in SIDES:
        target = torch.tensor(meta["budget"][side]["target"], dtype=torch.float64)
        start = torch.tensor(meta["budget"][side]["start"], dtype=torch.float64)
        assert ((start - 0.5).abs() < 0.01).all() and (target < 0.3).all()  # the gap to close: 0.2 or more
        gap = start - target
        head = rates[side].mean(dim=1)
        # with the (two-sided) hinge every head ends AT its budget, within a quarter of the initial gap
        # from above and from below; without it the heads stay dense.  Measured after 100 steps:
        # |head - budget| / gap at most 0.07 (q) and 0.03 (k) on the tiny NeoX, 0.04 and 0.01 on the
        # tiny Qwen3 (the NeoX query heads end below their budget, at 0.02 against 0.05)
        assert ((head - target).abs() <= 0.25 * gap).all(), (side, head, target)
        assert (rates_free[side].mean(dim=1) - target >= 0.6 * gap).all()
        if side == "k":
            # the pinned key side holds its budget on the held-out stream (running statistics) as
            # closely: the hinge moves only its thresholds (train._carrier).  With a carrier averaged
            # over all positions, whose gradient also pushed the key encoder rows along the input at
            # position 0, the NeoX key heads ended 0.17 of the gap ABOVE their budget (0.18 against 0.12)
            assert ((head - target).abs() <= 0.1 * gap).all(), (side, head, target)
    assert read_json(sess.paths.arm_meta(0, "B0"))["constraint"]["met"] is False  # flagged
    if arch == "neox":
        # ... and "at the budget" is a statement about the head mean only: on the key side many single
        # neurons fire far above their head's budget (a per-neuron cap at that level would allow none
        # above 1.15 x budget).  The budget is A1's held-out rate per head, 0.12 to 0.14 on the key
        # side.  Measured: 37 of 128 key neurons above 1.15 x budget, the largest at 3.22 x budget, 15
        # dense (>= 0.2); on the query side, whose heads end below their budget of 0.05, 6 neurons
        # above 1.15 x budget.  The bounds are half of the measured values.  (With the carrier
        # averaged over all positions, whose key heads ended above their budget: 94, 3.05 and 46.)
        k_budget = torch.tensor(meta["budget"]["k"]["target"], dtype=torch.float64)[:, None]  # [H, 1]
        assert int((rates["k"] > 1.15 * k_budget).sum()) >= 18 and float((rates["k"] / k_budget).max()) > 1.5
        assert meta["heldout_rates"]["k"]["n_dense"] >= 7
        assert math.isnan(as_float(meta["heldout_rates"]["k"]["frac_over_cap"]))  # no per-neuron cap to exceed


def test_centred_query_input_keeps_the_query_rates_of_cap_arms(tmp_path, tiny_neox, monkeypatch):
    """The straight-through gradient of the hinge reaches the encoder row along the batch mean of
    what the encoder reads.  With the input centred (``x - x_center``) that mean is small; without
    it, on a layer with a large input mean (tiny NeoX layer 1: |mean x| / rms |x| = 0.68) the
    hinge pushes every query encoder row along mean x and the query rates collapse.  Measured
    after 100 steps (query rate_mean on the held-out stream, centred / uncentred): A1 (cap 0.2,
    start at 0.2) 0.054 / 0.013, the arm started dense with coefficient 100 0.039 / 0.008; with
    centring no query neuron of the dense-started arm and one of the 128 of A1 (at 1.22 x cap)
    above 1.15 x cap, within rule 1 of the pilot (at most 1 %, ``gates.CAP_FRAC_OVER``).  On the
    tiny Qwen3 (|mean x| / rms |x| = 0.13) nothing collapses (uncentred 0.083 and 0.058, centred
    0.065 and 0.041), so the test runs on NeoX only."""
    steps = 100
    arms = [ArmSpec(name="A1", rate_cap=0.2), ArmSpec(name="capped", rate_cap=0.2, init_rate=0.5, cap_coef=100.0)]
    rate, over = {}, {}
    for centred in (True, False):
        cfg = tiny_cfg(arms=arms, seeds=(0,))
        cfg.data.train_tokens = steps * cfg.train.batch_seqs * cfg.data.seq_len
        cfg.train.max_steps, cfg.train.lr_vec, cfg.train.ckpt_every = steps, 5e-2, 1000
        sess = make_session(tmp_path / str(centred), cfg=cfg, model=tiny_neox)
        x = _stream_x(sess).reshape(-1, sess.adapter.geometry.d_model)
        assert float(x.mean(0).norm() / x.pow(2).sum(-1).mean().sqrt()) > 0.6  # a large input mean
        with monkeypatch.context() as m:
            if not centred:
                m.setattr(neurons.QKSide, "set_center", lambda self, center: None)
            train.run_training(sess)
        for name in ("A1", "capped"):
            folded_center = torch_load(sess.paths.train_ckpt(0, 1))["arms"][name]["model"]["q.x_center"]
            assert bool(folded_center.any()) == centred  # the variant really ran without a centre
            meta = read_json(sess.paths.arm_meta(0, name))
            rate[(name, centred)] = meta["heldout_rates"]["q"]["rate_mean"]
            over[(name, centred)] = meta["heldout_rates"]["q"]["frac_over_cap"]
    assert over[("A1", True)] <= gates.CAP_FRAC_OVER and over[("capped", True)] == 0.0
    assert rate[("A1", True)] > 2.0 * rate[("A1", False)]
    assert rate[("capped", True)] > 4.0 * rate[("capped", False)]


def test_linear_control_learns(behaviour_run):
    _, sess = behaviour_run
    lin = [r for r in train.read_log(sess.paths.train_log(0, 1)) if r["arm"] == "LIN"]
    assert len(lin) == 100
    first, last = lin[0]["loss"], sum(r["loss"] for r in lin[-5:]) / 5
    assert last < 0.4 * first
    assert read_json(sess.paths.arm_meta(0, "LIN"))["heldout_loss"] < 0.4 * first
    assert all(r["hinge_q"] == 0.0 and r["hinge_k"] == 0.0 for r in lin)


def test_constraint_check_by_hand():
    """Known answers of ``_constraint``: the worst neuron against the cap (tolerance 1.15), the
    worst head against its budget target (tolerance 1.10; x / 0 = inf, 0 / 0 = 0), both
    inclusive."""
    cap = ArmSpec(name="C", rate_cap=0.25)
    rates = {"q": {"rate_max": 0.25, "rate_head": [0.1]}, "k": {"rate_max": 0.3125, "rate_head": [0.2]}}
    assert train._constraint(cap, rates, None) == {"kind": "cap", "tolerance": 1.15, "met": False,
                                                   "max_ratio": {"q": 1.0, "k": 1.25}}
    rates["k"]["rate_max"] = 0.28125
    assert train._constraint(cap, rates, None)["met"] is True
    assert train._constraint(cap, rates, None)["max_ratio"] == {"q": 1.0, "k": 1.125}
    budget = ArmSpec(name="B", rate_cap=None, budget_from="C")
    target = {"q": torch.tensor([0.25, 0.5]), "k": torch.tensor([0.25, 0.5])}
    rates = {"q": {"rate_max": 0.9, "rate_head": [0.25, 0.546875]},
             "k": {"rate_max": 0.9, "rate_head": [0.0, 0.125]}}
    assert train._constraint(budget, rates, target) == {"kind": "budget", "tolerance": 1.10, "met": True,
                                                        "max_ratio": {"q": 1.09375, "k": 0.25}}
    rates["q"]["rate_head"] = [0.25, 0.5625]  # 1.125: within the cap tolerance, not within 1.10
    got = train._constraint(budget, rates, target)
    assert got["met"] is False and got["max_ratio"]["q"] == 1.125
    zero = {"q": torch.tensor([0.0, 0.5]), "k": torch.tensor([0.0, 0.5])}
    rates = {"q": {"rate_max": 0.5, "rate_head": [0.0, 0.25]}, "k": {"rate_max": 0.5, "rate_head": [0.125, 0.25]}}
    got = train._constraint(budget, rates, zero)
    assert got["max_ratio"] == {"q": 0.5, "k": math.inf} and got["met"] is False
    lin = ArmSpec(name="L", activation="identity", init="random", rate_cap=None)
    got = train._constraint(lin, rates, None)
    assert (got["kind"], got["met"]) == ("none", None)
    assert all(math.isnan(v) for v in [got["tolerance"], *got["max_ratio"].values()])
    with pytest.raises(ValueError, match="needs rate_cap or a budget"):
        train._constraint(ArmSpec(name="F", rate_cap=None), rates, None)
    with pytest.raises(RuntimeError, match="2 head rates against 3 budget targets"):
        train._constraint(budget, rates, {"q": torch.zeros(3), "k": torch.zeros(3)})


def test_a_violated_constraint_is_recorded_and_warned(tmp_path, tiny_neox, capsys):
    """An arm started dense without hinge ("free") ends far above its cap: meta.json says so
    and the run log carries a WARNING.  A cap of 0.9 cannot be violated (a rate is at most
    1 < 1.15 x 0.9): no warning."""
    arms = [ArmSpec(name="free", rate_cap=0.2, init_rate=0.5, cap_coef=0.0), ArmSpec(name="loose", rate_cap=0.9)]
    sess = make_session(tmp_path, cfg=tiny_cfg(arms=arms, seeds=(0,)), model=tiny_neox)
    capsys.readouterr()
    train.run_training(sess)
    warnings = [line for line in capsys.readouterr().out.splitlines() if "WARNING" in line]
    assert len(warnings) == 1 and "WARNING arm free does not keep its cap on the held-out stream" in warnings[0]
    x = _stream_x(sess)
    for name, cap in (("free", 0.2), ("loose", 0.9)):
        meta = read_json(sess.paths.arm_meta(0, name))
        rates = _rates(load_folded(str(sess.paths.weights(0, name)))[0], x)
        ratio = {side: float(rates[side].max()) / cap for side in SIDES}
        assert meta["constraint"] == {"kind": "cap", "tolerance": 1.15, "met": name == "loose",
                                      "max_ratio": pytest.approx(ratio, rel=1e-12)}
        assert min(ratio.values()) > 1.15 if name == "free" else max(ratio.values()) <= 1 / 0.9


# ---------------------------------------------------------------------------- resumption
def _files(sess):
    root = sess.paths.root
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())


def _without_timing(obj):
    """The same structure without wall-clock entries (they differ between otherwise equal runs)."""
    if isinstance(obj, dict):
        return {k: _without_timing(v) for k, v in obj.items()
                if k not in ("wall_seconds", "tokens_per_s", "provenance")}
    if isinstance(obj, list):
        return [_without_timing(v) for v in obj]
    return obj


def _same_tree(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_same_tree(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_same_tree(u, v) for u, v in zip(a, b))
    return type(a) is type(b) and a == b


def _assert_same_results(sess, ref, ordered_logs: bool = True):
    """The run directory of ``sess`` holds the same files with the same results as ``ref``:
    bit-identical weights, checkpoints (model and optimiser state) and basis; JSON files and
    logs equal apart from wall-clock entries (with ``ordered_logs=False`` the log records only
    as a set: an arm retried after a divergence appends its later steps after the others')."""
    assert _files(sess) == _files(ref)

    def records(path):
        out = _without_timing(train.read_log(path))
        return out if ordered_logs else sorted(out, key=lambda r: (r["step"], r["arm"]))

    for rel in _files(ref):
        a, b = sess.paths.root / rel, ref.paths.root / rel
        if rel.endswith(".json"):
            assert _without_timing(read_json(a)) == _without_timing(read_json(b)), rel
        elif rel.endswith(".jsonl"):
            assert records(a) == records(b), rel
        elif rel.endswith(".safetensors"):
            (fa, ma), (fb, mb) = load_folded(str(a)), load_folded(str(b))
            assert ma == mb and _same_tree(fa.state(), fb.state()), rel
        else:
            assert _same_tree(_without_timing(torch_load(a)), _without_timing(torch_load(b))), rel


def _resume_cfg():
    cfg = tiny_cfg(arms=[a for a in tiny_arms() if a.name in ("A1", "A4r2", "LIN", "A2", "A2dense")], seeds=(0,))
    cfg.train.max_steps = 5  # with ckpt_every = 2: checkpoints after steps 2, 4 and 5
    return cfg


@pytest.fixture(scope="module")
def uninterrupted(tmp_path_factory, tiny_neox):
    sess = make_session(tmp_path_factory.mktemp("uninterrupted"), cfg=_resume_cfg(), model=tiny_neox)
    train.run_training(sess)
    return sess


@pytest.mark.parametrize("phase, stop, ckpt_step", [(1, 3, 2), (1, 5, 5), (1, 1, None), (2, 3, 2), (2, 4, 4)])
def test_interrupted_run_resumes_to_the_same_result(tmp_path, tiny_neox, uninterrupted, monkeypatch,
                                                    phase, stop, ckpt_step):
    sess = make_session(tmp_path, cfg=_resume_cfg(), model=tiny_neox)
    paths = sess.paths
    assert sess.sha == uninterrupted.sha
    if phase == 2:
        train.run_training(sess, phases=(1,))
    with pytest.raises(train.TrainingInterrupted):
        train.run_training(sess, phases=(phase,), _stop_after=stop)
    # what a crash leaves behind: no results, the log up to the crash, the last checkpoint
    names = [a.name for a in sess.cfg.arms_in_phase(phase)]
    assert not paths.train_done(0, phase).exists()
    assert not any(paths.weights(0, n).exists() or paths.arm_meta(0, n).exists() for n in names)
    assert [(r["step"], r["arm"]) for r in train.read_log(paths.train_log(0, phase))] == [
        (s, n) for s in range(stop) for n in names]
    if ckpt_step is None:
        assert not paths.train_ckpt(0, phase).exists()
    else:
        assert torch_load(paths.train_ckpt(0, phase))["step"] == ckpt_step
    with open(paths.train_log(0, phase), "a", encoding="utf-8") as f:
        f.write('{"arm": "A1", "step": 3, "lo')  # a line cut off by the crash
    # the next call continues at the checkpoint (steps after it are done again, once) ...
    done_steps = []
    real_step = train._arm_step

    def counting(arm, adapter, tcfg, x, v, nat_logp, nat_out, step, *rest):
        done_steps.append((step, arm.spec.name))
        return real_step(arm, adapter, tcfg, x, v, nat_logp, nat_out, step, *rest)

    monkeypatch.setattr(train, "_arm_step", counting)
    result = train.run_training(sess)
    expected = [(s, n) for s in range(ckpt_step or 0, 5) for n in names]
    if phase == 1:
        expected += [(s, n) for s in range(5) for n in ("A2", "A2dense")]
    assert done_steps == expected
    assert result["trained"] == [f"seed0/phase{p}" for p in range(phase, 3)]
    assert result["skipped"] == [f"seed0/phase{p}" for p in range(1, phase)]
    # ... and ends exactly where the uninterrupted run ended
    _assert_same_results(sess, uninterrupted)
    for p in (1, 2):
        records = train.read_log(paths.train_log(0, p))
        assert len({(r["step"], r["arm"]) for r in records}) == len(records) == 5 * len(sess.cfg.arms_in_phase(p))


def test_an_interrupted_qwen_run_resumes_to_the_same_result(tmp_path, tiny_qwen):
    """Resumption on the Qwen architecture (grouped key heads, per-head norm): both phases
    interrupted after step 3 (checkpoint after step 2) end exactly where an uninterrupted run
    ends (weights, checkpoints with optimiser state and pinning buffers, logs, budgets)."""
    ref = make_session(tmp_path / "ref", arch="qwen", cfg=_resume_cfg(), model=tiny_qwen)
    train.run_training(ref)
    sess = make_session(tmp_path / "run", arch="qwen", cfg=_resume_cfg(), model=tiny_qwen)
    for phase in (1, 2):
        with pytest.raises(train.TrainingInterrupted):
            train.run_training(sess, phases=(phase,), _stop_after=3)
        assert torch_load(sess.paths.train_ckpt(0, phase))["step"] == 2
        assert train.run_training(sess, phases=(phase,))["trained"] == [f"seed0/phase{phase}"]
    _assert_same_results(sess, ref)


def test_a_rerun_that_trains_nothing_writes_nothing(tmp_path, tiny_neox, monkeypatch):
    """A finished seed rerun takes no step and changes no file of the seed -- also the done marker
    of its phase without arms (here phase 2) is left as it was, when the rerun's provenance (its
    time) differs.  A marker of that phase that says something else is written anew."""
    from dauerfeuer import session as session_module

    cfg = tiny_cfg(arms=[a for a in tiny_arms() if a.name in ("A1", "LIN")], seeds=(0,))
    sess = make_session(tmp_path, cfg=cfg, model=tiny_neox)
    assert train.run_training(sess)["skipped"] == ["seed0/phase2"]
    files = {p: p.read_bytes() for p in sess.paths.seed_dir(0).rglob("*") if p.is_file()}
    real = session_module.provenance
    monkeypatch.setattr(session_module, "provenance", lambda: {**real(), "time_utc": "2099-01-01T00:00:00Z"})
    assert train.run_training(sess)["trained"] == []
    assert {p: p.read_bytes() for p in sess.paths.seed_dir(0).rglob("*") if p.is_file()} == files
    marker = sess.paths.train_done(0, 2)
    write_json(marker, {**read_json(marker), "note": "something else"})
    train.run_training(sess)
    stored = read_json(marker)
    assert stored["note"] == "no arms in this phase" and stored["provenance"]["time_utc"] == "2099-01-01T00:00:00Z"
    assert (stored["arms"], stored["steps"], stored["diverged"], stored["not_trained"]) == ([], 0, {}, {})


def test_only_a_fitting_checkpoint_is_continued(tmp_path, tiny_neox, uninterrupted):
    sess = make_session(tmp_path, cfg=_resume_cfg(), model=tiny_neox)
    path = sess.paths.train_ckpt(0, 1)
    with pytest.raises(train.TrainingInterrupted):
        train.run_training(sess, phases=(1,), _stop_after=2)
    good = torch_load(path)
    # same config hash but other arms or another seed: refuse instead of guessing
    torch.save({**good, "arms": {k: v for k, v in good["arms"].items() if k != "LIN"}}, path)
    with pytest.raises(RuntimeError, match="does not fit"):
        train.run_training(sess, phases=(1,))
    torch.save({**good, "seed": 1}, path)
    with pytest.raises(RuntimeError, match="does not fit"):
        train.run_training(sess, phases=(1,))
    path.write_bytes(b"not a checkpoint")
    with pytest.raises(RuntimeError, match="cannot read checkpoint"):
        train.run_training(sess, phases=(1,))
    # a checkpoint of another config is not continued: its (here: zeroed) weights are never
    # used, training starts at step 0 and reaches the result of the uninterrupted run
    zeroed = {name: {"model": {k: torch.zeros_like(v) for k, v in entry["model"].items()}, "opt": entry["opt"]}
              for name, entry in good["arms"].items()}
    torch.save({**good, "config_sha256": "0" * 64, "arms": zeroed}, path)
    assert train.run_training(sess, phases=(1,))["trained"] == ["seed0/phase1"]
    for name in ("A1", "A4r2", "LIN"):
        got, _ = load_folded(str(sess.paths.weights(0, name)))
        want, _ = load_folded(str(uninterrupted.paths.weights(0, name)))
        assert _same_tree(got.state(), want.state()), name
    assert _without_timing(train.read_log(sess.paths.train_log(0, 1))) == _without_timing(
        train.read_log(uninterrupted.paths.train_log(0, 1)))


def _one_arm_cfg():
    cfg = tiny_cfg(arms=[a for a in tiny_arms() if a.name == "A1"], seeds=(0,))
    cfg.train.ckpt_every = 1
    return cfg


@pytest.mark.parametrize("what", ["loss", "gradient"])
def test_non_finite_values_never_reach_a_checkpoint(tmp_path, tiny_neox, monkeypatch, what):
    """A non-finite loss (or only gradient) at the third step: the step leaves no trace -- the
    checkpoint holds exactly the state (weights and optimiser) of an undisturbed run stopped
    after two steps, finite -- and the arm has diverged (docs/praeregistrierung.md, section 12):
    no weight file, the phase finished with its done marker, and a rerun takes no step of it."""
    ref = make_session(tmp_path / "ref", cfg=_one_arm_cfg(), model=tiny_neox)
    with pytest.raises(train.TrainingInterrupted):
        train.run_training(ref, _stop_after=2)
    sess = make_session(tmp_path / "poisoned", cfg=_one_arm_cfg(), model=tiny_neox)
    calls = {"n": 0}
    real_nmse, real_kl = losses.output_nmse, losses.pattern_kl

    def nmse(pred, target):  # third training step: NaN loss
        calls["n"] += 1
        return real_nmse(pred, target) * (float("nan") if calls["n"] == 3 else 1.0)

    def kl(nat_logp, logp):  # third training step: the same finite value, but a gradient of 0 * inf
        calls["n"] += 1
        value = real_kl(nat_logp, logp)
        return value + (logp.exp().sum() * 0.0).sqrt() if calls["n"] == 3 else value

    with monkeypatch.context() as patch:
        patch.setattr(losses, "output_nmse" if what == "loss" else "pattern_kl", nmse if what == "loss" else kl)
        result = train.run_training(sess)
    assert result["trained"] == ["seed0/phase1"] and list(result["diverged"]) == ["0/A1"]
    assert result["diverged"]["0/A1"]["step"] == 2 and result["not_trained"] == {}
    assert result["diverged"]["0/A1"]["error"].startswith(f"arm A1, step 2: non-finite {what}")
    ckpt, undisturbed = torch_load(sess.paths.train_ckpt(0, 1)), torch_load(ref.paths.train_ckpt(0, 1))
    assert ckpt["step"] == 2 and ckpt["arm_steps"] == {"A1": 2} and undisturbed["arm_steps"] == {"A1": 2}
    assert ckpt["diverged"] == {"A1": result["diverged"]["0/A1"]}
    assert all(bool(torch.isfinite(v).all()) for v in ckpt["arms"]["A1"]["model"].values())
    assert _same_tree(ckpt["arms"], undisturbed["arms"])  # weights and optimiser state as before the failed step
    assert [r["step"] for r in train.read_log(sess.paths.train_log(0, 1))] == [0, 1]
    assert not sess.paths.weights(0, "A1").exists()
    done = read_json(sess.paths.train_done(0, 1))
    assert done["diverged"] == {"A1": result["diverged"]["0/A1"]}
    # every arm of the phase diverged: the done marker counts the two steps taken, not the phase's 4
    assert train.total_steps(sess) == 4 and done["steps"] == read_json(sess.paths.arm_meta(0, "A1"))["steps"] == 2
    step_tokens = sess.cfg.train.batch_seqs * sess.pool.seq_len
    assert done["tokens_seen"] == read_json(sess.paths.arm_meta(0, "A1"))["tokens_seen"] == 2 * step_tokens
    # the phase is finished: the rerun takes no step and reports the arm again
    steps = _poison(monkeypatch, "A1", 0, what, {"on": False})
    assert train.run_training(sess) == {"seeds": [0], "phases": [1, 2], "trained": [],
                                        "skipped": ["seed0/phase1", "seed0/phase2"],
                                        "diverged": result["diverged"], "not_trained": {}}
    assert steps == [] and not sess.paths.weights(0, "A1").exists()


def _poison(monkeypatch, arm_name: str, from_step: int, what: str, state: dict) -> list[tuple[str, int]]:
    """Make every training step of ``arm_name`` from ``from_step`` on non-finite while
    ``state["on"]``: its loss (``what`` "loss": the output NMSE times NaN) or only its gradient
    ("gradient": the same finite pattern KL plus sqrt(0 * x), whose gradient is 0 * inf).
    Returns the list of (arm, step) of every step taken, filled as training runs."""
    real_step, real_nmse, real_kl = train._arm_step, losses.output_nmse, losses.pattern_kl
    calls = []

    def nan_loss(pred, target):
        return real_nmse(pred, target) * float("nan")

    def nan_gradient(nat_logp, logp):
        return real_kl(nat_logp, logp) + (logp.exp().sum() * 0.0).sqrt()

    def step(arm, adapter, tcfg, x, v, nat_logp, nat_out, step, total, dense_threshold, with_stats):
        calls.append((arm.spec.name, step))
        with monkeypatch.context() as patch:
            if state["on"] and arm.spec.name == arm_name and step >= from_step:
                patch.setattr(losses, *(("output_nmse", nan_loss) if what == "loss" else ("pattern_kl", nan_gradient)))
            return real_step(arm, adapter, tcfg, x, v, nat_logp, nat_out, step, total, dense_threshold, with_stats)

    monkeypatch.setattr(train, "_arm_step", step)
    return calls


@pytest.mark.parametrize("what", ["loss", "gradient"])
def test_a_diverged_arm_stops_alone_and_is_never_trained_again(tmp_path, tiny_neox, monkeypatch, what):
    """docs/praeregistrierung.md, section 12: one arm meets a non-finite loss (or gradient) from
    step 2 on.  It stops before that step and has not run; the other arms of the phase are
    trained to the end and finalised exactly as without it, and the phase gets its done marker,
    which lists the arm under ``diverged``.  The arm gets a meta.json saying so (held-out numbers
    NaN) and no weight file; ``run_training`` returns it and raises nothing.  A rerun takes no
    step of it -- also once its steps would be finite: a diverged arm is not trained again.
    Only ``force`` retrains the phase from step 0 (here, finite: the undisturbed result)."""
    cfg = tiny_cfg(arms=[a for a in tiny_arms() if a.name in ("A1", "A3", "LIN")], seeds=(0,))
    ref = make_session(tmp_path / "ref", cfg=cfg, model=tiny_neox)
    train.run_training(ref)
    sess = make_session(tmp_path / "run", cfg=cfg, model=tiny_neox)
    paths, state = sess.paths, {"on": True}
    calls = _poison(monkeypatch, "A3", 2, what, state)
    result = train.run_training(sess)
    assert result["trained"] == ["seed0/phase1"] and result["skipped"] == ["seed0/phase2"]  # phase 2: no arms
    assert list(result["diverged"]) == ["0/A3"] and result["not_trained"] == {}
    record = result["diverged"]["0/A3"]
    assert record["step"] == 2 and record["error"].startswith(f"arm A3, step 2: non-finite {what}")
    for name in ("A1", "LIN"):  # finished, exactly as without the diverged arm
        (got, got_meta), (want, want_meta) = (load_folded(str(s.paths.weights(0, name))) for s in (sess, ref))
        assert got_meta == want_meta and _same_tree(got.state(), want.state()), name
        assert _without_timing(read_json(paths.arm_meta(0, name))) == _without_timing(
            read_json(ref.paths.arm_meta(0, name))), name
    meta = read_json(paths.arm_meta(0, "A3"))
    assert meta["diverged"] == record and meta["steps"] == 2 and "not_trained" not in meta
    assert meta["tokens_seen"] == 2 * cfg.train.batch_seqs * cfg.data.seq_len
    assert math.isnan(as_float(meta["heldout_loss"])) and meta["heldout_rates"] is None and meta["constraint"] is None
    assert (meta["experiment"], meta["config_sha256"], meta["trainer_format"]) == (cfg.name, sess.sha,
                                                                                    train.TRAINER_FORMAT)
    assert "calibration_sha256" not in meta  # not the main grid
    assert not paths.weights(0, "A3").exists()
    done = read_json(paths.train_done(0, 1))
    assert done["arms"] == ["A1", "A3", "LIN"] and done["diverged"] == {"A3": record} and done["not_trained"] == {}
    assert done["steps"] == 4
    ckpt = torch_load(paths.train_ckpt(0, 1))
    assert ckpt["arm_steps"] == {"A1": 4, "A3": 2, "LIN": 4} and ckpt["step"] == 2
    assert ckpt["diverged"] == {"A3": record}
    assert all(bool(torch.isfinite(t).all()) for t in ckpt["arms"]["A3"]["model"].values())
    steps = {}
    for r in train.read_log(paths.train_log(0, 1)):
        steps.setdefault(r["arm"], []).append(r["step"])
    assert steps == {"A1": [0, 1, 2, 3], "A3": [0, 1], "LIN": [0, 1, 2, 3]}
    # the rerun, still non-finite and once finite again: no step, the same report
    files = {p: p.read_bytes() for p in paths.seed_dir(0).rglob("*") if p.is_file()}
    for on in (True, False):
        state["on"] = on
        del calls[:]
        assert train.run_training(sess) == {"seeds": [0], "phases": [1, 2], "trained": [],
                                            "skipped": ["seed0/phase1", "seed0/phase2"],
                                            "diverged": {"0/A3": record}, "not_trained": {}}
        assert calls == []
    assert {p: p.read_bytes() for p in paths.seed_dir(0).rglob("*") if p.is_file()} == files
    # a checkpoint the phase continues from keeps the arm stopped: the done marker removed, the phase is
    # finalised again from its final checkpoint without a step
    paths.train_done(0, 1).unlink()
    assert train.run_training(sess)["diverged"] == {"0/A3": record} and calls == []
    assert read_json(paths.train_done(0, 1))["diverged"] == {"A3": record}
    # force: the phase from step 0, every arm (finite now: the undisturbed result)
    assert train.run_training(sess, force=True) == {"seeds": [0], "phases": [1, 2], "trained": ["seed0/phase1"],
                                                    "skipped": ["seed0/phase2"], **NOTHING_NOT_RUN}
    assert sorted(set(calls)) == [(n, s) for n in ("A1", "A3", "LIN") for s in range(4)]
    _assert_same_results(sess, ref)


@pytest.mark.parametrize("what", ["loss", "gradient"])
def test_a_divergence_is_recorded_at_once_and_survives_an_interruption(tmp_path, tiny_neox, monkeypatch, what):
    """docs/praeregistrierung.md, section 12 ("Ein divergierter Arm wird nicht wiederholt"), W3b
    P2-F2: the checkpoint is written right after the step in which an arm diverged, not only at
    the next regular one.  A1 diverges at step 2 (4 steps, a checkpoint every 2) and the run is
    interrupted after step 3, before the regular checkpoint after step 4: the checkpoint on disk
    records the divergence, A1 at step 2 and LIN at step 3.  The resumed run, in which A1's steps
    would now be finite (e.g. other GPU arithmetic), takes no step of A1 and only step 3 of LIN;
    A1 has no weight file and its meta.json records the divergence of the interrupted run; LIN
    ends exactly as in an undisturbed run."""
    arms = [ArmSpec(name="A1", rate_cap=0.2), ArmSpec(name="LIN", activation="identity", init="random", rate_cap=None)]
    cfg = tiny_cfg(arms=arms, seeds=(0,))
    assert (cfg.train.ckpt_every, cfg.train.max_steps) == (2, 4)
    ref = make_session(tmp_path / "ref", cfg=cfg, model=tiny_neox)
    train.run_training(ref)
    sess = make_session(tmp_path / "run", cfg=cfg, model=tiny_neox)
    paths, state = sess.paths, {"on": True}
    calls = _poison(monkeypatch, "A1", 2, what, state)
    with pytest.raises(train.TrainingInterrupted):
        train.run_training(sess, _stop_after=3)
    assert calls == [(name, step) for step in range(3) for name in ("A1", "LIN")]
    ckpt = torch_load(paths.train_ckpt(0, 1))
    assert ckpt["arm_steps"] == {"A1": 2, "LIN": 3} and ckpt["step"] == 2 and list(ckpt["diverged"]) == ["A1"]
    record = ckpt["diverged"]["A1"]
    assert record["step"] == 2 and record["error"].startswith(f"arm A1, step 2: non-finite {what}")
    state["on"] = False
    del calls[:]
    result = train.run_training(sess)
    assert calls == [("LIN", 3)]
    assert result["trained"] == ["seed0/phase1"] and result["diverged"] == {"0/A1": record}
    assert not paths.weights(0, "A1").exists() and read_json(paths.arm_meta(0, "A1"))["diverged"] == record
    assert read_json(paths.train_done(0, 1))["diverged"] == {"A1": record}
    (got, got_meta), (want, want_meta) = (load_folded(str(s.paths.weights(0, "LIN"))) for s in (sess, ref))
    assert got_meta == want_meta and _same_tree(got.state(), want.state())


def test_a_checkpoint_from_before_divergences_were_recorded_is_not_continued(tmp_path, tiny_neox, monkeypatch):
    """A checkpoint without ``diverged`` (written before divergences were recorded) whose arms
    stand at different steps comes from a divergence: continuing it would train the diverged
    arm again, so it is refused (rerun with force).  One whose arms stand at the same step is
    continued as before."""
    cfg = tiny_cfg(arms=[a for a in tiny_arms() if a.name in ("A1", "LIN")], seeds=(0,))
    sess = make_session(tmp_path, cfg=cfg, model=tiny_neox)
    path = sess.paths.train_ckpt(0, 1)
    with pytest.raises(train.TrainingInterrupted):
        train.run_training(sess, phases=(1,), _stop_after=2)
    good = torch_load(path)
    old = {k: v for k, v in good.items() if k != "diverged"}
    torch.save({**old, "arm_steps": {"A1": 1, "LIN": 2}, "step": 1}, path)
    with pytest.raises(RuntimeError, match=r"written before divergences were recorded, and its arms stand at different "
                                           r"steps \(\{'A1': 1, 'LIN': 2\}\).*not trained again.*force=True"):
        train.run_training(sess, phases=(1,))
    torch.save({**good, "diverged": {"A1": {"step": 0, "error": "x"}}}, path)  # A1 recorded at another step
    with pytest.raises(RuntimeError, match="does not fit"):
        train.run_training(sess, phases=(1,))
    torch.save(old, path)
    assert train.run_training(sess, phases=(1,))["trained"] == ["seed0/phase1"]


def test_phase2_products_paired_with_a_budget_source_that_diverged_are_removed(tmp_path, tiny_neox, monkeypatch):
    """Phase 2 does not start before phase 1 is finished.  A budget source retrained with
    --force that diverges loses its weight file (it is not the result of this training), so the
    phase-2 products made against its old weights are removed with it; phase 1 is finished (its
    done marker lists the source as diverged), and phase 2 then leaves the budget arm untrained
    (section 12): ``not_trained`` in its meta.json and in the done marker, no weight file,
    ``budgets.json`` naming the source as diverged.  The source retrained with --force once more,
    now without diverging: the products of phase 2 made against the marker are removed with
    phase 1's finalisation, and the next run trains the budget arm against the new weights."""
    arms = [ArmSpec(name="A1", rate_cap=0.2), ArmSpec(name="A2", rate_cap=None, budget_from="A1", init_rate=0.5)]
    sess = make_session(tmp_path, cfg=tiny_cfg(arms=arms, seeds=(0,)), model=tiny_neox)
    paths = sess.paths
    with pytest.raises(FileNotFoundError, match=r"phase 2 needs a finished phase 1 .*train phase 1 first"):
        train.run_training(sess, phases=(2,))
    train.run_training(sess)
    phase2 = [paths.budgets(0), paths.weights(0, "A2"), paths.arm_meta(0, "A2"), paths.train_done(0, 2)]
    assert all(p.exists() for p in phase2)
    state = {"on": True}
    calls = _poison(monkeypatch, "A1", 1, "loss", state)
    result = train.run_training(sess, phases=(1,), force=True)
    assert list(result["diverged"]) == ["0/A1"] and result["diverged"]["0/A1"]["step"] == 1
    assert not paths.weights(0, "A1").exists() and read_json(paths.arm_meta(0, "A1"))["diverged"]["step"] == 1
    assert [p for p in phase2 if p.exists()] == []
    del calls[:]
    result = train.run_training(sess, phases=(2,))
    assert result == {"seeds": [0], "phases": [2], "trained": ["seed0/phase2"], "skipped": [], "diverged": {},
                      "not_trained": {"0/A2": "budget source A1 diverged"}}
    assert calls == []  # nothing to train
    meta = read_json(paths.arm_meta(0, "A2"))
    assert meta["not_trained"] == {"reason": "budget source A1 diverged"} and "diverged" not in meta
    assert meta["budget"]["source_weights_sha256"] == train.DIVERGED_SOURCE == "diverged"
    assert not paths.weights(0, "A2").exists()
    done = read_json(paths.train_done(0, 2))
    assert done["arms"] == ["A2"] and done["not_trained"] == {"A2": {"reason": "budget source A1 diverged"}}
    assert done["diverged"] == {} and done["steps"] == 0
    budgets = read_json(paths.budgets(0))
    assert budgets["weights_sha256"] == {"A1": "diverged"} and "A1" not in budgets
    assert budgets["n_tokens"] is None and budgets["matmul_tf32"] is None
    # the whole run reports both, and trains nothing again
    diverged = read_json(paths.arm_meta(0, "A1"))["diverged"]
    assert train.run_training(sess) == {"seeds": [0], "phases": [1, 2], "trained": [],
                                        "skipped": ["seed0/phase1", "seed0/phase2"], "diverged": {"0/A1": diverged},
                                        "not_trained": {"0/A2": "budget source A1 diverged"}}
    assert calls == []
    # the source retrained without diverging: the products of phase 2 made against its marker go, A2 trains
    state["on"] = False
    assert train.run_training(sess, phases=(1,), force=True)["diverged"] == {}
    assert paths.weights(0, "A1").exists() and "diverged" not in read_json(paths.arm_meta(0, "A1"))
    assert [p for p in phase2 if p.exists()] == []
    del calls[:]
    assert train.run_training(sess) == {"seeds": [0], "phases": [1, 2], "trained": ["seed0/phase2"],
                                        "skipped": ["seed0/phase1"], **NOTHING_NOT_RUN}
    assert {name for name, _ in calls} == {"A2"}
    meta = read_json(paths.arm_meta(0, "A2"))
    assert "not_trained" not in meta and paths.weights(0, "A2").exists()
    assert meta["budget"]["source_weights_sha256"] == train._weights_sha256(paths.weights(0, "A1"))
    assert read_json(paths.budgets(0))["weights_sha256"] == {"A1": meta["budget"]["source_weights_sha256"]}


def test_the_results_of_an_arm_that_did_not_run_are_removed_with_its_weights(tmp_path, tiny_neox, monkeypatch):
    """W3b P2-F4: an arm trained, evaluated, decomposed and pair-checked, then retrained with
    --force and diverging, keeps none of it: its weight file and its evaluation, decomposition
    and pair-check files (JSON and NPZ) are removed when it is finalised as not run, and so are
    those of the budget arm that is then not trained -- they are results of a training that no
    longer exists.  The results of an arm that ran (LIN) stay as they were, byte for byte."""
    arms = [ArmSpec(name="A1", rate_cap=0.2), ArmSpec(name="LIN", activation="identity", init="random", rate_cap=None),
            ArmSpec(name="A2", rate_cap=None, budget_from="A1", init_rate=0.5)]
    sess = make_session(tmp_path, cfg=tiny_cfg(arms=arms, seeds=(0,)), model=tiny_neox)
    paths = sess.paths
    train.run_training(sess)
    results = {name: [paths.eval_json(0, name), paths.eval_npz(0, name), paths.decompose_json(0, name),
                      paths.decompose_npz(0, name), paths.paircheck_json(0, name)] for name in ("A1", "LIN", "A2")}
    for name, files in results.items():  # what the later stages wrote from the first training
        for path in files:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(f"{name} {path.name}".encode())
    _poison(monkeypatch, "A1", 2, "loss", {"on": True})
    result = train.run_training(sess, force=True)
    assert list(result["diverged"]) == ["0/A1"] and result["not_trained"] == {"0/A2": "budget source A1 diverged"}
    for name in ("A1", "A2"):
        assert [p for p in [paths.weights(0, name), *results[name]] if p.exists()] == [], name
        assert paths.arm_meta(0, name).exists()
    assert [p.read_bytes() for p in results["LIN"]] == [f"LIN {p.name}".encode() for p in results["LIN"]]
    assert paths.weights(0, "LIN").exists()


def _source_cfg(name, arms, budget_arms):
    """A one-seed config of ``arms`` (phase 1) and ``budget_arms`` (phase 2, ``(name, source)``)."""
    specs = [ArmSpec(name=a, rate_cap=0.2) for a in arms]
    specs += [ArmSpec(name=a, rate_cap=None, budget_from=source, init_rate=0.5) for a, source in budget_arms]
    return tiny_cfg(name=name, arms=specs, seeds=(0,))


def test_a_budget_arm_whose_source_did_not_run_is_not_trained(tmp_path, tiny_neox, monkeypatch):
    """docs/praeregistrierung.md, section 12: a budget arm whose budget would come from a diverged
    arm is not trained and has not run; the other budget arms of its phase train as without it.
    Known answer: the budget arm of the other source equals that of an undisturbed run (same
    weights, same budgets of its source), the not-trained arm's meta.json records the reason and
    the source's marker, the done marker of phase 2 lists it, and ``run_training`` returns it."""
    cfg = _source_cfg("exp", ["A1", "A1c"], [("A2", "A1"), ("A2c", "A1c")])
    ref = make_session(tmp_path / "ref", cfg=cfg, model=tiny_neox)
    train.run_training(ref)
    sess = make_session(tmp_path / "run", cfg=cfg, model=tiny_neox)
    paths = sess.paths
    calls = _poison(monkeypatch, "A1", 1, "loss", {"on": True})
    result = train.run_training(sess)
    assert result["trained"] == ["seed0/phase1", "seed0/phase2"] and list(result["diverged"]) == ["0/A1"]
    assert result["not_trained"] == {"0/A2": "budget source A1 diverged"}
    assert ("A2", 0) not in calls and ("A2c", 3) in calls
    for name in ("A1c", "A2c"):  # as in the undisturbed run
        (got, got_meta), (want, want_meta) = (load_folded(str(s.paths.weights(0, name))) for s in (sess, ref))
        assert got_meta == want_meta and _same_tree(got.state(), want.state()), name
    assert read_json(paths.budgets(0))["A1c"] == read_json(ref.paths.budgets(0))["A1c"]
    assert read_json(paths.budgets(0))["weights_sha256"] == {
        "A1": "diverged", "A1c": read_json(ref.paths.budgets(0))["weights_sha256"]["A1c"]}
    meta = read_json(paths.arm_meta(0, "A2"))
    assert meta["not_trained"] == {"reason": "budget source A1 diverged"}
    assert (meta["steps"], meta["tokens_seen"], meta["n_parameters"], meta["init"], meta["lr"]) == (0, 0, None, None,
                                                                                                    None)
    assert meta["budget"] == {"source": "A1", "source_weights_sha256": "diverged",
                              "ramp_frac": cfg.arm("A2").budget_ramp_frac, "mode": cfg.arm("A2").budget_mode}
    assert math.isnan(as_float(meta["heldout_pattern_kl"])) and meta["heldout_rates"] is None
    assert meta["settings"]["entry"] == "config" and meta["phase"] == 2 and meta["sparsity"] == "budget"
    assert not paths.weights(0, "A2").exists()
    done = read_json(paths.train_done(0, 2))
    assert done["arms"] == ["A2", "A2c"] and done["not_trained"] == {"A2": {"reason": "budget source A1 diverged"}}
    assert done["diverged"] == {} and done["steps"] == 4
    del calls[:]
    again = train.run_training(sess)
    assert again["trained"] == [] and calls == []
    assert (again["diverged"], again["not_trained"]) == (result["diverged"], result["not_trained"])


def test_a_budget_source_of_another_experiment_that_did_not_run(tmp_path, tiny_neox, monkeypatch):
    """An external budget source (``"<experiment>:<arm>"``, same seed and output root; e.g.
    configs/qwen3_arm2.yaml) that diverged, or was itself not trained, is handled as an own one:
    the budget arm is not trained, with the reason naming the source.  One that was never trained
    (no weights, no record of not running) stops training: train that experiment first."""
    source = make_session(tmp_path, cfg=_source_cfg("src", ["A1"], [("A2", "A1")]), model=tiny_neox)
    user = make_session(tmp_path, cfg=_source_cfg("use", [], [("B1", "src:A1"), ("B2", "src:A2")]), model=tiny_neox)
    with pytest.raises(FileNotFoundError, match=r"budget sources \['src:A1 .*', 'src:A2 .*'\].*train that experiment "
                                                r"first"):
        train.run_training(user)
    calls = _poison(monkeypatch, "A1", 0, "gradient", {"on": True})
    assert train.run_training(source)["not_trained"] == {"0/A2": "budget source A1 diverged"}
    del calls[:]
    result = train.run_training(user)
    assert result["trained"] == ["seed0/phase2"] and result["skipped"] == ["seed0/phase1"] and calls == []
    assert result["not_trained"] == {"0/B1": "budget source src:A1 diverged",
                                     "0/B2": "budget source src:A2 not trained"}
    for name, marker in (("B1", "diverged"), ("B2", "not_trained")):
        meta = read_json(user.paths.arm_meta(0, name))
        assert meta["budget"]["source_weights_sha256"] == marker and not user.paths.weights(0, name).exists()
    assert read_json(user.paths.budgets(0))["weights_sha256"] == {"src:A1": "diverged", "src:A2": "not_trained"}


# ---------------------------------------------------------------------------- budgets and phases
def test_budget_arms_are_never_paired_with_other_phase1_weights(tmp_path, tiny_neox):
    # the budget arm starts dense, so its hinge is active and its weights depend on the budget
    arms = [ArmSpec(name="A1", rate_cap=0.2), ArmSpec(name="A2", rate_cap=None, budget_from="A1", init_rate=0.5)]
    sess = make_session(tmp_path, cfg=tiny_cfg(arms=arms, seeds=(0,)), model=tiny_neox)
    paths = sess.paths
    train.run_training(sess)
    first = {name: load_folded(str(paths.weights(0, name)))[0].state() for name in ("A1", "A2")}
    first_budgets = read_json(paths.budgets(0))
    # the same weights in another file (other metadata, so other bytes) are the same weights:
    # nothing is stale
    folded, st_meta = load_folded(str(paths.weights(0, "A1")))
    file_before = sha256_file(paths.weights(0, "A1"))
    save_folded(str(paths.weights(0, "A1")), folded, {**st_meta, "note": "written again"})
    assert sha256_file(paths.weights(0, "A1")) != file_before
    assert train._stale_phase2(sess, 0, train._source_hashes(sess, 0)) == []
    assert train.run_training(sess)["trained"] == []
    # one weight changed in the last bit: stale
    nudged, _ = load_folded(str(paths.weights(0, "A1")))
    nudged.k.dec[0, 0, 0] = torch.nextafter(nudged.k.dec[0, 0, 0], torch.tensor(float("inf")))
    save_folded(str(paths.weights(0, "A1")), nudged, st_meta)
    assert train._stale_phase2(sess, 0, train._source_hashes(sess, 0)) == ["train/budgets.json",
                                                                          "arms/A2/meta.json"]
    # the phase-1 weights on disk are replaced (all biases raised: more firing)
    folded.q.b.add_(0.5)
    folded.k.b.add_(0.5)
    save_folded(str(paths.weights(0, "A1")), folded, st_meta)
    want = _rates(folded, _stream_x(sess))
    # -> phase 2 is not "finished" any more; budgets are measured again and A2 is retrained
    assert train.run_training(sess) == {"seeds": [0], "phases": [1, 2], "skipped": ["seed0/phase1"],
                                        "trained": ["seed0/phase2"], **NOTHING_NOT_RUN}
    budgets = read_json(paths.budgets(0))
    assert budgets["weights_sha256"] != first_budgets["weights_sha256"]
    for side in SIDES:
        assert budgets["A1"][side]["rate_head"] == pytest.approx(want[side].mean(dim=1).tolist(), abs=1e-12)
        raised = [b - a for a, b in zip(first_budgets["A1"][side]["rate_head"], budgets["A1"][side]["rate_head"])]
        assert min(raised) > 0.05
        assert read_json(paths.arm_meta(0, "A2"))["budget"][side]["target"] == pytest.approx(
            budgets["A1"][side]["rate_head"], abs=1e-7)
    assert not _same_tree(load_folded(str(paths.weights(0, "A2")))[0].state(), first["A2"])
    assert train.run_training(sess)["trained"] == []
    # phase 1 is trained again: as soon as its weights are rewritten, everything of phase 2 goes
    assert train.run_training(sess, phases=(1,), force=True)["trained"] == ["seed0/phase1"]
    assert _same_tree(load_folded(str(paths.weights(0, "A1")))[0].state(), first["A1"])
    for gone in (paths.budgets(0), paths.train_done(0, 2), paths.train_ckpt(0, 2), paths.train_log(0, 2),
                 paths.weights(0, "A2"), paths.arm_meta(0, "A2")):
        assert not gone.exists(), gone
    assert train.run_training(sess)["trained"] == ["seed0/phase2"]
    assert _same_tree(load_folded(str(paths.weights(0, "A2")))[0].state(), first["A2"])
    assert _without_timing(read_json(paths.budgets(0))) == _without_timing(first_budgets)


def test_phase_2_needs_phase_1_and_an_empty_phase_is_marked(tmp_path, tiny_neox):
    cfg = tiny_cfg(arms=[a for a in tiny_arms() if a.name in ("A1", "A2")], seeds=(0,))
    sess = make_session(tmp_path / "a", cfg=cfg, model=tiny_neox)
    with pytest.raises(FileNotFoundError, match="train phase 1 first"):
        train.run_training(sess, phases=(2,))
    assert not sess.paths.budgets(0).exists() and not sess.paths.train_ckpt(0, 2).exists()
    assert not sess.paths.train_done(0, 2).exists()
    # no budget arms: phase 2 is recorded as done without training anything
    cfg = tiny_cfg(arms=[a for a in tiny_arms() if a.name in ("A1", "LIN")], seeds=(0,))
    sess = make_session(tmp_path / "b", cfg=cfg, model=tiny_neox)
    assert train.run_training(sess, phases=(2,)) == {"seeds": [0], "phases": [2], "trained": [],
                                                     "skipped": ["seed0/phase2"], **NOTHING_NOT_RUN}
    assert _files(sess) == ["config.json", "seed0/train/phase2.done.json"]  # nothing was computed for it
    assert train.run_training(sess) == {"seeds": [0], "phases": [1, 2], "trained": ["seed0/phase1"],
                                        "skipped": ["seed0/phase2"], **NOTHING_NOT_RUN}
    done = read_json(sess.paths.train_done(0, 2))
    assert done["arms"] == [] and done["steps"] == 0 and done["config_sha256"] == sess.sha
    assert not sess.paths.budgets(0).exists()
    assert train.run_training(sess)["skipped"] == ["seed0/phase1", "seed0/phase2"]
    assert train.run_training(sess, force=True) == {"seeds": [0], "phases": [1, 2], "trained": ["seed0/phase1"],
                                                    "skipped": ["seed0/phase2"], **NOTHING_NOT_RUN}
    assert sess.paths.train_done(0, 2).exists()


# ---------------------------------------------------------------------------- lost and foreign files
def _without(snapshot, *names):
    return {k: v for k, v in snapshot.items() if k not in names}


def test_a_lost_file_never_costs_trained_arms(tmp_path, tiny_neox, monkeypatch):
    """Missing files of a finished run are never a reason to delete or retrain finished arms.
    Missing source weights stop phase 2 before anything is touched (also with ``force``); a
    lost ``budgets.json`` is measured again and accepted only if it equals the budgets the
    trained arms recorded; a budget arm whose recorded budget differs is refused; only a
    record of other source weights removes the phase-2 products."""
    sess = make_session(tmp_path, cfg=_two_phase_cfg(), model=tiny_neox)
    paths = sess.paths
    train.run_training(sess)
    steps = _count_steps(monkeypatch)
    first = _snapshot(sess)
    first_budgets = read_json(paths.budgets(0))
    first_a2 = load_folded(str(paths.weights(0, "A2")))[0].state()
    weights_a1, budgets_json = "seed0/arms/A1/weights.safetensors", "seed0/train/budgets.json"
    # the weights of the budget source are gone
    kept = paths.weights(0, "A1").read_bytes()
    paths.weights(0, "A1").unlink()
    for force in (False, True):
        with pytest.raises(FileNotFoundError, match=r"weights of its budget sources \['A1 \(.*A1/weights.safetensors\)'\]: "
                                                    r"train phase 1 first"):
            train.run_training(sess, phases=(2,), force=force)
    assert _snapshot(sess) == _without(first, weights_a1) and steps == []
    paths.weights(0, "A1").write_bytes(kept)
    assert train.run_training(sess)["skipped"] == ["seed0/phase1", "seed0/phase2"]
    assert _snapshot(sess) == first and steps == []
    # budgets.json is gone: measured again, equal to the recorded budgets, nothing else touched
    paths.budgets(0).unlink()
    assert train.run_training(sess) == {"seeds": [0], "phases": [1, 2], "trained": [],
                                        "skipped": ["seed0/phase1", "seed0/phase2"], **NOTHING_NOT_RUN}
    assert steps == [] and _without(_snapshot(sess), budgets_json) == _without(first, budgets_json)
    assert _without_timing(read_json(paths.budgets(0))) == _without_timing(first_budgets)
    # budgets.json is gone and the budget arm records another budget: refused, nothing changes
    paths.budgets(0).unlink()
    meta = read_json(paths.arm_meta(0, "A2"))
    meta["budget"]["k"]["target"][1] += 1e-3
    write_json(paths.arm_meta(0, "A2"), meta)
    tampered = _snapshot(sess)
    with pytest.raises(RuntimeError, match="arm A2 was trained against other budgets"):
        train.run_training(sess)
    assert _snapshot(sess) == tampered and steps == []
    # the remedy named in the message: phase 2 again from step 0, with the same result as before
    assert train.run_training(sess, phases=(2,), force=True)["trained"] == ["seed0/phase2"]
    assert steps == [(s, "A2") for s in range(4)]
    assert _without_timing(read_json(paths.budgets(0))) == _without_timing(first_budgets)
    assert _same_tree(load_folded(str(paths.weights(0, "A2")))[0].state(), first_a2)
    # budgets.json is gone and the source weights were replaced: the phase-2 products recorded
    # against the old weights go, budgets are measured on the new ones, A2 is trained again
    steps.clear()
    paths.budgets(0).unlink()
    folded, st_meta = load_folded(str(paths.weights(0, "A1")))
    folded.q.b.add_(0.5)
    folded.k.b.add_(0.5)
    save_folded(str(paths.weights(0, "A1")), folded, st_meta)
    assert train.run_training(sess)["trained"] == ["seed0/phase2"]
    assert steps == [(s, "A2") for s in range(4)]
    want = _rates(folded, _stream_x(sess))
    budgets = read_json(paths.budgets(0))
    for side in SIDES:
        assert budgets["A1"][side]["rate_head"] == pytest.approx(want[side].mean(dim=1).tolist(), abs=1e-12)
        assert read_json(paths.arm_meta(0, "A2"))["budget"][side]["target"] == pytest.approx(
            budgets["A1"][side]["rate_head"], abs=1e-7)


def test_a_lost_result_file_is_finalised_again_never_retrained(tmp_path, tiny_neox, monkeypatch):
    """A finished phase with a missing output is finalised again from its final checkpoint:
    no training step, every weight file keeps its bytes, the other phase stays.  Without a
    final checkpoint the run stops with a RuntimeError instead of retraining every arm."""
    arms = [ArmSpec(name="A1", rate_cap=0.2), ArmSpec(name="A3", rate_cap=0.2, static_bias=True),
            ArmSpec(name="A2", rate_cap=None, budget_from="A1", init_rate=0.5)]
    sess = make_session(tmp_path, cfg=tiny_cfg(arms=arms, seeds=(0,)), model=tiny_neox)
    paths = sess.paths
    train.run_training(sess)
    steps = _count_steps(monkeypatch)
    first = _snapshot(sess)
    first_meta = read_json(paths.arm_meta(0, "A3"))
    first_log = train.read_log(paths.train_log(0, 1))
    rewritten = {"seed0/arms/A1/meta.json", "seed0/arms/A3/meta.json", "seed0/train/phase1.done.json"}
    paths.arm_meta(0, "A3").unlink()
    assert train.run_training(sess) == {"seeds": [0], "phases": [1, 2], "trained": ["seed0/phase1"],
                                        "skipped": ["seed0/phase2"], **NOTHING_NOT_RUN}
    now = _snapshot(sess)
    assert steps == [] and set(now) == set(first)
    assert {k for k in first if now[k] != first[k]} <= rewritten  # meta files and done marker only
    assert _without_timing(read_json(paths.arm_meta(0, "A3"))) == _without_timing(first_meta)
    # the meta file and the final checkpoint are gone: nothing to finalise from
    paths.arm_meta(0, "A3").unlink()
    paths.train_ckpt(0, 1).unlink()
    before = _snapshot(sess)
    with pytest.raises(RuntimeError, match=r"seed 0 phase 1 is finished \(done marker\) but "
                                           r"\['arms/A3/meta.json'\] are missing"):
        train.run_training(sess)
    assert _snapshot(sess) == before and steps == []
    # the remedy named in the message: phase 1 from step 0; the same tensors, so the weight
    # files keep their bytes and phase 2 stays valid
    assert train.run_training(sess, phases=(1,), force=True)["trained"] == ["seed0/phase1"]
    assert steps == [(s, name) for s in range(4) for name in ("A1", "A3")]
    now = _snapshot(sess)
    assert set(now) == set(first)  # besides those rewritten, checkpoint and log differ in wall-clock entries
    assert {k for k in first if now[k] != first[k]} <= rewritten | {"seed0/train/phase1.ckpt.pt",
                                                                    "seed0/train/phase1.log.jsonl"}
    assert _without_timing(train.read_log(paths.train_log(0, 1))) == _without_timing(first_log)
    assert train.run_training(sess)["skipped"] == ["seed0/phase1", "seed0/phase2"]


def test_products_of_other_inputs_are_refused(tmp_path, tiny_neox, monkeypatch):
    """Every product records experiment, config hash and token-pool hashes; nothing of other
    inputs is skipped, continued or paired with (here: pools "a" and "b" of equal tokens,
    which only their recorded hashes tell apart, and a seed directory of another config)."""
    sess = make_session(tmp_path / "run", cfg=_two_phase_cfg(ckpt_every=1), model=tiny_neox)
    paths = sess.paths
    _fake_pool_hashes(sess.pool, "a")
    with pytest.raises(train.TrainingInterrupted):
        train.run_training(sess, phases=(1,), _stop_after=2)
    steps = _count_steps(monkeypatch)
    # pool b while phase 1 is unfinished: neither the basis nor the checkpoint of pool a is used
    _fake_pool_hashes(sess.pool, "b")
    before = _snapshot(sess)
    with pytest.raises(RuntimeError, match=r"basis.pt was fitted for other inputs \(pool_sha256 differ\)"):
        train.run_training(sess)
    assert _snapshot(sess) == before
    paths.basis(0).unlink()
    with pytest.raises(RuntimeError, match=r"phase1.ckpt.pt was written for other inputs \(pool_sha256 differ\)"):
        train.run_training(sess)
    assert steps == [] and torch_load(paths.basis(0))["pool_sha256"] == {k: "b" * 64 for k in
                                                                         ("train", "stream_val", "eval_docs")}
    assert train.run_training(sess, force=True)["trained"] == ["seed0/phase1", "seed0/phase2"]
    assert steps == [(s, "A1") for s in range(4)] + [(s, "A2") for s in range(4)]
    # finished on pool b; pool a again: refused for both phases, also when phase 2 alone is forced
    steps.clear()
    _fake_pool_hashes(sess.pool, "a")
    finished = _snapshot(sess)
    for phases, force in (((1, 2), False), ((2,), False), ((2,), True)):
        with pytest.raises(RuntimeError, match="made from other inputs") as err:
            train.run_training(sess, phases=phases, force=force)
        for name in ("train/phase1.done.json", "arms/A1/meta.json", "arms/A1/weights.safetensors"):
            assert f"{name} (pool_sha256)" in str(err.value)
        assert ("train/budgets.json (pool_sha256)" in str(err.value)) == (not force)
    assert _snapshot(sess) == finished and steps == []
    # a seed directory of another config copied into the run directory
    other_cfg = _two_phase_cfg()
    other_cfg.train.lr = 2e-2
    other = make_session(tmp_path / "other", cfg=other_cfg, model=tiny_neox)
    train.run_training(other)
    fresh = make_session(tmp_path / "fresh", cfg=_two_phase_cfg(), model=tiny_neox)
    shutil.copytree(other.paths.seed_dir(0), fresh.paths.seed_dir(0))
    steps.clear()
    with pytest.raises(RuntimeError, match=r"arms/A2/weights.safetensors \(config_sha256\)"):
        train.run_training(fresh)
    with pytest.raises(RuntimeError, match=r"basis.pt was fitted for other inputs \(config_sha256 differ\)"):
        train.run_training(fresh, force=True)  # force retrains, but never on a foreign basis
    assert steps == []
    fresh.paths.basis(0).unlink()
    assert train.run_training(fresh, force=True)["trained"] == ["seed0/phase1", "seed0/phase2"]
    assert train._foreign_products(fresh, 0, train._identity(fresh), set()) == []
    ref = make_session(tmp_path / "ref", cfg=_two_phase_cfg(), model=tiny_neox)
    train.run_training(ref)
    _assert_same_results(fresh, ref)


def test_products_of_another_student_format_are_neither_skipped_nor_resumed(tmp_path, tiny_neox, monkeypatch):
    """Products record ``neurons.STUDENT_FORMAT``.  A phase finished under another format, or
    under none (the code before the input centring wrote no marker), is not skipped as finished;
    a checkpoint of another or no format is not continued; the basis of another format is not
    reused (not even with force): every refusal names the field."""
    sess = make_session(tmp_path / "finished", cfg=_two_phase_cfg(), model=tiny_neox)
    train.run_training(sess)
    steps = _count_steps(monkeypatch)
    before = _snapshot(sess)
    monkeypatch.setattr(train, "STUDENT_FORMAT", "centred-input-0")
    with pytest.raises(RuntimeError, match="made from other inputs") as err:
        train.run_training(sess)
    for name in ("train/phase1.done.json", "train/phase2.done.json", "train/budgets.json", "arms/A1/meta.json",
                 "arms/A2/weights.safetensors"):
        assert f"{name} (student_format)" in str(err.value)
    with pytest.raises(RuntimeError, match=r"basis.pt was fitted for other inputs \(student_format differ\)"):
        train.run_training(sess, force=True)
    assert steps == [] and _snapshot(sess) == before
    monkeypatch.setattr(train, "STUDENT_FORMAT", STUDENT_FORMAT)
    # no marker at all (as the code before the centring wrote): the done marker and meta files without it
    for path in (sess.paths.train_done(0, 1), sess.paths.arm_meta(0, "A1")):
        stored = read_json(path)
        del stored["student_format"]
        write_json(path, stored)
    with pytest.raises(RuntimeError, match=r"train/phase1.done.json \(student_format\).*arms/A1/meta.json "
                                           r"\(student_format\)"):
        train.run_training(sess)
    assert steps == []
    # an interrupted phase whose checkpoint has no marker is not continued
    fresh = make_session(tmp_path / "interrupted", cfg=_two_phase_cfg(), model=tiny_neox)
    with pytest.raises(train.TrainingInterrupted):
        train.run_training(fresh, phases=(1,), _stop_after=2)
    ckpt = torch_load(fresh.paths.train_ckpt(0, 1))
    del ckpt["student_format"]
    atomic_torch_save(fresh.paths.train_ckpt(0, 1), ckpt)
    steps.clear()
    with pytest.raises(RuntimeError, match=r"phase1.ckpt.pt was written for other inputs \(student_format differ\)"):
        train.run_training(fresh)
    assert steps == []
    assert train.run_training(fresh, force=True)["trained"] == ["seed0/phase1", "seed0/phase2"]


def test_products_of_another_trainer_format_are_retrained_only_with_force(tmp_path, tiny_neox, monkeypatch):
    """Training products record ``train.TRAINER_FORMAT``.  Products written before the carrier
    of the pinned side changed (no ``trainer_format``) or by another version are neither skipped
    as finished nor continued; the refusal names the field.  ``force`` retrains them on the kept
    basis (``basis.pt`` does not depend on the update rule and does not record it)."""
    sess = make_session(tmp_path / "finished", cfg=_two_phase_cfg(), model=tiny_neox)
    train.run_training(sess)
    steps = _count_steps(monkeypatch)
    basis = sess.paths.basis(0).read_bytes()
    monkeypatch.setattr(train, "TRAINER_FORMAT", "pinned-carrier-0")
    with pytest.raises(RuntimeError, match="made from other inputs") as err:
        train.run_training(sess)
    for name in ("train/phase1.done.json", "train/phase2.done.json", "train/budgets.json", "arms/A1/meta.json",
                 "arms/A2/weights.safetensors"):
        assert f"{name} (trainer_format)" in str(err.value)
    assert steps == []
    assert train.run_training(sess, force=True)["trained"] == ["seed0/phase1", "seed0/phase2"]
    assert read_json(sess.paths.arm_meta(0, "A1"))["trainer_format"] == "pinned-carrier-0"
    assert sess.paths.basis(0).read_bytes() == basis
    monkeypatch.setattr(train, "TRAINER_FORMAT", "pinned-carrier-1")
    # an interrupted phase whose checkpoint has no marker (written before the field existed) is not continued
    fresh = make_session(tmp_path / "interrupted", cfg=_two_phase_cfg(), model=tiny_neox)
    with pytest.raises(train.TrainingInterrupted):
        train.run_training(fresh, phases=(1,), _stop_after=2)
    ckpt = torch_load(fresh.paths.train_ckpt(0, 1))
    del ckpt["trainer_format"]
    atomic_torch_save(fresh.paths.train_ckpt(0, 1), ckpt)
    steps.clear()
    with pytest.raises(RuntimeError, match=r"phase1.ckpt.pt was written for other inputs \(trainer_format differ\)"):
        train.run_training(fresh)
    assert steps == []


def test_arms_are_trained_only_for_their_planned_seeds(tmp_path, tiny_neox):
    """``ArmSpec.seeds``: an arm is trained, finalised and paired only for its planned seeds; a
    phase with no planned arm is recorded as done (its marker says so) and skipped."""
    arms = [ArmSpec(name="A1", rate_cap=0.2), ArmSpec(name="A1c", rate_cap=0.1, seeds=[1]),
            ArmSpec(name="A2", rate_cap=None, budget_from="A1", seeds=[0]),
            ArmSpec(name="A2c", rate_cap=None, budget_from="A1c", seeds=[1]),
            ArmSpec(name="L", activation="identity", init="random", rate_cap=None, seeds=[0])]
    cfg = tiny_cfg(arms=arms, seeds=(0, 1, 2))
    assert [cfg.arm_seeds(a.name) for a in arms] == [[0, 1, 2], [1], [0], [1], [0]]
    sess = make_session(tmp_path, cfg=cfg, model=tiny_neox)
    steps = []
    real_step = train._arm_step
    train_step = lambda arm, *args: (steps.append((args[6], arm.spec.name)), real_step(arm, *args))[1]  # noqa: E731
    with pytest.MonkeyPatch.context() as m:
        m.setattr(train, "_arm_step", train_step)
        result = train.run_training(sess)
    assert result["trained"] == ["seed0/phase1", "seed0/phase2", "seed1/phase1", "seed1/phase2", "seed2/phase1"]
    assert result["skipped"] == ["seed2/phase2"]
    planned = {0: {"A1", "A2", "L"}, 1: {"A1", "A1c", "A2c"}, 2: {"A1"}}
    for seed, names in planned.items():
        for spec in arms:
            assert sess.paths.weights(seed, spec.name).exists() == (spec.name in names), (seed, spec.name)
            assert sess.paths.arm_meta(seed, spec.name).exists() == (spec.name in names), (seed, spec.name)
        done = read_json(sess.paths.train_done(seed, 1))
        assert done["arms"] == [a.name for a in arms if a.phase == 1 and a.name in names]
    assert set(read_json(sess.paths.budgets(0))["weights_sha256"]) == {"A1"}
    assert set(read_json(sess.paths.budgets(1))["weights_sha256"]) == {"A1c"}
    assert not sess.paths.budgets(2).exists()
    marker = read_json(sess.paths.train_done(2, 2))
    assert marker["arms"] == [] and marker["note"] == "no arms in this phase"
    assert sorted({name for _, name in steps}) == ["A1", "A1c", "A2", "A2c", "L"]
    assert len(steps) == 4 * (3 + 3 + 1)  # 4 steps per trained (seed, arm): 3 arms of seed 0, 3 of seed 1, 1 of seed 2
    assert train.run_training(sess)["trained"] == []
    # a budget arm planned for a seed its source is not planned for is refused by the config
    with pytest.raises(ConfigError, match=r"arms\[A2c\]\.seeds: seeds \[0\] are not planned for its budget source "
                                          r"A1c"):
        tiny_cfg(arms=[*arms[:3], dataclasses.replace(arms[3], seeds=[0, 1])], seeds=(0, 1, 2))


def test_an_external_budget_source_is_paired_by_its_weights(tmp_path, tiny_neox):
    """``budget_from: "<experiment>:<arm>"``: the budget is measured on the trained arm of the
    other experiment under the same output root (same seed); the budget arm records the hash of
    those weights; weights of the source that change afterwards make the phase-2 products stale:
    removed and trained again, never paired with the new weights."""
    src = make_session(tmp_path, cfg=tiny_cfg(name="src", arms=[ArmSpec(name="A1", rate_cap=0.2)], seeds=(0,)),
                       model=tiny_neox)
    cfg = tiny_cfg(name="ext", arms=[ArmSpec(name="B", rate_cap=None, budget_from="src:A1")], seeds=(0,))
    sess = make_session(tmp_path, cfg=cfg, model=tiny_neox)
    with pytest.raises(FileNotFoundError, match=r"src:A1 \(.*src/seed0/arms/A1/weights.safetensors\).*train that "
                                                r"experiment first"):
        train.run_training(sess)
    train.run_training(src)
    assert train.run_training(sess) == {"seeds": [0], "phases": [1, 2], "trained": ["seed0/phase2"],
                                        "skipped": ["seed0/phase1"], **NOTHING_NOT_RUN}
    source = src.paths.weights(0, "A1")
    budgets = read_json(sess.paths.budgets(0))
    assert budgets["weights_sha256"] == {"src:A1": train._weights_sha256(source)}
    x = _stream_x(sess)
    want = _rates(load_folded(str(source))[0], x)
    for side in SIDES:
        assert budgets["src:A1"][side]["rate_head"] == pytest.approx(want[side].mean(dim=1).tolist(), abs=1e-12)
    meta = read_json(sess.paths.arm_meta(0, "B"))
    assert meta["budget"]["source"] == "src:A1"
    assert meta["budget"]["source_weights_sha256"] == train._weights_sha256(source)
    assert train.run_training(sess)["trained"] == []  # paired and finished
    # the source experiment is trained again with other weights: the budget arm is trained again
    make_arm_weights(src, 0, src.cfg.arm("A1"), perturb=0.3)
    assert train.run_training(sess)["trained"] == ["seed0/phase2"]
    assert read_json(sess.paths.budgets(0))["weights_sha256"] == {"src:A1": train._weights_sha256(source)}
    assert read_json(sess.paths.arm_meta(0, "B"))["budget"]["source_weights_sha256"] == train._weights_sha256(source)
    assert read_json(sess.paths.budgets(0))["src:A1"] != budgets["src:A1"]
    # the config names its own experiment as an external source: refused, with the plain form
    with pytest.raises(ConfigError, match=r"budget_from='ext:A1' names this experiment; write budget_from: A1"):
        tiny_cfg(name="ext", arms=[ArmSpec(name="A1", rate_cap=0.2),
                                   ArmSpec(name="B", rate_cap=None, budget_from="ext:A1")])


@pytest.mark.parametrize("case", ["empty held-out stream", "linear budget source", "ReLU arm without constraint",
                                  "reserved budget source name", "pool of another length"])
def test_unusable_inputs_are_refused_before_any_work(tmp_path, tiny_neox, monkeypatch, case):
    """Inputs that cannot give a complete result fail before the first token is processed.  The
    config errors among them are rejected by ``ExperimentCfg.validate`` already (the message
    names the key); the trainer refuses them also in a config built in code without it."""
    arms = [ArmSpec(name="A1", rate_cap=0.2), ArmSpec(name="A2", rate_cap=None, budget_from="A1")]
    cfg = tiny_cfg(arms=arms, seeds=(0,))
    if case == "linear budget source":
        arms = [ArmSpec(name="LIN", activation="identity", init="random", rate_cap=None),
                ArmSpec(name="A2", rate_cap=None, budget_from="LIN")]
    elif case == "ReLU arm without constraint":
        arms = [arms[0], ArmSpec(name="free", rate_cap=None)]
    elif case == "reserved budget source name":
        arms = [ArmSpec(name="n_tokens", rate_cap=0.2), ArmSpec(name="A2", rate_cap=None, budget_from="n_tokens")]
    cfg.arms = arms
    config_message = {"linear budget source": r"arms\[A2\]\.budget_from: the budget source LIN has no firing rates",
                      "ReLU arm without constraint": r"arms \['free'\]: a ReLU arm needs rate_cap or budget_from",
                      "reserved budget source name": r"arms\[A2\]\.budget_from: the arm name 'n_tokens' collides"}
    if case in config_message:
        with pytest.raises(ConfigError, match=config_message[case]):
            cfg.validate()
    sess = make_session(tmp_path, cfg=cfg, model=tiny_neox)
    if case == "empty held-out stream":
        sess.pool.stream_val = sess.pool.stream_val[:0]
    elif case == "pool of another length":
        sess.pool = make_pool(seq_len=16, n_train=48, n_val=6, n_docs=5, eval_len=64)
    message = {"empty held-out stream": r"held-out stream \(pool.stream_val\) is empty",
               "linear budget source": r"budget sources \['LIN'\] have no firing rates",
               "ReLU arm without constraint": r"arms \['free'\]: a ReLU arm needs rate_cap or budget_from",
               "reserved budget source name": r"arm names \['n_tokens'\] collide with reserved keys",
               "pool of another length": "token pool has seq_len 16, the config says 32"}[case]
    captured = []
    real_capture = sess.adapter.capture_x
    monkeypatch.setattr(sess.adapter, "capture_x",
                        lambda *args, **kwargs: (captured.append(1), real_capture(*args, **kwargs))[1])
    with pytest.raises(ValueError, match=message):
        train.run_training(sess)
    with pytest.raises(ValueError, match=message):
        train.benchmark(sess, steps=1)
    assert captured == [] and _files(sess) == ["config.json"]


def test_total_steps(tmp_path, tiny_neox):
    sess = make_session(tmp_path, cfg=tiny_cfg(seeds=(0,)), model=tiny_neox)
    assert sess.pool.n_train == 24
    t = sess.cfg.train
    for batch, limit, want in [(4, None, 6), (4, 100, 6), (4, 4, 4), (5, None, 4), (24, None, 1)]:
        t.batch_seqs, t.max_steps = batch, limit
        assert train.total_steps(sess) == want
    for batch, limit in [(25, None), (4, 0), (0, None)]:
        t.batch_seqs, t.max_steps = batch, limit
        with pytest.raises(ValueError):
            train.total_steps(sess)


# ---------------------------------------------------------------------------- calibration, small helpers
def test_calibration_inputs_brute_force_and_subsample(tmp_path, tiny_qwen, monkeypatch):
    sess = make_session(tmp_path, arch="qwen", cfg=tiny_cfg(seeds=(0, 1)), model=tiny_qwen)
    t, pool, ad = sess.cfg.train, sess.pool, sess.adapter
    d_model = ad.geometry.d_model
    n_all = t.calib_seqs * (pool.seq_len - t.calib_min_pos)  # 8 sequences x 28 positions
    full = {}
    for seed in (0, 1):
        ids = pool.train_batch(pool.calib_indices(seed, t.calib_seqs))
        want = ad.capture_x(sess.model, ids)[:, t.calib_min_pos:].reshape(-1, d_model)
        full[seed] = train.calibration_inputs(sess, seed)
        assert full[seed].shape == (n_all, d_model) and full[seed].dtype == torch.float32
        assert torch.allclose(full[seed], want, atol=1e-5)
    # more rows than the limit: a random subset drawn with the seed, in the original order
    for limit in (50, n_all - 1):
        monkeypatch.setattr(train, "CALIB_MAX_TOKENS", limit)
        for seed in (0, 1):
            keep = torch.randperm(n_all, generator=torch.Generator().manual_seed(seed))[:limit].sort().values
            assert len(set(keep.tolist())) == limit
            sub = train.calibration_inputs(sess, seed)
            assert sub.shape == (limit, d_model) and torch.equal(sub, full[seed][keep])
    monkeypatch.setattr(train, "CALIB_MAX_TOKENS", n_all)  # exactly at the limit: everything
    assert torch.equal(train.calibration_inputs(sess, 0), full[0])
    sess.cfg.train.calib_min_pos = pool.seq_len
    with pytest.raises(ValueError):
        train.calibration_inputs(sess, 0)


def test_stored_basis_is_reused_and_checked(tmp_path, tiny_neox):
    sess = make_session(tmp_path, cfg=tiny_cfg(seeds=(0, 1)), model=tiny_neox)
    x = train.calibration_inputs(sess, 0)
    assert not sess.paths.basis(0).exists()
    unsaved = train.load_or_fit_basis(sess, 0, x, save=False)
    assert not sess.paths.basis(0).exists()
    fitted = train.load_or_fit_basis(sess, 0, x)
    want = fit_basis(sess.adapter, x, 0)
    assert _same_tree(fitted.state(), want.state()) and _same_tree(unsaved.state(), want.state())
    # the stored basis wins over a new fit (here: on other data)
    loaded = train.load_or_fit_basis(sess, 0, torch.randn(300, x.shape[1], generator=torch.Generator().manual_seed(0)))
    assert _same_tree(loaded.state(), want.state())
    # a basis file of another seed is refused
    sess.paths.basis(1).parent.mkdir(parents=True, exist_ok=True)
    sess.paths.basis(1).write_bytes(sess.paths.basis(0).read_bytes())
    with pytest.raises(RuntimeError, match="fitted for seed 0"):
        train.load_or_fit_basis(sess, 1, x)


def _fp32_settings():
    """Name -> ``fp32_precision`` of every per-backend float32 setting of this torch."""
    return {name: obj.fp32_precision for name, obj in precision.fp32_backend_settings().items()}


def _restore_fp32_settings(saved):
    for name, obj in precision.fp32_backend_settings().items():
        obj.fp32_precision = saved[name]


@pytest.mark.parametrize("outer", ["none", "tf32", "ieee"])
def test_tf32_only_inside_training_and_autocast_only_on_cuda(outer, monkeypatch):
    """``_tf32_matmul``: nothing changes off CUDA; on CUDA the cuBLAS float32 setting is "tf32"
    inside and afterwards what it was, also after a crash and nested inside
    ``precision.ieee_float32()`` (the training steps run inside the measurement precision of
    ``run_training``, which sets "ieee").  ``_cuda_matmul_tf32`` reads it back.  Torch without
    per-backend settings: the legacy switch, restored."""
    cpu, cuda = torch.device("cpu"), torch.device("cuda")
    backends = precision.fp32_backend_settings()
    assert "cuda.matmul" in backends  # torch of this project's environment (2.16) has them
    setting = backends["cuda.matmul"]
    saved = _fp32_settings()
    try:
        setting.fp32_precision = outer
        with train._tf32_matmul(cpu):
            assert setting.fp32_precision == outer
        with train._tf32_matmul(cuda):
            assert setting.fp32_precision == "tf32" and train._cuda_matmul_tf32(cuda) is True
        assert setting.fp32_precision == outer and train._cuda_matmul_tf32(cpu) is False
        with precision.ieee_float32():
            assert setting.fp32_precision == "ieee" and train._cuda_matmul_tf32(cuda) is False
            with train._tf32_matmul(cuda):
                assert setting.fp32_precision == "tf32" and train._cuda_matmul_tf32(cuda) is True
            assert setting.fp32_precision == "ieee"
            with pytest.raises(KeyError):
                with train._tf32_matmul(cuda):
                    raise KeyError("crash inside training")
            assert setting.fp32_precision == "ieee"
        assert setting.fp32_precision == outer
    finally:
        _restore_fp32_settings(saved)
    monkeypatch.setattr(precision, "fp32_backend_settings", lambda: {})
    previous = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        with train._tf32_matmul(cuda):
            assert torch.backends.cuda.matmul.allow_tf32 is True and train._cuda_matmul_tf32(cuda) is True
        assert torch.backends.cuda.matmul.allow_tf32 is False and train._cuda_matmul_tf32(cuda) is False
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous
    _restore_fp32_settings(saved)
    for name, dtype in (("bfloat16", torch.bfloat16), ("float16", torch.float16), ("float32", None)):
        assert train.prefix_autocast_dtype(TrainCfg(prefix_autocast=name), cuda) is dtype
        assert train.prefix_autocast_dtype(TrainCfg(prefix_autocast=name), cpu) is None


@pytest.mark.parametrize("arch", ["neox", "qwen"])
def test_heldout_kl_of_an_exact_copy_is_zero_up_to_float64_rounding(tmp_path, tiny_neox, tiny_qwen, arch):
    """A student initialised as the identity map of the native projections (``ica_identity``)
    reproduces q and k up to float32 rounding; its pattern KL is about 1e-13.  The held-out KL
    must show that: not negative and below 1e-11 (a float32 KL is off by about 1e-9, with
    either sign)."""
    spec = ArmSpec(name="ID", rate_cap=0.2, init="ica_identity")
    sess = make_session(tmp_path, arch=arch, cfg=tiny_cfg(arms=[spec], seeds=(0,)),
                        model=_model(arch, tiny_neox, tiny_qwen))
    ad = sess.adapter
    x_calib = train.calibration_inputs(sess, 0)
    student, _ = build_student(spec, ad, fit_basis(ad, x_calib, 0), x_calib, 0, sess.cfg.train.pin_momentum)
    student.eval()
    folded = _fold_by_hand(student)
    x = _stream_x(sess)
    for side, native in (("q", ad.native_q(x)), ("k", ad.native_k(x))):  # the copy is exact up to rounding
        y, _ = _side_output_by_hand(getattr(folded, side), x)
        assert float((y - native).abs().max()) <= 1e-5 * float(native.abs().max()), side
    by_hand = _heldout_by_hand(ad, folded, x)["kl"]
    got = train._stream_val_pass(sess, {"ID": student.fold()}, fidelity=True)["ID"]["pattern_kl"]
    assert 0.0 <= by_hand < 1e-11 and 0.0 <= got < 1e-11, (by_hand, got)


def test_measurements_run_without_tf32_and_autocast_whatever_the_process_set(tmp_path, tiny_qwen, monkeypatch):
    """The process allows reduced precision (cuBLAS "tf32", oneDNN "bf16").  Every capture of
    layer inputs for a measurement (calibration, budgets, held-out numbers; also in the
    benchmark) must run without autocast and with IEEE products on every backend; the captures
    of the training steps get the autocast dtype and TF32 on cuBLAS, oneDNN (CPU) stays IEEE.
    CUDA is simulated: the TF32 block of the training steps is ``_tf32_matmul`` for a CUDA
    device, ``prefix_autocast_dtype`` returns bfloat16."""
    sess = make_session(tmp_path, arch="qwen", cfg=_two_phase_cfg(), model=tiny_qwen)
    seen = []
    in_training = []
    real_capture = sess.adapter.capture_x
    real_tf32 = train._tf32_matmul
    backends = precision.fp32_backend_settings()

    def capture(model, ids, autocast_dtype=None):
        seen.append(("train" if in_training else "measure", autocast_dtype,
                     train._cuda_matmul_tf32(torch.device("cuda")), backends["mkldnn.matmul"].fp32_precision))
        return real_capture(model, ids)  # plain float32 on the CPU

    @contextlib.contextmanager
    def tf32_as_on_cuda(device):
        with real_tf32(torch.device("cuda")):
            in_training.append(True)
            try:
                yield
            finally:
                in_training.clear()

    monkeypatch.setattr(sess.adapter, "capture_x", capture)
    monkeypatch.setattr(train, "_tf32_matmul", tf32_as_on_cuda)
    monkeypatch.setattr(train, "prefix_autocast_dtype", lambda tcfg, device: torch.bfloat16)
    saved = _fp32_settings()
    try:
        backends["cuda.matmul"].fp32_precision, backends["mkldnn.matmul"].fp32_precision = "tf32", "bf16"
        train.run_training(sess)
        n_run = len(seen)
        train.benchmark(sess, steps=1)
        after = _fp32_settings()
    finally:
        _restore_fp32_settings(saved)
    assert (after["cuda.matmul"], after["mkldnn.matmul"]) == ("tf32", "bf16")  # the process setting is back
    measure_ok, train_ok = ("measure", None, False, "ieee"), ("train", torch.bfloat16, True, "ieee")
    for part in (seen[:n_run], seen[n_run:]):
        assert set(part) == {measure_ok, train_ok}
    # run: calibration (8 sequences in batches of 4), budgets and two held-out passes (6 each),
    # 2 x 4 training steps; benchmark: calibration, 3 + 1 steps
    assert [s[0] for s in seen].count("train") == 8 + 4 and len(seen) == 2 + 3 * 2 + 8 + 2 + 4


def test_log_lines_encode_undefined_values_and_survive_a_torn_line(tmp_path):
    path = tmp_path / "train" / "phase1.log.jsonl"
    records = [{"step": s, "arm": "A", "loss": 0.5 * s, "q": {"n_over": float("nan"), "rate_max": float("inf")},
                "k": {"n_dead": 3, "x": [float("-inf"), 1.5]}} for s in range(4)]
    train._append_log(path, records[:2])
    train._append_log(path, records[2:])
    lines = path.read_text().splitlines()
    assert len(lines) == 4

    def bare_constant(name):
        raise AssertionError(f"bare {name} in a JSON line")

    for line in lines:  # strict JSON: non-finite numbers are strings
        json.loads(line, parse_constant=bare_constant)
    back = train.read_log(path)
    assert [(r["step"], r["arm"], r["loss"], r["k"]["n_dead"]) for r in back] == [
        (s, "A", 0.5 * s, 3) for s in range(4)]
    assert math.isnan(as_float(back[0]["q"]["n_over"])) and as_float(back[0]["q"]["rate_max"]) == math.inf
    assert as_float(back[3]["k"]["x"][0]) == -math.inf and back[3]["k"]["x"][1] == 1.5
    with open(path, "a", encoding="utf-8") as f:
        f.write('{"arm": "A", "step": 4, "lo')
    assert train.read_log(path) == back
    train._truncate_log(path, {"A": 2})
    assert train.read_log(path) == back[:2] and path.read_text().count("\n") == 2
    train._truncate_log(path, {"A": 0})
    assert not path.exists()
    train._truncate_log(path, {"A": 0})
    assert train.read_log(path) == []
    # per arm: each arm keeps the records before its own next step (an arm retried after a divergence)
    both = [{"step": s, "arm": a, "loss": 1.0} for s in range(4) for a in ("A", "B")]
    train._append_log(path, both)
    train._truncate_log(path, {"A": 4, "B": 1})
    assert train.read_log(path) == [r for r in both if r["arm"] == "A" or r["step"] < 1]


# ---------------------------------------------------------------------------- benchmark
@pytest.mark.parametrize("arch", ["neox", "qwen"])
def test_benchmark_reports_positive_timings_and_writes_only_bench_json(tmp_path, tiny_neox, tiny_qwen, arch):
    sess = make_session(tmp_path, arch=arch, cfg=tiny_cfg(), model=_model(arch, tiny_neox, tiny_qwen))
    before = _files(sess)
    out = train.benchmark(sess, steps=3)
    assert _files(sess) == sorted(before + ["bench.json"])
    stored = read_json(sess.paths.bench_json)
    assert stored["seconds_per_step_arm"] == out["seconds_per_step_arm"] and stored["config_sha256"] == sess.sha
    assert math.isnan(as_float(stored["peak_memory_bytes"])) and stored["device_type"] == "cpu"
    assert set(out["seconds_per_step_arm"]) == {"A1", "A3", "A4r2", "K2", "LIN"}
    assert out["seconds_per_step_prefix"] > 0 and all(v > 0 for v in out["seconds_per_step_arm"].values())
    assert out["seconds_per_step"] == pytest.approx(out["seconds_per_step_prefix"]
                                                    + sum(out["seconds_per_step_arm"].values()))
    assert out["tokens_per_s"] > 0 and out["hours_phase1_per_seed"] > 0 and out["hours_phase2_per_seed"] > 0
    with pytest.raises(ValueError):
        train.benchmark(sess, steps=0)


def test_benchmark_arithmetic_with_a_known_clock(tmp_path, tiny_neox, monkeypatch):
    """A clock that only advances by known amounts: 0.25 s per shared prefix, a different time
    per arm, and 1000 s for everything during the three warm-up steps (which must not count)."""
    cfg = tiny_cfg(seeds=(1, 0))
    sess = make_session(tmp_path, cfg=cfg, model=tiny_neox)
    cost = {"A1": 2.0, "A3": 3.0, "A4r2": 5.0, "K2": 7.0, "LIN": 11.0}
    clock = {"now": 0.0, "prefix_calls": 0, "steps": []}
    real_targets, real_step = train._native_targets, train._arm_step

    def warm_up():
        return clock["prefix_calls"] <= train.BENCH_WARMUP_STEPS

    def targets(adapter, x):
        clock["prefix_calls"] += 1
        clock["now"] += 1000.0 if warm_up() else 0.25
        return real_targets(adapter, x)

    def step(arm, *args):
        clock["now"] += 1000.0 if warm_up() else cost[arm.spec.name]
        clock["steps"].append(args[6])
        return real_step(arm, *args)

    monkeypatch.setattr(train, "_native_targets", targets)
    monkeypatch.setattr(train, "_arm_step", step)
    monkeypatch.setattr(train, "time", types.SimpleNamespace(perf_counter=lambda: clock["now"]))
    out = train.benchmark(sess, steps=4)
    assert clock["prefix_calls"] == 7 and out["steps_timed"] == 4 and out["steps_warmup"] == 3
    assert sorted(set(clock["steps"])) == [0, 1, 2, 3]  # never a step index beyond the schedule (4 steps)
    assert out["seed"] == 1 and out["optimizer"] == "adamw" and out["device"] == "cpu"
    assert out["seconds_per_step_prefix"] == pytest.approx(0.25)
    assert out["seconds_per_step_arm"] == pytest.approx(cost)
    assert out["seconds_per_step"] == pytest.approx(28.25)
    assert (out["tokens_per_step"], out["batch_seqs"], out["seq_len"]) == (128, 4, 32)
    assert out["tokens_per_s"] == pytest.approx(128 / 28.25)
    assert (out["steps_full"], out["n_arms_phase1"], out["n_arms_phase2"]) == (4, 5, 2)
    assert out["hours_phase1_per_seed"] == pytest.approx(4 * 28.25 / 3600)
    # phase 2: its 2 arms at the mean cost of a phase-1 arm
    assert out["hours_phase2_per_seed"] == pytest.approx(4 * (0.25 + 2 * 28.0 / 5) / 3600)
    assert out["prefix_autocast"] == "float32" and out["matmul_tf32"] is False
    assert not sess.paths.basis(1).exists() and not sess.paths.seed_dir(1).exists()


# ---------------------------------------------------------------------------- experimental optimiser
def test_normuonh_trains_resumes_and_keeps_the_spheres(tmp_path, tiny_qwen):
    def make(sub):
        cfg = tiny_cfg(arms=[a for a in tiny_arms() if a.name in ("A1", "A4r2", "A2")], seeds=(0,))
        cfg.train.optimizer, cfg.train.retract = "normuonh", False
        return make_session(tmp_path / sub, arch="qwen", cfg=cfg, model=tiny_qwen)

    ref = make("ref")
    train.run_training(ref)
    sess = make("resumed")
    with pytest.raises(train.TrainingInterrupted):
        train.run_training(sess, phases=(1,), _stop_after=3)
    train.run_training(sess)
    _assert_same_results(sess, ref)
    meta = read_json(ref.paths.arm_meta(0, "A4r2"))
    assert meta["optimizer"] == "normuonh" and meta["lr"] == {"sphere": 1e-2, "matrices": 1e-2, "vectors": 1e-2}
    assert read_json(ref.paths.arm_meta(0, "A1"))["lr"] == {"sphere": 1e-2, "vectors": 1e-2}
    # encoder and decoder of every head keep the Frobenius norm of the initialisation (the
    # trainer's own retraction is switched off here), although the weights have moved
    x_calib = train.calibration_inputs(ref, 0)
    basis = train.load_or_fit_basis(ref, 0, x_calib)
    for phase, name in ((1, "A1"), (1, "A4r2"), (2, "A2")):
        student, _ = build_student(ref.cfg.arm(name), ref.adapter, basis, x_calib, 0, ref.cfg.train.pin_momentum)
        state = torch_load(ref.paths.train_ckpt(0, phase))["arms"][name]["model"]
        for key, init in student.state_dict().items():
            if key in ("q.enc_w", "q.dec", "k.enc_w", "k.dec"):
                assert torch.allclose(state[key].flatten(1).norm(dim=1), init.flatten(1).norm(dim=1), rtol=1e-5), key
                assert float((state[key] - init).abs().max()) > 1e-3, key


# ---------------------------------------------------------------------------- statistics, cadence
def test_rate_statistics_by_hand():
    cap = ArmSpec(name="c", rate_cap=0.25)
    budget = ArmSpec(name="b", rate_cap=None, budget_from="c")
    linear = ArmSpec(name="l", activation="identity", init="random", rate_cap=None)
    # batch rates of 2 heads x 4 neurons (all exactly representable)
    rates = torch.tensor([[0.0, 0.25, 0.5, 0.75], [0.0, 0.0, 0.25, 0.125]])
    got = train._batch_rate_stats(cap, rates, None, 0.25)
    assert math.isnan(got.pop("budget_gap_min"))  # no budget
    assert got == {"rate_mean": 0.234375, "rate_max": 0.75, "n_over": 2, "n_dead": 3, "n_dense": 4}  # > cap, == 0, >=
    # head means 0.375 and 0.09375 against budgets 0.25 and 0.125: gaps +0.125 and -0.03125
    assert train._batch_rate_stats(budget, rates, torch.tensor([0.25, 0.125]), 0.5) == {
        "rate_mean": 0.234375, "rate_max": 0.75, "n_over": 0.125, "budget_gap_min": -0.03125, "n_dead": 3,
        "n_dense": 2}
    # against budgets 0.5 and 0.125: gaps -0.125 and -0.03125, both heads under their budget
    got = train._batch_rate_stats(budget, rates, torch.tensor([0.5, 0.125]), 0.5)
    assert (got["n_over"], got["budget_gap_min"]) == (-0.03125, -0.125)
    got = train._batch_rate_stats(linear, rates, None, 0.25)
    assert set(got) == {"rate_mean", "rate_max", "n_over", "budget_gap_min", "n_dead", "n_dense"}
    assert all(math.isnan(v) for v in got.values())
    # held-out rates, cap 0.2: above 1.15 x 0.2 = 0.23 are 0.24, 0.9, 0.5; at least 0.2 are six
    held = torch.tensor([[0.0, 0.22, 0.24, 0.9], [0.1, 0.2, 0.225, 0.5]], dtype=torch.float64)
    got = train._heldout_side(ArmSpec(name="c", rate_cap=0.2), held, 2, 4, 0.2)
    assert got == {"rate_mean": pytest.approx(0.298125), "rate_max": 0.9, "frac_over_cap": 0.375, "n_dense": 6,
                   "n_neurons": 8, "rate_head": pytest.approx([0.34, 0.25625])}
    assert math.isnan(train._heldout_side(budget, held, 2, 4, 0.2)["frac_over_cap"])
    none = train._heldout_side(linear, None, 2, 4, 0.2)
    assert none["n_neurons"] == 8 and len(none["rate_head"]) == 2
    assert all(math.isnan(v) for v in [none["rate_mean"], none["rate_max"], none["frac_over_cap"], none["n_dense"],
                                       *none["rate_head"]])
    with pytest.raises(RuntimeError):
        train._heldout_side(cap, held, 4, 2, 0.2)


def test_log_cadence_seeding_and_wall_clock(tmp_path, tiny_neox, monkeypatch):
    """``log_every = 3`` over 5 steps: records at steps 0, 3 and at the last step.  With a
    clock that advances 2 s per step, the throughput of a record is (tokens since the previous
    record) / (seconds since then) = 64 tokens/s throughout, a phase takes 10 s, and the time
    of an interrupted phase adds up over the restart (the repeated step counts once)."""
    cfg = tiny_cfg(arms=[a for a in tiny_arms() if a.name in ("A1", "LIN")], seeds=(0, 1))
    cfg.train.max_steps, cfg.train.log_every = 5, 3
    sess = make_session(tmp_path, cfg=cfg, model=tiny_neox)
    clock, seeded = {"now": 100.0}, []
    real_targets, real_seed = train._native_targets, train.seed_everything

    def targets(adapter, x):
        clock["now"] += 2.0
        return real_targets(adapter, x)

    monkeypatch.setattr(train, "_native_targets", targets)
    monkeypatch.setattr(train, "time", types.SimpleNamespace(perf_counter=lambda: clock["now"]))
    monkeypatch.setattr(train, "seed_everything", lambda seed: (seeded.append(seed), real_seed(seed))[1])
    train.run_training(sess, seeds=[0])
    with pytest.raises(train.TrainingInterrupted):
        train.run_training(sess, seeds=[1], _stop_after=3)  # checkpoint after step 2 (4 s), step 3 is lost
    assert torch_load(sess.paths.train_ckpt(1, 1))["wall_seconds"] == 4.0
    train.run_training(sess, seeds=[1])
    assert seeded == [0, 1, 1]
    for seed in (0, 1):
        records = train.read_log(sess.paths.train_log(seed, 1))
        assert [(r["step"], r["arm"]) for r in records] == [(s, n) for s in (0, 3, 4) for n in ("A1", "LIN")]
        assert all(r["tokens_per_s"] == 64.0 for r in records)
        assert read_json(sess.paths.train_done(seed, 1))["wall_seconds"] == 10.0
        for name in ("A1", "LIN"):
            meta = read_json(sess.paths.arm_meta(seed, name))
            assert meta["wall_seconds"] == 10.0 and meta["last_log"]["step"] == 4


# ---------------------------------------------------------------------------- settings from the pilot (wave 3b)
NO_CAP = "Bei keiner Einstellung hält der Deckel."
NO_BUDGET = "Bei keiner Einstellung hält das Budget."
NO_ALT_BUDGET = "Bei keiner Einstellung hält das Budget 5 %."
BASIS = "Die Runden des Piloten haben nicht dieselbe ICA-Basis (Seed 100)."
PAIR_DESIGN = DesignCfg(cap="A1", budget="A2", budget_dense_start="A2dense", bias="A3", path={2: "A4r2"},
                        capacity={2: "K2"}, linear="LIN", alt_cap="A1c5", alt_budget="A2c5")
PAIR_ARMS = [*tiny_arms(), ArmSpec(name="A1c5", rate_cap=0.1),
             ArmSpec(name="A2c5", rate_cap=None, budget_from="A1c5", init_rate=0.1)]
ROLES = {"cap": "A1", "budget": "A2", "linear": "LIN", "path": "A4r2", "capacity": "K2", "path_rank": 2,
         "alt_cap": "A1c5", "alt_budget": "A2c5", "rule6": True}
# the setting of every entry of a pilot choice (factor, coefficient), none equal to the config's base values
# (factor 1, train.cap_coef 10) or to one another
ENTRY = {"cap": (0.3, 1.0), "cap_nearest": (0.1, 1000.0), "budget": (3.0, 100.0), "linear": (3.0, None),
         "alt_cap": (1.0, 100.0), "alt_cap_nearest": (10.0, 0.1), "alt_budget": (0.3, 100.0)}
CONFIG = (1.0, 10.0)


def _pilot_session(tmp_path, design=PAIR_DESIGN, arms=None) -> Session:
    """A session of a config with a pilot of its own (no model and token pool: resolving the
    settings reads files only)."""
    cfg = tiny_cfg(name="exp", arms=PAIR_ARMS if arms is None else arms, seeds=(0,))
    cfg.design = design
    cfg.pilot = PilotCfg(seed=100, steps=3)
    cfg.validate()
    paths = RunPaths.make(tmp_path, cfg.name)
    record_config(cfg, paths)
    return Session(cfg=cfg, paths=paths, device=torch.device("cpu"), model=None, tokenizer=None, adapter=None,
                   pool=None)


def _write_choice(sess, entries: dict, blockers=(), roles=None) -> None:
    """A complete pilot choice for ``sess`` holding exactly ``entries`` (entry -> key of ``ENTRY``
    or None; an entry not given is not in the file), the gate's ``blockers`` and, if given,
    ``roles``."""
    doc = {**sess.stamp(), "pilot_inputs_sha256": pilot.pilot_inputs_sha256(sess.cfg), "seed": 100, "steps": 3,
           "complete": True, "gate": {"blockers": list(blockers), "pending": [], "needs_full_lin": False,
                                      "clear": not blockers}}
    for key, value in entries.items():
        lr, coef = ENTRY[key] if value is not None else (None, None)
        doc[key] = None if value is None else {"lr_factor": lr, **({} if coef is None else {"coef": coef})}
    if roles is not None:
        doc["roles"] = roles
    write_json(sess.paths.pilot_choice_json, doc)


def _line(kind: str, arms: list[str], role: str | None = None) -> str:
    """The line ``train._accepted_blockers`` writes for arms on an entry other than their own."""
    return {
        "config": f"no setting chosen by the pilot for the arms {arms}: they train with the config's base values",
        "cap_fallback": f"no budget setting chosen by the pilot (its budget arm {role} held at no setting): the budget "
                        f"arms {arms} train with the cap arm's setting, which the pilot did not try on a budget arm",
        "alt_cap_fallback": f"no budget setting of the alternative cap chosen by the pilot (its budget arm {role} held "
                            f"at no setting): the arms {arms} train with the setting of the alternative cap arm, which "
                            "the pilot did not try on a budget arm",
        "cap_nearest": f"no cap setting held in the pilot: the arms {arms} train with the nearest setting "
                       "(cap_nearest, docs/praeregistrierung.md, section 10, rule 4), at which the cap did not hold",
        "alt_cap_nearest": f"no setting of the alternative cap held in the pilot: the arms {arms} train with its "
                           "nearest setting (alt_cap_nearest), at which that cap did not hold",
    }[kind]


CAPS, BUDGETS = ["A1", "A3", "A4r2", "K2"], ["A2", "A2dense"]
PAIR_NAMES = [a.name for a in PAIR_ARMS]
ALL = {"cap": "cap", "budget": "budget", "linear": "linear", "alt_cap": "alt_cap", "alt_budget": "alt_budget",
       "cap_nearest": None, "alt_cap_nearest": None}
# name -> (entries of the choice, roles, gate blockers, {arm: entry} for the arms not on their own family's
# entry, the lines of the accepted blockers)
SETTINGS_CASES = {
    "every family chosen": (ALL, ROLES, [], {}, []),
    "no cap setting held: the nearest one, also for the budget arms": (
        {**ALL, "cap": None, "budget": None, "cap_nearest": "cap_nearest"}, ROLES, [NO_CAP, NO_BUDGET],
        {**dict.fromkeys(CAPS + BUDGETS, "cap_nearest")},
        [NO_CAP, NO_BUDGET, _line("cap_nearest", CAPS + BUDGETS)]),
    "no budget setting held: the cap arm's setting": (
        {**ALL, "budget": None}, ROLES, [NO_BUDGET], dict.fromkeys(BUDGETS, "cap_fallback"),
        [NO_BUDGET, _line("cap_fallback", BUDGETS, "A2")]),
    "a pilot without a budget arm: the cap setting by design": (
        {**ALL, "budget": None}, {**ROLES, "budget": None}, [], dict.fromkeys(BUDGETS, "cap"), []),
    "no budget of the 5 % cap held: the 5 % cap arm's setting": (
        {**ALL, "alt_budget": None}, ROLES, [NO_ALT_BUDGET], {"A2c5": "alt_cap_fallback"},
        [NO_ALT_BUDGET, _line("alt_cap_fallback", ["A2c5"], "A2c5")]),
    "the 5 % cap held at no setting: its nearest one": (
        {**ALL, "alt_cap": None, "alt_budget": None, "alt_cap_nearest": "alt_cap_nearest"}, ROLES,
        ["Bei keiner Einstellung hält der Deckel 5 %."], {"A1c5": "alt_cap_nearest", "A2c5": "alt_cap_nearest"},
        ["Bei keiner Einstellung hält der Deckel 5 %.", _line("alt_cap_nearest", ["A1c5", "A2c5"])]),
    "nothing delivered: the config's base values": (
        dict.fromkeys(ALL), ROLES, [NO_CAP], dict.fromkeys(PAIR_NAMES, "config"),
        [NO_CAP, _line("config", PAIR_NAMES)]),
    "no linear setting: the cap's factor": (
        {**ALL, "linear": None}, ROLES, [], {"LIN": "cap"}, []),
    "no linear and no cap setting: the nearest one's factor": (
        {**ALL, "linear": None, "cap": None, "cap_nearest": "cap_nearest"}, ROLES, [NO_CAP],
        dict.fromkeys(CAPS + ["LIN"], "cap_nearest"), [NO_CAP, _line("cap_nearest", CAPS + ["LIN"])]),
    "no budget setting, a cap and a nearest one: the cap arm's setting comes first": (
        {**ALL, "budget": None, "alt_budget": None, "cap_nearest": "cap_nearest", "alt_cap_nearest": "alt_cap_nearest"},
        ROLES, [NO_BUDGET, NO_ALT_BUDGET], {**dict.fromkeys(BUDGETS, "cap_fallback"), "A2c5": "alt_cap_fallback"},
        [NO_BUDGET, NO_ALT_BUDGET, _line("cap_fallback", BUDGETS, "A2"), _line("alt_cap_fallback", ["A2c5"], "A2c5")]),
    # W3c L.3: a key the file does not have counts as null -- a file written before the pilot trained the 5 % pair
    # delivered no setting of the 5 % families, so their arms train with the config's base values after a decision
    # (rule 5), never with a setting of the 7 % families (W3b: the cap and the budget order, without a decision)
    "a pilot without the 5 % pair (an older file without its keys): the config's base values": (
        {k: v for k, v in ALL.items() if not k.startswith("alt_") and k != "cap_nearest"},
        {k: v for k, v in ROLES.items() if not k.startswith("alt_")}, [], {"A1c5": "config", "A2c5": "config"},
        [_line("config", ["A1c5", "A2c5"])]),
    "a file without the key alt_budget: the 5 % cap arm's setting": (
        {k: v for k, v in ALL.items() if k != "alt_budget"}, ROLES, [], {"A2c5": "alt_cap_fallback"},
        [_line("alt_cap_fallback", ["A2c5"], "A2c5")]),
    "a file without the keys alt_cap and alt_cap_nearest: the 5 % cap arm on the config's base values": (
        {k: v for k, v in ALL.items() if k not in ("alt_cap", "alt_cap_nearest")}, ROLES, [], {"A1c5": "config"},
        [_line("config", ["A1c5"])]),
    # W3b P2.1: the key decides, not the roles -- the pilot writes alt_cap and alt_budget, null without the pair,
    # so no setting of the 5 % families was delivered: the config's base values, a decision (rule 5)
    "a pilot without the 5 % pair (its keys and roles null): the config's base values": (
        {**ALL, "alt_cap": None, "alt_budget": None}, {**ROLES, "alt_cap": None, "alt_budget": None}, [],
        {"A1c5": "config", "A2c5": "config"}, [_line("config", ["A1c5", "A2c5"])]),
    # review of W3c, L-F3: with cap_nearest set, a setting of the 7 % cap family is there to be taken -- the arms of
    # the 5 % pair still never take it (their orders end at alt_cap_nearest), whether their keys are missing, null,
    # or alt_budget alone is missing; before these cases an order that went on to cap_nearest passed every case
    "an older file without the 5 % keys, the cap held at no setting: the 5 % pair not on cap_nearest": (
        {"cap": None, "budget": None, "linear": "linear", "cap_nearest": "cap_nearest"},
        {k: v for k, v in ROLES.items() if not k.startswith("alt_")}, [NO_CAP, NO_BUDGET],
        {**dict.fromkeys(CAPS + BUDGETS, "cap_nearest"), "A1c5": "config", "A2c5": "config"},
        [NO_CAP, NO_BUDGET, _line("config", ["A1c5", "A2c5"]), _line("cap_nearest", CAPS + BUDGETS)]),
    "the 5 % keys null, the cap held at no setting: the 5 % pair not on cap_nearest": (
        {**ALL, "cap": None, "budget": None, "cap_nearest": "cap_nearest", "alt_cap": None, "alt_budget": None},
        {**ROLES, "alt_cap": None, "alt_budget": None}, [NO_CAP, NO_BUDGET],
        {**dict.fromkeys(CAPS + BUDGETS, "cap_nearest"), "A1c5": "config", "A2c5": "config"},
        [NO_CAP, NO_BUDGET, _line("config", ["A1c5", "A2c5"]), _line("cap_nearest", CAPS + BUDGETS)]),
    "no key alt_budget, the other 5 % keys null, the cap on cap_nearest: the 5 % pair not on cap_nearest": (
        {k: v for k, v in {**ALL, "cap": None, "budget": None, "cap_nearest": "cap_nearest", "alt_cap": None}.items()
         if k != "alt_budget"},
        {**ROLES, "alt_cap": None, "alt_budget": None}, [NO_CAP, NO_BUDGET],
        {**dict.fromkeys(CAPS + BUDGETS, "cap_nearest"), "A1c5": "config", "A2c5": "config"},
        [NO_CAP, NO_BUDGET, _line("config", ["A1c5", "A2c5"]), _line("cap_nearest", CAPS + BUDGETS)]),
}


@pytest.mark.parametrize("case", list(SETTINGS_CASES))
def test_every_arm_takes_the_first_entry_of_its_family_that_the_choice_holds(tmp_path, case):
    """docs/praeregistrierung.md, section 10, rules 4 and 5, with the order of W3b P2.1 (known
    answers: every entry of the choice has a setting of its own).  Family of an arm: the
    design's ``alt_cap`` / ``alt_budget`` arm, else linear, cap or budget.  cap: cap,
    cap_nearest; budget: budget, cap ("cap_fallback" when the pilot had a budget arm),
    cap_nearest; linear: linear, the factor of cap, of cap_nearest; alt_cap: alt_cap,
    alt_cap_nearest; alt_budget: alt_budget, alt_cap ("alt_cap_fallback"), alt_cap_nearest; a
    key the choice does not have counts as null (W3c L.3: an older file without ``alt_cap`` /
    ``alt_budget`` delivered no setting of that family, as a key that is there and null);
    config's base values last.  Every arm off its own family's chosen setting needs the blockers
    accepted, one line per kind naming the arms, after the gate's blockers."""
    entries, roles, blockers, off, lines = SETTINGS_CASES[case]
    sess = _pilot_session(tmp_path)
    _write_choice(sess, entries, blockers, roles)
    specs, settings = train.resolve_settings(sess, sess.cfg.arms)
    own = {"A1": "cap", "A3": "cap", "A4r2": "cap", "K2": "cap", "LIN": "linear", "A2": "budget",
           "A2dense": "budget", "A1c5": "alt_cap", "A2c5": "alt_budget"}
    want_entry = {**own, **off}
    assert {name: a["entry"] for name, a in settings["arms"].items()} == want_entry
    for spec in specs:
        entry = want_entry[spec.name]
        lr, coef = CONFIG if entry == "config" else ENTRY[{"cap_fallback": "cap", "alt_cap_fallback": "alt_cap"}.get(
            entry, entry)]
        if spec.name == "LIN":  # the factor only: no hinge
            assert (spec.lr_scale, settings["arms"]["LIN"]["coef"]) == (lr, None), entry
        else:
            assert (spec.lr_scale, spec.cap_coef) == (lr, coef), (spec.name, entry)
            assert (settings["arms"][spec.name]["lr_factor"], settings["arms"][spec.name]["coef"]) == (lr, coef)
    for kind in ("unchosen", "cap_fallback", "alt_cap_fallback", "cap_nearest", "alt_cap_nearest"):
        listed = [name for name, entry in want_entry.items() if entry == ("config" if kind == "unchosen" else kind)]
        assert settings[kind] == listed, kind
    assert settings["calibration_run"] is False
    if lines:
        with pytest.raises(RuntimeError, match=r"the pilot's gate is not clear .*--accept-pilot-blockers"):
            train._accepted_blockers(settings, False)
    assert train._accepted_blockers(settings, True) == lines


def test_the_gate_names_the_blocker_a_calibration_run_trains_through():
    """``train.NO_CAP_BLOCKER`` is the very line ``gates.pilot_gate`` writes when the cap holds at
    no setting (rule 5): the calibration run lets that line, and only that one, pass."""
    final_none = {"final": True, "chosen": None, "missing": []}
    gate = gates.pilot_gate(final_none, final_none, None, None, None, None)
    assert gate["blockers"][0] == train.NO_CAP_BLOCKER == NO_CAP


def _calibration_session(tmp_path, model=None):
    cfg = tiny_cfg(name="cal", arms=[ArmSpec(name="A1", rate_cap=0.2)], seeds=(0,))
    cfg.design = DesignCfg(kind="calibration", cap="A1", reference=dict(gates.TABLE7))
    cfg.pilot = PilotCfg(seed=100, steps=3)
    cfg.validate()
    if model is not None:
        return make_session(tmp_path, cfg=cfg, model=model)
    paths = RunPaths.make(tmp_path, cfg.name)
    record_config(cfg, paths)
    return Session(cfg=cfg, paths=paths, device=torch.device("cpu"), model=None, tokenizer=None, adapter=None,
                   pool=None)


def test_a_calibration_run_trains_arm_1_with_the_nearest_setting(tmp_path, tiny_neox):
    """docs/praeregistrierung.md, section 10, "Kalibrierung": "Hält der Deckel im Pilot der
    Kalibrierung bei keiner Einstellung (nach der Erweiterung), läuft Arm 1 trotzdem, mit der
    nächstbesten Einstellung (Regel 4)".  The calibration's A1 takes ``cap_nearest`` with no
    decision: it is listed nowhere, and the gate's blocker "Bei keiner Einstellung hält der
    Deckel." does not stop it -- neither in training nor in the CLI's check; any other blocker
    of the gate still does.  The arm trains (known answer: its meta.json records the nearest
    setting, entry "cap_nearest", nothing accepted)."""
    from dauerfeuer import cli

    sess = _calibration_session(tmp_path, tiny_neox)
    _write_choice(sess, {"cap": None, "cap_nearest": "cap_nearest"}, [NO_CAP], {"cap": "A1", "budget": None})
    specs, settings = train.resolve_settings(sess, sess.cfg.arms)
    assert settings["arms"]["A1"] == {"lr_factor": 0.1, "coef": 1000.0, "entry": "cap_nearest"}
    assert (specs[0].lr_scale, specs[0].cap_coef) == (0.1, 1000.0)
    assert settings["calibration_run"] is True and settings["cap_nearest"] == [] and settings["unchosen"] == []
    assert train._accepted_blockers(settings, False) == []
    args = cli.build_parser().parse_args(["train", "--config", "c.yaml", "--out", str(tmp_path)])
    cli.check_pilot_choice(sess.cfg, args)  # no SystemExit: nothing to decide
    assert train.run_training(sess)["trained"] == ["seed0/phase1"]
    meta = read_json(sess.paths.arm_meta(0, "A1"))
    assert meta["settings"] == {"lr_factor": 0.1, "coef": 1000.0, "source": "pilot_choice", "entry": "cap_nearest",
                                "file": str(sess.paths.pilot_choice_json), "blockers_accepted": []}
    assert meta["cap_coef"] == 1000.0 and meta["arm_spec"]["lr_scale"] == 0.1
    # another blocker of the calibration's gate still needs the decision
    _write_choice(sess, {"cap": None, "cap_nearest": "cap_nearest"}, [NO_CAP, BASIS], {"cap": "A1", "budget": None})
    _, settings = train.resolve_settings(sess, sess.cfg.arms)
    with pytest.raises(RuntimeError, match=r"blockers \['Die Runden des Piloten haben nicht dieselbe ICA-Basis"):
        train._accepted_blockers(settings, False)
    assert train._accepted_blockers(settings, True) == [BASIS]
    with pytest.raises(SystemExit, match=r"has blockers \['Die Runden des Piloten haben nicht dieselbe ICA-Basis "
                                         r"\(Seed 100\)\.'\]"):
        cli.check_pilot_choice(sess.cfg, args)
    cli.check_pilot_choice(sess.cfg, cli.build_parser().parse_args(
        ["train", "--config", "c.yaml", "--out", str(tmp_path), "--accept-pilot-blockers"]))


def test_in_a_calibration_run_only_the_cap_family_takes_the_nearest_setting_without_a_decision(tmp_path):
    """W3b P2.1: the exception of the calibration run covers the cap family on ``cap_nearest``
    only.  A calibration config with a linear control and a budget arm whose pilot delivered no
    cap, budget or linear setting but a nearest one (known answer: factor 0.1, coefficient 1000):
    every arm trains on it, A1 listed nowhere, LIN (the factor only) and A2 listed under
    ``cap_nearest``, which needs the decision; of the gate's blockers only "Bei keiner Einstellung
    hält der Deckel." passes."""
    arms = [ArmSpec(name="A1", rate_cap=0.2), ArmSpec(name="LIN", activation="identity", init="random", rate_cap=None),
            ArmSpec(name="A2", rate_cap=None, budget_from="A1", init_rate=0.5)]
    cfg = tiny_cfg(name="cal", arms=arms, seeds=(0,))
    cfg.design = DesignCfg(kind="calibration", cap="A1", reference=dict(gates.TABLE7))
    cfg.pilot = PilotCfg(seed=100, steps=3)
    cfg.validate()
    paths = RunPaths.make(tmp_path, cfg.name)
    record_config(cfg, paths)
    sess = Session(cfg=cfg, paths=paths, device=torch.device("cpu"), model=None, tokenizer=None, adapter=None,
                   pool=None)
    _write_choice(sess, {"cap": None, "budget": None, "linear": None, "cap_nearest": "cap_nearest"},
                  [NO_CAP, NO_BUDGET], {"cap": "A1", "budget": "A2", "linear": "LIN"})
    specs, settings = train.resolve_settings(sess, cfg.arms)
    assert settings["arms"] == {"A1": {"lr_factor": 0.1, "coef": 1000.0, "entry": "cap_nearest"},
                                "LIN": {"lr_factor": 0.1, "coef": None, "entry": "cap_nearest"},
                                "A2": {"lr_factor": 0.1, "coef": 1000.0, "entry": "cap_nearest"}}
    assert {s.name: (s.lr_scale, s.cap_coef) for s in specs} == {"A1": (0.1, 1000.0), "LIN": (0.1, None),
                                                                 "A2": (0.1, 1000.0)}
    assert settings["calibration_run"] is True and settings["unchosen"] == []
    assert settings["cap_nearest"] == ["LIN", "A2"]
    with pytest.raises(RuntimeError, match=r"blockers \['Bei keiner Einstellung hält das Budget\.', \"no cap setting "
                                           r"held in the pilot: the arms \['LIN', 'A2'\].*--accept-pilot-blockers"):
        train._accepted_blockers(settings, False)
    assert train._accepted_blockers(settings, True) == [NO_BUDGET, _line("cap_nearest", ["LIN", "A2"])]


def test_a_calibration_whose_pilot_delivered_no_cap_setting_has_failed(tmp_path, tiny_neox):
    """No cap setting at all -- neither a chosen nor a nearest one (no setting of the grid with a
    known nearness, e.g. every one diverged): Arm 1 has no setting to run with, so the
    calibration has failed ("Gibt es nach Regel 4 weder eine gewählte noch eine nächstbeste
    Einstellung ..., kann Arm 1 nicht laufen, und die Kalibrierung ist verfehlt"; W3e B.4, it
    used to say that it stays pending): training and the CLI refuse, also with the blockers
    accepted, say that it has failed, and nothing is written.  The same choice in a config that
    is not a calibration run trains on the config's base values once the blockers are accepted
    (``unchosen``)."""
    from dauerfeuer import cli

    sess = _calibration_session(tmp_path, tiny_neox)
    _write_choice(sess, {"cap": None, "cap_nearest": None}, [NO_CAP], {"cap": "A1", "budget": None})
    _, settings = train.resolve_settings(sess, sess.cfg.arms)
    assert settings["unchosen"] == ["A1"]
    for accept in (False, True):
        with pytest.raises(RuntimeError, match=r"cal is a calibration run \(design.reference\), and its pilot .* chose "
                                               r"no setting for the arms \['A1'\] and has no nearest setting for them "
                                               r"either .*the calibration has failed \(section 10, \"Kalibrierung\"\); "
                                               r"its report \(dauerfeuer report\) records it as failed, with the "
                                               r"reason$"):
            train.run_training(sess, accept_blockers=accept)
    assert not any(sess.paths.root.glob("seed*"))
    for accept in ([], ["--accept-pilot-blockers"]):
        args = cli.build_parser().parse_args(["run-all", "--config", "c.yaml", "--out", str(tmp_path), *accept])
        with pytest.raises(SystemExit, match=r"has no cap setting, neither a chosen nor a nearest one .*the "
                                             r"calibration has failed.*also not with --accept-pilot-blockers; "
                                             r"`dauerfeuer report --config c.yaml .*` records the failed "
                                             r"calibration$"):
            cli.check_pilot_choice(sess.cfg, args)
    other = _pilot_session(tmp_path / "other", design=DesignCfg(cap="A1"), arms=[ArmSpec(name="A1", rate_cap=0.2)])
    _write_choice(other, {"cap": None, "cap_nearest": None}, [NO_CAP], {"cap": "A1", "budget": None})
    _, settings = train.resolve_settings(other, other.cfg.arms)
    train._refuse_failed_calibration(other, settings)  # not a calibration run: nothing refused here
    assert train._accepted_blockers(settings, True) == [NO_CAP, _line("config", ["A1"])]


# ---------------------------------------------------------------------------- the calibration that counts (wave 3b)
def _main_grid_cfg():
    arms = [ArmSpec(name="A1", rate_cap=0.2), ArmSpec(name="A2", rate_cap=None, budget_from="A1", init_rate=0.5)]
    cfg = tiny_cfg(name="grid", arms=arms, seeds=(0,))
    cfg.design = DesignCfg(kind="main_grid", cap="A1", budget="A2", calibration="cal")
    cfg.validate()
    return cfg


def test_every_meta_of_the_main_grid_records_the_calibration_pinned_at_its_first_step(tmp_path, tiny_neox,
                                                                                      monkeypatch):
    """docs/praeregistrierung.md, section 10: for the measuring chain counts the calibration whose
    report exists before the first training step of the main grid; training writes its
    fingerprint (``pins``) into the meta.json of every arm of the main grid.  The first call of
    ``run_training`` that trains records it in ``calibration_pin.json`` before that step (a
    refused call records nothing): here the fingerprint of a failed calibration, accepted.  Every
    arm finalised later records the pinned fingerprint, whatever the report says by then -- the
    later phase, a phase retrained with force, the arms that did not run -- and the pin is never
    rewritten.  Without a report before the first step the pin is null (the calibration accepted
    as missing) and stays null when a report appears.  A config that is not the main grid gets
    neither the key nor a pin."""
    out = tmp_path / "grid"
    sess = make_session(out, cfg=_main_grid_cfg(), model=tiny_neox)
    paths = sess.paths
    pin = train.calibration_pin_path(paths)
    assert pin == paths.root / "calibration_pin.json"
    with pytest.raises(RuntimeError, match=r"calibration has not passed.*--accept-calibration"):
        train.run_training(sess)
    assert not pin.exists() and not paths.seed_dir(0).exists()
    report = pins.calibration_report_path(out, "cal")
    failed = {"experiment": "cal", "passed": False, "outside_factor3": ["n80"], "checks": {"KN": True, "n80": False},
              "values": {"KN": 0.01, "n80": 4000}, "pending": []}
    write_json(report, failed)
    first = pins.calibration_fingerprint(failed)
    assert pins.read_calibration_fingerprint(out, "cal") == first and len(first) == 64
    train.run_training(sess, phases=(1,), accept_calibration=True)
    doc = read_json(pin)
    assert (doc["experiment"], doc["config_sha256"], doc["calibration"], doc["report"], doc["calibration_sha256"]) == (
        "grid", sess.sha, "cal", str(report), first)
    meta = read_json(paths.arm_meta(0, "A1"))
    assert meta["calibration_sha256"] == first
    assert meta["settings"]["blockers_accepted"] == ["Die Kalibrierung (cal) ist verfehlt (nicht erfüllt: n80)."]
    # the calibration passes later: the later phase, phase 1 retrained with force and the arms that did not
    # run record the pinned fingerprint
    write_json(report, {**failed, "passed": True, "outside_factor3": [], "checks": {"KN": True, "n80": True}})
    assert pins.read_calibration_fingerprint(out, "cal") not in (first, None)
    assert train.run_training(sess, phases=(2,))["trained"] == ["seed0/phase2"]  # passed: no decision needed
    assert train.run_training(sess, phases=(1,), force=True)["trained"] == ["seed0/phase1"]
    assert [read_json(paths.arm_meta(0, name))["calibration_sha256"] for name in ("A1", "A2")] == [first, first]
    state = {"on": True}
    _poison(monkeypatch, "A1", 1, "loss", state)
    result = train.run_training(sess, force=True)
    assert list(result["diverged"]) == ["0/A1"] and list(result["not_trained"]) == ["0/A2"]
    assert [read_json(paths.arm_meta(0, name))["calibration_sha256"] for name in ("A1", "A2")] == [first, first]
    assert read_json(pin) == doc  # never rewritten
    state["on"] = False
    # no report before the first step: null, also once a report exists
    late = make_session(tmp_path / "late", cfg=_main_grid_cfg(), model=tiny_neox)
    train.run_training(late, phases=(1,), accept_calibration=True)
    assert read_json(train.calibration_pin_path(late.paths))["calibration_sha256"] is None
    assert read_json(late.paths.arm_meta(0, "A1"))["settings"]["blockers_accepted"][0].startswith(
        "Die Kalibrierung (cal) fehlt")
    write_json(pins.calibration_report_path(tmp_path / "late", "cal"), failed)
    train.run_training(late, accept_calibration=True)
    assert [read_json(late.paths.arm_meta(0, name))["calibration_sha256"] for name in ("A1", "A2")] == [None, None]
    assert read_json(train.calibration_pin_path(late.paths))["calibration_sha256"] is None
    # not the main grid: no key, no pin
    other = make_session(tmp_path / "other", cfg=_one_arm_cfg(), model=tiny_neox)
    train.run_training(other)
    assert "calibration_sha256" not in read_json(other.paths.arm_meta(0, "A1"))
    assert not train.calibration_pin_path(other.paths).exists()


def test_a_calibration_report_overwritten_after_the_first_step_is_missing_from_the_chain(tmp_path, tiny_neox,
                                                                                        monkeypatch):
    """W3b P2-F1 (section 10: "überschreibt er den Bericht, fehlt die Kalibrierung in der
    Messkette").  The main grid takes its first steps with the calibration report R1 and is
    interrupted; a later calibration run under the same name overwrites the report (R2).  The
    resumed training, the phases finalised again from their final checkpoints (meta files lost)
    and a forced retraining in which A1 diverges (A2 then not trained) all record R1, the
    fingerprint pinned before the first step, never R2; and the collector, reading R2, finds the
    calibration missing from the measuring chain.  A pin that is missing while training products
    exist, unreadable, or of another experiment, calibration or form stops the training before
    any step."""
    from dauerfeuer import collect

    report = pins.calibration_report_path(tmp_path, "cal")
    r1_doc = {"experiment": "cal", "passed": True, "outside_factor3": False, "checks": {"KN": True},
              "values": {"KN": 0.0063}}
    write_json(report, r1_doc)
    r1 = pins.calibration_fingerprint(r1_doc)
    sess = make_session(tmp_path, cfg=_main_grid_cfg(), model=tiny_neox)
    paths, pin = sess.paths, train.calibration_pin_path(sess.paths)
    with pytest.raises(train.TrainingInterrupted):
        train.run_training(sess, _stop_after=2)
    assert read_json(pin)["calibration_sha256"] == r1 and not paths.arm_meta(0, "A1").exists()
    r2_doc = {**r1_doc, "values": {"KN": 0.01}}
    write_json(report, r2_doc)
    r2 = pins.calibration_fingerprint(r2_doc)
    assert pins.read_calibration_fingerprint(tmp_path, "cal") == r2 != r1

    def recorded():
        return [read_json(paths.arm_meta(0, name))["calibration_sha256"] for name in ("A1", "A2")]

    assert train.run_training(sess)["trained"] == ["seed0/phase1", "seed0/phase2"]  # resumed
    assert recorded() == [r1, r1]
    for name in ("A1", "A2"):
        paths.arm_meta(0, name).unlink()
    assert train.run_training(sess)["trained"] == ["seed0/phase1", "seed0/phase2"]  # finalised again
    assert recorded() == [r1, r1]
    _poison(monkeypatch, "A1", 1, "gradient", {"on": True})
    result = train.run_training(sess, force=True)
    assert list(result["diverged"]) == ["0/A1"] and list(result["not_trained"]) == ["0/A2"]
    assert recorded() == [r1, r1]
    doc = read_json(pin)
    assert doc["calibration_sha256"] == r1
    # the collector reads R2 and compares it with what every meta.json records
    problems = [p for p in collect.collect(sess.cfg, tmp_path)["problems"] if "Kalibrierung" in p]
    assert problems == ["Die Kalibrierung, mit der das Hauptraster gestartet ist, ist nicht die, die jetzt vorliegt "
                        f"(Fingerabdruck jetzt {r2[:12]}; 0 von 2 Läufen halten ihn fest, die übrigen halten "
                        f"{r1[:12]}: A1 (Seed 0), A2 (Seed 0)): die Kalibrierung fehlt in der Messkette."]
    # a pin that cannot be trusted stops the training before any step
    files = {p: p.read_bytes() for p in paths.seed_dir(0).rglob("*") if p.is_file()}
    pin.unlink()
    with pytest.raises(RuntimeError, match=r"calibration_pin.json is missing, but the main grid grid has trained "
                                           r"already \(seed0/train/phase1.ckpt.pt, .*Restore the file"):
        train.run_training(sess, force=True)
    for bad in ({**doc, "experiment": "other"}, {**doc, "calibration": "other"}, {**doc, "calibration_sha256": "x"},
                {k: v for k, v in doc.items() if k != "calibration_sha256"}, [doc]):
        write_json(pin, bad)
        with pytest.raises(RuntimeError, match="is not the calibration pin of the main grid grid"):
            train.run_training(sess, force=True)
    pin.write_text("{", encoding="utf-8")
    with pytest.raises(RuntimeError, match="cannot read the calibration pin"):
        train.run_training(sess, force=True)
    assert {p: p.read_bytes() for p in paths.seed_dir(0).rglob("*") if p.is_file()} == files


# ---------------------------------------------------------------------------- changes before the main grid (wave 3b)
def test_switches_of_the_decision_rule_are_edits_before_the_first_step(tmp_path):
    """docs/praeregistrierung.md, sections 12 and 13 (W3b P2.4): between the pilot and the first
    step of the main grid the switches of the decision rule (the ``rule`` section) may change like
    the seeds and the cuts, one line per changed switch ``rule.<key>: <old> -> <new>`` (a switch
    missing on one side, as in a config recorded before the section existed, is None); every
    other difference stays refused (None) -- also the centring of the encoder input and the
    budget mode, decided before the pilot."""
    from dauerfeuer.session import config_to_dict, cut_changes

    cfg = tiny_cfg(arms=[a for a in tiny_arms() if a.name in ("A1", "A2")], seeds=(0, 1))
    old = config_to_dict(cfg)
    assert cut_changes(old, old) == []
    rule = old.get("rule")
    assert isinstance(rule, dict) and rule, "the config has a rule section (package C)"
    key = sorted(rule)[0]
    switched = {**old, "rule": {**rule, key: f"{rule[key]}-switched"}}
    assert cut_changes(old, switched) == [f"rule.{key}: {rule[key]} -> {rule[key]}-switched"]
    both = {**switched, "seeds": [0]}
    assert cut_changes(old, both) == ["seeds [0, 1] -> [0]", f"rule.{key}: {rule[key]} -> {rule[key]}-switched"]
    recorded_before = {k: v for k, v in old.items() if k != "rule"}  # a config.json from before the section
    assert cut_changes(recorded_before, old) == [f"rule.{k}: None -> {rule[k]}" for k in sorted(rule)]
    for edit in ({"rule": "not a mapping"}, {"train": {**old["train"], "lr": 0.5}},
                 {"arms": [{**old["arms"][0], "center_inputs": not old["arms"][0].get("center_inputs", True)},
                           old["arms"][1]]},
                 {"arms": [old["arms"][0], {**old["arms"][1], "budget_mode": "per_side"}]}):
        assert cut_changes(old, {**switched, **edit}) is None, edit


def test_a_switch_of_the_decision_rule_is_recorded_like_a_cut_and_refused_after_the_first_step(tmp_path):
    """docs/praeregistrierung.md, sections 12 and 13: the experiment's own session
    (``open_session``) records a switch of the decision rule before the first training step, with
    the edit in the history of config.json; recording without cuts allowed refuses it, naming
    where it is recorded; once the directory holds results it is a deviation and refused, and
    config.json stays as it was."""
    from dauerfeuer.session import open_session

    cfg = tiny_cfg(name="rules", arms=[ArmSpec(name="A1", rate_cap=0.2)], seeds=(0,))
    open_session(cfg, tmp_path, need_model=False, need_pool=False)
    switched = dataclasses.replace(cfg, rule=dataclasses.replace(cfg.rule, sesoi="wortlaut"))
    switched.validate()
    paths = RunPaths.make(tmp_path, "rules")
    with pytest.raises(RuntimeError, match=re.escape(
            "(only rule.sesoi: an -> wortlaut; such a cut before the first training step is recorded only where the "
            "experiment's own session is opened, session.open_session, and so is a switch of the decision rule)")):
        record_config(switched, paths)
    sess = open_session(switched, tmp_path, need_model=False, need_pool=False)
    doc = read_json(sess.paths.config_json)
    assert [h["replaced_by"]["changes"] for h in doc["history"]] == [["rule.sesoi: an -> wortlaut"]]
    assert doc["config"]["rule"]["sesoi"] == "wortlaut"
    write_json(paths.arm_meta(0, "A1"), {"steps": 1})  # a result: training has begun
    back = dataclasses.replace(switched, rule=cfg.rule)
    before = paths.config_json.read_bytes()
    with pytest.raises(RuntimeError, match=re.escape(
            "(only rule.sesoi: wortlaut -> an), but the directory already holds results (") + r".*" + re.escape(
            "): a cut, another seed or another switch of the decision rule after the first step of the main grid is a "
            "deviation (docs/praeregistrierung.md, sections 12 and 13)")):
        open_session(back, tmp_path, need_model=False, need_pool=False)
    assert paths.config_json.read_bytes() == before


def test_a_refused_cut_names_the_cut_list_of_section_12(tmp_path):
    """W3b P2.4: the refusal of a plan of the main grid that section 12 does not allow names the
    rule as it now stands: cuts only above 48 hours on the GPU of the main grid, then the ranks 2 and 4 (A4r2, A4r4, K2,
    K4); never A1, A2, A2dense, A3, K0, A4r1, K1, A4r8, K8, LIN, A1c5 or A2c5.  (Which plans are
    refused is ``endpoints.cuts_not_allowed``: here K0, which section 12 never cuts.)"""
    from dauerfeuer.session import open_session

    arms = [ArmSpec(name="A1", rate_cap=0.2), ArmSpec(name="A3", rate_cap=0.2, static_bias=True),
            *[ArmSpec(name=f"A4r{r}", rate_cap=0.2, static_bias=True, dense_rank=r) for r in (1, 2, 4, 8)],
            *[ArmSpec(name=f"K{r}", rate_cap=0.2, extra_neurons=n)
              for r, n in ((0, 1), (1, 2), (2, 3), (4, 5), (8, 9))],
            ArmSpec(name="A1c5", rate_cap=0.05),
            ArmSpec(name="LIN", activation="identity", init="random", rate_cap=None),
            ArmSpec(name="A2", rate_cap=None, budget_from="A1"),
            ArmSpec(name="A2c5", rate_cap=None, budget_from="A1c5"),
            ArmSpec(name="A2dense", rate_cap=None, budget_from="A1", init="ica_identity", budget_ramp_frac=0.5)]
    cfg = tiny_cfg(name="grid", arms=arms, seeds=(0, 1, 2))
    cfg.design = DesignCfg(kind="main_grid", cap="A1", budget="A2", budget_dense_start="A2dense", bias="A3",
                           path={1: "A4r1", 2: "A4r2", 4: "A4r4", 8: "A4r8"},
                           capacity={0: "K0", 1: "K1", 2: "K2", 4: "K4", 8: "K8"}, linear="LIN", alt_cap="A1c5",
                           alt_budget="A2c5", calibration="cal")
    cfg.validate()
    open_session(cfg, tmp_path, need_model=False, need_pool=False)
    capacity = {r: a for r, a in cfg.design.capacity.items() if a != "K0"}
    cut = dataclasses.replace(cfg, arms=[a for a in cfg.arms if a.name != "K0"],
                              design=dataclasses.replace(cfg.design, capacity=capacity))
    cut.validate()
    with pytest.raises(RuntimeError, match=r"section 12 allows, so it is not recorded: .*capacity\[0\].*" + re.escape(
            ". Section 12 cuts only when the projection is above 48 hours on the GPU of the main grid, and then the "
            "ranks 2 and 4 (A4r2, "
            "A4r4, K2, K4); it never cuts A1, A2, A2dense, A3, K0, A4r1, K1, A4r8, K8, LIN, A1c5 or A2c5")):
        open_session(cut, tmp_path, need_model=False, need_pool=False)


def test_what_a_meta_json_says_about_an_arm_that_did_not_run(tmp_path):
    """``session.arm_not_run`` (known answers): ``("diverged", {"step", "error"})`` and
    ``("not_trained", {"reason"})`` from the meta.json of the pair, a record that is not a mapping
    as its text; None without meta.json, for an arm that ran, and for a null record.
    ``not_run_text`` is the phrase every later stage logs."""
    from dauerfeuer.session import NOT_RUN_KEYS, arm_not_run, not_run_text

    paths = RunPaths.make(tmp_path, "exp")
    assert NOT_RUN_KEYS == ("diverged", "not_trained")
    assert arm_not_run(paths, 0, "A1") is None
    for meta, state, text in (
            ({"diverged": {"step": 7, "error": "loss is not finite"}, "steps": 7},
             ("diverged", {"step": 7, "error": "loss is not finite"}),
             "its training diverged at step 7 (loss is not finite)"),
            ({"not_trained": {"reason": "budget source A1 diverged"}, "steps": 0},
             ("not_trained", {"reason": "budget source A1 diverged"}),
             "it was not trained (budget source A1 diverged)"),
            ({"diverged": "gradient is not finite"}, ("diverged", {"error": "gradient is not finite"}),
             "its training diverged at step None (gradient is not finite)"),
            ({"not_trained": "budget source src:A1 not trained"},
             ("not_trained", {"reason": "budget source src:A1 not trained"}),
             "it was not trained (budget source src:A1 not trained)")):
        write_json(paths.arm_meta(0, "A1"), meta)
        assert arm_not_run(paths, 0, "A1") == state, meta
        assert not_run_text(state) == text
    for meta in ({"steps": 100}, {"diverged": None, "not_trained": None}, ["not", "an", "object"]):
        write_json(paths.arm_meta(0, "A1"), meta)
        assert arm_not_run(paths, 0, "A1") is None, meta


# ---------------------------------------------------------------------------- run control of wave 3c
def test_no_file_names_the_exception_of_a_diverged_training_any_more():
    """W3c L.4: the exception of a diverged training (``train.Training`` + ``Diverged``, one word),
    which nothing raises since a diverging arm no longer stops the training
    (docs/praeregistrierung.md, section 12: the others finish), is gone -- ``dauerfeuer.train`` has
    no such attribute, and no text file (code, notebooks, scripts, Markdown, YAML) under
    dauerfeuer/, tests/, checks/, scripts/ and notebooks/ names it, in a docstring or anywhere
    else.  The name is put together here, so that this file does not name it."""
    from pathlib import Path

    name = "Training" + "Diverged"
    assert not hasattr(train, name)
    root = Path(train.__file__).resolve().parents[1]
    suffixes = {".py", ".ipynb", ".md", ".sh", ".yaml", ".yml", ".toml", ".txt"}
    named = [str(path.relative_to(root)) for top in ("dauerfeuer", "tests", "checks", "scripts", "notebooks")
             for path in sorted((root / top).rglob("*"))
             if path.is_file() and path.suffix in suffixes and "__pycache__" not in path.parts
             and name in path.read_text(encoding="utf-8", errors="replace")]
    assert named == []


def test_a_family_the_pilot_does_not_have_has_no_entries():
    """``train._entries`` knows the five pilot families of ``train._family`` and no other: each
    starts with its own key, and an unknown family raises ``ValueError`` instead of taking the
    order of another family (before W3c L.3 every family it did not name took the budget order)."""
    for family in ("cap", "budget", "linear", "alt_cap", "alt_budget"):
        assert train._entries(family, {})[0] == (family, family)
    with pytest.raises(ValueError, match=r"^unknown pilot family 'alt_linear' \(known: cap, budget, linear, alt_cap, "
                                         r"alt_budget\)$"):
        train._entries("alt_linear", {})
