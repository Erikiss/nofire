"""Check the two training phases, shared budget and exact resume on a tiny GPT-NeoX."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from conftest import make_session, tiny_cfg
from dauerfeuer import data, phasen_training as p, train, zug_training_inputs as inputs
from dauerfeuer.session import config_sha, data_tag
from dauerfeuer.utils import read_json, write_json
from dauerfeuer.zug_measure import trained


def test_plan_and_source():
    cfg, core = p.config(), inputs.core_config()
    assert config_sha(core) == inputs.CORE_SHA
    assert cfg.model.name == "EleutherAI/pythia-1.4b" and cfg.model.layer == 10
    assert cfg.model.revision == "fedc38a16eea3bd36a96b906d78d11d2ce18ed79"
    assert cfg.seeds == [0, 1, 2] and cfg.training_steps() == 6103
    assert (cfg.data, cfg.train, cfg.eval) == (core.data, core.train, core.eval)
    assert data_tag(cfg) != data_tag(core) and cfg.pilot is None
    assert [(a.name, a.static_bias, a.dense_rank) for a in cfg.arms] == [
        ("A1", False, 0), ("A2", False, 0), ("P0", True, 0), ("P8", True, 8), ("P16", True, 16)]
    assert all(a.k_pin and a.q_pin and a.lr_scale == 3 and a.cap_coef == 1 for a in cfg.arms)
    assert cfg.arm("A1").rate_cap == .07
    assert all(a.budget_from == "A1" and a.rate_cap is None for a in cfg.arms[1:])


def test_open_run_checks_arrays_before_loading_model(tmp_path, monkeypatch):
    from huggingface_hub import constants

    cfg = tiny_cfg()
    sess = make_session(tmp_path, cfg=cfg)
    sess.pool.manifest.update(fingerprint=data.pool_fingerprint(cfg))
    sess.pool.save(sess.pool_dir)
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    monkeypatch.delenv("DAUERFEUER_DATA_ROOT", raising=False)
    monkeypatch.setattr(p, "config", lambda: cfg)
    monkeypatch.setattr(inputs, "core_pool_hashes", lambda: sess.pool.manifest["content_sha256"])
    opened = SimpleNamespace(adapter=SimpleNamespace(geometry=SimpleNamespace(
        layer=10, n_layers=24, n_q_heads=16, n_k_heads=16, d_head=128, d_model=2048)))
    monkeypatch.setattr(p, "open_session", lambda *_: opened)
    monkeypatch.setattr(data, "run_prepare_data", lambda *_: None)
    assert p.open_run(tmp_path, "cpu") is opened
    opened.adapter.geometry.d_head = 64
    with pytest.raises(ValueError, match="geometry"):
        p.open_run(tmp_path, "cpu")
    (sess.pool_dir / inputs.POOL_FILES["stream_val"]).write_bytes(b"modified")
    with pytest.raises(ValueError, match="Token arrays"):
        p.open_run(tmp_path, "cpu")


def test_shared_phase_resume(tmp_path, tiny_neox, monkeypatch):
    plan = p.config()
    cfg = tiny_cfg(name=plan.name, arms=plan.arms, seeds=[0])
    cfg.train = replace(cfg.train, lr=plan.train.lr, lr_threshold=plan.train.lr_threshold,
                        cap_margin=plan.train.cap_margin, hinge_carrier=plan.train.hinge_carrier)
    sess = make_session(tmp_path, cfg=cfg, model=tiny_neox)
    bench = p.bench(sess, steps=1)
    assert bench["hours_total"] == bench["hours_per_seed"] > 0
    assert bench["n_arms_phase1"] == 1 and bench["n_arms_phase2"] == 4
    assert not sess.paths.weights(0, "A1").exists()
    with pytest.raises(RuntimeError, match="A1 first"):
        p.train_arm(sess, 0, "P16")
    p.train_arm(sess, 0, "A1")
    with pytest.raises(train.TrainingInterrupted):
        train.run_training(sess, seeds=[0], phases=[2], _stop_after=2)
    assert sess.paths.train_ckpt(0, 2).is_file()
    assert not sess.paths.train_done(0, 2).exists()
    p.train_arm(sess, 0, "A2")
    ref = make_session(tmp_path / "uninterrupted", cfg=cfg, model=tiny_neox)
    train.run_training(ref)
    source = train._weights_sha256(sess.paths.weights(0, "A1"))
    monkeypatch.setattr(train, "_arm_step", lambda *_: pytest.fail("unexpected retraining"))
    for spec in cfg.arms:
        p.train_arm(sess, 0, spec.name)
        observed, meta = trained(sess, 0, spec.name)
        expected, _ = trained(ref, 0, spec.name)
        assert all(torch.equal(value, expected.state()[key]) for key, value in observed.state().items())
        if spec.budget_from:
            assert meta["budget"]["source_weights_sha256"] == source
        if spec.dense_rank:
            assert observed.q.dp_A.shape[1] == observed.k.dp_A.shape[1] == spec.dense_rank
    path = sess.paths.budgets(0)
    stale = read_json(path)
    stale["weights_sha256"]["A1"] = "wrong"
    write_json(path, stale)
    with pytest.raises(RuntimeError, match="Changed budget"):
        p.train_arm(sess, 0, "P8")
    assert path.exists() and sess.paths.weights(0, "P8").exists()
