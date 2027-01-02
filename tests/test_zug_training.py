"""Exercise the actual trainer, including a realistic external pilot result, offline."""

from dataclasses import replace
import shutil

import pytest
import torch

from conftest import make_session, tiny_cfg
from dauerfeuer import data, pilot, train, zug_training as z, zug_training_inputs as inputs
from dauerfeuer.config import DesignCfg, PilotCfg
from dauerfeuer.neurons import load_folded
from dauerfeuer.session import config_sha, data_tag
from dauerfeuer.utils import read_json, sha256_file, write_json
from dauerfeuer.zug_measure import trained


def test_grids_and_original_hash():
    core = inputs.core_config()
    assert config_sha(core) == "eeab6cee3fe79e4d92dd7f662a06ec28821708cde3eccef35018f7185aa99313"
    point, pull = z.config("punkt"), z.config("zug")
    for cfg in (point, pull):
        assert cfg.pilot is None
        assert (cfg.model, cfg.data, cfg.train, cfg.eval) == (core.model, core.data, core.train, core.eval)
        for a in cfg.arms:
            assert a.q_pin and a.k_pin and a.budget_from == "pythia410m_core:A1"
            assert a.rate_cap is None and a.lr_scale == 3. and a.cap_coef == 1.
            assert a.static_bias == (a.name != "A2")
    assert point.seeds == [0, 1, 2] and pull.seeds == [0]
    assert [(a.name, a.dense_rank) for a in point.arms] == [("P0", 0), ("P1", 1), ("P2", 2), ("P4", 4),
                                                            ("P8", 8), ("A2", 0)]
    assert [z.STRENGTHS[a.name] for a in pull.arms] == [0., .01, .03, .1, .3, 1., 3., 10.]
    for a in pull.arms:
        assert replace(a, name="P0", role=point.arm("P0").role) == point.arm("P0")


def test_pull_centres_per_head_masks_and_differentiates_only_selected_neurons():
    from dauerfeuer.neurons import QKSide
    side = QKSide(2, 2, 3, 2, static_bias=True)
    with torch.no_grad():
        side.gain.copy_(torch.tensor([2., .5]))
        side.dec.copy_(torch.tensor([[[1., 2.], [10., 3.]], [[1., 4.], [1., 1.]]]))
        side.dp_bias.fill_(100.)
    rates = torch.tensor([[.2, .19], [.1, .3]], requires_grad=True)
    zed = torch.arange(24.).reshape(2, 3, 2, 2).requires_grad_()
    native = torch.tensor([2., 4.], requires_grad=True)
    loss = z.dense_pull(side, zed, rates, native, .2)
    expected = (zed[:, :, 0, 0].var(unbiased=False) * 5 * 4 / 2
                + zed[:, :, 1, 1].var(unbiased=False) * 2 * .25 / 4)
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(z.dense_pull(side, zed + 100, rates, native, .2), loss)
    assert z.dense_pull(side, zed, rates, native, .5) == 0
    loss.backward()
    assert native.grad is None and rates.grad is None and side.dp_bias.grad is None
    assert (side.gain.grad != 0).all()
    assert torch.equal(zed.grad.abs().sum((0, 1)) > 0, rates >= .2)
    assert torch.equal(side.dec.grad.abs().sum(-1) > 0, rates >= .2)


def _tiny(name, arms):
    cfg = tiny_cfg(name=name, arms=arms, seeds=[0])
    cfg.train = replace(cfg.train, lr=1e-3, lr_threshold=1e-2, cap_margin=1.15, hinge_carrier="threshold")
    return cfg


@pytest.fixture
def grid(tmp_path, tiny_neox):
    core = inputs.core_config()
    cfg = _tiny(core.name, [core.arm("A1"), core.arm("A2")])
    cfg.design = DesignCfg(cap="A1", budget="A2")
    cfg.pilot = PilotCfg(seed=100, steps=3)
    cfg.validate()
    sess = make_session(tmp_path, cfg=cfg, model=tiny_neox)
    sess.pool.manifest.update(fingerprint=data.pool_fingerprint(cfg), files={})
    sess.pool.save(sess.pool_dir)
    entry = dict(lr_factor=3., coef=1.)
    write_json(sess.paths.pilot_choice_json, {**sess.stamp(), "pilot_inputs_sha256": pilot.pilot_inputs_sha256(cfg),
                "complete": True, "gate": dict(clear=True, pending=[]), "cap": entry, "budget": entry,
                "roles": dict(cap="A1", budget="A2")})
    train.run_training(sess)
    return sess


def _state(sess, name):
    return load_folded(str(sess.paths.weights(0, name)))[0].state()


def _equal(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_ordinary_initialization_is_bitwise_equal(tmp_path, grid):
    def exact(part, names):
        cfg = z.config(part)
        session = make_session(tmp_path, cfg=_tiny(cfg.name, [cfg.arm(n) for n in names]), model=grid.model)
        z.train_arm(session, 0, z.CONTROLS[cfg.name])
        return session
    point = exact("punkt", ["A2", "P0"])
    z.train_seed(point, 0)
    pull = exact("zug", ["L0"])
    a, _ = trained(point, 0, "P0")
    b, _ = trained(pull, 0, "L0")
    assert _equal(a.state(), b.state())


def test_external_budget_control_and_pull_resume(tmp_path, grid, monkeypatch):
    def experiment(part):
        cfg = z.config(part)
        # Make each tiny batch include dense neurons so the pull changes updates.
        return make_session(tmp_path, cfg=_tiny(cfg.name, [replace(a, init_rate=.3) if a.static_bias else a
                                                          for a in cfg.arms]), model=grid.model)
    point = experiment("punkt")
    with pytest.raises(RuntimeError, match="first"):
        z.train_seed(point, 0)
    z.train_arm(point, 0, "A2")
    assert _equal(_state(point, "A2"), _state(grid, "A2"))
    assert not point.paths.weights(0, "P0").exists()
    z.train_seed(point, 0)
    assert _state(point, "P2")["q.dp_A"].shape[1] == 2
    pull = experiment("zug")
    estimate = z.bench(pull, steps=1)
    assert estimate["hours_total"] == estimate["hours_per_seed"] > 0
    assert estimate["steps_full"] == 4 and estimate["groups"][0]["arms"] == ["L0"]
    assert not pull.paths.weights(0, "L0").exists()
    z.train_arm(pull, 0, "L0")
    assert _equal(_state(pull, "L0"), _state(point, "P0"))
    batch = z._batch
    seen = []

    def interrupted(*args):
        step = args[3]
        seen.append(step)
        if step == 2:
            raise InterruptedError
        return batch(*args)
    with monkeypatch.context() as m:
        m.setattr(z, "_batch", interrupted)
        with pytest.raises(InterruptedError):
            z.train_seed(pull, 0)
    assert seen == [0, 1, 2]
    z.train_seed(pull, 0)
    assert not _equal(_state(pull, "L0"), _state(pull, "L10"))
    meta = read_json(pull.paths.arm_meta(0, "L10"))
    assert meta["trainer_format"] == z.PULL_FORMAT
    assert meta["last_log"]["pull_lambda"] == 10
    assert meta["last_log"]["pull_q"] > 0 and meta["last_log"]["pull_k"] > 0
    with monkeypatch.context() as m:
        m.setattr(z, "_batch", lambda *args: pytest.fail("unexpected retraining"))
        z.train_seed(pull, 0)
    other = replace(pull, paths=replace(pull.paths, out_root=tmp_path / "uninterrupted"))
    shutil.copytree(grid.paths.root, other.paths.out_root / "runs" / grid.cfg.name)
    z.train_arm(other, 0, "L0")
    z.train_seed(other, 0)
    assert _equal(_state(pull, "L10"), _state(other, "L10"))


def test_archive_without_train_tokens_and_resolved_metadata(tmp_path, grid, monkeypatch):
    from huggingface_hub import constants
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    manifest = grid.pool.manifest
    archive = tmp_path / "pools_ohne_training" / data_tag(grid.cfg)
    write_json(archive / "manifest.json", manifest)
    assert list(archive.iterdir()) == [archive / "manifest.json"]
    meta_path = grid.paths.arm_meta(0, "A2")
    meta = read_json(meta_path)
    assert meta["arm_spec"]["lr_scale"] == 3 and meta["settings"]["source"] == "pilot_choice"
    inputs._check_seed(grid.paths, grid.cfg, 0, manifest)
    write_json(meta_path, dict(meta, settings=dict(meta["settings"], coef=10.)))
    with pytest.raises(ValueError, match="recipe C"):
        inputs._check_seed(grid.paths, grid.cfg, 0, manifest)
    write_json(meta_path, meta)
    heads = tmp_path / "heads.json"
    old = dict(manifest["content_sha256"], stream_val="0" * 64)
    write_json(heads, dict(pool_sha256=old))
    monkeypatch.setattr(inputs, "HEADS", heads)
    monkeypatch.setattr(inputs, "CORE_STREAM_SHA", manifest["content_sha256"]["stream_val"])
    monkeypatch.setattr(inputs, "core_config", lambda: grid.cfg)
    monkeypatch.setattr(inputs, "config", lambda part: grid.cfg)
    monkeypatch.setattr(inputs, "_snapshot", lambda cfg: {})

    def build(cfg, root, force):
        assert force and cfg == grid.cfg
        grid.pool.save(root / "data" / data_tag(cfg))
    monkeypatch.setattr(data, "run_prepare_data", build)
    write_json(archive / "manifest.json", dict(manifest, content_sha256=old))
    with pytest.raises(ValueError, match="format-2"):
        inputs.prepare_data(tmp_path, tmp_path)
    write_json(archive / "manifest.json", manifest)
    result = inputs.prepare_data(tmp_path, tmp_path)
    root = tmp_path / "explorativ" / "zug"
    assert result == read_json(root / "training_inputs.json")
    expected = [meta_path, grid.paths.arm_meta(0, "A1"), grid.paths.weights(0, "A1"), archive / "manifest.json"]
    assert result["grid"] == {str(p.relative_to(tmp_path)): sha256_file(p) for p in expected}
    for name in inputs.POOL_FILES.values():
        path = root / "data" / data_tag(grid.cfg) / name
        original = path.read_bytes()
        path.write_bytes(b"changed")
        with pytest.raises(ValueError, match="Token arrays"):
            inputs._pool_hashes(grid.cfg, root)
        path.write_bytes(original)
