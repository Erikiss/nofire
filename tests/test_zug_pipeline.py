"""Connect the real tiny trainer and replay. Use only local random models and tokens."""

from dataclasses import replace

import numpy as np
import pytest

from conftest import make_session, tiny_cfg
from dauerfeuer import evaluate, train, zug, zug_measure as zm, zug_training as training
from dauerfeuer.anker_temperatur import _arm
from dauerfeuer.zug_training_inputs import core_config


def test_grid_to_paired_evaluation(tmp_path):
    base = core_config()
    cfg = tiny_cfg(name=base.name, arms=[replace(base.arm("A1"), lr_scale=3., cap_coef=1.)], seeds=(0,))
    source = make_session(tmp_path, cfg=cfg)
    source.pool.manifest.update(fingerprint="tiny")
    source.pool.save(source.pool_dir)
    train.run_training(source)
    evaluate.evaluate_arm(source, 0, "A1")
    folded, expected, _, _ = _arm(source.paths, cfg, 0, "A1", source.adapter.geometry, source.device,
                                   source.pool.manifest["content_sha256"]["eval_docs"])
    groups = dict(all=[0, 1, 2, 3], positional=[0], mixed=[1, 3], content=[2])
    def replay(sess, arm, name, links):
        return zm.replay(sess, arm, tmp_path / name, {}, groups=groups, links=links)
    ref = replay(source, folded, "A1", False)
    np.testing.assert_allclose(ref["ka"], expected, rtol=0, atol=1e-6)
    zm.verify_grid(ref, source.paths.eval_npz(0, "A1"))

    def experiment(name, names):
        design = training.config(name)
        arms = [replace(design.arm(n), init_rate=.3) for n in names]
        return make_session(tmp_path, cfg=tiny_cfg(design.name, arms=arms, seeds=(0,)), model=source.model)

    point = experiment("punkt", ["P0", "A2"])
    training.train_arm(point, 0, "A2")
    training.train_seed(point, 0)
    pull = experiment("zug", ["L0", "L0.01"])
    training.train_arm(pull, 0, "L0")
    p0, _ = zm.trained(point, 0, "P0")
    l0, meta = zm.trained(pull, 0, "L0")
    v, w = replay(point, p0, "P0", True), replay(pull, l0, "L0", True)
    assert zm.check_control(w, v, "L0")["delta_ka"] == 0.
    assert set(zm.budget(v, ref, meta)) == {"q", "k"}
    for key in v:
        np.testing.assert_array_equal(v[key], w[key])
    training.train_seed(pull, 0)
    positive, _ = zm.trained(pull, 0, "L0.01")
    higher = replay(pull, positive, "L0.01", True)
    assert higher["link_id"] == w["link_id"]
    assert np.any(w["ka"] != higher["ka"])


def test_verified_prediction_text(monkeypatch, tmp_path):
    from dauerfeuer.communities_io import Ledger

    assert list(zug.predictions()) == [f"V{k}" for k in range(33, 40)]
    monkeypatch.setattr(zug, "CHECKS", tmp_path)
    Ledger(tmp_path).append("V33", prediction="truncated")
    with pytest.raises(ValueError, match="prediction chain"):
        zug.predictions()
