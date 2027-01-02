"""Offline checks of the end-to-end comparison on tiny NeoX and the measured anchor."""

from dataclasses import replace
import math
import zipfile

import numpy as np
import pytest

from conftest import make_session, tiny_cfg
from dauerfeuer import phasen as experiment, phasen_stats as ps, phasen_training as training, train
from dauerfeuer.utils import read_json, sha256_file, write_json
from dauerfeuer.zug_training_inputs import core_pool_hashes
from scripts.phasen_reference import extract


def test_actual_anchor(tmp_path):
    ref = ps.reference()
    assert ref["pool_sha256"] == core_pool_hashes()
    assert ref["heads_sha256"] == sha256_file(ps.REFERENCE.parents[1] / "charakterisierung/heads.json")
    table = ps.aggregate(ref["rows"], ref["groups"], 128, ps.SEEDS, ["P0", "P8"])
    assert table["P0"]["phase"]["positional"] == pytest.approx(82 / 1280)
    assert table["P8"]["phase"]["content"] == pytest.approx(110 / 1280)
    assert table["P8"]["phase"]["ratio"] == pytest.approx(110 / 35)
    assert table["P8"]["groups"]["all"]["ka"] == pytest.approx(.08891, abs=1e-5)
    with pytest.raises(ValueError):
        extract(ps.REFERENCE)


def test_missing_groups_are_distinct_from_zeros():
    x = ps.metrics(None, .5)
    assert x["angle"] is None and x["ratio"] is None
    assert ps.metrics(0, 0)["angle"] is None
    assert ps.metrics(.4, 0)["angle"] == 90
    assert ps.metrics(0, .4)["angle"] == 0
    row = {"rate_q": np.array([[.2, .1999], [.19, .2], [0., 0.]]),
           "rate_k": np.zeros((3, 2)), "ka": np.ones((3, 3)),
           "kn_all": np.ones(3), "kn_content": np.zeros(3), "kn_positional": np.ones(3)}
    groups = dict(all=[0, 1, 2], content=[0, 1], positional=[2], mixed=[])
    raw = ps.arm_summary(row, groups)
    assert raw["mixed"]["ka"] is None
    assert raw["content"]["q"] == 2
    result = ps.aggregate({"0/a": raw}, groups, 2, [0], ["a"])["a"]
    assert result["phase"]["content"] == .25 and result["phase"]["positional"] == 0
    assert result["phase"]["ratio"] is None
    assert ps.separation(row, groups)["ordered"] == 1
    assert ps.separation(row, dict(groups, content=[])) is None


def example_curves():
    left = {a: {"phase": ps.metrics(.1, .05)} for a in ("A2", "P0", "P4", "P8")}
    right = {a: {"phase": ps.metrics(.1, .025)} for a in ("A2", "P0", "P8", "P16")}
    return left, right


def test_estimator():
    left, right = example_curves()
    curves = ps.curves_for(left, right)
    assert curves["eighth"]["arms"] == ["P8", "P16"]
    assert curves["sixteenth"]["arms"] == ["P4", "P8"]
    c = curves["P8"]
    assert ps.estimate(c, 410)["ratio"] == 2 and ps.estimate(c, 1400)["ratio"] == 4
    assert ps.estimate(c, math.sqrt(410*1400))["ratio"] == pytest.approx(math.sqrt(8))
    assert ps.estimate(c, 6900)["ratio"] > 4
    assert ps.estimate(c, 6900, linear=True) is None
    with pytest.raises(ValueError):
        ps.estimate(c, 0)
    right["P8"]["phase"] = ps.metrics(0, .5)
    assert set(ps.curves_for(left, right, ["P16"])) == {"A2", "P0"}
    right["P0"]["phase"] = ps.metrics(.9, .4)
    assert ps.estimate(ps.curves_for(left, right)["P0"], 6900) is None


def test_pipeline(tmp_path, tiny_neox, monkeypatch):
    plan = training.config()
    cfg = tiny_cfg(name=plan.name, arms=plan.arms, seeds=ps.SEEDS)
    cfg.train = replace(cfg.train, lr=plan.train.lr, lr_threshold=plan.train.lr_threshold,
                        cap_margin=plan.train.cap_margin, hinge_carrier=plan.train.hinge_carrier)
    sess = make_session(tmp_path, cfg=cfg, model=tiny_neox)
    # Emulate the checksums of a persisted tiny pool for the weight-header replay.
    sess.pool.save(sess.pool_dir)
    saved = tmp_path / "results"
    monkeypatch.setattr(experiment, "summarize", lambda *args: ps.summarize(*args, reps=50))
    result = experiment.run_session(sess, saved)
    assert len(result["counts"]) == 15 and len(result["budgets"]) == 12
    assert set(result["comparisons"]["P8-P16"]["all"]) == {"ka", "kn"}
    assert result["comparisons"]["P8-P16"]["all"]["ka"]["criterion"]["n_seeds"] == 3
    assert result["thresholds"]["20"] == result["large"]
    monkeypatch.setattr(train, "_arm_step", lambda *_: pytest.fail("unexpected retraining"))
    monkeypatch.setattr(experiment.zm, "batch", lambda *_: pytest.fail("unexpected measurement"))
    assert experiment.run_session(sess, saved)["counts"] == result["counts"]
    from dauerfeuer.phasen_report import publish, BUNDLE, FILES
    publish(saved, result)
    with zipfile.ZipFile(saved / BUNDLE) as archive:
        assert set(archive.namelist()) == set(FILES) and archive.testzip() is None
    path = saved / "heads.json"
    write_json(path, dict(read_json(path), layer=-1))
    with pytest.raises(ValueError, match="Eingaben"):
        experiment.run_session(sess, saved)


def test_colab_storage_and_offline_worker(tmp_path, monkeypatch):
    from scripts import phasen_colab as app
    from dauerfeuer.phasen_report import FILES
    content = tmp_path / "local"
    drive = tmp_path / "drive"
    with pytest.raises(RuntimeError, match="Drive"):
        app.setup(content, drive)
    (drive / "MyDrive").mkdir(parents=True)
    out, saved = app.setup(content, drive)
    assert (out / "runs").resolve() == saved / "runs"
    assert app.setup(content, drive) == (out, saved)
    assert not app.complete(saved)
    calls = []
    def setup_cache(cache, mount):
        calls.append((cache, mount))
    def worker(path, folder, hub):
        assert (path, folder, hub) == (out, saved, out/"hub")
        for name in FILES + (app.BUNDLE,):
            (saved/name).write_text(name)
        write_json(saved/"fertig.json", {n: sha256_file(saved/n) for n in (*FILES, app.BUNDLE)})
    monkeypatch.setattr(app.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(app.torch.cuda, "get_device_name", lambda i: "A100")
    monkeypatch.setattr(app, "prepare_cache", setup_cache)
    monkeypatch.setattr(app, "worker", worker)
    app.run(content, drive)
    app.run(content, drive)
    assert calls == [(out/"hub", drive)]
    (saved/app.BUNDLE).write_bytes(b"broken")
    with pytest.raises(RuntimeError, match="Prüfsummen"):
        app.run(content, drive)
