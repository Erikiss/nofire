"""Exploratory Qwen comparison using only synthetic grid files and the two real configs."""

from dataclasses import asdict

import numpy as np
import pytest

from dauerfeuer import entropie_qwen as qwen
from dauerfeuer.entropie_report import render_qwen
from dauerfeuer.config import load_config
from dauerfeuer.data import pool_fingerprint
from dauerfeuer.paths import RunPaths
from dauerfeuer.session import config_sha
from dauerfeuer.utils import read_json, sha256_file, write_json


def _grid(out):
    for name, arm in (("qwen3_calibration", "A1"), ("qwen3_arm2", "A2")):
        cfg = load_config(qwen._CONFIGS / f"{name}.yaml")
        paths = RunPaths.make(out, name)
        offsets = cfg.data.eval_offsets
        shape = len(offsets), cfg.data.eval_docs, cfg.data.seq_len
        t = np.arange(shape[2], dtype=np.float32)
        h = np.broadcast_to(1 + t % 7, shape).copy()
        s = np.broadcast_to(1 + t % 11, shape).copy()
        h[..., 0] = s[..., 0] = np.nan
        ka = np.ones(shape, dtype=np.float32)
        if arm == "A1":
            for i in range(len(offsets)):
                ka[i] += (1 + i) * h[i] / 8 - s[i] / 16
        ka[..., 0] = 0
        paths.eval_npz(0, arm).parent.mkdir(parents=True)
        np.savez(paths.baselines_npz, prior_entropy=h, surprisal=s)
        np.savez(paths.eval_npz(0, arm), kl_attn_tok=ka)
        identity = dict(experiment=name, config_sha256=config_sha(cfg), seq_len=shape[-1], n_docs=shape[1],
                        pool_sha256={"eval_docs": "1" * 64}, pool_fingerprint=pool_fingerprint(cfg),
                        offsets=offsets, links_sha256="b" * 64)
        write_json(paths.baselines_json, dict(identity, npz_sha256=sha256_file(paths.baselines_npz)))
        write_json(paths.eval_json(0, arm), dict(identity, npz_sha256=sha256_file(paths.eval_npz(0, arm)),
                   seed=0, arm=arm, arm_spec=asdict(cfg.arm(arm)), weights_sha256=arm[-1] * 64))
    return paths


def test_qwen_ka_offsets_and_support(tmp_path):
    _grid(tmp_path)
    result = qwen.qwen_analysis(tmp_path, reps=20)
    assert result["status"] == "available"
    assert result["model"] == "Qwen/Qwen3-1.7B" and result["seed"] == 0
    assert result["sources"]["A1"]["experiment"] == "qwen3_calibration"
    assert result["sources"]["A2"]["experiment"] == "qwen3_arm2"
    assert list(result["windows"]) == [0, 512, 1024]
    for i, ka in enumerate(result["windows"].values()):
        assert set(ka["fits"]) == {"prior_and_surprisal"}
        fit = ka["fits"]["prior_and_surprisal"]
        assert set(fit) == {"all"}
        assert fit["all"]["prior_h"]["value"] == pytest.approx((1 + i) / 8)
        assert fit["all"]["surprisal"]["value"] == pytest.approx(-1 / 16)
        assert set(ka["terciles"]) == {"surprisal", "residual", "prior_h"}
        for split in ka["terciles"].values():
            assert sum(split["counts"]) == 200 * 1023
            assert split["groups"]["all"]["upper_minus_lower"]["n_boot"] == 20
    report = "\n".join(render_qwen(result))
    assert "Qwen3-1.7B" in report and "1024" in report and "β H(t−1)" in report


def test_missing_or_damaged_qwen_is_reported_without_local_paths(tmp_path):
    missing = qwen.qwen_analysis(tmp_path, reps=10)
    assert missing["status"] == "missing"
    assert "offen" in "\n".join(render_qwen(missing))
    paths = _grid(tmp_path)
    file = paths.eval_json(0, "A2")
    old = read_json(file)
    for k, v in (("seed", 1), ("arm", "A1"), ("offsets", [0]), ("config_sha256", "9" * 64),
                 ("pool_sha256", {"eval_docs": "2" * 64}), ("npz_sha256", "0" * 64)):
        write_json(file, {**old, k: v})
        invalid = qwen.qwen_analysis(tmp_path, reps=10)
        assert invalid["status"] == "invalid"
        assert str(tmp_path) not in "\n".join(render_qwen(invalid))
    write_json(file, old)
    paths.baselines_npz.write_bytes(b"corrupt")
    assert qwen.qwen_analysis(tmp_path, reps=10)["status"] == "invalid"
    meta = read_json(paths.baselines_json)
    write_json(paths.baselines_json, dict(meta, npz_sha256=sha256_file(paths.baselines_npz)))
    assert qwen.qwen_analysis(tmp_path, reps=10)["status"] == "invalid"


def test_saved_qwen_grid_on_tiny_cpu_model(tmp_path, tiny_qwen, monkeypatch):
    from conftest import make_arm_weights, make_session, tiny_cfg
    from dauerfeuer import evaluate

    configs, primary = {}, {}
    for name, arm, noise in (("qwen3_calibration", "A1", 0.02), ("qwen3_arm2", "A2", 0.08)):
        spec = load_config(qwen._CONFIGS / f"{name}.yaml").arm(arm)
        cfg = configs[name] = tiny_cfg(name=name, arms=[spec], seeds=(0,))
        sess = make_session(tmp_path, arch="qwen", model=tiny_qwen, cfg=cfg)
        sess.pool.manifest["fingerprint"] = pool_fingerprint(cfg)
        sess.pool.save(sess.pool_dir)
        make_arm_weights(sess, 0, spec, perturb=noise)
        evaluate.run_baselines(sess)
        ev = evaluate.evaluate_arm(sess, 0, arm)
        primary[arm] = ev["fidelity"]["0"]["kl_attn"]
        sess.paths.weights(0, arm).unlink()
    monkeypatch.setattr(qwen, "load_config", lambda path: configs[path.stem])
    result = qwen.qwen_analysis(tmp_path, reps=20)
    assert result["status"] == "available"
    assert result["windows"][0]["mean_gap"]["value"] == pytest.approx(primary["A1"] - primary["A2"], abs=1e-7)
