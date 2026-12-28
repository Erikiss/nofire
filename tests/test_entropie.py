"""Offline exploratory CLI run with archived documents, tiny GPT-NeoX and actual folded files."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from conftest import make_arm_weights, make_session, tiny_arms, tiny_cfg
from dauerfeuer import entropie, evaluate, precision
from dauerfeuer.config import ArmSpec
from dauerfeuer.data import pool_fingerprint
from dauerfeuer.entropie_stats import BUDGET, SIDES, native_states
from dauerfeuer.paths import RunPaths
from dauerfeuer.session import data_tag
from dauerfeuer.utils import atomic_save_npz, read_json, sha256_file, write_json


class ByteTokenizer:
    all_special_ids = []
    added_tokens_decoder = {}

    def convert_ids_to_tokens(self, i):
        return "a" if i % 2 else "Ðĸ"  # Latin / Cyrillic, using ByteLevel spelling


def _archive(tmp_path, n_docs=5):
    arms = tiny_arms() + [ArmSpec(name=f"A4r{r}", dense_rank=r, static_bias=True) for r in (1, 4, 8)]
    cfg = tiny_cfg(arms=arms)
    cfg.data.eval_docs = n_docs
    cfg.design.characterization = "tiny_heads"
    sess = make_session(tmp_path, cfg=cfg)
    pool = tmp_path / "pools_ohne_training" / data_tag(cfg)
    sess.pool.manifest["fingerprint"] = pool_fingerprint(cfg)
    sess.pool.save(pool)
    for file in pool.iterdir():
        if file.name not in ("manifest.json", "eval_docs.npy"):
            file.unlink()
    heads = RunPaths.make(tmp_path, cfg.design.characterization).characterize_dir / "heads.json"
    classes = ["content", "mixed", "mixed", "positional"]
    write_json(heads, dict(model=cfg.model.name, revision=cfg.model.revision,
                           choice=dict(layer=cfg.model.layer, head_classes=classes)))
    return sess, pool


def _arms(sess):
    paths, cfg = sess.paths, sess.cfg
    baseline = []
    for offset in cfg.data.eval_offsets:
        ids = sess.pool.eval_windows(offset)
        logits = sess.model(input_ids=ids, use_cache=False).logits
        baseline.append(evaluate._surprisal_and_prior_entropy(logits, ids))
    s, h = (torch.stack(rows).float().numpy() for rows in zip(*baseline))
    atomic_save_npz(paths.baselines_npz, surprisal=s, prior_entropy=h)
    for seed in cfg.seeds:
        for name in ("A1", *BUDGET, *entropie.PATHS):
            folded = make_arm_weights(sess, seed, cfg.arm(name))
            if name in entropie.PATHS:
                continue
            # Deliberately different membership for the non-primary windows and the two seeds.
            rate = np.zeros((3, *folded.q.b.shape), np.float32)
            rate[0, :, seed] = np.float32(.2)
            rate[0, :, 3] = np.nextafter(np.float32(.2), np.float32(0))
            rate[1:, :, :] = 1
            arrays = {"rate_q": rate, "rate_k": rate}
            if name in ("A1", "A2"):
                ka = [evaluate._fidelity_batch(sess, folded, sess.pool.eval_windows(offset))["kl_attn"]
                      for offset in cfg.data.eval_offsets]
                arrays["kl_attn_tok"] = torch.stack(ka).mean(2).float().numpy()
            file = paths.eval_npz(seed, name)
            atomic_save_npz(file, **arrays)
            write_json(paths.eval_json(seed, name), {
                **sess.stamp(), "arm": name, "seed": seed, "offsets": cfg.data.eval_offsets,
                "npz_sha256": sha256_file(file), "weights_sha256": sha256_file(paths.weights(seed, name)),
            })


@pytest.mark.parametrize("n_docs", [5, 10])
def test_archive_cli_matches_grid_and_deduplicates_switches(tmp_path, monkeypatch, n_docs):
    sess, pool = _archive(tmp_path, n_docs)
    with precision.measurement_mode():
        _arms(sess)
    cfg, paths = sess.cfg, sess.paths
    monkeypatch.setattr(entropie, "load_config", lambda path: cfg)
    monkeypatch.setattr(entropie, "load_model", lambda *args: (sess.model, ByteTokenizer()))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    inputs = {p: sha256_file(p) for p in tmp_path.rglob("*") if p.is_file()}
    entropie.main(["--out", str(tmp_path), "--data-root", str(pool.parent), "--reps", "30"])
    dest = tmp_path / "explorativ" / "entropie"
    result = read_json(dest / "summary.json")
    report = (dest / "bericht.md").read_text()
    assert result["exploratory"] and result["device"] == "cpu"
    assert "explorativ" in report and "KA-Lücke" in report
    assert result["qwen"]["status"] == "missing" and "Vergleich offen" in report
    assert "Bei gleicher Zahl" in report and "Doppelpunkt" in report
    assert ("Frage 3 bleibt" in report) == (n_docs < 10)
    assert {p: sha256_file(p) for p in inputs} == inputs
    assert np.array_equal(entropie._documents(cfg, paths, None)[0], sess.pool.eval_docs)

    pairs = np.zeros_like(sess.pool.eval_docs)
    changes = []
    for off in cfg.data.eval_offsets:
        folder = dest / f"offset{off}"
        errors = result["windows"][str(off)]["native_abs_error"]
        assert errors["surprisal"]["max"] < 1e-5 and errors["prior_h"]["max"] < 1e-5
        with np.load(folder / "native.npz") as state:
            assert np.isnan(state["surprisal"][:, 0]).all()
            assert np.array_equal(state["h"][:, :-1], state["prior_h"][:, 1:])
            assert not state["switch_pair"][:, 0].any()
            np.testing.assert_array_equal(state["switch_complete"], state["switch_pair"])
            assert not state["switch_colon"].any()
            pairs[:, off:off + cfg.data.seq_len] += state["switch_pair"]
            changes.extend(np.diff(state["h"].astype(float), axis=1)[state["switch_pair"][:, 1:]])
        for seed in cfg.seeds:
            with np.load(dest / f"seed{seed}_masks.npz") as masks:
                assert all(masks[f"{a}_{s}"].sum() == 4 and masks[f"{a}_{s}"][:, seed].all()
                           for a in BUDGET for s in SIDES)
            with np.load(folder / f"seed{seed}.npz") as data:
                assert data["A4r8_q_norm"].shape == (n_docs, 32, 4)
                assert data["A2_k_dense_count"].max() <= 1
                assert np.array_equal(data["A2_k_dense_count"] + data["A2_k_sparse_count"], data["A2_k_count"])
                # Reconstruct positive activations losslessly, including across batch boundaries.
                for arm in BUDGET:
                    folded, _ = entropie.load_folded(str(paths.weights(seed, arm)))
                    x = sess.adapter.capture_x(sess.model, sess.pool.eval_windows(off))
                    for side in SIDES:
                        key = f"{arm}_{side}_"
                        expected = folded.side(side).acts(x).numpy()
                        rows = data[key + "count"].ravel()
                        z = np.zeros_like(expected).reshape(len(rows), -1)
                        z[np.repeat(np.arange(len(rows)), rows), data[key + "neuron"]] = data[key + "relu"]
                        np.testing.assert_allclose(z.reshape(expected.shape), expected, atol=1e-5)
            res = result["seeds"][str(seed)]
            assert res["windows"][str(off)]["fixed_count"]["A2_q"]["eligible_heads"] == 4
            assert res["switch"]["groups"]["other"]["n"] == res["switch"]["n"]
            assert res["windows"][str(off)]["grid_abs_error"]["max"] < 1e-5
            if n_docs < 10:
                assert res["switch"]["estimates"] == {}
    assert np.array_equal(pairs[:, 1:], np.diff(sess.pool.eval_docs % 2, axis=1) != 0)
    assert pairs.sum() == result["switches"] == result["seeds"]["1"]["switch"]["n"]
    if n_docs >= 10:
        for seed in cfg.seeds:
            estimates = result["seeds"][str(seed)]["switch"]["estimates"]
            assert estimates["h"]["delta"]["value"] == pytest.approx(np.mean(changes))
            assert "A4r4_q_norm" in estimates and "A2dense_k_diff_rate" in estimates


def test_reject_inconsistent_inputs(tmp_path):
    sess, pool = _archive(tmp_path)
    np.save(pool / "eval_docs.npy", sess.pool.eval_docs[::-1])
    with pytest.raises(ValueError, match="manifest"):
        entropie._documents(sess.cfg, sess.paths, pool)
    sess.cfg.model.revision = "other"
    with pytest.raises(ValueError, match="heads.json"):
        entropie._head_classes(sess.cfg, tmp_path)


def test_native_u_alignment_and_threshold():
    h = np.array([[1., 2., 4., 7.], [2., 3., 1., 2.]])
    s = np.array([[np.nan, 3., 5., 8.], [np.nan, 1., 6., 4.]])
    onsets = np.array([[0, 0, 1, 1], [0, 1, 0, 0]], dtype=bool)
    state, cut = native_states(h, s, onsets)
    x, y = h[:, :-1], s[:, 1:]
    u = ((x - x.mean()) / x.std() + (y - y.mean()) / y.std()) / 2
    assert cut == pytest.approx(np.quantile(u, 0.7))
    assert np.allclose(state["u"][:, 1:], u)
    assert np.isnan(state["u"][:, 0]).all() and not state["high_u"][:, 0].any()
    assert np.array_equal(state["high_u"][:, 1:], u >= cut)
    # The last prediction cannot change which observed token is high-u or a script onset.
    h[:, -1] += 500
    other, _ = native_states(h, s, onsets)
    assert np.array_equal(state["high_u"], other["high_u"])
    assert np.array_equal(other["switch"], onsets)
