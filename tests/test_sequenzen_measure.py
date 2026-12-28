"""Exploratory sequence preflight against a real, tiny offline entropy run."""

import numpy as np
import pytest
import torch

from test_entropie import ByteTokenizer, _archive, _arms
from dauerfeuer import entropie, precision, sequenzen_measure as seq
from dauerfeuer.utils import atomic_save_npz, read_json, sha256_file, write_json


@pytest.fixture
def saved(tmp_path, monkeypatch):
    sess, pool = _archive(tmp_path)
    with precision.measurement_mode():
        _arms(sess)
    cfg = sess.cfg
    tokenizer = ByteTokenizer()
    for module in (seq, entropie):
        monkeypatch.setattr(module, "load_model", lambda *args: (sess.model, tokenizer))
    # No dense neurons on one key head. All other masks have one neuron per head.
    file = sess.paths.eval_npz(0, "A2")
    with np.load(file) as data:
        arrays = dict(data)
    arrays["rate_k"][0, 0, :] = 0
    atomic_save_npz(file, **arrays)
    meta = sess.paths.eval_json(0, "A2")
    write_json(meta, dict(read_json(meta), npz_sha256=sha256_file(file)))
    entropie.run(cfg, tmp_path, data_root=pool, device="cpu", batch_docs=3, reps=8)
    digest = sha256_file(pool / "eval_docs.npy")
    return (cfg, sess.paths, torch.device("cpu"), 2, sess.pool.eval_docs, digest), tmp_path / "explorativ" / "entropie"


def test_reproduces_first_three_and_measures_new_windows(saved):
    args, root = saved
    tokenizer, run, check = seq.prepare(*args)
    assert isinstance(tokenizer, ByteTokenizer)
    assert check["passed"] and check["documents"] == [0, 1, 2]
    assert max(check["max_abs"].values()) < 1e-5
    assert check["head_classes"] == ["content", "mixed", "mixed", "positional"]
    assert set(check["weights_sha256"][0]) == {"A1", "A2", "A2dense"}
    native, seeds = run(args[4][:, 16:48])
    expected = root / "offset16"
    with np.load(expected / "native.npz") as data:
        for key in ("h", "prior_h", "surprisal"):
            np.testing.assert_allclose(native[key], data[key], atol=1e-5)
    assert set(seeds) == {0, 1}
    for seed, row in seeds.items():
        with np.load(expected / f"seed{seed}.npz") as data, np.load(root / f"seed{seed}_masks.npz") as masks:
            np.testing.assert_allclose(row["ka_gap"], data["ka_gap"], atol=1e-5)
            for key in ("A2_q", "A2_k", "A2dense_q", "A2dense_k"):
                n = masks[key].sum(-1)
                with np.errstate(invalid="ignore"):
                    pct = data[key + "_dense_count"] * 100. / n
                np.testing.assert_allclose(row[key], pct)
    assert np.isnan(seeds[0]["A2_k"][..., 0]).all()


def test_numeric_mismatch_and_changed_inputs(saved):
    args, root = saved
    folder = root / "offset0"
    with np.load(folder / "native.npz") as data:
        arrays = dict(data)
    arrays["h"][2, -1] += 1
    arrays["surprisal"][3, -1] += 1  # outside the preflight, even if used to fill the batch
    atomic_save_npz(folder / "native.npz", **arrays)
    with np.load(folder / "seed1.npz") as data:
        arrays = dict(data)
    arrays["ka_gap"][1, 2, 0] += 1
    arrays["A2_q_dense_count"][0, 1, 1] ^= 1
    atomic_save_npz(folder / "seed1.npz", **arrays)
    _, _, check = seq.prepare(*args)
    assert not check["passed"]
    assert check["max_abs"]["h"] > 0.9 and check["max_abs"]["surprisal"] < 1e-5
    assert check["max_abs"]["ka_gap"] > 0.9
    assert check["max_abs"]["A2_q"] == 100
    assert check["mismatch_fraction"]["A2_q"] == pytest.approx(1 / (3 * 32 * 4))
    with pytest.raises(ValueError, match="eval_docs_sha256"):
        seq.prepare(*args[:-1], "wrong")
    summary = read_json(root / "summary.json")
    summary["seeds"]["1"]["sources"]["A2"]["weights_sha256"] = "wrong"
    write_json(root / "summary.json", summary)
    with pytest.raises(ValueError, match="weights"):
        seq.prepare(*args)
    with np.load(root / "seed0_masks.npz") as data:
        masks = dict(data)
    masks["A2_k"][0, 0] = True
    atomic_save_npz(root / "seed0_masks.npz", **masks)
    with pytest.raises(ValueError, match="mask"):
        seq.prepare(*args)
