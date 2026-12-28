"""Offline checks for the archived Pythia side of the community comparison."""

from types import SimpleNamespace

import numpy as np
import pytest

from conftest import tiny_cfg
from dauerfeuer import communities_pythia as cp
from dauerfeuer.data import pool_fingerprint
from dauerfeuer.entropie_stats import ka_analysis, native_states
from dauerfeuer.utils import sha256_file, write_json


def test_features_only_see_completed_characters_and_token_prefix():
    pieces = {1: b" DNA", 2: b"se", 3: b"!", 4: b"\xd0", 5: b"\x96", 6: b"\x80"}
    ids = np.array([6, 1, 2, 4, 5, 1, 3, 4])
    flags, raw, starts = cp._features(pieces, ids)
    assert raw == b"\x80 DNAse\xd0\x96 DNA!\xd0"
    assert starts.tolist() == [0, 1, 5, 7, 8, 9, 13, 14, 15]
    assert np.flatnonzero(flags["switch"]).tolist() == [4, 5]
    assert np.flatnonzero(flags["abkuerzung"]).tolist() == [1, 5]
    for i in range(1, len(ids)):
        prefix, _, _ = cp._features(pieces, ids[:i])
        for name, x in prefix.items():
            np.testing.assert_array_equal(x, flags[name][:i])


def test_sparse_switch_off_preserves_identity_without_document_carry():
    mask = np.array([[True, True, False], [False, False, False]])
    total = np.array([[[2, 1], [1, 0], [2, 0]], [[1, 0], [0, 0], [1, 0]]])
    count = np.array([[[1, 0], [1, 0], [2, 0]], [[0, 0], [0, 0], [1, 0]]])
    index = np.array([0, 2, 1, 1, 0, 1, 2, 1], np.uint8)
    # Same dense count but a different neuron at position 1.
    off = cp._turn_off(total, count, index, mask)
    assert off[..., 0].tolist() == [[0, 1, 0], [0, 0, 0]]
    assert not off[..., 1].any()
    index[-1] = 2
    with pytest.raises(ValueError, match="identities"):
        cp._turn_off(total, count, index, mask)


def test_bad_overlap_and_unexpected_window_are_rejected():
    manifest = dict(eval_doc_meta=[dict(subset="A")] * 3, eval_train_overlap=dict(
        ngram=50, n_docs=3, n_docs_with_shared_run=2, docs=[dict(doc=1), dict(doc=1)]))
    with pytest.raises(ValueError, match="overlap"):
        cp._groups(manifest, 3)
    with pytest.raises(ValueError, match="offset"):
        cp.load_window(None, None, 512)


def _archive(out, monkeypatch):
    cfg = tiny_cfg(seeds=(0,))
    cfg.data.eval_min_tokens = 2048
    cfg.data.eval_offsets = [0, 512, 1024]
    monkeypatch.setattr(cp, "load_config", lambda _: cfg)
    fake = SimpleNamespace(all_special_ids=[], added_tokens_decoder={}, convert_ids_to_tokens=lambda i: chr(i),
                           backend_tokenizer=SimpleNamespace(to_str=lambda: "synthetic"))
    monkeypatch.setattr(cp, "_tokenizer", lambda _: fake)
    shape = cfg.data.eval_docs, cfg.data.seq_len
    docs = np.full((shape[0], 2048), ord("a"), np.int32)
    docs[:, 1024:] = ord("b")
    np.save(out / "eval_docs.npy", docs)
    digest = sha256_file(out / "eval_docs.npy")
    manifest = dict(fingerprint=pool_fingerprint(cfg), content_sha256=dict(eval_docs=digest),
                    eval_doc_meta=[dict(subset="A")] * shape[0], eval_train_overlap=dict(
                        ngram=50, n_docs=shape[0], n_docs_with_shared_run=1, docs=[dict(doc=2)]))
    write_json(out / "manifest.json", manifest)

    src = out / "explorativ" / "entropie"
    folder = src / "offset0"
    folder.mkdir(parents=True)
    rng = np.random.default_rng(0)
    h, s = (rng.uniform(size=shape).astype(np.float32) for _ in range(2))
    s[:, 0] = np.nan
    state, cut = native_states(h, s, np.zeros(shape, bool))
    np.savez(folder / "native.npz", **state)
    classes = ["content"] * 5 + ["mixed"] * 6 + ["positional"] * 5
    gap = rng.normal(size=(*shape, len(classes))).astype(np.float32)
    ka = ka_analysis(state, gap, classes, cfg.eval.early_pos_edges, np.full((1, shape[0]), 1 / shape[0]))
    arrays = dict(ka_gap=gap)
    effects, masks = {}, {}
    for prefix in ("A2_q", "A2_k"):
        masks[prefix] = np.tile([True, False], (len(classes), 1))
        dense = rng.integers(0, 2, gap.shape, dtype=np.int16)
        arrays[prefix + "_count"] = arrays[prefix + "_dense_count"] = dense
        arrays[prefix + "_neuron"] = np.zeros(dense.sum(), np.uint8)
        effects[prefix + "_dense_rate"] = {str(i): {"mean": {"value": 100 * dense[..., i].mean()}}
                                           for i in range(len(classes))}
    np.savez(folder / "seed0.npz", **arrays)
    np.savez(src / "seed0_masks.npz", **masks)
    record = dict(dense_sizes={k: m.sum(1) for k, m in masks.items()},
                  windows={"0": dict(ka=ka, effects=effects)})
    summary = dict(exploratory=True, experiment=cfg.name, config_sha256=cp.config_sha(cfg),
                   model=cfg.model.name, revision=cfg.model.revision, layer=cfg.model.layer,
                   eval_docs_sha256=digest, documents=shape[0], length=shape[1],
                   offsets=cfg.data.eval_offsets, dense_threshold=cfg.eval.dense_primary,
                   position_edges=list(cfg.eval.early_pos_edges), bootstrap_seed=cfg.eval.bootstrap_seed,
                   head_classes=classes, seeds={"0": record},
                   windows={"0": dict(u_p70=cut, n_high=state["high_u"].sum())})
    write_json(src / "summary.json", summary)
    return folder, arrays, state


def test_selection_reads_only_first_slice_and_reconstructs_dense_rates(tmp_path, monkeypatch):
    _, data, _ = _archive(tmp_path, monkeypatch)
    # Make the second half invalid. No offset1024 measurements exist.
    docs = np.load(tmp_path / "eval_docs.npy", mmap_mode="r+")
    docs[:, 1024:] = -1
    docs.flush()
    win = cp.load_window(tmp_path, tmp_path, 0)
    assert win.raw[0] == b"a" * 32
    assert win.overlap.tolist() == [False, False, True, False, False]
    assert "eval_docs.npy" not in win.hashes and "offset0/token_ids" in win.hashes
    assert (win.labels[:, 0] == -1).all()
    for side in ("q", "k"):
        rates = data[f"A2_{side}_dense_count"] * 100.0
        standing = win.checks["seeds"]["0"][side]["standing"]
        np.testing.assert_allclose(standing + win.heads[0][side], rates, atol=1e-10)
        np.testing.assert_allclose(win.outcomes[0][f"dicht_{side}"], (rates - standing).mean(-1), atol=1e-10)
    with pytest.raises(ValueError, match="manifest"):
        cp.load_window(tmp_path, tmp_path, 1024)


@pytest.mark.parametrize("field", ["prior_h", "ka_gap", "A2_q_dense_count"])
def test_reject_inconsistent_entropy_inputs(tmp_path, monkeypatch, field):
    folder, data, state = _archive(tmp_path, monkeypatch)
    if field == "prior_h":
        state[field][0, 1] += 1
        np.savez(folder / "native.npz", **state)
    else:
        data[field][0, 1] += 1
        np.savez(folder / "seed0.npz", **data)
    with pytest.raises(ValueError):
        cp.load_window(tmp_path, tmp_path, 0)


def test_locked_selection_slice_can_be_rechecked_at_confirmation(tmp_path):
    cfg = tiny_cfg()
    cfg.data.eval_min_tokens = 2048
    file = tmp_path / "eval_docs.npy"
    np.save(file, np.arange(5 * 2048, dtype=np.int32).reshape(5, 2048))
    digest = sha256_file(file)
    selection, confirmation = {}, {}
    cp._ids(file, cfg, 0, digest, selection)
    cp._ids(file, cfg, 1024, digest, confirmation)
    assert selection["offset0/token_ids"] == confirmation["offset0/token_ids"]
    assert confirmation["offset0/token_ids"] != confirmation["offset1024/token_ids"]
