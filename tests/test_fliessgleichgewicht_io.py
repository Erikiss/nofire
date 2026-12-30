"""Entropy round trip with an offline tiny GPT-NeoX and no actual study artifacts."""

import numpy as np
import pytest
import torch

from conftest import make_arm_weights, make_session, tiny_arms, tiny_cfg
from dauerfeuer import entropie, fliessgleichgewicht_io as io, train
from dauerfeuer.config import ArmSpec
from dauerfeuer.data import pool_fingerprint
from dauerfeuer.neurons import save_folded
from dauerfeuer.paths import RunPaths
from dauerfeuer.utils import atomic_save_npz, sha256_file, write_json


class _Tokenizer:
    all_special_ids = []
    added_tokens_decoder = {}

    def convert_ids_to_tokens(self, i):
        return 'a' if i % 2 else '8'


def _tiny(tmp_path, monkeypatch):
    arms = tiny_arms() + [ArmSpec(name=f"A4r{r}", dense_rank=r, static_bias=True) for r in (1, 4, 8)]
    cfg = tiny_cfg(arms=arms, seeds=(0,))
    cfg.design.characterization = "tiny_heads"
    sess = make_session(tmp_path, cfg=cfg)
    labels = ["foo", "foo", "bar", "foo", "foo"]
    sess.pool.manifest.update(fingerprint=pool_fingerprint(cfg), eval_doc_meta=[dict(subset=s) for s in labels])
    sess.pool.save(sess.pool_dir)
    classes = ["content", "mixed", "mixed", "positional"]
    heads = RunPaths.make(tmp_path, cfg.design.characterization).characterize_dir / "heads.json"
    write_json(heads, dict(model=cfg.model.name, revision=cfg.model.revision,
                           choice=dict(layer=cfg.model.layer, head_classes=classes)))
    x = [sess.adapter.capture_x(sess.model, sess.pool.eval_windows(o)) for o in cfg.data.eval_offsets]
    identity = train._metadata_identity(train._identity(sess))
    for name in ("A1", *io.BUDGET, *entropie.PATHS):
        folded = make_arm_weights(sess, 0, cfg.arm(name), save=False)
        save_folded(str(sess.paths.weights(0, name)), folded, dict(identity, arm=name, seed="0"))
        if name not in entropie.PATHS:
            rates = {"rate_" + s: torch.stack([(folded.side(s).acts(a) > 0).float().mean((0, 1))
                                                for a in x]).numpy() for s in io.SIDES}
            atomic_save_npz(sess.paths.eval_npz(0, name), **rates)
            write_json(sess.paths.eval_json(0, name), {
                **sess.stamp(), "arm": name, "seed": 0, "offsets": cfg.data.eval_offsets,
                "npz_sha256": sha256_file(sess.paths.eval_npz(0, name)),
                "weights_sha256": sha256_file(sess.paths.weights(0, name)),
            })
    monkeypatch.setattr(entropie, "load_model", lambda *args: (sess.model, _Tokenizer()))
    result = entropie.run(cfg, tmp_path, device="cpu", reps=10)
    sizes = result["seeds"][0]["dense_sizes"]
    monkeypatch.setattr(io, "_cached", lambda cfg: (sess.model, _Tokenizer()))
    monkeypatch.setattr(io, "load_config", lambda path: cfg)
    monkeypatch.setattr(io.nullpunkt, "CONFIG_SHA", io.config_sha(cfg))
    monkeypatch.setattr(io.nullpunkt, "HEADS", dict(content=[0], mixed=[1, 2], positional=[3]))
    monkeypatch.setattr(io.nullpunkt, "DENSE_COUNTS", [[sizes["A2_" + s].sum() for s in io.SIDES]])
    return sess


def test_frozen_inputs_match_entropy_and_preserve_input_tree(tmp_path, monkeypatch):
    sess = _tiny(tmp_path, monkeypatch)
    before = {p: sha256_file(p) for p in tmp_path.rglob("*") if p.is_file()}
    with io.inputs(tmp_path, batch_docs=3) as data:
        assert list(data.x) == [0, sess.cfg.data.seq_len]
        for offset, cond in data.conditions.items():
            assert set(io.semantik.TOKEN_KINDS) <= set(cond)
            assert np.all(cond["wortinneres"] == ~cond["ausserhalb"])
            assert np.all(cond["pile/bar"].sum(1) == [0, 0, sess.cfg.data.seq_len, 0, 0])
            assert not (cond["u_rest"] | cond["u_hoch"])[:, 0].any()
            assert (cond["u_rest"] ^ cond["u_hoch"])[:, 1:].all()
            assert isinstance(data.x[offset], np.memmap)
            assert data.hashes[f"offset{offset}/seed0.npz"] == before[data.src / f"offset{offset}/seed0.npz"]
        for arm in io.BUDGET:
            for side in io.SIDES:
                weights = data.weights[0, arm].side(side)
                refs = {o: weights.acts(torch.from_numpy(x)).numpy() for o, x in data.x.items()}
                for h, z in data.heads(0, arm, side):
                    for o in refs:
                        np.testing.assert_allclose(z[o], refs[o][:, :, h], atol=1e-5)
        assert data.checks["max_activation_error"] < io.ACTIVATION_RTOL
        # Swapping full documents preserves firing rates. The independent CPU check must catch it.
        data.x[0][:] = data.x[0][::-1].copy()
        with pytest.raises(ValueError, match="Activation mismatch"):
            next(data.heads(0, "A2", "k"))
    assert before == {p: sha256_file(p) for p in tmp_path.rglob("*") if p.is_file()}

    archive = sess.paths.eval_npz(0, "A2dense")
    archive.write_bytes(archive.read_bytes() + b"stale")
    with pytest.raises(ValueError, match="differ from entropy"):
        with io.inputs(tmp_path):
            pytest.fail("Wrong eval hash must abort")


def test_sparse_keeps_empty_rows_and_rejects_invalid_rows(tmp_path):
    archive = tmp_path / "seed.npz"
    count = np.array([[[2, 0], [0, 0], [1, 0]]], dtype=np.int16)

    def read(index, value):
        atomic_save_npz(archive, a_count=count, a_neuron=np.asarray(index, np.uint8),
                        a_relu=np.asarray(value, np.float32))
        return io._Sparse(archive, "a", count.shape, 3)

    rows = read([0, 2, 1], [1, 2, 3])
    np.testing.assert_array_equal(rows.head(0), [[[1, 0, 2], [0, 0, 0], [0, 3, 0]]])
    assert not rows.head(1).any()
    for invalid in ([2, 2, 1], [2, 1, 0], [0, 1, 3], [0, 1]):
        with pytest.raises(ValueError):
            read(invalid, [1, 2, 3]).head(0)
    for invalid in ([0, 1, 2], [-1, 1, 3], [np.nan, 2, 3]):
        with pytest.raises(ValueError):
            read([0, 2, 1], invalid)
