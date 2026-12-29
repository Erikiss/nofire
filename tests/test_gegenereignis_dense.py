"""Offline Pythia preflight and activation identity checks on the miniature grid."""

from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from conftest import make_tiny_gptneox
from test_sequenzen_measure import saved  # noqa: F401  (toy entropy archive)
from dauerfeuer import gegenereignis_dense as dense
from dauerfeuer.neurons import load_folded
from dauerfeuer.session import config_sha, data_tag
from dauerfeuer.utils import atomic_save_npz, read_json, write_json


def test_equal_head_rate_with_different_head_sizes():
    side = SimpleNamespace(side=lambda name: None)
    mask = torch.tensor([[True, True], [False, False], [False, True]])
    reader = dense.Dense(torch.nn.Identity(), {1: ({"A2": side}, {"A2_q": mask, "A2_k": mask})})
    activity = torch.tensor([[[True, True, False], [True, False, True]]])
    torch.testing.assert_close(reader.rate("Q1", activity), torch.tensor([[.5, .75]]))


def test_fixed_membership_and_primary_only(saved, tmp_path, monkeypatch):
    (cfg, paths, device, _, docs, digest), root = saved
    pool = tmp_path / "pools_ohne_training" / data_tag(cfg)
    heads = tmp_path / "reference.json"
    write_json(heads, dict(pool_sha256=dict(eval_docs=digest)))
    monkeypatch.setattr(dense, "HEADS", heads)
    monkeypatch.setattr(dense, "load_config", lambda _: cfg)
    monkeypatch.setattr(dense.nullpunkt, "CONFIG_SHA", config_sha(cfg))
    monkeypatch.setattr(dense.nullpunkt, "DENSE_COUNTS", [[4, 3], [4, 4]])
    primary = docs[:, :cfg.data.seq_len]
    monkeypatch.setattr(dense, "WINDOW_SHA", sha256(primary.tobytes()).hexdigest())
    model = make_tiny_gptneox()
    monkeypatch.setattr(dense, "_snapshot", lambda *_: (model, object(), "test"))
    dest = tmp_path / "explorativ" / "communities" / "gegenereignis"

    class PrimaryOnly:
        shape, dtype = docs.shape, docs.dtype

        def __getitem__(self, key):
            assert key == (slice(None), slice(0, cfg.data.seq_len))
            return docs[key]

    load = np.load

    def guarded(file, **kw):
        if Path(file).name == "eval_docs.npy":
            assert kw["mmap_mode"] == "r"
            return PrimaryOnly()
        assert Path(file).parent in (root, root / "offset0")
        return load(file, **kw)

    monkeypatch.setattr(np, "load", guarded)
    _, _, ids, reader, record = dense.prepare(tmp_path, pool, dest, device=device)
    assert record["passed"] and record["documents"] == [0, 1, 2]
    np.testing.assert_array_equal(ids, primary)
    tokens = torch.tensor(ids, dtype=torch.long)
    raw = model(tokens, output_hidden_states=True, use_cache=False).hidden_states[cfg.model.layer]
    actual = reader(raw)
    x = dense.make_adapter(model, cfg.model.layer).capture_x(model, tokens)
    for seed in cfg.seeds:
        a2, _ = load_folded(paths.weights(seed, "A2"))
        with np.load(root / f"seed{seed}_masks.npz") as masks:
            for s in ("q", "k"):
                mask = torch.from_numpy(masks["A2_" + s])
                expected = a2.side(s).acts(x)[..., mask] > 0
                torch.testing.assert_close(actual[f"{s.upper()}{seed}"], expected)

    file = root / "offset0" / "native.npz"
    with np.load(file) as f:
        arrays = dict(f)
    arrays["h"][1, 2] += 1
    atomic_save_npz(file, **arrays)
    with pytest.raises(ValueError, match="preflight failed"):
        dense.prepare(tmp_path, pool, dest, device=device)
    assert not read_json(dest / "pythia_checks.json")["passed"]
