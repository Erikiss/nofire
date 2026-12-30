"""Offline native controls on a tiny random GPT-NeoX."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dauerfeuer.adapters import make_adapter
from dauerfeuer.fliessgleichgewicht_mass import flow
from dauerfeuer.fliessgleichgewicht_vorprobe import _reversible, probe


def test_reversible_start_and_transition_across_disconnected_documents():
    # Repeat two disjoint paths for an empirical check of the stationary edge law.
    ids = np.tile(np.array([[1, 2, 2], [3, 4, 5]]), (20_000, 1))
    walk = _reversible(ids, np.random.default_rng(0))
    assert np.all((walk < 3) == (walk[:, :1] < 3))
    expected = np.zeros((6, 6))
    for i, j in [(1, 2), (2, 2), (3, 4), (4, 5)]:
        expected[i, j] += 1 / 8
        expected[j, i] += 1 / 8
    for i in range(2):
        observed = np.bincount(6 * walk[:, i] + walk[:, i+1], minlength=36).reshape(6, 6)
        np.testing.assert_allclose(observed / len(walk), expected, atol=.005)


def test_native_probe_real_head_means_and_missing_pairs(tiny_neox, ids):
    ad = make_adapter(tiny_neox, 1)
    x = ad.capture_x(tiny_neox, ids).numpy()
    inside = np.zeros(ids.shape, bool)
    inside[0, :5] = True  # one document with pairs cannot estimate cross-document flow
    cfg = SimpleNamespace(eval=SimpleNamespace(block_docs=len(ids), bootstrap_seed=0))
    data = SimpleNamespace(cfg=cfg, model=tiny_neox, adapter=ad, ids={0: ids.numpy()}, x={0: x},
                           conditions={0: {"wortinneres": inside, "ausserhalb": ~inside}})
    result = probe(data, batch_docs=1)
    json.dumps(result, allow_nan=False)
    assert result["pairs"] == dict(real=141, wortinneres=4, ausserhalb=136)
    for s, read in (("q", ad.native_q), ("k", ad.native_k)):
        vectors = read(torch.from_numpy(x)).numpy()
        for key, mask in (("real", np.ones_like(inside)), ("ausserhalb", ~inside)):
            value = np.mean([flow(h, mask, binary=False) for h in np.moveaxis(vectors, 2, 0)])
            assert result[s]["continuous"][key]["corrected"]["value"] == pytest.approx(value)
    for side in ("q", "k", "random"):
        row = result[side]
        assert row["continuous"]["wortinneres"]["corrected"] is None
        assert row["groups"]["wortinneres_70"]["corrected"] is None
        assert row["continuous"]["markov"]["naive"] > 0
        assert row["continuous"]["shuffled"]["corrected"]["n_boot"] > 1500
        assert 0 <= row["rate_eta_squared"] <= 1
        assert row["skew_70"]["n"] == ad.geometry.n_q_heads * 8 * 10
        assert all(row["groups"][str(r)]["naive"] > 0 for r in (7, 30, 70))
