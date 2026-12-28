"""Exploratory token measurements on a tiny random CPU model and planted activations."""

from __future__ import annotations

import torch

from dauerfeuer import evaluate, measure, precision
from dauerfeuer.adapters import make_adapter
from dauerfeuer.config import ArmSpec
from dauerfeuer.entropie_measure import _activity, native_batch, seed_batch
from dauerfeuer.neurons import QKNeurons


def test_native_prediction_positions(tiny_neox, ids, monkeypatch):
    # Exercise multiple float64 chunks, including a short last one.
    monkeypatch.setattr(evaluate, "F64_CHUNK_ELEMENTS", 5 * tiny_neox.config.vocab_size)
    ad = make_adapter(tiny_neox, 1)
    with precision.measurement_mode():
        x, logp, h, s = native_batch(tiny_neox, ad, ids)
        ref = measure.native_pass(tiny_neox, ad, ids)
    torch.testing.assert_close(x, ref["x"])
    torch.testing.assert_close(logp, ref["logp"])
    p = ref["logits"].double().softmax(-1)
    torch.testing.assert_close(h, -(p * p.log()).sum(-1).float())
    assert torch.isnan(s[:, 0]).all()
    observed = p[:, :-1].gather(-1, ids[:, 1:, None]).squeeze(-1)
    torch.testing.assert_close(s[:, 1:], -observed.log().float())


def test_activity_counts_zeros_and_empty_groups():
    z = torch.ones(1, 1, 3, 128)
    z[0, 0, 2, :4] = torch.tensor([0., 4., 0., 0.])
    dense = torch.zeros(3, 128, dtype=torch.bool)
    dense[1] = True
    dense[2, :2] = True
    stats = _activity(z, dense)
    assert stats["count"].tolist() == [[[128, 128, 125]]]
    assert stats["dense_count"].tolist() == [[[0, 128, 1]]]
    assert stats["sparse_count"].tolist() == [[[128, 0, 124]]]
    torch.testing.assert_close(stats["dense_mean"], torch.tensor([[[float("nan"), 1., 2.]]]), equal_nan=True)
    torch.testing.assert_close(stats["sparse_mean"], torch.tensor([[[1., float("nan"), 124 / 126]]]), equal_nan=True)


def test_seed_heads_paths_and_gap(tiny_neox, ids):
    ad = make_adapter(tiny_neox, 1)
    gen = torch.Generator().manual_seed(7)
    weights, dense = {}, {}
    with precision.measurement_mode():
        x, logp, _, _ = native_batch(tiny_neox, ad, ids)
        for name in ("A1", "A2", "A2dense", "A4r1", "A4r2", "A4r4", "A4r8"):
            rank = int(name[-1]) if name.startswith("A4r") else 0
            spec = ArmSpec(name=name, dense_rank=rank, static_bias=bool(rank))
            arm = QKNeurons(ad.geometry, spec)
            for p in arm.parameters():
                p.normal_(0, 0.25, generator=gen)
            weights[name] = arm.eval().fold()
            if name in ("A2", "A2dense"):
                dense[name] = {s: torch.rand(arm.side(s).enc_b.shape, generator=gen) < 0.3 for s in ("q", "k")}
        result = seed_batch(ad, x, logp, weights, dense)
        for name, arm in weights.items():
            for s in ("q", "k"):
                side = arm.side(s)
                if side.dp_A is not None:
                    # Explicit per-head maps. The randomly sampled static bias must have no effect.
                    ref = torch.stack([(x @ a.T @ b.T).norm(dim=-1) for a, b in zip(side.dp_A, side.dp_B)], dim=-1)
                    torch.testing.assert_close(result[f"{name}_{s}_norm"], ref)
                else:
                    fired = side.acts(x) > 0
                    torch.testing.assert_close(result[f"{name}_{s}_count"].long(), fired.sum(-1))
                    if name in dense:
                        expected = (fired & dense[name][s]).sum(-1)
                        torch.testing.assert_close(result[f"{name}_{s}_dense_count"].long(), expected)
        ka = {a: measure.pattern_kl64(logp, weights[a].attend(ad, x)["logp"]) for a in ("A1", "A2")}
    torch.testing.assert_close(result["ka_gap"], (ka["A1"] - ka["A2"]).transpose(1, 2).float())
