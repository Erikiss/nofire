"""Offline checks of cached attribution and the shared null for the absence test."""

import json

import numpy as np
import pytest
import torch

from dauerfeuer import gegenereignis_llama as g


def _reference(model, ids, positions):
    """One ordinary unpadded prefix, no attribution helper or KV cache."""
    activations = []
    handles = [layer.mlp.down_proj.register_forward_pre_hook(
        lambda _, inputs: activations.append(inputs[0])) for layer in model.model.layers]
    try:
        x = model.model.embed_tokens(ids[None]).requires_grad_()
        scores = model(inputs_embeds=x, position_ids=positions[None],
                       attention_mask=torch.ones_like(ids[None]), use_cache=False).logits
        grads = torch.autograd.grad(scores[0, -1].log_softmax(-1).max(), activations)
    finally:
        for handle in handles:
            handle.remove()
    return torch.stack([(h[0, -1] * d[0, -1]).abs().topk(g.TOP_K).indices + i * h.shape[-1]
                        for i, (h, d) in enumerate(zip(activations, grads))]).int()


@pytest.mark.parametrize("block", [2, 6, 64])
def test_physical_rows_differ_from_rope_positions(block, monkeypatch):
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(73)
    config = LlamaConfig(vocab_size=32, hidden_size=32, num_hidden_layers=3,
                         num_attention_heads=4, num_key_value_heads=2,
                         intermediate_size=48, max_position_embeddings=64)
    model = LlamaForCausalLM(config).eval().requires_grad_(False)
    monkeypatch.setitem(g.SETTINGS, "block_rows", block)
    ids = torch.tensor([[1, 2, 0, 8, 7, 4], [2, 3, 3, 8, 3, 9], [2, 1, 0, 9, 4, 6]])
    pos = torch.tensor([[0, 1, 0, 3, 4, 5], [0, 1, 2, 3, 4, 5], [0, 1, 0, 2, 3, 4]])
    mask = ids.ne(0)
    rows = torch.tensor([[1, 2, 3], [0, 2, 3], [1, 2, 3]])
    with torch.no_grad():
        kv = model.model(ids[:, :2], use_cache=True).past_key_values
        with g.capture(model) as first:
            clean = model.model(ids[:, 2:], attention_mask=mask, position_ids=pos[:, 2:],
                                past_key_values=kv, use_cache=True)
        observed = g.attribute(model, first, clean.past_key_values, pos[:, 2:], rows=rows, mask=mask)
    for i in range(len(ids)):
        for j, row in enumerate(rows[i]):
            keep = mask[i] & (torch.arange(ids.shape[1]) <= row + 2)
            expected = _reference(model, ids[i, keep], pos[i, keep])
            torch.testing.assert_close(observed[i, j], expected)


def _groups():
    w = g.D_MLP
    return g.Communities([
        dict(id="A", gamma=256, members=[0, 1]),
        dict(id="B", gamma=256, members=[0, 16*w + 1]),  # mean = 8
        dict(id="C", gamma=256, members=[2*w + 1, 28*w + 2]),  # mean = 15
        dict(id="D", gamma=64, members=[0, 5]),
        dict(id="E", gamma=256, members=[1]),
    ])


def _rows(n):
    return (g.D_MLP * np.arange(g.N_LAYERS)[:, None] +
            np.broadcast_to(np.arange(5), (n, g.N_LAYERS, 5))).astype(np.int32)


def test_activity_uses_overlapping_full_members_and_mean_depth():
    groups = _groups()
    top = _rows(2)
    top[1, 0, 0] = 5
    result = groups.activity(torch.from_numpy(top)[None])
    assert groups.ids == ["A", "B", "C"]
    assert result["all"].tolist() == [[[True, True, True], [False, False, True]]]
    assert result["early"].tolist() == [[[True], [False]]]
    assert result["late"].tolist() == [[[True], [True]]]


def test_trades_preserve_both_degrees_without_duplicates():
    source = torch.arange(35).reshape(7, 5) % 13
    source[1] = source[0]
    rows = source.clone()
    g._trade(rows, torch.Generator().manual_seed(2))
    assert torch.equal(rows.flatten().sort().values, source.flatten().sort().values)
    assert torch.all(rows.sort().values.diff(dim=1) > 0)
    assert not torch.equal(source.sort().values, rows.sort().values)


def test_strict_presence_retallied_on_paired_draws():
    counts = torch.tensor([[[3, 2], [0, 1]], [[2, 2], [1, 0]], [[1, 1], [0, 1]]])
    weights = torch.tensor([[1, 1], [2, 0], [0, 2]], dtype=torch.float64)
    np.testing.assert_array_equal(g._shares(counts, weights), [.5, .5, 0.])
    ratio = g._ratio(np.array([.5, .5, .5]), np.ones(3))
    assert (ratio["V11"], ratio["V12"]) == ("bestätigt", "widerlegt")
    ratio = g._ratio(np.array([.9, .9, .9]), np.ones(3))
    assert (ratio["V11"], ratio["V12"]) == ("widerlegt", "bestätigt")
    ratio = g._ratio(np.ones(3), np.array([1., 0., 1.]))
    assert ratio["V11"] == ratio["V12"] == "offen"
    assert ratio["ci95"] is None


def test_absence_same_draw_per_layer_and_zone(monkeypatch):
    calls = []
    original = g._trade

    def trade(rows, rng):
        calls.append(len(rows))
        return original(rows, rng)

    monkeypatch.setattr(g, "_trade", trade)
    groups = _groups()
    tops = [_rows(4), _rows(6)]
    mass = [np.array([0., .001, .01, .1]), np.full(6, .002)]
    result = g.absence(groups, tops, mass, [x == 0. for x in mass], device="cpu")
    assert result["zones"]["free"]["positions"] == result["zones"]["random"]["positions"] == 2
    assert result["zones"]["random"]["documents"] == 1
    assert result["zones"]["rest"]["positions"] == 8
    assert result["ratio"]["value"] is None
    assert result["ratio"]["V11"] == result["ratio"]["V12"] == "offen"
    assert result["favorite_p"] == {"count": 1, "rate": .1}
    assert len(calls) == 3 * g.REPLICATES * len(groups.layers)
    assert g.REPLICATES == g.SWEEPS == 20
    json.dumps(result, allow_nan=False)


def test_absence_rejects_invalid_layer():
    rows = _rows(1)
    rows[0, 0, 0] = g.D_MLP
    with pytest.raises(ValueError, match="correct layer"):
        g.absence(_groups(), [rows], [np.array([.9])], device="cpu")
