"""Check Appendix E against an analytic, single-layer GPT-NeoX case."""

import json

import pytest
import torch

from dauerfeuer.anker_five import _controls, _gradient_scores, select_five
from dauerfeuer.anker_model import forward


def _model(depth):
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

    config = GPTNeoXConfig(hidden_size=16, num_attention_heads=2, num_hidden_layers=depth,
                           intermediate_size=96, vocab_size=101, max_position_embeddings=64,
                           rotary_pct=.5, use_parallel_residual=True, attn_implementation="sdpa")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        return GPTNeoXForCausalLM(config).eval().requires_grad_(False)


def test_rankings_and_joint_ablations_with_no_downstream_compensation():
    model = _model(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(71)
        ids = torch.randint(101, (8, 1))
        reference = torch.randint(101, (23, 12))
    selection = dict(layer=0, neuron=12, last_contributing_layer=0)
    with torch.inference_mode():
        result = select_five(model, selection, ids, reference)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    single, text = {}, {}
    x = forward(model, ids, trace=single)[:, 0].mean(0)
    y = forward(model, reference, mode="full", pos=5, trace=text)[:, 5].mean(0)
    delta = x - y
    columns = model.gpt_neox.layers[0].mlp.dense_4h_to_h.weight
    grad = delta @ columns / delta.square().sum()
    # In a single layer the gradient is exactly the projected output column.
    iso = single["acts"][0].mean(0)
    contribution = iso * grad
    direct = (iso - text["acts"][0].mean(0)) * grad
    pool = set(direct.topk(40).indices.tolist()) | set(contribution.topk(40).indices.tolist())
    assert {tuple(pair) for pair in result["candidate_pool"]} == {(0, j) for j in pool}
    order = [12] + sorted(pool - {12}, key=lambda j: -float(contribution[j]))[:4]
    assert result["neurons"] == [[0, j] for j in order]
    expected = 1 - contribution[order].cumsum(0)
    assert result["projection_left"] == pytest.approx([1., *expected.tolist()], abs=1e-6)


def test_gradient_ranking_includes_downstream_effect():
    model = _model(3)
    ids = torch.tensor([[6], [9], [11], [97]])
    trace = {}
    forward(model, ids, trace=trace)
    acts = [trace["acts"][i] for i in range(3)]
    direction = torch.linspace(-1., 1., 16)
    scores = _gradient_scores(model, ids, acts, direction, 1.)
    j = int(scores[0].abs().argmax())

    def projected(scale):
        offset = torch.zeros_like(acts[0][:, None])
        offset[:, 0, j] = scale * acts[0][:, j]
        return float((forward(model, ids, probe={0: offset})[:, 0] @ direction).mean())

    slope = (projected(.01) - projected(-.01)) / .02
    assert float(scores[0][j]) == pytest.approx(slope, abs=2e-6)


def test_random_controls_match_layers_and_exclude_pool_and_target():
    order = [(2, 0), (1, 3), (0, 6), (2, 7), (2, 8)]
    pool = [(i, j) for i in range(3) for j in range(1, 20)]
    controls = _controls(order, pool, 24)
    assert len(controls) == 10 and controls == _controls(order, pool, 24)
    for draw in controls:
        assert [i for i, _ in draw] == [2, 1, 0, 2, 2]
        pairs = set(map(tuple, draw))
        assert len(pairs) == 5 and pairs.isdisjoint(order + pool)
    with pytest.raises(ValueError, match="Not enough"):
        _controls(order, pool, 21)
