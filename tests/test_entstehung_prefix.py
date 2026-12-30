"""End-to-end checks on a real, small GPT-NeoX with random weights."""

import torch
import pytest

from dauerfeuer.adapters import make_adapter
from dauerfeuer.entstehung_prefix import MODES, controls, mask, prefix
from dauerfeuer.entstehung_proxy import induction, prefix_match


@pytest.fixture
def model():
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

    torch.manual_seed(14)
    config = GPTNeoXConfig(hidden_size=32, num_attention_heads=4, num_hidden_layers=4,
                           intermediate_size=64, vocab_size=101, max_position_embeddings=64,
                           rotary_pct=.5, use_parallel_residual=True, attn_implementation="sdpa")
    return GPTNeoXForCausalLM(config).eval().requires_grad_(False)


def test_all_reproduces_ordinary_forward(model):
    ids = torch.tensor([[7, 1, 4, 8, 1], [2, 9, 3, 2, 1]])
    ref = make_adapter(model, 3).capture_x(model, ids)
    torch.testing.assert_close(prefix(model, ids, "all", layer=3), ref, atol=0, rtol=0)


def test_self_is_same_token_independent_of_prefix_and_position(model):
    ids = torch.tensor([[1, 7, 5, 7, 6], [7, 9, 2, 3, 7]])
    x = prefix(model, ids, "self", layer=3)[ids == 7]
    torch.testing.assert_close(x, x[0].expand_as(x), atol=1e-6, rtol=0)
    y = prefix(model, ids, layer=3)[ids == 7]
    assert not torch.allclose(y, y[0].expand_as(y))


@pytest.mark.parametrize("mode", MODES)
def test_masks_match_direct_restricted_softmax(model, mode):
    ids = torch.tensor([[2, 5, 7, 9, 5]])
    x = model.gpt_neox.embed_in(ids)
    for i in range(3):
        ad, block = make_adapter(model, i), model.gpt_neox.layers[i]
        z = block.input_layernorm(x)
        scores = ad.attend_native(z)["scores"]
        allowed = torch.zeros(5, 5, dtype=torch.bool)
        for t in range(5):
            keys = {"all": range(t+1), "no_zero": range(min(1, t), t+1),
                    "self": [t], "zero_self": [0, t]}[mode]
            allowed[t, keys] = True
        p = scores.masked_fill(~allowed, -torch.inf).softmax(-1)
        x = block.mlp(block.post_attention_layernorm(x)) + ad.mix(p, ad.native_v(z)) + x
    torch.testing.assert_close(prefix(model, ids, mode, layer=3), model.gpt_neox.layers[3].input_layernorm(x))


def test_head_means_at_value_mixture_and_matched_draws(model):
    ids = torch.tensor([[7, 1, 4, 8, 1], [2, 9, 3, 2, 1]])
    sums = torch.zeros(3, 4, 8, dtype=torch.float64)
    clean = prefix(model, ids, totals=sums, layer=3)
    means = (sums / ids.numel()).float()
    x = prefix(model, ids, selected={2: [0, 2]}, means=means, layer=3)
    assert not torch.allclose(clean, x)
    torch.testing.assert_close(prefix(model, ids, layer=3), clean)
    assert not controls([[10, 2]], 4)
    groups = controls([[1, 0], [1, 3], [2, 3], [11, 0]], 4)
    assert len(groups) == 21
    for name, g in groups.items():
        if name != "induction":
            assert g[1] == [1, 2] and len(g[2]) == 1 and 3 not in g[2]


def test_diagonal_is_the_successor_not_the_previous_match(model):
    pattern = torch.eye(8).roll(-3, 1)[None, None]
    assert prefix_match(pattern, 4).item() == 1
    assert prefix_match(pattern.roll(-1, -1), 4).item() == 0
    assert induction(model, 101, length=8, repeats=2).shape == (4, 4)
    with pytest.raises(ValueError):
        mask("unknown", 8, "cpu")
