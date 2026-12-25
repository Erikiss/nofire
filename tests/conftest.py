"""Shared fixtures: tiny randomly initialised models, so that tests need no download."""

from __future__ import annotations

import pytest
import torch


def make_tiny_gptneox(seed: int = 0, layers: int = 3, heads: int = 4, d_model: int = 64, vocab: int = 257):
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

    torch.manual_seed(seed)
    cfg = GPTNeoXConfig(
        hidden_size=d_model, num_hidden_layers=layers, num_attention_heads=heads,
        intermediate_size=2 * d_model, vocab_size=vocab, rotary_pct=0.25, rotary_emb_base=10000,
        max_position_embeddings=256, use_parallel_residual=True,
    )
    model = GPTNeoXForCausalLM(cfg)
    # default init is so small that attention is nearly uniform; make the QK circuit matter
    with torch.no_grad():
        for block in model.gpt_neox.layers:
            block.attention.query_key_value.weight.mul_(8.0)
            block.attention.query_key_value.bias.normal_(0.0, 0.5)
    from dauerfeuer.adapters import freeze

    return freeze(model)


def make_tiny_qwen3(seed: int = 0, layers: int = 3, heads: int = 4, kv_heads: int = 2, d_model: int = 64,
                    head_dim: int = 16, vocab: int = 257):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen3Config(
        hidden_size=d_model, num_hidden_layers=layers, num_attention_heads=heads,
        num_key_value_heads=kv_heads, head_dim=head_dim, intermediate_size=2 * d_model,
        vocab_size=vocab, max_position_embeddings=256,
    )
    model = Qwen3ForCausalLM(cfg)
    with torch.no_grad():
        for block in model.model.layers:
            block.self_attn.q_norm.weight.uniform_(1.0, 3.0)
            block.self_attn.k_norm.weight.uniform_(1.0, 3.0)
    from dauerfeuer.adapters import freeze

    return freeze(model)


@pytest.fixture(scope="session")
def tiny_neox():
    return make_tiny_gptneox()


@pytest.fixture(scope="session")
def tiny_qwen():
    return make_tiny_qwen3()


@pytest.fixture()
def ids():
    g = torch.Generator().manual_seed(123)
    return torch.randint(0, 257, (3, 48), generator=g)
