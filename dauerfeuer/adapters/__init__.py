"""Model adapters: one attention layer of a frozen Hugging Face causal LM."""

from __future__ import annotations

import torch
import torch.nn as nn

from .base import AttentionAdapter, Geometry, StopForward, freeze, rotate_half
from .gptneox import GPTNeoXAdapter
from .qwen3 import Qwen3Adapter

__all__ = [
    "AttentionAdapter", "Geometry", "StopForward", "GPTNeoXAdapter", "Qwen3Adapter",
    "make_adapter", "load_model", "freeze", "rotate_half",
]


def make_adapter(model: nn.Module, layer: int) -> AttentionAdapter:
    """Adapter for 0-indexed block ``layer`` of ``model`` (weights are read as float32)."""
    kind = model.config.model_type
    if kind == "gpt_neox":
        return GPTNeoXAdapter(model, layer)
    if kind == "qwen3":
        return Qwen3Adapter(model, layer)
    raise ValueError(f"no adapter for model_type={kind!r} (supported: gpt_neox, qwen3)")


def load_model(name: str, revision: str | None = None, device: torch.device | str = "cpu"):
    """Load a frozen causal LM in float32 together with its tokenizer."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    try:
        model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=torch.float32)
    except TypeError:  # older transformers releases call the argument torch_dtype
        model = AutoModelForCausalLM.from_pretrained(name, revision=revision, torch_dtype=torch.float32)
    model = freeze(model).to(device)
    return model, tok
