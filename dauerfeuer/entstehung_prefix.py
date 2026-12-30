"""Prefix-only attention interventions for parallel-residual GPT-NeoX."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch

from .entstehung_io import LAYER

MODES = ("all", "no_zero", "zero_self", "self")


def mask(mode, length, device):
    """Additive masks, applied to the scores before the softmax in every head.

    At query zero the only causal key remains available in all conditions.
    Otherwise 'no_zero' would have an all-masked row.
    """
    t = torch.arange(length, device=device)
    q, k = t[:, None], t[None, :]
    if mode == "all":
        return None  # SDPA supplies the standard causal mask.
    if mode == "no_zero":
        allowed = (k <= q) & ((k > 0) | (q == 0))
    elif mode == "zero_self":
        allowed = (k == q) | (k == 0)
    elif mode == "self":
        allowed = k == q
    else:
        raise ValueError(mode)
    return torch.zeros_like(allowed, dtype=torch.float32).masked_fill_(~allowed, -torch.inf)[None, None]


def controls(heads, width, seed=1314):
    """Twenty draws. Preserve counts *per layer*, excluding every induction head."""
    by_layer = defaultdict(list)
    for layer, head in heads:
        if 0 <= layer < LAYER:
            by_layer[int(layer)].append(int(head))
    if not by_layer:
        return {}
    rng = np.random.default_rng(seed)
    result = {"induction": dict(by_layer)}
    for i in range(20):
        other = {}
        for layer, selected in by_layer.items():
            pool = sorted(set(range(width)) - set(selected))
            if len(pool) < len(selected):
                raise ValueError("Insufficient non-induction heads in the same layer")
            other[layer] = sorted(rng.choice(pool, len(selected), replace=False).tolist())
        result[f"control_{i:02d}"] = other
    return result


def layer_step(layer, residual, pos, rotary, attention_mask=None):
    # Transformers 4 returns a tuple, Transformers 5 may return the tensor.
    out = layer(residual, attention_mask=attention_mask, position_ids=pos,
                position_embeddings=rotary, use_cache=False)
    return out[0] if isinstance(out, tuple) else out


def positions(body, residual):
    pos = torch.arange(residual.shape[1], device=residual.device)[None]
    return pos, body.rotary_emb(residual, pos)


def prefix(model, ids, mode="all", *, selected=None, means=None, totals=None, layer=LAYER):
    """Return normalized layer input. This residual is never passed to later layers.

    A single head's output is its value mixture, before concatenation and W_O.
    Replacing this by the mean commutes with its linear projection. The shared
    output bias remains untouched. Collection and ablation use separate passes.
    """
    body, width = model.gpt_neox, model.config.num_attention_heads
    if model.training or model.config._attn_implementation != "sdpa":
        raise ValueError("Use frozen GPT-NeoX with SDPA")
    if selected and (mode != "all" or means is None or totals is not None):
        raise ValueError("Head ablations need clean means and ordinary causal attention")
    residual = body.embed_in(ids)
    pos, rotary = positions(body, residual)
    additive = mask(mode, ids.shape[1], ids.device)
    for i, block in enumerate(body.layers[:layer]):
        def intercept(mod, args):
            mix = args[0].unflatten(-1, (width, -1))
            if totals is not None:
                totals[i] += mix.sum((0, 1), dtype=torch.float64)
                return None
            heads = selected[i]
            changed = mix.clone()
            changed[:, :, heads] = means[i, heads]
            return (changed.flatten(-2),)

        handle = None
        if totals is not None or (selected and i in selected):
            handle = block.attention.dense.register_forward_pre_hook(intercept)
        try:
            residual = layer_step(block, residual, pos, rotary, additive)
        finally:
            if handle:
                handle.remove()
    return body.layers[layer].input_layernorm(residual)
