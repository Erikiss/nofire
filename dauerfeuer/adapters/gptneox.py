"""Adapter for GPT-NeoX models (Pythia).

Facts this relies on (checked by ``AttentionAdapter.self_check`` at run time):
* ``attention.query_key_value`` is one fused Linear whose output is laid out per head as
  ``[Q (d_head) | K (d_head) | V (d_head)]``, with a bias;
* rotary embeddings act on the first ``int(d_head * rotary_pct)`` dimensions of each head,
  pairing dimension ``i`` with ``i + rot/2``; the remaining dimensions are position-free;
* scores are scaled by ``d_head ** -0.5``; there is no key sharing.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .base import AttentionAdapter, Geometry


def _rope_params(config) -> tuple[float, float]:
    """(base, partial_rotary_factor) for both the current and the legacy config layout."""
    rp = getattr(config, "rope_parameters", None)
    if rp:
        return float(rp["rope_theta"]), float(rp.get("partial_rotary_factor", 1.0))
    return float(config.rotary_emb_base), float(config.rotary_pct)


class GPTNeoXAdapter(AttentionAdapter):
    def __init__(self, model: nn.Module, layer: int) -> None:
        super().__init__()
        cfg = model.config
        layers = model.gpt_neox.layers
        block = layers[layer]
        self.attn = block.attention
        H = cfg.num_attention_heads
        d_model = cfg.hidden_size
        d = d_model // H
        base, pct = _rope_params(cfg)

        qkv = self.attn.query_key_value
        W = qkv.weight.detach().float().view(H, 3 * d, d_model)
        has_bias = qkv.bias is not None
        b = (qkv.bias.detach().float() if has_bias else torch.zeros(3 * d_model, device=W.device)).view(H, 3 * d)
        self.Wq, self.Wk, self.Wv = (W[:, i * d:(i + 1) * d].contiguous() for i in range(3))
        self.bq, self.bk, self.bv = (b[:, i * d:(i + 1) * d].contiguous() for i in range(3))
        dense = self.attn.dense
        self.Wo = dense.weight.detach().float().contiguous()
        self.bo = (dense.bias.detach().float() if dense.bias is not None
                   else torch.zeros(d_model, device=W.device)).contiguous()

        self.geometry = Geometry(
            arch="gpt_neox",
            layer=layer,
            n_layers=len(layers),
            d_model=d_model,
            d_head=d,
            n_q_heads=H,
            n_k_heads=H,
            q_to_k=tuple(range(H)),
            scaling=float(d) ** -0.5,
            rotary_dims=int(d * pct),
            rope_base=base,
            qk_norm=False,
            native_qk_bias=has_bias,
        )
