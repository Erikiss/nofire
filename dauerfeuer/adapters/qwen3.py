"""Adapter for Qwen3 models.

Facts this relies on (checked by ``AttentionAdapter.self_check`` at run time):
* separate ``q_proj`` / ``k_proj`` / ``v_proj`` Linears without bias, grouped-query attention
  (query head ``h`` uses key/value head ``h // (n_q_heads / n_k_heads)``);
* queries and keys pass through a per-head RMSNorm (``q_norm`` / ``k_norm``, weight over the
  head dimension, shared by all heads) BEFORE the rotary embedding;
* rotary embeddings act on all head dimensions; scores are scaled by ``d_head ** -0.5``.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .base import AttentionAdapter, Geometry


class Qwen3Adapter(AttentionAdapter):
    def __init__(self, model: nn.Module, layer: int) -> None:
        super().__init__()
        cfg = model.config
        layers = model.model.layers
        block = layers[layer]
        self.attn = block.self_attn
        a = self.attn
        Hq = cfg.num_attention_heads
        Hk = cfg.num_key_value_heads
        d_model = cfg.hidden_size
        d = int(a.head_dim)
        if Hq % Hk != 0:
            raise ValueError("query heads must be a multiple of key/value heads")
        rep = Hq // Hk
        rp = getattr(cfg, "rope_parameters", None)
        base = float(rp["rope_theta"]) if rp else float(cfg.rope_theta)

        def split(lin: nn.Linear, H: int) -> tuple[torch.Tensor, torch.Tensor]:
            W = lin.weight.detach().float().view(H, d, d_model).contiguous()
            b = (lin.bias.detach().float() if lin.bias is not None
                 else torch.zeros(H * d, device=W.device)).view(H, d).contiguous()
            return W, b

        self.Wq, self.bq = split(a.q_proj, Hq)
        self.Wk, self.bk = split(a.k_proj, Hk)
        self.Wv, self.bv = split(a.v_proj, Hk)
        self.Wo = a.o_proj.weight.detach().float().contiguous()
        self.bo = (a.o_proj.bias.detach().float() if a.o_proj.bias is not None
                   else torch.zeros(d_model, device=self.Wo.device)).contiguous()
        self.q_norm_weight = a.q_norm.weight.detach().float().contiguous()
        self.k_norm_weight = a.k_norm.weight.detach().float().contiguous()
        self.qk_norm_eps = float(a.q_norm.variance_epsilon)
        if float(a.k_norm.variance_epsilon) != self.qk_norm_eps:
            raise ValueError("q_norm and k_norm use different eps; adapter assumes one value")

        self.geometry = Geometry(
            arch="qwen3",
            layer=layer,
            n_layers=len(layers),
            d_model=d_model,
            d_head=d,
            n_q_heads=Hq,
            n_k_heads=Hk,
            q_to_k=tuple(h // rep for h in range(Hq)),
            scaling=float(d) ** -0.5,
            rotary_dims=d,
            rope_base=base,
            qk_norm=True,
            native_qk_bias=a.q_proj.bias is not None,
        )
