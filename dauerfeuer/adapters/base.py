"""Architecture-neutral view of ONE attention layer of a frozen Hugging Face causal LM.

Only the two maps that produce queries and keys are ever replaced.  Everything else
(value projection, output projection, per-head query/key normalisation, rotary position
embedding, the rest of the network) stays the model's own.  To be independent of
library internals the adapter

* reads the layer's weights once and re-implements the attention arithmetic itself, and
* talks to the Hugging Face model only through two hooks on the attention sub-module:
  a pre-hook that captures its input ``x`` (the normalised residual stream, i.e. exactly
  what the native query/key maps read) and a forward hook that swaps its output.

``self_check`` compares this re-implementation with the library's own forward pass and
must be run before any result is trusted (every command does so).

Tensor layout: raw queries/keys are ``[B, T, H, d_head]`` (token-major); attention
scores and patterns are ``[B, Hq, T, T]`` with the query position on axis 2.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Callable, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F


class StopForward(Exception):
    """Raised inside a pre-hook to abort the forward pass once the layer input is captured."""


@dataclass(frozen=True)
class Geometry:
    arch: str
    layer: int
    n_layers: int
    d_model: int
    d_head: int
    n_q_heads: int
    n_k_heads: int
    q_to_k: tuple[int, ...]  # key (and value) head used by each query head
    scaling: float
    rotary_dims: int  # leading head dims that are rotated (== d_head for full RoPE)
    rope_base: float
    qk_norm: bool  # per-head RMSNorm on queries and keys before RoPE (Qwen3)
    native_qk_bias: bool


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class AttentionAdapter:
    """Base class; subclasses fill in the weights and the model-specific module lookup."""

    geometry: Geometry
    attn: nn.Module  # module that receives x and returns (attn_output, ...)

    # native weights, all float32 and detached, shape [H, d_head, d_model] / [H, d_head]
    Wq: torch.Tensor
    bq: torch.Tensor
    Wk: torch.Tensor
    bk: torch.Tensor
    Wv: torch.Tensor
    bv: torch.Tensor
    # output projection [d_model, Hq * d_head] and bias [d_model]
    Wo: torch.Tensor
    bo: torch.Tensor
    # per-head-dim RMSNorm weights for queries / keys (only when geometry.qk_norm)
    q_norm_weight: torch.Tensor | None = None
    k_norm_weight: torch.Tensor | None = None
    qk_norm_eps: float = 0.0

    def __init__(self) -> None:
        self._rope_cache: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}

    # ------------------------------------------------------------------ device handling
    def to(self, device: torch.device | str) -> "AttentionAdapter":
        for name in ("Wq", "bq", "Wk", "bk", "Wv", "bv", "Wo", "bo", "q_norm_weight", "k_norm_weight"):
            t = getattr(self, name, None)
            if t is not None:
                setattr(self, name, t.to(device))
        self._rope_cache.clear()
        return self

    @property
    def device(self) -> torch.device:
        return self.Wq.device

    # ------------------------------------------------------------------ native projections
    def _proj(self, x: torch.Tensor, W: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        H, d, m = W.shape
        y = F.linear(x.to(W.dtype), W.reshape(H * d, m), b.reshape(H * d))
        return y.view(*x.shape[:-1], H, d)

    def native_q(self, x: torch.Tensor) -> torch.Tensor:
        """Raw native queries ``[B, T, Hq, d]`` (before qk-norm / RoPE, including native bias)."""
        return self._proj(x, self.Wq, self.bq)

    def native_k(self, x: torch.Tensor) -> torch.Tensor:
        return self._proj(x, self.Wk, self.bk)

    def native_v(self, x: torch.Tensor) -> torch.Tensor:
        return self._proj(x, self.Wv, self.bv)

    # ------------------------------------------------------------------ frozen post-ops
    def rope_tables(self, T: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        key = (T, dtype, str(self.device))
        if key not in self._rope_cache:
            g = self.geometry
            rot = g.rotary_dims
            inv_freq = 1.0 / (g.rope_base ** (torch.arange(0, rot, 2, dtype=torch.float32) / rot))
            pos = torch.arange(T, dtype=torch.float32)
            freqs = pos[:, None] * inv_freq[None, :]
            emb = torch.cat((freqs, freqs), dim=-1)  # [T, rot]
            self._rope_cache[key] = (emb.cos().to(self.device, dtype), emb.sin().to(self.device, dtype))
        return self._rope_cache[key]

    def rope(self, v: torch.Tensor, pos: torch.Tensor | None = None) -> torch.Tensor:
        """Rotate ``v`` of shape ``[..., T, H, d]`` (``pos is None``: positions 0..T-1) or
        ``[..., d]`` with explicit integer positions ``pos`` broadcastable to ``v.shape[:-1]``."""
        rot = self.geometry.rotary_dims
        if rot == 0:
            return v
        if pos is None:
            T = v.shape[-3]
            cos, sin = self.rope_tables(T, v.dtype)
            cos, sin = cos[:, None, :], sin[:, None, :]  # [T, 1, rot]
        else:
            T = int(pos.max().item()) + 1
            cos_t, sin_t = self.rope_tables(T, v.dtype)
            cos, sin = cos_t[pos], sin_t[pos]
        v_rot, v_pass = v[..., :rot], v[..., rot:]
        out = v_rot * cos + rotate_half(v_rot) * sin
        return torch.cat((out, v_pass), dim=-1) if v_pass.shape[-1] else out

    def _norm_denominator(self, raw: torch.Tensor) -> torch.Tensor | None:
        if not self.geometry.qk_norm:
            return None
        return torch.sqrt(raw.pow(2).mean(-1, keepdim=True) + self.qk_norm_eps)

    def post(
        self, side: str, raw: torch.Tensor, denom: torch.Tensor | None = None, pos: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Frozen operations between the raw query/key and the dot product.

        Returns ``(tilde, denom)``.  If ``denom`` is given it is used instead of the one
        implied by ``raw`` -- this makes the map linear in ``raw`` (needed for the credit
        decomposition, where the forward-pass denominators are held fixed)."""
        if self.geometry.qk_norm:
            if denom is None:
                denom = self._norm_denominator(raw)
            w = self.q_norm_weight if side == "q" else self.k_norm_weight
            raw = raw / denom * w
        return self.rope(raw, pos), denom

    # ------------------------------------------------------------------ attention arithmetic
    def scores(self, q_tilde: torch.Tensor, k_tilde: torch.Tensor) -> torch.Tensor:
        """Scaled dot products ``[B, Hq, T, T]`` (no mask)."""
        g = self.geometry
        q = q_tilde.transpose(1, 2)  # [B, Hq, T, d]
        k = k_tilde.transpose(1, 2)  # [B, Hk, T, d]
        if g.n_k_heads != g.n_q_heads or tuple(range(g.n_q_heads)) != g.q_to_k:
            k = k[:, list(g.q_to_k)]
        return torch.matmul(q, k.transpose(-1, -2)) * g.scaling

    @staticmethod
    def causal_mask(T: int, device: torch.device) -> torch.Tensor:
        """Boolean ``[T, T]``, True where key position <= query position."""
        return torch.ones(T, T, dtype=torch.bool, device=device).tril()

    def log_pattern(self, scores: torch.Tensor) -> torch.Tensor:
        """Causal log-softmax; masked entries are ``-inf``."""
        T = scores.shape[-1]
        mask = self.causal_mask(T, scores.device)
        return torch.log_softmax(scores.masked_fill(~mask, float("-inf")), dim=-1)

    def mix(self, pattern: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Value-weighted attention output after the output projection, ``[B, T, d_model]``."""
        g = self.geometry
        vh = v.transpose(1, 2)  # [B, Hv, T, d]
        if vh.shape[1] != g.n_q_heads:
            vh = vh[:, list(g.q_to_k)]
        heads = torch.matmul(pattern, vh)  # [B, Hq, T, d]
        B, H, T, d = heads.shape
        flat = heads.transpose(1, 2).reshape(B, T, H * d)
        return F.linear(flat, self.Wo, self.bo)

    def head_outputs(self, pattern: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Per-head contribution to the attention output, ``[B, Hq, T, d_model]`` (no bias)."""
        g = self.geometry
        vh = v.transpose(1, 2)
        if vh.shape[1] != g.n_q_heads:
            vh = vh[:, list(g.q_to_k)]
        heads = torch.matmul(pattern, vh)  # [B, Hq, T, d]
        Wo = self.Wo.view(g.d_model, g.n_q_heads, g.d_head)  # [d_model, Hq, d]
        return torch.einsum("bhtd,mhd->bhtm", heads, Wo)

    def attend(self, x: torch.Tensor, q_raw: torch.Tensor, k_raw: torch.Tensor,
               v: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Full attention block for given raw queries/keys; values and output map are native.

        ``v`` (optional) are precomputed native values ``native_v(x)``, to avoid recomputing
        them when several replacements are evaluated on the same input."""
        q_t, q_den = self.post("q", q_raw)
        k_t, k_den = self.post("k", k_raw)
        scores = self.scores(q_t, k_t)
        logp = self.log_pattern(scores)
        out = self.mix(logp.exp(), self.native_v(x) if v is None else v)
        return {"scores": scores, "logp": logp, "out": out, "q_tilde": q_t, "k_tilde": k_t,
                "q_denom": q_den, "k_denom": k_den}

    def attend_native(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.attend(x, self.native_q(x), self.native_k(x))

    # ------------------------------------------------------------------ hooks on the HF model
    @staticmethod
    def _hook_input(args: tuple, kwargs: dict) -> torch.Tensor:
        return args[0] if args else kwargs["hidden_states"]

    def capture_x(self, model: nn.Module, input_ids: torch.Tensor, autocast_dtype: torch.dtype | None = None
                  ) -> torch.Tensor:
        """Run the frozen network up to this layer and return its attention input (float32)."""
        holder: dict[str, torch.Tensor] = {}

        def pre_hook(_mod, args, kwargs):
            holder["x"] = self._hook_input(args, kwargs)
            raise StopForward

        handle = self.attn.register_forward_pre_hook(pre_hook, with_kwargs=True)
        try:
            with torch.no_grad(), self._autocast(input_ids.device, autocast_dtype):
                try:
                    model(input_ids=input_ids, use_cache=False)
                except StopForward:
                    pass
        finally:
            handle.remove()
        return holder["x"].float()

    @staticmethod
    def _autocast(device: torch.device, dtype: torch.dtype | None):
        if dtype is None or dtype == torch.float32:
            return contextlib.nullcontext()
        return torch.autocast(device_type=device.type, dtype=dtype)

    @contextlib.contextmanager
    def replaced(self, fn: Callable[[torch.Tensor], torch.Tensor],
                 record: dict | None = None) -> Iterator[None]:
        """While active, the layer's attention output is ``fn(x)`` instead of the native one.

        ``record`` (optional dict) receives ``x`` and the native output of each call."""
        holder: dict[str, torch.Tensor] = {}

        def pre_hook(_mod, args, kwargs):
            holder["x"] = self._hook_input(args, kwargs)

        def post_hook(_mod, _args, _kwargs, output):
            native_out = output[0] if isinstance(output, tuple) else output
            new = fn(holder["x"].float()).to(native_out.dtype)
            if record is not None:
                record["x"] = holder["x"]
                record["native_out"] = native_out
            if isinstance(output, tuple):
                return (new,) + tuple(output[1:])
            return new

        h1 = self.attn.register_forward_pre_hook(pre_hook, with_kwargs=True)
        h2 = self.attn.register_forward_hook(post_hook, with_kwargs=True)
        try:
            yield
        finally:
            h1.remove()
            h2.remove()

    @torch.no_grad()
    def capture_native(self, model: nn.Module, input_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        """One unmodified forward pass; returns logits, layer input ``x`` and the library's own
        attention output."""
        record: dict[str, torch.Tensor] = {}

        def pre_hook(_mod, args, kwargs):
            record["x"] = self._hook_input(args, kwargs).float()

        def post_hook(_mod, _args, _kwargs, output):
            record["hf_out"] = (output[0] if isinstance(output, tuple) else output).float()

        h1 = self.attn.register_forward_pre_hook(pre_hook, with_kwargs=True)
        h2 = self.attn.register_forward_hook(post_hook, with_kwargs=True)
        try:
            logits = model(input_ids=input_ids, use_cache=False).logits
        finally:
            h1.remove()
            h2.remove()
        record["logits"] = logits.float()
        return record

    @torch.no_grad()
    def self_check(self, model: nn.Module, input_ids: torch.Tensor, rtol: float = 2e-4) -> dict[str, float]:
        """Known-answer test of the adapter itself.

        1. our attention block with native queries/keys == the library's attention output;
        2. hooking that output back in leaves the logits unchanged.
        Raises ``AssertionError`` if either relative error exceeds ``rtol``."""
        native = self.capture_native(model, input_ids)
        ours = self.attend_native(native["x"])
        scale = native["hf_out"].abs().mean().clamp_min(1e-12)
        err_out = float((ours["out"] - native["hf_out"]).abs().max() / scale)
        with self.replaced(lambda x: self.attend_native(x)["out"]):
            logits2 = model(input_ids=input_ids, use_cache=False).logits.float()
        lscale = native["logits"].abs().mean().clamp_min(1e-12)
        err_logits = float((logits2 - native["logits"]).abs().max() / lscale)
        lp1 = torch.log_softmax(native["logits"].double(), -1)
        lp2 = torch.log_softmax(logits2.double(), -1)
        kl = float((lp1.exp() * (lp1 - lp2)).sum(-1).mean())
        report = {"rel_err_attn_out": err_out, "rel_err_logits": err_logits, "kl_native_vs_rehooked": kl}
        if not (err_out < rtol and err_logits < rtol):
            raise AssertionError(f"adapter self-check failed (rtol={rtol}): {report}")
        return report


def freeze(model: nn.Module) -> nn.Module:
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model
