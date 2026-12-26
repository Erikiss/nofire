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
        # rotary tables: ONE (cos, sin) pair per (dtype, device), of the most positions asked for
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
    def _build_rope_tables(self, T: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        """cos and sin ``[T, rotary_dims]`` of positions ``0..T-1``: angles ``p * inv_freq`` in
        float32, cos and sin in float32, then converted to ``dtype`` on the adapter's device."""
        g = self.geometry
        rot = g.rotary_dims
        inv_freq = 1.0 / (g.rope_base ** (torch.arange(0, rot, 2, dtype=torch.float32) / rot))
        pos = torch.arange(T, dtype=torch.float32)
        freqs = pos[:, None] * inv_freq[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)  # [T, rot]
        return emb.cos().to(self.device, dtype), emb.sin().to(self.device, dtype)

    def rope_tables(self, T: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        """cos and sin ``[T, rotary_dims]`` of positions ``0..T-1`` (views; do not write to them).

        The adapter keeps ONE table per (dtype, device) and returns its first ``T`` rows; a
        request for more positions than it holds replaces it by a table of ``T`` positions.
        Row ``p`` does not depend on the length of the table (the angle of position ``p``,
        its cos and its sin are computed element by element), so the rows are the very numbers
        that a table of exactly ``T`` positions holds."""
        key = (dtype, str(self.device))
        held = self._rope_cache.get(key)
        if held is None or held[0].shape[0] < T:
            held = self._rope_cache[key] = self._build_rope_tables(T, dtype)
        cos, sin = held
        return cos[:T], sin[:T]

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
    def self_check(self, model: nn.Module, input_ids: torch.Tensor, rtol: float = 2e-4,
                   kl_tol: float = 1e-6) -> dict[str, float]:
        """Known-answer test of the adapter itself.  Judged (each must pass):

        1. ``rel_err_attn_out``: our attention block with native queries/keys reproduces the
           library's attention output: max |ours - library| / mean |library| < ``rtol``;
        2. ``rel_err_hook``: the hook is transparent: hooking the library's OWN captured output
           back in leaves the logits unchanged, max |logits - native| / mean |native| < ``rtol``
           (bit-identical on a deterministic backend);
        3. ``kl_native_vs_rehooked``: with our output hooked in, the next-token distribution is
           unchanged: KL(native || rehooked) in float64, mean over positions, < ``kl_tol``.

        Reported, not judged: ``rel_err_logits``, the max relative deviation of the logits in
        part 3, and as its yardstick ``rel_err_logits_noise`` and ``kl_noise``, the same numbers
        when the library's output plus Gaussian noise with the RMS of the difference of part 1
        is hooked in.  The layers after the replaced one amplify rounding-sized differences: on
        Pythia-410m (layers 6, 8, 12, 17; two evaluation documents) an attention-output
        difference of 6e-6 (relative) moves the logits by 5e-3 to 7e-3 of their mean magnitude
        at a KL of about 6e-9, and noise of the same RMS moves them just as much.  The relative
        logit deviation measures the model's sensitivity, not the adapter, so it is no
        criterion.  Raises ``AssertionError`` if a judged part fails."""
        native = self.capture_native(model, input_ids)
        hf_out, logits = native["hf_out"], native["logits"]
        diff = self.attend_native(native["x"])["out"] - hf_out
        err_out = float(diff.abs().max() / hf_out.abs().mean().clamp_min(1e-12))
        lscale = logits.abs().mean().clamp_min(1e-12)
        lp_native = torch.log_softmax(logits.double(), -1)

        def run(fn: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
            with self.replaced(fn):
                return model(input_ids=input_ids, use_cache=False).logits.float()

        def kl(other: torch.Tensor) -> float:
            lp = torch.log_softmax(other.double(), -1)
            return float((lp_native.exp() * (lp_native - lp)).sum(-1).mean())

        err_hook = float((run(lambda x: hf_out.clone()) - logits).abs().max() / lscale)
        rehooked = run(lambda x: self.attend_native(x)["out"])
        gen = torch.Generator(device="cpu").manual_seed(0)
        noise = torch.randn(hf_out.shape, generator=gen, dtype=torch.float32).to(hf_out.device)
        noisy = run(lambda x: hf_out + noise * diff.pow(2).mean().sqrt())
        report = {"rel_err_attn_out": err_out, "rel_err_hook": err_hook,
                  "kl_native_vs_rehooked": kl(rehooked),
                  "rel_err_logits": float((rehooked - logits).abs().max() / lscale),
                  "rel_err_logits_noise": float((noisy - logits).abs().max() / lscale),
                  "kl_noise": kl(noisy), "rtol": rtol, "kl_tol": kl_tol}
        if not (err_out < rtol and err_hook < rtol and report["kl_native_vs_rehooked"] < kl_tol):
            raise AssertionError(f"adapter self-check failed (rtol={rtol}, kl_tol={kl_tol}): {report}")
        return report


def freeze(model: nn.Module) -> nn.Module:
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model
