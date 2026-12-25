"""Shared measurement numerics.  Every stage that reports a KL uses these functions.

Rules (from the brief's controls):

* the model runs in float32 for every measurement (no autocast);
* KL divergences are computed in float64 from logits via ``log_softmax``;
* all quantities are in nats.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterator

import numpy as np
import torch
import torch.nn as nn

from .adapters.base import AttentionAdapter
from .utils import atomic_save_npz


# ---------------------------------------------------------------------------- next-token side
def logp64(logits: torch.Tensor) -> torch.Tensor:
    return torch.log_softmax(logits.double(), dim=-1)


def kl_from_logits(logits_p: torch.Tensor, logits_q: torch.Tensor) -> torch.Tensor:
    """KL(p || q) per position (float64), for logits ``[..., V]``."""
    lp, lq = logp64(logits_p), logp64(logits_q)
    return (lp.exp() * (lp - lq)).sum(-1)


def entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    lp = logp64(logits)
    return -(lp.exp() * lp).sum(-1)


def surprisal_and_prior_entropy(logits: torch.Tensor, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per token position ``t``: surprisal of the token at ``t`` given the tokens before it
    and the entropy of the prediction made for position ``t`` ("prior entropy").

    ``logits`` ``[B, T, V]`` of the native model on ``ids`` ``[B, T]``.  Position 0 has no
    prediction and is NaN.  Both outputs are float64 ``[B, T]``."""
    lp = logp64(logits[:, :-1])
    surprisal = -lp.gather(-1, ids[:, 1:, None]).squeeze(-1)
    entropy = -(lp.exp() * lp).sum(-1)
    nan = torch.full((ids.shape[0], 1), float("nan"), dtype=torch.float64, device=logits.device)
    return torch.cat((nan, surprisal), 1), torch.cat((nan, entropy), 1)


def ce_from_logits(logits: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """Cross-entropy of the next token, ``[B, T-1]`` float64."""
    lp = logp64(logits[:, :-1])
    return -lp.gather(-1, ids[:, 1:, None]).squeeze(-1)


# ---------------------------------------------------------------------------- attention side
def pattern_kl64(logp_native: torch.Tensor, logp: torch.Tensor) -> torch.Tensor:
    """KL(native pattern || other pattern) per query, ``[B, H, T]`` float64.

    Inputs are causal log-patterns (float32, ``-inf`` at masked keys) as returned by
    ``AttentionAdapter.attend``; they are re-normalised in float64."""
    a = torch.log_softmax(logp_native.double(), dim=-1)
    b = torch.log_softmax(logp.double(), dim=-1)
    p = a.exp()
    diff = torch.where(p > 0, a - b, torch.zeros_like(a))
    return (p * diff).sum(-1)


def centered(scores: torch.Tensor, key_min: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Centre attention scores ``[..., T, T]`` per query over the admissible keys.

    Admissible: ``key_min <= s <= t``.  Returns ``(centred, mask)``; ``centred`` is zero
    outside the mask.  Queries with no admissible key (``t < key_min``) are all zero."""
    T = scores.shape[-1]
    idx = torch.arange(T, device=scores.device)
    mask = (idx[None, :] <= idx[:, None]) & (idx[None, :] >= key_min)
    m = mask.to(scores.dtype)
    cnt = m.sum(-1, keepdim=True).clamp_min(1.0)
    mean = (scores * m).sum(-1, keepdim=True) / cnt
    return (scores - mean) * m, mask


# ---------------------------------------------------------------------------- model passes
@torch.no_grad()
def native_pass(model: nn.Module, adapter: AttentionAdapter, ids: torch.Tensor) -> dict[str, torch.Tensor]:
    """One unmodified float32 forward pass.

    Returns ``x`` (layer input), ``logits``, ``v`` (native values) and the native attention
    of the layer as computed by the adapter (``scores``, ``logp``, ``out``, ...)."""
    rec = adapter.capture_native(model, ids)
    x = rec["x"]
    v = adapter.native_v(x)
    att = adapter.attend(x, adapter.native_q(x), adapter.native_k(x), v=v)
    return {"x": x, "logits": rec["logits"], "v": v, **att}


@torch.no_grad()
def logits_with(model: nn.Module, adapter: AttentionAdapter, ids: torch.Tensor,
                out_fn: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
    """Float32 logits when the layer's attention output is ``out_fn(x)``."""
    with adapter.replaced(out_fn):
        return model(input_ids=ids, use_cache=False).logits.float()


def batches(ids: torch.Tensor, batch: int, device: torch.device) -> Iterator[tuple[slice, torch.Tensor]]:
    for i in range(0, ids.shape[0], batch):
        sl = slice(i, min(i + batch, ids.shape[0]))
        yield sl, ids[sl].to(device)


def strata_index(T: int, edges: list[int]) -> np.ndarray:
    """Position stratum of every position: ``[0, e0) -> 0, [e0, e1) -> 1, ...``."""
    return np.searchsorted(np.asarray(edges), np.arange(T), side="right")


# ---------------------------------------------------------------------------- layer-input statistics
@torch.no_grad()
def compute_xstats(model: nn.Module, adapter: AttentionAdapter, ids: torch.Tensor, batch: int = 8
                   ) -> dict[str, np.ndarray]:
    """Mean and covariance of the layer input ``x`` over all tokens of ``ids`` (float64).

    The frozen prefix does not depend on seed or arm, so these are computed once per
    experiment on the held-out stream and shared by the regressions and comparisons."""
    dev = adapter.device
    d = adapter.geometry.d_model
    s1 = torch.zeros(d, dtype=torch.float64, device=dev)
    s2 = torch.zeros(d, d, dtype=torch.float64, device=dev)
    n = 0
    for _, b in batches(ids, batch, dev):
        x = adapter.capture_x(model, b).double().reshape(-1, d)
        s1 += x.sum(0)
        s2 += x.T @ x
        n += x.shape[0]
    mean = s1 / n
    cov = s2 / n - torch.outer(mean, mean)
    return {"mean": mean.cpu().numpy(), "cov": cov.cpu().numpy(), "n": np.asarray(n)}


def load_or_compute_xstats(path: str | Path, model: nn.Module, adapter: AttentionAdapter,
                           ids: torch.Tensor, batch: int = 8) -> dict[str, np.ndarray]:
    path = Path(path)
    if path.exists():
        with np.load(path) as f:
            return {k: f[k] for k in f.files}
    stats = compute_xstats(model, adapter, ids, batch)
    atomic_save_npz(path, **stats)
    return stats


# ---------------------------------------------------------------------------- strong links
@torch.no_grad()
def strong_links(logp_native: torch.Tensor, min_weight: float, min_query_pos: int, exclude_key0: bool
                 ) -> torch.Tensor:
    """Indices ``[L, 4]`` = (batch, head, query t, key s) of all strong attention links:
    the native head puts at least ``min_weight`` of its attention on key ``s`` at a query
    position ``t >= min_query_pos``; with ``exclude_key0`` the sink position 0 is excluded."""
    hit = logp_native >= float(np.log(min_weight))
    hit[:, :, :min_query_pos, :] = False
    if exclude_key0:
        hit[:, :, :, 0] = False
    return hit.nonzero(as_tuple=False)
