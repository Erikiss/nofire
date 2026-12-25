"""Characterisation of the native model: which heads are positional, which are content heads?

The brief: "Choose the layer after a short characterisation run on the native model that
measures, for every head, how much of the variance of its centred attention logits the
relative distance alone explains.  The layer should contain positional and content heads."

Nothing in this module touches a trained arm.  For every layer and head of the frozen model
it measures, on held-out documents,

* how much of the variance of the centred attention scores a model "one mean per relative
  distance ``t - s``" explains (2-fold cross-validated over documents, :class:`DistanceR2`);
* summaries of the attention pattern (weight on the sink / previous token / own token,
  entropy, strong links);
* the static (mean-field) decomposition: raw queries and keys are split into their mean over
  all tokens and the rest, which splits the score map into four blocks.  This is the native
  analogue of a static bias vector in ``q`` and ``k``.

:func:`choose_layer` applies the layer rule that was fixed before the characterisation was run.

Score maps are ``[B, H, T, T]`` with the query position on axis 2; they exist for one layer
and one document at a time only (16 heads x 1,024 x 1,024 float32 = 64 MB per map), and every
statistic is accumulated in float64.  The forward passes stop right after the attention of the
deepest layer that is characterised: later blocks and the LM head (whose logits alone would be
1.6 GB for 8 documents of 1,024 tokens) are never run.
"""

from __future__ import annotations

import contextlib
import functools
import gc
import time
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import torch
import torch.nn as nn

from . import measure
from .adapters import AttentionAdapter, StopForward, load_model, make_adapter
from .config import ExperimentCfg
from .session import Session, open_session
from .utils import as_float, atomic_save_npz, log, provenance, read_json, sha256_file, write_json

# Layer rule (fixed before the characterisation was run; see ``choose_layer``).
POSITIONAL_MIN_R2 = 0.50  # head class "positional": r2_dist >= this
CONTENT_MAX_R2 = 0.10  # head class "content": r2_dist <= this
MIN_LAYER_SCORE = 2  # below this score for every candidate layer the quartile fallback applies

# Same tolerance as the default of ``AttentionAdapter.self_check``.
ADAPTER_CHECK_RTOL = 2e-4

# Static decomposition: query part x key part ("m" = mean over all tokens, "c" = the rest).
STATIC_BLOCKS = ("mm", "mc", "cm", "cc")
# Attention KL when a mean is subtracted from the raw queries / keys ("none" = control, exactly 0).
STATIC_REMOVALS = ("none", "q", "k", "both")

FOLD_RULE = "document index parity (even -> fold 0, odd -> fold 1)"

# Query heads per call of ``measure.pattern_kl64``: its float64 intermediates are six times the
# size of a float32 map, so the attention KL is computed for a few heads at a time.
KL_HEAD_CHUNK = 4


@contextlib.contextmanager
def exact_matmul() -> Iterator[None]:
    """Switch TF32 products off for the duration of a measurement (no effect on CPU)."""
    old = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old


# ---------------------------------------------------------------------------- distance model
@functools.lru_cache(maxsize=8)
def _admissible_entries(seq_len: int, key_min: int, query_min: int, device: torch.device
                        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Index tensors of the admissible entries of a ``[T, T]`` map (key ``key_min <= s <= t`` at a
    query ``t >= query_min``), built once per argument tuple and shared by every
    :class:`DistanceR2` with these arguments (read-only; about 9.5 MB at ``T = 1,024``):
    ``mask`` ``[T, T]`` bool, flat indices ``adm`` ``[n]`` and distances ``adm_dist`` ``[n]`` of the
    admissible entries, admissible entries per distance ``count_dist`` ``[T]`` and per query
    position at the sink key ``count_sink`` ``[T]`` (both float64; the latter is zero unless
    ``key_min == 0``)."""
    T = seq_len
    idx = torch.arange(T, device=device)
    mask = (idx[None, :] <= idx[:, None]) & (idx[None, :] >= key_min) & (idx[:, None] >= query_min)
    adm = mask.reshape(-1).nonzero().squeeze(1)
    adm_dist = (idx[:, None] - idx[None, :]).reshape(-1)[adm]
    f64 = {"dtype": torch.float64, "device": device}
    count_dist = torch.zeros(T, **f64).index_add_(0, adm_dist, torch.ones(len(adm), **f64))
    count_sink = ((idx >= query_min) if key_min == 0 else torch.zeros_like(idx, dtype=torch.bool)).double()
    return mask, adm, adm_dist, count_dist, count_sink


class DistanceR2:
    """Sufficient statistics of the model "a centred score depends only on the distance ``t - s``".

    Admissible entries of a score map ``[T, T]``: key ``s`` with ``key_min <= s <= t`` at a
    query ``t >= query_min``.  :meth:`update` centres the scores of every query over its
    admissible keys (``measure.centered(scores, key_min)``) and accumulates, per fold of
    documents (two folds) and per head, in float64

    * ``sum_dist[fold, h, d]``  sum of the centred scores over the admissible entries with
      ``t - s == d``;
    * ``sum_sq[fold, h]``       sum of the squared centred scores over all admissible entries;
    * ``sum_sink[fold, h, t]``  sum over documents of the centred score of the sink key
      ``s = 0`` at query ``t`` (only when ``key_min == 0``).

    All documents have the same length, so the number of admissible entries at a distance is
    ``n_docs[fold] * count_dist[d]``.  The maps themselves are never stored; the index tensors
    of the admissible entries (``mask``, ``count_dist``, ``count_sink``, ...) are shared by all
    instances with the same ``seq_len``, ``key_min``, ``query_min`` and device and must not be
    modified.
    """

    def __init__(self, n_heads: int, seq_len: int, key_min: int, query_min: int,
                 device: torch.device | str | None = None) -> None:
        if key_min not in (0, 1):
            raise ValueError(f"key_min must be 0 (all keys) or 1 (without the sink), got {key_min}")
        if not 0 <= query_min < seq_len:
            raise ValueError(f"query_min={query_min} must lie in [0, seq_len={seq_len})")
        self.n_heads, self.seq_len, self.key_min, self.query_min = n_heads, seq_len, key_min, query_min
        T = seq_len
        dev = torch.device("cpu") if device is None else torch.device(device)
        # flat indices of the admissible entries and their distances t - s (shared, read-only)
        self.mask, self._adm, self._adm_dist, self.count_dist, self.count_sink = _admissible_entries(
            T, key_min, query_min, dev)
        f64 = {"dtype": torch.float64, "device": dev}
        self.sum_dist = torch.zeros(2, n_heads, T, **f64)
        self.sum_sq = torch.zeros(2, n_heads, **f64)
        self.sum_sink = torch.zeros(2, n_heads, T, **f64)
        self.n_docs = torch.zeros(2, **f64)

    def centre(self, scores: torch.Tensor) -> torch.Tensor:
        """Centred scores ``[B, H, T, T]``, zero outside the admissible entries (no accumulation)."""
        expect = (self.n_heads, self.seq_len, self.seq_len)
        if scores.dim() != 4 or tuple(scores.shape[1:]) != expect:
            raise ValueError(f"scores must be [B, {expect[0]}, {expect[1]}, {expect[2]}], got {tuple(scores.shape)}")
        c, _ = measure.centered(scores, key_min=self.key_min)
        if self.query_min > 0:
            c[..., : self.query_min, :] = 0
        return c

    @torch.no_grad()
    def update(self, scores: torch.Tensor, fold: int | Sequence[int]) -> torch.Tensor:
        """Add the documents ``scores`` ``[B, H, T, T]`` (uncentred); ``fold`` is 0 or 1 for the
        whole batch or one value per document.  Returns the centred maps (see :meth:`centre`)."""
        c = self.centre(scores)
        B = c.shape[0]
        folds = [int(fold)] * B if isinstance(fold, int) else [int(f) for f in fold]
        if len(folds) != B or any(f not in (0, 1) for f in folds):
            raise ValueError(f"fold must be 0/1 for each of the {B} documents, got {folds}")
        flat = c.reshape(B, self.n_heads, self.seq_len * self.seq_len)
        for b, f in enumerate(folds):
            vals = flat[b].index_select(1, self._adm).double()  # [H, n_admissible]
            self.sum_dist[f].index_add_(1, self._adm_dist, vals)
            self.sum_sq[f] += vals.square_().sum(1)
            if self.key_min == 0:
                self.sum_sink[f, :, self.query_min:] += c[b, :, self.query_min:, 0].double()
            self.n_docs[f] += 1
        return c

    def _cv_r2(self, cells: list[tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor:
        """2-fold cross-validated R2 of a model with one mean per cell.

        ``cells``: pairs (sums ``[2, H, K]``, entries per document ``[K]``) of disjoint groups
        of cells that together cover the admissible entries.  For fold F with the other fold
        O: ``mean_O(c) = sums[O, c] / n[O, c]`` (0 for a cell without entries) and
        ``SSE_F = sum_sq[F] - 2 sum_c mean_O(c) sums[F, c] + sum_c mean_O(c)^2 n[F, c]``;
        ``R2 = 1 - (SSE_0 + SSE_1) / (sum_sq[0] + sum_sq[1])``: the total sum of squares is
        taken around zero because the maps are centred.  NaN if a fold holds no document or
        the map is identically zero."""
        sst = self.sum_sq.sum(0)
        if bool((self.n_docs == 0).any()):
            return torch.full_like(sst, float("nan")).cpu()
        sse = sst.clone()
        for sums, per_doc in cells:
            for f in (0, 1):
                n_f, n_o = per_doc * self.n_docs[f], per_doc * self.n_docs[1 - f]
                mean_o = torch.where(n_o > 0, sums[1 - f] / n_o.clamp_min(1.0), torch.zeros_like(sums[f]))
                sse += (mean_o * (mean_o * n_f - 2.0 * sums[f])).sum(-1)
        return torch.where(sst > 0, 1.0 - sse / sst.clamp_min(1e-300), torch.full_like(sst, float("nan"))).cpu()

    def r2(self) -> torch.Tensor:
        """R2 ``[H]`` (float64, CPU) of the distance-only model: one mean per distance."""
        return self._cv_r2([(self.sum_dist, self.count_dist)])

    def r2_sink(self) -> torch.Tensor:
        """R2 ``[H]`` of "distance profile for the keys ``s >= 1`` plus one mean per query
        position for the sink key ``s = 0``" (needs ``key_min == 0``).  The sink entry of query
        ``t`` lies at distance ``t``, so the profile of the other keys is ``sum_dist - sum_sink``."""
        if self.key_min != 0:
            raise ValueError("the sink model needs maps that include key 0 (key_min == 0)")
        return self._cv_r2([(self.sum_dist - self.sum_sink, self.count_dist - self.count_sink),
                            (self.sum_sink, self.count_sink)])

    def profile(self) -> torch.Tensor:
        """Mean centred score per distance ``[H, T]`` (float64, CPU), pooled over both folds;
        NaN at distances without an admissible entry."""
        n = self.count_dist * self.n_docs.sum()
        mean = self.sum_dist.sum(0) / n.clamp_min(1.0)
        return torch.where(n > 0, mean, torch.full_like(mean, float("nan"))).cpu()


# ---------------------------------------------------------------------------- attention arithmetic
def attention_maps(adapter: AttentionAdapter, q_raw: torch.Tensor, k_raw: torch.Tensor
                   ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """``(scores, logp, q_denom, k_denom)`` for raw queries / keys ``[B, T, H, d_head]``.

    The same arithmetic as ``AttentionAdapter.attend`` (frozen normalisation and rotation,
    scaled dot product, causal log-softmax) without the value mix, which nothing here reads."""
    q_t, q_den = adapter.post("q", q_raw)
    k_t, k_den = adapter.post("k", k_raw)
    scores = adapter.scores(q_t, k_t)
    return scores, adapter.log_pattern(scores), q_den, k_den


def _check_adapter(adapter: AttentionAdapter, x: torch.Tensor, library_out: torch.Tensor) -> float:
    """Known-answer check of one layer on real inputs: the adapter's attention output must
    equal the library's (relative error as in ``AttentionAdapter.self_check``), and
    :func:`attention_maps` must reproduce the adapter's own scores."""
    att = adapter.attend_native(x)
    layer = adapter.geometry.layer
    err = float((att["out"] - library_out).abs().max() / library_out.abs().mean().clamp_min(1e-12))
    if not err < ADAPTER_CHECK_RTOL:
        raise AssertionError(f"layer {layer}: adapter attention output differs from the library "
                             f"(relative error {err:.3e}, tolerance {ADAPTER_CHECK_RTOL})")
    scores = attention_maps(adapter, adapter.native_q(x), adapter.native_k(x))[0]
    gap = float((scores - att["scores"]).abs().max())
    if not gap <= 1e-6 * max(1.0, float(att["scores"].abs().max())):
        raise AssertionError(f"layer {layer}: attention_maps differs from AttentionAdapter.attend (max gap {gap:.3e})")
    return err


@torch.no_grad()
def _capture_layers(model: nn.Module, adapters: dict[int, AttentionAdapter], ids: torch.Tensor,
                    with_outputs: bool = False) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """One unmodified float32 forward pass, stopped (``StopForward``) right after the attention
    of the deepest layer in ``adapters``: later blocks and the LM head are not run.  Returns the
    attention input ``x`` ``[B, T, d_model]`` of every layer in ``adapters`` and, with
    ``with_outputs``, the library's attention output of the FIRST document ``[1, T, d_model]``
    (own storage) of every layer."""
    xs: dict[int, torch.Tensor] = {}
    outs: dict[int, torch.Tensor] = {}
    deepest = max(adapters)
    handles = []
    for layer, adapter in adapters.items():
        def pre_hook(_mod, args, kwargs, layer=layer, adapter=adapter):
            xs[layer] = adapter._hook_input(args, kwargs).float()
            if layer == deepest and not with_outputs:
                raise StopForward

        handles.append(adapter.attn.register_forward_pre_hook(pre_hook, with_kwargs=True))
        if with_outputs:
            def post_hook(_mod, _args, _kwargs, output, layer=layer):
                out = output[0] if isinstance(output, tuple) else output
                outs[layer] = out[:1].to(torch.float32, copy=True)
                if layer == deepest:
                    raise StopForward

            handles.append(adapter.attn.register_forward_hook(post_hook, with_kwargs=True))
    try:
        model(input_ids=ids, use_cache=False)
    except StopForward:
        pass
    finally:
        for handle in handles:
            handle.remove()
    missing = [layer for layer in adapters if layer not in xs or (with_outputs and layer not in outs)]
    if missing:
        raise RuntimeError(f"the forward pass did not reach the attention of layers {missing}")
    return xs, outs


# ---------------------------------------------------------------------------- per-layer accumulators
class _LayerStats:
    """All accumulators of one layer (every query head)."""

    def __init__(self, adapter: AttentionAdapter, seq_len: int, min_query_pos: int, link_min_weight: float) -> None:
        g, dev = adapter.geometry, adapter.device
        H = g.n_q_heads
        self.adapter, self.seq_len = adapter, seq_len
        self.min_query_pos, self.link_min_weight = min_query_pos, link_min_weight
        f64 = {"dtype": torch.float64, "device": dev}
        self.q_sum = torch.zeros(g.n_q_heads, g.d_head, **f64)
        self.k_sum = torch.zeros(g.n_k_heads, g.d_head, **f64)
        self.n_mean_tokens = 0
        self.q_mean: torch.Tensor | None = None
        self.k_mean: torch.Tensor | None = None
        self.primary = DistanceR2(H, seq_len, key_min=1, query_min=min_query_pos, device=dev)
        self.all_keys = DistanceR2(H, seq_len, key_min=0, query_min=1, device=dev)
        self.block_mm = DistanceR2(H, seq_len, key_min=1, query_min=min_query_pos, device=dev)
        self.attn_sink = torch.zeros(H, **f64)
        self.attn_prev = torch.zeros(H, **f64)
        self.attn_self = torch.zeros(H, **f64)
        self.entropy = torch.zeros(H, **f64)
        self.n_links = torch.zeros(H, dtype=torch.int64, device=dev)
        self.n_links_dist1 = torch.zeros(H, dtype=torch.int64, device=dev)
        self.block_cov = {name: torch.zeros(H, **f64) for name in STATIC_BLOCKS}
        self.kl = {name: torch.zeros(H, **f64) for name in STATIC_REMOVALS}
        self.n_docs = 0

    @torch.no_grad()
    def add_means(self, x: torch.Tensor) -> None:
        """First pass: sums of the raw native queries / keys over all tokens of ``x`` ``[B, T, d_model]``."""
        self.q_sum += self.adapter.native_q(x).sum((0, 1), dtype=torch.float64)
        self.k_sum += self.adapter.native_k(x).sum((0, 1), dtype=torch.float64)
        self.n_mean_tokens += x.shape[0] * x.shape[1]

    def finish_means(self) -> None:
        self.q_mean = (self.q_sum / self.n_mean_tokens).float()
        self.k_mean = (self.k_sum / self.n_mean_tokens).float()

    @torch.no_grad()
    def add_documents(self, x: torch.Tensor, folds: Sequence[int]) -> None:
        """Second pass: everything that needs the score maps of the documents ``x`` ``[B, T, d_model]``."""
        if self.q_mean is None or self.k_mean is None:
            raise RuntimeError("add_documents needs the token means of the first pass (finish_means)")
        ad, mq, T = self.adapter, self.min_query_pos, self.seq_len
        if x.shape[1] != T:
            raise ValueError(f"expected documents of {T} tokens, got {x.shape[1]}")
        f64 = torch.float64
        q, k = ad.native_q(x), ad.native_k(x)
        scores, logp, q_den, k_den = attention_maps(ad, q, k)

        # attention pattern at the queries t >= min_query_pos
        self.attn_sink += logp[:, :, mq:, 0].exp().sum((0, 2), dtype=f64)
        self.attn_prev += torch.diagonal(logp, offset=-1, dim1=-2, dim2=-1)[:, :, mq - 1:].exp().sum((0, 2), dtype=f64)
        self.attn_self += torch.diagonal(logp, dim1=-2, dim2=-1)[:, :, mq:].exp().sum((0, 2), dtype=f64)
        rows = logp[:, :, mq:, :]
        p = rows.exp()
        self.entropy -= torch.where(p > 0, p * rows, torch.zeros_like(p)).sum((0, 2, 3), dtype=f64)
        del rows, p
        links = measure.strong_links(logp, self.link_min_weight, mq, True)
        H = self.n_links.shape[0]
        self.n_links += torch.bincount(links[:, 1], minlength=H)
        self.n_links_dist1 += torch.bincount(links[(links[:, 2] - links[:, 3]) == 1, 1], minlength=H)

        # distance model of the centred scores
        self.all_keys.update(scores, folds)
        c_full = self.primary.update(scores, folds)
        del scores

        # static decomposition at the denominators of this forward pass
        q_parts = {"m": ad.post("q", self.q_mean.expand_as(q), denom=q_den)[0],
                   "c": ad.post("q", q - self.q_mean, denom=q_den)[0]}
        k_parts = {"m": ad.post("k", self.k_mean.expand_as(k), denom=k_den)[0],
                   "c": ad.post("k", k - self.k_mean, denom=k_den)[0]}
        for name in STATIC_BLOCKS:
            block = ad.scores(q_parts[name[0]], k_parts[name[1]])
            c_block = self.block_mm.update(block, folds) if name == "mm" else self.primary.centre(block)
            self.block_cov[name] += (c_block * c_full).sum((0, 2, 3), dtype=f64)
            del block, c_block
        del c_full, q_parts, k_parts

        # attention KL when a mean is removed (real attention, re-normalised)
        zero_q, zero_k = torch.zeros_like(self.q_mean), torch.zeros_like(self.k_mean)
        removed = {"none": (zero_q, zero_k), "q": (self.q_mean, zero_k),
                   "k": (zero_q, self.k_mean), "both": (self.q_mean, self.k_mean)}
        for name in STATIC_REMOVALS:
            dq, dk = removed[name]
            logp_removed = attention_maps(ad, q - dq, k - dk)[1]
            for h in range(0, logp.shape[1], KL_HEAD_CHUNK):
                heads = slice(h, h + KL_HEAD_CHUNK)
                self.kl[name][heads] += measure.pattern_kl64(logp[:, heads], logp_removed[:, heads]).sum((0, 2))
            del logp_removed
        self.n_docs += x.shape[0]

    def result(self) -> tuple[dict[str, list], np.ndarray]:
        """Per-head metrics (lists over the query heads) and the distance profile ``[H, T]``."""
        T, mq = self.seq_len, self.min_query_pos
        n_query = self.n_docs * (T - mq)  # query positions t >= min_query_pos of all documents
        n_token = self.n_docs * T  # all token positions of all documents
        nan = float("nan")
        sst = self.primary.sum_sq.sum(0)
        share = {name: torch.where(sst > 0, cov / sst.clamp_min(1e-300), torch.full_like(sst, nan))
                 for name, cov in self.block_cov.items()}
        n_links = self.n_links.double()
        row = {
            "r2_dist": self.primary.r2(),
            "r2_dist_all": self.all_keys.r2(),
            "r2_dist_sink": self.all_keys.r2_sink(),
            "attn_sink": self.attn_sink / n_query,
            "attn_prev": self.attn_prev / n_query,
            "attn_self": self.attn_self / n_query,
            "attn_entropy": self.entropy / n_query,
            "n_links": self.n_links,
            "links_per_1k": 1000.0 * n_links / n_token,
            "links_dist1_share": torch.where(n_links > 0, self.n_links_dist1 / n_links.clamp_min(1.0),
                                             torch.full_like(n_links, nan)),
            **{f"static_share_{name}": share[name] for name in STATIC_BLOCKS},
            "static_share_sum": sum(share[name] for name in STATIC_BLOCKS),
            "static_r2_dist_mm": self.block_mm.r2(),
            **{f"kl_static_{name}": self.kl[name] / n_token for name in STATIC_REMOVALS},
        }
        return {key: value.cpu().tolist() for key, value in row.items()}, self.primary.profile().float().numpy()


# ---------------------------------------------------------------------------- characterisation
@torch.no_grad()
def characterize_model(model: nn.Module, ids: torch.Tensor, layers: list[int] | None, min_query_pos: int,
                       link_min_weight: float, batch: int, device: torch.device | str) -> dict:
    """Characterise every head of the given layers of a frozen native model.

    ``ids`` ``[n_docs, T]`` token windows (at least two documents), ``layers`` 0-indexed blocks
    (``None``: all), ``batch`` documents per forward pass.  Two passes over the documents:
    the first accumulates the mean raw native query and key of every head over ALL tokens
    (``q_mean`` ``[Hq, d_head]``, ``k_mean`` ``[Hk, d_head]``), the second everything else.
    Each forward pass captures the attention input of every layer at once and stops after the
    attention of the deepest one; score maps are then built for one layer and one document at
    a time.  Memory beyond the model: the attention inputs of one batch for all given layers
    (``len(layers) * batch * T * d_model`` float32) plus the maps of one layer and document.

    Returns ``n_layers``, ``layers``, ``n_heads``, ``n_docs``, ``seq_len``, the settings,
    ``adapter_check``, ``profile`` (float32 ``[len(layers), Hq, T]``) and ``table``:
    ``{layer: {metric: [value per query head]}}`` with the metrics

    ``r2_dist``            cross-validated R2 of "one mean per distance ``t - s``" for the
                           scores centred per query over the keys ``1 <= s <= t`` (sink
                           excluded) at the queries ``t >= min_query_pos``; fold = document
                           index parity (see :class:`DistanceR2`).  Primary metric.
    ``r2_dist_all``        the same for all keys ``0 <= s <= t`` and all queries ``t >= 1``.
    ``r2_dist_sink``       all keys, queries ``t >= 1``; model: distance profile for the keys
                           ``s >= 1`` plus one mean per query position for the sink key.
    ``attn_sink``, ``attn_prev``, ``attn_self``
                           mean attention weight on key 0 / key ``t - 1`` / key ``t``, mean
                           over documents and queries ``t >= min_query_pos``.
    ``attn_entropy``       mean entropy of the pattern in nats, same queries.
    ``n_links``, ``links_per_1k``
                           strong links (weight >= ``link_min_weight`` on a key ``s >= 1`` at a
                           query ``t >= min_query_pos``) in all documents, and that count per
                           1,000 token positions (``1000 * n_links / (n_docs * T)``).
    ``links_dist1_share``  share of the strong links with ``t - s == 1`` (NaN without links).
    ``static_share_{mm,mc,cm,cc}``
                           with ``q = q_mean + q'``, ``k = k_mean + k'`` and the RMSNorm
                           denominators of the forward pass held fixed, the score map is the
                           sum of four blocks (query part x key part; ``m`` = mean, ``c`` =
                           rest).  Share of a block: ``sum(c_block * c_full) / sum(c_full^2)``
                           over documents, queries ``t >= min_query_pos`` and keys
                           ``1 <= s <= t``, all maps centred as for ``r2_dist``.
    ``static_share_sum``   sum of the four shares (1 up to float32 rounding; a check).
    ``static_r2_dist_mm``  ``r2_dist`` of the mean x mean block alone.
    ``kl_static_{none,q,k,both}``
                           KL(native pattern || pattern recomputed with ``q - q_mean`` and / or
                           ``k - k_mean``), re-normalised attention, float64, mean over
                           documents and ALL query positions.  ``none`` subtracts zero
                           vectors through the same code path and must be exactly 0.

    ``profile[i, h, d]`` is the mean centred score of the primary variant at distance ``d``
    (NaN where no admissible entry exists)."""
    if ids.dim() != 2:
        raise ValueError(f"ids must be [n_docs, T], got {tuple(ids.shape)}")
    n_docs, T = ids.shape
    if n_docs < 2:
        raise ValueError("the distance model is cross-validated over documents: at least two documents are needed")
    if not 1 <= min_query_pos < T:
        raise ValueError(f"min_query_pos={min_query_pos} must lie in [1, T={T})")
    if not 0.0 < link_min_weight <= 1.0:
        raise ValueError(f"link_min_weight={link_min_weight} must lie in (0, 1]")
    if batch < 1:
        raise ValueError(f"batch must be positive, got {batch}")
    if model.training:
        raise ValueError("the model must be frozen in eval mode (dauerfeuer.adapters.freeze)")
    device = torch.device(device)
    n_layers = make_adapter(model, 0).geometry.n_layers
    layers = list(range(n_layers)) if layers is None else [int(layer) for layer in layers]
    if not layers or len(set(layers)) != len(layers) or min(layers) < 0 or max(layers) >= n_layers:
        raise ValueError(f"layers must be distinct indices in [0, {n_layers}), got {layers}")
    adapters = {layer: make_adapter(model, layer).to(device) for layer in layers}
    stats = {layer: _LayerStats(adapters[layer], T, min_query_pos, link_min_weight) for layer in layers}
    check: dict[int, float] = {}

    with exact_matmul():
        for sl, batch_ids in measure.batches(ids, batch, device):
            first = sl.start == 0
            xs, outs = _capture_layers(model, adapters, batch_ids, with_outputs=first)
            for layer in layers:
                x = xs.pop(layer)
                if first:  # one document is enough to detect a wrong re-implementation
                    check[layer] = _check_adapter(adapters[layer], x[:1], outs.pop(layer))
                stats[layer].add_means(x)
                del x
        for layer in layers:
            stats[layer].finish_means()
        for sl, batch_ids in measure.batches(ids, batch, device):
            xs, _ = _capture_layers(model, adapters, batch_ids)
            for layer in layers:
                x = xs.pop(layer)
                for i in range(batch_ids.shape[0]):
                    stats[layer].add_documents(x[i:i + 1], [(sl.start + i) % 2])
                del x
            log(f"characterize: {sl.stop}/{n_docs} documents, {len(layers)} layers")

    table, profiles = {}, []
    for layer in layers:
        table[layer], profile = stats[layer].result()
        profiles.append(profile)
    geometry = adapters[layers[0]].geometry
    return {
        "n_layers": n_layers, "layers": layers, "n_heads": geometry.n_q_heads, "n_docs": int(n_docs),
        "seq_len": int(T), "min_query_pos": int(min_query_pos), "link_min_weight": float(link_min_weight),
        "fold_rule": FOLD_RULE,
        "adapter_check": {"rtol": ADAPTER_CHECK_RTOL, "rel_err_attn_out": [check[layer] for layer in layers]},
        "table": table,
        "profile": np.stack(profiles).astype(np.float32),
    }


# ---------------------------------------------------------------------------- layer rule
def _classify(r2: np.ndarray, positional_min: float, content_max: float) -> list[str]:
    """Head classes; a head with undefined (NaN) R2 is neither positional nor content."""
    return ["positional" if v >= positional_min else "content" if v <= content_max else "mixed" for v in r2]


def _class_counts(classes: list[str]) -> dict[str, int]:
    n_pos, n_con = classes.count("positional"), classes.count("content")
    return {"n_positional": n_pos, "n_content": n_con, "n_mixed": len(classes) - n_pos - n_con,
            "score": min(n_pos, n_con)}


def choose_layer(table: dict, n_layers: int) -> dict:
    """The layer rule, fixed before the characterisation was run.

    ``table``: ``{layer: {"r2_dist": [per head], "links_per_1k": [per head], ...}}`` as returned
    by :func:`characterize_model` (keys may be ints or strings, values may carry the NaN
    encoding of ``write_json``).

    1. candidate layers: ``n_layers // 4 <= L < 3 * n_layers // 4`` (all must be in the table);
    2. head classes by ``r2_dist``: positional ``>= 0.50``, content ``<= 0.10``, else mixed;
    3. ``score(L) = min(#positional, #content)``; the largest score wins; ties: more strong
       links per 1,000 tokens summed over the heads of the layer, then the smaller ``L``;
    4. if no candidate reaches a score of 2: classes by the quartiles of ``r2_dist`` over all
       heads of all candidate layers (positional ``>=`` the 75 % quantile, content ``<=`` the
       25 % quantile, numpy's linear interpolation), then rule 3.

    Returns the chosen ``layer``, its ``score`` and ``head_classes`` (under the classes that
    decided), ``fallback_used``, ``candidate_layers``, ``thresholds``, ``layer_scores`` (class
    counts and score of EVERY layer of the table under the fixed thresholds, with the summed
    links and whether the layer is a candidate) and ``fallback_layer_scores`` (the same counts
    for the candidates under the quartile classes; ``None`` when the fallback was not used)."""
    rows = {int(layer): row for layer, row in table.items()}
    candidates = list(range(n_layers // 4, 3 * n_layers // 4))
    if not candidates:
        raise ValueError(f"the layer rule yields no candidate layer for n_layers={n_layers}")
    missing = [layer for layer in candidates if layer not in rows]
    if missing:
        raise ValueError(f"the table lacks the candidate layers {missing}")
    r2 = {layer: np.array([as_float(v) for v in row["r2_dist"]], dtype=np.float64) for layer, row in rows.items()}
    links = {layer: float(sum(as_float(v) for v in row["links_per_1k"])) for layer, row in rows.items()}

    classes = {layer: _classify(r2[layer], POSITIONAL_MIN_R2, CONTENT_MAX_R2) for layer in rows}
    layer_scores = {layer: {**_class_counts(classes[layer]), "links_per_1k_sum": links[layer],
                            "candidate": layer in candidates} for layer in sorted(rows)}
    thresholds = {"positional_min_r2": POSITIONAL_MIN_R2, "content_max_r2": CONTENT_MAX_R2,
                  "min_score": MIN_LAYER_SCORE, "fallback_positional_min_r2": None,
                  "fallback_content_max_r2": None}
    deciding = {layer: layer_scores[layer]["score"] for layer in candidates}
    fallback_scores = None
    fallback_used = max(deciding.values()) < MIN_LAYER_SCORE
    if fallback_used:
        pooled = np.concatenate([r2[layer] for layer in candidates])
        pooled = pooled[np.isfinite(pooled)]
        if pooled.size == 0:
            raise ValueError("r2_dist is undefined for every head of the candidate layers")
        content_max, positional_min = (float(v) for v in np.quantile(pooled, [0.25, 0.75]))
        thresholds["fallback_positional_min_r2"] = positional_min
        thresholds["fallback_content_max_r2"] = content_max
        classes = {layer: _classify(r2[layer], positional_min, content_max) for layer in candidates}
        fallback_scores = {layer: _class_counts(classes[layer]) for layer in candidates}
        deciding = {layer: fallback_scores[layer]["score"] for layer in candidates}
    best = min(candidates, key=lambda layer: (-deciding[layer], -links[layer], layer))
    return {"layer": best, "score": deciding[best], "head_classes": classes[best], "fallback_used": fallback_used,
            "candidate_layers": candidates, "thresholds": thresholds, "layer_scores": layer_scores,
            "fallback_layer_scores": fallback_scores}


# ---------------------------------------------------------------------------- stages
def stale_stamp(sess: Session, stored: dict) -> list[str]:
    """Fields of ``sess.stamp()`` other than the provenance (experiment name, config hash and,
    for a session with a token pool, the content hashes of the pool) in which a stored result
    differs from this session.  A stored result stands in for a recomputation only if this
    list is empty."""
    return [key for key, value in sess.stamp().items() if key != "provenance" and stored.get(key) != value]


def _char_settings(cfg: ExperimentCfg) -> dict:
    return {"min_query_pos": cfg.eval.link_min_query_pos, "link_min_weight": cfg.eval.link_min_weight,
            "batch": cfg.eval.batch_docs}


def _char_documents(sess: Session) -> torch.Tensor:
    """The first ``cfg.eval.char_docs`` evaluation windows at offset 0 ``[char_docs, T]``; a
    ``ValueError`` if the token pool holds fewer (the number of documents is preregistered)."""
    n = sess.cfg.eval.char_docs
    ids = sess.pool.eval_windows(0, n_docs=n)
    if ids.shape[0] != n:
        raise ValueError(f"the token pool holds {ids.shape[0]} evaluation windows at offset 0, the characterisation "
                         f"needs cfg.eval.char_docs = {n}")
    return ids


def run_characterization(sess: Session, force: bool = False) -> dict:
    """Characterise all layers of the session's native model and apply the layer rule.

    Documents: the first ``cfg.eval.char_docs`` evaluation documents, window offset 0 (a
    ``ValueError`` if the token pool holds fewer).  Writes ``characterize/profile.npz``
    (``profile`` float32 ``[n_layers, Hq, T]``, ``layers``) and then ``characterize/heads.json``
    (stamp, settings, ``table`` with every metric per layer and head, ``choice`` = result of
    :func:`choose_layer`, ``profile_npz_sha256``).  ``heads.json`` marks a complete result: it is
    removed before a new ``profile.npz`` is written, so an interrupted run leaves no pair of
    files from two runs.  Existing outputs are kept unless ``force`` -- but only if they were
    computed for this session's config and token pool, with ``char_docs`` documents, and the
    ``profile.npz`` next to them is the one ``heads.json`` records (where it records one);
    otherwise a ``RuntimeError`` asks for ``force=True``."""
    out_dir = sess.paths.characterize_dir
    heads_json, profile_npz = out_dir / "heads.json", out_dir / "profile.npz"
    if heads_json.exists() and profile_npz.exists() and not force:
        old = read_json(heads_json)
        problems = [f"{key} differs" for key in stale_stamp(sess, old)]
        if old.get("n_docs") != sess.cfg.eval.char_docs:
            problems.append(f"n_docs {old.get('n_docs')} instead of char_docs {sess.cfg.eval.char_docs}")
        if old.get("profile_npz_sha256") not in (None, sha256_file(profile_npz)):
            problems.append(f"{profile_npz.name} is not the file {heads_json.name} was written with")
        if problems:
            raise RuntimeError(f"the characterisation in {heads_json} does not stand for this session "
                               f"({'; '.join(problems)}); rerun with force=True")
        return _char_summary(old, heads_json, profile_npz, skipped=True)
    if sess.model is None or sess.pool is None:
        raise ValueError("run_characterization needs a session with model and token pool")
    cfg = sess.cfg
    t0 = time.time()
    ids = _char_documents(sess)
    log(f"characterize: {ids.shape[0]} documents of {ids.shape[1]} tokens, model {cfg.model.name}")
    result = characterize_model(sess.model, ids, None, device=sess.device, **_char_settings(cfg))
    profile = result.pop("profile")
    record = {**sess.stamp(), "model": cfg.model.name, "revision": cfg.model.revision, "window_offset": 0,
              "char_docs": cfg.eval.char_docs, **result,
              "choice": choose_layer(result["table"], result["n_layers"]), "timing_s": time.time() - t0}
    heads_json.unlink(missing_ok=True)
    atomic_save_npz(profile_npz, profile=profile, layers=np.asarray(result["layers"], dtype=np.int16))
    record["profile_npz_sha256"] = sha256_file(profile_npz)
    write_json(heads_json, record)
    return _char_summary(record, heads_json, profile_npz, skipped=False)


def _char_summary(record: dict, heads_json: Path, profile_npz: Path, skipped: bool) -> dict:
    choice = record["choice"]
    return {"skipped": skipped, "heads_json": str(heads_json), "profile_npz": str(profile_npz),
            "n_docs": record["n_docs"], "n_layers": record["n_layers"], "layer": choice["layer"],
            "score": choice["score"], "fallback_used": choice["fallback_used"]}


def run_checkpoint_proxy(cfg: ExperimentCfg, out_root: str | Path, revisions: list[str],
                         device: str | None = None, force: bool = False) -> dict:
    """Characterise training checkpoints of ``cfg.model.name`` (the cheap proxy for when
    positional / static structure appears during training).

    For every revision (e.g. ``"step1000"``) the model is loaded at that revision and
    :func:`characterize_model` runs on the same documents as :func:`run_characterization`
    (pool of the experiment; a ``ValueError`` if it holds fewer than ``char_docs`` evaluation
    windows) for all layers.  ``characterize/checkpoints.json`` holds the stamp,
    the settings, ``revisions`` = ``{revision: {layer: {metric: [per head]}}}`` and
    ``revision_info`` (adapter check, provenance and seconds per revision).  The file is
    rewritten after every revision; revisions already in it are skipped unless ``force``.  A
    file of another config or token pool is never extended (``RuntimeError``, also with
    ``force``: the revisions in it would not be comparable with the new ones)."""
    revisions = list(revisions)
    if len(set(revisions)) != len(revisions):
        raise ValueError(f"revisions must be distinct, got {revisions}")
    sess = open_session(cfg, out_root, device=device, need_model=False, need_pool=True)
    path = sess.paths.characterize_dir / "checkpoints.json"
    ids = _char_documents(sess)
    header = {"model": cfg.model.name, "window_offset": 0, "char_docs": cfg.eval.char_docs,
              "n_docs": int(ids.shape[0]), "seq_len": int(ids.shape[1]), "fold_rule": FOLD_RULE,
              "min_query_pos": cfg.eval.link_min_query_pos, "link_min_weight": cfg.eval.link_min_weight}
    tables: dict[str, dict] = {}
    info: dict[str, dict] = {}
    if path.exists():
        old = read_json(path)
        stale = stale_stamp(sess, old)
        if stale:
            raise RuntimeError(f"{path} was written for another config or token pool ({', '.join(stale)} differ); "
                               "move it away to start a new file")
        tables, info = old["revisions"], old["revision_info"]
    computed, skipped = [], []
    for revision in revisions:
        if revision in tables and not force:
            skipped.append(revision)
            continue
        t0 = time.time()
        log(f"checkpoint proxy: {cfg.model.name} @ {revision}")
        model, _ = load_model(cfg.model.name, revision, sess.device)
        result = characterize_model(model, ids, None, device=sess.device, **_char_settings(cfg))
        tables[revision] = result["table"]
        info[revision] = {"n_layers": result["n_layers"], "n_heads": result["n_heads"],
                          "adapter_check": result["adapter_check"], "provenance": provenance(),
                          "timing_s": time.time() - t0}
        write_json(path, {**sess.stamp(), **header, "revisions": tables, "revision_info": info})
        computed.append(revision)
        del model, result
        gc.collect()
        if sess.device.type == "cuda":
            torch.cuda.empty_cache()
    return {"path": str(path), "computed": computed, "skipped": skipped, "revisions": sorted(tables)}
