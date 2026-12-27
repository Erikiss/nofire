"""Characterisation of the native model: which heads are positional, which are content heads?

The brief: "Choose the layer after a short characterisation run on the native model that
measures, for every head, how much of the variance of its centred attention logits the
relative distance alone explains.  The layer should contain positional and content heads."

Nothing in this module touches a trained arm.  For every layer and head of the frozen model
it measures, on held-out documents,

* how much of the variance of the centred attention scores the relative distance ``t - s``
  explains: model ``f(t - s) + g(t)`` with a constant per query that the softmax ignores,
  fitted through the per-query centring and 2-fold cross-validated over documents
  (:class:`DistanceR2`; a head whose scores depend on the distance only gives 1 at any profile
  width), and the same for distance plus absolute key position (``r2_pos``) and for the
  absolute key position alone (``r2_key``);
* summaries of the attention pattern (weight on the sink / previous token / own token,
  entropy, strong links);
* the static (mean-field) decomposition: raw queries and keys are split into their mean over
  all tokens and the rest, which splits the score map into four blocks.  This is the native
  analogue of a static bias vector in ``q`` and ``k``.

:func:`choose_layer` applies the layer rule that was fixed before the characterisation was run
(``docs/praeregistrierung.md``, section 11).  :func:`run_characterization` also writes the
sufficient statistics of every distance model (``raw_stats.npz``), so the models and the rule
can be re-applied without the model (:func:`main`)::

    python -m dauerfeuer.characterize <heads.json> [<raw_stats.npz>] [--out <choice.json> [--force]]

Score maps are ``[B, H, T, T]`` with the query position on axis 2; they exist for one layer
and one document at a time only (16 heads x 1,024 x 1,024 float32 = 64 MB per map), and every
statistic is accumulated in float64.  The forward passes stop right after the attention of the
deepest layer that is characterised: later blocks and the LM head (whose logits alone would be
1.6 GB for 8 documents of 1,024 tokens) are never run.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import functools
import gc
import os
import sys
import time
from pathlib import Path
from typing import Iterator, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn

from . import measure
from .adapters import AttentionAdapter, StopForward, load_model, make_adapter
from .config import ExperimentCfg
from .precision import ieee_float32
from .session import Session, open_session
from .utils import as_float, atomic_save_npz, log, provenance, read_json, sha256_file, write_json

# Layer rule (docs/praeregistrierung.md, section 11, fixed before the characterisation was run;
# see ``choose_layer``).
POSITIONAL_MIN_R2 = 0.50  # head class "positional": r2_dist >= this
CONTENT_MAX_R2_POS = 0.10  # head class "content": r2_pos <= this (and not positional)
MIN_LAYER_SCORE = 2  # below this score for every candidate layer the quartile fallback applies
FALLBACK_QUANTILES = (0.75, 0.25)  # fallback: positional r2_dist >= Q75, content r2_pos <= Q25
LAYER_RULE = (
    "docs/praeregistrierung.md section 11: candidates n/4 <= L < 3n/4 (real-valued bounds); a head is "
    f"positional if r2_dist >= {POSITIONAL_MIN_R2:.2f}, else content if r2_pos <= {CONTENT_MAX_R2_POS:.2f}, "
    "else mixed (a NaN value meets neither condition); score(L) = min(#positional, #content); the largest "
    "score wins, ties: more strong links (n_links summed over the heads of the layer; links_per_1k summed "
    f"for a table without n_links), then the smaller L; if no candidate scores {MIN_LAYER_SCORE}: positional "
    f"r2_dist >= its {FALLBACK_QUANTILES[0]:.2f} quantile, content r2_pos <= its {FALLBACK_QUANTILES[1]:.2f} "
    "quantile, both over all heads of the candidate layers (numpy linear interpolation, NaN left out), a "
    "head in both classes is positional")
# Strong-link counts of a table row that break ties, in order of preference: ``n_links`` (integers,
# summed exactly) and, for a table without it, ``links_per_1k`` (``1000 * n_links / (n_docs * T)``,
# whose float sums can differ in the last bit for the same number of links).
LINK_METRICS = ("n_links", "links_per_1k")

# The cell models behind every R2 of a table (:class:`DistanceR2`).  Stored with every result, so
# that values of another model are recognised and not mixed with these.
DISTANCE_MODEL = (
    "scores centred per query over the admissible keys; cell models with one constant g(t) per document "
    "and query, fitted through the centring (measure.cell_gram / factor_gram, gram_pinv), 2-fold "
    "cross-validated over documents (measure.cv_r2_cells): r2_dist, r2_dist_all, static_r2_dist_mm "
    "f(t - s) + g(t); r2_pos f(t - s) + a(s) + g(t); r2_key a(s) + g(t); r2_dist_sink f(t - s) for the "
    "keys s >= 1 plus one value per query for the key s = 0, plus g(t)")
# Largest |stored - refitted| R2 that counts as "the refit reproduces the stored value": the refit
# repeats the stored computation on the same float64 sums (thread counts move it by about 1e-15),
# while the statistics of another run move it by orders of magnitude more.
REFIT_TOL = 1e-9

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
    """IEEE float32 products for the duration of a measurement (``precision.ieee_float32``): no
    TF32 on CUDA, no bfloat16 products on CPU under the float32 matmul precision "medium", no
    enclosing autocast; a setting that still allows reduced precision stops the measurement
    before it starts.  Gradient recording is left as it is.

    The library's own attention (``scaled_dot_product_attention``) runs on its MATH backend, the
    plain product-softmax-product that the switches above make exact.  On the A100 of the
    Vorstufen (docs/nachtrag.md, 27.12.2026) the adapter check of layer 13 failed (relative error
    6.3e-4 against the tolerance 2e-4); that a fused float32 kernel of the library caused it is
    an assumption.  The adapter's own arithmetic, the tolerance and everything measured are
    unchanged.  The self-check of a session (``AttentionAdapter.self_check``, its own layer only)
    does not run under this switch."""
    with ieee_float32(), _math_attention():
        yield


def _sdpa_kernel():
    """``(SDPBackend, sdpa_kernel)`` of ``torch.nn.attention`` (torch 2.3 and later), else None."""
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
    except ImportError:  # torch < 2.3
        return None
    return SDPBackend, sdpa_kernel


def _math_attention() -> contextlib.AbstractContextManager:
    """``scaled_dot_product_attention`` on its MATH backend only (``torch.nn.attention`` from
    torch 2.3 on; before that the backend switches of ``torch.backends.cuda``, as ``pyproject.toml``
    admits torch 2.2)."""
    found = _sdpa_kernel()
    if found is None:
        return torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=True, enable_mem_efficient=False)
    backend, kernel = found
    return kernel(backend.MATH)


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
    """Sufficient statistics of positional models of the centred scores, and their
    cross-validated R2.

    Admissible entries of a score map ``[T, T]``: key ``s`` with ``key_min <= s <= t`` at a
    query ``t >= query_min``.  :meth:`update` centres the scores of every query over its
    admissible keys (``measure.centered(scores, key_min)``) and accumulates, per fold of
    documents (two folds) and per head, in float64

    * ``sum_dist[fold, h, d]``  sum of the centred scores over the admissible entries with
      ``t - s == d``;
    * ``sum_key[fold, h, s]``   the same over the admissible entries with key ``s``;
    * ``sum_sq[fold, h]``       sum of the squared centred scores over all admissible entries;
    * ``sum_sink[fold, h, t]``  sum over documents of the centred score of the sink key
      ``s = 0`` at query ``t`` (only when ``key_min == 0``);
    * ``n_docs[fold]``          number of documents.

    The models are fitted through the per-query centring, so a constant per document and query
    ``g(t)``, which the softmax ignores, is part of every model (``measure.cell_gram``):

    * :meth:`r2`      ``f(t - s) + g(t)``: the relative distance alone.  A head whose scores
      depend on the distance only gives 1 at any profile width.
    * :meth:`r2_pos`  ``f(t - s) + a(s) + g(t)``: distance plus absolute key position.
    * :meth:`r2_key`  ``a(s) + g(t)``: absolute key position alone.
    * :meth:`r2_sink` (``key_min == 0``) ``f(t - s)`` for the keys ``s >= 1`` plus one value
      per query position for the sink key ``s = 0``, plus ``g(t)``.

    Cross-validation: the cell values fitted on one fold predict the other
    (``measure.cv_r2_cells``); ``R2 = 1 - (SSE_0 + SSE_1) / (SST_0 + SST_1)`` with ``SST`` the
    sum of the squared centred scores (the maps are centred, so the reference is zero).  NaN if
    a fold holds no document or the centred maps vanish.

    All documents have the same length, so every document has the same admissible entries.
    The Gram matrices of the models depend only on (``seq_len``, ``key_min``, ``query_min``):
    they are built once per process and shared, read-only (at ``T = 1,024`` about 100 MB for
    the three models of one variant).  The index tensors of the admissible entries (``mask``,
    ``count_dist``, ``count_sink``, ...) are shared by all instances with the same ``seq_len``,
    ``key_min``, ``query_min`` and device and must not be modified either.  The maps themselves
    are never stored; :meth:`raw` returns the statistics and :meth:`from_raw` rebuilds an
    accumulator from them, so every model can be refitted without another model pass.
    """

    _GRAMS: dict = {}  # (model, seq_len, key_min, query_min) -> (G, pinv(G)), read-only arrays
    RAW_FIELDS = ("sum_dist", "sum_key", "sum_sq", "sum_sink", "n_docs", "key_min", "query_min")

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
        self.sum_key = torch.zeros(2, n_heads, T, **f64)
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
            # c is zero outside the admissible entries: the sum over the queries is the per-key sum
            self.sum_key[f] += c[b].sum(-2, dtype=torch.float64)
            if self.key_min == 0:
                self.sum_sink[f, :, self.query_min:] += c[b, :, self.query_min:, 0].double()
            self.n_docs[f] += 1
        return c

    def _gram(self, model: str) -> tuple[np.ndarray, np.ndarray]:
        """Gram matrix of ``model`` per document and its pseudo-inverse (cached, read-only)."""
        key = (model, self.seq_len, self.key_min, self.query_min)
        if key not in DistanceR2._GRAMS:
            T = self.seq_len
            m = self.mask.detach().cpu().numpy()
            t = np.arange(T)[:, None].repeat(T, 1)
            s = np.arange(T)[None, :].repeat(T, 0)
            dist, keypos = (t - s).clip(0, None), s
            if model == "dist":
                G = measure.cell_gram(measure.distance_cells(m))
            elif model == "sink":
                G = measure.cell_gram(measure.sink_cells(m))
            elif model == "pos":
                G = measure.factor_gram(m, [(dist, T), (keypos, T)])
            elif model == "key":
                G = measure.factor_gram(m, [(keypos, T)])
            else:
                raise ValueError(f"unknown model {model!r}")
            Gp = measure.gram_pinv(G)
            G.setflags(write=False)
            Gp.setflags(write=False)
            DistanceR2._GRAMS[key] = (G, Gp)
        return DistanceR2._GRAMS[key]

    def _cv(self, sums: torch.Tensor, model: str) -> torch.Tensor:
        G, Gp = self._gram(model)
        return torch.from_numpy(measure.cv_r2_cells(sums, self.sum_sq, self.n_docs, G, Gp))

    def r2(self) -> torch.Tensor:
        """R2 ``[H]`` (float64, CPU) of ``f(t - s) + g(t)`` (the relative distance alone)."""
        return self._cv(self.sum_dist, "dist")

    def r2_pos(self) -> torch.Tensor:
        """R2 ``[H]`` (float64, CPU) of ``f(t - s) + a(s) + g(t)`` (distance plus absolute key position)."""
        return self._cv(torch.cat([self.sum_dist, self.sum_key], dim=-1), "pos")

    def r2_key(self) -> torch.Tensor:
        """R2 ``[H]`` (float64, CPU) of ``a(s) + g(t)`` (absolute key position alone)."""
        return self._cv(self.sum_key, "key")

    def r2_sink(self) -> torch.Tensor:
        """R2 ``[H]`` (float64, CPU) of "distance profile for the keys ``s >= 1`` plus one value
        per query position for the sink key ``s = 0``", plus ``g(t)`` (needs ``key_min == 0``).
        The sink entry of query ``t`` lies at distance ``t``, so the profile of the other keys
        is ``sum_dist - sum_sink``."""
        if self.key_min != 0:
            raise ValueError("the sink model needs maps that include key 0 (key_min == 0)")
        return self._cv(torch.cat([self.sum_dist - self.sum_sink, self.sum_sink], dim=-1), "sink")

    def profile(self) -> torch.Tensor:
        """Mean centred score per distance ``[H, T]`` (float64, CPU), pooled over both folds;
        NaN at distances without an admissible entry.  Descriptive: the centring subtracts from
        a distance profile its mean over the keys of each query, so for a broad profile this is
        the profile minus that mean, averaged (the fitted ``f`` of :meth:`r2` is not)."""
        n = self.count_dist * self.n_docs.sum()
        mean = self.sum_dist.sum(0) / n.clamp_min(1.0)
        return torch.where(n > 0, mean, torch.full_like(mean, float("nan"))).cpu()

    def raw(self) -> dict[str, np.ndarray]:
        """The sufficient statistics (float64 numpy copies, plus ``key_min`` and ``query_min``),
        enough to refit every model (:meth:`from_raw`)."""
        out = {name: getattr(self, name).detach().cpu().numpy().copy()
               for name in ("sum_dist", "sum_key", "sum_sq", "sum_sink", "n_docs")}
        return {**out, "key_min": np.int64(self.key_min), "query_min": np.int64(self.query_min)}

    @classmethod
    def from_raw(cls, raw: Mapping[str, np.ndarray], device: torch.device | str | None = None) -> DistanceR2:
        """An accumulator holding the statistics ``raw`` (as returned by :meth:`raw` or stored in
        ``raw_stats.npz``); ``n_heads`` and ``seq_len`` follow from ``sum_dist`` ``[2, H, T]``."""
        missing = [name for name in cls.RAW_FIELDS if name not in raw]
        if missing:
            raise ValueError(f"the statistics lack {missing}")
        shape = np.shape(raw["sum_dist"])
        if len(shape) != 3 or shape[0] != 2:
            raise ValueError(f"sum_dist must be [2, n_heads, seq_len], got {shape}")
        acc = cls(shape[1], shape[2], key_min=int(raw["key_min"]), query_min=int(raw["query_min"]), device=device)
        for name in ("sum_dist", "sum_key", "sum_sq", "sum_sink", "n_docs"):
            target = getattr(acc, name)
            value = np.asarray(raw[name], dtype=np.float64)
            if value.shape != tuple(target.shape):
                raise ValueError(f"{name} must have shape {tuple(target.shape)}, got {value.shape}")
            target.copy_(torch.tensor(value))
        return acc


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
    :func:`attention_maps` must reproduce the adapter's own scores.  :func:`_check_adapters`
    calls it in float64."""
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


ADAPTER_WEIGHTS = ("Wq", "bq", "Wk", "bk", "Wv", "bv", "Wo", "bo", "q_norm_weight", "k_norm_weight")


def _float64_twin(adapter: AttentionAdapter) -> AttentionAdapter:
    """A copy of ``adapter`` with its native weights in float64 and its own empty rotation
    cache; ``adapter`` itself is unchanged."""
    twin = copy.copy(adapter)
    for name in ADAPTER_WEIGHTS:
        t = getattr(twin, name, None)
        if t is not None:
            setattr(twin, name, t.double())
    twin._rope_cache = {}
    return twin


def _check_adapters(model: nn.Module, layers: list[int], ids: torch.Tensor,
                    device: torch.device | str) -> dict[int, float]:
    """:func:`_check_adapter` for every layer in ``layers`` on the one document ``ids``
    ``[1, T]``, in float64: a float64 copy of ``model`` runs the document unmodified up to the
    attention of the deepest layer, and a float64 copy of each layer's adapter recomputes that
    attention from the library's input.  In float32 the library and the adapter round
    differently, and in the deep layers of Pythia-410m that alone exceeds the tolerance (on one
    held-out document on CPU: from layer 13 on, up to 1.2e-2 at layer 22), while in float64
    the two agree to 3e-11 in every layer (docs/nachtrag.md, 27.12.2026; checks/adapterpruefung/).
    ``model`` is unchanged; the copy is freed before returning."""
    twin = copy.deepcopy(model).double()
    try:
        adapters = {layer: _float64_twin(make_adapter(twin, layer).to(device)) for layer in layers}
        xs, outs = _capture_layers(twin, adapters, ids, with_outputs=True, dtype=torch.float64)
        return {layer: _check_adapter(adapters[layer], xs[layer][:1], outs[layer]) for layer in layers}
    finally:
        del twin
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


@torch.no_grad()
def _capture_layers(model: nn.Module, adapters: dict[int, AttentionAdapter], ids: torch.Tensor,
                    with_outputs: bool = False, dtype: torch.dtype = torch.float32
                    ) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """One unmodified forward pass, stopped (``StopForward``) right after the attention of the
    deepest layer in ``adapters``: later blocks and the LM head are not run.  Returns the
    attention input ``x`` ``[B, T, d_model]`` of every layer in ``adapters`` and, with
    ``with_outputs``, the library's attention output of the FIRST document ``[1, T, d_model]``
    (own storage) of every layer, both in ``dtype``."""
    xs: dict[int, torch.Tensor] = {}
    outs: dict[int, torch.Tensor] = {}
    deepest = max(adapters)
    handles = []
    for layer, adapter in adapters.items():
        def pre_hook(_mod, args, kwargs, layer=layer, adapter=adapter):
            xs[layer] = adapter._hook_input(args, kwargs).to(dtype)
            if layer == deepest and not with_outputs:
                raise StopForward

        handles.append(adapter.attn.register_forward_pre_hook(pre_hook, with_kwargs=True))
        if with_outputs:
            def post_hook(_mod, _args, _kwargs, output, layer=layer):
                out = output[0] if isinstance(output, tuple) else output
                outs[layer] = out[:1].to(dtype, copy=True)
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
# The distance accumulators of a layer in ``raw_stats.npz`` and the table metrics each one gives
# (metric, method of :class:`DistanceR2`).
RAW_VARIANTS = {
    "primary": (("r2_dist", "r2"), ("r2_pos", "r2_pos"), ("r2_key", "r2_key")),
    "all_keys": (("r2_dist_all", "r2"), ("r2_dist_sink", "r2_sink")),
    "block_mm": (("static_r2_dist_mm", "r2"),),
}


def raw_window(variant: str, min_query_pos: int) -> tuple[int, int]:
    """``(key_min, query_min)`` of the distance accumulator ``variant`` of a layer (a key of
    :data:`RAW_VARIANTS`) in a run with ``min_query_pos``."""
    return {"primary": (1, min_query_pos), "all_keys": (0, 1), "block_mm": (1, min_query_pos)}[variant]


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
        self.primary = DistanceR2(H, seq_len, *raw_window("primary", min_query_pos), device=dev)
        self.all_keys = DistanceR2(H, seq_len, *raw_window("all_keys", min_query_pos), device=dev)
        self.block_mm = DistanceR2(H, seq_len, *raw_window("block_mm", min_query_pos), device=dev)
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
            "r2_pos": self.primary.r2_pos(),
            "r2_key": self.primary.r2_key(),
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

    def raw(self) -> dict[str, np.ndarray]:
        """Sufficient statistics of the three distance accumulators, ``{variant}_{name}`` (see
        :data:`RAW_VARIANTS` and :meth:`DistanceR2.raw`)."""
        return {f"{variant}_{name}": value for variant in RAW_VARIANTS
                for name, value in getattr(self, variant).raw().items()}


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
    (``len(layers) * batch * T * d_model`` float32) plus the maps of one layer and document;
    before the passes, once, a float64 copy of the model for the adapter check
    (:func:`_check_adapters`).

    Returns ``n_layers``, ``layers``, ``n_heads``, ``n_docs``, ``seq_len``, the settings,
    ``adapter_check``, ``profile`` (float32 ``[len(layers), Hq, T]``), ``raw_stats`` and
    ``table``: ``{layer: {metric: [value per query head]}}`` with the metrics

    ``r2_dist``            cross-validated R2 of the distance model ``f(t - s) + g(t)`` (one
                           value per distance plus a constant per document and query, which
                           the softmax ignores) for the scores centred per query over the
                           keys ``1 <= s <= t`` (sink excluded) at the queries
                           ``t >= min_query_pos``; fold = document index parity (see
                           :class:`DistanceR2`).  Primary metric: 1 for a head whose scores
                           depend on the distance only, at any profile width.
    ``r2_pos``             the same entries and folds; model ``f(t - s) + a(s) + g(t)``
                           (distance plus absolute key position).  The content class of the
                           layer rule uses it.
    ``r2_key``             the same entries and folds; model ``a(s) + g(t)`` (absolute key
                           position alone).
    ``r2_dist_all``        ``r2_dist`` for all keys ``0 <= s <= t`` and all queries ``t >= 1``.
    ``r2_dist_sink``       all keys, queries ``t >= 1``; model: distance profile for the keys
                           ``s >= 1`` plus one value per query position for the sink key, plus
                           ``g(t)``.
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
    (NaN where no admissible entry exists).

    ``raw_stats`` holds the sufficient statistics of every distance accumulator as flat arrays
    (the content of ``raw_stats.npz``): ``layers`` (int16) and ``L{layer}_{variant}_{name}`` with
    ``variant`` one of :data:`RAW_VARIANTS` (``primary``: ``r2_dist``, ``r2_pos``, ``r2_key``;
    ``all_keys``: ``r2_dist_all``, ``r2_dist_sink``; ``block_mm``: ``static_r2_dist_mm``) and
    ``name`` one of ``DistanceR2.RAW_FIELDS``; :func:`r2_from_raw_stats` refits the metrics."""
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
    with exact_matmul():
        # one document is enough to detect a wrong re-implementation
        check = _check_adapters(model, layers, ids[:1].to(device), device)
        for _sl, batch_ids in measure.batches(ids, batch, device):
            xs, _ = _capture_layers(model, adapters, batch_ids)
            for layer in layers:
                x = xs.pop(layer)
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
    raw_stats: dict[str, np.ndarray] = {"layers": np.asarray(layers, dtype=np.int16)}
    for layer in layers:
        table[layer], profile = stats[layer].result()
        profiles.append(profile)
        raw_stats.update({f"L{layer}_{key}": value for key, value in stats[layer].raw().items()})
    geometry = adapters[layers[0]].geometry
    return {
        "n_layers": n_layers, "layers": layers, "n_heads": geometry.n_q_heads, "n_docs": int(n_docs),
        "seq_len": int(T), "min_query_pos": int(min_query_pos), "link_min_weight": float(link_min_weight),
        "fold_rule": FOLD_RULE,
        "adapter_check": {"rtol": ADAPTER_CHECK_RTOL, "dtype": "float64",
                          "rel_err_attn_out": [check[layer] for layer in layers]},
        "table": table,
        "profile": np.stack(profiles).astype(np.float32),
        "raw_stats": raw_stats,
    }


# ---------------------------------------------------------------------------- layer rule
def r2_from_raw_stats(raw: Mapping[str, np.ndarray]) -> dict[int, dict[str, list[float]]]:
    """The R2 metrics of every layer in ``raw`` (the arrays of ``raw_stats.npz``), refitted from
    the sufficient statistics with the models of :class:`DistanceR2`: ``{layer: {metric: [per
    head]}}`` for the metrics of :data:`RAW_VARIANTS`."""
    if "layers" not in raw:
        raise ValueError("the statistics lack 'layers'")
    out: dict[int, dict[str, list[float]]] = {}
    for layer in np.asarray(raw["layers"]).reshape(-1).tolist():
        row: dict[str, list[float]] = {}
        for variant, metrics in RAW_VARIANTS.items():
            prefix = f"L{layer}_{variant}_"
            missing = [prefix + name for name in DistanceR2.RAW_FIELDS if prefix + name not in raw]
            if missing:
                raise ValueError(f"the statistics lack {missing}")
            acc = DistanceR2.from_raw({name: raw[prefix + name] for name in DistanceR2.RAW_FIELDS})
            for metric, method in metrics:
                row[metric] = getattr(acc, method)().tolist()
        out[int(layer)] = row
    return out


def candidate_layers(n_layers: int) -> list[int]:
    """Candidate layers of the rule: the middle half ``n/4 <= L < 3n/4`` with real-valued bounds
    (``n = 6``: 2, 3, 4; ``n = 24``: 6 to 17; ``n = 28``: 7 to 20)."""
    return [layer for layer in range(n_layers) if n_layers <= 4 * layer < 3 * n_layers]


def _classify(r2_dist: np.ndarray, r2_pos: np.ndarray, positional_min: float, content_max: float) -> list[str]:
    """Head classes: positional if ``r2_dist >= positional_min``, else content if
    ``r2_pos <= content_max``, else mixed.  A NaN value meets neither condition, so a head whose
    centred maps vanish (both values NaN) is mixed."""
    classes = []
    for dist, pos in zip(r2_dist, r2_pos, strict=True):
        if np.isfinite(dist) and dist >= positional_min:
            classes.append("positional")
        elif np.isfinite(pos) and pos <= content_max:
            classes.append("content")
        else:
            classes.append("mixed")
    return classes


def _class_counts(classes: list[str]) -> dict[str, int]:
    n_pos, n_con = classes.count("positional"), classes.count("content")
    return {"n_positional": n_pos, "n_content": n_con, "n_mixed": len(classes) - n_pos - n_con,
            "score": min(n_pos, n_con)}


def _per_head(rows: dict[int, dict], metric: str) -> dict[int, np.ndarray]:
    missing = [layer for layer, row in rows.items() if metric not in row]
    if missing:
        hint = (" (a table written before the rule used r2_pos: refit it from raw_stats.npz)"
                if metric == "r2_pos" else "")
        raise ValueError(f"the table has no {metric} for the layers {sorted(missing)}{hint}")
    return {layer: np.array([as_float(v) for v in row[metric]], dtype=np.float64) for layer, row in rows.items()}


def _link_sum(row: dict, metric: str, layer: int) -> int | float | None:
    """The strong-link counts ``metric`` (one of :data:`LINK_METRICS`) of a table row summed over
    its heads; ``None`` if the row has none.  ``n_links`` must hold whole numbers and is summed
    exactly (a Python ``int``); ``links_per_1k`` is summed as floats, NaN left out."""
    if metric not in row:
        return None
    values = [as_float(v) for v in row[metric]]
    if metric == "n_links":
        if not all(v.is_integer() for v in values):
            raise ValueError(f"n_links of layer {layer} must be whole numbers, got {row[metric]}")
        return sum(int(v) for v in values)
    return float(np.nansum(values))


def choose_layer(table: dict, n_layers: int) -> dict:
    """The layer rule of ``docs/praeregistrierung.md``, section 11 (text: :data:`LAYER_RULE`).

    ``table``: ``{layer: {"r2_dist": [per head], "r2_pos": [per head], "links_per_1k": [per
    head], ...}}`` as returned by :func:`characterize_model` (keys may be ints or strings, values
    may carry the NaN encoding of ``write_json``).

    1. candidate layers: ``n/4 <= L < 3n/4`` with real-valued bounds (:func:`candidate_layers`);
       all must be in the table;
    2. head classes: positional if ``r2_dist >= 0.50``; otherwise content if ``r2_pos <= 0.10``
       (distance and absolute key position together explain at most 10 %, so a head that looks
       at a fixed key, e.g. a second sink at key 1, is not content); otherwise mixed.  A NaN
       value meets neither condition.  ``r2_pos`` alone decides content, also for a head with
       ``r2_dist`` just above 0.10 (cross-validated, the larger model can fall slightly below
       the smaller one);
    3. ``score(L) = min(#positional, #content)``; the largest score wins; ties: more strong
       links, then the smaller ``L``.  The strong links of a layer are its ``n_links`` summed
       over the heads (exact integers); a table without ``n_links`` in every candidate row uses
       ``links_per_1k`` summed over the heads instead (the same order up to float rounding,
       because every layer sees the same documents), and one with neither skips the links;
    4. if no candidate reaches a score of 2: positional ``r2_dist >=`` its 75 % quantile,
       content ``r2_pos <=`` its 25 % quantile, both over all heads of the candidate layers
       (numpy's linear interpolation, NaN left out); a head in both classes is positional;
       then rule 3.

    Returns ``rule`` (:data:`LAYER_RULE`), the chosen ``layer``, its ``score`` and
    ``head_classes`` (under the classes that decided), ``fallback_used``, ``candidate_layers``,
    ``thresholds`` (fixed ones and, with the fallback, the quantile thresholds), ``tie_break``
    (which link counts broke ties), ``layer_scores`` (class counts and score of EVERY layer of
    the table under the fixed thresholds, with ``n_links_sum`` and ``links_per_1k_sum``, each
    ``None`` where the row lacks it, and whether the layer is a candidate),
    ``fallback_layer_scores`` (the same counts under the quantile thresholds for every layer;
    ``None`` without the fallback) and ``non_candidates_with_larger_score`` (``{layer: score}``
    for the layers outside the candidates whose score under the deciding classes is larger
    than the chosen one's; the rule reports them, it does not choose them)."""
    rows = {int(layer): row for layer, row in table.items()}
    candidates = candidate_layers(n_layers)
    if not candidates:
        raise ValueError(f"the layer rule yields no candidate layer for n_layers={n_layers}")
    missing = [layer for layer in candidates if layer not in rows]
    if missing:
        raise ValueError(f"the table lacks the candidate layers {missing}")
    foreign = sorted(layer for layer in rows if not 0 <= layer < n_layers)
    if foreign:
        raise ValueError(f"the table holds layers outside [0, {n_layers}): {foreign}")
    r2_dist, r2_pos = _per_head(rows, "r2_dist"), _per_head(rows, "r2_pos")
    unequal = sorted(layer for layer in rows if r2_dist[layer].shape != r2_pos[layer].shape)
    if unequal:
        raise ValueError(f"r2_dist and r2_pos have different numbers of heads in the layers {unequal}")
    link_sums = {metric: {layer: _link_sum(row, metric, layer) for layer, row in rows.items()}
                 for metric in LINK_METRICS}
    with_links = {metric: [layer for layer in candidates if link_sums[metric][layer] is not None]
                  for metric in LINK_METRICS}
    link_metric = next((metric for metric in LINK_METRICS if len(with_links[metric]) == len(candidates)), None)
    if link_metric is None and any(with_links.values()):
        raise ValueError("; ".join(f"{metric} is missing for the candidate layers "
                                   f"{sorted(set(candidates) - set(layers))}"
                                   for metric, layers in with_links.items() if layers))

    classes = {layer: _classify(r2_dist[layer], r2_pos[layer], POSITIONAL_MIN_R2, CONTENT_MAX_R2_POS)
               for layer in rows}
    layer_scores = {layer: {**_class_counts(classes[layer]), "n_links_sum": link_sums["n_links"][layer],
                            "links_per_1k_sum": link_sums["links_per_1k"][layer], "candidate": layer in candidates}
                    for layer in sorted(rows)}
    thresholds = {"positional_min_r2": POSITIONAL_MIN_R2, "content_max_r2_pos": CONTENT_MAX_R2_POS,
                  "min_score": MIN_LAYER_SCORE, "fallback_quantiles": list(FALLBACK_QUANTILES),
                  "fallback_positional_min_r2": None, "fallback_content_max_r2_pos": None}
    deciding = {layer: layer_scores[layer]["score"] for layer in rows}
    fallback_used = max(deciding[layer] for layer in candidates) < MIN_LAYER_SCORE
    fallback_scores = None
    if fallback_used:
        pooled = {}
        for name, values in (("r2_dist", r2_dist), ("r2_pos", r2_pos)):
            joined = np.concatenate([values[layer] for layer in candidates])
            pooled[name] = joined[np.isfinite(joined)]
            if pooled[name].size == 0:
                raise ValueError(f"{name} is undefined for every head of the candidate layers")
        positional_min = float(np.quantile(pooled["r2_dist"], FALLBACK_QUANTILES[0]))
        content_max = float(np.quantile(pooled["r2_pos"], FALLBACK_QUANTILES[1]))
        thresholds["fallback_positional_min_r2"] = positional_min
        thresholds["fallback_content_max_r2_pos"] = content_max
        classes = {layer: _classify(r2_dist[layer], r2_pos[layer], positional_min, content_max) for layer in rows}
        fallback_scores = {layer: {**_class_counts(classes[layer]), "candidate": layer in candidates}
                           for layer in sorted(rows)}
        deciding = {layer: fallback_scores[layer]["score"] for layer in rows}
    best = min(candidates, key=lambda layer: (-deciding[layer],
                                              -link_sums[link_metric][layer] if link_metric else 0, layer))
    larger_outside = {layer: deciding[layer] for layer in sorted(rows)
                      if layer not in candidates and deciding[layer] > deciding[best]}
    tie_break = {"n_links": "more strong links (n_links summed over the heads), then the smaller layer",
                 "links_per_1k": "more strong links (links_per_1k summed over the heads; the table has no n_links), "
                                 "then the smaller layer",
                 None: "the smaller layer (the table has neither n_links nor links_per_1k)"}[link_metric]
    return {"rule": LAYER_RULE, "layer": best, "score": deciding[best], "head_classes": classes[best],
            "fallback_used": fallback_used, "candidate_layers": candidates, "thresholds": thresholds,
            "tie_break": tie_break, "layer_scores": layer_scores, "fallback_layer_scores": fallback_scores,
            "non_candidates_with_larger_score": larger_outside}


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
    (``profile`` float32 ``[n_layers, Hq, T]``, ``layers``), ``characterize/raw_stats.npz`` (the
    sufficient statistics of every distance accumulator, see :func:`characterize_model`;
    :func:`r2_from_raw_stats` refits the models from them) and then ``characterize/heads.json``
    (stamp, settings, ``distance_model`` = :data:`DISTANCE_MODEL`, ``table`` with every metric
    per layer and head, ``choice`` = result of :func:`choose_layer` with the rule text, the
    thresholds used and the class counts of every layer, ``profile_npz_sha256``,
    ``raw_stats_npz_sha256``).  ``heads.json`` marks a complete result: it is removed before new
    NPZ files are written, so an interrupted run leaves no set of files from two runs.  Existing
    outputs are kept unless ``force`` -- but only if they were computed for this session's
    config and token pool, with ``char_docs`` documents, both NPZ files next to ``heads.json``
    are the ones it records, its R2 values come from the current :data:`DISTANCE_MODEL` and its
    layer choice was made under :data:`LAYER_RULE`; otherwise a ``RuntimeError`` asks for
    ``force=True``.  To refit the models and re-apply the rule to stored files without the
    model: ``python -m dauerfeuer.characterize`` (:func:`main`)."""
    out_dir = sess.paths.characterize_dir
    heads_json, profile_npz, raw_npz = out_dir / "heads.json", out_dir / "profile.npz", out_dir / "raw_stats.npz"
    if heads_json.exists() and not force:
        old = read_json(heads_json)
        problems = [f"{key} differs" for key in stale_stamp(sess, old)]
        if old.get("n_docs") != sess.cfg.eval.char_docs:
            problems.append(f"n_docs {old.get('n_docs')} instead of char_docs {sess.cfg.eval.char_docs}")
        for path, key in ((profile_npz, "profile_npz_sha256"), (raw_npz, "raw_stats_npz_sha256")):
            if not path.exists():
                problems.append(f"{path.name} is missing")
            elif key not in old:
                problems.append(f"{heads_json.name} records no {key} (written by an older version)")
            elif old[key] != sha256_file(path):
                problems.append(f"{path.name} is not the file {heads_json.name} was written with")
        if old.get("distance_model") != DISTANCE_MODEL:
            problems.append("its R2 values were not computed with the current distance model (python -m "
                            "dauerfeuer.characterize refits them from raw_stats.npz without the model)")
        if (old.get("choice") or {}).get("rule") != LAYER_RULE:
            problems.append("its layer choice was not made under the current rule (python -m "
                            "dauerfeuer.characterize re-applies the rule without the model)")
        if problems:
            raise RuntimeError(f"the characterisation in {heads_json} does not stand for this session "
                               f"({'; '.join(problems)}); rerun with force=True")
        return _char_summary(old, heads_json, profile_npz, raw_npz, skipped=True)
    if sess.model is None or sess.pool is None:
        raise ValueError("run_characterization needs a session with model and token pool")
    cfg = sess.cfg
    t0 = time.time()
    ids = _char_documents(sess)
    log(f"characterize: {ids.shape[0]} documents of {ids.shape[1]} tokens, model {cfg.model.name}")
    result = characterize_model(sess.model, ids, None, device=sess.device, **_char_settings(cfg))
    profile, raw_stats = result.pop("profile"), result.pop("raw_stats")
    record = {**sess.stamp(), "model": cfg.model.name, "revision": cfg.model.revision, "window_offset": 0,
              "char_docs": cfg.eval.char_docs, "distance_model": DISTANCE_MODEL, **result,
              "choice": choose_layer(result["table"], result["n_layers"]), "timing_s": time.time() - t0}
    heads_json.unlink(missing_ok=True)
    atomic_save_npz(profile_npz, profile=profile, layers=np.asarray(result["layers"], dtype=np.int16))
    atomic_save_npz(raw_npz, **raw_stats)
    record["profile_npz_sha256"] = sha256_file(profile_npz)
    record["raw_stats_npz_sha256"] = sha256_file(raw_npz)
    write_json(heads_json, record)
    return _char_summary(record, heads_json, profile_npz, raw_npz, skipped=False)


def _char_summary(record: dict, heads_json: Path, profile_npz: Path, raw_npz: Path, skipped: bool) -> dict:
    choice = record["choice"]
    return {"skipped": skipped, "heads_json": str(heads_json), "profile_npz": str(profile_npz),
            "raw_stats_npz": str(raw_npz), "n_docs": record["n_docs"], "n_layers": record["n_layers"],
            "layer": choice["layer"], "score": choice["score"], "fallback_used": choice["fallback_used"]}


def run_checkpoint_proxy(cfg: ExperimentCfg, out_root: str | Path, revisions: list[str],
                         device: str | None = None, force: bool = False) -> dict:
    """Characterise training checkpoints of ``cfg.model.name`` (the cheap proxy for when
    positional / static structure appears during training).

    For every revision (e.g. ``"step1000"``) the model is loaded at that revision and
    :func:`characterize_model` runs on the same documents as :func:`run_characterization`
    (pool of the experiment; a ``ValueError`` if it holds fewer than ``char_docs`` evaluation
    windows) for all layers.  ``characterize/checkpoints.json`` holds the stamp,
    the settings, ``distance_model`` (:data:`DISTANCE_MODEL`), ``revisions`` = ``{revision:
    {layer: {metric: [per head]}}}`` and ``revision_info`` (adapter check, provenance and seconds
    per revision).  The file is rewritten after every revision; revisions already in it are
    skipped unless ``force``.  A file of another config, token pool or distance model is never
    extended (``RuntimeError``, also with ``force``: the revisions in it would not be comparable
    with the new ones)."""
    revisions = list(revisions)
    if len(set(revisions)) != len(revisions):
        raise ValueError(f"revisions must be distinct, got {revisions}")
    sess = open_session(cfg, out_root, device=device, need_model=False, need_pool=True)
    path = sess.paths.characterize_dir / "checkpoints.json"
    ids = _char_documents(sess)
    header = {"model": cfg.model.name, "window_offset": 0, "char_docs": cfg.eval.char_docs,
              "n_docs": int(ids.shape[0]), "seq_len": int(ids.shape[1]), "fold_rule": FOLD_RULE,
              "min_query_pos": cfg.eval.link_min_query_pos, "link_min_weight": cfg.eval.link_min_weight,
              "distance_model": DISTANCE_MODEL}
    tables: dict[str, dict] = {}
    info: dict[str, dict] = {}
    if path.exists():
        old = read_json(path)
        stale = stale_stamp(sess, old)
        if stale:
            raise RuntimeError(f"{path} was written for another config or token pool ({', '.join(stale)} differ); "
                               "move it away to start a new file")
        if old.get("distance_model") != DISTANCE_MODEL:
            raise RuntimeError(f"the R2 values in {path} were not computed with the current distance model "
                               "(DISTANCE_MODEL; the file records "
                               f"{'none' if 'distance_model' not in old else 'another'}); move it away to start a "
                               "new file")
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


# ---------------------------------------------------------------------------- the rule without the model
def _max_gap(stored: Sequence, refitted: Sequence[float]) -> float:
    """Largest absolute difference of two per-head lists (0 where both are NaN, infinity where
    exactly one is)."""
    a = np.array([as_float(v) for v in stored], dtype=np.float64)
    b = np.asarray(refitted, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"{a.size} stored values against {b.size} refitted ones")
    if (np.isnan(a) ^ np.isnan(b)).any():
        return float("inf")
    both = ~(np.isnan(a) & np.isnan(b))
    return float(np.abs(a - b)[both].max()) if both.any() else 0.0


def _raw_stats_problems(rec: Mapping, raw: Mapping[str, np.ndarray]) -> list[str]:
    """How the statistics ``raw`` (the arrays of a ``raw_stats.npz``) contradict the run that
    ``rec`` (a ``heads.json``) describes: every distance accumulator of every layer must have the
    run's number of heads, window length and documents, and the key and query window of its
    variant (:func:`raw_window`).  Empty if nothing contradicts it."""
    lacking = [key for key in ("n_heads", "seq_len", "n_docs", "min_query_pos") if key not in rec]
    if lacking:
        return [f"the heads.json records no {', '.join(lacking)}"]
    problems = []
    for layer in np.asarray(raw.get("layers", [])).reshape(-1).tolist():
        for variant in RAW_VARIANTS:
            prefix = f"L{layer}_{variant}_"
            if any(prefix + name not in raw for name in DistanceR2.RAW_FIELDS):
                continue  # r2_from_raw_stats names the missing arrays
            found = {"(heads, window length)": tuple(np.shape(raw[prefix + "sum_dist"])[1:]),
                     "documents": float(np.sum(raw[prefix + "n_docs"])),
                     "(key_min, query_min)": (int(raw[prefix + "key_min"]), int(raw[prefix + "query_min"]))}
            want = {"(heads, window length)": (int(rec["n_heads"]), int(rec["seq_len"])),
                    "documents": float(rec["n_docs"]),
                    "(key_min, query_min)": raw_window(variant, int(rec["min_query_pos"]))}
            problems += [f"layer {layer} {variant}: {name} {found[name]} instead of {want[name]}"
                         for name in want if found[name] != want[name]]
    return problems


def rechoose_layer(heads_json: str | Path, raw_stats_npz: str | Path | None = None,
                   accept_unverified_pair: bool = False) -> dict:
    """The layer rule applied to a stored characterisation, without the model.

    ``heads_json``: a ``heads.json`` of :func:`run_characterization` (also of an earlier version
    of it); its ``table`` and ``n_layers`` are used.  With ``raw_stats_npz`` (the
    ``raw_stats.npz`` of the same run) the R2 metrics of :data:`RAW_VARIANTS` are first refitted
    from the sufficient statistics with the current models (:func:`r2_from_raw_stats`) and
    replace the stored ones.  The two files must belong together (``ValueError`` otherwise):

    * a ``heads.json`` that records ``raw_stats_npz_sha256`` accepts only that file;
    * the statistics must have the run's heads, window length, documents and key / query
      windows (:func:`_raw_stats_problems`);
    * a ``heads.json`` without that hash (written by ``checks/char_patch_v3.py``) is verified by
      the refit itself: it must reproduce every stored R2 within :data:`REFIT_TOL` (it repeats
      the stored computation on the same sums).  If it does not -- files of different runs, or
      stored values of another distance model -- only ``accept_unverified_pair=True`` lets the
      refitted values replace the stored ones, with a warning.

    A hash-verified pair whose stored values differ from the refit (a table of another distance
    model) is refitted with a warning.  Returns the two paths and SHA-256 hashes, ``refit`` (per
    metric the largest absolute difference between stored and refitted values over all layers
    and heads, ``None`` for a metric the table does not hold; ``None`` without
    ``raw_stats_npz``), ``pairing`` (how the pair was verified: ``"sha256"``, ``"refit"``,
    ``"unverified"`` when accepted on request; ``None`` without ``raw_stats_npz``),
    ``warnings`` (list of texts), ``distance_model`` (the model behind the R2 values the choice
    used: :data:`DISTANCE_MODEL` after a refit, else what ``heads.json`` records, ``None`` if
    nothing), ``stored_choice`` (layer, score, fallback and rule of the choice recorded in the
    file) and ``choice`` (:func:`choose_layer` on the -- refitted -- table)."""
    heads_json = Path(heads_json)
    rec = read_json(heads_json)
    table = {str(layer): dict(row) for layer, row in rec["table"].items()}
    refit, pairing, warnings, raw_sha = None, None, [], None
    if raw_stats_npz is not None:
        raw_sha = sha256_file(raw_stats_npz)
        recorded = rec.get("raw_stats_npz_sha256")
        if recorded is not None and recorded != raw_sha:
            raise ValueError(f"{raw_stats_npz} is not the raw_stats.npz {heads_json} was written with (that one has "
                             f"SHA-256 {recorded[:16]}..., this one {raw_sha[:16]}...)")
        with np.load(raw_stats_npz) as f:
            raw = {name: f[name] for name in f.files}
        problems = _raw_stats_problems(rec, raw)
        if problems:
            shown = "; ".join(problems[:6]) + (f"; ... ({len(problems)} in all)" if len(problems) > 6 else "")
            raise ValueError(f"{raw_stats_npz} does not hold the statistics of the run in {heads_json}: {shown}")
        fresh = r2_from_raw_stats(raw)
        if sorted(fresh) != sorted(int(layer) for layer in table):
            raise ValueError(f"{raw_stats_npz} holds the layers {sorted(fresh)}, {heads_json} the layers "
                             f"{sorted(int(layer) for layer in table)}")
        gaps: dict[str, list[float]] = {metric: [] for metrics in RAW_VARIANTS.values() for metric, _ in metrics}
        for layer, metrics in fresh.items():
            row = table[str(layer)]
            for metric, values in metrics.items():
                if metric in row:
                    gaps[metric].append(_max_gap(row[metric], values))
                row[metric] = values
        refit = {metric: (max(values) if values else None) for metric, values in gaps.items()}
        compared = {metric: gap for metric, gap in refit.items() if gap is not None}
        worst = max(compared, key=lambda metric: compared[metric]) if compared else None
        reproduced = worst is not None and compared[worst] <= REFIT_TOL
        gap_text = (f"largest |stored - refitted| {compared[worst]:.3g} in {worst}, tolerance {REFIT_TOL:g}"
                    if worst is not None else "")
        if recorded is not None:
            pairing = "sha256"
            if worst is not None and not reproduced:
                why = ("it records the current distance model, so they should be equal: check the files"
                       if rec.get("distance_model") == DISTANCE_MODEL else
                       "it records another distance model or none, so the stored values come from that model")
                warnings.append(f"the stored R2 values differ from the refit ({gap_text}); {raw_stats_npz} is the "
                                f"file {heads_json} was written with (SHA-256) and {why}; the choice uses the "
                                "refitted values")
        elif reproduced:
            pairing = "refit"
        else:
            why = (f"the refit does not reproduce the stored R2 values ({gap_text})" if worst is not None
                   else "its table holds none of the refitted R2 values")
            text = (f"nothing verifies that {raw_stats_npz} belongs to {heads_json}: the heads.json records no "
                    f"raw_stats_npz_sha256 and {why}")
            if not accept_unverified_pair:
                raise ValueError(f"{text}.  Either the files come from different runs or the stored values from "
                                 "another distance model; only in the second case pass accept_unverified_pair=True "
                                 "(--accept-unverified-pair) to replace them by the refit")
            pairing = "unverified"
            warnings.append(f"{text}; accepted on request (accept_unverified_pair), the choice uses the refitted "
                            "values")
    stored = rec.get("choice") or {}
    return {"heads_json": str(heads_json), "heads_json_sha256": sha256_file(heads_json),
            "raw_stats_npz": None if raw_stats_npz is None else str(raw_stats_npz),
            "raw_stats_npz_sha256": raw_sha, "refit": refit, "pairing": pairing, "warnings": warnings,
            "distance_model": DISTANCE_MODEL if raw_stats_npz is not None else rec.get("distance_model"),
            "stored_choice": {key: stored.get(key) for key in ("layer", "score", "fallback_used", "rule")},
            "choice": choose_layer(table, int(rec["n_layers"]))}


PAIRING_TEXT = {"sha256": "the SHA-256 of raw_stats.npz recorded in heads.json",
                "refit": f"the refit, which reproduces every stored R2 within {REFIT_TOL:g}",
                "unverified": "NOTHING (accepted on request)"}


def _choice_text(result: dict) -> str:
    choice, thr = result["choice"], result["choice"]["thresholds"]
    lines = [f"WARNING: {text}" for text in result["warnings"]]
    lines += [f"rule: {choice['rule']}",
             f"chosen layer {choice['layer']} (score {choice['score']}, fallback used: {choice['fallback_used']}); "
             f"candidates {choice['candidate_layers'][0]}..{choice['candidate_layers'][-1]}; "
             f"tie-break: {choice['tie_break']}",
             f"thresholds: positional r2_dist >= {thr['positional_min_r2']}, "
             f"content r2_pos <= {thr['content_max_r2_pos']}"
             + (f"; fallback: positional r2_dist >= {thr['fallback_positional_min_r2']:.6f}, content r2_pos <= "
                f"{thr['fallback_content_max_r2_pos']:.6f}" if choice["fallback_used"] else ""),
             f"head classes of layer {choice['layer']}: {choice['head_classes']}",
             "non-candidate layers with a larger score: "
             + (", ".join(f"{layer} ({score})" for layer, score in choice["non_candidates_with_larger_score"].items())
                or "none")]
    stored = result["stored_choice"]
    lines.append(f"choice stored in {result['heads_json']}: layer {stored['layer']} (score {stored['score']}, "
                 f"fallback used: {stored['fallback_used']}, " + ("same rule)" if stored["rule"] == choice["rule"]
                                                                  else "another or no recorded rule)"))
    if result["refit"] is not None:
        lines.append("refitted from " + str(result["raw_stats_npz"]) + "; largest |stored - refitted|: " + ", ".join(
            f"{metric} {'not stored' if gap is None else f'{gap:.3g}'}" for metric, gap in result["refit"].items()))
        lines.append(f"the two files belong together according to {PAIRING_TEXT[result['pairing']]}")
    fb = choice["fallback_layer_scores"]
    lines.append("layer  positional content mixed score  n_links_sum  links_per_1k_sum  candidate"
                 + ("   | fallback: positional content mixed score" if fb else ""))
    for layer, row in choice["layer_scores"].items():
        n_links = "-" if row["n_links_sum"] is None else str(row["n_links_sum"])
        links = "-" if row["links_per_1k_sum"] is None else f"{row['links_per_1k_sum']:.1f}"
        line = (f"{layer:5d}  {row['n_positional']:10d} {row['n_content']:7d} {row['n_mixed']:5d} {row['score']:5d}  "
                f"{n_links:>11s}  {links:>16s}  {'yes' if row['candidate'] else 'no':>9s}")
        if fb:
            f = fb[layer]
            line += f"   | {f['n_positional']:20d} {f['n_content']:7d} {f['n_mixed']:5d} {f['score']:5d}"
        lines.append(line)
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m dauerfeuer.characterize <heads.json> [<raw_stats.npz>] [--out <choice.json>
    [--force]] [--accept-unverified-pair]``: print the layer choice of :func:`rechoose_layer`
    (warnings also to stderr; exit status 1 with a message if the files are refused).  ``--out``
    also writes the full result with the provenance as JSON to that path; it must not be one of
    the files that are read, which stay as they are, and an existing file is overwritten only
    with ``--force``."""
    parser = argparse.ArgumentParser(prog="python -m dauerfeuer.characterize",
                                     description="Re-apply the layer rule to a stored characterisation without the "
                                                 "model (optionally refitting the R2 metrics from raw_stats.npz).")
    parser.add_argument("heads_json", help="heads.json of a characterisation run")
    parser.add_argument("raw_stats_npz", nargs="?", default=None,
                        help="raw_stats.npz of the same run: refit r2_dist, r2_pos, ... from the sufficient statistics")
    parser.add_argument("--out", default=None,
                        help="also write the result as JSON to this file (not one of the files that are read)")
    parser.add_argument("--force", action="store_true", help="overwrite an existing --out file")
    parser.add_argument("--accept-unverified-pair", action="store_true",
                        help="refit even if nothing verifies that raw_stats.npz belongs to heads.json (no recorded "
                             "SHA-256 and stored R2 values the refit does not reproduce): only for stored values of "
                             "another distance model")
    args = parser.parse_args(argv)
    if args.out is not None:
        out = Path(args.out)
        for name, path in (("heads.json", args.heads_json), ("raw_stats.npz", args.raw_stats_npz)):
            if path is not None and (out.resolve() == Path(path).resolve()
                                     or (out.exists() and Path(path).exists() and os.path.samefile(out, path))):
                parser.error(f"--out must not be the {name} that is read")
        if out.exists() and not args.force:
            parser.error(f"--out {out} exists; pass --force to overwrite it")
    try:
        result = rechoose_layer(args.heads_json, args.raw_stats_npz,
                                accept_unverified_pair=args.accept_unverified_pair)
    except ValueError as err:
        print(f"{parser.prog}: error: {err}", file=sys.stderr)
        return 1
    if args.out is not None:
        write_json(args.out, {**result, "provenance": provenance()})
    for text in result["warnings"]:
        print(f"WARNING: {text}", file=sys.stderr)
    print(_choice_text(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
