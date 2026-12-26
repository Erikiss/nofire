"""Baselines and per-arm evaluation on the held-out evaluation documents.

Entry points

``run_baselines``     the native model only: per-token surprisal and prior entropy, the strong
                      links (counts per document and head, and the list of those of the primary
                      windows), attention entropy, the numerical noise floor of the measuring
                      chain, the two scales against which every KL is read (mean ablation for the
                      next-token KL, uniform attention for the attention KL), the
                      float32-versus-float64 KL control, the exact-identity known answer and the
                      token pool's data facts.
``evaluate_arm``      one trained replacement: fidelity, firing rates, shard clusters and the
                      credit of neuron pairs on strong links (definitions of the source, see
                      ``dauerfeuer/credit.py``).
``run_evaluation``    the baselines (forced with the arms unless ``force_baselines`` says
                      otherwise), then every planned (seed, arm) whose weights exist; an arm
                      that did not run (diverged or not trained, ``session.arm_not_run``) is
                      skipped and listed.
``strong_link_list``  the strong links of the primary windows that every arm and the pair check
                      (``dauerfeuer/paircheck.py``) use.

Conventions

* Windows are ``pool.eval_windows(offset)`` for every offset of ``cfg.data.eval_offsets``.
  Offset 0 (the document start) must be listed first and is the primary window: position
  strata of the firing rates, shard clusters, credit and every "dense" set refer to it.
  Arrays indexed by offset have the offsets on axis 0 in config order; document axes follow
  ``pool.eval_docs``.
* Every model pass is float32 without autocast, with IEEE float32 products: for the duration
  of a measurement the float32 matmul precision is "highest" and TF32 is off, whatever the
  calling process had set (``precision.measurement_mode``; under "medium" oneDNN would
  multiply float32 matrices in bfloat16 on CPU).  KL divergences, cross-entropies and
  entropies come from ``dauerfeuer/measure.py`` (float64) and are evaluated one document and
  one span of positions (or query rows) at a time, so that no float64 temporary of these
  functions has more than ``F64_CHUNK_ELEMENTS`` elements.
* "Mean over all tokens" is the mean over the documents and over all ``seq_len`` positions of
  the window.  Cross-entropies are means over the ``seq_len - 1`` predicted tokens.
* Firing rates are stored as float32.  A neuron is dense at threshold ``tau`` when the stored
  rate, read as float64, is ``>= tau`` -- the comparison ``credit.credit_summary`` makes, so
  that the JSON numbers, the stored arrays and later stages agree on the dense sets.  A neuron
  is dead when it never fires: ``n_dead_stream`` on the held-out stream (the rates the cap is
  trained against), ``n_dead_eval`` on the primary windows.
* Strong links are a property of the native model.  ``run_baselines`` finds them on the
  primary windows and stores the list in ``baselines.npz`` (``link_doc``, ``link_head``,
  ``link_t``, ``link_s``, ``link_weight``; ordered by document, head, query position t, key
  position s).  The credit pass of every arm and the pair check take their links from that
  list (``strong_link_list``), so for a fixed config every arm and every seed sees the same
  links in the same order, also where the native pattern is not reproduced bit for bit (on
  another device a weight within rounding of ``eval.link_min_weight`` would otherwise be a link
  for one arm and not for another).  Without stored baselines (a pilot round evaluates single
  arms) the list is found in the same way from a native pass of the evaluation itself;
  ``credit.links_from`` says which ("baselines" / "native_pass").  When more than
  ``eval.max_link_records`` links occur, the stored per-link records are a uniformly random
  subset drawn by a generator seeded with the seed alone from the number of links, so the
  subset is the same for every arm of a seed; with ``eval.max_link_records = 0`` no record is
  stored and every per-link median is NaN.
* Result files record their inputs: ``baselines.json`` and the evaluation JSON carry the
  session stamp (experiment, config, token pool, provenance), ``code_sha256`` (``{module:
  SHA-256 of its source file}`` of ``_code_modules``, the format of
  ``decompose.code_sha256``) and ``npz_sha256`` (SHA-256 of the NPZ written with the JSON; for
  the baselines the hash of the bytes this call wrote, taken before the rename that puts them in
  place: :func:`_save_npz_sha256`); the evaluation JSON also ``weights_sha256`` and, for an arm
  with ReLU neurons, ``links_sha256`` (``links_sha256`` of the strong-link list it used;
  ``baselines.json`` records the one of its own list).  A stored result stands in for a
  recomputation only if its NPZ is the one its JSON records and every other input is the one
  at hand.  An NPZ that is not the recorded one (a run interrupted between the two writes, a
  file copied in) makes both be recomputed; other inputs raise a ``RuntimeError`` that asks for
  ``force=True``.
* Pair matrices are computed in float64 from the float32 activations, scores and RMSNorm
  denominators of the replacement's own forward pass.  Two checks of their sums, under
  ``credit``, over ALL strong links (before any subsample):

  ``arith_max_rel``         the preregistered Credit-Arithmetik check (section 6, "Messkette"):
                            the largest ``|sum_ab C_ab - dl_neurons| / sum_ab |C_ab|``, where
                            ``dl_neurons`` is the centred logit of the NEURON part of the
                            replacement: the centred score of the forward pass minus the terms
                            of the dense path (static bias, low-rank map), these at the
                            forward pass's denominators.  Links with ``sum |C| == 0`` have no
                            relative deviation and are counted in ``arith_n_skipped``;
                            ``arith_max_abs`` is the largest ``|sum_ab C_ab - dl_neurons|`` over
                            all links.  Without a dense path ``dl_neurons`` is the stored
                            ``link_dl``.
  ``identity_max_rel_err``  a float32 rounding diagnostic, not a gate: the same deviation
                            divided by ``max(|dl|, REL_ERR_FLOOR)`` instead of ``sum |C|``, for
                            arms without a dense path.  It grows with the number of links
                            wherever a link's ``|dl|`` is small (see ``_credit_pass``).
* Dense credit (``credit.q`` / ``credit.k``, decision 3; preregistration, section 3: a link
  without positive mass on a side does not count for that side's mean): every strong link with
  positive mass on a side adds credit shares that sum to 1 over that side's neurons, a link
  without adds nothing.  ``dense_credit[t]`` is the sum of ``credit_{side}_doc`` over the
  neurons with rate ``>= t`` divided by ``dense_credit_denominator``, the sum of
  ``credit_{side}_doc`` over all documents, heads and neurons -- the number of strong links
  with positive mass on that side (``n_links_positive_mass`` = ``n_links -
  n_links_no_credit``) up to rounding.  The JSON states this in
  ``dense_credit_normalisation``.  (Computed as before decision 3 was written down:
  ``credit.credit_summary`` receives ``credit_{side}_doc.sum(0) / n_links`` and divides it by
  its own sum, which makes the sum of ``credit_{side}_doc`` the effective denominator, so the
  stored numbers are those of earlier results to the last bit.)  ``credit_weighted_rate``,
  ``top10_share`` and ``n80_neurons`` use the same pooled credit; ``per_head.dense_credit`` is
  the dense share within each head's own credit.
* Ratios of signed sums (``pair_share_ratio``, pooled and per head, and the block shares) are
  NaN, not an unbounded number, when ``|denominator| < RATIO_GUARD_REL * sum |terms|`` (the
  terms are the per-link values whose sum is the denominator); the JSON counts the heads with
  links whose ratio this makes undefined.
* Per-link records (``LINK_DTYPES``) mark undefined counts with -1: ``link_n80`` where the
  link has no positive pair mass (no n80), ``link_nsuff`` where its total is <= 0.  A reader
  turns them into NaN; the medians leave them out, ``n80_undefined`` / ``n_suff_undefined``
  count them (over all links, before any subsample).  The cancellation of a link (``link_abs / |link_total|``) is undefined where
  ``link_total == 0`` (``cancellation_undefined``).
* Arms with identity activation (the linear control) have no firing: their result files hold
  the fidelity part only, ``rates``, ``credit`` and ``shards`` are recorded as skipped and the
  corresponding arrays are absent from the NPZ file.
* ``baselines.json`` carries ``pool``: the token pool manifest's ``text_separation``,
  ``counts``, ``content_sha256``, ``format_version``, ``fingerprint`` and
  ``eval_train_overlap`` (null for a key the manifest lacks), so that the data can be checked
  without the pool.

Memory per batch of B = ``eval.batch_docs`` windows

With ``Lg = 4 B T V`` bytes (one float32 logits tensor ``[B, T, V]``, V the vocabulary) and
``Pt = 4 B Hq T^2`` bytes (one float32 attention pattern ``[B, Hq, T, T]``), the tensors held
beside the model's weights and the activations of its own forward pass are at most

    fidelity (pass 1), identity known answer, native quantities of the baselines
        max(Lg + 4 Pt, 2 Lg)  plus the float64 temporaries of one span
        (``Lg + 4 Pt`` while the replacement's attention is computed: the native log-pattern
        and the replacement's scores, log-pattern and pattern; ``2 Lg``: the native and the
        replaced model's logits)
    noise floor, batch sizes ``a``, ``b`` of ``eval.noise_batch_sizes``
        ``(a + b) / B * Lg + (a + b + 2 max(a, b)) / B * Pt``  plus the same temporaries
        (one batch of each composition, logits and log-pattern, and the forward pass that
        replaces one of them)
    credit (pass 2)
        3 Pt while the replacement's attention is computed (scores, log-pattern and pattern),
        then its scores alone until the centred score of every link of the batch is taken;
        then no pattern: the float32 activations ``[B, T, H, M]`` of both sides and the dense
        path ``[B, T, H, d_head]``, per (document, key head) a few float64 ``[T, Mk, d_head]``
        key tensors and per chunk of ``eval.link_chunk`` links a few float64
        ``[link_chunk, Mq, Mk]`` pair matrices
    strong links without stored baselines (``strong_link_list``)
        3 Pt (the native attention of one batch)

where "the float64 temporaries of one span" are at most about six tensors of at most
``F64_CHUNK_ELEMENTS`` elements each (128 MiB each in float64, about 0.8 GB together).  No
float64 copy of a whole batch of patterns or logits is made, nor of a whole document's
patterns ``[1, Hq, T, T]`` or logits ``[1, T, V]``.  At T = 1024 and B = 8: Pythia-410m
(V = 50304, Hq = 16) ``Lg`` = 1.65 GB, ``Pt`` = 0.54 GB, pass 1 about 3.8 GB, the noise floor
with sizes 8 and 5 about 4.6 GB; Qwen3-1.7B (V = 151936, Hq = 16) ``Lg`` = 4.98 GB, pass 1
about 10.0 GB (two logits tensors), the noise floor about 10.0 GB; plus the temporaries.
``eval.batch_docs`` scales both terms linearly.
"""

from __future__ import annotations

import dataclasses
import hashlib
import inspect
import os
import sys
import tempfile
import time
import types
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from . import credit, init_ica, losses, measure, neurons, precision
from .adapters import base as adapter_base
from .adapters.base import Geometry
from .config import ArmSpec
from .init_ica import build_student, fit_basis
from .neurons import FoldedQK, load_folded
from .session import Session, arm_not_run, not_run_text
from .utils import atomic_save_npz, log, read_json, sha256_file, write_json

# The constants are fixed by the work packages, not tunable.
IDENTITY_CALIB_TOKENS = 100_000  # most calibration tokens used for the exact-identity known answer
REL_ERR_FLOOR = 1e-6  # floor of |dl| in ``identity_max_rel_err``
RATIO_GUARD_REL = 1e-6  # a ratio of signed sums is NaN when |denominator| < this * sum |terms|
# Largest number of elements of one float64 temporary of the per-token KL, cross-entropy and
# entropy computations (128 MB); documents are cut into spans of positions or query rows.
F64_CHUNK_ELEMENTS = 1 << 24
# Keys of the token pool manifest copied into baselines.json ("pool"); null where missing.
POOL_KEYS = ("text_separation", "counts", "content_sha256", "format_version", "fingerprint", "eval_train_overlap")

NAN = float("nan")

# How the dense credit of a side is normalised (decision 3), as recorded in the JSON.
DENSE_CREDIT_NORMALISATION = (
    "dense_credit[t] = sum of credit_{side}_doc over the neurons with rate >= t / dense_credit_denominator; "
    "dense_credit_denominator = sum of credit_{side}_doc over all documents, heads and neurons = the number of "
    "strong links with positive mass on this side (n_links_positive_mass, up to rounding); a link without "
    "positive mass on this side does not count")

# Per-link records of the credit pass: name -> dtype of the stored array.
LINK_DTYPES = {
    "link_doc": np.int32, "link_head": np.uint8, "link_t": np.int16, "link_s": np.int16,
    "link_weight": np.float32, "link_dl": np.float32, "link_total": np.float32, "link_abs": np.float32,
    "link_pos": np.float32, "link_n80": np.int32, "link_nsuff": np.int32,
    "link_dd": np.float32, "link_ds": np.float32, "link_sd": np.float32,
}
# The strong-link list (``strong_link_list``, stored in baselines.npz): identity and native weight.
LINK_LIST_KEYS = ("link_doc", "link_head", "link_t", "link_s", "link_weight")


# ---------------------------------------------------------------------------- small helpers
def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _check_session(sess: Session) -> None:
    """Everything the measurements silently rely on, checked once per entry point."""
    _require(sess.model is not None and sess.adapter is not None and sess.pool is not None,
             "evaluation needs a session with model, adapter and token pool")
    cfg, pool = sess.cfg, sess.pool
    offsets = list(cfg.data.eval_offsets)
    _require(offsets[0] == 0 and len(set(offsets)) == len(offsets),
             f"data.eval_offsets must be distinct and start with 0 (the primary window is index 0 of every "
             f"offset-indexed array), got {offsets}")
    _require(pool.seq_len == cfg.data.seq_len,
             f"token pool has seq_len {pool.seq_len}, the config says {cfg.data.seq_len}")
    _require(pool.n_docs > 0, "the token pool holds no evaluation documents")
    _require(max(offsets) + pool.seq_len <= pool.eval_len,
             f"a window of {pool.seq_len} tokens at offset {max(offsets)} exceeds the stored document length "
             f"{pool.eval_len}")
    sizes = list(cfg.eval.noise_batch_sizes)
    _require(len(sizes) == 2 and all(int(s) == s and s > 0 for s in sizes),
             f"eval.noise_batch_sizes must be two positive integers, got {sizes}")
    _require(cfg.eval.batch_docs > 0 and cfg.eval.link_chunk > 0 and cfg.eval.max_link_records >= 0,
             "eval.batch_docs and eval.link_chunk must be positive, eval.max_link_records non-negative")
    _require(0.0 < cfg.eval.cluster_cos <= 1.0, f"eval.cluster_cos must be in (0, 1], got {cfg.eval.cluster_cos}")
    dtypes = {p.dtype for p in sess.model.parameters() if p.is_floating_point()}
    _require(dtypes == {torch.float32}, f"measurements need a float32 model, found parameter dtypes {dtypes}")
    _require(not sess.model.training, "measurements need the model in eval mode")


def _stale_inputs(sess: Session, stored: dict, **inputs: str | dict) -> list[str]:
    """Names of the inputs recorded in a stored result that are not those at hand: the fields
    of ``sess.stamp()`` other than the provenance (experiment, config, token pool) and the given
    hashes (``code_sha256`` is a ``{module: hash}`` dict).  An existing result stands in for a
    recomputation only if this list is empty."""
    expected = {k: v for k, v in sess.stamp().items() if k != "provenance"}
    expected.update(inputs)
    return [k for k, v in expected.items() if stored.get(k) != v]


def _code_modules(sess: Session) -> list[types.ModuleType]:
    """The modules whose code computes the baselines and an evaluation: this module, the credit
    kernels, the loss helpers, the measurement helpers, the replacement neurons, the ICA
    initialisation (exact-identity known answer), the precision mode, the adapter base class and
    the module of the session's adapter."""
    return [sys.modules[__name__], credit, losses, measure, neurons, init_ica, precision, adapter_base,
            sys.modules[type(sess.adapter).__module__]]


def _code_sha256(sess: Session) -> dict[str, str]:
    """``{module name: SHA-256 of its source file}`` of ``_code_modules``: the code a result is
    computed with (the format of ``decompose.code_sha256``; this upstream stage does not import
    the decomposition module)."""
    out = {}
    for module in _code_modules(sess):
        path = inspect.getsourcefile(module)
        _require(path is not None, f"module {module.__name__} has no source file to hash")
        out[module.__name__] = sha256_file(path)
    return out


def links_sha256(links: dict[str, np.ndarray]) -> str:
    """SHA-256 of a strong-link list (``strong_link_list``): of the name, dtype, shape and bytes
    of every array of ``LINK_LIST_KEYS`` in that order.  Equal for equal lists, whichever file
    or computation they come from."""
    h = hashlib.sha256()
    for key in LINK_LIST_KEYS:
        arr = np.ascontiguousarray(links[key])
        h.update(f"{key}:{arr.dtype.str}:{arr.shape};".encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def _spans(n: int, per_row: int) -> list[tuple[int, int]]:
    """Consecutive spans ``[lo, hi)`` covering ``range(n)``, each of at most
    ``F64_CHUNK_ELEMENTS // per_row`` rows (at least one)."""
    width = max(1, F64_CHUNK_ELEMENTS // max(per_row, 1))
    return [(lo, min(lo + width, n)) for lo in range(0, n, width)]


def _by_rows(fn: Callable[..., torch.Tensor], *tensors: torch.Tensor, axis: int) -> torch.Tensor:
    """``fn`` applied to one document (a slice of length 1 along axis 0 of every tensor) and one
    span of rows along ``axis`` at a time, results concatenated along both.

    ``fn`` must compute every row of ``axis`` on its own (as the per-position KL of logits
    ``[B, T, V]`` along axis 1, or the per-query KL and entropy of patterns ``[B, H, T, T]``
    along axis 2) and keep ``axis`` at the same place in its result.  A span holds at most
    ``F64_CHUNK_ELEMENTS`` elements of a document's tensor, which bounds the float64
    temporaries of ``fn``."""
    first = tensors[0]
    n_rows = first.shape[axis]
    _require(n_rows > 0 and all(t.shape[0] == first.shape[0] and t.shape[axis] == n_rows for t in tensors),
             f"tensors of shapes {[tuple(t.shape) for t in tensors]} cannot be cut along axis {axis}")
    spans = _spans(n_rows, first[:1].numel() // n_rows)
    return torch.cat([
        torch.cat([fn(*(t[i:i + 1].narrow(axis, lo, hi - lo) for t in tensors)) for lo, hi in spans], dim=axis)
        for i in range(first.shape[0])])


def _cross_entropy(logits: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """``measure.ce_from_logits``: cross-entropy of the next token ``[B, T - 1]`` (float64) for
    logits ``[B, T, V]``, one document and one span of predicting positions at a time."""
    B, T = ids.shape
    _require(T >= 2 and logits.shape[:2] == (B, T), f"logits {tuple(logits.shape)} do not fit tokens {(B, T)}")
    return torch.cat([
        torch.cat([measure.ce_from_logits(logits[i:i + 1, lo:hi + 1], ids[i:i + 1, lo:hi + 1])
                   for lo, hi in _spans(T - 1, logits.shape[-1])], dim=1)
        for i in range(B)])


def _surprisal_and_prior_entropy(logits: torch.Tensor, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``measure.surprisal_and_prior_entropy`` (``[B, T]`` each, float64, NaN at position 0),
    one document and one span of predicting positions at a time."""
    B, T = ids.shape
    _require(T >= 2 and logits.shape[:2] == (B, T), f"logits {tuple(logits.shape)} do not fit tokens {(B, T)}")
    surprisal, entropy = [], []
    for i in range(B):
        parts = [measure.surprisal_and_prior_entropy(logits[i:i + 1, lo:hi + 1], ids[i:i + 1, lo:hi + 1])
                 for lo, hi in _spans(T - 1, logits.shape[-1])]
        # every span's first column is its own position without prediction: dropped, one NaN in front
        nan = torch.full((1, 1), NAN, dtype=torch.float64, device=logits.device)
        surprisal.append(torch.cat([nan] + [s[:, 1:] for s, _ in parts], dim=1))
        entropy.append(torch.cat([nan] + [h[:, 1:] for _, h in parts], dim=1))
    return torch.cat(surprisal), torch.cat(entropy)


def _kl_float32(logits_p: torch.Tensor, logits_q: torch.Tensor) -> torch.Tensor:
    """KL(p || q) per position computed entirely in float32 (control for the float64 rule)."""
    lp = torch.log_softmax(logits_p.float(), dim=-1)
    lq = torch.log_softmax(logits_q.float(), dim=-1)
    return (lp.exp() * (lp - lq)).sum(-1)


def _pattern_entropy(logp: torch.Tensor) -> torch.Tensor:
    """Entropy in nats (float64) of causal attention patterns, ``[B, H, T, T] -> [B, H, T]``.

    ``logp`` are log-patterns with ``-inf`` at masked keys; they are re-normalised in float64
    exactly as ``measure.pattern_kl64`` does."""
    a = torch.log_softmax(logp.double(), dim=-1)
    p = a.exp()
    return -(p * torch.where(p > 0, a, torch.zeros_like(a))).sum(-1)


def _batch_starts(n: int, batch: int) -> list[int]:
    return list(range(0, n, batch))


def _segments(n: int, batch_a: int, batch_b: int) -> list[tuple[int, int]]:
    """Maximal runs ``[lo, hi)`` of documents that lie in ONE batch of each of two batch
    compositions of ``n`` documents (batch sizes ``batch_a`` and ``batch_b``)."""
    cuts = sorted({*_batch_starts(n, batch_a), *_batch_starts(n, batch_b), n})
    return list(zip(cuts[:-1], cuts[1:]))


def _nan(*shape: int) -> np.ndarray:
    """Float64 array of NaN: result arrays are filled batch by batch, and a slot that no batch
    wrote must not pass for a measurement."""
    return np.full(shape, NAN)


def _median(values: np.ndarray) -> float:
    """Median of the defined (non-NaN) entries; NaN when there is none."""
    values = np.asarray(values, dtype=np.float64).ravel()
    values = values[~np.isnan(values)]
    return float(np.median(values)) if values.size else NAN


def _stratum_means(per_token: np.ndarray, strata: np.ndarray, n_strata: int) -> list[float]:
    """Mean of ``per_token`` ``[n_docs, T]`` over all documents and the positions of each
    position stratum (NaN for a stratum without positions)."""
    return [float(per_token[:, strata == s].mean()) if (strata == s).any() else NAN for s in range(n_strata)]


def _n_dense(rate: np.ndarray, thresholds: list[float]) -> dict[str, int]:
    """Number of neurons with firing rate >= threshold, for every threshold."""
    rate = np.asarray(rate, dtype=np.float64)
    return {str(t): int((rate >= t).sum()) for t in thresholds}


def _fidelity_batch(sess: Session, folded: FoldedQK, ids: torch.Tensor,
                    precision_control: bool = False) -> dict[str, torch.Tensor]:
    """Native model against a replacement on one batch of windows ``ids`` ``[B, T]``.

    Returns (float64 unless noted)

    x            ``[B, T, d_model]`` float32, layer input of the native pass
    kl_next      ``[B, T]``      KL(native || replaced model) of the next-token distribution
    kl_attn      ``[B, Hq, T]``  KL(native pattern || replacement pattern) per head and query
    ce_native    ``[B]``         cross-entropy of the next token, mean over the T-1 predictions
    ce_replaced  ``[B]``         the same with the replacement hooked into the model
    out_nmse     ``[B]``         ``losses.output_nmse`` of each document: squared error of the
                                 attention block output, mean over the document's tokens,
                                 divided by the mean squared norm of the native output

    and with ``precision_control``

    kl_next_float32  ``[B, T]``  float32: ``kl_next`` computed entirely in float32

    The attention quantities use the replacement on the NATIVE layer input; the next-token
    quantities run the full model with the replacement hooked in.  Of the patterns only the
    two log-patterns are kept for the KL, and they are released before the replaced model
    runs, so that at most two logits tensors and no pattern of the batch are held while it
    does."""
    model, ad = sess.model, sess.adapter
    B, T = ids.shape
    nat = measure.native_pass(model, ad, ids)
    del nat["scores"]  # not used: one pattern less while the replacement's attention is computed
    x, logits = nat["x"], nat["logits"]
    att = folded.attend(ad, x, v=nat["v"])
    del att["scores"]
    out = {
        "x": x,
        "kl_attn": _by_rows(measure.pattern_kl64, nat["logp"], att["logp"], axis=2),
        "out_nmse": torch.stack([losses.output_nmse(att["out"][i].double(), nat["out"][i].double())
                                 for i in range(B)]),
    }
    del nat, att
    logits_r = measure.logits_with(model, ad, ids, lambda x_in: folded.attend(ad, x_in)["out"])
    out["kl_next"] = _by_rows(measure.kl_from_logits, logits, logits_r, axis=1)
    out["ce_native"] = _cross_entropy(logits, ids).mean(1)
    out["ce_replaced"] = _cross_entropy(logits_r, ids).mean(1)
    if precision_control:
        out["kl_next_float32"] = _by_rows(_kl_float32, logits, logits_r, axis=1)
    _require(out["kl_next"].shape == (B, T) and out["kl_attn"].shape == (B, ad.geometry.n_q_heads, T),
             f"unexpected KL shapes {tuple(out['kl_next'].shape)}, {tuple(out['kl_attn'].shape)}")
    return out


# ---------------------------------------------------------------------------- baselines
def _mean_attention_output(sess: Session) -> torch.Tensor:
    """Mean of the layer's native attention output (after the output projection) over all
    tokens of the held-out stream: one float32 vector ``[d_model]``."""
    ad, dev = sess.adapter, sess.device
    total = torch.zeros(ad.geometry.d_model, dtype=torch.float64, device=dev)
    n_tokens = 0
    for _, ids in measure.batches(sess.pool.stream_val_ids(), sess.cfg.eval.batch_docs, dev):
        out = ad.attend_native(ad.capture_x(sess.model, ids))["out"]
        total += out.double().sum((0, 1))
        n_tokens += out.shape[0] * out.shape[1]
    _require(n_tokens > 0, "the held-out stream is empty")
    return (total / n_tokens).float()


def _noise_floor(sess: Session, ids: torch.Tensor, batch_a: int, batch_b: int) -> tuple[np.ndarray, np.ndarray]:
    """The native model run twice over the windows ``ids`` ``[n, T]``, in batches of
    ``batch_a`` documents (pass A) and of ``batch_b`` documents (pass B).

    Returns ``KL(pass A || pass B)`` of the next-token distributions per token ``[n, T]`` and
    the attention-pattern KL between the passes per document ``[n]`` (mean over heads and query
    positions), both float64.  At most one batch of each pass is held at a time (its logits and
    log-pattern), plus the forward pass that replaces one of them."""
    model, ad, dev = sess.model, sess.adapter, sess.device
    n, T = ids.shape
    kl_next = torch.full((n, T), NAN, dtype=torch.float64, device=dev)
    kl_attn = torch.full((n,), NAN, dtype=torch.float64, device=dev)

    def native(start: int, batch: int) -> tuple[int, torch.Tensor, torch.Tensor]:
        nat = measure.native_pass(model, ad, ids[start:start + batch].to(dev))
        return start, nat["logits"], nat["logp"]

    held: dict[int, tuple[int, torch.Tensor, torch.Tensor]] = {}  # batch size -> (start, logits, logp)
    for lo, hi in _segments(n, batch_a, batch_b):
        parts = []
        for batch in (batch_a, batch_b):
            start = lo - lo % batch
            if batch not in held or held[batch][0] != start:
                held.pop(batch, None)  # release the previous batch of this pass before the next one
                held[batch] = native(start, batch)
            parts.append(tuple(t[lo - start:hi - start] for t in held[batch][1:]))
        kl_next[lo:hi] = _by_rows(measure.kl_from_logits, parts[0][0], parts[1][0], axis=1)
        kl_attn[lo:hi] = _by_rows(measure.pattern_kl64, parts[0][1], parts[1][1], axis=2).mean((1, 2))
    return kl_next.cpu().numpy(), kl_attn.cpu().numpy()


def _identity_known_answer(sess: Session) -> tuple[dict, dict]:
    """Known answer of the whole measuring chain: a replacement that is the native map.

    An ICA basis is fitted on layer inputs of the held-out stream (positions
    ``>= cfg.train.calib_min_pos``; at most ``IDENTITY_CALIB_TOKENS`` rows, a uniformly random
    subset drawn with a generator seeded 0), the exact-identity student is built on it and
    folded.  Next-token KL and attention KL (means over all tokens, respectively over heads
    and query positions) are measured on the first ``2 * batch_docs`` evaluation documents at
    offset 0; both must be tiny.

    Returns the known answer and the KL precision control at its scale: the same mean
    next-token KL computed entirely in float32 (``"float32"``, per token and mean) next to
    the float64 rule (``"float64"``), on the same logits."""
    cfg, pool, ad, dev = sess.cfg, sess.pool, sess.adapter, sess.device
    batch, min_pos = cfg.eval.batch_docs, cfg.train.calib_min_pos
    stream = pool.stream_val_ids()
    n_seq, T = stream.shape
    _require(0 <= min_pos < T, f"train.calib_min_pos {min_pos} leaves no calibration position (seq_len {T})")
    n_rows = n_seq * (T - min_pos)
    keep = torch.ones(n_rows, dtype=torch.bool)
    if n_rows > IDENTITY_CALIB_TOKENS:
        gen = torch.Generator(device="cpu").manual_seed(0)
        keep = torch.zeros(n_rows, dtype=torch.bool)
        keep[torch.randperm(n_rows, generator=gen)[:IDENTITY_CALIB_TOKENS]] = True
    keep = keep.view(n_seq, T - min_pos)
    rows = []
    for sl, ids in measure.batches(stream, batch, dev):
        x = ad.capture_x(sess.model, ids)[:, min_pos:]
        rows.append(x[keep[sl].to(dev)])
    x_calib = torch.cat(rows)
    basis = fit_basis(ad, x_calib, seed=0)
    spec = ArmSpec(name="_identity", init="ica_identity")
    student, diag = build_student(spec, ad, basis, x_calib, seed=0, pin_momentum=cfg.train.pin_momentum)
    folded = student.eval().fold()

    n_docs = min(2 * batch, pool.n_docs)
    kl_next, kl_next32, kl_attn = [], [], []
    for _, ids in measure.batches(pool.eval_windows(0, n_docs=n_docs), batch, dev):
        fid = _fidelity_batch(sess, folded, ids, precision_control=True)
        kl_next.append(fid["kl_next"])
        kl_next32.append(fid["kl_next_float32"])
        kl_attn.append(fid["kl_attn"])
    known = {"kl_next": float(torch.cat(kl_next).mean()), "kl_attn": float(torch.cat(kl_attn).mean()),
             "identity_rel_err_q": float(diag["q_identity_rel_err"]),
             "identity_rel_err_k": float(diag["k_identity_rel_err"]),
             "n_docs": n_docs, "n_calib_tokens": int(x_calib.shape[0])}
    control = {"float32": float(torch.cat(kl_next32).mean()), "float64": known["kl_next"], "n_docs": n_docs}
    return known, control


def _strong_links(logp: torch.Tensor, ev) -> tuple[torch.Tensor, torch.Tensor]:
    """The strong links of native log-patterns ``logp`` ``[B, Hq, T, T]`` (``measure.strong_links``
    with the settings of ``ev``): indices ``[L, 4]`` (batch, head, t, s) in lexicographic order
    and their native attention weights ``[L]`` (float32, ``exp`` of the log-pattern)."""
    links = measure.strong_links(logp, ev.link_min_weight, ev.link_min_query_pos, ev.link_exclude_key0)
    return links, logp[links[:, 0], links[:, 1], links[:, 2], links[:, 3]].exp()


def _native_batch(sess: Session, ids: torch.Tensor, mean_out: torch.Tensor, uniform_logp: torch.Tensor,
                  primary: bool, precision_control: bool) -> dict[str, torch.Tensor]:
    """Native-model quantities of one batch of windows ``ids`` ``[B, T]`` (float64 unless noted).

    surprisal, prior_entropy  ``[B, T]``   ``measure.surprisal_and_prior_entropy``, NaN at position 0
    links                     ``[B, Hq]``  int64, number of strong links per document and head
    attn_entropy              ``[B, Hq]``  entropy of the native pattern, mean over query positions
    kl_abl                    ``[B]``      next-token KL(native || model whose attention output of the
                                           layer is ``mean_out`` at every token), mean over the T tokens

    with ``primary`` also the strong links themselves and the scale of the attention KL

    link_index                ``[L, 4]``   int64, (batch, head, t, s) of every strong link (``_strong_links``)
    link_weight               ``[L]``      float32, their native attention weights
    kl_uniform_attn           ``[B]``      KL(native pattern || ``uniform_logp``), mean over heads and
                                           query positions
    kl_uniform_next           ``[B]``      next-token KL(native || model whose layer output is
                                           ``adapter.mix(uniform pattern, native values)``), mean over
                                           the T tokens

    and with ``precision_control``

    kl_abl_float32            ``[]``       float32: the mean of the mean-ablation KL over all tokens of
                                           the batch, computed entirely in float32

    The native patterns are released before the hooked passes run; at most two logits tensors
    of the batch exist at a time, and everything of the forward passes is released on return."""
    model, ad, ev = sess.model, sess.adapter, sess.cfg.eval
    B, T = ids.shape
    Hq = ad.geometry.n_q_heads
    nat = measure.native_pass(model, ad, ids)
    del nat["scores"]  # not used
    logits = nat["logits"]
    surprisal, prior_entropy = _surprisal_and_prior_entropy(logits, ids)
    links, weights = _strong_links(nat["logp"], ev)
    out = {
        "surprisal": surprisal,
        "prior_entropy": prior_entropy,
        "links": torch.bincount(links[:, 0] * Hq + links[:, 1], minlength=B * Hq).view(B, Hq),
        "attn_entropy": _by_rows(_pattern_entropy, nat["logp"], axis=2).mean(-1),
    }
    if primary:
        out["link_index"], out["link_weight"] = links, weights
        out["kl_uniform_attn"] = _by_rows(measure.pattern_kl64, nat["logp"], uniform_logp.expand(B, Hq, T, T),
                                          axis=2).mean((1, 2))
    del nat, links, weights
    logits_abl = measure.logits_with(model, ad, ids, lambda x: mean_out.expand(x.shape[0], x.shape[1], -1).clone())
    out["kl_abl"] = _by_rows(measure.kl_from_logits, logits, logits_abl, axis=1).mean(1)
    if precision_control:
        out["kl_abl_float32"] = _by_rows(_kl_float32, logits, logits_abl, axis=1).mean()
    del logits_abl  # before the next hooked pass
    if primary:
        logits_uniform = measure.logits_with(
            model, ad, ids, lambda x: ad.mix(uniform_logp.exp().expand(x.shape[0], Hq, T, T), ad.native_v(x)))
        out["kl_uniform_next"] = _by_rows(measure.kl_from_logits, logits, logits_uniform, axis=1).mean(1)
    _require(out["surprisal"].shape == (B, T) and out["attn_entropy"].shape == (B, Hq) and out["kl_abl"].shape == (B,),
             f"unexpected shapes of the native quantities for a batch of {B} windows of {T} tokens")
    return out


def _baselines(sess: Session) -> tuple[dict, dict[str, np.ndarray]]:
    t0 = time.time()
    cfg, ev, pool, ad, dev = sess.cfg, sess.cfg.eval, sess.pool, sess.adapter, sess.device
    offsets = list(cfg.data.eval_offsets)
    n_off, n_docs, T, Hq = len(offsets), pool.n_docs, pool.seq_len, ad.geometry.n_q_heads
    batch = ev.batch_docs

    mean_out = _mean_attention_output(sess)
    # log-pattern of uniform attention over the admissible (causal) keys, [1, 1, T, T]
    uniform_logp = ad.log_pattern(torch.zeros(1, 1, T, T, device=dev))

    surprisal = _nan(n_off, n_docs, T)
    prior_entropy = _nan(n_off, n_docs, T)
    ce_doc = _nan(n_off, n_docs)
    links_doc_head = np.zeros((n_off, n_docs, Hq), dtype=np.int64)
    entropy_doc_head = _nan(n_off, n_docs, Hq)
    kl_abl_doc = _nan(n_off, n_docs)
    kl_uniform_next_doc = _nan(n_docs)
    kl_uniform_attn_doc = _nan(n_docs)
    kl_dtype: dict[str, float] = {}
    _require(Hq <= np.iinfo(LINK_DTYPES["link_head"]).max and T <= np.iinfo(LINK_DTYPES["link_t"]).max,
             f"{Hq} heads / {T} positions do not fit the dtypes of the strong-link list")
    link_index, link_weight = [], []  # per batch of the primary windows

    for oi, off in enumerate(offsets):
        for sl, ids in measure.batches(pool.eval_windows(off), batch, dev):
            first = oi == 0 and sl.start == 0
            nb = _native_batch(sess, ids, mean_out, uniform_logp, primary=oi == 0, precision_control=first)
            surprisal[oi, sl] = nb["surprisal"].cpu().numpy()
            prior_entropy[oi, sl] = nb["prior_entropy"].cpu().numpy()
            ce_doc[oi, sl] = nb["surprisal"][:, 1:].mean(1).cpu().numpy()  # position 0 has no prediction
            links_doc_head[oi, sl] = nb["links"].cpu().numpy()
            entropy_doc_head[oi, sl] = nb["attn_entropy"].cpu().numpy()
            kl_abl_doc[oi, sl] = nb["kl_abl"].cpu().numpy()
            if oi == 0:
                index = nb["link_index"].cpu().numpy()
                index[:, 0] += sl.start  # batch row -> document
                link_index.append(index)
                link_weight.append(nb["link_weight"].cpu().numpy())
                kl_uniform_attn_doc[sl] = nb["kl_uniform_attn"].cpu().numpy()
                kl_uniform_next_doc[sl] = nb["kl_uniform_next"].cpu().numpy()
            if first:  # KL precision control at the scale of the mean ablation: logits of the first batch
                kl_dtype = {"float32": float(nb["kl_abl_float32"]), "float64": float(nb["kl_abl"].mean())}
    link_list = _link_list(np.concatenate(link_index), np.concatenate(link_weight))

    batch_a, batch_b = (int(s) for s in ev.noise_batch_sizes)
    noise = {"batch_sizes": [batch_a, batch_b]}
    if _batch_starts(n_docs, batch_a) == _batch_starts(n_docs, batch_b):
        noise.update(kl_next_mean=NAN, kl_next_max=NAN, kl_attn_mean=NAN,
                     skipped="both batch sizes give the same batch composition")
        noise_next_doc = np.full(n_docs, NAN)
    else:
        noise_next, noise_attn_doc = _noise_floor(sess, pool.eval_windows(0), batch_a, batch_b)
        noise.update(kl_next_mean=float(noise_next.mean()), kl_next_max=float(noise_next.max()),
                     kl_attn_mean=float(noise_attn_doc.mean()))
        noise_next_doc = noise_next.mean(1)

    known, kl_identity = _identity_known_answer(sess)
    kl_dtype["identity"] = kl_identity
    links0 = links_doc_head[0]
    result = {
        "n_docs": n_docs, "seq_len": T, "offsets": offsets,
        "native": {
            "ce": {str(off): float(ce_doc[oi].mean()) for oi, off in enumerate(offsets)},
            "strong_links_per_doc": float(links0.sum() / n_docs),
            "strong_links_head": [int(v) for v in links0.sum(0)],
            "strong_links_per_24_docs": float(24.0 * links0.sum() / n_docs),
        },
        "noise_floor": noise,
        "mean_ablation": {
            "kl_next": float(kl_abl_doc[0].mean()),
            "by_offset": {str(off): float(kl_abl_doc[oi].mean()) for oi, off in enumerate(offsets)},
        },
        "uniform_attention": {"kl_attn": float(kl_uniform_attn_doc.mean()),
                              "kl_next": float(kl_uniform_next_doc.mean())},
        "kl_dtype": kl_dtype,
        "identity_known_answer": known,
        "pool": {key: pool.manifest.get(key) for key in POOL_KEYS},
        "links_sha256": links_sha256(link_list),
    }
    arrays = {
        "surprisal": surprisal.astype(np.float32),
        "prior_entropy": prior_entropy.astype(np.float32),
        "strong_links_doc_head": links_doc_head.astype(np.int32),
        "attn_entropy_doc_head": entropy_doc_head.astype(np.float32),
        "kl_next_mean_abl_doc": kl_abl_doc[0].astype(np.float32),
        "kl_next_uniform_doc": kl_uniform_next_doc.astype(np.float32),
        "kl_attn_uniform_doc": kl_uniform_attn_doc.astype(np.float32),
        "noise_kl_next_doc": noise_next_doc.astype(np.float32),
        **link_list,
    }
    result["timing_s"] = float(time.time() - t0)
    return result, arrays


def _stored_result(json_path, npz_path, what: str, sess: Session, **inputs: str | dict) -> dict | None:
    """A stored result that stands in for a recomputation (module docstring), else None.

    None when a file is missing, or when the NPZ is not the one the JSON records
    (``npz_sha256``): then both are recomputed.  A pair of files that belongs together but was
    computed from other inputs than ``sess.stamp()`` and ``inputs`` raises a ``RuntimeError``
    that asks for ``force=True``."""
    if not (json_path.exists() and npz_path.exists()):
        return None
    stored = read_json(json_path)
    if stored.get("npz_sha256") != sha256_file(npz_path):
        log(f"{what}: {npz_path} is not the file {json_path} records (a run interrupted between the two writes, "
            "a file copied in, or a result without the record): both are recomputed")
        return None
    stale = _stale_inputs(sess, stored, **inputs)
    if stale:
        raise RuntimeError(f"{what} in {json_path} was computed from other inputs than are there now "
                           f"({', '.join(stale)} differ); rerun with force=True")
    return stored


def _save_npz_sha256(path, **arrays: np.ndarray) -> str:
    """Write ``arrays`` to ``path`` as ``utils.atomic_save_npz`` does (``np.savez_compressed``
    into a temporary file of the same directory, then ``os.replace``) and return the SHA-256 of
    the bytes written, taken from the temporary file before the rename.  The hash of the file
    at ``path`` after the rename may be another writer's: two invocations that write the same
    NPZ at the same time would otherwise each record the hash of whichever file landed last."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=dst.parent, prefix=dst.name + ".", suffix=".tmp.npz")
    os.close(fd)
    try:
        np.savez_compressed(tmp, **arrays)
        digest = sha256_file(tmp)
        os.replace(tmp, dst)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return digest


def run_baselines(sess: Session, force: bool = False) -> dict:
    """Native-model quantities of the experiment (no trained arm); see the module docstring.

    Writes ``sess.paths.baselines_npz`` and then ``sess.paths.baselines_json`` (with the
    SHA-256 of the bytes of the NPZ this call wrote, :func:`_save_npz_sha256`) and returns the
    stored JSON content.  Existing outputs are returned unchanged unless ``force`` -- but only
    if the NPZ is the one the JSON records (otherwise both are recomputed) and they were
    computed for this session's config and token pool by the code at hand (``code_sha256``);
    otherwise a ``RuntimeError`` asks for ``force=True``."""
    paths = sess.paths
    _check_session(sess)
    inputs = {"code_sha256": _code_sha256(sess)}
    if not force:
        stored = _stored_result(paths.baselines_json, paths.baselines_npz, "the baselines", sess, **inputs)
        if stored is not None:
            return stored
    log("baselines: native model on the evaluation documents")
    with precision.measurement_mode():
        result, arrays = _baselines(sess)
    npz_sha256 = _save_npz_sha256(paths.baselines_npz, **arrays)
    write_json(paths.baselines_json, {**sess.stamp(), **inputs, "npz_sha256": npz_sha256, **result})
    log(f"baselines done in {result['timing_s']:.1f} s")
    return read_json(paths.baselines_json)


# ---------------------------------------------------------------------------- the strong-link list
def _link_list(index: np.ndarray, weight: np.ndarray) -> dict[str, np.ndarray]:
    """Strong-link list (``LINK_LIST_KEYS``, dtypes of ``LINK_DTYPES``) from indices ``[L, 4]``
    (document, head, t, s) and native weights ``[L]``."""
    _require(index.ndim == 2 and index.shape[1] == 4 and weight.shape == (index.shape[0],),
             f"link indices {index.shape} and weights {weight.shape} do not fit")
    return {"link_doc": index[:, 0].astype(LINK_DTYPES["link_doc"]),
            "link_head": index[:, 1].astype(LINK_DTYPES["link_head"]),
            "link_t": index[:, 2].astype(LINK_DTYPES["link_t"]), "link_s": index[:, 3].astype(LINK_DTYPES["link_s"]),
            "link_weight": weight.astype(np.float32)}


def _native_link_list(sess: Session) -> dict[str, np.ndarray]:
    """The strong-link list from native passes over the primary windows, batch by batch (the
    computation of ``run_baselines``: the layer input of the frozen prefix, the native attention
    of the layer)."""
    ad, ev, dev = sess.adapter, sess.cfg.eval, sess.device
    g = ad.geometry
    _require(g.n_q_heads <= np.iinfo(LINK_DTYPES["link_head"]).max
             and sess.pool.seq_len <= np.iinfo(LINK_DTYPES["link_t"]).max,
             f"{g.n_q_heads} heads / {sess.pool.seq_len} positions do not fit the dtypes of the strong-link list")
    index, weight = [], []
    with precision.measurement_mode():
        for sl, ids in measure.batches(sess.pool.eval_windows(0), ev.batch_docs, dev):
            links, w = _strong_links(ad.attend_native(ad.capture_x(sess.model, ids))["logp"], ev)
            links = links.cpu().numpy()
            links[:, 0] += sl.start  # batch row -> document
            index.append(links)
            weight.append(w.cpu().numpy())
    return _link_list(np.concatenate(index), np.concatenate(weight))


def _check_link_list(sess: Session, links: dict[str, np.ndarray], where: str) -> None:
    """A strong-link list must have the dtypes of ``LINK_DTYPES``, one entry per link in every
    array, strictly increasing (document, head, t, s) and only admissible positions of the
    primary windows (``eval.link_min_query_pos``, ``eval.link_exclude_key0``, s <= t)."""
    ev, g, n_docs, T = sess.cfg.eval, sess.adapter.geometry, sess.pool.n_docs, sess.pool.seq_len
    _require(all(k in links for k in LINK_LIST_KEYS), f"{where} lacks arrays of {LINK_LIST_KEYS}")
    _require(all(links[k].dtype == LINK_DTYPES[k] and links[k].ndim == 1 and len(links[k]) == len(links["link_doc"])
                 for k in LINK_LIST_KEYS),
             f"{where}: the arrays of the strong-link list do not have the documented dtypes and one length")
    doc, head, t, s = (links[k].astype(np.int64) for k in ("link_doc", "link_head", "link_t", "link_s"))
    if len(doc) == 0:
        return
    _require(bool(doc.min() >= 0 and doc.max() < n_docs and head.max() < g.n_q_heads and s.min() >= 0
                  and (s <= t).all() and t.max() < T and t.min() >= ev.link_min_query_pos
                  and (not ev.link_exclude_key0 or s.min() >= 1)),
             f"{where}: a strong link lies outside the admissible positions of {n_docs} windows of {T} tokens")
    key = ((doc * g.n_q_heads + head) * T + t) * T + s
    _require(bool((np.diff(key) > 0).all()),
             f"{where}: the strong links are not strictly ordered by (document, head, t, s)")


def strong_link_list(sess: Session) -> tuple[dict[str, np.ndarray], str]:
    """All strong links of the primary windows (offset 0), ordered by document, head, query
    position t, key position s: ``{name: array}`` for the names of ``LINK_LIST_KEYS``
    (``link_weight`` the native attention weight, float32), and where they come from.

    "baselines": the list stored by ``run_baselines`` -- used whenever this session has
    baselines on file; they are checked (and recomputed when their two files do not belong
    together, ``RuntimeError`` when computed from other inputs) by ``run_baselines`` itself.
    "native_pass": no baselines on file; the list is computed in the same way from native
    passes over the primary windows (one batch of ``eval.batch_docs`` at a time) and not
    stored."""
    paths = sess.paths
    _check_session(sess)
    if not (paths.baselines_json.exists() or paths.baselines_npz.exists()):
        links = _native_link_list(sess)
        _check_link_list(sess, links, "the strong links of the native pass")
        return links, "native_pass"
    stored = run_baselines(sess)
    with np.load(paths.baselines_npz) as f:
        _require(all(k in f.files for k in LINK_LIST_KEYS), f"{paths.baselines_npz} lacks the strong-link list")
        links = {k: f[k] for k in LINK_LIST_KEYS}
        per_doc_head = f["strong_links_doc_head"][0]
    _check_link_list(sess, links, str(paths.baselines_npz))
    Hq = sess.adapter.geometry.n_q_heads
    counts = np.bincount(links["link_doc"].astype(np.int64) * Hq + links["link_head"], minlength=sess.pool.n_docs * Hq)
    _require(np.array_equal(counts.reshape(-1, Hq), per_doc_head) and stored.get("links_sha256") == links_sha256(links),
             f"{paths.baselines_npz}: the strong-link list does not agree with the link counts and the hash of "
             f"{paths.baselines_json}")
    return links, "baselines"


# ---------------------------------------------------------------------------- shard clusters
def shard_clusters(dec: torch.Tensor, cos_min: float) -> np.ndarray:
    """Shard clusters of every head from decoder rows ``dec`` ``[H, M, d_head]``.

    Two neurons of a head are connected when the cosine of their decoder rows is
    ``>= cos_min``; the connected components with at least two neurons are the clusters.
    Returns int16 ``[H, M]``: the cluster id of every neuron within its head (clusters are
    numbered from 0 in the order of their smallest neuron index), ``-1`` for singletons.  A
    neuron with a zero decoder row belongs to no cluster."""
    H, M, _ = dec.shape
    d = dec.double()
    unit = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-30)
    adjacent = (unit @ unit.transpose(1, 2) >= cos_min).cpu().numpy()  # [H, M, M]
    ids = np.full((H, M), -1, dtype=np.int16)
    for h in range(H):
        n_comp, label = connected_components(csr_matrix(adjacent[h]), directed=False)
        size = np.bincount(label, minlength=n_comp)
        first = np.full(n_comp, M)
        np.minimum.at(first, label, np.arange(M))
        multi = np.flatnonzero(size >= 2)
        rank = np.full(n_comp, -1)
        rank[multi[np.argsort(first[multi])]] = np.arange(multi.size)
        ids[h] = rank[label]
    return ids


def _cluster_membership(ids: np.ndarray, device: torch.device) -> torch.Tensor:
    """0/1 float32 ``[H, C, M]`` (C = largest number of clusters in a head; rows beyond a head's
    own clusters are zero): entry ``[h, c, m]`` is 1 when neuron m of head h is in cluster c."""
    n_max = int(ids.max()) + 1
    member = ids[:, None, :] == np.arange(n_max)[None, :, None]
    return torch.from_numpy(member.astype(np.float32)).to(device)


# ---------------------------------------------------------------------------- firing rates
class _Firing:
    """Online counts of firing neurons (activation > 0) of both sides of one arm.

    count[side]   ``[n_off, H, M]``     tokens of each offset's windows on which the neuron fires
    strat[side]   ``[n_strata, H, M]``  the same per position stratum, primary window only
    union[side]   ``[H, C]``            tokens of the primary window on which ANY neuron of a
                                        shard cluster fires
    stream[side]  ``[H, M]``            tokens of the held-out stream on which the neuron fires
    """

    def __init__(self, folded: FoldedQK, n_off: int, strata: np.ndarray, n_strata: int,
                 member: dict[str, torch.Tensor], device: torch.device) -> None:
        self.folded = folded
        self.strata = torch.from_numpy(np.asarray(strata)).long().to(device)
        self.member = member
        self.count, self.strat, self.union, self.stream = {}, {}, {}, {}
        for name in ("q", "k"):
            H, M = folded.side(name).n_heads, folded.side(name).n_neurons
            self.count[name] = torch.zeros(n_off, H, M, dtype=torch.long, device=device)
            self.strat[name] = torch.zeros(n_strata, H, M, dtype=torch.long, device=device)
            self.union[name] = torch.zeros(H, member[name].shape[1], dtype=torch.long, device=device)
            self.stream[name] = torch.zeros(H, M, dtype=torch.long, device=device)

    def _fired(self, name: str, x: torch.Tensor) -> torch.Tensor:
        fired = self.folded.side(name).forward_parts(x)[0] > 0  # [B, T, H, M]
        _require(fired.shape == (*x.shape[:2], *self.stream[name].shape),
                 f"unexpected activation shape {tuple(fired.shape)} on side {name}")
        return fired

    def add_windows(self, offset_index: int, x: torch.Tensor) -> None:
        """Layer inputs ``x`` ``[B, T, d_model]`` of evaluation windows of one offset."""
        for name in ("q", "k"):
            fired = self._fired(name, x)
            per_pos = fired.sum(0)  # [T, H, M]
            self.count[name][offset_index] += per_pos.sum(0)
            if offset_index > 0:
                continue
            self.strat[name].index_add_(0, self.strata, per_pos)
            member = self.member[name]
            if member.shape[1]:
                any_fires = torch.einsum("bthm,hcm->bthc", fired.to(member.dtype), member) > 0
                self.union[name] += any_fires.sum((0, 1))

    def add_stream(self, x: torch.Tensor) -> None:
        """Layer inputs of held-out stream sequences."""
        for name in ("q", "k"):
            self.stream[name] += self._fired(name, x).sum((0, 1))


def _rates_summary(rate: np.ndarray, rate_stratum: np.ndarray, rate_stream: np.ndarray, offsets: list[int],
                   thresholds: list[float]) -> dict:
    """JSON summary of one side from the stored float32 rates: ``rate`` ``[n_off, H, M]``,
    ``rate_stratum`` ``[n_strata, H, M]`` (NaN for a stratum without positions), ``rate_stream``
    ``[H, M]``.  Unless stated otherwise the numbers refer to the primary window (index 0) and
    to all neurons of all heads of the side.

    ``n_dead_stream`` counts the neurons that never fire on the held-out stream (the rates the
    cap is trained against), ``n_dead_eval`` those that never fire on the primary windows."""
    rate = rate.astype(np.float64)
    r0 = rate[0]
    populated = [not np.isnan(rs).any() for rs in rate_stratum]
    return {
        "mean": float(r0.mean()),
        "median_nonzero": _median(r0[r0 > 0]),
        "max": float(r0.max()),
        "n_dead_stream": int((rate_stream == 0).sum()),
        "n_dead_eval": int((r0 == 0).sum()),
        "n_neurons": int(r0.size),
        "active_per_token": float(r0.sum(-1).mean()),
        "n_dense": _n_dense(r0, thresholds),
        "by_offset": {str(off): {"mean": float(rate[oi].mean()), "n_dense": _n_dense(rate[oi], thresholds)}
                      for oi, off in enumerate(offsets)},
        "by_stratum": [float(rs.astype(np.float64).mean()) if ok else NAN
                       for rs, ok in zip(rate_stratum, populated)],
        "n_dense_by_stratum": {str(t): [_n_dense(rs, [t])[str(t)] if ok else NAN
                                        for rs, ok in zip(rate_stratum, populated)] for t in thresholds},
        "stream_val": {"mean": float(rate_stream.astype(np.float64).mean()),
                       "n_dense": _n_dense(rate_stream, thresholds)},
        "per_head": {"mean": [float(v) for v in r0.mean(-1)],
                     "n_dense": {str(t): [int(v) for v in (r0 >= t).sum(-1)] for t in thresholds}},
    }


def _shard_summary(ids: np.ndarray, union_rate: np.ndarray, dense_threshold: float, cos_min: float) -> dict:
    """JSON summary of the shard clusters of one side: ``ids`` ``[H, M]`` cluster ids,
    ``union_rate`` ``[H, C]`` float32 union firing rate per cluster (NaN padded)."""
    n_head = ids.max(axis=1).astype(np.int64) + 1
    union = union_rate.astype(np.float64)
    valid = ~np.isnan(union)
    dense = valid & (np.where(valid, union, 0.0) >= dense_threshold)
    return {
        "n_clusters": int(n_head.sum()),
        "n_dense_union": int(dense.sum()),
        "max_union_rate": float(union[valid].max()) if valid.any() else NAN,
        "per_head": {"n_clusters": [int(v) for v in n_head], "n_dense_union": [int(v) for v in dense.sum(1)]},
        "cos_threshold": float(cos_min),
        "dense_threshold": float(dense_threshold),
    }


# ---------------------------------------------------------------------------- credit on strong links
def _running_mean(v: torch.Tensor) -> torch.Tensor:
    """``v`` ``[T, d]`` -> ``[T, d]``: row ``t`` is the mean of rows ``0..t``."""
    steps = torch.arange(1, v.shape[0] + 1, device=v.device, dtype=v.dtype)
    return v.cumsum(0) / steps[:, None]


def _credit_batch(sess: Session, folded: FoldedQK, dq: torch.Tensor, dk: torch.Tensor,
                  agg: dict[str, torch.Tensor], docs: slice, ids: torch.Tensor,
                  links: dict[str, np.ndarray]) -> dict[str, torch.Tensor] | None:
    """The strong links ``links`` (the rows of ``strong_link_list`` whose document lies in
    ``docs``) of one batch of primary windows ``ids`` ``[B, T]``, the documents ``docs`` of the
    document axis.

    ``dq`` ``[Hq, M]`` / ``dk`` ``[Hk, M]`` are the dense sets as float64 0/1 masks.  Adds the
    links to the aggregates ``agg`` of ``_credit_pass`` in place and returns their per-link
    records (one tensor ``[L]`` per name of ``LINK_DTYPES``; links ordered by document, head,
    query position, key position), or ``None`` when the batch has no strong link.

    The model runs up to the layer only.  Of the replacement's attention only the scores and
    the RMSNorm denominators are kept, and the scores only until the centred score ``dl`` of
    every link is taken: no pattern of the batch is held while the key tensors and pair
    matrices are computed.

    ``dl_neurons`` of a link (for ``arith_*``) is ``dl`` minus the centred logit of the dense
    path, ``scaling * (<qn(t), kp(s) - mean_{p<=t} kp(p)> + <qp(t), k(s) - mean_{p<=t} k(p)>)``
    with ``qn`` / ``qp`` the neuron part / the path part of the query after the frozen
    post-operations at the forward pass's denominators (float64, from the float32
    activations), ``kp`` the same for the path part of the key and ``k = kn + kp`` the whole
    key; without a dense path it is ``dl``."""
    ev, model, ad, dev = sess.cfg.eval, sess.model, sess.adapter, sess.device
    g = ad.geometry
    B, T = ids.shape
    Hq, Mq, Mk = g.n_q_heads, folded.q.n_neurons, folded.k.n_neurons
    f64 = {"dtype": torch.float64, "device": dev}
    L = len(links["link_doc"])
    if L == 0:
        return None
    _require(int(links["link_doc"].min()) >= docs.start and int(links["link_doc"].max()) < docs.stop,
             f"strong links of other documents than {docs.start}..{docs.stop - 1} handed to their batch")
    b_idx, h_idx, t_idx, s_idx = (torch.from_numpy(links[k].astype(np.int64)).to(dev)
                                  for k in ("link_doc", "link_head", "link_t", "link_s"))
    b_idx = b_idx - docs.start
    weight = torch.from_numpy(links["link_weight"]).to(dev)
    group = b_idx * Hq + h_idx  # one group = the links of one (document, head)
    _require(bool((group[1:] >= group[:-1]).all()), "strong links are not ordered by (document, head)")
    group_ids, group_sizes = torch.unique_consecutive(group, return_counts=True)
    groups = list(zip(group_ids.tolist(), group_sizes.tolist()))

    x = ad.capture_x(model, ids)
    att = folded.attend(ad, x)
    scores, q_denom, k_denom = att["scores"], att["q_denom"], att["k_denom"]
    del att  # the log-pattern, the output and the post-processed queries and keys
    val = {k: torch.empty(L, **f64) for k in ("dl", "dl_neurons", "total", "abs", "pos", "dd", "ds", "sd")}
    start = 0
    for gid, n in groups:  # the centred scores; then the scores are released
        b, h = divmod(gid, Hq)
        span = slice(start, start + n)
        val["dl"][span] = credit.centred_logit(scores[b, h].double(), t_idx[span], s_idx[span])
        start += n
    del scores
    zq, _, path_q = folded.q.forward_parts(x)  # [B, T, Hq, Mq], path [B, T, Hq, d] or None
    zk, _, path_k = folded.k.forward_parts(x)  # [B, T, Hk, Mk]
    has_path = path_q is not None or path_k is not None
    agg["n_links"][docs] += torch.bincount(group, minlength=B * Hq).view(-1, Hq)

    cnt = {k: torch.empty(L, dtype=torch.long, device=dev) for k in ("n80", "nsuff")}
    positions = torch.arange(T, device=dev)
    start, key_owner = 0, None
    kt = kbar = k_path = k_path_mean = k_all = k_all_mean = None
    for gid, n in groups:
        b, h = divmod(gid, Hq)
        kh = g.q_to_k[h]
        doc = docs.start + b
        span = slice(start, start + n)
        tt, ss = t_idx[span], s_idx[span]
        zq_d, zk_d = zq[b, :, h].double(), zk[b, :, kh].double()
        q_den = None if q_denom is None else q_denom[b, :, h].double()
        k_den = None if k_denom is None else k_denom[b, :, kh].double()
        if key_owner != (b, kh):  # query heads that read the same key head share its tensors
            kt = kbar = k_path = k_path_mean = k_all = k_all_mean = None  # release the previous key head first
            kt, kbar = credit.key_tensors(ad, folded, kh, zk_d, k_den)
            if has_path:
                k_neuron = ad.post("k", zk_d @ folded.k.dec[kh].double(), denom=k_den, pos=positions)[0]
                k_path = (torch.zeros_like(k_neuron) if path_k is None
                          else ad.post("k", path_k[b, :, kh].double(), denom=k_den, pos=positions)[0])
                k_all = k_neuron + k_path
                k_path_mean, k_all_mean = _running_mean(k_path), _running_mean(k_all)
            key_owner = (b, kh)
        if has_path:
            q_den_t = None if q_den is None else q_den[tt]
            q_neuron = ad.post("q", zq_d[tt] @ folded.q.dec[h].double(), denom=q_den_t, pos=tt)[0]  # [n, d]
            dl_path = (q_neuron * (k_path[ss] - k_path_mean[tt])).sum(-1)
            if path_q is not None:
                q_path = ad.post("q", path_q[b, tt, h].double(), denom=q_den_t, pos=tt)[0]
                dl_path = dl_path + (q_path * (k_all[ss] - k_all_mean[tt])).sum(-1)
            val["dl_neurons"][span] = val["dl"][span] - g.scaling * dl_path
        else:
            val["dl_neurons"][span] = val["dl"][span]
        for c0 in range(0, n, ev.link_chunk):
            c1 = min(c0 + ev.link_chunk, n)
            C = credit.link_pair_matrix(ad, folded, h, zq_d, zk_d, q_den, k_den, tt[c0:c1], ss[c0:c1],
                                        kt=kt, kbar=kbar)
            _require(C.shape == (c1 - c0, Mq, Mk), f"unexpected pair-matrix shape {tuple(C.shape)}")
            m = credit.link_metrics(C)
            out = slice(start + c0, start + c1)
            val["total"][out], val["abs"][out], val["pos"][out] = m["total"], m["abs"], m["pos"]
            # n80 is undefined (-1) for a link without positive pair mass (the kernel says 0)
            cnt["n80"][out] = torch.where(m["pos"] > 0, m["n80_pos"], torch.full_like(m["n80_pos"], -1))
            cnt["nsuff"][out] = m["n_suff_net"]
            on_dense_keys = C @ dk[kh]  # [l, Mq]: sum over the dense key neurons
            dd = on_dense_keys @ dq[h]
            val["dd"][out] = dd
            val["sd"][out] = on_dense_keys.sum(1) - dd
            val["ds"][out] = C.sum(2) @ dq[h] - dd
            agg["credit_q"][doc, h] += m["cq"].sum(0)
            agg["credit_k"][doc, kh] += m["ck"].sum(0)
            agg["no_credit"][0] += (m["cq"].sum(1) == 0).sum()
            agg["no_credit"][1] += (m["ck"].sum(1) == 0).sum()
            del C, m
        start += n
    _require(start == L, "strong-link bookkeeping lost links")

    agg["sums"].index_add_(1, h_idx, torch.stack([val[k] for k in ("total", "dl", "dd", "ds", "sd")]))
    agg["abs_sums"].index_add_(1, h_idx, torch.stack([val[k].abs() for k in ("total", "dl", "dd", "ds", "sd")]))
    rel_err = (val["total"] - val["dl"]).abs() / val["dl"].abs().clamp_min(REL_ERR_FLOOR)
    agg["max_rel_err"] = torch.maximum(agg["max_rel_err"], rel_err.max())
    gap = (val["total"] - val["dl_neurons"]).abs()
    with_pairs = val["abs"] > 0
    agg["arith_max_abs"] = torch.maximum(agg["arith_max_abs"], gap.max())
    agg["arith_max_rel"] = torch.maximum(
        agg["arith_max_rel"], torch.where(with_pairs, gap / val["abs"].where(with_pairs, 1.0), 0.0).max())
    agg["arith_n_skipped"] += (~with_pairs).sum()
    if not bool(dq.any() or dk.any()):  # no dense neuron at all: the block sums are undefined
        for k in ("dd", "ds", "sd"):
            val[k] = torch.full((L,), NAN, **f64)
    return {
        "link_doc": docs.start + b_idx, "link_head": h_idx, "link_t": t_idx, "link_s": s_idx,
        "link_weight": weight,
        "link_dl": val["dl"], "link_total": val["total"], "link_abs": val["abs"], "link_pos": val["pos"],
        "link_n80": cnt["n80"], "link_nsuff": cnt["nsuff"],
        "link_dd": val["dd"], "link_ds": val["ds"], "link_sd": val["sd"],
    }


def _credit_pass(sess: Session, folded: FoldedQK, dense_q: torch.Tensor, dense_k: torch.Tensor,
                 links: dict[str, np.ndarray]) -> tuple[dict[str, torch.Tensor], dict[str, np.ndarray]]:
    """Pair credit of every strong link of the primary windows, ``links`` (``strong_link_list``).

    ``dense_q`` ``[Hq, M]`` / ``dense_k`` ``[Hk, M]`` (bool) are the dense sets of the block
    sums.  Returns the online aggregates over ALL links

    credit_q  ``[n_docs, Hq, M]``  sum over the document's links of head h of the query credit
                                   shares ``cq`` (float64)
    credit_k  ``[n_docs, Hk, M]``  the same for the key shares ``ck`` of the key head read by h
    n_links   ``[n_docs, Hq]``     number of links
    sums      ``[5, Hq]``          per head, sum over links of: total, dl, dd, ds, sd
    abs_sums  ``[5, Hq]``          per head, sum over links of the absolute values of the same
    max_rel_err                    max over links of ``|total - dl| / max(|dl|, REL_ERR_FLOOR)``
    arith_max_rel                  max over links with ``abs > 0`` of ``|total - dl_neurons| / abs``
                                   (0 if there is none)
    arith_max_abs                  max over links of ``|total - dl_neurons|`` (0 without links)
    arith_n_skipped                links with ``abs == 0``
    no_credit ``[2]``              links without a positive query / key credit (all-zero shares)

    and the per-link records (``LINK_DTYPES``) of all links, in the order of ``links``
    (document, head, query position, key position).  Per link: the identity and the native
    weight of ``links``, ``dl`` the centred score of the replacement's own
    forward pass, ``total`` / ``abs`` / ``pos`` / ``nsuff`` from ``credit.link_metrics``,
    ``n80`` from it where ``pos > 0`` and -1 elsewhere, and the block sums ``dd`` (dense query
    x dense key neurons), ``ds`` (dense x sparse), ``sd`` (sparse x dense) of the pair matrix
    (NaN when neither side has a dense neuron).  ``dl_neurons`` is ``dl`` without the terms of
    the dense path (``_credit_batch``).

    ``arith_max_rel`` is the preregistered Credit-Arithmetik check (``abs`` = sum |C|).
    ``max_rel_err`` (``identity_max_rel_err`` of the JSON) is a rounding diagnostic: ``dl``
    comes from the float32 scores of the forward pass, ``total`` from float64 pair matrices of
    the same float32 activations, so without a dense path ``|total - dl|`` is the rounding of
    the scores (about 1e-7 of their magnitude).  Divided by ``|dl|`` and maximised over links it
    grows with the number of links wherever a link's ``|dl|`` is small, which a perturbed or
    trained arm can have at a native strong link (tiny Qwen3, perturbed arm, 40 documents of
    128 tokens, 14941 links: 1.7e-3 from one link with ``|dl|`` = 1e-4).  It is held against a
    fixed bound only for the exact-identity known answer, where the scores are the native ones
    and every strong link has ``dl >= log((t + 1) * w)`` (Jensen; ``w`` its native weight),
    i.e. at least ``log((link_min_query_pos + 1) * link_min_weight)``.

    One batch of ``eval.batch_docs`` documents is held at a time; the rotary tables are the
    session adapter's (one per dtype)."""
    ev, pool, dev = sess.cfg.eval, sess.pool, sess.device
    g = sess.adapter.geometry
    Hq, Hk, Mq, Mk = g.n_q_heads, g.n_k_heads, folded.q.n_neurons, folded.k.n_neurons
    n_docs, T = pool.n_docs, pool.seq_len
    _require(Hq <= np.iinfo(LINK_DTYPES["link_head"]).max and T <= np.iinfo(LINK_DTYPES["link_t"]).max,
             f"{Hq} heads / {T} positions do not fit the dtypes of the per-link records")
    _require(dense_q.shape == (Hq, Mq) and dense_k.shape == (Hk, Mk), "dense sets do not match the arm")
    f64 = {"dtype": torch.float64, "device": dev}
    agg = {
        "credit_q": torch.zeros(n_docs, Hq, Mq, **f64),
        "credit_k": torch.zeros(n_docs, Hk, Mk, **f64),
        "n_links": torch.zeros(n_docs, Hq, dtype=torch.long, device=dev),
        "sums": torch.zeros(5, Hq, **f64),
        "abs_sums": torch.zeros(5, Hq, **f64),
        "max_rel_err": torch.zeros((), **f64),
        "arith_max_rel": torch.zeros((), **f64),
        "arith_max_abs": torch.zeros((), **f64),
        "arith_n_skipped": torch.zeros((), dtype=torch.long, device=dev),
        "no_credit": torch.zeros(2, dtype=torch.long, device=dev),
    }
    dq, dk = dense_q.double(), dense_k.double()
    _check_link_list(sess, links, "the strong-link list of the credit pass")
    records: list[dict[str, np.ndarray]] = []
    for sl, ids in measure.batches(pool.eval_windows(0), ev.batch_docs, dev):
        lo, hi = np.searchsorted(links["link_doc"], [sl.start, sl.stop])  # the list is ordered by document
        rec = _credit_batch(sess, folded, dq, dk, agg, sl, ids, {k: v[lo:hi] for k, v in links.items()})
        if rec is not None:
            records.append({k: rec[k].cpu().numpy().astype(dt) for k, dt in LINK_DTYPES.items()})

    per_link = {k: (np.concatenate([r[k] for r in records]) if records else np.zeros(0, dtype=dt))
                for k, dt in LINK_DTYPES.items()}
    _require(len(per_link["link_doc"]) == int(agg["n_links"].sum()) == len(links["link_doc"]),
             "per-link records, link counts and the strong-link list disagree")
    _require(all(np.array_equal(per_link[k], links[k]) for k in LINK_LIST_KEYS),
             "the per-link records are not those of the strong-link list, in its order")
    return agg, per_link


def _credit_side(credit_doc: np.ndarray, n_links: int, rate0: np.ndarray, n_no_credit: int,
                 thresholds: list[float]) -> dict:
    """Source summaries of one side.  ``credit_doc`` ``[n_docs, H, M]`` summed credit shares
    (float64), ``rate0`` ``[H, M]`` stored firing rates of the primary window, ``n_links`` all
    strong links, ``n_no_credit`` those without positive mass on this side.

    The pooled credit handed to ``credit.credit_summary`` is ``credit_doc.sum(0) / n_links``
    (as before decision 3 was written down, so that the stored numbers do not move in the last
    bit); ``credit_summary`` divides it by its own sum, so the effective denominator is
    ``dense_credit_denominator = credit_doc.sum()``.  Every link with positive mass on this side
    adds shares summing to 1 and a link without adds nothing, so that sum is the number of
    links with positive mass on this side (``n_links_positive_mass = n_links - n_no_credit``,
    up to rounding) and ``dense_credit[t]`` is the mean over those links of the share of the
    neurons with rate >= t (``DENSE_CREDIT_NORMALISATION``; NaN without such a link).
    ``per_head`` is the dense share WITHIN each head's credit (NaN for a head without credit)."""
    p = torch.from_numpy(credit_doc.sum(0) / max(n_links, 1))
    rate = torch.from_numpy(rate0)
    heads = [credit.credit_summary(p[h], rate[h], thresholds)["dense_credit"] for h in range(p.shape[0])]
    r0 = rate0.astype(np.float64)
    return {
        **credit.credit_summary(p, rate, thresholds),
        "dense_credit_denominator": float(credit_doc.sum()),
        "n_links_positive_mass": int(n_links) - int(n_no_credit),
        "dense_credit_normalisation": DENSE_CREDIT_NORMALISATION,
        "median_rate_nonzero": _median(r0[r0 > 0]),
        "n_links_no_credit": int(n_no_credit),
        "per_head": {"dense_credit": {str(t): [float(d[str(t)]) for d in heads] for t in thresholds}},
    }


def _guarded_ratio(num: np.ndarray, den: np.ndarray, den_abs: np.ndarray) -> np.ndarray:
    """``num / den`` (float64, elementwise), NaN where ``|den| < RATIO_GUARD_REL * den_abs``
    (``den_abs`` = the sum of the absolute values of the terms whose sum is ``den``) and where
    ``den_abs`` is 0."""
    num, den, den_abs = (np.asarray(a, dtype=np.float64) for a in (num, den, den_abs))
    defined = (np.abs(den) >= RATIO_GUARD_REL * den_abs) & (den_abs > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(defined, num / np.where(defined, den, 1.0), np.nan)


def _credit_summary(agg: dict[str, np.ndarray], per_link: dict[str, np.ndarray], rate0: dict[str, np.ndarray],
                    any_dense: bool, has_dense_path: bool, n_docs: int, cap: int, seed: int,
                    thresholds: list[float]) -> tuple[dict, dict[str, np.ndarray]]:
    """JSON credit block and the per-link arrays that are stored.

    Sums, counts, credit, the arithmetic check and the identity error use ALL links, as do the
    counts of undefined per-link values (``n80_undefined``: no positive pair mass;
    ``n_suff_undefined``: total <= 0; ``cancellation_undefined``: stored ``link_total == 0``).
    Medians over links use the per-link records and leave the undefined values out; when more
    than ``cap`` links occurred, a uniformly random subset of ``cap`` records is stored, drawn by
    a generator seeded with the seed from the number of links alone, and the medians are taken
    over that subset (``links_subsampled``, ``medians_over``).

    ``arith_max_rel`` / ``arith_max_abs`` / ``arith_n_skipped``: the preregistered
    Credit-Arithmetik check (``_credit_pass``); ``arith_max_rel`` is NaN when no link has pairs,
    ``arith_max_abs`` when there is no link.  ``identity_max_rel_err`` is the rounding
    diagnostic ``max_rel_err`` of ``_credit_pass`` (None for arms with a dense path, whose pairs
    do not carry the whole score).

    ``pair_share_ratio`` (sum of totals over sum of centred scores, pooled and per head) and
    ``block_share`` (block sums over the sum of totals) are NaN where the denominator is below
    ``RATIO_GUARD_REL`` times the sum of its terms' absolute values;
    ``pair_share_ratio_heads_undefined`` counts the heads with links whose ratio this makes
    NaN."""
    n_links_head = agg["n_links"].sum(0)
    n_links = int(n_links_head.sum())
    Hq = n_links_head.shape[0]
    undefined = {
        "n80_undefined": int((per_link["link_n80"] < 0).sum()),
        "n_suff_undefined": int((per_link["link_nsuff"] < 0).sum()),
        "cancellation_undefined": int((per_link["link_total"] == 0).sum()),
    }
    subsampled = n_links > cap
    if subsampled:
        keep = np.sort(np.random.default_rng(seed).choice(n_links, size=cap, replace=False))
        per_link = {k: v[keep] for k, v in per_link.items()}

    head = per_link["link_head"]
    total, dl = per_link["link_total"].astype(np.float64), per_link["link_dl"].astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        per_link_values = {
            "cancellation_median": np.where(total != 0, per_link["link_abs"].astype(np.float64) / np.abs(total),
                                            np.nan),
            "n80_pos_median": np.where(per_link["link_n80"] >= 0, per_link["link_n80"], np.nan),
            "n_suff_net_median": np.where(per_link["link_nsuff"] >= 0, per_link["link_nsuff"], np.nan),
            "pair_share_median": total / dl,
        }
    sums, abs_sums = agg["sums"], agg["abs_sums"]  # [5, Hq]: total, dl, dd, ds, sd
    share_head = _guarded_ratio(sums[0], sums[1], abs_sums[1])
    pair_share_ratio = float(_guarded_ratio(sums[0].sum(), sums[1].sum(), abs_sums[1].sum()))
    blocks = _guarded_ratio(sums[2:].sum(1), sums[0].sum(), abs_sums[0].sum())  # dd, ds, sd over total

    out = {
        "n_links": n_links,
        "n_links_head": [int(v) for v in n_links_head],
        "links_per_doc": float(n_links / n_docs),
        "links_subsampled": bool(subsampled),
        "n_link_records": int(len(head)),
        "medians_over": "kept_subset" if subsampled else "all_links",
        "arith_max_rel": float(agg["arith_max_rel"]) if n_links > int(agg["arith_n_skipped"]) else NAN,
        "arith_max_abs": float(agg["arith_max_abs"]) if n_links else NAN,
        "arith_n_skipped": int(agg["arith_n_skipped"]),
        "identity_max_rel_err": None if has_dense_path else (float(agg["max_rel_err"]) if n_links else NAN),
        "pair_share_ratio": pair_share_ratio,
        "pair_share_ratio_heads_undefined": int(((n_links_head > 0) & np.isnan(share_head)).sum()),
        **undefined,
        **{name: _median(v) for name, v in per_link_values.items()},
        "per_head": {
            **{name: [_median(v[head == h]) for h in range(Hq)]
               for name, v in per_link_values.items() if name != "pair_share_median"},
            "pair_share_ratio": [float(v) for v in share_head],
        },
        "q": _credit_side(agg["credit_q"], n_links, rate0["q"], int(agg["no_credit"][0]), thresholds),
        "k": _credit_side(agg["credit_k"], n_links, rate0["k"], int(agg["no_credit"][1]), thresholds),
        "block_share": ({"dd": float(blocks[0]), "ds": float(blocks[1]), "sd": float(blocks[2]),
                         "ss": float(1.0 - blocks.sum())} if any_dense else None),
    }
    if n_links == 0:
        out["skipped"] = "no strong links"
    return out, per_link


# ---------------------------------------------------------------------------- one arm
def _check_weights(folded: FoldedQK, spec: ArmSpec, g: Geometry) -> None:
    """The stored weights must be what the config says this arm is."""
    _require(folded.activation == spec.activation,
             f"arm {spec.name}: weights have activation {folded.activation!r}, the config says {spec.activation!r}")
    M = 2 * g.d_head + spec.extra_neurons
    for name, side, H in (("q", folded.q, g.n_q_heads), ("k", folded.k, g.n_k_heads)):
        where = f"arm {spec.name}, side {name}"
        _require(tuple(side.W.shape) == (H, M, g.d_model) and tuple(side.b.shape) == (H, M)
                 and tuple(side.dec.shape) == (H, M, g.d_head),
                 f"{where}: weight shapes {tuple(side.W.shape)}, {tuple(side.b.shape)}, {tuple(side.dec.shape)} "
                 f"do not match {H} heads x {M} neurons, d_model {g.d_model}, d_head {g.d_head}")
        _require((side.dp_bias is not None) == spec.static_bias,
                 f"{where}: static bias in the weights does not match the config")
        _require((side.dp_A is None) == (side.dp_B is None), f"{where}: incomplete low-rank path")
        rank = 0 if side.dp_A is None else side.dp_A.shape[1]
        _require(rank == spec.dense_rank, f"{where}: low-rank path of rank {rank}, the config says {spec.dense_rank}")
        for tensor in (side.W, side.b, side.dec, side.dp_bias, side.dp_A, side.dp_B):
            _require(tensor is None or bool(torch.isfinite(tensor).all()), f"{where}: non-finite weights")


def _n_parameters(sess: Session, seed: int, arm: str, meta: dict[str, str]) -> int | None:
    """Trainable parameters of the arm as recorded by the training stage: from the metadata of
    the weights file, else from the arm's ``meta.json``; ``None`` when neither records it."""
    if "n_parameters" in meta:
        return int(meta["n_parameters"])
    meta_json = sess.paths.arm_meta(seed, arm)
    if meta_json.exists():
        stored = read_json(meta_json)
        if "n_parameters" in stored:
            return int(stored["n_parameters"])
    return None


def _noise_recheck(sess: Session, folded: FoldedQK, kl_next_doc: np.ndarray, kl_attn_doc: np.ndarray) -> dict:
    """The measuring chain must not depend on batch composition.

    ``kl_next_doc`` / ``kl_attn_doc`` ``[n_docs]`` are the per-document means of the primary
    window measured with batch size ``batch_docs``.  The first ``2 * batch_docs`` documents are
    measured again with batch size ``noise_batch_sizes[1]``; reported are the maximum and mean
    absolute difference of the per-document means between the two batch compositions."""
    ev, pool, dev = sess.cfg.eval, sess.pool, sess.device
    batch_a, batch_b = ev.batch_docs, int(ev.noise_batch_sizes[1])
    n = min(2 * batch_a, pool.n_docs)
    out = {"n_docs": n, "batch_sizes": [batch_a, batch_b]}
    keys = ("kl_next_max_abs_diff", "kl_attn_max_abs_diff", "kl_next_mean_abs_diff", "kl_attn_mean_abs_diff")
    if _batch_starts(n, batch_a) == _batch_starts(n, batch_b):
        return {**out, **{k: NAN for k in keys}, "skipped": "both batch sizes give the same batch composition"}
    again_next, again_attn = [], []
    for _, ids in measure.batches(pool.eval_windows(0, n_docs=n), batch_b, dev):
        fid = _fidelity_batch(sess, folded, ids)
        again_next.append(fid["kl_next"].mean(1))
        again_attn.append(fid["kl_attn"].mean((1, 2)))
    d_next = np.abs(torch.cat(again_next).cpu().numpy() - kl_next_doc[:n])
    d_attn = np.abs(torch.cat(again_attn).cpu().numpy() - kl_attn_doc[:n])
    return {**out, "kl_next_max_abs_diff": float(d_next.max()), "kl_attn_max_abs_diff": float(d_attn.max()),
            "kl_next_mean_abs_diff": float(d_next.mean()), "kl_attn_mean_abs_diff": float(d_attn.mean())}


def _evaluate(sess: Session, seed: int, arm: str, links: dict[str, np.ndarray] | None, links_from: str | None
              ) -> tuple[dict, dict[str, np.ndarray]]:
    """One arm (``evaluate_arm``); ``links`` / ``links_from`` from ``strong_link_list`` (None for
    an arm without firing, which has no credit pass)."""
    t0 = time.time()
    cfg, ev, pool, model, ad, dev = sess.cfg, sess.cfg.eval, sess.pool, sess.model, sess.adapter, sess.device
    g = ad.geometry
    spec = cfg.arm(arm)
    weights = sess.paths.weights(seed, arm)
    weights_sha = sha256_file(weights)
    folded, meta = load_folded(str(weights), dev)
    _check_weights(folded, spec, g)
    relu = folded.activation == "relu"
    skipped = {"skipped": "identity activation"}

    offsets = list(cfg.data.eval_offsets)
    thresholds = list(ev.dense_thresholds)
    n_off, n_docs, T, Hq = len(offsets), pool.n_docs, pool.seq_len, g.n_q_heads
    strata = measure.strata_index(T, ev.early_pos_edges)
    n_strata = len(ev.early_pos_edges) + 1
    sides = ("q", "k")

    # ---- shard clusters (weights only; their union firing is counted in pass 1)
    cluster, firing = {}, None
    if relu:
        cluster = {s: shard_clusters(folded.side(s).dec, ev.cluster_cos) for s in sides}
        firing = _Firing(folded, n_off, strata, n_strata,
                         {s: _cluster_membership(cluster[s], dev) for s in sides}, dev)

    # ---- pass 1: fidelity and firing rates, every offset
    kl_next_tok = _nan(n_off, n_docs, T)
    kl_attn_tok = _nan(n_off, n_docs, T)
    kl_attn_doc_head = _nan(n_off, n_docs, Hq)
    ce_native_doc = _nan(n_off, n_docs)
    ce_replaced_doc = _nan(n_off, n_docs)
    out_nmse_doc = _nan(n_off, n_docs)
    for oi, off in enumerate(offsets):
        for sl, ids in measure.batches(pool.eval_windows(off), ev.batch_docs, dev):
            fid = _fidelity_batch(sess, folded, ids)
            kl_next_tok[oi, sl] = fid["kl_next"].cpu().numpy()
            kl_attn_tok[oi, sl] = fid["kl_attn"].mean(1).cpu().numpy()
            kl_attn_doc_head[oi, sl] = fid["kl_attn"].mean(2).cpu().numpy()
            ce_native_doc[oi, sl] = fid["ce_native"].cpu().numpy()
            ce_replaced_doc[oi, sl] = fid["ce_replaced"].cpu().numpy()
            out_nmse_doc[oi, sl] = fid["out_nmse"].cpu().numpy()
            if firing is not None:
                firing.add_windows(oi, fid["x"])
    ce_delta_doc = ce_replaced_doc - ce_native_doc

    fidelity = {
        str(off): {
            "kl_next": float(kl_next_tok[oi].mean()),
            "kl_attn": float(kl_attn_tok[oi].mean()),
            "ce_native": float(ce_native_doc[oi].mean()),
            "ce_replaced": float(ce_replaced_doc[oi].mean()),
            "ce_delta": float(ce_delta_doc[oi].mean()),
            "out_nmse": float(out_nmse_doc[oi].mean()),
            "kl_next_by_stratum": _stratum_means(kl_next_tok[oi], strata, n_strata),
            "kl_attn_by_stratum": _stratum_means(kl_attn_tok[oi], strata, n_strata),
            "kl_attn_head": [float(v) for v in kl_attn_doc_head[oi].mean(0)],
        } for oi, off in enumerate(offsets)
    }
    arrays: dict[str, np.ndarray] = {
        "kl_next_tok": kl_next_tok.astype(np.float32),
        "kl_attn_tok": kl_attn_tok.astype(np.float32),
        "kl_attn_doc_head": kl_attn_doc_head.astype(np.float32),
        "ce_delta_doc": ce_delta_doc.astype(np.float32),
        "out_nmse_doc": out_nmse_doc.astype(np.float32),
    }
    noise_recheck = _noise_recheck(sess, folded, kl_next_tok[0].mean(1), kl_attn_doc_head[0].mean(1))
    result = {
        "seed": seed, "arm": arm, "arm_spec": dataclasses.asdict(spec), "weights_sha256": weights_sha,
        "n_docs": n_docs, "seq_len": T, "offsets": offsets,
        "n_parameters": _n_parameters(sess, seed, arm, meta),
        "fidelity": fidelity, "noise_recheck": noise_recheck,
        "rates": skipped, "credit": skipped, "shards": skipped,
    }
    if firing is None:
        result["timing_s"] = float(time.time() - t0)
        return result, arrays

    # ---- firing rates on the held-out stream (once)
    stream = pool.stream_val_ids()
    for _, ids in measure.batches(stream, ev.batch_docs, dev):
        firing.add_stream(ad.capture_x(model, ids))

    n_tokens = n_docs * T
    stratum_tokens = n_docs * np.bincount(strata, minlength=n_strata).astype(np.float64)
    rate, rates_json, shards_json = {}, {}, {}
    for s in sides:
        rate[s] = (firing.count[s].cpu().numpy() / n_tokens).astype(np.float32)
        with np.errstate(divide="ignore", invalid="ignore"):
            rate_stratum = (firing.strat[s].cpu().numpy() / stratum_tokens[:, None, None]).astype(np.float32)
        rate_stream = (firing.stream[s].cpu().numpy() / stream.numel()).astype(np.float32)
        union = (firing.union[s].cpu().numpy() / n_tokens).astype(np.float32)
        union[np.arange(union.shape[1])[None, :] > cluster[s].max(axis=1, keepdims=True)] = np.nan
        arrays.update({f"rate_{s}": rate[s], f"rate_{s}_stratum": rate_stratum, f"rate_{s}_stream": rate_stream,
                       f"cluster_{s}": cluster[s], f"cluster_{s}_union": union})
        rates_json[s] = _rates_summary(rate[s], rate_stratum, rate_stream, offsets, thresholds)
        shards_json[s] = _shard_summary(cluster[s], union, ev.dense_primary, ev.cluster_cos)

    # ---- pass 2: credit on the strong links of the primary windows
    _require(links is not None, f"arm {arm} fires (ReLU) but no strong-link list was given")
    dense = {s: torch.from_numpy(rate[s][0].astype(np.float64) >= ev.dense_primary).to(dev) for s in sides}
    agg_t, per_link = _credit_pass(sess, folded, dense["q"], dense["k"], links)
    agg = {k: v.cpu().numpy() for k, v in agg_t.items()}
    credit_json, per_link = _credit_summary(
        agg, per_link, {s: rate[s][0] for s in sides}, any_dense=bool(dense["q"].any() or dense["k"].any()),
        has_dense_path=spec.has_dense_path, n_docs=n_docs, cap=ev.max_link_records, seed=seed,
        thresholds=thresholds)
    credit_json["links_from"] = links_from
    arrays.update({"credit_q_doc": agg["credit_q"].astype(np.float32),
                   "credit_k_doc": agg["credit_k"].astype(np.float32),
                   "n_links_doc_head": agg["n_links"].astype(np.int32), **per_link})
    result.update(rates=rates_json, credit=credit_json, shards=shards_json)
    result["timing_s"] = float(time.time() - t0)
    return result, arrays


def evaluate_arm(sess: Session, seed: int, arm: str, force: bool = False) -> dict:
    """Evaluate the stored weights of one (seed, arm); see the module docstring.

    Writes ``sess.paths.eval_npz(seed, arm)`` and then ``sess.paths.eval_json(seed, arm)``
    (with the SHA-256 of the NPZ in it) and returns the stored JSON content.  An arm with ReLU
    neurons takes its strong links from ``strong_link_list`` (the stored baselines' list when
    there are baselines; a stale one raises its ``RuntimeError``).  An existing result is
    returned unchanged unless ``force`` -- but only if the NPZ is the one the JSON records
    (otherwise both are recomputed) and it was computed for this session's config and token
    pool, by the code at hand, from the weights file that is there now and (ReLU) from the
    strong-link list at hand; otherwise a ``RuntimeError`` asks for ``force=True``."""
    return _evaluate_arm(sess, seed, arm, force)[0]


def _evaluate_arm(sess: Session, seed: int, arm: str, force: bool) -> tuple[dict, bool]:
    """``evaluate_arm``, and whether the result was computed (True) or the stored one returned."""
    paths = sess.paths
    weights = paths.weights(seed, arm)
    if not weights.exists():
        raise FileNotFoundError(f"no weights for seed {seed}, arm {arm}: {weights}")
    _check_session(sess)
    inputs = {"weights_sha256": sha256_file(weights), "code_sha256": _code_sha256(sess)}
    links = links_from = None
    if sess.cfg.arm(arm).activation == "relu":
        links, links_from = strong_link_list(sess)
        inputs["links_sha256"] = links_sha256(links)
    json_path, npz_path = paths.eval_json(seed, arm), paths.eval_npz(seed, arm)
    if not force:
        stored = _stored_result(json_path, npz_path, f"the evaluation of seed {seed}, arm {arm}", sess, **inputs)
        if stored is not None:
            return stored, False
    with precision.measurement_mode():
        result, arrays = _evaluate(sess, seed, arm, links, links_from)
    atomic_save_npz(npz_path, **arrays)
    write_json(json_path, {**sess.stamp(), **inputs, "npz_sha256": sha256_file(npz_path), **result})
    primary = result["fidelity"]["0"]
    log(f"eval seed {seed} arm {arm}: kl_next {primary['kl_next']:.3e}, kl_attn {primary['kl_attn']:.3e}, "
        f"{result['credit'].get('n_links', 0)} strong links, {result['timing_s']:.1f} s")
    return read_json(json_path), True


def run_evaluation(sess: Session, seeds=None, arms=None, force: bool = False,
                   force_baselines: bool | None = None) -> dict:
    """Baselines, then ``evaluate_arm`` for every planned (seed, arm) whose weights exist and
    that ran.

    The baselines are ``run_baselines(sess, force=force_baselines)``; ``force_baselines=None``
    (the default) means "as ``force``", so that a forced evaluation recomputes the baselines
    together with the arms.  ``force_baselines=False`` with ``force=True`` recomputes the arms
    and only checks the stored baselines (``run_baselines`` without force: returned if they belong
    to this session and code, recomputed if their NPZ is not the recorded one, ``RuntimeError``
    if they were computed from other inputs) -- what a process of one seed does after the
    baselines process of a fan-out over GPUs has recomputed them, so that the baselines have one
    writer (``dauerfeuer/cli.py``, ``--baselines-from-fan-out``).

    ``seeds`` / ``arms`` (arm names) default to all of the config; a seed or arm the config does
    not have, and a ``force_baselines`` that is neither None nor a bool, raise ``ValueError``
    before anything runs.  A pair that the config does not plan (``cfg.planned(seed, arm)`` is
    False: the arm's ``seeds`` leave the seed out) is left out.  A planned pair whose
    ``meta.json`` records that the arm did not run (``diverged`` or ``not_trained``:
    ``session.arm_not_run``; docs/praeregistrierung.md, sections 4 and 12) is skipped with a log
    line and never fails the stage.  Returns ``{"evaluated": [...], "skipped": [...],
    "missing_weights": [...], "not_planned": [...], "skipped_not_run": [...]}`` with ``[seed,
    arm]`` entries in the order of ``seeds`` and ``arms``: ``skipped`` are the pairs whose stored
    result was returned (``force`` not set), ``missing_weights`` the planned pairs without a
    weights file that did not record not running, ``not_planned`` the pairs left out because the
    config does not plan them -- listed only when ``seeds`` or ``arms`` is given (empty when both
    take their defaults) -- and ``skipped_not_run`` the planned pairs that did not run."""
    cfg, paths = sess.cfg, sess.paths
    _require(force_baselines is None or isinstance(force_baselines, bool),
             f"force_baselines must be None (as force) or a bool, got {force_baselines!r}")
    explicit = seeds is not None or arms is not None
    seeds = list(cfg.seeds) if seeds is None else list(seeds)
    known = [a.name for a in cfg.arms]
    arms = known if arms is None else list(arms)
    unknown = [a for a in arms if a not in known]
    _require(not unknown, f"unknown arms {unknown} (the config has {known})")
    unknown_seeds = [s for s in seeds if s not in cfg.seeds]
    _require(not unknown_seeds, f"seeds {unknown_seeds} are not in the config (config seeds: {list(cfg.seeds)})")
    run_baselines(sess, force=force if force_baselines is None else force_baselines)
    summary: dict[str, list] = {"evaluated": [], "skipped": [], "missing_weights": [], "not_planned": [],
                                "skipped_not_run": []}
    for seed in seeds:
        for arm in arms:
            if not cfg.planned(seed, arm):
                if explicit:
                    summary["not_planned"].append([seed, arm])
                continue
            state = arm_not_run(paths, seed, arm)
            if state is not None:
                log(f"evaluate seed {seed} arm {arm}: skipped, {not_run_text(state)}; the arm has not run "
                    "(docs/praeregistrierung.md, sections 4 and 12)")
                summary["skipped_not_run"].append([seed, arm])
                continue
            if not paths.weights(seed, arm).exists():
                summary["missing_weights"].append([seed, arm])
                continue
            computed = _evaluate_arm(sess, seed, arm, force)[1]
            summary["evaluated" if computed else "skipped"].append([seed, arm])
    return summary
