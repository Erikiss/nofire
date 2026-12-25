"""Baselines and per-arm evaluation on the held-out evaluation documents.

Entry points

``run_baselines``   the native model only: per-token surprisal and prior entropy, strong links,
                    attention entropy, the numerical noise floor of the measuring chain, the
                    two scales against which every KL is read (mean ablation for the next-token
                    KL, uniform attention for the attention KL), the float32-versus-float64 KL
                    control and the exact-identity known answer.
``evaluate_arm``    one trained replacement: fidelity, firing rates, shard clusters and the
                    credit of neuron pairs on strong links (definitions of the source, see
                    ``dauerfeuer/credit.py``).
``run_evaluation``  the baselines, then every (seed, arm) whose weights exist.

Conventions

* Windows are ``pool.eval_windows(offset)`` for every offset of ``cfg.data.eval_offsets``.
  Offset 0 (the document start) must be listed first and is the primary window: position
  strata of the firing rates, shard clusters, credit and every "dense" set refer to it.
  Arrays indexed by offset have the offsets on axis 0 in config order; document axes follow
  ``pool.eval_docs``.
* Every model pass is float32 without autocast, with IEEE float32 products: for the duration
  of a measurement the float32 matmul precision is "highest" and TF32 is off, whatever the
  calling process had set (``_measurement_mode``; under "medium" oneDNN would multiply float32
  matrices in bfloat16 on CPU).  KL divergences come from ``dauerfeuer/measure.py`` (float64
  from logits) and are evaluated one document at a time, which bounds the float64 temporaries.
* The forward passes of one batch of ``cfg.eval.batch_docs`` windows are held at a time, with
  at most two logits tensors (native and modified model; in the noise floor one batch of each
  of the two passes).
* "Mean over all tokens" is the mean over the documents and over all ``seq_len`` positions of
  the window.  Cross-entropies are means over the ``seq_len - 1`` predicted tokens.
* Firing rates are stored as float32.  A neuron is dense at threshold ``tau`` when the stored
  rate, read as float64, is ``>= tau`` -- the comparison ``credit.credit_summary`` makes, so
  that the JSON numbers, the stored arrays and later stages agree on the dense sets.
* Pair matrices are computed in float64 from the float32 activations, scores and RMSNorm
  denominators of the replacement's own forward pass.  The result entry
  ``identity_max_rel_err`` (under ``credit``) compares their sums with the centred float32
  scores: a float32 rounding diagnostic that grows with the number of links, not a scale-free
  check of the pair arithmetic (see ``_credit_pass``).
* Arms with identity activation (the linear control) have no firing: their result files hold
  the fidelity part only, ``rates``, ``credit`` and ``shards`` are recorded as skipped and the
  corresponding arrays are absent from the NPZ file.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import time
from typing import Callable, Iterator

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from . import credit, losses, measure
from .adapters.base import AttentionAdapter, Geometry
from .config import ArmSpec
from .init_ica import build_student, fit_basis
from .neurons import FoldedQK, load_folded
from .session import Session
from .utils import atomic_save_npz, log, read_json, sha256_file, write_json

# Both constants are fixed by the work package, not tunable.
IDENTITY_CALIB_TOKENS = 100_000  # most calibration tokens used for the exact-identity known answer
REL_ERR_FLOOR = 1e-6  # floor of |dl| in ``identity_max_rel_err``

NAN = float("nan")

# Per-link records of the credit pass: name -> dtype of the stored array.
LINK_DTYPES = {
    "link_doc": np.int32, "link_head": np.uint8, "link_t": np.int16, "link_s": np.int16,
    "link_weight": np.float32, "link_dl": np.float32, "link_total": np.float32, "link_abs": np.float32,
    "link_pos": np.float32, "link_n80": np.int32, "link_nsuff": np.int32,
    "link_dd": np.float32, "link_ds": np.float32, "link_sd": np.float32,
}


# ---------------------------------------------------------------------------- small helpers
def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _read_switch(getter: Callable[[], object]) -> object:
    """``getter()``, or None where torch refuses to report the value (versions with per-backend
    float32 settings derive the legacy switches from them and raise while they disagree)."""
    try:
        return getter()
    except RuntimeError:
        return None


def _fp32_backend_settings() -> dict[str, object]:
    """The per-backend float32 precision settings of this torch version, by name: the objects
    under ``torch.backends`` with an ``fp32_precision`` attribute for matrix products on cuBLAS
    and on oneDNN (CPU), cuDNN convolutions and cuDNN recurrent layers.  Empty for versions
    without per-backend settings, where the legacy switches are the only ones."""
    found = {}
    for name in ("cuda.matmul", "mkldnn.matmul", "cudnn.conv", "cudnn.rnn"):
        obj = torch.backends
        for part in name.split("."):
            obj = getattr(obj, part, None)
        if obj is not None and hasattr(obj, "fp32_precision"):
            found[name] = obj
    return found


def _reduced_precision_left() -> dict[str, object]:
    """Settings that still allow float32 products in reduced precision (empty when none does):
    a per-backend matrix-product setting other than "ieee", where torch has per-backend
    settings, else a float32 matmul precision other than "highest"; and either TF32 switch on."""
    left: dict[str, object] = {}
    backends = _fp32_backend_settings()
    for name, obj in backends.items():
        if name.endswith(".matmul") and obj.fp32_precision != "ieee":
            left[name] = obj.fp32_precision
    if not backends and torch.get_float32_matmul_precision() != "highest":
        left["float32_matmul_precision"] = torch.get_float32_matmul_precision()
    for name, getter in (("cuda.matmul.allow_tf32", lambda: torch.backends.cuda.matmul.allow_tf32),
                         ("cudnn.allow_tf32", lambda: torch.backends.cudnn.allow_tf32)):
        if _read_switch(getter):
            left[name] = True
    return left


@contextlib.contextmanager
def _measurement_mode() -> Iterator[None]:
    """No gradients and IEEE float32 products for the duration of a measurement.

    Inside, the float32 matmul precision is "highest", TF32 is off
    (``torch.backends.cuda.matmul.allow_tf32``, ``torch.backends.cudnn.allow_tf32``) and, where
    torch keeps per-backend settings, the matrix products of cuBLAS and oneDNN are set to
    "ieee": no float32 product runs in TF32 on CUDA or in bfloat16 on CPU.  (Under the
    precision "medium" oneDNN multiplies float32 matrices in bfloat16, and with per-backend
    settings the two TF32 switches do not reach oneDNN.)  If any setting still allows reduced
    precision (``_reduced_precision_left``), the measurement does not start (RuntimeError).

    Afterwards everything is put back: the legacy switches first (the precision by name after
    the cuBLAS switch, which rewrites it), then every per-backend setting that does not read
    its earlier value yet.  A per-backend setting that inherited its value from a parent
    setting can come back as that value, set explicitly."""
    backends = _fp32_backend_settings()
    saved_backends = {name: obj.fp32_precision for name, obj in backends.items()}
    saved_matmul = _read_switch(lambda: torch.backends.cuda.matmul.allow_tf32)
    saved_cudnn = _read_switch(lambda: torch.backends.cudnn.allow_tf32)
    saved_precision = _read_switch(torch.get_float32_matmul_precision)
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        for name, obj in backends.items():
            if name.endswith(".matmul"):
                obj.fp32_precision = "ieee"
        left = _reduced_precision_left()
        if left:
            raise RuntimeError(f"float32 products could not be set to IEEE precision for the measurement: {left}")
        with torch.no_grad():
            yield
    finally:
        if saved_matmul is not None:
            torch.backends.cuda.matmul.allow_tf32 = saved_matmul
        if saved_cudnn is not None:
            torch.backends.cudnn.allow_tf32 = saved_cudnn
        if saved_precision is not None:
            torch.set_float32_matmul_precision(saved_precision)
        for name, obj in backends.items():
            if obj.fp32_precision != saved_backends[name]:
                obj.fp32_precision = saved_backends[name]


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


def _stale_inputs(sess: Session, stored: dict, **file_hashes: str) -> list[str]:
    """Names of the inputs recorded in a stored result that are not those of this session: the
    fields of ``sess.stamp()`` other than the provenance (experiment, config, token pool) and
    the given file hashes.  An existing result stands in for a recomputation only if this list
    is empty."""
    expected = {k: v for k, v in sess.stamp().items() if k != "provenance"}
    expected.update(file_hashes)
    return [k for k, v in expected.items() if stored.get(k) != v]


def _per_doc(fn: Callable[..., torch.Tensor], *tensors: torch.Tensor) -> torch.Tensor:
    """``fn`` applied to one document (a slice of length 1 along axis 0 of every tensor) at a
    time, results concatenated along axis 0.  The float64 temporaries of the KL functions are
    several times the size of one document's logits or patterns; this keeps them at that."""
    return torch.cat([fn(*(t[i:i + 1] for t in tensors)) for i in range(tensors[0].shape[0])])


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


def _fidelity_batch(sess: Session, folded: FoldedQK, ids: torch.Tensor) -> dict[str, torch.Tensor]:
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

    The attention quantities use the replacement on the NATIVE layer input; the next-token
    quantities run the full model with the replacement hooked in."""
    model, ad = sess.model, sess.adapter
    B, T = ids.shape
    nat = measure.native_pass(model, ad, ids)
    att = folded.attend(ad, nat["x"], v=nat["v"])
    logits_r = measure.logits_with(model, ad, ids, lambda x: folded.attend(ad, x)["out"])
    out = {
        "x": nat["x"],
        "kl_next": _per_doc(measure.kl_from_logits, nat["logits"], logits_r),
        "kl_attn": _per_doc(measure.pattern_kl64, nat["logp"], att["logp"]),
        "ce_native": _per_doc(measure.ce_from_logits, nat["logits"], ids).mean(1),
        "ce_replaced": _per_doc(measure.ce_from_logits, logits_r, ids).mean(1),
        "out_nmse": torch.stack([losses.output_nmse(att["out"][i].double(), nat["out"][i].double())
                                 for i in range(B)]),
    }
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
    positions), both float64.  At most one batch of each pass is held at a time."""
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
        kl_next[lo:hi] = _per_doc(measure.kl_from_logits, parts[0][0], parts[1][0])
        kl_attn[lo:hi] = _per_doc(measure.pattern_kl64, parts[0][1], parts[1][1]).mean((1, 2))
    return kl_next.cpu().numpy(), kl_attn.cpu().numpy()


def _identity_known_answer(sess: Session) -> dict:
    """Known answer of the whole measuring chain: a replacement that is the native map.

    An ICA basis is fitted on layer inputs of the held-out stream (positions
    ``>= cfg.train.calib_min_pos``; at most ``IDENTITY_CALIB_TOKENS`` rows, a uniformly random
    subset drawn with a generator seeded 0), the exact-identity student is built on it and
    folded.  Next-token KL and attention KL (means over all tokens, respectively over heads
    and query positions) are measured on the first ``2 * batch_docs`` evaluation documents at
    offset 0; both must be tiny."""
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
    kl_next, kl_attn = [], []
    for _, ids in measure.batches(pool.eval_windows(0, n_docs=n_docs), batch, dev):
        fid = _fidelity_batch(sess, folded, ids)
        kl_next.append(fid["kl_next"])
        kl_attn.append(fid["kl_attn"])
    return {"kl_next": float(torch.cat(kl_next).mean()), "kl_attn": float(torch.cat(kl_attn).mean()),
            "identity_rel_err_q": float(diag["q_identity_rel_err"]),
            "identity_rel_err_k": float(diag["k_identity_rel_err"]),
            "n_docs": n_docs, "n_calib_tokens": int(x_calib.shape[0])}


def _native_batch(sess: Session, ids: torch.Tensor, mean_out: torch.Tensor, uniform_logp: torch.Tensor,
                  primary: bool, precision_control: bool) -> dict[str, torch.Tensor]:
    """Native-model quantities of one batch of windows ``ids`` ``[B, T]`` (float64 unless noted).

    surprisal, prior_entropy  ``[B, T]``   ``measure.surprisal_and_prior_entropy``, NaN at position 0
    links                     ``[B, Hq]``  int64, number of strong links per document and head
    attn_entropy              ``[B, Hq]``  entropy of the native pattern, mean over query positions
    kl_abl                    ``[B]``      next-token KL(native || model whose attention output of the
                                           layer is ``mean_out`` at every token), mean over the T tokens

    with ``primary`` also the scale of the attention KL

    kl_uniform_attn           ``[B]``      KL(native pattern || ``uniform_logp``), mean over heads and
                                           query positions
    kl_uniform_next           ``[B]``      next-token KL(native || model whose layer output is
                                           ``adapter.mix(uniform pattern, native values)``), mean over
                                           the T tokens

    and with ``precision_control``

    kl_abl_float32            ``[]``       float32: the mean of the mean-ablation KL over all tokens of
                                           the batch, computed entirely in float32

    At most two logits tensors of the batch exist at a time, and everything of the forward
    passes is released on return."""
    model, ad, ev = sess.model, sess.adapter, sess.cfg.eval
    B, T = ids.shape
    Hq = ad.geometry.n_q_heads
    nat = measure.native_pass(model, ad, ids)
    per_doc = [measure.surprisal_and_prior_entropy(nat["logits"][i:i + 1], ids[i:i + 1]) for i in range(B)]
    links = measure.strong_links(nat["logp"], ev.link_min_weight, ev.link_min_query_pos, ev.link_exclude_key0)
    out = {
        "surprisal": torch.cat([s for s, _ in per_doc]),
        "prior_entropy": torch.cat([h for _, h in per_doc]),
        "links": torch.bincount(links[:, 0] * Hq + links[:, 1], minlength=B * Hq).view(B, Hq),
        "attn_entropy": _per_doc(_pattern_entropy, nat["logp"]).mean(-1),
    }
    logits_abl = measure.logits_with(model, ad, ids, lambda x: mean_out.expand(x.shape[0], x.shape[1], -1).clone())
    out["kl_abl"] = _per_doc(measure.kl_from_logits, nat["logits"], logits_abl).mean(1)
    if precision_control:
        out["kl_abl_float32"] = _per_doc(_kl_float32, nat["logits"], logits_abl).mean()
    del logits_abl  # before the next hooked pass
    if primary:
        out["kl_uniform_attn"] = _per_doc(
            lambda logp: measure.pattern_kl64(logp, uniform_logp.expand(1, Hq, T, T)), nat["logp"]).mean((1, 2))
        logits_uniform = measure.logits_with(
            model, ad, ids, lambda x: ad.mix(uniform_logp.exp().expand(x.shape[0], Hq, T, T), ad.native_v(x)))
        out["kl_uniform_next"] = _per_doc(measure.kl_from_logits, nat["logits"], logits_uniform).mean(1)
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
                kl_uniform_attn_doc[sl] = nb["kl_uniform_attn"].cpu().numpy()
                kl_uniform_next_doc[sl] = nb["kl_uniform_next"].cpu().numpy()
            if first:  # KL precision control on the mean-ablation logits of the first batch
                kl_dtype = {"float32": float(nb["kl_abl_float32"]), "float64": float(nb["kl_abl"].mean())}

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
        "identity_known_answer": _identity_known_answer(sess),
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
    }
    result["timing_s"] = float(time.time() - t0)
    return result, arrays


def run_baselines(sess: Session, force: bool = False) -> dict:
    """Native-model quantities of the experiment (no trained arm); see the module docstring.

    Writes ``sess.paths.baselines_npz`` and then ``sess.paths.baselines_json`` and returns the
    stored JSON content.  Existing outputs are returned unchanged unless ``force`` -- but only
    if they were computed for this session's config and token pool (both are part of the
    result); otherwise a ``RuntimeError`` asks for ``force=True``."""
    paths = sess.paths
    if not force and paths.baselines_json.exists() and paths.baselines_npz.exists():
        stored = read_json(paths.baselines_json)
        stale = _stale_inputs(sess, stored)
        if stale:
            raise RuntimeError(
                f"the baselines in {paths.baselines_json} were computed from other inputs than this session has "
                f"({', '.join(stale)} differ); rerun with force=True")
        return stored
    _check_session(sess)
    log("baselines: native model on the evaluation documents")
    with _measurement_mode():
        result, arrays = _baselines(sess)
    atomic_save_npz(paths.baselines_npz, **arrays)
    write_json(paths.baselines_json, {**sess.stamp(), **result})
    log(f"baselines done in {result['timing_s']:.1f} s")
    return read_json(paths.baselines_json)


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
    to all neurons of all heads of the side."""
    rate = rate.astype(np.float64)
    r0 = rate[0]
    populated = [not np.isnan(rs).any() for rs in rate_stratum]
    return {
        "mean": float(r0.mean()),
        "median_nonzero": _median(r0[r0 > 0]),
        "max": float(r0.max()),
        "n_dead": int((r0 == 0).sum()),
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
def _credit_adapter(ad: AttentionAdapter, T: int) -> AttentionAdapter:
    """The adapter as the credit kernels see it: a shallow copy (the same weight tensors) whose
    rotary tables are slices of ONE table of ``T`` positions per dtype, cached by the copy only.

    ``credit.link_pair_matrix`` rotates the query write vectors of a chunk of links at the
    positions ``t_idx`` and asks the adapter for a table of ``max(t_idx) + 1`` positions; the
    adapter itself would build and keep one float64 table per distinct length (up to ``T`` of
    them, about 1 GB for ``T = 1024`` and 128 rotary dims) for the rest of the session.  Row
    ``p`` of a table does not depend on the table's length, so the slices hold the very same
    numbers."""
    view = copy.copy(ad)
    view._rope_cache = {}
    full = view.rope_tables  # the adapter's own method, bound to the copy and its cache

    def tables(length: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        _require(length <= T, f"rotary table of {length} positions requested for windows of {T} tokens")
        cos, sin = full(T, dtype)
        return cos[:length], sin[:length]

    view.rope_tables = tables
    return view


def _credit_batch(sess: Session, folded: FoldedQK, cad: AttentionAdapter, dq: torch.Tensor, dk: torch.Tensor,
                  agg: dict[str, torch.Tensor], docs: slice, ids: torch.Tensor) -> dict[str, torch.Tensor] | None:
    """The strong links of one batch of primary windows ``ids`` ``[B, T]``, the documents
    ``docs`` of the document axis.

    ``cad`` is the adapter for the credit kernels (``_credit_adapter``); the forward passes use
    the session's adapter.  ``dq`` ``[Hq, M]`` / ``dk`` ``[Hk, M]`` are the dense sets as float64
    0/1 masks.  Adds the links to the aggregates ``agg`` of ``_credit_pass`` in place and returns
    their per-link records (one tensor ``[L]`` per name of ``LINK_DTYPES``; links ordered by
    document, head, query position, key position), or ``None`` when the batch has no strong
    link.  Everything of the forward passes is released on return."""
    ev, model, ad, dev = sess.cfg.eval, sess.model, sess.adapter, sess.device
    g = ad.geometry
    Hq, Mq, Mk = g.n_q_heads, folded.q.n_neurons, folded.k.n_neurons
    f64 = {"dtype": torch.float64, "device": dev}
    nat = measure.native_pass(model, ad, ids)
    links = measure.strong_links(nat["logp"], ev.link_min_weight, ev.link_min_query_pos, ev.link_exclude_key0)
    L = links.shape[0]
    if L == 0:
        return None
    att = folded.attend(ad, nat["x"], v=nat["v"])
    zq = folded.q.forward_parts(nat["x"])[0]  # [B, T, Hq, Mq]
    zk = folded.k.forward_parts(nat["x"])[0]  # [B, T, Hk, Mk]
    b_idx, h_idx, t_idx, s_idx = links.unbind(1)
    group = b_idx * Hq + h_idx  # one group = the links of one (document, head)
    _require(bool((group[1:] >= group[:-1]).all()), "strong links are not ordered by (document, head)")
    agg["n_links"][docs] += torch.bincount(group, minlength=ids.shape[0] * Hq).view(-1, Hq)

    val = {k: torch.empty(L, **f64) for k in ("dl", "total", "abs", "pos", "dd", "ds", "sd")}
    cnt = {k: torch.empty(L, dtype=torch.long, device=dev) for k in ("n80", "nsuff")}
    group_ids, group_sizes = torch.unique_consecutive(group, return_counts=True)
    start, key_owner, kt, kbar = 0, None, None, None
    for gid, n in zip(group_ids.tolist(), group_sizes.tolist()):
        b, h = divmod(gid, Hq)
        kh = g.q_to_k[h]
        doc = docs.start + b
        tt, ss = t_idx[start:start + n], s_idx[start:start + n]
        zq_d, zk_d = zq[b, :, h].double(), zk[b, :, kh].double()
        q_den = None if att["q_denom"] is None else att["q_denom"][b, :, h].double()
        k_den = None if att["k_denom"] is None else att["k_denom"][b, :, kh].double()
        if key_owner != (b, kh):  # query heads that read the same key head share its tensors
            kt = kbar = None  # release the previous key head first
            kt, kbar = credit.key_tensors(cad, folded, kh, zk_d, k_den)
            key_owner = (b, kh)
        val["dl"][start:start + n] = credit.centred_logit(att["scores"][b, h].double(), tt, ss)
        for c0 in range(0, n, ev.link_chunk):
            c1 = min(c0 + ev.link_chunk, n)
            C = credit.link_pair_matrix(cad, folded, h, zq_d, zk_d, q_den, k_den, tt[c0:c1], ss[c0:c1],
                                        kt=kt, kbar=kbar)
            _require(C.shape == (c1 - c0, Mq, Mk), f"unexpected pair-matrix shape {tuple(C.shape)}")
            m = credit.link_metrics(C)
            out = slice(start + c0, start + c1)
            val["total"][out], val["abs"][out], val["pos"][out] = m["total"], m["abs"], m["pos"]
            cnt["n80"][out], cnt["nsuff"][out] = m["n80_pos"], m["n_suff_net"]
            on_dense_keys = C @ dk[kh]  # [l, Mq]: sum over the dense key neurons
            dd = on_dense_keys @ dq[h]
            val["dd"][out] = dd
            val["sd"][out] = on_dense_keys.sum(1) - dd
            val["ds"][out] = C.sum(2) @ dq[h] - dd
            agg["credit_q"][doc, h] += m["cq"].sum(0)
            agg["credit_k"][doc, kh] += m["ck"].sum(0)
            agg["no_credit"][0] += (m["cq"].sum(1) == 0).sum()
            agg["no_credit"][1] += (m["ck"].sum(1) == 0).sum()
        start += n
    _require(start == L, "strong-link bookkeeping lost links")

    agg["sums"].index_add_(1, h_idx, torch.stack([val[k] for k in ("total", "dl", "dd", "ds", "sd")]))
    rel_err = (val["total"] - val["dl"]).abs() / val["dl"].abs().clamp_min(REL_ERR_FLOOR)
    agg["max_rel_err"] = torch.maximum(agg["max_rel_err"], rel_err.max())
    if not bool(dq.any() or dk.any()):  # no dense neuron at all: the block sums are undefined
        for k in ("dd", "ds", "sd"):
            val[k] = torch.full((L,), NAN, **f64)
    return {
        "link_doc": docs.start + b_idx, "link_head": h_idx, "link_t": t_idx, "link_s": s_idx,
        "link_weight": nat["logp"][b_idx, h_idx, t_idx, s_idx].exp(),
        "link_dl": val["dl"], "link_total": val["total"], "link_abs": val["abs"], "link_pos": val["pos"],
        "link_n80": cnt["n80"], "link_nsuff": cnt["nsuff"],
        "link_dd": val["dd"], "link_ds": val["ds"], "link_sd": val["sd"],
    }


def _credit_pass(sess: Session, folded: FoldedQK, dense_q: torch.Tensor, dense_k: torch.Tensor
                 ) -> tuple[dict[str, torch.Tensor], dict[str, np.ndarray]]:
    """Pair credit of every strong link of the primary windows.

    ``dense_q`` ``[Hq, M]`` / ``dense_k`` ``[Hk, M]`` (bool) are the dense sets of the block
    sums.  Returns the online aggregates over ALL links

    credit_q  ``[n_docs, Hq, M]``  sum over the document's links of head h of the query credit
                                   shares ``cq`` (float64)
    credit_k  ``[n_docs, Hk, M]``  the same for the key shares ``ck`` of the key head read by h
    n_links   ``[n_docs, Hq]``     number of links
    sums      ``[5, Hq]``          per head, sum over links of: total, dl, dd, ds, sd
    max_rel_err                    max over links of ``|total - dl| / max(|dl|, REL_ERR_FLOOR)``
    no_credit ``[2]``              links without a positive query / key credit (all-zero shares)

    and the per-link records (``LINK_DTYPES``) of all links, ordered by document, head, query
    position, key position.  Per link: ``dl`` the centred score of the replacement's own
    forward pass, ``total`` / ``abs`` / ``pos`` / ``n80`` / ``nsuff`` from ``credit.link_metrics``
    and the block sums ``dd`` (dense query x dense key neurons), ``ds`` (dense x sparse),
    ``sd`` (sparse x dense) of the pair matrix (NaN when neither side has a dense neuron).

    ``max_rel_err`` measures float32 rounding, not the pair arithmetic: ``dl`` comes from the
    float32 scores of the forward pass, ``total`` from float64 pair matrices of the same float32
    activations, so without a dense path ``|total - dl|`` is the rounding of the scores (about
    1e-7 of their magnitude).  Divided by ``|dl|`` and maximised over links it grows with the
    number of links wherever a link's ``|dl|`` is small, which a perturbed or trained arm can
    have at a native strong link (tiny Qwen3, perturbed arm, 40 documents of 128 tokens,
    14941 links: 1.7e-3 from one link with ``|dl|`` = 1e-4).  It is held against a fixed bound
    only for the exact-identity known answer, where the scores are the native ones and every
    strong link has ``dl >= log((t + 1) * w)`` (Jensen; ``w`` its native weight), i.e. at least
    ``log((link_min_query_pos + 1) * link_min_weight)``.

    One batch of ``eval.batch_docs`` documents is held at a time; the credit kernels hold one
    float64 rotary table of ``seq_len`` positions (``_credit_adapter``)."""
    ev, pool, dev = sess.cfg.eval, sess.pool, sess.device
    g = sess.adapter.geometry
    Hq, Hk, Mq, Mk = g.n_q_heads, g.n_k_heads, folded.q.n_neurons, folded.k.n_neurons
    n_docs, T = pool.n_docs, pool.seq_len
    _require(Hq <= np.iinfo(LINK_DTYPES["link_head"]).max and T <= np.iinfo(LINK_DTYPES["link_t"]).max,
             f"{Hq} heads / {T} positions do not fit the dtypes of the per-link records")
    _require(dense_q.shape == (Hq, Mq) and dense_k.shape == (Hk, Mk), "dense sets do not match the arm")
    cad = _credit_adapter(sess.adapter, T)
    f64 = {"dtype": torch.float64, "device": dev}
    agg = {
        "credit_q": torch.zeros(n_docs, Hq, Mq, **f64),
        "credit_k": torch.zeros(n_docs, Hk, Mk, **f64),
        "n_links": torch.zeros(n_docs, Hq, dtype=torch.long, device=dev),
        "sums": torch.zeros(5, Hq, **f64),
        "max_rel_err": torch.zeros((), **f64),
        "no_credit": torch.zeros(2, dtype=torch.long, device=dev),
    }
    dq, dk = dense_q.double(), dense_k.double()
    records: list[dict[str, np.ndarray]] = []
    for sl, ids in measure.batches(pool.eval_windows(0), ev.batch_docs, dev):
        rec = _credit_batch(sess, folded, cad, dq, dk, agg, sl, ids)
        if rec is not None:
            records.append({k: rec[k].cpu().numpy().astype(dt) for k, dt in LINK_DTYPES.items()})

    per_link = {k: (np.concatenate([r[k] for r in records]) if records else np.zeros(0, dtype=dt))
                for k, dt in LINK_DTYPES.items()}
    _require(len(per_link["link_doc"]) == int(agg["n_links"].sum()), "per-link records and link counts disagree")
    return agg, per_link


def _credit_side(credit_doc: np.ndarray, n_links: int, rate0: np.ndarray, n_no_credit: int,
                 thresholds: list[float]) -> dict:
    """Source summaries of one side.  ``credit_doc`` ``[n_docs, H, M]`` summed credit shares,
    ``rate0`` ``[H, M]`` stored firing rates of the primary window.  The pooled credit is
    ``p = credit_doc.sum(0) / n_links``; ``credit.credit_summary`` renormalises it to sum 1, which
    only matters when links without positive credit exist (``n_links_no_credit``).  ``per_head``
    is the dense share WITHIN each head's credit (NaN for a head without credit)."""
    p = torch.from_numpy(credit_doc.sum(0) / max(n_links, 1))
    rate = torch.from_numpy(rate0)
    heads = [credit.credit_summary(p[h], rate[h], thresholds)["dense_credit"] for h in range(p.shape[0])]
    r0 = rate0.astype(np.float64)
    return {
        **credit.credit_summary(p, rate, thresholds),
        "median_rate_nonzero": _median(r0[r0 > 0]),
        "n_links_no_credit": int(n_no_credit),
        "per_head": {"dense_credit": {str(t): [float(d[str(t)]) for d in heads] for t in thresholds}},
    }


def _credit_summary(agg: dict[str, np.ndarray], per_link: dict[str, np.ndarray], rate0: dict[str, np.ndarray],
                    any_dense: bool, has_dense_path: bool, n_docs: int, cap: int, seed: int,
                    thresholds: list[float]) -> tuple[dict, dict[str, np.ndarray]]:
    """JSON credit block and the per-link arrays that are stored.

    Sums, counts, credit and the identity error use ALL links.  Medians over links use the
    per-link records; when more than ``cap`` links occurred, a uniformly random subset of
    ``cap`` records (generator seeded with the seed) is stored and the medians are taken over
    that subset (``links_subsampled``, ``medians_over``).  ``identity_max_rel_err`` is the
    rounding diagnostic ``max_rel_err`` of ``_credit_pass`` (None for arms with a dense path,
    whose pairs do not carry the whole score)."""
    n_links_head = agg["n_links"].sum(0)
    n_links = int(n_links_head.sum())
    Hq = n_links_head.shape[0]
    n_suff_undefined = int((per_link["link_nsuff"] < 0).sum())
    subsampled = n_links > cap
    if subsampled:
        keep = np.sort(np.random.default_rng(seed).choice(n_links, size=cap, replace=False))
        per_link = {k: v[keep] for k, v in per_link.items()}

    head = per_link["link_head"]
    total, dl = per_link["link_total"].astype(np.float64), per_link["link_dl"].astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        per_link_values = {
            "cancellation_median": per_link["link_abs"].astype(np.float64) / np.abs(total),
            "n80_pos_median": per_link["link_n80"].astype(np.float64),
            "n_suff_net_median": np.where(per_link["link_nsuff"] >= 0, per_link["link_nsuff"], np.nan),
            "pair_share_median": total / dl,
        }
        share_head = agg["sums"][0] / agg["sums"][1]
        pooled = agg["sums"].sum(1)
        ratio = [float(v) for v in pooled / pooled[0]]  # total, dl, dd, ds, sd over total
        pair_share_ratio = float(pooled[0] / pooled[1])

    out = {
        "n_links": n_links,
        "n_links_head": [int(v) for v in n_links_head],
        "links_per_doc": float(n_links / n_docs),
        "links_subsampled": bool(subsampled),
        "n_link_records": int(len(head)),
        "medians_over": "kept_subset" if subsampled else "all_links",
        "identity_max_rel_err": None if has_dense_path else (float(agg["max_rel_err"]) if n_links else NAN),
        "pair_share_ratio": pair_share_ratio,
        "n_suff_undefined": n_suff_undefined,
        **{name: _median(v) for name, v in per_link_values.items()},
        "per_head": {
            **{name: [_median(v[head == h]) for h in range(Hq)]
               for name, v in per_link_values.items() if name != "pair_share_median"},
            "pair_share_ratio": [float(v) for v in share_head],
        },
        "q": _credit_side(agg["credit_q"], n_links, rate0["q"], int(agg["no_credit"][0]), thresholds),
        "k": _credit_side(agg["credit_k"], n_links, rate0["k"], int(agg["no_credit"][1]), thresholds),
        "block_share": ({"dd": ratio[2], "ds": ratio[3], "sd": ratio[4],
                         "ss": float(1.0 - ratio[2] - ratio[3] - ratio[4])} if any_dense else None),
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


def _evaluate(sess: Session, seed: int, arm: str) -> tuple[dict, dict[str, np.ndarray]]:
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
    dense = {s: torch.from_numpy(rate[s][0].astype(np.float64) >= ev.dense_primary).to(dev) for s in sides}
    agg_t, per_link = _credit_pass(sess, folded, dense["q"], dense["k"])
    agg = {k: v.cpu().numpy() for k, v in agg_t.items()}
    credit_json, per_link = _credit_summary(
        agg, per_link, {s: rate[s][0] for s in sides}, any_dense=bool(dense["q"].any() or dense["k"].any()),
        has_dense_path=spec.has_dense_path, n_docs=n_docs, cap=ev.max_link_records, seed=seed,
        thresholds=thresholds)
    arrays.update({"credit_q_doc": agg["credit_q"].astype(np.float32),
                   "credit_k_doc": agg["credit_k"].astype(np.float32),
                   "n_links_doc_head": agg["n_links"].astype(np.int32), **per_link})
    result.update(rates=rates_json, credit=credit_json, shards=shards_json)
    result["timing_s"] = float(time.time() - t0)
    return result, arrays


def evaluate_arm(sess: Session, seed: int, arm: str, force: bool = False) -> dict:
    """Evaluate the stored weights of one (seed, arm); see the module docstring.

    Writes ``sess.paths.eval_npz(seed, arm)`` and then ``sess.paths.eval_json(seed, arm)`` and
    returns the stored JSON content.  An existing result is returned unchanged unless
    ``force`` -- but only if it was computed for this session's config and token pool and from
    the weights file that is there now (its SHA-256 is part of the result); otherwise a
    ``RuntimeError`` asks for ``force=True``."""
    paths = sess.paths
    weights = paths.weights(seed, arm)
    if not weights.exists():
        raise FileNotFoundError(f"no weights for seed {seed}, arm {arm}: {weights}")
    json_path, npz_path = paths.eval_json(seed, arm), paths.eval_npz(seed, arm)
    if not force and json_path.exists() and npz_path.exists():
        stored = read_json(json_path)
        stale = _stale_inputs(sess, stored, weights_sha256=sha256_file(weights))
        if stale:
            raise RuntimeError(
                f"the evaluation of seed {seed}, arm {arm} in {json_path} was computed from other inputs than "
                f"are there now ({', '.join(stale)} differ); rerun with force=True")
        return stored
    _check_session(sess)
    with _measurement_mode():
        result, arrays = _evaluate(sess, seed, arm)
    atomic_save_npz(npz_path, **arrays)
    write_json(json_path, {**sess.stamp(), **result})
    primary = result["fidelity"]["0"]
    log(f"eval seed {seed} arm {arm}: kl_next {primary['kl_next']:.3e}, kl_attn {primary['kl_attn']:.3e}, "
        f"{result['credit'].get('n_links', 0)} strong links, {result['timing_s']:.1f} s")
    return read_json(json_path)


def run_evaluation(sess: Session, seeds=None, arms=None, force: bool = False) -> dict:
    """Baselines, then ``evaluate_arm`` for every (seed, arm) whose weights exist.

    ``seeds`` / ``arms`` (arm names) default to all of the config.  Returns
    ``{"evaluated": [...], "skipped": [...], "missing_weights": [...]}`` with ``[seed, arm]``
    entries: ``skipped`` are the pairs whose result files already existed (and ``force`` was
    not set), ``missing_weights`` the pairs without a weights file."""
    cfg, paths = sess.cfg, sess.paths
    seeds = list(cfg.seeds) if seeds is None else list(seeds)
    known = [a.name for a in cfg.arms]
    arms = known if arms is None else list(arms)
    unknown = [a for a in arms if a not in known]
    _require(not unknown, f"unknown arms {unknown} (the config has {known})")
    run_baselines(sess, force=force)
    summary: dict[str, list] = {"evaluated": [], "skipped": [], "missing_weights": []}
    for seed in seeds:
        for arm in arms:
            if not paths.weights(seed, arm).exists():
                summary["missing_weights"].append([seed, arm])
                continue
            done = paths.eval_json(seed, arm).exists() and paths.eval_npz(seed, arm).exists()
            evaluate_arm(sess, seed, arm, force=force)
            summary["skipped" if done and not force else "evaluated"].append([seed, arm])
    return summary
