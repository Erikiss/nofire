"""What the dense block of a trained arm computes: staged replacement without new training.

For a threshold ``tau`` the *dense block* of head ``h`` on side ``s`` (query or key) is the set
``D = {a : rate_s[0, h, a] >= tau}`` of its neurons whose offset-0 firing rate on the
evaluation documents is at least ``tau``; its output is the raw query / key contribution
``y_D(x) = sum_{a in D} z_a(x) * dec_a``.  The block is replaced, in stages, by

    none        nothing (0)
    mean        its mean ``mu_D`` over the held-out stream
    r1, r2, ..  ``mu_D + ((x - x_mean) @ A_r^T) @ V_r^T``: reduced-rank regression of ``y_D``
                on the layer input, fitted on the held-out stream
    lin         the full-rank linear regression (the ceiling of any linear replacement)

and after every stage the attention patterns and the next-token distributions are compared
with the native model and with the intact arm (KL in float64, model passes in float32).

Controls and secondary analyses in this module:

* **neighbour control**: the same machinery on random sets of non-dense neurons of the same
  head and side; the target credit of the set of a block is the smaller of the block's
  within-head credit ``c_D`` and half the within-head credit of the head's non-dense neurons
  (preregistration, section 6 "Nachbarn"; :func:`neighbor_target`), so a block that holds more
  than a third of its head's credit gets a set with less credit than itself;
* **logit blocks**: with the forward-pass normalisation denominators held fixed, the centred
  score map of the intact arm splits exactly into (dense | sparse | dense path) x
  (dense | sparse | dense path) blocks; their covariance shares and how much of each is
  explained by the relative distance ``t - s`` alone (cross-validated over documents; on the
  per-query centred maps even a map that depends on ``t - s`` only has a distance R2 below 1,
  the more so the broader its profile, see :class:`DistanceR2`).

Everything that is fitted comes from the held-out stream, everything that is reported from the
evaluation documents (offset 0).  All regressions are derived from one pass over the stream
that accumulates the moments between the layer input and *every neuron's* activation: a block
output is linear in those activations, so the moments of any block (any threshold, any
neighbour draw) follow exactly, without another pass.

Averages: a per-document attention KL is the mean over the query positions of the window, a
per-document next-token KL the mean over all its positions; layer numbers are means over
documents (and heads).

Result files of :func:`decompose_arm`
-------------------------------------
JSON ``sess.paths.decompose_json(seed, arm)``, written after the NPZ: the session stamp, the
inputs the result was computed from (``weights_sha256``, ``eval_npz_sha256``, ``code_sha256``
= ``{module: SHA-256 of its source file}``, see :func:`code_sha256`), ``npz_sha256`` (the NPZ
written with it), ``xstats_sha256`` (the layer-input statistics file used; null if no fit was
needed), and

    seed, arm, taus, primary_tau, stages, scopes, n_docs, seq_len, n_stream_tokens
    rate_guard_max_abs_diff    see :func:`check_stored_rates`
    blocks[tau]                n_dense; per side n_dense, n_dense_head [H] and credit_head [H]
                               (the block's share of its head's credit; NaN: head without credit)
    layer[tau][scope][stage]   kl_next, kl_attn (against native), kl_next_vs_intact,
                               kl_attn_vs_intact (against the intact arm): means over documents
                               (and heads); NaN where there is no block to replace (a threshold
                               without dense neuron, a scope without dense neuron on its side)
    intact                     kl_next, kl_attn, kl_attn_head [Hq] of the unmodified arm
    per_head_attn[tau][stage]  [Hq] attention KL against native, scope both
    fit[side]                  r2_in[stage] [H] (on the held-out stream, where the maps were
                               fitted) and r2_out[stage] [H] (on the evaluation documents) for
                               the stages r*, lin; primary threshold
    neighbors                  n_draws, n_draws_logits; n_matched[side] [H] draws in which the
                               block found a set (-1: no dense block), matched_frac[side] [H]
                               (NaN: no dense block); block_credit[side] [H] pooled layer credit
                               of the block (:func:`pooled_block_credit`; 0: no block);
                               uncovered_share (:func:`uncovered_share`); fully_matched [n_draws]
                               (every dense block has its set), n_draws_fully_matched;
                               n_draws_head [Hq] draws in which the head is valid
                               (:func:`_head_validity`);
                               layer[stage]: kl_attn_draws [n_draws] and kl_next_draws
                               [n_draws_logits], means over documents (and heads) per FULLY
                               MATCHED draw, NaN for every other draw (in a draw that is not
                               fully matched some dense block keeps its place, so the layer mean
                               is no counterpart of the dense blocks' one);
                               kl_attn_mean_over_draws: mean over the fully matched draws;
                               per_head_attn[stage] [Hq]: mean over the head's valid draws;
                               fit[side].r2_out[stage] [H]: mean over the draws with a set
    blocks_logit               block_names, n_docs, identity_max_rel_err; per_head: cov_share,
                               var_ratio, r2_dist as {block: [Hq]}, r2_dist_full and
                               r2_dist_native [Hq] (the arm's full map and the native map);
                               neighbors: cov_share, var_ratio, r2_dist with the neighbour sets
                               in the role of the dense blocks, means over the head's valid
                               draws among the first n_draws_logits, and n_draws_head [Hq]
    skipped                    {what: why} for everything that could not be computed: a
                               threshold ("<tau>") or a scope ("<tau>/q", "<tau>/k") without
                               dense neuron; heads without credit ("credit/q", "credit/k");
                               the neighbour control ("neighbors", "neighbors_logits"), blocks
                               that never found a set ("neighbors/q", "neighbors/k"), no fully
                               matched draw ("neighbors/layer", "neighbors/layer_next"); the
                               logit blocks ("blocks_logit", "blocks_logit/r2_dist",
                               "blocks_logit/heads")
    timing_s, timing_parts_s

NPZ ``sess.paths.decompose_npz(seed, arm)``; documents in the order of ``pool.eval_docs``,
float32 unless stated, NaN = not measurable:

    kl_next_doc [n_tau, 3, 1 + n_stage, n_docs], kl_attn_doc_head [n_tau, 3, 1 + n_stage, n_docs, Hq]
        KL against native; axes: taus, scope_names, stage_names (the intact arm first, the same
        for every threshold and scope).  NaN (not the intact value) at every stage of a
        threshold without dense neuron and of a scope without dense neuron on its side; a
        consumer that wants "nothing replaced = intact" copies index 0 there
    kl_next_vs_intact_doc, kl_attn_vs_intact_doc_head
        same shapes, KL(intact arm || modified arm); 0 at "intact"
    kl_next_tok_{none,mean,intact}, kl_attn_tok_{none,mean,intact} [n_docs, T]
        per-token KL against native (attention: mean over heads); primary threshold, scope both
    nb_kl_attn_doc_head [n_draws, n_nb_stage, n_docs, Hq], nb_kl_next_doc [n_draws_logits, n_nb_stage, n_docs]
        the neighbour draws.  Stage axis nb_stage_names = none, mean, r* (endpoints.STAGES[1:]):
        no "intact" row and no "lin", so a stage sits one index lower than in kl_attn_doc_head;
        look stages up by name.  RAW: a block without set in a draw keeps its place, a head
        none of whose blocks was replaced holds the intact arm's value (zero damage), a draw
        in which no block found a set is not run and holds the intact values -- select with
        nb_valid_head / nb_fully_matched
    nb_valid_head [n_draws, Hq] bool, nb_fully_matched [n_draws] bool
    nb_mask_{q,k} [n_draws, H, M] bool, nb_credit_ratio_{q,k} [n_draws, H] (achieved credit /
    the block's credit c_D; NaN: no set), nb_target_ratio_{q,k} [H] (target credit / c_D; NaN:
    no block, head or block without credit), nb_size_{q,k} [n_draws, H] int16 (-1: no set),
    nb_n_zero_credit_{q,k} [n_draws, H] int16 (neurons of the set without any credit; -1: no
    set), nb_r2_out_{q,k} [n_draws, n_fit_stage, H]
    dense_mask_{q,k} [n_tau, H, M] bool
    mu_{q,k} [H, d_head], rrr_A_{q,k}_r{r} [H, r, d_model], rrr_V_{q,k}_r{r} [H, d_head, r]
        the replacement of the primary threshold's blocks (zeros for a head without block)
    r2_in_{q,k}, r2_out_{q,k} [n_fit_stage, H] float64, stage axis fit_stage_names (r*, lin)
    blk_cov_share, blk_var_ratio, blk_r2_dist [n_block, Hq], blk_r2_dist_full, blk_r2_dist_native [Hq]
        float64, block axis block_names
    nb_blk_cov_share, nb_blk_var_ratio, nb_blk_r2_dist [n_draws_logits, n_block, Hq]
        float64; NaN for a head that is not valid in the draw
    taus float64, stage_names, scope_names, nb_stage_names, fit_stage_names, block_names
"""

from __future__ import annotations

import contextlib
import inspect
import sys
import time
import types
import zlib
from dataclasses import dataclass
from typing import Callable, Iterator, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from . import measure, neurons, rrr
from .adapters import base as adapter_base
from .adapters.base import Geometry
from .config import ArmSpec
from .neurons import FoldedQK, FoldedSide, load_folded
from .rrr import fit_rrr
from .session import Session
from .utils import atomic_save_npz, log, read_json, sha256_file, write_json

SIDES = ("q", "k")
SCOPES = ("both", "q", "k")
NAN = float("nan")
# Neighbour sampling gives up after this many random permutations per head and side.
NEIGHBOR_ATTEMPTS = 200
# Neighbour draws handled per pass over the evaluation documents.  Bounds memory only (the
# full-rank map of one draw is [H, d_head, d_model] per side); results do not depend on it.
NEIGHBOR_CHUNK = 8
# A block whose output variance on the stream is below this fraction of its mean square is
# constant to numerical precision: it has no linear part (zero maps), its mean reproduces it.
CONSTANT_BLOCK_REL = 1e-12
# Largest tolerated difference between the firing rates stored by the evaluation stage and
# the rates of the weights at hand (beyond single tokens flipping at the float32 noise level).
RATE_GUARD_ABS = 1e-3
# Largest tolerated difference between the layer-input statistics on file and the layer input
# of the held-out stream as this session sees it, in units of the standard deviations (mean)
# and of their products (covariance entries); float32 noise is far below.
XSTATS_GUARD_REL = 1e-3
# An in-sample explained variance above 1 by more than this is impossible for moments of one
# and the same data: the layer-input covariance and the block moments do not belong together.
R2_ABOVE_ONE_TOL = 1e-6
# Tolerance (relative to the largest score) of the run-time check that the logit blocks add
# up to the score map of the forward pass.
BLOCK_IDENTITY_TOL = 1e-3


# ---------------------------------------------------------------------------- small helpers
def _matmul_precision() -> str | None:
    """``torch.get_float32_matmul_precision()``, or ``None`` where torch cannot report it (newer
    versions derive it from per-backend settings and refuse while those disagree, e.g. between
    switching ``allow_tf32`` off and back on)."""
    try:
        return torch.get_float32_matmul_precision()
    except RuntimeError:
        return None


@contextlib.contextmanager
def measurement_mode() -> Iterator[None]:
    """No gradients and exact float32 matrix products while a measurement runs.

    TF32 is switched off (``torch.backends.cuda.matmul.allow_tf32`` and
    ``torch.backends.cudnn.allow_tf32``) and both switches are put back afterwards.  The first
    one is coupled to the float32 matmul precision: switching it back on yields "high" even
    where the precision was "medium", so the precision is set back by name whenever the switch
    alone did not restore it."""
    old_matmul = torch.backends.cuda.matmul.allow_tf32
    old_cudnn = torch.backends.cudnn.allow_tf32
    old_precision = _matmul_precision()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        if torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32:
            raise RuntimeError("TF32 could not be switched off for the measurement")
        with torch.no_grad():
            yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_matmul
        torch.backends.cudnn.allow_tf32 = old_cudnn
        if old_precision is not None and _matmul_precision() != old_precision:
            torch.set_float32_matmul_precision(old_precision)


def check_session(sess: Session) -> None:
    """What the measurements rely on: a complete session, a float32 model in eval mode, and
    the primary window (offset 0) at index 0 of every offset-indexed array."""
    if sess.model is None or sess.adapter is None or sess.pool is None:
        raise ValueError("this stage needs a session with model, adapter and token pool")
    offsets = list(sess.cfg.data.eval_offsets)
    if offsets[0] != 0:
        raise ValueError(f"data.eval_offsets must start with 0 (index 0 of the evaluation arrays is the "
                         f"primary window), got {offsets}")
    if sess.pool.seq_len != sess.cfg.data.seq_len:
        raise ValueError(f"token pool has seq_len {sess.pool.seq_len}, the config says {sess.cfg.data.seq_len}")
    if sess.pool.n_docs < 1:
        raise ValueError("the token pool holds no evaluation documents")
    dtypes = {p.dtype for p in sess.model.parameters() if p.is_floating_point()}
    if dtypes != {torch.float32}:
        raise ValueError(f"measurements need a float32 model, found parameter dtypes {dtypes}")
    if sess.model.training:
        raise ValueError("measurements need the model in eval mode")


def stale_inputs(sess: Session, stored: dict, **file_hashes: str | dict | None) -> list[str]:
    """Names of the inputs recorded in a stored result that are not those at hand: the fields of
    ``sess.stamp()`` other than the provenance (experiment name, config hash, token pool) and
    the given file hashes (a value may also be a ``{name: hash}`` dict, as from
    :func:`code_sha256`).  A stored result stands in for a recomputation only if this list is
    empty."""
    expected = {key: value for key, value in sess.stamp().items() if key != "provenance"}
    expected.update(file_hashes)
    return [key for key, value in expected.items() if stored.get(key) != value]


def code_sha256(modules: Sequence[types.ModuleType]) -> dict[str, str]:
    """``{module name: SHA-256 of its source file}`` for ``modules``: the code a result is
    computed with.  A stored result whose record differs was computed by other code."""
    out = {}
    for module in modules:
        path = inspect.getsourcefile(module)
        if path is None:
            raise ValueError(f"module {module.__name__} has no source file to hash")
        out[module.__name__] = sha256_file(path)
    return out


def _code_modules(sess: Session) -> list[types.ModuleType]:
    """The modules whose code computes a decomposition: this module, the regression, the
    measurement helpers, the replacement neurons, the adapter base class and the module of the
    session's adapter."""
    return [sys.modules[__name__], rrr, measure, neurons, adapter_base, sys.modules[type(sess.adapter).__module__]]


def check_weights(folded: FoldedQK, spec: ArmSpec, g: Geometry) -> None:
    """The stored weights must be ReLU neurons of the shape the config gives this arm."""
    if folded.activation != "relu" or spec.activation != "relu":
        raise ValueError(f"arm {spec.name} has activation {folded.activation!r} (config: {spec.activation!r}): "
                         "without a ReLU there are no firing rates, hence no dense block and no neuron pairs")
    M = 2 * g.d_head + spec.extra_neurons
    for name, side, H in (("q", folded.q, g.n_q_heads), ("k", folded.k, g.n_k_heads)):
        shapes = (tuple(side.W.shape), tuple(side.b.shape), tuple(side.dec.shape))
        if shapes != ((H, M, g.d_model), (H, M), (H, M, g.d_head)):
            raise ValueError(f"arm {spec.name}, side {name}: weight shapes {shapes} do not match {H} heads x "
                             f"{M} neurons, d_model {g.d_model}, d_head {g.d_head}")
        for tensor in (side.W, side.b, side.dec, side.dp_bias, side.dp_A, side.dp_B):
            if tensor is not None and not bool(torch.isfinite(tensor).all()):
                raise ValueError(f"arm {spec.name}, side {name}: non-finite weights")


def stage_names(ranks: Sequence[int]) -> list[str]:
    """Replacement stages in the order in which they are applied and stored."""
    return ["none", "mean"] + [f"r{int(r)}" for r in ranks] + ["lin"]


def tau_key(tau: float) -> str:
    """JSON key of a dense threshold (same convention as ``credit.credit_summary``)."""
    return str(tau)


def _nanmean(a: np.ndarray, axis=None) -> np.ndarray:
    """Mean over the finite entries; NaN (without a warning) where there is none."""
    ok = np.isfinite(a)
    cnt = ok.sum(axis=axis)
    tot = np.where(ok, a, 0.0).sum(axis=axis)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)


def _attn_kl(logp_ref: torch.Tensor, logp: torch.Tensor) -> torch.Tensor:
    """``KL(ref pattern || pattern)`` per query, ``[B, Hq, T]`` float64 (``measure.pattern_kl64``,
    one document at a time so that the float64 copies stay small)."""
    return torch.cat([measure.pattern_kl64(logp_ref[i:i + 1], logp[i:i + 1]) for i in range(logp.shape[0])])


def _next_kl(logits_ref: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    """``KL(ref || other)`` of the next-token distributions per position, ``[B, T]`` float64
    (``measure.kl_from_logits``, one document at a time)."""
    return torch.cat([measure.kl_from_logits(logits_ref[i:i + 1], logits[i:i + 1])
                      for i in range(logits.shape[0])])


def _fixed_output(x: torch.Tensor, out: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
    """Output function for ``measure.logits_with`` that returns the precomputed attention output
    ``out`` after checking that the hooked forward pass sees the layer input ``x`` it was
    computed from."""

    def fn(x_hook: torch.Tensor) -> torch.Tensor:
        if x_hook.shape != x.shape or not torch.allclose(x_hook, x, rtol=1e-4, atol=1e-5):
            raise RuntimeError("the hooked forward pass saw a different layer input than the one "
                               "the replacement was computed from")
        return out

    return fn


# ---------------------------------------------------------------------------- inputs of other stages
def load_eval_arrays(sess: Session, seed: int, arm: str, folded: FoldedQK) -> dict[str, np.ndarray]:
    """Firing rates and per-document credit of an arm from the evaluation stage, shape-checked.

    ``rate_q`` ``[n_off, Hq, M]``, ``rate_k`` ``[n_off, Hk, M]`` (index 0 = offset 0),
    ``credit_q_doc`` ``[n_docs, Hq, M]``, ``credit_k_doc`` ``[n_docs, Hk, M]``,
    ``n_links_doc_head`` ``[n_docs, Hq]``."""
    path = sess.paths.eval_npz(seed, arm)
    if not path.exists():
        raise FileNotFoundError(f"no evaluation file for seed {seed}, arm {arm}: {path}")
    need = ("rate_q", "rate_k", "credit_q_doc", "credit_k_doc", "n_links_doc_head")
    with np.load(path) as f:
        missing = [k for k in need if k not in f.files]
        if missing:
            raise KeyError(f"{path} lacks the arrays {missing}")
        out = {k: np.asarray(f[k]) for k in need}
    n_off, n_docs = len(sess.cfg.data.eval_offsets), sess.pool.n_docs
    hq, hk = folded.q.n_heads, folded.k.n_heads
    expect = {"rate_q": (n_off, hq, folded.q.n_neurons), "rate_k": (n_off, hk, folded.k.n_neurons),
              "credit_q_doc": (n_docs, hq, folded.q.n_neurons), "credit_k_doc": (n_docs, hk, folded.k.n_neurons),
              "n_links_doc_head": (n_docs, hq)}
    for key, shape in expect.items():
        if out[key].shape != shape:
            raise ValueError(f"{path}: {key} has shape {out[key].shape}, expected {shape}")
    for key in ("rate_q", "rate_k"):
        if not (np.isfinite(out[key]).all() and out[key].min() >= 0.0 and out[key].max() <= 1.0):
            raise ValueError(f"{path}: {key} is not a firing rate in [0, 1]")
    for key in ("credit_q_doc", "credit_k_doc"):
        if not (np.isfinite(out[key]).all() and out[key].min() >= 0.0):
            raise ValueError(f"{path}: {key} must be finite and non-negative")
    return out


def dense_masks(rate0: np.ndarray, taus: Sequence[float]) -> np.ndarray:
    """Dense blocks ``[n_tau, H, M]`` bool from offset-0 firing rates ``[H, M]``: rate >= tau,
    compared in float64 as the evaluation stage does."""
    rate0 = rate0.astype(np.float64)
    return np.stack([rate0 >= float(tau) for tau in taus])


def within_head_credit(credit_doc: np.ndarray) -> np.ndarray:
    """Credit share of every neuron within its head: ``credit_doc`` ``[n_docs, H, M]`` summed
    over documents and normalised to sum 1 over the neurons of each head (``[H, M]`` float64).
    Heads without any credit (no strong link) are NaN."""
    tot = credit_doc.astype(np.float64).sum(0)
    head = tot.sum(1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(head > 0, tot / np.where(head > 0, head, 1.0), np.nan)


@torch.no_grad()
def eval_firing_rates(sess: Session, folded: FoldedQK) -> dict[str, np.ndarray]:
    """Firing rate of every neuron on the evaluation documents at offset 0: fraction of all
    tokens (all documents, all positions) with activation > 0.  ``{"q": [Hq, M], "k": [Hk, M]}``."""
    ad, dev = sess.adapter, sess.device
    ids_all = sess.pool.eval_windows(0)
    counts = {s: torch.zeros(folded.side(s).n_heads, folded.side(s).n_neurons, dtype=torch.float64, device=dev)
              for s in SIDES}
    for _, ids in measure.batches(ids_all, sess.cfg.eval.batch_docs, dev):
        x = ad.capture_x(sess.model, ids)
        for s in SIDES:
            counts[s] += (folded.side(s).acts(x) > 0).sum(dim=(0, 1)).double()
    n_tok = ids_all.shape[0] * ids_all.shape[1]
    return {s: (counts[s] / n_tok).cpu().numpy() for s in SIDES}


def check_stored_rates(sess: Session, folded: FoldedQK, rate0: dict[str, np.ndarray], source: str) -> float:
    """Guard against a stale evaluation file: the offset-0 firing rates on file (``rate0[side]``
    ``[H, M]``, read from ``source``) must be those of the weights at hand.

    Returns the largest absolute difference to :func:`eval_firing_rates`; raises
    ``RuntimeError`` if it exceeds ``max(RATE_GUARD_ABS, 2 / n_tokens)`` (single tokens flipping
    at the float32 noise level are tolerated, other weights are not)."""
    now = eval_firing_rates(sess, folded)
    gap = 0.0
    for s in SIDES:
        on_file = np.asarray(rate0[s], dtype=np.float64)
        if on_file.shape != now[s].shape:
            raise ValueError(f"{source}: offset-0 rates of side {s} have shape {on_file.shape}, the weights "
                             f"have {now[s].shape}")
        gap = max(gap, float(np.abs(now[s] - on_file).max()))
    if not gap <= max(RATE_GUARD_ABS, 2.0 / (sess.pool.n_docs * sess.pool.seq_len)):
        raise RuntimeError(f"the firing rates in {source} are not those of the weights at hand (largest "
                           f"difference {gap:.4f}): the evaluation file is stale, rerun the evaluation")
    return gap


# ---------------------------------------------------------------------------- neighbour sets
def neighbor_target(credit: np.ndarray, dense: np.ndarray) -> float:
    """Target credit of the neighbour set of one block (preregistration, section 6 "Nachbarn"):
    the smaller of the block's credit and half the credit of the head's other neurons,
    ``min(c_D, 0.5 * c_S)`` with ``c_D = credit[dense].sum()``, ``c_S = credit[~dense].sum()``.

    ``credit`` ``[M]``: within-head credit shares (sum 1; NaN if the head has no credit),
    ``dense`` ``[M]`` bool.  Equal to ``c_D`` while the block holds at most a third of the
    head's credit.  NaN without a dense neuron or without credit in the head; 0 for a block
    without credit or one that holds all of the head's credit."""
    credit = np.asarray(credit, dtype=np.float64)
    dense = np.asarray(dense, dtype=bool)
    if credit.shape != dense.shape or credit.ndim != 1:
        raise ValueError(f"credit {credit.shape} and dense {dense.shape} must be vectors of equal length")
    if not dense.any() or not np.isfinite(credit).all():
        return NAN
    return float(min(credit[dense].sum(), 0.5 * credit[~dense].sum()))


def sample_neighbor_set(credit: np.ndarray, dense: np.ndarray, tol: float, rng: np.random.Generator,
                        max_attempts: int = NEIGHBOR_ATTEMPTS) -> np.ndarray | None:
    """Random set of non-dense neurons of one head whose credit matches the block's target.

    ``credit`` ``[M]``: within-head credit shares (sum 1; NaN if the head has no credit);
    ``dense`` ``[M]`` bool: the dense block; the target is :func:`neighbor_target`.  One attempt
    walks through a random permutation of the non-dense neurons and adds a neuron whenever the
    running sum stays ``<= target * (1 + tol)`` (a neuron that would overshoot is passed over,
    a neuron without credit is added); it succeeds as soon as the sum is ``>= target * (1 -
    tol)``.  Returns the set as a bool mask ``[M]``, or ``None`` if the target is undefined or
    zero (no dense block, no credit in the head or in the block, a block with all of the head's
    credit), if even all non-dense neurons that fit below the upper edge do not reach the lower
    one, or if no attempt out of ``max_attempts`` succeeds."""
    target = neighbor_target(credit, dense)
    if not np.isfinite(target) or target <= 0.0:
        return None
    credit = np.asarray(credit, dtype=np.float64)
    dense = np.asarray(dense, dtype=bool)
    lo, hi = target * (1.0 - tol), target * (1.0 + tol)
    cand = np.flatnonzero(~dense)
    cand_credit = credit[cand]
    if float(cand_credit[cand_credit <= hi].sum()) < lo:  # even all neurons that fit are not enough
        return None
    for _ in range(max_attempts):
        total = 0.0
        chosen: list[int] = []
        for i in rng.permutation(len(cand)):
            if total + cand_credit[i] <= hi:
                total += float(cand_credit[i])
                chosen.append(int(cand[i]))
                if total >= lo:
                    mask = np.zeros(dense.shape, dtype=bool)
                    mask[chosen] = True
                    return mask
    return None


def draw_neighbor_sets(credit: dict[str, np.ndarray], dense: dict[str, np.ndarray], n_draws: int, tol: float,
                       seed: int, arm: str) -> dict[str, dict[str, np.ndarray]]:
    """Neighbour sets for every draw, side and head.

    ``credit[side]`` ``[H, M]`` (:func:`within_head_credit`), ``dense[side]`` ``[H, M]`` bool.
    Draw ``j`` uses one generator seeded by ``(seed, crc32(arm), j)``, consumed in the order
    query heads 0.., then key heads 0...  Returns per side

    ``mask``          ``[n_draws, H, M]`` bool (all False where there is no set)
    ``ratio``         ``[n_draws, H]`` the set's credit / the block's credit ``c_D`` (NaN: no set)
    ``target_ratio``  ``[H]`` :func:`neighbor_target` / ``c_D`` (NaN: no block, no credit in the
                      head or in the block); below 1 for a block with more than a third of the
                      head's credit
    ``size``          ``[n_draws, H]`` int16 number of neurons in the set (-1: no set)
    ``zero_credit``   ``[n_draws, H]`` int16 neurons of the set without any credit (-1: no set)"""
    out: dict[str, dict[str, np.ndarray]] = {}
    for s in SIDES:
        H, M = dense[s].shape
        if credit[s].shape != (H, M):
            raise ValueError(f"side {s}: credit {credit[s].shape} does not match the dense mask {(H, M)}")
        c_d = (np.asarray(credit[s], dtype=np.float64) * dense[s]).sum(1)  # [H]; NaN: head without credit
        target = np.array([neighbor_target(credit[s][h], dense[s][h]) for h in range(H)])
        with np.errstate(invalid="ignore", divide="ignore"):
            target_ratio = np.where(dense[s].any(1) & (c_d > 0), target / np.where(c_d > 0, c_d, 1.0), np.nan)
        out[s] = {"mask": np.zeros((n_draws, H, M), dtype=bool),
                  "ratio": np.full((n_draws, H), np.nan, dtype=np.float64),
                  "target_ratio": target_ratio,
                  "size": np.full((n_draws, H), -1, dtype=np.int16),
                  "zero_credit": np.full((n_draws, H), -1, dtype=np.int16)}
    tag = zlib.crc32(arm.encode("utf-8"))
    for j in range(n_draws):
        rng = np.random.default_rng([int(seed), tag, j])
        for s in SIDES:
            for h in range(dense[s].shape[0]):
                mask = sample_neighbor_set(credit[s][h], dense[s][h], tol, rng)
                if mask is None:
                    continue
                if (mask & dense[s][h]).any():
                    raise AssertionError("a neighbour set contains a dense neuron")
                out[s]["mask"][j, h] = mask
                out[s]["ratio"][j, h] = credit[s][h][mask].sum() / credit[s][h][dense[s][h]].sum()
                out[s]["size"][j, h] = int(mask.sum())
                out[s]["zero_credit"][j, h] = int((credit[s][h][mask] == 0).sum())
    return out


def pooled_block_credit(credit_doc: np.ndarray, dense: np.ndarray, n_links: int) -> np.ndarray:
    """Pooled layer credit of the block of every head of one side, ``[H]`` float64:
    ``credit_doc[:, h, dense[h]].sum() / n_links`` -- the block's part of the evaluation
    stage's pooled credit ``credit_doc.sum(0) / n_links`` (``credit_doc`` ``[n_docs, H, M]``
    summed credit shares, ``n_links`` the strong links of the layer).  0 for a head without
    block and everywhere if there is no strong link."""
    credit_doc = np.asarray(credit_doc, dtype=np.float64)
    if credit_doc.ndim != 3 or credit_doc.shape[1:] != dense.shape:
        raise ValueError(f"credit {credit_doc.shape} does not match the dense mask {dense.shape}")
    return (credit_doc.sum(0) * dense).sum(1) / max(int(n_links), 1)


def uncovered_share(block_credit: dict[str, np.ndarray], n_matched: dict[str, np.ndarray], n_draws: int) -> float:
    """Share of the layer's dense credit (both sides added) that lies in blocks for which fewer
    than half of the ``n_draws`` draws found a neighbour set.  ``block_credit[side]`` ``[H]``
    (:func:`pooled_block_credit`), ``n_matched[side]`` ``[H]`` draws in which the block found a
    set.  NaN without any draw or without dense credit."""
    total = float(sum(np.asarray(block_credit[s], dtype=np.float64).sum() for s in SIDES))
    if n_draws <= 0 or not total > 0:
        return NAN
    uncovered = sum(float(np.asarray(block_credit[s], dtype=np.float64)[np.asarray(n_matched[s]) < 0.5 * n_draws].sum())
                    for s in SIDES)
    return uncovered / total


# ---------------------------------------------------------------------------- fit on the stream
@dataclass
class SideStats:
    """Centred moments over all tokens of the held-out stream between the layer input ``x``
    and the activations ``z`` of the neurons of one side (float64)."""

    mean_z: torch.Tensor  # [H, M]      E[z]
    cov_xz: torch.Tensor  # [H, m, M]   E[(x - Ex)^T (z - Ez)] per head
    cov_zz: torch.Tensor  # [H, M, M]   E[(z - Ez)^T (z - Ez)] per head


@torch.no_grad()
def stream_neuron_stats(sess: Session, folded: FoldedQK, x_mean: torch.Tensor, cov_xx: torch.Tensor,
                        n_expected: int) -> dict[str, SideStats]:
    """One pass over ``pool.stream_val_ids()`` (all positions): raw sums of ``z``, ``x^T z`` and
    ``z^T z`` per head in float64 on the device, centred at the end.

    The pass also sums ``x`` and ``x^T x`` and refuses to continue if the token count, the mean
    or any entry of the covariance disagree with the layer-input statistics on file (``x_mean``
    ``[m]``, ``cov_xx`` ``[m, m]``, ``n_expected``): the regressions would combine moments of
    different data.  With ``sd_i`` the standard deviations of this pass and ``f`` their mean,
    the mean may differ by at most ``XSTATS_GUARD_REL * (sd_i + f)`` per dimension and the
    covariance entry ``(i, j)`` by at most ``XSTATS_GUARD_REL * (sd_i + f) * (sd_j + f)``."""
    ad, dev = sess.adapter, sess.device
    m = ad.geometry.d_model
    if tuple(x_mean.shape) != (m,) or tuple(cov_xx.shape) != (m, m):
        raise ValueError(f"layer-input statistics have shapes {tuple(x_mean.shape)}, {tuple(cov_xx.shape)}, "
                         f"expected ({m},), ({m}, {m})")
    ids_all = sess.pool.stream_val_ids()
    sum_x = torch.zeros(m, dtype=torch.float64, device=dev)
    sum_xx = torch.zeros(m, m, dtype=torch.float64, device=dev)
    acc = {}
    for s in SIDES:
        H, M = folded.side(s).n_heads, folded.side(s).n_neurons
        acc[s] = {"z": torch.zeros(H * M, dtype=torch.float64, device=dev),
                  "xz": torch.zeros(m, H * M, dtype=torch.float64, device=dev),
                  "zz": torch.zeros(H, M, M, dtype=torch.float64, device=dev)}
    n = 0
    for _, ids in measure.batches(ids_all, sess.cfg.eval.batch_docs, dev):
        x = ad.capture_x(sess.model, ids)
        x64 = x.reshape(-1, m).double()
        N = x64.shape[0]
        n += N
        sum_x += x64.sum(0)
        sum_xx += x64.T @ x64
        for s in SIDES:
            side = folded.side(s)
            H, M = side.n_heads, side.n_neurons
            z64 = side.acts(x).reshape(N, H * M).double()
            acc[s]["z"] += z64.sum(0)
            acc[s]["xz"] += x64.T @ z64
            zh = z64.view(N, H, M).permute(1, 2, 0)  # [H, M, N]
            acc[s]["zz"] += zh @ zh.transpose(1, 2)
    mean_x = sum_x / n
    cov_here = sum_xx / n - torch.outer(mean_x, mean_x)
    std_x = torch.diagonal(cov_here).clamp_min(0.0).sqrt()
    unit = std_x + std_x.mean()  # [m]
    x_mean, cov_xx = x_mean.to(dev, torch.float64), cov_xx.to(dev, torch.float64)
    gap_mean = float(((mean_x - x_mean).abs() / unit).max())
    gap_cov = float(((cov_here - cov_xx).abs() / (unit[:, None] * unit[None, :])).max())
    if n != n_expected or not (gap_mean <= XSTATS_GUARD_REL and gap_cov <= XSTATS_GUARD_REL):
        raise RuntimeError(
            f"the layer-input statistics in {sess.paths.xstats_npz} do not describe the held-out stream of this "
            f"session: {n_expected} tokens on file against {n} here, largest difference of the mean "
            f"{gap_mean:.2e} (in standard deviations), of the covariance {gap_cov:.2e} (in products of standard "
            "deviations).  Delete the file to have it recomputed.")
    stats = {}
    for s in SIDES:
        H, M = folded.side(s).n_heads, folded.side(s).n_neurons
        mean_z = acc[s]["z"] / n
        cov_xz = (acc[s]["xz"] / n - torch.outer(mean_x, mean_z)).view(m, H, M).permute(1, 0, 2).contiguous()
        mz = mean_z.view(H, M)
        cov_zz = acc[s]["zz"] / n - mz[:, :, None] * mz[:, None, :]
        stats[s] = SideStats(mean_z=mz, cov_xz=cov_xz, cov_zz=cov_zz)
    return stats


@dataclass
class SideFit:
    """A block per head of one side and its fitted replacements (tensors on the device)."""

    block: torch.Tensor  # [H, M] bool, True = neuron belongs to the block
    mu: torch.Tensor  # [H, d] float32: mean block output over the held-out stream
    A: dict[int, torch.Tensor]  # rank -> [H, r, m] float32 reading directions
    V: dict[int, torch.Tensor]  # rank -> [H, d, r] float32 writing directions
    A_lin: torch.Tensor  # [H, d, m] float32 full-rank map
    r2_in: dict[str, np.ndarray]  # stage -> [H] in-sample explained variance (NaN: empty / constant block)

    @property
    def any(self) -> bool:
        return bool(self.block.any())


@torch.no_grad()
def fit_side(stats: SideStats, cov_xx: torch.Tensor, side: FoldedSide, block: torch.Tensor,
             ranks: Sequence[int], ridge_rel: float) -> SideFit:
    """Mean and reduced-rank regressions of the block output of every head of one side.

    ``block`` ``[H, M]`` bool.  For head ``h`` with decoder rows ``dec_D = dec[h] * block[h]``:
    ``mu = E[z] dec_D``, ``cov_xy = cov_xz dec_D``, ``cov_yy = dec_D^T cov_zz dec_D`` (exact,
    because ``y_D = z dec_D``), then :func:`dauerfeuer.rrr.fit_rrr` with the layer-input
    covariance ``cov_xx``.  Heads with an empty block, or whose block output is constant on the
    stream, get zero maps and NaN ``r2_in``.  Raises ``RuntimeError`` if an in-sample explained
    variance exceeds 1 by more than ``R2_ABOVE_ONE_TOL``: then ``cov_xx`` and the block moments
    cannot come from the same data."""
    H, M, d = side.dec.shape
    m = cov_xx.shape[0]
    if tuple(block.shape) != (H, M) or block.dtype != torch.bool:
        raise ValueError(f"block must be a bool tensor of shape {(H, M)}, got {tuple(block.shape)} {block.dtype}")
    if tuple(stats.cov_xz.shape) != (H, m, M) or tuple(stats.cov_zz.shape) != (H, M, M):
        raise ValueError("the stream statistics do not have the shape of this side")
    dev = side.dec.device
    block = block.to(dev)
    ranks = [int(r) for r in ranks]
    mu = torch.zeros(H, d, dtype=torch.float64, device=dev)
    A = {r: torch.zeros(H, r, m, dtype=torch.float64, device=dev) for r in ranks}
    V = {r: torch.zeros(H, d, r, dtype=torch.float64, device=dev) for r in ranks}
    A_lin = torch.zeros(H, d, m, dtype=torch.float64, device=dev)
    r2 = {name: np.full(H, np.nan) for name in [f"r{r}" for r in ranks] + ["lin"]}
    for h in range(H):
        if not bool(block[h].any()):
            continue
        dec_d = side.dec[h].double() * block[h].double()[:, None]  # [M, d]
        mu[h] = stats.mean_z[h] @ dec_d
        cov_xy = stats.cov_xz[h] @ dec_d
        cov_yy = dec_d.T @ stats.cov_zz[h] @ dec_d
        cov_yy = 0.5 * (cov_yy + cov_yy.T)
        var = float(torch.trace(cov_yy))
        if not var > CONSTANT_BLOCK_REL * (var + float(mu[h] @ mu[h])):
            continue
        fit = fit_rrr(cov_xx, cov_xy, cov_yy, ranks, ridge_rel=ridge_rel)
        top = max(float(value) for value in fit["r2"].values())
        if not top <= 1.0 + R2_ABOVE_ONE_TOL:
            raise RuntimeError(f"head {h}: the regression explains {top:.6f} of the block's variance on the stream "
                               "(more than all of it): the layer-input covariance does not belong to the stream "
                               "moments of the block")
        for r in ranks:
            A[r][h], V[r][h] = fit["A"][r], fit["V"][r]
            r2[f"r{r}"][h] = fit["r2"][r]
        A_lin[h] = fit["A"]["lin"]
        r2["lin"][h] = fit["r2"]["lin"]
    return SideFit(block=block, mu=mu.float(), A={r: a.float() for r, a in A.items()},
                   V={r: v.float() for r, v in V.items()}, A_lin=A_lin.float(), r2_in=r2)


def replacement(fit: SideFit, stage: str, xc: torch.Tensor) -> torch.Tensor | None:
    """What stands in for the block output at ``stage``: ``None`` (stage ``none``), the mean
    ``[1, 1, H, d]`` (stage ``mean``) or ``mu + ((x - x_mean) @ A^T) @ V^T`` ``[B, T, H, d]``.
    ``xc`` ``[B, T, m]`` is the centred layer input ``x - x_mean``."""
    if stage == "none":
        return None
    mu = fit.mu[None, None]
    if stage == "mean":
        return mu
    if stage == "lin":
        H, d, m = fit.A_lin.shape
        return mu + F.linear(xc, fit.A_lin.reshape(H * d, m)).view(*xc.shape[:-1], H, d)
    r = int(stage[1:])
    A, V = fit.A[r], fit.V[r]
    H, _, m = A.shape
    u = F.linear(xc, A.reshape(H * r, m)).view(*xc.shape[:-1], H, r)
    return mu + torch.einsum("bthr,hdr->bthd", u, V)


# ---------------------------------------------------------------------------- distance R2
class DistanceR2:
    """Cross-validated share of the variance of centred score maps that the relative distance
    ``t - s`` explains alone.

    Model: ``map[t, s] = f(t - s)`` on the admissible entries ``mask`` ``[T, T]``; ``f`` is the
    mean per distance over one fold of documents and is evaluated on the other fold, and vice
    versa.  ``r2 = 1 - SSE / SST`` pooled over both folds, with ``SST = sum(map^2)`` (the maps
    are centred per query, so the reference is zero).  Only per-distance sums are kept:
    ``SSE_A = sum(c^2)_A - 2 sum_d f_B(d) S_A(d) + sum_d f_B(d)^2 n_A(d)``.

    A map that is a function of ``t - s`` alone gives 1.  The maps of the pipeline are centred
    per query first (:func:`dauerfeuer.measure.centered`): the centred version of such a map,
    ``g(t - s) - mean_{s'} g(t - s')``, depends on ``t`` through the mean as well and gives less
    than 1, the less the broader ``g`` is.

    ``update`` takes maps with any leading shape ``lead`` (e.g. heads); ``result`` has that shape."""

    def __init__(self, mask: torch.Tensor, lead: tuple[int, ...] = ()) -> None:
        if mask.ndim != 2 or mask.shape[0] != mask.shape[1] or mask.dtype != torch.bool:
            raise ValueError("mask must be a square bool matrix [T, T]")
        T = mask.shape[0]
        dev = mask.device
        idx = torch.arange(T, device=dev)
        self.T, self.lead = T, tuple(lead)
        # rows = query t, columns = key s; entries above the diagonal are never admissible
        self._dist = (idx[:, None] - idx[None, :]).clamp_min(0).reshape(-1)
        self._mask = (mask & (idx[None, :] <= idx[:, None])).reshape(-1).double()
        self._count = torch.zeros(T, dtype=torch.float64, device=dev).index_add_(0, self._dist, self._mask)
        self.sum_sq = torch.zeros(2, *self.lead, dtype=torch.float64, device=dev)
        self.sum_d = torch.zeros(2, *self.lead, T, dtype=torch.float64, device=dev)
        self.count = torch.zeros(2, T, dtype=torch.float64, device=dev)
        self.n_maps = [0, 0]

    def update(self, maps: torch.Tensor, fold: int) -> None:
        """Add one document's maps ``[*lead, T, T]`` to ``fold`` (0 or 1)."""
        if tuple(maps.shape) != (*self.lead, self.T, self.T):
            raise ValueError(f"maps must have shape {(*self.lead, self.T, self.T)}, got {tuple(maps.shape)}")
        flat = maps.reshape(*self.lead, self.T * self.T).double() * self._mask
        self.sum_sq[fold] += flat.pow(2).sum(-1)
        self.sum_d[fold].index_add_(-1, self._dist, flat)
        self.count[fold] += self._count
        self.n_maps[fold] += 1

    def result(self) -> torch.Tensor:
        """``r2`` ``[*lead]`` float64; NaN where the maps are identically zero or a fold is empty."""
        nan = torch.full(self.lead, NAN, dtype=torch.float64, device=self.sum_sq.device)
        if min(self.n_maps) == 0:
            return nan
        cnt = self.count.view(2, *([1] * len(self.lead)), self.T)
        f = torch.where(cnt > 0, self.sum_d / cnt.clamp_min(1.0), torch.zeros_like(self.sum_d))
        sse = torch.zeros(self.lead, dtype=torch.float64, device=self.sum_sq.device)
        for a, b in ((0, 1), (1, 0)):
            sse = sse + self.sum_sq[a] - 2.0 * (f[b] * self.sum_d[a]).sum(-1) + (f[b].pow(2) * cnt[a]).sum(-1)
        sst = self.sum_sq[0] + self.sum_sq[1]
        return torch.where(sst > 0, 1.0 - sse / sst.clamp_min(1e-300), nan)


def distance_r2(maps: torch.Tensor, mask: torch.Tensor) -> float:
    """Cross-validated distance-R2 of the centred maps ``[n_docs, T, T]`` of one head.

    ``mask`` ``[T, T]`` bool marks the admissible (query ``t``, key ``s``) entries; entries with
    ``s > t`` never count.  Documents with an even index form one fold, documents with an odd
    index the other (see :class:`DistanceR2`).  NaN for fewer than two documents or maps that
    vanish on the mask."""
    if maps.ndim != 3:
        raise ValueError(f"maps must have shape [n_docs, T, T], got {tuple(maps.shape)}")
    acc = DistanceR2(mask)
    for i in range(maps.shape[0]):
        acc.update(maps[i], i % 2)
    return float(acc.result())


def link_query_mask(T: int, min_query_pos: int, device: torch.device) -> torch.Tensor:
    """Admissible entries ``[T, T]`` of a centred score map: keys ``1 <= s <= t`` (the sink
    position 0 is left out, as in ``measure.centered(scores, key_min=1)``) at queries
    ``t >= min_query_pos`` (the restriction of strong links)."""
    idx = torch.arange(T, device=device)
    return (idx[None, :] <= idx[:, None]) & (idx[None, :] >= 1) & (idx[:, None] >= min_query_pos)


# ---------------------------------------------------------------------------- logit blocks
def has_dense_path(side: FoldedSide) -> bool:
    return side.dp_bias is not None or side.dp_A is not None


def block_names(folded: FoldedQK) -> list[str]:
    """Names of the logit blocks, query part first, then key part: ``d`` block neurons,
    ``s`` all other neurons, ``p`` dense path (static bias + low-rank map; only for a side that
    has one).  Four blocks without a dense path, nine with one on both sides."""
    q_parts = ("d", "s", "p") if has_dense_path(folded.q) else ("d", "s")
    k_parts = ("d", "s", "p") if has_dense_path(folded.k) else ("d", "s")
    return [a + b for a in q_parts for b in k_parts]


def _side_parts(side: FoldedSide, z: torch.Tensor, x: torch.Tensor, block: torch.Tensor) -> dict[str, torch.Tensor]:
    """Raw query / key of one document split into parts (float64, each ``[1, T, H, d]``):
    ``d`` block neurons, ``s`` all other neurons, ``p`` dense path (only if the side has one).
    ``z`` ``[T, H, M]`` activations, ``x`` ``[T, m]`` layer input, ``block`` ``[H, M]`` bool."""
    z64, dec = z.double(), side.dec.double()
    in_block = block.double()
    parts = {"d": torch.einsum("thm,hmd->thd", z64 * in_block, dec)[None],
             "s": torch.einsum("thm,hmd->thd", z64 * (1.0 - in_block), dec)[None]}
    path = side.dense_path(x)
    if path is not None:
        parts["p"] = path.double()[None]
    return parts


class _BlockAccumulator:
    """Sums for the logit-block statistics of one block assignment (per block and query head)."""

    def __init__(self, names: list[str], n_heads: int, mask: torch.Tensor) -> None:
        dev = mask.device
        self.cross = torch.zeros(len(names), n_heads, dtype=torch.float64, device=dev)
        self.square = torch.zeros(len(names), n_heads, dtype=torch.float64, device=dev)
        self.dist = [DistanceR2(mask, (n_heads,)) for _ in names]

    def update(self, index: int, c_block: torch.Tensor, c_full: torch.Tensor, fold: int) -> None:
        """Add one document: ``c_block`` ``[Hq, T, T]`` centred map of block ``index`` (zero
        outside the mask), ``c_full`` ``[Hq, T, T]`` the centred full map."""
        self.cross[index] += (c_block * c_full).sum((-1, -2))
        self.square[index] += c_block.pow(2).sum((-1, -2))
        self.dist[index].update(c_block, fold)

    def result(self, full_square: torch.Tensor) -> dict[str, np.ndarray]:
        """Per block and head ``[n_block, Hq]``: ``cov_share = sum(c_block * c_full) /
        sum(c_full^2)``, ``var_ratio = sum(c_block^2) / sum(c_full^2)`` (sums over documents and
        admissible entries; NaN where the full map vanishes) and ``r2_dist`` (:class:`DistanceR2`)."""
        nan = torch.full_like(self.cross, NAN)
        ok = (full_square > 0)[None].expand_as(self.cross)
        den = full_square.clamp_min(1e-300)[None]
        return {"cov_share": torch.where(ok, self.cross / den, nan).cpu().numpy(),
                "var_ratio": torch.where(ok, self.square / den, nan).cpu().numpy(),
                "r2_dist": torch.stack([d.result() for d in self.dist]).cpu().numpy()}


# ---------------------------------------------------------------------------- pass over the documents
@dataclass
class BlockSet:
    """One assignment of a block to every head and side, with its fits, and what to measure."""

    q: SideFit
    k: SideFit
    scopes: tuple[str, ...]  # which sides are replaced: "both", "q", "k"
    stages: tuple[str, ...]  # replacement stages whose damage is measured
    fit_stages: tuple[str, ...]  # stages whose out-of-sample fit quality is measured
    logits: bool  # also the next-token KL (one hooked forward pass per stage and scope)
    vs_intact: bool  # also KL(intact arm || modified arm)
    token_stages: tuple[str, ...]  # stages (scope "both") whose per-token KLs are kept
    logit_blocks: bool  # logit-block analysis on the first ``cfg.eval.block_docs`` documents

    def side(self, which: str) -> SideFit:
        return self.q if which == "q" else self.k


@torch.no_grad()
def evaluate_sets(sess: Session, folded: FoldedQK, x_mean: torch.Tensor | None, sets: Sequence[BlockSet],
                  record_intact: bool) -> dict:
    """One pass over the evaluation documents (offset 0) measuring every block set.

    Per batch: native forward pass, the intact arm, then for every set, stage and scope the arm
    with the blocks of the scope's sides masked (``q_mask`` / ``k_mask``) and the stage's
    replacement added to the raw queries / keys (``folded.attend``).  ``x_mean`` ``[m]`` is the
    layer-input mean the regressions were centred with (needed only if there are sets).

    Returns ``{"intact": ..., "sets": [...], "maps": ...}``; all arrays are float64 numpy.

    ``intact`` (only with ``record_intact``): ``kl_attn`` ``[n_docs, Hq]`` (mean over query
    positions of KL(native pattern || arm pattern)), ``kl_next`` ``[n_docs]`` (mean over all
    positions of KL(native || arm) of the next-token distribution), and the per-token versions
    ``kl_attn_tok`` (mean over heads) and ``kl_next_tok`` ``[n_docs, T]``.

    Per set: ``kl_attn`` ``[n_scope, n_stage, n_docs, Hq]`` and ``kl_next`` ``[n_scope, n_stage,
    n_docs]`` against native (``kl_next`` only with ``logits``), ``kl_attn_vs`` / ``kl_next_vs``
    (same shapes, only with ``vs_intact``) against the intact arm, ``tok_attn[stage]`` /
    ``tok_next[stage]`` ``[n_docs, T]`` (scope ``both``), ``r2_out[side]`` ``[n_fit_stage, H]`` =
    ``1 - sum ||y_D - y_hat||^2 / sum ||y_D - mu_D||^2`` over all tokens of the documents (NaN
    for an empty or constant block), and ``blocks`` (see :class:`_BlockAccumulator`; ``None``
    without ``logit_blocks``).

    ``maps`` (if any set asks for logit blocks): ``r2_dist_full`` / ``r2_dist_native`` ``[Hq]``
    for the centred score map of the intact arm and of the native model, ``full_square``
    ``[Hq]`` the sum of the squared centred full map over the documents and admissible entries
    (0: the map vanishes there), ``n_docs``, and ``identity_max_rel_err``, the largest deviation
    of the score map rebuilt from the parts from the forward pass's own score map, relative to
    the largest score."""
    cfg, ad, dev = sess.cfg, sess.adapter, sess.device
    g = ad.geometry
    ids_all = sess.pool.eval_windows(0)
    n_docs, T = ids_all.shape
    n_block_docs = min(cfg.eval.block_docs, n_docs)
    want_logits = record_intact or any(s.logits for s in sets)
    want_blocks = any(s.logit_blocks for s in sets)
    if sets and x_mean is None:
        raise ValueError("block sets need the layer-input mean their regressions were centred with")
    if any(s.vs_intact for s in sets) and not record_intact:
        raise ValueError("KLs against the intact arm need record_intact=True")
    for s in sets:
        if any(sc not in SCOPES for sc in s.scopes) or any(st not in s.stages for st in s.token_stages):
            raise ValueError(f"inconsistent block set: scopes {s.scopes}, stages {s.stages}, "
                             f"token stages {s.token_stages}")
    x_mean32 = None if x_mean is None else x_mean.to(dev, torch.float32)

    def full(*shape: int) -> np.ndarray:
        return np.full(shape, NAN, dtype=np.float64)

    intact = None
    if record_intact:
        intact = {"kl_attn": full(n_docs, g.n_q_heads), "kl_next": full(n_docs),
                  "kl_attn_tok": full(n_docs, T), "kl_next_tok": full(n_docs, T)}
    results, sums = [], []
    for s in sets:
        n_sc, n_st = len(s.scopes), len(s.stages)
        results.append({
            "kl_attn": full(n_sc, n_st, n_docs, g.n_q_heads),
            "kl_attn_vs": full(n_sc, n_st, n_docs, g.n_q_heads) if s.vs_intact else None,
            "kl_next": full(n_sc, n_st, n_docs) if s.logits else None,
            "kl_next_vs": full(n_sc, n_st, n_docs) if s.logits and s.vs_intact else None,
            "tok_attn": {st: full(n_docs, T) for st in s.token_stages},
            "tok_next": {st: full(n_docs, T) for st in s.token_stages if s.logits}})
        sums.append({
            "sse": {w: torch.zeros(len(s.fit_stages), s.side(w).block.shape[0], dtype=torch.float64, device=dev)
                    for w in SIDES},
            "sst": {w: torch.zeros(s.side(w).block.shape[0], dtype=torch.float64, device=dev) for w in SIDES}})

    mask = link_query_mask(T, cfg.eval.link_min_query_pos, dev)
    names = block_names(folded)
    block_acc = [(_BlockAccumulator(names, g.n_q_heads, mask) if s.logit_blocks else None) for s in sets]
    full_square = torch.zeros(g.n_q_heads, dtype=torch.float64, device=dev)
    dist_full, dist_native = DistanceR2(mask, (g.n_q_heads,)), DistanceR2(mask, (g.n_q_heads,))
    identity_err = 0.0

    for sl, ids in measure.batches(ids_all, cfg.eval.batch_docs, dev):
        if want_logits:
            nat = measure.native_pass(sess.model, ad, ids)
            logits_nat = nat["logits"]
        else:
            x_nat = ad.capture_x(sess.model, ids)
            v_nat = ad.native_v(x_nat)
            nat = {"x": x_nat, "v": v_nat, **ad.attend(x_nat, ad.native_q(x_nat), ad.native_k(x_nat), v=v_nat)}
            logits_nat = None
        x, v, logp_nat, scores_nat = nat["x"], nat["v"], nat["logp"], nat["scores"]
        del nat
        att0 = folded.attend(ad, x, v=v)
        logp0 = att0["logp"]
        z = {w: folded.side(w).acts(x) for w in SIDES}
        logits0 = None
        if record_intact:
            kl = _attn_kl(logp_nat, logp0)
            intact["kl_attn"][sl] = kl.mean(2).cpu().numpy()
            intact["kl_attn_tok"][sl] = kl.mean(1).cpu().numpy()
            logits0 = measure.logits_with(sess.model, ad, ids, _fixed_output(x, att0["out"]))
            kl = _next_kl(logits_nat, logits0)
            intact["kl_next"][sl] = kl.mean(1).cpu().numpy()
            intact["kl_next_tok"][sl] = kl.cpu().numpy()

        xc = x - x_mean32 if sets else None
        for s, res, sm in zip(sets, results, sums):
            keep = {w: (~s.side(w).block).to(x.dtype) for w in SIDES}
            y = {}
            if s.fit_stages:
                for w in SIDES:
                    fit = s.side(w)
                    y[w] = torch.einsum("bthm,hmd->bthd", z[w] * fit.block.to(x.dtype), folded.side(w).dec)
                    sm["sst"][w] += (y[w] - fit.mu[None, None]).double().pow(2).sum(dim=(0, 1, 3))
            for stage in dict.fromkeys((*s.stages, *s.fit_stages)):
                add = {w: replacement(s.side(w), stage, xc) for w in SIDES}
                if stage in s.fit_stages:
                    fi = s.fit_stages.index(stage)
                    for w in SIDES:
                        sm["sse"][w][fi] += (y[w] - add[w]).double().pow(2).sum(dim=(0, 1, 3))
                if stage not in s.stages:
                    continue
                si = s.stages.index(stage)
                for ci, scope in enumerate(s.scopes):
                    use = {w: scope in ("both", w) and s.side(w).any for w in SIDES}
                    att = folded.attend(ad, x,
                                        q_mask=keep["q"] if use["q"] else None,
                                        k_mask=keep["k"] if use["k"] else None,
                                        q_add=add["q"] if use["q"] else None,
                                        k_add=add["k"] if use["k"] else None, v=v)
                    kl = _attn_kl(logp_nat, att["logp"])
                    res["kl_attn"][ci, si, sl] = kl.mean(2).cpu().numpy()
                    keep_tok = scope == "both" and stage in s.token_stages
                    if keep_tok:
                        res["tok_attn"][stage][sl] = kl.mean(1).cpu().numpy()
                    if s.vs_intact:
                        res["kl_attn_vs"][ci, si, sl] = _attn_kl(logp0, att["logp"]).mean(2).cpu().numpy()
                    if s.logits:
                        logits = measure.logits_with(sess.model, ad, ids, _fixed_output(x, att["out"]))
                        kl = _next_kl(logits_nat, logits)
                        res["kl_next"][ci, si, sl] = kl.mean(1).cpu().numpy()
                        if keep_tok:
                            res["tok_next"][stage][sl] = kl.cpu().numpy()
                        if s.vs_intact:
                            res["kl_next_vs"][ci, si, sl] = _next_kl(logits0, logits).mean(1).cpu().numpy()
                        del logits
                    del att

        if want_blocks and sl.start < n_block_docs:
            for b in range(min(sl.stop, n_block_docs) - sl.start):
                doc = sl.start + b
                den = {w: (None if att0[f"{w}_denom"] is None else att0[f"{w}_denom"][b:b + 1].double())
                       for w in SIDES}
                c_full = None
                for s, acc in zip(sets, block_acc):
                    if acc is None:
                        continue
                    tilde = {}
                    for w in SIDES:
                        parts = _side_parts(folded.side(w), z[w][b], x[b], s.side(w).block)
                        tilde[w] = {name: ad.post(w, part, denom=den[w])[0] for name, part in parts.items()}
                    if c_full is None:  # the same for every set: all parts together
                        q_all = torch.stack(list(tilde["q"].values())).sum(0)
                        k_all = torch.stack(list(tilde["k"].values())).sum(0)
                        scores_full = ad.scores(q_all, k_all)[0]
                        ref = att0["scores"][b].double()
                        identity_err = max(identity_err, float((scores_full - ref).abs().max()
                                                               / ref.abs().max().clamp_min(1e-30)))
                        if not identity_err <= BLOCK_IDENTITY_TOL:
                            raise RuntimeError(
                                f"the logit blocks do not add up to the forward pass's score map "
                                f"(relative deviation {identity_err:.3e}, document {doc})")
                        c_full = measure.centered(scores_full, key_min=1)[0] * mask
                        full_square += c_full.pow(2).sum((-1, -2))
                        dist_full.update(c_full, doc % 2)
                        dist_native.update(measure.centered(scores_nat[b].double(), key_min=1)[0] * mask, doc % 2)
                    for bi, name in enumerate(names):
                        scores_block = ad.scores(tilde["q"][name[0]], tilde["k"][name[1]])[0]
                        acc.update(bi, measure.centered(scores_block, key_min=1)[0] * mask, c_full, doc % 2)

    for s, res, sm, acc in zip(sets, results, sums, block_acc):
        res["r2_out"] = {}
        for w in SIDES:
            sse, sst = sm["sse"][w], sm["sst"][w][None]
            r2 = torch.where(sst > 0, 1.0 - sse / sst.clamp_min(1e-300), torch.full_like(sse, NAN))
            res["r2_out"][w] = r2.cpu().numpy()
        res["blocks"] = acc.result(full_square) if acc is not None else None
    maps_out = None
    if want_blocks:
        maps_out = {"r2_dist_full": dist_full.result().cpu().numpy(),
                    "r2_dist_native": dist_native.result().cpu().numpy(),
                    "full_square": full_square.cpu().numpy(),
                    "identity_max_rel_err": identity_err, "n_docs": n_block_docs}
    return {"intact": intact, "sets": results, "maps": maps_out}


# ---------------------------------------------------------------------------- one arm
def _head_validity(matched: dict[str, np.ndarray], has_block: dict[str, np.ndarray], q_to_k: Sequence[int]
                   ) -> np.ndarray:
    """``[n_draws, Hq]`` bool: the query head has a dense block on at least one side (its own
    query side or the key head it reads) and, in this draw, a neighbour set on every side on
    which it has one -- only then is the head's neighbour result the counterpart of its dense
    block.  ``matched[side]`` ``[n_draws, H]``, ``has_block[side]`` ``[H]``."""
    q2k = list(q_to_k)
    covered_q = matched["q"] | ~has_block["q"][None]
    covered_k = (matched["k"] | ~has_block["k"][None])[:, q2k]
    head_has_block = has_block["q"] | has_block["k"][q2k]
    return covered_q & covered_k & head_has_block[None]


SIDE_NAME = {"q": "query", "k": "key"}


def _heads(flags: np.ndarray) -> str:
    """Indices of the True entries of a head mask ``[H]``, as text."""
    return "[" + ", ".join(str(int(h)) for h in np.flatnonzero(flags)) + "]"


def _never_matched(credit: np.ndarray, dense: np.ndarray, never: np.ndarray, side: str) -> str:
    """Why the blocks ``never`` ``[H]`` of one side found no neighbour set in any draw;
    ``credit`` ``[H, M]`` within-head shares, ``dense`` ``[H, M]`` the blocks."""
    parts = []
    for h in np.flatnonzero(never):
        if not np.isfinite(credit[h]).all():
            why = "no credit in the head"
        elif not credit[h][dense[h]].sum() > 0:
            why = "no credit in the block"
        elif not credit[h][~dense[h]].sum() > 0:
            why = "the block holds all of the head's credit"
        else:
            why = "no set of non-dense neurons within the tolerance of the target credit"
        parts.append(f"head {int(h)} ({why})")
    return f"{SIDE_NAME[side]} blocks without a neighbour set in any draw: " + ", ".join(parts)


def _decompose(sess: Session, seed: int, arm: str) -> tuple[dict, dict[str, np.ndarray]]:
    t0 = time.time()
    cfg, ev, ad, dev, pool = sess.cfg, sess.cfg.eval, sess.adapter, sess.device, sess.pool
    g = ad.geometry
    spec = cfg.arm(arm)
    folded, _ = load_folded(str(sess.paths.weights(seed, arm)), dev)
    check_weights(folded, spec, g)
    stored = load_eval_arrays(sess, seed, arm, folded)

    taus = [float(t) for t in ev.dense_thresholds]
    primary = taus.index(float(ev.dense_primary))
    ranks = [int(r) for r in ev.rrr_ranks]
    stages = stage_names(ranks)
    fit_stages = stages[2:]  # r*, lin
    nb_stages = stages[:-1]  # none, mean, r* (the stages after "intact" in endpoints.STAGES)
    names = block_names(folded)
    n_docs, T, Hq = pool.n_docs, pool.seq_len, g.n_q_heads
    n_heads = {"q": g.n_q_heads, "k": g.n_k_heads}
    n_tau, n_stage = len(taus), len(stages)
    n_draws = int(ev.neighbor_sets)
    n_logit_draws = min(int(ev.neighbor_sets_logits), n_draws)
    n_block_docs = min(int(ev.block_docs), n_docs)
    any_admissible = bool(link_query_mask(T, ev.link_min_query_pos, torch.device("cpu")).any())
    skipped: dict[str, str] = {}
    timing: dict[str, float] = {}

    # ---- blocks: dense neurons by the offset-0 rates of the evaluation stage
    dense = {s: dense_masks(stored[f"rate_{s}"][0], taus) for s in SIDES}  # [n_tau, H, M]
    credit = {s: within_head_credit(stored[f"credit_{s}_doc"]) for s in SIDES}  # [H, M]
    rate_gap = check_stored_rates(sess, folded, {s: stored[f"rate_{s}"][0] for s in SIDES},
                                  f"{sess.paths.eval_npz(seed, arm)} (seed {seed}, arm {arm})")
    any_dense = [bool(dense["q"][ti].any() or dense["k"][ti].any()) for ti in range(n_tau)]
    blocks_json = {}
    for ti, tau in enumerate(taus):
        entry: dict = {"n_dense": int(dense["q"][ti].sum() + dense["k"][ti].sum())}
        for s in SIDES:
            entry[s] = {"n_dense": int(dense[s][ti].sum()),
                        "n_dense_head": dense[s][ti].sum(1).astype(int),
                        "credit_head": (credit[s] * dense[s][ti]).sum(1)}
        blocks_json[tau_key(tau)] = entry
        if not any_dense[ti]:
            skipped[tau_key(tau)] = "no dense neuron at this threshold"
    for s in SIDES:
        no_credit = ~np.isfinite(credit[s]).all(1)
        if no_credit.any():
            skipped[f"credit/{s}"] = (f"{SIDE_NAME[s]} heads {_heads(no_credit)} have no credit (no strong link with "
                                      "positive credit): their credit_head is NaN and their blocks have no neighbour "
                                      "target")
    timing["rates"] = time.time() - t0

    # ---- fit pass: every block of every threshold from one set of neuron-level moments
    t1 = time.time()
    x_mean = cov_xx = stats = None
    xstats_sha = None
    fits: dict[int, dict[str, SideFit]] = {}
    n_stream = 0
    if any(any_dense):
        xs = measure.load_or_compute_xstats(sess.paths.xstats_npz, sess.model, ad, pool.stream_val_ids())
        xstats_sha = sha256_file(sess.paths.xstats_npz)
        x_mean = torch.from_numpy(np.asarray(xs["mean"], dtype=np.float64)).to(dev)
        cov_xx = torch.from_numpy(np.asarray(xs["cov"], dtype=np.float64)).to(dev)
        n_stream = int(xs["n"])
        stats = stream_neuron_stats(sess, folded, x_mean, cov_xx, n_stream)
        for ti in range(n_tau):
            if any_dense[ti]:
                fits[ti] = {s: fit_side(stats[s], cov_xx, folded.side(s), torch.from_numpy(dense[s][ti]).to(dev),
                                        ranks, ev.rrr_ridge) for s in SIDES}
    timing["fit"] = time.time() - t1

    # ---- damage pass: intact arm, then every threshold, scope and stage
    t1 = time.time()
    sets, set_taus = [], []
    for ti in range(n_tau):
        if not any_dense[ti]:
            continue
        scopes = tuple(sc for sc in SCOPES if sc == "both" or fits[ti][sc].any)
        for sc in SCOPES:
            if sc not in scopes:
                skipped[f"{tau_key(taus[ti])}/{sc}"] = f"no dense neuron on the {SIDE_NAME[sc]} side"
        sets.append(BlockSet(q=fits[ti]["q"], k=fits[ti]["k"], scopes=scopes, stages=tuple(stages),
                             fit_stages=tuple(fit_stages) if ti == primary else (), logits=True, vs_intact=True,
                             token_stages=("none", "mean") if ti == primary else (),
                             logit_blocks=ti == primary))
        set_taus.append(ti)
    out = evaluate_sets(sess, folded, x_mean, sets, record_intact=True)
    intact = out["intact"]
    kl_next = np.full((n_tau, len(SCOPES), n_stage + 1, n_docs), NAN)
    kl_attn = np.full((n_tau, len(SCOPES), n_stage + 1, n_docs, Hq), NAN)
    kl_next_vs, kl_attn_vs = kl_next.copy(), kl_attn.copy()
    kl_next[:, :, 0], kl_attn[:, :, 0] = intact["kl_next"], intact["kl_attn"]
    kl_next_vs[:, :, 0], kl_attn_vs[:, :, 0] = 0.0, 0.0  # the intact arm against itself, by definition
    tok = {f"kl_{kind}_tok_{st}": np.full((n_docs, T), NAN) for kind in ("next", "attn") for st in ("none", "mean")}
    r2_in = {s: np.full((len(fit_stages), n_heads[s]), NAN) for s in SIDES}
    r2_out = {s: np.full((len(fit_stages), n_heads[s]), NAN) for s in SIDES}
    blk = {key: np.full((len(names), Hq), NAN) for key in ("cov_share", "var_ratio", "r2_dist")}
    blk_full, blk_native = np.full(Hq, NAN), np.full(Hq, NAN)
    identity_err = NAN
    vanished = np.zeros(Hq, dtype=bool)
    for s, res, ti in zip(sets, out["sets"], set_taus):
        for ci_local, scope in enumerate(s.scopes):
            ci = SCOPES.index(scope)
            kl_next[ti, ci, 1:], kl_attn[ti, ci, 1:] = res["kl_next"][ci_local], res["kl_attn"][ci_local]
            kl_next_vs[ti, ci, 1:], kl_attn_vs[ti, ci, 1:] = res["kl_next_vs"][ci_local], res["kl_attn_vs"][ci_local]
        if ti == primary:
            for st in ("none", "mean"):
                tok[f"kl_next_tok_{st}"], tok[f"kl_attn_tok_{st}"] = res["tok_next"][st], res["tok_attn"][st]
            for w in SIDES:
                r2_in[w] = np.stack([fits[ti][w].r2_in[st] for st in fit_stages])
                r2_out[w] = res["r2_out"][w]
            blk = res["blocks"]
            blk_full, blk_native = out["maps"]["r2_dist_full"], out["maps"]["r2_dist_native"]
            identity_err = out["maps"]["identity_max_rel_err"]
            # the shares add up to 1 in every head; they are undefined exactly where the full map vanishes
            share_sum = blk["cov_share"].sum(0)
            defined = np.isfinite(share_sum)
            vanished = out["maps"]["full_square"] == 0
            if not np.allclose(share_sum[defined], 1.0, atol=1e-6):
                raise RuntimeError(f"covariance shares of the logit blocks do not sum to 1: {share_sum}")
            if not np.array_equal(~defined, vanished):
                raise RuntimeError("covariance shares of the logit blocks are undefined in a head whose centred score "
                                   f"map does not vanish (sums of squares {out['maps']['full_square']})")
    if not any_dense[primary]:
        skipped["blocks_logit"] = "no dense neuron at the primary threshold"
    elif n_block_docs == 0:
        skipped["blocks_logit"] = "eval.block_docs is 0"
    elif not any_admissible:
        skipped["blocks_logit"] = (f"no admissible entry of the score maps: no query position at or after "
                                   f"eval.link_min_query_pos = {ev.link_min_query_pos} in windows of {T} tokens")
    else:
        if n_block_docs < 2:
            skipped["blocks_logit/r2_dist"] = (f"{n_block_docs} document for the logit blocks (eval.block_docs, "
                                               "evaluation documents): the cross-validated distance R2 needs two")
        if vanished.any():
            skipped["blocks_logit/heads"] = (f"the centred score map of query heads {_heads(vanished)} vanishes on "
                                             "the admissible entries: their shares, variance ratios and distance R2 "
                                             "are NaN")
    timing["damage"] = time.time() - t1

    # ---- neighbour control (primary threshold): random sparse sets with the block's target credit
    t1 = time.time()
    dense_p = {s: dense[s][primary] for s in SIDES}
    has_block = {s: dense_p[s].any(1) for s in SIDES}
    n_links = int(stored["n_links_doc_head"].sum())
    block_credit = {s: pooled_block_credit(stored[f"credit_{s}_doc"], dense_p[s], n_links) for s in SIDES}
    nb = draw_neighbor_sets(credit, dense_p, n_draws, ev.neighbor_credit_tol, seed, arm)
    nb_kl_attn = np.full((n_draws, len(nb_stages), n_docs, Hq), NAN)
    nb_kl_next = np.full((n_logit_draws, len(nb_stages), n_docs), NAN)
    nb_r2_out = {s: np.full((n_draws, len(fit_stages), n_heads[s]), NAN) for s in SIDES}
    nb_blk = {key: np.full((n_logit_draws, len(names), Hq), NAN) for key in ("cov_share", "var_ratio", "r2_dist")}
    if any_dense[primary]:
        # A draw in which no block found a set replaces nothing: its numbers are those of the intact
        # arm (measured above), no pass is needed.  All other draws are measured, in chunks.
        touched = [j for j in range(n_draws) if nb["q"]["mask"][j].any() or nb["k"]["mask"][j].any()]
        for j in sorted(set(range(n_draws)) - set(touched)):
            nb_kl_attn[j] = intact["kl_attn"][None]
            if j < n_logit_draws:
                nb_kl_next[j] = intact["kl_next"][None]
        for start in range(0, len(touched), NEIGHBOR_CHUNK):
            draws = touched[start:start + NEIGHBOR_CHUNK]
            nb_sets = []
            for j in draws:
                fit_j = {s: fit_side(stats[s], cov_xx, folded.side(s), torch.from_numpy(nb[s]["mask"][j]).to(dev),
                                     ranks, ev.rrr_ridge) for s in SIDES}
                nb_sets.append(BlockSet(q=fit_j["q"], k=fit_j["k"], scopes=("both",), stages=tuple(nb_stages),
                                        fit_stages=tuple(fit_stages), logits=j < n_logit_draws, vs_intact=False,
                                        token_stages=(), logit_blocks=j < n_logit_draws))
            nb_out = evaluate_sets(sess, folded, x_mean, nb_sets, record_intact=False)
            for j, res in zip(draws, nb_out["sets"]):
                nb_kl_attn[j] = res["kl_attn"][0]
                for s in SIDES:
                    nb_r2_out[s][j] = res["r2_out"][s]
                if j < n_logit_draws:
                    nb_kl_next[j] = res["kl_next"][0]
                    for key in nb_blk:
                        nb_blk[key][j] = res["blocks"][key]
            del nb_sets, nb_out
    matched = {s: np.isfinite(nb[s]["ratio"]) for s in SIDES}  # [n_draws, H]
    n_matched = {s: matched[s].sum(0) for s in SIDES}  # [H]
    valid_head = _head_validity(matched, has_block, g.q_to_k)  # [n_draws, Hq]
    fully_matched = np.logical_and(*[(matched[s] | ~has_block[s][None]).all(1) for s in SIDES])
    fully_matched &= any_dense[primary]
    # a head without its neighbour sets has no neighbour counterpart of the block maps in that draw
    for key in nb_blk:
        nb_blk[key] = np.where(valid_head[:n_logit_draws, None, :], nb_blk[key], NAN)
    if not any_dense[primary]:
        skipped["neighbors"] = "no dense neuron at the primary threshold"
    elif n_draws == 0:
        skipped["neighbors"] = "eval.neighbor_sets is 0"
    else:
        if n_logit_draws == 0:
            skipped["neighbors_logits"] = "eval.neighbor_sets_logits is 0"
        for s in SIDES:
            never = has_block[s] & (n_matched[s] == 0)
            if never.any():
                skipped[f"neighbors/{s}"] = _never_matched(credit[s], dense_p[s], never, s)
        if not fully_matched.any():
            skipped["neighbors/layer"] = ("no draw in which every dense block found its set: the layer numbers of the "
                                          "neighbour control (neighbors.layer) are NaN; per_head_attn uses the valid "
                                          "draws of each head")
        elif n_logit_draws > 0 and not fully_matched[:n_logit_draws].any():
            skipped["neighbors/layer_next"] = (f"none of the first {n_logit_draws} draws (those with a next-token KL) "
                                               "is fully matched: neighbors.layer[stage].kl_next_draws are NaN")
    timing["neighbors"] = time.time() - t1

    # ---- result files
    def layer_entry(ti: int, ci: int, si: int) -> dict:
        return {"kl_next": float(kl_next[ti, ci, si].mean()), "kl_attn": float(kl_attn[ti, ci, si].mean()),
                "kl_next_vs_intact": float(kl_next_vs[ti, ci, si].mean()),
                "kl_attn_vs_intact": float(kl_attn_vs[ti, ci, si].mean())}

    layer = {tau_key(tau): {scope: {st: layer_entry(ti, ci, si + 1) for si, st in enumerate(stages)}
                            for ci, scope in enumerate(SCOPES)} for ti, tau in enumerate(taus)}
    per_head_attn = {tau_key(tau): {st: kl_attn[ti, 0, si + 1].mean(0) for si, st in enumerate(stages)}
                     for ti, tau in enumerate(taus)}
    fit_json = {s: {"r2_in": {st: r2_in[s][fi] for fi, st in enumerate(fit_stages)},
                    "r2_out": {st: r2_out[s][fi] for fi, st in enumerate(fit_stages)}} for s in SIDES}
    valid_f = np.where(valid_head, 1.0, NAN)  # [n_draws, Hq]
    # layer numbers only for fully matched draws: in any other draw some dense block keeps its place
    attn_draws = {st: np.where(fully_matched, nb_kl_attn[:, si].mean((1, 2)), NAN) for si, st in enumerate(nb_stages)}
    next_draws = {st: np.where(fully_matched[:n_logit_draws], nb_kl_next[:, si].mean(1), NAN)
                  for si, st in enumerate(nb_stages)}
    neighbors = {
        "n_draws": n_draws, "n_draws_logits": n_logit_draws,
        "n_matched": {s: np.where(has_block[s], n_matched[s], -1) for s in SIDES},
        "matched_frac": {s: np.where(has_block[s], matched[s].mean(0) if n_draws else NAN, NAN) for s in SIDES},
        "block_credit": block_credit,
        "uncovered_share": uncovered_share(block_credit, n_matched, n_draws),
        "fully_matched": fully_matched, "n_draws_fully_matched": int(fully_matched.sum()),
        "n_draws_head": valid_head.sum(0),
        "layer": {st: {"kl_attn_draws": attn_draws[st], "kl_attn_mean_over_draws": float(_nanmean(attn_draws[st])),
                       "kl_next_draws": next_draws[st]} for st in nb_stages},
        "per_head_attn": {st: _nanmean(nb_kl_attn[:, si].mean(1) * valid_f, axis=0)
                          for si, st in enumerate(nb_stages)},
        "fit": {s: {"r2_out": {st: _nanmean(nb_r2_out[s][:, fi], axis=0) for fi, st in enumerate(fit_stages)}}
                for s in SIDES},
    }
    blocks_logit = {
        "block_names": names, "n_docs": n_block_docs, "identity_max_rel_err": identity_err,
        "per_head": {**{key: {name: blk[key][bi] for bi, name in enumerate(names)} for key in blk},
                     "r2_dist_full": blk_full, "r2_dist_native": blk_native},
        "neighbors": {**{key: {name: _nanmean(nb_blk[key][:, bi], axis=0) for bi, name in enumerate(names)}
                         for key in nb_blk},
                      "n_draws_head": valid_head[:n_logit_draws].sum(0)},
    }
    timing["total"] = time.time() - t0
    result = {
        "seed": seed, "arm": arm, "taus": taus, "primary_tau": taus[primary], "stages": stages,
        "scopes": list(SCOPES), "n_docs": n_docs, "seq_len": T, "n_stream_tokens": n_stream,
        "xstats_sha256": xstats_sha, "rate_guard_max_abs_diff": rate_gap,
        "blocks": blocks_json, "layer": layer,
        "intact": {"kl_next": float(intact["kl_next"].mean()), "kl_attn": float(intact["kl_attn"].mean()),
                   "kl_attn_head": intact["kl_attn"].mean(0)},
        "per_head_attn": per_head_attn, "fit": fit_json, "neighbors": neighbors, "blocks_logit": blocks_logit,
        "skipped": skipped, "timing_s": float(timing["total"]), "timing_parts_s": timing,
    }

    f32 = np.float32
    arrays: dict[str, np.ndarray] = {
        "kl_next_doc": kl_next.astype(f32), "kl_attn_doc_head": kl_attn.astype(f32),
        "kl_next_vs_intact_doc": kl_next_vs.astype(f32), "kl_attn_vs_intact_doc_head": kl_attn_vs.astype(f32),
        **{key: value.astype(f32) for key, value in tok.items()},
        "kl_next_tok_intact": intact["kl_next_tok"].astype(f32),
        "kl_attn_tok_intact": intact["kl_attn_tok"].astype(f32),
        "nb_kl_attn_doc_head": nb_kl_attn.astype(f32), "nb_kl_next_doc": nb_kl_next.astype(f32),
        "nb_valid_head": valid_head, "nb_fully_matched": fully_matched,
        "blk_cov_share": blk["cov_share"], "blk_var_ratio": blk["var_ratio"], "blk_r2_dist": blk["r2_dist"],
        "blk_r2_dist_full": blk_full, "blk_r2_dist_native": blk_native,
        "nb_blk_cov_share": nb_blk["cov_share"], "nb_blk_var_ratio": nb_blk["var_ratio"],
        "nb_blk_r2_dist": nb_blk["r2_dist"],
        "taus": np.asarray(taus, dtype=np.float64),
        "stage_names": np.asarray(["intact"] + stages), "scope_names": np.asarray(SCOPES),
        "nb_stage_names": np.asarray(nb_stages), "fit_stage_names": np.asarray(fit_stages),
        "block_names": np.asarray(names),
    }
    for s in SIDES:
        H, M = n_heads[s], folded.side(s).n_neurons
        fit = fits[primary][s] if primary in fits else None  # no dense neuron: empty blocks, zero maps
        arrays[f"dense_mask_{s}"] = dense[s]
        arrays[f"mu_{s}"] = (np.zeros((H, g.d_head)) if fit is None else fit.mu.cpu().numpy()).astype(f32)
        for r in ranks:
            arrays[f"rrr_A_{s}_r{r}"] = (np.zeros((H, r, g.d_model)) if fit is None
                                         else fit.A[r].cpu().numpy()).astype(f32)
            arrays[f"rrr_V_{s}_r{r}"] = (np.zeros((H, g.d_head, r)) if fit is None
                                         else fit.V[r].cpu().numpy()).astype(f32)
        arrays[f"r2_in_{s}"], arrays[f"r2_out_{s}"] = r2_in[s], r2_out[s]
        arrays[f"nb_mask_{s}"] = nb[s]["mask"]
        arrays[f"nb_credit_ratio_{s}"] = nb[s]["ratio"].astype(f32)
        arrays[f"nb_target_ratio_{s}"] = nb[s]["target_ratio"].astype(f32)
        arrays[f"nb_size_{s}"] = nb[s]["size"].astype(np.int16)
        arrays[f"nb_n_zero_credit_{s}"] = nb[s]["zero_credit"].astype(np.int16)
        arrays[f"nb_r2_out_{s}"] = nb_r2_out[s].astype(f32)
        expect = {f"dense_mask_{s}": (n_tau, H, M), f"nb_mask_{s}": (n_draws, H, M),
                  f"nb_credit_ratio_{s}": (n_draws, H), f"nb_target_ratio_{s}": (H,), f"nb_size_{s}": (n_draws, H),
                  f"nb_n_zero_credit_{s}": (n_draws, H), f"nb_r2_out_{s}": (n_draws, len(fit_stages), H)}
        for key, shape in expect.items():
            if arrays[key].shape != shape:
                raise AssertionError(f"{key} has shape {arrays[key].shape}, expected {shape}")
    return result, arrays


def _decompose_arm(sess: Session, seed: int, arm: str, force: bool) -> tuple[dict, bool]:
    """:func:`decompose_arm`, and whether the result was computed (True) or reused (False)."""
    paths = sess.paths
    weights, eval_npz = paths.weights(seed, arm), paths.eval_npz(seed, arm)
    if not weights.exists():
        raise FileNotFoundError(f"no weights for seed {seed}, arm {arm}: {weights}")
    if not eval_npz.exists():
        raise FileNotFoundError(f"no evaluation file for seed {seed}, arm {arm}: {eval_npz}")
    inputs = {"weights_sha256": sha256_file(weights), "eval_npz_sha256": sha256_file(eval_npz),
              "code_sha256": code_sha256(_code_modules(sess))}
    json_path, npz_path = paths.decompose_json(seed, arm), paths.decompose_npz(seed, arm)
    if not force and json_path.exists() and npz_path.exists():
        stored = read_json(json_path)
        if stored.get("npz_sha256") == sha256_file(npz_path):
            stale = stale_inputs(sess, stored, **inputs)
            if stale:
                raise RuntimeError(
                    f"the decomposition of seed {seed}, arm {arm} in {json_path} was computed from other inputs "
                    f"than are there now ({', '.join(stale)} differ); rerun with force=True")
            return stored, False
        log(f"decompose seed {seed} arm {arm}: {npz_path} is not the file {json_path} records (a run interrupted "
            "between the two writes, or a JSON without the record): both are recomputed")
    check_session(sess)
    with measurement_mode():
        result, arrays = _decompose(sess, seed, arm)
    atomic_save_npz(npz_path, **arrays)
    write_json(json_path, {**sess.stamp(), **inputs, "npz_sha256": sha256_file(npz_path), **result})
    n_dense = result["blocks"][tau_key(result["primary_tau"])]["n_dense"]
    log(f"decompose seed {seed} arm {arm}: {n_dense} dense neurons at {result['primary_tau']}, "
        f"intact kl_next {result['intact']['kl_next']:.3e}, {result['timing_s']:.1f} s")
    return read_json(json_path), True


def decompose_arm(sess: Session, seed: int, arm: str, force: bool = False) -> dict:
    """Staged replacement of the dense block of one (seed, arm); see the module docstring.

    Needs the arm's weights and its evaluation file (firing rates, credit).  Writes
    ``sess.paths.decompose_npz(seed, arm)`` and then ``sess.paths.decompose_json(seed, arm)``
    (with the SHA-256 of the NPZ in it) and returns the stored JSON content.  An existing result
    is returned unchanged unless ``force`` -- but only if its two files belong together (the
    NPZ is the one the JSON records; otherwise an earlier run was interrupted between the two
    writes and both are recomputed) and it was computed under this session's config and token
    pool, by the code at hand, from the weights and the evaluation file that are there now
    (config hash, pool hashes, :func:`code_sha256` and the SHA-256 of both files are part of the
    result, see :func:`stale_inputs`); otherwise a ``RuntimeError`` asks for ``force=True``."""
    return _decompose_arm(sess, seed, arm, force)[0]


def run_decomposition(sess: Session, seeds=None, arms=None, force: bool = False) -> dict:
    """``decompose_arm`` for every requested (seed, arm) whose inputs exist.

    ``seeds`` defaults to all seeds of the config, ``arms`` (arm names) to every arm with
    ``budget_from`` set (the arms in which dense neurons may arise).  Returns
    ``{"decomposed": [...], "skipped": [...], "missing_eval": [...], "missing_weights": [...]}``
    with ``[seed, arm]`` entries: ``decomposed`` are the pairs computed now, ``skipped`` the
    pairs whose stored result was reused (``force`` not set), ``missing_weights`` /
    ``missing_eval`` the pairs without a weights file / without the evaluation file of existing
    weights."""
    cfg, paths = sess.cfg, sess.paths
    seeds = list(cfg.seeds) if seeds is None else list(seeds)
    known = [a.name for a in cfg.arms]
    arms = [a.name for a in cfg.arms if a.budget_from is not None] if arms is None else list(arms)
    unknown = [a for a in arms if a not in known]
    if unknown:
        raise ValueError(f"unknown arms {unknown} (the config has {known})")
    summary: dict[str, list] = {"decomposed": [], "skipped": [], "missing_eval": [], "missing_weights": []}
    for seed in seeds:
        for arm in arms:
            if not paths.weights(seed, arm).exists():
                summary["missing_weights"].append([seed, arm])
                continue
            if not paths.eval_npz(seed, arm).exists():
                summary["missing_eval"].append([seed, arm])
                continue
            _, computed = _decompose_arm(sess, seed, arm, force)
            summary["decomposed" if computed else "skipped"].append([seed, arm])
    return summary
