"""What the dense block of a trained arm computes: staged replacement without new training.

Definitions of "dense"
----------------------
A definition is a source of firing rates and a threshold ``tau``.  A neuron of head ``h`` on
side ``s`` (query or key) is dense under it when its rate from that source, as the evaluation
stage stored it (float32) and read as float64, is ``>= tau`` -- the comparison the evaluation
stage makes.  The definitions, in this order (:func:`block_definitions`, derived from the
config):

    primary   evaluation documents, window at offset 0           tau = eval.dense_primary
    thr<NN>   offset 0; every other value of eval.dense_thresholds (NN = tau in percent: thr10)
    win<off>  the window at every other offset of data.eval_offsets, tau = eval.dense_primary
    stream    the held-out stream                                 tau = eval.dense_primary

The rates are those of the evaluation file of the same (seed, arm): ``rate_{q,k}[offset index]``
and ``rate_{q,k}_stream``.  Only the offset-0 rates are checked against the weights at hand
(:func:`check_stored_rates`).

Stages
------
The *dense block* of a head and side is the set of its dense neurons; its output is the raw
query / key contribution ``y_D(x) = sum_{a in D} z_a(x) * dec_a``.  It is replaced, in stages, by

    none        nothing (0)
    mean        its mean ``mu_D`` over the held-out stream
    r1, r2, ..  ``mu_D + ((x - x_mean) @ A_r^T) @ V_r^T``: reduced-rank regression of ``y_D``
                on the layer input, fitted on the held-out stream
    lin         the full-rank linear regression (the ceiling of any linear replacement)

and after every stage the attention patterns and the next-token distributions on the evaluation
documents (window at offset 0) are compared with the native model and with the intact arm (KL
in float64; model passes in float32 with IEEE products, :func:`dauerfeuer.precision.measurement_mode`).
A scope replaces the blocks of all heads on its sides at once: ``both`` (query and key side),
``q``, ``k``.  The primary definition gets every scope and every stage; every other definition
the scope ``both`` with the stages none, mean and r* (no ``lin``).

Nothing replaced = the intact arm.  A measured entry that replaces nothing holds the intact
arm's numbers, copied bit for bit, and its damage against the intact arm is exactly 0: a
definition without dense neuron (every stage), a scope without dense neuron on its sides, and in
a scope that replaces something, every query head that has no block of the scope -- neither on
its own query side nor on the key head it reads.  Such a head's pattern depends only on queries
and keys that were not modified; :func:`evaluate_sets` checks that the measured pattern agrees
with the intact one before it copies.  Definitions with the same dense set are measured once and
share every number.

Controls and secondary analyses (primary definition only)
---------------------------------------------------------
* **Neighbour control** (preregistration, section 6 "Nachbarn"): random sets of non-dense
  neurons of the same head and side in the role of the blocks.  The target credit of the set of
  a block is the smaller of the block's within-head credit ``c_D`` and half the within-head
  credit of the head's non-dense neurons, ``min(c_D, 0.5 * c_S)`` (:func:`neighbor_target`), so a
  block with more than a third of its head's credit gets a set with less credit than itself.
  Candidates are the head's non-dense neurons that fire on the evaluation documents (offset-0
  rate above 0); candidates without credit stay in.  One attempt walks a random order of the
  candidates until the credit reaches the target and takes the set closer to the target, the
  last prefix below or the first at or above (:func:`sample_neighbor_set`); up to
  ``NEIGHBOR_ATTEMPTS`` attempts per block and draw.  Every accepted set lies within the
  tolerance of its target, and so does the mean over the draws, but that mean need not equal the
  target: on lumpy credit (few candidates with much of it) it does not (per block it is
  ``neighbors.credit_ratio_mean / neighbors.target_ratio``).  A draw is one set for every dense
  block of the layer, all replaced at once.
* **Logit blocks**: with the forward-pass normalisation denominators held fixed, the score map
  of the intact arm splits exactly into (dense | sparse | dense path) x (dense | sparse | dense
  path) blocks; their covariance shares and how much of each centred block map the relative
  distance explains: the cross-validated R2 of ``f(t - s) + g(t)`` (one value per distance plus
  one constant per document and query, fitted through the per-query centring; two folds by
  document parity), the model of :class:`dauerfeuer.characterize.DistanceR2` that the
  characterisation and the subspace comparison use as well.  A map that depends on ``t - s``
  alone, plus any per-query constants, gives 1.

Everything that is fitted comes from the held-out stream, everything that is reported from the
evaluation documents (offset 0).  All regressions follow from one pass over the stream that
accumulates the moments between the layer input and *every neuron's* activation: a block output
is linear in those activations, so the moments of any block (any definition, any neighbour
draw) follow exactly, without another pass.

Cost of one (seed, arm)
-----------------------
* rate guard: one pass over the evaluation documents (offset 0) up to the layer;
* fit: one pass over the held-out stream up to the layer (the layer-input statistics
  ``sess.paths.xstats_npz`` are computed once per experiment and read from file afterwards);
  nothing at all if no definition has a dense neuron;
* damage: ONE pass over the evaluation documents for all definitions together.  Per batch one
  native forward pass and one hooked forward pass of the intact arm, then, for every distinct
  dense set, one attention evaluation of the layer and one hooked forward pass per scope and
  stage that replaces something: at most ``3 * (3 + n_ranks)`` for the primary definition and
  ``2 + n_ranks`` for every other definition.  With the defaults (four ranks, six
  definitions, all sets distinct) at most 2 + 21 + 5 * 6 = 53 forward passes per document;
* neighbours: ``ceil(n_run / NEIGHBOR_CHUNK)`` further passes over the evaluation documents for
  the ``n_run`` draws in which some block found a set.  Per batch one native forward pass (up to
  the layer only when no draw of the chunk is among the first ``eval.neighbor_sets_logits``),
  and per draw and stage (none, mean, r*) one attention evaluation, plus one hooked forward pass
  for the first ``eval.neighbor_sets_logits`` draws.  Defaults (40 draws, 10 of them with the
  next-token KL, 4 ranks, chunks of 8): 5 passes with 2 native and 60 hooked forward passes per
  document.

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

    seed, arm, stages, scopes, n_docs, seq_len, n_stream_tokens
    definitions                [{name, source, tau, same_set_as}] in the order of the NPZ
                               (same_set_as: the first earlier definition with the same dense
                               set on both sides, whose numbers this one shares; null if none)
    primary_definition         "primary"
    rate_guard_max_abs_diff    see :func:`check_stored_rates`
    blocks[definition]         n_dense; per side n_dense, n_dense_head [H] and credit_head [H]
                               (the block's share of its head's credit; NaN: head without credit)
    layer[definition][scope][stage]
                               kl_next, kl_attn (against native), kl_next_vs_intact,
                               kl_attn_vs_intact (against the intact arm): means over documents
                               (and heads); only the computed entries (primary: every scope and
                               stage; other definitions: scope both, stages none, mean, r*)
    intact                     kl_next, kl_attn, kl_attn_head [Hq] of the unmodified arm
    per_head_attn[definition][stage]
                               [Hq] attention KL against native, scope both, computed stages
    fit[side]                  r2_in[stage] [H] (on the held-out stream, where the maps were
                               fitted) and r2_out[stage] [H] (on the evaluation documents) for
                               the stages r*, lin; primary definition
    neighbors                  n_draws, n_draws_logits; n_matched[side] [H] draws in which the
                               block found a set (-1: no dense block), matched_frac[side] [H]
                               (NaN: no dense block); target_ratio[side] [H] (target credit /
                               c_D, as nb_target_ratio); credit_ratio_mean[side] [H] (achieved
                               credit / c_D, mean over the draws with a set; NaN: never a set);
                               n_zero_credit_mean[side] [H] (neurons without credit per set,
                               mean over the draws with a set); block_credit[side] [H] pooled
                               layer credit of the block over the side's strong links with
                               positive mass (:func:`pooled_block_credit`; 0: no block; sums
                               to the side's dense credit); uncovered_share
                               (:func:`uncovered_share`); uncovered_blocks {"q": [query heads],
                               "k": [key heads]} the blocks without a comparison set, ascending
                               (:func:`uncovered_blocks`); dense_damage_head [Hq] S_h, the
                               damage of the dense removal per query head
                               (:func:`dense_damage_head`; not finite where a KL it comes from
                               is not finite); uncovered_damage_share (its share in the query
                               heads that read an uncovered block,
                               :func:`uncovered_damage_share`; null where NaN: no dense block,
                               no draw, an S_h that is not finite or no positive S_h -- the
                               last two named under skipped "neighbors/damage"); fully_matched
                               [n_draws] (every dense block has its set), n_draws_fully_matched;
                               n_draws_head [Hq] draws in which the head is valid
                               (:func:`_head_coverage`);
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
    skipped                    {what: why}: a definition without dense neuron ("<definition>",
                               its stages hold the intact values) and a scope of the primary
                               definition without dense neuron on its side ("primary/q",
                               "primary/k", likewise); heads without credit ("credit/q",
                               "credit/k"); what of the neighbour control could not be computed
                               ("neighbors", "neighbors_logits"), blocks that never found a set
                               ("neighbors/q", "neighbors/k", with the reason per block), no
                               fully matched draw ("neighbors/layer", "neighbors/layer_next"),
                               uncovered_damage_share null although there are dense blocks and
                               draws ("neighbors/damage": the heads whose S_h is not finite, or
                               no head with a positive S_h);
                               the logit blocks ("blocks_logit", "blocks_logit/r2_dist",
                               "blocks_logit/heads")
    timing_s, timing_parts_s

NPZ ``sess.paths.decompose_npz(seed, arm)``; documents in the order of ``pool.eval_docs``,
float32 unless stated, NaN = not computed or not measurable:

    def_names, def_source (str: "offset:<off>" or "stream"), def_tau float64   [n_def]
    dense_mask_{q,k} [n_def, H, M] bool (index 0 = primary)
    kl_next_doc [n_def, 3, 1 + n_stage, n_docs], kl_attn_doc_head [n_def, 3, 1 + n_stage, n_docs, Hq]
        KL against native; axes: def_names, scope_names (both, q, k), stage_names (the intact
        arm first, then none, mean, r*, lin)
    kl_next_vs_intact_doc, kl_attn_vs_intact_doc_head
        same shapes, KL(intact arm || modified arm); 0 at "intact" and wherever nothing is replaced
    computed [n_def, 3, 1 + n_stage] bool: the entries that were computed (primary: all; other
        definitions: scope both, stages intact, none, mean, r*); NaN wherever it is False
    kl_next_tok_{none,mean,intact}, kl_attn_tok_{none,mean,intact} [n_docs, T]
        per-token KL against native (attention: mean over heads); primary definition, scope both
    nb_kl_attn_doc_head [n_draws, n_nb_stage, n_docs, Hq], nb_kl_next_doc [n_draws_logits, n_nb_stage, n_docs]
        the neighbour draws.  Stage axis nb_stage_names = none, mean, r* (endpoints.STAGES[1:]):
        no "intact" row and no "lin", so a stage sits one index lower than in kl_attn_doc_head;
        look stages up by name.  RAW: a block without set in a draw keeps its place, a head
        none of whose blocks was replaced holds the intact arm's value (zero damage), a draw
        in which no block found a set (every draw, if the primary definition has no dense
        neuron) is not run and holds the intact values -- select with nb_covered_head /
        nb_valid_head / nb_fully_matched
    nb_covered_head [n_draws, Hq] bool: every dense block the query head reads (its query block
        and the key block of its key head) has a set in the draw; a head that reads no dense
        block is covered (:func:`_head_coverage`)
    nb_valid_head [n_draws, Hq] bool: covered and reading at least one dense block;
    nb_fully_matched [n_draws] bool: every dense block of the layer has its set
    nb_mask_{q,k} [n_draws, H, M] bool, nb_credit_ratio_{q,k} [n_draws, H] (achieved credit /
    the block's credit c_D; NaN: no set), nb_target_ratio_{q,k} [H] (target credit / c_D; NaN:
    no block, head or block without credit), nb_size_{q,k} [n_draws, H] int16 (-1: no set),
    nb_n_zero_credit_{q,k} [n_draws, H] int16 (neurons of the set without any credit; -1: no
    set), nb_r2_out_{q,k} [n_draws, n_fit_stage, H]
    mu_{q,k} [H, d_head], rrr_A_{q,k}_r{r} [H, r, d_model], rrr_V_{q,k}_r{r} [H, d_head, r]
        the replacement of the primary definition's blocks (zeros for a head without block)
    r2_in_{q,k}, r2_out_{q,k} [n_fit_stage, H] float64, stage axis fit_stage_names (r*, lin)
    blk_cov_share, blk_var_ratio, blk_r2_dist [n_block, Hq], blk_r2_dist_full, blk_r2_dist_native [Hq]
        float64, block axis block_names
    nb_blk_cov_share, nb_blk_var_ratio, nb_blk_r2_dist [n_draws_logits, n_block, Hq]
        float64; NaN for a head that is not valid in the draw
    stage_names, scope_names, nb_stage_names, fit_stage_names, block_names
"""

from __future__ import annotations

import inspect
import math
import sys
import time
import types
import zlib
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from . import characterize, measure, neurons, precision, rrr
from .adapters import base as adapter_base
from .adapters.base import Geometry
from .characterize import DistanceR2
from .config import ArmSpec, ExperimentCfg
from .neurons import FoldedQK, FoldedSide, load_folded
from .precision import measurement_mode  # the mode of every measurement here
from .rrr import fit_rrr
from .session import Session, arm_not_run, not_run_text
from .utils import atomic_save_npz, log, read_json, sha256_file, write_json

SIDES = ("q", "k")
SCOPES = ("both", "q", "k")
SIDE_NAME = {"q": "query", "k": "key"}
NAN = float("nan")
# Attempts (random orders of the candidates) per block and draw before a block counts as
# unmatched in that draw (preregistration, section 6: "bis zu 200 Versuche je Block und Ziehung").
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
# Largest tolerated difference (nats per query) between the attention KL of a query head that a
# replacement leaves untouched and the intact arm's, before the intact value is copied in:
# float32 noise of the pattern stays far below, a head that was modified in fact does not.
UNTOUCHED_HEAD_TOL = 1e-5


# ---------------------------------------------------------------------------- small helpers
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
    measurement helpers, the replacement neurons, the distance model (``characterize``), the
    precision mode, the adapter base class and the module of the session's adapter."""
    return [sys.modules[__name__], rrr, measure, neurons, characterize, precision, adapter_base,
            sys.modules[type(sess.adapter).__module__]]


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


# ---------------------------------------------------------------------------- definitions of "dense"
def block_definitions(cfg: ExperimentCfg) -> list[dict]:
    """The definitions of "dense" whose blocks are decomposed, in the order of the result arrays:
    ``primary`` (offset 0, ``eval.dense_primary``), ``thr<NN>`` for every other value of
    ``eval.dense_thresholds`` (offset 0; ``NN`` = the threshold in percent, e.g. ``thr10``),
    ``win<off>`` for every other offset of ``data.eval_offsets`` (``eval.dense_primary``), and
    ``stream`` (the held-out stream, ``eval.dense_primary``).

    Each entry is ``{"name": str, "source": "offset:<off>" | "stream", "tau": float}``."""
    primary = float(cfg.eval.dense_primary)
    taus = [float(t) for t in cfg.eval.dense_thresholds]
    offsets = [int(o) for o in cfg.data.eval_offsets]
    if 0 not in offsets:
        raise ValueError(f"data.eval_offsets must contain 0 (the primary window), got {offsets}")
    defs = [{"name": "primary", "source": "offset:0", "tau": primary}]
    defs += [{"name": f"thr{round(100.0 * tau, 6):g}", "source": "offset:0", "tau": tau}
             for tau in taus if tau != primary]
    defs += [{"name": f"win{off}", "source": f"offset:{off}", "tau": primary} for off in offsets if off != 0]
    defs.append({"name": "stream", "source": "stream", "tau": primary})
    names = [d["name"] for d in defs]
    if len(set(names)) != len(names):
        raise ValueError(f"the definitions of 'dense' must have distinct names, got {names}")
    return defs


def definition_rates(stored: dict[str, np.ndarray], definitions: Sequence[dict], offsets: Sequence[int]
                     ) -> dict[str, np.ndarray]:
    """Firing rates under every definition's source, ``{side: [n_def, H, M]}`` as stored
    (float32): ``rate_<side>[index of the offset]`` for ``offset:<off>``, ``rate_<side>_stream``
    for ``stream``.  ``offsets`` are the config's ``data.eval_offsets`` (axis 0 of ``rate_<side>``)."""
    offsets = [int(o) for o in offsets]
    out = {}
    for s in SIDES:
        rows = []
        for d in definitions:
            kind, _, value = d["source"].partition(":")
            if kind == "offset" and int(value) in offsets:
                rows.append(stored[f"rate_{s}"][offsets.index(int(value))])
            elif d["source"] == "stream":
                rows.append(stored[f"rate_{s}_stream"])
            else:
                raise ValueError(f"definition {d['name']}: unknown rate source {d['source']!r} (offsets {offsets})")
        out[s] = np.stack(rows)
    return out


def dense_masks(rates: np.ndarray, taus: Sequence[float]) -> np.ndarray:
    """Dense sets ``[n_def, H, M]`` bool from firing rates ``[n_def, H, M]``: ``rates[i] >=
    taus[i]``, compared in float64 as the evaluation stage does."""
    rates = np.asarray(rates)
    taus = np.asarray(taus, dtype=np.float64)
    if rates.ndim != 3 or taus.shape != (rates.shape[0],):
        raise ValueError(f"rates {rates.shape} need one threshold per definition, got {taus.shape}")
    return rates.astype(np.float64) >= taus[:, None, None]


# ---------------------------------------------------------------------------- inputs of other stages
def load_eval_arrays(sess: Session, seed: int, arm: str, folded: FoldedQK) -> dict[str, np.ndarray]:
    """Firing rates and per-document credit of an arm from the evaluation stage, shape-checked.

    ``rate_q`` ``[n_off, Hq, M]``, ``rate_k`` ``[n_off, Hk, M]`` (index 0 = offset 0),
    ``rate_q_stream`` ``[Hq, M]``, ``rate_k_stream`` ``[Hk, M]`` (held-out stream),
    ``credit_q_doc`` ``[n_docs, Hq, M]``, ``credit_k_doc`` ``[n_docs, Hk, M]``,
    ``n_links_doc_head`` ``[n_docs, Hq]``."""
    path = sess.paths.eval_npz(seed, arm)
    if not path.exists():
        raise FileNotFoundError(f"no evaluation file for seed {seed}, arm {arm}: {path}")
    need = ("rate_q", "rate_k", "rate_q_stream", "rate_k_stream", "credit_q_doc", "credit_k_doc",
            "n_links_doc_head")
    with np.load(path) as f:
        missing = [k for k in need if k not in f.files]
        if missing:
            raise KeyError(f"{path} lacks the arrays {missing}")
        out = {k: np.asarray(f[k]) for k in need}
    n_off, n_docs = len(sess.cfg.data.eval_offsets), sess.pool.n_docs
    hq, hk = folded.q.n_heads, folded.k.n_heads
    mq, mk = folded.q.n_neurons, folded.k.n_neurons
    expect = {"rate_q": (n_off, hq, mq), "rate_k": (n_off, hk, mk), "rate_q_stream": (hq, mq),
              "rate_k_stream": (hk, mk), "credit_q_doc": (n_docs, hq, mq), "credit_k_doc": (n_docs, hk, mk),
              "n_links_doc_head": (n_docs, hq)}
    for key, shape in expect.items():
        if out[key].shape != shape:
            raise ValueError(f"{path}: {key} has shape {out[key].shape}, expected {shape}")
    for key in ("rate_q", "rate_k", "rate_q_stream", "rate_k_stream"):
        if not (np.isfinite(out[key]).all() and out[key].min() >= 0.0 and out[key].max() <= 1.0):
            raise ValueError(f"{path}: {key} is not a firing rate in [0, 1]")
    for key in ("credit_q_doc", "credit_k_doc"):
        if not (np.isfinite(out[key]).all() and out[key].min() >= 0.0):
            raise ValueError(f"{path}: {key} must be finite and non-negative")
    return out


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


def sample_neighbor_set(credit: np.ndarray, dense: np.ndarray, rate: np.ndarray, tol: float,
                        rng: np.random.Generator) -> np.ndarray | None:
    """Random set of non-dense neurons of one head whose credit matches the block's target.

    ``credit`` ``[M]``: within-head credit shares (sum 1; NaN if the head has no credit);
    ``dense`` ``[M]`` bool: the dense block; ``rate`` ``[M]``: the firing rates of the
    definition's source.  The target is :func:`neighbor_target`; the candidates are the
    non-dense neurons with ``rate > 0`` (a neuron that never fires changes nothing when it is
    removed), with or without credit.

    One attempt walks through a random permutation of the candidates (``rng.permutation`` of
    their number, applied to the candidates in ascending index order), adding them one by one,
    until the credit reaches or passes the target.  Of the last prefix below the target and the
    first prefix at or above it, it takes the one closer to the target (the one at or above on a
    tie); when even all candidates stay below the target, the set of all candidates.  The
    attempt succeeds if that set is not empty and its credit lies within ``target * (1 +- tol)``;
    otherwise a new permutation is tried, up to ``NEIGHBOR_ATTEMPTS`` in all -- except when all
    candidates stay below the target: every order ends with that same set, so the first attempt
    decides.  The accepted set is thus a draw from the sets a single attempt accepts, with their
    probabilities under a uniformly random order; nothing makes the mean of its credit equal the
    target (on lumpy credit it is not).  Returns the set as a bool mask ``[M]``,
    or ``None`` if the target is undefined or zero (no dense block, no credit in the head or in
    the block, a block with all of the head's credit; no permutation is drawn then) or no attempt
    succeeds."""
    target = neighbor_target(credit, dense)
    credit = np.asarray(credit, dtype=np.float64)
    dense = np.asarray(dense, dtype=bool)
    rate = np.asarray(rate, dtype=np.float64)
    if rate.shape != dense.shape:
        raise ValueError(f"rate {rate.shape} and dense {dense.shape} must be vectors of equal length")
    if not np.isfinite(target) or target <= 0.0:
        return None
    lo, hi = target * (1.0 - tol), target * (1.0 + tol)
    cand = np.flatnonzero(~dense & (rate > 0.0))
    cand_credit = credit[cand]
    for _ in range(NEIGHBOR_ATTEMPTS):
        order = rng.permutation(cand.size)
        cum = np.cumsum(cand_credit[order])  # credit of the prefixes of length 1, 2, ...
        k = int(np.searchsorted(cum, target, side="left"))  # the prefix of length k + 1 is the first >= target
        below = float(cum[k - 1]) if k > 0 else 0.0
        if k == cand.size:  # the walk ends below the target: every order ends with this same set
            n_take, value = k, below
        elif target - below < float(cum[k]) - target:
            n_take, value = k, below
        else:
            n_take, value = k + 1, float(cum[k])
        if n_take > 0 and lo <= value <= hi:
            mask = np.zeros(dense.shape, dtype=bool)
            mask[cand[order[:n_take]]] = True
            return mask
        if k == cand.size:
            return None
    return None


def draw_neighbor_sets(credit: dict[str, np.ndarray], dense: dict[str, np.ndarray], rate: dict[str, np.ndarray],
                       n_draws: int, tol: float, seed: int, arm: str) -> dict[str, dict[str, np.ndarray]]:
    """Neighbour sets for every draw, side and head.

    ``credit[side]`` ``[H, M]`` (:func:`within_head_credit`), ``dense[side]`` ``[H, M]`` bool,
    ``rate[side]`` ``[H, M]`` the firing rates of the definition's source (candidates fire).
    Draw ``j`` uses one generator seeded by ``(seed, crc32(arm), j)``, consumed by
    :func:`sample_neighbor_set` in the order query heads 0.., then key heads 0.. (one permutation
    per attempt), so the sets of a draw depend only on ``(seed, arm, j)`` and the inputs.
    Returns per side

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
        if credit[s].shape != (H, M) or rate[s].shape != (H, M):
            raise ValueError(f"side {s}: credit {credit[s].shape} and rates {rate[s].shape} do not match the dense "
                             f"mask {(H, M)}")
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
                mask = sample_neighbor_set(credit[s][h], dense[s][h], rate[s][h], tol, rng)
                if mask is None:
                    continue
                if (mask & dense[s][h]).any() or not (rate[s][h][mask] > 0).all():
                    raise AssertionError("a neighbour set contains a dense or a silent neuron")
                out[s]["mask"][j, h] = mask
                out[s]["ratio"][j, h] = credit[s][h][mask].sum() / credit[s][h][dense[s][h]].sum()
                out[s]["size"][j, h] = int(mask.sum())
                out[s]["zero_credit"][j, h] = int((credit[s][h][mask] == 0).sum())
    return out


def pooled_block_credit(credit_doc: np.ndarray, dense: np.ndarray) -> np.ndarray:
    """Pooled layer credit of the block of every head of one side, ``[H]`` float64:
    ``credit_doc[:, h, dense[h]].sum() / credit_doc.sum()``.

    ``credit_doc`` ``[n_docs, H, M]`` holds per document the summed credit shares of the strong
    links (the evaluation stage's ``credit_{side}_doc``).  A link with positive mass on this side
    contributes shares that sum to 1 over the side's neurons, a link without contributes 0, so the
    denominator ``credit_doc.sum()`` is the number of strong links with positive mass on this side:
    the denominator of the side's credit (preregistration, section 3: a link without positive mass
    on a side does not count for that side's mean).  The values of all heads add up to the side's
    dense credit DC.  0 for a head without block, and everywhere if no link has positive mass on
    this side."""
    credit_doc = np.asarray(credit_doc, dtype=np.float64)
    if credit_doc.ndim != 3 or credit_doc.shape[1:] != dense.shape:
        raise ValueError(f"credit {credit_doc.shape} does not match the dense mask {dense.shape}")
    total = float(credit_doc.sum())
    if not total > 0:
        return np.zeros(dense.shape[0])
    return (credit_doc.sum(0) * dense).sum(1) / total


def _below_half(n_matched: np.ndarray, n_draws: int) -> np.ndarray:
    """``[H]`` bool: found a neighbour set in fewer than half of the ``n_draws`` draws."""
    return np.asarray(n_matched) < 0.5 * n_draws


def uncovered_blocks(has_block: dict[str, np.ndarray], n_matched: dict[str, np.ndarray], n_draws: int
                     ) -> dict[str, np.ndarray]:
    """The dense blocks without a comparison set, ``[H]`` bool per side: blocks that found a
    neighbour set in fewer than half of the ``n_draws`` draws (preregistration, section 6,
    "Nachbarn"); a block whose target credit is 0 never finds one and is always among them.
    ``has_block[side]`` ``[H]`` bool, ``n_matched[side]`` ``[H]`` draws in which the block found a
    set.  Without any draw no block is listed (the shares are NaN then)."""
    return {s: np.asarray(has_block[s], dtype=bool) & _below_half(n_matched[s], n_draws) for s in SIDES}


def uncovered_share(block_credit: dict[str, np.ndarray], n_matched: dict[str, np.ndarray], n_draws: int) -> float:
    """Share of the layer's dense credit (both sides added) that lies in blocks for which fewer
    than half of the ``n_draws`` draws found a neighbour set.  ``block_credit[side]`` ``[H]``
    (:func:`pooled_block_credit`: each side normalised by its own links with positive mass),
    ``n_matched[side]`` ``[H]`` draws in which the block found a set.  NaN without any draw or
    without dense credit."""
    total = float(sum(np.asarray(block_credit[s], dtype=np.float64).sum() for s in SIDES))
    if n_draws <= 0 or not total > 0:
        return NAN
    uncovered = sum(float(np.asarray(block_credit[s], dtype=np.float64)[_below_half(n_matched[s], n_draws)].sum())
                    for s in SIDES)
    return uncovered / total


def dense_damage_head(kl_attn_doc_head: np.ndarray) -> np.ndarray:
    """``S_h`` ``[Hq]`` float64: the damage of removing the dense blocks, per query head -- the
    attention KL against the native model with the primary definition's blocks removed (scope
    both, stage none) minus that of the intact arm, mean over the documents.

    ``kl_attn_doc_head`` ``[n_def, 3, 1 + n_stage, n_docs, Hq]`` as the NPZ stores it (float32;
    axes def_names, scope_names, stage_names with "intact" at 0 and "none" at 1): the numbers are
    computed in float64 from the stored values, so they can be recomputed from the file.  A head
    that reads no dense block holds the intact arm's values there, so its ``S_h`` is exactly 0.
    Where a KL that ``S_h`` is computed from is not finite, ``S_h`` is what the float arithmetic
    gives (inf or NaN), returned as it is: the damage of that head is unknown, and
    :func:`uncovered_damage_share` is NaN."""
    kl = np.asarray(kl_attn_doc_head)
    if kl.ndim != 5 or kl.shape[1] != len(SCOPES) or kl.shape[2] < 2:
        raise ValueError(f"kl_attn_doc_head has shape {kl.shape}, expected [n_def, 3, 1 + n_stage, n_docs, Hq]")
    primary = kl[0, SCOPES.index("both")].astype(np.float64)  # [1 + n_stage, n_docs, Hq]
    with np.errstate(invalid="ignore"):  # inf - inf: NaN, an unknown damage
        return (primary[1] - primary[0]).mean(0)


def uncovered_damage_share(damage_head: np.ndarray, has_block: dict[str, np.ndarray],
                           uncovered: dict[str, np.ndarray], q_to_k: Sequence[int]) -> float:
    """Share of the dense removal's damage ``S_KA(nichts)`` in the query heads that read a block
    without a comparison set (preregistration, section 6): ``sum_{h reads an uncovered block}
    max(S_h, 0) / sum_h max(S_h, 0)``.  Query head ``h`` reads its own query block and the key
    block of key head ``q_to_k[h]``.  ``damage_head`` ``[Hq]`` (:func:`dense_damage_head`),
    ``has_block[side]`` ``[H]`` bool, ``uncovered[side]`` ``[H]`` bool (:func:`uncovered_blocks`).
    NaN without any dense block, if some ``S_h`` is not finite (the damage of that head is
    unknown, and with it the denominator) or if no head has a positive damage (the denominator
    is 0)."""
    damage = np.asarray(damage_head, dtype=np.float64)
    q2k = np.asarray(q_to_k, dtype=np.int64)
    if damage.shape != q2k.shape or uncovered["q"].shape != damage.shape:
        raise ValueError(f"damage {damage.shape}, query blocks {uncovered['q'].shape} and q_to_k {q2k.shape} "
                         "must all have one entry per query head")
    if not (has_block["q"].any() or has_block["k"].any()):
        return NAN
    if not np.isfinite(damage).all():
        return NAN
    positive = np.maximum(damage, 0.0)
    total = float(positive.sum())
    if not total > 0:
        return NAN
    reads_uncovered = uncovered["q"] | uncovered["k"][q2k]
    return float(positive[reads_uncovered].sum()) / total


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


def affected_heads(q_block: np.ndarray, k_block: np.ndarray, q_to_k: Sequence[int], scope: str) -> np.ndarray:
    """``[Hq]`` bool: the query heads whose attention pattern a replacement in ``scope`` changes
    -- a block on the head's own query side (scopes ``both``, ``q``) or on the key head it reads
    (scopes ``both``, ``k``).  ``q_block`` ``[Hq]`` / ``k_block`` ``[Hk]``: the head has a block
    on that side; ``q_to_k[h]`` is the key head of query head ``h``."""
    q_block, k_block = np.asarray(q_block, dtype=bool), np.asarray(k_block, dtype=bool)
    out = np.zeros(len(q_block), dtype=bool)
    if scope in ("both", "q"):
        out |= q_block
    if scope in ("both", "k"):
        out |= k_block[list(q_to_k)]
    return out


def _untouched_as_intact(kl: torch.Tensor, kl0: torch.Tensor, affected: torch.Tensor) -> torch.Tensor:
    """``kl`` ``[B, Hq, T]`` with the rows of the query heads outside ``affected`` ``[Hq]`` taken
    from the intact arm's ``kl0``.  Their patterns depend only on queries and keys that were not
    modified, so the measured rows must agree with the intact ones; a difference above
    ``UNTOUCHED_HEAD_TOL`` means that the heads were assigned their blocks wrongly (RuntimeError)."""
    untouched = ~affected
    if not bool(untouched.any()):
        return kl
    gap = float((kl[:, untouched] - kl0[:, untouched]).abs().max())
    if not gap <= UNTOUCHED_HEAD_TOL:
        raise RuntimeError(f"the attention pattern of a query head without a replaced block changed (KL difference "
                           f"{gap:.3e} per query): blocks and heads do not belong together")
    return torch.where(affected[None, :, None], kl, kl0)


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
    """Sums for the logit-block statistics of one block assignment (per block and query head).

    Admissible entries of a score map: keys ``1 <= s <= t`` (the sink position 0 is left out)
    at queries ``t >= query_min`` (``eval.link_min_query_pos``, the restriction of strong links);
    every map is centred per query over its admissible keys (:class:`DistanceR2`)."""

    def __init__(self, names: list[str], n_heads: int, seq_len: int, query_min: int, device: torch.device) -> None:
        self.cross = torch.zeros(len(names), n_heads, dtype=torch.float64, device=device)
        self.square = torch.zeros(len(names), n_heads, dtype=torch.float64, device=device)
        self.dist = [DistanceR2(n_heads, seq_len, key_min=1, query_min=query_min, device=device) for _ in names]

    def update(self, index: int, scores_block: torch.Tensor, c_full: torch.Tensor, fold: int) -> None:
        """Add one document: ``scores_block`` ``[1, Hq, T, T]`` the (uncentred) score map of block
        ``index``, ``c_full`` ``[Hq, T, T]`` the centred full map (zero outside the admissible
        entries); ``fold`` 0 or 1."""
        c_block = self.dist[index].update(scores_block, fold)[0]
        self.cross[index] += (c_block * c_full).sum((-1, -2))
        self.square[index] += c_block.pow(2).sum((-1, -2))

    def result(self, full_square: torch.Tensor) -> dict[str, np.ndarray]:
        """Per block and head ``[n_block, Hq]``: ``cov_share = sum(c_block * c_full) /
        sum(c_full^2)``, ``var_ratio = sum(c_block^2) / sum(c_full^2)`` (sums over documents and
        admissible entries; NaN where the full map vanishes) and ``r2_dist``
        (:meth:`DistanceR2.r2`: ``f(t - s) + g(t)``, cross-validated over the two folds)."""
        nan = torch.full_like(self.cross, NAN)
        ok = (full_square > 0)[None].expand_as(self.cross)
        den = full_square.clamp_min(1e-300)[None]
        return {"cov_share": torch.where(ok, self.cross / den, nan).cpu().numpy(),
                "var_ratio": torch.where(ok, self.square / den, nan).cpu().numpy(),
                "r2_dist": torch.stack([d.r2() for d in self.dist]).numpy()}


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
    layer-input mean the regressions were centred with (needed only if there are sets).  In a
    scope, a query head without a block of the scope (:func:`affected_heads`) keeps the intact
    arm's per-query attention KL (checked against the measured one, see
    :func:`_untouched_as_intact`) and has a KL of 0 against the intact arm.

    Returns ``{"intact": ..., "sets": [...], "maps": ...}``; all arrays are float64 numpy.

    ``intact`` (only with ``record_intact``): ``kl_attn`` ``[n_docs, Hq]`` (mean over query
    positions of KL(native pattern || arm pattern)), ``kl_next`` ``[n_docs]`` (mean over all
    positions of KL(native || arm) of the next-token distribution), and the per-token versions
    ``kl_attn_tok`` (mean over heads) and ``kl_next_tok`` ``[n_docs, T]``.

    Per set: ``affected`` ``[n_scope, Hq]`` bool (:func:`affected_heads`), ``kl_attn`` ``[n_scope,
    n_stage, n_docs, Hq]`` and ``kl_next`` ``[n_scope, n_stage, n_docs]`` against native
    (``kl_next`` only with ``logits``), ``kl_attn_vs`` / ``kl_next_vs`` (same shapes, only with
    ``vs_intact``) against the intact arm, ``tok_attn[stage]`` / ``tok_next[stage]`` ``[n_docs,
    T]`` (scope ``both``), ``r2_out[side]`` ``[n_fit_stage, H]`` = ``1 - sum ||y_D - y_hat||^2 /
    sum ||y_D - mu_D||^2`` over all tokens of the documents (NaN for an empty or constant block),
    and ``blocks`` (see :class:`_BlockAccumulator`; ``None`` without ``logit_blocks``).

    ``maps`` (if any set asks for logit blocks): ``r2_dist_full`` / ``r2_dist_native`` ``[Hq]``
    for the score map of the intact arm and of the native model, ``full_square`` ``[Hq]`` the
    sum of the squared centred full map over the documents and admissible entries (0: the map
    vanishes there), ``n_docs``, and ``identity_max_rel_err``, the largest deviation of the score
    map rebuilt from the parts from the forward pass's own score map, relative to the largest
    score."""
    cfg, ad, dev = sess.cfg, sess.adapter, sess.device
    g = ad.geometry
    ids_all = sess.pool.eval_windows(0)
    n_docs, T = ids_all.shape
    n_block_docs = min(cfg.eval.block_docs, n_docs)
    query_min = int(cfg.eval.link_min_query_pos)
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
    if want_blocks and not (n_block_docs > 0 and max(query_min, 1) < T):
        raise ValueError(f"logit blocks need a document (eval.block_docs = {cfg.eval.block_docs}) and an admissible "
                         f"entry of the score maps (a query position at or after eval.link_min_query_pos = "
                         f"{query_min} in windows of {T} tokens)")
    x_mean32 = None if x_mean is None else x_mean.to(dev, torch.float32)

    def full(*shape: int) -> np.ndarray:
        return np.full(shape, NAN, dtype=np.float64)

    intact = None
    if record_intact:
        intact = {"kl_attn": full(n_docs, g.n_q_heads), "kl_next": full(n_docs),
                  "kl_attn_tok": full(n_docs, T), "kl_next_tok": full(n_docs, T)}
    results, sums, affected = [], [], []
    for s in sets:
        n_sc, n_st = len(s.scopes), len(s.stages)
        aff = np.stack([affected_heads(s.q.block.any(1).cpu().numpy(), s.k.block.any(1).cpu().numpy(), g.q_to_k, sc)
                        for sc in s.scopes])
        affected.append(torch.from_numpy(aff).to(dev))
        results.append({
            "affected": aff,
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

    names = block_names(folded)
    block_acc = [(_BlockAccumulator(names, g.n_q_heads, T, query_min, dev) if s.logit_blocks else None) for s in sets]
    full_square = torch.zeros(g.n_q_heads, dtype=torch.float64, device=dev)
    dist_full = dist_native = None
    if want_blocks:
        dist_full = DistanceR2(g.n_q_heads, T, key_min=1, query_min=query_min, device=dev)
        dist_native = DistanceR2(g.n_q_heads, T, key_min=1, query_min=query_min, device=dev)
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
        kl0 = _attn_kl(logp_nat, logp0)  # [B, Hq, T]: the intact arm against native
        z = {w: folded.side(w).acts(x) for w in SIDES}
        logits0 = None
        if record_intact:
            intact["kl_attn"][sl] = kl0.mean(2).cpu().numpy()
            intact["kl_attn_tok"][sl] = kl0.mean(1).cpu().numpy()
            logits0 = measure.logits_with(sess.model, ad, ids, _fixed_output(x, att0["out"]))
            kl = _next_kl(logits_nat, logits0)
            intact["kl_next"][sl] = kl.mean(1).cpu().numpy()
            intact["kl_next_tok"][sl] = kl.cpu().numpy()

        xc = x - x_mean32 if sets else None
        for s, res, sm, aff_all in zip(sets, results, sums, affected):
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
                    aff = aff_all[ci]
                    kl = _untouched_as_intact(_attn_kl(logp_nat, att["logp"]), kl0, aff)
                    res["kl_attn"][ci, si, sl] = kl.mean(2).cpu().numpy()
                    keep_tok = scope == "both" and stage in s.token_stages
                    if keep_tok:
                        res["tok_attn"][stage][sl] = kl.mean(1).cpu().numpy()
                    if s.vs_intact:
                        kl_vs = _attn_kl(logp0, att["logp"])
                        kl_vs = torch.where(aff[None, :, None], kl_vs, torch.zeros_like(kl_vs))
                        res["kl_attn_vs"][ci, si, sl] = kl_vs.mean(2).cpu().numpy()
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
                fold = doc % 2  # characterize.FOLD_RULE: even documents fold 0, odd ones fold 1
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
                        scores_full = ad.scores(q_all, k_all)  # [1, Hq, T, T]
                        ref = att0["scores"][b].double()
                        identity_err = max(identity_err, float((scores_full[0] - ref).abs().max()
                                                               / ref.abs().max().clamp_min(1e-30)))
                        if not identity_err <= BLOCK_IDENTITY_TOL:
                            raise RuntimeError(
                                f"the logit blocks do not add up to the forward pass's score map "
                                f"(relative deviation {identity_err:.3e}, document {doc})")
                        c_full = dist_full.update(scores_full, fold)[0]
                        full_square += c_full.pow(2).sum((-1, -2))
                        dist_native.update(scores_nat[b:b + 1].double(), fold)
                    for bi, name in enumerate(names):
                        acc.update(bi, ad.scores(tilde["q"][name[0]], tilde["k"][name[1]]), c_full, fold)

    for s, res, sm, acc in zip(sets, results, sums, block_acc):
        res["r2_out"] = {}
        for w in SIDES:
            sse, sst = sm["sse"][w], sm["sst"][w][None]
            r2 = torch.where(sst > 0, 1.0 - sse / sst.clamp_min(1e-300), torch.full_like(sse, NAN))
            res["r2_out"][w] = r2.cpu().numpy()
        res["blocks"] = acc.result(full_square) if acc is not None else None
    maps_out = None
    if want_blocks:
        maps_out = {"r2_dist_full": dist_full.r2().numpy(), "r2_dist_native": dist_native.r2().numpy(),
                    "full_square": full_square.cpu().numpy(),
                    "identity_max_rel_err": identity_err, "n_docs": n_block_docs}
    return {"intact": intact, "sets": results, "maps": maps_out}


# ---------------------------------------------------------------------------- one arm
def _head_coverage(matched: dict[str, np.ndarray], has_block: dict[str, np.ndarray], q_to_k: Sequence[int]
                   ) -> tuple[np.ndarray, np.ndarray]:
    """``(covered, valid)``, both ``[n_draws, Hq]`` bool, from ``matched[side]`` ``[n_draws, H]``
    (the block found a set in the draw) and ``has_block[side]`` ``[H]``.

    ``covered``: every dense block the query head reads -- its own query block and the key block
    of the key head it reads -- has a neighbour set in the draw; a head that reads no dense block
    is always covered (preregistration, section 6: "gedeckt").  ``valid``: covered and reading at
    least one dense block -- only then is the head's neighbour result the counterpart of its
    dense block."""
    q2k = list(q_to_k)
    covered_q = matched["q"] | ~has_block["q"][None]
    covered_k = (matched["k"] | ~has_block["k"][None])[:, q2k]
    covered = covered_q & covered_k
    head_has_block = has_block["q"] | has_block["k"][q2k]
    return covered, covered & head_has_block[None]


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
            why = "no set of firing non-dense neurons within the tolerance of the target credit"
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

    defs = block_definitions(cfg)
    n_def = len(defs)
    ranks = [int(r) for r in ev.rrr_ranks]
    stages = stage_names(ranks)
    fit_stages = stages[2:]  # r*, lin
    nb_stages = stages[:-1]  # none, mean, r* (the stages after "intact" in endpoints.STAGES)
    other_stages = stages[:-1]  # what every definition but the primary one gets (scope both)
    names = block_names(folded)
    n_docs, T, Hq = pool.n_docs, pool.seq_len, g.n_q_heads
    n_heads = {"q": g.n_q_heads, "k": g.n_k_heads}
    n_stage = len(stages)
    n_draws = int(ev.neighbor_sets)
    n_logit_draws = min(int(ev.neighbor_sets_logits), n_draws)
    n_block_docs = min(int(ev.block_docs), n_docs)
    admissible = max(int(ev.link_min_query_pos), 1) < T  # some query has a key 1 <= s <= t
    skipped: dict[str, str] = {}
    timing: dict[str, float] = {}

    # ---- dense sets of every definition, from the rates of the evaluation stage
    rates = definition_rates(stored, defs, cfg.data.eval_offsets)  # side -> [n_def, H, M]
    dense = {s: dense_masks(rates[s], [d["tau"] for d in defs]) for s in SIDES}  # [n_def, H, M]
    credit = {s: within_head_credit(stored[f"credit_{s}_doc"]) for s in SIDES}  # [H, M]
    rate_gap = check_stored_rates(sess, folded, {s: stored[f"rate_{s}"][0] for s in SIDES},
                                  f"{sess.paths.eval_npz(seed, arm)} (seed {seed}, arm {arm})")
    any_dense = [bool(dense["q"][i].any() or dense["k"][i].any()) for i in range(n_def)]
    # definitions with the same dense set on both sides share one measurement (the first of them)
    same_as: list[int | None] = [None] * n_def
    for i in range(1, n_def):
        same_as[i] = next((j for j in range(i) if same_as[j] is None
                           and all(np.array_equal(dense[s][i], dense[s][j]) for s in SIDES)), None)
    blocks_json = {}
    for i, d in enumerate(defs):
        entry: dict = {"n_dense": int(dense["q"][i].sum() + dense["k"][i].sum())}
        for s in SIDES:
            entry[s] = {"n_dense": int(dense[s][i].sum()),
                        "n_dense_head": dense[s][i].sum(1).astype(int),
                        "credit_head": (credit[s] * dense[s][i]).sum(1)}
        blocks_json[d["name"]] = entry
        if not any_dense[i]:
            skipped[d["name"]] = "no dense neuron under this definition: its stages hold the intact arm's values"
    for s in SIDES:
        no_credit = ~np.isfinite(credit[s]).all(1)
        if no_credit.any():
            skipped[f"credit/{s}"] = (f"{SIDE_NAME[s]} heads {_heads(no_credit)} have no credit (no strong link with "
                                      "positive credit): their credit_head is NaN and their blocks have no neighbour "
                                      "target")
    timing["rates"] = time.time() - t0

    # ---- fit pass: the blocks of every definition from one set of neuron-level moments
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
        for i in range(n_def):
            if any_dense[i] and same_as[i] is None:
                fits[i] = {s: fit_side(stats[s], cov_xx, folded.side(s), torch.from_numpy(dense[s][i]).to(dev),
                                       ranks, ev.rrr_ridge) for s in SIDES}
    timing["fit"] = time.time() - t1

    # ---- damage pass: the intact arm, then every distinct dense set in one pass
    t1 = time.time()
    want_blocks = any_dense[0] and n_block_docs > 0 and admissible
    sets, set_defs = [], []
    for i in sorted(fits):
        if i == 0:
            scopes = tuple(sc for sc in SCOPES if sc == "both" or fits[0][sc].any)
            for sc in SCOPES:
                if sc not in scopes:
                    skipped[f"{defs[0]['name']}/{sc}"] = (f"no dense neuron on the {SIDE_NAME[sc]} side: scope {sc} "
                                                          "holds the intact arm's values")
            sets.append(BlockSet(q=fits[0]["q"], k=fits[0]["k"], scopes=scopes, stages=tuple(stages),
                                 fit_stages=tuple(fit_stages), logits=True, vs_intact=True,
                                 token_stages=("none", "mean"), logit_blocks=want_blocks))
        else:
            sets.append(BlockSet(q=fits[i]["q"], k=fits[i]["k"], scopes=("both",), stages=tuple(other_stages),
                                 fit_stages=(), logits=True, vs_intact=True, token_stages=(), logit_blocks=False))
        set_defs.append(i)
    out = evaluate_sets(sess, folded, x_mean, sets, record_intact=True)
    intact = out["intact"]
    computed = np.zeros((n_def, len(SCOPES), 1 + n_stage), dtype=bool)
    computed[0] = True
    computed[1:, 0, :1 + len(other_stages)] = True
    kl_next = np.full((n_def, len(SCOPES), 1 + n_stage, n_docs), NAN)
    kl_attn = np.full((n_def, len(SCOPES), 1 + n_stage, n_docs, Hq), NAN)
    kl_next_vs, kl_attn_vs = kl_next.copy(), kl_attn.copy()
    # every computed entry is first the intact arm (nothing replaced): copied, damage 0 ...
    for i, ci, si in zip(*np.nonzero(computed)):
        kl_next[i, ci, si], kl_attn[i, ci, si] = intact["kl_next"], intact["kl_attn"]
        kl_next_vs[i, ci, si], kl_attn_vs[i, ci, si] = 0.0, 0.0
    # ... then every definition takes the measured numbers of its dense set, head by head
    for s, res, i0 in zip(sets, out["sets"], set_defs):
        members = [i for i in range(n_def) if i == i0 or same_as[i] == i0]
        for ci_local, scope in enumerate(s.scopes):
            ci = SCOPES.index(scope)
            aff = res["affected"][ci_local]  # [Hq]
            for si_local, stage in enumerate(s.stages):
                si = 1 + stages.index(stage)
                for i in members:
                    if not computed[i, ci, si]:
                        continue
                    kl_next[i, ci, si] = res["kl_next"][ci_local, si_local]
                    kl_next_vs[i, ci, si] = res["kl_next_vs"][ci_local, si_local]
                    kl_attn[i, ci, si][:, aff] = res["kl_attn"][ci_local, si_local][:, aff]
                    kl_attn_vs[i, ci, si][:, aff] = res["kl_attn_vs"][ci_local, si_local][:, aff]
    tok = {f"kl_{kind}_tok_{st}": intact[f"kl_{kind}_tok"].copy()
           for kind in ("next", "attn") for st in ("none", "mean")}
    r2_in = {s: np.full((len(fit_stages), n_heads[s]), NAN) for s in SIDES}
    r2_out = {s: np.full((len(fit_stages), n_heads[s]), NAN) for s in SIDES}
    blk = {key: np.full((len(names), Hq), NAN) for key in ("cov_share", "var_ratio", "r2_dist")}
    blk_full, blk_native = np.full(Hq, NAN), np.full(Hq, NAN)
    identity_err = NAN
    vanished = np.zeros(Hq, dtype=bool)
    if 0 in fits:
        res = out["sets"][set_defs.index(0)]
        for st in ("none", "mean"):
            tok[f"kl_next_tok_{st}"], tok[f"kl_attn_tok_{st}"] = res["tok_next"][st], res["tok_attn"][st]
        for w in SIDES:
            r2_in[w] = np.stack([fits[0][w].r2_in[st] for st in fit_stages])
            r2_out[w] = res["r2_out"][w]
        if want_blocks:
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
    if not any_dense[0]:
        skipped["blocks_logit"] = "no dense neuron under the primary definition"
    elif n_block_docs == 0:
        skipped["blocks_logit"] = "eval.block_docs is 0"
    elif not admissible:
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

    # ---- neighbour control (primary definition): random sparse sets with the block's target credit
    t1 = time.time()
    dense_p = {s: dense[s][0] for s in SIDES}
    has_block = {s: dense_p[s].any(1) for s in SIDES}
    block_credit = {s: pooled_block_credit(stored[f"credit_{s}_doc"], dense_p[s]) for s in SIDES}
    nb = draw_neighbor_sets(credit, dense_p, {s: rates[s][0] for s in SIDES}, n_draws, ev.neighbor_credit_tol,
                            seed, arm)
    nb_kl_attn = np.full((n_draws, len(nb_stages), n_docs, Hq), NAN)
    nb_kl_next = np.full((n_logit_draws, len(nb_stages), n_docs), NAN)
    nb_r2_out = {s: np.full((n_draws, len(fit_stages), n_heads[s]), NAN) for s in SIDES}
    nb_blk = {key: np.full((n_logit_draws, len(names), Hq), NAN) for key in ("cov_share", "var_ratio", "r2_dist")}
    # A draw in which no block found a set replaces nothing: it holds the intact arm's numbers
    # (measured above), no pass is needed.  All other draws are measured, in chunks.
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
                                    token_stages=(), logit_blocks=want_blocks and j < n_logit_draws))
        nb_out = evaluate_sets(sess, folded, x_mean, nb_sets, record_intact=False)
        for j, res in zip(draws, nb_out["sets"]):
            aff = res["affected"][0]  # heads none of whose blocks has a set keep the intact arm's numbers
            nb_kl_attn[j] = intact["kl_attn"][None]
            nb_kl_attn[j][:, :, aff] = res["kl_attn"][0][:, :, aff]
            for s in SIDES:
                nb_r2_out[s][j] = res["r2_out"][s]
            if j < n_logit_draws:
                nb_kl_next[j] = res["kl_next"][0]
                if res["blocks"] is not None:
                    for key in nb_blk:
                        nb_blk[key][j] = res["blocks"][key]
        del nb_sets, nb_out
    matched = {s: np.isfinite(nb[s]["ratio"]) for s in SIDES}  # [n_draws, H]
    n_matched = {s: matched[s].sum(0) for s in SIDES}  # [H]
    covered_head, valid_head = _head_coverage(matched, has_block, g.q_to_k)  # [n_draws, Hq] each
    uncovered = uncovered_blocks(has_block, n_matched, n_draws)
    # the per-head damage of the dense removal, from the float32 values the NPZ stores
    damage_head = dense_damage_head(kl_attn.astype(np.float32))
    damage_share = uncovered_damage_share(damage_head, has_block, uncovered, g.q_to_k) if n_draws > 0 else NAN
    fully_matched = np.logical_and(*[(matched[s] | ~has_block[s][None]).all(1) for s in SIDES])
    fully_matched &= any_dense[0]
    # a head without its neighbour sets has no neighbour counterpart of the block maps in that draw
    for key in nb_blk:
        nb_blk[key] = np.where(valid_head[:n_logit_draws, None, :], nb_blk[key], NAN)
    if not any_dense[0]:
        skipped["neighbors"] = "no dense neuron under the primary definition"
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
        unknown = ~np.isfinite(damage_head)
        if unknown.any():
            skipped["neighbors/damage"] = (f"the damage S_h of the dense removal is not finite in query heads "
                                           f"{_heads(unknown)} (an attention KL of the intact arm or of stage none, "
                                           "scope both, is not finite): uncovered_damage_share is null")
        elif not math.isfinite(damage_share):
            skipped["neighbors/damage"] = ("no query head has a positive damage S_h of the dense removal: the "
                                           "denominator of uncovered_damage_share is 0, the share is null")
    timing["neighbors"] = time.time() - t1

    # ---- result files
    def layer_entry(i: int, ci: int, si: int) -> dict:
        return {"kl_next": float(kl_next[i, ci, si].mean()), "kl_attn": float(kl_attn[i, ci, si].mean()),
                "kl_next_vs_intact": float(kl_next_vs[i, ci, si].mean()),
                "kl_attn_vs_intact": float(kl_attn_vs[i, ci, si].mean())}

    layer: dict = {}
    for i, d in enumerate(defs):
        layer[d["name"]] = {}
        for ci, scope in enumerate(SCOPES):
            entries = {st: layer_entry(i, ci, si + 1) for si, st in enumerate(stages) if computed[i, ci, si + 1]}
            if entries:
                layer[d["name"]][scope] = entries
    per_head_attn = {d["name"]: {st: kl_attn[i, 0, si + 1].mean(0) for si, st in enumerate(stages)
                                 if computed[i, 0, si + 1]} for i, d in enumerate(defs)}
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
        "target_ratio": {s: nb[s]["target_ratio"] for s in SIDES},
        "credit_ratio_mean": {s: _nanmean(nb[s]["ratio"], axis=0) for s in SIDES},
        "n_zero_credit_mean": {s: _nanmean(np.where(matched[s], nb[s]["zero_credit"], NAN), axis=0) for s in SIDES},
        "block_credit": block_credit,
        "uncovered_share": uncovered_share(block_credit, n_matched, n_draws),
        "uncovered_blocks": {s: np.flatnonzero(uncovered[s]).tolist() for s in SIDES},
        "uncovered_damage_share": damage_share if math.isfinite(damage_share) else None,
        "dense_damage_head": damage_head,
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
        "seed": seed, "arm": arm, "stages": stages, "scopes": list(SCOPES),
        "definitions": [{**d, "same_set_as": None if same_as[i] is None else defs[same_as[i]]["name"]}
                        for i, d in enumerate(defs)],
        "primary_definition": defs[0]["name"],
        "n_docs": n_docs, "seq_len": T, "n_stream_tokens": n_stream,
        "xstats_sha256": xstats_sha, "rate_guard_max_abs_diff": rate_gap,
        "blocks": blocks_json, "layer": layer,
        "intact": {"kl_next": float(intact["kl_next"].mean()), "kl_attn": float(intact["kl_attn"].mean()),
                   "kl_attn_head": intact["kl_attn"].mean(0)},
        "per_head_attn": per_head_attn, "fit": fit_json, "neighbors": neighbors, "blocks_logit": blocks_logit,
        "skipped": skipped, "timing_s": float(timing["total"]), "timing_parts_s": timing,
    }

    f32 = np.float32
    arrays: dict[str, np.ndarray] = {
        "def_names": np.asarray([d["name"] for d in defs]), "def_source": np.asarray([d["source"] for d in defs]),
        "def_tau": np.asarray([d["tau"] for d in defs], dtype=np.float64), "computed": computed,
        "kl_next_doc": kl_next.astype(f32), "kl_attn_doc_head": kl_attn.astype(f32),
        "kl_next_vs_intact_doc": kl_next_vs.astype(f32), "kl_attn_vs_intact_doc_head": kl_attn_vs.astype(f32),
        **{key: value.astype(f32) for key, value in tok.items()},
        "kl_next_tok_intact": intact["kl_next_tok"].astype(f32),
        "kl_attn_tok_intact": intact["kl_attn_tok"].astype(f32),
        "nb_kl_attn_doc_head": nb_kl_attn.astype(f32), "nb_kl_next_doc": nb_kl_next.astype(f32),
        "nb_valid_head": valid_head, "nb_covered_head": covered_head, "nb_fully_matched": fully_matched,
        "blk_cov_share": blk["cov_share"], "blk_var_ratio": blk["var_ratio"], "blk_r2_dist": blk["r2_dist"],
        "blk_r2_dist_full": blk_full, "blk_r2_dist_native": blk_native,
        "nb_blk_cov_share": nb_blk["cov_share"], "nb_blk_var_ratio": nb_blk["var_ratio"],
        "nb_blk_r2_dist": nb_blk["r2_dist"],
        "stage_names": np.asarray(["intact"] + stages), "scope_names": np.asarray(SCOPES),
        "nb_stage_names": np.asarray(nb_stages), "fit_stage_names": np.asarray(fit_stages),
        "block_names": np.asarray(names),
    }
    for s in SIDES:
        H, M = n_heads[s], folded.side(s).n_neurons
        fit = fits[0][s] if 0 in fits else None  # no dense neuron: empty blocks, zero maps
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
        expect = {f"dense_mask_{s}": (n_def, H, M), f"nb_mask_{s}": (n_draws, H, M),
                  f"nb_credit_ratio_{s}": (n_draws, H), f"nb_target_ratio_{s}": (H,), f"nb_size_{s}": (n_draws, H),
                  f"nb_n_zero_credit_{s}": (n_draws, H), f"nb_r2_out_{s}": (n_draws, len(fit_stages), H)}
        for key, shape in expect.items():
            if arrays[key].shape != shape:
                raise AssertionError(f"{key} has shape {arrays[key].shape}, expected {shape}")
    expect = {"kl_next_doc": (n_def, len(SCOPES), 1 + n_stage, n_docs),
              "kl_attn_doc_head": (n_def, len(SCOPES), 1 + n_stage, n_docs, Hq),
              "computed": (n_def, len(SCOPES), 1 + n_stage),
              "nb_valid_head": (n_draws, Hq), "nb_covered_head": (n_draws, Hq), "nb_fully_matched": (n_draws,),
              "nb_kl_attn_doc_head": (n_draws, len(nb_stages), n_docs, Hq),
              "nb_kl_next_doc": (n_logit_draws, len(nb_stages), n_docs)}
    for key, shape in expect.items():
        if arrays[key].shape != shape:
            raise AssertionError(f"{key} has shape {arrays[key].shape}, expected {shape}")
    if np.isnan(arrays["kl_attn_doc_head"][computed]).any() or np.isnan(arrays["kl_next_doc"][computed]).any():
        raise AssertionError("a computed entry of the damage arrays is NaN")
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
    n_dense = result["blocks"][result["primary_definition"]]["n_dense"]
    log(f"decompose seed {seed} arm {arm}: {n_dense} dense neurons (primary definition), "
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
    """``decompose_arm`` for every requested and planned (seed, arm) that ran and whose inputs
    exist.

    ``seeds`` defaults to all seeds of the config, ``arms`` (arm names) to every arm with
    ``budget_from`` set (the arms in which dense neurons may arise).  A pair the config does not
    plan (``cfg.planned(seed, arm)`` is False: the arm's ``seeds`` leave the seed out) is neither
    decomposed nor missing.  A planned pair whose ``meta.json`` records that the arm did not run
    (``diverged`` or ``not_trained``: ``session.arm_not_run``; docs/praeregistrierung.md,
    sections 4 and 12) is skipped with a log line and never fails the stage.  Returns
    ``{"decomposed": [...], "skipped": [...], "missing_eval": [...], "missing_weights": [...],
    "not_planned": [...], "skipped_not_run": [...]}`` with ``[seed, arm]`` entries:
    ``decomposed`` are the pairs computed now, ``skipped`` the pairs whose stored result was
    reused (``force`` not set), ``missing_weights`` / ``missing_eval`` the planned pairs without
    a weights file / without the evaluation file of existing weights, ``not_planned`` the pairs
    left out because the config does not plan them -- listed when ``seeds`` or ``arms`` is given
    (the pairs of the request: the given seeds or all, times the given arms or the default
    ones), empty when both take their defaults -- and ``skipped_not_run`` the planned pairs
    that did not run.  A seed or arm the config does not have raises
    ``ValueError``.  Pairs are taken seed by seed, arm by arm in the given order; a stored result
    computed from other inputs than are there now raises the ``RuntimeError`` of
    :func:`decompose_arm` (rerun with ``force``), which ends the run there: the pairs before it
    are done, the ones after it are not touched."""
    cfg, paths = sess.cfg, sess.paths
    explicit = seeds is not None or arms is not None
    seeds = list(cfg.seeds) if seeds is None else list(seeds)
    known = [a.name for a in cfg.arms]
    arms = [a.name for a in cfg.arms if a.budget_from is not None] if arms is None else list(arms)
    unknown = [a for a in arms if a not in known]
    if unknown:
        raise ValueError(f"unknown arms {unknown} (the config has {known})")
    unknown_seeds = [s for s in seeds if s not in cfg.seeds]
    if unknown_seeds:
        raise ValueError(f"seeds {unknown_seeds} are not in the config (config seeds: {list(cfg.seeds)})")
    summary: dict[str, list] = {"decomposed": [], "skipped": [], "missing_eval": [], "missing_weights": [],
                                "not_planned": [], "skipped_not_run": []}
    for seed in seeds:
        for arm in arms:
            if not cfg.planned(seed, arm):
                if explicit:
                    summary["not_planned"].append([seed, arm])
                continue
            state = arm_not_run(paths, seed, arm)
            if state is not None:
                log(f"decompose seed {seed} arm {arm}: skipped, {not_run_text(state)}; the arm has not run "
                    "(docs/praeregistrierung.md, sections 4 and 12)")
                summary["skipped_not_run"].append([seed, arm])
                continue
            if not paths.weights(seed, arm).exists():
                summary["missing_weights"].append([seed, arm])
                continue
            if not paths.eval_npz(seed, arm).exists():
                summary["missing_eval"].append([seed, arm])
                continue
            _, computed = _decompose_arm(sess, seed, arm, force)
            summary["decomposed" if computed else "skipped"].append([seed, arm])
    return summary
