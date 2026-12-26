"""Pair or co-activation?  A control for neuron pairs read off strong attention links.

The brief: "Before a query-key pair counts as a mechanism, check the same context without the
trigger.  If both fire anyway, it was shared context."

Preregistration, section 6, "Paar oder Gleichlauf": for 200 strong links per arm (the cap and
the budget arm, ``design.cap`` and ``design.budget``) and their strongest neuron pair, the token
at the key position is replaced by 8 other tokens, the rest of the context stays; if both
neurons fire anyway in at least half of the replacements, the link counts as shared context.
Next to it, per link, the value expected if both neurons fired independently with their firing
rates, and the shares split by dense x dense, dense x sparse and sparse x sparse.  The defaults
``eval.paircheck_links`` = 200 and ``eval.paircheck_resamples`` = 8 are these numbers.

For a sample of strong links (document, query head ``h``, query position ``t``, key position
``s``) of the evaluation documents (offset 0; the list of :func:`dauerfeuer.evaluate.strong_link_list`,
which every arm's evaluation uses as well), per link:

1. the pair matrix ``C`` of the credit kernel and its top pair ``(a, b) = argmax C``;
2. a known answer for the credit arithmetic: with the normalisation denominators held fixed,
   silencing query neuron ``a`` at position ``t`` must change the centred logit ``dl(t, s)``
   by ``-sum_b C[a, b]``, and silencing key neuron ``b`` at position ``s`` only by
   ``-(1 - 1/(t+1)) * scaling * sum_a <qt_a(t), kt_b(s)>``; both are compared with the change
   of the recomputed scores (float64);
3. the same context without the trigger: ``R`` copies of the document in which only the token
   at the key position is replaced, by ``R`` distinct tokens other than the original (drawn one
   after another from the unigram distribution of the evaluation documents without the
   original and the tokens drawn before); does ``a`` still fire at ``t``, does ``b`` still fire
   at ``s``, and what happens to the attention weight ``t -> s`` of the native head and of the
   replacement.  The same for ``R`` copies with the token at the QUERY position replaced (an
   extra the preregistration does not ask for, reported next to it);
4. the verdict ``shared_context`` if in at least half of the copies with a replaced KEY token
   both neurons fire anyway (``both_fire_keysub >= 0.5``, i.e. at least ``ceil(R / 2)`` of
   ``R`` copies), else ``mechanism_candidate``;
5. the chance value under independence: with the firing rates ``r_a``, ``r_b`` of the two
   neurons (the evaluation's rates of the arm, primary window) and ``p = r_a * r_b`` per copy,
   ``chance = P(Binomial(R, p) >= ceil(R / 2))``.  Next to it the chance value given the query
   side: with ``n_a`` the number of the ``R`` copies with the KEY token replaced in which the
   query neuron ``a`` fires (as observed in step 3), ``chance_given_query = P(Binomial(n_a,
   r_b) >= ceil(R / 2))``: the probability of the verdict shared_context if the key neuron fired
   in those copies independently with its rate ``r_b`` (0 where ``n_a < ceil(R / 2)``).

Three kinds of links get no verdict; they keep every record of steps 1 to 3, carry their own
label and are left out of the summary fractions (labels in this order of precedence):

* ``no_pair``: the pair matrix has no positive entry, so there is no top pair; its pair
  records are NaN / -1;
* ``self_link``: the key position is the query position (``s == t``); a copy with the key token
  replaced has the query token replaced as well, so it is not the same query context without
  the trigger;
* ``key_silent``: the top key neuron ``b`` does not fire at ``s`` (``z_b == 0``).  A neuron that
  is silent at ``s`` but active at the other key positions lowers their scores relative to
  ``s`` and so earns pair credit; silencing it at ``s`` changes nothing (predicted change
  exactly 0, recomputed change 0 up to rounding, relative error NaN), and "does ``b`` still
  fire without the trigger" has no trigger to refer to.

Steps 1 and 2 use float64 arithmetic on the float32 activations of the replacement's forward
pass (the fixed denominators are those of this float64 recomputation; its attention weight is
checked against the float32 forward pass).  Step 3 runs the model and the replacement in
float32 like every other measurement.

Result file ``sess.paths.paircheck_json(seed, arm)``: the session stamp, ``weights_sha256``,
``eval_npz_sha256`` (null without an evaluation file), ``code_sha256`` (see
:func:`dauerfeuer.decompose.code_sha256`), ``links_sha256`` (of the strong-link list the links
are drawn from, :func:`dauerfeuer.evaluate.links_sha256`) and

    seed, arm, n_docs, seq_len, n_strong_links, n_links, n_no_pair, n_self_link, n_key_silent,
    n_resamples (``R``), primary_tau, shared_context_min, rate_guard_max_abs_diff (NaN without
    an evaluation file), links_from ("baselines": the list stored with the baselines;
    "native_pass": no baselines on file, the list computed in the same way)
    links     lists with one entry per probed link, in the order drawn:
              doc, head, key_head, t, s, w_native       the link and its native attention weight
              a, b, c_top, c_top_share                  top pair, ``C[a, b]`` and its share of the
                                                        positive mass (-1 / NaN: no_pair)
              rate_a, rate_b, a_dense, b_dense          offset-0 firing rates and "dense at the
                                                        primary threshold" (1 / 0); NaN and -1
                                                        without an evaluation file or a pair
              z_a, z_b                                  activation of a at t, of b at s
              pred_q, actual_q, rel_err_q               known answer, query neuron silenced
              pred_k, actual_k, rel_err_k               known answer, key neuron silenced
              w_before, w_after_q, w_after_k            replacement's attention weight on s
                                                        (float64) before / after silencing
              w_repl                                    the same weight in the float32 forward pass
              key_token, query_token                    original tokens at s and at t
              keysub_tokens, querysub_tokens            [R] substitute tokens of the copies
              a_fires_keysub, b_fires_keysub, w_native_keysub_copies, w_repl_keysub_copies
                                                        [R] per copy with the KEY token replaced
              a_fires_querysub, b_fires_querysub, w_native_querysub_copies, w_repl_querysub_copies
                                                        [R] per copy with the QUERY token replaced
              both_fire_keysub, a_fire_keysub, b_fire_keysub, both_fire_querysub,
              a_fire_querysub, b_fire_querysub          fractions of the R copies (NaN: no_pair)
              chance, chance_given_query                step 5 (both NaN without a pair or without
                                                        an evaluation file)
              w_native_keysub, w_repl_keysub, w_native_querysub, w_repl_querysub
                                                        mean attention weight over the R copies
              label                                     shared_context | mechanism_candidate |
                                                        no_pair | self_link | key_silent
    summary   n_classified (links labelled shared_context or mechanism_candidate),
              frac_shared_context, mean_chance and mean_chance_given_query (over the classified
              links); n_links_per_head and n_classified_per_head ([Hq] counts of the probed links
              of every label and of the classified links, by query head);
              by_class: the pair's class dense_dense, dense_sparse (either order), sparse_sparse
              ("dense": rate >= eval.dense_primary) with n_links (classified links; -1: rates
              unknown), frac_shared_context, mean_chance and mean_chance_given_query; the counts
              add up to n_classified; by_density: the same with the order kept, cells
              dense_dense, dense_sparse, sparse_dense, sparse_sparse (a first);
              known_answer: median_rel_err_q/k, max_rel_err_q/k, n_checked_q/k, rtol, passed
              (true / false, null if nothing could be checked);
              attention: means over links of w_native, w_before, w_after_q, w_after_k and of the
              per-link means over the copies
    skipped   {what: why}: "links" (no strong link), "rates" (no evaluation file)
    timing_s
"""

from __future__ import annotations

import math
import sys
import time
from typing import Sequence

import numpy as np
import torch

from . import credit, decompose, evaluate, measure, neurons, precision
from .adapters import base as adapter_base
from .adapters.base import AttentionAdapter
from .config import ExperimentCfg
from .decompose import check_session, check_stored_rates, check_weights, code_sha256, stale_inputs
from .neurons import FoldedQK, load_folded
from .session import Session, arm_not_run, not_run_text
from .utils import log, read_json, sha256_file, write_json

NAN = float("nan")
SHARED_CONTEXT_MIN = 0.5  # both_fire_keysub at or above this: "shared_context"
# The float64 recomputation of a link's attention weight must agree with the float32 forward
# pass of the replacement to this absolute tolerance.
FORWARD_CHECK_ATOL = 1e-3
# Known answer: largest tolerated relative difference between the predicted and the recomputed
# change of the centred logit (both float64; the observed differences are rounding errors).
KNOWN_ANSWER_RTOL = 1e-4
# A predicted change of exactly zero (silent neuron) must come with a recomputed change that is
# zero up to float64 rounding of scores of order one.
ZERO_CHANGE_ATOL = 1e-9


# ---------------------------------------------------------------------------- small helpers
def _code_modules(sess: Session) -> list:
    """The modules whose code computes a pair check: this module, the credit kernel, the guards
    of the decomposition module, the strong-link list of the evaluation module, the measurement
    helpers, the replacement neurons, the precision mode, the adapter base class and the module
    of the session's adapter."""
    return [sys.modules[__name__], credit, decompose, evaluate, measure, neurons, precision, adapter_base,
            sys.modules[type(sess.adapter).__module__]]


def default_arms(cfg: ExperimentCfg) -> list[str]:
    """The arms the preregistration checks: the cap arm and the budget arm of the design
    (``design.cap``, ``design.budget``).  A config without these roles (pilot, tests): the first
    arm with a per-neuron cap and no dense path, and the first arm with a budget."""
    design = [name for name in (cfg.design.cap, cfg.design.budget) if name is not None]
    if design:
        return design
    cap = next((a.name for a in cfg.arms if a.rate_cap is not None and not a.has_dense_path), None)
    budget = next((a.name for a in cfg.arms if a.budget_from is not None), None)
    return [name for name in (cap, budget) if name is not None]


def chance_both_fire(rate_a: np.ndarray, rate_b: np.ndarray, n_copies: int) -> np.ndarray:
    """``P(Binomial(n_copies, rate_a * rate_b) >= ceil(n_copies / 2))`` per link (float64): the
    probability that both neurons fire in at least half of ``n_copies`` copies if each fired in
    every copy independently, with its firing rate.  NaN where a rate is NaN."""
    rate_a, rate_b = np.asarray(rate_a, dtype=np.float64), np.asarray(rate_b, dtype=np.float64)
    if rate_a.ndim != 1 or rate_a.shape != rate_b.shape or n_copies < 1:
        raise ValueError(f"the rates must be vectors of equal length and n_copies positive, got shapes "
                         f"{rate_a.shape}, {rate_b.shape} and n_copies {n_copies}")
    p = rate_a * rate_b
    k = np.arange((n_copies + 1) // 2, n_copies + 1)
    coef = np.array([math.comb(n_copies, int(i)) for i in k], dtype=np.float64)
    return (coef[None, :] * p[:, None] ** k[None, :] * (1.0 - p[:, None]) ** (n_copies - k)[None, :]).sum(1)


def chance_given_query(n_query_fires: np.ndarray, rate_b: np.ndarray, n_copies: int) -> np.ndarray:
    """``P(Binomial(n_a, rate_b) >= ceil(n_copies / 2))`` per link (float64), ``n_a`` =
    ``n_query_fires`` (integers in ``[0, n_copies]``): the probability that both neurons fire in
    at least half of ``n_copies`` copies if the query neuron fires in ``n_a`` of them (as
    observed) and the key neuron fires in every copy independently with its firing rate.  0 where
    ``n_a < ceil(n_copies / 2)``; NaN where ``rate_b`` is NaN."""
    n_a, rate_b = np.asarray(n_query_fires), np.asarray(rate_b, dtype=np.float64)
    if n_a.ndim != 1 or n_a.shape != rate_b.shape or n_copies < 1 or not np.issubdtype(n_a.dtype, np.integer):
        raise ValueError(f"the counts must be an integer vector as long as the rates and n_copies positive, got "
                         f"{n_a.dtype} {n_a.shape}, rates {rate_b.shape} and n_copies {n_copies}")
    if len(n_a) and (n_a.min() < 0 or n_a.max() > n_copies):
        raise ValueError(f"the counts must lie in [0, {n_copies}], got {n_a.min()} to {n_a.max()}")
    k = np.arange((n_copies + 1) // 2, n_copies + 1)
    # C(m, k) for m = 0 .. n_copies (0 for k > m); the exponent of (1 - rate_b) is kept >= 0 where C is 0
    coef = np.array([[math.comb(m, int(i)) for i in k] for m in range(n_copies + 1)], dtype=np.float64)[n_a]
    rest = np.clip(n_a[:, None] - k[None, :], 0, None)
    return (coef * rate_b[:, None] ** k[None, :] * (1.0 - rate_b[:, None]) ** rest).sum(1)


def _log_pattern(ad: AttentionAdapter, q_raw: torch.Tensor, k_raw: torch.Tensor) -> torch.Tensor:
    """Causal log-pattern ``[B, Hq, T, T]`` for raw queries / keys ``[B, T, H, d]`` (the
    attention arithmetic of ``AttentionAdapter.attend`` without the value mixing)."""
    return ad.log_pattern(ad.scores(ad.post("q", q_raw)[0], ad.post("k", k_raw)[0]))


def _raw(folded: FoldedQK, which: str, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Activations ``z`` ``[B, T, H, M]`` and raw queries / keys ``[B, T, H, d]`` (neurons plus
    dense path) of one side of the replacement."""
    z, neuron, path = folded.side(which).forward_parts(x)
    return z, neuron if path is None else neuron + path


def sample_links(links: np.ndarray, n_heads: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """Indices (into ``links``, in the order drawn) of up to ``n`` links without replacement:
    each draw picks a query head uniformly among the heads that still have links, then one of
    that head's remaining links uniformly."""
    order = [rng.permutation(np.flatnonzero(links[:, 1] == h)) for h in range(n_heads)]
    taken = [0] * n_heads
    chosen: list[int] = []
    while len(chosen) < n:
        alive = [h for h in range(n_heads) if taken[h] < len(order[h])]
        if not alive:
            break
        h = alive[int(rng.integers(len(alive)))]
        chosen.append(int(order[h][taken[h]]))
        taken[h] += 1
    return np.asarray(chosen, dtype=np.int64)


def sample_other_tokens(eval_docs: np.ndarray, original: np.ndarray, n_per: int, rng: np.random.Generator
                        ) -> np.ndarray:
    """``[len(original), n_per]`` tokens: row ``i`` holds ``n_per`` distinct tokens other than
    ``original[i]``, drawn one after another from the empirical unigram distribution of
    ``eval_docs`` (all tokens of all stored documents) restricted to the tokens not drawn yet
    and not ``original[i]`` (successive sampling without replacement, proportional to the
    counts)."""
    tokens, counts = np.unique(np.asarray(eval_docs), return_counts=True)
    if len(tokens) < 2:
        raise ValueError("the evaluation documents hold a single distinct token: no other token to substitute")
    original = np.asarray(original)
    out = np.zeros((len(original), n_per), dtype=np.int64)
    for i, token in enumerate(original):
        others = tokens != token
        if int(others.sum()) < n_per:
            raise ValueError(f"the evaluation documents hold {int(others.sum())} tokens other than {int(token)}, "
                             f"fewer than the {n_per} distinct substitutes asked for")
        weight = counts[others].astype(np.float64)
        out[i] = rng.choice(tokens[others], size=n_per, replace=False, p=weight / weight.sum())
    return out


def make_copies(window: np.ndarray, position: int, tokens: Sequence[int]) -> np.ndarray:
    """Copies ``[len(tokens), T]`` of the token window ``[T]`` in which only the token at
    ``position`` is replaced, by ``tokens[i]`` in copy ``i``."""
    out = np.repeat(np.asarray(window)[None, :], len(tokens), axis=0)
    out[:, position] = np.asarray(tokens)
    return out


def _centre(rows: torch.Tensor, t_idx: torch.Tensor, s_idx: torch.Tensor) -> torch.Tensor:
    """Centred logit ``dl(t, s) = l(t, s) - 1/(t+1) * sum_{p <= t} l(t, p)`` for score rows
    ``[L, T]`` of the queries ``t_idx`` (entries at keys ``p > t`` are ignored)."""
    allowed = torch.arange(rows.shape[1], device=rows.device)[None, :] <= t_idx[:, None]
    mean = (rows * allowed).sum(1) / (t_idx + 1).to(rows.dtype)
    return rows.gather(1, s_idx[:, None]).squeeze(1) - mean


def _weight(rows: torch.Tensor, t_idx: torch.Tensor, s_idx: torch.Tensor) -> torch.Tensor:
    """Attention weight on key ``s`` for score rows ``[L, T]`` of the queries ``t_idx``
    (softmax over the keys ``p <= t``)."""
    allowed = torch.arange(rows.shape[1], device=rows.device)[None, :] <= t_idx[:, None]
    logp = torch.log_softmax(rows.masked_fill(~allowed, float("-inf")), dim=1)
    return logp.gather(1, s_idx[:, None]).squeeze(1).exp()


# ---------------------------------------------------------------------------- steps 1 and 2
@torch.no_grad()
def link_group(ad: AttentionAdapter, folded: FoldedQK, head: int, zq: torch.Tensor, zk: torch.Tensor,
               path_q: torch.Tensor | None, path_k: torch.Tensor | None,
               t_idx: torch.Tensor, s_idx: torch.Tensor) -> dict[str, torch.Tensor]:
    """Top pair and silencing known answer for ``L`` links of one document and one query head.

    ``zq`` ``[T, Mq]`` / ``zk`` ``[T, Mk]``: float32 activations of the head's query neurons and
    of the neurons of the key head it reads, at every position of the document; ``path_q`` /
    ``path_k`` ``[T, d]``: dense-path part of the raw queries / keys (``None`` without a dense
    path).  Everything below is float64.  Returns, per link (``[L]``):

    a, b            top pair: argmax of the pair matrix ``C`` ``[Mq, Mk]`` (arbitrary if ``C``
                    has no positive entry: the caller discards such links)
    c_top           ``C[a, b]``;  c_top_share: ``C[a, b] / sum of the positive entries of C``
                    (NaN if there is none)
    z_a, z_b        activations of ``a`` at ``t`` and of ``b`` at ``s``
    pred_q          predicted change of ``dl(t, s)`` when ``a`` is silenced at ``t``:
                    ``-sum_b C[a, b]`` (minus the pairing of ``a`` with the keys' dense path,
                    which is not part of ``C``; zero for arms without one)
    actual_q        the change of ``dl(t, s)`` recomputed from the raw query without ``a``
                    (same fixed denominators)
    pred_k          ``-(1 - 1/(t+1)) * scaling * <sum_a qt_a(t) (+ dense path), kt_b(s)>``
    actual_k        the change recomputed from the raw key at ``s`` without ``b``
    w_before        attention weight on ``s`` of the replacement (float64 recomputation)
    w_after_q/_k    the same with ``a`` silenced at ``t`` / ``b`` silenced at ``s``, with the
                    normalisation denominators recomputed (the model's real arithmetic)"""
    g = ad.geometry
    kh = g.q_to_k[head]
    T = zq.shape[0]
    zq, zk = zq.double(), zk.double()
    dec_q, dec_k = folded.q.dec[head].double(), folded.k.dec[kh].double()
    pos = torch.arange(T, device=zq.device)
    q_raw, k_raw = zq @ dec_q, zk @ dec_k
    if path_q is not None:
        q_raw = q_raw + path_q.double()
    if path_k is not None:
        k_raw = k_raw + path_k.double()
    q_t, q_den = ad.post("q", q_raw, pos=pos)  # [T, d], [T, 1] | None
    k_t, k_den = ad.post("k", k_raw, pos=pos)
    den_qt = None if q_den is None else q_den[t_idx]
    den_ks = None if k_den is None else k_den[s_idx]

    kt, kbar = credit.key_tensors(ad, folded, kh, zk, k_den)  # [T, Mk, d]
    C = credit.link_pair_matrix(ad, folded, head, zq, zk, q_den, k_den, t_idx, s_idx, kt=kt, kbar=kbar)
    L, Mq, Mk = C.shape
    flat = C.reshape(L, Mq * Mk)
    top = flat.argmax(1)
    a, b = top // Mk, top % Mk
    c_top = flat.gather(1, top[:, None]).squeeze(1)
    pos_mass = flat.clamp_min(0).sum(1)
    share = torch.where(pos_mass > 0, c_top / pos_mass.clamp_min(1e-300), torch.full_like(c_top, NAN))
    rows = torch.arange(L, device=C.device)
    z_a, z_b = zq[t_idx, a], zk[s_idx, b]

    # predictions from the per-neuron write vectors (the credit arithmetic)
    qt = credit.write_vectors(ad, "q", zq[t_idx], dec_q, den_qt, t_idx)  # [L, Mq, d]
    qt_a, q_all = qt[rows, a], qt.sum(1)
    pred_q = -C[rows, a].sum(1)
    if path_k is not None:
        kp = ad.post("k", path_k.double(), denom=k_den, pos=pos)[0]  # [T, d]
        kp_mean = kp.cumsum(0) / (pos + 1).to(kp.dtype)[:, None]
        pred_q = pred_q - g.scaling * (qt_a * (kp[s_idx] - kp_mean[t_idx])).sum(-1)
    if path_q is not None:
        q_all = q_all + ad.post("q", path_q.double()[t_idx], denom=den_qt, pos=t_idx)[0]
    steps = (t_idx + 1).to(C.dtype)
    pred_k = -(1.0 - 1.0 / steps) * g.scaling * (q_all * kt[s_idx, b]).sum(-1)

    # the same changes from recomputed scores, denominators fixed
    rows0 = (q_t[t_idx] @ k_t.T) * g.scaling  # [L, T]
    dl0 = _centre(rows0, t_idx, s_idx)
    q_mod = q_raw[t_idx] - z_a[:, None] * dec_q[a]
    k_mod = k_raw[s_idx] - z_b[:, None] * dec_k[b]
    rows_q = (ad.post("q", q_mod, denom=den_qt, pos=t_idx)[0] @ k_t.T) * g.scaling
    l_new = (q_t[t_idx] * ad.post("k", k_mod, denom=den_ks, pos=s_idx)[0]).sum(-1) * g.scaling
    rows_k = rows0.scatter(1, s_idx[:, None], l_new[:, None])
    actual_q = _centre(rows_q, t_idx, s_idx) - dl0
    actual_k = _centre(rows_k, t_idx, s_idx) - dl0

    # attention weights with the real (recomputed) normalisation
    real_q = (ad.post("q", q_mod, pos=t_idx)[0] @ k_t.T) * g.scaling
    l_real = (q_t[t_idx] * ad.post("k", k_mod, pos=s_idx)[0]).sum(-1) * g.scaling
    real_k = rows0.scatter(1, s_idx[:, None], l_real[:, None])
    return {"a": a, "b": b, "c_top": c_top, "c_top_share": share, "z_a": z_a, "z_b": z_b,
            "pred_q": pred_q, "actual_q": actual_q, "pred_k": pred_k, "actual_k": actual_k,
            "w_before": _weight(rows0, t_idx, s_idx), "w_after_q": _weight(real_q, t_idx, s_idx),
            "w_after_k": _weight(real_k, t_idx, s_idx)}


def _relative_error(pred: np.ndarray, actual: np.ndarray) -> np.ndarray:
    """``|actual - pred| / |pred|`` per link.  Where the predicted change is exactly zero (the
    neuron is silent at that position) there is nothing to divide by: NaN if the recomputed
    change is zero as well (up to ``ZERO_CHANGE_ATOL``), ``inf`` if it is not -- an error of the
    arithmetic that must not disappear among the NaN.  NaN also for links without a pair."""
    with np.errstate(invalid="ignore", divide="ignore"):
        rel = np.abs(actual - pred) / np.abs(pred)
        unexplained = np.where(np.abs(actual) <= ZERO_CHANGE_ATOL, np.nan, np.inf)
    return np.where(pred == 0, unexplained, rel)


# ---------------------------------------------------------------------------- one arm
def _paircheck(sess: Session, seed: int, arm: str, link_list: dict[str, np.ndarray], links_from: str) -> dict:
    """One arm (``paircheck_arm``); ``link_list`` / ``links_from`` from
    :func:`dauerfeuer.evaluate.strong_link_list`."""
    t0 = time.time()
    cfg, ev, ad, dev, pool = sess.cfg, sess.cfg.eval, sess.adapter, sess.device, sess.pool
    g = ad.geometry
    folded, _ = load_folded(str(sess.paths.weights(seed, arm)), dev)
    check_weights(folded, cfg.arm(arm), g)
    windows = pool.eval_windows(0)  # [n_docs, T] int64 (CPU)
    T = windows.shape[1]
    R = int(ev.paircheck_resamples)
    if R < 1 or ev.paircheck_links < 1:  # the rule of config.EvalCfg, for a config changed after its check
        raise ValueError(f"eval.paircheck_resamples and eval.paircheck_links must be at least 1, "
                         f"got {ev.paircheck_resamples} and {ev.paircheck_links}")

    # ---- firing rates of the evaluation stage, if it has run for this arm (offset 0 = index 0)
    rate, rate_gap = None, NAN
    eval_npz = sess.paths.eval_npz(seed, arm)
    if eval_npz.exists():
        with np.load(eval_npz) as f:
            if "rate_q" not in f.files or "rate_k" not in f.files:
                raise KeyError(f"{eval_npz} lacks the arrays rate_q / rate_k")
            rate = {"q": np.asarray(f["rate_q"])[0].astype(np.float64),
                    "k": np.asarray(f["rate_k"])[0].astype(np.float64)}
        rate_gap = check_stored_rates(sess, folded, rate, f"{eval_npz} (seed {seed}, arm {arm})")

    # ---- the links: all strong links, then the sample (same links for every arm of a seed)
    rng = np.random.default_rng(int(seed))
    all_links = np.stack([link_list[k].astype(np.int64) for k in ("link_doc", "link_head", "link_t", "link_s")], 1)
    all_weights = link_list["link_weight"].astype(np.float64)
    chosen = sample_links(all_links, g.n_q_heads, int(ev.paircheck_links), rng)
    links, w_native = all_links[chosen], all_weights[chosen]
    n = len(links)
    doc, head, t_pos, s_pos = (links[:, i] for i in range(4))
    key_head = np.asarray(g.q_to_k, dtype=np.int64)[head]
    orig_key_tok = windows.numpy()[doc, s_pos]
    orig_query_tok = windows.numpy()[doc, t_pos]
    key_tokens = sample_other_tokens(pool.eval_docs, orig_key_tok, R, rng)
    query_tokens = sample_other_tokens(pool.eval_docs, orig_query_tok, R, rng)

    # ---- steps 1 and 2: top pair and known answer, per (document, head) group of links
    f64 = {k: np.full(n, NAN) for k in ("c_top", "c_top_share", "z_a", "z_b", "pred_q", "actual_q", "pred_k",
                                         "actual_k", "w_before", "w_after_q", "w_after_k", "w_repl")}
    top_a, top_b = np.full(n, -1, np.int64), np.full(n, -1, np.int64)
    docs_used = np.unique(doc)
    for start in range(0, len(docs_used), ev.batch_docs):
        batch_docs = docs_used[start:start + ev.batch_docs]
        x = ad.capture_x(sess.model, windows[torch.from_numpy(batch_docs)].to(dev))
        (zq, q_raw), (zk, k_raw) = _raw(folded, "q", x), _raw(folded, "k", x)
        path_q, path_k = folded.q.dense_path(x), folded.k.dense_path(x)
        logp_repl = _log_pattern(ad, q_raw, k_raw)
        for bi, d in enumerate(batch_docs):
            for h in np.unique(head[doc == d]):
                kh = g.q_to_k[int(h)]
                members = np.flatnonzero((doc == d) & (head == h))
                for lo in range(0, len(members), ev.link_chunk):
                    idx = members[lo:lo + ev.link_chunk]
                    t_idx = torch.from_numpy(t_pos[idx]).to(dev)
                    s_idx = torch.from_numpy(s_pos[idx]).to(dev)
                    res = link_group(ad, folded, int(h), zq[bi, :, int(h)], zk[bi, :, kh],
                                     None if path_q is None else path_q[bi, :, int(h)],
                                     None if path_k is None else path_k[bi, :, kh], t_idx, s_idx)
                    for key in f64:
                        if key != "w_repl":
                            f64[key][idx] = res[key].cpu().numpy()
                    top_a[idx], top_b[idx] = res["a"].cpu().numpy(), res["b"].cpu().numpy()
                    f64["w_repl"][idx] = logp_repl[bi, int(h), t_idx, s_idx].double().exp().cpu().numpy()
    if n and not np.allclose(f64["w_before"], f64["w_repl"], rtol=0.0, atol=FORWARD_CHECK_ATOL):
        raise RuntimeError("the float64 recomputation of the replacement's attention weights disagrees with its "
                           f"float32 forward pass (largest difference "
                           f"{np.abs(f64['w_before'] - f64['w_repl']).max():.3e})")
    has_pair = f64["c_top"] > 0  # otherwise argmax C is not a pair that carries the link
    gather_a, gather_b = np.where(has_pair, top_a, 0), np.where(has_pair, top_b, 0)

    # ---- step 3: the same context without the trigger
    copies = np.zeros((n, 2, R, T), dtype=np.int64)  # axis 1: key token replaced, query token replaced
    for i in range(n):
        copies[i, 0] = make_copies(windows[doc[i]].numpy(), int(s_pos[i]), key_tokens[i])
        copies[i, 1] = make_copies(windows[doc[i]].numpy(), int(t_pos[i]), query_tokens[i])
    flat_ids = torch.from_numpy(copies.reshape(n * 2 * R, T))
    link_of = np.repeat(np.arange(n), 2 * R)
    fire_a = np.zeros(n * 2 * R, dtype=bool)
    fire_b = np.zeros(n * 2 * R, dtype=bool)
    w_nat_cf, w_rep_cf = np.full(n * 2 * R, NAN), np.full(n * 2 * R, NAN)
    for sl, ids in measure.batches(flat_ids, ev.batch_docs, dev):
        li = link_of[sl]
        row = torch.arange(len(li), device=dev)
        h_i, kh_i = torch.from_numpy(head[li]).to(dev), torch.from_numpy(key_head[li]).to(dev)
        t_i, s_i = torch.from_numpy(t_pos[li]).to(dev), torch.from_numpy(s_pos[li]).to(dev)
        a_i, b_i = torch.from_numpy(gather_a[li]).to(dev), torch.from_numpy(gather_b[li]).to(dev)
        x = ad.capture_x(sess.model, ids)
        (zq, q_raw), (zk, k_raw) = _raw(folded, "q", x), _raw(folded, "k", x)
        fire_a[sl] = (zq[row, t_i, h_i, a_i] > 0).cpu().numpy()
        fire_b[sl] = (zk[row, s_i, kh_i, b_i] > 0).cpu().numpy()
        logp = _log_pattern(ad, q_raw, k_raw)
        w_rep_cf[sl] = logp[row, h_i, t_i, s_i].double().exp().cpu().numpy()
        logp = _log_pattern(ad, ad.native_q(x), ad.native_k(x))
        w_nat_cf[sl] = logp[row, h_i, t_i, s_i].double().exp().cpu().numpy()
    fire_a = fire_a.reshape(n, 2, R) & has_pair[:, None, None]
    fire_b = fire_b.reshape(n, 2, R) & has_pair[:, None, None]
    w_nat_cf, w_rep_cf = w_nat_cf.reshape(n, 2, R), w_rep_cf.reshape(n, 2, R)
    both = fire_a & fire_b

    def frac(values: np.ndarray, cond: int, needs_pair: bool = True) -> np.ndarray:
        """Mean over the copies of one condition (0: key token replaced, 1: query token replaced)."""
        out = values[:, cond].mean(1)
        return np.where(has_pair, out, NAN) if needs_pair else out

    both_keysub = frac(both, 0)
    self_link = has_pair & (s_pos == t_pos)
    key_silent = has_pair & ~self_link & (f64["z_b"] == 0)
    classified = has_pair & ~self_link & ~key_silent
    shared = classified & (np.where(classified, both_keysub, 0.0) >= SHARED_CONTEXT_MIN)
    label = np.where(shared, "shared_context", "mechanism_candidate")
    label = np.where(key_silent, "key_silent", label)
    label = np.where(self_link, "self_link", label)
    label = np.where(has_pair, label, "no_pair")

    # ---- links without a pair carry no pair records
    top_a, top_b = np.where(has_pair, top_a, -1), np.where(has_pair, top_b, -1)
    for key in ("c_top_share", "z_a", "z_b", "pred_q", "actual_q", "pred_k", "actual_k", "w_after_q", "w_after_k"):
        f64[key] = np.where(has_pair, f64[key], NAN)

    # ---- rates and the dense / sparse split
    rate_a, rate_b = np.full(n, NAN), np.full(n, NAN)
    dense_a, dense_b = np.full(n, -1, np.int64), np.full(n, -1, np.int64)
    if rate is not None:
        rate_a[has_pair] = rate["q"][head[has_pair], top_a[has_pair]]
        rate_b[has_pair] = rate["k"][key_head[has_pair], top_b[has_pair]]
        dense_a[has_pair] = rate_a[has_pair] >= float(ev.dense_primary)
        dense_b[has_pair] = rate_b[has_pair] >= float(ev.dense_primary)
    chance = chance_both_fire(rate_a, rate_b, R)  # NaN without a pair or without rates
    n_query_fires = fire_a[:, 0].sum(1)  # copies with the KEY token replaced in which a fires (0 without a pair)
    chance_q = np.where(np.isnan(chance), NAN, chance_given_query(n_query_fires, rate_b, R))

    def verdicts(cell: np.ndarray) -> dict:
        """Number of links in ``cell`` ``[n]`` bool (-1: rates unknown), the fraction of them
        labelled shared_context and their mean chance values."""
        return {"n_links": int(cell.sum()) if rate is not None else -1,
                "frac_shared_context": float(shared[cell].mean()) if cell.any() else NAN,
                "mean_chance": float(chance[cell].mean()) if cell.any() else NAN,
                "mean_chance_given_query": float(chance_q[cell].mean()) if cell.any() else NAN}

    by_density = {f"{name_a}_{name_b}": verdicts(classified & (dense_a == flag_a) & (dense_b == flag_b))
                  for name_a, flag_a in (("dense", 1), ("sparse", 0)) for name_b, flag_b in (("dense", 1), ("sparse", 0))}
    n_dense = (dense_a == 1).astype(np.int64) + (dense_b == 1).astype(np.int64)  # dense neurons of the pair
    rates_known = (dense_a >= 0) & (dense_b >= 0)
    by_class = {name: verdicts(classified & rates_known & (n_dense == count))
                for name, count in (("dense_dense", 2), ("dense_sparse", 1), ("sparse_sparse", 0))}

    err_q = _relative_error(f64["pred_q"], f64["actual_q"])
    err_k = _relative_error(f64["pred_k"], f64["actual_k"])

    def stat(fn, values: np.ndarray) -> float:
        values = values[~np.isnan(values)]
        return float(fn(values)) if len(values) else NAN

    checked = np.concatenate([err_q, err_k])
    checked = checked[~np.isnan(checked)]
    # None: no link gave anything to check (JSON null), never a "passed" that nothing stands behind
    known_answer_passed = bool(checked.max() <= KNOWN_ANSWER_RTOL) if len(checked) else None

    skipped = {}
    if n == 0:
        skipped["links"] = "no strong link on the evaluation documents"
    if rate is None:
        skipped["rates"] = "no evaluation file for this arm: firing rates and the dense / sparse split are unknown"
    result = {
        "seed": seed, "arm": arm, "n_docs": int(windows.shape[0]), "seq_len": int(T),
        "n_strong_links": int(len(all_links)), "n_links": int(n), "n_no_pair": int((~has_pair).sum()),
        "n_self_link": int(self_link.sum()), "n_key_silent": int(key_silent.sum()), "n_resamples": R,
        "primary_tau": float(ev.dense_primary), "shared_context_min": SHARED_CONTEXT_MIN,
        "rate_guard_max_abs_diff": rate_gap, "links_from": links_from,
        "links": {
            "doc": doc, "head": head, "key_head": key_head, "t": t_pos, "s": s_pos, "w_native": w_native,
            "a": top_a, "b": top_b, "c_top": f64["c_top"], "c_top_share": f64["c_top_share"],
            "rate_a": rate_a, "rate_b": rate_b, "a_dense": dense_a, "b_dense": dense_b,
            "z_a": f64["z_a"], "z_b": f64["z_b"],
            "pred_q": f64["pred_q"], "actual_q": f64["actual_q"], "rel_err_q": err_q,
            "pred_k": f64["pred_k"], "actual_k": f64["actual_k"], "rel_err_k": err_k,
            "w_before": f64["w_before"], "w_after_q": f64["w_after_q"], "w_after_k": f64["w_after_k"],
            "w_repl": f64["w_repl"],
            "key_token": orig_key_tok, "query_token": orig_query_tok,
            "keysub_tokens": key_tokens, "querysub_tokens": query_tokens,
            "a_fires_keysub": fire_a[:, 0], "b_fires_keysub": fire_b[:, 0],
            "w_native_keysub_copies": w_nat_cf[:, 0], "w_repl_keysub_copies": w_rep_cf[:, 0],
            "a_fires_querysub": fire_a[:, 1], "b_fires_querysub": fire_b[:, 1],
            "w_native_querysub_copies": w_nat_cf[:, 1], "w_repl_querysub_copies": w_rep_cf[:, 1],
            "both_fire_keysub": both_keysub, "a_fire_keysub": frac(fire_a, 0), "b_fire_keysub": frac(fire_b, 0),
            "both_fire_querysub": frac(both, 1), "a_fire_querysub": frac(fire_a, 1),
            "b_fire_querysub": frac(fire_b, 1), "chance": chance, "chance_given_query": chance_q,
            "w_native_keysub": frac(w_nat_cf, 0, False), "w_repl_keysub": frac(w_rep_cf, 0, False),
            "w_native_querysub": frac(w_nat_cf, 1, False), "w_repl_querysub": frac(w_rep_cf, 1, False),
            "label": label,
        },
        "summary": {
            "n_classified": int(classified.sum()),
            "frac_shared_context": float(shared[classified].mean()) if classified.any() else NAN,
            "mean_chance": float(chance[classified].mean()) if classified.any() else NAN,
            "mean_chance_given_query": float(chance_q[classified].mean()) if classified.any() else NAN,
            "n_links_per_head": np.bincount(head, minlength=g.n_q_heads).tolist(),
            "n_classified_per_head": np.bincount(head[classified], minlength=g.n_q_heads).tolist(),
            "by_class": by_class,
            "by_density": by_density,
            "known_answer": {
                "median_rel_err_q": stat(np.median, err_q), "median_rel_err_k": stat(np.median, err_k),
                "max_rel_err_q": stat(np.max, err_q), "max_rel_err_k": stat(np.max, err_k),
                "n_checked_q": int((~np.isnan(err_q)).sum()), "n_checked_k": int((~np.isnan(err_k)).sum()),
                "rtol": KNOWN_ANSWER_RTOL, "passed": known_answer_passed},
            "attention": {
                "w_before": stat(np.mean, f64["w_before"]), "w_after_q": stat(np.mean, f64["w_after_q"]),
                "w_after_k": stat(np.mean, f64["w_after_k"]),
                "w_native": stat(np.mean, w_native),
                "w_native_keysub": stat(np.mean, frac(w_nat_cf, 0, False)),
                "w_repl_keysub": stat(np.mean, frac(w_rep_cf, 0, False)),
                "w_native_querysub": stat(np.mean, frac(w_nat_cf, 1, False)),
                "w_repl_querysub": stat(np.mean, frac(w_rep_cf, 1, False))},
        },
        "skipped": skipped,
    }
    result["timing_s"] = float(time.time() - t0)
    return result


def paircheck_arm(sess: Session, seed: int, arm: str, force: bool = False) -> dict:
    """Pair-or-co-activation control for one (seed, arm); see the module docstring.

    Writes ``sess.paths.paircheck_json(seed, arm)`` and returns its content.  An existing
    result is returned unchanged unless ``force`` -- but only if it was computed under this
    session's config and token pool, by the code at hand, from the weights (and the evaluation
    file, which supplies the firing rates) that are there now and from the strong-link list at
    hand (:func:`dauerfeuer.decompose.stale_inputs`); otherwise a ``RuntimeError`` asks for
    ``force=True``.  The links come from :func:`dauerfeuer.evaluate.strong_link_list` (the
    stored baselines' list when there are baselines; a stale one raises its ``RuntimeError``)."""
    paths = sess.paths
    weights, eval_npz = paths.weights(seed, arm), paths.eval_npz(seed, arm)
    if not weights.exists():
        raise FileNotFoundError(f"no weights for seed {seed}, arm {arm}: {weights}")
    check_session(sess)
    link_list, links_from = evaluate.strong_link_list(sess)
    inputs = {"weights_sha256": sha256_file(weights),
              "eval_npz_sha256": sha256_file(eval_npz) if eval_npz.exists() else None,
              "code_sha256": code_sha256(_code_modules(sess)), "links_sha256": evaluate.links_sha256(link_list)}
    json_path = paths.paircheck_json(seed, arm)
    if not force and json_path.exists():
        stored = read_json(json_path)
        stale = stale_inputs(sess, stored, **inputs)
        if stale:
            raise RuntimeError(
                f"the pair check of seed {seed}, arm {arm} in {json_path} was computed from other inputs than "
                f"are there now ({', '.join(stale)} differ); rerun with force=True")
        return stored
    with precision.measurement_mode():
        result = _paircheck(sess, seed, arm, link_list, links_from)
    write_json(json_path, {**sess.stamp(), **inputs, **result})
    summary = result["summary"]
    known = summary["known_answer"]
    log(f"paircheck seed {seed} arm {arm}: {result['n_links']} links, shared context "
        f"{summary['frac_shared_context']:.3f}, known-answer error "
        f"{known['max_rel_err_q']:.1e} / {known['max_rel_err_k']:.1e}"
        f"{' -- KNOWN ANSWER FAILED, do not trust the pair records of this arm' if known['passed'] is False else ''}"
        f", {result['timing_s']:.1f} s")
    return read_json(json_path)


def run_paircheck(sess: Session, seeds=None, arms=None, force: bool = False) -> dict:
    """``paircheck_arm`` for every requested and planned (seed, arm) that ran and whose weights
    exist.

    ``seeds`` defaults to all seeds of the config, ``arms`` (arm names) to
    :func:`default_arms`; a seed or arm the config does not have raises ``ValueError`` before
    anything runs.  A pair that the config does not plan (``cfg.planned(seed, arm)`` is False:
    the arm's ``seeds`` leave the seed out) is left out.  A planned pair whose ``meta.json``
    records that the arm did not run (``diverged`` or ``not_trained``: ``session.arm_not_run``;
    docs/praeregistrierung.md, sections 4 and 12) is skipped with a log line and never fails the
    stage.  Returns ``{"checked": [...], "skipped": [...], "missing_weights": [...],
    "not_planned": [...], "skipped_not_run": [...]}`` with ``[seed, arm]`` entries in the order
    of ``seeds`` and ``arms``: ``skipped`` are the pairs whose result file already existed (and
    ``force`` was not set), ``missing_weights`` the planned pairs without a weights file that
    did not record not running, ``not_planned`` the pairs left out because the config does not
    plan them -- listed only when ``seeds`` or ``arms`` is given (empty when both take their
    defaults) -- and ``skipped_not_run`` the planned pairs that did not run."""
    cfg, paths = sess.cfg, sess.paths
    explicit_seeds, explicit_arms = seeds is not None, arms is not None
    seeds = list(cfg.seeds) if seeds is None else list(seeds)
    known = [a.name for a in cfg.arms]
    arms = default_arms(cfg) if arms is None else list(arms)
    unknown = [a for a in arms if a not in known]
    if unknown:
        raise ValueError(f"unknown arms {unknown} (the config has {known})")
    unknown_seeds = [s for s in seeds if s not in cfg.seeds]
    if unknown_seeds:
        raise ValueError(f"seeds {unknown_seeds} are not in the config (config seeds: {list(cfg.seeds)})")
    explicit = explicit_seeds or explicit_arms
    summary: dict[str, list] = {"checked": [], "skipped": [], "missing_weights": [], "not_planned": [],
                                "skipped_not_run": []}
    for seed in seeds:
        for arm in arms:
            if not cfg.planned(seed, arm):
                if explicit:
                    summary["not_planned"].append([seed, arm])
                continue
            state = arm_not_run(paths, seed, arm)
            if state is not None:
                log(f"paircheck seed {seed} arm {arm}: skipped, {not_run_text(state)}; the arm has not run "
                    "(docs/praeregistrierung.md, sections 4 and 12)")
                summary["skipped_not_run"].append([seed, arm])
                continue
            if not paths.weights(seed, arm).exists():
                summary["missing_weights"].append([seed, arm])
                continue
            done = paths.paircheck_json(seed, arm).exists()
            paircheck_arm(sess, seed, arm, force=force)
            summary["skipped" if done and not force else "checked"].append([seed, arm])
    return summary
