"""Do separately trained arms and seeds find the same dense function and subspace?

The brief: "does the dense path of Arm 4 learn the same reading / writing subspace as the
dense block of Arm 2, and does every seed find it again?"  The preregistration (section 5,
"Unterraum") answers it with the function comparison F; everything else in this module is a
reported extra.  Arms are trained separately and their neurons do not correspond, so nothing
here subtracts weights.

The function comparison F
-------------------------
For one evaluation document and one query head ``h`` let ``p[h, t, s]`` be the NATIVE attention
pattern (softmax of the native scores over the causal keys ``s <= t``, weight 0 elsewhere;
:func:`native_pattern`) and ``a[h, t, s]``, ``b[h, t, s]`` the contributions of two parts to the
attention scores (:func:`part_scores`: the score map of an arm minus the map with the part
removed on both sides, at the normalisation denominators of the arm's own forward pass).  With
the p-weighted covariance over the key positions
``cov(a, b)[h, t] = sum_s p a b - (sum_s p a)(sum_s p b)``

    xy = sum_h sum_t cov(a, b),   xx = sum_h sum_t cov(a, a),   yy = sum_h sum_t cov(b, b)

per document, in float64, split by query position (``t < F_SPLIT_POS`` and ``t >=`` it, the
split at 32 the preregistration reports; :func:`f_sums`), and also per query head summed over all
query positions; ``F = sum xy / sqrt(sum xx * sum yy)`` with the sums over the documents
(:func:`f_value`), and F over a subset of the heads from the per-head sums of those heads.  A
per-query constant in a part does not change F.  A head without the part contributes exactly 0.
The parts of a (seed, arm):

    block      budget arm: every score term that involves a dense neuron (primary definition)
    full       any arm: the whole score map (nothing subtracted)
    path       arm with a dense path: every score term that involves the path
    neighbors  budget arm: every score term that involves a neuron of neighbour draw i

A dense block for which the decomposition found no neighbour set in draw i (it stores an empty
set then) has no neighbour part in that draw: the draw's F leaves that block out, and the record
of the comparison names it.  A query head is covered in a draw if every dense block it reads (its
query block and the key block of its key head) has a set there; a head that reads no dense block
is covered.  The preregistration (section 6) compares the neighbour F of draw i with the block F
over the heads covered in draw i in both seeds: the record names those heads, and the per-head
sums give both values.  Which parts are compared: :func:`run_comparison`.

Reported extras
---------------
Entities, per seed: the **block** of a budget arm (its dense neurons with the reduced-rank
reading directions fitted by the decomposition stage), the **path** of an arm with a dense path
(static bias + low-rank map), and the **bias** of an arm with a static bias only.  Comparisons,
each per head with a null distribution from mismatched heads (head ``h`` of the first entity
against every head ``h' != h`` of the second):

1. reading subspaces, offline: canonical correlations between two sets of reading directions
   under the covariance of the layer input (:func:`read_similarity`), and the Euclidean variant;
2. function: cosine between the centred "dense part" score maps of two entities, where the
   dense part of an arm is its score map minus the map with the dense part removed on both
   sides at the arm's own forward-pass denominators (:func:`dense_part_scores`);
3. neuron-level seed stability (the source's metric): a neuron is matched if its best Pearson
   correlation with a neuron of the same head in the other seed exceeds 0.7;
4. writing directions of block and path in raw q/k coordinates (secondary, see ``WRITE_CAVEAT``).

Every model pass of this module is a measurement: :func:`run_comparison` runs it inside
``precision.measurement_mode()`` (IEEE float32 products, no gradients); callers of the
building blocks do the same.
"""

from __future__ import annotations

import itertools
import math
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from . import measure
from .adapters import AttentionAdapter
from .adapters.base import Geometry
from .characterize import FOLD_RULE, DistanceR2, stale_stamp
from .config import ArmSpec, ExperimentCfg
from .endpoints import N_NEIGHBOR_F  # preregistration, section 6: F for the first 10 neighbour draws
from .neurons import FoldedQK, load_folded
from .paths import RunPaths
from .precision import measurement_mode
from .session import Session
from .utils import atomic_save_npz, log, read_json, sha256_file, write_json

RIDGE_REL = 1e-8  # relative ridge of the canonical-correlation whitening (rows scaled to unit variance first)
MATCH_CORR = 0.7  # a neuron is "matched" if its best correlation in the other seed exceeds this
WRITE_CAVEAT = ("raw q/k coordinates of separately trained arms are comparable only up to the transformations "
                "that leave the scores unchanged; secondary number")
F_KINDS = ("block", "block_full", "neighbors", "path", "path_full", "block_vs_path")  # order of f_comparisons
F_SUM_NAMES = ("xy", "xx", "yy")  # axis 1 of f_sums and f_sums_head
F_SPLIT_POS = 32  # preregistration, section 5 "Unterraum": F is also reported for query positions t < 32 and t >= 32
F_SPLIT_NAMES = ("early", "late")  # axis 2 of f_sums: t < F_SPLIT_POS, t >= F_SPLIT_POS
PRIMARY_DEFINITION = "primary"  # the definition of "dense" whose masks form the block (contract 1.3)


# ---------------------------------------------------------------------------- (1) reading subspaces
def _unit_rows(A: torch.Tensor, cov: torch.Tensor) -> torch.Tensor:
    """``A`` ``[H, r, m]`` with every row ``a`` scaled to unit variance under ``cov``
    (``a cov a^T = 1``).  A row whose variance is at most ``RIDGE_REL * |a|^2 * trace(cov) / m``
    reads nothing (a zero row, or a direction in which the layer input does not vary) and is
    set to zero."""
    var = ((A @ cov) * A).sum(-1)  # [H, r]
    floor = RIDGE_REL * A.square().sum(-1) * (cov.diagonal().sum() / cov.shape[0])
    return torch.where((var > floor)[..., None], A * var.clamp_min(1e-300).rsqrt()[..., None], torch.zeros_like(A))


def _whiten(A: torch.Tensor, cov: torch.Tensor) -> torch.Tensor:
    """``B[h] = (C[h] + RIDGE_REL I)^(-1/2) U[h]`` with ``U`` the rows of ``A`` at unit variance
    (:func:`_unit_rows`) and ``C[h] = U[h] cov U[h]^T`` the correlation matrix of their features
    (eigendecomposition).

    The features ``B[h] (x - mean)`` span the same space as the features of the rows of
    ``A[h]`` that read something and are uncorrelated with unit variance, except that
    combinations of rows whose variance is negligible against that of a single row (rows that
    are linearly dependent, or nearly so) are damped towards zero instead of being amplified.
    The scale of a row does not matter; a set that reads nothing gives zero."""
    U = _unit_rows(A, cov)
    C = (U @ cov) @ U.transpose(1, 2)
    C = 0.5 * (C + C.transpose(1, 2))
    lam, V = torch.linalg.eigh(C)
    inv_sqrt = (lam.clamp_min(0.0) + RIDGE_REL).rsqrt()
    return ((V * inv_sqrt[:, None, :]) @ V.transpose(1, 2)) @ U


def _direction_sets(A1, A2, cov) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The inputs of :func:`read_similarity_matrix` as float64 CPU tensors, checked."""
    A1 = torch.as_tensor(A1).detach().to("cpu", torch.float64)
    A2 = torch.as_tensor(A2).detach().to("cpu", torch.float64)
    cov = torch.as_tensor(cov).detach().to("cpu", torch.float64)
    if A1.dim() != 3 or A2.dim() != 3 or cov.dim() != 2 or cov.shape[0] != cov.shape[1] \
            or A1.shape[2] != cov.shape[0] or A2.shape[2] != cov.shape[0]:
        raise ValueError(f"expected A1 [H1, r1, m], A2 [H2, r2, m], cov [m, m]; got {tuple(A1.shape)}, "
                         f"{tuple(A2.shape)}, {tuple(cov.shape)}")
    if not (bool(torch.isfinite(A1).all()) and bool(torch.isfinite(A2).all()) and bool(torch.isfinite(cov).all())):
        raise ValueError("reading directions and covariance must be finite")
    return A1, A2, cov


def read_similarity_matrix(A1: torch.Tensor, A2: torch.Tensor, cov: torch.Tensor) -> torch.Tensor:
    """Mean squared canonical correlation for every pair of direction sets.

    ``A1`` ``[H1, r1, m]``, ``A2`` ``[H2, r2, m]`` (rows = reading directions), ``cov``
    ``[m, m]``.  With the features ``u = A1[h] (x - mean)``, ``v = A2[g] (x - mean)`` the
    canonical correlations are the singular values of ``Cuu^(-1/2) Cuv Cvv^(-1/2)``
    (``Cuu = A1 cov A1^T``, ``Cuv = A1 cov A2^T``, ``Cvv = A2 cov A2^T``; every feature is
    first scaled to unit variance and the correlation matrices are regularised with the ridge
    ``RIDGE_REL``, see :func:`_whiten`).  Returns ``[H1, H2]`` float64 on the CPU: the sum of
    their squares divided by ``min(r1, r2)``, so a set whose directions are linearly dependent
    (or read nothing) counts the missing directions as correlation 0; 0 if either set is empty
    or reads nothing (:func:`empty_sets`).  Exactly invariant to the scale of every row;
    invariant to an invertible re-mixing of the rows of either set as long as the eigenvalues
    of the re-mixed correlation matrix stay far above ``RIDGE_REL`` (an eigenvalue ``lam``
    keeps the weight ``(lam / (lam + RIDGE_REL))^2``; re-mixings with a condition number of
    ``1e4`` and more lose a noticeable part)."""
    A1, A2, cov = _direction_sets(A1, A2, cov)
    r = min(A1.shape[1], A2.shape[1])
    if r == 0:
        return torch.zeros(A1.shape[0], A2.shape[0], dtype=torch.float64)
    M = torch.einsum("hrm,gsm->hgrs", _whiten(A1, cov) @ cov, _whiten(A2, cov))
    return M.square().sum((-1, -2)) / r


def empty_sets(A: torch.Tensor, cov: torch.Tensor) -> torch.Tensor:
    """``[H]`` bool for direction sets ``A`` ``[H, r, m]``: the set of head ``h`` is empty
    (``r == 0``) or none of its rows reads anything under ``cov`` (see :func:`_unit_rows`).
    :func:`read_similarity_matrix` is 0 wherever one of the two sets is empty."""
    A, _, cov = _direction_sets(A, A, cov)
    return ~(_unit_rows(A, cov) != 0).any(-1).any(-1)


def read_similarity(A1: torch.Tensor, A2: torch.Tensor, cov: torch.Tensor) -> float:
    """Mean squared canonical correlation between two sets of reading directions ``A1``
    ``[r1, m]`` and ``A2`` ``[r2, m]`` under the covariance ``cov`` ``[m, m]`` of the layer
    input: 1 for the same subspace, 0 for uncorrelated ones (see :func:`read_similarity_matrix`)."""
    A1, A2 = torch.as_tensor(A1), torch.as_tensor(A2)
    if A1.dim() != 2 or A2.dim() != 2:
        raise ValueError(f"expected A1 [r1, m] and A2 [r2, m], got {tuple(A1.shape)} and {tuple(A2.shape)}")
    return float(read_similarity_matrix(A1[None], A2[None], cov)[0, 0])


# ---------------------------------------------------------------------------- (2) dense part in score space
@torch.no_grad()
def dense_part_scores(adapter: AttentionAdapter, folded: FoldedQK, x: torch.Tensor,
                      q_keep: torch.Tensor | None = None, k_keep: torch.Tensor | None = None
                      ) -> tuple[torch.Tensor, torch.Tensor]:
    """Score maps ``(full, without)`` ``[B, Hq, T, T]`` of one arm on layer inputs ``x``.

    ``full`` is the arm's own forward pass.  ``without`` removes the dense part on BOTH sides
    at the normalisation denominators of that forward pass.  With masks ``q_keep`` ``[Hq, M]``
    and ``k_keep`` ``[Hk, M]`` (0 for the dense neurons) the dense block is silenced and a dense
    path, if the arm has one, stays; without masks the dense path (static bias, low-rank map)
    is removed, i.e. only the neuron part remains.  The dense part is ``full - without``."""
    if (q_keep is None) != (k_keep is None):
        raise ValueError("give both neuron masks (block) or none (dense path)")
    q_t, q_den = adapter.post("q", folded.q(x))
    k_t, k_den = adapter.post("k", folded.k(x))
    full = adapter.scores(q_t, k_t)
    raw = {}
    for side, keep in (("q", q_keep), ("k", k_keep)):
        _, neuron, dense = folded.side(side).forward_parts(x, keep)
        raw[side] = neuron if keep is None or dense is None else neuron + dense
    without = adapter.scores(adapter.post("q", raw["q"], denom=q_den)[0], adapter.post("k", raw["k"], denom=k_den)[0])
    return full, without


# ---------------------------------------------------------------------------- (3) neuron matching
class ActivationCorrelation:
    """Pearson correlations between the neurons of two replacements over the same tokens.

    Accumulates per head the token count and the first and second moments (float64) of the
    activations ``za`` ``[N, H, Ma]`` and ``zb`` ``[N, H, Mb]``; nothing else is stored."""

    def __init__(self, n_heads: int, n_a: int, n_b: int, device: torch.device | str | None = None) -> None:
        f64 = {"dtype": torch.float64, "device": device}
        self.n = 0
        self.sum_a, self.sum_b = torch.zeros(n_heads, n_a, **f64), torch.zeros(n_heads, n_b, **f64)
        self.sq_a, self.sq_b = torch.zeros(n_heads, n_a, **f64), torch.zeros(n_heads, n_b, **f64)
        self.cross = torch.zeros(n_heads, n_a, n_b, **f64)
        self.fire_a = torch.zeros(n_heads, n_a, dtype=torch.int64, device=device)
        self.fire_b = torch.zeros(n_heads, n_b, dtype=torch.int64, device=device)

    @torch.no_grad()
    def update(self, za: torch.Tensor, zb: torch.Tensor) -> None:
        if za.dtype != torch.float64 or zb.dtype != torch.float64:
            raise ValueError("activations must be float64")
        if za.dim() != 3 or zb.dim() != 3 or za.shape[0] != zb.shape[0] \
                or za.shape[1:] != self.sum_a.shape or zb.shape[1:] != self.sum_b.shape:
            raise ValueError(f"activations {tuple(za.shape)} / {tuple(zb.shape)} do not fit the accumulator "
                             f"([N, {self.sum_a.shape[0]}, {self.sum_a.shape[1]}] / [N, {self.sum_b.shape[0]}, "
                             f"{self.sum_b.shape[1]}])")
        self.n += za.shape[0]
        self.sum_a += za.sum(0)
        self.sum_b += zb.sum(0)
        self.sq_a += za.square().sum(0)
        self.sq_b += zb.square().sum(0)
        self.cross += torch.matmul(za.permute(1, 2, 0), zb.permute(1, 0, 2))
        self.fire_a += (za > 0).sum(0)
        self.fire_b += (zb > 0).sum(0)

    def corr(self) -> torch.Tensor:
        """``[H, Ma, Mb]``: correlation of neuron ``i`` of the first with neuron ``j`` of the
        second replacement; NaN where either activation is (numerically) constant."""
        n = max(self.n, 1)
        mean_a, mean_b = self.sum_a / n, self.sum_b / n
        var_a, var_b = self.sq_a / n - mean_a ** 2, self.sq_b / n - mean_b ** 2
        ok = (var_a > 1e-12 * self.sq_a / n)[:, :, None] & (var_b > 1e-12 * self.sq_b / n)[:, None, :]
        cov = self.cross / n - mean_a[:, :, None] * mean_b[:, None, :]
        denom = (var_a.clamp_min(1e-300)[:, :, None] * var_b.clamp_min(1e-300)[:, None, :]).sqrt()
        return torch.where(ok, cov / denom, torch.full_like(cov, float("nan")))


def match_neurons(corr: torch.Tensor, fired_a: torch.Tensor, fired_b: torch.Tensor,
                  dense_a: torch.Tensor | None = None, dense_b: torch.Tensor | None = None) -> dict:
    """Seed stability from a correlation matrix ``corr`` ``[H, Ma, Mb]``.

    Both directions are counted (neurons of the first replacement against the second and vice
    versa).  A neuron that fires at least once (``fired_*`` ``[H, M]`` bool) is matched if its
    best correlation with a neuron of the same head on the other side exceeds ``MATCH_CORR``.
    With dense masks (``[H, M]`` bool, both replacements) the same is counted for the dense
    neurons, plus how often the best-correlated partner of a dense neuron is dense itself.

    Returns ``matched_head`` ``[H]`` (matched fraction per head, both directions pooled),
    ``n_fired``, ``matched_frac``, ``matched_frac_a_to_b``, ``matched_frac_b_to_a`` and, with
    masks, ``dense`` = ``{n_dense, matched_frac, best_is_dense_frac (over the dense neurons with
    a defined best partner), matched_best_is_dense_frac (over the matched dense neurons)}``.
    Fractions without a denominator are NaN."""
    if (dense_a is None) != (dense_b is None):
        raise ValueError("give the dense masks of both replacements or of none")
    H, n_a, n_b = corr.shape
    shapes = {"fired_a": (fired_a, n_a), "fired_b": (fired_b, n_b)}
    if dense_a is not None:
        shapes.update(dense_a=(dense_a, n_a), dense_b=(dense_b, n_b))
    for name, (mask, n) in shapes.items():
        if tuple(mask.shape) != (H, n) or mask.dtype != torch.bool:
            raise ValueError(f"{name} must be a bool mask [{H}, {n}], got {mask.dtype} {tuple(mask.shape)}")
    per_dir = []
    for c, fired, dense, dense_other in ((corr, fired_a, dense_a, dense_b),
                                         (corr.transpose(1, 2), fired_b, dense_b, dense_a)):
        best, arg = torch.nan_to_num(c, nan=float("-inf")).max(dim=2)  # [H, M]
        matched = (best > MATCH_CORR) & fired
        counts = {"fired": fired.sum(1).double(), "matched": matched.sum(1).double()}
        if dense is not None:
            defined = dense & torch.isfinite(best)
            partner_dense = dense_other.gather(1, arg)
            counts.update(n_dense=int(dense.sum()), dense_matched=int((matched & dense).sum()),
                          dense_defined=int(defined.sum()), dense_best_dense=int((defined & partner_dense).sum()),
                          dense_matched_best_dense=int((matched & dense & partner_dense).sum()))
        per_dir.append(counts)

    def frac(num: float, den: float) -> float:
        return float(num) / float(den) if den > 0 else float("nan")

    a, b = per_dir
    fired, matched = a["fired"] + b["fired"], a["matched"] + b["matched"]
    out = {"matched_head": torch.where(fired > 0, matched / fired.clamp_min(1.0), torch.full_like(fired, float("nan"))),
           "n_fired": int(fired.sum()), "matched_frac": frac(matched.sum(), fired.sum()),
           "matched_frac_a_to_b": frac(a["matched"].sum(), a["fired"].sum()),
           "matched_frac_b_to_a": frac(b["matched"].sum(), b["fired"].sum())}
    if dense_a is not None:
        tot = {key: a[key] + b[key] for key in a if key not in ("fired", "matched")}
        out["dense"] = {"n_dense": tot["n_dense"], "matched_frac": frac(tot["dense_matched"], tot["n_dense"]),
                        "best_is_dense_frac": frac(tot["dense_best_dense"], tot["dense_defined"]),
                        "matched_best_is_dense_frac": frac(tot["dense_matched_best_dense"], tot["dense_matched"])}
    return out


# ---------------------------------------------------------------------------- (5) the function comparison F
@torch.no_grad()
def native_pattern(adapter: AttentionAdapter, x: torch.Tensor) -> torch.Tensor:
    """The native attention pattern ``[B, Hq, T, T]`` (float64) on layer inputs ``x``
    ``[B, T, d_model]``: the native scores of the adapter's own arithmetic (float32), causal
    log-softmax over the keys in float64, exponentiated.  Exactly 0 above the diagonal."""
    q_t, _ = adapter.post("q", adapter.native_q(x))
    k_t, _ = adapter.post("k", adapter.native_k(x))
    return adapter.log_pattern(adapter.scores(q_t, k_t).double()).exp()


def _has_dense_path(folded: FoldedQK) -> bool:
    return any(t is not None for side in (folded.q, folded.k) for t in (side.dp_bias, side.dp_A))


@torch.no_grad()
def part_scores(adapter: AttentionAdapter, folded: FoldedQK, x: torch.Tensor, part: str,
                q_set: torch.Tensor | None = None, k_set: torch.Tensor | None = None) -> torch.Tensor:
    """Contribution ``[B, Hq, T, T]`` of one part of an arm to its attention scores on layer
    inputs ``x`` ``[B, T, d_model]``, in the dtype of the arm's scores (float32).

    ``"full"``     the arm's whole score map (its own forward pass); nothing is subtracted.
    ``"path"``     every score term that involves the dense path (static bias, low-rank map):
                   the score map minus the map with the path removed on both sides at the
                   normalisation denominators of the forward pass (:func:`dense_part_scores`
                   without masks).  The arm must have a dense path.
    ``"neurons"``  every score term that involves a neuron of the sets ``q_set`` ``[Hq, M]`` and
                   ``k_set`` ``[Hk, M]`` (bool, True = in the part): the score map minus the map
                   with these neurons removed on both sides at the forward-pass denominators; a
                   dense path, if the arm has one, stays.  A query head none of whose query
                   neurons and none of whose key head's (``q_to_k``) neurons is in the sets gets
                   exactly 0.

    At fixed denominators the scores are bilinear: with raw ``q = q_P + q_R`` and
    ``k = k_P + k_R`` (part, rest) the contribution is ``S(q_P, k_R) + S(q_R, k_P) + S(q_P, k_P)``."""
    if part not in ("full", "path", "neurons"):
        raise ValueError(f"part must be full, path or neurons, got {part!r}")
    if part != "neurons" and (q_set is not None or k_set is not None):
        raise ValueError(f"the part {part!r} takes no neuron sets")
    if part == "full":
        q_t, _ = adapter.post("q", folded.q(x))
        k_t, _ = adapter.post("k", folded.k(x))
        return adapter.scores(q_t, k_t)
    if part == "path":
        if not _has_dense_path(folded):
            raise ValueError("the part 'path' needs an arm with a dense path (static bias or low-rank map)")
        full, without = dense_part_scores(adapter, folded, x)
        return full - without
    for name, mask, side in (("q_set", q_set, folded.q), ("k_set", k_set, folded.k)):
        if mask is None or mask.dtype != torch.bool or tuple(mask.shape) != (side.n_heads, side.n_neurons):
            raise ValueError(f"{name} must be a bool mask [{side.n_heads}, {side.n_neurons}], got "
                             f"{None if mask is None else (mask.dtype, tuple(mask.shape))}")
    full, without = dense_part_scores(adapter, folded, x, (~q_set).to(x.device, torch.float32),
                                      (~k_set).to(x.device, torch.float32))
    key_head = torch.as_tensor(adapter.geometry.q_to_k, device=k_set.device)
    has_part = (q_set.any(1) | k_set.any(1)[key_head]).to(full.device)  # [Hq]
    return (full - without).masked_fill(~has_part[None, :, None, None], 0.0)


class PatternWeights:
    """The weights of F on a batch of documents: the native attention pattern ``p``
    ``[B, Hq, T, T]`` (float64, every query's weights sum to 1 over its keys, 0 above the
    diagonal; :func:`native_pattern`) and its square root."""

    def __init__(self, p: torch.Tensor) -> None:
        if p.dim() != 4 or p.shape[-1] != p.shape[-2] or p.dtype != torch.float64:
            raise ValueError(f"the pattern must be float64 [B, Hq, T, T], got {p.dtype} {tuple(p.shape)}")
        self.p, self.root, self.zero = p, p.sqrt(), p == 0

    def centred(self, c: torch.Tensor) -> torch.Tensor:
        """``sqrt(p) * (c - sum_s p c)`` (float64) of a map ``c`` ``[B, Hq, T, T]``: centred per
        query on its p-weighted mean over the keys and weighted with ``sqrt(p)``.  Exactly 0
        where ``p`` is 0, whatever ``c`` holds there.  For two maps the sum over the keys of the
        product of their centred maps is ``sum_s p a b - (sum_s p a)(sum_s p b)``, the p-weighted
        covariance, because the weights of a query sum to 1."""
        if tuple(c.shape) != tuple(self.p.shape):
            raise ValueError(f"the map {tuple(c.shape)} does not fit the pattern {tuple(self.p.shape)}")
        c = c.to(self.p.device, torch.float64, copy=True).masked_fill_(self.zero, 0.0)
        mean = (self.p * c).sum(-1, keepdim=True)
        return c.sub_(mean).mul_(self.root)


def query_dot(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """``[B, Hq, T]`` float64: the sum of ``u * v`` (``[B, Hq, T, T]``) over the key positions,
    per query head and query position."""
    if u.shape != v.shape or u.dim() != 4:
        raise ValueError(f"expected two maps [B, Hq, T, T] of one shape, got {tuple(u.shape)} and {tuple(v.shape)}")
    return (u * v).sum(dim=3, dtype=torch.float64)


def split_sums(per_query: torch.Tensor, split_pos: int) -> torch.Tensor:
    """``[B, 2]``: per-query sums ``[B, Hq, T]`` (:func:`query_dot`) summed over the query heads
    and the query positions ``t < split_pos`` (column 0) or ``t >= split_pos`` (column 1)."""
    over_heads = per_query.sum(1)  # [B, T]
    return torch.stack([over_heads[:, :split_pos].sum(-1), over_heads[:, split_pos:].sum(-1)], dim=-1)


def split_dot(u: torch.Tensor, v: torch.Tensor, split_pos: int) -> torch.Tensor:
    """``[B, 2]`` float64: the sum of ``u * v`` (``[B, Hq, T, T]``) over the query heads, the key
    positions and the query positions ``t < split_pos`` (column 0) or ``t >= split_pos``
    (column 1)."""
    return split_sums(query_dot(u, v), split_pos)


def f_sums(p: torch.Tensor, a: torch.Tensor, b: torch.Tensor, split_pos: int) -> torch.Tensor:
    """The sums of F for documents with native pattern ``p`` (float64 ``[B, Hq, T, T]``) and the
    contributions ``a``, ``b`` (``[B, Hq, T, T]``) of two parts: ``[B, 3, 2]`` float64, axis 1 =
    (xy, xx, yy) = the p-weighted covariances ``cov(a, b)``, ``cov(a, a)``, ``cov(b, b)`` over the
    keys summed over the query heads and query positions, axis 2 = (``t < split_pos``,
    ``t >= split_pos``; the stage splits at ``F_SPLIT_POS``).  Swapping ``a`` and ``b`` swaps xx
    and yy."""
    w = PatternWeights(p)
    u, v = w.centred(a), w.centred(b)
    return torch.stack([split_dot(u, v, split_pos), split_dot(u, u, split_pos),
                        split_dot(v, v, split_pos)], dim=1)


def f_value(sums) -> float:
    """``F = sum xy / sqrt(sum xx * sum yy)`` from sums ``[3, ...]`` (axis 0 = xy, xx, yy; every
    further axis, e.g. query split and documents, is summed).  NaN if a sum of squares is not
    positive (a part that is empty everywhere) or a sum is not finite."""
    s = np.asarray(sums, dtype=np.float64)
    if s.ndim < 1 or s.shape[0] != 3:
        raise ValueError(f"expected sums [3, ...] (xy, xx, yy), got shape {s.shape}")
    xy, xx, yy = (float(v.sum()) for v in s)
    if not (math.isfinite(xy) and math.isfinite(xx) and math.isfinite(yy)) or xx <= 0 or yy <= 0:
        return float("nan")
    return xy / math.sqrt(xx * yy)


# ---------------------------------------------------------------------------- records
def _null_summary(sims: list[np.ndarray]) -> dict:
    """Matched values (diagonals) against the mismatched-head null (finite off-diagonal entries)
    of head-by-head matrices: ``null_mean``, ``null_q95`` (95th percentile), ``n_null``,
    ``n_matched`` (heads with a defined matched value, i.e. all heads except those in which
    both entities are empty for the kinds where that is undefined), ``matched_median`` over
    those heads and ``frac_above_null_q95``, the fraction of those heads whose matched value
    exceeds ``null_q95``."""
    nan = float("nan")
    matched = np.concatenate([np.diag(sim) for sim in sims])
    null = np.concatenate([sim[~np.eye(sim.shape[0], dtype=bool)] for sim in sims])
    matched, null = matched[np.isfinite(matched)], null[np.isfinite(null)]
    q95 = float(np.quantile(null, 0.95)) if null.size else nan
    return {"null_mean": float(null.mean()) if null.size else nan, "null_q95": q95, "n_null": int(null.size),
            "n_matched": int(matched.size), "matched_median": float(np.median(matched)) if matched.size else nan,
            "frac_above_null_q95": float((matched > q95).mean()) if matched.size and null.size else nan}


def comparison_record(kind: str, side: str, rank: int | None, arm_a: str, seed_a: int, arm_b: str, seed_b: int,
                      sim: np.ndarray, empty_a: np.ndarray, empty_b: np.ndarray) -> dict:
    """One comparison from its head-by-head matrix ``sim`` ``[H, H]`` (row = head of the first
    entity, column = head of the second; NaN = undefined) and the heads in which the first /
    second entity has nothing to compare (``empty_a``, ``empty_b`` ``[H]`` bool: no reading
    direction, no dense part, no neuron that fires).  ``matched`` is the diagonal;
    ``n_empty_a`` and ``n_empty_b`` count the empty heads of either entity, ``n_one_empty`` the
    heads ``h`` in which exactly one of the two is empty and ``n_both_empty`` those in which
    both are; the rest summarises ``matched`` against the mismatched-head null (see
    :func:`_null_summary`)."""
    sim = np.asarray(sim, dtype=np.float64)
    if sim.ndim != 2 or sim.shape[0] != sim.shape[1]:
        raise ValueError(f"sim must be a square head-by-head matrix, got {sim.shape}")
    empty_a, empty_b = np.asarray(empty_a), np.asarray(empty_b)
    for name, mask in (("empty_a", empty_a), ("empty_b", empty_b)):
        if mask.dtype != np.bool_ or mask.shape != (sim.shape[0],):
            raise ValueError(f"{name} must be a bool mask [{sim.shape[0]}], got {mask.dtype} {mask.shape}")
    return {"kind": kind, "side": side, "rank": rank, "arm_a": arm_a, "seed_a": seed_a, "arm_b": arm_b,
            "seed_b": seed_b, "matched": np.diag(sim).tolist(), "n_empty_a": int(empty_a.sum()),
            "n_empty_b": int(empty_b.sum()), "n_one_empty": int((empty_a != empty_b).sum()),
            "n_both_empty": int((empty_a & empty_b).sum()), **_null_summary([sim])}


# ---------------------------------------------------------------------------- inputs
def _planned(cfg: ExperimentCfg, seed: int, arm: str) -> bool:
    """Whether the config plans ``arm`` for ``seed`` (contract 1.1, ``ExperimentCfg.planned``);
    a config without planned seeds per arm plans every arm for every seed."""
    planned = getattr(cfg, "planned", None)
    return True if planned is None else bool(planned(seed, arm))


def _check_weights(folded: FoldedQK, spec: ArmSpec, g: Geometry, seed: int) -> None:
    """The stored weights must be what the config says this arm is (shapes, dense path)."""
    M = 2 * g.d_head + spec.extra_neurons
    for name, H in (("q", g.n_q_heads), ("k", g.n_k_heads)):
        side = folded.side(name)
        where = f"weights of arm {spec.name} (seed {seed}, side {name})"
        if tuple(side.W.shape) != (H, M, g.d_model) or tuple(side.dec.shape) != (H, M, g.d_head):
            raise ValueError(f"{where}: shapes {tuple(side.W.shape)} / {tuple(side.dec.shape)} do not match "
                             f"{H} heads x {M} neurons, d_model {g.d_model}, d_head {g.d_head}")
        if (side.dp_bias is not None) != spec.static_bias:
            raise ValueError(f"{where}: static bias does not match the config")
        rank = 0 if side.dp_A is None else int(side.dp_A.shape[1])
        if rank != spec.dense_rank or (side.dp_A is None) != (side.dp_B is None):
            raise ValueError(f"{where}: low-rank path of rank {rank}, the config says {spec.dense_rank}")
        if rank and (tuple(side.dp_A.shape) != (H, rank, g.d_model) or tuple(side.dp_B.shape) != (H, g.d_head, rank)):
            raise ValueError(f"{where}: low-rank path has shapes {tuple(side.dp_A.shape)} / {tuple(side.dp_B.shape)}")


def _load_block(path: Path, n_heads: dict[str, int], n_neurons: int, d_model: int, d_head: int,
                ranks: list[int], neighbors: bool) -> dict:
    """Decomposition outputs of one budget arm (layout: module docstring of ``decompose.py``).

    ``dense[side]`` ``[H, M]`` bool: the dense neurons of the primary definition (the entry
    ``"primary"`` of ``def_names`` on axis 0 of ``dense_mask_{side}``); reading directions
    ``A[side, r]`` ``[H, r, d_model]`` and writing directions ``V[side, r]`` ``[H, d_head, r]``
    (float64) for every rank of ``ranks``; with ``neighbors`` also ``nb[side]`` ``[n_draws, H, M]``
    bool, the neuron sets of the neighbour draws (``nb_mask_{side}``, the same number of draws on
    both sides), and ``nb_unmatched[side]`` ``[n_draws, H]`` bool: the head has a dense block on
    that side and its set in the draw is empty.  The decomposition stage writes an empty set for
    a block that found no set within the tolerance of its target credit in that draw (a set it
    found is never empty), so these are the blocks of the draw without a set.  A file that breaks
    this layout raises (``KeyError`` for a missing array, ``ValueError`` otherwise; the message
    names the file and the array)."""
    out: dict = {"A": {}, "V": {}, "dense": {}}
    name = path.name
    with np.load(path) as f:
        def read(key: str, shape: tuple, dtype=None) -> np.ndarray:
            if key not in f.files:
                raise KeyError(f"{name} lacks the array {key!r}")
            arr = f[key]
            if arr.ndim != len(shape) or any(
                    want is not None and got != want for got, want in zip(arr.shape, shape, strict=True)):
                raise ValueError(f"{name}: {key} has shape {arr.shape}, expected {shape} (None = any)")
            if dtype is not None and arr.dtype != dtype:
                raise ValueError(f"{name}: {key} must be {np.dtype(dtype)}, got {arr.dtype}")
            return arr

        names = [str(n) for n in read("def_names", (None,))]
        if names.count(PRIMARY_DEFINITION) != 1:
            raise ValueError(f"{name}: def_names {names} must name the definition {PRIMARY_DEFINITION!r} once")
        primary = names.index(PRIMARY_DEFINITION)
        for side, H in n_heads.items():
            mask = read(f"dense_mask_{side}", (len(names), H, n_neurons), np.bool_)
            out["dense"][side] = torch.from_numpy(mask[primary].copy())
            for r in ranks:
                out["A"][side, r] = torch.from_numpy(read(f"rrr_A_{side}_r{r}", (H, r, d_model)).astype(np.float64))
                out["V"][side, r] = torch.from_numpy(read(f"rrr_V_{side}_r{r}", (H, d_head, r)).astype(np.float64))
        if neighbors:
            nb = {side: read(f"nb_mask_{side}", (None, H, n_neurons), np.bool_) for side, H in n_heads.items()}
            if nb["q"].shape[0] != nb["k"].shape[0]:
                raise ValueError(f"{name}: nb_mask_q holds {nb['q'].shape[0]} draws, nb_mask_k {nb['k'].shape[0]}")
            out["nb"] = {side: torch.from_numpy(arr.copy()) for side, arr in nb.items()}
            out["nb_unmatched"] = {side: out["dense"][side].any(1)[None, :] & ~out["nb"][side].any(2)
                                   for side in n_heads}
    return out


def _decomposition_problem(sess: Session, seed: int, arm: str, weights_sha: str | None) -> str | None:
    """Why the decomposition of (seed, arm), whose NPZ exists, cannot be used; None if it can.

    Its masks index the neurons of the weights it was computed from, so it must be a complete
    result (the JSON record next to the NPZ, written after it, records the NPZ's SHA-256), of
    this session's config and token pool (``stale_stamp``), and of the weights that are there
    now (its ``weights_sha256``; not checked when the weights file is gone)."""
    paths = sess.paths
    json_path, npz_path = paths.decompose_json(seed, arm), paths.decompose_npz(seed, arm)
    if not json_path.exists():
        return f"{json_path.name} is missing next to {npz_path.name} (an unfinished decomposition)"
    record = read_json(json_path)
    for key in ("npz_sha256", "weights_sha256"):
        if key not in record:
            return f"{json_path.name} records no {key}"
    if record["npz_sha256"] != sha256_file(npz_path):
        return f"{npz_path.name} is not the file {json_path.name} records (an interrupted rerun)"
    stale = stale_stamp(sess, record)
    if stale:
        return f"computed under another config or token pool ({', '.join(stale)} differ)"
    if weights_sha is not None and record["weights_sha256"] != weights_sha:
        return "computed from other weights than are there now (weights_sha256 differs)"
    return None


def _decomposition_hashes(paths: RunPaths, seed: int, arm: str) -> dict:
    """SHA-256 of the decomposition files of (seed, arm) as they are now (None: file absent)."""
    files = {"json_sha256": paths.decompose_json(seed, arm), "npz_sha256": paths.decompose_npz(seed, arm)}
    return {key: sha256_file(path) if path.exists() else None for key, path in files.items()}


def _input_path(paths: RunPaths, item: dict) -> Path:
    """File of an entry of the ``inputs`` or ``missing`` list."""
    seed, arm = int(item["seed"]), item["arm"]
    return paths.weights(seed, arm) if item["file"] == "weights" else paths.decompose_npz(seed, arm)


def _changed_inputs(paths: RunPaths, stored: dict) -> list[str]:
    """Input files of a stored comparison that exist with another content now (SHA-256).  A
    file that has been removed since does not make the stored comparison wrong."""
    changed = []
    for item in stored["inputs"]:
        path = _input_path(paths, item)
        if path.exists() and sha256_file(path) != item["sha256"]:
            changed.append(f"{item['file']} of seed {item['seed']}, arm {item['arm']}")
    if stored["xstats_sha256"] is not None and paths.xstats_npz.exists() \
            and sha256_file(paths.xstats_npz) != stored["xstats_sha256"]:
        changed.append("layer-input statistics")
    return changed


def _rejected_changed(paths: RunPaths, item: dict) -> bool:
    """Whether a decomposition that could not be used when a stored comparison was written has
    been rewritten since (its JSON or NPZ has another content now).  One that has been removed
    since cannot be used now either."""
    now = _decomposition_hashes(paths, int(item["seed"]), item["arm"])
    return now["npz_sha256"] is not None and (now["npz_sha256"], now["json_sha256"]) != (
        item["npz_sha256"], item["json_sha256"])


# ---------------------------------------------------------------------------- plan of F
def covered_heads(unmatched: dict[str, torch.Tensor], q_to_k: Sequence[int]) -> torch.Tensor:
    """``[n_draws, Hq]`` bool: the query head is covered in the draw -- neither its own query
    block nor the key block of key head ``q_to_k[h]`` lacks a set there; a head that reads no
    dense block is covered.  ``unmatched[side]`` ``[n_draws, H]`` bool: the head has a dense
    block on that side and its set in the draw is empty (``nb_unmatched`` of :func:`_load_block`)."""
    key_head = torch.as_tensor(list(q_to_k), dtype=torch.long)
    return ~(unmatched["q"] | unmatched["k"][:, key_head])


def _f_plan(cfg: ExperimentCfg, seeds: list[int], weights: dict, blocks: dict, unavailable: dict,
            q_to_k: Sequence[int]) -> tuple[list[dict], list[tuple[tuple, tuple]], list[dict]]:
    """The comparisons of F for the stage's ``seeds`` (contract 1.3), in the order of axis 0 of
    ``f_sums``: kinds in the order of ``F_KINDS``; pairs ``s1 < s2`` of the seeds for which the
    arm is planned, ascending; neighbour draws ascending within a pair; ranks ascending.

    Returns the records (without the values of F), the part keys ``(kind, arm, seed, draw)`` of
    the two parts of every record, and what was skipped and why: a comparison whose inputs are
    missing or unusable (``unavailable[(arm, seed, file)]`` holds the reason), neighbour draws
    beyond what the decompositions hold.  Pairs and seeds for which an arm is not planned are
    left out silently.  Every record carries ``unmatched_a``, ``unmatched_b`` and
    ``covered_heads``: for a neighbour draw ``{"q": [heads], "k": [heads]}``, the dense blocks of
    seed a / seed b without a set in that draw (``nb_unmatched`` of :func:`_load_block`; empty
    lists: every block of the seed has its set), and the ascending list of the query heads covered
    in the draw in both seeds (:func:`covered_heads`, query head h reading key head
    ``q_to_k[h]``); None for every other kind."""
    d = cfg.design
    order = sorted(seeds)
    path_arms = ({0: d.bias} if d.bias else {}) | {r: d.path[r] for r in sorted(d.path)}
    records: list[dict] = []
    keys: list[tuple[tuple, tuple]] = []
    skipped: list[dict] = []

    def lacking(arm: str, seed: int, block: bool) -> list[str]:
        why = []
        if (arm, seed) not in weights:
            why.append(unavailable.get((arm, seed, "weights"), f"no weights of seed {seed}, arm {arm}"))
        if block and (arm, seed) not in blocks:
            why.append(unavailable.get((arm, seed, "decompose_npz"), f"no decomposition of seed {seed}, arm {arm}"))
        return why

    def entry(kind: str, rank: int | None, draw: int | None, a: tuple, b: tuple) -> dict:
        return {"kind": kind, "rank": rank, "draw": draw, "arm_a": a[1], "seed_a": a[2], "arm_b": b[1], "seed_b": b[2]}

    def unmatched(part: tuple) -> dict | None:
        kind, arm, seed, draw = part
        if kind != "neighbors":
            return None
        lacking_set = blocks[arm, seed]["nb_unmatched"]
        return {side: torch.nonzero(lacking_set[side][draw]).flatten().tolist() for side in ("q", "k")}

    def covered_in_both(pa: tuple, pb: tuple) -> list[int] | None:
        if pa[0] != "neighbors":
            return None
        both = [covered_heads(blocks[part[1], part[2]]["nb_unmatched"], q_to_k)[part[3]] for part in (pa, pb)]
        return torch.nonzero(both[0] & both[1]).flatten().tolist()

    def add(kind: str, rank: int | None, a: tuple, b: tuple, why: list[str], draws: int | None = None) -> None:
        if why:
            skipped.append({**entry(kind, rank, None, a, b), "reason": "; ".join(why)})
            return
        for i in [None] if draws is None else range(draws):
            pa, pb = (a, b) if i is None else ((*a[:3], i), (*b[:3], i))
            records.append({**entry(kind, rank, i, pa, pb), "unmatched_a": unmatched(pa), "unmatched_b": unmatched(pb),
                            "covered_heads": covered_in_both(pa, pb)})
            keys.append((pa, pb))

    budget = d.budget
    budget_pairs = list(itertools.combinations([s for s in order if _planned(cfg, s, budget)], 2)) if budget else []
    for s1, s2 in budget_pairs:
        add("block", None, ("block", budget, s1, None), ("block", budget, s2, None),
            lacking(budget, s1, True) + lacking(budget, s2, True))
    for s1, s2 in budget_pairs:
        add("block_full", None, ("full", budget, s1, None), ("full", budget, s2, None),
            lacking(budget, s1, False) + lacking(budget, s2, False))
    for s1, s2 in budget_pairs:
        a, b = ("neighbors", budget, s1, None), ("neighbors", budget, s2, None)
        why = lacking(budget, s1, True) + lacking(budget, s2, True)
        held = [] if why else [int(blocks[budget, s]["nb"]["q"].shape[0]) for s in (s1, s2)]
        draws = min([N_NEIGHBOR_F, *held])
        if not why and draws < N_NEIGHBOR_F:
            skipped.append({**entry("neighbors", None, None, a, b),
                            "reason": f"the decompositions hold {held[0]} and {held[1]} neighbour draws: F for the "
                                      f"first {draws} of {N_NEIGHBOR_F}"})
        add("neighbors", None, a, b, why, draws=draws)
    for kind, part in (("path", "path"), ("path_full", "full")):
        for r, arm in path_arms.items():
            for s1, s2 in itertools.combinations([s for s in order if _planned(cfg, s, arm)], 2):
                add(kind, r, (part, arm, s1, None), (part, arm, s2, None),
                    lacking(arm, s1, False) + lacking(arm, s2, False))
    if budget:
        for r, arm in path_arms.items():
            for s in order:
                if _planned(cfg, s, budget) and _planned(cfg, s, arm):
                    add("block_vs_path", r, ("block", budget, s, None), ("path", arm, s, None),
                        lacking(budget, s, True) + lacking(arm, s, False))
    return records, keys, skipped


@dataclass
class _FStep:
    """One step of the per-document schedule of F: the parts to compute (keys), the comparisons
    to evaluate (indices into the comparison list), the parts to release afterwards."""

    compute: list[tuple]
    compare: list[int]
    release: list[tuple]


def _f_schedule(records: list[dict], keys: list[tuple[tuple, tuple]]) -> list[_FStep]:
    """The order in which the parts of F are computed on a document, kind by kind, so that at
    most two parts per seed are held at a time: the block parts first (they stay until the path
    parts of every rank have been compared with them in ``block_vs_path``), then the full maps of
    the budget arm, every neighbour draw, every rank's path parts, and every rank's full maps of
    the path arm.  A part is computed once per document."""

    def select(kind: str, **match) -> list[int]:
        return [i for i, r in enumerate(records) if r["kind"] == kind and all(r[k] == v for k, v in match.items())]

    def parts(indices: list[int], which: tuple[int, ...] = (0, 1)) -> list[tuple]:
        return list(dict.fromkeys(keys[i][j] for i in indices for j in which))

    steps: list[_FStep] = []
    block_parts = list(dict.fromkeys(parts(select("block")) + parts(select("block_vs_path"), (0,))))
    steps.append(_FStep(block_parts, select("block"), []))
    groups = [select("block_full")] + [select("neighbors", draw=i) for i in
                                       sorted({r["draw"] for r in records if r["kind"] == "neighbors"})]
    for group in groups:
        steps.append(_FStep(parts(group), group, parts(group)))
    ranks = sorted({r["rank"] for r in records if r["kind"] in ("path", "path_full", "block_vs_path")})
    for rank in ranks:
        path, versus = select("path", rank=rank), select("block_vs_path", rank=rank)
        held = list(dict.fromkeys(parts(path) + parts(versus, (1,))))
        steps.append(_FStep(held, path + versus, held))
    steps.append(_FStep([], [], block_parts))
    for rank in ranks:
        group = select("path_full", rank=rank)
        steps.append(_FStep(parts(group), group, parts(group)))
    return [step for step in steps if step.compute or step.compare or step.release]


def _f_part(pattern: PatternWeights, adapter: AttentionAdapter, x: torch.Tensor, key: tuple, weights: dict,
            masks: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """The part ``key`` = ``(kind, arm, seed, draw)`` on one document: its contribution
    (:func:`part_scores`; block and neighbour parts with their neuron sets ``masks``) centred and
    weighted with the pattern (``PatternWeights.centred``, float64 ``[1, Hq, T, T]``), and its
    per-query sums of squares ``[1, Hq, T]`` (:func:`query_dot`)."""
    kind, arm, seed, _ = key
    folded = weights[arm, seed]
    if kind in ("full", "path"):
        u = pattern.centred(part_scores(adapter, folded, x, kind))
    else:
        u = pattern.centred(part_scores(adapter, folded, x, "neurons", *masks[key]))
    return u, query_dot(u, u)


def _f_compare(held: dict, keys: tuple[tuple, tuple]) -> tuple[np.ndarray, np.ndarray]:
    """The sums of one comparison on one document from the parts it compares (``held``: part key
    -> output of :func:`_f_part`): ``[3, 2]`` (xy, xx, yy; over the query heads, split at
    ``F_SPLIT_POS``) and ``[3, Hq]`` (xy, xx, yy per query head, over all query positions)."""
    (u_a, sq_a), (u_b, sq_b) = held[keys[0]], held[keys[1]]
    per_query = torch.cat([query_dot(u_a, u_b), sq_a, sq_b])  # [3, Hq, T]
    return split_sums(per_query, F_SPLIT_POS).cpu().numpy(), per_query.sum(-1).cpu().numpy()


# ---------------------------------------------------------------------------- the model pass
@dataclass
class _Entity:
    """One arm of one seed in the role "its dense part is ..." for the function comparison."""

    kind: str  # "block" | "path" | "bias"
    arm: str
    seed: int
    rank: int | None  # rank of the dense path (0 for a static bias only); None for a block
    folded: FoldedQK
    q_keep: torch.Tensor | None  # block: [Hq, M], 0 for the dense neurons
    k_keep: torch.Tensor | None
    acc: DistanceR2  # statistics of the centred dense-part map
    part_full: torch.Tensor  # [Hq] sum(c_part * c_full)
    full_sq: torch.Tensor  # [Hq] sum(c_full^2)


@dataclass
class _MapPair:
    kind: str
    a: int  # index into the entity list
    b: int
    gram: torch.Tensor  # [Hq, Hq] sum(c_a[h] * c_b[h'])


@dataclass
class _NeuronPair:
    arm: str
    seed_a: int
    seed_b: int
    corr: dict[str, ActivationCorrelation]


@dataclass
class _FJob:
    """The function comparison F of one stage: part keys of every comparison, the schedule,
    the neuron sets of the block and neighbour parts, the sums ``[n_cmp, 3, 2, n_docs]`` (split
    at ``F_SPLIT_POS``) and the per-head sums ``[n_cmp, 3, n_docs, Hq]``."""

    keys: list[tuple[tuple, tuple]]
    steps: list[_FStep]
    masks: dict[tuple, tuple[torch.Tensor, torch.Tensor]]
    sums: np.ndarray
    sums_head: np.ndarray


@torch.no_grad()
def _model_pass(sess: Session, ids: torch.Tensor, entities: list[_Entity], map_pairs: list[_MapPair],
                neuron_pairs: list[_NeuronPair], weights: dict[tuple[str, int], FoldedQK], f_job: _FJob) -> None:
    """One document at a time: dense-part maps of every entity, their products for every pair
    of entities, the activation moments for the neuron matching, and the sums of F.

    Memory per document: one centred map ``[T - min_query_pos, Hq, T]`` float32 per entity
    (64 MB at 16 heads x 1,024 tokens) plus four transient maps of that size; then, for F, the
    native pattern and its square root (float64) and at most two weighted maps ``[Hq, T, T]``
    float64 per seed (:func:`_f_schedule`) with their per-query sums ``[Hq, T]`` plus about four
    transient maps."""
    adapter, dev = sess.adapter, sess.device
    mq = sess.cfg.eval.link_min_query_pos
    f64 = torch.float64
    for i in range(ids.shape[0]):
        x = adapter.capture_x(sess.model, ids[i:i + 1].to(dev))
        maps = []
        for ent in entities:
            full, without = dense_part_scores(adapter, ent.folded, x, ent.q_keep, ent.k_keep)
            c_full = ent.acc.centre(full)
            c_part = ent.acc.update(full - without, i % 2)
            ent.part_full += (c_part * c_full).sum((0, 2, 3), dtype=f64)
            ent.full_sq += c_full.square().sum((0, 2, 3), dtype=f64)
            maps.append(c_part[0, :, mq:].permute(1, 0, 2).contiguous())  # query-major [T - mq, Hq, T]
            del full, without, c_full, c_part
        for pair in map_pairs:
            pair.gram += torch.bmm(maps[pair.a], maps[pair.b].transpose(1, 2)).sum(0, dtype=f64)
        del maps
        acts: dict[tuple[str, int], dict[str, torch.Tensor]] = {}
        for pair in neuron_pairs:
            for key in ((pair.arm, pair.seed_a), (pair.arm, pair.seed_b)):
                if key not in acts:
                    acts[key] = {side: weights[key].side(side).forward_parts(x)[0][0].double() for side in "qk"}
            for side in "qk":
                pair.corr[side].update(acts[pair.arm, pair.seed_a][side], acts[pair.arm, pair.seed_b][side])
        del acts
        if f_job.steps:
            pattern = PatternWeights(native_pattern(adapter, x))
            held: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}  # the only references to the parts
            for step in f_job.steps:
                for key in step.compute:
                    held[key] = _f_part(pattern, adapter, x, key, weights, f_job.masks)
                for j in step.compare:
                    f_job.sums[j, :, :, i], f_job.sums_head[j, :, i, :] = _f_compare(held, f_job.keys[j])
                for key in step.release:
                    del held[key]
            if held:
                raise RuntimeError(f"the schedule of F left parts behind: {sorted(held)}")
            del pattern
        if (i + 1) % 8 == 0 or i + 1 == ids.shape[0]:
            log(f"compare: {i + 1}/{ids.shape[0]} documents")


# ---------------------------------------------------------------------------- stage
def _stage_summary(record: dict, paths: RunPaths, skipped: bool, not_planned: list[list]) -> dict:
    """What :func:`run_comparison` returns, from the stored JSON and the request's pairs that the
    config does not plan."""
    return {"skipped": skipped, "compare_json": str(paths.compare_json), "compare_npz": str(paths.compare_npz),
            "seeds": record["seeds"], "n_records": record["n_records"],
            "n_f_comparisons": len(record["f_comparisons"]), "missing": record["missing"],
            "rejected": record["rejected"], "f_skipped": record["f_skipped"], "not_planned": not_planned}


def run_comparison(sess: Session, seeds: list[int] | None = None, force: bool = False) -> dict:
    """Compare dense blocks, dense paths and neurons across arms and seeds: the function
    comparison F of the preregistration and the reported extras.

    Inputs.  Weights of the arms named below and the decomposition files of the budget arms,
    for the (seed, arm) pairs that the config plans (``ExperimentCfg.planned``; a pair that is
    not planned is left out silently).  A planned file that does not exist is listed under
    ``missing``.  A decomposition that exists but cannot be used is listed under ``rejected``
    with the reason (:func:`_decomposition_problem`: no JSON record next to the NPZ, an NPZ that
    is not the one the record names, another config or token pool, other weights; or an NPZ that
    is not in the layout :func:`_load_block` reads, e.g. one written by another version of the
    decomposition stage); its masks are never guessed.  Everything that needs a missing or
    rejected file is left out, everything else is computed.

    The function comparison F (module docstring; contract 1.3), on the first
    ``eval.block_docs`` evaluation documents, window offset 0.  The budget arm is
    ``design.budget``; the path arm of rank r is ``design.bias`` for r = 0 and
    ``design.path[r]`` otherwise.  Comparisons (``kind``: part a, part b):

        block          block, budget arm, s1          block, budget arm, s2         every pair s1 < s2
        block_full     full, budget arm, s1           full, budget arm, s2          every pair
        neighbors      neighbors i, s1                neighbors i, s2               every pair, every
                                                                                    i < min(10, n_draws)
        path           path, path arm of rank r, s1   the same arm, s2              every rank, every pair
        path_full      full, path arm of rank r, s1   the same arm, s2              every rank, every pair
        block_vs_path  block, budget arm, s           path, path arm of rank r, s   every rank, every seed

    Pairs are formed from the seeds for which the arm is planned (in ``block_vs_path`` both
    arms), ``s1 < s2`` by value whatever the order of the config.  The block and the neighbour
    draws use the masks ``dense_mask_{q,k}`` (primary definition) and ``nb_mask_{q,k}[i]`` of
    the decomposition of the budget arm in that seed.  ``n_draws`` is the smaller number of
    draws of the two decompositions.  A dense block without a set in draw i (an empty set in the
    file) has no part in that draw, so that draw's F leaves it out; the record names such blocks
    (``unmatched_a``, ``unmatched_b``) and the query heads covered in draw i in both seeds
    (``covered_heads``), over which the preregistration compares the neighbour F with the block
    F (both from ``f_sums_head``).  A draw without any set (every block unmatched, or no dense
    block at all) is an empty part: F NaN.

    Extras (record kinds; ``side`` q / k, or ``both`` for score maps).  Arms from the config:
    budget arms (``budget_from``), path arms (``dense_rank > 0``), bias-only arms
    (``static_bias`` without a low-rank map); neuron stability uses the first arm with a
    per-neuron cap and the first budget arm.  A head is "empty" for an entity if it has nothing
    to compare: no reading / writing direction that reads anything (e.g. a block without dense
    neurons), an identically zero dense-part map, no neuron that fires.

    ``read_block_path``    within a seed, reading directions of a block at rank r against
                           ``dp_A`` of the path arm of that rank (:func:`read_similarity`; 0 if
                           either set is empty, also if both are);
    ``read_block_block``, ``read_path_path``
                           the same arm in two seeds (blocks at every rank of ``rrr_ranks``);
    ``..._euclid``         each of the three with the identity instead of the covariance;
    ``write_block_path``   mean squared cosine of the principal angles between the writing
                           directions of the block and ``dp_B`` of the path (see ``caveats``;
                           empty sets as for reading);
    ``func_block_path``, ``func_block_bias``
                           within a seed, cosine ``sum(c_a[h] c_b[h']) / sqrt(sum(c_a[h]^2)
                           sum(c_b[h']^2))`` of the centred dense-part score maps (keys
                           ``1 <= s <= t``, queries ``t >= link_min_query_pos``) over the first
                           ``block_docs`` evaluation documents; 0 if exactly one of the two
                           maps is empty (a dense part against none), NaN if both are;
    ``func_block_block``, ``func_path_path``, ``func_bias_bias``
                           the same arm in two seeds;
    ``neuron_match``       per head the fraction of neurons (both seeds pooled, neurons that
                           fire at least once) whose best activation correlation with a neuron
                           of the same head in the other seed exceeds 0.7 (no null; 0 if the
                           neurons of only one seed fire in the head, NaN if none fires).

    Writes ``sess.paths.compare_npz``: ``f_sums`` float64 ``[n_cmp, 3, 2, n_docs]`` (axis 1 =
    xy, xx, yy summed over the query heads; axis 2 = queries ``t < F_SPLIT_POS``, ``t >=`` it;
    axis 3 = documents in the order of ``pool.eval_docs``), ``f_sums_head`` float64 ``[n_cmp, 3,
    n_docs, Hq]`` (axis 1 = xy, xx, yy summed over all query positions; DOCUMENTS ON AXIS 2, in
    the same order; axis 3 = query heads; ``f_sums_head.sum(-1)`` equals ``f_sums.sum(2)`` to
    rounding), ``sim`` float32 ``[n_records, Hq, Hq]`` (the head-by-head
    matrix of every record of the extras, NaN padded), ``record_empty_a`` / ``record_empty_b``
    bool ``[n_records, Hq]`` (empty heads, False padded) with the identifying ``record_*``
    arrays, and ``entity_*`` arrays; then ``sess.paths.compare_json``: stamp, settings,
    ``seeds``, ``inputs`` (SHA-256 of every weights and decomposition file read) and
    ``xstats_sha256``, ``missing``, ``rejected`` (seed, arm, file, reason and the SHA-256 of the
    decomposition's JSON and NPZ), ``f_docs`` (documents of F), ``f_split_pos`` (``F_SPLIT_POS``),
    ``f_comparisons`` (one record per entry of axis 0 of ``f_sums``: ``kind``, ``rank`` (null for
    the block kinds), ``draw`` (neighbour draw; null otherwise), ``arm_a``, ``seed_a``, ``arm_b``,
    ``seed_b``, ``f`` (F over all documents and query positions, :func:`f_value`; NaN if a sum
    of squares is 0), ``f_early`` and ``f_late`` (the same for ``t < F_SPLIT_POS`` and ``t >=``
    it), ``unmatched_a`` and ``unmatched_b`` (neighbour draws: ``{"q": [heads], "k": [heads]}``,
    the dense blocks of seed a / seed b without a set in the draw, empty lists if every block of
    that seed has its set; null for every other kind), ``covered_heads`` (neighbour draws: the
    ascending query heads covered in the draw in both seeds, :func:`covered_heads`; null for
    every other kind)),
    ``f_skipped`` (comparisons of the table above that the inputs do not allow, and neighbour
    draws beyond what the decompositions hold: kind, rank, draw (null), arms, seeds, reason),
    ``entities`` (per function entity of the extras and query head: ``r2_dist`` of its
    dense-part map, ``cov_share`` = ``sum(c_part * c_full) / sum(c_full^2)`` (NaN where the
    entity has no dense part), dense-neuron counts of a block), ``records`` (see
    :func:`comparison_record`), ``summary`` (matched values against the pooled null of the
    records with the same kind, side, rank and arms ``arm_a``, ``arm_b``, with the summed
    ``n_one_empty`` and ``n_both_empty``), ``n_records`` per kind and ``compare_npz_sha256``.
    The JSON marks a complete result: it is removed before a new NPZ is written.

    Seeds are taken in the order of the config, whatever the order of ``seeds``.  The model pass
    needs ``block_docs`` evaluation windows (a ``ValueError`` if the token pool holds fewer).
    Existing outputs are returned unchanged unless ``force`` -- but only if they were computed
    for this session's config and token pool, on ``block_docs`` documents, by a version of this
    stage that computes F with its per-head sums and the split at ``F_SPLIT_POS`` (the JSON
    records ``f_split_pos``), from the input files that are there now (a file that was removed
    since does not count) and the NPZ next to them is the one the JSON records (where it records
    one); otherwise a ``RuntimeError`` asks for ``force=True``.  Without ``force`` they are
    recomputed if they do not cover the requested seeds, if an input that was missing when they
    were written exists now, or if a decomposition that was rejected has been rewritten since;
    such a recomputation keeps the seeds the stored comparison already covers and is refused
    (``RuntimeError``) if it would drop comparisons because files they were computed from are
    gone.  ``force`` computes exactly the requested seeds from what is there.  Memory of the
    model pass: see :func:`_model_pass`.

    Returns ``skipped``, the two file paths, ``seeds``, ``n_records`` per kind of the extras,
    ``n_f_comparisons``, ``missing``, ``rejected``, ``f_skipped`` and ``not_planned``: when
    ``seeds`` is given, the pairs ``[seed, arm]`` of those seeds (in the order of the config) and
    the arms this stage reads that the config does not plan, which are left out; empty when
    ``seeds`` takes its default."""
    cfg, paths = sess.cfg, sess.paths
    explicit = seeds is not None
    seeds = list(cfg.seeds) if seeds is None else [int(s) for s in seeds]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError(f"seeds must be a non-empty list of distinct seeds, got {seeds}")
    budget_arms = [a for a in cfg.arms if a.budget_from]
    path_arms = [a for a in cfg.arms if a.dense_rank > 0]
    bias_arms = [a for a in cfg.arms if a.static_bias and a.dense_rank == 0]
    cap_arm = next((a for a in cfg.arms if a.rate_cap is not None), None)
    stability_arms = [a for a in (cap_arm, budget_arms[0] if budget_arms else None) if a is not None]
    design_arms = [cfg.design.budget, cfg.design.bias, *cfg.design.path.values()]
    needed = {a.name: a for a in budget_arms + path_arms + bias_arms + stability_arms}
    needed.update({name: cfg.arm(name) for name in design_arms if name and name not in needed})
    asked = [s for s in cfg.seeds if s in seeds] + sorted(set(seeds) - set(cfg.seeds))
    not_planned = [[s, name] for s in asked for name in needed if not _planned(cfg, s, name)] if explicit else []
    if paths.compare_json.exists() and paths.compare_npz.exists() and not force:
        old = read_json(paths.compare_json)
        problems = [f"{item} differs" for item in stale_stamp(sess, old)]
        if "f_comparisons" not in old or "rejected" not in old:
            problems.append("it was written by a version of this stage without the function comparison F")
        elif old.get("f_split_pos") != F_SPLIT_POS:
            problems.append(f"it was written by a version of this stage without the per-head sums of F (f_sums_head) "
                            f"and without F split at query position {F_SPLIT_POS} (f_split_pos)")
        else:
            problems += [f"{item} differs" for item in _changed_inputs(paths, old)]
            if old["function_pass"]["n_docs"] != cfg.eval.block_docs:
                problems.append(f"function pass on {old['function_pass']['n_docs']} documents instead of block_docs "
                                f"{cfg.eval.block_docs}")
            if old.get("compare_npz_sha256") not in (None, sha256_file(paths.compare_npz)):
                problems.append(f"{paths.compare_npz.name} is not the file {paths.compare_json.name} was written with")
        if problems:
            raise RuntimeError(f"the comparison in {paths.compare_json} does not stand for the inputs that are there "
                               f"now ({'; '.join(problems)}); rerun with force=True")
        appeared = [item for item in old["missing"] if _input_path(paths, item).exists()]
        redone = [item for item in old["rejected"] if _rejected_changed(paths, item)]
        if set(seeds) <= set(old["seeds"]) and not appeared and not redone:
            return _stage_summary(old, paths, skipped=True, not_planned=not_planned)
        gone = [item for item in old["inputs"] if not _input_path(paths, item).exists()]
        if gone:
            raise RuntimeError(
                f"the comparison in {paths.compare_json} (seeds {old['seeds']}) does not cover what is asked for now, "
                f"but {len(gone)} of the files it was computed from are gone (e.g. {gone[0]['file']} of seed "
                f"{gone[0]['seed']}, arm {gone[0]['arm']}): recomputing would drop their comparisons; rerun with "
                "force=True to do that")
        log(f"compare: stored comparison (seeds {old['seeds']}) is out of date: seeds {seeds} requested, "
            f"{len(appeared)} inputs appeared, {len(redone)} rejected decompositions rewritten; recomputing for all "
            "of these seeds")
        seeds = [*old["seeds"], *seeds]
    seeds = [s for s in cfg.seeds if s in seeds] + sorted(set(seeds) - set(cfg.seeds))
    if sess.model is None or sess.adapter is None or sess.pool is None:
        raise ValueError("run_comparison needs a session with model, adapter and token pool")
    ids = sess.pool.eval_windows(0, n_docs=cfg.eval.block_docs)  # documents of the function pass
    if ids.shape[0] != cfg.eval.block_docs:
        raise ValueError(f"the token pool holds {ids.shape[0]} evaluation windows at offset 0, the function "
                         f"comparison needs cfg.eval.block_docs = {cfg.eval.block_docs}")
    t0 = time.time()
    adapter, dev = sess.adapter, sess.device
    g = adapter.geometry
    n_heads = {"q": g.n_q_heads, "k": g.n_k_heads}
    seed_pairs = list(itertools.combinations(seeds, 2))

    # ------------------------------------------------------------------ inputs
    inputs: list[dict] = []
    missing: list[dict] = []
    rejected: list[dict] = []
    unavailable: dict[tuple[str, int, str], str] = {}  # (arm, seed, file) -> why it cannot be used
    weights: dict[tuple[str, int], FoldedQK] = {}
    weights_sha: dict[tuple[str, int], str] = {}
    blocks: dict[tuple[str, int], dict] = {}
    for seed in seeds:
        for name, spec in needed.items():
            if not _planned(cfg, seed, name):
                continue
            path = paths.weights(seed, name)
            if path.exists():
                weights_sha[name, seed] = sha256_file(path)
                inputs.append({"seed": seed, "arm": name, "file": "weights", "sha256": weights_sha[name, seed]})
                weights[name, seed] = load_folded(str(path), dev)[0]
                _check_weights(weights[name, seed], spec, g, seed)
            else:
                missing.append({"seed": seed, "arm": name, "file": "weights"})
                unavailable[name, seed, "weights"] = f"weights of seed {seed}, arm {name} missing"
        for arm in budget_arms:
            if not _planned(cfg, seed, arm.name):
                continue
            path = paths.decompose_npz(seed, arm.name)
            if not path.exists():
                missing.append({"seed": seed, "arm": arm.name, "file": "decompose_npz"})
                unavailable[arm.name, seed, "decompose_npz"] = f"decomposition of seed {seed}, arm {arm.name} missing"
                continue
            problem = _decomposition_problem(sess, seed, arm.name, weights_sha.get((arm.name, seed)))
            if problem is None:
                try:
                    block = _load_block(path, n_heads, 2 * g.d_head + arm.extra_neurons, g.d_model, g.d_head,
                                        cfg.eval.rrr_ranks, neighbors=arm.name == cfg.design.budget)
                except (KeyError, ValueError) as err:
                    text = err.args[0] if err.args else repr(err)  # str() of a KeyError quotes its message
                    problem = f"not in the layout this stage reads: {text}"
            if problem is not None:
                rejected.append({"seed": seed, "arm": arm.name, "file": "decompose_npz", "reason": problem,
                                 **_decomposition_hashes(paths, seed, arm.name)})
                unavailable[arm.name, seed, "decompose_npz"] = \
                    f"decomposition of seed {seed}, arm {arm.name} unusable: {problem}"
                log(f"compare: the decomposition of seed {seed}, arm {arm.name} is not used: {problem}")
                continue
            inputs.append({"seed": seed, "arm": arm.name, "file": "decompose_npz", "sha256": sha256_file(path)})
            blocks[arm.name, seed] = block

    records: list[dict] = []
    sims: list[np.ndarray] = []
    empties: list[tuple[np.ndarray, np.ndarray]] = []

    def add(kind: str, side: str, rank: int | None, arm_a: str, seed_a: int, arm_b: str, seed_b: int,
            sim: torch.Tensor, empty_a: torch.Tensor, empty_b: torch.Tensor, extra: dict | None = None) -> None:
        sim_np = sim.detach().cpu().double().numpy()
        empty = (empty_a.detach().cpu().numpy(), empty_b.detach().cpu().numpy())
        records.append({**comparison_record(kind, side, rank, arm_a, seed_a, arm_b, seed_b, sim_np, *empty),
                        **(extra or {})})
        sims.append(sim_np)
        empties.append(empty)

    # ------------------------------------------------------------------ (1) reading, (4) writing
    def path_dirs(arm: str, seed: int, side: str, name: str) -> torch.Tensor:
        return getattr(weights[arm, seed].side(side), name).detach().to("cpu", torch.float64)

    read_sets: list[tuple[str, str, int, str, int, torch.Tensor, str, int, torch.Tensor]] = []
    write_sets: list[tuple[str, int, str, int, torch.Tensor, str, int, torch.Tensor]] = []
    no_common_rank: list[dict] = []
    for side in "qk":
        for seed in seeds:  # within seed: block of a budget arm against the path of the same rank
            for b_arm, p_arm in itertools.product(budget_arms, path_arms):
                if (b_arm.name, seed) not in blocks or (p_arm.name, seed) not in weights:
                    continue
                r = p_arm.dense_rank
                if r not in cfg.eval.rrr_ranks:
                    no_common_rank.append({"seed": seed, "side": side, "arm_a": b_arm.name, "arm_b": p_arm.name,
                                           "rank": r})
                    continue
                block = blocks[b_arm.name, seed]
                read_sets.append(("read_block_path", side, r, b_arm.name, seed, block["A"][side, r], p_arm.name, seed,
                                  path_dirs(p_arm.name, seed, side, "dp_A")))
                write_sets.append((side, r, b_arm.name, seed, block["V"][side, r].transpose(1, 2), p_arm.name, seed,
                                   path_dirs(p_arm.name, seed, side, "dp_B").transpose(1, 2)))
        for s1, s2 in seed_pairs:  # across seeds: the same arm
            for arm in budget_arms:
                if (arm.name, s1) in blocks and (arm.name, s2) in blocks:
                    for r in cfg.eval.rrr_ranks:
                        read_sets.append(("read_block_block", side, r, arm.name, s1, blocks[arm.name, s1]["A"][side, r],
                                          arm.name, s2, blocks[arm.name, s2]["A"][side, r]))
            for arm in path_arms:
                if (arm.name, s1) in weights and (arm.name, s2) in weights:
                    read_sets.append(("read_path_path", side, arm.dense_rank, arm.name, s1,
                                      path_dirs(arm.name, s1, side, "dp_A"), arm.name, s2,
                                      path_dirs(arm.name, s2, side, "dp_A")))
    xstats_sha = None
    if read_sets:
        stream = sess.pool.stream_val_ids()
        xstats = measure.load_or_compute_xstats(paths.xstats_npz, sess.model, adapter, stream)
        xstats_sha = sha256_file(paths.xstats_npz)
        cov = torch.from_numpy(np.asarray(xstats["cov"], dtype=np.float64))
        if cov.shape != (g.d_model, g.d_model) or int(xstats["n"]) != stream.numel():
            raise RuntimeError(
                f"the layer-input statistics in {paths.xstats_npz} do not describe the held-out stream of this "
                f"session: covariance {tuple(cov.shape)} from {int(xstats['n'])} tokens, expected {g.d_model} x "
                f"{g.d_model} from {stream.numel()} tokens.  Delete the file to have it recomputed.")
        eye = torch.eye(g.d_model, dtype=torch.float64)
        for kind, side, r, arm_a, seed_a, A1, arm_b, seed_b, A2 in read_sets:
            for suffix, metric in (("", cov), ("_euclid", eye)):
                add(kind + suffix, side, r, arm_a, seed_a, arm_b, seed_b, read_similarity_matrix(A1, A2, metric),
                    empty_sets(A1, metric), empty_sets(A2, metric))
    eye_head = torch.eye(g.d_head, dtype=torch.float64)
    for side, r, arm_a, seed_a, V, arm_b, seed_b, B in write_sets:
        add("write_block_path", side, r, arm_a, seed_a, arm_b, seed_b, read_similarity_matrix(V, B, eye_head),
            empty_sets(V, eye_head), empty_sets(B, eye_head))

    # ------------------------------------------------------------------ (2) function, (3) neurons, (5) F
    T, mq = int(ids.shape[1]), cfg.eval.link_min_query_pos
    f64 = {"dtype": torch.float64, "device": dev}
    entities: list[_Entity] = []

    def entity(kind: str, arm: str, seed: int, rank: int | None, keep: dict | None) -> None:
        entities.append(_Entity(kind, arm, seed, rank, weights[arm, seed],
                                None if keep is None else keep["q"], None if keep is None else keep["k"],
                                DistanceR2(g.n_q_heads, T, key_min=1, query_min=mq, device=dev),
                                torch.zeros(g.n_q_heads, **f64), torch.zeros(g.n_q_heads, **f64)))

    for seed in seeds:
        for arm in budget_arms:
            if (arm.name, seed) in weights and (arm.name, seed) in blocks:
                dense = blocks[arm.name, seed]["dense"]
                entity("block", arm.name, seed, None, {side: (~dense[side]).to(dev, torch.float32) for side in "qk"})
        for arm in path_arms + bias_arms:
            if (arm.name, seed) in weights:
                entity("path" if arm.dense_rank > 0 else "bias", arm.name, seed, arm.dense_rank, None)
    map_pairs: list[_MapPair] = []
    for (i, a), (j, b) in itertools.combinations(enumerate(entities), 2):
        within = a.seed == b.seed and a.kind == "block" and b.kind in ("path", "bias")
        across = a.seed != b.seed and a.arm == b.arm and a.kind == b.kind
        if within or across:
            map_pairs.append(_MapPair(f"func_{a.kind}_{b.kind}", i, j, torch.zeros(g.n_q_heads, g.n_q_heads, **f64)))
    neuron_pairs: list[_NeuronPair] = []
    for arm in stability_arms:
        for s1, s2 in seed_pairs:
            if (arm.name, s1) in weights and (arm.name, s2) in weights:
                n_neurons = 2 * g.d_head + arm.extra_neurons
                neuron_pairs.append(_NeuronPair(arm.name, s1, s2, {
                    side: ActivationCorrelation(n_heads[side], n_neurons, n_neurons, dev) for side in "qk"}))
    f_records, f_keys, f_skipped = _f_plan(cfg, seeds, weights, blocks, unavailable, g.q_to_k)
    partial = sorted({(rec[f"seed_{x}"], rec["draw"]) for rec in f_records if rec["kind"] == "neighbors"
                      for x in "ab" if rec[f"unmatched_{x}"]["q"] or rec[f"unmatched_{x}"]["k"]})
    if partial:
        log(f"compare: neighbour draws (seed, draw) {partial} have dense blocks without a set; their F leaves those "
            "blocks out (unmatched_a, unmatched_b in f_comparisons)")
    f_masks: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}
    for key in dict.fromkeys(k for pair in f_keys for k in pair):
        kind, arm, seed, draw = key
        if kind == "block":
            f_masks[key] = tuple(blocks[arm, seed]["dense"][side].to(dev) for side in "qk")
        elif kind == "neighbors":
            f_masks[key] = tuple(blocks[arm, seed]["nb"][side][draw].to(dev) for side in "qk")
    n_f_docs = int(ids.shape[0])
    f_job = _FJob(f_keys, _f_schedule(f_records, f_keys), f_masks,
                  np.zeros((len(f_records), len(F_SUM_NAMES), len(F_SPLIT_NAMES), n_f_docs), dtype=np.float64),
                  np.zeros((len(f_records), len(F_SUM_NAMES), n_f_docs, g.n_q_heads), dtype=np.float64))
    if entities or neuron_pairs or f_records:
        with measurement_mode():
            _model_pass(sess, ids, entities, map_pairs, neuron_pairs, weights, f_job)

    nan = float("nan")
    entity_rows = []
    for ent in entities:
        part_sq = ent.acc.sum_sq.sum(0)  # [Hq] sum(c_part^2); 0 = the entity has no dense part in this head
        defined = (part_sq > 0) & (ent.full_sq > 0)
        row = {"kind": ent.kind, "arm": ent.arm, "seed": ent.seed, "rank": ent.rank,
               "r2_dist": ent.acc.r2().tolist(),
               "cov_share": torch.where(defined, ent.part_full / ent.full_sq.clamp_min(1e-300),
                                        torch.full_like(ent.full_sq, nan)).cpu().tolist()}
        if ent.kind == "block":
            dense = blocks[ent.arm, ent.seed]["dense"]
            row["n_dense_q"], row["n_dense_k"] = dense["q"].sum(1).tolist(), dense["k"].sum(1).tolist()
        entity_rows.append(row)
    for pair in map_pairs:
        a, b = entities[pair.a], entities[pair.b]
        root_a, root_b = a.acc.sum_sq.sum(0).sqrt(), b.acc.sum_sq.sum(0).sqrt()  # [Hq]; 0 = no dense part
        empty_a, empty_b = root_a == 0, root_b == 0
        cos = pair.gram / root_a.clamp_min(1e-300)[:, None] / root_b.clamp_min(1e-300)[None, :]
        undefined = torch.where(empty_a[:, None] & empty_b[None, :], torch.full_like(cos, nan), torch.zeros_like(cos))
        cos = torch.where(~empty_a[:, None] & ~empty_b[None, :], cos, undefined)
        add(pair.kind, "both", b.rank, a.arm, a.seed, b.arm, b.seed, cos, empty_a, empty_b)
    for pair in neuron_pairs:
        is_budget = bool(budget_arms) and pair.arm == budget_arms[0].name
        have_masks = is_budget and (pair.arm, pair.seed_a) in blocks and (pair.arm, pair.seed_b) in blocks
        for side in "qk":
            acc = pair.corr[side]
            dense = [blocks[pair.arm, s]["dense"][side].to(dev) for s in (pair.seed_a, pair.seed_b)] \
                if have_masks else [None, None]
            stats = match_neurons(acc.corr(), acc.fire_a > 0, acc.fire_b > 0, *dense)
            extra = {"threshold": MATCH_CORR, "n_tokens": acc.n,
                     **{key: value for key, value in stats.items() if key not in ("matched_head", "dense")},
                     "dense": stats["dense"] if have_masks else
                     {"skipped": "no usable decomposition (see missing, rejected)" if is_budget else
                      "not a budget arm"}}
            H = n_heads[side]
            sim = torch.full((H, H), nan, dtype=torch.float64)
            sim[torch.arange(H), torch.arange(H)] = stats["matched_head"].cpu()
            add("neuron_match", side, None, pair.arm, pair.seed_a, pair.arm, pair.seed_b, sim,
                (acc.fire_a == 0).all(1), (acc.fire_b == 0).all(1), extra)
    f_comparisons = [{**rec, "f": f_value(f_job.sums[j]), "f_early": f_value(f_job.sums[j, :, 0]),
                      "f_late": f_value(f_job.sums[j, :, 1])} for j, rec in enumerate(f_records)]

    # ------------------------------------------------------------------ outputs
    sim_all = np.full((len(records), g.n_q_heads, g.n_q_heads), np.nan, dtype=np.float32)
    empty_all = np.zeros((2, len(records), g.n_q_heads), dtype=bool)
    for i, (sim, empty) in enumerate(zip(sims, empties, strict=True)):
        sim_all[i, : sim.shape[0], : sim.shape[1]] = sim
        empty_all[:, i, : sim.shape[0]] = empty
    groups: dict[tuple, list[int]] = {}
    for i, rec in enumerate(records):
        groups.setdefault((rec["kind"], rec["side"], rec["rank"], rec["arm_a"], rec["arm_b"]), []).append(i)
    summary = [{"kind": kind, "side": side, "rank": rank, "arm_a": arm_a, "arm_b": arm_b, "n_records": len(rows),
                "n_one_empty": sum(records[i]["n_one_empty"] for i in rows),
                "n_both_empty": sum(records[i]["n_both_empty"] for i in rows),
                **_null_summary([sims[i] for i in rows])}
               for (kind, side, rank, arm_a, arm_b), rows in groups.items()]
    n_records = dict(sorted(Counter(rec["kind"] for rec in records).items()))
    paths.compare_json.unlink(missing_ok=True)
    atomic_save_npz(
        paths.compare_npz, f_sums=f_job.sums, f_sums_head=f_job.sums_head, sim=sim_all, record_empty_a=empty_all[0],
        record_empty_b=empty_all[1],
        record_kind=np.array([rec["kind"] for rec in records], dtype=str),
        record_side=np.array([rec["side"] for rec in records], dtype=str),
        record_rank=np.array([-1 if rec["rank"] is None else rec["rank"] for rec in records], dtype=np.int16),
        record_arm_a=np.array([rec["arm_a"] for rec in records], dtype=str),
        record_seed_a=np.array([rec["seed_a"] for rec in records], dtype=np.int32),
        record_arm_b=np.array([rec["arm_b"] for rec in records], dtype=str),
        record_seed_b=np.array([rec["seed_b"] for rec in records], dtype=np.int32),
        record_n_heads=np.array([sim.shape[0] for sim in sims], dtype=np.int16),
        entity_kind=np.array([row["kind"] for row in entity_rows], dtype=str),
        entity_arm=np.array([row["arm"] for row in entity_rows], dtype=str),
        entity_seed=np.array([row["seed"] for row in entity_rows], dtype=np.int32),
        entity_r2_dist=np.array([row["r2_dist"] for row in entity_rows], dtype=np.float32).reshape(-1, g.n_q_heads),
        entity_cov_share=np.array([row["cov_share"] for row in entity_rows], dtype=np.float32).reshape(-1, g.n_q_heads),
    )
    write_json(paths.compare_json, {
        **sess.stamp(), "seeds": seeds, "primary_tau": cfg.eval.dense_primary, "ridge_rel": RIDGE_REL,
        "match_corr": MATCH_CORR,
        "arms": {"budget": [a.name for a in budget_arms], "path": [a.name for a in path_arms],
                 "bias_only": [a.name for a in bias_arms], "neuron_stability": [a.name for a in stability_arms]},
        "function_pass": {"n_docs": int(ids.shape[0]), "seq_len": T, "window_offset": 0, "min_query_pos": mq,
                          "fold_rule": FOLD_RULE, "n_entities": len(entities)},
        "inputs": inputs, "xstats_sha256": xstats_sha, "missing": missing, "rejected": rejected,
        "f_docs": n_f_docs, "f_split_pos": F_SPLIT_POS, "f_comparisons": f_comparisons, "f_skipped": f_skipped,
        "no_common_rank": no_common_rank, "entities": entity_rows, "records": records,
        "summary": summary, "n_records": n_records, "caveats": {"write_block_path": WRITE_CAVEAT},
        "compare_npz_sha256": sha256_file(paths.compare_npz), "timing_s": time.time() - t0})
    return _stage_summary(read_json(paths.compare_json), paths, skipped=False, not_planned=not_planned)
