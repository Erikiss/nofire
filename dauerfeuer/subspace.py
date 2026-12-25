"""Do separately trained arms and seeds find the same dense subspace?

The brief: "does the dense path of Arm 4 learn the same reading / writing subspace as the
dense block of Arm 2, and does every seed find it again?"

Arms are trained separately and their neurons do not correspond, so nothing here subtracts
weights.  Entities, per seed:

* the **block** of a budget arm: its dense neurons (primary threshold) with the reduced-rank
  reading directions fitted by the decomposition stage;
* the **path** of an arm with a dense path (static bias + low-rank map), and the **bias** of an
  arm with a static bias only.

Comparisons, each per head with a null distribution from mismatched heads (head ``h`` of the
first entity against every head ``h' != h`` of the second):

1. reading subspaces, offline: canonical correlations between two sets of reading directions
   under the covariance of the layer input (:func:`read_similarity`), and the Euclidean variant;
2. function: cosine between the centred "dense part" score maps of two entities, where the
   dense part of an arm is its score map minus the map with the dense part removed on both
   sides at the arm's own forward-pass denominators (:func:`dense_part_scores`);
3. neuron-level seed stability (the source's metric): a neuron is matched if its best Pearson
   correlation with a neuron of the same head in the other seed exceeds 0.7;
4. writing directions of block and path in raw q/k coordinates (secondary, see ``WRITE_CAVEAT``).
"""

from __future__ import annotations

import itertools
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import measure
from .adapters import AttentionAdapter
from .adapters.base import Geometry
from .characterize import FOLD_RULE, DistanceR2, exact_matmul, stale_stamp
from .config import ArmSpec, ExperimentCfg
from .neurons import FoldedQK, load_folded
from .paths import RunPaths
from .session import Session
from .utils import atomic_save_npz, log, read_json, sha256_file, write_json

RIDGE_REL = 1e-8  # relative ridge of the canonical-correlation whitening (rows scaled to unit variance first)
MATCH_CORR = 0.7  # a neuron is "matched" if its best correlation in the other seed exceeds this
WRITE_CAVEAT = ("raw q/k coordinates of separately trained arms are comparable only up to the transformations "
                "that leave the scores unchanged; secondary number")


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


def _load_block(path: Path, cfg: ExperimentCfg, n_heads: dict[str, int], d_model: int, d_head: int) -> dict:
    """Decomposition outputs of one budget arm: reading directions ``A[side, r]`` ``[H, r, d_model]``
    and writing directions ``V[side, r]`` ``[H, d_head, r]`` (float64) for every rank of
    ``cfg.eval.rrr_ranks``, and the dense masks ``dense[side]`` ``[H, M]`` of the primary threshold."""
    taus = cfg.eval.dense_thresholds
    out: dict = {"A": {}, "V": {}, "dense": {}}
    with np.load(path) as f:
        def read(key: str, shape: tuple) -> np.ndarray:
            if key not in f.files:
                raise KeyError(f"{path} lacks the array {key!r}")
            arr = f[key]
            if arr.ndim != len(shape) or any(
                    want is not None and got != want for got, want in zip(arr.shape, shape, strict=True)):
                raise ValueError(f"{path}: {key} has shape {arr.shape}, expected {shape} (None = any)")
            return arr

        for side, H in n_heads.items():
            mask = read(f"dense_mask_{side}", (len(taus), H, None))
            if mask.dtype != np.bool_:
                raise ValueError(f"{path}: dense_mask_{side} must be bool, got {mask.dtype}")
            out["dense"][side] = torch.from_numpy(mask[taus.index(cfg.eval.dense_primary)].copy())
            for r in cfg.eval.rrr_ranks:
                out["A"][side, r] = torch.from_numpy(read(f"rrr_A_{side}_r{r}", (H, r, d_model)).astype(np.float64))
                out["V"][side, r] = torch.from_numpy(read(f"rrr_V_{side}_r{r}", (H, d_head, r)).astype(np.float64))
    return out


def _input_path(paths: RunPaths, item: dict) -> Path:
    """File of an entry of the ``inputs`` or ``missing`` list."""
    seed, arm = int(item["seed"]), item["arm"]
    return paths.weights(seed, arm) if item["file"] == "weights" else paths.decompose_npz(seed, arm)


def _check_block_weights(paths: RunPaths, seed: int, arm: str, weights_sha: str | None) -> None:
    """The dense masks of a decomposition index the neurons of the weights it was computed
    from.  The decomposition stage records the SHA-256 of those weights in its JSON
    (``weights_sha256``); where that record exists it must be the weights file compared here."""
    json_path = paths.decompose_json(seed, arm)
    if weights_sha is None or not json_path.exists():
        return
    recorded = read_json(json_path).get("weights_sha256")
    if recorded is not None and recorded != weights_sha:
        raise RuntimeError(f"the decomposition of seed {seed}, arm {arm} in {json_path} was computed from other "
                           "weights than are there now; rerun the decomposition")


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


@torch.no_grad()
def _model_pass(sess: Session, ids: torch.Tensor, entities: list[_Entity], map_pairs: list[_MapPair],
                neuron_pairs: list[_NeuronPair], weights: dict[tuple[str, int], FoldedQK]) -> None:
    """One document at a time: dense-part maps of every entity, their products for every pair
    of entities, and the activation moments for the neuron matching.

    Memory per document: one centred map ``[T - min_query_pos, Hq, T]`` float32 per entity
    (64 MB at 16 heads x 1,024 tokens) plus four transient maps of that size."""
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
        if (i + 1) % 8 == 0 or i + 1 == ids.shape[0]:
            log(f"compare: {i + 1}/{ids.shape[0]} documents")


# ---------------------------------------------------------------------------- stage
def run_comparison(sess: Session, seeds: list[int] | None = None, force: bool = False) -> dict:
    """Compare dense blocks, dense paths and neurons across arms and seeds.

    Arms from the config: budget arms (``budget_from``), path arms (``dense_rank > 0``),
    bias-only arms (``static_bias`` without a low-rank map); neuron stability uses the first arm
    with a per-neuron cap and the first budget arm.  Weights or decomposition files that do not
    exist are listed under ``missing`` and everything that needs them is left out.

    Record kinds (``side`` q / k, or ``both`` for score maps).  A head is "empty" for an entity
    if it has nothing to compare: no reading / writing direction that reads anything (e.g. a
    block without dense neurons), an identically zero dense-part map, no neuron that fires.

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

    Writes ``sess.paths.compare_npz``: ``sim`` float32 ``[n_records, Hq, Hq]`` (the
    head-by-head matrix of every record, NaN padded), ``record_empty_a`` / ``record_empty_b``
    bool ``[n_records, Hq]`` (empty heads, False padded) with the identifying ``record_*``
    arrays, and ``entity_*`` arrays; then ``sess.paths.compare_json``: stamp, settings,
    ``seeds``, ``inputs`` (SHA-256 of every weights and decomposition file read) and
    ``xstats_sha256``, ``missing``, ``entities`` (per function entity and query head:
    ``r2_dist`` of its dense-part map, ``cov_share`` = ``sum(c_part * c_full) / sum(c_full^2)``
    (NaN where the entity has no dense part), dense-neuron counts of a block), ``records``
    (see :func:`comparison_record`), ``summary`` (matched values against the pooled null of
    the records with the same kind, side, rank and arms ``arm_a``, ``arm_b``, with the summed
    ``n_one_empty`` and ``n_both_empty``), ``n_records`` per kind and ``compare_npz_sha256``.
    The JSON marks a complete result: it is removed before a new NPZ is written.

    Seeds are taken in the order of the config, whatever the order of ``seeds``.  The function
    pass needs ``block_docs`` evaluation windows (a ``ValueError`` if the token pool holds
    fewer).  Existing outputs are returned unchanged unless ``force`` -- but only if they were
    computed for this session's config and token pool, on ``block_docs`` documents, from the
    input files that are there now (a file that was removed since does not count) and the NPZ
    next to them is the one the JSON records (where it records one); otherwise a
    ``RuntimeError`` asks for ``force=True``.
    Without ``force`` they are recomputed if they do not cover the requested seeds or if an
    input that was missing when they were written exists now; such a recomputation keeps the
    seeds the stored comparison already covers and is refused (``RuntimeError``) if it would
    drop comparisons because files they were computed from are gone.  ``force`` computes
    exactly the requested seeds from what is there.  Memory of the model pass grows with the
    number of function entities (see :func:`_model_pass`)."""
    cfg, paths = sess.cfg, sess.paths
    seeds = list(cfg.seeds) if seeds is None else [int(s) for s in seeds]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError(f"seeds must be a non-empty list of distinct seeds, got {seeds}")
    if paths.compare_json.exists() and paths.compare_npz.exists() and not force:
        old = read_json(paths.compare_json)
        problems = [f"{item} differs" for item in stale_stamp(sess, old) + _changed_inputs(paths, old)]
        if old["function_pass"]["n_docs"] != cfg.eval.block_docs:
            problems.append(f"function pass on {old['function_pass']['n_docs']} documents instead of block_docs "
                            f"{cfg.eval.block_docs}")
        if old.get("compare_npz_sha256") not in (None, sha256_file(paths.compare_npz)):
            problems.append(f"{paths.compare_npz.name} is not the file {paths.compare_json.name} was written with")
        if problems:
            raise RuntimeError(f"the comparison in {paths.compare_json} does not stand for the inputs that are there "
                               f"now ({'; '.join(problems)}); rerun with force=True")
        appeared = [item for item in old["missing"] if _input_path(paths, item).exists()]
        if set(seeds) <= set(old["seeds"]) and not appeared:
            return {"skipped": True, "compare_json": str(paths.compare_json), "compare_npz": str(paths.compare_npz),
                    "seeds": old["seeds"], "n_records": old["n_records"], "missing": old["missing"]}
        gone = [item for item in old["inputs"] if not _input_path(paths, item).exists()]
        if gone:
            raise RuntimeError(
                f"the comparison in {paths.compare_json} (seeds {old['seeds']}) does not cover what is asked for now, "
                f"but {len(gone)} of the files it was computed from are gone (e.g. {gone[0]['file']} of seed "
                f"{gone[0]['seed']}, arm {gone[0]['arm']}): recomputing would drop their comparisons; rerun with "
                "force=True to do that")
        log(f"compare: stored comparison (seeds {old['seeds']}) is out of date: seeds {seeds} requested, "
            f"{len(appeared)} inputs appeared; recomputing for all of these seeds")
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
    budget_arms = [a for a in cfg.arms if a.budget_from]
    path_arms = [a for a in cfg.arms if a.dense_rank > 0]
    bias_arms = [a for a in cfg.arms if a.static_bias and a.dense_rank == 0]
    cap_arm = next((a for a in cfg.arms if a.rate_cap is not None), None)
    stability_arms = [a for a in (cap_arm, budget_arms[0] if budget_arms else None) if a is not None]
    seed_pairs = list(itertools.combinations(seeds, 2))

    # ------------------------------------------------------------------ inputs
    inputs: list[dict] = []
    missing: list[dict] = []
    weights: dict[tuple[str, int], FoldedQK] = {}
    weights_sha: dict[tuple[str, int], str] = {}
    blocks: dict[tuple[str, int], dict] = {}
    needed = {a.name: a for a in budget_arms + path_arms + bias_arms + stability_arms}
    for seed in seeds:
        for name, spec in needed.items():
            path = paths.weights(seed, name)
            if path.exists():
                weights_sha[name, seed] = sha256_file(path)
                inputs.append({"seed": seed, "arm": name, "file": "weights", "sha256": weights_sha[name, seed]})
                weights[name, seed] = load_folded(str(path), dev)[0]
                _check_weights(weights[name, seed], spec, g, seed)
            else:
                missing.append({"seed": seed, "arm": name, "file": "weights"})
        for arm in budget_arms:
            path = paths.decompose_npz(seed, arm.name)
            if path.exists():
                inputs.append({"seed": seed, "arm": arm.name, "file": "decompose_npz", "sha256": sha256_file(path)})
                blocks[arm.name, seed] = _load_block(path, cfg, n_heads, g.d_model, g.d_head)
                for side, dense in blocks[arm.name, seed]["dense"].items():
                    if dense.shape[1] != 2 * g.d_head + arm.extra_neurons:
                        raise ValueError(f"{path}: dense_mask_{side} covers {dense.shape[1]} neurons, arm {arm.name} "
                                         f"has {2 * g.d_head + arm.extra_neurons}")
                _check_block_weights(paths, seed, arm.name, weights_sha.get((arm.name, seed)))
            else:
                missing.append({"seed": seed, "arm": arm.name, "file": "decompose_npz"})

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

    # ------------------------------------------------------------------ (2) function, (3) neurons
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
    if entities or neuron_pairs:
        with exact_matmul():
            _model_pass(sess, ids, entities, map_pairs, neuron_pairs, weights)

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
                     {"skipped": "decomposition file missing" if is_budget else "not a budget arm"}}
            H = n_heads[side]
            sim = torch.full((H, H), nan, dtype=torch.float64)
            sim[torch.arange(H), torch.arange(H)] = stats["matched_head"].cpu()
            add("neuron_match", side, None, pair.arm, pair.seed_a, pair.arm, pair.seed_b, sim,
                (acc.fire_a == 0).all(1), (acc.fire_b == 0).all(1), extra)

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
        paths.compare_npz, sim=sim_all, record_empty_a=empty_all[0], record_empty_b=empty_all[1],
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
        "inputs": inputs, "xstats_sha256": xstats_sha, "missing": missing, "no_common_rank": no_common_rank,
        "entities": entity_rows, "records": records,
        "summary": summary, "n_records": n_records, "caveats": {"write_block_path": WRITE_CAVEAT},
        "compare_npz_sha256": sha256_file(paths.compare_npz), "timing_s": time.time() - t0})
    return {"skipped": False, "compare_json": str(paths.compare_json), "compare_npz": str(paths.compare_npz),
            "seeds": seeds, "n_records": n_records, "missing": missing}
