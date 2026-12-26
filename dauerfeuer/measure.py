"""Shared measurement numerics.  Every stage that reports a KL uses these functions.

Rules (from the brief's controls):

* the model runs in float32 for every measurement (no autocast);
* KL divergences are computed in float64 from logits via ``log_softmax``;
* all quantities are in nats.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Callable, Iterator

import numpy as np
import torch
import torch.nn as nn

from . import precision
from .adapters.base import AttentionAdapter
from .utils import atomic_save_npz, log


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


def _xstats_record(adapter: AttentionAdapter, ids: torch.Tensor) -> dict[str, np.ndarray]:
    """What layer-input statistics are computed from, as stored next to them: ``ids_sha256``
    (SHA-256 of the token ids as int64 in C order), ``ids_shape`` (the hash alone does not tell
    how the tokens are cut into sequences), ``layer`` (the adapter's layer index) and
    ``geometry`` (the adapter's ``Geometry`` as JSON with sorted keys)."""
    tokens = np.ascontiguousarray(ids.detach().cpu().numpy(), dtype=np.int64)
    return {"ids_sha256": np.asarray(hashlib.sha256(tokens.tobytes()).hexdigest()),
            "ids_shape": np.asarray(tokens.shape, dtype=np.int64),
            "layer": np.asarray(adapter.geometry.layer, dtype=np.int64),
            "geometry": np.asarray(json.dumps(dataclasses.asdict(adapter.geometry), sort_keys=True))}


def _xstats_stale(stored: dict[str, np.ndarray], record: dict[str, np.ndarray]) -> str | None:
    """Why the statistics ``stored`` (the arrays of a statistics file) are not those of
    ``record``, or None when they are."""
    missing = [key for key in ("mean", "cov", "n", *record) if key not in stored]
    if missing:
        return (f"the file lacks {', '.join(missing)} (written before the token ids and the layer were "
                "recorded, or incomplete)")
    reasons = []
    if str(stored["ids_sha256"]) != str(record["ids_sha256"]):
        reasons.append(f"token ids with SHA-256 {str(stored['ids_sha256'])[:12]}... on file, "
                       f"{str(record['ids_sha256'])[:12]}... now")
    for key, what in (("ids_shape", "token ids of shape"), ("layer", "layer")):
        if stored[key].tolist() != record[key].tolist():
            reasons.append(f"{what} {stored[key].tolist()} on file, {record[key].tolist()} now")
    try:
        old = json.loads(str(stored["geometry"]))
    except ValueError:
        old = {}
    new = json.loads(str(record["geometry"]))
    changed = [f"{key} {old.get(key)!r} on file, {value!r} now" for key, value in new.items()
               if key != "layer" and old.get(key) != value]
    if changed:
        reasons.append("geometry: " + ", ".join(changed))
    return "; ".join(reasons) or None


def _read_arrays(path: Path) -> dict[str, np.ndarray]:
    """Every array of the npz archive ``path``; ValueError where the file holds anything else."""
    loaded = np.load(path)
    if not isinstance(loaded, np.lib.npyio.NpzFile):
        raise ValueError("the file holds a single array, not an npz archive")
    with loaded:
        arrays = {k: loaded[k] for k in loaded.files}
    odd = [k for k, v in arrays.items() if not isinstance(v, np.ndarray)]
    if odd:
        raise ValueError(f"the archive holds {', '.join(odd)} as raw bytes, not as arrays")
    return arrays


def load_or_compute_xstats(path: str | Path, model: nn.Module, adapter: AttentionAdapter,
                           ids: torch.Tensor, batch: int = 8) -> dict[str, np.ndarray]:
    """Layer-input statistics of ``ids`` (``compute_xstats``), kept in the file ``path`` together
    with what they were computed from (``_xstats_record``).  A file computed from other token
    ids, of another layer or adapter geometry, without that record (written by an earlier
    version) or that cannot be read (truncated, not an npz archive, ...) is computed again and
    overwritten, with a log line saying why.  They are computed in the measurement mode
    (``precision.measurement_mode``: IEEE float32 products, no autocast), whatever float32
    precision the caller has set, so the file holds the same numbers for every caller.

    Returns the arrays of the file: ``mean``, ``cov``, ``n`` and the record."""
    path = Path(path)
    record = _xstats_record(adapter, ids)
    if path.exists():
        try:
            stored = _read_arrays(path)
        except Exception as error:  # a cache: whatever keeps the file from being read, it is computed again
            why = f"the file cannot be read ({type(error).__name__}: {error})"
        else:
            why = _xstats_stale(stored, record)
            if why is None:
                return stored
        log(f"layer-input statistics in {path} are computed again: {why}")
    with precision.measurement_mode():
        stats = {**compute_xstats(model, adapter, ids, batch), **record}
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


# ---------------------------------------------------------------------------- cell models of centred maps
# A score map is "explained by the relative distance alone" if score[t, s] = f(t - s) + g(t): the
# softmax ignores the per-query constant g(t).  The maps are centred per query over their
# admissible keys, so the model has to be fitted through that centring: a model with one mean
# per distance of the CENTRED map cannot represent the t-dependent mean of f over the keys of
# query t, and gives less than 1 for a head that depends on the distance only (the broader its
# profile, the less).  The functions below fit "one value per cell (e.g. distance) plus one
# constant per query" by least squares from per-cell sums of the centred maps.
def cell_gram(w: np.ndarray) -> np.ndarray:
    """Gram matrix ``G`` ``[K, K]`` (float64) of a cell model fitted to per-query centred maps.

    ``w`` ``[n_queries, K]``: number of admissible entries of each query in each cell.  With
    ``D`` the indicator from admissible entries to cells and ``C`` the per-query centring over
    the admissible keys, the centred prediction of cell values ``f`` is ``C D f``; for a map
    ``c`` that is already centred, ``|c - C D f|^2 = |c|^2 - 2 f . (D^T c) + f^T G f`` with

        ``G = D^T C D = sum_t [diag(w_t) - w_t w_t^T / n_t]``,  ``n_t = sum_k w_t[k]``.

    Queries without admissible entries add nothing."""
    w = np.asarray(w, dtype=np.float64)
    if w.ndim != 2 or (w < 0).any():
        raise ValueError(f"w must be a non-negative matrix [n_queries, K], got shape {w.shape}")
    n = w.sum(1)
    w, n = w[n > 0], n[n > 0]
    return np.diag(w.sum(0)) - (w / n[:, None]).T @ w


def gram_pinv(G: np.ndarray, rel_cutoff: float = 1e-10) -> np.ndarray:
    """Pseudo-inverse of the symmetric positive semi-definite ``G``.  Eigenvalues below
    ``rel_cutoff`` times the largest count as zero: those directions are constants per query
    (one per connected group of cells) and cells without any admissible entry; along them the
    centred prediction does not change, so the fit does not depend on how they are resolved."""
    G = np.asarray(G, dtype=np.float64)
    if G.ndim != 2 or G.shape[0] != G.shape[1]:
        raise ValueError(f"G must be square, got shape {G.shape}")
    lam, U = np.linalg.eigh((G + G.T) / 2)
    top = float(lam.max()) if lam.size else 0.0
    if top <= 0:
        return np.zeros_like(G)
    keep = lam > rel_cutoff * top
    return (U[:, keep] / lam[keep]) @ U[:, keep].T


def distance_cells(mask: np.ndarray | torch.Tensor) -> np.ndarray:
    """``w`` ``[T, T]`` for the cells "distance ``t - s``": ``w[t, d]`` = admissible entries of
    query ``t`` at distance ``d``.  ``mask`` ``[T, T]`` bool (rows = query ``t``, columns = key
    ``s``); entries with ``s > t`` must not be admissible."""
    m = mask.detach().cpu().numpy() if isinstance(mask, torch.Tensor) else np.asarray(mask)
    if m.ndim != 2 or m.shape[0] != m.shape[1] or m.dtype != np.bool_:
        raise ValueError("mask must be a square bool matrix [T, T]")
    t_idx, s_idx = np.nonzero(m)
    if (s_idx > t_idx).any():
        raise ValueError("mask admits keys after the query (s > t)")
    T = m.shape[0]
    w = np.zeros((T, T), dtype=np.float64)
    np.add.at(w, (t_idx, t_idx - s_idx), 1.0)
    return w


def sink_cells(mask: np.ndarray | torch.Tensor) -> np.ndarray:
    """``w`` ``[T, 2T]`` for "distance profile for the keys ``s >= 1`` plus one value per query
    for the sink key ``s = 0``": cell ``d < T`` = distance ``d`` at a key ``s >= 1``, cell
    ``T + t`` = the sink entry of query ``t``."""
    m = mask.detach().cpu().numpy() if isinstance(mask, torch.Tensor) else np.asarray(mask)
    if m.ndim != 2 or m.shape[0] != m.shape[1] or m.dtype != np.bool_:
        raise ValueError("mask must be a square bool matrix [T, T]")
    t_idx, s_idx = np.nonzero(m)
    if (s_idx > t_idx).any():
        raise ValueError("mask admits keys after the query (s > t)")
    T = m.shape[0]
    w = np.zeros((T, 2 * T), dtype=np.float64)
    other = s_idx >= 1
    np.add.at(w, (t_idx[other], (t_idx - s_idx)[other]), 1.0)
    np.add.at(w, (t_idx[~other], T + t_idx[~other]), 1.0)
    return w


def cv_r2_cells(sums: np.ndarray | torch.Tensor, sum_sq: np.ndarray | torch.Tensor,
                n_docs: np.ndarray | torch.Tensor, G: np.ndarray, G_pinv: np.ndarray | None = None
                ) -> np.ndarray:
    """2-fold cross-validated R2 of "one value per cell plus one constant per query" for maps
    that are centred per query over their admissible keys.

    ``sums`` ``[2, *lead, K]``: per fold, the sums over documents of the centred map over the
    admissible entries of each cell (``D^T c``); ``sum_sq`` ``[2, *lead]``: per fold, the sum
    of squares of the centred maps over the admissible entries; ``n_docs`` ``[2]``: documents
    per fold, each with the admissible entries that ``G`` (:func:`cell_gram`) describes.  The
    cell values fitted on one fold, ``f_O = G^+ sums[O] / n_docs[O]``, are evaluated on the
    other: ``SSE_F = sum_sq[F] - 2 f_O . sums[F] + n_docs[F] f_O^T G f_O``.  Returns
    ``1 - (SSE_0 + SSE_1) / (sum_sq[0] + sum_sq[1])`` with shape ``lead`` (float64); NaN where
    a fold has no document or the maps vanish."""
    to_np = (lambda a: a.detach().double().cpu().numpy()) if isinstance(sums, torch.Tensor) else np.asarray
    b = np.asarray(to_np(sums), dtype=np.float64)
    ss = np.asarray(sum_sq.detach().double().cpu().numpy() if isinstance(sum_sq, torch.Tensor) else sum_sq,
                    dtype=np.float64)
    nd = np.asarray(n_docs.detach().double().cpu().numpy() if isinstance(n_docs, torch.Tensor) else n_docs,
                    dtype=np.float64)
    K = G.shape[0]
    if b.shape[0] != 2 or b.shape[-1] != K or ss.shape != b.shape[:-1] or nd.shape != (2,):
        raise ValueError(f"shapes do not fit: sums {b.shape}, sum_sq {ss.shape}, n_docs {nd.shape}, G {G.shape}")
    sst = ss.sum(0)
    if (nd <= 0).any():
        return np.full(sst.shape, np.nan)
    Gp = gram_pinv(G) if G_pinv is None else G_pinv
    sse = np.zeros_like(sst)
    for f in (0, 1):
        o = 1 - f
        fit = b[o] @ Gp / nd[o]
        sse += ss[f] - 2.0 * (fit * b[f]).sum(-1) + nd[f] * ((fit @ G) * fit).sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(sst > 0, 1.0 - sse / np.where(sst > 0, sst, 1.0), np.nan)


def factor_gram(mask: np.ndarray | torch.Tensor, factors: list[tuple[np.ndarray, int]]) -> np.ndarray:
    """Gram matrix ``G`` (float64) of an additive model with several factors, fitted to maps
    centred per query over their admissible keys.

    ``mask`` ``[T, T]`` bool (rows = query ``t``, columns = key ``s``); ``factors``: one pair
    (int array ``[T, T]``, ``K_i``) per factor giving the cell of each entry within that factor
    (e.g. the distance ``t - s``, or the key position ``s``) and its number of cells.  The
    model gives every admissible entry the sum of one value per factor, plus a constant per
    query; its cells are the cells of all factors in order (offsets ``K_0, K_0 + K_1, ...``).
    With ``D`` [entries, sum K_i] (one 1 per factor in every row) and ``C`` the per-query
    centring, ``G = D^T C D = sum_t (D_t^T D_t - u_t u_t^T / n_t)``, ``u_t = D_t^T 1``.  With
    one factor this is :func:`cell_gram`.  Sums of the centred maps for
    :func:`cv_r2_cells` are the per-cell sums of every factor, concatenated in the same order."""
    m = mask.detach().cpu().numpy() if isinstance(mask, torch.Tensor) else np.asarray(mask)
    if m.ndim != 2 or m.shape[0] != m.shape[1] or m.dtype != np.bool_:
        raise ValueError("mask must be a square bool matrix [T, T]")
    t_idx, s_idx = np.nonzero(m)
    if (s_idx > t_idx).any():
        raise ValueError("mask admits keys after the query (s > t)")
    T = m.shape[0]
    cols, offset = [], 0
    for f, k in factors:
        f = np.asarray(f)
        if f.shape != (T, T) or not np.issubdtype(f.dtype, np.integer):
            raise ValueError("every factor must be an int array [T, T]")
        if t_idx.size and (f[m].min() < 0 or f[m].max() >= k):
            raise ValueError(f"cells of a factor must lie in [0, {k})")
        cols.append(f[t_idx, s_idx] + offset)
        offset += int(k)
    K = offset
    G = np.zeros((K, K), dtype=np.float64)
    for ci in cols:
        for cj in cols:
            np.add.at(G, (ci, cj), 1.0)
    U = np.zeros((T, K), dtype=np.float64)
    for ci in cols:
        np.add.at(U, (t_idx, ci), 1.0)
    n = m.sum(1).astype(np.float64)
    keep = n > 0
    G -= (U[keep] / n[keep, None]).T @ U[keep]
    return G
