"""Reduced-rank regression of a block output on the layer input, from sufficient statistics.

Model (row-vector convention, ``x`` in ``R^m``, ``y`` in ``R^d``)::

    y_hat = y_mean + (x - x_mean) @ B_r,        rank(B_r) <= r

Nothing in here sees data: the fit needs only the centred second moments ``cov_xx``,
``cov_xy`` and ``cov_yy``, which callers accumulate as raw sums and centre once.

Steps (identity metric):

1. ridge-regularised least squares ``B = (cov_xx + lam * I)^-1 cov_xy`` with
   ``lam = ridge_rel * trace(cov_xx) / m``;
2. covariance of the fitted values ``S = B^T cov_xx B``;
3. the rank-r solution keeps the fitted values' top-r principal directions ``V_r``
   (eigenvectors of ``S``, largest eigenvalues first): ``B_r = B V_r V_r^T``.  For
   ``ridge_rel = 0`` this is the minimiser of ``E ||y - y_hat||^2`` among all maps of rank r.

Because all ranks use columns of the same eigenvector matrix, the solutions are nested.
"""

from __future__ import annotations

from typing import Sequence

import torch

# A principal direction of the fitted values whose variance is below this fraction of the
# largest one carries no signal (eigh noise of a rank-deficient ``S``): it is returned as an
# exact zero row / column instead of an arbitrary direction.
NULL_EIG_REL = 1e-12
# Eigenvalues of a metric below this fraction of its largest eigenvalue are treated as zero
# when the metric's inverse square root is formed (pseudo-inverse).
METRIC_EIG_REL = 1e-10
# The regularised input covariance must not be worse conditioned than this (float64 keeps
# about three digits in the solve at this bound); otherwise the fit is refused.
MAX_CONDITION = 1e13


def _sym(a: torch.Tensor) -> torch.Tensor:
    return 0.5 * (a + a.T)


def _check_square(name: str, a: torch.Tensor, n: int) -> None:
    if a.ndim != 2 or a.shape != (n, n):
        raise ValueError(f"{name} must have shape [{n}, {n}], got {tuple(a.shape)}")


def _column_signs(V: torch.Tensor) -> torch.Tensor:
    """``[1, n]`` signs that make the largest-magnitude entry of every column of ``V``
    positive (eigenvectors are only defined up to sign; this makes the output reproducible)."""
    idx = V.abs().argmax(dim=0, keepdim=True)
    return torch.where(V.gather(0, idx) < 0, -1.0, 1.0).to(V.dtype)


@torch.no_grad()
def fit_rrr(cov_xx: torch.Tensor, cov_xy: torch.Tensor, cov_yy: torch.Tensor, ranks: Sequence[int],
            ridge_rel: float = 1e-6, metric: torch.Tensor | None = None) -> dict:
    """Reduced-rank regression of ``y`` on ``x`` from centred second moments.

    ``cov_xx`` ``[m, m]``, ``cov_xy`` ``[m, d]``, ``cov_yy`` ``[d, d]`` (float64): centred second
    moments ``E[(x - Ex)^T (x - Ex)]``, ``E[(x - Ex)^T (y - Ey)]``, ``E[(y - Ey)^T (y - Ey)]``
    over the same tokens.  ``ranks``: distinct integers in ``[1, min(m, d)]``.

    Returns ``{"A": {...}, "V": {...}, "r2": {...}}`` with one entry per rank ``r`` and one
    under the key ``"lin"``:

    ``A[r]`` ``[r, m]``, ``V[r]`` ``[d, r]``
        reading and writing directions of the rank-r map, so that
        ``y_hat = y_mean + ((x - x_mean) @ A[r].T) @ V[r].T``.  With the identity metric the
        columns of ``V[r]`` are orthonormal and ``V[r']`` (``r' < r``) are its first columns.
        A component whose eigenvalue is at most ``NULL_EIG_REL`` times the largest one (the
        fitted values span fewer than ``r`` directions) is an exact zero row of ``A`` and
        zero column of ``V``.
    ``A["lin"]`` ``[d, m]``, ``V["lin"]`` identity ``[d, d]``
        the full-rank ridge least-squares map ``B^T``.
    ``r2[r]``, ``r2["lin"]`` (Python floats)
        ``trace(V_r^T S V_r) / trace(cov_yy)`` and ``trace(S) / trace(cov_yy)``: variance of the
        fitted values kept by the map, relative to the variance of ``y``, on the tokens the
        moments come from.  For ``ridge_rel = 0`` this equals ``1 - E||y - y_hat||^2 /
        E||y - y_mean||^2``; a positive ridge makes it smaller than that by
        ``2 * lam * ||B V_r||_F^2 / trace(cov_yy)``.

    ``metric`` (``[d, d]``, symmetric positive semi-definite ``G``): the rank-r truncation
    minimises ``E ||(y - y_hat) G^(1/2)||^2`` instead.  ``V[r] = G^(-1/2) U_r`` and
    ``A[r] = (B G^(1/2) U_r)^T`` with ``U_r`` the top eigenvectors of ``G^(1/2) S G^(1/2)``
    (``G^(-1/2)`` is a pseudo-inverse); ``r2`` is then measured in the same metric,
    ``trace(U_r^T G^(1/2) S G^(1/2) U_r) / trace(G cov_yy)`` and ``trace(G S) / trace(G cov_yy)``.
    The ``"lin"`` map does not depend on the metric.

    If ``trace(cov_yy)`` is not positive (empty or constant block) all maps are zero and
    every ``r2`` is NaN.
    """
    for name, t in (("cov_xx", cov_xx), ("cov_xy", cov_xy), ("cov_yy", cov_yy)):
        if not isinstance(t, torch.Tensor) or t.dtype != torch.float64:
            raise TypeError(f"{name} must be a float64 tensor")
        if not bool(torch.isfinite(t).all()):
            raise ValueError(f"{name} contains non-finite values")
    if cov_xy.ndim != 2:
        raise ValueError(f"cov_xy must have shape [m, d], got {tuple(cov_xy.shape)}")
    m, d = cov_xy.shape
    _check_square("cov_xx", cov_xx, m)
    _check_square("cov_yy", cov_yy, d)
    ranks = [int(r) for r in ranks]
    if len(set(ranks)) != len(ranks):
        raise ValueError(f"ranks must be distinct, got {ranks}")
    for r in ranks:
        if not 1 <= r <= min(m, d):
            raise ValueError(f"rank {r} is outside [1, min(m, d) = {min(m, d)}]")
    if ridge_rel < 0:
        raise ValueError("ridge_rel must be >= 0")
    if metric is not None:
        if not isinstance(metric, torch.Tensor) or metric.dtype != torch.float64:
            raise TypeError("metric must be a float64 tensor")
        _check_square("metric", metric, d)
        if not bool(torch.isfinite(metric).all()):
            raise ValueError("metric contains non-finite values")
        if not torch.allclose(metric, metric.T, rtol=1e-10, atol=1e-12 * float(metric.abs().max())):
            raise ValueError("metric must be symmetric")
    dev = cov_xy.device
    eye_d = torch.eye(d, dtype=torch.float64, device=dev)
    nan = float("nan")

    if not float(torch.trace(cov_yy)) > 0.0:
        return {
            "A": {**{r: torch.zeros(r, m, dtype=torch.float64, device=dev) for r in ranks},
                  "lin": torch.zeros(d, m, dtype=torch.float64, device=dev)},
            "V": {**{r: torch.zeros(d, r, dtype=torch.float64, device=dev) for r in ranks}, "lin": eye_d},
            "r2": {**{r: nan for r in ranks}, "lin": nan},
        }

    lam = ridge_rel * float(torch.trace(cov_xx)) / m
    reg = _sym(cov_xx) + lam * torch.eye(m, dtype=torch.float64, device=dev)
    chol, info = torch.linalg.cholesky_ex(reg)
    pivots = chol.diagonal()
    # (max pivot / min pivot)^2 bounds the condition number from below; a factorisation that
    # "succeeds" on a singular matrix only through rounding has pivots at the noise level
    if int(info) != 0 or not float(pivots.min()) ** 2 > MAX_CONDITION ** -1 * float(pivots.max()) ** 2:
        raise ValueError("cov_xx + ridge is numerically singular (use a larger ridge_rel)")
    B = torch.cholesky_solve(cov_xy, chol)  # [m, d]
    S = _sym(B.T @ cov_xx @ B)  # covariance of the fitted values [d, d]

    if metric is None:
        target, denom = S, float(torch.trace(cov_yy))
        g_half = g_pinv_half = None
    else:
        gw, gv = torch.linalg.eigh(_sym(metric))
        if float(gw.min()) < -1e-10 * float(gw.abs().max()):
            raise ValueError("metric must be positive semi-definite")
        gw = gw.clamp_min(0.0)
        keep = gw > METRIC_EIG_REL * gw.max()
        g_half = (gv * gw.sqrt()) @ gv.T  # G^(1/2)
        g_pinv_half = (gv[:, keep] * gw[keep].rsqrt()) @ gv[:, keep].T  # pseudo-inverse of G^(1/2)
        target = _sym(g_half @ S @ g_half)
        denom = float(torch.trace(g_half @ cov_yy @ g_half))

    evals, evecs = torch.linalg.eigh(target)
    evals, evecs = evals.flip(0), evecs.flip(1)  # largest first
    live = (evals > NULL_EIG_REL * evals[0]) & (evals > 0)
    evals = evals * live
    evecs = evecs * live.to(evecs.dtype)
    read = B @ evecs if g_half is None else B @ (g_half @ evecs)  # [m, d]: column i reads component i
    write = evecs if g_pinv_half is None else g_pinv_half @ evecs  # [d, d]: column i writes component i
    sign = _column_signs(write)
    read, write = read * sign, write * sign

    def share(v: torch.Tensor) -> float:
        return float(v) / denom if denom > 0 else nan

    out: dict = {"A": {}, "V": {}, "r2": {}}
    for r in ranks:
        out["A"][r] = read[:, :r].T.contiguous()
        out["V"][r] = write[:, :r].contiguous()
        out["r2"][r] = share(evals[:r].sum())
    out["A"]["lin"] = B.T.contiguous()
    out["V"]["lin"] = eye_d
    out["r2"]["lin"] = share(torch.trace(target))
    return out
