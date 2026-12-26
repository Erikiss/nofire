"""Initialisation of the neuron layer.

"Exact-identity 2x split-sign ICA" as described in the appendix of the source post:

1. per key head, FastICA on the native (pre-RoPE) key vectors gives an unmixing basis
   ``M_K`` (rows oriented to positive skew, unit variance); queries use the dual basis
   ``M_Q = M_K^{-T}`` so that ``<q, k> = <M_Q q, M_K k>``;
2. every signed coordinate ``u`` becomes two ReLU neurons (+u and -u) with decoders
   (+D, -D), ``D = M^{-1}``: with zero thresholds this reproduces the native map exactly;
3. thresholds are then set to the ``1 - rate`` quantile of each neuron's pre-activation on
   calibration tokens, and one gain per head restores the native RMS norm (clamped to
   [0.8, 2.5]).

Deviations that are our own choice (function-preserving): every neuron is rescaled so that
its pre-activation has unit variance on the calibration tokens, a native Q/K bias (Pythia
has one, the models of the source do not) is folded into the pre-activation, and, after
everything above, the encoder of every side without pinning is re-expressed to read
``x - c`` with ``c`` the mean of the calibration inputs (``QKSide.set_center``: the
thresholds absorb ``W c``; see the docstring of ``neurons`` for why) -- unless the arm turns
the centring off (``ArmSpec.center_inputs`` false; then both sides keep a zero centre).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .adapters.base import AttentionAdapter
from .config import ArmSpec
from .neurons import PIN_EPS, QKNeurons, QKSide

GAIN_CLAMP = (0.8, 2.5)


# ---------------------------------------------------------------------------- FastICA
def _sym_decorrelate(W: torch.Tensor) -> torch.Tensor:
    s, u = torch.linalg.eigh(W @ W.T)
    return (u * s.clamp_min(1e-12).rsqrt()) @ u.T @ W


def fastica(X: torch.Tensor, seed: int = 0, max_iter: int = 400, tol: float = 1e-5
            ) -> tuple[torch.Tensor, dict[str, float]]:
    """Symmetric FastICA (logcosh) on rows of ``X`` ([N, d]).

    Returns the unmixing matrix ``U`` ([d, d]) such that ``(X - mean) @ U.T`` has unit
    variance, maximally independent columns with positive skew, plus convergence info."""
    X = X.double()
    N, d = X.shape
    Xc = X - X.mean(0, keepdim=True)
    cov = Xc.T @ Xc / N
    evals, evecs = torch.linalg.eigh(cov)
    floor = evals.max() * 1e-10
    K = (evecs * evals.clamp_min(floor).rsqrt()).T  # whitening [d, d]
    Xw = Xc @ K.T
    gen = torch.Generator(device="cpu").manual_seed(seed)
    W = _sym_decorrelate(torch.randn(d, d, generator=gen, dtype=torch.float64).to(X.device))
    lim, it = float("inf"), 0
    for it in range(1, max_iter + 1):
        S = Xw @ W.T
        g = torch.tanh(S)
        g_prime = 1.0 - g * g
        W_new = _sym_decorrelate(g.T @ Xw / N - g_prime.mean(0)[:, None] * W)
        lim = float(((W_new * W).sum(1).abs() - 1.0).abs().max())
        W = W_new
        if lim < tol:
            break
    U = W @ K
    S = Xc @ U.T
    skew = (S ** 3).mean(0)
    U = U * torch.where(skew < 0, -1.0, 1.0)[:, None]
    return U, {"iterations": float(it), "residual": lim, "converged": float(lim < tol)}


# ---------------------------------------------------------------------------- basis
@dataclass
class Basis:
    """Reading bases (rows of ``M``) and their inverses (columns of ``D``) per head."""

    M_k: torch.Tensor  # [Hk, d, d]
    D_k: torch.Tensor  # [Hk, d, d]
    M_q: torch.Tensor  # [Hq, d, d]
    D_q: torch.Tensor  # [Hq, d, d]
    info: dict

    def state(self) -> dict:
        return {"M_k": self.M_k, "D_k": self.D_k, "M_q": self.M_q, "D_q": self.D_q, "info": self.info}

    @staticmethod
    def from_state(s: dict) -> "Basis":
        return Basis(M_k=s["M_k"], D_k=s["D_k"], M_q=s["M_q"], D_q=s["D_q"], info=s["info"])


@torch.no_grad()
def fit_basis(adapter: AttentionAdapter, x_calib: torch.Tensor, seed: int, max_iter: int = 200) -> Basis:
    """ICA basis of the native keys of every key head and the dual basis for its query heads.

    ``x_calib``: ``[N, d_model]`` layer inputs at calibration tokens.  A head whose ICA does
    not converge still yields a valid (invertible) basis, so the initialisation stays exact;
    the fraction of converged heads is recorded."""
    g = adapter.geometry
    k_nat = adapter.native_k(x_calib)  # [N, Hk, d]
    M_k, D_k, conv, iters = [], [], [], []
    for h in range(g.n_k_heads):
        U, info = fastica(k_nat[:, h], seed=seed * 1000 + h, max_iter=max_iter)
        M_k.append(U)
        D_k.append(torch.linalg.inv(U))
        conv.append(info["converged"])
        iters.append(info["iterations"])
    M_k_t, D_k_t = torch.stack(M_k), torch.stack(D_k)  # float64
    M_q = torch.stack([D_k_t[kh].T for kh in g.q_to_k])  # dual basis: M_Q = M_K^{-T}
    D_q = torch.stack([M_k_t[kh].T for kh in g.q_to_k])  # its inverse
    return Basis(M_k=M_k_t, D_k=D_k_t, M_q=M_q, D_q=D_q,
                 info={"ica_converged_frac": sum(conv) / len(conv), "ica_max_iter": max(iters), "seed": seed})


# ---------------------------------------------------------------------------- helpers
def _col_quantile(v: torch.Tensor, q: float) -> torch.Tensor:
    """Quantile along dim 0 without torch.quantile's size limit ("lower" interpolation)."""
    n = v.shape[0]
    k = min(n, max(1, int(round(q * n))))
    return torch.kthvalue(v, k, dim=0).values


@torch.no_grad()
def _unit_variance_rows(W: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Scale rows of ``W`` ([H, n, d_model]) to unit output variance on ``x``; returns (W, mean)."""
    raw = torch.einsum("nm,hrm->nhr", x, W)
    std = raw.std(0).clamp_min(1e-8)
    return W / std[..., None], raw.mean(0) / std


@torch.no_grad()
def init_side(side: QKSide, which: str, adapter: AttentionAdapter, basis: Basis | None,
              x_calib: torch.Tensor, spec: ArmSpec, gen: torch.Generator) -> dict[str, float]:
    """Initialise one side in place; returns diagnostics (identity error, initial firing rate).

    Works head by head so that the calibration activations never exist for all heads at once."""
    g = adapter.geometry
    dev = x_calib.device
    H, M, d = side.n_heads, side.n_neurons, g.d_head
    Wn, bn = (adapter.Wq, adapter.bq) if which == "q" else (adapter.Wk, adapter.bk)
    n_ica = 0 if spec.init == "random" else 2 * d
    n_rand = M - n_ica
    relu = spec.activation == "relu"
    ident_err, rates, gains = [], [], []

    for h in range(H):
        native = x_calib @ Wn[h].T + bn[h]  # [N, d] raw native query/key of this head
        native_rms = native.pow(2).mean().sqrt()
        enc_w = torch.zeros(M, g.d_model, device=dev)
        b_ident = torch.zeros(M, device=dev)  # bias that makes the +/- pairs exact before thresholding
        dec = torch.zeros(M, d, device=dev)

        if n_ica:
            assert basis is not None, "ICA initialisation needs a basis"
            Mb = (basis.M_q if which == "q" else basis.M_k)[h].to(dev)  # float64 [d, d]
            Db = (basis.D_q if which == "q" else basis.D_k)[h].to(dev)
            P = (Mb @ Wn[h].double()).float()  # [d, d_model]: native map in basis coordinates
            c0 = (Mb @ bn[h].double()).float()  # [d]: native bias in basis coordinates
            sigma = (x_calib @ P.T + c0).std(0).clamp_min(1e-8)  # unit-variance rescale (our choice)
            half_w, half_b = P / sigma[:, None], c0 / sigma
            half_dec = (Db.T.float()) * sigma[:, None]  # row a = D[:, a] * sigma_a
            enc_w[:d], enc_w[d:2 * d] = half_w, -half_w
            b_ident[:d], b_ident[d:2 * d] = half_b, -half_b
            dec[:d], dec[d:2 * d] = half_dec, -half_dec

        if n_rand:
            Wr = torch.randn(n_rand, g.d_model, generator=gen).to(dev)
            raw_r = x_calib @ Wr.T
            std_r = raw_r.std(0).clamp_min(1e-8)
            Wr = Wr / std_r[:, None]
            mean_r = raw_r.mean(0) / std_r
            enc_w[n_ica:] = Wr
            b_ident[n_ica:] = -mean_r  # centred, unit-variance pre-activation
            if spec.init == "random":
                # random decoder, scaled so that the layer output has the native RMS norm
                dr = torch.randn(n_rand, d, generator=gen).to(dev) / (n_rand ** 0.5)
                pre_r = x_calib @ Wr.T - mean_r
                out_r = (torch.relu(pre_r) if relu else pre_r) @ dr
                dec[n_ica:] = dr * (native_rms / out_r.pow(2).mean().sqrt().clamp_min(1e-8))
            # capacity-control neurons keep a zero decoder: they start without perturbing the layer

        raw = x_calib @ enc_w.T  # [N, M] without bias
        if side.pin:
            mu, var = raw.mean(0), raw.var(0, unbiased=False)
            side.pin_mean[h].copy_(mu)
            side.pin_var[h].copy_(var)
            c = torch.rsqrt(var + PIN_EPS)
            beta = c * (mu + b_ident)  # pre = c * (raw + b_ident): the identity up to the factor c ...
            dec = dec / c[:, None]  # ... which the decoder undoes
            pre_ident = (raw - mu) * c + beta
        else:
            beta = b_ident
            pre_ident = raw + beta

        gain = torch.ones((), device=dev)
        if relu and n_ica:
            core = torch.relu(pre_ident[:, :n_ica]) @ dec[:n_ica]
            ident_err.append(float((core - native).abs().max() / native.abs().mean().clamp_min(1e-12)))
        if relu and spec.init == "ica_quantile":
            theta = _col_quantile(pre_ident, 1.0 - spec.target_init_rate)  # [M]
            init_out = torch.relu(pre_ident - theta) @ dec
            gain = (native_rms / init_out.pow(2).mean().sqrt().clamp_min(1e-8)).clamp(*GAIN_CLAMP)
            rates.append(float((pre_ident > theta).float().mean()))
            beta = beta - theta
        elif relu:  # zero thresholds: with ICA rows the layer starts as the exact native map
            rates.append(float((pre_ident > 0).float().mean()))
        gains.append(float(gain))

        side.enc_w[h].copy_(enc_w)
        side.enc_b[h].copy_(beta)
        side.dec[h].copy_(dec)
        side.gain[h] = gain

    if side.dense_rank > 0:
        A, _ = _unit_variance_rows(torch.randn(H, side.dense_rank, g.d_model, generator=gen).to(dev), x_calib)
        side.dp_A.copy_(A)
        side.dp_B.zero_()
    if side.static_bias:
        side.dp_bias.zero_()
    side.set_radii()
    diag: dict[str, float] = {"gain_mean": sum(gains) / len(gains)}
    if ident_err:
        diag["identity_rel_err"] = max(ident_err)
    if rates:
        diag["init_rate"] = sum(rates) / len(rates)
    return diag


@torch.no_grad()
def build_student(spec: ArmSpec, adapter: AttentionAdapter, basis: Basis | None, x_calib: torch.Tensor,
                  seed: int, pin_momentum: float = 0.05) -> tuple[QKNeurons, dict[str, float]]:
    """Create and initialise the neuron layer of one arm.  Arms of the same seed share the
    ICA basis; their random parts are drawn from a generator derived from (seed, arm name).

    When both sides are initialised (thresholds, identity, gains, dense path) and
    ``spec.center_inputs`` is true (the default), every side without pinning is centred on the
    mean of the calibration inputs (``QKSide.set_center(x_calib.mean(0))``), which leaves the
    initial function as it is up to float32 rounding.  With ``spec.center_inputs`` false
    ``set_center`` is not called: both sides keep the zero centre of a new side and read ``x``
    itself, everything else is built in the same way (the same generator draws).
    Diagnostics per side (``q_``/``k_`` prefix): those of :func:`init_side` and
    ``center_norm``, the L2 norm of the centre the side's encoder subtracts (0 for a pinned
    side and for an arm without centring)."""
    import zlib

    student = QKNeurons(adapter.geometry, spec, pin_momentum=pin_momentum).to(x_calib.device)
    gen = torch.Generator(device="cpu").manual_seed((seed * 1_000_003 + zlib.crc32(spec.name.encode())) % (2**31))
    diag = {}
    for which in ("q", "k"):
        for key, val in init_side(student.side(which), which, adapter, basis, x_calib, spec, gen).items():
            diag[f"{which}_{key}"] = val
    center = x_calib.mean(0)
    for which in ("q", "k"):
        side = student.side(which)
        if spec.center_inputs:
            side.set_center(center)  # a no-op on a pinned side
        diag[f"{which}_center_norm"] = float(side.x_center.norm())
    student.train()
    return student, diag
