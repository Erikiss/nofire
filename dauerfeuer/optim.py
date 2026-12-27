"""Learning-rate schedule and optimisers of the neuron layers.

``lr_factor``        warm-up / plateau / decay schedule as a multiplier of the base learning rate
``build_optimizer``  AdamW (default) or the experimental ``NorMuonH`` + AdamW combination
``set_lr``           applies a schedule factor to every parameter group

The base learning rate of a parameter group is stored in the group as ``"initial_lr"``; the
trainer calls ``set_lr(opt, lr_factor(step, ...))`` before every optimiser step, so the rate in
force is a pure function of the step and needs no scheduler state in a checkpoint.
"""

from __future__ import annotations

import math

import torch

from .config import ArmSpec, TrainCfg
from .neurons import QKNeurons

# Constants of the per-head matrix update quoted from the source (see ``NorMuonH``).
NS_COEFFICIENTS = (3.4445, -4.7750, 2.0315)
NS_STEPS = 5
POWER_ITERATIONS = 3
NORMUON_MOMENTUM = 0.95
NORMUON_BETA2 = 0.95


# ---------------------------------------------------------------------------- schedule
def lr_factor(step: int, total_steps: int, warmup_frac: float, decay_start_frac: float) -> float:
    """Multiplier of the base learning rate at 0-indexed ``step`` of ``total_steps``.

    The source describes its schedule only in words: "WSD + rsqrt schedule: 2% linear warmup,
    75% flat plateau, 1/sqrt(step) decay, and a final 25% (1 - sqrt(u)) cooldown".
    ASSUMPTION (our reading of that sentence), with ``f = step / total_steps``:

    * ``f < warmup_frac``:       ``(step + 1) / (warmup_frac * total_steps)``, capped at 1;
    * ``f < decay_start_frac``:  1;
    * otherwise:                 ``sqrt(decay_start_frac / f) * (1 - sqrt(u))`` with
      ``u = (f - decay_start_frac) / (1 - decay_start_frac)``.

    The factor is continuous at ``decay_start_frac``, never negative, and exactly 0 for
    ``step >= total_steps`` (the last training step, ``total_steps - 1``, still has a small
    positive rate)."""
    if total_steps < 1:
        raise ValueError(f"total_steps must be >= 1, got {total_steps}")
    if step < 0:
        raise ValueError(f"step must be >= 0, got {step}")
    if not (0.0 <= warmup_frac <= decay_start_frac <= 1.0) or decay_start_frac <= 0.0:
        raise ValueError("need 0 <= warmup_frac <= decay_start_frac <= 1 and decay_start_frac > 0, "
                         f"got warmup_frac={warmup_frac}, decay_start_frac={decay_start_frac}")
    f = step / total_steps
    if f < warmup_frac:
        return min(1.0, (step + 1) / (warmup_frac * total_steps))
    if f < decay_start_frac:
        return 1.0
    if f >= 1.0:
        return 0.0
    u = (f - decay_start_frac) / (1.0 - decay_start_frac)
    return max(0.0, math.sqrt(decay_start_frac / f) * (1.0 - math.sqrt(u)))


def set_lr(opt, factor: float) -> None:
    """Set the learning rate of every parameter group to ``group["initial_lr"] * factor``."""
    if not (math.isfinite(factor) and factor >= 0.0):
        raise ValueError(f"learning-rate factor must be finite and >= 0, got {factor}")
    for group in opt.param_groups:
        if "initial_lr" not in group:
            raise KeyError("parameter group without 'initial_lr' (optimisers must come from build_optimizer)")
        group["lr"] = group["initial_lr"] * factor


# ---------------------------------------------------------------------------- matrix helpers
def _unit_frobenius(g: torch.Tensor) -> torch.Tensor:
    """Every matrix of ``[..., R, C]`` divided by its Frobenius norm (all-zero matrices stay
    zero).  The matrix is first scaled to max |entry| = 1, so that the squares inside the norm
    cannot under- or overflow for very small or very large gradients."""
    peak = g.abs().amax(dim=(-2, -1), keepdim=True)
    x = g / peak.clamp_min(torch.finfo(g.dtype).tiny)
    return x / x.flatten(-2).norm(dim=-1).clamp_min(torch.finfo(g.dtype).tiny)[..., None, None]


def newton_schulz(g: torch.Tensor, steps: int = NS_STEPS) -> torch.Tensor:
    """Approximate orthogonalisation of every matrix of a batch ``[..., R, C]``.

    Quintic Newton-Schulz iteration ``X <- a X + b (X X^T) X + c (X X^T)^2 X`` with the
    coefficients of the source, started from ``X = G / ||G||_F``.  The iteration acts on the
    singular values only: the result has the singular vectors of ``G`` and, for every singular
    value of ``G`` above about 1 % of ``||G||_F``, a singular value between 0.68 and 1.14
    (these coefficients do not converge to exactly 1).  An all-zero matrix stays zero.
    Matrices with ``R > C`` are iterated in transposed form (smaller Gram matrix); the result
    is the same up to rounding."""
    if g.dim() < 2:
        raise ValueError(f"newton_schulz needs matrices [..., R, C], got shape {tuple(g.shape)}")
    a, b, c = NS_COEFFICIENTS
    x = _unit_frobenius(g)
    tall = g.shape[-2] > g.shape[-1]
    if tall:
        x = x.transpose(-2, -1)
    for _ in range(steps):
        gram = x @ x.transpose(-2, -1)
        x = a * x + (b * gram + c * gram @ gram) @ x
    return x.transpose(-2, -1) if tall else x


def spectral_norm_estimate(u: torch.Tensor, iterations: int = POWER_ITERATIONS) -> torch.Tensor:
    """Largest singular value of every matrix of a batch ``[..., R, C]`` by power iteration.

    Start vector: the matrix row of largest Euclidean norm (deterministic, and never mapped to
    zero by a non-zero matrix).  Every iteration is ``w = U v / |U v|``, ``v = U^T w / |U^T w|``;
    the estimate ``|U v|`` after ``iterations`` iterations is a lower bound of the spectral norm
    and at least the largest row norm.  Exact for rank-1 matrices; 0 for an all-zero matrix.
    Returns shape ``[...]``."""
    if u.dim() < 2:
        raise ValueError(f"spectral_norm_estimate needs matrices [..., R, C], got shape {tuple(u.shape)}")
    tiny = torch.finfo(u.dtype).tiny
    # work on a copy scaled to max |entry| = 1, so that no squared entry under- or overflows
    scale = u.abs().amax(dim=(-2, -1))  # [...]
    x = u / scale.clamp_min(tiny)[..., None, None]
    start = x.norm(dim=-1).argmax(dim=-1)  # [...]
    index = start[..., None, None].expand(*start.shape, 1, x.shape[-1])
    v = x.gather(-2, index).transpose(-2, -1)  # [..., C, 1]
    v = v / v.norm(dim=-2, keepdim=True).clamp_min(tiny)
    for _ in range(iterations):
        w = x @ v
        w = w / w.norm(dim=-2, keepdim=True).clamp_min(tiny)
        v = x.transpose(-2, -1) @ w
        v = v / v.norm(dim=-2, keepdim=True).clamp_min(tiny)
    return (x @ v).norm(dim=-2).squeeze(-1) * scale


# ---------------------------------------------------------------------------- NorMuonH
class NorMuonH(torch.optim.Optimizer):
    """EXPERIMENTAL (off by default, ``train.optimizer: normuonh``): the per-head matrix update
    the source describes for its encoder and decoder matrices.

    The source: "momentum 0.95, beta2 = 0.95: apply 5-step Newton-Schulz matrix
    orthogonalization (a = 3.4445, b = -4.7750, c = 2.0315) to each head's momentum-smoothed
    gradient, followed by second-moment normalization. Project the update onto the tangent
    space of each head's fixed initial Frobenius-norm sphere, normalize by the 3-step
    power-iteration spectral norm, take a step scaled by sqrt(R/C), and retract back onto the
    sphere."

    Every parameter is a stack of per-head matrices ``W`` ``[H, R, C]``.  One step with
    gradient ``G``, separately for every head ``h``:

    1. ``M   <- momentum * M + (1 - momentum) * G``
    2. ``O    = newton_schulz(M_h)``
    3. ``v   <- beta2 * v + (1 - beta2) * mean_c O[r, c]^2``   (one value per row ``r``)
       ``U    = O / (sqrt(v) + eps)``                           (row-wise)
    4. ``U   <- U - <U, W_h> / <W_h, W_h> * W_h``              (tangent space at ``W_h``)
    5. ``U   <- U / spectral_norm_estimate(U)``
    6. ``W_h <- W_h - lr * sqrt(R / C) * U``
    7. ``W_h <- W_h * rho_h / ||W_h||_F``                      (``rho_h``: initial Frobenius norm)

    Open details (the source leaves them unspecified; each is the simplest reading we found):

    * Momentum: exponential moving average as written in step 1, no Nesterov look-ahead, no
      bias correction (step 2 normalises its input, so the scale of ``M`` is irrelevant).
    * "Second-moment normalization" is taken from NorMuon (arXiv:2510.05491, Algorithm 1), the
      optimiser whose reported experiments use the quoted ``beta1 = beta2 = 0.95``: one
      second-moment estimate per ROW of each head's matrix, accumulated from the
      orthogonalised update, no bias correction.  NorMuon does not state a value for ``eps``;
      we use 1e-8.
    * Rows and columns are those of the stored tensors ``[H, R, C]``: ``enc_w`` has one row per
      neuron and ``C = d_model``; ``dec`` has one row per neuron and ``C = d_head``.  The source
      does not say how its decoder is laid out, so both the row-wise normalisation and the
      factor ``sqrt(R / C)`` of the decoder depend on this choice.
    * The tangent projection is done once, at the point ``W_h`` before the step, after the
      second-moment normalisation (the order of the sentence).
    * Power iteration starts from the matrix row of largest norm (see
      :func:`spectral_norm_estimate`); three iterations give a lower bound of the spectral
      norm, so the applied update has spectral norm >= ``lr * sqrt(R / C)``.
    * ``rho_h`` is the Frobenius norm of each head's matrix when the optimiser is created (the
      trainer creates it directly after initialisation, where it equals the radius used by
      ``QKSide.retract``).
    * No weight decay: the retraction of step 7 would undo it.
    * A head whose momentum buffer is all zero is not moved.
    """

    def __init__(self, params, lr: float, momentum: float = NORMUON_MOMENTUM, beta2: float = NORMUON_BETA2,
                 eps: float = 1e-8) -> None:
        if not lr > 0.0:
            raise ValueError(f"NorMuonH: lr must be positive, got {lr}")
        if not (0.0 <= momentum < 1.0 and 0.0 <= beta2 < 1.0):
            raise ValueError(f"NorMuonH: momentum and beta2 must be in [0, 1), got {momentum}, {beta2}")
        if not eps > 0.0:
            raise ValueError(f"NorMuonH: eps must be positive, got {eps}")
        super().__init__(params, dict(lr=lr, momentum=momentum, beta2=beta2, eps=eps))
        # State is created here, not lazily, because the radius must be the INITIAL norm.
        for group in self.param_groups:
            for p in group["params"]:
                if p.dim() != 3:
                    raise ValueError(f"NorMuonH handles per-head matrices [H, R, C], got shape {tuple(p.shape)}")
                radius = p.detach().flatten(1).norm(dim=1)
                if not bool((radius > 0).all()):
                    raise ValueError("NorMuonH: a head matrix is all zero, its norm sphere is degenerate")
                self.state[p] = {
                    "momentum": torch.zeros_like(p),
                    "second_moment": torch.zeros(p.shape[:2], dtype=p.dtype, device=p.device),
                    "radius": radius.clone(),
                }

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, momentum, beta2, eps = group["lr"], group["momentum"], group["beta2"], group["eps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                tiny = torch.finfo(p.dtype).tiny
                buf, second, radius = state["momentum"], state["second_moment"], state["radius"]
                buf.lerp_(p.grad, 1.0 - momentum)
                update = newton_schulz(buf)
                second.mul_(beta2).add_(update.pow(2).mean(dim=2), alpha=1.0 - beta2)
                update = update / (second.sqrt() + eps)[:, :, None]
                radial = (update * p).sum(dim=(1, 2)) / p.pow(2).sum(dim=(1, 2)).clamp_min(tiny)
                update = update - radial[:, None, None] * p
                sigma = spectral_norm_estimate(update).clamp_min(tiny)
                p.add_(update / sigma[:, None, None], alpha=-lr * math.sqrt(p.shape[1] / p.shape[2]))
                norm = p.flatten(1).norm(dim=1).clamp_min(tiny)
                p.mul_((radius / norm)[:, None, None])
        return loss


class CombinedOptimizer:
    """Several optimisers over disjoint parameters, stepped together.

    Offers the part of the ``torch.optim.Optimizer`` interface the trainer uses: ``step``,
    ``zero_grad``, ``state_dict``, ``load_state_dict`` and ``param_groups`` (the groups of all
    parts, in the order of ``optimizers``)."""

    def __init__(self, optimizers: dict[str, torch.optim.Optimizer]) -> None:
        if not optimizers:
            raise ValueError("CombinedOptimizer needs at least one optimiser")
        seen: set[int] = set()
        for opt in optimizers.values():
            for group in opt.param_groups:
                for p in group["params"]:
                    if id(p) in seen:
                        raise ValueError("a parameter is handled by two optimisers")
                    seen.add(id(p))
        self.optimizers = dict(optimizers)

    @property
    def param_groups(self) -> list[dict]:
        return [group for opt in self.optimizers.values() for group in opt.param_groups]

    def step(self) -> None:
        for opt in self.optimizers.values():
            opt.step()

    def zero_grad(self, set_to_none: bool = True) -> None:
        for opt in self.optimizers.values():
            opt.zero_grad(set_to_none=set_to_none)

    def state_dict(self) -> dict:
        return {name: opt.state_dict() for name, opt in self.optimizers.items()}

    def load_state_dict(self, state: dict) -> None:
        if set(state) != set(self.optimizers):
            raise ValueError(f"optimiser state has parts {sorted(state)}, expected {sorted(self.optimizers)}")
        for name, opt in self.optimizers.items():
            opt.load_state_dict(state[name])


# ---------------------------------------------------------------------------- construction
def build_optimizer(student: QKNeurons, cfg: TrainCfg, arm: ArmSpec) -> torch.optim.Optimizer:
    """Optimiser of one arm.

    Parameters are split by ``QKSide.param_groups()`` of both sides into matrices (``enc_w``,
    ``dec`` and, if present, the low-rank maps ``dp_A``, ``dp_B``) and vectors (``enc_b``,
    ``gain`` and, if present, ``dp_bias``).

    ``cfg.optimizer == "adamw"`` (default): one ``torch.optim.AdamW`` with two groups,
    ``"matrices"`` (``lr = cfg.lr * arm.lr_scale``, ``weight_decay = cfg.weight_decay``) and
    ``"vectors"`` (``lr = (cfg.lr_vec if set else cfg.lr) * arm.lr_scale``, no weight decay),
    ``betas = cfg.betas``.  With ``cfg.lr_threshold`` set, the thresholds ``enc_b`` of both sides
    of a ReLU arm leave ``"vectors"`` for a third AdamW group ``"thresholds"``
    (``lr = cfg.lr_threshold * arm.lr_scale``, no weight decay); an arm with another activation
    (the linear control) has no thresholds and keeps the two groups.

    ``cfg.optimizer == "normuonh"`` (EXPERIMENTAL, off by default): the sphere-constrained
    matrices ``enc_w`` and ``dec`` of both sides are updated by :class:`NorMuonH`
    (group ``"sphere"``, ``lr = cfg.lr * arm.lr_scale``); everything else (biases, gains, dense
    path) by AdamW with the two groups above.  Returns a :class:`CombinedOptimizer`.

    Every group carries its base rate as ``"initial_lr"`` (see :func:`set_lr`)."""
    if not cfg.lr > 0.0:
        raise ValueError(f"train.lr must be positive, got {cfg.lr}")
    if cfg.lr_vec is not None and not cfg.lr_vec > 0.0:
        raise ValueError(f"train.lr_vec must be positive or unset, got {cfg.lr_vec}")
    if cfg.lr_threshold is not None and not cfg.lr_threshold > 0.0:
        raise ValueError(f"train.lr_threshold must be positive or unset, got {cfg.lr_threshold}")
    matrices: list[torch.nn.Parameter] = []
    vectors: list[torch.nn.Parameter] = []
    sphere: list[torch.nn.Parameter] = []
    for side in (student.q, student.k):
        mats, vecs = side.param_groups()
        matrices += mats
        vectors += vecs
        sphere += [side.enc_w, side.dec]
    thresholds: list[torch.nn.Parameter] = []
    if cfg.lr_threshold is not None and arm.activation == "relu":
        thresholds = [student.q.enc_b, student.k.enc_b]
        moved = {id(p) for p in thresholds}
        if not moved <= {id(p) for p in vectors}:
            raise RuntimeError(f"arm {arm.name}: the thresholds are not in the vector group of QKSide.param_groups()")
        vectors = [p for p in vectors if id(p) not in moved]
    grouped = sorted(id(p) for p in matrices + vectors + thresholds)
    if grouped != sorted(id(p) for p in student.parameters()):
        raise RuntimeError(f"arm {arm.name}: QKSide.param_groups() does not cover every parameter exactly once")
    lr_matrices = cfg.lr * arm.lr_scale
    lr_vectors = (cfg.lr if cfg.lr_vec is None else cfg.lr_vec) * arm.lr_scale

    def adamw(mats: list[torch.nn.Parameter]) -> torch.optim.AdamW:
        groups = [{"params": vectors, "lr": lr_vectors, "weight_decay": 0.0, "name": "vectors"}]
        if thresholds:
            groups.append({"params": thresholds, "lr": cfg.lr_threshold * arm.lr_scale, "weight_decay": 0.0,
                           "name": "thresholds"})
        if mats:
            groups.insert(0, {"params": mats, "lr": lr_matrices, "weight_decay": cfg.weight_decay,
                              "name": "matrices"})
        return torch.optim.AdamW(groups, betas=cfg.betas)

    if cfg.optimizer == "adamw":
        opt = adamw(matrices)
    elif cfg.optimizer == "normuonh":
        on_sphere = {id(p) for p in sphere}
        rest = [p for p in matrices if id(p) not in on_sphere]
        opt = CombinedOptimizer({
            "normuonh": NorMuonH([{"params": sphere, "name": "sphere"}], lr=lr_matrices),
            "adamw": adamw(rest),
        })
    else:
        raise ValueError(f"unknown optimizer {cfg.optimizer!r}")
    for group in opt.param_groups:
        group["initial_lr"] = group["lr"]
    return opt
