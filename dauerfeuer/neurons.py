"""The replacement for the query and key maps: a layer of ReLU neurons per head and side.

Per head and side (query or key), following the original recipe:

    pre = W (x - c) + b                 (every side without pinning: the queries, both sides
                                         of the linear control; c fixed at initialisation:
                                         the mean of the calibration inputs)
    pre = (W x - mu) / sqrt(var + eps) + b    (keys with "K-pinning": batch statistics while
                                               training, an EMA of them at inference)
    z   = ReLU(pre)
    y   = gain * sum_a z_a D_a          (no decoder bias, no linear skip)

The centre ``c`` (buffer ``QKSide.x_center``, not trained) is our own choice for every side
without pinning: the queries of the default arms, both sides of the linear control.  It does
not change the function class (``b`` absorbs ``W c``), only the optimisation.  With the
identity straight-through estimator of the firing-rate hinge (carrier ``pre.mean((0, 1))``,
``losses.cap_hinge``; ``train.hinge_carrier: preact``, the recipe before recipe B of
docs/nachtrag.md, 27.12.2026, which carries the hinge by the threshold alone) the hinge gradient reaches the encoder weights along the batch mean of
what the encoder reads, and AdamW normalises every entry, so one step moves the offset of a
pre-activation by about ``lr * ||mean_batch(x - c)||_1``.  The layer input has a large mean
(Pythia-410m, layer 8: |mean x| / rms|x| = 0.45, ``||mean x||_1`` about 230).  With ``c = 0``
that offset step is hundreds of times the step of the threshold, and it points the same way
in every batch, so the steps add up.  With ``c`` = the calibration mean what is left is the
deviation of the batch mean from ``c``.  For one batch it is not small (same layer, batches
of 4 x 1024 tokens: 0.4 to 0.6 times ``||mean_batch x||_1``), but its direction changes in
part from batch to batch (averaged over six batches an L1 norm of 81 is left, against 213
without the centre; ``c`` from 12 sequences there), so a sustained move of the offset along
the weights is slower than without the centre.  How a sustained move splits between weights
and threshold has not been measured.  That holds for every sustained move of the offset,
including the large ones by which a budget arm lets single neurons fire densely: they take
more steps than without the centre.  With the threshold as
the only carrier the same holds for the steps by which the fidelity terms move the weights:
without the centre they rebuild the offset along ``mean x``.  A pinned side ignores ``c``:
subtracting the batch mean of ``W x`` (or its EMA) removes any constant shift anyway.

Arms 3 and 4 of the experiment add a *dense path* next to the neurons (it reads ``x``):

    y  +=  s  +  B (A x)                (s: static bias, B A: linear map of rank r)

``fold()`` turns a trained side into plain inference tensors ``z = act(W x + b)`` (centre and
pinning statistics folded into ``b``), ``y = sum_a z_a d_a (+ dense path)`` which is what
evaluation and analysis use.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .adapters.base import AttentionAdapter, Geometry
from .config import ArmSpec

PIN_EPS = 1e-5

# Format of the trainable student (``QKNeurons``) and of what a training run writes from it
# (checkpoints with model and optimiser state, done markers, arm meta).  Format 1: every side
# without pinning reads ``x - x_center`` (buffer in the state dict).  The code before the
# centring had no marker.  The trainer's run identity carries this value, so products of a run
# in another format are neither resumed nor skipped as current; change it whenever the
# parametrisation of a live side changes.  Folded weights (``fold()``) are ``act(W x + b)`` in
# every format: the marker is about how they were trained, so the run identity carries it.
STUDENT_FORMAT = "centred-input-1"


@dataclass
class SideOut:
    y: torch.Tensor  # [B, T, H, d]  what goes into the attention (neurons + dense path)
    neuron: torch.Tensor  # [B, T, H, d]  neuron part only
    pre: torch.Tensor  # [B, T, H, M]
    z: torch.Tensor  # [B, T, H, M]
    fired: torch.Tensor  # [B, T, H, M] bool


class _CentredState(nn.Module):
    """``load_state_dict`` as in torch, except that a strict load which fails because the state
    dict has no ``x_center`` says why: it was written by the code before the input centring
    (e.g. a training checkpoint).  Read with a zero centre it would compute its old function,
    but it belongs to the other parametrisation, and so does the optimiser state saved with
    it: a run must not be continued from it."""

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        try:
            return super().load_state_dict(state_dict, strict=strict, assign=assign)
        except RuntimeError as err:
            missing = [k for k in self.state_dict() if k.rsplit(".", 1)[-1] == "x_center" and k not in state_dict]
            if not (strict and missing):
                raise
            raise RuntimeError(
                f"{err}\n\t{', '.join(missing)}: the state dict was written before the input centring (since then "
                "the encoder of a side without pinning reads x - x_center); a training checkpoint from before "
                "cannot be continued, its phase has to be trained again") from err


class QKSide(_CentredState):
    """All heads of one side (query or key) of one layer.

    Without pinning the encoder reads ``x - x_center``: ``pre = W (x - x_center) + b``.  The
    buffer ``x_center`` ``[d_model]`` (saved in the state dict, never trained) is zero until
    :meth:`set_center` sets it; ``init_ica.build_student`` sets the mean of the calibration
    inputs.  A pinned side ignores ``x_center``: its pre-activation subtracts the batch mean
    of ``W x`` (training) or the EMA of it (inference), which removes any constant shift
    ``W c``, so a centre would change nothing but the bookkeeping; :meth:`set_center` leaves a
    pinned side, and its zero ``x_center``, as they are."""

    def __init__(self, n_heads: int, n_neurons: int, d_model: int, d_head: int, *, activation: str = "relu",
                 pin: bool = False, static_bias: bool = False, dense_rank: int = 0,
                 pin_momentum: float = 0.05) -> None:
        super().__init__()
        self.n_heads, self.n_neurons, self.d_model, self.d_head = n_heads, n_neurons, d_model, d_head
        self.activation = activation
        self.pin = pin
        self.pin_momentum = pin_momentum
        self.static_bias = static_bias
        self.dense_rank = dense_rank
        H, M = n_heads, n_neurons
        self.enc_w = nn.Parameter(torch.zeros(H, M, d_model))
        self.enc_b = nn.Parameter(torch.zeros(H, M))
        self.dec = nn.Parameter(torch.zeros(H, M, d_head))
        self.gain = nn.Parameter(torch.ones(H))
        if static_bias:
            self.dp_bias = nn.Parameter(torch.zeros(H, d_head))
        if dense_rank > 0:
            self.dp_A = nn.Parameter(torch.zeros(H, dense_rank, d_model))
            self.dp_B = nn.Parameter(torch.zeros(H, d_head, dense_rank))
        self.register_buffer("pin_mean", torch.zeros(H, M))
        self.register_buffer("pin_var", torch.ones(H, M))
        self.register_buffer("radius_w", torch.ones(H))
        self.register_buffer("radius_dec", torch.ones(H))
        self.register_buffer("x_center", torch.zeros(d_model))

    # ------------------------------------------------------------------ forward
    def preact(self, x: torch.Tensor) -> torch.Tensor:
        H, M = self.n_heads, self.n_neurons
        if not self.pin:
            raw = F.linear(x - self.x_center, self.enc_w.view(H * M, self.d_model)).view(*x.shape[:-1], H, M)
            return raw + self.enc_b
        raw = F.linear(x, self.enc_w.view(H * M, self.d_model)).view(*x.shape[:-1], H, M)
        if self.training:
            # batch statistics over all tokens except position 0 (as in the original recipe)
            body = raw[:, 1:] if raw.shape[1] > 1 else raw
            flat = body.reshape(-1, H, M)
            mean = flat.mean(0)
            var = flat.var(0, unbiased=False)
            with torch.no_grad():
                m = self.pin_momentum
                self.pin_mean.mul_(1 - m).add_(m * mean)
                self.pin_var.mul_(1 - m).add_(m * var)
        else:
            mean, var = self.pin_mean, self.pin_var
        return (raw - mean) * torch.rsqrt(var + PIN_EPS) + self.enc_b

    def dense_path(self, x: torch.Tensor) -> torch.Tensor | None:
        out = None
        if self.static_bias:
            out = self.dp_bias.expand(*x.shape[:-1], self.n_heads, self.d_head)
        if self.dense_rank > 0:
            a = torch.einsum("...m,hrm->...hr", x, self.dp_A)
            lr = torch.einsum("...hr,hdr->...hd", a, self.dp_B)
            out = lr if out is None else out + lr
        return out

    def forward(self, x: torch.Tensor, neuron_mask: torch.Tensor | None = None) -> SideOut:
        """``neuron_mask`` ([H, M], 0/1) silences neurons (used by ablations)."""
        pre = self.preact(x)
        if self.activation == "relu":
            z = torch.relu(pre)
            fired = pre > 0
        else:
            z = pre
            fired = torch.ones_like(pre, dtype=torch.bool)
        if neuron_mask is not None:
            z = z * neuron_mask.to(z.dtype)
        neuron = torch.einsum("...hm,hmd->...hd", z, self.dec) * self.gain[:, None]
        dense = self.dense_path(x)
        y = neuron if dense is None else neuron + dense
        return SideOut(y=y, neuron=neuron, pre=pre, z=z, fired=fired)

    # ------------------------------------------------------------------ constraints / export
    @torch.no_grad()
    def set_center(self, center: torch.Tensor) -> None:
        """Let the encoder read ``x - center`` without changing the function: ``enc_b += W
        (center - x_center)`` per head and neuron (accumulated in float64 from the stored
        float32 values, cast back), then ``x_center = center``.  Outputs change by float32
        rounding only.  A no-op on a pinned side (its ``x_center`` stays zero)."""
        if self.pin:
            return
        center = center.detach().to(device=self.x_center.device, dtype=self.x_center.dtype)
        if tuple(center.shape) != (self.d_model,):
            raise ValueError(f"the centre must have shape ({self.d_model},), got {tuple(center.shape)}")
        if not bool(torch.isfinite(center).all()):
            raise ValueError("the centre must be finite")
        shift = torch.einsum("hmd,d->hm", self.enc_w.double(), center.double() - self.x_center.double())
        self.enc_b.copy_((self.enc_b.double() + shift).to(self.enc_b.dtype))
        self.x_center.copy_(center)

    @torch.no_grad()
    def set_radii(self) -> None:
        self.radius_w.copy_(self.enc_w.flatten(1).norm(dim=1))
        self.radius_dec.copy_(self.dec.flatten(1).norm(dim=1))

    @torch.no_grad()
    def retract(self) -> None:
        """Rescale encoder and decoder of every head back to their initial Frobenius norm."""
        for p, r in ((self.enc_w, self.radius_w), (self.dec, self.radius_dec)):
            n = p.flatten(1).norm(dim=1).clamp_min(1e-12)
            p.mul_((r / n).view(-1, 1, 1))

    @torch.no_grad()
    def fold(self) -> "FoldedSide":
        """Inference form ``z = act(W x + b)`` with gains, pinning statistics (EMA) and the
        input centre folded in: a pinned side has ``W = enc_w / sqrt(pin_var + eps)``, ``b =
        enc_b - pin_mean / sqrt(pin_var + eps)``; a side without pinning ``W = enc_w``, ``b =
        enc_b - W x_center`` (accumulated in float64, cast back)."""
        if self.pin:
            c = torch.rsqrt(self.pin_var + PIN_EPS)
            W = self.enc_w * c[..., None]
            b = self.enc_b - self.pin_mean * c
        else:
            W = self.enc_w.clone()
            shift = torch.einsum("hmd,d->hm", self.enc_w.double(), self.x_center.double())
            b = (self.enc_b.double() - shift).to(self.enc_b.dtype)
        dec = self.dec * self.gain[:, None, None]
        return FoldedSide(
            W=W.detach().clone(), b=b.detach().clone(), dec=dec.detach().clone(), activation=self.activation,
            dp_bias=self.dp_bias.detach().clone() if self.static_bias else None,
            dp_A=self.dp_A.detach().clone() if self.dense_rank > 0 else None,
            dp_B=self.dp_B.detach().clone() if self.dense_rank > 0 else None,
        )

    def param_groups(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        """(matrices, vectors): the two groups get separate learning rates / optimisers."""
        mats = [self.enc_w, self.dec]
        vecs = [self.enc_b, self.gain]
        if self.static_bias:
            vecs.append(self.dp_bias)
        if self.dense_rank > 0:
            mats += [self.dp_A, self.dp_B]
        return mats, vecs


@dataclass
class FoldedSide:
    """Plain tensors of one trained side: ``z = act(W x + b)``, ``y = z @ dec + dense path``."""

    W: torch.Tensor  # [H, M, d_model]
    b: torch.Tensor  # [H, M]
    dec: torch.Tensor  # [H, M, d_head]  (gain folded in)
    activation: str = "relu"
    dp_bias: torch.Tensor | None = None  # [H, d_head]
    dp_A: torch.Tensor | None = None  # [H, r, d_model]
    dp_B: torch.Tensor | None = None  # [H, d_head, r]

    @property
    def n_heads(self) -> int:
        return self.W.shape[0]

    @property
    def n_neurons(self) -> int:
        return self.W.shape[1]

    def to(self, device: torch.device | str) -> "FoldedSide":
        return FoldedSide(**{k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                             for k, v in self.__dict__.items()})

    def preact(self, x: torch.Tensor) -> torch.Tensor:
        H, M, m = self.W.shape
        return F.linear(x, self.W.view(H * M, m), self.b.view(H * M)).view(*x.shape[:-1], H, M)

    def acts(self, x: torch.Tensor) -> torch.Tensor:
        pre = self.preact(x)
        return torch.relu(pre) if self.activation == "relu" else pre

    def dense_path(self, x: torch.Tensor) -> torch.Tensor | None:
        out = None
        if self.dp_bias is not None:
            out = self.dp_bias.expand(*x.shape[:-1], *self.dp_bias.shape)
        if self.dp_A is not None:
            a = torch.einsum("...m,hrm->...hr", x, self.dp_A)
            lr = torch.einsum("...hr,hdr->...hd", a, self.dp_B)
            out = lr if out is None else out + lr
        return out

    def forward_parts(self, x: torch.Tensor, neuron_mask: torch.Tensor | None = None
                      ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Returns ``(z, neuron_part, dense_part)``."""
        z = self.acts(x)
        if neuron_mask is not None:
            z = z * neuron_mask.to(z.dtype)
        neuron = torch.einsum("...hm,hmd->...hd", z, self.dec)
        return z, neuron, self.dense_path(x)

    def __call__(self, x: torch.Tensor, neuron_mask: torch.Tensor | None = None) -> torch.Tensor:
        _, neuron, dense = self.forward_parts(x, neuron_mask)
        return neuron if dense is None else neuron + dense

    def state(self, prefix: str) -> dict[str, torch.Tensor]:
        out = {f"{prefix}W": self.W, f"{prefix}b": self.b, f"{prefix}dec": self.dec}
        for k in ("dp_bias", "dp_A", "dp_B"):
            v = getattr(self, k)
            if v is not None:
                out[f"{prefix}{k}"] = v
        return out

    @staticmethod
    def from_state(state: dict[str, torch.Tensor], prefix: str, activation: str) -> "FoldedSide":
        return FoldedSide(W=state[f"{prefix}W"], b=state[f"{prefix}b"], dec=state[f"{prefix}dec"],
                          activation=activation, dp_bias=state.get(f"{prefix}dp_bias"),
                          dp_A=state.get(f"{prefix}dp_A"), dp_B=state.get(f"{prefix}dp_B"))


class QKNeurons(_CentredState):
    """Query side and key side of one layer for one experimental arm."""

    def __init__(self, geometry: Geometry, spec: ArmSpec, pin_momentum: float = 0.05) -> None:
        super().__init__()
        self.geometry = geometry
        self.spec = spec
        M = 2 * geometry.d_head + spec.extra_neurons
        common = dict(n_neurons=M, d_model=geometry.d_model, d_head=geometry.d_head,
                      activation=spec.activation, static_bias=spec.static_bias, dense_rank=spec.dense_rank,
                      pin_momentum=pin_momentum)
        relu = spec.activation == "relu"
        self.q = QKSide(geometry.n_q_heads, pin=spec.q_pin and relu, **common)
        self.k = QKSide(geometry.n_k_heads, pin=spec.k_pin and relu, **common)

    def side(self, which: str) -> QKSide:
        return self.q if which == "q" else self.k

    def forward(self, x: torch.Tensor) -> tuple[SideOut, SideOut]:
        return self.q(x), self.k(x)

    @torch.no_grad()
    def retract(self) -> None:
        self.q.retract()
        self.k.retract()

    def fold(self) -> "FoldedQK":
        return FoldedQK(q=self.q.fold(), k=self.k.fold(), activation=self.spec.activation)

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


@dataclass
class FoldedQK:
    q: FoldedSide
    k: FoldedSide
    activation: str = "relu"

    def to(self, device: torch.device | str) -> "FoldedQK":
        return FoldedQK(q=self.q.to(device), k=self.k.to(device), activation=self.activation)

    def side(self, which: str) -> FoldedSide:
        return self.q if which == "q" else self.k

    def state(self) -> dict[str, torch.Tensor]:
        return {**self.q.state("q."), **self.k.state("k.")}

    @staticmethod
    def from_state(state: dict[str, torch.Tensor], activation: str = "relu") -> "FoldedQK":
        return FoldedQK(q=FoldedSide.from_state(state, "q.", activation),
                        k=FoldedSide.from_state(state, "k.", activation), activation=activation)

    def attend(self, adapter: AttentionAdapter, x: torch.Tensor,
               q_mask: torch.Tensor | None = None, k_mask: torch.Tensor | None = None,
               q_add: torch.Tensor | None = None, k_add: torch.Tensor | None = None,
               v: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Attention block with this replacement; ``*_mask`` silence neurons, ``*_add`` is added
        to the raw queries/keys (used when a block of neurons is replaced by an approximation)."""
        q_raw = self.q(x, q_mask)
        k_raw = self.k(x, k_mask)
        if q_add is not None:
            q_raw = q_raw + q_add
        if k_add is not None:
            k_raw = k_raw + k_add
        return adapter.attend(x, q_raw, k_raw, v=v)


def save_folded(path: str, folded: FoldedQK, meta: dict[str, str]) -> None:
    """Final weights of an arm as safetensors (metadata values are stored as strings).

    Equal weights and metadata give equal bytes, whatever the order of ``meta`` or of the
    state: later stages identify weights by the SHA-256 of the file.  The tensor data are laid
    out by safetensors in its fixed order (by dtype, then name); its header lists the metadata
    in hash-map order, which changes from one save to the next, so the header is written again
    here with the metadata keys sorted and the tensors in the order of their data."""
    import json
    import os
    import tempfile

    from safetensors.torch import save

    state = {k: v.detach().cpu().contiguous() for k, v in sorted(folded.state().items())}
    metadata = {**{k: str(v) for k, v in meta.items()}, "activation": folded.activation}
    raw = save(state, metadata=metadata)
    n = int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8:8 + n])
    fixed = {"__metadata__": dict(sorted(header.pop("__metadata__").items())),  # by data, empty tensors by name
             **dict(sorted(header.items(), key=lambda item: (item[1]["data_offsets"], item[0])))}
    text = json.dumps(fixed, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    text += b" " * (-len(text) % 8)  # padded to 8 bytes with spaces, as safetensors pads its own
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path) or ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(len(text).to_bytes(8, "little"))
            f.write(text)
            f.write(memoryview(raw)[8 + n:])  # the tensor data, offsets relative to the end of the header
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def load_folded(path: str, device: torch.device | str = "cpu") -> tuple[FoldedQK, dict[str, str]]:
    from safetensors import safe_open

    state = {}
    with safe_open(path, framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
        for key in f.keys():
            state[key] = f.get_tensor(key)
    folded = FoldedQK.from_state(state, activation=meta.get("activation", "relu")).to(device)
    return folded, meta
