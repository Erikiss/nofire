"""Local predictive coding on the six vertices of the Braille transformer.

The readout is part of C. Its weights see only the free last vertex. All
other weight derivatives see only their edge and its clamped endpoint(s).
See Forasassi, Qi & Salvatori (arXiv:2612.49276v1), equations 1–4, 10,
13 and Appendix D. Both output strengths use a one-sided contrast.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import time
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F

from .zug_braille import Braille, data, metrics


STEPS = (3, 6, 12, 25, 50, 100)
BETAS = {"full": 1., "small": .05}
ARMS = ("bp", "balanced", *(f"{name}{k}" for name in BETAS for k in STEPS))
LOW, HIGH = math.sqrt(.1), math.sqrt(8.)
STEP, MOMENTUM = 4 / (HIGH + LOW)**2, ((HIGH - LOW) / (HIGH + LOW))**2


def _cost(model, h, target):
    # Each sequence has one ignored mode token, then 19 supervised positions.
    logits = model.readout(h)
    return F.cross_entropy(logits.flatten(0, 1), target.flatten())


def _hidden(block, a):
    return F.gelu(block.expand(a))


@torch.no_grad()
def _free(model, ids):
    stream = model.embed(ids)
    free = []
    for block in model.blocks:
        a = block.attend(stream)
        h = _hidden(block, a)
        stream = a + block.down(h)
        free.extend((a, h, stream))
    return free


def _predict(model, first, state):
    a, h, stream, b, j, _ = state
    left, right = model.blocks
    return (first, _hidden(left, a), a + left.down(h), right.attend(stream),
            _hidden(right, b), b + right.down(j))


@lru_cache(maxsize=4)
def _power_start(shape, dtype, device):
    # Use the same initial vectors on both devices, transfer once per shape.
    gen = torch.Generator().manual_seed(0)
    return torch.randn(shape, generator=gen, dtype=dtype).to(device)


def _gain(edge, x):
    """Ten power iterations on local JᵀJ, independently for each sample."""
    x = x.detach().requires_grad_()
    y = edge(x)
    # The derivative of Jᵀv with respect to v provides J-vector products.
    v = torch.zeros_like(y, requires_grad=True)
    jtv, = torch.autograd.grad(y, x, v, create_graph=True)
    u = _power_start(x.shape, x.dtype, x.device).clone()
    for _ in range(10):
        u.div_(u.norm(dim=(1, 2), keepdim=True).clamp_min_(1e-30))
        ju, = torch.autograd.grad(jtv, v, u, retain_graph=True)
        u, = torch.autograd.grad(y, x, ju, retain_graph=True)
    return u.norm(dim=(1, 2), keepdim=True).sqrt_().clamp_min_(1e-6)


def _precisions(gains):
    """Include the unit-gain residual from attention to block output."""
    scales = []
    stream = 1.
    for attn, up, down in zip(gains[::3], gains[1::3], gains[2::3]):
        a = stream * attn
        h = up * a
        stream = a + down * h
        scales.extend((a, h, stream))
    return [(stream / s)**2 for s in scales]


def _equilibrate(model, ids, free):
    gains = []
    prev = model.embed(ids).detach()
    # Flash attention does not support a derivative through its VJP.
    math_only = (torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH)
                 if hasattr(torch.nn, "attention") else
                 torch.backends.cuda.sdp_kernel(enable_flash=False, enable_mem_efficient=False))
    with math_only:
        for block, a, h, stream in zip(model.blocks, free[::3], free[1::3], free[2::3]):
            gains.extend((_gain(block.attend, prev), _gain(lambda x: _hidden(block, x), a),
                          _gain(block.down, h)))
            prev = stream
    return _precisions(gains), gains


def _readout(model, ids, target, free, state, beta, precision):
    """Eq. 4, averaged across samples. Never differentiate through inference."""
    with torch.enable_grad():
        x = [a.detach() for a in state]
        pred = _predict(model, model.blocks[0].attend(model.embed(ids)), x)
        # Each map is evaluated with all its parents held fixed.
        scale = 1 / (len(ids) * beta)
        errors = [(p.detach() - a) * pi * scale for p, a, pi in zip(pred, x, precision)]
        model.zero_grad(set_to_none=True)
        _cost(model, free[-1], target).backward()
        torch.autograd.backward(pred, errors)


def _relax(model, ids, target, free, beta, checkpoints, precision=None):
    """One trajectory for all requested K. States stay in original units."""
    balanced = precision is not None
    step = STEP if balanced else .0175
    state = [x.clone().requires_grad_() for x in free]
    velocity = [torch.zeros_like(a) for a in state] if balanced else None
    nudge = free[-1].new_full((), beta * len(ids))
    if not balanced:
        precision = [1.] * len(state)
    for k in range(1, max(checkpoints) + 1):
        pred = _predict(model, free[0], state)
        cost = _cost(model, state[-1], target)
        with torch.no_grad():
            errors = [p - a for p, a in zip(pred, state)]
            if balanced:
                for e, pi in zip(errors, precision):
                    e.mul_(pi)
        # Incoming and outgoing signals are computed from the same state.
        # The embedding is clamped, so the first attention prediction is constant.
        gradients = torch.autograd.grad(
            (*pred[1:], cost), state, (*errors[1:], nudge))
        with torch.no_grad():
            for i, (a, grad, e) in enumerate(zip(state, gradients, errors)):
                e.sub_(grad)
                if balanced:
                    # In scaled coordinates this is ordinary heavy ball.
                    velocity[i].mul_(MOMENTUM).addcdiv_(e, precision[i], value=step)
                    a.add_(velocity[i])
                else:
                    a.add_(e, alpha=step)
        if k in checkpoints:
            _readout(model, ids, target, free, state, beta, precision)
            yield k


def _backprop(model, ids, target):
    model.zero_grad(set_to_none=True)
    _cost(model, model(ids), target).backward()


def _gradients(model):
    groups = {"input": [], "block1": [], "block2": []}
    for name, par in model.named_parameters():
        if name.startswith(("token.", "position")):
            groups["input"].append(par.grad.flatten())
        elif name.startswith("blocks."):
            groups["block" + str(1 + int(name.split(".")[1]))].append(par.grad.flatten())
    vectors = {key: torch.cat(vals) for key, vals in groups.items()}
    vectors["all"] = torch.cat(list(vectors.values()))
    return vectors


def _cosine(bp, trial):
    # A zero vector has no direction, e.g. K=3 at the embedding.
    products, norms = [], []
    for name, ref in bp.items():
        v = trial[name]
        products.append(ref.dot(v))
        norms.append(ref.norm() * v.norm())
    values = torch.stack(products + norms).tolist()
    return {name: dot / norm if norm else None
            for name, dot, norm in zip(bp, values, values[len(bp):])}


def probe(model, ids, target, epoch):
    """Compare all methods on the *same* held-out batch and BP weights."""
    _backprop(model, ids, target)
    bp = _gradients(model)
    free = _free(model, ids)
    precision, gains = _equilibrate(model, ids, free)
    cos = {}
    for _ in _relax(model, ids, target, free, .05, (50,), precision):
        cos["balanced"] = _cosine(bp, _gradients(model))
    if epoch == 0 and not (cos["balanced"]["all"] or 0.) > .99:
        raise ArithmeticError("Initial balanced cosine must exceed 0.99")
    for name, beta in BETAS.items():
        for k in _relax(model, ids, target, free, beta, STEPS):
            cos[f"{name}{k}"] = _cosine(bp, _gradients(model))
    return {"epoch": epoch, "gains": torch.stack([g.mean() for g in gains]).tolist(),
            "cosine": cos}


def update(model, ids, target, arm):
    if arm == "bp":
        _backprop(model, ids, target)
        return
    free = _free(model, ids)
    if arm == "balanced":
        precision, _ = _equilibrate(model, ids, free)
        beta, steps = .05, 50
    else:
        name = next(n for n in BETAS if arm.startswith(n))
        beta, steps, precision = BETAS[name], int(arm[len(name):]), None
    for _ in _relax(model, ids, target, free, beta, (steps,), precision):
        pass


def train(seed, arm, sequences, epochs, device="cpu"):
    if sequences < 32 or sequences % 32 or sequences > 8000 or epochs < 1:
        raise ValueError("Use a positive number of complete batches and epochs")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested for predictive coding but unavailable")
    d = data(seed, pc=True)
    torch.manual_seed(seed)
    # CPU initialization and CPU permutations keep the paired seeds intact.
    model = Braille().double().to(device)
    x, y = d.x[:sequences].to(device), d.y[:sequences].to(device)
    if arm == "bp":
        probe_x, probe_y = d.test_x[:32].to(device), d.test_y[:32].to(device)
    opt = torch.optim.Adam(model.parameters(), lr=.001)
    generator = torch.Generator().manual_seed(seed)
    rows = []
    for epoch in range(epochs + 1):
        if arm == "bp":
            rows.append(probe(model, probe_x, probe_y, epoch))
        if epoch == epochs:
            break
        order = torch.randperm(sequences, generator=generator).to(device)
        for ix in order.split(32):
            update(model, x[ix], y[ix], arm)
            opt.step()
    return {"arm": arm, "seed": seed, "sequences": sequences, "epochs": epochs,
            "device": device, "metrics": metrics(model.cpu(), d, seed), "trajectory": rows}


def run(out, seed, arm, sequences, epochs, device="cpu"):
    """Resume by arm and seed, including completed CPU arms from an earlier run."""
    dest = out / f"{arm}_{seed}.json"
    if dest.exists():
        summary = json.loads(dest.read_text())
        if (summary["arm"], summary["seed"], summary["sequences"], summary["epochs"]) != (
                arm, seed, sequences, epochs):
            raise ValueError(f"Different run in {dest}")
        return
    tmp = dest.with_suffix(".tmp")
    with tmp.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        # A different worker may have published the result before we got the lock.
        if dest.exists():
            tmp.unlink(missing_ok=True)
            return
        start = time.monotonic()
        summary = train(seed, arm, sequences, epochs, device=device)
        stream.truncate(0)
        stream.write(json.dumps(summary, allow_nan=False, indent=2) + "\n")
        stream.flush()
        tmp.replace(dest)
    print(f"{dest.name} in {time.monotonic() - start:.1f}s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("OUT"))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    p.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    p.add_argument("--sequences", type=int, default=512)
    p.add_argument("--epochs", type=int, default=5)
    args = p.parse_args()
    torch.set_num_threads(1)
    out = args.out / "explorativ" / "zug" / "pc"
    out.mkdir(exist_ok=True, parents=True)
    for seed in args.seeds:
        for arm in args.arms:
            run(out, seed, arm, args.sequences, args.epochs, args.device)


if __name__ == "__main__":
    main()
