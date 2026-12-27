"""Learning-rate schedule, parameter groups and the experimental NorMuonH update."""

from __future__ import annotations

import math

import pytest
import torch

from dauerfeuer import optim
from dauerfeuer.adapters.base import Geometry
from dauerfeuer.config import ArmSpec, TrainCfg
from dauerfeuer.neurons import QKNeurons
from dauerfeuer.optim import CombinedOptimizer, NorMuonH, build_optimizer, lr_factor, set_lr


def _student(spec: ArmSpec, seed: int = 0) -> QKNeurons:
    """A neuron layer with random non-zero weights on a made-up geometry (no model needed)."""
    geometry = Geometry(arch="test", layer=0, n_layers=1, d_model=12, d_head=4, n_q_heads=3, n_k_heads=2,
                        q_to_k=(0, 0, 1), scaling=0.5, rotary_dims=0, rope_base=10000.0, qk_norm=False,
                        native_qk_bias=False)
    student = QKNeurons(geometry, spec)
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in student.parameters():
            p.copy_(torch.randn(p.shape, generator=gen))
    return student


# ---------------------------------------------------------------------------- schedule
def test_schedule_values_at_the_breakpoints():
    total, warm, decay = 1000, 0.02, 0.75
    f = [lr_factor(step, total, warm, decay) for step in range(total + 1)]
    # warm-up: (step + 1) / (0.02 * 1000), strictly increasing, 1 from step 19 on
    assert f[0] == pytest.approx(1 / 20) and f[9] == pytest.approx(10 / 20) and f[18] == pytest.approx(19 / 20)
    assert all(b > a for a, b in zip(f[:19], f[1:20]))
    # plateau, including the first step of the decay branch (u = 0)
    assert all(v == 1.0 for v in f[19:751])
    # decay: sqrt(0.75 / f) * (1 - sqrt(u)); at f = 0.875 u = 0.5, at f = 0.9375 u = 0.75
    assert f[875] == pytest.approx(math.sqrt(0.75 / 0.875) * (1 - math.sqrt(0.5)), rel=1e-12)
    assert f[937] == pytest.approx(math.sqrt(0.75 / 0.937) * (1 - math.sqrt(0.187 / 0.25)), rel=1e-12)
    assert all(b < a for a, b in zip(f[750:total], f[751:total + 1]))
    # the last training step still moves, the end is exactly zero, nothing is negative
    assert f[total - 1] > 0.0 and f[total] == 0.0 and lr_factor(total + 7, total, warm, decay) == 0.0
    assert min(f) == 0.0


def test_schedule_edge_cases():
    # no warm-up, no decay
    assert lr_factor(0, 10, 0.0, 1.0) == 1.0 and lr_factor(9, 10, 0.0, 1.0) == 1.0
    assert lr_factor(10, 10, 0.0, 1.0) == 0.0
    # warm-up shorter than one step is capped at 1
    assert lr_factor(0, 4, 0.02, 0.75) == 1.0
    # hand-computed 5-step schedule: warm-up 2.5 steps, decay from f = 0.6
    got = [lr_factor(step, 5, 0.5, 0.6) for step in range(6)]
    want = [1 / 2.5, 2 / 2.5, 1.0, 1.0, math.sqrt(0.6 / 0.8) * (1 - math.sqrt(0.5)), 0.0]
    assert got == pytest.approx(want, rel=1e-12)
    for bad in [dict(step=0, total_steps=0, warmup_frac=0.02, decay_start_frac=0.75),
                dict(step=-1, total_steps=5, warmup_frac=0.02, decay_start_frac=0.75),
                dict(step=0, total_steps=5, warmup_frac=0.8, decay_start_frac=0.75),
                dict(step=0, total_steps=5, warmup_frac=0.0, decay_start_frac=0.0),
                dict(step=0, total_steps=5, warmup_frac=0.02, decay_start_frac=1.5)]:
        with pytest.raises(ValueError):
            lr_factor(**bad)


def test_set_lr_scales_the_base_rate_and_is_not_cumulative():
    student = _student(ArmSpec(name="a"))
    opt = build_optimizer(student, TrainCfg(lr=2e-3, lr_vec=5e-4), ArmSpec(name="a"))
    set_lr(opt, 0.5)
    set_lr(opt, 0.5)
    assert [g["lr"] for g in opt.param_groups] == pytest.approx([1e-3, 2.5e-4])
    set_lr(opt, 0.0)
    assert [g["lr"] for g in opt.param_groups] == [0.0, 0.0]
    assert [g["initial_lr"] for g in opt.param_groups] == pytest.approx([2e-3, 5e-4])
    for bad in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            set_lr(opt, bad)
    plain = torch.optim.SGD([torch.nn.Parameter(torch.zeros(2))], lr=0.1)
    with pytest.raises(KeyError):
        set_lr(plain, 0.5)


# ---------------------------------------------------------------------------- AdamW groups
def test_adamw_groups_cover_every_parameter_once():
    spec = ArmSpec(name="a4", static_bias=True, dense_rank=2, extra_neurons=3, lr_scale=3.0)
    student = _student(spec)
    cfg = TrainCfg(lr=2e-3, lr_vec=5e-4, weight_decay=0.1, betas=(0.8, 0.95))
    opt = build_optimizer(student, cfg, spec)
    assert isinstance(opt, torch.optim.AdamW)
    mats, vecs = opt.param_groups
    assert (mats["name"], vecs["name"]) == ("matrices", "vectors")
    want_mats = [s_.enc_w for s_ in (student.q, student.k)] + [s_.dec for s_ in (student.q, student.k)] \
        + [s_.dp_A for s_ in (student.q, student.k)] + [s_.dp_B for s_ in (student.q, student.k)]
    want_vecs = [s_.enc_b for s_ in (student.q, student.k)] + [s_.gain for s_ in (student.q, student.k)] \
        + [s_.dp_bias for s_ in (student.q, student.k)]
    assert sorted(map(id, mats["params"])) == sorted(map(id, want_mats))
    assert sorted(map(id, vecs["params"])) == sorted(map(id, want_vecs))
    assert sorted(map(id, mats["params"] + vecs["params"])) == sorted(map(id, student.parameters()))
    assert mats["lr"] == pytest.approx(6e-3) and mats["weight_decay"] == 0.1 and mats["betas"] == (0.8, 0.95)
    assert vecs["lr"] == pytest.approx(1.5e-3) and vecs["weight_decay"] == 0.0 and vecs["betas"] == (0.8, 0.95)
    assert mats["initial_lr"] == mats["lr"] and vecs["initial_lr"] == vecs["lr"]
    # lr_vec defaults to lr; arms without dense path have no dense-path tensors in any group
    plain = build_optimizer(_student(ArmSpec(name="a1")), TrainCfg(lr=2e-3), ArmSpec(name="a1", lr_scale=0.5))
    assert [g["lr"] for g in plain.param_groups] == pytest.approx([1e-3, 1e-3])
    assert [len(g["params"]) for g in plain.param_groups] == [4, 4]


def test_thresholds_get_a_group_of_their_own_with_lr_threshold():
    """``train.lr_threshold`` (docs/nachtrag.md, 27.12.2026): the thresholds of both sides of a
    ReLU arm leave the vector group for a group ``"thresholds"`` with their own rate times the
    arm's factor; the linear control has no thresholds and keeps two groups; so does every arm
    without the setting."""
    spec = ArmSpec(name="a3", static_bias=True, lr_scale=3.0)
    student = _student(spec)
    cfg = TrainCfg(lr=2e-3, lr_vec=5e-4, lr_threshold=1e-2)
    opt = build_optimizer(student, cfg, spec)
    assert [g["name"] for g in opt.param_groups] == ["matrices", "vectors", "thresholds"]
    groups = {g["name"]: g for g in opt.param_groups}
    assert sorted(map(id, groups["thresholds"]["params"])) == sorted(map(id, [student.q.enc_b, student.k.enc_b]))
    want_vecs = [student.q.gain, student.k.gain, student.q.dp_bias, student.k.dp_bias]
    assert sorted(map(id, groups["vectors"]["params"])) == sorted(map(id, want_vecs))
    assert sorted(id(p) for g in opt.param_groups for p in g["params"]) == sorted(map(id, student.parameters()))
    assert groups["thresholds"]["lr"] == pytest.approx(3e-2) and groups["thresholds"]["weight_decay"] == 0.0
    assert groups["vectors"]["lr"] == pytest.approx(1.5e-3) and groups["matrices"]["lr"] == pytest.approx(6e-3)
    assert all(g["initial_lr"] == g["lr"] for g in opt.param_groups)
    set_lr(opt, 0.5)
    assert groups["thresholds"]["lr"] == pytest.approx(1.5e-2)
    lin = ArmSpec(name="LIN", activation="identity", init="random", rate_cap=None)
    assert [g["name"] for g in build_optimizer(_student(lin), cfg, lin).param_groups] == ["matrices", "vectors"]
    plain = build_optimizer(_student(spec), TrainCfg(lr=2e-3), spec)
    assert [g["name"] for g in plain.param_groups] == ["matrices", "vectors"]
    combined = build_optimizer(_student(spec), TrainCfg(lr=2e-3, lr_threshold=1e-2, optimizer="normuonh"), spec)
    assert "thresholds" in [g.get("name") for g in combined.param_groups]
    with pytest.raises(ValueError):
        build_optimizer(_student(spec), _bad_threshold_cfg(), spec)


def _bad_threshold_cfg():
    """A TrainCfg with a non-positive ``lr_threshold``, past the config's own validation."""
    cfg = TrainCfg(lr=2e-3)
    object.__setattr__(cfg, "lr_threshold", 0.0)
    return cfg


def test_adamw_first_step_known_answer():
    """First Adam step with gradient g: p <- p * (1 - lr * wd) - lr * g / (|g| + eps).  With an
    all-ones gradient every matrix entry moves by lr_matrices (plus decay), every vector entry
    by lr_vectors; the schedule factor scales both."""
    spec = ArmSpec(name="a3", static_bias=True, lr_scale=2.0)
    student = _student(spec)
    cfg = TrainCfg(lr=1e-2, lr_vec=3e-3, weight_decay=0.5)
    opt = build_optimizer(student, cfg, spec)
    before = {name: p.detach().clone() for name, p in student.named_parameters()}
    for p in student.parameters():
        p.grad = torch.ones_like(p)
    set_lr(opt, 0.25)
    opt.step()
    lr_m, lr_v = 1e-2 * 2.0 * 0.25, 3e-3 * 2.0 * 0.25
    for name, p in student.named_parameters():
        if name.split(".")[1] in ("enc_w", "dec"):
            want = before[name] * (1 - lr_m * 0.5) - lr_m
        else:
            want = before[name] - lr_v
        assert torch.allclose(p, want, atol=1e-7, rtol=0), name


def test_invalid_learning_rates_are_refused():
    student = _student(ArmSpec(name="a"))
    with pytest.raises(ValueError):
        build_optimizer(student, TrainCfg(lr=0.0), ArmSpec(name="a"))
    with pytest.raises(ValueError):
        build_optimizer(student, TrainCfg(lr=1e-3, lr_vec=0.0), ArmSpec(name="a"))


# ---------------------------------------------------------------------------- matrix helpers
@pytest.mark.parametrize("shape", [(3, 8, 20), (3, 20, 8), (2, 6, 6)])
def test_newton_schulz_keeps_singular_vectors_and_flattens_singular_values(shape):
    g = torch.randn(*shape, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    out = optim.newton_schulz(g)
    assert out.shape == g.shape
    U, S, Vh = torch.linalg.svd(g, full_matrices=False)
    assert float((S.min(dim=-1).values / g.flatten(1).norm(dim=1)).min()) > 0.01  # premise of the band below
    core = U.transpose(-2, -1) @ out @ Vh.transpose(-2, -1)  # diagonal iff singular vectors are kept
    diag = torch.diagonal(core, dim1=-2, dim2=-1)
    assert float((core - torch.diag_embed(diag)).abs().max()) < 1e-10
    assert float(diag.min()) > 0.68 and float(diag.max()) < 1.14
    # exactly: the source's quintic applied five times to the singular values of G / ||G||_F
    sv = S / g.flatten(1).norm(dim=1, keepdim=True)
    for _ in range(5):
        sv = 3.4445 * sv - 4.7750 * sv**3 + 2.0315 * sv**5
    assert torch.allclose(diag, sv, rtol=1e-9, atol=0)
    # the result does not depend on the scale of the input, not even at extreme scales
    assert torch.allclose(optim.newton_schulz(g * 1e-3), out, atol=1e-12)
    g32 = g.float()
    for scale in (1e-30, 1e30):
        assert torch.allclose(optim.newton_schulz(g32 * scale), optim.newton_schulz(g32), atol=1e-4)
    assert optim.newton_schulz(torch.zeros(shape)).abs().max() == 0


def test_spectral_norm_estimate_known_answers():
    gen = torch.Generator().manual_seed(2)
    # exact for rank-1 matrices: |a| * |b|
    a = torch.randn(4, 12, 1, dtype=torch.float64, generator=gen)
    b = torch.randn(4, 1, 7, dtype=torch.float64, generator=gen)
    want = a.flatten(1).norm(dim=1) * b.flatten(1).norm(dim=1)
    assert torch.allclose(optim.spectral_norm_estimate(a @ b), want, rtol=1e-12)
    # in general: a lower bound of the true spectral norm, at least the largest row norm
    u = torch.randn(6, 12, 7, dtype=torch.float64, generator=gen)
    est, true = optim.spectral_norm_estimate(u), torch.linalg.matrix_norm(u, ord=2)
    assert (est <= true * (1 + 1e-12)).all() and (est >= u.norm(dim=-1).amax(dim=-1) * (1 - 1e-12)).all()
    assert (est > 0.8 * true).all()
    # a matrix with a clear spectral gap is estimated accurately after three iterations
    gap = torch.diag(torch.tensor([5.0, 1.0, 0.5, 0.1], dtype=torch.float64))
    rot = torch.linalg.qr(torch.randn(4, 4, dtype=torch.float64, generator=gen)).Q
    assert float(optim.spectral_norm_estimate(rot @ gap @ rot.T)) == pytest.approx(5.0, rel=1e-3)
    # scale handling: zero stays zero, tiny matrices do not underflow
    assert optim.spectral_norm_estimate(torch.zeros(2, 3, 4)).tolist() == [0.0, 0.0]
    tiny = optim.spectral_norm_estimate(torch.full((1, 3, 4), 1e-30))
    assert float(tiny) == pytest.approx(math.sqrt(12) * 1e-30, rel=1e-5)


# ---------------------------------------------------------------------------- NorMuonH
@pytest.mark.parametrize("rows, cols", [(2, 8), (8, 2), (2, 2)])
def test_normuonh_first_step_by_hand(rows, cols):
    """W = e1 e1^T, G = g * e2 e2^T (rank 1, orthogonal to W).  Orthogonalisation, row-wise
    normalisation and spectral normalisation turn G into exactly e2 e2^T, the tangent
    projection changes nothing, so W' = e1 e1^T - lr * sqrt(R/C) * e2 e2^T and the retraction
    divides by sqrt(1 + lr^2 R/C).  A head with zero gradient does not move."""
    lr = 0.1
    w = torch.zeros(2, rows, cols)
    w[0, 0, 0], w[1, 0, 0] = 1.0, 3.0
    p = torch.nn.Parameter(w.clone())
    opt = NorMuonH([p], lr=lr)
    p.grad = torch.zeros_like(w)
    p.grad[0, 1, 1] = 0.37
    opt.step()
    step = lr * math.sqrt(rows / cols)
    want = torch.zeros(rows, cols)
    want[0, 0], want[1, 1] = 1.0, -step
    want = want / math.sqrt(1 + step * step)
    assert torch.allclose(p[0], want, atol=1e-7)
    assert torch.equal(p[1], w[1])
    assert torch.allclose(p.detach().flatten(1).norm(dim=1), torch.tensor([1.0, 3.0]), atol=1e-6)
    # the sign of the gradient decides the direction, its size does not matter
    q = torch.nn.Parameter(w.clone())
    opt_q = NorMuonH([q], lr=lr)
    q.grad = torch.zeros_like(w)
    q.grad[0, 1, 1] = -4e3
    opt_q.step()
    assert float(q[0, 1, 1]) == pytest.approx(-float(p[0, 1, 1]), rel=1e-5)


def _normuonh_by_the_book(w0, grads, lr):
    """The update of the source's sentence written out per head with plain loops: momentum
    0.95 (moving average) -> 5 Newton-Schulz steps (3.4445, -4.7750, 2.0315) from G / ||G||_F
    -> second moment per row (beta2 0.95, eps 1e-8) -> projection onto the tangent space of
    the sphere -> 3-step power iteration (started from the largest row) -> step
    lr * sqrt(R / C) -> back onto the sphere of the initial Frobenius norm."""
    heads, rows, cols = w0.shape
    w, m, v = w0.clone(), torch.zeros_like(w0), torch.zeros(heads, rows, dtype=w0.dtype)
    rho = [w0[h].norm() for h in range(heads)]
    for g in grads:
        for h in range(heads):
            m[h] = 0.95 * m[h] + 0.05 * g[h]
            x = m[h] / m[h].norm()
            for _ in range(5):
                a = x @ x.T
                x = 3.4445 * x - 4.7750 * a @ x + 2.0315 * a @ a @ x
            u = torch.zeros_like(x)
            for r in range(rows):
                v[h, r] = 0.95 * v[h, r] + 0.05 * (x[r] ** 2).mean()
                u[r] = x[r] / (v[h, r].sqrt() + 1e-8)
            u = u - (u * w[h]).sum() / (w[h] * w[h]).sum() * w[h]
            right = u[int(u.norm(dim=1).argmax())].clone()
            right = right / right.norm()
            for _ in range(3):
                left = u @ right
                left = left / left.norm()
                right = u.T @ left
                right = right / right.norm()
            sigma = (u @ right).norm()
            w[h] = w[h] - lr * math.sqrt(rows / cols) * u / sigma
            w[h] = w[h] * rho[h] / w[h].norm()
    return w


@pytest.mark.parametrize("shape", [(2, 3, 7), (2, 7, 3), (3, 4, 4)])
def test_normuonh_equals_the_update_written_out_per_head(shape):
    gen = torch.Generator().manual_seed(6)
    w0 = torch.randn(*shape, dtype=torch.float64, generator=gen) * torch.tensor([0.5, 2.0, 1.0])[:shape[0], None, None]
    grads = [torch.randn(*shape, dtype=torch.float64, generator=gen) for _ in range(4)]
    grads[2][0] = grads[1][0] * 1e-6  # the size of a gradient changes the momentum mix, nothing else
    p = torch.nn.Parameter(w0.clone())
    opt = NorMuonH([p], lr=0.05)
    assert (opt.defaults["momentum"], opt.defaults["beta2"], opt.defaults["eps"]) == (0.95, 0.95, 1e-8)
    for i, g in enumerate(grads, start=1):
        p.grad = g.clone()
        opt.step()
        assert torch.allclose(p, _normuonh_by_the_book(w0, grads[:i], 0.05), rtol=1e-9, atol=1e-12), i
    assert (p - w0).abs().max() > 0.01


def test_normuonh_keeps_head_norms_and_reduces_least_squares_loss():
    gen = torch.Generator().manual_seed(3)
    heads, rows, cols = 3, 6, 10
    w0 = torch.randn(heads, rows, cols, generator=gen)
    w0 = w0 * torch.tensor([0.3, 0.6, 1.0])[:, None, None]  # different radius per head
    radius = w0.flatten(1).norm(dim=1)
    target = torch.randn(heads, rows, cols, generator=gen)
    target = target * (radius / target.flatten(1).norm(dim=1))[:, None, None]  # reachable on the spheres
    x = torch.randn(200, cols, generator=gen)
    y = torch.einsum("nc,hrc->nhr", x, target)
    p = torch.nn.Parameter(w0.clone())
    opt = NorMuonH([p], lr=0.2)
    history = []
    for _ in range(300):
        loss = (torch.einsum("nc,hrc->nhr", x, p) - y).pow(2).mean()
        history.append(float(loss.detach()))
        loss.backward()
        opt.step()
        opt.zero_grad()
        assert torch.allclose(p.detach().flatten(1).norm(dim=1), radius, rtol=1e-5)
    # steps have a fixed size (lr * sqrt(R/C) in spectral norm), so the loss falls to a floor
    # set by that size instead of converging: 13.5 -> 0.19 after 100 steps -> 0.010 at the end
    assert history[100] < 0.1 * history[0]
    assert history[-1] < 0.01 * history[0]


def test_normuonh_momentum_and_state_roundtrip(tmp_path):
    gen = torch.Generator().manual_seed(4)
    w0 = torch.randn(2, 5, 7, generator=gen)
    grads = [torch.randn(2, 5, 7, generator=gen) for _ in range(6)]

    def run(p, opt, steps):
        for g in steps:
            p.grad = g.clone()
            opt.step()
            opt.zero_grad()

    full = torch.nn.Parameter(w0.clone())
    opt_full = NorMuonH([full], lr=0.05)
    run(full, opt_full, grads)
    # interrupted after three steps, state through a weights_only checkpoint, then three more
    part = torch.nn.Parameter(w0.clone())
    opt_part = NorMuonH([part], lr=0.05)
    run(part, opt_part, grads[:3])
    torch.save({"p": part.detach(), "opt": opt_part.state_dict()}, tmp_path / "c.pt")
    ckpt = torch.load(tmp_path / "c.pt", weights_only=True)
    resumed = torch.nn.Parameter(torch.randn(2, 5, 7))  # other weights: another initial radius
    opt_resumed = NorMuonH([resumed], lr=0.05)
    with torch.no_grad():
        resumed.copy_(ckpt["p"])
    opt_resumed.load_state_dict(ckpt["opt"])
    run(resumed, opt_resumed, grads[3:])
    assert torch.equal(resumed, full)
    assert torch.allclose(resumed.detach().flatten(1).norm(dim=1), w0.flatten(1).norm(dim=1), rtol=1e-5)
    # momentum: a step with zero gradient still moves the weights (and keeps the norm)
    before = full.detach().clone()
    run(full, opt_full, [torch.zeros(2, 5, 7)])
    assert (full - before).abs().max() > 1e-4
    assert torch.allclose(full.detach().flatten(1).norm(dim=1), w0.flatten(1).norm(dim=1), rtol=1e-5)


def test_normuonh_refuses_what_it_cannot_handle():
    with pytest.raises(ValueError):
        NorMuonH([torch.nn.Parameter(torch.randn(4, 5))], lr=0.1)  # not [H, R, C]
    zero_head = torch.randn(2, 3, 4)
    zero_head[1] = 0
    with pytest.raises(ValueError):
        NorMuonH([torch.nn.Parameter(zero_head)], lr=0.1)  # degenerate sphere
    with pytest.raises(ValueError):
        NorMuonH([torch.nn.Parameter(torch.randn(2, 3, 4))], lr=0.0)


def test_normuonh_combination_groups_and_checkpoint(tmp_path):
    spec = ArmSpec(name="a4", static_bias=True, dense_rank=2, lr_scale=2.0)
    cfg = TrainCfg(lr=1e-2, lr_vec=3e-3, weight_decay=0.1, optimizer="normuonh")

    def fresh():
        student = _student(spec, seed=5)
        return student, build_optimizer(student, cfg, spec)

    student, opt = fresh()
    assert isinstance(opt, CombinedOptimizer)
    groups = {g["name"]: g for g in opt.param_groups}
    assert set(groups) == {"sphere", "matrices", "vectors"}
    sides = (student.q, student.k)
    assert sorted(map(id, groups["sphere"]["params"])) == sorted(id(t) for s_ in sides for t in (s_.enc_w, s_.dec))
    assert sorted(map(id, groups["matrices"]["params"])) == sorted(id(t) for s_ in sides for t in (s_.dp_A, s_.dp_B))
    assert sorted(map(id, groups["vectors"]["params"])) == sorted(
        id(t) for s_ in sides for t in (s_.enc_b, s_.gain, s_.dp_bias))
    assert sum(len(g["params"]) for g in opt.param_groups) == len(list(student.parameters()))
    assert groups["sphere"]["lr"] == pytest.approx(2e-2) and groups["matrices"]["lr"] == pytest.approx(2e-2)
    assert groups["vectors"]["lr"] == pytest.approx(6e-3)
    assert groups["matrices"]["weight_decay"] == 0.1 and groups["vectors"]["weight_decay"] == 0.0
    assert all(g["initial_lr"] == g["lr"] for g in opt.param_groups)
    set_lr(opt, 0.5)
    assert {g["name"]: g["lr"] for g in opt.param_groups} == pytest.approx(
        {"sphere": 1e-2, "matrices": 1e-2, "vectors": 3e-3})

    def steps(student, opt, seeds):
        for seed in seeds:
            gen = torch.Generator().manual_seed(seed)
            for p in student.parameters():
                p.grad = torch.randn(p.shape, generator=gen)
            set_lr(opt, 0.5)
            opt.step()
            opt.zero_grad(set_to_none=True)
            assert all(p.grad is None for p in student.parameters())

    radius = {(i, name): getattr(s_, name).detach().flatten(1).norm(dim=1).clone()
              for i, s_ in enumerate(sides) for name in ("enc_w", "dec")}
    steps(student, opt, [10, 11, 12, 13])
    for (i, name), r in radius.items():  # sphere-constrained matrices keep their per-head norm
        assert torch.allclose(getattr(sides[i], name).detach().flatten(1).norm(dim=1), r, rtol=1e-5)
    assert not torch.allclose(student.q.dp_A.detach().flatten(1).norm(dim=1),
                              _student(spec, seed=5).q.dp_A.flatten(1).norm(dim=1), rtol=1e-3)  # AdamW part is free
    # checkpoint after two steps, readable with weights_only, continues identically
    other, opt_other = fresh()
    steps(other, opt_other, [10, 11])
    torch.save({"model": other.state_dict(), "opt": opt_other.state_dict()}, tmp_path / "c.pt")
    ckpt = torch.load(tmp_path / "c.pt", weights_only=True)
    resumed, opt_resumed = fresh()
    resumed.load_state_dict(ckpt["model"])
    opt_resumed.load_state_dict(ckpt["opt"])
    steps(resumed, opt_resumed, [12, 13])
    for a, b in zip(resumed.parameters(), student.parameters()):
        assert torch.equal(a, b)
    with pytest.raises(ValueError):
        opt_resumed.load_state_dict({"adamw": ckpt["opt"]["adamw"]})
    with pytest.raises(ValueError):  # one parameter in two optimisers
        CombinedOptimizer({"a": torch.optim.SGD([student.q.gain], lr=0.1),
                           "b": torch.optim.SGD([student.q.gain], lr=0.1)})
