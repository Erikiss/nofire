"""Known-answer tests for the neuron layer and its initialisation."""

from __future__ import annotations

import itertools
import json

import pytest
import torch

from dauerfeuer.adapters import make_adapter
from dauerfeuer.config import ArmSpec
from dauerfeuer.init_ica import build_student, fastica, fit_basis
from dauerfeuer.neurons import FoldedQK, FoldedSide, load_folded, save_folded
from dauerfeuer.utils import sha256_file


def _calib(adapter, model, n_seq=24, T=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, 257, (n_seq, T), generator=g)
    x = adapter.capture_x(model, ids)
    return x[:, 8:].reshape(-1, x.shape[-1]), ids


def _models(which, tiny_neox, tiny_qwen):
    return tiny_neox if which == "neox" else tiny_qwen


def test_fastica_recovers_sources():
    torch.manual_seed(0)
    N, d = 20000, 6
    S = torch.distributions.Laplace(0.0, 1.0).sample((N, d)) ** 3  # skewed, heavy tailed, independent
    S = S - S.mean(0)
    A = torch.randn(d, d)
    U, info = fastica(S @ A.T + 3.0, seed=1)
    assert info["converged"] == 1.0
    P = (U @ A.double()).abs()  # should be a scaled permutation
    P = P / P.max(dim=1, keepdim=True).values
    assert (P > 0.2).sum() == d  # exactly one dominant source per component
    est = (S @ A.T + 3.0).double() @ U.T
    est = est - est.mean(0)
    assert torch.allclose(est.var(0), torch.ones(d, dtype=torch.float64), atol=1e-2)
    assert ((est ** 3).mean(0) > 0).all()


@pytest.mark.parametrize("which", ["neox", "qwen"])
def test_identity_init_reproduces_native_qk(which, tiny_neox, tiny_qwen):
    model = _models(which, tiny_neox, tiny_qwen)
    adapter = make_adapter(model, 1)
    xc, ids = _calib(adapter, model)
    basis = fit_basis(adapter, xc, seed=0, max_iter=15)
    spec = ArmSpec(name="ident", init="ica_identity", rate_cap=None)
    student, diag = build_student(spec, adapter, basis, xc, seed=0)
    assert diag["q_identity_rel_err"] < 5e-3 and diag["k_identity_rel_err"] < 5e-3
    student.eval()
    x = adapter.capture_x(model, ids[:2])
    q, k = student(x)
    qn, kn = adapter.native_q(x), adapter.native_k(x)
    assert (q.y - qn).abs().max() / qn.abs().mean() < 5e-3
    assert (k.y - kn).abs().max() / kn.abs().mean() < 5e-3
    # hooked into the model, the next-token distribution is unchanged
    folded = student.fold()
    base = model(input_ids=ids[:2]).logits.double()
    with adapter.replaced(lambda xx: folded.attend(adapter, xx)["out"]):
        new = model(input_ids=ids[:2]).logits.double()
    lp0, lp1 = torch.log_softmax(base, -1), torch.log_softmax(new, -1)
    kl = float((lp0.exp() * (lp0 - lp1)).sum(-1).mean())
    assert abs(kl) < 1e-6


@pytest.mark.parametrize("which", ["neox", "qwen"])
def test_quantile_init_hits_target_rate(which, tiny_neox, tiny_qwen):
    model = _models(which, tiny_neox, tiny_qwen)
    adapter = make_adapter(model, 1)
    xc, _ = _calib(adapter, model)
    basis = fit_basis(adapter, xc, seed=0, max_iter=15)
    for rate in (0.07, 0.05):
        spec = ArmSpec(name=f"cap{rate}", rate_cap=rate)
        student, diag = build_student(spec, adapter, basis, xc, seed=0)
        student.eval()
        q, k = student(xc[None])
        for side in (q, k):
            r = side.fired.float().mean(dim=(0, 1))  # [H, M]
            assert abs(float(r.mean()) - rate) < 0.004
            assert float((r - rate).abs().max()) < 0.01
        g = student.q.gain
        assert float(g.min()) >= 0.8 - 1e-6 and float(g.max()) <= 2.5 + 1e-6


@pytest.mark.parametrize("which", ["neox", "qwen"])
def test_fold_equals_eval_forward_and_roundtrip(which, tiny_neox, tiny_qwen, tmp_path):
    model = _models(which, tiny_neox, tiny_qwen)
    adapter = make_adapter(model, 1)
    xc, ids = _calib(adapter, model)
    basis = fit_basis(adapter, xc, seed=0, max_iter=15)
    spec = ArmSpec(name="a4", static_bias=True, dense_rank=2, extra_neurons=3)
    student, _ = build_student(spec, adapter, basis, xc, seed=0)
    with torch.no_grad():  # make every part non-trivial
        student.q.dp_bias.normal_()
        student.k.dp_bias.normal_()
        student.q.dp_B.normal_()
        student.k.dp_B.normal_()
        student.q.dec[:, -3:].normal_()
        student.k.gain.uniform_(0.5, 2.0)
        student.k.pin_mean.add_(0.3)
        student.k.pin_var.mul_(1.7)
    student.eval()
    x = adapter.capture_x(model, ids[:2])
    q, k = student(x)
    folded = student.fold()
    assert torch.allclose(folded.q(x), q.y, atol=1e-4, rtol=1e-4)
    assert torch.allclose(folded.k(x), k.y, atol=1e-4, rtol=1e-4)
    z, neuron, dense = folded.k.forward_parts(x)
    assert torch.equal(z > 0, k.fired)
    path = str(tmp_path / "arm.safetensors")
    save_folded(path, folded, {"arm": "a4", "seed": 0})
    again, meta = load_folded(path)
    assert meta["arm"] == "a4" and meta["activation"] == "relu"
    assert torch.equal(again.q(x), folded.q(x)) and torch.equal(again.k(x), folded.k(x))


def test_pinning_uses_batch_stats_in_training_and_ema_in_eval(tiny_neox):
    adapter = make_adapter(tiny_neox, 1)
    xc, ids = _calib(adapter, tiny_neox)
    basis = fit_basis(adapter, xc, seed=0, max_iter=15)
    student, _ = build_student(ArmSpec(name="a1"), adapter, basis, xc, seed=0)
    x = adapter.capture_x(tiny_neox, ids[:4])
    assert student.k.pin and not student.q.pin
    before = student.k.pin_mean.clone()
    student.train()
    out_train = student.k(x * 1.5)
    assert not torch.equal(student.k.pin_mean, before)  # EMA moved
    # standardised part has zero mean / unit variance over the batch (positions >= 1)
    core = (out_train.pre - student.k.enc_b)[:, 1:].reshape(-1, *out_train.pre.shape[2:])
    assert core.mean(0).abs().max() < 1e-4
    assert (core.var(0, unbiased=False) - 1).abs().max() < 1e-2
    student.eval()
    frozen = student.k.pin_mean.clone()
    student.k(x * 3.0)
    assert torch.equal(student.k.pin_mean, frozen)


def test_capacity_control_and_dense_path_start_as_the_base_arm(tiny_neox):
    """Extra neurons (zero decoder) and the dense path (B = 0, c = 0) must not change the
    initial function, so that all arms of a seed start from the same point."""
    adapter = make_adapter(tiny_neox, 1)
    xc, ids = _calib(adapter, tiny_neox)
    basis = fit_basis(adapter, xc, seed=0, max_iter=15)
    x = adapter.capture_x(tiny_neox, ids[:2])
    outs = []
    for spec in (ArmSpec(name="a1"), ArmSpec(name="k4", extra_neurons=5),
                 ArmSpec(name="a4", static_bias=True, dense_rank=4)):
        s, _ = build_student(spec, adapter, basis, xc, seed=0)
        s.eval()
        q, k = s(x)
        outs.append((q.y, k.y))
    for q, k in outs[1:]:
        assert torch.allclose(q, outs[0][0], atol=1e-5) and torch.allclose(k, outs[0][1], atol=1e-5)


def test_retract_restores_norms_and_masks_silence_neurons(tiny_neox):
    adapter = make_adapter(tiny_neox, 1)
    xc, ids = _calib(adapter, tiny_neox)
    basis = fit_basis(adapter, xc, seed=0, max_iter=15)
    s, _ = build_student(ArmSpec(name="a1"), adapter, basis, xc, seed=0)
    r0 = s.q.radius_dec.clone()
    with torch.no_grad():
        s.q.dec.mul_(1.3)
        s.q.enc_w.mul_(0.7)
    s.retract()
    assert torch.allclose(s.q.dec.flatten(1).norm(dim=1), r0, rtol=1e-5)
    assert torch.allclose(s.q.enc_w.flatten(1).norm(dim=1), s.q.radius_w, rtol=1e-5)
    s.eval()
    x = adapter.capture_x(tiny_neox, ids[:1])
    mask = torch.ones(s.q.n_heads, s.q.n_neurons)
    mask[:, :7] = 0
    full, part = s.q(x), s.q(x, mask)
    assert (part.z[..., :7] == 0).all()
    removed = torch.einsum("...hm,hmd->...hd", full.z[..., :7], s.q.dec[:, :7]) * s.q.gain[:, None]
    assert torch.allclose(full.y - part.y, removed, atol=1e-5)


def test_linear_control_spec_rules():
    from dauerfeuer.config import ConfigError

    with pytest.raises(ConfigError):
        ArmSpec(name="lin", activation="identity", rate_cap=0.07, init="random")
    with pytest.raises(ConfigError):
        ArmSpec(name="lin", activation="identity", rate_cap=None, init="ica_quantile")
    with pytest.raises(ConfigError):
        ArmSpec(name="bad", rate_cap=0.07, budget_from="a1")
    spec = ArmSpec(name="lin", activation="identity", rate_cap=None, init="random")
    assert spec.phase == 1 and ArmSpec(name="a2", rate_cap=None, budget_from="a1").phase == 2


def test_linear_control_is_linear(tiny_neox):
    adapter = make_adapter(tiny_neox, 1)
    xc, ids = _calib(adapter, tiny_neox)
    spec = ArmSpec(name="lin", activation="identity", rate_cap=None, init="random")
    s, _ = build_student(spec, adapter, None, xc, seed=0)
    s.eval()
    assert not s.k.pin
    x = adapter.capture_x(tiny_neox, ids[:1])
    a, b = s.q(x).y, s.q(2 * x).y
    c = s.q(torch.zeros_like(x)).y
    assert torch.allclose(b - c, 2 * (a - c), atol=1e-4, rtol=1e-4)
    # output starts at the native scale
    qn = adapter.native_q(xc[None])
    ratio = s.q(xc[None]).y.pow(2).mean().sqrt() / qn.pow(2).mean().sqrt()
    assert 0.3 < float(ratio) < 3.0


def test_equal_weights_and_metadata_give_equal_files(tmp_path, monkeypatch):
    """Later stages identify weights by the SHA-256 of the file: equal content must give equal
    bytes, whatever the order of the metadata or of the state.  (safetensors alone writes its
    metadata in hash-map order, a different file almost every time.)  The files read back with
    safetensors' own reader, and their header lists the metadata keys sorted."""
    gen = torch.Generator().manual_seed(0)

    def side(H, dense):
        r = (lambda *shape: torch.randn(*shape, generator=gen))
        return FoldedSide(W=r(H, 5, 8), b=r(H, 5), dec=r(H, 5, 4), dp_bias=r(H, 4) if dense else None,
                          dp_A=r(H, 2, 8) if dense else None, dp_B=r(H, 4, 2) if dense else None)

    folded = FoldedQK(q=side(4, dense=True), k=side(2, dense=False))
    meta = {"arm": "A4r2", "seed": 3, "n_parameters": "4321", "budget_from": "A1", "note": "Ünïcode, \"quoted\""}
    real_state = FoldedQK.state
    digests, paths = set(), []
    for i, keys in enumerate(itertools.islice(itertools.permutations(meta), 0, None, 7)):
        if i == 3:  # the same tensors handed over in the opposite order
            monkeypatch.setattr(FoldedQK, "state", lambda self: dict(reversed(real_state(self).items())))
        path = tmp_path / f"w{i}.safetensors"
        save_folded(str(path), folded, {k: meta[k] for k in keys})
        monkeypatch.setattr(FoldedQK, "state", real_state)
        digests.add(sha256_file(path))
        paths.append(path)
    assert len(paths) == 18 and len(digests) == 1

    raw = paths[0].read_bytes()
    n = int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8:8 + n])
    assert n % 8 == 0 and list(header) == ["__metadata__", "k.W", "k.b", "k.dec", "q.W", "q.b", "q.dec",
                                           "q.dp_A", "q.dp_B", "q.dp_bias"]  # tensors in the order of their data
    assert header["__metadata__"] == {"activation": "relu", **{k: str(v) for k, v in sorted(meta.items())}}
    assert list(header["__metadata__"]) == sorted(header["__metadata__"])
    again, stored = load_folded(str(paths[0]))
    assert stored == header["__metadata__"]
    for name, tensor in folded.state().items():
        assert torch.equal(again.state()[name], tensor), name

    # and different content gives a different file
    save_folded(str(tmp_path / "other_meta.safetensors"), folded, {**meta, "seed": 4})
    folded.k.b[0, 0] = torch.nextafter(folded.k.b[0, 0], torch.tensor(float("inf")))
    save_folded(str(tmp_path / "other_weight.safetensors"), folded, meta)
    others = {sha256_file(tmp_path / f"other_{what}.safetensors") for what in ("meta", "weight")}
    assert len(others) == 2 and not others & digests


def test_headers_of_every_length_are_padded_with_spaces_to_a_multiple_of_8(tmp_path):
    """safetensors puts the tensor data at a multiple of 8 bytes and pads its header with
    spaces; a header padded with NUL bytes does not load.  Metadata of 8 consecutive lengths
    need every padding from 0 to 7 bytes: each header is JSON followed by spaces only, its
    length a multiple of 8, and the file loads."""
    gen = torch.Generator().manual_seed(1)
    r = (lambda *shape: torch.randn(*shape, generator=gen))
    folded = FoldedQK(q=FoldedSide(W=r(2, 3, 4), b=r(2, 3), dec=r(2, 3, 4)),
                      k=FoldedSide(W=r(1, 3, 4), b=r(1, 3), dec=r(1, 3, 4)))
    padding = set()
    for extra in range(8):
        path = tmp_path / f"w{extra}.safetensors"
        save_folded(str(path), folded, {"note": "x" * extra})
        raw = path.read_bytes()
        n = int.from_bytes(raw[:8], "little")
        text = raw[8:8 + n].decode("utf-8")
        body = text.rstrip(" ")
        assert n % 8 == 0 and body.endswith("}"), (extra, text[-10:])  # nothing but spaces after the JSON
        assert json.loads(text)["__metadata__"]["note"] == "x" * extra
        padding.add(len(text) - len(body))
        again, meta = load_folded(str(path))
        assert meta["note"] == "x" * extra
        for name, tensor in folded.state().items():
            assert torch.equal(again.state()[name], tensor), (extra, name)
    assert padding == set(range(8))

