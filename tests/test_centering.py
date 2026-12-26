"""Fixed centring of the encoder input of the sides without pinning (``QKSide.x_center``).

The layer input has a large mean over tokens (tiny NeoX, layer 1: |mean x| / rms|x| = 0.7;
Pythia-410m, layer 8: 0.45).  The identity straight-through gradient of the firing-rate hinge
(carrier ``pre.mean((0, 1))``) reaches the encoder weights along the batch mean of what the
encoder reads, and AdamW normalises every entry, so one step moves the offset of a
pre-activation by ``lr * ||mean_batch(x - c)||_1``.  Reading ``x - c`` with ``c`` the
calibration mean leaves the function as it is; what is left of that step is the deviation
of the batch mean from ``c``, whose direction changes in part from batch to batch.

Known answers here: ``set_center`` and the centring in ``build_student`` keep the function
(also with every part of the dense path and every decoder non-zero); the fold is
``W x + (b - W c)``; a pinned side ignores the centre; a state dict from before the
centring is refused with the reason, also when a training run is resumed from it; the format
marker that the trainer's run identity carries is set; one AdamW step of the hinge moves the
offset by exactly ``lr * ||mean_batch(x - c)||_1 + lr_vec``; and a short training run on the
tiny NeoX layer collapses the uncentred query side, not the centred one.  The switch
``ArmSpec.center_inputs``: on (the default) builds the student of before, bit for bit; off
builds it without ``set_center`` (zero centre on both sides) and starts from the same function;
the YAML key takes a real bool only.
"""

from __future__ import annotations

import copy
import dataclasses

import pytest
import torch
import torch.nn.functional as F

from conftest import make_session, tiny_cfg
from dauerfeuer import losses, neurons, train
from dauerfeuer.adapters import make_adapter
from dauerfeuer.config import ArmSpec, ConfigError, TrainCfg, load_config
from dauerfeuer.init_ica import build_student, fit_basis
from dauerfeuer.neurons import QKNeurons, QKSide
from dauerfeuer.optim import build_optimizer
from dauerfeuer.utils import atomic_torch_save, torch_load

SIDES = ("q", "k")
# every kind of arm: cap, budget, dense start, static bias, dense path, capacity control,
# linear control (both sides unpinned) and a pinned query side with an unpinned key side
ARMS = [
    ArmSpec(name="A1", rate_cap=0.2),
    ArmSpec(name="A2", rate_cap=None, budget_from="A1"),
    ArmSpec(name="A2dense", rate_cap=None, budget_from="A1", init="ica_identity", budget_ramp_frac=0.5),
    ArmSpec(name="A3", rate_cap=0.2, static_bias=True),
    ArmSpec(name="A4r2", rate_cap=0.2, static_bias=True, dense_rank=2),
    ArmSpec(name="K2", rate_cap=0.2, extra_neurons=3),
    ArmSpec(name="LIN", activation="identity", init="random", rate_cap=None),
    ArmSpec(name="QP", rate_cap=0.2, q_pin=True, k_pin=False),
]


def _setup(which, tiny_neox, tiny_qwen):
    """Model, adapter of layer 1, calibration inputs ``[N, d_model]`` and the ICA basis."""
    model = tiny_neox if which == "neox" else tiny_qwen
    ad = make_adapter(model, 1)
    ids = torch.randint(0, 257, (24, 64), generator=torch.Generator().manual_seed(0))
    xc = ad.capture_x(model, ids)[:, 8:].reshape(-1, ad.geometry.d_model)
    return model, ad, xc, fit_basis(ad, xc, seed=0, max_iter=15)


def _inputs(ad, model, n, T, seed):
    return ad.capture_x(model, torch.randint(0, 257, (n, T), generator=torch.Generator().manual_seed(seed)))


def _student(spec, ad, basis, xc):
    return build_student(spec, ad, None if spec.init == "random" else basis, xc, seed=0)


def _rel(a, b):
    """max |a - b| / max |b|."""
    return float((a - b).abs().max() / b.abs().max())


def _flips_only_at_zero(fired, ref_fired, ref_pre, tol=1e-5):
    """``fired`` differs from ``ref_fired`` only where the reference pre-activation is within
    float32 rounding of the threshold."""
    near = ref_pre.abs() <= tol * ref_pre.abs().max()
    return bool(((fired != ref_fired) <= near).all())


def _make_every_part_count(student, gen):
    """Draw at random (in place) what the initialisation leaves at zero or one: decoders (also
    those of the extra neurons), gains, static bias and the ``B`` of the low-rank path.  As
    built these would hide a dense path or a decoder that read the centred input."""
    with torch.no_grad():
        for side in SIDES:
            s = student.side(side)
            s.dec.add_(0.3 * s.dec.abs().mean() * torch.randn(s.dec.shape, generator=gen))
            s.gain.uniform_(0.5, 2.0, generator=gen)
            if s.static_bias:
                s.dp_bias.normal_(0.0, 0.5, generator=gen)
            if s.dense_rank > 0:
                s.dp_B.normal_(0.0, 0.3, generator=gen)


def _train_step(student, opt, ad, x, coef=10.0, cap=0.2):
    """One step of the training objective with the identity straight-through carrier: pattern
    KL + output NMSE + ``coef`` x cap hinge on every ReLU side, clipping 1, retraction."""
    nat = ad.attend_native(x)
    qo, ko = student(x)
    att = ad.attend(x, qo.y, ko.y)
    loss = losses.pattern_kl(nat["logp"], att["logp"]).mean() + losses.output_nmse(att["out"], nat["out"])
    if student.spec.activation == "relu":
        for so in (qo, ko):
            loss = loss + coef * losses.cap_hinge(losses.firing_rates(so.fired), so.pre.mean((0, 1)), cap)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
    opt.step()
    student.retract()
    opt.zero_grad(set_to_none=True)


# ---------------------------------------------------------------------------- the buffer
def test_the_centre_defaults_to_zero_which_is_the_uncentred_form():
    """A new side has ``x_center = 0`` (a buffer, not a parameter); then the pre-activation and
    the fold are bit for bit the uncentred ``W x + b``."""
    gen = torch.Generator().manual_seed(0)
    side = QKSide(2, 5, 7, 3)
    with torch.no_grad():
        for p in side.parameters():
            p.copy_(torch.randn(p.shape, generator=gen))
    assert torch.equal(side.x_center, torch.zeros(7)) and "x_center" in side.state_dict()
    assert "x_center" not in dict(side.named_parameters())
    x = torch.randn(2, 6, 7, generator=gen) + 3.0
    plain = F.linear(x, side.enc_w.view(10, 7)).view(2, 6, 2, 5) + side.enc_b
    assert torch.equal(side(x).pre, plain)
    assert torch.equal(side.fold().b, side.enc_b) and torch.equal(side.fold().W, side.enc_w)
    with pytest.raises(ValueError, match="shape"):
        side.set_center(torch.zeros(6))
    with pytest.raises(ValueError, match="finite"):
        side.set_center(torch.full((7,), float("nan")))
    assert torch.equal(side.x_center, torch.zeros(7))


def test_the_centre_is_saved_and_restored_with_the_state_dict(tiny_neox, tiny_qwen):
    """Checkpoints carry the centre; a state dict without it (written before the centring
    existed) is refused instead of being read as an uncentred student, and the error says
    why -- for the whole student and for a single side.  A non-strict load still reports the
    missing centres as torch does."""
    model, ad, xc, basis = _setup("neox", tiny_neox, tiny_qwen)
    spec = ArmSpec(name="A1", rate_cap=0.2)
    student, _ = _student(spec, ad, basis, xc)
    state = student.state_dict()
    assert torch.equal(state["q.x_center"], xc.mean(0)) and not state["k.x_center"].any()
    fresh = QKNeurons(ad.geometry, spec)
    fresh.load_state_dict(state)
    x = _inputs(ad, model, 2, 32, 1)
    student.eval()
    fresh.eval()
    with torch.no_grad():
        assert torch.equal(fresh(x)[0].y, student(x)[0].y) and torch.equal(fresh(x)[1].y, student(x)[1].y)
    old = {k: v for k, v in state.items() if "x_center" not in k}  # as the code before the centring wrote it
    reason = "the state dict was written before the input centring"
    with pytest.raises(RuntimeError, match=r'(?s)Missing key\(s\) in state_dict: "q.x_center", "k.x_center".*'
                                           rf"q\.x_center, k\.x_center: {reason}"):
        QKNeurons(ad.geometry, spec).load_state_dict(old)
    with pytest.raises(RuntimeError, match=rf"\tx_center: {reason}"):
        QKNeurons(ad.geometry, spec).q.load_state_dict({k[2:]: v for k, v in old.items() if k.startswith("q.")})
    assert sorted(QKNeurons(ad.geometry, spec).load_state_dict(old, strict=False).missing_keys) == \
        ["k.x_center", "q.x_center"]
    with pytest.raises(RuntimeError, match="Unexpected") as info:  # other failures are torch's own message
        QKNeurons(ad.geometry, spec).load_state_dict({**state, "q.extra": torch.zeros(1)})
    assert reason not in str(info.value)


def test_a_training_checkpoint_from_before_the_centring_is_not_continued(tmp_path, tiny_neox):
    """The trainer's resume path (``train._restore_checkpoint``, tiny NeoX, one cap arm, phase 1
    interrupted after the checkpoint of step 2) meets the students of that checkpoint without
    ``x_center``, as the code before the centring wrote them: the run stops with the reason
    instead of continuing the other parametrisation."""
    sess = make_session(tmp_path, arch="neox", cfg=tiny_cfg(arms=[ArmSpec(name="A1", rate_cap=0.2)], seeds=(0,)),
                        model=tiny_neox)
    with pytest.raises(train.TrainingInterrupted):
        train.run_training(sess, phases=(1,), _stop_after=2)
    path = sess.paths.train_ckpt(0, 1)
    ckpt = torch_load(path)
    assert ckpt["step"] == 2 and "q.x_center" in ckpt["arms"]["A1"]["model"]
    ckpt["arms"]["A1"]["model"] = {k: v for k, v in ckpt["arms"]["A1"]["model"].items() if "x_center" not in k}
    atomic_torch_save(path, ckpt)
    with pytest.raises(RuntimeError, match="written before the input centring.*cannot be continued"):
        train.run_training(sess, phases=(1,))
    assert not sess.paths.train_done(0, 1).exists()


def test_the_student_format_marker_for_the_run_identity_is_set(tiny_neox):
    """``neurons.STUDENT_FORMAT`` is the value the trainer's run identity carries, so that the
    products of a run from before the centring (which had no marker) are neither resumed nor
    skipped as current.  Format 1 is what this file tests: every side of every kind of arm has
    its centre in the state dict."""
    assert neurons.STUDENT_FORMAT == "centred-input-1"
    geometry = make_adapter(tiny_neox, 1).geometry
    for spec in ARMS:
        assert {"q.x_center", "k.x_center"} <= QKNeurons(geometry, spec).state_dict().keys(), spec.name


# ---------------------------------------------------------------------------- function preserved
@pytest.mark.parametrize("which", ["neox", "qwen"])
def test_set_center_keeps_the_function(which, tiny_neox, tiny_qwen):
    """Known answer: ``set_center(c)`` re-expresses the function (``b += W (c - c_old)``).  On
    random inputs with a large mean, outputs ``y`` and pre-activations change by less than
    1e-5 relative (float32 rounding), for every kind of arm, in training and inference mode,
    for a centre of zero (back to the uncentred form) and a random one, with every part of the
    output non-trivial (:func:`_make_every_part_count`).  A pinned side is left as it is, bit
    for bit."""
    model, ad, xc, basis = _setup(which, tiny_neox, tiny_qwen)
    d = ad.geometry.d_model
    gen = torch.Generator().manual_seed(3)
    mean, std = xc.mean(0), xc.std(0)
    x = 1.5 * mean + std * torch.randn(3, 40, d, generator=gen)
    centres = {"zero": torch.zeros(d), "random": mean + 2.0 * std * torch.randn(d, generator=gen)}
    n_unpinned = 0
    for spec in ARMS:
        student, _ = _student(spec, ad, basis, xc)
        _make_every_part_count(student, gen)
        for training in (False, True):
            for cname, c in centres.items():
                before = copy.deepcopy(student).train(training)
                after = copy.deepcopy(before)
                for side in SIDES:
                    after.side(side).set_center(c)
                with torch.no_grad():
                    out_before, out_after = before(x), after(x)
                for side, ob, oa in zip(SIDES, out_before, out_after):
                    where = (spec.name, side, training, cname)
                    s, s0 = after.side(side), before.side(side)
                    if s.pin:
                        assert torch.equal(s.x_center, torch.zeros(d)) and torch.equal(s.enc_b, s0.enc_b), where
                        assert torch.equal(oa.pre, ob.pre) and torch.equal(oa.y, ob.y), where
                        continue
                    n_unpinned += 1
                    assert torch.equal(s.x_center, c), where
                    assert torch.equal(s.enc_w, s0.enc_w), where
                    assert _rel(oa.y, ob.y) < 1e-5 and _rel(oa.pre, ob.pre) < 1e-5, where
                    assert _flips_only_at_zero(oa.fired, ob.fired, ob.pre), where
    assert n_unpinned == 4 * (len(ARMS) + 1)  # LIN has two unpinned sides


@pytest.mark.parametrize("which", ["neox", "qwen"])
def test_build_student_centres_the_unpinned_sides_without_changing_the_initial_function(
        which, tiny_neox, tiny_qwen, monkeypatch):
    """``build_student`` against the initialisation before the centring (the same call with
    ``set_center`` switched off): every tensor is bit-identical except threshold and centre of
    the unpinned sides; there ``x_center`` is the calibration mean and ``enc_b`` is the old
    threshold plus ``W c`` (float64, cast back).  ``y`` and the pre-activations on the
    calibration inputs agree to 1e-5 relative, firing flags differ only at the threshold (also
    once decoders, gains and dense path of both are drawn alike at random), and the
    diagnostics are those of before plus ``center_norm`` (0 for a pinned side)."""
    _, ad, xc, basis = _setup(which, tiny_neox, tiny_qwen)
    c = xc.mean(0)
    for spec in ARMS:
        centred, diag = _student(spec, ad, basis, xc)
        with monkeypatch.context() as m:
            m.setattr(QKSide, "set_center", lambda self, center: None)
            plain, diag_plain = _student(spec, ad, basis, xc)
        for side in SIDES:
            s, p = centred.side(side), plain.side(side)
            state, state_plain = s.state_dict(), p.state_dict()
            assert state.keys() == state_plain.keys()
            for name, value in state_plain.items():
                if p.pin or name not in ("enc_b", "x_center"):
                    assert torch.equal(state[name], value), (spec.name, side, name)
            if p.pin:
                assert diag[f"{side}_center_norm"] == 0.0
                continue
            want_b = (p.enc_b.double() + torch.einsum("hmd,d->hm", p.enc_w.double(), c.double())).float()
            assert torch.equal(s.x_center, c) and torch.equal(s.enc_b, want_b), (spec.name, side)
            assert diag[f"{side}_center_norm"] == pytest.approx(float(c.norm()), rel=1e-6)
        assert {k: v for k, v in diag.items() if not k.endswith("center_norm")} == \
            {k: v for k, v in diag_plain.items() if not k.endswith("center_norm")}
        assert centred.training and plain.training
        centred.eval()
        plain.eval()
        for scrambled in (False, True):
            if scrambled:
                _make_every_part_count(centred, torch.Generator().manual_seed(4))
                _make_every_part_count(plain, torch.Generator().manual_seed(4))
            with torch.no_grad():
                for oc, op in zip(centred(xc[None]), plain(xc[None])):
                    assert _rel(oc.y, op.y) < 1e-5 and _rel(oc.pre, op.pre) < 1e-5, (spec.name, scrambled)
                    assert _flips_only_at_zero(oc.fired, op.fired, op.pre), (spec.name, scrambled)


@pytest.mark.parametrize("which", ["neox", "qwen"])
def test_the_centring_switch_on_is_the_build_of_before_and_off_starts_from_the_same_function(
        which, tiny_neox, tiny_qwen, monkeypatch):
    """``center_inputs`` (docs/praeregistrierung.md, sections "Aufbau" and "Was Erik vor dem Start
    anders entscheiden kann").  On -- the default and an explicit true -- the student is bit for
    bit the one built before the switch existed: the student built with the switch off and then
    centred by hand (``set_center(xc.mean(0))`` on both sides, as ``build_student`` did
    unconditionally; a no-op on a pinned side), state dicts and diagnostics equal.  Off, it is
    bit for bit the build with ``set_center`` switched off: both centres zero, ``center_norm`` 0
    on both sides, every other diagnostic as with centring, the fold of the zero centre a no-op
    (``b = enc_b``).  On and off start from the same function: the initial attention pattern on
    held-out inputs agrees to 5e-5 (float32 rounding, measured up to 7.5e-6), ``y`` of both
    sides to 1e-5 relative."""
    model, ad, xc, basis = _setup(which, tiny_neox, tiny_qwen)
    c = xc.mean(0)
    x = _inputs(ad, model, 3, 48, 5)
    for spec in ARMS:
        assert spec.center_inputs is True  # the default
        default, diag_default = _student(spec, ad, basis, xc)
        on, diag_on = _student(dataclasses.replace(spec, center_inputs=True), ad, basis, xc)
        off, diag_off = _student(dataclasses.replace(spec, center_inputs=False), ad, basis, xc)
        by_hand = copy.deepcopy(off)
        for side in SIDES:
            by_hand.side(side).set_center(c)
        with monkeypatch.context() as m:
            m.setattr(QKSide, "set_center", lambda self, center: None)
            plain, diag_plain = _student(spec, ad, basis, xc)
        state = default.state_dict()
        for other in (on, by_hand):
            assert other.state_dict().keys() == state.keys()
            assert all(torch.equal(other.state_dict()[k], v) for k, v in state.items()), spec.name
        assert diag_on == diag_default
        assert all(torch.equal(plain.state_dict()[k], v) for k, v in off.state_dict().items()), spec.name
        assert diag_off == diag_plain
        for side in SIDES:
            assert torch.equal(off.side(side).x_center, torch.zeros_like(c)), (spec.name, side)
            assert diag_off[f"{side}_center_norm"] == 0.0
            expected = 0.0 if off.side(side).pin else pytest.approx(float(c.norm()), rel=1e-6)
            assert diag_default[f"{side}_center_norm"] == expected, (spec.name, side)
        assert {k: v for k, v in diag_off.items() if not k.endswith("center_norm")} == \
            {k: v for k, v in diag_default.items() if not k.endswith("center_norm")}
        assert off.training and default.training
        default.eval()
        off.eval()
        folded = off.fold()
        for side in SIDES:
            if not off.side(side).pin:
                assert torch.equal(folded.side(side).b, off.side(side).enc_b), (spec.name, side)
        with torch.no_grad():
            (q_on, k_on), (q_off, k_off) = default(x), off(x)
            p_on = ad.attend(x, q_on.y, k_on.y)["logp"].exp()
            p_off = ad.attend(x, q_off.y, k_off.y)["logp"].exp()
        assert float((p_on - p_off).abs().max()) < 5e-5, spec.name
        assert _rel(q_off.y, q_on.y) < 1e-5 and _rel(k_off.y, k_on.y) < 1e-5, spec.name


def test_the_centring_switch_takes_a_real_bool_only(tmp_path):
    """The YAML key ``center_inputs`` of an arm: ``true`` / ``false`` / left out (true); the
    string "no", 0 and 1 are refused naming the key.  (PyYAML reads YAML 1.1: an unquoted ``no``
    is the bool false, so it is accepted as false; quoted, it is the string "no".)"""
    def load(entry: str):
        path = tmp_path / "c.yaml"
        path.write_text("name: c\nmodel: {name: m, layer: 1}\ndata: {dataset: ds}\narms:\n"
                        f"  - {{name: A1, rate_cap: 0.07{entry}}}\n", encoding="utf-8")
        return load_config(path).arm("A1").center_inputs

    assert load("") is True and load(", center_inputs: true") is True and load(", center_inputs: false") is False
    assert load(", center_inputs: no") is False  # YAML 1.1 bool, not a string
    for entry, shown in ((', center_inputs: "no"', "'no'"), (", center_inputs: 0", "0"), (", center_inputs: 1", "1"),
                         (', center_inputs: "true"', "'true'")):
        with pytest.raises(ConfigError, match=rf"arms\[A1\]\.center_inputs must be true or false, got {shown}"):
            load(entry)
    with pytest.raises(ConfigError, match=r"arms\[A2\]\.center_inputs must be true or false, got None"):
        ArmSpec(name="A2", rate_cap=0.07, center_inputs=None)


@pytest.mark.parametrize("which", ["neox", "qwen"])
def test_folded_weights_compute_the_module_before_and_after_training(which, tiny_neox, tiny_qwen):
    """``fold()`` of an unpinned side is ``W = enc_w``, ``b = enc_b - W x_center``: the plain
    form ``act(W x + b)`` that evaluation, decomposition and credit read.  Folded and module
    forward agree to 1e-5 relative (``y`` and pre-activations, firing flags up to the
    threshold) at the start and after three optimiser steps, for every kind of arm."""
    model, ad, xc, basis = _setup(which, tiny_neox, tiny_qwen)
    x_eval = _inputs(ad, model, 3, 40, 11)
    for spec in ARMS:
        student, _ = _student(spec, ad, basis, xc)
        opt = build_optimizer(student, TrainCfg(lr=1e-2), spec)
        for step in range(4):
            if step:
                student.train()
                _train_step(student, opt, ad, _inputs(ad, model, 4, 32, 100 + step))
            student.eval()
            folded = student.fold()
            with torch.no_grad():
                outs = student(x_eval)
            for side, out in zip(SIDES, outs):
                s, f = student.side(side), folded.side(side)
                if not s.pin:
                    want_b = (s.enc_b.double() - torch.einsum("hmd,d->hm", s.enc_w.double(),
                                                               s.x_center.double())).float()
                    assert torch.equal(f.W, s.enc_w) and torch.equal(f.b, want_b)
                    assert bool(s.x_center.any())  # really centred
                assert _rel(f(x_eval), out.y) < 1e-5 and _rel(f.preact(x_eval), out.pre) < 1e-5, (spec.name, side, step)
                if spec.activation == "relu":
                    assert _flips_only_at_zero(f.acts(x_eval) > 0, out.fired, out.pre), (spec.name, side, step)
        start, _ = _student(spec, ad, basis, xc)
        assert float((student.q.enc_w - start.q.enc_w).detach().abs().max()) > 1e-3  # really trained


def test_a_pinned_side_ignores_the_centre(tiny_neox, tiny_qwen):
    """Why a pinned side needs no centre: in training mode the standardisation subtracts the
    batch mean of ``W x``, so centring its input changes no pre-activation (up to rounding).
    It therefore ignores ``x_center`` -- even a non-zero one written into the buffer leaves
    forward (both modes) and fold bit-identical -- and ``set_center`` leaves it as it is."""
    model, ad, xc, basis = _setup("neox", tiny_neox, tiny_qwen)
    student, _ = _student(ArmSpec(name="A1", rate_cap=0.2), ad, basis, xc)
    k = student.k
    assert k.pin
    x = _inputs(ad, model, 3, 40, 5)
    a, b = copy.deepcopy(k).train(), copy.deepcopy(k).train()
    with torch.no_grad():
        assert _rel(b(x - xc.mean(0)).pre, a(x).pre) < 1e-5
    before = {name: t.clone() for name, t in k.state_dict().items()}
    k.set_center(xc.mean(0))
    assert all(torch.equal(k.state_dict()[name], t) for name, t in before.items())
    ref = copy.deepcopy(k)
    with torch.no_grad():
        k.x_center.copy_(xc.mean(0) + 1.0)
        for training in (True, False):  # training updates both EMAs alike
            k.train(training)
            ref.train(training)
            out, out_ref = k(x), ref(x)
            assert torch.equal(out.pre, out_ref.pre) and torch.equal(out.y, out_ref.y)
    f, g = k.fold(), ref.fold()
    assert torch.equal(f.W, g.W) and torch.equal(f.b, g.b)


# ---------------------------------------------------------------------------- the mechanism
@pytest.mark.parametrize("which", ["neox", "qwen"])
def test_one_adamw_step_of_the_hinge_moves_the_offset_by_lr_times_the_l1_norm_of_the_mean_input(
        which, tiny_neox, tiny_qwen):
    """Known answer.  Loss: the cap hinge of the query side alone (coefficient 10, carrier
    ``pre.mean((0, 1))``), so the gradient of an over-cap neuron j is ``g_j a`` for its encoder
    row and ``g_j`` for its threshold, with ``g_j = 2 * 10 * (r_j - cap)`` and ``a =
    mean_batch(x - c)``.  The first AdamW step (bias-corrected m / sqrt(v) = sign of the
    gradient) moves the row by ``-lr * sign(a)`` and the threshold by ``-lr_vec``, so the mean
    pre-activation over the batch moves by exactly ``-(lr * ||a||_1 + lr_vec)``; neurons at or
    under the cap and every other parameter stay as they are.  Centred (``c`` = calibration
    mean, as built) ``||a||_1`` is the fluctuation of the batch mean; uncentred (``c = 0``, the
    wave-1 encoder) it is ``||mean_batch x||_1``, which on the tiny NeoX layer (|mean x| /
    rms|x| = 0.7) is more than three times larger."""
    model, ad, xc, basis = _setup(which, tiny_neox, tiny_qwen)
    x = _inputs(ad, model, 4, 32, 7)
    spec, cap, lr, lr_vec = ArmSpec(name="A1", rate_cap=0.25, init_rate=0.25), 0.25, 1e-3, 4e-4
    centred, _ = _student(spec, ad, basis, xc)
    uncentred = copy.deepcopy(centred)
    uncentred.q.set_center(torch.zeros(ad.geometry.d_model))
    l1 = {}
    for name, student in (("centred", centred), ("uncentred", uncentred)):
        q = student.q
        opt = build_optimizer(student, TrainCfg(lr=lr, lr_vec=lr_vec), spec)
        before = {n: t.detach().clone() for n, t in student.state_dict().items()}
        out = q(x)
        rates = losses.firing_rates(out.fired)
        over = rates > cap
        assert 0 < int(over.sum()) < over.numel(), name  # neurons above and below the cap
        (10.0 * losses.cap_hinge(rates, out.pre.mean((0, 1)), cap)).backward()
        a = (x - q.x_center).mean((0, 1))
        g = 2 * 10.0 * torch.relu(rates - cap)
        assert _rel(q.enc_w.grad, g[..., None] * a) < 1e-5 and _rel(q.enc_b.grad, g) < 1e-6, name
        opt.step()
        with torch.no_grad():
            delta = q(x).pre.mean((0, 1)) - out.pre.detach().mean((0, 1))
        dw = q.enc_w.detach() - before["q.enc_w"]
        assert torch.allclose(dw[over], (-lr * torch.sign(a)).expand_as(dw[over]), rtol=0, atol=1e-6), name
        l1[name] = float(a.abs().sum())
        want = -(lr * l1[name] + lr_vec)
        assert torch.allclose(delta[over], torch.full_like(delta[over], want), rtol=1e-3, atol=1e-6), name
        assert torch.equal(delta[~over], torch.zeros_like(delta[~over])), name
        after = student.state_dict()
        for n, t in before.items():
            if n not in ("q.enc_w", "q.enc_b"):
                assert torch.equal(after[n], t), (name, n)
    assert l1["uncentred"] == pytest.approx(float(x.mean((0, 1)).abs().sum()), rel=1e-6)
    assert l1["centred"] == pytest.approx(float((x.mean((0, 1)) - xc.mean(0)).abs().sum()), rel=1e-5)
    if which == "neox":
        assert l1["uncentred"] > 3 * l1["centred"], l1


@pytest.mark.parametrize("which", ["neox", "qwen"])
def test_a_short_training_collapses_the_uncentred_query_side_where_the_input_mean_is_large(
        which, tiny_neox, tiny_qwen):
    """Reproduction of the query collapse of the cap probe (Pythia-410m, layer 8) on a tiny
    layer.  24 steps of the training objective (pattern KL + output NMSE + 10 x cap hinge with
    the carrier ``pre.mean((0, 1))``; the package's AdamW at the tiny configs' rate 1e-2,
    clipping 1, retraction), cap 0.2 and quantile start at 0.2, run from one student as built
    (centred) and with its centre removed (``set_center(0)``: the encoder of the wave-1 code),
    same batches.  Held-out query rates: on the tiny NeoX layer (|mean x| / rms|x| = 0.7) most
    uncentred query neurons end below a quarter of the cap, almost no centred one does; on the
    tiny Qwen layer (0.08) neither collapses -- the collapse needs the large input mean."""
    model, ad, xc, basis = _setup(which, tiny_neox, tiny_qwen)
    spec, cap = ArmSpec(name="A1", rate_cap=0.2, init_rate=0.2), 0.2
    x_val = _inputs(ad, model, 16, 32, 99)
    centred, _ = _student(spec, ad, basis, xc)
    uncentred = copy.deepcopy(centred)
    uncentred.q.set_center(torch.zeros(ad.geometry.d_model))
    far_below = {}
    for name, student in (("centred", centred), ("uncentred", uncentred)):
        opt = build_optimizer(student, TrainCfg(lr=1e-2), spec)
        gen = torch.Generator().manual_seed(5)
        for _ in range(24):
            _train_step(student, opt, ad, ad.capture_x(model, torch.randint(0, 257, (4, 32), generator=gen)), cap=cap)
        student.eval()
        with torch.no_grad():
            rates = student.q(x_val).fired.double().mean(dim=(0, 1))
        far_below[name] = float((rates < cap / 4).double().mean())
    if which == "neox":
        assert far_below["uncentred"] > 0.6 and far_below["centred"] < 0.1, far_below
    else:
        assert far_below["uncentred"] < 0.1 and far_below["centred"] < 0.1, far_below
