"""IEEE float32 products whatever the process has set (``dauerfeuer/precision.py``).

The known answer: in IEEE float32 arithmetic every entry of a matrix product with ``k`` terms
per entry lies within ``gamma_k * (|A| |B|)`` of the exact product, ``gamma_k = k u / (1 - k u)``,
``u = 2**-24``, whatever the order of summation (Higham, Accuracy and Stability of Numerical
Algorithms, 2nd ed., section 3.1).  Products in bfloat16 (8 significant bits) miss this bound
by far.  Where a setting lets oneDNN multiply in bfloat16 and this CPU does so, the bound fails
outside ``ieee_float32`` and holds inside; settings that act on CUDA only leave CPU products at
IEEE precision anyway, so for them the inside, the refusal and the restoration are tested.  The
same holds for autocast, which multiplies in bfloat16 on every CPU.

The settings are put back in two ways, and both are tested: with torch's own snapshot of its
settings as stored (this torch version), and without one (versions that have none)."""

from __future__ import annotations

import contextlib
import json
import subprocess
import sys

import pytest
import torch

from dauerfeuer import precision

U32 = 2.0 ** -24  # unit roundoff of float32
LEGACY = ("float32_matmul_precision", "cuda.matmul.allow_tf32", "cudnn.allow_tf32")
# every per-backend setting of torch versions that have them ("" is the generic one)
PER_BACKEND = ("", "cudnn", "cudnn.conv", "cudnn.rnn", "cuda.matmul", "mkldnn", "mkldnn.matmul", "mkldnn.conv",
               "mkldnn.rnn")


class Boom(Exception):
    """Raised inside a block to check that everything is put back on the way out."""


def _read(getter):
    try:
        return getter()
    except RuntimeError:  # torch refuses to report a legacy switch while per-backend settings disagree
        return None


def _setting(path: str):
    """The object under ``torch.backends`` that holds the per-backend setting ``path``, or None
    where this torch version has no such setting."""
    obj = torch.backends
    for part in filter(None, path.split(".")):
        obj = getattr(obj, part, None)
    return obj if obj is not None and hasattr(obj, "fp32_precision") else None


PER_BACKEND_SETTINGS = _setting("mkldnn.matmul") is not None
# whether torch keeps a snapshot of its float32 precision settings as stored (inheritance unresolved)
TORCH_SNAPSHOT = hasattr(torch.backends, "_get_fp32_precision_state")


def _legacy() -> dict[str, object]:
    return {"float32_matmul_precision": _read(torch.get_float32_matmul_precision),
            "cuda.matmul.allow_tf32": _read(lambda: torch.backends.cuda.matmul.allow_tf32),
            "cudnn.allow_tf32": _read(lambda: torch.backends.cudnn.allow_tf32)}


def _settings() -> dict[str, object]:
    """Every float32 precision setting as torch reports it: the legacy switches (None where
    torch refuses to report one) and every per-backend setting, inherited values resolved."""
    found = {f"backends.{path}".rstrip("."): _setting(path) for path in PER_BACKEND}
    return {**_legacy(), **{name: obj.fp32_precision for name, obj in found.items() if obj is not None}}


def _assert_restored(before: dict, after: dict) -> None:
    """Every per-backend setting reads its earlier value, and so does every legacy switch that
    torch reported before.  A legacy switch that torch refused to report (it derives them from
    per-backend settings that disagreed) may read a value afterwards (``ieee_float32``'s
    docstring)."""
    assert after.keys() == before.keys()
    for key, value in before.items():
        if not (key in LEGACY and value is None):
            assert after[key] == value, f"{key}: {value!r} before, {after[key]!r} afterwards"


def _stored() -> dict[str, object]:
    """Every per-backend setting as torch stores it, before inheritance is resolved ("none" or
    "default" where it follows a parent setting), from torch's own snapshot."""
    return {key: value for key, value in torch.backends._get_fp32_precision_state().items() if "." in key}


def _ieee_excess(n: int = 256, k: int = 256) -> float:
    """Largest ratio, over the entries of a float32 product of standard normal ``[n, k]`` and
    ``[k, n]`` matrices, of its deviation from the exact product to the IEEE float32 bound
    ``gamma_k * (|A| |B|)``: at most 1 in IEEE float32 arithmetic (0.016 here), about 60 when
    oneDNN multiplies in bfloat16.  The float64 reference is exact to about 1e-11 of the bound."""
    gen = torch.Generator().manual_seed(0)
    a, b = torch.randn(n, k, generator=gen), torch.randn(k, n, generator=gen)
    exact = a.double() @ b.double()
    bound = k * U32 / (1 - k * U32) * (a.double().abs() @ b.double().abs())
    return float((((a @ b).double() - exact).abs() / bound).max())


def _onednn_in_bfloat16() -> bool:
    """Whether the current settings let oneDNN multiply float32 matrices in bfloat16."""
    if PER_BACKEND_SETTINGS:
        return torch.backends.mkldnn.matmul.fp32_precision == "bf16"
    return _read(torch.get_float32_matmul_precision) == "medium"


def _snapshot():
    """torch's own snapshot of its precision settings where it has one (raw values, inheritance
    unresolved), else the legacy switches by name."""
    return torch.backends._get_fp32_precision_state() if TORCH_SNAPSHOT else _legacy()


def _restore(state) -> None:
    if TORCH_SNAPSHOT:
        torch.backends._set_fp32_precision_state(state)
    else:
        torch.set_float32_matmul_precision(state["float32_matmul_precision"])
        torch.backends.cudnn.allow_tf32 = state["cudnn.allow_tf32"]


@pytest.fixture(autouse=True)
def sandbox():
    """Every test here changes torch's process-wide float32 precision: put it back afterwards."""
    state = _snapshot()
    yield
    _restore(state)


@pytest.fixture(params=["torch's snapshot", "without a snapshot"])
def restore(request, monkeypatch) -> str:
    """How ``ieee_float32`` puts the settings back: with torch's snapshot of its settings as
    stored, where torch has one (this version), or without (versions that have none: by name,
    an inherited value possibly set explicitly)."""
    if request.param == "without a snapshot":
        monkeypatch.setattr(precision, "_snapshot", lambda: None)
    elif not TORCH_SNAPSHOT:
        pytest.skip(f"torch {torch.__version__} keeps no snapshot of its float32 precision settings")
    return request.param


@pytest.fixture(scope="module")
def fresh_state() -> dict[str, object]:
    """torch's float32 precision settings as stored in a fresh process (cuDNN's convolutions and
    recurrent layers are at "default" there, which follows cuDNN's setting), from torch's
    snapshot in a new interpreter."""
    if not TORCH_SNAPSHOT:
        pytest.skip(f"torch {torch.__version__} keeps no snapshot of its float32 precision settings")
    code = "import json, torch; print(json.dumps(torch.backends._get_fp32_precision_state()))"
    return json.loads(subprocess.run([sys.executable, "-c", code], check=True, capture_output=True,
                                     text=True).stdout)


@pytest.fixture(scope="module")
def bf16_on_cpu() -> bool:
    """Whether this CPU really multiplies float32 matrices in bfloat16 when oneDNN may."""
    state = _snapshot()
    try:
        if PER_BACKEND_SETTINGS:
            torch.backends.mkldnn.matmul.fp32_precision = "bf16"
        else:
            torch.set_float32_matmul_precision("medium")
        return _ieee_excess() > 1.0
    finally:
        _restore(state)


def _per_backend(path: str, value: str):
    def apply():
        obj = _setting(path)
        if obj is None:
            pytest.skip(f"torch {torch.__version__} has no per-backend setting torch.backends.{path}")
        if path == "mkldnn":  # torch's property for oneDNN as a whole writes the generic setting
            setter = getattr(torch._C, "_set_fp32_precision_setter", None)
            if setter is None:
                pytest.skip("no way to set oneDNN's own fp32_precision in this torch version")
            setter("mkldnn", "all", value)
        else:
            obj.fp32_precision = value
        assert obj.fp32_precision == value
    return apply


def _legacy_setting(medium: bool = False, cublas_tf32: bool = False, cudnn_tf32: bool = False):
    def apply():
        if medium:
            torch.set_float32_matmul_precision("medium")
        if cublas_tf32:
            torch.backends.cuda.matmul.allow_tf32 = True
        if cudnn_tf32:
            torch.backends.cudnn.allow_tf32 = True
    return apply


SETTINGS = {
    "precision medium": _legacy_setting(medium=True),
    "precision high": lambda: torch.set_float32_matmul_precision("high"),
    "cuBLAS TF32 on": _legacy_setting(cublas_tf32=True),
    "cuDNN TF32 on": _legacy_setting(cudnn_tf32=True),
    # what a stage that switches only the two TF32 switches meets (and leaves behind) under "medium"
    "medium, both TF32 on": _legacy_setting(medium=True, cublas_tf32=True, cudnn_tf32=True),
    "cuda.matmul tf32": _per_backend("cuda.matmul", "tf32"),
    "mkldnn.matmul bf16": _per_backend("mkldnn.matmul", "bf16"),
    "mkldnn.matmul tf32": _per_backend("mkldnn.matmul", "tf32"),
    "cudnn tf32": _per_backend("cudnn", "tf32"),
    "cudnn.conv tf32": _per_backend("cudnn.conv", "tf32"),
    "cudnn.rnn tf32": _per_backend("cudnn.rnn", "tf32"),
    # a cuDNN setting that differs from its sibling: torch refuses to report the legacy cuDNN switch, so only
    # putting the per-backend settings back restores these two
    "cudnn.conv ieee": _per_backend("cudnn.conv", "ieee"),
    "cudnn.rnn ieee": _per_backend("cudnn.rnn", "ieee"),
    "cudnn.conv none": _per_backend("cudnn.conv", "none"),
    "mkldnn bf16": _per_backend("mkldnn", "bf16"),
    "mkldnn tf32": _per_backend("mkldnn", "tf32"),
    "mkldnn.conv bf16": _per_backend("mkldnn.conv", "bf16"),
    "mkldnn.rnn bf16": _per_backend("mkldnn.rnn", "bf16"),
    "generic bf16": _per_backend("", "bf16"),
    "generic tf32": _per_backend("", "tf32"),
}
# the settings that let oneDNN multiply float32 matrices in bfloat16 (where torch has per-backend settings)
ONEDNN_BF16 = {"precision medium", "medium, both TF32 on", "mkldnn.matmul bf16", "mkldnn bf16", "generic bf16"}
# Settings above cuDNN's convolutions and recurrent layers: switching the legacy cuDNN switch off sets those two
# to inherit, so they keep TF32 inside the block and torch refuses to report the switch.  CUDA only and no
# matrix product; ieee_float32 keeps the semantics of the measurement mode it was moved from.
CUDNN_INHERITS_TF32 = {"cudnn tf32", "generic tf32"}


@pytest.mark.parametrize("leave", ["normally", "by an exception"])
@pytest.mark.parametrize("setting", list(SETTINGS))
def test_products_are_ieee_float32_inside_and_every_setting_comes_back(setting, leave, restore, bf16_on_cpu):
    SETTINGS[setting]()
    if PER_BACKEND_SETTINGS:
        assert _onednn_in_bfloat16() == (setting in ONEDNN_BF16)
    reduced = bf16_on_cpu and _onednn_in_bfloat16()
    if reduced:
        assert _ieee_excess() > 10.0  # outside: this CPU multiplies in bfloat16
    before = _settings()
    stored = _stored() if restore == "torch's snapshot" else None

    with pytest.raises(Boom) if leave != "normally" else contextlib.nullcontext(), precision.ieee_float32():
        assert _ieee_excess() <= 1.0  # inside: IEEE float32 products
        assert precision.reduced_precision_left() == {}
        assert _legacy() == {"float32_matmul_precision": "highest", "cuda.matmul.allow_tf32": False,
                             "cudnn.allow_tf32": None if setting in CUDNN_INHERITS_TF32 else False}
        if PER_BACKEND_SETTINGS:
            assert (torch.backends.cuda.matmul.fp32_precision, torch.backends.mkldnn.matmul.fp32_precision) == \
                ("ieee", "ieee")
        assert torch.is_grad_enabled()  # gradient recording is left alone
        if leave != "normally":
            raise Boom

    _assert_restored(before, _settings())
    if stored is not None:  # and as stored: a setting that followed a parent setting follows it again
        assert _stored() == stored
    assert torch.is_grad_enabled()
    if reduced:
        assert _ieee_excess() > 10.0  # and the setting is in force again


# (what is set before the block, the later change of a parent setting) -- see the test below
LATER_CHANGES = {
    "every backend bf16, later ieee": (_per_backend("", "bf16"), _per_backend("", "ieee")),
    "every backend bf16, later none": (_per_backend("", "bf16"), _per_backend("", "none")),
    "oneDNN bf16, later ieee": (_per_backend("mkldnn", "bf16"), _per_backend("mkldnn", "ieee")),
    "oneDNN bf16, later none": (_per_backend("mkldnn", "bf16"), _per_backend("mkldnn", "none")),
    "precision medium, later every backend ieee": (_legacy_setting(medium=True), _per_backend("", "ieee")),
    "fresh process, later cuDNN ieee": (lambda: None, _per_backend("cudnn", "ieee")),
    "fresh process, later every backend ieee": (lambda: None, _per_backend("", "ieee")),
}


@pytest.mark.parametrize("change", list(LATER_CHANGES))
def test_a_block_does_not_change_what_a_later_setting_does(change, fresh_state, bf16_on_cpu):
    """A per-backend setting that follows a parent setting must still follow it after a block:
    from a fresh process, the same settings and the same later change of a parent setting give
    the same settings and the same CPU products whether a block ran in between or not.  (Put
    back by resolved value, oneDNN's matrix products would stay at bfloat16 after the parent was
    set to "ieee" or "none", and cuDNN's convolutions at TF32 after cuDNN was set to "ieee".)"""
    before, later = LATER_CHANGES[change]
    outcomes = []
    for block in (False, True):
        torch.backends._set_fp32_precision_state(fresh_state)
        before()
        if block:
            with precision.measurement_mode():
                assert _ieee_excess() <= 1.0
        later()
        resolved = {key: value for key, value in _settings().items() if key not in LEGACY}
        outcomes.append((_stored(), resolved, _ieee_excess() <= 1.0))
    assert outcomes[1] == outcomes[0]
    if bf16_on_cpu and change.startswith(("every backend bf16", "oneDNN bf16")):
        assert outcomes[0][2]  # the later change brought IEEE products back on this CPU (the known answer)


def test_measurement_mode_adds_no_grad_and_ieee_float32_leaves_gradients_alone(bf16_on_cpu):
    torch.set_float32_matmul_precision("medium")
    before = _settings()
    gen = torch.Generator().manual_seed(1)
    a, w = torch.randn(8, 5, generator=gen), torch.randn(5, 3, generator=gen, requires_grad=True)
    with precision.ieee_float32():
        assert torch.is_grad_enabled()
        (a @ w).sum().backward()  # d/dw sum(a w): the column sums of a, in every column of w
    assert torch.allclose(w.grad, a.sum(0)[:, None].expand(5, 3), rtol=0.0, atol=1e-5)
    with torch.no_grad(), precision.ieee_float32():
        assert not torch.is_grad_enabled()
    assert torch.is_grad_enabled()
    _assert_restored(before, _settings())

    for leave in ("normally", "by an exception"):
        with pytest.raises(Boom) if leave != "normally" else contextlib.nullcontext(), precision.measurement_mode():
            assert not torch.is_grad_enabled() and _ieee_excess() <= 1.0
            assert precision.reduced_precision_left() == {}
            if leave != "normally":
                raise Boom
        assert torch.is_grad_enabled()
        _assert_restored(before, _settings())
        assert _ieee_excess() > 10.0 or not bf16_on_cpu  # "medium" is in force again


def test_nesting_is_harmless():
    torch.set_float32_matmul_precision("medium")
    before = _settings()
    with precision.ieee_float32():
        inside = _settings()
        with precision.measurement_mode():
            assert _settings() == inside and not torch.is_grad_enabled()
        assert _settings() == inside and torch.is_grad_enabled() and _ieee_excess() <= 1.0
    _assert_restored(before, _settings())


def test_refuses_to_start_while_a_setting_stays_reduced(monkeypatch, restore):
    """A setting that does not take IEEE precision stops the block before its body runs, and
    everything is put back: here a oneDNN product setting that stays at bfloat16 whatever is
    written to it, and a cuDNN TF32 switch that stays on."""
    class StuckBackend:
        fp32_precision = property(lambda self: "bf16", lambda self, value: None)

    class StuckCudnn:
        allow_tf32 = property(lambda self: True, lambda self, value: None)

    torch.set_float32_matmul_precision("medium")
    real = precision.fp32_backend_settings
    stuck = [(precision, "fp32_backend_settings", lambda: {**real(), "mkldnn.matmul": StuckBackend()},
              r"IEEE precision.*'mkldnn\.matmul': 'bf16'"),
             (torch.backends, "cudnn", StuckCudnn(), r"IEEE precision.*'cudnn\.allow_tf32': True")]
    for mode in (precision.ieee_float32, precision.measurement_mode):
        for target, name, value, message in stuck:
            before = _settings()
            with monkeypatch.context() as m:
                m.setattr(target, name, value)
                with pytest.raises(RuntimeError, match=message), mode():
                    pytest.fail("the body ran")
            assert _settings() == before and torch.is_grad_enabled()


def test_reduced_precision_left_names_every_setting_that_allows_reduced_products():
    with precision.ieee_float32():
        assert precision.reduced_precision_left() == {}
        torch.backends.cudnn.allow_tf32 = True
        assert precision.reduced_precision_left() == {"cudnn.allow_tf32": True}
        torch.backends.cudnn.allow_tf32 = False
        assert precision.reduced_precision_left() == {}
        if not PER_BACKEND_SETTINGS:
            return
        assert set(precision.fp32_backend_settings()) == {"cuda.matmul", "mkldnn.matmul", "cudnn.conv", "cudnn.rnn"}
        torch.backends.mkldnn.matmul.fp32_precision = "bf16"
        assert precision.reduced_precision_left() == {"mkldnn.matmul": "bf16"}
        torch.backends.mkldnn.matmul.fp32_precision = "none"  # inherits "none" from oneDNN and generic: not IEEE
        assert precision.reduced_precision_left() == {"mkldnn.matmul": "none"}
        torch.backends.mkldnn.matmul.fp32_precision = "ieee"
        torch.backends.cuda.matmul.fp32_precision = "tf32"  # (torch then refuses to report the legacy switch)
        assert precision.reduced_precision_left() == {"cuda.matmul": "tf32"}
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        assert precision.reduced_precision_left() == {}


@pytest.mark.parametrize("leave", ["normally", "by an exception"])
def test_autocast_is_off_inside_and_on_again_afterwards(leave, restore):
    """Autocast multiplies float32 tensors in bfloat16 on every CPU, whatever the precision
    settings say: inside the block it is off (IEEE float32 products, float32 results), and the
    enclosing autocast region is in force again afterwards."""
    gen = torch.Generator().manual_seed(2)
    a, b = torch.randn(16, 8, generator=gen), torch.randn(8, 4, generator=gen)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert (a @ b).dtype == torch.bfloat16 and _ieee_excess() > 10.0  # outside: bfloat16 products
        assert precision.reduced_precision_left()["autocast.cpu"] is True
        before = _settings()
        with pytest.raises(Boom) if leave != "normally" else contextlib.nullcontext(), precision.measurement_mode():
            assert (a @ b).dtype == torch.float32 and _ieee_excess() <= 1.0
            assert precision.reduced_precision_left() == {}
            if leave != "normally":
                raise Boom
        assert (a @ b).dtype == torch.bfloat16 and _ieee_excess() > 10.0 and precision._autocast_on("cpu")
        _assert_restored(before, _settings())
    assert not precision._autocast_on("cpu") and (a @ b).dtype == torch.float32


def test_refuses_to_start_while_autocast_stays_on(monkeypatch):
    with torch.autocast("cpu", dtype=torch.bfloat16):
        with monkeypatch.context() as m:
            m.setattr(torch, "autocast", lambda *args, **kwargs: contextlib.nullcontext())  # cannot be switched off
            with pytest.raises(RuntimeError, match=r"IEEE precision.*'autocast\.cpu': True"), precision.ieee_float32():
                pytest.fail("the body ran")
        assert precision._autocast_on("cpu")


@pytest.mark.filterwarnings("ignore:torch.is_autocast_cpu_enabled")
def test_autocast_is_found_with_the_queries_of_torch_before_2_4(monkeypatch):
    """torch before 2.4 has ``torch.is_autocast_enabled()`` for CUDA, without an argument, and
    ``torch.is_autocast_cpu_enabled()``.  (Patched only around the queries: torch's own autocast
    uses the new one.)"""
    cuda_only = torch.is_autocast_enabled
    for on in (False, True):
        with torch.autocast("cpu", dtype=torch.bfloat16) if on else contextlib.nullcontext():
            with monkeypatch.context() as m:
                m.setattr(torch, "is_autocast_enabled", lambda: cuda_only("cuda"))
                with pytest.raises(TypeError):
                    torch.is_autocast_enabled("cpu")
                assert precision._autocast_on("cpu") == on and not precision._autocast_on("cuda")
                assert ("autocast.cpu" in precision.reduced_precision_left()) == on
