"""IEEE float32 products for the duration of a measurement, whatever the process has set.

torch keeps two layers of float32 precision settings:

* the legacy ones: the float32 matmul precision (``torch.set_float32_matmul_precision``:
  "highest", "high", "medium") and the TF32 switches ``torch.backends.cuda.matmul.allow_tf32``
  and ``torch.backends.cudnn.allow_tf32``;
* in newer versions, per-backend settings ``fp32_precision`` ("ieee", "tf32", "bf16", or "none"
  to inherit) for the matrix products of cuBLAS and oneDNN (CPU), cuDNN convolutions and cuDNN
  recurrent layers.

The legacy setters write some of the per-backend settings, but the two TF32 switches do not
reach oneDNN: under the precision "medium" oneDNN multiplies float32 matrices in bfloat16 on
CPU, and switching TF32 off leaves it there (the largest deviation of a product of two 256 x 256
standard normal matrices from the float64 product is then 0.17 instead of 4e-5).  Autocast,
finally, multiplies float32 tensors in bfloat16 or float16 whatever these settings say.

``ieee_float32``      sets the float32 matrix products of cuBLAS and oneDNN to IEEE, both TF32
                      switches off and autocast off while its body runs, refuses to start where
                      one of them still allows reduced precision, and restores everything
                      afterwards; gradients are left as they are.  Not covered: cuDNN
                      convolutions and recurrent layers under a "tf32" set for all of cuDNN or
                      for every backend (see ``ieee_float32``).
``measurement_mode``  ``ieee_float32`` plus ``torch.no_grad()``: the mode of every measurement.
"""

from __future__ import annotations

import contextlib
from typing import Callable, Iterator

import torch

__all__ = ["fp32_backend_settings", "reduced_precision_left", "ieee_float32", "measurement_mode"]

# the device types whose autocast is checked and switched off: the ones this project runs on
AUTOCAST_DEVICE_TYPES = ("cpu", "cuda")


def _read_switch(getter: Callable[[], object]) -> object:
    """``getter()``, or None where torch refuses to report the value (versions with per-backend
    float32 settings derive the legacy switches from them and raise while they disagree)."""
    try:
        return getter()
    except RuntimeError:
        return None


def _autocast_on(device_type: str) -> bool:
    """Whether autocast is on for ``device_type`` ("cpu" or "cuda")."""
    try:
        return bool(torch.is_autocast_enabled(device_type))
    except TypeError:  # torch before 2.4 has one query per device type and no argument
        return bool(torch.is_autocast_cpu_enabled() if device_type == "cpu" else torch.is_autocast_enabled())


def _snapshot() -> Callable[[], None] | None:
    """torch's own snapshot of its float32 precision settings as they are stored, before
    inheritance is resolved (``torch.backends._get_fp32_precision_state``), as the function that
    puts it back; None for torch versions without one."""
    get = getattr(torch.backends, "_get_fp32_precision_state", None)
    put = getattr(torch.backends, "_set_fp32_precision_state", None)
    if get is None or put is None:
        return None
    state = get()
    return lambda: put(state)


def fp32_backend_settings() -> dict[str, object]:
    """The per-backend float32 precision settings of this torch version, by name: the objects
    under ``torch.backends`` with an ``fp32_precision`` attribute for matrix products on cuBLAS
    and on oneDNN (CPU), cuDNN convolutions and cuDNN recurrent layers.  Empty for versions
    without per-backend settings, where the legacy switches are the only ones."""
    found = {}
    for name in ("cuda.matmul", "mkldnn.matmul", "cudnn.conv", "cudnn.rnn"):
        obj = torch.backends
        for part in name.split("."):
            obj = getattr(obj, part, None)
        if obj is not None and hasattr(obj, "fp32_precision"):
            found[name] = obj
    return found


def reduced_precision_left() -> dict[str, object]:
    """Settings that still allow float32 products in reduced precision (empty when none does):
    a per-backend matrix-product setting other than "ieee", where torch has per-backend
    settings, else a float32 matmul precision other than "highest"; either TF32 switch on; and
    autocast on for CPU or CUDA ("autocast.cpu", "autocast.cuda")."""
    left: dict[str, object] = {}
    backends = fp32_backend_settings()
    for name, obj in backends.items():
        if name.endswith(".matmul") and obj.fp32_precision != "ieee":
            left[name] = obj.fp32_precision
    if not backends and torch.get_float32_matmul_precision() != "highest":
        left["float32_matmul_precision"] = torch.get_float32_matmul_precision()
    for name, getter in (("cuda.matmul.allow_tf32", lambda: torch.backends.cuda.matmul.allow_tf32),
                         ("cudnn.allow_tf32", lambda: torch.backends.cudnn.allow_tf32)):
        if _read_switch(getter):
            left[name] = True
    for device_type in AUTOCAST_DEVICE_TYPES:
        if _autocast_on(device_type):
            left[f"autocast.{device_type}"] = True
    return left


@contextlib.contextmanager
def ieee_float32() -> Iterator[None]:
    """IEEE float32 products while the body runs; gradient recording is left as it is.

    Inside, the float32 matmul precision is "highest", TF32 is off
    (``torch.backends.cuda.matmul.allow_tf32``, ``torch.backends.cudnn.allow_tf32``), where
    torch keeps per-backend settings the matrix products of cuBLAS and oneDNN are set to
    "ieee", and an enclosing autocast region of CPU or CUDA is switched off: no float32 product
    runs in TF32 on CUDA or in bfloat16 on CPU.  (Under the precision "medium" oneDNN
    multiplies float32 matrices in bfloat16, and with per-backend settings the two TF32
    switches do not reach oneDNN.)  If any setting still allows reduced precision
    (``reduced_precision_left``), the body does not run (RuntimeError).

    Afterwards everything is put back, also when the body raises: autocast as it was, the
    legacy switches (the precision by name after the cuBLAS switch, which rewrites it), then
    every per-backend setting that does not read its earlier value yet, and last, where torch
    keeps a snapshot of its settings as stored (``_snapshot``), that snapshot: a per-backend
    setting that inherited its value from a parent setting inherits again, so a later change of
    the parent still reaches it.  Without the snapshot it can come back as that value, set
    explicitly.  A legacy switch that torch refused to report before (it disagreed with the
    per-backend settings) may report a value afterwards.

    Not covered (CUDA only, no matrix product): with ``torch.backends.cudnn.fp32_precision``
    (all of cuDNN) or the generic ``torch.backends.fp32_precision`` at "tf32", cuDNN
    convolutions and recurrent layers still run in TF32 inside, unreported: switching the
    legacy cuDNN switch off leaves them to inherit that "tf32", and torch then refuses to report
    the legacy switch.  The transformer layers measured here have neither."""
    backends = fp32_backend_settings()
    put_back = _snapshot()
    saved_backends = {name: obj.fp32_precision for name, obj in backends.items()}
    saved_matmul = _read_switch(lambda: torch.backends.cuda.matmul.allow_tf32)
    saved_cudnn = _read_switch(lambda: torch.backends.cudnn.allow_tf32)
    saved_precision = _read_switch(torch.get_float32_matmul_precision)
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        for name, obj in backends.items():
            if name.endswith(".matmul"):
                obj.fp32_precision = "ieee"
        with contextlib.ExitStack() as autocast_off:
            for device_type in AUTOCAST_DEVICE_TYPES:
                if _autocast_on(device_type):
                    autocast_off.enter_context(torch.autocast(device_type, enabled=False))
            left = reduced_precision_left()
            if left:
                raise RuntimeError(f"float32 products could not be set to IEEE precision for the measurement: {left}")
            yield
    finally:
        if saved_matmul is not None:
            torch.backends.cuda.matmul.allow_tf32 = saved_matmul
        if saved_cudnn is not None:
            torch.backends.cudnn.allow_tf32 = saved_cudnn
        if saved_precision is not None:
            torch.set_float32_matmul_precision(saved_precision)
        for name, obj in backends.items():
            if obj.fp32_precision != saved_backends[name]:
                obj.fp32_precision = saved_backends[name]
        if put_back is not None:
            put_back()


@contextlib.contextmanager
def measurement_mode() -> Iterator[None]:
    """No gradients and IEEE float32 products (``ieee_float32``) for the duration of a
    measurement.  A refusal of ``ieee_float32`` stops the measurement before it starts."""
    with ieee_float32(), torch.no_grad():
        yield
