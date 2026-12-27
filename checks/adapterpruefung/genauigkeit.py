"""Does the adapter check of the characterisation (max|a - b| / mean|b| < 2e-4) test the
re-implementation, or float32 rounding?  Pythia-410m, every layer, the first held-out document
of the core pool, CPU.

Columns per layer (the metric of the check throughout):
  f32_check    adapter vs library, both float32 (the check as it ran up to commit 2a47b07)
  f32_adapter  adapter in float32 vs the adapter arithmetic in float64, same input x
  f32_library  library in float32 vs the adapter arithmetic in float64, same input x
  f64_check    adapter vs library, both float64 (the check since docs/nachtrag.md, 27.12.2026)
  tail         max|out| / mean|out| of the float64 attention output

Usage, from the repository root, with a prepared token pool of the config:
  DAUERFEUER_DATA_ROOT=DATA_ROOT python checks/adapterpruefung/genauigkeit.py configs/pythia410m_core.yaml OUT
"""
import copy
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dauerfeuer.adapters import make_adapter  # noqa: E402
from dauerfeuer.characterize import _capture_layers, _float64_twin, exact_matmul  # noqa: E402
from dauerfeuer.config import load_config  # noqa: E402
from dauerfeuer.session import open_session  # noqa: E402


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    """The relative error of the check: max |a - b| / mean |b|."""
    return float((a - b).abs().max() / b.abs().mean().clamp_min(1e-12))


cfg = load_config(sys.argv[1])
sess = open_session(cfg, sys.argv[2], device="cpu", self_check=False)
model = sess.model
ids = sess.pool.stream_val_ids()[:1]
layers = list(range(make_adapter(model, 0).geometry.n_layers))
with torch.no_grad(), exact_matmul():
    ad32 = {layer: make_adapter(model, layer) for layer in layers}
    xs, outs = _capture_layers(model, ad32, ids, with_outputs=True)
    twin = copy.deepcopy(model).double()
    ad64 = {layer: _float64_twin(make_adapter(twin, layer)) for layer in layers}
    xs64, outs64 = _capture_layers(twin, ad64, ids, with_outputs=True, dtype=torch.float64)
    print("layer  f32_check  f32_adapter  f32_library  f64_check  tail")
    for layer in layers:
        x, lib = xs[layer][:1], outs[layer]
        a32 = ad32[layer].attend_native(x)["out"]
        exact = ad64[layer].attend_native(x.double())["out"]
        f64 = rel(ad64[layer].attend_native(xs64[layer][:1])["out"], outs64[layer])
        tail = float(exact.abs().max() / exact.abs().mean())
        print(f"{layer:5d}  {rel(a32, lib):9.2e}  {rel(a32.double(), exact):11.2e}  "
              f"{rel(lib.double(), exact):11.2e}  {f64:9.2e}  {tail:5.1f}", flush=True)
