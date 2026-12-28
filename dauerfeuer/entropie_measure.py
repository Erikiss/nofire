"""Exploratory token measurements on the main grid's Pythia layer.

Run the whole loop under precision.measurement_mode(). One native pass suffices
for every seed and arm. Per-head results have axes [document, token, head].
For budget arms, store the nonzero ReLUs in that row order, neuron index last.
"""

from __future__ import annotations

from dataclasses import replace

import torch

from . import evaluate, measure
from .adapters import AttentionAdapter
from .neurons import FoldedQK, FoldedSide


def _pattern(adapter: AttentionAdapter, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """The log pattern from AttentionAdapter.attend, skipping the value and output maps."""
    qt, _ = adapter.post("q", q)
    kt, _ = adapter.post("k", k)
    return adapter.log_pattern(adapter.scores(qt, kt))


def native_batch(model: torch.nn.Module, adapter: AttentionAdapter, ids: torch.Tensor
                 ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return x, native log pattern, next-token entropy H[t] and observed-token S[t].

    S[t] uses logits[t-1] and is undefined at t=0. H[t] uses logits[t], including
    the final prediction of the window. Both are in nats, computed in float64
    and stored in float32 like the main grid's baselines.
    """
    rec = adapter.capture_native(model, ids)
    x = rec["x"]
    surprisal, prior = evaluate._surprisal_and_prior_entropy(rec["logits"], ids)
    last = measure.entropy_from_logits(rec["logits"][:, -1:])
    del rec
    h = torch.cat((prior[:, 1:], last), dim=1)
    logp = _pattern(adapter, adapter.native_q(x), adapter.native_k(x))
    return x, logp, h.float(), surprisal.float()


def _path_norm(side: FoldedSide, x: torch.Tensor) -> torch.Tensor:
    """Per-head L2 norm of B(Ax) before RoPE, excluding the static bias."""
    if side.dp_A is None or side.dp_B is None:
        raise ValueError("Both low-rank factors are required")
    return torch.linalg.vector_norm(replace(side, dp_bias=None).dense_path(x), dim=-1)


def _activity(z: torch.Tensor, dense: torch.Tensor | None) -> dict[str, torch.Tensor]:
    """Number firing and mean ReLU per neuron, including zeros. Empty groups have no mean."""
    fired = z > 0
    result = {"count": fired.sum(-1, dtype=torch.int16)}
    if dense is not None:
        if dense.dtype != torch.bool or dense.shape != z.shape[-2:]:
            raise ValueError("Expected a boolean [head, neuron] dense mask")
        # Lossless sparse rows. The already measured counts give the row lengths.
        if z.shape[-1] > 256:
            raise ValueError("The uint8 neuron index requires at most 256 neurons per head")
        index = fired.flatten().nonzero().flatten()
        result["neuron"] = (index % z.shape[-1]).to(torch.uint8)
        result["relu"] = z.flatten().index_select(0, index)
        for group, mask in (("dense", dense), ("sparse", ~dense)):
            result[group + "_count"] = (fired & mask).sum(-1, dtype=torch.int16)
            size = mask.sum(-1)
            mean = (z * mask).sum(-1) / size.clamp_min(1)
            result[group + "_mean"] = mean.masked_fill(size == 0, float("nan"))
    return result


def seed_batch(adapter: AttentionAdapter, x: torch.Tensor, native_logp: torch.Tensor,
               weights: dict[str, FoldedQK], dense: dict[str, dict[str, torch.Tensor]]
               ) -> dict[str, torch.Tensor]:
    """Measure one seed. dense[arm][side] is fixed by the stored primary-window rates.

    KA is the main grid's KL(native || replacement) at each query. Its gap is
    A1 minus A2. Compute both arms on the same x and subtract in float64.
    """
    out, ka = {}, {}
    for arm in ("A1", "A2", "A2dense"):
        raw = {}
        for name in ("q", "k"):
            side = weights[arm].side(name)
            if arm == "A2dense":
                z = side.acts(x)
            else:
                z, raw[name], path = side.forward_parts(x)
                if path is not None:
                    raise ValueError(f"{arm} cannot have a dense path")
            stats = _activity(z, None if arm == "A1" else dense[arm][name])
            out.update({f"{arm}_{name}_{key}": value for key, value in stats.items()})
            del z
        if arm != "A2dense":
            logp = _pattern(adapter, raw["q"], raw["k"])
            ka[arm] = evaluate._by_rows(measure.pattern_kl64, native_logp, logp, axis=2)
            del logp
    out["ka_gap"] = (ka["A1"] - ka["A2"]).transpose(1, 2).float()
    for arm in ("A4r1", "A4r2", "A4r4", "A4r8"):
        for name in ("q", "k"):
            out[f"{arm}_{name}_norm"] = _path_norm(weights[arm].side(name), x)
    return out
