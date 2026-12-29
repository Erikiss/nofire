"""Exploratory V7. Measure the sink separately from the conditional distance profile."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import torch

from . import characterize as ch
from .adapters import make_adapter

GROUPS = {"positional": "positionell", "mixed": "gemischt", "content": "inhaltlich"}
# Exploratory assumptions, fixed before the measurements (see docs/laesion_skalierung.md).
RULE = dict(min_sizes=3, min_log_r2=.8, max_scaled_rmse=.10, max_ratio=.8, alpha="positive")
REFERENCE_ATOL = 1e-4


def relative_layer(layers):
    """Nearest block centre to (10 + 0.5)/24; prefer the later block on a tie."""
    return 21 * layers // 48


def readouts(logp, values, query_min):
    """One document. Return mean sink, relative V norm and conditional P(d | key > 0).

    Each query has the same weight. Re-normalise in log space, including when the sink
    rounds to 1. Distance zero represents self-attention. Future keys have zero mass.
    """
    heads, length, _ = logp.shape
    rows = logp[:, query_min:]
    sink = rows[..., 0].exp().mean(1, dtype=torch.float64)
    norms = torch.linalg.vector_norm(values.double(), dim=-1)  # [T,H]
    ratio = norms[0] / norms[1:].quantile(.5, dim=0)
    if not torch.isfinite(ratio).all():
        raise ValueError("Undefined norm ratio")
    p = rows[..., 1:].softmax(-1)
    positions = torch.arange(length, device=p.device)
    lag = (positions[query_min:, None] - positions[None, 1:]).clamp_min(0)
    profile = torch.zeros((heads, length - 1), dtype=torch.float64, device=p.device)
    profile.index_add_(1, lag.flatten(), p.flatten(1).double())
    return sink, ratio, profile / (length - query_min)


@torch.no_grad()
def measure(model, ids, query_min, device):
    """Reuse the package's exact products, adapter test, centred cells and fold rule."""
    layer = relative_layer(model.config.num_hidden_layers)
    ad = make_adapter(model, layer).to(device)
    heads, length = ad.geometry.n_q_heads, ids.shape[1]
    dist = ch.DistanceR2(heads, length, *ch.raw_window("primary", query_min), device=device)
    with ch.exact_matmul():
        err = ch._check_adapters(model, [layer], ids[:1].to(device), device)[layer]
        records = []
        for index, doc in enumerate(ids):
            x = ad.capture_x(model, doc[None].to(device))
            scores, logp, *_ = ch.attention_maps(ad, ad.native_q(x), ad.native_k(x))
            dist.update(scores, index % 2)
            records.append(readouts(logp[0], ad.native_v(x)[0], query_min))
            del x, scores, logp
    sink, ratio, profiles = [torch.stack(v).cpu().numpy() for v in zip(*records)]
    if not np.allclose(profiles.sum(-1), 1., rtol=0, atol=1e-6):
        raise ValueError("Invalid conditional profile")
    profiles /= profiles.sum(-1, keepdims=True)
    r2, pos = dist.r2().numpy(), dist.r2_pos().numpy()
    if not (np.isfinite(r2).all() and np.isfinite(pos).all() and np.isfinite(sink).all()):
        raise ValueError("Degenerate scores or missing documents")
    classes = ch._classify(r2, pos, ch.POSITIONAL_MIN_R2, ch.CONTENT_MAX_R2_POS)
    # Length in tokens including the query itself. A self-only head has range one.
    xi = profiles @ np.arange(1, length)
    metrics = dict(r2_dist=r2, r2_pos=pos, attn_sink=sink.mean(0), v_ratio=ratio.mean(0), xi=xi.mean(0))
    groups, folded = {}, {}
    for group in GROUPS:
        selected = np.asarray(classes) == group
        if not selected.any():
            continue
        groups[group] = dict(n=int(selected.sum()), **{k: float(v[selected].mean()) for k, v in metrics.items()})
        folded[group] = np.stack([profiles[i::2, selected].mean((0, 1)) for i in (0, 1)])
    return (dict(layer=layer, adapter_relative_error=err, head_classes=classes, heads=metrics,
                 classes=groups), folded)


def check_reference(result, reference):
    """The final 410M head classes and three common metrics must reproduce heads.json."""
    choice = reference["choice"]
    if result["layer"] != choice["layer"] or result["head_classes"] != choice["head_classes"]:
        raise ValueError("410M head classes disagree with heads.json")
    row = reference["table"][str(choice["layer"])]
    errors = {k: float(np.max(np.abs(result["heads"][k] - np.asarray(row[k]))))
              for k in ("r2_dist", "r2_pos", "attn_sink")}
    if not all(v <= REFERENCE_ATOL for v in errors.values()):
        raise ValueError(f"410M did not reproduce heads.json: {errors}")
    return errors


def cdf_rmse(profiles, scale):
    """Exact RMS gap between pairs of step CDFs on the log-distance axis.

    Integrate over the union of supports (no clipping after rescaling). Use the same
    denominator log(T) in both comparisons. The curves are identical outside this union.
    """
    axis = np.log(np.arange(1, profiles.shape[1] + 1))[None, :] - np.log(scale)[:, None]
    edges = np.unique(axis)
    if len(edges) == 1:
        return 0.
    rows = []
    for x, y in zip(axis, profiles, strict=True):
        rows.append(np.r_[0., y.cumsum()][np.searchsorted(x, edges[:-1], side="right")])
    squared = np.mean([(a - b) ** 2 for a, b in combinations(rows, 2)], axis=0)
    return float(np.sqrt(squared @ np.diff(edges) / np.log(profiles.shape[1] + 1)))


def collapse(sizes, profiles):
    """Fit log mean length on even documents only. Score entire CDFs on odd ones."""
    if len(sizes) < RULE["min_sizes"]:
        return dict(verdict="offen", reason="zu wenige Größen")
    n = np.asarray(sizes)
    if len(np.unique(n)) != len(n):
        raise ValueError("Each model size may enter the size fit only once")
    train, test = np.asarray(profiles).transpose(1, 0, 2)
    x = np.log(n)
    y = np.log(train @ np.arange(1, train.shape[-1] + 1))
    alpha, intercept = np.polyfit(x, y, 1)
    sst = ((y - y.mean()) ** 2).sum()
    if sst <= np.finfo(float).eps:
        return dict(verdict="widerlegt", reason="konstante Reichweite", alpha=0.)
    r2 = 1 - ((y - alpha * x - intercept) ** 2).sum() / sst
    before = cdf_rmse(test, np.ones(len(x)))
    after = cdf_rmse(test, np.exp(alpha * (x - x.mean())))
    passed = (alpha > 0 and r2 >= RULE["min_log_r2"] and before > 0 and
              after <= RULE["max_scaled_rmse"] and after <= RULE["max_ratio"] * before)
    return dict(alpha=float(alpha), log_r2=float(r2), before=before, after=after,
                verdict="bestätigt" if passed else "widerlegt")
