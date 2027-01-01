"""Hu, Appendix E. Select five Pythia MLP neurons and matched controls.

Reference: binhu02/cm-neuron at a0aa3b4, src/cmneuron/{reference,experiments,
evaluate}.py and configs/protocol.json. All layer and neuron indices start at 0.
"""

from __future__ import annotations

import zlib

import numpy as np
import torch

from .anker_model import forward, projection


def _top(scores):
    """Forty largest signed scores across all layers, with Hu's tie order."""
    rows = []
    for layer, values in enumerate(scores):
        for j in values.argsort(descending=True)[:40].tolist():
            rows.append((float(values[j]), layer, j))
    return [(layer, j) for _, layer, j in sorted(rows, reverse=True)[:40]]


def _controls(order, pool, width):
    banned = set(order).union(pool)
    layers = [layer for layer, _ in order]
    for layer in set(layers):
        if width - sum(i == layer for i, _ in banned) < layers.count(layer):
            raise ValueError("Not enough matched controls outside the candidate pool")
    controls = []
    for draw in range(10):
        rng = np.random.default_rng([draw, zlib.crc32(b"random neuron sets")])
        chosen = []
        for layer in layers:
            while True:
                item = (layer, int(rng.integers(width)))
                if item not in banned and item not in chosen:
                    chosen.append(item)
                    break
        controls.append([list(pair) for pair in chosen])
    return controls


def _gradient_scores(model, ids, acts, direction, size):
    """Differentiate w.r.t. additive offsets, keeping parameter gradients untouched."""
    with torch.enable_grad():
        offsets = {i: torch.zeros_like(a[:, None], requires_grad=True) for i, a in enumerate(acts)}
        residual = forward(model, ids, mode="full", stop=len(acts), probe=offsets)
        grads = torch.autograd.grad((residual[:, 0] @ direction).sum(), tuple(offsets.values()))
    return [(a * g[:, 0]).mean(0) / size for a, g in zip(acts, grads)]


@torch.inference_mode(False)
@torch.no_grad()
def select_five(model, selection, single_ids, reference_ids):
    """Use only group 2 of Appendix A and a disjoint bidirectional reference set."""
    if (single_ids.ndim != 2 or single_ids.shape[1] != 1 or not len(single_ids)
            or reference_ids.ndim != 2 or reference_ids.shape[1] < 6 or not len(reference_ids)):
        raise ValueError("Expected single tokens and reference prefixes with a sixth token")
    stop = int(selection["last_contributing_layer"]) + 1
    first = (int(selection["layer"]), int(selection["neuron"]))
    layers = range(stop)
    single_ids = single_ids.clone()  # allow gradient tracing even for inference-mode inputs
    one = {}
    isolated = forward(model, single_ids, mode="full", stop=stop, trace=one)[:, 0]
    acts = [one["acts"][i] for i in layers]
    contexts = []
    context_acts = [[] for _ in layers]
    for batch in reference_ids.split(16):
        trace = {}
        h = forward(model, batch, mode="full", pos=5, stop=stop, trace=trace)
        contexts.append(h[:, 5].clone())
        for i in layers:
            context_acts[i].append(trace["acts"][i])
    center = torch.cat(contexts).mean(0)
    delta = isolated.mean(0) - center
    size = delta.norm()
    if not torch.isfinite(size) or size <= 0:
        raise ValueError("Undefined isolated minus reference direction")
    direction = delta / size
    direct = []
    for i in layers:
        weight = projection(model.gpt_neox.layers[i]).weight
        diff = acts[i].mean(0) - torch.cat(context_acts[i]).mean(0)
        direct.append(diff * (weight.T @ direction) / size)
    grad = _gradient_scores(model, single_ids, acts, direction, size)
    pool = list(dict.fromkeys(_top(direct) + _top(grad)))

    def project(h):
        return float(((h - center) @ direction).mean() / size)

    def remaining(neurons):
        # Re-run after each joint ablation to include downstream compensation.
        edits = [(i, j, 0.) for i, j in neurons]
        h = forward(model, single_ids, mode="full", stop=stop, edits=edits)
        return project(h[:, 0])

    order = [first]
    left = [project(isolated), remaining(order)]
    while len(order) < 5:
        candidates = [pair for pair in pool if pair not in order]
        values = [remaining(order + [pair]) for pair in candidates]
        index = int(np.argmin(values))
        order.append(candidates[index])
        left.append(values[index])
    return {
        "neurons": [list(pair) for pair in order],
        "controls": _controls(order, pool, acts[0].shape[1]),
        "candidate_pool": [list(pair) for pair in pool],
        "projection_left": left,
        "direction_norm": float(size),
        "last_contributing_layer": stop - 1,
        "single_tokens": len(single_ids),
        "reference_prefixes": len(reference_ids),
        "reference_length": reference_ids.shape[1],
        "reference_position": 5,
    }
