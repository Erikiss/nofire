"""Causal intervention on post-GELU MLP activations and token-level sign probes."""

from __future__ import annotations

from contextlib import ExitStack
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from .carmichael_stats import SEED, controls, groups, intervals
from .gegenereignis_run import batch, fork
from .gegenereignis_tokens import TRAIL
from .utils import write_json


def random_blocks():
    # All tokenizer IDs, excluding special EOT/pad and unused logit rows.
    rng = np.random.default_rng(SEED)
    return torch.from_numpy(rng.integers(2, 50277, (200, 50)))


def substitute(index, value):
    def hook(module, args):
        args[0][..., index] = value
    return hook


def loss(model, ids, start):
    """Average causal CE. Target t is scored from row t−1, including t=50."""
    total = 0.
    for block in ids.split(20):
        hidden = model.gpt_neox(block[:, :-1], use_cache=False).last_hidden_state
        selected = hidden[:, start-1:].flatten(0, 1)
        labels = block[:, start:].flatten()
        for feat, y in zip(selected.split(512), labels.split(512)):
            total += F.cross_entropy(model.embed_out(feat), y, reduction="none").double().sum().item()
    return total / (len(ids) * (ids.size(1) - start))


@torch.inference_mode()
def intervene(model, text, repeated, mask, means):
    with ExitStack() as stack:
        if mask is not None:
            for layer, chosen, avg in zip(model.gpt_neox.layers, mask, means, strict=True):
                ids = torch.from_numpy(np.flatnonzero(chosen))
                if len(ids):
                    stack.enter_context(layer.mlp.dense_4h_to_h.register_forward_pre_hook(
                        substitute(ids, torch.as_tensor(avg, dtype=model.dtype)[ids])))
        return [loss(model, text, 1), loss(model, repeated, 50)]


def ablations(model, docs, rows, path):
    masks = groups(rows["group"])
    matched = controls(rows["group"])
    text = torch.as_tensor(docs[64:68], dtype=torch.long)
    repeated = random_blocks().repeat(1, 2)
    result = {name + "_controls": [] for name in masks}
    start = perf_counter()
    for name, mask in [("base", None), *masks.items(), ("zero", masks["all"])]:
        means = rows["activation"] if name != "zero" else np.zeros_like(rows["activation"])
        result[name] = intervene(model, text, repeated, mask, means)
        print(name, result[name], round(perf_counter()-start, 1), flush=True)
    write_json(path, result)
    for name, draws in matched.items():
        rows[name + "_controls"] = draws
        for j, mask in enumerate(draws):
            values = intervene(model, text, repeated, mask, rows["activation"])
            result[name + "_controls"].append(values)
            write_json(path, result)
            print(name, j + 1, values, round(perf_counter()-start, 1), flush=True)
    return result


@torch.inference_mode()
def failures(model, size, docs, rows):
    from .carmichael_data import phantoms

    def observe(ids, conditions, **kwargs):
        def counter(layer):
            def hook(module, inputs, pre):
                for key, sequences, positions in conditions:
                    x = pre[sequences, positions]
                    counts[key][layer] += (x < 0).sum((0, 1)).numpy()
                    if layer == 0:
                        totals[key] += x.size(0) * x.size(1)
            return hook
        with ExitStack() as stack:
            for i, layer in enumerate(model.gpt_neox.layers):
                stack.enter_context(layer.mlp.dense_h_to_4h.register_forward_hook(counter(i)))
            model.gpt_neox(ids, **kwargs)

    metrics = ["random", "copy", "original", "phantom"]
    totals = dict.fromkeys(metrics, 0)
    counts = {k: np.zeros_like(rows["group"], dtype=np.int64) for k in metrics}
    for repeated in random_blocks().repeat(1, 2).split(20):
        observe(repeated, [("random", slice(None), slice(50)), ("copy", slice(None), slice(50, 100))],
                use_cache=False)

    for index, paths in phantoms(size, docs[:64]):
        end = max(i for i, _, _ in paths)
        clean = torch.as_tensor(docs[index:index+1, :end], dtype=torch.long)
        cache = model.gpt_neox(clean, use_cache=True).past_key_values
        for j in range(0, len(paths), 10):
            tokens, pos, mask = batch(paths[j:j+10], "cpu")
            prefix = fork(cache, len(tokens), mask.shape[1] - tokens.shape[1])
            tail = slice(-TRAIL-1, None)
            observe(tokens, [("original", slice(0, None, 2), tail), ("phantom", slice(1, None, 2), tail)],
                    position_ids=pos, attention_mask=mask, past_key_values=prefix, use_cache=True)
    if totals["original"] != totals["phantom"] or totals["copy"] != 10000 or totals["random"] != 10000:
        raise ValueError("Incomplete sign probe")
    for key in metrics:
        rows[key] = counts[key] / totals[key]
    return dict(tokens={**totals, "below": docs[:64].size},
                rates=intervals(rows, [*metrics, "below"]))


def reduced_ablations(model, docs, rows, path):
    """Keep the unmatched full interventions separate from all size-restricted comparisons."""
    from .carmichael_stats import reduced_groups

    text = torch.as_tensor(docs[64:68], dtype=torch.long)
    repeated = random_blocks().repeat(1, 2)
    result = {}
    start = perf_counter()
    for name, chosen, draws in reduced_groups(rows["group"]):
        rows[f"subset_{name}"] = chosen
        rows[f"subset_{name}_controls"] = draws
        result[name] = intervene(model, text, repeated, chosen, rows["activation"])
        result[name + "_controls"] = []
        for j, mask in enumerate(draws):
            values = intervene(model, text, repeated, mask, rows["activation"])
            result[name + "_controls"].append(values)
            write_json(path, result)
            print("subset", name, j + 1, values, round(perf_counter()-start, 1), flush=True)
    return result
