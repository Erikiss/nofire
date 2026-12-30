"""Previous-token attention on the original induction probes, with V15 fixed first."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from .adapters import make_adapter
from .characterize import attention_maps
from .communities_io import Ledger
from .entstehung_io import CHECKS, LAYER, destination, ledger, load, snapshot
from .entstehung_prefix import prefix
from .entstehung_proxy import prefix_match
from .entstehung_timing import selection, series
from .utils import read_json, sha256_file, write_json

V15 = "2335a0136a16fc8dbbb0cb0f460390a17ee77c6ad714377f6d9e0b958c41ad38"
STEPS = (1000, 143000)


def prediction(chain):
    """Carry the committed prediction into a new output chain before probing."""
    master = Ledger(CHECKS)
    index, = [i for i, r in enumerate(master.entries) if r["event"] == "V15"]
    digest = master.head if len(master.entries) == index + 1 else master.entries[index + 1]["previous"]
    if digest != V15:
        raise ValueError("Changed V15")
    if not chain.get("V15"):
        chain.append("V15", **master.get("V15")[0])
    if chain.get("V15") != master.get("V15"):
        raise ValueError("Wrong prediction")


def previous_score(pattern):
    """Mean weight on key t-1 for all queries with a predecessor."""
    return pattern.diagonal(offset=-1, dim1=-2, dim2=-1).double().mean((0, 2))


@torch.no_grad()
def probe(model, vocab_size, length=256, repeats=10, layer=LAYER):
    """Also recompute induction to check sequence, model and index alignment."""
    rng = np.random.default_rng(1314)
    ids = np.stack([rng.choice(vocab_size - 1, length, replace=False) + 1 for _ in range(repeats)])
    tokens = torch.as_tensor(ids, device=model.device).repeat(1, 2)
    prev, copy = [], []

    def read(mod, args, kwargs):
        ad = make_adapter(model, len(prev))
        x = ad._hook_input(args, kwargs)
        pattern = attention_maps(ad, ad.native_q(x), ad.native_k(x))[1].exp()
        prev.append(previous_score(pattern).cpu().numpy())
        copy.append(prefix_match(pattern, length).cpu().numpy())

    hooks = [b.attention.register_forward_pre_hook(read, with_kwargs=True)
             for b in model.gpt_neox.layers[:layer]]
    try:
        prefix(model, tokens, layer=layer)
    finally:
        for hook in hooks:
            hook.remove()
    scores = np.stack(prev)
    if scores.shape != (layer, model.config.num_attention_heads) or not np.isfinite(scores).all():
        raise ValueError("Incomplete previous-token probe")
    return scores, np.stack(copy)


def select(scores, heads):
    """Rank globally within the prefix. Resolve exact ties by layer, then head."""
    scores = np.asarray(scores)
    induction = {(i, h) for i, h in heads if 0 <= i < len(scores)}
    ranked = sorted((idx for idx in np.ndindex(scores.shape) if idx not in induction),
                    key=lambda idx: (-scores[idx], *idx))
    n = len(induction) or 4
    if len(ranked) < n:
        raise ValueError("Insufficient non-induction heads")
    return [list(pair) for pair in ranked[:n]]


def verified(step, row, dest=CHECKS):
    entry, = [r for r in Ledger(dest).get("previous") if r["step"] == step]
    path = dest / f"previous_{step}.json"
    if sha256_file(path) != entry["sha256"]:
        raise ValueError("Changed previous-token probe")
    result = read_json(path)
    if (result["step"] != step or result["weights"] != row["weights"]
            or result["induction"] != row["heads"]
            or result["previous"] != select(result["scores"], row["heads"])):
        raise ValueError("Mismatched previous-token selection")
    return result["previous"]


def run(out, models):
    dest = destination(out)
    chain = ledger(dest)
    prediction(chain)
    rows = series(CHECKS)
    spec, = Ledger(CHECKS).get("proxy_plan")
    steps = sorted(set(selection(rows)["train"] + [4000, 16000, 64000, 143000]))
    for step in steps:
        row = rows[step]
        if any(r["step"] == step for r in chain.get("previous")):
            verified(step, row, dest)
            continue
        start = time.monotonic()
        folder, meta = snapshot(step, models)
        model = load(folder)
        scores, copy = probe(model, spec["vocab_size"])
        del model
        ref = np.asarray(read_json(CHECKS / f"proxy_{step}.json")["scores"])[:LAYER]
        np.testing.assert_allclose(copy, ref, atol=1e-7, rtol=0.)
        prev = select(scores, row["heads"])
        path = dest / f"previous_{step}.json"
        write_json(path, dict(step=step, **meta, scores=scores, previous=prev, induction=row["heads"],
                              max_copy_error=np.max(np.abs(copy - ref))))
        chain.append("previous", code=sha256_file(__file__), step=step, sha256=sha256_file(path),
                     seconds=round(time.monotonic()-start, 2))
        print(step, prev, scores[tuple(np.array(prev).T)], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "models"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
