"""Measure only layer 10 of the native checkpoint proxy, plus prefix matching."""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
import time

import numpy as np
import torch

from . import characterize
from .adapters import make_adapter
from .entstehung_io import CHECKPOINTS, LAYER, destination, documents, ledger, load, snapshot
from .gegenereignis_tokens import WINDOW_SHA
from .laesion_scaling import HEADS
from .utils import read_json, sha256_file, write_json


def prefix_match(pattern, length):
    """For AB...A, the target of the second A is the first B, not the first A."""
    if pattern.shape[-2:] != (2 * length, 2 * length):
        raise ValueError("Expected exactly two copies")
    return pattern[..., length:-1, 1:length].diagonal(dim1=-2, dim2=-1).double().mean((0, 2))


@torch.no_grad()
def induction(model, vocab_size, length=256, repeats=10):
    """One score per head. Same distinct, ordinary IDs for every checkpoint."""
    rng = np.random.default_rng(1314)
    ids = np.stack([rng.choice(vocab_size - 1, length, replace=False) + 1 for _ in range(repeats)])
    tokens = torch.as_tensor(ids, device=model.device).repeat(1, 2)
    values = []
    hooks = []
    for layer in range(len(model.gpt_neox.layers)):
        def read(mod, args, kwargs, layer=layer):
            ad = make_adapter(model, layer)
            x = ad._hook_input(args, kwargs)
            logp = characterize.attention_maps(ad, ad.native_q(x), ad.native_k(x))[1]
            values.append(prefix_match(logp.exp(), length).cpu().numpy())

        hooks.append(model.gpt_neox.layers[layer].attention.register_forward_pre_hook(read, with_kwargs=True))
    try:
        model.gpt_neox(input_ids=tokens, use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    scores = np.stack(values)
    if scores.shape != (len(hooks), model.config.num_attention_heads) or not np.isfinite(scores).all():
        raise ValueError("Incomplete induction probe")
    return scores


def run(out, data_root, models, steps):
    import transformers
    from transformers import AutoTokenizer

    dest = destination(out)
    chain = ledger(dest)
    ref = read_json(HEADS)
    ids = torch.from_numpy(documents(data_root)[:64]).long()
    tokenizer = AutoTokenizer.from_pretrained(models / "143000", local_files_only=True)
    spec = dict(window0=WINDOW_SHA, docs=len(ids), torch=str(torch.__version__), numpy=np.__version__,
                transformers=transformers.__version__, threads=torch.get_num_threads(),
                code=sha256_file(__file__), io=sha256_file(Path(__file__).with_name("entstehung_io.py")),
                tokenizer=sha256_file(models / "143000" / "tokenizer.json"), vocab_size=tokenizer.vocab_size)
    if not chain.get("proxy_plan"):
        chain.append("proxy_plan", **spec)
    elif chain.get("proxy_plan") != [spec]:
        raise ValueError("Proxy inputs changed")
    done = {r["step"]: r for r in chain.get("proxy")}
    for step in steps:
        path = dest / f"proxy_{step}.json"
        if step in done:
            if sha256_file(path) != done[step]["sha256"]:
                raise ValueError(f"Changed proxy at {step}")
            continue
        start = time.monotonic()
        folder, meta = snapshot(step, models)
        model = load(folder)
        scores = induction(model, tokenizer.vocab_size)
        print(step, "max prefix match", scores.max(), flush=True)
        # The check in characterize_model deep-copies the model into float64.
        # As in laesion_scaling, only the prefix through layer 10 is needed.
        model.gpt_neox.layers = model.gpt_neox.layers[:LAYER + 1]
        result = characterize.characterize_model(model, ids, layers=[LAYER], min_query_pos=ref["min_query_pos"],
                                                  link_min_weight=ref["link_min_weight"], batch=1, device="cpu")
        table = result["table"][LAYER]
        write_json(path, dict(step=step, **meta, scores=scores, heads=np.argwhere(scores >= .1),
                              table=table, adapter_check=result["adapter_check"]))
        chain.append("proxy", step=step, **meta, sha256=sha256_file(path), seconds=round(time.monotonic()-start, 2))
        del model, result
        gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "data-root", "models"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--steps", nargs="+", type=int, choices=CHECKPOINTS, default=list(CHECKPOINTS))
    run(**vars(parser.parse_args()))
