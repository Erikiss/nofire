"""Post-hoc check of Olsson et al., footnote 31. Never used to select heads."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from .adapters import make_adapter
from .characterize import attention_maps
from .entstehung_io import destination, ledger, load, snapshot
from .entstehung_proxy import prefix_match
from .entstehung_timing import selection, series
from .utils import sha256_file, write_json


@torch.no_grad()
def probe(model, vocab_size):
    # Repeat exactly the primary random draws, with one extra leading BOS.
    length = 256
    rng = np.random.default_rng(1314)
    ids = np.stack([rng.choice(vocab_size - 1, length, replace=False) + 1 for _ in range(10)])
    tokens = torch.as_tensor(ids).repeat(1, 2)
    tokens = torch.nn.functional.pad(tokens, (1, 0), value=model.config.bos_token_id)
    scores = []

    def read(mod, args, kwargs):
        ad = make_adapter(model, len(scores))
        x = ad._hook_input(args, kwargs)
        logp = attention_maps(ad, ad.native_q(x), ad.native_k(x))[1]
        # BOS still competes for attention. Only remove its row and column after softmax.
        scores.append(prefix_match(logp[..., 1:, 1:].exp(), length).numpy())

    hooks = [b.attention.register_forward_pre_hook(read, with_kwargs=True) for b in model.gpt_neox.layers]
    try:
        model.gpt_neox(input_ids=tokens, use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    scores = np.stack(scores)
    if scores.shape != (len(hooks), model.config.num_attention_heads) or not np.isfinite(scores).all():
        raise ValueError("Invalid BOS probe")
    return scores


def run(out, models):
    dest = destination(out)
    rows = series(dest)
    chain = ledger(dest)
    spec, = chain.get("proxy_plan")
    start = time.monotonic()
    results = {}
    for step in [*selection(rows)["window"][:2], max(rows)]:
        folder, meta = snapshot(step, models)
        model = load(folder)
        scores = probe(model, spec["vocab_size"])
        heads = np.argwhere(scores >= .1)
        results[step] = dict(**meta, bos=model.config.bos_token_id, scores=scores, heads=heads)
        print(step, scores.max(), len(heads), heads.tolist(), flush=True)
        del model
    path = dest / "bos.json"
    write_json(path, results)
    chain.append("bos_sensitivity", code=sha256_file(__file__), sha256=sha256_file(path),
                 seconds=round(time.monotonic() - start, 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    run(**vars(parser.parse_args()))
