"""Offline V15, native KA at layer 10. Only window 0 and frozen CPU snapshots."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from .adapters import make_adapter
from .entstehung_block import donors, native
from .entstehung_cpu import Attention
from .entstehung_difference import difference, verdict
from .entstehung_groups import head_sets
from .entstehung_io import CHECKS, LAYER, destination, documents, ledger, load, snapshot
from .entstehung_prefix import layer_step, positions, prefix
from .entstehung_previous import STEPS, prediction, verified
from .entstehung_stats import FRACTIONS, mix, summarize
from .entstehung_timing import series
from .gegenereignis_tokens import WINDOW_SHA
from .precision import measurement_mode
from .utils import atomic_save_npz, sha256_file, write_json

SIDES = ("joint", "q", "k")


def fit_means(model, adapter, fit, layer=LAYER):
    h = model.config.num_attention_heads
    total = torch.zeros(layer, h, model.config.hidden_size // h, dtype=torch.float64)
    mu = None
    for j, tokens in enumerate(fit.split(1)):
        x = prefix(model, tokens, totals=total, layer=layer)
        part = native(adapter, x).double().sum((0, 1))
        mu = part if mu is None else mu + part
        if j % 32 == 0:
            print("fit", j, flush=True)
    return (total / fit.numel()).float(), (mu / fit.numel()).float()


def clean(model, adapter, ids, starts, layer=LAYER):
    """Cache only the clean residuals immediately before the first affected layers."""
    states = {}
    hooks = [model.gpt_neox.layers[i].register_forward_pre_hook(
        lambda mod, args, i=i: states.update({i: args[0]})) for i in starts]
    try:
        y = native(adapter, prefix(model, ids, layer=layer))
    finally:
        for hook in hooks:
            hook.remove()
    return y, states


def changed(model, adapter, states, group, means, layer=LAYER):
    """Resume at the first affected layer, including all later attention and MLPs."""
    body = model.gpt_neox
    start = min(group)
    x = states[start]
    pos, rotary = positions(body, x)
    for i in range(start, layer):
        block = body.layers[i]

        def replace(mod, args):
            mix = args[0].unflatten(-1, means.shape[1:]).clone()
            mix[:, :, group[i]] = means[i, group[i]]
            return (mix.flatten(-2),)

        hook = block.attention.dense.register_forward_pre_hook(replace) if i in group else None
        try:
            x = layer_step(block, x, pos, rotary)
        finally:
            if hook:
                hook.remove()
    return native(adapter, body.layers[layer].input_layernorm(x))


def one_side(y, alt, side):
    z = y.clone()
    z[:, :, side] = alt[:, :, side]
    return z


def measure(model, adapter, docs, fit, groups, archived, report, layer=LAYER, offset=0):
    means, mu = fit_means(model, adapter, fit, layer)
    starts = {min(g) for g in groups.values()}
    pairs = [clean(model, adapter, t, starts, layer) for t in docs.split(1)]
    outputs = torch.cat([y for y, _ in pairs])
    for i, (y, states) in enumerate(pairs[offset:], offset):
        attn = Attention(adapter, y)
        other = donors(outputs, i)
        # Reuse the verified joint curve, including the exact document assignments.
        curves = np.zeros((3, len(FRACTIONS)))
        curves[0] = archived[i]
        for j, f in enumerate(FRACTIONS[1:], 1):
            alt = mix(y, mu, other, f)
            if i == 0 or j == len(FRACTIONS) - 1:
                np.testing.assert_allclose(attn(alt), curves[0, j], rtol=1e-6, atol=1e-8)
            for s in range(2):
                curves[1+s, j] = attn(one_side(y, alt, s))
        row = dict(curve=curves)
        for label, group in groups.items():
            alt = changed(model, adapter, states, group, means, layer)
            if i == 0 and label in ("induction", "previous"):
                ref = prefix(model, docs[:1], selected=group, means=means, layer=layer)
                torch.testing.assert_close(alt, native(adapter, ref), atol=0., rtol=0.)
            row[label] = np.array([attn(alt), attn(one_side(y, alt, 0)), attn(one_side(y, alt, 1))])
        report(i, row)


def estimates(data, groups):
    result = {}
    for i, side in enumerate(SIDES):
        curves = data["curve"][:, i]
        damage = {name: data[name][:, i] for name in groups}
        summary = summarize(curves, damage)
        summary["previous_minus_induction"] = (difference(curves, damage["previous"], damage["induction"])
                                               if "induction" in groups else None)
        controls = {}
        for name, key in (("induction", "control_"), ("previous", "previous_control_")):
            if name in groups:
                values = [v["f"]["value"] for k, v in summary["cases"].items() if k.startswith(key)]
                if values and None not in values:
                    controls[name] = dict(n=len(values), median=np.median(values), low=min(values), high=max(values))
        result[side] = dict(**summary, controls=controls)
    return result


def run(out, models, data_root):
    import transformers

    dest = destination(out)
    chain = ledger(dest)
    prediction(chain)
    rows = series(CHECKS)
    ids = torch.from_numpy(documents(data_root)).long()
    spec = dict(window=WINDOW_SHA, torch=str(torch.__version__), transformers=transformers.__version__,
                numpy=np.__version__, threads=torch.get_num_threads(), sides=list(SIDES),
                code={name: sha256_file(Path(__file__).with_name(f"entstehung_{name}.py"))
                      for name in ("native_heads", "groups", "difference", "previous", "prefix", "stats", "cpu", "block")})
    if not chain.get("heads_plan"):
        chain.append("heads_plan", **spec)
    if chain.get("heads_plan") != [spec]:
        raise ValueError("Changed native head inputs")
    results = {}
    for step in STEPS:
        start = time.monotonic()
        row = rows[step]
        prev = verified(step, row, dest)
        groups = head_sets(row["heads"], prev)
        path = dest / f"heads_{step}.npz"
        prior = [e for e in chain.get("heads") if e["step"] == step]
        if prior:
            if sha256_file(path) != prior[0]["raw"]:
                raise ValueError("Changed head results")
        else:
            folder, meta = snapshot(step, models)
            model = load(folder)
            adapter = make_adapter(model, LAYER)
            with np.load(CHECKS / f"native_{step}.npz", allow_pickle=False) as src:
                curve = np.column_stack([src["all"]] + [src[f"full_{i}"] for i in range(1, len(FRACTIONS))])
            records = []
            partial = dest / f"heads_{step}.partial.npz"
            if partial.exists():
                with np.load(partial, allow_pickle=False) as saved:
                    values = dict(saved)
                records.extend({k: a[i] for k, a in values.items()} for i in range(len(values["curve"])))

            def save(target):
                atomic_save_npz(target, **{k: np.stack([r[k] for r in records]) for k in records[0]})

            def report(i, record):
                records.append(record)
                save(partial)
                print(step, "doc", i, "elapsed", round(time.monotonic() - start, 1), flush=True)

            with measurement_mode():
                measure(model, adapter, ids[:64], ids[64:], groups, curve, report, offset=len(records))
            del model, adapter
            save(path)
            partial.unlink()
            chain.append("heads", **meta, step=step, raw=sha256_file(path),
                         seconds=round(time.monotonic()-start, 2))
        with np.load(path, allow_pickle=False) as data:
            results[step] = dict(induction=row["heads"], previous=prev, groups=groups,
                                 sides=estimates(data, groups))
        print(step, results[step]["sides"]["joint"]["previous_minus_induction"], flush=True)
    states = verdict({s: step["sides"]["joint"]["previous_minus_induction"] for s, step in results.items()})
    path = dest / "heads.json"
    write_json(path, dict(steps=results, V15=states))
    chain.append("heads_summary", sha256=sha256_file(path))
    print(path, states, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "models", "data-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
