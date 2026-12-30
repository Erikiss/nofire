"""Claude's offline GPU evaluation: python -m dauerfeuer.entstehung --out OUT --data-root DATA."""

from __future__ import annotations

import argparse
import fcntl
import gc
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch

from . import entstehung_e1 as e1
from . import evaluate, precision
from .adapters import make_adapter
from .communities_io import Ledger
from .config import load_config
from .entropie import CONFIG
from .entstehung_block import dense, donors
from .entstehung_gpu import METRICS, fit_reference, measure_doc, summarize_seed
from .entstehung_io import CHECKS, LAYER, destination, documents, ledger, load, snapshot
from .entstehung_groups import head_sets
from .entstehung_prefix import prefix
from .entstehung_previous import prediction, verified
from .entstehung_stats import decide
from .entstehung_timing import selection, series, timing
from .gegenereignis_tokens import Vocab, WINDOW_SHA
from .laesion_scaling import HEADS
from .neurons import load_folded
from .nullpunkt import DENSE_COUNTS
from .paths import RunPaths
from .pool import STREAM_VAL_FILE
from .session import config_sha, data_tag
from .utils import atomic_save_npz, read_json, sha256_file, write_json


def config(step):
    if step == 143000:
        return load_config(CONFIG)
    cfg = load_config(CONFIG.with_name("pythia410m_checkpoints.yaml"))
    cfg.model.revision = f"step{step}"
    cfg.name = cfg.name.rsplit("_step", 1)[0] + "_" + cfg.model.revision
    cfg.validate()
    return cfg


def inputs(root):
    cfg = config(143000)
    path = root / STREAM_VAL_FILE
    if not path.exists():
        path = root / data_tag(cfg) / STREAM_VAL_FILE
    if sha256_file(path) != read_json(HEADS)["pool_sha256"]["stream_val"]:
        raise ValueError("Unexpected held-out stream")
    stream = np.load(path, allow_pickle=False)
    if stream.shape != (cfg.data.stream_val_seqs, cfg.data.seq_len) or stream.dtype != np.int32:
        raise ValueError("Wrong stream shape or dtype")
    return documents(root), stream


def load_arm(paths, seed, cfg, model, ad, docs):
    path = paths.weights(seed, "A2")
    arm, meta = load_folded(str(path), model.device)
    evaluate._check_weights(arm, cfg.arm("A2"), ad.geometry)
    expected = dict(experiment=cfg.name, seed=str(seed), arm="A2", config_sha256=config_sha(cfg))
    if (any(meta.get(k) != v for k, v in expected.items())
            or json.loads(meta["pool_sha256"]) != read_json(HEADS)["pool_sha256"]):
        raise ValueError(f"Wrong weights or pool for {path}")
    try:
        masks = {s: torch.as_tensor(m, device=model.device) for s, m in e1.dense_masks(paths, seed).items()}
    except FileNotFoundError:
        # A checkpoint may have just the weights. E1 remains open without the
        # run's training and credit records, but we can still read its dense block.
        counts = {s: torch.zeros_like(arm.side(s).b, dtype=torch.long) for s in ("q", "k")}
        for ids in docs.split(2):
            x = prefix(model, ids)
            for s in counts:
                counts[s] += (arm.side(s).acts(x) > 0).sum((0, 1))
        masks = {s: n.double() / docs.numel() >= cfg.eval.dense_primary for s, n in counts.items()}
    if cfg.name == config(143000).name and [int(masks[s].sum()) for s in ("q", "k")] != list(DENSE_COUNTS[seed]):
        raise ValueError("Final counts disagree with the core study")
    return arm, masks


def run_seed(chain, key, model, ad, arm, masks, docs, fit, vocab, groups, meta, split=()):
    stamp = dict(key=key, **meta,
                 groups_sha256=sha256(json.dumps(groups, sort_keys=True).encode()).hexdigest(),
                 masks={s: sha256(m.cpu().numpy().tobytes()).hexdigest() for s, m in masks.items()})
    previous = [r for r in chain.get("seed") if r["key"] == key]
    if previous and previous != [stamp]:
        raise ValueError(f"Changed seed inputs at {key}")
    if not previous:
        chain.append("seed", **stamp)
    saved = {r["doc"]: r["sha256"] for r in chain.get("document") if r["key"] == key}
    start = time.monotonic()
    if len(saved) != len(docs):
        table, med, means = fit_reference(model, arm, masks, fit)
        outputs = torch.cat([dense(arm, masks, prefix(model, t)) for t in docs.split(1)])
        if docs.is_cuda:
            torch.cuda.synchronize(docs.device)
    ready = time.monotonic()
    rows = []
    for i, ids in enumerate(docs.split(1)):
        path = chain.dest / key / f"{i:03d}.npz"
        if i in saved:
            if sha256_file(path) != saved[i]:
                raise ValueError(f"Changed document: {path}")
            with np.load(path, allow_pickle=False) as archive:
                rows.append(dict(archive))
            continue
        row = measure_doc(model, ad, arm, masks, ids, vocab, table, med, means, groups,
                          outputs[i:i+1], donors(outputs, i), check=i == 0)
        atomic_save_npz(path, **row)
        chain.append("document", key=key, doc=i, sha256=sha256_file(path))
        rows.append(row)
        if i % 10 == 0:
            print(key, i, "document phase (s)", round(time.monotonic()-ready, 1), flush=True)
    data = {name: np.stack([row[name] for row in rows]) for name in rows[0]}
    evaluated = time.monotonic()
    result = summarize_seed(data, groups, split)
    result["runtime"] = dict(reused_documents=len(saved), reference_seconds=ready-start,
                             document_seconds=evaluated-ready, statistics_seconds=time.monotonic()-evaluated)
    result["n_dense"] = [int(masks[s].sum()) for s in ("q", "k")]
    return data, result


def head_groups(step, row, width):
    """Match each selection by layer, with twenty controls for each.

    At the final checkpoint also report sensitivity to a preceding BOS in
    the random-token probe. This extra group never enters decide().
    """
    groups = head_sets(row["heads"], verified(step, row), width, draws=20)
    if step == 143000 and "induction" in groups:
        path = CHECKS / "bos.json"
        record, = Ledger(CHECKS).get("bos_sensitivity")
        if sha256_file(path) != record["sha256"]:
            raise ValueError("BOS probe does not match the CPU ledger")
        probe = read_json(path)[str(step)]
        if probe["weights"] != row["weights"]:
            raise ValueError("Mismatched checkpoint for BOS probe")
        heads = {}
        for layer, head in probe["heads"]:
            if layer < LAYER:
                heads.setdefault(layer, []).append(head)
        if heads and heads != groups["induction"]:
            groups["induction_bos"] = heads
    return groups


def checkpoint(chain, out, models, step, row, docs, fit, vocab, split):
    cfg = config(step)
    paths = RunPaths.make(out, cfg.name)
    folder, meta = snapshot("main" if step == 143000 else step, models)
    model = load(folder, "cuda")
    ad = make_adapter(model, LAYER).to(model.device)
    groups = head_groups(step, row, ad.geometry.n_q_heads)
    seeds, raw = [], []
    for seed in cfg.seeds:
        arm, masks = load_arm(paths, seed, cfg, model, ad, docs)
        meta["arm"] = sha256_file(paths.weights(seed, "A2"))
        data, result = run_seed(chain, f"step{step}/seed{seed}", model, ad, arm, masks, docs, fit,
                                vocab, groups, meta, split)
        seeds.append(result)
        raw.append(data)

    def kl(case):
        return {m: np.stack([r[case][:, j] for r in raw]) for j, m in enumerate(METRICS)}

    verdict = e1.evaluate(paths, cfg.seeds, kl("zero"), intact_kl=kl("all"))
    if verdict["n_dense"] is None:
        verdict["n_dense"] = [s["n_dense"] for s in seeds]
    result = dict(seeds=seeds, E1=verdict, heads=row["heads"], uniform=row["uniform"],
                  previous=verified(step, row), has_induction_before_layer10="induction" in groups)
    if step == 143000:
        table = [s["KA"]["token"]["cases"]["table"]["f"] for s in seeds]
        ablated = [s["KA"]["context"]["cases"]["induction"]["f"] for s in seeds] if "induction" in groups else None
        result["final"] = decide(table, ablated)
    return result


def selection_digest(cpu):
    """Bind every GPU input through the last head selection.

    Native effects appended after selection are not GPU inputs. Appending their
    results must not invalidate previously verified GPU document files.
    """
    end = max(i for i, entry in enumerate(cpu.entries) if entry["event"] == "previous")
    return cpu.head if end + 1 == len(cpu.entries) else cpu.entries[end + 1]["previous"]


def requested(plan, only=None):
    """Checkpoints of this call in ascending order. Everything unless ``only`` names some of them."""
    steps = sorted({*plan["train"], 4000, 16000, 64000, 143000})
    if not only:
        return steps
    if set(only) - set(steps):
        raise ValueError(f"No A2 evaluation planned at {sorted(set(only) - set(steps))}")
    return [s for s in steps if s in only]


def run(out, data_root, models, chain, steps=None):
    from transformers import AutoTokenizer, __version__

    start = time.monotonic()
    prediction(chain)
    rows = series(CHECKS)
    plan = selection(rows)
    docs, fit = inputs(data_root)
    main, _ = snapshot("main", models)
    spec = dict(window=WINDOW_SHA, stream=read_json(HEADS)["pool_sha256"]["stream_val"],
                tokenizer=sha256_file(main / "tokenizer.json"), cpu=selection_digest(Ledger(CHECKS)),
                torch=str(torch.__version__), transformers=__version__, numpy=np.__version__,
                code={p.name: sha256_file(p) for p in Path(__file__).parent.glob("entstehung*.py")})
    if spec["tokenizer"] != Ledger(CHECKS).get("native_plan")[0]["tokenizer"]:
        raise ValueError("Expected the same tokenizer as the CPU measurement")
    if chain.get("gpu") and chain.get("gpu") != [spec]:
        raise ValueError("GPU inputs changed")
    if not chain.get("gpu"):
        chain.append("gpu", **spec)
    vocab = Vocab.from_tokenizer(AutoTokenizer.from_pretrained(main, local_files_only=True))
    docs, fit = [torch.as_tensor(t, device="cuda", dtype=torch.long) for t in (docs, fit)]
    # The same heads of layer 10 at every step, so that their readings form a time series.
    split = [head for layer, head in rows[143000]["heads"] if layer == LAYER]
    results, missing = {}, []
    for step in requested(plan, steps):
        cfg = config(step)
        paths = RunPaths.make(out, cfg.name)
        if not all(paths.weights(s, "A2").exists() for s in cfg.seeds):
            missing.append(step)
            continue
        begin = time.monotonic()
        with precision.measurement_mode():
            result = checkpoint(chain, out, models, step, rows[step], docs, fit, vocab, split)
        result["seconds"] = time.monotonic() - begin
        results[step] = result
        write_json(chain.dest / f"step{step}.json", result)
        gc.collect()
        torch.cuda.empty_cache()
    needed = {143000, *plan["train"]}
    required = set(missing) & needed
    summary = dict(selection=plan, missing=missing, complete=needed <= set(results), steps=results,
                   timing=timing(plan, {s: r["E1"] for s, r in results.items()}),
                   final=results.get(143000, {}).get("final"), seconds=time.monotonic()-start,
                   peak_gpu_bytes=torch.cuda.max_memory_allocated())
    path = chain.dest / "summary.json"
    write_json(path, summary)
    chain.append("summary", sha256=sha256_file(path), missing=missing)
    print(path, summary["timing"], summary["final"], "missing", missing)
    if required:
        raise FileNotFoundError(f"Missing required A2 runs: {sorted(required)}. Rerun after training.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--models", type=Path, help="Optional local snapshots instead of the offline HF cache")
    parser.add_argument("--steps", nargs="+", type=int, help="Only these checkpoints. Finished documents are reused")
    args = parser.parse_args()
    dest = destination(args.out)
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(**vars(args), chain=ledger(dest))


if __name__ == "__main__":
    main()
