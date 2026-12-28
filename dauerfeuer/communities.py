"""Exploratory Llama/Pythia comparison. Both stages run offline."""

from __future__ import annotations

import argparse
import fcntl
import importlib.metadata
from pathlib import Path
import sys
import time

import numpy as np
import torch
from packaging.version import Version

from . import communities_llama as llama
from .communities_analysis import H_MIN, analyze, check_bridge
from .communities_io import Ledger, MANIFEST, RELEASE, release
from .communities_model import REVISION, snapshot
from .communities_null import REPLICATES, SWEEPS
from .communities_pythia import CHECK_ATOL, load_window
from .communities_rules import PREFIX_BYTES, REGEX_RETRY_TIMEOUT, REGEX_TIMEOUT, parse_rules
from .communities_selection import GAMMAS, MIN_DOCS, N_EXAMPLES, SLOTS, choose
from .communities_stats import ALPHA, EDGES, TOL
from .entropie_stats import draws
from .utils import atomic_write_text, log, sha256_file, write_json

REPS = 2000


def versions():
    from transformers import LlamaForCausalLM  # noqa: F401

    minima = {"torch": "2.4", "transformers": "4.51", "scipy": "1.13", "numpy": "1.26",
              "safetensors": "0.4"}
    result = {k: importlib.metadata.version(k) for k in
              (*minima, "tokenizers", "huggingface_hub", "regex", "fonttools")}
    for key, minimum in minima.items():
        if Version(result[key]) < Version(minimum):
            raise RuntimeError(f"Need {key} >= {minimum}")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The model stages require a CUDA device with bfloat16")
    return dict(python=sys.version.split()[0], **result, gpu=torch.cuda.get_device_name())


def settings():
    return dict(versions=versions(), release=RELEASE, manifest=sha256_file(MANIFEST),
                code={p.name: sha256_file(p) for p in Path(__file__).parent.glob("communities*.py")},
                llama=llama.SETTINGS, revision=REVISION, resolutions=list(GAMMAS), min_size=2,
                min_docs=MIN_DOCS, slots=list(SLOTS),
                signature="ordered set of IDs with >=2 active, identical nonempty pairs",
                m="max absolute partial r for m >= 2 by outcome", alpha=ALPHA,
                matches=REPLICATES, sweeps=SWEEPS, kat_r=H_MIN, pythia_atol=CHECK_ATOL,
                book_atol=TOL, edges=list(EDGES), reps=REPS, examples=N_EXAMPLES,
                prefix_bytes=PREFIX_BYTES, regex_timeout=REGEX_TIMEOUT,
                regex_retry_timeout=REGEX_RETRY_TIMEOUT)


def harvest(win, model, tokenizer, groups, scale):
    """Accumulate training moments online. Do not write a token-by-neuron matrix."""
    members = np.unique([m for row in groups for m in row["members"]])
    shape = win.starts.shape[0], win.starts.shape[1] - 1
    sums = np.zeros(len(members))
    squares = np.zeros(len(members))
    ll = {}
    if scale is not None:
        mean, std = np.array([scale[str(m)] for m in members]).T
        indices = [np.searchsorted(members, r["members"]) for r in groups]
        ll["z"] = np.empty((*shape, len(groups)), np.float32)

    for d, (raw, starts) in enumerate(zip(win.raw, win.starts)):
        row = llama.measure(model, tokenizer, raw, starts, members)
        a = row.pop("activation")
        if not np.isfinite(a).all():
            raise ValueError("Nonfinite Llama activation")
        for key, values in row.items():
            if d == 0:
                ll[key] = np.empty((len(win.raw), *values.shape), dtype=values.dtype)
            ll[key][d] = values
        if scale is None:
            sums += a.sum(0, dtype=np.float64)
            squares += np.einsum("ij,ij->j", a, a, dtype=np.float64)
        else:
            z = np.divide(a - mean, std, out=np.zeros_like(a), where=std > 0)
            ll["z"][d] = np.column_stack([z[:, g].mean(1) for g in indices])
        if d % 10 == 9:
            log(f"Llama: {d+1}/{len(win.raw)}")
    if scale is None:
        mean = sums / np.prod(shape)
        std = np.sqrt(np.maximum(0., squares / np.prod(shape) - mean ** 2))
        scale = {str(m): [float(mu), float(s)] for m, mu, s in zip(members, mean, std)}
    return ll, scale


def _start(dest, ledger, stage, rules_file, config):
    if stage == "auswahl":
        if ledger.get("auswahl") or ledger.get("erklaerungen") or ledger.get("bestaetigung"):
            raise ValueError("Selection already frozen")
        return None, None, None
    if stage != "pruefung":
        raise ValueError("Invalid stage")
    choice, digest = ledger.frozen(config)
    raw = (rules_file or dest / "erklaerungen.json").read_bytes()
    rules = parse_rules(raw, [row["id"] for row in choice["selected"]])
    ledger.bind_rules(raw, rules, digest)
    return choice, digest, rules


def _run(out, data_root, release_path, stage, model_path, rules_file, dest):
    from .communities_report import render

    start = time.monotonic()
    ledger = Ledger(dest)
    config = settings()
    choice, digest, rules = _start(dest, ledger, stage, rules_file, config)
    offset = 0 if stage == "auswahl" else 1024
    rows, detail, release_sha = release(release_path)
    try:
        path, model_sha = snapshot(model_path)
    except FileNotFoundError:
        raise SystemExit("Missing local Llama snapshot. Run python -m dauerfeuer.communities_model "
                         "or pass --model with the verified original snapshot.") from None
    if choice and (choice["inputs"]["model"] != model_sha or choice["inputs"]["release"] != release_sha):
        raise ValueError("Model or release changed since selection")
    model, tokenizer = llama.load_model(path)
    try:
        kat = llama.known_answer(model, tokenizer, detail)
        win = load_window(out, data_root, offset)
        inputs = dict(model=model_sha, release=release_sha, pythia=win.hashes)
        if choice:
            old = choice["inputs"]["pythia"]
            if any(old[k] != win.hashes[k] for k in old.keys() & win.hashes.keys()):
                raise ValueError("Shared Pythia inputs changed")
        ledger.append(f"eingaben_{offset}", **inputs)
        ll, scale = harvest(win, model, tokenizer, rows if not choice else choice["selected"],
                            choice and choice["scale"])
    finally:
        del model
        torch.cuda.empty_cache()
    weights = draws(len(win.raw), REPS, win.bootstrap_seed)
    checks = dict(kat=kat, pythia=win.checks, bridge=check_bridge(win, ll, weights))
    ledger.append(f"pruefungen_{offset}", **checks)
    if offset == 0:
        choice = choose(win, ll, rows, offset)
        ids = {str(m) for r in choice["selected"] for m in r["members"]}
        choice.update(scale={k: scale[k] for k in sorted(ids)}, settings=config,
                      inputs=inputs, offset=0, bootstrap_seed=win.bootstrap_seed)
    log(f"Estimating window {offset} on {len(choice['selected'])} communities")
    analysis = analyze(win, ll, choice, weights, rules)
    if offset == 0:
        write_json(dest / "beispiele.json", analysis.pop("examples"))
        write_json(dest / "auswahl.json", choice)
        digest = sha256_file(dest / "auswahl.json")
    selected = [dict(id=r["id"], gamma=r["gamma"], reasons=r["reasons"], size=len(r["members"]))
                for r in choice["selected"]]
    result = dict(exploratory=True, stage=stage, offset=offset, selection_sha256=digest,
                  candidates=choice["candidates"], selected=selected, checks=checks, analysis=analysis,
                  reps=REPS, bootstrap_seed=win.bootstrap_seed, seconds=time.monotonic() - start)
    report = render(result)
    write_json(dest / "summary.json", result)
    atomic_write_text(dest / "bericht.md", report)
    if offset == 0:
        write_json(dest / "auswahl_summary.json", result)
        atomic_write_text(dest / "auswahl_bericht.md", report)
        files = ("auswahl.json", "beispiele.json", "auswahl_summary.json", "auswahl_bericht.md")
        ledger.append("auswahl", files={name: sha256_file(dest / name) for name in files})
    else:
        ledger.append("bestaetigung", selection=digest, summary=sha256_file(dest / "summary.json"),
                      report=sha256_file(dest / "bericht.md"))
    log(f"Selection SHA-256 {digest}, ledger {ledger.head}")
    return result


def run(out, data_root, release_path, stage, model_path=None, rules_file=None):
    dest = out / "explorativ" / "communities"
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _run(out, data_root, release_path, stage, model_path, rules_file, dest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "data-root", "release"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--stage", choices=("auswahl", "pruefung"), required=True)
    parser.add_argument("--model", type=Path, help="Local original Llama snapshot (default: HF cache)")
    parser.add_argument("--rules", type=Path, help="Defaults to erklaerungen.json in the result directory")
    args = parser.parse_args(argv)
    run(args.out, args.data_root, args.release, args.stage, args.model, args.rules)


if __name__ == "__main__":
    main()
