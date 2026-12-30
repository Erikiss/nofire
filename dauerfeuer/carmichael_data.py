"""Rebuild the hash-locked Gegenereignis window and its byte-identical word pairs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from .config import load_config
from .entropie import CONFIG
from .gegenereignis_audit import SEED
from .gegenereignis_run import Reader
from .gegenereignis_tokens import Vocab, best, branches, choose, window
from .laesion_scaling import HEADS, MODELS
from .utils import read_json, sha256_file

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "carmichael"
CHECKS = ROOT / "checks" / "gegenereignis"
TEST_SHA = "a6cafe820e9c350af95b57ec75d35d7c8b479de2eb87caabe6fb6b567e639c3a"


def _file(repo, revision, filename, digest, folder=CACHE, repo_type="model"):
    from huggingface_hub import hf_hub_download

    path = folder / filename
    if not path.is_file():
        hf_hub_download(repo, filename, revision=revision, local_dir=folder, repo_type=repo_type)
    if sha256_file(path) != digest:
        raise ValueError(f"Unexpected contents of {path}")
    return path


def _tokenizer():
    from transformers import PreTrainedTokenizerFast

    cfg = load_config(CONFIG).model
    path = _file(cfg.name, cfg.revision, "tokenizer.json", read_json(CHECKS / "tokenizer.json")["pythia_sha256"])
    return PreTrainedTokenizerFast(tokenizer_file=str(path))


def _build(path):
    """Only test.jsonl.zst is needed. Both train duplicates among its first 1,385
    records are too short to qualify (configs/pythia410m_core.yaml)."""
    import zstandard

    cfg = load_config(CONFIG).data
    tokenizer = _tokenizer()
    rows = []
    source = _file(cfg.dataset, cfg.revision, cfg.eval_files[0], TEST_SHA, repo_type="dataset")
    with zstandard.open(source, "rt", encoding="utf-8") as f:
        for line in f:
            ids = tokenizer.encode(json.loads(line)[cfg.text_column], add_special_tokens=False)
            if len(ids) >= cfg.eval_min_tokens:
                rows.append(ids[:cfg.eval_min_tokens])
            if len(rows) == cfg.eval_docs:
                break
    np.save(path, np.array(rows, dtype=np.int32))


def documents():
    """All 200 V7 windows. Gegenereignis CPU read docs[:64]."""
    path = CACHE / "eval_docs.npy"
    if not path.is_file():
        _build(path)
    if sha256_file(path) != read_json(HEADS)["pool_sha256"]["eval_docs"]:
        raise ValueError("Unexpected V7 pool")
    return window(path)


@torch.no_grad()
def _cuts(size, docs, vocab):
    """Select the original cuts with the non-deduped model used in V11/V12."""
    from transformers import AutoModelForCausalLM

    revision, digest = MODELS[size]
    folder = CACHE / size
    with (CHECKS / "ledger.jsonl").open() as f:
        hashes = next(r["data"] for r in map(json.loads, f) if r["data"].get("model") == size)
    if (hashes["revision"], hashes["weights"]) != (revision, digest):
        raise ValueError("Different Gegenereignis model")
    for filename, expected in (("config.json", hashes["config"]), ("model.safetensors", digest)):
        _file(f"EleutherAI/pythia-{size}", revision, filename, expected, folder)
    model = AutoModelForCausalLM.from_pretrained(folder, torch_dtype=torch.bfloat16, use_safetensors=True,
                                                 local_files_only=True)
    reader = Reader(model.eval().requires_grad_(False), vocab)
    rows = []
    with np.load(CHECKS / f"{size}.npz") as ref:
        accounts = ref["accounts"]
    for index, row in enumerate(docs):
        ids = row.tolist()
        targets = choose(list(vocab.targets(ids)), SEED + index)
        p, z = vocab.book(ids)
        clean, *_ = reader.forward([(0, ids, range(len(ids)))])
        mass, logits = reader.book(clean[0, :-1], ids[1:], p[1:], z[1:], [t.start - 1 for t in targets])
        if not np.array_equal(mass.astype(float).mean(0), accounts[index]):
            raise ValueError(f"Canonical Gegenereignis accounts differ at {size} document {index}")
        rows.append([t.cuts.index(best(t.cuts, logits[t.start - 1])) for t in targets])
    return rows


def phantoms(size, docs, *, verify=False):
    """Alternate original / phantom paths, with aligned word ends and 16 following rows.
    Skip documents without a chosen site. No semantic replacement words.
    """
    if size not in ("70m", "160m") or not np.array_equal(docs, documents()[:64]):
        raise ValueError("Expected Gegenereignis model size and documents 0–63")
    vocab = Vocab.from_tokenizer(_tokenizer())
    # Indices into t.cuts, one row per document. Saved for exact replay even on
    # machines with different bfloat16 kernels. No corpus text in the archive.
    cuts = read_json(CHECKS.parent / "carmichael" / f"{size}_cuts.json")
    if verify and _cuts(size, docs, vocab) != cuts:
        raise ValueError("Different split choices")
    with np.load(CHECKS / f"{size}.npz") as ref:
        counts = {k: ref[f"B/{k}/native/count"] for k in ("inside", "space", "recut")}
    for index, (row, choices) in enumerate(zip(docs, cuts, strict=True)):
        ids = row.tolist()
        targets = choose(list(vocab.targets(ids)), SEED + index)
        for kind, expected in counts.items():
            if sum(t.kind == kind for t in targets) != expected[index]:
                raise ValueError(f"Wrong {kind} count at document {index}")
        paths = []
        for t, j in zip(targets, choices, strict=True):
            whole = tuple(ids[t.start:t.start + t.width])
            split = t.cuts[j]
            if whole == split or vocab.raw(whole) != vocab.raw(split):
                raise ValueError("Invalid phantom")
            paths.extend(branches(ids, t, (whole, split)))
        if paths:
            yield index, paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-cuts", action="store_true",
                        help="Recompute original BF16 logits and compare all canonical accounts and split indices")
    args = parser.parse_args()
    docs = documents()[:64]
    for size in ("70m", "160m"):
        start = monotonic()
        pairs = sum(len(paths) // 2 for _, paths in phantoms(size, docs, verify=args.verify_cuts))
        print(size, pairs, "pairs", round(monotonic() - start, 2), "s")
