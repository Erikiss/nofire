"""Native CPU benchmark on the V7 documents. Local snapshots, no network."""

from __future__ import annotations

import argparse
import gc
import resource
from pathlib import Path
import time

import numpy as np
import torch

from .communities_io import Ledger
from .gegenereignis_run import Reader
from .gegenereignis_tokens import Vocab, WINDOW_SHA, choose, window
from .laesion_scaling import MODELS
from .utils import atomic_save_npz, sha256_file

KEYS = ("70m", "160m", "410m", "410m-step4000", "410m-step16000", "410m-step64000")
CHECKS = Path(__file__).resolve().parents[1] / "checks" / "gegenereignis"
PLAN = "21dad1e681ddbc495bf96a116301dd0f14d7eb9aeb689d6c555e4fc869fb5e02"


def ledger(dest):
    dest.mkdir(exist_ok=True, parents=True)
    record = Ledger(dest)
    if not record.entries:
        for entry in Ledger(CHECKS).entries[:2]:
            record.append(entry["event"], **entry["data"])
    if ([e["event"] for e in record.entries[:2]] != ["V11", "V12"]
            or (record.entries[2]["previous"] if len(record.entries) > 2 else record.head) != PLAN):
        raise ValueError("Require the committed V11 and V12 before measurement")
    return record


def measure(dest, models, data, limit):
    from transformers import AutoModelForCausalLM, AutoTokenizer, __version__

    record = ledger(dest)
    docs = window(data / "eval_docs.npy")
    vocab = Vocab.from_tokenizer(AutoTokenizer.from_pretrained(models / "410m", local_files_only=True))
    sources = {p.name: sha256_file(p) for p in (Path(__file__).with_name(f"gegenereignis_{s}.py")
                                               for s in ("cpu", "run", "tokens"))}
    record.append("start", documents=limit, sources=sources, window0=WINDOW_SHA, precision="bfloat16",
                  torch=str(torch.__version__), transformers=__version__, threads=torch.get_num_threads(),
                  tokenizer_sha256=sha256_file(models / "410m" / "tokenizer.json"))
    measured = {(row["model"], row["doc"]): row["file_sha256"] for row in record.get("messung")}
    for key in KEYS:
        start = time.monotonic()
        snapshot = models / key
        revision, digest = MODELS[key]
        if sha256_file(snapshot / "model.safetensors") != digest:
            raise ValueError(f"Invalid weights for {key}")
        model = AutoModelForCausalLM.from_pretrained(snapshot, torch_dtype=torch.bfloat16,
                                                     use_safetensors=True, local_files_only=True)
        reader = Reader(model.eval().requires_grad_(False), vocab)
        for index in range(limit):
            path = dest / "raw" / key / f"{index:03d}.npz"
            if path.exists() or (key, index) in measured:
                if measured.get((key, index)) != sha256_file(path):
                    raise ValueError(f"Untracked or altered measurement: {path}")
                continue
            targets = list(vocab.targets(docs[index]))
            result, _ = reader.document(docs[index], choose(targets, 11212 + index), targets)
            atomic_save_npz(path, **result)
            elapsed = time.monotonic() - start
            print(f"{key} doc {index} {elapsed:.1f}s", flush=True)
            record.append("messung", model=key, doc=index, file_sha256=sha256_file(path),
                          revision=revision, weights=digest, config=sha256_file(snapshot / "config.json"),
                          seconds_since_load=round(elapsed, 2),
                          peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        del reader, model
        gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--documents", type=int, choices=range(1, 65), default=64)
    args = parser.parse_args()
    measure(args.out, args.models, args.data_root, args.documents)
