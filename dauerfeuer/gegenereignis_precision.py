"""One even Pythia-410m document as a numerical control, outside the odd-row analysis."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from .gegenereignis import Control
from .gegenereignis_cpu import ledger
from .gegenereignis_run import Reader
from .gegenereignis_stats import SEED, offspring
from .gegenereignis_tokens import Vocab, choose, window
from .laesion_scaling import MODELS
from .utils import sha256_file, write_json


def pilot(models, data, dest):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    start = time.monotonic()
    key, doc = "410m", 0
    snapshot = models / key
    revision, digest = MODELS[key]
    if sha256_file(snapshot / "model.safetensors") != digest:
        raise ValueError("Wrong weights")
    record = ledger(dest)
    raw = dest / "raw" / key / "000.npz"
    if not any(r["model"] == key and r["doc"] == doc and r["file_sha256"] == sha256_file(raw)
               for r in record.get("messung")):
        raise ValueError("Missing pilot comparison")
    ids = window(data / "eval_docs.npy")[doc]
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    vocab = Vocab.from_tokenizer(tokenizer)
    choices = list(vocab.targets(ids))
    selected = choose(choices, SEED)
    result = dict(model=key, revision=revision, doc=doc, words=len(selected), source=sha256_file(__file__))
    for dtype in (torch.bfloat16, torch.float32):
        model = AutoModelForCausalLM.from_pretrained(snapshot, torch_dtype=dtype, use_safetensors=True,
                                                     local_files_only=True)
        control = Control(tokenizer, vocab, ids)
        row, _ = Reader(model.eval(), vocab).document(ids, selected, choices, control)
        del model
        if dtype == torch.bfloat16:
            with np.load(raw, allow_pickle=False) as f:
                if row.keys() != set(f.files):
                    raise ValueError("Different statistics on replay")
                result["max_abs_replay"] = max(float(np.max(np.abs(row[k] - f[k]))) for k in row)
        form, text = (np.concatenate([row[f"B/{kind}/native/{label}"][:, 0]
                                     for kind in ("space", "inside")]).mean(0, dtype=float)
                      for label in ("form", "text"))
        result[str(dtype)] = dict(accounts=row["accounts"], phi=form / text, resets=control.resets,
                                  m=offspring(row["C/mass"][None, :, 1:3].sum(-1))[0])
    result["seconds"] = time.monotonic() - start
    write_json(dest / "precision.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    pilot(args.models, args.data_root, args.out)
