"""Local inputs and a separate ledger for the exploratory emergence study."""

from __future__ import annotations

from pathlib import Path

import torch

from .adapters import freeze
from .communities_io import Ledger
from .entstehung_models import CHECKPOINTS, MODELS
from .gegenereignis_tokens import window
from .utils import sha256_file

CHECKS = Path(__file__).resolve().parents[1] / "checks" / "entstehung"
PLAN = "1ef38694c84223828d59700f20ee71f8cf471d8c507c768fe49a1e29102846ab"
LAYER = 10


def destination(out):
    return Path(out) / "explorativ" / "entstehung"


def ledger(dest):
    dest.mkdir(parents=True, exist_ok=True)
    chain = Ledger(dest)
    if not chain.entries:
        for entry in Ledger(CHECKS).entries[:2]:
            chain.append(entry["event"], **entry["data"])
    if ([r["event"] for r in chain.entries[:2]] != ["V13", "V14"]
            or (chain.entries[2]["previous"] if len(chain.entries) > 2 else chain.head) != PLAN):
        raise ValueError("Missing or modified V13/V14")
    return chain


def documents(root):
    from .config import load_config
    from .entropie import CONFIG
    from .session import data_tag

    path = root / "eval_docs.npy"
    if not path.is_file():
        path = root / data_tag(load_config(CONFIG)) / path.name
    return window(path)


def snapshot(step, models):
    revision, digest = MODELS["410m"] if step == "main" else CHECKPOINTS[step]
    if models is None:
        from huggingface_hub import hf_hub_download

        paths = [Path(hf_hub_download("EleutherAI/pythia-410m", f, revision=revision, local_files_only=True))
                 for f in ("config.json", "model.safetensors")]
        if paths[0].parent != paths[1].parent:
            raise ValueError("Inconsistent local snapshot")
        folder = paths[0].parent
    else:
        folder = models / str(step)
    if sha256_file(folder / "model.safetensors") != digest:
        raise ValueError(f"Unexpected Pythia-410m weights at {step}")
    return folder, dict(revision=revision, weights=digest, config=sha256_file(folder / "config.json"))


def load(folder, device="cpu"):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(folder, torch_dtype=torch.float32, local_files_only=True,
                                                 use_safetensors=True, attn_implementation="sdpa")
    if (model.config.model_type != "gpt_neox" or not model.config.use_parallel_residual
            or len(model.gpt_neox.layers) != 24 or model.config.num_attention_heads != 16):
        raise ValueError("Expected Pythia-410m")
    return freeze(model).to(device)
