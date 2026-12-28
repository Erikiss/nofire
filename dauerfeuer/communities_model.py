"""Check a local Llama snapshot against immutable, original Hugging Face metadata."""

from __future__ import annotations

import hashlib
from pathlib import Path

from .communities_llama import MODEL_ID
from .utils import sha256_file

# HF /api/models/{MODEL_ID}/revision/{REVISION}?blobs=true, siblings.
# Revision is an assumption: neuron-communities 31b1720 specifies only MODEL_ID.
REVISION = "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b"
WEIGHTS = {
    "model-00001-of-00004.safetensors": (4976698672, "f8b9704ab09cdeb097aa4a0a24bca96f906eec36bad63ab495bc21475058601b"),
    "model-00002-of-00004.safetensors": (4999802720, "c28b25e7541751056ee126627e007f8d4288319733285e9f7b17b9ff6eb313f0"),
    "model-00003-of-00004.safetensors": (4915916176, "d8e9504dd4e4a146d484c52a97584ec14dac92237c46b064934af67a85e7d383"),
    "model-00004-of-00004.safetensors": (1168138808, "e4486f35c040f683f7d790354f66c169c109eb9fa0954a4a35d7c458a108405d"),
}
METADATA = {
    "config.json": (826, "cccf055d6f8f210387a248c91dc40e0c7a4bafab"),
    "generation_config.json": (185, "fc9506438b7b55383dc04c0816561442324846c3"),
    "model.safetensors.index.json": (23950, "0fd8120f1c6acddc268ebc2583058efaf699a771"),
    "special_tokens_map.json": (73, "d8cd5076496dbe4be2320312abc10adc43097b81"),
    "tokenizer.json": (9085658, "f916e71031fa08f3c6ef1680a590c15b52d3cdd9"),
    "tokenizer_config.json": (50500, "cb9ec25536e44d86778b10509d3e5bdca459a5cf"),
}


def snapshot(path: Path | None) -> tuple[Path, dict[str, str]]:
    """Resolve locally and hash before passing a directory to either auto loader."""
    expected = {**METADATA, **WEIGHTS}
    if path is None:
        from huggingface_hub import snapshot_download

        path = Path(snapshot_download(repo_id=MODEL_ID, revision=REVISION,
                                      allow_patterns=list(expected), local_files_only=True))
    root = Path(path).expanduser().resolve(strict=True)
    # Refuse alternate single-file weights, adapters, custom code and tokenizer overrides.
    unused = {".cache", ".gitattributes", ".git", "LICENSE", "README.md", "USE_POLICY.md", "original"}
    extra = {p.name for p in root.iterdir()} - expected.keys() - unused
    if extra:
        raise ValueError(f"Unexpected files in Llama snapshot: {sorted(extra)}")
    for name, (size, _) in expected.items():
        file = root / name
        if not file.is_file() or file.stat().st_size != size:
            raise ValueError(f"Missing or wrong size: {name}")
    hashes = {}
    for name, (size, reference) in expected.items():
        file = root / name
        if name in METADATA:
            data = file.read_bytes()
            blob = f"blob {size}\0".encode("ascii") + data
            actual = hashlib.sha1(blob, usedforsecurity=False).hexdigest()
            hashes[name] = hashlib.sha256(data).hexdigest()
        else:
            hashes[name] = actual = sha256_file(file)
        if actual != reference:
            raise ValueError(f"Unexpected Llama file digest: {name}")
    return root, hashes


def prepare():
    """Separate setup step. Check access to an actual gated shard before downloading."""
    import huggingface_hub as hub

    origin = "https://huggingface.co"
    shard = next(iter(WEIGHTS))
    url = hub.hf_hub_url(MODEL_ID, shard, revision=REVISION, endpoint=origin)
    try:
        # True requires the saved login. Never request, interpolate or print a secret.
        info = hub.get_hf_file_metadata(url, token=True)
    except Exception:
        raise SystemExit(f"Cannot verify access to {MODEL_ID}. Check the stored Hugging Face "
                         "login, model approval, read permission and network connection.") from None
    if info.commit_hash != REVISION or info.size != WEIGHTS[shard][0]:
        raise SystemExit("Unexpected model revision or weight size. No download started.")
    try:
        path = hub.snapshot_download(repo_id=MODEL_ID, revision=REVISION, endpoint=origin,
                                     token=True, allow_patterns=[*WEIGHTS, *METADATA])
    except Exception:
        raise SystemExit("Llama download failed. Check access, connection and available space.") from None
    snapshot(Path(path))


if __name__ == "__main__":
    import argparse

    argparse.ArgumentParser(description=prepare.__doc__).parse_args()
    prepare()
    print("Original Llama snapshot verified in the local Hugging Face cache.")
