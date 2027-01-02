"""Prepare pinned local Hugging Face snapshots for the Punkt und Zug notebook.

Hub access is confined to the model and, when enabled, the two approved Pile splits.
Revisions and file digests are recorded in docs/zug_rueckgabe.md.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory


DATA_SHA = {
    "val.jsonl.zst": "db5e5d1532bf8dc33a6589b50ecba1a8c96f7b4b9cb343d168e603c393007c26",
    "test.jsonl.zst": "a6cafe820e9c350af95b57ec75d35d7c8b479de2eb87caabe6fb6b567e639c3a",
}
# Verified compressed byte counts from configs/pythia410m_core.yaml.
DATA_SIZE = {"val.jsonl.zst": 338_045_152, "test.jsonl.zst": 337_771_483}
DATA_ID = "monology/pile-uncopyrighted"
DATA_REVISION = "3be90335b66f24456a5d6659d9c8d208c0357119"
MODEL_ID = "EleutherAI/pythia-410m"
MODEL_REVISION = "9879c9b5f8bea9051dcb0e68dff21493d67e9d4f"
MODEL_SNAPSHOT = Path("models--EleutherAI--pythia-410m/snapshots") / MODEL_REVISION
MODEL_FILES = ("config.json", "model.safetensors", "tokenizer.json",
               "tokenizer_config.json", "special_tokens_map.json")
MODEL_SHA = {
    "model.safetensors": "3e09001631bb18ec8a6f4522f8e6ab26a53099e69228f9822adc91bfbe27511b",
    "tokenizer.json": "c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624",
}


def dataset_path(cache: Path, name: str) -> Path:
    if name not in DATA_SHA:
        raise ValueError(f"Unexpected dataset file: {name}")
    return cache / "datasets--monology--pile-uncopyrighted/snapshots" / DATA_REVISION / name


def _valid(path: Path, sha: str | None) -> bool:
    if not path.is_file():
        return False
    if sha is None:
        # The three small metadata files have no recorded SHA in the study.
        try:
            return isinstance(json.loads(path.read_text(encoding="utf-8")), dict)
        except ValueError:
            return False
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 << 20):
            digest.update(block)
    return digest.hexdigest() == sha


def _stage(source: Path, dest: Path, sha: str | None) -> bool:
    """Read external storage once and replace only a missing or damaged local file."""
    if not source.is_file():
        return False
    if source == dest or _valid(dest, sha):
        return _valid(source, sha)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=dest.parent, delete=False) as output:
        tmp = Path(output.name)
        try:
            digest = hashlib.sha256()
            with source.open("rb") as stream:
                while block := stream.read(8 << 20):
                    output.write(block)
                    digest.update(block)
            output.close()
            if not (digest.hexdigest() == sha if sha else _valid(tmp, None)):
                return False
            tmp.replace(dest)
            return True
        finally:
            tmp.unlink(missing_ok=True)


def stage_dataset(source: Path, cache: Path) -> bool:
    """Accept one local named split or one SHA-named Hugging Face blob."""
    for name, sha in DATA_SHA.items():
        if source.name in (name, sha):
            if not source.is_file() or source.stat().st_size != DATA_SIZE[name]:
                return False
            return _stage(source, dataset_path(cache, name), sha)
    return False


def download_split(name: str, cache: Path, persistent: Path) -> None:
    """Fetch one missing split, pinning revision, byte count and digest before use."""
    from huggingface_hub import hf_hub_download

    dest = dataset_path(cache, name)
    saved = dataset_path(persistent, name)
    if stage_dataset(dest, cache) or stage_dataset(saved, cache):
        return
    print(f"Lade {name} von der festgelegten Pile-Revision …", flush=True)
    cache.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache) as scratch:
        path = hf_hub_download(repo_id=DATA_ID, repo_type="dataset", revision=DATA_REVISION,
                               filename=name, token=False, cache_dir=scratch)
        if not stage_dataset(Path(path), cache):
            raise ValueError(f"Größe oder SHA-256 von {name} stimmt nicht. Training angehalten.")
    if not stage_dataset(dest, persistent):
        raise ValueError(f"{name} konnte nicht im Drive-Cache gesichert werden.")
    print(f"{name} geprüft und in Drive gesichert.", flush=True)


def stage_model(cache: Path, candidates: list[Path]) -> None:
    """Reuse valid pinned files across local caches. Fetch only missing model files."""
    roots = dict.fromkeys(p for root in candidates for p in (root, root / "hub"))
    for name in MODEL_FILES:
        dest = cache / MODEL_SNAPSHOT / name
        sha = MODEL_SHA.get(name)
        if _valid(dest, sha):
            continue
        found = False
        for root in roots:
            if root == cache:
                continue
            try:
                if _stage(root / MODEL_SNAPSHOT / name, dest, sha):
                    found = True
                    break
            except OSError:
                continue
        if found:
            continue

        from huggingface_hub import hf_hub_download

        # A fresh download location prevents a damaged local blob or snapshot
        # symlink from being returned again. Publish only after verification.
        cache.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=cache) as scratch:
            path = hf_hub_download(repo_id=MODEL_ID, revision=MODEL_REVISION,
                                   filename=name, cache_dir=scratch)
            if not _stage(Path(path), dest, sha):
                raise ValueError(f"Invalid file for {MODEL_ID} at {MODEL_REVISION}: {name}")
