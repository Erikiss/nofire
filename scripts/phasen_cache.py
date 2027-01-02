"""Stage the two Pile splits and Pythia-1.4B for the offline Colab worker."""

from __future__ import annotations

import os
from pathlib import Path

from . import zug_cache as pile

RUN = "punkt-und-zug-1p4b-v1"
PREVIOUS = Path("punkt-und-zug-e2d37d5/explorativ/zug/cache")
MODEL_ID = "EleutherAI/pythia-1.4b"
MODEL_REVISION = "fedc38a16eea3bd36a96b906d78d11d2ce18ed79"
MODEL_SNAPSHOT = Path("models--EleutherAI--pythia-1.4b/snapshots") / MODEL_REVISION
# SHA-256 of resolve/<revision>/<filename>. The weight hash is the LFS x-linked-etag
# recorded in dauerfeuer.laesion_scaling.MODELS. The tokenizer matches the 410M grid.
MODEL_SHA = {
    "config.json": "6ea552aa42b7437f019ccdd30b7c9b83a32dccb5170ce31b9ddbe94d00f4671c",
    "tokenizer.json": "c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624",
    "tokenizer_config.json": "70e38394e494931c6f773ba41e19460dd4436526b852207367f04341b4066d3f",
    "special_tokens_map.json": "6f50ab5a5a509a1c309d6171f339b196a900dc9c99ad0408ff23bb615fdae7ad",
    "model.safetensors": "ad4388632e922d0c58c23cb315292d516deb70af0573f9c1543ce84158bff59c",
}


def _split(root: Path, cache: Path, name: str) -> bool:
    snapshot = pile.dataset_path(root, name)
    blob = snapshot.parents[2] / "blobs" / pile.DATA_SHA[name]
    return any(pile.stage_dataset(p, cache) for p in (snapshot, blob, root / name))


def _model_file(cache: Path, roots: list[Path], name: str, digest: str) -> None:
    dest = cache / MODEL_SNAPSHOT / name
    if pile._valid(dest, digest):
        return
    for root in roots:
        if root != cache and pile._stage(root / MODEL_SNAPSHOT / name, dest, digest):
            return
        if name == "tokenizer.json" and pile._stage(root / pile.MODEL_SNAPSHOT / name, dest, digest):
            return

    from huggingface_hub import hf_hub_download

    # Keep unfinished Hub downloads across cell restarts on this runtime. Isolate them
    # from invalid snapshots and publish verified bytes by rename on the same disk.
    incoming = cache / ".incoming" / MODEL_REVISION
    print(f"Lade {MODEL_ID} · {name} …", flush=True)
    source = Path(hf_hub_download(repo_id=MODEL_ID, filename=name, revision=MODEL_REVISION,
                                 token=False, local_dir=incoming, cache_dir=incoming / "hub"))
    if not pile._valid(source, digest):
        source.unlink(missing_ok=True)
        raise ValueError(f"Falsche SHA-256 für {MODEL_ID}/{name}. Training angehalten.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    source.replace(dest)


def prepare_cache(cache: Path, drive: Path) -> None:
    """Prepare HF_HUB_CACHE locally. Only newly downloaded data splits are saved to Drive."""
    my_drive = drive / "MyDrive"
    if not my_drive.is_dir():
        raise RuntimeError("Google Drive ist nicht eingebunden.")
    saved = my_drive / RUN / "cache"
    home = Path(os.getenv("HF_HOME", "~/.cache/huggingface")).expanduser()
    local = [Path(os.environ[k]).expanduser() for k in
             ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE") if os.getenv(k)]
    roots = list(dict.fromkeys([cache, my_drive / PREVIOUS, saved, *local, home / "hub",
                                drive.parent / "zug-local/explorativ/zug/hub"]))
    for name in pile.DATA_SHA:
        print(f"Prüfe {name} im Cache …", flush=True)
        if not any(_split(root, cache, name) for root in roots):
            pile.download_split(name, cache, saved)
        else:
            print(f"{name} geprüft und übernommen.", flush=True)
    for name, digest in MODEL_SHA.items():
        _model_file(cache, roots, name, digest)
        print(f"{MODEL_ID} · {name} geprüft.", flush=True)
