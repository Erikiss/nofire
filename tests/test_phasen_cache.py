"""Exercise the Colab cache path offline with tiny stand-ins for all seven files."""

from hashlib import sha256
from pathlib import Path

import huggingface_hub
import pytest
from huggingface_hub import hf_hub_download

from scripts import phasen_cache as phase, zug_cache as pile


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def test_real_pins_agree_with_previous_experiments():
    from dauerfeuer.laesion_scaling import MODELS

    assert [phase.MODEL_REVISION, phase.MODEL_SHA["model.safetensors"]] == MODELS["1.4b"]
    assert phase.MODEL_SHA["tokenizer.json"] == pile.MODEL_SHA["tokenizer.json"]
    assert phase.MODEL_SHA.keys() == set(pile.MODEL_FILES)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    cache, drive, hub = tmp_path / "hub", tmp_path / "drive", tmp_path / "hf"
    (drive / "MyDrive").mkdir(parents=True)
    monkeypatch.setenv("HF_HOME", str(hub.parent / "hf-home"))
    monkeypatch.setenv("HF_HUB_CACHE", str(hub))
    monkeypatch.delenv("TRANSFORMERS_CACHE", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising=False)
    for mapping in (pile.DATA_SHA, phase.MODEL_SHA):
        for name in mapping:
            monkeypatch.setitem(mapping, name, sha256(name.encode()).hexdigest())
    for name in pile.DATA_SIZE:
        monkeypatch.setitem(pile.DATA_SIZE, name, len(name))
    calls = []

    def download(*, repo_id, revision, filename, token, cache_dir, repo_type="model", local_dir=None):
        assert token is False
        if repo_type == "dataset":
            assert (repo_id, revision) == (pile.DATA_ID, pile.DATA_REVISION)
            assert filename in pile.DATA_SHA
        else:
            assert (repo_id, revision) == (phase.MODEL_ID, phase.MODEL_REVISION)
            assert filename in phase.MODEL_SHA
        calls.append(filename)
        return str(put(Path(local_dir or cache_dir) / filename, filename.encode()))

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    return cache, drive, hub, calls


def test_old_drive_and_hub_usable_offline_without_grid(setup):
    cache, drive, hub, calls = setup
    old = drive / "MyDrive" / phase.PREVIOUS
    put(pile.dataset_path(old, "val.jsonl.zst"), b"val.jsonl.zst")
    name = "test.jsonl.zst"
    put(hub / "datasets--monology--pile-uncopyrighted/blobs" / pile.DATA_SHA[name], name.encode())
    for name in phase.MODEL_SHA:
        src = pile.MODEL_SNAPSHOT if name == "tokenizer.json" else phase.MODEL_SNAPSHOT
        put(hub / src / name, name.encode())
    phase.prepare_cache(cache, drive)
    assert not calls
    assert not (drive / "MyDrive" / phase.RUN / "cache").exists()
    # Ask the real Hub library to resolve both snapshots with network access forbidden.
    for mapping, repo, revision, kind in [
        (phase.MODEL_SHA, phase.MODEL_ID, phase.MODEL_REVISION, "model"),
        (pile.DATA_SHA, pile.DATA_ID, pile.DATA_REVISION, "dataset"),
    ]:
        for filename in mapping:
            path = hf_hub_download(repo_id=repo, filename=filename, revision=revision,
                                   cache_dir=cache, repo_type=kind, local_files_only=True)
            assert Path(path).read_bytes() == filename.encode()


def test_missing_or_corrupt_data_resume_and_new_runtime(setup):
    cache, drive, hub, calls = setup
    old = drive / "MyDrive" / phase.PREVIOUS
    bad = put(pile.dataset_path(old, "test.jsonl.zst"), b"X" * len("test.jsonl.zst"))
    put(old / "val.jsonl.zst", b"val.jsonl.zst")
    phase.prepare_cache(cache, drive)
    assert calls == ["test.jsonl.zst", *phase.MODEL_SHA]
    assert bad.read_bytes() == b"X" * len("test.jsonl.zst")
    saved = drive / "MyDrive" / phase.RUN / "cache"
    assert pile.dataset_path(saved, "test.jsonl.zst").read_bytes() == b"test.jsonl.zst"
    calls.clear()
    phase.prepare_cache(cache, drive)
    assert not calls
    phase.prepare_cache(hub, drive)
    assert calls == list(phase.MODEL_SHA)


def test_bad_weight_download_stops_then_repairs_only_missing_file(setup, monkeypatch):
    cache, drive, hub, calls = setup
    download = huggingface_hub.hf_hub_download

    def damaged(**kwargs):
        path = download(**kwargs)
        if kwargs["filename"] == "model.safetensors":
            Path(path).write_bytes(b"broken")
        return path

    with monkeypatch.context() as patch:
        patch.setattr(huggingface_hub, "hf_hub_download", damaged)
        with pytest.raises(ValueError, match="SHA-256.*model.safetensors"):
            phase.prepare_cache(cache, drive)
    assert not (cache / phase.MODEL_SNAPSHOT / "model.safetensors").exists()
    calls.clear()
    phase.prepare_cache(cache, drive)
    assert calls == ["model.safetensors"]


def test_drive_required_before_any_download(tmp_path):
    with pytest.raises(RuntimeError, match="Drive"):
        phase.prepare_cache(tmp_path / "hub", tmp_path / "missing")
