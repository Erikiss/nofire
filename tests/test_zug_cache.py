"""Offline checks of Colab cache reuse with small fabricated files."""

import hashlib
from pathlib import Path

import huggingface_hub
import pytest

from scripts import zug_cache as cache


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


@pytest.fixture(autouse=True)
def no_download(monkeypatch):
    def blocked(**kwargs):
        pytest.fail(f"Unexpected Hub request: {kwargs}")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", blocked)


def test_separate_named_split_blob_and_local_reuse(tmp_path, monkeypatch):
    hub = tmp_path / "local"
    for idx, name in enumerate(cache.DATA_SHA):
        payload = f"split {idx}".encode()
        digest = sha(payload)
        monkeypatch.setitem(cache.DATA_SHA, name, digest)
        monkeypatch.setitem(cache.DATA_SIZE, name, len(payload))
        dest = cache.dataset_path(hub, name)
        assert dest == (hub / "datasets--monology--pile-uncopyrighted/snapshots"
                        / "3be90335b66f24456a5d6659d9c8d208c0357119" / name)
        source = (tmp_path / "drive" / name if idx == 0 else hub / digest)
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(payload)
        assert cache.stage_dataset(source, hub)
        assert dest.read_bytes() == payload
        original = dest.stat().st_ino
        assert cache.stage_dataset(dest, hub)
        assert cache.stage_dataset(source, hub)
        assert dest.stat().st_ino == original
        source.write_bytes(b"X" * len(payload))
        assert not cache.stage_dataset(source, hub)
        assert dest.read_bytes() == payload


def test_corrupt_snapshot_symlink_does_not_change_source(tmp_path, monkeypatch):
    hub = tmp_path / "hub"
    source = tmp_path / "val.jsonl.zst"
    monkeypatch.setitem(cache.DATA_SHA, source.name, sha(b"good"))
    monkeypatch.setitem(cache.DATA_SIZE, source.name, 4)
    dest = cache.dataset_path(hub, source.name)
    dest.parent.mkdir(parents=True)
    external = tmp_path / "old"
    external.write_bytes(b"old")
    dest.symlink_to(external)
    source.write_bytes(b"incomplete")
    assert not cache.stage_dataset(source, hub)
    source.write_bytes(b"junk")
    assert not cache.stage_dataset(source, hub)
    assert dest.is_symlink() and dest.read_bytes() == b"old"
    assert list(dest.parent.iterdir()) == [dest]
    source.write_bytes(b"good")
    assert cache.stage_dataset(source, hub)
    assert not dest.is_symlink()
    assert external.read_bytes() == b"old"
    assert dest.read_bytes() == source.read_bytes() == b"good"
    assert not cache.stage_dataset(tmp_path / "train.jsonl.zst", hub)
    assert not cache.stage_dataset(tmp_path / "test.jsonl.zst", hub)
    with pytest.raises(ValueError):
        cache.dataset_path(hub, "../secret")


@pytest.fixture
def files(monkeypatch):
    files = {name: b"{}" for name in cache.MODEL_FILES}
    for name in cache.MODEL_SHA:
        files[name] = name.encode()
        monkeypatch.setitem(cache.MODEL_SHA, name, sha(files[name]))
    return files


def test_reuse_pinned_model_across_caches(tmp_path, files):
    local = tmp_path / "local"
    roots = [tmp_path / "drive", tmp_path / "second" / "hub"]
    for i, (name, payload) in enumerate(files.items()):
        path = roots[i % 2] / cache.MODEL_SNAPSHOT / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    cache.stage_model(local, [local, roots[0], roots[1].parent])
    cache.stage_model(local, [])
    for name, expected in files.items():
        assert (local / cache.MODEL_SNAPSHOT / name).read_bytes() == expected


def test_only_pinned_model_downloads_and_corruption_repair(tmp_path, files, monkeypatch):
    calls = []

    def download(*, repo_id, revision, filename, cache_dir):
        assert repo_id == "EleutherAI/pythia-410m"
        assert revision == "9879c9b5f8bea9051dcb0e68dff21493d67e9d4f"
        calls.append(filename)
        path = Path(cache_dir) / filename
        path.write_bytes(files[filename])
        return str(path)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    cache.stage_model(tmp_path, [])
    assert calls == list(cache.MODEL_FILES)
    for name in ("config.json", "tokenizer.json", "model.safetensors"):
        path = tmp_path / cache.MODEL_SNAPSHOT / name
        path.write_bytes(b"bad")
        calls.clear()
        cache.stage_model(tmp_path, [tmp_path])
        assert calls == [name]
        assert path.read_bytes() == files[name]
    path.unlink()
    files[name] = b"damaged download"
    with pytest.raises(ValueError, match="model.safetensors"):
        cache.stage_model(tmp_path, [])
    assert not path.exists()
