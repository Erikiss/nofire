"""Tiny mock snapshot, no model downloads."""

import hashlib
from pathlib import Path

import pytest

from dauerfeuer import communities_model as source


@pytest.fixture
def local(tmp_path, monkeypatch):
    (tmp_path / "weights").write_bytes(b"example")
    (tmp_path / "config.json").write_bytes(b"{}")
    digest = hashlib.sha256(b"example").hexdigest()
    blob = hashlib.sha1(b"blob 2\x00{}", usedforsecurity=False).hexdigest()
    monkeypatch.setattr(source, "WEIGHTS", {"weights": (7, digest)})
    monkeypatch.setattr(source, "METADATA", {"config.json": (2, blob)})
    return tmp_path


def test_snapshot_uses_only_the_pinned_local_revision(local, monkeypatch):
    def cached(*, repo_id, revision, allow_patterns, local_files_only):
        assert repo_id == source.MODEL_ID and revision == source.REVISION
        assert set(allow_patterns) == {"config.json", "weights"}
        assert local_files_only is True
        return str(local)

    monkeypatch.setattr("huggingface_hub.snapshot_download", cached)
    path, hashes = source.snapshot(None)
    assert path == Path(local)
    assert hashes == {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in local.iterdir()}


@pytest.mark.parametrize("file,content", [
    ("weights", b"changed"), ("weights", b""), ("config.json", b"[]"),
    ("model.safetensors", b"example"), ("adapter_config.json", b"{}")
])
def test_snapshot_rejects_overrides_or_changed_files(local, file, content):
    (local / file).write_bytes(content)
    with pytest.raises(ValueError, match=file):
        source.snapshot(local)


def test_prepare_checks_access_before_fetching_only_original_files(local, monkeypatch):
    from types import SimpleNamespace

    events = []

    def check(url, token):
        assert token is True and url.startswith("https://huggingface.co/")
        assert source.REVISION in url
        events.append("access")
        return SimpleNamespace(commit_hash=source.REVISION, size=7)

    def download(**kwargs):
        assert kwargs["token"] is True and kwargs["revision"] == source.REVISION
        assert set(kwargs["allow_patterns"]) == {"config.json", "weights"}
        events.append("download")
        return str(local)

    monkeypatch.setattr("huggingface_hub.get_hf_file_metadata", check)
    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    source.prepare()
    assert events == ["access", "download"]


def test_denied_login_never_downloads_or_echoes_credentials(monkeypatch, capsys):
    def denied(*args, **kwargs):
        raise ValueError("example-secret")

    monkeypatch.setattr("huggingface_hub.get_hf_file_metadata", denied)
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda **kwargs: pytest.fail("download"))
    with pytest.raises(SystemExit, match="Cannot verify access") as exc:
        source.prepare()
    assert "example-secret" not in str(exc.value) + str(capsys.readouterr())
