"""The optional extraction reads a pinned archive, never arbitrary paths."""

from io import BytesIO
import tarfile

import pytest

from dauerfeuer import zug_archive as archive
from dauerfeuer.utils import sha256_file, write_json
from dauerfeuer.zug import inventory


def _fixture(tmp_path, monkeypatch, defect=None):
    path = tmp_path / "test.tar.gz"
    files = sorted(archive.filenames())
    assert len(files) == 70 and sum(name.endswith("weights.safetensors") for name in files) == 21
    if defect == "duplicate":
        files.append(files[0])
    elif defect == "missing":
        files.pop()
    with tarfile.open(path, "w:gz") as tar:
        for name in files + ["runs/unrelated.raw", "../escaped", "/absolute", "runs/../../escaped"]:
            member = tarfile.TarInfo(name)
            if defect == "link" and name == files[0]:
                member.type = tarfile.SYMTYPE
                member.linkname = "../other"
                tar.addfile(member)
            else:
                payload = name.encode()
                member.size = len(payload)
                tar.addfile(member, BytesIO(payload))
    monkeypatch.setattr(archive, "SIZE", path.stat().st_size)
    monkeypatch.setattr(archive, "SHA256", sha256_file(path))
    return path


def test_extract_exact_inputs_and_preserve_earlier_files(tmp_path, monkeypatch):
    source = _fixture(tmp_path, monkeypatch)
    dest = archive.unpack(source, tmp_path)
    assert dest == tmp_path / "explorativ" / "zug" / "hauptarchiv"
    assert {p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file()} == archive.filenames()
    assert not list(tmp_path.rglob("escaped"))
    actual = "".join(f"{sha256_file(dest / name)}  {name}\n" for name in sorted(archive.filenames()))
    assert (dest.parent / "hauptdateien.sha256").read_text() == actual
    training = {p: sha256_file(dest / p) for p in archive.filenames()
                if "manifest.json" in p or "meta.json" in p or "arms/A1/" in p}
    assert len(training) == 10
    write_json(dest.parent / "training_inputs.json", {"grid": training})
    assert inventory(dest.parent, dest).out_root == dest
    archive.unpack(source, tmp_path)
    changed = dest / sorted(archive.filenames())[-1]
    changed.write_text("other")
    with pytest.raises(ValueError, match="differs"):
        archive.unpack(source, tmp_path)
    assert changed.read_text() == "other"


@pytest.mark.parametrize("defect", ["missing", "link", "duplicate", "hash", "size"])
def test_invalid_archives_publish_nothing(tmp_path, monkeypatch, defect):
    source = _fixture(tmp_path, monkeypatch, defect)
    if defect == "hash":
        monkeypatch.setattr(archive, "SHA256", "0" * 64)
    if defect == "size":
        monkeypatch.setattr(archive, "SIZE", 0)
    with pytest.raises(ValueError):
        archive.unpack(source, tmp_path)
    root = tmp_path / "explorativ" / "zug"
    assert not (root / "hauptarchiv").exists()
    assert not (root / "hauptdateien.sha256").exists()
