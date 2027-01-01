"""Select the 70 original grid inputs from the pinned December archive."""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
import tarfile
import tempfile

from .paths import RunPaths
from .pool import MANIFEST_FILE
from .session import data_tag
from .utils import atomic_write_text, log, sha256_file
from .zug_training_inputs import core_config

# docs/nachtrag.md, 2026-12-28, "Hauptraster", dauerfeuer_20261228T111042Z.tar.gz.
SIZE = 5_549_234_109
SHA256 = "acb25b863165f2982083722e42975b860015f1a9a8f803fa1c68430bcff0fa34"


def filenames() -> set[str]:
    cfg = core_config()
    grid = RunPaths.make(".", cfg.name)
    arms = (cfg.design.cap, cfg.design.budget, cfg.design.bias, *cfg.design.path.values())
    files = {Path("pools_ohne_training") / data_tag(cfg) / MANIFEST_FILE}
    for seed in cfg.seeds:
        files.update(grid.arm_meta(seed, name) for name in ("A1", "A2"))
        for name in arms:
            files.update((grid.weights(seed, name), grid.eval_json(seed, name), grid.eval_npz(seed, name)))
    return {p.as_posix() for p in files}


def _extract(file, dest: Path) -> dict[str, str]:
    """Copy bytes of exactly the allowlisted regular files into a fresh tree."""
    expected = filenames()
    hashes = {}
    with tarfile.open(fileobj=file, mode="r|gz") as archive:
        for member in archive:
            name = member.name
            if name not in expected:
                continue
            if name in hashes or not member.isreg() or member.issparse():
                raise ValueError(f"Duplicate or non-regular input: {name}")
            path = dest / name
            path.parent.mkdir(parents=True, exist_ok=True)
            digest = sha256()
            with archive.extractfile(member) as src, path.open("xb") as dst:
                while chunk := src.read(1 << 20):
                    digest.update(chunk)
                    dst.write(chunk)
            hashes[name] = digest.hexdigest()
    if expected != set(hashes):
        raise ValueError(f"Missing archive inputs: {sorted(expected - hashes.keys())}")
    return hashes


def unpack(archive: Path, out: Path) -> Path:
    """Validate before parsing, publish only a complete tree, refuse changed inputs."""
    root = Path(out) / "explorativ" / "zug"
    dest = root / "hauptarchiv"
    manifest = root / "hauptdateien.sha256"
    with Path(archive).open("rb") as file:
        if file.seek(0, 2) != SIZE:
            raise ValueError("Wrong grid archive size")
        file.seek(0)
        digest = sha256()
        while chunk := file.read(1 << 20):
            digest.update(chunk)
        if digest.hexdigest() != SHA256:
            raise ValueError("Grid archive SHA-256 differs from docs/nachtrag.md")
        file.seek(0)
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as staging:
            tree = Path(staging) / "grid"
            hashes = _extract(file, tree)
            text = "".join(f"{v}  {k}\n" for k, v in sorted(hashes.items()))
            if manifest.is_symlink() or (manifest.exists() and manifest.read_text() != text):
                raise ValueError("Existing grid inventory differs from the archive")
            if dest.is_symlink():
                raise ValueError("Refusing a symlink as the grid destination")
            if dest.exists():
                for name, expected in hashes.items():
                    path = dest / name
                    if (path.resolve() != dest.resolve() / name or not path.is_file()
                            or sha256_file(path) != expected):
                        raise ValueError(f"Existing file differs from the archive: {name}")
            else:
                tree.replace(dest)
            atomic_write_text(manifest, text)
    log(f"Verified {len(hashes)} inputs. SHA-256 list: {manifest}. --grid-root {dest}")
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    unpack(args.archive, args.out)


if __name__ == "__main__":
    main()
