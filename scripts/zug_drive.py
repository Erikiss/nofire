"""Locate the original grid and Pile sources on a mounted Drive. Read-only search."""

from __future__ import annotations

import heapq
import os
from pathlib import Path
import shutil
import tempfile

from safetensors import SafetensorError

from dauerfeuer import zug_archive
from dauerfeuer.utils import read_json, sha256_file
from dauerfeuer.zug_training_inputs import HEADS, core_config, _check_seed
from dauerfeuer.paths import RunPaths
from . import zug_cache

ARCHIVE = "dauerfeuer_20261228T111042Z.tar.gz"
PRIORITY = ("dauerfeuer", "sicherung", "df_out", "haupt", "huggingface", "hub", "hf_", "cache",
            "pile", "monology", "nofire", "snapshot", "blobs", "pythia", "zug")


def _folders(roots, exclude, issues):
    """Prefer likely paths. Keep scanning past unreadable subtrees without listing private names."""
    todo = []
    seen = set()
    excluded = {p.resolve() for p in exclude}
    allowed = []
    for root in roots:
        try:
            allowed.append(root.resolve())
            if root.name == "MyDrive":
                allowed.append((root.parent / ".shortcut-targets-by-id").resolve())
        except (OSError, RuntimeError):
            issues.append("Suchort nicht lesbar")

    def add(path, depth):
        priority = 0 if any(k in path.name.lower() for k in PRIORITY) else 1
        heapq.heappush(todo, (priority, depth, path))

    for root in roots:
        try:
            if root.is_dir():
                add(root, 0)
        except OSError:
            issues.append("Suchort nicht lesbar")
    while todo:
        _, depth, path = heapq.heappop(todo)
        try:
            real = path.resolve()
            if real in seen or real in excluded:
                continue
            seen.add(real)
            with os.scandir(path) as entries:
                names = set()
                for item in entries:
                    if item.name in {".git", ".Trash", ".ipynb_checkpoints", "__pycache__"}:
                        continue
                    try:
                        if item.is_symlink():
                            # Drive shortcuts and HF snapshot links may point into sibling trees.
                            target = Path(item.path).resolve()
                            if not any(target.is_relative_to(base) for base in allowed):
                                continue
                        names.add(item.name)
                        if item.is_dir():
                            add(Path(item.path), depth + 1)
                    except (OSError, RuntimeError):
                        issues.append("Verknüpfung nicht lesbar")
            yield path, names
        except (OSError, RuntimeError):
            issues.append("Ordner nicht lesbar")


def _is_grid(folder):
    """Reject partial output trees and mismatched recipes before choosing an unpacked grid."""
    names = zug_archive.filenames()
    manifest = next(name for name in names if name.endswith("/manifest.json"))
    if not (folder / manifest).is_file():
        names.remove(manifest)
        manifest = manifest.replace("pools_ohne_training/", "data/", 1)
        names.add(manifest)
    if not all((folder / name).is_file() for name in names):
        return False
    original = read_json(folder / manifest)
    if original["content_sha256"] != read_json(HEADS)["pool_sha256"]:
        return False
    cfg = core_config()
    for seed in cfg.seeds:
        _check_seed(RunPaths.make(folder, cfg.name), cfg, seed, original)
    return True


def _archive(source, out):
    # The verifier reads the entire archive twice. Only cross the Drive mount once.
    with tempfile.TemporaryDirectory(dir=out / "explorativ/zug") as tmp:
        local = Path(tmp) / ARCHIVE
        shutil.copyfile(source, local)
        return zug_archive.unpack(local, out)


def discover(roots, out, cache, exclude=(), *, download_cache=None):
    """Stage verified data locally and return the grid root and candidate model caches."""
    root = out / "explorativ/zug"
    root.mkdir(parents=True, exist_ok=True)
    missing = {name for name, sha in zug_cache.DATA_SHA.items()
               if not (zug_cache.dataset_path(cache, name).is_file()
                       and sha256_file(zug_cache.dataset_path(cache, name)) == sha)}
    models, issues = [], []
    grid = None
    folders = [root / "hauptarchiv", *roots]
    # Explicitly probe our own archive on resume even though the output tree is excluded.
    for folder, names in _folders(folders, [*exclude, out, root], issues):
        if "models--EleutherAI--pythia-410m" in names:
            models.append(folder)
        for name in sorted(missing):
            for filename in (name, zug_cache.DATA_SHA[name]):
                if filename not in names:
                    continue
                try:
                    if zug_cache.stage_dataset(folder / filename, cache):
                        missing.remove(name)
                        print(f"{name} geprüft.", flush=True)
                        break
                    issues.append(f"{name} mit falscher Prüfsumme")
                except OSError:
                    issues.append(f"{name} nicht lesbar")
        if grid is None and "runs" in names and names.intersection({"pools_ohne_training", "data"}):
            try:
                if _is_grid(folder):
                    grid = folder
                    print("Vollständiges entpacktes Hauptraster gefunden.", flush=True)
            except (ValueError, OSError, KeyError, TypeError, SafetensorError):
                issues.append("Entpacktes Hauptraster nicht verwendbar")
        if grid is None:
            archives = (n for n in names if n.lower().endswith((".tar.gz", ".tgz")))
            for name in sorted(archives, key=lambda n: (n != ARCHIVE, n)):
                path = folder / name
                try:
                    if path.stat().st_size != zug_archive.SIZE:
                        if name == ARCHIVE:
                            issues.append("Archiv mit falscher Größe")
                        continue
                    print("Prüfe das Hauptraster-Archiv …", flush=True)
                    grid = _archive(path, out)
                    break
                except (ValueError, OSError):
                    issues.append("Archiv nicht lesbar oder Prüfsumme falsch")
        if grid is not None and not missing:
            return grid, models
    if download_cache is not None:
        if grid is not None:
            for name in sorted(missing):
                zug_cache.download_split(name, cache, download_cache)
            return grid, models
        # The two splits can be recovered. Only the original grid needs the user.
        missing.clear()
    absent = ([f"{ARCHIVE} oder das vollständige entpackte Hauptraster"] if grid is None else [])
    absent.extend(sorted(missing))
    hint = f" Hinweise zur Suche — {', '.join(sorted(set(issues)))}." if issues else ""
    raise FileNotFoundError("Für Pythia fehlen geprüfte Eingaben — " + ", ".join(absent) + "." + hint +
                            " Bitte die fehlenden Dateien in Meine Ablage verfügbar machen und erneut starten. "
                            "Fertige Braille-Läufe bleiben erhalten.")
