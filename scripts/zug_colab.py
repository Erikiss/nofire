"""One Colab invocation for the Braille supplement and both controlled A100 grids."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile
import zipfile

import torch

from dauerfeuer.utils import read_json, sha256_file
from dauerfeuer.zug import cpu_result
from dauerfeuer.zug_cpu import pending_trials
from .zug_cache import stage_model
from .zug_drive import discover

RUN = "punkt-und-zug-e2d37d5"
SUB = Path("explorativ/zug")
PC = ("teil1.md", "teil1.png", "teil1_seeds.json", "teil1.json")
PINNED = ("training_inputs.json", "hauptdateien.sha256", "lauf_punkt.json", "lauf_zug.json")
RESULTS = ("bericht.md", "ergebnisse.json")
BENCH = tuple(f"runs/pythia410m_{part}/bench.json" for part in ("punkt", "zug"))


def _copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        name = Path(tmp.name)
    try:
        shutil.copyfile(source, name)
        name.replace(target)
    finally:
        name.unlink(missing_ok=True)


class Storage:
    """Keep locks, temporary downloads and memory-mapped token arrays on local disk."""

    def __init__(self, content, drive):
        self.out = content / "zug-local"
        self.root = self.out / SUB
        self.saved = drive / "MyDrive" / RUN / SUB
        self.saved.mkdir(parents=True, exist_ok=True)
        self.root.mkdir(parents=True, exist_ok=True)
        self.cache = self.root / "hub"
        self.synced = {}
        # Write large checkpoints and complete measurement blocks straight to Drive.
        for name in ("runs", "messung"):
            remote = self.saved / name
            remote.mkdir(exist_ok=True)
            link = self.root / name
            if not link.is_symlink():
                link.symlink_to(remote, target_is_directory=True)
            if link.resolve() != remote.resolve():
                raise ValueError(f"Unerwarteter Speicherort für {name}.")
        seeds = self.saved / "pc"
        for rel in [*PINNED, *(p.relative_to(self.saved) for p in seeds.glob("*.json"))]:
            source, local = self.saved / rel, self.root / rel
            if source.is_file():
                if local.exists() and local.read_bytes() != source.read_bytes():
                    raise ValueError(f"Drive und lokale Datei widersprechen sich bei {rel}.")
                if not local.exists():
                    _copy(source, local)
                self.synced[local] = local.stat().st_mtime_ns

    def restore_braille(self):
        """Keep the finished, verified 70-trial result across Colab runtimes."""
        if not all((self.saved / name).is_file() for name in PC):
            return False
        result = read_json(self.saved / "teil1.json")
        if result.get("pending") or not result.get("source_sha256"):
            return False
        source = cpu_result()
        raw = self.saved / "teil1_seeds.json"
        if (result["source_sha256"] != source["seeds_sha256"] or
                any(result[key] != source[key] for key in ("ledger", "predictions", "decisions")) or
                result["seeds_sha256"] != sha256_file(raw) or pending_trials(read_json(raw))):
            raise ValueError("Die gespeicherten Braille-Ergebnisse stimmen nicht mit der Referenz überein.")
        for name in PC:
            target = self.root / name
            _copy(self.saved / name, target)
            self.synced[target] = target.stat().st_mtime_ns
        return True

    def save(self):
        """Publish only atomically completed files, including partial progress."""
        for name in (*PC, *PINNED, *RESULTS, *(self.root / "pc").glob("*.json")):
            src = self.root / name
            if not src.is_file():
                continue
            stamp = src.stat().st_mtime_ns
            if self.synced.get(src) == stamp:
                continue
            target = self.saved / src.relative_to(self.root)
            if name in PINNED and target.exists() and target.read_bytes() != src.read_bytes():
                raise ValueError(f"Die Eingaben für {name} haben sich geändert.")
            _copy(src, target)
            self.synced[src] = stamp

    def bundle(self, complete=False):
        names = PC + (PINNED + RESULTS + BENCH if complete else ())
        path = self.root / ("punkt-und-zug-alle.zip" if complete else "punkt-und-zug-teil1.zip")
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name in names:
                archive.write(self.root / name, name)
        _copy(path, self.saved / path.name)
        print(f"Gesichert in Drive unter {RUN}/{SUB}/{path.name}", flush=True)


def _run(store, module, *args):
    """Use fresh offline processes, including after HF libraries were imported online."""
    env = dict(os.environ, HF_HUB_OFFLINE="1", HF_HUB_CACHE=str(store.cache),
               HUGGINGFACE_HUB_CACHE=str(store.cache), PYTHONUNBUFFERED="1")
    for name in ("DAUERFEUER_DATA_ROOT", "TRANSFORMERS_CACHE"):
        env.pop(name, None)
    cmd = [sys.executable, "-m", f"dauerfeuer.{module}", *args, "--out", store.out]
    with subprocess.Popen(cmd, env=env) as process:
        try:
            while True:
                try:
                    status = process.wait(timeout=5)
                    break
                except subprocess.TimeoutExpired:
                    store.save()
        except BaseException:
            process.terminate()
            raise
        finally:
            store.save()
    if status:
        raise subprocess.CalledProcessError(status, cmd)


def run(content, drive, gpu, *, allow_pile_download=False):
    if not (drive / "MyDrive").is_dir():
        raise RuntimeError("Google Drive ist nicht eingebunden.")
    store = Storage(content, drive)
    standard = Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser() / "hub"
    existing = Path(os.getenv("HF_HUB_CACHE") or os.getenv("HUGGINGFACE_HUB_CACHE") or standard)
    saved_cache = store.saved / "cache"
    roots = [existing, standard, saved_cache, drive / "MyDrive" / RUN, drive / "MyDrive",
             drive / "Shareddrives", drive / "Shared drives", content]
    skip = [drive, store.saved / "pc", store.saved / "messung", store.saved / "runs", Path.cwd()]
    finished = store.restore_braille()
    if finished:
        print("Teil 1 geprüft. Alle 70 B/K-Läufe werden direkt übernommen.", flush=True)
    else:
        print("Teil 1b startet. Fertige Seeds werden übernommen.", flush=True)
    print("Suche das Hauptraster und den Cache …", flush=True)
    with ThreadPoolExecutor(max_workers=1) as pool:
        search = pool.submit(discover, roots, store.out, store.cache, skip,
                             download_cache=saved_cache if allow_pile_download else None
                             ) if "A100" in gpu.upper() else None
        if not finished:
            _run(store, "zug_cpu", "--complete-on", "cuda")
            result = read_json(store.root / "teil1.json")
            if result["pending"] or sum(result["pc_devices"].values()) != 70:
                raise ValueError("Teil 1b ist unvollständig.")
            store.bundle()
        if search is None:
            raise RuntimeError(f"Teil 1b ist gesichert. Für Pythia statt {gpu} eine A100 wählen und erneut starten.")
        backup, models = search.result()
    print("Die Quelldaten sind geprüft. Pythia-410m wird vorbereitet.", flush=True)
    stage_model(store.cache, [existing, standard, *models])
    _run(store, "zug_training", "prepare-data", "--grid-root", backup)
    # 'both' inventories the 70 inputs, runs missing benchmarks and enforces both controls.
    _run(store, "zug", "--part", "both", "--grid-root", backup)
    store.bundle(complete=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--content", type=Path, default=Path("/content"))
    parser.add_argument("--drive", type=Path, default=Path("/content/drive"))
    parser.add_argument("--allow-pile-download", action="store_true",
                        help="Fetch only the two missing, hash-pinned splits after grid verification")
    opts = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Für den GPU-Lauf in Colab eine A100 wählen.")
    try:
        run(opts.content, opts.drive, torch.cuda.get_device_name(0),
            allow_pile_download=opts.allow_pile_download)
    except FileNotFoundError as exc:
        raise SystemExit(str(exc)) from exc
