"""One-click staging, persistent progress and offline execution of the Pythia size comparison."""

from __future__ import annotations

import argparse
import os
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys

import torch

from dauerfeuer.phasen_report import BUNDLE, FILES
from dauerfeuer.utils import read_json, sha256_file, write_json
from .phasen_cache import RUN, prepare_cache

SUB = Path("explorativ/phasen")


def setup(content, drive):
    if not (drive / "MyDrive").is_dir():
        raise RuntimeError("Google Drive ist nicht eingebunden.")
    saved = drive / "MyDrive" / RUN / SUB
    out = content / RUN / SUB
    out.mkdir(parents=True, exist_ok=True)
    remote = saved / "runs"
    remote.mkdir(parents=True, exist_ok=True)
    link = out / "runs"
    if not link.is_symlink():
        link.symlink_to(remote, target_is_directory=True)
    if link.resolve() != remote.resolve():
        raise RuntimeError("Unerwartetes Ziel für die Trainingsstände.")
    return out, saved


def complete(saved):
    stamp = saved / "fertig.json"
    if not stamp.is_file():
        return False
    files = read_json(stamp)
    if set(files) != {*FILES, BUNDLE} or not all(
            (saved / name).is_file() and sha256_file(saved / name) == digest for name, digest in files.items()):
        raise RuntimeError("Die Prüfsummen der abgeschlossenen Messung stimmen nicht. Bitte die Sicherung prüfen.")
    return True


def status(saved, message):
    write_json(saved / "status.json", {"utc": datetime.now(timezone.utc).isoformat(), "meldung": message})


def worker(out, saved, cache):
    env = dict(os.environ, HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", HF_HUB_CACHE=str(cache),
               HUGGINGFACE_HUB_CACHE=str(cache), PYTHONUNBUFFERED="1")
    for key in ("DAUERFEUER_DATA_ROOT", "TRANSFORMERS_CACHE"):
        env.pop(key, None)
    cmd = [sys.executable, "-m", "dauerfeuer.phasen", "--out", out, "--saved", saved]
    with subprocess.Popen(cmd, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as process:
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                if line.startswith("[") and "] " in line[:16]:
                    status(saved, line.strip())
            if process.wait():
                raise RuntimeError("Messlauf angehalten. Ursache siehe Ausgabe darüber.")
        except BaseException:
            if process.poll() is None:
                process.terminate()
            raise


def run(content, drive):
    out, saved = setup(content, drive)
    if complete(saved):
        print(f"Vollständige Messung in {saved} geprüft. Kein erneutes Training.")
        return
    if not torch.cuda.is_available() or "A100" not in torch.cuda.get_device_name(0).upper():
        raise RuntimeError("Für die Messung eine A100 in Colab wählen und erneut starten.")
    print(f"Laufstand und Ergebnisse in {saved}", flush=True)
    try:
        status(saved, "Prüfe Daten und Modell.")
        cache = out / "hub"
        prepare_cache(cache, drive)
        status(saved, "Eingaben geprüft. Bereite das Training vor.")
        worker(out, saved, cache)
        if not complete(saved):
            raise RuntimeError("Der Abschlussvermerk fehlt.")
        status(saved, "15 von 15 ausgewertet. Ergebnisdateien und ZIP geprüft.")
    except BaseException as exc:
        status(saved, f"Lauf unterbrochen ({type(exc).__name__}). Die Colab-Ausgabe enthält Details.")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--content", type=Path, default=Path("/content"))
    parser.add_argument("--drive", type=Path, default=Path("/content/drive"))
    opts = parser.parse_args()
    run(opts.content, opts.drive)
