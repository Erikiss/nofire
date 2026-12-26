"""Generate the thin Colab notebooks in ``notebooks/`` (run from the repository root).

Each notebook only clones the repository, installs it and calls one resumable
``dauerfeuer`` command; everything that matters lives in the package and the configs.
``python scripts/build_notebooks.py --check`` fails if the checked-in notebooks differ.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

REPO = "Erikiss/dauegoodfire"
DEFAULT_REF = "claude/cool-thompson-krzd5p"
NOTEBOOK_DIR = Path(__file__).resolve().parent.parent / "notebooks"

PARAMS = '''# @title Einstellungen { display-mode: "form" }
# OUT ist der Ordner für Ergebnisse und Zwischenstände. Er wird nicht geraten: bitte eintragen.
# Auf Colab z. B. ein Ordner im eingehängten Drive. Derselbe OUT in allen Notebooks.
OUT = ""  # @param {type:"string"}
MOUNT_DRIVE = True  # @param {type:"boolean"}
REF = "%(ref)s"  # @param {type:"string"}
DATA_ROOT = "/content/dauerfeuer_data"  # @param {type:"string"}
%(extra)s'''

SETUP = '''# @title Repo holen und installieren
import os, subprocess, sys

if not OUT:
    raise SystemExit("Bitte oben OUT setzen (Ordner für Ergebnisse, z. B. im eingehängten Drive).")
try:
    from google.colab import drive, userdata  # nur auf Colab vorhanden
    ON_COLAB = True
except ImportError:
    ON_COLAB = False
if ON_COLAB and MOUNT_DRIVE:
    drive.mount("/content/drive")
os.makedirs(OUT, exist_ok=True)
os.makedirs(DATA_ROOT, exist_ok=True)

REPO_DIR = "/content/%(name)s" if ON_COLAB else os.path.abspath("%(name)s")
if not os.path.isdir(os.path.join(REPO_DIR, ".git")):
    url = "https://github.com/%(repo)s.git"
    ok = subprocess.run(["git", "clone", "--quiet", url, REPO_DIR]).returncode == 0
    if not ok and ON_COLAB:
        # privates Repo: Token als Colab-Secret GITHUB_TOKEN hinterlegen (Schlüssel-Symbol links)
        try:
            token = userdata.get("GITHUB_TOKEN")
        except Exception:
            token = None
        if token:
            ok = subprocess.run(["git", "clone", "--quiet", url.replace("https://", f"https://{token}@"),
                                 REPO_DIR]).returncode == 0
    if not ok:
        raise SystemExit("Klonen fehlgeschlagen. Das Repo ist privat: ein GitHub-Token mit Lesezugriff als "
                         "Colab-Secret GITHUB_TOKEN hinterlegen und für dieses Notebook freigeben.")
subprocess.run(["git", "-C", REPO_DIR, "fetch", "--quiet", "origin", REF], check=True)
subprocess.run(["git", "-C", REPO_DIR, "checkout", "--quiet", "FETCH_HEAD"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "-e", REPO_DIR], check=True)
os.chdir(REPO_DIR)
print("Code-Stand:", subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                     capture_output=True, text=True)
print("GPU:", gpu.stdout.strip() if gpu.returncode == 0 else "keine")
'''

PREREG_GUARD = '''# @title Präregistrierung prüfen
# Das Hauptraster läuft nur, wenn die Präregistrierung festgeschrieben, unverändert und gelesen ist.
import hashlib, pathlib

hash_file = pathlib.Path("docs/praeregistrierung.sha256")
if not hash_file.exists():
    raise SystemExit(f"{hash_file} fehlt: Die Präregistrierung ist in diesem Code-Stand (REF) nicht festgeschrieben. "
                     "Das Hauptraster startet erst von einem Stand, der ihren Hash enthält.")
recorded = hash_file.read_text().split()[0]
actual = hashlib.sha256(pathlib.Path("docs/praeregistrierung.md").read_bytes()).hexdigest()
print("SHA-256 der Präregistrierung:", actual)
if actual != recorded:
    raise SystemExit("Die Präregistrierung weicht vom festgehaltenen Hash ab.")
if not PRAEREGISTRIERUNG_GELESEN:
    raise SystemExit("Bitte oben PRAEREGISTRIERUNG_GELESEN setzen, sobald du sie gelesen und freigegeben hast.")
'''

SHOW_REPORT = '''# @title Bericht anzeigen
import glob, json, os
from IPython.display import Image, Markdown, display

run_dir = os.path.join(OUT, "runs", "%(experiment)s", "report")
display(Markdown(open(os.path.join(run_dir, "bericht.md"), encoding="utf-8").read()))
for png in sorted(glob.glob(os.path.join(run_dir, "figures", "*.png"))):
    display(Image(png))
'''

SHOW_CHOICE = '''# @title Wahl des Piloten anzeigen
import json, os
from dauerfeuer.pilot import format_table

choice = json.load(open(os.path.join(OUT, "runs", "%(experiment)s", "pilot_choice.json"), encoding="utf-8"))
print(format_table(choice))
'''

PILOT_GUARD = '''# @title Wahl des Piloten prüfen
# Trainiert wird mit der Wahl des Piloten von %(experiment)s (%(notebook)s). Ohne sie startet nichts; hat
# ihr Gate Blocker, nur nach einer Entscheidung darüber (oben PILOT_BLOCKER_AKZEPTIERT setzen).
import json, os
from dauerfeuer.pilot import format_table

path = os.path.join(OUT, "runs", "%(experiment)s", "pilot_choice.json")
if not os.path.exists(path):
    raise SystemExit(f"Keine Wahl des Piloten in {path}: zuerst %(notebook)s laufen lassen.")
choice = json.load(open(path, encoding="utf-8"))
print(format_table(choice))
if not choice["gate"]["clear"] and not PILOT_BLOCKER_AKZEPTIERT:
    raise SystemExit("Das Gate des Piloten hat Blocker (siehe oben). Ohne Entscheidung darüber startet das Training "
                     "nicht; nach der Entscheidung oben PILOT_BLOCKER_AKZEPTIERT setzen.")
ACCEPT = "" if choice["gate"]["clear"] else "--accept-pilot-blockers"
'''

ACCEPT_PARAM = "PILOT_BLOCKER_AKZEPTIERT = False  # @param {type:\"boolean\"}\n"

CALIBRATION_GUARD = '''# @title Kalibrierung prüfen
# Das Hauptraster startet erst, wenn die Kalibrierung (Notebook 02, selber OUT) bestanden ist. Fehlt sie, steht
# sie aus oder ist sie verfehlt, nur nach einer Entscheidung darüber (oben KALIBRIERUNG_AKZEPTIERT setzen);
# dieselbe Prüfung macht das Training selbst (--accept-calibration).
from dauerfeuer.config import load_config
from dauerfeuer.train import calibration_blockers

blockers = calibration_blockers(load_config("%(config)s"), OUT)
print("Kalibrierung:", " ".join(blockers) if blockers else "bestanden")
if blockers and not KALIBRIERUNG_AKZEPTIERT:
    raise SystemExit("Ohne Entscheidung über die Kalibrierung startet das Hauptraster nicht; nach der Entscheidung "
                     "oben KALIBRIERUNG_AKZEPTIERT setzen.")
if blockers:
    ACCEPT = (ACCEPT + " --accept-calibration").strip()
'''

CALIBRATION_PARAM = "KALIBRIERUNG_AKZEPTIERT = False  # @param {type:\"boolean\"}\n"


def run_cell(title: str, *commands: str) -> str:
    lines = [f"# @title {title}"]
    for c in commands:
        lines.append(f'!dauerfeuer {c} --out "$OUT" --data-root "$DATA_ROOT"')
    return "\n".join(lines) + "\n"


def notebook(title: str, intro: str, cells: list[tuple[str, str]], extra_params: str = "") -> nbformat.NotebookNode:
    nb = new_notebook()
    nb.metadata = {"colab": {"provenance": []}, "kernelspec": {"name": "python3", "display_name": "Python 3"},
                   "language_info": {"name": "python"}, "accelerator": "GPU"}
    body = [new_markdown_cell(f"# {title}\n\n{intro}"),
            new_code_cell(PARAMS % {"ref": DEFAULT_REF, "extra": extra_params}),
            new_code_cell(SETUP % {"name": REPO.split("/")[1], "repo": REPO})]
    for kind, text in cells:
        body.append(new_markdown_cell(text) if kind == "md" else new_code_cell(text))
    nb.cells = body
    for i, cell in enumerate(nb.cells):  # stable ids keep the generated files byte-identical
        cell["id"] = f"cell-{i:02d}"
        if cell.cell_type == "code":
            cell["metadata"] = {"cellView": "form"} if cell.source.startswith("# @title") else {}
    return nb


RESUME = ("Jede Zelle ist ein wiederaufnehmbarer Befehl: Bricht die Laufzeit ab, dieselbe Zelle noch einmal "
          "starten. Zwischenstände und Ergebnisse liegen in `OUT`, der Token-Pool auf der lokalen Platte "
          "(`DATA_ROOT`, wird bei Bedarf in wenigen Minuten neu gebaut).")

NOTEBOOKS: dict[str, nbformat.NotebookNode] = {}

NOTEBOOKS["00_rauchtest.ipynb"] = notebook(
    "Rauchtest (CPU, pythia-70m)",
    "Läuft die ganze Kette einmal durch: Daten, Pilot, Training aller Arm-Typen, Auswertung, Zerlegung, "
    "Kontrollen, Bericht. Wenige tausend Tokens, keine GPU nötig. Die Zahlen sind inhaltlich wertlos; "
    "geprüft wird, dass jeder Schritt läuft und die Ergebnisdateien entstehen. Der Pilot hat hier nur "
    "4 Schritte pro Arm, sein Gate hat deshalb in der Regel Blocker; die Kette läuft trotzdem "
    "(`--accept-pilot-blockers`).\n\n" + RESUME,
    [("code", run_cell("Token-Pool und Pilot", "prepare-data --config configs/smoke_pythia70m.yaml",
                       "pilot --config configs/smoke_pythia70m.yaml")),
     ("code", run_cell("Ganze Kette", "run-all --config configs/smoke_pythia70m.yaml --accept-pilot-blockers")),
     ("code", run_cell("Was ist da?", "status --config configs/smoke_pythia70m.yaml")),
     ("code", SHOW_REPORT % {"experiment": "smoke_pythia70m"})])

NOTEBOOKS["01_charakterisierung.ipynb"] = notebook(
    "Charakterisierung der nativen Heads (Pythia-410m)",
    "Misst für jeden Head jeder Schicht, wie viel der Varianz seiner zentrierten Attention-Logits allein "
    "der relative Abstand erklärt, und wählt die Schicht nach der vorab festgelegten Regel "
    "(docs/praeregistrierung.md). Kein trainierter Arm. Läuft auf CPU, mit GPU schneller. Die zweite "
    "Zelle ist der billige Stellvertreter über Trainings-Checkpoints (explorativ).\n\n" + RESUME,
    [("code", run_cell("Token-Pool und Charakterisierung",
                       "prepare-data --config configs/pythia410m_characterize.yaml",
                       "characterize --config configs/pythia410m_characterize.yaml")),
     ("code", "# @title Checkpoint-Stellvertreter (explorativ)\n"
              '!dauerfeuer characterize --config configs/pythia410m_characterize.yaml --out "$OUT" '
              '--data-root "$DATA_ROOT" --revisions "$REVISIONS"\n')],
    extra_params='REVISIONS = "step1000,step4000,step16000,step64000,step143000"  # @param {type:"string"}\n')

NOTEBOOKS["02_kalibrierung_qwen.ipynb"] = notebook(
    "Kalibrierung an Qwen3-1.7B, Schicht 12",
    "Arm 1 nach dem Rezept der Quelle auf deren eigenem Vergleichsaufbau, gegen Tabelle 7 "
    "(Next-Token-KL 0,0062, Attention-KL 0,200, Cancellation 1,60×, n80 = 322); docs/praeregistrierung.md, "
    "Abschnitt 10 („Pilot und Kalibrierung“). Zuerst ein eigener Pilot mit den neun Deckel-Armen des "
    "Rasters (Seed 100, 1 220 Schritte), gewählt nach den Regeln 1 und 4; hält der Deckel bei keiner "
    "Einstellung, ist die Kalibrierung verfehlt: der Lauf startet nicht, und `dauerfeuer report --config "
    "configs/qwen3_calibration.yaml` hält das fest. Sonst ein Lauf von Arm 1 mit der gewählten "
    "Einstellung (Seed 0, 100 M Tokens). Braucht eine GPU (A100). Die erste Zelle misst den Durchsatz und "
    "rechnet die GPU-Stunden hoch, bevor der lange Lauf startet.\n\n" + RESUME,
    [("code", run_cell("Token-Pool und Durchsatz", "prepare-data --config configs/qwen3_calibration.yaml",
                       "bench --config configs/qwen3_calibration.yaml")),
     ("code", run_cell("Pilot der Kalibrierung", "pilot --config configs/qwen3_calibration.yaml")),
     ("code", SHOW_CHOICE % {"experiment": "qwen3_calibration"}),
     ("code", run_cell("Kalibrierlauf", "run-all --config configs/qwen3_calibration.yaml")),
     ("code", run_cell("Bericht bauen (hält auch eine verfehlte Kalibrierung fest)",
                       "report --config configs/qwen3_calibration.yaml")),
     ("code", SHOW_REPORT % {"experiment": "qwen3_calibration"})])

NOTEBOOKS["03_pilot_pythia.ipynb"] = notebook(
    "Pilot: Lernrate und Deckel-Koeffizient (Pythia-410m)",
    "Die Quelle nennt weder Lernrate noch Koeffizient der Deckel-Loss. Der Pilot wählt beide nach der "
    "vorab festgelegten Regel (docs/praeregistrierung.md, Abschnitt 10, „Pilot und Kalibrierung“) bei "
    "20 % des Trainingsumfangs, aus der Config des Hauptrasters: Seed 100, zwei Stufen, Erweiterung am "
    "Rand des Rasters, Gate nach den Regeln 5 und 6. Das Ergebnis steht in "
    "`OUT/runs/pythia410m_core/pilot_choice.json`; das Training des Hauptrasters liest es von dort, die "
    "Config-Dateien bleiben unverändert. Die gewählten Werte kommen in den Nachtrag.\n\n" + RESUME,
    [("code", run_cell("Token-Pool und Durchsatz", "prepare-data --config configs/pythia410m_core.yaml",
                       "bench --config configs/pythia410m_core.yaml")),
     ("code", run_cell("Pilot", "pilot --config configs/pythia410m_core.yaml")),
     ("code", SHOW_CHOICE % {"experiment": "pythia410m_core"})])

NOTEBOOKS["04_hauptraster_pythia.ipynb"] = notebook(
    "Hauptraster (Pythia-410m)",
    "Alle Arme für die gewählten Seeds: Training, Auswertung, Zerlegung, Kontrollen, mit Lernrate und "
    "Koeffizient aus dem Piloten (Notebook 03, selber `OUT`). Es startet erst nach bestandener Kalibrierung "
    "(Notebook 02, selber `OUT`), sonst nur nach einer Entscheidung darüber. Ein Seed pro Laufzeit; mehrere Laufzeiten "
    "mit verschiedenen `SEEDS` und demselben `OUT` laufen nebeneinander. Auf einer Maschine mit mehreren "
    "GPUs verteilt `GPUS` die Seeds. Vergleich über Seeds und Bericht entstehen im Notebook "
    "Auswertung.\n\n" + RESUME,
    [("code", PREREG_GUARD),
     ("code", PILOT_GUARD % {"experiment": "pythia410m_core", "notebook": "Notebook 03 (Pilot)"}),
     ("code", CALIBRATION_GUARD % {"config": "configs/pythia410m_core.yaml"}),
     ("code", run_cell("Token-Pool und Durchsatz", "prepare-data --config configs/pythia410m_core.yaml",
                       "bench --config configs/pythia410m_core.yaml")),
     ("code", "# @title Seeds rechnen\n"
              "gpus = f'--gpus {GPUS}' if GPUS else ''\n"
              '!dauerfeuer run-seeds --config configs/pythia410m_core.yaml --out "$OUT" '
              '--data-root "$DATA_ROOT" --seeds "$SEEDS" $gpus $ACCEPT\n'),
     ("code", run_cell("Was ist da?", "status --config configs/pythia410m_core.yaml"))],
    extra_params='SEEDS = "0"  # @param {type:"string"}\nGPUS = ""  # @param {type:"string"}\n'
                 "PRAEREGISTRIERUNG_GELESEN = False  # @param {type:\"boolean\"}\n" + ACCEPT_PARAM
                 + CALIBRATION_PARAM)

NOTEBOOKS["05_auswertung.ipynb"] = notebook(
    "Auswertung (CPU)",
    "Baut Tabellen, Abbildungen und das Urteil nach der Entscheidungsregel aus den Ergebnisdateien. "
    "Der Unterraumvergleich über Seeds lädt das Modell und läuft mit GPU schneller; der Bericht selbst "
    "braucht weder Modell noch GPU.\n\n" + RESUME,
    [("code", run_cell("Unterraumvergleich über Arme und Seeds", "compare --config \"$CONFIG\"")),
     ("code", run_cell("Bericht bauen", "report --config \"$CONFIG\"")),
     ("code", "# @title Bericht anzeigen\n"
              "import glob, os, yaml\nfrom IPython.display import Image, Markdown, display\n\n"
              "experiment = yaml.safe_load(open(CONFIG))['name']\n"
              "run_dir = os.path.join(OUT, 'runs', experiment, 'report')\n"
              "display(Markdown(open(os.path.join(run_dir, 'bericht.md'), encoding='utf-8').read()))\n"
              "for png in sorted(glob.glob(os.path.join(run_dir, 'figures', '*.png'))):\n"
              "    display(Image(png))\n")],
    extra_params='CONFIG = "configs/pythia410m_core.yaml"  # @param {type:"string"}\n')

NOTEBOOKS["06_checkpoints.ipynb"] = notebook(
    "Explorativ: Arm 1 und Arm 2 an Trainings-Checkpoints (Pythia-410m)",
    "Ab wann im Training entsteht Dauerfeuer? Arm 1 und Arm 2 an wenigen Checkpoints, je ein Seed, mit "
    "Lernrate und Koeffizient aus dem Piloten des Hauptrasters (Notebook 03, selber `OUT`). Explorativ, "
    "nicht Teil der Entscheidungsregel.\n\n" + RESUME,
    [("code", PILOT_GUARD % {"experiment": "pythia410m_core", "notebook": "Notebook 03 (Pilot)"}),
     ("code", "# @title Checkpoints rechnen\n"
              "for rev in [r.strip() for r in REVISIONS.split(',') if r.strip()]:\n"
              '    !dauerfeuer run-all --config configs/pythia410m_checkpoints.yaml --revision "$rev" '
              '--out "$OUT" --data-root "$DATA_ROOT" $ACCEPT\n'
              "    if _exit_code != 0:  # a failed checkpoint stops the cell; the ones after it do not run\n"
              '        raise SystemExit(f"Checkpoint {rev}: dauerfeuer ist mit Code {_exit_code} abgebrochen (siehe '
              'oben); die übrigen Checkpoints laufen nicht.")\n')],
    extra_params='REVISIONS = "step4000,step16000,step64000"  # @param {type:"string"}\n' + ACCEPT_PARAM)

NOTEBOOKS["07_qwen_arm2.ipynb"] = notebook(
    "Explorativ: Arm 2 und Deckel 5 % an Qwen3-1.7B",
    "Arm 2 mit dem Budget von Arm 1 der Kalibrierung, dazu der Deckel 5 % und sein Budget-Arm; ein Seed "
    "(docs/praeregistrierung.md, Abschnitt 9, „Explorativ“). Braucht die Kalibrierung (Notebook 02) im "
    "selben `OUT`: die Wahl ihres Piloten und den trainierten Arm 1 von Seed 0. Die Budget-Arme nehmen die "
    "Einstellung des Deckel-Arms, weil der Pilot der Kalibrierung nur diese wählt. Braucht eine GPU "
    "(A100).\n\n" + RESUME,
    [("code", PILOT_GUARD % {"experiment": "qwen3_calibration", "notebook": "Notebook 02 (Kalibrierung)"}),
     ("code", "# @title Arme rechnen\n"
              '!dauerfeuer run-all --config configs/qwen3_arm2.yaml --out "$OUT" --data-root "$DATA_ROOT" $ACCEPT\n'),
     ("code", SHOW_REPORT % {"experiment": "qwen3_arm2"})],
    extra_params=ACCEPT_PARAM)


def colab_url(name: str, ref: str = DEFAULT_REF) -> str:
    return f"https://colab.research.google.com/github/{REPO}/blob/{ref}/notebooks/{name}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="fail if the notebooks on disk are out of date")
    args = ap.parse_args()
    NOTEBOOK_DIR.mkdir(exist_ok=True)
    stale = []
    for name, nb in NOTEBOOKS.items():
        nbformat.validate(nb)
        text = nbformat.writes(nb, version=4) + "\n"
        path = NOTEBOOK_DIR / name
        if args.check:
            if not path.exists() or path.read_text(encoding="utf-8") != text:
                stale.append(name)
        else:
            path.write_text(text, encoding="utf-8")
            print(f"{name}: {colab_url(name)}")
    if stale:
        print("out of date:", ", ".join(stale), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
