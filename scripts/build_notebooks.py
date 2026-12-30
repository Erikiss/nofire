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

REPO = "Erikiss/nofire"
DEFAULT_REF = "claude/cool-thompson-krzd5p"
NOTEBOOK_DIR = Path(__file__).resolve().parent.parent / "notebooks"

PARAMS = '''# @title Einstellungen { display-mode: "form" }
# OUT ist der Ordner für Ergebnisse und Zwischenstände. Er wird nicht geraten: bitte als absoluten Pfad eintragen
# (mit / am Anfang, ohne ~). Auf Colab z. B. /content/drive/MyDrive/dauerfeuer im eingehängten Drive, sonst ein
# Ordner auf der Maschine außerhalb des Repos. Derselbe OUT in allen Notebooks.
# DATA_ROOT (Token-Pools) leer lassen: /content/dauerfeuer_data auf Colab, sonst ~/dauerfeuer_data; sonst ein
# absoluter Pfad. MOUNT_DRIVE gilt nur auf Colab.
OUT = ""  # @param {type:"string"}
MOUNT_DRIVE = True  # @param {type:"boolean"}
REF = "%(ref)s"  # @param {type:"string"}
DATA_ROOT = ""  # @param {type:"string"}
%(extra)s'''

# Run by SETUP in a process of its own (the kernel never initialises CUDA): on every GPU PyTorch sees, two
# small computations with known results, (0+1+2+3)*2 = 12 and the sum of A @ A for A = 0..15 as a 4x4
# matrix, sum_k (24 + 4k)(16k + 6) = 144 + 616 + 1216 + 1944 = 3920 (exact in float32 and TF32).
GPU_CHECK = '''import json, torch
info = {"torch": torch.__version__, "cuda": torch.version.cuda, "gpus": []}
for i in range(torch.cuda.device_count() if torch.cuda.is_available() else 0):
    gpu = {"index": i, "name": "?", "capability": "?", "error": None}
    try:
        gpu["name"] = torch.cuda.get_device_name(i)
        gpu["capability"] = ".".join(str(c) for c in torch.cuda.get_device_capability(i))
        a = torch.arange(16, dtype=torch.float32, device=f"cuda:{i}").reshape(4, 4)
        if (torch.arange(4, device=f"cuda:{i}") * 2).sum().item() != 12 or (a @ a).sum().item() != 3920:
            gpu["error"] = "falsches Ergebnis einer kleinen Rechnung"
    except Exception as err:
        gpu["error"] = f"{type(err).__name__}: {err}".strip()
    info["gpus"].append(gpu)
print(json.dumps(info))
'''

SETUP = '''# @title Repo holen und installieren
# Auf Colab liegt das Repo unter /content/%(name)s, sonst unter $DAUERFEUER_REPO_DIR (absoluter Pfad) oder
# ~/%(name)s; ein vorhandener Klon wird auf REF gebracht. Scheitert git ohne Token (etwa weil das Repo privat
# ist), holt die Zelle ein GitHub-Token mit Lesezugriff, auf Colab aus dem Secret GITHUB_TOKEN, sonst aus der
# Umgebungsvariable GITHUB_TOKEN oder per Abfrage. Das Token geht nur an diesen einen git-Aufruf, als HTTP-Header
# in dessen Umgebung (GIT_CONFIG_*), nie in eine Adresse, ein Argument, eine Datei oder eine Ausgabe.
import base64, getpass, json, os, re, shutil, subprocess, sys, sysconfig, urllib.parse

if not OUT:
    raise SystemExit("Bitte oben OUT setzen (Ordner für Ergebnisse; auf Colab z. B. im eingehängten Drive).")
try:
    from google.colab import drive, userdata  # nur auf Colab vorhanden
    ON_COLAB = True
except ImportError:
    ON_COLAB = False
if ON_COLAB and MOUNT_DRIVE:
    drive.mount("/content/drive")
# OUT und DATA_ROOT gelten so, wie sie oben stehen: Die Zellen unten laufen im Repo, und ein neuer Lauf der
# Einstellungen setzt die Werte von oben wieder ein. Ein relativer Pfad oder ~ hieße dann etwas anderes.
for _name, _value in (("OUT", OUT), ("DATA_ROOT", DATA_ROOT)):
    if _value and not os.path.isabs(_value):
        raise SystemExit(f"{_name} = {_value!r} ist kein absoluter Pfad: bitte oben den vollen Pfad eintragen (mit / am "
                         f"Anfang, ~ ausgeschrieben: {os.path.expanduser('~')}).")
if not DATA_ROOT:
    DATA_ROOT = "/content/dauerfeuer_data" if ON_COLAB else os.path.expanduser("~/dauerfeuer_data")
# für jeden Befehl der Ort der Token-Pools, auch wenn ein neuer Lauf der Einstellungen DATA_ROOT wieder leert
# (--data-root "" lässt dauerfeuer und den Launcher dann bei dieser Umgebungsvariable)
os.environ["DAUERFEUER_DATA_ROOT"] = DATA_ROOT
os.makedirs(OUT, exist_ok=True)
os.makedirs(DATA_ROOT, exist_ok=True)
if ON_COLAB:
    REPO_DIR = "/content/%(name)s"
else:
    REPO_DIR = os.path.expanduser(os.environ.get("DAUERFEUER_REPO_DIR") or "~/%(name)s")
    if not os.path.isabs(REPO_DIR):
        raise SystemExit(f"DAUERFEUER_REPO_DIR={REPO_DIR!r} ist kein absoluter Pfad.")
REPO_URL = "https://github.com/%(repo)s.git"
TOKEN_HILFE = ("Ist das Repo privat, braucht git ein GitHub-Token mit Lesezugriff: auf Colab als Secret GITHUB_TOKEN "
               "(Schlüssel-Symbol links, für dieses Notebook freigeben), sonst als Umgebungsvariable GITHUB_TOKEN "
               "oder bei der Abfrage eingeben.")
# Umgebung der Befehle dieser Zelle: ohne das Token, ohne Ablaufprotokolle von git, ohne Passwortabfrage von git
ENV = {k: v for k, v in os.environ.items()
       if k != "GITHUB_TOKEN" and not k.startswith("GIT_TRACE") and k != "GIT_CURL_VERBOSE"}
ENV["GIT_TERMINAL_PROMPT"] = "0"
_token = []  # das Token, höchstens einmal geholt, nur während dieser Zelle


def _github_token():
    if not _token:
        token = None
        if ON_COLAB:
            try:
                token = userdata.get("GITHUB_TOKEN")
            except Exception:  # kein Secret, oder nicht freigegeben
                token = None
        token = token or os.environ.get("GITHUB_TOKEN")
        if not token:
            try:
                token = getpass.getpass("GitHub-Token mit Lesezugriff (Eingabe unsichtbar; leer: abbrechen): ")
            except Exception:  # keine Eingabe möglich
                token = None
        _token.append((token or "").strip())
    return _token[0]


def _git(*args):
    """git ohne Token; scheitert das, noch einmal mit dem Token als Header in der Umgebung dieses Aufrufs."""
    res = subprocess.run(["git", *args], env=ENV, capture_output=True, text=True)
    if res.returncode == 0 or not _github_token():
        return res
    version = re.search(r"(\\d+)\\.(\\d+)", subprocess.run(["git", "--version"], env=ENV, capture_output=True,
                                                         text=True).stdout)
    if version and (int(version.group(1)), int(version.group(2))) < (2, 31):
        raise SystemExit(f"git {version.group(0)} kann das Token nicht ohne Adresse oder Datei übergeben (braucht "
                         "git 2.31 oder neuer). git aktualisieren, oder das Repo selbst klonen und "
                         "DAUERFEUER_REPO_DIR darauf setzen.")
    header = "AUTHORIZATION: basic " + base64.b64encode(f"x-access-token:{_github_token()}".encode()).decode()
    count = ENV.get("GIT_CONFIG_COUNT", "")
    n = int(count) if count.isdigit() else 0  # nach den Einträgen, die die Umgebung schon setzt
    env = dict(ENV, GIT_CONFIG_COUNT=str(n + 1))
    env[f"GIT_CONFIG_KEY_{n}"] = "http.https://github.com/.extraheader"
    env[f"GIT_CONFIG_VALUE_{n}"] = header
    return subprocess.run(["git", *args], env=env, capture_output=True, text=True)


try:
    if os.path.isdir(os.path.join(REPO_DIR, ".git")):
        # ein Klon mit Zugangsdaten in der Adresse (frühere Fassung dieser Zelle) bekommt die Adresse ohne sie
        origin = urllib.parse.urlsplit(subprocess.run(["git", "-C", REPO_DIR, "remote", "get-url", "origin"],
                                                      env=ENV, capture_output=True, text=True).stdout.strip())
        if origin.scheme in ("http", "https") and (origin.username or origin.password):
            subprocess.run(["git", "-C", REPO_DIR, "remote", "set-url", "origin", REPO_URL], env=ENV, check=True)
            print("Die Adresse von origin enthielt Zugangsdaten; sie ist jetzt", REPO_URL)
        del origin
    elif os.path.exists(REPO_DIR) and os.listdir(REPO_DIR):
        raise SystemExit(f"{REPO_DIR} gibt es schon, ist aber kein git-Klon: den Ordner leeren oder "
                         "DAUERFEUER_REPO_DIR auf einen Klon des Repos setzen.")
    else:
        res = _git("clone", "--quiet", REPO_URL, REPO_DIR)
        if res.returncode != 0:
            raise SystemExit(f"Klonen von {REPO_URL} fehlgeschlagen: {res.stderr.strip()} {TOKEN_HILFE}")
    res = _git("-C", REPO_DIR, "fetch", "--quiet", "origin", REF)
    if res.returncode != 0:
        raise SystemExit(f"git fetch origin {REF} fehlgeschlagen: {res.stderr.strip()} {TOKEN_HILFE}")
finally:
    _token.clear()
res = subprocess.run(["git", "-C", REPO_DIR, "checkout", "--quiet", "FETCH_HEAD"], env=ENV, capture_output=True,
                     text=True)
if res.returncode != 0:
    raise SystemExit(f"git checkout von {REF} in {REPO_DIR} fehlgeschlagen: {res.stderr.strip()} Meist sind es lokale "
                     "Änderungen im Klon, etwa an einem dort geöffneten Notebook: sie sichern und im Klon verwerfen. "
                     "Notebooks nur als Kopie außerhalb des Klons öffnen.")
# lokale Änderungen im Klon: jede Ergebnisdatei vermerkt den Code-Stand dann als "+dirty" (utils.git_revision)
changed = subprocess.run(["git", "-C", REPO_DIR, "status", "--porcelain"], env=ENV, capture_output=True,
                         text=True).stdout.splitlines()
if changed:
    print(f"Achtung: Der Klon {REPO_DIR} hat lokale Änderungen ({len(changed)}, z. B. {changed[0][3:]}). Jede "
          "Ergebnisdatei vermerkt den Code-Stand dann als „+dirty“, und der Bericht nennt das. Notebooks nur als Kopie "
          "außerhalb des Klons öffnen; Änderungen am Code als Commit über REF holen.")
subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "-e", REPO_DIR], env=ENV, check=True)
# der Befehl dauerfeuer dieses Python, auch wenn sein Verzeichnis nicht auf dem PATH der Laufzeit steht
bins = [os.path.dirname(sys.executable), sysconfig.get_path("scripts"), sysconfig.get_path("scripts", f"{os.name}_user")]
mine = [os.path.join(d, "dauerfeuer") for d in bins if d and os.access(os.path.join(d, "dauerfeuer"), os.X_OK)]
if mine and shutil.which("dauerfeuer") != mine[0]:
    os.environ["PATH"] = os.path.dirname(mine[0]) + os.pathsep + os.environ.get("PATH", "")
if shutil.which("dauerfeuer") is None:
    raise SystemExit(f"Nach der Installation gibt es den Befehl dauerfeuer nicht auf dem PATH (gesucht auch in {bins}).")
os.chdir(REPO_DIR)
print("Code-Stand:", subprocess.run(["git", "rev-parse", "HEAD"], env=ENV, capture_output=True,
                                    text=True).stdout.strip())
print("Repo:", REPO_DIR, "| OUT:", OUT, "| DATA_ROOT:", DATA_ROOT)
# GPUs: was nvidia-smi zeigt, und ob PyTorch auf jeder GPU, die es sieht, eine kleine Rechnung schafft; mit GPUS
# (Notebooks 04 und 08) auf diesen GPUs, gezählt wie nvidia-smi sie zählt
try:
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], env=ENV, capture_output=True,
                         text=True)
    listed = [line.strip() for line in smi.stdout.splitlines() if line.strip()] if smi.returncode == 0 else []
except FileNotFoundError:
    listed = []
check_env = dict(ENV)
chosen = ",".join(g.strip() for g in str(globals().get("GPUS") or "").split(",") if g.strip())
if chosen:
    check_env.update(CUDA_VISIBLE_DEVICES=chosen, CUDA_DEVICE_ORDER="PCI_BUS_ID")
visible = check_env.get("CUDA_VISIBLE_DEVICES")
GPU_CHECK = """%(gpu_check)s"""
check = subprocess.run([sys.executable, "-c", GPU_CHECK], env=check_env, capture_output=True, text=True)
if check.returncode != 0:
    raise SystemExit("PyTorch lässt sich nicht laden:\\n" + check.stderr.strip())
info = json.loads(check.stdout.strip().splitlines()[-1])
versions = f"PyTorch {info['torch']}, CUDA {info['cuda'] or 'keine (PyTorch ohne CUDA)'}"
print(versions + (f"; geprüft werden die GPUs aus GPUS ({chosen})" if chosen else ""))
for gpu in info["gpus"]:
    print(f"GPU {gpu['index']}: {gpu['name']} (Compute Capability {gpu['capability']})")
for gpu in info["gpus"]:
    if gpu["error"]:
        raise SystemExit(f"{versions} kann auf GPU {gpu['index']} ({gpu['name']}, Compute Capability "
                         f"{gpu['capability']}) keine kleine Rechnung ausführen: {gpu['error']}. Dieses PyTorch "
                         "unterstützt diese GPU nicht, oder sie ist von einem anderen Prozess belegt (Compute-Modus "
                         "„Exclusive Process“) oder in einem Fehlerzustand (beides zeigt nvidia-smi). Im ersten Fall ein "
                         "PyTorch mit Unterstützung für diese GPU installieren und die Laufzeit neu starten.")
# CUDA liest CUDA_VISIBLE_DEVICES bis zum ersten Eintrag, der keine GPU nennt: "", "-1" usw. verbergen alle GPUs
hidden = visible is not None and not re.fullmatch(r"\\d+|(GPU|MIG)-[0-9A-Za-z-]+", visible.split(",")[0].strip())
if listed and not info["gpus"] and not hidden:
    seen = f" (CUDA_VISIBLE_DEVICES={visible!r})" if visible is not None else ""
    if not info["cuda"]:
        raise SystemExit(f"nvidia-smi zeigt {', '.join(listed)}, aber {versions} sieht keine GPU{seen}. Dieses PyTorch "
                         "ist ohne CUDA gebaut: ein PyTorch mit CUDA installieren und die Laufzeit neu starten.")
    raise SystemExit(f"nvidia-smi zeigt {', '.join(listed)}, aber {versions} sieht keine GPU{seen}. Mögliche Ursachen: "
                     f"Der Treiber ist zu alt für CUDA {info['cuda']} (nvidia-smi nennt die höchste CUDA-Version des "
                     "Treibers), die GPUs sind von anderen Prozessen belegt (Compute-Modus „Exclusive Process“) oder "
                     "in einem Fehlerzustand, oder CUDA_VISIBLE_DEVICES (GPUS) nennt keine vorhandene GPU.")
if not info["gpus"]:
    print(f"GPU: keine sichtbar (CUDA_VISIBLE_DEVICES={visible!r}; die Befehle laufen auf der CPU)" if hidden and listed
          else "GPU: keine sichtbar (die Befehle laufen auf der CPU)")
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
# Das Hauptraster startet erst, wenn die Kalibrierung (%(source)s) bestanden ist. Fehlt sie, steht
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


def notebook(title: str, intro: str, cells: list[tuple[str, str]], extra_params: str = "",
             ref: str = DEFAULT_REF) -> nbformat.NotebookNode:
    nb = new_notebook()
    nb.metadata = {"colab": {"provenance": []}, "kernelspec": {"name": "python3", "display_name": "Python 3"},
                   "language_info": {"name": "python"}, "accelerator": "GPU"}
    body = [new_markdown_cell(f"# {title}\n\n{intro}"),
            new_code_cell(PARAMS % {"ref": ref, "extra": extra_params}),
            new_code_cell(SETUP % {"name": REPO.split("/")[1], "repo": REPO, "gpu_check": GPU_CHECK})]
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
     ("code", CALIBRATION_GUARD % {"config": "configs/pythia410m_core.yaml", "source": "Notebook 02, selber OUT"}),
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


LAUNCH = '!"{sys.executable}" -m dauerfeuer.launch %s --out "$OUT" --data-root "$DATA_ROOT"'

SHOW_UPSTREAM = '''# @title Ergebnis der Vorstufen anzeigen
# Die Wahl des Piloten des Hauptrasters und der Stand der Kalibrierung; entschieden wird in den Zellen danach.
import json, os
from dauerfeuer.config import load_config
from dauerfeuer.pilot import format_table
from dauerfeuer.train import calibration_blockers

path = os.path.join(OUT, "runs", "pythia410m_core", "pilot_choice.json")
if os.path.exists(path):
    print(format_table(json.load(open(path, encoding="utf-8"))))
else:
    print(f"Keine Wahl des Piloten in {path} (siehe die Ausgabe der Vorstufen).")
blockers = calibration_blockers(load_config("configs/pythia410m_core.yaml"), OUT)
print("Kalibrierung:", " ".join(blockers) if blockers else "bestanden")
'''

NOTEBOOKS["08_eine_maschine.ipynb"] = notebook(
    "Alles auf einer Maschine mit mehreren GPUs",
    "Das ganze Experiment auf einer Maschine mit mehreren GPUs, etwa einer gemieteten Jupyter-Maschine oder "
    "Colab: Vorstufen, Hauptraster mit Bericht, Sicherung. Die Arbeit verteilt `python -m dauerfeuer.launch`; "
    "jeder Befehl läuft als eigener Prozess, seine Ausgabe steht in `OUT/launch/`.\n\n"
    "**Reihenfolge.** Die Vorstufen bauen zuerst die Token-Pools, einen nach dem anderen. Dann laufen "
    "nebeneinander, je auf einer GPU: die Kalibrierung an Qwen3 (Durchsatz, Pilot, Lauf, Bericht; wie "
    "Notebook 02), der Pilot des Hauptrasters (Durchsatz, Pilot; wie Notebook 03) und die Charakterisierung "
    "(wie Notebook 01); mit weniger als drei GPUs warten sie in dieser Reihenfolge. Danach prüfen die Zellen "
    "Präregistrierung, Pilot und Kalibrierung wie Notebook 04. Das Hauptraster rechnet einen Seed je GPU, "
    "danach den Vergleich über die Seeds und den Bericht. Liegt die Hochrechnung nach Abschnitt 12 über der "
    "Schwelle, startet es nicht: Abschnitt 12 verlangt dann zuerst die Kürzung der Ränge 2 und 4 in der Config "
    "(als Commit, über `REF` geholt, mit Vermerk im Nachtrag). Hat das Hauptraster begonnen, wird nicht mehr "
    "neu gemessen und nicht mehr gekürzt (Abschnitt 12), und es geht nur auf dem GPU-Typ weiter, auf dem es "
    "lief. Mit `EXPLORATIV` laufen auch die Checkpoints (Notebook 06) und Arm 2 an Qwen3 (Notebook 07), auf "
    "freien GPUs neben dem Hauptraster, sind keine frei, nach ihm.\n\n"
    "**GPUs.** In den Vorstufen arbeiten höchstens drei GPUs, im Hauptraster höchstens so viele, wie Seeds "
    "geplant sind (mit `EXPLORATIV` zwei mehr); weitere GPUs helfen nicht. Alle GPUs müssen vom selben Typ "
    "sein (das Hauptraster läuft auf einem GPU-Typ, Abschnitt 12); der Launcher prüft das vor jeder Arbeit. "
    "`GPUS` leer: alle sichtbaren GPUs; sonst z. B. `0,1,2` (Indizes, wie nvidia-smi sie zählt).\n\n"
    "**Ergebnisse.** Alles bleibt auf der Maschine in `OUT`, bis die letzte Zelle es in ein Archiv packt "
    "(`OUT/sicherung/`, mit SHA-256); das Archiv herunterladen, bevor die Maschine endet. Drive ist nicht "
    "nötig; auf Colab geht `OUT` im eingehängten Drive wie in den anderen Notebooks. Außerhalb von Colab holt "
    "die Zelle „Repo holen und installieren“ das Repo nach `$DAUERFEUER_REPO_DIR` oder `~/nofire`; ein "
    "GitHub-Token braucht es nur, wenn das Repo privat ist (aus der Umgebungsvariable `GITHUB_TOKEN` oder "
    "per Abfrage). Dieses Notebook dort "
    "als Kopie außerhalb des Klons öffnen, nie die Datei im Klon: Jupyter speichert in die geöffnete Datei, und "
    "jede Ergebnisdatei vermerkte den Code-Stand dann als „+dirty“.\n\n" + RESUME,
    [("code", "# @title Vorstufen\n"
              "gpus = f'--gpus {GPUS}' if GPUS else ''\n"
              + LAUNCH % "upstream" + " $gpus\n"
              "if _exit_code not in (0, 1):  # 2: nicht gestartet; 130 oder negativ: abgebrochen (Strg-C, Signal)\n"
              '    raise SystemExit("Der Launcher hat die Vorstufen nicht gestartet (Grund oben)." if _exit_code == 2 '
              'else\n'
              '                     f"Die Vorstufen sind abgebrochen (Code {_exit_code}); die Zellen danach laufen '
              'nicht. Die Zelle noch einmal starten: jeder Befehl setzt dort fort, wo er stand.")\n'
              "if _exit_code == 1:  # die Prüfungen unten entscheiden, ob das Hauptraster starten kann\n"
              '    print(f"Mindestens ein Befehl der Vorstufen ist fehlgeschlagen (Code 1; siehe oben und {OUT}/launch/).")\n'),
     ("code", SHOW_UPSTREAM),
     ("code", PREREG_GUARD),
     ("code", PILOT_GUARD % {"experiment": "pythia410m_core", "notebook": "die Zelle Vorstufen"}),
     ("code", CALIBRATION_GUARD % {"config": "configs/pythia410m_core.yaml", "source": "Zelle Vorstufen, selber OUT"}),
     ("code", "# @title Hauptraster\n"
              "gpus = f'--gpus {GPUS}' if GPUS else ''\n"
              "explorativ = '--explorative' if EXPLORATIV else ''\n"
              + LAUNCH % "main-grid" + " $gpus $ACCEPT $explorativ\n"
              "if _exit_code == 2:\n"
              '    raise SystemExit("Der Launcher hat das Hauptraster nicht gestartet (Grund oben).")\n'
              "if _exit_code == 1:\n"
              '    raise SystemExit(f"Mindestens ein Befehl ist fehlgeschlagen (Code 1; siehe oben und {OUT}/launch/).")\n'
              "if _exit_code != 0:  # 130 oder negativ: abgebrochen (Strg-C, Signal)\n"
              '    raise SystemExit(f"Das Hauptraster ist abgebrochen (Code {_exit_code}). Die Zelle noch einmal starten: '
              'jeder Befehl setzt dort fort, wo er stand.")\n'),
     ("code", SHOW_REPORT % {"experiment": "pythia410m_core"}),
     ("code", "# @title Sichern\n"
              + LAUNCH % "archive" + "\n"
              "if _exit_code != 0:\n"
              '    raise SystemExit(f"Die Sicherung ist fehlgeschlagen (Code {_exit_code}, siehe oben).")\n')],
    extra_params='GPUS = ""  # @param {type:"string"}\n'
                 "PRAEREGISTRIERUNG_GELESEN = False  # @param {type:\"boolean\"}\n" + ACCEPT_PARAM
                 + CALIBRATION_PARAM + "EXPLORATIV = False  # @param {type:\"boolean\"}\n")


# The plan of this run hashes its source files, so the notebook names the commit that holds the plan, the
# measurement and scripts/fliessgleichgewicht_gpu.sh. It stays available after the branch is merged.
FLOW_REF = "aaa4f1dc10948a8c5929106906a78e4b88421d5c"

RUN_FLOW = '''# @title Rechnen
# Mit SICHERUNG rechnet die Zelle auf der Platte der Laufzeit, denn die Zwischenstände brauchen rund 8 GB und viele
# Zugriffe. Ergebnis und Bericht kommen danach nach OUT.
import os, shutil, subprocess, sys

RASTER = os.path.join(DATA_ROOT, "raster") if SICHERUNG else OUT
env = dict(os.environ, OUT=RASTER, DATA=DATA_ROOT, SICHERUNG=SICHERUNG, PY=sys.executable,
           RESULT=os.path.join(OUT, "stroemung_ergebnis.tar.gz"))
with subprocess.Popen(["bash", "scripts/fliessgleichgewicht_gpu.sh"], env=env, stdout=subprocess.PIPE,
                      stderr=subprocess.STDOUT, text=True) as lauf:
    for zeile in lauf.stdout:
        print(zeile, end="", flush=True)
if lauf.returncode != 0:
    raise SystemExit(f"Der Lauf ist abgebrochen (Code {lauf.returncode}, Grund oben). Dieselbe Zelle setzt fort, "
                     "solange die Laufzeit besteht.")
if RASTER != OUT:
    teil = os.path.join("explorativ", "fliessgleichgewicht")
    shutil.copytree(os.path.join(RASTER, teil), os.path.join(OUT, teil), dirs_exist_ok=True)
'''

SHOW_FLOW = '''# @title Bericht anzeigen
import os
from IPython.display import Image, Markdown, display

ordner = os.path.join(OUT, "explorativ", "fliessgleichgewicht")
display(Markdown(open(os.path.join(ordner, "bericht.md"), encoding="utf-8").read()))
display(Image(os.path.join(ordner, "zustandskarte.png")))
display(Markdown(open(os.path.join(ordner, "zufallsgruppen.md"), encoding="utf-8").read()))
'''

NOTEBOOKS["09_stroemung.ipynb"] = notebook(
    "Explorativ: Unter welchen Bedingungen strömt das Dauerfeuer? (Pythia-410m)",
    "Misst am fertigen Hauptraster, unter welchen Bedingungen die Feuermuster eine Richtung in der Zeit haben, "
    "also nicht im Gleichgewicht sind, und prüft die festgeschriebenen Vorhersagen V9 bis V13 dieser Studie "
    "(docs/fliessgleichgewicht_herleitung.md). Eine Ergänzung wiederholt V9, V10, V11 und die Karte der "
    "Bedingungen mit neu gelosten Zufallsgruppen (docs/fliessgleichgewicht_rueckgabe.md). Trainiert nichts, nicht "
    "Teil der Entscheidungsregel.\n\n"
    "**Eingabe.** Liegt das Hauptraster in `OUT`, bleibt `SICHERUNG` leer. Sonst die Sicherung aus Notebook 08 "
    "(`dauerfeuer_….tar.gz`, 5,5 GB) ins Drive hochladen und ihren Pfad in `SICHERUNG` eintragen, zum Beispiel "
    "`/content/drive/MyDrive/dauerfeuer_….tar.gz`. `OUT` ist dann nur der Ordner für das Ergebnis.\n\n"
    "**Laufzeit wählen.** Der lange Teil läuft auf der CPU, bis zu zwölf Rechnungen nebeneinander mit je zwei "
    "Kernen und 6 GB. Eine Laufzeit mit vielen Kernen (auf Colab die mit A100) ist deshalb viel schneller. Die GPU "
    "braucht nur V12. `REF` nennt den Stand, der zum festgeschriebenen Plan gehört.",
    [("code", RUN_FLOW), ("code", SHOW_FLOW)],
    extra_params='SICHERUNG = ""  # @param {type:"string"}\n', ref=FLOW_REF)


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
