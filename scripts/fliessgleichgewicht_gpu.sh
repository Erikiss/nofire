#!/usr/bin/env bash
# "Unter welchen Bedingungen strömt das Dauerfeuer?" (V9 bis V13) in einem Befehl, auf der Maschine des Hauptrasters.
#
#   nohup bash scripts/fliessgleichgewicht_gpu.sh > ~/stroemung.log 2>&1 &
#
# Ablauf:
#   1. Umgebung, festgeschriebenen Plan und Eingaben prüfen, Pythia-410m laden
#   2. fehlen die Aktivierungen je Token, den Entropie-Lauf wiederholen (rund 2 Minuten auf einer A100, 7 GB)
#   3. CPU-Phase mit bis zu zwölf Rechnungen nebeneinander. Danach stehen V9, V10, V11 und V13 fest
#   4. Ergänzung auf der CPU: V9, V10 und die Karte der Bedingungen mit je Ziehung neu geloster Zufallsgruppe
#   5. Eingriffe auf der GPU für V12 und die Kosten des Entfernens
# Nach 3, 4 und 5 liegt der Stand gepackt in ~/stroemung_ergebnis.tar.gz.
#
# Derselbe Befehl setzt einen abgebrochenen Lauf fort. In 3 und 4 gehen dabei nur die Rechnungen verloren, die gerade
# liefen.
# Liegt das Hauptraster nur als Sicherung vor, SICHERUNG=/pfad/zu/dauerfeuer_….tar.gz davorsetzen: Dann holt das
# Skript die gebrauchten Dateien daraus nach OUT (rund 0,9 GB). Ein vorhandenes Raster überschreibt es nie.
# Ohne GPU oder mit NUR_CPU=1 endet der Lauf nach Schritt 4.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${OUT:-$HOME/df_out_c}"
DATA="${DATA:-$HOME/df_out/data}"
if [ -z "${PY:-}" ]; then
  if [ -x "$HOME/venv/bin/python" ]; then PY="$HOME/venv/bin/python"; else PY="$(command -v python3 || command -v python)"; fi
fi
RESULT="${RESULT:-$HOME/stroemung_ergebnis.tar.gz}"
ENTROPIE="$OUT/explorativ/entropie"
DEST="$OUT/explorativ/fliessgleichgewicht"
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2

say() { echo "[$(date +%H:%M:%S)] $*"; }
stop() { say "ABBRUCH: $*"; exit 1; }

# Je GPU eine Zeile "freie MB, Nummer". Leer ohne GPU.
gpus() { [ "${NUR_CPU:-0}" = 1 ] || nvidia-smi --query-gpu=memory.free,index --format=csv,noheader,nounits 2>/dev/null || true; }
pick_gpu() {
  local waiting=0 best
  while :; do
    best="$(gpus | awk -F', *' '$1 + 0 >= 12000 && $1 + 0 > most { most = $1 + 0; gpu = $2 } END { print gpu }')"
    [ -z "$best" ] || break
    [ "$waiting" = 1 ] || say "alle GPUs sind belegt, warte auf 12 GB freien Speicher"
    waiting=1
    sleep "${PAUSE:-60}"
  done
  export CUDA_VISIBLE_DEVICES="$best"
  say "rechne auf GPU $best"
}

pack() {
  local files=(ledger.jsonl cpu.json summary.json bericht.md zustandskarte.png)
  [ ! -s "$DEST/zufallsgruppen.json" ] || files+=(zufallsgruppen.json zufallsgruppen.md)
  if ! { tar -czf "$RESULT.tmp" -C "$DEST" "${files[@]}" && mv "$RESULT.tmp" "$RESULT"; }; then
    stop "Das Ergebnis ließ sich nicht nach $RESULT packen."
  fi
}

# 1. Vorprüfung ------------------------------------------------------------------------------------------
mkdir -p "$OUT"
complete=1
for file in summary.json seed{0,1,2}_masks.npz offset{0,1024}/{native,seed0,seed1,seed2}.npz; do
  [ -s "$ENTROPIE/$file" ] || complete=0
done
free=$(( $(df -Pk "$OUT" | awk 'NR == 2 { print $4 }') / 1048576 ))
need=$(( complete ? 4 : 12 ))
[ "$free" -ge "$need" ] || stop "Unter $OUT sind nur $free GB frei, gebraucht werden $need."

half="$OUT/.sicherung_unvollstaendig"
if [ -n "${SICHERUNG:-}" ] && { [ ! -d "$OUT/runs/pythia410m_core" ] || [ -e "$half" ]; }; then
  [ -s "$SICHERUNG" ] || stop "Sicherung nicht gefunden: $SICHERUNG"
  say "hole die gebrauchten Dateien aus der Sicherung nach $OUT"
  touch "$half"
  tar -xzf "$SICHERUNG" -C "$OUT" --wildcards runs/pythia410m_characterize/characterize/heads.json \
    'runs/pythia410m_core/seed?/arms/'{A1,A2,A2dense,A4r1,A4r2,A4r4,A4r8}'/*' \
    'runs/pythia410m_core/seed?/eval/'{A1,A2,A2dense}'.*' 'pools_ohne_training/*pythia-410m*/*' ||
    stop "die Sicherung ließ sich nicht vollständig entpacken"
  rm "$half"
fi
data=()
if [ -n "$(find -L "$DATA" -maxdepth 2 -name eval_docs.npy -print -quit 2>/dev/null)" ]; then
  data=(--data-root "$DATA")
elif [ -z "$(find -L "$OUT/pools_ohne_training" -maxdepth 2 -name eval_docs.npy -print -quit 2>/dev/null)" ]; then
  stop "Token-Pool nicht gefunden, weder unter $DATA noch unter $OUT/pools_ohne_training. DATA oder SICHERUNG setzen."
fi
for file in runs/pythia410m_characterize/characterize/heads.json \
            runs/pythia410m_core/seed{0,1,2}/{arms/{A2,A2dense}/weights.safetensors,eval/{A2,A2dense}.npz}; do
  [ -s "$OUT/$file" ] || stop "$file fehlt unter $OUT. OUT auf den Ordner des Hauptrasters oder SICHERUNG setzen."
done

"$PY" - <<'PYTHON' || stop "$PY ist nicht die Umgebung des Hauptrasters. PY=/pfad/zu/python setzen."
import importlib, sys
missing = []
for name in ("torch", "transformers", "huggingface_hub", "safetensors", "scipy", "pandas", "yaml", "matplotlib"):
    try:
        importlib.import_module(name)
    except ImportError as error:
        missing.append(f"{name} ({error})")
if missing:
    sys.exit("Es fehlen: " + ", ".join(missing))
import torch
print("Python", sys.version.split()[0], "| PyTorch", torch.__version__, flush=True)
PYTHON
"$PY" - <<'PYTHON' || stop "Der Code weicht vom festgeschriebenen Plan ab. Bitte den Branch unverändert auschecken."
from pathlib import Path
import sys
from dauerfeuer.communities_io import Ledger
from dauerfeuer.fliessgleichgewicht import protocol
ledger = Ledger(Path("checks/fliessgleichgewicht"))
if ledger.get("vorhersagen")[-1]["plan"] != protocol():
    sys.exit(1)
print("Plan", ledger.head, flush=True)
PYTHON
gpu="$(gpus | head -1)"
if [ -n "$gpu" ] && ! "$PY" -c 'import sys, torch; sys.exit(not torch.cuda.is_available())'; then
  stop "PyTorch in $PY sieht die GPU nicht. CUDA-PyTorch einrichten oder mit NUR_CPU=1 ohne V12 rechnen."
fi
say "Ausgabe $DEST, Code $(git rev-parse --short HEAD 2>/dev/null || echo ohne git), GPU $([ -n "$gpu" ] && echo ja || echo nein)"
say "lade Pythia-410m, falls es noch nicht im Cache liegt"
"$PY" - <<'PYTHON' || stop "Pythia-410m ließ sich nicht laden (Grund oben)"
from huggingface_hub import hf_hub_download
from dauerfeuer.config import load_config
from dauerfeuer.entropie import CONFIG
model = load_config(CONFIG).model
for name in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
    hf_hub_download(model.name, name, revision=model.revision)
PYTHON
export HF_HUB_OFFLINE=1

# 2. Aktivierungen je Token ------------------------------------------------------------------------------
if [ "$complete" = 0 ]; then
  for arm in A1 A4r1 A4r2 A4r4 A4r8; do
    [ -s "$OUT/runs/pythia410m_core/seed0/arms/$arm/weights.safetensors" ] ||
      stop "Für die Aktivierungen je Token fehlt Arm $arm unter $OUT."
  done
  if [ -s "$ENTROPIE/summary.json" ]; then  # der Lauf ersetzt seinen Bericht, den alten Stand daneben behalten
    old="$OUT/explorativ/entropie_$(date -u +%Y%m%dT%H%M%SZ)"
    mkdir -p "$old"
    cp -p "$ENTROPIE"/*.json "$ENTROPIE"/*.md "$old"/ 2>/dev/null || true
  fi
  if [ -n "$gpu" ]; then pick_gpu; else say "ohne GPU dauert der nächste Schritt mehrere Stunden"; fi
  say "rechne die Aktivierungen je Token neu"
  "$PY" -m dauerfeuer.entropie --out "$OUT" ${data[@]+"${data[@]}"} || stop "der Entropie-Lauf ist fehlgeschlagen (Grund oben)"
fi

# 3. bis 5. Auswertung -----------------------------------------------------------------------------------
step() {  # Bezeichnung, Modul, Optionen
  local name="$1" module="$2" start; start=$(date +%s); shift 2
  if ! "$PY" -m "$module" --out "$OUT" ${data[@]+"${data[@]}"} "$@"; then
    say "$name: FEHLGESCHLAGEN (Grund oben). Derselbe Befehl setzt fort."
    return 1
  fi
  pack
  say "$name: fertig nach $(( ($(date +%s) - start) / 60 )) Minuten, Stand in $RESULT"
}
failed=0
step "CPU-Phase" dauerfeuer.stroemung_lauf --phase cpu --resume ${JOBS:+--jobs "$JOBS"} || exit 1
step "Zufallsgruppen" dauerfeuer.stroemung_panels --resume ${JOBS:+--jobs "$JOBS"} || failed=1
if [ -n "$gpu" ]; then  # V12 hängt nicht von den Zufallsgruppen ab
  pick_gpu
  step "Eingriffe" dauerfeuer.stroemung_lauf --phase wirkung || failed=1
fi

echo
sed '/^## F1/,$d' "$DEST/bericht.md"
[ ! -s "$DEST/zufallsgruppen.md" ] || cat "$DEST/zufallsgruppen.md"
[ -n "$gpu" ] || say "Ohne GPU bleiben V12 und die Kosten des Entfernens offen."
[ "$failed" = 0 ] || stop "Nicht alle Teile sind fertig (oben FEHLGESCHLAGEN). Stand in $RESULT. Derselbe Befehl setzt fort."
say "FERTIG. Ergebnis: $RESULT ($(du -h "$RESULT" | cut -f1))"
