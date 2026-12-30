#!/usr/bin/env bash
# GPU-Teil von "Woher kommt das Dauerfeuer?" in einem Befehl.
#
#   nohup bash scripts/entstehung_gpu.sh > ~/entstehung.log 2>&1 &
#
# Ablauf:
#   1. prüfen, ob Gewichte und Token-Pool des Hauptrasters da sind, Pythia-Gewichte laden
#   2. Endmodell auswerten (V13 und V14 am fertigen Netz), daneben A1 und A2 am untrainierten Netz
#      (Schritt 0) trainieren, bei nur einer GPU nacheinander
#   3. Hat A2 bei Schritt 0 schon dichte Neuronen, bleibt der Zeitteil nach der festgelegten Regel offen.
#      Dann endet der Lauf hier. ALLES=1 rechnet trotzdem weiter.
#   4. sonst A1 und A2 an 512, 1000 und 2000 trainieren und auswerten
#   5. Ergebnis als kleine Datei packen
#
# Derselbe Befehl setzt einen abgebrochenen Lauf fort. Pfade wie beim Hauptraster, sonst OUT und DATA setzen.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${OUT:-$HOME/df_out_c}"
DATA="${DATA:-$HOME/df_out/data}"
PY="${PY:-$(command -v python || command -v python3)}"
RESULT="${RESULT:-$HOME/entstehung_ergebnis.tar.gz}"
LOGS="$OUT/explorativ/entstehung/logs"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD" CUDA_DEVICE_ORDER=PCI_BUS_ID

say() { echo "[$(date +%H:%M:%S)] $*"; }
stop() { say "ABBRUCH: $*"; exit 1; }
cleanup() {  # kein Training läuft nach einem Abbruch unbemerkt weiter
  local pid
  for pid in $(jobs -p); do pkill -TERM -P "$pid" 2>/dev/null || true; kill "$pid" 2>/dev/null || true; done
}
trap cleanup EXIT
trap 'exit 130' INT TERM

# 1. Vorprüfung ------------------------------------------------------------------------------------------
GPUS=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU' || true)
[ "$GPUS" -ge 1 ] || stop "keine GPU gefunden"
"$PY" - <<'PYTHON' || stop "$PY ist nicht die Umgebung des Hauptrasters. Umgebung aktivieren oder PY=/pfad/zu/python setzen."
import importlib, sys
missing = []
for name in ("torch", "transformers", "huggingface_hub", "safetensors", "scipy", "pandas", "yaml", "zstandard", "datasets"):
    try:
        importlib.import_module(name)
    except ImportError as error:
        missing.append(f"{name} ({error})")
if missing:
    sys.exit("Es fehlen: " + ", ".join(missing))
import torch
if not torch.cuda.is_available():
    sys.exit(f"PyTorch {torch.__version__} sieht keine GPU")
print("Python", sys.version.split()[0], "| PyTorch", torch.__version__, "|", torch.cuda.get_device_name(0), flush=True)
PYTHON
for seed in 0 1 2; do
  [ -s "$OUT/runs/pythia410m_core/seed$seed/arms/A2/weights.safetensors" ] ||
    stop "A2-Gewichte des Hauptrasters fehlen (seed$seed) unter $OUT. Sicherung entpacken oder OUT setzen."
done
[ -n "$(find -L "$DATA" -maxdepth 2 -name stream_val.npy -print -quit 2>/dev/null)" ] ||
  stop "Token-Pool nicht gefunden unter $DATA. DATA auf den Ordner des Hauptrasters setzen."
mkdir -p "$LOGS"
say "$GPUS GPU(s), Ausgabe $OUT, Pool $DATA, Code $(git rev-parse --short HEAD)"
say "lade Pythia-Gewichte"
"$PY" - <<'PYTHON'
from huggingface_hub import hf_hub_download
from dauerfeuer.entstehung_models import CHECKPOINTS
from dauerfeuer.laesion_scaling import MODELS

files = ("config.json", "model.safetensors")
for name, revision in [("Endmodell", MODELS["410m"][0]), *((s, CHECKPOINTS[s][0]) for s in (0, 512, 1000, 2000))]:
    extra = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json") if name == "Endmodell" else ()
    for file in files + extra:
        hf_hub_download("EleutherAI/pythia-410m", file, revision=revision)
    print("  ", name, revision[:12], flush=True)
PYTHON

train() {  # Schritt, GPU
  local eval="$OUT/runs/pythia410m_ckpt_step$1/seed0/eval/A2.json"
  if [ -s "$eval" ]; then say "Schritt $1 ist schon trainiert"; return; fi
  say "trainiere A1 und A2 an Schritt $1 auf GPU $2"
  CUDA_VISIBLE_DEVICES="$2" "$PY" -m dauerfeuer.cli run-all --config configs/pythia410m_checkpoints.yaml \
    --revision "step$1" --out "$OUT" --data-root "$DATA" > "$LOGS/train_step$1.log" 2>&1 ||
    { tail -20 "$LOGS/train_step$1.log"; say "Training an Schritt $1 fehlgeschlagen"; return 1; }
  [ -s "$eval" ] || { say "Training an Schritt $1 hat keine Auswertung geschrieben"; return 1; }
  say "Schritt $1 fertig trainiert"
}

evaluate() {  # Schritte
  say "werte aus: $*"
  HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 "$PY" -m dauerfeuer.entstehung --out "$OUT" --data-root "$DATA" \
    --steps "$@" 2>&1 | tee -a "$LOGS/auswertung.log"
}

pack() {
  "$PY" scripts/entstehung_kurz.py "$OUT" | tee "$OUT/explorativ/entstehung/kurz.txt"
  local dirs=(explorativ/entstehung) step
  for step in 0 512 1000 2000; do
    if [ -d "$OUT/runs/pythia410m_ckpt_step$step" ]; then dirs+=("runs/pythia410m_ckpt_step$step"); fi
  done
  ( cd "$OUT" && find "${dirs[@]}" -type f \
      \( -name '*.json' -o -name '*.jsonl' -o -name '*.log' -o -name '*.txt' \) -print0 |
      tar --null -czf "$RESULT" -T - )
  say "FERTIG. Ergebnis: $RESULT ($(du -h "$RESULT" | cut -f1))"
}

# 2. Endmodell und Gegenprobe ----------------------------------------------------------------------------
if [ "$GPUS" -ge 2 ]; then
  train 0 1 & job=$!
  evaluate 143000
  wait "$job" || stop "siehe $LOGS/train_step0.log"
else
  evaluate 143000
  train 0 0 || stop "siehe $LOGS/train_step0.log"
fi

# 3. Entscheidung nach der festgelegten Regel ---------------------------------------------------------------
dense=$("$PY" - "$OUT/runs/pythia410m_ckpt_step0/seed0/eval/A2.json" <<'PYTHON'
import json, sys
rates = json.load(open(sys.argv[1]))["rates"]
print(sum(sum(rates[side]["per_head"]["n_dense"]["0.2"]) for side in ("q", "k")))
PYTHON
)
say "dichte Neuronen von A2 am untrainierten Netz: $dense von 4096"
if [ "$dense" -gt 0 ] && [ "${ALLES:-0}" != 1 ]; then
  evaluate 0 143000
  say "Der Zeitteil bleibt nach der Regel offen. 512, 1000 und 2000 werden nicht trainiert (ALLES=1 rechnet weiter)."
  pack
  exit 0
fi

# 4. Entstehungsfenster --------------------------------------------------------------------------------------
gpu=0; jobs_=(); failed=0
for step in 512 1000 2000; do
  if [ "$GPUS" -ge 2 ]; then
    train "$step" "$gpu" & jobs_+=($!)
    gpu=$(( gpu + 1 ))
    if [ "$gpu" -ge "$GPUS" ]; then
      for job in "${jobs_[@]}"; do wait "$job" || failed=1; done
      gpu=0; jobs_=()
    fi
  else
    train "$step" 0 || failed=1
  fi
done
for job in ${jobs_[@]+"${jobs_[@]}"}; do wait "$job" || failed=1; done
[ "$failed" = 0 ] || stop "mindestens ein Training ist fehlgeschlagen, siehe $LOGS"
evaluate 0 512 1000 2000 143000
pack
