#!/usr/bin/env bash
# Kennlinie: full rerun of the four result files of checks/kennlinie with the repository's rule code,
# then the paired comparison with the stored results (rule code 2e1c46b), the tables and a field-by-field
# comparison (docs/praeregistrierung.md, section 14: "prüft ein gepaarter Vergleich derselben Experimente
# mit dem Regelcode, der festgeschrieben wird").
#
# Arguments of every file exactly as README.md ("Befehle") gives them; the package is the repository's
# (PYTHONPATH and --expect-package as in "Gegen einen späteren Codestand prüfen"); --procs 3, nice -n 15.
#
#   OUT=/a/new/dir bash checks/kennlinie/rerun.sh          # default OUT: checks/kennlinie/results_neu
#   PY=/path/to/python OUT=... bash checks/kennlinie/rerun.sh
#
# Resumable: started again with the same OUT, run.py skips every experiment already in its file and
# refuses rows of another rule code in that file (exit 3).  run.py ends with status 5 when an experiment
# of the call ended in an error row (the rule code names an input problem, i.e. sim.py does not write the
# form it reads); the script stops there, and started again it retries those experiments.  compare.py ends
# with status 1 when an experiment that both sides asked for lacks a verdict on one side.  The stored runs
# took 2 h 27 min with three processes (README, "Codestand"); expect about as long.
set -euo pipefail

K=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$K/../.." && pwd)
PY=${PY:-python}
OUT=${OUT:-$K/results_neu}

cd "$REPO"
export PYTHONPATH="$REPO" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1

# The comparison is with the rule code that is committed: the four rule files (their SHA-256 make cv),
# the harness and the comparison must be those of HEAD.  run.py stops a worker whose files on disk change
# during the run (cv check at worker start), and records the SHA-256 in every _meta row.
if ! git diff --quiet HEAD -- dauerfeuer/endpoints.py dauerfeuer/verdict.py dauerfeuer/stats.py \
        dauerfeuer/gates.py checks/kennlinie/run.py checks/kennlinie/sim.py checks/kennlinie/compare.py \
        checks/kennlinie/tables.py checks/kennlinie/field_compare.py checks/kennlinie/rerun.sh; then
    echo "rule files, harness or comparison differ from HEAD $(git rev-parse --short HEAD): commit them first" >&2
    exit 1
fi
mkdir -p "$OUT"
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $(git rev-parse HEAD)" >> "$OUT/commit.txt"   # one line per start

# the four result files (README, "Befehle")
nice -n 15 "$PY" "$K/run.py" --procs 3 --expect-package "$REPO" \
    --out "$OUT/h1_a3_a4.jsonl.gz" --worlds H1,A3,A4 --taus 0.01,0.02,0.05 --shared 0,3 --n 540 --seeds 3
nice -n 15 "$PY" "$K/run.py" --procs 3 --expect-package "$REPO" \
    --out "$OUT/h2.jsonl.gz" --worlds H2 --taus 0.01,0.02,0.05 --shared 0,3 --n 108 --seeds 3
nice -n 15 "$PY" "$K/run.py" --procs 3 --expect-package "$REPO" \
    --out "$OUT/n_a1_a2.jsonl.gz" --worlds N1,N2g0,N2g2,N2g5,N3,N4,N5,N6,A1,A2 --taus 0.01,0.02,0.05 \
    --shared 0,3 --n 108 --seeds 3
nice -n 15 "$PY" "$K/run.py" --procs 3 --expect-package "$REPO" \
    --out "$OUT/seeds5.jsonl.gz" --worlds H1,A3,A4 --taus 0.05 --shared 0,3 --n 108 --seeds 5

# Every experiment has its row.  tables.load sets error rows aside; since wave 2c run.py writes one for
# every analysis in which the rule code names an input problem (sim.py does not write the form it reads),
# so an experiment that has only error rows must not pass unnoticed.  Start this script again to retry it
# (run.py appends the new row; the old error rows stay in the file).  Counted are experiments (keys), not
# error rows: a retried experiment can have several.
"$PY" - "$OUT" "$K" <<'EOF'
import sys
sys.path.insert(0, sys.argv[2])
from tables import load
got = load([sys.argv[1]])
want = 3 * 3 * 2 * 540 + 3 * 2 * 108 + 10 * 3 * 2 * 108 + 3 * 1 * 2 * 108      # 17 496 experiments


def key(r):
    return (r["w"], float(r["t"]), float(r["sh"]), int(r["i"]), int(r["S"]))


failed = sorted({key(r) for r in got["errors"]} - set(got["rows"]))
print(f"rows: {len(got['rows'])} of {want}; experiments with only an error row: {len(failed)}; "
      f"conflicts: {len(got['conflicts'])}")
for k in failed[:5]:
    print("  ", k, next(r for r in got["errors"] if key(r) == k)["error"][:200])
sys.exit(0 if len(got["rows"]) == want and not failed and not got["conflicts"] else 1)
EOF

# paired comparison with the stored rows (verdicts, McNemar per cell; every changed verdict listed; status
# 1 if an experiment of both sides lacks a verdict on one side)
"$PY" "$K/compare.py" "$K/results" "$OUT" --changed "$OUT/geaendert.json" | tee "$OUT/vergleich.md"
# the tables of the operating characteristic for the new rule code
"$PY" "$K/tables.py" "$OUT" --out "$OUT/tables.md"
# beyond the verdicts: every field of every paired row (all but cv and sec)
"$PY" "$K/field_compare.py" "$K/results" "$OUT" \
    --json "$OUT/feldunterschiede.json" | tee "$OUT/felder.txt"
