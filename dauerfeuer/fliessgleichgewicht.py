"""Exploratory one-step flows in the frozen Pythia grid. Never enters the study verdict."""
from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path
import time

import numpy as np
import torch

from .communities_io import Ledger
from .entropie_stats import BUDGET, SIDES, draws, interval
from .fliessgleichgewicht_io import inputs
from .fliessgleichgewicht_karte import analyse_side
from .fliessgleichgewicht_mass import Pairs
from .fliessgleichgewicht_teile import compare, recurrence
from .fliessgleichgewicht_wirkung import measure_effects
from .utils import atomic_write_text, log, provenance, read_json, sha256_file, write_json

DEST = Path("explorativ/fliessgleichgewicht")
REPS = 2000
SEEDS = (0, 1, 2)
PREDICTIONS = {
    "V9": "A2, alle 128, eigene Strömung. Query Wortinneres minus außerhalb, Key umgekehrt. Beide im Seed-Mittel.",
    "V10": "A2 dicht, alle Paare. Stärke minus Zufall und minus Head-Mischung, je Seite und Seed.",
    "V11": "A2, alle Paare. Störung der Zufallsteile minus Störung der gefundenen Teile. Gleiche Suche "
           "über alle 128 gegen zweite Zufallsgruppe. Mittel über auswertbare Heads, Seiten und Seeds.",
    "V12": "A2, alle Paare. Zwei Teile mit positiver eigener Strömung auf 0, je Head und Seite. "
           "Abweichung je Dokument und Head abs(S_KA(A∪B) − S_KA(A) − S_KA(B)). "
           "Mittel von acht Neuzuordnungen gleicher Größe ohne Original oder Vertauschung minus gefundene "
           "Aufteilung, gemittelt über geeignete Heads, Seiten, Dokumente und alle drei Seeds.",
    "V13": "A2 dicht. Pearson-r je Ziehung über mindestens drei gemeinsam messbare Bedingungen zwischen eigener Strömung und relativem "
           "Fehlergewinn der bedingten linearen Abbildung. Fit auf geraden Dokumenten bei 0, mindestens zwei "
           "Dokumente und mehr als 1024 Tokens je Bedingung. Prüfung auf ungeraden bei 1024. Seiten- und Seed-Mittel."
}
RULE = ("Alle Einzelkontraste auf positiv orientiert. 95-%-Perzentilintervalle, mindestens 1900 gültige Ziehungen. "
        "Bestätigt bei allen Untergrenzen > 0, widerlegt bei mindestens einer Obergrenze < 0, sonst offen "
        "(auch bei fehlenden Werten ohne Gegenbefund). Keine Mehrfachkorrektur.")


def protocol():
    return dict(predictions=PREDICTIONS, rule=RULE, selection=0, test=1024, seeds=list(SEEDS),
                reps=REPS, bootstrap_seed=0, bootstrap_unit="original document", measure="whitened binary area squared",
                matched="one Gaussian panel per head and side, one mixture of unit readers, exact endpoint counts",
                search="two disjoint 2-3 bit groups grown from largest excess edge, same for random panel",
                interference="document products of signed edge × other full transition covariance, both ways",
                effects="Q and K separately, per-token minimum norm, eight alternative splits per head",
                hashes={p.name: sha256_file(p) for p in sorted(Path(__file__).parent.glob("fliessgleichgewicht*.py"))})


def decision(rows):
    valid = [r for r in rows.values() if r and r["n_boot"] >= 1900]
    if any(r["hi"] < 0 for r in valid):
        return "widerlegt"
    if valid and len(valid) == len(rows) and all(r["lo"] > 0 for r in valid):
        return "bestätigt"
    return "offen"


def _weights(n, seed):
    w = (draws(n, REPS, seed) * n).round()
    split = np.zeros_like(w)
    for i in (0, 1):
        m = len(w[0, i::2])
        split[:, i::2] = (draws(m, REPS, seed+i) * m).round()
    return w, split


def _support(data):
    out = {}
    for o, conditions in data.conditions.items():
        out[o] = {}
        for key, v in conditions.items():
            p = Pairs(v)
            out[o][key] = dict(documents=np.count_nonzero(p.n), two_or_more=np.count_nonzero(p.n >= 2), pairs=p.n.sum(), tokens=len(p.tokens))
    return out


def _similarity(a, b, w):
    return {h: compare(a[h], b[h], w) for h in a if h in b}


def _cpu(data, w, split, batch_docs):
    from .fliessgleichgewicht_vorprobe import probe
    result = dict(support=_support(data), hashes=data.hashes, checks=data.checks, study={}, recurrence={},
                  predictions={k: {} for k in PREDICTIONS}, three_seeds={}, selection={}, prior=probe(data, batch_docs))
    predictions = result["predictions"]
    contrasts, traces = {}, {}
    missing = np.full(len(w), np.nan)
    for s in SEEDS:
        record = result["study"][s] = {a: {} for a in BUDGET}
        result["selection"][s] = []
        for side in SIDES:
            cells = {}
            for arm in BUDGET:
                summary, current, sig, choices, v11, v13 = analyse_side(data, s, arm, side, w, split)
                record[arm][side] = summary
                cells[arm] = current
                traces[s, arm, side] = sig
                if arm == "A2":
                    result["selection"][s].extend(choices)
                    contrasts[s, side, "V11"] = v11
                    contrasts[s, side, "V13"] = v13
                    inside, outside = [current.get(k, {}).get("all", {}).get("own", missing)
                                       for k in ("wortinneres", "ausserhalb")]
                    contrasts[s, side, "V9"] = (inside-outside) * (1 if side == "q" else -1)
                    for metric in ("own", "over_mix"):
                        predictions["V10"][f"{s}/{side}/{metric}"] = interval(
                            current["alle"].get("dense", {}).get(metric, missing))
            diffs = {}
            for name, scopes in cells["A2"].items():
                diffs[name] = {}
                for scope, pair in scopes.items():
                    other = cells["A2dense"].get(name, {}).get(scope, {})
                    diffs[name][scope] = interval(pair["own"] - other.get("own", missing))
            record.setdefault("path", {})[side] = dict(
                a2_minus_dense_start=diffs, parts=_similarity(traces[s, "A2", side], traces[s, "A2dense", side], w))
    for arm in BUDGET:
        for side in SIDES:
            runs = [traces[s, arm, side] for s in SEEDS]
            result["three_seeds"][f"{arm}/{side}"] = {
                h: recurrence([v[h] for v in runs], w) for h in runs[0] if all(h in v for v in runs)}
            for s, t in combinations(SEEDS, 2):
                result["recurrence"][f"{arm}/{side}/{s}-{t}"] = _similarity(
                    traces[s, arm, side], traces[t, arm, side], w)
    for side in SIDES:
        predictions["V9"][side] = interval(np.mean([contrasts[s, side, "V9"] for s in SEEDS], 0))
    for name in ("V11", "V13"):
        predictions[name]["mean"] = interval(np.mean([contrasts[s, k, name] for s in SEEDS for k in SIDES], 0))
    return result


def _effects(data, result, w, batch):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    effects, values = {}, []
    if any(result["selection"].values()):
        data.model.to(device)
        data.adapter.to(device)
    for seed in SEEDS:
        log(f"KA/KN {seed} on {device}")
        effects[seed], v = measure_effects(data.model, data.adapter, data.weights[seed, "A2"].to(device),
                                           data.ids[1024], result["selection"][str(seed)], w[1:],
                                           seed=seed, batch=batch, reference=data.reference.get(seed))
        values.append(v)
    result["effects"] = effects
    result["effects_device"] = device
    result["predictions"]["V12"] = dict(mean=interval(np.mean(values, 0)))


def run(out, data_root=None, phase="all", batch_docs=2, batch_effects=1):
    """Persist predictions before opening the grid, even on a failed or resumed run."""
    from .fliessgleichgewicht_bericht import render, plot

    start = time.monotonic()
    dest = Path(out) / DEST
    dest.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(dest)
    plan = protocol()
    ledger.append("vorhersagen", plan=plan, phase=phase, provenance=provenance(),
                  batch_docs=batch_docs, batch_effects=batch_effects)
    digest = ledger.head
    if phase == "plan":
        return digest
    cpu_file = dest / "cpu.json"
    summary, report, image = [dest / name for name in ("summary.json", "bericht.md", "zustandskarte.png")]
    try:
        with inputs(Path(out), data_root, batch_docs, capture=phase != "wirkung") as data:
            w, split = _weights(len(data.ids[0]), data.cfg.eval.bootstrap_seed)
            if phase != "wirkung":
                cpu = _cpu(data, w, split, batch_docs)
                cpu.update(exploratory=True, plan=plan, plan_sha256=digest, cpu_seconds=time.monotonic()-start)
                write_json(cpu_file, cpu)
                ledger.append("cpu", plan_sha256=digest, sha256=sha256_file(cpu_file))
                del cpu
            previous = ledger.get("cpu")
            if not previous or sha256_file(cpu_file) != previous[-1]["sha256"]:
                raise ValueError("Missing or changed CPU result")
            result = read_json(cpu_file)
            if result["plan"] != plan or result["hashes"] != data.hashes:
                raise ValueError("Inputs or plan changed, rerun CPU selection")
            if phase != "cpu":
                _effects(data, result, w, batch_effects)
        result.update(phase=phase, run_sha256=digest, decisions={k: decision(v) for k, v in result["predictions"].items()},
                      elapsed_seconds=time.monotonic()-start, peak_cuda_bytes=(
                          torch.cuda.max_memory_allocated() if result.get("effects_device") == "cuda" else None))
        write_json(summary, result)
        result = read_json(summary)
        plot(result, image)
        atomic_write_text(report, render(result))
        ledger.append("abschluss", plan_sha256=digest, files={p.name: sha256_file(p) for p in (summary, image, report)})
        log(f"Done: {report}")
        return result
    except Exception as exc:
        ledger.append("abbruch", plan_sha256=digest, error=type(exc).__name__)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--phase", choices=("plan", "cpu", "wirkung", "all"), default="all")
    parser.add_argument("--batch-docs", type=int, default=2)
    parser.add_argument("--batch-effects", type=int, default=1)
    args = parser.parse_args(argv)
    result = run(**vars(args))
    if args.phase == "plan":
        print(result)


if __name__ == "__main__":
    main()
