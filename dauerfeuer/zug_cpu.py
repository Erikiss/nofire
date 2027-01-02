"""Pool the Braille trials with paired seed resampling. No model training on import."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import stats, zug_braille, zug_pc
from .utils import atomic_write_text, read_json, sha256_file, write_json
from .zug import CHECKS, HEAD, cpu_result, predictions
from .zug_stats import REPS

SEEDS = range(5)
MODES = ("B", "K", "R", *(f"R_{i}" for i in range(1, 7)))
BASIC = ("B", "K", "lookup", "r2", "pull", "pull_pairs", "observed_cells")
EXTRA = ("kaleidoscope", "wrong_dots", "noncell", *MODES[2:])
GROUPS = ("input", "block1", "block2", "all")


def series(values, weights):
    x = np.asarray(values, dtype=float)
    if not np.isfinite(x).all():
        # A direction is undefined in a seed with a zero gradient. Never drop that seed.
        if any(value is None for value in values):
            return None
        raise ValueError("Nonfinite seed metric")
    point = x.mean(0)
    boot = stats.boot_mean(x, weights)
    lo, hi = np.quantile(boot, [.025, .975], axis=0)
    return dict(mean=point, lo=lo, hi=hi)


def load_trials(dest, allow_pending=False):
    records = {}
    for arm, beta in zug_braille.ARMS:
        key = f"{arm}_{beta:g}"
        trials = [read_json(dest / "braille" / f"{key}_{seed}.json") for seed in SEEDS]
        for seed, r in enumerate(trials):
            if (r["arm"], r["beta"], r["seed"], r["pull_pairs"]) != (arm, beta, seed, 36):
                raise ValueError(f"Wrong trial {key}/{seed}")
            if (len(set(map(tuple, r["heldout"]))) != 18 or len(r["pair_hits"]) != 18 or
                    r["heldout"] != records.get("soft_0", trials)[seed]["heldout"] or
                    not np.isclose(np.mean(r["pair_hits"]), r["kaleidoscope"])):
                raise ValueError(f"Unpaired holdout or inconsistent score in {key}/{seed}")
        records[key] = trials
    for arm in zug_pc.ARMS:
        trials = []
        for seed in SEEDS:
            path = dest / "pc" / f"{arm}_{seed}.json"
            if allow_pending and not path.is_file():
                continue
            r = read_json(path)
            if (r["arm"], r["seed"]) != (arm, seed):
                raise ValueError(f"Wrong PC trial {arm}/{seed}")
            trials.append(r)
        records[arm] = trials
    return records


def pending_trials(records):
    pending = {}
    for arm in zug_pc.ARMS:
        seeds = [r["seed"] for r in records[arm]]
        if seeds != sorted(set(seeds) & set(SEEDS)) or any(r["arm"] != arm for r in records[arm]):
            raise ValueError(f"Invalid PC trials for {arm}")
        if seeds != list(SEEDS):
            if arm in ("bp", "balanced", "full12", "small12"):
                raise ValueError(f"Missing V39 trials for {arm}")
            pending[arm] = sorted(set(SEEDS) - set(seeds))
    return pending


def complete(dest, device):
    """Keep the verified CPU trials and resume only missing supplementary runs."""
    reference = cpu_result()
    records = read_json(CHECKS / "teil1_seeds.json")
    folder = dest / "pc"
    folder.mkdir(parents=True, exist_ok=True)
    for arm, seeds in pending_trials(records).items():
        for seed in seeds:
            zug_pc.run(folder, seed, arm, reference["sequences"], reference["epochs"], device)
            records[arm].append(read_json(folder / f"{arm}_{seed}.json"))
        records[arm].sort(key=lambda row: row["seed"])
    return records


def decisions(braille, pc):
    baseline = braille["soft_0"]

    def qualifies(key):
        v = braille[key]
        return (v["kaleidoscope"]["mean"] >= .50 and
                all(v[m]["mean"] + .01 >= baseline[m]["mean"] for m in MODES))

    beta = [b for a, b in zug_braille.ARMS if a == "soft" and 0 < b <= 10 and qualifies(f"soft_{b:g}")]
    sham = [b for b in (1, 10) if qualifies(f"sham_{b}")]
    v38 = bool(beta) and not sham
    bp = pc["bp"]["lookup"]["mean"]
    ratios = {a: pc[a]["lookup"]["mean"] / bp for a in ("balanced", "full12", "small12")}
    v39 = ratios["balanced"] >= .9 and max(ratios["full12"], ratios["small12"]) <= 2 / 3
    labels = {"V38": "trifft zu" if v38 else "verfehlt", "V39": "trifft zu" if v39 else "verfehlt"}

    def best(kind):
        candidates = {b: braille[f"{a}_{b:g}"]["kaleidoscope"]["mean"]
                      for a, b in zug_braille.ARMS if a == kind and 0 < b <= 10}
        strength = max(candidates, key=candidates.get)
        return f"{_num(100 * candidates[strength], 2)} % bei β = {str(strength).replace('.', ',')}"

    soft = "mindestens eine" if beta else "keine"
    control = "mindestens eine" if sham else "keine"
    text = [f"V38. Die höchste Trefferquote bis β = 10 beträgt mit weichem Zug {best('soft')}, "
            f"beim Scheincode {best('sham')}. Beim echten Code erfüllt {soft} Stufe beide Bedingungen "
            f"(50 % Treffer und höchstens ein Prozentpunkt Verlust je Modus), beim Scheincode {control}.",
            f"V39. Die Lookup-Korrelation relativ zu Backprop beträgt bei Variante b "
            f"{_num(ratios['balanced'], 6)}. Bei a mit K = 12 beträgt sie {_num(ratios['full12'], 6)} "
            f"(volle Vorgabe) und {_num(ratios['small12'], 6)} (kleiner Stups). "
            "Gefordert waren mindestens 0,9 für b und höchstens zwei Drittel für a."]
    return labels, text


def target_audit(records, weights):
    """Post hoc only. A novel letter-dot pair can lead to a familiar cell."""
    masks = []
    for seed in SEEDS:
        corpus = zug_braille.data(seed)
        labels = [[chr(ord("a") + i), d + 1] for i, d in corpus.heldout.tolist()]
        for arm, beta in zug_braille.ARMS:
            if labels != records[f"{arm}_{beta:g}"][seed]["heldout"]:
                raise ValueError("The recorded letter-dot split cannot be reproduced")
        targets = corpus.probe_y.view(18, -1)[:, 0].numpy()
        masks.append(np.isin(targets, np.unique(corpus.y.numpy())))
    seen = np.stack(masks)
    out = {}
    for arm, beta in zug_braille.ARMS:
        key = f"{arm}_{beta:g}"
        hits = np.array([r["pair_hits"] for r in records[key]])
        out[key] = {}
        for k, mask in (("seen", seen), ("unseen", ~seen)):
            numerator = (mask * hits).sum(1)
            n = mask.sum(1)
            boot = stats.boot_ratio(numerator, n, weights)
            lo, hi = np.quantile(boot, [.025, .975]) if np.isfinite(boot).all() else (None, None)
            out[key][k] = dict(mean=float(numerator.sum() / n.sum()), lo=lo, hi=hi)
    return dict(by_arm=out, unseen_by_seed=(~seen).sum(1), seen=seen)


def aggregate(records, reps=REPS, allow_pending=False):
    pending = pending_trials(records)
    if pending and not allow_pending:
        raise ValueError(f"Missing PC trials: {pending}")
    weights = stats.bootstrap_weights(len(SEEDS), reps, seed=0)
    braille, pc = {}, {}
    schedule = {(r["sequences"], r["epochs"]) for a in zug_pc.ARMS for r in records[a]}
    if len(schedule) != 1:
        raise ValueError("Mixed PC schedules")
    sequences, epochs = schedule.pop()
    for arm, beta in zug_braille.ARMS:
        key = f"{arm}_{beta:g}"
        trials = records[key]
        braille[key] = {m: series([r[m] for r in trials], weights) for m in (*BASIC, *EXTRA)}
        if arm == "hard" and braille[key]["kaleidoscope"]["mean"] < .9:
            raise ValueError("Hard-cone control failed")
        braille[key]["gain"] = series([r["kaleidoscope"] - b["kaleidoscope"]
                                       for r, b in zip(trials, records["soft_0"])], weights)
    for key in zug_pc.ARMS:
        if key in pending:
            continue
        trials = records[key]
        pc[key] = {m: series([r["metrics"][m] for r in trials], weights) for m in BASIC}
        pc[key]["lookup_delta"] = series([r["metrics"]["lookup"] - b["metrics"]["lookup"]
                                         for r, b in zip(trials, records["bp"])], weights)
    trajectory = []
    for epoch in range(epochs + 1):
        rows = [r["trajectory"][epoch] for r in records["bp"]]
        if any(r["epoch"] != epoch for r in rows):
            raise ValueError("Unpaired trajectory")
        if epoch == 0 and not all(r["cosine"]["balanced"]["all"] > .99 for r in rows):
            raise ValueError("Initial gradient control failed")
        cosines = {a: {g: series([r["cosine"][a][g] for r in rows], weights) for g in GROUPS}
                   for a in zug_pc.ARMS if a != "bp"}
        trajectory.append(dict(epoch=epoch, gains=series([r["gains"] for r in rows], weights), cosine=cosines))
    labels, explanations = decisions(braille, pc)
    devices = [r.get("device", "cpu") for arm in zug_pc.ARMS for r in records[arm]]
    return dict(ledger=HEAD, reps=reps, seeds=list(SEEDS), sequences=sequences, epochs=epochs,
                pending=pending, pc_devices={d: devices.count(d) for d in sorted(set(devices))},
                predictions=labels, decisions=explanations, braille=braille, pc=pc, trajectory=trajectory)


def _num(x, places=4):
    return f"{x:.{places}f}".replace(".", ",")


def _ci(s, places=4):
    if s is None:
        return "–"
    return f"{_num(s['mean'], places)} [{_num(s['lo'], places)} bis {_num(s['hi'], places)}]"


def _label(key):
    if "_" in key:
        arm, beta = key.split("_")
        return {"soft": "weich", "hard": "hart", "sham": "Schein"}[arm] + " " + beta.replace(".", ",")
    if key == "balanced":
        return "b, K = 50"
    if key == "bp":
        return "Backprop"
    return "a, " + key.replace("full", "voll, K = ").replace("small", "Stups, K = ")


def _table(rows, keys, names, places=4):
    yield "| Arm | " + " | ".join(names) + " |"
    yield "|---|" + "---:|" * len(keys)
    for key, r in rows.items():
        yield f"| {_label(key)} | " + " | ".join(_ci(r[k], places) for k in keys) + " |"


def markdown(data):
    a, b = data["braille"], data["pc"]
    hard = [a[f"hard_{i}"]["kaleidoscope"]["mean"] for i in (0, 10)]
    counts = data["target_audit"]["unseen_by_seed"]
    start = data["trajectory"][0]["cosine"]["balanced"]["all"]
    end = data["trajectory"][-1]["cosine"]
    coverage = [", ".join(f"{n} Läufe auf {device.upper()}" for device, n in data["pc_devices"].items()) + "."]
    if data["pending"]:
        missing = sum(map(len, data["pending"].values()))
        coverage += [f"Noch ausstehend sind {missing} Trainingsläufe. Die Tabellen enthalten nur "
                     "vollständige Fünfergruppen. Für V39 und die Gradienten aller K liegen alle Seeds vor.",
                     "", "| Arm | Fehlende Seeds |", "|---|---|"]
        coverage.extend(f"| {_label(arm)} | {', '.join(map(str, seeds))} |"
                        for arm, seeds in data["pending"].items())

    def epoch(row):
        cells = [_num(row["cosine"][a]["all"]["mean"], 6) for a in ("full12", "small12", "balanced")]
        cells.append(_num(row["gains"]["mean"][3], 3))
        return f"| {row['epoch']} | " + " | ".join(cells) + " |"

    lines = ["# Punkt und Zug im Braille-Modell", "", "Explorativ. Das Studienurteil bleibt „nicht entscheidbar“.", ""]
    for v, explanation in zip(("V38", "V39"), data["decisions"]):
        lines += [f"**{v} – {data['predictions'][v]}.** {explanation[5:]}", ""]
    lines += [f"Beide harten Kegel bestehen die 90-%-Kontrolle mit {_num(100 * hard[0], 2)} % "
              f"und {_num(100 * hard[1], 2)} %. Der Anfangskosinus von b beträgt {_ci(start, 8)}.",
              "", "![Trefferquote, Eingriff und Gradienten](teil1.png)", "",
              f"Mittel und 95-%-Perzentilintervalle aus {data['reps']} gepaarten Ziehungen der fünf Seeds. "
              "Die Intervalle beschreiben die Streuung dieser Seeds. Die Wörter und Positionen bilden keine "
              "zusätzlichen unabhängigen Wiederholungen.", "",
              "## Zurückgehaltene Paare", "",
              f"Das R² der Zellzentroide beträgt bei β = 0 {_num(a['soft_0']['r2']['mean'], 3)} "
              f"und bei β = 10 {_num(a['soft_10']['r2']['mean'], 3)}. "
              f"Auf unbekannten Paaren entfallen bei β = 10 {_num(100 * a['soft_10']['noncell']['mean'], 2)} % "
              "der Ausgaben auf Symbole außerhalb der 64 Zellen. Diese zählen als Fehltreffer, "
              "bei der Punktdistanz als leere Zelle. Die Distanz hängt daher auch von der Ausgabetreue ab.",
              "", "Δ ist die gepaarte Differenz zum weichen Arm bei β = 0. R umfasst alle sechs Punkte. "
              "Alle Genauigkeiten in den Tabellen sind Anteile.",
              "", *_table(a, ("kaleidoscope", "gain", "wrong_dots", "noncell"),
                           ("Treffer", "Δ Treffer", "Falsche Punkte", "Keine Zelle")), "",
              *_table(a, ("B", "K", "R", "r2", "lookup"), ("B", "K", "R", "R²", "Lookup")), "",
              "### Genauigkeit je hinzugefügtem Punkt", "",
              *_table(a, MODES[3:], MODES[3:]), "",
              "### Bekannte und neue Zielzellen", "",
              f"Nachträglich aufgeteilt. Bei {int(np.sum(counts))} der 90 Paare über die fünf Seeds war "
              f"die Zielzelle im gesamten Training unbekannt (je Seed {' / '.join(map(str, counts))}). "
              "Bei den übrigen Paaren kam das Ziel in anderen Aufgaben oder Paaren vor. Die Trefferquoten "
              "gewichten die Paare gleich. Die Intervalle ziehen weiterhin ganze Seeds. "
              "Diese Aufteilung geht nicht in V38 ein.", "",
              *_table(data["target_audit"]["by_arm"], ("seen", "unseen"), ("Bekannte Zelle", "Neue Zelle")), "",
              "## Predictive Coding", "",
              f"Separater B/K-Versuch mit {data['sequences']} Folgen und {data['epochs']} Epochen je Arm. "
              "Für diese kürzere Trainingsdauer beschreibt der Vergleich nur den frühen Lernverlauf. "
              "Der Backprop-Vergleich verwendet dieselben Wörter und dieselbe Zahl von Updates.",
              "", *coverage, "", *_table(b, ("B", "K", "r2", "lookup", "lookup_delta"),
                           ("B", "K", "R²", "Lookup", "Δ Lookup zu Backprop"), 6),
              "", "### Gradienten auf dem Backprop-Pfad", "",
              "Die ersten drei Spalten nach der Epoche zeigen den mittleren Kosinus zum Backprop-Gradienten "
              "über alle drei Parametergruppen. Die letzte Spalte zeigt die Verstärkung der zweiten Attention.",
              "", "| Epoche | a voll, K = 12 | a Stups, K = 12 | b | Verstärkung |",
              "|---:|---:|---:|---:|---:|", *(epoch(row) for row in data["trajectory"]), "",
              "Es folgen die mittleren Kosinuswerte bei der letzten Messung. Bei einem Nullgradienten bleibt der Kosinus "
              "undefiniert. Alle Epochen, sechs Verstärkungen, Kosinuswerte und Intervalle stehen in "
              "[teil1.json](teil1.json).", "",
              *_table(end, GROUPS, ("Eingang", "Block 1", "Block 2", "Gesamt"), 6), "",
              "## Zug am fertigen Netz", "",
              "Trefferanteil nach Addition der geschätzten Punktrichtung. Die vollständigen Kurven in Schritten "
              "von 0,1 stehen in der JSON-Datei. In Teil 1b sind nur Übergänge zwischen Buchstabenzellen prüfbar.",
              "", "| Arm | 0 | 0,5 | 1 | 1,5 | 2 |", "|---|---:|---:|---:|---:|---:|"]
    for key, r in {**a, **b}.items():
        lines.append(f"| {_label(key)} | " + " | ".join(
            _ci({k: x[i] for k, x in r["pull"].items()}, 3) for i in range(0, 21, 5)) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--seeds-file", type=Path)
    mode.add_argument("--complete-on", choices=("cpu", "cuda"))
    parser.add_argument("--allow-pending", action="store_true",
                        help="Omit incomplete supplementary PC arms from the training tables")
    args = parser.parse_args()
    predictions()
    dest = args.out / "explorativ" / "zug"
    if args.complete_on:
        import torch
        torch.set_num_threads(1)
        raw = complete(dest, args.complete_on)
    else:
        raw = read_json(args.seeds_file) if args.seeds_file else load_trials(dest, args.allow_pending)
    result = aggregate(raw, allow_pending=args.allow_pending)
    if args.complete_on:
        reference = cpu_result()
        if result["predictions"] != reference["predictions"] or result["decisions"] != reference["decisions"]:
            raise ValueError("Supplement changed V38 or V39")
        result["source_sha256"] = reference["seeds_sha256"]
    result["target_audit"] = target_audit(raw, stats.bootstrap_weights(len(SEEDS), REPS, seed=0))
    write_json(dest / "teil1_seeds.json", raw)
    result["seeds_sha256"] = sha256_file(dest / "teil1_seeds.json")
    write_json(dest / "teil1.json", result)
    atomic_write_text(dest / "teil1.md", markdown(result))
    from .zug_plot import plot
    plot(result, dest / "teil1.png")


if __name__ == "__main__":
    main()
