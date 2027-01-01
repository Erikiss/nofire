"""Pool the CPU trials with paired seed resampling. No model training on import."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import stats, zug_braille, zug_pc
from .utils import atomic_write_text, read_json, sha256_file, write_json
from .zug import HEAD, predictions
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


def load_trials(dest):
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
        trials = [read_json(dest / "pc" / f"{arm}_{seed}.json") for seed in SEEDS]
        for seed, r in enumerate(trials):
            if (r["arm"], r["seed"]) != (arm, seed):
                raise ValueError(f"Wrong PC trial {arm}/{seed}")
        records[arm] = trials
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

    def betas(seq):
        return " / ".join(f"{b:g}".replace(".", ",") for b in seq) or "keine"

    text = [f"V38. Beim echten Code erreichen folgende β-Stufen bis 10 die Schwelle von 50 % bei höchstens "
            f"einem Prozentpunkt Verlust je Modus gegenüber β = 0 — {betas(beta)}. "
            f"Beim Scheincode qualifizieren sich {betas(sham)}.",
            f"V39. Die Lookup-Korrelation relativ zu Backprop beträgt bei Variante b "
            f"{_num(ratios['balanced'], 6)}, bei a mit K = 12 beträgt sie {_num(ratios['full12'], 6)} "
            f"(volle Vorgabe) und {_num(ratios['small12'], 6)} (kleiner Stups)."]
    return labels, text


def aggregate(records, reps=REPS):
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
    return dict(ledger=HEAD, reps=reps, seeds=list(SEEDS), sequences=sequences, epochs=epochs,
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
    start = data["trajectory"][0]["cosine"]["balanced"]["all"]
    end = data["trajectory"][-1]["cosine"]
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
              "Δ gibt den Unterschied zur weichen Variante bei β = 0 an. R umfasst alle sechs Punkte.",
              "", *_table(a, ("kaleidoscope", "gain", "wrong_dots", "noncell"),
                           ("Treffer", "Δ Treffer", "Falsche Punkte", "Keine Zelle")), "",
              *_table(a, ("B", "K", "R", "r2", "lookup"), ("B", "K", "R", "R²", "Lookup")), "",
              "### Genauigkeit je hinzugefügtem Punkt", "",
              *_table(a, MODES[3:], MODES[3:]), "",
              "## Predictive Coding", "",
              f"Separater B/K-Versuch mit {data['sequences']} Folgen und {data['epochs']} Epochen je Arm. "
              "Für diese kürzere Trainingsdauer beschreibt der Vergleich nur den frühen Lernverlauf. "
              "Der Backprop-Vergleich verwendet dieselben Wörter und dieselbe Zahl von Updates.",
              "", *_table(b, ("B", "K", "r2", "lookup", "lookup_delta"),
                           ("B", "K", "R²", "Lookup", "Δ Lookup zu Backprop"), 6),
              "", "### Gradienten auf dem Backprop-Pfad", "",
              "Mittlere Kosinuswerte bei der letzten Messung. Bei einem Nullgradienten bleibt der Kosinus "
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
    parser.add_argument("--seeds-file", type=Path)
    args = parser.parse_args()
    predictions()
    dest = args.out / "explorativ" / "zug"
    raw = read_json(args.seeds_file) if args.seeds_file else load_trials(dest)
    result = aggregate(raw)
    write_json(dest / "teil1_seeds.json", raw)
    result["seeds_sha256"] = sha256_file(dest / "teil1_seeds.json")
    write_json(dest / "teil1.json", result)
    atomic_write_text(dest / "teil1.md", markdown(result))
    from .zug_plot import plot
    plot(result, dest / "teil1.png")


if __name__ == "__main__":
    main()
