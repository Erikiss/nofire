"""Redraw the random readers behind V9, V10 and the condition map. Fixed before the grid run.

    python -m dauerfeuer.stroemung_panels --out OUT [--data-root DATA] [--jobs N]

The frozen run compares A2 with one random panel per head and side. Its document intervals hold
that panel fixed. Between two random panels, where the true difference is zero, such an interval
excludes zero in 44 to 91 % of the cases instead of 5 % (docs/fliessgleichgewicht_rueckgabe.md).
Here every document draw also draws the panel. The rule for the intervals is the same. V9 to V13,
their numbers and their decisions stay as they are. Run it after the frozen CPU phase. A killed
run loses only the tasks under way.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np

from . import fliessgleichgewicht as study
from .communities_io import Ledger
from .entropie_report import _table
from .entropie_stats import SIDES, draws, interval
from .fliessgleichgewicht_bericht import SIDENAME, _label
from .fliessgleichgewicht_io import inputs
from .fliessgleichgewicht_mass import Lag, Pairs, cross, match
from .stroemung_lauf import default_jobs, forked, interim, kept, more_torch_threads
from .utils import atomic_write_text, log, provenance, read_json, sha256_file, write_json

NAME = "zufallsgruppen"
MAP_PANELS, DENSE_PANELS, WINDOW, GIB_PER_TASK = 8, 40, 1024, 2
RULES = {
    "V9": "Wie V9. Die Zufallsgruppe jedes Seeds wird je Ziehung aus acht neu gelost, für beide Bedingungen dieselbe.",
    "V9 dicht": "Derselbe Kontrast nur für den dichten Block. Nicht Teil der festgeschriebenen Vorhersage.",
    "V10": "Wie V10, zwölf Kontraste. Zufallsgruppe und Mischgruppe werden je Ziehung aus je vierzig neu gelost.",
    "V11": "Wie V11, gleiches Gewicht je Head, Seite und Seed. Die Ziehungen losen die Heads neu, jeweils mit allen "
           "Seiten und Seeds, nicht die Dokumente. Jeder Head hat eigene Zufallsgruppen.",
    "Karte": "Je Bedingung und Seite, der dichte Block und alle 128 Neuronen von A2, jeweils minus Zufallsgruppe, je "
             "Ziehung aus acht neu gelost. Eine Bedingung zählt als Strömung, wenn die Untergrenze in jedem der drei "
             "Seeds über null liegt.",
}
_shared = {}


def protocol():
    return dict(rules=RULES, rule=study.RULE, map_panels=MAP_PANELS, dense_panels=DENSE_PANELS, window=WINDOW,
                reps=study.REPS, seeds=list(study.SEEDS), spread="distance to the mean of n panels times "
                "sqrt((n+1)/(n-1))", sha256=sha256_file(__file__))


def strengths(data, seed, side, panel, w):
    """Strength per condition and draw, all 128 neurons and the dense block, averaged over heads.

    ``panel`` None reads A2 itself. A number reads that panel of Gaussian directions, with the
    firing counts of A2 in every condition. Exactly the averaging of the frozen run."""
    masks, x = data.masks[seed, "A2", side], data.x[WINDOW]
    pairs = {k: Pairs(v) for k, v in data.conditions[WINDOW].items()}
    pairs = {k: p for k, p in pairs.items() if np.count_nonzero(p.n) >= 2}
    grams = {k: np.zeros((2, len(p.n), len(p.n))) for k, p in pairs.items()}
    for h, z in data.heads(seed, "A2", side):
        dense = np.flatnonzero(masks[h])
        if panel is not None:
            rng = np.random.default_rng([seed, SIDES.index(side), h, 29, panel])
            scores = x @ rng.standard_normal((masks.shape[1], x.shape[-1]), dtype=np.float32).T
        for name, p in pairs.items():
            columns = p.take(z[WINDOW])
            if panel is not None:
                columns = match(p.take(scores), (columns > 0).sum(0))
            lag = Lag(columns, p)
            grams[name][0] += lag.gram()
            if len(dense):
                grams[name][1] += lag.gram(dense)
    heads = len(masks), max(1, np.count_nonzero(masks.any(1)))
    return {k: np.stack([cross(g / n, pairs[k].n, w) for g, n in zip(grams[k], heads)]) for k in pairs}


def dense_nulls(data, seed, side, w):
    """The dense block with all pairs, read by many Gaussian panels and many mixtures of A2's own readers."""
    masks, x = data.masks[seed, "A2", side], data.x[WINDOW]
    p = Pairs(data.conditions[WINDOW]["alle"])
    readers = data.weights[seed, "A2"].side(side).W.numpy()
    grams = np.zeros((2, DENSE_PANELS, len(p.n), len(p.n)))
    for h, z in data.heads(seed, "A2", side):
        dense = np.flatnonzero(masks[h])
        if not len(dense):
            continue
        counts = (p.take(z[WINDOW][..., dense]) > 0).sum(0)
        unit = readers[h] / np.maximum(np.linalg.norm(readers[h], axis=1, keepdims=True), np.finfo(np.float32).tiny)
        for kind in (0, 1):
            rng = np.random.default_rng([seed, SIDES.index(side), h, 31, kind])
            v = rng.standard_normal((DENSE_PANELS, len(dense), unit.shape[1 - kind]), dtype=np.float32)
            v = v @ unit if kind else v
            for first in range(0, DENSE_PANELS, 8):  # one pass over all tokens for eight panels
                block = v[first:first + 8]
                scores = p.take(x @ block.reshape(-1, block.shape[-1]).T).reshape(-1, *block.shape[:2])
                for k in range(len(block)):
                    grams[kind, first + k] += Lag(match(scores[:, k], counts), p).gram()
    heads = max(1, np.count_nonzero(masks.any(1)))
    return np.stack([[cross(g / heads, p.n, w) for g in panels] for panels in grams])


def _task(seed, side, what):
    data, w = _shared["data"], _shared["w"]
    result = kept(_shared["folder"] / f"{seed}_{side}_{what}.pkl", lambda: (
        dense_nulls(data, seed, side, w) if what == "dense" else strengths(data, seed, side, what, w)))
    log(f"Panels {seed}/{side}: {'A2' if what is None else what}")
    return result


def redraw(panels, rng):
    """[panel, draw] to [draw]: a new panel in every draw. The first entry is the mean over all panels.

    A2 is one more draw next to n panels, so its distance to their mean varies by (n+1)/n of the variance
    between panels. Drawing from the n panels themselves yields only (n-1)/n. The factor makes up for it."""
    n, reps = panels.shape
    mean = panels.mean(0)
    out = mean + np.sqrt((n + 1) / (n - 1)) * (panels[rng.integers(n, size=reps), np.arange(reps)] - mean)
    out[0] = mean[0]
    return out


def evaluate(real, panels, dense):
    """Contrasts and map from the strengths per draw. Keys are (seed, side) and, for panels, the number."""
    rng = np.random.default_rng(37)
    seeds, contrasts = study.SEEDS, {"V9": {}, "V9 dicht": {}, "V10": {}}
    for i, number in enumerate(("V9", "V9 dicht")):
        for side, sign in (("q", 1), ("k", -1)):
            total = []
            for s in seeds:
                a, b = [real[s, side].get(c) for c in ("wortinneres", "ausserhalb")]
                if a is None or b is None:
                    total.append(np.full(study.REPS + 1, np.nan))
                    continue
                null = np.stack([p["wortinneres"][i] - p["ausserhalb"][i] for p in panels[s, side]])
                total.append(sign * (a[i] - b[i] - redraw(null, rng)))
            contrasts[number][side] = interval(np.mean(total, 0))
    for s in seeds:
        for side in SIDES:
            block = real[s, side]["alle"][1]
            for null, metric in zip(dense[s, side], ("own", "over_mix")):
                row = interval(block - redraw(null, rng))
                if row:
                    row.update(above=int((null[:, 0] < block[0]).sum()), panels=len(null), panel_sd=float(null[:, 0].std(ddof=1)))
                contrasts["V10"][f"{s}/{side}/{metric}"] = row
    table = {}
    for side in SIDES:
        for name in real[seeds[0], side]:
            for i, scope in enumerate(("all", "dense")):
                own = [real[s, side][name][i] - redraw(np.stack([p[name][i] for p in panels[s, side]]), rng)
                       for s in seeds if name in real[s, side]]
                if len(own) < len(seeds):
                    continue
                rows = [interval(v) for v in own]
                table.setdefault(scope, {}).setdefault(side, {})[name] = dict(
                    mean=interval(np.mean(own, 0)), seeds=rows, flows=study.decision(dict(enumerate(rows))) == "bestätigt",
                    below=all(r and r["n_boot"] >= 1900 and r["hi"] < 0 for r in rows))
    return contrasts, table


def heads_v11(cpu):
    """V11 over heads. Every head searched its own random readers, so heads carry the lottery."""
    values = {}
    for s in cpu["study"].values():
        for side in SIDES:
            for h in s["A2"][side]["heads"]:
                if (h.get("parts") or {}).get("v11"):
                    values.setdefault(h["head"], []).append(h["parts"]["v11"]["value"])
    if not values:
        return None
    total, count = (np.array([f(v) for v in values.values()], float) for f in (sum, len))
    n = len(total)
    picks = np.vstack([np.arange(n), np.random.default_rng(41).integers(n, size=(study.REPS, n))])
    return interval(total[picks].sum(1) / count[picks].sum(1))


def _check(cpu, real):
    """The strengths of A2 must be those of the frozen run."""
    for (seed, side), conditions in real.items():
        frozen = cpu["study"][str(seed)]["A2"][side]["windows"][str(WINDOW)]["all"]
        for name, values in conditions.items():
            for scope, v in zip(("all", "dense"), values):
                stored = (frozen.get(name, {}).get(scope) or {}).get("strength")
                if stored and not np.isclose(v[0], stored["value"], rtol=1e-6, atol=1e-12):
                    raise ValueError(f"Strength differs from the frozen run for {seed}/{side}/{name}/{scope}")


def _short(r):
    return "–" if not r else "{} [{} bis {}]".format(*(f"{r[k]:.2g}".replace(".", ",") for k in ("value", "lo", "hi")))


def _contrast(name):
    """Seed/side/control in words."""
    words = {"own": "gegen Zufallsrichtungen", "over_mix": "gegen Mischungen", "heads": "alle Heads", **SIDENAME}
    return ", ".join(words.get(part, f"Seed {part}") for part in name.split("/"))


def render(result):
    frozen, ours, table = result["frozen_decisions"], result["decisions"], result["map"]
    groups = (("dense", "Dauerfeuer"), ("all", "alle 128"))
    lines = ["# Ergänzung: Zufallsgruppen je Ziehung neu gelost", ""]
    for scope, title in (("dense", "Das Dauerfeuer von A2 (dichter Block)"), ("all", "Die Gesamtheit der 128 Neuronen je Head")):
        for side in SIDES:
            rows = table.get(scope, {}).get(side, {})
            names = [_label(k) for k, r in rows.items() if r["flows"]]
            lines.append(f"- {title} strömt bei {SIDENAME[side]} in {len(names)} von {len(rows)} Bedingungen in allen drei "
                         "Seeds stärker als Zufallsgruppen" + (": " + ", ".join(names) if names else "") + ".")
    lines += ["", "Der festgeschriebene Lauf vergleicht A2 je Head und Seite mit einer einzigen Zufallsgruppe, und seine "
              "Intervalle erfassen nur die Dokumente. Hier lost jede Ziehung auch die Zufallsgruppe neu. Die Urteile des "
              "festgeschriebenen Laufs bleiben stehen. Weichen beide ab, trägt der Befund nicht über das Los der "
              "Zufallsgruppe hinaus.", ""]
    order = sorted(ours, key=lambda k: (int(k[1:].split()[0]), k))
    _table(lines, ["Nr.", "Festgeschrieben", "Mit neu geloster Gruppe", "Regel"],
           [(k, frozen.get(k, "–"), ours[k], RULES[k]) for k in order])
    rows = []
    for k, cells in ((k, result["predictions"][k]) for k in order):
        for name, r in cells.items():
            rank = f"{r['above']} von {r['panels']}" if r and "above" in r else "–"
            rows.append((k, _contrast(name), _short(r), rank))
    _table(lines, ["Nr.", "Kontrast", "Schätzung mit 95-%-Intervall", "Über wie vielen Gruppen"], rows)
    lines += ["## Karte der Bedingungen", "", "Eigene Strömung von A2, Fenster 1024, Mittel der drei Seeds. Dauerfeuer ist "
              "der dichte Block. Plus: Untergrenze in jedem Seed über null. Minus: Obergrenze in jedem Seed unter null.", ""]

    def cell(r):
        return _short(r and r["mean"]) + (" +" if r and r["flows"] else " −" if r and r["below"] else "")

    columns = [(scope, side) for scope, _ in groups for side in SIDES]

    def strongest(k):  # all pairs first, then by the stronger side of the dense block
        cells = [table.get("dense", {}).get(s, {}).get(k) for s in SIDES]
        return k != "alle", -max([r["mean"]["value"] for r in cells if r and r["mean"]], default=-np.inf)

    names = sorted({k for scope, side in columns for k in table.get(scope, {}).get(side, {})}, key=strongest)
    _table(lines, ["Bedingung", *(f"{SIDENAME[side]}, {title}" for _, title in groups for side in SIDES)],
           [(_label(k), *(cell(table.get(scope, {}).get(side, {}).get(k)) for scope, side in columns)) for k in names])
    return "\n".join(lines) + "\n"


def done(dest):
    file, entries = dest / f"{NAME}.json", Ledger(dest).get("ergaenzung")
    if not (entries and file.exists() and (dest / f"{NAME}.md").exists() and sha256_file(file) == entries[-1]["sha256"]):
        return False
    stored = read_json(file)
    return stored["plan"] == protocol() and stored["cpu_sha256"] == sha256_file(dest / "cpu.json")


def run(out, data_root=None, jobs=None):
    start, dest = time.monotonic(), Path(out) / study.DEST
    ledger = Ledger(dest)
    entries = ledger.get("cpu")
    if not entries or sha256_file(dest / "cpu.json") != entries[-1]["sha256"]:
        raise ValueError("Missing or changed CPU result, run the frozen CPU phase first")
    ledger.append("ergaenzung_plan", plan=protocol(), provenance=provenance())
    for suffix in ("json", "md"):  # what is there belongs to an older CPU phase or plan
        (dest / f"{NAME}.{suffix}").unlink(missing_ok=True)
    cpu = read_json(dest / "cpu.json")
    tasks = [(s, side, what) for what in (None, "dense", *range(MAP_PANELS)) for s in study.SEEDS for side in SIDES]
    jobs = jobs or default_jobs(len(tasks), GIB_PER_TASK)
    with inputs(Path(out), data_root, 2, capture=True) as data:
        if data.hashes != cpu["hashes"]:
            raise ValueError("Inputs changed since the frozen CPU phase")
        n = len(data.ids[WINDOW])
        w = (draws(n, study.REPS, data.cfg.eval.bootstrap_seed) * n).round()
        log(f"{len(tasks)} panel tasks, {jobs} at a time")
        with interim(dest, NAME, protocol(), data.hashes) as folder:
            _shared.update(data=data, w=w, folder=folder)
            try:
                with forked(jobs) as pool:
                    results = dict(zip(tasks, pool.map(_task, *zip(*tasks))))
            finally:
                _shared.clear()
    keys = [(s, side) for s in study.SEEDS for side in SIDES]
    real = {k: results[(*k, None)] for k in keys}
    _check(cpu, real)
    predictions, table = evaluate(real, {k: [results[(*k, i)] for i in range(MAP_PANELS)] for k in keys},
                                  {k: results[(*k, "dense")] for k in keys})
    predictions["V11"] = {"heads": heads_v11(cpu)}
    result = dict(exploratory=True, plan=protocol(), cpu_sha256=sha256_file(dest / "cpu.json"), predictions=predictions,
                  decisions={k: study.decision(v) for k, v in predictions.items()}, map=table,
                  frozen_decisions={k: study.decision(v) for k, v in cpu["predictions"].items()},
                  seconds=time.monotonic() - start, jobs=jobs)
    write_json(dest / f"{NAME}.json", result)
    atomic_write_text(dest / f"{NAME}.md", render(read_json(dest / f"{NAME}.json")))
    ledger.append("ergaenzung", sha256=sha256_file(dest / f"{NAME}.json"))
    log(f"Done: {dest / NAME}.md")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--jobs", type=int, help="tasks at the same time, by default from free cores and memory")
    parser.add_argument("--resume", action="store_true", help="keep a finished supplement")
    args = parser.parse_args(argv)
    if args.jobs is not None and args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.resume and done(args.out / study.DEST):
        log("Keeping the finished supplement")
        return
    run(args.out, args.data_root, args.jobs)


if __name__ == "__main__":
    more_torch_threads()
    main()
