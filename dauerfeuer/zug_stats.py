"""Paired document contrasts and the preregistered exploratory questions V33–V37."""

from __future__ import annotations

import numpy as np

from . import stats
from .zug_measure import GROUPS, PARTS, count, dense_summary
from .zug_training_inputs import STRENGTHS

COMPARISONS = (("A3", "P0"), ("A2", "P0"), *((f"A4r{r}", f"P{r}") for r in (1, 2, 4, 8)))
SEEDS = (0, 1, 2)
REPS = 100_000


def interval(point, draws):
    lo, hi = np.quantile(draws, [.025, .975]) if np.isfinite(draws).all() else (None, None)
    return dict(mean=float(point), lo=lo, hi=hi)


def _metric(row, key, group):
    if key == "kn":
        return row[f"kn_{group}"]
    return row[key][:, GROUPS[group]].mean(1)


def _info(row, a1):
    out = dict(dense=dense_summary(row), count=count(row), groups={})
    for group in GROUPS:
        values = {k: _metric(row, k, group).mean() for k in ("ka", "kn", *PARTS, "null") if k in row or k == "kn"}
        values["gap"] = {k: _metric(a1, k, group).mean() - values[k] for k in ("ka", *PARTS) if k in row}
        out["groups"][group] = values
    return out


def contrast(x, y, weights):
    """Two arrays of shape [seed, document]. Keep paired seed means for the seed test."""
    diff = (x - y).mean(axis=0)
    result = interval(diff.mean(), stats.boot_mean(diff, weights))
    if len(x) > 1:
        criterion = stats.seed_criterion(x.mean(axis=1), y.mean(axis=1))
        result["criterion"] = criterion
        result["significant"] = criterion["met"] and (result["lo"] > 0 or result["hi"] < 0)
    return result


def _compare(rows, weights, left, right, seeds):
    result = {}
    for group in GROUPS:
        result[group] = {}
        for key in ("ka", "kn"):
            x, y = (np.stack([_metric(rows[s, name], key, group) for s in seeds]) for name in (left, right))
            result[group][key] = contrast(x, y, weights)
    return result


def _readability(ref, row, weights, prefix=""):
    if ref["link_id"] != row["link_id"] or not np.array_equal(ref["link_doc"], row["link_doc"]):
        raise ValueError("E5 comparison needs exactly paired native links")
    result = {}
    for key in ("n80", "cancellation"):
        metric = prefix + key
        valid = np.isfinite(ref[metric]) & np.isfinite(row[metric])
        doc = ref["link_doc"][valid]
        x, y = ref[metric][valid], row[metric][valid]
        if not len(doc):
            result[key] = None
            continue
        a, b = stats.lower_median(x), stats.lower_median(y)
        # n80 has a discrete distribution. Keep exact counts in all 100,000 draws.
        if key == "n80" and not prefix:
            _, u = stats.boot_median_over_links(x, doc, weights, max_bins=16384)
            _, v = stats.boot_median_over_links(y, doc, weights, max_bins=16384)
            change = interval(b / a - 1, v / u - 1)
        else:
            change = dict(mean=b / a - 1)
        result[key] = dict(n=len(doc), reference=a, median=b, change=change, mean=float(y.mean()))
    return result


def _status(value):
    return "offen" if value is None else ("trifft zu" if value else "verfehlt")


def hypotheses(counts, gain, class_difference, shrink):
    """Divergent density and KA evidence leaves both V33 and V34 open."""
    low = all(2 * a <= b for a, b in zip(counts["P0"], counts["A2"]))
    high = all(2 * a >= b for a, b in zip(counts["P0"], counts["A2"]))
    better = gain["significant"] and gain["mean"] > 0
    v33, v34 = None, None
    if low and not better:
        v33, v34 = True, False
    elif high and better:
        v33, v34 = False, class_difference > 0
    v35 = all(a < b for a, b in zip(counts["P8"], counts["P0"])) and shrink > 0
    return dict(V33=_status(v33), V34=_status(v34), V35=_status(v35))


def _sweep(rows, weights, result):
    ref = rows[0, "L0"]
    sweep = {}
    curve = []
    for name, strength in STRENGTHS.items():
        row = rows[0, name]
        readability = _readability(ref, row, weights)
        vs_zero = _compare(rows, weights, name, "L0", [0])
        delta = vs_zero["all"]["ka"]["mean"]
        curve.append(delta)
        n80 = readability["n80"]
        sweep[name] = dict(strength=strength, readability=readability, vs_zero=vs_zero,
                           all_pairs=_readability(ref, row, weights, "all_"),
                           matches=bool(strength and n80 and n80["median"] <= .9 * n80["reference"]
                                        and delta <= .005 + 1e-14))
    matches = [row["strength"] for row in sweep.values() if row["matches"]]
    valid = all(row["readability"]["n80"] is not None for row in sweep.values())
    v36 = bool(matches) if matches or valid else None
    net = curve[-1]
    jumps = np.diff(curve)
    index = int(jumps.argmax())
    strengths = list(STRENGTHS.values())
    reorder = (rows[0, "L10"]["reorder"] - ref["reorder"]).mean()
    share = reorder / net if net > 0 else None
    v37 = share > .5 if share is not None else None
    result.update(sweep=sweep, matches=matches, reorder_share=share, reorder_delta=reorder, net=net,
                  jump=dict(start=strengths[index], end=strengths[index + 1], delta=jumps[index],
                            share=jumps[index] / net if net > 0 else None))
    result["predictions"].update(V36=_status(v36), V37=_status(v37))


def summarize(rows, budgets, controls, *, reps=REPS):
    weights = stats.bootstrap_weights(len(rows[0, "P0"]["ka"]), reps, seed=0)
    info = {f"{s}/{name}": _info(row, rows[s, "A1"]) for (s, name), row in rows.items()}
    comparisons = {f"{a}−{b}": _compare(rows, weights, a, b, SEEDS) for a, b in COMPARISONS}
    counts = {name: [count(rows[s, name]) for s in SEEDS] for name in ("P0", "P8", "A2")}

    def gain(a, b, group):
        return np.stack([_metric(rows[s, a], "ka", group) - _metric(rows[s, b], "ka", group) for s in SEEDS])

    classes = contrast(gain("A3", "P0", "positional"), gain("A3", "P0", "content"), weights)
    shrink = contrast(gain("A3", "P0", "all"), gain("A4r8", "P8", "all"), weights)
    decisions = hypotheses(counts, comparisons["A3−P0"]["all"]["ka"], classes["mean"], shrink["mean"])
    decisions.update(V36="ausstehend", V37="ausstehend")
    result = dict(arms=info, comparisons=comparisons, counts=counts, classes=classes, shrink=shrink,
                  controls=controls, budgets=budgets, predictions=decisions, reps=reps)
    if (0, "L0") in rows:
        _sweep(rows, weights, result)
    # Do not give credit for a gain bought with additional neurons.
    failed = [k for k, v in budgets.items() if not all(d["within"] for d in v.values())]
    result["budget_failures"] = failed
    affected = {"P0": ("V33", "V34", "V35"), "A2": ("V33", "V34"), "P8": ("V35",)}
    for key in failed:
        name = key.split("/")[1]
        for v in affected.get(name, ()):
            result["predictions"][v] = "offen (Budget)"
        if name in ("L0", "L10"):
            result["predictions"]["V37"] = "offen (Budget)"
    if "sweep" in result:
        for key, stage in result["sweep"].items():
            stage["valid_budget"] = "0/L0" not in failed and f"0/{key}" not in failed
        result["matches"] = [v["strength"] for v in result["sweep"].values()
                             if v["matches"] and v["valid_budget"]]
        valid_match = bool(result["matches"])
        if "0/L0" in failed or (any(k.startswith("0/L") for k in failed) and not valid_match):
            result["predictions"]["V36"] = "offen (Budget)"
    return result
