"""Descriptive cross-size coordinates and within-model paired contrasts."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from . import stats
from .utils import read_json, sha256_file
from .zug_stats import contrast

ARMS = ("A1", "A2", "P0", "P8", "P16")
SEEDS = (0, 1, 2)
REPS = 100_000
REFERENCE = Path(__file__).resolve().parents[1] / "checks" / "phasen" / "410m.json"
ANCHOR_SHA = "3428f0e9ebf9670be36452249769822317e6b63cc830ca60093e1cadccd2f204"
# Specify two distinct comparisons before seeing any 1.4B results.
TRACKS = {
    "P8": ("Fester Rang 8", "P8", "P8"),
    "eighth": ("1/8 der Kopfbreite · 8 → 16", "P8", "P16"),
    "sixteenth": ("1/16 der Kopfbreite · 4 → 8", "P4", "P8"),
    "P0": ("Fester Punkt", "P0", "P0"),
    "A2": ("Budget ohne Punkt", "A2", "A2"),
}


def reference():
    if sha256_file(REFERENCE) != ANCHOR_SHA:
        raise ValueError("Changed 410M anchor")
    return read_json(REFERENCE)


def metrics(c, p):
    """An empty class is missing; zero activity in a nonempty class is observed."""
    present = c is not None and p is not None
    return dict(content=c, positional=p,
                ratio=c/p if present and p else None,
                angle=math.degrees(math.atan2(c, p)) if present and (p or c) else None,
                distance=c-p if present else None)


def arm_summary(row, groups, threshold=.20):
    q, k = (row[f"rate_{s}"] >= threshold for s in "qk")
    return {g: dict(q=int(q[hs].sum()), k=int(k[hs].sum()),
                    ka=float(row["ka"][:, hs].mean()) if hs else None,
                    kn=float(row[f"kn_{g}"].mean()) if hs else None)
            for g, hs in groups.items()}


def aggregate(rows, groups, width, seeds, arms):
    """Normalize within each class before comparing different head counts and widths."""
    result = {}
    for arm in arms:
        summary = {}
        for group, heads in groups.items():
            if not heads:
                summary[group] = None
                continue
            values = [rows[f"{s}/{arm}"][group] for s in seeds]
            sides = {side: [v[side] / (len(heads)*width) for v in values] for side in "qk"}
            density = [(q+k)/2 for q, k in zip(sides["q"], sides["k"])]
            summary[group] = dict(heads=len(heads), density=float(np.mean(density)), seeds=density,
                                  q=float(np.mean(sides["q"])), k=float(np.mean(sides["k"])),
                                  ka=float(np.mean([v["ka"] for v in values])),
                                  kn=float(np.mean([v["kn"] for v in values])))
        def phase(key, i=None):
            def get(group):
                item = summary[group]
                return None if item is None else (item[key] if i is None else item[key][i])
            return metrics(get("content"), get("positional"))
        per_seed = [phase("seeds", i) for i in range(len(seeds))]
        result[arm] = dict(groups=summary, phase=phase("density"), seeds=per_seed,
                           q=phase("q"), k=phase("k"))
    return result


def curves_for(small, large, excluded=()):
    curves = {}
    for name, (label, a, b) in TRACKS.items():
        left, right = small[a]["phase"], large[b]["phase"]
        defined = all(point[k] is not None and point[k] > 0
                      for point in (left, right) for k in ("positional", "content"))
        if b in excluded or not defined:
            continue
        slopes = {k: math.log(right[k]/left[k])/math.log(1400/410) for k in ("positional", "content")}
        curves[name] = dict(label=label, left=left, right=right, arms=[a, b], slopes=slopes,
                            ratio_exponent=slopes["content"]-slopes["positional"])
    return curves


def estimate(curve, n, *, linear=False):
    """N in nominal millions. The alternative straight line is a sensitivity check."""
    if not 410 <= n <= 6900:
        raise ValueError("Outside the displayed size range")
    if n in (410, 1400):
        return curve["left" if n == 410 else "right"]
    def value(group):
        a, b = curve["left"][group], curve["right"][group]
        if linear:
            return a + (b-a)*(n-410)/(1400-410)
        return a * (b/a)**(math.log(n/410)/math.log(1400/410))
    c, p = value("content"), value("positional")
    return metrics(c, p) if 0 <= c <= 1 and 0 <= p <= 1 else None


def compare(rows, groups, weights):
    """Same document draws and seed order for KA and class-intervention KN."""
    comparisons = {}
    for a, b in (("A2", "P0"), ("P0", "P8"), ("P0", "P16"), ("P8", "P16")):
        tests = {}
        for g, heads in groups.items():
            if not heads:
                continue
            def series(name, key):
                return np.stack([rows[s, name]["ka"][:, heads].mean(1) if key == "ka"
                                 else rows[s, name][f"kn_{g}"] for s in SEEDS])
            tests[g] = {k: contrast(series(a, k), series(b, k), weights) for k in ("ka", "kn")}
        comparisons[f"{a}-{b}"] = tests
    return comparisons


def separation(row, groups):
    """Fraction of all within-seed content/position head pairs ordered by density."""
    d = np.stack([row[f"rate_{k}"] >= .2 for k in "qk"]).mean((0, 2))
    c, p = d[groups["content"]], d[groups["positional"]]
    if not len(c) or not len(p):
        return None
    return dict(ordered=float((c[:, None] > p).mean()), ties=float((c[:, None] == p).mean()),
                gap=float(c.min()-p.max()))


def summarize(rows, groups, budgets, *, reps=REPS):
    ref = reference()
    small = aggregate(ref["rows"], ref["groups"], ref["width_per_side"], SEEDS,
                      ("A1", "A2", "P0", "P4", "P8"))
    width = rows[0, "P0"]["rate_q"].shape[-1]
    details = {}
    for level in (15, 20, 25, 50, 80):
        table = {f"{s}/{a}": arm_summary(row, groups, level/100) for (s, a), row in rows.items()}
        details[str(level)] = aggregate(table, groups, width, SEEDS, ARMS)
        if level == 20:
            raw = table
    large = details["20"]
    failed = [key for key, sides in budgets.items()
              if not all(side["within"] and side["used"] for side in sides.values())]
    excluded = sorted(set(key.split("/")[1] for key in failed))
    curves = curves_for(small, large, excluded)
    weights = stats.bootstrap_weights(len(rows[0, "P0"]["ka"]), reps, seed=0)
    return dict(anchor=ANCHOR_SHA, small=small, large=large, counts=raw, curves=curves,
                groups_410=ref["groups"], groups=groups, thresholds=details,
                separation={f"{s}/{a}": separation(row, groups) for (s, a), row in rows.items()},
                comparisons=compare(rows, groups, weights), reps=reps,
                budgets=budgets, budget_failures=failed, excluded=excluded)
