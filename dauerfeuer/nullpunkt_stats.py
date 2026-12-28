"""Paired whole-document inference for the four exploratory predictions."""

from __future__ import annotations

import numpy as np

from .entropie_stats import draws, interval
from .nullpunkt_bootstrap import median_tail
from .nullpunkt_measure import BASE, GROUPS, SCALE, TEST

REPS = 2000
METRICS = ("KA", "KN")
PREDICTIONS = {
    "V1": "Die Schadenskurve über λ hat ihr Minimum zwischen 0 und 1.",
    "V2": "Auf den Prüfdokumenten schlägt der beste Nullpunkt bei KA sowohl Null als auch den Mittelwert.",
    "V3": "Der Mehrschaden des Mittelwerts gegenüber Null kommt vor allem aus der Unterzuweisung "
          "und aus den obersten 1 % der Tokens. Im Median ist der Mittelwert nicht schlechter als Null.",
    "V4": "Am stärksten zeigt sich das in den positionellen Heads. Bei KN gibt es diesen Schwanz nicht.",
}
RULES = {
    "basis": "Entscheidend ist das Seed-Mittel über alle Heads, bei V4 zusätzlich der Klassenvergleich. "
             "95-%-Perzentilintervalle aus 2000 gepaarten Ziehungen ganzer Dokumente mit Zurücklegen. "
             "Bestätigt, wenn alle unteren Grenzen strikt positiv sind. Widerlegt, wenn mindestens eine "
             "obere Grenze strikt negativ ist. Sonst offen. Die folgenden Größen sollen positiv sein.",
    "V1": "Kleinster KA-Schaden bei λ gleich 0, 1 oder 1,5 abzüglich des kleinsten bei 0,25, 0,5 "
          "oder 0,75. Beide Minima werden je Ziehung neu bestimmt.",
    "V2": "KA, nur ungerade Dokumente. Null minus KA-Fit und Mittelwert minus KA-Fit.",
    "V3": "KA, Δ steht für Mittelwert minus Null. ΔS, ΔU − ΔS/2, ΔT − ΔS/2 und Median(Null) "
          "minus Median(Mittelwert). S ist der mittlere Schaden relativ zu A2, U der Beitrag der "
          "Unterzuweisung in Nat und T der Beitrag des obersten Prozents zum mittleren Schaden je Stufe.",
    "V4": "KA, ΔT positionell sowie dessen Abstand zu gemischt und zu inhaltlich. "
          "Für KN über alle Heads −ΔT, also kein Zuwachs des Beitrags der obersten 1 %.",
}


def judge(contrasts):
    """All contrasts are oriented in the predicted direction. Equality is inconclusive."""
    estimates = {k: interval(v) for k, v in contrasts.items()}
    valid = [e for e in estimates.values() if e and e["lo"] is not None]
    status = "offen"
    if any(e["hi"] < 0 for e in valid):
        status = "widerlegt"
    elif len(valid) == len(contrasts) and all(e["lo"] > 0 for e in valid):
        status = "bestätigt"
    return dict(status=status, contrasts=estimates)


def _mean(weights, per_doc):
    if not np.isfinite(per_doc).all():
        raise ValueError("Non-finite per-document measurement")
    return np.einsum("ij,j->i", weights, per_doc)


def _ratio(num, den):
    return np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)


def _describe(values, under, weights, counts):
    mean = _mean(weights, values.mean(1))
    median, tail = median_tail(values, counts)
    d = dict(mean=mean, median=median, tail=tail, tail_share=_ratio(tail, mean))
    if under is not None:
        low = _mean(weights, under)
        d.update(under=low, over=mean - low, under_share=_ratio(low, mean))
    return d


def _group(row, weights, test_weights, counts):
    result = dict(scale={}, holdout={}, put={})
    tails, verdicts = {}, {}
    for metric in METRICS:
        values = row[metric]
        under = row["under"] if metric == "KA" else None
        ref = values["A2"]
        doc = {k: x.mean(1) if k in BASE else x for k, x in values.items()}
        curve = {k: _mean(weights, doc[k] - doc["A2"]) for k in SCALE}
        result["scale"][metric] = {k: interval(v) for k, v in curve.items()}
        test = {k: _mean(test_weights, doc[k][1::2] if k in BASE else doc[k]) for k in (*BASE, *TEST)}
        fitted = test["fit_" + metric]
        result["holdout"][metric] = {
            k: dict(kl=interval(v), damage=interval(v - test["A2"]), minus_fit=interval(v - fitted))
            for k, v in test.items()}

        # Split each KL first. Subtraction of A2 can give signed contributions.
        raw, damage = {}, {}
        for stage in ("0", "1"):
            low = None if under is None else under[stage]
            raw[stage] = _describe(values[stage], low, weights, counts)
            net = None if under is None else low - under["A2"]
            damage[stage] = _describe(values[stage] - ref, net, weights, counts)
        result["put"][metric] = {
            name: {k: {stat: interval(v) for stat, v in d.items()} for k, d in series.items()}
            for name, series in (("kl", raw), ("damage", damage))}
        delta = {k: damage["1"][k] - damage["0"][k] for k in ("mean", "tail", "median")}
        # Supplement the difference of upper tails with the upper tail of paired differences.
        delta["paired_tail"] = median_tail(values["1"] - values["0"], counts)[1]
        tails[metric] = delta["tail"]
        if metric == "KA":
            delta["under"] = damage["1"]["under"] - damage["0"]["under"]
            delta["over"] = delta["mean"] - delta["under"]
            outer = np.minimum.reduce([curve[k] for k, x in SCALE.items() if not 0 < x < 1])
            inner = np.minimum.reduce([curve[k] for k, x in SCALE.items() if 0 < x < 1])
            verdicts["V1"] = judge(dict(outer_minus_inner=outer - inner))
            verdicts["V2"] = judge(dict(zero_minus_fit=test["0"] - fitted, mean_minus_fit=test["1"] - fitted))
            verdicts["V3"] = judge(dict(excess=delta["mean"], under_margin=delta["under"] - delta["mean"] / 2,
                                        tail_margin=delta["tail"] - delta["mean"] / 2,
                                        median_advantage=-delta["median"]))
        result["put"][metric]["difference"] = {k: interval(v) for k, v in delta.items()}
    return result, verdicts, tails


def _pool(items):
    """Average at the same document/token before ranking. Never resample seeds."""
    if isinstance(items[0], dict):
        return {key: _pool([v[key] for v in items]) for key in items[0]}
    return np.mean(items, axis=0)


def analyze(measurements, bootstrap_seed):
    """Original sample in row zero. Use a separate paired bootstrap of the odd rows for N2."""
    n = len(next(iter(measurements.values()))["all"]["KA"]["A2"])
    weights = draws(n, REPS, bootstrap_seed)
    counts = np.rint(n * weights).astype(np.int64)
    test_weights = draws(n // 2, REPS, bootstrap_seed)
    results = {}
    for seed, rows in [*measurements.items(), ("pooled", _pool(list(measurements.values())))]:
        groups, predictions, tails = {}, {}, {}
        for name in GROUPS:
            groups[name], predictions[name], tails[name] = _group(rows[name], weights, test_weights, counts)
        pos = tails["positional"]["KA"]
        predictions["all"]["V4"] = judge(dict(positional=pos, versus_mixed=pos - tails["mixed"]["KA"],
                                               versus_content=pos - tails["content"]["KA"],
                                               kn_reduction=-tails["all"]["KN"]))
        results[str(seed)] = dict(groups=groups, predictions=predictions)
    return results
