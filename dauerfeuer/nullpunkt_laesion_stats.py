"""Paired document and prompt inference for V5 and V6."""

from __future__ import annotations

import numpy as np
from scipy.stats import binomtest

from .entropie_stats import MIN_DOCUMENTS, MIN_SWITCHES, draws, interval
from .nullpunkt_laesion_measure import MATCH
from .nullpunkt_measure import GROUPS
from .nullpunkt_stats import REPS, _pool, judge
from .nullpunkt_tasks import N

PREDICTIONS = {
    "V5": "Mehr als die Hälfte des positiven KA-Mehrschadens von Mittelwert gegenüber Null liegt auf Key 0.",
    "V6": "Nach Nullsetzen ist der KN-Schaden gegenüber A2 bei geschlossenen Wörtern größer als "
          "bei gleich häufigen offenen Wörtern, beim Großschreiben größer als beim Kopieren und "
          "beim verlangten Sprachwechsel größer als beim Bleiben.",
}
RULES = {
    "basis": "Seed-Mittel vor dem Bootstrap. 95-%-Perzentilintervalle aus 2000 gepaarten Ziehungen "
             "ganzer Dokumente bzw. Aufgabenpaare. Alle unteren Grenzen > 0 bestätigen, eine obere "
             "Grenze < 0 widerlegt, sonst offen. Fehlende Teile können nicht bestätigen.",
    "V5": "Über alle Heads. ΔKA > 0 und ΔKey0 − ΔKA/2 > 0. Anteil nur bei positivem Nenner.",
    "V6": "Je Teil muss der Schaden der ersten Gruppe positiv sein und den der zweiten übersteigen. "
          "Primär Null. Satzzeichen separat, A1, Mittelwert, Dosis und Kontrollen ergänzend. "
          "Eine Widerlegung widerlegt die gemeinsame Vorhersage. Bestätigung braucht alle drei Teile.",
}
LEXICAL = {"words": ("matched_closed", "matched_open"), "punctuation": ("matched_punctuation", "punct_open")}
BEHAVIOR = {"recoding": ("upper", "copy"), "language": ("switch", "stay")}
PRIMARY = ("words", *BEHAVIOR)


def sink_summary(delta, classes, weights):
    """The signed ratio of totals can legitimately be outside [0,1]."""
    if (delta.shape != (weights.shape[1], len(classes), 3) or not np.isfinite(delta).all()
            or not np.allclose(delta[..., :2].sum(-1), delta[..., 2], rtol=0, atol=1e-9)):
        raise ValueError("Inconsistent sink decomposition")
    groups = {}
    for group in GROUPS:
        select = [group == "all" or c == group for c in classes]
        if not any(select):
            continue
        zero, rest, total = (weights @ delta[:, select].mean(1)).T
        share = np.divide(zero, total, out=np.full_like(total, np.nan), where=total > 0)
        groups[group] = dict(sink=interval(zero), rest=interval(rest), total=interval(total),
                             share=interval(share), decision=judge(dict(excess=total, margin=zero - total / 2)))
    return groups


def _profile(kn, nll, masks, weights):
    if kn.shape != nll.shape or any(m.shape != kn.shape for m in masks.values()):
        raise ValueError("Need one next-token label per scored distribution")
    table, samples = {}, {}
    for name, mask in masks.items():
        count = mask.sum(1)
        den = weights @ count

        def mean(x):
            return np.divide(weights @ (x * mask).sum(1), den, out=np.full_like(den, np.nan), where=den > 0)

        samples[name] = mean(kn)
        table[name] = dict(n=int(count.sum()), documents=int(np.count_nonzero(count)),
                           kn=interval(samples[name]), nll=interval(mean(nll)))
    return table, samples


def contrast(first, second, supported=True):
    if not supported or first is None or second is None:
        return dict(status="offen", contrasts={}, missing=True)
    return judge(dict(damage=first, gap=first - second))


def _documents(row, masks, weights):
    base = row["A2"]
    results = {}
    for stage, data in row.items():
        # The last KN is part of the original grid but has no in-window target.
        kn = data["kn"] - base["kn"]
        profile, samples = _profile(kn[:, :-1], data["nll"] - base["nll"], masks, weights)
        comparisons = {}
        for name, (a, b) in LEXICAL.items():
            supported = all(profile[k]["n"] >= MIN_SWITCHES and profile[k]["documents"] >= MIN_DOCUMENTS
                            for k in (a, b))
            comparisons[name] = contrast(samples[a], samples[b], supported)
        results[stage] = dict(ka=interval(weights @ (data["ka"] - base["ka"]).mean(1)),
                              kn=interval(weights @ kn.mean(1)), profile=profile, comparisons=comparisons)
    return results


def _behavior(tasks, weights, pooled):
    results, samples = {}, {}
    for task, row in tasks.items():
        base = row["A2"]
        results[task], samples[task] = {}, {}
        for stage, data in row.items():
            scores = {k: interval(weights @ v) for k, v in data.items()}
            damage = weights @ (data["kn"] - base["kn"])
            first = weights @ (data["first_kn"] - base["first_kn"])
            samples[task][stage] = (damage, first)
            scores["first_damage"] = interval(first)
            scores.update(damage=interval(damage), loss=interval(weights @ (base["exact"] - data["exact"])))
            if not pooled:
                loss = base["exact"] - data["exact"]
                lost, gained = int((loss > 0).sum()), int((loss < 0).sum())
                p = binomtest(lost, lost + gained).pvalue if lost + gained else 1.
                scores.update(lost=lost, gained=gained, sign_p=float(p))
            results[task][stage] = scores
    return results, samples


def dose_gaps(row, weights, item_weights, masks):
    """Paired dense minus non-dense differences at the same dose, without A2 noise."""
    gaps = {}
    for k in MATCH:
        left, right = "dense_" + k, "sparse_" + k
        a, b = row["documents"][left], row["documents"][right]
        ka, kn = a["ka"] - b["ka"], a["kn"] - b["kn"]
        profile, samples = _profile(kn[:, :-1], a["nll"] - b["nll"], masks, weights)
        tasks = {t: item_weights @ (data[left]["kn"] - data[right]["kn"])
                 for t, data in row["tasks"].items()}
        pair = {name: interval(samples[u] - samples[v]) for name, (u, v) in LEXICAL.items()}
        pair.update({name: interval(tasks[u] - tasks[v]) for name, (u, v) in BEHAVIOR.items()
                     if u in tasks and v in tasks})
        gaps[k] = dict(ka=interval(weights @ ka.mean(1)), kn=interval(weights @ kn.mean(1)),
                       profile=profile, tasks={t: interval(z) for t, z in tasks.items()}, gaps=pair)
    return gaps


def switching_events(row):
    """Pair the first distribution with a later free language error on the same item.

    Form indicators within a seed before pooling. Multiplying pooled rates
    would pair one seed's baseline with a different seed's continuation.
    """
    out = {}
    for task, stages in row["free"].items():
        target, other = ("de", "en") if task == "switch" else ("en", "de")
        kn = row["tasks"][task]
        out[task] = {}
        for stage, labels in stages.items():
            new = stages["A2"][target] * labels[other]
            correct = stages["A2"][target] * labels[target]
            delta = kn[stage]["first_kn"] - kn["A2"]["first_kn"]
            out[task][stage] = dict(new=new, still=correct, new_kn=new * delta, still_kn=correct * delta)
    return out


def _conditional(values, counts, weights):
    den = weights @ counts
    return np.divide(weights @ values, den, out=np.full_like(den, np.nan), where=den > 0)


def combined(parts):
    statuses = [parts[name]["status"] for name in PRIMARY]
    if "widerlegt" in statuses:
        return "widerlegt"
    return "bestätigt" if all(s == "bestätigt" for s in statuses) else "offen"


def analyze(rows, classes, masks, seed):
    weights = draws(len(next(iter(rows.values()))["delta"]), REPS, seed)
    item_weights = draws(N, REPS, seed)
    results = {}
    events = {key: switching_events(row) for key, row in rows.items()}
    events["pooled"] = _pool(list(events.values()))
    for key, row in [*rows.items(), ("pooled", _pool(list(rows.values())))]:
        sink = sink_summary(row["delta"], classes, weights)
        stages = _documents(row["documents"], masks, weights)
        tasks, samples = _behavior(row["tasks"], item_weights, key == "pooled")
        for stage, values in stages.items():
            for name, (a, b) in BEHAVIOR.items():
                x, y = (samples.get(t, {}).get(stage, (None, None)) for t in (a, b))
                values["comparisons"][name] = contrast(x[0], y[0])
                if x[1] is not None and y[1] is not None:
                    values["comparisons"][name]["first_gap"] = interval(x[1] - y[1])
        free = {task: {stage: {label: interval(item_weights @ z) for label, z in dist.items()}
                       for stage, dist in by_stage.items()} for task, by_stage in row["free"].items()}
        for task, by_stage in free.items():
            target = "de" if task == "switch" else "en"
            other = "en" if target == "de" else "de"
            raw = row["free"][task]
            for stage, dist in by_stage.items():
                e = events[key][task][stage]
                dist["new"] = interval(item_weights @ e["new"])
                dist["still"] = interval(item_weights @ e["still"])
                new = _conditional(e["new_kn"], e["new"], item_weights)
                still = _conditional(e["still_kn"], e["still"], item_weights)
                dist["kn_gap"] = interval(new - still)
                dist["target_loss"] = interval(item_weights @ (raw["A2"][target] - raw[stage][target]))
                dist["opposite_gain"] = interval(item_weights @ (raw[stage][other] - raw["A2"][other]))
        parts = stages["0"]["comparisons"]
        results[key] = dict(sink=sink, stages=stages, tasks=tasks, free=free,
                            dose_gaps=dose_gaps(row, weights, item_weights, masks),
                            V5=sink["all"]["decision"]["status"], V6=combined(parts))
    return results
