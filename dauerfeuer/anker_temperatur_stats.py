"""Paired document bootstrap for KA differences. Seeds and heads are fixed."""

from __future__ import annotations

import numpy as np

from .nullpunkt import HEADS

ARMS = ("A1", "A2", "A3")
SEEDS = (0, 1, 2)
GROUPS = {"primary": sorted(HEADS["positional"] + HEADS["mixed"]), "content": HEADS["content"]}
FIELDS = ("ka", "dimmer", "temperature", "reorder", "null", "temp_beta_gt_one",
          "sink_p", "sink_q", "sink_p_late", "sink_q_late")
PARTS = ("dimmer", "temperature", "reorder")
REPS = 2000


def _interval(x):
    lo, hi = np.quantile(x[1:], [.025, .975])
    return dict(value=float(x[0]), lo=float(lo), hi=float(hi))


def _ratio(x, y):
    # Keep the sign of a negative gap. Never drop singular draws.
    ci = _interval(y)
    if (y == 0).any() or ci["lo"] <= 0 <= ci["hi"]:
        return None
    return _interval(x / y)


def _contrast(means):
    """One sample or bootstrap draw per row. Raw parts precede the null transfer."""
    ka, dimmer, temperature, reorder, null, *_ = means.T
    corrected = np.column_stack((dimmer, temperature - null, reorder + null))
    np.testing.assert_allclose(corrected.sum(1), ka, atol=1e-10, rtol=0)
    return dict(
        gap=_interval(ka), null=_interval(null), raw_temperature=_interval(temperature),
        raw_reorder=_interval(reorder),
        parts={k: _interval(v) for k, v in zip(PARTS, corrected.T)},
        shares={k: _ratio(v, ka) for k, v in zip(PARTS, corrected.T)},
    )


def decisions(primary):
    """V20 and V21 use only the untreated pooled A1 minus A2 gap."""
    d, t, r = (primary["shares"][k] for k in PARTS)
    if any(x is None for x in (d, t, r)) or min(primary["gap"]["lo"], primary["gap"]["value"]) <= 0:
        return dict(V20="offen", V21="offen", follow_up=None)
    v20 = "bestätigt" if t["lo"] > .5 else "widerlegt" if t["hi"] < .5 else "offen"
    v21 = "offen"
    if t["hi"] < .25 and r["lo"] > .5:
        v21 = "bestätigt"
    elif t["lo"] > .25 or r["hi"] < .5:
        v21 = "widerlegt"
    return dict(V20=v20, V21=v21, follow_up=max(d["lo"], t["lo"]) >= .25)


def _arm_means(values):
    row = dict(zip(FIELDS, values.tolist()))
    row["temperature_corrected"] = row["temperature"] - row["null"]
    row["reorder_corrected"] = row["reorder"] + row["null"]
    return row


def _group(docs, draws):
    # [document, seed, arm, field] -> [sample or draw, seed, arm, field]
    reps = (draws @ docs.reshape(len(docs), -1)).reshape(len(draws), *docs.shape[1:])
    result = {}
    for label, sample in [("pooled", reps.mean(1)), *[(str(s), reps[:, s]) for s in SEEDS]]:
        result[label] = dict(
            arms={a: _arm_means(sample[0, i]) for i, a in enumerate(ARMS)},
            contrasts={a: _contrast(sample[:, 0] - sample[:, i]) for i, a in enumerate(ARMS) if i},
        )
    return result


def _sinks(before, after, draws, suffix=""):
    result = {}
    for label, arm in [("native", 0), *[(a, i) for i, a in enumerate(ARMS)]]:
        col = FIELDS.index(("sink_p" if label == "native" else "sink_q") + suffix)
        pair = np.stack([m[:, :, arm, :, col].mean((1, 2)) for m in (before, after)], axis=1)
        base, changed = (draws @ pair).T
        shift = changed - base
        if label == "native":
            reference = shift
        result[label] = dict(base=_interval(base), changed=_interval(changed), shift=_interval(shift),
                             relative_to_native=_ratio(shift, reference),
                             difference_from_native=_interval(shift - reference))
    return result


def summarize(base, changed=None):
    """Inputs [document, seed, arm, head, field], already averaged over all queries."""
    n = len(base)
    rng = np.random.default_rng(0)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=REPS)
    draws = np.vstack([np.ones(n), weights]) / n
    result = {}
    for case, data in (("base", base), ("intervention", changed)):
        if data is not None:
            result[case] = {g: _group(data[:, :, :, idx].mean(3), draws) for g, idx in GROUPS.items()}
    result.update(decisions(result["base"]["primary"]["pooled"]["contrasts"]["A2"]))
    if changed is not None:
        result["sinks"] = _sinks(base, changed, draws)
        result["sinks_late"] = _sinks(base, changed, draws, "_late")
    return result


def key_switches(before, after, dense):
    """Pair the two firing indicators by document for each fixed dense A2 key."""
    rows = []
    for seed, head, neuron in np.argwhere(dense):
        a, b = (v[:, seed, head, neuron] for v in (before, after))
        rows.append([int(x) for x in (seed, head, neuron, a.sum(), b.sum(), (~a & b).sum(), (a & ~b).sum())])
    return sorted(rows, key=lambda row: (-(row[5] + row[6]), *row[:3]))


def _format(ci, scale=1.):
    if ci is None:
        return "–"
    return "{:.5g} [{:.5g}, {:.5g}]".format(*(scale * ci[k] for k in ("value", "lo", "hi")))


def _direction(ratio):
    if ratio is not None:
        if ratio["lo"] > 0:
            return "gleiche Richtung"
        if ratio["hi"] < 0:
            return "Gegenrichtung"
    return "offen"


def render(record):
    result = record["results"]
    lines = [
        "# Temperatur und Anker", "",
        "Explorativ. Das Studienurteil bleibt „nicht entscheidbar“.", "",
        f"**V20** {result['V20']} · **V21** {result['V21']}. "
        "Beide Entscheidungen gelten für A1 − A2 in den elf positionellen und gemischten Heads ohne Eingriff.",
        "",
        "Die Untergrenze des Intervalls erreicht für Dimmer oder Temperatur mindestens 25 % der Lücke. "
        "Die Suche nach einem Schalter ist ein separater Auftrag." if result["follow_up"] else
        "Die Bedingung für die Suche nach einem Schalter ist nicht belegt.",
        "",
        "Pro Schätzer stehen der Mittelwert und das 95-%-Perzentilintervall aus 2 000 gemeinsamen Ziehungen "
        "ganzer Dokumente. Die Anteile sind Quotienten der mittleren Differenzen. Ein Strich markiert "
        "unbestimmte Anteile. Die Lücke der inhaltlichen Heads bleibt vorzeichenbehaftet.",
        "",
        "Die Nullprobe mit acht Vorzeichenziehungen je Query geht von der Temperatur zum Umsortieren. "
        "Korrigierte Beiträge können negativ sein. In der Spalte Null steht die Differenz der abgezogenen "
        "Temperaturwerte in Nat. KA umfasst alle Queries in Fenster 0.", "",
        f"Maximaler Fehler im Abgleich über Dokumente, Heads, Arme und Seeds "
        f"{max(d['max_error'] for d in record['grid_check'].values()):.4g} Nat.", "",
    ]
    for case, title in (("base", "Ohne Eingriff"), ("intervention", "Mit Eingriff")):
        if case not in result:
            continue
        lines += [f"## {title}", "",
                  "| Heads | Lücke | ΔKA in Nat | Dimmer (%) | Temperatur (%) | Umsortieren (%) | Null (Nat) |",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for g, label in (("primary", "Positionell und gemischt"), ("content", "Inhaltlich")):
            for arm, row in result[case][g]["pooled"]["contrasts"].items():
                values = [_format(row["gap"]), *[_format(row["shares"][k], 100) for k in PARTS],
                          _format(row["null"])]
                lines.append(f"| {label} | A1 − {arm} | " + " | ".join(values) + " |")
        lines += ["", "Beiträge pro Arm nach Abzug der Nullprobe, in Nat.", "",
                  "| Heads | Arm | KA | Dimmer | Temperatur | Umsortieren |",
                  "|---|---|---:|---:|---:|---:|"]
        for g, label in (("primary", "Positionell und gemischt"), ("content", "Inhaltlich")):
            for arm, row in result[case][g]["pooled"]["arms"].items():
                keys = ("ka", "dimmer", "temperature_corrected", "reorder_corrected")
                lines.append(f"| {label} | {arm} | " + " | ".join(f"{row[k]:.5g}" for k in keys) + " |")
        lines.append("")
    if "sinks" in result:
        intervention = {"open": "offene erste Zeile", "mlp": "MLP-Beiträge 5 bis 7 auf null",
                        "five": "fünf Neuronen auf null"}[record["inputs"]["intervention"]["name"]]
        lines += ["## Aufgabe 7", "", f"Gewählter Eingriff – {intervention}. "
                  "Die Änderung ist das Senkengewicht nach dem Eingriff minus dem Ausgangswert. "
                  "Bei einem durchgehend positiven Verhältnis zur nativen Änderung folgt der Arm ihrer "
                  "Richtung, bei einem durchgehend negativen läuft er ihr entgegen. Entscheidend ist "
                  f"das 95-%-Intervall. Die Zusatzzeilen ab Query {record['inputs']['min_query_pos']} "
                  "dienen dem Vergleich mit der "
                  "Head-Charakterisierung.", "",
                  "| Queries | Modell | Vorher | Nachher | Änderung | Anteil der nativen Änderung (%) | Richtung |",
                  "|---|---|---:|---:|---:|---:|---|"]
        for key, queries in (("sinks", "alle"), ("sinks_late", f"ab {record['inputs']['min_query_pos']}")):
            for label, row in result[key].items():
                name = "Nativ" if label == "native" else label
                ratio = row["relative_to_native"]
                direction = "Referenz" if label == "native" else _direction(ratio)
                lines.append(f"| {queries} | {name} | {_format(row['base'])} | {_format(row['changed'])} | "
                             f"{_format(row['shift'])} | {_format(ratio, 100)} | {direction} |")
        lines += ["", "Alle dichten A2-Key-Neuronen stehen nach Zahl der Wechsel an Position 0 geordnet "
                  "in [anker_keys.tsv](anker_keys.tsv). Die Feuerrate für die Auswahl stammt aus dem "
                  "unveränderten Raster. Ein Wechsel bedeutet eine Änderung im ReLU-Status auf demselben Dokument."]
    else:
        lines += ["Aufgabe 7 entfällt. Kein Eingriff aus Aufgabe 3 erreichte die Halbierungsschwelle."]
    lines += ["", "Werte je Seed, unbereinigte Beiträge und absolute Differenzen stehen in "
              "[temperatur.json](temperatur.json)."]
    return "\n".join(lines) + "\n"
