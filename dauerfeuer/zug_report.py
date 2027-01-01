"""Render the two exploratory GPU grids. Numeric data stay in ergebnisse.json."""

from __future__ import annotations

from .zug_measure import GROUPS, PARTS

LABELS = dict(all="alle", positional="positionell", mixed="gemischt", content="inhaltlich")


def number(x, places=5):
    if x is None:
        return "–"
    return f"{x:.{places}f}".replace(".", ",")


def interval(item):
    return f"{number(item['mean'])} [{number(item['lo'])}, {number(item['hi'])}]"


def percent(value):
    return "–" if value is None else number(value * 100, 2) + " %"


def _criterion(result):
    met = result["criterion"]["met"]
    return "ja" if met else "nein"


def _lines(data):
    yield "## Kontrollen"
    yield ""
    yield "| Seed/Arm | Betrag ΔKA | Dichte Q+K | Referenz |"
    yield "|---|---:|---:|---:|"
    for key, v in data["controls"].items():
        yield f"| {key} | {number(v['delta_ka'])} | {v['dense']} | {v['expected']} |"
    yield ""
    yield "Referenz für A2 ist das Hauptraster, für L0 der neu trainierte P0. Beide Schranken gelten je Seed."
    yield ""
    yield "## Budgetabweichung gegenüber A1"
    yield ""
    yield "Die Spalten zeigen die relative Abweichung je Seite auf dem Strom, im stärksten Head und im Fenster 0."
    yield "Die Obergrenzen liegen bei +2 %, +10 % und +5 %. Alle einzelnen Heads stehen in `ergebnisse.json`."
    yield ""
    yield "| Seed/Arm | Q Strom | Q Head | Q Fenster | K Strom | K Head | K Fenster | eingehalten |"
    yield "|---|---:|---:|---:|---:|---:|---:|---|"
    for key, row in data["budgets"].items():
        values = [percent(row[side][k]) for side in "qk" for k in ("stream", "worst_head", "window")]
        ok = "nein" if key in data["budget_failures"] else "ja"
        yield f"| {key} | " + " | ".join(values) + f" | {ok} |"
    yield ""
    yield "## Paarvergleiche"
    yield ""
    yield "Positive Differenzen sprechen für den rechts genannten Arm. Die Intervalle stammen aus " + \
          f"{data['reps']} gepaarten Ziehungen ganzer Dokumente. Die Spalten S zeigen das Seed-Kriterium."
    yield "KN je Klasse ersetzt nur diese Heads. Die Klassenbeiträge zu KN sind nicht additiv."
    yield ""
    yield "| Differenz | Heads | KA [95 %] | S | KN [95 %] | S |"
    yield "|---|---|---:|---|---:|---|"
    for key, comp in data["comparisons"].items():
        for group, row in comp.items():
            yield (f"| {key} | {LABELS[group]} | {interval(row['ka'])} | {_criterion(row['ka'])} | "
                   f"{interval(row['kn'])} | {_criterion(row['kn'])} |")
    yield ""
    yield f"Der KA-Vorsprung von P0 vor A3 ist {'belegt' if data['comparisons']['A3−P0']['all']['ka']['significant'] and data['comparisons']['A3−P0']['all']['ka']['mean'] > 0 else 'nicht belegt'}."
    yield f"Positionell minus inhaltlich ergibt {interval(data['classes'])} Nat je Head."
    yield f"Der Rückgang des Budgetvorsprungs von Rang 0 auf Rang 8 beträgt {interval(data['shrink'])} Nat."
    yield ""
    if "sweep" in data:
        yield "## Zug bei Seed 0"
        yield ""
        yield "Für jedes λ zählen nur starke Links, auf denen das Maß auch bei λ = 0 definiert ist."
        yield "Die Werte vor und nach dem Pfeil sind die jeweiligen unteren Mediane. ΔKA bedeutet Stufe minus L0."
        yield ""
        yield "| λ | ΔKA [95 %] | n80 | Änderung n80 [95 %] | Auslöschung | V36 |"
        yield "|---:|---:|---:|---:|---:|---|"
        for row in data["sweep"].values():
            cells = []
            for m in ("n80", "cancellation"):
                v = row["readability"][m]
                d = 0 if m == "n80" else 3
                cells.append(f"{number(v['reference'], d)} → {number(v['median'], d)}" if v else "–")
                if m == "n80":
                    cells.append(interval(v["change"]) if v else "–")
            flag = ("ja" if row["matches"] else "–") if row["valid_budget"] else "Budget verletzt"
            yield (f"| {row['strength']:g} | {interval(row['vs_zero']['all']['ka'])} | "
                   + " | ".join(cells) + f" | {flag} |")
        yield ""
        yield "Zum Vergleich enthält diese zweite Tabelle alle Neuronenpaare wie in E5. Pfadterme bleiben draußen."
        yield ""
        yield "| λ | n80 | Auslöschung |"
        yield "|---:|---:|---:|"
        for row in data["sweep"].values():
            medians = ["–" if v is None else f"{number(v['reference'], 3)} → {number(v['median'], 3)}"
                       for v in row["all_pairs"].values()]
            yield f"| {row['strength']:g} | " + " | ".join(medians) + " |"
        jump = data["jump"]
        yield ""
        yield (f"Von λ = 0 bis 10 ändert sich KA um {number(data['net'])} Nat. "
               f"Der größte benachbarte Schritt liegt zwischen {jump['start']:g} und {jump['end']:g} "
               f"mit {number(jump['delta'])} Nat ({percent(jump['share'])} des Gesamtanstiegs).")
        yield (f"Auf das Umsortieren entfallen {number(data['reorder_delta'])} Nat "
               f"({percent(data['reorder_share'])}). Ohne positiven Gesamtanstieg bleiben Anteile undefiniert.")
        yield ""
    yield "## Einzelwerte nach Head-Klasse"
    yield ""
    yield "Alle KL-Werte in Nat. A2_alt bezeichnet das archivierte A2. Die drei Anteile stehen jeweils"
    yield "für Dimmer, rauschbereinigte Temperatur und Umsortieren. Die Lücke rechnet A1 minus Arm."
    yield "Die Referenzarme außer A1 dienen dem Vergleich und werden hier ohne Zerlegung gezeigt."
    yield ""
    yield "| Seed/Arm | Heads | KA | KN | Q dicht | Median Q | K dicht | Median K | D / T / U | Lücke D / T / U |"
    yield "|---|---|---:|---:|---:|---:|---:|---:|---|---|"
    for name, row in data["arms"].items():
        for group in GROUPS:
            val, dense = row["groups"][group], row["dense"][group]
            q, k = dense["q"], dense["k"]
            parts, gap = (" / ".join(number(v.get(p)) for p in PARTS) for v in (val, val["gap"]))
            yield (f"| {name} | {LABELS[group]} | {number(val['ka'])} | {number(val['kn'])} | "
                   f"{q['count']} | {number(q['median'], 3)} | {k['count']} | {number(k['median'], 3)} | "
                   f"{parts} | {gap} |")
    yield ""
    yield "## Laufzeit und Herkunft"
    yield ""
    for exp, b in data["bench"].items():
        yield (f"- {exp} auf {b['device']}, {b['steps_timed']} gemessene Schritte je Gruppe. "
               f"Die Hochrechnung für das Training ergibt {number(b['hours_per_seed'], 3)} h je Seed "
               f"und {number(b['hours_total'], 3)} h insgesamt, ohne Aufbau und Auswertung.")
    yield ""
    yield f"SHA-256 von `hauptdateien.sha256` ist `{data['grid_sha256']}`."
    yield f"Die Vorhersagekette endet bei `{data['ledger']}`."
    yield "Einzelne Quelldateien, Modell und Pool sind in `hauptdateien.sha256` und `training_inputs.json` dokumentiert."


def render(data, predictions):
    lines = ["# Punkt und Zug", "", "**Explorativ. Das Studienurteil bleibt „nicht entscheidbar“.**", "",
             "## Vorhersagen", "", "| Nr. | Ergebnis | Vorhersage |", "|---|---|---|"]
    for v, prediction in predictions.items():
        lines.append(f"| {v} | **{data['predictions'][v]}** | {prediction} |")
    lines += ["", "„Trifft zu“ bezeichnet die vorgegebenen Schwellen. Bei V36 und V37 liegt nur ein Seed vor.",
              "Die CPU-Ergebnisse stehen in `checks/zug/teil1.md`.", "", *data["cpu"], "", *_lines(data)]
    return "\n".join(lines) + "\n"
