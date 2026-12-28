"""German report for the exploratory entropy analysis. Does not read or write the verdict."""

from __future__ import annotations

from .entropie_stats import BUDGET, MIN_DOCUMENTS, MIN_SWITCHES, PATHS, SIDES

CLASSES = {"all": "alle", "content": "inhaltlich", "mixed": "gemischt", "positional": "positionell"}


def _num(value):
    return "–" if value is None else f"{value:.4g}".replace(".", ",")


def _ci(est):
    if est is None:
        return "–"
    return f"{_num(est['value'])} [{_num(est['lo'])} bis {_num(est['hi'])}]"


def _table(lines, header, rows):
    lines.extend(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)])
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    lines.append("")


def _direction(est):
    if not est or est["lo"] is None:
        return "nicht schätzbar"
    if est["lo"] > 0:
        return "positiv"
    if est["hi"] < 0:
        return "negativ"
    return "Richtung offen"


def _all(effects, key):
    return effects.get(key, {}).get("all", {})


def _paths_and_rates(lines, effects):
    lines += ["### 1. Stärke des Seitenkanals", "",
              "Gemessen ist die euklidische Norm von B(Ax) je Head vor der Rotation, ohne statischen Bias. "
              "Ein positiver H-Koeffizient bedeutet einen stärkeren Pfad bei höherer Entropie. "
              "Die Norm allein beschreibt keine Wirkung auf die Vorhersage.", ""]
    rows = []
    for arm in PATHS:
        for side in SIDES:
            e = _all(effects, f"{arm}_{side}_norm")
            rows.append([arm, side, _ci(e["mean"]), _ci(e["beta_h"]), _direction(e["beta_h"]),
                         _ci(e["beta_prior"]), _ci(e["delta_u"])])
    _table(lines, ["Arm", "Seite", "Norm", "β H(t)", "Richtung H(t)", "β H(t−1)", "Δ u"], rows)

    lines += ["### 2. Feuern dichte Neuronen anders als ihre Nachbarn?", "",
              "Zuerst die Anzahl aktiver Neuronen je Head. Aktiv heißt ReLU > 0.", ""]
    rows = []
    for arm in ("A1", *BUDGET):
        for side in SIDES:
            e = _all(effects, f"{arm}_{side}_count")
            rows.append([arm, side, _ci(e["mean"]), _ci(e["beta_h"]), _ci(e["delta_u"])])
    _table(lines, ["Arm", "Seite", "Anzahl", "β H(t)", "Δ u"], rows)
    lines += ["Für den Vergleich zählt der Anteil aktiver Neuronen jeder Gruppe in Prozent. "
              "Dichte und sparsame Neuronen werden im selben Head und an derselben Seite verglichen. "
              "Nur Heads mit beiden Gruppen gehen ein. Ein positives β der Differenz bedeutet, dass der "
              "aktive Anteil der dichten Gruppe mit H stärker steigt oder weniger sinkt. "
              "Effekte in Prozentpunkten. Die Zeile zur ReLU vergleicht stattdessen die mittlere "
              "Aktivierung je Neuron einschließlich der Nullen.", ""]
    rows = []
    for arm in BUDGET:
        for side in SIDES:
            for label, key in (("dicht", "dense_rate"), ("sparsam", "sparse_rate"),
                               ("dicht − sparsam", "diff_rate"), ("ReLU dicht − sparsam", "diff_mean")):
                heads = effects.get(f"{arm}_{side}_{key}", {})
                e = heads.get("all", {})
                rows.append([arm, side, label, len(heads) - int("all" in heads),
                             *[_ci(e.get(k)) for k in ("mean", "beta_h", "beta_prior", "delta_u")]])
    _table(lines, ["Arm", "Seite", "Gruppe", "Heads", "Mittel", "β H(t)", "β H(t−1)", "Δ u"], rows)


def _switches(lines, switch):
    lines += ["### 3. Vor und bei einem Schriftwechsel", "",
              f"{switch['n']} auswertbare Wechsel in {switch['documents']} Dokumenten. "
              "Jeder Wechsel geht einmal ein, im Fenster mit dem längsten verfügbaren linken Kontext. "
              "Beide Messungen eines Paares liegen im selben Fenster.", ""]
    groups = switch["groups"]
    complete, colon, other = (groups[name] for name in ("complete", "colon", "other"))
    lines += [f"Bei {switch['n'] - complete['n']} Paaren liegt eine der beiden Vorhersagen mitten "
              "in einem UTF-8-Zeichen. Die zusätzliche Auswertung lässt diese Paare weg. "
              "Die Mindestmenge gilt für jede Gruppe getrennt.", ""]
    _table(lines, ["Auswahl", "Paare", "Dokumente", "Δ H in Nats"],
           [[label, g["n"], g["documents"], _ci(g["estimates"].get("h", {}).get("delta"))]
            for label, g in (("Alle", switch), ("Intakte Grenzen", complete),
                             ("Davon mit Doppelpunkt", colon), ("Davon ohne Doppelpunkt", other))])
    estimates = switch["estimates"]
    if not estimates:
        lines += ["Frage 3 bleibt offen. Es gibt zu wenige Wechsel oder zu wenige Dokumente mit Wechseln.", ""]
        return
    lines += ["Die Differenz vergleicht das erste betroffene Token mit seinem unmittelbaren Vorgänger. "
              "Ein Wechsel kann auch mit anderen Änderungen im Text zusammenfallen.", ""]
    keys = [("H in Nats", "h")]
    for arm in PATHS:
        for side in SIDES:
            keys.append((f"{arm} {side} Norm", f"{arm}_{side}_norm"))
    for arm in BUDGET:
        for side in SIDES:
            for group, label in (("dense", "dicht"), ("sparse", "sparsam"), ("diff", "dicht − sparsam")):
                unit = "Prozentpunkte" if group == "diff" else "%"
                keys.append((f"{arm} {side} {label} ({unit})", f"{arm}_{side}_{group}_rate"))
    rows = [[label, *[_ci(estimates.get(key, {}).get(k)) for k in ("before", "onset", "delta")],
             _ci(complete["estimates"].get(key, {}).get("delta"))]
            for label, key in keys]
    _table(lines, ["Größe", "Davor", "Am Wechsel", "Differenz", "Differenz bei intakten Grenzen"], rows)
    if not switch["colon_minus_other"]:
        lines += ["Der Vergleich mit und ohne Doppelpunkt bleibt offen. "
                  "Mindestens eine Gruppe erreicht die Mindestmenge nicht.", ""]
    else:
        rows = [[label, _ci(colon["estimates"][key]["delta"]), _ci(other["estimates"][key]["delta"]),
                 _ci(switch["colon_minus_other"][key])]
                for label, key in keys if key in switch["colon_minus_other"]]
        _table(lines, ["Größe", "Δ mit Doppelpunkt", "Δ ohne Doppelpunkt", "Δ mit − Δ ohne"], rows)


def _ka(lines, window):
    lines += ["### 4. KA-Lücke nach Entropie und Surprisal", "",
              "KA ist die KL-Divergenz vom nativen Attention-Muster zum Arm je Query in Nats. "
              "Positive Lücke (KA A1 − KA A2) bedeutet bessere Übereinstimmung von A2. "
              "Die Terzile nutzen wie im Hauptraster alle vorhersagbaren Query-Tokens im ersten Fenster. "
              "Die ersten zwei Zeilen greifen Abschnitt 9 des Hauptberichts auf.", ""]
    if "grid_abs_error" in window:
        err = window["grid_abs_error"]
        lines += ["Kontrolle der neu berechneten Lücke gegen die gespeicherten Werte je Token nach "
                  f"Mittelung über Heads. Absolute Abweichung im Mittel {_num(err['mean'])}, "
                  f"maximal {_num(err['max'])}.", ""]
    else:
        lines += ["Die gespeicherten KA-Werte je Token fehlen für den direkten Abgleich.", ""]
    ka = window["ka"]
    rows = []
    for label, key in (("S", "surprisal"), ("S − H(t−1)", "residual"),
                       ("H(t−1)", "prior_h"), ("H(t)", "h")):
        split = ka["terciles"][key]["groups"]["all"]
        rows.append([label, *map(_ci, split["means"]), _ci(split["upper_minus_lower"])])
    _table(lines, ["Terzile nach", "Unten", "Mitte", "Oben", "Oben − unten"], rows)
    lines += ["Das erste lineare Modell schätzt den Zusammenhang mit H(t−1) und S gemeinsam. "
              "Jeder Koeffizient beschreibt die Änderung der Lücke pro zusätzlichem Nat bei festem "
              "anderem Prädiktor. Das zweite Modell berücksichtigt zusätzlich H(t). "
              "Die Terzildifferenz nach S ist unbereinigt. Eine flache Kurve für S − H(t−1) allein "
              "trennt die beiden Einflüsse nicht.", ""]
    fits = ka["fits"]
    rows = []
    for group, e in fits["prior_and_surprisal"].items():
        trend = ka["terciles"]["surprisal"]["groups"][group]["upper_minus_lower"]
        rows.append([CLASSES[group], _ci(trend), _ci(e["prior_h"]), _ci(e["surprisal"]),
                     _direction(e["prior_h"]), _direction(e["surprisal"])])
    _table(lines, ["Heads", "Oben − unten nach S", "β H(t−1)", "β S", "H(t−1)", "S"], rows)
    lines += ["Wie viel vom Unterschied zwischen den Surprisal-Terzilen bildet das erste Modell ab? "
              "Die Tabelle multipliziert jede Steigung mit dem Unterschied des zugehörigen, innerhalb "
              "der Dokumente und Positionsbereiche zentrierten Prädiktors zwischen oben und unten. "
              "Der Rest umfasst Unterschiede in der Zusammensetzung und Abweichungen vom linearen Modell. "
              "Alle Angaben sind in Nats der KA-Lücke. Die Differenz vergleicht die beiden Beiträge direkt.", ""]
    _table(lines, ["Heads", "Über H(t−1)", "Über S", "Differenz H-Beitrag − S-Beitrag", "Rest"],
           [[CLASSES[group], *[_ci(parts[k]) for k in ("prior_h", "surprisal", "difference", "remainder")]]
            for group, parts in ka["surprisal_trend"].items()])
    lines += ["Zusätzliche Kontrolle mit H(t) im Modell.", ""]
    _table(lines, ["Heads", "β H(t)", "β H(t−1)", "β S"],
           [[CLASSES[group], _ci(e["h"]), _ci(e["prior_h"]), _ci(e["surprisal"])]
            for group, e in fits["with_current"].items()])


def render_context(result):
    lines = ["#### Bei gleicher Zahl aktiver Neuronen", "",
             "Diese explorative Kontrolle greift die Idee fester Häufigkeiten aus "
             "`neuron-communities` (`graph/census.py`) auf. Sie verwendet weder das dortige "
             "Curveball-Verfahren noch Klassifikationen aus Llama. "
             "Innerhalb jedes Heads und jeder Seite vergleichen wir nur Tokens im selben Dokument "
             "und Positionsbereich mit exakt gleicher Gesamtzahl aktiver Neuronen. "
             "Die Zielgröße ist der aktive Anteil unter den dichten minus der unter den sparsamen "
             "Neuronen in Prozentpunkten. Bei gleicher Gesamtzahl bedeutet ein positiver Wert der "
             "Steigung eine Verschiebung zu den dichten Neuronen.", "",
             "Zwei getrennte Regressionen schätzen die Änderung pro Nat H(t) und den Unterschied "
             "zwischen hohem und niedrigem u. Für u entfällt die erste Position. Es zählen nur Gruppen, "
             "in denen der jeweilige Prädiktor variiert. Die Tabelle nennt die beitragenden Heads "
             "unter allen mit beiden Neuronengruppen. Sie zählen gleich. Dokumente und Tokenpositionen "
             "zählen jeweils einmal, sobald mindestens ein Head beiträgt. "
             "Die Aufteilung bei fester Summe erlaubt keine kausale Deutung.", ""]
    rows = []
    for key, arm in result.items():
        for label, field in (("β H(t)", "beta_h"), ("u hoch − niedrig", "delta_u")):
            stat = arm[field]
            rows.append([*key.split("_"), label, f"{stat['heads']}/{arm['eligible_heads']}",
                         stat["documents"], stat["tokens"], _ci(stat["estimate"])])
    _table(lines, ["Arm", "Seite", "Vergleich", "Heads", "Dokumente", "Tokens", "Effekt"], rows)
    return lines


def render_qwen(result):
    """Render the optional Qwen comparison separately from all Pythia seeds."""
    lines = ["## Qwen3-1.7B · explorativer Vergleich zu Frage 4", ""]
    if result["status"] != "available":
        return lines + [f"Vergleich offen. {result['reason']}", ""]
    lines += [f"{result['model']}, Revision `{result['revision']}`, Schicht {result['layer']}, "
              f"Seed 0. Die Lücke ist KA von A1 aus `qwen3_calibration` minus KA von A2 aus "
              f"`qwen3_arm2`. Beide verwenden dieselben {result['documents']} Qwen-Dokumente. "
              "Die Auswertung bleibt von Pythia getrennt.", "",
              "Die gespeicherten KA-Werte sind über die Query-Heads gemittelt. Die nativen Werte "
              "stammen aus der Kalibrierung, mit den Werten des A2-Laufs abgeglichen "
              "(angenommene Toleranz 0,0001 Nat). H(t−1) und S gehen ab dem zweiten Token "
              "bis zum Fensterende ein. Für H(t) fehlt die letzte Vorhersage. "
              "Die mittlere Lücke umfasst alle Positionen.", ""]
    rows = []
    for offset, ka in result["windows"].items():
        for key, name in (("surprisal", "S"), ("residual", "S − H(t−1)"), ("prior_h", "H(t−1)")):
            split = ka["terciles"][key]["groups"]["all"]
            rows.append([offset, name, *map(_ci, split["means"]), _ci(split["upper_minus_lower"])])
    _table(lines, ["Offset", "Terzile nach", "Unten", "Mitte", "Oben", "Oben − unten"], rows)
    lines += ["Das gemeinsame Modell und die Zerlegung des Surprisal-Trends folgen Abschnitt 4. "
              "Die Intervalle beruhen auf gepaarten Ziehungen ganzer Qwen-Dokumente.", ""]
    rows = []
    for offset, ka in result["windows"].items():
        fit = ka["fits"]["prior_and_surprisal"]["all"]
        parts = ka["surprisal_trend"]["all"]
        rows.append([offset, _ci(ka["mean_gap"]), _ci(fit["prior_h"]), _ci(fit["surprisal"]),
                     *[_ci(parts[k]) for k in ("prior_h", "surprisal", "difference", "remainder")]])
    _table(lines, ["Offset", "Mittlere Lücke", "β H(t−1)", "β S", "Über H(t−1)", "Über S",
                   "H-Beitrag − S-Beitrag", "Rest"], rows)
    return lines


def render(result):
    model = result["model"]
    sizes = [f"{result['head_classes'].count(c)} {name}" for c, name in CLASSES.items()
             if c in result["head_classes"]]
    lines = ["# Dauerfeuer relativ zur Entropie · explorativ", "",
             "Diese Analyse hat keinen Einfluss auf das Urteil des Hauptrasters. "
             "Alle Angaben beschreiben Zusammenhänge. Sie erlauben keine kausalen Schlüsse.", "",
             f"{model}, Revision `{result['revision']}`, Schicht {result['layer']}. "
             f"{result['documents']} Dokumente, je {result['length']} Tokens pro Fenster. "
             f"Head-Klassen aus der Charakterisierung ({', '.join(sizes)}). "
             f"Dicht heißt Feuerrate ≥ {100 * result['dense_threshold']:g} % laut gespeicherter Rate "
             "im ersten Fenster. Diese Zuordnung bleibt für alle Fenster fest.", "",
             "H(t) ist die Entropie der nativen Vorhersage für t+1 nach dem Lesen von t. "
             "S(t) ist das Surprisal des beobachteten Tokens t unter der Vorhersage bei t−1. "
             "Beide Größen sind in Nats angegeben. Am Fensteranfang fehlen S und H(t−1). "
             "H ist für das native Modell über Seeds identisch.", "",
             "## Explorative Annahmen und Lesart", "",
             "- Für u fehlt die belegte Formel aus Teil 1. Hier gilt als Annahme "
             "u = (z(H(t−1)) + z(S(t))) / 2, standardisiert über vorhersagbare Tokens je Offset. "
             "Δ u ist der Mittelwert der Messgröße ab dem 70. Perzentil minus der darunter. "
             "Die Gruppen werden ausschließlich für Messgrößen der Arme verwendet.",
             "- β ist eine lineare Steigung pro Nat innerhalb desselben Dokuments und Positionsbereichs "
             f"(Grenzen bei {', '.join(map(str, result['position_edges']))}). Die beiden H-Steigungen "
             "in Abschnitt 1 und 2 stammen aus getrennten Modellen. Mittelwerte und Δ u sind außer "
             "beim Vergleich mit fester Gesamtzahl unbereinigt. "
             "Jeder berücksichtigte Head zählt gleich.",
             "- Für einen Schriftwechsel müssen zwei aufeinanderfolgende Buchstaben mit bestimmbarer "
             "Unicode-Schrift im selben Dokument verschiedene Schriften haben. Zeichen ohne solche "
             "Zuordnung werden übersprungen. Es zählt das Token mit dem ersten Byte des neuen Buchstabens, "
             f"höchstens einmal je Token. Insgesamt {result['switches']} Wechsel. Die Mindestmenge "
             f"von {MIN_SWITCHES} Paaren in {MIN_DOCUMENTS} Dokumenten ist eine explorative Setzung.",
             f"- Eckige Klammern zeigen 95-%-Perzentilintervalle aus {result['reps']} Ziehungen ganzer "
             f"Dokumente mit Zurücklegen (Startwert {result['bootstrap_seed']}). Die Ziehungen sind "
             "über Arme und Heads gepaart. Masken und Quantilgrenzen bleiben fest. Die Intervalle "
             "berücksichtigen weder die Streuung zwischen Seeds noch Mehrfachvergleiche. "
             "Positiv oder negativ heißt, dass das Intervall vollständig auf dieser Seite von null liegt. "
             "Ein Strich steht für einen nicht schätzbaren Wert.", "",
             "Die Pythia-Tabellen verwenden Offset 0. Abschnitt 3 deckt den gesamten gespeicherten Text ab. "
             "Die überlappenden Fenster werden sonst getrennt ausgewertet. "
             "`summary.json` enthält alle Fenster, Einzelheads, Gruppengrößen der Terzile und die Zahl "
             "gültiger Bootstrap-Ziehungen je Schätzwert.", "",
             "## Bezug zu Neuron Atlas und Neuron Communities", "",
             "Der Atlas beschreibt für Qwen3.6-35B-A3B einen Doppelpunkt vor einem Namen in "
             "Originalschrift (Pol `L24_E169_N160__pos`, Modus 4 ab 0). Die Community `212167` "
             "in Llama-3.1-8B beschreibt die Schriftwahl nach einer Sprachangabe. Wir prüfen deshalb, "
             "ob vor dem Wechsel-Token ein ASCII-Doppelpunkt steht. Nur der bisherige Fenstertext "
             "zählt. Wir überspringen Leerzeichen und Tabulatoren am Ende. Die Annahme, dass dieses "
             "Merkmal einen Wechsel ankündigen kann, ist unsicher. Es erfasst auch andere Verwendungen "
             "des Doppelpunkts.", "",
             "Die UTF-8-Kontrolle folgt der Beobachtung im Atlas, dass ein erstes Byte die Fortsetzung "
             "einschränkt. Die Kontrolle bei gleicher Aktivität greift eine Idee aus Neuron Communities auf. "
             "Wir übertragen keine Neuronen-IDs. Für eine Ausrichtung der Residualzustände mit "
             "Plato’s Key fehlen in den Katalogen gepaarte Messungen. Die Fundstellen mit "
             "Versionsangaben sind in `docs/entropie.md` dokumentiert.", "",
             "## Fenster und Abgleich mit dem Hauptraster", ""]
    _table(lines, ["Offset", "70. Perzentil von u", "Tokens ab Schwelle", "Neue Wechselpaare"],
           [[off, _num(w["u_p70"]), w["n_high"], w["switch_pairs"]] for off, w in result["windows"].items()])
    if all(w["native_abs_error"] for w in result["windows"].values()):
        lines += ["Maximale absolute Abweichung der nativen Messungen von den gespeicherten Werten "
                  "des Hauptrasters in Nats.", ""]
        _table(lines, ["Offset", "H(t−1)", "S(t)"],
               [[off, *[_num(w["native_abs_error"].get(k, {}).get("max")) for k in ("prior_h", "surprisal")]]
                for off, w in result["windows"].items()])
    for seed, analysis in result["seeds"].items():
        primary = analysis["windows"][0]
        lines += [f"## Seed {seed}", ""]
        sizes = analysis["dense_sizes"]
        _table(lines, ["Arm", "Dichte Neuronen q", "Dichte Neuronen k"],
               [[arm, sum(sizes[f"{arm}_q"]), sum(sizes[f"{arm}_k"])] for arm in BUDGET])
        _paths_and_rates(lines, primary["effects"])
        lines.extend(render_context(primary["fixed_count"]))
        _switches(lines, analysis["switch"])
        _ka(lines, primary)
    lines.extend(render_qwen(result["qwen"]))
    return "\n".join(lines)
