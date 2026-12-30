"""Render the German report and the paired condition map from reloaded JSON only."""
from __future__ import annotations

from pathlib import Path
import numpy as np

from .entropie_report import CLASSES, _ci, _num, _table
from .entropie_stats import BUDGET, SIDES

LABELS = {"alle": "alle Paare", "u_hoch": "hohes u", "u_rest": "übriges u", "ausserhalb": "außerhalb",
          "wortinneres": "Wortinneres", "wiederholung": "wiederholtes Paar",
          "nicht_ascii": "Nicht-ASCII", "zahl": "Ziffer", "leer": "Leerraum", "satzzeichen": "Satzzeichen",
          "gencode": "Basen", "aminosaeure": "Aminosäuren", "abkuerzung": "Abkürzung",
          "einzelbuchstabe": "ein Buchstabe", "linux": "Linux-Zeile", "fehler": "Fehlerzeile", "code": "Codezeile"}
SIDENAME = {"q": "Query", "k": "Key"}


def _label(k):
    return LABELS.get(k, k.replace("pile/", "").replace("thema/", "Thema "))


def _cells(res, arm, side, group, name, scope="all"):
    return [r[arm][side]["windows"]["1024"].get(group, {}).get(name, {}).get(scope, {})
            for r in res["study"].values()]


def _points(res, arm, side, group, scope="all"):
    for k in sorted(res["support"]["1024"]):
        rows = _cells(res, arm, side, group, k, scope)
        if not all(row.get("own") and row.get("rate") for row in rows):
            continue
        own = [r["own"] for r in rows]
        yield k, 100*np.mean([r["rate"]["value"] for r in rows]), np.mean(
            [r["value"] for r in own]), all(r["n_boot"] >= 1900 and r["lo"] > 0 for r in own)


def plot(result, path):
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter

    colours = {"Text": "#157d80", "Pile": "#9d5bba", "u": "#d87922", "alle": "#162d44"}
    fig = Figure(figsize=(16, 12), facecolor="#f8f9f8")
    axes = fig.subplots(4, 4, sharex=True, sharey=True)
    fig.subplots_adjust(left=.087, right=.98, bottom=.115, top=.845, hspace=.27, wspace=.12)
    fig.text(.065, .948, "Wann strömen die Neuronen?", size=24, weight="bold", color="#162d44")
    fig.text(.065, .911, "Alle 128 Neuronen je Head  ·  Fenster 1024  ·  Mittel über drei Seeds  ·  Je ein Punkt pro messbarer Bedingung",
             size=13, color="#304960")
    for i, (arm, side) in enumerate((a, s) for a in BUDGET for s in SIDES):
        for j, (group, label) in enumerate(CLASSES.items()):
            ax = axes[i, j]
            if i == 0:
                ax.set_title(label.capitalize(), loc="left", size=14, weight="bold", color="#162d44", pad=11)
            if j == 0:
                ax.set_ylabel(arm + " · " + SIDENAME[side], size=11, weight="bold", color="#162d44")
            ax.spines[:].set_visible(False)
            ax.grid(axis="y", color="#e1e7e9", lw=.7)
            ax.axhline(0, color="#738896", lw=.85, zorder=1)
            ax.tick_params(length=0, labelsize=9, colors="#385265")
            ax.set_yscale("symlog", linthresh=.01, linscale=.7)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: _num(v)))
            for k, rate, own, positive in _points(result, arm, side, group):
                c = colours["Pile" if k.startswith("pile/") else "u" if k.startswith("u_")
                            else "alle" if k == "alle" else "Text"]
                ax.scatter(rate, own, s=42 if k == "alle" else 27, edgecolor=c, linewidth=1.15,
                           facecolor=c if positive else "none", zorder=3)
                if k in ("wortinneres", "wiederholung"):
                    word = k == "wortinneres"
                    ax.annotate("W" if word else "P", (rate, own), xytext=(5, 5 if word else -11),
                                textcoords="offset points", fontsize=9, weight="bold", color=c)
    axes[0, 0].margins(.13, .17)
    fig.text(.53, .065, "Feuerrate an den beteiligten Tokens (%)", ha="center", color="#162d44", size=12)
    fig.text(.014, .475, "Eigene Strömung  ·  Stärke minus Zufall", va="center", rotation=90, color="#162d44", size=12)
    handles = [Line2D([], [], marker="o", ms=7, linestyle="", color=c, label=k) for k, c in colours.items()]
    fig.legend(handles=handles, loc="center right", bbox_to_anchor=(.985, .949), ncol=4, frameon=False)
    fig.text(.065, .023, "W  Wortinneres     P  wiederholtes Paar     ●  Untergrenze in jedem Seed über null     "
             "○  sonst     |     y-Achse linear bis ±0,01, außen logarithmisch", color="#385265", size=11)
    tmp = Path(path).with_suffix(".png.tmp")
    fig.savefig(tmp, format="png", dpi=160)
    tmp.replace(path)


def _answer(res):
    found, measurable = [], 0
    for side in SIDES:
        rows = list(_points(res, "A2", side, "all"))
        measurable += len(rows)
        found.extend((v, SIDENAME[side], _label(k)) for k, _, v, ok in rows if ok)
    if found:
        _, side, name = max(found)
        first = (f"A2 strömt in {len(found)} von {measurable} Vergleichen in allen drei Seeds stärker als "
                 f"Zufallsneuronen, am deutlichsten bei {side} für „{name}“.")
    else:
        first = "Für A2 zeigt keine Bedingung auf derselben Seite in allen drei Seeds einen klaren Überschuss über Zufallsneuronen."
    d = res["decisions"]
    second = {"bestätigt": "Der dichte Block übertrifft auch die Mischungen desselben Heads.",
              "widerlegt": "Der dichte Block bleibt in mindestens einem Vergleich hinter einer Kontrolle zurück.",
              "offen": "Ob der dichte Block beide Kontrollen übertrifft, bleibt offen."}[d["V10"]]
    third = ("Beide Prüfungen der Trennbarkeit fallen positiv aus." if d["V11"] == d["V12"] == "bestätigt" else
             "Mindestens eine Prüfung spricht gegen unabhängige Teile." if "widerlegt" in (d["V11"], d["V12"]) else
             "Ob die Teile unabhängig strömen, bleibt offen.")
    return [first, second, third]


def _ids(group):
    return ", ".join(map(str, group)) or "–"


def _median(cells):
    points = [r["value"] for r in cells if r]
    return _num(float(np.median(points))) if points else "–"


def render(r):
    d = r["decisions"]
    lines = [*_answer(r), "", "# Dauerfeuer und gerichtete Übergänge", "",
             "Explorativ. Das Studienurteil bleibt **nicht entscheidbar**. Die Hauptvergleiche beziehen sich auf "
             "Fenster 1024. Fenster 0 diente der Auswahl. Beide stammen aus denselben Dokumenten.", ""]
    if r["phase"] == "cpu":
        lines += ["**CPU-Zwischenstand.** Die Eingriffe für F3 und V12 stehen aus.", ""]
    lines += ["## Vorhersagen", "", r["plan"]["rule"], ""]
    _table(lines, ["Nr.", "Vorhersage", "Ergebnis"], [(k, v, d[k]) for k, v in sorted(r["plan"]["predictions"].items(), key=lambda kv: int(kv[0][1:]))])
    _table(lines, ["Nr.", "Kontrast", "Schätzung mit 95-%-Intervall", "Gültige Ziehungen"],
           [(k, name, _ci(x), x["n_boot"] if x else "–") for k, cells in sorted(r["predictions"].items(), key=lambda kv: int(kv[0][1:]))
            for name, x in cells.items()])
    lines += ["Bei V10 steht own für den Überschuss über Zufallsrichtungen und over_mix für den Überschuss über "
              "Mischungen der Leser desselben Heads. Nur der erste heißt hier eigene Strömung. Die Stärke ist "
              "die quadrierte gerichtete Fläche im geweißten Raum. Die Korrektur erlaubt negative Schätzungen. "
              "Ein Intervall über null weist auf eigene Strömung hin. Ein Intervall mit null lässt die Richtung offen.",
              "", "## F1 · Rate und eigene Strömung", "", "![Zustandskarte](zustandskarte.png)", "",
              "Alle Heads von A2, je Seite über drei Seeds gemittelt. Das Plus markiert eine positive Untergrenze "
              "in jedem Seed. Fehlende Paare oder weniger als zwei Dokumente ergeben einen Strich.", ""]
    rows = {}
    for s in SIDES:
        rows[s] = {k: f"{_num(rate)} % / {_num(v)}" + (" +" if ok else "") for k, rate, v, ok in _points(r, "A2", s, "all")}
    _table(lines, ["Bedingung", "Dokumente", "Paare", "Query · Rate / eigene", "Key · Rate / eigene"],
           [(_label(k), v["documents"], v["pairs"], *(rows[s].get(k, "–") for s in SIDES))
            for k, v in r["support"]["1024"].items()])
    lines += ["## F2 · Wie unabhängig sind die Teile?", "",
              "Je Head wachsen bis zu zwei Gruppen aus gerichteten Neuronenpaaren. Die Störung erfasst, wie sich "
              "der Umlauf im einen Teil mit dem vollständigen Übergang des anderen ändert. Null bedeutet keine "
              "messbare Modulation. V11 vergleicht den Wert mit derselben Suche unter Zufallslesern. Die Spalten "
              "über Heads zeigen zusätzlich zwei Gruppen mit Startpaaren aus verschiedenen Heads.", ""]
    rows, paths, put, effects, replacement = [], [], [], [], []
    for seed, record in r["study"].items():
        for s in SIDES:
            a = record["A2"][s]
            joint = a["across"]
            def labels(g):
                return " ".join(f"{h}.{i}" for h, i in (joint["columns_head_neuron"][j] for j in g)) or "–"
            groups = [labels(g) for g in joint["selection"]["parts"]] if joint else ["–", "–"]
            rows.append((seed, s, a["n_v11"], _ci(a["v11"]), *groups, _ci(joint["interference"]) if joint else "–"))
            replacement.append((seed, s, len(a["replacement"]["conditions"]), _ci(a["replacement"]["correlation"])))
            path = record["path"][s]
            diff = path["a2_minus_dense_start"]["alle"]
            paths.append((seed, s, _ci(diff["all"]), _ci(diff.get("dense")),
                          _median(x for h, v in path["parts"].items() if h != "across" for x in v["cosine"])))
            put.append((seed, s, *[_ci(a["put"][k]) for k in ("real", "random", "delta")]))
            effect = r.get("effects", {}).get(seed, {}).get(s)
            if effect:
                delta = effect["matched"]["flow_minus_control"] if effect["matched"] else {}
                effects.append((seed, s, len(effect["heads"]), len(effect["matched_heads"]),
                                _num(effect["dose"]["fraction"]), *[_ci(effect["full"][k]) for k in ("ka", "kn")],
                                *[_ci(delta.get(k)) for k in ("ka", "kn")]))
    _table(lines, ["Seed", "Seite", "Heads", "V11 innerhalb", "A über Heads", "B über Heads", "Störung über Heads"], rows)
    lines += ["Die Schreibweise Head.Neuron zählt ab null. Für jedes Paar von Seeds wird die Zuordnung auf Fenster 0 "
              "nach dem Verlauf der gerichteten Fläche gewählt. Die Tabelle zeigt den Median der Kosinusähnlichkeit "
              "auf Fenster 1024 über Teile innerhalb der Heads. Eins bedeutet dieselbe zeitliche Spur bis auf Skalierung.", ""]
    _table(lines, ["Arm / Seite / Seeds", "Median", "Über Heads A / B"],
           [(k, _median(x for h, pair in v.items() if h != "across" for x in pair["cosine"]),
             " / ".join(_ci(x) for x in v.get("across", {}).get("cosine", [])) or "–") for k, v in r["recurrence"].items()])
    lines += ["Für den Vergleich aller drei Seeds bleibt die Zuordnung zu Seed 0 fest. "
              "Pro Teil zählt der kleinste der drei Kosinuswerte. Die Spalte mit den positiven Intervallen "
              "zählt Teile, deren schwächste Übereinstimmung in allen drei Vergleichen über null liegt.", ""]
    triples = []
    for name, items in r["three_seeds"].items():
        weak = [v for h, a in items.items() if h != "across" for v in a["weakest"] if v]
        triples.append((name, len(weak), _median(weak), sum(v["n_boot"] >= 1900 and v["lo"] > 0 for v in weak),
                        " / ".join(_ci(x) for x in items.get("across", {}).get("weakest", [])) or "–"))
    _table(lines, ["Arm / Seite", "Teile", "Median der Minima", "Positive Intervalle", "Über Heads A / B"], triples)
    lines += ["## F3 · Kosten des Entfernens", "",
              "Auswahl auf Fenster 0, innerhalb der Heads von A2. Die Kontrolle hatte dort keinen positiven Überschuss. "
              "KA mittelt über betroffene Heads, KN misst den gemeinsamen Eingriff je Seite. Alle Schäden in Nat. "
              "Die Dosis ist der Anteil der angeforderten quadratischen Änderung, den beide Seiten des Vergleichs "
              "erreichen. Δ bedeutet strömender Teil minus Kontrolle bei gleicher Dosis.", ""]
    if effects:
        _table(lines, ["Seed", "Seite", "Heads", "Mit Kontrolle", "Dosis", "KA voll", "KN voll", "Δ KA", "Δ KN"], effects)
    else:
        lines += ["Keine auswertbaren Eingriffe.", ""]
    lines += ["### Treffen die drei Vergleiche dieselben Teile?", "",
              "Für die beiden in V12 ausgewählten Teile jedes Heads stehen hier zusätzlich die Strömung ihrer "
              "Vereinigung über beiden Kontrollen, der Störungsvergleich auf diesen Heads und die Abweichung "
              "von additivem KA-Schaden im Vergleich zum Zufall. Positive Differenzen sprechen jeweils für "
              "die Vorhersagerichtung. Diese Gegenprobe hat kein eigenes Urteil.", ""]
    common = []
    for seed, record in r["study"].items():
        for side in SIDES:
            pair = record["A2"][side].get("paired")
            if pair:
                damage = r.get("effects", {}).get(seed, {}).get(side, {}).get("v12")
                common.append((seed, side, len(pair["heads"]), f"{pair['dense']}/{pair['neurons']}",
                               _ci(pair["own"]), _ci(pair["over_mix"]), _ci(pair["v11"]),
                               _ci(damage["random_minus_observed"] if damage else None)))
    _table(lines, ["Seed", "Seite", "Heads", "Dichte / alle Neuronen", "Eigene", "Über Mischung", "Störung", "KA"], common)
    lines += ["### Ausgewählte Neuronen und Prüfung auf Fenster 1024", ""]
    selected = []
    for seed, items in r["selection"].items():
        for c in items:
            p = r["study"][seed]["A2"][c["side"]]["heads"][c["head"]]["parts"]
            excess = {tuple(g): est for g, est in zip(p["selection"]["parts"], p["excess"])}
            selected.append((seed, c["side"], c["head"], _ids(c["first"]), _ci(excess[tuple(c["first"])]),
                             _ids(c["second"]), _ci(excess.get(tuple(c["second"]))), _ids(c["control"]), _ci(p["control_excess"])))
    _table(lines, ["Seed", "Seite", "Head", "A", "Eigene A", "B", "Eigene B", "Kontrolle", "Eigene Kontrolle"], selected)
    lines += ["## F4 · Gleiche Strömung nach anderem Start?", "",
              "Differenz der eigenen Strömung A2 minus A2dense über alle Paare, daneben der Median der "
              "Ähnlichkeit zugeordneter Teilspuren. Ein Intervall um null belegt keine Gleichheit.", ""]
    _table(lines, ["Seed", "Seite", "Alle 128", "Dichter Block", "Teilspuren"], paths)
    lines += ["## F5 · Fallen die Aktivierungen schneller?", "",
              "Schiefe der Änderung der ReLU-Höhe dichter Neuronen. Ein negativer Wert bedeutet einen längeren "
              "linken Schwanz der Änderungen. Die Differenz zur Zufallsrichtung prüft, wie viel davon spezifisch ist.", ""]
    _table(lines, ["Seed", "Seite", "A2", "Zufall", "Differenz"], put)
    lines += ["## V13 · Gemeinsame oder bedingte Abbildung?", "",
              "Korrelation der eigenen Strömung mit dem Gewinn an quadratischer Genauigkeit über Bedingungen. "
              "Eriks Hypothese geht über die beiden Begriffe bei Lehman und Stanley hinaus.", ""]
    _table(lines, ["Seed", "Seite", "Bedingungen", "Pearson-r"], replacement)
    lines += ["## Native Gegenprobe", "", f"Erste {r['prior']['documents']} Dokumente in Fenster 0. Die ersten fünf Spalten nach der "
              "Seite betreffen kontinuierliche Leser, die letzte Zehnergruppen bei 70 % Feuerrate.", ""]
    _table(lines, ["Leser", "Echt", "Markow", "Gemischt", "Wortinneres", "Außerhalb", "70 %"],
           [(s, *[_ci(r["prior"][s]["continuous"][k]["corrected"]) for k in
                   ("real", "markov", "shuffled", "wortinneres", "ausserhalb")],
             _ci(r["prior"][s]["groups"]["70"]["corrected"])) for s in (*SIDES, "random")])
    lines += ["## Reichweite", "",
              "Alle Intervalle ziehen ganze Dokumente und schließen die Selbstprodukte mehrfach gezogener "
              "Dokumente aus. Sie gelten bei festen Lesern, Schwellen, Gruppen und Ersatzabbildungen. Die Suche "
              "kann andere Teile übersehen. Relative Trennbarkeit und nahezu additive Schäden beweisen keine "
              "vollständige Faktorisierung. V10 betrifft den dichten Block, V11 und V12 lokale Gruppen. Eine "
              "gemeinsame Deutung setzt voraus, dass die Befunde dieselben Gruppen und Bedingungen betreffen.",
              "", "Alle Einzelwerte, Head-Klassen, Maskengrößen und fehlenden Vergleiche stehen in `summary.json`.",
              "", f"Vorhersagen im Laufbuch unter `{r['plan_sha256']}`.", ""]
    return "\n".join(lines)
