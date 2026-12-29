"""German explanation of rule evidence and diagnostic controls."""

from __future__ import annotations

from .entropie_report import CLASSES, _ci, _num, _table
from .laesion_rules import RULES

GROUPS = [("sink",), ("form", "inside"), ("content",), ("switch",), ("tail",)]
NAMES = {"A1": "A1", "0": "Null", "1": "Mittelwert", "delta": "Mittelwert − Null",
         "dense_0": "Dicht → Null¹", "sparse_0": "Kontrolle Null¹",
         "dense_1": "Dicht → Mittel¹", "sparse_1": "Kontrolle Mittel¹"}


def _cell(row, keys):
    evidence = [row[k] for k in keys]
    if any(r["fires"] for r in evidence):
        return "ja"
    if any(not r["contrasts"]["margin"] for r in evidence):
        return "offen"
    return "–"


def appendix(result):
    lines = ["## Läsion × Kategorie", "",
             "Wortpaare und anwendbare Regeln wurden auf geraden Dokumenten festgelegt. Alle hier "
             "gezeigten Dokumentergebnisse stammen aus der ungeraden Hälfte. Die Aufgaben haben eigene "
             "Auswahl- und Prüffälle. Mehrere Kategorien können zugleich zutreffen.", ""]
    _table(lines, ["Eingriff", *[RULES[g[0]][0] for g in GROUPS]],
           [[NAMES.get(stage, "λ = " + stage), *[_cell(row, group) for group in GROUPS]]
            for stage, row in result["rules"].items()])
    lines += ["¹ Gleiche Änderungsnorm je Vektor. „Ja“ setzt Vorauswahl, positive untere Intervallgrenzen "
              "und bei ortsgebundenen Regeln p ≤ 0,05 gegen Zufallszuordnung voraus. Ein Strich bedeutet "
              "keine Auslösung, „offen“ fehlende Daten für mindestens einen Teil. Das oberste Prozent "
              "ändert sich bei Umbenennung nicht. „Multifokal“ misst hier Konzentration. "
              "Form umfasst Wortklasse oder Wortinneres. Switching bezieht sich hier auf Textstellen "
              "mit Sprach- oder Schriftwechsel, die freie Fortsetzung steht gesondert.", "",
              "![Mehrschaden nach Head-Klasse und KN-Profil](laesion.png)", "",
              "### Regelprüfung", "",
              "Für die Senke steht der Beitrag über der Hälfte des Gesamtschadens, für das oberste "
              "Prozent der Überschuss über die Hälfte der positiven KN-Masse. Die übrigen Werte "
              "sind Differenzen der mittleren KN-Schäden. Einheit jeweils Nat je Position. "
              "Zufall vergleicht die Senke mit gleich exponierten frühen Keys, die Wortmerkmale mit "
              "199 Vertauschungen innerhalb des Dokuments. Alle Stufen stehen in summary.json.", ""]
    labels = dict(sink="Senke", form="Geschlossen", inside="Wortinneres", content="Offen",
                  switch="Wechsel", tail="Oberstes Prozent")
    _table(lines, ["Eingriff", "Regel", "Gerade gewählt", "Ungerade, Abstand", "p Zufall"],
           [[NAMES[s], labels[k], "ja" if r["even"] else "nein",
             _ci(r["contrasts"]["margin"]), _num(r["p_random"])]
            for s in ("0", "1", "delta", "A1") for k, r in result["rules"][s].items()])
    lines += ["### Kontrollen der Messbasis", "",
              "Für die erste Zeile werden beide Muster ohne Key 0 neu normiert. Alle weiteren Zeilen "
              "betreffen dieselben Queries ab 576 mit Fensterbeginn 0 oder 512. Gezeigt wird "
              "Mittelwert minus Null. Die Kontextlänge ändert sich mit dem Fensterbeginn.", ""]
    labels = dict(conditional="Bedingte KL ohne Senke", original_total="Gesamt, Beginn 0",
                  original_sink="Key 0, Beginn 0", original_middle="Key 512, Beginn 0",
                  shifted_total="Gesamt, Beginn 512", shifted_sink="Key 512, Beginn 512",
                  sink_change="Neue Senke − alte Senke", same_key_change="Key 512 als Senke − zuvor")
    _table(lines, ["KA-Kontrolle", "Δ in Nat"], [[v, _ci(result["controls"][k])] for k, v in labels.items()])
    base = result["baseline"]
    lines += [f"Die Marginale mittelt native Wahrscheinlichkeiten über {base['prefixes']} echte Präfixe "
              "der geraden Dokumente. Die Kreuzentropien prüfen sie an den nächsten Tokens der "
              "ungeraden Dokumente. Werte über Gleichverteilung warnen vor einer ungeeigneten Basis. "
              "Diese Kontrolle ändert KN und V5 nicht.", ""]
    _table(lines, ["Bit pro Token", "Im Kontext", "Marginale", "EOS allein", "Gleichverteilt"],
           [["Nativ", *[_num(base[k]) for k in ("context", "marginal", "eos", "uniform")]]])
    return "\n".join(lines)


def plot(path, result):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    main = result["results"]["pooled"]
    fig = Figure(figsize=(11, 5.1), dpi=150, facecolor="white")
    FigureCanvasAgg(fig)
    left, right = fig.subplots(1, 2)
    fig.subplots_adjust(left=.125, right=.965, bottom=.26, top=.73, wspace=.63)
    fig.text(.04, .905, "Wo entsteht der Schaden?", weight="bold", size=17, color="#163049")
    fig.text(.04, .84, "Schicht 10   /   ungerade Dokumente und zurückgehaltene Aufgaben   /   Mittel über Seeds",
             size=10, color="#405468")
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=9, pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e1e8eb")
        ax.axvline(0, color="#758594", lw=1)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.set_xlabel("Differenz in Nat", size=9, labelpad=8)
        ax.set_ylim(3.5, -.5)

    def points(ax, series, field, dy, color, label):
        valid = [(i, v[field]) for i, v in enumerate(series) if v.get(field)]
        ax.scatter([], [], label=label, color=color, s=27)
        for i, v in valid:
            if v["lo"] is not None:
                ax.plot([v["lo"], v["hi"]], [i+dy]*2, color=color, lw=1.7)
            ax.scatter(v["value"], i+dy, s=27, color=color, zorder=3)

    left.set_title("KA  ·  Mittelwert minus Null", loc="left", size=11, weight="bold", pad=13)
    left.set_yticks(range(len(main["sink"])), [CLASSES[k] for k in main["sink"]])
    for field, dy, color, name in [("sink", -.13, "#146979", "Key 0"), ("rest", .13, "#b9521d", "Übrige Keys")]:
        points(left, main["sink"].values(), field, dy, color, name)
    right.set_title("KN  ·  Vorsprung des Schadens", loc="left", size=11, weight="bold", pad=13)
    right.set_yticks(range(4), ["Geschlossen", "Satzzeichen", "Umkodieren", "Sprachwechsel"])
    for key, dy, color in [("0", -.18, "#146979"), ("1", 0., "#b9521d"), ("A1", .18, "#504383")]:
        values = main["stages"][key]["comparisons"]
        points(right, [values[k]["contrasts"] for k in ("words", "punctuation", "recoding", "language")],
               "gap", dy, color, NAMES[key])
    for ax in (left, right):
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.28), ncol=3, frameon=False,
                  fontsize=9, handletextpad=.2, columnspacing=.7)
    fig.text(.04, .035, "Punkte mit 95-%-Intervallen. Fehlende Punkte bedeuten unzureichende Daten oder Grundleistung.",
             size=9, color="#405468")
    fig.savefig(path)
