"""German report for either stage of the exploratory community analysis."""

from __future__ import annotations

from .communities_stats import ALPHA
from .entropie_report import _ci, _num, _table

NAMES = {
    "gap_alle": "KA alle", "gap_inhalt": "KA inhaltlich",
    "zwischen_alle": "KA zwischen, alle", "zwischen_inhalt": "KA zwischen, inhaltlich",
    "dicht_q": "Feuern Q", "dicht_k": "Feuern K", "aus_q": "Aus Q", "aus_k": "Aus K",
    "wiederholung": "Tokenpaar", "wortinneres": "Wortinneres", "switch": "Schriftwechsel",
    "abkuerzung": "Abkürzung", "einzelbuchstabe": "Einzelbuchstabe", "zahl": "Ziffer",
    "nicht_ascii": "Nicht-ASCII", "signal": "Community",
}


def _details(lines, title, header, rows):
    lines.extend([f"<details><summary>{title}</summary>", ""])
    _table(lines, header, rows)
    lines.extend(["</details>", ""])


def _resolutions(records):
    """Keep the primary resolution first even when loading sorted JSON."""
    for g in sorted(records, key=lambda k: (int(k) != 256, int(k))):
        yield g, records[g]


def _selection(lines, result):
    selected = result["selected"]
    lines.extend(["## Auswahl auf Fenster 0", "",
                  "Die Auswahl gilt für alle Seeds. Mehrere Gründe können zur selben Community führen. "
                  "γ = 256 ist die primäre Auflösung.", ""])
    _table(lines, ["γ", "Kandidaten", "Auswertbar", "Ausgewählt"],
           [[g, rec["total"], rec["eligible"], sum(str(c["gamma"]) == g for c in selected)]
            for g, rec in _resolutions(result["candidates"])])
    _details(lines, "Festgeschriebene Communities und Auswahlgründe", ["γ", "ID", "Größe", "Grund"],
             [[c["gamma"], c["id"], c["size"], ", ".join(NAMES.get(k, k) for k in c["reasons"])]
              for c in selected])


def _primary(lines, analysis, gamma, confirm):
    lines.extend(["## F1 und F2 · Lücke und Dauerfeuer", "",
                  "Die KA-Lücke ist KA von A1 minus KA von A2. Positive Werte begünstigen A2. "
                  "Q und K bezeichnen Query und Key in A2. Je Head ziehen wir vom Anteil feuernder "
                  "dichter Neuronen den Dauerauftrag ab, das Fenstermittel. „Aus“ zählt den Anteil, "
                  "der vom vorigen zum jetzigen Token zu feuern aufgehört hat.", "",
                  "Die Tabellen zeigen partielles Pearson-r zum Anteil aktiver Community-Mitglieder. "
                  "Kontrollen sind S(t), H(t−1) und H(t) von Pythia, Entropie und Surprisal von Llama, "
                  "wiederholtes Tokenpaar und Wortinneres. Verglichen wird innerhalb der Zellen aus "
                  "Dokument und Positionsbereich (Grenzen bei 32 und 128). Bei „zwischen“ vergleichen "
                  "wir stattdessen die Zellmittel, gewichtet nach Tokenzahl.", ""])
    header = ["γ", "ID", "Seed", "Ziel"]
    rows, hits, sensitivity, timing = [], [], [], []
    for cid, seeds in analysis["primary"].items():
        for s, outcomes in seeds.items():
            for key, rec in outcomes.items():
                idx = [gamma[cid], cid, s, NAMES[key]]
                row = [*idx, _ci(rec["alle"])]
                if confirm:
                    row.append(_num(rec["holm"]))
                    if rec["confirmed"]:
                        hits.append(row)
                    sensitivity.append([*idx, _ci(rec["exakt"]), _ci(rec["ohne_overlap"])])
                    if not key.startswith("zwischen_"):
                        timing.append([*idx, *(_ci(rec[k]) for k in ("zeitgleich", "lag1", "lag2", "tausch"))])
                rows.append(row)
    if confirm:
        lines.extend(["Bestätigt heißt je Seed und Ziel, dass das Vorzeichen aus Fenster 0 bleibt "
                      f"und p nach Holm über die ausgewählten Communities höchstens {_num(ALPHA)} beträgt. "
                      "Innerhalb der Zellen muss der Betrag von r bei beiden Verschiebungen kleiner "
                      "sein und das Intervall nach Dokumenttausch null einschließen. Ein solches "
                      "Intervall lässt auch kleine Effekte zu.", ""])
        if hits:
            lines.extend(["### Bestätigte Zusammenhänge", ""])
            _table(lines, [*header, "r", "p nach Holm"], hits)
        else:
            lines.extend(["Kein Zusammenhang erfüllt alle Bestätigungsbedingungen.", ""])
        _details(lines, "Alle Bestätigungstests", [*header, "r", "p nach Holm"], rows)
        _details(lines, "Teilgruppen · partielles r", [*header, "Exakte Enden", "Ohne Trainingsüberlappung"],
                 sensitivity)
        _details(lines, "Zeitvergleich auf gemeinsamen Positionen und Tausch innerhalb der Pile-Teilmenge",
                 [*header, "t", "t−1", "t−2", "Anderes Dokument"], timing)
    else:
        _details(lines, "Zusammenhänge im Auswahlfenster", [*header, "r"], rows)


def _books(lines, books):
    lines.extend(["## F1 und F7 · Kontenblatt der KA-Lücke", "",
                  "Alle Beiträge in Nat beziehen sich auf das obere minus das untere Surprisal-Terzil. "
                  "Δ ist der Rest vor der Erweiterung minus dem Rest danach. F1 ergänzt die Kontrollen "
                  "um die aktuellen Community-Signale. F7 ergänzt innerhalb der Zellen frühere "
                  "Kontostände, Alter und wiederholte Signaturpaare. Zwischen den Zellen kommen die "
                  "Endstände je Dokument hinzu. Positive Δ bedeuten eine Abnahme des vorzeichenbehafteten "
                  "Rests. Die Modelle sind im Prüffenster angepasst.", ""])
    header = ["γ", "Seed", "Heads", "Beobachtet", "Δ F1 innerhalb", "Δ F1 zwischen",
              "Δ F7 innerhalb", "Δ F7 zwischen"]
    panels = {"alle": [], "exakt": [], "ohne_overlap": []}
    totals, entries = [], []
    for g, variants in _resolutions(books):
        for variant, seeds in variants.items():
            for s, outcomes in seeds.items():
                for key, rec in outcomes.items():
                    idx = [g, s, NAMES[key]]
                    base = rec["models"]["Kontrollen"] or {}
                    panels[variant].append([*idx, _ci(base.get("observed")),
                                            *(_ci(rec["changes"][f"{q}_{part}"]) for q in ("F1", "F7")
                                              for part in ("unexplained", "unassigned"))])
                    if variant != "alle":
                        continue
                    for name, model in rec["models"].items():
                        m = model or {}
                        totals.append([*idx, name, *(_ci(m.get(k)) for k in
                                                   ("unexplained", "composition", "unassigned"))])
                        for part, label in (("within", "innerhalb"), ("between", "zwischen")):
                            for account, value in m.get(part, {}).items():
                                entries.append([*idx, name, label, NAMES.get(account, account), _ci(value)])
    _table(lines, header, panels["alle"])
    lines.extend(["Die Beiträge innerhalb der Zellen plus der dort ungeklärte Rest und die Zusammensetzung "
                  "ergeben den beobachteten Unterschied. Die Beiträge zwischen den Zellen plus der dort "
                  "ungeklärte Rest ergeben die Zusammensetzung. Die Rechnung schließt vor Rundung "
                  "für die schätzbaren Modelle. Intervallgrenzen lassen sich nicht addieren.", ""])
    _details(lines, "Restkonten nach Modell", ["γ", "Seed", "Heads", "Modell", "Ungeklärt innerhalb",
                                             "Zusammensetzung", "Ungeklärt zwischen"], totals)
    _details(lines, "Einzelne Beiträge auf allen auswertbaren Tokens",
             ["γ", "Seed", "Heads", "Modell", "Ebene", "Konto", "Beitrag"], entries)
    _details(lines, "Kontenblatt nur für exakte Tokenenden", header, panels["exakt"])
    _details(lines, "Kontenblatt ohne Dokumente mit Trainingsüberlappung", header, panels["ohne_overlap"])


def _features(lines, features, gamma, confirm):
    lines.extend(["## F3 und F4 · Merkmale und Buchstaben", "",
                  "Bei den Kategorien steht r für den Zusammenhang zwischen Signal und Merkmal "
                  "nach Kontrolle der Modellgrößen. Bei Buchstaben vergleichen wir die 26 Gewichte "
                  "der Community mit denen des dichten Query-Feuerns. Ein ähnliches Profil allein "
                  "erklärt die KA-Lücke noch nicht.", ""])
    links, adjusted, hits = [], [], []
    estimable = 0
    for feature, groups in features.items():
        for cid, seeds in groups.items():
            for s, rec in seeds.items():
                idx = [gamma[cid], cid, s, NAMES.get(feature, feature)]
                links.append([*idx, _ci(rec["link"])])
                for key, test in rec.items():
                    if key != "link":
                        row = [*idx, NAMES[key], _ci(test["r"]), _num(test["holm"])]
                        adjusted.append(row)
                        if test["holm"] is not None:
                            estimable += 1
                            if test["holm"] <= ALPHA:
                                hits.append(row)
    if not links:
        lines.extend(["Kein Merkmal lieferte eine auswertbare Auswahl.", ""])
        return
    header = ["γ", "ID", "Seed", "Merkmal"]
    _details(lines, "Merkmalsbezug und Profilähnlichkeit", [*header, "r"], links)
    if confirm:
        lines.extend(["Der zweite Vergleich kontrolliert zusätzlich das jeweilige Merkmal oder "
                      "alle 26 Buchstabenzahlen. Holm gilt je Merkmal, Ziel und Seed über alle "
                      "ausgewählten Communities aller Auflösungen.", ""])
        columns = [*header, "Ziel", "r", "p nach Holm"]
        if estimable:
            lines.extend([f"In {len(hits)} von {estimable} schätzbaren Vergleichen liegt p nach Holm "
                          f"bei höchstens {_num(ALPHA)}. Hier gelten keine zusätzlichen Zeit- und "
                          "Tauschbedingungen.", ""])
        else:
            lines.extend(["Die bereinigten Zusammenhänge sind nicht schätzbar.", ""])
        if hits:
            _details(lines, "Zusammenhänge unter der Holm-Schwelle", columns, hits)
        _details(lines, "Alle Vergleiche über das Merkmal hinaus", columns, adjusted)


def _emergence(lines, results, gamma):
    lines.extend(["## F5 · Trägt die Community mehr als ihre Mitglieder?", ""])
    if not results:
        lines.extend(["Es gibt keine bestätigte Community für den Vergleich.", ""])
        return
    lines.extend(["Verglichen werden Beträge partieller Korrelationen. Der Vorsprung ist die Differenz "
                  "zum besten auf Fenster 0 gewählten Einzelmitglied oder zum Mittel der jeweiligen "
                  "Nullverteilung. Δ Schwelle vergleicht mindestens m gleichzeitig aktive Mitglieder "
                  "mit der linearen Summe. Ein Vorteil gegen nur einen Maßstab reicht für Emergenz "
                  "nicht aus. Die Vergleiche nach Bestätigung sind beschreibend.", ""])
    rows, detail, nulls = [], [], []
    for cid, seeds in results.items():
        for s, outcomes in seeds.items():
            for key, v in outcomes.items():
                idx = [gamma[cid], cid, s, NAMES[key]]
                rows.append([*idx, _ci(v["advantage"]), _ci(v["matched"]["advantage"]),
                             _ci(v["curveball"]["advantage"]), _ci(v["nonlinear"])])
                detail.append([*idx, _ci(v["community"]), v["neuron"] if v["neuron"] is not None else "–",
                               _ci(v["single"]), v["m"] or "–", _ci(v["step"])])
                nulls.append([*idx, _ci(v["matched"]["mean"]), _num(v["matched"]["tail"]),
                              _ci(v["curveball"]["mean"]), _num(v["curveball"]["tail"])])
    header = ["γ", "ID", "Seed", "Ziel"]
    _table(lines, [*header, "Δ zum Mitglied", "Δ zum Zufall", "Δ zu Curveball", "Δ Schwelle"], rows)
    _details(lines, "Einzelmitglied und Schwelle mit Vorzeichen",
             [*header, "r Community", "Neuron", "r Neuron", "m", "r Schwelle"], detail)
    _details(lines, "Nullverteilungen · mittlerer Betrag von r und Anteil mindestens so großer "
             "Beträge wie bei der Community (mit Plus-eins-Korrektur)",
             [*header, "Zufall", "Anteil", "Curveball", "Anteil"], nulls)


def _states(lines, analysis, gamma):
    lines.extend(["## F2 · Schichten und Ähnlichkeit der Zustände", "",
                  "Die zweite Messung z mittelt standardisierte Aktivierungen. L bezeichnet die "
                  "Schicht der Mitglieder, deren aktiver Anteil hier separat betrachtet wird. "
                  "Die Schichtvergleiche sind beschreibend.", ""])
    rows = []
    keys = ("gap_alle", "gap_inhalt", "dicht_q", "dicht_k")
    for cid, seeds in analysis["layers"].items():
        for s, targets in seeds.items():
            for label in targets[keys[0]]:
                rows.append([gamma[cid], cid, s, label, *(_ci(targets[k][label]) for k in keys)])
    _details(lines, "Partielles r nach Schicht und für z",
             ["γ", "ID", "Seed", "Signal", *(NAMES[k] for k in keys)], rows)
    lines.extend(["HS vergleicht alle ausgewählten Community-Signale einer Auflösung mit den "
                  "Einzelbuchungen der Pythia-Heads. Die beiden Richtungen zeigen das auf [0, 1] "
                  "begrenzte R² einer fünffachen Kreuzvalidierung nach Dokumenten. HS ist ihr "
                  "harmonisches Mittel je Seite. Hohe Vorhersagbarkeit belegt keinen gemeinsamen "
                  "Mechanismus.", ""])
    _table(lines, ["γ", "Seed", "Seite", "Llama → Pythia", "Pythia → Llama", "HS"],
           [[g, s, side.upper(), *(_ci(v[k]) for k in ("forward", "reverse", "hs"))]
            for g, seeds in _resolutions(analysis["hs"]) for s, sides in seeds.items()
            for side, v in sides.items() if side != "mean"])


def _rules(lines, results, gamma):
    lines.extend(["## F8 · Erklärungen als Textregeln", "",
                  "Jede Regel sieht nur den Text bis zum aktuellen Token. Die eigene Regel wird mit "
                  "dem Mittel aller schätzbaren fremden Regeln verglichen. Für die Community zählt "
                  "das vorzeichenbehaftete partielle r, für das Feuern das partielle r². "
                  "Ein positives Δ spricht für die eigene Regel. Der Community-Vergleich hängt "
                  "vom Trainingsseed der Pythia-Arme nicht ab.", ""])
    rows, deltas = [], []
    for cid, seeds in results.items():
        for s, outcomes in seeds.items():
            for key, v in outcomes.items():
                if key == "signal" and s != next(iter(seeds)):
                    continue
                d = v["difference"]
                if d and d["lo"] is not None:
                    deltas.append(d)
                rows.append([gamma[cid], cid, "alle" if key == "signal" else s, NAMES[key],
                             *(_ci(v[k]) for k in ("own", "swapped", "difference"))])
    if deltas:
        lines.extend([f"Von {len(deltas)} schätzbaren Intervallen für Δ liegen "
                      f"{sum(d['lo'] > 0 for d in deltas)} vollständig über und "
                      f"{sum(d['hi'] < 0 for d in deltas)} vollständig unter null. "
                      "Das sind beschreibende Vergleiche ohne Korrektur für Mehrfachtests.", ""])
    else:
        lines.extend(["Kein Intervall für den Regelvergleich ist schätzbar.", ""])
    _details(lines, "Eigene und vertauschte Regeln",
             ["γ", "ID", "Seed", "Ziel", "Eigene", "Vertauscht", "Δ"], rows)


def _checks(lines, checks):
    bridge, ref = checks["bridge"], checks["pythia"]
    lines.extend(["## Abgleich", "",
                  f"Bei {bridge['exact']} Tokens stimmen die Byteenden überein, bei {bridge['identical']} "
                  "auch die Anfänge. Auf diesen identischen Abschnitten korrelieren die Entropien "
                  f"H(t) beider Modelle mit r = {_ci(bridge['correlation'])}. Diese Messung ist "
                  "für alle Seeds gleich. "
                  f"{ref['overlap']} Dokumente teilen eine Tokenfolge mit dem Trainingsstrom.", ""])
    kat = checks.get("kat", {})
    if "active_members" in kat:
        lines.extend([f"Die Kontrollaufgabe aus dem Release bestand Llama mit {kat['active_members']} "
                      "aktiven Mitgliedern und übereinstimmendem wahrscheinlichstem Token. "
                      f"Die absoluten Abweichungen betragen {_num(kat['probability_error'])} bei dessen "
                      f"Wahrscheinlichkeit und {_num(kat['kl_error'])} Nat bei der KL-Divergenz.", ""])
    rows = []
    for s, rec in ref["seeds"].items():
        for side in ("q", "k"):
            if side in rec:
                v = rec[side]
                rows.extend([s, side.upper(), h, _ci(ci)] for h, ci in zip(v["heads"], v["standing_ci"]))
    if rows:
        _table(lines, ["Seed", "Max. Abweichung KA-Abgleich", "Feuerrate Q (Prozentpunkte)",
                       "Feuerrate K (Prozentpunkte)"],
               [[s, _num(v["ka_max_abs"]), _num(v["q"]["max_abs"]), _num(v["k"]["max_abs"])]
                for s, v in ref["seeds"].items()])
        _details(lines, "Daueraufträge im Abgleich mit der Entropie-Auswertung",
                 ["Seed", "Seite", "Head", "Feuerrate (%)"], rows)


def render(result: dict) -> str:
    confirm = result["stage"] == "pruefung"
    stage = "Prüfung" if confirm else "Auswahl"
    lines = ["# Dauerfeuer und Neuron Communities · explorativ", "",
             "Das Urteil der Studie bleibt „nicht entscheidbar“.", "",
             f"**{stage} auf Fenster {result['offset']}** · SHA-256 der Auswahl "
             f"`{result['selection_sha256']}`", "",
             ("Alle Schätzungen unten stammen aus dem Prüffenster 1024. Die Auswahl aus Fenster 0 "
              "steht in `auswahl_summary.json`." if confirm else
              "Diese Stufe beschreibt nur Fenster 0. Die Beispiele für die Erklärungen stehen in "
              "`beispiele.json`. Die Bestätigung auf Fenster 1024 steht aus."), "",
             f"Eckige Klammern zeigen 95-%-Perzentilintervalle aus {result['reps']} gepaarten "
             f"Ziehungen ganzer Dokumente mit Zurücklegen, Startwert {result['bootstrap_seed']}. "
             "Ein Strich bedeutet nicht schätzbar.", ""]
    analysis = result["analysis"]
    gamma = {c["id"]: c["gamma"] for c in result["selected"]}
    _selection(lines, result)
    if confirm:
        _books(lines, analysis["books"])
    _primary(lines, analysis, gamma, confirm)
    _features(lines, analysis["features"], gamma, confirm)
    if confirm:
        _emergence(lines, analysis["emergence"], gamma)
        _states(lines, analysis, gamma)
        lines.extend(["## F6 · Folgenfenster", "",
                      "Die Frage bleibt offen. Weitere Folgenfenster erfordern einen eigenen "
                      "GPU-Lauf mit Llama.", ""])
        _rules(lines, analysis["rules"], gamma)
    _checks(lines, result["checks"])
    return "\n".join(lines)
