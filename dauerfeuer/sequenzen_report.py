"""German report for the exploratory sequence-token comparison."""

from .entropie_report import _ci, _num, _table
from .sequenzen_stats import ALPHABET, KYTE_DOOLITTLE

NAMES = {"gencode": "Basenfolgen", "aminosaeure": "Aminosäurefolgen"}
OUTCOMES = {"gap_inhalt": "KA-Lücke, inhaltliche Heads", "gap_alle": "KA-Lücke, alle Heads",
            "dicht_q": "A2 Query (%)", "A2_k": "A2 Key (%)",
            "A2dense_q": "A2dense Query (%)", "A2dense_k": "A2dense Key (%)"}


def _check(lines, check):
    tol = check["tolerances"]
    lines.extend(["## Abgleich mit der Entropie-Auswertung", "",
                  "Verglichen wurden die Dokumente 0, 1 und 2 im Fenster 0, bei den Armen über alle Seeds "
                  "und Heads. Die Tabelle zeigt maximale absolute Abweichungen. Bei den dichten Neuronen "
                  "steht daneben der größte Anteil abweichender Zählungen über die Seeds.", "",
                  f"Angenommene Toleranzen sind {_num(tol['native_nats'])} Nat für native Größen und "
                  f"{_num(tol['ka_nats'])} Nat für die KA-Lücke. Bei den dichten Neuronen darf die Zahl "
                  f"um höchstens {tol['dense_count']} abweichen, bei höchstens "
                  f"{_num(100 * tol['mismatch_fraction'])} % der Vergleiche je Seed, Arm und Seite.", ""])
    labels = {"h": "H(t)", "prior_h": "H(t−1)", "surprisal": "S(t)", "ka_gap": "KA-Lücke"}
    rows = []
    for key, value in check["max_abs"].items():
        if key in labels:
            rows.append([labels[key], _num(value), "Nats", "–"])
        else:
            rows.append([key.replace("_", " "), _num(value), "Prozentpunkte",
                         _num(100 * check["mismatch_fraction"][key])])
    _table(lines, ["Größe", "Maximum", "Einheit", "Abweichende Zählungen (%)"], rows)


def _letters(lines, group, minimum):
    lines.extend(["### Buchstabengewichte für dichte Query-Neuronen von A2", ""])
    if group["tokens"] < minimum:
        lines.extend([f"Unter {minimum} auswertbaren Aminosäure-Tokens entfällt der Buchstabenvergleich.", ""])
        return
    by_seed = {s: rec["dicht_q"]["letters"] for s, rec in group["seeds"].items()}
    lines.extend(["Gewicht in Prozentpunkten je weiterem Vorkommen des Buchstabens im Token. "
                  "Die gemeinsame Regression verwendet nur Folge-Tokens und dieselben Kontrollgrößen. "
                  "Spearmans ρ vergleicht die Ränge aller 20 Gewichte mit der Kyte-Doolittle-Skala. "
                  "Bei fehlenden oder durchweg gleichen Gewichten ist ρ nicht schätzbar. "
                  "Das ist ein Vergleich der Textmessung mit einer Referenzskala.", ""])
    _table(lines, ["Seed", "Spearmans ρ", "Gültige Ziehungen"],
           [[s, _ci(v["spearman"]), (v["spearman"] or {}).get("n_boot", "–")] for s, v in by_seed.items()])
    _table(lines, ["Buchstabe", "Kyte-Doolittle", *(f"Seed {s}" for s in by_seed)],
           [[a, _num(KYTE_DOOLITTLE[a]), *(_ci(v["coefficients"][a]) for v in by_seed.values())] for a in ALPHABET])


def render(result):
    lines = ["# Dauerfeuer auf Basen- und Aminosäurefolgen · explorativ", "",
             "Das Urteil des Hauptrasters bleibt „nicht entscheidbar“. Diese Probe untersucht "
             "Buchstabenmuster im Text. Die Muster belegen keine biologische Herkunft.", "",
             f"{result['model']}, Schicht {result['layer']}, Revision `{result['revision']}`.", ""]
    _check(lines, result["check"])
    if not result["check"]["passed"]:
        lines += ["**Abgleich fehlgeschlagen.** Mindestens eine Abweichung überschreitet die Toleranz. "
                  "Die Sequenzauswertung wurde vor der Textsuche abgebrochen.", ""]
        return "\n".join(lines)

    scan = result["scan"]
    groups = result["groups"]
    lines += ["Der Abgleich liegt innerhalb der Toleranzen.", "", "## Auswahl", "",
              f"Aus {result['dataset']} wurden in Dateireihenfolge bis zu {result['limit']} Dokumente je Art "
              f"ausgewählt. Ausgeschlossen wurden {scan['excluded']} Test- und Stream-Dokumente sowie "
              "identische Kopien. Die Muster folgen der semantischen Probe. Je Dokument zählt ein Fenster "
              f"mit {result['length']} Tokens und mindestens {result['min_tokens']} Folge-Tokens der jeweiligen "
              f"Art. Ziel sind {result['length'] // 2} Tokens Kontext vor dem frühesten Treffer im Dokument. "
              "Ein Dokument kann in beiden Gruppen vorkommen.", ""]
    _table(lines, ["Datei", "Durchsuchte Dokumente"],
           [[k, v["scanned"]] for k, v in scan["files"].items()])
    _table(lines, ["Art", "Ausgewählt", "Mit Vergleich im selben Dokument"],
           [[NAMES[k], v["documents"], v["paired_documents"]] for k, v in groups.items()])
    lines += [f"Unter {result['min_docs']} Dokumenten mit Vergleich werden nur die Anzahlen berichtet. "
              "Die erste Fensterposition entfällt im Vergleich, da ihr die vorherige Vorhersage fehlt.", ""]
    if any("seeds" in g for g in groups.values()):
        lines += ["## Lesart", "",
                  "Die KA-Lücke ist KA von A1 minus KA von A2 in Nats. Positive Werte begünstigen A2. "
                  "Beim Feuern zählt je Head der Anteil aktiver Neuronen unter den als dicht gespeicherten "
                  "Neuronen. Heads mit mindestens einem solchen Neuron zählen gleich. "
                  "Differenzen beim Feuern sind in Prozentpunkten angegeben.", "",
                  "Δ vergleicht Folge-Tokens mit den übrigen Tokens derselben Dokumente, Folge minus übrige. "
                  "Die bereinigte Differenz vergleicht die mittleren Residuen nach gemeinsamer linearer "
                  "Anpassung an S(t), H(t−1) und H(t) innerhalb von Dokument und Positionsbereich "
                  f"(Grenzen bei {', '.join(map(str, result['position_edges']))}). Positive Werte bedeuten "
                  "eine größere Lücke oder häufigeres Feuern auf Folge-Tokens.", "",
                  f"Eckige Klammern zeigen 95-%-Perzentilintervalle aus {result['reps']} gepaarten Ziehungen "
                  f"ganzer Dokumente mit Zurücklegen, Startwert {result['bootstrap_seed']}. "
                  "Ein Strich bedeutet nicht schätzbar. Die Analyse ist beschreibend und verwendet keine "
                  "Korrektur für Mehrfachvergleiche.", ""]
    for key, group in groups.items():
        if "seeds" not in group:
            continue
        training = [r["in_train_range"] for r in group["windows"]]
        lines += [f"## {NAMES[key]}", "",
                  f"{group['tokens']} Folge-Tokens und {group['other_tokens']} übrige Tokens aus "
                  f"{group['paired_documents']} Dokumenten. Davon liegen {training.count(True)} im "
                  f"Dateibereich des Armtrainings. Bei {training.count(None)} ist die Zuordnung unbekannt. "
                  "Der letzte Trainingstext kann nur teilweise verwendet worden sein.", ""]
        rows = []
        for seed, outcomes in group["seeds"].items():
            for name, label in OUTCOMES.items():
                rec = outcomes[name]
                rows.append([seed, label, rec["heads"], *(_ci(rec["raw"][x]) for x in ("target", "other", "difference")),
                             _ci(rec["adjusted"]["difference"])])
        _table(lines, ["Seed", "Größe", "Heads", "Folge", "Übrige", "Δ roh", "Δ bereinigt"], rows)
        if key == "aminosaeure":
            _letters(lines, group, result["min_aa_tokens"])
    return "\n".join(lines)
