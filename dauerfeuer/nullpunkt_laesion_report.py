"""Render the exploratory German handoff from the numerical record only."""

from .laesion_report import appendix
from .entropie_report import CLASSES, _ci, _num, _table

LABEL = {"sentence_start": "Satzanfang", "word_internal": "Wortinneres", "word_start": "Wortanfang",
         "script_change": "Schriftwechsel", "language_change": "Ankerwechsel",
         "stable": "Kein Wechsel", "split_byte": "Getrennte Bytes","words": "Wortklassen", "punctuation": "Satzzeichen", "recoding": "Umkodieren",
         "language": "Sprachwechsel", "copy": "Kopieren", "upper": "Großschreiben",
         "base64_copy": "Base64 kopieren", "fon_copy": "Fon-Base64 kopieren", "hex": "Hex",
         "braille": "Braille", "decode": "Base64 dekodieren", "fon_hex": "Fon-Hex",
         "fon_braille": "Fon-Braille", "fon_decode": "Fon-Base64 dekodieren",
         "stay": "Englisch bleiben", "switch": "Wechsel ins Deutsche",
         "closed": "geschlossen", "open": "offen", "matched_closed": "geschlossen gepaart",
         "matched_open": "offen gepaart", "matched_punctuation": "Satzzeichen gepaart",
         "punct_open": "offen zu Satzzeichen"}


def _selection(lines, result):
    sel = result["selection"]
    lines.extend(["## Grundleistung", "",
                  "Treffer auf den ersten 30 Aufgaben. Die Sprachprobe zählt einmal das erste Pronomen "
                  "und zusätzlich die Sprache einer frei erzeugten Fortsetzung. Der Prüfteil ist getrennt.", ""])
    records = [(LABEL[k], v) for k, v in sel["tasks"].items()]
    records.extend((LABEL[k] + " (frei)", v) for k, v in sel["free"].items())
    _table(lines, ["Aufgabe", "Treffer je Ausgangsmodell", "Mindestzahl", "Auswahl"],
           [[label, ", ".join(f"{k} {n}" for k, n in v["hits"].items()),
             v.get("minimum", result["plan"]["min_language"]), "bleibt" if v["keep"] else "gestrichen"]
            for label, v in records])


def render(result):
    lines = ["# Läsion in Schicht 10", "", "**Explorativ. Das Studienurteil bleibt „nicht entscheidbar“.**", "",
             f"SHA-256 des Vorhersageeintrags `{result['plan_sha256']}`.", ""]
    _selection(lines, result)
    if result["plan"]["screen_only"]:
        lines.extend(["Nur das unveränderte Pythia auf der CPU. Die A2-Prüfung und V5/V6 stehen aus.", ""])
    else:
        lines.append(appendix(result))
        _results(lines, result)
    return "\n".join(lines)


def _stage(key):
    return {"0": "Null", "1": "Mittelwert", "dense_0": "Dicht → Null, gepaart",
            "dense_1": "Dicht → Mittel, gepaart", "sparse_0": "Kontrolle Null",
            "sparse_1": "Kontrolle Mittel"}.get(
        key, key.replace("alpha_", "α = ") if key.startswith(("A", "alpha_")) else "λ = " + key)


def _results(lines, result):
    plan, results = result["plan"], result["results"]
    main = results["pooled"]
    lines.extend(["## Ergebnisse im Seed-Mittel", "", plan["rules"]["basis"], "",
                  "Alle Vergleiche sind explorativ und ohne Mehrfachtestkorrektur. Die Intervalle erfassen "
                  "Stichprobenvariation bei festen Seeds, Masken, Paaren und Aufgaben.", ""])
    _table(lines, ["Frage", "Vorhersage", "Urteil"],
           [[v, pred, main[v]] for v, pred in plan["predictions"].items()])
    lines.extend(["Der Rasterabgleich für Null und Mittelwert ist bestanden. Schäden in Nat sind die "
                  "KL zum nativen Modell mit Eingriff abzüglich derselben KL mit A2. "
                  "A1 wurde getrennt trainiert. λ ersetzt durch λ mal Strommittel, α skaliert den "
                  "wirklichen Block. Bei α = 0 gilt die Zeile Null. Die übrigen Heads gehen immer mit ein.",
                  "", "## V5 · Key 0", "", plan["rules"]["V5"], "",
                  "Δ bedeutet Mittelwert minus Null. Der Anteil ist ein Bruch, auch Werte unter 0 oder "
                  "über 1 sind möglich. Ein Strich kennzeichnet fehlende Schätzbarkeit.", ""])
    _table(lines, ["Seed", "Heads", "Δ Key 0", "Δ Rest", "Δ KA", "Anteil", "Gültige Ziehungen"],
           [["Mittel" if key == "pooled" else key, CLASSES[group],
             *[_ci(d[k]) for k in ("sink", "rest", "total", "share")], (d["share"] or {}).get("n_boot", "–")]
            for key, run in results.items() for group, d in run["sink"].items()])
    lines.extend(["## V6 · Läsionsprofil", "", plan["rules"]["V6"], "",
                  "KN an Position t wird nach dem tatsächlichen Folgetoken t+1 gruppiert. "
                  "ΔNLL ist der zusätzliche Verlust auf genau diesem Ziel. Größeres KN allein "
                  "belegt keine Auslassung. Sprachwechsel bedeutet Englisch → Deutsch gegen "
                  "Englisch → Englisch. Umkodieren bedeutet Großschreiben gegen unverändertes Kopieren.", ""])
    comparisons = main["stages"]["0"]["comparisons"]
    _table(lines, ["Null gegen A2", "Schaden erste Gruppe", "Vorsprung", "Nur Einstieg", "Urteil"],
           [[LABEL[k], _ci(v["contrasts"].get("damage")), _ci(v["contrasts"].get("gap")),
             _ci(v.get("first_gap")), v["status"]] for k, v in comparisons.items()])
    missing = result["matching"]["excluded_focus"]
    lines.extend(["Auf geraden Dokumenten ohne passenden offenen Partner blieben "
                  + (", ".join(missing) if missing else "keine") + ". "
                  "Die Rohwerte bleiben sichtbar. Die einzelnen Wortpaare stehen in summary.json. "
                  "Satzzeichen sind separat ausgewiesen.", ""])
    profile = main["stages"]["0"]["profile"]
    _table(lines, ["Folgetoken", "Anzahl", "Dokumente", "KN Null", "ΔNLL Null", "KN Mittel", "KN A1"],
           [["Sprach- oder Schriftwechsel" if k == "switch" else LABEL.get(k, k), v["n"], v["documents"], _ci(v["kn"]), _ci(v["nll"]),
             *[_ci(main["stages"][s]["profile"][k]["kn"]) for s in ("1", "A1")]] for k, v in profile.items()])
    lines.extend(["### Dosis und Kontraste", "", "Die vier rechten Spalten zeigen den Unterschied "
                  "im KN-Schaden zwischen den Gruppen. Für die beiden Wortvergleiche zählen nur "
                  "Häufigkeitspaare mit ausreichender Abdeckung.", ""])
    names = ["words", "punctuation", "recoding", "language"]
    _table(lines, ["Eingriff", "KA", "KN", *[LABEL[k] for k in names]],
           [[_stage(k), _ci(v["ka"]), _ci(v["kn"]),
             *[_ci(v["comparisons"][c]["contrasts"].get("gap")) for c in names]]
            for k, v in main["stages"].items()])
    lines.extend(["### Prüfung auf den übrigen 30 Aufgaben", "",
                  "Je Aufgabe zählt die ganze Sollfolge ohne Endemarke. KN mittelt zuerst die "
                  "Antwortstellen einer Aufgabe. Der Einstieg betrachtet nur die erste davon. "
                  "Trefferverluste sind Differenzen der Anteile gegenüber A2. Die paarweisen "
                  "Wechsel und exakten Vorzeichentests je Seed stehen in summary.json.", ""])
    if main["tasks"]:
        _table(lines, ["Aufgabe", "Eingriff", "Trefferanteil", "Verlust", "KN-Schaden", "Einstieg"],
               [[LABEL[name], _stage(stage), *[_ci(by_stage[stage][k]) for k in
                  ("exact", "loss", "damage", "first_damage")]]
                for name, by_stage in main["tasks"].items() for stage in ("A2", "A1", "0", "1")])
    else:
        lines.extend(["Keine Aufgabe hat die Grundleistung erreicht.", ""])
    if main["free"]:
        lines.extend(["### Freie Fortsetzung", "", "Anteile nach acht gierig erzeugten Tokens. "
                      "Δ Gegensprache misst den Zuwachs gegenüber A2. Gemischte oder unklare Fälle "
                      "zählen gesondert. Der Test erkennt nur einen kurzen Sprachbeginn. "
                      "Neu zählt den Anteil aller Aufgaben mit richtiger Sprache unter A2 und Gegensprache "
                      "unter dem Eingriff. Die letzte Spalte vergleicht den KN-Schaden am Einstieg auf "
                      "diesen Fällen mit den beidseits richtigen. Die Auswahl nach dem Eingriff erlaubt "
                      "nur eine Beschreibung. Sehr wenige Fälle können das Ergebnis bestimmen.", ""])
        _table(lines, ["Hinweis", "Arm", "Englisch", "Deutsch", "Gemischt", "Unklar", "Δ Gegensprache",
                       "Neu", "KN neu − beidseits richtig"],
               [[LABEL[name], stage, *[_ci(dist[k]) for k in
                 ("en", "de", "mixed", "unknown", "opposite_gain", "new", "kn_gap")]]
                for name, by_stage in main["free"].items() for stage, dist in by_stage.items()])
    lines.extend(["## Energiegleiche Kontrolle", "",
                  "Dicht minus nicht dicht bei gleicher Änderung der Q/K-Norm je Vektor. "
                  "Reicht die verfügbare Norm nicht, sind beide Eingriffe schwächer. "
                  "Die letzten vier Spalten vergleichen die jeweiligen KN-Kontraste.", ""])
    _table(lines, ["Ziel", "KA", "KN", *[LABEL[k] for k in names]],
           [[_stage(key), _ci(d["ka"]), _ci(d["kn"]), *[_ci(d["gaps"].get(k)) for k in names]]
            for key, d in main["dose_gaps"].items()])
    _table(lines, ["Seed", "Ziel", "Seite", "Anteil der Zielenergie", "Vektoren", "Gekürzt", "Davon auf 0"],
           [[s, _stage(k[0]), k[-1].upper(), _num(d["fraction"]), d["requested"], d["reduced"], d["unavailable"]]
            for s, audit in result["dose"].items() for k, d in audit["documents"].items()])
    lines.extend(["Die Dosis je Aufgabe und alle Werte je Seed stehen in summary.json. "
                  "Bei fehlender gemeinsamer Energie ist kein Spezifitätsvergleich möglich.", ""])
