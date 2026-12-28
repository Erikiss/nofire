# Auftrag an Codex: Nullpunkt der Ablation (Eriks Put-Idee)

Stand 28.12.2026. Die Arbeit ist explorativ und ändert das Urteil nicht. Ändere diese Datei nicht.
Es gilt der Rahmen aus `docs/auftrag_communities.md`, Abschnitt 2:
- Sprache: Code und Kommentare auf Englisch, Bericht und Doku auf Deutsch.
- Geschützte Dateien bleiben unverändert.
- Nichts erfinden; was du nicht belegen kannst, ist eine Annahme.
- Das Repo ist öffentlich.
- Den Lauf startet Claude.

## Der Befund

Quelle ist `docs/befund.md`, Abschnitt 2, „Mittelwert statt Entfernen“.
- Ersetzt man den dichten Block von A2 durch seinen Mittelwert, ist der KA-Schaden größer als
  beim Nullsetzen: 3,91 / 3,98 / 3,95 gegen 3,72 / 3,73 / 3,73.
- Bei KN halbiert der Mittelwert dagegen den Schaden: 0,10 gegen 0,215.
- Ein mittrainierter statischer Pfad (A3) holt mehr als die ganze Lücke zurück.

## Eriks Idee

Kurse fallen schneller, als sie steigen, deshalb sind Put-Optionen wertvoll. Vielleicht ist nicht
der Mittelwert schlecht, sondern die Null wirkt wie ein Put: Das Wegnehmen sichert gegen den
Absturz ab. Dann braucht es eine Nullpunktverschiebung.

So übersetzt Claude das:
- **Die KL straft ungleich.** Nimmt ein Arm Attention von einem Key weg, auf den das native
  Modell schaut, wächst der Schaden ohne Grenze. Gibt er einem falschen Key etwas zu viel, bleibt
  der Schaden begrenzt. Das ist das Fallen und Steigen.
- **Null ist für ein ReLU-Neuron ein natürlicher Zustand,** nämlich „aus“. Den Mittelwert nimmt
  das Neuron in keinem einzigen Token an. Er gibt allen Queries dieselbe feste Vorliebe für
  bestimmte Keys.
- **Der Mittelwert minimiert den quadratischen Fehler in q und k, nicht die KL.** Den Nullpunkt,
  der die KL minimiert, kennt bisher niemand.

Stimmt die Idee, sagt „Mittelwert schlechter als Null“ etwas über den Nullpunkt der Messung,
nicht über die Neuronen.

## Fragen

- **N1, Nullpunkt-Skala.** Der dichte Block wird durch λ × Mittelwert ersetzt, mit
  λ ∈ {0; 0,25; 0,5; 0,75; 1; 1,5} (Annahme). Berichte den Schaden auf KA und KN je Seed und
  Head-Klasse.
- **N2, bester Nullpunkt.**
  - Gesucht ist eine Konstante je Head und Seite für die dichten Neuronen.
  - Sie wird auf den Auswertungsdokumenten mit gerader Nummer an minimale KL_KA angepasst. Das
    Modell bleibt dabei eingefroren.
  - Geprüft wird sie auf den Dokumenten mit ungerader Nummer.
  - Getrennt davon wird eine zweite Konstante für KN angepasst.
  - Verglichen wird mit Null, Mittelwert und A3.
- **N3, Put-Test.**
  - Zerleg den KA-Schaden je Token und Key in p·log(p/q) − p + q. Jeder Term ist ≥ 0, und die
    Summe ist die KL.
  - Keys mit q < p bilden die Unterzuweisung, Keys mit q > p die Überzuweisung.
  - Berichte für Null und Mittelwert:
    - Median und Mittel des Schadens je Token;
    - den Anteil der obersten 1 % der Tokens am Schaden;
    - den Anteil der Unterzuweisung.
- **N4, Head-Klassen.** Berichte alles auch getrennt nach positionellen, gemischten und
  inhaltlichen Heads.

## Vorhersagen

Bevor der Lauf rechnet, schreibt er diese Vorhersagen mit Hash in das Laufbuch `ledger.jsonl`.
- **V1:** Die Schadenskurve über λ hat ihr Minimum zwischen 0 und 1.
- **V2:** Auf den Prüfdokumenten schlägt der beste Nullpunkt bei KA sowohl Null als auch den
  Mittelwert.
- **V3:** Der Mehrschaden des Mittelwerts gegenüber Null kommt vor allem aus der Unterzuweisung
  und aus den obersten 1 % der Tokens. Im Median ist der Mittelwert nicht schlechter als Null.
- **V4:** Am stärksten zeigt sich das in den positionellen Heads. Bei KN gibt es diesen Schwanz
  nicht.

Für jede Vorhersage legst du vor dem Lauf fest, wann sie als bestätigt, widerlegt oder offen
gilt. Die Intervalle stammen aus 2000 Ziehungen ganzer Dokumente.

## Lieferung

- **Code:** `dauerfeuer/nullpunkt*.py`, gestartet mit
  `python -m dauerfeuer.nullpunkt --out OUT --data-root DATA`.
  - Der Code nutzt die Gewichte von A2 und A3 aus dem Hauptraster.
  - Er rechnet wie „Mittelwert statt Entfernen“. Die Stelle im Code suchst du selbst.
- **Abgleich vor allem anderen:**
  - Null und Mittelwert müssen die Werte des Befunds auf denselben Daten reproduzieren.
  - Die Toleranz setzt du als Annahme. Liegt eine Abweichung darüber, bricht der Lauf ab.
- **Tests:** CPU-Tests mit synthetischen Daten. Sie prüfen unter anderem:
  - dass die Zerlegung in der Summe die KL ergibt;
  - dass N2 die Prüfdokumente beim Anpassen nicht sieht.
- **Ausgabe:** `bericht.md`, `summary.json` und `ledger.jsonl` nach `OUT/explorativ/nullpunkt/`.
- **Branch:** `codex/dauerfeuer-nullpunkt`.
- **Rückgabe:** `docs/nullpunkt_rueckgabe.md` mit Befehl, Laufzeit, Speicherbedarf und Annahmen,
  dazu ein kurzer Schlusstext für Claude.
