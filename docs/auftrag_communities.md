# Auftrag an Codex: Korrelate des Dauerfeuers in den Neuron Communities von Llama

Stand 28.12.2026. Auftraggeber ist Erik. Claude prüft deinen Code und startet den Lauf. Die Arbeit
ist explorativ und ändert das Urteil der Studie nicht. Ändere diese Datei nicht.

## 1. Worum es geht

Die Studie fragt, ob das Dauerfeuer der ReLU-Q/K-Neuronen von Pythia-410m (Schicht 10)
strukturiertes Standardverhalten ist. Das Urteil lautet „nicht entscheidbar“ (`docs/befund.md`,
Abschnitt 1).

Explorativ ist ein Teil geklärt:
- Die KA-Lücke wächst mit dem Surprisal. S, H(t−1) und H(t) erklären etwa drei Viertel dieses
  Anstiegs, ein Viertel bleibt ungeklärt.
- Wiederholte Tokenpaare und das Wortinnere halbieren den Teil dieses Viertels, der innerhalb der
  Dokumente liegt.
- Die dichten Neuronen reagieren deutlich auf Buchstabencodes. Den Rest erklärt das nicht.

Eriks Idee: nicht auf einzelne Buchstaben oder Kategorien schauen, sondern auf Netzwerke von
Neuronen. Solche Netzwerke sind die Neuron Communities von Llama-3.1-8B (neuron-communities,
Commit `31b1720`, Release `2026-11-12-4c7e9dd`). Gesucht sind zwei Dinge:
- Communities, deren Aktivität auf denselben Texten mit dem Dauerfeuer und dem ungeklärten
  Viertel zusammenhängt.
- Emergenz in ihnen: Eine Community trägt mehr als ihr bestes Einzelneuron.

Der Weg ist indirekt. Llama-Neuronen lassen sich den Pythia-Q/K-Neuronen nicht zuordnen
(`docs/entropie.md`, „Grenze des Transfers“). Verglichen wird nur, was beide Modelle an
derselben Textstelle tun.

## 2. Rahmen

- **Branch:** `codex/dauerfeuer-communities`, abgezweigt vom aktuellen Stand von
  `claude/cool-thompson-krzd5p`.
- **Sprache:** Code und Kommentare auf Englisch, Bericht und Methodendoku auf Deutsch.
- **Nicht ändern:**
  - `docs/praeregistrierung.md` und `docs/praeregistrierung.sha256`
  - `docs/befund.md` und `docs/nachtrag.md`
  - `configs/` und diese Datei
  - Bestehende Module importierst du nur; ihr Verhalten bleibt unverändert.
- **Nichts erfinden:**
  - Pfade, Modell-IDs, Revisionen, Hook-Punkte, Schwellen und Hyperparameter erfindest du
    nicht. Du nimmst sie aus Code und Release von neuron-communities und nennst Datei und Commit.
  - Was du nicht belegen kannst, kennzeichnest du als Annahme.
  - Widerspricht eine Quelle diesem Auftrag (etwa weil es γ = 256 im Release nicht gibt), halte
    an und schreib das in die Rückgabe.
- **nofire ist öffentlich:**
  - Keine Links auf private Repos oder Drive, keine persönlichen Daten.
  - Keine Daten aus dem Release ins Repo. Der Code liest die Release-Dateien von einem lokalen
    Pfad und prüft ihre SHA-256.
  - neuron-communities nennst du nur so, wie `docs/entropie.md` es tut.
- **Lauf:**
  - Er schreibt nur nach `OUT/explorativ/communities/`.
  - Ins Netz geht er nur für die Modellgewichte.
  - Starten wird ihn Claude, nicht du.
- **Annahmen:** Offene Punkte entscheidest du selbst und führst sie in der Rückgabe als Annahme
  auf.

## 3. Faktenbasis

Alle Angaben stammen aus `docs/befund.md` (Abschnitte 1, 2 und 5) und aus den Berichten unter
`OUT/explorativ/`. Weicht etwas ab, gilt der Befund. Drei Zahlen stehen für die Seeds 0, 1 und 2.

**Aufbau.**
- Modell und Messort:
  - Pythia-410m, Revision `9879c9b5…`, Schicht 10, 16 Heads.
  - Q und K bestehen aus ReLU-Neuronen nach Goodfire. Der Deckel liegt bei 7 % Feuerrate je
    Neuron.
  - „Dicht“ heißt: Feuerrate ≥ 20 % im primären Fenster.
- Arme:
  - A1 hat den Deckel.
  - A2 hat keinen Deckel je Neuron, aber dasselbe Budget. Es hat 95–105 % der aktiven Neuronen
    von A1.
  - A3 hat einen statischen Pfad mit 64 Werten je Head und Seite.
  - A4r1 bis A4r8 haben einen Seitenkanal B(Ax) vom Rang r.
  - Trainiert ist mit 100 M Tokens und 3 Seeds.
- Daten:
  - Trainiert ist auf `val.jsonl.zst`, ausgewertet auf 200 Dokumenten aus `test.jsonl.zst`
    (monology/pile-uncopyrighted).
  - 15 der 200 Dokumente teilen eine Folge von ≥ 50 Tokens mit dem Trainingsstrom.
- Die KA-Lücke je Token und Head ist KL(nativ‖A1) − KL(nativ‖A2) der Attention-Muster. Positiv
  heißt: A2 liegt näher am nativen Modell.

**Das Dauerfeuer.**
- Dichte Neuronen (Query, Key) je Seed: (158, 136), (161, 137), (163, 143). Sie tragen in A2 einen
  Kreditanteil von 0,9989 auf der Query-Seite und 0,8318 auf der Key-Seite.
- Sie feuern auf 66–75 % der Tokens. Ihre Nachbarn im selben Head feuern auf 0,03–0,16 %.
- KA-Werte: A1 0,2055, A2 0,1755, A3 0,1631.
  - Die Lücke von 0,030 (15 %) entsteht in den positionellen (5) und den gemischten (6) Heads.
  - In den inhaltlichen Heads (5) ist A2 schlechter als A1: 0,2782 gegen 0,2586.
  - Auf KN ist A2 in jedem Seed schlechter.
- Dauerfeuer entsteht an jedem Pythia-Checkpoint von step4000 bis step143000. Auch in Qwen3-1.7B
  entsteht es, mit 272 dichten Query- und 135 dichten Key-Neuronen.

**Entfernen, Mitteln, Linearisieren.**
- Ohne den dichten Block steigt KL_KA um 3,72. Das ist das 21-Fache der KL von A2.
- Ersetzt man den Block durch seinen Mittelwert, ist der KA-Schaden *größer* als beim Nullsetzen:
  3,91 / 3,98 / 3,95 gegen 3,72 / 3,73 / 3,73.
  - Bei KN halbiert der Mittelwert den Schaden: 0,10 gegen 0,215.
  - Auf der Attention-Seite ist der Block also kein konstanter Versatz. Er trägt etwas je Token.
- Mittelwert plus Regression vom Rang 8 kosten 0,392 KL_KA, das 13-Fache der Lücke. Für KN
  gelingt diese Ersetzung, der Restschaden liegt bei 0,005–0,011.
- Ein mittrainierter statischer Pfad (A3) holt dagegen mehr als die ganze Lücke zurück:
  R_KA(0) = 1,41.
- Der Block dicht × dicht trägt 0,984–0,986 der Kovarianz des Logits. Ein Abstandsmodell erklärt
  0,37 seiner Varianz.

**Entropie-Auswertung (Codex, `e33537b`).**
- Die Lücke wächst mit S.
  - In Seed 0 liegt sie in den drei Terzilen bei 0,021 / 0,031 / 0,038. Nach S − H(t−1) ist sie
    flach.
  - Der Anstieg kommt aus den inhaltlichen Heads. Dort liegt die Lücke im unteren Terzil bei
    −0,056 / −0,055 / −0,043 und im oberen bei etwa 0.
  - Gemischte und positionelle Heads liegen in allen Terzilen bei 0,05–0,06.
- Der Unterschied zwischen oberem und unterem Terzil beträgt 0,0166 / 0,0164 / 0,0152.
  - Davon gehen 0,009 über S und 0,002–0,003 über H(t−1).
  - Die übrigen 0,004–0,005 sind das ungeklärte Viertel.
- Bei hohem u feuern die dichten Query-Neuronen seltener, in Seed 0 63,8 gegen 69,1 %. u ist das
  Mittel der z-Werte von H(t−1) und S; „hoch“ heißt ab dem 70. Perzentil.
- Schriftwechsel gibt es 429-mal, in 23 Dokumenten. Am ersten Token der neuen Schrift sinkt H um
  0,87 Nat. Die dichten Key-Neuronen feuern dort 4,2 / 3,5 / 3,3 Prozentpunkte mehr.
- In Qwen3-1.7B wächst die Lücke ebenfalls mit S. Fast die Hälfte des Anstiegs bleibt dort
  unerklärt.

**Semantische Probe (`dauerfeuer/semantik.py`).**
- Der Rest zerfällt in zwei Teile:
  - die *Zusammensetzung*: aus welchen Dokumenten und Positionsbereichen die Terzile stammen;
  - den Rest *innerhalb* der Dokumente.
- Fenster 0:
  - Über alle Heads liegt der Rest bei 0,0041 / 0,0046 / 0,0045. Davon sind 0,0013 / 0,0020 /
    0,0019 Zusammensetzung und 0,0027 / 0,0026 / 0,0026 Rest innerhalb.
  - In den inhaltlichen Heads (Seed 0) beträgt der Rest 0,027 von 0,058. Davon sind 0,018
    Zusammensetzung, getragen von Github (0,009) und Pile-CC (0,007).
- Sieben vorab festgelegte Kategorien erklären fast nichts: Der Rest sinkt nur von 0,0038 auf
  0,0037.
  - Tokens mit Ziffern liegen unter der Erwartung (−0,0098).
  - Tokens mit Nicht-ASCII-Bytes liegen darüber (+0,0082).
- Glücksrad, Fenster 0:
  - Wo A2 viel schlechter ist als erwartet, wiederholt der Text etwas: eine Hex-Zeichenkette
    dreimal, einen zitierten Absatz, eine UUID.
  - Wo die dichten Query-Neuronen am stärksten schweigen, steht das Token mitten im Wort
    („Go|alk|ickers“, „N|ank|ai“, „hex|ade|cimal“).
- Geprüft an Fenster 1024:
  - Wiederholtes Tokenpaar (74 009 Tokens): Die Lücke der inhaltlichen Heads liegt bei −0,025.
    Die dichten Query-Neuronen feuern 2,7 / 2,5 / 2,8 Prozentpunkte mehr.
  - Wortinneres (15 695 Tokens): Die Lücke liegt bei +0,023. Die dichten Query-Neuronen feuern
    2,2 / 2,5 / 2,5 Prozentpunkte weniger.
  - Zusammen halbieren beide den Rest innerhalb: über alle Heads von 0,0026 auf 0,0013, in den
    inhaltlichen Heads von 0,0086 auf 0,0037.
- Fenster 1024, alle Heads:
  - Der Rest beträgt 0,0064 von 0,0204.
  - Mit H(t) und beiden Kategorien bleiben 0,0048: 0,0036 Zusammensetzung und 0,0013 Rest
    innerhalb.
  - **Die Zusammensetzung ist jetzt der größere Teil.**
- Querschnitt, nicht geprüft:
  - Über die zehn Pile-Teilmengen gilt: Je mehr die dichten Query-Neuronen feuern, desto
    negativer ist die Lücke der inhaltlichen Heads.
  - Die Spanne reicht von DM Mathematics (56 %, +0,025) bis Github (74 %, −0,050).
  - Spearman: −0,84 in Fenster 0, −0,90 in Fenster 1024.

**Buchstaben und Folgen.**
- Abkürzungen: Die dichten Query-Neuronen feuern 2,0 / 1,8 / 2,5 Prozentpunkte mehr, die Lücke
  bleibt unverändert.
- Tokens aus einem Buchstaben: Die dichten Query-Neuronen feuern 1,5 Prozentpunkte mehr, die
  Lücke der inhaltlichen Heads liegt bei −0,0145.
- Die Buchstabentafel (26 Gewichte, nach S, H(t−1) und H(t)) ist zwischen den Fenstern stabil:
  r = 0,90 / 0,86 / 0,85 für das Feuern.
  - Mehr Feuern bei q, x, m, weniger bei w, f, o, u, y, e.
  - Vom Rest erklärt sie nichts.
- Basenfolgen (100 Dokumente, 7803 Tokens): Die dichten Query-Neuronen feuern 2,9 / 3,3 / 3,4
  Prozentpunkte mehr. Die Lücke wechselt zwischen den Seeds das Vorzeichen.
- Aminosäurefolgen (94 Dokumente, 6691 Tokens): Die dichten Query-Neuronen feuern 4,9 / 4,7 / 4,7
  Prozentpunkte mehr.
  - Die Lücke über alle Heads liegt bei +0,022 / 0,022 / 0,010.
  - Mit Kyte-Doolittle hängen die Buchstabengewichte schwach negativ zusammen: ρ = −0,14 / −0,24
    / −0,46.

**Muster der Indizien.**
- Die dichten Neuronen feuern mehr bei:
  - wiederholten Paaren und Tokens aus einem Buchstaben;
  - Abkürzungen, Basen- und Aminosäurefolgen;
  - Schriftwechseln (Key-Seite) und Github.
- Sie feuern weniger beim Wortinneren, bei hohem u und in DM Mathematics.
- Mehr Feuern geht bei wiederholten Paaren, bei Tokens aus einem Buchstaben und über die
  Teilmengen mit einer schlechteren Lücke der inhaltlichen Heads einher. Bei Abkürzungen und
  Folgen gilt das nicht.
- Das Feuern hängt also an Identität und Form der Tokens. Was davon die Lücke kostet, ist offen.

## 4. Die Brücke

1. **Dieselben Texte.**
   - Verwendet werden die 200 Auswertungsdokumente, Fenster 0 (Tokens 0–1023) und Fenster 1024
     (Tokens 1024–2047), wie in `semantik.py`.
   - Llama bekommt genau die Bytes, die Pythia im jeweiligen Fenster gesehen hat, und nicht mehr.
     Das belegst du aus `dauerfeuer/entropie*.py`.
   - Konventionen wie das BOS-Token übernimmst du aus der Community-Pipeline und belegst sie aus
     deren Code.
2. **Abgleich nach Bytes, ohne Vorgriff.**
   - Pythia-Token t deckt die Bytes [a_t, b_t) ab; die Offsets bestimmst du wie in
     `semantik._spans`.
   - Für t gilt der Llama-Zustand des letzten Llama-Tokens, das bei oder vor b_t endet.
   - Endet ein Llama-Token genau bei b_t, heißt t *exakt*. Die Hauptergebnisse berichtest du
     zusätzlich für die exakten Tokens allein.
   - Mehrbytezeichen, die von einer Tokengrenze geteilt werden, gehören in die Tests.
3. **Aktivierung genau wie in neuron-communities.**
   - Hook-Punkt, Funktion und Schwelle für „aktiv“ übernimmst du und belegst sie aus dem Code.
   - Bevor etwas gerechnet wird, läuft eine Prüfung mit bekannter Antwort gegen Werte, die im
     Release gespeichert sind. Die Toleranzen setzt du als Annahme.
   - Schlägt die Prüfung fehl, bricht der Lauf ab, wie in `sequenzen_measure._compare`.
4. **Community-Signal je Token.**
   - Primär ist der Anteil aktiver Mitglieder, sekundär das Mittel der standardisierten
     Aktivierung.
   - Die Auflösung ist γ = 256 wie in `docs/entropie.md`, es sei denn, das Release begründet eine
     andere.
   - Eine Mindestgröße der Communities setzt du als Annahme.
5. **Llama als Kontrolle.** Bevor eine Community zählt, kommen Llamas eigene Entropie und sein
   eigenes Surprisal an derselben Stelle als Prädiktoren dazu. Sonst misst eine Community nur, dass
   Llama den Text besser vorhersagt.
6. **Pythia-Seite.**
   - Verwendet werden die Werte je Token aus der Entropie-Auswertung, so wie `semantik.py` sie
     liest. Einen neuen Pythia-Lauf gibt es nicht.
   - Die Key-Seite des Feuerns nimmst du nur, wenn die Entropie-Auswertung sie je Token
     speichert.
   - Methode wie in `semantik.py`:
     - Zellen sind Dokument × Positionsbereich, mit Grenzen bei 32 und 128.
     - Fit-Klasse und Zerlegung bleiben gleich.
     - Es gibt 2000 Ziehungen ganzer Dokumente, mit dem Startwert aus
       `summary["bootstrap_seed"]`.

## 5. Kassenbuch statt Markt

Eriks Vorgabe vom 28.12.2026: Ansätze, die nach Angebot und Nachfrage denken, sind ein guter
Ausgangspunkt, aber veraltet. Denk wie ein Kassenbuch, wie eine Blockchain.

- **Ausgangspunkt Markt.** Query-Neuronen fragen nach, Key-Neuronen bieten an, und die Attention
  bringt beides zusammen. Das Dauerfeuer wäre dann eine stehende Nachfrage.
- **Kassenbuch.** Jedes Fenster ist eine Kette von Blöcken, ein Block je Token. Ein Block bucht,
  was an ihm geschieht. Er darf auf frühere Blöcke verweisen, nie auf spätere.

Daraus folgen vier Vorgaben.

1. **Die Bücher schließen.**
   - Für jedes Token, jedes Dokument und jedes Terzil gilt: Die beobachtete Lücke ist die Summe
     der gebuchten Beiträge plus das Konto „ungeklärt“. Das gilt auch für die Zusammensetzung.
   - Der Code prüft, dass die Bücher bis auf Rundung schließen. Die Toleranz ist eine Annahme.
   - Der Bericht zeigt die Zerlegung als Kontenblatt.
2. **Dauerauftrag und Einzelbuchung.**
   - Das Feuern der dichten Neuronen zerfällt je Head in zwei Teile. Der Dauerauftrag wird auf
     jedem Token gleich gebucht. Die Einzelbuchungen sind die Abweichungen je Token.
   - Der Dauerauftrag entspricht dem statischen Pfad von A3. Der Mittelwert schadet mehr als das
     Nullsetzen; also tragen die Einzelbuchungen etwas.
   - Die Communities sollen die Einzelbuchungen erklären, nicht den Dauerauftrag.
3. **Verweise auf frühere Blöcke.** Der stärkste Befund bisher ist Kopieren: Ein wiederholtes
   Tokenpaar verweist auf einen früheren Block. Übertrag das auf die Communities.
   - Für jede Community c und jedes Token t bestimmst du zwei Größen. Der *Kontostand* zählt, wie
     oft c im Fenster schon aktiv war. Das *Alter* misst, wie weit das letzte Mal zurückliegt.
   - Ein *wiederholtes Community-Paar* liegt vor, wenn die Signaturen von t−1 und t im Fenster
     schon einmal so aufeinander folgten, auch bei anderen Tokens. Signatur und Vergleich legst
     du auf Fenster 0 fest (Annahme).
   - Kontostände wachsen mit der Position. Kontrolliere deshalb die Position innerhalb der Zellen
     fein genug, oder normiere mit ihr (Annahme).
   - Für die Zusammensetzung dient der *Kontoauszug*: die Kontostände je Dokument am Ende des
     Fensters. Er geht in das Modell zwischen den Zellen ein.
4. **Festschreiben wie in einer Blockchain.**
   - Der Lauf schreibt die Auswahl auf Fenster 0 mit SHA-256 fest, bevor er Fenster 1024 liest.
     Zur Auswahl gehören die Communities, die Signaturen, m und alle Schwellen.
   - Der Lauf führt ein Laufbuch `ledger.jsonl`. Darin stehen Einträge für die Eingaben mit ihren
     Hashes, die Prüfungen, die Auswahl und die Bestätigung. Jeder Eintrag enthält den SHA-256
     des vorigen.
   - Der Bericht nennt den Hash der Auswahl.

## 6. Anschluss an aktuelle Arbeiten von BurnyCoder

Drei öffentliche Repos von BurnyCoder aus den letzten Tagen berühren diese Frage. Baue den Auftrag
so, dass sich die Ergebnisse in ihren Begriffen besprechen lassen. Was hier steht, ist Claudes
Lesart der READMEs vom 28.12.2026. Lies die Repos selbst und belege jede übernommene Definition mit
dem Commit.

- **Identifizierbarkeit von ReLU-Netzen.**
  - Quelle: `math-proof-width-one-layers-and-identifiability-in-relu-anetworks`, Commit `2997221`,
    ein Lean-Beweis vom 27.12.2026.
  - Kern laut README: Eine ReLU kann eine positive Verschiebung addieren, und die nächste affine
    Abbildung nimmt sie auf. Solche Parameter sind nicht identifizierbar.
  - Als Analogie übertragen, nicht als Beweis: Ein Neuron, das immer feuert, arbeitet linear, und
    die nächste lineare Abbildung könnte es aufnehmen. Das ist der Dauerauftrag aus Abschnitt 5,
    Punkt 2. Identifizierbar ist nur das Schalten.
  - Folge für F2: Prüfe neben dem Anteil feuernder Neuronen auch die Aus-Ereignisse. Wann schweigt
    ein dichtes Neuron? Das Wortinnere ist ein bekanntes Beispiel.
- **Erklärungen per Simulation prüfen.**
  - Quelle: `verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations`,
    Commit `a11184d`, Stand 22.12.2026.
  - Kern laut README: Ein Agent baut aus einer geschriebenen Erklärung ein Netz nach und sieht
    dabei die Gewichte nicht. Verglichen werden die Antwortwahrscheinlichkeiten und die
    Ähnlichkeit der inneren Zustände (HS).
  - Die Brücke von Llama zu Pythia stellt eine Frage derselben Art: Wie gut sagen die Zustände des
    einen Netzes die des anderen voraus? Berichte dafür zusätzlich ein Maß im Sinn seiner HS. Die
    Definition übernimmst du aus seinem Repo.
  - Dazu kommt Frage F8 (Abschnitt 7).
- **Frühere Schichten wiederverwenden.**
  - Quelle: `hyperconnections-attention-residuals-diffusion-llm`, Commit `719ea93`, Stand
    27.12.2026.
  - Kern laut README: mHC hält mehrere Vektoren je Token. AttnRes mischt die Ausgaben früherer
    Schichten.
  - Das passt zum Kassenbuch. Der übliche Residualstrom zeigt nur den Kontostand; AttnRes liest
    einzelne Buchungen früherer Schichten.
  - Folge: Berichte die Community-Signale auch je Schicht ihrer Mitglieder, als Buchungen je
    Schicht. Gefragt ist, ob frühe oder späte Buchungen Feuern und Rest tragen.
- **Mehrere Auflösungen.**
  - Quelle: `top-ai-papers-visualized-alphaxiv`. Es clustert laut Beschreibung „multiscale“;
    gelesen hat Claude das Repo nicht.
  - Folge: Hat das Release mehrere Auflösungen γ, berichte die bestätigten Ergebnisse je γ.

## 7. Fragen

- Ausgewählt wird nur auf Fenster 0, geprüft nur auf Fenster 1024.
- Wie viele Communities du auswählst, legst du vor dem Lauf fest (Annahme). Berichte auch, wie
  viele Kandidaten es gab.
- Auf Fenster 1024 gilt die Holm-Korrektur über die ausgewählten Communities.

- **F1, das Viertel.**
  - Kontrolliert wird für S, H(t−1), H(t), Llamas Entropie und Surprisal, das wiederholte Paar
    und das Wortinnere.
  - Frage: Wie viel vom Rest erklären die Communities darüber hinaus? Getrennt nach
    Zusammensetzung und Rest innerhalb, über alle Heads und in den inhaltlichen Heads.
  - Für die Zusammensetzung brauchst du ein Modell zwischen den Zellen, über die Zellmittel der
    Community-Signale.
- **F2, Korrelate des Dauerfeuers.** Welche Communities hängen über dieselben Kontrollen hinaus
  mit dem Feuern der dichten Neuronen von A2 zusammen?
- **F3, Kategorien als Indizien.**
  - Merkmale: wiederholtes Paar, Wortinneres, Token aus einem Buchstaben, Abkürzung, Ziffer,
    Nicht-ASCII, Schriftwechsel.
  - Auf Fenster 0 suchst du je Merkmal die Communities, die am stärksten damit zusammenhängen.
  - Auf Fenster 1024 prüfst du, ob sie Feuern und Lücke über den Indikator des Merkmals hinaus
    tragen. Erst das wäre mehr als ein neuer Name für das Merkmal.
- **F4, Buchstabennetz.** Gesucht sind Communities, deren Buchstabenprofil (26 Gewichte wie in
  der Buchstabentafel) dem Profil des dichten Feuerns gleicht. Tragen sie den Rest, wo einzelne
  Buchstaben es nicht tun?
- **F5, Emergenz.** Für jede bestätigte Community vergleichst du ihr Signal mit:
  - ihrem besten Einzelmitglied, gewählt auf Fenster 0;
  - Zufallsmengen gleicher Größe, Schicht und Feuerrate, wie in
    `neuron_communities/graph/census.py`;
  - der Curveball-Nullverteilung.
  - Dazu prüfst du eine Nichtlinearität: „mindestens m Mitglieder zugleich aktiv“ gegen die
    lineare Summe, mit m gewählt auf Fenster 0.
- **F6, nur wenn es billig ist.** Steigen die Communities aus F2 auch in den Folgenfenstern aus
  `dauerfeuer/sequenzen*` mit dem Feuern?
- **F7, Kassenbuch.**
  - Erklären die Verweise auf frühere Blöcke (Abschnitt 5, Punkt 3) den Rest innerhalb über das
    wiederholte Tokenpaar hinaus? Das wäre Kopieren auf der Ebene der Communities.
  - Erklärt der Kontoauszug die Zusammensetzung?
- **F8, Erklärung als Simulation.** Der Lauf hat dafür zwei Stufen.
  - `--stage auswahl` liest nur Fenster 0. Diese Stufe schreibt Beispiele je ausgewählter
    Community und schreibt die Auswahl fest.
  - Danach schreibt Claude je Community eine Erklärung in einem Satz, nur aus diesen Beispielen.
    Dazu kommt eine Regel als regulärer Ausdruck über den Text um das Token, in einer JSON-Datei.
    Beides geht mit Hash ins Laufbuch.
  - `--stage pruefung` prüft die Hash-Kette und liest erst dann Fenster 1024.
  - Gefragt ist: Sagt die Regel das Community-Signal und das Feuern besser voraus als vertauschte
    Erklärungen?
  - Sprengt F8 den Rahmen, baue die Stufen so, dass F8 sich später nachrüsten lässt, und sag es in
    der Rückgabe.

## 8. Kontrollen

- Die Pythia-Werte werden mit der Entropie-Auswertung abgeglichen, wie in `semantik.py` und
  `sequenzen_measure._compare`.
- Bekannte Antwort für die Brücke:
  - An exakten Tokens, die beide Modelle gleich zerlegen, müssen Llamas und Pythias H(t) deutlich
    korrelieren.
  - Die Schwelle setzt du als Annahme. Liegt die Korrelation darunter, bricht der Lauf ab.
- Verschiebung: der Llama-Zustand von t−1 und t−2 statt t. Der Effekt muss dabei fallen.
- Tausch: Llama-Zustände eines anderen Dokuments derselben Teilmenge. Innerhalb der Dokumente muss
  der Effekt dabei verschwinden.
- Eine Rechnung ohne die 15 Dokumente, die sich mit dem Trainingsstrom überlappen.
- Jede Zahl steht mit Seed, Fenster und 95-%-Intervall. Ein Strich steht, wo nichts schätzbar ist.

## 9. Ressourcen

- Die GPU-Maschine:
  - 4× A100-40GB, rund 39 GB Platte frei.
  - venv `~/venv` mit scipy 1.15.3, ohne pytest.
  - Beim Start prüft der Code die Versionen; transformers muss Llama 3.1 laden können. Was
    nachzuinstallieren ist, nennst du in der Rückgabe.
- Daten:
  - Die Pythia-Werte liegen unter `OUT = ~/df_out_c`.
  - Manifest, Dokumente und Pile-Dateien liegen unter `DATA = ~/df_out/data`.
- Llama-3.1-8B braucht in bf16 etwa 16 GB.
  - Ziel: höchstens eine GPU-Stunde und höchstens 10 GB Zwischendateien.
  - Braucht dein Entwurf mehr, sag es in der Rückgabe.
- Zugang zum Modell:
  - Erik hat Zugang zu dem gesperrten Modell auf Hugging Face. Vor dem Lauf meldet er die Maschine
    selbst an.
  - Der Code nutzt die gespeicherte Anmeldung von `huggingface_hub`.
    - Er fragt nie nach einem Token und nimmt keins als Argument an.
    - Er schreibt keins in Logs, Berichte, das Laufbuch oder Dateien im Repo.
    - Vor dem Download prüft er, ob die Anmeldung Zugriff auf das Modell hat. Fehlt der Zugriff,
      bricht er mit einer klaren Meldung ab.
  - Frag Erik nicht nach seinem Token.
  - Ein Spiegel kommt nur in Frage, wenn der Code die SHA-256 der Gewichte gegen das Original
    prüft.
- Release-Dateien: Nenne für jede Datei, die der Lauf braucht, Name, Größe, SHA-256 und Herkunft.

## 10. Lieferung

- **Code:** `dauerfeuer/communities*.py`, gestartet mit
  `python -m dauerfeuer.communities --out OUT --data-root DATA --release PFAD --stage auswahl|pruefung …`.
- **Tests:** CPU-Tests ohne Netz, mit synthetischen Daten. Sie decken ab:
  - den Abgleich nach Bytes, auch Mehrbytezeichen und Tokens über eine Grenze;
  - dass es keinen Vorgriff gibt;
  - die Auswahl nur auf Fenster 0;
  - dieselbe Zerlegung wie in `semantik.py`;
  - den Vergleich für die Emergenz;
  - den Abbruch, wenn eine Prüfung fehlschlägt;
  - dass die Bücher schließen;
  - dass Fenster 1024 erst nach dem festgeschriebenen Auswahl-Eintrag gelesen wird;
  - die Hash-Kette des Laufbuchs;
  - den Abbruch der Prüfstufe, wenn die Hash-Kette ungültig ist oder die Auswahl fehlt.
- **Methode:** `docs/communities.md`, auf Deutsch.
- **Ausgabe des Laufs:**
  - Er schreibt `bericht.md`, `summary.json` und `ledger.jsonl` nach `OUT/explorativ/communities/`.
  - Der Bericht ist deutsch, im Stil von `explorativ/sequenzen/bericht.md`. Ganz oben sagt er, dass
    das Urteil „nicht entscheidbar“ bleibt.
- **Rückgabe:** `docs/communities_rueckgabe.md` und ein kurzer Schlusstext, den Erik an Claude
  weiterleitet. Darin stehen:
  - Branch und Commit;
  - der Befehl;
  - die Zahl der Tests;
  - erwartete Laufzeit, Platte und Speicher;
  - was auf der Maschine liegen muss;
  - die offenen Annahmen.
