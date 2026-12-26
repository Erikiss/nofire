# Präregistrierung: Was steckt im Dauerfeuer?

Stand: 25.12.2026. Diese Datei wird vor dem Hauptraster festgeschrieben. Ihr SHA-256 steht
in `docs/praeregistrierung.sha256`, zusammen mit den SHA-256 von `docs/entscheidungen.md`
und der drei Konfigurationen (Kern, Pilot, Kalibrierung) und mit dem Commit des Codes. Jede
Ergebnisdatei trägt den Hash dieser Datei mit. Nach dem Festschreiben wird sie nicht mehr
geändert. Abweichungen kommen in `docs/nachtrag.md`, das Ergebnis in `docs/befund.md`.

Bekannt ist zum Zeitpunkt des Festschreibens: die Quellenprüfung
(`docs/quellenpruefung.md`), die Charakterisierung der nativen Heads von Pythia-410m
(`docs/charakterisierung.md`) und ein Rauchtest der Kette mit pythia-70m auf CPU, dessen
Zahlen inhaltlich wertlos sind. Kein Arm ist auf Pythia-410m oder Qwen3-1.7B trainiert
worden.

Die Entscheidungsregel ist in `dauerfeuer/endpoints.py` und `dauerfeuer/verdict.py`
umgesetzt und dort gegen konstruierte Fälle mit bekanntem Urteil getestet. Bei einem
Widerspruch zwischen Code und diesem Text gilt der Text.

## 0. Auf einen Blick

- **Arm 2 ist A2**, der Budget-Arm des Auftrags mit demselben Start wie Arm 1. Der zweite
  Budget-Arm mit dichtem Start (A2dense) ist nur Kontrolle.
- **Ja** verlangt sechs erfüllte Bedingungen: In A2 entsteht Dauerfeuer, der Deckel kostet
  mindestens 10 % Treue, wenige lineare Komponenten ersetzen das Dauerfeuer, ein dichter Pfad
  holt mehr als die Hälfte der Lücke zurück, er schlägt dabei seine Kapazitätskontrolle, und
  die Seeds finden dieselbe Funktion.
- **Nein** verlangt eine belegte Verneinung einer dieser Bedingungen. „Nicht gezeigt“ ist
  nie ein Nein. Alles zwischen Ja und Nein ist **nicht entscheidbar**.
- Ein Ja kann allein auf der Attention-KL beruhen, die auch Trainingsziel ist. Der Befund
  nennt, auf welches Maß es sich stützt.
- „Wenige Komponenten“ heißt Rang höchstens 8 je Head und Seite, in der Schicht also bis zu
  256 Komponenten. Die kleinste ausreichende Stufe wird berichtet.
- Die Regel weicht an benannten Stellen vom Wortlaut des Auftrags ab (Abschnitt 8). Sechs
  Punkte kann Erik vor dem Start anders entscheiden, ohne dass sich dieser Text ändert
  (Abschnitt 13). Ohne Antwort gelten die hier beschriebenen Vorgaben.

## 1. Frage und Hypothesen

Goodfires QK-Neuronen bekommen einen Deckel, der jedes Neuron bestraft, das auf mehr als
7 % der Tokens feuert. Ohne solchen Deckel tragen dichte Neuronen (Feuerrate ab 20 %) in
den fünf Vergleichsmethoden der Quelle 48 bis 97 % des Credits auf der Query-Seite und 27
bis 97 % auf der Key-Seite (Tabelle 1 der Quelle; der Auftrag nennt für die Key-Seite 27 bis
87 %). Dieser dichte Anteil heißt hier Dauerfeuer.

- **Hypothese.** Das Dauerfeuer ist strukturiertes Standardverhalten des Heads. Es lässt
  sich als wenige Rang-1-Komponenten fassen und als kleiner eigener Pfad neben den
  sparsamen Neuronen wieder aufaddieren.
- **Gegenhypothese.** Es ist verzichtbar oder unstrukturiert, und ein kleiner Zusatzpfad
  holt nichts zurück.

## 2. Aufbau

**Modell.** `EleutherAI/pythia-410m`, finaler Checkpoint (Zweig `main`, Commit
`9879c9b5f8bea9051dcb0e68dff21493d67e9d4f`). Ersetzt werden die Q- und die K-Projektion
aller 16 Heads einer Schicht, alles andere bleibt eingefroren. Die Schicht ist
10 (gezählt ab 0), gewählt nach der Regel in Abschnitt 11.

**Daten.** `monology/pile-uncopyrighted`, Revision
`3be90335b66f24456a5d6659d9c8d208c0357119`. Dass die Quelle auf diesen Daten trainiert hat,
ist nicht bekannt (Annahme).

| Teil | Herkunft | Umfang | Zweck |
|---|---|---|---|
| Trainingspool | `val.jsonl.zst`, die ersten 70 554 Dokumente als gepackter Strom | 97 656 Sequenzen zu 1 024 Tokens (100 M Tokens), ein Durchgang | Training |
| Auswertungsdokumente | `test.jsonl.zst`, die ersten 200 Dokumente mit mindestens 2 048 Tokens, ab ihrem ersten Token | Fenster von 1 024 Tokens ab Position 0 (primär), ab 512 und ab 1 024 | alle berichteten Größen |
| zurückgehaltener Strom | `test.jsonl.zst`, die nächsten 256 Dokumente mit mindestens 2 048 Tokens nach dem letzten Auswertungsdokument (dieselbe Auswahlregel), je ab ihrem ersten Token | 256 Sequenzen zu 1 024 Tokens, eine je Dokument | Budgets, Mittelwerte, Regressionen, Trainingsziel |

Ein Dokument aus `test.jsonl.zst`, das wörtlich einem Dokument des Trainingspools oder einem
schon gewählten Auswertungs- oder Strom-Dokument gleicht, wird übersprungen. Teilweise
Überschneidungen mit dem Trainingspool (gemeinsame Folgen von mindestens 50 Tokens) werden je
Auswertungsdokument im Manifest festgehalten, aber nicht ausgeschlossen: Bei Pythia-410m
betrifft das 15 der 200 Auswertungsdokumente, meist Lizenztexte in Quellcode (Abschnitt 9).

**Arme.** Je 128 Neuronen pro Head und Seite, sofern nicht anders angegeben.

| Arm | Definition |
|---|---|
| A1 | Pro-Neuron-Deckel 7 % (Rezept der Quelle) |
| A2 | kein Pro-Neuron-Deckel; die mittlere Feuerrate pro Head und Seite ist auf den Wert gedeckelt, den A1 desselben Seeds auf dem zurückgehaltenen Strom erreicht; Start wie A1 |
| A3 | A1 plus gelernter statischer Vektor in q und in k |
| A4r1, A4r2, A4r4, A4r8 | A3 plus lineare Abbildung vom Rang 1, 2, 4, 8 vom Schichteingang nach q und nach k |
| K0, K1, K2, K4, K8 | A1 mit 1, 2, 3, 5, 9 zusätzlichen gedeckelten Neuronen pro Head und Seite: die kleinste Zahl ganzer Neuronen mit mindestens so vielen Parametern wie der Zusatz in A3, A4r1, A4r2, A4r4, A4r8 |
| LIN | 128 lineare Einheiten ohne ReLU und ohne Deckel, zufälliger Start |
| A1c5, A2c5 | wie A1 und A2 mit Deckel 5 % (A2c5 nimmt sein Budget von A1c5) |
| A2dense | wie A2, aber Start an der exakten Identität (alle Neuronen feuern anfangs auf etwa der Hälfte der Tokens); das Budget wird über die ersten 30 % der Schritte auf den Zielwert abgesenkt |

„Dichter Pfad“ heißt der Zusatz in A3 (Rang 0) und A4r. Die Paare aus Pfad-Arm und
Kapazitätskontrolle sind: A3 und K0, A4r1 und K1, A4r2 und K2, A4r4 und K4, A4r8 und K8.
A3, A4r und K starten funktionsgleich zu A1. Alle Arme eines Seeds teilen ICA-Basis,
Kalibrier-Tokens und Datenreihenfolge.

**Training.** Lokales Ziel wie im Methodenvergleich der Quelle („matching both the layer's
attention pattern and its value-weighted attention block output, without seeing next-token
logits“). Die Quelle nennt weder die Form der beiden Terme noch ihre Gewichte, Lernrate,
Batchgröße oder den Koeffizienten des Deckels. Gesetzt sind hier (Annahmen, begründet in
`docs/entscheidungen.md`):

- Treue-Fehler = KL(natives Muster ‖ Ersatzmuster), gemittelt über Heads und
  Query-Positionen, plus quadratischer Fehler des Attention-Outputs geteilt durch dessen
  mittlere quadrierte Norm; Gewichte 1 : 1.
- Deckel: Σ ReLU(r_j − 0,07)² über die Neuronen einer Seite, r_j die Feuerrate über den
  Batch. Ein Neuron feuert, wenn seine Aktivierung größer als null ist. Der Gradient läuft
  als Straight-Through-Schätzer über die Voraktivierung: Die Ableitung der Feuerrate nach der
  Voraktivierung eines Tokens ist 1 geteilt durch die Zahl der Tokens. Auf einer Seite ohne
  Pinning erreicht er so die Schwelle und die Gewichte des Neurons. Auf einer Seite mit
  Pinning, den Keys, erreicht er nur die Schwelle: Das Pinning zieht dort das Batch-Mittel der
  Positionen ab 1 ab, die Gewichte verschieben das Mittel also nicht, und über alle Positionen
  gemittelt käme ihr Gradient allein von Position 0 (`docs/entscheidungen.md`, Abschnitt 2).
  Sondierung 4 hat beide Wege für die Keys auf Pythia-410m verglichen, die Schwelle allein und
  das Mittel über alle Positionen (`checks/sondierung_deckel/README.md`). Am Ende hielt der
  Deckel in keiner der vier Varianten (je Weg Koeffizient 10 und 100; Abschnitt 14). Einen
  durchgehenden Vorteil der Schwelle allein zeigte die Messung am Ende nicht: Über dem
  1,15-Fachen des Deckels lagen auf der Key-Seite 2,7 gegen 3,3 % der Neuronen bei
  Koeffizient 10 und 2,2 gegen 1,5 % bei Koeffizient 100.
  Budget-Arme: (r̄_h − Budget_h)² auf der mittleren
  Feuerrate r̄_h eines Heads, mal Zahl der Neuronen, in beide Richtungen: A2 soll pro Token
  so viele aktive Neuronen haben wie A1, nicht mehr und nicht weniger.
- Jede Seite ohne Pinning liest x − c statt x, mit festem c: dem Mittel der
  Kalibrierungseingaben. Das sind die Query-Neuronen aller Arme und beide Seiten der
  linearen Kontrolle LIN. Beim Start übernimmt die Schwelle W c, die Funktion bleibt gleich;
  der Export faltet c zurück in die Schwelle. Ohne diese Zentrierung verstummt mit AdamW die
  Mehrheit der Query-Neuronen von Arm 1 (gemessen, `docs/entscheidungen.md`, Abschnitt 2).
  Die Key-Neuronen der übrigen Arme zentriert schon das Pinning der Quelle. Das gilt für alle
  Arme. Die Zentrierung bremst auch die Budget-Arme: Die großen Verschiebungen, mit denen
  einzelne Neuronen dicht feuern, brauchen dann mehr Schritte (Sondierung 2: höchste
  Query-Rate von A2 nach 240 Schritten 0,41 mit, 0,94 ohne Zentrierung). In der Länge des
  Piloten holt A2 zentriert nicht auf (Sondierung 3, `checks/sondierung_deckel/README.md`):
  Es bildet ähnlich viele dichte Neuronen wie ohne Zentrierung (56 gegen 49), aber keines ab
  50 % Feuerrate (ohne: 21), und sein Trainingsziel liegt am Ende 48 % höher; eine zehnfache
  Lernrate der Schwellen ändert daran wenig. Das Risiko: Die Zentrierung kann Lücke und
  Dauerfeuer von A2 kleiner machen, als sie ohne dieses Hindernis wären. Dagegen stehen
  A2dense, das mit dicht feuernden Neuronen startet, die Regel „nicht austrainiert“ (erreicht
  A2dense ein belegt kleineres Trainingsziel, kann A2 nichts widerlegen) und die Variante
  Startpunkt (Abschnitte 4 und 6). Sie machen ein Nein, das nur an einem zu langsam
  trainierten A2 läge, unwahrscheinlicher, ein „nicht entscheidbar“ wahrscheinlicher. Erik
  entscheidet vor dem Start über die Zentrierung (Abschnitt 13).
- 6 103 Schritte zu 16 × 1 024 Tokens. AdamW (Betas 0,9 und 0,99, kein Weight Decay,
  Gradienten-Clipping 1,0) mit Rückprojektion auf die Sphäre; Grundlernrate 1e-3;
  Lernratenplan der Quelle (2 % Aufwärmen, flach bis 75 %, danach Abfall). Die Quelle
  trainiert mit einem anderen Optimierer (NorMuonH).
- Lernraten-Faktor und Koeffizient der Hinge wählt der Pilot nach der Regel in
  Abschnitt 10.

**Trainingsziel** heißt im Folgenden der Treue-Fehler auf dem zurückgehaltenen Strom, ohne
Hinge, gerechnet mit den exportierten Gewichten.

**Seeds.** 0, 1 und 2 für jeden Arm (Vorgabe; siehe Abschnitt 13). Alle Regeln gelten
unverändert für mehr Seeds.

**Was sich bis zum Start noch ändert.** In `configs/pythia410m_core.yaml` nur: die Schicht
(Abschnitt 11), Lernraten-Faktor und Koeffizient nach der Pilot-Regel (Abschnitt 10), die
Seeds (Abschnitt 13) und Kürzungen (Abschnitt 12). Jede andere Änderung an Konfiguration
oder Code ist eine Abweichung und steht im Nachtrag. Der Hash der endgültigen Konfiguration
kommt vor dem ersten Schritt des Hauptrasters in den Nachtrag.

## 3. Messgrößen

Wörtlich nach der Quelle, gemessen auf den Auswertungsdokumenten im primären Fenster:

- **Feuerrate**: Anteil der Tokens, auf denen ein Neuron feuert. **Dicht**: Feuerrate ab
  20 %. Der **dichte Block** eines Heads und einer Seite sind seine dichten Neuronen.
- **Starker Link**: Der native Head legt mindestens 30 % seines Attention-Gewichts auf eine
  Schlüsselposition s > 0, bei einer Query-Position t ≥ 32.
- **Zentrierter Logit-Vorteil**: Δℓ(t, s) = ℓ(t, s) − (1/(t+1)) Σ_{p ≤ t} ℓ(t, p).
- **Paarbeitrag** C_ab: Beitrag von Query-Neuron a und Key-Neuron b zu Δℓ(t, s), gerechnet
  auf den Schreibvektoren nach der Rotation. Terme des dichten Pfads zählen nicht mit.
- **Credit**: Anteil eines Neurons an der positiven Masse eines Links,
  max(Σ_b C_ab, 0) / Σ_a′ max(Σ_b C_a′b, 0), gemittelt über alle starken Links der Schicht;
  ebenso für die Key-Seite. Wie in der Quelle summiert sich der Credit einer Seite über ihre
  Neuronen zu 1: Ein Link ohne positive Masse auf einer Seite zählt für deren Mittel nicht mit
  (das kommt vor, weil der Link am nativen Head bestimmt wird, der Credit aber am Ersatz); die
  Zahl solcher Links wird je Arm und Seite berichtet.
- **Cancellation**: Σ|C_ab| / |Σ C_ab|, Median über die Links. **n80**: kleinste Zahl von
  Paaren, die 80 % der positiven Masse erklärt, Median über die Links.
- **Next-Token-KL** (KN): KL(p_nativ ‖ p_Ersatz) der Next-Token-Verteilung, Mittel über alle
  Positionen. **Attention-KL** (KA): KL(natives Muster ‖ Ersatzmuster), Mittel über Heads
  und Query-Positionen. Beide in float64 aus Logits über log_softmax, Modell in float32.

Schreibweise. m steht für eines der beiden Maße KA und KN. KL_m(a, σ) ist das Mittel über
die 200 Dokumente für Arm a und Seed σ; kleiner heißt treuer. Ohne σ ist das Mittel über
die Seeds gemeint.

| Größe | Definition |
|---|---|
| Lücke L_m | KL_m(A1) − KL_m(A2); relativ l_m = L_m / KL_m(A1) |
| Rückgewinn R_m(a) | (KL_m(A1) − KL_m(a)) / L_m |
| Vorsprung D_m(r) | KL_m(Kontrolle zu Rang r) − KL_m(Pfad-Arm zu Rang r); relativ d_m(r) = D_m(r) / L_m |
| Schaden S_m(Stufe) | KL_m(A2 mit ersetztem dichtem Block) − KL_m(A2) |
| Restschaden ρ_m(j) | S_m(Stufe j) / S_m(nichts) |
| Credit-Anteil DC_Q, DC_K | Credit der dichten Neuronen von A2 je Seite über die Schicht |

Quotienten werden aus den Mitteln von Zähler und Nenner über Seeds und Dokumente gebildet.
„In Seed σ“ heißt: dieselbe Größe aus den Werten dieses einen Seeds, in Zähler und Nenner.
Ungleichungen pro Seed werden ohne Division gelesen, zum Beispiel R_m(a, σ) > 0,5 als
KL_m(A1, σ) − KL_m(a, σ) > 0,5 · L_m(σ). Ist der Nenner in einem Seed nicht positiv, gilt
eine Aussage über den Quotienten dort nicht. In einem Seed ohne dichtes Neuron ist DC = 0
und jeder Schaden S = 0.

## 4. Statistik und Begriffe

**Bootstrap über Dokumente.** Die Dokumente werden mit Zurücklegen gezogen, dieselbe
Ziehung für alle Arme und Seeds: `stats.bootstrap_weights(200, 100 000, seed=0)` im
festgeschriebenen Commit. Mittelwerte und Quotienten nutzen alle 100 000 Ziehungen, die
Mediane über Links (E5) die ersten 10 000. Intervalle sind 95-%-Perzentilintervalle. Die
trainierten Modelle gelten im Bootstrap als fest.

**p-Wert.** Jeder Test vergleicht eine Schätzgröße θ mit einer festen Schwelle θ₀. Für
Mittelwerte und Quotienten ist p der größere von zwei zweiseitigen p-Werten: dem
Perzentil-p-Wert (das Doppelte des kleineren Anteils der Ziehungen diesseits und jenseits
von θ₀, mit +1 in Zähler und Nenner) und dem Bootstrap-t-p-Wert (dasselbe für die
t-Statistik mit dem Standardfehler nach der Delta-Methode, in jeder Ziehung neu gerechnet).
Für Mediane gilt der Perzentil-p-Wert; bei mehr als 8 192 verschiedenen Werten werden die
Mediane der Ziehungen über 8 192 gleich besetzte Klassen gerechnet (Fehler höchstens 1/8 192
der Links, der Punktschätzer bleibt exakt). Ist der Standardfehler einer Größe null oder
kleiner als 1e-12 des mittleren Betrags ihrer Dokumentwerte (bei einem Quotienten: des
mittleren Betrags der Zählerwerte, geteilt durch den Betrag des mittleren Nenners), gilt der
Perzentil-p-Wert allein. Liefert eine Ziehung keinen Wert, zählt sie in beiden Rändern. Ein Test, der sich
nicht rechnen lässt, bleibt in seiner Familie und belegt nichts. Die Tests eines Arms, der
nicht gelaufen ist oder in einer Lesart als nicht gelaufen zählt, lassen sich dort nicht
rechnen.

**Belegt.** θ > θ₀ (oder θ < θ₀) ist belegt, wenn der p-Wert nach Holm-Korrektur in seiner
Familie unter 0,05 liegt und die Schätzung auf dieser Seite. Die Hauptfamilie sind die 52
Tests aus Abschnitt 5; sie schrumpft nicht, wenn Arme gekürzt werden. Jede Kontrolle aus
Abschnitt 6 bildet mit allen ihren Tests eine eigene Familie.

**In jedem Seed.** Jede Aussage, die eine Bedingung erfüllt oder widerlegt, muss zusätzlich
in jedem Seed als Punktschätzung gelten. Zwei Zeilen nennen dafür eine eigene Fassung (E3
und Kapazität, jeweils „widerlegt“), weil die allgemeine dort ein Nein fast ausschlösse.

**Seed-Kriterium.** Für zwei gepaarte Reihen von Seed-Werten x(σ) und y(σ) ist es erfüllt,
wenn (1) jede Differenz x(σ) − y(σ) das Vorzeichen der mittleren Differenz hat, (2) der
Betrag der mittleren Differenz größer ist als die gepoolte Standardabweichung über die
Seeds innerhalb der beiden Reihen, und (3) ein gepaarter t-Test der Differenzen zweiseitig
auf dem 5-%-Niveau verwirft. (2) ist die Forderung des Auftrags. (1) und (3) kommen hinzu,
weil (2) allein bei drei Seeds ohne wahren Unterschied in 29 % der Vergleiche erfüllt ist
(Simulation, Abschnitt 14).

**Kleinster relevanter Effekt.** 10 % der Bezugsgröße der jeweiligen Zeile. Zum Vergleich:
In Tabelle 7 der Quelle kostet der Schritt von 7 % auf 5 % Deckel 19 % in beiden KL.

**Gelaufen, austrainiert.** Ein Arm ist gelaufen, wenn für jeden seiner geplanten Seeds KN
und KA im primären Fenster vorliegen; für A1 und A2 gehören die verschobenen Fenster dazu
(Messkette, Vollständigkeit). Eine Lesart, die weitere Größen eines Arms liest (verschobene
Fenster, Zerlegung, F), verlangt auch diese; fehlen sie, zählt der Arm in dieser Lesart als
nicht gelaufen. Ein abgebrochener Lauf wird einmal wiederholt. A2, A2dense, A3, A4r und K
enthalten A1 als Spezialfall, A2c5 enthält A1c5. Ist das Trainingsziel eines solchen Arms
höher als das seines Spezialfalls und das Seed-Kriterium dafür erfüllt (bei einem Seed
genügt ein höheres Trainingsziel), ist er **nicht austrainiert**. Dasselbe gilt für A2, wenn
A2dense die Budget-Parität einhält und ein auf diese Weise kleineres Trainingsziel erreicht.
Ist A2 nicht austrainiert, sind E1, E2, E4 und der Teil „Block“ von Unterraum nicht
widerlegt; für A2c5 gilt das in der Variante Deckel 5 % ebenso. E3, Kapazität und der Teil
„Pfad“ hängen nur an den dort genannten Armen: Ein schlechter trainiertes A2 macht die
Lücke kleiner und R_m und d_m damit größer, eine Widerlegung dort gilt also erst recht. Ein
nicht austrainierter Pfad-Arm oder Kontroll-Arm zählt für seinen Rang als nicht gelaufen.
Ist ein Trainingsziel unbekannt, ist auch unbekannt, ob der Arm austrainiert ist: Ein Pfad-
oder Kontroll-Arm zählt dann für seinen Rang als nicht gelaufen, und was ein austrainiertes
A2 voraussetzt, ist nicht widerlegt. Damit dabei kein Widerspruch einer Variante verloren
geht, ist dann die Variante Startpunkt (Trainingsziel von A2 oder A2dense unbekannt) oder
die Variante Fenster (Trainingsziel von A1 oder eines Pfad- oder Kontroll-Arms unbekannt)
nicht gelaufen (Abschnitt 6).
E3 kann nur widerlegt sein, wenn A3, A4r1 und A4r8 gelaufen und austrainiert sind, die
Kapazität nur, wenn das zusätzlich für K0, K1 und K8 gilt.

**Fehlende Werte.** Jede Größe muss in der geplanten Form vorliegen: für jeden Seed des
Arms, für beide Maße und jede benutzte Lesart, für jedes der 200 Auswertungsdokumente (für F
jedes der 48), mit 40 Nachbar-Ziehungen je Seed und 10 Nachbar-Werten von F je Seed-Paar,
und endlich. Fehlt eine Größe ganz oder teilweise oder ist sie nicht endlich, ist sie
unbekannt. Eine Prüfung der Messkette, die sie braucht, ist dann nicht bestanden; ein Test,
der sie braucht, lässt sich nicht rechnen; eine Voraussetzung, die von ihr abhängt
(gelaufen, austrainiert, Budget genutzt, Budget-Parität von A2dense), gilt als nicht
gegeben, sodass nichts auf ihr ruhen kann; eine Variante, die sie braucht, ist nicht
gelaufen. Ein unbekannter Wert zählt nie für ein Bestehen oder ein Widerlegen. Ausgenommen
sind die Stufen der Zerlegung in einem Seed ohne dichten Block: Dort gibt es nichts zu
ersetzen, und dieser Seed zählt nach den Regeln für Seeds ohne Block. Nicht ausgenommen sind
die KL des Arms ohne Ersetzung (Stufe 0 der Zerlegung) und der Nenner des Credit-Anteils:
Beide müssen in jedem Seed vorliegen.

**Zustände.** Jede Bedingung ist **erfüllt**, **widerlegt** oder **unklar**. Unklar ist sie
auch, wenn sie sich nicht auswerten lässt, weil eine Voraussetzung fehlt. Wo beide Zeilen
zuträfen, gilt „widerlegt“.

## 5. Primäre Endpunkte und Bedingungen

### E1 Dauerfeuer in Arm 2

Berichtet: Zahl der dichten Neuronen und ihr Credit-Anteil, pro Head und Seite und über die
Schicht. Die Menge der dichten Neuronen bleibt im Bootstrap fest.
Tests: DC_Q gegen 0,05 und DC_K gegen 0,05.

| Zustand | Kriterium |
|---|---|
| erfüllt | A2 hat in jedem Seed ein dichtes Neuron, und (a) für eine Seite ist DC > 0,05 belegt, oder (b) für ein Maß ist S_m(nichts) / KL_m(A2) > 0,10 belegt. |
| widerlegt | A2 hat in keinem Seed ein dichtes Neuron. Oder: Für beide Seiten ist DC < 0,05 belegt, und für beide Maße ist S_m(nichts) / KL_m(A2) < 0,10 belegt. |

Weg (b) gibt es, weil starke Links die Sink-Position und frühe Query-Positionen
ausschließen: Ein Dauerfeuer, das die Attention auf den Sink regelt, trägt dort kaum Credit
und schadet beim Entfernen trotzdem.

### E2 Preis des Deckels

Tests: L_m gegen 0 und l_m gegen 0,10, für beide Maße.

| Zustand | Kriterium |
|---|---|
| erfüllt | Es gibt ein Maß, für das L_m > 0 belegt ist, das Seed-Kriterium für KL_m(A1, σ) gegen KL_m(A2, σ) erfüllt ist und l_m ≥ 0,10 gilt. M* ist die Menge dieser Maße. Für kein Maß ist L_m < 0 belegt. |
| widerlegt | Für beide Maße ist l_m < 0,10 belegt. A2 ist austrainiert und nutzt sein Budget: In jedem Seed hat es auf dem zurückgehaltenen Strom je Seite mindestens 95 % der aktiven Neuronen pro Token von A1. Für kein Maß ist L_m < 0 belegt. |

Ist E2 nicht erfüllt, ist M* leer.

### E3 Rückgewinn

Tests: R_m(a) gegen 0,5 für die fünf Pfad-Arme und beide Maße. Voraussetzung: E2 erfüllt.

Ein Pfad-Arm **holt den Großteil zurück**, wenn für jedes Maß in M* gilt: R_m(a) > 0,5 ist
belegt, und das Seed-Kriterium ist erfüllt für die Mitte zwischen A1 und A2,
½ (KL_m(A1, σ) + KL_m(A2, σ)), gegen KL_m(a, σ).

| Zustand | Kriterium |
|---|---|
| erfüllt | Mindestens ein Pfad-Arm holt den Großteil zurück. |
| widerlegt | Für jeden gelaufenen Pfad-Arm und jedes Maß in M* ist R_m(a) < 0,5 belegt. In jedem Seed gilt R_m < 0,5 für den Arm mit dem größten gelaufenen Rang (er enthält die kleineren Ränge als Spezialfall). |

### Kapazität

Tests: D_m(r) gegen 0 und d_m(r) gegen 0,10 für die fünf Ränge und beide Maße.
Voraussetzung: E2 erfüllt und E3 nicht widerlegt.

Ein Pfad-Arm **schlägt seine Kontrolle**, wenn für jedes Maß in M* gilt: D_m(r) > 0 ist
belegt, das Seed-Kriterium für KL_m(Kontrolle, σ) gegen KL_m(Pfad-Arm, σ) ist erfüllt, und
d_m(r) ≥ 0,10. Ein Rang **trägt**, wenn sein Pfad-Arm den Großteil zurückholt und seine
Kontrolle schlägt. r* ist der kleinste tragende Rang. Er steht nur fest, wenn jeder kleinere
Rang gelaufen und auswertbar ist (Pfad-Arm und Kontrolle zählen in der Lesart: beide Maße
liegen vor, der Deckel hält, beide sind austrainiert) oder nach Abschnitt 12 gekürzt wurde. Sonst ist r*
unbekannt, und der Teil „Pfad“ der Bedingung Unterraum ist unklar.

| Zustand | Kriterium |
|---|---|
| erfüllt | Mindestens ein Rang trägt. |
| widerlegt | Für jeden gelaufenen Rang ist belegt, dass er nicht tragen kann: Für jedes Maß in M* ist R_m < 0,5 belegt, oder für jedes Maß in M* ist d_m(r) < 0,10 belegt. In keinem Seed erreicht der Vorsprung eines Rangs die Hälfte der Lücke: D_m(r, σ) < 0,5 · L_m(σ). |

Berichtet: R_m und D_m(r) für jeden Rang, R_m der Kontrollen und der Anteil ihrer
Zusatzneuronen, die nie feuern.

### E4 Komponentenzahl

In A2 wird der dichte Block jedes Heads auf beiden Seiten zugleich ersetzt: durch nichts,
durch seinen Mittelwert (Stufe 0), durch Mittelwert plus Reduced-Rank-Regression vom Rang
1, 2, 4, 8 auf den Schichteingang (Stufen 1, 2, 4, 8). Angepasst wird auf dem
zurückgehaltenen Strom, gemessen auf den Auswertungsdokumenten.

Tests: S_m(nichts) gegen 0, S_m(nichts) / KL_m(A2) gegen 0,10 und ρ_m(8) gegen 0,10, für
beide Maße. M_D ist die Menge der Maße, für die S_m(nichts) > 0 belegt ist und
S_m(nichts) / KL_m(A2) < 0,10 nicht belegt ist. Für einen Seed mit dichtem Block ist c(σ) die
kleinste Stufe j mit S_m(j, σ) ≤ 0,10 · S_m(nichts, σ) für alle Maße in M_D.

Berichtet: c(σ) pro Seed neben der Zahl der dichten Neuronen pro Block (triviale
Obergrenze), der Konstantanteil 1 − ρ_m(0), ρ_m(j) für jede Stufe, S_m(nichts) / L_m und
S_m(j) / L_m. Fällt ρ_m(j) nicht mit j, nennt der Befund das.

| Zustand | Kriterium |
|---|---|
| widerlegt (verzichtbar) | Für beide Maße ist S_m(nichts) / KL_m(A2) < 0,10 belegt. |
| widerlegt (nicht ersetzbar) | M_D ist nicht leer, und für jedes Maß in M_D ist ρ_m(8) > 0,10 belegt. |
| erfüllt | A2 hat in jedem Seed einen dichten Block, M_D ist nicht leer, für jedes Maß in M_D ist ρ_m(8) < 0,10 belegt, und die Ersetzbarkeit ist spezifisch für die dichten Neuronen (Abschnitt 6, Nachbarn). |

Die Zeilen gelten in dieser Reihenfolge. „A2 hat in jedem Seed einen dichten Block“ meint
alle Seeds; in den übrigen Klauseln meint „in jedem Seed“ die Seeds mit dichtem Block. Für
M_D genügt „belegt“; hat ein Maß in M_D in einem Seed mit dichtem Block S_m(nichts, σ) ≤ 0,
ist E4 unklar. Ist M_D leer, ist c(σ) nicht definiert. Hat A2 in keinem Seed ein dichtes
Neuron, ist jeder Schaden null (Abschnitt 3), und E4 ist widerlegt (verzichtbar).

### Unterraum

Verglichen wird, was der dichte Teil eines Heads zur Attention beiträgt, als Funktion auf
den ersten 48 Auswertungsdokumenten. Der dichte Teil ist einmal der dichte Block in A2
(alle Logit-Terme, an denen ein dichtes Neuron beteiligt ist), einmal der dichte Pfad im
Arm mit Rang r* (alle Terme, an denen der Pfad beteiligt ist; bei r* = 0 ist das der
statische Vektor von A3).

Für zwei Seeds und einen Head ist ⟨x, y⟩ die Kovarianz der beiden Logit-Beiträge über die
Schlüsselpositionen, gewichtet mit dem nativen Attention-Muster und summiert über alle
Query-Positionen. So gehen Abweichungen in zweiter Ordnung in die Attention-KL ein.
F = Σ_h ⟨x_h, y_h⟩ / √(Σ_h ⟨x_h, x_h⟩ · Σ_h ⟨y_h, y_h⟩), summiert über die 16 Heads. Ein Head
ohne dichten Teil trägt null bei; teilen sich Query-Heads einen Key-Head (Qwen3), hat ein
Query-Head einen dichten Teil, wenn er dichte Query-Neuronen hat oder sein Key-Head dichte
Key-Neuronen. F hat ein Bootstrap-Intervall über die 48 Dokumente
(`stats.bootstrap_weights(48, 10 000, seed=0)`). Liefert eine Ziehung für F keinen Wert, hat F
für dieses Seed-Paar kein Intervall, und der Teil ist dort unklar.

| Zustand | Kriterium |
|---|---|
| erfüllt | Für jedes Seed-Paar liegt die untere Intervallgrenze von F bei mindestens 0,7, für den Block und für den Pfad, und F des Blocks liegt in jedem Seed-Paar über allen Werten der Nachbarn desselben Paars, jeweils über dieselben Heads gerechnet (Abschnitt 6). |
| widerlegt | Für jedes Seed-Paar liegt die obere Intervallgrenze von F bei höchstens 0,3, für den Block oder für den Pfad. |

Voraussetzung für den Block: ein dichter Block in mindestens zwei Seeds; für den Block
zählen in beiden Zeilen die Seed-Paare, in denen beide Seeds einen dichten Block haben.
Voraussetzung für den Pfad: r* existiert. Die Schwellen 0,7 und 0,3 sind eigene Festlegungen.

Bekannte Antwort für F: Alle Seeds bilden dasselbe native Muster nach, also muss dieselbe
Größe für den Beitrag aller Neuronen und des Pfads zusammen (F_voll) zwischen den Seeds hoch
sein. Liegt F_voll in einem Seed-Paar unter 0,7 (A2 für den Block, Arm mit Rang r* für den
Pfad; geprüft in jedem Seed-Paar, auch in Paaren ohne Block), kann die Bedingung für diesen
Teil nicht widerlegt sein.

Berichtet werden zusätzlich: F zwischen Block (A2) und Pfad (Arm mit Rang r*) im selben
Seed; F getrennt für Query-Positionen unter 32 und ab 32; die Ähnlichkeit der
Lese-Unterräume (mittlere quadrierte kanonische Korrelation unter der Kovarianz des
Schichteingangs); die Seed-Stabilität einzelner Neuronen nach der Quelle
(Aktivierungskorrelation über 0,7); die Schreibrichtungen mit dem Vorbehalt, dass q und k
nur bis auf eine gemeinsame Umrechnung festliegen.

### E5 Lesbarkeit

Für jeden Pfad-Arm: relative Änderung von Cancellation und von n80 gegenüber A1 (unterer
Median über die Links eines Seeds, Mittel über die Seeds). Gerechnet wird auf den Links,
für die die Größe in beiden Armen definiert ist; ein Link ohne positive Masse hat kein n80.
Tests: Änderung gegen 0,10, zehn Tests.

Ein Pfad-Arm ist **schlechter lesbar**, wenn für eine der beiden Größen ein Anstieg über
10 % belegt ist, und **nicht schlechter lesbar**, wenn für beide belegt ist, dass der
Anstieg unter 10 % liegt. Daneben stehen der Paaranteil (Anteil des zentrierten Logits, den
Neuronenpaare tragen) und für n80 das Mittel über die Links, weil der Median in ganzen Paaren
springt. E5 geht nicht in die Entscheidungsregel ein.

### Hauptfamilie

E1: 2. E2: 4. E3: 10. Kapazität: 20. E4: 6. E5: 10. Zusammen 52.

## 6. Kontrollen

### Messkette

Jede dieser Prüfungen muss bestehen. Sonst wird nichts entschieden.

| Prüfung | Kriterium |
|---|---|
| Adapter | Der nachgebaute Attention-Block reproduziert die Ausgabe der Bibliothek (relative Abweichung unter 2e-4). Die Ausgabe der Bibliothek selbst, an derselben Stelle eingehängt, lässt die Logits unverändert (relative Abweichung unter 2e-4). Mit dem nachgebauten Block eingehängt liegt KN unter 1e-6. |
| Daten | Alle Ergebnisdateien stammen von derselben Konfiguration und denselben Tokens (Hashes), und der Pool wurde mit der Prüfung auf Kopien gebaut: Kein Auswertungsdokument und kein Dokument des zurückgehaltenen Stroms gleicht wörtlich einem Dokument des Trainingspools. Gemeinsame Folgen innerhalb von Dokumenten (Abschnitt 2) sind festgehalten und keine Verletzung. |
| bekannte Antwort, exakt | Die exakte Identitäts-Initialisierung ergibt KN < 1e-6 und KA < 1e-6. |
| bekannte Antwort, linear | LIN erreicht in jedem Seed höchstens 10 % von KL_m(A1) (Mittel über die Seeds), für beide Maße. Verfehlt LIN das, wird es einmal mit doppelter Schrittzahl wiederholt. |
| Credit-Arithmetik | In A1 und A2 summieren sich die Paarbeiträge auf jedem starken Link zum zentrierten Logit der Neuronen: Abweichung höchstens 1e-3 · Σ\|C_ab\|. |
| Skala | In jedem Seed liegt KN(A1) unter dem Wert bei Mittelwert-Ablation der Attention-Schicht und KA(A1) unter dem Wert bei gleichverteilter Attention. |
| Rauschboden | Dasselbe Modell, derselbe Text, andere Batch-Zusammenstellung. Natives Modell: Die KL zwischen den beiden Durchläufen (Mittel über die Auswertungsdokumente) liegt für die Next-Token-Verteilung und für das Attention-Muster unter 0,1 % von KL_m(A1). Jeder Arm der Bedingungen (A1, A2, A3, A4r und K): Auf jedem der erneut gemessenen Dokumente ändert sich das Dokument-Mittel von KL_m um höchstens 0,1 % von KL_m(A1). Der kleinste Effekt, der hier etwas entscheidet, liegt bei 1 % von KL_m(A1). |
| Deckel hält | In A1 tragen dichte Neuronen in jedem Seed höchstens 1 % des Credits je Seite, und auf dem zurückgehaltenen Strom liegen je Seite höchstens 1 % der Neuronen über dem 1,15-Fachen des Deckels. |
| Budget-Parität | A2 hat in jedem Seed je Seite höchstens 102 % der aktiven Neuronen pro Token von A1 und je Head und Seite höchstens 110 % seines Budgets (zurückgehaltener Strom), und auf den Auswertungsdokumenten (primäres Fenster) je Seite höchstens 110 % der aktiven Neuronen von A1. |
| Vollständigkeit | A1 und A2 sind gelaufen. |
| Kalibrierung | bestanden nach Abschnitt 10. |

Die größte relative Abweichung der Logits mit dem nachgebauten Block ist kein Kriterium. Sie
misst, wie stark die folgenden Schichten Rundungsunterschiede verstärken: In Pythia-410m
verschiebt ein Unterschied der Attention-Ausgabe von 6e-6 die Logits um 5e-3 bis 7e-3 ihres
mittleren Betrags (KN etwa 6e-9), und zufälliges Rauschen derselben Stärke tut dasselbe
(Schichten 6, 8, 12 und 17). Sie wird mit diesem Vergleichswert berichtet.

„Deckel hält“ und „Budget-Parität“ gelten sinngemäß für jeden weiteren Arm mit
Pro-Neuron-Deckel und jeden weiteren Budget-Arm (A2c5 gegen A1c5). Verfehlt sie ein Pfad-Arm
oder eine Kapazitätskontrolle, gilt der Arm als nicht gelaufen. Verfehlt sie A1c5 oder A2c5,
ist die Variante „Deckel 5 %“ nicht gelaufen. Für A2dense gilt die Regel bei den Varianten.
Das Verhältnis aktiver Neuronen von A2 zu A1 wird je Seite für Strom und
Auswertungsdokumente berichtet, auch wenn es unter 1 liegt.

### Nachbarn

Der Vergleich für jede Eigenschaft, die dem dichten Block zugeschrieben wird. Für jeden
dichten Block wird eine Zufallsmenge sparsamer Neuronen desselben Heads und derselben Seite
gezogen; Neuronen, die auf den Dokumenten nie feuern, zählen nicht mit. Ihr Ziel-Credit ist
der kleinere von zwei Werten: Credit des Blocks, halber Credit der sparsamen Neuronen dieses
Heads (Toleranz 10 %). Gezogen wird in zufälliger Reihenfolge, bis der Credit das Ziel
erreicht; genommen wird die Menge, die dem Ziel am nächsten liegt, also die letzte darunter
oder die erste darüber. Das erreichte Verhältnis, sein Mittel über die Ziehungen und die Zahl
der Neuronen ohne Credit in der Menge werden je Block ausgewiesen. Ist das Ziel 0 (der Block
oder die sparsamen Neuronen seines Heads tragen keinen Credit, etwa in einem Head ohne
starken Link), bekommt der Block keine Menge. Eine Ziehung besteht aus je einer Menge für
jeden Block, für den eine gefunden wird; es gibt 40 je Seed, für die Attention-KL alle, für
die Next-Token-KL die ersten 10. Ein Head ist in einer Ziehung **gedeckt**, wenn jeder dichte
Block, den er liest (sein Query-Block und der Key-Block seines Key-Heads), dort eine Menge
hat; ein Head ohne dichten Block ist immer gedeckt. Verglichen wird je Ziehung nur über ihre
gedeckten Heads: Die Werte der Ziehung und die der dichten Blöcke, mit denen sie verglichen
werden, kommen aus denselben Heads (Attention-KL je Head, Logit-Beiträge je Head).

- **Ersetzbarkeit (E4).** Eine Ziehung zählt, wenn ihr Entfernen die Attention-KL um mehr
  als 0,1 % von KA(A2) erhöht, ihr Restschaden bei c(σ) bekannt ist und der Restschaden der
  dichten Blöcke in denselben Heads bekannt ist. Auch das Entfernen der dichten Blöcke muss
  die Attention-KL in diesen Heads um mehr als 0,1 % von KA(A2) erhöhen, gemessen wie bei der
  Ziehung; bei einem kleineren Schaden wäre ihr Restschaden ein Verhältnis aus Rauschen. Die
  Ersetzbarkeit ist spezifisch, wenn über alle Seeds weniger als 5 % und in keinem Seed mehr
  als 10 % der zählenden Ziehungen bei der Stufe c(σ) einen Restschaden ρ_KA haben, der
  höchstens so groß ist wie der der dichten Blöcke in denselben Heads.
  Zählt über die Seeds mit Block weniger als die Hälfte der geplanten Ziehungen oder in einem
  dieser Seeds keine, ist c(σ) in einem Seed mit Block nicht definiert, oder tragen in einem
  Seed Blöcke ohne Vergleichsmenge mehr als die Hälfte seines dichten Credits oder mehr als
  die Hälfte seines Schadens S_KA(nichts), ist die Spezifität nicht prüfbar und E4 nicht
  erfüllt. Ein Block hat keine Vergleichsmenge, wenn in weniger als der Hälfte der
  Ziehungen eine Menge im Toleranzband seines Ziel-Credits gefunden wird (bis zu 200
  Versuche je Block und Ziehung). Der Anteil am Credit wird am gepoolten Credit der dichten
  Neuronen beider Seiten gemessen, der Anteil am Schaden an den Heads, die einen Block ohne
  Vergleichsmenge lesen (Schaden S_KA(nichts) je Head, negative Werte als 0). Fehlt eine
  dieser Angaben für einen Seed mit Block, ist die Spezifität nicht prüfbar.
- **Funktion über Seeds (Unterraum).** F wird für die ersten 10 Ziehungen gerechnet,
  Ziehung i des einen Seeds gegen Ziehung i des anderen, über die Heads, die in Ziehung i in
  beiden Seeds gedeckt sind; F des Blocks, mit dem dieser Wert verglichen wird, über dieselben
  Heads. Ist eines der beiden F dort nicht definiert (ein Teil ohne Beitrag), hat die Ziehung
  keinen Wert.
- **Berichtet** für Block und Nachbarn: Entfernungsschaden, Restschaden je Stufe und der
  Anteil der Varianz des Logit-Beitrags, den der relative Abstand erklärt.

### Varianten

Jede Variante wiederholt Bedingungen mit einer geänderten Festlegung, mit denselben Regeln.
Eine Variante **widerspricht** einer Bedingung, wenn die Bedingung dort den
entgegengesetzten Zustand hat (erfüllt gegen widerlegt). Für ein Ja genügt bei der Variante
Deckel 5 % nicht, dass sie nicht widerspricht: Dort müssen E1, E2 und E4 erfüllt sein
(Abschnitt 7, Regel 4), weil der Auftrag die Kernaussagen mit Deckel 5 % wiederholt sehen
will. Ohne diese Forderung endete eine Simulation, in der der Deckel 5 % nichts kostet, in 5
bis 19 % der Fälle mit einem Ja, mit ihr in 1 von 3 240 (Abschnitt 14).

Eine Variante ist **gelaufen**, wenn ihre eigenen Arme gelaufen sind (Deckel 5 %: A1c5 und
A2c5, mit bestandenem „Deckel hält“ und „Budget-Parität“; Startpunkt: A2dense) und jede
Größe vorliegt, die ihre Lesarten von den Armen lesen, die gelaufen sind (Abschnitt 4,
„Fehlende Werte“). Die Variante Fenster liest zudem jeden Pfad- und Kontroll-Arm des Plans,
denn an ihnen hängt, ob E3 und die Kapazität dort widerlegt sein können. Sie ist deshalb nur
gelaufen, wenn die nie gekürzten unter ihnen (Abschnitt 12) im Plan stehen, wenn jeder dieser
Arme für jeden geplanten Seed KN und KA im primären Fenster hat und wenn für jeden bekannt
ist, ob er den Deckel hält und ob er austrainiert ist. Ein Arm, der den Deckel verfehlt oder nicht
austrainiert ist, zählt dort wie in der Hauptanalyse für seinen Rang als nicht gelaufen; die
Variante ist trotzdem gelaufen.

| Variante | Was anders ist | Wiederholt |
|---|---|---|
| Deckel 5 % | A1c5 statt A1, A2c5 statt A2 | E1, E2, E4 |
| Fenster | KL aus den Fenstern ab 512 und ab 1 024 zusammen; für E2 zusätzlich das primäre Fenster ohne die Positionen 0 bis 31 | E2, E3, Kapazität |
| dichte Menge nach Fenster | „dicht“ nach den Feuerraten im Fenster ab 512, im Fenster ab 1 024, auf dem zurückgehaltenen Strom | E1, E4 |
| dichte Menge nach Schwelle | „dicht“ ab 10 %, ab 50 % | E1, E4 |
| Startpunkt | A2dense statt A2 | E1, E2, E4 |

Die Tests einer Variante sind die der wiederholten Bedingungen (E1: 2, E2: 4, E3: 10,
Kapazität: 20, E4: 6), je Lesart einmal. Das ergibt die Familien Deckel 5 %: 12 Tests;
Fenster: 38; dichte Menge nach Fenster: 24; dichte Menge nach Schwelle: 16; Startpunkt: 12.

In den Varianten entfällt bei E4 die Spezifität (Nachbarn gibt es nur für die
Hauptanalyse). „Dicht ab 10 %“ und „dicht ab 50 %“ können ein Nein entkräften, aber kein
Ja: Für ein Ja gilt die Definition der Quelle. Läuft ein Arm einer Variante mit einem Seed,
etwa nach einer Kürzung, wird sein Zustand ohne Seed-Kriterium aus diesem Seed bestimmt, und das Urteil
trägt den Vermerk „Kontrolle mit einem Seed“.

A2dense steht nicht im Auftrag. Es kann widersprechen; dass es die Budget-Parität nicht
einhält, verhindert aber kein Urteil: Dann gilt die Variante als gelaufen, ohne zu
widersprechen, und neben dem Urteil steht ein Vorbehalt; ihre Zustände werden trotzdem
berichtet. Die Variante ist nicht gelaufen (Regel 2), wenn
Ergebnisse von A2dense fehlen, wenn unbekannt ist, ob es die Budget-Parität einhält, oder
wenn das Trainingsziel von A2dense oder von A2 unbekannt ist. Ein „widerlegt“ von A2dense zählt nur, wenn sein
Trainingsziel nicht höher ist als das von A2 mit erfülltem Seed-Kriterium.

Feuerraten und KL werden für die Positionen 0 bis 31, 32 bis 127 und ab 128 getrennt
ausgewiesen.

### Paar oder Gleichlauf

Für 200 starke Links je Arm (A1 und A2) und ihr stärkstes Neuronenpaar: Das Token an der
Key-Position wird durch 8 andere ersetzt, der übrige Kontext bleibt. Feuern beide Neuronen
in mindestens der Hälfte der Ersetzungen trotzdem, gilt der Link als gemeinsamer Kontext.
Gezogen wird ohne Zurücklegen, je Link zuerst ein Head gleichverteilt unter den Heads, die
noch Links haben, dann einer seiner Links; die Anteile beschreiben damit eine nach Heads
ausgeglichene Auswahl, und die Zahl der Links je Head steht daneben. Nicht eingeordnet werden
Links ohne positives Paar, Links mit s = t (die Ersetzung träfe auch das Query-Token) und
Links, deren Key-Neuron an s schweigt (es trägt durch sein Schweigen bei, „trotzdem feuern“
hat dort keinen Bezug); die Anteile beziehen sich auf die eingeordneten Links, und die Zahl
je Grund wird berichtet.

Daneben steht für jeden Link der Wert, der zu erwarten wäre, wenn das Key-Neuron unabhängig
mit seiner Feuerrate r_b feuerte: die Wahrscheinlichkeit, dass es in mindestens 4 der
Ersetzungen feuert, in denen das Query-Neuron feuert, P(Bin(n_a, r_b) ≥ 4) mit n_a der Zahl
dieser Ersetzungen. Das Query-Token bleibt beim Ersetzen stehen, das Query-Neuron feuert
deshalb meist weiter; der Wert für zwei unabhängig feuernde Neuronen, P(Bin(8, r_a · r_b) ≥ 4),
läge zu niedrig und steht nur zum Vergleich daneben. Die Anteile werden getrennt nach
dicht × dicht, dicht × sparsam und sparsam × sparsam berichtet: Bei dichten Neuronen ist
„beide feuern trotzdem“ schon wegen ihrer Raten häufig. Kein Query-Key-Paar wird im Befund als Mechanismus bezeichnet, ohne dass
diese Prüfung daneben steht. Der „Auslöser“ ist hier das Token an der Key-Position; das ist eine Lesart
der Vorgabe.

## 7. Entscheidungsregel

Die sechs Bedingungen: Dauerfeuer (E1), Lücke (E2), wenige Komponenten (E4), Rückgewinn
(E3), Kapazität, Unterraum.

1. Besteht eine Prüfung der Messkette nicht, oder fehlt sie: **nicht entscheidbar**.
2. Ist eine Variante aus Abschnitt 6 nicht gelaufen: **nicht entscheidbar**.
3. Ist eine Bedingung widerlegt: **Nein**, solange mindestens einer widerlegten Bedingung
   keine Variante widerspricht. Widersprechen Varianten jeder widerlegten Bedingung:
   **nicht entscheidbar**.
4. Sind alle sechs erfüllt und sind E1, E2 und E4 auch in der Variante Deckel 5 % erfüllt:
   **Ja**, solange keine Variante einer Bedingung widerspricht. Sonst **nicht entscheidbar**.
5. In jedem anderen Fall: **nicht entscheidbar**.

Zu jedem Urteil nennt der Befund die Zustände aller Bedingungen in der Hauptanalyse und in
jeder Variante, bei einem Ja die Maße in M* und r*, bei einem Nein die widerlegten
Bedingungen.

**Vorab festgelegte Vorbehalte.** Sie ändern das Urteil nicht und stehen daneben, wenn ihr
Auslöser eintritt:

| Auslöser | Vorbehalt |
|---|---|
| Ein Kalibrierungswert liegt außerhalb eines Faktors 3 der Quelle. | „Der Nachbau trifft Tabelle 7 nur in der Größenordnung.“ |
| F zwischen Block und Pfad im selben Seed liegt in einem Seed unter 0,5. | „Der Pfad holt die Lücke auf anderem Weg zurück als der Block.“ |
| Neuronen mit Feuerrate ab 50 % tragen, beide Seiten zusammen, weniger als die Hälfte des Credits der dichten Neuronen, oder es gibt keine, obwohl es dichte Neuronen gibt. | „Das Dauerfeuer besteht überwiegend aus Neuronen, die auf 20 bis 50 % der Tokens feuern.“ |
| Der Arm mit Rang r* ist schlechter lesbar (E5). | „Der dichte Pfad macht den sparsamen Teil unlesbarer.“ |
| S_m(8) ≥ L_m für ein Maß in M*. | „Die lineare Ersetzung kostet mehr als die ganze Lücke.“ |
| S_m(nichts) < L_m für ein Maß in M*. | „A2 ist auch ohne seine dichten Neuronen treuer als A1; die Lücke stammt nicht allein vom Dauerfeuer.“ |
| A2dense hält die Budget-Parität nicht ein. | „Der Startpunkt des Budget-Arms ist nicht geprüft.“ |
| R_m > 1 für ein Maß in M* und den Arm mit Rang r*. | „Der Pfad-Arm ist treuer als A2.“ |
| Auf den Auswertungsdokumenten hat A2 in einem Seed auf einer Seite mehr als 105 % der aktiven Neuronen von A1. | „Im Auswertungsfenster ist das Budget nicht gleich.“ |
| Die Lücke im Trainingsziel (A1 minus A2, geglättet) hat sich im letzten Viertel des Trainings mehr als halbiert. | „Die Lücke schrumpft noch; mehr Training könnte sie schließen.“ |
| Ein Arm einer Variante lief mit einem Seed. | „Kontrolle mit einem Seed.“ |

„Geglättet“ in der Zeile zur Lücke im Trainingsziel: Das Trainingsziel auf dem
zurückgehaltenen Strom wird nur am Ende gemessen. Für den Verlauf dient deshalb der
Treue-Fehler auf den Trainings-Batches aus dem Protokoll (beide Arme sehen dieselben Batches
in derselben Reihenfolge). Die Lücke wird über die protokollierten Schritte der letzten 5 %
vor 75 % und vor 100 % der Schritte gemittelt, dann über Seeds. Der Vorbehalt greift, wenn
der Wert am Ende kleiner ist als die Hälfte des Werts bei 75 %. Ist die Lücke bei 75 % nicht
positiv, entfällt er. Fehlen die protokollierten Werte, ist er nicht geprüft, und der Bericht
nennt ihn als ungeprüft. Für jeden anderen Vorbehalt gilt dasselbe: Lässt sich sein Auslöser
nicht prüfen, weil ein Wert fehlt, und tritt er nach den bekannten Werten nicht schon ein,
nennt der Bericht ihn als ungeprüft.

## 8. Abweichungen vom Wortlaut des Auftrags

Mehr Fälle sind Nein als im Auftrag:

- Der Auftrag nennt vier Fälle für ein Nein. Hier kommen die übrigen Verneinungen der
  Ja-Bedingungen hinzu: Das Dauerfeuer ist verzichtbar oder nicht mit wenigen Komponenten
  ersetzbar (E4), und kein Pfad-Arm holt die Hälfte der Lücke zurück (E3).
- Eine belegte Lücke unter 10 % ist ein Nein, auch wenn sie das Seed-Rauschen übersteigt.
  Ebenso ein belegter Vorsprung des Pfads unter 10 % der Lücke.

Weniger Fälle sind Nein:

- „Nicht gezeigt“ ist kein Nein. „Kein Dauerfeuer“ verlangt, dass kein Seed ein dichtes
  Neuron hat oder dass Credit-Anteil und Entfernungsschaden belegt klein sind. „Lücke im
  Seed-Rauschen“ verlangt, dass die Lücke belegt unter 10 % liegt. „Der Pfad bringt nicht
  mehr“ verlangt das für jeden gelaufenen Rang. „Ein anderer Unterraum“ verlangt F
  höchstens 0,3 in jedem Seed-Paar.
- Jede Widerlegung muss auch in den einzelnen Seeds gelten (Abschnitt 4).
- Eine Variante kann ein Nein entkräften.

Zusätze und eigene Festlegungen:

- A2dense, K0, LIN und die Varianten „Fenster“ und „Startpunkt“ als entscheidende Kontrollen.
- E1 ist auch erfüllt, wenn der Credit-Anteil klein ist, das Entfernen der dichten Neuronen
  aber mindestens 10 % der KL von A2 kostet. Der Endpunkt des Auftrags nennt nur Zahl und
  Credit-Anteil.
- Das Budget wird von beiden Seiten gehalten. Der Auftrag sagt „höchstens so hoch“ und
  nennt als Zweck „gleich viele aktive Neuronen“. Mit einer einseitigen Hinge sinkt die
  mittlere Rate unter das Budget, weil nichts sie zurückholt: Auf den kleinen Testmodellen
  lag A2 am Ende bei 57 bis 74 % seines Budgets. Dann hätte A2 weniger aktive Neuronen als
  A1, und der Preis des Deckels wäre unterschätzt.
- Die Budget-Parität lässt 2 % mehr aktive Neuronen zu (der Auftrag sagt „höchstens so
  hoch“): Die Hinge auf dem Budget ist weich. Nach Tabelle 7 der Quelle wären 2 % mehr
  Aktivität etwa 1 % KL wert, die Lücke muss mindestens 10 % betragen.
- Das Seed-Kriterium verlangt über den Auftrag hinaus gleiche Vorzeichen und einen
  gepaarten t-Test.
- Eigene Schwellen: 5 % Credit (E1), 10 % als kleinster relevanter Effekt, 50 % als
  „Großteil“, Rang 8 als Obergrenze für „wenige“, 0,7 und 0,3 für F. Die 10 % Restschaden
  in E4 stammen aus dem Auftrag.
- „Derselbe Lese- und Schreib-Unterraum“ wird als gleiche Funktion geprüft (F). Gleiche
  Leserichtungen sind dafür weder nötig noch hinreichend: Der Schichteingang ist redundant,
  und was aus dem Gelesenen wird, entscheiden Schwellen und Schreibrichtungen. Die
  Lese-Unterräume werden berichtet.
- Die Nachbarn haben gleichen Credit nur, solange der Block höchstens ein Drittel des
  Credits seines Heads trägt. Darüber ist das Ziel der halbe sparsame Credit. Dass der
  Restschaden dann vergleichbar bleibt, ist eine Annahme.
- Der Auftrag verlangt die Kernaussagen auch mit Deckel 5 %. Ein Ja verlangt deshalb E1, E2
  und E4 dort erfüllt. E3, Kapazität und Unterraum werden dort nicht wiederholt, weil es
  keine Pfad-Arme mit 5 % gibt. Ein Nein muss sich bei 5 % nicht wiederholen: Kostet der
  Deckel bei 7 % nichts und bei 5 % etwas, ist das Nein für 7 % richtig, und die Variante
  steht daneben.
- Ein Ja verlangt nicht, dass Block und Pfad dasselbe tun. Das steht als Vorbehalt daneben.
- 200 statt 24 Auswertungsdokumente, AdamW statt NorMuonH, zentrierte Eingabe der
  Query-Neuronen (Abschnitt 2).

**Lesarten nach Wortlaut.** Neben dem Urteil stehen, ohne eigenes Urteil, die vier
Nein-Fälle des Auftrags in ihrer einfachsten Lesart: ob A2 in jedem Seed ohne dichtes
Neuron ist; ob \|L_m\| höchstens so groß ist wie die gepoolte Standardabweichung über die
Seeds; ob D_m(r) für jeden Rang höchstens so groß ist wie diese Standardabweichung; und F
je Seed-Paar.

## 9. Explorativ

Als explorativ gekennzeichnet und ohne Einfluss auf das Urteil:

- alle Größen getrennt nach positionellen und inhaltlichen Heads (Klassen aus Abschnitt 11),
  dazu Rückgewinn und Entfernungsschaden pro Head;
- Schichtung der Query-Tokens nach Surprisal und nach Surprisal minus vorheriger Entropie
  (Terzile): Anteil des dichten Blocks am zentrierten Logit starker Links und Schaden pro
  Token beim Entfernen des Blocks;
- Pythias Trainings-Checkpoints: zuerst der Stellvertreter aus der Charakterisierung
  (Anteil der statischen Mittelwerte von q und k an den zentrierten Logits), dann A1 und A2
  an wenigen Checkpoints mit je einem Seed;
- Aufteilung des zentrierten Logits in die Blöcke dicht × dicht, dicht × sparsam,
  sparsam × dicht und sparsam × sparsam, und wie viel davon der relative Abstand erklärt;
- „Scherben“ in A1: Gruppen von Neuronen mit fast parallelen Decodern (Kosinus ab 0,9), die
  zusammen auf mindestens 20 % der Tokens feuern;
- Arm 2 und der Deckel 5 % auf Qwen3-1.7B;
- KN und KA von A1 und A2 ohne die Auswertungsdokumente, die eine Folge von mindestens
  50 Tokens mit dem Trainingspool teilen (Manifest des Pools, Schlüssel
  `eval_train_overlap`).

## 10. Pilot und Kalibrierung

Beide laufen vor dem Hauptraster. Ihre Ergebnisse liegen Erik vor, bevor er das Hauptraster
freigibt.

**Pilot** (Pythia-410m, gewählte Schicht, Seed 100, 1 220 Schritte, also 20 % des Umfangs).
Raster: Lernraten-Faktor 0,3; 1; 3 × Koeffizient der Hinge 1; 10; 100. Der Pilot läuft in
zwei Stufen, weil Budget-Arme nur vergleichbar sind, wenn sie dasselbe Budget haben.

- Stufe 1: je Einstellung ein Arm mit Pro-Neuron-Deckel; dazu LIN mit den drei
  Lernraten-Faktoren.
- Stufe 2: je Einstellung ein Budget-Arm, der sein Budget von dem nach Regel 1 gewählten
  Deckel-Arm nimmt; dazu mit der nach Regel 1 gewählten Einstellung ein Pfad-Arm mit Rang 8
  und eine Kapazitätskontrolle mit 9 Neuronen.

1. Die Arme mit Pro-Neuron-Deckel (A1, A3, A4r, die Kapazitätskontrollen und A1c5) bekommen
   die Einstellung, deren Deckel-Arm das kleinste
   Trainingsziel hat, unter denen, bei denen der Deckel auf dem zurückgehaltenen Strom hält
   (kein dichtes Neuron, höchstens 1 % der Neuronen über dem 1,15-Fachen des Deckels).
2. Die Budget-Arme (A2, A2dense und A2c5) bekommen die Einstellung, deren Budget-Arm das
   kleinste Trainingsziel
   hat, unter denen, bei denen er die Budget-Parität gegenüber dem gewählten Deckel-Arm
   einhält (die beiden Kriterien des zurückgehaltenen Stroms) und sein Budget nutzt: je Seite
   mindestens 95 % der aktiven Neuronen pro Token des Deckel-Arms auf dem zurückgehaltenen
   Strom, wie in E2.
3. LIN bekommt den Lernraten-Faktor mit dem kleinsten Trainingsziel. Bei Gleichstand gilt in
   jeder Regel der kleinere Lernraten-Faktor, dann der größere Koeffizient.
4. Liegt eine Wahl am Rand des Rasters, wird es einmal in diese Richtung um eine Zeile oder
   Spalte erweitert (Lernraten-Faktor 0,1 oder 10, Koeffizient 0,1 oder 1 000; in einer Ecke
   beides samt der neuen Ecke) und die Regel erneut angewandt. Liegt die Wahl danach wieder
   am Rand, bleibt sie, und der Nachtrag nennt das. Erweitert ist das Raster erst, wenn jede
   Einstellung der neuen Zeile oder Spalte gelaufen ist; vorher ist keine Wahl endgültig.
   Eine Einstellung, deren Trainingsziel unbekannt ist, hat nicht geliefert; solange eine
   Einstellung des Rasters nicht geliefert hat, ist keine Wahl endgültig. Es gilt die
   Erweiterung, die die Wahl im Grundraster verlangt; Einstellungen in einer anderen Richtung
   zählen für die Wahl nicht, und der Nachtrag nennt sie.
5. Das Hauptraster startet nicht ohne Rückfrage, wenn bei keiner Einstellung der Deckel
   oder das Budget hält, wenn das Trainingsziel des Pfad-Arms oder der
   Kapazitätskontrolle mehr als 5 % über dem des gewählten Deckel-Arms liegt, oder wenn die
   Runden des Piloten nicht dieselbe ICA-Basis haben. Gibt Erik den Start trotzdem frei,
   trainieren die Arme mit Pro-Neuron-Deckel ohne gewählte Einstellung mit den Grundwerten der
   Konfiguration (Lernraten-Faktor 1, Koeffizient 10), und die Budget-Arme ohne gewählte
   Einstellung mit der des gewählten Deckel-Arms, sonst ebenfalls mit den Grundwerten. Beides
   steht im Nachtrag.
6. Der gewählte Deckel-Arm und der gewählte LIN-Arm werden auf den Auswertungsdokumenten
   gemessen. Erreicht LIN nicht für beide Maße höchstens 10 % von KL_m dieses Deckel-Arms,
   läuft vor dem Hauptraster ein voller LIN-Lauf mit einem Seed. Verfehlt auch er die
   Schwelle (gegen denselben Deckel-Arm des Piloten), startet das Hauptraster nicht ohne
   Rückfrage. Weil dieser Deckel-Arm nur 20 % der Schritte hat und seine KL deshalb höher
   liegt als nach vollem Training, ist die Schwelle hier leichter zu erreichen als in der
   Messkette (Abschnitt 6, „bekannte Antwort, linear“), die im Hauptraster bindend bleibt.

Gewählt wird mit Deckel 7 %; A1c5 und A2c5 übernehmen die Einstellung ihrer Familie. Die
gewählten Werte kommen in den Nachtrag.

**Kalibrierung** (Qwen3-1.7B, Schicht 12). Die Quelle nennt die Zählweise der Schicht nicht;
angenommen ist die Zählung ab 0. Zuerst läuft ein eigener Pilot mit den neun Deckel-Armen
desselben Rasters (Stufe 1 ohne LIN; Seed 100, 1 220 Schritte). Gewählt wird nach den Regeln
1 und 4 und nicht nach der Nähe zu Tabelle 7. Dann folgt ein Lauf von Arm 1 mit der gewählten Einstellung
(Seed 0, 100 M Tokens). Hält der Deckel im Pilot bei keiner Einstellung, ist die Kalibrierung
verfehlt. Solange die Wahl dieses Piloten nach Regel 4 nicht endgültig ist, steht die
Kalibrierung aus und fehlt in der Messkette.

Bestanden ist die Kalibrierung, wenn für den gewählten Lauf gilt:

- Next-Token-KL und Attention-KL liegen innerhalb eines Faktors 10 von 0,0062 und 0,200;
- n80 liegt innerhalb eines Faktors 10 von 322, und Cancellation liegt zwischen 1,06 und
  7,0 (ihr Überschuss über 1 innerhalb eines Faktors 10 von 0,60);
- der Deckel hält (Kriterium der Messkette);
- KN liegt unter dem Wert bei Mittelwert-Ablation, KA unter dem bei gleichverteilter
  Attention (wie in der Messkette, Zeile Skala).

Liegt ein Wert außerhalb eines Faktors 3 (Cancellation: ihr Überschuss über 1 außerhalb eines
Faktors 3 von 0,60), gilt der Vorbehalt aus Abschnitt 7. Wird die
Kalibrierung verfehlt, startet das Hauptraster nicht ohne Eriks Entscheidung; jeder weitere
Kalibrierungslauf steht mit Einstellungen und Ergebnis im Nachtrag.

Offen ist ein Unterschied zur Quelle, der vor dem Training gemessen wurde. Die Quelle zählt
3 935 starke Links auf 24 Dokumenten zu 1 024 Tokens. In diesem Aufbau sind es in Schicht 12
auf zweimal 24 Auswertungsdokumenten 29 568 und 30 435, also das 7,5-Fache. Geprüft ist: Der
Adapter reproduziert das native Modell (relative Abweichung der Logits 3e-6 auf Qwen3-1.7B,
gemessen und berichtet; das Kriterium des Adapters steht in Abschnitt 6). Die
Nachbarschichten 11 und 13 haben mehr starke Links, nicht weniger (93 996 und 59 110). Ein
vorangestelltes `<|endoftext|>` oder `<|im_start|>` erklärt es nicht (127 243 und 29 494).
Ohne Links auf die eigene und die vorherige Position bleiben 20 690. Die Ursache ist offen;
möglich sind andere Texte oder eine Auswahl, die die Quelle nicht nennt. Cancellation und n80
sind Mediane über starke Links, eine andere Link-Menge kann sie verschieben. Die Zahl starker
Links pro 24 Dokumente wird berichtet und ist kein Kriterium.

## 11. Wahl der Schicht

Vor dem Lauf festgelegt: Für jeden Head jeder Schicht wird gemessen, welchen Anteil der
Varianz seiner zentrierten Attention-Logits der relative Abstand allein erklärt (R², über
Dokumente kreuzvalidiert; Schlüsselpositionen s ≥ 1, Query-Positionen t ≥ 32, wie bei den
starken Links; 64 Auswertungsdokumente). Das Modell dazu: Logit(t, s) = f(t − s) + g(t),
ein Wert je Abstand und eine Konstante je Query-Position, die die Softmax nicht sieht. Es wird
an die je Query zentrierten Logits angepasst; ein Head, dessen Logits nur vom Abstand abhängen,
hat damit R² = 1, gleich wie breit sein Profil ist. Derselbe Anteil gilt überall, wo diese
Präregistrierung vom Anteil spricht, den der relative Abstand erklärt. Positionell heißt
R² ≥ 0,50. Inhaltlich heißt, dass Abstand und absolute Schlüsselposition zusammen
höchstens 10 % erklären (R²_pos ≤ 0,10, Modell Logit(t, s) = f(t − s) + a(s) + g(t), sonst
wie oben). Ein Head, der auf eine feste Position schaut, etwa eine zweite Senke an Position 1,
hat ein R² nahe 0, ist aber nicht inhaltlich; ohne diese Bedingung zählte er als inhaltlich.
Kandidaten sind die Schichten der mittleren Hälfte, n/4 ≤ L < 3n/4: In den frühen Schichten
ist der Eingang noch nah an den Token-Einbettungen, in den späten wirkt die Attention fast
direkt auf die Ausgabe, und die Quelle vergleicht ihre Methoden ebenfalls in einer mittleren
Schicht. Gewählt wird die Schicht mit dem größten min(Zahl positioneller Heads, Zahl
inhaltlicher Heads); bei Gleichstand die mit mehr starken Links, dann die frühere. Hat keine
Kandidatin je zwei Heads beider Klassen, gelten ersatzweise das obere Quartil von R² als
positionell und das untere Quartil von R²_pos als inhaltlich, jeweils über alle Heads der
Kandidaten-Schichten; ein Head in beiden zählt als positionell. Erreicht eine Schicht
außerhalb der Kandidaten ein größeres Minimum, steht das mit den Zahlen beim Ergebnis.

Ergebnis (Lauf vom 25.12.2026 auf den ersten 64 Auswertungsdokumenten, `docs/charakterisierung.md`):
**Schicht 10**.

- 5 positionelle Heads (1, 5, 10, 11, 14; R² 0,65 bis 0,73).
- 5 inhaltliche Heads (0, 3, 4, 7, 9; R²_pos 0,015 bis 0,085).
- 6 gemischte Heads.

Die nächsten Kandidaten sind Schicht 11 mit min = 4 und die Schichten 8, 9 und 17 mit 3. Keine
Schicht außerhalb der Kandidaten kommt über 2. Die Ersatzregel war nicht nötig.

Die Wahl hängt nicht an der Lesart von „inhaltlich“: Verlangt man zusätzlich R² ≤ 0,10, bleibt
es Schicht 10 mit denselben Heads.

## 12. Rechenbudget und Kürzungen

Schätzung ohne Messung auf der Ziel-GPU: 16 Arme × 3 Seeds × 6 103 Schritte, mit Auswertung
etwa 20 bis 35 A100-Stunden; mit 5 Seeds etwa 35 bis 60. Kalibrierung etwa 5, Pilot etwa 3
bis 5.
`dauerfeuer bench` misst den Durchsatz vor jedem langen Lauf.

Über Kürzungen wird einmal entschieden: nach `dauerfeuer bench`, vor dem ersten Schritt des
Hauptrasters, mit Vermerk im Nachtrag. Gekürzt wird, wenn die Hochrechnung über 48
A100-Stunden liegt, in dieser Reihenfolge:

1. A1c5 und A2c5 auf einen Seed;
2. die Ränge 2 und 4 (A4r2, A4r4, K2, K4).

Nie gekürzt werden A1, A2, A2dense, A3, K0, A4r1, K1, A4r8, K8 und LIN. Eine Kürzung steht
in der Konfiguration des Hauptrasters (gekürzte Arme fehlen dort, gekürzte Seeds ebenso), und
die Auswertung liest sie daraus. Ein geplanter Arm oder Seed ohne Ergebnisse ist nicht
gelaufen, nicht gekürzt. Nach einer Kürzung
meinen „jeder gelaufene Pfad-Arm“ und „jeder gelaufene Rang“ die übrigen. Reicht das auch
dann nicht, entscheidet Erik. Jede spätere Kürzung ist eine Abweichung.

Eine Kürzung, die diese Regeln nicht erlauben, nimmt der Code nicht an, zum Beispiel: Ein
Arm fehlt, der nie gekürzt wird; von den Rängen 2 und 4 ist nur ein Teil gekürzt; Kürzung 2
kommt ohne Kürzung 1; A1c5 und A2c5 laufen nicht auf denselben Seeds. Steht eine solche
Kürzung trotzdem in der Konfiguration, ist das Urteil nicht entscheidbar.

Divergiert das Training eines Arms (Verlust oder Gradient nicht endlich), trainieren die
übrigen Arme seiner Phase zu Ende, und der Lauf hält an; Erik entscheidet. Ein Arm ohne
Ergebnis ist nicht gelaufen (Abschnitt 4).

## 13. Was Erik vor dem Start anders entscheiden kann

Jede Entscheidung kommt mit Datum in den Nachtrag, bevor das Hauptraster startet. Ohne
Entscheidung gilt die Vorgabe.

| Punkt | Vorgabe | Alternative |
|---|---|---|
| Seeds | 3 (0, 1, 2) | 5 (0 bis 4). Das Seed-Kriterium erkennt einen Unterschied von drei Seed-Standardabweichungen dann in etwa 90 % statt 51 % der Fälle. Oder gestuft: Ist das Urteil mit drei Seeds nicht entscheidbar und liegt das allein am Seed-Kriterium oder an den Klauseln „in jedem Seed“, laufen die Seeds 3 und 4 nach, und die Auswertung wird genau einmal mit fünf Seeds wiederholt. Die Konfiguration plant dann von Anfang an fünf Seeds; zuerst laufen 0 bis 2 (`dauerfeuer run-all --seeds 0,1,2`), ausgewertet mit `dauerfeuer report --seeds 0,1,2`. Ob gekürzt wird (Abschnitt 12), entscheidet die Hochrechnung für die Seeds 0 bis 2; eine Kürzung gilt für alle fünf Seeds. Fünf Seeds erhöhen das Risiko eines falschen Ja, wenn A2 in einem Seed ausfällt (Simulation, τ = 5 %: 6 % ohne und 5 % mit gemeinsamem Anteil der Arme eines Seeds; dieselben Experimente mit ihren ersten drei Seeds: 1 %); dagegen hilft nur eine zusätzliche, nicht vorab geprüfte Sperre für Ausreißer-Seeds. Bei wahrer Hypothese stieg die Ja-Rate bei τ = 5 % mit fünf Seeds von 20 auf 56 % ohne und von 9 auf 13 % mit gemeinsamem Anteil (Abschnitt 14). |
| Seed-Kriterium | Wortlaut des Auftrags plus Vorzeichen und gepaarter t-Test | nur Vorzeichen und gepaarter t-Test. Empfindlicher, wenn die Seeds sich stark unterscheiden und die Arme eines Seeds gemeinsam schwanken: Bei einer Seed-Streuung von 5 % von KL(A1) mit gemeinsamem Anteil kam die Simulation bei wahrer Hypothese mit fünf Seeds auf 56 statt 13 % Ja, mit drei Seeds auf 23 statt 9 %. Fällt A2 in einem von fünf Seeds aus, steigt das Risiko eines falschen Ja dafür von 5 auf 14 % (Abschnitt 14). |
| Kleinster relevanter Effekt | Eine belegte Lücke unter 10 % ist ein Nein. | Wortlaut: Jede Lücke über dem Seed-Rauschen zählt. In E2 und Kapazität entfällt dann „≥ 0,10“ in der Zeile „erfüllt“, und „widerlegt“ verlangt zusätzlich, dass die Zeile „erfüllt“ nicht gilt. |
| Nachbarn ohne Vergleich | Ist die Spezifität nicht prüfbar, ist E4 nicht erfüllt. | Blöcke ohne Vergleichsmenge bleiben außen vor; ihr Anteil am dichten Credit und am Schaden S_KA(nichts) steht als Vorbehalt neben einem Ja. |
| Block und Pfad | F zwischen Block und Pfad ist ein Vorbehalt. | F zwischen Block und Pfad von mindestens 0,5 in jedem Seed wird Teil der Bedingung Unterraum. |
| Budget | Kürzungen ab 48 A100-Stunden | anderer Wert |
| Sperre „L_m < 0 belegt“ | E2 ist weder erfüllt noch widerlegt, solange für ein Maß L_m < 0 belegt ist (Abschnitt 5). | Die Sperre greift nur, wenn L_m < 0 zusätzlich in jedem Seed als Punktschätzung gilt. In der Kennlinie (Abschnitt 14) gab das 44 der 107 richtigen Nein zurück, die die Sperre dort verhinderte; kein Urteil wurde falsch. Wofür die Sperre da ist, ein A2, das wirklich schlechter abschneidet als A1, kommt in der Simulation nicht vor: Wie oft sie dann zu Recht greift und die Klausel das verhindert, ist nicht gemessen. |
| Zentrierung | Jede Seite ohne Pinning liest x − c (Abschnitt 2), in allen Armen. | Ohne Zentrierung: A2 bildet seine stärksten dichten Neuronen schneller, aber mit AdamW verstummt die Mehrheit der Query-Neuronen von A1 (Sondierung 2), was den Preis des Deckels aufbläht. Oder vorher A2 in voller Länge mit und ohne Zentrierung, dazu A1, aus dem das Budget kommt (Seed 0; nach der Schätzung in Abschnitt 12 etwa 1 bis 2 A100-Stunden): Holt A2 zentriert dort auf (Kriterien von Sondierung 3), bleibt die Zentrierung ohne Vorbehalt. |

## 14. Grenzen, die vorab bekannt sind

- Eine Schicht eines Modells. Ein Ja oder Nein gilt für diese Schicht.
- Die Quelle nennt weder Lernrate noch Koeffizient, Batchgröße oder Trainingsdaten ihres
  Vergleichs, und der Optimierer ist AdamW statt NorMuonH; deshalb lesen die Query-Neuronen
  hier die zentrierte Eingabe. Die Kalibrierung prüft die Größenordnung, nicht die
  Gleichheit. Mit Zentrierung bildet A2 in der Länge des Piloten keine Neuronen ab 50 %
  Feuerrate (Sondierung 3); Lücke und Dauerfeuer können deshalb kleiner ausfallen als mit
  dem Optimierer der Quelle.
- Trainiert wird nur lokal (Muster und Output), nicht auf Next-Token-KL.
- Die Auswertungsdokumente haben mindestens 2 048 Tokens und sind deshalb keine
  Zufallsstichprobe von The Pile. Ob Pythia oder Qwen3 die Texte im Training gesehen hat,
  ist nicht gesichert.
- Das Bootstrap hält die Modelle fest. Ob ein Unterschied die Streuung über Seeds
  übersteigt, entscheidet allein das Seed-Kriterium. In einer Simulation mit
  normalverteiltem Seed-Rauschen ist es ohne wahren Unterschied in höchstens 4,3 % der
  Vergleiche erfüllt. Einen wahren Unterschied von 3 Seed-Standardabweichungen erkennt es
  mit drei Seeds in 51 % der Fälle, einen von 5 in 85 %; mit fünf Seeds in 90 % und über
  99 %. Schwanken die Arme eines Seeds gemeinsam und dreimal so stark wie einzeln, sinken
  diese Werte auf 33 % und 77 % (drei Seeds) und auf 49 % und 95 % (fünf Seeds). Ein Ja
  braucht das Kriterium mindestens dreimal. Ein „nicht entscheidbar“ aus diesem Grund ist
  bei drei Seeds der wahrscheinlichste Ausgang, wenn die Effekte unter etwa 5
  Seed-Standardabweichungen liegen.
- Der p-Wert hält sein Niveau weit im Rand nur näherungsweise. In einer Simulation mit
  lognormal verteilten Dokumentwerten (200 Dokumente, wahres θ = θ₀) lag die Fehlerrate an
  der ersten Holm-Stufe (nominal 4,8 von 10 000 je Richtung) für Mittelwerte bei 6, 19 und
  60 von 10 000 (σ = 0,5; 1,0; 1,5) in der Richtung „kleiner als θ₀“ und darunter in der
  anderen; für Quotienten (l_m gegen 0,10, Rückgewinn gegen 0,5) bei höchstens 18 von 10 000,
  je nach Schiefe in der einen oder der anderen Richtung. Der Perzentil-p-Wert allein läge
  für Mittelwerte bei 13, 56 und 189.
- Die Klauseln „in jedem Seed“ machen Ja und Nein seltener. Genau an der Schwelle gilt eine
  solche Klausel bei drei Seeds in einem Achtel der Fälle; mit mehr Seeds wird sie strenger,
  während das Seed-Kriterium empfindlicher wird.
- Der Vergleich mit den Nachbarn ist für die Ersetzbarkeit schwach: Ein Neuron, das oft
  feuert, ist schon deshalb besser linear zu nähern. Für eine normalverteilte
  Voraktivierung bleibt nach Mittelwert und bester linearer Näherung bei 7 % Feuerrate etwa
  76 % des Entfernungseffekts übrig, bei 20 % etwa 51 %, bei 50 % etwa 18 %, bei 80 % etwa
  3 %. Sparsame Mengen werden die Schwelle deshalb kaum je erreichen.
- Ein dichter Block ohne Credit hat keine Nachbarn, etwa einer, der in einem Head ohne
  starken Link nur die Attention auf den Sink regelt (Weg (b) von E1). Trägt solches
  Dauerfeuer mehr als die Hälfte des Schadens, ist die Spezifität nicht prüfbar und E4 nicht
  erfüllt: Ein Ja ist dann ausgeschlossen, auch wenn das Dauerfeuer so aussieht, wie die
  Hypothese es erwartet (Alternative in Abschnitt 13).
- Jede Nachbarmenge liegt im Toleranzband ihres Ziels, ihr Mittel über die Ziehungen aber
  nicht genau auf dem Ziel: Bei klumpigem Credit (wenige sparsame Neuronen tragen fast alles)
  lag es in konstruierten Fällen zwischen 0,94 und 1,03 des Ziels, bei glattem Credit
  innerhalb von 1 ± 0,02.
- Der Pilot wählt Lernrate und Koeffizient bei 20 % des Umfangs. Die beste Einstellung für
  den vollen Umfang kann eine andere sein.
- Vielleicht findet der Pilot keine Einstellung, bei der der Deckel hält. Dann startet das
  Hauptraster nicht ohne Rückfrage (Abschnitt 10, Regel 5). In Sondierung 4
  (`checks/sondierung_deckel/README.md`) hielt der Deckel bei keiner der vier Varianten.
  Geprüft wurden auf Pythia-410m zwei Wege für den Gradienten der Hinge auf der Key-Seite, über
  die Schwelle allein und über das Mittel aller Positionen (Abschnitt 2), je mit Koeffizient 10
  und 100. Am Ende lagen auf der Key-Seite 1,5 bis 3,3 % der Neuronen über dem 1,15-Fachen des
  Deckels, auf der Query-Seite 1,2 bis 23,4 %. Erlaubt ist höchstens 1 %. Dichte Neuronen gab
  es keine. Mit den Grundwerten aus Regel 5 (Lernraten-Faktor 1, Koeffizient 10) und der
  Schwelle allein waren es 2,7 % auf der Key-Seite und 20,7 % auf der Query-Seite. Die
  Sondierung lief 1 220 Schritte wie der Pilot, aber mit 2 statt 16 Sequenzen je Schritt, nur
  mit Lernraten-Faktor 1 und mit einem Seed. Ihre 256 Trainingssequenzen kamen je etwa zehnmal
  vor. Nach der Einschätzung vor dem Lauf macht das ein Halten dort eher schwerer als im
  Piloten.
- F steigt mit dem Anteil, den ein Teil an der Funktion des Heads hat: Zwei Teile, die je
  fast die ganze Funktion tragen, stimmen überein, was immer sie sonst unterscheidet.
  Deshalb der Vergleich mit den Nachbarn.
- „Paar oder Gleichlauf“ ist eine Lesart der Vorgabe (Auslöser = Token an der
  Key-Position).
- **Kennlinie der Regel.** Die ganze Auswertung lief vorab auf erfundenen Ergebnisdateien
  mit bekannter Wahrheit, mit dem Regelcode von Commit `2e1c46b`: drei Seeds, 200 Dokumente,
  lognormales Dokument-Rauschen, eine Seed-Streuung τ von 1, 2 oder 5 % von KL(A1) je Arm, mit
  und ohne einen gemeinsamen Anteil der Arme eines Seeds (3 τ), 540 Experimente je Zelle für
  die Welten H1, A3 und A4, 108 für die übrigen, dazu je 108 Experimente mit fünf Seeds für H1,
  A3 und A4 bei τ = 5 %; der Bootstrap zog 4 000 statt 100 000 Stichproben. Das armeigene
  Dokument-Rauschen (log-Standardabweichung 0,05, 0,15 oder 0,3) verschiebt die Seed-Mittel
  eines Arms zusätzlich, mit einer Standardabweichung von bis zu 0,7, 1,9 und 4,3 % von KL(A1);
  etwa die Hälfte der Varianz davon wechselt von Seed zu Seed. Stimmt die Hypothese (Lücke
  25 %, Rückgewinn bis 90 %, Kontrolle bis 8 %), endet die Regel in 55 bis 77 % der Fälle mit
  Ja bei τ = 1 bis 2 % und in 7 bis 20 % bei τ = 5 %, sonst mit „nicht entscheidbar“; ein Nein
  kam dort nicht vor. Stimmt sie nur knapp (Lücke 12 %, Rückgewinn bis 65 %, Kontrolle 10 %),
  endet die Regel fast immer mit „nicht entscheidbar“: Ja in 0 bis 5 %, ein falsches Nein in 2
  von 648 Fällen (beide bei τ = 5 %; Lücke und Rückgewinn liegen dort nahe an den Schwellen
  10 % und 50 %). In Welten, in denen eine Bedingung falsch ist, kam kein Ja vor, außer:
  - Fällt A2 in einem von drei Seeds aus (dort keine Lücke), endet die Regel in 0 bis 2 %
    der Fälle mit Ja. Mit fünf Seeds, von denen einer ausfällt, sind es bei τ = 5 % 6 % ohne
    und 5 % mit gemeinsamem Anteil (dieselben Experimente mit ihren ersten drei Seeds: 1 %),
    mit „nur Vorzeichen und gepaarter t-Test“ 6 und 14 %.
  - Kostet der Deckel 5 % nichts, war ohne die Forderung aus Regel 4 ein Ja in 5 bis 19 %
    der Fälle möglich (nachträglich auf dieselben Experimente angewandt); mit ihr in 1 von
    3 240. Dort (τ = 5 %, starkes armeigenes Dokument-Rauschen) war die Lücke mit Deckel 5 %
    für ein Maß in jedem Seed über 10 % und belegt, obwohl sie wahr 0 ist.

  Weitere Eigenschaften:
  - Bei starkem armeigenem Dokument-Rauschen (log-Standardabweichung 0,3) fällt die Ja-Rate
    bei wahrer Hypothese auf 26 bis 34 % (τ = 1 bis 2 %; bei 0,05 und 0,15: 74 bis 98 %):
    Jedes Maß, dessen Lücke belegt ist, muss auch alle späteren Tests bestehen, und das
    verrauschtere Maß besteht den Rückgewinn dann selten.
  - Bringen Pfad und Kontrolle gleich viel, endet die Regel in 0 bis 6 % der Fälle mit dem
    richtigen Nein, sonst „nicht entscheidbar“. Dafür muss für jeden gelaufenen Rang belegt
    sein, dass er nicht tragen kann (für jedes Maß in M* ein Vorsprung unter 10 % oder für
    jedes Maß in M* ein Rückgewinn unter der Hälfte), und in keinem Seed darf der Vorsprung
    eines Rangs die halbe Lücke erreichen. Das Erste war in 0 bis 6 % der Fälle mit belegter
    Lücke für jeden Rang belegt; das Zweite galt bei τ = 1 bis 2 % in 82 bis 94 % dieser
    Fälle, bei τ = 5 % nur in 22 bis 38 %.
  - Die Sperre „für kein Maß ist L_m < 0 belegt“ greift ohne Grund, vor allem bei großer
    Seed-Streuung: Der Bootstrap zieht nur Dokumente und sieht die Seed-Streuung nicht, und
    dieser Test hat keine Klausel „in jedem Seed“. Ist die wahre Lücke 0, galt L_m < 0 bei
    τ = 5 % in 19 bis 23 % der Fälle als belegt, bei kleinem Dokument-Rauschen in 42 bis 47 %.
    Die Sperre nahm so in einzelnen Zellen bis 19 von 108 richtigen Nein zurück, bei τ = 1 bis
    2 % bis 8 von 108. „Nicht austrainiert“ greift seltener ohne Grund (in einzelnen Zellen
    bis 5 von 108). Beide machen kein Urteil falsch, nur seltener. Für die Sperre nennt
    Abschnitt 13 eine Alternative.
  - Gilt ein Pfad- oder Kontroll-Arm eines kleineren Rangs zufällig als nicht austrainiert,
    ist r* unbekannt und der Teil „Pfad“ der Bedingung Unterraum unklar. Das nahm bei wahrer
    Hypothese in 16 von 3 240 Fällen (0,5 %) ein richtiges Ja zurück.
  - Unter dem Seed-Kriterium nach Wortlaut helfen mehr Seeds kaum, wenn die Arme eines
    Seeds gemeinsam schwanken: Klausel (2) vergleicht die mittlere Differenz mit der
    Streuung innerhalb der Reihen, und diese enthält den gemeinsamen Anteil, der sich in
    der Differenz aufhebt. Bei τ = 5 % mit gemeinsamem Anteil endeten 108 Experimente mit
    fünf Seeds in 9 % der Fälle mit Ja, wenn nur ihre ersten drei Seeds zählten (über alle
    540 Experimente mit drei Seeds: 7 %), und in 13 % mit allen fünf; der Unterschied ist
    nicht belegt. Mit „nur Vorzeichen und gepaarter t-Test“ waren es 23 und 56 %. Ohne
    gemeinsamen Anteil helfen fünf Seeds auch nach Wortlaut (20 und 56 %).
  - Die Kennlinie beschreibt den Regelcode von `2e1c46b`. Was die Regel danach genauer fasst
    (Nachbarn über gedeckte Heads, der Schaden von Blöcken ohne Vergleichsmenge, Credit über
    Links mit positiver Masse, geplante Kürzungen), prüft ein gepaarter Vergleich derselben
    Experimente mit dem Regelcode, der festgeschrieben wird (`checks/kennlinie/compare.py`).

  Die Simulation, ihre Befehle und Tabellen liegen in `checks/kennlinie/`.
