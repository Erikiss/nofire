# Befund

Stand: 28.12.2026. Hauptraster an Pythia-410m, Schicht 10, Seeds 0, 1 und 2, mit dem Code von
`2a47b07` und `configs/pythia410m_core.yaml` (`config_sha256`
`eeab6cee3fe79e4d92dd7f662a06ec28821708cde3eccef35018f7185aa99313`). Alle Schalter der Regel
stehen auf der Vorgabe, gekürzt ist nichts. Wann und wie es lief, steht im Nachtrag unter
„Hauptraster“.

Die Zahlen stammen aus `runs/pythia410m_core/report/bericht.md` und `summary.json`. Beide
erzeugt `dauerfeuer report` aus den Ergebnisdateien, mit dem Code von `2a47b07` in sauberem
Arbeitsbaum. Sie liegen nicht im Repo, sondern in der Sicherung
`dauerfeuer_20261228T111042Z.tar.gz` (SHA-256 im Nachtrag). Die Intervalle sind
Bootstrap-Intervalle über die 200 Auswertungsdokumente (100 000 Wiederholungen). „Belegt“
heißt: nach Holm über die Hauptfamilie (52 Tests) und, wo die Regel es verlangt, in jedem Seed.
Abschnittsnummern ohne Zusatz verweisen auf die Präregistrierung.

## 1. Urteil: nicht entscheidbar

Das Urteil folgt Regel 5 der Entscheidungsregel (Abschnitt 7):
- Die Messkette besteht.
- Alle Varianten sind gelaufen.
- Keine Bedingung ist widerlegt.
- Zwei Bedingungen sind unklar: „wenige Komponenten“ (E4) und „Unterraum“.

Das Urteil ist überbestimmt. Auch mit erfülltem E4 und Unterraum gäbe es kein Ja, denn in der
Variante Deckel 5 % ist E2 nicht erfüllt (Regel 4).

| Bedingung | Zustand | worauf er ruht |
|---|---|---|
| E1 Dauerfeuer | erfüllt | Kreditanteil der dichten Neuronen in A2: Query 0,9989 [0,9988; 0,999], Key 0,8318 [0,8296; 0,8342]. Dichte Neuronen (Query, Key) je Seed: (158, 136), (161, 137), (163, 143). |
| E2 Lücke | erfüllt, allein über KA | L_KA 0,03003 [0,02756; 0,03261], relativ 0,1461 [0,1327; 0,1599]. KN: L_KN −0,00073 [−0,00186; −0,00006], in jedem Seed negativ, Holm-p 0,17, also nicht belegt. M* = [KA]. |
| E3 Rückgewinn | erfüllt | R_KA bei Rang 0: 1,412 [1,316; 1,527]; bei den Rängen 1, 2, 4, 8: 2,19 / 2,69 / 3,31 / 4,11. r* = 0. |
| Kapazität | erfüllt | Vorsprung des Pfads vor der Kontrolle bei Rang 0: D_KA 0,04122 [0,03924; 0,04334], relativ zur Lücke 1,373 [1,282; 1,483] |
| E4 wenige Komponenten | unklar | ρ_KA(8) 0,1052 [0,1037; 0,1067], belegt über 0,10; je Seed 0,049 / 0,118 / 0,149. ρ_KN(8) 0,038 [0,0348; 0,0419], belegt unter 0,10. c je Seed [8; –; –]. |
| Unterraum | unklar | F des Blocks je Paar 0,9852 / 0,9851 / 0,9848; F des Pfads bei r* = 0: 0,9897 / 0,9903 / 0,9899. Alle Werte der Nachbarn sind unbekannt. |

**Warum E4 unklar ist.** Es gibt drei Zustände, und keiner trifft zu:
- *Erfüllt* verlangt für jedes Maß in M_D = {KA, KN} ein ρ_m(8) unter 0,10. Das muss belegt
  sein und in jedem Seed mit dichtem Block gelten, dazu kommt die Spezifität. KN schafft das,
  KA nicht: Gepoolt liegt ρ_KA(8) belegt über 0,10, und in den Seeds 1 und 2 ebenfalls.
- *Widerlegt, weil nicht ersetzbar* verlangt ρ_m(8) über 0,10 für jedes Maß in M_D. KN liegt
  belegt darunter, KA in Seed 0 auch.
- *Widerlegt, weil verzichtbar* verlangt einen Entfernungsschaden unter 10 % der KL von A2.
  Er ist das 21-Fache (KA) und das 26-Fache (KN).

Die Spezifität gegen die Nachbarn ist außerdem nicht prüfbar (Abschnitt 2 dieser Datei,
Nachbarn). Sie entscheidet hier nichts, weil schon ρ_KA(8) „erfüllt“ ausschließt.

**Warum Unterraum unklar ist.** Block und Pfad liegen in jedem Paar mit der unteren Grenze über
0,7; die kleinsten sind 0,9829 und 0,9887. Widerlegt wäre Unterraum erst bei oberen Grenzen von
höchstens 0,3. Es fehlt allein der Nachweis, dass der Block über den Nachbarn liegt, gerechnet
über dieselben Heads. Alle zehn Nachbarwerte je Paar sind unbekannt, und ein unbekannter Wert
zählt nie für ein Bestehen. Warum sie unbekannt sind, steht unter Nachbarn: Es liegt am
Messaufbau, nicht an den Daten.

**Ausgelöste Vorbehalte** (Abschnitt 7; sie ändern das Urteil nicht):
- *Der dichte Pfad macht den sparsamen Teil unlesbarer.*
  - Beim Rang r* = 0 ist der sparsame Teil von A3 belegt schwerer zu lesen als A1:
    Auslöschung oder n80 liegen mehr als 10 % höher. Auf allen Rängen heißt es „schlechter
    lesbar“.
  - Paarbeiträge enthalten keine Pfadterme, in A3 tragen die Paare also nur den Rest des
    Logits. Ein Teil des Anstiegs kann daher kommen. E5 geht nicht in die Regel ein.
- *Die lineare Ersetzung kostet mehr als die ganze Lücke.*
  - Ersetzt man den dichten Block von A2 durch Mittel plus Regression vom Rang 8, steigt
    KL_KA im Mittel um 0,392 (Seeds 0,183 / 0,439 / 0,554). Das ist das 13-Fache der Lücke von
    0,030.
  - Der so linearisierte A2 läge auf KA bei etwa 0,57, schlechter als A1 (0,2055). Für KN
    gelingt die Ersetzung: Der Restschaden liegt bei 0,005 bis 0,011.
  - „Nicht ersetzbar“ heißt hier: nicht durch die Regression des Auftrags. Sie minimiert den
    quadratischen Fehler in q und k, nicht die KL (Abschnitt 14).
- *Der Pfad-Arm ist treuer als A2.*
  - Auf KA liegt A3 bei 0,1631, A2 bei 0,1755 und A1 bei 0,2055. R_KA(0) = 1,41 liegt in jedem
    Seed über 1.
  - Ein statischer Vektor in q und k (64 Werte je Head und Seite) holt also mehr als die ganze
    Lücke zurück. Die Lücke A1 − A2 unterschätzt damit, was eine dichte Komponente wert ist.
  - Der Pfad-Arm unterscheidet sich von A2 um mehr als die Dichte: Sein Vektor liegt außerhalb
    von Deckel und Budget.
- *Die Lücke schrumpft noch; mehr Training könnte sie schließen.*
  - Die Lücke im Treue-Fehler der Trainings-Batches (A1 − A2, Mittel über die Seeds) fiel von
    0,2033 bei 75 % der Schritte auf 0,04893 am Ende.
  - Die beiden Messfenster liegen beiderseits des Lernraten-Abfalls: Die Lernrate ist nach dem
    Aufwärmen bis 75 % der Schritte konstant und klingt danach auf null ab
    (`dauerfeuer/optim.py`). Ein Teil des Rückgangs kann daher kommen. „A2 holt noch auf“ ist
    nicht ausgelöst.

## 2. Kontrollen

**Messkette** (Abschnitt 4): Alle elf Prüfungen sind erfüllt.
- Bekannte Antwort: LIN gegen KL_m(A1) ergibt KA 0,03445 und KN 0,06044, beide unter der
  Grenze 0,10.
- Der Deckel hält in allen Armen mit Deckel. Je Arm, Seed und Seite liegen höchstens 0,46 % der
  Neuronen über dem 1,15-Fachen des Deckels (Grenze 1 %). Der Kreditanteil dichter Neuronen
  ist 0.
- A2 nutzt sein Budget. Auf den Auswertungsdokumenten hat es höchstens 105 % und mindestens
  95 % der aktiven Neuronen von A1.
- Adapter, Daten, Credit-Arithmetik, Skala, Rauschboden sowie die Läufe von A1 und A2 in jedem
  Seed: erfüllt.
- Kalibrierung an Qwen3-1.7B, Schicht 12, gegen Tabelle 7 der Quelle (Nachtrag, 28.12.2026),
  Quellwert jeweils in Klammern: KN 0,006786 (0,0062), KA 0,2131 (0,2), n80 252 (322),
  Auslöschung 1,476 (1,6). Alle Werte liegen innerhalb eines Faktors 3.

**Was fehlt.** Der Bericht meldet zwei Auffälligkeiten, beide auf der Key-Seite: In K0, Seed 0,
und in A2dense, Seed 2, ist die Summe der Credit-Anteile über die 1 928 024 starken Links um
mehr als 0,001 größer als die Zahl der Links. Das sind Rundungsfehler, keine Zählfehler:
- Die Credit-Summen je Dokument, Head und Neuron werden als float32 gespeichert
  (`dauerfeuer/evaluate.py`, `credit_q_doc` und `credit_k_doc`). Bei etwa 410 000
  nichtnegativen Werten gibt das einen Fehler bis etwa 0,12.
- Die Prüfung in `dauerfeuer/collect.py` hat eine feste Toleranz von 0,001.
- Ein falsch gezählter Link verschöbe die Summe um etwa 1. Links ohne Masse gibt es in beiden
  Läufen auf der Key-Seite keine.

Kein Lauf ist entwertet, und keine Zahl der Regel ändert sich; der Kreditanteil bewegt sich
höchstens um 6e-8 relativ. Der Code der Auswertung ist festgeschrieben und bleibt, wie er ist.

**Nachbarn** (Abschnitt 6): nicht prüfbar. Der Bericht nennt als Grund, dass c(σ) in den Seeds
1 und 2 nicht definiert ist; das folgt aus ρ_KA(8). Zwei weitere Gründe gelten unabhängig davon:
- *Keine Ziehung zählt* (Bedingung (a)):
  - Ein Head gilt als gedeckt, wenn jeder dichte Block, den er liest, in der Ziehung eine
    Nachbarmenge hat. Das sind sein Query-Block und der Key-Block des Key-Heads, den er liest
    (`_head_coverage` in `dauerfeuer/decompose.py`).
  - Alle 16 Heads haben auf beiden Seiten einen dichten Block. Mengen fanden sich nur für
    Key-Head 1 und für die Query-Heads 5, 8, 11 (Seed 0), 6, 8, 10, 11 (Seed 1) und 5, 10, 11
    (Seed 2).
  - In Pythia liest jeder Query-Head den Key-Head mit derselben Nummer. In keiner der 40
    Ziehungen je Seed ist deshalb ein Head gedeckt.
- *Der Anteil ohne Vergleichsmenge liegt über der Hälfte* (Bedingung (c)): am dichten Credit
  0,85 / 0,84 / 0,89, am Schaden S_KA(nichts) in jedem Seed 1.

Keine Menge gibt es in zwei Fällen: wenn das Ziel min(c_D, ½·c_S) null ist, oder wenn kein
Anfang einer zufälligen Reihenfolge der feuernden sparsamen Neuronen das Band ±10 % um das Ziel
trifft. Gedeckt sind gerade die Blöcke mit winzigem Credit; ihr Zielverhältnis liegt zwischen
6e-5 und 9e-3. Welcher der beiden Fälle für welchen Block gilt, steht in den Zerlegungsdateien
des Budget-Arms und ist nicht ausgewertet.

Das ist eine Eigenschaft der vorab festgelegten Nachbar-Regel in diesem Modell, kein
Rechenfehler. Abschnitt 8 sagt schon, dass der Vergleich mit den Nachbarn für Unterraum wenig
prüft, wenn der Block mehr als ein Drittel des Credits seines Heads trägt. Hier fällt er ganz
aus.

**Kapazität** (Abschnitt 6): Die Kontrollen mit gedeckelten Zusatzneuronen sind kaum besser als
A1. Auf KA liegen K0 bei 0,2043, K1 bei 0,2036, K2 bei 0,2025 und K4 bei 0,2013, A1 bei 0,2055.
Die Pfad-Arme sind weit besser: A3 0,1631, A4r1 0,1396, A4r2 0,1248, A4r4 0,1061, A4r8 0,0821.
Der Vorsprung des Pfads vor der Kontrolle ist bei jedem Rang belegt.

**Seeds** (Abschnitt 4):
- Das Seed-Kriterium ist in allen 22 Zeilen erfüllt (E2, E3, Kapazität; KA und KN; Ränge 0
  bis 8). Es verlangt gleiches Vorzeichen, eine mittlere Differenz über der SD innerhalb der
  Seeds und einen gepaarten t-Test.
- Die Bootstrap-Intervalle laufen nur über Dokumente. Die Streuung zwischen den Seeds erfasst
  allein die Klausel „in jedem Seed“.
- Bei E4 entscheidet genau diese Klausel: ρ_KA(8) streut von 0,049 bis 0,149.

**Varianten** (Abschnitt 6): Alle sind gelaufen. Keine widerspricht einer Bedingung der
Hauptanalyse (erfüllt gegen widerlegt).

| Variante | Lesart | E1 | E2 | E4 | daneben |
|---|---|---|---|---|---|
| Deckel 5 % | `cap5` | erfüllt | unklar | erfüllt | ρ_KA(8) 0,0047, c [8; 8; 8]; l_KA 0,1215 |
| verschobene Fenster | `windows_shifted` | – | unklar | – | E3 und Kapazität nicht auswertbar |
| verschobene Fenster | `windows_late` (ohne Positionen 0 bis 31) | – | unklar | – | – |
| dichte Menge nach Fenster | ab 512, ab 1 024, Strom | erfüllt | – | unklar | ρ_KA(8) 0,105 |
| „dicht“ ab 10 % | `dense_thr10` | erfüllt | – | unklar | ρ_KA(8) 0,105 |
| „dicht“ ab 50 % | `dense_thr50` | erfüllt | – | erfüllt | ρ_KA(8) 0,040, c [8; 8; 8] |
| Startpunkt | A2dense statt A2 | erfüllt | unklar | unklar | ρ_KA(8) 0,248, c in keinem Seed |

E2 ist in allen vier Lesarten, die E2 wiederholen, aus demselben Grund unklar:
- Dort ist die negative KN-Lücke belegt, also greift die Sperre „L_m < 0 belegt“.
- Die KA-Lücke ist in allen vier belegt (M_L = [KA]), auch ohne die Positionen 0 bis 31 und mit
  A2dense als Budget-Arm.
- In der Hauptanalyse steht E2 nur, weil die negative KN-Lücke den Holm-Test nicht besteht
  (p 0,17), obwohl sie in jedem Seed negativ ist.

Der Deckel kostet also Treue im Attention-Muster (KA), nicht in der Vorhersage des nächsten
Tokens. Dort ist A1 etwas besser als A2.

E4 hängt an der Schwelle für „dicht“: Ab 50 % Feuerrate ist der Block mit Rang 8 ersetzbar, ab
20 % nicht. Das sagt das Ratenmodell in Abschnitt 14 voraus: Bei normalverteilter Voraktivierung
bleiben nach Mittelwert und bester linearer Näherung bei 20 % Feuerrate etwa 51 % des
Entfernungseffekts übrig, bei 50 % etwa 18 %. Zwei Einschränkungen:
- In den Varianten entfällt bei E4 die Spezifität. Ein E4 „erfüllt“ dort ersetzt das der
  Hauptanalyse nicht.
- „Dicht ab 50 %“ kann nach Abschnitt 6 kein Ja tragen.

**Paar oder Gleichlauf** (beschreibend, Abschnitt 6):
- In A1 sind 192 bis 196 der 200 Links klassifiziert. Ihr Anteil „gemeinsamer Kontext“ liegt
  bei 0,05 bis 0,09; der Zufallswert gegeben die Query-Seite liegt bei etwa 2e-4.
- In A2 sind nur 70 bis 75 klassifiziert. Bei 122 bis 128 Links feuert das Key-Neuron an s
  nicht.
- Der Anteil in A2 liegt bei 0,63 bis 0,75. Er kommt von den Links dicht × dicht: Sie gelten
  alle als gemeinsamer Kontext, und dort liegt schon der Zufallswert gegeben die Query-Seite
  bei 0,93 bis 0,96. Bei dicht × sparsam liegt der Anteil bei 0 bis 0,07.

## 3. Lesarten nach Wortlaut

Ohne eigenes Urteil (Abschnitt 8) stehen hier die vier Nein-Fälle des Auftrags in ihrer
einfachsten Lesart:
- A2 ist in jedem Seed ohne dichtes Neuron: nein.
- |L_m| ist höchstens so groß wie die gepoolte SD über die Seeds: nein, für beide Maße. Für KA
  steht 0,03003 gegen 0,00097, für KN −0,00073 gegen 0,00011. Auch die KN-Lücke liegt also
  außerhalb des Seed-Rauschens, mit negativem Vorzeichen.
- D_m(r) ist für jeden Rang höchstens so groß wie diese SD: nein. Für KA liegt D bei 0,041 bis
  0,116 gegen höchstens 0,00076, für KN bei 0,0014 bis 0,0041 gegen höchstens 0,00009.
- F je Seed-Paar: Block 0,9852 / 0,9851 / 0,9848, Pfad 0,9897 / 0,9903 / 0,9899.

Keiner der vier Nein-Fälle trifft in dieser Lesart zu.

Unter den Alternativen der Schalter aus Abschnitt 13, die nur die Auswertung ändern, bliebe das
Urteil dasselbe. Keine berührt ρ_KA(8) in den Seeds 1 und 2 oder die fehlende Deckung der
Nachbarn. Das ist abgeleitet, nicht nachgerechnet.

## 4. Prüfung

Bevor diese Datei entstand, haben zwei Prüfer mit frischem Kontext versucht, die Lesart des
Urteils zu brechen. Jeder hatte die Präregistrierung, den Code der Auswertung und einen
wörtlichen Auszug aus `bericht.md`.

| Aussage | Ergebnis |
|---|---|
| Das Urteil folgt der Regel (Regel 5). | bestätigt |
| E4 ist unklar, weil ρ_KA(8) die 0,10 belegt überschreitet und die Spezifität nicht prüfbar ist. | Bestätigt, mit einer Präzisierung: Der Grund des Berichts für die fehlende Spezifität (c(σ)) folgt aus ρ_KA. Unabhängig davon gelten (a) und (c). |
| Unterraum ist nur wegen der Nachbarn unklar. | Bestätigt. Meine erste Erklärung war falsch: Ich hatte angenommen, der dominante Block lasse keine Neuronen mit vergleichbarem Credit übrig. Die Regel verlangt aber keinen vergleichbaren Credit. Der Grund ist, dass Query- und Key-Seite nie im selben Head gedeckt sind. |
| Mehr Seeds ändern das Urteil nicht. | Teilweise. Ein Ja ist mit den Seeds 0 bis 2 ausgeschlossen. Offen blieb ein Nein über das Pfad-F, falls ein neuer Seed r* verschiebt. Das habe ich danach nachgesehen: Das Pfad-F liegt auf jedem Rang (0, 1, 2, 4, 8) in jedem Paar zwischen 0,985 und 0,991, weit über 0,3 (Punktwerte aus `compare/subspace.json`). Damit ist auch ein Nein ausgeschlossen. Nachträgliche Seeds wären außerdem eine Abweichung, denn über die Zahl der Seeds wird vor dem Start entschieden (Abschnitt 13). |
| Die zwei Meldungen unter „Was fehlt“ sind Rundungsfehler. | Bestätigt. Die Ursache ist korrigiert: Es liegt an der float32-Speicherung, nicht an der Summierung. |
| Die vier Vorbehalte sind zu Recht ausgelöst. | bestätigt |
| Kein Zustand ergibt sich allein aus dem Messaufbau. | Teilweise. Keine erfüllte Bedingung ist durch Konstruktion erfüllt. Unterraum ist allein wegen der Bauart der Nachbar-Kontrolle unklar, E4 aus inhaltlichem Grund. Das Urteil hängt an keinem von beiden allein (Regel 4, Deckel 5 %). |

Danach habe ich am Original nachgeprüft:
- die float32-Speicherung (`evaluate.py`);
- die Deckungsregel (`decompose.py`);
- Regel 4 im Code (`verdict.py`);
- die Einzelheiten der Lücke in allen vier Lesarten mit E2 (Bericht, Abschnitt 6);
- das Pfad-F aller Ränge (`compare/subspace.json` aus der Sicherung);
- Abschnitt 13 zu den Seeds.

Kein frischer Prüfer hat gesehen: diese Datei als Ganzes, die Abschnitte 7 bis 9 des Berichts
und die explorativen Berichte. Die Zahlen daraus habe ich übertragen und gegen die Berichte
geprüft.

## 5. Explorativ

Was hier steht, hat keinen Einfluss auf das Urteil (Abschnitt 9). Es ist beschreibend und
steht ohne Intervalle, wo nichts anderes vermerkt ist.

**Nach Head-Klasse.** Die Klassen stammen aus der Charakterisierung. Gemittelt ist über die
Heads der Klasse und die Seeds.

| Klasse | Heads | KA A1 | KA A2 | KA A3 | KA A4r8 | Schaden ohne Block |
|---|---|---|---|---|---|---|
| inhaltlich | 5 | 0,2586 | 0,2782 | 0,2202 | 0,1235 | 4,065 |
| gemischt | 6 | 0,2208 | 0,1691 | 0,1693 | 0,0836 | 3,506 |
| positionell | 5 | 0,1341 | 0,0804 | 0,0986 | 0,0389 | 3,649 |

Die Lücke zwischen A1 und A2 entsteht in den positionellen und den gemischten Heads. In den
inhaltlichen Heads ist A2 schlechter als A1. Die Pfad-Arme sind in allen drei Klassen besser als
A1.

**Nach Terzilen der Query-Tokens.** Geteilt wird nach Surprisal und nach Surprisal minus
vorheriger Entropie.
- Der dichte Block trägt in jedem Terzil 0,9996 bis 1 des zentrierten Logits der starken Links
  im Budget-Arm. Sein Entfernungsschaden auf KA liegt in jedem Terzil bei 3,67 bis 3,80.
- Die KA-Lücke wächst mit dem Surprisal. Vom unteren über das mittlere zum oberen Terzil
  beträgt sie 0,021 / 0,031 / 0,038 in Seed 0, 0,021 / 0,031 / 0,037 in Seed 1 und
  0,022 / 0,032 / 0,038 in Seed 2.
- Nach Surprisal minus vorheriger Entropie ist sie flach: 0,028 bis 0,032.
- Bei KN ist A2 vor allem im unteren Surprisal-Terzil schlechter als A1 (Seed 0: 0,0102 gegen
  0,0085), im oberen gleich (0,0069 gegen 0,0069).
- Hier schließt die explorative Auswertung „Dauerfeuer relativ zur Entropie“ an. Ihr zweiter
  Teil ist noch nicht gelaufen.

**Ohne Überlappung mit dem Trainingsstrom.** 15 der 200 Dokumente teilen eine Folge von
mindestens 50 Tokens mit dem Trainingsstrom. Ohne sie liegt KA bei 0,2043 für A1 und 0,1743 für
A2; mit allen Dokumenten sind es 0,2055 und 0,1755. Die Lücke bleibt bei 0,030.

**Blöcke im Logit des Budget-Arms.** Gemittelt über die Heads trägt der Block dicht × dicht
0,984 bis 0,986 der Kovarianz des Logits. Das Abstandsmodell erklärt 0,370 bis 0,372 seiner
Varianz. Für das ganze Logit sind es 0,367, im nativen Modell 0,342.

**Mittelwert statt Entfernen.** Ersetzt man den dichten Block von A2 durch seinen Mittelwert,
ist der KA-Schaden größer als beim Entfernen: 3,91 / 3,98 / 3,95 gegen 3,72 / 3,73 / 3,73. Bei
KN halbiert der Mittelwert den Schaden (0,10 gegen 0,215). Auf der Attention-Seite ist der Block
also kein konstanter Versatz. Der Mittelwert ist optimal im quadratischen Fehler in q und k,
nicht in der KL.

**F der Nachbarn nach Position.** F der Nachbarn je Ziehung liegt bei 0,083 bis 0,403, F des
Blocks bei 0,985. Die Nachbarwerte sind aber über die Heads mit gefundener Menge gerechnet, der
Block über alle Heads. Das ist nicht der Vergleich über dieselben Heads, den Abschnitt 6
verlangt, und kein Beleg dafür, dass der Block über den Nachbarn liegt.

**Trainings-Checkpoints von Pythia.** Gelaufen sind A1 und A2, je ein Lauf mit Seed 0; die
Intervalle laufen nur über Dokumente.

| Revision | DC_q | DC_k | l_KA | L_KN | ρ_KA(8) | ρ_KN(8) |
|---|---|---|---|---|---|---|
| step4000 | 0,9979 | 0,9648 | 0,0856 | −0,00109, belegt | 0,253 | 0,284 |
| step16000 | 0,9975 | 0,9351 | 0,0846 | −0,00071, belegt | 0,2375 | 0,1225 |
| step64000 | 0,9995 | 0,8695 | 0,1019 | −0,00114, belegt | 0,146 | 0,0651 |
| step143000 (Hauptraster, Seed 0) | 0,9992 | 0,8244 | 0,1447 | −0,00068 | 0,0492 | 0,0251 |

- Dauerfeuer entsteht an jedem Checkpoint.
- Je weiter Pythia trainiert ist, desto besser ist der Block auf der Attention-Seite mit Rang 8
  ersetzbar und desto größer die relative KA-Lücke; der Kreditanteil auf der Key-Seite sinkt.
- Die Checkpoint-Läufe enden mit „nicht entscheidbar“. Ohne Pfad-Arme sind E3 und Kapazität dort
  nicht auswertbar.

**Arm 2 an Qwen3-1.7B.** Schicht 12, ein Lauf mit Seed 0, ohne Intervalle.
- A2 gegen A1 der Kalibrierung: KA 0,2018 gegen 0,2131, eine Lücke von 0,011 (relativ 5 %); KN
  0,007876 gegen 0,006786, also ist A2 schlechter.
- Mit Deckel 5 %, A2c5 gegen A1c5: KA 0,247 gegen 0,264 (relativ 6 %); KN 0,009645 gegen
  0,00834.
- In A2 sind 272 Query- und 135 Key-Neuronen dicht, mit Kreditanteilen von 0,9999 und 0,9972.
- Das Muster gleicht Pythia: Dauerfeuer entsteht, die KA-Lücke ist positiv, die KN-Lücke
  negativ. Die relative KA-Lücke ist kleiner.

**Dauerfeuer relativ zur Entropie.** Den Code hat Codex geschrieben (`e33537b`, Methode in
`docs/entropie.md`). Er lief am 28.12.2026 auf den Gewichten des Hauptrasters (Nachtrag).
- Gerechnet ist je Seed getrennt, mit 95-%-Intervallen aus 2 000 Ziehungen ganzer Dokumente und
  ohne Korrektur für Mehrfachvergleiche.
- H(t) ist die Entropie der Vorhersage nach dem Lesen von t, S(t) das Surprisal von t.
- u = (z(H(t−1)) + z(S(t)))/2 ist eine Annahme (Nachtrag). „Hohes u“ heißt ab dem 70.
  Perzentil.
- Die Zahlen stammen aus Fenster 0. Die beiden anderen Fenster zeigen dieselben Vorzeichen.
- Drei Werte stehen für die Seeds 0, 1 und 2.

1. *Seitenkanal, die Norm von B(Ax) in A4r1 bis A4r8.*
   - Mit H(t) wächst er nicht. Auf der Key-Seite ist die Steigung in allen Rängen und Seeds
     negativ, bei A4r1 −0,30 / −0,27 / −0,28 je Nat bei einer Norm um 15,5. Auf der
     Query-Seite ist sie negativ oder offen.
   - Bei hohem u ist die Query-Seite von A4r1 stärker (+0,77 / +0,77 / +0,79 bei einer Norm
     um 7,7) und die Key-Seite schwächer (−0,86 / −0,78 / −0,82).
   - Mit höherem Rang verschwindet das; bei A4r8 liegt die Query-Seite bei −0,16 bis −0,17.
2. *Dichte Neuronen gegen ihre Nachbarn im selben Head, A2.*
   - Die dichten Neuronen feuern im Mittel auf 66 bis 75 % der Tokens, die übrigen Neuronen
     desselben Heads auf 0,03 bis 0,16 %.
   - Bei hohem u feuern die dichten Query-Neuronen seltener: 63,8 gegen 69,1 %, 63,1 gegen
     68,3 % und 61,6 gegen 67,8 %. Ihr Abstand zu den Nachbarn sinkt um 5,25 / 5,18 /
     6,17 Prozentpunkte.
   - Mit H(t) selbst ändert sich dieser Abstand auf der Query-Seite nicht einheitlich (−0,07 /
     +0,18 / +0,12 Prozentpunkte je Nat). Auf der Key-Seite fällt er mit H(t) leicht (−0,54 /
     −0,52 / −0,35); mit u ändert er sich dort uneinheitlich.
   - Bei gleicher Zahl aktiver Neuronen verschiebt sich das Feuern bei hohem u nur um 0,10 bis
     0,43 Prozentpunkte zu den dichten Neuronen. Weil die Nachbarn fast nie feuern, legt die
     Gesamtzahl die Zahl der dichten schon fast fest; diese Kontrolle sagt hier wenig.
   - A2dense zeigt dasselbe Muster.
3. *Schriftwechsel.*
   - Es gibt 429 Wechsel, aber nur in 23 der 200 Dokumente.
   - Am ersten Token der neuen Schrift sinkt H gegenüber dem Token davor um 0,87 Nat
     [0,32; 1,19].
   - Der Anteil feuernder dichter Key-Neuronen steigt dort in A2 um 4,2 / 3,5 / 3,3
     Prozentpunkte, alle Intervalle über null. Die Key-Norm des Rang-1-Pfads sinkt um 0,87 /
     0,79 / 0,83. Die Query-Seite ändert sich nicht einheitlich.
   - Verglichen werden zwei verschiedene Tokens, und ein Wechsel fällt oft mit anderen
     Änderungen im Text zusammen.
   - Der Vergleich mit einem Doppelpunkt vor dem Wechsel bleibt offen: Es gibt nur 15 solche
     Paare in 2 Dokumenten.
4. *KA-Lücke nach Surprisal.*
   - Die Terzile des Hauptberichts sind reproduziert: in Seed 0 0,021 / 0,031 / 0,038, flach
     nach S − H(t−1).
   - Der Anstieg kommt aus den inhaltlichen Heads. Dort liegt die Lücke im unteren Terzil bei
     −0,056 / −0,055 / −0,043, A2 ist also schlechter als A1. Im oberen Terzil liegt sie bei
     etwa null (0,003 / 0,002 / 0,004).
   - In den gemischten und positionellen Heads liegt sie in allen Terzilen bei 0,05 bis 0,06.
   - Im gemeinsamen Modell trägt S mehr als H(t−1). Vom Unterschied zwischen oberem und unterem
     Terzil (0,0166 / 0,0164 / 0,0152) gehen 0,009 über S und 0,002 bis 0,003 über H(t−1).
     Der Rest von 0,004 bis 0,005 bleibt unerklärt.
   - Mit H(t) im Modell verschwindet der Beitrag von H(t−1) über alle Heads; in den
     inhaltlichen Heads bleibt er positiv. H(t) und S bleiben positiv.
5. *Qwen3-1.7B, nur zu Frage 4, Seed 0, über die Heads gemittelt.*
   - Auch hier wächst die Lücke mit S, in Fenster 0 von 0,005 über 0,013 auf 0,016.
   - Nach S − H(t−1) ist sie nicht flach, sondern U-förmig.
   - Im gemeinsamen Modell tragen H(t−1) und S etwa gleich viel, und fast die Hälfte des
     Anstiegs bleibt unerklärt.

**Abgleiche.** H(t−1) und S stimmen exakt mit den gespeicherten Werten des Hauptrasters überein,
die neu berechnete KA-Lücke bis auf 1,2e-7. Die dichten Mengen sind so groß wie in Abschnitt 1.

**Semantische Probe zum ungeklärten Rest.** Sie ist explorativ und hat keinen Einfluss auf das
Urteil (`python -m dauerfeuer.semantik`, Commit `1606fa6`). Gefragt ist, welche Textsorten den
Teil der KA-Lücke tragen, den S, H(t−1) und H(t) nicht erklären. Die Probe liest die Werte der
Entropie-Auswertung aus Fenster 0 und 1024 und rechnet kein Modell.

- *Methode.*
  - Sieben Kategorien standen vor dem ersten Ergebnis fest. Zwei folgen den Themen einer Auswahl
    aus Eriks anderer Arbeit: Zeilen mit Linux-, Docker- oder Kubernetes-Wörtern und Zeilen mit
    Fehlerwörtern. Dazu kommen Codezeilen, Tokens mit Ziffer, Tokens mit Nicht-ASCII-Byte, reiner
    Leerraum und reine Satzzeichen. Die Wortlisten sind Annahmen.
  - Je Dokument kommt die Pile-Teilmenge aus dem Manifest.
  - Gerechnet wird wie in Punkt 4 innerhalb von Dokument und Positionsbereich, mit 2000
    Ziehungen ganzer Dokumente je Seed. Ohne Kategorien gibt die Zerlegung die Zahlen aus Punkt 4
    genau wieder.
  - Der Rest teilt sich in zwei Teile. Die *Zusammensetzung* kommt daher, aus welchen Dokumenten
    und Positionsbereichen die Tokens der Terzile stammen. Der Rest *innerhalb* bleibt innerhalb
    der Dokumente übrig.
- *Wo der Rest liegt (Fenster 0).*
  - Über alle Heads ist der Rest 0,0041 / 0,0046 / 0,0045 von 0,0166 / 0,0164 / 0,0152.
    Davon sind 0,0013 [−0,0016; 0,0040] / 0,0020 / 0,0019 Zusammensetzung, und innerhalb der
    Dokumente bleiben 0,0027 / 0,0026 / 0,0026.
  - In den inhaltlichen Heads ist der Rest knapp die Hälfte des Anstiegs (in Seed 0 0,027 von
    0,058). Zwei Drittel davon sind Zusammensetzung (0,018 [0,011; 0,026]).
  - Diese Zusammensetzung tragen fast ganz Dokumente aus Github (0,009) und Pile-CC (0,007).
    In ihnen fallen eine negative Lücke und viele vorhersagbare Tokens zusammen. Bei Github zeigt
    das schon das Mittel der Gruppe (−0,050). Bei Pile-CC liegt es an einzelnen Dokumenten; das
    Mittel der Gruppe (−0,023) liegt beim Mittel aller Dokumente.
- *Die vorab festgelegten Kategorien erklären fast nichts.* (Modell mit H(t), Seed 0)
  - Über alle Heads senken sie den Rest in Fenster 0 von 0,0038 auf 0,0037 und in Fenster 1024
    von 0,0062 auf 0,0061.
  - Zeilen mit Fehlerwörtern (7624 Tokens in 43 Dokumenten) haben über alle Heads ein Residuum
    von −0,0002 [−0,0021; 0,0017].
  - Linux, Docker und Kubernetes sind in den Pile-Daten zu selten, um etwas zu tragen: 577
    Tokens in 10 Dokumenten. Kein Residuum ist von null zu unterscheiden.
  - Ziffern liegen über alle Heads unter der Erwartung (−0,0098 [−0,015; −0,005]),
    Nicht-ASCII-Tokens darüber (0,0082 [0,0045; 0,013]). Das gilt in allen Seeds und beiden
    Fenstern, trägt aber zum Rest kaum bei.
- *Glücksrad.* Gelesen habe ich in Fenster 0 die Tokens mit dem größten Residuum, über die Seeds
  gemittelt. Zwei Muster fielen auf, und keins davon ist ein Thema:
  - Wo A2 viel schlechter ist als erwartet, wiederholt der Text oft etwas, das schon da war.
    Beispiele sind dieselbe Hex-Zeichenkette dreimal, ein zitierter Absatz und eine UUID.
  - Wo die dichten Query-Neuronen von A2 am stärksten schweigen, steht das Token fast immer
    mitten in einem Wort („Go|alk|ickers“, „N|ank|ai“, „hex|ade|cimal“).
  - Daraus wurden zwei Kategorien. Ein *wiederholtes Tokenpaar* liegt vor, wenn das Paar aus t−1
    und t im Fenster schon vorkam. Dazu kommt das *Wortinnere*. Weil beide erst nach dem Lesen
    entstanden, sind sie an Fenster 1024 geprüft. Das ist anderer Text, aber aus denselben 200
    Dokumenten.
- *Fenster 1024.* Beide Muster halten in allen drei Seeds, mit Intervallen ohne null.
  - Bei wiederholten Paaren (74 009 Tokens) liegt die Lücke der inhaltlichen Heads unter der
    Erwartung: −0,025 [−0,029; −0,022] / −0,025 / −0,023, über alle Heads −0,0076 / −0,0076 /
    −0,0068. Die dichten Query-Neuronen feuern dort 2,7 / 2,5 / 2,8 Prozentpunkte mehr.
  - Im Wortinneren (15 695 Tokens) liegt sie darüber: +0,023 [0,017; 0,030] / 0,022 / 0,017 in
    den inhaltlichen Heads, +0,012 / 0,011 / 0,009 über alle. Die dichten Query-Neuronen feuern
    dort 2,2 / 2,5 / 2,5 Prozentpunkte weniger.
  - Diese zwei Kategorien halbieren den Rest innerhalb der Dokumente. Über alle Heads sinkt er in
    Seed 0 von 0,0026 auf 0,0013, in den inhaltlichen Heads von 0,0086 auf 0,0037. Die Seeds 1
    und 2 und Fenster 0 zeigen dasselbe.
  - Die Zusammensetzung bleibt (0,0036 über alle Heads, 0,030 in den inhaltlichen). Innerhalb
    der Dokumente lässt sie sich nicht erklären.
- *Lesart.*
  - Die Themen der Auswahl erklären den Rest nicht.
  - Innerhalb der Dokumente erklärt ihn zur Hälfte Textmechanik, nicht Bedeutung: Kopieren aus
    dem Kontext und das Fortsetzen von Wörtern. Zwischen den Dokumenten zählt, welche Dokumente
    es sind: vor allem Code (Github) und einzelne Web-Dokumente (Pile-CC).
  - Über alle Heads ist der Rest in Fenster 1024 0,0064 von 0,0204. Mit H(t) und den zwei neuen
    Kategorien bleiben 0,0048: 0,0036 Zusammensetzung [−0,00002; 0,0072] und 0,0013 innerhalb der
    Dokumente.
  - Eine Auffälligkeit, nicht geprüft: Je mehr die dichten Query-Neuronen in einer
    Pile-Teilmenge feuern, desto negativer ist dort die Lücke der inhaltlichen Heads. Die
    Spanne reicht von DM Mathematics (56 %, +0,025) bis Github (74 %, −0,050). Spearman über die
    zehn Teilmengen ist −0,84 in Fenster 0 und −0,90 in Fenster 1024 (Seed 0, aus Abschnitt 3
    des Berichts). Die meisten Tokenkategorien zeigen dieselbe Richtung, Leerraum nicht. Es sind
    zehn Punkte aus einem Querschnitt.

- *Runde 2: Buchstaben als Codes.* Auf Eriks Anregung kamen vier vorab festgelegte Kategorien
  dazu (Commit `22a3989`):
  - Basenfolgen: mindestens 10 Zeichen aus A, C, G, T, U.
  - Aminosäurefolgen: mindestens 15 Großbuchstaben aus den 20 Einbuchstaben-Codes, nicht nur
    Basen.
  - Abkürzungen: 2–6 Großbuchstaben.
  - Tokens aus einem einzigen Buchstaben.

  Außerdem eine Buchstabentafel: ein Gewicht je Buchstabe a–z, gerechnet nach S, H(t−1) und H(t).
  - In den 200 Testdokumenten steht in beiden Fenstern keine einzige Basen- oder
    Aminosäurefolge. Ob genetischer Code etwas trägt, lässt sich mit diesen Daten nicht prüfen.
  - Abkürzungen (3623 Tokens in 166 Dokumenten): Die dichten Query-Neuronen feuern 2,0 / 1,8 /
    2,5 Prozentpunkte mehr. Die KA-Lücke ändert sich nicht; über alle Heads liegt das Residuum bei
    0,0009 [−0,0049; 0,0069].
  - Tokens aus einem Buchstaben (13 626 Tokens): Darunter sind das Wort „a“, Kennbuchstaben und
    der erste Buchstabe seltener Wörter; gezählt habe ich die Arten nicht. A2 ist dort schlechter, um −0,0145 [−0,021; −0,009] in
    den inhaltlichen Heads und −0,0074 über alle. Die dichten Query-Neuronen feuern
    1,5 Prozentpunkte mehr. Fenster 1024 zeigt dasselbe.
  - Vom Rest erklären die vier Kategorien nichts. Über alle Heads bleibt er in Fenster 0 bei
    0,0038 und sinkt in Fenster 1024 von 0,0062 auf 0,0061. Die Buchstabentafel erklärt auch
    nichts (0,0039 und 0,0063).
  - Die Tafel selbst ist stabil. Ihre 26 Gewichte für das Feuern der dichten Query-Neuronen
    stimmen zwischen den Fenstern mit r = 0,90 / 0,86 / 0,85 überein, für die Lücke der
    inhaltlichen Heads mit 0,66 / 0,67 / 0,69. Die Neuronen feuern mehr bei q, x und m, weniger
    bei w, f, o, u, y und e. Das spiegelt die Identität der Tokens; zum Anstieg der Lücke mit
    Surprisal trägt es nichts bei.

**Basen- und Aminosäurefolgen.** Diese Probe ist explorativ und hat keinen Einfluss auf das Urteil
(`python -m dauerfeuer.sequenzen`, von Codex gebaut, Commit `281fa3b`).
- *Methode.*
  - Die Testdokumente enthalten keine solchen Folgen. Die Probe sucht sie deshalb in den Test-
    und Validierungsdateien des Pile; die Dokumente der Auswertung sind ausgeschlossen.
  - Gemessen wird wie in der Entropie-Auswertung. Auf drei Testdokumenten stimmt die Messung
    genau mit ihr überein.
  - Verglichen werden Folge-Tokens mit den übrigen Tokens derselben Dokumente, nach S, H(t−1)
    und H(t) bereinigt, je Seed mit 2000 Ziehungen ganzer Dokumente.
- *Material.*
  - 100 Dokumente mit Basenfolgen: 7803 Folge-Tokens, alle aus der Testdatei.
  - 94 Dokumente mit Aminosäurefolgen: 6691 Folge-Tokens. 12 dieser Dokumente liegen in dem
    Bereich, auf dem die Arme trainiert wurden.
- *Feuern.*
  - Die dichten Query-Neuronen von A2 feuern auf Basenfolgen 2,9 / 3,3 / 3,4 Prozentpunkte mehr,
    auf Aminosäurefolgen 4,9 / 4,7 / 4,7. Alle Intervalle liegen über null.
  - Die dichten Key-Neuronen feuern ebenfalls mehr: bei Basen 1,1 / 2,4 / 2,8, bei Aminosäuren
    2,4 / 3,0 / 3,0 Prozentpunkte.
- *KA-Lücke.* Sie zeigt kein einheitliches Bild.
  - Bei Basenfolgen wechselt das Vorzeichen zwischen den Seeds, über alle Heads +0,016 / −0,007
    / −0,003.
  - Bei Aminosäurefolgen ist sie über alle Heads größer, A2 dort also besser: um 0,022 / 0,022 /
    0,010. Das dritte Intervall schließt null ein.
  - In den inhaltlichen Heads lässt sich bei beiden Arten kein Unterschied von null trennen.
  - Das Muster aus der semantischen Probe, nach dem A2 bei mehr dichtem Feuern schlechter ist,
    gilt hier nicht.
- *Kyte-Doolittle.* Die Gewichte der 20 Aminosäure-Buchstaben für das dichte Feuern hängen
  schwach negativ mit der Skala zusammen: ρ = −0,14 [−0,42; 0,07] / −0,24 [−0,48; −0,05] /
  −0,46 [−0,56; −0,16].
  - Wasserliebende Buchstaben wie Q, S, P und N heben das Feuern, aber auch wasserabweisende wie
    M, F und V.
  - Die Gewichte einzelner Buchstaben haben breite Intervalle, und die Seeds unterscheiden sich.
    Einen Hydrophobie-Detektor zeigt das nicht.
- *Lesart.* Die dichten Neuronen reagieren deutlich auf Buchstabencodes. Was das Abschneiden der
  dichten Neuronen kostet, hängt davon nicht einheitlich ab.

**Nicht gelaufen:** die zweite Stufe (`docs/stufe2_plan.md`).
