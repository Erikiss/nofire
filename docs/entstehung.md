# Woher kommt das Dauerfeuer?

**Explorative Untersuchung zum Auftrag vom 29.12.2026.** Das [Studienurteil](befund.md)
bleibt „nicht entscheidbar“. Die Frage ist, ob das Dauerfeuer für jeden Token neu aus
früheren Tokens aufgebaut werden muss. Wenn es schon vor dem ersten messbaren Kopierkopf
auftritt, spricht das gegen eine notwendige Rolle dieser Köpfe.

## Der Sprung zwischen 512 und 1 000

Am letzten Stand ohne erkannten Kopierkopf schätzt die Token-Tabelle den fremden
Anteil an der nativen Query- und Key-Abbildung auf **0,282**. Am nächsten Stand sind
es **0,773**. Der höchste Kopierscore steigt von 0,0043 auf 0,9135.
Im selben Intervall überschreiten erstmals 13 Heads die Kopierschwelle
und das Gewicht auf Position 0 steigt von 0,30 auf 3,30 %. Auf diesem Raster sind
die Anstiege gleichzeitig. Welcher davon früher einsetzte, lässt sich nicht erkennen.

**Schritt 512 eignet sich für die Gegenprobe.** Die KL zur gleichmäßigen Attention
liegt dort mit 0,4395 Nat über der Grenze von 0,3961 Nat. Der Lauf mit A2 kann daher
zeigen, ob das Dauerfeuer an diesem Stand schon vorhanden ist. Bis dahin bleiben
V13 und V14 offen.

**Der zusätzliche Kopftest fällt an beiden Messpunkten gleich aus.** An der
nativen Q/K-Abbildung wirkt die Mittelung der Vorgänger-Köpfe stärker als die
der Kopierköpfe. Der Abstand beträgt bei Schritt 1 000 rund 40 Prozentpunkte,
am Endmodell noch 8,5. [V15](#was-v15-prüft) trifft damit in der nativen
Vorschau zu. Ob das auch für das Dauerfeuer von A2 gilt, prüft der GPU-Lauf.

![Die vierzehn Checkpoints auf gemeinsamer Achse mit Kopierscore, Senke, statischem Anteil, KL, fünf Eingriffen, Ausgabeentropie und vier Konten](entstehung.png)

Die farbige Spalte markiert die Lücke von 512 bis 1 000. Die Abstände im Bild sind
Messintervalle und unterschiedlich lang im Training. Das Band zeigt das punktweise
95-%-Intervall der Tabelle. Dreiecke über 100 % markieren Schäden oberhalb der
Eichkurve. Bei 1 000 und 2 000 passiert das sowohl bei reiner Selbstsicht als auch
bei Sicht auf Position 0 und sich selbst. Das lässt sich nicht als Nachweis
vollständig fremder Herkunft lesen. Bei Schritt 16 liegt der Tabellenwert bei nur
0,085, während die Selbstsicht bereits die Eichkurve überschreitet.

| Schritt | Köpfe insgesamt | Davon vor Schicht 10 | Senke | Mittel × Mittel | Fremder Anteil der Tabelle mit 95-%-Intervall |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0,35 % | 3,56 % | 0,094 [0,090–0,099] |
| 512 | 0 | 0 | 0,30 % | 0,34 % | 0,282 [0,269–0,297] |
| 1 000 | 13 | 8 | 3,30 % | 4,50 % | 0,773 [0,755–0,790] |
| 2 000 | 12 | 7 | 10,62 % | 8,69 % | 0,884 [0,867–0,900] |
| 143 000 | 32 | 6 | 33,09 % | 35,49 % | 0,9554 [0,9315–0,9767] |

**Ein früher Ausschlag warnt vor einer Datierung am Stellvertreter.** Bei Schritt
16 erreicht der Mittelwertblock einen Anteil von 21,4 %. Bei Schritt 256 sind es
nur noch 0,04 %. An beiden Ständen ist die Attention fast gleichmäßig. Bei Schritt
16 beträgt die KL zur Gleichverteilung nur 0,026 Nat.
Erst bei Schritt 512 überschreitet sie das Zehntel des Endwerts. Die Senke bleibt
bis 512 unter 0,4 %. Auch nach dem Anstieg bei 1 000 wächst sie weiter und erreicht
erst am Endmodell rund ein Drittel.

**Was weiß die erste Position?** Am Endmodell ist das Sperren von Position 0 in den
ersten zehn Schichten mit einem Anteil von 0,116 [0,104–0,129] verbunden. Beschränkt
man die Sicht auf diese Position und das Token selbst, ergibt sich 0,828
[0,799–0,859], bei reiner Selbstsicht 0,781 [0,770–0,791]. Die erste Position
allein kann den übrigen Kontext in dieser Vorschau also kaum ersetzen. Die Tabelle
greift nur bei 60,45 % der Tokens ein und hat eine eigene Eichkurve. Ihre 0,955
sind kein Beleg dafür, dass eine Tabelle fast die gesamte Varianz jedes Tokens
verfehlt. Die Unterschiede zwischen Tabelle und Masken lassen sich auch nicht
als Beiträge einzelner Pfade addieren.

**Täuscht die Senke den hohen Wert vor?** (Nachtrag von Claude, 30.12.2026.) Tabelle und
Eichkurve ersetzen auch Position 0, und dort hängt am Endmodell ein Drittel des Gewichts.
Ist das erste Token eines Dokuments zu selten für die Tabelle, bleibt Position 0 dagegen
normal. Solche Dokumente sind am Verhältnis der Schäden `eligible_11` und `full_11` zu
erkennen: Am Endmodell gibt es zwischen 0,917 und 1,044 keinen Wert, 22 Dokumente liegen
darunter und 42 darüber. Die Zuordnung ist aus den Schäden erschlossen, nicht aus den
Tokens. In den 22 Dokumenten ist der Schaden der Tabelle kleiner (3,75 gegen 5,65 Nat),
der fremde Anteil aber fast gleich, 0,950 [0,939–0,958] gegen 0,957 [0,926–0,985]. Bei
Schritt 1 000 sind es 0,734 gegen 0,791, bei 512 0,276 gegen 0,285. Der Sprung und der
hohe Endwert hängen also nicht an der Senke. Anders bei den vier Sichtbedingungen: Sie
lassen Position 0 unberührt, ihre Eichkurve nicht. Am Endmodell lesen sich mittlere
Anteile dadurch zu niedrig, etwa 0,42 statt 0,50. An der Schwelle 0,1 von V14 beträgt
der Unterschied weniger als 0,01.

Die [vollständige Reihe](../checks/entstehung/cpu.json) enthält alle Punktwerte,
Intervalle und Grenzen der Eichung. Die Ausgabeentropie sinkt von 10,63 auf 2,05
Nat. Die mittlere Masse auf der tatsächlichen ID wächst bis auf 46,85 %, die
anderen Präfixe erhalten am Ende 1,08 %, die Zwillinge 0,027 % und der Rest 52,04 %.

## Was V13 und V14 entscheidet

Die ersten beiden Einträge im [Laufbuch](../checks/entstehung/ledger.jsonl) stehen seit
Commit `01dac02` fest. Der Zeitteil bezieht sich auf den letzten Checkpoint ohne
Kopierkopf vor dem ersten mit Kopierkopf. Für diesen Teil entscheidet E1 aus
[Abschnitt 5 der Präregistrierung](praeregistrierung.md). Am Endmodell entscheidet
ausschließlich der geeichte Schaden an der Attention (KA) von A2 in Schicht 10.

| Vorhersage | Am letzten Stand ohne Kopierkopf | Am Endmodell in jedem der drei Seeds |
|---|---|---|
| V13, Erik in Claudes Formulierung | E1 widerlegt | Fremder Anteil der Token-Tabelle über 0,5 |
| V14, Claude | E1 erfüllt | Fremder Anteil nach Abschalten der Kopierköpfe unter 0,1 |

Am Endmodell können beide Vorhersagen zutreffen. Dann würde ein Teil des Signals aus
dem Kontext stammen, den die erkannten Köpfe allein nicht erklären. Ein kleiner Effekt
einer Ablation schließt redundante Wege nicht aus. Ohne erkannten Kopf in Schicht 0 bis 9
ist dieser Teil von V14 nicht prüfbar.

**Wann ist ein Checkpoint brauchbar?** Auf allen Query-Positionen und Heads der Schicht
10 berechnen wir die mittlere KL des nativen Musters gegen die Gleichverteilung über
die jeweils sichtbaren Keys. Unter einem Zehntel des Endwerts entfällt der Trainingslauf.
Schritt 0 bleibt als Gegenprobe. Sobald A2 dort auch nur ein dichtes Neuron bildet,
könnte das Ersatzverfahren selbst die Dichte erzeugen. Dann bleibt der Zeitteil offen.
Das gilt auch bei einer Lücke in der Auswertbarkeit des Entstehungsfensters oder
unklarem E1. E1 wertet den Kreditanteil an starken Links sowie den Schaden beim
Entfernen aus. Fehlt positive Kreditmasse, ist der Anteil undefiniert. Weg (b) kann
das Dauerfeuer über einen belegten Schaden über 10 % der intakten A2-KL zeigen.

## Was die CPU misst

Pythia-410M sieht die ersten 1 024 Tokens derselben 64 Dokumente wie im
[Gegenereignis](gegenereignis.md). Das Vergleichskorpus für die Tabelle besteht aus
den Dokumenten 64 bis 199, ebenfalls nur Fenster 0. Die mittlere Entropie in Nat
bezieht sich auf alle 1 024 Ausgabeverteilungen. Für die vier Konten sind pro Dokument
1 023 Folgetokens bekannt. Jedes bekommt die Wahrscheinlichkeit aus der vorherigen
Zeile. **c** ist die tatsächliche ID, **p** die Summe über andere IDs, deren Bytes
die Fortsetzung beginnen, **z** die Masse der noch nicht gebuchten Zwillinge mit oder
ohne führendes Leerzeichen und **a** die verbleibende Masse einschließlich ungenutzter
Ausgabeklassen. Das übernimmt [gegenereignis_tokens](../dauerfeuer/gegenereignis_tokens.py).

**Kopierköpfe.** Nach [Olsson u. a. (2022), S. 6 und 59](https://arxiv.org/pdf/2209.11895)
gehören zum Kopieren sowohl das passende Aufmerksamkeitsmuster als auch die Anhebung
des passenden Logits. Hier messen wir nur das Muster. Zehn Folgen mit je 256
verschiedenen zufälligen Token-IDs werden einmal wiederholt. Beim zweiten A in
A B … A messen wir das Gewicht auf das frühere B. Für Länge L sind das die Queries
i = L bis 2L−2 und die Keys i−L+1. Über diese Positionen und Folgen mitteln wir je
Head in allen 24 Schichten. Ab 0,1 zählt er in diesem Bericht als Kopierkopf.
„Ohne Kopierkopf“ bezeichnet also die Grenze des Tests. Andere Formen des Kopierens
oder schwächere Heads bleiben möglich.

**Wie viel macht ein Starttoken aus?** Olsson u. a. berichten in Fußnote 31,
dass manche Köpfe ohne Starttoken ungewöhnlich niedrige Scores erreichen.
In einer [nachträglichen Kontrolle](../checks/entstehung/bos.json) haben wir
den identischen Folgen ein einziges Starttoken vorangestellt. Bei Schritt 512
bleibt der Höchstwert bei 0,0043, bei 1 000 zählen dieselben 13 Köpfe.
Am Endmodell überschreitet zusätzlich Kopf 6 in Schicht 9 die Grenze
(0,0991 → 0,1163). Die GPU-Auswertung berichtet deshalb auch den Eingriff
mit sieben Köpfen. Für V14 zählen die sechs aus der Hauptmessung.

[Tigges u. a. (2024), § 3.2, Abb. 2 und Anhang D](https://arxiv.org/pdf/2407.10827v2)
beschreiben diese Diagonale und finden für die meisten Modelle einen Anstieg kurz nach
zwei Milliarden Trainingstokens. Ihre Zeitkurve aggregiert die Scores von Köpfen im
Schaltkreis für den Größenvergleich. [Queipo-de-Llano u. a. (2025), Abb. 2 und
Anhang B.1](https://arxiv.org/pdf/2510.06477v1) sehen bei Pythia-410M eine Senke
um Schritt 1 000. Sie springen von Schritt 1 direkt zu 1 000 und messen an einem
GSM8K-Prompt den Anteil der Heads mit mindestens 30 % Gewicht auf dem Starttoken.
Beide Arbeiten liefern eine zeitliche Orientierung.

**Senke und Stellvertreter.** [characterize_model](../dauerfeuer/characterize.py)
läuft mit `layers=[10]`. Die Senke ist das mittlere Gewicht auf Position 0 für Queries
ab 32. Dort steht das erste Dokumenttoken. Für den Stellvertreter aus Abschnitt 9
setzen wir auf beiden Seiten vor der Rotation die mittleren nativen Vektoren ein.
Nach Zentrierung je Query über Keys ab 1 teilen wir die Kovarianz dieses Logitblocks
mit dem vollen Logit durch dessen Varianz. Wir mitteln `static_share_mm` über Heads.
Die Dateien enthalten auch die beiden gemischten Terme und den Rest. Ein solcher
Kovarianzanteil kann negativ sein. Er misst keine ReLU-Feuerrate.

## Was V15 prüft

**V15, Claude.** Bei Schritt 1 000 und bei Schritt 143 000 ist der fremde
Anteil nach Mittelung der Vorgänger-Köpfe größer als nach Mittelung der
Kopierköpfe. Vor der Messung wurde die Vorhersage in Commit `7ada973`
an das Laufbuch angehängt. Entscheidend ist die native KA für Query und Key
zusammen auf denselben 64 Dokumenten wie in der Zeitreihe.

Für jedes Bootstrap-Muster eichen wir beide Schäden auf denselben gezogenen
Dokumenten und bilden dann die Differenz **Vorgänger minus Kopierköpfe**.
An beiden Schritten muss das ganze 95-%-Intervall über null liegen. Liegt
es an einem Schritt vollständig darunter, ist V15 widerlegt. Berührt es die
Null oder schließt sie ein, bleibt der betreffende Vergleich offen.
Die einzelnen Seiten und die A2-Messungen ergänzen diesen Vergleich beschreibend.

**Ergebnis der nativen Messung.** V15 ist an beiden Checkpoints bestätigt.
Die Spalten für beide Kopfgruppen zeigen den fremden Anteil in Prozent, die
letzte Spalte die gepaarte Differenz in Prozentpunkten. Die Klammern geben
jeweils das 95-%-Intervall über Dokumente an. Gerechnet wurde mit den
ungerundeten Werten.

| Schritt | Eingriff auf | Kopierköpfe | Vorgänger-Köpfe | Differenz |
|---|---|---:|---:|---:|
| 1 000 | Q und K | 1,33 [1,23–1,44] | 40,87 [38,89–43,04] | 39,54 [37,60–41,61] |
| 1 000 | nur Q | 2,68 [2,47–2,91] | 32,51 [31,50–33,50] | 29,82 [28,94–30,71] |
| 1 000 | nur K | 0,57 [0,53–0,62] | 42,99 [40,57–45,55] | 42,42 [40,04–44,94] |
| 143 000 | Q und K | 3,80 [3,25–4,43] | 12,33 [11,49–13,22] | 8,53 [7,96–9,13] |
| 143 000 | nur Q | 13,44 [11,64–15,34] | 27,35 [25,69–29,22] | 13,90 [11,01–16,97] |
| 143 000 | nur K | 1,20 [1,04–1,38] | 7,70 [6,91–8,52] | 6,50 [5,85–7,18] |

Bei 1 000 ist der Abstand auf der Key-Seite am größten. Am Endmodell ist er
auf der Query-Seite größer. Der gemeinsame Anteil lässt sich aus den
Einzelanteilen nicht durch Addition gewinnen. Die beiden Vektoren gehen als
Skalarprodukt in die Logits ein, und jede der drei Messungen hat ihre eigene
Eichkurve. Alle sechs mittleren Eichkurven steigen streng an. Keine der
gepaarten Bootstrap-Ziehungen liegt außerhalb der Eichung.

**Was bewirken ebenso viele andere Heads aus denselben Schichten?** Bei
Schritt 1 000 liegt der Median der zehn Kontrollen für beide Seiten zusammen
bei 0,15 % für die Kopierköpfe und 1,02 % für die Vorgänger-Köpfe. Beide
Zielgruppen liegen über allen ihren jeweiligen Kontrollen. Am Endmodell
liegt die Vorgängergruppe mit 12,33 % ebenfalls über allen zehn Kontrollen
(Median 1,70 %, Maximum 2,77 %). Bei den Kopierköpfen übertreffen drei der
zehn Kontrollen den Wert von 3,80 % (Median 2,83 %, Maximum 13,98 %).
Die beiden Gruppen unterscheiden sich somit auch darin, wie ungewöhnlich
ihr Effekt im Vergleich zu anderen Köpfen derselben Schichten ist. Die
[Messwerte und alle Kontrollziehungen](../checks/entstehung/heads.json)
enthalten die Einzelwerte für jede Seite.

## Welche Köpfe werden gemittelt?

Der fünfte Fall mittelt die Kopierköpfe, der sechste die Vorgänger-Köpfe.
[Olsson u. a. (2022), S. 26–27 und 59](https://arxiv.org/pdf/2209.11895)
beschreiben einen einfachen Mechanismus. Ein früher Kopf liest an B das
vorangehende A und schreibt Information über A in den Residualstrom bei B.
Ein späterer Kopierkopf kann diese Information für seinen Key bei B verwenden.
Wenn A erneut auftritt, kann er dadurch das frühere B finden. Die Autoren
beschreiben auch andere Mechanismen.

Für die Vorgänger-Köpfe messen wir je Head das mittlere Gewicht von Query
t auf Key t−1 für alle t von 1 bis 511 in denselben zehn Zufallsfolgen.
Olsson u. a. verwenden für dieses Maß Text aus der Trainingsverteilung.
Wir schließen alle erkannten Kopierköpfe aus und wählen in den Schichten 0
bis 9 gemeinsam die höchsten Werte. Ihre Zahl entspricht der Zahl der
Kopierköpfe in diesen Schichten. Gibt es dort keinen, wählen wir vier und
der Vergleich entfällt. Bei 0 und 512 gilt diese Ausnahme. Bei Schritt 0
hat selbst der Erstplatzierte nur 1,25 % Vorgängergewicht. Eine Rangliste
allein belegt daher keine spezialisierte Funktion.

**Alle Kopierköpfe der beiden Messpunkte.** In jedem Paar steht die Schicht
vor dem Schrägstrich und der Head danach. Beide beginnen bei 0. Für die
Eingabe von Schicht 10 zählt nur die mittlere Spalte.

| Schritt | Vor Schicht 10, im Eingriff | Ab Schicht 10, nur erfasst |
|---|---|---|
| 1 000 | 7/1, 7/7, 8/3, 8/6, 8/7, 8/9, 9/0, 9/6 | 10/0, 10/3, 10/9, 11/1, 11/14 |
| 143 000 | 6/3, 7/1, 8/6, 8/7, 8/9, 9/0 | 10/0, 10/3, 10/4, 10/9, 11/1, 11/2, 11/6, 11/14, 12/0, 14/0, 15/5, 15/8, 16/1, 16/3, 16/4, 16/5, 16/7, 17/9, 17/10, 18/0, 18/8, 18/12, 18/14, 19/4, 19/15, 20/7 |

**Ausgewählte Vorgänger-Köpfe** in absteigender Reihenfolge mit ihrem
mittleren Gewicht auf dem direkten Vorgänger.

| Schritt | Schicht/Head und Gewicht |
|---|---|
| [1 000](../checks/entstehung/previous_1000.json) | 5/2 (96,3 %), 4/9 (79,2 %), 5/9 (40,5 %), 3/1 (39,3 %), 5/8 (32,7 %), 4/0 (27,5 %), 5/5 (25,2 %), 5/12 (25,1 %) |
| [143 000](../checks/entstehung/previous_143000.json) | 5/2 (93,3 %), 9/5 (73,9 %), 3/1 (65,3 %), 4/9 (64,1 %), 5/9 (55,7 %), 7/2 (52,2 %) |

Bei 1 000 liegen alle ausgewählten Vorgänger-Köpfe vor allen Kopierköpfen.
Am Ende liegt einer davon in Schicht 9. Er kann die Eingabe von Schicht 10
verändern, aber keinem der sechs gemittelten Kopierköpfe mehr zuarbeiten.
Auch die früheren Köpfe können Schicht 10 über andere Wege beeinflussen.
Die beiden Eingriffe prüfen deshalb die Wirkung der Gruppen. Ob ein bestimmter
Kopierkopf genau diese Vorgängerinformation verwendet, bleibt offen.

## Wie der Schaden einen Maßstab bekommt

An jeder Position bilden beide Seiten über alle Heads gemeinsam einen Vektor y vor
der Rotation. Auf der CPU ist das die native Q/K-Abbildung von Schicht 10. Auf der
GPU ist es allein der decodierte Beitrag der dichten A2-Neuronen mit Feuerrate
mindestens 20 % in Fenster 0. Die native Abbildung dient als Vorschau, weil der dichte
Block am Endmodell laut [Befund](befund.md) rund 98 % der Logitkovarianz trägt.
Über die Frühphase sagt dieser Anteil noch nichts.

Für jedes Dokument ist S die KL von nativ zum Ersatz nach dem Eingriff abzüglich
derselben KL bei intaktem Ersatz. Auf der CPU entfällt der zweite Term, da die
Referenz selbst nativ ist. KA mittelt über alle Heads und Query-Positionen.
KN mittelt über die Ausgabeverteilungen aller Positionen und läuft nur auf der GPU mit,
dort für sieben Fälle ([Kürzung](entstehung_rueckgabe.md#kürzung-vor-dem-gpu-lauf)).

Mit dem Mittel μ aus der getrennten Stichprobe und einem gemeinsamen Spender y′
von einer zufälligen Position eines anderen Auswertungsdokuments setzen wir ein

$$
\mu + (1-f)(y-\mu) + \sqrt{f(1-f)}\,(y'-\mu).
$$

Die Messpunkte sind 0, 0,05, 0,1 und dann alle Zehntel bis 1. Für eine unabhängige
Kopie mit gleicher Varianz beträgt die mittlere quadratische Änderung den Anteil f
der ursprünglichen Varianz. Der KL-Schaden kann sich dabei nichtlinear verhalten.
Deshalb lesen wir f an der gemessenen Kurve durch lineare Interpolation ab.

- **Token-Tabelle.** Der Mittelwert über andere Vorkommen derselben ID ist der beste
  konstante Schätzer je ID bei quadratischem Fehler in der Vergleichsstichprobe.
  Unter 20 Vorkommen bleibt y erhalten, auch an jedem Punkt der zugehörigen Eichkurve.
  Die Tabelle soll dem Token möglichst viel eigenes Wissen zugestehen. Endliche
  Stichproben, Unterschiede zwischen den Korpora und Positionseffekte können den
  Rest erhöhen. Der geeichte Anteil ist eine Schätzung unter diesen Annahmen.
- **Veränderter Zustand.** In allen Heads von Schicht 0 bis 9 sperren wir Verbindungen
  mit −∞ vor dem Softmax wie bei [Geva u. a. (2023), Gl. 5 und 7](https://arxiv.org/pdf/2304.14767v3).
  Sichtbar bleiben alle kausalen Keys, alle außer Position 0, nur Position 0 und die
  eigene Stelle oder nur die eigene Stelle. Query 0 sieht stets sich selbst. Alle
  Tokens gehen in diese Eingriffe und die zweite Eichkurve ein.
- **Köpfe.** Wir ersetzen in getrennten Durchgängen die Wertmischungen der
  Kopierköpfe oder der Vorgänger-Köpfe vor der Ausgangsprojektion durch ihre
  jeweiligen Mittelwerte. In jeder betroffenen Schicht ziehen wir genauso viele
  andere Heads unter Ausschluss beider Zielgruppen. Auf der CPU gibt es je
  zehn Ziehungen, auf der GPU je zwanzig. Für die getrennte Messung tauschen
  wir nur Q oder nur K aus und eichen den Schaden auf derselben Seite. Die
  Gegenseite bleibt intakt. Bei A2 lesen nur die dichten Neuronen den veränderten
  Zustand. Die übrigen Q/K-Beiträge,
  die Values, der parallele MLP und der Residualstrom bleiben bis zum Austausch normal.
  Danach läuft das Netz mit dem neuen Attention-Ausgang weiter. Jede zusätzliche
  Störung zählt hier als fremd. Das erschwert eine Bestätigung von V14.

**Unsicherheit.** Wir ziehen 2 000-mal ganze Dokumente mit Zurücklegen, für alle Fälle
und Seeds gepaart. In jeder Ziehung interpolieren wir nach dem Mitteln der Schäden
und der Eichkurve erneut. Bei mehreren Lösungen reicht das Intervall vom 2,5-%-Quantil
der ersten bis zum 97,5-%-Quantil der letzten Lösung. Werte außerhalb der Kurve werden
als solche markiert und auf 0 oder 1 begrenzt. Fehlt ein positiver Endkontrast in einer
Ziehung, bleibt das Intervall offen. Nur ein vollständig auf der geforderten Seite
liegendes Intervall in jedem Seed bestätigt den Endmodellteil. Ein vollständig
entgegengesetztes Intervall in einem Seed widerlegt ihn. Sonst bleibt er offen.
Für V13 und V14 bleiben alle übrigen Fälle und KN beschreibend.

**Probe mit bekannter Antwort.** Der [ReLU-Test](../tests/test_entstehung_stats.py)
kombiniert lokale und unabhängige Kontextmerkmale mit bekannter Varianzaufteilung.
Bei rund 70 % aktiven Neuronen und einem Schaden von 3,77 Nat für den Mittelwert
liest der unkalibrierte Quotient 0,665 für die Hälfte. Die Eichung ergibt 0,500.
Über sechs Anteile bis 0,75 bleibt der Tabellenfehler unter 0,016. Für den veränderten
Zustand ergeben sich bei 0,05, 0,10 und 0,15 rund 0,049, 0,099 und 0,150. Eine
zusätzliche Verschiebung hebt das letzte Ergebnis auf 0,264.

## Wandert Masse zu Phantomen?

Die GPU bucht c, p, z und a für intaktes A2 sowie nach Ersatz des dichten Ausgangs
durch seinen Mittelwert, seinen koordinatenweisen Median und null. Verglichen wird
mit der Verteilung des intakten A2. Verliert c beispielsweise δ, entfiele bei
proportionaler Aufteilung auf p und z zusammen der Betrag δ · (p+z)/(1−c).
Wir berichten den tatsächlichen Zuwachs abzüglich dieses Betrags, auch einzeln für
p und z. Positive Werte bedeuten überproportionalen Zugewinn gegenüber diesem
Vergleich. Aus den Nettobeträgen lässt sich kein einzelner Wahrscheinlichkeitsfluss
rekonstruieren. Die Zahlen und Entscheidungen zu A2 folgen erst mit dem
[GPU-Lauf](entstehung_rueckgabe.md).
