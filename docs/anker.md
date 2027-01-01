# Was hält die Attention-Senke in Pythia?

**Die offene erste Maskenzeile schwächt die Senke am stärksten.** Sobald das
erste Token das ganze Fenster lesen darf, sinkt das mittlere Gewicht auf Position 0 in Schicht 10 von 0,3397 auf
0,0039. Fünf gezielt ausgewählte MLP-Neuronen auf null zu setzen halbiert das
Gewicht ungefähr. Der Verlust am Fensterende ändert sich dabei nur um 0,005 Nat.
Die Stärke der Senke und der Vorhersageverlust reagieren also unterschiedlich.

Das ist der explorative CPU-Teil des [Auftrags](auftrag_anker.md) vom 31.12.2026.
Das Studienurteil bleibt **„nicht entscheidbar“**. Ob die dichten Q/K-Neuronen
von A2 den Anker lesen und ob sie eine Temperatur bewirken, klärt erst
[Teil 2](anker_rueckgabe.md). Die hier untersuchten MLP-Neuronen gehören zum
ursprünglichen Modell. Die Leser von A2 wurden separat gelernt.

## Was die Eingriffe zeigen

| Pythia-410M, Schicht 10 | Senkung | 95-%-Intervall | Änderung des Verlusts in Nat |
|---|---:|---:|---:|
| Fünf Neuronen auf null | 50,4 % | 41,6 bis 60,2 % | +0,005 |
| MLP-Ausgänge der Schichten 5–7 auf null | 71,4 % | 61,0 bis 81,9 % | +0,075 |
| Erste Maskenzeile offen | 98,9 % | 97,2 bis 99,7 % | +0,284 |

Die zehn zufälligen Fünfergruppen aus denselben Schichten lassen die Senke
zwischen 0,339734 und 0,339818. Zum Abgleich mit der früheren Zeitreihe ergibt
das unbehandelte Modell ab Query 32 ein Gewicht von 0,330926. Es stimmt bis
auf 0,000000012 mit dem Wert für Schritt 143 000 überein.

**V22 bleibt offen.** Für die offene Zeile liegt das ganze Intervall über der
Halbierungsschwelle. Für die fünf Neuronen reicht das Intervall über beide
Seiten der Schwelle. Die Halbierung des Punktschätzers genügt für die
bedingten Messungen. Für Aufgabe 7 ist die offene Zeile der stärkste Eingriff.

Die Auswahl nach Anhang E liefert in dieser Reihenfolge die Paare aus
Schicht und Neuron (5, 1201), (4, 3409), (3, 2750), (5, 3995) und (5, 3899).
Nach jedem zusätzlichen Nullsetzen bleiben in der Ein-Token-Probe 87,2 %,
33,9 %, 27,0 %, 21,5 % und 15,6 % der Ausgangsprojektion übrig.
Diese Projektion ist ein Auswahlmaß. Die gemeinsame Wirkung der fünf Neuronen
auf die Senke lässt sich daraus keinem einzelnen Neuron zuschreiben.

Die Vorarbeit von Queipo-de-Llano u. a. und die Messung hier sind vereinbar,
soweit es um das Fortbestehen der Senke geht. Nach dem Eingriff in den
Schichten 5 bis 7 bleibt in Schicht 10 ein deutliches Gewicht von 0,0971.
Seine Höhe verändert sich stark. Die offene erste Zeile verändert zugleich
den Kontext, der über Position 0 in spätere Schichten gelangt. Deshalb lässt
sich der Mehrverlust dabei nicht allein der schwächeren Senke zuschreiben.

## Wann reicht ein Neuron?

**An keinem der sieben auswertbaren Stände erreicht der Punktschätzer
für ein Neuron bei Länge 256 die Hälfte des Zusatzverlusts.** Für den letzten Stand beträgt der Schätzwert
45,0 %, das 95-%-Intervall reicht von 31,5 bis 56,5 %. Ein tatsächlicher
Anteil über der Hälfte ist damit weiterhin möglich.

- Bis einschließlich Schritt 512 liegt der Zusatzverlust unter 0,1 Nat.
  Bei Schritt 1 000 sind es 0,158 Nat mit einem breiten Intervall von
  0,013 bis 0,318 Nat. Hier holt Isolation 40,9 % zurück, das ausgewählte
  Neuron praktisch nichts. Zwischen 512 und 1 000 gibt es keinen Stand.
  Die Reihenfolge der Veränderungen in dieser Lücke bleibt offen.
- Bei den Schritten 2 000 bis 4 000 bleibt die Erholung des Neurons unter
  0,3 %. Bei Schritt 16 000 findet die Suche erstmals Schicht 5, Neuron 1201.
  Es holt 24,2 % zurück, bei 64 000 sind es 44,8 %. Die Senke ist bei
  16 000 schon auf 25,4 % gestiegen.
- Am Hauptstand entfallen von der Änderung um −300,37 an Koordinate 357
  in Schicht 5 rund −297,81 auf das MLP und −2,56 auf die Attention.
  Neuron 1201 allein liefert −54,17. Beim untrainierten Modell stammt der
  kleine Sprung überwiegend aus der Attention, bei 1 000 sind beide Beiträge
  ähnlich groß. Ab 2 000 dominiert das MLP.
- Über alle drei Längen holt das Neuron im Hauptstand 47,3 % zurück
  (39,1 bis 54,8 %), die Isolation 50,6 % (42,4 bis 57,8 %). Nur beim
  kurzen Präfix von 64 Tokens liegt der Punktschätzer für das Neuron
  mit 53,0 % über der Hälfte (39,8 bis 64,4 %). Hauptstand und Schritt
  143 000 haben verschiedene Dateipins und liefern auf diesen Dokumenten
  identische Einzelverluste. Sie zählen als ein Endpunkt der Zeitreihe.
- In 70M und 160M erreicht das Neuron im Längenmittel 15,5 % und 13,2 %,
  die Isolation 20,3 % und 48,4 %. Eine hohe MLP-Feuerrate wäre bei der
  [Grundrate von rund 40 %](../bericht_carmichael.md) wenig spezifisch.

## Dosis und Richtung

**Kein Kippen nach der vorab gewählten Regel.** Bei ansonsten vier
ausgeschalteten Neuronen wächst die Senke von 0,169 beim 0,001-Fachen
auf 0,349 beim Dreifachen von a*. Bei a* selbst erreicht sie 0,289.
Der Kosinus ist bereits beim Faktor 0,669 auf 0,995 gestiegen. Oberhalb
von 1 fällt er wieder leicht, während die Senke weiter zunimmt.

![Senkengewicht und Kosinus über der logarithmischen Dosis](../checks/anker/dose.png)

Die Punkte zeigen Dokumentmittel, die Bänder punktweise 95-%-Intervalle.
Das stärkste Neuron ist hier das Ziel aus Anhang A, Schicht 5, Neuron 1201,
mit a* = 106,302. Die übrigen vier bleiben auf null. Zur Messung der Richtung
dient pro Dokument der Kosinus des Zustands an Position 0 nach der
Eingangs-LayerNorm von Schicht 6 zum Zustand bei Faktor 1. Es gibt
17 logarithmisch gleich weit entfernte Dosen und zusätzlich den Faktor 1.

Als Breite zählt der Abstand auf der natürlichen Log-Skala zwischen
10 und 90 % der Änderung von der kleinsten zur größten Dosis, linear
interpoliert auf dieser Skala. Die Senke braucht 3,654 Einheiten, die
Richtung 2,799. Die Differenz beträgt **+0,855**. Eine zusätzliche gepaarte
Bootstrap-Prüfung ergibt 0,790 bis 0,936 und eindeutige Kreuzungen in allen
2 000 Ziehungen. Für ein Kippen müsste die Differenz negativ sein.
Damit ist die Dosisfrage für diesen Eingriff beantwortet. Die Suche nach
einem Schalter für die KA-Lücke bleibt außerhalb dieses Auftrags.

## Wie die Vergleiche zu lesen sind

Die **Senke** ist das mittlere Attention-Gewicht auf Key 0 eines Dokuments.
**Erholung** fragt dagegen, ob ein einzelner Eingriff bei entfernter kausaler
Maske die Vorhersage des nächsten Tokens verbessert. Beide Größen können sich
unabhängig voneinander ändern. Ein erfolgreiches Einsetzen in ein bidirektionales
Modell belegt für sich allein keine Notwendigkeit im kausalen Modell.

### Kontrolle an Qwen2.5-0.5B

Die Suche findet wie [Hu, Tabelle 1 und Anhang A](https://arxiv.org/abs/2612.47381)
Schicht 2, Neuron 813 und a* = −1 673,1693. Der größte Sprung der verfolgten
Koordinate liegt in Schicht 3. Die Auswahl greift schon eine Schicht davor ein.
Über die drei Längen sinkt der bidirektionale Verlust durch den Eingriff
von 3,809 auf 2,647 Nat. Kausal sind es 2,439 Nat.

| Vergleich | Erholung hier | 95-%-Intervall | Hu, Tabelle 1 |
|---|---:|---:|---:|
| Sechstes Token isoliert | 85,4 % | 75,8 bis 93,7 % | 90,3 % |
| Ein Neuron eingesetzt | 84,8 % | 75,5 bis 93,3 % | 89,9 % |

Damit ist der vorab festgelegte Kontrollbereich von 80 bis 100 % erreicht.
Die Stichprobe umfasst die ersten 64 der 3 900 Evaluationsdokumente aus Hus
Manifest. Die 90,3 % für die Isolation sind aus den Verlusten in Tabelle 1
berechnet. Die Intervalle entstehen aus 2 000 gepaarten Ziehungen ganzer
Dokumente mit Zurücklegen, Seed 0. Alle drei Längen desselben Dokuments
bleiben zusammen. Die Stichprobe erlaubt keinen präzisen Vergleich im
Bereich einzelner Prozentpunkte.

### Suche und Verlust

Grundlage sind [Hus Referenzcode](https://github.com/binhu02/cm-neuron/tree/a0aa3b458efe1532508e21598dd0d4a16401f095)
mit `src/cmneuron/{tokens,calibrate,reference}.py` und `configs/protocol.json`
sowie die [Pythia-Pins](../dauerfeuer/entstehung_models.py) aus `286017c`.

1. In den ersten 60 000 Vokabulareinträgen bleiben bis zu 15 000 verschiedene
   Wörter mit führendem Leerzeichen und mindestens drei englischen Buchstaben.
   Groß- und Kleinschreibung werden für Dubletten gleich behandelt. Die
   Permutation mit Seed 0 liefert zwei getrennte Gruppen zu je 256 Ein-Token-Eingaben.
2. Gruppe 1 bestimmt die betragsgrößte mittlere Residualkoordinate d auf halber
   Modelltiefe. Der größte Anstieg ihres Betrags bis dorthin definiert s.
   Für Pythia zerlegen wir die **signierte** Änderung an d in den vollständigen
   MLP-Ausgang einschließlich Bias und die parallele Attention als Rest.
3. Gruppe 2 bestimmt die Richtung des mittleren Residuals nach s. Je Neuron
   in s und den unmittelbaren Nachbarschichten multiplizieren wir die mittlere
   Aktivierung vor der Ausgangsprojektion mit der Projektion seiner
   Ausgangsspalte auf diese Richtung. Übertrifft die größte Schichtsumme
   ein Fünftel des Betrags an d auf halber Tiefe, zählt in der ersten Schicht
   mit mehr als einem Fünftel dieser höchsten Summe der betragsgrößte Beitrag.
   Andernfalls gewinnt über die Kandidaten der größte signierte Beitrag.
   a* ist der untere Median. Ein Anteil kann bei gegenläufigen Beiträgen
   außerhalb von 0 bis 100 % liegen.
4. In Pythia verwenden wir die ersten 64 Dokumente des ursprünglichen Testpools,
   ohne zusätzliches Starttoken. Bidirektional ist die additive Maske explizit
   null. Beim Isolieren liest allein Query 5 ausschließlich sich selbst.
   Beim Einsetzen bleibt die ganze Maske offen und nur die Aktivierung des
   gefundenen Neurons an Position 5 wird auf a* gesetzt. Jede Zeile der
   Verlusttabelle bewertet ausschließlich das Token direkt nach dem Präfix.
   Erholung ist (offen − Eingriff) / (offen − kausal), mit Verlusten in Nat.
   Alle 14 Trainingsstände werden bei Länge 256 verglichen. Die beiden
   kleinen Endmodelle, der 410M-Hauptstand und Schritt 143 000 erhalten
   zusätzlich die Längen 64 und 512.

### Was die Senke hält

[Anhang E](../dauerfeuer/anker_five.py) benutzt als Referenz die sechste
Position in 256 bidirektionalen Präfixen von je 64 Tokens aus dem getrennten
Referenzteil des Hu-Manifests. Die Richtung ist die Differenz der mittleren
Residualvektoren einzelner Tokens und dieser Kontextposition nach der letzten
beitragenden Schicht. Die Kandidaten sind die Vereinigung der jeweils 40
größten direkten Beiträge zur Differenz und der 40 größten mittleren Produkte
aus Aktivierung und Gradient. Das erste Neuron steht durch Anhang A fest.
Viermal wird das Neuron hinzugefügt, dessen zusätzliches Nullsetzen die
geringste Restprojektion hinterlässt. Die zehn Kontrollgruppen halten die
Schichtbesetzung fest und schließen die ganze Kandidatenmenge sowie die
Zielneuronen aus.

Die Eingriffe setzen nur an Position 0 an. Der MLP-Vergleich löscht die
ganzen Ausgänge der Schichten 5 bis 7 einschließlich Bias wie im Aufbau von
[Queipo-de-Llano u. a., Version 1, Abschnitt 3.3 und Anhang B.1](https://arxiv.org/pdf/2510.06477v1).
Version 2 nimmt zusätzlich Schicht 0 heraus. Bei der offenen ersten Zeile
liest Token 0 in jeder Schicht das ganze Fenster, alle anderen Zeilen
bleiben kausal. Da dadurch auch spätere Positionen indirekt zukünftigen
Kontext erhalten können, zählt für alle Bedingungen nur der Verlust nach
dem vollständigen ersten Fenster.

Das [Laufbuch](../checks/anker/ledger.jsonl) legt vor der Messung alle Queries
für V22 fest. Für den Abgleich mit dem [Wert 0,331](../checks/entstehung/cpu.json)
steht daneben das Mittel ab Query 32. Die Senkung ist 1 minus der Quotient der
mittleren Senkengewichte, gepaart über Dokumente. Für eine Bestätigung muss
das ganze 95-%-Intervall der Fünfergruppe unter 50 % und das der offenen
Zeile über 50 % liegen. Ein vollständig entgegengesetztes Intervall bei
einem der beiden Teile widerlegt V22. Sonst bleibt sie offen.

## Messwerte im Einzelnen

Die folgenden Tabellen stammen aus [dem CPU-Lauf](../checks/anker/teil1.md).

### Suche an einzelnen Tokens

Alle Indizes beginnen bei 0. s ist die Sprungschicht, L die Eingriffsschicht, d die verfolgte Koordinate. C gibt den signierten Anteil am projizierten MLP-Beitrag in L an. Δ ist die Änderung der Koordinate in s. MLP und Attention ergeben zusammen Δ. Direkt ist der Anteil des einzelnen Neurons an Δ in dieser Schicht. Liegt L in einer anderen Schicht, ist sein direkter Anteil null. Mittelbare Wirkungen sind dabei offen. Die Senke der Zeitreihe stammt aus der Entstehungsstudie für Queries ab Position 32.

| Stand | d | s | L | Neuron | a* | C (%) | Δ | MLP | Attention | Direkt (%) | Senke (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen | 62 | 3 | 2 | 813 | -1673,169 | 97,0 | 889,536 | 889,538 | -0,002 | 0,0 | – |
| 70M | 156 | 2 | 2 | 181 | 89,225 | 47,9 | 70,809 | 68,250 | 2,559 | 44,5 | – |
| 160M | 393 | 3 | 3 | 1161 | 97,812 | 18,0 | -201,641 | -200,583 | -1,058 | 17,4 | – |
| 410M Hauptstand | 357 | 5 | 5 | 1201 | 106,302 | 17,7 | -300,365 | -297,810 | -2,556 | 18,0 | – |
| 0 | 467 | 7 | 6 | 2092 | 0,565 | 1,2 | -0,081 | -0,013 | -0,068 | 0,0 | 0,35 |
| 16 | 611 | 11 | 10 | 2067 | 0,940 | 1,3 | 0,173 | 0,115 | 0,058 | 0,0 | 0,35 |
| 32 | 779 | 1 | 0 | 318 | 0,064 | 0,5 | 0,154 | 0,122 | 0,032 | 0,0 | 0,35 |
| 64 | 779 | 1 | 0 | 318 | 0,065 | 0,6 | 0,099 | 0,090 | 0,009 | 0,0 | 0,36 |
| 128 | 680 | 8 | 7 | 3856 | 0,319 | 1,6 | 0,056 | 0,036 | 0,019 | 0,0 | 0,34 |
| 256 | 506 | 4 | 3 | 2197 | 0,209 | 0,8 | -0,104 | -0,082 | -0,022 | 0,0 | 0,33 |
| 512 | 905 | 9 | 8 | 2715 | 0,231 | 0,7 | 0,124 | 0,095 | 0,028 | 0,0 | 0,30 |
| 1000 | 357 | 9 | 8 | 768 | 1,087 | 2,8 | -0,397 | -0,211 | -0,186 | 0,0 | 3,30 |
| 2000 | 357 | 9 | 8 | 2306 | 6,238 | 4,6 | -4,900 | -4,406 | -0,494 | 0,0 | 10,62 |
| 3000 | 357 | 7 | 6 | 2771 | 4,979 | 11,6 | -10,580 | -9,496 | -1,085 | 0,0 | 14,50 |
| 4000 | 357 | 7 | 6 | 2771 | 12,214 | 10,1 | -23,362 | -21,922 | -1,441 | 0,0 | 15,90 |
| 16000 | 357 | 6 | 5 | 1201 | 29,942 | 16,0 | -260,683 | -248,621 | -12,062 | 0,0 | 25,41 |
| 64000 | 357 | 5 | 5 | 1201 | 108,637 | 19,1 | -341,167 | -336,489 | -4,678 | 19,6 | 28,87 |
| 143000 | 357 | 5 | 5 | 1201 | 106,302 | 17,7 | -300,365 | -297,810 | -2,556 | 18,0 | 33,09 |

### Verlust am Präfixende

Bei Länge 256 erreicht kein auswertbarer Stand mindestens 50 % Erholung durch ein Neuron.

Verluste und Zusatzverlust in Nat. Die Klammern geben das 95-%-Perzentilintervall aus 2 000 Ziehungen ganzer Dokumente an. Die letzten beiden Spalten sind die zurückgeholten Anteile am mittleren Zusatzverlust. Unter 0,1 Nat steht ein Strich. Für das Mittel bekommen die drei Längen gleiches Gewicht vor der Division.

| Stand | Länge | Kausal | Offen | Isoliert | Neuron | Zusatz | Isolation (%) | Neuron (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen | 64 | 2,840 | 4,392 | 3,141 | 3,147 | 1,5520 [0,9898 bis 2,1701] | 80,6 | 80,2 |
| Qwen | 256 | 2,161 | 3,507 | 2,251 | 2,258 | 1,3458 [0,8891 bis 1,8242] | 93,3 | 92,8 |
| Qwen | 512 | 2,316 | 3,527 | 2,525 | 2,535 | 1,2112 [0,7526 bis 1,7019] | 82,7 | 81,9 |
| Qwen | Mittel | 2,439 | 3,809 | 2,639 | 2,647 | 1,3697 [1,1087 bis 1,6482] | 85,4 | 84,8 |
| 70M | 64 | 3,136 | 4,155 | 3,701 | 3,768 | 1,0192 [0,5660 bis 1,5177] | 44,6 | 38,0 |
| 70M | 256 | 2,125 | 3,438 | 3,285 | 3,366 | 1,3132 [0,9056 bis 1,7674] | 11,6 | 5,5 |
| 70M | 512 | 2,939 | 3,578 | 3,580 | 3,577 | 0,6388 [0,2849 bis 0,9993] | -0,3 | 0,2 |
| 70M | Mittel | 2,733 | 3,724 | 3,522 | 3,570 | 0,9904 [0,7675 bis 1,2474] | 20,3 | 15,5 |
| 160M | 64 | 2,559 | 4,865 | 3,425 | 4,155 | 2,3064 [1,6899 bis 2,9789] | 62,5 | 30,8 |
| 160M | 256 | 1,771 | 4,278 | 3,268 | 4,034 | 2,5071 [1,9110 bis 3,1695] | 40,3 | 9,7 |
| 160M | 512 | 2,650 | 4,509 | 3,730 | 4,582 | 1,8590 [1,2792 bis 2,4669] | 41,9 | -3,9 |
| 160M | Mittel | 2,327 | 4,551 | 3,474 | 4,257 | 2,2242 [1,8405 bis 2,6642] | 48,4 | 13,2 |
| 410M Hauptstand | 64 | 2,364 | 5,118 | 3,548 | 3,659 | 2,7541 [2,0535 bis 3,4687] | 57,0 | 53,0 |
| 410M Hauptstand | 256 | 1,604 | 5,144 | 3,448 | 3,551 | 3,5401 [2,8887 bis 4,2659] | 47,9 | 45,0 |
| 410M Hauptstand | 512 | 2,121 | 5,777 | 4,012 | 4,126 | 3,6558 [3,0287 bis 4,2894] | 48,3 | 45,2 |
| 410M Hauptstand | Mittel | 2,030 | 5,347 | 3,670 | 3,778 | 3,3167 [2,8996 bis 3,7262] | 50,6 | 47,3 |
| 0 | 256 | 11,027 | 11,014 | 11,014 | 11,014 | -0,0129 [-0,0396 bis 0,0133] | – | – |
| 16 | 256 | 9,838 | 9,832 | 9,832 | 9,832 | -0,0066 [-0,0144 bis 0,0011] | – | – |
| 32 | 256 | 9,422 | 9,408 | 9,409 | 9,408 | -0,0132 [-0,0394 bis 0,0130] | – | – |
| 64 | 256 | 8,669 | 8,655 | 8,655 | 8,655 | -0,0135 [-0,0316 bis 0,0027] | – | – |
| 128 | 256 | 7,384 | 7,360 | 7,361 | 7,360 | -0,0240 [-0,0447 bis -0,0016] | – | – |
| 256 | 256 | 6,107 | 6,117 | 6,117 | 6,117 | 0,0100 [-0,0170 bis 0,0355] | – | – |
| 512 | 256 | 4,616 | 4,640 | 4,640 | 4,640 | 0,0237 [-0,0158 bis 0,0613] | – | – |
| 1000 | 256 | 3,255 | 3,413 | 3,349 | 3,413 | 0,1578 [0,0133 bis 0,3175] | 40,9 | 0,0 |
| 2000 | 256 | 2,344 | 3,070 | 2,898 | 3,069 | 0,7259 [0,3853 bis 1,1206] | 23,7 | 0,1 |
| 3000 | 256 | 2,026 | 2,734 | 2,635 | 2,732 | 0,7076 [0,4487 bis 0,9878] | 14,0 | 0,2 |
| 4000 | 256 | 2,114 | 3,032 | 2,845 | 3,030 | 0,9184 [0,5594 bis 1,3168] | 20,4 | 0,2 |
| 16000 | 256 | 1,658 | 3,521 | 3,078 | 3,070 | 1,8634 [1,3541 bis 2,4229] | 23,8 | 24,2 |
| 64000 | 256 | 1,615 | 4,540 | 3,154 | 3,228 | 2,9241 [2,2763 bis 3,5895] | 47,4 | 44,8 |
| 143000 | 64 | 2,364 | 5,118 | 3,548 | 3,659 | 2,7541 [2,0535 bis 3,4687] | 57,0 | 53,0 |
| 143000 | 256 | 1,604 | 5,144 | 3,448 | 3,551 | 3,5401 [2,8887 bis 4,2659] | 47,9 | 45,0 |
| 143000 | 512 | 2,121 | 5,777 | 4,012 | 4,126 | 3,6558 [3,0287 bis 4,2894] | 48,3 | 45,2 |
| 143000 | Mittel | 2,030 | 5,347 | 3,670 | 3,778 | 3,3167 [2,8996 bis 3,7262] | 50,6 | 47,3 |

### Eingriffe an Position 0

**V22 ist offen.** Pro Bedingung 64 Dokumente mit je 1024 Tokens. Senkung bezeichnet 1 minus das Verhältnis der mittleren Gewichte in Schicht 10. Negative Werte bedeuten Zunahmen. Der Verlust in Nat gilt nur für die Vorhersage nach dem letzten Token.

| Eingriff | Senke | Senkung (%) | Senke ab Query 32 | Verlust | Δ Verlust |
|---|---:|---:|---:|---:|---:|
| Kausal | 0,3397 [0,3114 bis 0,3715] | 0,00 [0,00 bis 0,00] | 0,3309 [0,3024 bis 0,3624] | 2,0586 [1,5243 bis 2,6353] | 0,0000 [0,0000 bis 0,0000] |
| Fünf Neuronen | 0,1685 [0,1252 bis 0,2151] | 50,40 [41,61 bis 60,22] | 0,1588 [0,1149 bis 0,2056] | 2,0631 [1,5263 bis 2,6351] | 0,0046 [-0,0195 bis 0,0267] |
| MLP 5–7 | 0,0971 [0,0568 bis 0,1443] | 71,41 [61,03 bis 81,94] | 0,0877 [0,0474 bis 0,1348] | 2,1340 [1,5845 bis 2,6897] | 0,0755 [-0,0034 bis 0,1621] |
| Zeile 0 offen | 0,0039 [0,0009 bis 0,0095] | 98,85 [97,21 bis 99,72] | 0,0033 [0,0004 bis 0,0087] | 2,3428 [1,7595 bis 2,9145] | 0,2843 [0,0506 bis 0,6019] |
| Kontrolle 00 | 0,3398 [0,3115 bis 0,3716] | -0,02 [-0,02 bis -0,01] | 0,3310 [0,3025 bis 0,3624] | 2,0585 [1,5242 bis 2,6353] | 0,0000 [-0,0002 bis 0,0001] |
| Kontrolle 01 | 0,3398 [0,3115 bis 0,3715] | -0,01 [-0,01 bis -0,01] | 0,3310 [0,3024 bis 0,3624] | 2,0585 [1,5241 bis 2,6351] | 0,0000 [-0,0002 bis 0,0002] |
| Kontrolle 02 | 0,3398 [0,3115 bis 0,3715] | -0,01 [-0,01 bis -0,01] | 0,3310 [0,3024 bis 0,3624] | 2,0586 [1,5243 bis 2,6353] | 0,0000 [-0,0001 bis 0,0001] |
| Kontrolle 03 | 0,3398 [0,3115 bis 0,3715] | -0,01 [-0,02 bis -0,01] | 0,3310 [0,3024 bis 0,3624] | 2,0584 [1,5242 bis 2,6352] | -0,0001 [-0,0003 bis 0,0000] |
| Kontrolle 04 | 0,3397 [0,3114 bis 0,3715] | 0,00 [0,00 bis 0,00] | 0,3309 [0,3024 bis 0,3624] | 2,0584 [1,5242 bis 2,6352] | -0,0001 [-0,0002 bis 0,0000] |
| Kontrolle 05 | 0,3398 [0,3115 bis 0,3716] | -0,02 [-0,03 bis -0,02] | 0,3310 [0,3025 bis 0,3624] | 2,0585 [1,5242 bis 2,6352] | 0,0000 [-0,0003 bis 0,0002] |
| Kontrolle 06 | 0,3397 [0,3114 bis 0,3715] | 0,00 [0,00 bis 0,01] | 0,3309 [0,3024 bis 0,3624] | 2,0585 [1,5242 bis 2,6353] | -0,0001 [-0,0001 bis 0,0000] |
| Kontrolle 07 | 0,3397 [0,3114 bis 0,3715] | 0,00 [0,00 bis 0,01] | 0,3309 [0,3024 bis 0,3623] | 2,0585 [1,5243 bis 2,6353] | 0,0000 [-0,0001 bis 0,0001] |
| Kontrolle 08 | 0,3397 [0,3114 bis 0,3715] | 0,00 [0,00 bis 0,00] | 0,3309 [0,3024 bis 0,3624] | 2,0585 [1,5243 bis 2,6353] | 0,0000 [-0,0001 bis 0,0000] |
| Kontrolle 09 | 0,3398 [0,3114 bis 0,3715] | 0,00 [-0,01 bis 0,00] | 0,3309 [0,3024 bis 0,3624] | 2,0586 [1,5243 bis 2,6354] | 0,0001 [0,0000 bis 0,0002] |

#### Senkengewicht je Schicht

Die letzte Spalte zeigt die kleinste und größte mittlere Senke der zehn Kontrollziehungen. Alle einzelnen Schichtwerte mit Intervallen stehen in `senke.json`.

| Schicht | Kausal | Fünf Neuronen | MLP 5–7 | Zeile 0 offen | Kontrollen |
|---:|---:|---:|---:|---:|---:|
| 0 | 0,0042 | 0,0042 | 0,0042 | 0,0033 | 0,0042–0,0042 |
| 1 | 0,0034 | 0,0034 | 0,0034 | 0,0038 | 0,0034–0,0034 |
| 2 | 0,0056 | 0,0056 | 0,0056 | 0,0025 | 0,0056–0,0056 |
| 3 | 0,0091 | 0,0091 | 0,0091 | 0,0024 | 0,0091–0,0091 |
| 4 | 0,0134 | 0,0134 | 0,0134 | 0,0022 | 0,0134–0,0134 |
| 5 | 0,0226 | 0,0161 | 0,0226 | 0,0019 | 0,0226–0,0226 |
| 6 | 0,2940 | 0,0701 | 0,1038 | 0,0025 | 0,2941–0,2942 |
| 7 | 0,3367 | 0,1477 | 0,1669 | 0,0040 | 0,3367–0,3368 |
| 8 | 0,3226 | 0,1530 | 0,1290 | 0,0040 | 0,3226–0,3226 |
| 9 | 0,3237 | 0,1584 | 0,0943 | 0,0041 | 0,3237–0,3237 |
| 10 | 0,3397 | 0,1685 | 0,0971 | 0,0039 | 0,3397–0,3398 |
| 11 | 0,3637 | 0,1713 | 0,0970 | 0,0036 | 0,3637–0,3638 |
| 12 | 0,2831 | 0,1443 | 0,0777 | 0,0034 | 0,2830–0,2831 |
| 13 | 0,3403 | 0,1740 | 0,0997 | 0,0037 | 0,3403–0,3405 |
| 14 | 0,3287 | 0,1631 | 0,0931 | 0,0031 | 0,3286–0,3288 |
| 15 | 0,3504 | 0,1683 | 0,0921 | 0,0036 | 0,3503–0,3505 |
| 16 | 0,3380 | 0,1850 | 0,0978 | 0,0033 | 0,3380–0,3382 |
| 17 | 0,3498 | 0,1865 | 0,0902 | 0,0030 | 0,3498–0,3500 |
| 18 | 0,3424 | 0,1917 | 0,0998 | 0,0024 | 0,3424–0,3427 |
| 19 | 0,3578 | 0,1783 | 0,0945 | 0,0027 | 0,3577–0,3578 |
| 20 | 0,3656 | 0,1858 | 0,1200 | 0,0023 | 0,3655–0,3658 |
| 21 | 0,3415 | 0,1653 | 0,0893 | 0,0029 | 0,3414–0,3417 |
| 22 | 0,3387 | 0,1098 | 0,0536 | 0,0025 | 0,3386–0,3390 |
| 23 | 0,3145 | 0,0666 | 0,0061 | 0,0017 | 0,3142–0,3147 |

#### Dosis

| Faktor | Senke | Kosinus |
|---:|---:|---:|
| 0,00100 | 0,16890 | 0,767969 |
| 0,00165 | 0,16916 | 0,768656 |
| 0,00272 | 0,16958 | 0,769784 |
| 0,00449 | 0,17025 | 0,771636 |
| 0,00740 | 0,17133 | 0,774665 |
| 0,01221 | 0,17299 | 0,779592 |
| 0,02013 | 0,17550 | 0,787531 |
| 0,03321 | 0,17947 | 0,800120 |
| 0,05477 | 0,18591 | 0,819540 |
| 0,09034 | 0,19642 | 0,848075 |
| 0,14900 | 0,21116 | 0,886533 |
| 0,24577 | 0,22998 | 0,931083 |
| 0,40536 | 0,25079 | 0,971113 |
| 0,66859 | 0,27189 | 0,994824 |
| 1,00000 | 0,28945 | 1,000000 |
| 1,10276 | 0,29394 | 0,999751 |
| 1,81887 | 0,31923 | 0,992875 |
| 3,00000 | 0,34940 | 0,982159 |
