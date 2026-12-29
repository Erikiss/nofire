# Quellen zur Läsionskarte und zur Basis der Messung

Diese Quellen begründen die Wahl der Kontrollen. Die Schwellen für Pythia sind
eigene Annahmen der [Läsionsstudie](laesion_herleitung.md).

## Vom Bild zur Regel

[*A Neuro-Symbolic Hybrid Framework for Knowledge-Driven Stroke Lesion
Detection and Clinical Triage*](https://doi.org/10.58346/jowua.2026.i4.189)
· JoWUA 17(4), Abschnitte 3.3–3.6, Abb. 5 · PDF über DOI am 29.12.2026
abgerufen, Publikationsdatum laut Titelseite 30.12.2026

Pushpalatha und Pravinth Raja kombinieren drei MRT-Kanäle mit
drei normierten Ortskoordinaten (COPE) und segmentieren Läsionen per 3D-U-Net.
Ein Zwischenschritt misst Volumen und Zahl getrennter Herde und bestimmt über
MNI152 und den Harvard-Oxford-Atlas die anatomische Lage.
OWLready2 legt diese Befunde und verfügbare Metadaten als Fakten zum Fall an.
HermiT leitet daraus mit der Schlaganfall-Ontologie und SWRL-Regeln
Dringlichkeitsklassen ab, sodass auch mehrere kleine Herde ins Gewicht fallen.
Für ISLES 2022 erzeugen dieselben Regeln auf den manuell gezeichneten Masken
die Referenzklassen, weshalb die Übereinstimmung keine unabhängige klinische
Validierung ist.

### Übertragung auf Pythia

Die Pythia-Koordinaten beschreiben eine gemessene
Intervention nach dem Vorwärtslauf. COPE speist Koordinaten bereits ins Netz
ein. Ein großer Schadensanteil des obersten Prozents der Tokens bedeutet
Konzentration. Er garantiert weder getrennte Herde noch mehrere Ursachen. Auch
„Nullpunkt-Artefakt“ ist ein regelbasierter Hinweis, kein Kausalnachweis.

**Warum Python genügt.** Rader und Russo unterscheiden in
[A Survey of Neurosymbolic Answer Set Programming](https://doi.org/10.1177/29498732261514945)
vier Kombinationen aus vorgegebenen und gelernten Komponenten
([revidiertes Manuskript der Zeitschrift, S. 12–13](https://www.neurosymbolic-ai-journal.com/system/files/nai-paper-983.pdf)).
Am nächsten liegt ein vortrainiertes Netz mit vorgegebenen Regeln.
Die eigentliche Entscheidung hier ist die Übersetzung von Messwerten in
Prädikate. Für jede freigegebene Regel genügen direkte Vergleiche. Mehrere
Kategorien dürfen gleichzeitig gelten, fehlende Evidenz bleibt offen.
Eine Suche nach zulässigen Kombinationen mit Wahlregeln und Nebenbedingungen
wie im Survey wäre zusätzlicher Aufwand.

## Weshalb die leere Eingabe den Befund nicht erklärt

[Kovalev, Anaadumba, Belabbaci, Ul Alam und Kenne, *The Baseline Is the
Question: Degenerate Empty Contexts in Token-Level Information Measures for
Language Models*, 28.12.2026](https://arxiv.org/pdf/2612.44095v1) prüfen in
Gl. 1–3 eine **Vokabularverteilung** als Schätzung dessen, was ein Modell
ohne Kontext erwartet. Die Autoren messen den mittleren negativen
Logarithmus der Wahrscheinlichkeit tatsächlich folgender Tokens. Liegt
dieser Wert über log₂ V bei V möglichen Ausgaben, ist sogar Gleichverteilung
besser. Ein Wert darunter ist nur eine notwendige Bedingung für eine
brauchbare Referenz. Bei 12 von 15 Endständen scheitert das einzelne
Grenztoken. Das Mittel der Modellwahrscheinlichkeiten über 5.400 Präfixe
aus drei anderen Wikipedia-Artikeln besteht in allen 15 Fällen.

Aus Tabelle 2, Mittel über sechs Prüftexte in Bit pro Token, **deduplizierte**
Pythia-Varianten gemäß Abschnitt 4. DOCSTART mittelt über reale Kontexte mit
anschließendem Grenztoken. BOS besteht nur aus dem Grenztoken.

| Modell | Im Kontext | Marginale | DOCSTART | BOS | Gleichverteilt |
|---|---:|---:|---:|---:|---:|
| 160M | 4,35 | 11,03 | 14,37 | 65,11 | 15,62 |
| 410M | 3,81 | 11,19 | 12,74 | 14,30 | 15,62 |
| 1.4B | 3,42 | 11,30 | 11,97 | 13,42 | 15,62 |

**Urteil für V5.** Die Arbeit stützt die Vorsicht bei der Wahl der Basis.
Sie erklärt weder „Mittelwert schadet mehr als Null“ noch sagt sie einen
Anteil an Key 0 voraus. Sie widerspricht auch beidem nicht. Gerade 410M
besteht dort selbst mit BOS. Hier hat
[das Modell](../configs/pythia410m_core.yaml) keine `-deduped`-Kennung.
[Die Testdokumente](../dauerfeuer/data.py) beginnen mit echten Texttokens
ohne hinzugefügtes BOS. Die Key-Position 0 bezeichnet den ersten Platz im
Fenster. Die Token-ID 0 bezeichnet den Dokumenttrenner.
Query 0 hat kausal nur einen Key und damit stets KA von null.
Schaden an Key 0 entsteht bei späteren Queries.

Zudem bleibt beim [Eingriff](../dauerfeuer/nullpunkt_measure.py) der Text
erhalten. Null und Strommittel ersetzen Beiträge zu Q und K vor der Rotation.
Bei der Differenz der Schäden fällt die gemeinsame A2-Referenz weg. Für
native Attention p bleibt pro Query die Summe von
`p · log(q_null / q_mittel)`. Ein Mittelwert vor Skalarprodukt und Softmax
ist im Allgemeinen keine mittlere Wahrscheinlichkeit. Auf Key-Ebene gilt
die korrigierte Zerlegung aus N3, also zusätzlich
`q_mittel − q_null` pro Key. Erst in der Summe verschwindet diese Korrektur.

**Kontrollen und Lesart.**

- Für KN wird Gl. 2 direkt übertragen. Die nativen **Wahrscheinlichkeiten**
  über reale Präfixe der geraden Dokumente von `monology/pile-uncopyrighted`
  mitteln. Auf ungeraden Dokumenten die Kreuzentropie dieser festen Marginalen
  mit der nach EOS allein und mit log₂ V vergleichen. Das prüft die Referenz
  für Häufigkeit und Erwartbarkeit. Die eigentliche KN-Messung bleibt die KL
  zwischen zwei Vorhersageverteilungen in Nat.
- Für KA in Anlehnung an Abschnitt 5.4 den Kontext variieren. Dieselben Queries
  576 bis 1023 des Ausgangsdokuments einmal mit Fensterbeginn 0 und einmal
  ab 512 vergleichen. Der zweite Key 0 war vorher eine innere Textposition.
  Folgt der Effekt dem Fensterrand, spricht das für eine Positionsbindung.
  Auch die Kontextlänge ändert sich, deshalb bleibt die Ursache offen.
- Zusätzlich die native und die jeweilige veränderte Attention auf Keys
  größer null **neu normieren** und die KL dort erneut vergleichen. Bleibt der Mehrschaden,
  unterscheidet sich auch die relative Verteilung auf die übrigen Keys.
  Dieser Test beantwortet eine andere Frage als der additive Rest von V5.
  Einfach den ersten Summanden wegzulassen ließe die geänderte Gesamtmasse
  der übrigen Keys im Rest stehen.

## Prüfliste für V6

Xinyi Shi, [*What Does a Fixed Probe Measure? Embedding Scale and Class
Counts in Few-Shot Evaluation*](https://arxiv.org/pdf/2612.44156v1),
Abschnitte 2–4 und Tabelle 1, zeigt an einer regularisierten logistischen
Probe zwei Risiken. Eine reine Skalierung der Eingabe ändert die effektive
Strafe und kann Rangfolgen ändern. Bei wechselnder Zahl der Trainingsbeispiele
fehlt die Klasse mit zwei Beispielen in 2.599 von 2.600 Fits vollständig in
den Vorhersagen. Wir trainieren keine solche Probe. Die Übertragung betrifft
die Prüfung des Messverfahrens.

| Prüffrage | Konsequenz für die Interpretation |
|---|---|
| Gibt es eine triviale Lösung? | Vor Eingriffen prüfen, ob die vollständigen Antworten häufiger stimmen als bei steter Ausgabe der häufigsten Antwort. |
| Fehlt eine Gruppe? | Token- und Dokumentzahlen je Seite prüfen. Unbesetzte Vergleiche bleiben offen. |
| Erklärt Häufigkeit die Differenz? | Geschlossene und offene Wörter mit vergleichbarer Häufigkeit vergleichen. Verbleibende Unterschiede in vorheriger Wahrscheinlichkeit und Tokenisierung beachten. |
| Dominiert die Skala? | Die entzogene Norm kontrollieren und KA sowie KN getrennt auswerten. Gleiche Norm garantiert keine gleiche Logitänderung. |
| Würden willkürliche Labels reichen? | Regeln auf geraden Dokumenten auswählen, auf ungeraden prüfen und mit zufällig zugeordneten Merkmalen vergleichen. Reine Rangkonzentration bleibt bei einer Umbenennung unverändert. |

## Nur für den Nachtrag zu V7

**Geografische Koordinaten.** Godey, de la Clergerie und Sagot zeigen in
[*On the Scaling Laws of Geographical Representation in Language Models*,
LREC-COLING 2024, S. 12417](https://aclanthology.org/2024.lrec-main.1087.pdf#page=2)
vier beschriftete Karten (Abb. 1) und Kurven (Abb. 2). Eine R²-Tabelle
gibt es dort nicht. Hier stehen die vier Angaben im Maßstab der Abbildung und die
entsprechenden Bruchteile.

| Pythia | 14M | 160M | 1B | 2.8B |
|---|---:|---:|---:|---:|
| Test-R² wie gedruckt | 34,34 | 55,28 | 67,94 | 74,97 |
| geteilt durch 100 | 0,3434 | 0,5528 | 0,6794 | 0,7497 |

Eine Ridge-Regression sagt aus dem letzten Token eines Ortsnamens Breite und
Länge vorher, mit 20 % Testanteil und der jeweils besten Schicht in Abb. 1.
Für die anderen Größen lassen sich aus Abb. 2 keine exakten Tabellenwerte
ablesen. Dieses R² misst die Dekodierbarkeit geografischer Koordinaten.
Es schätzt weder den Anteil distanzabhängiger Attention noch eine Reichweite.

**Wann wird etwas auslesbar?** Dabir und Kollegen,
[*Verbalizable Representations Emerge Before Workspace Functions in Language
Models*, NeurIPS 2026, Workshop LP4FM](https://openreview.net/forum?id=XWkICRMNPz),
[Autorenfassung, Tabelle 1, S. 5](https://arxiv.org/pdf/2612.06539v1#page=5).
Angegeben ist der erste Trainingsschritt, ab dem die Jacobian Lens
auf allen verbleibenden Messpunkten mindestens sechs Treffer erzielt.
Als Treffer zählt, wenn der gesuchte Zwischenschritt unter den zehn besten
Kandidaten steht (Anhang D). Ein erstmaliges Erreichen der Schwelle am
Endpunkt genügt nicht.

| Aufgabe | 70M | 160M | 410M | 1.4B | 2.8B | 6.9B |
|---|---:|---:|---:|---:|---:|---:|
| Multihop | nie | nie¹ | 4 000 | 2 000 | 2 000 | 2 000 |
| Tippfehler | (143 000)² | 1 000 | 2 000 | 2 000 | 1 000 | 2 000 |
| Mehrsprachig | nie | 40 000 | 16 000 | 16 000 | 16 000 | 16 000 |
| Lyrik | nie | nie | nie | nie | nie | nie |
| Assoziation | nie | nie | nie | nie | nie | nie |
| Rechenreihenfolge³ | 256 | 256 | 256 | 256 | 256 | 256 |

1. 160M erreicht bei Multihop an 7 von 14 Ständen die Schwelle, am Ende
   bleiben nur 2 von 93 Treffern.
2. 70M erreicht die Schwelle bei Tippfehlern erst ganz am Ende. Das gilt als „nie“.
3. Wegen nur 21 verschiedener Ziele bei 55 Aufgaben ist das Zufallsmodell
   ungültig. Die Autoren schließen diese Zeile aus der Statistik aus.

Tabelle 4 liefert als Gegenprobe die Treffer am Endstand. Für 410M sind
es 28/93, 29/96 und 14/107 in den ersten drei Zeilen. Die exakten
Permutations-p-Werte für den Zusammenhang von Beginn und Größe sind
0,500, 0,800 und 0,400 (Tabelle 3, Abrundung). Die geringe Zahl von
Modellen begrenzt die Aussagekraft. Tabelle 2 umfasst weder 1B noch
Schritt 64 000. Diese beiden Punkte gehören zur hiesigen Messreihe.
Ein lesbarer Zwischenzustand ist kein Nachweis einer kausalen Rolle.

**Raum und Zeit.** Ja, Gurnee und Tegmark verwenden Pythia in
[*Language Models Represent Space and Time*, ICLR 2024](https://openreview.net/forum?id=jE8xbmvFin).
[Abschnitt 3.1, Abb. 2, S. 4](https://arxiv.org/pdf/2310.02207v3#page=4)
zeigt die linearen Proben für 160M, 410M, 1B, 1.4B, 2.8B und 6.9B sowie
drei Llama-2-Modelle. Die weiteren Analysen beschränken sie auf Llama.
Keine dieser drei Arbeiten belegt eine gemeinsame Attention-Kurve nach
Reskalierung oder liefert einen Exponenten für ξ.
