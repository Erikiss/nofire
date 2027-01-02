# Pythia 410M und 1,4B · Position und Inhalt bei Rang 8 und 16

**Explorative Zusatzmessung** zu [Punkt und Zug](zug.md). Das Studienurteil bleibt
**nicht entscheidbar**. Die alten Vorhersagen behalten ihre ursprüngliche Bedeutung.

## Start in Colab

[Notebook öffnen](https://colab.research.google.com/github/Erikiss/nofire/blob/codex/dauerfeuer-zug/notebooks/explorativ/pythia-1p4b.ipynb)
und mit einer A100 einmal auf ▶ tippen. Colab kann Bestätigungen für Code und Drive verlangen.
Eine Laufzeit gleichzeitig verwenden. Etwa 6 GB freien Platz in Drive einplanen.
Die Laufzeit der Trainingsschritte wird nach dem Benchmark geschätzt. Der Benchmark
setzt für jeden der vier Budgetarme die gemessene Rechenzeit von A1 an. Messungen,
Kopien und Vorbereitung kommen hinzu.

Der [Starter](../scripts/phasen_colab.py) verwendet den bisherigen Pile-Cache im Ordner
`punkt-und-zug-e2d37d5/explorativ/zug/cache`, den neuen Cache oder einen lokalen Hub-Cache.
Fehlende Dateien kommen von den [festen öffentlichen Revisionen](../scripts/phasen_cache.py).
Der Starter prüft die SHA-256-Werte, lässt die alten Daten unverändert und speichert neu geladene
Pile-Splits in Drive. Die Gewichte (2,93 GB) verbleiben auf der lokalen Colab-Platte.
Die Messung läuft im Offline-Modus. Das frühere Hauptraster muss nicht erneut hochgeladen werden.

Ergebnisse unter **Meine Ablage → punkt-und-zug-1p4b-v1 → explorativ → phasen**.

- `status.json` enthält die letzte Fortschrittsmeldung mit UTC-Zeit, `zwischenstand.json` die
  schon ausgewerteten Arme. Ein Zeitstempel allein garantiert keine laufende Sitzung.
- `bericht.md`, `vergleich.png` und `groessen.html` erscheinen nach dem Lauf auch in Colab.
  Die HTML-Datei funktioniert nach dem Entpacken ohne Netz im Browser.
- `punkt-und-zug-1p4b.zip` enthält Bericht, Grafik, Größenregler, `heads.json`, die Parameter
  der Kurven in `ergebnisse.json`, die Zahlen in `schaetzungen.json` und `messwerte.npz`
  mit KA je Dokument und Head, KN je Dokument und Eingriff sowie mittleren Raten je Neuron.
  Der Bericht enthält keine Textdaten. `fertig.json` hält die Dateihashes fest.
- `runs/` speichert Gewichte und Checkpoints, `messung/` die Auswertungsblöcke.
  Nach einer Unterbrechung erneut ▶ drücken. Der Trainer speichert alle 500 Schritte
  und am Phasenende. Geprüfte Messblöcke lassen sich einzeln fortsetzen.
  Die Fortsetzung prüft Code, Konfiguration, Daten, Torch und Transformers. Bei einem
  Wechsel der A100-Variante wird der Benchmark erneuert. Ein vollständiger, geprüfter
  Abschluss überspringt Download und Training.

## Welcher Vergleich beantwortet welche Frage?

Die [Konfiguration](../configs/pythia14b_phasen.yaml) übernimmt Daten und Training von
[410M](../configs/pythia410m_core.yaml). Beide vortrainierten Modelle bleiben unverändert.
Allein die ReLU-Ersatzmodelle für Queries und Keys von Schicht 10 werden trainiert.
Die Wahl derselben Schicht ist eine Annahme. Beide Modelle haben 24 Blöcke und 16 Heads.
Bei 410M hat ein Head 64 Dimensionen, bei [1,4B](https://huggingface.co/EleutherAI/pythia-1.4b/blob/fedc38a16eea3bd36a96b906d78d11d2ce18ed79/config.json)
128. Je Seite Q und K gibt es pro Head doppelt so viele ReLU-Neuronen wie Dimensionen.

Je Seed 0, 1 und 2 lernt A1 mit 7-%-Deckel das jeweilige Budget für 1,4B.
Darauf folgen A2 ohne Punkt, P0 mit festem Punkt sowie P8 und P16 mit festem und zusätzlich
beweglichem Punkt. Die Budgetarme teilen sich die Berechnung der eingefrorenen Blöcke.
Alle verwenden Q- und K-Pinning, Lernratenfaktor 3 und Koeffizient 1 aus dem Hauptraster.
Die Übertragung ohne neuen Piloten ist eine Annahme. Jeder Arm sieht 6 103 Schritte
zu 16 × 1 024 Tokens, insgesamt 99 991 552 Tokens aus dem 100-Millionen-Pool.
Es wird kein zusätzlicher Strafterm verwendet.

| Vergleich | Fragestellung |
|---|---|
| P8 gegen P16 innerhalb 1,4B | Wie viel bringen acht weitere Richtungen für die Attention? |
| P8 bei beiden Größen | Wie ändern sich die Dichten bei gleicher Zahl beweglicher Richtungen? |
| P4 bei 410M und P8 bei 1,4B | Wie ändern sie sich bei einem Sechzehntel der Kopfbreite? |
| P8 bei 410M und P16 bei 1,4B | Wie ändern sie sich bei einem Achtel der Kopfbreite? |
| A2 und P0 jeweils über Größen | Wie sieht der Verlauf ohne Bewegung aus? |

Primär ist die Differenz KA(P8) − KA(P16) bei 1,4B. Bei positivem Wert liegt P16
näher an der nativen Attention. Dazu folgen KN und Klassenwerte. Die Messung verwendet
Fenster 0 der 200 Testdokumente. KN ersetzt je Klasse nur die entsprechenden Heads.
Die 95-%-Intervalle stammen aus 100 000 gepaarten Ziehungen ganzer Dokumente.
Die [Seed-Regel](../dauerfeuer/stats.py) prüft gleiches Vorzeichen, Abstand gegenüber
der Streuung innerhalb der Arme und den gepaarten t-Test. Keine Korrektur der explorativen
Nebenvergleiche. Ein unklarer Unterschied belegt keine Gleichwertigkeit. Zusätzliche
Parameter im Rangpfad können ebenfalls zur Verbesserung beitragen.

## Was ist die Phase?

Wir verwenden den Begriff hier für die **relative Verteilung des Dauerfeuers auf zwei
Head-Klassen**. Diese Definition ist eine Annahme. Die Messung betrifft den Endstand
in Schicht 10. Sie untersucht keine zeitlichen Phasen des Trainings und keine RoPE-Winkel.

Die [Klassifikation](../dauerfeuer/phasen_heads.py) erfolgt vor dem Training an 64 nativen
Testfenstern wie bei 410M. Ab Key 1 und Query 32 werden zentrierte Scores über gerade und
ungerade Dokumente kreuzvalidiert. Erklärt der Abstand mindestens 50 % der Varianz,
gilt der Head als positionell. Erklären Abstand und Key-Position zusammen höchstens 10 %
und ist der Head nicht positionell, gilt er als inhaltlich. Das ist ein indirektes Maß
für Semantik. Andere Heads bleiben gemischt. Fehlende Klassen bleiben leer.
Unterschiedliche Klassenzusammensetzung und die ursprüngliche Schichtwahl bei 410M
können Unterschiede zwischen Größen beeinflussen.

Für jede Klasse zählen wir alle Q- und K-Neuronen, die im ersten Fenster bei mindestens
20 % der Tokens feuern, und teilen durch die Zahl aller Q- und K-Neuronen dieser Klasse.
Gemischte Heads gehen nur in die Gesamtwerte und die eigene Klasse ein.
Die [Auswertung](../dauerfeuer/phasen_stats.py) meldet Dichten je Seed, gepoolt über Q/K
und separat je Seite. I und P bezeichnen die über Seeds gemittelten Dichten für Inhalt und
Position. Der Quotient I/P und der Winkel atan2(I, P) in Grad beschreiben dieselbe Richtung.
Bei 45° sind die Dichten gleich. Bei P = 0 fehlt der Quotient, bei I = P = 0 auch der Winkel.
Der Winkel steigt auch dann, wenn allein P fällt. Deshalb werden I und P stets getrennt gezeigt.

Als Gegenprobe zählen wir beim größeren Modell für jeden Seed alle Paare aus einem
inhaltlichen und einem positionellen Head, bei denen der erste dichter ist. Gleichstände
zählen separat. Die Paare sind abhängig. Zusätzlich prüfen wir nachträglich die Schwellen
15, 25, 50 und 80 %. Die Streuung der Seeds und die Anteile geordneter Paare sind deskriptiv.
Eine beobachtete Trennung gilt weder automatisch für andere Schichten noch für andere Zeitpunkte.

## Größenfunktion und Grenzen

Für jede Klasse und jede Zeile mit zwei Größen wird eine Gerade in doppelt logarithmischen
Koordinaten durch die Messungen gelegt. N bezeichnet die nominelle Größe in Millionen Parametern.

```text
t = ln(N / 410) / ln(1400 / 410)
D(N) = D(410) × [D(1400) / D(410)]^t
log(I/P)(N) = log(I/P)(410) + t × [log(I/P)(1400) − log(I/P)(410)]
```

Die Stellung des Reglers zwischen 410 und 1 400 ist eine Interpolation, darüber bis 6 900
eine Extrapolation. Die zweite Rechnung in `schaetzungen.json` verbindet beide Dichten
jeweils linear in N. Zwei Größen reichen für beide Ansätze und liefern keinen Test der
Form, keinen Nachweis eines Phasenübergangs und kein belastbares Prognoseintervall.
Das [reale Pythia-1B](https://huggingface.co/EleutherAI/pythia-1b/blob/f73d7dcc545c8bd326d8559c8ef84ffe92fea6b2/config.json)
hat 16 Schichten und 8 Heads. Ein interpolierter 1B-Wert beschreibt nur die hypothetische
Änderung mit der Parameterzahl. Ein sinnvoller nächster Test wäre eine vorher festgelegte
Kontrollgröße mit eigenen nativen Klassen.

Eine Kurve erfordert beide Klassen mit positiver Dichte an beiden Enden und gültige
Aktivitätskontrollen. Schätzungen jenseits von 0 bis 100 % entfallen. Für A1 gelten
die [Deckelkriterien](../dauerfeuer/gates.py). Für die übrigen Arme gelten je Seite
95 bis 102 % des Budgets im Validierungsstrom, höchstens 110 % je Head und höchstens
105 % gegenüber A1 im Testfenster. Bei Verletzungen erscheinen die Messwerte mit Hinweis,
der betroffene kontrollierte Größenvergleich bleibt offen. Fällt die gemeinsame Quelle A1
durch, betrifft dies alle Budgetarme.

## Herkunft der kleineren Messung

Die [kompakte Referenz](../checks/phasen/410m.json) enthält je Seed die Klassenzahlen,
KA und KN aus dem abgeschlossenen 410M-Lauf. A2 ist dessen Wiederholung. Der Extraktor
prüft die SHA-256 der ursprünglichen Ergebnistabelle. Die drei Token-Arrays der neuen
Messung müssen bytegleich zu denen des Hauptrasters sein. Die Ergebnisdateien und
Gewichte des früheren Laufs werden im Notebook nicht benötigt.

```bash
python -m scripts.phasen_reference /pfad/zum/410m/ergebnisse.json /tmp/410m.json
cmp /tmp/410m.json checks/phasen/410m.json
HF_HUB_OFFLINE=1 python -m pytest tests/test_phasen*.py tests/test_configs.py
python -m scripts.phasen_colab --content /content --drive /content/drive
```
