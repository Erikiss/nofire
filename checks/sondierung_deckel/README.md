# Sondierung: Hält der Deckel, und verstummen die Query-Neuronen?

Vier kurze CPU-Läufe auf dem echten Modell (Pythia-410m, Seed 0; Läufe 1 und 2 in Schicht 8,
Läufe 3 und 4 in Schicht 10, der gewählten Schicht). Die Läufe 1 und 2 haben zwei
Entscheidungen begründet: den Straight-Through-Gradienten über die Voraktivierung und die
zentrierte Eingabe der Query-Neuronen (`docs/entscheidungen.md`, Abschnitt 2). Lauf 3 prüft,
ob ein Budget-Arm mit zentrierter Eingabe sein Dauerfeuer in der Länge des Piloten ausbildet,
Lauf 4, ob die Key-Seite von A1 den Deckel mit dem neuen Träger hält. Keiner ist ein Ergebnis
des Experiments: kurze Läufe, ein Seed (Seed 0 ist ein Seed des Hauptrasters, der Pilot
benutzt Seed 100), 2 Sequenzen je Schritt statt 16, wenige zurückgehaltene Sequenzen.

## Aufbau (Läufe 1 und 2)

- Konfiguration `configs/pythia410m_core.yaml`, Schicht 8 statt der Schicht aus der Konfiguration.
- Eingaben der Schicht für 64 zufällig gewählte Trainingssequenzen zu 1 024 Tokens werden
  einmal berechnet und dann wiederverwendet; je Schritt 2 Sequenzen. Alle Varianten sehen
  dieselben Batches.
- Gemessen wird auf den ersten 6 Sequenzen des zurückgehaltenen Stroms. Die Läufe benutzten
  noch den Pool im alten Format 1 (gepackter Strom); die Raten sind also auf anderem Text
  gemessen als im Hauptlauf und mit nur 6 144 Tokens verrauscht. Schon beim Start lagen dort
  26 % der Query-Neuronen über dem 1,15-Fachen des Deckels, obwohl die Schwellen am
  93. Perzentil der Kalibrierungseingaben sitzen.
- Student, Optimierer (AdamW mit Rückprojektion), Lernratenplan, Trainingsziel und Hinges
  aus dem Paket; Koeffizient 10.

`cap_probe.py`: Lauf 1, Lernraten-Faktor 3, geplant 600 Schritte, nach 150 Schritten
abgebrochen (noch im flachen Teil des Lernratenplans). Varianten:

- `bias`: Die Hinge wirkt nur auf die Schwelle; das war der Stand von Welle 1.
- `pre`: Straight-Through über die Voraktivierung.

Jeweils für A1 (Deckel) und A2 (Budget 7 % je Head, einseitig).

```
python checks/sondierung_deckel/cap_probe.py configs/pythia410m_core.yaml 8 OUT DATA_ROOT 600 2 3 64
```

`cap_probe2.py`: Lauf 2, 240 Schritte. Varianten:

- A1 mit Straight-Through über die Voraktivierung bei Lernraten-Faktor 1.
- Dasselbe mit zentrierter Query-Eingabe bei Lernraten-Faktor 1 und 3.
- A2 mit zweiseitigem Budget, ohne und mit Zentrierung.

```
python checks/sondierung_deckel/cap_probe2.py configs/pythia410m_core.yaml 8 OUT DATA_ROOT 240 2 1 64
```

Lauf 1 und 2 liefen gegen den Paketstand von Commit `e0e1979`, Lauf 3 gegen `3ee4b5f`.
Damals zentrierte `build_student` noch nicht; die Query-Seite zentrierten `cap_probe2.py` und
`cap_probe3.py` selbst. Seit das Paket zentriert (`QKSide.set_center`; `build_student` setzt
das Mittel der Kalibrierungseingaben), setzen die Skripte das Zentrum ausdrücklich: null für
Lauf 1 und für die Varianten ohne Zentrierung, das Kalibrierungsmittel für die zentrierten.
So rechnen sie mit dem heutigen Paket dasselbe wie damals. Auf dem kleinen NeoX-Testmodell
weichen die angepassten Skripte mit dem heutigen Paket in keiner protokollierten Zahl um mehr
als 4,7e-7 (relativ) von den alten Skripten mit dem alten Paket ab. Die alte eigene
Zentrierung ergäbe mit dem heutigen Paket eine doppelte (der Encoder läse x − 2 c), und die
Varianten ohne Zentrierung wären zentriert.

Gelaufen ist jeweils die Fassung vor dieser Anpassung: Lauf 1 und 2 mit den Skripten aus
Commit `3b2636d`, Lauf 3 mit der Fassung aus Commit `8d92614` (SHA-256 `19329390…`).

## Ergebnisse

Die Zahlen stehen in `sondierung1_L8.jsonl` und `sondierung2_L8.jsonl`, je Zeile ein Arm und
ein Messschritt. Die Raten sind auf den 6 zurückgehaltenen Sequenzen gemessen. Der Muster-Loss
ist das Mittel über die letzten 20 Trainingsschritte.

Lauf 2, Query-Seite nach 240 Schritten:

| Variante | mittlere Rate | unter 1 % | nie | über 1,15 × Deckel | dicht (≥ 20 %) | Muster-Loss |
|---|---|---|---|---|---|---|
| A1, nicht zentriert, Lernrate ×1 | 1,35 % | 64,5 % | 18,6 % | 0,6 % | 0 | 2,07 |
| A1, zentriert, Lernrate ×1 | 4,96 % | 3,6 % | 0 | 8,5 % | 0 | 1,73 |
| A1, zentriert, Lernrate ×3 | 3,27 % | 29,7 % | 5,4 % | 7,2 % | 1 | 2,47 |
| A2, nicht zentriert, zweiseitig | 6,82 % | 4,5 % | 0 | 29,1 % | 60 | 1,12 |
| A2, zentriert, zweiseitig | 7,01 % | 3,8 % | 0 | 32,5 % | 50 | 1,23 |

In der nicht zentrierten Variante von A1 lagen schon nach 20 Schritten 67 % der Query-Neuronen
unter 1 %.

Lauf 1 nach 150 Schritten, Lernrate ×3, A1:

- Schwelle allein (`bias`): 21 % der Query-Neuronen über dem 1,15-Fachen des Deckels, 260 von
  2 048 dicht.
- Straight-Through über die Voraktivierung (`pre`): mittlere Query-Rate 0,46 %, Muster-Loss
  2,87.

Auf der Key-Seite verhalten sich alle Varianten gleich, weil das Pinning den Batch-Mittelwert
abzieht. Nach 240 Schritten lag die mittlere Key-Rate bei 5,9 bis 6,4 %. 22 bis 28 % der
Key-Neuronen lagen noch über dem 1,15-Fachen des Deckels. Ob der Deckel dort nach 6 103
Schritten hält, prüft der Pilot (Präregistrierung, Abschnitt 10, Regel 1).

## Lauf 3: Bildet ein Budget-Arm mit zentrierter Eingabe sein Dauerfeuer in der Pilotlänge aus?

Anlass: Die Prüfung der Zentrierung (Welle 2) fand, dass die Zentrierung auch Arm 2 bremst. In
Lauf 2 stieg die höchste Query-Rate von A2 ohne Zentrierung stetig bis 0,94. Mit Zentrierung
blieb sie flach und lag nach 240 Schritten bei 0,41; dicht waren 60 gegen 50 Neuronen.

- Ohne Zentrierung verschiebt ein AdamW-Schritt den Versatz eines Neurons über die Gewichte
  um bis zu Lernrate × Summe der Beträge des Eingabemittels. Das sind etwa 228 × Lernrate,
  in jedem Batch in dieselbe Richtung; die Schritte addieren sich.
- Mit Zentrierung bleibt über die Gewichte die Abweichung des Batch-Mittels von c. Sie ist je
  Batch nicht klein: In Schicht 8, mit Batches zu 4 × 1 024 Tokens, ist sie das 0,4- bis
  0,6-Fache der Summe ohne Zentrierung. Ihre Richtung wechselt aber zum Teil von Batch zu
  Batch: Über sechs Batches gemittelt bleibt eine Summe der Beträge von 81, ohne Zentrierung
  213 (c dort aus 12 Sequenzen, im Lauf aus 128). Eine anhaltende Verschiebung über die
  Gewichte ist damit langsamer als ohne Zentrierung. Wie sie sich auf Gewichte und Schwelle
  verteilt, ist nicht gemessen.

Lauf 2 hat den Lernratenplan auf 240 Schritte gestaucht. Die Schwelle konnte sich dort
höchstens um etwa 0,2 bewegen, im Hauptlauf mit 6 103 Schritten um etwa 5. Die Voraktivierungen
haben beim Start eine Streuung von etwa 1: Die mittlere Schwelle lag bei −1,46, das ist das
93. Perzentil einer Normalverteilung mit Streuung 1. Lauf 2 war also zu kurz, um die Frage zu
entscheiden.

Aufbau wie Lauf 2, mit diesen Unterschieden:

- Schicht 10, die gewählte Schicht.
- 1 220 Schritte, die Länge des Piloten; der Lernratenplan ist auf sie gestaucht wie im Piloten.
- 256 zwischengespeicherte Trainingssequenzen statt 64.
- Paketstand `3ee4b5f`, Pool im Format 2. Gemessen wird auf den ersten 6 Sequenzen des neuen
  zurückgehaltenen Stroms.
- Im Protokoll zusätzlich: Quantile der Raten, Zahl der Neuronen mit Rate ≥ 50 % und Streuung
  der Schwellen.

Varianten:

- A2 mit zweiseitigem Budget, ohne Zentrierung, Lernraten-Faktor 1. Das ist die Referenz.
- A2 zentriert mit Lernraten-Faktor 1 und mit Lernraten-Faktor 3. Den Faktor 3 kann der Pilot
  für die Budget-Arme wählen (Regel 2).
- A2 zentriert, Lernraten-Faktor 1, Lernrate der Schwellen, Verstärkungen und des statischen
  Bias ×10 (`train.lr_vec`). Das ist der Vorschlag der Prüfung.
- A1 zentriert mit derselben ×10 für die Schwellen. Damit prüft der Lauf, ob dieser Vorschlag
  den Deckel-Arm stört.

```
python checks/sondierung_deckel/cap_probe3.py configs/pythia410m_core.yaml 10 OUT DATA_ROOT 1220 2 1 256
```

Kriterien, festgelegt vor dem Lauf. Das Trainingsziel ist hier Muster-Loss plus Output-Loss der
Trainingsbatches, gemittelt über das letzte Protokollintervall (50 Schritte). Das letzte
Viertel sind die letzten 6 der 24 Messpunkte.

- (a) **Aufgeholt**: Das Trainingsziel der zentrierten Variante liegt am Ende höchstens 5 % über
  dem der Referenz.
- (b) **Ausgebildet**: Über das letzte Viertel schwanken die Zahl der dichten Query-Neuronen
  und das 99. Perzentil der Query-Raten um höchstens 10 % ihres Endwerts (größter minus
  kleinster Wert).

Folgen, ebenfalls vor dem Lauf festgelegt:

- Erfüllt A2 zentriert mit Faktor 1 (a) und (b), bleibt die Entscheidung, wie sie ist. Die
  Zahlen kommen in `docs/entscheidungen.md`.
- Erfüllt erst Faktor 3 (a) und (b), bleibt die Entscheidung auch: Regel 2 des Piloten kann
  Faktor 3 für die Budget-Arme wählen. Die Präregistrierung nennt dann das Risiko, dass der
  Pilot mit seinem Kriterium anders wählt.
- Erfüllt nur die Variante mit ×10 für die Schwellen (a) und (b), wird ein eigener
  Lernraten-Faktor für die Schwellen ein Kandidat. Übernommen wird er nur, wenn A1 damit nicht
  verstummt: höchstens 10 % der Query-Neuronen unter 1 %, höchstens 1 % nie aktiv. Er
  gilt dann für alle Arme und steht als Abweichung in der Präregistrierung.
- Erfüllt keine Variante (a) und (b), entscheidet Erik. Bis dahin bleibt die Zentrierung, und
  die Präregistrierung nennt das Risiko. Ein nicht austrainiertes A2 widerlegt ohnehin nichts
  (Abschnitt 4).

### Ergebnis von Lauf 3

Gelaufen am 26.12.2026 auf der CPU, 4,8 Stunden (davon 52 Minuten für die Eingaben der
Schicht). Die Zahlen stehen in `sondierung3_L10.jsonl`, je Zeile ein Arm und ein Messschritt.
Ausgewertet mit `auswertung_lauf3.py`, geschrieben vor dem Ende des Laufs nach den vorab
festgelegten Kriterien oben:
`python checks/sondierung_deckel/auswertung_lauf3.py checks/sondierung_deckel/sondierung3_L10.jsonl`.

Trainingsziel (Muster-Loss plus Output-Loss, Mittel über das letzte Protokollintervall):

| Schritt | A2 ohne Zentrierung (Referenz) | A2 zentriert ×1 | A2 zentriert ×3 | A2 zentriert ×1, Schwellen ×10 | A1 zentriert ×1, Schwellen ×10 |
|---|---|---|---|---|---|
| 100 | 2,553 | 2,701 (+6 %) | 3,189 (+25 %) | 2,680 (+5 %) | 3,118 |
| 200 | 1,858 | 2,195 (+18 %) | 3,004 (+62 %) | 2,168 (+17 %) | 2,423 |
| 400 | 1,124 | 1,632 (+45 %) | 2,418 (+115 %) | 1,588 (+41 %) | 1,790 |
| 600 | 0,864 | 1,337 (+55 %) | 2,066 (+139 %) | 1,316 (+52 %) | 1,539 |
| 1 000 | 0,644 | 0,979 (+52 %) | 1,614 (+151 %) | 0,958 (+49 %) | 1,291 |
| 1 220 | 0,530 | 0,783 (+48 %) | 1,131 (+113 %) | 0,757 (+43 %) | 1,044 |

Query-Seite am Ende (Raten auf den 6 zurückgehaltenen Sequenzen):

| Variante | mittlere Rate | dicht (≥ 20 %) | ab 50 % | höchste Rate | 99. Perzentil | unter 1 % | nie | (a) | (b) |
|---|---|---|---|---|---|---|---|---|---|
| A2 ohne Zentrierung | 7,3 % | 49 | 21 | 1,00 | 0,54 | 0,5 % | 0 | – | ja |
| A2 zentriert ×1 | 7,7 % | 56 | 0 | 0,43 | 0,26 | 0,1 % | 0 | nein | nein |
| A2 zentriert ×3 | 6,1 % | 66 | 0 | 0,49 | 0,33 | 0 | 0 | nein | ja |
| A2 zentriert ×1, Schwellen ×10 | 7,3 % | 62 | 0 | 0,45 | 0,28 | 0,3 % | 0 | nein | ja |
| A1 zentriert ×1, Schwellen ×10 | 3,7 % | 0 | 0 | 0,10 | 0,07 | 2,5 % | 0,3 % | – | ja |

(b) verfehlt A2 zentriert ×1, weil die Zahl der dichten Query-Neuronen im letzten Viertel
noch von 49 auf 56 stieg.

Folge nach der vorab festgelegten Regel: Keine Variante erfüllt (a) und (b). Erik entscheidet;
bis dahin bleibt die Zentrierung, und die Präregistrierung nennt das Risiko.

Was die Zahlen zeigen, mit den Grenzen eines Seeds und eines kurzen Laufs:

- Mit Zentrierung bildet A2 dichte Neuronen im Sinn der Quelle (ab 20 %) in derselben
  Größenordnung wie ohne (56 bis 66 gegen 49), aber keine, die auf der Hälfte der Tokens oder
  mehr feuern. Ohne Zentrierung sind es 21, das höchste feuert auf jedem Token.
- Das Trainingsziel liegt zentriert am Ende 43 bis 48 % über der Referenz (Faktor 1). Der
  relative Abstand war bei Schritt 600 am größten (+55 %) und nahm danach langsam ab; der
  absolute fiel von 0,47 auf 0,25. Ob er im Hauptlauf mit fünfmal so vielen Schritten
  verschwindet, zeigt dieser Lauf nicht.
- Eine zehnfache Lernrate der Schwellen verkleinert den Abstand nur wenig (+43 statt +48 %).
  Die Geschwindigkeit der Schwellen allein ist also nicht der Engpass. Mit ihr verstummt A1
  nicht (2,5 % der Query-Neuronen unter 1 %, 0,3 % nie aktiv; Grenzen 10 % und 1 %).
- A2 bleibt auch zentriert deutlich besser als A1: Mit derselben Einstellung (Faktor 1,
  Schwellen ×10) liegt sein Trainingsziel bei 0,757 gegen 1,044, gut ein Viertel niedriger.
  Die Lücke zwischen den Armen gibt es also auch mit Zentrierung; wie groß sie ohne
  Zentrierung wäre, lässt sich nicht sagen, weil A1 dort verstummt (Lauf 2).

## Lauf 4: Hält die Key-Seite von A1 den Deckel mit dem neuen Träger?

Anlass ist die Prüfung des Piloten in Welle 2. Der Straight-Through-Träger der Hinge war das
Mittel der Voraktivierung über alle Positionen des Batches. Auf einer Seite mit Pinning
standardisiert das Pinning die Positionen ab 1. Über sie ist das Mittel der Voraktivierung
deshalb genau die Schwelle, und ein Gradient in die Gewichte kommt nur noch von Position 0.
Er schiebt die Gewichte entlang x₀ minus dem Batch-Mittel der übrigen Positionen. Auf den
kleinen Testmodellen ließ ein größerer Koeffizient so die Key-Raten auf dem zurückgehaltenen
Strom steigen statt fallen.

Der neue Träger (`train._carrier`) führt die Hinge auf einer Seite mit Pinning nur über die
Schwelle. Die Lauf-Dateien der Läufe 1 bis 3 stammen alle noch vom alten Träger. Am Ende von
Lauf 3 lagen 2,3 bis 2,9 % der Key-Neuronen von A1 über dem 1,15-Fachen des Deckels. Regel 1
des Piloten erlaubt höchstens 1 %.

Aufbau wie Lauf 3, mit diesen Unterschieden:

- Der Trainingsschritt ist der des Pakets, `train._arm_step`.
- Nur Arm 1, Lernraten-Faktor 1, ohne ×10 für die Schwellen, vier Varianten:
  - neuer Träger mit Koeffizient 10, der Annahme der Konfiguration;
  - neuer Träger mit Koeffizient 100, einem Wert des Pilotrasters;
  - alter Träger mit Koeffizient 10;
  - alter Träger mit Koeffizient 100.
  Die Query-Seite ist in beiden Trägern gleich.
- Paketstand ist der Arbeitsbaum nach Welle 2 mit `TRAINER_FORMAT = pinned-carrier-1`. Die
  Prüfsummen von Skript, Paket und Konfiguration stehen in `sondierung4_inputs.sha256`.
- Während des Laufs wird auf den ersten 16 Sequenzen des zurückgehaltenen Stroms gemessen,
  am Ende so wie im Piloten: der ganze zurückgehaltene Strom (256 Sequenzen) mit gefalteten
  Gewichten (`train._stream_val_pass`). Regel 1 entscheidet `gates.cap_holds`: kein dichtes
  Neuron und höchstens 1 % über dem 1,15-Fachen des Deckels, auf beiden Seiten.

```
python checks/sondierung_deckel/cap_probe4.py configs/pythia410m_core.yaml OUT DATA_ROOT 1220 2 256 2
```

Kriterien und Folgen, festgelegt vor dem Lauf. Es zählt die Messung am Ende.

- Hält Regel 1 mit dem neuen Träger bei Koeffizient 10 oder 100, bleibt der neue Träger. Die
  Zahlen kommen in `docs/entscheidungen.md`.
- Hält sie mit dem neuen Träger bei keinem der beiden Koeffizienten, mit dem alten aber bei
  einem, wird der neue Träger nicht ohne Erik übernommen. Die Präregistrierung nennt dann
  beide Träger mit den Zahlen.
- Hält sie bei keiner Variante, bleibt der neue Träger. Er beseitigt einen Mechanismus, den
  die Testmodelle zeigen. Die Präregistrierung nennt dann das Risiko, dass der Pilot keine
  Einstellung findet, bei der der Deckel hält (Regel 5: Das Hauptraster startet dann nicht
  ohne Rückfrage).
- Ohne Folge, nur berichtet: Wächst beim alten Träger der Anteil der Key-Neuronen über dem
  1,15-Fachen des Deckels von Koeffizient 10 zu 100? So hatten es die Testmodelle gezeigt.

Grenzen: ein Seed, 2 Sequenzen je Schritt statt 16, und die 256 zwischengespeicherten
Trainingssequenzen kommen je etwa zehnmal vor. Die Raten auf dem zurückgehaltenen Strom
streuen deshalb stärker als im Piloten. Das macht ein Halten in diesem Lauf eher schwerer
als im Piloten.

### Ergebnis von Lauf 4

Gelaufen am 26.12.2026 auf der CPU, 2,5 Stunden (davon 15 Minuten für die
Kalibrierungseingaben, die Basis und die Eingaben der Schicht und 21 Minuten für die Messung am
Ende). Die Zahlen stehen in `sondierung4_L10.jsonl` (Messung während des Laufs, je Zeile ein
Arm und ein Messschritt) und in `sondierung4_L10_final.json` (Messung am Ende). Skript, Paket
und Konfiguration des Laufs haben die Prüfsummen aus `sondierung4_inputs.sha256`. Regel 1 hat
das Skript am Ende selbst mit `gates.cap_holds` geprüft.

Die Messung am Ende läuft über 262 144 Tokens. Je Seite sind es 2 048 Neuronen. Das
Trainingsziel ist wie im Piloten der Treue-Fehler auf dem zurückgehaltenen Strom, ohne Hinge.

| Variante | Query: über 1,15 × Deckel | Query: dicht (≥ 20 %) | Query: mittlere Rate | Key: über 1,15 × Deckel | Key: dicht (≥ 20 %) | Key: mittlere Rate | Trainingsziel (zurückgehaltener Strom) | Regel 1 |
|---|---|---|---|---|---|---|---|---|
| neuer Träger, Koeffizient 10 | 20,7 % | 0 | 6,6 % | 2,7 % | 0 | 5,7 % | 1,784 | hält nicht |
| neuer Träger, Koeffizient 100 | 1,2 % | 0 | 4,7 % | 2,2 % | 0 | 5,8 % | 2,297 | hält nicht |
| alter Träger, Koeffizient 10 | 23,4 % | 0 | 6,7 % | 3,3 % | 0 | 5,8 % | 1,812 | hält nicht |
| alter Träger, Koeffizient 100 | 2,1 % | 0 | 4,9 % | 1,5 % | 0 | 5,6 % | 2,451 | hält nicht |

Regel 1 hält bei keiner Variante, auf keiner der beiden Seiten. Erlaubt sind je Seite höchstens
1 % der Neuronen über dem 1,15-Fachen des Deckels, also 20 von 2 048. Es waren auf der
Query-Seite 424, 25, 480 und 43 Neuronen, auf der Key-Seite 56, 45, 68 und 31 (Reihenfolge der
Tabelle). Dichte Neuronen gibt es auf keiner Seite. Dieser Teil der Regel hält überall. Auch
die Key-Seite allein hielte bei keiner Variante.

Folge nach der vorab festgelegten Regel: Es gilt der dritte Fall. „Hält sie bei keiner
Variante, bleibt der neue Träger. Er beseitigt einen Mechanismus, den die Testmodelle zeigen.
Die Präregistrierung nennt dann das Risiko, dass der Pilot keine Einstellung findet, bei der
der Deckel hält (Regel 5: Das Hauptraster startet dann nicht ohne Rückfrage).“

Nur berichtet: Beim alten Träger wächst der Anteil der Key-Neuronen über dem 1,15-Fachen des
Deckels am Ende nicht von Koeffizient 10 zu 100, er fällt von 3,3 auf 1,5 %. Auf den
Testmodellen war er am Ende ihres Laufs gestiegen. Nur während des Laufs wuchs er hier früh mit
dem Koeffizienten: nach 50 Schritten von 87 % bei Koeffizient 10 auf 98 % bei Koeffizient 100.
Von Schritt 50 bis 800 lag er bei Koeffizient 100 in jeder Messung während des Laufs höher als
bei 10, danach wechselte die Reihenfolge.

Verlauf während des Laufs, gemessen auf den ersten 16 Sequenzen des zurückgehaltenen Stroms.
Diese Zahlen weichen von der Messung am Ende ab.

- Beim Start lagen in allen Varianten 24,8 % der Key-Neuronen und 22,8 % der Query-Neuronen
  über dem 1,15-Fachen des Deckels. Dicht waren 3 Key-Neuronen, die mittlere Key-Rate lag bei
  7,2 %.
- Mit altem Träger waren nach 50 Schritten 985 Key-Neuronen dicht (Koeffizient 10) und 1 893
  (Koeffizient 100). Die mittlere Key-Rate lag in derselben Reihenfolge bei 24 und 47 %. Mit
  neuem Träger waren es 4 und 6 dichte Key-Neuronen, bei einer mittleren Key-Rate von 7,3 %.
- Ab Schritt 250 hatte die Key-Seite in jeder Messung höchstens 2 dichte Neuronen mit altem
  Träger und höchstens 4 mit neuem.
- Bei Schritt 1 220 lagen in allen Varianten 5,7 bis 6,7 % der Key-Neuronen über dem
  1,15-Fachen des Deckels. In der Messung am Ende waren es 1,5 bis 3,3 %.
- Auf der Query-Seite lag dieser Anteil bei Koeffizient 10 von Schritt 250 bis 550 zwischen 44
  und 60 %, mit bis zu 84 dichten Neuronen. Bei Schritt 1 220 waren es 27 % (neuer Träger) und
  29 % (alter Träger). Bei Koeffizient 100 waren es dort 2,3 und 3,4 %.

Was die Zahlen zeigen, mit den Grenzen oben:

- Am Ende zeigt der Lauf auf der Key-Seite keinen durchgehenden Vorteil des neuen Trägers: Bei
  Koeffizient 10 lagen mit ihm weniger Neuronen über dem 1,15-Fachen des Deckels als mit dem
  alten (2,7 gegen 3,3 %), bei Koeffizient 100 mehr (2,2 gegen 1,5 %). Der neue Träger bleibt
  nach der vorab festgelegten Regel, weil er einen Mechanismus beseitigt, den die Testmodelle
  zeigen, nicht wegen eines Ergebnisses auf Pythia-410m.
- Der frühe Anstieg mit altem Träger hielt nicht an: Ab Schritt 250 waren höchstens 2
  Key-Neuronen dicht, am Ende keines.
- Die Messung während des Laufs bei Schritt 1 220 und die Messung am Ende sehen denselben Stand
  des Trainings, die eine auf den ersten 16, die andere auf allen 256 Sequenzen des
  zurückgehaltenen Stroms. Auf den 16 Sequenzen liegt der Key-Anteil über dem 1,15-Fachen des
  Deckels zwei- bis knapp viermal so hoch wie am Ende, obwohl die mittlere Key-Rate dort in
  jeder Variante niedriger ist (5,4 bis 5,6 % gegen 5,6 bis 5,8 %). Die Ursache ist nicht
  geprüft.
- Ob der Pilot mit 16 Sequenzen je Schritt und den übrigen Einstellungen seines Rasters eine
  Einstellung findet, bei der der Deckel hält, zeigt dieser Lauf nicht.

Nachrechnen: Seit Rezept B (27.12.2026, `docs/nachtrag.md`) läuft `cap_probe4.py` mit dem Paket
nicht mehr wie damals. `train._carrier` hat ein drittes Argument, an dem der Ersatz `old_carrier`
des Skripts scheitert, und die Konfiguration trainiert mit Rezept B. Lauf 4 lässt sich mit dem
Paketstand vor dem Commit nachrechnen, der Rezept B einführt; Skript, Paket und Konfiguration des
Laufs haben die Prüfsummen aus `sondierung4_inputs.sha256`.

## Lauf 5: Hält A1 den Deckel mit Rezept B?

Anlass: Der Pilot der Vorstufen (27.12.2026, `docs/nachtrag.md`) fand weder an Pythia-410m noch
an Qwen3-1.7B eine Einstellung, bei der der Deckel hält. Ab Lernraten-Faktor 3 verstummten die
Query-Neuronen. Erik hat entschieden, das Rezept zu ändern („Rezept B“, `docs/nachtrag.md`,
Abschnitt „Abweichungen nach dem Festschreiben“):

- Die Feuerraten-Hinges erreichen auf beiden Seiten nur die Schwelle (`train.hinge_carrier:
  threshold`).
- Die Schwellen lernen in einer eigenen Gruppe mit 1e-2 mal dem Lernraten-Faktor
  (`train.lr_threshold`).
- Die Deckel-Hinge zielt auf 7 % / 1,15 (`train.cap_margin`). Regel 1 prüft weiter am Deckel
  von 7 %.

Der Lauf prüft das Rezept vor dem nächsten Einsatz der GPU an A1 bei den drei Lernraten-Faktoren
des Grundrasters des Piloten (0,3, 1 und 3), je mit Koeffizient 10. `cap_probe5.py` ist
`cap_probe4.py` mit diesen drei Varianten. Es benutzt die Konfiguration, wie sie ist, also mit
Rezept B. Am Ende misst es zusätzlich den Anteil der Query-Neuronen unter 1 %.

Aufbau wie Lauf 4: 256 zwischengespeicherte Trainingssequenzen, 2 Sequenzen je Schritt, 1 220
Schritte mit dem auf sie gestauchten Lernratenplan, Seed 0, CPU. Gemessen wird während des Laufs
auf den ersten 16 Sequenzen des zurückgehaltenen Stroms, am Ende wie im Piloten auf dem ganzen
Strom mit gefalteten Gewichten; Regel 1 prüft das Skript selbst (`gates.cap_holds`).

```
python checks/sondierung_deckel/cap_probe5.py configs/pythia410m_core.yaml OUT DATA_ROOT 1220 2 256 3
```

Kriterien und Folgen, festgelegt vor dem Lauf. Es zählt die Messung am Ende.

- Hält Regel 1 bei Faktor 1, geht Rezept B so auf die GPU.
- Hält sie bei keinem Faktor, geht Rezept B so nicht auf die GPU.
- Ein Faktor gilt als verstummt, wenn die mittlere Query-Rate unter 2 % liegt oder mehr als
  10 % der Query-Neuronen unter 1 % feuern. Das wird berichtet und hat keine Folge: Der Pilot
  wählt unter den Einstellungen, bei denen der Deckel hält, nach dem Treue-Fehler, und eine
  stumme Seite trifft schlecht.

Grenzen wie in Lauf 4: ein Seed, 2 Sequenzen je Schritt statt 16, jede der 256
Trainingssequenzen kommt etwa zehnmal vor.

Gelaufen gegen den Paketstand mit den Prüfsummen aus `sondierung5_inputs.sha256`; er rechnet wie
der Commit, der Rezept B einführt (verschieden sind nur Kommentare und `characterize.py`, das der
Lauf nicht benutzt).

### Ergebnis von Lauf 5: keine Messung am Ende

Der Lauf wurde am 27.12.2026 gegen 15:46 UTC nach Schritt 1 050 abgebrochen. Der Speicher des
Containers reichte nicht, weil Lauf 6 zur selben Zeit seine Schlussmessung machte; der Kernel hat
beide Prozesse beendet (cgroup out of memory). Die Messung am Ende, auf die sich die Kriterien
beziehen, fehlt also. Lauf 7 wiederholt Faktor 1. Was bis dahin gemessen ist
(`sondierung5_L10.jsonl`, je 50 Schritte auf den ersten 16 Sequenzen des zurückgehaltenen Stroms),
nach Schritt 1 050:

| Faktor | Query: Mittel | über 8,05 % | unter 1 % | dicht | Key: Mittel | über 8,05 % | dicht |
|---|---|---|---|---|---|---|---|
| 0,3 | 4,85 % | 16,9 % | 10,4 % | 12 | 4,04 % | 2,15 % | 0 |
| 1 | 2,23 % | 1,71 % | 38,5 % | 0 | 3,64 % | 1,12 % | 0 |
| 3 | 0,78 % | 0,15 % | 73,8 % | 0 | 3,31 % | 0,49 % | 0 |

Die Query-Seite verstummt mit Rezept B schon bei Faktor 1, und das nimmt im Lauf zu: Bei Faktor 1
lag der Anteil der Query-Neuronen unter 1 % nach 100 Schritten bei 14,6 %, nach 500 bei 27,4 %,
nach 1 050 bei 38,5 %.

## Lauf 6: Rezept B′, der Träger auf der Query-Seite über die Voraktivierung

Anlass: Nach 150 Schritten von Lauf 5 feuerten bei Faktor 1 schon 19 % der Query-Neuronen unter
1 %, bei Faktor 3 40 %. In Lauf 3 war A1 mit dem Träger über die Voraktivierung und zehnfacher
Lernrate von Schwellen und Verstärkungen (`lr_vec`) nicht verstummt. Rezept B′ ist Rezept B mit dem alten Träger
(`train.hinge_carrier: preact`): Auf der Query-Seite erreicht der Gradient der Hinge wieder
Schwelle und Encoder-Zeilen; auf der Key-Seite trägt wie in B die Schwelle allein, weil dort die
Standardisierung den Anteil der Gewichte entfernt. Lernrate der Schwellen und Abstand wie in B.
`cap_probe6.py` ist `cap_probe5.py` mit den Faktoren 1 und 3 (Koeffizient 10); die Konfiguration
des Laufs weicht von der festgeschriebenen nur in dieser Zeile ab. Daten, Batches, Seed und
Messung wie in Lauf 5, Prüfsummen in `sondierung6_inputs.sha256`.

Kriterien und Folgen, festgelegt vor dem Lauf, zusammen mit Lauf 5 bei Faktor 1. Es zählt die
Messung am Ende.

- Hält Regel 1 bei Faktor 1 in beiden Rezepten, geht das Rezept mit dem kleineren Treue-Fehler auf
  dem zurückgehaltenen Strom auf die GPU, dem Kriterium, nach dem der Pilot wählt.
- Hält sie in einem, geht dieses.
- Hält sie in keinem, geht keines so auf die GPU.
- Verstummen wie in Lauf 5 wird berichtet und hat keine Folge.

### Ergebnis von Lauf 6: keine Messung am Ende

Der Lauf erreichte Schritt 1 220 und wurde in der Schlussmessung aus demselben Grund beendet wie
Lauf 5. Gemessen ist (`sondierung6_L10.jsonl`, wie oben auf 16 Sequenzen) nach Schritt 1 220:

| Faktor | Query: Mittel | über 8,05 % | unter 1 % | dicht | Key: Mittel | über 8,05 % | dicht |
|---|---|---|---|---|---|---|---|
| 1 | 3,20 % | 0,00 % | 2,0 % | 0 | 3,83 % | 1,03 % | 0 |
| 3 | 1,39 % | 0,00 % | 52,2 % | 0 | 3,52 % | 0,49 % | 0 |

Bei Faktor 1 bleibt die Query-Seite mit B′ am Leben und unter dem Deckel. Der Anteil der
Key-Neuronen über 8,05 % schwankte in den letzten zehn Messungen (Schritte 800 bis 1 220) zwischen
0,68 und 1,22 %, liegt also an der Grenze von Regel 1. Die Key-Seite rechnet in B und B′ gleich;
der Unterschied der Rezepte liegt auf der Query-Seite. Der Treue-Fehler auf den Trainingsbatches,
gemittelt über die 50 Schritte bis Schritt 1 050 (gleiche Batches in beiden Läufen), war mit B
kleiner als mit B′: Muster-KL 0,62 gegen 0,94, Ausgabe-NMSE 0,35 gegen 0,49.

## Lauf 7: Faktor 1 beider Rezepte noch einmal, Schlussmessungen nacheinander

`cap_probe7.py` ist `cap_probe5.py` mit Faktor 1 allein. Je Rezept läuft ein eigener Prozess,
das Rezept steht in der Konfiguration: B mit der festgeschriebenen, B′ mit der von Lauf 6. Die
Schlussmessung nimmt eine Dateisperre, damit die beiden nicht gleichzeitig laufen. Sonst wie
Lauf 5: Paketstand, Daten, Batches, Seed und Messung. Prüfsummen in
`sondierung7_inputs.sha256`.

```
PROBE_FINAL_LOCK=LOCKFILE python checks/sondierung_deckel/cap_probe7.py CONFIG OUT DATA_ROOT 1220 2 256 2
```

Kriterien und Folgen, festgelegt vor dem Lauf: dieselben wie in Lauf 6, angewandt auf die
Messungen am Ende von Lauf 7.

### Ergebnis von Lauf 7: Rezept B geht auf die GPU

Beide Prozesse liefen durch (27.12.2026, 15:53 bis 17:06 UTC). Die Schlussmessung auf dem ganzen
zurückgehaltenen Strom (256 Sequenzen, 262 144 Tokens, gefaltete Gewichte;
`sondierung7_B_L10_final.json`, `sondierung7_Bprime_L10_final.json`):

| Rezept | Regel 1 | Query über 8,05 % | Key über 8,05 % | dicht | Query: Mittel | Query unter 1 % | Treue-Fehler |
|---|---|---|---|---|---|---|---|
| B | hält | 0,88 % | 0,39 % | 0 | 2,32 % | 32,9 % | 1,191 (Muster-KL 0,713, Ausgabe-NMSE 0,478) |
| B′ | hält | 0,00 % | 0,20 % | 0 | 3,31 % | 1,7 % | 1,430 (0,883 und 0,547) |

Nach den Kriterien geht Rezept B auf die GPU: Regel 1 hält in beiden Rezepten, und B hat den
kleineren Treue-Fehler. Die Konfiguration bleibt, wie sie mit Rezept B festgelegt wurde.

Berichtet, ohne Folge nach den Kriterien: Mit B ist die Query-Seite verstummt, mit B′ nicht. Die
Begründung, warum das ohne Folge bleibt („eine stumme Seite trifft schlecht“, Lauf 5), hat sich
hier nicht bestätigt: B trifft trotz der stillen Query-Neuronen besser.

Zur Messung: Die Zwischenmessungen auf 16 Sequenzen überschätzen den Anteil über dem Deckel
deutlich. Für B nach Schritt 1 220: Query 1,42 %, Key 1,42 % auf 16 Sequenzen, gegen 0,88 und
0,39 % auf dem ganzen Strom. Die Zwischenstände von Lauf 5 und 6 sagen deshalb nichts darüber,
ob Regel 1 hält.

Wiederholbarkeit: B′ rechnet in Lauf 7 genau wie in Lauf 6; alle 26 Zwischenmessungen sind
gleich (gleiche Zahl an Threads, Faktor 1 jeweils der erste Arm). B weicht von Lauf 5 in der
Rundung ab (2 statt 3 Threads, ein Arm statt drei). Nach Schritt 1 050 lag die Query-Seite über
dem Deckel bei 1,37 % gegen 1,71 %, die Muster-KL der Trainingsbatches bei 0,624 gegen 0,622.

Grenzen wie in Lauf 4: ein Seed, 2 Sequenzen je Schritt statt 16, jede der 256
Trainingssequenzen kommt etwa zehnmal vor. Ob die Query-Seite auch im Piloten auf der GPU
verstummt (16 Sequenzen je Schritt, frische Daten), zeigt erst dieser.

## Lauf 8: Rezept C, die Query-Seite gepinnt

Anlass: Die Kalibrierung mit Rezept B auf der GPU ist verfehlt (`docs/nachtrag.md`, 27.12.2026):
n80 25 gegen 322, und 3 564 von 4 096 Query-Neuronen feuerten auf keinem Token der Auswertung,
von den gepinnten 2 048 Key-Neuronen 33. Rezept C pinnt auch die Query-Seite (`q_pin: true`).

`cap_probe8.py` ist `cap_probe7.py` mit `ArmSpec(..., q_pin=True)` für A1; Daten, Batches, Seed,
Faktor 1 mit Koeffizient 10 und Messungen sind die von Lauf 7, die Konfiguration gibt die
Trainingseinstellungen von Rezept B. Er rechnet mit dem Code des Repositorys (Prüfsummen in
`sondierung8_inputs.sha256`), mit 4 Threads statt 2; die Zahlen können deshalb in der Rundung
von Lauf 7 abweichen.

```
PROBE_FINAL_LOCK=LOCKFILE python checks/sondierung_deckel/cap_probe8.py CONFIG OUT DATA_ROOT 1220 2 256 4
```

Kriterien, festgelegt vor dem Lauf: Berichtet werden, neben Rezept B aus Lauf 7 und mit denselben
Messungen, Regel 1 des Piloten, mittlere Rate und die Anteile der Neuronen unter 1 % und bei 0 auf
beiden Seiten sowie der Treue-Fehler auf dem zurückgehaltenen Strom. Eine Folge für die GPU hat
der Lauf nicht: Dort entscheidet der Pilot mit Rezept C nach Abschnitt 10 der Präregistrierung.

### Ergebnis von Lauf 8: Die Query-Seite verstummt nicht

Der Lauf ging am 27.12.2026 um 23:07 UTC zu Ende; zwischendurch war er angehalten, solange hier
die Tests liefen. Die Schlussmessung auf dem ganzen zurückgehaltenen Strom (256 Sequenzen,
262 144 Tokens, gefaltete Gewichte; `sondierung8_C_L10_final.json`, Verlauf in
`sondierung8_C_L10.jsonl`), neben Rezept B aus Lauf 7:

| Rezept | Regel 1 | Query über 8,05 % | Key über 8,05 % | dicht | Query: Mittel | Key: Mittel | Query unter 1 % | Key unter 1 % | Treue-Fehler |
|---|---|---|---|---|---|---|---|---|---|
| B (Lauf 7) | hält | 0,88 % | 0,39 % | 0 | 2,32 % | 3,98 % | 32,9 % | 0,10 % | 1,191 (Muster-KL 0,713, Ausgabe-NMSE 0,478) |
| C | hält | 0,00 % | 0,15 % | 0 | 3,99 % | 3,93 % | 0,0 % | 0,05 % | 0,954 (Muster-KL 0,536, Ausgabe-NMSE 0,418) |

Mit Rezept C feuert jedes Query-Neuron auf mindestens 1 % der Tokens; das höchste liegt bei
6,97 %, unter dem Deckel. Regel 1 hält, und der Treue-Fehler ist kleiner als mit B. Bei 0 liegt
auf der Query-Seite deshalb keines; auf der Key-Seite zeigt die Schlussmessung das nicht getrennt,
in der letzten Zwischenmessung (16 Sequenzen, nach Schritt 1 220) lag keines bei 0. Eine Folge hat
das nach den Kriterien nicht: Ob Rezept C auf der GPU so arbeitet, entscheidet der Pilot.

Grenzen wie in Lauf 7: ein Seed, 2 Sequenzen je Schritt statt 16, jede der 256
Trainingssequenzen kommt etwa zehnmal vor; 4 Threads statt 2.
