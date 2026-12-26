# Charakterisierung der nativen Heads von Pythia-410m und Wahl der Schicht

Stand: 26.12.2026. Die Regel steht in `docs/praeregistrierung.md`, Abschnitt 11. Sie ist vor
diesem Lauf festgelegt worden. Ergebnis: **Schicht 10** (gezählt ab 0).

## Lauf

- Modell `EleutherAI/pythia-410m`, finaler Checkpoint. Alle 24 Schichten mit je 16 Heads,
  nichts trainiert.
- Daten: die ersten 64 der 200 Auswertungsdokumente, Fenster ab Position 0 mit 1 024 Tokens.
  Der Lauf las den Pool noch im Format 1. Die Auswertungsdokumente sind in beiden Formaten
  dieselben (gleicher Inhalts-Hash, dieselben Dokumentnummern).
- R² über Dokumente zweifach kreuzvalidiert (gerade gegen ungerade Dokumentnummer).
- Schlüsselpositionen s ≥ 1 und Query-Positionen t ≥ 32, wie bei den starken Links. Ein
  starker Link hat ein Attention-Gewicht von mindestens 0,3, mit s ≥ 1 und t ≥ 32.
- Selbstprüfung des Adapters bestanden:
  - relative Abweichung des Attention-Outputs 6,7e-6, Grenze 2e-4;
  - Einhängen 0;
  - KL nativ gegen eingehängt 6,1e-9, Grenze 1e-6.
- CPU, 11 033 s.
- Rechnung: `characterize.py` mit dem korrigierten Abstandsmodell als Patch. Der Codestand
  und die Hashes stehen in `checks/charakterisierung/README.md`. Gespeichert wurden auch die
  Rohstatistiken: Summen je Abstand und je Schlüsselposition, Quadratsummen, Dokumente je
  Teil.
- Aus den Rohstatistiken ist die Wahl mit einem eigenen Skript nachgerechnet
  (`checks/charakterisierung/choose_layer_v3.py`). Es gibt dieselben R² wie die Tabelle
  (größte Abweichung 0) und dieselbe Wahl. Die Nachrechnung über das Paket
  (`python -m dauerfeuer.characterize heads.json raw_stats.npz`) steht noch aus. Sie folgt,
  sobald die Integration des korrigierten Modells in `characterize.py` abgenommen ist.

## Regel, kurz

- Positionell: Der relative Abstand erklärt mindestens die Hälfte der Varianz der je Query
  zentrierten Logits (R² ≥ 0,50, Modell f(t − s) + g(t)).
- Inhaltlich: Abstand und absolute Schlüsselposition zusammen erklären höchstens 10 %
  (R²_pos ≤ 0,10, Modell f(t − s) + a(s) + g(t)).
- Kandidaten: die Schichten 6 bis 17.
- Gewählt wird das größte min(positionell, inhaltlich). Bei Gleichstand entscheiden zuerst
  mehr starke Links, dann die frühere Schicht.

## Alle Schichten

| Schicht | Kandidat | positionell | inhaltlich | gemischt | min | starke Links je 1 000 Tokens (Summe über Heads) | max. R² | min. R²_pos |
|---|---|---|---|---|---|---|---|---|
| 0 |  | 7 | 0 | 9 | 0 | 2124 | 0,87 | 0,15 |
| 1 |  | 4 | 1 | 11 | 1 | 4000 | 0,55 | 0,03 |
| 2 |  | 2 | 0 | 14 | 0 | 2900 | 0,84 | 0,11 |
| 3 |  | 3 | 0 | 13 | 0 | 4926 | 0,76 | 0,15 |
| 4 |  | 2 | 0 | 14 | 0 | 5010 | 0,90 | 0,10 |
| 5 |  | 15 | 0 | 1 | 0 | 11097 | 0,90 | 0,46 |
| 6 | ja | 7 | 0 | 9 | 0 | 6652 | 0,83 | 0,11 |
| 7 | ja | 5 | 2 | 9 | 2 | 7745 | 0,81 | 0,06 |
| 8 | ja | 7 | 3 | 6 | 3 | 5889 | 0,80 | 0,00 |
| 9 | ja | 6 | 3 | 7 | 3 | 6627 | 0,81 | 0,05 |
| 10 | ja | 5 | 5 | 6 | 5 | 9271 | 0,73 | 0,02 |
| 11 | ja | 5 | 4 | 7 | 4 | 9832 | 0,63 | 0,02 |
| 12 | ja | 3 | 0 | 13 | 0 | 7342 | 0,74 | 0,14 |
| 13 | ja | 2 | 0 | 14 | 0 | 9574 | 0,67 | 0,11 |
| 14 | ja | 2 | 0 | 14 | 0 | 9449 | 0,63 | 0,13 |
| 15 | ja | 8 | 2 | 6 | 2 | 9449 | 0,75 | 0,08 |
| 16 | ja | 2 | 3 | 11 | 2 | 9193 | 0,70 | 0,09 |
| 17 | ja | 3 | 3 | 10 | 3 | 10402 | 0,75 | 0,09 |
| 18 |  | 0 | 8 | 8 | 0 | 10526 | 0,36 | -0,01 |
| 19 |  | 0 | 5 | 11 | 0 | 9831 | 0,45 | 0,03 |
| 20 |  | 1 | 8 | 7 | 1 | 11516 | 0,63 | 0,01 |
| 21 |  | 2 | 6 | 8 | 2 | 11660 | 0,61 | 0,01 |
| 22 |  | 2 | 7 | 7 | 2 | 12486 | 0,69 | 0,02 |
| 23 |  | 4 | 2 | 10 | 2 | 12745 | 0,63 | 0,04 |

Schicht 10 erreicht min = 5. Die nächsten Kandidaten sind Schicht 11 mit 4 und die Schichten 8,
9 und 17 mit 3. Keine Schicht außerhalb der Kandidaten kommt über 2. Die Ersatzregel über
Quartile war nicht nötig.

Die späten Schichten 18 bis 22 haben viele inhaltliche Heads, aber höchstens zwei
positionelle. Schicht 5 ist fast ganz positionell (15 von 16 Heads).

## Schicht 10, Head für Head

| Head | Klasse | R² (Abstand) | R²_pos | R²_key | Vorgänger | eigene Position | Senke (Position 0) | starke Links je 1 000 Tokens | Anteil Abstand 1 an starken Links |
|---|---|---|---|---|---|---|---|---|---|
| 0 | inhaltlich | 0,029 | 0,023 | 0,015 | 0,001 | 0,003 | 0,393 | 778,1 | 0,00 |
| 1 | positionell | 0,716 | 0,718 | 0,410 | 0,155 | 0,085 | 0,182 | 584,2 | 0,26 |
| 2 | gemischt | 0,331 | 0,328 | 0,246 | 0,031 | 0,031 | 0,313 | 395,3 | 0,03 |
| 3 | inhaltlich | 0,019 | 0,016 | 0,003 | 0,001 | 0,004 | 0,424 | 805,8 | 0,00 |
| 4 | inhaltlich | 0,074 | 0,071 | 0,050 | 0,005 | 0,009 | 0,371 | 729,7 | 0,00 |
| 5 | positionell | 0,724 | 0,725 | 0,462 | 0,058 | 0,042 | 0,345 | 512,1 | 0,04 |
| 6 | gemischt | 0,404 | 0,401 | 0,303 | 0,018 | 0,017 | 0,341 | 530,6 | 0,01 |
| 7 | inhaltlich | 0,088 | 0,085 | 0,062 | 0,004 | 0,049 | 0,346 | 521,7 | 0,00 |
| 8 | gemischt | 0,303 | 0,305 | 0,224 | 0,011 | 0,008 | 0,395 | 822,2 | 0,01 |
| 9 | inhaltlich | 0,017 | 0,015 | 0,006 | 0,001 | 0,004 | 0,411 | 852,2 | 0,00 |
| 10 | positionell | 0,648 | 0,648 | 0,577 | 0,038 | 0,038 | 0,143 | 109,2 | 0,04 |
| 11 | positionell | 0,735 | 0,735 | 0,447 | 0,048 | 0,033 | 0,386 | 665,6 | 0,03 |
| 12 | gemischt | 0,195 | 0,192 | 0,161 | 0,008 | 0,014 | 0,307 | 377,3 | 0,00 |
| 13 | gemischt | 0,233 | 0,233 | 0,164 | 0,017 | 0,013 | 0,382 | 751,0 | 0,02 |
| 14 | positionell | 0,708 | 0,714 | 0,445 | 0,079 | 0,063 | 0,287 | 495,1 | 0,13 |
| 15 | gemischt | 0,270 | 0,268 | 0,215 | 0,016 | 0,037 | 0,268 | 340,5 | 0,01 |

Ausgabe des Laufs: `checks/charakterisierung/heads.json`.

Die Spalten „Vorgänger“, „eigene Position“ und „Senke“ geben das mittlere Attention-Gewicht auf
den Schlüssel t − 1, auf t und auf Position 0 an. Die Spalte R²_key gehört zum Modell a(s) + g(t),
das nur die absolute Schlüsselposition kennt.

Beschreibung, keine Hypothese:

- Die inhaltlichen Heads 0, 3, 4, 7 und 9 legen 35 bis 42 % ihrer Attention auf Position 0.
- Die positionellen Heads 1, 5, 10, 11 und 14 haben ein Abstandsprofil mit dem Gipfel bei
  Abstand 0 oder 1 (gemittelter zentrierter Score je Abstand, `profile.npz`). Es bleibt bis
  Abstand 23 bis 28 über der halben Höhe, bei Head 10 bis 71, und wird für weit entfernte
  Schlüssel negativ.
- Das Vorgänger-Token macht bei diesen Heads 3 bis 26 % der starken Links aus. Kein Head der
  Schicht ist ein reiner Vorgänger-Head.

## Lesart „inhaltlich“

- Für den Test, ob die Wahl an der Lesart hängt, gilt „inhaltlich“ in einer zweiten Fassung
  nur, wenn auch der Abstand allein höchstens 10 % erklärt (R² ≤ 0,10 zusätzlich zu
  R²_pos ≤ 0,10).
- Beide Fassungen wählen Schicht 10 mit denselben zehn Heads.
- Sie unterscheiden sich nur bei sieben Heads anderer Schichten. Dort liegt R² zwischen 0,100
  und 0,107, R²_pos knapp unter 0,10. Das größere Modell kann kreuzvalidiert etwas weniger
  erklären als das kleinere.
- Die Präregistrierung verwendet R²_pos ≤ 0,10 allein, wie vor dem Lauf festgelegt.

## Schichteingang

- Die Neuronen lesen den Ausgang von `input_layernorm`.
- In Schicht 10 ist \|Mittel von x\| / Effektivwert von x = 0,41, mit Summe der Beträge des
  Mittels 229. In Schicht 8 sind es 0,42 und 228.
- Gemessen auf 16 Sequenzen des zurückgehaltenen Stroms
  (`checks/charakterisierung/input_mean_ratio.py`).
- Der Grund für die zentrierte Eingabe der Query-Neuronen gilt also in der gewählten Schicht
  genauso (`docs/entscheidungen.md`, Abschnitt 2).
