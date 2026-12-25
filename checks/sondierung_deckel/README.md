# Sondierung: Hält der Deckel, und verstummen die Query-Neuronen?

Zwei kurze CPU-Läufe auf dem echten Modell (Pythia-410m, Schicht 8, Seed 0). Sie haben zwei
Entscheidungen begründet: den Straight-Through-Gradienten über die Voraktivierung und die
zentrierte Eingabe der Query-Neuronen (`docs/entscheidungen.md`, Abschnitt 2). Sie sind keine
Ergebnisse des Experiments: kurze Läufe, ein Seed, kleine Batches, wenige zurückgehaltene
Sequenzen.

## Aufbau (beide Läufe)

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

Die Skripte liefen gegen den Paketstand von Commit `e0e1979`. Damals zentrierte
`build_student` noch nicht, deshalb zentriert `cap_probe2.py` selbst (`centre_q`). Mit dem
heutigen Paket zentriert schon `build_student`. Die Varianten „ohne Zentrierung“ brauchen
dann einen Student mit Zentrum null.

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
