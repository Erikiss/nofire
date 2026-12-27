# Adapter-Prüfung der Charakterisierung: Nachbau oder Rundung?

Anlass: Die Charakterisierung (`pythia410m_characterize`) brach auf der GPU zweimal nach 15 s
ab, an Schicht 13: Die Prüfung des nachgebauten Attention-Blocks gegen die Bibliothek ergab
eine relative Abweichung von 5,966e-04 bei einer Toleranz von 2e-4, auch mit IEEE-float32 und
MATH-Kernel (`docs/nachtrag.md`, 27.12.2026). Die Prüfung soll einen falschen Nachbau finden.
Hier steht, ob sie das in float32 tut.

Lauf: `genauigkeit.py` am 27.12.2026 auf der CPU, Pythia-410m, alle 24 Schichten, das erste
Dokument des zurückgehaltenen Stroms des Kern-Pools (1 024 Tokens). Die Kennzahl ist die der
Prüfung: max |a − b| / Mittel |b|. Ausgabe in `genauigkeit.txt`.

```
DAUERFEUER_DATA_ROOT=DATA_ROOT python checks/adapterpruefung/genauigkeit.py configs/pythia410m_core.yaml OUT
```

| Schicht | float32: Nachbau gegen Bibliothek | float32-Nachbau gegen exakt | float32-Bibliothek gegen exakt | float64: Nachbau gegen Bibliothek |
|---|---|---|---|---|
| 0 bis 9 | höchstens 1,4e-5 | höchstens 3,1e-5 | höchstens 3,1e-5 | höchstens 3,8e-14 |
| 10 (Schicht des Hauptrasters) | 7,2e-5 | 1,45e-4 | 1,95e-4 | 1,1e-13 |
| 11, 12 | 9,2e-5, 4,3e-5 | 9,9e-5, 1,2e-4 | 1,0e-4, 1,2e-4 | 1,9e-13, 1,5e-13 |
| 13 | **2,9e-4** | 4,3e-4 | 5,0e-4 | 4,5e-13 |
| 14 bis 23 ohne 16 | **3,5e-4 bis 1,2e-2** | 6,4e-4 bis 2,3e-2 | 6,2e-4 bis 2,95e-2 | höchstens 3,0e-11 |
| 16 | 1,8e-5 | 4,4e-5 | 3,4e-5 | 4,9e-14 |

„Exakt“ heißt: die Arithmetik des Nachbaus in float64 auf derselben Eingabe x.

Befund:

- In float32 verfehlt die Prüfung mit diesem Dokument die Toleranz auch auf der CPU, ab
  Schicht 13 und in allen tieferen Schichten außer 16. Wie weit float32 danebenliegt, hängt vom
  Dokument und vom Rechner ab: In der Charakterisierung vom 25.12.2026 (CPU, erstes Dokument
  des Pools der Charakterisierung) blieb die Prüfung in allen 24 Schichten unter 1,9e-5.
- Der Nachbau und die Bibliothek liegen in float32 gleich weit neben der exakten Rechnung. Die
  Bibliothek selbst weicht in Schicht 22 um 2,95e-2 ab. Was die Prüfung in float32 misst, ist
  ab Schicht 13 die Rundung.
- In float64 stimmen Nachbau und Bibliothek in allen 24 Schichten bis auf 3e-11 überein. Der
  Nachbau ist richtig.
- Ein Ausreißer-Effekt der Kennzahl ist es nicht. Das Verhältnis von Maximum zu Mittel der
  Ausgabe ist in Schicht 13 mit 11,7 kleiner als in den Schichten 0 bis 2 (Spalte `tail`).

Folge: Die Prüfung der Charakterisierung rechnet seit dem 27.12.2026 in float64
(`characterize._check_adapters`). Eine float64-Kopie des Modells läuft das Dokument, und eine
float64-Kopie jedes Adapters rechnet nach. Kennzahl und Toleranz bleiben, die Statistiken der
Charakterisierung rechnen weiter in float32. Die Selbstprüfung der Sitzung an der Schicht des
Experiments (`AttentionAdapter.self_check`) bleibt, wie sie ist: An Schicht 10 liegt die
float32-Prüfung mit 7,2e-5 unter der Toleranz.

Grenzen: ein Dokument, CPU. Warum die Rundung in den tiefen Schichten und mit diesem Dokument
so groß wird, ist nicht untersucht.
