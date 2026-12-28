# Dauerfeuer relativ zur Entropie · Teil 2 · explorativ

Der Lauf liest das abgeschlossene Hauptraster. Das Urteil „nicht entscheidbar“ aus
[`befund.md`](befund.md) bleibt unverändert. Die folgenden Definitionen und Vergleiche
sind explorativ. Die Fragen lassen sich erst mit den tatsächlichen Auswertungsdaten beantworten.

## Start

Im installierten Checkout genügt ein Befehl.

```bash
python -m dauerfeuer.entropie --out OUT --data-root DATA
```

`OUT` enthält `runs/pythia410m_core` und `runs/pythia410m_characterize`. `DATA` ist
das Verzeichnis der vorbereiteten Pools oder der Pythia-Pool selbst. Bei einer entpackten
Sicherung reicht `--out OUT` allein. Ohne `--data-root` sucht das Programm zuerst unter
`DAUERFEUER_DATA_ROOT` bzw. `OUT/data`, dann unter `OUT/pools_ohne_training`.
Es prüft den Fingerabdruck des Pools und die SHA-256 der Datei `eval_docs.npy` am Manifest.
Trainingsdaten und Trainingscheckpoints sind entbehrlich. Der erste Modellabruf erfordert
Netzzugang, falls die konfigurierte Revision noch nicht im Cache liegt.

Der Lauf nutzt eine verfügbare CUDA-GPU, sonst die CPU. Die Voreinstellung sind acht Dokumente
je GPU-Batch und zwei je CPU-Batch. `--batch-docs 1` senkt den Speicherbedarf. Alle drei Seeds
nutzen denselben nativen Durchlauf, jeweils mit eigenem Satz trainierter Gewichte.
Die 200 Dokumente ergeben 600 Fenster à 1.024 Tokens. Die Fenster starten bei 0, 512 und 1.024.
Die Ergebnisse belegen schätzungsweise 8 bis 10 GB bei 7 bis 9 % aktiven Neuronen in den
Budget-Armen. Das ist eine Platzannahme. Die genaue Größe hängt von den Aktivierungen ab.
Ein erneuter Start ersetzt die explorativen Ergebnisse. `bericht.md` wird zuletzt geschrieben.

## Definitionen für die Prüfung

- H(t) misst die Entropie der nativen Logits bei t, also nach dem Lesen des Tokens.
  Das Surprisal S(t) des gelesenen Tokens und H(t−1) stammen aus den Logits bei t−1.
  Die erste Position hat keine vorherige Vorhersage. H(t) liegt bis zur letzten Position vor.
- **Annahme zu u.** Der ungespushte Stand von Teil 1 war im Checkout nicht verfügbar.
  Als Arbeitsdefinition gilt `u(t) = (z(H(t−1)) + z(S(t))) / 2`. Mittel und Standardabweichung
  (Divisor N) beziehen sich je Offset auf alle vorhersagbaren Tokens. Eine konstante Komponente
  trägt null bei. Hohe kombinierte Unsicherheit beginnt am 70. Perzentil einschließlich
  Bindungen. Der kontinuierliche H-Vergleich, die Schriftwechsel und die KA-Analyse sind von u
  unabhängig.
- Der Seitenkanal ist der lineare Term B(Ax) vor der Rotation, ohne den statischen Bias.
  Die Menge dichter Neuronen folgt `evaluate._evaluate`. Pro Seed, Arm, Head und Seite gilt
  die **gespeicherte** Feuerrate aus Fenster 0, nach Umwandlung in float64 mindestens 0,20.
  Alle übrigen Neuronen des Heads gehören zur sparsamen Gruppe, auch solche ohne Feuerereignis.
- Die Antwort auf Frage 2 stützt sich auf die Differenz der aktiven Anteile, dicht minus
  sparsam, im selben Head bei jedem Token. Dadurch wird der unterschiedliche Umfang der Gruppen
  berücksichtigt. Die H-Steigung und der Unterschied zwischen den u-Gruppen messen, wie sich
  dieser Abstand mit dem Kontext ändert. Eine weitere Größe ist die Differenz der mittleren
  ReLU-Aktivierungen einschließlich der Nullen. Das ist eine eigene Operationalisierung der
  Frage nach kontextabhängigem Feuern. Eine Gleichsetzung mit Stanleys UFR wird nicht angenommen.
- **Annahme zum Schriftwechsel.** Ein Wechsel liegt vor, wenn zwei aufeinanderfolgende Buchstaben
  mit bestimmbarer Unicode-Schrift im selben Dokument verschiedenen Schriften angehören.
  Zeichen mit `Common`, `Inherited` oder `Unknown`
  und Nichtbuchstaben bleiben unberücksichtigt. Das erste Byte des neuen Buchstabens bestimmt
  das Token, auch bei geteiltem UTF-8. Mehrere Wechsel im selben Token zählen einmal. Die
  Zuordnung verwendet ausschließlich Text. Verglichen wird t mit t−1 im selben Fenster,
  mit möglichst langem linken Kontext. Bei weniger als 30 Paaren oder weniger als 10
  Dokumenten mit Paaren bleibt Frage 3 offen. Diese Mindestmenge ist eine Annahme.
- Für Frage 4 wird KL(nativ ‖ A1) − KL(nativ ‖ A2) je Query und Head neu berechnet.
  Für den Abgleich dienen die über Heads gemittelten Werte `kl_attn_tok` des Hauptrasters,
  soweit vorhanden. Auch die neu berechneten Werte für S(t) und H(t−1) werden mit den Werten
  in `baselines.npz` verglichen, falls diese vorliegen. Die Terzile folgen
  `collect.tercile_labels`. Die gemeinsame Regression
  auf H(t−1) und S(t) trennt ihre linearen Zusammenhänge. Ein zweites Modell nimmt H(t)
  hinzu. Die Aufteilung des beobachteten Anstiegs zwischen den Surprisal-Terzilen verwendet
  je Prädiktor dessen Steigung mal die Differenz seiner zentrierten Mittelwerte zwischen
  oberem und unterem Terzil. Der Rest enthält auch Unterschiede zwischen Dokumenten
  und Positionsbereichen. Das ist eine beschreibende Zerlegung.
- Alle Steigungen lassen je Dokument und Positionsbereich einen eigenen Achsenabschnitt zu.
  Die Bereiche sind [0, 32), [32, 128) und [128, 1.024). Mittelwerte und Terzile gewichten
  Tokens gleich. Head-Mittel gewichten die verfügbaren Heads gleich. Für Vergleiche innerhalb
  eines Heads müssen beide Gruppen Neuronen enthalten.
- **Explorative Unsicherheit.** 2.000 Ziehungen ganzer Dokumente mit Zurücklegen, Startwert 0
  aus der Konfiguration, 95-%-Perzentilintervalle. `--reps` ändert die Zahl der Ziehungen.
  Für alle Arme, Seiten und Heads werden dieselben Dokumente gezogen. Mittelwerte, Steigungen,
  Differenzen und die Zerlegung werden je Ziehung neu berechnet. Masken, Standardisierung und
  Quantilgrenzen bleiben fest. Fehlende Gruppen oder singuläre Anpassungen ergeben keinen
  Schätzwert. Intervalle verwenden die gültigen Ziehungen. Keine Korrektur für Mehrfachvergleiche.

## Dateien unter `OUT/explorativ/entropie/`

| Datei | Inhalt |
|---|---|
| `bericht.md` | Deutscher Bericht je Seed, Schwerpunkt Offset 0 und eindeutige Wechsel im ganzen Dokument |
| `summary.json` | Ergebnisse aller Offsets und Seeds, Head-Klassen, Schätzwerte mit Intervallen und Anzahl gültiger Ziehungen, Prüfsummen und Laufzeit |
| `seed<S>_masks.npz` | Boolesche Masken `A2_q`, `A2_k`, `A2dense_q`, `A2dense_k` mit Achsen Head und Neuron |
| `offset<O>/native.npz` | `h`, `prior_h`, `surprisal`, `u`, `high_u`, `switch`, `switch_pair` mit Achsen Dokument und Fensterposition. `switch_pair` markiert die deduplizierten Paare. |
| `offset<O>/seed<S>.npz` | Messungen je Dokument, Fensterposition und Head. Absolute Position = O + Fensterposition. Dokumente folgen der Reihenfolge von `eval_docs.npy`. |

In den Seed-Dateien stehen `ka_gap`, die Pfadnormen (etwa `A4r2_q_norm`) und die Zahl der
aktiven Neuronen (etwa `A1_k_count`). A2 und A2dense enthalten auch `dense_count`,
`sparse_count`, `dense_mean` und `sparse_mean` je Seite. Ein Mittelwert für eine leere
Gruppe ist NaN. Die eindimensionalen Felder `neuron` und `relu` speichern die einzelnen
positiven Aktivierungen ohne Rundung. Sie folgen den Zeilen von `count` in C-Reihenfolge,
je Zeile aufsteigend nach Neuronenindex. Ein Beispiel für ein einzelnes Token und einen Head
in der Datei von Seed 0, Offset 0, steht hier.

```python
from pathlib import Path
import numpy as np

root = Path("OUT/explorativ/entropie")
with np.load(root / "offset0/seed0.npz") as data:
    counts = data["A2_q_count"]
    row = np.ravel_multi_index((7, 42, 3), counts.shape)  # document, token, head
    start = counts.ravel()[:row].sum()
    span = slice(start, start + counts.ravel()[row])
    active = data["A2_q_neuron"][span]
    values = data["A2_q_relu"][span]
with np.load(root / "seed0_masks.npz") as masks:
    dense = masks["A2_q"][3, active]
```

Die CPU-Tests laufen mit `python -m pytest tests/test_entropie*.py` ohne Modellabruf.
