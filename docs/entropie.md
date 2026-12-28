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

## Was die beiden anderen Repos beitragen

Für die explorativen Kontrollen wurden die öffentlichen Kataloge mit den Lesefunktionen
`neuron_atlas.catalog.Catalog.build` und `nc_interface.catalog.Catalog.from_index` geprüft.
Die Einträge liefern Hypothesen über beobachtbare Kontexte. Die Auswertung selbst braucht
weder die Kataloge noch die anderen Checkouts.

| Quelle | Fundstelle | Verwendung |
|---|---|---|
| Interface-Neuron-Atlas-by-GoodFire-AI, `6f9e080`, Qwen3.6-35B-A3B | Release `2026-11-09-082204`, `subcircuit_modes_index.json`, Pol `L24_E169_N160__pos`, Modus 4 (ab 0) | Doppelpunkt vor einem Namen in Originalschrift, einer von mehreren beschriebenen Kontexten |
| Derselbe Atlas | Pol `L36_E102_N310__pos`, Modus 0, und `experiments/svd_tail/fongbe_byte_routing.py` | Vorhersage innerhalb eines Mehrbytezeichens |
| neuron-communities, `31b1720`, Llama-3.1-8B | Release `2026-11-12-4c7e9dd`, `index.json`, Community `212167` bei γ = 256 | Wahl der Schrift nach einer Sprachangabe |
| neuron-communities, `31b1720` | `neuron_communities/graph/census.py` | Kontrolle der Häufigkeit beim Vergleich von Neuronen |

**Frage 2 bei gleicher Gesamtaktivität.** Das Curveball-Verfahren in Neuron Communities
erhält die Anzahlen pro Prompt und pro Neuron beim Mischen von Zuordnungen. Hier übernehmen
wir eine Teilidee. Für jeden Head und jede Seite fassen wir Tokens nach Dokument,
Positionsbereich und exakter Gesamtzahl aktiver Neuronen zusammen. Innerhalb dieser Gruppen
schätzen wir, ob sich das Feuern bei steigender Entropie zu den dichten Neuronen verschiebt.
Eine zweite Regression verwendet den Indikator für hohes u. Die Gruppen müssen Variation
im jeweiligen Prädiktor haben. Die Menge der einbezogenen Heads bleibt je Vergleich beim
Bootstrap fest. Fehlt bei einer Ziehung für einen dieser Heads die Variation, entfällt die
Ziehung für das Head-Mittel. Der Vergleich beschreibt die Aufteilung bei gegebener Summe.
Er kann durch diese Bedingung selbst beeinflusst sein. Es findet keine Zufallsmischung statt.

**Frage 3 bei intakten Zeichengrenzen.** Liegt direkt vor oder nach dem Wechsel-Token eine
Grenze innerhalb eines UTF-8-Zeichens, schränkt das die gültigen nächsten Bytes ein.
Wir berichten das Ergebnis für alle Wechsel und zusätzlich ohne diese Paare.
Innerhalb der zweiten Auswahl prüfen wir, ob die Veränderung am Wechsel mit einem schon
sichtbaren ASCII-Doppelpunkt anders ausfällt als ohne. Wir gehen vom Beginn des Tokens im
Fenster nach links, überspringen nur Leerzeichen und Tabulatoren und stoppen an Sondertokens.
Ein Doppelpunkt im Wechsel-Token selbst zählt nicht. **Annahme** ist, dass diese Bedingung
einen Teil der angekündigten Wechsel erfasst. Sie kann auch in Code oder Listen zutreffen.
Beide Teilgruppen müssen jeweils die Mindestmenge erreichen, bevor wir die Differenz der
beiden Veränderungen mit gemeinsam gezogenen Dokumenten schätzen. H bestimmt keine Auswahl.

**Frage 4 auf Qwen.** Die Atlas-Vorbereitung (`11a0240`, `docs/attention_experiments.md`)
nennt auch Qwen3-1.7B in derselben Revision wie `configs/qwen3_calibration.yaml` und
`configs/qwen3_arm2.yaml`. Wenn beide Läufe unter `OUT/runs` vorliegen, liest das Programm
jeweils die nativen Baselines sowie die Auswertung von A1 bzw. A2 in Seed 0 mit den
zugehörigen JSON-Dateien. Es prüft Konfigurationen, Dokumente, Positionen, Prüfsummen
und native Messwerte (angenommene maximale Abweichung 0,0001 Nat). Fehlende oder
inkonsistente Eingaben lassen den Qwen-Vergleich offen. Die drei Fenster von Schicht 12
bekommen eigene Terzile, Regressionen auf H(t−1) und S(t) und eine eigene Zerlegung.
Die gespeicherte KA ist über Query-Heads gemittelt. Das letzte H(t) fehlt in den Baselines.
Deshalb entfallen das dritte Regressionsmerkmal und die Auswertung nach Head-Klasse.
Es gibt keinen weiteren Modelldurchlauf und keine Paarung von Pythia- und Qwen-Tokens.

**Grenze des Transfers.** MLP-Koordinaten des Atlas und der Llama-Communities
bezeichnen andere Größen als die gelernten Q/K-Neuronen. Auch für Qwen3-1.7B kann man
eine MLP-ID keinem dieser Neuronen direkt zuweisen. Für eine Ausrichtung nach
[Plato’s Key, Abschnitt 3](https://arxiv.org/html/2612.33762v1#S3) bräuchte man
Residualzustände beider Modelle für dieselben Texte an abgeglichenen Tokenpositionen.
Eine auf separaten Beispielen gelernte Abbildung müsste auf zurückgehaltenen Texten
durch Einsetzen der Zustände ins Zielmodell gegen Kontrollen geprüft werden.
Die beiden Kataloge enthalten keine solchen Zustandspaare. Der Lauf nimmt keine
Ausrichtung vor und trifft keine Aussage über die Aktivierung dieser Llama-Neuronen.

## Dateien unter `OUT/explorativ/entropie/`

| Datei | Inhalt |
|---|---|
| `bericht.md` | Deutscher Bericht je Seed, Schwerpunkt Offset 0 und eindeutige Wechsel im ganzen Dokument |
| `summary.json` | Ergebnisse aller Offsets und Seeds, Head-Klassen, Schätzwerte mit Intervallen und Anzahl gültiger Ziehungen, Prüfsummen und Laufzeit |
| `seed<S>_masks.npz` | Boolesche Masken `A2_q`, `A2_k`, `A2dense_q`, `A2dense_k` mit Achsen Head und Neuron |
| `offset<O>/native.npz` | `h`, `prior_h`, `surprisal`, `u`, `high_u`, `switch` mit Achsen Dokument und Fensterposition. `switch_pair` markiert die eindeutigen Paare, `switch_complete` davon die mit intakten Zeichengrenzen, `switch_colon` deren Teilmenge mit vorherigem Doppelpunkt. |
| `offset<O>/seed<S>.npz` | Messungen je Dokument, Fensterposition und Head. Absolute Position = O + Fensterposition. Dokumente folgen der Reihenfolge von `eval_docs.npy`. |

In `summary.json` stehen die zusätzlichen Ergebnisse unter `seeds.<S>.windows.<O>.fixed_count`,
`seeds.<S>.switch.groups`, `seeds.<S>.switch.colon_minus_other` und `qwen`.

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
