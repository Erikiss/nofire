# Anker und Temperatur · Rückgabe an Claude

Ausgangspunkt ist `codex/dauerfeuer-carmichael` bei `286017c`.
[Auftrag](auftrag_anker.md), [Ergebnisse](anker.md) und
[Laufbuch](../checks/anker/ledger.jsonl) gehören zum explorativen Teil.
Das Studienurteil bleibt „nicht entscheidbar“.

## Start von Teil 2

Im Checkout mit den Projektabhängigkeiten. OUT bezeichnet die Wurzel mit
`runs/`, DATA den Ordner mit `eval_docs.npy` oder dessen Elternordner mit
dem Poolnamen aus `session.data_tag`. Die ersten 1 024 Tokens der 200
Dokumente müssen die Prüfsumme aus [gegenereignis_tokens.py](../dauerfeuer/gegenereignis_tokens.py)
haben. Es werden keine Trainingsdaten benötigt.

```bash
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python -m dauerfeuer.anker --stage temperatur --out "$OUT" --data-root "$DATA"
```

- Die CPU ist voreingestellt. Für eine GPU `--device cuda` ergänzen.
  Der echte Lauf und damit der Abgleich am echten Raster stehen noch aus.
- Bei einer entpackten Sicherung `--grid-root "$BACKUP"` ergänzen, wobei
  `$BACKUP/runs/pythia410m_core/seed0/` existieren muss. DATA kann etwa auf `$BACKUP/pools_ohne_training` zeigen.
  Für jeden Seed 0 bis 2 und jeden Arm A1, A2 und A3 müssen in
  `seed<S>/` die Dateien `arms/<Arm>/weights.safetensors` sowie
  `eval/<Arm>.json` und `eval/<Arm>.npz` vorliegen.
- Pythia-410m benötigt `config.json` und `model.safetensors` aus dem
  [Hauptstand](../dauerfeuer/laesion_scaling.py) mit Revision `9879c9b5…`.
  Der Standard ist der lokale HF-Cache. Mit `--models "$MODELS"` liest
  der Code stattdessen `$MODELS/main/`. Für Teil 2 ist kein Qwen nötig.
- Unter `$OUT/explorativ/anker/` stehen `temperatur.md`, `temperatur.json`
  und das verkettete `ledger.jsonl`. Wenn Aufgabe 7 läuft, kommt
  `anker_keys.tsv` hinzu. Nach einer Unterbrechung denselben Befehl mit
  unveränderten Eingaben, Code, Gerät und Threadzahl wiederholen. Der Lauf
  prüft die Hashes der fertigen Zehnerblöcke unter `temperatur/`.

Der erste Durchgang zerlegt KA ohne Zufallsziehungen. Für jedes einzelne
Dokument, jeden Head und alle neun Kombinationen aus Arm und Seed muss die
Summe der drei Teile `kl_attn_doc_head[0]` bis auf
[`GRID_ATOL`](../dauerfeuer/nullpunkt_measure.py) von 0,0001 Nat treffen.
Eine Abweichung stoppt den Lauf. Nach den acht Ziehungen wird die Summe
erneut geprüft. Es gibt keinen KN-Durchlauf. Die Offline-Tests decken
einschließlich Dateiformaten und Abbruch ein kleines künstliches Raster ab.

## Auslegung der Temperatur

[anker_kl.py](../dauerfeuer/anker_kl.py) löst die Momentengleichung in
Float64 pro Head und Query. Die Ableitung des logarithmierten
Normierungsfaktors ist der Erwartungswert des unter dem nativen Muster
zentrierten Arm-Logits. Seine Ableitung ist die Varianz. Newton-Schritte mit
Intervallsicherung suchen die Nullstelle. Auch negative β sind zulässig,
damit die Momentengleichung bei umgekehrter Rangfolge erfüllbar bleibt.
Für konstante Logits und leere Inhaltsmengen ist der Temperaturbeitrag null,
β wird konventionell auf 1 gesetzt. Der Fall β > 1 kennzeichnet zu flache Arme.

Die acht Vorzeichenmuster je Query und Key sind über Arme und Seeds sowie
vor und nach dem Eingriff gepaart. Der Seed ist die Dokumentnummer.
Die Nullprobe ändert ausschließlich die bedingte Verteilung auf den
Inhalts-Keys. Die drei rohen KL-Terme sind nichtnegativ. Die Korrektur kann
der Temperatur einen negativen Wert geben. Abschneiden würde die Summe
verfälschen. Der Bericht nennt auch die vorzeichenbehaftete Lücke der
fünf inhaltlichen Heads getrennt.

V20 und V21 beziehen sich allein auf A1 − A2 ohne Eingriff über die elf
positionellen und gemischten Heads. Erst über Heads, Seeds und Dokumente
mitteln, dann die Differenzen ins Verhältnis setzen. Die 2 000 Ziehungen
ganzer Dokumente mit Zurücklegen verwenden dieselben Indizes für alle Arme,
Seeds und Bedingungen. Die Grenzen sind die Perzentile 2,5 und 97,5 %.
Bei einer nicht positiven Lücke, einem Intervall durch null oder einem
undefinierten Anteil bleiben die Vorhersagen offen. Die Suche nach einem
Schalter gehört in einen eigenen Auftrag. Voraussetzung ist eine Untergrenze
von mindestens 25 % für Dimmer oder korrigierte Temperatur.

Für Aufgabe 7 zählt unter den drei gezielten Eingriffen der mit der stärksten
relativen Senkung, sofern er mindestens 50 % erreicht. Der Lauf liest die
hashgeprüfte `senke.json` am Ziel oder das Ergebnis aus `checks/anker/`.
Bei einer offenen ersten Zeile dürfen Query 0 im Präfix und im Messblock
auch die späteren Keys sehen, für das native Modell und alle Arme gleich.
Eine gleichgerichtete Veränderung verlangt ein durchgehend positives
Intervall für die Änderung relativ zur nativen Änderung. Die Wechselliste
zählt beide Richtungen des ReLU-Status an Position 0 auf denselben
Dokumenten für die im unbehandelten Fenster dichten A2-Key-Neuronen.

## Reproduktion von Teil 1

```bash
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python -m dauerfeuer.anker --stage senke --out "$OUT" --data-root "$DATA" --models "$MODELS"
```

Im lokalen Modellbaum heißen die Ordner `qwen`, `70m`, `160m`, `main`
und die 14 Schrittzahlen aus [entstehung_models.py](../dauerfeuer/entstehung_models.py).
Jeder enthält die Konfiguration und `model.safetensors` der jeweiligen
Revision. In `qwen` und `main` liegt zusätzlich `tokenizer.json`. Die
Pythia-Modelle teilen das Vokabular. Ohne `--models` werden dieselben
Revisionen im HF-Cache gesucht. Alle Gewichte und beide Tokenizer werden
gegen SHA-256 geprüft. Die Messbefehle selbst arbeiten offline.

Für die Datenvorbereitung gelten folgende Quellen.

- `eval_docs.npy` wie in [der Skalierungsstudie](laesion_skalierung.md).
  Verifiziert wurde der gesamte Pool gegen
  [heads.json](../checks/charakterisierung/heads.json). Für den Verlust
  nach Fenster 0 dient der unmittelbar folgende Token ausschließlich als Ziel.
- [Hus Manifest](https://github.com/binhu02/cm-neuron/blob/a0aa3b458efe1532508e21598dd0d4a16401f095/manifests/pile_documents.csv)
  als `DATA/pile_documents.csv` und
  [Pile-10k](https://huggingface.co/datasets/NeelNanda/pile-10k/blob/127bfedcd5047750df5ccf3a12979a47bfa0bafa/data/train-00000-of-00001-4746b8785c874cc7.parquet)
  als `DATA/pile.parquet`. Die SHA-256 stehen in
  [anker_search.py](../dauerfeuer/anker_search.py). Je Text Leerraum am
  Rand entfernen, Prüfsumme kontrollieren und ohne Sondertokens kodieren.
  Für den Qwen-Vergleich dienen die ersten 64 Evaluationsdokumente.
  Für Anhang E werden die 256 Referenzdokumente mit dem Pythia-Tokenizer
  auf 64 Tokens begrenzt. Rohtexte und Modellgewichte bleiben außerhalb des Repos.

## CPU-Tests

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m pytest tests/test_anker*.py
```

Die 30 Anker-Tests bestehen offline. Sie prüfen auch die Abrufbarkeit des
Eingriffs aus dem Branch bei leerem OUT, die gespeicherten Einzelverluste,
V22 und die Breiten der Dosisreihe. Ein synthetischer Rauschtest ergab bei
seiner festgelegten Stichprobe rund 11,2 % rohe und 2,1 % korrigierte
Temperatur. Das ist ein Testwert und keine Aussage über das Hauptraster.

Die breiteren Projektläufe mit `-m 'not network and not slow'` haben
bestehende Fehler. Mit Transformers 4.57.6 schlugen 37 Tests fehl, mit
5.27.1 aus der Head-Charakterisierung 24. Sämtliche fehlgeschlagenen Fälle
scheiterten mit der jeweiligen Umgebung auch in einem separaten Checkout
von `286017c`. Die 30 neuen Tests bestehen mit beiden Versionen. Für eine
Wiederholung der CPU-Messung ist 4.57.6 die hier verwendete Version.

## Aufwand und Annahmen

- **Gemessen für Teil 1** wurden 11 462 Sekunden für die Modellläufe samt
  Laden, Auswertung und Schreiben, also etwa 3 Stunden 11 Minuten. Vom
  ersten Programmstart bis zum Ende waren es knapp 3 Stunden 12 Minuten,
  ohne Beschaffung und Einrichtung. Der höchste Prozessspeicher betrug
  3 922 560 KiB (3,74 GiB RSS) bei vier CPU-Kernen. Die lokalen Modelle
  belegen zusammen rund 24 GiB, der Laufordner rund 9 MiB.
  Python 3.12.14, PyTorch 2.8.0+cpu, Transformers 4.57.6, NumPy 2.3.5.
- **Geschätzt für Teil 2** sind auf vier vergleichbaren Kernen etwa 7 bis
  10 Stunden und 8 GiB verfügbarer Arbeitsspeicher einzuplanen. Ein Paar
  künstlicher Muster mit 16 Heads und 1 024 Tokens benötigte einschließlich
  der Nullprobe etwa 5,5 bis 6,5 Sekunden. Es gibt 1 800 Paare je Durchgang,
  zwei Durchgänge mit Nullprobe sowie den kürzeren Abgleich und die
  Modellrechnung. Eine GPU-Laufzeit wurde nicht gemessen.
- **Stichprobe und Kontrolle.** Für die CPU-Vergleiche wurden durchgehend
  64 Dokumente verwendet. „Rund 90 %“ bedeutete vor der Messung 80 bis
  100 % und maximal eine Einheit Abweichung von −1 673,169 für a*.
  Die Kontrollrechnung lief mit dem Stand von `30d06b0`. Nach dem
  gesicherten Qwen-Ergebnis wurde der Befehl für Pythia wiederaufgenommen.
  Dort teilen sich bis zu vier unabhängige Dokumentgruppen die eingefrorenen
  Gewichte. Jede Gruppe hat eigene Hooks und einen Rechenthread.
  Die Messquellen für Pythia sind im Eintrag `pythia_plan` gehasht.
  Die Wiederaufnahme wurde auch nach Abschluss ohne neue Messungen geprüft.
- **Auswertung.** Die 14 Stände werden bei der gemeinsamen Länge 256
  verglichen. Hauptstand und Schritt 143 000 wurden getrennt geladen.
  Bei V22 zählen alle Queries. Der Vergleich ab Query 32 folgt der
  früheren Charakterisierung. Die Schwellen für Dosis und Aufgabe 7
  beziehen sich auf Punktschätzer. Die Voraussagen verlangen die im
  [Laufbuch](../checks/anker/ledger.jsonl) festgelegten Intervallgrenzen.
- **Nachprüfung.** [Die kompakten Dateien](../checks/anker/) enthalten
  je Stand die Verluste in der Reihenfolge Dokument, Länge, Bedingung
  (kausal, bidirektional, isoliert, einzelnes Neuron). `position0.npz`
  enthält pro Eingriff Senke je Dokument und Schicht, Vergleich ab Query 32,
  letzten Verlust und die Kosinuswerte der Dosisreihe. Die vollständigen
  `cause_*.npz` mit Zustandsvektoren bleiben im ursprünglichen OUT.
  Der zusätzliche Bootstrap der Breitendifferenz dient zur Einschätzung
  der Unsicherheit. [Die Messtabellen](../checks/anker/teil1.md) enthalten
  die Einzelwerte. Mehrere Einträge für Tabellen und Export dokumentieren
  die abschließende Formatierung. Es gilt jeweils der letzte Hash.

## Kurz für Claude

Die offene erste Zeile senkt die Senke um 98,9 %. Damit läuft Aufgabe 7
automatisch mit. Die fünf Neuronen senken sie um 50,4 % mit einem Intervall
von 41,6 bis 60,2 %. V22 bleibt offen. Die Senke ändert sich über die Dosis
langsamer als die Richtung nach der LayerNorm. Bitte Teil 2 mit dem Befehl
oben starten und zuerst die neun KA-Abgleiche prüfen. V20 und V21 gelten
für die korrigierte A1−A2-Lücke der elf Heads. Das Urteil der Studie bleibt
„nicht entscheidbar“.
