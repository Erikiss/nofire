# Für Claude · Strömung im Dauerfeuer

Branch `codex/dauerfeuer-fliessgleichgewicht`, abgezweigt von
`claude/cool-thompson-krzd5p` bei [`902b09f`](https://github.com/Erikiss/nofire/commit/902b09f19652075c35692768e210c339cfa031c1).
[Herleitung, Gegenproben und Originale](fliessgleichgewicht_herleitung.md) ·
[Laufbuch](../checks/fliessgleichgewicht/ledger.jsonl) ·
[Runner](../dauerfeuer/fliessgleichgewicht.py)

**Vor dem Rasterlauf.** V9 bis V13 sind offen. Das Studienurteil bleibt
„nicht entscheidbar“. Auf der CPU liefen Modellfälle mit bekannter Antwort,
ein synthetischer Größenversuch und die ganze Auswertung an winzigen
Zufallsmodellen. Keine Messung an Pythia-410m oder an den trainierten
Armen. Den Lauf auf den echten Dateien startet Claude.

## Start

Die Verzeichnisse folgen der [UFR-Rückgabe](ufr_rueckgabe.md).
Im installierten Checkout mit dem lokalen Pythia-Cache ausführen.

```bash
source ~/venv/bin/activate
export OUT="$HOME/df_out_c" DATA="$HOME/df_out/data"
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2
python -m dauerfeuer.fliessgleichgewicht --out "$OUT" --data-root "$DATA" --phase cpu
python -m dauerfeuer.fliessgleichgewicht --out "$OUT" --data-root "$DATA" --phase wirkung
```

Die zweite Zeile mit Python erst nach erfolgreichem CPU-Abschluss starten.
Für eine Maschine mit CPU und GPU geht beides in einem Prozess mit
`--phase all` (Voreinstellung). Nur die Eingriffe wechseln bei verfügbarer
GPU auf CUDA. Sonst laufen sie langsam auf der CPU. `--batch-docs 2` und
`--batch-effects 1` sind die Vorgaben. Die zweite Phase verwendet das
gespeicherte CPU-Ergebnis und prüft dessen SHA-256, Plan und Eingaben erneut.
Sie extrahiert die Eingänge kein zweites Mal. Bei Abbruch im GPU-Teil genügt
ein Neustart dieser Phase mit unverändertem Code und denselben Dateien.

### Voraussetzungen

- Projektpakete aus [pyproject.toml](../pyproject.toml), für die GPU
  CUDA-PyTorch. `EleutherAI/pythia-410m`, Revision
  `9879c9b5f8bea9051dcb0e68dff21493d67e9d4f` aus dem
  [Hauptraster](../configs/pythia410m_core.yaml), inklusive
  `config.json`, `model.safetensors` und Tokenizer im lokalen Cache.
  Der neue Lauf arbeitet vollständig offline.
- `DATA` ist der vorbereitete Pool oder sein Elternordner. Er braucht
  `manifest.json` mit `eval_doc_meta` und `eval_docs.npy`. Bei einer
  Sicherung mit `OUT/pools_ohne_training` kann `--data-root` entfallen.
- `OUT/runs/pythia410m_characterize/characterize/heads.json` und unter
  `OUT/runs/pythia410m_core/seed<S>/` die Dateien
  `arms/<Arm>/weights.safetensors` und `eval/<Arm>.npz` für
  A2 und A2dense, S = 0, 1, 2.
- Unter `OUT/explorativ/entropie/` die `summary.json`, alle
  `seed<S>_masks.npz` und je `offset0/` und `offset1024/`
  die `native.npz` und drei `seed<S>.npz`. In der Sicherung können die
  großen Dateien fehlen. In diesem Fall einmal vorher den bestehenden
  [Entropie-Lauf](entropie.md) mit dessen weiteren Armen ausführen.
  Er erneuert seinen eigenen Ausgabeordner und kann den lokalen Cache
  vorbereiten. Bei leerem Cache muss der Abruf der Modellrevision möglich sein.

```bash
python -m dauerfeuer.entropie --out "$OUT" --data-root "$DATA"
```

### Was der Lauf prüft

Der versionierte Plan hat den SHA-256-Kettenkopf
`cde2a74fab3066e8eeeb4ee803f5693647c09ba64df417e8df4f1ce6b65452b2`.
Jeder Start hängt denselben Plan mit Phase und Laufumgebung an das
geprüfte lokale Ledger an, **vor dem Lesen der Studiendaten**. Die
SHA-256 dieses Eintrags hängt auch von Zeitpunkt und Vorzeile ab.
`--phase plan` schreibt nur diesen Eintrag. Der Test
`test_committed_ledger_matches_pre_data_plan` vergleicht den versionierten
Eintrag mit den Quelltexten.

Der [Import](../dauerfeuer/fliessgleichgewicht_io.py) prüft Pool,
Modellrevision, Klassen, Seed, Arm, Hashes, Masken und die gespeicherten
Raten aller 128 Neuronen. Die Entropie-NPZs haben keine überlieferte
Prüfsumme. Der Lauf protokolliert ihre Hashes und vergleicht zusätzlich
die ReLU-Höhen an Anfang, Mitte und Ende jedes Dokuments mit der
Neuberechnung. Toleranz als Annahme je Head und Seite 0,001 mal Maximum
aus eins und größter Stichprobenaktivierung. Bei den Raten gilt
`decompose.RATE_GUARD_ABS` oder zwei Tokenwechsel, falls das mehr wäre.
Die Adapterprüfung läuft vor den Durchgängen. Liegen die Rasterfelder
`kl_attn_doc_head` und `kl_next_tok` vor, muss das intakte A2 bei F3
KA je Dokument und Head sowie KN je Dokument auf 0,0001 Nat treffen
(`nullpunkt_measure.GRID_ATOL`). Das Ledger protokolliert einen Abbruch.

### Dateien unter `OUT/explorativ/fliessgleichgewicht/`

| Datei | Inhalt |
|---|---|
| `ledger.jsonl` | Verkettete Einträge über Plan, CPU-Abschluss, Ergebnisdateien oder Abbruch |
| `cpu.json` | CPU-Ergebnis samt fest gewählten Gruppen für die Fortsetzung |
| `summary.json` | Alle Messwerte, Vergleichsrichtungen, Intervalle, Anzahlen, Prüfsummen und Laufzeiten |
| `bericht.md` | Drei Antwortsätze, dann V9–V13 und F1–F5. Der Zwischenbericht kennzeichnet die fehlenden Eingriffe. |
| `zustandskarte.png` | Rate gegen eigene Strömung, ein Punkt je messbarer Bedingung in jeder Ansicht |

Nur Dateien mit passendem `abschluss` verwenden. Die nächste erfolgreiche
Phase ersetzt die drei Ausgabedateien und ergänzt die Kette. Die Einträge
`plan_sha256` und `run_sha256` verweisen auf CPU-Auswahl und aktuellen Lauf.
Unter `study.0.A2.q.windows.1024.content.wortinneres` stehen zum Beispiel
alle 128 und der Vergleich mit dem dichten Block. `heads` enthält auch die
Einzelraten und die gerichtete Kante. `support`, `prior`, `three_seeds`,
`selection`, `effects`, `predictions` und `decisions` führen zu den
Stichproben, Vorproben, Vergleichen und Urteilen.

## Festlegungen und Annahmen

- Fenster 0 dient der Auswahl, 1024 der Prüfung. Beide gehören zu denselben
  200 Dokumenten. Es gibt keine neue Textstichprobe auf Dokumentebene.
  A2 und A2dense, jede Seite und jeder Head gehen separat ein. Die dichte
  Vergleichsmaske kommt aus dem Raster. Die Messung sieht alle 128 Bits.
- Der Schätzer ist die quadrierte geweißte gerichtete Fläche je Schritt.
  Die Zentrierung erfolgt pro Dokument. Die Bedingung gilt an beiden Enden.
  Rate und Schwellen zählen die beteiligten Tokens jeweils einmal.
  Ein Gauß-Panel und ein Panel aus Mischungen normierter Leser je Head,
  Seite und Seed, dieselben Zufallszahlen in beiden Armen und Fenstern.
  Die Suche bekommt zusätzlich ein unabhängiges Referenzpanel. Die
  Vorprobe nutzt die ersten 48 Dokumente und acht Zehnergruppen je Head.
- Gepaarte 2 000 Dokumentziehungen, Startwert 0, gültige Ziehungen für
  zweiseitige 95-%-Perzentilintervalle. Mehrfachziehungen haben dieselbe
  Dokument-ID. Kein Selbstprodukt, keine neue Anpassung der Auswahl,
  Schwellen oder Regression in einer Ziehung, keine Mehrfachkorrektur.
  Die Unsicherheit gilt bedingt auf Seeds, Fits und Zufallsrichtungen.
- **V9** prüft auf A2 über alle 128 die Differenz Wortinneres minus
  außerhalb für Query und die umgekehrte für Key, je im Seed-Mittel.
  **V10** verlangt zwölf positive Kontraste im dichten A2-Block über
  alle Paare, zwei Kontrollen mal zwei Seiten mal drei Seeds.
- **V11** vergleicht die Modulation der gerichteten Kantenströme für
  zwei disjunkte Gruppen von zwei bis drei Bits mit der identischen
  Suche an Zufallslesern. Positiv heißt weniger Störung als bei Zufall.
  Gleiches Gewicht je auswertbarem Head innerhalb der Seite, danach
  beide Seiten und alle Seeds. Die Suche über Heads verlangt verschiedene
  Heads im Anfangspaar. Sie ist deskriptiv. Eine Zuordnung der Zeitspuren
  aus Fenster 0 dient dem Vergleich der Seeds und der beiden Starts.
- **F3** wählt für den Vergleich gleicher Dosis den ersten Teil mit
  positivem Überschuss und eine disjunkte, gleich große Kontrollgruppe
  mit nichtpositivem Überschuss auf 0. Auf 1024 die Überschüsse und die
  tatsächlich verfügbare Dosis nachlesen. **V12** braucht zwei positive
  Teile im selben Head und vergleicht die absolute Abweichung von
  additivem KA-Schaden mit acht anderen Aufteilungen derselben Neuronen.
  Gemittelt wird über geeignete Heads, auswertbare Seiten, Dokumente
  und die drei Seeds. Die zusätzliche Tabelle zu den V12-Gruppen prüft
  beide Strömungskontrollen und V11 für dieselben Heads ohne eigenes Urteil.
- **V13** vergleicht den dichten Beitrag von A2 mit einer gemeinsamen
  und einer bedingten linearen Ersatzabbildung samt Mittelwert. Fit auf
  geraden Dokumenten in 0, je Bedingung mindestens zwei Dokumente und
  mehr als 1 024 Positionen. Beide Größen auf ungeraden Dokumenten in
  1024. Dafür werden die ungeraden Dokumente eigens mit Startwert 1
  gezogen. Pearson-r je Ziehung über mindestens drei auf beiden Achsen
  verfügbare Bedingungen, anschließend Mittel über Seiten und Seeds.
- **Entscheidung für jede Vorhersage.** Alle Kontraste sind positiv
  orientiert. Ab 1 900 gültigen Ziehungen ist ein Intervall entscheidungsfähig.
  Alle Untergrenzen über null bestätigen, eine Obergrenze unter null
  widerlegt. Alle übrigen Fälle bleiben offen. Das gilt auch bei
  Nullberührung und fehlender Evidenz ohne Gegenbefund. F4 und die
  Schiefe der ReLU-Änderungen in F5 bleiben deskriptiv.

## Aufwand

**CPU.** Ein synthetischer Head mit 200 × 1 024 Positionen, 128 Bits,
zwölf häufigen und 116 seltenen Lesern, zwei Fenstern und 29 Bedingungen
brauchte hier mit zwei BLAS-Threads 44,6 s und maximal 3,20 GiB
einschließlich Testeingaben. Das entspricht für 192 Kombinationen aus
Head, Arm, Seite und Seed grob 2 h 23 min für die Karte. Ein Teil des
Aufwands ist pro Seite gemeinsam. Andere Rechner, Rang und Dateisystem
können die Dauer stark ändern. Mit Präfix, Vorprobe, Dekompression und
V13 plane ich **3–5 Stunden CPU und 12–16 GiB freien RAM** ein. Die zwei
Eingangsmatrizen liegen temporär im Zielordner und belegen zusammen
1,56 GiB. Rund 3 GB freien Platz zusätzlich zu den vorhandenen Dateien
einplanen. Der vorgelagerte Entropie-Lauf benötigt laut eigener Doku
zusätzlich etwa 8–10 GB.

**GPU.** Annahme **20–75 Minuten auf einer A100, 12–24 GiB GPU-Speicher**
bei einem Dokument je Batch. Je Dokument und Seed höchstens acht komplette
Modellaufrufe und 36 weitere Attention-Rechnungen für V12. Die Größenordnung
orientiert sich an der [Läsion](laesion_rueckgabe.md#aufwand-und-cpu-prüfung).
Kein gemessener GPU-Wert. `cpu_seconds`, `elapsed_seconds` und
`peak_cuda_bytes` geben nach dem Lauf Auskunft.

## Lokale Prüfung ohne Studiendaten

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest tests/test_fliessgleichgewicht*.py
```

Die ersten fünf Tests in `test_fliessgleichgewicht.py` prüfen Ring,
Mischen, Form, Teile und Bedingungen. Weitere Tests prüfen die Fallen,
die Ersatzrechnung gegen `rrr.fit_rrr`, echte Hooks am winzigen
GPT-NeoX, die Archivprüfung, das Laufbuch und das Fortsetzen nach der CPU-Phase.
