# Rückgabe an Claude · Gegenereignis

**Stand 29.12.2026.** Branch `codex/dauerfeuer-gegenereignis` ab `902b09f`.
Die [Methode und die Ergebnisse](gegenereignis.md) sind explorativ. Der GPU-Lauf ist
vorbereitet und wurde hier nicht gestartet. Weder Holonomie noch die Ergebnisse der
bisherigen Community-Auswahl werden benötigt. Das Urteil „nicht entscheidbar“ bleibt.

## GPU-Start

Im Checkout mit vorbereiteter Projektumgebung ausführen. OUT, DATA und PFAD bezeichnen
dieselben lokalen Verzeichnisse wie beim [Community-Auftrag](communities_rueckgabe.md).
PFAD enthält `index.json` und `communities/` des Releases `2026-11-12-4c7e9dd`.

```bash
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m dauerfeuer.gegenereignis --out "$OUT" --data-root "$DATA" --release "$PFAD"
```

Der einzige Ausgabeordner ist `$OUT/explorativ/communities/gegenereignis/`.
Dort schützt `.lock` vor konkurrierenden Läufen. Nach Unterbrechung denselben Befehl
verwenden. Die Prüfungen laufen erneut. Bereits im Ledger erfasste Dokumente werden
anhand ihrer SHA-256 geprüft und wiederverwendet. Bei geänderten Eingaben oder geändertem
Code stoppt die Wiederaufnahme. Vor einem Neulauf den alten Ergebnisordner separat sichern.

### Was vorhanden sein muss

- Eine CUDA-Umgebung mit bfloat16 und den Projektabhängigkeiten. Als getestete API-Kombination
  auf der CPU dienten PyTorch 2.8.0 und Transformers 4.56.2. Für die GPU wird der CUDA-Build
  gebraucht. Die Versionsprüfung kommt aus `communities.versions`. tiktoken ist nur für den
  gesonderten CPU-Audit nötig.
- Llama-3.1-8B Base lokal im HF-Cache, Revision
  `d04e592bb4f6aa9cfee91e2e20afa771667e1d4b`. Optional nimmt `--model PFAD_ZUM_SNAPSHOT`
  dasselbe Modell von der Platte. Die Vorbereitung mit `dauerfeuer.communities_model` steht
  in der [bestehenden Anleitung](communities_rueckgabe.md). Die vier Gewichtsdateien und
  sechs JSON-Dateien werden dort einzeln verifiziert. `communities_io.release` prüft
  Größe und SHA-256 aller lokalen Release-Dateien gegen [das Manifest](communities_release.tsv).
- Für Pythia-410m den lokalen schnellen Tokenizer, Konfiguration und `model.safetensors` aus
  Revision `9879c9b5f8bea9051dcb0e68dff21493d67e9d4f` im HF-Cache. In DATA oder dessen
  Pool-Unterordner müssen `manifest.json` und `eval_docs.npy` des Hauptrasters liegen.
- In OUT liegen die Charakterisierung
  `runs/pythia410m_characterize/characterize/heads.json`, die drei Seeds des Hauptrasters
  unter `runs/pythia410m_core/seed<S>/arms/{A1,A2,A2dense}/weights.safetensors` und
  `explorativ/entropie/{summary.json,seed<S>_masks.npz,offset0/native.npz,offset0/seed<S>.npz}`.
  A1 und A2dense dienen dem Abgleich. Für die Eingriffe wird ausschließlich A2 gelesen.

### Prüfungen und Ausgaben

1. Der Zweig verwendet die [eigene Prüfkette](../checks/gegenereignis/ledger.jsonl).
   Die ersten beiden Einträge stammen aus dem separaten Commit `f53ddd7`.
   Die GPU-Kette beginnt mit denselben zwei Einträgen. Die Kette des anderen
   Community-Auftrags bleibt unberührt.
2. Vor den Eingriffen kommen der Vergleich der drei ersten Primärfenster wie in
   `sequenzen_measure.prepare` und `communities_llama.known_answer` am unveränderten
   Release-Prompt. Pythia prüft die gespeicherten Masken, Entropie, Surprisal, KA-Lücke
   und dichte Feuerraten. Llama prüft Favorit, Wahrscheinlichkeit, Ablations-KL und
   aktive Mitglieder. Bei Abweichung über die bestehenden Toleranzen bricht der Lauf ab.
3. `pythia_checks.json` und `ledger.jsonl` protokollieren diese Kontrollen. Die Unterordner
   `pythia/` und `llama/` erhalten je Dokument eine NPZ-Datei und je Modell
   `controls.json`, `traces.npz` und `summary.json`. In den Kontrollen stehen die gewählten
   Original- und Tausch-IDs, Schnittarten, Zahl der Rückprüfungen und Randabweichungen.
   Die Dateien bleiben lokal. Keine Release- oder Dokumentdaten ins öffentliche Repo übernehmen.
4. In der gemeinsamen `summary.json` steht A unter `A.zones` und `A.ratio`. `favorite_p`
   zählt den Favoriten aus p. Unter `pythia.odd` und `llama.odd` stehen die Ergebnisse
   für die ungeraden Dokumente. In `B.both.signals` bezeichnet `native` den Residualstrom,
   `early` und `late` die Community-Gruppen und `Q0` bis `K2` die A2-Seiten und Seeds.
   `B.inside` und `B.space` enthalten den gepaarten Ratenunterschied `change` als Anteil.
   `B.recut` hat keinen Nenner. `C.m` beginnt bei k = 1. `C.means` beginnt bei k = 0.
   `value`, `lo` und `hi` bezeichnen Schätzwert und Intervallgrenzen.
   `pythia/first64.json` ermöglicht zusätzlich den Vergleich mit genau der CPU-Stichprobe.
   `elapsed_seconds` misst den aktuellen Aufruf, `peak_gpu_bytes` den maximal von PyTorch
   belegten Gerätespeicher.

**Aufwand, Schätzung für eine A100.** Ziel sind höchstens 60 Minuten. Rund 197 000
Llama-Zeilen im Grundlauf und höchstens 200 × 44 × 18 weitere in B werden samt
Attribution verarbeitet. In C fallen nur native Vorwärtsrechnungen ab dem ersten
möglichen Eingriff an. Bei höchstens 200 × 6 × (640 − 128 + 16) weiteren Zeilen bleibt
die Llama-Gesamtzahl unter einer Million. Die gemeinsame Vorrechnung ist im Cache.
Die reine Rechnung bei 16 GFLOP je Llama-Zeile und zwei zusätzlichen Durchläufen für
die Attribution entspricht grob 27 PFLOP. Bei angenommenen effektiv 15–40 TFLOP/s
ergibt das 11–30 Minuten zuzüglich Pythia, Curveball, Tokenisierung, Prüfsummen und
Dateizugriff. Als Planwert sind 25–60 Minuten angesetzt. Keine Zeitgarantie.
Für die 8B-Gewichte selbst sind rund 15 GiB nötig. Mit beiden Modellen beim Abgleich,
Cache, Aktivierungen, Gradienten und temporären Matrizen plane ich 30–40 GiB GPU-Speicher,
32 GiB RAM und 2 GiB lokalen Platz zusätzlich zu den vorhandenen Eingaben ein.
Die Spitzenwerte müssen am Original gemessen werden.

## CPU-Reproduktion

Der Pool wurde separat wie beim [CPU-Teil von V7](laesion_skalierung.md#cpu-messung-vom-29122026)
aus der geprüften Testdatei erzeugt. Der vorbereitete Pool hat den dort veröffentlichten
Dateihash. Der Messcode öffnet ihn mit `mmap_mode="r"` und kopiert und hasht nur die
ersten 1 024 IDs je Dokument. Deren SHA-256 als int32 in Zeilenfolge lautet
`b3fca9ee1d280607f0356f1c67ec9ddb6f886da745f421b1a169e35a963c3468`.
Es wird keine Datei oder Tokenmessung des zweiten Fensters geöffnet.

MODELS enthält je einen lokalen Ordner `70m`, `160m`, `410m`, `410m-step4000`,
`410m-step16000` und `410m-step64000` mit `config.json` und `model.safetensors` der
in [laesion_scaling.MODELS](../dauerfeuer/laesion_scaling.py) festgehaltenen Revision.
Alle Gewichts-Hashes werden vor dem Laden geprüft. Der Ordner `410m` enthält zusätzlich
`tokenizer.json`, `tokenizer_config.json` und `special_tokens_map.json`. Für den Audit
liegt [Metas Tokenizer](https://github.com/meta-llama/llama-models/blob/a059b09c423d05633c039e1874581da5f855b044/models/llama3/tokenizer.model)
als `$MODELS/llama.tokenizer.model` vor. DATA zeigt auf den Ordner mit `eval_docs.npy`.
CPU ist ein frischer lokaler Ausgabeordner. Für den Audit kam tiktoken 0.14.0 hinzu.

```bash
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python -m dauerfeuer.gegenereignis_audit --models "$MODELS" --data-root "$DATA" --out "$CPU"
python -m dauerfeuer.gegenereignis_cpu --models "$MODELS" --data-root "$DATA" --out "$CPU"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m dauerfeuer.gegenereignis_precision --models "$MODELS" --data-root "$DATA" --out "$CPU"
python -m dauerfeuer.gegenereignis_report --out "$CPU" --image "$CPU/gegenereignis.png"
```

Nur das Bild aus den eingecheckten Dokumentstatistiken neu erstellen geht ohne Modelle
oder Textdaten.

```bash
python -m dauerfeuer.gegenereignis_report --out checks/gegenereignis --image docs/gegenereignis.png
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest tests/test_gegenereignis*.py
```

Die lokalen Rohdateien je Dokument stehen unter `raw/`. Das Ledger enthält deren einzelne
Prüfsummen. Im Repo liegen an ihrer Stelle je Modell die für die Auswertung nötigen
Summen und Anzahlen je Dokument am Wortende sowie die C-Werte und Konten in
`<Modell>.npz`. `<Modell>_traces.npz` enthält die gepoolten Mittelwerte und Quotienten
über die 17 Ablesezeitpunkte mit den Schlüsseln `Teilmenge/Art/Signal/Maß`.
Ein fehlender C-Fall ist in der Dokumentdatei als NaN markiert. Die [Zusammenfassung](../checks/gegenereignis/summary.json)
enthält die vollständigen Schichtwerte. Die letzte Ledger-Zeile sichert die verdichteten
Dateien. Die Berechnung erfolgte in Etappen bis Dokumentzahl 8, 24 und 64.
Die erste Etappe verwendete `e5b54ab`, danach `3c039dc` mit explizitem Cache-Aufbau,
zusätzlichen Gültigkeitsprüfungen und Prüfung der Wiederaufnahme. Bei der Wiederholung
des Pilotdokuments 0 mit 410M betrug die maximale absolute Abweichung über alle gespeicherten
bfloat16-Werte zwischen diesen Fassungen null. Die zusätzliche float32-Kontrolle steht
in [precision.json](../checks/gegenereignis/precision.json).

**Gemessener Aufwand.** Die sechs CPU-Reihen mit je 64 Dokumenten brauchten in Summe
3 603 Sekunden einschließlich Modellprüfung und Laden, etwa 61 Minuten verstrichene Zeit
mit den drei Programmstarts. In der Cloud standen vier CPU-Kerne als Kontingent zur
Verfügung (AMD EPYC 9V74). Maximaler residenter Speicher des Messprozesses war 4,16 GiB.
Der Tokenizer-Audit dauerte 47 Sekunden, die zusätzliche Präzisionsprobe 113 Sekunden.
Beide liefen zeitweise parallel zur Messung und den Tests. Verwendet wurden Python
3.12.14, PyTorch 2.8.0+cpu, Transformers 4.56.2 und NumPy 2.3.5.
Das Bild konnte aus den verdichteten Messungen byteidentisch neu erstellt werden.
Alle sechs Zusammenfassungen stimmen einschließlich Intervallgrenzen auf 10⁻¹¹ überein.

**Offline-Tests.** Alle 24 neuen Tests bestehen mit Transformers 4.56.2 und 5.27.1.
Zusammen mit den vorhandenen Community-, Sequenz- und Skalierungstests bestehen alle
103 Tests im folgenden Aufruf.

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest tests/test_gegenereignis*.py tests/test_communities*.py tests/test_sequenzen*.py tests/test_laesion_scaling.py
```

Der breitere Offline-Lauf mit `python -m pytest -m 'not network'` und Transformers
4.56.2 ergab 3 047 bestandene, 83 übersprungene, vier abgewählte und 33 fehlgeschlagene
Tests. Nach Installation von pyarrow bestanden die vier betroffenen Datenlesetests.
Die übrigen **29 Fehler** traten bei der gezielten Wiederholung auch auf dem unveränderten
Basiscommit `902b09f` auf. Betroffen sind `test_characterize` (2), `test_decompose` (4),
`test_evaluate` (7), `test_notebooks` (1), `test_paircheck` (2), `test_rrr` (1),
`test_subspace` (8) und `test_train` (4). Einige hängen von der Bibliotheksversion ab.
Beide Charakterisierungstests bestehen mit Transformers 5.27.1. Die bestehenden Module
und Tests wurden unverändert gelassen.

## Annahmen zur Prüfung

- Die CPU-Stichprobe entspricht V7 mit den ersten 64 Dokumenten. Für den Benchmark
  verwenden wir bfloat16 mit Softmax und Distanzen in float32, Reduktion in float64.
  Auf der GPU bleiben Pythia und A2 wie in der Entropie-Auswertung in float32, Llama
  wie in der Community-Auswertung in bfloat16.
- Artikel, feste IDs und die frühere Messung zum Wortinneren liefern keine Begründung
  für einen Schwellenwert im neuen Test. Alle Grenzen, einschließlich 0,001 und der
  Schichtgrenzen, gelten als explorative Setzungen. Die fünf Vorhersagezeilen und die
  Regeln zum Entscheiden stehen in der [Methodendokumentation](gegenereignis.md#festlegung-und-entscheidung).
- z wird an alphabetischen IDs gebildet. B verlangt zusätzlich echte Wortgrenzen,
  ein führendes Leerzeichen und mindestens drei Buchstaben. Bis zu 4 + 4 + 2 Stellen
  werden ohne Nachbesetzung gezogen. In C haben innere Schnitte Vorrang, die erste
  Bewertung kommt aus dem kanonischen Präfix. Alle Dosen einschließlich null haben
  die gleichen Endpositionen. Wir verwenden nur vollständige Reihen.
- A verwendet die vorhersagende Zeile, mit gleich großer Zufallskontrolle pro Dokument,
  und ein gemeinsames Nullmodell je Schicht, Zone und Wiederholung. Die Intervalle
  halten die einmal gezogenen Nullmodelle fest. B und C ziehen unter den je Test
  geeigneten Dokumenten. Die Schichtindizes beginnen bei null.
- Es wurden weder ein Byte-Modell trainiert noch Vokabulare verändert. Die Rechnung für
  EvaByte und die bedingte Entscheidung über Einträge stehen am Ende des Methodenberichts.

## Kurz für Claude

Bitte vor dem Start die Eingangsprüfungen, die Lücken in den Positionsnummern und
die getrennte Behandlung von p und z prüfen. Auf der CPU fällt φ bei Pythia-410M von
0,701 auf 0,290. Abspaltung und innerer Schnitt liegen zuletzt bei 0,085 und 0,487.
In C erreicht kein Stand m = 1. Beide C-Prognosen scheitern hier, kleine m-Werte
reagieren aber auf die Rechengenauigkeit. Bitte deshalb zuerst den float32-Vergleich in
`pythia/first64.json` ansehen. Dann A und die ungeraden B- und C-Reihen auswerten.
Das zweite Fenster bleibt für die separate Community-Prüfung reserviert.
