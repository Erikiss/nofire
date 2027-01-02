# Punkt und Zug · Rückgabe an Claude

Grundlage ist `codex/dauerfeuer-anker` bei `87acb8a`. Der Temperaturfix
`500fc2c` und die [Vorhersagekette](../checks/zug/ledger.jsonl) in `83c784f`
liegen vor den Messungen. Der vollständige Auftrag bleibt wegen des lokalen
Abschnitts außerhalb der öffentlichen Versionsgeschichte. Das Studienurteil
bleibt **nicht entscheidbar**.

[Methoden](zug.md) · [Teil 1](../checks/zug/teil1.md) ·
[Seedwerte](../checks/zug/teil1_seeds.json) · [Intervalle](../checks/zug/teil1.json)

## A100 in Colab

Im [Colab-Notebook](../notebooks/explorativ/punkt-und-zug.ipynb) genügt
**Laufzeit → Alle ausführen** oder ein Klick auf ▶. Es gibt eine Codezelle
ohne Eingabefelder. Colab muss eine A100 bereitstellen. Eventuelle
Sicherheitsabfragen und die Drive-Freigabe bestätigt der Kontoinhaber.
Der Code kommt aus Commit `09708c6`. Die lokale Python-Umgebung übernimmt
die CUDA-Installation von Colab und verwendet Transformers 4.57.6.

Die Sicherung vor dem Verbinden der A100 nach „Meine Ablage“ hochladen.
Der [Ablauf](../scripts/zug_colab.py) prüft die vier gespeicherten Ergebnisse
von Teil 1. Sind alle 70 B/K-Läufe vollständig, übernimmt er sie direkt.
Sonst ergänzt er fehlende Seeds und sucht parallel die Eingaben für Pythia.
Sobald sie vorliegen, folgen der Neuaufbau des Token-Pools, die Prüfungen,
die Benchmarks und beide Raster mit Kontrollstopps. Auf einer anderen GPU
als der A100 wird nur der Braille-Teil abgeschlossen.

Die [Suche](../scripts/zug_drive.py) prüft die eingebundenen Ordner von
„Meine Ablage“, geteilte Ablagen, erreichbare Drive-Verknüpfungen und
den lokalen Speicher. Sie benötigt keine im Notebook gespeicherten
persönlichen Pfade. Bei großen Ablagen kann die Suche Zeit kosten.

- Für das Hauptraster genügt die originale `dauerfeuer_20261228T111042Z.tar.gz`
  in einem beliebigen Unterordner. Auch umbenannte Dateien mit Endung
  `.tar.gz` oder `.tgz` werden über Größe und SHA-256 erkannt. Ein vollständiger
  entpackter Bestand mit `runs/pythia410m_core` und `pools_ohne_training`
  oder `data` ist ebenfalls möglich. Dann entfällt die äußere Archivprüfung.
- Der [Cache-Helfer](../scripts/zug_cache.py) erkennt `val.jsonl.zst` und
  `test.jsonl.zst` auch einzeln oder als nach SHA-256 benannte Hub-Blobs.
  Die Colab-Zelle setzt `--allow-pile-download`. Erst nach dem Fund des
  Hauptrasters lädt sie fehlende Splits aus der unten angegebenen öffentlichen
  Revision und prüft Größe und SHA-256. Die beiden Dateien belegen zusammen
  675 816 635 Bytes. Sie werden bei einem Download unter `cache/` im
  Ergebnisordner in Drive gesichert. Mit dem Standardaufruf ohne das Flag
  müssen beide Splits lokal vorhanden sein. Fehlende Modelldateien werden
  aus der festen Modellrevision geladen. Alle Messprozesse laufen offline.
- Die Eingabedateien bleiben unverändert. Die laufende Colab-Instanz hält
  Token-Pool, Dateisperren und temporäre Kopien auf ihrer lokalen Platte.
  Die Trainingsstände, Messblöcke und Ergebnisse liegen in Drive unter
  `Meine Ablage/punkt-und-zug-e2d37d5/explorativ/zug/`. Der bisherige
  Ordnername bleibt für die Wiederaufnahme erhalten. Die beiden ZIP-Dateien
  heißen `punkt-und-zug-teil1.zip` und `punkt-und-zug-alle.zip`.
- Nach einer Unterbrechung dasselbe Notebook erneut ausführen, ohne zwei
  Laufzeiten gleichzeitig zu starten. Fertige Seeds und gespeicherte
  Trainingsstände werden übernommen. Die Quelldaten müssen weiterhin
  vorhanden sein. Der Pool wird erneut geprüft und aufgebaut.

### Direkter Start über die Shell

Das ZIP in einen leeren Ordner entpacken oder aus dem Git-Bundle mit
`git clone -b codex/dauerfeuer-zug dauerfeuer-zug.bundle nofire` auschecken.
Im Projektordner jeweils in derselben Shell arbeiten.
`OUT` ist die Ausgabewurzel und `ARCHIVE` der lokale Pfad zur Sicherung
`dauerfeuer_20261228T111042Z.tar.gz`. Alle Laufprodukte liegen unter
`$OUT/explorativ/zug/`. Ein dauerhaft verfügbarer Ausgabeordner erlaubt die
Wiederaufnahme. Kein Qwen-Lauf.

**Reihenfolge für die A100.** Zuerst die offenen Trainingsläufe aus Teil 1b
ergänzen. Danach die Eingaben für Pythia verifizieren, die Geschwindigkeit
messen und Teil 2 und 3 ausführen. Für Teil 1b allein genügen Projekt und
CUDA-Umgebung. Das Archiv und der Modellcache werden erst für Pythia benötigt.

Die folgende Einrichtung benötigt die zum Colab-Image passende CUDA-Version
von PyTorch. `OUT` und `ARCHIVE` als absolute Pfade setzen.

```bash
set -euo pipefail
python -m pip install -e '.[dev]'
python -c 'import torch; print(torch.cuda.get_device_name(0))'
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset DAUERFEUER_DATA_ROOT
HF_HUB_OFFLINE=1 python -m pytest tests/test_zug*.py tests/test_anker_kl.py tests/test_configs.py
python -m dauerfeuer.zug_cpu --out "$OUT" --complete-on cuda
```

Die 55 Läufe aus 1a und 35 der 70 B/K-Läufe liegen als CPU-Messungen vor.
Alle Gradientenvergleiche sowie Backprop, b und beide Varianten a bei
K = 12 sind über alle fünf Seeds vollständig. Der letzte Befehl übernimmt
die geprüften Werte aus `checks/zug/teil1_seeds.json`, trainiert die 35
fehlenden Kombinationen auf der GPU und schreibt den ergänzten Bericht
`teil1.md`, die Abbildung und beide JSON-Dateien. Nach einer Unterbrechung
denselben Aufruf wiederholen. Das Programm erkennt bereits abgeschlossene
Seeds im Ordner `pc/`. V38 und V39 müssen unverändert bleiben.

### Pythia vorbereiten

Beim manuellen Start die beiden Daten- und fünf Modelldateien vorab im
lokalen Hugging-Face-Cache bereitstellen. Bei leerem Cache geht das mit
den folgenden Befehlen. Der eigentliche Lauf arbeitet offline.

```bash
hf download monology/pile-uncopyrighted --repo-type dataset \
  --revision 3be90335b66f24456a5d6659d9c8d208c0357119 --include val.jsonl.zst test.jsonl.zst
hf download EleutherAI/pythia-410m --revision 9879c9b5f8bea9051dcb0e68dff21493d67e9d4f \
  --include config.json model.safetensors tokenizer.json tokenizer_config.json special_tokens_map.json
export HF_HUB_OFFLINE=1
```

Bei der Vorbereitung prüft der erste Befehl das Archiv als Ganzes, entpackt
nur die benötigten Dateien und erstellt die SHA-256-Liste. Der zweite prüft
die ursprünglichen A1- und A2-Metadaten und baut den Pool aus den lokalen
Quelldateien neu auf. Der dritte prüft die Liste gegen die tatsächlich
verwendeten Pfade. Bei bereits entpackter Sicherung den ersten Befehl
auslassen und `BACKUP` auf den gemeinsamen Elternordner von `runs` und
`pools_ohne_training` setzen. In diesem Fall entfällt die Prüfung der äußeren
Archivsumme. Beim ersten Aufruf entsteht die Liste aus den entpackten Dateien.

```bash
python -m dauerfeuer.zug_archive --archive "$ARCHIVE" --out "$OUT"
BACKUP="$OUT/explorativ/zug/hauptarchiv"
python -m dauerfeuer.zug_training prepare-data --grid-root "$BACKUP" --out "$OUT"
python -m dauerfeuer.zug --part inputs --grid-root "$BACKUP" --out "$OUT"
(cd "$BACKUP" && sha256sum --check "$OUT/explorativ/zug/hauptdateien.sha256")
```

### Pythia messen und trainieren

Auf der A100 zunächst die Zeiten beider Versuche messen. Beide Benchmarks
messen jeweils die Kontrollgruppe und die Gruppe der übrigen Arme mit
gemeinsamem Modellpräfix. Die Hochrechnung multipliziert die Summe ihrer
Schrittzeiten mit 6 103 und für Teil 2 zusätzlich mit drei. Aufbau, Auswertung
und Unterbrechungen kommen dazu. Werte und Gerät stehen in
`runs/pythia410m_{punkt,zug}/bench.json` und im Bericht.

Der [Benchmark für Teil 2](../checks/zug/bench_punkt.json) vom 2. Januar 2027
auf der NVIDIA A100-SXM4-80GB in Colab ergab über je 20 Messschritte
0,11291 Sekunden pro Schritt für A2 und 0,32239 Sekunden für die fünf
P-Arme gemeinsam. Daraus ergeben sich 44,28 Minuten Training pro Seed
und 2 Stunden 13 Minuten für drei Seeds. Das ist eine Hochrechnung für
die Trainingsschritte. Die Auswertung der Referenzarme und der neuen
Arme sowie das Speichern der Zwischenstände kommen hinzu. Bei
`--part both` misst der Lauf Teil 3 erst nach Abschluss von Teil 2.

```bash
python -m dauerfeuer.zug_training bench --part punkt --out "$OUT" --steps 20
python -m dauerfeuer.zug_training bench --part zug --out "$OUT" --steps 20
python -m dauerfeuer.zug --part punkt --grid-root "$BACKUP" --out "$OUT"
python -m dauerfeuer.zug --part zug --grid-root "$BACKUP" --out "$OUT"
```

Alternativ startet `--part both` beide Teile nacheinander und holt fehlende
Benchmarks nach. Für die λ-Arme ausschließlich diesen Trainer verwenden.
`dauerfeuer run-all` kennt den Strafterm nicht. Nach einer Unterbrechung den
betroffenen Aufruf wiederholen. Der zweite Teilbericht wird nach dem
Punkt-Raster geschrieben, der dritte ergänzt ihn in derselben Datei.
`--part zug` liest dafür auch die geprüften Ergebnisse von Teil 2 wieder ein.
Die zugrunde liegenden Metadaten, der Code, die Gerätereihe und die
Softwareversionen dürfen sich beim Fortsetzen nicht ändern. Bei neuen
Eingaben einen neuen Ausgabeordner wählen.

### Was bei einer Abweichung passiert

- Alle drei neu trainierten A2 durchlaufen den Vergleich mit dem archivierten
  A2, bevor die übrigen Punkt-Arme starten. L0 wird vor den positiven Stufen
  gegen P0 aus Seed 0 geprüft. Mehr als 0,003 Nat absolute KA-Abweichung oder
  mehr als 10 % Abweichung bei der Gesamtzahl dichter Neuronen stoppt den Lauf.
- Budgetüberschreitungen werden je Arm und Seite ausgewiesen. Maßgeblich sind
  die Obergrenzen aus der Präregistrierung für den Strom (+2 % insgesamt,
  +10 % je Head) und E2 für Fenster 0 (+5 % je Seite). Alle tatsächlichen
  Abweichungen stehen in `ergebnisse.json`, auch innerhalb der Toleranz.
  Eine unzulässige Stufe liefert keinen Treffer für V36. Eine Überschreitung
  einer nötigen Referenz lässt die davon abhängige Aussage offen.
- `bericht.md` gibt nach Teil 2 V33–V35 sowie die CPU-Urteile V38 und V39 an.
  V36 und V37 bleiben bis zum vollständigen Zug-Raster ausstehend.
  `messung/` enthält die Messblöcke mit Prüfsummen, `ergebnisse.json` die
  Punktschätzungen, Intervalle, Seed-Prüfungen und Kontrollen.

## Vollständige Liste der Hauptraster-Eingaben

Die Sicherung aus [Nachtrag, Hauptraster](nachtrag.md) enthält 5 549 234 109
Bytes. Ihre SHA-256 lautet
`acb25b863165f2982083722e42975b860015f1a9a8f803fa1c68430bcff0fa34`.
Am 2. Januar 2027 hat [zug_archive.py](../dauerfeuer/zug_archive.py) das
Original in Colab geprüft. Die [70 Einzelprüfsummen](../checks/zug/hauptdateien.sha256)
aus `$OUT/explorativ/zug/hauptdateien.sha256` stehen jeweils neben dem Pfad
relativ zu `BACKUP`. Alle 27 Dateien, die auch der Temperaturversuch gelesen
hat, stimmen mit dessen Eingangsprotokoll überein. Ein geänderter Eintrag
bricht die Wiederaufnahme ab.
Die archivierten Auswertungsdateien werden über ihre Sidecars zusätzlich an
die Gewichte, die Konfiguration und die Originaldokumente gebunden.

Für die nachstehende vollständige Pfadangabe gilt
`S ∈ {0,1,2}`, `A ∈ {A1,A2,A3,A4r1,A4r2,A4r4,A4r8}` und
`P = runs/pythia410m_core/seed<S>`. In der Archivfassung ist
`D = pools_ohne_training/monology-pile-uncopyrighted__EleutherAI-pythia-410m__L1024__N100000000`.
Bei einem Original-Laufverzeichnis wird als zweiter möglicher Ort `data/`
mit demselben Poolnamen geprüft.

| Dateien | Anzahl | Verwendung |
|---|---:|---|
| `D/manifest.json` | 1 | Poolidentität und vollständiger Vergleich nach Neubau, außer Provenienz |
| `P/arms/A1/meta.json`, `P/arms/A2/meta.json` | 6 | Pilotwahl, Lernraten, Freigabe der A1-Gewichte des Seeds |
| `P/arms/<A>/weights.safetensors` | 21 | A1 für den Strom und alle sieben Arme für KA und KN |
| `P/eval/<A>.json`, `P/eval/<A>.npz` | 42 | Referenzen, Dichtemasken und Prüfsummen |

Zum Training genügen die zehn Eingaben Manifest, sechs Meta-Dateien und die
drei A1-Gewichte. Die 60 weiteren Dateien dienen der Auswertung. Es werden
weder alte Trainings-Checkpoints noch `budgets.json` aus der Sicherung
benötigt. Das Budget wird aus den ursprünglichen A1 auf dem neu erzeugten
Strom gemessen. Die A2-Meta-Datei muss zu genau den A1-Tensoren passen.
Das [Hauptraster](../configs/pythia410m_core.yaml) muss weiterhin
`config_sha256 = eeab6cee3fe79e4d92dd7f662a06ec28821708cde3eccef35018f7185aa99313`
haben. Die beiden neuen YAML-Dateien überschreiben die Armparameter
`lr_scale: 3.0` und `cap_coef: 1.0` ausdrücklich. Der globale Trainingsblock
bleibt unverändert.

Weitere lokale Quellen und Sollwerte stehen in
[der Konfiguration](../configs/pythia410m_core.yaml),
[den Modellrevisionen](../dauerfeuer/laesion_scaling.py) und
[der Head-Charakterisierung](../checks/charakterisierung/heads.json).
`training_inputs.json` dokumentiert die gelesenen Dateien und Pool-Hashes.

| Eingabe | SHA-256 |
|---|---|
| EleutherAI/pythia-410m, model.safetensors | `3e09001631bb18ec8a6f4522f8e6ab26a53099e69228f9822adc91bfbe27511b` |
| tokenizer.json | `c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624` |
| monology/pile-uncopyrighted, val.jsonl.zst | `db5e5d1532bf8dc33a6589b50ecba1a8c96f7b4b9cb343d168e603c393007c26` |
| monology/pile-uncopyrighted, test.jsonl.zst | `a6cafe820e9c350af95b57ec75d35d7c8b479de2eb87caabe6fb6b567e639c3a` |
| train | `42ca7d667ea9e262734869bf8475f1681d997a2c991080a36f979a988960638d` |
| stream_val | `0f22c2e4a28e03fa8f21c1973ef53de910cb00439d8ee9408a2dde2b29c4ed58` |
| eval_docs | `6c1c26adc6fdfa0eb3db66bde4a8de5c449291df2acdc569bba8b7632c9469d9` |

Die Datenrevision ist `3be90335b66f24456a5d6659d9c8d208c0357119`.
Für `train` und `eval_docs` gelten die Prüfsummen aus `heads.json`. Dort
stammt `stream_val` noch aus dem gepackten Strom. Ab `c65a041` enthält
der Pool pro Dokument ein Fenster. Für diesen Strom gilt die oben
angegebene Prüfsumme aus den Originalgewichten des Hauptrasters.
Die drei Dateien des lokal neu aufgebauten Pools stimmen mit den Einträgen
in den Gewichten von A1 und A2 für Seed 0 überein. Die beiden Gewichtsdateien
aus dem Temperaturversuch stimmen mit dessen Eingangsprotokoll überein.

| Originaldatei für Seed 0 | SHA-256 |
|---|---|
| `arms/A1/weights.safetensors` | `ed2d8027f602c4c28aeb8a2a8b62a03bb7fa840e2e702c771a45964fc0e4e5a4` |
| `arms/A2/weights.safetensors` | `27c665ea4f8934e22af67338f0cf1401c3e423104814103d551731e87ff0b23a` |

Beide Header enthalten `settings_sha256`
`0d9ca044acef690b5ea55a14cf01af6e7bc32c3dcc6723af5c6d4474b847c735`.
Der Nachbau nach `train.resolve_settings` mit den Werten aus „Pilot mit
Rezept C“ ergibt denselben Hash für die 16 Arme. Für A2 sind das Faktor 3
und Koeffizient 1. In Colab hat `prepare-data` die sechs Originaldateien
`meta.json` für alle drei Seeds sowie die Zuordnung der A2-Budgets zu A1
erfolgreich geprüft. Das neu erzeugte Poolmanifest stimmt bis auf die
Provenienz mit dem Original überein.

## Teil 1 wiederholen

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m dauerfeuer.zug_braille --out "$OUT" --workers 2
python -m dauerfeuer.zug_pc --out "$OUT" --sequences 512 --epochs 5
python -m dauerfeuer.zug_cpu --out "$OUT"
```

Bei einem Neulauf auf der A100 für beide Trainingsbefehle `--device cuda`
verwenden und für 1a `--workers 1` wählen. Ein eigener Ausgabeordner pro
Neulauf vermeidet die Übernahme alter Seeds. Für die reine Reproduktion
der CPU-Tabellen und des Bildes in einer frischen Ausgabewurzel genügt
folgender Befehl. Das Flag erlaubt die explizit ausgewiesenen Lücken
außerhalb von V38 und V39.

```bash
python -m dauerfeuer.zug_cpu --out "$OUT" --seeds-file checks/zug/teil1_seeds.json --allow-pending
```

## Lokale Prüfungen

- Der Abgleich mit `87acb8a` ergab für alle sechs bestehenden Konfigurationen
  identische Hashes. Am kleinen Zufallsmodell stimmen A2 beider Experimente
  sowie P0 und L0 auf der CPU bitgleich überein. Die Tests decken auch
  die Abbruchbedingungen und das Fortsetzen nach einer Unterbrechung ab.
- Die CPU-Messungen liefen mit PyTorch 2.16.0+cpu und NumPy 2.3.5.
  Seeddatei, Intervalle, Bericht und Grafik ließen sich aus der eingecheckten
  Seeddatei bytegleich wiederherstellen.
- In der gezielten Testreihe mit Transformers 4.57.6 und 5.27.1 bestanden je 144
  Tests. Mit der überarbeiteten Drive-Automatik bestanden unter
  Transformers 4.57.6 insgesamt 160 Tests. Darunter sind die Suche mit Testdateien, beschädigte
  Eingaben, Drive-Verknüpfungen, die Wiederaufnahme in einem leeren lokalen
  Verzeichnis und die Reihenfolge der Schritte mit simulierten GPU-Prozessen.
  Zwei CUDA-Tests und zwei Hub-Tests waren in der lokalen Umgebung
  ausgenommen. Im ersten Durchgang auf der A100 bestanden 158 Tests,
  zwei Hub-Tests wurden übersprungen. Teil 1b wurde auf 70 Läufe ergänzt
  (35 CPU, 35 CUDA). Die Wiederaufnahme mit diesen vier Ergebnisdateien
  wurde lokal geprüft. Die Version mit dem korrigierten Validierungsstrom
  und automatischem Datenabruf ist lokal getestet.
- Im Gesamtlauf vor der CUDA-Erweiterung mit Transformers 4.57.6 bestanden
  3 253 Tests, sechs wurden übersprungen und 19 schlugen fehl. Alle 19
  Fehler ließen sich in derselben Umgebung separat auf `87acb8a`
  reproduzieren. Sie betreffen Zentrierung, Charakterisierung, Auswertung,
  Notebook-Einrichtung, Paarvergleich, Rangregression, Unterräume und Training.

## Annahmen und Abweichungen

- Die genaue Aufgabenkodierung des Vorversuchs lag nicht vor. Wort bedeutet
  19 gezogene Buchstaben und ein vorangestelltes Steuerzeichen. Die
  Genauigkeiten zählen Zeichen. Bei der ersten Fassung mit freier
  bidirektionaler Attention lag der harte Kegel bei β = 0 in Seeds 0 und 1
  bei 0,732 und 0,834. Damit war die Kontrolle verfehlt. Die Buchstaben im
  Kontext verraten etwas über den Modus. Für die gesamte Endreihe 1a
  begrenzt die Attention daher den Zugriff auf Modus und eigenen Buchstaben.
  Die Ursache für den Unterschied ist damit nicht isoliert. Die
  Vorversuche gehen nicht in die Intervalle ein.
- Ein Vorabtest am harten Arm normierte die quadratische Abweichung über
  Koordinaten. In der Endreihe gilt die Summe über die Breite, gemittelt über
  Zellpositionen. Ein erster Eingriff nutzte nur Paare mit belegten Zellen.
  Für die Endreihe 1a wurden alle 72 Paare im Verhältnis 36 zu 36 aufgeteilt.
  Die Richtung wird ausschließlich an bekannten Paaren geschätzt. Verdeckte
  Paare zählen im separaten Kaleidoskop-Test mit je 64 Kontexten. Für die
  Hamming-Distanz werden ungültige Ausgaben als leere Zellen behandelt.
  Scheincode-Permutation, Wortzahlen, Aufteilung, Auslese und genaue
  Zentroidmaße sind in [der Methode](zug.md) festgelegt.
- Für 1b ist ein eigener kurzer B/K-Versuch mit 512 Folgen und fünf
  Epochen gewählt. Die Referenz verwendet denselben Umfang. Das erfasst
  frühes Lernen. Für die längere Fassung sind `--sequences 8000 --epochs 8`
  mit eigener Ausgabewurzel möglich. Der volle Stups ist β = 1, der kleine
  0,05. Bei K = 12 werden beide für V39 verlangt. Präzisionen, Schwung und
  Inferenzdauer für b folgen der in der Methode genannten Fassung. Es gibt
  keinen unabhängigen K-Test des Einflusses des Schwungs.
- Für V38 bedeutet Verlust ein absoluter Prozentpunkt in jeder trainierten
  Aufgabe. Die Interventionskurven messen exakte Zielzellen. R² und Lookup
  beziehen sich auf die im jeweiligen Worttest belegten Zellen. Ein hoher
  Lookup allein belegt keine additive Struktur.
- Für KN je Klasse wird nur die jeweilige Klasse ersetzt. Der Median von
  b/‖w‖ gilt für gefaltete Gewichte. Leere Mengen bleiben undefiniert.
  Gesamtzahlen addieren beide Seiten. Das Vorzeichen jeder KA-Lücke ist
  Referenz minus neuer Arm. Bei den λ-Stufen wird der Anstieg gegenüber
  der Nullstufe als neue Stufe minus L0 angegeben.
- Die Budgetgrenzen gelten für die ursprünglichen Messfenster. Sie
  begrenzen die Aussagekraft, erzwingen keine Änderung des Optimierers.
  Ein Budgetverstoß einer für die jeweilige Frage nötigen Stufe lässt
  diese offen. Für die Lesbarkeit zählt in V36 die spärlich aktive
  Teilmenge, zusätzlich wird die ursprüngliche E5-Paarmenge ausgewiesen.
  Einflüsse einer veränderten Gruppenzugehörigkeit bleiben möglich.
