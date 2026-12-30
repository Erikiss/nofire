# Was steckt im Dauerfeuer?

Goodfire ersetzt in „Neuron-Based Attention Might Just Work“ die Q- und K-Projektionen einer
Attention-Schicht durch ReLU-Neuronen und deckelt die Feuerrate jedes Neurons bei 7 %. Ohne
den Deckel tragen Neuronen, die auf mindestens 20 % der Tokens feuern („Dauerfeuer“), einen
großen Teil des Credits. Dieses Repo prüft an Pythia-410m, ob dieses Dauerfeuer strukturiertes
Standardverhalten der Heads ist, das sich als wenige Rang-1-Komponenten fassen und als kleiner
eigener Pfad neben den sparsamen Neuronen wieder aufaddieren lässt, oder ob es verzichtbar
und unstrukturiert ist.

- Präregistrierung: [`docs/praeregistrierung.md`](docs/praeregistrierung.md) (SHA-256 in
  `docs/praeregistrierung.sha256`, festgeschrieben vor dem Hauptraster)
- Entscheidungen, Annahmen und Abweichungen vom Auftrag: [`docs/entscheidungen.md`](docs/entscheidungen.md)
- Abgleich mit der Quelle: [`docs/quellenpruefung.md`](docs/quellenpruefung.md)
- Nachtrag (alles nach dem Festschreiben): [`docs/nachtrag.md`](docs/nachtrag.md)
- Befund (das Ergebnis): [`docs/befund.md`](docs/befund.md)
- [Dauerfeuer relativ zur Entropie, Teil 2](docs/entropie.md) (explorativ)
- Semantische Probe zum ungeklärten Rest: `python -m dauerfeuer.semantik --out OUT --data-root DATA [--offset 1024]`, Ergebnis im [Befund](docs/befund.md), Abschnitt 5 (explorativ)
- [Dauerfeuer auf Basen- und Aminosäurefolgen](docs/sequenzen.md) (explorativ) mit `python -m dauerfeuer.sequenzen --out OUT --data-root DATA`
- Zweite Stufe (SPD/VPD, Centered J-Lens), erst wenn die erste steht: [`docs/stufe2_plan.md`](docs/stufe2_plan.md)

## Notebooks (Colab)

Jedes Notebook ist dünn: Es holt den Code, prüft die GPU und startet einen Befehl. Jeder Lauf
setzt nach einer Unterbrechung dort fort, wo er stand; Zwischenstände und Ergebnisse liegen in
`OUT` (z. B. ein Ordner im eingehängten Drive). Das Repo ist öffentlich: Colab öffnet die
Notebooks ohne Anmeldung, und ein GitHub-Token braucht es nicht. Wäre es wieder privat, bräuchte
Colab Zugriff auf private GitHub-Repos (beim ersten Öffnen über GitHub anmelden und „Include
private repos“ wählen) und das Notebook ein GitHub-Token mit Lesezugriff als Colab-Secret
`GITHUB_TOKEN` (Schlüssel-Symbol links, für das Notebook freigeben).

Die Links zeigen auf den Zweig `claude/cool-thompson-krzd5p`. Ob Colab den Schrägstrich im
Zweignamen in einem Link richtig liest, ist nicht geprüft. Öffnet ein Link nicht, geht es über
„Datei → Notebook öffnen → GitHub“: Repo `Erikiss/nofire`, Zweig
`claude/cool-thompson-krzd5p`, dann das Notebook wählen. Oder im Link den Zweig durch einen
vollständigen Commit-SHA ersetzen (`…/blob/<40 Zeichen>/notebooks/…`). Den Code holt jedes
Notebook selbst (Feld `REF`: Zweig oder vollständiger Commit-SHA).

| Notebook | Zweck | GPU |
|---|---|---|
| [00 Rauchtest](https://colab.research.google.com/github/Erikiss/nofire/blob/claude/cool-thompson-krzd5p/notebooks/00_rauchtest.ipynb) | die ganze Kette mit pythia-70m in Miniatur, inhaltlich wertlos | nein |
| [01 Charakterisierung](https://colab.research.google.com/github/Erikiss/nofire/blob/claude/cool-thompson-krzd5p/notebooks/01_charakterisierung.ipynb) | Heads des nativen Pythia-410m, Wahl der Schicht | ja (geht auch auf CPU, langsam) |
| [02 Kalibrierung Qwen3](https://colab.research.google.com/github/Erikiss/nofire/blob/claude/cool-thompson-krzd5p/notebooks/02_kalibrierung_qwen.ipynb) | Arm 1 auf Qwen3-1.7B, Schicht 12, gegen Tabelle 7 der Quelle | ja |
| [03 Pilot Pythia](https://colab.research.google.com/github/Erikiss/nofire/blob/claude/cool-thompson-krzd5p/notebooks/03_pilot_pythia.ipynb) | Lernraten-Faktor und Koeffizient nach der vorab festgelegten Regel | ja |
| [04 Hauptraster Pythia](https://colab.research.google.com/github/Erikiss/nofire/blob/claude/cool-thompson-krzd5p/notebooks/04_hauptraster_pythia.ipynb) | alle Arme, alle Seeds; startet erst nach Freigabe | ja |
| [05 Auswertung](https://colab.research.google.com/github/Erikiss/nofire/blob/claude/cool-thompson-krzd5p/notebooks/05_auswertung.ipynb) | Bericht und Urteil aus den Ergebnisdateien | nein |
| [06 Checkpoints](https://colab.research.google.com/github/Erikiss/nofire/blob/claude/cool-thompson-krzd5p/notebooks/06_checkpoints.ipynb) | explorativ: Trainings-Checkpoints von Pythia | ja |
| [07 Qwen3 Arm 2](https://colab.research.google.com/github/Erikiss/nofire/blob/claude/cool-thompson-krzd5p/notebooks/07_qwen_arm2.ipynb) | explorativ: Budget-Arm auf Qwen3-1.7B | ja |
| [08 Eine Maschine](https://colab.research.google.com/github/Erikiss/nofire/blob/claude/cool-thompson-krzd5p/notebooks/08_eine_maschine.ipynb) | alles auf einer Maschine mit mehreren GPUs: Vorstufen, Hauptraster mit Bericht, Sicherung | ja, mehrere eines Typs |
| [09 Strömung](https://colab.research.google.com/github/Erikiss/nofire/blob/claude/cool-thompson-krzd5p/notebooks/09_stroemung.ipynb) | explorativ: unter welchen Bedingungen das Dauerfeuer nicht im Gleichgewicht ist, am fertigen Hauptraster | ja, für den letzten Teil |

## Ohne Colab: eine Maschine mit mehreren GPUs

Notebook 08 rechnet das ganze Experiment auf einer Maschine mit mehreren GPUs, etwa einer gemieteten
Jupyter-Maschine. Die Arbeit verteilt `python -m dauerfeuer.launch` (`upstream`, `main-grid`,
`archive`; auch im Terminal, `--help` nennt die Optionen); jeder Befehl läuft als eigener Prozess,
seine Ausgabe steht in `OUT/launch/`. Die Notebooks 00 bis 07 laufen dort ebenso.

**Das Notebook auf die Maschine bringen.** Die Datei `notebooks/08_eine_maschine.ipynb` in Jupyter
hochladen (oder aus einem Klon nach `~` kopieren) und diese Kopie öffnen, nie die Datei im Klon:
Jupyter speichert Ausgaben in die geöffnete Datei, und eine geänderte Datei im Klon lässt jede
Ergebnisdatei den Code-Stand als „+dirty“ vermerken (der Bericht nennt das); ändert `REF` das
Notebook, scheitert zudem der Checkout. Die Zelle „Repo holen und installieren“ klont das Repo selbst
nach `~/nofire` (oder nach `$DAUERFEUER_REPO_DIR`, einem absoluten Pfad). Wer lieber im Terminal
klont, setzt danach `DAUERFEUER_REPO_DIR` auf den Klon:

```bash
git clone https://github.com/Erikiss/nofire.git ~/nofire
```

Wäre das Repo privat, ginge das ohne das Token in eine Adresse, eine Datei oder die
Shell-Historie zu schreiben so:

```bash
read -rs GITHUB_TOKEN && export GITHUB_TOKEN   # GitHub-Token mit Lesezugriff eingeben (ohne Anzeige)
GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=http.https://github.com/.extraheader \
GIT_CONFIG_VALUE_0="AUTHORIZATION: basic $(printf 'x-access-token:%s' "$GITHUB_TOKEN" | base64 -w0)" \
  git clone https://github.com/Erikiss/nofire.git ~/nofire
```

**Token.** Nur nötig, wenn das Repo privat ist. Außerhalb von Colab nimmt die Zelle „Repo holen und installieren“ das Token aus der
Umgebungsvariable `GITHUB_TOKEN` (vor dem Start von Jupyter setzen, etwa wie oben mit `read -rs`)
oder fragt danach. Es geht nur an den einen git-Aufruf, als Header in dessen Umgebung, nie in eine
Adresse, eine Datei oder eine Ausgabe. `OUT` und ein gesetztes `DATA_ROOT` sind absolute Pfade (mit
`/` am Anfang, ohne `~`); `OUT` liegt außerhalb des Klons.

**Welche GPUs wofür.** Die Vorstufen nutzen höchstens drei GPUs nebeneinander (Kalibrierung, Pilot
des Hauptrasters, Charakterisierung), das Hauptraster eine GPU je geplantem Seed, mit `EXPLORATIV`
zwei mehr; mehr GPUs als geplante Seeds verkürzen das Hauptraster nicht. Abschnitt 12 der
Präregistrierung schätzt ohne Messung: das Hauptraster mit drei Seeds samt Auswertung etwa 20 bis
35 A100-Stunden (mit fünf Seeds etwa 35 bis 60), die Kalibrierung etwa 5, den Pilot etwa 3 bis 5.
Das sind GPU-Stunden, keine Wartezeit; auf einer Maschine mit mindestens drei A100 schätzt
Abschnitt 12 zusammen etwa 12 bis 18 Stunden (Kalibrierung etwa 5, dann ein Seed etwa 7 bis 12,
dazu Vergleich und Bericht). Gemessen wird auf der Maschine selbst: Die Zusammenfassung der
Vorstufen nennt die Hochrechnung nach Abschnitt 12 aus `bench`, die GPU, auf der sie gemessen ist,
und ob sie über der Schwelle für die Kürzung liegt. Darüber startet das Hauptraster nicht; die
Kürzung der Ränge 2 und 4 kommt als Commit ins Repo (im Notebook über `REF` geholt) und in den
Nachtrag. Die Hochrechnung, auf der die Entscheidung beruht, hält der Launcher vor dem ersten Schritt
in `OUT/launch/hochrechnung_<experiment>.json` fest. Hat das Hauptraster begonnen, misst er nicht neu
und wendet die Schwelle nicht mehr an (über Kürzungen ist dann entschieden); er setzt es nur auf
dem GPU-Typ fort, auf dem es lief, auf einem anderen nur mit `--accept-other-gpu-type` (nach
Entscheidung, mit Vermerk im Nachtrag). Alle GPUs müssen vom selben Typ sein; der Launcher prüft das
vor jeder Arbeit.

**Mehrere getrennte Maschinen** brauchen einen gemeinsamen `OUT` (etwa denselben Ordner im Drive).
Dann statt Notebook 08: Notebook 04 auf jeder Maschine mit eigenen `SEEDS`; zuerst eine Maschine
allein, bis ihre nativen Baselines da sind (`dauerfeuer evaluate --baselines-only`), dann die
übrigen; alle GPUs vom selben Typ; zum Schluss Notebook 05.

## Ohne Notebook

```bash
pip install -e .
dauerfeuer prepare-data --config configs/pythia410m_core.yaml --out OUT --data-root DATA
dauerfeuer pilot        --config configs/pythia410m_core.yaml --out OUT --data-root DATA
dauerfeuer run-all      --config configs/pythia410m_core.yaml --out OUT --data-root DATA
dauerfeuer report       --config configs/pythia410m_core.yaml --out OUT
dauerfeuer status       --config configs/pythia410m_core.yaml --out OUT
```

`run-all` trainiert, misst, zerlegt und vergleicht; jeder Schritt überspringt, was schon fertig
ist. `report` braucht keine GPU und kein Modell: Es liest nur die Ergebnisdateien und schreibt
`OUT/runs/<experiment>/report/` (`bericht.md`, `summary.json`); `report --seeds 0,1,2` wertet nur
diese Seeds aus, wenn die Config weitere plant: ein Zwischenstand einer Teilmenge der Seeds, kein
Befund (er steht in einem eigenen Verzeichnis); nennt `--seeds` alle Seeds der Config, ist es der
vollständige Bericht. Nennt ein
Befehl mit `--seeds` oder `--arms` Paare aus Seed und Arm, die die Config nicht plant, überspringt
er sie und meldet „nicht geplant und übersprungen: …“ (mit `--gpus` im Log des Seeds); ohne diese
Optionen arbeitet er auf dem, was die Config plant, und meldet nichts. `--seeds` und `--arms` nennen
Seeds und Arme der Config, durch Kommas getrennt, jeden einmal; eine leere Liste, ein leerer oder
doppelter Eintrag oder einer, den die Config nicht hat, beendet den Befehl vor jeder Arbeit mit einer
Meldung. Optionen werden ausgeschrieben (`--gpus`, nicht `--gpu`).

Mehrere GPUs: `run-seeds --gpus 0,1,...` startet je Seed einen Prozess auf einer GPU der Liste,
höchstens einen je GPU zugleich; ein einzelner Seed läuft ebenso, auf der ersten GPU der Liste
(`--device` gilt mit `--gpus` nicht). Vorher rechnet ein Prozess auf der ersten GPU der Liste
einmal die nativen Baselines (`evaluate --baselines-only`), bei `run-all` nach den Seeds auch den
Unterraumvergleich; der aufrufende Prozess selbst belegt keine GPU. Mit `--force` rechnet allein
dieser Prozess die Baselines neu; die Prozesse der Seeds prüfen sie nur, damit jede Auswertung
dieselben starken Links liest. Die Ausgaben dieser Prozesse stehen in
`OUT/runs/<experiment>/logs/`. Der Unterraumvergleich (`compare`) hält je Dokument für jede
Entität (Arm und Seed, deren dichter Teil verglichen wird) eine float32-Karte von etwa 62 MiB
(T = 1 024, 16 Köpfe) und für F Karten in float64; für die drei Seeds des Hauptrasters
(24 Entitäten) ergibt diese Rechnung etwa 3 GiB auf dem Gerät, auf dem er rechnet (geschätzt,
nicht gemessen); der Bedarf wächst linear mit der Zahl der Seeds.

## Aufbau

| Pfad | Inhalt |
|---|---|
| `dauerfeuer/` | Code: Daten, Adapter für die Attention-Schicht, Neuronen, Training, Messung, Zerlegung, Unterraumvergleich, Entscheidungsregel, Bericht |
| `configs/` | ein YAML je Experiment; jeder Wert ist als geprüft, aus der Quelle oder als Annahme markiert |
| `notebooks/` | dünne Notebooks, erzeugt von `scripts/build_notebooks.py` |
| `tests/` | Tests mit bekannten Antworten auf winzigen Modellen beider Architekturen |
| `docs/` | Präregistrierung, Entscheidungen, Quellenprüfung, Nachtrag, Befund |

Ein Arm einer Config mit `center_inputs: false` zentriert seine Eingabe nicht (Standard: an; jede
mitgelieferte Config zentriert jeden Arm; Präregistrierung, Abschnitte 2 und 13). Der Abschnitt
`design` einer Config nennt die Art des Experiments (`kind`: `main_grid`, `calibration`,
`exploratory` oder `smoke`); `kind: null` lädt nur, wenn der Abschnitt sonst nichts angibt.

Tests: `pip install -e ".[dev]" && pytest tests -q` (CPU, ohne Netz außer den markierten Tests).
