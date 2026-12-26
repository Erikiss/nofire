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
- Zweite Stufe (SPD/VPD, Centered J-Lens), erst wenn die erste steht: [`docs/stufe2_plan.md`](docs/stufe2_plan.md)

## Notebooks (Colab)

Jedes Notebook ist dünn: Es holt den Code, prüft die GPU und startet einen Befehl. Jeder Lauf
setzt nach einer Unterbrechung dort fort, wo er stand; Zwischenstände und Ergebnisse liegen in
`OUT` (z. B. ein Ordner im eingehängten Drive). Das Repo ist privat: Colab braucht Zugriff auf
private GitHub-Repos (beim ersten Öffnen über GitHub anmelden und „Include private repos“
wählen), und das Notebook braucht ein GitHub-Token mit Lesezugriff als Colab-Secret
`GITHUB_TOKEN` (Schlüssel-Symbol links, für das Notebook freigeben).

Die Links zeigen auf den Zweig `claude/cool-thompson-krzd5p`. Ob Colab den Schrägstrich im
Zweignamen in einem Link richtig liest, ist nicht geprüft. Öffnet ein Link nicht, geht es über
„Datei → Notebook öffnen → GitHub“: Repo `Erikiss/dauegoodfire`, Zweig
`claude/cool-thompson-krzd5p`, dann das Notebook wählen. Den Code holt jedes Notebook selbst
(Feld `REF`).

| Notebook | Zweck | GPU |
|---|---|---|
| [00 Rauchtest](https://colab.research.google.com/github/Erikiss/dauegoodfire/blob/claude/cool-thompson-krzd5p/notebooks/00_rauchtest.ipynb) | die ganze Kette mit pythia-70m in Miniatur, inhaltlich wertlos | nein |
| [01 Charakterisierung](https://colab.research.google.com/github/Erikiss/dauegoodfire/blob/claude/cool-thompson-krzd5p/notebooks/01_charakterisierung.ipynb) | Heads des nativen Pythia-410m, Wahl der Schicht | ja (geht auch auf CPU, langsam) |
| [02 Kalibrierung Qwen3](https://colab.research.google.com/github/Erikiss/dauegoodfire/blob/claude/cool-thompson-krzd5p/notebooks/02_kalibrierung_qwen.ipynb) | Arm 1 auf Qwen3-1.7B, Schicht 12, gegen Tabelle 7 der Quelle | ja |
| [03 Pilot Pythia](https://colab.research.google.com/github/Erikiss/dauegoodfire/blob/claude/cool-thompson-krzd5p/notebooks/03_pilot_pythia.ipynb) | Lernraten-Faktor und Koeffizient nach der vorab festgelegten Regel | ja |
| [04 Hauptraster Pythia](https://colab.research.google.com/github/Erikiss/dauegoodfire/blob/claude/cool-thompson-krzd5p/notebooks/04_hauptraster_pythia.ipynb) | alle Arme, alle Seeds; startet erst nach Freigabe | ja |
| [05 Auswertung](https://colab.research.google.com/github/Erikiss/dauegoodfire/blob/claude/cool-thompson-krzd5p/notebooks/05_auswertung.ipynb) | Bericht und Urteil aus den Ergebnisdateien | nein |
| [06 Checkpoints](https://colab.research.google.com/github/Erikiss/dauegoodfire/blob/claude/cool-thompson-krzd5p/notebooks/06_checkpoints.ipynb) | explorativ: Trainings-Checkpoints von Pythia | ja |
| [07 Qwen3 Arm 2](https://colab.research.google.com/github/Erikiss/dauegoodfire/blob/claude/cool-thompson-krzd5p/notebooks/07_qwen_arm2.ipynb) | explorativ: Budget-Arm auf Qwen3-1.7B | ja |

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
`OUT/runs/<experiment>/report/` (`bericht.md`, `summary.json`). Mehrere GPUs:
`run-seeds --gpus 0,1,...`.

## Aufbau

| Pfad | Inhalt |
|---|---|
| `dauerfeuer/` | Code: Daten, Adapter für die Attention-Schicht, Neuronen, Training, Messung, Zerlegung, Unterraumvergleich, Entscheidungsregel, Bericht |
| `configs/` | ein YAML je Experiment; jeder Wert ist als geprüft, aus der Quelle oder als Annahme markiert |
| `notebooks/` | dünne Notebooks, erzeugt von `scripts/build_notebooks.py` |
| `tests/` | Tests mit bekannten Antworten auf winzigen Modellen beider Architekturen |
| `docs/` | Präregistrierung, Entscheidungen, Quellenprüfung, Nachtrag, Befund |

Tests: `pip install -e ".[dev]" && pytest tests -q` (CPU, ohne Netz außer den markierten Tests).
