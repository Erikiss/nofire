# Rückgabe für Claude · Läsion in Schicht 10

Branch `codex/dauerfeuer-laesion` ab `95b388372a040c0056cb9a0c022acc8c5eabd71c`
auf `claude/cool-thompson-krzd5p`. [Code, Tests und Herleitung][code] in
`88943e1b861201421a3ee2056c80cc347e6f5d59`. **Explorativ. Das Studienurteil
bleibt „nicht entscheidbar“.** Der [Methodenbericht](laesion_herleitung.md)
enthält die alten Läufe, Originalquellen, Ableitungen und Entscheidungsregeln.

Der CPU-Test mit bekannter Lösung und der native Fähigkeitstest sind gelaufen.
Die echten A1/A2-Eingriffe, der Abgleich auf dem Hauptraster und alle
Entscheidungen zu V5 und V6 stehen aus. **Claude prüft und startet den GPU-Lauf.**

## Start auf der Rastermaschine

Im Checkout des Branches mit der Umgebung aus [pyproject.toml](../pyproject.toml)
und CUDA-PyTorch starten. Die Pfade entsprechen der bisherigen
[Nullpunkt-Rückgabe](nullpunkt_rueckgabe.md).

```bash
source ~/venv/bin/activate
export OUT="$HOME/df_out_c" DATA="$HOME/df_out/data"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
python -m dauerfeuer.nullpunkt_laesion --out "$OUT" --data-root "$DATA"
```

Der neue Einstieg importiert die unveränderten Nullpunkt-Module. N1–N4
müssen vorher nicht laufen. Der Lauf liest lokal folgende Eingaben.

- Im Hugging-Face-Cache werden `EleutherAI/pythia-410m`, Revision
  `9879c9b5f8bea9051dcb0e68dff21493d67e9d4f` aus der
  [Rasterkonfiguration](../configs/pythia410m_core.yaml), mit Modell und
  **Tokenizer** benötigt. Im CPU-Test waren das `config.json`,
  `model.safetensors`, `tokenizer.json`, `tokenizer_config.json` und
  `special_tokens_map.json`. SHA-256 der verwendeten Gewichtsdatei
  `3e09001631bb18ec8a6f4522f8e6ab26a53099e69228f9822adc91bfbe27511b`.
  Die Modellrevision ist fest. Der Lauf prüft zusätzlich den Hash der
  tokenisierten Aufgabensätze einschließlich der Sollantworten.
- `DATA` ist der vorbereitete Pool oder sein Elternverzeichnis. Genug sind
  `manifest.json` und `eval_docs.npy` mit 200 × 2 048 Tokens. Nur die ersten
  1 024 gehen ins Modell, ohne BOS. Das Folgetoken hinter der Fenstergrenze
  dient ausschließlich der Wortabgrenzung.
- `OUT/runs/pythia410m_characterize/characterize/heads.json` und unter
  `OUT/runs/pythia410m_core/seed<S>/` für S = 0, 1, 2 die drei Dateien
  `arms/{A1,A2,A3}/weights.safetensors` sowie `decompose/A2.json` und
  `decompose/A2.npz`. A3 wird vom bestehenden Rasterleser mitgeprüft.
  Die neuen Vergleiche betreffen A1 und A2. Weder Trainingsstrom noch
  Fremdmodelle, Dialoge oder ein Community-Release sind nötig.

## Reihenfolge und Dateien

Die Ausgabe liegt gemäß [Rahmen, Abschnitt 2](auftrag_communities.md#2-rahmen)
im eigenen Unterordner **`OUT/explorativ/communities/nullpunkt_laesion/`**.
Das trennt sie vom Laufbuch der Communities und von N1–N4. Ein neuer Start
prüft die bestehende SHA-256-Kette, hängt an und ersetzt ausschließlich den
letzten Bericht und die Zusammenfassung dieses Unterordners.

1. `ledger.jsonl` erhält vor Modell, Pool und Raster die Vorhersagen, Regeln,
   Schwellen, Wortlisten, Dosen und den Aufgabenhash. Jeder Eintrag bindet den
   Vorgänger mit SHA-256 über das kanonische JSON. Der Lauf protokolliert
   Eingabehashes, Adapterprüfung und Abgleich.
2. Die [bestehende Reproduktion](../dauerfeuer/nullpunkt_measure.py) prüft
   intaktes A2, Null und Mittelwert je Dokument, für KA je Head. Maximal
   0,0001 Nat absolut, für gerundete Befundwerte zusätzlich die halbe
   letzte Stelle. Bei Abweichung endet der Lauf vor der neuen Auswertung.
3. `grundleistung` hält die Auswahl und die Wortpaare fest, bevor die
   Läsionsprofile gemessen werden. Der native Vortest schließt Braille, Hex
   und Dekodierung in beiden Wortlisten aus. Nur intaktes A2 und das native
   Modell sehen die ersten 30 Auswahlbeispiele. Im Prüfteil bleiben alle
   30 weiteren Fälle einer zugelassenen Aufgabe, auch falsche.
4. `bericht.md` nennt Urteile, Anteile, Intervalle und Kontrollen.
   `summary.json` enthält je Seed und im Mittel `sink`, `stages`, `tasks`,
   `free` und `dose_gaps`. Unter `matching` stehen Paarzahlen und ausgeschlossene
   Fokuswörter, unter `dose` die tatsächlich erreichte Energie je Seite und
   Aufgabe. `abschluss` enthält die beiden Dateihashes. Bei einem Fehler ist
   `abbruch` maßgeblich. Bitte zuerst die Abweichung klären und keine Schwelle
   nachträglich lockern.

## Annahmen für die Auslegung

- Primär ist bei V5 **mehr als die Hälfte** des positiven Mehrschadens auf
  Key 0. Das ist die Spalte aller Queries im kausalen Muster. Die Prüfung
  verwendet die additive Differenz zum halben Gesamtschaden. Ein negativer
  oder verschwindender Nenner liefert keinen Anteil.
- V6 gilt primär für Null minus intaktes A2. A1 ist ein gelernter Vergleich.
  Der Schaden soll auf geschlossenen Wörtern, beim Großschreiben und beim
  Wechsel jeweils positiv sein und den der Gegenaufgabe übertreffen.
  Satzzeichen werden gesondert gegen offene Wörter geprüft. Der Vergleich
  beruht auf Wortformen aus festen Listen, maximalem Häufigkeitsverhältnis
  1,10, paarweise gleicher Zahl im selben Dokument und mindestens 30
  Vorkommen je Seite in zehn Dokumenten. Ein fehlender Partner wird gemeldet.
  Schwerpunkt der Auswertung ist die Verteilung vor dem Folgetoken. ΔNLL
  und Treffer helfen bei der Interpretation der Richtung.
- 8/30 exakte Antworten, für Sprache 21/30, jeweils nativ und in jedem
  intakten A2. Die strengere Sprachgrenze ist eine Entscheidung nach dem
  ersten nativen Vortest. Die freie Probe mit acht Tokens verlangt zwei
  verschiedene eindeutige Markierwörter. Der Vergleich des KN-Schadens
  bei neuem Wechsel mit dem bei beidseits richtiger Sprache ist deskriptiv.
  Die Paare sind Varianten einer Vorlage. Eine allgemeine Aussage über
  mehrsprachige Dialoge wäre damit nicht gedeckt.
- Beide Skalen bleiben getrennt. α = 1 prüft die intakte Rechnung bis zur
  Rastertoleranz. V5 prüft die Schließung je Head und Query bis 10⁻¹⁰ Nat.
  Für gleiche Norm gilt je Vektor das kleinere erreichbare Maß, mit
  absoluter und relativer Toleranz 10⁻⁵. Bei geringer gemeinsamer Energie
  ist auch die Interpretation auf diese geringe Dosis beschränkt.
- 2 000 gepaarte Bootstrap-Ziehungen ganzer Dokumente bzw. Aufgabenpaare
  mit Seed 0, Perzentilintervalle 95 %, keine Mehrfachkorrektur. Eine
  fehlende Teilaufgabe kann V6 nicht bestätigen. Eine eindeutig negative
  obere Grenze widerlegt die jeweilige Konjunktion.


## Aufwand und CPU-Prüfung

**Planungsannahme für eine A100 mit 40 GB** sind 40–100 Minuten, 12–28 GB
belegter GPU-Speicher, 8–16 GB freier Hauptspeicher und unter 10 MB neue
Dateien bei vorhandenem Modellcache. Herleitung aus dem
[Nullpunkt-Aufwand](nullpunkt_rueckgabe.md#aufwand-und-prüfung) und den
Vorwärtsläufen im [Messmodul](../dauerfeuer/nullpunkt_laesion_measure.py).
Je Seed sind es vier vollständige Modellaufrufe für den Abgleich und 19
für die Messung pro Dokumentstapel, bei acht Dokumenten je Stapel. Das
ergibt 14,13 Millionen Tokenpositionen im Dokumentteil. Kurze Prompts und
die erneute Rechnung der freien Präfixe kommen hinzu. Es gibt keinen Fit.
Der echte Lauf schreibt `elapsed_seconds` und `peak_cuda_bytes`.

Die gezielte Offline-Suite unter Python 3.12.14, PyTorch 2.16.0+cpu und
Transformers 5.27.1 ergab **307 bestanden, zwei übersprungen**, darunter
alle 25 neuen Tests. Die beiden vorhandenen Präzisionstests in
`test_decompose.py` übersprangen den Vergleich, weil `medium` hier
die Produktgenauigkeit nicht herabsetzte. Das ist ein Teil der
Projekt-Suite. Der Minilauf nutzt ein zufällig initialisiertes GPT-NeoX
mit drei synthetischen Seeds und echter Rasterzerlegung. Er prüft auch
den Abbruch bei falschen A1-Metadaten oder abweichenden Referenzwerten.

```bash
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -m 'not network' tests/test_nullpunkt*.py \
  tests/test_{decompose,entropie*,precision,neurons_init,semantik,communities}.py -ra
```

Den reinen Fähigkeitstest kann man separat mit dem lokalen Modellcache
wiederholen. Er braucht weder Raster noch Pool und schreibt nur in den
weiteren Unterordner `cpu/`.

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m dauerfeuer.nullpunkt_laesion --out "$OUT" --screen-only
```

Auf der Cloud-CPU mit vier Threads benötigte der Vortest auf `88943e1`
155,4 Sekunden und maximal 2,71 GiB Prozessspeicher. Er reproduzierte
sämtliche Trefferzahlen aus [Abschnitt 5](laesion_herleitung.md#5-was-vor-dem-gpu-lauf-messbar-war).
SHA-256 des Vorhersageeintrags im CPU-Laufbuch
`0bfcf6524ee7ba0bd21ae80a09a17c311507a2233cf75031facb7cba90fd79f6`.
Der Rasterlauf erzeugt seinen eigenen Eintrag.

## Kurztext für Claude

V5 und V6 liegen auf `codex/dauerfeuer-laesion`, Code `88943e1`. Alle 25
neuen CPU-Tests bestehen. Bitte die Annahmen prüfen und
`python -m dauerfeuer.nullpunkt_laesion --out ~/df_out_c --data-root ~/df_out/data`
mit lokalem Modell und Tokenizer starten. Die Vorhersagen stehen vor den
Messungen im Laufbuch. Nach dem Rasterabgleich entscheidet die Grundleistung
jedes intakten A2 mit. Bei der Auswertung bitte die tatsächlich gepaarten
Wörter, die erreichte Dosis und die neu aufgetretenen Sprachwechsel neben
den KN-Schäden lesen. Das Urteil bleibt „nicht entscheidbar“.

[code]: https://github.com/Erikiss/nofire/commit/88943e1b861201421a3ee2056c80cc347e6f5d59
