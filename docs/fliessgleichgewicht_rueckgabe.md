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

## Nachtrag von Claude, 30.12.2026, vor dem Rasterlauf

**Geprüft.** Messung, Vorhersagen und Plan bleiben, wie sie in `dd0d4e5` stehen. Die 34 neuen
Tests bestehen. In der übrigen Suite scheitern fünf Tests in `test_evaluate.py` und `test_paircheck.py`,
dieselben auch auf `902b09f`. Acht Tests der Notebooks brauchen den Befehl `dauerfeuer` im Suchpfad.

**Nummern.** V11 bis V15 heißen auch Vorhersagen aus zwei parallelen Studien, dem Gegenereignis und
der Entstehung. Außerhalb dieser Dateien heißen die hiesigen „Strömung-V9“ bis „Strömung-V13“.

### Ein Befehl

Auf der Maschine des Hauptrasters, in einem eigenen Checkout neben laufenden Arbeiten:

```bash
nohup bash scripts/fliessgleichgewicht_gpu.sh > ~/stroemung.log 2>&1 &
```

Das [Skript](../scripts/fliessgleichgewicht_gpu.sh) prüft Umgebung, Plan und Eingaben, rechnet fehlende
Aktivierungen nach und startet dann die CPU-Phase, die Ergänzung unten und die Eingriffe. Derselbe Befehl
setzt einen abgebrochenen Lauf fort und verliert dabei auf der CPU nur die Rechnungen, die gerade liefen.
Nach jedem Teil liegt der Stand in `~/stroemung_ergebnis.tar.gz`. V9, V10, V11 und V13 stehen schon nach
der CPU-Phase fest. Die GPU braucht nur V12 und F3.

Die zwölf Rechnungen der CPU-Phase sind voneinander unabhängig.
[`stroemung_lauf.py`](../dauerfeuer/stroemung_lauf.py) lässt sie nebeneinander laufen, ohne die
festgeschriebenen Dateien zu ändern. Das Ergebnis ist bitgleich mit dem Lauf nacheinander
([Test](../tests/test_stroemung_lauf.py)).

**Aufwand.** Eine Rechnung mit 200 Dokumenten brauchte in der Testumgebung 16 bis 18 Minuten auf einem Kern
und in der Spitze 5,7 GiB. Mit zwölf nebeneinander dauert die CPU-Phase damit rund 20 Minuten statt drei bis
fünf Stunden, die Ergänzung danach rund 15 Minuten. Für die Eingriffe gilt weiter die Schätzung unten. Auf
einer GPU sind sie noch nicht gelaufen.

Ohne diese Maschine geht es mit der Sicherung des Hauptrasters auf Colab:
[Notebook 09](../notebooks/09_stroemung.ipynb).

### Eine Zufallsgruppe ist zu wenig

Der Lauf vergleicht A2 je Head und Seite mit einer einzigen Zufallsgruppe. Seine Intervalle losen die
Dokumente neu, die Zufallsgruppe nicht. Zwei Zufallsgruppen dürften sich danach nur in 5 % der Fälle
unterscheiden, denn ihre wahre Differenz ist null. Auf den echten Dokumenten und Eingängen waren es
44 bis 91 %. Gemessen am dichten Block wie in V10, mit 158 Neuronen (Query) und 136 (Key) wie bei A2 in
Seed 0 und Raten zwischen 45 und 92 %, je zwölf Gruppen und alle 66 Paare. Die Leser von A2 lagen
hier nicht vor. Die Mischungen stammen deshalb aus der ursprünglichen Q- und K-Abbildung des Heads.

| Zufallsgruppe | Stärke im Mittel | Streuung zwischen Gruppen | Standardfehler über Dokumente | Intervalle ohne null |
|---|---|---|---|---|
| Query, Zufallsrichtungen | 0,0086 | 0,0007 | 0,0003 | 40 von 66 |
| Key, Zufallsrichtungen | 0,0071 | 0,0004 | 0,0003 | 29 von 66 |
| Query, Mischungen | 0,0253 | 0,0021 | 0,0005 | 48 von 66 |
| Key, Mischungen | 0,0249 | 0,0034 | 0,0005 | 60 von 66 |

V10 lässt sich so kaum durch Zufall bestätigen, denn alle zwölf Kontraste müssen über null liegen. Für
„widerlegt“ genügt dagegen einer unter null. Unterscheidet sich der dichte Block gar nicht vom Zufall,
kommt trotzdem fast immer „widerlegt“ heraus statt „offen“.

**Die Ergänzung steht vor der ersten Messung fest.**
[`stroemung_panels.py`](../dauerfeuer/stroemung_panels.py) lost in jeder der 2 000 Ziehungen auch die
Zufallsgruppe neu, für V10 aus je vierzig, für V9 und die Karte der Bedingungen aus je acht. Bei V11
losen die Ziehungen die Heads neu. Die Regel für die Intervalle bleibt. Wenige Gruppen zeigen ihre Streuung
zu klein, deshalb wird der Abstand zum Mittel von n Gruppen mit √((n+1)/(n−1)) gestreckt.

Geprüft auf den echten Dokumenten, indem reihum eine von 20 Zufallsgruppen die Rolle von A2 spielt. Die wahre
Differenz ist dann null. Mit fester Gruppe schließen 58 % der Intervalle die Null aus, mit neu geloster noch
4,6 % (V10, 480 Vergleiche) und 5,6 % im Mittel dreier Seeds (wie V9, 160 Vergleiche). Keine der 160 Zellen
galt fälschlich als Strömung. Wortlaut und Prüfsumme stehen im
[Laufbuch](../checks/stroemung_panels/ledger.jsonl), das Ergebnis in `zufallsgruppen.md` neben dem Bericht.

Die Karte zeigt dort den dichten Block und alle 128 Neuronen getrennt. Rund 92 % der Neuronen von A2
feuern fast nie, und die Weißung gibt ihnen volles Gewicht. Schon bei Zufallslesern mit diesen Raten liegt
der Wert aller 128 Neuronen rund viermal so hoch wie der des dichten Blocks (Query 0,043 gegen 0,010, Key
0,034 gegen 0,007). Die Karte im Bericht und V9 beschreiben deshalb eher die seltenen Neuronen als das
Dauerfeuer.

**So wird gelesen.** Die Urteile des festgeschriebenen Laufs bleiben stehen. Als Befund gilt nur, was auch
mit neu geloster Gruppe hält. V12 vergleicht Aufteilungen innerhalb von A2 und braucht keine Zufallsgruppe.
V13 benutzt die eine Zufallsgruppe ebenfalls, hat aber keine Ergänzung und ist nur ein Hinweis.

### Was die Vorhersagen nicht hergeben

- V11 vergleicht absolute Störungen. Schwache und seltene Teile stören immer wenig. Ein positives V11
  spricht nur dann für getrennte Teile, wenn diese Teile selbst stärker strömen als der Zufall.
- V13 kann auch entstehen, wenn Strömung und Gewinn beide an der Größe der Bedingung hängen.
- Die Suche kennt nur zwei Gruppen aus zwei oder drei Neuronen je Head. Größere Teile bleiben unsichtbar.

### Generalprobe

Echte Dokumente, echte Eingänge von Schicht 10 und echte Bedingungen, aber künstliche Neuronen mit einem
Ratenprofil wie bei A2. In einem Arm lesen sie zufällige Richtungen. Dort gibt es keine eigene Strömung. Im
anderen lesen sie Mischungen der ursprünglichen Q- und K-Abbildung. Dort gibt es eigene Strömung, aber
keinen Vorsprung vor anderen Mischungen.

| V10 auf 200 Dokumenten | Feste Zufallsgruppe, 20 reihum | Neu geloste Gruppe |
|---|---|---|
| Zufällige Richtungen | 20-mal „widerlegt“ | „offen“, 2 von 12 Intervallen ohne null |
| Mischungen gegen Zufallsrichtungen | alle Intervalle über null | 6 von 6 über null |
| Mischungen gegen neue Mischungen | 80 % der Intervalle ohne null | 2 von 6 ohne null, eines über und eines unter null |

Der Arm aus Mischungen heißt damit auch in der Ergänzung „widerlegt“, denn dafür genügt nach der Regel ein
Intervall unter null. Zwölf Intervalle ohne Korrektur für ihre Zahl enthalten so etwas auch ohne echten
Unterschied öfter. Bei V10 zählen deshalb die einzelnen Kontraste mehr als das Urteil.

Neun der zwölf Rechnungen der CPU-Phase liefen mit allen 200 Dokumenten durch, dann ging in der Testumgebung
der Speicher aus. Seitdem sichert jede Rechnung ihr Ergebnis. Den ganzen Weg von den Eingängen bis zu
Bericht und Ergänzung durchlief die Auswertung mit 60 Dokumenten. Für die zufälligen Richtungen stand bei V10
im Bericht „widerlegt“, mit 7 von 12 Intervallen ohne null, in der Ergänzung „offen“, mit 2. Von den 96 Zellen
ihrer Karte galt keine als Strömung.

Für die Mischungen findet dieselbe Karte Strömung im dichten Block, je Seite in 11 von 24 Bedingungen. V11 liegt
dort unter null: Neuronen, die dieselbe Abbildung lesen, strömen zwar, aber nicht unabhängig voneinander. Das
liegt nicht am absoluten Maß. Auch als Anteil der größtmöglichen Störung liegen ihre Teile in 91 von 96 Heads
über den Zufallsteilen. Die Auswertung unterscheidet also Zufall, Strömung und voneinander abhängige
Strömungen. Einen Arm mit getrennten Strömungen enthielt die Probe nicht. Dafür stehen bisher nur Codex'
Modellfälle.

Die Eingriffe liefen mit den 31 Auswahlen eines Seeds am echten Modell für ein Dokument auf der CPU. Geprüft
ist damit ihre Funktion, nicht ihre Dauer auf der GPU.

**Ein echtes Ergebnis gibt es schon.** Die native Gegenprobe des Berichts braucht kein A2, nur Pythia und den
Text. Sie misst die ersten 48 Dokumente in Fenster 0. „Ohne Zeitpfeil“ ist ein künstlicher Text, in dem jede
Tokenfolge vorwärts so häufig ist wie rückwärts.

| Leser | Echter Text | Ohne Zeitpfeil | Reihenfolge gemischt |
|---|---|---|---|
| Query | 1,45 [1,35 bis 1,56] | 1,49 [1,48 bis 1,51] | 0,00 |
| Key | 1,67 [1,56 bis 1,80] | 1,80 [1,78 bis 1,82] | 0,00 |
| Zufallsrichtungen | 0,74 [0,68 bis 0,87] | 0,96 [0,95 bis 0,98] | 0,00 |

Die Eingänge von Schicht 10 strömen also, und sie strömen auch dann, wenn der Text selbst keine Richtung hat.
Diese Strömung entsteht schon im Modell, das nur zurückschaut. Ob das Dauerfeuer von A2 darüber hinaus
strömt, zeigt erst der Rasterlauf.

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
