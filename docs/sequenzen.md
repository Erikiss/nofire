# Dauerfeuer auf Basen- und Aminosäurefolgen · explorativ

Die semantische Probe fand in den beiden untersuchten Fenstern der 200 Testdokumente
keine Treffer dieser zwei Arten. Dieser Lauf sucht gezielt weitere Dokumente und vergleicht
die Folge-Tokens mit den übrigen Tokens im selben Text. Das Urteil „nicht entscheidbar“
bleibt unverändert. Die Muster erfassen auch zufällig passende Zeichenketten.
Eine biologische Herkunft oder Funktion der Treffer ist damit nicht belegt.

## Start

Im installierten Checkout genügt ein Befehl.

```bash
python -m dauerfeuer.sequenzen --out OUT --data-root DATA
```

- `OUT` enthält das abgeschlossene Hauptraster, die Charakterisierung und
  `explorativ/entropie/` mit `summary.json`, `seed<S>_masks.npz` und den Dateien
  `offset0/native.npz` und `offset0/seed<S>.npz`.
- `DATA` bezeichnet den Pool oder sein übergeordnetes Verzeichnis. Benötigt werden
  `manifest.json` und `eval_docs.npy`. Ohne `--data-root` gilt die Suche der
  [Entropie-Auswertung](entropie.md). Trainingsdaten aus dem vorbereiteten Pool
  und die Array-Datei des Stream-Splits sind entbehrlich.
- Der Lauf lädt bei Bedarf nur das konfigurierte Modell mit Tokenizer und die
  Pile-Quelldateien. Er trainiert nichts. Modell und Datenrevisionen folgen
  `configs/pythia410m_core.yaml`. Wenn alles im Cache liegt, ist auch ein Lauf
  mit `HF_HUB_OFFLINE=1` möglich.
- Standard ist CUDA mit acht Dokumenten pro Batch, sonst CPU mit zwei.
  `--device cpu` erzwingt die CPU, `--batch-docs 1` senkt den Speicherbedarf.

## Abgleich vor der Suche

Für Pythia-410m, Schicht 10, misst der Lauf das erste Fenster der Testdokumente
0, 1 und 2 erneut. Weitere Dokumente können den Batch auffüllen. Nur die ersten
drei zählen für den Abgleich. Er prüft die Identität von Konfiguration, Testdaten,
Head-Klassen und Gewichten anhand der Entropie-Auswertung. Die gespeicherten
dichten Masken werden je Seed, Arm und Seite direkt eingelesen und auf Form und
Anzahl je Head geprüft. Ihre Schwelle war eine Feuerrate von mindestens 20 % im
primären Fenster. Die neuen Texte ändern diese Zuordnung nicht.

Die maximalen absoluten Abweichungen betreffen jedes Token und bei den Armen
jeden Head aller Seeds. Als **numerische Annahme** erlauben wir für H und S
bis zu 0,002 Nat, für die KA-Lücke bis zu 0,005 Nat. Ein ReLU-Wert nahe null
kann bei anderer Batchgröße die Seite wechseln. Je Seed, Arm und Seite darf
bei höchstens 0,1 % der verglichenen Token-Head-Paare die Zahl aktiver dichter
Neuronen abweichen, jeweils um höchstens eins. Der Bericht zeigt die maximale
Auswirkung in Prozentpunkten. Bei Überschreitung schreibt der Lauf die Diagnose
und endet mit Fehlerstatus vor der Suche. Fehlende oder unpassende Eingabedateien
lösen unmittelbar einen Fehler aus.

## Auswahl

1. `data.iter_documents` liest aus `monology/pile-uncopyrighted` zuerst
   `test.jsonl.zst`, danach `val.jsonl.zst`, jeweils in Dateireihenfolge.
   Die SHA-256-Prüfsummen werden mit dem Pool-Manifest abgeglichen.
   Die nullbasierten Paare aus Datei und Dokumentindex in `eval_doc_meta`
   und `stream_val_doc_meta` sind gesperrt. Auch Kopien der gesperrten oder
   bereits aufgenommenen Texte entfallen, verglichen nach Unicode-Normalisierung NFC.
2. Die Suchmuster stammen direkt aus `dauerfeuer/semantik.py`. `GENCODE` verlangt
   mindestens zehn Buchstaben aus A/C/G/T/U, einheitlich groß oder klein.
   `AMINO` verlangt mindestens 15 Großbuchstaben aus den 20 Einbuchstaben-Codes.
   `not_dna` schließt Treffer aus, die ausschließlich aus A/C/G/T/U/N bestehen.
   Auf beiden Seiten darf kein weiterer ASCII-Buchstabe stehen. Ein schneller
   Vorfilter spart Tokenisierung. Ausschlaggebend sind die Bytes der Tokens im
   vollständigen Dokument. Wie in der semantischen Probe genügt eine Überlappung
   mit dem Treffer. Leere Spezialtokens zählen nicht.
3. Ein Dokument braucht mindestens 1.024 Tokens. **Annahme für Mischtexte** ist
   ein gemeinsames Fenster um den ersten Treffer einer der beiden Arten. Für
   dessen erstes Token mit Index `t` und Dokumentlänge `L` beginnt das Fenster
   bei `min(max(t − 512, 0), L − 1024)`. Durch die Suche vor dem Schnitt entstehen
   an den Rändern keine künstlichen Treffer. Mehrere Folgen derselben Art zählen
   zusammen. Ein Token zählt je Art höchstens einmal.
4. Je Art werden die ersten 100 Dokumente mit mindestens 20 zugehörigen Tokens im
   Fenster aufgenommen. Ein gemeinsames Fenster wird nur einmal gemessen. Die erste
   Position zählt für die Auswahl. Im Vergleich entfällt sie wegen der fehlenden
   vorherigen Vorhersage. Dokumente ohne verbleibende Vergleichstokens tragen dazu
   nichts bei. Unter zehn Dokumenten mit beiden Gruppen erscheinen nur die Anzahlen.

**Einschränkung.** Ein Anfangsstück der Validierungsdatei diente dem Training
der Q/K-Arme. Treffer aus diesem Bereich bleiben gemäß der Suche in beiden
Dateien enthalten. Der Bericht zählt sie anhand von `counts.train.last_doc` im
Manifest. Das letzte Trainingsdokument kann nur teilweise verwendet worden sein.
Andere gemeinsame Textpassagen und das Vortraining von Pythia sind damit nicht geprüft.

## Messung und Auswertung

H(t) ist die Entropie der nativen Vorhersage nach Token t. H(t−1) und das Surprisal
S(t) des gelesenen Tokens stammen aus der vorherigen Vorhersage. Alle drei Größen
sind in Nats. Die KA-Lücke ist je Query-Head die Differenz
`KL(nativ ‖ A1) − KL(nativ ‖ A2)` der Attention-Muster. Positive Werte begünstigen
A2. Berichtet werden das Mittel der inhaltlichen Heads und das aller Heads.
Für A2 und A2dense wird der Anteil aktiver dichter Neuronen (ReLU > 0) pro Head
getrennt für Query und Key in Prozent gemessen. Wie in der semantischen Probe
zählt jeder Head mit mindestens einem dichten Neuron gleich. Im Mittelpunkt steht
A2 Query. Die weiteren drei Anteile dienen als Ergänzung.

Für jede Art und jeden Seed 0, 1 und 2 separat vergleicht der Lauf die Mittelwerte
der Folge-Tokens und ihres Komplements. Die übrigen Tokens können also auch Treffer
der anderen Art enthalten. Der rohe Vergleich gewichtet jedes Token gleich.
Der bereinigte Vergleich verwendet wie `semantik.Fit` die mittleren Residuen nach
gemeinsamer linearer Anpassung an S(t), H(t−1) und H(t). Ein eigener Achsenabschnitt
gilt je Dokument und Positionsbereich [0, 32), [32, 128) und [128, 1.024).
Die Differenz ist immer Folge minus übrige Tokens, in Nats bzw. Prozentpunkten.

Die 95-%-Perzentilintervalle beruhen auf 2.000 Ziehungen ganzer Dokumente mit
Zurücklegen, Startwert 0. Beide Seiten der Differenz, alle Messgrößen und Seeds
einer Art verwenden dieselben Ziehungen. Die Anpassungen werden je Ziehung neu
berechnet. Bei fehlenden Heads oder singulären Modellen kann ein Schätzwert
fehlen. Intervalle verwenden die gültigen Ziehungen. Die Analyse ist explorativ,
ohne Korrektur für Mehrfachvergleiche. `--reps` ändert die Zahl der Ziehungen.

Ab 2.000 auswertbaren Aminosäure-Tokens erhält jeder der 20 Buchstaben ein
gemeinsam geschätztes Gewicht für das dichte Feuern von A2 Query. Nur Buchstaben
innerhalb der Treffer zählen, auch bei Tokens über einem Rand. Die Regression
verwendet nur Folge-Tokens und dieselben Kontrollgrößen wie oben. Spearmans ρ
vergleicht die 20 Gewichte mit der Kyte-Doolittle-Skala (1982,
DOI `10.1016/0022-2836(82)90515-0`). Gleiche Werte erhalten mittlere Ränge.
Jede Ziehung berechnet die Ränge neu. Fehlen Gewichte oder sind alle gleich,
entfällt die Korrelation. Der Vergleich untersucht eine Assoziation des Sprachmodells.

## Ausgabe und Tests

Der Lauf schreibt `bericht.md` und `summary.json` nach `OUT/explorativ/sequenzen/`.
Das JSON enthält unter `check` den Abgleich, unter `scan` die gelesenen Dateien und
unter `groups` die Anzahlen sowie bei ausreichender Fallzahl die Dokumentindizes,
Fensterstarts und Ergebnisse je Seed. `raw` und `adjusted` enthalten jeweils
beide Mittelwerte und die gepaarte Differenz. `n_boot` zählt gültige Ziehungen.
Die Dokumenttexte und Token-IDs werden nicht ausgegeben.

```bash
python -m pytest tests/test_sequenzen*.py tests/test_semantik.py tests/test_entropie*.py
```
