# Kennlinie der Entscheidungsregel

Die Regel aus der Präregistrierung (Abschnitte 4 bis 7) läuft hier auf erfundenen
Ergebnisdateien mit bekannter Wahrheit. So sieht man vor dem Start, wie oft sie in einer Welt
mit Ja, Nein oder „nicht entscheidbar“ endet und wie oft ihr Urteil falsch ist. Gerechnet wird
mit der Auswertung des Pakets (`dauerfeuer.endpoints.analyse`), unverändert. Abschnitt 14 der
Präregistrierung fasst das Ergebnis im Absatz „Kennlinie der Regel“ zusammen, mit den Zahlen des
Regelcodes, der festgeschrieben wird (`results_fest/`). Unten steht, welche Tabellenzeile welche
Aussage trägt.

| Datei | Inhalt |
|---|---|
| `sim.py` | Simulator: Welten, Rauschmodell, ein Experiment als Eingabe für `analyse` |
| `run.py` | Läufe: ein Befehl je Lauf, fortsetzbar, eine kompakte Zeile je Experiment |
| `tables.py` | Tabellen aus den gespeicherten Zeilen, schreibt `tables.md` |
| `compare.py` | Paarvergleich: dieselben Experimente mit zwei Codeständen, exakter McNemar-Test je Zelle |
| `field_compare.py` | Vergleich Feld für Feld: jedes Feld jeder gepaarten Zeile außer `cv` und `sec` |
| `rerun.sh` | alle vier Ergebnisdateien mit dem Regelcode des Repositorys neu, dann Paarvergleich mit `results/`, Tabellen und Vergleich Feld für Feld (siehe „Gegen einen späteren Codestand prüfen“) |
| `doc_noise.py` | wie stark das armeigene Dokument-Rauschen die Seed-Mittel verschiebt (nur Daten, ohne Auswertung) |
| `tables.md` | die Tabellen dieses Laufs: was `tables.py` aus `results/` macht (`tests/test_kennlinie.py` prüft das; nach einer Änderung von `tables.py` oder `results/` neu erzeugen) |
| `results/*.jsonl.gz` | die gespeicherten Zeilen (gzip, eine JSON-Zeile je Experiment) |
| `results_fest/` | dieselben Experimente mit dem Regelcode, der festgeschrieben wird (`rerun.sh`, Stand `7e6c38d`): die Zeilen, ihre Tabellen (`tables.md`), der Paarvergleich mit `results/` (`vergleich.md`, `geaendert.json`) und der Vergleich Feld für Feld (`felder.txt`, `feldunterschiede.json`); `tests/test_kennlinie.py` prüft, dass `tables.md` das ist, was `tables.py` aus diesen Zeilen macht, und dass ihr Regelcode der des Pakets ist |
| `reference/welten3_main3.jsonl.gz` | Urteile derselben Experimente mit dem Regelcode vor der letzten Prüfrunde, nur für den Paarvergleich (nicht in den Tabellen) |

## Welten

Jede Welt ist H1 mit den genannten Änderungen. Lücke = wahres l = (KL(A1) − KL(A2)) / KL(A1).
Rückgewinn = wahres R des Pfad-Arms je Rang 0, 1, 2, 4, 8; Kontrolle = dasselbe für K0 bis K8.

| Welt | Was stimmt | Richtig wäre |
|---|---|---|
| H1 | Die Hypothese stimmt: Lücke 0,25 (mit Deckel 5 % 0,30), Rückgewinn 0,30/0,60/0,70/0,80/0,90, Kontrolle 0,02/0,04/0,05/0,06/0,08, dichter Credit 0,40/0,30 (q/k), Restschaden bei Rang 8 3 %, F von Block und Pfad 0,90 | Ja |
| H2 | Sie stimmt knapp: Lücke 0,12, Rückgewinn 0,20/0,35/0,45/0,55/0,65, Kontrolle 0,10 | Ja oder ne, nie Nein |
| N1 | keine Lücke und kein dichtes Neuron (E1 und E2 falsch) | Nein |
| N2g0, N2g2, N2g5 | Lücke 0, 0,02, 0,05 (E2 falsch) | Nein oder ne, nie Ja |
| N3 | Pfad und Kontrolle holen gleich viel zurück, 0,60 (Kapazität falsch) | Nein oder ne, nie Ja |
| N4 | Rückgewinn 0,05/0,10/0,12/0,15/0,20 (E3 falsch) | Nein |
| N5 | F von Block und Pfad 0,10 (Unterraum falsch) | Nein |
| N6 | Restschaden bei Rang 8 40 % (E4 falsch: nicht ersetzbar) | Nein |
| A1 | Artefakt: Lücke 0,01 (auch mit Deckel 5 %), Budget-Parität an der Toleranz 1,02, Rückgewinn und Kontrolle 0 | nie Ja, ein Nein nur über E2 |
| A2 | Rückgewinn 0,50 und Kontrolle 0,45 in jedem Rang: keine Mehrheit, Vorsprung 5 % der Lücke | meist ne; ein Nein über Kapazität ist richtig |
| A3 | A2 ist im dritten Seed ausgefallen (dort keine Lücke), sonst H1 | ne |
| A4 | Der Deckel 5 % kostet nichts (A2c5 = A1c5), sonst H1 | ne (Regel 4 verlangt E2 auch mit 5 %) |

Falsch ist ein Ja in den Welten N und A, ein Nein in H1, H2, A3 und A4, in A1 ein Nein, das
nicht allein auf E2 ruht.

## Rauschmodell

Das sind Annahmen dieser Simulation, keine Eigenschaften der echten Modelle. Einzelheiten stehen
im Kopf von `sim.py`.

- Seed-Mittel von Arm a, Seed s, Maß m (in Vielfachen von KL_m(A1)): Stufe des Arms plus ein
  gemeinsamer Anteil aller Arme des Seeds (Standardabweichung 0 oder 3 τ) plus ein armeigener
  Anteil (Standardabweichung τ). Beide normalverteilt, KA und KN mit Korrelation 0,5.
- Je Dokument: ein lognormaler Faktor, den alle Arme und Seeds teilen (log-Standardabweichung sg
  = 0,5, 0,75 oder 1,0), mal armeigenes lognormales Rauschen (log-Standardabweichung su = 0,05,
  0,15 oder 0,30 für KA, 1,5 su für KN). Die Hälfte seiner Varianz teilen die Seeds eines Arms.
  Experiment idx nutzt die Einstellung idx mod 9 des Rasters sg × su.
- Nichts wird normiert. Das armeigene Dokument-Rauschen verschiebt deshalb auch die Seed-Mittel
  eines Arms, und bei großem su nicht wenig: Allein dadurch haben sie eine Standardabweichung von
  0,3 bis 0,4 % von KL(A1) für KA und 0,5 bis 0,7 % für KN bei su = 0,05, von 0,9 bis 1,3 % und
  1,4 bis 1,9 % bei su = 0,15 und von 1,9 bis 2,6 % und 2,8 bis 4,3 % bei su = 0,30 (Spanne über
  sg; `doc_noise.py`, 200 Experimente je Einstellung). Etwa die Hälfte dieser Varianz wechselt von
  Seed zu Seed. Bei su = 0,30 und τ = 1 % streuen die Seed-Mittel eines Arms deshalb 1,7- bis
  3-mal so stark wie τ allein; τ unterschätzt dann die Seed-Streuung, die das Seed-Kriterium und
  die Klauseln „in jedem Seed“ sehen. Die andere Hälfte teilen die Seeds eines Arms. Beide Hälften
  hängen an den Dokumenten, der Bootstrap über Dokumente sieht sie also; τ sieht er nicht.
- Trainingsziel: 0,3 × (Stufe + gemeinsamer Anteil + armeigener Anteil), Korrelation 0,8 mit dem
  armeigenen Anteil von KA. Kein Arm ist wirklich schlechter trainiert als sein Spezialfall; ein
  „nicht austrainiert“ ist immer Zufall.
- Dichte Blöcke, Nachbarn, Unterraum-Summen und Links tragen ihr eigenes, festes Rauschen. Die
  Messkette besteht immer, jede Variante läuft, kein Arm ist gekürzt.
- Budget-Parität: Jeder Budget-Arm hat 0,99 der aktiven Neuronen seines Deckel-Arms (Welt A1:
  1,02, die Toleranz des Stroms), im Strom und auf den Auswertungsdokumenten, je Head höchstens
  1,02. Auf den Auswertungsdokumenten liegt das zwischen 95 und 105 %; was E2 dort fordert
  (Abschnitt 5), gilt also immer. Die geglättete Lücke im Treue-Fehler der Trainings-Batches ist
  0,10 bei 75 % und 0,09 am Ende, der Treue-Fehler von A1 am Ende 1,0 (`training_gap`, `cap_end`
  seit Welle 3b): Die Lücke wächst nicht, der Auslöser „A2 holt noch auf“ (Abschnitt 4) ist
  geprüft und greift nie, und der Vorbehalt „Die Lücke schrumpft noch“ gilt nie.

## Zellen und Umfang

- Drei Seeds, 200 Dokumente; für den Vergleich drei gegen fünf Seeds eigene Experimente mit fünf
  Seeds (die 3-Seed-Auswertung nimmt ihre Seeds 0 bis 2).
- τ = 1, 2 oder 5 % von KL(A1), gemeinsamer Anteil 0 oder 3 τ: sechs Zellen je Welt.
- Bootstrap mit 4 000 Ziehungen (Mediane 500), `boot_seed` 0. Die Präregistrierung verlangt
  100 000 (10 000). Der kleinste p-Wert ist hier 2/4 001 ≈ 0,0005, knappe Holm-Entscheidungen
  fallen deshalb gröber aus.
- Experimente je Zelle (idx 0 bis N − 1, jede der neun Einstellungen von sg und su gleich oft):

  | Welten | Seeds | τ | Experimente je Zelle | Datei |
  |---|---|---|---:|---|
  | H1, A3, A4 | 3 | 1, 2, 5 % | 540 | `results/h1_a3_a4.jsonl.gz` |
  | H2 | 3 | 1, 2, 5 % | 108 | `results/h2.jsonl.gz` |
  | N1 bis N6, A1, A2 | 3 | 1, 2, 5 % | 108 | `results/n_a1_a2.jsonl.gz` |
  | H1, A3, A4 | 5 | 5 % | 108 | `results/seeds5.jsonl.gz` |

  Zusammen 16 848 Experimente mit drei Seeds und 648 mit fünf (je vier Auswertungen).

## Befehle

Die Befehle hier sind die für `results/`. `results_fest/` schrieb `rerun.sh` mit dem Paket des
Repositorys (siehe „Gegen einen späteren Codestand prüfen“).

Der Code der Ergebnisse ist der Regelcode von Commit `2e1c46b`, als eingefrorene Kopie außerhalb
des Arbeitsbaums. So bleibt eine gleichzeitige Änderung im Repository außen vor. Dazu kommen
`run.py` und `sim.py` aus `98a8d80`, mit denen die Ergebnisse entstanden (SHA-256 unter
„Codestand“): Das `sim.py` des Repositorys schreibt seit Welle 2c die Nachbarkontrolle je
Query-Head, die der Code von `2e1c46b` nicht liest (siehe „Codestand“).

```
mkdir -p /tmp/kennlinie_frozen
git archive 2e1c46b dauerfeuer | tar -x -C /tmp/kennlinie_frozen
git archive 98a8d80 checks/kennlinie/run.py checks/kennlinie/sim.py | tar -x -C /tmp/kennlinie_frozen
export PYTHONPATH=/tmp/kennlinie_frozen HF_HUB_OFFLINE=1
```

Dann ein Befehl je Ergebnisdatei. Jeder ist fortsetzbar: Mit denselben Argumenten noch einmal
gestartet, überspringt `run.py` jedes Experiment, das schon in der Datei steht, und hängt den Rest
an. `--expect-package` lässt jeden Prozess abbrechen, wenn `dauerfeuer` nicht aus der Kopie kommt.
`--seconds` begrenzt die Laufzeit; ein so beendeter Lauf wird mit demselben Befehl fortgesetzt.

```
R=/pfad/zum/repository/checks/kennlinie
H=/tmp/kennlinie_frozen/checks/kennlinie     # run.py und sim.py der Ergebnisse
nice -n 15 python $H/run.py --procs 3 --expect-package /tmp/kennlinie_frozen \
    --out $R/results/h1_a3_a4.jsonl.gz --worlds H1,A3,A4 --taus 0.01,0.02,0.05 --shared 0,3 --n 540 --seeds 3
nice -n 15 python $H/run.py --procs 3 --expect-package /tmp/kennlinie_frozen \
    --out $R/results/h2.jsonl.gz --worlds H2 --taus 0.01,0.02,0.05 --shared 0,3 --n 108 --seeds 3
nice -n 15 python $H/run.py --procs 3 --expect-package /tmp/kennlinie_frozen \
    --out $R/results/n_a1_a2.jsonl.gz --worlds N1,N2g0,N2g2,N2g5,N3,N4,N5,N6,A1,A2 --taus 0.01,0.02,0.05 \
    --shared 0,3 --n 108 --seeds 3
nice -n 15 python $H/run.py --procs 3 --expect-package /tmp/kennlinie_frozen \
    --out $R/results/seeds5.jsonl.gz --worlds H1,A3,A4 --taus 0.05 --shared 0,3 --n 108 --seeds 5
python $R/tables.py                         # liest results/, schreibt tables.md
python $R/doc_noise.py                      # Tabelle zum Rauschmodell (nur Daten, unter einer Minute)
```

Die Gegenprobe `train` war in den ersten Läufen zu eng (sie ließ den Teil „Block“ von Unterraum
weg, siehe unten). Nach der Korrektur rechnete derselbe Befehl mit `--recompute-cf` die 182
gespeicherten 3-Seed-Zeilen, in denen A2 nicht austrainiert war, noch einmal; nur dort kann sich
`cf.train` ändern. Jedes andere Feld musste gleich herauskommen (es kam gleich heraus), sonst
hätte `run.py` nichts geschrieben. Ein neuer Lauf mit diesen Befehlen gibt die korrigierten
Gegenproben gleich.

Ein Experiment ist durch (Welt, τ, gemeinsamer Anteil, idx, Zahl der Seeds) festgelegt; daraus
folgt sein Zufallsstrom (`numpy.random.SeedSequence([20261225, Nummer der Welt in
sim.WORLD_ORDER, 1000 τ, 10 × Anteil, idx, Seeds])`, dieselben Schlüssel wie in den Prüfläufen
davor; 70 Experimente stichprobenartig verglichen, gleiche Daten). Dasselbe Experiment gibt also mit
demselben Code dasselbe Urteil, egal in welcher Reihenfolge oder mit wie vielen Prozessen es läuft.

Probe des Werkzeugs mit `run.py`, `sim.py` und Regelcode der Ergebnisse (vier Experimente in eine
neue Datei, derselbe Befehl noch einmal, dann die Tabellen; `--all` nimmt alle Zeilen statt eines
Vielfachen von 9):

```
python $H/run.py --procs 3 --expect-package /tmp/kennlinie_frozen --out /tmp/probe.jsonl.gz \
    --worlds H1 --taus 0.02 --shared 0 --n 4 --seeds 3          # zweimal
python $R/tables.py /tmp/probe.jsonl.gz --all --out /tmp/probe.md
```

## Dauer

Drei Prozesse, Uhrzeit UTC am 26.12.2026. Jede Zeile ist ein Aufruf (die letzte drei, je Datei
einer); die Dateien wuchsen in mehreren Aufrufen desselben, fortsetzbaren Befehls (zuerst
kleineres `--n`, dann das endgültige).

| Datei | Start | `--n` | Experimente | Minuten | Bemerkung |
|---|---|---:|---:|---:|---|
| `h1_a3_a4.jsonl.gz` | 01:56 | 324 | 5 832 | 37 | |
| `h2.jsonl.gz` | 02:33 | 108 | 648 | 6 | |
| `n_a1_a2.jsonl.gz` | 02:39 | 54 | 3 240 | 25 | |
| `seeds5.jsonl.gz` | 03:05 | 108 | 648 | 19 | je vier Auswertungen |
| (Probe, eigene Datei) | 03:24 | 4 | 4 + 0 | < 1 | zweiter Aufruf: nichts zu tun, keine doppelte Zeile |
| `n_a1_a2.jsonl.gz` | 03:24 | 108 | 2 393 | 25 | Zeitgrenze erreicht |
| `h1_a3_a4.jsonl.gz` | 03:49 | 540 | 3 888 | 27 | |
| `n_a1_a2.jsonl.gz` | 04:18 | 108 | 847 | 5 | Rest |
| `h1_a3_a4`, `h2`, `n_a1_a2` | 05:11 | wie oben | 182 | < 1 | `--recompute-cf`: nur die Gegenproben der Zeilen mit nicht austrainiertem A2; 8 änderten sich (N5) |

Zusammen 2 Stunden 27 Minuten Uhrzeit für die Läufe, dazu eine halbe Minute für das Nachrechnen
der Gegenproben. Ein Experiment mit drei Seeds braucht im Median 1,1 bis 1,6 s in einem Prozess,
eines mit fünf Seeds und vier Auswertungen 4,7 s (Feld `sec`). Die Tabelle 0 in `tables.md`
zeigt dasselbe aus den `_meta`-Zeilen.

`results_fest/` (`rerun.sh`, drei Prozesse, `nice -n 15`, Start 23:50 UTC am 26.12.2026, je Datei
ein Aufruf): 22, 1, 13 und 5 Minuten für `h1_a3_a4`, `h2`, `n_a1_a2` und `seeds5`, zusammen 42
Minuten (Tabelle 0 in `results_fest/tables.md`); Paarvergleich, Tabellen und Vergleich Feld für
Feld danach in unter einer Minute. Auf derselben Maschine lief zugleich ein Kettentest auf der CPU.

## Codestand

- Die Ergebnisse stammen vom Regelcode des Commits `2e1c46b` („Regelcode nach der dritten
  Prüfrunde: Deckel 5 % für ein Ja, unbekannte Werte, Pilotraster“), als Kopie mit `git archive`
  außerhalb des Arbeitsbaums. Jede Zeile trägt `cv` = `a5c797b3f7f1`.
- SHA-256 der vier Dateien dieser Kopie (vor und nach den Läufen gleich):

  | Datei | SHA-256 |
  |---|---|
  | `endpoints.py` | `cccfb981592356d493b0a5a533b3f0976b69f382c1bb8de59b86300ba6a4c4db` |
  | `verdict.py` | `487d556588246bbbab12f35b550fc6b5c4961f24fd79f4b52db4441273b4c905` |
  | `stats.py` | `298d80538960f050c15fb6e8413a3d0fe1ddc7a178933e44826f8cf283eb5a73` |
  | `gates.py` | `8732838d81400782e510b2786f5f48d3012723e38e8ba62356becefc28348b61` |

- Die Kopie entstand aus `2e1c46b`, als dieser Commit HEAD war (01:45 UTC). `8a48d5d` (01:47 UTC)
  kam vor den Läufen dazu (erster Lauf 01:56 UTC); `3ec74df` (04:53), `28e4e21` (05:06) und
  `cc2acf7` (05:11) kamen danach. Sie ändern nur `docs/` und `checks/sondierung_deckel/`; die
  vier Dateien sind bei `cc2acf7` dieselben. Gleichzeitig änderte ein anderer Bearbeiter
  `dauerfeuer/endpoints.py` und weitere Dateien im Arbeitsbaum (nicht festgeschrieben). Das floss
  nicht ein: Jeder Prozess prüfte, dass `dauerfeuer` aus der Kopie kam.
- `3ec74df` fasst Teile der Regel genauer, die der Code von `2e1c46b` noch nicht kennt: Die
  Kontrolle „Nachbarn“ (Abschnitt 6) vergleicht nur über gedeckte Heads, und die Spezifität in
  E4 ist auch dann nicht prüfbar, wenn Blöcke ohne Vergleichsmenge mehr als die Hälfte des
  Schadens S_KA(nichts) tragen. Die Kennlinie hier gilt für den Code von `2e1c46b`. Wie man mit
  neuem Code vergleicht, steht unter „Gegen einen späteren Codestand prüfen“.
- Seit Welle 2c schreibt `sim.py` die Eingaben, die der Regelcode seit Welle 2b liest: die
  Nachbarkontrolle je Query-Head und die Nachbarwerte von F als Paar aus Nachbar und Block, ohne
  neue Zufallszahl aus der Schichtform abgeleitet (zwei gleiche Query-Heads, alle gedeckt), dazu im
  Design die Art `main_grid`, den Plan (jeder Arm für jeden Seed) und die geplanten Größen
  (Kopftext von `sim.py`, „Format of the bundle“). Der Zufallsstrom und jede Zahl der Schichtform
  bleiben, wie sie waren; nur die Nachbarwerte von F stehen jetzt unter `nb`. Der Code von
  `2e1c46b` liest diese Form nicht, deshalb rechnen die Befehle oben mit `run.py` und `sim.py` aus
  `98a8d80`. `run.py` macht seit Welle 2c ein Experiment, in dem der Regelcode ein Eingabeproblem
  nennt (`input_problems` nicht leer), zu einer Zeile mit `error`: Ein vollständiges simuliertes
  Bündel hat keines, und der Regelcode setzt eine Eingabe, die er nicht lesen kann, als unbekannt
  an und urteilt weiter.
- Seit Welle 3b schreibt `sim.py` auch `training_gap["cap_end"]` = 1,0, den geglätteten
  Treue-Fehler von A1 am Ende, eine Konstante ohne Zufallszug: Ohne ihn hält der Regelcode von
  Welle 3b den Auslöser „A2 holt noch auf“ für ungeprüft und nennt das unter den nicht geprüften
  Vorbehalten; mit ihm ist der Auslöser geprüft und greift nicht (siehe „Rauschmodell“). Jeder
  andere Schlüssel und der Zustand des Generators nach dem Bündel bleiben bitgleich (nachgerechnet
  gegen `sim.py` vor der Änderung für idx 0 bis 4 jeder Zelle aller 14 Welten, mit drei und mit
  fünf Seeds, 840 Bündel, und für die ersten drei Seeds der 420 Bündel mit fünf Seeds; in keinem
  nannte `prepare` ein Eingabeproblem, griff der Auslöser oder blieb er ungeprüft, und kein
  Budget-Arm lag auf den Auswertungsdokumenten außerhalb von 95 bis 105 %). Seit Welle 3b ruft
  `run.py` `analyse` mit den Schaltern der Regel auf (`rule`, Abschnitt 13); mit dem Regelcode von
  `2e1c46b`, der sie nicht kennt, rechnen deshalb nur `run.py` und `sim.py` aus `98a8d80` (das
  `run.py` des Repositorys bricht mit diesem Code beim Start ab, bevor es etwas schreibt).
- Die `_meta`-Zeilen der Aufrufe mit `--recompute-cf` (und jedes späteren Aufrufs) tragen auch
  die SHA-256 von `run.py` und `sim.py` (Feld `harness`; sie gehen nicht in `cv` ein). Beim
  Nachrechnen waren es `run.py` `4efff6e4f86f40aeaf8cf522aee310c058c1ed58f4a5b6ca16b67052476c3d65`
  und `sim.py` `88f8ff64d310f090d893011d17760142f24aab12fb2e7365426599f7c6c22ae5`. `sim.py` hatte
  dort nur einen längeren Kopftext als bei den Läufen davor; die Daten sind dieselben (168
  Experimente aller Welten verglichen).
- Python 3.12.3, numpy 2.5.5. Drei Prozesse mit je einem BLAS-Thread, `nice -n 15`, auf einer
  Maschine, auf der zugleich andere Rechnungen liefen (Last 8 bis 14). Die Dauer ist deshalb nur
  ein Anhalt.
- `results_fest/` stammt vom Regelcode des Commits `7e6c38d` („Welle 3e: Variante Fenster bei
  fehlenden Armen, M_L, GPU-Typen im Bericht“), dem Regelcode, der festgeschrieben wird: Die vier
  Dateien sind in den späteren Commits bis zum Festschreiben dieselben, und
  `tests/test_kennlinie.py` prüft, dass `cv` und die SHA-256 der Zeilen die des Pakets sind.
  Gerechnet wurde mit dem Paket des Arbeitsbaums bei diesem Commit, Harness und Vergleich wie dort
  (`rerun.sh` bricht sonst ab; der Commit steht in `results_fest/commit.txt`). Jede Zeile trägt
  `cv` = `025f2bf8a2ad`; Python 3.12.3, numpy 2.5.5. SHA-256:

  | Datei | SHA-256 |
  |---|---|
  | `endpoints.py` | `dca6d1cad5856b12aefe9b18d24fcf74d14bea12ae9b06b2ec5bef612173b780` |
  | `verdict.py` | `487d556588246bbbab12f35b550fc6b5c4961f24fd79f4b52db4441273b4c905` |
  | `stats.py` | `8648d934a6f2b31f534b8455f2a94468c411b67f1b9b1bd7af688fd229333248` |
  | `gates.py` | `c53ba77138b0f3036c9ad6850c10c4a74a8b0f458808c5949f7cb651c375cffd` |
  | `run.py` | `00001a403ec874c7a300efbb64ad0b35129e43f470e3b8a2a43f6294085e8a4a` |
  | `sim.py` | `ccd1b7abbf791948da2ce8307c827adcf5f56b4ecc334bf083de3b6765ae2cde` |
  | `compare.py` | `de43334dd61983f780259755f26b17411d0f9b307a4cdeb1e62666ca0eec585b` |
  | `tables.py` | `609f0e782c2182d98534da280b7efcd2e86a5486325c48218fa238dd1bc01ee1` |
  | `field_compare.py` | `b0ce7045524840e234ab9c04d58c4551ce9705e4875aa46d6ea18708046edf34` |
  | `rerun.sh` | `afb708e3121885e823c0c2d381769dce921911de1a02b164d8743bfa9be47124` |

  `verdict.py` ist derselbe wie bei `2e1c46b`. Die `_meta`-Zeilen tragen die ersten vier und die
  von `run.py` und `sim.py`.

## Gegen einen späteren Codestand prüfen

Dieselben Experimente mit dem Paket des Repositorys, in eine neue Datei (`run.py` weigert sich,
Zeilen eines anderen Codestands in eine Datei zu mischen), dann der Paarvergleich:

```
cd /pfad/zum/repository && export PYTHONPATH=$(pwd)   # dauerfeuer aus dem Repository
nice -n 15 python checks/kennlinie/run.py --procs 3 --expect-package $(pwd) \
    --out /tmp/kennlinie_neu/h1_a3_a4.jsonl.gz --worlds H1,A3,A4 --taus 0.01,0.02,0.05 --shared 0,3 \
    --n 540 --seeds 3
python checks/kennlinie/compare.py checks/kennlinie/results /tmp/kennlinie_neu \
    --changed /tmp/kennlinie_neu/geaendert.json
python checks/kennlinie/tables.py /tmp/kennlinie_neu --out /tmp/kennlinie_neu/tables.md
```

Alle vier Dateien auf einmal, mit Vollständigkeitsprüfung, Paarvergleich, Tabellen und einem
Vergleich Feld für Feld (`field_compare.py`: jedes Feld jeder gepaarten Zeile außer `cv` und
`sec`): `OUT=/neues/verzeichnis PY=python bash checks/kennlinie/rerun.sh`. Das Skript bricht ab,
wenn Regelcode, Harness oder Vergleich vom Commit abweichen, und schreibt den Commit nach
`$OUT/commit.txt`.

`compare.py` gibt je Zelle die Übergänge der Urteile und den exakten McNemar-Test (Ja gegen kein
Ja, Nein gegen kein Nein). Danach prüft es, ob der Vergleich vollständig ist. Gerechnet werden
sollten auf jeder Seite die Experimente, die ihre Aufrufe von `run.py` laut den `_meta`-Zeilen
ausgewählt haben, und jedes Experiment mit einer Zeile (bei einer Datei ohne `_meta`-Zeilen wie
`reference/` nur ihre Zeilen). Jedes Experiment, das beide Seiten rechnen sollten, braucht auf
jeder Seite eine Zeile mit Urteil, mit denselben Auswertungen. Hat eine Seite dort nur Fehlerzeilen,
hat sie das Experiment nie gerechnet (Zeitgrenze) oder widersprechen sich ihre Zeilen, nennt
`compare.py` diese Experimente und endet mit Status 1. Je Seite stehen daneben die Zahl der
Fehlerzeilen und der Experimente, die nur diese Seite rechnen sollte; ein Lauf auf einer Teilmenge
ist kein Fehler. `run.py` endet mit Status 5, wenn ein Experiment des Aufrufs eine Fehlerzeile
bekam; derselbe Befehl versucht es noch einmal. Seit Welle 2c zeigt eine Fehlerzeile vor allem an,
dass `sim.py` nicht die Form schreibt, die der Regelcode liest (siehe „Codestand“).

Der Vergleich zeigt, ob der neue Code auf diesen Experimenten dieselben Urteile gibt, und wo
nicht, welche. Mit dem Regelcode von Welle 3b sind nicht überall dieselben Urteile zu erwarten:
Abschnitt 4 nimmt einem A2, das nicht austrainiert ist oder von dem das unbekannt ist, seit Welle
3b auch das Erfüllen von E3 und Kapazität („erfüllt“ wird unklar), und r* ist dann unbekannt, also
auch der Teil „Pfad“ von Unterraum unklar. Das ändert Urteile mit Absicht, und nur in Experimenten,
in denen A2 nicht austrainiert ist (`tr` 0). Gegenüber den gespeicherten Zeilen (Regelcode
`2e1c46b`) sind genau diese Änderungen zu erwarten:

- 3 Seeds: 28 Urteile. 24 richtige Ja in H1 werden „ne“, E3, Kapazität und Unterraum unklar
  (τ 1 %, ohne: idx 54, 180, 194, 204, 217, 280, 321, 394, 510, 523; τ 1 %, 3 τ: 156, 336, 451;
  τ 2 %, ohne: 90, 101, 154, 165, 286, 358, 399, 441, 499, 522; τ 5 %, ohne: 291). 4 richtige Nein
  in N5 werden „ne“ (τ 2 %, ohne: idx 91, 93; τ 2 %, 3 τ: 58; τ 5 %, ohne: 70): Dort war r* 2 oder
  4 und Unterraum über den Teil „Pfad“ widerlegt. Ohne r* ist dieser Teil unklar, und den Teil
  „Block“ nahm Abschnitt 4 einem nicht austrainierten A2 schon vorher.
- 5 Seeds: 11 der 2 592 Auswertungen. 10 richtige Ja in H1 werden „ne“ (τ 5 %, ohne: idx 67 in
  allen vier Auswertungen, idx 76 in `5` und `5st`; 3 τ: idx 12, 22, 59 und 62 in `3st`), dazu ein
  falsches Ja in A3 (3 τ, idx 27, `3st`).
- Ohne neues Urteil ändern sich in weiteren Zeilen mit nicht austrainiertem A2 `c` und `rs` (E3,
  Kapazität oder Unterraum unklar statt erfüllt), `rk`, `ru` und `cr` (r* unbekannt, kein
  tragender Rang). `cf` ändert sich in den 28 Experimenten mit neuem Urteil: `lock` und `rstar`
  sind das neue Urteil, `train` bleibt („ja“ in H1, „nein“ in N5).

Nachgerechnet mit dem Regelcode von Welle 3b (`cv` 3e9597751596): alle 182 3-Seed-Experimente der
gespeicherten Läufe mit nicht austrainiertem A2, die 27 5-Seed-Experimente, in denen A2 in einer
der vier Auswertungen nicht austrainiert ist (`endpoints.trained_out` auf allen 648 Experimenten
mit fünf Seeds, je Auswertung), alle 6 480 Experimente von `n_a1_a2` und die 432 5-Seed-Experimente
von H1 und A3 (`compare.py`: vollständig, 15 geänderte Urteile, die genannten aus N5 und mit fünf
Seeds), dazu 240 zufällige 3-Seed-Experimente aus H1, H2, A3 und A4 und 60 zufällige
5-Seed-Experimente aus H1, A3 und A4 mit austrainiertem A2. Feld für Feld (wie `field_compare.py`)
kam jedes Feld außer `cv` und `sec` wie gespeichert heraus, außer in Experimenten mit nicht
austrainiertem A2, und dort änderten sich in `c` nur E3, Kapazität und Unterraum (erfüllt → unklar,
in den vier N5-Experimenten widerlegt → unklar), nie E1, E2, E4 oder `c5`. Die Tabellen ändern
sich damit so (erwartet: die gespeicherten Zeilen, die nachgerechneten an ihrer Stelle):

- Tabellen 1 und 2, H1: Ja 77,2 → 75,4 % (τ 1 %, ohne), 74,3 → 73,7 % (τ 1 %, 3 τ), 66,7 →
  64,8 % (τ 2 %, ohne), 19,6 → 19,4 % (τ 5 %, ohne); 54,8 und 7,4 % bleiben. Tabelle 1, N5: Nein
  99,1 → 97,2 % (τ 2 %, ohne), 100 → 99,1 % (τ 2 %, 3 τ), 96,3 → 95,4 % (τ 5 %, ohne).
- Tabelle 5 (A4 ohne die Forderung aus Regel 4): 5,0 bis 19,1 statt 5,2 bis 19,3 %. Tabelle 6
  (H1, τ 1 / 2 / 5 %): bei su 0,05 96,4 / 81,1 / 15,8 statt 98,3 / 82,5 / 16,1 %, bei su 0,15
  93,6 / 73,1 / 13,3 statt 95,0 / 74,2 / 13,3 %, bei su 0,30 33,6 / 25,3 / 11,1 statt 33,9 / 25,6 /
  11,1 %.
- Tabelle 8: „nicht austrainiert“ verhindert in H1 24 Ja (vorher 0) und in N5 12 statt 8 Nein,
  bis zu 5 statt 4 von 108 je Zelle (Tabelle 8c: τ 2 %, ohne 3; τ 2 %, 3 τ 1; τ 5 %, ohne 5). Die
  Sperre (107), ihre Alternative (44) und „r* unbekannt“ (16 in H1) bleiben.
- Tabelle 9: H1 ohne gemeinsamen Anteil 19 statt 20 % (drei Seeds) und 55 statt 56 % (fünf), mit
  „nur Vorzeichen und gepaarter t-Test“ 19 statt 20 und 54 statt 56 %, gestuft 61 und 60 statt 63
  und 62 %; H1 mit gemeinsamem Anteil, „nur Vorzeichen und gepaarter t-Test“ mit drei Seeds 19
  statt 23 %, gestuft 58 statt 60 % (nach Wortlaut 9 und 13 % wie bisher); A3 mit gemeinsamem
  Anteil, „nur Vorzeichen und gepaarter t-Test“ mit drei Seeds 1 statt 2 %. Tabelle 9b
  entsprechend.

Abschnitt 14 und die Stellen unter „Andere Stellen mit Zahlen dieser Simulation“ nennen einige
dieser Zahlen (siehe dort).

Die übrigen Teile der Regel von Welle 3b ändern hier nichts, weil die Simulation sie nicht
auslöst. Der Auslöser „A2 holt noch auf“ (Abschnitt 4) ist geprüft und greift nie (Lücke im
Treue-Fehler 0,10 bei 75 % und 0,09 am Ende, Treue-Fehler von A1 am Ende 1,0; siehe
„Rauschmodell“). Was E2 seit Welle 3b auf den Auswertungsdokumenten fordert (Abschnitt 5), gilt
immer (jeder Budget-Arm 0,99 der aktiven Neuronen seines Deckel-Arms, in A1 1,02). Die Variante
Fenster läuft in jedem Experiment, denn jeder Arm ist geplant und hat die verschobenen Fenster
(`nr` ist in jeder 3-Seed-Zeile leer, gespeichert und nachgerechnet); kein Arm ist gekürzt. Die
Klausel „S_m(nichts, σ) < 0,5 · L_m(σ)“ für „klein“ und „verzichtbar“ (E1, E4, Abschnitt 5)
änderte in keiner nachgerechneten Zeile etwas, und M_D wuchs mit ihr in keinem von 168 Bündeln
(12 je Welt). Von den Schaltern der Regel (Abschnitt 13) setzt `run.py` nur `seed_criterion`; die
Alternative der Sperre zählt `tables.py` aus den Werten je Seed (siehe „Was die Regel ändert“).
Wie diese Teile wirken, wenn sie greifen, zeigen die Szenario-Tests des Regelcodes, nicht diese
Simulation.

Ebenso wenig zeigt der Vergleich, ob die Teile, die die Regel nach `2e1c46b` genauer fasst
(Nachbarn über gedeckte Heads, Schaden von Blöcken ohne Vergleichsmenge, Credit über Links mit
positiver Masse, geplante Kürzungen, die Rauschschwelle der dichten Seite in E4), dort richtig
greifen, wo sie etwas ändern: Die simulierten Bündel lösen keinen davon aus. Beide Query-Heads
sind gleich und in jeder Ziehung gedeckt, `uncovered_share` und `uncovered_damage_share` sind 0,
`dc_den` ist für beide Seiten und jeden Seed
dieselbe Zahl starker Links je Dokument (mindestens 5; Links ohne Masse gibt es nicht), und jeder
Arm ist für jeden Seed geplant und gelaufen (nachgerechnet mit `sim.bundle_for` für idx 0 bis 9
jeder Zelle aller 14 Welten, mit drei und mit fünf Seeds: 1 680 Bündel). Die Rauschschwelle in E4
(0,1 % von KA(A2), wie in `endpoints.neighbor_specificity`) liegt weit unter der dichten Seite und
unter dem Schaden jeder Nachbarziehung: für idx 0 bis 59 jeder Zelle der 13 Welten mit Block
(ohne N1; 9 360 Bündel, 1 497 600 Ziehungen) mindestens beim 125,7-Fachen und beim 7,7-Fachen,
keine Ziehung an der Schwelle oder darunter. Bleiben die Urteile gleich, ändern diese Teile hier
also nichts, wo sie nichts ändern sollen. Wie sie wirken, wenn ein Head nicht gedeckt ist, ein
Block keine Vergleichsmenge hat, Links ohne Masse sind, ein Arm gekürzt ist oder der Schaden nahe
an der Schwelle liegt, braucht Bündel mit diesen Eigenschaften; diese Simulation hat keine.

Jedes geänderte Urteil sollte auf eine benannte Änderung des Regelcodes
zurückgehen: Das einzelne Experiment entsteht mit `sim.bundle_for(Welt, τ, Anteil, idx, Seeds)`
und lässt sich in beiden Ständen mit `analyse` nachrechnen (im Stand `2e1c46b` mit `sim.py` aus
`98a8d80`, siehe „Codestand“). Dasselbe geht mit den anderen Dateien
(`h2`, `n_a1_a2`, `seeds5`; bei 5-Seed-Zeilen vergleicht `compare.py` alle vier Auswertungen).

**Ergebnis mit dem Regelcode, der festgeschrieben wird.** `rerun.sh` lief mit dem Stand `7e6c38d`
(`cv` 025f2bf8a2ad, siehe „Codestand“) über alle vier Dateien; alles liegt in `results_fest/`. Der
Paarvergleich mit `results/` ist vollständig (17 496 Experimente, auf beiden Seiten jedes mit
Urteil, keine Fehlerzeile; `results_fest/vergleich.md`). Er ändert genau die 39 oben genannten
Urteile in denselben Experimenten (`results_fest/geaendert.json`): 28 der Experimente mit drei
Seeds und 11 der 2 592 Auswertungen der Experimente mit fünf Seeds (4 mit allen fünf Seeds, 7 mit
ihren ersten drei). Feld für Feld (`results_fest/felder.txt` je Feld, jede Abweichung einzeln in
`results_fest/feldunterschiede.json`) unterscheiden sich 78 der 17 496 Zeilen, 66 mit drei und 12
mit fünf Seeds. In jeder ist A2 nicht austrainiert: in den 3-Seed-Zeilen `tr` 0, in den 18
geänderten Auswertungen der 5-Seed-Zeilen nachgerechnet mit `endpoints.trained_out` (A2 gegen A1,
mit A2dense, im Seed-Kriterium der Auswertung). Es ändern sich nur die oben genannten Felder: in
`c` nur E3, Kapazität und Unterraum, und nur zu „unklar“ (E3 in 66 Zeilen, Kapazität in 63,
Unterraum in 60, davon in den vier aus N5 aus „widerlegt“), dazu `rs`, `rk`, `ru` und `cr`, `cf` in
den 28 Experimenten mit neuem Urteil und `ro` in den vier aus N5; in den 5-Seed-Zeilen nur `v`,
`c`, `rs` und `ru` einzelner Auswertungen. Die Tabellen (`results_fest/tables.md`) zeigen genau die
oben erwarteten Zahlen. Dazu ändert sich Tabelle 10 (Gründe für „nicht entscheidbar“), die die
Liste oben nicht nennt, in acht Zeilen: In H1 steigt die Zahl der „ne“ um die zurückgenommenen Ja
(τ 1 %, ohne: 123 → 133; τ 1 %, 3 τ: 139 → 142; τ 2 %, ohne: 180 → 190; τ 5 %, ohne: 434 → 435),
und die Anteile der Gründe verschieben sich zu „U:E3 U:Kap U:Unt“, in A4 um einen bis zwei
Prozentpunkte, in H1 um weniger als einen. In A4 sind das 27 Experimente mit nicht austrainiertem
A2. Bei 25 scheiterte das Ja vorher erst an der Variante Deckel 5 % (`C5:E2:F XP:E2` oder
`C5:E2:U`), jetzt schon an der Hauptanalyse; bei zweien (τ 5 %, ohne, idx 250 und 421) war
Unterraum schon vorher unklar. Ihr Urteil bleibt „ne“. Was die Regel nach Welle 3b genauer fasst
(Wellen 3c bis 3e, darunter die Variante Fenster, wenn ein Pfad- oder Kontroll-Arm fehlt, und die
Menge M_L in E1 und E4), änderte hier kein Feld; fehlende Arme kommen in der Simulation nicht vor.

Für einen Codestand nach dem Festschreiben ist `results_fest/` der Vergleich, der zählt:
`python checks/kennlinie/compare.py checks/kennlinie/results_fest /neues/verzeichnis` (`rerun.sh`
vergleicht mit `results/`).

## Was die Regel ändert: nachträglich, im Lauf oder als Gegenprobe

- **Nachträglich und exakt** (`tables.py`, auf den gespeicherten Zuständen): Regel 4 ohne die
  Forderung, dass E1, E2 und E4 auch in „Deckel 5 %“ erfüllt sind. `decide_rows` wiederholt
  `verdict.decide` auf den gespeicherten Zuständen (Messkette, gelaufene Varianten, die sechs
  Bedingungen, die Widersprüche je Bedingung und Variante, die drei Zustände in „Deckel 5 %“). Mit
  der Forderung gibt es in jeder Zeile das gespeicherte Urteil (geprüft, Tabelle 0).
- **Nachträglich, obere Schranke**: „gestuft“ (Tabelle 9) nimmt das Urteil mit drei Seeds und, wo
  es „nicht entscheidbar“ ist, das mit fünf. Der Text stockt nur auf, wenn das Seed-Kriterium oder
  die Klauseln „in jedem Seed“ der Grund sind; die Spalte zählt also eher zu viele Ja.
- **Im Lauf, mit dem Schalter der Regel**: das Seed-Kriterium „nur Vorzeichen und gepaarter
  t-Test“. `run.py` ruft `analyse` mit `rule={"seed_criterion": "vorzeichen_t"}` auf (Abschnitt 13;
  „erfüllt“ ist dann Klausel 1 und Klausel 3, überall, wo das Seed-Kriterium gilt), und prüft, dass
  das Ergebnis diese Regel nennt. Das Ergebnis steht in den 5-Seed-Zeilen unter `3st` und `5st`.
  Bis Welle 3b ersetzte `run.py` dafür für die Dauer eines `analyse`-Aufrufs `stats.seed_criterion`
  durch eine Hülle, die „erfüllt“ als Klausel 1 und Klausel 3 setzt; so entstanden die
  gespeicherten Zeilen (`run.py` aus `98a8d80`). Mit dem Regelcode von Welle 3b gibt der Schalter
  dieselbe Auswertung wie die Hülle (an das neue Schlüsselwort `mode` angepasst), jedes Feld des
  Ergebnisses außer `rule` bitgleich: nachgerechnet auf 66 Bündeln (je zwei 3-Seed-Experimente
  aller 14 Welten; neun 5-Seed-Experimente von H1, A3 und A4 und zehn, in denen die Alternative in
  den gespeicherten Zeilen ein Urteil ändert, je mit fünf und mit den ersten drei Seeds). In 29 der
  66 änderte die Alternative das Ergebnis, in 12 das Urteil. `tests/test_kennlinie.py` prüft das
  an einem Experiment.
- **Im Lauf, ohne Eingriff**: drei gegen fünf Seeds. Ein 5-Seed-Experiment wird einmal mit seinen
  Seeds 0 bis 2 (`sim.slice_seeds`) und einmal mit allen fünf ausgewertet, beide Male mit dem
  unveränderten Paket.
- **Gegenproben** (`cf` in jeder 3-Seed-Zeile): Das Urteil, wenn eine Voraussetzung als gegeben
  gilt. Nur `verdict.decide` läuft noch einmal (für `train` und bei unbekanntem r* auch
  `subspace_state`), auf den Zuständen der Auswertung mit der Vorgabe jedes Schalters; die
  Varianten bleiben, wie sie ausgewertet sind. Das gespeicherte Urteil bleibt das der Regel.
  `lock`: E2 gilt als widerlegt, wenn nur die Sperre „für kein Maß ist L_m < 0 belegt“ fehlt
  (alles andere, was „widerlegt“ fordert, gilt: l_m < 0,10 für jedes Maß gezeigt, A2
  austrainiert, Budget im Strom genutzt und, seit dem Regelcode von Welle 3b, auf den
  Auswertungsdokumenten mindestens 95 % der aktiven Neuronen von A1).
  `train`: A2 gilt als austrainiert. Abschnitt 4 nennt die Folgen eines nicht austrainierten A2:
  E1, E2, E4 und der Teil „Block“ von Unterraum sind nicht widerlegt, und seit Welle 3b können
  E3 und Kapazität nicht erfüllt sein, und r* ist unbekannt. Alle entfallen: Widerlegungen von
  E1, E2 und E4 und Erfüllungen von E3 und Kapazität, die nur daran scheitern, gelten; r* ist der
  kleinste Rang, der nach den Tests trägt, wenn jeder kleinere Rang auswertbar ist oder gekürzt
  wurde (Abschnitt 5, Kapazität); Unterraum wird mit diesem r* und einem Block ausgewertet, der
  widerlegen darf (`subspace_state` noch einmal). In den ersten Läufen fehlte der Teil „Block“;
  das betraf nur N5 (8 Experimente, siehe Befehle). Mit dem Regelcode von Welle 3b gab `train` in
  allen 182 3-Seed-Experimenten der gespeicherten Läufe mit nicht austrainiertem A2 dasselbe
  Urteil wie `analyse`, wenn A2 überall als austrainiert gilt (`endpoints.trained_out` für A2
  True, auch in den Varianten): 114-mal „ne“ wie das Urteil, 43-mal „nein“ statt „ne“, 24-mal
  „ja“ statt „ne“, einmal „nein“ wie das Urteil. Die 24 sind die 24 Experimente in H1, in denen
  A2 nicht austrainiert war und die gespeicherten Zeilen ein Ja haben: Mit dem Regelcode von
  Welle 3b sind sie „ne“ (E3, Kapazität und Unterraum unklar). Von den 43 haben 39 auch in den
  gespeicherten Zeilen „ne“ und `train` „nein“ (Tabelle 8). Die übrigen 4 sind die 4 Experimente
  in N5, die in den gespeicherten Zeilen „nein“ sind (τ 2 %, ohne, idx 91 und 93; τ 2 %, 3 τ,
  idx 58; τ 5 %, ohne, idx 70): r* war 2 oder 4 und Unterraum über den Teil „Pfad“ widerlegt. Mit
  dem Regelcode von Welle 3b ist r* dort unbekannt, solange A2 nicht austrainiert ist, und das
  Urteil „ne“; `train` gibt das Nein zurück. Das sind 4 richtige Nein, die der Regelcode von
  Welle 3b zurücknimmt (siehe „Gegen einen späteren Codestand prüfen“).
  `rstar`: r* ist der kleinste tragende Rang, wo r* unbekannt ist, weil ein kleinerer Rang weder
  auswertbar ist noch gekürzt wurde. Ist r* unbekannt, weil A2 nicht austrainiert ist (seit
  Welle 3b), ist `rstar` das Urteil. `train` hebt das auf, wenn jeder Rang unter dem kleinsten
  tragenden auswertbar ist oder gekürzt wurde. Sonst ist r* aus beiden Gründen unbekannt, und
  keine Gegenprobe hebt beides zugleich auf: `train` wertet Unterraum dann mit unbekanntem r* aus.
  Das sind unter den 182 Experimenten mit nicht austrainiertem A2 zwei, beide ohne ein Ja, das
  daran hinge: A4, τ 5 %, ohne, idx 250 (mit beiden Voraussetzungen „ne“, Regel 4) und N6, τ 1 %,
  ohne, idx 36 (`train` „nein“ über E4, mit beiden Voraussetzungen ebenso „nein“); in beiden ist
  die Kontrolle von Rang 1 nicht auswertbar.
- **Nachträglich, aus den gespeicherten Werten je Seed** (`tables.py`, Tabelle 8): die
  Alternative „Sperre nur bei L_m < 0 in jedem Seed“ (Abschnitt 13, `negative_gap_lock:
  jeder_seed`). In einem Experiment, in dem die Sperre ein Nein verhindert (`lock` „nein“, das
  Urteil nicht), hebt sie die Sperre auf, wenn kein Maß aus `neg` in jedem Seed L_m < 0 hat;
  `l` (l_m je Seed) hat je Seed das Vorzeichen von L_m, weil KL_m(A1) im Mittel jedes Seeds
  positiv ist (ein auf null gerundeter negativer Wert steht als −0,0 da und zählt als negativ).
  Dort gilt dann das Nein von `lock`. Nachgerechnet mit dem Schalter selbst (Regelcode von Welle
  3b, Vorgabe gegen `jeder_seed`) auf den 195 3-Seed-Experimenten, die in den gespeicherten Zeilen
  „L_m < 0 belegt“ haben, und 150 zufälligen weiteren aus N1 bis A2: Die Sperre verhinderte dort
  107 Nein, 44 davon so gezählt, und der Schalter gab in diesen 44 Nein und in jedem anderen
  Experiment das Urteil der Vorgabe. In den Welten, in denen ein Nein falsch wäre (H1, H2, A2, A3,
  A4), änderte er auf 317 Experimenten (300 zufällige und die übrigen 17 Ja aus A3 und A4) kein
  Urteil; in 9 davon hat eine Lesart einer Variante „L_m < 0 belegt“, die der Schalter ändern
  könnte. Die Zählung aus den Werten je Seed nimmt die Varianten, wie sie mit der Vorgabe gerechnet
  sind.

## Ergebnisse

Alle Zahlen aus `tables.md` (Ja-Anteile mit 95-%-Intervall dort), also aus den gespeicherten
Läufen mit dem Regelcode von `2e1c46b`. Wo der Regelcode, der festgeschrieben wird, eine andere
Zahl gibt (`results_fest/tables.md`; vorab erwartet und genau so eingetreten, siehe „Gegen einen
späteren Codestand prüfen“), steht sie in eckigen Klammern dahinter. Jede andere Zahl hier ist
in beiden Ständen dieselbe.

- **H1** (die Hypothese stimmt): Ja in 77 und 74 % [fest: 75 und 74 %] bei τ = 1 %, 67 und 55 %
  [fest: 65 und 55 %] bei τ = 2 %, 20 und 7 % [fest: 19 und 7 %] bei τ = 5 % (je ohne / mit
  gemeinsamem Anteil), sonst „nicht entscheidbar“. Kein Nein in 3 240 Experimenten (Tabelle 2).
- **H2** (stimmt knapp): fast immer „nicht entscheidbar“, Ja in 0 bis 5 %. Zwei falsche Nein in
  648, beide bei τ = 5 % ohne gemeinsamen Anteil: einmal E2 widerlegt (wahre Lücke 12 %, geschätzt
  in jedem Seed unter 10 %), einmal E3 (Tabelle 1).
- **Kein Ja, wo eine Bedingung falsch ist**: 0 von je 648 in N1 bis N6, A1, A2. Ausnahmen: A3
  (A2 fällt in einem Seed aus) 18 von 3 240, je Zelle 0 bis 1,9 %; A4 (Deckel 5 % kostet
  nichts) 1 von 3 240 (Tabelle 3).
- **A3 mit fünf Seeds** (τ = 5 %): 6 % ohne und 5 % mit gemeinsamem Anteil, dieselben
  Experimente mit drei Seeds 1 %; mit „nur Vorzeichen und gepaarter t-Test“ 6 und 14 %
  (Tabellen 4, 9, 9b).
- **A4**: Ohne die Forderung aus Regel 4 wären 5 bis 19 % der Experimente ein Ja (nachträglich,
  exakt). Mit ihr bleibt eines: τ = 5 %, idx 242, su 0,30; dort war die Lücke mit Deckel 5 % für
  KA in jedem Seed über 10 % (0,115 / 0,102 / 0,150) und belegt (Tabelle 5).
- **Armeigenes Dokument-Rauschen** su = 0,30: Ja in 34 und 26 % [fest: 34 und 25 %] bei τ = 1 und
  2 % (bei su 0,05 und 0,15: 74 bis 98 % [fest: 73 bis 96 %]). Dann gehören fast immer beide Maße zu M* (93 bis 96 %), aber
  R_KN(8) > 0,5 ist nur in 39 bis 42 % belegt (Tabelle 6).
- **N3** (Pfad = Kontrolle): richtiges Nein in 0 bis 5,6 % (Tabelle 7). Kapazität ist widerlegt,
  wenn für jeden gelaufenen Rang belegt ist, dass er nicht tragen kann (für jedes Maß in M*
  R < 0,5 belegt oder für jedes Maß in M* d < 0,10 belegt), und in keinem Seed der Vorsprung eines
  Rangs die halbe Lücke erreicht. Das Erste ist selten für jeden Rang belegt (0 bis 6 % der
  Experimente mit M*); das Zweite gilt bei τ = 1 bis 2 % in 82 bis 94 %, bei τ = 5 % nur in 22 bis
  38 %.
- **Sperre „L_m < 0 belegt“**: Bei wahrer Lücke 0 und τ = 5 % gilt L_m < 0 in 19 bis 23 % als
  belegt, bei su 0,05 in 42 bis 47 % (Tabelle 8b). Sie verhindert ein richtiges Nein in bis zu
  19 von 108 Experimenten einer Zelle (N2g0, τ = 5 %), bei τ = 1 bis 2 % in bis zu 8 von 108.
  „Nicht austrainiert“ tut das in bis zu 5 von 108 (N1, N6); in N5 (Unterraum falsch) über den
  Teil „Block“ in 8 von 648, bis zu 4 von 108 je Zelle [fest: auch über den Teil „Pfad“, in 12 von
  648, bis zu 5 von 108 je Zelle] (Tabellen 8, 8c). In H1, A3 und A4 verhindern beide nie ein
  Nein. Insgesamt verhindert die Sperre 107 richtige Nein (N2g0 53, A1 31, N2g2 20, N2g5 3);
  mit der Alternative „Sperre nur bei L_m < 0 in jedem Seed“ (Abschnitt 13) kämen 44 davon zurück
  (N2g0 18, A1 17, N2g2 8, N2g5 1). Wo ein Nein falsch wäre, verhindert die Sperre keines, die
  Alternative macht dort also kein Nein (Tabelle 8).
- **Unbekanntes r\*** nimmt in H1 in 16 von 3 240 Experimenten ein richtiges Ja zurück (0,5 %;
  Tabelle 8, mit idx). [fest: Dazu nimmt „nicht austrainiert“ in H1 in 24 weiteren ein richtiges
  Ja zurück (0,7 %), weil E3 und Kapazität dann nicht erfüllt sein können und r* unbekannt ist.]
- **Drei gegen fünf Seeds** (τ = 5 %, H1, je 108 eigene Experimente mit fünf Seeds): mit
  gemeinsamem Anteil 9 → 13 % Ja nach Wortlaut (paarweise −6 / +10, p = 0,45), 23 → 56 %
  [fest: 19 → 56 %] mit „nur Vorzeichen und gepaarter t-Test“; ohne gemeinsamen Anteil 20 → 56 %
  [fest: 19 → 55 %] (Tabellen 9, 9b). Die 9 %
  sind die ersten drei Seeds dieser 108 Experimente; über die 540 Experimente mit drei Seeds
  derselben Zelle sind es 7 % (Tabelle 2). Kein Nein in diesen Experimenten.

## Paarvergleich mit dem Stand vor der letzten Prüfrunde

Die Prüfläufe vor der letzten Prüfrunde des Regelcodes hatten dieselben Experimente (gleiche
Schlüssel, gleiche Daten) für H1, A3 und A4 bei τ = 2 und 5 % gerechnet; ihre Urteile stehen in
`reference/welten3_main3.jsonl.gz` (Regelcode mit den MD5 `endpoints.py` fa4b6ad5,
`verdict.py` c538396b, `stats.py` d040eca9, `gates.py` a7fa228f). Vergleich:

```
python checks/kennlinie/compare.py checks/kennlinie/reference/welten3_main3.jsonl.gz checks/kennlinie/results
```

Ergebnis: 6 480 Paare (12 Zellen zu je 540), kein Urteil geändert, McNemar p = 1 in jeder Zelle.
Auch Bedingungen, Zustände in „Deckel 5 %“, M*, r*, „r* unbekannt“ und „Nein ruht auf“ sind in
allen Paaren gleich. Das passt zu den Änderungen der letzten Runde: In `stats.estimate_ratio`
wird die Quadratsumme der Replikate um θ entwickelt statt um 0 (dieselbe Größe, nur ohne
Auslöschung; auf sechs Experimenten gaben alter und neuer Code bei allen 924 Tests dieselben
p-Werte), und die Änderungen in `endpoints.py` (nicht endliche Zerlegungswerte, Seed-Listen,
unbekannter Zielwert der Startvariante) greifen nur bei fehlenden oder kaputten Eingaben, die
hier nicht vorkommen. `gates.py` (Pilotraster) geht in `analyse` nicht ein; `endpoints.py`
importiert nur `stats` und `verdict`, und `verdict.py` ist in beiden Ständen gleich.

## Zuordnung zu Abschnitt 14

Jede Zahl des Absatzes „Kennlinie der Regel“ und ihre Quelle in `results_fest/tables.md`, den
Tabellen des Regelcodes, der festgeschrieben wird (für das Dokument-Rauschen in der Ausgabe von
`doc_noise.py`). Die Tabellen gleicher Nummer in `tables.md` (Regelcode `2e1c46b`) geben dieselben
Zahlen, außer wo „2e1c46b:“ dabeisteht.

| Aussage | Quelle |
|---|---|
| Regelcode, der festgeschrieben wird (Stand `7e6c38d`); zuerst `2e1c46b` | `results_fest/commit.txt`; Tabelle 0, Spalte Code (cv 025f2bf8a2ad; in `tables.md` a5c797b3f7f1); „Codestand“ |
| drei Seeds, 200 Dokumente, τ 1, 2, 5 %, gemeinsamer Anteil 0 oder 3 τ; 4 000 statt 100 000 Ziehungen | `sim.py`, `run.py`, Tabelle 0; „Zellen und Umfang“; 100 000: Präregistrierung, Abschnitt 4 |
| armeigenes Dokument-Rauschen: log-Standardabweichung 0,05, 0,15 oder 0,3 | „Rauschmodell“ (su für KA, 1,5 su für KN); `sim.py` (`SU`) |
| H1: Lücke 25 %, Rückgewinn bis 90 %, Kontrolle bis 8 %; H2: Lücke 12 %, Rückgewinn bis 65 %, Kontrolle 10 % | „Welten“; `sim.py` (`H1`, Welt `H2`) |
| Schwellen 10 % und 50 % | Präregistrierung, Abschnitt 5: Lücke ab 0,10 (E2), Rückgewinn gegen 0,5 (E3) |
| 540 Experimente je Zelle für H1, A3, A4; 108 für die übrigen; je 108 mit fünf Seeds | Tabelle 1, Spalte n; Tabelle 9, Spalte n |
| Dokument-Rauschen verschiebt die Seed-Mittel: Standardabweichung bis 0,7, 1,9 und 4,3 % von KL(A1); etwa die Hälfte der Varianz wechselt von Seed zu Seed | `doc_noise.py`, Spalten τ = 0: größter Wert je su (KN 0,65 / 1,88 / 4,32); (je Seed / gesamt)² liegt bei 0,45 bis 0,55 |
| H1: Ja in 55 bis 75 % bei τ = 1 bis 2 % | Tabelle 2, Zeilen 1 % und 2 % (75,4 / 73,7 / 64,8 / 54,8; 2e1c46b: 77,2 / 74,3 / 66,7 / 54,8) |
| H1: Ja in 7 bis 19 % bei τ = 5 % | Tabelle 2, Zeilen 5 % (19,4 / 7,4; 2e1c46b: 19,6 / 7,4) |
| H1: kein Nein | Tabelle 2, Spalte Nein |
| H2: Ja in 0 bis 5 %; 2 falsche Nein von 648, beide τ = 5 % | Tabelle 1, Zeilen H2 (Nein 1,9 % = 2/108 bei 5 %, ohne) |
| kein Ja in Welten mit falscher Bedingung | Tabelle 3, N1 bis A2 (je 0/648) |
| A3: 0 bis 2 % Ja | Tabelle 4, Spalte „Ja % (3 Seeds)“ (0,0 bis 1,9) |
| A3 mit fünf Seeds: 6 % und 5 %; erste drei Seeds 1 %; VZ+t 6 und 14 % | Tabelle 9, Zeilen A3 |
| A4 ohne die Forderung aus Regel 4: 5 bis 19 % | Tabelle 5, Spalte „ohne die Forderung“ (5,0 bis 19,1; 2e1c46b: 5,2 bis 19,3) |
| A4 mit ihr: 1 von 3 240; Lücke mit Deckel 5 % für ein Maß in jedem Seed über 10 % | Tabelle 3, Zeile A4; Tabelle 5, Liste der Ja-Fälle |
| su 0,3: Ja 25 bis 34 % (τ 1 bis 2 %); sonst 73 bis 96 % | Tabelle 6, Spalten su 0,30 und su 0,05/0,15 (33,6 / 25,3; 96,4 / 93,6 / 81,1 / 73,1; 2e1c46b: 26 bis 34 und 74 bis 98) |
| für das verrauschtere Maß (KN) ist der Rückgewinn mit Rang 8 dann nur in 39 bis 42 % belegt | Tabelle 6, Spalten M* = {KA, KN} und „R_KN(8) > 0,5 belegt“ (42 / 39 / 42) |
| N3: richtiges Nein in 0 bis 6 % | Tabelle 7, Spalte Nein (0,0 bis 5,6) |
| dafür: jeder gelaufene Rang „kann nicht tragen“ und kein Vorsprung ab der halben Lücke in einem Seed | Präregistrierung, Abschnitt 5, Kapazität „widerlegt“; `endpoints.py` (`capa = FAIL`) |
| das Erste in 0 bis 6 % der Fälle mit belegter Lücke, das Zweite bei τ 1 bis 2 % in 82 bis 94 %, bei τ 5 % in 22 bis 38 % | Tabelle 7, die letzten zwei Spalten (5/108, 6/108, 2/108, 4/108, 0/100, 3/96; 96, 101, 89, 97 von 108, 38/100, 21/96) |
| L_m < 0 belegt bei wahrer Lücke 0, τ = 5 %: 19 bis 23 %, bei kleinem Dokument-Rauschen 42 bis 47 % | Tabelle 8b, Zeilen N1 und N2g0 bei 5 % |
| Sperre: bis 19 von 108 je Zelle; bei τ 1 bis 2 % bis 8 von 108 | Tabelle 8c, N2g0 (19 bei 5 %; 8 bei 2 %, ohne) |
| „nicht austrainiert“: bis 5 von 108 | Tabelle 8c, N1 und N6 bei 1 %, ohne, N5 bei 5 %, ohne (2e1c46b: N5 höchstens 4) |
| in der Hauptanalyse nur Rücknahmen, ein Urteil wird nur seltener; in einer Variante kann eine Rücknahme einen Widerspruch beseitigen, das zählt die Kennlinie nicht einzeln | Präregistrierung, Abschnitt 4 („nicht austrainiert“), Abschnitt 5 (Sperre, Zeilen von E2) und Abschnitt 6 (Widerspruch nur bei entgegengesetztem Zustand); `verdict.decide` und `verdict.contradictions`. Tabelle 8 zeigt nur die Hauptanalyse: Ihre Gegenprobe hebt die Rücknahmen dort auf und lässt die Varianten, wie sie gerechnet sind. Dort verhindern sie Nein (N1, N2g0, N2g2, N2g5, N5, N6, A1) und Ja (H1, nur „nicht austrainiert“), in H1, H2, A2, A3 und A4 kein Nein (0). Die Zeilen halten Rücknahmen in Varianten nicht fest (`wd` nur die der Hauptanalyse) |
| r* unbekannt: in 16 von 3 240 Fällen ein richtiges Ja zurück (0,5 %) | Tabelle 8, Zeile H1, und die Liste darunter |
| ein nicht austrainiertes A2: in weiteren 24 Fällen ein richtiges Ja zurück (0,7 %), zusammen in 40 von 3 240 (1,2 %) | Tabelle 8, Zeile H1, Spalte „„nicht austrainiert“ verhindert ein Ja“, und die Liste darunter (2e1c46b: 0). Die 24 und die 16 sind verschiedene Experimente: Die 24 haben `cf.rstar` „ne“, die 16 `cf.train` „ne“ |
| Seeds, τ = 5 %, mit gemeinsamem Anteil: 9 / 13 %, VZ+t 19 / 56 %; Unterschied 9 → 13 nicht belegt | Tabelle 9, Zeile H1, 3 τ; Tabelle 9b (p = 0,45) (2e1c46b: VZ+t 23 / 56) |
| über alle 540 Experimente mit drei Seeds: 7 % | Tabelle 2, τ 5 %, 3 τ (40/540) |
| ohne gemeinsamen Anteil: 19 / 55 % | Tabelle 9, Zeile H1, ohne (2e1c46b: 20 / 56) |
| Klausel (2) enthält den gemeinsamen Anteil | `stats.seed_criterion` (Klausel 2: Streuung innerhalb der Reihen) |
| zuerst mit `2e1c46b`; der Vergleich ist vollständig (17 496 Experimente) und ändert 39 Urteile (mit drei Seeds 24 richtige Ja in H1 und 4 richtige Nein in N5; in den Experimenten mit fünf Seeds 10 richtige Ja und ein falsches in A3, in 11 von 2 592 Auswertungen), sonst nur E3, Kapazität und Unterraum (zu „unklar“), r* und was daran hängt, in Experimenten mit nicht austrainiertem A2 | `results_fest/vergleich.md`, `results_fest/geaendert.json`, `results_fest/felder.txt`, `results_fest/feldunterschiede.json`; „Gegen einen späteren Codestand prüfen“, Absatz „Ergebnis mit dem Regelcode, der festgeschrieben wird“ |

Diese Änderungen hatte „Gegen einen späteren Codestand prüfen“ vorab genannt; sie traten genau so
ein, dazu acht Zeilen in Tabelle 10 (siehe dort). Ein Urteil kam nicht hinzu: Alle 39 Änderungen
enden in „nicht entscheidbar“.

## Andere Stellen mit Zahlen dieser Simulation

Auch die Abschnitte 6 und 13 der Präregistrierung und Abschnitt 9 der Entscheidungen nennen
Zahlen dieser Simulation, und zwar die des Regelcodes, der festgeschrieben wird
(`results_fest/tables.md`). Die Zahl der Zeile Sperre in Abschnitt 13 zählt `tables.py` seit Welle
3b aus den gespeicherten Werten je Seed (Tabelle 8). Wo `tables.md` (Regelcode `2e1c46b`) eine
andere Zahl hat, steht sie dahinter („2e1c46b:“). Ihre Quellen:

| Stelle | Zahl | Quelle |
|---|---|---|
| Präregistrierung, Abschnitt 6, Varianten (Deckel 5 %) | ohne die Forderung 5 bis 19 % Ja | Tabelle 5 (5,0 bis 19,1; 2e1c46b: 5,2 bis 19,3) |
| Präregistrierung, Abschnitt 6 (1 von 3 240) | mit der Forderung Ja in 1 von 3 240 | Tabelle 3, Zeile A4; Tabelle 5, Liste der Ja-Fälle (τ = 5 %, idx 242) |
| Präregistrierung, Abschnitt 13, Zeile Sperre | „nur bei L_m < 0 in jedem Seed“ gab 44 der 107 richtigen Nein zurück, die die Sperre verhinderte; kein Urteil wurde falsch | 44 der 107: Tabelle 8, Spalten „Sperre … verhindert ein Nein“ und „davon zurück, wenn L_m < 0 in jedem Seed gelten muss“ und der Satz darunter (N2g0 18 von 53, N2g2 8 von 20, N2g5 1 von 3, A1 17 von 31). Kein Urteil wurde falsch: In H1, H2, A2, A3 und A4 verhinderte die Sperre der Hauptanalyse kein Nein (Tabelle 8), und der Schalter selbst (`negative_gap_lock: jeder_seed`, mit den Varianten) änderte dort auf 317 Experimenten kein Urteil und gab sonst nur die 44 Nein („Was die Regel ändert“, letzter Punkt) |
| Präregistrierung, Abschnitt 13, Zeile Seeds | A3, τ = 5 %, fünf Seeds: 6 und 5 %, die ersten drei Seeds 1 %; H1: 19 → 55 (2e1c46b: 20 → 56) und 9 → 13 % | Tabelle 9, Zeilen A3 und H1 |
| Präregistrierung, Abschnitt 13, Zeile Seed-Kriterium | H1, 3 τ: 56 statt 13 % (fünf Seeds), 19 (2e1c46b: 23) statt 9 % (drei); A3, 3 τ, fünf Seeds: 5 → 14 % | Tabelle 9, Zeilen H1 und A3, 3 τ |
| Entscheidungen, Abschnitt 9, Deckel 5 % | 5 bis 19 %; mit der Forderung 1 von 3 240; H1 unverändert | Tabelle 5; Tabelle 3, A4; H1 mit und ohne die Forderung je Zelle gleich (407, 398, 350, 296, 105, 40 von 540; 2e1c46b: 417, 401, 360, 296, 106, 40; gezählt mit `tables.decide_rows`) |
| Entscheidungen, Abschnitt 9, Nicht austrainiertes A2 | bei wahrer Hypothese in 24 von 3 240 Experimenten mit drei Seeds ein richtiges Ja zurück (0,7 %), in den Welten, in denen ein Nein richtig ist, 43 von 5 832 richtige Nein | Tabelle 8, Zeile H1, Spalte „„nicht austrainiert“ verhindert ein Ja“ (2e1c46b: 0); Spalte „„nicht austrainiert“ verhindert ein Nein“ über N1 bis A1 (9 Welten zu 648): N1 10, N2g0 3, N2g2 3, N2g5 2, N5 12, N6 11, A1 2 (2e1c46b: 39, N5 8; die 4 mehr in N5 sind die aus `results_fest/geaendert.json`) |
| Entscheidungen, Abschnitt 9, Seed-Kriterium nach Wortlaut | 9 / 13 %, ohne gemeinsamen Anteil 19 / 55 % (2e1c46b: 20 / 56 %) | Tabelle 9, Zeilen H1 |

## Grenzen

- Das Rauschmodell ist eine Annahme. Die Zahlen sagen, wie sich die Regel unter diesem Modell
  verhält, nicht, wie oft sie im echten Lauf Ja sagt.
- 4 000 statt 100 000 Bootstrap-Ziehungen (Mediane 500 statt 10 000): Knappe Holm-Entscheidungen
  können im echten Lauf anders ausfallen. Die Rechenzeit ließe sonst keine Hunderte Experimente je
  Zelle zu.
- Jede Messkette besteht, jede Variante läuft, kein Arm ist gekürzt. Fehlende Werte, Kürzungen
  nach Abschnitt 12 und ein verfehlter Deckel kommen hier nicht vor. Der Auslöser „A2 holt noch
  auf“ greift nie, und E2 scheitert nie an der Budget-Parität auf den Auswertungsdokumenten
  (siehe „Gegen einen späteren Codestand prüfen“).
- Die Intervalle sind 95-%-Intervalle nach Wilson je Zelle, ohne Korrektur für die vielen Zellen.

## Felder einer Zeile

Jede Zeile ist ein JSON-Objekt. Schlüssel: `w` Welt, `t` τ, `sh` gemeinsamer Anteil (Vielfaches
von τ), `i` idx, `S` Seeds; `sg`, `su` die Einstellung des Dokument-Rauschens; `cv` der Codestand;
`sec` die Rechenzeit. Zeilen mit `_meta` beschreiben einen Lauf (Start, Ende, Argumente, Paket,
SHA-256 der vier Dateien, Python- und numpy-Version, Dauer; bei späteren Aufrufen auch `harness`,
die SHA-256 von `run.py` und `sim.py`). Ereignis `recompute_cf`: ein Aufruf mit `--recompute-cf`,
mit der Zahl der nachgerechneten Zeilen und der Liste der geänderten Gegenproben (`changed`).
Zeilen mit `error` sind fehlgeschlagene Experimente (keine in diesen Läufen); seit Welle 2c auch
jedes, in dem der Regelcode ein Eingabeproblem nennt (siehe „Codestand“).

3-Seed-Zeilen: `v` Urteil (`ja`, `nein`, `ne`); `c` die sechs Bedingungen E1, E2, E4, E3,
Kapazität, Unterraum als `P` erfüllt, `F` widerlegt, `U` unklar, `A` nicht auswertbar; `c5` E1, E2,
E4 in „Deckel 5 %“; `rs` die Gründe als Kürzel (`U:E3` unklar, `F:E2` widerlegt, `C5:E2:F` in
„Deckel 5 %“ nicht erfüllt, `XP:E2`/`XF:E2` eine Variante widerspricht einem Ja/Nein, `K:`
Messkette, `R:` Variante nicht gelaufen); `ro` worauf ein Nein ruht; `ms` M*; `rk` r*, `ru` r*
unbekannt, `cr` tragende Ränge, `maj`, `bc`, `cc`, `lh` die Ränge mit Mehrheit, mit Vorsprung vor
der Kontrolle, „kann nicht tragen“, Vorsprung unter der halben Lücke in jedem Seed; `RKA`, `RKN`
fünf Bits „R_m(r) > 0,5 belegt“ für die Ränge 0, 1, 2, 4, 8; `l`, `l5` l_m je Seed ohne und mit
Deckel 5 %; `L5` „L_m > 0 belegt“ mit Deckel 5 % (KA, KN); `ch` nicht bestandene Messkette, `nr`
nicht gelaufene Varianten, `x` Widersprüche (Bedingung → Varianten), `tr` A2 austrainiert, `neg`
Maße mit „L_m < 0 belegt“, `wd` wegen „nicht austrainiert“ zurückgenommene Widerlegungen, `cf` die
Gegenproben `lock`, `train`, `rstar`. Mit dem Regelcode von Welle 3b ist `cr` leer, wenn A2 nicht
austrainiert ist (dann trägt kein Rang, Abschnitt 4); die zurückgenommenen Erfüllungen von E3 und
Kapazität stehen in `c` und `rs` (unklar). Aus `neg` und `l` zählt `tables.py` die Alternative
„Sperre nur bei L_m < 0 in jedem Seed“ (siehe „Was die Regel ändert“).

5-Seed-Zeilen: `a` mit den Auswertungen `3`, `3st`, `5`, `5st` (je `v`, `c`, `c5`, `rs`, `ro`,
`ms`, `ru`).
