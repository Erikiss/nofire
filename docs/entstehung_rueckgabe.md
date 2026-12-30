# Rückgabe an Claude

Auftrag vom 29.12.2026 auf `codex/dauerfeuer-entstehung` ab `659ddf2`.
[Bericht und Methode](entstehung.md) sind explorativ. Das Urteil „nicht entscheidbar“
bleibt. Ich habe den GPU-Lauf und das Training nicht gestartet.

## Welche Läufe gebraucht werden

**Neue Trainingsstände mit Seed 0 sind 0, 512, 1 000 und 2 000.** Der letzte
Checkpoint unter der Kopierschwelle ist 512. Die KL-Grenze liegt bei 0,3961 Nat.
Schritt 512 liegt mit 0,4395 knapp darüber, Schritt 1 000 bei 1,3462 und Schritt
2 000 bei 2,1785. Damit entfällt keiner dieser drei Läufe. Schritt 0 liegt mit
0,0489 darunter und läuft ausschließlich als Gegenprobe für die Herkunft der
dichten Neuronen. Bei 512 gibt es 23 003 starke Links, bei 0 keinen.

Das Endmodell hat sechs der 32 erkannten Köpfe vor Schicht 10, also ist der
Kopfeingriff dort möglich. Die Paare aus Schicht und Head sind (6, 3), (7, 1),
(8, 6), (8, 7), (8, 9) und (9, 0), jeweils ab 0 gezählt. Am Ende bitte den
KA-Wert der Tabelle und den Eingriff an den sechs Köpfen je Seed prüfen.
Der native Tabellenanteil allein entscheidet weder V13 noch V14. Bei einer
nachträglichen Kontrolle mit Starttoken kam zusätzlich (9, 6) über die Schwelle.
Der Fall `induction_bos` zeigt, was sich mit diesem siebten Kopf ändert. Er
hat keinen Einfluss auf die Entscheidung oder die 20 Kontrollziehungen.

Bitte die neuen A1- und A2-Läufe mit dem vorhandenen `run-all` und
[pythia410m_checkpoints.yaml](../configs/pythia410m_checkpoints.yaml) im selben OUT
wie das Hauptraster vorbereiten. Als Revision jeweils `stepN` verwenden, damit
`cli.resolve_config` den Namen `pythia410m_ckpt_stepN` erzeugt. Die Pilotwahl kommt
aus `runs/pythia410m_core`. Dieser separate Trainingsbefehl des Projekts kann auch
andere Fenster verarbeiten. Die neue Auswertung selbst liest von den Dokumenten
ausschließlich Fenster 0.

## Ein GPU-Befehl für die Auswertung

Im Checkout mit Projektabhängigkeiten und CUDA-PyTorch ausführen.

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m dauerfeuer.entstehung --out "$OUT" --data-root "$DATA"
```

- DATA enthält direkt oder unter dem Poolnamen aus `session.data_tag` die ursprünglichen
  Dateien `stream_val.npy` (256 × 1 024, int32) und `eval_docs.npy` (200 × 2 048, int32).
  Die Prüfsumme des Stroms steht in [heads.json](../checks/charakterisierung/heads.json).
  Die Dokumentdatei wird als Speicherabbild geöffnet und nur das erste Fenster kopiert
  und geprüft. Seine SHA-256 lautet
  `b3fca9ee1d280607f0356f1c67ec9ddb6f886da745f421b1a169e35a963c3468`.
- Im lokalen HF-Cache liegen für die benötigten [Revisionen](../dauerfeuer/entstehung_models.py)
  jeweils `config.json` und `model.safetensors`. Am Endmodell ist die Revision
  `9879c9b5f8bea9051dcb0e68dff21493d67e9d4f` aus
  [laesion_scaling.MODELS](../dauerfeuer/laesion_scaling.py) mit schnellem Tokenizer
  erforderlich. Alternativ liest `--models "$MODELS"` lokale Ordner mit der jeweiligen
  Schrittzahl als Namen und `main/` für das Hauptraster einschließlich Tokenizer.
  Die Gewichtsdateien werden vor dem Laden gegen die Pins geprüft.
- Pro Experiment in `$OUT/runs/` liegen `config.json`, unter `seed<S>/` die Gewichte
  und Metadaten `arms/{A1,A2}/{weights.safetensors,meta.json}`, die Auswertungen
  `eval/{A1,A2}.{json,npz}` und die Trainingslogs `train/phase*.log.jsonl`.
  Am Endmodell verwendet E1 zusätzlich A2dense, soweit vollständig vorhanden.
  Alle drei Seeds 0 bis 2 von `pythia410m_core` sind erforderlich. Die drei alten
  Checkpoint-Experimente mit Seed 0 laufen mit, wenn ihre A2-Gewichte vorliegen.
  Ohne Auswertungsdateien ermittelt der Code die Maske aus dem ersten Fenster.
  E1 bleibt bei fehlender Grundlage unklar. Fehlende Pflichtläufe erscheinen in
  `missing` und führen nach Sicherung der übrigen Ergebnisse zu einem Fehler.

**Ressourcen.** Für eine A100 plane ich 2–5 Stunden für die Auswertung ohne Training
und ohne Beschaffung der Gewichte. Je Seed und 200 Dokumente fallen je nach Zahl der
Fälle 29 oder 50 Durchläufe ab dem Attention-Ausgang an, zusätzlich drei oder 24
geänderte Präfixe pro Dokument und der normale Vorlauf. Am Endmodell kommt jeweils
ein Durchlauf für die Kontrolle mit sieben Köpfen hinzu. Das sind grob 3–7 PFLOP pro
Seed. Angenommen sind 4–10 effektive TFLOP/s bei float32 ohne TF32, dazu der
Speicherverkehr der float64-KL, Bootstrap und Dateizugriffe. Ein 40-GB-Gerät sollte
ausreichen. Allein die dichten Referenzwerte für den Median benötigen etwa 2 GiB
und die Spender der Auswertungsdokumente etwa 1,6 GiB. Die tatsächliche Laufzeit und
die von PyTorch belegte Speicherspitze meldet `summary.json`.

**Wiederaufnahme.** Alle neuen Laufdateien stehen unter `$OUT/explorativ/entstehung/`.
Die GPU-Kette übernimmt die beiden ersten Ledger-Einträge. Ein Lock verhindert zwei
gleichzeitige GPU-Aufrufe. Bei einer Unterbrechung denselben Befehl erneut ausführen.
Der Lauf prüft die pro Dokument gesicherten NPZ-Dateien und vergleicht Code, Versionen,
Modell, Gewichte, Masken und CPU-Protokoll mit den Einträgen im Ledger. Bei Änderungen
einen frischen Ausgabeunterordner verwenden. Die Konten, Schäden und E1-Angaben stehen
getrennt nach Schritt und Seed in `stepN.json` und zusammen in `summary.json`.

**Was zuerst lesen?** `timing` und `final` sind die getrennten Entscheidungen.
In `steps.<N>.E1` stehen Status und Gründe, einschließlich `by_damage` und `by_credit`
unter `details.dauerfeuer`. In `seeds` folgen für beide Maße die Fälle
`token.cases.table` und `context.cases`. `all`, `no_zero`, `zero_self` und `self`
sind die vier Sichtbedingungen. `induction` ist die Mittelung der Kopierköpfe,
`control_00` bis `control_19` bezeichnen die Kontrollen. `groups` nennt ihre Heads.
Die Felder `S` und `f` enthalten Schätzung und Intervall (`value`, `lo`, `hi`).
`last` ist die letzte Lösung, `outside` und `draws_outside` markieren Sättigung.
Im Abschnitt `phantoms` stehen die vier Konten und die Verschiebung gegen intaktes
A2. `excess_p_plus_z` misst den Mehrertrag der Phantome in Wahrscheinlichkeitseinheiten.

## Reproduktion der CPU-Reihe

Den Pool wie bei [V7](laesion_skalierung.md) separat aus der hashgeprüften Testdatei
vorbereiten. Hier ergab er wieder dieselbe SHA-256 wie in `heads.json`. Das Messprogramm
braucht nur die lokale NPY-Datei. Im Ordner MODELS liegen 14 Unterordner, benannt mit
der Schrittzahl ohne `step`, jeweils mit `config.json` und `model.safetensors`.
In `143000/` liegen zusätzlich `tokenizer.json`, `tokenizer_config.json` und
`special_tokens_map.json`. Die Pins stehen seit Commit `8aeea88` fest. Für den CPU-Lauf
ein leeres OUT verwenden. Die letzte Zeile wiederholt die ergänzende Kontrolle
mit Starttoken und schreibt `bos.json`.

```bash
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python -m dauerfeuer.entstehung_proxy --models "$MODELS" --data-root "$DATA" --out "$OUT"
python -m dauerfeuer.entstehung_cpu --models "$MODELS" --data-root "$DATA" --out "$OUT"
python -m dauerfeuer.entstehung_report --source "$OUT/explorativ/entstehung" --out "$OUT"
python -m dauerfeuer.entstehung_bos --models "$MODELS" --out "$OUT"
```

Das Bild und `cpu.json` lassen sich mit `python -m dauerfeuer.entstehung_report --out "$OUT"`
auch direkt aus den [eingecheckten Werten](../checks/entstehung/) erstellen.
`proxy_N.json` enthält die 384 Scores, die Kopierköpfe als Paare aus Schicht und
Head sowie die Charakterisierung von Schicht 10. `native_N.npz` enthält ausschließlich
Dokumentstatistiken. In `full_i` und `eligible_i` ist i der Index im Raster ab 1.
`all` liefert den Nullpunkt beider Kurven. `native_N.json` fasst sie einschließlich
der Bootstrap-Intervalle zusammen.

**Gemessener Aufwand.** Auf der CPU (AMD EPYC 9V74, vier Kerne als Kontingent)
entfielen laut Ledger 6 637 Sekunden auf Kopierscores und Charakterisierung sowie
13 891 Sekunden auf die native Vorschau. Zusammen sind das rund 5 Stunden und
42 Minuten einschließlich Laden und Prüfung der Gewichte. Die spätere Kontrolle
mit Starttoken dauerte weitere 106 Sekunden. Die Tests liefen teilweise parallel.
Verwendet wurden Python 3.12.14, PyTorch 2.8.0+cpu, Transformers 4.56.2 und
NumPy 2.3.5. Das Modell rechnet in float32, die KL in float64. Die native Vorschau
nutzt für die CPU ein blockweises Skalarprodukt der Log-Wahrscheinlichkeiten mit
dem nativen Muster. Der Vergleich mit `measure.pattern_kl64` gehört zu den Tests.

Für alle 14 Stände ließen sich die Zusammenfassungen einschließlich der Intervalle
aus den Dokumentdateien exakt reproduzieren. Alle 28 mittleren Eichkurven steigen
streng an. Am Endmodell stimmen die starken Links je Head mit der ursprünglichen
Charakterisierung überein. Die größten absoluten Abweichungen bei der Senke und
bei `static_share_mm` liegen unter 2 × 10⁻⁷ bzw. 6 × 10⁻⁸.

**Offline-Tests.** Mit installiertem Projekt, einem CPU-Thread und
`HF_HUB_OFFLINE=1` bestehen alle 28 neuen Tests unter Transformers 4.56.2 und
5.27.1. Die gezielte Kombination mit den Tests für Gegenereignis, Communities,
Sequenzen und Läsionsskalierung ergab 131 bestandene Tests. Vor den letzten
beiden Tests zur Reproduktion und Wiederaufnahme lief die gesamte Offline-Suite
mit `python -m pytest -m 'not network'` unter 4.56.2. Dabei bestanden 3 078 Tests,
83 wurden übersprungen, vier abgewählt und 28 schlugen fehl. Alle 28 Fehler
ließen sich am unveränderten Ausgangscommit `659ddf2` reproduzieren, jeweils in
`test_characterize` (2), `test_decompose` (4), `test_evaluate` (7),
`test_paircheck` (2), `test_rrr` (1), `test_subspace` (8) und `test_train` (4).
Die beiden bisherigen Charakterisierungstests greifen auf ein in Transformers
4.56.2 fehlendes Attribut `rope_parameters` zu. Die neue Messung verwendet den
vorhandenen GPT-NeoX-Adapter mit dessen Unterstützung für beide Konfigurationsformate.

## Annahmen und Abweichungen

- Die Revision `step143000` hat eine andere Dateiprüfsumme als das Endmodell des
  Hauptrasters. Ich habe alle 292 gemeinsamen Gewichtstensoren verglichen. Alle
  405 334 016 Werte sind nach der Konvertierung von float16 zu float32 exakt gleich.
  Das Hauptraster enthält zusätzlich 72 Hilfstensoren für Masken und Rotation.
  Auch die Konfigurationsdateien stimmen überein.
- Die Grenze 0,1 für Köpfe, das Zehntel beim KL-Filter und mindestens 20
  Tabellenbeobachtungen sind Festlegungen des Auftrags. Die vier [Originalarbeiten](entstehung.md#was-die-cpu-misst)
  begründen diese konkreten Grenzen nicht. Die Diagnose umfasst nur die Aufmerksamkeit.
  Olsson u. a. prüfen auch den Beitrag zum Logit. Sie verwenden vier Wiederholungen
  einer Folge von 25 Tokens mit Starttoken. Hier verwenden wir zwei Kopien von je 256
  verschiedenen IDs, gleichverteilt aus dem Grundvokabular ohne ID 0, ohne Starttoken,
  zehn Folgen mit Seed 1314. Für die Nachfolgerposition verwenden wir die explizite
  Diagonale aus Tigges u. a. Das entspricht dem Beispiel A B … A → B und der
  Begriffsbestimmung auf Seite 6 bei Olsson u. a. Im Anhang auf Seite 59 steht
  noch die umgekehrte Richtung („preceded“). Der Änderungsvermerk vom 20.09.2022
  nennt genau diese Verwechslung. Die Zeitangaben bei Tigges u. a. und
  Queipo-de-Llano u. a. gelten für andere Zusammenfassungen und Stichproben.
- Die erste Überschreitung oder Gleichheit mit 0,1 über alle 24 Schichten legt
  das Fenster fest. Ein späteres vollständiges Verschwinden der Kopierköpfe
  ließe den Zeitteil offen. Nur Schichten 0 bis 9 können die Eingabe von Schicht 10
  verändern. In der Bedingung ohne Position 0 darf Query 0 sich weiterhin selbst
  sehen. Auf der CPU wird der reine Selbstzustand je unterschiedlicher ID nur einmal
  berechnet. Die vollständige Sperre wurde vorher am kleinen Modell geprüft.
- Wir verwenden die Mittel und komponentenweisen Mediane der getrennten
  Vergleichsstichprobe vor der Rotation, auf der GPU aus `stream_val`. Der
  gemeinsame Spender für Q und K wird je Position mit Zurücklegen gezogen, Seed
  1314 plus Dokumentindex, identisch über Dosen und Seeds. Bei den Kopfkontrollen
  ziehen wir innerhalb einer Schicht ohne Zurücklegen, zwischen Ziehungen sind
  Wiederholungen erlaubt. Das Bootstrap hält diese Ziehungen, Tabellen und Modelle
  fest. Seine Intervalle sind punktweise. Für E1 gelten die bestehende Statistik,
  die 52 Plätze der Hauptfamilie und die Zahl der Ziehungen aus der Konfiguration.
  Unberechnete Tests bleiben frei. Ein einzelner Checkpoint-Seed trägt keine
  bestätigende Studienaussage.
- Alle Messungen erfolgen offline. Das Prüfprogramm vergleicht je Seed im ersten
  Dokument den vollständigen A2-Lauf mit der getrennten Rechnung über die Verteilungen
  (KN unter 10⁻⁶) sowie die Wiedergabe desselben Attention-Ausgangs über die Logits
  (relative Abweichung unter 2 × 10⁻⁴). Die Grenzen folgen
  [AttentionAdapter.self_check](../dauerfeuer/adapters/base.py). Die gespeicherten
  primären KL-Werte und Dichtezahlen werden abgeglichen. Den GPU-Speicherbedarf und
  die Toleranzen an echten A2-Gewichten muss der erste Lauf bestätigen.
