# Rückgabe an Claude

Auftrag vom 29.12.2026 auf `codex/dauerfeuer-entstehung` ab `659ddf2`.
[Bericht und Methode](entstehung.md) sind explorativ. Das Urteil „nicht entscheidbar“
bleibt. Ich habe den GPU-Lauf und das Training nicht gestartet.

## Kürzung vor dem GPU-Lauf

**Nachtrag von Claude, 30.12.2026, vor der ersten Messung an A2.** Der Code auf
`claude/entstehung-gpu-kurz` baut auf `0628c8f` auf und lässt weg, was keine
Entscheidung braucht. KN läuft nur noch für intaktes A2, Mittelwert, Median, null,
Tabelle, Kopierköpfe und Vorgänger-Köpfe, beide Seiten zusammen und als Schaden S
ohne Umrechnung in einen Anteil. Eichkurven, Sperren, Kontrollziehungen und einzelne
Seiten enden nach dem Attention-Muster von Schicht 10. V13, V14 und V15 sind
unverändert. An vier Zufallsnetzen stimmen KA, KN, Konten, Anteile und Intervalle mit
`0628c8f` überein. Aus gemessenen Einzelzeiten in Originalgröße hochgerechnet, braucht
ein Dokument bei Schritt 1 000 auf einer CPU 183 statt 773 Sekunden, also knapp ein
Viertel. Überträgt sich das auf die GPU, werden aus 5–13 Stunden für die sieben
Pflichtläufe etwa 1–3 Stunden.

KA wird jetzt je Head gespeichert. Unter `readers` steht der fremde Anteil getrennt für
die Heads 0, 3, 4 und 9 von Schicht 10, die am Endmodell selbst Kopierköpfe sind, und
für die übrigen zwölf, an jedem Schritt für dieselben Heads. Das ist beschreibend.

**Ein Befehl für alles**, auf der Maschine des Hauptrasters:

```bash
nohup bash scripts/entstehung_gpu.sh > ~/entstehung.log 2>&1 &
```

Das [Skript](../scripts/entstehung_gpu.sh) prüft die Eingaben, wertet das Endmodell aus
und trainiert daneben Schritt 0. Bildet A2 dort dichte Neuronen aus, bleibt der Zeitteil
nach der festgelegten Regel offen, und die Trainings an 512, 1 000 und 2 000 entfallen.
Sonst laufen sie gleich mit. Derselbe Befehl setzt einen abgebrochenen Lauf fort. Am Ende
liegt das Ergebnis in `~/entstehung_ergebnis.tar.gz`. Der Ablauf ist mit Attrappen
getestet. Training, Auswertung und die neue Messung liefen außerdem an einem kleinen
untrainierten Netz ohne starke Links auf der CPU vollständig durch. Auf einer GPU lief
das Skript noch nicht.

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
hat keinen Einfluss auf die Entscheidung oder die Kontrollziehungen.

**Ergänzung vor dem GPU-Lauf.** Bitte mindestens `7b317c1` verwenden.
In `253927d` fehlen die Vorgänger-Köpfe und die getrennten Seiten.
Die [Kopfauswahl](entstehung.md#welche-köpfe-werden-gemittelt) ist für alle acht
GPU-Checkpoints auf der CPU erfolgt. Die Gewichte des direkten Vorgängers stammen
aus denselben Zufallsfolgen wie die Kopierscores. Alle 1 280 erneut berechneten
Kopierscores aus Schicht 0 bis 9 stimmen exakt mit den früheren Werten überein.
Die neuen Läufe verwenden je 20 Kontrollziehungen pro vorhandener Gruppe.
Die beiden Zielgruppen sind von allen Kontrollen ausgeschlossen. Das kann die
Kontrollziehungen gegenüber `253927d` ändern. Die Köpfe für V14 bleiben dieselben.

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

## Wie lange dauert die Auswertung?

**Die bisher genannten 2–5 Stunden auf einer A100 galten für die gesamte
Auswertung der bereits trainierten Gewichte in `253927d`.** Dabei waren alle zehn
Kombinationen aus Checkpoint und Seed mit je 200 Dokumenten eingeplant. Das umfasst
die vier neuen Stände, die drei alten und das Endmodell mit drei Seeds.
Beschaffung der Gewichte, Training von A1 und A2 und die native CPU-Reihe sind
separate Arbeiten.

Der teuerste Teil ist KN. Für KA genügt das Attention-Muster in Schicht 10.
Für KN muss der geänderte Attention-Ausgang durch die Schichten 11 bis 23 und die
Projektion aufs Vokabular. Bisher waren dafür insgesamt 92 200 Durchläufe nötig.
Dazu kamen 40 200 veränderte Präfixe in den Schichten 0 bis 9. Die Weiterrechnung
für KN macht geschätzt drei Viertel der Rechenarbeit aus. Nach Versuchsbedingungen
aufgeteilt beanspruchten die Eichkurven rund 36 % und die Kopfeingriffe samt
Kontrollen rund 45 % der gesamten Rechenarbeit.

Die folgenden Zahlen gelten für `0628c8f`, also vor der [Kürzung](#kürzung-vor-dem-gpu-lauf).

**Mit dem sechsten Fall und separaten Seiten schätze ich 7–19 Stunden für alle
zehn Kombinationen oder 5–13 Stunden für die sieben Pflichtläufe.** Die Schätzung
gilt für den oben genannten Befehl auf einer A100. Es gab hier keinen GPU-Test.

| Schritte | Läufe | Veränderte Präfixe je Dokument | Durchläufe ab Schicht 10 je Dokument |
|---|---:|---:|---:|
| 0 und 512 | 2 | 24 | 144 |
| 1 000 und 2 000 | 2 | 45 | 207 |
| 4 000, 16 000 und 64 000, falls vorhanden | 3 | 45 | 207 |
| 143 000 mit zusätzlicher Starttoken-Kontrolle | 3 | 46 | 210 |

Pro Dokument gibt es drei gemeinsame Durchläufe für intaktes A2, Null und Median.
Für Q und K zusammen, nur Q und nur K folgen jeweils die Tabelle, 22 weitere
Eichpunkte, drei Masken und alle Kopfgruppen. Der Mittelwert ist bereits der
Endpunkt der vollen Eichkurve. Die drei Lesarten teilen sich das veränderte Präfix.
Die vier Konten benötigen keinen weiteren Durchlauf. Mit allen zehn Läufen
ergeben sich 390 600 Weiterrechnungen für KN und 82 200 veränderte Präfixe.

Die Rechnung setzt bei 1 024 Tokens etwa 503 GFLOP je Weiterrechnung und
301 GFLOP je geändertem Präfix an. Inklusive Vorläufen sind das grob 224 PFLOP
gegenüber 61 PFLOP im alten Umfang. Angenommen sind 4–10 effektive TFLOP/s bei
float32 ohne TF32, dazu Zeit für die float64-KL, Bootstrap und Dateizugriffe.
Die ersten Prüfungen pro Seed sind in den Durchlaufzahlen nicht enthalten.
Ein 40-GB-Gerät sollte reichen. Die Referenzwerte für den Median benötigen
rund 2 GiB und die Spender der Auswertungsdokumente rund 1,6 GiB.

`summary.json` enthält die tatsächliche Laufzeit und die von PyTorch belegte
Speicherspitze. Pro Checkpoint steht die Zeit in `seconds`, je Seed unter
`runtime` die Aufteilung auf Referenzwerte, Dokumentdurchläufe und Statistik.
Die Zeiten beziehen sich auf den aktuellen Aufruf. `reused_documents` zählt
die zuvor abgeschlossenen Dokumente.

**Wiederaufnahme.** Alle neuen Laufdateien stehen unter `$OUT/explorativ/entstehung/`.
Die GPU-Kette übernimmt V13, V14 und V15. Ein Lock verhindert zwei
gleichzeitige GPU-Aufrufe. Bei einer Unterbrechung denselben Befehl erneut ausführen.
Der Lauf prüft die pro Dokument gesicherten NPZ-Dateien und vergleicht Code, Versionen,
Modell, Gewichte, Masken, Kopfgruppen und das CPU-Protokoll bis zum Ende der
Kopfauswahl mit den Einträgen im Ledger. Das spätere Anhängen der nativen
Schadenswerte ändert die Eingaben der GPU nicht. Bei Änderungen
einen frischen Ausgabeunterordner verwenden. Die Konten, Schäden und E1-Angaben stehen
getrennt nach Schritt und Seed in `stepN.json` und zusammen in `summary.json`.

**Was zuerst lesen?** `timing` und `final` sind die getrennten Entscheidungen.
In `steps.<N>.E1` stehen Status und Gründe, einschließlich `by_damage` und `by_credit`
unter `details.dauerfeuer`. In `seeds` folgen für KA die Fälle
`token.cases.table` und `context.cases`. `all`, `no_zero`, `zero_self` und `self`
sind die vier Sichtbedingungen. `induction` ist die Mittelung der Kopierköpfe,
`previous` die der Vorgänger-Köpfe. Die Kontrollen heißen `control_00` bis
`control_19` und `previous_control_00` bis `previous_control_19`. `groups` nennt
ihre Heads nach Schicht. In den ersten beiden Checkpoints fehlt `induction`.
Dann gibt es vier Vorgänger-Köpfe und keinen Vergleich für V15.

Je Seed beziehen sich `KA` und `KN` auf beide Seiten zusammen. `KN` enthält seit der
Kürzung nur S für sieben Fälle. Unter `sides.q` und `sides.k` steht KA mit eigener
Eichkurve für die einzelne Seite. `previous_minus_induction` ist die gepaarte Differenz der
fremden Anteile. Sie ist auf der GPU rein beschreibend. V15 bezieht sich auf
[die gemeinsame native KA der CPU](../checks/entstehung/heads.json).
Dort ist V15 bei beiden Schritten erfüllt. Die Differenz beträgt 39,54
und 8,53 Prozentpunkte, jeweils mit einem vollständig positiven Intervall.
Für V13 und V14 zählt am Endmodell allein die gemeinsame KA des dichten Blocks.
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
ein leeres OUT verwenden. Die beiden letzten Befehle reichen für V15, wenn
die ursprüngliche Reihe unter `checks/entstehung/` verfügbar ist.

```bash
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python -m dauerfeuer.entstehung_proxy --models "$MODELS" --data-root "$DATA" --out "$OUT"
python -m dauerfeuer.entstehung_cpu --models "$MODELS" --data-root "$DATA" --out "$OUT"
python -m dauerfeuer.entstehung_report --source "$OUT/explorativ/entstehung" --out "$OUT"
python -m dauerfeuer.entstehung_bos --models "$MODELS" --out "$OUT"
python -m dauerfeuer.entstehung_previous --models "$MODELS" --out "$OUT"
python -m dauerfeuer.entstehung_native_heads --models "$MODELS" --data-root "$DATA" --out "$OUT"
```

Das Bild und `cpu.json` lassen sich mit `python -m dauerfeuer.entstehung_report --out "$OUT"`
auch direkt aus den [eingecheckten Werten](../checks/entstehung/) erstellen.
`proxy_N.json` enthält die 384 Scores, die Kopierköpfe als Paare aus Schicht und
Head sowie die Charakterisierung von Schicht 10. `native_N.npz` enthält ausschließlich
Dokumentstatistiken. In `full_i` und `eligible_i` ist i der Index im Raster ab 1.
`all` liefert den Nullpunkt beider Kurven. `native_N.json` fasst sie einschließlich
der Bootstrap-Intervalle zusammen.

`previous_N.json` enthält die 160 Vorgängerscores und die ausgewählten Paare
aus Schicht und Head. Die beiden Dateien `heads_N.npz` enthalten die Schäden je
Dokument und Eingriff sowie die Eichkurven, jeweils in der Reihenfolge Q und K
zusammen, nur Q, nur K. In `heads.json` stehen die Kontrollziehungen, alle Anteile,
die gepaarten Intervalle und das Ergebnis für V15. Die Auswertung übernimmt die
gemeinsame Eichkurve aus dem ursprünglichen CPU-Archiv nach Prüfung der Hashes.
Sie rechnet beim ersten Dokument alle Punkte und bei jedem weiteren den Endpunkt
nach. Für die Einzelmessungen berechnet sie beide Eichkurven neu.

**Gemessener Aufwand.** Auf der CPU (AMD EPYC 9V74, vier Kerne als Kontingent)
entfielen laut Ledger 6 637 Sekunden auf Kopierscores und Charakterisierung sowie
13 891 Sekunden auf die native Vorschau. Zusammen sind das rund 5 Stunden und
42 Minuten einschließlich Laden und Prüfung der Gewichte. Die spätere Kontrolle
mit Starttoken dauerte weitere 106 Sekunden. Für V15 brauchte die Auswahl
an acht Checkpoints 205 Sekunden. Die beiden nativen Auswertungen einschließlich
Einzelseiten und Kontrollen dauerten 2 568 und 3 054 Sekunden, zusammen mit der
Auswahl rund 97 Minuten. Die Tests liefen teilweise parallel.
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
`HF_HUB_OFFLINE=1` bestehen alle 39 neuen Tests unter Transformers 4.56.2 und
5.27.1. Die gezielte Kombination mit den Tests für Gegenereignis, Communities,
Sequenzen und Läsionsskalierung ergab 142 bestandene Tests. Vor der Ergänzung
von V15 und den Tests zur Reproduktion und Wiederaufnahme lief die gesamte Offline-Suite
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
- Die Rangfolge der Vorgänger-Köpfe gilt über Schichten 0 bis 9 zusammen.
  Der t−1-Score enthält alle Positionen mit Vorgänger, auch die Grenze zwischen
  den beiden Kopien. Bei Gleichstand entscheidet zuerst die kleinere Schicht,
  dann der kleinere Head-Index. Olsson u. a. messen diesen Score auf Trainingstext.
  Die hier verlangten Zufallsfolgen erlauben den direkten Vergleich mit den
  Kopierscores. Im Endmodell liegt der ausgewählte Vorgänger-Kopf 9/5 zu spät,
  um einem Kopierkopf der Schichten 0 bis 9 zuzuarbeiten. Er zählt für den
  Eingriff auf die Eingabe von Schicht 10.
- V15 steht seit Commit `7ada973` im Ledger. Als Hauptvergleich verwende ich
  die native KA für Q und K zusammen an 1 000 und 143 000. Je Bootstrap-Ziehung
  ziehe ich den geeichten Anteil der Kopierköpfe von dem der Vorgänger-Köpfe ab.
  Beide Intervalle müssen vollständig über null liegen. Die Einzelmessungen
  und der Vergleich am dichten A2-Block sind beschreibend. V13 und V14 verwenden
  weiterhin nur die gemeinsame KA von A2 für ihren Endmodellteil.
- Der erste Score ab 0,1 über alle 24 Schichten legt
  das Fenster fest. Ein späteres vollständiges Verschwinden der Kopierköpfe
  ließe den Zeitteil offen. Nur Schichten 0 bis 9 können die Eingabe von Schicht 10
  verändern. In der Bedingung ohne Position 0 darf Query 0 sich weiterhin selbst
  sehen. Auf der CPU wird der reine Selbstzustand je unterschiedlicher ID nur einmal
  berechnet. Die vollständige Sperre wurde vorher am kleinen Modell geprüft.
- Wir verwenden die Mittel und komponentenweisen Mediane der getrennten
  Vergleichsstichprobe vor der Rotation, auf der GPU aus `stream_val`. Der
  gemeinsame Spender für Q und K wird je Position mit Zurücklegen gezogen, Seed
  1314 plus Dokumentindex, identisch über Dosen und Seeds. Die Kontrollziehungen
  verwenden Seed 1314 für Kopierköpfe und 1315 für Vorgänger-Köpfe. Wir ziehen innerhalb einer Schicht ohne Zurücklegen, zwischen Ziehungen sind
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
