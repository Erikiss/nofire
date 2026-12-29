# Nachtrag zur Präregistrierung

Die Präregistrierung (`docs/praeregistrierung.md`) bleibt nach dem Festschreiben unverändert;
ihr SHA-256 steht in `docs/praeregistrierung.sha256`. Alles, was danach entschieden, gemessen
oder geändert wird und die Auswertung berührt, steht hier, mit Datum und Grund. Das Ergebnis
selbst steht in `docs/befund.md`.

Ein Eintrag hat diese Form:

    ### JJJJ-MM-TT – Kurztitel
    Was: …
    Warum: …
    Wirkung auf die Auswertung: … (keine / Abschnitt X der Präregistrierung gilt so: …)

## Vom Piloten gewählte Werte (Abschnitt 10)

### 2026-12-27 – Pilot an Pythia-410m: Deckel 7 % hält nirgends, zwei Blocker
Was: Die Vorstufen liefen am 27.12.2026 ab 00:33 UTC mit dem Code von `be290ee` auf einer
gemieteten Maschine mit vier NVIDIA A100-SXM4-40GB. Der Pilot von
`configs/pythia410m_core.yaml` brauchte 57 min 03 s (1 220 Schritte je Einstellung). Sein Tor
meldet zwei Blocker nach Regel 5, „Bei keiner Einstellung hält der Deckel.“ und „Bei keiner
Einstellung hält das Budget 5 %.“, und sonst keinen. Ohne gewählten Arm mit Deckel 7 % liefen
dessen Budget-Arme, der Pfad-Arm und die Kapazitätskontrolle (Stufe 2) nicht, und Regel 6 (LIN
gegen den gewählten Deckel-Arm) wurde nicht angewandt; diese Prüfungen sind nicht gemacht, nicht
bestanden. Gesichert sind alle Ergebnisdateien der
Vorstufen, ohne Trainings-Checkpoints und Token-Pools, in `dauerfeuer_20261227T120800Z.tar.gz`
(`python -m dauerfeuer.launch archive`, 27.12.2026, 12:08 UTC; 170 Dateien, 1 436 086 636
Bytes, SHA-256 `11d8b72cfb5582a124b47935ba4385578cd5df5ce2fa87114d8b30cf8c2dbc1c`). Die
Sicherung ist am 27.12.2026 auf Eriks Rechner heruntergeladen; ihr SHA-256 stimmt dort mit
diesem überein.

- Deckel 7 %: hält bei keiner der 16 Einstellungen; das Raster ist nach Regel 4 um Faktor 10
  und Koeffizient 0,1 erweitert. Nächstbeste Einstellung: Faktor 10, Koeffizient 10
  (`cap_l10_c10`), am Rand des erweiterten Rasters.
- Deckel 5 %: hält bei Faktor 10 mit Koeffizient 10 und 100; das Raster ist um Faktor 10 und
  Koeffizient 1 000 erweitert. Gewählt ist die haltende Einstellung mit dem kleineren Ziel,
  Faktor 10 und Koeffizient 10 (Ziel 5,20 gegen 5,23). Sie liegt nach der Erweiterung wieder
  am Rand und bleibt (Regel 4).
- Budget 5 %: hält bei keiner der neun Einstellungen. Gemessen am gewählten Arm mit Deckel 5 %
  ist die Query-Seite 1,5- bis 37-mal so aktiv, die Key-Seite 0,86- bis 1,37-mal. Regel 2
  verlangt je Seite 0,95 bis 1,02 (Parität und Nutzung des Budgets) und je Head und Seite
  höchstens das 1,10-Fache des Budgets; auf der Query-Seite verfehlt jede Einstellung beides
  (je Head 1,9 bis 42).
- Budget 7 %: keine Pilotläufe. Seine Arme nehmen ihr Budget vom gewählten Arm mit Deckel 7 %,
  und den gibt es nicht.
- LIN: Faktor 3 hat das kleinste Ziel (KL 0,025, nmse 0,026); die Erweiterung auf Faktor 10
  ist schlechter (Ziel 0,135).
- Hochrechnung nach Abschnitt 12: 3 Seeds × 1,75 h = 5,25 Stunden auf NVIDIA A100-SXM4-40GB,
  unter der Schwelle von 48 Stunden; gekürzt wird nichts.

Werte je Einstellung, aus `pilot_choice.json` von der Konsole der Maschine abgeschrieben; die
Dateien selbst liegen in der Sicherung. Je Zelle: Muster-KL, Output-nmse, die
größere Seite des Anteils der Neuronen über dem 1,15-Fachen des Deckels (bei Budget-Armen: des
Aktivitätsverhältnisses zum gewählten Deckel-Arm), mittlere Feuerrate von Query und Key; alles
auf dem zurückgehaltenen Strom, auf zwei signifikante Stellen gerundet; `*` = hält. Zeilen: Lernraten-Faktor,
Spalten: Koeffizient. `alt_cap` und `alt_budget` sind Deckel und Budget 5 %, `cap` der Deckel
7 %, `linear` LIN.

```
== pythia410m_core | naechstbeste: cap_l10_c10 None
alt_budget: KL nmse ueber rate_q,k (*=haelt) | Spalten k = 1 10 1e+02
 lr 0.3 1.7 0.8 37 0.021,0.046     3.8 1.5 26 0.015,0.038     3.9 1.5 26 0.015,0.037
 lr 1   0.92 0.56 20 0.011,0.034   3.5 1.4 8 0.0046,0.03      3.9 1.5 5.7 0.0033,0.029
 lr 3   0.93 0.55 13 0.0075,0.034  2.8 1.1 4.4 0.0025,0.034   3.6 1.3 1.5 0.00083,0.034
alt_cap: KL nmse ueber rate_q,k (*=haelt) | Spalten k = 1 10 1e+02 1e+03
 lr 0.3 1.3 0.65 0.29 0.04,0.053   1.2 0.6 0.28 0.04,0.054    1.4 0.66 0.26 0.036,0.053  1.7 0.78 0.24 0.032,0.052
 lr 1   2.4 1 0.17 0.017,0.047     2.3 1 0.15 0.02,0.047      1.6 0.74 0.086 0.02,0.046  2.7 1.1 0.063 0.0089,0.045
 lr 3   3.3 1.3 0.054 0.0048,0.041 3.6 1.4 0.049 0.0043,0.041 3.6 1.4 0.047 0.0043,0.041 3.7 1.4 0.044 0.0037,0.041
 lr 10  3.7 1.4 0.01 0.00078,0.036 3.8 1.4 0.0078 0.00057,0.034* 3.8 1.5 0.0073 0.00053,0.032* 3.8 1.5 0.013 0.00051,0.033
cap: KL nmse ueber rate_q,k (*=haelt) | Spalten k = 0.1 1 10 1e+02
 lr 0.3 0.51 0.31 0.32 0.071,0.07  0.99 0.52 0.16 0.055,0.069 0.92 0.48 0.15 0.055,0.07  1.1 0.53 0.15 0.051,0.069
 lr 1   0.42 0.27 0.2 0.046,0.065  2.1 0.88 0.16 0.022,0.064  1.1 0.57 0.11 0.033,0.064  0.85 0.48 0.062 0.027,0.063
 lr 3   0.49 0.32 0.12 0.022,0.064 3.2 1.2 0.045 0.0053,0.059 3.6 1.4 0.055 0.0044,0.06  3.6 1.4 0.057 0.0046,0.059
 lr 10  0.57 0.37 0.083 0.012,0.064 3.5 1.3 0.026 0.0013,0.055 3.7 1.4 0.014 0.0006,0.051 3.8 1.5 0.023 0.00055,0.05
linear: KL nmse ueber rate_q,k (*=haelt) | Spalten k = -
 lr 0.3 0.095 0.079 - -,-
 lr 1   0.031 0.029 - -,-
 lr 3   0.025 0.026 - -,-
 lr 10  0.065 0.069 - -,-
```

Warum: Ausgang des Piloten nach Abschnitt 10.
Wirkung auf die Auswertung: Nach Regel 5 startet das Hauptraster nicht ohne Eriks
Entscheidung. Gibt er es frei, trainieren die Arme mit Deckel 7 % mit der nächstbesten
Einstellung (Faktor 10, Koeffizient 10) und die Budget-Arme ohne gewählte Einstellung mit der
Einstellung des Deckel-Arms ihrer Familie. Nach Regel 5 lohnt eine Freigabe dann nur mit einer
Änderung am Rezept, die als Abweichung unter „Abweichungen nach dem Festschreiben“ stehen
müsste. Eriks Entscheidung vom 27.12.2026 steht unter „Entscheidungen nach Abschnitt 13“, die
Änderung am Rezept unter „Abweichungen nach dem Festschreiben“.

Lesart, beschreibend (geht nicht in die Auswertung ein):
- Bei Koeffizient ab 1 verstummen mit steigendem Faktor die Query-Neuronen: Ihre mittlere Rate
  fällt von 3,2 bis 5,5 % bei Faktor 0,3 auf 0,05 bis 0,13 % bei Faktor 10, an Pythia-410m mit
  beiden Deckeln und an Qwen3-1.7B. Die Key-Neuronen (mit K-Pinning) feuern bei Faktor 10
  weiter, mit 3,2 bis 5,5 %. Mit fast stummen Queries liegt die Muster-KL bei 2,8 bis 3,8 und
  die Output-nmse bei 1,0 bis 1,5; an Qwen3-1.7B ist das nahe an gleichverteilter Attention
  (Kalibrierung: 3,05 gegen 3,19), für Pythia-410m steht hier kein Vergleichswert. In diesem
  Bereich hält der Deckel oder kommt ihm am nächsten.
- Bei Faktor 0,3 lernt Arm 1 das Muster, an Qwen3-1.7B mit einer Muster-KL von 0,59 bis 0,68
  nach 1 220 Schritten (die Quelle meldet 0,200 nach vollem Training). Der Deckel 7 % hält bei
  Faktor 0,3 (Koeffizient ab 1) aber weder an Pythia-410m noch an Qwen3-1.7B: Die Key-Neuronen
  feuern im Mittel am Deckel (6,8 bis 7,0 %), und auf der schlechteren Seite liegen 15 bis 24 %
  der Neuronen über dem 1,15-Fachen (Pythia-410m 15 bis 16 %, Qwen3-1.7B 17 bis 24 %). An
  Qwen3-1.7B gibt es dort zudem dichte Neuronen (6 auf der Key-Seite, bei Koeffizient 10 und
  100 auch 26 und 74 auf der Query-Seite).
- Die Kalibrierung lief mit der nächstbesten Einstellung und damit im Bereich der stummen
  Queries (Query-Rate im Piloten 0,077 %); ihre Attention-KL von 3,05 liegt nahe an der
  gleichverteilten Attention (3,19).
- Das Budget 5 % misst seine Parität an einem Arm mit stummen Queries (Query-Rate 0,057 %);
  daher die Verhältnisse bis 37 auf der Query-Seite.
- LIN trifft Muster und Output (Faktor 3: KL 0,025, nmse 0,026). Daten und die Messung von KL
  und nmse sind damit als Ursache unwahrscheinlich; die Messung der Feuerraten prüft LIN nicht.
  Naheliegend ist, dass es an den gedeckelten ReLU-Neuronen und ihrem Training liegt; LIN
  unterscheidet sich aber auch in Initialisierung, Pinning und Hinge, geprüft ist das nicht.
- Das Verstummen passt zu dem Mechanismus, den `dauerfeuer/neurons.py` und
  `docs/entscheidungen.md` (Zeilen „Straight-Through-Ersatzgradient“ und „Eingabe der
  Query-Neuronen“) beschreiben: Auf der Query-Seite ohne Pinning verschiebt der Gradient des
  Deckels über die Gewichte den Versatz der Voraktivierung, AdamW normiert jeden Eintrag, und
  die Zentrierung bremst das nur. An diesen Läufen geprüft ist das nicht.

### 2026-12-27 – Pilot mit Rezept B: Tor frei, Query-Seite fast stumm
Was: Die Vorstufen liefen ein zweites Mal, ab 17:22 UTC mit dem Code von `c56c7aa` (Rezept B,
unter „Abweichungen nach dem Festschreiben“), auf derselben Maschine mit drei der vier
A100-SXM4-40GB, in einem neuen Ausgabeordner; die Token-Pools der ersten Vorstufen wurden
wiederverwendet. Der Pilot von `configs/pythia410m_core.yaml` brauchte 1 h 17 min. Sein Tor
ist frei. Mit Deckel 7 % hält Regel 1 in genau einer Zelle, Faktor 3 mit Koeffizient 1 000, am
Rand des erweiterten Rasters; sie ist die Wahl. Dort liegen auf dem zurückgehaltenen Strom die
Muster-KL bei 0,68, die Output-nmse bei 0,41, der größere der beiden Anteile über dem
1,15-Fachen des Deckels bei 0,24 %, die mittlere Rate der Query-Neuronen bei 1,2 % und die der
Key-Neuronen bei 4,0 %. Bei Faktor 1 lagen in jeder Spalte 1,3 bis 1,6 % der Neuronen über dem
1,15-Fachen, bei einer mittleren Query-Rate von 2,8 bis 3,0 %. Mit Deckel 5 % (A1c5) halten drei
Zellen (Faktor 3 mit Koeffizient 10, Faktor 10 mit Koeffizient 1 und 10), mit mittleren
Query-Raten von 0,31 bis 0,79 %. Die Wahl des Budgets 7 % liegt nach der Erweiterung ebenfalls
am Rand des Rasters, die von Deckel 5 %, Budget 5 % und LIN nicht. Gewählt sind (am 28.12.2026
aus `pilot_choice.json` ausgelesen): Budget 7 % Faktor 10 mit Koeffizient 1, Deckel 5 % Faktor 3
mit Koeffizient 10, Budget 5 % Faktor 3 mit Koeffizient 100, LIN Faktor 3. Die
Hochrechnung nach Abschnitt 12: 3 Seeds × 1,73 h = 5,20 Stunden auf A100-SXM4-40GB, unter der
Schwelle von 48 Stunden. Gesichert sind alle Ergebnisdateien dieser Vorstufen, ohne
Trainings-Checkpoints und Trainings-Tokens, mit Manifest, Auswertungsdokumenten und
zurückgehaltenem Strom der zwei Token-Pools, in `dauerfeuer_20261227T224838Z.tar.gz`
(`python -m dauerfeuer.launch archive`, 27.12.2026, 22:48 UTC; 221 Dateien, 1 907 867 381
Bytes, SHA-256 `4612e46d801ca155efa69ed882d156a7e162717bc9db5eabc472b500e5c6cfa2`). Auf Eriks
Rechner heruntergeladen ist sie noch nicht. Nachgetragen am 28.12.2026: Inzwischen ist sie dort
heruntergeladen, und ihr SHA-256 stimmt mit diesem überein.

Je Zelle des Piloten (Muster-KL, Output-nmse, größerer Anteil über dem 1,15-Fachen, mittlere
Rate Query und Key; * = Regel 1 hält):

```
cap: KL nmse ueber rate_q,k (*=haelt) | Spalten k = 1 10 1e+02 1e+03
 lr 0.3 0.34 0.23 0.2 0.06,0.053   0.35 0.24 0.19 0.059,0.051 0.35 0.24 0.19 0.059,0.051 0.39 0.26 0.19 0.058,0.051
 lr 1   0.37 0.25 0.015 0.03,0.05  0.38 0.25 0.016 0.029,0.0480.39 0.26 0.015 0.028,0.0460.39 0.26 0.013 0.029,0.046
 lr 3   0.51 0.33 0.0024 0.015,0.0490.61 0.38 0.0044 0.013,0.0440.65 0.4 0.0034 0.012,0.0410.68 0.41 0.0024 0.012,0.04*
alt_cap: KL nmse ueber rate_q,k (*=haelt) | Spalten k = 1 10 1e+02
 lr 0.3 0.41 0.28 0.26 0.049,0.037 0.42 0.28 0.26 0.049,0.036 0.43 0.29 0.26 0.049,0.036
 lr 1   0.51 0.32 0.031 0.021,0.0350.54 0.33 0.029 0.02,0.033 0.53 0.34 0.031 0.02,0.032
 lr 3   1 0.52 0.014 0.0093,0.034  1.3 0.6 0.0088 0.0079,0.031*1.3 0.6 0.0093 0.008,0.029
 lr 10  2.4 0.96 0.0049 0.0039,0.028*2.7 1.1 0.0024 0.0031,0.022*2.7 1.1 0.0015 0.0031,0.019
```

Warum: Ausgang des Piloten nach Abschnitt 10.
Wirkung auf die Auswertung: Das Tor lässt das Hauptraster zu. Es ist mit Rezept B nicht
gestartet, weil die Kalibrierung mit Rezept B verfehlt ist (Eintrag unter „Kalibrierung“). Mit
Rezept C (unter „Abweichungen nach dem Festschreiben“) läuft der Pilot neu.

### 2026-12-28 – Pilot mit Rezept C: Tor frei, alle Wahlen im Inneren des Rasters
Was: Die Vorstufen liefen ein drittes Mal, ab 27.12.2026, 22:59:59 UTC, mit dem Code von
`2a47b07` (Rezept C, unter „Abweichungen nach dem Festschreiben“), auf derselben Maschine mit
drei der vier A100-SXM4-40GB (`python -m dauerfeuer.launch upstream --out ~/df_out_c
--data-root ~/df_out/data --gpus 0,1,2`), in einem neuen Ausgabeordner ohne Ergebnisse von
Rezept B; die Token-Pools der ersten Vorstufen wurden wiederverwendet. Der Pilot von
`configs/pythia410m_core.yaml` brauchte 1 h 48 min und war am 28.12.2026 um 00:49 UTC fertig.
Sein Tor ist frei, ohne Blocker. Gewählt sind (`pilot_choice.json`, am 28.12.2026 auf der
Maschine ausgelesen; `eligible` ist die Zahl der Einstellungen, unter denen gewählt wurde):

| Familie | Lernraten-Faktor | Koeffizient | `eligible` | am Rand |
|---|---|---|---|---|
| Deckel 7 % | 3 | 1 | 9 | nein |
| Budget 7 % | 3 | 1 | 15 | nein |
| LIN | 3 | – | 4 | nein |
| Deckel 5 % | 3 | 1 | 9 | nein |
| Budget 5 % | 3 | 1 | 9 | nein |

Mit Deckel 7 % hält Regel 1 in neun Zellen, Faktor 1, 3 und 10 mit Koeffizient 1, 10 und 100;
bei Faktor 0,3 und bei Koeffizient 0,1 liegen 1,1 bis 3,5 % der Neuronen einer Seite über dem
1,15-Fachen des Deckels. Das Raster ist um Faktor 10 und Koeffizient 0,1 erweitert, und die
Wahl liegt in seinem Inneren. Dort liegen auf dem zurückgehaltenen Strom die Muster-KL bei
0,25, die Output-nmse bei 0,17, der größere der beiden Anteile über dem 1,15-Fachen des Deckels
bei 0,29 % und die mittlere Rate auf beiden Seiten bei 5,0 %. In allen 16 Zellen liegen die
mittleren Raten beider Seiten zwischen 2,8 und 5,8 %: Die Query-Seite verstummt nicht. Mit
Deckel 5 % hält Regel 1 in denselben neun Zellen; an der Wahl liegen 0,34 % der Neuronen über
dem 1,15-Fachen, und die mittlere Rate liegt auf beiden Seiten bei 3,4 %.

Hochrechnung nach Abschnitt 12: 3 Seeds × 1,86574 h = 5,59722 Stunden auf A100-SXM4-40GB,
unter der Schwelle von 48 Stunden. Gekürzt wird nicht.

Endgültige Konfiguration (Abschnitt 2): `configs/pythia410m_core.yaml` bleibt, wie der Pilot
sie hatte, mit den Seeds 0, 1 und 2, den Schaltern der Regel wie am 26.12.2026 übernommen und
ohne Kürzung. `config_sha256`:
`eeab6cee3fe79e4d92dd7f662a06ec28821708cde3eccef35018f7185aa99313` (so in `pilot_choice.json`,
und so berechnet ihn der Code aus der Datei); SHA-256 der Datei in `2a47b07`:
`50a822018a136d08df8d384c18cb40d595ddb39a67eaee5dc78e355c5a78bc3f`.

Wirkung: Das Tor ist frei, und die Kalibrierung mit Rezept C ist bestanden (unter
„Kalibrierung an Qwen3-1.7B“). Die gewählten Werte, die Hochrechnung mit der Entscheidung über
Kürzungen, der Hash der endgültigen Konfiguration und der SHA-256 von `report/calibration.json`
stehen hier und dort, wie der Eintrag „Rezept C“ es vor dem Hauptraster verlangt. Damit gilt
Eriks Freigabe für den Weg ohne Blocker (26.12.2026). Das Hauptraster läuft mit dem Code von
`2a47b07` im selben Ausgabeordner auf GPU 0 bis 2 (`python -m dauerfeuer.launch main-grid --out
~/df_out_c --data-root ~/df_out/data --gpus 0,1,2 --explorative`); die Läufe der Notebooks 06
und 07 folgen auf denselben GPUs, explorativ. Gestartet ist es am 28.12.2026 um 03:42:41 UTC;
Ende und Sicherung stehen unter „Hauptraster“.

## Kalibrierung an Qwen3-1.7B (Abschnitt 10)

### 2026-12-27 – Kalibrierung verfehlt
Was: Der Pilot von `configs/qwen3_calibration.yaml` (Seed 100, 1 220 Schritte, 28 min 32 s)
fand keine Einstellung, bei der der Deckel hält, auch nicht nach der Erweiterung um Faktor 10.
Arm 1 lief deshalb nach Abschnitt 10 mit der nächstbesten Einstellung, Faktor 10 und
Koeffizient 10 (`cap_l10_c10`), mit Seed 0 über 100 M Tokens (`run-all` samt Messung:
47 min 13 s); der Bericht lag
am 27.12.2026 um 01:56 UTC vor. Ergebnis in `report/calibration.json`: verfehlt; nicht erfüllt
sind KA, KN, n80 und die Skala; es fehlt kein Wert.

| Prüfung (Abschnitt 10) | Wert | Bezug | erfüllt |
|---|---|---|---|
| Next-Token-KL (KN) innerhalb Faktor 10 von Tabelle 7 | 0,0700 | 0,0062 | nein, 11,3-mal so hoch |
| Attention-KL (KA) innerhalb Faktor 10 von Tabelle 7 | 3,05 | 0,200 | nein, 15,3-mal so hoch |
| n80 innerhalb Faktor 10 von Tabelle 7 | 28 | 322 | nein, 11,5-mal so klein |
| Cancellation zwischen 1,06 und 7,0 | 1,196 | 1,60 | ja |
| Deckel: dichte Neuronen tragen je Seite höchstens 1 % des Credits | hält | – | ja |
| Skala: KN unter Mittelwert-Ablation, KA unter gleichverteilter Attention | 0,0700 und 3,05 | 0,0522 und 3,19 | nein, KN liegt darüber |

Im Piloten hielt der Deckel nicht (`pilot_cap_held`: false; das wird berichtet und entscheidet
nicht). Nach diesen Werten liegen alle vier mit der Quelle verglichenen Zahlen außerhalb eines
Faktors 3, die Cancellation knapp (Überschuss über 1: 0,196; die Grenze des Faktors 3 liegt
bei 0,60/3 = 0,200). Werte des Piloten je
Einstellung, Zellen wie oben:

```
== qwen3_calibration | naechstbeste: cap_l10_c10 None
cap: KL nmse ueber rate_q,k (*=haelt) | Spalten k = 1 10 1e+02
 lr 0.3 0.6 0.35 0.24 0.054,0.068  0.59 0.36 0.17 0.043,0.07  0.68 0.41 0.18 0.039,0.07
 lr 1   1.3 0.64 0.18 0.026,0.061  2 0.84 0.15 0.024,0.061    1.9 0.77 0.093 0.018,0.062
 lr 3   2.6 0.96 0.048 0.0064,0.057 2.8 1 0.045 0.0062,0.056   2.8 1 0.046 0.0058,0.057
 lr 10  2.8 1 0.015 0.00087,0.045  2.9 1 0.012 0.00077,0.046  2.8 1 0.013 0.00078,0.048
```

Warum: Ausgang der Kalibrierung nach Abschnitt 10.
Wirkung auf die Auswertung: Nach Abschnitt 10 startet das Hauptraster nicht ohne Eriks
Entscheidung. Für die Messkette zählt der letzte Kalibrierungslauf, dessen Bericht vor dem
ersten Trainingsschritt des Hauptrasters vorliegt. Bleibt es dieser, besteht die Prüfung
„Kalibrierung“ nicht (Abschnitt 6, Messkette), und das Urteil ist nach Abschnitt 7, Regel 1,
„nicht entscheidbar“. Startet ein Hauptraster mit diesem Lauf, kommt vorher der SHA-256 von
`report/calibration.json` hierher. Eriks Entscheidung vom 27.12.2026 steht unter
„Entscheidungen nach Abschnitt 13“.

### 2026-12-27 – Kalibrierung mit Rezept B verfehlt, allein an n80
Was: Der Pilot von `configs/qwen3_calibration.yaml` (34 min 37 s) hat ein freies Tor: Sieben
Einstellungen halten den Deckel, alle mit Faktor 3 oder 10, mit mittleren Query-Raten von 0,13
bis 0,95 %. Arm 1 lief mit der gewählten Einstellung (Faktor 3 mit Koeffizient 1, im Inneren des
Rasters; am 28.12.2026 aus `pilot_choice.json` ausgelesen), Seed 0, über 100 M Tokens (`run-all`
samt Messung: 47 min 08 s); der Bericht lag am 27.12.2026 um 18:45 UTC vor. Ergebnis in
`report/calibration.json`: verfehlt; nicht erfüllt ist allein n80; es fehlt kein Wert. SHA-256
der Datei: `448333b868f6f518e0d24a7872590ec9f12e723ad7015c3698478d237c083f33`.

| Prüfung (Abschnitt 10) | Wert | Bezug | erfüllt |
|---|---|---|---|
| Next-Token-KL (KN) innerhalb Faktor 10 von Tabelle 7 | 0,0308 | 0,0062 | ja, 5,0-mal so hoch |
| Attention-KL (KA) innerhalb Faktor 10 von Tabelle 7 | 1,19 | 0,200 | ja, 6,0-mal so hoch |
| n80 innerhalb Faktor 10 von Tabelle 7 | 25 | 322 | nein, 12,9-mal so klein |
| Cancellation zwischen 1,06 und 7,0 | 1,167 | 1,60 | ja |
| Deckel: dichte Neuronen tragen je Seite höchstens 1 % des Credits | hält (0 und 0) | – | ja |
| Skala: KN unter Mittelwert-Ablation, KA unter gleichverteilter Attention | 0,0308 und 1,19 | 0,0522 und 3,19 | ja |

Alle vier mit der Quelle verglichenen Werte liegen außerhalb eines Faktors 3, die Cancellation
mit einem Überschuss über 1 von 0,167 gegen 0,60. Im Piloten hielt der Deckel
(`pilot_cap_held`: true); im Lauf lagen 0 % der Query- und 0,44 % der Key-Neuronen über dem
1,15-Fachen des Deckels.

Die Neuronen auf den 200 Auswertungsdokumenten (`seed0/eval/A1.json` und `A1.npz`, am
27.12.2026 auf der Maschine ausgelesen), neben der Kalibrierung der ersten Vorstufen:

| | Rezept B | erste Vorstufen |
|---|---|---|
| Query-Neuronen, die auf keinem Token feuern | 3 564 von 4 096 | 4 080 von 4 096 |
| Query-Neuronen aktiv je Head und Token | 1,33 | 0,057 |
| mittlere Rate der Query-Neuronen | 0,52 % | 0,022 % |
| Key-Neuronen, die auf keinem Token feuern | 33 von 2 048 | 585 von 2 048 |
| Key-Neuronen aktiv je Head und Token | 12,5 | 9,65 |
| mittlere Rate der Key-Neuronen | 4,88 % | 3,77 % |
| starke Links mit positiver Masse (n80 definiert) | 174 516 von 244 523 | 11 942 von 244 523 |
| n80, Median über diese Links | 25 | 28 |

Mit Rezept B liegt n80 je Art des Links bei 16 (Link auf die eigene Position, 13 790 Links), 22
(vorherige Position, 34 954) und 27 (alle anderen, 125 772), je Head zwischen 13 und 65; die
Quantile 10, 25, 50, 75 und 90 % sind 10, 15, 25, 44 und 70.

Lesart, beschreibend (geht nicht in die Auswertung ein): n80 zählt Paare aus einem Query- und
einem Key-Neuron. Mit im Mittel 1,3 aktiven Query-Neuronen je Head und Token tragen wenige
Query-Neuronen jeden Link. An der Menge der starken Links (Abschnitt 10: 7,5-mal so viele wie in
der Quelle) liegt der Abstand nach diesen Zahlen nicht: Auch abseits der eigenen und der
vorherigen Position liegt der Median bei 27, und kein Head kommt über 65. Ein Überschlag, keine
Messung: In den ersten Vorstufen lebte je Head genau ein Query-Neuron (16 von 4 096, und jeder
Head hat Links mit positiver Masse); n80 lag dort bei 28, also bei etwa 28 Paaren je aktivem
Query-Neuron. Bei ähnlicher Key-Seite verlangen 322 Paare grob ein Dutzend aktive
Query-Neuronen je Link, etwa 5 % der 256 Neuronen eines Heads, also Queries nahe am Deckel.

Warum: Ausgang der Kalibrierung nach Abschnitt 10.
Wirkung auf die Auswertung: Nach Abschnitt 10 startet das Hauptraster nicht ohne Eriks
Entscheidung. Mit diesem Kalibrierungslauf bestünde die Prüfung „Kalibrierung“ nicht, und das
Urteil wäre nach Abschnitt 7, Regel 1, „nicht entscheidbar“. Ein Hauptraster mit Rezept B ist
nicht gestartet. Die Vorstufen laufen mit Rezept C neu (unter „Abweichungen nach dem
Festschreiben“); für ein Hauptraster mit Rezept C zählt dessen eigener Kalibrierungslauf.
„Der letzte Kalibrierungslauf“ (Abschnitt 10) heißt dabei: der letzte im Ausgabeordner des
Hauptrasters, also mit demselben Rezept; so liest es der Code (`dauerfeuer/pins.py`).

### 2026-12-28 – Kalibrierung mit Rezept C bestanden
Was: Der Pilot von `configs/qwen3_calibration.yaml` (36 min 42 s) hat ein freies Tor: 14
Einstellungen halten den Deckel. Gewählt ist Faktor 3 mit Koeffizient 0,1. Das Raster ist um
Faktor 10 und Koeffizient 0,1 erweitert, und die Wahl liegt danach am Rand, beim kleinsten
Koeffizienten; nach Abschnitt 10, Regel 4, bleibt sie, und das steht hier. An der Wahl liegen
im Piloten 0,54 % der Neuronen über dem 1,15-Fachen des Deckels, die mittleren Raten bei 5,2
und 5,3 %. Arm 1 lief mit dieser Einstellung, Seed 0, über 100 M Tokens (`run-all` samt
Messung: 47 min 43 s), mit dem Code von `2a47b07` im Ausgabeordner `~/df_out_c`. Ergebnis in
`report/calibration.json`: bestanden; kein Wert liegt außerhalb eines Faktors 3, es fehlt
keiner. SHA-256 der Datei: `790ffb886465ccaf7ac3aae2913615e37a61583fc3faaf7943577072ba75ea92`;
`config_sha256` der Kalibrierung:
`57fbc5e027468f2285a69a32b7d27a0e3f4b52c3e97e94b83216c606afae18d2`, gleich dem aus der
Konfiguration berechneten. Das ist der letzte Kalibrierungslauf im Ausgabeordner des
Hauptrasters; nach ihm richtet sich Abschnitt 10.

| Prüfung (Abschnitt 10) | Wert | Bezug | erfüllt |
|---|---|---|---|
| Next-Token-KL (KN) innerhalb Faktor 10 von Tabelle 7 | 0,00679 | 0,0062 | ja, 1,09-mal so hoch |
| Attention-KL (KA) innerhalb Faktor 10 von Tabelle 7 | 0,213 | 0,200 | ja, 1,07-mal so hoch |
| n80 innerhalb Faktor 10 von Tabelle 7 | 252 | 322 | ja, 1,28-mal so klein |
| Cancellation zwischen 1,06 und 7,0 | 1,476 | 1,60 | ja |
| Deckel: dichte Neuronen tragen je Seite höchstens 1 % des Credits | hält (0 und 0) | – | ja |
| Skala: KN unter Mittelwert-Ablation, KA unter gleichverteilter Attention | 0,00679 und 0,213 | 0,0522 und 3,19 | ja |

Die Cancellation hat einen Überschuss über 1 von 0,476 gegen 0,60. Im Lauf lagen 1,15 % der
Query- und 0,83 % der Key-Neuronen über dem 1,15-Fachen des Deckels (47 von 4 096 und 17 von
2 048), mehr als im Piloten an derselben Einstellung. Für die Kalibrierung zählt der Deckel wie
in der Quelle über den Credit dichter Neuronen; die Grenze von Regel 1 im Hauptraster
(höchstens 1 % je Seite) hätte dieser Lauf auf der Query-Seite knapp verfehlt.

Die Neuronen auf den 200 Auswertungsdokumenten (`seed0/eval/A1.json` und `A1.npz`, am
28.12.2026 auf der Maschine ausgelesen), neben Rezept B:

| | Rezept C | Rezept B |
|---|---|---|
| Query-Neuronen, die auf keinem Token feuern | 178 von 4 096 | 3 564 von 4 096 |
| Query-Neuronen aktiv je Head und Token | 13,3 | 1,33 |
| mittlere Rate der Query-Neuronen | 5,18 % | 0,52 % |
| Key-Neuronen, die auf keinem Token feuern | 54 von 2 048 | 33 von 2 048 |
| Key-Neuronen aktiv je Head und Token | 13,3 | 12,5 |
| mittlere Rate der Key-Neuronen | 5,20 % | 4,88 % |
| starke Links mit positiver Masse (n80 definiert) | 244 523 von 244 523 | 174 516 von 244 523 |
| n80, Median über diese Links | 252 | 25 |

Mit Rezept C liegt n80 je Art des Links bei 151 (eigene Position, 20 693 Links), 246 (vorherige
Position, 52 711) und 273 (alle anderen, 171 119), je Head zwischen 94 und 588; die Quantile 10,
25, 50, 75 und 90 % sind 80, 146, 252, 426 und 655. Das passt zur Annahme im Eintrag „Rezept
C“, n80 sei mit Rezept B an der fast stummen Query-Seite gescheitert.

## Schicht des Hauptrasters (Abschnitt 11)

Schicht 10, festgelegt vor dem Festschreiben (Abschnitt 11, `docs/charakterisierung.md`).

### 2026-12-27 – Charakterisierung auf der GPU abgebrochen
Was: Der Lauf von `configs/pythia410m_characterize.yaml` in den Vorstufen brach nach 50 s ab:
`layer 13: adapter attention output differs from the library (relative error 6.251e-04,
tolerance 0.0002)`. Die Charakterisierung vergleicht die Attention-Ausgabe unseres Adapters in
jeder Schicht mit der der Bibliothek, der Reihe nach ab Schicht 0; die Schichten 0 bis 12,
darunter Schicht 10, haben auf der GPU bestanden. Pilot, Kalibrierung und Training prüfen beim
Öffnen der Sitzung nur ihre eigene Schicht (`session.run_self_check`, Ergebnis in
`selfcheck.json`). Dort (Schicht 10 im Piloten, Schicht 12 in der Kalibrierung) hat diese
Prüfung bestanden, sonst wären die Läufe abgebrochen, sofern `selfcheck.json` auf dieser
Maschine neu entstand (die Datei hängt nicht am Gerät).
Warum: nicht untersucht. Die Toleranz 2·10⁻⁴ stand schon im ersten Code des Adapters und ist
bisher nur auf der CPU geprüft worden: In der Charakterisierung vom 25.12. lagen alle 24
Schichten bei 2,4·10⁻⁶ bis 1,8·10⁻⁵ (Schicht 13: 3,8·10⁻⁶; `checks/charakterisierung/heads.json`,
`adapter_check`). Dass die Bibliothek die Attention auf der GPU mit einem anderen Kernel
rechnet, ist eine Annahme.
Wirkung auf die Auswertung: keine auf das Urteil. Die Schicht steht fest, und die
Charakterisierung geht nicht ins Urteil ein. Die explorativen Auswertungen nach Head-Klassen
(Abschnitt 9) lesen aber `characterize/heads.json` von `pythia410m_characterize` im selben
Ausgabeordner (`design.characterization`), und der abgebrochene Lauf hat diese Datei nicht
geschrieben. Solange sie dort fehlt, fehlen diese Tabellen, und der Bericht nennt das als
Problem (die Charakterisierung vom 25.12. liegt in `checks/charakterisierung/heads.json`).

### 2026-12-27 – Charakterisierung auch mit MATH-Kernel abgebrochen
Was: In den Vorstufen mit Rezept B brach der Lauf von `configs/pythia410m_characterize.yaml`
nach 15 s wieder in Schicht 13 ab: relative Abweichung 5,966e-04 bei Toleranz 2e-04 (vorher
6,251e-04), diesmal mit der Attention der Bibliothek auf dem MATH-Kernel und float32 nach IEEE
(`characterize.exact_matmul`).
Warum: Die Annahme im Eintrag „Charakterisierung: Attention der Bibliothek auf dem
MATH-Kernel“, der zusammengefasste Kernel sei die Ursache, trifft damit nicht zu. Die Ursache
ist offen.
Wirkung auf die Auswertung: keine auf das Urteil; die Schicht des Hauptrasters (10) stand vor
dem Festschreiben fest. Vollständig ist weiter nur die Charakterisierung auf der CPU vom
25.12.2026.

### 2026-12-27 – Ursache des Abbruchs der Charakterisierung: Rundung in float32

Was: Die Prüfung des nachgebauten Attention-Blocks gegen die Bibliothek
(max |Nachbau − Bibliothek| / Mittel |Bibliothek| unter 2e-4, Tabelle der Prüfungen in
Abschnitt 6) verfehlt die Toleranz auf Pythia-410m mit dem ersten zurückgehaltenen Dokument des
Kern-Pools auch auf der CPU, ab Schicht 13 und in allen tieferen Schichten außer 16 (Schicht 13:
2,9e-4, Schicht 22: 1,2e-2; `checks/adapterpruefung/`). Nachbau und Bibliothek liegen dort in
float32 gleich weit neben der exakten Rechnung in float64, die Bibliothek in Schicht 22 um
2,95e-2. In float64 stimmen beide in allen 24 Schichten bis auf 3e-11 überein. Der Nachbau ist
richtig; was die Prüfung in float32 in den tiefen Schichten misst, ist Rundung, und die hängt vom
Dokument und vom Rechner ab: In der Charakterisierung vom 25.12.2026 (CPU, erstes Dokument des
Pools der Charakterisierung) blieb die Prüfung in allen 24 Schichten unter 1,9e-5. An der
Kennzahl liegt es nicht: Das Verhältnis von Maximum zu Mittel der Ausgabe ist in Schicht 13
kleiner als in den Schichten 0 bis 2.

Änderung: Die Prüfung der Charakterisierung rechnet in float64 (`characterize._check_adapters`).
Eine float64-Kopie des Modells läuft das erste Dokument bis zur Attention der tiefsten Schicht,
und eine float64-Kopie jedes Adapters rechnet nach. Kennzahl und Toleranz bleiben. Die
Statistiken der Charakterisierung rechnen weiter in float32, und das Modell bleibt unverändert;
ein Test prüft beides. Die Selbstprüfung der Sitzung an der Schicht des Experiments bleibt, wie
sie ist (Schicht 10 in float32: 7,2e-5).

Wirkung: Die Charakterisierung kann laufen. Sie ist beschreibend: Die Schicht ist seit dem
25.12.2026 gewählt (Abschnitt 11), und ihre Klassen der Heads und der Stellvertreter für die
Checkpoints dienen den explorativen Auswertungen (Abschnitt 9). Auf das Urteil wirkt sie nicht.
Pilot, Kalibrierung und Hauptraster rechnen mit dem Code von `2a47b07`; die Änderung betrifft nur
die Charakterisierung und ihre Tests. Sie lief am 28.12.2026 nach dem Hauptraster und vor der
Sicherung (11:10 UTC), mit dem Code von `a5e0418` in einem eigenen Arbeitsbaum auf derselben
Maschine. Laut `heads.json` lief sie für Schicht 10 in 51 s. Die Adapter rechnet sie in float64
nach; der größte relative Fehler liegt bei 1,72e-5, unter der Toleranz 2e-4. Die Prüfung ist
bestanden.

## Hauptraster

### 2026-12-28 – Hauptraster gelaufen, Urteil „nicht entscheidbar“
Was: Das Hauptraster startete am 28.12.2026 um 03:42:41 UTC, mit dem Code von `2a47b07` auf
GPU 0 bis 2 der gemieteten Maschine (vier NVIDIA A100-SXM4-40GB). Der Befehl steht im Eintrag
„Pilot mit Rezept C“. Alle 16 Arme liefen in den Seeds 0, 1 und 2.
- Die letzte Ergebnisdatei ist um 07:20:19 UTC geschrieben, nach 3 h 38 min.
- Die explorativen Läufe endeten um 10:24 UTC: Notebook 06 mit den Checkpoints step4000,
  step16000 und step64000, Notebook 07 mit Arm 2 an Qwen3-1.7B.
- Die Hochrechnung nach Abschnitt 12 lag bei 5,6 A100-Stunden. Tatsächlich liefen drei A100
  gleichzeitig 3 h 38 min, also bis zu 10,9 A100-Stunden. Den Unterschied habe ich nicht
  untersucht.

Bericht und Urteil erzeugte `dauerfeuer report` mit `2a47b07` in sauberem Arbeitsbaum, mit dem
`config_sha256` von oben. Das Urteil lautet „nicht entscheidbar“ (`docs/befund.md`).

Gesichert ist der Ausgabeordner `~/df_out_c` ohne Trainings-Checkpoints und Trainings-Tokens,
in `dauerfeuer_20261228T111042Z.tar.gz` (`python -m dauerfeuer.launch archive`, 28.12.2026,
11:10 UTC; 622 Dateien, 5 549 234 109 Bytes, SHA-256
`acb25b863165f2982083722e42975b860015f1a9a8f803fa1c68430bcff0fa34`). Die Sicherung ist am
28.12.2026 auf Eriks Rechner heruntergeladen; Größe und SHA-256 stimmen dort mit diesen
überein.

Warum: Erik hat den Weg ohne Blocker am 26.12.2026 freigegeben, und Tor und Kalibrierung mit
Rezept C sind bestanden (oben).

Wirkung auf die Auswertung: Das Urteil steht in `docs/befund.md`. Der Bericht meldet unter „Was
fehlt“ zwei Auffälligkeiten auf der Key-Seite (K0, Seed 0, und A2dense, Seed 2). Beide sind
Rundungsfehler aus der float32-Speicherung der Credit-Summen; kein Lauf ist dadurch entwertet
(Befund, Abschnitt 2). Der Code der Auswertung bleibt unverändert.

### 2026-12-28 – Explorativ: Dauerfeuer relativ zur Entropie
Was: Codex hat auf Eriks Auftrag die explorative Auswertung „Dauerfeuer relativ zur Entropie“
gebaut, auf dem Branch `codex/dauerfeuer-entropie` mit dem Commit `e33537b`. Die Methode steht
in `docs/entropie.md`. Der Code liest Gewichte, Feuerraten und native Messwerte des
Hauptrasters und trainiert nichts.
- **Vor dem Lauf geprüft:**
  - Ich habe den Code gelesen. Er greift nicht aufs Netz zu, außer für den Modellabruf, und
    löscht nur seine eigene Ausgabe vor einem neuen Lauf.
  - Die dichte Menge bildet er wie das Hauptraster aus der gespeicherten Feuerrate im ersten
    Fenster.
  - Die 22 Tests von Codex laufen im Container grün. Auf der Maschine fehlt pytest, dort liefen
    sie nicht.
  - Seit `2a47b07` hat sich nur die Charakterisierung geändert. Konfiguration und
    `config_sha256` sind dieselben.
- **Lauf:** am 28.12.2026 von 13:43:06 bis 13:44:59 UTC auf GPU 0 derselben Maschine, in einem
  eigenen Arbeitsbaum mit `e33537b`. Der Befehl war
  `python -m dauerfeuer.entropie --out ~/df_out_c --data-root ~/df_out/data`. Laut
  `summary.json` dauerte er 110 s. Die Ausgabe umfasst 6,3 GB unter
  `~/df_out_c/explorativ/entropie/`.
- **Abgleiche im Lauf:**
  - H(t−1) und S stimmen exakt mit den gespeicherten Werten des Hauptrasters überein.
  - Die neu berechnete KA-Lücke weicht je Token höchstens um 1,2e-7 von der gespeicherten ab.
  - Die dichten Mengen sind so groß wie im Befund.
- **Gesichert:** `bericht.md`, `summary.json`, die Masken und die nativen Werte in
  `entropie_klein.tar.gz` (12 865 963 Bytes, SHA-256
  `954bf5868b43ef5642613dd51edada734396e25adde1d81f85ca53af3ded25c2`). Die Datei ist auf Eriks
  Rechner heruntergeladen, ihr SHA-256 dort geprüft.
- **Nicht gesichert:** die Messwerte je Token (`offset*/seed*.npz`). Sie entstehen mit demselben
  Befehl in rund zwei Minuten neu, aus der Sicherung `dauerfeuer_20261228T111042Z.tar.gz`. Laut
  `docs/entropie.md` reicht dafür `--out` auf die entpackte Sicherung; ausprobiert habe ich das
  nicht.
- **Abweichungen:**
  - Codex' Teil 1 belegt u für Eriks frühere Screens als Mittel der Perzentilränge von H, des
    negativen Abstands der zwei größten Logits und der NLL. Der Code nimmt stattdessen
    u = (z(H(t−1)) + z(S(t)))/2, ohne den Logit-Abstand; `docs/entropie.md` nennt das eine
    Annahme. Was mit u gerechnet ist, nähert Eriks States also nur an.
  - Zwei Kontrollen hat Codex über den Auftrag hinaus ergänzt: einen Doppelpunkt vor dem
    Schriftwechsel und den Vergleich bei gleicher Zahl aktiver Neuronen. Die Fundstellen in
    anderen Repos, auf die er sich dabei stützt (`docs/entropie.md`), habe ich nicht
    nachgeprüft.
  - Der Branch ist ohne Änderung in `claude/cool-thompson-krzd5p` übernommen, als Vorlauf ohne
    Merge-Commit.

Warum: Erik wollte die Auswertung am 27.12.2026, Teil 2 nach dem Hauptraster. Am 28.12.2026 hat
er Codex' Startauftrag weitergereicht.

Wirkung auf die Auswertung: keine. Das Urteil bleibt „nicht entscheidbar“. Das Ergebnis steht als
explorativ im Befund, Abschnitt 5.

### 2026-12-28 – Explorativ: semantische Probe zum ungeklärten Rest
Was: Erik bat, den Teil der KA-Lücke, den Surprisal und Entropie nicht erklären, über die
Bedeutung des Textes zu prüfen. Als Material nannte er eine Auswahl aus anderer Arbeit. Deren
Neuronen stammen aus einem anderen Modell und lassen sich nicht auf die Q/K-Neuronen hier
abbilden; übertragbar sind nur Themen und Texte. Dafür habe ich `dauerfeuer/semantik.py` mit Tests
gebaut. Es liest die Ergebnisse der Entropie-Auswertung und rechnet kein Modell.
- **Vorgehen:**
  - Sieben Kategorien standen vorab fest. Der erste Lauf auf Fenster 0 hatte den Commit
    `5bdbae0`.
  - Nach dem Lesen des Glücksrads kamen zwei Kategorien hinzu, geprüft an Fenster 1024 (Commit
    `eff2e51`).
  - Zuletzt kamen zwei Modellvarianten dazu, die den Rest nach vorab festgelegten und neuen
    Kategorien trennen (Commit `1606fa6`). Mit diesem Stand sind beide Fenster zuletzt gerechnet.
    Die Ziehungen sind dieselben, also enthält diese Ausgabe auch die Zahlen der früheren Läufe.
  - In einer zweiten Runde kamen auf Eriks Anregung vier Buchstaben-Kategorien und eine
    Buchstabentafel dazu, vor ihrem ersten Ergebnis festgelegt (Commit `22a3989`). Die Modelle
    der ersten Runde blieben unverändert.
- **Lauf:** am 28.12.2026 zwischen 14:17 und 14:39 UTC auf der CPU derselben Maschine, je Fenster
  wenige Sekunden. Der Befehl war
  `python -m dauerfeuer.semantik --out ~/df_out_c --data-root ~/df_out/data --offset 0`, dann
  derselbe mit `--offset 1024`. Die Ausgabe liegt unter `~/df_out_c/explorativ/semantik/`.
- **Abgleiche:** Ohne Kategorien gibt die Zerlegung die Werte der Entropie-Auswertung genau wieder
  (über alle Heads 0,0166 / 0,0164 / 0,0152, Rest 0,0041 / 0,0046 / 0,0045). Ein Test prüft
  dasselbe an Kunstdaten.
- **Gesichert:** `semantik.tar.gz` mit beiden Runden (77 677 Bytes, SHA-256
  `5fa21efd7393498a8a65e5c5a21e5f6f30feff2b4521822cc35a536afaddd468`). Die Datei ist auf Eriks
  Rechner heruntergeladen, ihr SHA-256 dort geprüft. Sie ersetzt dort die Fassung nach der
  ersten Runde.
- **Abweichungen:**
  - Zwei Kategorien kamen erst nach dem Lesen der Ergebnisse hinzu. Geprüft sind sie an anderem
    Text, aber an denselben Dokumenten.
  - Die Wortlisten, die Schwellen der Buchstaben-Kategorien und die Schwelle für
    Themen-Dokumente (drei Treffer im Fenster) sind Annahmen.
  - Die Lesart des Glücksrads ist meine.

Warum: Erik wollte am 28.12.2026, dass der ungeklärte Rest über die Semantik geprüft wird.

Wirkung auf die Auswertung: keine. Das Urteil bleibt „nicht entscheidbar“. Das Ergebnis steht als
explorativ im Befund, Abschnitt 5.

### 2026-12-28 – Explorativ: Basen- und Aminosäurefolgen
Was: Erik regte an, Buchstabenfolgen wie genetischen Code zu prüfen. Weil die Testdokumente keine
enthalten, hat Codex `dauerfeuer/sequenzen*.py` gebaut: Branch `codex/dauerfeuer-sequenzen`,
Commit `281fa3b` auf der Basis `2f16f18`. Die Methode steht in `docs/sequenzen.md`.
- **Vor dem Lauf geprüft:**
  - Ich habe den Code gelesen. Er schreibt nur unter `explorativ/sequenzen/`. Geladen werden nur
    das Modell und die beiden Pile-Dateien, deren SHA-256 er gegen das Manifest prüft.
  - Die Gewichte prüft er per SHA-256 gegen die Entropie-Auswertung.
  - 38 Tests laufen im Container grün.
  - Präregistrierung, Befund und Nachtrag sind unverändert.
  - Übernommen ist der Branch per Fast-Forward.
- **Lauf:** am 28.12.2026 von 15:14:28 bis 15:16:24 UTC auf GPU 0 derselben Maschine, im
  Arbeitsbaum mit `281fa3b`. Der Befehl war
  `python -m dauerfeuer.sequenzen --out ~/df_out_c --data-root ~/df_out/data`.
- **Abgleich im Lauf:** Auf drei Testdokumenten weichen native Werte, KA-Lücke und dichte
  Zählungen um 0 von der Entropie-Auswertung ab.
- **Gesichert:** `sequenzen.tar.gz` (20 149 Bytes, SHA-256
  `dea69e053776f895bb0a77b98a8427d5daf10660ac3b157810407850f83ceb17`). Die Datei ist auf Eriks
  Rechner heruntergeladen, ihr SHA-256 dort geprüft.
- **Abweichungen:**
  - 12 der 94 Dokumente mit Aminosäurefolgen stammen aus dem Bereich der Validierungsdatei, auf
    dem die Arme trainiert wurden. Der Bericht kennzeichnet sie; gerechnet ist ohne Ausschluss.
  - Die Fenster liegen um die erste Folge im Dokument, nicht am Dokumentanfang wie in der
    Entropie-Auswertung.
  - Die Schwellen der Folgen sind wie in der semantischen Probe Annahmen.

Warum: Erik wollte am 28.12.2026 wissen, ob Buchstabenfolgen wie genetischer Code eine Rolle
spielen. Die Testdokumente enthalten keine solchen Folgen.

Wirkung auf die Auswertung: keine. Das Urteil bleibt „nicht entscheidbar“. Das Ergebnis steht als
explorativ im Befund, Abschnitt 5.

## Entscheidungen nach Abschnitt 13

### 2026-12-26 – Alle Vorgaben übernommen, Hauptraster vorab freigegeben
Was: Erik übernimmt jede Vorgabe von Abschnitt 13: drei Seeds (0, 1, 2); Seed-Kriterium nach
dem Wortlaut des Auftrags plus Vorzeichen und gepaartem t-Test; eine belegte Lücke unter
10 % ist ein Nein; ist die Spezifität nicht prüfbar, ist E4 nicht erfüllt; F zwischen Block
und Pfad ist ein Vorbehalt; Kürzungen über 48 Stunden Hochrechnung auf der GPU des Hauptrasters
(auf einer A100 also über 48 A100-Stunden; der Wortlaut ist am 26.12. vor dem Festschreiben an
Abschnitt 12 angeglichen, auf A100 ändert das nichts); die Sperre „L_m < 0
belegt“ wie in Abschnitt 5; Zentrierung an; die Budget-Hinge hält das Budget von beiden
Seiten. Er gibt das Hauptraster vorab frei.
Warum: Eriks Nachricht in der Arbeitssitzung am 26.12.2026, vor dem Festschreiben.
Wirkung auf die Auswertung: keine; die Konfiguration bleibt bei den Vorgaben. Die Freigabe
gilt für den Weg ohne Blocker. Meldet das Tor des Piloten einen Blocker (Abschnitt 10,
Regeln 5 und 6) oder ist die Kalibrierung verfehlt oder steht sie aus, startet das
Hauptraster erst nach Eriks Entscheidung über diesen Blocker (Notebooks 04 und 08:
`PILOT_BLOCKER_AKZEPTIERT`, `KALIBRIERUNG_AKZEPTIERT`; Launcher `python -m dauerfeuer.launch
main-grid`: `--accept-pilot-blockers`, `--accept-calibration`). Dass er die Präregistrierung
gelesen hat, bestätigt er in den Notebooks 04 und 08 (`PRAEREGISTRIERUNG_GELESEN`); mit dem
Launcher dadurch, dass er `main-grid` selbst startet.

### 2026-12-27 – Rezept ändern, Vorstufen wiederholen
Was: Erik entscheidet über die Blocker der Vorstufen (Pilot und Kalibrierung, Einträge oben):
Das Rezept wird geändert, Pilot und Kalibrierung laufen damit neu, danach das Hauptraster,
wenn kein Blocker bleibt. Seine Worte: „Ich will jetzt einfach nur die Lösung, die mindestens
den ganzen Computer, der da reingesteckt ist, bestmöglich erhält. Ja, also alles macht, alle
Anpassungen macht, alle Neukalibrierungen etc. etc. mal macht, die funktionieren.“
Warum: Abschnitt 10, Regel 5: Hält der Deckel bei keiner Einstellung, startet das Hauptraster
nicht ohne Eriks Entscheidung, und eine Freigabe lohnt nur mit einer Änderung des Rezepts, die
als Abweichung im Nachtrag steht.
Wirkung auf die Auswertung: Die Änderung steht unter „Abweichungen nach dem Festschreiben“.
Für das Hauptraster zählen der neue Pilot und die letzte Kalibrierung, deren Bericht vor seinem
ersten Trainingsschritt vorliegt (Abschnitt 10); der SHA-256 ihres `report/calibration.json`
kommt vorher hierher. Die Vorabfreigabe vom 26.12. gilt weiter nur für den Weg ohne Blocker.

## Abweichungen nach dem Festschreiben

### 2026-12-27 – Rezept B: Der Deckel wirkt nur über die Schwellen
Was: Drei neue Einstellungen in `train` (`dauerfeuer/config.py`), gesetzt in jeder
Konfiguration, die trainiert (`pythia410m_core`, `qwen3_calibration`, `qwen3_arm2`,
`pythia410m_checkpoints`, `smoke_pythia70m`):
- `hinge_carrier: threshold`: Der Straight-Through-Gradient der Feuerraten-Hinges (Deckel und
  Budget) erreicht auf beiden Seiten nur die Schwelle. Bisher erreichte er auf der Query-Seite,
  der Seite ohne Pinning, über das Batch-Mittel der Voraktivierung auch die Encoder-Zeilen
  (`docs/entscheidungen.md`, Zeile „Straight-Through-Ersatzgradient“). Auf der Key-Seite
  trug schon bisher die Schwelle allein.
- `lr_threshold: 1.0e-2`: Die Schwellen aller ReLU-Arme, Deckel- wie Budget-Arme, lernen in
  einer eigenen Gruppe mit dem Zehnfachen der Basis-Lernrate, mal dem Lernraten-Faktor des
  Piloten. Verstärkungen, statischer Bias und LIN lernen weiter mit `lr` (`lr_vec` bleibt
  null). **[Annahme]**
- `cap_margin: 1.15`: Die Deckel-Hinge zielt auf 7 % / 1,15 ≈ 6,09 % statt auf 7 % (bei den
  Armen mit Deckel 5 % auf 4,35 %). **[Annahme]** Geprüft wird weiter am Deckel selbst:
  Regel 1 (höchstens 1 % der Neuronen je Seite über 1,15 × 7 % = 8,05 %, kein dichtes
  Neuron), die Kalibrierung und jede Messung bleiben, wie sie sind. Die Budget-Arme nehmen ihr
  Budget wie bisher von den gemessenen Raten ihres Deckel-Arms. An ihnen ändern sich Träger und
  Lernrate der Schwellen, nicht das Ziel ihrer Hinge.
- Unverändert bleibt die Initialisierung: Die Schwellen starten so, dass die Neuronen auf den
  Kalibrierungseingaben mit der Rate ihres Deckels feuern (7 %, Schwelle am 93. Perzentil; 5 %
  in den Armen mit Deckel 5 %). Die Deckel-Hinge zieht sie vom ersten Schritt an auf ihr Ziel.
  Bei normalverteilten Voraktivierungen mit Streuung 1 verschiebt das die Schwellen um etwa
  0,07, bei Lernrate 1e-2 ein kleiner Teil des Aufwärmens. Das ist eine Schätzung, nicht
  gemessen.

Pilotraster, Koeffizienten, Pilot-Regeln, Arme und Entscheidungsregel bleiben. Ohne die drei
Zeilen rechnet der Code wie vorher; das Trainingsformat (`TRAINER_FORMAT`) bleibt deshalb,
die geänderte Konfiguration ändert ohnehin die Kennung jedes Laufs (`config_sha256`).
Warum: In den Vorstufen hielt der Deckel in keiner Zelle des Piloten, weder an Pythia-410m
noch an Qwen3-1.7B (Einträge oben): Ab Lernraten-Faktor 3 verstummten bei Koeffizient 1 bis 100
die Query-Neuronen, darunter lagen zu viele Neuronen über dem 1,15-Fachen des Deckels. Jede Änderung greift eine
Ursache an:
- Träger: Das Verstummen trat auf der Query-Seite auf, der einzigen Seite, auf der die Hinge
  die Encoder-Zeilen bewegt. AdamW bewegt dort jedes Gewicht um etwa die Lernrate und den
  Versatz über das Mittel der Eingabe damit um ein Vielfaches davon (`docs/entscheidungen.md`,
  Zeile „Eingabe der Query-Neuronen“). Dass das die Ursache ist, ist eine Annahme. Die
  Zentrierung bleibt. Das Risiko der ersten Fassung (Schwelle allein, damals ohne Zentrierung:
  die Gewichte bauen den Versatz wieder auf, Sondierung 1) prüften die Sondierungen 5 bis 7
  (`checks/sondierung_deckel/README.md`, Läufe 5 bis 7); das Ergebnis steht unten unter
  „Prüfung vor dem Einsatz“.
- Lernrate der Schwellen: Mit Lernrate 1e-3 kann eine Schwelle in den 1 220 Schritten des
  Piloten nur um etwa 1 wandern; die Voraktivierungen streuen beim Start mit etwa 1
  (`checks/sondierung_deckel/README.md`, Lauf 3). In Sondierung 3 verstummte A1 mit zehnfacher
  Lernrate der Schwellen nicht (mittlere Query-Rate 3,7 %, 99. Perzentil 7 %, auf 6
  zurückgehaltenen Sequenzen gemessen). Damals galt das Zehnfache über `lr_vec` für Schwellen,
  Verstärkungen und statischen Bias zusammen, und der Träger lief noch über die Voraktivierung.
- Abstand: Auch die Key-Seite, auf der die Schwelle schon allein trug, hielt Regel 1 nicht,
  selbst bei Faktor 10 (Lernrate der Schwellen 1e-2): Über dem 1,15-Fachen lagen dort bei
  Koeffizient 1 bis 100 an Pythia-410m 1,4 bis 2,6 % der Key-Neuronen, an Qwen3-1.7B 1,2 bis
  1,5 %. Der Deckel 5 % hielt an
  Pythia-410m bei Faktor 10 mit Koeffizient 10 und 100 (höchstens 0,78 % je Seite). Eine
  quadratische Hinge lässt ein Neuron, das das Trainingsziel nach oben zieht, im Gleichgewicht
  über ihrem Ziel stehen, und die Rate auf einem Batch von 16 Sequenzen streut um die Rate auf
  dem zurückgehaltenen Strom. Der Abstand legt das Ziel so weit unter den Deckel, wie Regel 1
  über ihm duldet.

Wirkung auf die Auswertung: Abschnitt 2 der Präregistrierung beschreibt den Deckel als Hinge
auf 7 % mit Straight-Through über die Voraktivierung; ab jetzt zielt die Hinge auf 6,09 %, und
ihr Gradient erreicht nur die Schwellen. Was gemessen und geprüft wird, ändert sich nicht. Die
mittlere Rate der Deckel-Arme wird niedriger liegen als 7 % und mit ihr die Budgets der
Budget-Arme; die Parität der Arme (Regel 2) misst weiter gegen diese Budgets. Die Kalibrierung
vergleicht mit Tabelle 7 der Quelle, die mit ihrem eigenen Rezept trainiert hat; Abweichungen
dort können auch am geänderten Rezept liegen. Die Vorstufen laufen neu in einem leeren
Ausgabeordner: In einem Ordner mit Ergebnissen der alten Konfiguration verweigert
`session.record_config` jeden Lauf, auch die unveränderte Charakterisierung, weil die neuen
Einstellungen mit ihren Standardwerten in jede gespeicherte Konfiguration eingehen.

Prüfung vor dem Einsatz: Die Sondierungen 5 bis 7 (CPU, Pythia-410m, Schicht 10, A1 mit
Koeffizient 10, 1 220 Schritte zu 2 Sequenzen auf 256 Trainingssequenzen, Seed 0;
`checks/sondierung_deckel/README.md`) stellten Rezept B gegen Rezept B′, das ist B mit dem alten
Träger über die Voraktivierung auf der Query-Seite. Vor dem Lauf festgelegt war: Hält Regel 1 bei
Faktor 1 in beiden Rezepten, geht das mit dem kleineren Treue-Fehler auf dem zurückgehaltenen
Strom auf die GPU. Die Läufe 5 und 6 beendete der Speicher des Containers in der Schlussmessung,
Lauf 7 wiederholte Faktor 1 beider Rezepte. Auf dem ganzen zurückgehaltenen Strom hält Regel 1
in beiden: Über 8,05 % lagen mit B 0,88 % der Query- und 0,39 % der Key-Neuronen, mit B′ 0,00
und 0,20 %, dichte Neuronen gab es keine. B hat den kleineren Treue-Fehler, 1,191 gegen 1,430.
Rezept B bleibt deshalb, wie oben beschrieben.

Dabei ist mit B die Query-Seite verstummt: mittlere Rate 2,3 %, 32,9 % der Query-Neuronen unter
1 %; mit B′ waren es 3,3 % und 1,7 %. Nach den Kriterien hat das keine Folge. Für die Deutung ist
es ein Risiko, weil stille Query-Neuronen im Deckel-Arm die Budgets der Budget-Arme senken. Ob die
Query-Seite auch im Piloten auf der GPU verstummt, mit 16 Sequenzen je Schritt und frischen Daten,
zeigt erst dieser. Die Zahlen lege ich Erik vor dem Hauptraster vor.

### 2026-12-27 – Charakterisierung: Attention der Bibliothek auf dem MATH-Kernel
Was: In der Charakterisierung rechnet die Bibliothek ihre Attention
(`scaled_dot_product_attention`) jetzt auf dem MATH-Kernel, dem schlichten Produkt mit Softmax
(`characterize.exact_matmul`). Toleranz und Arithmetik des Adapters bleiben.
Warum: Der Abbruch auf der GPU in Schicht 13 (Eintrag oben). Auf der GPU wählt die Bibliothek
bei float32 sonst einen zusammengefassten Kernel, der in anderer Reihenfolge rechnet; das ist
weiter eine Annahme. Auf der CPU geprüft ist nur, dass innerhalb der Messung allein der
MATH-Kernel erlaubt ist (`tests/test_characterize.py`); ob Schicht 13 auf der GPU damit
besteht, zeigt erst der nächste Lauf. Die Selbstprüfung beim Öffnen einer Sitzung, die nur die
eigene Schicht prüft, läuft ohne diese Einstellung; sie hat auf der GPU in den Vorstufen
bestanden (Schicht 10 und 12).
Wirkung auf die Auswertung: keine auf das Urteil. Besteht der Lauf, schreibt er
`characterize/heads.json`, und die Tabellen nach Head-Klasse (Abschnitt 9) entstehen.

### 2026-12-27 – Rezept C: Pinning auch auf der Query-Seite
Was: Jeder ReLU-Arm standardisiert jetzt auch seine Query-Voraktivierungen je Neuron, wie das
K-Pinning es für die Keys tut (`q_pin: true` in jeder Konfiguration, die trainiert:
`pythia410m_core`, `qwen3_calibration`, `qwen3_arm2`, `pythia410m_checkpoints`,
`smoke_pythia70m`; in `pythia410m_characterize` ebenso, damit sein A1 dem des Hauptrasters
gleicht, er trainiert keinen Arm). Im Training rechnet eine gepinnte Seite
pre = (W x − μ) / √(σ² + ε) + b mit Mittel und Streuung des Batches über die Positionen ab 1, in
Auswertung und Export mit deren gleitendem Mittel (Momentum 0,05), das in W und b eingerechnet
wird. Die exportierten Neuronen haben also weiter die Form z = ReLU(W x + b) der Quelle; was sich
ändert, ist allein das Training. Eine gepinnte Seite liest x ohne den festen Mittelpunkt c; die
Zentrierung (`docs/entscheidungen.md`, Zeile „Eingabe der Query-Neuronen“) gilt damit nur noch
für LIN, das ohne ReLU kein Pinning hat. Auf einer gepinnten Seite erreicht der
Straight-Through-Gradient der Hinges nur die Schwelle, wie bisher bei den Keys. Rezept B
(Träger, Lernrate der Schwellen, Abstand) bleibt, ebenso Pilotraster, Koeffizienten,
Pilot-Regeln, Arme, Initialisierung (Schwelle beim Start am 93. Perzentil der Voraktivierungen,
5 % in den Armen mit Deckel 5 %) und Entscheidungsregel. Die Quelle pinnt nur die Keys; das ist
eine Abweichung von ihrem Rezept. Die geänderte Konfiguration ändert die Kennung jedes Laufs
(`config_sha256`); die Vorstufen laufen deshalb in einem neuen Ausgabeordner.
Warum: Die Kalibrierung mit Rezept B ist verfehlt (Eintrag unter „Kalibrierung“): n80 25 gegen
322, und von den 4 096 Query-Neuronen feuerten 3 564 auf keinem Token der Auswertung, von den
2 048 Key-Neuronen 33. Die Key-Seite ist gepinnt, die Query-Seite nicht; Hinge, Träger, Lernrate
der Schwellen, Abstand und Koeffizient sind für beide Seiten gleich. Ohne Pinning hängt die Rate
eines Query-Neurons an Skala und Versatz von W (x − c) je Neuron, und die verändert das Training
(AdamW läuft ohne Weight Decay; die Rückprojektion hält nur die Frobenius-Norm der
Encoder-Matrix je Head fest, nicht die je Neuron). Ein Neuron, das nicht mehr feuert, bekommt aus
dem Trainingsziel keinen Gradienten und bleibt still. Mit Pinning hängt die Rate nicht mehr an
Skala und Versatz von W x, sondern an der Schwelle und an der Form der standardisierten
Verteilung. Dass das die Ursache ist, ist eine Annahme. Beobachtet ist im Piloten mit Rezept B: Die mittlere Query-Rate hing kaum am
Koeffizienten der Hinge (bei Faktor 1 an Pythia-410m 2,8 bis 3,0 % bei Koeffizient 1 bis 1 000),
stark am Lernraten-Faktor (6 %, 3 % und 1,2 bis 1,5 % bei Faktor 0,3, 1 und 3). Rezept C fällt
unter Eriks Entscheidung vom 27.12.2026 (unter „Entscheidungen nach Abschnitt 13“: alle
Anpassungen und Neukalibrierungen, die funktionieren).
Wirkung auf die Auswertung: Abschnitt 2 der Präregistrierung beschreibt die Queries ohne
Pinning; ab jetzt sind beide Seiten jedes ReLU-Arms gepinnt, für alle Arme gleich, LIN
ausgenommen. Was gemessen und geprüft wird, ändert sich nicht. Vorab festgelegt, vor jedem Lauf
mit Rezept C auf der GPU (Sondierung 8 auf der CPU lief schon, bevor diese Regel stand; sie
entscheidet nichts):
- Rezept C ersetzt Rezept B für Pilot, Kalibrierung und Hauptraster. Es wird nicht nach
  Ergebnissen gegen B ausgewählt; der Grund für den Wechsel ist die verfehlte Kalibrierung mit
  B und ihre benannte Ursache.
- Ist das Tor des Piloten mit Rezept C frei und die Kalibrierung mit Rezept C bestanden, gilt
  Eriks Freigabe für den Weg ohne Blocker (26.12.2026): Das Hauptraster mit Rezept C startet,
  wenn hier die gewählten Werte des Piloten, die Hochrechnung nach Abschnitt 12 mit der
  Entscheidung über Kürzungen, der Hash der endgültigen Konfiguration (Abschnitt 2) und der
  SHA-256 von `report/calibration.json` stehen.
- Bleibt ein Blocker, entscheidet Erik. Ein Hauptraster mit Rezept B startet nur, wenn er es
  ausdrücklich will; sein Urteil wäre nach Abschnitt 7, Regel 1, „nicht entscheidbar“.

Der Code prüft bei Quellen aus einem anderen Experiment (`pilot.source`, `budget_from`
„Experiment:Arm“) nicht, ob sie mit demselben Rezept trainiert sind. Alle Läufe mit Rezept C
laufen deshalb in einem Ausgabeordner ohne Ergebnisse von Rezept B.

Prüfung vor dem Einsatz: Sondierung 8 (CPU, Pythia-410m, Schicht 10, A1 mit Faktor 1 und
Koeffizient 10, 1 220 Schritte zu 2 Sequenzen auf 256 Trainingssequenzen, Seed 0; dieselben
Daten, Batches und Messungen wie Lauf 7 mit Rezept B, `checks/sondierung_deckel/README.md`)
lief am 27.12.2026 bis 23:07 UTC. Sie entscheidet nichts; der Pilot auf der GPU entscheidet nach
Abschnitt 10. Ergebnis auf dem ganzen zurückgehaltenen Strom (262 144 Tokens): Regel 1 hält (Query
über dem 1,15-Fachen des Deckels 0,00 %, Key 0,15 %, kein dichtes Neuron). Die mittlere
Query-Rate liegt bei 3,99 %, und kein Query-Neuron feuert auf weniger als 1 % der Tokens (mit
Rezept B in Lauf 7: 2,32 % und 32,9 %). Der Treue-Fehler liegt bei 0,954 gegen 1,191 mit B.

## Erwartungen vor den explorativen Läufen (29.12.2026)

Vor dem GPU-Lauf für Nullpunkt, Läsion und Skalierung (Code-Stand `bc1997b`) hält Claude hier
eigene Erwartungen fest. Maßgeblich bleiben die Vorhersagen V1–V7 mit ihren Regeln in den
Laufbüchern `ledger.jsonl`. Diese Liste ändert kein Urteil, sie zeigt nur, ob die Erwartung vor
dem Lauf stimmte.

Die Annahme dahinter: Der dichte Block wirkt je Token wie ein Schalter. Null ist für die Tokens
richtig, bei denen er aus ist. Der Mittelwert ist für jedes Token falsch, und alle parken ein
wenig auf der Senke. Tokens, die scharf auf einen Inhalts-Key blicken, verlieren dort Masse. Dort
liegt der Mehrschaden, nicht auf der Senke. Bei KN ist der Schaden klein und fast quadratisch,
deshalb ist dort der Mittelwert der beste Nullpunkt.

| | Festgeschrieben | Erwartung |
|---|---|---|
| V1 | Minimum über λ zwischen 0 und 1 | KA: bei 0 oder 0,25, höchstens 0,05 unter Null. KN: bei 0,75 oder 1. |
| V2 | Bester Nullpunkt schlägt bei KA Null und Mittelwert | Ja, aber knapp: KA 3,2 bis 3,6 statt 3,73, weit über 0,57 (Mittelwert plus Rang 8). Der Schaden hängt von der Eingabe ab und ist kein Nullpunktproblem. |
| V3 | Mehrschaden aus Unterzuweisung und den obersten 1 %; im Median kein Nachteil | Unterzuweisung auf Inhalts-Keys: ja. Die obersten 1 % tragen weniger als die Hälfte. Auch im Median ist der Mittelwert schlechter. |
| V4 | Am stärksten in positionellen Heads; bei KN kein Schwanz | Am stärksten in inhaltlichen Heads. Bei KN kein Schwanz: ja. |
| V5 | Mehr als die Hälfte auf Key 0 | Widerlegt, Anteil unter 30 %. Auf Key 0 ist der Mittelwert eher besser als Null. |
| V6 | Drei selektive KN-Schäden nach Nullsetzen | Insgesamt offen, weil mindestens ein Teil zu wenig Daten hat. Am ehesten trägt „Umkodieren vor Kopieren“. |
| V7 | ξ ∝ N^α mit α > 0; die Kurven fallen zusammen | α > 0: ja. Zusammenfallen: nein. Senke und ξ flachen ab 410M ab. Den Sprung von 70M zu 160M erklärt eher die Tiefe (Schicht 2 von 6) als die Größe. |

Nach dem Lauf trägt Claude hier ein, welche Erwartungen stimmten.

**Korrektur nach dem Semantik-Booster (29.12.2026, vor dem Lauf).** Eine CPU-Messung am nativen
Modell widerlegt die Annahme oben (Schicht 10, 7 936 Query-Tokens je Head aus Lizenztexten, einer
README und Python-Code). Das Parken auf Position 0 ist kein Schalter. In 72 bis 75 % der Fälle
liegt das Gewicht zwischen 0,1 und 0,5, nur in 5 bis 15 % unter 0,1 und in 2 bis 10 % über 0,9. Es
hängt kaum von der Art des Tokens ab: Funktionswörter parken in inhaltlichen Heads mit 0,52,
alle anderen Arten mit 0,41 bis 0,45. Ein Teilgewicht auf der Senke ist also schon der native
Zustand. Damit fehlt die Begründung für die Erwartungen bei V5 und beim Median in V3. Beide sind
jetzt offen, ohne Richtung. V4 behält eine schwache Stütze: Inhaltliche Heads parken am meisten.
Wenn sie nicht parken, blicken sie am schärfsten auf einen Inhalts-Key (größtes Gewicht 0,47 gegen
0,37 und 0,27). Die übrigen Erwartungen bleiben.
