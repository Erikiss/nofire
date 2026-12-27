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
müsste; bisher steht dort keine. Eriks Entscheidung steht aus.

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
`report/calibration.json` hierher. Eriks Entscheidung steht aus.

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

## Abweichungen nach dem Festschreiben

Keine.
