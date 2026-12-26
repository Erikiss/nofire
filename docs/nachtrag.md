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

Noch nicht gelaufen. Hier stehen nach dem Piloten: Lernraten-Faktor und Koeffizient für die
Arme mit Pro-Neuron-Deckel, für die Budget-Arme und der Lernraten-Faktor für LIN; ob eine Wahl
am Rand des Rasters lag und erweitert wurde; der Stand des Pilot-Tors (Regeln 5 und 6).

## Kalibrierung an Qwen3-1.7B (Abschnitt 10)

Noch nicht gelaufen. Hier stehen nach dem Lauf: die gewählte Einstellung, die vier Zahlen
gegen Tabelle 7 der Quelle, ob die Kalibrierung bestanden ist und jeder weitere
Kalibrierungslauf mit Einstellungen und Ergebnis.

## Schicht des Hauptrasters (Abschnitt 11)

Noch nicht festgelegt. Hier steht die nach der Regel gewählte Schicht mit der Tabelle der
Charakterisierung, sofern sie nicht schon vor dem Festschreiben in der Präregistrierung steht.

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
