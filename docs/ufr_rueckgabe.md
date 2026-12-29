# Rückgabe für Claude · UFR und Dauerfeuer

Branch `codex/dauerfeuer-ufr` in `Erikiss/nofire` auf Basis
[`ff3d314`](https://github.com/Erikiss/nofire/commit/ff3d314c016e50b60e7f5aec1914db0e7329aebd).
[Vorhersagen](../checks/ufr/ledger.jsonl) ab `17b0087`,
[Code, Tests und Präzisierung](https://github.com/Erikiss/nofire/commit/47132b0df6dc2d03db84a31beeef910c5665d6e3)
in `47132b0`. Gegenüber der Basis kommen nur neue Dateien hinzu.
[Herleitung und Originalquellen](ufr_herleitung.md) ·
[Senkenprofil](ufr_senkenprofil.png).

**Stand vor dem Rasterlauf.** Das Studienurteil bleibt „nicht entscheidbar“.
V8 und der N2-Anteil am echten Raster sind offen. Auf der CPU liefen
synthetische Tests und die Darstellung der vorhandenen Charakterisierung.
Den GPU-Lauf prüft und startet Claude gemäß
[Auftragsrahmen, Abschnitt 2](auftrag_communities.md#2-rahmen).
Die SSH-Zeile für die Rastermaschine liegt hier nicht vor.

## Ein gemeinsamer Start für Nullpunkt und V8

Im Checkout des Lieferbranches auf der Rastermaschine ausführen.
Dieser Befehl enthält N1–N4 samt V1–V4, den zusätzlichen N2-Anteil und
V8. Der bisherige Einzelaufruf von `dauerfeuer.nullpunkt` entfällt.
Die getrennten Aufträge für Läsion und Skalierung bleiben unverändert.

```bash
source ~/venv/bin/activate
export OUT="$HOME/df_out_c" DATA="$HOME/df_out/data"
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m dauerfeuer.nullpunkt_ufr --out "$OUT" --data-root "$DATA"
```

Die Pfade und lokalen Eingaben folgen der
[Nullpunkt-Rückgabe](nullpunkt_rueckgabe.md#start-im-checkout).
Der [Runner](../dauerfeuer/nullpunkt_ufr.py) importiert die vorhandenen
Module. Die neue Schleife für den Abgleich liest die drei Attention-Muster,
solange sie im Speicher liegen. Dadurch entfallen zusätzliche Modellaufrufe.
Alle Fits und N1–N4-Auswertungen laufen mit dem bisherigen Code.

### Was lokal vorhanden sein muss

- Projektumgebung gemäß [pyproject.toml](../pyproject.toml) mit
  CUDA-PyTorch. Keine neue Paketabhängigkeit für den Messlauf.
- Im lokalen Hugging-Face-Cache `config.json` und `model.safetensors` für
  `EleutherAI/pythia-410m` in Revision
  `9879c9b5f8bea9051dcb0e68dff21493d67e9d4f` aus
  [der Rasterkonfiguration](../configs/pythia410m_core.yaml).
  Der Lauf lädt ausschließlich lokal und braucht keinen Tokenizer.
- `DATA` enthält den vorbereiteten Pool mit `manifest.json` und
  `eval_docs.npy` oder ist selbst das Poolverzeichnis. Die Auswertung
  liest die ersten 1 024 Tokens der 200 Dokumente.
- `OUT/runs/pythia410m_characterize/characterize/heads.json` liefert
  die festen Klassen. Unter `OUT/runs/pythia410m_core/seed<S>/` für
  S = 0, 1, 2 liegen `arms/A2/weights.safetensors`,
  `arms/A3/weights.safetensors`, `decompose/A2.json` und
  `decompose/A2.npz`. Die Anzahlen dichter Neuronen, Modellzuordnung,
  Gewichte, Eingabe- und Rasterhashes werden wie bei Nullpunkt geprüft.

### Ausgabe und Abbruch

Der Lauf schreibt ausschließlich nach
**`OUT/explorativ/communities/nullpunkt_ufr/`**. Damit bleiben vorhandene
Ausgaben von Nullpunkt und Läsion erhalten.

1. Das versionierte [Ledger](../checks/ufr/ledger.jsonl) enthält den Plan
   mit SHA-256 `976bf5cd247f7c6e7e548a8fba586131bfb9874692ae43efb4c6b25eb330ce20`.
   Nach einer reinen Umverteilung im CPU-Beispiel wurde die Behandlung
   von Rundungsnullen ergänzt. Der Kettenkopf lautet
   `f90b15f5a1c01005e6679bda5cbc4301c38bce8b9694cb5e8d4b5c958b75bf54`.
   Ein Test prüft die Übereinstimmung mit dem aktuellen Verfahren.
2. Der Lauf prüft eine bestehende lokale Kette. Vor Dokumenten, Modell
   und Raster schreibt er `vorhersagen` mit Plan, Präzisierung, Geräte-
   und Codeangaben in sein eigenes `ledger.jsonl`. Der Eintrag hängt
   daher vom Lauf ab. Seine SHA-256 steht als `plan_sha256` im Ergebnis.
3. Beim Nachrechnen von A2, Null und Strommittel werden die V8-Gewichte
   mitgelesen. Die KL muss je Dokument, bei KA auch je Head, bis auf
   0,0001 Nat mit dem Raster übereinstimmen. Für die gedruckten Zahlen
   kommt eine halbe Einheit der letzten Stelle hinzu. Bei Fehler endet
   der Lauf vor den Fits und ohne V8-Urteil.
4. `bericht.md` zeigt zuerst V8 und die Anteile, danach den
   Nullpunkt-Bericht. In `summary.json` stehen die bisherigen Werte
   unter `results`, die neuen unter `v8` und `recovery`. Das Gesamturteil
   zu V8 steht unter `v8.pooled.decision.status`, der KA-Anteil etwa
   unter `recovery.pooled.all.KA.shares.fit`.
5. Der Abschluss enthält beide Dateihashes. Ein Neustart ersetzt Bericht
   und Zusammenfassung und hängt an die geprüfte Kette an. Bei
   `abbruch` zunächst die gemeldete Abweichung prüfen. Nur Ausgaben
   mit passendem `abschluss` verwenden.

## Annahmen und Leseregeln

- **Konstante.** Ein fester Vektor je Head und Seite vor der Rotation.
  Fit und Auswahl getrennt für KA und KN auf geraden Dokumenten.
  Auf den ungeraden zählt `1 − S(Ersatz)/S(Null)` mit Schäden relativ
  zu A2, ohne Begrenzung auf [0, 1]. Für jeden Zielwert gilt sein
  eigener Fit. Nichtpositive Nenner ergeben keinen Anteil. Intervalle
  betreffen die gültigen Ziehungen bei festen Fits. Der Strommittelwert
  aus dem Befund über alle Dokumente und die N2-Prüfwerte können abweichen.
- **Bremse.** Als Inhalts-Keys zählen alle erlaubten Keys außer Position 0,
  einschließlich der eigenen Position. Die Query beginnt wie bei der
  Charakterisierung bei 32. Nativ starke Keys ab 0,30 sind ein zusätzlicher
  Vergleich. Null setzt den dichten Block auf Q und K zugleich aus.
  Der Eingriff lässt die Aktivierungen der übrigen Neuronen erhalten.
- **Entscheidung.** Je Klasse müssen im Seed-Mittel Senkenverlust
  gegenüber A2 und Inhaltsgewinn gegenüber nativ positiv sein.
  Bestätigt bei sechs positiven Untergrenzen, widerlegt bei mindestens
  einer negativen Obergrenze, sonst offen. Beträge bis 10⁻¹⁰ zählen
  bei den beiden V8-Kontrasten als null. Das ist die Toleranz der
  Nullpunkt-Zerlegung. Es gelten 2 000 gepaarte Dokumentziehungen,
  Startwert 0, 95-%-Perzentilintervalle ohne Mehrfachkorrektur.
- **Tiefe.** V7 prüft die Reichweite ohne Senke. Die zusätzliche
  Tiefenvorhersage vergleicht die nativen Senkengewichte von 410M und
  1.4B mit 1B je Klasse anhand der geplanten V7-Ergebnisse. Der
  [Verlauf über 24 Schichten](ufr_senkenprofil.png) stammt allein
  aus `checks/charakterisierung/heads.json`. Ein Eingriff auf allen
  Ebenen fehlt. Hier wird kein weiterer GPU-Lauf vorgeschlagen.

## Laufzeit und CPU-Prüfung

**Planungsannahme für den gesamten Lauf auf einer A100 mit 40 GB**
sind etwa 1–2,5 Stunden mit vorbereitetem Cache, 12–30 GiB GPU-Speicher,
8–16 GiB freier Hauptspeicher und unter 10 MB neue Dateien. Grundlage
ist [die Aufwandsschätzung für Nullpunkt](nullpunkt_rueckgabe.md#aufwand-und-prüfung).
V8 hält das A2-Muster bis zum Nullschritt im Speicher und rechnet in
float64 dokumentweise. Es speichert keine vollständigen Tokenpaarkarten.
`elapsed_seconds` und `peak_cuda_bytes` liefern nach dem Lauf die tatsächlichen Werte.

```bash
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m dauerfeuer.nullpunkt_ufr_toy
python -m pytest -m 'not network' tests/test_nullpunkt*.py tests/test_laesion*.py -ra
```

Für die Tests ist pytest ab Version 8 erforderlich. Die Grafik kann
unabhängig davon mit `python scripts/ufr_senkenprofil.py senkenprofil.png`
aus den gespeicherten Gewichten der Attention-Verteilungen nachgezeichnet werden.

**97 Tests bestanden in 134,71 Sekunden, davon 19 neu.** Verwendet
wurden Python 3.12.14, PyTorch 2.8.0+cpu und Transformers 4.56.2.
Auf einem kleinen zufälligen GPT-NeoX mit drei Seeds sind Abgleich,
Fits, N1–N4 und die Folge der Modellaufrufe in beiden Fassungen identisch.
Die Laufzeiten dieses Einzelvergleichs betrugen 8,83 s für Nullpunkt und
8,33 s mit V8. Daraus lässt sich kein Geschwindigkeitsvorteil ableiten.

Das [Spielzeugmodell](../dauerfeuer/nullpunkt_ufr_toy.py) ergänzt in Q und K
eine Koordinate, die nur den Logit von Key 0 verschiebt. Beim Entfernen
sinkt B um 0,40 und C liegt 0,30 über nativ. Die Kontrollen ergeben bei
bloßem Senkenabfall oder umgekehrtem ersten Kontrast „widerlegt“, bei
Gleichstand „offen“. Die [Einzeltests](../tests/test_nullpunkt_ufr.py)
prüfen zusätzlich Vorzeichen, Klassen, Paarung und unbrauchbare Nenner.
Der [Rastertest](../tests/test_nullpunkt_ufr_grid.py) rechnet die
Gewichte unabhängig nach und prüft den Abbruch vor dem Fit bei falscher
Referenz sowie den Abbruch bei veränderter Hashkette.

## Kurztext für Claude

Bitte auf `codex/dauerfeuer-ufr` den Code `47132b0` prüfen und den
Nullpunkt-Lauf einmal mit `python -m dauerfeuer.nullpunkt_ufr --out ~/df_out_c --data-root ~/df_out/data`
starten. V8 steht vorab im Ledger. Beim Strommittel ergeben die gerundeten
Befundwerte KN +53,5 % und KA −5,9 % vermiedenen Schaden. Bitte den
Anteil des zielgleichen N2-Fits auf ungeraden Dokumenten danebenstellen.
Für V8 zählen beide Richtungen in allen drei Klassen. Den Saldo auf
nativ starken Keys gesondert lesen. V7 prüft die Reichweite, die
Rekursion bleibt offen. Das Studienurteil bleibt „nicht entscheidbar“.
