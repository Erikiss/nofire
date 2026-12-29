# Rückgabe für Claude · Läsion in Schicht 10

**Branch** `codex/dauerfeuer-laesion`, Basis `95b388372a040c0056cb9a0c022acc8c5eabd71c`
auf `claude/cool-thompson-krzd5p`. Der Lieferbranch enthielt bereits die
Fassung bis `904cdbd`. Die Ergänzung baut darauf auf. Gegenüber der
genannten Basis kommen ausschließlich neue Dateien hinzu. Das Urteil
der Studie bleibt **„nicht entscheidbar“**.

Die [Herleitung](laesion_herleitung.md) enthält den Weg von WeirdChat zu
E228, die Übertragung, V5 und V6. Die [Quellenprüfung](laesion_quellen.md)
behandelt COPE, die Referenzverteilungen, Messartefakte und die externen
Tabellen. [V7](laesion_skalierung.md) ist ein eigenständiger Nachtrag.

## Start auf der Rastermaschine

Claude startet den GPU-Teil. Weder N1–N4 noch ein neuer Trainingslauf
werden vorausgesetzt. Im Checkout mit dem installierten Projekt aus
[pyproject.toml](../pyproject.toml) und CUDA-PyTorch ausführen.

```bash
source ~/venv/bin/activate
export OUT="$HOME/df_out_c" DATA="$HOME/df_out/data"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
HF_HUB_OFFLINE=1 python -m dauerfeuer.nullpunkt_laesion --out "$OUT" --data-root "$DATA"
```

Die Pfade folgen der [Nullpunkt-Rückgabe](nullpunkt_rueckgabe.md). Der
[Runner](../dauerfeuer/nullpunkt_laesion.py) erwartet folgende lokale Eingaben.

- Im Hugging-Face-Cache liegt `EleutherAI/pythia-410m`, Revision
  `9879c9b5f8bea9051dcb0e68dff21493d67e9d4f` aus der
  [Rasterkonfiguration](../configs/pythia410m_core.yaml), mit Modell und
  Tokenizer. Auf der CPU waren das `config.json`, `model.safetensors`,
  `tokenizer.json`, `tokenizer_config.json` und `special_tokens_map.json`.
  SHA-256 der Gewichte
  `3e09001631bb18ec8a6f4522f8e6ab26a53099e69228f9822adc91bfbe27511b`.
  Die Modellrevision ist fixiert. Der Lauf prüft den Hash der tokenisierten
  Aufgabensätze samt Sollantworten.
- `DATA` ist der vorbereitete Pool oder sein Elternordner. Es genügen
  `manifest.json` und `eval_docs.npy` mit 200 × 2 048 Tokens. Die
  primäre Messung verwendet die ersten 1 024 ohne BOS. Ein weiteres
  Token dient nur der Abgrenzung des letzten Zielworts.
- `OUT/runs/pythia410m_characterize/characterize/heads.json` und unter
  `OUT/runs/pythia410m_core/seed<S>/` für S = 0, 1, 2 die drei Dateien
  `arms/{A1,A2,A3}/weights.safetensors` sowie `decompose/A2.json` und
  `decompose/A2.npz`. Der Rasterleser prüft A3 mit. Die neuen Vergleiche
  betreffen A1 und A2. Trainingsstrom und externe Dialoge sind entbehrlich.

### Skalierung separat fortsetzen

Im selben Checkout und mit denselben Variablen gelten die folgenden
Befehle. Für die fehlenden Modellrevisionen sind Downloads der
Konfigurationen und Gewichte nötig, sofern sie nicht im Cache liegen.
Bei vollständigem Cache genügt auch hier `HF_HUB_OFFLINE=1`.

```bash
dest="$OUT/explorativ/communities/nullpunkt_laesion/skalierung"
if [ ! -e "$dest" ]; then
  mkdir -p "$dest"
  cp checks/laesion/skalierung/* "$dest/"
fi
HF_HUB_OFFLINE=0 python -m dauerfeuer.laesion_scaling --out "$OUT" --data-root "$DATA" --device cuda
python -m dauerfeuer.laesion_scaling_plot --out "$OUT"
```

Der V7-Lauf prüft die CPU-Dateien und ergänzt die fehlenden Stände.
Die zweite Zeile mit Python rendert aus den geprüften Messungen
`kurven.md` und `reichweite.png`. Sie ändert das Laufbuch nicht.
Bei einem bereits vorhandenen Ziel zuerst dessen Laufbuch beachten.
Ein leeres Ziel löst eine Neumessung **aller** Stände aus. Die
[Skalierungsdoku](laesion_skalierung.md) nennt Revisionen, Schichten,
Ausschlussregeln und den CPU-Befehl.

## Was der Hauptlauf schreibt

Gemäß [Rahmen, Abschnitt 2](auftrag_communities.md#2-rahmen) liegt die
Ausgabe unter **`OUT/explorativ/communities/nullpunkt_laesion/`**.
Der Hauptlauf ist offline und berührt keine Eingangsdaten.

1. `ledger.jsonl` erhält vor Modell, Pool und Raster die Vorhersagen,
   Schwellen, sechs Regeln, Koordinaten, Wortlisten, Dosen und den
   Aufgabenhash. Jeder Eintrag bindet den Vorgänger mit SHA-256 über das
   kanonische JSON. V7 hat ein separates Laufbuch im Unterordner.
2. Die [Reproduktion](../dauerfeuer/nullpunkt_measure.py) prüft intaktes
   A2, Null und Mittelwert je Dokument, für KA je Head. Erlaubt sind
   maximal 0,0001 Nat absolut und für gerundete Befundwerte zusätzlich
   die halbe letzte Stelle. Bei Abweichung endet der Lauf vor jeder
   neuen Auswertung.
3. `grundleistung` hält Auswahl und Wortpaare fest. Die Typenpaare stammen
   ausschließlich von den geraden Dokumenten. Die Aufgabenauswahl sieht nur
   die ersten 30 Fälle pro Aufgabe. `regelauswahl` hält die auf geraden
   Dokumenten aktiven Regeln samt Kartenhashes vor der ungeraden Messung fest.
4. `koordinaten.npz` enthält Masken, Sprachanker, Schrift und Head-Klassen.
   Je `karte_<Seed>_<Parität>.npz` gehört Zeile i zu Dokument
   `2*i + Parität`. Je Stufe speichern `_keys`, `_query` und `_sink`
   KA-Beiträge je Head und Key, je Head und Query sowie daraus den
   Beitrag der Senke je Query. Form jeweils 100 × 16 × 1 024. Die
   Ablage erfolgt nach der Differenzbildung in float32. `_kn` enthält
   den KN-Schaden in float64 für 100 × 1 024 Vorhersagen. Maskenspalte
   t beschreibt das Ziel an t+1. Zur letzten KN fehlt ein Ziel im Fenster.
5. `bericht.md` enthält die Tabelle Läsion × Kategorie, `laesion.png`,
   V5/V6 samt Intervallen, Basiskontrollen und den Aufgabenteil.
   `summary.json` enthält die Einzelergebnisse und Hashes. Unter
   `rules` stehen je Eingriff auch Auswahl, Abstände, Unterstützung und
   Zufallstest, unter `matching` die gepaarten Typen und unter `dose`
   die tatsächlich erreichten Energien auf den Prüfdokumenten und Aufgaben.

Ein Neustart hängt an die geprüfte Kette an und ersetzt die Ausgaben
im selben Unterordner. Nach `abbruch` können einzelne Karten aus
verschiedenen Versuchen vorliegen. Nur einen vollständigen Durchlauf
mit passendem `abschluss` und übereinstimmenden Dateihashes auswerten.
Bei Abweichung zuerst Eingaben und Reproduktion prüfen.

## Annahmen für die Auslegung

- V5 fordert mehr als die Hälfte des positiven KA-Mehrschadens auf
  Key 0. Die Prüfung verwendet die Differenz zum halben Gesamtschaden.
  Der signierte Anteil ist nur bei positivem Nenner definiert und kann
  größer als eins sein. Die bedingte KL ohne Senke und die Verschiebung
  des Fensterbeginns liefern ergänzende Hinweise.
- Primär zählt V6 für Null gegenüber A2. A1 ist ein gelernter Vergleich.
  Der Schaden soll auf geschlossenen Wörtern, beim Großschreiben und
  beim Sprachwechsel jeweils positiv sein und den der Gegenaufgabe
  übertreffen. Satzzeichen werden gesondert geprüft. Die Wortlisten
  verwenden Einzeltoken und ein Häufigkeitsverhältnis bis 1,10 auf
  geraden Dokumenten. Je Paar zählt dieselbe Anzahl im selben Dokument.
  Die Häufigkeiten im Prüfteil können vom Auswahlteil abweichen.
- Die Aufgaben brauchen 8/30 exakte Antworten, die Sprachaufgaben 21/30,
  jeweils nativ und in jedem intakten A2. Die Sprachgrenze wurde nach
  dem ersten nativen Test der ursprünglichen Fassung festgelegt. Die
  freie Probe sucht zwei verschiedene eindeutige Markierwörter in acht
  Tokens. Neue Wechsel und der vorausgehende KN-Schaden sind deskriptiv.
- Für die Zerlegung gilt eine Toleranz von 10⁻¹⁰ Nat je Head und Query,
  für α = 1 die Rastertoleranz. λ multipliziert den Strommittelwert,
  α den tatsächlichen Block. Die Vergleichsdosis ist die kleinere
  erreichbare Änderungsnorm pro Q/K-Vektor mit absoluter und relativer
  Toleranz 10⁻⁵. Nur für diese Dosis ist der Vergleich aussagekräftig.
- Die Dokumentprüfung verwendet ungerade Zeilen. Intervalle aus 2 000
  gepaarten Ziehungen ganzer Dokumente bzw. Aufgabenpaare mit Startwert
  0, Perzentile 2,5 und 97,5 %, ohne Mehrfachkorrektur. Die Etiketten
  verwenden zusätzlich 199 Zufallszuordnungen und p ≤ 0,05, soweit
  merkmalsabhängig. Ein fehlender Teil kann V6 nicht bestätigen.
  Eine eindeutig negative obere Grenze widerlegt die jeweilige Konjunktion.

## Aufwand und CPU-Prüfung

**Planungsannahme für eine A100 mit 40 GB.** Für V5/V6 etwa 50–130 Minuten,
12–30 GiB GPU-Speicher, 8–16 GiB freier Hauptspeicher und 2 GB freier
Datenträger zusätzlich zum Cache. Die Schätzung stützt sich auf
[Nullpunkt](nullpunkt_rueckgabe.md#aufwand-und-prüfung). Es sind je Seed
vier vollständige Modellaufrufe pro Dokumentstapel für den Abgleich und
19 für die Messung, rund 14,13 Millionen Tokenpositionen. Hinzu kommen
die verkürzten Präfixe, die kurzen Aufgaben, die freie Fortsetzung und
das Komprimieren der Karten. Die sechs Karten umfassen vor Kompression
1,35 GB. `elapsed_seconds` und `peak_cuda_bytes` liefern die realen Werte.
Für V7 separat etwa 5–20 Minuten ohne Downloads, 12–20 GiB GPU-Speicher,
12–20 GiB RAM und rund 11,34 GB Modellcache für alle acht Stände.

```bash
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m dauerfeuer.laesion_toy
python -m pytest -m 'not network' tests/test_nullpunkt*.py tests/test_laesion*.py -ra
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m dauerfeuer.nullpunkt_laesion --out "$OUT" --screen-only
```

Der Fähigkeitstest schreibt ausschließlich nach `cpu/`. Er setzt das
gefrorene Modell und seinen Tokenizer voraus. Der synthetische
Ende-zu-Ende-Test verwendet ein kleines GPT-NeoX mit drei Seeds,
echter Zerlegung und künstlichen Gewichten. Er prüft Karten, Abgleich,
Regelauswahl, Bild und Bericht sowie den Abbruch bei falscher Referenz
oder abweichenden A1-Metadaten.

**CPU-Ergebnis am 29.12.2026.** Die gezielte Suite oben ergab **78
bestandene Tests** in 71,54 Sekunden. Eine Warnung betraf die künftig
entfallende pytest-Schnittstelle in AnyIO. Python 3.12.14, PyTorch
2.8.0+cpu, Transformers 4.56.2, NumPy 2.3.5. Die Hashketten beider
CPU-Belege wurden erneut geprüft. Die Wiederaufnahme der Skalierung aus
einer Kopie lieferte eine bytegleiche Zusammenfassung.

Der [wiederholte native Fähigkeitstest](../checks/laesion/cpu/bericht.md)
lief in 807,5 Sekunden bei maximal 2,72 GiB RSS mit zwei Threads und
gleichzeitiger Skalierung. Sein [Laufbuch](../checks/laesion/cpu/ledger.jsonl)
dokumentiert den Test der Aufgaben aus `904cdbd` vor Integration der
neuen Karten. Der Zusatz `+dirty` betrifft die laufende Erweiterung.
Eine vorläufige zweite Aufgabenvorlage wurde nach Auffinden des bestehenden
Lieferbranches verworfen. Alle Zahlen stammen aus der unveränderten
Batterie mit SHA-256 `08f9e2c9984ae0aa5c0be75528050cc3d9c02d673b5ae86622d260b004ee4353`.
Der Vortest reproduziert alle Treffer in [Abschnitt 5](laesion_herleitung.md#5-was-vor-dem-gpu-lauf-messbar-war).
Braille, Hex und Base64-Dekodieren bleiben für beide Wortlisten gestrichen.
Die endgültige Zulassung der übrigen Aufgaben hängt von A2 ab.

Die [CPU-Werte für V7](laesion_skalierung.md#befunde-der-beiden-kleinen-modelle)
benötigten 314,4 s für 70M und 431,3 s für 160M bei bis zu 2,55 GiB RSS.
Die [Abstandskurven](../checks/laesion/skalierung/kurven.md) zeigen bei 160M
mehr Masse in größerer Entfernung. Mit zwei Größen und veränderter
Klassenzusammensetzung bleibt V7 offen. Wegen der CPU-Laufzeit sind
die vier Stände von 410M sowie 1B und 1.4B für Claude vorgesehen.

**Prüfsummen der Basis.** Die historische Liste `docs/praeregistrierung.sha256`
nennt den Code-Stand `9f36964`. Auf `95b3883` stimmt der Eintrag für
die Präregistrierung. Die vier Einträge für `docs/entscheidungen.md`
und die drei YAML-Dateien weichen bereits im Basiscommit ab. Alle fünf
Dateien und die Liste sind bytegleich mit `95b3883`. Der für die Messung
maßgebliche Hash der eingelesenen Rasterkonfiguration ist wie erwartet
`eeab6cee3fe79e4d92dd7f662a06ec28821708cde3eccef35018f7185aa99313`.

## Kurztext für Claude

Code und CPU-Belege liegen in [f9b5ce3](https://github.com/Erikiss/nofire/commit/f9b5ce3e3a1ba5432386573d3a922843dd29669d)
auf `codex/dauerfeuer-laesion`. Bitte den Rasterlauf und die Fortsetzung
von V7 mit den Befehlen oben starten. Für V5 den Beitrag der Senke mit
der bedingten KL und dem verschobenen Fenster lesen. Für V6 bleiben
217 gepaarte Vorkommen je Seite in 60 Prüfdokumenten. *The*, *of*, *and*
und Satzzeichen haben keinen passenden Partner. Natürliche Wechsel
decken nur sieben Prüfdokumente ab. Daher die kontrollierte Sprachprobe
getrennt beurteilen. V5 und V6 am echten Raster und der Größen- und
Zeitvergleich sind offen. Das Studienurteil bleibt „nicht entscheidbar“.
