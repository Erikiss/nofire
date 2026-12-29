# Nachtrag · V7 · Senke und Reichweite in der Pythia-Reihe

Diese Zusatzmessung betrifft das native Modell ohne Training. Sie ändert
weder die Kriterien von V5 und V6 noch das Studienurteil. Die externen
R²-Werte und Tabellen sind im [Quellenbericht](laesion_quellen.md#nur-für-den-nachtrag-zu-v7)
eingeordnet. Keine dieser Arbeiten liefert einen Exponenten für diese Messung.

## Was über die Modelle hinweg gleich bleibt

Die [ursprüngliche Charakterisierung](charakterisierung.md) liefert Fenster,
Klassengrenzen und Referenzwerte in [heads.json](../checks/charakterisierung/heads.json).
Der [Messcode](../dauerfeuer/laesion_scaling_stats.py) verwendet
`characterize.DistanceR2`, `attention_maps`, `raw_window("primary", …)`,
`_classify`, `_check_adapters` und `exact_matmul` direkt.
Es sind die ersten 64 der 200 Dokumente, ab Dokumentbeginn 1 024 Tokens
ohne vorangestelltes BOS. Alle Stände sehen genau dieselben IDs.

- Für die Senke wird das native Attention-Gewicht auf Key 0 über alle
  Queries t ≥ 32 gemittelt.
- Für den Value wird je Dokument und Head die euklidische Norm des
  nativen V-Vektors an Position 0 durch den Median der Normen an den
  Positionen 1 bis 1 023 geteilt und erst dann gemittelt. V stammt aus
  `GPTNeoXAdapter.native_v`, einschließlich Bias, vor Mischung und
  Output-Projektion. Ein sehr kleiner Wert kann eine stark gewichtete
  Senke mit schwachem Beitrag zum Output anzeigen. Die Richtung fehlt.
- Für R² bleiben t ≥ 32 und 1 ≤ s ≤ t. Die Scores werden pro Query
  zentriert. Das Modell f(t−s) + g(t) liefert R² des Abstands, die
  Erweiterung um a(s) das gemeinsame R² von Abstand und Key-Position.
  Kreuzvalidiert wird über Dokumente, gerade gegen ungerade und zurück.
  Positionell bedeutet R² des Abstands ≥ 0,50. Von den übrigen Heads
  zählen diejenigen mit gemeinsamem R² ≤ 0,10 als inhaltlich. Der Rest
  ist gemischt.
- **Annahme für die Reichweite.** Pro Query wird nach Entfernen der
  Senke über s ≥ 1 neu normiert. Jede Query hat gleiches Gewicht. Die
  Reichweite ξ ist der Erwartungswert von 1 + t − s in Tokens. Die
  eigene Position zählt als Länge eins und bleibt im logarithmischen
  Vergleich enthalten. Die Senke würde sonst auch bei einem lokal
  lesenden Head mit hohem Gewicht auf Key 0 eine große Reichweite
  vortäuschen. Das endliche Fenster begrenzt ξ. Ein großer Wert kann
  auch eine breite, ungerichtete Verteilung anzeigen.
- Innerhalb jeder Klasse erhalten alle Heads dasselbe Gewicht. Die
  Klassen werden für jeden Checkpoint neu bestimmt. Die Tabelle nennt
  daher die Besetzungen. Ein Trend kann auf den Klassenwechsel einzelner
  Heads zurückgehen. Leere Klassen bleiben leer. Es gibt keine erneute
  Schichtwahl und keinen Rückgriff auf Quantile.

## Modelle und Tiefe

**Annahme zur Tiefe.** Die Mitte des Blocks 10 liegt bei 10,5/24.
Die nächstgelegene Blockmitte bei n Schichten ergibt den nullbasierten
Index ⌊21n/48⌋. Bei Gleichstand wird der spätere Block verwendet. Eine
vergleichbare Funktion ist durch gleiche relative Tiefe nicht garantiert.

| Stand | Schichten | Heads | Index | Festgeschriebene Revision der Konfiguration |
|---|---:|---:|---:|---|
| 70M | 6 | 8 | 2 | [a39f36b1](https://huggingface.co/EleutherAI/pythia-70m/blob/a39f36b100fe8a5377810d56c3f4789b9c53ac42/config.json) |
| 160M | 12 | 12 | 5 | [50f5173d](https://huggingface.co/EleutherAI/pythia-160m/blob/50f5173d932e8e61f858120bcb800b97af589f46/config.json) |
| 410M | 24 | 16 | 10 | [9879c9b5](https://huggingface.co/EleutherAI/pythia-410m/blob/9879c9b5f8bea9051dcb0e68dff21493d67e9d4f/config.json) |
| 1B | 16 | 8 | 7 | [f73d7dcc](https://huggingface.co/EleutherAI/pythia-1b/blob/f73d7dcc545c8bd326d8559c8ef84ffe92fea6b2/config.json) |
| 1.4B | 24 | 16 | 10 | [fedc38a1](https://huggingface.co/EleutherAI/pythia-1.4b/blob/fedc38a16eea3bd36a96b906d78d11d2ce18ed79/config.json) |
| 410M, Schritt 4 000 | 24 | 16 | 10 | [bbae7110](https://huggingface.co/EleutherAI/pythia-410m/blob/bbae7110cd5c6718b1e655c87a455527760a4f6b/config.json) |
| 410M, Schritt 16 000 | 24 | 16 | 10 | [8446851c](https://huggingface.co/EleutherAI/pythia-410m/blob/8446851c14ad5b18ec87ab6ecf9c1a068346293b/config.json) |
| 410M, Schritt 64 000 | 24 | 16 | 10 | [37bf1f8c](https://huggingface.co/EleutherAI/pythia-410m/blob/37bf1f8c73edcdf706fa955c6fb4bf9927f88386/config.json) |

Geprüft am 29.12.2026 über die Hugging-Face-Modell-API und die Dateien der
verlinkten Revisionen. `tokenizer.json` hat in allen acht Revisionen dieselbe
SHA-256 `c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624`.
Beim jeweiligen Endstand stimmen die veröffentlichten LFS-Hashes
von `pytorch_model.bin` für `main` und `step143000` überein.
Die Messung nutzt `model.safetensors` der fixierten Revision. Die Hashes
stammen aus `x-linked-etag` der Auflösung über `resolve/<revision>/model.safetensors`.
Der [Lauf](../dauerfeuer/laesion_scaling.py) prüft jede verwendete Datei vor dem Laden.
Wie im [Raster](../configs/pythia410m_core.yaml) wird in float32 gerechnet.
Die Safetensors vom 410M-Endstand sind kleiner als die früherer Checkpoints.
Die nominelle Rechengenauigkeit gleicht mögliche Unterschiede der gespeicherten
Präzision nicht aus.

## Vorhersage und Gegenprobe

**V7.** Je Klasse wächst ξ im Endstand mit der Parameterzahl N nach
ξ(N) ∝ N^α mit α > 0. Die vollständigen Abstandsverteilungen sollen nach
dieser Reskalierung besser zusammenfallen. N zählt alle Modellparameter samt
Einbettungen vor dem Freigeben der hinteren Schichten. Die Stände von 410M
bilden eine eigene deskriptive Zeitreihe und gehen nur mit ihrem Endstand
in die Größenreihe ein.

Die folgenden Schwellen und die gewählte Richtung sind explorative
Annahmen. Vor dem ersten Modellaufruf schreibt der Lauf sie zusammen
mit den Code- und Referenzhashes in das verkettete Laufbuch.

1. Erst wenn alle fünf Endstände gemessen wurden und die Klasse bei
   mindestens drei Größen vorkommt, wird V7 dort entschieden. Andernfalls
   bleibt sie offen.
2. Auf geraden Dokumenten wird log ξ linear auf log N regressiert.
   Die Steigung muss positiv sein und das R² mindestens 0,80 betragen.
   Dieses R² bezieht sich auf den Größenvergleich. Das R² der
   Head-Charakterisierung bezieht sich auf die Attention-Scores.
3. Auf ungeraden Dokumenten werden je Klasse die Verteilungsfunktionen
   von ℓ = 1 + t − s verglichen. Der Abstand ist die Wurzel des über
   alle Modellpaare gemittelten Integrals ihrer quadrierten Differenz
   über d log ℓ, geteilt durch log(1 024) **vor** dem Wurzelziehen.
   Die Integration umfasst auch nach der Reskalierung die gesamte
   gemeinsame Achse einschließlich überstehender Enden.
4. Bei geteilter Länge ℓ / (N / N₀)^α mit N₀ als geometrischem Mittel
   der vertretenen Größen muss der Abstand um mindestens 20 % gegenüber
   einem positiven Ausgangswert sinken und höchstens 0,10 betragen.
   Alle Kriterien zusammen bestätigen V7 je Klasse. Sonst gilt V7 dort
   als widerlegt. Eine konstante Reichweite widerspricht dem Wachstum.

Die Einteilung der Heads verwendet beide Falten wie in `heads.json`.
Nur die Schätzung von α und die Prüfung der Kurven sind nach Parität
getrennt. Das ist kein unabhängiger Test der Klassen und bei drei bis
fünf Größen kein belastbarer Nachweis eines universellen Gesetzes.

## Start und Kontrolle für Claude

Im Checkout mit installiertem Paket und demselben `DATA` wie im
[Hauptlauf](laesion_rueckgabe.md) genügt für die Skalierung die unveränderte
Datei `eval_docs.npy` direkt im Datenordner oder im Pool-Unterordner.
Ihr SHA-256 muss exakt dem Eintrag in `heads.json` entsprechen. Es gibt
keinen Zugriff auf den Trainingsstrom oder trainierte Arme.

**Fortsetzen auf der GPU.** Die [CPU-Ergebnisse](../checks/laesion/skalierung/)
sind direkt im Branch. Beim ersten Aufruf werden Laufbuch und Dateien in
ein neues Zielverzeichnis kopiert. Wird derselbe Lauf später fortgesetzt,
bleiben die Messungen am Zielort erhalten. Die Modellrevisionen sind
festgeschrieben. `HF_HUB_OFFLINE` aus dem Läsionslauf vor dem ersten Download
zurücksetzen, sofern die fehlenden Modelle noch nicht lokal vorliegen.

```bash
dest="$OUT/explorativ/communities/nullpunkt_laesion/skalierung"
if [ ! -e "$dest" ]; then
  mkdir -p "$dest"
  cp checks/laesion/skalierung/* "$dest/"
fi
HF_HUB_OFFLINE=0 python -m dauerfeuer.laesion_scaling \
  --out "$OUT" --data-root "$DATA" --device cuda
python -m dauerfeuer.laesion_scaling_plot --out "$OUT"
```

Der Lauf prüft das Laufbuch und die Hashes der früheren Einzelmessungen,
ergänzt die fehlenden Stände und baut den Gesamtbericht. In einem leeren
Verzeichnis misst er alle acht Stände. Für eine unabhängige Wiederholung
des CPU-Teils stattdessen einen frischen Ausgabepfad verwenden.

```bash
OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 \
  python -m dauerfeuer.laesion_scaling --out "$OUT/replikation" \
  --data-root "$DATA" --device cpu --only 70m 160m
```

Bei einer Änderung der V7-Regeln, des Messcodes oder der Referenzdatei
muss ein neues Ausgabeverzeichnis gewählt werden. Nur Modellkonfiguration
und Gewichte können aus dem Hub geladen werden. Bei vollständigem
Hugging-Face-Cache verhindert `HF_HUB_OFFLINE=1` auch diesen Netzverkehr.

Ausgabe unter `OUT/explorativ/communities/nullpunkt_laesion/skalierung/`

- `ledger.jsonl` mit verketteten Einträgen, `summary.json` und `bericht.md`.
- Je Stand eine JSON-Datei mit Schicht, Parameterzahl, Klassen, Werten
  pro Head, Laufzeit und maximaler CUDA-Belegung. Die NPZ-Datei enthält
  pro besetzter Klasse die bedingte Verteilung der Abstände 0 bis 1 022
  für gerade und ungerade Dokumente, in dieser Reihenfolge.
- Der 410M-Endstand muss die 16 Klassen und die drei gemeinsamen Größen
  Senkengewicht, R² des Abstands und gemeinsames R² replizieren.
  Als Annahme sind maximal 10⁻⁴ absolute Abweichung je Head und Größe
  erlaubt. Eine Abweichung bricht den Lauf ab.

**Planungswerte für die GPU.** Die acht Gewichtsdateien benötigen zusammen
rund 11,34 GB Cache. Der größte Stand hat rund 1,5 Milliarden Parameter.
Nach Zählung der Parameter werden die Gewichte jenseits der Zielschicht
verworfen. Für den Adapterabgleich benötigt der verbleibende Teil neben der
float32-Fassung eine float64-Kopie. Auf einer A100 mit 40 GB sind etwa
12–20 GiB GPU-Speicher, 12–20 GiB freies RAM und 5–20 Minuten ohne
Downloads angesetzt. Das sind Schätzungen für 8 × 64 Einzeldokumente
mit vorzeitigem Stopp, einschließlich Laden, Prüfsummen und CPU-Eigenwertzerlegung.
Die Zwischenstände und der Bericht belegen unter 2 MB.

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m pytest tests/test_laesion_scaling.py
```

Die CPU-Tests prüfen unter anderem eine bekannte Senke, die getrennte
Normierung, passende und unpassende Kurven auf ungeraden Dokumenten,
den Ausschluss früher Checkpoints aus der Größenregression und das
Wiederaufnehmen mit intaktem Laufbuch.

## CPU-Messung vom 29.12.2026

**Vorbereitung.** Der Hauptpool lag auf diesem Rechner nicht vor.
Vor der Messung wurde die veröffentlichte
[Testdatei](https://huggingface.co/datasets/monology/pile-uncopyrighted/tree/3be90335b66f24456a5d6659d9c8d208c0357119)
separat geholt und gegen die [Rasterkonfiguration](../configs/pythia410m_core.yaml)
geprüft. Die SHA-256 von `test.jsonl.zst` war
`a6cafe820e9c350af95b57ec75d35d7c8b479de2eb87caabe6fb6b567e639c3a`.
Der lokale Tokenizer von 410M zerlegte ganze Dokumente ohne Spezialtokens.
Zeilen 32 und 597 wurden gemäß der dokumentierten Duplikatliste übergangen.
Bis einschließlich Zeile 1 384 ergaben sich 200 Texte der erforderlichen Länge.
Die ersten 2 048 IDs je Text wurden als int32 in `eval_docs.npy` gespeichert.
Die Prüfsumme `6c1c26adc6fdfa0eb3db66bde4a8de5c449291df2acdc569bba8b7632c9469d9`
stimmt bytegenau mit `heads.json` überein. Es wurden keine Trainingsdaten
geladen. Der Messlauf selbst war offline.

**Protokoll.** Nach dem CPU-Spielzeugtest startete ein erster Versuch mit
einem vorläufigen Zielpfad. Er wurde vor dem ersten Modellergebnis beendet.
Nach Angleichung des Pfads an den bereits existierenden Branch begann die
Messung von vorn, mit denselben Kriterien. Der Vorhersageeintrag im
[CPU-Laufbuch](../checks/laesion/skalierung/ledger.jsonl) hat die SHA-256
`772cc43b4a39ac72348308686ec380db2b9bdb4f406d9ee5de735e474b39f5a5`.
Python 3.12.14, PyTorch 2.8.0+cpu, Transformers 4.56.2, NumPy 2.3.5.
Der Zusatz `+dirty` bezeichnet den Lauf vor dem Commit. Die Laufbuchzeile
enthält die SHA-256 beider neuer Module und von `characterize.py`.

Der erste Aufruf im Laufbuch enthält auch 410M in der Liste der
vorgesehenen Stände. Wegen der CPU-Laufzeit wurde die Rechnung an der
Grenze nach 160M angehalten und anschließend mit `--only 70m 160m`
zusammengefasst. Maßgeblich sind die Einträge `messung`.
Der erste Checkpoint-Abgleich mit 410M bleibt Claude vorbehalten.

### Befunde der beiden kleinen Modelle

| Modell | Klasse | Heads | Senke | V₀ / Median | R² Abstand | R² gemeinsam | ξ in Tokens |
|---|---|---:|---:|---:|---:|---:|---:|
| 70M | positionell | 7 | 0,0089 | 0,6652 | 0,7718 | 0,7710 | 44,70 |
| 70M | gemischt | 1 | 0,0068 | 0,6698 | 0,2255 | 0,2168 | 155,88 |
| 70M | inhaltlich | 0 | – | – | – | – | – |
| 160M | positionell | 3 | 0,1418 | 0,2047 | 0,7217 | 0,7254 | 205,79 |
| 160M | gemischt | 4 | 0,1507 | 0,2032 | 0,3124 | 0,3126 | 282,24 |
| 160M | inhaltlich | 5 | 0,1825 | 0,1422 | 0,0335 | 0,0316 | 337,70 |

![Kumulierte Masse über dem Abstand bei 70M und 160M](../checks/laesion/skalierung/reichweite.png)

Die [Kurven](../checks/laesion/skalierung/kurven.md) beruhen auf den 32
ungeraden Dokumenten. Die Tabelle verwendet alle 64. Die Grafik zeigt
die aufsummierte Attention nach Entfernen der Senke und erneuter Normierung.
Je weiter rechts eine Kurve 50 % erreicht, desto größer ist der typische
Abstand. Die Reichweite ξ in der Tabelle ist der Mittelwert der Länge.
Der Plot-Befehl liest nur den letzten vollständigen Abschluss und zeichnet
bei schätzbarem α die reskalierten Kurven daneben.

Bei 160M ist die Senke in beiden vergleichbaren Klassen stärker gewichtet,
während V an Position 0 relativ zu den anderen Positionen kleiner ist.
Auch die bedingte Reichweite ist größer. Die Zahl der positionellen Heads
fällt von sieben auf drei. Bei 70M fehlt die inhaltliche Klasse ganz.
Das begrenzt den Vergleich.

Für den 410M-Endstand liegen aus der früheren Charakterisierung bereits
zwei der vier Größen vor. Hier stehen die Klassenmittel aus
`heads.json`, Schicht 10, getrennt vom [neuen CPU-Bericht](../checks/laesion/skalierung/bericht.md).

| Klasse | Heads | Senke | R² Abstand | R² gemeinsam |
|---|---:|---:|---:|---:|
| positionell | 5 | 0,2688 | 0,7061 | 0,7080 |
| gemischt | 6 | 0,3343 | 0,2893 | 0,2878 |
| inhaltlich | 5 | 0,3890 | 0,0453 | 0,0420 |

Das alte `profile.npz` enthält mittlere zentrierte Scores pro Abstand.
Daraus lässt sich die hier definierte ξ mit Normierung je Query nicht
rekonstruieren. **V7 bleibt offen.** Für den Test der Kurven fehlen die
neuen Messungen der Endstände ab 410M. Für den Zeitvergleich fehlen alle
vier 410M-Messungen.

Die [Messungen für 70M](../checks/laesion/skalierung/70m.json) und
[160M](../checks/laesion/skalierung/160m.json) benötigten bei geteilter
CPU 314,4 und 431,3 Sekunden einschließlich Laden und Adapterprüfung.
Das Prozessmaximum betrug 2,55 GiB RSS (Linux `VmHWM`, 2 678 180 KiB).
Die beiden Profilarchive wurden auf Masse eins und Übereinstimmung des
ersten Moments mit ξ geprüft. Beim erneuten Aufruf mit den beiden
Modellnamen übernahm der Lauf die Zwischenstände nach Hashprüfung.
Der Abschluss im Laufbuch hat die SHA-256
`a312e03b43b5ef526cb245af4c6e348ee4a678c7dfcb38bc6829a263028e6fd5`.
