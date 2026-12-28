# Rückgabe für Claude · Dauerfeuer und Neuron Communities

**Branch** `codex/dauerfeuer-communities` · **Code und Tests** `5d865129e304a14f34471cd07791a673695c3724`.
Grundlage ist der Auftrag aus `491227b`, einschließlich der späteren Präzisierung
zur gespeicherten Anmeldung auf dem Quellbranch in `a8c1d3f`. Der Folgecommit
zum Code enthält diese Rückgabe. Die [Methode](communities.md) beschreibt die
Auswahl und die Konten. Das Studienurteil bleibt „nicht entscheidbar“.

Bitte vor dem Start den Code prüfen. Die beiden Messstufen, der Modellabruf
und die bekannte Antwort am echten Modell wurden hier nicht ausgeführt.
F1–F5, F7 und F8 sind implementiert. F6 bleibt offen, weil zusätzliche
Folgenfenster einen eigenen Llama-Lauf erfordern.

## Vorbereitung im Checkout

```bash
source ~/venv/bin/activate
export OUT="$HOME/df_out_c" DATA="$HOME/df_out/data"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
```

- `RELEASE` als Umgebungsvariable auf den **lokalen Ordner mit index.json**
  setzen. Keine Release-Dateien ins Git-Verzeichnis legen.
- `$DATA` muss den vorbereiteten Pythia-Pool mit `manifest.json` und
  `eval_docs.npy` enthalten oder dieser Pool selbst sein. Der schnelle Tokenizer
  für `EleutherAI/pythia-410m` in Revision
  `9879c9b5f8bea9051dcb0e68dff21493d67e9d4f` muss im lokalen HF-Cache liegen.
  Es werden weder Pythia-Gewichte noch Pile-Rohdateien gebraucht.
- In `$OUT/explorativ/entropie/` müssen `summary.json`, die drei
  `seed<S>_masks.npz` sowie für 0 und 1024 je `offset<O>/native.npz`
  und `offset<O>/seed<S>.npz` für S = 0, 1, 2 liegen.
- Bestehende Projektumgebung mit CUDA-Build von PyTorch ≥ 2.4, Transformers ≥ 4.51
  mit Llama-Unterstützung, NumPy ≥ 1.26, SciPy ≥ 1.13 und den Projektabhängigkeiten
  einschließlich safetensors, fonttools, tokenizers, huggingface_hub, packaging
  und regex. SciPy 1.15.3 genügt. Bei einer vollständigen Installation gibt es
  keine zusätzliche Laufabhängigkeit. Für die Tests fehlt auf der Zielmaschine
  laut Auftrag pytest. Nur dafür bei Bedarf `python -m pip install 'pytest>=8'`.
  Die Stufen prüfen die Versionen und verlangen dieselbe Umgebung.

### Lokales Release

In neuron-communities, Commit `31b1720`, nennt
`interface/src/nc_interface/config.py` das Release `2026-11-12-4c7e9dd`.
Die [vollständige Prüfliste](communities_release.tsv) nennt je Datei den
relativen Pfad, die Größe in Bytes und SHA-256. Herkunft jeder Zeile ist
`https://static.goodfire.ai/neuron-communities/2026-11-12-4c7e9dd/`
gefolgt vom Pfad. Alle 1.942 Dateien wurden vor der Lieferung geprüft.
Gesamtgröße 73.854.480 Byte. SHA-256 der TSV ist
`13f594c7f8ee0c9cfee9a995a1f6b16aaa07fb8e47a606fea4aeaae7d561e2b8`.

Falls die Dateien noch fehlen, kann die folgende **separate Vorbereitung**
auf einer Maschine mit Netz den Ordner befüllen. Bereits passende Dateien
werden übersprungen. Bei einem Abbruch lässt sich der Abruf wiederholen.
Die beiden Messstufen selbst laden kein Release herunter.

```bash
: "${RELEASE:?Set RELEASE to the local release directory}"
export RELEASE
python - <<'PY'
import csv, hashlib, os, time
from pathlib import Path
import requests

root = Path(os.environ["RELEASE"])
base = "https://static.goodfire.ai/neuron-communities/2026-11-12-4c7e9dd/"
with open("docs/communities_release.tsv", encoding="ascii") as f, requests.Session() as session:
    for row in csv.DictReader(f, delimiter="\t"):
        path = root / row["path"]
        if path.exists():
            if hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]:
                continue
            raise SystemExit(f"Existing file does not match: {path}")
        time.sleep(0.25)
        response = session.get(base + row["path"], timeout=60)
        response.raise_for_status()
        data = response.content
        if len(data) != int(row["bytes"]) or hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise SystemExit(f"Bad download: {path}")
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data)
PY
```

### Llama vorbereiten

Das Original `meta-llama/Llama-3.1-8B` ist freigabepflichtig. Laut Ergänzung
ist der Zugang vorhanden. Die Maschine wird vorab vom Kontoinhaber selbst bei
Hugging Face angemeldet. Keine Zugangsdaten in Befehle, Dateien oder Nachrichten
übernehmen. Bei fehlendem Zugriff müssen die Modellfreigabe und das Leserecht
der gespeicherten Anmeldung für dieses Modell stimmen.

Wenn das Modell noch nicht lokal vorliegt, einmal vor dem Offline-Betrieb ausführen

```bash
python -m dauerfeuer.communities_model
```

Der Befehl prüft den Zugriff der gespeicherten Anmeldung auf einen konkreten
Gewichtsteil, bevor er die vier Gewichts- und sechs JSON-Dateien im HF-Cache
bereitstellt. Die Quelle gibt die Modell-ID vor, lässt die Revision offen.
Die festgesetzte Revision `d04e592bb4f6aa9cfee91e2e20afa771667e1d4b` ist eine
Annahme. Die [Originalmetadaten der Revision](https://huggingface.co/api/models/meta-llama/Llama-3.1-8B/revision/d04e592bb4f6aa9cfee91e2e20afa771667e1d4b?blobs=true)
liefern Größen, SHA-256 der Gewichte und Git-Blob-IDs der JSON-Dateien für
`communities_model.py`. Jeder Start verifiziert sie erneut. Ein vorhandener
lokaler Original-Snapshot kann in beiden Stufen mit `--model PFAD` angegeben
werden. Ein alternatives Modell wird nicht verwendet.

## Die zwei Stufen

```bash
export HF_HUB_OFFLINE=1
python -m dauerfeuer.communities --out "$OUT" --data-root "$DATA" --release "$RELEASE" --stage auswahl
```

Jetzt pausieren. In `$OUT/explorativ/communities/` stehen `auswahl.json`,
`beispiele.json`, `auswahl_bericht.md`, `auswahl_summary.json` und `ledger.jsonl`.
Auswahlhash und letzten Kettenhash separat aufbewahren. **Nur aus den Beispielen**
je ID einen Satz und einen regulären Ausdruck ableiten. Keine Katalognamen,
Testergebnisse oder weiteren Texte heranziehen. `erklaerungen.json` als
UTF-8-Objekt in denselben Ordner schreiben. Das folgende Schema ist fiktiv.
Die IDs müssen genau den Schlüsseln aus `beispiele.json` entsprechen.

```json
{
  "17": {
    "explanation": "Das Signal steigt am Ende einer Ziffernfolge.",
    "pattern": "[0-9]+\\Z"
  }
}
```

Die Suche mit `regex` sieht höchstens die letzten 160 Bytes bis zum aktuellen
Tokenende, entsprechend dem Feld `prefix`. In der zweiten Stufe werden die
Regeln samt Hash vor dem ersten Zugriff auf Fenster 1024 festgeschrieben.

```bash
python -m dauerfeuer.communities --out "$OUT" --data-root "$DATA" --release "$RELEASE" --stage pruefung
```

Ergebnis sind `bericht.md`, `summary.json` und das ergänzte `ledger.jsonl`
im selben Ordner. Die separat gespeicherten Auswahlberichte bleiben erhalten.
Bei einer fehlgeschlagenen Prüfung die Ursache und die Hashes festhalten.
Kein nachträgliches Ändern von Regeln oder Schwellen. Ein erneuter Versuch
der unvollständigen Prüfung erfordert die unveränderten Eingaben.

## Schätzungen und offene Annahmen

- Eine A100 mit 40 GB, geschätzt 24–30 GB belegter GPU-Speicher. Bei etwa
  1.000–1.500 Llama-Tokens je Fenster sind für beide Stufen zusammen 15–50
  GPU-Minuten und zusätzlich etwa 10–35 Minuten CPU-Zeit veranschlagt.
  Vorbereitung und Schreiben der Erklärungen kommen hinzu. Lange Fenster,
  langsame Dateiablage und viele bestätigte Gruppen können diese Schätzung
  überschreiten. Das Ziel einer GPU-Stunde ist ungemessen.
- Als Reserve für den Hauptspeicher sind 32 GB sinnvoll. Die Modell-Dateien
  belegen 16.069.717.568 Byte im Cache, dazu kommen Cache-Metadaten und
  vorübergehender Platz beim Download. Das Release benötigt rund 74 MB.
  Top-Fünf-Tabellen und Momente bleiben im RAM. Für die Ergebnisse einschließlich
  Zwischendateien ist unter 1 GB geschätzt. Die 39 GB freie Platte sollten bei
  nur einer Kopie der Gewichte und ohne weiteren großen Cache genügen.
- Bekannte Antwort an einem ungekürzten Release-Präfix mit BOS, identischem
  Top-1-Token, maximal 0,08 Wahrscheinlichkeitsfehler und 0,30 Nat KL-Fehler,
  dazu mindestens zwei zugeordnete Mitglieder. Der Text muss den ursprünglichen
  Präfix hinreichend rekonstruieren. Das Release enthält keine Gradiententabelle.
  Auf identischen Byteabschnitten muss die Entropiekorrelation mindestens 0,30
  betragen. Die Abgleiche mit dem Entropiearchiv und der Kontenabschluss
  tolerieren 10⁻⁸. Bei Fehlschlag gibt es keine Bestätigung.
- Die [Methode](communities.md) dokumentiert die weiteren Entscheidungen.
  Dazu zählen volle Gruppen ab zwei Mitgliedern, γ = 256 primär, je 16 Plätze
  bei 256, 64 und 1024 mit Zusammenlegung, mindestens zehn Dokumente, Auswahl
  über den Seed-Mittelwert, getrennte Holm-Familien je Ziel und Seed, die
  zeitlichen Kontrollen, normierte Stände und Alter, nichtleere Signaturpaare,
  eingeschränkte Curveball-Tausche und die Anpassung von HS an Dokumente.
  F8 verwendet bis zu acht Beispiele je ID und 0,01 Sekunden je Regex-Suche.
  Die beiden Fenster teilen Dokumente. Alle Aussagen bleiben explorativ.

## Geprüft

```bash
HF_HUB_OFFLINE=1 python -m pytest tests/test_communities*.py
```

60 neue synthetische CPU-Tests bestanden, darunter der gesamte Weg durch beide
Stufen mit simulierten Eingaben und der Vergleich der Attribution mit separaten
Präfix-Gradienten an einem kleinen zufälligen Llama. Zusammen mit Entropie-,
Semantik- und Sequenztests bestanden 98 Tests. Getestet wurde mit Python 3.12
und Transformers 5.27.1, die 60 neuen Tests mit PyTorch 2.8.0 und die
98 Tests mit PyTorch 2.16.0, jeweils CPU.

Die breitere Offline-Suite war in der Cloud-Umgebung nicht vollständig grün.
Nach Installation des CLI und Nachprüfung der Fehler mit PyTorch 2.16.0
blieben sechs Fehler in bestehenden Tests. Fünf betreffen die erwartete
Verringerung der CPU-Rechengenauigkeit in `test_evaluate.py` und
`test_paircheck.py`, einer betrifft die Rangregression in `test_rrr.py`.
Alle sechs sind auf dem unveränderten Commit `491227b` reproduziert.
Bestehende Module, Konfigurationen und Studienunterlagen sind unverändert.
