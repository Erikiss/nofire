# Rückgabe für Claude · Nullpunkt der Ablation

**Branch** `codex/dauerfeuer-nullpunkt` · **Code und Tests** `ad6ad0970e754bcc7ee63f00f853fe35819aae1d`.

Grundlage ist [der Auftrag](auftrag_nullpunkt.md) in `c0b7164` auf
`claude/cool-thompson-krzd5p`. Die Auswertung N1–N4 ist explorativ. Das
Studienurteil bleibt „nicht entscheidbar“. **Claude prüft und startet den
Lauf.** Hier liefen ausschließlich Tests und Rechnungen mit synthetischen Daten.
Ob der Abgleich auf dem Hauptraster besteht und welche Vorhersagen zutreffen, ist offen.

## Start im Checkout

```bash
source ~/venv/bin/activate
export OUT="$HOME/df_out_c" DATA="$HOME/df_out/data"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
python -m dauerfeuer.nullpunkt --out "$OUT" --data-root "$DATA"
```

Die Verzeichnisse entsprechen den Angaben in `docs/auftrag_communities.md`,
Abschnitt 9. Der Lauf benötigt die Projektumgebung aus `pyproject.toml` mit
CUDA-PyTorch und folgende lokale Eingaben.

- Im Hugging-Face-Cache liegen `config.json` und `model.safetensors` für
  `EleutherAI/pythia-410m`, Revision `9879c9b5f8bea9051dcb0e68dff21493d67e9d4f`.
  Das ist die Revision aus `configs/pythia410m_core.yaml`. Annahme ist, dass
  der Cache des Hauptrasters verfügbar ist. Der Lauf lädt das Modell lokal in
  float32 und braucht weder Tokenizer noch Netzzugang.
- `DATA` ist der vorbereitete Pool oder dessen Elternverzeichnis. Es genügen
  `manifest.json` und `eval_docs.npy`.
- `OUT/runs/pythia410m_characterize/characterize/heads.json` liefert die Klassen.
- In `OUT/runs/pythia410m_core/seed<S>/` für S = 0, 1, 2 werden
  `arms/A2/weights.safetensors`, `arms/A3/weights.safetensors`,
  `decompose/A2.json` und `decompose/A2.npz` gelesen. Die Zerlegung enthält
  die fertigen Mittelwerte. Trainingsdaten, Stromdatei und Checkpoints sind entbehrlich.

**Ausgabe** unter `OUT/explorativ/nullpunkt/`. Zuerst schreibt der Lauf
V1–V4 samt Regeln und Einstellungen in `ledger.jsonl`. Jeder Eintrag enthält
den vorherigen SHA-256 und den eigenen über die kanonische Zeile ohne das
Feld `sha256` (wie `dauerfeuer/communities_io.py`, `Ledger`). Ein neuer
Start prüft die Kette, hängt eine neue Vorhersage an und entfernt den alten
Bericht und die alte Zusammenfassung in diesem Ordner. Bei einem Fehlschlag
des Abgleichs endet der Lauf vor den Fits. Nach Erfolg stehen die Konstanten,
Trainingsvergleiche, Intervalle und Entscheidungen in `summary.json`, die
Tabellen in `bericht.md` und die Hashes beider Dateien im Abschlusseintrag.

## Abgleich und Quellen

„Mittelwert statt Entfernen“ steht in [`docs/befund.md`](befund.md) bei
`c0b7164` in **Abschnitt 5**. Der Auftrag verweist auf Abschnitt 2. Überschrift
und Zahlen stimmen überein. Der Befund nennt `2a47b07` als Code des Hauptrasters.
Die hier verwendeten Messfunktionen sind zwischen beiden Commits unverändert.

- `dauerfeuer/entropie.py` prüft Pool, Dokumenthash und Head-Datei.
  `dauerfeuer/paths.py`, `train.py` und `decompose.py` belegen Pfade und
  Metadaten. Der Lauf prüft den Konfigurationshash aus dem Befund, beide
  Arme, Seed, Pool, die Bindung der A2-Gewichte an die Zerlegung und deren
  NPZ-Hash. Er verlangt die Anzahlen dichter Neuronen aus Abschnitt 1 und
  die Head-Zuordnung aus `docs/charakterisierung.md`, „Schicht 10, Head für Head“.
- In `dauerfeuer/decompose.py` sind `fit_side`, `replacement`, `evaluate_sets`
  und `_decompose` maßgeblich. Primärfenster 0 umfasst die ersten 1.024
  Tokens aller 200 Dokumente. Die Maske ist `dense_mask_{q,k}[0]` ab 20 %
  Feuerrate. Der Mittelwert `mu_{q,k}` kommt aus dem getrennten Strom.
  Beide Seiten werden gemeinsam vor der Rotation ersetzt.
- Es gilt S = KL(nativ ‖ Eingriff) − KL(nativ ‖ A2) in Nat gemäß
  `docs/praeregistrierung.md`. `measure.py` und `decompose.py` liefern den
  nativen Durchlauf, den Output-Hook und die KL in float64. Für die
  Reproduktion werden die drei Stufen `intact`, `none`, `mean` gegen
  `kl_attn_doc_head` und `kl_next_doc` bei `primary/both` geprüft.
- **Annahme zu Toleranzen.** Maximal 0,0001 Nat absolut je Dokument,
  für KA je Head. Für die gerundeten Werte kommt die halbe letzte Stelle
  hinzu. Es gelten ausschließlich absolute Toleranzen.

| Schaden | Ziel aus dem Befund | Toleranz |
|---|---|---|
| KA Null, Seeds 0 / 1 / 2 | 3,72 / 3,73 / 3,73 | 0,0051 |
| KA Mittelwert, Seeds 0 / 1 / 2 | 3,91 / 3,98 / 3,95 | 0,0051 |
| KN Null, Seed-Mittel | 0,215 | 0,0006 |
| KN Mittelwert, Seed-Mittel | 0,10 | 0,0051 |

## Annahmen zur Auswertung

1. **Skala und Klassen.** λ nimmt die sechs Werte aus dem Auftrag an.
   KA mittelt über die Heads der jeweiligen Klasse. KN entsteht erst am
   Modellausgang. Deshalb wird für jede Klasse nur diese Gruppe vor der
   Ausgabeprojektion ausgetauscht, auch bei A3. Alle übrigen Heads bleiben
   auf A2. Die drei KN-Effekte sind nicht additiv.
2. **Konstanten.** Je Seed und Ziel ein gemeinsamer Fit über alle Heads,
   pro Head und Seite ein Vektor mit 64 Werten. Die Karte der dichten
   Neuronen ist die vorgegebene Intervention aus allen 200 Dokumenten.
   Nur die Anpassung und Wahl der Konstanten sind vom Prüfteil getrennt.
   Nummerierung ab 0 in `eval_docs.npy`, wie bei `decompose.evaluate_sets`.
   Die 100 geraden Zeilen gehen in beide getrennten Fits, die 100 ungeraden
   in den Vergleich mit Null, Mittelwert und A3. Das Modell bleibt eingefroren.
   Seiten ohne Block bleiben unverändert. In den 48 unrotierten Key-Dimensionen
   hebt sich ein konstanter Zusatz im Softmax auf (`docs/quellenpruefung.md`,
   Abschnitt 6). Adam lässt diese Komponenten auf dem Strommittel.
3. **Optimierung.** Start im Strommittel, sechs Epochen Adam mit PyTorch-
   Standardparametern außer der Lernrate. Kosinusverlauf von 0,05 auf 0,0025,
   zwei Dokumente je Schritt, permutiert mit Torch-Startwert 0. Gewählt
   wird je Ziel die kleinste KL auf den geraden Dokumenten unter Endstand,
   Null und Mittelwert. Bei Gleichstand zählt diese Reihenfolge. Das Ergebnis
   ist ein gefundener Nullpunkt ohne Garantie auf ein globales Minimum.
4. **Put-Test.** Je Key wird p·log(p/q) − p + q in float64 berechnet.
   Gemeinsame Masken zählen null. Unter- und Überzuweisung müssen je Head
   und Query bis 10⁻¹⁰ Nat zur KL summieren. Erst nach der Zerlegung werden
   die entsprechenden A2-Beiträge abgezogen. Die KL-Beiträge sind nichtnegativ,
   die Differenzen können negativ sein. Beide Fassungen stehen im Bericht.
   Anteile verwenden nur positive Nenner. Für T werden die größten 1 % der
   Tokenwerte je Stufe summiert und durch die gesamte Tokenzahl geteilt.
   Die Anzahl wird aufgerundet. T(Δ) sortiert zusätzlich die paarweisen
   Differenzen am selben Token.
5. **Intervalle.** Gepaarte 95-%-Perzentilintervalle aus 2.000 Ziehungen ganzer
   Dokumente mit Zurücklegen, Startwert 0 aus der Konfiguration. N2 zieht
   allein aus den Prüfzeilen und hält die Fits fest. Im Seed-Mittel werden
   Werte am selben Token vor der Rangbildung gemittelt. Mediane und Spitzen
   werden je Ziehung neu ermittelt. Die Intervalle berücksichtigen weder
   neue Trainingsseeds noch erneutes Anpassen. Keine Mehrfachtestkorrektur.

### Festgelegte Entscheidungen

Maßgeblich sind die gepoolten KA-Werte, für V4 zusätzlich die Klassen und KN.
Die folgenden Kontraste sollen positiv sein. Eine Vorhersage ist **bestätigt**,
wenn alle unteren Grenzen über null liegen, **widerlegt**, wenn mindestens
eine obere Grenze unter null liegt, sonst **offen**. Δ bedeutet Mittelwert
minus Null. U ist der mittlere Schaden durch Unterzuweisung in Nat.

| Vorhersage | Kontraste |
|---|---|
| V1 | Minimum bei λ gleich 0, 1 oder 1,5 abzüglich Minimum bei 0,25, 0,5 oder 0,75, je Ziehung neu bestimmt |
| V2 | Null minus KA-Fit und Mittelwert minus KA-Fit auf den Prüfzeilen |
| V3 | ΔS, ΔU − ΔS/2, ΔT − ΔS/2, Median von S bei Null minus Median von S beim Mittelwert |
| V4 | ΔT positionell, dessen Vorsprung vor gemischt sowie vor inhaltlich und −ΔT für KN über alle Heads |

V4 fragt bei KN, ob der absolute Beitrag des obersten Prozents sinkt.
Daraus folgt keine allgemeine Aussage über die Form der KN-Verteilung.

## Aufwand und Prüfung

**Planungsannahme für eine A100 mit 40 GB** sind 1–2,5 Stunden, 12–28 GB
GPU-Speicher, 8–16 GB freier Hauptspeicher und unter 10 MB neue Dateien bei
vorhandenem Modellcache. Der größte Posten sind die vollständigen
Modellaufrufe für KN. Mit den Klassenvergleichen und allen Kandidaten laufen
rund 26 Millionen Tokenpositionen durch das ganze Modell, dazu kommen
Präfixe für KA und die Rückwärtsdurchläufe für KN. Die Messung verwendet
acht Dokumente pro GPU-Batch, die Fits zwei. `summary.json` enthält
`elapsed_seconds` und `peak_cuda_bytes` für den tatsächlichen Lauf. Nur
der Statistikteil wurde in Zielgröße mit synthetischen Werten gemessen,
rund 14 s bei 462 MiB maximalem Prozessspeicher auf der Cloud-CPU.

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest tests/test_nullpunkt*.py
```

35 neue CPU-Tests bestanden mit Python 3.12, PyTorch 2.16.0 und Transformers
5.27.1. Die Tests verwenden unter anderem eine echte Rasterzerlegung auf
einem kleinen zufälligen GPT-NeoX, ungültige Token-IDs auf den Prüfzeilen
während beider Fits, eine bekannte Verschiebung, Einzelvergleiche der
Klassen gegen gemischte Rohvektoren und einen vollständigen synthetischen
Lauf mit Hash-Prüfung und erzwungenem Abbruch. Für die Tests ist pytest
ab Version 8 nötig. Der Lauf selbst braucht kein pytest.

In der gesamten Offline-Suite (in Gruppen ausgeführt) bestanden 3.069 Tests,
sechs wurden übersprungen und fünf bestehende Tests schlugen fehl. Alle fünf
Fehler sind auch im unveränderten Checkout von `c0b7164` reproduziert.
`tests/test_evaluate.py` und `tests/test_paircheck.py` erwarten auf einer CPU
mit gemeldeter BF16-Unterstützung für `medium` einen Matrixproduktfehler
über 0,001. Hier lag er bei rund 0,000042. Bestehende Module, Tests,
Konfigurationen und Studienunterlagen blieben unverändert.

## Kurztext für Claude

N1–N4 liegen auf `codex/dauerfeuer-nullpunkt`, Code und Tests in `ad6ad09`.
35 neue CPU-Tests bestehen. Bitte die Annahmen oben prüfen und den echten
Lauf mit `python -m dauerfeuer.nullpunkt --out ~/df_out_c --data-root ~/df_out/data`
starten. Er schreibt V1–V4 mit Hash fest und bricht bei fehlender Reproduktion
vor dem Fit ab. Bitte bei einem Abbruch die Abweichung prüfen. Das Urteil
bleibt „nicht entscheidbar“.
