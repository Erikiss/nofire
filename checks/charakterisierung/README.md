# Charakterisierung von Pythia-410m: Lauf vom 25.12.2026

Ergebnis und Lesart stehen in `docs/charakterisierung.md`, die Regel in der Präregistrierung,
Abschnitt „Wahl der Schicht“. Dieser Ordner hält, was es zum Nachrechnen braucht.

| Datei | Inhalt |
|---|---|
| `heads.json` | Ausgabe des Laufs: Einstellungen, Stempel, Tabelle aller Maße je Schicht und Head, Wahl |
| `profile.npz` | mittlerer zentrierter Score je Abstand, `[24 Schichten, 16 Heads, 1 024 Abstände]` |
| `raw_stats.sha256` | Hash der Rohstatistiken (30,5 MB, nicht im Repository, siehe unten) |
| `config_used.yaml` | die Konfiguration des Laufs (Kopie von `configs/pythia410m_characterize.yaml` mit dem damaligen Platzhalter `layer: 8`, der für diesen Lauf keine Rolle spielt) |
| `inputs.sha256` | Hashes des Patches und der beiden Module, mit denen der Lauf rechnete |
| `run.log` | Protokoll des Laufs, ohne Fortschrittsbalken |
| `char_patch_v3.py` | der Patch, mit dem der Lauf startete (korrigiertes Abstands-R², R²_pos, R²_key, Rohstatistiken) |
| `choose_layer_v3.py`, `choose_layer_v3.txt` | unabhängige Nachrechnung der Wahl aus `heads.json` und den Rohstatistiken, mit Ausgabe |
| `choose_layer_package.txt` | dieselbe Nachrechnung mit dem Paket (`python -m dauerfeuer.characterize`), Ausgabe |
| `input_mean_ratio.py`, `input_mean_ratio.txt` | \|Mittel von x\| / Effektivwert von x am Eingang der Schichten 8 und 10, mit Ausgabe |

## Wie der Lauf gerechnet hat

- Gestartet wurde mit dem Patch:

  ```
  CHAR_RAW_OUT=OUT python checks/charakterisierung/char_patch_v3.py characterize \
      --config checks/charakterisierung/config_used.yaml --out OUT --data-root DATA_ROOT --device cpu
  ```

  Der Patch ersetzt im laufenden Prozess die R²-Rechnung von `characterize.py` durch das
  korrigierte Modell aus `measure.py`. Er ergänzt R²_pos und R²_key und schreibt die
  Rohstatistiken nach `OUT/raw_stats.npz`. Das Repository ändert er nicht.
- `measure.py` hatte den Stand von Commit `173247b`.
- `characterize.py` hatte einen Stand vor diesem Commit (SHA-256 in `inputs.sha256`).
  Commit `173247b` hat danach nur Beschleunigungen und Schutzprüfungen hinzugefügt: geteilte
  Indextensoren, Abbruch nach der tiefsten Schicht, KL in Gruppen von Heads, Prüfung der
  Dokumentzahl. An der Rechnung hat sich nichts geändert.
- Das korrigierte Modell wird in Welle 2 in `dauerfeuer/characterize.py` übernommen. Bis das
  abgenommen ist, führt nur der Patch zu diesen Zahlen. Danach zeigt er nur noch, wie dieser
  Lauf entstand.

## Daten

Der Lauf las den Pool noch im Format 1. Die Auswertungsdokumente sind in Format 1 und Format 2
dieselben: gleicher Inhalts-Hash `6c1c26ad…` (Stempel in `heads.json`), dieselben
200 Dokumentnummern. Format 2 hat nur den zurückgehaltenen Strom geändert, und den liest die
Charakterisierung nicht.

## Nachrechnen

Die Wahl aus der Tabelle:

```
python checks/charakterisierung/choose_layer_v3.py checks/charakterisierung/heads.json
```

Für die R² aus den Rohstatistiken braucht es `raw_stats.npz`. Die Datei ist zu groß fürs
Repository und lässt sich nicht komprimieren (Summen in float64). Ihr Hash steht in
`raw_stats.sha256`.

Ein neuer Lauf mit dem Paket schreibt sie neben `heads.json`
(`dauerfeuer characterize --config configs/pythia410m_characterize.yaml`), ebenso der Patch,
mit dem dieser Lauf startete (Befehl oben).

Ein Lauf dauert auf der CPU etwa 3 Stunden, auf einer GPU Minuten. Nachgerechnet wird so:

```
python checks/charakterisierung/choose_layer_v3.py heads.json raw_stats.npz
python -m dauerfeuer.characterize heads.json raw_stats.npz --out choice.json
```

Die erste Zeile ist die unabhängige Nachrechnung, die zweite der Weg des Pakets. Für diesen
Lauf geben beide Schicht 10 mit Score 5 und dieselben R² wie die Tabelle (größte Abweichung
0). Die `heads.json` dieses Laufs stammt vom Patch und nennt weder den Hash der
Rohstatistiken noch das Abstandsmodell. Das Paket nimmt das Paar trotzdem an, weil die
Neurechnung jeden gespeicherten Wert auf 1e-9 trifft (hier exakt); sonst verlangt es
`--accept-unverified-pair`.
