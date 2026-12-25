# Entscheidungen und Annahmen

Dieses Dokument hält fest, was am Aufbau bewusst entschieden wurde und was nur angenommen
ist. Verbindlich für die Auswertung ist die Präregistrierung
([praeregistrierung.md](praeregistrierung.md)); hier stehen die Begründungen.

Kennzeichnung:

- **[Quelle]** am Original nachgelesen (Fundstellen in [quellenpruefung.md](quellenpruefung.md)).
- **[Entscheidung]** bewusst gewählt, mit Grund.
- **[Annahme]** nicht nachprüfbar, weil die Quelle es nicht angibt. Jede Annahme ist ein
  Kandidat für „falsch nachgebaut“ und wird deshalb durch die Kalibrierung an Qwen3-1.7B
  mitgeprüft.

## 1. Pythia gegenüber dem Goodfire-Aufbau

Pythia-410m (GPT-NeoX): 24 Schichten, d_model 1024, 16 Heads, Head-Dimension 64,
`rotary_pct = 0.25`, LayerNorm, paralleler Residualpfad, Q/K/V in einer gemeinsamen
Projektion `query_key_value` mit Bias. **[Quelle: Modell-Config und Gewichte]**

| Punkt | Entscheidung | Grund |
|---|---|---|
| RoPE nur auf 16 der 64 Head-Dimensionen | **[Entscheidung]** Die Neuronen schreiben das rohe q und k vor der Rotation, der Adapter wendet Pythias eigene Teilrotation unverändert an. Der dichte Pfad (Arm 3, 4) wird an derselben Stelle addiert wie der native Bias, also ebenfalls vor der Rotation. Credit wird wie in der Quelle auf den Schreibvektoren nach der Rotation gerechnet. | Nichts an der Positionsmechanik des Modells wird verändert; nur die Q- und K-Projektion ist ersetzt. Ein rein positionsabhängiges Muster braucht einen konstanten Anteil in den rotierten Dimensionen von q und k. Genau diesen Freiheitsgrad gibt Arm 3 zurück. |
| LayerNorm statt RMSNorm | **[Entscheidung]** Die Neuronen lesen den Eingang des Attention-Moduls, also das Residuum nach Pythias `input_layernorm` (mit gelernter Skala und Verschiebung). | Das ist bei Pythia „das normierte Residuum“, auf dem auch die native Projektion arbeitet. |
| kein q/k-RMSNorm | **[Entscheidung]** Die Regel der Quelle, die RMSNorm-Nenner des Vorwärtslaufs festzuhalten, ist bei Pythia leer: Der Attention-Logit ist exakt bilinear in den Schreibvektoren, die Paarbeiträge summieren sich ohne Näherung zum zentrierten Logit (Test auf 1e-9). Bei Qwen3 werden die Nenner des Vorwärtslaufs des Ersatzmodells festgehalten. | Wörtliche Übernahme der Definition, wo sie greift. |
| native Q/K-Biases | **[Entscheidung]** Arm 1 bekommt keinen Bias (Rezept wörtlich: kein Decoder-Bias). Was der native Bias leistet, müssen dort Neuronen leisten. Arm 3 gibt ihn als gelernten statischen Vektor zurück, Start bei null. Die exakte Identitäts-Initialisierung faltet den nativen Bias in die Schwellen der ±-Neuronenpaare (funktionserhaltend). | So ist „Bias ja oder nein“ selbst eine Achse des Experiments (Arm 1 gegen Arm 3) und nicht stillschweigend entschieden. **[gemessen]** Der native Key-Bias ist ab Schicht 6 groß (mittlere Norm pro Head 10 bis 114 gegenüber 0,4 bis 1,7 beim Query-Bias) und liegt fast ganz in den 48 nicht rotierten Dimensionen. Dort verschiebt ein konstanter Key-Anteil alle Logits einer Query gleich und fällt im Softmax heraus. Wirksam ist ein konstanter Key-Anteil nur in den 16 rotierten Dimensionen (reiner Abstandsterm), ein konstanter Query-Anteil dagegen in allen 64 (er bevorzugt bestimmte Keys unabhängig von der Query). Der statische Bias aus Arm 3 hat auf der Key-Seite also 16 wirksame Dimensionen pro Head; die Kapazitätskontrolle zählt trotzdem alle 64, ist also nicht im Nachteil. Zahlen in der Quellenprüfung, Abschnitt 6. |
| Head-Dimension 64 | **[Entscheidung]** 128 Neuronen pro Head und Seite (das Doppelte der Head-Dimension, wie im Original 256 bei 128). | Vorgabe des Auftrags. Parameterverhältnis zu den nativen Q+K-Parametern: 16 · 2 · 128 · (1024 + 1 + 64) = 4 460 544 gegen 2 · (1024 · 1024 + 1024) = 2 099 200, also 212,5 %. Die Quelle nennt für Qwen3-1.7B 212,6 %; dieselbe Zählung ergibt dort 24 · 256 · (2048 + 1 + 128) / (2048 · 2048 + 2048 · 1024) = 212,6 %. |
| kein Key-Sharing | **[Entscheidung]** 16 Query-Heads und 16 Key-Heads mit je eigenen Neuronen. Bei Qwen3 (16 Query-Heads teilen 8 Key-Heads) gehören die Key-Neuronen dem Key-Head; Credit auf der Key-Seite wird dem Key-Head gutgeschrieben, den der Query-Head liest. | Folgt der Architektur des jeweiligen Modells. |
| paralleler Residualpfad | **[Entscheidung]** Ersetzt wird nur die Q/K-Seite der Attention; V, O, MLP und alle anderen Schichten bleiben eingefroren. „Attention-Output“ im Trainingsziel ist der Ausgang des Attention-Moduls nach der O-Projektion. | Entspricht „alles außer Q und K bleibt eingefroren“. |
| kein BOS-Token | **[Entscheidung]** Dokumente werden ohne Sondertokens tokenisiert; der Trainingsstrom ist wie bei Pythias eigenem Training gepackt, Dokumente sind durch `<|endoftext|>` getrennt. Position 0 eines Fensters ist der „Sink“ der Strong-Link-Definition (Schlüsselposition s > 0 zählt als Nicht-Sink). | Pythia wurde ohne BOS trainiert. Ob Goodfire bei Qwen3 ein BOS setzt, steht nicht in der Quelle **[Annahme: nein]**. |

## 2. Das Rezept: übernommen, offen, gefüllt

Übernommen **[Quelle]**: z = ReLU(Wx + b), q = g · Σ_a z_a D_a, kein Decoder-Bias, kein
linearer Skip, 2 × Head-Dimension Neuronen pro Head und Seite; Deckel als Hinge
ReLU(r_j − 0,07)² auf der Feuerrate jedes Neurons über den ganzen Batch, Straight-Through;
Initialisierung „Exact-Identity 2× Split-Sign ICA“ (FastICA auf den nativen Keys je
Key-Head ohne die ersten 16 Tokens, positive Schiefe, duale Basis für die Queries,
Vorzeichen-Paare, Schwellen am 93. Perzentil, Gain pro Head auf [0,8; 2,5] begrenzt);
K-Pinning (Standardisierung der Key-Voraktivierungen pro Neuron mit Batch-Statistik und
gleitendem Mittel, Momentum 0,05, beim Export in die Gewichte gefaltet); lokales
Trainingsziel für den Methodenvergleich (Attention-Muster und wertgewichteter
Attention-Output, ohne Next-Token-Logits); 100 M Trainingstokens; Lernratenplan „2 %
Warmup, Plateau bis 75 %, 1/√Schritt, am Ende (1 − √u)“.

| Offen in der Quelle | Gefüllt mit | Status |
|---|---|---|
| Koeffizient der Deckel-Loss | `cap_coef`, gewählt nach der vorab festgelegten Pilot-Regel (Präregistrierung, Abschnitt 9): unter den Einstellungen, bei denen der Deckel auf zurückgehaltenen Daten hält, die mit dem kleinsten zurückgehaltenen Trainingsziel | **[Annahme]**, Regel vorab fixiert |
| Zählregel für „feuert“ | Aktivierung > 0 | **[Annahme]**; die Quelle legt sie nahe (Schwelle am 93. Perzentil „so neurons start right at the target 7% firing rate“), schreibt sie aber nicht aus |
| Straight-Through-Ersatzgradient | Vorwärts die harte Rate; rückwärts fließt der Gradient nur in die Schwelle des Neurons, mit ∂r_j/∂b_j := 1 | **[Annahme]** |
| Summe oder Mittel über Neuronen | Summe über alle Neuronen der Schicht | **[Annahme]** |
| Form des lokalen Ziels | KL(natives Muster ‖ Ersatzmuster), gemittelt über Heads und Query-Positionen, plus normierter quadratischer Fehler des Attention-Outputs, Gewichte 1 : 1 | **[Annahme]** |
| Lernrate, Batchgröße | Batch 16 Sequenzen × 1 024 Tokens; Lernrate über `lr_scale` nach der Pilot-Regel | **[Annahme]**, Regel vorab fixiert |
| Optimierer | AdamW mit Rückprojektion der Encoder- und Decoder-Matrizen auf ihre anfängliche Frobenius-Norm pro Head (die Sphäre aus dem Rezept). NorMuonH ist nach der Beschreibung nachgebaut, aber nicht Standard | **[Entscheidung]**, Abweichung: Die Beschreibung von NorMuonH lässt Details offen (keine Lernrate, keine Referenzimplementierung). Ein Nachbau, der nicht prüfbar ist, wäre eine zweite Fehlerquelle neben der Fragestellung. Die Kalibrierung zeigt, ob AdamW in die Größenordnung von Tabelle 7 kommt. |
| Form des Gains | ein Skalar pro Head und Seite | **[Entscheidung]** Die Quelle schreibt d_a = g ⊙ D_a mit „per-head gains“; ob g Skalar oder Vektor ist, ist nicht entscheidbar. Die Funktionsklasse ist dieselbe, weil D frei auf seiner Sphäre liegt. |
| Trainingsdaten des Vergleichs in Abschnitt 7 | The Pile ohne die fünf urheberrechtlich heiklen Teilmengen, siehe Abschnitt 4 | **[Annahme]**; die Quelle nennt keinen Datensatz |
| Auswertungsdokumente | 200 zurückgehaltene Dokumente statt 24 | **[Entscheidung]** 24 Dokumente tragen kein Bootstrap über Dokumente. Für den Abgleich mit Tabelle 7 wird die Zahl starker Links auf 24 Dokumente umgerechnet. |

Eigene Zusätze, die die Funktion nicht ändern **[Entscheidung]**: Jedes Neuron wird so
skaliert, dass seine Voraktivierung auf den Kalibrier-Tokens Varianz 1 hat. Arme mit
dichtem Pfad und mit Zusatzneuronen starten funktionsgleich zu Arm 1 (Bias null,
Schreibmatrix des Pfads null, Decoder der Zusatzneuronen null). Alle Arme eines Seeds
teilen ICA-Basis, Kalibrier-Tokens und Datenreihenfolge, sie sind also gepaart.

## 3. Die Arme

| Arm | Definition | Rolle |
|---|---|---|
| A1 | Pro-Neuron-Deckel 7 % | Arm 1 des Auftrags, das Rezept der Quelle |
| A2 | kein Pro-Neuron-Deckel; Hinge auf der mittleren Feuerrate pro Head und Seite, Budget = die Rate, die A1 desselben Seeds auf zurückgehaltenem Text tatsächlich erreicht | Arm 2 |
| A3 | A1 plus gelernter statischer Vektor in q und in k | Arm 3 |
| A4r1, A4r2, A4r4, A4r8 | A3 plus lineare Abbildung vom Rang r vom Eingang nach q und nach k | Arm 4 |
| K0, K1, K2, K4, K8 | A1 mit 1, 2, 3, 5, 9 zusätzlichen gedeckelten Neuronen pro Head und Seite | Kapazitätskontrolle zu A3 und A4r |
| LIN | 128 lineare Einheiten ohne ReLU, zufälliger Start, kein Deckel | bekannte Antwort: muss KL nahe null erreichen |
| A1c5, A2c5 | wie A1 und A2 mit Deckel 5 % | Schwellenkontrolle |
| A2dense | wie A2, aber Start an der exakten Identität (alle Neuronen dicht), das Budget wird über die ersten 30 % der Schritte von der Anfangsrate auf den Zielwert gesenkt | Kontrolle auf Pfadabhängigkeit |

Kapazitätsrechnung (Pythia-410m, pro Head und Seite): Ein Neuron hat 1 024 + 1 + 64 = 1 089
Parameter. Der dichte Pfad vom Rang r hat 64 + r · (1 024 + 64) Parameter, also 64, 1 152,
2 240, 4 416, 8 768 für r = 0, 1, 2, 4, 8. Die Kontrollen bekommen die kleinste Zahl
ganzer Neuronen, die das abdeckt: 1, 2, 3, 5, 9 (jeweils weniger als ein Neuron mehr als
nötig, die Kontrolle ist also nie im Nachteil).

**Budget [Entscheidung]**: gemessen mit den exportierten (gefalteten) Gewichten von A1 auf
dem zurückgehaltenen Strom, pro Head und Seite. Die Hinge ist mit der Neuronenzahl
skaliert, damit pro Neuron derselbe Druck wirkt wie beim Pro-Neuron-Deckel. Ob A2 am Ende
tatsächlich gleich viele aktive Neuronen pro Token hat wie A1, ist eine eigene Kontrolle
(Budget-Parität).

**A2dense [Entscheidung, Zusatz zum Auftrag]**: A2 startet wie A1 mit allen Neuronen bei
7 %. Ob von dort Dauerfeuer entsteht, könnte an der Optimierung liegen und nicht am Ziel.
A2dense prüft denselben Arm vom anderen Ende. Die Präregistrierung legt fest, wie mit
beiden umgegangen wird.

## 4. Daten

- **[Quelle]** Die VPD-Arbeit sagt im Text nur „an uncopyrighted subset of The Pile“. Die
  Hugging-Face-Kennung steht im Code am Tag `vpd-paper` des Repos `goodfire-ai/param-decomp`:
  `danbraunai/pile-uncopyrighted-tok-shuffled` (öffentlich, abrufbar). Dieser Datensatz
  besteht aus gemischten 513-Token-Stücken ohne Dokumentgrenzen, tokenisiert mit
  `EleutherAI/gpt-neox-20b`. Er stammt über `danbraunai/pile-uncopyrighted` aus
  `monology/pile-uncopyrighted`, The Pile ohne Books3, BookCorpus2, OpenSubtitles,
  YTSubtitles und OWT2.
- **[Entscheidung]** Verwendet wird `monology/pile-uncopyrighted`, festgenagelt auf Revision
  `3be90335b66f24456a5d6659d9c8d208c0357119`: `val.jsonl.zst` für den Trainingspool,
  `test.jsonl.zst` für Auswertungsdokumente und den zurückgehaltenen Strom. Gründe: Es ist
  dieselbe urheberrechtsfreie Teilmenge, aber mit ganzen Dokumenten (nötig für Fenster von
  1 024 Tokens und verschobene Fenster), und es sind die ursprünglichen Validierungs- und
  Test-Dateien von The Pile, die getrennt von den Trainingsdateien liegen. VPDs eigener
  `val`-Split ist dagegen aus einer Trainingsdatei von The Pile geschnitten.
- **Einschränkung** „Ungesehen“ ist damit nicht garantiert: The Pile enthält Dubletten, und
  ein Prüfer fand für rund 1,6 % der Dokumente in `val` und `test` eine wortgleiche Kopie in
  drei der dreißig Trainingsdateien (nicht von mir wiederholt). Für die Fragestellung zählt
  das nicht, weil gemessen wird, wie treu der Ersatz dem nativen Modell auf demselben Text
  folgt, und nicht, wie gut Pythia generalisiert. Getrennt sein müssen Trainings- und
  Messtext der Neuronen; das prüft `prepare-data` und schreibt es ins Manifest.
- **[gemessen am 25.12.2026]** `val.jsonl.zst`: 179 996 Dokumente, 255,7 M Pythia-Tokens.
  `test.jsonl.zst`: 180 378 Dokumente, 254,3 M Tokens, davon 23 578 Dokumente mit
  mindestens 2 048 Tokens. 100 M Trainingstokens sind also ohne Wiederholung gedeckt.
- **[Entscheidung]** Drei getrennte Teile: Trainingspool (gepackter Strom, 97 656 Sequenzen
  zu 1 024 Tokens); 200 Auswertungsdokumente mit mindestens 2 048 Tokens, gespeichert ab
  ihrem ersten Token, gemessen in Fenstern ab Position 0, 512 und 1 024; zurückgehaltener
  Strom (256 Sequenzen, Dokumente nach dem letzten Auswertungsdokument) für alles, was
  nach dem Training angepasst wird (Budgets, Mittelwerte, Regressionen), damit nichts auf
  den Dokumenten angepasst wird, auf denen berichtet wird.
- **Einschränkung**: Dokumente mit mindestens 2 048 Tokens sind keine Zufallsstichprobe von
  The Pile (mehr PubMed Central, GitHub, FreeLaw, ArXiv). Die Zusammensetzung steht im
  Manifest des Pools.

## 5. Messung

Definitionen wörtlich nach der Quelle (Feuerrate, dicht ab 20 %, starker Link, zentrierter
Logit-Vorteil, Paarbeitrag, Credit, Cancellation, n80, Paaranteil, Next-Token-KL,
Attention-KL). Was die Quelle nicht festlegt **[Entscheidung]**:

- Gepoolte Größen gewichten jeden starken Link gleich; Größen pro Head nutzen nur dessen
  Links.
- KL wird in float64 aus Logits über `log_softmax` gerechnet, das Modell läuft bei jeder
  Messung in float32 ohne Autocast.
- **Rechengenauigkeit des Vorlaufs [Entscheidung, gemessen]**: Nur der eingefrorene Vorlauf
  bis zur Zielschicht läuft im Training mit verminderter Genauigkeit; Zielschicht, Ziele und
  Verluste sind immer float32. Bei Pythia ist das float16, die Genauigkeit, in der Pythia
  selbst trainiert wurde, und nicht BF16. Grund ist eine Messung an Pythia-410m (4 Dokumente
  zu 512 Tokens, Schichten 6, 8 und 12): Ein Vorlauf in BF16 verschiebt den Eingang der
  Zielschicht um 0,7 bis 0,9 % (relative Norm) und das native Attention-Muster um eine KL von
  3e-5 bis 6e-5 (einzelne Heads bis 1,3e-4); in float16 sind es 0,08 bis 0,10 % und 5e-7 bis
  8e-7. Die Verschiebung trifft alle Arme gleich, aber sie kostet in float16 nichts. Bei
  Qwen3 bleibt es bei BF16, dem Format, in dem das Modell veröffentlicht ist.
- Primäres Fenster ist Position 0 bis 1 023 des Dokuments. Frühe Positionen werden
  getrennt ausgewiesen: [0, 32), [32, 128), [128, 1 024).
- „Dicht“ wird mit den Feuerraten auf den Auswertungsdokumenten im primären Fenster
  bestimmt.

## 6. Zerlegung, Nachbarn, Paar oder Gleichlauf

- **Zerlegung [Entscheidung]**: Der Block der dichten Neuronen eines Heads und einer Seite
  wird ersetzt durch nichts, durch seinen Mittelwert, durch Mittelwert plus
  Reduced-Rank-Regression vom Rang 1, 2, 4, 8 auf den Schichteingang, dazu als Obergrenze
  die volle lineare Regression. Angepasst wird auf dem zurückgehaltenen Strom, gemessen
  auf den Auswertungsdokumenten. Schaden = KL(nativ ‖ verändert) − KL(nativ ‖ unverändert).
- **Nachbarn [Entscheidung]**: 40 Zufallsmengen sparsamer Neuronen desselben Heads mit
  gleichem Credit (Toleranz 10 %); dieselben Stufen, dieselben Maße. Wo keine passende
  Menge existiert, wird das ausgewiesen und nicht erzwungen.
- **Paar oder Gleichlauf [meine Lesart]**: Für eine Stichprobe starker Links und ihr
  stärkstes Neuronenpaar wird das Token an der Key-Position (und getrennt das an der
  Query-Position) durch ein anderes ersetzt, der Rest des Kontexts bleibt. Feuern beide
  Neuronen in mindestens der Hälfte der Ersetzungen trotzdem, gilt der Link als
  gemeinsamer Kontext. „Auslöser“ ist in dieser Lesart das Token an der Key-Position.
  Wenn du mit „Auslöser“ etwas anderes meinst, ist das die Stelle zum Umstellen.

## 7. Unterraumvergleich

Die Koordinaten von q und k sind zwischen getrennt trainierten Armen nicht vergleichbar,
nur die Logits sind es. Deshalb **[Entscheidung]**:

- Entscheidend ist der Vergleich im Funktionsraum: der Kosinus der zentrierten Logit-Karten,
  die der dichte Teil (Block aus Arm 2, Pfad aus Arm 4) auf denselben Dokumenten beiträgt,
  pro Head und Seed-Paar. Die Schwellen dafür stehen in der Präregistrierung.
- Lese-Unterraum: kanonische Korrelationen der Lese-Richtungen unter der Kovarianz des
  Schichteingangs (unabhängig von der Basis innerhalb des Unterraums). Berichtet, geht aber
  nicht in die Entscheidungsregel ein.
- Der Vergleich zwischen verschiedenen Heads steht als Bezugsgröße daneben. Als Nullhypothese
  taugt er nicht: Teilen alle Heads einer Schicht dieselbe allgemeine Karte, fiele ein Test
  gegen andere Heads durch, obwohl jeder Seed dasselbe findet.

## 8. Rechenbudget

Ungemessene Schätzung, siehe README. `dauerfeuer bench` misst den Durchsatz auf der
Ziel-GPU in wenigen Minuten und rechnet auf das Raster hoch.

## 9. Abweichungen vom Auftrag

| Abweichung | Grund |
|---|---|
| Repo heißt `dauegoodfire`, nicht `dauerfeuer-pythia` | Die Sitzung war bereits an dieses private Repo gebunden; ein zweites anzulegen hätte den Stand geteilt. |
| AdamW statt NorMuonH | siehe Abschnitt 2 |
| 200 statt 24 Auswertungsdokumente | Bootstrap über Dokumente braucht mehr als 24 Einheiten |
| zusätzliche Arme A2dense, A1c5, A2c5, K0, LIN | Kontrollen (Pfadabhängigkeit, Schwellen, Kapazität zu Arm 3, bekannte Antwort) |
| Daten aus `monology/pile-uncopyrighted` statt aus VPDs tokenisiertem Datensatz | siehe Abschnitt 4 |
| Die Quelle nennt auf der Key-Seite 26,9–97,3 % dichten Credit, der Auftrag 27–87 % | MOLT erreicht auf der Key-Seite 97,3 %; siehe Quellenprüfung |
