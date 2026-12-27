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
| native Q/K-Biases | **[Entscheidung]** Arm 1 bekommt keinen Bias (Rezept wörtlich: kein Decoder-Bias). Was der native Bias leistet, müssen dort Neuronen leisten. Arm 3 gibt ihn als gelernten statischen Vektor zurück, Start bei null. Die exakte Identitäts-Initialisierung faltet den nativen Bias in die Schwellen der ±-Neuronenpaare (funktionserhaltend). | So ist „Bias ja oder nein“ selbst eine Achse des Experiments (Arm 1 gegen Arm 3) und nicht stillschweigend entschieden. **[gemessen]** Der native Key-Bias ist ab Schicht 8 groß (mittlere Norm pro Head 11 bis 114 gegenüber 0,55 bis 1,8 beim Query-Bias; in Schicht 10 25 gegen 0,7) und liegt fast ganz in den 48 nicht rotierten Dimensionen. Dort verschiebt ein konstanter Key-Anteil alle Logits einer Query gleich und fällt im Softmax heraus. Wirksam ist ein konstanter Key-Anteil nur in den 16 rotierten Dimensionen (reiner Abstandsterm), ein konstanter Query-Anteil dagegen in allen 64 (er bevorzugt bestimmte Keys unabhängig von der Query). Der statische Bias aus Arm 3 hat auf der Key-Seite also 16 wirksame Dimensionen pro Head; die Kapazitätskontrolle zählt trotzdem alle 64, ist also nicht im Nachteil. Zahlen in der Quellenprüfung, Abschnitt 6. **[gemessen]** Der konstante, inhaltsunabhängige Anteil von q und k in den 16 rotierten Dimensionen stammt in Schicht 10 zum größten Teil nicht aus dem nativen Bias, sondern aus dem projizierten Mittelwert der normierten Eingabe, W·(γ ⊙ Mittel x̂), mit 85 bis 92 % seiner Länge (|Mittel x| / rms x = 0,43). Der native Bias macht 3 bis 8 % aus (Key bis 16 %, über 8 % nur in den Heads 0 und 3), der LayerNorm-Bias W·β 6 bis 11 %. In den Heads 1, 5, 10, 11 und 14 tragen die rotierten Dimensionen 94 bis 97 % der Varianz der zentrierten Logits; das Produkt der beiden konstanten Anteile allein erklärt dort R² = 0,63 bis 0,75, und ab Position 256 ändert sich der konstante Anteil um höchstens 3 %. Arm 3 lernt seinen statischen Vektor ab null und kann deshalb den ganzen konstanten Anteil übernehmen, nicht nur den nativen Bias; in Arm 1 müssen ihn Neuronen schreiben, die auf fast jedem Token feuern. Am Aufbau ändert das nichts. Skript und Ausgabe: `checks/charakterisierung/rope_konstante.py` und `rope_konstante.txt`. |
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
Attention-Output, ohne Next-Token-Logits); 100 M Trainingstokens. Den Lernratenplan
beschreibt die Quelle nur in Worten; die Lesart steht in der Tabelle.

| Offen in der Quelle | Gefüllt mit | Status |
|---|---|---|
| Lernratenplan | Die Quelle: „2% linear warmup, 75% flat plateau, 1/√step decay, and a final 25% (1 − √u) cooldown“. Die Anteile ergeben zusammen 102 %, und wie lange der Abfall mit 1/√Schritt vor dem Cooldown läuft, steht dort nicht. Gelesen als: 2 % Aufwärmen, flach bis 75 % der Schritte, danach √(0,75/f) · (1 − √u), mit f dem Anteil der Schritte und u dem Anteil der letzten 25 % (`dauerfeuer/optim.py`, `lr_factor`) | **[Annahme]** |
| Koeffizient der Deckel-Loss | `cap_coef`, gewählt nach der vorab festgelegten Pilot-Regel (Präregistrierung, Abschnitt 10): unter den Einstellungen, bei denen der Deckel auf zurückgehaltenen Daten hält, die mit dem kleinsten zurückgehaltenen Trainingsziel | **[Annahme]**, Regel vorab fixiert |
| Zählregel für „feuert“ | Aktivierung > 0 | **[Annahme]**; die Quelle legt sie nahe (Schwelle am 93. Perzentil „so neurons start right at the target 7% firing rate“), schreibt sie aber nicht aus |
| Straight-Through-Ersatzgradient | Vorwärts die harte Rate; rückwärts die Identität über die Voraktivierung: ∂r_j/∂pre_jt := 1/N für jeden der N Tokens des Batches. Auf einer Seite ohne Pinning erreicht der Gradient damit Schwelle und Gewichte (entlang des Batch-Mittels der Eingabe). Auf einer Seite mit Pinning (Keys) trägt die Schwelle allein den Gradienten | **[Annahme]**. Zur Seite mit Pinning: Das Pinning standardisiert die Voraktivierungen der Positionen ab 1 mit Mittel und Streuung des Batches; über diese Positionen ist das Mittel der Voraktivierung genau die Schwelle. Das Mittel über alle Positionen, die erste Fassung, gab den Gewichten deshalb nur von Position 0 einen Gradienten, entlang x₀ minus dem Batch-Mittel der übrigen Positionen. Das Training mit Batch-Statistik verbirgt die Folge, die gleitende Statistik der Auswertung zeigt sie: In der Prüfung von Welle 2 stiegen auf dem kleinen NeoX-Testmodell die Key-Raten auf dem zurückgehaltenen Strom mit dem Koeffizienten der Hinge, statt zu fallen (Test `test_a_larger_hinge_coefficient_does_not_raise_the_held_out_key_rates`). Seitdem trägt dort die Schwelle allein den Gradienten. Sondierung 4 (`checks/sondierung_deckel/README.md`) hat beide Fassungen der Key-Seite auf Pythia-410m geprüft, je mit Koeffizient 10 und 100. Die Query-Seite lief in allen vier Varianten wie heute, der Gradient erreicht dort Schwelle und Gewichte. Am Ende, auf dem ganzen zurückgehaltenen Strom, hielt Regel 1 des Piloten bei keiner Variante. Über dem 1,15-Fachen des Deckels lagen auf der Key-Seite mit der Schwelle allein 2,7 % (Koeffizient 10) und 2,2 % (Koeffizient 100) der Neuronen, mit dem Mittel über alle Positionen 3,3 und 1,5 %. Auf der Query-Seite waren es 1,2 bis 23,4 %. Dichte Neuronen gab es keine. Mit dem Mittel über alle Positionen fiel der Key-Anteil am Ende also mit dem größeren Koeffizienten, anders als auf dem Testmodell. Nur früh im Lauf, gemessen auf den ersten 16 Sequenzen des zurückgehaltenen Stroms, stiegen mit ihm die Key-Raten, mit dem größeren Koeffizienten stärker. Nach 50 Schritten waren 985 und 1 893 von 2 048 Key-Neuronen dicht (Koeffizient 10 und 100), mit der Schwelle allein 4 und 6. Ab Schritt 250 waren es mit dem Mittel über alle Positionen höchstens 2, mit der Schwelle allein höchstens 4. Die Präregistrierung nennt das Risiko, dass der Pilot keine Einstellung findet, bei der der Deckel hält (Abschnitt 14). Nach der vorab festgelegten Regel trägt auf der Key-Seite weiter die Schwelle allein den Gradienten. Zur Seite ohne Pinning: Die erste Fassung ließ ihn nur in die Schwelle fließen. Dann können die Gewichte den Versatz über den Mittelwert der Eingabe wieder aufbauen: In der Prüfung von Welle 1 lagen bei A1 auf dem kleinen NeoX-Testmodell am Ende 36 % der Query-Neuronen über dem 1,15-Fachen des Deckels, mit Koeffizient 10 wie 100. **[gemessen]** Auf Pythia-410m ebenso (Sondierung 1, Schicht 8, Lernrate ×3, sonst wie in der nächsten Zeile): Mit der Schwelle allein lagen nach 150 Schritten 21 % der Query-Neuronen über dem 1,15-Fachen des Deckels, 260 von 2 048 feuerten auf mindestens 20 % der Tokens. Bei den Keys ändert sich fast nichts, weil die Standardisierung den Mittelwert ohnehin abzieht. Die Identität allein lässt dafür die Query-Neuronen verstummen; dagegen hilft die Zentrierung in der nächsten Zeile. |
| Eingabe der Query-Neuronen | Jede Seite ohne Pinning liest x − c statt x: die Query-Neuronen aller Arme und beide Seiten der linearen Kontrolle LIN (ohne ReLU hat LIN kein Pinning). c ist fest: das Mittel der Kalibrierungseingaben, aus denen auch die Initialisierung rechnet. Beim Start übernimmt die Schwelle W c, die Funktion bleibt also gleich; der Export faltet c zurück in die Schwelle, die exportierten Neuronen haben die Form der Quelle, z = ReLU(W x + b). Für alle Arme gleich | **[Entscheidung]**, Abweichung vom Rezept, das nur die Keys zentriert (durch das K-Pinning). **[gemessen]** Die Eingabe der Schicht hat einen großen Mittelwert: \|Mittel von x\| / Effektivwert von x = 0,42 in Schicht 8 von Pythia-410m (0,41 in Schicht 10; `checks/charakterisierung/input_mean_ratio.txt`). Mit dem Straight-Through-Gradienten der Zeile davor wirkt die Hinge über dieses Mittel auf alle 1 024 Gewichte eines Neurons, und AdamW bewegt jedes Gewicht um etwa die Lernrate, gleich wie groß sein Gradient ist. Ein Schritt verschiebt die Voraktivierung so um die Lernrate mal die Summe der Beträge des Mittels über 1 024 Dimensionen, nicht um die Lernrate; das Momentum schießt über, Neuronen fallen weit unter den Deckel, und ein stummes Neuron bekommt aus dem Trainingsziel keinen Gradienten mehr. Sondierung 2 auf Pythia-410m (`checks/sondierung_deckel/cap_probe2.py`: CPU, Schicht 8, Seed 0, 2 Sequenzen zu 1 024 Tokens je Schritt aus 64 Trainingssequenzen, 240 Schritte mit dem Lernratenplan, Koeffizient 10, Raten auf 6 zurückgehaltenen Sequenzen): Ohne Zentrierung feuerten bei Lernrate ×1 nach 20 Schritten 67 % der Query-Neuronen auf weniger als 1 % der Tokens, nach 240 Schritten 65 % (19 % nie); mittlere Rate 1,4 % statt 7 %, Muster-Loss über die letzten 20 Schritte 2,07. Mit Zentrierung: 3,6 % unter 1 %, keines stumm, mittlere Rate 5,0 %, Muster-Loss 1,73. Bei Lernrate ×3 hilft die Zentrierung nur teilweise (30 % unter 1 %, 5 % stumm, Muster-Loss 2,47); die Pilot-Regel wählt die Lernrate ohnehin nach dem Trainingsziel. Die Budget-Arme kollabieren auch ohne Zentrierung nicht, aber die Zentrierung bremst sie: Ohne Zentrierung stieg die höchste Query-Rate von A2 stetig (0,25 beim Start, 0,44 nach 40, 0,79 nach 100, 0,94 nach 240 Schritten), mit Zentrierung blieb sie flach zwischen 0,25 und 0,44 (0,41 nach 240 Schritten); dicht waren am Ende 60 gegen 50 Neuronen. Der Muster-Loss lag ohne Zentrierung ab Schritt 100 niedriger, ab Schritt 140 um 2 bis 10 % (am Ende 1,12 gegen 1,23; ein Seed, kurzer Lauf). Der Grund ist derselbe Mechanismus: Ohne Zentrierung verschiebt jeder Schritt den Versatz eines Neurons über die Gewichte um bis zu etwa 228 Lernraten, in jedem Batch in dieselbe Richtung, und die Schritte addieren sich. Mit Zentrierung bleibt über die Gewichte die Abweichung des Batch-Mittels von c. Sie ist je Batch nicht klein (Schicht 8, Batches zu 4 × 1 024 Tokens: das 0,4- bis 0,6-Fache der Summe ohne Zentrierung), ihre Richtung wechselt aber zum Teil von Batch zu Batch (über sechs Batches gemittelt bleibt eine Summe der Beträge von 81, ohne Zentrierung 213; c dort aus 12 Sequenzen, im Lauf aus 128). Eine anhaltende Verschiebung über die Gewichte ist damit langsamer als ohne Zentrierung; wie sie sich auf Gewichte und Schwelle verteilt, ist nicht gemessen. Sondierung 3 (Schicht 10, 1 220 Schritte, die Länge des Piloten; `checks/sondierung_deckel/README.md`) hat das nicht ausgeräumt: Zentriert bildet A2 ähnlich viele dichte Neuronen wie ohne Zentrierung (ab 20 %: 56 gegen 49), aber keines, das auf der Hälfte der Tokens oder mehr feuert (ohne Zentrierung 21), und sein Treue-Fehler auf den Trainings-Batches liegt am Ende 48 % höher (0,783 gegen 0,530); eine zehnfache Lernrate der Schwellen ändert daran wenig (0,757, +43 %), und mit ihr verstummt A1 nicht. Keine Variante erfüllte die vorab festgelegten Kriterien. Nach der vorab festgelegten Regel entscheidet Erik; bis dahin bleibt die Zentrierung, und die Präregistrierung nennt das Risiko (Abschnitte 2, 13 und 14). Die Zentrierung gilt trotzdem für alle Arme, damit sich die Arme nur in Deckel, Budget und Pfad unterscheiden. Auf einer Key-Seite mit Pinning ändert sie nichts, weil das Pinning den Batch-Mittelwert abzieht; dort bleibt c null. Die Keys von LIN lesen x − c wie die Queries. |
| Rezept B (ab 27.12.2026) | Drei Einstellungen in `train`: Die Feuerraten-Hinges erreichen auf beiden Seiten nur die Schwelle (`hinge_carrier: threshold`); die Schwellen der ReLU-Arme lernen in einer eigenen Gruppe mit 1e-2 mal dem Lernraten-Faktor des Piloten (`lr_threshold`); die Deckel-Hinge zielt auf 7 % / 1,15 ≈ 6,09 % (`cap_margin`). Geprüft wird weiter am Deckel von 7 % (Regel 1, Kalibrierung, alle Messungen). Für alle Arme gleich | **[Entscheidung]** Eriks über die Blocker der Vorstufen, Abweichung vom Rezept der Quelle und von Abschnitt 2 der Präregistrierung; die Werte 1e-2 und 1,15 sind **[Annahme]**. Gründe und Zahlen in `docs/nachtrag.md` (27.12.2026), die Prüfung auf Pythia-410m in `checks/sondierung_deckel/README.md` (Läufe 5 bis 7: B hält Regel 1 und hat einen kleineren Treue-Fehler als dasselbe Rezept mit dem alten Träger, die Query-Seite verstummt dabei). Die beiden Zeilen darüber beschreiben den Träger vor dieser Änderung; ohne die drei Einstellungen rechnet der Code weiter so. |
| Rezept C (ab 27.12.2026) | Jeder ReLU-Arm pinnt auch seine Query-Seite (`q_pin: true`): Standardisierung der Query-Voraktivierungen je Neuron mit Batch-Statistik im Training und gleitendem Mittel in Auswertung und Export, wie das K-Pinning der Keys. Die Hinges erreichen dort nur die Schwelle; die Zentrierung gilt nur noch für LIN. Rezept B bleibt. Für alle Arme gleich, LIN ausgenommen | **[Entscheidung]** unter Eriks Entscheidung vom 27.12.2026, Abweichung vom Rezept der Quelle (sie pinnt nur die Keys) und von Abschnitt 2 der Präregistrierung. Grund: Die Kalibrierung mit Rezept B ist an n80 verfehlt (25 gegen 322), 3 564 von 4 096 Query-Neuronen feuerten auf keinem Token der Auswertung, von den gepinnten 2 048 Key-Neuronen 33. Dass fehlendes Pinning die Ursache ist, ist **[Annahme]**. Zahlen und die vorab festgelegte Regel in `docs/nachtrag.md` (27.12.2026). Die Zeile „Eingabe der Query-Neuronen“ beschreibt die Queries vor dieser Änderung. |
| Summe oder Mittel über Neuronen | Summe über alle Neuronen der Schicht | **[Annahme]** |
| Form des lokalen Ziels | KL(natives Muster ‖ Ersatzmuster), gemittelt über Heads und Query-Positionen, plus normierter quadratischer Fehler des Attention-Outputs, Gewichte 1 : 1 | **[Annahme]** |
| Lernrate, Batchgröße | Batch 16 Sequenzen × 1 024 Tokens; Lernrate über `lr_scale` nach der Pilot-Regel | **[Annahme]**, Regel vorab fixiert |
| Optimierer | AdamW mit Rückprojektion der Encoder- und Decoder-Matrizen auf ihre anfängliche Frobenius-Norm pro Head (die Sphäre aus dem Rezept). NorMuonH ist nach der Beschreibung nachgebaut, aber nicht Standard | **[Entscheidung]**, Abweichung: Die Beschreibung von NorMuonH lässt Details offen (keine Lernrate, keine Referenzimplementierung). Ein Nachbau, der nicht prüfbar ist, wäre eine zweite Fehlerquelle neben der Fragestellung. Die Kalibrierung zeigt, ob AdamW in die Größenordnung von Tabelle 7 kommt. |
| Form des Gains | ein Skalar pro Head und Seite | **[Entscheidung]** Die Quelle schreibt d_a = g ⊙ D_a mit „per-head gains“; ob g Skalar oder Vektor ist, ist nicht entscheidbar. Die Funktionsklasse ist dieselbe, weil D frei auf seiner Sphäre liegt. |
| Trainingsdaten des Vergleichs in Abschnitt 7 | The Pile ohne die fünf urheberrechtlich heiklen Teilmengen, siehe Abschnitt 4 | **[Annahme]**; die Quelle nennt keinen Datensatz |
| Auswertungsdokumente | 200 zurückgehaltene Dokumente statt 24 | **[Entscheidung]** 24 Dokumente tragen kein Bootstrap über Dokumente. Für den Abgleich mit Tabelle 7 wird die Zahl starker Links auf 24 Dokumente umgerechnet. |
| Zählweise der Schicht bei Qwen3 („layer 12“) | ab 0 gezählt | **[Annahme]**; die Quelle nennt die Zählweise nicht |

**Pilot in zwei Stufen [Entscheidung]**: Lernraten-Faktor und Koeffizient der Hinge werden
auf einem Raster von 3 × 3 Einstellungen bei 20 % des Trainingsumfangs gewählt. Die
Budget-Arme laufen erst, wenn der Deckel-Arm gewählt ist, und nehmen alle dessen Budget.
Nähme jeder Budget-Arm das Budget des Deckel-Arms seiner eigenen Einstellung, hätte die
Einstellung mit dem schwächsten Deckel das lockerste Budget und damit das kleinste
Trainingsziel; die Wahl nach dem kleinsten Trainingsziel fiele dann auf sie, aus dem falschen
Grund. Budget-Arme dürfen eine andere Einstellung bekommen als die Arme mit
Pro-Neuron-Deckel: Ein gemeinsamer Wert könnte A2 schlechter trainieren als A1 und die Lücke
verkleinern.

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
skaliert, damit pro Neuron derselbe Druck wirkt wie beim Pro-Neuron-Deckel. Sie wirkt in
beide Richtungen, m · (r̄_h − Budget_h)², und hält die mittlere Rate am Budget. Der Auftrag
sagt „darf höchstens so hoch sein“, damit beide Arme pro Token gleich viele aktive Neuronen
haben. Eine einseitige Hinge erreicht diesen Zweck nicht: Liegt die Rate einmal unter dem
Budget, holt sie nichts zurück, und das Rauschen des Trainings drückt sie mit der Zeit nach
unten. In der Prüfung von Welle 1 endeten die Budget-Arme auf den kleinen Testmodellen bei
57 bis 74 % ihres Budgets. A2 hätte dann weniger aktive Neuronen als A1, und KL(A1) − KL(A2)
unterschätzte den Preis des Deckels. Die einseitige Form ist in `losses.budget_hinge`
erhalten (`two_sided=False`) und lässt sich für alle Budget-Arme mit einer Zeile der
Konfiguration wählen. Ob A2 am Ende tatsächlich gleich viele aktive Neuronen pro Token hat
wie A1, bleibt eine eigene Kontrolle (Budget-Parität, und für „widerlegt“ bei E2 mindestens
95 %).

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
  Messtext der Neuronen; das prüft `prepare-data` und schreibt es ins Manifest (Schlüssel
  `text_separation`). Ausgelassen werden wortgleiche Kopien ganzer Dokumente (eines
  Dokuments des Trainingspools oder eines schon gewählten Auswertungs- oder Strom-Dokuments).
  Im Pool von Pythia-410m (Format 2) sind das fünf Dokumente aus `test.jsonl.zst`, alle Kopien
  eines Trainingsdokuments: Nummer 32 (426 Pythia-Tokens), 597 (1), 1 960 (43), 3 175 (1) und
  3 178 (3 092). Die ersten beiden liegen vor dem letzten Auswertungsdokument; Nummer 3 178
  wäre sonst ein Dokument des zurückgehaltenen Stroms geworden, an seine Stelle tritt das
  nächste. **[gemessen, Manifest]** Teilweise Überschneidungen werden nicht ausgelassen, aber
  festgehalten (Schlüssel `eval_train_overlap`, 64-Bit-Hashes aller Folgen von 50 Tokens): 15
  der 200 Auswertungsdokumente teilen mindestens eine Folge von 50 Tokens mit dem
  Trainingspool, 7 davon eine von mindestens 100. Die längste umfasst 394 Tokens (Nummer 390,
  GitHub, Lizenztext); unter den sechs längsten sind fünf GitHub-Dokumente. Die Auswertung
  zeigt KN und KA ohne diese Dokumente explorativ.
- **[gemessen am 25.12.2026]** `val.jsonl.zst`: 179 996 Dokumente, 255,7 M Pythia-Tokens.
  `test.jsonl.zst`: 180 378 Dokumente, 254,3 M Tokens, davon 23 578 Dokumente mit
  mindestens 2 048 Tokens. 100 M Trainingstokens sind also ohne Wiederholung gedeckt.
- **[Entscheidung]** Drei getrennte Teile: Trainingspool (gepackter Strom, 97 656 Sequenzen
  zu 1 024 Tokens); 200 Auswertungsdokumente mit mindestens 2 048 Tokens, gespeichert ab
  ihrem ersten Token, gemessen in Fenstern ab Position 0, 512 und 1 024; zurückgehaltener
  Strom (256 Sequenzen) für alles, was nach dem Training angepasst wird (Budgets,
  Mittelwerte, Regressionen), damit nichts auf den Dokumenten angepasst wird, auf denen
  berichtet wird.
- **Zurückgehaltener Strom [Entscheidung, geändert nach der Prüfung in Welle 1]**: die
  nächsten 256 Dokumente mit mindestens 2 048 Tokens nach dem letzten Auswertungsdokument,
  von jedem die ersten 1 024 Tokens, also dieselbe Auswahlregel und dasselbe Format wie das
  primäre Fenster der Auswertungsdokumente. Die erste Fassung packte die 149 Dokumente nach
  dem letzten Auswertungsdokument zu einem Strom. Die Prüfung der Daten fand: Ein einziges
  Buch aus PG-19/Gutenberg (Dokument 1 451) lieferte 69 397 der 262 144 Tokens (26,5 %), die
  fünf größten Dokumente 45,3 %, die effektive Zahl der Dokumente war 11,6. Unter den 200
  Auswertungsdokumenten ist kein Gutenberg-Dokument. Mittelwerte und Regressionen der
  Zerlegung wären also auf anderem Text angepasst worden als dem, auf dem sie gemessen
  werden, und in Fenstern, die mitten im Dokument beginnen. Das hätte den Restschaden
  der Ersatzstufen erhöht und E4 zum Nein verschoben, aus einem Grund, der nur im
  Messaufbau liegt.
- **[gemessen am 25.12.2026, aus den Manifesten]** Pythia-410m: Trainingspool aus den ersten
  70 554 Dokumenten von `val.jsonl.zst`; die 200 Auswertungsdokumente liegen unter den ersten
  1 385 Dokumenten von `test.jsonl.zst`. Qwen3-1.7B (anderer Tokenizer): Trainingspool aus
  den ersten 69 865 Dokumenten, Auswertungsdokumente unter den ersten 1 406. Neuer
  zurückgehaltener Strom bei Pythia-410m: Nummer 1 386 bis 3 490 von `test.jsonl.zst` (2 106
  Dokumente gelesen, 256 gewählt, 2 074 bis 124 750 Tokens, Median 4 542,5); jedes Dokument
  liefert 1/256 der Tokens. Zwei der 256 Dokumente stammen aus Gutenberg (Nummer 1 451 und
  1 584). Die Zusammensetzung nach Teilmengen unterscheidet sich nicht erkennbar von der der
  Auswertungsdokumente (Chi-Quadrat 12,1 bei 12 Freiheitsgraden, p = 0,44, nachgerechnet
  aus den Häufigkeiten im Manifest). Qwen3-1.7B: Strom aus Nummer 1 414 bis
  3 608 (2 203 Dokumente nach dem letzten Auswertungsdokument gelesen); dieselben fünf
  Dokumente werden als Kopien ausgelassen; 11 der 200 Auswertungsdokumente teilen eine Folge
  von mindestens 50 Tokens mit dem Trainingspool, die längste 372 Tokens (Nummer 390).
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
- **Selbstprüfung des Adapters [Entscheidung, gemessen]**: Bewertet werden drei Teile. (1) Der
  nachgebaute Attention-Block gibt mit den nativen Queries und Keys die Ausgabe der Bibliothek
  wieder (relative Abweichung unter 2e-4). (2) Die Ausgabe der Bibliothek selbst, an derselben
  Stelle wieder eingehängt, lässt die Logits unverändert (unter 2e-4; gemessen: bitgleich).
  (3) Mit dem nachgebauten Block eingehängt liegt die Next-Token-KL unter 1e-6. Die frühere
  Fassung verlangte stattdessen, dass die Logits mit dem nachgebauten Block um weniger als
  2e-4 abweichen. Bei Qwen3-1.7B, Schicht 12, waren es 3e-6. Bei Pythia-410m ist das mit
  float32 für keine Rechnung erreichbar, die nicht bitgleich mit der Bibliothek ist. Die
  Messung (zwei Auswertungsdokumente zu 1 024 Tokens) zeigt, warum:

  | Schicht | Attention-Ausgabe | Logits, nachgebaut | KN, nachgebaut | Logits, Rauschen gleicher Stärke | KN, Rauschen |
  |---|---|---|---|---|---|
  | 6 | 8,3e-6 | 5,0e-3 | 6,3e-9 | 4,8e-3 bis 4,9e-3 | 5,9e-9 bis 6,0e-9 |
  | 8 | 6,7e-6 | 5,8e-3 | 6,1e-9 | 5,7e-3 bis 7,6e-3 | 5,8e-9 bis 6,2e-9 |
  | 12 | 5,6e-6 | 5,6e-3 | 6,1e-9 | 5,0e-3 bis 5,1e-3 | 5,8e-9 bis 5,9e-9 |
  | 17 | 6,8e-6 | 7,0e-3 | 4,6e-9 | 4,5e-3 bis 5,9e-3 | 4,6e-9 bis 4,7e-9 |

  Angegeben ist jeweils die größte Abweichung relativ zum mittleren Betrag. „Rauschen gleicher
  Stärke“ heißt: Auf die Ausgabe der Bibliothek kommt Gaußsches Rauschen mit dem RMS des
  Unterschieds zwischen nachgebautem Block und Bibliothek, zwei Ziehungen. Ein Unterschied in
  der Größe der float32-Rundung wird von den folgenden Schichten auf 5e-3 bis 7e-3 der Logits
  verstärkt, ganz gleich, woher er kommt. Die relative Logit-Abweichung misst also die
  Empfindlichkeit des Modells, nicht den Adapter. Sie wird mit dem Rauschvergleich berichtet
  (`selfcheck.json`). Die Schranke 1e-6 für KN ist dieselbe wie bei der bekannten Antwort
  „exakt“. Ein Fehler im Block oder im Einhängen fällt in Teil 1 oder 2 auf; die Tests prüfen,
  dass jeder Teil allein anschlägt. Der erste Versuch der frühen Charakterisierung brach an der
  alten Fassung ab (Schicht 8, Logits 5,8e-3, KN 6e-9).
- **Anteil, den der relative Abstand erklärt [Entscheidung, gemessen]**: Modell
  Logit(t, s) = f(t − s) + g(t), angepasst an die je Query zentrierten Logits, über Dokumente
  zweifach kreuzvalidiert (`measure.cell_gram`, `measure.cv_r2_cells`). Die erste Fassung
  passte „ein Mittelwert je Abstand“ direkt an die zentrierten Logits an. Das Zentrieren zieht
  aber von jedem Abstandsprofil seinen Mittelwert über die Schlüssel der Query ab, und dieser
  hängt von t ab. Ein Head, dessen Logits nur vom Abstand abhängen, bekam deshalb weniger
  als 1, je breiter sein Profil, desto weniger. Gemessen mit T = 256, Query-Positionen ab 32,
  ohne Rauschen: Vorgänger-Token 0,998; 5·exp(−d/20) 0,908; 5·exp(−d/200) 0,780;
  −0,01·d 0,769; −log(1 + d) 0,849. Mit der Konstante je Query ergeben alle 1,000000.
  Reines Rauschen ergibt −0,003, eine Hälfte Abstandsprofil und eine Hälfte Rauschen 0,50.
  Die Tests rechnen das Verfahren gegen eine explizite Kleinste-Quadrate-Lösung nach
  (`tests/test_distance_model.py`). Ohne die Korrektur hätte die Schichtwahl breite
  Positions-Heads seltener als positionell gezählt. Die Charakterisierung wurde mit der
  korrigierten Fassung neu gestartet.
- **Inhaltliche Heads [Entscheidung]**: Ein Head zählt als inhaltlich, wenn Abstand und
  absolute Schlüsselposition zusammen höchstens 10 % erklären (Modell f(t − s) + a(s) + g(t)).
  Grund aus der Prüfung der Charakterisierung in Welle 1: Ein Head, der auf Schlüssel 1 schaut,
  hat ein Abstands-R² von 0,007, einer, der auf die Schlüssel 1 bis 4 schaut, 0,021. Nach dem
  Abstands-R² allein zählten solche Senken-Heads als inhaltlich und verschöben die Schichtwahl
  zu Schichten mit vielen Senken. Bekannte Antworten in `tests/test_distance_model.py`: ein
  Head mit fester Schlüsselposition hat Abstands-R² unter 0,1 und R²_pos = 1, reines Rauschen
  R²_pos nahe 0. Weil beide R² kreuzvalidiert sind, kann das größere Modell etwas weniger
  erklären als das kleinere. In der Charakterisierung liegt bei sieben Heads R² knapp über
  0,10 (0,100 bis 0,107) und R²_pos knapp darunter. Die Lesart, die zusätzlich R² ≤ 0,10
  verlangt, wählt dieselbe Schicht mit denselben Heads (`docs/charakterisierung.md`). Die
  Charakterisierung schreibt außerdem ihre Rohstatistiken
  (Summen je Abstand und je Schlüsselposition, Quadratsummen, Dokumente je Teil), damit jede
  spätere Änderung dieses Modells ohne neuen Modelllauf nachgerechnet werden kann.
- **Gewählte Schicht [gemessen, nach vorab festgelegter Regel]**: Schicht 10. Sie hat 5
  positionelle, 5 inhaltliche und 6 gemischte Heads. Die nächste Kandidatin ist Schicht 11
  mit min = 4. Bis dahin war Schicht 8 als Platzhalter in den Konfigurationen eingetragen;
  die Sondierungen zum Deckel liefen dort. Den Grund für die zentrierte Query-Eingabe gibt es
  in Schicht 10 genauso: \|Mittel von x\| / Effektivwert 0,41, in Schicht 8 0,42. Bericht:
  `docs/charakterisierung.md`.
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
  Für die Bedingungen werden die Blöcke aller Heads auf beiden Seiten zugleich ersetzt; nur
  die Query-Seite und nur die Key-Seite werden daneben berichtet.
- **Nachbarn [Entscheidung]**: 40 Ziehungen je Seed; eine Ziehung besteht aus je einer
  Zufallsmenge sparsamer Neuronen für jeden dichten Block (gleicher Head, gleiche Seite);
  dieselben Stufen, dieselben Maße. Ziel-Credit ist der Credit des Blocks, höchstens aber der
  halbe Credit der sparsamen Neuronen des Heads, Toleranz 10 %. Die Obergrenze sorgt dafür,
  dass noch zufällig gezogen wird: Eine Menge mit fast dem ganzen sparsamen Credit wäre fast
  immer dieselbe. Gleicher Credit wie der Block ist damit nur möglich, solange der Block
  höchstens ein Drittel des Credits seines Heads trägt; die Quelle berichtet ohne Deckel
  dichte Anteile bis 97 %. Darüber ist die Vergleichsmenge kleiner als der Block. Das
  erreichte Verhältnis wird je Block ausgewiesen. Ein Block, für den in weniger als der
  Hälfte der Ziehungen eine Menge im Toleranzband gefunden wird, hat keine Vergleichsmenge.
  Gezogen wird in zufälliger Reihenfolge, bis der Credit das Ziel erreicht, und genommen wird
  die Menge, die dem Ziel am nächsten liegt. Die erste Fassung hörte auf, sobald der Credit in
  das Toleranzband eintrat. Damit lagen die Mengen im Mittel 6 bis 10 % unter dem Ziel (Prüfung
  der Zerlegung in Welle 1), was die Nachbarn systematisch harmloser gemacht hätte. Neuronen,
  die auf den Dokumenten nie feuern, sind keine Kandidaten: Ihr Entfernen ändert nichts und
  bläht nur die Mengen auf. Neuronen ohne Credit, die feuern, bleiben Kandidaten, ihre Zahl
  wird je Menge ausgewiesen. Dass der Restschaden einer kleineren
  Menge vergleichbar bleibt, ist eine **[Annahme]**: Verglichen wird der Restschaden relativ
  zum eigenen Entfernungsschaden.
- **Paar oder Gleichlauf [meine Lesart]**: Für eine Stichprobe starker Links und ihr
  stärkstes Neuronenpaar wird das Token an der Key-Position durch ein anderes ersetzt, der
  Rest des Kontexts bleibt (als Zusatz, ohne Einfluss auf den Befund, wird getrennt auch das
  Token an der Query-Position ersetzt und berichtet). Feuern beide
  Neuronen in mindestens der Hälfte der Ersetzungen trotzdem, gilt der Link als
  gemeinsamer Kontext. „Auslöser“ ist in dieser Lesart das Token an der Key-Position.
  Wenn du mit „Auslöser“ etwas anderes meinst, ist das die Stelle zum Umstellen.

## 7. Unterraumvergleich

Die Koordinaten von q und k sind zwischen getrennt trainierten Armen nicht vergleichbar,
nur die Logits sind es. Deshalb **[Entscheidung]**:

- Entscheidend ist der Vergleich im Funktionsraum: Was trägt der dichte Teil (Block aus
  Arm 2, Pfad aus Arm 3 oder 4) auf denselben Dokumenten zu den Attention-Logits bei? Die
  Größe F ist eine Korrelation dieser Beiträge zwischen zwei Seeds. Gemittelt wird über die
  Schlüsselpositionen mit dem nativen Attention-Muster als Gewicht, zentriert wird unter
  demselben Gewicht, summiert über Query-Positionen und über die 16 Heads. Grund für das
  Gewicht: Eine kleine Änderung δ der Logits ändert die Attention-KL in zweiter Ordnung um
  die halbe Varianz von δ unter dem Attention-Muster. F misst also Übereinstimmung in genau
  der Metrik, in der die Attention-KL Abweichungen zählt; ein ungewichteter Kosinus würde von
  Schlüsselpositionen bestimmt, auf die der Head nie schaut. Grund für die Summe über Heads:
  Ein Head mit kleinem dichtem Teil soll wenig zählen, ohne dass es eine Schwelle dafür
  braucht.
- F hat zwei bekannte Antworten. Der Beitrag aller Neuronen und des Pfads zusammen (F_voll)
  muss zwischen Seeds hoch sein, weil alle Seeds dasselbe native Muster nachbilden; sonst
  misst F nicht, was es soll, und kann nichts widerlegen. Und Zufallsmengen sparsamer
  Neuronen (Nachbarn) geben den Wert, den ein beliebiger Teil derselben Größe erreicht.
- Lese-Unterraum: kanonische Korrelationen der Lese-Richtungen unter der Kovarianz des
  Schichteingangs (unabhängig von der Basis innerhalb des Unterraums). Berichtet, geht aber
  nicht in die Entscheidungsregel ein.
- Der Vergleich zwischen verschiedenen Heads steht als Bezugsgröße daneben. Als Nullhypothese
  taugt er nicht: Teilen alle Heads einer Schicht dieselbe allgemeine Karte, fiele ein Test
  gegen andere Heads durch, obwohl jeder Seed dasselbe findet.

## 8. Rechenbudget

Ungemessene Schätzung, siehe Präregistrierung, Abschnitt 12. `dauerfeuer bench` misst den
Durchsatz auf der Ziel-GPU in wenigen Minuten und rechnet die Trainingsstunden je Seed hoch
(`hours_phase1_per_seed`, `hours_phase2_per_seed`; ohne Kalibrierung, ICA, Prüfpunkte und
Auswertung). Die Hochrechnung, an der die Kürzung hängt, ist ihre Summe über die geplanten
Seeds (Präregistrierung, Abschnitt 12).

## 9. Statistik und Entscheidungsregel

Die Regeln stehen in der Präregistrierung (Abschnitte 4 bis 7). Hier die Gründe, soweit sie
auf eigenen Rechnungen beruhen. Die Zahlen sind Simulationen mit normalverteiltem
Seed-Rauschen oder lognormal verteilten Dokumentwerten und gelten nur unter diesen Annahmen.
Die Skripte für das Seed-Kriterium und die Linearität der Nachbarn liegen in
`checks/statistik/`, die Kennlinie in `checks/kennlinie/`; die Skripte für den p-Wert liegen
nicht im Repo.

- **Seed-Kriterium [Entscheidung]**: Der Wortlaut des Auftrags („übersteigt die Streuung
  zwischen Seeds desselben Arms“) ist bei drei Seeds ohne wahren Unterschied in etwa 29 % der
  Vergleiche erfüllt (zweiseitig; `checks/statistik/seed_kriterium.py`). Mit gleichem
  Vorzeichen in jedem Seed und gepaartem t-Test auf dem 5-%-Niveau sind es etwa 4,2 %. Der Preis ist Macht: Einen
  Unterschied von 3 Seed-Standardabweichungen erkennt das Kriterium mit drei Seeds in 51 %
  der Fälle, einen von 5 in 85 %; mit fünf Seeds in 90 % und über 99 %.
- **p-Wert [Entscheidung]**: Der größere aus Perzentil-p-Wert und Bootstrap-t-p-Wert. Holm
  über 52 Tests verlangt an der ersten Stufe zweiseitige p-Werte unter 9,6 · 10⁻⁴, also
  4,8 · 10⁻⁴ je Richtung. So weit im Rand ist der Perzentil-p-Wert bei
  schiefen Dokumentwerten zu großzügig (bis 189 statt 4,8 von 10 000 bei lognormalen Werten
  mit σ = 1,5), der Bootstrap-t-p-Wert bei Quotienten mit schwachem Nenner (bis 678 von
  10 000). Der größere von beiden blieb in allen geprüften Fällen bei höchstens 60 von
  10 000.
- **Kleinster relevanter Effekt [Entscheidung]**: 10 %. Die Budget-Parität duldet auf dem
  zurückgehaltenen Strom bis zu 2 % mehr aktive Neuronen; nach Tabelle 7 der Quelle (Schritt
  von 5 % auf 7 % Deckel) ist das etwa 1 % KL wert. Eine Lücke soll deutlich darüber liegen,
  bevor sie ein Ja trägt. Auf den Auswertungsdokumenten duldet die Messkette 10 % mehr, etwa
  5 % KL; deshalb ist E2 nur erfüllt, wenn A2 dort höchstens 105 % der aktiven Neuronen von
  A1 hat (Präregistrierung, Abschnitte 5 und 8).
- **„Nicht gezeigt“ ist kein Nein [Entscheidung]**: Bei drei Seeds verfehlt das
  Seed-Kriterium auch große Effekte oft. Ein Nein allein daraus wäre ein Ergebnis des
  Messaufbaus. Deshalb verlangt jedes Nein eine belegte Verneinung, und deshalb gibt es
  einen dritten Zustand.
- **Eigene Seed-Klauseln in zwei Zeilen [Entscheidung]**: „In jedem Seed“ für jede einzelne
  belegte Aussage machte ein Nein über E3 oder die Kapazität fast unerreichbar, weil dort
  viele Aussagen zugleich gelten müssen (fünf Ränge, zwei Maße, drei Seeds). E3 verlangt die
  Klausel deshalb nur für den Arm mit dem größten Rang, die Kapazität nur, dass in keinem
  Seed ein Vorsprung die halbe Lücke erreicht.
- **Familie mit fester Größe [Entscheidung]**: Die Holm-Korrektur rechnet immer mit der
  geplanten Zahl von Tests. Gekürzte oder nicht rechenbare Tests bleiben in der Familie. So
  macht eine Kürzung die übrigen Tests nie leichter.
- **Linearität der Nachbarn [gerechnet]**: Für eine normalverteilte Voraktivierung bleibt
  nach Mittelwert und bester linearer Näherung bei 7 % Feuerrate 76 % des Entfernungseffekts
  übrig, bei 20 % 51 %, bei 50 % 18 %, bei 80 % 3 %; unter 10 % erst ab etwa 63 %
  (`checks/statistik/linearitaet.py`). Ein Neuron, das oft feuert, ist schon
  deshalb besser linear zu nähern. Der Vergleich mit den Nachbarn ist für die Ersetzbarkeit
  deshalb schwach; er steht in der Präregistrierung unter den Grenzen.
- **Prüfung des Regelcodes [geprüft]**: Sechs Prüfer mit frischem Kontext haben den Code der
  Entscheidungsregel gegen den Text gestellt: drei schrieben Szenario-Tests mit gepflanzten
  Antworten (630 Tests), drei griffen an (Klauseln, Robustheit gegen fehlende Werte,
  Kennlinie). Wo der Text recht hatte, wurde der Code angepasst; wo der Text schwieg oder
  sich widersprach, wurde der Text präzisiert, bevor er festgeschrieben wird. Die
  wichtigsten Folgen:
  - **Deckel 5 % muss für ein Ja erfüllt sein [Entscheidung, gemessen]**: Vorher genügte es,
    dass die Variante nicht widerspricht. In einer simulierten Welt, in der der Deckel 5 %
    nichts kostet, endete die Regel dann in 5 bis 19 % der Fälle mit Ja, weil E2 dort nur
    „unklar“ war. Mit der Forderung in 1 von 3 240 Fällen; bei wahrer Hypothese blieb die
    Ja-Rate unverändert (Kennlinie mit dem Regelcode aus Präregistrierung, Abschnitt 14,
    `checks/kennlinie/`). Der Auftrag verlangt die Kernaussagen auch mit Deckel 5 %.
  - **Fehlende Werte [Entscheidung]**: Der Robustheits-Angriff fand 21 Stellen, an denen
    eine fehlende, gekürzte oder nicht endliche Größe still als „bestanden“ oder „widerlegt“
    zählte, etwa eine fehlende Angabe ungedeckter Blöcke (las sich als 0), ein NaN im
    Trainingsziel (las sich als „austrainiert“) oder Zahlen für zwei statt drei Seeds. Jetzt
    gilt: Ein unbekannter Wert zählt nie für ein Bestehen oder ein Widerlegen.
  - **Nicht austrainiertes A2 [Entscheidung]**: Es nimmt die Widerlegungen von E1, E2, E4
    und des Blocks im Unterraum zurück. Eine Widerlegung von E3 oder der Kapazität bleibt
    stehen, weil ein schlechter trainiertes A2 die Lücke nur kleiner macht und den Anteil,
    den ein Pfad zurückholt, damit nur größer. Aus demselben Grund kann E3 oder die
    Kapazität nicht erfüllt sein, solange A2 nicht austrainiert ist oder das unbekannt ist:
    Ein Erfüllen wird dann unklar, und r* ist unbekannt; damit ist auch der Teil „Pfad“ von
    Unterraum unklar, ob er vorher erfüllt oder widerlegt war. Ein Ja wird so nicht leichter,
    weil A2 zu langsam trainiert. Für A2c5 in der Variante Deckel 5 % und A2dense in der
    Variante Startpunkt gilt die Rücknahme ebenso; dort kann sie aber einen Widerspruch
    beseitigen und so ein Urteil zulassen (Präregistrierung, Abschnitte 4, 6 und 14). Der
    Preis: In der Kennlinie, wo A2 nur zufällig als nicht austrainiert galt, nahm das bei
    wahrer Hypothese in 24 von 3 240 Experimenten mit drei Seeds ein richtiges Ja zurück
    (0,7 %) und in den Welten, in denen ein Nein richtig ist, in 43 von 5 832 ein richtiges
    Nein (Kennlinie, Tabelle 8).
  - **r* [Entscheidung]**: Der kleinste tragende Rang steht nur fest, wenn jeder kleinere
    Rang gelaufen ist oder geplant gekürzt wurde. Sonst verschob ein fehlender Arm r* still
    auf einen größeren Rang, und der Unterraum verglich einen anderen Pfad.
  - **Fehlende Pfad- und Kontroll-Arme in der Variante Fenster [Entscheidung]**: In der
    Hauptanalyse zählt ein solcher Arm für seinen Rang als nicht gelaufen, wenn sein Ergebnis
    ganz oder teilweise fehlt oder unbekannt ist, ob er den Deckel hält oder austrainiert ist.
    Lief die Variante Fenster dann trotzdem, ging ein Widerspruch verloren, den die
    verschobenen Fenster an diesem Rang hätten zeigen können, und aus „nicht entscheidbar“
    konnte ein Ja werden. Jetzt ist die Variante in diesem Fall nicht gelaufen, außer es steht
    schon fest, dass der Arm nicht zählt (Präregistrierung, Abschnitte 4 und 6).
  - **Schaden gemessen an jeder belegten Lücke [Entscheidung]**: E1 und E4 messen den Schaden
    des Entfernens an M_L, der Menge der Maße mit belegter Lücke, nicht mehr an M*. M* ist
    leer, sobald E2 nicht erfüllt ist. Dann entfiel die Klausel „mindestens die halbe Lücke“,
    und ein Dauerfeuer, dessen Entfernen die halbe Lücke kostet, konnte als verzichtbar
    widerlegt werden, nur weil E2 aus einem anderen Grund scheiterte (etwa an der
    Budget-Parität). M_L verlangt deshalb weder l_m ≥ 0,10 noch die übrigen Bedingungen von
    E2. Das gilt auch, wenn E2 erfüllt ist: Ein Maß mit belegter, aber kleiner Lücke
    (l_m < 0,10) gehört dann zu M_L, nicht zu M*, und kommt über die halbe Lücke auch in M_D.
    Der Preis: Ein Nein über „verzichtbar“ wird schwerer, sobald eine kleine Lücke belegt ist
    und das Entfernen mindestens ihre Hälfte kostet, und c(σ) und die Ersetzbarkeit müssen
    dann auch dieses Maß abdecken.
  - **Seed-Kriterium nach Wortlaut bleibt [Entscheidung]**: Die Simulation zeigt, dass
    Klausel (2) bei gemeinsam schwankenden Armen eines Seeds mit mehr Seeds kaum besser
    wird (bei wahrer Hypothese und τ = 5 %, in denselben Experimenten: Ja in 9 % mit drei
    und 13 % mit fünf Seeds;
    ohne gemeinsamen Anteil 19 und 55 %; Präregistrierung, Abschnitt 14). Sie ist der Wortlaut des Auftrags; die
    Alternative steht in Abschnitt 13 zur Wahl.

## 10. Abweichungen vom Auftrag

| Abweichung | Grund |
|---|---|
| Repo heißt `nofire` (vorher `dauegoodfire`), nicht `dauerfeuer-pythia` | Die Sitzung war bereits an dieses Repo gebunden; ein zweites anzulegen hätte den Stand geteilt. Erik hat es vor dem Festschreiben umbenannt und öffentlich gemacht. |
| AdamW statt NorMuonH | siehe Abschnitt 2 |
| Query-Neuronen (und beide Seiten von LIN) lesen die zentrierte Eingabe x − c mit festem c | Ohne sie verstummt mit AdamW und Straight-Through-Gradient die Mehrheit der Query-Neuronen von Arm 1 (Abschnitt 2, gemessen auf Pythia-410m). Die Funktionsklasse ist dieselbe, die exportierten Neuronen haben die Form der Quelle. |
| 200 statt 24 Auswertungsdokumente | Bootstrap über Dokumente braucht mehr als 24 Einheiten |
| zusätzliche Arme A2dense, A1c5, A2c5, K0, LIN | Kontrollen (Pfadabhängigkeit, Schwellen, Kapazität zu Arm 3, bekannte Antwort) |
| Daten aus `monology/pile-uncopyrighted` statt aus VPDs tokenisiertem Datensatz | siehe Abschnitt 4 |
| Die Quelle nennt auf der Key-Seite 26,9–97,3 % dichten Credit, der Auftrag 27–87 % | MOLT erreicht auf der Key-Seite 97,3 %; siehe Quellenprüfung |
| Budget von beiden Seiten gehalten statt „höchstens“ | Zweck des Auftrags ist „gleich viele aktive Neuronen“; mit einseitiger Hinge lagen die Budget-Arme auf den Testmodellen bei 57–74 % des Budgets (Abschnitt 3). Entscheidung bei Erik. |
| Arm 2 ist A2 (Start wie A1); A2dense ist Kontrolle | Der Auftrag beschreibt einen Budget-Arm. Der zweite Startpunkt prüft, ob das Ergebnis am Start hängt. |
| Kalibrierung: kurzer Pilot mit neun Einstellungen, dann ein Lauf von Arm 1 | Der Auftrag verlangt einen Lauf; Koeffizient und Lernrate sind unbekannt und werden wie bei Pythia nach einer vorab festgelegten Regel gewählt, nicht nach der Nähe zu Tabelle 7. |
| Kalibrierung gilt als bestanden innerhalb eines Faktors 10 | „Übereinstimmung in der Größenordnung“; außerhalb eines Faktors 3 steht ein Vorbehalt neben dem Urteil. |
| Zahl starker Links bei Qwen3-1.7B: hier 29 568 und 30 435 je 24 Dokumente, in der Quelle 3 935 | Ursache offen (Quellenprüfung, Abschnitt 9). Die Zahl wird berichtet und ist kein Kriterium. |
| Entscheidungsregel enger und weiter als der Wortlaut | Präregistrierung, Abschnitt 8, mit den Lesarten nach Wortlaut neben dem Urteil |
| „Derselbe Unterraum“ wird als gleiche Funktion geprüft | Abschnitt 7 |
| „Paar oder Gleichlauf“: Auslöser = Token an der Key-Position | Lesart, Abschnitt 6 |
| Vorlauf im Training in float16 (Pythia) | Abschnitt 5 |
| Ein Ja verlangt E1, E2 und E4 auch mit Deckel 5 % erfüllt; ein Nein muss sich dort nicht wiederholen | Der Auftrag verlangt die Kernaussagen mit Deckel 5 %. Für ein Nein (etwa: Lücke bei 7 % im Rauschen) wäre eine Wiederholung bei 5 % eine andere Frage, weil der engere Deckel mehr kosten kann. Ist die widerlegte Bedingung bei 5 % unklar, bleibt das Nein; ist sie dort erfüllt, widerspricht die Variante (Präregistrierung, Abschnitt 7, Regel 3). Abschnitt 9 |
| Pilot mit Seed 100 | getrennt von den Seeds des Hauptrasters, damit die Wahl der Einstellungen nicht auf denselben Läufen beruht wie das Ergebnis. Der Pilot der Kalibrierung läuft ebenfalls mit Seed 100, ihr Lauf von Arm 1 mit Seed 0 auf Qwen3-1.7B. Die vier Sondierungen liefen mit Seed 0, einem Seed des Hauptrasters, auf Pythia-410m; nach ihnen wurden der Träger des Key-Deckels und die Zentrierung entschieden (Präregistrierung, Kopf). |
| „Deckel hält“ (1,15-Faches des Deckels, höchstens 1 % der Neuronen; Credit dichter Neuronen höchstens 1 %) und „Budget-Parität“ (2 % auf dem Strom, 10 % auf den Auswertungsdokumenten) mit eigenen Schwellen | Der Auftrag nennt diese Prüfungen nicht; die Quelle sagt nur, dass dichte Neuronen mit Deckel keinen Credit tragen. Präregistrierung, Abschnitte 6 und 8 |
| Kalibrierung: „Deckel hält“ heißt nur, dass dichte Neuronen je Seite höchstens 1 % des Credits tragen; hält der Deckel im Pilot der Kalibrierung bei keiner Einstellung, läuft Arm 1 mit der nächstbesten; gibt es keine (etwa weil jede Einstellung divergiert ist), ist die Kalibrierung verfehlt | So vergleicht die Kalibrierung mit der Aussage der Quelle; ob der Deckel im Pilot hielt, wird berichtet. Präregistrierung, Abschnitt 10 |
| „KL nahe null“ für die lineare Neuanpassung heißt höchstens 10 % von KL(A1) | eigene Schwelle, so groß wie der kleinste relevante Effekt; LIN / KL(A1) steht neben dem Urteil. Präregistrierung, Abschnitte 6 und 8 |
| Skala der Attention-KL: gleichverteilte Attention statt Mittelwert-Ablation | Präregistrierung, Abschnitt 6, „Zur Skala“ |
| Über 48 Stunden Hochrechnung auf der GPU des Hauptrasters (auf einer A100 also A100-Stunden) entfallen die Ränge 2 und 4 | Der Auftrag nennt „einige Dutzend“ A100-Stunden. Die Hochrechnung ist eine Summe von GPU-Stunden, keine Wartezeit. Präregistrierung, Abschnitt 12 |
| Auftrag, „Meine Überlegungen, ungeprüft“: „Pythia hat dafür nur seine nativen Q/K-Biases“ | Nachgemessen stammt der konstante Anteil von q und k, über den RoPE ein rein positionsabhängiges Muster trägt, in Schicht 10 zum größten Teil aus dem projizierten Mittelwert der normierten Eingabe; der native Bias macht 3 bis 8 % seiner Länge aus (Abschnitt 1, Zeile „native Q/K-Biases“). Die Überlegung selbst (ein konstanter Anteil in q und k ist nötig) bleibt richtig. Am Aufbau ändert das nichts, weil Arm 3 seinen statischen Vektor ab null lernt. |
| Alle Läufe des Hauptrasters samt Baselines auf einem GPU-Typ; andere Typen sind ein Vorbehalt, kein Grund für „nicht entscheidbar“ | Wie viele GPUs laufen, ändert nicht, was ein Arm rechnet, und die starken Links stammen aus den gespeicherten Baselines; Annahme: Ein anderer GPU-Typ verändert die Zahlen wie die Nichtdeterminismen der GPU-Arithmetik, nicht systematisch zugunsten eines Arms. Präregistrierung, Abschnitt 12 |
