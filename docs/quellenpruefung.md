# Quellenprüfung

Stand: 25.12.2026. Geprüft wurde jede Angabe des Auftrags, die aus einer Quelle stammt, am Original.
Dieses Dokument hält fest, was stimmt, was abweicht und was das Original offen lässt. Entscheidungen,
die aus den Lücken folgen, stehen in [`entscheidungen.md`](entscheidungen.md).

## Kurzfassung

- **Kein Widerspruch, der den Auftrag kippt.** Die beiden Lücken, in die das Experiment geht, bestehen
  am Original: Es gibt keinen Lauf von Goodfires eigenem Rezept ohne Pro-Neuron-Deckel, und es gibt
  keine Zahl dafür, was der Deckel an Treue kostet.
- **Fünf Abweichungen im Detail** (Abschnitt 2.2): die Spanne des dichten Credits auf der Key-Seite
  (26,9–97,3 % statt 27–87 %), die Norm der Decoder (Kugel pro Head statt Norm 1 pro Richtung), der
  Deckel ist nicht als *einziger* Sparsamkeitsdruck belegt, VPDs Frequency-Minimality ist kein Deckel,
  und das Datum 21.11.2026 gehört zum Fields-Original der Centered J-Lens, nicht zur zitierten Seite.
- **Das Rezept ist nicht vollständig veröffentlicht.** Koeffizient des Deckels, Zählregel für „feuert“,
  Form der lokalen Verlustfunktion, Lernrate, Batchgröße, Trainingsdaten und Auswertungstext der
  KL-Spalten fehlen (Abschnitt 2.4). Trainingscode gibt es nicht. Alles davon ist bei uns als Annahme
  markiert, und genau deshalb steht die Kalibrierung an Qwen3-1.7B vor dem Hauptraster.
- **Daten:** Die VPD-Arbeit nutzt `danbraunai/pile-uncopyrighted-tok-shuffled`, eine tokenisierte,
  gemischte Fassung von `monology/pile-uncopyrighted`. Beides ist abrufbar. Wirklich ungesehenen Text
  gibt es für Pythia in keiner dieser Quellen sicher (Abschnitt 7).
- **Eine Zahl der Quelle lässt sich am nativen Modell nicht nachstellen** (Abschnitt 9): In Schicht 12
  von Qwen3-1.7B zählen wir auf 24 Dokumenten rund 30 000 starke Links, die Quelle nennt 3 935. Das ist
  vor jedem Training gemessen und hängt an keiner unserer Annahmen zum Rezept. Die Ursache ist offen.

## 1 Wie geprüft wurde

Sechs Quellenpakete (Goodfire-Beitrag, VPD samt Code, SPD, Centered J-Lens, Sun u. a., Modelle und
Daten). Für jedes Paket hat ein Prüfer die Originale geholt und jede Angabe mit wörtlichem Zitat und
Fundstelle belegt; ein zweiter Prüfer mit frischem Kontext hat jede dieser Zuordnungen angegriffen.
Die Berichte habe ich als Hinweise behandelt. Selbst im Volltext nachgeschlagen habe ich alle Zahlen
und Sätze, auf denen Präregistrierung oder Code aufbauen; Abschnitt 8 trennt, was ich selbst gesehen
habe, von dem, was nur ein Prüfer gemessen hat.

Die abgerufenen Seiten, damit eine spätere Änderung am Original auffällt (SHA-256 des HTML vom
25.12.2026):

| Quelle | SHA-256 |
|---|---|
| goodfire.com/research/neuron-based-attention-might-just-work | `e761bdfe57b3f7b94e1e1ee9f6a8b4dc73952aa4d959949ce8bca7ca3db12f0d` |
| goodfire.com/research/interpreting-lm-parameters | `6ac86fe724d5e4092f9ae1d7436f66b4894a3c7c2b4778a349e7845ee2a4e393` |
| lesswrong.com/posts/JCJWfr7t6sKy4cwWw/the-centered-j-lens-1 | `16d703ad121d05e72d3851f8002165d77ed67cbc8127573fbf4d5f78b0290f14` |
| aisafety.fieldsinstitute.ca/?p=77 | `9206464d8b255eeba093b530e26269276c65849e496a0846615bbba790149625` |

greaterwrong.com war nicht erreichbar (Verbindung zurückgesetzt). Gelesen wurde derselbe Beitrag unter
derselben Kennung auf LessWrong und das Original bei Fields.

## 2 Goodfire: „Neuron-Based Attention Might Just Work“ (23.12.2026)

Autoren: Cammarata, Tigges, Papillon, Lim, Luna, McGrath.

### 2.1 Angaben des Auftrags, die stimmen

| Angabe im Auftrag | Wortlaut des Originals | Fundstelle |
|---|---|---|
| z = ReLU(Wx + b) auf dem normierten Residuum, q = Σ z_a·d_a, Keys genauso | „z = ReLU(Wx + b)“, „q = g ⊙ Σ_a z_a D_a“, „Keys work the same way“; x ist „the RMS-normalized residual stream“ | Abschnitt „How we gave Inkling query and key neurons“, Anhang 2 |
| Kein Decoder-Bias, kein linearer Skip | „There is no decoder bias and no dense linear skip wire.“ | Anhang 2.1 |
| 256 Neuronen pro Head und Seite bei Head-Dimension 128; alles andere eingefroren | „256 neurons per head (2 × head_dim)“; „Every other parameter in the model […] remains strictly frozen.“ | Anhang 1 und 2 |
| Deckel ReLU(r_j − 0,07)² über den ganzen Batch mit Straight-Through | „a straight-through hinge loss ReLU(r_j − 0.07)² computed over the global DDP batch“ | Anhang 4.3 |
| Koeffizient und Zählregel für „feuert“ nicht angegeben | Bestätigt als Fehlen: kein Gewicht, keine Definition, weder im Text noch im Seitenquelltext, den geladenen Skripten oder im HF-Repo | Abschnitt 2.4 unten |
| Erst jede Schicht einzeln mit 100 M Tokens gegen natives Muster und nativen Output, dann alle gemeinsam mit KL(p_nativ ‖ p_Neuronen) | Tabelle 3: „Stage 1 (Local) · Each of 24 physical layers independently · 100M / layer · Match each layer’s native attention output/pattern“; Stage 2a: „KL(p_native ‖ p_neurons)“ | Anhang 4.4 |
| Vergleich auf Qwen3-1.7B, Schicht 12, 100 M Tokens, 2 Seeds, 24 Dokumente zu 1.024 Tokens | „a controlled comparison in layer 12 of Qwen3-1.7B (212.6% native Q+K params, 100M training tokens, 2 random seeds each)“; „3,935 strong attention links across 24 held-out documents of 1,024 tokens each“ | Anhang 7 und Anhang „Measuring sparsity and credit concentration“ |
| „Ours (7 % cap)“: Next-Token-KL 0,0062, Attention-KL 0,200, Cancellation 1,60×, n80 = 322 | Tabellenzeile „Ours (7% cap) (Inkling recipe) · 0.0062 · 0.200 · 100% · 322 · 119 · 1.60×“ | Tabelle 7, identisch in Tabelle 2 |
| Credit auf dem zentrierten Logit; Cancellation = Σ\|C\| / \|ΣC\|; Terme mit statischem Decoder-Bias zählen nicht | Formeln in Abschnitt 2.3 unten; „We exclude terms involving static decoder biases from the neuron-pair contribution matrix C.“ | Anhang „What do we give neurons credit for?“, „Pair cancellation“ |
| Kein Lauf des eigenen Rezepts ohne Deckel | Bestätigt als Fehlen: Tabelle 1 (ohne Deckel) enthält nur die fünf Vergleichsmethoden, jede Zeile „Ours“ trägt einen Deckel | Tabellen 1, 2, 7, 8 |
| Keine Zahl für die Kosten des Deckels | Bestätigt als Fehlen: Tabelle 1 berichtet keine KL, die Tabellen 2 und 7 nur gedeckelte Modelle | ebenda |

Trainingsziel des Abschnitt-7-Vergleichs, das der Auftrag am Original klären lässt: rein lokal.
„our model is trained purely locally on layer 12 (matching both the layer’s attention pattern and its
value-weighted attention block output, without seeing next-token logits)“. Die Next-Token-KL der
Tabelle 7 ist also eine reine Messgröße, kein Trainingsziel. So bauen wir es nach.

Die zweite Zeile der Tabelle, die für die Schwellen-Kontrolle zählt: „Ours (5% cap) · 0.0074 · 0.237 ·
100% · 196 · 87 · 1.43×“. Von 7 % auf 5 % steigt die Next-Token-KL um rund 19 % und die Attention-KL um
rund 18,5 % (meine Rechnung aus den beiden Zeilen). Das ist der einzige Hinweis des Beitrags darauf,
was ein engerer Deckel kostet.

### 2.2 Wo der Auftrag vom Original abweicht

1. **Spanne des dichten Credits.** Auftrag: 48–97 % auf der Query-Seite und 27–87 % auf der Key-Seite.
   Tabelle 1, Spalte „Credit from dense neurons“ (Q / K): MOLT 97,1 / 97,3 · QK Transcoders
   (Wynroe–Sharkey) 78,3 / 87,2 · Head-Isolated TopK 71,5 / 64,2 · Raw Q/K SAEs 66,1 / 64,1 ·
   End-to-End TopK 48,1 / 26,9. Die Query-Spanne stimmt (48,1–97,1 %), die Key-Spanne ist
   **26,9–97,3 %**. Die 87 % sind allein der Key-Wert der QK-Transcoder. Der Beitrag selbst fasst zusammen:
   „between 26.9% and 97.3% of attention credit“. Mit Deckel fällt der Anteil bei allen fünf Methoden
   auf null („down to zero in all five cases“); das stimmt.
2. **Decoder-Norm.** Auftrag: d_a ist ein gelernter Gain mal eine Decoder-Richtung der Norm 1. Original:
   „d_a = g ⊙ D_a“, der Gain trägt keinen Neuron-Index, und normiert wird nicht die einzelne Richtung,
   sondern die Decoder-Matrix eines Heads als Ganzes (Optimierung auf „each head’s fixed initial
   Frobenius-norm sphere“). Gains werden pro Head gesetzt („initial q_gain, k_gain per head (clamped to
   [0.8, 2.5])“). Ob der Gain ein Skalar pro Head oder ein Vektor über die Head-Dimensionen ist, lässt
   sich am Original nicht entscheiden: die Schreibweise mit ⊙ spricht für einen Vektor, eine Dimension
   wird nie genannt, und die veröffentlichten Gewichte sind bereits gefaltet (sechs Tensoren pro
   Schicht, kein Gain mehr).
3. **Der Deckel als einziger Sparsamkeitsdruck.** Der Auftrag führt das als eigene Überlegung, nicht als
   Quellenangabe. Am Original ist belegt: Der Deckel ist der einzige Verlustterm zur Sparsamkeit, den
   der Beitrag beschreibt. Nicht belegt ist „der einzige Druck“: Die Einleitung nennt zweierlei („We
   rewarded only a small fraction of neurons to fire on any given token and penalized any neurons from
   firing too often“), ohne dass der technische Anhang einen Pro-Token-Term angibt, und Sparsamkeit
   entsteht auch über den Startpunkt (Schwellen am 93. Perzentil, „so neurons start right at the target
   7% firing rate“) und auf der Key-Seite über das K-Pinning. Für unser Design heißt das: Arm 2 ist
   weiterhin der richtige Gegenarm, aber die Annahme „ohne Deckel werden alle Neuronen dicht“ ist eine
   Vermutung und keine Aussage der Quelle.
4. **VPDs Frequency-Minimality** (Stufe 2) ist kein Gegenstück zu einem Deckel, sondern eine weiche,
   leicht überlineare Strafe auf die Häufigkeit kausaler Wichtigkeit („an additional, slightly
   superlinear, penalty on subcomponent activation frequency“), mit dem erklärten Zweck, gemischte
   Subkomponenten aufzuspalten. Die VPD-Arbeit findet trotz dieser Strafe ein fast immer aktives Paar
   (Abschnitt 3). Die Sorge des Auftrags, der Druck könne Dauerfeuer wegdrücken, bleibt als Prüfpunkt
   der zweiten Stufe bestehen, aber in abgeschwächter Form.
5. **Centered J-Lens, Datum und Ort.** Der 21.11.2026 ist das Datum des Originals im Blog des Fields
   Institute; die zitierte Seite ist ein Linkpost vom 10.12.2026 (Abschnitt 4).

Kleinere Präzisierungen ohne Folgen für den Bau: Die Tabellen 1 und 2 stehen im Hauptteil unter „Related
work“, nur 7 und 8 in Anhang 7. Die 24 Dokumente zu 1.024 Tokens sind für Credit, Cancellation und
Feuerraten genannt; auf welchem Text die beiden KL-Spalten gemessen sind, steht nirgends.

### 2.3 Definitionen im Wortlaut

Sie gelten laut Original für den Vergleich in Schicht 12 von Qwen3-1.7B und sind so in
`dauerfeuer/credit.py` und `dauerfeuer/measure.py` umgesetzt.

- **Starke Verbindung.** „We include every link where an attention head in the original model assigns
  at least 30% of its attention weight to a non-sink key position s > 0, at a query position t ≥ 32.“
- **Zentrierter Logit.** Δℓ(t,s) = ℓ(t,s) − 1/(t+1) · Σ_{p=0..t} ℓ(t,p), mit ℓ(t,p) = ⟨q(t), k(p)⟩ / √128.
  Das Mittel läuft über alle t+1 Keys, also einschließlich Position 0 und der Query-Position selbst.
- **Paar-Beitrag.** C_{a,b} = 1/√128 · ⟨q̃_a(t), k̃_b(s) − 1/(t+1) · Σ_p k̃_b(p)⟩; q̃_a und k̃_b sind „the
  individual neurons’ write vectors after RoPE rotation and RMSNorm scaling“, berechnet „holding the
  RMSNorm denominators from the forward pass fixed“.
- **Credit eines Neurons.** a^Q_a = Σ_b C_{a,b}, a^K_b = Σ_a C_{a,b}; nur der positive Teil zählt, pro
  Verbindung und Seite auf Summe 1 normiert („so that each attention link contributes equally“), dann
  über alle Verbindungen gemittelt zu p_i mit Σ p_i = 1 je Seite.
- **Zwei Feinheiten, die das Original selbst nennt.** „A key neuron can receive credit for staying
  silent“: Wegen der Zentrierung trägt ein Key-Neuron auch bei, wenn es auf dem beachteten Token
  schweigt und auf anderen feuert. Das folgt aus der Formel und ist in unserem Kern so enthalten.
- **Feuerrate und Dichte.** r_i ist die Feuerrate über die 24 Dokumente. Median über Neuronen mit r_i > 0;
  credit-gewichtete Rate Σ p_i r_i; **dichter Credit** Σ_{i: r_i ≥ 0,20} p_i; Anteil der zehn größten
  p_i; kleinste Zahl Neuronen mit zusammen 80 % des Credits.
- **Cancellation.** Σ_{a,b} |C_{a,b}| / |Σ_{a,b} C_{a,b}| pro Verbindung, berichtet als Median über alle
  Verbindungen.
- **Paare für 80 %.** „how many pairs it takes to explain 80% of the positive mass (Pairs for 80% pos.)
  vs. 80% of the net score (Pairs for 80% net)“; Tabelle 7 nennt sie „n80 positive pairs“ und
  „n_suff net“. Beides sind Mediane über die Verbindungen.
- **Pair share.** Anteil des zentrierten Scores, den Neuronen-Paare tragen; bei „Ours“ 100 %, weil es
  keinen Decoder-Bias gibt.
- **Zwei-Seed-Stabilität.** „after training two random seeds and matching neurons by held-out activation
  correlation, what fraction match with Pearson r > 0.7“.

### 2.4 Was das Original offen lässt

Nichts davon steht im Beitrag, im Seitenquelltext, in den geladenen Skripten oder im HF-Repo
`Goodfire/Inkling-2-Mini-QK-Neurons` (dort liegt kein Trainingscode und keine Trainingskonfiguration):

- der **Koeffizient** des Deckels, ob über Neuronen summiert oder gemittelt wird, der genaue
  Indikator für „feuert“ und der Ersatzgradient des Straight-Through-Schätzers; nahegelegt, aber nicht
  gesagt wird „feuert = Ausgabe der ReLU > 0“;
- die **Form des lokalen Ziels**: welche Divergenz für das Muster, welcher Abstand für den Output,
  welches Gewicht zwischen beiden;
- **Lernrate, Batchgröße, Sequenzlänge und Trainingsdaten** des Vergleichs auf Qwen3-1.7B;
- der **Text, auf dem die KL-Spalten gemessen sind**, und ob die Tabellen einen der zwei Seeds oder
  ihr Mittel berichten;
- ob „layer 12“ **ab 0 oder ab 1** zählt;
- Einzelheiten der Initialisierung (Größe und Quelle der Kalibriermenge, Einstellungen der ICA) und
  des K-Pinnings (Gradient durch die Batch-Statistik, Start der gleitenden Mittel).

Die fünf Vergleichsmethoden (MOLT, QK Transcoders, Head-Isolated TopK, Raw Q/K SAEs, End-to-End TopK)
werden im Beitrag nicht definiert. Wir bauen sie nicht nach; aus Tabelle 1 übernehmen wir nur die Zahlen
als Hintergrund.

### 2.5 Was im Rezept steht, im Auftrag aber fehlt

- **Initialisierung „Exact-Identity 2× Split-Sign ICA“.** Jede ICA-Achse wird in zwei ReLU-Neuronen mit
  entgegengesetztem Vorzeichen geteilt; mit Bias null gilt „ReLU(+u) − ReLU(−u) = u“, das Modell
  startet also als exakte Kopie. Danach kommen die Schwellen ans 93. Perzentil.
- **K-Pinning.** Auf der Key-Seite wird die Voraktivierung jedes Neurons standardisiert, mit
  gleitenden Statistiken (Momentum 0,05, Position 0 ausgelassen).
- **Optimierer „Per-Head NorMuonH“** für die Matrizen (Momentum 0,95, β₂ = 0,95, Newton–Schulz in fünf
  Schritten, Rückzug auf die Frobenius-Kugel), AdamW für Biases und Gains; Lernratenplan „2% linear
  warmup, 75% flat plateau, 1/√step decay, and a final 25% (1 − √u) cooldown“.
- **Zwei Stände der Inkling-Gewichte.** Der Anhang beschreibt `cap7_v2_native1b`; auf HF liegt inzwischen
  ein neuerer Stand mit zusätzlichen Stufen. Für uns ohne Belang, weil der Abgleich mit Inkling nicht
  Teil des Auftrags ist.
- Der veröffentlichte Inkling-Code speist Query- und Key-Neuronen aus getrennten Eingängen. Bei Pythia
  und Qwen3 lesen beide Seiten dasselbe normierte Residuum.

Was wir davon übernehmen und was wir bewusst anders machen, steht in `entscheidungen.md` (Abschnitte
zu Initialisierung, Optimierer und Deckel).

## 3 VPD und SPD (zweite Stufe)

| Angabe im Auftrag | Status | Beleg |
|---|---|---|
| SPD und VPD zerlegen Gewichtsmatrizen in Rang-1-Komponenten | stimmt | SPD, Gl. 1: W^l ≈ Σ_c U^l_c V^l_c, „rank-one matrices called subcomponents“; VPD baut darauf auf und wählt die Ablationsmasken adversarial. Im Sprachgebrauch der Arbeiten sind die Rang-1-Stücke „subcomponents“; „components“ sind Gruppen davon. |
| In einem kleinen Pile-Modell fand VPD ein Vorgänger-Token-Paar aus einer Q- und einer K-Komponente über mehrere Heads | stimmt | „L1.Attn.q:316 and L1.Attn.k:329 […] computes previous token behavior and is distributed across heads“; Modell: „four-layer 67M parameter decoder-only transformer model on an uncopyrighted subset of The Pile“, sechs Heads pro Schicht. Beteiligt sind „most heads in layer 1, except L1H4“. |
| VPD nutzt eine urheberrechtsfreie Teilmenge von The Pile | stimmt | Datensatz `danbraunai/pile-uncopyrighted-tok-shuffled`, festgelegt im Code am Git-Tag `vpd-paper` (Commit `74146b55…`), Tokenizer `EleutherAI/gpt-neox-20b`, 513 Token-IDs pro Zeile. Näheres in Abschnitt 7. |
| Frequency-Minimality-Loss als Gegenstück zum Deckel | weicht ab | siehe 2.2, Punkt 4 |

Für die Hypothese wichtig und im Auftrag nicht erwähnt: Genau dieses Paar ist fast immer aktiv. „both
L1.Attn.q:316 and L1.Attn.k:329 have a CI firing density of 96.7% and 99.8%, meaning they’re nearly
constantly active.“ Das ist ein unabhängiger Beleg dafür, dass dichtes, über Heads verteiltes
Positionsverhalten in einem Pile-Modell als wenige Rang-1-Komponenten auftritt, also genau die Form,
die die Hypothese für das Dauerfeuer behauptet.

Für den Bau der zweiten Stufe:

- Der Stand `main` von `goodfire-ai/param-decomp` kennt den Datensatz der Arbeit nicht mehr unter
  seinem HF-Namen; maßgeblich ist der Tag `vpd-paper`.
- `docs/handbook.md`: „Bias parameters in the target model are currently left undecomposed“. Die
  nativen Q/K-Biases von Pythia blieben bei VPD also außen vor und müssen getrennt betrachtet werden.
- Ebenda: „VPD’s tuning maturity and validated results currently extend through 67M transformer
  language models“. Pythia-410m liegt darüber. `docs/skill.md`: „Expect to implement your own target“.
- Der Tag `torch-oracle` enthält Werkzeug für die Zerlegung einzelner Matrizen (`pd-lm-layerwise`).
- SPD (arXiv 2506.20790v2, Bushnaq, Braun, Sharkey) zeigt nur Spielzeugmodelle und hat keinen
  Häufigkeitsterm; für Pythia ist VPD die Methode.

## 4 Centered J-Lens (zweite Stufe)

| Angabe im Auftrag | Status | Beleg |
|---|---|---|
| Beitrag „The Centered J-Lens“ unter der genannten Kennung, Autoren Kahn, Gorodkov u. a. | stimmt | Acht Autoren, Kahn und Gorodkov als Hauptautoren; die Seite ist ein Linkpost („Linkpost for aisafety.fieldsinstitute.ca“). |
| Datum 21.11.2026 | stimmt für das Original | „Cross-posted from the Fields Institute AI Safety blog, where it was published on 21 November 2026.“ Der Linkpost trägt den 10.12.2026. |
| Die ursprüngliche J-Lens von Anthropic steht unter transformer-circuits.pub/2026/workspace | stimmt | Dort: „Verbalizable Representations Form a Global Workspace in Language Models“ (6.7.2026), „a new interpretability technique called the Jacobian lens (J-lens)“. |
| Kein veröffentlichter Code für die zentrierte Variante | stimmt (als Fehlen) | Kein Link im Beitrag, im Fields-Original oder im zugehörigen Betrachter; der Beitrag sagt dazu nichts. Eine GitHub-Suche war von hier aus nicht möglich. |
| Keine Tests an kleinen Modellen | stimmt für die zentrierte Variante | „experiments on three open models (Llama-3.3-70B-Instruct, Qwen3.5-4B, OLMo-3 32B base)“. Für die unzentrierte J-Lens gibt es inzwischen Arbeiten an kleinen Modellen, auch an Pythia (siehe unten). |

Für den Selbstbau: Die zentrierte Variante zieht pro Schicht das Korpus-Mittel des Residuums ab,
zentriert die Unembedding-Zeilen über das Vokabular und ordnet Tokens nach Kosinus. Die Kurzfassung des
Originals im Centered-Beitrag deckt sich nicht in jedem Punkt mit Anthropics Definition (Anthropic
wendet die Schlussnormierung zwischen Jacobi-Matrix und Unembedding an und mittelt über Quell- und alle
späteren Positionen). Offen bleiben beim Centered-Beitrag der Umgang mit der Schlussnormierung, die
Stichprobe für das Mittel und die Behandlung des Starttokens. Anthropics Referenzcode der unzentrierten
Lens (`anthropics/jacobian-lens`) kennt das GPT-NeoX-Layout. Der Beitrag hat keinen Abschnitt zu
Grenzen der Methode. Das alles wird in der zweiten Stufe als Annahme geführt und zuerst an einem Test
mit bekannter Antwort geprüft.

**Unzentrierte J-Lens an Pythia (aus der Gegenprüfung, von mir nachgeschlagen).** Der Auftrag sagt,
für die zentrierte Variante gebe es weder Code noch Tests an kleinen Modellen. Das stimmt weiterhin.
Für die unzentrierte Lens gibt es aber fertige Schätzungen genau für unser Modell:

- arXiv 2612.06539v1, „Verbalizable Representations Emerge Before Workspace Functions in Language
  Models“ (Dabir u. a., Dezember 2026): „we study six Pythia model sizes spanning 70M to 6.9B
  parameters across 14 checkpoints“, „averaging Jacobians over 1,000 128-token sequences sampled from
  WikiText-103“, „We retain FP32 precision throughout fitting, saving, and loading to avoid numerical
  errors that we observed during experimentation on Pythia-70M under FP16.“
- Die Schätzungen liegen auf Hugging Face unter `jspace-emergence-paper/pythia-jlens-fits`
  (Revision `af58da49be99d97feec8fa9156c3a1638bfa55e5`, Apache-2.0). Für `EleutherAI/pythia-410m` sind
  es 14 Dateien, eine je Checkpoint, darunter `step143000` (96 476 985 Bytes). Die Dateiliste habe ich
  selbst abgerufen; geöffnet habe ich die Dateien nicht. Es sind Pickle-Dateien eines Dritten und
  dürfen nur mit `weights_only=True` geladen werden.
- Zur Lesbarkeit kleiner Modelle sagt die Arbeit: „70M reaches the threshold in none of the three
  measuring evaluations, 160M in two, and every model from 410M up in all three.“ Als Grenze nennt sie
  selbst: „the workspace band is imposed by depth fraction from the reference model rather than fit
  per model. Of our band diagnostics, only excess kurtosis localized cleanly on Pythia“.
- Eine Nachprüfung an GPT-2 small („Even GPT-2 passes most functional global workspace tests“, Cairns,
  Hao, Roe, 21.10.2026) zentriert die Lens-Vektoren ebenfalls und hält zur Schlussnormierung fest:
  „Like the released reference code, they leave out the final LayerNorm's gain, except for the
  statistics computed on the vectors themselves [...] where we fold the LayerNorm gain. In GPT-2 this
  changes neither conclusion (G) but it does matter in Gemma (C.3).“

Folge für die zweite Stufe: Die Jacobi-Matrizen müssen nicht blind neu geschätzt werden. Unsere eigene
Schätzung wird gegen die veröffentlichte Datei für `step143000` geprüft, und die Zentrierung kommt
obendrauf (docs/stufe2_plan.md, Teil B).

## 5 Sun u. a., „Dense SAE Latents Are Features, Not Bugs“

Der Auftrag zitiert aus dem Gedächtnis; die Arbeit gibt es genau so: arXiv 2506.15679 (v1 18.6.2025,
v2 5.11.2025), Sun, Stolfo, Engels, Wu, Rajamanoharan, Sachan, Tegmark, NeurIPS 2025.

- Sie untersucht dichte Latents von SAEs auf dem **Residualstrom** (Gemma Scope auf Gemma 2 2B,
  dazu eigene TopK-SAEs) und zeigt, dass sie überwiegend einen dichten Unterraum des Residualstroms
  abbilden und kein Artefakt des SAE-Trainings sind. Sechs Klassen: Position, Kontextbindung,
  Nullraum, Alphabet, bedeutungstragende Wörter, Hauptkomponenten.
- **„Dicht“ heißt dort Aktivierungsfrequenz über 0,1** („we use ‚dense‘ to refer to latents with an
  activation frequency larger than 0.1“), nicht 0,20 wie bei Goodfire. Unsere Schwellen-Kontrolle
  (dicht ab 10 %) deckt diese Lesart ab.
- Die Autoren schränken selbst ein: „we do not claim that all dense latents encode interpretable or
  meaningful signals“, erklärt sei weniger als die Hälfte.
- Zu Query und Key von Attention sagt die Arbeit nichts. Sie stützt die Erwartung, dass dichte
  Einheiten Struktur tragen (auch Position), ist aber kein Beleg für unsere Hypothese.

## 6 Modelle

**Pythia-410m** (`EleutherAI/pythia-410m`). Alle Angaben des Auftrags stimmen: 24 Schichten, Breite
1024, 16 Heads, Head-Dimension 64, RoPE auf den ersten 16 von 64 Dimensionen jedes Heads
(`rotary_pct` 0,25; in neueren `transformers`-Versionen heißt das Feld `partial_rotary_factor`),
LayerNorm, parallele Residualpfade, eine gemeinsame lineare Abbildung für Q, K und V mit Bias, kein
Key-Sharing. 154 Checkpoints als Branches (`step0` bis `step143000`) plus `main`.

Zwei Dinge, die im Auftrag nicht stehen und den Bau betreffen:

- `main` speichert die Gewichte in float16, `step143000` in float32 mit denselben Werten (Pythia wurde
  in float16 mit gemischter Genauigkeit trainiert). Ohne Vorgabe lädt `transformers` das Modell in
  float16. Unser Lader erzwingt float32.
- **Die nativen Key-Biases sind groß und liegen fast ganz in den nicht rotierten Dimensionen.** Eigene
  Messung (mittlere L2-Norm pro Head, rotierte / nicht rotierte Dimensionen):

  | Schicht | Query-Bias | Key-Bias |
  |---|---|---|
  | 0 | 1,88 / 0,74 | 4,73 / 0,75 |
  | 4 | 0,63 / 0,27 | 1,96 / 2,29 |
  | 8 | 0,39 / 0,34 | 0,57 / 10,95 |
  | 12 | 0,44 / 0,38 | 0,75 / 27,54 |
  | 16 | 0,44 / 0,42 | 0,72 / 28,58 |
  | 20 | 0,47 / 1,09 | 0,78 / 77,57 |
  | 23 | 0,42 / 1,71 | 2,71 / 113,60 |

  Ein konstanter Key-Anteil in einer nicht rotierten Dimension verschiebt alle Logits einer Query um
  denselben Betrag und fällt im Softmax heraus. Wirksam für das Muster ist ein konstanter Key-Anteil nur
  in den 16 rotierten Dimensionen, wo er zusammen mit der Query einen reinen Abstandsterm ergibt. Für
  das Experiment heißt das dreierlei: Der große native Key-Bias ist kein Signal, das die Neuronen
  nachbilden müssen; der statische Bias aus Arm 3 hat auf der Key-Seite nur 16 wirksame Dimensionen pro
  Head; und der Vorlauf sollte nicht in BF16 gerechnet werden (siehe `entscheidungen.md`, Abschnitt
  Rechengenauigkeit).

**Qwen3-1.7B** (`Qwen/Qwen3-1.7B`). 28 Schichten, Breite 2048, 16 Query-Heads, 8 Key/Value-Heads,
Head-Dimension 128, RMSNorm, RoPE auf allen Dimensionen, keine Attention-Biases, dazu eine RMSNorm auf
q und k pro Head vor der Rotation. Mit 256 Neuronen pro Head ergibt die Parameterrechnung genau die
212,6 % des Originals. Qwen3 hat kein Starttoken; `<|endoftext|>` ist das einzelne Token 151643.

## 7 Daten

- **Pythia** wurde auf The Pile trainiert (Standardfassung, nicht dedupliziert): 143.000 Schritte mit je
  2.097.152 Tokens, zusammen 299.892.736.000 Tokens. In den Trainingsdaten endet jedes Dokument mit
  `<|endoftext|>`, die Fenster von 2.048 Tokens beginnen mitten im Text, und ein Starttoken gibt es
  nicht. Unser gepackter Trainingsstrom hat dasselbe Format. Ein Fenster, das am Dokumentanfang
  beginnt, ist für Pythia also der seltenere Fall; die verschobenen Fenster der Auswertung sind der
  häufigere.
- **VPD** nutzt `danbraunai/pile-uncopyrighted-tok-shuffled`: vortokenisierte, global gemischte
  Bruchstücke von 513 Tokens. Die Kette dahinter ist `danbraunai/pile-uncopyrighted` ←
  `monology/pile-uncopyrighted`, also The Pile ohne Books3, BookCorpus2, OpenSubtitles, YTSubtitles und
  OWT2. Alle drei sind öffentlich abrufbar.
- **Warum wir nicht die VPD-Fassung nehmen:** Bruchstücke von 513 Tokens tragen weder Trainingsfenster
  von 1.024 noch Auswertungsdokumente von 2.048 Tokens mit verschobenen Fenstern. Wir nehmen die
  Dokumente aus derselben Quelle, `monology/pile-uncopyrighted` in der festen Revision
  `3be90335b66f24456a5d6659d9c8d208c0357119`: `val.jsonl.zst` (338.045.152 Bytes) für das Training,
  `test.jsonl.zst` (337.771.483 Bytes) für Auswertung und Rauschmaß.
- **Reicht das?** Eigene Zählung: `val` hat 179.996 Dokumente und 255.742.079 Tokens im
  Pythia-Tokenizer (259.168.179 im Qwen-Tokenizer), `test` 180.378 Dokumente und 254.282.338 Tokens
  (257.368.854), davon 23.578 (22.850) Dokumente mit mindestens 2.048 Tokens. 100 M Trainingstokens und
  200 lange Auswertungsdokumente sind für beide Modelle gedeckt.
- **Ungesehener Text ist für Pythia nicht garantiert.** `val` und `test` sind die offiziellen
  Validierungs- und Testdateien von The Pile ohne die fünf Teilmengen und liegen getrennt von den 30
  Trainingsdateien. Aber The Pile enthält Dubletten: Zwei Prüfer fanden unabhängig voneinander für
  1,59 % der Dokumente in `val` und 1,57 % in `test` eine wortgleiche Kopie in nur drei der dreißig
  Trainingsdateien (vor allem GitHub und USPTO). Bei der VPD-Fassung ist es deutlicher: Deren `val` und
  `test` sind die letzten 1.100.000 Zeilen einer Trainingsdatei von The Pile. Für unsere Frage ist das unschädlich, weil wir nicht die
  Generalisierung von Pythia messen, sondern die Treue eines Ersatzes zum nativen Modell auf demselben
  Text. Getrennt sein müssen der Text, auf dem die Neuronen trainiert werden, und der Text, auf dem
  sie gemessen werden; das prüft die Datenaufbereitung selbst.
- **Andere Pile-Quellen.** `EleutherAI/pile` enthält heute nur ein Ladeskript und liefert keine Daten.
  `EleutherAI/the_pile_deduplicated` ist abrufbar (451 GB), aber Pythia-410m wurde auf der nicht
  deduplizierten Fassung trainiert. Unter einer Goodfire-Organisation gibt es keinen Pile-Datensatz.
- **Qwen3-1.7B:** Womit Goodfire dort trainiert hat, ist unbekannt. Wir nehmen denselben Text wie für
  Pythia; das ist eine Annahme und einer der Gründe, warum für die Kalibrierung nur die Größenordnung
  zählt.

## 8 Selbst geprüft und nur berichtet

**Von mir im Volltext nachgeschlagen oder selbst gemessen:** alle Zahlen aus Abschnitt 9; alle Zahlen
der Tabellen 1, 2 und 7, die oben stehen; die Sätze zu Architektur, Deckel, lokalem Trainingsziel, Vergleichsaufbau, starker
Verbindung und allen Definitionen aus 2.3; Initialisierung, K-Pinning, Optimierer und Lernratenplan;
bei VPD der Satz zur Dichte 96,7 % und 99,8 %, das Trainingskorpus, die beteiligten Heads und der
Datensatzname am Tag `vpd-paper`; Titel, Autoren und Daten von SPD, Sun u. a. und der Centered J-Lens;
die Schwelle 0,1 bei Sun u. a.; die Konfiguration von Pythia-410m und Qwen3-1.7B; die Bias-Normen aus
Abschnitt 6; alle Token- und Dokumentzahlen aus Abschnitt 7; die Dateiliste der veröffentlichten
J-Lens-Schätzungen für Pythia-410m und die dazu zitierten Sätze aus Abschnitt 4.

**Nur von Prüfern gemessen, von mir nicht wiederholt:** der Anteil wortgleicher Dubletten von rund
1,6 % (von zwei Prüfern unabhängig gemessen, aber nur an drei von dreißig Trainingsdateien und ohne
Beinahe-Dubletten); die Herkunft der Validierungs- und Testzeilen der VPD-Fassung aus einer
Trainingsdatei; das Format von Pythias Trainingsdaten; die Gleichheit der Q/K/V-Biases aller 24
Schichten zwischen `main` und `step143000`; das vollständige Fehlen eines Koeffizienten in
Seitenquelltext und Skripten des Goodfire-Beitrags (ich habe den Fließtext geprüft, nicht jedes Skript).
Die Bias-Normen aus Abschnitt 6 hat ein Prüfer unabhängig von mir mit denselben Werten gemessen.

**Nicht prüfbar von hier:** die Vorarbeiten aus dem Auftrag (das Repo mit der stabilen Logit-KL, der
Lauf `20261001_nachbarn`, der Drive-Ordner). Sie sind laut Auftrag keine Voraussetzung und wurden nicht
verwendet.

## 9 Starke Links in Qwen3-1.7B: eine Zahl, die sich nicht nachstellen lässt

Die Quelle definiert (Anhang „Measuring sparsity and credit concentration“): „We evaluate credit and
cancellation on 3,935 strong attention links across 24 held-out documents of 1,024 tokens each. We
include every link where an attention head in the original model assigns at least 30% of its attention
weight to a non-sink key position s>0, at a query position t≥32.“ Die Definition hängt nur am nativen
Modell und am Text, nicht am Rezept. Sie lässt sich also ohne Training prüfen.

Eigene Messung (25.12.2026, CPU, float32, natives Qwen3-1.7B in Revision
`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, unsere Auswertungsdokumente im Fenster ab Position 0, alle
16 Query-Heads):

| Was | starke Links auf 24 Dokumenten |
|---|---|
| Quelle, Schicht 12 | 3 935 |
| Schicht 12, Dokumente 1 bis 24 | 29 568 |
| Schicht 12, Dokumente 25 bis 48 | 30 435 |
| Schicht 10, 11, 13, 14 (Dokumente 1 bis 24) | 61 339, 93 996, 59 110, 45 042 |
| Schicht 12 mit vorangestelltem `<|endoftext|>` | 127 243 |
| Schicht 12 mit vorangestelltem `<|im_start|>` | 29 494 |

Was damit ausgeschlossen ist:

- **Ein Fehler im Adapter.** Der nachgebaute Vorwärtslauf reproduziert die Logits des Modells (relative
  Abweichung 3e-6).
- **Eine andere Zählweise der Schicht.** Die Nachbarschichten haben mehr starke Links, nicht weniger.
- **Ein Starttoken.** Mit `<|endoftext|>` davor sinkt das mittlere Gewicht auf Position 0 von 0,39 auf
  0,22, und die Zahl starker Links steigt auf das Vierfache. `<|im_start|>` ändert fast nichts.
- **Links auf die eigene oder die vorherige Position.** Von den 29 568 Links zeigen 2 579 auf die
  eigene Position und 6 299 auf die vorherige. Ohne beide bleiben 20 690.

Die Links verteilen sich ungleich auf die Heads (48 Dokumente): 3 748, 7 559, 5 229, 7 206, 2 140,
9 574, 3 739, 42, 648, 53, 7 270, 2 473, 3 032, 2 040, 3 503, 1 747. Ein einzelner Head hat so viele
wie die Quelle für die ganze Schicht nennt.

Offen bleibt die Ursache. Möglich sind andere Texte (die Quelle nennt ihre Dokumente nicht), eine
Auswahl von Links oder Heads, die im Text nicht steht, oder eine Vorverarbeitung, die wir nicht kennen.
Folgen für uns: Cancellation und n80 sind Mediane über starke Links; eine andere Link-Menge kann sie
verschieben. Die Kalibrierung vergleicht deshalb nur Größenordnungen, berichtet die Zahl starker Links
je 24 Dokumente und macht sie nicht zum Kriterium (Präregistrierung, Abschnitt 10).
