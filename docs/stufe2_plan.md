# Zweite Stufe: Plan

Die zweite Stufe beginnt erst, wenn die erste steht, also ein Befund nach der Entscheidungsregel
vorliegt. Hier steht, was dann gebaut wird und worauf es sich stützt. Gebaut oder gelaufen ist davon
nichts. Die Fundstellen stehen in der [Quellenprüfung](quellenpruefung.md), Abschnitte 3 und 4.

Beide Teile lesen dieselben Ergebnisdateien der ersten Stufe: die gewählte Schicht, die dichten Mengen
aus Arm 2, die Regressionsmatrizen der Zerlegung (`decompose/*.npz`) und die gefalteten Gewichte aus
Arm 4. Neue Trainingsläufe der ersten Stufe braucht es nicht.

## Teil A: Parameter Decomposition auf den nativen W_Q und W_K

**Frage.** Spannen die häufig aktiven Komponenten, die VPD in den nativen Q- und K-Gewichten der
gewählten Schicht findet, denselben Unterraum auf wie der Block aus Arm 2 und der dichte Pfad aus
Arm 4, auch über Head-Grenzen hinweg?

**Was die Quellen dafür hergeben.**

- VPD zerlegt jede Matrix in Rang-1-Subkomponenten U_c V_c^T und lernt für jede eine kausale Wichtigkeit
  pro Token. In der Arbeit sind Q und K jeweils über alle Heads einer Schicht zusammengefasst, eine
  Komponente darf also über Heads reichen. Genau so fanden die Autoren das fast immer aktive
  Vorgänger-Token-Paar (Dichte 96,7 % und 99,8 %).
- Biases zerlegt VPD nicht. Der native Q/K-Bias von Pythia muss getrennt geführt werden. Das ist hier
  kein Nebenpunkt: Der konstante Anteil ist ein Kandidat für Dauerfeuer.
- Belegt ist die Methode bis zu Modellen mit 67 M Parametern. Pythia-410m liegt darüber, und das Repo
  erwartet, dass man sein Zielmodell selbst anbindet. Für einzelne Matrizen gibt es am Tag
  `torch-oracle` eigenes Werkzeug (`pd-lm-layerwise`).

**Schritte.**

1. Anbindung: Pythia-410m als Zielmodell, zerlegt werden nur W_Q und W_K der gewählten Schicht, alles
   andere bleibt fest. Ausgangspunkt ist der Stand am Tag `vpd-paper` mit den dort veröffentlichten
   Einstellungen; jede Abweichung wird notiert.
2. Test mit bekannter Antwort, bevor etwas gedeutet wird. Ein kleines Modell bekommt eine von Hand
   gesetzte, immer aktive Rang-1-Komponente in Q und K (ein reines Abstandsmuster). VPD muss sie als
   dichte Komponente wiederfinden. Findet es sie nicht, ist Teil A nicht entscheidbar.
3. Druck der Frequency-Minimality prüfen: denselben Lauf mit dem Koeffizienten der Arbeit, mit einem
   Zehntel und mit null. Berichtet wird, wie viele Komponenten mit Dichte ab 20 % jeweils übrig bleiben
   und wie viel der Attention-Funktion sie tragen. Verschwinden sie nur mit dem Koeffizienten der
   Arbeit, drückt die Strafe das Dauerfeuer weg, und gedeutet wird der Lauf ohne sie.
4. Vergleich mit der ersten Stufe im Funktionsraum, mit demselben Maß wie dort: Kosinus der
   zentrierten Logit-Karten, die (a) die dichten VPD-Komponenten, (b) der Block aus Arm 2 und (c) der
   Pfad aus Arm 4 auf denselben Dokumenten beitragen, pro Head. Dazu der Lese-Unterraum über kanonische
   Korrelationen. Zusätzlich über Heads hinweg, wie es der Auftrag verlangt: für jede dichte
   VPD-Komponente die kanonischen Korrelationen ihrer Leserichtung mit der Vereinigung der
   Lese-Unterräume der Blöcke (und Pfade) aller Heads, die sie berührt (unter der Kovarianz des
   Schichteingangs), und der Kosinus der über diese Heads verketteten zentrierten Logit-Karten.
5. Vergleichsbasis: die Rang-r-Regression der ersten Stufe. VPD zählt als besser, wenn seine r
   dichtesten Komponenten bei gleichem r mehr vom Schaden auffangen, den das Entfernen des dichten
   Anteils anrichtet, als die Regression, und zwar über die Seed-Streuung hinaus.

**Offen und deshalb Annahme.** Rechenzeit (nicht geschätzt, weil kein Lauf in dieser Größe belegt ist;
vor dem ersten echten Lauf steht eine Messung an einem Zehntel der Schritte), Zahl der Subkomponenten
pro Matrix, Trainingstext (dieselben Dokumente wie in Stufe 1).

## Teil B: Centered J-Lens für Pythia

**Fragen.** Wie viel vom Schreib-Effekt des dichten Pfads liegt in dem mittleren Residuum, das die
Zentrierung ohnehin abzieht, und wie viel ist inhaltlich lesbar? Ändert sich die Lesung, wenn ein
einzelnes starkes Query-Key-Paar abgeschaltet wird?

**Was die Quellen dafür hergeben.**

- Die Jacobian-Lens liest einen Zustand h der Schicht ℓ über die gemittelte Jacobi-Matrix J_ℓ vom
  Residuum dieser Schicht zum Residuum am Ausgang. Die zentrierte Variante zieht pro Schicht das
  Korpus-Mittel des Residuums ab, zentriert die Unembedding-Zeilen über das Vokabular und ordnet
  Tokens nach dem Kosinus zwischen (W_U − Mittel) · J_ℓ und h − Mittel.
- Code gibt es nur für den unzentrierten Teil (`anthropics/jacobian-lens`). Dessen eingebautes
  Pythia-Layout passt nur zu älteren `transformers`-Versionen; mit der hier verwendeten muss das Layout
  ausdrücklich angegeben werden. Die Voreinstellung dort hängt ein `<|endoftext|>` vor jeden Text;
  Pythia wurde ohne Starttoken trainiert.
- Für die unzentrierte Lens gibt es fertige Schätzungen für `EleutherAI/pythia-410m` an 14
  Checkpoints (Hugging Face `jspace-emergence-paper/pythia-jlens-fits`, zu arXiv 2612.06539v1;
  1 000 Texte zu 128 Tokens aus WikiText-103, float32, mit vorangestelltem `<|endoftext|>` nach der
  Voreinstellung des Referenzcodes). Sie sind unzentriert, auf anderem Text geschätzt und Pickle-Dateien
  eines Dritten (nur mit `weights_only=True` laden). Einzelheiten in docs/quellenpruefung.md,
  Abschnitt 4.
- Getestet ist die zentrierte Variante nur an Modellen ab 4 Mrd. Parametern. Anthropic selbst lässt
  offen, ob kleinere Modelle überhaupt lens-lesbare Zustände haben, und nennt das erste Drittel der
  Schichten „noisy and largely uninterpretable“.
- Nicht festgelegt sind: der Umgang mit Pythias Schlussnormierung (LayerNorm mit Skala und
  Verschiebung; ein Kosinus lässt die Verschiebung fallen), die Stichprobe für die Mittelwerte, das
  Starttoken, die Rechengenauigkeit. Das sind Annahmen, die vor dem Lauf festgeschrieben werden. Zur
  Skala der Schlussnormierung gibt es einen Hinweis aus einer Nachprüfung an GPT-2: Für Maße auf den
  Lens-Vektoren selbst (und der Kosinus ist eines) wird sie dort eingerechnet, und bei einem der
  geprüften Modelle ändert das die Aussage. Beide Varianten werden deshalb gerechnet.

**Schritte.**

1. Jacobi-Matrizen für die Ausgänge aller Blöcke von Pythia-410m schätzen (Ziel: Ausgang des letzten
   Blocks), in float32, ohne Starttoken, auf Dokumenten aus dem zurückgehaltenen Strom.
   Gegenprobe: Mit den Einstellungen der veröffentlichten Schätzung (WikiText-103, 128 Tokens,
   vorangestelltes `<|endoftext|>`) muss unsere Schätzung für `step143000` die veröffentlichte Datei
   bis auf Stichprobenrauschen treffen. Erst danach zählt die Schätzung ohne Starttoken auf unserem
   Text.
2. Verdrahtung prüfen: Am letzten Block muss die Lens die tatsächlichen Top-Tokens des Modells exakt
   wiedergeben. Sonst ist das Unembedding falsch angeschlossen.
3. Liest sie Sinnvolles? Drei Maße pro Schicht, jeweils zentriert und unzentriert und neben der
   Logit-Lens: Trefferquote für das tatsächlich nächste Token, Anteil wortartiger Top-Tokens, Abstand
   zum Zufallsniveau unter zufälligen Drehungen. Vorab festgelegte Hürde: Die zentrierte Lens muss in
   der gewählten Schicht und allen späteren das Zufallsniveau schlagen. Schlägt sie es dort nicht, endet
   Teil B mit genau diesem Ergebnis.
4. Schreib-Effekt des dichten Pfads: Der Pfad schreibt nicht ins Residuum, sondern in q und k. Sein
   Effekt ist die Änderung des Attention-Outputs der Schicht, wenn man ihn abschaltet (Arm 4) oder den
   Block durch nichts ersetzt (Arm 2). Diese Änderung wird in ihren Mittelwert über Tokens und den Rest
   zerlegt. Berichtet werden der Varianzanteil des Mittelwerts und die Lesung des Rests durch die Lens,
   daneben dieselben Zahlen für Zufallsmengen sparsamer Neuronen mit gleichem Credit.
5. Ein einzelnes starkes Paar abschalten (aus den Paar-Prüfungen der ersten Stufe, nur Paare, die dort
   nicht als gemeinsamer Kontext eingestuft sind) und die Lesung am Query-Token vorher und nachher
   vergleichen, gegen dieselbe Abschaltung eines gleich starken, aber unbeteiligten Paars.

## Reihenfolge und Abbruch

Erst Teil A, Schritt 2, und Teil B, Schritte 2 und 3: Das sind die Tests mit bekannter Antwort. Trägt
einer nicht, wird der betreffende Teil nicht gedeutet. Vor dem ersten deutenden Lauf bekommt die zweite
Stufe eine eigene kurze Präregistrierung mit denselben Regeln wie die erste (Hash, Nachtrag, getrennte
Befund-Datei).
