# Auftrag an Codex: Anker und Temperatur

Stand 31.12.2026. Auftraggeber ist Erik. Die Arbeit ist explorativ, das Studienurteil bleibt
„nicht entscheidbar“. Lege diesen Text zuerst unverändert als `docs/auftrag_anker.md` ab.

Es gilt der Rahmen aus `docs/auftrag_communities.md`, Abschnitt 2. Abweichend davon:

- **Branch:** `codex/dauerfeuer-anker`, abgezweigt von `codex/dauerfeuer-carmichael` (`286017c`).
  Dort liegen die gepinnten Pythia-Stände, die Dokumente und die Attention-Masken. Es kommen nur
  neue Dateien hinzu.
- **Läufe:** Teil 1 rechnest du selbst auf der CPU. Teil 2 baust und testest du, den Lauf startet
  Claude.
- **Ausgabe:** `OUT/explorativ/anker/`.

## 1. Worum es geht

Eriks Frage: Wirkt das Dauerfeuer wie eine Softmax-Temperatur? Wenn ja, gibt es dafür einen
Schalter, und hängt der am Anker?

- **Anker** ist die Attention-Senke auf Position 0. In Pythia-410m, Schicht 10, liegt dort im
  Mittel ein Drittel des Gewichts (0,331).
- **Dauerfeuer** sind die Q/K-Neuronen von A2 mit einer Feuerrate ab 20 % (`docs/befund.md`). Das
  sind gelernte Leser in Schicht 10, keine MLP-Neuronen. Mit einem Anker-Neuron im MLP können sie
  also nicht identisch sein. Prüfbar ist, ob sie den Anker lesen.

Anlass ist „Causal Mask in One Neuron“ (Bin Hu, arXiv 2612.47381). Ohne kausale Maske steigt der
Verlust stark. In 14 Modellen (Llama 3, Qwen2.5, Qwen3, Mistral) holt ein einzelnes MLP-Neuron an
einem beliebigen Token im Median 86 % davon zurück. Pythia ist nicht dabei. Gemessen ist dort der
Verlust, nicht das Senkengewicht. Ab wann im Training ein Neuron reicht, lässt das Paper offen.

**Eine Vorarbeit spricht dagegen, dass es in Pythia genauso ist.** Queipo-de-Llano u. a.
(arXiv 2510.06477, Abschnitt 3.3 und Anhang B.1) setzen in Pythia-410M an der ersten Position die
MLP-Beiträge der Schichten 5 bis 7 auf null. Die riesige Aktivierung verschwindet, die Senke
bleibt. „In Pythia hält kein einzelnes Neuron den Anker“ ist deshalb ein gültiges Ergebnis.

## 2. Teil 1: Was hält die Senke in Pythia?

**Aufgabe 1, bekannte Antwort.** Bau die Neuronensuche aus Anhang A des Papers nach. Sie braucht
nur Eingaben aus einem einzigen Token. An Qwen2.5-0.5B muss sie Schicht 2, Neuron 813 und
a* ≈ −1673 finden (Tabelle 1, ab 0 gezählt). Der Eingriff muss dort rund 90 % des Zusatzverlusts
zurückholen. Sonst halte an.

**Aufgabe 2, Suche in Pythia.** Nimm 70M, 160M und 410M aus `laesion_scaling.MODELS` und die
14 Stände aus `entstehung_models.CHECKPOINTS`.

- Berichte je Stand die Sprungschicht, das Neuron, a* und seinen Anteil am Sprung. Prüfe auch, ob
  der Sprung aus dem MLP kommt oder aus der parallelen Attention.
- Miss dann wie im Paper: bidirektional, sechstes Token, Präfixe mit 64, 256 und 512 Tokens. Wie
  viel holen die Isolation und der Eingriff an einem Neuron zurück? Für die Zwischenstände reichen
  64 Dokumente und die Länge 256.
- Ab welchem Stand holt ein Neuron mindestens die Hälfte zurück? Liegt der Zusatzverlust unter
  0,1 Nat, gib keinen Anteil an. Das Senkengewicht je Stand steht schon in
  `checks/entstehung/cpu.json`.

**Aufgabe 3, Ursache.** Nimm das normale kausale Pythia-410m und greif nur an Position 0 ein:

1. die fünf Neuronen nach Anhang E auf null;
2. die MLP-Beiträge der Schichten 5 bis 7 auf null, wie in der Vorarbeit;
3. die erste Zeile der Maske offen, sodass Token 0 das ganze Fenster sieht;
4. als Kontrolle zehnmal fünf zufällige Neuronen aus denselben Schichten.

Miss jeweils das Senkengewicht je Schicht und den Verlust. So trennt sich, ob einzelne Neuronen
die Senke halten oder die Isolation selbst.

**Aufgabe 4, Dosis.** Nur wenn Eingriff 1 die Senke in Schicht 10 um mindestens ein Viertel senkt:
Lass die vier anderen Neuronen auf null und gib dem stärksten das 0,001- bis 3-Fache von a*, in
logarithmischen Stufen. Halbieren sagt nichts, denn nach der LayerNorm zählt fast nur die Richtung.
Bei einem Normsprung wie in Qwen3-4B (Faktor 244) liegt sie schon beim 0,1-Fachen auf dem Endwert
(Kosinus 0,999). Ein Kippen ist es nur, wenn die Senke auf der Log-Skala schneller umschlägt als
diese Richtung.

## 3. Teil 2: Ist es eine Temperatur?

**Das Maß.** Je Head und Query ist P das native Muster und Q das Muster des Arms. B ist das Gewicht
auf Position 0, r das normierte Muster auf den Positionen 1 bis t. Dann gilt exakt:

```text
KL(P‖Q) = kl(B_P ‖ B_Q)                Dimmer
        + (1 − B_P) · KL(r_β ‖ r_Q)    Temperatur
        + (1 − B_P) · KL(r_P ‖ r_β)    Umsortieren
```

Dabei ist r_β proportional zu r_Q hoch β. β ist so gewählt, dass log r_Q unter r_β denselben
Mittelwert hat wie unter r_P. Jeder Teil ist ≥ 0. β > 1 heißt: Der Arm ist zu flach.

**Nullprobe.** Auch bloßes Rauschen sieht zum Teil wie Temperatur aus. In Claudes Probe mit
Zufallslogits waren es 10 bis 18 % der KL. Zentriere deshalb den Fehler log r_Q − log r_P um sein
r_P-gewichtetes Mittel, würfle sein Vorzeichen je Key und setze ihn wieder auf log r_P (acht
Ziehungen, B_Q bleibt). Den Temperaturteil dieser Nullprobe ziehst du von der Temperatur ab und
schlägst ihn dem Umsortieren zu. Die Summe bleibt exakt.

**Aufgabe 5, was kauft das Dauerfeuer?** In A1 ist es verboten, in A2 erlaubt. Zerlege KA für beide
Arme (Seeds 0 bis 2, 200 Dokumente, Fenster 0). Welcher Teil trägt die Lücke KA(A1) − KA(A2)? Es
zählen die 11 positionellen und gemischten Heads. In den inhaltlichen Heads ist die Lücke negativ,
berichte sie getrennt.

**Aufgabe 6, was kauft eine Konstante?** Dasselbe für A1 gegen A3. Der statische Vektor von A3 ist
Dauerfeuer in Reinform: immer an, immer gleich.

**Aufgabe 7, lesen die Arme den Anker?** Nur wenn ein Eingriff aus Aufgabe 3 die Senke in Schicht 10
mindestens halbiert. Wiederhole die Messung mit diesem Eingriff. Folgt das Senkengewicht von A1, A2
und A3 dem nativen? Welche dichten Key-Neuronen schalten an Position 0 um?

## 4. Fallen

- **Das Dauerfeuer abzuschalten, beantwortet die Frage nicht.** Vom nativen Muster ist A2 ohne den
  dichten Block 3,90 Nat entfernt, mit dessen Mittelwert 4,12. Die Gleichverteilung liegt bei 3,96.
  (Claudes Rechnung aus `docs/befund.md` und `checks/entstehung/cpu.json`, 200 und 64 Dokumente.)
  Vom Muster bleibt also praktisch nichts, und daran lässt sich keine Temperatur ablesen.
- **Den dichten Block zu skalieren, hilft auch nicht.** Er trägt 98 % der Logit-Kovarianz, also ist
  das per Konstruktion fast eine reine Temperatur. Es taugt nur als Test des Codes.
- **Masken.** `attention_mask=None` ist kausal, auch bei `entstehung_prefix.mask("all")`.
  Bidirektional braucht eine Maske aus Nullen. Bidirektional und bei offener erster Zeile zählt nur
  der Verlust an der letzten Position, weil frühere Positionen ihr Ziel schon sehen.
- **GELU.** Stark negative Aktivierungen gibt es in Pythia nicht. Ein Anker-Neuron müsste positiv
  sein.
- **Zeitlücke.** Zwischen den Trainingsschritten 512 und 1 000 gibt es keine Pythia-Stände. Genau
  dort steigt die Senke von 0,3 auf 3,3 %. Was darin zuerst kommt, bleibt offen. Ob A2 bei 512 schon
  Dauerfeuer bildet, klärt der Auftrag zur Entstehung, nicht dieser.
- **Grundrate.** In 70M und 160M feuern rund 40 % aller MLP-Neuronen auf mindestens 20 % der Tokens
  (`bericht_carmichael.md`). Dass ein Anker-Neuron dazugehört, sagt deshalb wenig.

## 5. Vorhersagen

Schreib sie mit einer Regel für bestätigt, widerlegt und offen ins Laufbuch, bevor du etwas misst.
Vergeben sind V1 bis V15, V18 und V19. Die Intervalle stammen aus 2 000 Ziehungen ganzer Dokumente.

V20 und V21 gelten nach Abzug der Nullprobe.

- **V20, Erik in Claudes Worten:** Die Temperatur trägt mehr als die Hälfte der Lücke aus Aufgabe 5.
- **V21, Claude:** Die Temperatur trägt weniger als ein Viertel, das Umsortieren mehr als die Hälfte.
- **V22, Claude:** In Pythia-410m senken die fünf Neuronen die Senke in Schicht 10 um weniger als die
  Hälfte. Die offene erste Zeile senkt sie um mehr als die Hälfte.

## 6. Was danach kommt

Die Suche nach einem Schalter gehört nicht zu diesem Auftrag. Sie folgt nur, wenn Dimmer oder
Temperatur in Aufgabe 5 mindestens ein Viertel der Lücke tragen, gerechnet mit der unteren Grenze
des Intervalls.

## 7. Lieferung

- **Code:** `dauerfeuer/anker*.py`, gestartet mit
  `python -m dauerfeuer.anker --stage senke|temperatur --out OUT --data-root DATA`.
- **Eingaben für Teil 2:** A1, A2 und A3 aus dem Hauptraster oder seiner Sicherung. Der Lauf braucht
  nur KA und muss auch ohne GPU durchlaufen.
- **Abgleich vor Teil 2:** Die Summe der drei Teile muss KA aus dem Raster je Arm und Seed treffen,
  mit der Toleranz `nullpunkt_measure.GRID_ATOL`. Sonst bricht der Lauf ab.
- **Tests auf der CPU, ohne Netz:**
  - Isoliertes Token, Ein-Token-Eingabe und erstes Token haben dieselben Zustände.
  - Die drei Teile sind ≥ 0 und ergeben zusammen die KL.
  - Nur die Senke verschoben ergibt 100 % Dimmer. Nur der Inhalt skaliert, bei gleicher Senke,
    ergibt 100 % Temperatur. Reines Rauschen liegt nach der Nullprobe unter 10 % Temperatur.
- **Aufwand:** Für Teil 1 sind fünf Stunden auf vier CPU-Kernen das Ziel. Reicht das nicht, nimm
  weniger Dokumente und schreib es dazu.
- **Doku:** `docs/anker.md` mit den Ergebnissen aus Teil 1 und `docs/anker_rueckgabe.md` mit Befehl,
  Laufzeit, Speicher, Annahmen und einem kurzen Schlusstext für Claude.
