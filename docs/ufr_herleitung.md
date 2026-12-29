# Warum UFR entstehen kann und was eine Konstante übernimmt

**Ein fester Vektor kann beim Lernen helfen, obwohl er nachträglich
wenig ersetzt.** Unter den drei Armen erreicht A3 mit seinem mittrainierten
Vektor je Head und Seite im Mittel die treuesten Attention-Muster (KA).
Ersetzt man den dichten Block im fertigen A2 durch seinen Mittelwert,
vermeidet man bei der nächsten Vorhersage (KN) rund **53,5 %** des
Schadens, den das Entfernen anrichtet. Bei KA steigt der Schaden um
**5,9 %**. Wie viel ein eigens an die KL angepasster Vektor schafft,
entscheidet N2 auf zurückgehaltenen Dokumenten.

Die Bremse ist eine eigene Hypothese. Ein Block kann eine Eingabe
brauchen, um genau im richtigen Moment zu bremsen. V8 prüft die
vorhergesagte Umverteilung der Attention. **Die Auswertung ist explorativ.
Das Studienurteil bleibt „nicht entscheidbar“.** Grundlage ist
[`ff3d314`](https://github.com/Erikiss/nofire/tree/ff3d314c016e50b60e7f5aec1914db0e7329aebd).

## 1 · Was die Originale zeigen

### Kumar, Clune, Lehman und Stanley (2025)

Eine **Unified Factored Representation** (UFR) verwendet dieselbe Funktion
über Kontexte hinweg und lässt unabhängige Eigenschaften getrennt verändern.
Bei einer **Fractured Entangled Representation** (FER) lösen mehrere
Teilmechanismen dieselbe Aufgabe redundant und koppeln Änderungen, die
getrennt möglich sein sollten. Für den Picbreeder-Schädel und eine durch
stochastischen Gradientenabstieg gelernte Kopie vergleichen die Autoren
die Aktivierungskarten der Neuronen beider bildgebenden Netze (CPPNs)
und variieren einzelne Gewichte, ergänzend auch zufällige Richtungen und
die Darstellung in Hauptkomponenten. Sie beurteilen qualitativ, ob sich
etwa die Mundöffnung isoliert verändern lässt, und geben dafür keinen
allgemeinen UFR-Score an. Als Erklärung vermuten sie, dass offene Suche
leicht weiterentwickelbare Zwischenlösungen begünstigt, sodass beim
Schädel die zufällig früh entdeckte Symmetrie an die späteren Gesichtsformen
vererbt werden konnte.

[Questioning Representational Optimism in Deep Learning, Abschnitte 1, 3–4, Abbildungen 4–6](https://arxiv.org/html/2505.11581v1#S3)
· [Reihenfolge und Abstammung, Abbildung 8](https://arxiv.org/html/2505.11581v1#S6.SS1)
· [offene Suche](https://arxiv.org/html/2505.11581v1#S6.SS5)
· [Kontrollen, Anhang F](https://arxiv.org/html/2505.11581v1#A6)

### BurnyCoder, auto-picbreeder

Ein Bild-Sprach-Modell wählt pro Generation ein Elternbild aus 25
Vorschlägen aus. Die Demo protokolliert unter anderem Wahl, Begründung,
Dauer und Wiederwahl des unverändert erhaltenen Elternbilds. In zehn
Generationen mit Seed 42 wählte `gpt-5-nano` dieses Bild bei acht von neun
Übergängen erneut, die Zufallskontrolle bei zwei von neun. Das README
führt das Paper als weiterführende Lektüre. Ohne Untersuchung der inneren
Faktoren oder Vergleich mit menschlicher Auswahl bleibt offen, ob bei
LLM-Auswahl UFR entsteht.

Öffentlicher Stand [`152e898` vom 9. Dezember 2026](https://github.com/BurnyCoder/auto-picbreeder/blob/152e8982f2a09fdaefa47de6c1c11c234a23a266/README.md#L526)
· [Auswahl](https://github.com/BurnyCoder/auto-picbreeder/blob/152e8982f2a09fdaefa47de6c1c11c234a23a266/src/components/EvolveGrid.vue#L663-L682)
· [LLM-Lauf](https://github.com/BurnyCoder/auto-picbreeder/blob/152e8982f2a09fdaefa47de6c1c11c234a23a266/docs/demo-llm-run.md#L5-L12)
· [Zufallswahl](https://github.com/BurnyCoder/auto-picbreeder/blob/152e8982f2a09fdaefa47de6c1c11c234a23a266/docs/demo-random-run.md#L5-L10)

### Barbero und Kollegen (2025)

Die Autoren deuten die Senke als Schutz vor übermäßiger Vermischung,
weil sich in Gemma 7B eine Tokenänderung mit Starttoken (BOS) schwächer
auf andere Positionen auswirkt als ohne BOS. Beim untersuchten
Apostroph-Head hat BOS den kleinsten Value-Vektor nach Norm, sein
Beitrag ist also plausibel klein und nicht zwingend null. Bei rund
120 Millionen Parametern und fünf Milliarden Trainingstokens nahm die
Senkenrate mit längerem **Trainingskontext** von 128 bis 2 048 Tokens zu,
was die Wirkung eines längeren Testprompts offenlässt. In Llama 3.1
mit 8B, 70B und 405B lagen 45,97 %, 73,49 % und 78,29 % der Heads über
der hier verwendeten Schwelle von 0,8 mittlerem Ersttokengewicht.
Tiefe und Head-Zahl wuchsen zusammen, die mittleren Schichten waren
aktiver, und weder ein isolierter Tiefeneffekt noch stetiges Wachstum
von Schicht zu Schicht ist damit belegt.

[Why do LLMs attend to the first token?, Abschnitte 2–4, Abbildungen 2, 4–6, Tabelle 1 und Anhang A](https://arxiv.org/pdf/2504.02732v4)

### Eriks Begriffe und die Grenzen der Zuordnung

**„State Space Hypothesis“.** Im hier gemeinten Zusammenhang mit
Faktorisierung, Dauerfeuer und Senke lässt sich keine eindeutige
Originalquelle zuordnen. Eine Beschreibung der im Netz erreichbaren
Zustände wäre eine mögliche Lesart. Welche
Aussage darüber gemeint ist, bleibt offen.

**„Coder Bottleneck“.** Der Name ist mehrdeutig. Bei
[O’Neill, Gumran und Klindt, Abschnitt 2.4 und Satz 3.1](https://arxiv.org/pdf/2411.13117v2)
ist die *Amortisationslücke* die Differenz zwischen dem Code des
gelernten SAE-Encoders und einem für jede Eingabe eigens optimierten
Code bei festem Decoder. Ihr Resultat über einfache Encoder gilt unter
spezifischen Annahmen zur Erzeugung dünn besetzter Daten.
Der [Information Bottleneck von Tishby, Pereira und Bialek (1999), Gleichung 15](https://arxiv.org/pdf/physics/0004057)
sucht eine komprimierte Darstellung Z der Eingabe X, die Information
über ein Ziel Y bewahrt, durch Minimierung von `I(X; Z) − β I(Z; Y)`.
N2 vergleicht zwei Arten, eine Konstante zu wählen, und misst keines dieser beiden Ziele.

**„P-Max“ und die Asymmetrie.** Ein konkreter Kandidat ist die
*Predictability Maximization* von Schmidhuber und Prelinger
([Bericht 1992, Abschnitt 4.1](https://people.idsia.ch/~juergen/predmax1992.pdf),
[Publikation 1993, Abschnitt 1, Gleichungen 1–4](https://people.idsia.ch/~juergen/predmax/node1.html)).
T₁ soll aus dem Kontext die von T₂ gelernte Klasse des nächsten Wortes
vorhersagen, etwa „Essbares“ nach „Henrietta isst“. Beide minimieren
den Vorhersagefehler, aber nur T₂ erhält im asymmetrischen Fall ein
zusätzliches Ziel, das triviale Einheitsklassen verhindert.
[Schmidhubers Predictability Minimization (1992), Abschnitt 5](https://people.idsia.ch/~juergen/factorial/node12.html)
wirkt innerhalb eines Codes, wo Prädiktoren jede Komponente aus den übrigen
schätzen und die Codierer den Vorhersagefehler zu vergrößern suchen.
Die Minimierung kommt als [zusätzliches Ziel](https://people.idsia.ch/~juergen/predmax/node6.html)
infrage, doch die Zuordnung von Eriks Kürzel bleibt eine Annahme.

## 2 · Was „symbolisch“ hier messbar heißt

Die Symmetrie im Schädel ist eine Regel, die an verschiedenen Stellen
verschiedene Pixel erzeugt. Ebenso kann eine feste Komponente in Q und K
je Token unterschiedlich wirken. Vor der Rotation setzen wir für den
dichten Anteil die Vektoren `c_Q` und `c_K` ein. Der Logit für die Query
an t und den Key an s ist dann bis auf den Skalierungsfaktor

```text
(R_t (q_rest(t) + c_Q)) · (R_s (k_rest(s) + c_K)).
```

Die Kreuzterme hängen von den übrigen Neuronen ab, die Drehungen R von
den Positionen. Die Konstante selbst liest kein Token. Sie besteht aus
**einem Satz von 64 Werten je Head und Seite** und wird überall identisch
eingesetzt ([Implementierung](../dauerfeuer/nullpunkt_measure.py), [Drehung](../dauerfeuer/adapters/base.py)). Ihr Erfolg misst Ersetzbarkeit unter diesem Eingriff. Eine
Eingabe verarbeitende Regel kann ebenfalls einheitlich und faktorisiert
sein. Umgekehrt kann ein konstanter Versatz mehrere Funktionen zugleich
verschieben. Deshalb lässt sich aus dem Anteil allein keine UFR ableiten.

### Gemeinsam mit dem Rest trainiert

Je kleiner die KL zum nativen Attention-Muster (KA), desto treuer ist
der Arm. A1 deckelt die Feuerrate je Neuron bei 7 %, A2 hält das
Gesamtbudget ohne Einzeldeckel, A3 ergänzt den gedeckelten Arm um den
statischen Pfad. Der [Befund, Abschnitte 1, 2 und 5](befund.md) ergibt
folgende Werte in Nat für Pythia-410m, Schicht 10.

| Heads | A3 | A2 | A1 | Kleinste KA |
|---|---:|---:|---:|---|
| alle 16 | 0,1631 | 0,1755 | 0,2055 | A3 |
| 5 positionelle | 0,0986 | 0,0804 | 0,1341 | A2 |
| 6 gemischte | 0,1693 | 0,1691 | 0,2208 | A2, fast gleichauf mit A3 |
| 5 inhaltliche | 0,2202 | 0,2782 | 0,2586 | A3 |

A3 gewinnt über alle Heads 0,0424 gegenüber A1 und 0,0124 gegenüber
A2. Bezogen auf die Lücke A1 − A2 beträgt der im Befund berichtete
Rückgewinn `R_KA(0) = 1,412` mit Intervall [1,316 bis 1,527].
Der Nenner ist hier die Lücke zwischen zwei trainierten Armen. A3
erhält zusätzliche Parameter außerhalb von Deckel und Budget. Die
Reihenfolge im Mittel lässt daher offen, ob A1 dieselbe Regel auf
viele seltene Neuronen verteilt oder A2 sie als zusammenhängende Gruppe
realisiert. Bei KN ist A2 in jedem Seed etwas schlechter als A1.

### Im fertigen A2 ersetzt

Für ein Maß m ist `S_m(c) = KL_m(nativ ‖ Ersatz c) − KL_m(nativ ‖ A2)`
der **zusätzliche** Schaden. Null entfernt auf beiden Seiten die Neuronen
mit mindestens 20 % Feuerrate. Der Anteil des vermiedenen Nullschadens ist

```text
F_m(c) = (S_m(Null) − S_m(c)) / S_m(Null),    falls S_m(Null) > 0.
```

F = 0 bedeutet ebenso viel Schaden wie beim Entfernen, F = 1 Rückkehr
zum Niveau von A2. Ein Wert über 1 zeigt eine Verbesserung gegenüber A2.
Bei nichtpositivem Nenner ist der Anteil undefiniert. Die folgende
Rechnung verwendet die gerundeten Schäden aus
[„Mittelwert statt Entfernen“, Abschnitt 5](befund.md#5-explorativ).

| Maß und Seed | S(Null) | S(Strommittel) | Vermiedener Schaden in Nat | F(Strommittel) |
|---|---:|---:|---:|---:|
| KA 0 | 3,72 | 3,91 | −0,19 | −5,11 % |
| KA 1 | 3,73 | 3,98 | −0,25 | −6,70 % |
| KA 2 | 3,73 | 3,95 | −0,22 | −5,90 % |
| KA, Mittel der Schäden | 3,7267 | 3,9467 | −0,2200 | −5,90 % |
| KN, Mittel der Schäden | 0,215 | 0,10 | +0,115 | +53,49 % |

Das Strommittel minimiert einen quadratischen Fehler in Q und K.
Sein Misserfolg bei KA begrenzt die Leistung einer KL-optimierten
Konstante nicht. Der Rang-8-Vergleich liest bereits die Eingabe.
Hier sind **0,392 Nat** der mittlere KA-Restschaden und
**etwa 0,57 Nat** die gesamte KA nach der Ersetzung
(0,1755 + 0,392). Die gerundeten Werte liefern keine neuen Intervalle.

### N2 ermittelt den Anteil auf Prüfdokumenten

Der [Nullpunkt-Fit](../dauerfeuer/nullpunkt_measure.py) passt pro Seed
zwei getrennte Konstantensätze an, einen für KA und einen für KN.
Das Modell bleibt eingefroren. Auf den 100 geraden Dokumentnummern
(ab 0) gewinnt je Ziel die kleinste Trainings-KL aus Adam-Endstand,
Null und Strommittel. Die Masken stammen wie im Raster aus allen
200 Dokumenten. Nur Fit und Auswahl sind vom Prüfteil getrennt.

Auf den 100 ungeraden Dokumenten berechnet der [Code](../dauerfeuer/nullpunkt_ufr_stats.py)
F für Strommittel und zielgleichen Fit über alle 1 024 Positionen.
KA mittelt die Heads der Klasse. Bei KN ersetzt der Lauf nur die
gewählte Klasse und lässt die übrigen Heads auf A2, daher sind die
Klassenwirkungen nicht additiv. Der gemeinsame Fit über alle Heads
bleibt für die Klassen fest. A3 dient im N2-Bericht als Vergleich mit
einem separat trainierten Arm.

Je Seed und im Seed-Mittel werden erst die Schäden gemittelt, dann
wird dividiert. Der Zähler enthält dieselben Dokumente wie der Nenner. Jede der 2 000 gepaarten Dokumentziehungen bildet den
Quotienten neu. Das 95-%-Perzentilintervall gilt bedingt auf die
gefundenen Konstanten und auf Ziehungen mit positivem Nenner. Der
Bericht zählt diese Ziehungen. Nahe null ist der Quotient instabil.
N2 misst den erreichten Anteil auf neuen Dokumenten ohne Garantie für
das globale Optimum. **Sein Rasterergebnis steht aus.**

## 3 · V8 prüft die Bremse in Schicht 10

**Vorhersage.** Nach dem Nullsetzen verliert die Senke Gewicht
gegenüber dem intakten A2. Gleichzeitig bekommen die Inhalts-Keys
in Summe mehr als im nativen Modell. Das soll in den positionellen,
gemischten und inhaltlichen Heads jeweils gelten.

Maßgeblich ist der [Vorhersageeintrag im Ledger](../checks/ufr/ledger.jsonl)
aus `17b0087`. Eine zweite Zeile präzisiert die numerische Null nach
einem synthetischen Gleichstand. Der [gemeinsame Lauf](../dauerfeuer/nullpunkt_ufr.py)
schreibt beides vor dem Lesen der Dokumente und Gewichte erneut fest.

### Zwei Vergleiche mit zwei Bezugspunkten

Für dasselbe Dokument, denselben Head und dieselbe Query ab t = 32
heiße die Attention unter Bedingung X jeweils p_X. Die **Senke**
ist hier die Position 0, das erste echte Token des Fensters ohne
zusätzliches BOS. **Inhalts-Keys** bezeichnet als Arbeitsdefinition alle
erlaubten Positionen 1 bis t einschließlich der eigenen. Auch Satzzeichen
und rein positionelle Verweise sind dabei. Für alle drei Bedingungen gilt

```text
B(X) = p_X(0)                   C(X) = Σ_{s=1…t} p_X(s)
ΔB   = B(A2) − B(Null)          ΔC   = C(Null) − C(nativ)
```

Beide Kontraste sollen positiv sein. Wir verwenden absolute Gewichte.
Nach einer Normierung auf die übrigen Keys wäre C immer eins.
Weil B + C = 1, gilt auch `ΔC = B(nativ) − B(Null)`. Die beiden
Bedingungen verlangen also, dass Null auf der Senke **unter beiden
Referenzen** liegt. Sie sind keine unabhängigen Belege.

Beispiel aus dem [Spielzeugmodell](../dauerfeuer/nullpunkt_ufr_toy.py).
Von 0,60 in A2 auf 0,20 bei Null fällt das Senkengewicht um 0,40.
Liegt die native Senke bei 0,50, gewinnen die Inhalts-Keys gegenüber
nativ 0,30. Bei nativen 0,10 fehlen ihnen 0,10, obwohl der erste
Vergleich identisch ist.

**Wo landet die Masse?** Je Inhalts-Key wird
`d_s = p_Null(s) − p_nativ(s)` berechnet. Der Lauf summiert die positiven
und die negativen Teile getrennt als Beträge. Gewinn minus Verlust
muss ΔC bis auf Rundung ergeben. Zusätzlich zeigt er den Saldo auf
Keys mit nativem Gewicht ≥ 0,30 gemäß der [Rasterdefinition starker
Links](../configs/pythia410m_core.yaml#L160-L165). Queries ohne solche
Keys gehen mit null ein. So wird sichtbar, ob mehr Gesamtmasse mit
einem Verlust gerade an den nativ wichtigen Positionen einhergeht.

[V5](laesion_herleitung.md) fragt nach dem Anteil von Key 0 am
**KL-Mehrschaden** des Mittelwerts gegenüber Null. Die nichtnegativen
KL-Beiträge allein verraten die Richtung der Gewichtsverschiebung
nicht. V8 liest darum die drei Attention-Muster direkt beim ohnehin
nötigen Nullpunkt-Abgleich.

### Entscheidung vor dem Lauf

- Alle 200 Dokumente, Fenster 0, Positionen 32 bis 1 023. Feste
  [Head-Klassen](charakterisierung.md#schicht-10-head-für-head).
  Queries, Heads innerhalb der Klasse, Dokumente und Seeds 0–2 erhalten
  auf der jeweiligen Ebene gleiches Gewicht.
- 2 000 gepaarte Ziehungen ganzer Dokumente mit Zurücklegen, Startwert 0.
  Je Kontrast zählt das 95-%-Perzentilintervall im Seed-Mittel.
  Kontraste mit Betrag bis 10⁻¹⁰ gelten je Schätzung als numerisch null.
  Die Intervalle erfassen keine neuen Trainingsseeds. Die Auswertung ist
  explorativ und verwendet keine Mehrfachkorrektur.

| Urteil | Je Klasse | Über alle drei Klassen |
|---|---|---|
| Bestätigt | Beide Untergrenzen > 0 | Alle sechs Untergrenzen > 0 |
| Widerlegt | Mindestens eine Obergrenze < 0 | Mindestens eine der sechs Obergrenzen < 0 |
| Offen | Alle anderen Fälle, auch Berührung von null ohne klare Gegenrichtung | Alle übrigen Fälle |

Die Zeile über alle 16 Heads, einzelne Seeds und die Verteilung auf
starke Keys sind deskriptiv. Ein gescheiterter Rasterabgleich führt
zum Abbruch ohne Urteil.

**Grenze der Interpretation.** Die verbleibenden ReLUs im selben
Head sehen nach dem Eingriff dieselbe Eingabe und feuern unverändert.
Der Eingriff ändert die zusammengesetzten Q/K-Vektoren und damit die
Konkurrenz im Softmax. Schon eine Verflachung der Verteilung kann der
Senke Masse entziehen. Ein positives V8 stützt die vorhergesagte
Umverteilung. Ob eine koordinierte Gruppe andere Neuronen hemmt,
was die Values schreiben und ob die Verschiebung nützt, bleibt offen.

## 4 · Was „VC des VCs“ vorhersagen würde

Die [VC-Dimension](https://doi.org/10.1137/1116025) bezeichnet die
größte Zahl von Punkten, auf denen eine Hypothesenklasse alle binären
Beschriftungen realisieren kann. Eine Schranke für die Attention-Masse
eines einzelnen trainierten Modells ist keine inverse VC-Dimension.
Als prüfbare Lesart von Eriks Rekursion nehme ich an, dass **jede
Schicht ihre eigene Begrenzung der Mischung braucht**.

**V7 testet diese Aussage nicht.** Die [festgeschriebene Regel](laesion_skalierung.md#vorhersage-und-gegenprobe)
prüft, ob die bedingte Reichweite ξ nach Entfernen der Senke mit der
Parameterzahl wächst und ob die reskalierten Abstandskurven besser
zusammenfallen. Pro Stand wird nur eine Schicht bei ähnlicher relativer
Tiefe untersucht. Das Senkengewicht wird daneben beschrieben. Weder
der dichte Block noch eine Wechselwirkung zwischen Ebenen wird dabei
manipuliert.

Die [beiden bisherigen CPU-Messungen](../checks/laesion/skalierung/bericht.md)
ergeben in positionellen Heads 0,0089 bei 70M und 0,1418 bei 160M,
in gemischten Heads 0,0068 und 0,1507. Die oft zitierte erste Reihe
betrifft also nur eine Klasse. Zugleich ändern sich Schichtzahl (6 auf 12),
Messort (2 auf 5) und die Zahl positioneller Heads (7 auf 3).
Bei 70M fehlt die inhaltliche Klasse. Die vorhandenen 410M-Werte aus der
Charakterisierung sind keine neue V7-Replikation. **V7 bleibt offen.**

### Benchmark-Bild „Senkenprofil über 24 Schichten“

![Die native Senke springt von Schicht 5 auf 6 und bleibt danach mit Schwankungen etwa auf einem Drittel.](ufr_senkenprofil.png)

Die [gespeicherten Messungen](../checks/charakterisierung/heads.json)
erlauben schon jetzt einen Blick entlang der Tiefe desselben Modells.
Das Mittel der 16 Heads steigt von 0,0187 auf 0,2873 zwischen Schicht
5 und 6. Von 11 auf 12 fällt es von 0,3549 auf 0,2742. Der Höchstwert
liegt in Schicht 20 bei 0,3572, der letzte bei 0,3093. Das spricht
gegen eine gleichmäßig zunehmende native Senke. Die Punkte sind
Head-Mittel über die ersten 64 Dokumente, keine Konfidenzintervalle.
Die [Grafik](../scripts/ufr_senkenprofil.py) verwendet die alte
Charakterisierung, deren Revisionsfeld leer ist.

### Festgelegte Tiefenvorhersage

1. **Rekursion im strengen Sinn.** Für jede Schicht mit entsprechendem
   A2-Eingriff und jede dort besetzte Klasse müssen beide V8-Kontraste
   positiv sein. Eine klare Gegenrichtung in einer Ebene widerspricht
   dieser universellen Fassung. Für eine Bestätigung müssten alle
   Ebenen die Regel erfüllen. Solange Ebenen fehlen und kein Gegenbeispiel
   vorliegt, bleibt sie offen. Selbst das würde lokale Bremsen zeigen.
   Für eine Bremse, die ihrerseits eine andere Bremse regelt, müsste
   zusätzlich die Wirkung eines Eingriffs in einer Ebene vom Zustand
   der anderen abhängen.
2. **Schwächere Vorhersage aus den bereits vorgesehenen V7-Ausgaben.**
   In jeder besetzten Klasse soll das native mittlere Gewicht auf Key 0
   sowohl bei 410M als auch bei 1.4B (je 24 Schichten) höher sein als
   bei 1B (16 Schichten). Die erste Paarung kehrt die Reihenfolge nach
   Parameterzahl um. Fehlt die Klasse bei einem der drei Endstände,
   bleibt der Vergleich offen. Sonst stützen zwei positive Differenzen
   die Richtung, eine negative spricht dagegen und der Rest bleibt
   offen. Das ist ein deskriptiver Vergleich der Punktwerte, weil sich
   auch Breite, Heads und Klassenzusammensetzung ändern.

Diese Vorhersagen ergänzen die Deutung von V7. Die Regeln von V1–V7
bleiben unverändert. Für dieses Bild und die Auswertung von V8 ist
kein zusätzlicher GPU-Lauf nötig.
