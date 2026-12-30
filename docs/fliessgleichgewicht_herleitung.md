# Wann strömt das Dauerfeuer?

Ein gleichbleibender Anteil feuernder Neuronen ist mit einem gerichteten Umlauf vereinbar.
Im Dreiering misst die gerichtete Fläche diesen Umlauf und trennt gegenläufige Bedingungen.
Ob Pythias Dauerfeuer mehr davon trägt als gleich häufig feuernde Zufallsleser, entscheidet erst der Rasterlauf.

Diese Auswertung ist explorativ. Das [Urteil](befund.md#1-urteil-nicht-entscheidbar) bleibt
**nicht entscheidbar**. Grundlage ist [`902b09f`](https://github.com/Erikiss/nofire/tree/902b09f19652075c35692768e210c339cfa031c1).
Die [Rückgabe](fliessgleichgewicht_rueckgabe.md) enthält Aufruf, Kosten und Annahmen.
Es gibt keinen Eingriff in Optimierung, Trainingsziel oder Feuerraten der gespeicherten Arme.

## Gleichgewicht, Zeitrichtung und ein beobachtbarer Ausschnitt

Sei P die bedingte Übergangsmatrix auf einem endlichen zusammenhängenden Träger
mit positiven Gegenkanten. Gilt auf jeder Kante

```text
log P(a,b) − log P(b,a) = φ(b) − φ(a),
```

dann verschwinden die Summen auf Rundwegen. Umgekehrt definiert die Summe auf
einem Weg vom selben Ausgangspunkt nach a eine wegunabhängige Funktion φ(a),
wenn alle Rundwegsummen verschwinden. Mit π(a) proportional zu exp φ(a) gilt
π(a)P(a,b) = π(b)P(b,a). In Stationarität ist die gemeinsame Paarverteilung
J(a,b) = π(a)P(a,b) also symmetrisch. Die Gleichung für bedingte Wahrscheinlichkeiten
und der Test auf gemeinsame Paare brauchen diese Unterscheidung. Eine unidirektionale
Kante mit positiver Masse verletzt die Symmetrie bereits ohne Logarithmus.

Die Dokumente sind endlich, das Modell ist kausal, die beobachteten Zustände
müssen keine Markow-Kette bilden. Wir prüfen die Symmetrie **eines Schrittes in
ausgewählten Merkmalen**. Weder Stationarität noch eine Funktion φ für die gesamte
Dynamik folgen daraus. Selbst ein exakt symmetrisches Paar kann eine Asymmetrie
längerer Folgen verbergen. Außerdem bezeichnet „Gleichgewicht“ im Auftrag den
Fall ohne **eigenen** Überschuss. Dann kann sehr wohl eine Strömung im Eingang
vorliegen. Ein breites Intervall um null lässt die Zuordnung offen.

## Was die Originalarbeiten belegen

**Zwei Eigenschaften.** [Lehman und Stanley, Abschnitt 2.1, S. 2–3](https://arxiv.org/pdf/2611.11020v1#page=2)
definieren *unified* als einmalige Kodierung und Wiederverwendung einer Regelmäßigkeit.
*Factored* heißt, dass sich unabhängige Faktoren getrennt verändern lassen.
[Kumar et al., S. 2–3 und Abschnitte 3–4](https://arxiv.org/pdf/2505.11581v2#page=3)
sprechen von einer Tendenz, dass getrennte Teillösungen einander beeinflussen. Sie
untersuchen UFR und FER als Gegenpole. Für den Mischfall „aufgespalten und trotzdem
faktorisiert“ geben sie keinen eigenen Test an. [Abschnitt 6.1, Abb. 8–9](https://arxiv.org/pdf/2505.11581v2#page=17)
diskutiert, wie der Picbreeder-Schädel eine früh gefundene Symmetrie erbte.
Diese Reihenfolge beim **Lernen** ist von der Reihenfolge der **Tokens** zu unterscheiden.
A2 und A2dense vergleichen zwei Startbedingungen bei gleichem Budget. Damit lässt sich
die Wirkung einer geänderten Reihenfolge von Lerninhalten nicht isolieren.
Die Gleichsetzung mit Gleichgewicht stammt von Erik. V13 prüft eine Folge dieser
Hypothese. Schon eine einzige, überall gleiche Funktion kann einen Ring vorwärtsschalten.

**Lokale Zeitrichtung.** [Lynn et al., Gl. 3–4](https://arxiv.org/pdf/2112.14721v2#page=1)
vergleichen die gemeinsame Verteilung aufeinanderfolgender Zustände mit der Verteilung
in umgekehrter Reihenfolge per KL-Divergenz. Das erlaubt gleichzeitige Wechsel.
Erst die Zerlegung ab Gl. 5 verlangt, dass höchstens eine Komponente je Schritt wechselt
(siehe Text nach Gl. 14). Schon ein Schritt des Rings wechselt zwei Neuronen.
Die Netzhautdaten in dieser Arbeit zeigen auch bei zeitlich symmetrischem Reiz
eine Richtung. [Li und Zhong, Abschnitte 3–4, Gl. 1 und 3](https://arxiv.org/pdf/2612.05007v1#page=3)
kehren die Reihenfolge ganzer Textstücke bis hin zu einzelnen Tokens um. Die Differenz
der Logwahrscheinlichkeiten beider Texte je UTF-8-Byte misst eine Präferenz des Modells
auf der Ausgabeseite. Welche internen Leser sie tragen, bleibt damit offen.

**Gerichtete Fläche.** [Gnesotto et al., „Dissipative component analysis“, Gl. 6](https://doi.org/10.1038/s41467-020-18796-9)
messen die pro Zeit überstrichene orientierte Fläche in Koordinatenpaaren
(*area enclosing rate*). Setzt man für die Ableitung die Änderung je Token ein,
ergibt sich bis auf die Wahl des Umlaufsinns genau die halbe Differenz aus
zeitversetztem zweitem Moment und seiner Transponierten. Auch dort werden die
Koordinaten geweißt. Die Herleitung einer Entropieproduktion für lineare stochastische
Dynamik mit Diffusionsmatrix lässt sich nicht auf die ReLUs übertragen. Die zugehörigen
Drehebenen liefern keine Gewähr für getrennt arbeitende Neuronengruppen.
[Deco et al., INSIDEOUT, Gl. 4–7](https://doi.org/10.1038/s42003-022-03505-7)
vergleichen ebenfalls Vor- und Rücklauf, transformieren dafür aber jede verzögerte
Korrelation einzeln mit −½ ln(1−r²). Das verliert das Vorzeichen und hängt von der Basis ab.

**Schätzung.** Für Paare (x,y) mit Merkmal xyᵀ ist der Kern zwischen (x,y) und (u,v)
gleich (x·u)(y·v). Ein Viertel der quadrierten *Maximum Mean Discrepancy* (MMD)
zwischen Vor- und Rücklauf ist damit das Quadrat der Frobeniusnorm der gerichteten
Flächenmatrix. [Gretton et al., Lemma 6 und Gl. 4, S. 728–729](https://jmlr.org/papers/v13/gretton12a.html)
geben die Schätzung aus Produkten verschiedener Beobachtungen an. Hier gehören
Vor- und Rücklauf paarweise zusammen, und die unabhängigen Einheiten sind Dokumente.
Das ist eine Anpassung. Dieser Kern sieht nur zweite Momente. Höhere Ordnungen können
einen Zeitpfeil enthalten, selbst wenn alle gemessenen Flächen verschwinden.

## Das Maß und sein Vorzeichen

[Implementierung](../dauerfeuer/fliessgleichgewicht_mass.py) ·
[Fünf Prüfsteine](../tests/test_fliessgleichgewicht.py) ·
[Weitere Gegenproben](../tests/test_fliessgleichgewicht_fallen.py)

Je Head und Seite ist x(t) der Vektor aus **allen 128** Indikatoren 1[ReLU > 0].
Das ist die ursprüngliche Bedeutung von Feuern. Die kontinuierliche ReLU-Höhe
wird für die Schiefe, die Ersatzabbildung und die Eingriffe benötigt. Ein
einzelnes Bit kann keinen Umlauf zeigen. Die Zahl der Wechsel 0→1 minus 1→0
ist der letzte Wert minus dem ersten. Das verschwindet in stationärer Erwartung,
am Rand eines endlichen Abschnitts kann eins bleiben. Für eine Koordinate
verschwindet der antisymmetrische Anteil genau.

Für eine Bedingung C zählen innerhalb des Dokuments d nur benachbarte Paare,
deren **beide** Tokens zu C gehören. Es wird nie über eine Lücke gesprungen.
Die beiden Endpunkte jedes Paars gehen mit gleichem Gewicht in den gemeinsamen
Mittelwert des Dokuments ein. Seien x und y die so zentrierten linken und
rechten Zustände und n_d die Zahl gültiger Paare. Wir bilden

```text
C₀ = Σ_d Σ_Paare (xxᵀ + yyᵀ) / (2 Σ_d n_d)
W  = U Λ^(−1/2)       für die getragenen Eigenrichtungen von C₀
A_d = Wᵀ [Σ_Paare (xyᵀ − yxᵀ) / 2] W
S  = ‖E[A pro Paar]‖²_F .
```

Die numerische Grenze für die Pseudoinverse ist `rrr.METRIC_EIG_REL` relativ
zum größten Eigenwert. Eine konstante Koordinate trägt null bei. Die Weißung
macht Abstände auf dem beobachteten Träger vergleichbar. Bei einer injektiven
linearen Umkodierung spannen die geweißten Beobachtungen dieselbe Spalte im
Raum der Beispiele auf, bis auf eine orthogonale Basisänderung. Also bleiben
Frobeniusprodukte gleich. Das umfasst Permutieren, Verdoppeln einer einzelnen
Spalte und den Basiswechsel der kontinuierlichen Daten. Positive Skalierung der
ReLUs erhält bereits die Bits. Eine Drehung der **Ausgabe** q oder k ändert die
Bits überhaupt nicht. Eine Mischung *vor* der Schwelle kann andere Bits erzeugen.
Kopien einer Messung bekommen im Invarianztest auch Kopien ihrer Kontrollen.
Neu gezogene Zufallsleser, Rundung nahe Rangverlust und die Suche nach benannten
Neuronen sind keine solchen Koordinatentransformationen.

Die Stärke trägt kein Vorzeichen. Daher bleibt pro Head zusätzlich ein
gerichtetes Koordinatenpaar erhalten. Es hat im ersten Fenster die größte
positive ungeweißte Fläche über alle Paare. `oriented_edge` und `signed`
zeigen seinen Verlauf für alle Bedingungen und beide Fenster. Eine Umkehr
wechselt das Vorzeichen. Eine andere Wahl der Basis kann diesen **einzelnen**
Eintrag ändern. Die Karte zeigt die Stärke und ihren Überschuss.

### Endliche Stichprobe

Wir entfernen alle Selbstprodukte. Für die Ziehhäufigkeit w_d des ursprünglichen
Dokuments und G_de = ⟨A_d,A_e⟩ lautet der Schätzer

```text
Ŝ(w) = Σ_{d≠e} w_d w_e G_de / Σ_{d≠e} w_d w_e n_d n_e .
```

Die beobachtete Zeile hat lauter Einsen. Bei Mehrfachziehung bleibt die
**gesamte** Diagonale ausgeschlossen. Die Reihenfolge von Tokens innerhalb
eines Dokuments bleibt erhalten. Ein fehlender Nenner ergibt keinen Wert.
Es wird vor dem Mitteln nichts bei null abgeschnitten. Negative Werte sind
möglich. Das Entfernen der Diagonale beseitigt den positiven Beitrag des
Quadrats der Messfehler innerhalb der Dokumente. Fest geschätzte Weißung,
Rang, Schwellen, Masken und die Zentrierung pro Dokument verhindern eine
allgemeine Garantie exakter Erwartungstreue. Bei nur einem Paar im Dokument
verschwindet seine zentrierte Fläche. `support` zeigt auch die Zahl der
Dokumente mit wenigstens zwei Paaren. Seltene Kategorien sind vorsichtig zu lesen.

### Bekannte Antworten

1. Die drei Lücken sind gleich wahrscheinlich. Jedes Bit hat Erwartung 2/3,
   je zwei verschiedene Bits haben gemeinsames zweites Moment 1/3. Mit p und q
   als Wahrscheinlichkeiten für Vor- und Rückschritt ergibt die Paar-KL
   (p−q) ln(p/q). Auf der Ebene senkrecht zu (1,1,1) hat der gerichtete Anteil
   nach Weißung zwei Singulärwerte von je √3 |p−q| / 2. Damit ist S = 1,5 (p−q)².
   Bei 0,6 und 0,1 ergeben sich **0,375** oder bei KL **0,89588 Nat**.
   Bei 0,3 und 0,3 ist beides null. Die Stichprobe im Test zählt die Übergänge exakt.
2. Mischen der Zustandszeilen je Dokument zerstört den Umlauf. Die CPU-Probe mit
   32 Mischungen liefert im Mittel 0,003857 mit Selbstprodukten und 0,000080 ohne sie.
3. Kopieren, Umordnen, positive Skalierung, gemeinsame Transformation der Kontrollen
   und orthogonale Drehung im kontinuierlichen Raum lassen den Wert im Test gleich.
4. Die Produkttabelle zweier unabhängiger Ringe liefert die beiden Dreiergruppen
   mit Störung null. Beim gemischten Code ist jedes Bit das Produkt je eines
   Bits beider Ringe. Auch die beste von der Suche gelieferte Aufteilung zeigt
   Störung. Die Suche liefert **Kandidaten** und für diese einen Messwert.
5. Beschränkt man die reversible Kette auf jede der sieben nichtleeren
   Zustandsmengen, bleibt S null. Im vorwärts und rückwärts laufenden Ring
   erhält man je 0,375 mit entgegengesetzten Flächen und gepoolt null.
   Bei zufälliger Annahme eines Tokens mit Wahrscheinlichkeit ¼, ½ oder ¾ je
   nach Zustand erzeugt alleinige Auswahl des Ziels dagegen 0,15 ln 3 ≈ 0,165 Nat.
   Die beidseitige Auswahl ergibt null.

Die letzte Aussage gilt für gemeinsam umkehrbare Zustände und Markierungen.
Ein Label, das nur bei einem Schritt im Uhrzeigersinn gesetzt wird, kann sogar
bei beidseitiger Auswahl einen Zeitpfeil auf einer reversiblen Kette erzeugen.
Wiederholung, Wortgrenzen und u enthalten Geschichte. Der Vergleich mit
gleich bedingten Zufallslesern ist deshalb wesentlich.

### Weitere verworfene Kandidaten

- Feuerrate und Vergleiche der Zustandsgeometrie wie CKA oder mutual kNN
  bleiben bei gemeinsamer Umordnung der Beispiele gleich. Die Reihenfolge
  müssten sie erst als Teil der Beobachtung erhalten.
- Empirische KL über alle 2¹²⁸ Muster enthält praktisch unbeobachtete
  Gegenkanten. Die Glättung würde die Größe dominieren. Der Flächentest
  tauscht Vollständigkeit gegen eine prüfbare zweite Ordnung.
- Die Normalform einer antisymmetrischen Matrix liefert immer Drehebenen.
  Auch Summengleichheit reicht nicht. Im Test verdoppeln zwei falsche Gruppen
  die Information über Ring A und sehen jeweils nur ein Bit von B. Ganze und
  summierte Stärke sind beide 0,75, die Störung beträgt dennoch 0,01878.
- Ein Abschalten ändert die übrigen Leser desselben Eingangs nicht. Erst an
  den decodierten Vektoren, Attention-Gewichten und Vorhersagen lässt sich
  eine Wechselwirkung des Eingriffs prüfen.

## F1 und F5 · Eingangsströmung, Raten und Abstürze

Die [Karte](../dauerfeuer/fliessgleichgewicht_karte.py) benutzt dieselben
Dokumente, [Head-Klassen](charakterisierung.md), [u-Gruppen](entropie.md)
und [Tokenkategorien](../dauerfeuer/semantik.py) wie die bisherigen Analysen.
Hinzu kommen die Pile-Teilmengen aus dem Manifest, die beiden Dokumentthemen
und das Komplement des Wortinneren. Die Maske für hohes u beginnt am
70. Perzentil des jeweiligen Fensters. Position 0 trägt kein u. Die
separaten dichten Mengen folgen exakt dem Float64-Vergleich der gespeicherten
Rate aus Fenster 0 mit 0,20. Diese Grenze dient allein dem Bezug zum Befund.

Pro Seed, Seite und Head entstehen zwei Kontrollen mit derselben Breite.
Eine liest gaußsche Zufallsrichtungen des nativen Eingangs x von Schicht 10.
Die andere liest gaußsche Linearkombinationen der auf Einheitsnorm gebrachten
Encoderzeilen desselben Heads. Beide sehen denselben Eingang **vor** der
ReLU. Die Zufallszahlen sind für beide Starts und Fenster gekoppelt.
Pro Bedingung und Spalte feuert die Kontrolle an genau so vielen der
beteiligten Tokenpositionen wie der echte Leser. Jede Position zählt für
die Rate einmal, auch wenn sie an zwei Paaren liegt. Die größten Projektionen
werden gewählt, Gleichstände reproduzierbar gelost. Das ist eine
Randverteilungsanpassung ohne Zugriff auf die Übergangsrichtung. Für jede
Bedingung wird sie neu vorgenommen. Die Schwellen sind keine Modellparameter.

Eigene Strömung ist Ŝ(echt) − Ŝ(Zufall). Die zweite Differenz gegen Mischungen
fragt, ob der Head als Leseraum schon genügt. Die Differenzen verwenden stets
dieselben Paare. Ein gleich großer Effekt einer Mischung spricht gegen eine
besondere Rolle der tatsächlich gelernten Leser. Für F5 bilden wir je dichtem
Neuron die standardisierte dritte zentrale Momentenschiefe der Änderungen
z(t+1)−z(t) der **ReLU-Höhe** einschließlich der Nullen, über alle Paare des
Testfensters. Konstante Änderungen bleiben undefiniert. Negative Schiefe
bezeichnet seltene starke Abfälle. Sie misst keine Zeitdauer bis zur Erholung.

**Synthetische Nachrechnung.** Ein weißer gaußscher Eingang hat in 24 Dokumenten
zu 500 Schritten S ≈ 0,000865. Hängt man die zehn Werte des letzten Schritts
an, ergibt der kausale Speicher 4,960 bei einem Grenzwert von 5. Auf denselben
24 zufälligen Zehnergruppen sieht man bei 7, 30 und 70 % im Mittel 0,0784,
0,2965 und 0,2994. Die Rate erklärt hier 94 % der Variation. Beim Tausch
zweier gleich verteilter Gruppen liegen die mittleren Differenzen unter 0,01.
Diese Zahlen gelten für die Modellrechnung.

**Native Nachrechnung für Claude.** Die [Vorprobe](../dauerfeuer/fliessgleichgewicht_vorprobe.py)
misst vor der Hauptauswertung die ersten 48 Dokumente von Fenster 0.
Sie erzeugt zusätzlich eine stationäre Kette aus symmetrisierten Tokenkanten
innerhalb der Dokumente. Der Start ist proportional zum Grad, jede ausgehende
Kante wird gleich wahrscheinlich gezogen. Der native kausale Präfix liest
beide Texte. Gemessen werden die kontinuierlichen q/k vor RoPE, gleich breite
zufällige Projektionen, der Effekt des Mischens und acht Zehnergruppen je
Head und Leserraum bei den drei Raten. Im Wortinneren und außerhalb wird
erneut auf 70 % angepasst. Das Protokoll kann wegen anderer Zufallsziehungen,
Zentrierung und unbekannter Details der ersten Probe andere Werte liefern.
Die angegebenen Pythia-Zahlen aus dem Auftrag sind keine Messwerte dieses Branches.

## F2 und F4 · Teile und Wiederkehr

Die [Suche](../dauerfeuer/fliessgleichgewicht_teile.py) bleibt in Neuronenkoordinaten.
Als Annahme suchen wir zwei kleine, disjunkte Gruppen. Ein Paar kann schon
strömen, drei Bits können den ganzen Testring beschreiben. Das begrenzt die
Größe der vollständigen Übergangstabelle. Jedes Paar der variierenden Neuronen
kommt als Anfang infrage. Fenster 0 ordnet die Kanten nach ihrem dokumentweise
korrigierten **ungeweißten** Flächenquadrat abzüglich des Werts einer zweiten
Zufallsgruppe. So lässt sich eine Kante benennen, ohne sie durch Weißung mit
allen anderen zu mischen. Das stärkste Paar wächst um das Bit mit größter
positiver Summe seiner beiden Verbindungen, sofern genug Bits bleiben.
Danach wiederholt sich die Suche im Rest. Die Zufallsleser durchlaufen
dieselbe Suche gegen dieselbe zweite Gruppe. Die echte und die zufällige
Auswahl dürfen verschiedene Indizes liefern.

Für die zusätzliche Suche über Heads vereinigen wir pro Seite die gewählten
Spalten beider Suchen aus allen Heads. Das Anfangspaar muss hier aus zwei
verschiedenen Heads stammen. `columns_head_neuron` ordnet die Indizes zu.
Diese lokale Suche ist keine vollständige Zerlegung aller 128 oder 2 048 Bits.
Auch ein fehlender Treffer kann an der Gruppengröße liegen.

Für jeden Übergang a→a′ in Teil A ist f der Indikator dieses Übergangs
minus dem Indikator seines Rückwegs. Für B ist g die Einheitskodierung
**des ganzen geordneten Übergangs** b→b′ einschließlich Stillstand.
Für jedes g mit positiver Wahrscheinlichkeit gilt

```text
Cov(f,g) = P(g) [ E(f | g) − E(f) ] .
```

Damit prüft null für alle Einträge genau die Unveränderlichkeit der signierten
Kantenströme gegenüber den beobachteten Übergängen des anderen Teils.
Jedes Dokument liefert eine zentrierte Kontingenztabelle mal Paarzahl.
Wir bilden die gerichteten Differenzen, zählen jede Kante einmal, mitteln
die Quadrate für A und B und benutzen wieder nur Produkte verschiedener
Dokumente. Gleichzeitige Wechsel gehen ein. Positive und negative Modulation
verschiedener Dokumente können sich vor dem Quadrieren aufheben. Die Größe ist
nach Häufigkeit gewichtet und erkennt weder jede Art statistischer Abhängigkeit
noch eine kausale Wirkung. Getrennt stehen die eigenen Strömungen beider
Kandidaten und die Störung der Zufallsaufteilung in der Ausgabe.

Neuronenindizes können zwischen Seeds ihre Bedeutung wechseln. Daher erhält
jeder Teil eine zeitliche Spur. Die zentrierte lokale Fläche jedes Tokenpaares
wird auf die ungeweißte Gesamtrichtung dieses Teils aus Fenster 0 projiziert.
Von den zwei Zuordnungen gewinnt in Fenster 0 die mit der größeren Summe der
Kosinusähnlichkeiten. Die Zuordnung bleibt für 1024 fest. Zusätzlich ordnen
wir Seeds 1 und 2 an Seed 0 ausgerichtet zu und berichten je Teil den kleinsten
der drei Test-Kosinuswerte. Bei F4 vergleichen wir außerdem A2 minus A2dense
je Bedingung und Scope auf denselben Dokumentziehungen. Weder eine ähnliche
Zeitspur noch ein unklarer Mittelwertunterschied ist ein Äquivalenznachweis.
A2dense ändert Initialisierung und Budgetanlauf. Die Reihenfolge des Lernens
selbst ist hier nicht randomisiert.

## F3 und V12 · Zwei Vergleiche am Ausgang

Für [Eingriffe](../dauerfeuer/fliessgleichgewicht_wirkung.py) an A2 wählen
wir auf Fenster 0 Teile mit positivem Punktschätzer der eigenen geweißten
Strömung. Kontrollgruppen gleicher Größe kommen aus den übrigen variierenden
Neuronen, absteigend nach Rate geordnet. Wir prüfen zusammenhängende Gruppen
in dieser Liste und nehmen die erste mit nichtpositivem Überschuss.
Diese Arbeitsdefinition kann sich auf 1024 als falsch erweisen. Die Tabelle
legt die Prüfung beider Seiten des Vergleichs offen. Eine fehlende Kontrolle
oder fehlende gemeinsame Dosis lässt den Vergleich offen.

Wir entfernen den ersten positiven Teil vollständig. Zusätzlich vergleichen
wir seinen decodierten Beitrag D mit R aus der Kontrolle, mit gleicher
[Dosis je Token, Head und Seite](laesion_herleitung.md#3-die-läsion-in-pythia).
Vor RoPE werden jeweils c D/‖D‖ oder c R/‖R‖ vom intakten Vektor abgezogen,
c = min(‖D‖, ‖R‖). Bei c = 0 ändert sich nichts. Die Ausgabe zählt auch
Kürzungen, fehlende Partner und Σc²/Σ‖D‖². S ist KL(nativ ‖ Eingriff)
abzüglich KL(nativ ‖ A2), in Nat. KA mittelt über betroffene Heads und
Querypositionen, KN über die nächste Tokenverteilung beim gemeinsamen Eingriff
aller ausgewählten Heads auf genau einer Seite.

Für V12 wird je Head der Betrag |S_KA(A∪B) − S_KA(A) − S_KA(B)| gemessen.
Acht zufällige Aufteilungen derselben Vereinigung mit denselben Größen
liefern die Referenz. Original und bloße Vertauschung sind ausgeschlossen.
Über verschiedene Heads wäre KA allein durch seine Mittelung additiv.

## V13 · Prüfbare Konsequenz von Eriks Gleichung

Die [Ersatzrechnung](../dauerfeuer/fliessgleichgewicht_ersatz.py) verwendet
die ungekürzte lineare Stufe aus [decompose](../dauerfeuer/decompose.py).
Ziel y ist der Beitrag des dichten Blocks vor RoPE, über Heads derselben
Seite aneinandergereiht. Die Gerade mit Achsenabschnitt lautet
ȳ + (x−x̄)B. B löst die Normalgleichungen mit der spurskalierten Ridge aus
[`eval.rrr_ridge`](../configs/pythia410m_core.yaml). Das gemeinsame Modell
sieht alle Positionen der geraden Dokumente von Fenster 0. Das bedingte
Modell sieht darin nur Positionen mit gültigen Paaren derselben Bedingung.
Wir verlangen dafür zwei Dokumente und mehr Trainingspositionen als
Eingangsdimensionen. Die Sammelkategorie „alle“ entfällt aus der Korrelation.

Auf ungeraden Dokumenten in Fenster 1024 gilt für **dieselben** Positionen

```text
Gewinn = (Σ‖y−ŷ_gemeinsam‖² − Σ‖y−ŷ_bedingt‖²) / Σ‖y‖² .
```

Die eigene Strömung des dichten Blocks wird auf diesem Prüfteil mit eigener
Ratenanpassung und Weißung neu berechnet. Über mindestens drei gemeinsam
messbare Bedingungen je Ziehung wird Pearson-r gebildet. Seltene Gruppen
können in einer Ziehung fehlen. Die verwendeten Anzahlen werden gespeichert.
Die Gruppen überlappen und die bedingten Fits sehen meist weniger Daten.
Schätzung, Rang und Textmischung können daher V13 beeinflussen. Ein klar
gegenläufiger Zusammenhang widerspricht dieser operationalisierten Vorhersage.
Er beweist keine allgemeine Beziehung zwischen Stanleys Begriffen und Physik.

Die Regeln für V9–V13 stehen im [Laufbuch](../checks/fliessgleichgewicht/ledger.jsonl).
Auch ein gemeinsames positives V10–V12 ist nur ein Hinweis auf NFR für den
überlappenden Bereich. V10 betrifft den dichten Block, die lokale Suche alle
Neuronen. Eine verfehlte Kontrolle, fehlende Trennbarkeit oder fehlende
Übertragbarkeit darf durch Aggregation über andere Bedingungen nicht verschwinden.
