# Punkt und Zug

Explorative Ergänzung zu [Befund](befund.md) und [Anker](anker.md).
Das Studienurteil bleibt **nicht entscheidbar**. Die [Vorhersagen V33–V39](../checks/zug/ledger.jsonl)
standen vor den Messungen fest. [CPU-Ergebnisse](../checks/zug/teil1.md) und
[Anleitung für die A100](zug_rueckgabe.md) sind getrennt.

## Welche Rolle spielt der Punkt?

Die positiven Kombinationen der Decoderrichtungen eines ReLU-Codes bilden einen Kegel.
Rocchi-Henry, Fel und Franchi ([2512.07355](https://arxiv.org/abs/2512.07355)) vergleichen
Konzepte in dieser Darstellung. Wenn eine Gruppe von Neuronen fast immer aktiv ist,
wirkt ihre Summe näherungsweise wie ein tokenabhängiger Ursprung für alle übrigen
Richtungen. Die Näherung bricht dort, wo ein Neuron abschaltet. Die Versuche trennen
einen festen Ursprung, einen mit dem Eingang bewegten Ursprung und die Schwankung des
tatsächlich von häufig aktiven Neuronen gelieferten Beitrags.

## 1a · Sechs Punkte als bekannter Code

[`zug_braille.py`](../dauerfeuer/zug_braille.py) kodiert Standardbraille a bis z mit
Punkt 1 im niederwertigsten Bit. Die 98 Symbole sind 26 Buchstaben, alle 64 Zellen und
acht Steuerzeichen. Eine Folge beginnt mit dem Modus, gefolgt von 19 unabhängig und
gleichverteilt gezogenen Buchstaben. Das Ziel an jeder Buchstabenposition ist in K der
Buchstabe, in B seine Zelle und in R_d seine Zelle mit gesetztem Bit d. Das Moduszeichen
trägt keinen Verlust.

Pro Seed 0 bis 4 bleiben 18 der 72 Paare mit fehlendem Punkt aus R_d ausgeschlossen.
Die Aufteilung wird neu gezogen, falls einem Modus weniger als zwei Buchstaben bleiben.
Im Training entfallen je 2 500 Wörter auf B und K und je 500 auf die sechs R-Modi.
Die Tests verwenden je 512 neue Wörter für B und K sowie je 128 für jedes R_d. Kein
Testwort kommt als Buchstabenfolge im Training vor. Für jedes ausgeschlossene Paar
wird zusätzlich in 64 weiteren R-Wörtern genau eine zufällige Position mit diesem
Buchstaben belegt. Gezählt wird nur diese Position. Das Mittel gewichtet jedes Paar
gleich. Falsche Punkte sind die Hamming-Distanz der sechs Bits. Eine Ausgabe außerhalb
der Zellen zählt als Fehler, für die Distanz als leere Zelle. Ihr Anteil wird separat
ausgewiesen.

Zwei Pre-LN-Blöcke arbeiten mit Breite 64, acht Köpfen und MLP-Breite 256, GELU,
gelernten Positions- und Tokenvektoren und ohne Dropout. In 1a sieht jede Position
nur sich selbst und das Moduszeichen. Der Modus sieht nur sich selbst. Die geschlossene
Form der Zwei-Schlüssel-Attention ist im Test gegen maskierte Standard-Attention
einschließlich der Gradienten geprüft. Bei freier Attention könnte bereits die
Buchstabenauswahl im Wort den Punkt verraten. Der Grund für die nachträglich
eingeführte Maske steht in der [Rückgabe](zug_rueckgabe.md).

Trainiert wird in float32 mit Adam, Lernrate 0,001, Batchgröße 32, acht Epochen und
damit 2 000 Aktualisierungen je Arm und Seed. Geteilt sind innerhalb eines Seeds die
Wörter, die Aufteilung der Paare, Initialisierung und Reihenfolge. Zum mittleren
Kreuzentropieverlust kommt auf Positionen mit Zellziel

```text
β · Mittel_Position ‖h − (u₀ + Σ_d p_d u_d)‖².
```

Die Norm summiert über die 64 Koordinaten. h ist der Ausgang des zweiten Blocks vor
der letzten Normierung. Alle sieben Vektoren werden gelernt. Im harten Arm stehen
dieselben Summen als 64 Zeilen in der Ausgabematrix nach der Normierung, ohne freie
Zell-Biases. Im Scheincode permutiert eine für alle Seeds und Stärken feste
Zufallspermutation (Seed 0) die Zuordnung des Strafterms. Die Zielklassen und die
Auswertung behalten die echte Bedeutung. Für jeden harten Arm muss die mittlere
Trefferquote mindestens 90 % betragen.

**Geometrie.** Die Zentroide stammen aus den belegten Zellzielen des Worttests. Die
18 ausgeschlossenen Paare gehen nicht als zusätzliche Beispiele ein. Eine
Kleinste-Quadrate-Regression auf sechs Bits und eine Eins sagt jeweils eine
ausgelassene Zelle vorher. R² ist eins minus die Summe der quadratischen
Vorhersagefehler geteilt durch die Streuung aller Zentroide um ihr gemeinsames Mittel.
Jede belegte Zelle zählt einmal. Für Lookup werden die Positionen je Zellziel
zufällig halbiert und die beiden abgeflachten Zentroidmatrizen nach Pearson
korreliert. Gemittelt wird über 20 Teilungen. Das misst Reproduzierbarkeit und kann
schon bei beliebigen stabilen Zuordnungen nahe eins liegen.

**Eingriff.** Für jeden Seed dienen 36 bekannte Paare zur Richtungsschätzung.
Beide Hälften müssen alle Punkte enthalten. Pro Punkt wird die mittlere Differenz
zwischen Ziel- und Ausgangszentroid addiert, in Schritten von 0,1 von 0 bis 2. Das
geschieht auf B-Positionen vor der letzten Normierung. Die Treffer für die exakte
Zielzelle werden über die übrigen 36 Paare gemittelt, darunter alle 18 unbekannten.

## 1b · Lokale Fehler und Inferenz

[`zug_pc.py`](../dauerfeuer/zug_pc.py) prüft eine Frage aus einer früheren Messung an
einem Spielzeugmodell. Der gesonderte B/K-Versuch nutzt volle bidirektionale
Attention und float64. Im verkürzten Lauf verwenden alle Varianten je Seed dieselben
512 gemischten B/K-Folgen und fünf Epochen mit 16 Schritten. Backprop hat genau
dieselbe Datenmenge und Reihenfolge. Diese Wahl begrenzt die Aussage auf den frühen
Trainingsverlauf. Die B/K-Aufgabe liefert 26 Zellziele. Für den Eingriff kommen nur
Paare in Betracht, deren beide Zellen darstellbar sind. Sie werden pro Punkt zufällig
halbiert. Ohne R-Modus gibt es keinen Kaleidoskop-Test.

Der freie Vorwärtslauf initialisiert pro Block drei Zustände, den Residualstrom nach
Attention, die Aktivierung nach MLP-Vorschicht und GELU sowie den Residualstrom nach
dem MLP. Die Eingabe ist geklemmt. Lokale Fehler sind Unterschiede zwischen Zustand
und Vorhersage aus den Eltern. Die Energie ist die halbe Summe ihrer mit Π gewichteten
Normquadrate plus β mal Kreuzentropie (Mittel der Buchstaben, Summe der Wörter).
Alle Zustände werden gleichzeitig aktualisiert. Für die lokalen Gewichtsgradienten
sind die erreichten Zustände fest, die Fehler werden durch β und die Batchgröße
geteilt. Normierung und Auslese erhalten den Kreuzentropiegradienten am freien
letzten Zustand. Durch die Inferenzschritte wird nicht zurückpropagiert.

- **a** verwendet Π = 1, Schrittweite 0,0175, K gleich 3, 6, 12, 25, 50 oder 100 und
  jeweils β = 1 oder 0,05.
- **b** folgt [Forasassi, Qi und Salvatori, Gl. 10 und Anhang D](https://arxiv.org/abs/2612.49276v1).
  Zehn Potenziterationen auf JᵀJ je lokaler Abbildung und Wort schätzen die größte
  singuläre Verstärkung g. Mit σ der Eingabe gleich 1 gilt σᵢ = Σⱼ gᵢⱼ σⱼ,
  mit Verstärkung 1 auf der Residualkante. Nach Normierung auf σ am letzten
  Knoten gleich 1 ist Πᵢ = 1/σᵢ². Der Schritt im ursprünglichen Zustand teilt den
  Energiegradienten durch Πᵢ. Für das Band [0,1 bis 8] ist die Schrittweite
  4/(√8 + √0,1)², der Schwung ((√8 − √0,1)/(√8 + √0,1))². K = 50 und β = 0,05.
  Beide Varianten verwenden einen einseitigen Stups.

Vor dem Training und nach jeder Backprop-Epoche werden alle Gradienten auf demselben
Testbatch von 32 Wörtern mit dem jeweiligen Backprop-Gradienten verglichen. Eingang
umfasst Token- und Positionsvektoren. Die beiden Blöcke und die Verkettung aller
drei Gruppen werden separat ausgewertet. Ein Nullvektor hat keinen Kosinus. Bei b
muss der gesamte Anfangskosinus in jedem Seed größer als 0,99 sein. Für die
Endmessung trainiert jede Variante von ihrer eigenen Kopie des Startmodells aus.

Die CPU-Reihe enthält sämtliche Messungen zu V38 und V39. Auf Wunsch nach
schnellerer Ausführung gehen die offenen Läufe der weiteren K-Stufen an die
A100. Initialisierung, Wortfolge und Startvektoren der Potenziteration werden
auf der CPU erzeugt. Auf der GPU läuft das Training weiterhin in float64.
Die Auswertung der Zellen erfolgt einmal je Modell auf der CPU. In den
Seeddateien bedeutet ein fehlendes Gerätefeld CPU. Die Tabellen enthalten
nur vollständige Gruppen aus fünf Seeds. Bei den zusätzlichen K-Stufen
können die Geräte zwischen Seeds wechseln. Rundungsunterschiede zwischen
CPU und GPU sind möglich.

## Was das Spielzeug zeigt

In den 55 Läufen von 1a lösen alle Arme die trainierten Aufgaben auf neuen
Wörtern fehlerfrei. Beim weichen Zug steigt R² von −0,176 bei β = 0 auf 0,874
bei β = 10. Gleichzeitig trifft das Modell auf den 18 zurückgehaltenen
Paaren erst 13,33 % [8,89 bis 16,67 %]. Beide harten Auslesen erreichen
100 %. Der weiche Zug verfehlt damit V38. Die Maskierung wurde nach der
ersten fehlgeschlagenen Kontrolle gewählt. Das schränkt die Übertragbarkeit
auf Modelle mit freier Attention ein.

Beim direkten Eingriff mit Stärke 1 trifft der weiche Arm bei β = 10
dagegen 54,41 % [42,66 bis 63,89 %]. Die Punktrichtung wird hier von außen
addiert. Zu den 36 Testpaaren gehören 18 im Training bekannte Paare. Eine
Richtung addieren zu können und sie aus der Anweisung an einer ungewohnten
Stelle selbst zu bilden, sind zwei verschiedene Fähigkeiten.

In 1b liegt der mittlere Kosinus zum Ende der fünften Epoche bei a mit
K = 12 um 0,552 und bei b nahe eins. Die beiden Lookup-Korrelationen bleiben
in diesem Versuch fast gleich hoch wie bei Backprop, jeweils über 0,9999.
Damit fehlt der für V39 erwartete Einbruch. Die hohe Korrelation lässt
hier wenig Spielraum, um die Lernverfahren zu unterscheiden.

## 2 · Budget mit Punkt

Modell, Daten und Training stammen aus [dem Hauptraster](../configs/pythia410m_core.yaml)
bei `87acb8a`. Pythia-410m, Schicht 10, 16 Heads, 100 Millionen Tokens, Seeds 0 bis 2.
Der Punkt ist ein freier Vektor je Seite und Head. P1, P2, P4 und P8 ergänzen ihn um
B(Ax) vom jeweiligen Rang. Das neu trainierte A2 hat beides nicht. Die Arme haben
je 128 ReLU-Neuronen je Seite und Head. Das Aktivitätsbudget stammt je Seed vom
ursprünglichen A1 auf dem zurückgehaltenen Strom. Query- und Key-Pinning,
Lernratenfaktor 3 und Budgetkoeffizient 1 entsprechen Rezept C im
[Nachtrag](nachtrag.md). Der Lauf prüft die Original-Metadaten vor dem Training.

**Auswertung.** Primärfenster 0 umfasst die ersten 1 024 Tokens derselben 200
Dokumente. Die Berechnung erfolgt mit float32 ohne TF32, die KL mit float64 in Nat.
KA mittelt KL(nativ ‖ Ersatz) über Queries und Heads, KN über die
Vorhersagepositionen nach dem vollständigen Modelllauf. Für KA je Klasse werden die
Heads der Klasse gemittelt. Für KN je Klasse ersetzt nur diese Klasse ihre rohen Q
und K, alle übrigen bleiben nativ. Das ist ein eigener Eingriff. Die drei KN-Werte
lassen sich nicht zur gesamten KN addieren. Die Klassenzuordnung aus
[`heads.json`](../checks/charakterisierung/heads.json) bleibt eingefroren.

Dicht heißt mindestens 20 % aktive Positionen in diesem Fenster. Die Tabellen
zählen je Seite und Klasse und zeigen den Median von b/‖w‖ aus den gefalteten
Encoderzeilen, bei leerer Menge einen Strich. Für Vorhersagen und Kontrollen ist
die Dichtezahl die Summe von Q und K über alle Heads.

**Drei Beiträge zu KA.** [`anker_kl.decompose`](../dauerfeuer/anker_kl.py) isoliert
erst die Bernoulli-KL der Masse auf Schlüssel 0. Für den Rest passt es pro Query den
Skalenfaktor der bedingten Logits an. Acht Vorzeichenziehungen je Query schätzen den
Rauschanteil. Er wird von Temperatur abgezogen und dem Umsortieren zugeschlagen.
Die Zeichen stimmen bei gleichem Dokument über Arme und Seeds überein. Die drei
Beiträge müssen je Query und im Dokument KA bis auf 10⁻¹⁰ Nat ergeben. A1 minus Arm
wird komponentenweise gerechnet. Die archivierten Arme müssen KA je Dokument und
Head sowie KN je Dokument bis auf 10⁻⁴ Nat reproduzieren. Alle dichten Masken
werden mit dem Archiv verglichen.

## 3 · Varianzstrafe

Für jeden Batch und jede Seite wird pro Head die Menge S mit Batch-Feuerrate
mindestens 0,20 ohne Gradienten gewählt. Die effektive Decoderrichtung umfasst
den gelernten Verstärkungsfaktor. Vor RoPE und ohne den festen Pfad gilt

```text
y(t) = Σ_{j∈S} z_j(t) dec_j
V(v) = Mittel_t ‖v(t) − Mittel_t v‖²
Zusatz = λ Σ_Heads [ V(y_Q)/V(Q_nativ) + V(y_K)/V(K_nativ) ].
```

Die Mittel laufen über alle Wörter und Positionen des Batches. Ein leerer Satz
trägt null bei. Nichtpositive oder nicht endliche native Varianz stoppt den Lauf.
Die acht Armnamen binden λ an den Konfigurationshash. Für λ = 0 wird der
unveränderte Trainingsschritt verwendet. Nur der spezielle Trainer setzt λ > 0
um. Der Schlüssel `trainer_format` verhindert, dass ein gewöhnlicher Lauf als
Zug-Experiment durchgeht.

**Lesbarkeit.** Starke native Links, Zentrierung und Paarmatrizen stammen aus E5
der [Präregistrierung](praeregistrierung.md). Schlüssel 0 ist ausgeschlossen,
die Query-Position ist mindestens 32, das Gewicht mindestens 0,30. Für V36
zählen nur Paare, deren beide Neuronen im Fenster 0 unter 20 % bleiben.
Als Sensitivität wird E5 auch über alle Neuronenpaare ausgewiesen. Beide Varianten
lassen direkte Pfadterme aus. n80 ist die kleinste Zahl positiver Paarterme, die
mindestens 80 % der positiven Masse tragen. Auslöschung ist Summe der Absolutwerte
geteilt durch den Betrag der Summe. Ist der jeweilige Nenner null, entfällt der
Link für diesen Vergleich in beiden Armen. Verglichen werden die unteren Mediane
der gemeinsamen Links. Die Zusammensetzung des sparsamen Teils darf sich ändern.

## Auswertung der Vorhersagen

Ganze Dokumente werden 100 000-mal mit Zurücklegen gezogen, mit denselben
Indizes für alle Arme, Seeds und Head-Klassen. Gezeigt werden 95-%-Perzentilintervalle.
Der Bootstrap in Teil 1 zieht analog fünf gepaarte Seeds. In beiden Fällen ist
der Zufallsseed 0. Die sieben Vorhersagen sind explorativ und bilden keine
Erweiterung der konfirmatorischen Holm-Familie.

- Für die Aussage „belegt besser“ muss das Intervall der Differenz strikt auf der
  richtigen Seite von null liegen. Zusätzlich gilt `stats.seed_criterion` in der
  Fassung `wortlaut_plus` mit gleichem Vorzeichen in jedem Seed, mittlerer
  Differenz größer als die gepoolte Standardabweichung innerhalb der Arme und
  signifikantem zweiseitigem gepaartem t-Test. V33 und V34 bleiben bei
  widersprüchlicher Dichte- und KA-Richtung offen.
- V34 vergleicht den mittleren Vorsprung A3 minus P0 je Head zwischen
  positionellen und inhaltlichen Heads. V35 verwendet den Rückgang dieses
  Vorsprungs über alle Heads gegenüber A4r8 minus P8. Die Dichtevergleiche
  beziehen sich auf das nachtrainierte A2.
- V36 und V37 sind Schwellenfragen für Seed 0. V36 genügt eine positive Stufe
  mit n80 höchstens 90 % von L0 und ΔKA höchstens 0,005. Für V37 und den
  größten Nachbarschritt ist der Nenner KA(L10) minus KA(L0). Bei einem
  nichtpositiven Nenner bleibt der Anteil offen. Aus einem Seed ergibt sich
  keine Evidenz über die Streuung zwischen Modellen.
- V38 vergleicht die weichen positiven β bis 10 mit der weichen Nullstufe.
  Die Trefferquote muss im Seedmittel mindestens 50 % erreichen. Je trainiertem
  Modus einschließlich der einzelnen Punkte darf die Genauigkeit höchstens einen
  Prozentpunkt sinken. Keine der beiden Scheinstufen darf beides erreichen.
  V39 verwendet Verhältnisse der mittleren Lookup-Korrelationen. Die
  Drittelbedingung muss bei K = 12 für beide Ausgangsstärken gelten.
