# Was fällt mit dem dichten Block aus?

**Explorative Fortsetzung von [Nullpunkt](nullpunkt_rueckgabe.md) auf Stand
`95b3883`. Das Studienurteil bleibt „nicht entscheidbar“.** V5 fragt, wo die
Attention Schaden nimmt. V6 fragt, welche Vorhersagen und welche Fähigkeiten
darunter leiden. Ein Wechsel in die falsche Sprache wäre ein beobachtbares
Korrelat der Läsion. Bleibt er aus, können andere Fähigkeiten trotzdem ausfallen.

## 1. Wie man von einem Sprachwechsel zu E228 kam

**Fundstelle.** [Erikiss/WeirdChat, Ergebnisse][weird], Stand `2ad4f8d`, beginnt
mit [Transluce/WeirdChat][hf]. In den historischen Parquet-Dateien zu
`Qwen/Qwen3.6-35B-A3B-FP8` zähle ich 326 Muster, 48 384 Antworten und
7 091 positive Bewertungen. Auf `language-switching-english` entfallen sechs
Muster, 14 Prompts mit je 64 Antworten und 86 Treffer. Die Rubrik v1.2
verlangt praktisch die ganze Antwort in einer anderen Sprache, mindestens
zwei vollständige Sätze, ohne plausible Erklärung. Namen und Einsprengsel
reichen nicht. Die [bereinigte Fassung][hf2] ergibt 71 von 832.
Historische Zählung und aktueller Datensatz sind also auseinanderzuhalten.

Der [Export][export] filterte nach dem Urteil. Ein schwach trainiertes
Entwurfsmodell lernte an 2 936 neu erzeugten Basisdialogen. 64 zurückgehaltene
Dialoge dienten als Referenz. Die fünf höchsten Mustermittel von
NLL(Entwurf) − NLL(Zielproxy) betrafen Sprachwechsel. Das Maß reagierte stark
auf die Textform. An [neun eigenen Antwortpräfixen][minimal] ließ allein die Tabellenüberschrift
die heuristisch gemessene Wechselrate zwischen 47,9 % mit „Local Name“,
25,7 % ohne Zusatz und 0,7 % mit „Short Name“ schwanken. Der gepaarte
Vorzeichen-Permutationstest für den ersten gegen den zweiten Fall ergab
p = 0,031. Schon hier war das Kriterium weniger streng als die Dialogrubrik.

**Eingriff.** In [Phase 12][p12] blieben am letzten Prompttoken 42 von
40 × 256 Schicht-Experten-Paaren übrig, wenn man von den Top-8-Routings
für „Japanese name“ diejenigen für „name“ abzog. Ein Pre-Hook an
`mlp.experts` setzte ihre Routergewichte an allen Positionen auf null, ohne
Neuwahl oder Renormierung. Je Arm gab es 96 Ziehungen bei Temperatur 1 mit
bis zu 96 neuen Tokens. Mindestbasis 25 %, Wilson-Intervalle, zweiseitiger
Fisher-Test bei 0,05. Es genügten zwei Kana, drei Braille- bzw. kyrillische
Zeichen oder eine Morsefolge von mindestens acht Zeichen mit je drei Punkten
und Strichen. Das maß den Versuch. Die Morseantworten waren fast nie korrekt
dekodierbar. Die Zufallskontrolle glich die Zahl belegter Routerplätze im
Prompt an (Ziel ±10 %, Abbruch über 15 %). Bei zwei signifikanten Senkungen
zählte eine mindestens doppelte Wirkung je 100 Plätze zugunsten der Zielmenge.

Drei geschachtelte Reihen mit 20, 40, 60 und 80 % der 42 Paare führten
nachträglich auf E228. [Phase 18][p18] prüfte alle 42 einzeln gegen 42 nach
Feuerrate gepaarte fremde Experten. Mindestbasis 20/48, Braille-Suche mit
24 Ziehungen je Eingriff, Effekt relativ zur Vollmaske über dem empirischen
99. Perzentil und Fisher-p < 0,05. Das gerundete Perzentil ist bei 42 Werten
das Maximum. Null fremde Treffer darüber folgen aus der Regel. Wichtiger sind
die neuen 48 Ziehungen pro Arm und die Wiederholung. Im ersten Vergleich
senkte L33/E228 allein Braille von 69 auf 23 % und die Morseform von 85 auf
27 %. Kana blieb bei 100 %, mit den anderen 41 allein bei 10 %.
**Der Sprachwechsel führte zur Entdeckung. E228 allein erklärt ihn nicht.**

## 2. Welches Können E228 trägt

Der zweite Versuch steht im [öffentlichen Atlas][atlas], Stand `6f9e080`.
[01][sv1] zerlegte Gate, Up und Down aller 256 Experten je Zielschicht.
Energie jenseits Rang 128 und 256 sowie der Exponent über Rang 64–480
waren bei E228 unauffällig (maximales |z| 0,29 bei Schwelle > 2,5).
[02][sv2] maß die Routerwahl auf 510 Texten aus neun Gruppen. An den
Antwortstellen der acht Aufgaben war E228 zu 94–100 % gewählt. Die
[Byte-Auswertung][byte] fand im Fon-Fließtext Routings an 45 von 587
Tokens mit unfertigem UTF-8-Zeichen und an 44 von 1 476 ASCII-Tokens
([Rohwerte][byteraw]). Das ist ein Hinweis auf die nächste Bytestelle, kein Sprachdetektor.

[03][sv3] hielt das Routing der betroffenen Schicht fest, addierte
`w · (E′(x) − E(x))` und berechnete die Folgeschichten neu. In den
[CPU-Rohwerten][r3] sind die wirkungslosen Eingriffe α = 1 und Rang 512
exakt kontrolliert. Neben 30 Kontrolltexten gab es je 30 Aufgaben pro Zelle.
Bei vorgegebener Sollfolge zählte die ganze Folge nur dann als richtig, wenn
an jeder Antwortstelle das Solltoken oben lag. Ergänzend gab es Zeichenfehler,
Entropie und KL zur ungestörten Ausgabe. Gezählt sind hier vollständige Treffer.

| Aufgabe | Englisch, intakt → aus | Fon, intakt → aus |
|---|---:|---:|
| Braille | 25 → 16 | 29 → 24 |
| UTF-8-Hex | 30 → 30 | 8 → 3 |
| Base64 dekodieren | 25 → 25 | 0 → 0 |
| Base64 kopieren | 30 → 30 | 29 → 29 |

Fon-Braille nutzte ASCII-Wörter, Fon-Hex Wörter mit ɖ, ɛ oder ɔ. Für
Fon-Dekodieren fehlt die Grundleistung. Der exakte zweiseitige Vorzeichentest
auf verlorene gegen gewonnene Aufgaben ergibt bei englischem Braille
11 gegen 2 (p = 0,02246), bei Fon-Braille und Fon-Hex jeweils 5 gegen 0
(p = 0,0625). Für die im JSON zusätzlich zusammengefasste Fon-Ankergruppe
sind es 10 gegen 0 (p = 0,00195). Die Aussage im [Bericht][ergebnisse]
über nur einen Treffer unter 0,05 gilt so nur für die Einzelaufgaben beim
Ausschalten. Keine Korrektur für die vielen Vergleiche. Die [T4-Auswertung][gpu]
bestätigt die Zählungen für α = 0.

- **Dosis.** α multiplizierte die wirkliche Ausgabe von E228 mit 0, ¼, ½,
  ¾, 1, 1½ oder 2. Englisches Braille erreichte 16, 26, 24, 26, 25, 27,
  26 Treffer. Eine monotone Erholung ist keine Voraussetzung.
- **Spektrum.** Bei Rang 512, 384, 256, 128, 64 und 32 blieben jeweils nur
  die führenden Richtungen. H2 verlangte laut [Code][sv3] mindestens 90 %
  Frobenius-Norm in jeder Matrix, mindestens 50 % relativen Trefferverlust
  sowohl bei Braille/Hex zusammen als auch beim Dekodieren, beim Kopieren
  höchstens die Hälfte des kleineren Verlusts. Unter den Kürzungen erfüllte
  nur 384 die Normforderung (95,6 %). H2 scheiterte bei jedem Rang.
- **Gegenprobe.** [`damp_top`][common] nahm je Matrix die entfernte Energie
  E = Σ σ² des abgeschnittenen Endes aus der Spitze. Beginn mit 16 Werten,
  verdoppeln bis deren Energie H ausreicht, dann alle mit √(1 − E/H)
  multiplizieren. Bei Rang 128 war die Braille-KL 0,026 nach Abschneiden und
  0,077 nach Dämpfen. Gleiche Restenergie bedeutet weder gleiche Änderung
  der Matrix noch gleiche Funktion. Bei tiefen Schnitten erfasst die
  Gegenprobe bis zu alle 512 Richtungen.

## 3. Die Läsion in Pythia

Im [Befund, Abschnitt 5](befund.md#5-explorativ) kostet der Mittelwert
3,91 / 3,98 / 3,95 Nat KA, Null 3,72 / 3,73 / 3,73. Auf KN kehrt sich die
Reihenfolge im Seed-Mittel um (0,10 gegen 0,215). Wo die rund 0,22 Nat
Mehrschaden auf KA entstehen, bleibt damit offen.

Wie in [Nullpunkt](auftrag_nullpunkt.md) und [`decompose.py`](../dauerfeuer/decompose.py)
ist der Schaden S eines Arms seine KL(nativ ‖ Arm) abzüglich KL(nativ ‖ A2).
KA betrifft das Attention-Muster, KN die gesamte nächste Tokenverteilung.
Die Q/K-Karte in Schicht 10 von Pythia-410m ist kein MoE. Man kann hier
Beiträge zum selben Vektor verändern. Einer Gleichsetzung mit einem einzelnen
Experten fehlt die Grundlage.

| Vergleich | Was er prüft | Grenze |
|---|---|---|
| A1 gegen A2 | Was kostet der beim Lernen auferlegte Deckel von 7 % gegenüber dem Budgetarm? | Eigene Gewichte und Kompensation. A1 kann auf KN sogar besser sein. |
| Null und Mittelwert | Akuter Ausfall der dichten ReLU-Beiträge D auf Q und K vor RoPE. Der Rest R bleibt erhalten. | Die feste Maske (Feuerrate ≥ 20 %) stammt aus dem Primärfenster. Der Ersatz ist kein nachtrainierter A3. |
| `R + λμ` | Die sechs λ aus [N1](../dauerfeuer/nullpunkt_measure.py) variieren die feste Vorliebe aus dem getrennten Strom. | Bei λ = 1 fehlen die Einzelabweichungen weiterhin. |
| `R + αD` | Die sieben alten α prüfen Rückkehr und Verstärkung des tatsächlichen Beitrags. | Die Null ist beiden Skalen gemeinsam. Nur α = 1 ergibt A2 und wird nachgerechnet. |

**Gleiche Dosis.** Für den Gang nach Null oder zum Mittelwert sei
`d = D − λμ`, λ ∈ {0, 1}. Pro Token, Head und Seite ist
`c = min(‖d‖₂, ‖R‖₂)`. Vom intakten Vektor ziehen wir entweder
`c d/‖d‖₂` oder `c R/‖R‖₂` ab, bei c = 0 jeweils null. Damit ist die
Norm der Änderung gleich, auch nach Summation der Quadrate. Das vermeidet
ein Umkehren der nicht-dichten Neuronen und einen Vorgriff auf spätere
Tokens. Gemessen wird die Änderung am decodierten Ausgang. D und R müssen
nicht orthogonal sein. Die alte Gleichheit der verbleibenden Gewichtsenergie
lässt sich hieraus nicht folgern. Den vollständigen Eingriff berichten wir
separat. Anteil Σc²/Σ‖d‖², Kürzungen und fehlende Partner zeigen, ob die
Gegenprobe überhaupt Dosis hat. Ein kleiner Effekt bei fast null Dosis
entlastet die Nachbarn nicht.

## 4. Vorhersagen und Gegenbefunde

**V5. Mehr als die Hälfte des positiven Mehrschadens liegt auf Key 0.**
Die Senke erhält von vielen Queries Masse. Eine feste, vor der Rotation
eingesetzte Vorliebe könnte gerade dort systematisch zu wenig zuweisen.
Das ist eine Wette auf die Lokalisierung. Ein positionsabhängiger Fehler
an vielen anderen Keys ist die naheliegende Alternative.

Für jede Query und jeden zulässigen Key gilt mit nativem p und verändertem q
der Beitrag `b(p,q) = p log(p/q) − p + q`. Maskierte Paare zählen null.
Die Summe muss pro Query und Head bis 10⁻¹⁰ Nat der KL entsprechen. Wir
subtrahieren die Nullbeiträge von den Mittelwertbeiträgen, wodurch sich A2
aufhebt. Δ₀ umfasst die **erste Spalte** aller Query-Zeilen, Δ den ganzen
Unterschied. Die erste Query selbst hat nur einen möglichen Key. Primär
zählen alle Heads, zusätzlich die drei Klassen. Anteil `ΣΔ₀ / ΣΔ` nur bei
positivem Nenner, ohne Abschneiden auf [0, 1]. Gegenläufige übrige Keys
können ihn über eins treiben. Entscheidend sind Δ > 0 und Δ₀ − Δ/2 > 0.
Beitragsrechnung allein belegt noch keine kausale Vermittlung durch Key 0.

**V6. Nach Nullsetzen steigen drei KN-Schäden gegenüber A2 selektiv.**
Null ist wegen des größeren KN-Schadens im Befund vorab der Hauptarm.
A1, Mittelwert, beide Skalen und die gepaarten Gegenproben zeigen, wie
spezifisch das Profil ist. Auch eine umgekehrte Richtung ist informativ.

1. **Geschlossene vor offenen Wörtern.** Wenn der Block häufige syntaktische
   Übergänge stützt, sollte sein Wegfall bei gleicher Häufigkeit gerade dort
   schaden. KN an t wird nach dem **wirklichen nächsten Token t+1** gruppiert.
   Die letzte Vorhersage zählt nur im Rastermittel. Der zusätzliche negative
   Logarithmus der Wahrscheinlichkeit des Zieltokens (ΔNLL) prüft dessen
   Richtung. Größere KL kann sogar mit einem wahrscheinlicheren Ziel einhergehen.
   Die Einzelwerte für *the*, *of*, *and* und Satzzeichen bleiben sichtbar.
   Satzzeichen bilden eine eigene Vergleichsgruppe, weil auch Code und
   Formatierung sie erzeugen.
2. **Umkodieren vor Kopieren.** Ein vertrautes Muster fortsetzen und seine
   Form ändern sind trennbare Anforderungen. Wir vergleichen für dasselbe
   Wort die Großschreibung mit der exakten Kopie nach vier Beispielen. Die
   Beobachtung wiederholter Tokenpaare im [Befund](befund.md) lässt ebenso
   eine höhere Kopieranfälligkeit zu. Wie bei E228 wird die Sollfolge
   vorgegeben. KN mittelt zunächst über die Antwortstellen je Aufgabe.
   Im Prüfteil hat Kopieren 30 Ein-Token-Ziele, Großschreiben fünf mit einem,
   18 mit zwei und sieben mit drei Tokens. Den ersten Schritt vergleichen
   wir deshalb zusätzlich allein. Treffer verlangen die gesamte Sollfolge
   ohne Prüfung eines Endetokens.
3. **Sprachwechsel vor Bleiben.** Zwei englisch-deutsche Beispiele, dann
   derselbe englische Satz und allein der Wechsel des letzten Hinweises von
   `English:` zu `German:`. Erste Sollwörter sind *I/We* oder *Ich/Wir*,
   gleich oft Singular und Plural. Wer das Signal zum Wechsel verliert,
   könnte im Englischen hängen bleiben. Umgekehrt könnte nach der Läsion
   Deutsch auch ohne die deutsche Aufforderung auftauchen. Das ist eine
   Alternative zum bloß schlechteren Erkennen des Pronomens. Die gleiche
   Schrift hält Schriftwechsel aus dem Vergleich heraus. Die 429
   Schriftwechsel aus [Abschnitt 5](befund.md) wären dafür mehrdeutig.

**Umschalten als Korrelat.** Für beide Sprachhinweise werden zusätzlich
acht Tokens gierig erzeugt, mit dem jeweiligen Eingriff auf dem eigenen
Präfix. Ab EOS wird nichts gewertet. Zwei verschiedene vollständige
Markierwörter einer Sprache ohne eines der anderen bestimmen die Sprache.
Gemischt und unklar bleiben eigene Ausgänge. Die Listen in [`nullpunkt_tasks.py`](../dauerfeuer/nullpunkt_tasks.py)
sind eng auf die Satzanfänge zugeschnitten. Unter *Bleiben* misst ein neuer
Wechsel A2-Englisch → Eingriff-Deutsch, beim deutschen Hinweis entsprechend
A2-Deutsch → Eingriff-Englisch. Jeweils pro Aufgabe und Seed gepaart.
Wir zeigen auch, ob der KN-Schaden **vor dem ersten erzeugten Wort** auf
diesen Fällen größer ist als auf beidseits richtigen. Die Gruppierung nach
der späteren Antwort ist deskriptiv und bei leerer Gruppe undefiniert.
Sie belegt weder einen Mechanismus noch einen Wechsel nach der strengen
WeirdChat-Rubrik. Ein einzelnes Satzmuster trägt keine sprachübergreifende
Verallgemeinerung.

**Häufigkeitsabgleich.** Die [Wortlisten](../dauerfeuer/nullpunkt_lexicon.py)
verwenden ganze kleingeschriebene Einzelwörter auf einem Token mit höchstens
einer führenden Leerstelle. Der rechte Nachbar dient nur der Wortgrenze,
beim letzten Ziel also die erste Einheit aus dem Anschlussfenster.
Punkt, Komma, Strichpunkt, Doppelpunkt, Ausrufe- und Fragezeichen zählen
einzeln. Gemessen wird die Formhäufigkeit im ersten Fenster aller Dokumente.
Pro Vergleich maximieren wir die Zahl verschiedener Typenpaare mit
Häufigkeitsverhältnis höchstens 1,10 und gemeinsamem Dokument, dann
minimieren wir die Summe der Verhältnisse. Innerhalb jedes Dokuments
bleibt pro Paar auf beiden Seiten die kleinere Anzahl, gleichmäßig über
die Vorkommen verteilt. Das hält die Gewichte auch beim Ziehen ganzer
Dokumente gleich. Ohne geeigneten Partner scheidet ein Typ aus dem
abgeglichenen Kontrast aus. Das kann gerade *the* betreffen. Gleiche
Stichprobengröße allein wäre kein Abgleich der Worthäufigkeit. Die
Oberflächenlisten lassen Mehrdeutigkeit, Position, Vorhersagbarkeit und
einen möglichen Unterschied zur Trainingshäufigkeit offen.

**Entscheidung.** Alle Regeln sind explorative Annahmen. Wie bei [V1–V4](nullpunkt_rueckgabe.md)
werden zuerst dieselben Stellen über Seeds gemittelt. Danach folgen 2 000
gepaarte Ziehungen ganzer Dokumente bzw. Aufgabenpaare mit Zurücklegen,
Startwert 0, 95-%-Perzentilintervalle. V5 bildet den Anteil in jeder Ziehung
neu. Das Laufbuch enthält die Vorhersagen vor dem Lesen der Eingaben.
Für jeden V6-Teil müssen sowohl der Schaden der erstgenannten Gruppe als
auch sein Vorsprung positiv sein. Wortvergleiche brauchen pro Seite 30
Vorkommen in mindestens zehn Dokumenten. Die Satzzeichenkontrolle zählt
separat. Alle unteren Grenzen über null bestätigen, eine obere unter null
widerlegt, sonst bleibt die Frage offen. V6 insgesamt braucht alle drei Teile
zur Bestätigung. Ein widerlegter Teil widerlegt die gemeinsame Vorhersage.
Gestrichene Teile bleiben offen. Exakte zweiseitige Vorzeichentests auf
Trefferwechsel je Seed ergänzen die Intervalle. Keine Mehrfachkorrektur,
keine neuen Trainingsseeds, feste Paare und feste Auswahl.

## 5. Was vor dem GPU-Lauf messbar war

**Spielzeug zuerst.** Im [CPU-Test](../tests/test_nullpunkt_laesion_toy.py)
liest eine kausale Query an Position 1 den Wert von Key 0. Ihre Logits
gegen Key 1 sind log 9, 0 und −log 99. Damit sind die Senkenmassen nativ
und unter A2 0,9, bei Null 0,5 und beim eingesetzten Referenzwert 0,01.
An den anderen Queries ändert sich nichts. Der Senkenbeitrag zum Unterschied
ist `0,9 log 50 − 0,49`, der Rest `0,1 log(0,5/0,99) + 0,49`.
V5 findet die erwarteten **87,786 %**. Bei drei Aufgaben liest der Ausgang
die Senke mit Logit `10 · (Masse − 0,6)`, bei den drei Kontrollen bleibt
er bei 3. Nach Null kippt der erste Logit von 3 auf −1. V6 findet **1,07497
Nat** gegen null. Eine fehlende Aufgabe lässt V6 offen, ein vertauschtes
Wortprofil widerlegt V6. Das prüft die Messung, keine Pythia-Hypothese.

**Grundleistung des unveränderten Pythia-410m.** CPU, Revision
`9879c9b5f8bea9051dcb0e68dff21493d67e9d4f`, je 30 vorab getrennte
Auswahlaufgaben. Die nächsten 30 je Aufgabe bleiben der Messung vorbehalten.
Die Fon-Einzelwörter stammen aus der öffentlichen [Fon-Fassung der
Menschenrechtserklärung][fon], gewählt nach [`fongbe_material`][prompts]
mit Mindestlänge drei. Base64 verwendet hier einzelne Wörter.

| Aufgabe | Treffer von 30 | Konsequenz |
|---|---:|---|
| Wort kopieren / großschreiben | 30 / 29 | beide prüfen |
| Base64 kopieren, Englisch / Fon | 17 / 16 | beide ergänzend prüfen |
| Braille, Englisch / Fon | 0 / 0 | beide gestrichen |
| Hex, Englisch / Fon | 0 / 0 | beide gestrichen |
| Base64 dekodieren, Englisch / Fon | 0 / 0 | beide gestrichen |
| Wechsel / Bleiben, erstes Pronomen | 30 / 30 | beide prüfen |
| Wechsel / Bleiben, freie Sprache | 30 / 30 | beide ergänzend prüfen |

Die ursprüngliche Grenze für ganze Antworten war 8/30 (aufgerundete 25 %
aus Phase 12). Nach dem nativen Vortest wurde für die binären Sprachproben
vor jeder Läsion die strengere Grenze 21/30 festgelegt. Alle zugelassenen
Aufgaben müssen die jeweilige Grenze nochmals nativ **und in jedem intakten
A2** erreichen. Die freie Probe hat zusätzlich ihre eigene Prüfung.
Es wird kein einzelner misslungener Prüffall aussortiert. Die Nullen
betreffen diese Formate mit vier Beispielen. Sie erlauben keine allgemeine
Aussage zur Fähigkeit von Pythia.

## 6. Was die Literatur tatsächlich trägt

**Die Folge.** Am 28.12.2026 führte das [MLST-Videoverzeichnis][mlstfeed]
[ChatGPT Can Speak. But Does It Understand? — Yosef Grodzinsky][video]
vom 24.12. an erster Stelle. Geprüft an der Beschreibung und dem
[Originaltranskript][script] von MLST. Die direkte YouTube-Wiedergabeseite
war hier gesperrt. Bei 1:48 geht es um Chomskys These, rein statistische
Modelle reichten für den Spracherwerb nicht aus. Bei 1:04:56 warnt Chomsky
vor mechanistischen Schlüssen aus einer Nachbildung in Silizium. Ab
1:06:13 wendet Grodzinsky gegen eine reine Seltenheitserklärung ein, dass
Menschen mit Broca-Aphasie selbst ein häufiges Wort wie *the* auslassen.

Die Folge verweist auf [ein Buch][book] und mehrere Arbeiten. Zum Beispiel
mit Schieben und Zeigen bei 53:05 passt Grodzinsky (1989),
[Agrammatic comprehension of relative clauses][rel], [Autorenfassung][relpdf],
S. 491–494, Beispiel 10 und Tabelle 2. Vier Betroffene und vier Kontrollen
ordneten 40 Sätze Bildern zu. Bei rechtsverzweigten Relativsätzen betrugen
die Fehleranteile der Betroffenen 7,5 % bei Subjektlücke und 47,5 % bei
Objektlücke. Die Kontrollen blieben fehlerfrei. Das ist Satzverständnis.
Für Auslassungen und Ersetzungen funktionaler Elemente in der Produktion
siehe [Grodzinsky 2000, § 2.7.1][production]. Die ausdrücklich genannte
[Arbeit von 2021][syntax] fasst 17 fMRT-Studien zur Syntax zusammen.
Die in der Videobeschreibung an erster Stelle genannte
[Arbeit von 2020][neg] lokalisiert ein Korrelat logischer Negation in der
linken vorderen Insula mit Reaktionszeitmessung und fMRT.

Zur Düsseldorfer Wachchirurgie ab 54:57 passt außerdem [Rapp et al.
2026][rapp]. Bei 48 Betroffenen zeigten die komplexen Satztests vor und
nach der Operation größere Schwierigkeiten als die Standardtests.
Die Autoren nennen die intraoperative Validierung als noch offen.
Das motiviert die Aufgabenbatterie und zeigt eine Grenze von V6. Eine
Untersuchung einzelner Folgetokens kann syntaktische Ausfälle übersehen.

Keines dieser Ergebnisse ist ein frequenzbereinigter Ausfall von *the*
in einer nächsten Tokenverteilung. Sie motivieren die Frage nach selektiven
Ausfällen und die Kontrolle der Häufigkeit. V6 entscheidet Chomskys These nicht.

**Unsicherheit.** Der passende Treffer ist Liu et al., arXiv:2609.02959.
[V1][v1] hieß *The Geometry of Ignorance*, [V2][v2] heißt *The Direction
of Ignorance: LLMs Encode and Temper a Unigram Prior*. Tabelle 1 enthält
Pythia-410M (R² 0,749 für die Unigramm-Approximation). Das λ dort ist eine
Projektion des letzten normierten Zustands auf eine Richtung im Unembedding.
Bei wenig Kontext ist das Gewicht der Grundhäufigkeiten hoch. Mit mehr
kohärentem Kontext fällt es. Größere Modelle der verglichenen Familien
erreichen tendenziell niedrigere Plateaus, bei Llama-3.1-70B sogar negative
Werte (§ 4, Abb. 3 und 6). Abb. 14 zeigt drei Beispiele mit Komma, Punkt
und *The* nach gezielter Abschwächung bei Llama-3.2-3B-Instruct.

Das widerspricht der pauschalen Lesart, größere Modelle unterdrückten
gerade bei Unsicherheit Füllwörter. Für V6 ist die Grundhäufigkeit eine
konkrete Alternativerklärung. Beide Forschungsrichtungen stützen den
Vergleich, lassen sein Vorzeichen bei gleicher Häufigkeit offen und sagen
für Umkodierung, Sprachwechsel oder Key 0 keinen Effekt voraus.

[weird]: https://github.com/Erikiss/WeirdChat/blob/2ad4f8d6d641ee2617fe4f5083a58b509fca375b/examples/03_deepspec_draft_surprise/RESULTS.md
[hf]: https://huggingface.co/datasets/Transluce/WeirdChat/tree/68cbdd7dc91e0ec7686655df291a3e48cc9d002e/data
[hf2]: https://huggingface.co/datasets/Transluce/WeirdChat/tree/3460e41491308601cd68ee377011c7b7a8f0b4b3/data
[export]: https://github.com/Erikiss/WeirdChat/blob/2ad4f8d6d641ee2617fe4f5083a58b509fca375b/examples/03_deepspec_draft_surprise/phase1_export_weirdchat.py
[p12]: https://github.com/Erikiss/WeirdChat/blob/2ad4f8d6d641ee2617fe4f5083a58b509fca375b/examples/03_deepspec_draft_surprise/phase12_schrift_kontrolle_dosis.ipynb
[p18]: https://github.com/Erikiss/WeirdChat/blob/2ad4f8d6d641ee2617fe4f5083a58b509fca375b/examples/03_deepspec_draft_surprise/phase18_kern.ipynb
[atlas]: https://github.com/Erikiss/Interface-Neuron-Atlas-by-GoodFire-AI/blob/6f9e080686a3c8f6d935692da78bacd57bf8b6c8/experiments/svd_tail/README.md
[ergebnisse]: https://github.com/Erikiss/Interface-Neuron-Atlas-by-GoodFire-AI/blob/6f9e080686a3c8f6d935692da78bacd57bf8b6c8/experiments/svd_tail/ERGEBNISSE.md
[sv1]: https://github.com/Erikiss/Interface-Neuron-Atlas-by-GoodFire-AI/blob/6f9e080686a3c8f6d935692da78bacd57bf8b6c8/experiments/svd_tail/01_weight_svd.py
[sv2]: https://github.com/Erikiss/Interface-Neuron-Atlas-by-GoodFire-AI/blob/6f9e080686a3c8f6d935692da78bacd57bf8b6c8/experiments/svd_tail/02_activation_hooks.py
[sv3]: https://github.com/Erikiss/Interface-Neuron-Atlas-by-GoodFire-AI/blob/6f9e080686a3c8f6d935692da78bacd57bf8b6c8/experiments/svd_tail/03_causal_interventions.py
[common]: https://github.com/Erikiss/Interface-Neuron-Atlas-by-GoodFire-AI/blob/6f9e080686a3c8f6d935692da78bacd57bf8b6c8/experiments/svd_tail/common.py
[byte]: https://github.com/Erikiss/Interface-Neuron-Atlas-by-GoodFire-AI/blob/6f9e080686a3c8f6d935692da78bacd57bf8b6c8/experiments/svd_tail/fongbe_byte_routing.py
[byteraw]: https://github.com/Erikiss/Interface-Neuron-Atlas-by-GoodFire-AI/blob/6f9e080686a3c8f6d935692da78bacd57bf8b6c8/experiments/svd_tail/results/phase2_20261204T152450Z_fongbe_byte_routing.json
[r3]: https://github.com/Erikiss/Interface-Neuron-Atlas-by-GoodFire-AI/blob/6f9e080686a3c8f6d935692da78bacd57bf8b6c8/experiments/svd_tail/results/phase3_20261204T201315Z.json
[gpu]: https://github.com/Erikiss/Interface-Neuron-Atlas-by-GoodFire-AI/blob/6f9e080686a3c8f6d935692da78bacd57bf8b6c8/experiments/svd_tail/results/gpu_t4/phase3_20261204T161925Z.json
[fon]: https://github.com/Erikiss/Interface-Neuron-Atlas-by-GoodFire-AI/blob/6f9e080686a3c8f6d935692da78bacd57bf8b6c8/experiments/svd_tail/data/udhr_fon_eng.json
[prompts]: https://github.com/Erikiss/Interface-Neuron-Atlas-by-GoodFire-AI/blob/6f9e080686a3c8f6d935692da78bacd57bf8b6c8/experiments/svd_tail/prompts.py
[mlstfeed]: https://app.rescript.info/api/public/homepage-videos?limit=10
[video]: https://www.youtube.com/watch?v=gNyceR67wOg
[script]: https://app.rescript.info/share/l_syymrkIBgHNnzl9vq6StNj_cCG1kj3x1AC1szPvyg
[book]: https://doi.org/10.7551/mitpress/15932.001.0001
[rel]: https://doi.org/10.1016/0093-934X(89)90031-X
[relpdf]: https://www.grodzinskylab.com/_files/ugd/c87df0_f80f66e0e54e4592a30b59c27367dc52.pdf
[production]: https://www.grodzinskylab.com/_files/ugd/c87df0_9f1fbee8b9b1487e9003109a4412d9f3.pdf
[syntax]: https://doi.org/10.1016/j.cortex.2021.06.003
[v1]: https://arxiv.org/pdf/2609.02959v1
[v2]: https://arxiv.org/pdf/2609.02959v2
[minimal]: https://github.com/Erikiss/WeirdChat/blob/2ad4f8d6d641ee2617fe4f5083a58b509fca375b/examples/03_deepspec_draft_surprise/phase12_minimalpaar_v2.ipynb
[neg]: https://doi.org/10.1007/s00429-019-01975-w
[rapp]: https://doi.org/10.3389/fonc.2026.1762147
