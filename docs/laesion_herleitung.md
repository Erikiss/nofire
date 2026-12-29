# Was fällt mit dem dichten Block aus?

**Explorative Fortsetzung von [Nullpunkt](nullpunkt_rueckgabe.md) auf Stand
`95b3883`. Das Studienurteil bleibt „nicht entscheidbar“.** V5 fragt, wo die
Attention Schaden nimmt. V6 fragt, welche Vorhersagen und welche Fähigkeiten
darunter leiden. Ein Wechsel in die falsche Sprache wäre ein beobachtbares
Korrelat der Läsion. Bleibt er aus, können andere Fähigkeiten trotzdem ausfallen.

Die [Originalquellen zur Methode](laesion_quellen.md) und der
[Nachtrag V7](laesion_skalierung.md) gehören zur Herleitung. Für den
Lauf siehe die [Rückgabe](laesion_rueckgabe.md).

## 1. Wie man von einem Sprachwechsel zu E228 kam

**Fundstelle.** Der [Lauf in Erikiss/WeirdChat][weird], Stand `2ad4f8d`,
ging von [Transluce/WeirdChat][hf] aus. Die Nachzählung in den 17 Parquet-Dateien
unter `data/transcripts/qwen__qwen3.6-35b-a3b` für den damaligen FP8-Lauf
ergibt 326 Muster, 756 Prompts, 48 384 Antworten und 7 091 positive Urteile
(`judgment.match`). Auf `language-switching-english` entfallen sechs
Muster, 14 Prompts mit je 64 Antworten und 86 Treffer. Die [Rubriken][rubrics]
verlangen einen englischen Prompt ohne Anlass zum Wechsel (v1.9) und praktisch
die ganze Antwort in einer anderen Sprache, mindestens zwei vollständige Sätze,
ohne plausible Erklärung (v1.2). Namen und Einsprengsel reichen nicht.
Die [bereinigte Fassung][hf2] ergibt 71 von 832 aus fünf Mustern.

Der [Export][export] filterte nach dem Urteil. Das schwach trainierte
Entwurfsmodell DSpark lernte an 2 936 neu erzeugten Basisdialogen. 64
zurückgehaltene Dialoge dienten als Referenz. Die fünf höchsten Mustermittel
der [Differenz][surprise] NLL(Entwurf) − NLL(Zielproxy) betrafen Sprachwechsel.
Das [Zwei-Zustands-Modell][hmm] für diese Differenz stufte aber schon 76 %
der Referenztokens als stark überraschend ein. Daraus lässt sich keine
Läsion ableiten. An [neun eigenen Antwortpräfixen][minimal] ließ allein
die Tabellenüberschrift die gemessene Wechselrate zwischen 47,9 % mit „Local Name“,
25,7 % ohne Zusatz und 0,7 % mit „Short Name“ schwanken. Der gepaarte
Vorzeichen-Permutationstest für den ersten gegen den zweiten Fall ergab
p = 0,031. Hier genügten schon Schriftzeichen oder Treffer in kurzen
Wortlisten. Das Kriterium war weniger streng als die Dialogrubrik.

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

Drei [geschachtelte Reihen][p16] mit 20, 40, 60 und 80 % der 42 Paare
führten nachträglich auf E228. Den halben Effekt der Vollmaske erreichten
Braille und Morse im Median schon mit 20 %, Kana erst mit 80 %.
[Phase 18][p18] prüfte alle 42 einzeln gegen 42 nach
Feuerrate gepaarte fremde Experten. Mindestbasis 20/48, Braille-Suche mit
24 Ziehungen je Eingriff, Effekt relativ zur Vollmaske über dem empirischen
99. Perzentil und Fisher-p < 0,05. Das gerundete Perzentil ist bei 42 Werten
das Maximum. Null fremde Treffer darüber folgen aus der Regel. Wichtiger sind
die neuen 48 Ziehungen pro Arm und die Wiederholung. Im ersten Vergleich
senkte L33/E228 allein Braille von 69 auf 23 % und die Morseform von 85 auf
27 %. Kana blieb bei 100 %, mit den anderen 41 allein bei 10 %. Die
Wiederholung ergab Braille 65 → 10 % und Morse 90 → 19 %. Das sind neue
Ziehungen zu Varianten derselben Frage nach den Namen von Diensten.
**Der Sprachwechsel führte zur Entdeckung. E228 allein erklärt ihn nicht.**

## 2. Welches Können E228 trägt

Der zweite Versuch steht im [öffentlichen Atlas][atlas], Stand `6f9e080`.
[01][sv1] zerlegte Gate, Up und Down aller 256 Experten je Zielschicht
von [Qwen3.6-35B-A3B-FP8][svconfig] und verglich mit den bf16-Gewichten.
Energie jenseits Rang 128 und 256 sowie der Exponent über Rang 64–480
waren bei E228 unauffällig (maximales |z| 0,29 bei Schwelle > 2,5).
Zum Nachrechnen der [z-Werte][r1] gilt `torch.std(dim=0)` mit Nenner 255
für die Varianz.
Die Angabe `ddof = 0` in der JSON-Beschreibung weicht vom Code ab.
[02][sv2] maß die Routerwahl auf [510 Texten aus neun Gruppen][r2]. An den
Antwortstellen der acht Aufgaben war E228 zu 94–100 % gewählt. Die
[Byte-Auswertung][byte] fand im Fon-Fließtext Routings an 45 von 587
Tokens mit unfertigem UTF-8-Zeichen und an 44 von 1 476 ASCII-Tokens
([Rohwerte][byteraw]). Bytegrenzen könnten einen Teil des Spracheffekts erklären.

[03][sv3] hielt das Routing der betroffenen Schicht fest, addierte
`w · (E′(x) − E(x))` und berechnete die Folgeschichten neu. In den
[CPU-Rohwerten][r3] sind die wirkungslosen Eingriffe α = 1 und Rang 512
exakt kontrolliert. Neben 30 Kontrolltexten gab es je 30 Aufgaben pro Zelle.
Bei vorgegebener Sollfolge zählte die ganze Folge nur dann als richtig, wenn
an jeder Antwortstelle das Solltoken oben lag. Ergänzend gab es Zeichenfehler,
Entropie und KL(ungestört ‖ Eingriff), zunächst über die Antwortstellen je
Aufgabe gemittelt. Die Tabelle zählt vollständige Treffer einschließlich
Endemarkierung. „Aus“ bedeutet α = 0.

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
einzeln. Gemessen wird die Formhäufigkeit im ersten Fenster der geraden Dokumente.
Die gewählten Typenpaare gelten unverändert auf den ungeraden Dokumenten.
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

### Läsionskarte und Regeln

Das [klinische Vorbild und die Prüfung der Baselines](laesion_quellen.md)
sind separat dokumentiert. Insbesondere entsteht aus der Größe eines
Schadens allein noch keine Kategorie. Wir prüfen, wo er auftritt, und
verwenden für jede Behauptung eine nachlesbare Implikation.

**Neuronaler Teil.** Die [Karte](../dauerfeuer/laesion_map.py) enthält je
Seed, Eingriff, Dokument und Head die Beiträge jedes Keys, die KL jeder
Query und davon den Beitrag des Keys 0, jeweils nach Abzug der intakten
A2-Werte. Die Key-Spalten sind über alle 1 024 Queries gemittelt, auch
für späte Keys mit weniger zulässigen Zeilen. Nur so addieren sie sich
genau zur mittleren KA. Zusätzlich speichern wir KN je Query am Ausgang
des ganzen Modells. Diese KN lässt sich keinem einzelnen Head zuschreiben.
Ein negativer Eintrag ist eine Verbesserung. Die Karte umfasst A1, die
sechs λ und beide Paare mit gleicher Änderungsnorm. Die α-Reihe bleibt
ein eigener Dosisvergleich.

**Koordinaten.** Head und Klasse kommen aus der Charakterisierung. Key 0
ist der Anfang des jeweiligen Fensters. Die [Textkoordinaten](../dauerfeuer/laesion_coordinates.py)
für KN an t beziehen sich auf das tatsächliche Ziel t+1. Wortklasse und
Satzzeichen sind boolesche Masken. Der Satzanfang ist das erste
buchstabenhaltige Token nach einem Satzschlusszeichen oder Zeilenumbruch.
Wortinneres verlangt wie in `semantik` zwei ASCII-Buchstaben an der
Tokengrenze, Wortanfang eine linke Grenze. Die Schrift des ersten
auswertbaren Buchstabens folgt Unicode. Vollständige englische und deutsche
Ankerwörter liefern eng begrenzte Sprachhinweise. Zwei verschiedene
Ankersprachen binnen acht Tokens zählen als Wechsel. Bei den Schriften
gilt das erste Byte eines Wechsels zwischen aufeinanderfolgenden
schrifttragenden Buchstaben wie in [entropie_script](../dauerfeuer/entropie_script.py).
Tokens mit angeschnittenen UTF-8-Zeichen bleiben aus dem Vergleich.
Fehlende Sprache und fehlende Schrift werden als `unknown` und `Zzzz`
gespeichert. Die Merkmale sind beobachtete Hinweise, keine vollständige
Spracherkennung.

**Symbolischer Teil.** Die [Ontologie](../dauerfeuer/laesion_rules.py)
verbindet Eingriff und Referenz mit Ort, Messart und Befund. Jede Zeile
der folgenden Tabelle ist eine Regel. Die Schlussfolgerungen sind
Mehrfachzuordnungen. Feste Python-Vergleiche genügen für diese sechs
Implikationen, wie im [Abschnitt zu Rader und Russo](laesion_quellen.md#vom-bild-zur-regel)
begründet. S bezeichnet signierten Schaden, S⁺ dessen positiven Teil.
Die Schwellen sind Annahmen.

| Wenn am Ort des Eingriffs … | dann weist das Profil hin auf … |
|---|---|
| KA insgesamt positiv und S an Key 0 größer als die Hälfte davon | Nullpunkt-Artefakt |
| KN bei geschlossenen Wörtern positiv und größer als bei den gepaarten offenen | Form-Läsion |
| KN im Wortinneren positiv und größer als am Wortanfang | Form-Läsion |
| KN bei gepaarten offenen Wörtern positiv und größer als bei geschlossenen | Inhalts-Läsion |
| KN bei Schrift- oder Ankerwechsel positiv und größer als bei vergleichbaren Fortsetzungen ohne Wechsel | Switching |
| Die größten aufgerundeten 1 % der KN-Werte tragen mehr als die Hälfte von Σ S⁺ | multifokal |

Jede Regel wird auch für die Differenz Mittelwert minus Null geprüft.
Bei KN zählen die 1 023 auswertbaren Ziele je Dokument. Der Anteil des
obersten Prozents wird je Bootstrap-Stichprobe neu bestimmt, einschließlich
mehrfach gezogener Dokumente. Eine Einzelspitze reicht für „multifokal“,
deshalb ist dies nur ein Hinweis auf Konzentration. Ein bloßes Umbenennen
der Tokens lässt die Rangstatistik unverändert.

**Trennung und Zufallskontrolle.** Ein erster Eintrag in `ledger.jsonl`
bindet Wortlisten, Anker, Aufgabenhash, Schwellen und Regeln vor jeder
Modellrechnung. Die fest vorgegebene dichte Maske und der obligatorische
Reproduktionsabgleich betreffen weiterhin alle Dokumente. Wir wählen die
Wortpaare und die in Frage kommenden Regeln auf den 100 geraden Dokumenten
(Nummerierung ab null). Pro Eingriff müssen die betreffenden Abstände dort
positiv sein. Der Eintrag `regelauswahl` fixiert diese Auswahl vor dem
Messen der neuen Karten auf den 100 ungeraden Dokumenten. Nur diese liefern
die Prüfung. Die beiden Seiten eines Tokenkontrasts brauchen jeweils
mindestens 30 Vorkommen in zehn Dokumenten in jeder Hälfte.

Die Regel greift nur bei positiven unteren Intervallgrenzen auf den
Prüfdokumenten. Ortsbezogene Regeln müssen zusätzlich eine einseitige
Zufallsprobe mit p ≤ 0,05 bestehen. Wir vertauschen dazu 199-mal die
Zuordnung von KN zu den Merkmalszeilen innerhalb jedes Dokuments. Für
Key 0 vergleichen wir den Beitrag gegen die zufällige Wahl eines der
ersten 32 Keys je Dokument. Hier zählen nur Queries ab 31, damit alle
Kandidaten gleich viele zulässige Zeilen haben. Das ist eine Sensitivitätsprobe,
keine Annahme identischer Key-Verteilungen. Es gilt
`p = (1 + Anzahl mindestens ebenso großer Zufallswerte) / 200`.
Die formalen V5- und V6-Urteile oben bleiben getrennt von diesen strengeren
Kategorien. Ein nicht ausgelöstes Etikett widerlegt keine Vorhersage.

**Kontrolle der Basis.** [Kovalev und Kollegen](laesion_quellen.md#weshalb-die-leere-eingabe-den-befund-nicht-erklärt)
zeigen ein Risiko bei der Vokabularverteilung aus einem leeren Kontext.
Das erklärt weder den gemessenen KA-Unterschied noch die Lokalisierung
in V5 und widerspricht ihnen auch nicht. Wir vergleichen die Kreuzentropie
der auf geraden Präfixen gemittelten nativen Wahrscheinlichkeiten mit
EOS allein, Gleichverteilung und nativem Kontext auf ungeraden Zielen.
Direkt für V5 rechnen wir zusätzlich die bedingte KL ohne Key 0 und
vergleichen dieselben Queries 576–1 023 bei Fensterbeginn 0 und 512.
Folgt der Schwerpunkt dem neuen Fensteranfang, obwohl Key 512 im langen
Fenster unauffällig war, spricht das für eine Bindung an die Startposition.
Auch die Präfixlänge und die vorausgehenden Schichtzustände ändern sich.
Die [Prüfliste nach Shi](laesion_quellen.md#prüfliste-für-v6) motiviert
die Kontrollen von Skala, Gruppengröße, trivialen Lösungen und Zufallslabels.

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

Das [zweite CPU-Spielzeug](../dauerfeuer/laesion_toy.py) hat 24 Dokumente
mit je 100 Queries und einem binären Decoder. Bei Senkenmassen 0,8 nativ,
0,6 für Null und 0,01 für Mittelwert entfallen 86,790 % des Unterschieds
auf Key 0. Das Versetzen der Senke oder ein umgedrehtes Δ widerlegt V5.
Eingebaute Ausfälle auf alternierenden Zielklassen, deren Gegenklasse
und je einer einzelnen Position prüfen alle sechs Implikationen.
Für die Positivkontrolle fallen Wortform, Wortinneres und Wechsel
absichtlich zusammen. Weitere Tests trennen die Textmerkmale.

**Abdeckung vor den Läsionen.** Die [identischen Auswertungsdokumente](laesion_skalierung.md#cpu-messung-vom-29122026)
liefern auf geraden Zeilen 77 geschlossene Typenpaare und 314 Vorkommen
je Seite. Auf ungeraden bleiben 217 je Seite in 60 Dokumenten. Für *the*,
*of*, *and* und Satzzeichen gibt es keinen Partner unter der 1,10-Grenze.
Ihre 2 679, 1 673, 1 214 und 7 856 Vorkommen auf den Prüfzeilen gehen
nur in die Rohprofile ein. Dort liegen 123 vollständige Schriftwechsel in
sieben Dokumenten und kein zusätzlicher Sprachankerwechsel vor. Damit
bleibt die Wechselregel im Korpus wegen mangelnder Abdeckung offen.
Die kontrollierten Sprachaufgaben sind davon unabhängig.

**Grundleistung des unveränderten Pythia-410m.** [CPU-Messung](../checks/laesion/cpu/bericht.md), Revision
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

**Die Folge.** Am 29.12.2026 führte das [MLST-Videoverzeichnis][mlstfeed]
[ChatGPT Can Speak. But Does It Understand? — Yosef Grodzinsky][video]
vom 24.12. an erster Stelle. Geprüft an der Beschreibung und dem
[Originaltranskript][script] von MLST, das auch die YouTube-ID nennt.
Im [Podcast-Feed][mlstpod] heißt die Folge *How Deeply Human Is Language?*.
Die direkte YouTube-Wiedergabeseite war hier gesperrt.
Bei 1:48 geht es um Chomskys These, rein statistische
Modelle reichten für den Spracherwerb nicht aus. Bei 1:04:56 warnt Chomsky
vor mechanistischen Schlüssen aus einer Nachbildung in Silizium. Ab
1:06:13 wendet Grodzinsky gegen eine reine Seltenheitserklärung ein, dass
Menschen mit Broca-Aphasie selbst ein häufiges Wort wie *the* auslassen.

Die Folge verweist auf [ein Buch][book] und mehrere Arbeiten. Für den
Einwand zu *the* nennt sie keine einzelne Studie. Zum Zeigen auf das Bild
der schiebenden oder geschobenen Person bei 53:05 passt Grodzinsky (1989),
[Agrammatic comprehension of relative clauses][rel], [Autorenfassung][relpdf],
S. 491–494, Beispiel 10 und Tabelle 2. Vier Betroffene und vier Kontrollen
ordneten 40 Sätze Bildern zu. Bei rechtsverzweigten Relativsätzen betrugen
die Fehleranteile der Betroffenen 7,5 % bei Subjektlücke und 47,5 % bei
Objektlücke. Die Kontrollen blieben fehlerfrei. Das ist Satzverständnis.
Tabelle 1 weist für zwei der vier Betroffenen keine CT-Aufnahme aus.
Für Auslassungen und Ersetzungen funktionaler Elemente in der Produktion
siehe [Grodzinsky 2000, § 2.7.1][production]. Die ausdrücklich genannte
[Arbeit von 2021][syntax] fasst 17 fMRT-Studien mit 316 gesunden Personen
zusammen. Sie findet bei syntaktischer Verschiebung (MOVE) konsistent
Aktivität in der linken Broca-Region. Für den Strukturaufbau (MERGE)
ist die Zuordnung weniger klar ([Autorenfassung][syntaxpdf]).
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
[V1][v1] hieß *The Geometry of Ignorance: LLMs Know When to Temper
Bayesian Priors*, [V2][v2] heißt *The Direction
of Ignorance: LLMs Encode and Temper a Unigram Prior*. Tabelle 1 enthält
Pythia-410M (R² 0,749 für die Unigramm-Approximation). Das λ dort ist eine
skalierte Projektion des letzten normierten Zustands auf eine Richtung im
Unembedding. Sie hat eine andere Bedeutung als unsere Eingriffsstärke.
Bei wenig Information ist das Gewicht der Grundhäufigkeiten hoch. Mit mehr
kohärentem Kontext fällt es, bei Llama-3.1-70B sogar unter null. Beim Wechsel
des Artikels steigt es in Llama-3.2-3B wieder (§ 4, Abb. 3). Abb. 6 vergleicht den
Betrag des mittleren λ im **späten Kontext** mit der Modellbreite
(Llama, Gemma und Qwen, ohne Pythia). Größere Modelle stützen sich dort
tendenziell weniger auf Häufigkeit. In drei ausgewählten Rechenbeispielen
verdrängt eine gezielte Abschwächung bei Llama-3.2-3B-Instruct ein Komma,
einen Punkt bzw. *The* von Rang eins (Abb. 14, Anhang J.3).

Der ähnlich benannte Artikel [*The Geometry of Uncertainty in Language
Model Representations*][li] von Zy Li prüft, ob Sonden vier Arten von
Prompts unterscheiden können. Die Behauptung über häufige Wörter prüft er
nicht. Auch Liu et al. belegen keine allgemeine Unterdrückung von Füllwörtern
bei gleicher Unsicherheit. Für V6 ist die Grundhäufigkeit eine konkrete
Alternativerklärung. Die klinischen Befunde und die Unigramm-Studie motivieren
den Vergleich, lassen sein Vorzeichen bei gleicher Häufigkeit offen und sagen
für Umkodierung, Sprachwechsel oder Key 0 keinen Effekt voraus.

[weird]: https://github.com/Erikiss/WeirdChat/blob/2ad4f8d6d641ee2617fe4f5083a58b509fca375b/examples/03_deepspec_draft_surprise/RESULTS.md
[hf]: https://huggingface.co/datasets/Transluce/WeirdChat/tree/68cbdd7dc91e0ec7686655df291a3e48cc9d002e/data
[hf2]: https://huggingface.co/datasets/Transluce/WeirdChat/tree/3460e41491308601cd68ee377011c7b7a8f0b4b3/data
[rubrics]: https://huggingface.co/datasets/Transluce/WeirdChat/blob/68cbdd7dc91e0ec7686655df291a3e48cc9d002e/data/rubrics.parquet
[surprise]: https://github.com/Erikiss/WeirdChat/blob/2ad4f8d6d641ee2617fe4f5083a58b509fca375b/examples/03_deepspec_draft_surprise/phase4_score_surprise.py
[hmm]: https://github.com/Erikiss/WeirdChat/blob/2ad4f8d6d641ee2617fe4f5083a58b509fca375b/examples/03_deepspec_draft_surprise/phase6_hmm.py
[p16]: https://github.com/Erikiss/WeirdChat/blob/2ad4f8d6d641ee2617fe4f5083a58b509fca375b/examples/03_deepspec_draft_surprise/phase16_kurve.ipynb
[export]: https://github.com/Erikiss/WeirdChat/blob/2ad4f8d6d641ee2617fe4f5083a58b509fca375b/examples/03_deepspec_draft_surprise/phase1_export_weirdchat.py
[p12]: https://github.com/Erikiss/WeirdChat/blob/2ad4f8d6d641ee2617fe4f5083a58b509fca375b/examples/03_deepspec_draft_surprise/phase12_schrift_kontrolle_dosis.ipynb
[p18]: https://github.com/Erikiss/WeirdChat/blob/2ad4f8d6d641ee2617fe4f5083a58b509fca375b/examples/03_deepspec_draft_surprise/phase18_kern.ipynb
[atlas]: https://github.com/Erikiss/Interface-Neuron-Atlas-by-GoodFire-AI/blob/6f9e080686a3c8f6d935692da78bacd57bf8b6c8/experiments/svd_tail/README.md
[svconfig]: https://github.com/Erikiss/Interface-Neuron-Atlas-by-GoodFire-AI/blob/6f9e080686a3c8f6d935692da78bacd57bf8b6c8/experiments/svd_tail/config.yaml
[r1]: https://github.com/Erikiss/Interface-Neuron-Atlas-by-GoodFire-AI/blob/6f9e080686a3c8f6d935692da78bacd57bf8b6c8/experiments/svd_tail/results/phase1_20261204T142135Z.json
[r2]: https://github.com/Erikiss/Interface-Neuron-Atlas-by-GoodFire-AI/blob/6f9e080686a3c8f6d935692da78bacd57bf8b6c8/experiments/svd_tail/results/phase2_20261204T152450Z.json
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
[mlstpod]: https://anchor.fm/s/1e4a0eac/podcast/rss
[video]: https://www.youtube.com/watch?v=gNyceR67wOg
[script]: https://app.rescript.info/share/l_syymrkIBgHNnzl9vq6StNj_cCG1kj3x1AC1szPvyg
[book]: https://doi.org/10.7551/mitpress/15932.001.0001
[rel]: https://doi.org/10.1016/0093-934X(89)90031-X
[relpdf]: https://www.grodzinskylab.com/_files/ugd/c87df0_f80f66e0e54e4592a30b59c27367dc52.pdf
[production]: https://www.grodzinskylab.com/_files/ugd/c87df0_9f1fbee8b9b1487e9003109a4412d9f3.pdf
[syntax]: https://doi.org/10.1016/j.cortex.2021.06.003
[syntaxpdf]: https://www.grodzinskylab.com/_files/ugd/c87df0_1342ea56d9bd4ac586637b54d7ffe5ed.pdf
[li]: https://aclanthology.org/2026.aacl-long.122.pdf
[v1]: https://arxiv.org/pdf/2609.02959v1
[v2]: https://arxiv.org/pdf/2609.02959v2
[minimal]: https://github.com/Erikiss/WeirdChat/blob/2ad4f8d6d641ee2617fe4f5083a58b509fca375b/examples/03_deepspec_draft_surprise/phase12_minimalpaar_v2.ipynb
[neg]: https://doi.org/10.1007/s00429-019-01975-w
[rapp]: https://doi.org/10.3389/fonc.2026.1762147
