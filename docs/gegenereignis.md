# Phantom Edits und Dauerfeuer

**Explorativ, 29.12.2026.** Das Studienurteil [„nicht entscheidbar“](befund.md) bleibt bestehen.
Wir prüfen, ob die Aktivität auch ohne hohe lokale Wahrscheinlichkeit einer anderen Zerlegung
auftritt und was geschieht, wenn wir eine solche Zerlegung selbst einsetzen. Ein solcher
Eingriff hält jedes Byte fest. Die Alternative ist ein plausibler Wortwechsel an derselben Stelle.
Die Prüfung benötigt weder Korrelationen noch den Holonomie-Lauf.

## Befunde auf der CPU

**Was bleibt bei gleichem Text?** Bei Pythia-410M hat eine geänderte Zerlegung im
ersten Block im Mittel 70 % des Abstands eines Wortwechsels, im letzten noch 29 %.
Die Art des Schnitts macht einen großen Unterschied. Im letzten Block liegt φ bei
0,085 für das abgetrennte Leerzeichen und bei 0,487 für den Schnitt im Wort.
Die CPU untersucht den nativen Residualstrom. Die Frage nach den Communities und
den dichten Q/K-Neuronen bleibt bis zur [GPU-Auswertung](gegenereignis_rueckgabe.md) offen.

**Zieht ein Phantom mindestens eines nach sich?** Nein, gemessen an der zusätzlichen
Startmasse auf der festen Fortsetzung. Bei keinem der sechs Stände reicht auch nur eine
obere Intervallgrenze bis 1. Die **C-Teile von V11 und V12 sind für alle sechs nativen
Pythia-Stände widerlegt**. Über eine Rückkopplung beim freien Erzeugen entscheidet
dieser Test nicht.

![Links der Formanteil über die durchlaufenen Blöcke, rechts die zusätzliche Startmasse je Spaltung mit unterbrochener y-Achse](gegenereignis.png)

Die durchgezogenen Linien zeigen die finalen Modelle, die gestrichelten Zwischenstände
von 410M. Die rechte Achse ist zwischen den Messwerten und der Schwelle unterbrochen.
Berechnet wurden die ersten 64 Dokumente wie in V7. Die folgenden Zahlen verwenden nur
die 32 ungeraden Dokumentindizes. Die [vollständigen Werte](../checks/gegenereignis/summary.json)
weisen die 32 geraden Pilotdokumente separat aus.

### Vier Konten auf 32 736 Vorhersagepositionen

Alle Angaben in Prozent. Die letzte Spalte zählt die Fälle, in denen die wahrscheinlichste
ID selbst zu p gehört. z ist darin nicht enthalten. Die vier ungerundeten Konten schließen
je Modell im Mittel bis auf einen absoluten Fehler unter 10⁻⁸.

| Pythia | c | p | z | a | Favorit in p |
|---|---:|---:|---:|---:|---:|
| 70M | 26,528 | 1,278 | 0,081 | 72,114 | 1 038 (3,171 %) |
| 160M | 39,411 | 1,293 | 0,034 | 59,262 | 916 (2,798 %) |
| 410M | 48,359 | 1,112 | 0,023 | 50,505 | 421 (1,286 %) |
| 410M · 4 000 | 42,109 | 1,173 | 0,018 | 56,700 | 486 (1,485 %) |
| 410M · 16 000 | 45,633 | 1,143 | 0,020 | 53,204 | 455 (1,390 %) |
| 410M · 64 000 | 47,558 | 1,123 | 0,019 | 51,301 | 440 (1,344 %) |

### B im Residualstrom

31 Dokumente tragen 120 Abspaltungen und 121 Wortspaltungen bei. Die Einzelspalten
beziehen sich auf den letzten Block. Die eckigen Klammern geben das punktweise
95-%-Intervall über ganze Dokumente an.

| Pythia | φ erster Block | φ letzter Block | Abspaltung | Wortspaltung |
|---|---:|---:|---:|---:|
| 70M | 0,722 | 0,689 [0,601, 0,784] | 0,214 | 1,104 |
| 160M | 0,724 | 0,648 [0,529, 0,773] | 0,256 | 0,931 |
| 410M | 0,701 | 0,290 [0,227, 0,368] | 0,085 | 0,487 |
| 410M · 4 000 | 0,747 | 0,545 [0,497, 0,603] | 0,168 | 0,930 |
| 410M · 16 000 | 0,722 | 0,403 [0,318, 0,501] | 0,102 | 0,678 |
| 410M · 64 000 | 0,704 | 0,349 [0,257, 0,451] | 0,098 | 0,574 |

Bei 410M sinkt der gemeinsame Endwert über die Trainingsstände. Innerhalb eines Modells
fällt die Kurve nicht durchgehend. Bei 160M steigt sie im letzten Block von 0,438 auf
0,648. Allein für den inneren Schnitt beim finalen 410M umfasst das Intervall
[0,359, 0,633] die Hälfte. Die getrennten Schnittarten wurden an verschiedenen Stellen
gezogen. Der Unterschied zwischen ihnen ist daher kein gepaarter Vergleich derselben Wörter.

**Nachlauf.** Die folgende Tabelle zeigt den mittleren quadrierten Abstand F im letzten
Block, die Lücke allein am Wortende und den Abstand am Wortende bei 46 Umschnitten
aus 24 Dokumenten. Die Skalen sind modellspezifisch. Der beobachtete Rauschboden für
die wiederholte Zelle war in allen sechs Reihen null.

| Pythia | Wortende | +1 | +4 | +16 | Lücke | Umschnitt |
|---|---:|---:|---:|---:|---:|---:|
| 70M | 294,0 | 92,0 | 26,0 | 18,7 | 27,8 | 225,3 |
| 160M | 653,0 | 237,4 | 60,9 | 41,3 | 61,2 | 801,1 |
| 410M | 401,1 | 154,3 | 60,0 | 36,3 | 40,8 | 690,4 |
| 410M · 4 000 | 926,8 | 309,3 | 65,7 | 19,6 | 74,8 | 945,4 |
| 410M · 16 000 | 2 381,1 | 802,9 | 179,3 | 51,2 | 209,1 | 3 304,6 |
| 410M · 64 000 | 1 712,6 | 629,8 | 140,4 | 51,7 | 119,6 | 2 644,0 |

Die Spur klingt in allen sechs Reihen stark ab. Nach 16 Tokens bleibt ein messbarer
Abstand. Beim finalen 410M gehen Abspaltung und Wortspaltung von 114,7 bzw. 685,1 auf
34,7 bzw. 37,9 zurück. Auch die Lücke verändert den Zustand merklich.
Sie ist kein neutraler Ersatz für eine ungespaltene natürliche Eingabe.

### C auf 29 vollständigen Dokumenten

| Pythia | m(1) mit 95-%-Intervall | m(2) | m(4) | m(8) | m(16) mit 95-%-Intervall |
|---|---:|---:|---:|---:|---:|
| 70M | −0,099 [−0,336, 0,131] | 0,100 | 0,001 | 0,008 | 0,010 [−0,005, 0,025] |
| 160M | 0,097 [−0,059, 0,245] | 0,097 | 0,046 | 0,036 | 0,018 [0,008, 0,028] |
| 410M | 0,061 [−0,030, 0,175] | 0,045 | 0,024 | 0,014 | 0,012 [0,003, 0,023] |
| 410M · 4 000 | 0,093 [0,021, 0,181] | 0,059 | 0,030 | 0,020 | 0,011 [0,003, 0,021] |
| 410M · 16 000 | 0,113 [0,017, 0,244] | 0,085 | 0,039 | 0,028 | 0,018 [0,008, 0,031] |
| 410M · 64 000 | 0,058 [0,003, 0,142] | 0,071 | 0,033 | 0,024 | 0,018 [0,007, 0,032] |

V12 trifft den Start unter eins. Die vorhergesagte Überschreitung bis 16 bleibt aus.
Der Zustandsabstand wächst trotzdem. Im letzten Block von 410M beträgt er über
k = 0, 1, 2, 4, 8, 16 im Mittel 0, 53,6, 59,5, 66,3, 88,5 und 129,5.
Die erste Spaltung fällt besonders ins Gewicht, danach kommen grob fünf Einheiten pro
weiterer Spaltung hinzu. Bei 70M und 160M erreicht schon der erste Schnitt etwa die
Hälfte des Endabstands. Bei 410M nach 64 000 Schritten steigt er von 32,7 bei k = 1
auf 302,3 bei k = 16. Eine einheitliche Sprungstelle lässt sich aus den Reihen nicht
ablesen. Beim finalen 410M bewirken die 16 Lücken allein gegenüber dem natürlichen
Verlauf einen Abstand von 54,1. Die Dosisvergleiche beziehen sich alle auf dieselben Lücken.

**Numerische Grenze.** Die CPU-Reihe nutzt bfloat16. In der separaten
[Kontrolle auf Pilotdokument 0](../checks/gegenereignis/precision.json) lag φ zuletzt
bei 0,2181 gegenüber 0,2187 in float32. m(1) wechselte dagegen von −0,1165 auf +0,0044.
Die Dokumentintervalle erfassen keinen systematischen Rundungsfehler. Ein einzelner
Pilot belegt keine Stabilität der kleinen m-Werte. Die Aussagen zur Schwelle gelten für
das gerechnete Verfahren. Der GPU-Lauf liefert für das finale 410M zusätzlich dieselbe
64er-Stichprobe in float32.

## Was im festen Text vorkommt

Ein Tokenizer wählt für einen gegebenen Text eine kanonische Folge. Ein **Phantom** hat andere
IDs und exakt dieselben Bytes. Ein **echter Eingriff** ändert die Bytes. Das Wort „Phantom“
bezeichnet hier zunächst eine mögliche oder eingesetzte Alternative. Zwischen zwei Vorhersagen
auf fest vorgegebenen IDs wird gar keine alternative Ausgabe zurückgespeist.

Der [Audit](../checks/gegenereignis/tokenizer.json) verwendet die ersten 1 024 Pythia-IDs
aller 200 Dokumente. Das sind 204 800 Positionen. Der Pool stammt aus der Zerlegung ganzer
Dokumente ohne Spezialtokens (`dauerfeuer/data.py`, Stand `902b09f`). Der BPE-Teil und die
Zusatz-IDs des schnellen 410M-Tokenizers stimmen mit
[EleutherAI/pythia, 20B_tokenizer.json](https://github.com/EleutherAI/pythia/blob/a19eecb807ec2c79a39ebf18108816e6ffffc1d5/utils/20B_tokenizer.json)
überein. Für Llama haben wir die Bytes mit den
[Originalrängen und der Worttrennung von Meta](https://github.com/meta-llama/llama-models/blob/a059b09c423d05633c039e1874581da5f855b044/models/llama3/tokenizer.py)
und tiktoken neu zerlegt. Der GPU-Lauf verwendet den im Projekt geprüften HF-Snapshot.
Die lokale Brücke folgt für das BOS und die festen Texte
[neuron-communities, `31b1720`, `neuron_communities/data/tokens.py`](communities.md#bytes-und-llama).
Angebrochene Zeichen am rechten Rand bleiben einzelne Bytes. Keine Löschung mit
`errors="ignore"`, keine Unicode-Normalisierung.

| Zählung | Pythia | Llama 3 |
|---|---:|---:|
| Grundvokabular mit mindestens zwei Bytes | 50 009 | 127 744 |
| Davon mit einer Alternative aus zwei Tokens | 50 009 | 127 744 |
| Genau eine Zerlegung ab zwei Bytes | 0 | 0 |
| Bytefolgen mit zwei einzelnen IDs | 23 | 0 |
| Fenster mit anderen IDs nach erneutem Zerlegen | 5 | 0 |
| Ganze Ein-Token-Wörter mit führendem Leerzeichen ab drei Buchstaben | 68 068 | 68 918 |
| Davon zwischen Buchstaben teilbar | 68 068 | 68 918 |
| Davon auch ohne Leerzeichen im Vokabular | 51 367 (75,46 %) | 53 252 (77,27 %) |
| Ganze Ein-Token-Wörter ohne führendes Leerzeichen | 8 215 | 4 683 |
| Davon mit Leerzeichenzwilling | 7 653 | 4 528 |

Die Wortzahlen zählen Vorkommen mit bekannter rechter Grenze. Mehrdeutigkeit braucht hier
keine Annahme über vollständige Byte-Abdeckung. Für jede mehrbytige Grund-ID gibt es einen
konkreten Schnitt in zwei vorhandene Stücke. Bei Pythia kommen die 23 zusätzlichen IDs für
2 bis 24 Leerzeichen hinzu. Kanonisch ist jeweils die ID 50278 minus Länge. Unter 2 429
Vorkommen im Pool hat keine die konkurrierende ID. Die Behauptung über eine „leere Welt“
gilt für die untersuchten mehrbytigen Tokens. Einzelne Bytes und andere Modellklassen sind
damit nicht ausgeschlossen.

In den Dokumenten 40, 65, 82 und 196 verschmelzen beim erneuten Zerlegen die letzten zwei
Pythia-IDs. In Dokument 60 endet das Fenster mit zwei Bytes eines unvollständigen Zeichens,
die letzte ID wird zu zwei. Alle Indizes beginnen bei null. Llama startet schon mit der
Zerlegung des ausgeschnittenen Fensters. Seine Identität beim Rückweg prüft also vor allem
die Implementierung. Der Befund stützt die Abwesenheit eines Ausgabe-Eingabe-Wechsels im
Messablauf. Er erlaubt keine Aussage darüber, was die Gewichte beim Training gelernt haben,
ob jedes Trainingsbeispiel kanonisch war oder wie sich das Modell beim Erzeugen verhält.

## Konten und Abwesenheit (A)

Wir lesen nach Zeile t die Verteilung für Zeile t + 1. Die letzte Zeile hat kein bekanntes
Ziel. Llama beginnt mit BOS, bei Pythia fehlt die Vorhersage für die allererste ID.
Aus der Softmax über alle Ausgabeklassen buchen wir jede ID höchstens einmal, in dieser Reihenfolge.

1. **c** erhält die Wahrscheinlichkeit der vorgegebenen Ziel-ID.
2. **p** summiert alle übrigen IDs mit nichtleerer Bytefolge, die ein vollständiges Präfix
   der noch sichtbaren Bytes ist. Das schließt kürzere Stücke, Doppelgänger und Tokens über
   die nächste Grenze hinweg ein. Am rechten Rand fehlen möglicherweise längere Fortsetzungen.
3. **z** erhält den Wechsel eines alphabetischen Tokeninhalts um genau ein führendes
   ASCII-Leerzeichen. Dieser Test ist lokal an der ID, auch wenn der Inhalt ein Wortteil ist.
   Die strengere Wortgrenze gilt für B und die Wortzählung. Der Tausch allein ändert Bytes.
4. **a** ist der Rest einschließlich Stoppsymbolen und unbelegten Ausgabeklassen.
   Für das Tauschwort ist nur der Teil mit geeigneten Wörtern zulässig.

Damit gilt bis auf Rundung c + p + z + a = 1. p ist im sichtbaren Text eine Obergrenze für
die Masse erfolgreicher Alternativpfade, weil eine passende erste ID mit einer unpassenden
Fortsetzung enden kann. Eine favorisierte ID in p zählt separat als möglicher Phantomstart.
p + z ist die im Auftrag verlangte, weiter gefasste Messgröße.

**Test A** verwendet jede Llama-Vorhersageposition einmal, ohne auf das Pythia-Raster zu
runden. Für die Zone p + z ≤ 0,001 ziehen wir im selben Dokument gleich viele beliebige
Positionen ohne Zurücklegen. Die Stichprobe darf sich mit der Zone überschneiden.
Die dritte Menge umfasst den Rest mit p + z > 0,001. Alle 200 Dokumente zählen.

Für γ = 256 verwenden wir die vollständigen Gruppen ab zwei Mitgliedern. Aktiv sind je Schicht
die fünf größten Beträge von h × ∂log P(Favorit)/∂h am Eingang von `mlp.down_proj` der
SwiGLU-Schicht. Die Ableitung geht nur durch den jeweils aktuellen Rechenschritt.
Quelle sind `neuron_communities/{config,tail,harvest/attribution}.py`, Commit `31b1720`,
und der [Projektabgleich](communities.md#aktivität-und-bekannte-antwort).
Eine Gruppe ist an einer Zeile aktiv, sobald mindestens zwei Mitglieder aktiv sind.

In jeder der drei Mengen tauscht Curveball innerhalb einer Schicht die nicht gemeinsamen
Einträge gepaarter Zeilen. Zeilen- und Spaltensummen bleiben erhalten. Die Implementierung
für die GPU in `gegenereignis_llama._trade` spezialisiert `communities_null._trade` auf fünf
Einträge ohne Füllwerte. Alle Gruppen teilen dieselben 20 Ziehungen mit jeweils 20 Durchgängen,
ausgehend von der beobachteten Matrix. Eine Gruppe gilt als **da**, wenn ihre Zahl aktiver
Zeilen strikt größer ist als jedes der 20 Ergebnisse. Gleichstand reicht nicht.
Das ist ein Rangvergleich mit kleinster erreichbarer einseitiger Rangwahrscheinlichkeit 1/21.
Er liefert keine simultane Fehlerkontrolle über die Gruppen.

## Herstellung und Formanteil (B)

Wir ziehen vor der ersten Vorhersage pro Dokument bis zu vier Abspaltungen, vier innere
Schnitte und zwei Umschnitte an verschiedenen Stellen. Der Zufallsstart ist 11212 plus
Dokumentindex. Voraussetzung sind ein führendes Leerzeichen, mindestens drei alphabetische
Unicode-Zeichen, eine folgende Grenze ohne alphanumerisches Zeichen oder Unterstrich,
Start ab 128 und 16 Tokens Nachlauf. Die Abspaltung trennt nur das Leerzeichen ab.
Ein innerer Schnitt liegt zwischen vollständigen Zeichen. Unter mehreren gültigen Schnitten
wählen wir den mit dem größten Logit für das erste Stück im unveränderten Präfix.
Ein Umschnitt teilt die Bytes eines Wortes aus zwei Tokens an einer anderen inneren Grenze
und liefert nur den Abstand bei gleichem Text.

Die gewählten Pythia-Spannen werden anhand beider Bytegrenzen auf Llama übertragen.
Von 1 547 Einzelwörtern erlauben 1 471 denselben Test. 12 scheitern an Grenzen oder Tokenzahl,
19 an der Position und 45 am fehlenden Leerzeichenschnitt. Von 326 Umschnitten bleiben 187.
Die Originaltexte sind dadurch gleich, die Tauschalternativen und Schnitte dürfen je Modell
verschieden sein.

Für ein Original W und das höchstbewertete zulässige andere Ein-Token-Wort R aus a gilt
dieselbe Spaltungsart. Auch R muss sich so teilen lassen. Das Modell bewertet die erste ID
am Präfix, es gibt keine Garantie, dass der ganze Satz nach dem Tausch sinnvoll bleibt.
Die vier Zustände sind W₀, W₁, R₀ und R₁ mit 0 für ganz und 1 für gespalten.

| Zelle | Position i | Position i + 1 | i + 2 bis i + 17 |
|---|---|---|---|
| W₀ oder R₀ | Lücke | ganzes Wort | gleicher Nachlauf |
| W₁ oder R₁ | erstes Stück | zweites Stück | gleicher Nachlauf |

Die Lücke lässt einen Wert in `position_ids` aus. Sie liefert keinen sichtbaren Schlüssel.
Eine explizite Maske sperrt Füllzeilen und den kanonischen Cache ab dem Eingriff.
Die physische Zeilennummer entscheidet darüber, welche Schlüssel verfügbar sind. Die
RoPE-Position steuert nur die Rotation. Die bisherige `communities_llama._attribute` setzt
beides gleich. Die neue Auslese trennt sie und belässt das bestehende Modul unverändert.
Pro Dokument entsteht ein kanonischer KV-Cache. Jeder Zweig liest den gemeinsamen Anfang
daraus und rechnet nur seinen eigenen Rest. Der Kontrollabstand „Lücke“ vergleicht W₀ mit
dem unveränderten Durchlauf, der Rauschboden W₀ mit einer zweiten Berechnung derselben
Zelle im Batch. Der Rauschboden erfasst keine Unterschiede zwischen verschiedenen
Batchformen und Rechenkernen.

Für jeden Abstand d am Wortende und dann separat nach jedem der 16 weiteren Tokens bilden wir

```text
F = (d(W₀,W₁) + d(R₀,R₁)) / 2
T = (d(W₀,R₀) + d(W₁,R₁)) / 2
φ = Summe F / Summe T
```

Die Summen laufen über dieselben Wörter. Bei T = 0 in der Summe ist φ undefiniert.
Die gemeinsame Auswertung gewichtet jede Messstelle einmal. Daneben stehen beide Arten
getrennt. Für jeden Block verwenden wir die quadrierte euklidische Distanz seines
Residualstroms vor der abschließenden Modellnormalisierung. Für Communities und A2 ist d
die Anzahl ungleicher Aktivitätsbits, also auch eine quadrierte euklidische Distanz.
Die mittlere Schicht einer Gruppe ist das arithmetische Mittel über alle ihre Mitglieder.
Früh bedeutet unter 8, spät mindestens 15, jeweils ab null.

**Warum kann φ ein Anteil sein?** Schreibe einen Zustand als Textvektor plus Vektor der
konkreten ID-Folge. Bei orthogonalen Beiträgen oder im Mittel verschwindendem Kreuzterm
und gleichen mittleren ID-Abständen in beiden Vergleichen gilt E(F) = Dᵢ und
E(T) = Dₜ + Dᵢ. Erst dann schätzt φ den Anteil Dᵢ / (Dₜ + Dᵢ). Die Offline-Tests setzen
orthogonale Indikatoren für zwei Texte und vier ID-Folgen ein und erhalten die vorgegebenen
Anteile von 0 bis 1. Bei einem echten Modell können die beiden ID-Abstände verschieden sein.
Ein Leser nur der letzten ID kann etwa zwei verschiedene Endungen gleich behandeln.
φ = 1 beweist deshalb kein reines ID-Lesen, φ > 1 besagt zunächst nur F > T im Mittel.
φ = 0 zeigt Unempfindlichkeit gegen die getesteten Schnitte am gewählten Messort.
Beim Jaccard-Abstand käme noch ein je Paar wechselnder Nenner hinzu. Eine universelle
Verzerrung von 0,54 bis 0,67 lässt sich daraus nicht ableiten.

**Dichte Neuronen.** In Pythia-410M lesen wir den normalisierten Eingang von Block 10 aus
und wenden die gespeicherten A2-Gewichte für Query und Key je Seed an. Die festen Masken
aus der Entropie-Auswertung umfassen (158, 136), (161, 137), (163, 143) Neuronen.
Aktiv bedeutet ReLU-Ausgabe > 0. Der gepaarte Ratenunterschied ist am Originalwort
gespalten minus ganz mit Lücke. Wie in `semantik.py` mitteln wir zunächst je Head und
dann gleichgewichtet über nichtleere Heads. Die Abspaltung dient als Kontrolle.
Die im Auftrag genannten früheren Unterschiede sind Beobachtungen nach Kontrolle anderer
Merkmale. Der Eingriff liefert einen eigenen Kontrast und zerlegt diese Beobachtungen nicht.

## Stapel und Rückweg (C)

Vor der lokalen Position 512 verwenden wir die letzten 16 geeigneten Einzelwörter ab 128,
bei Llama auf übertragenen Pythia-Spannen. Die 512 bezieht sich je Modell auf sein eigenes
Raster. Wir bevorzugen einen inneren Schnitt und nehmen sonst die Abspaltung.
Die Schnitte stehen nach dem kanonischen Durchlauf fest. Nur die letzten k werden eingesetzt.
Alle sechs Zweige reservieren an allen 16 Stellen eine zusätzliche Position.
Ohne Schnitt steht dort eine Lücke. So unterscheiden sich die Positionen der Wortenden
und des Nachlaufs nie zwischen den Dosen. Auch k = 0 enthält die Lücken.
Der Vergleich mit ganz ohne Lücken steht separat in `C.means` unter `plain` und `native/gap`.
Dokumente mit zu wenig Material entfallen für alle k. Im Audit der 200 Dokumente bleiben
185 bei Pythia und 186 bei Llama, davon jeweils 90 ungerade.

```text
S(k) = Summe von p + z für die Ziel-IDs 512 bis 639 unter der Vorgeschichte mit k Schnitten
m(k) = Mittel über Dokumente von (S(k) − S(0)) / k,  k = 1, 2, 4, 8, 16
```

Die Vorhersage für 512 kommt aus der unmittelbar vorhergehenden Zeile. Für die
Zustandsabstände zu k = 0 und die dichten Feuerraten werden dagegen die 128 gelesenen
Zeilen 512 bis 639 gemittelt. Durch Subtraktion fällt die schon vor dem Eingriff vorhandene
Masse heraus. Die Division bezieht den Überschuss auf einen eingefügten Schnitt.
m kann negativ sein. Ein Wert von eins bedeutet eine zusätzliche Einheit erwarteter
Startmasse pro Eingriff **auf der kanonischen Fortsetzung**. Kein späterer Schritt darf
hier seinem eigenen Favoriten folgen. Weder Aussterben noch Wachstum beim freien Erzeugen
folgt daraus. Zudem ändern sich mit k auch die Abstände der zusätzlichen Schnitte zum
Messfenster. Eine Krümmung kann allein durch diese Abstände entstehen.

Zur Gegenprobe verketten wir die Bytes einschließlich des unveränderten Fensterrests und
zerlegen neu. Ein erneuter Schnitt bei 640 würde einen künstlichen Rand einführen. Im
Audit sind alle möglichen Schnitte der ausgewählten B-Wörter bytegleich und eine konkrete
Variante je Wort sowie jede C-Dosis wird neu zerlegt. Der native Lauf prüft für jeden
gewählten Stapel die Bytes. Die Rückzerlegung hängt allein von diesen Bytes ab.
Der GPU-Lauf prüft die gewählten Varianten einschließlich der Tauschwörter mit dem lokalen
Tokenizer. Bis 640 müssen die IDs exakt den Ausgangs-IDs entsprechen. Bei erneut eingesetzten
identischen Positionen und frisch aufgebautem Cache ist somit die Eingabe von k = 0 wieder da.
Der Vergleich mit einer Eichung von ΔW = B·A trägt nur bis zur Invarianz des Produkts bzw.
der Bytes. Andere IDs verändern die Netzrechnung bereits beim Vorwärtslauf. Ein
Rebalancieren mit festem Produkt soll genau diese Rechnung erhalten.

## Festlegung und Entscheidung

[Commit `f53ddd7`](../checks/gegenereignis/ledger.jsonl) enthält vor jedem Messcode die
eigenständige Kette mit V11 (Erik, durch den unveränderten Auftrag bestätigt) und V12
(Claude). Der Kopf nach V12 lautet
`21dad1e681ddbc495bf96a116301dd0f14d7eb9aeb689d6c555e4fc869fb5e02`.
V9 und V10 bleiben außerhalb dieser Kette.

| Größe | V11 | V12 |
|---|---|---|
| A, Anteil da in der Zone / Anteil da in der Zufallsstichprobe | ≤ 0,50 | ≥ 0,90 |
| B, Communities, φ früh und spät | beide > 0,5 | früh > 0,5 und spät < 0,5 |
| B, φ der dichten Neuronen je Seite und Seed | > 0,5 | > 0,5 |
| B, innere Spaltung, Query-Rate je Seed | < 0 | ≤ −1,10 / −1,25 / −1,25 Prozentpunkte |
| C, je Modell und Stand | m(1) ≥ 1 | m(1) < 1, alle vier Zuwächse positiv und m(16) ≥ 1 |

Bei B und C sind die geraden Dokumentindizes Pilot, nur die ungeraden zählen für die
Entscheidung. Je Auswertung ziehen wir mit Zurücklegen 2 000 Mal ganze geeignete Dokumente,
Zufallsstart 11212. Alle Zellen, Schichten und Dosen eines Dokuments bleiben zusammen.
Bei A gehen Beobachtung und 20 Nullzählungen gemeinsam in die Ziehung. Für jede Ziehung
werden die Gruppen neu gegen das Maximum geprüft. Zufallspositionen und Nullmatrizen
werden festgehalten. Das Intervall ist damit bedingt auf diese Ziehungen. Bei B bilden
wir den Quotienten je Ziehung erneut aus den Summen. Die punktweisen 2,5- und 97,5-Perzentile
liefern das 95-%-Intervall. Eine Ungleichung ist bestätigt, wenn das ganze Intervall
sie erfüllt, widerlegt, wenn es ganz im Gegenbereich liegt, sonst offen. Ein fehlender
Wert oder undefinierter Quotient lässt die Teilfrage offen. Eine Konjunktion verlangt alle
Teilbedingungen, eine Widerlegung genügt gegen sie. Die Intervalle sind nicht simultan.
Für native Zustände ist B rein beschreibend. A, die Community- und die A2-Aussagen bleiben
bis zum GPU-Lauf offen.

## Was die Originalarbeiten belegen

**Was zählt als Phantom?** [Ayoobi, Armstrong und Mukherjee (2026), §§ 3, 4.2–4.3 und Abb. 3](https://arxiv.org/pdf/2601.14658v1)
vergleichen markierte Wörter einer Eingabe mit der erzeugten Antwort auf einen Ersetzungsauftrag.
„Different“ heißt, dass trotz anderer IDs dasselbe Wort erscheint. Beim Wechsel von „ February“ zu
„February“ berufen sie sich ausdrücklich auf die Normalisierung von Leerraum. Sie zählen sogar den
Wechsel von Leerzeichen zu Zeilenumbruch dazu. Bei Gemma3-4B entfallen in ihrer Abbildung
7 430 von 10 286 Fällen dieser Klasse auf den Übergang 1→1, also 72,2 %. Die Abbildung zählt
Stücke. Welcher Anteil davon genau auf Leerzeichenzwillinge entfällt, bleibt offen.
Bei uns ändert der bloße Tausch des Zwillings die Bytes. Deshalb steht z getrennt von p.
Die Abspaltung „ Guy“ → „ “ + „Guy“ erhält dagegen jedes Byte.

**Was ist an B und C bereits untersucht?** [Jain, Day und Can (2026), § 3.1, Abb. 1, Anhang D.1](https://arxiv.org/pdf/2606.15521v1)
messen bei OLMo-2-7B über das Training die Norm der mittleren Verschiebung und die Streuung
des Zustands am letzten Prompt-Token je Schicht. Sie vergleichen mit Tippfehlern, erzeugen
Lösungen und messen auch das Surprisal einer kanonischen Passage nach einer anders zerlegten
Kopie. [Wolf, Kudriashov und Vaintrob (2026), §§ 3.3, 9, Abb. 5C, Tabellen 7–8](https://arxiv.org/pdf/2611.39274v1)
messen relative Abstände im Residualstrom am Promptende und lesen mit linearen Klassifikatoren
Thema und Ablehnung aus. Schon dort gibt es **Stapel**. In 50 zufälligen Folgen von je 20
Spaltungen pro Satz steigt der zusätzliche Verlust je Spaltung in neun Sätzen, fällt in vier und
zeigt in drei keinen klaren Trend. Sie messen außerdem, wie oft das Modell nach Training mit
stochastisch zerlegten Zielsequenzen selbst nichtkanonisch ausgibt. In beiden Arbeiten finde ich
keine Auswertung einzelner Attention-Heads oder fester Neuronengruppen und keine bedingte
Nachkommenzahl für eingegebene Phantome. Auch unser C beobachtet keine frei laufende Kette.

**Woher kommen die Tiefen?** [Kaplan u. a. (ICLR 2025), § 4.1 und Anhang C, Abb. 10 links](https://arxiv.org/pdf/2410.05864v4)
teilen Wörter aus je einem Token künstlich in zwei bis fünf Stücke und suchen am letzten Stück das ursprüngliche
Wort im Raum der Eingabe-Embeddings. Der Text nennt für Llama2-7B hohe Trefferquoten ab Schicht
8 und über 80 % bei 15. Die Kurve für Llama3-8B hat ihren höchsten Punkt schon ungefähr bei
Schicht 5. Das liefert weder diese beiden Schwellen für Llama-3.1-8B noch eine Schwelle für
Community-Aktivität. Ein Wort kann erkennbar bleiben, obwohl der Zustand sich stark verschiebt.

**Was ahmen Basismodelle nach?** [Zheng u. a. (2025), §§ 4.1–4.3, Abb. 3, Tabelle 4](https://arxiv.org/pdf/2506.19004v2)
beobachten bei zeichenweise zerlegten Prompts für OLMo 2 und Llama 3.1 oft Buchstabenfehler
und Wiederholungen im erzeugten Text. Llama-3.1-8B Base gibt 90,8 % der Wörter richtig wieder,
unterscheidet aber eine echte Falschschreibung von korrekter Schreibung mit ungewohnter Zerlegung
nur zu 48,2 % richtig. Die Autoren vermuten, dass das Modell vermeintliche Schreibfehler fortsetzt.
Eine Nachahmung der **IDs bei gleichen Bytes** oder ein Anstieg von m folgt daraus nicht.

**Wie groß ist der Effekt beim Lernen?** [Dong und Qin (2026), Gl. 1–2, §§ 3.5, 5, 8](https://arxiv.org/pdf/2611.27083v1)
verwenden für zwei Parameterupdates die Distanz
`d(u,v) = 2‖u−v‖₂ / (‖u‖₂ + ‖v‖₂)`. Unter LoRA betrachten sie die Änderungen der Faktoren.
R teilt die mittlere Distanz zur anderen Zerlegung desselben Batches durch die mittlere Distanz
zu einem anderen Batch. Auch φ teilt erst nach dem Mitteln. Der Maßstab in B ist ein einziger
Wortwechsel, gemessen an Zuständen bzw. Aktivitätsmustern. R und φ haben daher verschiedene
Skalen. Bei Qwen2.5-0.5B und Addition steigt das Maß für die gemeinsame Richtung unter LoRA von
0,026 auf 0,145, wenn der Anteil gespaltener Tokens von 3 auf 33 % steigt. Die positiven Kreuzterme verstärken
die Summe **am selben Checkpoint**. Ob die Richtung über aufeinanderfolgende Trainingsschritte
erhalten bleibt, wurde nicht gemessen. Beim erneuten Zerlegen frei erzeugter Antworten weichen
je nach Versuch bis zu 5,2 % der Antworten und höchstens 0,08 % der Tokens ab.
201 von 274 betroffenen Abschnitten werden dabei zusammengefügt, nur acht gespalten.

**Ist p mit der Lücke von 0,5 % vergleichbar?** [Chirkova u. a. (2023), § 3, Tabelle 1](https://arxiv.org/pdf/2306.17757v1)
schätzen für GPT-2 und BLOOM den relativen Gewinn in Bits pro Zeichen durch Summieren über
Zerlegungen ganzer Zeichenketten. Er liegt meist unter 0,5 %, in einzelnen Domänen über 1 %.
p zählt schon den möglichen ersten Schritt. Der nächste Schritt kann den Text verfehlen.
Die 0,5 % sind also kein Grenzwert für p.

**Reicht A als Gegenereignis?** [Kamitani und Shirakawa (2026), § 7, „Direction 2“](https://arxiv.org/pdf/2607.25991v1)
verlangen, die ganze Auswertung samt Auswahl und Datenteilung bei abwesendem Ziel durchzuführen
und dabei andere Ursachen des Signals zu erhalten. A erfüllt das nur näherungsweise.
Die Schranke für p + z wählt Positionen nach Modellvorhersagen aus. Sie entfernt weder die
Möglichkeit einer anderen Zerlegung noch deren möglichen Einfluss im Training.
Gleich viele Zufallspositionen gleichen die Stichprobengröße aus, lassen aber z. B. andere
Wortgrenzen und Vorhersagesicherheiten zu. Curveball prüft gemeinsame Aktivität bei festen
Randhäufigkeiten. Auch wenn die Communities bei kleiner Phantommasse bestehen blieben,
spräche das nur gegen die Notwendigkeit **hoher aktueller**
Phantommasse.

## Strengeres Gegenereignis mit Bytes, nur als Entwurf

[**EvaByte/EvaByte**](https://huggingface.co/EvaByte/EvaByte/tree/1c6283b2c439b731897e4202af789da99ba9ace2)
ist ein öffentliches kausales Basismodell mit 6,5 Milliarden Parametern. Laut Modellkarte wurde
es auf 1,5 Billionen Bytes trainiert. Für gewöhnlichen Text ist jedes UTF-8-Byte b genau die
ID b + 64. BOS steht einmal fest davor, Steuer-IDs bleiben aus dem Textalphabet ausgeschlossen.
Damit ist die Darstellung eindeutig, auch wenn mehrere Bytes gleichzeitig vorhergesagt werden.
Die Aussage gilt für Bytes vor jeder Normalisierung. EvaBytes Decoder verwirft ungültige
UTF-8-Folgen (`tokenization_evabyte.py`, `errors="ignore"`). Wer nur decodierte Zeichen vergleicht
oder Sondertokens entfernt, kann daher verschiedene ID-Folgen für gleich halten.
[Google ByT5-small](https://huggingface.co/google/byt5-small/tree/68377bdc18a2ffec8a0533fef03b1c513a4dd49d)
verwendet ebenfalls Bytes, hat aber einen bidirektionalen Encoder und wurde zum Füllen von
Lücken vortrainiert. EvaByte kommt der kausalen Aufgabe näher.

**Versuchsannahmen.** Bei EvaByte einen vorab fixierten Block in vergleichbarer relativer Tiefe
wählen, etwa Block 13 von 32 ab null. Gemäß `config.json`, `modeling_evabyte.py` und `eva.py`
der verlinkten Revision greifen `model.layers[13].self_attn.q_proj` und `k_proj` vor der
Rotation auf denselben Eingang zu. Das Modell einfrieren und dort wie im Hauptraster
(`configs/pythia410m_core.yaml`) A1 und A2 je Seed neu trainieren. Pro Kopf und Seite wären das
2 × 128 ReLU-Neuronen. Für A1 gilt der Deckel von 7 %, für A2 das gleiche mittlere Budget.
In unabhängigen Dokumenten Dichte ab 20 % Feuerrate, Kreditanteil und Schaden beim Entfernen
des dichten Blocks prüfen. Zusätzlich nach erstem Byte und UTF-8-Fortsetzungsbyte aufteilen.
Zunächst kurze Sequenzen innerhalb des lokalen Fensters von 2 048 Bytes verwenden und die
rekonstruierten Attention-Werte am Original prüfen. Ein positiver Befund wäre ein Gegenbeispiel
zur Notwendigkeit mehrdeutiger Zerlegungen für Dauerfeuer. Ein negativer Befund ließe Unterschiede
in Architektur, Daten und Modellgröße offen.

**Kostenannahme für eine A100.** 100 Millionen Bytes pro Arm und Seed, zwei Arme und drei Seeds
ergeben bei separat berechnetem Vorlauf 600 Millionen verarbeitete Bytes. Bei angenommenen
5 000 bis 15 000 Bytes/s einschließlich Anpassung ergeben sich rund 11 bis 33 GPU-Stunden
zuzüglich Pilot und Auswertung. Das ist ein kleineres Textbudget als 100 Millionen Pythia-Tokens.
Für gleich viel Text skaliert die Rechnung mit den tatsächlichen Bytes pro Token.
Die vollständigen bfloat16-Gewichte belegen rund 13 GB, zusätzlich brauchen die Adapter,
der Optimierer und die Aktivierungen Platz. Durchsatz und passende Batchgröße müssten erst
in einem kurzen Pilotlauf gemessen werden.

## Wann den Tokenizer prüfen?

Nur wenn B für die Communities V11 stützt, kämen die tatsächlich geprüften Einträge infrage.
Bei der Abspaltung sind das die ID mit vorangestelltem Leerzeichen, das einzelne Leerzeichen
und die Wort-ID ohne Leerzeichen. Bei der Wortspaltung sind es die ganze ID und beide Teile
an der gewählten Grenze. Dazu gehören die entsprechenden Tauschwortfälle. Erst eine unabhängige
Prüfung pro Eintrag könnte zeigen, welche dieser Alternativen das Modell wirklich ausgibt und
wo eine Änderung hilft. Der gepoolte Wert φ identifiziert keine fehlerhafte Vokabel. Die
doppelten Pythia-Leerzeichen allein begründen keine Änderung an Llama. Falls V12 hält, genügt
für die Rückgabe kanonischer IDs, nach jeder Runde den vollständigen Text wieder zu zerlegen
und den KV-Cache ab der ersten Abweichung neu aufzubauen. Schon geänderte Bytes bleiben geändert.
