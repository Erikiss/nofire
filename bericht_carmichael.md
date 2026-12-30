# Pseudo-Dauerfeuer in den MLPs von Pythia

**Beide Vorhersagen sind widerlegt.** Die Verteilung der schichtbereinigten Auslöschung
lässt sich in beiden Modellen mit zwei Gaußkomponenten wesentlich besser beschreiben als
mit einer. Die Komponenten unterscheiden sich vor allem in der Breite. Welche von ihnen
„hoch-K“ heißt, wechselt zwischen den Modellen.

| [Vorhersage](ledger.md) | Urteil | Ausschlaggebender Befund |
|---|---|---|
| **V18 · Erik** | **widerlegt** | In 70M schlägt **niedrig-K** alle 20 Kontrollen beim Kopieren. In 160M schlägt **hoch-K** nur 6 von 20. Damit scheitert in jedem Modell eine notwendige Bedingung. |
| **V19 · Claude** | **widerlegt** | ΔBIC beträgt +2 707,0 und +2 601,9. Gefordert waren höchstens 10 in beiden Modellen. Die beiden Medianbedingungen treffen jeweils zu. Der Vergleich von ganz D mit 20 exakt passenden Gruppen ist in beiden Modellen nicht entscheidbar. |

Der deutlichste aufgabenspezifische Befund kommt von **643 niedrig-K-Neuronen in 70M**.
Ersetzt man ihre Ausgaben durch ihren jeweiligen Mittelwert, steigt der Kopierverlust
um 4,475 Nat pro Token. Selbst der größte Anstieg unter den Kontrollen beträgt nur
1,836 Nat. Auf natürlichem Text dagegen schadet jede der 20 Kontrollen stärker als
dieser Eingriff. Die Annahme, nur hoch-K trage zum Kopieren bei, passt dazu nicht.

## Messgrundlage

Die [Vorhersagen](ledger.md) sind im ersten Commit `e4358f637de572369a52b0fcc3135926469a9f74` nach
`0628c8f` eingefroren. Die Auswertung verwendet die finalen Gewichte von
[70M-deduped](https://huggingface.co/EleutherAI/pythia-70m-deduped/tree/e93a9faa9c77e5d09219f6c868bfc7a1bd65593c)
und [160M-deduped](https://huggingface.co/EleutherAI/pythia-160m-deduped/tree/582159a2dfe3e712a8d47ae83dec95ae3bde8e7e)
in FP32. Der frühere CPU-Lauf verwendete die Standardmodelle
([laesion_scaling.py, Z. 25–27 und 68](dauerfeuer/laesion_scaling.py#L25)). Sie dienen hier nur zur Wiederherstellung der ursprünglichen Phantom-Schnitte.

**Was als Dauerfeuer zählt.** Der Gegenereignis-Lauf liest positive Aktivierungen der gelernten
A2-Q/K-Neuronen in 410M und übernimmt deren Masken
([gegenereignis_dense.py, Z. 42–46 und 84](dauerfeuer/gegenereignis_dense.py#L42)).
Die Maske verlangt im ersten Fenster eine Feuerrate **≥ 20 %**
([entropie.py, Z. 111](dauerfeuer/entropie.py#L111), [pythia410m_core.yaml, Z. 164–165](configs/pythia410m_core.yaml#L164)).
Für die nativen MLP-Neuronen aller Schichten übernehmen wir die Regel. GELU ist genau bei positiven
Eingaben positiv. Damit ist die Schwelle pro Token θ = 0. Feuern bedeutet `pre > 0`,
Ausfall `pre < 0`. Ein exakter Nullwert zählt für keines der beiden Ereignisse.
Diese Definition erlaubt viele Ausfälle schon auf natürlichem Text.

**Stichprobe.** Wie im [CPU-Lauf, Z. 41, 64–65 und 82](dauerfeuer/gegenereignis_cpu.py#L41)
verwenden wir die Dokumente 0–63 aus dem Testsplit von `monology/pile-uncopyrighted`, je
1 024 Tokens ab Offset 0 ohne BOS. Alle 65 536 Positionen gehen gleich gewichtet ein, einschließlich
der früheren geraden Pilotdokumente. Die Dokumente folgen deterministisch der Dateireihenfolge,
ohne Zufallsseed. Der [SHA-256-Abgleich, Z. 14–26](dauerfeuer/gegenereignis_tokens.py#L14)
prüft das gesamte 200-Dokumente-Fenster vor der Auswahl. CE verwendet ausschließlich Dokumente 64–67.

**Zerlegung.** In Block L greift das parallele MLP vor der Attention-Addition auf den Residualstrom
zu. Ein Beitrag stammt vom Embedding, weitere von jedem früheren Attention-Kopf und jedem
früheren MLP. Der Output-Bias einer Attention-Projektion wird gleichmäßig auf ihre Köpfe verteilt.
Er unterliegt wie der MLP-Output-Bias der tokenabhängigen LN-Skalierung. Mit dem am echten
Eingang bestimmten σ einschließlich ε gilt
`a_c = (w ⊙ γ)ᵀ center(x_c) / σ` und `b = b_MLP,in + wᵀ β`.
Für K summieren wir die Kovarianzmatrizen der jeweils durch σ geteilten Einzelbeiträge
und projizieren auf die zentrierten Gewichtszeilen. Das ergibt die Summe ihrer Varianzen
ohne Kreuzterme. Die Rekonstruktion summiert die Quellen erneut und vergleicht das Ergebnis
mit der direkt gemessenen Pre-Aktivierung. Ein [unabhängiger Test](tests/test_carmichael.py)
berechnet zum Vergleich jede Komponente explizit in einem kleinen GPT-NeoX.

Über die Referenztokens berechnen wir K = Σ Var(a_c) / Var(pre), M = Mittel(pre − θ) / SD(pre)
und F = |b + Σ Mittel(a_c)| / Mittel(|pre|) mit Populationsmomenten. Bei erfolgreicher Rekonstruktion
entspricht F dem Betrag des Mittelwerts von pre geteilt durch den Mittelwert des Betrags.
Auch konstant negative Werte können F nahe 1 ergeben. F allein identifiziert keine Bias-Quelle.

## A · Was die zwei Gaußkomponenten trennen

Für jedes Neuron berechnen wir ln(K / K₀). K₀ ist der Median von K über alle Neuronen
außerhalb D in derselben Schicht. Für diese Größe vergleicht ΔBIC = BIC₁ − BIC₂
ein Gaußmodell mit einer Mischung aus zwei Gaußkomponenten. Die folgenden Quantile,
der Fit und Hartigans Dip-Test beziehen sich auf D. Als Vergleich für M dienen alle Neuronen
außerhalb D im jeweiligen Modell.

| Modell | D / gesamt | BIC₁ | BIC₂ | ΔBIC | Dip | p | Median log(K / Schichtmedian) | Median M in D | Median M außerhalb |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 70M | 5155 / 12288 | −2638,3 | −5345,4 | 2707,0 | 0,00476 | 0,6766 | 0,0000 | −0,499 | −1,101 |
| 160M | 14752 / 36864 | −3442,3 | −6044,2 | 2601,9 | 0,00136 | 1,0000 | 0,0000 | −0,577 | −1,164 |

| Modell | 5 % | 25 % | 50 % | 75 % | 95 % | ΔBIC ohne L0 | Dip-p ohne L0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 70M | −0,3066 | −0,0790 | 0,0000 | 0,1136 | 0,2934 | 316,6 | 0,8659 |
| 160M | −0,3504 | −0,1095 | 0,0000 | 0,1118 | 0,3018 | 1947,8 | 1,0000 |

**In beiden Modellen entscheidet das GMM.** ΔBIC liegt jeweils über 10, daher gibt es keinen
Median-Split. Jedes Neuron erhält die Komponente mit der höheren posterioren Wahrscheinlichkeit.
„Hoch“ bezeichnet die Komponente mit dem höheren geschätzten Mittelwert des Log-Verhältnisses.
Die Tabelle zeigt Mischgewicht, Mittelwert μ und Standardabweichung σ der Komponenten sowie
die empirischen Mediane der zugeordneten Neuronen.

| Modell und Gruppe | n | Gewicht | μ | σ | Median K | Median M | Median F | Median Feuerrate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 70M niedrig | 643 | 0,120 | −0,000022 | 0,00111 | 1,000 | −0,497 | 0,641 | 25,39 % |
| 70M hoch | 4512 | 0,880 | 0,012690 | 0,19930 | 1,452 | −0,500 | 0,585 | 31,15 % |
| 160M niedrig | 13801 | 0,941 | −0,004047 | 0,22180 | 1,923 | −0,586 | 0,652 | 28,53 % |
| 160M hoch | 951 | 0,059 | 0,000024 | 0,00131 | 1,000 | −0,488 | 0,588 | 25,72 % |

**Warum BIC und Dip hier verschiedene Fragen beantworten.** In Schicht 0 ist das Embedding
die einzige Quelle. Also gilt K = 1 und das Log-Verhältnis ist genau 0. Damit konzentrieren
sich 594 der 643 niedrig-K-Neuronen bei 70M und 764 der 951 hoch-K-Neuronen bei 160M
allein in dieser Schicht. Der Fit legt in beiden Fällen eine sehr schmale Komponente
über die Mitte einer breiten Verteilung. Die breitere Komponente hat bei 70M einen leicht
positiven, bei 160M einen leicht negativen Mittelwert. Deshalb wechselt die Bezeichnung
der schmalen Komponente zwischen den Modellen. Bei 160M ist selbst der Median des
unstandardisierten K in der als „hoch“ bezeichneten Gruppe kleiner.

![Log-Verhältnis der Dauerfeuer-Neuronen, gewichtete Komponenten und gesamte Mischung](checks/carmichael/gmm.png)

Die Kurven zeigen die mittlere Dichte über eine Klassenbreite von 0,05. Der Fit verwendet
die einzelnen Werte, 20 K-Means-Initialisierungen und bei der Punktmasse einen zusätzlichen
Start um null. Die Varianzregularisierung beträgt 10⁻⁶. Ohne Schicht 0 bleibt der BIC-Vorteil
bestehen. In diesem Zusatzfit verschwindet die sehr schmale Komponente. Die beiden
Standardabweichungen liegen dann bei 0,317 und 0,149 für 70M sowie 0,409 und 0,159 für 160M. Keiner der Dip-Tests
liefert Evidenz für getrennte Gipfel. Wegen der Punktmasse und der Abhängigkeiten zwischen
Neuronen sind die tabellierten Dip-p-Werte als Orientierung zu lesen. Die Mischung beschreibt
die Form der Verteilung besser als eine einzelne Gaußkurve. Ein Nachweis zweier
funktionaler Typen lässt sich daraus allein nicht ableiten.

![Auslöschungsindex K und standardisierte Marge M je Neuron, nach GMM-Zuordnung](checks/carmichael/km.png)

Die Medianfeuerraten in D liegen bei 29,89 % und 28,26 %, die Maxima bei 99,43 % und 99,89 %.
Kein Neuron feuert auf der gesamten Referenzprobe. Die negativen medianen Margen sind
mit der übernommenen 20-%-Regel vereinbar.

## B · Was der gemeinsame Eingriff kostet

Die Mean-Ablation ersetzt die ausgewählten **GELU-Ausgaben** gleichzeitig durch den
jeweiligen Tokenmittelwert auf der unveränderten Referenz. Die Zero-Ablation setzt ganz
D auf null und dient nur zur Einordnung. CE und Kopierverlust sind mittlere negative
Log-Wahrscheinlichkeiten in Nat pro Zieltoken über das vollständige Ausgabevokabular.
Auf Text zählen 4 × 1 023 Vorhersagen, beim Kopieren alle 10 000 Ziele der zweiten Hälfte
von 200 Sequenzen aus zweimal denselben 50 unabhängigen Zufalls-IDs. Auch das erste
Kopierziel wird bewertet, aus der letzten Position der ersten Hälfte. Die Eingaben sind
über alle Eingriffe und Modelle identisch.

Jede Kontrollgruppe enthält pro Schicht genauso viele verschiedene Neuronen wie die
Zielgruppe. Der Pool besteht ausschließlich aus Neuronen außerhalb D. Verschiedene Ziehungen
dürfen überlappen. Δ ist der Unterschied zur Basis. „Geschlagen“ zählt streng kleinere
Kontrollverluste, sodass allein 20/20 die Vergleichsbedingung erfüllt. Die Entscheidung
erfolgt vor dem Runden.

**Grenze der Kontrollziehung.** Bei 70M überschreiten hoch-K und D in Schicht 2, 3
und 5 den Vorrat. Bei 160M betrifft das niedrig-K und D in Schicht 4 bis 7.
Zum Beispiel stehen in Schicht 5 des 160M-Modells für 1 833 niedrig-K-Neuronen nur
1 216 Kontrollen bereit. Eine mehrfach gezogene Einheit kann man nur einmal ausschalten.
Der Strich markiert fehlende oder nicht anwendbare Kontrollen.

| Gruppe | n | Text | Δ Text | max. Δ Ktrl. | geschlagen | Kopie | Δ Kopie | max. Δ Ktrl. | geschlagen |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 70M Basis | 0 | 2,3888 | – | – | – | 12,2094 | – | – | – |
| 70M niedrig | 643 | 2,6738 | +0,2850 | +0,8932 | 0/20 | 16,6841 | +4,4748 | +1,8361 | 20/20 |
| 70M hoch | 4512 | 5,7903 | +3,4015 | – | – | 17,4178 | +5,2084 | – | – |
| 70M D | 5155 | 6,4069 | +4,0181 | – | – | 19,4919 | +7,2826 | – | – |
| 70M D auf 0 | 5155 | 9,7004 | +7,3115 | – | – | 24,6169 | +12,4075 | – | – |
| 160M Basis | 0 | 1,9719 | – | – | – | 4,5387 | – | – | – |
| 160M niedrig | 13801 | 6,8133 | +4,8414 | – | – | 28,0276 | +23,4889 | – | – |
| 160M hoch | 951 | 2,2300 | +0,2581 | +0,5314 | 1/20 | 5,9800 | +1,4413 | +9,5077 | 6/20 |
| 160M D | 14752 | 7,2839 | +5,3119 | – | – | 29,8043 | +25,2656 | – | – |
| 160M D auf 0 | 14752 | 12,9892 | +11,0173 | – | – | 31,8789 | +27,3402 | – | – |

Die exakt kontrollierten Gruppen zeigen verschiedene Aufgabenprofile. In 70M liegt die
niedrig-K-Gruppe beim Kopieren über allen Kontrollen, beim Textverlust unter allen. In
160M übertrifft hoch-K beim Kopieren sechs und auf Text nur eine der Kontrollen. Die
größeren Gruppen zeigen hohe absolute Verluste. Ihre Größe und Schichtverteilung machen
einen direkten Vergleich der Rohwerte mit den kleinen Gruppen schwer interpretierbar.

### Zusatzvergleich mit verkleinerten Gruppen

Für jede nicht vollständig zuordenbare Gruppe behalten wir in jedem Block so viele
Zielneuronen wie möglich, höchstens so viele wie im Kontrollvorrat. Wir ziehen einmal
eine feste Teilmenge der Zielgruppe und für diese 20 passende Kontrollgruppen. In
ausgeschöpften Blöcken enthält jede Ziehung alle verfügbaren Kontrollen. Die
Gesamtgruppen sind jeweils verschieden. Diese Vergleiche gehen in kein Urteil ein.

| Gruppe | n | Text | Δ Text | max. Δ Ktrl. | geschlagen | Kopie | Δ Kopie | max. Δ Ktrl. | geschlagen |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 70M hoch | 4192 | 5,2415 | +2,8527 | +1,5899 | 20/20 | 17,0570 | +4,8476 | −2,4267 | 20/20 |
| 70M D | 4795 | 5,9381 | +3,5493 | +2,4167 | 20/20 | 18,9401 | +6,7307 | −0,3827 | 20/20 |
| 160M niedrig | 12680 | 6,1453 | +4,1733 | +2,5300 | 20/20 | 27,6842 | +23,1455 | +18,6465 | 20/20 |
| 160M D | 13534 | 6,5943 | +4,6224 | +4,0212 | 20/20 | 29,3133 | +24,7746 | +20,8174 | 20/20 |

Alle vier Teilmengen erhöhen beide Verluste stärker als jede ihrer 20 Kontrollen.
Bei 70M **verbessert** jede dieser großen Kontrollablationen sogar den Kopierverlust,
wie die negativen Maxima zeigen. Diese Befunde gelten für die jeweils gezogene
Teilmenge. Der Kontrollvergleich für die vollständigen Gruppen bleibt offen.

![Verluständerungen nach Mean-Ablation mit allen einzelnen Kontrollgruppen](checks/carmichael/ablation.png)

## C · Ausfälle auf ungewohnten Eingaben

Pro Neuron zählen wir den Anteil der Positionen mit pre < 0. Die Tabelle zeigt den
Gruppenmittelwert in Prozent und das 95-%-Perzentilintervall aus 1 000 Bootstrap-Ziehungen
über Neuronen mit Zurücklegen. Die gezogenen Indizes sind innerhalb einer Gruppe für alle
Bedingungen gleich. Die Intervalle erfassen keine Unsicherheit über neue Texte oder Modelle.

„Zufall“ ist die erste Hälfte der Zufallssequenzen aus B. Wegen der kausalen Maske kann
sie die Wiederholung noch nicht sehen. „Zweite Kopie“ umfasst die 50 tatsächlich wiederholten
Eingaben. Bei den Phantom-Paaren wird wie in Gegenereignis am Wortende und an den 16
Folgepositionen verglichen. Der ursprüngliche RoPE-Ausgleich bleibt erhalten. Beide Varianten
liefern identische Bytes bei verschiedenen IDs. Von den 590 Paaren aus 62 Dokumenten
entfallen 244 auf abgetrennte Leerzeichen, 245 auf Schnitte im Wort und 101 auf Umschnitte.
Es gibt keine semantischen Ersatzwörter in dieser Auswertung. Die ursprünglichen Modelle
wählen an 38 Stellen unterschiedliche Schnitte. Die Auswahl verwendet Seed 11212 plus
Dokumentindex. Die kanonischen Konten aller 64 Dokumente stimmen je Modell mit dem
[Gegenereignis-Archiv](checks/gegenereignis) bitgenau überein.

| Modell · Eingabe | Positionen | niedrig-K | hoch-K |
| --- | ---: | ---: | ---: |
| 70M · Referenz | 65536 | 73,32 [72,88 – 73,72] | 64,08 [63,68 – 64,51] |
| 70M · Zufall | 10000 | 59,36 [58,74 – 59,98] | 60,97 [60,32 – 61,60] |
| 70M · zweite Kopie | 10000 | 59,34 [58,70 – 59,98] | 59,37 [58,65 – 60,09] |
| 70M · Original | 10030 | 73,61 [73,18 – 74,01] | 64,02 [63,59 – 64,47] |
| 70M · Phantom | 10030 | 73,40 [72,99 – 73,80] | 64,35 [63,92 – 64,77] |
| 160M · Referenz | 65536 | 69,06 [68,89 – 69,24] | 73,08 [72,73 – 73,42] |
| 160M · Zufall | 10000 | 71,46 [71,14 – 71,77] | 60,10 [59,41 – 60,82] |
| 160M · zweite Kopie | 10000 | 65,49 [65,11 – 65,89] | 58,86 [58,05 – 59,64] |
| 160M · Original | 10030 | 68,79 [68,61 – 68,97] | 72,86 [72,49 – 73,20] |
| 160M · Phantom | 10030 | 69,03 [68,85 – 69,21] | 72,89 [72,53 – 73,22] |

**Kein gemeinsames Muster eines ersten Ausfalls.** Beide Gruppen fallen bereits auf der
Referenz häufig aus. Bei 70M sinkt die Ausfallrate auf Zufallstokens in beiden Gruppen.
Bei 160M sinkt sie für hoch-K um rund 13 Prozentpunkte und steigt für niedrig-K um
2,40 Punkte. Die zweite Kopie liegt in allen vier Fällen unter der jeweiligen Referenz.
Die Phantom-Änderungen gegenüber dem Original reichen von −0,21 bis +0,33 Prozentpunkten.
Diese Gruppenmittel schließen empfindliche Einzelneuronen nicht aus.

## Schichten und Rekonstruktionsprüfung

Die Prüfung gilt für alle Neuronen, auch die Kontrollen. Pro Block ist der Median von
`|pre − (b + Σ a)| / |pre|` über alle Neuron-Token-Paare angegeben. Selbst der größte
Schichtmedian ist kleiner als 3,15 × 10⁻⁷ und liegt unter der Abbruchgrenze 10⁻³.
Das gilt damit auch für den gepoolten Median. Blockindizes beginnen bei 0.

| Modell · Schicht | Kontrollen | niedrig | hoch | D | K-Median außerhalb | Median rel. Fehler |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 70M · 0 | 1454 | 594 | 0 | 594 | 1,000 | 2,383 × 10⁻⁷ |
| 70M · 1 | 1702 | 4 | 342 | 346 | 1,139 | 2,084 × 10⁻⁷ |
| 70M · 2 | 1009 | 13 | 1026 | 1039 | 1,105 | 2,464 × 10⁻⁷ |
| 70M · 3 | 935 | 18 | 1095 | 1113 | 1,356 | 2,747 × 10⁻⁷ |
| 70M · 4 | 1085 | 5 | 958 | 963 | 1,683 | 2,685 × 10⁻⁷ |
| 70M · 5 | 948 | 9 | 1091 | 1100 | 1,860 | 2,606 × 10⁻⁷ |
| 160M · 0 | 2308 | 0 | 764 | 764 | 1,000 | 2,348 × 10⁻⁷ |
| 160M · 1 | 2980 | 91 | 1 | 92 | 1,038 | 1,859 × 10⁻⁷ |
| 160M · 2 | 2390 | 668 | 14 | 682 | 1,085 | 2,186 × 10⁻⁷ |
| 160M · 3 | 1611 | 1449 | 12 | 1461 | 1,106 | 2,509 × 10⁻⁷ |
| 160M · 4 | 1452 | 1595 | 25 | 1620 | 1,378 | 2,466 × 10⁻⁷ |
| 160M · 5 | 1216 | 1833 | 23 | 1856 | 1,622 | 2,510 × 10⁻⁷ |
| 160M · 6 | 1449 | 1599 | 24 | 1623 | 2,166 | 2,720 × 10⁻⁷ |
| 160M · 7 | 1418 | 1629 | 25 | 1654 | 2,293 | 2,876 × 10⁻⁷ |
| 160M · 8 | 1769 | 1283 | 20 | 1303 | 2,535 | 2,994 × 10⁻⁷ |
| 160M · 9 | 1787 | 1264 | 21 | 1285 | 2,388 | 3,145 × 10⁻⁷ |
| 160M · 10 | 2004 | 1058 | 10 | 1068 | 2,315 | 2,786 × 10⁻⁷ |
| 160M · 11 | 1728 | 1332 | 12 | 1344 | 2,294 | 2,612 × 10⁻⁷ |

## Laufzeiten und Reproduktion

Die Zeiten sind verstrichene Sekunden auf einer AMD-EPYC-9V74-CPU mit einem Limit von
vier CPU-Kernen und 16 GiB RAM. Die Prozesse überlappten sich. Daher lassen sich die
Zeiten nicht zu einer Gesamtlaufzeit addieren. Die Referenz schließt das Laden der Gewichte
und die Rekonstruktion ein. Die beiden Referenzmessungen nutzten vier Torch-Threads,
die Eingriffe und Test C einen bei 70M und drei bei 160M.

| Modell | Referenz | Fit | B | C | Zusatz |
| --- | ---: | ---: | ---: | ---: | ---: |
| 70M | 162,0 | 13,6 | 1374,8 | 143,9 | 2040,0 |
| 160M | 711,4 | 13,9 | 2304,0 | 321,9 | 2826,9 |

Die Rekonstruktion der ursprünglichen Phantom-Schnitte benötigte zusätzlich 122,0 bzw.
326,8 Sekunden mit einem Thread. Downloads sind ausgenommen. Auf den optionalen Test D
haben wir angesichts der CPU-Laufzeit verzichtet. Die Ergebnisse betreffen nur die
finalen Gewichte und erlauben keine Aussage über die Entstehung während des Trainings.

Als Zufallsseed für den Fit, die Aufgaben, die Kontrollziehung und den Bootstrap dient
jeweils 1819 mit getrennten Generatoren. Die ergänzenden Teilmengen verwenden 1820.
Die Zufallstokens sind gleichverteilt über die Tokenizer-IDs 2 bis 50 276 inklusive.
Damit sind EOT, Padding und unbenutzte Ausgabeklassen als Eingaben ausgeschlossen.

- [70M · Einzelverluste und Fit](checks/carmichael/70m.json) · [Neuronen und Masken](checks/carmichael/70m.npz) · [Schnittindizes](checks/carmichael/70m_cuts.json)
- [160M · Einzelverluste und Fit](checks/carmichael/160m.json) · [Neuronen und Masken](checks/carmichael/160m.npz) · [Schnittindizes](checks/carmichael/160m_cuts.json)

Die NPZ-Arrays sind nach Block und MLP-Index geordnet, jeweils ab null.
`group` codiert Kontrollen, niedrig-K und hoch-K als −1, 0 und 1. `activation` enthält die
GELU-Mittelwerte, `below` die Ausfallrate im Referenzfenster. Kontrollmasken haben eine
zusätzliche erste Achse in der Reihenfolge der 20 Verluste. Die JSON-Paare enthalten
zuerst Text-, dann Kopierverlust. Die Zusatzvergleiche stehen separat unter `supplement`.
Die JSON-Dateien dokumentieren auch Gewichts- und Konfigurationshashes.
Der Eintrag `threads` bezieht sich auf die Eingriffe und Test C.

Vom Repository-Stamm aus lassen sich die Abbildungen aus dem Archiv erzeugen und die
Messungen in einem separaten Verzeichnis wiederholen. Der Messlauf lädt fehlende Daten und
Modelle von Hugging Face. Für die Originalauswertung wurden Python 3.12, PyTorch 2.8.0+cpu,
Transformers 4.57.6, NumPy 2.3.5, scikit-learn 1.8.0 und diptest 0.12.0 verwendet.

```bash
python -m pip install -e '.[dev]' 'transformers==4.57.6'
python -m pytest tests/test_carmichael.py
python -m dauerfeuer.carmichael --plots
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python -m dauerfeuer.carmichael --out out/carmichael
python -m dauerfeuer.carmichael --out out/carmichael --plots
```

Die archivierten Schnittindizes genügen zur Wiederholung. Wer auch die ursprünglichen
BF16-Schnitte aus den Standardmodellen prüfen möchte, kann zusätzlich
`OMP_NUM_THREADS=1 python -m dauerfeuer.carmichael_data --verify-cuts` ausführen.
Der bitgenaue Abgleich setzt kompatible BF16-Kernel voraus.
