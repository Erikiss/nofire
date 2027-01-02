# Punkt und Zug im Braille-Modell

Explorativ. Das Studienurteil bleibt „nicht entscheidbar“.

**V38 – verfehlt.** Die höchste Trefferquote bis β = 10 beträgt mit weichem Zug 13,33 % bei β = 10, beim Scheincode 2,22 % bei β = 1. Beim echten Code erfüllt keine Stufe beide Bedingungen (50 % Treffer und höchstens ein Prozentpunkt Verlust je Modus), beim Scheincode keine.

**V39 – verfehlt.** Die Lookup-Korrelation relativ zu Backprop beträgt bei Variante b 1,000000. Bei a mit K = 12 beträgt sie 0,999992 (volle Vorgabe) und 0,999992 (kleiner Stups). Gefordert waren mindestens 0,9 für b und höchstens zwei Drittel für a.

Beide harten Kegel bestehen die 90-%-Kontrolle mit 100,00 % und 100,00 %. Der Anfangskosinus von b beträgt 0,99999989 [0,99999988 bis 0,99999990].

![Trefferquote, Eingriff und Gradienten](teil1.png)

Mittel und 95-%-Perzentilintervalle aus 100000 gepaarten Ziehungen der fünf Seeds. Die Intervalle beschreiben die Streuung dieser Seeds. Die Wörter und Positionen bilden keine zusätzlichen unabhängigen Wiederholungen.

## Zurückgehaltene Paare

Das R² der Zellzentroide beträgt bei β = 0 -0,176 und bei β = 10 0,874. Auf unbekannten Paaren entfallen bei β = 10 36,67 % der Ausgaben auf Symbole außerhalb der 64 Zellen. Diese zählen als Fehltreffer, bei der Punktdistanz als leere Zelle. Die Distanz hängt daher auch von der Ausgabetreue ab.

Δ ist die gepaarte Differenz zum weichen Arm bei β = 0. R umfasst alle sechs Punkte. Alle Genauigkeiten in den Tabellen sind Anteile.

| Arm | Treffer | Δ Treffer | Falsche Punkte | Keine Zelle |
|---|---:|---:|---:|---:|
| weich 0 | 0,0111 [0,0000 bis 0,0333] | 0,0000 [0,0000 bis 0,0000] | 1,4396 [1,2222 bis 1,7076] | 0,0210 [0,0000 bis 0,0630] |
| weich 0,1 | 0,0111 [0,0000 bis 0,0333] | 0,0000 [-0,0333 bis 0,0333] | 3,1382 [2,6875 bis 3,5889] | 0,6024 [0,4382 bis 0,7667] |
| weich 0,3 | 0,0222 [0,0000 bis 0,0444] | 0,0111 [0,0000 bis 0,0333] | 2,6917 [2,2944 bis 3,2222] | 0,5111 [0,3889 bis 0,6556] |
| weich 1 | 0,0222 [0,0000 bis 0,0444] | 0,0111 [0,0000 bis 0,0333] | 2,6986 [1,9333 bis 3,3000] | 0,4938 [0,2715 bis 0,6778] |
| weich 3 | 0,0743 [0,0076 bis 0,1556] | 0,0632 [0,0076 bis 0,1444] | 2,5498 [1,6839 bis 3,3549] | 0,4361 [0,2326 bis 0,6257] |
| weich 10 | 0,1333 [0,0889 bis 0,1667] | 0,1222 [0,0889 bis 0,1556] | 2,3333 [2,0889 bis 2,6111] | 0,3667 [0,3111 bis 0,4222] |
| weich 30 | 0,3936 [0,2825 bis 0,4983] | 0,3825 [0,2778 bis 0,4872] | 1,3064 [1,0000 bis 1,6398] | 0,1778 [0,1000 bis 0,2444] |
| hart 0 | 1,0000 [1,0000 bis 1,0000] | 0,9889 [0,9667 bis 1,0000] | 0,0000 [0,0000 bis 0,0000] | 0,0000 [0,0000 bis 0,0000] |
| hart 10 | 1,0000 [1,0000 bis 1,0000] | 0,9889 [0,9667 bis 1,0000] | 0,0000 [0,0000 bis 0,0000] | 0,0000 [0,0000 bis 0,0000] |
| Schein 1 | 0,0222 [0,0000 bis 0,0444] | 0,0111 [0,0000 bis 0,0333] | 2,9203 [2,5448 bis 3,2387] | 0,5444 [0,3667 bis 0,6889] |
| Schein 10 | 0,0111 [0,0000 bis 0,0333] | 0,0000 [-0,0333 bis 0,0333] | 3,1000 [2,7889 bis 3,3111] | 0,5111 [0,4111 bis 0,6000] |

| Arm | B | K | R | R² | Lookup |
|---|---:|---:|---:|---:|---:|
| weich 0 | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | -0,1763 [-0,1895 bis -0,1637] | 0,9999 [0,9999 bis 1,0000] |
| weich 0,1 | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 0,1048 [0,0267 bis 0,2144] | 1,0000 [0,9999 bis 1,0000] |
| weich 0,3 | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 0,3823 [0,2046 bis 0,5599] | 0,9999 [0,9999 bis 1,0000] |
| weich 1 | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 0,4843 [0,3320 bis 0,6299] | 0,9999 [0,9999 bis 1,0000] |
| weich 3 | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 0,6307 [0,4854 bis 0,7811] | 1,0000 [0,9999 bis 1,0000] |
| weich 10 | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 0,8744 [0,8565 bis 0,8992] | 1,0000 [1,0000 bis 1,0000] |
| weich 30 | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 0,9527 [0,9214 bis 0,9702] | 1,0000 [0,9999 bis 1,0000] |
| hart 0 | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 0,9835 [0,9794 bis 0,9865] | 1,0000 [1,0000 bis 1,0000] |
| hart 10 | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 0,9992 [0,9988 bis 0,9995] | 1,0000 [1,0000 bis 1,0000] |
| Schein 1 | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | -0,1510 [-0,1898 bis -0,0820] | 0,9999 [0,9998 bis 0,9999] |
| Schein 10 | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | -0,1833 [-0,1949 bis -0,1729] | 0,9999 [0,9999 bis 0,9999] |

### Genauigkeit je hinzugefügtem Punkt

| Arm | R_1 | R_2 | R_3 | R_4 | R_5 | R_6 |
|---|---:|---:|---:|---:|---:|---:|
| weich 0 | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] |
| weich 0,1 | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] |
| weich 0,3 | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] |
| weich 1 | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] |
| weich 3 | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] |
| weich 10 | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] |
| weich 30 | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] |
| hart 0 | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] |
| hart 10 | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] |
| Schein 1 | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] |
| Schein 10 | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] |

### Bekannte und neue Zielzellen

Nachträglich aufgeteilt. Bei 10 der 90 Paare über die fünf Seeds war die Zielzelle im gesamten Training unbekannt (je Seed 3 / 2 / 1 / 3 / 1). Bei den übrigen Paaren kam das Ziel in anderen Aufgaben oder Paaren vor. Die Trefferquoten gewichten die Paare gleich. Die Intervalle ziehen weiterhin ganze Seeds. Diese Aufteilung geht nicht in V38 ein.

| Arm | Bekannte Zelle | Neue Zelle |
|---|---:|---:|
| weich 0 | 0,0125 [0,0000 bis 0,0390] | 0,0000 [0,0000 bis 0,0000] |
| weich 0,1 | 0,0125 [0,0000 bis 0,0366] | 0,0000 [0,0000 bis 0,0000] |
| weich 0,3 | 0,0250 [0,0000 bis 0,0513] | 0,0000 [0,0000 bis 0,0000] |
| weich 1 | 0,0250 [0,0000 bis 0,0519] | 0,0000 [0,0000 bis 0,0000] |
| weich 3 | 0,0836 [0,0086 bis 0,1728] | 0,0000 [0,0000 bis 0,0000] |
| weich 10 | 0,1500 [0,0988 bis 0,1899] | 0,0000 [0,0000 bis 0,0000] |
| weich 30 | 0,4428 [0,3049 bis 0,5769] | 0,0000 [0,0000 bis 0,0000] |
| hart 0 | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] |
| hart 10 | 1,0000 [1,0000 bis 1,0000] | 1,0000 [1,0000 bis 1,0000] |
| Schein 1 | 0,0250 [0,0000 bis 0,0526] | 0,0000 [0,0000 bis 0,0000] |
| Schein 10 | 0,0125 [0,0000 bis 0,0366] | 0,0000 [0,0000 bis 0,0000] |

## Predictive Coding

Separater B/K-Versuch mit 512 Folgen und 5 Epochen je Arm. Für diese kürzere Trainingsdauer beschreibt der Vergleich nur den frühen Lernverlauf. Der Backprop-Vergleich verwendet dieselben Wörter und dieselbe Zahl von Updates.

35 Läufe auf CPU.
Noch ausstehend sind 35 Trainingsläufe. Die Tabellen enthalten nur vollständige Fünfergruppen. Für V39 und die Gradienten aller K liegen alle Seeds vor.

| Arm | Fehlende Seeds |
|---|---|
| a, voll, K = 3 | 0, 1, 2, 3, 4 |
| a, voll, K = 6 | 0, 1, 2, 3, 4 |
| a, voll, K = 25 | 1, 2, 3, 4 |
| a, voll, K = 50 | 0, 1, 2, 3 |
| a, voll, K = 100 | 3 |
| a, Stups, K = 3 | 0, 1, 2, 3, 4 |
| a, Stups, K = 6 | 3, 4 |
| a, Stups, K = 25 | 1, 2, 3, 4 |
| a, Stups, K = 50 | 3, 4 |
| a, Stups, K = 100 | 2, 3, 4 |

| Arm | B | K | R² | Lookup | Δ Lookup zu Backprop |
|---|---:|---:|---:|---:|---:|
| Backprop | 1,000000 [1,000000 bis 1,000000] | 1,000000 [1,000000 bis 1,000000] | -0,418298 [-0,447373 bis -0,389224] | 0,999954 [0,999952 bis 0,999956] | 0,000000 [0,000000 bis 0,000000] |
| b, K = 50 | 1,000000 [1,000000 bis 1,000000] | 1,000000 [1,000000 bis 1,000000] | -0,418306 [-0,447381 bis -0,389231] | 0,999954 [0,999952 bis 0,999956] | -0,000000 [-0,000000 bis -0,000000] |
| a, voll, K = 12 | 1,000000 [1,000000 bis 1,000000] | 0,999383 [0,998150 bis 1,000000] | -0,417269 [-0,440054 bis -0,385266] | 0,999945 [0,999942 bis 0,999949] | -0,000008 [-0,000011 bis -0,000006] |
| a, Stups, K = 12 | 1,000000 [1,000000 bis 1,000000] | 0,999383 [0,998150 bis 1,000000] | -0,417272 [-0,440059 bis -0,385264] | 0,999945 [0,999942 bis 0,999949] | -0,000008 [-0,000011 bis -0,000006] |

### Gradienten auf dem Backprop-Pfad

Die ersten drei Spalten nach der Epoche zeigen den mittleren Kosinus zum Backprop-Gradienten über alle drei Parametergruppen. Die letzte Spalte zeigt die Verstärkung der zweiten Attention.

| Epoche | a voll, K = 12 | a Stups, K = 12 | b | Verstärkung |
|---:|---:|---:|---:|---:|
| 0 | 0,607125 | 0,607125 | 1,000000 | 1,500 |
| 1 | 0,614646 | 0,614647 | 1,000000 | 1,525 |
| 2 | 0,576666 | 0,576665 | 1,000000 | 1,696 |
| 3 | 0,525175 | 0,525171 | 1,000000 | 2,242 |
| 4 | 0,556124 | 0,556122 | 1,000000 | 2,594 |
| 5 | 0,552377 | 0,552376 | 1,000000 | 3,137 |

Es folgen die mittleren Kosinuswerte bei der letzten Messung. Bei einem Nullgradienten bleibt der Kosinus undefiniert. Alle Epochen, sechs Verstärkungen, Kosinuswerte und Intervalle stehen in [teil1.json](teil1.json).

| Arm | Eingang | Block 1 | Block 2 | Gesamt |
|---|---:|---:|---:|---:|
| b, K = 50 | 1,000000 [1,000000 bis 1,000000] | 1,000000 [1,000000 bis 1,000000] | 1,000000 [1,000000 bis 1,000000] | 1,000000 [1,000000 bis 1,000000] |
| a, voll, K = 3 | – | 0,639502 [0,630035 bis 0,648695] | 0,740057 [0,726398 bis 0,751772] | 0,521177 [0,513193 bis 0,529160] |
| a, voll, K = 6 | 0,741868 [0,733827 bis 0,752369] | 0,650586 [0,642771 bis 0,658607] | 0,755480 [0,743084 bis 0,766705] | 0,532434 [0,524810 bis 0,540047] |
| a, voll, K = 12 | 0,754595 [0,746730 bis 0,764297] | 0,669769 [0,663767 bis 0,676529] | 0,781261 [0,770840 bis 0,791683] | 0,552377 [0,544450 bis 0,559488] |
| a, voll, K = 25 | 0,775586 [0,767491 bis 0,784711] | 0,703263 [0,699277 bis 0,708225] | 0,819964 [0,810731 bis 0,829198] | 0,586751 [0,577950 bis 0,593641] |
| a, voll, K = 50 | 0,802476 [0,793418 bis 0,811534] | 0,748839 [0,742439 bis 0,753779] | 0,858388 [0,850325 bis 0,866451] | 0,632883 [0,624487 bis 0,639843] |
| a, voll, K = 100 | 0,833150 [0,821014 bis 0,843523] | 0,801261 [0,790256 bis 0,809546] | 0,888899 [0,881050 bis 0,896341] | 0,692764 [0,685403 bis 0,699556] |
| a, Stups, K = 3 | – | 0,639502 [0,630035 bis 0,648695] | 0,740057 [0,726398 bis 0,751772] | 0,521177 [0,513193 bis 0,529160] |
| a, Stups, K = 6 | 0,741869 [0,733828 bis 0,752370] | 0,650587 [0,642772 bis 0,658607] | 0,755479 [0,743084 bis 0,766704] | 0,532433 [0,524810 bis 0,540047] |
| a, Stups, K = 12 | 0,754599 [0,746734 bis 0,764301] | 0,669771 [0,663768 bis 0,676530] | 0,781260 [0,770838 bis 0,791681] | 0,552376 [0,544449 bis 0,559487] |
| a, Stups, K = 25 | 0,775595 [0,767502 bis 0,784721] | 0,703266 [0,699281 bis 0,708229] | 0,819960 [0,810727 bis 0,829193] | 0,586747 [0,577947 bis 0,593637] |
| a, Stups, K = 50 | 0,802498 [0,793440 bis 0,811556] | 0,748845 [0,742451 bis 0,753781] | 0,858382 [0,850322 bis 0,866442] | 0,632874 [0,624477 bis 0,639835] |
| a, Stups, K = 100 | 0,833197 [0,821070 bis 0,843572] | 0,801280 [0,790279 bis 0,809560] | 0,888894 [0,881050 bis 0,896332] | 0,692745 [0,685384 bis 0,699539] |

## Zug am fertigen Netz

Trefferanteil nach Addition der geschätzten Punktrichtung. Die vollständigen Kurven in Schritten von 0,1 stehen in der JSON-Datei. In Teil 1b sind nur Übergänge zwischen Buchstabenzellen prüfbar.

| Arm | 0 | 0,5 | 1 | 1,5 | 2 |
|---|---:|---:|---:|---:|---:|
| weich 0 | 0,000 [0,000 bis 0,000] | 0,000 [0,000 bis 0,000] | 0,000 [0,000 bis 0,000] | 0,000 [0,000 bis 0,000] | 0,000 [0,000 bis 0,000] |
| weich 0,1 | 0,000 [0,000 bis 0,000] | 0,000 [0,000 bis 0,000] | 0,000 [0,000 bis 0,000] | 0,000 [0,000 bis 0,000] | 0,011 [0,000 bis 0,033] |
| weich 0,3 | 0,000 [0,000 bis 0,000] | 0,000 [0,000 bis 0,000] | 0,001 [0,000 bis 0,003] | 0,031 [0,000 bis 0,083] | 0,064 [0,005 bis 0,125] |
| weich 1 | 0,000 [0,000 bis 0,000] | 0,000 [0,000 bis 0,000] | 0,025 [0,000 bis 0,074] | 0,086 [0,000 bis 0,213] | 0,073 [0,011 bis 0,139] |
| weich 3 | 0,000 [0,000 bis 0,000] | 0,000 [0,000 bis 0,000] | 0,144 [0,006 bis 0,294] | 0,266 [0,038 bis 0,493] | 0,210 [0,061 bis 0,381] |
| weich 10 | 0,000 [0,000 bis 0,000] | 0,000 [0,000 bis 0,000] | 0,544 [0,427 bis 0,639] | 0,740 [0,660 bis 0,817] | 0,604 [0,548 bis 0,660] |
| weich 30 | 0,000 [0,000 bis 0,000] | 0,025 [0,010 bis 0,041] | 0,894 [0,833 bis 0,944] | 0,889 [0,833 bis 0,928] | 0,856 [0,789 bis 0,911] |
| hart 0 | 0,000 [0,000 bis 0,000] | 0,383 [0,325 bis 0,465] | 1,000 [1,000 bis 1,000] | 1,000 [1,000 bis 1,000] | 0,994 [0,983 bis 1,000] |
| hart 10 | 0,000 [0,000 bis 0,000] | 0,591 [0,545 bis 0,633] | 1,000 [1,000 bis 1,000] | 1,000 [1,000 bis 1,000] | 1,000 [1,000 bis 1,000] |
| Schein 1 | 0,000 [0,000 bis 0,000] | 0,000 [0,000 bis 0,000] | 0,000 [0,000 bis 0,000] | 0,006 [0,000 bis 0,017] | 0,009 [0,000 bis 0,026] |
| Schein 10 | 0,000 [0,000 bis 0,000] | 0,000 [0,000 bis 0,000] | 0,000 [0,000 bis 0,000] | 0,000 [0,000 bis 0,000] | 0,000 [0,000 bis 0,000] |
| Backprop | 0,000 [0,000 bis 0,000] | 0,000 [0,000 bis 0,000] | 0,000 [0,000 bis 0,000] | 0,000 [0,000 bis 0,000] | 0,000 [0,000 bis 0,000] |
| b, K = 50 | 0,000 [0,000 bis 0,000] | 0,000 [0,000 bis 0,000] | 0,000 [0,000 bis 0,000] | 0,000 [0,000 bis 0,000] | 0,000 [0,000 bis 0,000] |
| a, voll, K = 12 | 0,000 [0,000 bis 0,000] | 0,000 [0,000 bis 0,000] | 0,000 [0,000 bis 0,000] | 0,000 [0,000 bis 0,000] | 0,000 [0,000 bis 0,000] |
| a, Stups, K = 12 | 0,000 [0,000 bis 0,000] | 0,000 [0,000 bis 0,000] | 0,000 [0,000 bis 0,000] | 0,000 [0,000 bis 0,000] | 0,000 [0,000 bis 0,000] |
