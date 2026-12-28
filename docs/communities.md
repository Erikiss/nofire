# Dauerfeuer und Neuron Communities · explorativ

Das Urteil „nicht entscheidbar“ aus [Befund, Abschnitt 1](befund.md) bleibt bestehen.
Wir vergleichen, was zwei Modelle nach denselben Textbytes tun. Die Llama-Indizes
identifizieren keine Pythia-Q/K-Neuronen. Auch ein reproduzierbarer Zusammenhang
belegt weder Kopieren noch einen kausalen Beitrag zur Attention.

## Start und Reihenfolge

Im Checkout mit den [vorbereiteten Dateien](communities_rueckgabe.md) läuft zuerst

```bash
python -m dauerfeuer.communities --out "$OUT" --data-root "$DATA" --release "$RELEASE" --stage auswahl
```

Claude schreibt dann **nur aus `beispiele.json`** je Community einen Satz und
einen regulären Ausdruck in `erklaerungen.json`. Beide Dateien liegen in
`OUT/explorativ/communities/`. Das Schema steht unten bei F8. Danach folgt

```bash
python -m dauerfeuer.communities --out "$OUT" --data-root "$DATA" --release "$RELEASE" --stage pruefung
```

`--model PFAD` wählt bei Bedarf das lokale Llama-Verzeichnis, `--rules DATEI`
in der Prüfung einen anderen Ort für die Erklärungen. Beide Stufen arbeiten offline.
Sie schreiben nur in den genannten Ergebnisordner. Ein exklusiver Schreibzugriff
auf `.lock` verhindert zwei gleichzeitige Läufe.

## Welche Eingaben feststehen

Für neuron-communities gilt Commit `31b1720`. In `interface/src/nc_interface/config.py`
steht die Adresse des Releases `2026-11-12-4c7e9dd`. Die Pfade folgen
`interface/src/nc_interface/upstream.py` unter `INDEX_FILES` und `COMMUNITY_FILE`.
[Die Liste der Dateien](communities_release.tsv) enthält Größe und SHA-256 der
unveränderten JSON-Bytes nach HTTP-Dekompression. Ein fehlender oder abweichender
Eintrag stoppt den Lauf vor dem Laden der Gewichte.

`index.json` gibt 944 Communities bei γ = 256, 716 bei 64 und 281 bei 1024 an.
Das sind die veröffentlichten Gruppen, eine Auswahl aus dem größeren Raster in
`neuron_communities/config.py`. Wir nehmen die vollständige Liste `neurons` aus
`communities/<id>.json` und prüfen ihre Länge gegen `total.n_neurons`.
Das einfache Feld `n_neurons` bezieht sich auf den Hauptspan. Nur der Abgleich
mit einer Intervention nutzt diesen Span. Die Mindestgröße zwei übernimmt als
Arbeitsannahme `MIN_SIZE` aus der Konfiguration. Die 1.941 Gruppen enthalten
zusammen 41.259 verschiedene Neuronen. Die Reihenfolge folgt dem Release-Index.
Die Primärauflösung ist γ = 256. In den zwei weiteren Auflösungen wiederholen
wir die Auswahl und Auswertung separat. Gruppen können Mitglieder gemeinsam haben.

## Welche Pythia-Werte zusammengehören

Alle folgenden nofire-Verweise gelten für `491227b`. In `dauerfeuer/data.py`
tokenisiert `_tokenized_documents` ohne Sondertokens. `entropie.run` übergibt
`docs[:, offset:offset + length]` an `_measure`. `entropie_measure.native_batch`
misst H(t) nach dem gelesenen Token, S(t) und H(t−1) aus der vorigen Vorhersage.
Es gibt keinen linken Kontext außerhalb des jeweiligen 1.024er-Fensters.
Am Anfang fehlen S und H(t−1). Die 200 Zeilen von `eval_docs.npy` folgen dem
Poolmanifest. Dessen `eval_doc_meta` liefert die Pile-Teilmengen und
`eval_train_overlap.docs` die 15 Zeilen mit mindestens einem gemeinsamen 50-Gramm.

`communities_pythia.load_window` braucht `manifest.json`, `eval_docs.npy` und unter
`OUT/explorativ/entropie` die gemeinsame `summary.json`, `seed{S}_masks.npz` und je
angefordertem Offset `offset{O}/{native,seed0,seed1,seed2}.npz`. Der Pythia-Tokenizer
aus `configs/pythia410m_core.yaml` muss lokal im HF-Cache stehen
(`EleutherAI/pythia-410m`, `9879c9b5f8bea9051dcb0e68dff21493d67e9d4f`).
Der Lauf liest weder Pile-Rohdaten noch Pythia-Gewichte. Er prüft Pool-Fingerabdruck,
Konfiguration, Modell, Revision, Seeds, Schicht, Head-Klassen und die Übereinstimmung
des hinterlegten Dokumentenhashes zwischen Manifest und Entropie-Zusammenfassung.
Jede Stufe greift nur auf ihre eigenen Tokenmessungen und die zugehörigen
Vergleichswerte der gemeinsamen Zusammenfassung zu. Für die Auswahl liest und
hasht sie aus der speicherabgebildeten Dokumentenmatrix allein Spalten 0–1023
(int32, Zeilenfolge C). Die Prüfstufe vergleicht außerdem die SHA-256 der gesamten
NPY-Datei mit dem Manifest.

Die Bytefolgen liefert `entropie_script._token_bytes`, die Grenzen die kumulierten
Bytelängen aus `semantik.token_kinds`. Von dort stammen Wortinneres, wiederholtes
Paar, Einzelbuchstabe, Ziffer, Nicht-ASCII und aus `letter_counts` die 26 Anzahlen.
Zwei Annahmen vermeiden einen Vorgriff. `semantik.ABBREV` wird nur am bis zum
Tokenende sichtbaren Text geprüft. Eine dort mögliche Abkürzung kann sich später
als Wortanfang erweisen. Der Schriftwechsel folgt `entropie_script.script_events`
mit neuem Start je Fenster und wird bei geteilten Zeichen erst am letzten Byte
gebucht. Unvollständige Zeichen an den Fensterrändern tragen keine Schrift.

`entropie_measure._activity` speichert die Zahl und die Indizes der feuernden
A2-Neuronen pro Token, Head und Seite. Die primäre Maske bleibt in beiden Fenstern
fest. Je Seed, Fenster, Head und Seite ist der Dauerauftrag die mittlere Feuerrate
der dichten Neuronen in Prozent über alle Tokens. Die Einzelbuchung ist die
Abweichung davon in Prozentpunkten. Das ist eine beschreibende Analogie zum
statischen Pfad in A3. Für die Regression zählt der Mittelwert der Abweichungen
über Heads mit dichten Neuronen wie in `semantik.run`. Der Schweigeanteil ist
100 % minus Feuerrate. Als eigene Zielgröße zählt ein Aus-Ereignis, wenn dasselbe
dichte Neuron bei t−1 feuerte und bei t schweigt. Der Nenner bleibt die Zahl
dichter Neuronen im Head, die Angabe erfolgt in Prozent. Position 0 entfällt.

Wie in `sequenzen_measure._compare` bricht jede Abweichung jenseits der Toleranz
ab. Vor dem Abgleich mit Llama werden Identitäten gegen die gespeicherten Ereignisanzahlen,
Maskengrößen, die Zeitlage von H, der Unsicherheitsindex u und seine Schwelle,
Head-Mittel, S-Terzile, KA-Mittel, Steigungen und Rest aus
`entropie_stats.ka_analysis` gegen die Entropie-Auswertung geprüft. Annahme
für die numerischen Vergleiche und für die Summe von Dauerauftrag und Einzelbuchung
ist eine absolute Toleranz von 10⁻⁸, weil nur Rundung beim Zusammenzählen anfällt.

## Bytes und Llama

Jedes Fenster startet neu. `semantik.token_kinds` summiert die Byte-Längen der Pythia-Stücke.
Der schnelle Llama-Tokenizer liest den vollständigen UTF-8-Teil mit `add_special_tokens=True`
wie in neuron-communities, `31b1720`, `neuron_communities/data/tokens.py`. Am Anfang steht
genau ein BOS. Angefangene UTF-8-Zeichen an den äußeren Fensterrändern gehen als einzelne
ByteLevel-Symbole ein (Annahme). Literale Sondertoken werden als Text behandelt. Der Rückweg
über `entropie_script._token_bytes` muss bytegenau das Fenster ergeben. Die rechte Suche in
den Llama-Enden nimmt den letzten Abschluss ≤ bₜ. Das BOS endet bei 0, hat kein S und
zählt nicht als exakter Texttreffer. Exakt bedeutet gleiches Ende, identisch zusätzlich
gleichen Anfang. H ist die Entropie der unveränderten Folgeverteilung, S der negative Logarithmus
der Wahrscheinlichkeit des zugeordneten Llama-Tokens an seiner Vorposition, beides in Nat.

## Aktivität und bekannte Antwort

Alle folgenden Pfade beziehen sich auf neuron-communities, `31b1720`. Modell und Geometrie folgen
`neuron_communities/config.py`, Laden und Rechenart `neuron_communities/tail.py`.
Die Quelle lädt `meta-llama/Llama-3.1-8B` in bfloat16 ohne feste Revision.
Ein globaler Index ist 14336 × Schicht + lokaler Index über 32 Schichten.
Nach `neuron_communities/harvest/attribution.py` gilt die SwiGLU-Aktivierung h
unmittelbar vor `mlp.down_proj`, also SiLU(gate_proj(x)) × up_proj(x).
Aktiv sind pro Schicht die fünf größten |h × ∂log p(Top-1)/∂h| (`act_ga`).
Die Vorhersage bezieht sich auf das vom Modell favorisierte nächste Token. Ein späteres
Texttoken geht in die Ableitung nicht ein. Die 64 Tokens aus `config.py` begrenzen
die Dublettensuche. Der Harvest verwendet den ganzen Präfix bis zur Zielposition.

Eine Vorwärtsrechnung liefert den unveränderten KV-Speicher. Die Wiederholung ab Schicht 0
folgt `CachedTail.step_logits` in `neuron_communities/tail.py`. Alle Zielpositionen eines
Blocks teilen sich den Speicher, lesen daraus nur frühere Positionen ohne Gradienten
und berechnen den eigenen Key und Value mit Gradienten neu. Daher enthalten die
Ableitungen der summierten Ziele keine Wege zu späteren Zielen. Annahme für den Speicherbedarf
sind höchstens 256 parallele Ziele und höchstens 524288 Paare aus Ziel- und Fensterpositionen
je Head und Block. Ein CPU-Test vergleicht alle Top-Fünf-Listen mit gesonderten
Rückwärtsrechnungen der einzelnen Präfixe eines zufälligen kleinen Llama.

Die Eingangsprüfung liest den ungekürzten Prompt `p4690102` aus `communities/212167.json`
des Releases `2026-11-12-4c7e9dd`, nur das Feld `t`. Die Bedeutung von `b`, `n` und `c`
steht in `interface/src/nc_interface/models.py`, Klasse `Prompt` und zugehöriger Decoder,
sowie `interface/src/nc_interface/localworld.py`, Methode `records`. Annahme ist, dass
der dargestellte Text mit BOS den Originalpräfix rekonstruiert. Das wahrscheinlichste
Folgetoken muss übereinstimmen, seine Wahrscheinlichkeit darf absolut um höchstens
0,08 abweichen. Der KL-Wert nach Nullsetzen der Mitglieder des Hauptspans ausschließlich
an der letzten Position darf um 0,30 Nat abweichen
(`neuron_communities/eval/span_local.py`, beide Toleranzen sind Annahmen für Rundung und bfloat16).
Für die volle Gruppe müssen mindestens zwei Mitglieder in den Top-Fünf-Listen stehen
(`neuron_communities/eval/assignments.py` und `config.py`, MIN_PRESENT).
Der öffentliche Detaildatensatz speichert keine einzelnen Gradiententabellen.
Jede Abweichung außerhalb dieser Grenzen stoppt den Lauf.

Für die Brücke gilt außerdem eine zweite bekannte Antwort. Über Tokens mit identischen
Anfangs- und Endbytes im jeweiligen Fenster muss Pearson-r zwischen den beiden H(t)
mindestens 0,30 erreichen (Annahme). Fehlende Variation oder eine Unterschreitung
stoppen die Stufe. Bei der Tokenisierung kann der Text rechts einer Bytegrenze
die Segmentierung beeinflussen. Die Zustände selbst lesen nur vollständig
abgeschlossene Llama-Tokens. Deshalb zeigen wir F1, F2 und F7 zusätzlich auf
der Teilmenge mit exakt gleichem Ende.

## Auswahl und Bindung an Fenster 0

Primär zählt der Anteil der Mitglieder in den aktiven Top-Fünf-Listen, einschließlich
Nullen. Für die sekundäre Messung sammeln wir auf Fenster 0 je Neuron Summe und
Quadratsumme der rohen SwiGLU-Aktivierung an den zugeordneten Positionen.
In Fenster 1024 mitteln wir die so standardisierten Aktivierungen der Mitglieder.
Divisor für die Varianz ist N. Eine konstante Koordinate trägt null bei (Annahmen).
Die Hauptmessung wird zusätzlich nach den Schichten der Mitglieder aufgeschlüsselt.

Die folgenden Auswahlregeln sind Annahmen. Pro γ sind **16 Plätze** vorgesehen.
Ein Kandidat muss in mindestens zehn Dokumenten auf wenigstens einer auswertbaren
Position einen aktiven Anteil über null haben. Wir mitteln die Zielreihen über die
drei Seeds ausschließlich für die Rangfolge und die erwartete Richtung.
Jeder Platz geht an den größten Betrag eines partiellen Pearson-r, außer beim
ausdrücklich positiven Profilvergleich.

| Plätze je γ | Auswahlziel auf Fenster 0 |
|---|---|
| 2 | KA-Lücke innerhalb der Zellen, alle und inhaltliche Heads separat |
| 2 | Feuern der dichten Neuronen, Query und Key separat |
| 1 | Stärkster Zusammenhang mit einem Aus-Ereignis auf einer der beiden Seiten |
| 2 | Zellmittel der KA-Lücke, alle und inhaltliche Heads separat |
| 1 | Stärkster Bezug zu einer der beiden Lücken über bisherigen Stand oder Alter innerhalb bzw. Endstand zwischen den Zellen |
| 7 | Je ein Platz pro Merkmal aus F3 |
| 1 | Höchste positive Ähnlichkeit der 26 Buchstabengewichte aus F4 |

Bei Gleichstand zählt der frühere Eintrag. Mehrfachtreffer werden zusammengeführt,
leere Plätze bleiben frei. Es gibt höchstens 48 verschiedene IDs. Der Bericht nennt
die Zahl der Kandidaten vor und nach der Mindestunterstützung und Schätzbarkeit.
Für jeden der acht Endpunkte aus F1 und F2 werden die Richtung, das beste
Einzelmitglied und die Schwelle m aus F5 eingefroren. Für die Beispiele wählen wir
pro ID bis zu acht Dokumente in absteigender Reihenfolge ihres höchsten Signals,
darin je die erste Position mit diesem Wert. Der Präfix endet mit dem Token.

`auswahl.json` hält die Auswahl samt Mitgliedern, Signaturdefinition, Vergleichsmengen,
Standardisierung, Schwellen, Eingabehashes, Programmhashes und Versionen fest.
`ledger.jsonl` beginnt mit 64 Nullen als Vorgänger. Der SHA-256 jeder Zeile
umfasst die Felder `previous`, `event`, `data` als UTF-8-JSON mit sortierten Schlüsseln
ohne Leerraum. Dazu kommt `sha256` in der gespeicherten Zeile. Der letzte Schritt
der Auswahl bindet auch `beispiele.json`, `auswahl_summary.json` und `auswahl_bericht.md`.
Der SHA-256 der Datei `auswahl.json` steht in beiden Berichten.

Vor dem Lesen des zweiten Fensters prüft die zweite Stufe die Kette, die Auswahl,
deren Dateien und Einstellungen. Sie speichert die vollständigen Erklärungen samt
Dateihash und Auswahlhash in der Kette. Die Modell- und Release-Hashes müssen
gleich bleiben. Nach dem Einlesen prüft sie auch die gemeinsamen Pythia-Hashes
einschließlich des Ausschnitts aus Fenster 0 erneut. Nach einem Abbruch in der
Prüfung sind bereits eingetragene Regeln bindend. Ein abgeschlossener Lauf ist
für einen erneuten Start gesperrt. Die Kette protokolliert die Reihenfolge.
Wer alle Dateien einschließlich der Kette umschreiben kann, könnte sie neu erzeugen.
Den ausgegebenen Hash der Auswahl und den letzten Kettenhash daher separat bewahren.

## F1 und F2 · Was die Lücke und das Feuern erklärt

Die KA-Lücke ist KL(nativ ‖ A1) minus KL(nativ ‖ A2) in Nat je Token und Head.
Positive Werte begünstigen A2. Die Auswertung betrachtet alle Heads und die fünf
inhaltlichen. Die vier weiteren Endpunkte sind die Einzelbuchungen und Aus-Ereignisse
für Q und K. Die Kontrollgrößen sind Pythias S(t), H(t−1) und H(t), Llamas H und S,
das wiederholte Tokenpaar und das Wortinnere. Es zählen nur Positionen mit vollständigen
Kontrollen. Die S-Terzile folgen `collect.tercile_labels` auf dem ganzen Pythia-Fenster.
Die Grenzen sind in allen Teilrechnungen fest.

Wir verwenden `semantik.Fit` und seine Zerlegung aus nofire `491227b`.
Eine Zelle ist ein Dokument im Positionsbereich [0,32), [32,128) oder [128,1024).
Die Steigungen nutzen Abweichungen vom jeweiligen Zellmittel. Für die Zusammensetzung
schätzen wir eine eigene Regression der Zellmittel mit Achsenabschnitt und zwei
Indikatoren für die Positionsbereiche, gewichtet mit der Zahl gültiger Tokens.
Dort stehen auch die Kontrollgrößen und Community-Signale als Zellmittel.
Für das partielle r entfernen wir dieselben Kontrollgrößen aus Ziel und Signal.
Liegt die verbleibende Quadratsumme bei höchstens 10⁻¹² der Ausgangssumme,
behandeln wir die Spalte als konstant (Rundungsannahme).
`communities_stats.Partial` berechnet die Residuen-Kreuzprodukte aus den
Dokumentsummen, getestet gegen explizite Regressionen. Jede Community wird
dabei einzeln verglichen. Das Kontenblatt verwendet dagegen alle je γ ausgewählten
Communities gemeinsam.

Für Token t in Zelle z gilt mit den Kontroll- und Signalspalten X, dem
Zwischenzellendesign B und der beobachteten Lücke y

```text
y(t)    = Σ βⱼ · (Xⱼ(t) − Mittel_z Xⱼ) + ungeklärt_innerhalb(t) + Mittel_z y
Mittel_z y = Σ δⱼ · Bⱼ(z) + ungeklärt_zwischen(z)
```

Wir prüfen die Summen je Token, Dokument, Terzil sowie Dokument × Terzil,
auch für die Zusammensetzung. Die angenommene absolute Rundungstoleranz ist
10⁻⁸. Zusätzlich müssen die Residuen direkt aggregiert mit der Zerlegung
des oberen minus unteren S-Terzils übereinstimmen. Die Konten im Bericht
zeigen diesen Unterschied. Δ ist jeweils der ungeklärte Anteil im kleineren
Modell minus dem im größeren. Die Differenz kann auch negativ sein.
Sie misst eine Veränderung der vorzeichenbehafteten Terzillücke,
keinen Anteil erklärter Varianz. Die Kontrollsteigungen werden mitgeschätzt.

## F3 und F4 · Merkmale und Buchstaben

Die sieben Merkmale sind wiederholtes Tokenpaar, Wortinneres, Einzelbuchstabe,
Abkürzung, Ziffer, Nicht-ASCII und Schriftwechsel. Für ihre Auswahl kontrollieren
wir die fünf Modellgrößen. Für F4 schätzen wir die 26 Gewichte gemeinsam wie in
`semantik.analyze_seed`, mit den zwei zusätzlichen Llama-Kontrollen. Wir korrelieren
die Gewichte mit der Buchstabentafel des dichten Query-Feuerns. In der Prüfung
kommen zum vollständigen Kontrollsatz der jeweilige Indikator, falls er noch
fehlt, bzw. alle 26 Anzahlen hinzu. Wir berichten für diese Gewinner die
bereinigten Zusammenhänge mit Feuern und Lücke. Sie sind eigene Merkmalstests.

## F5 und F6 · Vergleichsmaßstäbe

Je Ziel wählen wir auf Fenster 0 das binäre Einzelmitglied mit dem größten
Betrag von r und ebenso das beste Signal „mindestens m gleichzeitig aktiv“
für ganze m von zwei bis zum beobachteten Maximum. Bei Gleichstand zählen das
erste Mitglied bzw. das kleinste m. Eine überall konstante Schwelle ist nicht
schätzbar. Für jede bestätigte Kombination aus Community, Seed und Endpunkt
vergleichen wir in Fenster 1024 den Betrag des partiellen r der Community mit
dem des Einzelmitglieds und den beiden Nullverteilungen. Die lineare Summe
und der aktive Anteil haben dasselbe r. Der nichtlineare Vorteil ist
|r(Schwelle)| minus |r(Anteil)|. Je Nullverteilung stehen alle Replikate in
`summary.json`, dazu das Mittel und der Anteil mindestens so großer Beträge
mit Plus-eins-Korrektur. Die Intervalle der Vorsprünge nutzen gepaarte Ziehungen.
Dies sind beschreibende Vergleiche nach der Bestätigung.

In neuron-communities (31b1720, `neuron_communities/config.py`,
`neuron_communities/graph/census.py`, `curveball_cpu`) stehen die Hub-Liste,
20 Replikate und der Tauschalgorithmus mit 20 Durchgängen. Der Census
erhält Randsummen. Die gleich großen Vergleichsgruppen legen wir zusätzlich fest.
In zufälliger Reihenfolge der Mitglieder nehmen wir für jedes die 20 noch
freien Neuronen derselben Schicht mit dem geringsten absoluten Abstand der
Top-5-Häufigkeit auf Fenster 0. Die eigene Gruppe und Hubs scheiden aus.
Wir losen bei Gleichstand und verteilen die 20 Nachbarn zufällig auf die
20 Gruppen ohne Wiederverwendung. Bei seltenen oder besonders häufigen
Mitgliedern kann der Abstand von null abweichen.

Für Curveball betrachten wir je beteiligter Schicht die Spalten der
Community und aller 20 festgeschriebenen Vergleichsgruppen zusammen
(Annahme). Sonst wäre die Zeilensumme bereits das geprüfte Signal.
Jede Replikation startet bei der beobachteten binären Matrix.
Je Durchgang paaren wir nichtleere Tokenzeilen zufällig und verteilen
die nicht gemeinsamen Einträge jedes Paars zufällig so um, dass beide
Zeilensummen gleich bleiben. Gemeinsame Einträge bleiben stehen. Eine
ungerade letzte Zeile setzt aus. Leere Zeilen und übrige Spalten bleiben
unverändert. Damit bleiben je Token und Schicht die Zahl aktiver Neuronen
und je Neuron die Zahl seiner Token erhalten. Im Anschluss messen wir den
aktiven Anteil der ursprünglichen Mitglieder.

F6 bleibt offen. `dauerfeuer/sequenzen.py` schreibt keine Llama-Zustände für
die gesondert gesuchten Folgenfenster. Ihre Messung würde zusätzliche
Modellzeit erfordern.

## F7 · Frühere Buchungen

Ein Ereignis liegt wie bei `MIN_PRESENT` ab zwei gleichzeitig aktiven
Mitgliedern vor. Für jedes Dokument beginnt die Zählung neu. Der Stand vor t
zählt bisherige Ereignisse. Das Alter ist der Abstand zum letzten Ereignis,
null ohne Vorgänger. Beide Werte teilen wir durch max(t, 1) für die nullbasierte
Position t (Annahme). Die Signatur ist je γ die in der festgeschriebenen
Reihenfolge codierte Menge der gerade aktiven ausgewählten Communities.
Ein Paar zweier nichtleerer Signaturen zählt als Wiederholung, wenn es in
derselben Reihenfolge schon aufgetreten ist. Der Test erfolgt vor der Aufnahme
ins Verzeichnis, überlappende Paare sind zugelassen. Die Token-IDs dürfen
unterschiedlich sein.

Das dritte Modell im Kontenblatt ergänzt die aktuellen Signale innerhalb der
Zellen um Stand, Alter und Paarindikator. Zwischen den Zellen ergänzt es die
Endstände des Dokuments. Nur dort dürfen Informationen aus dem ganzen Fenster
eingehen. Die zeitliche Richtung betrifft die Merkmale, die Regressionsparameter
schätzen wir wie in der semantischen Probe auf dem ganzen jeweiligen Fenster.

## F8 · Beschreibungen prüfen

Die Erklärungsdatei ist ein UTF-8-JSON-Objekt. Sie enthält genau einen Eintrag je
ausgewählter ID. Der Wert ist ein Objekt mit den zwei nichtleeren Zeichenketten
`explanation` (ein Satz) und `pattern` (regulärer Ausdruck). Doppelte Schlüssel
sind ungültig. Die Messung prüft die aus der Erklärung abgeleitete Regel.
Ob der Satz die Regel treffend wiedergibt, bleibt eine inhaltliche Frage.

Annahmen für die Simulation in `communities_rules.py` sind die letzten 160 Bytes
bis einschließlich des Tokens, genau wie im Feld `prefix` der Beispiele.
An beiden Rändern werden unvollständige UTF-8-Zeichen durch U+FFFD ersetzt.
Das Python-Paket `regex` sucht im Präfix, `\Z` bindet ans Ende. Eine Suche mit
mehr als 0,01 Sekunden Laufzeit führt zum Abbruch. Ein Treffer zählt binär.

Für das eigene Community-Signal messen wir das partielle r der Regel über die
Basiskontrollen hinaus. Erwartet wird ein positiver Zusammenhang. Für die
Einzelbuchungen des Feuerns auf Q und K gilt partielles r², weil Regeln auch
Schweigen vorhersagen können. Zum Vergleich weisen wir demselben Ziel
nacheinander jede fremde Regel aller Auflösungen zu und mitteln die schätzbaren
Werte. Jede Dokumentziehung schätzt die Kontrollen neu und bildet die gepaarte
Differenz zwischen eigenem Wert und Tauschmittel. Ohne schätzbare eigene Regel
oder ohne schätzbare Tauschregel bleibt diese Differenz offen. Das
Community-Signal ist für alle drei Pythia-Seeds identisch.

## Einordnung der weiteren Quellen

Die folgenden Verweise gelten für die genannten öffentlichen Arbeiten von BurnyCoder.

- `math-proof-width-one-layers-and-identifiability-in-relu-anetworks`, `2997221`,
  `WidthOne.lean`, `at_front` und `real_family_in_fiber`. Bei drei aufeinanderfolgenden
  verborgenen Schichten der Breite eins lässt sich ein nichtnegativer Versatz
  in der nächsten affinen Abbildung ausgleichen. Das motiviert die Trennung von
  Dauerauftrag und Schalten. Daraus folgt kein Identifizierbarkeitssatz für Pythia.
- `hyperconnections-attention-residuals-diffusion-llm`, `719ea93`,
  `src/residual_lab/residuals.py`. `StreamMixer` führt vier Ströme, `depth_read`
  mischt frühere Werte mit einem Softmax über die Tiefe. Wir trennen die
  Mitgliedersignale nach Schicht, ohne die Llama-Architektur zu verändern.
- `top-ai-papers-visualized-alphaxiv`, `c5beec6`, `docs/hierarchy-map.md`.
  Ein Schnitt ordnet jedem Paper eine Gruppe zu. Unsere getrennten γ-Auswertungen
  setzen keine solche geschachtelte Hierarchie der Neuronen voraus.

## Ähnlichkeit der Zustände (HS)

BurnyCoder, `verifiable-mechanistic-interpretability-by-grading-explanations-using-simulations`,
a11184d, `src/vmi/grader/metrics.py`, Funktionen `folds`, `ridge_map`,
`cv_r2`, `site_score`. Pro Messort berichten wir beide Vorhersagerichtungen
und ihr harmonisches Mittel. Als Messorte dienen hier die Community-Signale
gegen die Head-Werte je Seite. Die ursprüngliche Arbeit mittelt drei
Messorte. Unser Fünffach-Split mischt ganze Dokumente mit NumPy-Startwert 0
(Anpassung). Kopien eines Dokuments bleiben im selben Teil. Jede
Dokumentziehung bekommt eigene affine Ridge-Fits, aus den Kreuzprodukten
je Dokument. Für die um die Trainingsmittel zentrierten Prädiktoren X gilt
G = XᵀX und λ = 10⁻⁶ Spur(G)/Spaltenzahl + 10⁻¹². Wir summieren auf den
zurückgehaltenen Tokens die quadratischen Vorhersagefehler SSE und die
quadratischen Abweichungen SST vom Trainingsmittel des Ziels über alle
Folds und Zielspalten. R² ist 1 − SSE/SST, begrenzt auf [0,1], bei
SST ≤ 10⁻¹² × Zahl der Tokens null. Das harmonische Mittel ist bei zwei
Nullen null. Fehlen Trainingsdaten oder Zielspalten, bleibt das Maß offen.
Ein hoher Wert zeigt lineare Vorhersagbarkeit. Er belegt keinen gemeinsamen
Mechanismus.

## Unsicherheit und Kontrollen

Wie in `entropie_stats.draws` werden 2.000-mal ganze Dokumente gezogen,
mit Zurücklegen und dem Startwert aus `summary["bootstrap_seed"]`.
Alle Seeds, Modelle, Spalten und Teilmengen verwenden dieselben Ziehungen.
Bei exakten Enden und beim Ausschluss der 15 überlappenden Dokumente zählen
nur die jeweils gültigen Positionen. Alle Mittel und Steigungen werden mit
den gezogenen Gewichten neu geschätzt. Leere Gruppen, fehlende Variation und
singuläre Systeme liefern keinen Schätzwert. Nullspalten entfallen wie in
`Fit`. Intervalle sind die Perzentile 2,5 und 97,5 der gültigen Ziehungen.
`n_boot` protokolliert deren Anzahl. Anzahlen, Prüfdifferenzen, Einstellungen,
Hashes und p-Werte sind keine Effektschätzungen.

Annahmen für die Bestätigung in Fenster 1024 sind ein zweiseitiger
Bootstrap-Vorzeichentest und α = 0,05. Wir zählen fehlende Ziehungen in
beiden Enden mit und verwenden zweimal den kleineren Anteil einschließlich
Plus-eins-Korrektur, höchstens eins. Holm gilt je Seed und Ziel über **alle**
ausgewählten IDs aller γ, bei F3/F4 zusätzlich getrennt je Merkmal.
Nicht schätzbare Tests bleiben bei der Familiengröße berücksichtigt.
Über die unterschiedlichen Endpunkte oder Seeds gibt es keine gemeinsame
Fehlerkontrolle. Beide Fenster stammen aus denselben Dokumenten.

Bei F1/F2 muss die Richtung der Auswahl erhalten bleiben. Innerhalb der Zellen
muss |r| bei beiden Verschiebungen kleiner werden. Dafür verschieben wir den
Llama-Zustand einschließlich H und S um eine bzw. zwei Pythia-Positionen im
Fenster und halten die vergleichbaren Positionen für t, t−1, t−2 gleich.
Für die Tauschkontrolle ordnen wir die Dokumente innerhalb jeder Pile-Teilmenge
zufällig an und verschieben sie zyklisch um eins. Einzelne Dokumente ohne
Tauschpartner entfallen. Das Intervall für r muss dann null enthalten.
Das ist ein schwaches Ausschlusskriterium, kein Äquivalenznachweis.
Bei den Zellmitteln gibt es keine zeitliche Bestätigungsbedingung.
Die ergänzenden Schicht-, HS-, Emergenz-, Konten- und Regelvergleiche sind
beschreibend. Die Analyse ändert keine Entscheidung des Hauptrasters.
