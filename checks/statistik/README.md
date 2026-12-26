# Statistik: eigene Rechnungen zur Entscheidungsregel

Zwei kleine Skripte, die Zahlen aus `docs/entscheidungen.md` (Abschnitt 9) und
`docs/praeregistrierung.md` (Abschnitte 4, 13 und 14) nachrechnen. Beide laufen auf der CPU
in Sekunden bis wenigen Minuten.

| Skript | Was es rechnet | Wo die Zahlen stehen |
|---|---|---|
| `seed_kriterium.py` | Wie oft das Seed-Kriterium ohne wahren Unterschied und bei 3 oder 5 Seed-Standardabweichungen erfüllt ist, mit drei und fünf Seeds, mit und ohne gemeinsamen Anteil der Arme eines Seeds (3 Standardabweichungen); dazu der Wortlaut des Auftrags allein | entscheidungen §9 „Seed-Kriterium“; Präregistrierung §4 (29 %), §13 (51 und 90 %), §14 (4,2 %, 51/85 %, 90/über 99 %, 33/77 %, 50/94 %) |
| `linearitaet.py` | Restanteil des Entfernungseffekts eines ReLU-Neurons nach Mittelwert und bester linearer Näherung, für eine normalverteilte Voraktivierung, je Feuerrate | entscheidungen §9 „Linearität der Nachbarn“; Präregistrierung §13 (Zentrierung) und §14 |

```
python checks/statistik/seed_kriterium.py            # 1 000 000 Ziehungen je Zelle
python checks/statistik/linearitaet.py
```

Gelaufen am 26.12.2026 mit 400 000 Ziehungen je Zelle (Startwert 12345):

| Seeds | wahrer Unterschied | gemeinsamer Anteil | Wortlaut allein | Seed-Kriterium |
|---|---|---|---|---|
| 3 | 0 | nein | 28,8 % | 4,2 % |
| 3 | 3 SD | nein | 98,9 % | 50,7 % |
| 3 | 5 SD | nein | 100 % | 84,7 % |
| 3 | 3 SD | ja | 57,0 % | 33,1 % |
| 3 | 5 SD | ja | 90,1 % | 77,2 % |
| 5 | 0 | nein | 15,3 % | 3,6 % |
| 5 | 3 SD | nein | 99,9 % | 90,0 % |
| 5 | 5 SD | nein | 100 % | 99,9 % |
| 5 | 3 SD | ja | 52,1 % | 49,6 % |
| 5 | 5 SD | ja | 94,6 % | 94,5 % |

Die vektorisierte Kopie stimmt auf 2 000 Ziehungen mit `dauerfeuer.stats.seed_criterion`
überein. Linearität: Restanteil 75,9 % bei 7 % Feuerrate, 50,5 % bei 20 %, 18,2 % bei 50 %,
3,3 % bei 80 %; 10 % bei 63,3 % (Monte-Carlo-Prüfung bei 20 %: 50,5 %).

Die Simulationen zum p-Wert (Abschnitt 14 der Präregistrierung) liegen nicht im Repo.
