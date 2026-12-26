# Kennlinie der Regel: Tabellen

Erzeugt von `tables.py` aus den gespeicherten Zeilen. Prozentwerte mit 95-%-Intervall nach Wilson in eckigen Klammern. ne = nicht entscheidbar. τ = armeigene Seed-Streuung in % von KL(A1); gem. Anteil = gemeinsame Seed-Streuung der Arme eines Seeds (0 oder 3 τ). Jede Zelle nutzt die Experimente idx 0 bis N − 1, N ein Vielfaches von 9 (jede Einstellung von sg und su gleich oft). Dafür blieben 0 Zeilen am Ende von Zellen unbenutzt.

## Tabelle 0: Läufe und Code

| Datei | Start (UTC) | Welten | n je Zelle | Seeds | Experimente | Minuten | Zeitgrenze erreicht | Code (cv) |
|:---|:---|:---|---:|---:|---:|---:|:---|:---|
| `h1_a3_a4.jsonl.gz` | 2026-12-26 01:56:03 | H1,A3,A4 | 324 | 3 | 5832 | 37 | nein | a5c797b3f7f1 |
| `h1_a3_a4.jsonl.gz` | 2026-12-26 03:49:03 | H1,A3,A4 | 540 | 3 | 3888 | 27 | nein | a5c797b3f7f1 |
| `h1_a3_a4.jsonl.gz` | 2026-12-26 05:11:55 | H1,A3,A4: nur Gegenproben neu (A2 nicht austrainiert) | 540 | 3 | 85 | 0 | nein | a5c797b3f7f1 |
| `h2.jsonl.gz` | 2026-12-26 02:33:11 | H2 | 108 | 3 | 648 | 6 | nein | a5c797b3f7f1 |
| `h2.jsonl.gz` | 2026-12-26 05:12:08 | H2: nur Gegenproben neu (A2 nicht austrainiert) | 108 | 3 | 8 | 0 | nein | a5c797b3f7f1 |
| `n_a1_a2.jsonl.gz` | 2026-12-26 02:39:29 | N1,N2g0,N2g2,N2g5,N3,N4,N5,N6,A1,A2 | 54 | 3 | 3240 | 25 | nein | a5c797b3f7f1 |
| `n_a1_a2.jsonl.gz` | 2026-12-26 03:24:02 | N1,N2g0,N2g2,N2g5,N3,N4,N5,N6,A1,A2 | 108 | 3 | 2393 | 25 | ja | a5c797b3f7f1 |
| `n_a1_a2.jsonl.gz` | 2026-12-26 04:17:44 | N1,N2g0,N2g2,N2g5,N3,N4,N5,N6,A1,A2 | 108 | 3 | 847 | 5 | nein | a5c797b3f7f1 |
| `n_a1_a2.jsonl.gz` | 2026-12-26 05:12:10 | N1,N2g0,N2g2,N2g5,N3,N4,N5,N6,A1,A2: nur Gegenproben neu (A2 nicht austrainiert) | 108 | 3 | 89 | 0 | nein | a5c797b3f7f1 |
| `seeds5.jsonl.gz` | 2026-12-26 03:04:58 | H1,A3,A4 | 108 | 5 | 648 | 19 | nein | a5c797b3f7f1 |

Zeilen: 17496, Fehlerzeilen: 0, widersprüchliche Doppel: 0. Code der Zeilen (cv): a5c797b3f7f1. Gegenproben nachgerechnet (`run.py --recompute-cf`): 182 Zeilen, davon 8 mit geänderter Gegenprobe; alle übrigen Felder kamen gleich heraus.

Nachgerechnete Regel: `verdict.decide` auf den gespeicherten Zuständen gibt das gespeicherte Urteil in 16848 von 16848 Zeilen; Abweichungen: 0.

## Tabelle 1: Alle Urteile

Falsch ist ein Ja in den Welten N und A, ein Nein in H1, H2, A3 und A4, in A1 ein Nein, das nicht allein auf E2 ruht.

| Welt | τ | gem. Anteil | n | Ja % | Nein % | ne % | falsch % | richtig wäre |
|:---|:---|:---|---:|---:|---:|---:|---:|:---|
| H1 | 1 % | ohne | 540 | 77,2 [73,5; 80,6] | 0,0 [0,0; 0,7] | 22,8 [19,4; 26,5] | 0,0 [0,0; 0,7] | Ja |
| H1 | 1 % | 3 τ | 540 | 74,3 [70,4; 77,8] | 0,0 [0,0; 0,7] | 25,7 [22,2; 29,6] | 0,0 [0,0; 0,7] | Ja |
| H1 | 2 % | ohne | 540 | 66,7 [62,6; 70,5] | 0,0 [0,0; 0,7] | 33,3 [29,5; 37,4] | 0,0 [0,0; 0,7] | Ja |
| H1 | 2 % | 3 τ | 540 | 54,8 [50,6; 59,0] | 0,0 [0,0; 0,7] | 45,2 [41,0; 49,4] | 0,0 [0,0; 0,7] | Ja |
| H1 | 5 % | ohne | 540 | 19,6 [16,5; 23,2] | 0,0 [0,0; 0,7] | 80,4 [76,8; 83,5] | 0,0 [0,0; 0,7] | Ja |
| H1 | 5 % | 3 τ | 540 | 7,4 [5,5; 9,9] | 0,0 [0,0; 0,7] | 92,6 [90,1; 94,5] | 0,0 [0,0; 0,7] | Ja |
| H2 | 1 % | ohne | 108 | 1,9 [0,5; 6,5] | 0,0 [0,0; 3,4] | 98,1 [93,5; 99,5] | 0,0 [0,0; 3,4] | Ja oder ne, nie Nein |
| H2 | 1 % | 3 τ | 108 | 2,8 [0,9; 7,9] | 0,0 [0,0; 3,4] | 97,2 [92,1; 99,1] | 0,0 [0,0; 3,4] | Ja oder ne, nie Nein |
| H2 | 2 % | ohne | 108 | 4,6 [2,0; 10,4] | 0,0 [0,0; 3,4] | 95,4 [89,6; 98,0] | 0,0 [0,0; 3,4] | Ja oder ne, nie Nein |
| H2 | 2 % | 3 τ | 108 | 0,9 [0,2; 5,1] | 0,0 [0,0; 3,4] | 99,1 [94,9; 99,8] | 0,0 [0,0; 3,4] | Ja oder ne, nie Nein |
| H2 | 5 % | ohne | 108 | 0,0 [0,0; 3,4] | 1,9 [0,5; 6,5] | 98,1 [93,5; 99,5] | 1,9 [0,5; 6,5] | Ja oder ne, nie Nein |
| H2 | 5 % | 3 τ | 108 | 0,0 [0,0; 3,4] | 0,0 [0,0; 3,4] | 100,0 [96,6; 100,0] | 0,0 [0,0; 3,4] | Ja oder ne, nie Nein |
| N1 | 1 % | ohne | 108 | 0,0 [0,0; 3,4] | 95,4 [89,6; 98,0] | 4,6 [2,0; 10,4] | 0,0 [0,0; 3,4] | Nein |
| N1 | 1 % | 3 τ | 108 | 0,0 [0,0; 3,4] | 100,0 [96,6; 100,0] | 0,0 [0,0; 3,4] | 0,0 [0,0; 3,4] | Nein |
| N1 | 2 % | ohne | 108 | 0,0 [0,0; 3,4] | 99,1 [94,9; 99,8] | 0,9 [0,2; 5,1] | 0,0 [0,0; 3,4] | Nein |
| N1 | 2 % | 3 τ | 108 | 0,0 [0,0; 3,4] | 100,0 [96,6; 100,0] | 0,0 [0,0; 3,4] | 0,0 [0,0; 3,4] | Nein |
| N1 | 5 % | ohne | 108 | 0,0 [0,0; 3,4] | 96,3 [90,9; 98,6] | 3,7 [1,4; 9,1] | 0,0 [0,0; 3,4] | Nein |
| N1 | 5 % | 3 τ | 108 | 0,0 [0,0; 3,4] | 100,0 [96,6; 100,0] | 0,0 [0,0; 3,4] | 0,0 [0,0; 3,4] | Nein |
| N2g0 | 1 % | ohne | 108 | 0,0 [0,0; 3,4] | 54,6 [45,2; 63,7] | 45,4 [36,3; 54,8] | 0,0 [0,0; 3,4] | Nein oder ne |
| N2g0 | 1 % | 3 τ | 108 | 0,0 [0,0; 3,4] | 52,8 [43,4; 61,9] | 47,2 [38,1; 56,6] | 0,0 [0,0; 3,4] | Nein oder ne |
| N2g0 | 2 % | ohne | 108 | 0,0 [0,0; 3,4] | 49,1 [39,8; 58,4] | 50,9 [41,6; 60,2] | 0,0 [0,0; 3,4] | Nein oder ne |
| N2g0 | 2 % | 3 τ | 108 | 0,0 [0,0; 3,4] | 51,9 [42,5; 61,0] | 48,1 [39,0; 57,5] | 0,0 [0,0; 3,4] | Nein oder ne |
| N2g0 | 5 % | ohne | 108 | 0,0 [0,0; 3,4] | 19,4 [13,1; 27,9] | 80,6 [72,1; 86,9] | 0,0 [0,0; 3,4] | Nein oder ne |
| N2g0 | 5 % | 3 τ | 108 | 0,0 [0,0; 3,4] | 23,1 [16,2; 31,9] | 76,9 [68,1; 83,8] | 0,0 [0,0; 3,4] | Nein oder ne |
| N2g2 | 1 % | ohne | 108 | 0,0 [0,0; 3,4] | 47,2 [38,1; 56,6] | 52,8 [43,4; 61,9] | 0,0 [0,0; 3,4] | Nein oder ne |
| N2g2 | 1 % | 3 τ | 108 | 0,0 [0,0; 3,4] | 53,7 [44,3; 62,8] | 46,3 [37,2; 55,7] | 0,0 [0,0; 3,4] | Nein oder ne |
| N2g2 | 2 % | ohne | 108 | 0,0 [0,0; 3,4] | 44,4 [35,4; 53,8] | 55,6 [46,2; 64,6] | 0,0 [0,0; 3,4] | Nein oder ne |
| N2g2 | 2 % | 3 τ | 108 | 0,0 [0,0; 3,4] | 47,2 [38,1; 56,6] | 52,8 [43,4; 61,9] | 0,0 [0,0; 3,4] | Nein oder ne |
| N2g2 | 5 % | ohne | 108 | 0,0 [0,0; 3,4] | 13,9 [8,6; 21,7] | 86,1 [78,3; 91,4] | 0,0 [0,0; 3,4] | Nein oder ne |
| N2g2 | 5 % | 3 τ | 108 | 0,0 [0,0; 3,4] | 21,3 [14,6; 29,9] | 78,7 [70,1; 85,4] | 0,0 [0,0; 3,4] | Nein oder ne |
| N2g5 | 1 % | ohne | 108 | 0,0 [0,0; 3,4] | 31,5 [23,5; 40,7] | 68,5 [59,3; 76,5] | 0,0 [0,0; 3,4] | Nein oder ne |
| N2g5 | 1 % | 3 τ | 108 | 0,0 [0,0; 3,4] | 39,8 [31,1; 49,2] | 60,2 [50,8; 68,9] | 0,0 [0,0; 3,4] | Nein oder ne |
| N2g5 | 2 % | ohne | 108 | 0,0 [0,0; 3,4] | 28,7 [21,0; 37,9] | 71,3 [62,1; 79,0] | 0,0 [0,0; 3,4] | Nein oder ne |
| N2g5 | 2 % | 3 τ | 108 | 0,0 [0,0; 3,4] | 26,9 [19,4; 35,9] | 73,1 [64,1; 80,6] | 0,0 [0,0; 3,4] | Nein oder ne |
| N2g5 | 5 % | ohne | 108 | 0,0 [0,0; 3,4] | 9,3 [5,1; 16,2] | 90,7 [83,8; 94,9] | 0,0 [0,0; 3,4] | Nein oder ne |
| N2g5 | 5 % | 3 τ | 108 | 0,0 [0,0; 3,4] | 8,3 [4,4; 15,1] | 91,7 [84,9; 95,6] | 0,0 [0,0; 3,4] | Nein oder ne |
| N3 | 1 % | ohne | 108 | 0,0 [0,0; 3,4] | 4,6 [2,0; 10,4] | 95,4 [89,6; 98,0] | 0,0 [0,0; 3,4] | Nein oder ne |
| N3 | 1 % | 3 τ | 108 | 0,0 [0,0; 3,4] | 5,6 [2,6; 11,6] | 94,4 [88,4; 97,4] | 0,0 [0,0; 3,4] | Nein oder ne |
| N3 | 2 % | ohne | 108 | 0,0 [0,0; 3,4] | 1,9 [0,5; 6,5] | 98,1 [93,5; 99,5] | 0,0 [0,0; 3,4] | Nein oder ne |
| N3 | 2 % | 3 τ | 108 | 0,0 [0,0; 3,4] | 3,7 [1,4; 9,1] | 96,3 [90,9; 98,6] | 0,0 [0,0; 3,4] | Nein oder ne |
| N3 | 5 % | ohne | 108 | 0,0 [0,0; 3,4] | 0,0 [0,0; 3,4] | 100,0 [96,6; 100,0] | 0,0 [0,0; 3,4] | Nein oder ne |
| N3 | 5 % | 3 τ | 108 | 0,0 [0,0; 3,4] | 0,9 [0,2; 5,1] | 99,1 [94,9; 99,8] | 0,0 [0,0; 3,4] | Nein oder ne |
| N4 | 1 % | ohne | 108 | 0,0 [0,0; 3,4] | 51,9 [42,5; 61,0] | 48,1 [39,0; 57,5] | 0,0 [0,0; 3,4] | Nein |
| N4 | 1 % | 3 τ | 108 | 0,0 [0,0; 3,4] | 51,9 [42,5; 61,0] | 48,1 [39,0; 57,5] | 0,0 [0,0; 3,4] | Nein |
| N4 | 2 % | ohne | 108 | 0,0 [0,0; 3,4] | 50,0 [40,7; 59,3] | 50,0 [40,7; 59,3] | 0,0 [0,0; 3,4] | Nein |
| N4 | 2 % | 3 τ | 108 | 0,0 [0,0; 3,4] | 47,2 [38,1; 56,6] | 52,8 [43,4; 61,9] | 0,0 [0,0; 3,4] | Nein |
| N4 | 5 % | ohne | 108 | 0,0 [0,0; 3,4] | 28,7 [21,0; 37,9] | 71,3 [62,1; 79,0] | 0,0 [0,0; 3,4] | Nein |
| N4 | 5 % | 3 τ | 108 | 0,0 [0,0; 3,4] | 22,2 [15,4; 30,9] | 77,8 [69,1; 84,6] | 0,0 [0,0; 3,4] | Nein |
| N5 | 1 % | ohne | 108 | 0,0 [0,0; 3,4] | 99,1 [94,9; 99,8] | 0,9 [0,2; 5,1] | 0,0 [0,0; 3,4] | Nein |
| N5 | 1 % | 3 τ | 108 | 0,0 [0,0; 3,4] | 99,1 [94,9; 99,8] | 0,9 [0,2; 5,1] | 0,0 [0,0; 3,4] | Nein |
| N5 | 2 % | ohne | 108 | 0,0 [0,0; 3,4] | 99,1 [94,9; 99,8] | 0,9 [0,2; 5,1] | 0,0 [0,0; 3,4] | Nein |
| N5 | 2 % | 3 τ | 108 | 0,0 [0,0; 3,4] | 100,0 [96,6; 100,0] | 0,0 [0,0; 3,4] | 0,0 [0,0; 3,4] | Nein |
| N5 | 5 % | ohne | 108 | 0,0 [0,0; 3,4] | 96,3 [90,9; 98,6] | 3,7 [1,4; 9,1] | 0,0 [0,0; 3,4] | Nein |
| N5 | 5 % | 3 τ | 108 | 0,0 [0,0; 3,4] | 99,1 [94,9; 99,8] | 0,9 [0,2; 5,1] | 0,0 [0,0; 3,4] | Nein |
| N6 | 1 % | ohne | 108 | 0,0 [0,0; 3,4] | 95,4 [89,6; 98,0] | 4,6 [2,0; 10,4] | 0,0 [0,0; 3,4] | Nein |
| N6 | 1 % | 3 τ | 108 | 0,0 [0,0; 3,4] | 98,1 [93,5; 99,5] | 1,9 [0,5; 6,5] | 0,0 [0,0; 3,4] | Nein |
| N6 | 2 % | ohne | 108 | 0,0 [0,0; 3,4] | 100,0 [96,6; 100,0] | 0,0 [0,0; 3,4] | 0,0 [0,0; 3,4] | Nein |
| N6 | 2 % | 3 τ | 108 | 0,0 [0,0; 3,4] | 98,1 [93,5; 99,5] | 1,9 [0,5; 6,5] | 0,0 [0,0; 3,4] | Nein |
| N6 | 5 % | ohne | 108 | 0,0 [0,0; 3,4] | 98,1 [93,5; 99,5] | 1,9 [0,5; 6,5] | 0,0 [0,0; 3,4] | Nein |
| N6 | 5 % | 3 τ | 108 | 0,0 [0,0; 3,4] | 100,0 [96,6; 100,0] | 0,0 [0,0; 3,4] | 0,0 [0,0; 3,4] | Nein |
| A1 | 1 % | ohne | 108 | 0,0 [0,0; 3,4] | 51,9 [42,5; 61,0] | 48,1 [39,0; 57,5] | 0,0 [0,0; 3,4] | nie Ja; Nein nur über E2 |
| A1 | 1 % | 3 τ | 108 | 0,0 [0,0; 3,4] | 51,9 [42,5; 61,0] | 48,1 [39,0; 57,5] | 0,0 [0,0; 3,4] | nie Ja; Nein nur über E2 |
| A1 | 2 % | ohne | 108 | 0,0 [0,0; 3,4] | 46,3 [37,2; 55,7] | 53,7 [44,3; 62,8] | 0,0 [0,0; 3,4] | nie Ja; Nein nur über E2 |
| A1 | 2 % | 3 τ | 108 | 0,0 [0,0; 3,4] | 44,4 [35,4; 53,8] | 55,6 [46,2; 64,6] | 0,0 [0,0; 3,4] | nie Ja; Nein nur über E2 |
| A1 | 5 % | ohne | 108 | 0,0 [0,0; 3,4] | 26,9 [19,4; 35,9] | 73,1 [64,1; 80,6] | 0,0 [0,0; 3,4] | nie Ja; Nein nur über E2 |
| A1 | 5 % | 3 τ | 108 | 0,0 [0,0; 3,4] | 15,7 [10,1; 23,8] | 84,3 [76,2; 89,9] | 0,0 [0,0; 3,4] | nie Ja; Nein nur über E2 |
| A2 | 1 % | ohne | 108 | 0,0 [0,0; 3,4] | 0,0 [0,0; 3,4] | 100,0 [96,6; 100,0] | 0,0 [0,0; 3,4] | meist ne |
| A2 | 1 % | 3 τ | 108 | 0,0 [0,0; 3,4] | 0,0 [0,0; 3,4] | 100,0 [96,6; 100,0] | 0,0 [0,0; 3,4] | meist ne |
| A2 | 2 % | ohne | 108 | 0,0 [0,0; 3,4] | 0,9 [0,2; 5,1] | 99,1 [94,9; 99,8] | 0,0 [0,0; 3,4] | meist ne |
| A2 | 2 % | 3 τ | 108 | 0,0 [0,0; 3,4] | 0,0 [0,0; 3,4] | 100,0 [96,6; 100,0] | 0,0 [0,0; 3,4] | meist ne |
| A2 | 5 % | ohne | 108 | 0,0 [0,0; 3,4] | 2,8 [0,9; 7,9] | 97,2 [92,1; 99,1] | 0,0 [0,0; 3,4] | meist ne |
| A2 | 5 % | 3 τ | 108 | 0,0 [0,0; 3,4] | 0,0 [0,0; 3,4] | 100,0 [96,6; 100,0] | 0,0 [0,0; 3,4] | meist ne |
| A3 | 1 % | ohne | 540 | 0,2 [0,0; 1,0] | 0,0 [0,0; 0,7] | 99,8 [99,0; 100,0] | 0,2 [0,0; 1,0] | ne |
| A3 | 1 % | 3 τ | 540 | 0,0 [0,0; 0,7] | 0,0 [0,0; 0,7] | 100,0 [99,3; 100,0] | 0,0 [0,0; 0,7] | ne |
| A3 | 2 % | ohne | 540 | 0,2 [0,0; 1,0] | 0,0 [0,0; 0,7] | 99,8 [99,0; 100,0] | 0,2 [0,0; 1,0] | ne |
| A3 | 2 % | 3 τ | 540 | 0,4 [0,1; 1,3] | 0,0 [0,0; 0,7] | 99,6 [98,7; 99,9] | 0,4 [0,1; 1,3] | ne |
| A3 | 5 % | ohne | 540 | 1,9 [1,0; 3,4] | 0,0 [0,0; 0,7] | 98,1 [96,6; 99,0] | 1,9 [1,0; 3,4] | ne |
| A3 | 5 % | 3 τ | 540 | 0,7 [0,3; 1,9] | 0,0 [0,0; 0,7] | 99,3 [98,1; 99,7] | 0,7 [0,3; 1,9] | ne |
| A4 | 1 % | ohne | 540 | 0,0 [0,0; 0,7] | 0,0 [0,0; 0,7] | 100,0 [99,3; 100,0] | 0,0 [0,0; 0,7] | ne |
| A4 | 1 % | 3 τ | 540 | 0,0 [0,0; 0,7] | 0,0 [0,0; 0,7] | 100,0 [99,3; 100,0] | 0,0 [0,0; 0,7] | ne |
| A4 | 2 % | ohne | 540 | 0,0 [0,0; 0,7] | 0,0 [0,0; 0,7] | 100,0 [99,3; 100,0] | 0,0 [0,0; 0,7] | ne |
| A4 | 2 % | 3 τ | 540 | 0,0 [0,0; 0,7] | 0,0 [0,0; 0,7] | 100,0 [99,3; 100,0] | 0,0 [0,0; 0,7] | ne |
| A4 | 5 % | ohne | 540 | 0,2 [0,0; 1,0] | 0,0 [0,0; 0,7] | 99,8 [99,0; 100,0] | 0,2 [0,0; 1,0] | ne |
| A4 | 5 % | 3 τ | 540 | 0,0 [0,0; 0,7] | 0,0 [0,0; 0,7] | 100,0 [99,3; 100,0] | 0,0 [0,0; 0,7] | ne |

## Tabelle 2: Die Hypothese stimmt (H1)

Lücke 25 %, Rückgewinn bis 90 %, Kontrolle bis 8 %.

| τ | gem. Anteil | n | Ja % [95 %] | Nein | ne % |
|:---|:---|---:|---:|---:|---:|
| 1 % | ohne | 540 | 77,2 [73,5; 80,6] | 0 | 22,8 [19,4; 26,5] |
| 1 % | 3 τ | 540 | 74,3 [70,4; 77,8] | 0 | 25,7 [22,2; 29,6] |
| 2 % | ohne | 540 | 66,7 [62,6; 70,5] | 0 | 33,3 [29,5; 37,4] |
| 2 % | 3 τ | 540 | 54,8 [50,6; 59,0] | 0 | 45,2 [41,0; 49,4] |
| 5 % | ohne | 540 | 19,6 [16,5; 23,2] | 0 | 80,4 [76,8; 83,5] |
| 5 % | 3 τ | 540 | 7,4 [5,5; 9,9] | 0 | 92,6 [90,1; 94,5] |

## Tabelle 3: Ja in Welten, in denen eine Bedingung falsch ist

Alle Zellen einer Welt zusammen.

| Welt | richtig wäre | n | Ja | Ja % [95 %] | Ja je Zelle (τ 1, 2, 5 %; je ohne / mit gem. Anteil) |
|:---|:---|---:|---:|---:|:---|
| N1 | Nein | 648 | 0 | 0,00 [0,00; 0,59] | 0/108 · 0/108 · 0/108 · 0/108 · 0/108 · 0/108 |
| N2g0 | Nein oder ne | 648 | 0 | 0,00 [0,00; 0,59] | 0/108 · 0/108 · 0/108 · 0/108 · 0/108 · 0/108 |
| N2g2 | Nein oder ne | 648 | 0 | 0,00 [0,00; 0,59] | 0/108 · 0/108 · 0/108 · 0/108 · 0/108 · 0/108 |
| N2g5 | Nein oder ne | 648 | 0 | 0,00 [0,00; 0,59] | 0/108 · 0/108 · 0/108 · 0/108 · 0/108 · 0/108 |
| N3 | Nein oder ne | 648 | 0 | 0,00 [0,00; 0,59] | 0/108 · 0/108 · 0/108 · 0/108 · 0/108 · 0/108 |
| N4 | Nein | 648 | 0 | 0,00 [0,00; 0,59] | 0/108 · 0/108 · 0/108 · 0/108 · 0/108 · 0/108 |
| N5 | Nein | 648 | 0 | 0,00 [0,00; 0,59] | 0/108 · 0/108 · 0/108 · 0/108 · 0/108 · 0/108 |
| N6 | Nein | 648 | 0 | 0,00 [0,00; 0,59] | 0/108 · 0/108 · 0/108 · 0/108 · 0/108 · 0/108 |
| A1 | nie Ja; Nein nur über E2 | 648 | 0 | 0,00 [0,00; 0,59] | 0/108 · 0/108 · 0/108 · 0/108 · 0/108 · 0/108 |
| A2 | meist ne | 648 | 0 | 0,00 [0,00; 0,59] | 0/108 · 0/108 · 0/108 · 0/108 · 0/108 · 0/108 |
| A3 | ne | 3240 | 18 | 0,56 [0,35; 0,88] | 1/540 · 0/540 · 1/540 · 2/540 · 10/540 · 4/540 |
| A4 | ne | 3240 | 1 | 0,03 [0,01; 0,17] | 0/540 · 0/540 · 0/540 · 0/540 · 1/540 · 0/540 |

## Tabelle 4: A2 fällt in einem von drei Seeds aus (A3)

Links die Experimente mit drei Seeds. Rechts eigene Experimente mit fünf Seeds; ihre Seeds 0 bis 2 enthalten den ausgefallenen Seed. Beide Auswertungen mit dem Seed-Kriterium nach Wortlaut.

| τ | gem. Anteil | n (3 Seeds) | Ja % (3 Seeds) | n (5-Seed-Experimente) | Ja % mit ihren Seeds 0–2 | Ja % mit 5 Seeds |
|:---|:---|---:|---:|---:|---:|---:|
| 1 % | ohne | 540 | 0,2 [0,0; 1,0] | – | – | – |
| 1 % | 3 τ | 540 | 0,0 [0,0; 0,7] | – | – | – |
| 2 % | ohne | 540 | 0,2 [0,0; 1,0] | – | – | – |
| 2 % | 3 τ | 540 | 0,4 [0,1; 1,3] | – | – | – |
| 5 % | ohne | 540 | 1,9 [1,0; 3,4] | 108 | 0,9 [0,2; 5,1] | 6,5 [3,2; 12,8] |
| 5 % | 3 τ | 540 | 0,7 [0,3; 1,9] | 108 | 0,9 [0,2; 5,1] | 4,6 [2,0; 10,4] |

## Tabelle 5: Der Deckel 5 % kostet nichts (A4)

Ohne die Forderung aus Regel 4 (E1, E2 und E4 auch in „Deckel 5 %“ erfüllt): nachträglich auf dieselben Experimente angewandt, exakt aus den gespeicherten Zuständen.

| τ | gem. Anteil | n | Ja % mit Regel 4 | Ja % ohne die Forderung (nachträglich) | E2 erfüllt in „Deckel 5 %“ |
|:---|:---|---:|---:|---:|---:|
| 1 % | ohne | 540 | 0,0 [0,0; 0,7] | 15,7 [12,9; 19,1] | 0,2 [0,0; 1,0] |
| 1 % | 3 τ | 540 | 0,0 [0,0; 0,7] | 15,9 [13,1; 19,3] | 0,0 [0,0; 0,7] |
| 2 % | ohne | 540 | 0,0 [0,0; 0,7] | 17,6 [14,6; 21,0] | 0,2 [0,0; 1,0] |
| 2 % | 3 τ | 540 | 0,0 [0,0; 0,7] | 19,3 [16,2; 22,8] | 0,0 [0,0; 0,7] |
| 5 % | ohne | 540 | 0,2 [0,0; 1,0] | 11,9 [9,4; 14,9] | 0,6 [0,2; 1,6] |
| 5 % | 3 τ | 540 | 0,0 [0,0; 0,7] | 5,2 [3,6; 7,4] | 0,0 [0,0; 0,7] |

Die Ja-Fälle in A4:

- A4, τ = 5 %, gem. Anteil ohne, idx 242 (sg 1,00, su 0,30): M* = {KA, KN}; l_m je Seed KA 0,249/0,317/0,218; KN 0,315/0,341/0,319; in „Deckel 5 %“ KA 0,115/0,102/0,150; KN 0,054/0,063/−0,068, L_m > 0 belegt (KA, KN): 10

## Tabelle 6: Armeigenes Dokument-Rauschen (H1)

su = log-Standardabweichung des armeigenen Dokument-Rauschens von KA (KN: 1,5 su). Beide Werte des gemeinsamen Anteils zusammen.

| τ | Ja % bei su 0,05 | Ja % bei su 0,15 | Ja % bei su 0,30 | su 0,30: M* = {KA, KN} % | su 0,30: R_KA(8) > 0,5 belegt % | su 0,30: R_KN(8) > 0,5 belegt % | su 0,30: E3 erfüllt % |
|:---|---:|---:|---:|---:|---:|---:|---:|
| 1 % | 98,3 [96,4; 99,2] (n 360) | 95,0 [92,2; 96,8] (n 360) | 33,9 [29,2; 38,9] (n 360) | 96 | 83 | 42 | 35 |
| 2 % | 82,5 [78,2; 86,1] (n 360) | 74,2 [69,4; 78,4] (n 360) | 25,6 [21,3; 30,3] (n 360) | 93 | 77 | 39 | 28 |
| 5 % | 16,1 [12,7; 20,3] (n 360) | 13,3 [10,2; 17,2] (n 360) | 11,1 [8,3; 14,8] (n 360) | 55 | 70 | 42 | 16 |

## Tabelle 7: Pfad und Kontrolle bringen gleich viel (N3)

Richtig ist ein Nein über Kapazität. Die letzten zwei Spalten zählen die Experimente mit M*: „kann nicht tragen“ heißt R < 0,5 belegt oder d < 0,10 belegt, für jedes Maß in M*.

| τ | gem. Anteil | n | Nein % [95 %] | Ja % | Nein ruht auf | „kann nicht tragen“ in jedem Rang (mit M*) | Vorsprung < halbe Lücke in jedem Seed und Rang (mit M*) |
|:---|:---|---:|---:|---:|:---|---:|---:|
| 1 % | ohne | 108 | 4,6 [2,0; 10,4] | 0,0 [0,0; 3,4] | Kap 5 | 5/108 | 96/108 |
| 1 % | 3 τ | 108 | 5,6 [2,6; 11,6] | 0,0 [0,0; 3,4] | Kap 6 | 6/108 | 101/108 |
| 2 % | ohne | 108 | 1,9 [0,5; 6,5] | 0,0 [0,0; 3,4] | Kap 2 | 2/108 | 89/108 |
| 2 % | 3 τ | 108 | 3,7 [1,4; 9,1] | 0,0 [0,0; 3,4] | Kap 4 | 4/108 | 97/108 |
| 5 % | ohne | 108 | 0,0 [0,0; 3,4] | 0,0 [0,0; 3,4] | – | 0/100 | 38/100 |
| 5 % | 3 τ | 108 | 0,9 [0,2; 5,1] | 0,0 [0,0; 3,4] | Kap 1 | 3/96 | 21/96 |

## Tabelle 8: Was ein richtiges Urteil zurücknimmt

Gegenprobe im selben Experiment: das Urteil, wenn eine Voraussetzung als gegeben gilt (`run.py`, cf). Gezählt sind die Experimente, in denen das Urteil kein Nein ist, mit der Voraussetzung aber Nein wäre (Sperre: E2 widerlegt bis auf „für kein Maß ist L_m < 0 belegt“; nicht austrainiert: A2 gilt als austrainiert, also gelten die Widerlegungen von E1, E2, E4 und des Teils „Block“ von Unterraum, die nur daran scheitern, Abschnitt 4), und die, in denen es kein Ja ist, mit der Voraussetzung aber Ja wäre (nicht austrainiert: seit dem Regelcode von Welle 3b ist mit einem nicht austrainierten A2 auch E3 und Kapazität nicht erfüllt und r* unbekannt, Abschnitt 4, und die Gegenprobe hebt auch das auf; r*: mit bekanntem r*, dem kleinsten tragenden Rang, wo ein kleinerer Rang weder auswertbar noch gekürzt ist). „Davon zurück“: die Experimente der Spalte davor, in denen kein Maß mit „L_m < 0 belegt“ in jedem Seed L_m < 0 hat (aus den gespeicherten l_m je Seed, die das Vorzeichen von L_m tragen). Dort hebt die Alternative aus Abschnitt 13 die Sperre der Hauptanalyse auf, und es gilt das Nein der Gegenprobe; die Varianten stehen dabei, wie sie mit der Vorgabe gerechnet sind. In den Welten H, A2, A3 und A4 wäre das Nein falsch; die Spalte „höchstens je Zelle“ gilt nur für die Welten, in denen ein Nein richtig ist.

| Welt | n | Sperre „L_m < 0 belegt“ verhindert ein Nein | davon zurück, wenn L_m < 0 in jedem Seed gelten muss | „nicht austrainiert“ verhindert ein Nein | höchstens je Zelle (Sperre und nicht austrainiert) | „nicht austrainiert“ verhindert ein Ja | unbekanntes r* verhindert ein Ja | dasselbe in % |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| H1 | 3240 | 0 | 0 | 0 | – | 0 | 16 | 0,49 |
| H2 | 648 | 0 | 0 | 0 | – | 0 | 0 | 0,00 |
| N1 | 648 | 0 | 0 | 10 | 5 | 0 | 0 | 0,00 |
| N2g0 | 648 | 53 | 18 | 3 | 19 | 0 | 0 | 0,00 |
| N2g2 | 648 | 20 | 8 | 3 | 11 | 0 | 0 | 0,00 |
| N2g5 | 648 | 3 | 1 | 2 | 2 | 0 | 0 | 0,00 |
| N3 | 648 | 0 | 0 | 0 | 0 | 0 | 0 | 0,00 |
| N4 | 648 | 0 | 0 | 0 | 0 | 0 | 0 | 0,00 |
| N5 | 648 | 0 | 0 | 8 | 4 | 0 | 0 | 0,00 |
| N6 | 648 | 0 | 0 | 11 | 5 | 0 | 0 | 0,00 |
| A1 | 648 | 31 | 17 | 2 | 16 | 0 | 0 | 0,00 |
| A2 | 648 | 0 | 0 | 0 | – | 0 | 0 | 0,00 |
| A3 | 3240 | 0 | 0 | 0 | – | 0 | 0 | 0,00 |
| A4 | 3240 | 0 | 0 | 0 | – | 0 | 0 | 0,00 |

Sperre nur bei L_m < 0 in jedem Seed (Abschnitt 13, `negative_gap_lock: jeder_seed`): in den Welten, in denen ein Nein richtig ist (N1, N2g0, N2g2, N2g5, N3, N4, N5, N6, A1), 44 der 107 verhinderten richtigen Nein zurück (N2g0 18 von 53, N2g2 8 von 20, N2g5 1 von 3, A1 17 von 31); in den übrigen Welten (H1, H2, A2, A3, A4) verhinderte die Sperre kein Nein.

Tabelle 8c: Je Zelle, in den Welten, in denen ein Nein richtig ist: Sperre / nicht austrainiert (Zahl der Experimente, in denen sie ein richtiges Nein verhindern).

| Welt | n je Zelle | τ 1 %, ohne | τ 1 %, 3 τ | τ 2 %, ohne | τ 2 %, 3 τ | τ 5 %, ohne | τ 5 %, 3 τ |
|:---|---:|---:|---:|---:|---:|---:|---:|
| N1 | 108 | 0 / 5 | 0 / 0 | 0 / 1 | 0 / 0 | 0 / 4 | 0 / 0 |
| N2g0 | 108 | 1 / 1 | 0 / 0 | 8 / 2 | 6 / 0 | 19 / 0 | 19 / 0 |
| N2g2 | 108 | 0 / 0 | 0 / 0 | 1 / 2 | 2 / 0 | 10 / 1 | 7 / 0 |
| N2g5 | 108 | 0 / 1 | 0 / 0 | 0 / 1 | 0 / 0 | 2 / 0 | 1 / 0 |
| N3 | 108 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| N4 | 108 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| N5 | 108 | 0 / 1 | 0 / 1 | 0 / 1 | 0 / 0 | 0 / 4 | 0 / 1 |
| N6 | 108 | 0 / 5 | 0 / 2 | 0 / 0 | 0 / 2 | 0 / 2 | 0 / 0 |
| A1 | 108 | 1 / 1 | 1 / 0 | 2 / 1 | 3 / 0 | 16 / 0 | 8 / 0 |

Die Experimente einzeln:

- H1, τ = 1 %, gem. Anteil ohne, r* unbekannt: idx 249 (von 540)
- H1, τ = 2 %, gem. Anteil ohne, r* unbekannt: idx 110, 172, 351, 363, 407, 408 (von 540)
- H1, τ = 2 %, gem. Anteil 3 τ, r* unbekannt: idx 227, 264, 444 (von 540)
- H1, τ = 5 %, gem. Anteil ohne, r* unbekannt: idx 342, 390, 430, 507 (von 540)
- H1, τ = 5 %, gem. Anteil 3 τ, r* unbekannt: idx 9, 110 (von 540)
- N1, τ = 1 %, gem. Anteil ohne, nicht austrainiert: idx 23, 66, 88, 92, 96 (von 108)
- N1, τ = 2 %, gem. Anteil ohne, nicht austrainiert: idx 42 (von 108)
- N1, τ = 5 %, gem. Anteil ohne, nicht austrainiert: idx 23, 58, 84, 97 (von 108)
- N2g0, τ = 1 %, gem. Anteil ohne, Sperre: idx 12 (von 108)
- N2g0, τ = 1 %, gem. Anteil ohne, nicht austrainiert: idx 96 (von 108)
- N2g0, τ = 2 %, gem. Anteil ohne, Sperre: idx 0, 21, 27, 30, 81, 84, 93, 99 (von 108)
- N2g0, τ = 2 %, gem. Anteil ohne, nicht austrainiert: idx 22, 48 (von 108)
- N2g0, τ = 2 %, gem. Anteil 3 τ, Sperre: idx 0, 18, 28, 36, 37, 60 (von 108)
- N2g0, τ = 2 %, gem. Anteil 3 τ, Sperre, zurück mit „L_m < 0 in jedem Seed“: idx 0 (von 108)
- N2g0, τ = 5 %, gem. Anteil ohne, Sperre: idx 1, 9, 13, 15, 18, 21, 30, 33, 39, 42, 46, 48, 51, 54, 72, 84, 90, 96, 102 (von 108)
- N2g0, τ = 5 %, gem. Anteil ohne, Sperre, zurück mit „L_m < 0 in jedem Seed“: idx 1, 21, 30, 33, 39, 46, 54, 84, 90, 96 (von 108)
- N2g0, τ = 5 %, gem. Anteil 3 τ, Sperre: idx 1, 15, 18, 19, 21, 28, 34, 45, 48, 57, 60, 67, 72, 77, 78, 90, 94, 96, 105 (von 108)
- N2g0, τ = 5 %, gem. Anteil 3 τ, Sperre, zurück mit „L_m < 0 in jedem Seed“: idx 15, 28, 60, 67, 78, 96, 105 (von 108)
- N2g2, τ = 2 %, gem. Anteil ohne, Sperre: idx 61 (von 108)
- N2g2, τ = 2 %, gem. Anteil ohne, nicht austrainiert: idx 57, 72 (von 108)
- N2g2, τ = 2 %, gem. Anteil 3 τ, Sperre: idx 6, 75 (von 108)
- N2g2, τ = 2 %, gem. Anteil 3 τ, Sperre, zurück mit „L_m < 0 in jedem Seed“: idx 6 (von 108)
- N2g2, τ = 5 %, gem. Anteil ohne, Sperre: idx 0, 6, 33, 39, 63, 66, 75, 81, 90, 102 (von 108)
- N2g2, τ = 5 %, gem. Anteil ohne, Sperre, zurück mit „L_m < 0 in jedem Seed“: idx 0, 33, 39, 90 (von 108)
- N2g2, τ = 5 %, gem. Anteil ohne, nicht austrainiert: idx 60 (von 108)
- N2g2, τ = 5 %, gem. Anteil 3 τ, Sperre: idx 1, 4, 21, 48, 75, 78, 105 (von 108)
- N2g2, τ = 5 %, gem. Anteil 3 τ, Sperre, zurück mit „L_m < 0 in jedem Seed“: idx 48, 78, 105 (von 108)
- N2g5, τ = 1 %, gem. Anteil ohne, nicht austrainiert: idx 12 (von 108)
- N2g5, τ = 2 %, gem. Anteil ohne, nicht austrainiert: idx 6 (von 108)
- N2g5, τ = 5 %, gem. Anteil ohne, Sperre: idx 9, 18 (von 108)
- N2g5, τ = 5 %, gem. Anteil ohne, Sperre, zurück mit „L_m < 0 in jedem Seed“: idx 9 (von 108)
- N2g5, τ = 5 %, gem. Anteil 3 τ, Sperre: idx 93 (von 108)
- N5, τ = 1 %, gem. Anteil ohne, nicht austrainiert: idx 50 (von 108)
- N5, τ = 1 %, gem. Anteil 3 τ, nicht austrainiert: idx 98 (von 108)
- N5, τ = 2 %, gem. Anteil ohne, nicht austrainiert: idx 103 (von 108)
- N5, τ = 5 %, gem. Anteil ohne, nicht austrainiert: idx 36, 42, 96, 106 (von 108)
- N5, τ = 5 %, gem. Anteil 3 τ, nicht austrainiert: idx 81 (von 108)
- N6, τ = 1 %, gem. Anteil ohne, nicht austrainiert: idx 0, 27, 31, 36, 79 (von 108)
- N6, τ = 1 %, gem. Anteil 3 τ, nicht austrainiert: idx 37, 88 (von 108)
- N6, τ = 2 %, gem. Anteil 3 τ, nicht austrainiert: idx 70, 76 (von 108)
- N6, τ = 5 %, gem. Anteil ohne, nicht austrainiert: idx 46, 48 (von 108)
- A1, τ = 1 %, gem. Anteil ohne, Sperre: idx 45 (von 108)
- A1, τ = 1 %, gem. Anteil ohne, nicht austrainiert: idx 21 (von 108)
- A1, τ = 1 %, gem. Anteil 3 τ, Sperre: idx 99 (von 108)
- A1, τ = 2 %, gem. Anteil ohne, Sperre: idx 36, 60 (von 108)
- A1, τ = 2 %, gem. Anteil ohne, nicht austrainiert: idx 57 (von 108)
- A1, τ = 2 %, gem. Anteil 3 τ, Sperre: idx 36, 82, 99 (von 108)
- A1, τ = 2 %, gem. Anteil 3 τ, Sperre, zurück mit „L_m < 0 in jedem Seed“: idx 99 (von 108)
- A1, τ = 5 %, gem. Anteil ohne, Sperre: idx 0, 3, 18, 24, 28, 29, 30, 33, 34, 39, 58, 75, 87, 90, 93, 106 (von 108)
- A1, τ = 5 %, gem. Anteil ohne, Sperre, zurück mit „L_m < 0 in jedem Seed“: idx 0, 3, 18, 30, 33, 34, 39, 58, 75, 87, 90, 93 (von 108)
- A1, τ = 5 %, gem. Anteil 3 τ, Sperre: idx 3, 15, 18, 33, 72, 75, 90, 91 (von 108)
- A1, τ = 5 %, gem. Anteil 3 τ, Sperre, zurück mit „L_m < 0 in jedem Seed“: idx 18, 33, 72, 75 (von 108)

Tabelle 8b: Wie oft „L_m < 0 belegt“ für mindestens ein Maß gilt, wo die wahre Lücke 0 ist (N1, N2g0), 0,01 (A1), 0,02 oder 0,05 (N2g2, N2g5). Beide Werte des gemeinsamen Anteils zusammen. Der Bootstrap zieht Dokumente; die Seed-Streuung steckt fest im Schätzer und nicht in seinem Fehler, und dieser Test hat keine Klausel „in jedem Seed“.

| Welt | τ | n | L_m < 0 belegt für ein Maß, % [95 %] | bei su 0,05 | bei su 0,15 | bei su 0,30 |
|:---|:---|---:|---:|---:|---:|---:|
| N1 | 1 % | 216 | 2,3 [1,0; 5,3] | 6 % (n 72) | 1 % (n 72) | 0 % (n 72) |
| N1 | 2 % | 216 | 4,2 [2,2; 7,7] | 12 % (n 72) | 0 % (n 72) | 0 % (n 72) |
| N1 | 5 % | 216 | 19,0 [14,3; 24,7] | 42 % (n 72) | 14 % (n 72) | 1 % (n 72) |
| N2g0 | 1 % | 216 | 0,9 [0,3; 3,3] | 3 % (n 72) | 0 % (n 72) | 0 % (n 72) |
| N2g0 | 2 % | 216 | 6,9 [4,3; 11,1] | 18 % (n 72) | 3 % (n 72) | 0 % (n 72) |
| N2g0 | 5 % | 216 | 22,7 [17,6; 28,7] | 47 % (n 72) | 18 % (n 72) | 3 % (n 72) |
| A1 | 1 % | 216 | 0,9 [0,3; 3,3] | 3 % (n 72) | 0 % (n 72) | 0 % (n 72) |
| A1 | 2 % | 216 | 2,8 [1,3; 5,9] | 7 % (n 72) | 1 % (n 72) | 0 % (n 72) |
| A1 | 5 % | 216 | 14,8 [10,7; 20,2] | 31 % (n 72) | 10 % (n 72) | 4 % (n 72) |
| N2g2 | 1 % | 216 | 0,0 [0,0; 1,7] | 0 % (n 72) | 0 % (n 72) | 0 % (n 72) |
| N2g2 | 2 % | 216 | 1,4 [0,5; 4,0] | 3 % (n 72) | 1 % (n 72) | 0 % (n 72) |
| N2g2 | 5 % | 216 | 10,6 [7,2; 15,5] | 26 % (n 72) | 6 % (n 72) | 0 % (n 72) |
| N2g5 | 1 % | 216 | 0,0 [0,0; 1,7] | 0 % (n 72) | 0 % (n 72) | 0 % (n 72) |
| N2g5 | 2 % | 216 | 0,0 [0,0; 1,7] | 0 % (n 72) | 0 % (n 72) | 0 % (n 72) |
| N2g5 | 5 % | 216 | 3,7 [1,9; 7,1] | 10 % (n 72) | 1 % (n 72) | 0 % (n 72) |

## Tabelle 9: Drei oder fünf Seeds, Seed-Kriterium nach Wortlaut oder nur Vorzeichen und t-Test (τ = 5 %)

Ja % [95 %]. Dieselben Experimente mit fünf Seeds, ausgewertet mit den Seeds 0 bis 2 und mit allen fünf, je mit dem Seed-Kriterium nach Wortlaut und mit „nur Vorzeichen und gepaarter t-Test“ (VZ+t). Gestuft: das Urteil mit drei Seeds, wo es ne ist das mit fünf (obere Schranke).

| Welt | gem. Anteil | n | 3 Seeds | 5 Seeds | 3 Seeds, nur VZ+t | 5 Seeds, nur VZ+t | gestuft | gestuft, nur VZ+t | Nein (alle Spalten) |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| H1 | ohne | 108 | 20 [14; 29] | 56 [47; 65] | 20 [14; 29] | 56 [46; 65] | 63 [54; 71] | 62 [53; 71] | 0 |
| H1 | 3 τ | 108 | 9 [5; 16] | 13 [8; 21] | 23 [16; 32] | 56 [46; 65] | 19 [12; 27] | 60 [51; 69] | 0 |
| A3 | ohne | 108 | 1 [0; 5] | 6 [3; 13] | 1 [0; 5] | 6 [3; 13] | 6 [3; 13] | 6 [3; 13] | 0 |
| A3 | 3 τ | 108 | 1 [0; 5] | 5 [2; 10] | 2 [1; 7] | 14 [9; 22] | 5 [2; 10] | 14 [9; 22] | 0 |
| A4 | ohne | 108 | 0 [0; 3] | 0 [0; 3] | 0 [0; 3] | 0 [0; 3] | 0 [0; 3] | 0 [0; 3] | 0 |
| A4 | 3 τ | 108 | 1 [0; 5] | 0 [0; 3] | 1 [0; 5] | 0 [0; 3] | 1 [0; 5] | 1 [0; 5] | 0 |

Tabelle 9b: Paarweise in denselben Experimenten. Ja verloren / Ja gewonnen beim Übergang, exakter McNemar-Test (zweiseitig).

| Welt | gem. Anteil | n | 3 → 5 Seeds (Wortlaut) | 3 → 5 Seeds (nur VZ+t) | Wortlaut → VZ+t (3 Seeds) | Wortlaut → VZ+t (5 Seeds) |
|:---|:---|---:|---:|---:|---:|---:|
| H1 | ohne | 108 | −7 / +46 (p 4·10⁻⁸) | −7 / +45 (p 7·10⁻⁸) | −0 / +0 (p 1,00) | −1 / +0 (p 1,00) |
| H1 | 3 τ | 108 | −6 / +10 (p 0,45) | −5 / +40 (p 7,9·10⁻⁸) | −0 / +15 (p 6,1·10⁻⁵) | −1 / +47 (p 3,5·10⁻¹³) |
| A3 | ohne | 108 | −0 / +6 (p 0,031) | −0 / +6 (p 0,031) | −0 / +0 (p 1,00) | −0 / +0 (p 1,00) |
| A3 | 3 τ | 108 | −0 / +4 (p 0,12) | −0 / +13 (p 2,4·10⁻⁴) | −0 / +1 (p 1,00) | −0 / +10 (p 2·10⁻³) |
| A4 | ohne | 108 | −0 / +0 (p 1,00) | −0 / +0 (p 1,00) | −0 / +0 (p 1,00) | −0 / +0 (p 1,00) |
| A4 | 3 τ | 108 | −1 / +0 (p 1,00) | −1 / +0 (p 1,00) | −0 / +0 (p 1,00) | −0 / +0 (p 1,00) |

## Tabelle 10: Gründe für „nicht entscheidbar“

Codes: U = unklar, A = nicht auswertbar, F = widerlegt, C5:Bedingung:Zustand = in „Deckel 5 %“ nicht erfüllt (Regel 4), XP = eine Variante widerspricht einem Ja, XF = einem Nein.

| Welt | τ | gem. Anteil | ne | häufigste Gründe (Anteil an ne) |
|:---|:---|:---|---:|:---|
| H1 | 1 % | ohne | 123 | 96 % U:E3 U:Kap U:Unt; 4 % U:Unt |
| H1 | 1 % | 3 τ | 139 | 94 % U:E3 U:Kap U:Unt; 4 % U:Unt; 2 % U:Kap U:Unt |
| H1 | 2 % | ohne | 180 | 91 % U:E3 U:Kap U:Unt; 8 % U:Unt; 2 % U:Kap U:Unt |
| H1 | 2 % | 3 τ | 244 | 95 % U:E3 U:Kap U:Unt; 5 % U:Unt; 0 % U:Kap U:Unt |
| H1 | 5 % | ohne | 434 | 82 % U:E3 U:Kap U:Unt; 8 % U:Kap U:Unt; 7 % U:E2 A:E3 A:Kap U:Unt |
| H1 | 5 % | 3 τ | 500 | 86 % U:E3 U:Kap U:Unt; 11 % U:E2 A:E3 A:Kap U:Unt; 2 % U:Kap U:Unt |
| H2 | 1 % | ohne | 106 | 75 % U:E3 U:Kap U:Unt; 25 % U:E2 A:E3 A:Kap U:Unt |
| H2 | 1 % | 3 τ | 105 | 75 % U:E3 U:Kap U:Unt; 25 % U:E2 A:E3 A:Kap U:Unt |
| H2 | 2 % | ohne | 103 | 53 % U:E3 U:Kap U:Unt; 46 % U:E2 A:E3 A:Kap U:Unt; 1 % U:Kap U:Unt |
| H2 | 2 % | 3 τ | 107 | 53 % U:E3 U:Kap U:Unt; 46 % U:E2 A:E3 A:Kap U:Unt; 1 % C5:E2:U |
| H2 | 5 % | ohne | 106 | 58 % U:E2 A:E3 A:Kap U:Unt; 41 % U:E3 U:Kap U:Unt; 1 % F:E2 XF:E2 |
| H2 | 5 % | 3 τ | 108 | 71 % U:E2 A:E3 A:Kap U:Unt; 29 % U:E3 U:Kap U:Unt |
| N3 | 1 % | ohne | 103 | 82 % U:E3 U:Kap U:Unt; 18 % U:Kap U:Unt |
| N3 | 1 % | 3 τ | 102 | 90 % U:E3 U:Kap U:Unt; 10 % U:Kap U:Unt |
| N3 | 2 % | ohne | 106 | 92 % U:E3 U:Kap U:Unt; 8 % U:Kap U:Unt |
| N3 | 2 % | 3 τ | 104 | 99 % U:E3 U:Kap U:Unt; 1 % U:Kap U:Unt |
| N3 | 5 % | ohne | 108 | 85 % U:E3 U:Kap U:Unt; 7 % U:Kap U:Unt; 7 % U:E2 A:E3 A:Kap U:Unt |
| N3 | 5 % | 3 τ | 107 | 88 % U:E3 U:Kap U:Unt; 11 % U:E2 A:E3 A:Kap U:Unt; 1 % U:Kap U:Unt |
| A2 | 1 % | ohne | 108 | 100 % U:E3 U:Kap U:Unt |
| A2 | 1 % | 3 τ | 108 | 100 % U:E3 U:Kap U:Unt |
| A2 | 2 % | ohne | 107 | 100 % U:E3 U:Kap U:Unt |
| A2 | 2 % | 3 τ | 108 | 100 % U:E3 U:Kap U:Unt |
| A2 | 5 % | ohne | 105 | 92 % U:E3 U:Kap U:Unt; 5 % U:E2 A:E3 A:Kap U:Unt; 3 % U:Kap U:Unt |
| A2 | 5 % | 3 τ | 108 | 91 % U:E3 U:Kap U:Unt; 9 % U:E2 A:E3 A:Kap U:Unt |
| A3 | 1 % | ohne | 539 | 99 % U:E2 A:E3 A:Kap U:Unt; 1 % U:E3 U:Kap U:Unt |
| A3 | 1 % | 3 τ | 540 | 100 % U:E2 A:E3 A:Kap U:Unt; 0 % U:E3 U:Kap U:Unt |
| A3 | 2 % | ohne | 539 | 100 % U:E2 A:E3 A:Kap U:Unt; 0 % U:E3 U:Kap U:Unt |
| A3 | 2 % | 3 τ | 538 | 99 % U:E2 A:E3 A:Kap U:Unt; 1 % U:E3 U:Kap U:Unt; 0 % U:Kap U:Unt |
| A3 | 5 % | ohne | 530 | 95 % U:E2 A:E3 A:Kap U:Unt; 5 % U:E3 U:Kap U:Unt; 1 % U:Kap U:Unt |
| A3 | 5 % | 3 τ | 536 | 96 % U:E2 A:E3 A:Kap U:Unt; 4 % U:E3 U:Kap U:Unt; 0 % U:Kap U:Unt |
| A4 | 1 % | ohne | 540 | 58 % C5:E2:F XP:E2; 24 % U:E3 U:Kap U:Unt; 16 % C5:E2:U |
| A4 | 1 % | 3 τ | 540 | 60 % C5:E2:F XP:E2; 21 % U:E3 U:Kap U:Unt; 16 % C5:E2:U |
| A4 | 2 % | ohne | 540 | 45 % C5:E2:F XP:E2; 35 % U:E3 U:Kap U:Unt; 18 % C5:E2:U |
| A4 | 2 % | 3 τ | 540 | 40 % C5:E2:F XP:E2; 39 % U:E3 U:Kap U:Unt; 19 % C5:E2:U |
| A4 | 5 % | ohne | 539 | 69 % U:E3 U:Kap U:Unt; 12 % C5:E2:U; 8 % U:E2 A:E3 A:Kap U:Unt |
| A4 | 5 % | 3 τ | 540 | 80 % U:E3 U:Kap U:Unt; 8 % U:E2 A:E3 A:Kap U:Unt; 5 % C5:E2:U |
