# Pseudo-Dauerfeuer · Vorhersagen vor der Messung

Für Pythia-70M-deduped und Pythia-160M-deduped. ΔBIC = BIC(1) − BIC(2)
für die Gaußmodelle von ln(K / Schichtmedian der Nicht-Dauerfeuer-Neuronen).
Bei ΔBIC > 10 gilt die Zuordnung des Zweikomponentenmodells, sonst der Median-Split.
„Schlägt alle“ verlangt einen strikt größeren Anstieg des Kopierverlusts als
bei jeder der 20 gleich großen, schichtgleichen Kontrollgruppen.
Die Zero-Ablation zählt für keine Vorhersage.

## V18 (Erik)

In mindestens einem der beiden Modelle zerfällt D nach Test A in zwei Gruppen
(ΔBIC > 10 zugunsten von 2 Komponenten). Die Mean-Ablation der hoch-K-Gruppe
erhöht den Kopierverlust stärker als jede der 20 Kontrollgruppen. Die der
niedrig-K-Gruppe tut das nicht. Alle drei Bedingungen müssen im selben Modell gelten.

## V19 (Claude, Gegenposition)

D ist homogen prim-artig. In beiden Modellen gilt: ΔBIC ≤ 10, der Median von
log(K / Schichtmedian) über D ist ≤ 0, und der Median von M über D ist größer
als der Median von M über die Kontrollen. Die Mean-Ablation von ganz D schlägt
beim Kopierverlust **nicht** alle 20 Kontrollen.

Beide Vorhersagen werden unabhängig bewertet. Beide können falsch sein.
