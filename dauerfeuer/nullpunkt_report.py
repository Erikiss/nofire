"""German report of the ablation experiment. No changes to the main verdict."""

from __future__ import annotations

from .entropie_report import CLASSES, _ci, _num, _table
from .nullpunkt_measure import BASE, GROUPS, SCALE, TEST
from .nullpunkt_stats import METRICS

NAMES = {"A2": "A2", "0": "Null", "1": "Mittelwert", "fit_KA": "KA-Fit", "fit_KN": "KN-Fit", "A3": "A3"}
CONTRASTS = {"outer_minus_inner": "Minimum außen − innen", "zero_minus_fit": "Null − Fit",
             "mean_minus_fit": "Mittelwert − Fit", "excess": "ΔS", "under_margin": "ΔU − ΔS/2",
             "tail_margin": "ΔT − ΔS/2", "median_advantage": "Median Null − Median Mittelwert",
             "positional": "ΔT positionell", "versus_mixed": "Vorsprung vor gemischt",
             "versus_content": "Vorsprung vor inhaltlich", "kn_reduction": "−ΔT bei KN"}


def _seed(key):
    return "Mittel" if key == "pooled" else key


def _predictions(lines, result):
    plan, results = result["plan"], result["results"]
    primary = results["pooled"]["predictions"]["all"]
    _table(lines, ["Frage", "Vorhersage", "Ergebnis"],
           [(name, text, primary[name]["status"]) for name, text in plan["predictions"].items()])
    lines.extend([plan["rules"]["basis"], ""])
    for v, item in primary.items():
        lines.extend([f"**{v}.** {plan['rules'][v]}", "",
                      " · ".join(f"{CONTRASTS[k]} {_ci(e)}" for k, e in item["contrasts"].items()), ""])
    lines.extend([f"SHA-256 des Vorhersageeintrags im Laufbuch `{result['plan_sha256']}`.", "",
                  "## Abgleich vor der Auswertung", "",
                  "Neu gemessener Schaden im Primärfenster. Die letzten beiden Spalten zeigen die größte "
                  "absolute Abweichung der KL vom Raster je Dokument, bei KA auch je Head.", ""])
    rows = []
    for seed, check in result["checks"].items():
        rows.append([seed, *[_num(check[m]["damage"][s]) for m in METRICS for s in ("0", "1")],
                     *[_num(check[m]["max_error"]) for m in METRICS]])
    _table(lines, ["Seed", "KA Null", "KA Mittelwert", "KN Null", "KN Mittelwert", "Fehler KA", "Fehler KN"], rows)
    lines.extend(["Der Abgleich mit dem Raster und den gerundeten Werten aus dem Befund ist bestanden. "
                  "Für KN zählt dort das Mittel der drei Seeds.", ""])


def _method(lines, result):
    meta, plan = result["inputs"], result["plan"]
    n, length = meta["documents"], meta["length"]
    lines.extend(["## Leseschlüssel und Annahmen", "",
                  f"{meta['model']}, Schicht {meta['layer']}, Fenster 0 mit {length} Tokens je Dokument. "
                  f"N1 und N3 nutzen alle {n} Dokumente. N2 passt auf den {(n + 1) // 2} geraden Zeilen "
                  f"ab 0 an und prüft auf den {n // 2} ungeraden. Die A2-Masken stammen fest aus dem "
                  "Hauptraster über alle Dokumente, die Mittelwerte aus dem getrennten Strom.", "",
                  "S = KL(nativ ‖ Eingriff) − KL(nativ ‖ A2) in Nat. Negatives S bedeutet eine Verbesserung. "
                  "KA mittelt die Heads der Klasse je Query. KN misst die nächste Vorhersage nach Austausch "
                  "nur dieser Heads, alle übrigen bleiben A2. Die KN-Wirkungen sind nicht additiv.", "",
                  "Je Head und Seite wird ein Vektor vor der Rotation eingesetzt. Zwei unabhängige "
                  "Anpassungen minimieren KA bzw. KN über alle Heads bei eingefrorenem Modell. "
                  "Konstante Key-Komponenten außerhalb der Rotation verschieben alle Logits einer Query "
                  "gleich und bleiben bei Adam auf dem Strommittel. "
                  "Gewählt wird die kleinste Trainings-KL aus Adam-Endstand, Null und Mittelwert. "
                  "Ein globales Minimum ist nicht garantiert.", "",
                  "Die Zeilen „Mittel“ mitteln dieselben Tokens über Seeds vor der Rangbildung. "
                  "Klammern geben 95-%-Intervalle an, bedingt auf die Fits. Bootstrap-Startwert "
                  f"{plan['bootstrap_seed']}. Anteile sind Brüche bei positivem Nenner. Ein Strich "
                  "steht für nicht schätzbare Größen.", ""])
    rows = []
    for seed, fits in result["fits"].items():
        for metric, fit in fits.items():
            rows.append([seed, metric, *[_num(fit["training_kl"][k]) for k in ("0", "1", "fit")],
                         {"fit": "Adam", "0": "Null", "1": "Mittelwert"}[fit["selected"]]])
    _table(lines, ["Seed", "Ziel", "KL Null", "KL Mittelwert", "KL Adam", "Gewählt"], rows)
    lines.extend(["**N3.** Je Key zerfällt die KL in nichtnegative Beiträge p·log(p/q) − p + q. "
                  "U summiert die Beiträge mit q < p. Für S werden KL und U der intakten A2 "
                  "jeweils abgezogen. Diese Differenzen können negativ sein, die zugehörigen Anteile "
                  "auch außerhalb von [0, 1] liegen. "
                  "T summiert die größten 1 % der Tokenwerte (Anzahl aufgerundet) und teilt durch die "
                  "Zahl aller Tokens. Δ ist stets Mittelwert minus Null. Für ΔT wird jede Stufe in "
                  "jeder Ziehung neu sortiert. Als Zusatzkontrolle sortiert T(Δ) die paarweisen "
                  "Differenzen je Token. V4 prüft den Zuwachs von T bei KN. "
                  "Auch bei sinkendem Beitrag kann die Verteilung einen langen Schwanz haben.", ""])


def _group(lines, name, results, heads):
    runs = [(_seed(key), r["groups"][name]) for key, r in results.items()]
    lines.extend([f"## N4 · {CLASSES[name].capitalize()} ({heads} Heads)", "",
                  "### N1 · Schaden je λ", ""])
    _table(lines, ["Seed", "Maß", *[k.replace(".", ",") for k in SCALE]],
           [[s, m, *[_ci(g["scale"][m][k]) for k in SCALE]] for s, g in runs for m in METRICS])
    lines.extend(["### N2 · Prüfung auf ungeraden Dokumenten", "",
                  "Die letzte Spalte vergleicht jede Stufe mit dem zum Maß passenden Fit. "
                  "Ein positiver Unterschied spricht für diesen Fit.", ""])
    rows = []
    for seed, g in runs:
        for m in METRICS:
            for stage in (*BASE, *TEST):
                values = g["holdout"][m][stage]
                rows.append([seed, m, NAMES[stage], *[_ci(values[k]) for k in ("kl", "damage", "minus_fit")]])
    _table(lines, ["Seed", "Maß", "Stufe", "KL", "S", "KL − KL Fit"], rows)
    lines.extend(["### N3 · Put-Test", ""])
    for kind, label in (("damage", "Schaden S relativ zu A2"), ("kl", "KL vor Abzug von A2")):
        lines.extend([f"**{label}**", ""])
        rows = []
        for seed, g in runs:
            for metric in METRICS:
                for stage in ("0", "1"):
                    record = g["put"][metric][kind][stage]
                    rows.append([seed, metric, NAMES[stage], *[_ci(record.get(k))
                                 for k in ("median", "mean", "tail_share", "under_share")]])
        _table(lines, ["Seed", "Maß", "Stufe", "Median", "Mittel", "Anteil Top 1 %", "Anteil U (KA)"], rows)
    _table(lines, ["Seed", "Maß", "ΔS", "ΔMedian", "ΔT", "T(Δ)", "ΔU (KA)", "ΔÜber (KA)"],
           [[s, m, *[_ci(g["put"][m]["difference"].get(k))
                     for k in ("mean", "median", "tail", "paired_tail", "under", "over")]]
            for s, g in runs for m in METRICS])
    verdicts = []
    for key, result in results.items():
        predictions = result["predictions"][name]
        verdicts.append([_seed(key), *[item["status"] for item in predictions.values()]])
    _table(lines, ["Seed", *results["pooled"]["predictions"][name]], verdicts)


def render(result):
    lines = ["# Nullpunkt der Ablation", "",
             "**Explorativ. Das Studienurteil bleibt „nicht entscheidbar“.**", "",
             "## Vorhersagen und Ergebnisse", ""]
    _predictions(lines, result)
    _method(lines, result)
    classes = result["inputs"]["head_classes"]
    for group in GROUPS:
        _group(lines, group, result["results"], len(classes) if group == "all" else classes.count(group))
    return "\n".join(lines)
