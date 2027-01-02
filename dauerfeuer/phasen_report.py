"""German report and portable result files. No model access required."""

from __future__ import annotations

from io import BytesIO
from tempfile import NamedTemporaryFile
from pathlib import Path
import zipfile

import numpy as np

from .phasen_html import render as interactive
from .phasen_stats import ARMS, SEEDS, TRACKS, estimate
from .utils import atomic_write_text, sha256_file, write_json

BUNDLE = "punkt-und-zug-1p4b.zip"
FILES = ("bericht.md", "vergleich.png", "groessen.html", "ergebnisse.json", "messwerte.npz",
         "heads.json", "heads_check.json", "lauf.json", "schaetzungen.json")
NAMES = dict(all="Gesamt", positional="Position", content="Inhalt", mixed="Gemischt")
SIZES = (410, 600, 800, 1000, 1200, 1400, 2800, 6900)


def fmt(x, digits=2):
    return "–" if x is None else f"{x:.{digits}f}".replace(".", ",")


def pct(x):
    return "–" if x is None else fmt(100*x) + " %"


def evaluate_curves(curves):
    return {name: {str(n): dict(kind="Messung" if n in (410, 1400) else
                               "Interpolation" if n < 1400 else "Extrapolation",
                               loglog=estimate(curve, n), linear=estimate(curve, n, linear=True))
                   for n in SIZES} for name, curve in curves.items()}


def shift(summary, arm):
    """Compare relative density drops within a model, with no between-model seed pairing."""
    values = []
    for group in ("positional", "content"):
        before = summary["P0"]["groups"][group]
        after = summary[arm]["groups"][group]
        if not before or not before["density"] or not after:
            return None, None, None
        values.append(1 - after["density"]/before["density"])
    return values[0], values[1], values[0]-values[1]


def report(r, estimates):
    t = r["comparisons"]["P8-P16"]["all"]["ka"]
    if r["excluded"]:
        takeaway = "Kontrollabweichungen betreffen " + ", ".join(r["excluded"]) + "."
    else:
        takeaway = "Deckel und Budgets bestanden die Kontrollen."
    if {"P8", "P16"} & set(r["excluded"]):
        outcome = "Der kontrollierte Rangvergleich bleibt offen."
    elif not t["significant"]:
        outcome = ("Für KA ist der Unterschied zwischen Rang 8 und 16 nicht belegt. "
                   "Ob Rang 8 ausreicht, bleibt offen.")
    else:
        best = 16 if t["mean"] > 0 else 8
        outcome = f"Rang {best} trifft das native Attention-Muster im Mittel besser."
    reps = f"{r['reps']:,}".replace(",", ".")
    lines = [
        "# Pythia 1,4B · Dauerfeuer bei Rang 8 und 16", "",
        f"**{outcome}** {takeaway} Das Studienurteil bleibt **nicht entscheidbar**.", "",
        "Schicht 10, drei Seeds, 200 Dokumente. KA misst die Abweichung der Attention, "
        "KN die Abweichung der Vorhersage für das nächste Token. Kleinere Werte sind besser.", "",
        "## Was bringt der zusätzliche Rang?", "",
        "P8 minus P16 in Nat. Positive Werte sprechen für Rang 16. Je Klasse misst KN "
        "den Eingriff allein in diese Heads. Die KN-Werte sind daher nicht additiv.", "",
        "| Klasse | Maß | Differenz | 95-%-Intervall | Seed-Regel erfüllt |",
        "|---|---|---:|---:|---|"]
    for g, title in NAMES.items():
        for key, c in r["comparisons"]["P8-P16"].get(g, {}).items():
            lines.append(f"| {title} | {key.upper()} | {fmt(c['mean'], 5)} | "
                         f"{fmt(c['lo'], 5)} bis {fmt(c['hi'], 5)} | "
                         f"{'ja' if c['criterion']['met'] else 'nein'} |")
    lines += ["", f"Die Intervalle beruhen auf {reps} gepaarten Ziehungen ganzer Dokumente. "
              "Die drei Seeds gehen gemittelt ein. Eine Richtung gilt explorativ als belegt, "
              "wenn das Intervall null ausschließt und die Seed-Regel erfüllt ist. "
              "Die Nebenvergleiche sind ohne Korrektur für Mehrfachtests.",
              "", "## Wie verteilen sich die häufig aktiven Neuronen?", "",
              "Dichte ist der Anteil mit Feuerrate ab 20 % unter allen Q/K-Neuronen der Klasse. "
              "Inhalt bezeichnet geringe Positionsabhängigkeit und ist ein indirekter Hinweis auf Semantik. "
              "Die Klassifikation erfolgt in jedem nativen Modell separat.", "",
              "| Modell | Position | Inhalt | Gemischt |", "|---|---:|---:|---:|"]
    for name, groups in (("410M", r["groups_410"]), ("1,4B", r["groups"])):
        lines.append(f"| {name} | " + " | ".join(str(len(groups[g])) for g in list(NAMES)[1:]) + " |")
    lines += ["", "Winkel über 45° bedeuten mehr Dichte in den inhaltlichen Heads. "
              "Ein Strich steht für eine fehlende Klasse oder eine undefinierte Kennzahl.", "",
              "| Modell | Arm | Position | Inhalt | Verhältnis I/P | Winkel (°) | KA gesamt | KN gesamt |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for name, data in (("410M", r["small"]), ("1,4B", r["large"])):
        for arm in ("A1", "A2", "P0", "P4", "P8", "P16"):
            if arm not in data:
                continue
            d = data[arm]
            p, total = d["phase"], d["groups"]["all"]
            lines.append(f"| {name} | {arm} | {pct(p['positional'])} | {pct(p['content'])} | "
                         f"{fmt(p['ratio'])} | {fmt(p['angle'], 1)} | {fmt(total['ka'], 5)} | {fmt(total['kn'], 6)} |")
    lines += ["", "A1 begrenzt jedes Neuron, A2 verteilt das gleiche Aktivitätsbudget ohne Punkt. "
              "P0 ergänzt den festen Punkt, P4, P8 und P16 einen beweglichen Anteil mit dem jeweiligen Rang.",
              "", "## Welchen Teil verschiebt der bewegliche Punkt?", "",
              "Relativer Rückgang gegenüber P0. Positive Differenzen bedeuten, dass die Dichte bei "
              "Positions-Heads stärker zurückgeht. Negative Rückgänge bedeuten einen Anstieg.", "",
              "| Modell | Arm | Position | Inhalt | Differenz in Prozentpunkten |", "|---|---|---:|---:|---:|"]
    for size, key, arms in (("410M", "small", ("P4", "P8")), ("1,4B", "large", ("P8", "P16"))):
        for arm in arms:
            pos, con, delta = shift(r[key], arm)
            diff = "–" if delta is None else fmt(100*delta)
            lines.append(f"| {size} | {arm} | {pct(pos)} | {pct(con)} | {diff} |")
    lines += ["", "Die Vergleiche P4 → P8 und P8 → P16 halten zwischen den Modellgrößen den "
              "Ranganteil an der Kopfbreite konstant. P8 → P8 hält die Zahl der Richtungen konstant. "
              "Der zusätzliche Pfad verändert auch die Parameterzahl. Die Dichteverschiebung allein "
              "identifiziert keine Ursache.", "", "## Wie deutlich sind die Klassen getrennt?", "",
              "Für jeden Seed vergleichen wir alle Paare aus einem inhaltlichen und einem positionellen Head. "
              "Die Prozentzahl gibt an, wie oft der inhaltliche Head die höhere Dichte hat. "
              "Nur 100 % bedeutet vollständige Trennung in diesem Seed. Die Paare sind abhängig.", "",
              "| 1,4B | Seed 0 | Seed 1 | Seed 2 | I/P nur Q | I/P nur K |", "|---|---:|---:|---:|---:|---:|"]
    for a in ARMS[1:]:
        row = r["large"][a]
        pairs = [r["separation"][f"{s}/{a}"] for s in SEEDS]
        cells = [pct(p["ordered"]) if p else "–" for p in pairs]
        lines.append(f"| {a} | " + " | ".join(cells + [fmt(row[k]["ratio"]) for k in "qk"]) + " |")
    lines += ["", "## Wie stark hängt das Verhältnis von der Schwelle ab?", "",
              "Inhalt geteilt durch Position bei 1,4B. Die Schwellen verändern nur die Auswertung.", "",
              "| Feuerrate ab | A2 | P0 | P8 | P16 |", "|---|---:|---:|---:|---:|"]
    for level in ("15", "20", "25", "50", "80"):
        ratios = [fmt(r["thresholds"][level][a]["phase"]["ratio"]) for a in ARMS[1:]]
        lines.append(f"| {level} % | " + " | ".join(ratios) + " |")
    lines += ["", "## Welche Zwischenwerte sind plausibel?", "",
              "Die Messungen bei 410M und 1,4B legen eine Gerade fest. Der Verlauf lässt sich "
              "erst mit weiteren Größen prüfen. Die Schätzung verwendet je Klasse eine Gerade in "
              "logarithmischen Koordinaten. Die letzte Spalte nimmt stattdessen eine lineare Änderung "
              "beider Dichten mit der Parameterzahl an. Unterschiede zeigen die Abhängigkeit von der Annahme.", "",
              "| Vergleich | I/P bei 1B | I/P bei 2,8B | I/P bei 6,9B | I/P bei 1B linear |",
              "|---|---:|---:|---:|---:|"]
    for name, (label, _, _) in TRACKS.items():
        def ratio(n, fit="loglog"):
            return fmt((estimates.get(name, {}).get(n, {}).get(fit) or {}).get("ratio"))
        lines.append(f"| {label} | {ratio('1000')} | {ratio('2800')} | {ratio('6900')} | "
                     f"{ratio('1000', 'linear')} |")
    lines += ["", "**1B ist interpoliert. 2,8B und 6,9B sind unbestätigte Extrapolationen.** "
              "Das reale Pythia-1B hat 16 statt 24 Schichten. Eine Schätzung allein nach Parameterzahl "
              "berücksichtigt diesen Unterschied nicht. "
              "Für fehlende oder verschwindende Dichten, verletzte Kontrollen oder unzulässige "
              "Schätzwerte entfällt die jeweilige Kurve oder Schätzung. Der Winkel ist eine Darstellung "
              "des Dichteverhältnisses. Ein Phasenübergang ist daraus nicht ableitbar.", "",
              "## Aktivitätskontrollen bei 1,4B", "",
              "| Seed / Arm | Q gegen Budget | K gegen Budget | Q gegen A1 im Fenster | K gegen A1 im Fenster | Prüfung |",
              "|---|---:|---:|---:|---:|---|"]
    for key, b in r["budgets"].items():
        cells = [pct(b[k][m]) for m in ("stream", "window") for k in "qk"]
        lines.append(f"| {key} | " + " | ".join(cells) + (" | offen |" if key in r["budget_failures"] else " | ok |"))
    lines += ["", "Deckel A1, Seed 0 / 1 / 2 · " +
              " / ".join("ok" if r["caps"][f"{s}/A1"]["holds"] else "verletzt" for s in SEEDS),
              "", "Die ZIP enthält den interaktiven Größenregler, die Head-Zuordnung, die Rohwerte je Dokument "
              "für KA und KN sowie die Dichten bei 15, 20, 25, 50 und 80 % Feuerrate.", ""]
    return "\n".join(lines)


def picture(r, path):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    ink = "#183249"
    fig.text(.065, .91, "Wo bleibt das Dauerfeuer?", fontsize=19, weight="bold", color=ink)
    fig.text(.065, .85, "Anteil der Q/K-Neuronen mit mindestens 20 % Feuerrate    ·    Striche zeigen die Spanne der drei Seeds",
             fontsize=10, color="#476073")
    for ax, (title, data) in zip(axes, [("Pythia 410M", r["small"]), ("Pythia 1,4B", r["large"])]):
        missing = [NAMES[g] for g in ("content", "positional") if not data["P0"]["groups"][g]]
        if missing:
            title += "   ·   Ohne " + " / ".join(missing)
        ax.set_title(title, loc="left", color=ink, weight="bold", pad=10)
        arms = [a for a in ("A2", "P0", "P4", "P8", "P16") if a in data]
        x = np.arange(len(arms))
        for g, dx, color in (("positional", -.18, "#117a75"), ("content", .18, "#ad4e19")):
            items = [data[a]["groups"][g] for a in arms]
            if items[0] is None:
                continue
            ax.bar(x+dx, [v["density"] for v in items], width=.33, color=color, label=NAMES[g], zorder=2)
            ax.vlines(x+dx, [min(v["seeds"]) for v in items], [max(v["seeds"]) for v in items], color=ink, lw=2)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#d8e1e9")
        ax.set_xticks(x, arms)
        ax.tick_params(length=0, pad=6, labelcolor=ink)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt(v*100, 1)+" %"))
    axes[0].legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(-.03, -.11))
    fig.subplots_adjust(left=.078, right=.97, bottom=.19, top=.72, wspace=.13)
    with BytesIO() as buf:
        fig.savefig(buf, dpi=150, format="png")
        _replace(path, buf.getvalue())
    plt.close(fig)


def _replace(path, data):
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
    Path(tmp.name).replace(path)


def publish(saved, result):
    estimates = evaluate_curves(result["curves"])
    write_json(saved / "schaetzungen.json", estimates)
    atomic_write_text(saved / "bericht.md", report(result, estimates))
    atomic_write_text(saved / "groessen.html", interactive(result["curves"]))
    picture(result, saved / "vergleich.png")
    with BytesIO() as buf:
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name in FILES:
                archive.write(saved / name, name)
        _replace(saved / BUNDLE, buf.getvalue())
    write_json(saved / "fertig.json", {f: sha256_file(saved / f) for f in (*FILES, BUNDLE)})
