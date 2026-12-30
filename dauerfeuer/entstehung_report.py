"""One shared checkpoint axis, from verified aggregates only."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .entstehung_io import CHECKS, destination
from .entstehung_timing import selection, series
from .utils import write_json


def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    steps = sorted(rows)
    x = np.arange(len(steps))
    ink, blue, green, orange, berry = "#192e44", "#2167a6", "#008078", "#be5508", "#884280"
    plan = selection(rows)
    fig, axes = plt.subplots(6, 1, figsize=(12.4, 13.5), sharex=True, height_ratios=[1, 1, .85, 1.25, .77, 1.15])
    fig.subplots_adjust(left=.083, right=.962, top=.89, bottom=.068, hspace=.56)
    fig.text(.083, .962, "Wann entsteht die Struktur der Attention?", color=ink, fontsize=21, weight="bold")
    fig.text(.083, .939, "Pythia-410M   /   14 Checkpoints   /   64 Dokumente   /   natives Modell ohne A2",
             color="#456077", fontsize=12)

    def col(key):
        return np.array([rows[s][key] for s in steps])

    def line(ax, values, label, color, marker="o", **kw):
        ax.plot(x, values, marker=marker, color=color, lw=2.1, ms=5.3, label=label,
                mec="white", mew=.6, **kw)

    def percent(v, _):
        return f"{100*v:g} %".replace(".", ",")

    def guide(ax, threshold, label):
        ax.axhline(threshold, lw=1.1, color=berry, ls="--", label=label, zorder=1)

    ax = axes[0]
    line(ax, col("maximum"), "Höchstes Gewicht in 24 Schichten", blue)
    guide(ax, .1, "Grenze 0,1")
    ax.set_ylim(-.025, 1.04)
    if plan["window"]:
        start, end = plan["window"][:2]
        ax.text(steps.index(start) + .5, 1.08, f"{start} → {end:,}".replace(",", " "),
                transform=ax.get_xaxis_transform(), ha="center", va="bottom", color="#825613",
                weight="bold", fontsize=10)
    ax = axes[1]
    line(ax, col("sink"), "Gewicht auf Position 0", orange, "s")
    line(ax, col("static_mm"), "Anteil Mittel × Mittel", green)
    ax.set_ylim(min(0, col("static_mm").min()) - .01, None)
    ax = axes[2]
    line(ax, col("uniform"), "KL zur Gleichverteilung", blue)
    guide(ax, plan["threshold"], "Zehntel des Endwerts")
    ax.set_ylim(-.08, None)
    ax = axes[3]
    for name, label, color, marker in [("all", "Alles", ink, "x"), ("no_zero", "Ohne 0", green, "v"),
                                       ("zero_self", "0 und selbst", berry, "s"),
                                       ("self", "Nur selbst", orange, "D"), ("table", "Tabelle", blue, "o")]:
        part = "token" if name == "table" else "context"
        f = [rows[s][part]["cases"][name]["f"] for s in steps]
        line(ax, [v["value"] for v in f], label, color, marker)
        above = [rows[s][part]["cases"][name]["outside"] == "above" for s in steps]
        if any(above):
            shift = .065 if name == "self" else -.065
            ax.scatter(x[above] + shift, np.full(sum(above), 1.025), marker="^", s=58,
                       facecolor=color, edgecolor="white", linewidth=.5, zorder=5)
        if name == "table":
            ax.fill_between(x, [v["lo"] for v in f], [v["hi"] for v in f], alpha=.14, color=color)
    ax.set_ylim(-.05, 1.09)
    ax = axes[4]
    line(ax, col("entropy"), "Ausgabeentropie", blue)
    ax.set_ylim(0, None)
    ax = axes[5]
    for i, (label, color, marker) in enumerate([("c · Ziel", blue, "o"), ("p · Präfix", orange, "D"),
                                                ("z · Zwilling", berry, "^"), ("a · Rest", green, "s")]):
        line(ax, col("accounts")[:, i], label, color, marker)
    ax.set_yscale("log")
    ax.set_yticks([.00001, .0001, .001, .01, .1, 1])
    ax.set_xticks(x, [f"{s:,}".replace(",", " ") for s in steps], fontsize=10)
    ax.set_xlabel("Trainingsschritt   ·   gleiche Abstände zwischen Messungen", labelpad=13, color=ink)
    for i, (ax, title) in enumerate(zip(axes, (
            "Kopierscore", "Senke und Stellvertreter in Schicht 10", "Auswertbarkeit in Nat",
            "Fremder Anteil am nativen Q/K-Ausgang", "Entropie in Nat", "Vier Konten auf logarithmischer Skala"))):
        ax.set_title(title, loc="left", fontsize=12, color=ink, pad=12, weight="bold")
        ax.set_xlim(-.25, x[-1]+.25)
        ax.tick_params(which="both", length=0, pad=8, colors=ink)
        ax.spines[:].set_visible(False)
        ax.grid(True, axis="both", color="#dce5ec", lw=.8)
        ax.set_axisbelow(True)
        if plan["window"]:
            first = steps.index(plan["window"][0])
            ax.axvspan(first, first+1, color="#f8dfad", alpha=.48, zorder=-1)
        if i in (0, 1, 3, 5):
            ax.yaxis.set_major_formatter(FuncFormatter(percent))
        else:
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
        ax.legend(loc="lower right", bbox_to_anchor=(1.01, 1.016), ncol=5, frameon=False,
                  fontsize=9.6, handlelength=1.7, handletextpad=.55, columnspacing=1.15, labelcolor=ink)
    fig.savefig(path, dpi=155, facecolor="white")
    plt.close(fig)


def run(out, source):
    rows = series(source)
    dest = destination(out)
    dest.mkdir(parents=True, exist_ok=True)
    write_json(dest / "cpu.json", dict(steps=rows, selection=selection(rows)))
    plot(rows, dest / "entstehung.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=CHECKS)
    parser.add_argument("--out", type=Path, required=True)
    run(**vars(parser.parse_args()))
