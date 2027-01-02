"""Publication figure of the two Braille experiments."""

from __future__ import annotations

import numpy as np


def plot(result, dest):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, PercentFormatter

    ink, teal, gold, red = "#162C40", "#00776E", "#B66500", "#A42C50"
    background = "#FAF9F5"
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.6), facecolor=background)
    fig.subplots_adjust(left=.082, right=.964, bottom=.113, top=.805, wspace=.23, hspace=.61)
    fig.text(.047, .935, "Punkt und Zug", fontsize=24, weight="bold", color=ink)
    fig.text(.047, .892, "Braille  /  fünf Seeds  /  Mittelwerte und 95-%-Bootstrapintervalle",
             fontsize=13, color=ink)
    fig.add_artist(plt.Line2D([.047, .963], [.867, .867], color=ink, lw=.8))
    for axis, label in zip(axes.flat, ("A   Zurückgehaltene Paare", "B   Punkt am fertigen Netz hinzufügen",
                                      "C   Gewichtsgradient am Trainingsende", "D   Lookup nach dem Training")):
        axis.set_facecolor(background)
        axis.set_title(label, fontsize=13, loc="left", pad=14, weight="bold", color=ink)
        axis.grid(axis="y", color="#D9E0DE", linewidth=.8)
        axis.spines[["right", "top", "left"]].set_visible(False)
        axis.spines["bottom"].set_color("#A6B1B7")
        axis.tick_params(length=0, pad=7, labelsize=10, colors=ink)
        axis.set_axisbelow(True)
        axis.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}".replace(".", ",")))
        axis.xaxis.label.set_color(ink)
    a, b, c, d = axes.flat
    for ax in (a, b):
        ax.set_ylim(-.04, 1.06)
        ax.set_yticks([0, .25, .5, .75, 1])
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    braille = result["braille"]
    ticks = ["0", "0.1", "0.3", "1", "3", "10", "30"]

    def points(ax, x, series, label, color, marker="o", connect=True):
        mean, lo, hi = (np.array([r[k] for r in series]) for k in ("mean", "lo", "hi"))
        ax.errorbar(x, mean, yerr=[np.maximum(0, mean-lo), np.maximum(0, hi-mean)], fmt=marker,
                    color=color, linestyle="-" if connect else "none", lw=1.8, elinewidth=1.4,
                    markersize=5, capsize=3, label=label)

    a.axhline(.5, ls="--", lw=1, color="#758890")
    for arm, idx, label, col, mark in (("soft", range(7), "weich", teal, "o"),
                                       ("hard", [0, 5], "hart", gold, "s"),
                                       ("sham", [3, 5], "Schein", red, "^")):
        points(a, idx, [braille[f"{arm}_{ticks[i]}"]["kaleidoscope"] for i in idx],
               label, col, mark, arm == "soft")
    a.set_xticks(range(7), [s.replace(".", ",") for s in ticks])
    a.set_xlabel("β beim Training", labelpad=6)
    x = np.arange(21) / 10
    for name, label, col, ls in (("soft_0", "weich 0", ink, ":"),
                                  ("soft_10", "weich 10", teal, "-"),
                                  ("hard_0", "hart 0", gold, "--"),
                                  ("sham_10", "Schein 10", red, "-.")):
        item = braille[name]["pull"]
        b.fill_between(x, item["lo"], item["hi"], alpha=.13, color=col)
        b.plot(x, item["mean"], lw=2, label=label, color=col, ls=ls)
    b.set_xticks([0, .5, 1, 1.5, 2], ["0", "0,5", "1", "1,5", "2"])
    b.set_xlabel("Stärke der Addition", labelpad=6)
    steps = (3, 6, 12, 25, 50, 100)
    cosine = result["trajectory"][-1]["cosine"]
    pc = result["pc"]
    for arm, label, color, marker, offset in (("full", "a · voll", red, "o", -.06),
                                               ("small", "a · Stups", ink, "x", .06)):
        vals = [cosine[f"{arm}{k}"]["all"] for k in steps]
        points(c, np.arange(len(steps)) + offset, vals, label, color, marker)
    points(c, [4], [cosine["balanced"]["all"]], "b · Stups", teal, "D", False)
    c.set_xticks(range(6), steps)
    c.set_xlabel("Inferenzschritte K", labelpad=6)
    c.set_ylim(min(0, c.get_ylim()[0]), 1.08)
    c.set_ylabel("Kosinus zu Backprop", color=ink)
    d.set_ylabel("Korrelation", color=ink)
    d.set_xticks(range(4), ["Backprop", "a · voll", "a · Stups", "b · Stups"])
    d.set_xlabel("K = 12 bei a und K = 50 bei b", labelpad=6)
    d.set_xlim(-.45, 3.45)
    d.set_ylim(0, 1.08)
    for i, (key, color) in enumerate(zip(("bp", "full12", "small12", "balanced"), (ink, red, ink, teal))):
        item = pc[key]["lookup"]
        points(d, [i], [item], key, color, "o", False)
        d.text(i, item["mean"] - .08, f"{item['mean']:.6f}".replace(".", ","), ha="center",
               va="top", fontsize=9, color=color)
    d.axhline(pc["bp"]["lookup"]["mean"] * (2/3), lw=1, ls="--", color="#758890")
    d.text(.01, .62, "⅔ des Backprop-Werts", transform=d.get_yaxis_transform(), color=ink,
           fontsize=9, va="top")
    for ax in (a, b, c):
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.242), fontsize=9, frameon=False,
                  borderaxespad=0, ncol=4, handlelength=1.6, columnspacing=1.2)
    fig.savefig(dest, dpi=180)
    plt.close(fig)
