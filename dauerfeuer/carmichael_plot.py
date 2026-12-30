"""Rebuild the three Carmichael figures from the archived neuron and loss tables."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
import numpy as np
from scipy.special import ndtr

INK, LOW, HIGH, ALL = "#193143", "#087d77", "#c25909", "#635598"


def decimal(x, _=None):
    return f"{x:g}".replace(".", ",")


def panels(rows, title):
    fig, axes = plt.subplots(rows, 2, figsize=(12, 2.9 + rows * 2.55), squeeze=False)
    fig.subplots_adjust(top=.8 if rows == 1 else .86, left=.08, right=.97, wspace=.22,
                        bottom=.21 if rows == 1 else .16, hspace=.47)
    fig.text(.08, .92 if rows == 1 else .95, title, color=INK, size=18, weight="bold")
    for ax in axes.flat:
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", lw=.75, color="#dbe4e8")
        ax.set_axisbelow(True)
        ax.tick_params(which="both", colors=INK, length=0, pad=6)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(FuncFormatter(decimal))
            axis.label.set_color(INK)
    return fig, axes


def scatter(ax, name, data):
    group = data["group"]
    ax.set_title(f"{name}   ·   {np.sum(group >= 0):,} Neuronen".replace(",", " "), loc="left", color=INK)
    for i, label, color in ((0, "niedrig-K", LOW), (1, "hoch-K", HIGH)):
        ax.scatter(data["M"][group == i], data["K"][group == i], s=9, c=color,
                   alpha=.48, linewidths=0, label=label, zorder=4 if (group == i).sum() < (group == 1-i).sum() else 3)
    ax.set(xlabel="Marge M", ylabel="Auslöschungsindex K (logarithmisch)", yscale="log")
    lo, hi = ax.get_ylim()
    if hi / lo < 1000:
        ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(FuncFormatter(decimal))
        ax.yaxis.set_minor_formatter(NullFormatter())


def histogram(ax, name, data, fit):
    delta = fit["delta_bic"]
    split = "GMM-Zuordnung" if delta > 10 else "Median-Split"
    ax.set_title(f"{name}   ·   ΔBIC {delta:.1f}   ·   {split}".replace(".", ","), loc="left", color=INK)
    values = data["log_ratio"][data["group"] >= 0]
    # Give both models the same bin edges and put the layer-0 atom at a bin centre.
    edges = np.arange(-1.325, 2.076, .05)
    ax.hist(values, bins=edges, density=True, color="#b8ced8", rwidth=.93, label="Dauerfeuer")
    # Compare densities at equal resolution even for a very narrow component at ln(1).
    x = np.linspace(edges[0], edges[-1], 1200)
    width = edges[1] - edges[0]
    total = np.zeros_like(x)
    for j, color in enumerate((LOW, HIGH)):
        z = x - fit["means"][j]
        sd = fit["stds"][j]
        curve = fit["weights"][j] * (ndtr((z + width / 2) / sd) - ndtr((z - width / 2) / sd)) / width
        total += curve
        ax.plot(x, curve, ls="--", lw=1.8, zorder=3, color=color, label=("niedrig-K", "hoch-K")[j])
    ax.plot(x, total, lw=2.8, color=INK, label="Gaußmischung")
    ax.set(xlabel="ln(K / Kontrollmedian der Schicht)", ylabel="Dichte")


def ablation(ax, name, losses, supplement, metric):
    baseline = losses["base"][metric]
    zero = losses["zero"][metric] - baseline
    task = ("Text", "Kopieren")[metric]
    ax.set_title(f"{name}   ·   {task}   ·   Δ bei Nullsetzung von D {zero:+.4f}".replace(".", ","),
                 loc="left", size=11, color=INK)
    ax.axhline(0, lw=1, color="#6f8793")
    labels = []
    for key, label, color in (("low", "niedrig-K", LOW), ("high", "hoch-K", HIGH), ("all", "D", ALL)):
        for source in (losses, supplement):
            if key not in source:
                continue
            i = len(labels)
            extra = source is supplement
            ax.bar(i, source[key][metric] - baseline, width=.76, color=color,
                   alpha=.45 if extra else .9, hatch="//" if extra else "", edgecolor=color)
            controls = source[key + "_controls"]
            if controls:
                # One horizontal slot per draw keeps even identical losses visible.
                ax.scatter(i + np.linspace(-.36, .36, 20), np.array(controls)[:, metric] - baseline,
                           s=19, color=INK, edgecolor="white", linewidth=.6, zorder=3)
            labels.append(label + ("\nTeilmenge" if extra else "\nvoll"))
    ax.set_xticks(range(len(labels)), labels, fontsize=9)
    ax.set_ylabel("Δ Verlust (Nat / Token)")


def plot(dest: Path):
    km, scatter_axes = panels(1, "Marge und Auslöschung im Dauerfeuer")
    gmm, hist_axes = panels(1, "Auslöschung relativ zur eigenen Schicht")
    bars, bar_axes = panels(2, "Wie stark ändert sich der Verlust nach Mean-Ablation?")
    reduced = False
    for j, size in enumerate(("70m", "160m")):
        name = "Pythia-" + size.upper()
        summary = json.loads((dest / f"{size}.json").read_text())
        reduced |= bool(summary.get("supplement"))
        with np.load(dest / f"{size}.npz") as data:
            scatter(scatter_axes[0, j], name, data)
            histogram(hist_axes[0, j], name, data, summary["A"])
        for i, ax in enumerate(bar_axes[:, j]):
            ablation(ax, name, summary["B"], summary.get("supplement", {}), i)
    for fig, ax in ((km, scatter_axes[0, 0]), (gmm, hist_axes[0, 0])):
        fig.legend(*ax.get_legend_handles_labels(), loc="lower center", frameon=False,
                   ncol=4, labelcolor=INK, markerscale=2.5)
    note = "Punkte zeigen alle 20 schichtgleichen Kontrollen. Bei Balken ohne Punkte fehlen passende Kontrollen."
    if reduced:
        note += "\nSchraffierte Teilmengen dienen allein dem Zusatzvergleich."
    bars.text(.5, .035, note, ha="center", color=INK)
    for fig, file in ((km, "km"), (gmm, "gmm"), (bars, "ablation")):
        fig.savefig(dest / f"{file}.png", dpi=160)
        plt.close(fig)
