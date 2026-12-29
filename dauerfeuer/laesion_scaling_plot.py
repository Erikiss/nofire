"""Render a verified V7 snapshot separately, without changing the registered measurement."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .communities_io import Ledger
from .laesion_scaling import FINAL, GROUPS
from .nullpunkt_laesion import DEST
from .utils import atomic_write_text, read_json, sha256_file

COLORS = dict(zip(FINAL, ("#127379", "#bc4a15", "#5446a1", "#a12b63", "#916300"), strict=True))


def load_snapshot(dest):
    ledger = Ledger(dest)
    if not ledger.entries or ledger.entries[-1]["event"] != "abschluss":
        raise ValueError("Finish V7 before plotting")
    summary = dest / "summary.json"
    if ledger.get("abschluss")[-1]["summary"] != sha256_file(summary):
        raise ValueError("Changed V7 summary")
    data = read_json(summary)
    curves = {}
    for record in ledger.get("messung"):
        key = record["model"]
        path = dest / f"{key}.npz"
        if sha256_file(path) != record["curves"]:
            raise ValueError(f"Changed distance profile: {key}")
        with np.load(path, allow_pickle=False) as archive:
            curves[key] = {k: v[1] for k, v in archive.items()}  # odd documents only
    return data, curves


def draw(dest):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    data, curves = load_snapshot(dest)
    available = [key for key in FINAL if key in curves]
    fitted = any("before" in f for f in data["collapse"].values())
    columns = 2 if fitted else 1
    fig = Figure(figsize=(11 if fitted else 7.6, 9.5), dpi=135)
    FigureCanvasAgg(fig)
    axes = fig.subplots(3, columns, squeeze=False)
    fig.subplots_adjust(left=.12, right=.96, bottom=.09, top=.835, hspace=.61, wspace=.21)
    fig.text(.045, .947, "Reichweite der Attention ohne Senke", color="#163049", size=16, weight="bold")
    fig.text(.045, .907, f"V7   /   {len(available)} von 5 Endständen   /   kumulierte Masse auf ungeraden Dokumenten",
             color="#405468", size=10)
    fig.legend(handles=[Line2D([], [], color=COLORS[k], lw=2, label=k.upper()) for k in available],
               loc="upper left", bbox_to_anchor=(.036, .901), ncol=5, frameon=False, fontsize=9)
    for row, (group, label) in enumerate(GROUPS.items()):
        fit = data["collapse"][group]
        sizes = {k: data["results"][k]["parameters"] for k in fit["models"]}
        if sizes:
            centre = np.exp(np.mean(np.log(list(sizes.values()))))
        for col, ax in enumerate(axes[row]):
            if not sizes or (col and "before" not in fit):
                ax.axis("off")
                ax.text(0, .67, f"{label.capitalize()} · {fit['reason']}", color="#405468", size=10)
                continue
            title = "Original" if not col else f"Reskaliert mit α = {fit['alpha']:.3f}"
            if "before" in fit:
                title += f"   /   RMSE {fit['after' if col else 'before']:.3f}"
            ax.set_title(f"{label.capitalize()}   ·   {title}", loc="left", size=10, pad=8, weight="bold")
            for key, n in sizes.items():
                p = curves[key][group]
                length = np.arange(1, len(p) + 1)
                if col:
                    length = length / (n / centre) ** fit["alpha"]
                ax.step(length, p.cumsum(), where="post", color=COLORS[key], lw=1.8)
            ax.set_xscale("log")
            ax.set_ylim(0, 1.02)
            ax.set_yticks([0, .25, .5, .75, 1], ["0", "25 %", "50 %", "75 %", "100 %"])
            ax.grid(color="#e1e8eb")
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, labelsize=8, pad=5)
            ax.set_xlabel("1 + Abstand in Tokens" if not col else "Reskalierte Länge", fontsize=9)
    fig.text(.045, .022, "Gleiche Gewichte je Head der Klasse. Die Schätzung von α verwendet nur gerade Dokumente.",
             fontsize=8, color="#405468")
    fig.savefig(dest / "reichweite.png")
    atomic_write_text(dest / "kurven.md", "# Nachtrag zu V7\n\n![Kumulierte Attention](reichweite.png)\n\n"
                      "Die Kurven zeigen die Endstände. Eine leere Klasse liefert keine Kurve. "
                      "Die zweite Spalte erscheint erst bei schätzbarer Reskalierung. "
                      "Messwerte und Entscheidung stehen im [Bericht](bericht.md).\n\n"
                      f"SHA-256 der geprüften Zusammenfassung `{sha256_file(dest / 'summary.json')}`.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    draw(parser.parse_args().out / DEST / "skalierung")
