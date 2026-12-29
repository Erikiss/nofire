"""Plot the saved native Pythia-410m sink weights without running a model."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

SOURCE = Path(__file__).resolve().parents[1] / "checks/charakterisierung/heads.json"


def plot(output: Path) -> None:
    data = json.loads(SOURCE.read_text(encoding="utf-8"))
    layers = np.asarray(data["layers"])
    weights = np.asarray([data["table"][str(i)]["attn_sink"] for i in layers])
    if (data["model"] != "EleutherAI/pythia-410m" or not np.array_equal(layers, np.arange(24))
            or weights.shape != (24, 16) or not ((0 <= weights) & (weights <= 1)).all()):
        raise ValueError("Expected all native Pythia-410m heads in layer order")
    means = weights.mean(axis=1)
    jump = int(np.diff(means).argmax()) + 1
    before, after = (f"{m:.3f}".replace(".", ",") for m in means[jump - 1:jump + 1])

    ink, muted, blue = "#122B42", "#455F70", "#00695E"
    fig = Figure(figsize=(11, 6.25))
    fig.text(.075, .92, f"Das Senkengewicht steigt am stärksten von Schicht {jump - 1} auf {jump}",
             size=19, weight="bold", color=ink)
    fig.text(.075, .858, "Pythia-410m  ·  Natives Attention-Gewicht auf dem ersten Token (Key 0)",
             size=14, color=muted)
    ax = fig.add_axes([.075, .205, .90, .545])
    ax.set(xlim=(-.5, 23.5), ylim=(-.02, .8), xticks=layers)
    ticks = np.linspace(0, .8, 5)
    ax.set_yticks(ticks, [f"{v:.1f}".replace(".", ",") for v in ticks])
    ax.tick_params(colors=muted, length=0, labelsize=12, pad=7)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DCE6EA")
    ax.set_xlabel("Schicht", color=ink, size=13, labelpad=8)

    # Horizontal offsets separate heads within a layer and have no statistical meaning.
    offsets = np.linspace(-.25, .25, weights.shape[1])
    dots = ax.scatter(layers[:, None] + offsets, weights, s=25, color="#6B9EBA",
                      alpha=.66, edgecolors="none", label="Einzelner Head")
    line, = ax.plot(layers, means, "o-", lw=2.6, ms=7, color=blue, markeredgecolor="white",
                    label="Mittel der 16 Heads")
    ax.legend(handles=[line, dots], loc="lower left", bbox_to_anchor=(0, 1.01), frameon=False,
              ncol=2, labelcolor=ink, fontsize=12, handletextpad=.5, borderaxespad=0)
    ax.annotate(f"{before} → {after}", (jump - .5, (means[jump - 1] + means[jump]) / 2),
                xytext=(jump - 3.5, .46), color=blue, fontsize=14, ha="center", weight="bold",
                arrowprops={"arrowstyle": "->", "color": blue, "lw": 1.5, "shrinkB": 5})
    fig.text(.075, .035, f"{data['n_docs']} Dokumente  ·  Abfragepositionen {data['min_query_pos']} bis "
             f"{data['seq_len'] - 1}  ·  V8 prüft das Nullsetzen separat.", size=12, color=muted)
    fig.savefig(output, format="png", dpi=160)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Destination PNG file")
    plot(parser.parse_args().output)
