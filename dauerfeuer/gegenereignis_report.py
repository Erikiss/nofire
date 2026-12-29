"""Reduce CPU measurements or rebuild the benchmark from the checked-in document statistics."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .gegenereignis_cpu import KEYS, ledger
from .gegenereignis_stats import summarize
from .gegenereignis_tokens import KS
from .utils import atomic_save_npz, sha256_file, write_json

LABELS = ("70M", "160M", "410M", "410M · 4k", "410M · 16k", "410M · 64k")


def reduce_documents(rows):
    """Keep sufficient statistics for all intervals, including counts of paired words."""
    arrays = {}
    for name in sorted({k for r in rows for k in r}):
        sample = next(r[name] for r in rows if name in r)
        if name.startswith("B/"):
            # The first row of the trace is the word end.
            arrays[name] = np.stack([r[name][:, 0].sum(0, dtype=float) if name in r
                                     else np.zeros(sample.shape[2:]) for r in rows])
            arrays[name.rsplit("/", 1)[0] + "/count"] = np.array([len(r.get(name, ())) for r in rows])
        else:
            arrays[name] = np.stack([r.get(name, np.full(sample.shape, np.nan)) for r in rows])
    return arrays


def load_documents(file):
    """Reconstruct document sums as replicated means. Only the word-end row is needed."""
    with np.load(file, allow_pickle=False) as packed:
        data = dict(packed)
    rows = []
    for i in range(len(data["accounts"])):
        row = {}
        for key, array in data.items():
            if key.endswith("/count"):
                continue
            if key.startswith("B/"):
                count = data[key.rsplit("/", 1)[0] + "/count"][i]
                if count:
                    row[key] = np.broadcast_to(array[i] / count, (count, 1, *array.shape[1:]))
            elif np.isfinite(array[i]).all():
                row[key] = array[i]
        rows.append(row)
    return rows


def render(summary, dest):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, PercentFormatter

    fig = plt.figure(figsize=(12.4, 5.65), facecolor="#fcfcfa")
    gs = fig.add_gridspec(2, 2, height_ratios=(1, 5), left=.068, right=.966,
                          bottom=.235, top=.80, hspace=.08, wspace=.19)
    left = fig.add_subplot(gs[:, 0])
    high = fig.add_subplot(gs[0, 1])
    right = fig.add_subplot(gs[1, 1], sharex=high)
    ink = "#193143"
    fig.text(.068, .932, "Pythia   /   Andere IDs bei gleichem Text", color=ink,
             size=18, weight="bold")
    n = summary["70m"]["odd"]
    words, docs = n["B"]["both"]["words"], n["C"]["documents"]
    fig.text(.068, .885, f"Fenster 0  ·  ungerade Dokumente  ·  {words} gepaarte Eingriffe in B"
             f"  ·  {docs} vollständige Stapelreihen in C", fontsize=10.5, color="#4d6572")
    left.set_title("B    Formanteil φ am Wortende", loc="left", fontsize=12, color=ink, pad=12)
    high.set_title("C    Zusätzliche Masse je Spaltung  m(k)", loc="left", fontsize=12, color=ink, pad=12)
    for ax in (left, right, high):
        ax.set_facecolor("#fcfcfa")
        ax.grid(axis="y", color="#e1e7e8", lw=.7)
        ax.set_axisbelow(True)
        for sp in ("top", "right", "left", "bottom"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(axis="both", colors="#415661", length=0, pad=6)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}".replace(".", ",")))
    left.axhline(.5, ls="--", lw=1.3, color="#59666b")
    high.axhline(1, ls="--", lw=1.3, color="#59666b")
    high.text(16.7, 1.04, "Schwelle 1", fontsize=9, color="#59666b", ha="right", va="bottom")
    high.set(ylim=(.90, 1.18), yticks=[1])
    high.tick_params(axis="x", labelbottom=False)
    right.set_xscale("log", base=2)
    right.set_xticks(KS[1:], labels=KS[1:])
    right.set_xlim(.95, 17)
    right.axhline(0, lw=.85, color="#99acb4")
    # The reference line stays visible even when m is near zero.
    for ax, y in ((right, 1), (high, 0)):
        ax.plot([-.008, .008], [y - .013, y + .013], transform=ax.transAxes,
                color="#415661", lw=1, clip_on=False)
    left.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    left.set(xlim=(0, 1.02), xlabel="Anteil der durchlaufenen Blöcke")
    right.set_xlabel("Zahl der gespaltenen Wörter k")
    for ax in (left, right):
        ax.xaxis.label.set_color(ink)
        ax.xaxis.labelpad = 7
    colors = ("#a04583", "#d16a19", "#173553", "#299583", "#5a64bf", "#ad4435")
    for i, (key, label, color) in enumerate(zip(KEYS, LABELS, colors)):
        row = summary[key]["odd"]
        ratio = row["B"]["both"]["signals"]["native"]["phi"]["value"]
        m = row["C"]["m"]["value"]
        style = dict(color=color, marker="o^sDvp"[i], ms=4.4, lw=2.3 if i == 2 else 1.65,
                     ls="-" if i < 3 else "--", label=label)
        left.plot(np.arange(1, len(ratio) + 1) / len(ratio), ratio, **style)
        right.plot(KS[1:], m, **style)
    fig.legend(*left.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5, .025),
               ncol=6, frameon=False, fontsize=10, labelcolor=ink, handlelength=2.6)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=168)
    plt.close(fig)


def report(dest, image):
    record = ledger(dest)
    events = record.get("messung")
    measured = {(r["model"], r["doc"]): r["file_sha256"] for r in events}
    count = max(i for _, i in measured) + 1
    if len(measured) != len(events) or len(measured) != count * len(KEYS):
        raise ValueError("Need a complete, balanced run")
    if not (dest / "raw").is_dir():
        if not record.get("summary"):
            raise ValueError("Missing summary digest")
        for name, digest in record.get("summary")[-1]["files"].items():
            if sha256_file(dest / name) != digest:
                raise ValueError(f"Changed archived statistic: {name}")
    summary = {}
    for key in KEYS:
        file = dest / f"{key}.npz"
        if (dest / "raw").is_dir():
            rows = []
            for i in range(count):
                path = dest / "raw" / key / f"{i:03d}.npz"
                if sha256_file(path) != measured[key, i]:
                    raise ValueError(f"Invalid document measurement: {path}")
                with np.load(path, allow_pickle=False) as f:
                    rows.append(dict(f))
            result, traces = summarize(rows)
            atomic_save_npz(file, **reduce_documents(rows))
            atomic_save_npz(dest / f"{key}_traces.npz", **traces)
            summary[key] = result
        else:
            summary[key], _ = summarize(load_documents(file))
    if (dest / "raw").is_dir():
        write_json(dest / "summary.json", summary)
        files = [dest / "summary.json", *sorted(dest.glob("*.npz"))]
        files += [p for p in [dest / "precision.json", dest / "tokenizer.json"] if p.exists()]
        record.append("summary", files={p.name: sha256_file(p) for p in files},
                      report=sha256_file(__file__), stats=sha256_file(Path(__file__).with_name("gegenereignis_stats.py")))
    render(summary, image)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    args = parser.parse_args()
    report(args.out, args.image)
