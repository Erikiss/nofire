"""Publish only per-document measurements. Leave all hidden vectors in OUT."""

from __future__ import annotations

import numpy as np

from .anker_cause import log_width
from .utils import atomic_save_npz, read_json, sha256_file, write_json


def compact(ledger, curve):
    """Strip hidden vectors. Reduce the LayerNorm directions to paired cosines."""
    arrays, vectors = {}, []
    for entry in ledger.entries:
        name = entry["event"]
        if not name.startswith("cause_"):
            continue
        path = ledger.dest / f"{name}.npz"
        if sha256_file(path) != entry["data"]["sha256"]:
            raise ValueError(f"Changed measurements in {name}")
        with np.load(path, allow_pickle=False) as batch:
            for key in ("sink", "sink32", "loss"):
                arrays[f"{name}_{key}"] = batch[key]
            if name.startswith("cause_dose_"):
                vectors.append(batch["direction"].astype(np.float64))
    if curve is not None:
        vectors = np.stack(vectors)
        unit = vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)
        paired = (unit * unit[curve["doses"].index(1.)]).sum(-1)
        np.testing.assert_allclose(paired.mean(-1), curve["cosine"], atol=1e-12, rtol=0)
        arrays["dose_cosine"] = paired
    atomic_save_npz(ledger.dest / "position0.npz", **arrays)
    return arrays


def dose_stats(arrays, curve):
    """Bootstrap absolute curves and check how often the width is identifiable."""
    doses = np.asarray(curve["doses"])
    sink = np.stack([arrays[f"cause_dose_{i:02d}_sink"][:, 10] for i in range(len(doses))])
    cosine = arrays["dose_cosine"]
    n = sink.shape[1]
    rng = np.random.default_rng(0)
    weights = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1/n), 2000)]) / n
    summary, widths = dict(doses=curve["doses"]), []
    for name, docs in (("sink", sink), ("cosine", cosine)):
        means = weights @ docs.T
        np.testing.assert_allclose(means[0], curve[name], atol=1e-12, rtol=0)
        lo, hi = np.quantile(means[1:], [.025, .975], axis=0)
        summary[name] = dict(value=means[0], lo=lo, hi=hi)
        widths.append([log_width(doses, y) for y in means])
    differences = np.array([a-b if a is not None and b is not None else np.nan for a, b in zip(*widths)])
    missing = int(np.isnan(differences[1:]).sum())
    summary["width_difference"] = dict(
        value=float(differences[0]) if np.isfinite(differences[0]) else None,
        undefined_draws=missing,
        ci=None if missing else np.quantile(differences[1:], [.025, .975]))
    return summary


def plot(summary, path):
    from matplotlib.figure import Figure

    doses = summary["doses"]
    fig = Figure(figsize=(8.8, 5.6), layout="constrained")
    upper, lower = fig.subplots(2, sharex=True)
    for ax, key, label, color in ((upper, "sink", "Gewicht auf Position 0 in Schicht 10", "#006863"),
                                   (lower, "cosine", "Kosinus zur Richtung bei Faktor 1", "#944204")):
        row = summary[key]
        ax.set_xscale("log")
        ax.set_title(label, fontsize=11, fontweight="bold", loc="left", color=color, pad=7)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e0e5e8")
        ax.axvline(1, color="#637084", linestyle=":", linewidth=1)
        ax.tick_params(which="both", length=0, pad=6, colors="#273343", labelsize=10)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.2f}".replace(".", ","))
        ax.fill_between(doses, row["lo"], row["hi"], color=color, alpha=.13, linewidth=0)
        ax.plot(doses, row["value"], "o-", color=color, linewidth=1.8, markersize=4)
    lower.set_xticks([.001, .003, .01, .03, .1, .3, 1, 3],
                     ["0,001", "0,003", "0,01", "0,03", "0,1", "0,3", "1", "3"])
    lower.set_xlabel("Faktor von a*  ·  logarithmische Skala", labelpad=9)
    fig.savefig(path, dpi=160, facecolor="white")


def export(ledger):
    curve = read_json(ledger.dest / "senke.json")["dose"]
    arrays = compact(ledger, curve)
    files = ["position0.npz"]
    if curve is not None:
        summary = dose_stats(arrays, curve)
        write_json(ledger.dest / "dose.json", summary)
        plot(summary, ledger.dest / "dose.png")
        files.extend(["dose.json", "dose.png"])
    digests = {name: sha256_file(ledger.dest / name) for name in files}
    if not ledger.get("summary") or ledger.get("summary")[-1]["sha256"] != digests:
        ledger.append("summary", sha256=digests)
