"""Paired document bootstrap for tests B and C. No independent token draws."""

from __future__ import annotations

from operator import ge, gt, le, lt

import numpy as np

from .gegenereignis_tokens import KS

SEED, REPS = 11212, 2000
YES, NO, OPEN = "bestätigt", "widerlegt", "offen"


def weights(n):
    draws = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), size=REPS)
    return np.vstack([np.ones(n), draws])


def divide(numerator, denominator):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(denominator > 0, numerator / denominator, np.nan)


def phi(form, text, w):
    """Inputs are sums per document. Each comparison contributes to both distances."""
    return divide(w @ form, w @ text)


def offspring(masses):
    """Document by dose, including k=0. Masses are sums across the 128 targets."""
    return (masses[:, 1:] - masses[:, :1]) / np.asarray(KS[1:])


def interval(x):
    """Never drop an undefined draw to make a prediction decidable."""
    x = np.asarray(x)
    lo, hi = np.quantile(x[1:], [.025, .975], axis=0)
    return dict(value=x[0], lo=lo, hi=hi)


def decision(x, comparison, threshold):
    if not np.isfinite(x).all():
        return OPEN
    low, high = np.quantile(x[1:], [.025, .975])
    passed = comparison(np.array([low, high]), threshold)
    return YES if passed.all() else NO if not passed.any() else OPEN


def joint(parts):
    return NO if NO in parts else YES if parts and all(p == YES for p in parts) else OPEN


def c_summary(rows):
    eligible = [r for r in rows if "C/mass" in r]
    if not eligible:
        return dict(documents=0, V11=OPEN, V12=OPEN)
    w = weights(len(eligible)) / len(eligible)
    books = np.stack([r["C/mass"] for r in eligible])
    risk = books[:, :, 1:3].sum(-1)
    m = w @ offspring(risk)
    growth = np.diff(m, axis=1)
    parts = [decision(m[:, 0], lt, 1),
             *[decision(col, gt, 0) for col in growth.T],
             decision(m[:, -1], ge, 1)]
    means = {name[2:]: np.mean([r[name] for r in eligible], axis=0, dtype=float)
             for name in eligible[0] if name.startswith("C/")}
    return dict(documents=len(eligible), k=KS, means=means, m=interval(m),
                increments=interval(growth), V11=decision(m[:, 0], ge, 1),
                V12=joint(parts), V12_components=parts)


def _by_kind(rows, kinds, key, label):
    arrays = [np.concatenate([r[name] for kind in kinds if (name := f"B/{kind}/{key}/{label}") in r])
              for r in rows]
    return np.stack([a.sum(axis=0, dtype=float) for a in arrays])


def b_summary(rows, traces):
    result = {}
    signals = sorted({name.split("/")[2] for r in rows for name in r if name.startswith("B/")})
    for kind in ("space", "inside", "both", "recut"):
        kinds = ("space", "inside") if kind == "both" else (kind,)
        names = [f"B/{k}/native/form" for k in kinds]
        eligible = [r for r in rows if any(name in r for name in names)]
        n = np.array([sum(len(r[name]) for name in names if name in r) for r in eligible])
        group = result[kind] = dict(words=int(n.sum()), documents=len(eligible), signals={})
        if not eligible:
            continue
        w = weights(len(eligible))
        for key in signals:
            values = group["signals"][key] = {}
            labels = ["form"]
            if kind != "recut":
                labels += ["text", "gap", "noise"]
                if key.startswith(("Q", "K")):
                    labels.append("change")
            sums = {label: _by_kind(eligible, kinds, key, label) for label in labels}
            for label, array in sums.items():
                trace = array.sum(0) / n.sum()
                traces[f"{kind}/{key}/{label}"] = trace
                values[label] = trace[0]
            if kind == "recut":
                continue
            f, t = sums["form"], sums["text"]
            ratio = phi(f[:, 0], t[:, 0], w)
            values["phi"] = interval(ratio)
            traces[f"{kind}/{key}/phi"] = divide(f.sum(0), t.sum(0))
            if "change" in sums:
                change = (w @ sums["change"][:, 0]) / (w @ n)
                values["change"] = interval(change)
                if kind == "inside" and key.startswith("Q"):
                    threshold = [-.011, -.0125, -.0125][int(key[1])]
                    values["interior"] = dict(V11=decision(change, lt, 0),
                                              V12=decision(change, le, threshold))
            if kind == "both" and (key in ("early", "late") or key.startswith(("Q", "K"))):
                values["V11"] = decision(ratio, gt, .5)
                values["V12"] = decision(ratio, lt if key == "late" else gt, .5)
    both = result["both"]["signals"]
    for name, keys in (("communities", ["early", "late"]),
                       ("dense", [f"{side}{seed}" for side in "QK" for seed in range(3)])):
        if any(k in signals for k in keys):
            result[name] = {v: joint([both.get(k, {}).get(v, OPEN) for k in keys])
                            for v in ("V11", "V12")}
    if "Q0" in signals:
        inside = result["inside"]["signals"]
        result["interior"] = {v: joint([inside.get(f"Q{s}", {}).get("interior", {}).get(v, OPEN)
                                        for s in range(3)]) for v in ("V11", "V12")}
    return result


def _pilot(value):
    """Keep the descriptive numbers but never issue verdicts on even documents."""
    if isinstance(value, dict):
        return {key: _pilot(v) for key, v in value.items()
                if key not in ("V11", "V12", "V12_components", "interior", "dense", "communities")}
    return value


def summarize(documents):
    traces, result = {}, {}
    for parity, name in enumerate(("pilot", "odd")):
        rows = documents[parity::2]
        if not rows:
            continue
        subset = {}
        accounts = np.average([r["accounts"] for r in rows], axis=0, weights=[r["n_tokens"] for r in rows])
        result[name] = dict(documents=len(rows), positions=sum(int(r["n_tokens"]) for r in rows),
                            accounts=dict(zip(("c", "p", "z", "a", "favorite_p", "favorite_z"), accounts)),
                            B=b_summary(rows, subset), C=c_summary(rows))
        if parity == 0:
            result[name] = _pilot(result[name])
        traces.update({name + "/" + k: v for k, v in subset.items()})
    return result, traces
