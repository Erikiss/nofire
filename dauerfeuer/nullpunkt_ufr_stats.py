"""Signed attention mass for V8 and paired recovery fractions for the N2 holdout."""

from __future__ import annotations

import numpy as np
import torch

from .entropie_stats import draws, interval
from .measure import logp64
from .nullpunkt_measure import GROUPS, SPLIT_ATOL
from .nullpunkt_stats import METRICS, REPS, _mean, _pool, _ratio, judge

V8 = ("Nach Nullsetzen des dichten A2-Blocks auf Q und K verliert Key 0 Gewicht gegenüber A2 "
      "und die übrigen zulässigen Keys gewinnen in Summe gegenüber nativ, in jeder Head-Klasse.")
RULE = ("Fenster 0, alle Dokumente. Je Query ab query_min ist B das Gewicht auf Key 0 und C die "
        "Summe auf 1 bis t einschließlich. Beide Kontraste B(A2) − B(Null) und C(Null) − C(nativ) "
        "sollen positiv sein. Gleiche Gewichte je Query, Head in der Klasse, Dokument und Seed. "
        "Gepaarte 95-%-Perzentilintervalle über ganze Dokumente im Seed-Mittel, ohne Mehrfachkorrektur. "
        "Je Klasse bestätigt bei zwei strikt positiven Untergrenzen, widerlegt bei mindestens einer "
        "strikt negativen Obergrenze, sonst offen. Insgesamt gilt dieselbe Regel über alle sechs "
        "Kontraste. Einzelne Seeds, alle Heads zusammen, Gewinne, Verluste und der Saldo auf nativ "
        "starken Inhalts-Keys ab strong_min sind deskriptiv.")
PRECISION = ("Für V8 zählt ein Kontrast mit Betrag bis split_atol im Original oder in einer Ziehung "
             "als null. Damit entscheidet Rundung bei gleicher Senkenmasse nicht über die Richtung.")
N2_RULE = ("Je Ziel separat auf ungeraden Zeilen, alle Queries. 1 − S(Ersatz)/S(Null) für Strommittel "
           "und zielgleichen Fit. Verhältnis der mittleren Schäden relativ zu A2 je Ziehung, nur bei "
           "positivem Nenner, ohne Beschneidung. Fits auf geraden Zeilen bleiben fest.")
DEPTH = ("Rekursion verlangt beide V8-Richtungen je Schicht und besetzter Klasse. V7 misst das nicht. "
         "Zusätzliche deskriptive Tiefenvorhersage je Klasse für die nativen Endstände in V7: "
         "Key 0 hat bei 410M und bei 1.4B (je 24 Schichten) mehr Gewicht als bei 1B (16). "
         "Beide Differenzen positiv stützen die Richtung, eine negative widerspricht ihr, "
         "sonst oder bei fehlender Klasse offen. Keine Änderung der V7-Regel.")


def masses(native, intact, zero, query_min, strong_min):
    """Reduce [batch, head, query, key] to document/head means, without conditioning on key > 0."""
    if (native.ndim != 4 or not native.shape == intact.shape == zero.shape
            or native.shape[-2] != native.shape[-1] or not 1 <= query_min < native.shape[-1]):
        raise ValueError("Expected aligned square causal patterns with nonempty query range")
    length = native.shape[-1]
    future = torch.ones(length, length, device=native.device, dtype=torch.bool).triu(1)[query_min:]

    def probabilities(logp, *, keys=True):
        p = logp64(logp[:, query_min:]).exp_()
        sink = p[..., 0]
        content = p[..., 1:].sum(-1)
        if (not torch.allclose(sink + content, torch.ones_like(sink), rtol=0, atol=SPLIT_ATOL)
                or torch.any(p.masked_fill(~future, 0) != 0)):
            raise ValueError("Invalid or noncausal attention mass")
        return (sink, content, p[..., 1:]) if keys else (sink.clone(), content)

    # Bound additional GPU storage by one document, independent of the model batch size.
    def document(p, a, z):
        ba, ca = probabilities(a, keys=False)
        bp, cp, ref = probabilities(p)
        bz, cz, other = probabilities(z)
        delta = other - ref
        gain = delta.clamp_min(0).sum(-1)
        loss = (-delta).clamp_min_(0).sum(-1)
        strong = delta.masked_fill(ref < strong_min, 0).sum(-1)
        if not torch.allclose(gain - loss, bp - bz, rtol=0, atol=SPLIT_ATOL):
            raise ValueError("Signed key contributions do not close")
        return torch.stack([bp, ba, bz, cp, ca, cz, gain, loss, strong]).mean(-1)

    rows = [document(p, a, z) for p, a, z in zip(native, intact, zero, strict=True)]
    names = ("sink_native", "sink_A2", "sink_zero", "content_native", "content_A2",
             "content_zero", "gain", "loss", "strong")
    return dict(zip(names, torch.stack(rows, dim=1).cpu().numpy(), strict=True))


def brake(records, classes, seed):
    """Pair within document, then use the same draws for all heads, arms and seeds."""
    n = len(next(iter(records.values()))["sink_native"])
    weights = draws(n, REPS, seed)
    if set(classes) != set(GROUPS) - {"all"}:
        raise ValueError("V8 requires all three head classes")
    pooled = {}
    for name in next(iter(records.values())):
        values = np.stack([r[name] for r in records.values()])
        if values.shape[1:] != (n, len(classes)) or not np.isfinite(values).all():
            raise ValueError("Invalid V8 measurements")
        pooled[name] = values.mean(0)
    results = {}
    for key, data in [*records.items(), ("pooled", pooled)]:
        groups, contrasts = {}, {}
        for group in GROUPS:
            heads = [i for i, c in enumerate(classes) if group == "all" or c == group]
            doc = {k: x[:, heads].mean(1) for k, x in data.items()}
            changes = dict(sink_drop=weights @ (doc["sink_A2"] - doc["sink_zero"]),
                           content_excess=weights @ (doc["content_zero"] - doc["content_native"]))
            for v in changes.values():
                v[np.abs(v) <= SPLIT_ATOL] = 0.
            groups[group] = dict(heads=heads, decision=judge(changes),
                                 mass={k: interval(weights @ v) for k, v in doc.items()})
            if group != "all":
                contrasts.update({group + "_" + k: v for k, v in changes.items()})
        results[key] = dict(groups=groups, decision=judge(contrasts))
    return results


def _recover(x, metric, weights):
    # BASE stages are per token over all rows. Fits are already per odd document.
    a2 = x["A2"][1::2].mean(1)
    damage = {label: _mean(weights, values - a2) for label, values in (
        ("zero", x["0"][1::2].mean(1)), ("mean", x["1"][1::2].mean(1)), ("fit", x["fit_" + metric]))}
    shares = {k: interval(1 - _ratio(damage[k], damage["zero"])) for k in ("mean", "fit")}
    return dict(shares=shares, valid_draws=int((damage["zero"][1:] > 0).sum()),
                damage={k: interval(v) for k, v in damage.items()})


def recovery(measurements, seed):
    """Use the same pooling and odd document draws as N2, then take ratios within draws."""
    n = len(next(iter(measurements.values()))["all"]["KA"]["A2"])
    weights = draws(n // 2, REPS, seed)
    results = {}
    for key, rows in [*measurements.items(), ("pooled", _pool(list(measurements.values())))]:
        results[key] = {g: {m: _recover(rows[g][m], m, weights) for m in METRICS} for g in GROUPS}
    return results
