"""V15: paired difference of calibrated fractions for two head interventions."""

from __future__ import annotations

import numpy as np

from .entstehung_stats import FRACTIONS, REPS, SEED, _inverse, _number


def difference(curve, previous, induction):
    """Calibrate both mean damages in *each* draw of whole documents.

    The point estimate uses the first crossing for both cases. With ambiguous
    inverses, bound the difference in each draw before taking percentiles.
    """
    curve = np.asarray(curve, dtype=float)
    if curve.ndim != 2 or curve.shape[1] != len(FRACTIONS) or not len(curve):
        raise ValueError("Expected a nonempty document-by-fraction array")
    n = len(curve)
    if np.shape(previous) != (n,) or np.shape(induction) != (n,):
        raise ValueError("Expected two paired damage vectors, one value per document")
    docs = np.column_stack((curve, previous, induction)).astype(float, copy=False)
    if not np.isfinite(docs).all():
        raise ValueError("Non-finite damage")

    # Same document weights and leading point estimate as entstehung_stats.summarize.
    draws = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), size=REPS)
    means = np.vstack([np.ones(n), draws]) @ docs / n
    p0, p1, pl, ph = _inverse(means[:, :-2], means[:, -2])
    i0, i1, il, ih = _inverse(means[:, :-2], means[:, -1])
    lower, upper = p0 - i1, p1 - i0
    defined = np.isfinite(lower) & np.isfinite(upper)
    lo = hi = None
    if defined.all():
        lo = float(np.quantile(lower[1:], .025))
        hi = float(np.quantile(upper[1:], .975))
    return dict(value=_number(p0[0] - i0[0]), lo=lo, hi=hi,
                draws_undefined=int((~defined[1:]).sum()),
                draws_outside=int((pl | ph | il | ih)[1:].sum()))


def verdict(differences):
    """Evaluate only the joint native KA intervals at the two fixed checkpoints."""
    states = {}
    for step in (1000, 143000):
        row = differences.get(step)
        if step not in differences:
            state = "offen"
        elif row is None:
            state = "nicht prüfbar"
        elif any(v is None or not np.isfinite(v) for v in (row["lo"], row["hi"])):
            state = "offen"
        elif row["lo"] > row["hi"]:
            raise ValueError("Reversed difference interval")
        else:
            state = "bestätigt" if row["lo"] > 0 else "widerlegt" if row["hi"] < 0 else "offen"
        states[str(step)] = state
    # The hypothesis requires both comparisons. No induction group makes
    # the two-checkpoint test inapplicable, even with four previous heads.
    states["overall"] = next((s for s in ("nicht prüfbar", "widerlegt", "offen")
                              if s in states.values()), "bestätigt")
    return states
