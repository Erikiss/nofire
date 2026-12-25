"""Statistics of the confirmatory analysis.

Unit of resampling is the evaluation document.  All arms and seeds are measured on the same
documents, so one set of resampled documents is shared by everything that is compared (paired
bootstrap).  Trained models are treated as fixed in the bootstrap; whether a difference
between arms exceeds the spread between seeds is a separate, explicit criterion
(:func:`seed_criterion`).

Resampling is expressed through weights: replicate ``r`` gives document ``d`` the weight
``count_r(d) / n_docs``.  A mean over documents is then ``W @ x`` and a ratio of two means is
the ratio of two such products, with the same ``W`` for numerator and denominator.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

PASS, FAIL, UNCLEAR, NA = "pass", "fail", "unclear", "na"


# --------------------------------------------------------------------------- bootstrap
def bootstrap_weights(n_docs: int, reps: int, seed: int) -> np.ndarray:
    """``[reps, n_docs]`` float64 weights of a document bootstrap (rows sum to 1)."""
    if n_docs < 1 or reps < 1:
        raise ValueError("need at least one document and one replicate")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_docs, size=(reps, n_docs))
    counts = np.zeros((reps, n_docs), dtype=np.float64)
    np.add.at(counts, (np.arange(reps)[:, None], idx), 1.0)
    return counts / n_docs


def boot_mean(per_doc: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Replicates of the mean over documents.  ``per_doc`` ``[n_docs, ...]`` -> ``[reps, ...]``.

    Documents with a NaN value make every replicate that draws them NaN: a statistic that is
    not defined on every document must be resampled as a ratio of sums instead."""
    per_doc = np.asarray(per_doc, dtype=np.float64)
    if per_doc.shape[0] != weights.shape[1]:
        raise ValueError(f"{per_doc.shape[0]} documents but weights for {weights.shape[1]}")
    return np.tensordot(weights, per_doc, axes=([1], [0]))


def boot_ratio(num_per_doc: np.ndarray, den_per_doc: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Replicates of ``sum_d num / sum_d den`` (NaN where the resampled denominator is 0)."""
    num, den = boot_mean(num_per_doc, weights), boot_mean(den_per_doc, weights)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den != 0, num / den, np.nan)


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Median of ``values`` with non-negative ``weights`` (lower weighted median; NaN if the
    total weight is 0)."""
    values, weights = np.asarray(values, dtype=np.float64), np.asarray(weights, dtype=np.float64)
    order = np.argsort(values, kind="stable")
    return _median_sorted(values[order], weights[order])


def _median_sorted(sorted_values: np.ndarray, sorted_weights: np.ndarray) -> float:
    total = sorted_weights.sum()
    if total <= 0:
        return float("nan")
    cum = np.cumsum(sorted_weights)
    return float(sorted_values[np.searchsorted(cum, 0.5 * total, side="left")])


def boot_median_over_links(values: np.ndarray, link_doc: np.ndarray, weights: np.ndarray,
                           max_cells: float = 2e9) -> np.ndarray:
    """Replicates of the median over links when DOCUMENTS are resampled.

    ``values`` ``[n_links]`` (NaN = undefined for that link, ignored), ``link_doc`` ``[n_links]``
    the document of each link.  A link gets the weight of its document.  If
    ``n_links * reps`` exceeds ``max_cells`` only the first ``max_cells / n_links`` replicates
    are computed; the returned array is shorter and its length says how many were used."""
    values = np.asarray(values, dtype=np.float64)
    link_doc = np.asarray(link_doc)
    keep = ~np.isnan(values)
    values, link_doc = values[keep], link_doc[keep]
    if values.size == 0:
        return np.full(weights.shape[0], np.nan)
    order = np.argsort(values, kind="stable")
    sv, sd = values[order], link_doc[order]
    reps = int(min(weights.shape[0], max(1, max_cells // max(1, values.size))))
    out = np.empty(reps)
    for r in range(reps):
        out[r] = _median_sorted(sv, weights[r, sd])
    return out


# --------------------------------------------------------------------------- estimates
@dataclass
class Estimate:
    """Point estimate on all documents, percentile interval and bootstrap p-value."""

    value: float
    lo: float
    hi: float
    p: float  # two-sided: 2 * min(P*(theta* <= null), P*(theta* >= null)), with the +1 correction
    null: float
    n_boot: int

    def to_dict(self) -> dict:
        return asdict(self)


def estimate(value: float, boot: np.ndarray, null: float = 0.0, level: float = 0.95) -> Estimate:
    boot = np.asarray(boot, dtype=np.float64)
    boot = boot[~np.isnan(boot)]
    if boot.size == 0 or np.isnan(value):
        return Estimate(float(value), float("nan"), float("nan"), float("nan"), null, 0)
    lo, hi = np.quantile(boot, [(1 - level) / 2, 1 - (1 - level) / 2])
    below = (np.sum(boot <= null) + 1) / (boot.size + 1)
    above = (np.sum(boot >= null) + 1) / (boot.size + 1)
    return Estimate(float(value), float(lo), float(hi), float(min(1.0, 2 * min(below, above))), null, int(boot.size))


def holm(pvalues: dict[str, float], alpha: float = 0.05, family_size: int | None = None) -> dict[str, dict]:
    """Holm step-down adjustment.

    ``family_size`` is the number of PLANNED tests; if some were not run (NaN) the family is
    not shrunk, so a partial analysis is never less strict than the complete one."""
    finite = {k: float(p) for k, p in pvalues.items() if p is not None and not np.isnan(p)}
    m = max(len(finite), family_size or 0)
    out: dict[str, dict] = {k: {"p": float("nan"), "p_adj": float("nan"), "reject": None}
                            for k in pvalues if k not in finite}
    running = 0.0
    for rank, (key, p) in enumerate(sorted(finite.items(), key=lambda kv: kv[1])):
        running = max(running, min(1.0, (m - rank) * p))
        out[key] = {"p": p, "p_adj": running, "reject": bool(running <= alpha)}
    return out


# --------------------------------------------------------------------------- seeds
def seed_criterion(a: np.ndarray, b: np.ndarray, factor: float = 2.0) -> dict:
    """Does the difference between two arms exceed the spread between seeds within an arm?

    ``a``, ``b``: one value per seed (same seeds, same order).  The criterion passes if every
    per-seed difference has the sign of the mean difference AND
    ``|mean(a) - mean(b)| > factor * s`` with ``s`` the pooled within-arm standard deviation
    over seeds, ``s^2 = (var(a) + var(b)) / 2`` (sample variances).  With ``factor = 2`` and
    three seeds this corresponds to a Welch t of about 2.45."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("seed-level values must be two vectors of equal length")
    n = a.size
    diff_seed = a - b
    diff = float(diff_seed.mean()) if n else float("nan")
    out = {"n_seeds": int(n), "diff": diff, "diff_per_seed": diff_seed.tolist(), "factor": factor}
    if n < 2 or np.isnan(diff_seed).any():
        return {**out, "sd_pooled": float("nan"), "sd_paired": float("nan"), "consistent_sign": None,
                "exceeds": None, "state": NA}
    sd_pooled = float(np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2))
    consistent = bool(diff != 0 and np.all(np.sign(diff_seed) == np.sign(diff)))
    exceeds = bool(abs(diff) > factor * sd_pooled)
    return {**out, "sd_pooled": sd_pooled, "sd_paired": float(diff_seed.std(ddof=1)),
            "consistent_sign": consistent, "exceeds": exceeds, "state": PASS if consistent and exceeds else FAIL}


# --------------------------------------------------------------------------- tri-state helpers
def all_states(states: list[str]) -> str:
    """Conjunction of tri-state results: any fail -> fail; else any unclear/na -> unclear; else pass."""
    if not states:
        return NA
    if FAIL in states:
        return FAIL
    if UNCLEAR in states or NA in states:
        return UNCLEAR
    return PASS
