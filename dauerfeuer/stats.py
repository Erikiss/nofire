"""Statistics of the confirmatory analysis (docs/praeregistrierung.md, section 4).

Unit of resampling is the evaluation document.  All arms and seeds are measured on the same
documents, so one set of resampled documents is shared by everything that is compared (paired
bootstrap).  Trained models are treated as fixed in the bootstrap; whether a difference
between arms exceeds the spread between seeds is a separate, explicit criterion
(:func:`seed_criterion`).

Resampling is expressed through weights: replicate ``r`` gives document ``d`` the weight
``count_r(d) / n_docs``.  A mean over documents is then ``W @ x`` and a ratio of two means is
the ratio of two such products, with the same ``W`` for numerator and denominator.

Every confirmatory estimand on KL values and credit shares is a ratio of two means over
documents (a mean is a ratio with denominator 1).  For those, :func:`estimate_ratio` reports
the LARGER of two p-values, the percentile p-value and the bootstrap-t p-value: the percentile
test alone is too liberal for right-skewed per-document values at the small levels a Holm
family needs, the bootstrap-t test alone fails when the denominator is weakly established.
If the standard error of the quantity is zero, or smaller than 1e-12 of the mean absolute value
of its document values, the percentile p-value applies alone (section 4, "p-Wert"); a standard
error at the level of rounding therefore gives the same p-value as an exact zero.  Above that
floor the standard error of every replicate is computed from the residuals around the estimate,
so that it does not cancel to rounding noise: the bootstrap-t p-value of a small but real
standard error is the one of the exact replicate values.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

PASS, FAIL, UNCLEAR, NA = "pass", "fail", "unclear", "na"

# a standard error below this fraction of the mean absolute document value counts as zero
SE_FLOOR_REL = 1e-12

# two-sided 5 % critical values of Student's t for 1..30 degrees of freedom
_T975 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160,
         2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056,
         2.052, 2.048, 2.045, 2.042)


def t_critical(df: int) -> float:
    """Two-sided 5 % critical value of Student's t (normal value beyond 30 degrees of freedom)."""
    if df < 1:
        raise ValueError("need at least one degree of freedom")
    return _T975[df - 1] if df <= len(_T975) else 1.960


# --------------------------------------------------------------------------- bootstrap
def bootstrap_weights(n_docs: int, reps: int, seed: int) -> np.ndarray:
    """``[reps, n_docs]`` float64 weights of a document bootstrap (rows sum to 1).

    Rows are drawn in order, in blocks of fixed size, so the first ``k`` rows do not depend on
    ``reps``: a statistic that uses fewer replicates uses a prefix of the same draws."""
    if n_docs < 1 or reps < 1:
        raise ValueError("need at least one document and one replicate")
    rng = np.random.default_rng(seed)
    out = np.empty((reps, n_docs), dtype=np.float64)
    block = 4096
    for lo in range(0, reps, block):
        idx = rng.integers(0, n_docs, size=(block, n_docs))[: reps - lo]
        counts = np.zeros(idx.shape, dtype=np.float64)
        np.add.at(counts, (np.arange(idx.shape[0])[:, None], idx), 1.0)
        out[lo:lo + block] = counts / n_docs
    return out


def boot_mean(per_doc: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Replicates of the mean over documents.  ``per_doc`` ``[n_docs, ...]`` -> ``[reps, ...]``.

    A quantity that is not defined on every document must be resampled as a ratio of sums
    (:func:`boot_ratio`); a NaN or inf here is an error."""
    per_doc = np.asarray(per_doc, dtype=np.float64)
    if per_doc.shape[0] != weights.shape[1]:
        raise ValueError(f"{per_doc.shape[0]} documents but weights for {weights.shape[1]}")
    if not np.isfinite(per_doc).all():
        raise ValueError("NaN or inf per document: resample as a ratio of sums")
    return np.tensordot(weights, per_doc, axes=([1], [0]))


def boot_ratio(num_per_doc: np.ndarray, den_per_doc: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Replicates of ``sum_d num / sum_d den`` (NaN where the resampled denominator is 0)."""
    num, den = boot_mean(num_per_doc, weights), boot_mean(den_per_doc, weights)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den != 0, num / den, np.nan)


# --------------------------------------------------------------------------- estimates
@dataclass
class Estimate:
    """Point estimate on all documents, 95 % percentile interval and two-sided p-value against
    ``null``.  ``p`` is what a test uses; ``p_percentile`` and ``p_t`` are its two parts (``p_t``
    is NaN for statistics without a bootstrap-t version, and where the percentile p-value applies
    alone because the standard error is zero or below ``SE_FLOOR_REL`` of the mean absolute
    document value).  ``n_invalid`` counts replicates
    without a value; they are counted in BOTH tails, which can only raise ``p``.  A test that
    cannot be computed has ``p = NaN`` and ``n_boot = 0``."""

    value: float
    lo: float
    hi: float
    p: float
    null: float
    n_boot: int
    p_percentile: float = float("nan")
    p_t: float = float("nan")
    n_invalid: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def _two_sided(n_le: int, n_ge: int, n_invalid: int, reps: int) -> float:
    """``2 * min(P(X <= x0), P(X >= x0))`` with the +1 correction; invalid replicates count in
    both tails."""
    below = (n_le + n_invalid + 1) / (reps + 1)
    above = (n_ge + n_invalid + 1) / (reps + 1)
    return float(min(1.0, 2.0 * min(below, above)))


def not_computable(value: float = float("nan"), null: float = float("nan")) -> Estimate:
    """The estimate of a test that could not be computed (stays in the Holm family)."""
    return Estimate(float(value), float("nan"), float("nan"), float("nan"), float(null), 0)


def estimate(value: float, boot: np.ndarray, null: float = 0.0, level: float = 0.95) -> Estimate:
    """Percentile interval and percentile p-value of any statistic from its replicates."""
    boot = np.asarray(boot, dtype=np.float64).ravel()
    if boot.size == 0 or np.isnan(value) or np.isnan(null):
        return not_computable(value, null)
    valid = boot[np.isfinite(boot)]
    n_invalid = int(boot.size - valid.size)
    if valid.size == 0:
        return not_computable(value, null)
    lo, hi = np.quantile(valid, [(1 - level) / 2, 1 - (1 - level) / 2])
    p = _two_sided(int(np.sum(valid <= null)), int(np.sum(valid >= null)), n_invalid, boot.size)
    return Estimate(float(value), float(lo), float(hi), p, float(null), int(boot.size), p, float("nan"),
                    n_invalid)


def estimate_ratio(num_per_doc: np.ndarray, den_per_doc: np.ndarray | None, weights: np.ndarray,
                   null: float = 0.0, level: float = 0.95) -> Estimate:
    """``theta = mean_d(num) / mean_d(den)`` (``den_per_doc=None``: the plain mean of ``num``).

    ``p = max(percentile p, bootstrap-t p)``.  The standard error is the delta-method value
    ``sqrt(mean_d((num_d - theta den_d)^2) / n) / |mean_d(den)|``, recomputed in every replicate
    with the replicate's own weights and estimate (expanded around ``theta``, so that it keeps
    its accuracy when it is small against ``theta``).  If it is zero, or smaller than
    ``SE_FLOOR_REL`` (1e-12) times the mean absolute document value
    ``mean_d(|num_d|) / |mean_d(den)|`` (the document values of theta on its own scale; for a
    plain mean ``mean_d |num_d|``), the percentile p-value applies alone and ``p_t`` is NaN
    (section 4, "p-Wert")."""
    num = np.asarray(num_per_doc, dtype=np.float64)
    if num.ndim != 1:
        raise ValueError("per-document values must be a vector")
    n = num.size
    den = np.ones(n) if den_per_doc is None else np.asarray(den_per_doc, dtype=np.float64)
    if den.shape != num.shape or weights.shape[1] != n:
        raise ValueError("numerator, denominator and weights disagree on the number of documents")
    if not (np.isfinite(num).all() and np.isfinite(den).all()):
        # NaN and inf alike: an unknown document value makes the test not computable (section 4,
        # "Fehlende Werte"); the caller decides that, this function refuses to guess
        raise ValueError("NaN or inf per document: every document needs a finite numerator and denominator")
    reps = weights.shape[0]
    N, D = float(num.mean()), float(den.mean())
    if D == 0 or np.isnan(null):
        return not_computable(float("nan") if D == 0 else N / D, null)
    theta = N / D
    se = float(np.sqrt(np.mean((num - theta * den) ** 2) / n) / abs(D))
    scale = float(np.mean(np.abs(num)) / abs(D))          # mean absolute document value of theta

    Nb, Db = weights @ num, weights @ den
    with np.errstate(divide="ignore", invalid="ignore"):
        tb = np.where(Db != 0, Nb / Db, np.nan)
        # sum_d w_d (num_d - t den_d)^2 with t = theta + delta, as three matrix products of the
        # residuals c_d = num_d - theta den_d.  Expanded around theta, not around 0: the terms
        # are then of the size of the result, so that it does not cancel to rounding noise when
        # the standard error is small against theta (it stays accurate down to SE_FLOOR_REL)
        c, delta = num - theta * den, tb - theta
        ss = weights @ (c * c) - 2.0 * delta * (weights @ (c * den)) + delta * delta * (weights @ (den * den))
        seb = np.sqrt(np.clip(ss, 0.0, None) / n) / np.abs(Db)
        tstat = (tb - theta) / seb
    ok = np.isfinite(tb)
    n_invalid = int(reps - ok.sum())
    if not ok.any():
        return not_computable(theta, null)
    lo, hi = np.quantile(tb[ok], [(1 - level) / 2, 1 - (1 - level) / 2])
    p_perc = _two_sided(int(np.sum(tb[ok] <= null)), int(np.sum(tb[ok] >= null)), n_invalid, reps)
    if se == 0 or se < SE_FLOOR_REL * scale:
        # no sampling error beyond rounding: the percentile p-value applies alone
        return Estimate(theta, float(lo), float(hi), p_perc, float(null), reps, p_perc, float("nan"), n_invalid)
    t0 = (theta - null) / se
    ok_t = np.isfinite(tstat)
    p_t = _two_sided(int(np.sum(tstat[ok_t] <= t0)), int(np.sum(tstat[ok_t] >= t0)), int(reps - ok_t.sum()), reps)
    return Estimate(theta, float(lo), float(hi), max(p_perc, p_t), float(null), reps, p_perc, p_t, n_invalid)


def holm(pvalues: dict[str, float], *, family_size: int, alpha: float = 0.05) -> dict[str, dict]:
    """Holm step-down adjustment over a family of ``family_size`` PLANNED tests.

    Tests that could not be computed (NaN) stay in the family and establish nothing, so a
    partial analysis is never less strict than the complete one.  ``reject`` needs
    ``p_adj < alpha`` (strictly)."""
    if len(pvalues) > family_size:
        raise ValueError(f"{len(pvalues)} tests for a family of {family_size}")
    finite = {k: float(p) for k, p in pvalues.items() if p is not None and not np.isnan(p)}
    out: dict[str, dict] = {k: {"p": float("nan"), "p_adj": float("nan"), "reject": False}
                            for k in pvalues if k not in finite}
    running = 0.0
    for rank, (key, p) in enumerate(sorted(finite.items(), key=lambda kv: (kv[1], kv[0]))):
        running = max(running, min(1.0, (family_size - rank) * p))
        out[key] = {"p": p, "p_adj": running, "reject": bool(running < alpha)}
    return out


def established(est: Estimate, holm_row: dict, side: str) -> bool:
    """Is ``theta > null`` (``side='>'``) or ``theta < null`` (``side='<'``) established: the
    Holm-adjusted test rejects AND the point estimate lies on that side."""
    if side not in (">", "<"):
        raise ValueError("side must be '>' or '<'")
    if not holm_row.get("reject") or np.isnan(est.value):
        return False
    return bool(est.value > est.null) if side == ">" else bool(est.value < est.null)


# --------------------------------------------------------------------------- medians over links
def lower_median(values: np.ndarray, weights: np.ndarray | None = None) -> float:
    """Lower weighted median: the smallest value up to which at least half of the weight lies.
    Non-finite values and values without weight are ignored; NaN if nothing remains."""
    values = np.asarray(values, dtype=np.float64).ravel()
    w = np.ones(values.size) if weights is None else np.asarray(weights, dtype=np.float64).ravel()
    keep = np.isfinite(values) & (w > 0)
    values, w = values[keep], w[keep]
    if values.size == 0:
        return float("nan")
    order = np.argsort(values, kind="stable")
    cum = np.cumsum(w[order])
    return float(values[order][np.searchsorted(cum, 0.5 * cum[-1] * (1 - 1e-12), side="left")])


def boot_median_over_links(values: np.ndarray, link_doc: np.ndarray, weights: np.ndarray,
                           max_bins: int = 8192, chunk: int = 2048) -> tuple[float, np.ndarray]:
    """Lower median over links and its replicates when DOCUMENTS are resampled.

    ``values`` ``[n_links]`` (non-finite = undefined for that link, ignored), ``link_doc``
    ``[n_links]`` the document index of each link.  A link gets the weight of its document.
    Values are grouped into at most ``max_bins`` bins: the distinct values if there are few
    enough (exact, e.g. for counts), otherwise equally filled bins represented by their largest
    value (the median is then exact up to one bin, i.e. 1 / ``max_bins`` of the links).
    Returns ``(point estimate, replicates [reps])``; EVERY replicate is computed, a replicate
    that draws no link is NaN."""
    values = np.asarray(values, dtype=np.float64).ravel()
    link_doc = np.asarray(link_doc).ravel()
    reps, n_docs = weights.shape
    keep = np.isfinite(values)
    values, link_doc = values[keep], link_doc[keep].astype(np.int64)
    if values.size == 0:
        return float("nan"), np.full(reps, np.nan)
    if link_doc.min() < 0 or link_doc.max() >= n_docs:
        raise ValueError("link_doc holds a document index outside the bootstrap weights")
    uniq, inv = np.unique(values, return_inverse=True)
    if uniq.size <= max_bins:
        bin_values, bin_of = uniq, inv
    else:
        order = np.argsort(values, kind="stable")
        rank = np.empty(values.size, dtype=np.int64)
        rank[order] = np.arange(values.size)
        bin_of = (rank * max_bins) // values.size
        bin_values = np.full(max_bins, -np.inf)
        np.maximum.at(bin_values, bin_of, values)
    hist = np.zeros((n_docs, bin_values.size))
    np.add.at(hist, (link_doc, bin_of), 1.0)

    def medians(w: np.ndarray) -> np.ndarray:
        cum = np.cumsum(w @ hist, axis=1)
        total = cum[:, -1]
        idx = (cum >= (0.5 * total * (1 - 1e-12))[:, None]).argmax(axis=1)
        return np.where(total > 0, bin_values[idx], np.nan)

    point = float(medians(np.full((1, n_docs), 1.0 / n_docs))[0])
    out = np.empty(reps)
    for lo in range(0, reps, chunk):
        out[lo:lo + chunk] = medians(weights[lo:lo + chunk])
    return point, out


# --------------------------------------------------------------------------- seeds
# the two readings of the seed criterion that section 13 leaves open ("Seed-Kriterium"), the
# default first: the wording of the brief plus sign and paired t-test, or sign and paired t-test only
SEED_CRITERION_MODES = ("wortlaut_plus", "vorzeichen_t")


def seed_criterion(a: np.ndarray, b: np.ndarray, mode: str = "wortlaut_plus") -> dict:
    """Does the difference between two series of per-seed values count against the spread
    between seeds?

    ``a``, ``b``: one value per seed (same seeds, same order; arms of one seed share data order
    and starting basis).  With ``d = a - b`` per seed the three clauses are

    1. ``consistent_sign``: every ``d`` has the sign of the mean difference;
    2. ``exceeds_within_sd``: ``|mean(d)|`` is larger than the pooled standard deviation over
       seeds WITHIN the two series, ``sqrt((var(a) + var(b)) / 2)`` (the wording of the brief);
    3. ``paired_t``: ``|mean(d)| > t(0.975, n - 1) * sd(d) / sqrt(n)``, the paired t-test over
       seeds at the two-sided 5 % level.

    ``mode`` (:data:`SEED_CRITERION_MODES`; docs/praeregistrierung.md, section 13, row
    "Seed-Kriterium"): with "wortlaut_plus" (the default, section 4) the criterion is met if all
    three hold; with "vorzeichen_t" ("nur Vorzeichen und gepaarter t-Test") if clauses 1 and 3
    hold.  All three clauses are reported in both modes, and ``mode`` names the one ``met`` uses.

    ``met`` is ``True``/``False``, or ``None`` if it cannot be evaluated (fewer than two seeds,
    a missing value).  An unmet criterion means "not shown", never "refuted"."""
    if mode not in SEED_CRITERION_MODES:
        raise ValueError(f"mode must be one of {list(SEED_CRITERION_MODES)}, not {mode!r}")
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("seed-level values must be two vectors of equal length")
    n = a.size
    d = a - b
    out = {"n_seeds": int(n), "diff": float(d.mean()) if n else float("nan"), "diff_per_seed": d.tolist(),
           "sd_within": float("nan"), "sd_paired": float("nan"), "t_critical": float("nan"),
           "consistent_sign": None, "exceeds_within_sd": None, "paired_t": None, "met": None, "mode": mode}
    if n < 2 or np.isnan(d).any():
        return out
    diff = out["diff"]
    sd_within = float(np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2))
    sd_paired = float(d.std(ddof=1))
    tcrit = t_critical(n - 1)
    consistent = bool(diff != 0 and np.all(np.sign(d) == np.sign(diff)))
    exceeds = bool(abs(diff) > sd_within)
    paired = bool(abs(diff) > tcrit * sd_paired / np.sqrt(n))
    met = consistent and paired and (exceeds or mode == "vorzeichen_t")
    return {**out, "sd_within": sd_within, "sd_paired": sd_paired, "t_critical": tcrit,
            "consistent_sign": consistent, "exceeds_within_sd": exceeds, "paired_t": paired,
            "met": bool(met)}


def every_seed(values: np.ndarray, side: str, threshold: float | np.ndarray) -> bool | None:
    """Is the per-seed value on the given side of ``threshold`` (a number or one value per
    seed) in EVERY seed?  ``None`` if a seed has no value: the clause can then not be evaluated."""
    values = np.asarray(values, dtype=np.float64).ravel()
    thr = np.broadcast_to(np.asarray(threshold, dtype=np.float64), values.shape)
    if side not in (">", "<", ">=", "<="):
        raise ValueError("side must be one of > < >= <=")
    if values.size == 0 or np.isnan(values).any() or np.isnan(thr).any():
        return None
    cmp = {">": np.greater, "<": np.less, ">=": np.greater_equal, "<=": np.less_equal}[side]
    return bool(np.all(cmp(values, thr)))
