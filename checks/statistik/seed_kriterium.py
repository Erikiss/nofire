"""Size and power of the seed criterion (docs/entscheidungen.md, section 9; docs/praeregistrierung.md,
sections 4, 13 and 14).

Simulates per-seed values of two arms, a = delta + e_a + c and b = e_b + c, with e ~ N(0, 1) per
arm and seed and an optional component c ~ N(0, shared^2) per seed that both arms share, and
applies ``dauerfeuer.stats.seed_criterion`` (vectorised here; checked against the package
function on a sample).  Reports, for n seeds, the share of draws in which

* the wording of the brief alone holds (|mean difference| > pooled SD within the two series),
* the full criterion holds (same sign in every seed, wording, paired t-test at 5 %).

Usage: python checks/statistik/seed_kriterium.py [draws]   (default 1 000 000, seed 12345)
"""
from __future__ import annotations

import sys

import numpy as np
from scipy import stats as st

from dauerfeuer.stats import seed_criterion


def criterion(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(wording alone, full criterion) per row of the (draws, n) arrays a and b."""
    n = a.shape[1]
    d = a - b
    diff = d.mean(1)
    sd_within = np.sqrt((a.var(1, ddof=1) + b.var(1, ddof=1)) / 2)
    sd_paired = d.std(1, ddof=1)
    tcrit = st.t.ppf(0.975, n - 1)
    consistent = (diff != 0) & np.all(np.sign(d) == np.sign(diff)[:, None], axis=1)
    wording = np.abs(diff) > sd_within
    paired = np.abs(diff) > tcrit * sd_paired / np.sqrt(n)
    return wording, consistent & wording & paired


def main(draws: int) -> None:
    rng = np.random.default_rng(12345)
    print(f"draws per cell: {draws}")
    print("n  delta  shared  wording_alone  full_criterion")
    for n in (3, 5):
        for delta in (0.0, 3.0, 5.0):
            for shared in (0.0, 3.0):
                common = rng.normal(size=(draws, n)) * shared
                a = rng.normal(size=(draws, n)) + common + delta
                b = rng.normal(size=(draws, n)) + common
                wording, full = criterion(a, b)
                print(f"{n}  {delta:4.1f}  {shared:5.1f}  {wording.mean() * 100:12.2f} %  {full.mean() * 100:13.2f} %")
    # the vectorised copy agrees with the package function
    common = rng.normal(size=(2000, 5)) * 3
    a = rng.normal(size=(2000, 5)) + common + 3
    b = rng.normal(size=(2000, 5)) + common
    _, full = criterion(a, b)
    pkg = np.array([seed_criterion(a[i], b[i])["met"] for i in range(2000)])
    print("vectorised copy agrees with dauerfeuer.stats.seed_criterion:", bool((full == pkg).all()))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000)
