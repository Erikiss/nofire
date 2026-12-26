"""How much the arm-specific document noise of ``sim.py`` moves the per-seed means of one arm.

    python checks/kennlinie/doc_noise.py [--n 200]

Bundles only: no analysis, the package is not imported, nothing is written.  World H1; A2 and
A2dense have the same level there, so their per-seed difference holds no level and no shared
seed part.  Unit: the mean over seeds of A1's per-seed mean (about KL(A1)), in %.

* ``tau = 0``: the document part alone (``make_bundle`` with its own keys,
  ``SeedSequence([20261227, setting])``).
* ``tau = 1 %``: the experiments of the stored runs (``bundle_for``, shared part 0, idx = setting
  + 9 j): seed effect and document part together, as the analysis sees them.

For one arm, "gesamt" is sd(difference) / sqrt(2) over all bundles and seeds; "je Seed" is the
pooled sd over the seeds within a bundle, / sqrt(2) -- the part that the seed criterion and the
"in jedem Seed" clauses see.
"""
from __future__ import annotations

import argparse
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np  # noqa: E402

import sim  # noqa: E402


def _per_seed(b: dict, arm: str, m: str) -> np.ndarray:
    return np.asarray(b["arms"][arm]["kl"]["primary"][m]).mean(axis=1)


def spread(bundles: list[dict]) -> dict:
    """measure -> (gesamt, je Seed) in % of KL(A1)."""
    out = {}
    for m in sim.MEAS:
        d = np.array([(_per_seed(b, "A2", m) - _per_seed(b, "A2dense", m)) / _per_seed(b, "A1", m).mean()
                      for b in bundles])
        out[m] = (100 * d.std(ddof=1) / np.sqrt(2), 100 * np.sqrt(d.var(axis=1, ddof=1).mean()) / np.sqrt(2))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--n", type=int, default=200, help="bundles per (sg, su) setting")
    a = ap.parse_args(argv)
    de = lambda x: f"{x:.2f}".replace(".", ",")          # noqa: E731
    print("| sg | su | τ = 0: KA gesamt / je Seed | τ = 0: KN gesamt / je Seed "
          "| τ = 1 %: KA gesamt / je Seed | τ = 1 %: KN gesamt / je Seed |")
    print("|---:|---:|---:|---:|---:|---:|")
    for k in range(len(sim.SG) * len(sim.SU)):
        sg, su = sim.settings(k)
        rng = np.random.default_rng(np.random.SeedSequence([20261227, k]))
        x = spread([sim.make_bundle(rng, sim.WORLDS["H1"], 0.0, 0.0, sg, su, S=3) for _ in range(a.n)])
        y = spread([sim.bundle_for("H1", 0.01, 0.0, k + 9 * j, 3)[0] for j in range(a.n)])
        print(f"| {de(sg)} | {de(su)} | " + " | ".join(f"{de(r[m][0])} / {de(r[m][1])}" for r in (x, y) for m in sim.MEAS)
              + " |", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
