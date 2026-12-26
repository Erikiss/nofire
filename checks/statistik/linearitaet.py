"""Residual share of the removal effect of one ReLU neuron after its mean and the best linear
approximation (docs/praeregistrierung.md, sections 13 and 14; docs/entscheidungen.md, section 9).

Model: pre-activation z ~ N(mu, 1) with firing rate p = P(z > 0) = Phi(mu).  The removal effect
is E[ReLU(z)^2]; what a constant plus a linear function of z cannot reproduce is
Var(ReLU z) - Cov(ReLU z, z)^2 (Var z = 1).  Closed form, checked by Monte Carlo at 20 %.

Usage: python checks/statistik/linearitaet.py
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def residual(p: float) -> float:
    mu = norm.ppf(p)
    phi, Phi = norm.pdf(mu), norm.cdf(mu)
    m1 = mu * Phi + phi  # E[ReLU z]
    m2 = (mu ** 2 + 1) * Phi + mu * phi  # E[ReLU(z)^2]
    cov = Phi  # Cov(ReLU z, z) = E[z ReLU z] - mu E[ReLU z] = Phi(mu)
    return (m2 - m1 ** 2 - cov ** 2) / m2


def main() -> None:
    for p in (0.07, 0.20, 0.30, 0.40, 0.50, 0.60, 0.80):
        print(f"rate {p * 100:4.0f} %: residual {residual(p) * 100:5.1f} %")
    print(f"residual 10 % at rate {brentq(lambda p: residual(p) - 0.10, 0.5, 0.9) * 100:.1f} %")
    rng = np.random.default_rng(0)
    z = rng.normal(norm.ppf(0.2), 1.0, 4_000_000)
    r = np.maximum(z, 0.0)
    design = np.stack([np.ones_like(z), z], 1)
    coef, *_ = np.linalg.lstsq(design, r, rcond=None)
    print(f"Monte Carlo at 20 %: residual {((r - design @ coef) ** 2).mean() / (r ** 2).mean() * 100:.1f} %")


if __name__ == "__main__":
    main()
