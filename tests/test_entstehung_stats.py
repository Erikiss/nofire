"""Calibration checks including a synthetic ReLU attention head."""

import math

import numpy as np
import pytest
import torch

from dauerfeuer.entstehung_stats import FRACTIONS, REPS, decide, mix, summarize
from dauerfeuer.measure import pattern_kl64


def test_joint_mix_endpoints_and_coefficient():
    y = torch.arange(12).view(3, 2, 2).float()
    mu, other = y.mean(0), y.flip(0) + 3
    assert torch.equal(mix(y, mu, other, 0), y)
    assert torch.equal(mix(y, mu, other, 1), mu.expand_as(y))
    torch.testing.assert_close(mix(y, mu, other, .5), (other + y) / 2)
    torch.testing.assert_close(mix(y, mu, other, .2), mu + .8 * (y - mu) + .4 * (other - mu))
    with pytest.raises(ValueError):
        mix(y, mu, other, 1.01)


def test_invert_after_averaging_and_pair_within_draw():
    # Large between-document variability, but exact proportionality in every draw.
    size = np.arange(1, 21, dtype=float)
    curve = size[:, None] * np.square(FRACTIONS)
    cases = dict(paired=size * .025, unpaired=size[::-1] * .025)
    rows = summarize(curve, cases)["cases"]
    assert rows["paired"]["S"]["lo"] < rows["paired"]["S"]["hi"]
    for name in ("value", "lo", "hi"):
        assert rows["paired"]["f"][name] == pytest.approx(.15)
    assert rows["unpaired"]["f"]["value"] == pytest.approx(.15)
    assert rows["unpaired"]["f"]["lo"] < .15 < rows["unpaired"]["f"]["hi"]


def test_inversion_keeps_ambiguity_undefined_draws_and_saturation_visible():
    curve = np.tile([0, 1, 2, 2, 4, 5, 7, 8, 1, 2, 3, 5], (2, 1))
    cases = dict(multiple=[2, 2], low=[-1, -1], high=[10, 10])
    rows = summarize(curve, cases)["cases"]
    assert rows["multiple"]["f"] == dict(value=.1, lo=.1, hi=.8, last=.8)
    assert rows["low"]["outside"] == "below" and rows["low"]["f"]["value"] == 0
    assert rows["high"]["outside"] == "above" and rows["high"]["f"]["value"] == 1
    assert rows["high"]["draws_outside"] == REPS
    curve[1] = 0
    row = summarize(curve, cases)["cases"]["multiple"]
    assert 0 < row["draws_undefined"] < REPS and row["f"]["lo"] is row["f"]["hi"] is None
    row = summarize(curve * 0, {"absent": [0, 0]})["cases"]["absent"]
    assert row["f"]["value"] is None and row["draws_undefined"] == REPS
    with pytest.raises(ValueError):
        summarize(curve, {"missing": [1]})
    with pytest.raises(ValueError):
        summarize(curve, {"bad": [1, np.inf]})


def test_final_predictions_are_independent_strict_and_require_all_seeds():
    strong = dict(lo=.51, hi=.6)
    weak = dict(lo=.03, hi=.09)
    assert decide([strong] * 3, [weak] * 3) == dict(V13="bestätigt", V14="bestätigt")
    assert decide([strong, weak, strong], [weak, weak, strong]) == dict(V13="widerlegt", V14="widerlegt")
    assert decide([strong, strong, dict(lo=.5, hi=.6)], [weak, dict(lo=.01, hi=.1), weak]) == dict(
        V13="offen", V14="offen")
    assert decide([dict(lo=None, hi=None)] * 3, None) == dict(V13="offen", V14="nicht prüfbar")
    with pytest.raises(ValueError):
        decide([strong], None)


def _relu_control():
    """One causal head. Local and context features are independent and identically distributed.

    Each group writes through the same matrix, scaled by sqrt(1-f) and sqrt(f)
    respectively. Its population variance share is thus known *before* calibration.
    Fit the token table with independent contexts. No table rows are donors.
    """
    g = torch.Generator().manual_seed(1314)
    n, t, d, h, vocab = 24, 512, 16, 96, 1024
    # b = normal quantile at .70. Exact moments of ReLU(N(0,1) + b).
    b = .52440051
    mean = .7 * b + math.exp(-b ** 2 / 2) / math.sqrt(2 * math.pi)
    sd = math.sqrt(.7 + b * mean - mean ** 2)
    w = torch.randn(h, 2 * d, generator=g) / math.sqrt(h)

    def project(pre):
        activations = pre.relu()
        assert .69 < (activations > 0).float().mean() < .71
        return ((activations - mean) / sd) @ w

    ids = torch.randint(0, vocab, (n, t), generator=g)
    local = project(torch.randn(vocab, h, generator=g) + b)[ids]
    context = project(torch.randn(n, t, h, generator=g) + b)
    held = project(torch.randn(vocab, 128, h, generator=g) + b).mean(1)[ids]
    other_doc = torch.arange(n).roll(1)[:, None]
    donor_pos = torch.randint(0, t, (n, t), generator=g)
    # Pre-rotation static query plus dynamic Q and K. To keep this a small
    # CPU check, measure every 16th query with its full admissible key set.
    idx = torch.arange(15, t, 16)
    mask = torch.arange(t)[None, :] > idx[:, None]
    angles = torch.arange(t)[:, None] * torch.exp(-torch.arange(d // 2) / 3)

    def rotate(x):
        a, b = x.chunk(2, -1)
        return torch.cat((a * angles.cos() - b * angles.sin(), a * angles.sin() + b * angles.cos()), -1)

    def scores(y):
        q, k = y.chunk(2, -1)
        q = rotate(q * math.sqrt(.1) + math.sqrt(.9))[:, idx]
        return (q @ rotate(k).transpose(1, 2) * 4.25 / math.sqrt(d)).masked_fill(mask, -torch.inf)

    for f in (.05, .1, .15, .25, .5, .75):
        own = local * math.sqrt(1 - f)
        y = own + context * math.sqrt(f)
        mu, donor = y.mean((0, 1)), y[other_doc, donor_pos]
        native = scores(y)

        def damage(v):
            # The unperturbed reference is exact, so the subtracted KL is zero.
            return pattern_kl64(native, scores(v)).mean(1).numpy()

        curve = np.stack([damage(mix(y, mu, donor, x)) for x in FRACTIONS], axis=1)
        # Context clamped to its population mean, or disrupted by additionally
        # silencing all context neurons instead of preserving their intercept.
        shift = torch.full((h,), -mean / sd) @ w * math.sqrt(f)
        cases = dict(table=damage(own + held * math.sqrt(f)), state=damage(own), shifted=damage(own + shift))
        rows = summarize(curve, cases)["cases"]
        maximum = curve[:, -1].mean()
        yield f, maximum, cases["table"].mean() / maximum, {k: r["f"]["value"] for k, r in rows.items()}


def test_relu_control():
    for f, reference, raw, estimates in _relu_control():
        print(f"f={f:.2f} S(mean)={reference:.4f} raw={raw:.4f} {estimates}")
        assert 3.5 < reference < 4.2
        assert abs(estimates["table"] - f) < .02
        if f <= .15:
            assert abs(estimates["state"] - f) < .02
            assert estimates["shifted"] > f + .02
        if f == .5:
            assert .6 < raw < .7
