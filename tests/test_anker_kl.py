"""Offline checks for the per-query temperature fit and its noise correction."""

from __future__ import annotations

import pytest
import torch

from dauerfeuer.anker_kl import PARTS, decompose
from dauerfeuer.measure import pattern_kl64


def _causal(x):
    return x.masked_fill(torch.ones(x.shape[-2:], dtype=torch.bool).triu(1), -torch.inf)


def _fixed_sink(scores, mass):
    """Give each nontrivial row a prescribed mass at position zero."""
    out = _causal(scores).clone()
    out[..., 1:, 0] = out[..., 1:, 1:].logsumexp(-1) + torch.tensor(mass, dtype=out.dtype).logit()
    return out.log_softmax(-1)


def test_kl_and_moment_hold_for_each_query():
    g = torch.Generator().manual_seed(431)
    a, b = [_causal(torch.randn(2, 3, 17, 17, generator=g)) for _ in range(2)]
    b[0, 0, -1, 0] = -10000.  # exp(q_0) underflows
    a[0, 1, -1, 0] = 10000.   # exp(content) underflows
    b[1, 0, -1, 1:] = 0.      # constant arm, hence unidentified beta
    result = decompose(a, b)
    ka = pattern_kl64(a, b)
    assert all((result[k] >= 0.).all() for k in PARTS)
    torch.testing.assert_close(sum(result[k] for k in PARTS), ka, rtol=0, atol=1e-10)
    assert not result["ka"][..., 0].any()
    assert not result["temperature"][..., :2].any()
    assert result["temperature"][1, 0, -1] == 0.
    assert result["beta"][1, 0, -1] == 1.
    # Independent check of the projected law, not just the total.
    p, q = (v[..., 1:, 1:].double().log_softmax(-1) for v in (a, b))
    beta = result["beta"][..., 1:, None]
    fit = (beta * q).masked_fill(q.isneginf(), -torch.inf).log_softmax(-1)
    err = ((fit.exp() - p.exp()) * q.masked_fill(q.isneginf(), 0.)).sum(-1)
    assert err.abs().max() < 1e-10
    mass = 1 - result["sink_p"][..., 1:]
    for key, value in (("temperature", pattern_kl64(fit, q)), ("reorder", pattern_kl64(p, fit))):
        torch.testing.assert_close(result[key][..., 1:], mass * value, rtol=0, atol=1e-10)


def test_sink_only_is_all_dimmer():
    scores = torch.randn(2, 2, 15, 15, generator=torch.Generator().manual_seed(8), dtype=torch.float64)
    a, b = _fixed_sink(scores, .12), _fixed_sink(scores, .76)
    result = decompose(a, b)
    assert result["ka"].mean() > 0
    torch.testing.assert_close(result["dimmer"], result["ka"], atol=1e-12, rtol=0)
    for k in ("temperature", "reorder", "null"):
        assert result[k].abs().max() < 1e-12


@pytest.mark.parametrize("beta", [2.4, .3, -.75, 0.])
def test_content_scaling_at_fixed_sink_is_all_temperature(beta):
    scores = torch.randn(1, 3, 14, 14, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    a, b = _fixed_sink(beta * scores, .3), _fixed_sink(scores, .3)
    result = decompose(a, b, draws=0)
    assert result["ka"].mean() > 0
    torch.testing.assert_close(result["temperature"], result["ka"], atol=1e-11, rtol=0)
    assert (result["beta"][..., 2:] - beta).abs().max() < 1e-8


def test_noise_correction_preserves_signed_sum():
    g = torch.Generator().manual_seed(14)
    p = torch.randn(2, 3, 160, 160, generator=g)
    q = p + .25 * torch.randn(p.shape, generator=g)
    result = decompose(_causal(p), _causal(q))
    t = result["temperature"] - result["null"]
    r = result["reorder"] + result["null"]
    assert (t < 0).any()
    assert (t.mean() / result["ka"].mean()).abs() < .1
    torch.testing.assert_close(result["dimmer"] + t + r, result["ka"], atol=1e-10, rtol=0)


def test_open_row_and_tiny_contexts():
    a = torch.tensor([[[[.2, .3], [.8, .1]]]])
    b = -a
    result = decompose(a, b, open_first=True)
    assert (result["dimmer"] > 0).all()
    torch.testing.assert_close(result["dimmer"], pattern_kl64(a, b))
    solo = decompose(a[..., :1, :1], b[..., :1, :1])
    assert solo["dimmer"].item() == 0 and solo["sink_p"].item() == 1


def test_null_against_eight_explicit_two_key_draws():
    # With two content keys any nonconstant arm can match the target exactly.
    # Its temperature KL is the full conditional KL, without a numerical fit.
    p = torch.tensor([.87, .13], dtype=torch.float64)
    q = torch.tensor([.26, .74], dtype=torch.float64)
    a = _fixed_sink(p.log().new_zeros((1, 1, 3, 3)), .4)
    b = a.clone()
    a[..., -1, 1:] = (.6 * p).log()
    b[..., -1, 1:] = (.6 * q).log()
    actual = decompose(a, b, seed=418)
    g = torch.Generator().manual_seed(418)
    err = (q / p).log()
    center = err - p.dot(err)
    expected = 0.
    for _ in range(8):
        signs = 2 * torch.randint(2, (2, 2), dtype=torch.int8, generator=g)[1] - 1
        random_q = (p.log() + signs * center).log_softmax(-1)
        expected += .6 * p.dot(p.log() - random_q) / 8
    assert actual["null"][0, 0, -1].item() == pytest.approx(expected.item(), abs=1e-12)


def test_open_row_keeps_shared_draws_and_checks_the_mask():
    g = torch.Generator().manual_seed(123)
    p, q = [torch.randn(1, 1, 8, 8, generator=g) for _ in range(2)]
    a, b = _causal(p), _causal(q)
    standard = decompose(a, b)
    a[..., 0, :], b[..., 0, :] = p[..., 0, :], q[..., 0, :]
    opened = decompose(a, b, open_first=True)
    for key in standard:
        assert torch.equal(standard[key][..., 1:], opened[key][..., 1:])
    with pytest.raises(ValueError, match="mask"):
        decompose(a, b)


def test_temperature_escapes_newton_cycle():
    # Both bracket endpoints have tiny curvature. The old iteration exhausted
    # all 96 steps on this row even though the optimum is strictly interior.
    from dauerfeuer.anker_kl import _project

    scores = torch.tensor([[-4., -3., -25.]], dtype=torch.float64)
    p = scores.new_tensor([[61., 72., 1.]]) / 134.
    beta, temp = _project(p, scores, scores.isneginf())
    fit = (scores * beta[:, None]).log_softmax(-1)
    assert 0 < beta.item() < 1
    assert ((fit.exp() - p) * scores).sum().abs() < 1e-11
    expected = (p * (fit - scores.log_softmax(-1))).sum()
    assert temp.item() == pytest.approx(expected.item(), abs=1e-11)
