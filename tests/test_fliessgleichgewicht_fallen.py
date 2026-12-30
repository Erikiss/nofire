"""Synthetic checks of confounds. No model, empirical activations or fitted weights."""

import numpy as np
import pytest

from dauerfeuer.fliessgleichgewicht_mass import Lag, Pairs, cross, flow, match
from dauerfeuer.fliessgleichgewicht_teile import interference


def _edges(forward, backward):
    i = np.repeat(np.arange(3), 10)
    step = [1] * forward + [-1] * backward + [0] * (10 - forward - backward)
    return np.column_stack([i, (i + np.tile(step, 3)) % 3])


def _isolated(edges, accept):
    # Four identical documents of disjoint length-two segments, each followed by a masked gap.
    z = np.pad(edges, ((0, 0), (0, 1), (0, 0))).reshape(-1, edges.shape[-1])
    return np.tile(z, (4, 1, 1)), np.tile(np.pad(accept, ((0, 0), (0, 1))).ravel(), (4, 1))


def test_destination_only_introduces_pair_kl_on_a_reversible_chain():
    # Exhaust all 4 x 4 independent flags. Acceptance probabilities given state are 1/4, 2/4, 3/4.
    edges = np.repeat(_edges(3, 3), 16, axis=0)
    flags = np.tile(np.indices((4, 4)).reshape(2, -1).T, (30, 1))
    accept = flags <= edges

    def pair_kl(keep):
        p = np.bincount(edges[keep] @ [3, 1]).reshape(3, 3) / keep.sum()
        return (p * np.log(p / p.T)).sum()

    assert pair_kl(accept[:, 1]) == pytest.approx(.15 * np.log(3))
    assert pair_kl(accept.all(1)) == 0
    x, mask = _isolated(np.eye(3)[edges], accept)
    assert flow(x, mask) == pytest.approx(0, abs=1e-14)


@pytest.fixture(scope="module")
def causal():
    # Reversible white noise passed through an untrained causal delay line.
    d, t, k = 24, 500, 10
    rng = np.random.default_rng(0)
    noise = rng.normal(size=(d, t + 1, k))
    x = np.concatenate([noise[:, 1:], noise[:, :-1]], axis=-1)
    mask = np.ones((d, t), bool)
    panels = []
    for _ in range(24):
        scores = x.reshape(d * t, 2 * k) @ rng.normal(size=(2 * k, 10))
        values = []
        for rate in (7, 30, 70):
            n = np.full(10, d * t * rate // 100)
            z = match(scores, n).reshape(d, t, -1)
            np.testing.assert_array_equal((z > 0).sum(axis=(0, 1)), n)
            values.append(flow(z, mask))
        panels.append(values)
    return noise[:, 1:], x, mask, np.array(panels), z


def test_causal_delay_inherits_flow_but_no_excess_in_exchangeable_readers(causal):
    noise, x, mask, panels, _ = causal
    iid, filtered = (flow(z, mask, binary=False) for z in (noise, x))
    print("White noise and delay line:", iid, filtered)
    assert abs(iid) < .01
    assert filtered == pytest.approx(10 / 2, abs=.1)
    # Adjacent random panels see the same input at exactly the same per-neuron rates.
    a, b = panels[::2].mean(0), panels[1::2].mean(0)
    print("Paired panel means at 7/30/70 percent:", a, b)
    assert np.all(a > .05) and np.all(b > .05)
    np.testing.assert_allclose(a, b, atol=.01)


def test_rate_confound_at_fixed_directions(causal):
    panels = causal[3]
    eta_squared = panels.mean(0).var() / panels.var()
    print("Rates, mean strength and variance share:", panels.mean(0), eta_squared)
    assert np.all(panels[:, 1:] > 2 * panels[:, :1])
    assert eta_squared > .8


def test_finite_sample_bias_after_temporal_shuffle(causal):
    _, _, mask, _, last_panel = causal
    z = last_panel.copy()
    rng = np.random.default_rng(1)
    pairs, estimates = Pairs(mask), []
    for _ in range(32):
        for doc in z:
            rng.shuffle(doc)
        lag = Lag(z, pairs)
        g = lag.gram()
        # Same covariance and area sums, with and without same-document products.
        naive = g.sum() / pairs.n.sum()**2
        corrected = cross(g, pairs.n, np.ones((1, len(z))))[0]
        estimates.append([naive, corrected])
    naive, corrected = np.mean(estimates, axis=0)
    print("Shuffle means, naive and corrected:", naive, corrected)
    assert naive > .003 and abs(corrected) < .0003
    assert np.min(np.array(estimates)[:, 1]) < 0


def test_additivity_can_hold_for_the_wrong_parts():
    # Both groups duplicate ring A and see only one bit each of B.
    # Counting A twice exactly hides the failure to capture B separately.
    a = 1 - np.eye(3)[_edges(6, 1)]
    rings = np.concatenate([a.repeat(len(a), axis=0), np.tile(a, (len(a), 1, 1))], axis=-1)
    z, mask = _isolated(rings[..., [0, 1, 3, 0, 1, 4]], np.ones(rings.shape[:2], bool))
    first, second = [0, 1, 2], [3, 4, 5]
    joint = flow(z, mask)
    summed = flow(z[..., first], mask) + flow(z[..., second], mask)
    interaction = interference(z, Pairs(mask), first, second)[0]
    print("False split, joint, summed and interference:", joint, summed, interaction)
    assert joint == pytest.approx(.75) and summed == pytest.approx(joint)
    assert interaction > 0
