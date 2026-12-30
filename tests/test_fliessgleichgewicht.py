"""Known answers first. No network, model, raster or training data."""
import numpy as np
import pytest

from dauerfeuer.fliessgleichgewicht_mass import Pairs, Lag, cross, flow, match, skew
from dauerfeuer.fliessgleichgewicht_teile import find_parts, interference


def ring(forward=6, backward=1):
    """Exact edge counts of the stationary three-state chain."""
    i = np.repeat(np.arange(3), 10)
    j = (i + np.tile([1]*forward + [-1]*backward + [0]*(10-forward-backward), 3)) % 3
    return 1 - np.eye(3)[np.stack((i, j), axis=1)]


def docs(edges, n=4):
    # Masked gaps separate edges, so there are no spurious transitions.
    z = np.tile(np.pad(edges, ((0, 0), (0, 1), (0, 0))).reshape(-1, edges.shape[-1]), (n, 1, 1))
    return z, np.tile([True, True, False], (n, len(edges)))


def test_01_ring():
    a, mask = docs(ring(3, 3))
    b, _ = docs(ring())
    for z in a, b:
        bits = z[mask]
        np.testing.assert_allclose(bits.mean(0), 2/3)
        np.testing.assert_allclose(bits.T @ bits / len(bits), (1+np.eye(3))/3)
    assert flow(a, mask) == pytest.approx(0, abs=1e-14)
    assert flow(b, mask) == pytest.approx(3/8)
    assert flow(b[:, :, :1], mask) == 0
    assert (0.6-0.1)*np.log(0.6/0.1) == pytest.approx(0.89587973)


def test_02_temporal_shuffle():
    rng = np.random.default_rng(23)
    z = 1 - np.eye(3)[np.tile(np.arange(3000) % 3, (32, 1))]
    mask = np.ones(z.shape[:2], bool)
    assert flow(z, mask) > 1
    for row in z:
        rng.shuffle(row)
    assert abs(flow(z, mask)) < .0001


def test_03_form():
    z, m = docs(ring())
    y = z[..., [2, 0, 0, 1]] * [1, 99, .03, 7]
    assert flow(y, m) == pytest.approx(flow(z, m))
    # The continuous statistic is also invariant in the decoded q/k basis.
    rot = np.linalg.qr(np.random.default_rng(14).normal(size=(3, 3)))[0]
    assert flow(z @ rot, m, binary=False) == pytest.approx(flow(z, m))


def test_04_parts():
    a = ring()
    z, mask = docs(np.concatenate([a.repeat(len(a), axis=0), np.tile(a, (len(a), 1, 1))], axis=2))
    first, second = find_parts(Lag(z, Pairs(mask)))
    assert {tuple(sorted(first)), tuple(sorted(second))} == {(0, 1, 2), (3, 4, 5)}
    assert interference(z, Pairs(mask), first, second)[0] == pytest.approx(0, abs=1e-15)
    # Each bit tests one property of EACH ring.
    mixed = z[..., [0,1,2,0,1,2]] * z[..., [3,4,5,4,5,3]]
    parts = find_parts(Lag(mixed, Pairs(mask)))
    assert interference(mixed, Pairs(mask), *parts)[0] > 1e-6


def test_05_symmetric_selection_and_opposite_currents():
    edges = ring(3, 3)
    z, mask = docs(edges)
    for subset in range(1, 8):
        keep = ((1 << z.argmin(-1)) & subset) != 0
        assert flow(z, mask & keep) == pytest.approx(0, abs=1e-14)
    z, mask = docs(np.concatenate([ring(), ring(1, 6)]))
    c = np.indices(mask.shape)[1] < mask.shape[1]//2
    assert flow(z, mask) == pytest.approx(0, abs=1e-14)
    forward, backward = (Lag(z, Pairs(mask & condition)) for condition in (c, ~c))
    np.testing.assert_allclose(forward.current, -backward.current, atol=1e-14)
    assert forward.current[0, 1] > 0
    assert flow(z, mask & c) == pytest.approx(.375)
    assert flow(z, mask & ~c) == pytest.approx(.375)


def test_original_documents_are_the_blocks():
    w = np.array([[2, 0, 0], [2, 1, 0], [1, 1, 1]])
    a = np.arange(1, 4)
    got = cross(np.outer(a, a), np.ones(3), w)
    assert np.isnan(got[0])
    np.testing.assert_allclose(got[1:], [2, 11/3])
    np.testing.assert_array_equal(Pairs(np.array([[0, 1, 1], [1, 0, 1]], bool)).n, [1, 0])


def test_rates_and_put():
    rng = np.random.default_rng(1)
    scores = rng.normal(size=(100, 4))
    counts = np.array([0, 7, 70, 100])
    z = match(scores, counts)
    np.testing.assert_array_equal((z > 0).sum(0), counts)
    x = np.tile(np.array([0., 1., 2., 0.])[None, :, None], (3, 1, 1))
    w = np.ones((1, 3))
    assert skew(x, w)[0, 0] < 0
    assert skew(x[:, ::-1], w)[0, 0] == pytest.approx(-skew(x, w)[0, 0])


def test_jointly_relabelled_and_duplicated_control_is_invariant():
    x, m = docs(ring())
    y, _ = docs(ring(4, 2))
    ix = [2, 1, 0, 1]
    assert flow(x[..., ix], m) - flow(y[..., ix], m) == pytest.approx(flow(x, m) - flow(y, m))
