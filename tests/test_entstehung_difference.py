"""V15 depends on paired draws, the direction of subtraction and two checkpoints."""

import json

import numpy as np
import pytest

from dauerfeuer.entstehung_difference import difference, verdict
from dauerfeuer.entstehung_stats import FRACTIONS, REPS, summarize


def test_paired_inversion_in_each_draw_of_documents():
    # Vary scale and shift both effects together. The individual intervals
    # overlap, but their paired difference is exactly .01 for every draw.
    scale = np.arange(1, 17)
    curve = np.outer(scale, FRACTIONS)
    induction = scale * np.linspace(.1, .8, len(scale))
    previous = induction + scale * .01
    rows = summarize(curve, dict(p=previous, i=induction))["cases"]
    assert rows["p"]["f"]["lo"] < rows["i"]["f"]["hi"]
    paired = difference(curve, previous, induction)
    for key in ("value", "lo", "hi"):
        assert paired[key] == pytest.approx(.01)
    assert paired["draws_undefined"] == paired["draws_outside"] == 0
    shuffled = difference(curve, previous, induction[::-1])
    assert shuffled["value"] == pytest.approx(.01)
    assert shuffled["lo"] < 0 < shuffled["hi"]


def test_first_solution_and_ambiguity_in_both_directions():
    curve = np.tile([0, 1, 2, 2, 4, 5, 7, 8, 1, 2, 3, 5], (2, 1))
    # The previous intervention has crossings at .1, .2 and .8 among others.
    # The induction intervention reaches 1 at both .05 and .7.
    result = difference(curve, [2, 2], [1, 1])
    assert result["value"] == pytest.approx(.1 - .05)
    assert result["lo"] == pytest.approx(.1 - .7)
    assert result["hi"] == pytest.approx(.8 - .05)
    saturated = difference(curve, [10, 10], [-1, -1])
    assert saturated["value"] == 1 and saturated["draws_outside"] == REPS


def test_undefined_draws_do_not_silently_leave_the_interval():
    curve = np.outer([0., 1.], np.square(FRACTIONS))
    partial = difference(curve, [0, .04], [0, .01])
    assert partial["value"] == pytest.approx(.1)
    assert 0 < partial["draws_undefined"] < REPS
    assert partial["lo"] is partial["hi"] is None
    empty = difference(0 * curve, [0, 0], [0, 0])
    assert empty["value"] is None and empty["draws_undefined"] == REPS
    assert verdict({1000: partial, 143000: empty})["overall"] == "offen"
    json.dumps([partial, empty], allow_nan=False)
    for c, p in [(curve[:, 1:], [1, 2]), (curve, [1]), (curve, [np.inf, 0])]:
        with pytest.raises(ValueError):
            difference(c, p, [0, 1])


def test_two_strict_intervals_and_missing_induction_heads():
    positive = dict(lo=.01, hi=.02)
    assert verdict({1000: positive, 143000: positive})["overall"] == "bestätigt"
    assert verdict({1000: positive, 143000: dict(lo=-.02, hi=-.01)})["overall"] == "widerlegt"
    for row in (dict(lo=0, hi=.1), dict(lo=-.1, hi=0), dict(lo=-.1, hi=.1)):
        assert verdict({1000: row, 143000: positive})["overall"] == "offen"
    assert verdict({1000: positive})["overall"] == "offen"
    assert verdict({1000: None, 143000: positive}) == {
        "1000": "nicht prüfbar", "143000": "bestätigt", "overall": "nicht prüfbar"}
