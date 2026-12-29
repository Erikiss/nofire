"""Synthetic CPU checks for the two reference arms of V8 and the held-out N2 ratio."""

from pathlib import Path

import numpy as np
import pytest
import torch

from dauerfeuer import nullpunkt_ufr as runner, nullpunkt_ufr_stats as ufr
from dauerfeuer.communities_io import Ledger
from dauerfeuer.entropie_stats import draws
from dauerfeuer.nullpunkt_ufr_toy import CLASSES, patterns, toy


def test_checked_in_prediction_matches_run_protocol():
    book = Ledger(Path(__file__).resolve().parents[1] / "checks/ufr")
    assert book.get("vorhersagen") == [runner.protocol(runner.base.load_config(runner.base.CONFIG))]
    assert book.get("praezisierung") == [{"v8_precision": ufr.PRECISION}]


def test_two_distinct_brake_contrasts_and_controls():
    cases = toy()
    assert [r["status"] for r in cases.values()] == ["bestätigt", "widerlegt", "offen", "widerlegt"]
    first = cases["Bremse"]["contrasts"]
    for key, value in (("sink_drop", .4), ("content_excess", .3)):
        assert first[key]["n_boot"] == 2000
        assert first[key]["lo"] == pytest.approx(value)
        assert first[key]["hi"] == pytest.approx(value)


def _last_query(weights):
    probs = torch.eye(3, dtype=torch.float64)
    probs[2] = torch.tensor(weights, dtype=probs.dtype)
    return probs.log().expand(3, 3, -1, -1)


@pytest.mark.parametrize("last", [.6, .6000000000000001])
def test_redistribution_without_sink_change_is_open(last):
    ref = _last_query([.1, .1, .8])
    zero = _last_query([.1, .3, last])
    a2 = _last_query([.4, .4, .2])
    rows = ufr.masses(ref, a2, zero, 2, .3)
    np.testing.assert_allclose(rows["gain"], .2)
    np.testing.assert_allclose(rows["loss"], .2)
    np.testing.assert_allclose(rows["strong"], -.2)
    assert ufr.brake({"0": rows}, CLASSES, 0)["pooled"]["decision"]["status"] == "offen"


def test_content_mass_can_grow_while_native_strong_keys_lose():
    ref = _last_query([.4, .5, .1])
    zero = _last_query([.2, .2, .6])
    a2 = _last_query([.7, .2, .1])
    rows = ufr.masses(ref, a2, zero, 2, .3)
    for name, value in dict(sink_zero=.2, sink_native=.4, sink_A2=.7, content_zero=.8,
                            content_native=.6, content_A2=.3, strong=-.3, gain=.5, loss=.3).items():
        np.testing.assert_allclose(rows[name], value)


def test_conjunction_not_determined_by_grand_mean():
    rows = ufr.masses(*patterns([.7, .7, .1], [.6, .6, .6], .2), 1, .3)
    result = ufr.brake({"0": rows}, CLASSES, 0)["pooled"]
    assert result["groups"]["all"]["decision"]["status"] == "bestätigt"
    assert result["groups"]["content"]["decision"]["status"] == "widerlegt"
    assert result["decision"]["status"] == "widerlegt"
    assert len(result["decision"]["contrasts"]) == 6


def test_signed_contrasts_paired_over_documents_and_seeds():
    records = {}
    for seed, delta in (("0", .15), ("1", -.05)):
        docs = [patterns(.5, z + delta, z) for z in (.1, .3, .5, .7)]
        records[seed] = ufr.masses(*(torch.cat(batch) for batch in zip(*docs)), 2, .3)
    pooled = ufr.brake(records, CLASSES, 0)["pooled"]
    contrasts = pooled["groups"]["all"]["decision"]["contrasts"]
    assert contrasts["sink_drop"]["lo"] == pytest.approx(.05)
    assert contrasts["sink_drop"]["hi"] == pytest.approx(.05)
    assert contrasts["content_excess"]["lo"] < 0 < contrasts["content_excess"]["hi"]
    assert pooled["decision"]["status"] == "offen"


@pytest.mark.parametrize("corruption", ["nan", "future", "empty", "misaligned"])
def test_invalid_patterns_fail_closed(corruption):
    p, a, z = patterns(.5, .6, .2)
    start = 1
    if corruption == "nan":
        a[0, 0, 1, 0] = torch.nan
    elif corruption == "future":
        z[0, 0, 2, 3] = 1
    elif corruption == "empty":
        start = z.shape[-1]
    else:
        p = p[:, :1]
    with pytest.raises(ValueError):
        ufr.masses(p, a, z, start, .3)


def _measurements(zero, fit, mean):
    def full_rows(odd):
        # Even rows must never enter recovery, not even its denominator.
        values = np.full((2 * len(zero), 3), 1000.)
        values[1::2] = (2 + np.asarray(odd))[:, None]
        return values

    x = {"A2": full_rows(np.zeros(len(zero))), "0": full_rows(zero), "1": full_rows(mean),
         "fit_KA": 2 + np.asarray(fit), "fit_KN": 2 - np.asarray(fit)}
    return {g: {"KA": x, "KN": x} for g in ufr.GROUPS}


def test_n2_ratio_per_draw_goal_specific_unclipped_and_pooled_before_division():
    measured = {"0": _measurements([1, 3], [0, 2], [2, 4]), "1": _measurements([1, 7], [1, 1], [2, 8])}
    result = ufr.recovery(measured, 12)
    assert result["0"]["all"]["KA"]["shares"]["fit"]["value"] == pytest.approx(.5)
    assert result["1"]["all"]["KA"]["shares"]["fit"]["value"] == pytest.approx(.75)
    pooled = result["pooled"]["mixed"]
    assert pooled["KA"]["shares"]["fit"]["value"] == pytest.approx(2 / 3)
    assert pooled["KN"]["shares"]["fit"]["value"] == pytest.approx(4 / 3)
    assert pooled["KA"]["shares"]["mean"]["value"] == pytest.approx(-1 / 3)
    w = draws(2, 2000, 12)[1:]
    ratios = 1 - (w @ [.5, 1.5]) / (w @ [1, 5])
    assert pooled["KA"]["shares"]["fit"]["lo"] == pytest.approx(np.quantile(ratios, .025))
    assert pooled["KA"]["shares"]["fit"]["hi"] == pytest.approx(np.quantile(ratios, .975))


@pytest.mark.parametrize("den", [[0, 0], [-1, -2], [1, -1]])
def test_n2_nonpositive_damage_has_no_fraction(den):
    result = ufr.recovery({"0": _measurements(den, [1, 2], [3, 4])}, 0)
    assert result["0"]["content"]["KA"]["shares"] == {"mean": None, "fit": None}


def test_n2_counts_draws_with_positive_denominator():
    result = ufr.recovery({"0": _measurements([3, -1], [1, 2], [3, 4])}, 0)
    row = result["0"]["all"]["KN"]
    assert 0 < row["valid_draws"] == row["shares"]["fit"]["n_boot"] < 2000
