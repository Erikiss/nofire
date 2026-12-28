"""Report edge cases that do not arise in the synthetic two-stage run."""

from dauerfeuer.communities_report import _checks, _emergence, _rules


def test_report_marks_unestimable_rules_and_avoids_tripling_seed_independent_signal():
    missing = dict(own=None, swapped=None, difference=None)
    seeds = {str(i): dict(signal=missing, dicht_q=missing) for i in range(3)}
    lines = []
    _rules(lines, {"17": seeds}, {"17": 256})
    text = "\n".join(lines)
    assert text.count("| Community | – | – | – |") == 1
    assert text.count("| Feuern Q | – | – | – |") == 3
    assert "Kein Intervall" in text
    _emergence(lines, {}, {})
    assert "keine bestätigte Community" in "\n".join(lines)


def test_report_includes_standing_rate_intervals_and_release_check():
    ci = dict(value=72.5, lo=69., hi=74.)
    rate = dict(heads=[9], standing_ci=[ci], max_abs=0.)
    ref = dict(overlap=15, seeds={"2": dict(ka_max_abs=0., q=rate, k=rate)})
    bridge = dict(exact=44, identical=41, correlation=dict(value=.7, lo=.5, hi=.8))
    kat = dict(active_members=4, probability_error=.03, kl_error=.11)
    lines = []
    _checks(lines, dict(pythia=ref, bridge=bridge, kat=kat))
    text = "\n".join(lines)
    assert "0,7 [0,5 bis 0,8]" in text and "0,11 Nat" in text
    for side in ["Q", "K"]:
        assert f"| 2 | {side} | 9 | 72,5 [69 bis 74] |" in text
