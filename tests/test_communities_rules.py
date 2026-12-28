"""Synthetic tests for the text-only simulation on the second window."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from dauerfeuer import communities_rules as cr
from dauerfeuer.entropie_stats import draws


def _rules(**patterns):
    data = {k: {"pattern": v, "explanation": "Fires on a specific suffix."} for k, v in patterns.items()}
    return cr.parse_rules(json.dumps(data).encode(), list(patterns))


@pytest.mark.parametrize("data", [
    b'{"a": {}, "a": {}}',
    b'{"a": {"explanation": "X", "pattern": "x", "pattern": "y"}}',
    b'{"a": {"explanation": " ", "pattern": "a"}}',
    b'{"a": {"explanation": "X", "pattern": "["}}',
    b'{"a": {"explanation": "X", "pattern": "a", "extra": 0}}',
    b'{"b": {"explanation": "X", "pattern": "a"}}',
])
def test_rules_require_exact_schema(data):
    with pytest.raises(ValueError):
        cr.parse_rules(data, ["a"])


def test_rule_sees_only_prefix_including_split_byte_and_clipped_left_edge():
    win = SimpleNamespace(raw=[b"x" * 160 + b"A\xc3\xa9Q"], starts=np.array([[0, 160, 161, 162, 163, 164]]))
    rules = _rules(short=r"^x{159}A\Z", partial=r"A�\Z", full=r"Aé\Z")
    hits = cr._hits(win, np.ones((1, 5), bool), list(rules), rules)
    assert np.argwhere(hits[0]).tolist() == [[1, 0], [2, 1], [3, 2]]


def test_search_timeout_aborts_instead_of_scoring_miss(monkeypatch):
    rules = _rules(a=r"(x+)+y")
    win = SimpleNamespace(raw=[b"x" * 160], starts=np.array([[0, 160]]))
    monkeypatch.setattr(cr, "REGEX_TIMEOUT", 0)
    monkeypatch.setattr(cr, "REGEX_RETRY_TIMEOUT", 0)
    with pytest.raises(ValueError, match="timed out"):
        cr._hits(win, np.ones((1, 1), bool), ["a"], rules)


def test_own_vs_reassigned_rules_and_missing_support(monkeypatch):
    rng = np.random.default_rng(10)
    shape = (16, 25)
    x = rng.choice([b"a", b"b", b"c", b"d"], shape)
    signals = np.stack([x == b"a", x == b"b", x == b"z"], axis=-1).astype(float)
    win = SimpleNamespace(raw=[b"".join(row) for row in x],
                          starts=np.broadcast_to(np.arange(shape[1] + 1), (shape[0], shape[1] + 1)),
                          outcomes={s: {"dicht_q": signals[..., s], "dicht_k": -signals[..., s]}
                                    for s in (0, 1)})
    rules = _rules(z="z$", a="a$", b="b$")
    monkeypatch.setattr(cr, "_CHUNK", 1)
    result = cr.simulate(win, np.ones(shape, bool), {"c": rng.normal(size=shape)},
                         ["a", "b", "z"], signals, rules, draws(shape[0], 50, 0))
    for seed, cid in enumerate(("a", "b")):
        for key in ("signal", "dicht_q", "dicht_k"):
            score = result[cid][str(seed)][key]
            assert score["own"]["value"] == pytest.approx(1)
            assert score["difference"]["lo"] > 0 and score["difference"]["n_boot"] == 50
        assert result[cid][str(seed)]["signal"]["swapped"]["hi"] < 0
        assert result[cid][str(1 - seed)]["dicht_q"]["difference"]["hi"] < 0
    assert result["z"]["0"]["signal"] == dict(own=None, swapped=None, difference=None)
    assert result["z"]["0"]["dicht_k"]["difference"] is None


def test_regex_timeout_is_retried_once_before_failing():
    import pytest
    from dauerfeuer import communities_rules as rules

    class Flaky:
        def __init__(self, fails):
            self.fails, self.calls = fails, []

        def search(self, text, timeout):
            self.calls.append(timeout)
            if len(self.calls) <= self.fails:
                raise TimeoutError("slow")
            return "hit"

    once = Flaky(1)
    assert rules._search(once, "x") == "hit"
    assert once.calls == [rules.REGEX_TIMEOUT, rules.REGEX_RETRY_TIMEOUT]
    with pytest.raises(TimeoutError):
        rules._search(Flaky(2), "x")
