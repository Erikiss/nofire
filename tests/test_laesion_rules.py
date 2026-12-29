"""Independent analytic and null checks for V5, V6 and symbolic inference."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dauerfeuer import laesion_rules as rules
from dauerfeuer.laesion_map import Baseline, attention_map, summarize_controls
from dauerfeuer.laesion_toy import toy
from dauerfeuer.measure import pattern_kl64


def test_toy_recovers_all_six_planted_signals():
    result = toy()
    assert result["V5"] == pytest.approx(.867898559)
    assert set().union(*result["V6"].values()) == set(rules.RULES)


def test_conditioning_is_not_dropping_one_kl_term():
    # Relative attention between the non-sink keys never changes.
    scores = torch.zeros(2, 3, 40, 40).masked_fill(torch.ones(40, 40).triu(1).bool(), -torch.inf)
    other = scores.clone()
    other[..., 0] = 10
    mapped = attention_map(scores, other, True)
    np.testing.assert_allclose(mapped["conditional"], 0, atol=1e-12)
    np.testing.assert_allclose(mapped["query"], pattern_kl64(scores, other))
    assert np.all(mapped["keys"][..., 1:].sum(-1) > 0)
    assert np.all(mapped["early"][..., 1:].mean(-1) < mapped["early"][..., 0])
    assert np.all(mapped["query"][..., 0] == 0)
    assert mapped["early"].shape == (2, 3, 32)
    other[..., 1] = 4
    assert (attention_map(scores, other, True)["conditional"] > 0).all()


def test_marginal_averages_probabilities_and_never_refits():
    b = Baseline()
    logits = torch.tensor([[[0., 0.], [3., 0.], [8., 0.]]])
    b.fit(logits)
    model = lambda **kw: SimpleNamespace(logits=torch.zeros(1, 1, 2))
    b.freeze(model, SimpleNamespace(device="cpu"), 0)
    expected = (.5 + 1 / (1 + np.exp(-3))) / 2
    b.score(-logits, torch.tensor([[1, 0, 0]]))
    assert b.summary()["prefixes"] == 2
    assert b.summary()["uniform"] == b.summary()["eos"] == 1
    assert b.summary()["marginal"] == pytest.approx(-np.log2(expected))
    assert b.summary()["context"] > 1


def test_test_fold_cannot_qualify_itself_or_bypass_random_features():
    yes = np.tile(np.arange(100) % 2 == 0, (12, 1))
    keys = np.zeros_like(yes, dtype=float)
    pairs = {"form": (yes, ~yes)}
    kn = yes.astype(float)
    even = rules.select(1 - kn, keys, pairs)
    assert not even
    rec = rules.test_rules(kn, keys, keys[:, :32], pairs, even)["form"]
    assert rec["p_random"] <= rules.ALPHA and not rec["fires"]
    # A perfect between-document confound survives every within-document permutation.
    cue = np.repeat(np.arange(24)[:, None] % 2 == 0, 100, axis=1)
    keys = np.tile(keys, (2, 1))
    rec = rules.test_rules(cue.astype(float), keys, keys[:, :32], {"form": (cue, ~cue)}, ["form"])
    assert rec["form"]["p_random"] == 1 and not rec["form"]["fires"]


def test_missing_support_and_improvements_never_trigger():
    kn = np.zeros((12, 60))
    cue = np.zeros_like(kn, dtype=bool)
    cue[:, :10] = True
    kn[~cue] = -2.
    kn[cue] = -1.
    assert not rules.select(kn, np.zeros_like(kn), {"form": (cue, ~cue)})
    cue[9:] = False
    assert not rules.select(-kn + 2 * cue, np.zeros_like(kn), {"form": (cue, ~cue)})
    record = rules.test_rules(kn, kn, kn[:, :32], {"switch": (cue, ~cue)}, ["switch"])["switch"]
    assert record["status"] == "offen" and record["p_random"] is None and not record["fires"]


def test_context_contrasts_are_paired_before_bootstrap():
    a = np.arange(12.)
    row = dict(conditional=a, original_sink=a, original_middle=a + 3, shifted_sink=a + 1)
    result = summarize_controls([row, row])
    assert result["sink_change"]["lo"] == pytest.approx(1)
    assert result["same_key_change"]["hi"] == pytest.approx(-2)
