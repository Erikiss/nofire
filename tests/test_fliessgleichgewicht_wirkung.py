"""F3 and V12 checks on frozen toy models and known interactions."""

import json

import numpy as np
import pytest
import torch

from dauerfeuer import decompose, measure
from dauerfeuer import fliessgleichgewicht_wirkung as fw
from dauerfeuer.adapters import make_adapter
from dauerfeuer.neurons import FoldedQK, FoldedSide

SELECTION = dict(side="q", head=1, first=[1, 2], second=[3, 4], control=[0, 5])
WEIGHTS = np.array([[1, 1, 1], [2, 0, 1], [0, 0, 3]])


def _arm():
    rng = torch.Generator().manual_seed(20)

    def side():
        return FoldedSide(W=.15 * torch.randn(4, 6, 64, generator=rng), b=torch.ones(4, 6),
                          dec=.3 * torch.randn(4, 6, 16, generator=rng))

    return FoldedQK(side(), side())


def test_same_neurons_randomized_with_original_sizes_and_no_equivalent_splits():
    selection = [SELECTION, dict(side="q", head=0, first=[3], second=[1, 2, 0])]
    plan = fw._plans(selection, _arm(), 1, "cpu")["q"]
    other = fw._plans(selection[::-1], _arm(), 1, "cpu")["q"]
    assert torch.equal(plan["random"], other["random"])
    a, b = plan["first"], plan["second"]
    for r in plan["random"]:
        assert not (r & ~(a | b)).any()
        assert torch.equal(a.sum(-1), r.sum(-1))
        assert (r != a).any(-1)[:2].all() and (r != b).any(-1)[:2].all()
    with pytest.raises(ValueError, match="Overlapping"):
        fw._plans([{**SELECTION, "control": [1]}], _arm(), 0, "cpu")
    with pytest.raises(ValueError, match="Multiple"):
        fw._plans([SELECTION] * 2, _arm(), 0, "cpu")


def test_interaction_does_not_let_heads_or_randomizations_cancel():
    both, first, second = map(torch.tensor, ([2., 1.], [1., 1.], [0., 1.]))
    observed, null = fw._pair_errors(both, first, second, [(both, first), (both, -first)])
    torch.testing.assert_close(observed, torch.ones_like(both))
    torch.testing.assert_close(null, torch.ones_like(both))


def test_no_available_parts_returns_open_without_forward():
    outcome, draws = fw.measure_effects(None, None, None, range(3), [], WEIGHTS, seed=1)
    assert not outcome and len(draws) == 4 and np.isnan(draws).all()


def test_dose_without_overlap_and_trivial_split_stay_open(tiny_neox, ids):
    ad, a2 = make_adapter(tiny_neox, 1), _arm()
    a2.k.dec[0, 2] = 0
    sel = [dict(side="k", head=0, first=[0], second=[1], control=[2])]
    data, contrast = fw.measure_effects(tiny_neox, ad, a2, ids, sel, WEIGHTS, seed=0)
    row = data["k"]
    assert row["v12"] is None and np.isnan(contrast).all()
    assert row["dose"]["fraction"] == 0 and row["dose"]["unavailable"] > 0
    assert row["matched"] is None
    assert row["full"]["ka"]["n_boot"] == len(WEIGHTS)


def test_real_hook_matches_independent_recomputations_and_paired_draws(tiny_neox, ids):
    ad, a2 = make_adapter(tiny_neox, 1), _arm()
    ids = ids[:, :12]
    selection = [SELECTION, dict(side="k", head=0, first=[2], control=[])]
    data, contrast = fw.measure_effects(tiny_neox, ad, a2, ids, selection, WEIGHTS, seed=1, batch=2)
    json.dumps(data, allow_nan=False)
    ref, q = measure.native_pass(tiny_neox, ad, ids), data["q"]

    def loss(neurons):
        keep = torch.ones(4, 6, dtype=torch.bool)
        keep[1, neurons] = False
        att = a2.attend(ad, ref["x"], q_mask=keep)
        logits = measure.logits_with(tiny_neox, ad, ids, decompose._fixed_output(ref["x"], att["out"]))
        return (measure.pattern_kl64(ref["logp"], att["logp"])[:, 1].mean(-1).numpy(),
                measure.kl_from_logits(ref["logits"], logits).mean(-1).numpy())

    base, kn0 = loss([])
    ka1, kn1 = loss([1, 2])
    ka2, _ = loss([3, 4])
    both, _ = loss([1, 2, 3, 4])
    assert q["full"]["ka"]["value"] == pytest.approx((ka1 - base).mean(), abs=1e-6)
    assert q["full"]["kn"]["value"] == pytest.approx((kn1 - kn0).mean(), abs=1e-7)
    actual = abs(both + base - ka1 - ka2)
    assert q["v12"]["observed"]["value"] == pytest.approx(actual.mean(), abs=1e-6)
    alternatives = []
    for split in fw._plans(selection, a2, 1, "cpu")["q"]["random"][:, 1]:
        a = torch.where(split)[0].tolist()
        b = list({1, 2, 3, 4} - set(a))
        alternatives.append(abs(both + base - loss(a)[0] - loss(b)[0]))
    expected = np.mean(alternatives, axis=0) - actual
    np.testing.assert_allclose(contrast, np.r_[expected.mean(), WEIGHTS @ expected / 3], atol=1e-6)
    assert 0 < q["dose"]["fraction"] < 1
    for metric in ("ka", "kn"):
        matched = q["matched"]
        diff = matched["flow"][metric]["value"] - matched["control"][metric]["value"]
        assert matched["flow_minus_control"][metric]["value"] == pytest.approx(diff)


def test_resumed_intervention_checks_intact_kl(tiny_neox, ids):
    ad, a2 = make_adapter(tiny_neox, 1), _arm()
    ids = ids[:, :6]
    native = measure.native_pass(tiny_neox, ad, ids)
    att = a2.attend(ad, native["x"], v=native["v"])
    logits = measure.logits_with(tiny_neox, ad, ids, decompose._fixed_output(native["x"], att["out"]))
    ka = measure.pattern_kl64(native["logp"], att["logp"]).mean(-1).numpy()
    kn = measure.kl_from_logits(native["logits"], logits).mean(-1).numpy()
    result, _ = fw.measure_effects(tiny_neox, ad, a2, ids, [SELECTION], WEIGHTS, seed=0,
                                   reference=(ka, kn), batch=3)
    assert result["intact_grid_max_error"]["ka"] < 1e-6
    with pytest.raises(ValueError, match="Intact A2 kn mismatch"):
        fw.measure_effects(tiny_neox, ad, a2, ids, [SELECTION], WEIGHTS, seed=0,
                           reference=(ka, kn + 1.), batch=3)
