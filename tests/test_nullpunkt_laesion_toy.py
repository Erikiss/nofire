"""A two-key causal CPU model with an analytic sink and a binary output."""

import math

import numpy as np
import pytest
import torch

from dauerfeuer.measure import kl_from_logits, pattern_kl64
from dauerfeuer.nullpunkt_measure import key_terms


def toy(query):
    # Position 1 reads a unit value at key 0. A residual bypasses this
    # channel on open words, copying and staying in the same language.
    keys = torch.tensor([1., 0., 0.], dtype=torch.float64)
    scores = torch.tensor([0., query, 0.], dtype=keys.dtype)[:, None] * keys
    pattern = scores.masked_fill(torch.ones(3, 3).triu(1).bool(), -torch.inf).log_softmax(-1)
    output = pattern.exp() @ keys
    use_channel = torch.tensor([True, False, True, False, True, False])[:, None]
    evidence = torch.where(use_channel, 10 * (output - .6), 3.)
    logits = torch.stack([evidence, torch.zeros_like(evidence)], -1)
    return pattern[None, None], logits


def test_known_sink_and_selective_damage():
    # Dense query on this input, silenced query, constant from the reference stream.
    native, base = toy(math.log(9))
    zero, lost = toy(0.)
    mean, _ = toy(-math.log(99))
    difference = key_terms(native, mean)[0] - key_terms(native, zero)[0]
    total = pattern_kl64(native, mean) - pattern_kl64(native, zero)
    sink = .9 * math.log(50) - .49
    rest = .1 * math.log(.5 / .99) + .49
    assert difference[..., 0].sum().item() == pytest.approx(sink)
    assert total.sum().item() == pytest.approx(sink + rest)
    assert sink / (sink + rest) > .5

    # Every true target at position 2 is token 0. At position 1 the log odds
    # for it change from 3 to -1 on the three tasks that read the sink.
    expected = 4 / (1 + math.exp(-3)) + math.log((1 + math.exp(-1)) / (1 + math.exp(3)))
    damage = kl_from_logits(base, lost)
    np.testing.assert_allclose(damage[:, 1], [expected, 0.] * 3, atol=1e-14)
    assert lost[:, 1].argmax(-1).tolist() == [1, 0] * 3
    assert damage[:, 2].count_nonzero() == 0


def test_same_toy_through_study_estimators():
    from dauerfeuer.nullpunkt_laesion_measure import partition
    from dauerfeuer.nullpunkt_laesion_stats import analyze

    native, base = toy(math.log(9))
    zero, lost = toy(0.)
    mean, _ = toy(-math.log(99))
    delta = (partition(native, mean) - partition(native, zero)).numpy()
    damage = kl_from_logits(base, lost).numpy()
    # Build 30 paired documents of two examples. Only the second query in
    # each three-token example carries information, never its successor.
    d = np.tile(damage[:2].reshape(1, 6), (30, 1))
    first = np.zeros((30, 5), dtype=bool)
    first[:, 1] = True
    masks = dict(matched_closed=first, matched_open=np.roll(first, 3, axis=1),
                 matched_punctuation=first & False, punct_open=first & False)
    stages = {"A2": 0., "0": 1., "dense_0": .25, "sparse_0": .1, "dense_1": .5, "sparse_1": .3}
    docs = {s: dict(ka=np.zeros((30, 1)), kn=f * d, nll=f * d[:, :-1]) for s, f in stages.items()}
    panel = {}
    for i, name in enumerate(("upper", "copy", "switch", "stay"), 2):
        panel[name] = {}
        for s, f in stages.items():
            kn = np.full(30, f * damage[i, 1])
            panel[name][s] = dict(kn=kn, first_kn=kn, exact=(kn == 0).astype(float))
    row = dict(documents=docs, tasks=panel, free={}, delta=np.repeat(delta, 30, axis=0))
    results = analyze({"0": row, "1": row}, ["mixed"], masks, 0)
    overall = results["pooled"]
    assert overall["V5"] == overall["V6"] == "bestätigt"
    assert overall["sink"]["all"]["share"]["value"] == pytest.approx(.87785982057)
    assert overall["sink"]["all"]["share"]["n_boot"] == 2000
    comparisons = overall["stages"]["0"]["comparisons"]
    for name in ("words", "language", "recoding"):
        assert comparisons[name]["contrasts"]["gap"]["lo"] == pytest.approx(1.07497084323)
        assert overall["dose_gaps"]["0"]["gaps"][name]["lo"] == pytest.approx(.15 * damage[0, 1])
    assert comparisons["punctuation"]["status"] == "offen"
    assert results["0"]["tasks"]["upper"]["0"]["lost"] == 30
    assert results["0"]["tasks"]["upper"]["0"]["sign_p"] == pytest.approx(2 / 2**30, abs=1e-13)

    del panel["upper"]
    assert analyze({"0": row}, ["mixed"], masks, 0)["pooled"]["V6"] == "offen"
    row["documents"]["0"]["kn"] = np.roll(d, 3, axis=1)
    assert analyze({"0": row}, ["mixed"], masks, 0)["pooled"]["V6"] == "widerlegt"
