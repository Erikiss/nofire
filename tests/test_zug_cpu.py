"""Seed resampling and fixed decision boundaries for the CPU report."""

import numpy as np
import pytest

from dauerfeuer import zug_braille, zug_cpu as cpu, zug_pc
from dauerfeuer.stats import bootstrap_weights


def _inputs():
    record = dict.fromkeys((*cpu.BASIC, *cpu.EXTRA), 1.)
    record.update(pull=[.5] * 21, kaleidoscope=.1)
    records = {f"{arm}_{beta:g}": [dict(record) for _ in cpu.SEEDS] for arm, beta in zug_braille.ARMS}
    for seed in cpu.SEEDS:
        for beta in (0, 10):
            records[f"hard_{beta}"][seed]["kaleidoscope"] = .9
        records["soft_10"][seed].update(kaleidoscope=.5, K=.99)
    cosine = {a: {g: None if g == "input" and a.endswith("3") else 1. for g in cpu.GROUPS}
              for a in zug_pc.ARMS if a != "bp"}
    for a in zug_pc.ARMS:
        metric = dict(record, lookup=.6 if a.endswith("12") else .95)
        records[a] = [dict(sequences=512, epochs=1, metrics=metric,
                           trajectory=[dict(epoch=i, cosine=cosine, gains=[1.] * 6) for i in range(2)])
                      for _ in cpu.SEEDS]
    return records


def test_thresholds():
    r = _inputs()
    data = cpu.aggregate(r, 200)
    assert data["predictions"] == {"V38": "trifft zu", "V39": "trifft zu"}
    data["target_audit"] = dict(unseen_by_seed=[1] * 5, by_arm={})
    assert "V39" in cpu.markdown(data)
    assert data["trajectory"][0]["cosine"]["full3"]["input"] is None
    for seed in cpu.SEEDS:
        r["sham_1"][seed]["kaleidoscope"] = .51
    r["small12"][0]["metrics"]["lookup"] = .9
    assert cpu.aggregate(r, 200)["predictions"] == {"V38": "verfehlt", "V39": "verfehlt"}
    r["hard_0"][0]["kaleidoscope"] = .8
    with pytest.raises(ValueError, match="Hard-cone"):
        cpu.aggregate(r, 200)


def test_resampling_unit_is_the_seed():
    w = bootstrap_weights(5, 1000, seed=0)
    x = np.arange(5.)
    v = cpu.series(np.column_stack((x, 2*x)), w)
    np.testing.assert_allclose(v["mean"], [2., 4.])
    np.testing.assert_allclose(v["lo"], np.quantile(w @ x, .025) * np.array([1, 2]))
    assert cpu.series([None, 1., 1., 1., 1.], w) is None


def test_target_audit_counts_actual_labels():
    records = _inputs()
    for seed in cpu.SEEDS:
        corpus = zug_braille.data(seed)
        labels = [[chr(ord("a") + i), d + 1] for i, d in corpus.heldout.tolist()]
        for arm, beta in zug_braille.ARMS:
            records[f"{arm}_{beta:g}"][seed].update(heldout=labels, pair_hits=[.5] * 18)
    result = cpu.target_audit(records, bootstrap_weights(5, 100, 0))
    np.testing.assert_array_equal(result["unseen_by_seed"], [3, 2, 1, 3, 1])
    assert result["by_arm"]["soft_0"]["unseen"]["mean"] == .5
