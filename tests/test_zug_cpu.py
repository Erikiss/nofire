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
        records[a] = [dict(arm=a, seed=seed, sequences=512, epochs=1, metrics=metric,
                           trajectory=[dict(epoch=i, cosine=cosine, gains=[1.] * 6) for i in range(2)])
                      for seed in cpu.SEEDS]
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


def test_pending_supplements_do_not_change_v39():
    records = _inputs()
    labels = cpu.aggregate(records, 200)["predictions"]
    del records["full25"][2]
    with pytest.raises(ValueError, match="Missing PC"):
        cpu.aggregate(records, 200)
    result = cpu.aggregate(records, 200, allow_pending=True)
    assert result["predictions"] == labels
    assert result["pending"] == {"full25": [2]}
    assert "full25" not in result["pc"]
    assert "full25" in result["trajectory"][0]["cosine"]
    records["full12"].pop()
    with pytest.raises(ValueError, match="Missing V39"):
        cpu.aggregate(records, 200, allow_pending=True)


def test_resume_completes_missing_seeds_only(tmp_path, monkeypatch):
    records = _inputs()
    trial = records["full25"].pop(1)
    monkeypatch.setattr(cpu, "cpu_result", lambda: dict(sequences=512, epochs=1))
    monkeypatch.setattr(cpu, "CHECKS", tmp_path)
    cpu.write_json(tmp_path / "teil1_seeds.json", records)
    calls = []

    def fake_train(seed, arm, sequences, epochs, device):
        calls.append((seed, arm, sequences, epochs, device))
        return dict(trial, device=device)

    monkeypatch.setattr(zug_pc, "train", fake_train)
    for _ in range(2):
        merged = cpu.complete(tmp_path, "cuda")
        assert cpu.pending_trials(merged) == {}
        assert cpu.aggregate(merged, 200)["pc_devices"] == {"cpu": 69, "cuda": 1}
    assert calls == [(1, "full25", 512, 1, "cuda")]


def test_cpu_labels_bound_to_observed_five_seed_groups():
    reference = cpu.cpu_result()
    raw = cpu.read_json(cpu.CHECKS / "teil1_seeds.json")
    computed = cpu.aggregate(raw, reps=200, allow_pending=True)
    for key in ("predictions", "decisions", "pending", "pc_devices"):
        assert reference[key] == computed[key]
    assert len(raw["soft_0"]) == len(raw["balanced"]) == 5
