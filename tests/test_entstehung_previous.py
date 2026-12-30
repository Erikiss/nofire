"""Check selection, cached-prefix ablations and independent Q/K calibration."""

import numpy as np
import pytest
import torch

from dauerfeuer.adapters import make_adapter
from dauerfeuer.entstehung_block import donors, native
from dauerfeuer.entstehung_cpu import Attention
from dauerfeuer.entstehung_groups import head_sets
from dauerfeuer.entstehung_native_heads import estimates, fit_means, measure
from dauerfeuer.entstehung_prefix import prefix
from dauerfeuer.entstehung_previous import prediction, previous_score, probe, select
from dauerfeuer.entstehung_proxy import induction
from dauerfeuer.entstehung_stats import FRACTIONS, mix


def test_direction_ranking_and_exclusions():
    pattern = torch.zeros(2, 1, 4, 4)
    pattern[:, :, 1, 0] = 1
    pattern[:, :, 2, 1] = .5
    assert previous_score(pattern).item() == .5
    scores = np.array([[.98, .4, .4, .5], [.1, .6, .2, .3]])
    assert select(scores, [[10, 1]]) == [[0, 0], [1, 1], [0, 3], [0, 1]]
    assert select(scores, [[0, 0], [1, 1], [10, 1]]) == [[0, 3], [0, 1]]
    with pytest.raises(ValueError, match="Overlapping"):
        head_sets([(2, 1)], [(2, 1)])


def test_probes_and_layer_matched_draws(tmp_path):
    from dauerfeuer.entstehung_io import CHECKS, ledger
    from dauerfeuer.entstehung_previous import verified
    from dauerfeuer.entstehung_timing import series

    chain = ledger(tmp_path)
    prediction(chain)
    prediction(chain)
    assert [r["event"] for r in chain.entries] == ["V13", "V14", "V15"]
    rows = series(CHECKS)
    for step in (0, 512, 1000, 2000, 4000, 16000, 64000, 143000):
        row = rows[step]
        prev = verified(step, row)
        groups = head_sets(row["heads"], prev)
        assert groups == head_sets(row["heads"], prev, draws=10)
        exclude = set(map(tuple, row["heads"] + prev))
        for key, name in (("induction", "control_"), ("previous", "previous_control_")):
            sets = [s for label, s in groups.items() if label.startswith(name)]
            assert len(sets) == (10 if key in groups else 0)
            for draw in sets:
                assert draw.keys() == groups[key].keys()
                for layer, heads in draw.items():
                    assert layer < 10 and len(heads) == len(set(heads)) == len(groups[key][layer])
                    assert not any((layer, h) in exclude for h in heads)


def test_cached_prefix_and_per_side_ka():
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

    torch.manual_seed(1314)
    model = GPTNeoXForCausalLM(GPTNeoXConfig(
        num_hidden_layers=4, hidden_size=32, num_attention_heads=4, vocab_size=20,
        intermediate_size=64, max_position_embeddings=16, attn_implementation="sdpa")).eval().requires_grad_(False)
    scores, copy = probe(model, 20, length=6, repeats=2, layer=3)
    np.testing.assert_array_equal(copy, induction(model, 20, length=6, repeats=2)[:3])
    assert scores.shape == (3, 4)
    adapter = make_adapter(model, 3)
    docs, fit = torch.randint(0, 20, (3, 12)), torch.randint(0, 20, (2, 12))
    groups = {"induction": {1: [0], 2: [3]}, "previous": {0: [1, 2]}}
    means, mu = fit_means(model, adapter, fit, layer=3)
    expected = []
    ys = torch.cat([native(adapter, prefix(model, t, layer=3)) for t in docs.split(1)])
    for i, y in enumerate(ys.split(1)):
        att = Attention(adapter, y)
        expected.append([att(mix(y, mu, donors(ys, i), f)) for f in FRACTIONS])
    rows = []
    measure(model, adapter, docs, fit, groups, expected, lambda i, row: rows.append(row), layer=3)
    data = {key: np.stack([r[key] for r in rows]) for key in rows[0]}
    result = estimates(data, groups)
    for i, tokens in enumerate(docs.split(1)):
        q, k = ys[i:i+1].unbind(-3)
        att = Attention(adapter, ys[i:i+1])
        for name, group in groups.items():
            x = prefix(model, tokens, selected=group, means=means, layer=3)
            u, v = native(adapter, x).unbind(-3)
            direct = [att(torch.stack(pair, -3)) for pair in ((u, v), (u, k), (q, v))]
            np.testing.assert_allclose(data[name][i], direct, atol=1e-12)
        for j, f in enumerate(FRACTIONS):
            u, v = mix(ys[i:i+1], mu, donors(ys, i), f).unbind(-3)
            assert data["curve"][i, 1, j] == pytest.approx(att(torch.stack((u, k), -3)))
            assert data["curve"][i, 2, j] == pytest.approx(att(torch.stack((q, v), -3)))
    assert set(result) == {"joint", "q", "k"}
    for side in result.values():
        f = side["cases"]
        assert side["previous_minus_induction"]["value"] == pytest.approx(
            f["previous"]["f"]["value"] - f["induction"]["f"]["value"])


def test_archived_v15_recomputes_from_paired_documents():
    from dauerfeuer.communities_io import Ledger
    from dauerfeuer.entstehung_difference import verdict
    from dauerfeuer.entstehung_io import CHECKS
    from dauerfeuer.entstehung_timing import series
    from dauerfeuer.utils import read_json, sha256_file

    chain = Ledger(CHECKS)
    summary = CHECKS / "heads.json"
    assert sha256_file(summary) == chain.get("heads_summary")[-1]["sha256"]
    stored = read_json(summary)
    rows = series(CHECKS)
    differences = {}
    for step in (1000, 143000):
        record, = [r for r in chain.get("heads") if r["step"] == step]
        path = CHECKS / f"heads_{step}.npz"
        assert sha256_file(path) == record["raw"]
        assert record["weights"] == rows[step]["weights"]
        checked = stored["steps"][str(step)]
        assert checked["induction"] == rows[step]["heads"]
        groups = head_sets(checked["induction"], checked["previous"])
        assert len(groups) == 22
        with np.load(path, allow_pickle=False) as data:
            assert data["curve"].shape == (64, 3, len(FRACTIONS))
            with np.load(CHECKS / f"native_{step}.npz", allow_pickle=False) as source:
                for i in range(1, len(FRACTIONS)):
                    np.testing.assert_array_equal(data["curve"][:, 0, i], source[f"full_{i}"])
            result = estimates(data, groups)
        for side, row in result.items():
            ref = checked["sides"][side]
            np.testing.assert_allclose(row["curve"], ref["curve"], atol=1e-12)
            for name in groups:
                for field in ("f", "S"):
                    for k in ("value", "lo", "hi"):
                        assert row["cases"][name][field][k] == pytest.approx(ref["cases"][name][field][k])
            for k in ("value", "lo", "hi"):
                assert row["previous_minus_induction"][k] == pytest.approx(ref["previous_minus_induction"][k])
        differences[step] = result["joint"]["previous_minus_induction"]
    assert verdict(differences) == stored["V15"]
