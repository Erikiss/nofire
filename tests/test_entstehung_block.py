"""Calibrations, missing IDs and a miniature CPU preview."""

import numpy as np
import torch

from dauerfeuer.adapters import make_adapter
from dauerfeuer.entstehung_block import Table, calibration, donors, native
from dauerfeuer.entstehung_cpu import Attention, evaluate, summary
from dauerfeuer.gegenereignis_tokens import Vocab
from dauerfeuer.measure import pattern_kl64


def test_table_and_curve_preserve_rare_and_unseen():
    train = torch.tensor([[0] * 19 + [2] * 20])
    v = torch.arange(39.).reshape(1, -1, 1, 1, 1)
    table = Table(train)
    for ids, y in zip(train.split(13, dim=1), v.split(13, dim=1)):
        table.add(ids, y)
    table.finish()
    ids = torch.arange(4)[None]
    real = torch.full((1, 4, 1, 1, 1), -1.)
    fitted, eligible = table.lookup(ids, real)
    assert fitted.flatten().tolist() == [-1, -1, 28.5, -1]
    for name, value in calibration(real, table, eligible, real + 5):
        if name.startswith("eligible_"):
            assert torch.equal(real[~eligible], value[~eligible])
    pool = torch.arange(4.)[:, None, None].expand(-1, 7, 2)
    for i in range(4):
        other = donors(pool, i)
        assert (other != i).all() and (other[..., 0] == other[..., 1]).all()


def test_cpu_kl_matches_preregistered_and_preview_runs():
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

    torch.manual_seed(141)
    model = GPTNeoXForCausalLM(GPTNeoXConfig(
        num_hidden_layers=3, hidden_size=16, num_attention_heads=2, vocab_size=20,
        intermediate_size=32, max_position_embeddings=256, attn_implementation="sdpa")).eval().requires_grad_(False)
    adapter = make_adapter(model, 1)
    x = torch.randn(1, 141, 16)
    y = native(adapter, x)
    test = Attention(adapter, y)
    lp = adapter.attend_native(x)["logp"]
    for other in (y, y.flip(1), y * 7, y * 0):
        truth = pattern_kl64(lp, adapter.attend(x, *other.unbind(-3))["logp"]).mean()
        np.testing.assert_allclose(test(other), float(truth), atol=1e-8)
    np.testing.assert_allclose(test.uniform, test(y * 0), atol=1e-12)
    vocab = Vocab({i: bytes([97 + i]) for i in range(20)})
    ids = torch.randint(0, 5, (4, 32))
    result = evaluate(model, ids, ids.repeat(3, 1), vocab, layer=1)
    row = summary(result)
    assert row["context"]["cases"]["all"]["f"]["value"] == 0
    assert np.isclose(row["accounts"].sum(), 1)
    assert row["coverage"] == 1


def test_archived_native_series_and_checkpoints():
    from dauerfeuer.communities_io import Ledger
    from dauerfeuer.entstehung_io import CHECKS
    from dauerfeuer.entstehung_timing import series, selection
    from dauerfeuer.utils import read_json, sha256_file

    rows = series(CHECKS)
    assert len(rows) == 14
    plan = selection(rows)
    assert plan == read_json(CHECKS / "cpu.json")["selection"]
    assert plan["train"] == [0, 512, 1000, 2000]
    sensitivity, = Ledger(CHECKS).get("bos_sensitivity")
    assert sha256_file(CHECKS / "bos.json") == sensitivity["sha256"]
    bos = read_json(CHECKS / "bos.json")
    assert set(map(int, bos)) == {512, 1000, 143000}
    for step, result in bos.items():
        assert result["weights"] == rows[int(step)]["weights"]
        assert result["bos"] == 0
        scores = np.asarray(result["scores"])
        assert scores.shape == (24, 16)
        assert np.argwhere(scores >= .1).tolist() == result["heads"]
    for step, row in rows.items():
        with np.load(CHECKS / f"native_{step}.npz", allow_pickle=False) as data:
            totals = summary(data)
            np.testing.assert_allclose(data["accounts"].sum(1), 1., atol=1e-7)
            np.testing.assert_array_equal(data["all"], np.zeros(64))
            for kind in ("token", "context"):
                np.testing.assert_allclose(totals[kind]["curve"], row[kind]["curve"], atol=1e-12)
                for name, result in totals[kind]["cases"].items():
                    for metric in ("f", "S"):
                        for k, value in result[metric].items():
                            np.testing.assert_allclose(value, row[kind]["cases"][name][metric][k], atol=1e-12)
