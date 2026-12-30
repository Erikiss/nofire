"""GPU kernels exercised on an offline CPU fixture, including the normal suffix."""

import numpy as np
import torch

from dauerfeuer import measure
from dauerfeuer.adapters import make_adapter
from dauerfeuer.entstehung_block import dense, donors
from dauerfeuer.entstehung_gpu import Document, fit_reference, measure_doc, median, summarize_seed
from dauerfeuer.entstehung_prefix import prefix
from dauerfeuer.entstehung_timing import selection, timing
from dauerfeuer.gegenereignis_tokens import Vocab
from dauerfeuer.neurons import FoldedQK, FoldedSide


def test_timing_uses_e1_and_guards_against_artifacts():
    rows = {step: dict(uniform=1 if step > 0 else .001, heads=[] if step < 1000 else [[5, 2]])
            for step in (0, 128, 512, 1000, 2000, 4000)}
    plan = selection(rows)
    assert plan["train"] == [0, 512, 1000, 2000]
    e1 = {0: dict(n_dense=[[0, 0]]), 512: dict(state="erfüllt")}
    assert timing(plan, e1)["reason"] == "incomplete_window"
    e1.update({1000: {}, 2000: {}})
    assert timing(plan, e1)["V14"] == "bestätigt"
    e1[512]["state"] = "widerlegt"
    assert timing(plan, e1)["V13"] == "bestätigt"
    rows[512]["uniform"] = .09
    assert selection(rows)["train"] == [0, 1000, 2000]
    assert timing(selection(rows), e1)["V13"] == "offen"
    rows[512]["uniform"] = .1
    assert selection(rows)["skipped"] == []
    e1[0]["n_dense"] = [[1, 0]]
    assert timing(plan, e1)["reason"] == "dense_at_initialization"


def test_restart_from_clean_residual_and_phantom_accounts():
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

    torch.manual_seed(1314)
    model = GPTNeoXForCausalLM(GPTNeoXConfig(
        num_hidden_layers=4, hidden_size=16, num_attention_heads=2, vocab_size=20,
        intermediate_size=32, max_position_embeddings=32, attn_implementation="sdpa")).eval().requires_grad_(False)
    ad = make_adapter(model, 2)

    def side():
        return FoldedSide(torch.randn(2, 10, 16) * .1, torch.randn(2, 10), torch.randn(2, 10, 8) * .1)

    arm = FoldedQK(side(), side())
    masks = {s: torch.rand(2, 10) > .5 for s in ("q", "k")}
    docs = torch.randint(0, 5, (3, 16))
    vocab = Vocab({i: bytes([97+i]) for i in range(20)})
    vocab.pieces[5] = b"aa"
    vocab = Vocab(vocab.pieces)
    table, med, means = fit_reference(model, arm, masks, torch.randint(0, 5, (12, 16)), layer=2)
    outputs = dense(arm, masks, prefix(model, docs, layer=2))
    ids = docs[:1]
    ref = Document(model, ad, ids, arm, masks)
    for mode in ("all", "no_zero", "zero_self", "self"):
        y = dense(arm, masks, prefix(model, ids, mode, layer=2))
        actual, logits = ref.replace(y)
        att = arm.attend(ad, ref.x, ~masks["q"], ~masks["k"], *y.unbind(-3))
        gold = measure.logits_with(model, ad, ids, lambda x: att["out"])
        torch.testing.assert_close(logits, gold, atol=1e-6, rtol=0)
        assert torch.allclose(actual[1], measure.kl_from_logits(ref.logits, gold).mean())
        if mode == "all":
            base = measure.logits_with(model, ad, ids, lambda x: arm.attend(ad, x)["out"])
            torch.testing.assert_close(logits, base)
    groups = {"induction": {0: [1]}, "control_00": {0: [0]}}
    rows = [measure_doc(model, ad, arm, masks, t, vocab, table, med, means, groups,
                        outputs[i:i+1], donors(outputs, i), check=True) for i, t in enumerate(docs.split(1))]
    data = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    row = summarize_seed(data, groups)
    for entry in row["phantoms"].values():
        assert np.isclose(entry["cpza"].sum(), 1)
        assert np.isclose(entry["excess_pza"].sum(), 0)
    assert row["KN"]["context"]["cases"]["all"]["S"]["value"] == 0
    assert row["KA"]["context"]["cases"]["induction"]["S"]["value"] != 0
    torch.testing.assert_close(median(outputs), torch.quantile(outputs.flatten(0, 1), .5, dim=0))


def test_configs_and_separate_ledger(tmp_path):
    from dauerfeuer.entstehung import config, head_groups
    from dauerfeuer.entstehung_io import CHECKS, PLAN, destination, ledger
    from dauerfeuer.entstehung_timing import series

    rows = series(CHECKS)
    assert head_groups(512, rows[512], 16) == {}
    assert len(head_groups(1000, rows[1000], 16)) == 21
    groups = head_groups(143000, rows[143000], 16)
    assert len(groups) == 22
    assert groups["induction"][9] == [0] and groups["induction_bos"][9] == [0, 6]
    for name, group in groups.items():
        assert sum(map(len, group.values())) == (7 if name == "induction_bos" else 6)
    assert config(512).name == "pythia410m_ckpt_step512"
    assert config(512).model.revision == "step512"
    assert config(512).seeds == [0]
    assert config(143000).name == "pythia410m_core"
    assert config(143000).seeds == [0, 1, 2]
    dest = destination(tmp_path)
    chain = ledger(dest)
    assert chain.head == PLAN
    chain.append("test")
    assert ledger(dest).entries[2]["previous"] == PLAN


def test_resume_and_integrity_on_cpu(tmp_path):
    import pytest
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
    from dauerfeuer.entstehung import run_seed
    from dauerfeuer.entstehung_io import destination, ledger

    torch.manual_seed(1314)
    cfg = GPTNeoXConfig(num_hidden_layers=12, hidden_size=16, num_attention_heads=2, vocab_size=20,
                        intermediate_size=32, max_position_embeddings=16, attn_implementation="sdpa")
    model = GPTNeoXForCausalLM(cfg).eval().requires_grad_(False)
    ad = make_adapter(model, 10)

    def side():
        return FoldedSide(torch.randn(2, 10, 16) * .1, torch.randn(2, 10), torch.randn(2, 10, 8) * .1)

    arm = FoldedQK(side(), side())
    masks = {s: torch.zeros_like(arm.side(s).b, dtype=torch.bool) for s in ("q", "k")}
    fit = torch.randint(0, 3, (8, 16))
    docs = torch.randint(0, 3, (2, 16))
    vocab = Vocab({i: bytes([97+i]) for i in range(20)})
    args = ("step0/seed0", model, ad, arm, masks, docs, fit, vocab, {}, {"arm": "fixture"})
    dest = destination(tmp_path)
    raw, stats = run_seed(ledger(dest), *args)
    assert stats["n_dense"] == [0, 0]
    assert stats["KA"]["token"]["cases"]["table"]["f"]["value"] is None
    assert np.array_equal(raw["zero"], raw["all"])
    previous = ledger(dest).head
    again, _ = run_seed(ledger(dest), *args)
    assert ledger(dest).head == previous
    for k in raw:
        np.testing.assert_array_equal(again[k], raw[k])
    (dest / args[0] / "001.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed document"):
        run_seed(ledger(dest), *args)
