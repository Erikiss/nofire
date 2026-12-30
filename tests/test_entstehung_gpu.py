"""GPU kernels exercised on an offline CPU fixture, including the normal suffix."""

import numpy as np
import pytest
import torch

from dauerfeuer import measure
from dauerfeuer.adapters import make_adapter
from dauerfeuer.entstehung_block import dense, donors
from dauerfeuer.entstehung_gpu import (KN_CASES, Document, fit_reference, measure_doc, median,
                                       summarize_seed)
from dauerfeuer.entstehung_prefix import prefix
from dauerfeuer.entstehung_stats import FRACTIONS, mix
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


def test_requested_steps_can_be_restricted_but_not_extended():
    from dauerfeuer.entstehung import requested

    plan = dict(train=[0, 512, 1000, 2000])
    assert requested(plan) == [0, 512, 1000, 2000, 4000, 16000, 64000, 143000]
    assert requested(plan, [143000, 0]) == [0, 143000]
    with pytest.raises(ValueError, match="3000"):
        requested(plan, [3000, 143000])


def _example():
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
    return model, ad, arm, masks, docs, vocab, table, med, means


def test_restart_from_clean_residual_and_phantom_accounts():
    model, ad, arm, masks, docs, vocab, table, med, means = _example()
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
        # Without KN the attention damage is the same number, and the suffix is not run at all.
        short, nothing = ref.replace(y, kn=False)
        assert nothing is None and torch.isnan(short[1])
        torch.testing.assert_close(short[[0, 2, 3]], actual[[0, 2, 3]], atol=0, rtol=0)
        torch.testing.assert_close(actual[2:], measure.pattern_kl64(ref.native_logp, att["logp"]).mean((0, 2)))
        torch.testing.assert_close(actual[0], actual[2:].mean())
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
    assert row["KN"]["S"]["all"]["value"] == 0
    assert set(row["KN"]["S"]) == {"all", "mean", "median", "zero", "table", "induction"}
    assert row["KA"]["context"]["cases"]["induction"]["S"]["value"] != 0
    torch.testing.assert_close(median(outputs), torch.quantile(outputs.flatten(0, 1), .5, dim=0))


def test_side_replacements_match_full_interventions_and_reuse_prefix():
    from unittest.mock import patch

    model, ad, arm, masks, docs, vocab, table, med, means = _example()
    docs[0, 1] = 5  # absent from the fit sample
    outputs = dense(arm, masks, prefix(model, docs, layer=2))
    ids, y, other = docs[:1], outputs[:1], donors(outputs, 0)
    groups = {"induction": {1: [1]}, "previous": {0: [0]},
              "control_00": {1: [0]}, "previous_control_00": {0: [1]}}
    with (patch("dauerfeuer.entstehung_gpu.prefix", wraps=prefix) as traced,
          patch.object(Document, "suffix", autospec=True, side_effect=Document.suffix) as suffix):
        raw = measure_doc(model, ad, arm, masks, ids, vocab, table, med, means, groups, y, other, check=True)
    assert traced.call_count == 3 + len(groups)
    # The expensive part runs once per case that needs it, whatever the number of controls and doses.
    assert suffix.call_count == len(KN_CASES) == 7
    measured = {k for k, v in raw.items() if np.shape(v) == (4,) and "accounts_" not in k and np.isfinite(v[1])}
    assert measured == set(KN_CASES)
    assert {k for k in raw if "accounts_" in k} == {f"accounts_{k}" for k in ("all", "mean", "median", "zero")}
    ref = measure.native_pass(model, ad, ids)
    fitted, eligible = table.lookup(ids, y)
    assert eligible.any() and not eligible.all()
    i = FRACTIONS.index(.5)
    dose = mix(y, table.mu, other, .5)
    cases = {"table": fitted, f"full_{i}": dose, f"eligible_{i}": torch.where(eligible, dose, y)}
    for name, heads in groups.items():
        cases[name] = dense(arm, masks, prefix(model, ids, selected=heads, means=means, layer=2))
    for mode in ("no_zero", "zero_self", "self"):
        cases[mode] = dense(arm, masks, prefix(model, ids, mode, layer=2))
    for name, block in cases.items():
        if name in KN_CASES:
            att = arm.attend(ad, ref["x"], ~masks["q"], ~masks["k"], *block.unbind(-3))
            logits = measure.logits_with(model, ad, ids, lambda x: att["out"])
            kn = measure.kl_from_logits(ref["logits"], logits).mean()
            np.testing.assert_allclose(raw[name][1], kn.item(), atol=1e-9, rtol=1e-5)
        for s, changed in zip(("q", "k"), block.unbind(-3)):
            # Independent full pass, leaving the opposite side entirely unsplit.
            kwargs = {s + "_mask": ~masks[s], s + "_add": changed}
            att = arm.attend(ad, ref["x"], **kwargs)
            heads = measure.pattern_kl64(ref["logp"], att["logp"]).mean((0, 2)).numpy()
            np.testing.assert_allclose(raw[s + "_" + name], [heads.mean(), np.nan, *heads], atol=1e-9, rtol=1e-5)


def test_per_side_calibrations_previous_controls_and_no_induction():
    # Distinct full and eligibility-restricted response scales on each side. Columns KA, KN and four
    # heads. Heads 1 and 3 respond three times as strongly to the table as heads 0 and 2.
    intact = np.full((5, 6), .25)
    weights = np.array([1., 1., .5, 1.5, .5, 1.5])
    data = dict(all=intact, zero=intact, median=intact, coverage=np.ones(5))
    for name in ("all", "mean", "median", "zero"):
        data["accounts_" + name] = np.full((5, 4), .25)
    groups = dict(previous={0: [1]}, previous_control_00={0: [0]}, induction={1: [1]}, control_00={1: [0]})
    for tag, scale in (("", 1.), ("q_", 2.), ("k_", 4.)):
        for i, fraction in enumerate(FRACTIONS[1:], 1):
            data[tag + f"full_{i}"] = intact + fraction * scale
            data[tag + f"eligible_{i}"] = intact + fraction * scale / 2
        for name, value in dict(table=.2, self=.1, zero_self=.2, no_zero=.3, previous=.4, induction=.3,
                                previous_control_00=.05, control_00=.7).items():
            data[tag + name] = intact + value * (weights if name == "table" else 1.)
    row = summarize_seed(data, groups, split=[3, 1])
    assert row["KN"]["S"]["table"]["value"] == pytest.approx(.2)
    assert row["KN"]["S"]["mean"]["value"] == pytest.approx(1.)
    assert row["KN"]["S"]["previous"]["lo"] == pytest.approx(.4)
    assert "control_00" not in row["KN"]["S"] and all("KN" not in side for side in row["sides"].values())
    assert row["readers"]["induction"]["heads"] == [1, 3] and row["readers"]["other"]["heads"] == [0, 2]
    for name, factor in (("induction", 1.5), ("other", .5)):
        part = row["readers"][name]
        for result, scale in ((part, 1.), (part["sides"]["q"], 2.), (part["sides"]["k"], 4.)):
            assert result["KA"]["token"]["cases"]["table"]["f"]["value"] == pytest.approx(.4 * factor / scale)
            assert result["KA"]["context"]["cases"]["previous"]["f"]["value"] == pytest.approx(.4 / scale)
    assert "readers" not in summarize_seed(data, groups)
    for result, scale in ((row, 1.), (row["sides"]["q"], 2.), (row["sides"]["k"], 4.)):
        for metric in ("KA",):
            m = result[metric]
            assert m["token"]["cases"]["table"]["f"]["value"] == pytest.approx(.4 / scale)
            assert m["context"]["cases"]["previous"]["f"]["value"] == pytest.approx(.4 / scale)
            assert m["context"]["cases"]["all"]["S"]["value"] == 0.
            assert m["comparison"]["n_controls_ge"] == 1
            assert m["previous_comparison"]["n_controls_ge"] == 0
            for key in ("value", "lo", "hi"):
                assert m["previous_minus_induction"][key] == pytest.approx(.1 / scale)
    fallback = summarize_seed(data, {k: v for k, v in groups.items() if k.startswith("previous")})
    for result in (fallback, *fallback["sides"].values()):
        for metric in ("KA",):
            assert "previous_comparison" in result[metric]
            assert "comparison" not in result[metric]
            assert "previous_minus_induction" not in result[metric]


def test_configs_and_separate_ledger(tmp_path):
    from dauerfeuer.entstehung import config, head_groups
    from dauerfeuer.entstehung_io import CHECKS, PLAN, destination, ledger
    from dauerfeuer.entstehung_timing import series

    rows = series(CHECKS)
    fallback = head_groups(512, rows[512], 16)
    assert len(fallback) == 21 and "induction" not in fallback
    assert all(sum(map(len, group.values())) == 4 for group in fallback.values())
    assert len(head_groups(1000, rows[1000], 16)) == 42
    groups = head_groups(143000, rows[143000], 16)
    assert len(groups) == 43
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
    again, reused = run_seed(ledger(dest), *args)
    assert stats["runtime"]["reused_documents"] == 0
    assert reused["runtime"]["reused_documents"] == 2
    assert ledger(dest).head == previous
    for k in raw:
        np.testing.assert_array_equal(again[k], raw[k])
    with pytest.raises(ValueError, match="Changed seed inputs"):
        run_seed(ledger(dest), *args[:-2], {"previous": {0: [1]}}, args[-1])
    (dest / args[0] / "001.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed document"):
        run_seed(ledger(dest), *args)


def test_gpu_resume_binds_selection_and_ignores_only_subsequent_results(tmp_path):
    from dauerfeuer.communities_io import Ledger
    from dauerfeuer.entstehung import selection_digest
    from dauerfeuer.entstehung_io import CHECKS

    src = Ledger(CHECKS)
    chain = Ledger(tmp_path)
    for entry in src.entries:
        chain.append(entry["event"], **entry["data"])
        if entry["event"] == "previous":
            last = chain.head
    assert selection_digest(chain) == last
    chain.append("heads_summary", sha256="unused")
    assert selection_digest(chain) == last
    chain.append("previous", step=1000, sha256="modified")
    assert selection_digest(chain) != last
