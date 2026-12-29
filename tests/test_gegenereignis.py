"""Counterexamples with known answers. No tokenizers or weights from the network."""

import hashlib
import operator

import numpy as np
import pytest
import torch

from dauerfeuer import gegenereignis_tokens as tok
from dauerfeuer.gegenereignis import Control
from dauerfeuer.gegenereignis_audit import reencode
from dauerfeuer.gegenereignis_cpu import CHECKS, PLAN, ledger
from dauerfeuer.gegenereignis_run import Reader, distance
from dauerfeuer.gegenereignis_stats import (NO, OPEN, YES, c_summary, decision, offspring, phi,
                                           summarize, weights)


class Greedy:
    bos_token_id = 0

    def __init__(self):
        parts = [b"", b" ", b" cat", b"cat", b" ca", b"t", b" c", b"at", b" dog", b"dog",
                 b" d", b"og", b" cate", b"  ", b"  ", b" cater", b"er", b"ed", b"ated", b"d"]
        self.vocab = tok.Vocab(dict(enumerate(parts)))

    def encode(self, text, **kwargs):
        result, data = [], text.encode()
        while data:
            part = max((p for p in self.vocab.lookup if data.startswith(p)), key=len)
            result.append(self.vocab.lookup[part][0])
            data = data[len(part):]
        return result


def test_prefix_across_tokens_duplicate_and_twin():
    vocab = Greedy().vocab
    # " cat" then "er": " cater" and " cate" both extend beyond this row.
    ids = [2, 16, 13]
    p, z = vocab.book(ids)
    assert p == [[1, 6, 4, 12, 15], [], [1, 14]]
    assert z == [[3], [], []]
    logits = torch.zeros(3, 20)
    logits[0, 15], logits[1, 16], logits[2, 14] = 1, 2, 3
    books = tok.accounts(logits, np.array(ids, np.int32), p, z)
    np.testing.assert_allclose(books[:, :4].sum(-1), 1, rtol=1e-6)
    np.testing.assert_allclose(books[0, :4], np.array([1, 4 + np.e, 1, 13]) / (19 + np.e), rtol=1e-6)
    np.testing.assert_array_equal(books[:, 4], [1, 0, 1])


def test_cells_recover_bytes_ids_and_positions():
    tokenizer = Greedy()
    vocab = tokenizer.vocab
    ids = [2] * 130 + [12, 19] + [8] * 18
    p, z = vocab.book(ids)
    scores = np.zeros(20)
    scores[[2, 3, 6, 8]] = [100, 99, 40, 20]
    check = Control(tokenizer, vocab, ids)
    targets = list(vocab.targets(ids))
    assert {t.kind for t in targets} == {"inside", "space", "recut"}
    for t in targets:
        variants = tok.cells(vocab, ids, t, scores, p[t.start] + z[t.start])
        if t.width == 1:
            assert variants[2] == ((8,) if ids[t.start] == 2 else (2,))
            if t.kind == "inside" and ids[t.start] == 2:
                assert variants[1] == (6, 7)
        check.word(t, variants)
        for a, b in zip(variants[::2], variants[1::2]):
            assert a != b and vocab.raw(a) == vocab.raw(b)
            assert reencode(tokenizer, vocab, b) == list(a)
        for start, seq, positions in tok.branches(ids, t, variants):
            assert len(seq) == len(positions)
            assert positions[-17:] == tuple(range(start + 1, start + 18))


def test_stacks_identical_followup_and_round_trip():
    tokenizer = Greedy()
    ids = [2] * 700
    paths = list(tok.stacks(ids, {i: (6, 7) for i in range(496, 512)}))
    control = Control(tokenizer, tokenizer.vocab, ids)
    control.stack(paths)
    for k, (i, suffix, pos) in zip(tok.KS, paths):
        assert i == 496 and len(suffix) == 144 + k
        assert suffix[-128:] == tuple(ids[512:640])
        assert pos[-129:] == tuple(range(527, 656))
        assert suffix.count(6) == k
        assert reencode(tokenizer, tokenizer.vocab, ids[:i] + list(suffix)) == ids[:640]


@pytest.mark.parametrize("fraction", [0., .15, .5, .9, 1.])
def test_known_readers(fraction):
    # Orthogonal one-hot vectors for text identity and for four distinct ID sequences.
    text = torch.eye(2).repeat_interleave(2, 0)
    a, b, c, d = torch.cat([(1 - fraction)**.5 * text, fraction**.5 * torch.eye(4)], 1)
    form = np.array([distance(a, b), distance(c, d)])
    other = np.array([distance(a, c), distance(b, d)])
    np.testing.assert_allclose(phi(form, other, weights(2)), fraction, atol=2e-7)
    assert phi(np.array([1, 4]), np.array([1, 9]), weights(2))[0] == .5
    assert np.isnan(phi(form, np.zeros(2), weights(2))).all()


def test_known_offspring_and_predicted_sides():
    k = np.array(tok.KS)
    mass = 6 + k * (k / 8)
    np.testing.assert_allclose(offspring(mass[None])[0], k[1:] / 8)
    books = np.column_stack([128 - mass, .6 * mass, .4 * mass, np.zeros(6)])
    c = c_summary([{"C/mass": books}] * 3)
    assert c["V11"] == NO and c["V12"] == YES
    assert decision(np.ones(3), operator.ge, 1) == YES
    assert decision(np.ones(3), operator.gt, 1) == NO
    assert decision(np.array([1, .9, 1.1]), operator.ge, 1) == OPEN
    assert decision(np.array([1, 1, np.nan]), operator.ge, 1) == OPEN
    assert c_summary([])["V11"] == OPEN


def test_cached_branches_match_individual_unpadded_paths(tiny_neox):
    r = Reader(tiny_neox, Greedy().vocab)
    ids = [2] * 50
    paths = [(10, (1, 3, 8), (10, 11, 12)), (23, (2, 8), (24, 25))]
    with torch.no_grad():
        _, cache, _, _ = r.forward([(0, ids, range(len(ids)))])
        hidden, _, values, _ = r.forward(paths, cache, 2)
        assert cache.get_seq_length() == 50
        for j, (start, seq, positions) in enumerate(paths):
            full = [(0, ids[:start] + list(seq), list(range(start)) + list(positions))]
            ref, _, signals, _ = r.forward(full)
            torch.testing.assert_close(hidden[j, -2:], ref[0, -2:])
            torch.testing.assert_close(values["native"][j], signals["native"][0, -2:])


def test_end_to_end_odd_summary(tiny_neox):
    tokenizer = Greedy()
    r = Reader(tiny_neox, tokenizer.vocab)
    ids = [2, 8] * 321
    choices = list(r.vocab.targets(ids))
    control = Control(tokenizer, r.vocab, ids)
    row, _ = r.document(ids, tok.choose(choices, 4), choices, control)
    assert control.resets == 6
    assert row["C/mass"].shape == (6, 4)
    np.testing.assert_allclose(row["C/mass"].sum(-1), 128, rtol=1e-6)
    assert row["B/inside/native/noise"].max() == 0
    result, traces = summarize([row, row])
    assert result["odd"]["B"]["both"]["words"] == 8
    assert traces["odd/both/native/phi"].shape == (17, 3)


def test_predictions_precede_measurements(tmp_path):
    existing = ledger(CHECKS)
    assert [e["event"] for e in existing.entries[:2]] == ["V11", "V12"]
    record = ledger(tmp_path)
    assert record.head == PLAN
    record.append("messung", doc=0)
    assert ledger(tmp_path).entries[2]["previous"] == PLAN
    record.path.write_bytes(record.path.read_bytes().splitlines(keepends=True)[2])
    with pytest.raises(ValueError):
        ledger(tmp_path)


def test_only_primary_window_touched(monkeypatch):
    primary = np.zeros((200, 1024), dtype=np.int32)

    class Protected:
        shape, dtype = (200, 2048), np.int32

        def __getitem__(self, where):
            assert where == (slice(None), slice(None, 1024))
            return primary

    def load(path, **kw):
        assert kw == dict(mmap_mode="r", allow_pickle=False)
        return Protected()

    monkeypatch.setattr(np, "load", load)
    monkeypatch.setattr(tok, "WINDOW_SHA", hashlib.sha256(primary.tobytes()).hexdigest())
    np.testing.assert_equal(tok.window("eval_docs.npy"), primary)


def test_llama_collection_and_verified_restart(tmp_path, monkeypatch):
    from transformers import LlamaConfig, LlamaForCausalLM

    from dauerfeuer import gegenereignis as gpu, gegenereignis_llama as groups
    from dauerfeuer.gegenereignis_report import load_documents, reduce_documents

    torch.manual_seed(91)
    tokenizer = Greedy()
    config = LlamaConfig(vocab_size=20, hidden_size=16, intermediate_size=24, num_hidden_layers=2,
                         num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=768)
    model = LlamaForCausalLM(config).eval().requires_grad_(False)
    monkeypatch.setattr(groups, "N_LAYERS", 2)
    monkeypatch.setattr(groups, "D_MLP", 24)
    community = groups.Communities([dict(id="one", gamma=256, members=[1, 2]),
                                     dict(id="two", gamma=256, members=[24, 25])])
    monkeypatch.setattr(gpu.llama, "encode_window",
                        lambda tokenizer, raw: ([0] + tokenizer.encode(raw.decode()), None))
    r = Reader(model, tokenizer.vocab, groups=community)
    record = ledger(tmp_path)
    inputs = [[2, 8] * 320] * 2
    args = (tmp_path, "llama", r, tokenizer, tokenizer.vocab, inputs, record)
    output, (tops, risks, favorites) = gpu._collect(*args)
    assert tops[0].shape == (640, 2, 5)
    assert risks[0].shape == favorites[0].shape == (640,)
    assert output["odd"]["C"]["documents"] == 1
    assert output["odd"]["B"]["communities"]["V12"] == OPEN  # no late members
    assert "gap" in output["odd"]["B"]["both"]["signals"]["early"]
    assert len(record.get("messung")) == 2
    monkeypatch.setattr(r, "document", lambda *a: pytest.fail("Unnecessary recomputation"))
    second, _ = gpu._collect(*args)
    assert len(record.get("messung")) == 2
    assert second["odd"]["positions"] == 640
    rows = []
    for file in sorted((tmp_path / "llama").glob("0*.npz")):
        with np.load(file) as archive:
            rows.append({k: archive[k] for k in archive if k not in ("controls", "top", "risk", "favorite")})
    packed = tmp_path / "reduced.npz"
    np.savez_compressed(packed, **reduce_documents(rows))
    check, _ = summarize(load_documents(packed))
    for report in (output, check):
        np.testing.assert_allclose(report["odd"]["B"]["both"]["signals"]["native"]["phi"]["value"],
                                   second["odd"]["B"]["both"]["signals"]["native"]["phi"]["value"])
    (tmp_path / "llama" / "000.npz").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Changed result"):
        gpu._collect(*args)
