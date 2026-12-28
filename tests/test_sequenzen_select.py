"""Exploratory selection on local synthetic JSONL files, without model or hub access."""

import json

import numpy as np
import pytest

from conftest import tiny_cfg
from dauerfeuer import data
from dauerfeuer.sequenzen_select import select


GEN = "ACGT" * 5
AA = "E" * 20
T = 1024


class _Tokenizer:
    """One id per UTF-8 byte in the fixtures, except for one merged token."""

    all_special_ids = []
    added_tokens_decoder = {}

    def __len__(self):
        return 257

    def __call__(self, texts, add_special_tokens):
        assert not add_special_tokens
        return {"input_ids": [list(text.encode().replace(b"Y.EE", b"\x00")) for text in texts]}

    def convert_ids_to_tokens(self, i):
        return {0: "Y.EE", 32: "Ġ"}.get(i, chr(i))


@pytest.fixture
def choose(tmp_path, monkeypatch):
    cfg = tiny_cfg()
    cfg.data.seq_len = T
    cfg.data.eval_files = ["test.jsonl"]
    cfg.data.train_files = ["val.jsonl"]
    cfg.data.eval_docs = cfg.data.stream_val_seqs = 1
    manifest = {"eval_doc_meta": [{"file": "test.jsonl", "index": 0}],
                "stream_val_doc_meta": [{"file": "test.jsonl", "index": 1}]}
    monkeypatch.setattr(data, "resolve_file", lambda dataset, filename, revision: tmp_path / filename)

    def run(docs, limit=100, val=(), stream_index=1):
        manifest["stream_val_doc_meta"][0]["index"] = stream_index
        for filename, texts in (("test.jsonl", docs), ("val.jsonl", val)):
            (tmp_path / filename).write_text("".join(json.dumps({"text": s}) + "\n" for s in texts))
        rows, _ = select(cfg, _Tokenizer(), manifest, limit=limit)
        return rows

    return run


def _doc(text):
    return text.ljust(T, ".")


def test_order_exclusions_copies_and_independent_caps(choose):
    used = [_doc("eval." + GEN), _doc("stream." + AA)]
    first = _doc("1." + GEN)
    both = _doc("2." + GEN + "." + AA)
    rows = choose([*used, *used, _doc("ordinary text"), first, first, both,
                   _doc("3." + GEN + "." + AA), _doc("4." + AA)], limit=2)
    assert [(w.file, w.index) for w in rows["gencode"]] == [("test.jsonl", 5), ("test.jsonl", 7)]
    assert [w.index for w in rows["aminosaeure"]] == [7, 8]


def test_validation_follows_test_and_skips_cross_file_copies(choose):
    first = _doc("test." + GEN)
    held = _doc("stream." + AA)
    rows = choose(["", held, first, held], stream_index=3, val=[first, _doc("val." + GEN), _doc(AA)])
    assert [(w.file, w.index) for w in rows["gencode"]] == [("test.jsonl", 2), ("val.jsonl", 1)]
    assert [(w.file, w.index) for w in rows["aminosaeure"]] == [("val.jsonl", 2)]


def test_per_kind_token_thresholds_and_not_dna(choose):
    rows = choose(["", "", _doc(GEN)[:-1], _doc(GEN[:-1] + "." + AA[:-1]),
                   _doc("ACGTN" * 5), _doc(GEN.lower() + "." + AA[:-1]),
                   _doc(GEN[:-1] + "." + AA), _doc(GEN), _doc("u" * 10 + "." + "U" * 10)])
    assert [w.index for w in rows["gencode"]] == [5, 7, 8]
    assert [w.index for w in rows["aminosaeure"]] == [6]
    assert rows["gencode"][0].masks["aminosaeure"].sum() == 19
    assert rows["aminosaeure"][0].masks["gencode"].sum() == 19


def test_first_match_anchors_one_shared_window_with_clipped_offsets(choose):
    middle = "." * 700 + AA + "." * 52 + GEN + "." * 800 + AA
    rows = choose(["", "", middle, GEN + "." * 1500, "." * 1600 + AA])
    gen, left = rows["gencode"]
    aa, right = rows["aminosaeure"]
    assert gen.offset == aa.offset == 700 - T // 2
    assert left.offset == 0 and right.offset == 1600 + len(AA) - T
    np.testing.assert_array_equal(gen.ids, np.frombuffer(middle.encode(), np.uint8)[188:1212])
    np.testing.assert_array_equal(aa.ids, gen.ids)
    np.testing.assert_array_equal(np.flatnonzero(gen.masks["aminosaeure"]), np.arange(512, 532))
    np.testing.assert_array_equal(np.flatnonzero(gen.masks["gencode"]), np.arange(584, 604))


def test_full_document_boundaries_and_partial_token_letters(choose):
    # Cropping before matching would invent a hit at either edge.
    right = (GEN + ".").ljust(T - 20, ".") + AA + "x"
    left = ("." * 187 + "x" + AA).ljust(700, ".") + GEN + "." * 800
    # Two bytes for é, then one token Y.EE with only the E bytes in the match.
    short = "éY." + AA  # 19 matching tokens, despite 20 matching bytes
    rows = choose(["", "", right, left, _doc(short) + "..", _doc(short + "D") + ".."])
    assert [w.offset for w in rows["gencode"]] == [0, 188]
    assert not any(w.masks["aminosaeure"].any() for w in rows["gencode"])
    assert [w.index for w in rows["aminosaeure"]] == [5]
    window = rows["aminosaeure"][0]
    np.testing.assert_array_equal(np.flatnonzero(window.masks["aminosaeure"]), np.arange(2, 22))
    expected = np.zeros((T, 20))
    expected[2, 3] = 2  # E, E
    expected[3:21, 3] = 1
    expected[21, 2] = 1  # D
    np.testing.assert_array_equal(window.letters, expected)
