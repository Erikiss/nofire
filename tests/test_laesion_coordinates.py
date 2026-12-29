"""Held-out matching and multilingual BPE boundaries, entirely offline."""

import json

import numpy as np
import pytest

from dauerfeuer.laesion_coordinates import SETTINGS, coordinates


def _build(*rows, witness=" "):
    # Identical printable-byte mapping to ByteLevel, with explicit byte cuts.
    direct = [*range(33, 127), *range(161, 173), *range(174, 256)]
    encoder = {i: chr(i) for i in direct}
    encoder.update({i: chr(256 + j) for j, i in enumerate(sorted(set(range(256)) - set(direct)))})
    length = max(map(len, rows))
    vocab = []

    def token(s):
        raw = s.encode() if isinstance(s, str) else s
        if raw not in vocab:
            vocab.append(raw)
        return vocab.index(raw)

    ids = np.array([[token(x) for x in row + [" "] * (length - len(row)) +
                     [witness] + [" day"] * (length - 1)] for row in rows])

    class Tokenizer:
        all_special_ids = []
        added_tokens_decoder = {}

        def convert_ids_to_tokens(self, i):
            return "".join(encoder[b] for b in vocab[i])

        def decode(self, ids, clean_up_tokenization_spaces):
            return vocab[ids[0]].decode("utf-8", "replace")

    return coordinates(Tokenizer(), ids, length)


def test_only_even_rows_define_pairs_and_counts():
    train = [" ", " the", " day", " of", " time", "."]
    unseen = [" ", " the", " name", " name", " the", " of", " time", " time", " time"]
    masks, info, _ = _build(train, unseen, train, [" ", " the", " the", " the", " day"])
    # Whichever pair is tied on the even rows, use its frozen words to check support.
    pairs = info["pairs"]["closed"]
    assert len(pairs) == 2 and "name" not in info["type_counts"]
    assert info["excluded_focus"] == ["and"]
    assert all(p["n_target"] == p["n_control"] == 2 for p in pairs)
    for k, v in info.items():
        if not k.startswith("odd_"):
            assert _build(train, [" ", " and", " name"], train, [" ", " and", " name"])[1][k] == v
    np.testing.assert_array_equal(masks["matched_closed"].sum(1), masks["matched_open"].sum(1))
    assert info["odd_counts"]["matched_closed"] == sum(p["per_side"] for p in info["odd_pairs"]["closed"])
    assert not masks["matched_open"][1, 1:3].any()
    json.dumps([SETTINGS, info], allow_nan=False)


def test_midpoint_sampling_and_missing_partner():
    masks, info, _ = _build([" ", " the", " day"], [" ", " the", " the", " the", " day", " day"],
                            [" ", " of", " time"], [" ", " of", " word"])
    assert np.flatnonzero(masks["matched_closed"][1]).tolist() == [0, 2]
    assert info["odd_documents"]["matched_open"] == 1
    assert info["odd_counts"]["matched_open"] == 2
    assert masks["of"][3, 0] and not masks["matched_closed"][3].any()


def test_target_offset_and_whole_word_anchors():
    masks, _, coords = _build(["the", " und", " bestimm", "ung", ".", " The", " and"], witness="rew")
    assert all(x.shape == (1, 6) and x.dtype != object for x in (*masks.values(), *coords.values()))
    assert coords["word_internal"][0].tolist() == [False, False, True, False, False, False]
    assert coords["word_start"][0].tolist() == [True, True, False, False, True, True]
    assert coords["sentence_start"][0].tolist() == [False, False, False, False, True, False]
    assert coords["language"][0].tolist() == ["de", "unknown", "unknown", "unknown", "en", "unknown"]
    assert coords["switch"][0].tolist() == [True, False, False, False, True, False]
    assert not coords["script_change"].any()
    np.testing.assert_array_equal(coords["switch"], coords["language_change"])
    assert not (coords["switch"] & coords["stable"]).any()


def test_script_complete_letters_only_and_context_reset():
    _, _, c = _build(["the", "!", " π", "Ж", "Ж", "a"],
                      ["!", "Ж", b" \xce", b"\xb1", "β", "a"])
    assert c["script"][0].tolist() == ["Zzzz", "Grek", "Cyrl", "Cyrl", "Latn"]
    assert c["split_byte"][1].tolist() == [False, True, True, False, False]
    assert c["switch"].tolist() == [[0, 1, 1, 0, 1], [0, 0, 0, 0, 1]]
    assert not c["language_change"].any()
    np.testing.assert_array_equal(c["switch"], c["script_change"])
    assert c["stable"].tolist() == [[0, 0, 0, 1, 0], [0, 0, 0, 1, 0]]
    with pytest.raises(UnicodeDecodeError):
        _build(["a", b"\xce", "a"])


def test_no_anchor_across_long_gap_or_document_boundary():
    _, _, c = _build(["the"] + [" text"] * SETTINGS["anchor_distance"] + [" und"],
                      [" ", " the", "\n", "and"])
    assert not c["switch"].any()
    assert c["sentence_start"][1, :3].tolist() == [True, False, True]
    assert not c["stable"][1, 0]


def test_punctuation_pairs_do_not_train_on_new_forms_in_odd_documents():
    masks, info, _ = _build(["x", ".", " day"], ["x", ".", " day", ",", " time"])
    assert info["pairs"]["punctuation"][0]["target"] == "."
    assert info["odd_pairs"]["punctuation"] == [
        dict(target=".", control="day", per_side=1, documents=1)]
    assert masks["punctuation"][1].tolist() == [True, False, True, False]
    assert masks["matched_punctuation"][1].tolist() == [True, False, False, False]
    assert masks["punct_open"][1].tolist() == [False, True, False, False]
