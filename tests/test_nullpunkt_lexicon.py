"""Synthetic byte-BPE pieces, without network or model dependencies."""

import json

import numpy as np
import pytest

from dauerfeuer.nullpunkt_lexicon import SETTINGS, build_lexicon


def _build(*rows, next_piece=" "):
    length = max(map(len, rows))
    padded = [row + [" "] * (length - len(row)) + [next_piece] + [" day"] * (length - 1)
              for row in rows]
    forms, ids = np.unique(np.array(padded).ravel(), return_inverse=True)

    class Tokenizer:
        def decode(self, tokens, clean_up_tokenization_spaces):
            assert not clean_up_tokenization_spaces
            return str(forms[tokens[0]])

    return build_lexicon(Tokenizer(), ids.reshape(len(rows), 2 * length), length)


def test_target_alignment_word_boundaries_and_punctuation():
    # Token 0 never has a predicting query. Neither half of a split word qualifies.
    masks, info = _build([" the", " the", "ory", " of", " and", " the", ",", "of", " "],
                         [" pre", "the", " and", "’s", " the", "_", "of", " day", "time"],
                         ["!", ".", ",", " ;", ":", "!", "?", "!!", " And"])
    assert all(a.shape == (3, 8) and a.dtype == bool for a in masks.values())
    assert np.flatnonzero(masks["the"]).tolist() == [4]
    assert np.flatnonzero(masks["of"]).tolist() == [2, 6]
    assert np.flatnonzero(masks["and"]).tolist() == [3]
    assert masks["closed"].sum() == 4 and not masks["open"].any()
    assert masks["punctuation"].sum() == 7
    assert info["excluded_focus"] == ["the", "of", "and"]
    assert not masks["matched_closed"].any()
    assert not masks["matched_punctuation"].any()


def test_last_target_only_uses_window_one_to_exclude_fragments():
    masks, info = _build([" ", " the", " day"], next_piece="s")
    assert masks["the"][0].tolist() == [True, False]
    assert info["type_counts"] == {"the": 1}
    _, info = _build([" ", " the", " day"], next_piece=" and")
    assert info["type_counts"] == {"the": 1, "day": 1}


def test_pooled_type_match_balances_within_each_document_and_hides_text():
    masks, info = _build(["opaque", " the", " the", " the", " day", " day", ".", "."],
                         ["opaque", " the", " day", " day", ".", "."],
                         ["opaque", " of"], ["opaque", " name"])
    # 'of' and 'name' have the same frequency, but never share a document.
    assert info["pairs"]["closed"] == [
        dict(target="the", control="day", n_target=4, n_control=4, per_side=3, documents=2)]
    assert info["excluded_focus"] == ["of", "and"]
    assert masks["matched_closed"].sum(1).tolist() == [2, 1, 0, 0]
    assert masks["matched_open"].sum(1).tolist() == [2, 1, 0, 0]
    assert np.flatnonzero(masks["matched_closed"][0]).tolist() == [0, 2]
    assert masks["matched_punctuation"].sum(1).tolist() == [2, 2, 0, 0]
    assert masks["punct_open"].sum(1).tolist() == [2, 2, 0, 0]
    assert "opaque" not in json.dumps([info, SETTINGS], allow_nan=False)


def test_ratio_limit_unique_controls_and_best_joint_assignment():
    # Each control is used at most once. A greedy 11:11 match would strand 'of'.
    row = [" "] + [" the"] * 11 + [" of"] * 12 + [" time"] * 11 + [" day"] * 10
    masks, info = _build(row)
    assert {(p["target"], p["control"]) for p in info["pairs"]["closed"]} == {
        ("the", "day"), ("of", "time")}
    assert masks["matched_open"].sum() == masks["matched_closed"].sum() == 21
    masks, info = _build([" "] + [" the"] * 12 + [" day"] * 10)
    assert info["pairs"]["closed"] == []
    assert not masks["matched_open"].any()


def test_empty_support_and_shape_contract():
    masks, info = _build([" ", " ", " "])
    assert all(not v.any() for v in masks.values())
    assert not info["type_counts"]
    with pytest.raises(ValueError, match="two contiguous"):
        build_lexicon(None, np.ones((2, 3)), 3)
