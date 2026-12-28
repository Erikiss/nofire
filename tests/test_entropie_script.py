"""Exploratory script onsets, using a toy ByteLevel vocabulary offline."""

from types import SimpleNamespace

import numpy as np
import pytest

from dauerfeuer.entropie_script import event_groups, script_events, script_onsets


class _Tokenizer:
    all_special_ids = [0]
    added_tokens_decoder = {1: SimpleNamespace(special=False), 14: SimpleNamespace(special=True)}
    symbols = [
        "<|endoftext|>", "  ", "a", "Ã©", "ĠÐ", "ĸ", "Ñı",  # special, spaces, a, é, [ Ж], я
        "!", "12", "Î¼Ìģ", "ãĥ¼", "ðŁĺĢ", "aÐĸa", "æ¼¢",  # !, 12, μ + accent, ー, 😀, aЖa, 漢
        "<|padding|>", "Ã", "©Ñı", "ÑıÃ", "©",  # special, start of é, end + я, я + start, end
        ":", "Ċ", "ĉ", ":Ñı", "a:Ġ",  # colon, newline, tab, colon + я, a + colon + space
    ]

    def convert_ids_to_tokens(self, i):
        return self.symbols[i]


def test_script_onsets_across_bytes_and_documents():
    # First row ends in a truncated character. The next document starts afresh.
    ids = np.array([[2, 3, 4, 5, 6, 7, 4], [6, 0, 1, 14, 7, 8, 2]])
    actual = script_onsets(_Tokenizer(), ids)
    assert actual.dtype == np.bool_
    np.testing.assert_array_equal(actual, [[0, 0, 1, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 1]])


def test_script_onsets_common_letters_marks_and_multiple_changes():
    ids = np.array([[9, 10, 11, 9, 13, 12, 3]])
    np.testing.assert_array_equal(script_onsets(_Tokenizer(), ids), [[0, 0, 0, 0, 1, 1, 0]])


def test_script_onsets_reject_malformed_interior_bytes():
    with pytest.raises(UnicodeDecodeError):
        script_onsets(_Tokenizer(), np.array([[2, 4, 2]]))


def test_script_events_flag_either_prediction_boundary_and_truncated_tail():
    ids = np.array([
        [2, 15, 16, 2],  # é straddles the left edge of the token containing я
        [2, 17, 18, 2],  # é straddles its right edge
        [2, 4, 5, 6],    # the changed letter Ж itself is split
        [2, 6, 2, 17],   # complete я followed by a truncated character in the same token
        [2, 6, 2, 4],    # only a partial letter at the end, no identifiable change there
    ])
    onsets, split = script_events(_Tokenizer(), ids)
    np.testing.assert_array_equal(onsets, [[0, 0, 1, 1], [0, 1, 0, 0], [0, 1, 0, 0],
                                           [0, 1, 1, 1], [0, 1, 1, 0]])
    np.testing.assert_array_equal(split, [[0, 0, 1, 0], [0, 1, 0, 0], [0, 1, 0, 0],
                                          [0, 0, 0, 1], [0, 0, 0, 0]])
    assert split.dtype == np.bool_ and not np.any(split & ~onsets)
    np.testing.assert_array_equal(onsets, script_onsets(_Tokenizer(), ids))


def test_colon_cue_only_uses_visible_prefix_at_intact_boundaries():
    ids = np.array([
        [2, 19, 21, 1, 6, 6],  # horizontal whitespace is ignored
        [2, 19, 20, 1, 6, 6],  # a newline breaks the cue
        [2, 19, 14, 1, 6, 6],  # so does a special token
        [2, 2, 2, 1, 22, 6],   # a colon in the onset token is not visible yet
        [2, 2, 2, 23, 6, 6],   # cue not necessarily a separate token
        [2, 2, 2, 19, 4, 5],   # split letter, excluded from both subgroups
    ])
    tokenizer = _Tokenizer()
    pairs, split = script_events(tokenizer, ids)
    groups = event_groups(tokenizer, ids, pairs, split)
    assert groups["all"].sum() == 6 and groups["complete"].sum() == 5
    np.testing.assert_array_equal(groups["colon"][:, 4], [1, 0, 0, 0, 1, 0])
    np.testing.assert_array_equal(groups["other"][:, 4], [0, 1, 1, 1, 0, 0])
    assert not event_groups(tokenizer, ids[:, 2:], pairs[:, 2:], split[:, 2:])["colon"][0].any()
