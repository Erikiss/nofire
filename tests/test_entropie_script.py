"""Exploratory script onsets, using a toy ByteLevel vocabulary offline."""

from types import SimpleNamespace

import numpy as np
import pytest

from dauerfeuer.entropie_script import script_onsets


class _Tokenizer:
    all_special_ids = [0]
    added_tokens_decoder = {1: SimpleNamespace(special=False), 14: SimpleNamespace(special=True)}
    symbols = [
        "<|endoftext|>", "  ", "a", "Ã©", "ĠÐ", "ĸ", "Ñı",  # special, spaces, a, é, [ Ж], я
        "!", "12", "Î¼Ìģ", "ãĥ¼", "ðŁĺĢ", "aÐĸa", "æ¼¢",  # !, 12, μ + accent, ー, 😀, aЖa, 漢
        "<|padding|>",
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
