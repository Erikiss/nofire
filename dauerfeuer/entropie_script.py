"""Exploratory script transitions in Pythia's ByteLevel evaluation documents."""

from __future__ import annotations

import codecs

import numpy as np
from fontTools.unicodedata import script


def _token_bytes(tokenizer, ids: np.ndarray) -> dict[int, bytes]:
    # ByteLevel represents each byte by one code point. Printable bytes keep
    # their Latin-1 character, the others are mapped consecutively from U+0100.
    direct = [*range(33, 127), *range(161, 173), *range(174, 256)]
    decoder = {chr(i): i for i in direct}
    rest = sorted(set(range(256)).difference(direct))
    decoder.update({chr(256 + j): i for j, i in enumerate(rest)})

    added = tokenizer.added_tokens_decoder
    # Pythia's <|padding|> may have no named role in all_special_ids.
    special = set(tokenizer.all_special_ids) | {i for i, t in added.items() if t.special}
    pieces = {}
    for i in np.unique(ids).tolist():
        token = tokenizer.convert_ids_to_tokens(i)
        if i in special:
            pieces[i] = b""  # e.g. the letters in <|endoftext|> are not text
        elif i in added:
            pieces[i] = token.encode("utf-8")  # Pythia's literal space runs
        else:
            pieces[i] = bytes(decoder[c] for c in token)
    return pieces


def script_onsets(tokenizer, ids: np.ndarray) -> np.ndarray:
    """Mark the first byte of a change between consecutive script-bearing letters.

    Work on whole documents, before taking overlapping windows. Ignore nonletters
    and Common, Inherited and Unknown script values. A token containing several
    changes counts once. This definition uses no model outputs.
    """
    pieces = _token_bytes(tokenizer, ids)
    onsets = np.zeros(ids.shape, dtype=bool)
    for row, marks in zip(ids, onsets):
        parts = [pieces[i] for i in row]
        ends = np.cumsum([len(part) for part in parts])
        # A document prefix may end partway through a character. Leave just
        # that suffix undecoded. Decode strictly across all token boundaries.
        text, _ = codecs.utf_8_decode(b"".join(parts), "strict", False)
        previous = None
        offset = 0
        for char in text:
            if char.isalpha():
                current = script(char)
                if current not in ("Zyyy", "Zinh", "Zzzz"):
                    if previous is not None and current != previous:
                        marks[ends.searchsorted(offset, side="right")] = True
                    previous = current
            offset += len(char.encode("utf-8"))
    return onsets
