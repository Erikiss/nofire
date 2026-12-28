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


def script_events(tokenizer, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return script onsets and the subset with a split UTF-8 prediction context.

    Mark the first byte of a change between consecutive script-bearing letters.
    Work on whole documents, before taking overlapping windows. Ignore nonletters
    and Common, Inherited and Unknown script values. A token containing several
    changes counts once. Both flags are independent of the model's predictions.
    """
    pieces = _token_bytes(tokenizer, ids)
    onsets = np.zeros(ids.shape, dtype=bool)
    split = np.zeros_like(onsets)
    for row, marks, flagged in zip(ids, onsets, split):
        parts = [pieces[i] for i in row]
        edges = np.cumsum([0] + [len(part) for part in parts])
        # A document prefix may end partway through a character. Leave just
        # that suffix undecoded. Decode strictly across all token boundaries.
        raw = b"".join(parts)
        text, consumed = codecs.utf_8_decode(raw, "strict", False)
        previous = None
        offset = 0
        for char in text:
            if char.isalpha():
                current = script(char)
                if current not in ("Zyyy", "Zinh", "Zzzz"):
                    if previous is not None and current != previous:
                        marks[edges.searchsorted(offset, side="right") - 1] = True
                    previous = current
            offset += len(char.encode("utf-8"))

        # Either H[t-1] or H[t] may predict a mandatory continuation byte
        # (10xxxxxx), even when the changed letter itself is a complete token.
        inside = np.empty(len(raw) + 1, dtype=bool)
        inside[:-1] = (np.frombuffer(raw, dtype=np.uint8) & 0xC0) == 0x80
        inside[-1] = consumed < len(raw)
        cuts = inside[edges]
        flagged[:] = marks & (cuts[:-1] | cuts[1:])
    return onsets, split


def script_onsets(tokenizer, ids: np.ndarray) -> np.ndarray:
    """Return all script onsets, including those adjacent to a split character."""
    return script_events(tokenizer, ids)[0]


def event_groups(tokenizer, ids, pairs, split):
    """Partition intact pairs by a cue visible BEFORE the onset in the same window.

    Both the Atlas and Neuron Communities describe a native script following
    a language label. A preceding ASCII colon is an observable proxy, not a
    language classifier. Ignore only horizontal spaces, never cross a newline.
    """
    complete = pairs & ~split
    colon = np.zeros_like(pairs)
    if complete.any():
        pieces = _token_bytes(tokenizer, ids)
        for doc, t in zip(*np.nonzero(complete)):
            for pos in range(t - 1, -1, -1):
                piece = pieces[ids[doc, pos]]
                if not piece:  # special token
                    break
                suffix = piece.rstrip(b" \t")
                if suffix:
                    colon[doc, t] = suffix.endswith(b":")
                    break
    return {"all": pairs, "complete": complete, "colon": colon, "other": complete & ~colon}
