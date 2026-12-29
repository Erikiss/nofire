"""Frozen lexical pairs and text coordinates for the distribution predicting t+1."""

from __future__ import annotations

import numpy as np
from fontTools.unicodedata import script

from . import entropie_script, nullpunkt_lexicon as lex

# Assumptions. Short unambiguous lists favor abstention over coverage. These
# are local lexical cues, never an inferred language for an entire document.
SETTINGS = {
    "anchors": {
        "en": "the and this that these those which with would could should their because".split(),
        "de": "und das ich wir sind nicht auch eine einen dass aber oder werden wurde".split(),
    },
    "anchor_distance": 8,
    "language": "whole single-token anchor, lowercased, else unknown; last anchor in window",
    "sentence_breaks": ".!?。！？\r\n",
    "sentence_start": "first token carrying a letter after document or sentence break",
    "word": "ASCII letters adjacent across BPE edge as in semantik; start after boundary",
    "script": "first Unicode letter script in complete token, Zzzz if unavailable",
    "script_change": "entropie_script.script_events onset on complete token",
    "language_change": "different language from preceding nearby anchor",
    "switch": "script_change or language_change, exclude split UTF-8",
    "stable": "comparable script or language with neither change, exclude split UTF-8",
    "matching": "learn lexical pairs on even documents and apply unchanged to odd documents",
}


def _lexical(tokenizer, docs, length):
    train, info = lex.build_lexicon(tokenizer, docs[::2], length)
    masks = {key: np.zeros((len(docs), length - 1), bool) for key in train}
    for key, values in train.items():
        masks[key][::2] = values

    # No second call to the assignment algorithm, even for a pair absent
    # from the test fold. Unmatched focus words still get descriptive masks.
    hits = lex._occurrences(tokenizer, docs[1::2], length)
    for group in ("closed", "open", "punctuation"):
        for word in lex.SETTINGS[group]:
            for d, positions in hits.get(word, {}).items():
                masks[group][2 * d + 1, positions] = True
                if word in lex._FOCUS:
                    masks[word][2 * d + 1, positions] = True

    info["odd_pairs"] = {}
    for group, other in (("closed", "matched_open"), ("punctuation", "punct_open")):
        support = info["odd_pairs"][group] = []
        for pair in info["pairs"][group]:
            a, b = pair["target"], pair["control"]
            x, y = hits.get(a, {}), hits.get(b, {})
            shared = x.keys() & y.keys()
            count = 0
            for d in shared:
                n = min(len(x[d]), len(y[d]))
                masks["matched_" + group][2 * d + 1, lex._midpoints(x[d], n)] = True
                masks[other][2 * d + 1, lex._midpoints(y[d], n)] = True
                count += n
            support.append(dict(target=a, control=b, per_side=count, documents=len(shared)))
    info["odd_counts"] = {k: int(m[1::2].sum()) for k, m in masks.items()}
    info["odd_documents"] = {k: int(m[1::2].any(axis=1).sum()) for k, m in masks.items()}
    return masks, info


def _piece(raw):
    # script_events validates the joined document. A failure to decode one
    # piece in isolation then means a split at either edge, including a
    # truncated final character. Never classify a replacement character.
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return "", "Zzzz", True
    for c in text:
        if c.isalpha() and (code := script(c)) not in ("Zyyy", "Zinh", "Zzzz"):
            return text, code, False
    return text, "Zzzz", False


def coordinates(tokenizer, docs: np.ndarray, length: int):
    """Return masks, matching metadata and pickle-free coordinates indexed by [doc,query]."""
    masks, matching = _lexical(tokenizer, docs, length)
    # The extra token is only a right-boundary witness for the last target.
    ids = docs[:, :length + 1]
    onsets, split_onsets = entropie_script.script_events(tokenizer, ids)
    pieces = {i: _piece(raw) for i, raw in entropie_script._token_bytes(tokenizer, ids).items()}
    shape = (len(docs), length)
    coords = {key: np.zeros(shape, bool) for key in
              ("sentence_start", "word_internal", "word_start", "language_change", "stable", "split_byte")}
    coords["script_change"] = (onsets & ~split_onsets)[:, :length]
    coords["language"] = np.full(shape, "unknown", dtype="U7")
    coords["script"] = np.full(shape, "Zzzz", dtype="U4")
    languages = {w: lang for lang, words in SETTINGS["anchors"].items() for w in words}
    for d, row in enumerate(ids):
        parts = [pieces[i] for i in row]
        sentence, seen_script = True, False
        anchor = None
        for t, (text, code, split) in enumerate(parts[:-1]):
            coords["split_byte"][d, t] = split
            if split:
                continue
            coords["script"][d, t] = code
            letter = code != "Zzzz"
            comparable = seen_script and letter
            seen_script |= letter
            for char in text:
                if char in SETTINGS["sentence_breaks"]:
                    sentence = True
                elif char.isalpha():
                    if sentence:
                        coords["sentence_start"][d, t] = True
                    sentence = False

            # Match semantik.token_kinds on adjacent ASCII letters. Starts
            # require an actual left boundary, not just a failed internal test.
            prev = parts[t - 1][0][-1:] if t else ""
            first = text[:1]
            if first.isascii() and first.isalpha() and prev.isascii() and prev.isalpha():
                coords["word_internal"][d, t] = True
            left = not t or text.startswith(" ") or lex._boundary(prev)
            word = text.removeprefix(" ")
            coords["word_start"][d, t] = left and word[:1].isascii() and word[:1].isalpha()

            # Single-token lexical evidence only. A script onset can occur
            # within a token; script_events records it once at the first byte.
            lang = languages.get(word.lower())
            if lang and left and lex._boundary(parts[t + 1][0][:1]):
                coords["language"][d, t] = lang
                if anchor and t - anchor[0] <= SETTINGS["anchor_distance"]:
                    comparable = True
                    coords["language_change"][d, t] = anchor[1] != lang
                anchor = (t, lang)
            coords["stable"][d, t] = comparable
    coords["switch"] = coords["script_change"] | coords["language_change"]
    coords["stable"] &= ~coords["switch"]
    # Token zero provides left context, but has no predicting query.
    return masks, matching, {k: values[:, 1:] for k, values in coords.items()}
