"""F8: compare frozen, prefix-only text rules with reassigned explanations."""

from __future__ import annotations

import json

import numpy as np
import regex

from .communities_stats import Partial
from .entropie_stats import interval

PREFIX_BYTES = 160
REGEX_TIMEOUT = 0.01  # seconds per prefix on the first attempt
REGEX_RETRY_TIMEOUT = 1.0  # one retry absorbs load spikes; real backtracking still fails
_CHUNK = 8


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate key in explanation file: {key}")
        result[key] = value
    return result


def parse_rules(data: bytes, ids: list[str]) -> dict[str, dict]:
    """Require one nonempty explanation and one compilable pattern for every ID."""
    rules = json.loads(data.decode("utf-8"), object_pairs_hook=_unique)
    if not isinstance(rules, dict) or set(ids) != set(rules) or len(ids) != len(rules):
        raise ValueError("Explanation IDs must match the selection exactly")
    for cid, row in rules.items():
        if (not isinstance(row, dict) or set(row) != {"explanation", "pattern"}
                or not all(isinstance(v, str) and v.strip() for v in row.values())):
            raise ValueError(f"Incomplete explanation or pattern for {cid}")
        try:
            regex.compile(row["pattern"])
        except regex.error as exc:
            raise ValueError(f"Invalid regular expression for {cid}: {exc}") from exc
    return rules


def _search(pattern, text):
    """Search with a short timeout, then retry once with a long one before giving up."""
    try:
        return pattern.search(text, timeout=REGEX_TIMEOUT)
    except TimeoutError:
        return pattern.search(text, timeout=REGEX_RETRY_TIMEOUT)


def _hits(win, valid, ids, rules):
    """Decode each visible prefix only once, using the examples' byte convention."""
    patterns = [regex.compile(rules[cid]["pattern"]) for cid in ids]
    hits = np.zeros((*valid.shape, len(ids)), bool)
    for d, raw in enumerate(win.raw):
        positions = np.flatnonzero(valid[d])
        prefixes = [raw[max(0, b - PREFIX_BYTES):b].decode("utf-8", "replace")
                    for b in win.starts[d, positions + 1]]
        for j, pattern in enumerate(patterns):
            try:
                hits[d, positions, j] = [_search(pattern, s) is not None
                                          for s in prefixes]
            except TimeoutError as exc:
                raise ValueError(f"Regular expression timed out for {ids[j]}") from exc
    return hits


def _comparison(scores, index):
    """Average over all estimable wrong assignments to this target on each draw."""
    own = scores[:, index]
    other = scores[:, np.arange(scores.shape[1]) != index]
    n = np.isfinite(other).sum(1)
    swapped = np.divide(np.nansum(other, axis=1), n, out=np.full_like(own, np.nan), where=n > 0)
    return dict(own=interval(own), swapped=interval(swapped), difference=interval(own - swapped))


def simulate(win, valid, base, ids, signals, rules, weights):
    """Refit controls on every paired document draw, keeping the rules fixed."""
    hits = _hits(win, valid, ids, rules)

    def scores(y):
        fit = Partial(valid, base, y, weights)
        return np.concatenate([fit.score(hits[..., j:j + _CHUNK])
                               for j in range(0, len(ids), _CHUNK)], axis=1)

    # No direction is specified for Pythia firing. Score it by partial R².
    fire = [(str(seed), key, y[key]) for seed, y in win.outcomes.items()
            for key in ("dicht_q", "dicht_k")]
    squared = scores(np.stack([a for _, _, a in fire], axis=-1)) ** 2
    result = {}
    for start in range(0, len(ids), _CHUNK):
        # A hit should predict more activity in the named community. Keep the sign.
        r = scores(signals[..., start:start + _CHUNK])
        for col, cid in enumerate(ids[start:start + _CHUNK]):
            i = start + col
            signal = _comparison(r[..., col], i)
            entry = result[cid] = {}
            for j, (seed, key, _) in enumerate(fire):
                entry.setdefault(seed, {"signal": signal})[key] = _comparison(squared[..., j], i)
    return result
