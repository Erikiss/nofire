"""Byte-exact controls for window zero. No per-token Unicode decoding of fragments."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
import torch

from .entropie_script import _token_bytes

WINDOW_SHA = "b3fca9ee1d280607f0356f1c67ec9ddb6f886da745f421b1a169e35a963c3468"
KS = (0, 1, 2, 4, 8, 16)
TRAIL = 16


def window(path):
    docs = np.load(path, allow_pickle=False, mmap_mode="r")
    if docs.shape != (200, 2048) or docs.dtype != np.int32:
        raise ValueError("Expected the V7 evaluation pool")
    ids = docs[:, :1024].copy()
    if sha256(ids.tobytes()).hexdigest() != WINDOW_SHA:
        raise ValueError("Unexpected window zero")
    return ids


def letters(raw):
    text = raw.decode("utf8", "surrogateescape")
    return len(text) >= 3 and text.isalpha()


@dataclass(frozen=True)
class Target:
    start: int
    width: int
    kind: str
    cuts: tuple


class Vocab:
    def __init__(self, pieces):
        self.pieces = pieces
        lookup = defaultdict(list)
        for i, part in pieces.items():
            if part:
                lookup[part].append(i)
        self.lookup = dict(lookup)
        self.longest = max(map(len, lookup))
        self.twins = {}
        self.words = {"space": {}, "inside": {}}
        for part, tokens in self.lookup.items():
            bare = part.removeprefix(b" ")
            if bare.decode("utf8", "surrogateescape").isalpha():
                twin = b" " + part if bare == part else bare
                for token in tokens:
                    self.twins[token] = self.lookup.get(twin, [])
            if part != bare and letters(bare):
                for kind in self.words:
                    cuts = self.cuts(part, kind)
                    if cuts:
                        for token in tokens:
                            self.words[kind][token] = cuts
        self.candidates = {k: np.array(list(v), dtype=int) for k, v in self.words.items()}

    @classmethod
    def from_tokenizer(cls, tokenizer):
        return cls(_token_bytes(tokenizer, np.arange(len(tokenizer))))

    def raw(self, ids):
        return b"".join(self.pieces[i] for i in ids)

    def cuts(self, part, kind):
        # Split after the leading space, or at a letter boundary inside the word.
        return tuple((a, b) for j in range(1, len(part))
                     if (j == 1) == (kind == "space")
                     and part[j] & 0xc0 != 0x80
                     for a in self.lookup.get(part[:j], ())
                     for b in self.lookup.get(part[j:], ()))

    def book(self, ids):
        """Lists aligned to canonical *target* rows; distinct token IDs, not strings."""
        parts = [self.pieces[i] for i in ids]
        raw = b"".join(parts)
        p, z, start = [], [], 0
        for i, part in zip(ids, parts):
            prefixes = [j for length in range(1, min(len(raw) - start, self.longest) + 1)
                        for j in self.lookup.get(raw[start:start + length], ()) if j != i]
            p.append(prefixes)
            z.append([j for j in self.twins.get(i, ()) if j not in prefixes])
            start += len(part)
        return p, z

    def targets(self, ids, minpos=128):
        """Require a complete word with a leading ASCII space and a known right boundary."""
        parts = [self.pieces[i] for i in ids]
        raw = b"".join(parts)
        ends = np.cumsum(list(map(len, parts)))
        for i in range(minpos, len(ids) - TRAIL):
            for width in (1, 2):
                if i + width + TRAIL > len(ids):
                    continue
                end = ends[i + width - 1]
                part = b"".join(parts[i:i + width])
                if not part.startswith(b" ") or not letters(part[1:]):
                    continue
                following = raw[end:end + 4].decode("utf8", "surrogateescape")[:1]
                if not following or following.isalnum() or following == "_":
                    continue
                if width == 1:
                    for kind, words in self.words.items():
                        if ids[i] in words:
                            yield Target(i, 1, kind, words[ids[i]])
                else:
                    cuts = tuple(c for c in self.cuts(part, "inside") if c != tuple(ids[i:i + 2]))
                    if cuts:
                        yield Target(i, 2, "recut", cuts)


def accounts(logits, ids, p, z):
    """Order c, p, z, a. Include special and unused output classes in the complement."""
    prob = logits.float().softmax(-1)
    top = prob.argmax(-1)
    device = logits.device
    canonical = torch.as_tensor(ids, dtype=torch.long, device=device).reshape(-1, 1)

    def gather(lists):
        width = max(map(len, lists), default=0)
        slots = np.full((len(lists), width), -1, dtype=np.int64)
        for row, match in zip(slots, lists):
            row[:len(match)] = match
        cols = torch.as_tensor(slots, device=device)
        mass = prob.gather(1, cols.clamp_min(0)).masked_fill(cols < 0, 0).sum(1)
        return mass, (top[:, None] == cols).any(1)

    pm, fav = gather(p)
    zm, twin = gather(z)
    c = prob.gather(1, canonical)[:, 0]
    a = 1 - (c + pm + zm)
    if not torch.isfinite(a).all() or a.min() < -1e-5:
        raise ValueError("Invalid or overlapping accounts")
    return torch.stack((c, pm, zm, a.clamp_min(0), fav, twin), dim=-1).cpu().numpy()


def choose(targets, seed):
    """At most ten interventions, deterministic before looking at any logits."""
    rng = np.random.default_rng(seed)
    result, used = [], set()
    for kind, count in (("space", 4), ("inside", 4), ("recut", 2)):
        pool = [t for t in targets if t.kind == kind and t.start not in used]
        for j in rng.permutation(len(pool))[:count]:
            result.append(pool[j])
            used.add(pool[j].start)
    return result


def align_targets(targets, source, original, dest, ids):
    """Carry Pythia word spans to Llama by exact byte boundaries."""
    ends = np.cumsum([len(source.pieces[i]) for i in original])
    right = np.cumsum([len(dest.pieces[i]) for i in ids])
    by_span = {(right[t.start - 1], right[t.start + t.width - 1], t.kind): t
               for t in dest.targets(ids)}
    return [by_span[key] for t in targets
            if (key := (ends[t.start - 1], ends[t.start + t.width - 1], t.kind)) in by_span]


def best(cuts, logits):
    return max(cuts, key=lambda pair: logits[pair[0]])


def cells(vocab, ids, target, logits, excluded):
    """(word, split word, replacement, split replacement, repeat word) or a recut pair."""
    i, kind = target.start, target.kind
    whole = tuple(ids[i:i + target.width])
    split = best(target.cuts, logits)
    if kind == "recut":
        return whole, split
    candidates = vocab.candidates[kind]
    allowed = ~np.isin(candidates, [ids[i], *excluded])
    if not allowed.any():
        raise ValueError("No control word in account a")
    choices = candidates[allowed]
    other = int(choices[logits[choices].argmax()])
    return whole, split, (other,), best(vocab.words[kind][other], logits), whole


def branches(ids, target, variants):
    """Prefix length, suffix IDs and RoPE positions; no gap in cache indices."""
    i = target.start
    tail = tuple(ids[i + target.width:i + target.width + TRAIL])
    for word in variants:
        suffix = word + tail
        yield i, suffix, tuple(range(i + 2 - len(word), i + 2 + TRAIL))


def stacks(ids, selected):
    """Fixed virtual slot for every possible split, including at k=0."""
    if len(selected) != KS[-1]:
        raise ValueError("Expected 16 distinct candidate positions")
    order = sorted(selected)
    for k in KS:
        seq, pos = [], []
        offset = 0
        for i in range(order[0], 640):
            if i in selected:
                offset += 1
                if offset > len(order) - k:
                    seq.extend(selected[i])
                    pos.extend((i + offset - 1, i + offset))
                    continue
            seq.append(ids[i])
            pos.append(i + offset)
        yield order[0], tuple(seq), tuple(pos)
