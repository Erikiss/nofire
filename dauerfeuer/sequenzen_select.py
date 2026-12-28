"""Exploratory text selection. Keep raw text and token IDs out of the report."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
import unicodedata

import numpy as np

from . import data
from .entropie_script import _token_bytes
from .semantik import AMINO, GENCODE, _spans, not_dna
from .sequenzen_stats import ALPHABET
from .utils import log, sha256_file

KINDS = ("gencode", "aminosaeure")
AA = ALPHABET.encode()
MIN_TOKENS = 20
LIMIT = 100


@dataclass
class Window:
    file: str
    index: int
    offset: int
    ids: np.ndarray
    masks: dict[str, np.ndarray]
    letters: np.ndarray
    in_train_range: bool | None


def _documents(cfg, name):
    return data.iter_documents(cfg.dataset, name, cfg.revision, cfg.text_column, cfg.streaming)


def _excluded(cfg, manifest):
    """Exclude by zero-based file index and also recognize copies at earlier/later indices."""
    blocked = set()
    for field, n in (("eval_doc_meta", cfg.eval_docs), ("stream_val_doc_meta", cfg.stream_val_seqs)):
        records = manifest[field]
        if len(records) != n:
            raise ValueError(f"Unexpected number of records in {field}")
        for rec in records:
            key = rec["file"], rec["index"]
            if key[0] not in cfg.eval_files or key[1] < 0 or key in blocked:
                raise ValueError(f"Invalid document identity in {field}")
            blocked.add(key)
    # Read through the last held-out index first, so even earlier copies are excluded.
    hashes = set()
    for name in cfg.eval_files:
        pending = {i for f, i in blocked if f == name}
        if pending:
            with closing(_documents(cfg, name)) as records:
                for i, (text, _) in enumerate(records):
                    if i in pending:
                        hashes.add(sha256(unicodedata.normalize("NFC", text).encode()).digest())
                        pending.remove(i)
                        if not pending:
                            break
            if pending:
                raise ValueError("Held-out index exceeds the length of its Pile file")
    return blocked, hashes


# Necessary condition for both regexes, to avoid expensive searches over gigabytes.
_RUNS = bytes(1 if i in AA + b"U" else 2 if i in b"acgtu" else 0 for i in range(256))


def _candidate(raw):
    # Special tokens may disappear when rebuilding bytes in the semantic probe.
    if b"<|" in raw:
        return True
    runs = raw.translate(_RUNS)
    if b"\x01" * 10 not in runs and b"\x02" * 10 not in runs:
        return False
    # Each nonempty overlapping token accounts for at least one matched byte.
    for pattern in (GENCODE, AMINO):
        n = 0
        for match in pattern.finditer(raw):
            if pattern is GENCODE or not_dna(match):
                n += match.end() - match.start()
                if n >= MIN_TOKENS:
                    return True
    return False


def _window(ids, pieces, length):
    """Match the full document before slicing, including any match crossing a window edge."""
    parts = [pieces[i] for i in ids.tolist()]
    raw = b"".join(parts)
    starts = np.cumsum([0] + [len(p) for p in parts])
    nonempty = np.diff(starts) > 0
    masks = {"gencode": _spans(raw, starts, GENCODE) & nonempty,
             "aminosaeure": _spans(raw, starts, AMINO, not_dna) & nonempty}
    hits = masks["gencode"] | masks["aminosaeure"]
    if not hits.any():
        return None
    offset = min(max(0, int(hits.argmax()) - length // 2), len(ids) - length)
    window = slice(offset, offset + length)
    masks = {k: m[window].copy() for k, m in masks.items()}
    if all(m.sum() < MIN_TOKENS for m in masks.values()):
        return None
    # Count only bytes inside the matched spans, even for tokens that straddle a boundary.
    letters = np.zeros((length, len(AA)), dtype=np.int32)
    if masks["aminosaeure"].any():
        edges = starts[offset:offset + length + 1]
        for m in AMINO.finditer(raw):
            a, b = max(m.start(), edges[0]), min(m.end(), edges[-1])
            if a < b and not_dna(m):
                for t in range(edges.searchsorted(a, "right") - 1, edges.searchsorted(b, "left")):
                    overlap = raw[max(a, edges[t]):min(b, edges[t + 1])]
                    letters[t] += [overlap.count(c) for c in AA]
    return offset, ids[window].copy(), masks, letters


def _in_train_range(cfg, manifest, name, index):
    """The last training document may have been used only in part."""
    if name not in cfg.train_files:
        return False
    last = manifest.get("counts", {}).get("train", {}).get("last_doc")
    if not last:
        return None
    return (cfg.train_files.index(name), index) <= (cfg.train_files.index(last["file"]), last["index"])


def select(cfg, tokenizer, manifest, limit=LIMIT):
    """Take up to limit distinct documents per kind in test, then validation file order."""
    d = cfg.data
    rows = {k: [] for k in KINDS}
    blocked, seen = _excluded(d, manifest)
    scan = dict(excluded=len(blocked), copies=0, files={})
    pieces = {}
    for name in [*d.eval_files, *d.train_files]:
        info = scan["files"][name] = dict(scanned=0, tokenized=0)
        if not d.streaming:
            digest = sha256_file(data.resolve_file(d.dataset, name, d.revision))
            if "files" in manifest and digest != manifest["files"][name]["sha256"]:
                raise ValueError(f"Pile file {name} differs from the original pool source")
            info["sha256"] = digest
        log(f"Searching {name} for sequence tokens")
        with closing(_documents(d, name)) as records:
            for i, (text, _) in enumerate(records):
                info["scanned"] += 1
                if (name, i) in blocked:
                    continue
                # Pythia applies NFC before ByteLevel BPE. Final masks always use token bytes.
                raw = unicodedata.normalize("NFC", text).encode()
                if not _candidate(raw):
                    continue
                key = sha256(raw).digest()
                if key in seen:
                    scan["copies"] += 1
                    continue
                encoded = tokenizer([text], add_special_tokens=False)["input_ids"][0]
                info["tokenized"] += 1
                if len(encoded) < d.seq_len:
                    continue
                ids = data._token_array(encoded, len(tokenizer), f"{name} document {i}")
                missing = np.array([j for j in np.unique(ids).tolist() if j not in pieces])
                if missing.size:
                    pieces.update(_token_bytes(tokenizer, missing))
                values = _window(ids, pieces, d.seq_len)
                if values is None:
                    continue
                seen.add(key)
                row = Window(name, i, *values, _in_train_range(d, manifest, name, i))
                for kind in KINDS:
                    if len(rows[kind]) < limit and row.masks[kind].sum() >= MIN_TOKENS:
                        rows[kind].append(row)
                if all(len(group) == limit for group in rows.values()):
                    return rows, scan
        log(f"Scanned {info['scanned']} documents, totals: " + ", ".join(f"{k}={len(v)}" for k, v in rows.items()))
    return rows, scan
