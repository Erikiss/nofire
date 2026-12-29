"""Offline tokenizer audit. No model weights, token generation, or second window."""

from __future__ import annotations

import argparse
import base64
import codecs
from collections import Counter
from importlib.metadata import version
from itertools import accumulate
import json
from pathlib import Path

from .gegenereignis_tokens import KS, TRAIL, Vocab, WINDOW_SHA, align_targets, choose, letters, stacks, window
from .utils import sha256_file, sha256_text, write_json

# meta-llama/llama-models, models/llama3/tokenizer.py and tokenizer.model.
META = "a059b09c423d05633c039e1874581da5f855b044"
LLAMA_SHA = "82e9d31979e92ab929cd544440f129d9ecd797b69e327f80f17e1c50d5551b55"
PAT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|"
       r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
# EleutherAI/pythia, utils/20B_tokenizer.json. Compare BPE and added tokens, not JSON formatting.
ELEUTHER = "a19eecb807ec2c79a39ebf18108816e6ffffc1d5"
TABLE_SHA = "b816958f0b189db51862f0e454f94663ee350366cd7e130c32cdc3fcccf92626"
BOS = 128000
SEED = 11212


def _encode(tokenizer, vocab, raw):
    # Document prefixes start at a character boundary. Keep a truncated final
    # code point in separate byte tokens, following communities_llama.encode_window.
    text, used = codecs.utf_8_decode(raw, "strict", False)
    if hasattr(tokenizer, "encode_ordinary"):
        ids = tokenizer.encode_ordinary(text)
    else:
        ids = tokenizer.encode(text, add_special_tokens=False, split_special_tokens=True)
    ids.extend(vocab.lookup[bytes([b])][0] for b in raw[used:])
    if vocab.raw(ids) != raw:
        raise ValueError("Encoder lost bytes")
    return ids


def reencode(tokenizer, vocab, ids) -> list[int]:
    """Decode a complete window as bytes and tokenize afresh. Preserve a single initial BOS."""
    bos = getattr(tokenizer, "bos_token_id", BOS)
    prefix = [bos] if len(ids) and ids[0] == bos and not vocab.pieces[bos] else []
    if any(not vocab.pieces[i] for i in ids[len(prefix):]):
        raise ValueError("Unexpected special token in text")
    return prefix + _encode(tokenizer, vocab, vocab.raw(ids))


def _llama(path):
    import tiktoken

    if sha256_file(path) != LLAMA_SHA:
        raise ValueError("Wrong Llama 3 vocabulary")
    with path.open("rb") as f:
        ranks = {base64.b64decode(key): int(i) for key, i in (line.split() for line in f)}
    if set(ranks.values()) != set(range(BOS)):
        raise ValueError("Unexpected Llama 3 merge ranks")
    tokenizer = tiktoken.Encoding(name="llama3", pat_str=PAT, mergeable_ranks=ranks,
                                  special_tokens={"<|begin_of_text|>": BOS})
    return tokenizer, Vocab({BOS: b"", **{i: part for part, i in ranks.items()}})


def _two(vocab, part):
    return any(part[:j] in vocab.lookup and part[j:] in vocab.lookup for j in range(1, len(part)))


def _vocabulary(tokenizer, vocab, base_size):
    # A single two-piece witness suffices to rule out a unique encoding.
    # A duplicate one-piece ID also witnesses non-uniqueness.
    multi = [p for i, p in vocab.pieces.items() if i < base_size and len(p) > 1]
    no_pair = [p for p in multi if not _two(vocab, p)]
    unique = 0
    for part in no_pair:
        # Count paths only up to two, including distinct IDs with identical bytes.
        ways = [1]
        for end in range(1, len(part) + 1):
            ways.append(min(2, sum(ways[j] * len(vocab.lookup.get(part[j:end], ()))
                                   for j in range(end))))
        unique += ways[-1] == 1
    duplicates = {}
    for part, pair in vocab.lookup.items():
        if len(pair) < 2:
            continue
        if part != b" " * len(part) or len(pair) != 2:
            raise ValueError("Unexpected duplicate bytes")
        encoded = _encode(tokenizer, vocab, part)
        if len(encoded) != 1 or encoded[0] not in pair:
            raise ValueError("Duplicate lacks a canonical single ID")
        duplicates[len(part)] = dict(ids=pair, canonical=encoded[0])
    return dict(base_multibyte=len(multi), unique=unique, two_tokens=len(multi) - len(no_pair),
                single_bytes=sum(len(p) == 1 for p in vocab.pieces.values()),
                added_multibyte=sum(i >= base_size and len(p) > 1 for i, p in vocab.pieces.items()),
                duplicate_spaces=duplicates)


def _words(vocab, ids, raw, counts):
    # Independent of sampling for B. Include words without a leading space.
    end = 0
    for i in ids:
        part = vocab.pieces[i]
        start, end = end, end + len(part)
        bare = part.removeprefix(b" ")
        if not letters(bare) or end == len(raw):
            continue
        left = raw[max(0, start-4):start].decode("utf8", "surrogateescape")[-1:] if bare == part else " "
        right = raw[end:end+4].decode("utf8", "surrogateescape")[:1]
        if any(c.isalnum() or c == "_" for c in (left, right)):
            continue
        row = counts["bare" if bare == part else "space"]
        row["occurrences"] += 1
        row["twin"] += bool(vocab.twins[i])
        row["two_tokens"] += _two(vocab, part)
        row["split_inside_letters"] += any(part[j] & 0xc0 != 0x80 and part[:j] in vocab.lookup
                                           and part[j:] in vocab.lookup
                                           for j in range(1 + int(part != bare), len(part)))


def _document(report, index, tokenizer, vocab, ids, selected, candidates):
    raw = vocab.raw(ids)
    restored = reencode(tokenizer, vocab, ids)
    remaining = len(raw) - codecs.utf_8_decode(raw, "strict", False)[1]
    if remaining or restored != ids:
        first = next((j for j, (x, y) in enumerate(zip(ids, restored)) if x != y),
                     min(len(ids), len(restored)))
        report["edges"].append(dict(doc=index, incomplete_bytes=remaining,
                                    first_change=first if ids != restored else None,
                                    old_suffix=len(ids) - first, new_suffix=len(restored) - first))
    report["changed_windows"] += ids != restored
    _words(vocab, ids, raw, report["words"])
    counts = report["odd" if index % 2 else "even"]
    counts["documents"] += 1
    counts["rows"] += len(ids)
    counts["B_documents"] += bool(selected)
    for t in selected:
        counts["B_" + t.kind] += 1
        old = ids[t.start:t.start + t.width]
        for pair in t.cuts:
            if list(pair) == old or vocab.raw(pair) != vocab.raw(old):
                raise ValueError("Invalid split")
        edited = ids[:t.start] + list(t.cuts[0]) + ids[t.start + t.width:]
        if reencode(tokenizer, vocab, edited) != restored:
            raise ValueError("B round trip failed")
    # As in Reader.document, prefer internal splits when both are available.
    options = {t.start: t for t in candidates if t.start < 512 and t.width == 1}
    if len(options) < KS[-1] or len(ids) < 640:
        counts["C_too_short" if len(ids) < 640 else "C_too_few_sites"] += 1
        return
    sites = {i: options[i].cuts[0] for i in sorted(options)[-KS[-1]:]}
    for k, (start, seq, _) in zip(KS, stacks(ids, sites), strict=True):
        edited = ids[:start] + list(seq) + ids[640:]
        if len(edited) != len(ids) + k or vocab.raw(edited) != raw:
            raise ValueError("C stack changed text or has wrong length")
        reset = reencode(tokenizer, vocab, edited)
        if reset != restored or reset[:640] != ids[:640]:
            raise ValueError("C round trip failed")
        counts[f"C_reset_{k}"] += 1


def audit(models, data):
    from transformers import AutoTokenizer

    docs = window(data / "eval_docs.npy")
    path = models / "410m" / "tokenizer.json"
    source = json.loads(path.read_bytes())
    if sha256_text(json.dumps([source["model"], source["added_tokens"]], sort_keys=True)) != TABLE_SHA:
        raise ValueError("Pythia BPE differs from the 20B tokenizer")
    pt = AutoTokenizer.from_pretrained(path.parent, local_files_only=True, use_fast=True)
    pv = Vocab.from_tokenizer(pt)
    lt, lv = _llama(models / "llama.tokenizer.model")
    results = dict(documents=len(docs), seed=SEED, window0=WINDOW_SHA, meta_commit=META,
                   llama_sha256=LLAMA_SHA, eleuther_commit=ELEUTHER, pythia_sha256=sha256_file(path),
                   pythia_table_sha256=TABLE_SHA, audit_sha256=sha256_file(__file__),
                   versions={k: version(k) for k in ("tiktoken", "transformers", "tokenizers", "numpy")})
    for name, tokenizer, vocab, size in (("pythia", pt, pv, pt.vocab_size), ("llama", lt, lv, BOS)):
        results[name] = dict(vocabulary=_vocabulary(tokenizer, vocab, size), edges=[], changed_windows=0, even=Counter(),
                             odd=Counter(), words=dict(space=Counter(), bare=Counter()))
    alt = {i for d in results["pythia"]["vocabulary"]["duplicate_spaces"].values()
           for i in d["ids"] if i != d["canonical"]}
    results["pythia"]["noncanonical_duplicate_occurrences"] = sum(i in alt for row in docs for i in row)
    canonical = {d["canonical"] for d in results["pythia"]["vocabulary"]["duplicate_spaces"].values()}
    results["pythia"]["canonical_duplicate_occurrences"] = sum(i in canonical for row in docs for i in row)
    results["llama"]["alignment_losses"] = Counter()
    for index, row in enumerate(docs):
        ids = row.tolist()
        other = [BOS] + _encode(lt, lv, pv.raw(ids))
        candidates = list(pv.targets(ids))
        selected = choose(candidates, SEED + index)
        aligned = align_targets(selected, pv, ids, lv, other)
        # Distinguish width, position and missing split type in the attrition from B.
        ends = list(accumulate(len(pv.pieces[i]) for i in ids))
        boundaries = {end: j + 1 for j, end in enumerate(accumulate(len(lv.pieces[i]) for i in other))}
        kept = {(t.start, t.kind) for t in aligned}
        for t in selected:
            left = boundaries.get(ends[t.start - 1])
            right = boundaries.get(ends[t.start + t.width - 1])
            if left is None or right is None or right - left != t.width:
                reason = "different_boundaries_or_width"
            elif left < 128 or right + TRAIL > len(other):
                reason = "position"
            elif (left, t.kind) not in kept:
                reason = "no_matching_cut"
            else:
                continue
            results["llama"]["alignment_losses"][t.kind + "_" + reason] += 1
        _document(results["pythia"], index, pt, pv, ids, selected, candidates)
        _document(results["llama"], index, lt, lv, other, aligned,
                  align_targets(candidates, pv, ids, lv, other))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.out / "tokenizer.json", audit(args.models, args.data_root))
