"""Read one frozen entropy window without loading Pythia or the training stream."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
from fontTools.unicodedata import script

from . import semantik
from .collect import tercile_labels
from .config import load_config
from .data import OVERLAP_NGRAM
from .entropie_script import _token_bytes
from .entropie_stats import draws, interval, ka_analysis, native_states
from .paths import RunPaths
from .pool import EVAL_DOCS_FILE, MANIFEST_FILE
from .session import config_sha
from .utils import read_json, sha256_file

# No new forward pass: only float64 reduction order may change between machines.
CHECK_ATOL = 1e-8


@dataclass
class Window:
    raw: list[bytes]
    starts: np.ndarray
    native: dict[str, np.ndarray]
    kinds: dict[str, np.ndarray]
    letters: np.ndarray
    groups: np.ndarray
    overlap: np.ndarray
    outcomes: dict[int, dict[str, np.ndarray]]
    heads: dict[int, dict[str, np.ndarray]]
    bootstrap_seed: int
    hashes: dict[str, str]
    checks: dict

    @property
    def labels(self):
        return tercile_labels(self.native["surprisal"])[0]


def _ids(file, cfg, offset, expected, hashes):
    """Never read the held-out slice for selection, even to compute a checksum."""
    docs = np.load(file, allow_pickle=False, mmap_mode="r")
    length = cfg.data.seq_len
    if docs.shape != (cfg.data.eval_docs, cfg.data.eval_min_tokens) or docs.dtype != np.int32:
        raise ValueError("Incompatible evaluation documents")
    hashes["eval_docs_expected"] = expected
    if offset:
        hashes[EVAL_DOCS_FILE] = sha256_file(file)
        if hashes[EVAL_DOCS_FILE] != expected:
            raise ValueError("Evaluation documents disagree with manifest")
        hashes["offset0/token_ids"] = sha256(docs[:, :length].tobytes(order="C")).hexdigest()
    ids = docs[:, offset:offset + length].copy(order="C")
    if ids.shape[1] != length or (ids < 0).any():
        raise ValueError("Invalid evaluation tokens")
    hashes[f"offset{offset}/token_ids"] = sha256(ids.tobytes()).hexdigest()
    return ids


def _groups(manifest, n):
    groups = np.asarray([row["subset"] for row in manifest["eval_doc_meta"]])
    overlap = manifest["eval_train_overlap"]
    shared = [row["doc"] for row in overlap["docs"]]
    if (len(groups) != n or any(not isinstance(s, str) or not s for s in groups)
            or overlap["ngram"] != OVERLAP_NGRAM or overlap["n_docs"] != n
            or len(shared) != overlap["n_docs_with_shared_run"] or len(set(shared)) != len(shared)
            or any(type(i) is not int or not 0 <= i < n for i in shared)
            or (n == 200 and len(shared) != 15)):
        raise ValueError("Inconsistent Pile subsets or training-overlap record")
    return groups, np.isin(np.arange(n), shared)


def _switch(raw, starts):
    """Charge a change on the final byte, when the letter first becomes known.

    A window may begin or end inside a code point. Surrogate escapes consume
    one byte and, like punctuation, never change the current script.
    """
    marked = np.zeros(len(starts) - 1, bool)
    last, end = None, 0
    for char in raw.decode("utf-8", errors="surrogateescape"):
        end += len(char.encode("utf-8", errors="surrogateescape"))
        if not char.isalpha():
            continue
        current = script(char)
        if current not in ("Zyyy", "Zinh", "Zzzz"):
            if last is not None and current != last:
                marked[np.searchsorted(starts, end, side="left") - 1] = True
            last = current
    return marked


def _features(pieces, row):
    flags, _, raw, starts = semantik.token_kinds(pieces, row)
    kinds = {k: flags[k] for k in (*semantik.POST_HOC, "einzelbuchstabe", "zahl", "nicht_ascii")}
    # semantik.ABBREV spans at most six letters and two digits. Supply only
    # the available prefix to its right-boundary assertion for each token.
    kinds["abkuerzung"] = np.array([
        a < b and any(m.end() > a for m in semantik.ABBREV.finditer(raw, max(0, a - 8), b))
        for a, b in zip(starts[:-1], starts[1:])
    ], dtype=bool)
    kinds["switch"] = _switch(raw, starts)
    return kinds, raw, starts


def _native(file, shape, record):
    with np.load(file, allow_pickle=False) as saved:
        values = {name: saved[name] for name in ("h", "prior_h", "surprisal")}
        if any(x.shape != shape or x.dtype.kind != "f" for x in values.values()):
            raise ValueError("Incompatible entropy measurements")
        state, cut = native_states(values["h"], values["surprisal"], None)
        if (not np.array_equal(values["prior_h"], state["prior_h"], equal_nan=True)
                or not np.allclose(state["u"], saved["u"], atol=CHECK_ATOL, rtol=0, equal_nan=True)
                or not np.array_equal(state["high_u"], saved["high_u"])
                or not np.isclose(cut, record["u_p70"], atol=CHECK_ATOL, rtol=0)
                or state["high_u"].sum() != record["n_high"]):
            raise ValueError("Inconsistent native entropy or alignment")
    return {k: x.astype(np.float64) for k, x in values.items()}


def _compare_gap(native, gap, classes, edges, reference):
    """Reconstruct the reported estimates on all tokens before alignment or filtering."""
    obs = np.full((1, len(gap)), 1 / len(gap))
    actual = ka_analysis(native, gap, classes, edges, obs)

    def values(ka):
        s = ka["terciles"]["surprisal"]
        yield from s["edges"]
        yield from s["counts"]
        for group in ("all", "content"):
            yield from (row["value"] for row in s["groups"][group]["means"])
            for key in ("prior_h", "surprisal", "h"):
                yield ka["fits"]["with_current"][group][key]["value"]
            yield ka["surprisal_trend"][group]["remainder"]["value"]

    error = np.abs(np.array(list(values(actual))) - list(values(reference))).max()
    if not error <= CHECK_ATOL:
        raise ValueError(f"KA estimates differ from entropy summary by {error}")
    return float(error)


def _turn_off(total, count, index, mask):
    """Rebuild dense membership from entropie_measure._activity, one document at a time."""
    n, length, heads = count.shape
    if (index.ndim != 1 or index.dtype.kind not in "iu" or len(index) != total.sum()
            or (index < 0).any() or (index >= mask.shape[1]).any()):
        raise ValueError("Invalid sparse neuron indices")
    slot = mask.cumsum(axis=1) - 1
    on = np.zeros((length, heads, mask.sum(1).max()), dtype=bool)
    off = np.zeros_like(count)
    start = 0
    for doc in range(n):
        rows = np.repeat(np.arange(length * heads), total[doc].ravel())
        neurons = index[start:start + len(rows)]
        start += len(rows)
        t, h = np.divmod(rows, heads)
        dense = mask[h, neurons]
        on.fill(False)
        on[t[dense], h[dense], slot[h[dense], neurons[dense]]] = True
        if not np.array_equal(on.sum(-1), count[doc]):
            raise ValueError("Sparse neuron identities disagree with dense counts")
        off[doc, 1:] = (on[:-1] & ~on[1:]).sum(-1)
    return off


def _firing(data, mask, key, shape, sizes, effects, weights):
    if (mask.ndim != 2 or mask.shape[0] != shape[-1] or mask.dtype != np.bool_
            or not np.array_equal(mask.sum(1), sizes) or not mask.any()):
        raise ValueError(f"Invalid entropy mask for {key}")
    size = mask.sum(1)
    count, total = (data[f"{key}_{k}"] for k in ("dense_count", "count"))
    if (any(x.shape != shape or x.dtype.kind not in "iu" for x in (count, total))
            or (count < 0).any() or (count > size).any() or (count > total).any()
            or (total > mask.shape[1]).any()):
        raise ValueError(f"Invalid entropy firing counts for {key}")
    off = _turn_off(total, count, data[f"{key}_neuron"], mask)
    use = np.flatnonzero(size)
    rate = 100.0 * count[..., use] / size[use]
    mean = rate.mean(axis=1)
    standing = mean.mean(0)
    entries = rate - standing
    ref = [effects[str(i)]["mean"]["value"] for i in use]
    error = float(np.max(np.abs(standing - ref)))
    closure = float(np.max(np.abs(entries + standing - rate)))
    if not max(error, closure) <= CHECK_ATOL:
        raise ValueError(f"Dense rates disagree with entropy summary for {key}")
    check = dict(heads=use.tolist(), standing=standing.tolist(), max_abs=error, closure=closure,
                 standing_ci=[interval(x) for x in (weights @ mean).T])
    return entries, (100.0 * off[..., use] / size[use]).mean(-1), check


def _tokenizer(cfg):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(cfg.model.name, revision=cfg.model.revision, local_files_only=True)


def load_window(out: Path, data_root: Path, offset: int) -> Window:
    """Only shared metadata, primary masks and the requested window enter this stage."""
    if offset not in (0, 1024):
        raise ValueError("Use selection offset 0 or confirmation offset 1024")
    cfg = load_config(semantik.CONFIG)
    pool = semantik._pool(cfg, RunPaths.make(out, cfg.name), data_root)
    src = out / "explorativ" / "entropie"
    manifest = read_json(pool / MANIFEST_FILE)
    summary = read_json(src / "summary.json")
    digest = manifest["content_sha256"]["eval_docs"]
    expected = dict(exploratory=True, experiment=cfg.name, config_sha256=config_sha(cfg),
                    model=cfg.model.name, revision=cfg.model.revision, layer=cfg.model.layer,
                    eval_docs_sha256=digest, documents=cfg.data.eval_docs, length=cfg.data.seq_len,
                    offsets=list(cfg.data.eval_offsets), dense_threshold=cfg.eval.dense_primary,
                    position_edges=list(cfg.eval.early_pos_edges), bootstrap_seed=cfg.eval.bootstrap_seed)
    for key, value in expected.items():
        if summary[key] != value:
            raise ValueError(f"Mismatch in entropy summary: {key}")
    classes = summary["head_classes"]
    if (set(summary["seeds"]) != set(map(str, cfg.seeds))
            or sorted(classes) != sorted(["content"] * 5 + ["mixed"] * 6 + ["positional"] * 5)):
        raise ValueError("Incompatible Pythia seeds or head classes")
    hashes = {file.name: sha256_file(file) for file in (pool / MANIFEST_FILE, src / "summary.json", semantik.CONFIG)}
    ids = _ids(pool / EVAL_DOCS_FILE, cfg, offset, digest, hashes)
    groups, overlap = _groups(manifest, len(ids))
    tokenizer = _tokenizer(cfg)
    hashes["tokenizer"] = sha256(tokenizer.backend_tokenizer.to_str().encode("utf-8")).hexdigest()
    pieces = _token_bytes(tokenizer, ids)
    rows = [_features(pieces, row) for row in ids]
    kinds = {k: np.stack([r[0][k] for r in rows]) for k in rows[0][0]}

    def source(name):
        file = src / name
        hashes[name] = sha256_file(file)
        return file

    native = _native(source(f"offset{offset}/native.npz"), ids.shape, summary["windows"][str(offset)])
    weights = draws(len(ids), 2000, summary["bootstrap_seed"])
    shape = (*ids.shape, len(classes))
    heads, outcomes = {}, {}
    checks = dict(offset=offset, atol=CHECK_ATOL, overlap=int(overlap.sum()), seeds={})
    for seed in cfg.seeds:
        record = summary["seeds"][str(seed)]
        ref = record["windows"][str(offset)]
        with np.load(source(f"seed{seed}_masks.npz"), allow_pickle=False) as masks, \
                np.load(source(f"offset{offset}/seed{seed}.npz"), allow_pickle=False) as data:
            gap = data["ka_gap"].astype(np.float64)
            if gap.shape != shape:
                raise ValueError(f"Invalid KA shape for seed {seed}")
            err = _compare_gap(native, gap, classes, cfg.eval.early_pos_edges, ref["ka"])
            check = checks["seeds"][str(seed)] = dict(ka_max_abs=err)
            result = outcomes[seed] = dict(gap_alle=gap.mean(-1),
                                           gap_inhalt=gap[..., np.asarray(classes) == "content"].mean(-1))
            heads[seed] = {}
            for side in ("q", "k"):
                key = "A2_" + side
                entries, off, check[side] = _firing(data, masks[key], key, shape, record["dense_sizes"][key],
                                                    ref["effects"][key + "_dense_rate"], weights)
                heads[seed][side] = entries
                result["dicht_" + side] = entries.mean(-1)
                result["aus_" + side] = off
    return Window([r[1] for r in rows], np.stack([r[2] for r in rows]), native, kinds,
                  semantik.letter_counts(pieces, ids), groups, overlap, outcomes, heads,
                  summary["bootstrap_seed"], hashes, checks)
