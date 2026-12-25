"""Token pools: reading dataset files, packing the training stream with separators, selecting
evaluation documents and the documents of the held-out stream, recording shared passages.

The hermetic tests write small dataset files with documents of known lengths, replace the
function that resolves a dataset file to a local path, and compare every pool with a
brute-force packing and selection done here.  Token ids are unique per (file, document,
position), so a pool row shows which documents it came from; the tests of the separation of
training and measured text plant exact copies instead, and the tests of the overlap record
plant shared runs of tokens.
"""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from conftest import make_pool
from dauerfeuer import data as D
from dauerfeuer.config import ArmSpec, ConfigError, DataCfg, ExperimentCfg, ModelCfg, config_to_dict, load_config
from dauerfeuer.paths import DATA_ROOT_ENV
from dauerfeuer.pool import TokenPool
from dauerfeuer.session import data_tag
from dauerfeuer.utils import read_json, write_json

CONFIGS = Path(__file__).resolve().parent.parent / "configs"
EOS, SEP_ALT = 0, 1
SUBSETS = ["Wiki", "Code", "Law"]

# document lengths in tokens, in file order
TRAIN_A = [5, 0, 13, 7, 30, 2, 9]  # packed: 73 tokens
TRAIN_B = [11, 4, 21, 6]  # packed: 46 tokens
HELD_A = [3, 16, 9, 40, 15, 22, 5]  # 110 tokens; at least 16 tokens: documents 1, 3, 5
HELD_B = [8, 17, 2, 31, 12, 0, 26, 19, 7]  # at least 16 tokens: documents 1, 3, 6, 7
# with the default config (_cfg): evaluation documents held_a 1, 3, 5 and held_b 1; held-out stream
# held_b 3, 6, 7 (the short documents held_b 2, 4, 5 between them are skipped, held_b 8 is not read)


class FakeTokenizer:
    """Whitespace tokenizer: the word ``t<k>`` is token id ``k``.  Id 0 is the EOS token and
    id 1 the token ``<sep>``; like Hugging Face tokenizers with an UNK token it maps unknown
    token strings to an existing id (0)."""

    specials = {"<eos>": EOS, "<sep>": SEP_ALT}

    def __init__(self, vocab: int = 1_000_000_000, eos_token_id: int | None = EOS) -> None:
        self.vocab = vocab
        self.eos_token_id = eos_token_id
        self.eos_token = "<eos>"
        self.batch_sizes: list[int] = []

    def __len__(self) -> int:
        return self.vocab

    def __call__(self, texts, add_special_tokens=True):
        assert add_special_tokens is False, "documents must be tokenised without special tokens"
        assert isinstance(texts, list) and all(isinstance(t, str) for t in texts)
        self.batch_sizes.append(len(texts))
        return {"input_ids": [[int(word[1:]) for word in text.split()] for text in texts]}

    def convert_tokens_to_ids(self, token):
        return self.specials.get(token, 0)

    def convert_ids_to_tokens(self, index):
        return {v: k for k, v in self.specials.items()}.get(index, f"t{index}")


def _ids(file_no: int, doc_no: int, n: int) -> list[int]:
    start = 10_000_000 * (file_no + 1) + 1000 * doc_no
    return list(range(start, start + n))


def _records(file_no: int, lengths: list[int], no_meta=(), empty_meta=()) -> list[dict]:
    records = []
    for d, n in enumerate(lengths):
        record: dict = {"text": " ".join(f"t{i}" for i in _ids(file_no, d, n))}
        if d in empty_meta:
            record["meta"] = {}
        elif d not in no_meta:
            record["meta"] = {"pile_set_name": SUBSETS[d % 3]}
        records.append(record)
    return records


def _write(path: Path, records: list[dict], frames: int = 1) -> None:
    """Write records as .jsonl / .jsonl.zst (``frames`` zstd frames cut at arbitrary bytes) / .parquet."""
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = b"".join(json.dumps(r).encode() + b"\n" for r in records)
    if path.name.endswith(".jsonl.zst"):
        import zstandard

        cuts = [len(blob) * k // frames for k in range(frames + 1)]
        path.write_bytes(b"".join(zstandard.ZstdCompressor().compress(blob[a:b]) for a, b in zip(cuts, cuts[1:])))
    elif path.name.endswith(".jsonl"):
        path.write_bytes(blob)
    else:
        import pyarrow as pa
        import pyarrow.parquet as pq

        pq.write_table(pa.Table.from_pylist(records), path, row_group_size=3)


class Source:
    """A synthetic dataset on disk; ``docs[filename]`` are the token ids of its documents."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.docs: dict[str, list[list[int]]] = {}
        self.resolved: list[tuple] = []

    def add(self, name: str, file_no: int, lengths: list[int], frames: int = 1, **kw) -> None:
        _write(self.root / name, _records(file_no, lengths, **kw), frames=frames)
        self.docs[name] = [_ids(file_no, d, n) for d, n in enumerate(lengths)]

    def add_docs(self, name: str, docs: list[list[int]], subsets: list[str] | None = None) -> None:
        """A file whose documents are exactly the given token ids (copies can be planted); the
        subset of every document is "Wiki" unless ``subsets`` names one per document."""
        subsets = subsets or ["Wiki"] * len(docs)
        _write(self.root / name, [{"text": " ".join(f"t{i}" for i in ids), "meta": {"pile_set_name": subset}}
                                  for ids, subset in zip(docs, subsets, strict=True)])
        self.docs[name] = [list(ids) for ids in docs]

    def resolve(self, dataset: str, filename: str, revision: str | None) -> Path:
        self.resolved.append((dataset, filename, revision))
        return self.root / filename


def _no_network(*args, **kwargs):
    raise AssertionError("a hermetic test tried to open a remote file")


@pytest.fixture()
def source(tmp_path, monkeypatch):
    src = Source(tmp_path / "hub")
    src.add("train_a.jsonl.zst", 0, TRAIN_A, frames=2)
    src.add("train_b.jsonl", 1, TRAIN_B)
    src.add("held_a.jsonl", 2, HELD_A, no_meta=(3,), empty_meta=(5,))
    src.add("held_b.jsonl.zst", 3, HELD_B)
    monkeypatch.setattr(D, "resolve_file", src.resolve)
    monkeypatch.setattr(D, "open_remote", _no_network)
    monkeypatch.delenv(DATA_ROOT_ENV, raising=False)
    return src


def _cfg(model: str = "fake/tokenizer", **data_kw) -> ExperimentCfg:
    data = dict(dataset="org/synthetic", revision="rev1", train_files=["train_a.jsonl.zst", "train_b.jsonl"],
                eval_files=["held_a.jsonl", "held_b.jsonl.zst"], seq_len=8, train_tokens=8 * 13 + 5,
                stream_val_seqs=3, eval_docs=4, eval_min_tokens=16, eval_offsets=[0, 4, 8])
    data.update(data_kw)
    return ExperimentCfg(name="t", model=ModelCfg(name=model, layer=0), data=DataCfg(**data),
                         arms=[ArmSpec(name="A1")])


def _packed(docs: list[list[int]], sep: int = EOS) -> list[int]:
    """Brute-force packed stream: document tokens + [separator] per document."""
    out: list[int] = []
    for ids in docs:
        out.extend(ids)
        out.append(sep)
    return out


def _in_pool(docs: list[list[int]], train_tokens: int, seq_len: int) -> list[list[int]]:
    """The documents that a packed training pool of ``train_tokens // seq_len`` sequences reaches
    (the last one possibly cut off)."""
    limit, total = train_tokens // seq_len * seq_len, 0
    for k, ids in enumerate(docs):
        total += len(ids) + 1
        if total >= limit:
            return docs[: k + 1]
    return docs


@dataclasses.dataclass
class Selected:
    eval: list[tuple[str, int]]  # (file, index) of the evaluation documents
    stream: list[tuple[str, int]]  # (file, index) of the stream documents
    ignored: list[tuple[str, int, str]]  # (file, index, copy_of) of the documents passed over
    n_read: int = 0  # held-out documents read
    n_read_eval: int = 0  # ... of them while evaluation documents were still missing


def _select_heldout(files: list[tuple[str, list[list[int]]]], train_docs: list[list[int]], n_eval: int,
                    n_stream: int, min_tokens: int) -> Selected:
    """Brute-force selection on whole documents, written from the definition: in file order, a
    document with the tokens of a (non-empty) training-pool document or of a document selected
    before it is passed over; every other document with at least ``min_tokens`` tokens is
    selected, first as evaluation document, then for the stream; reading stops when the stream
    has ``n_stream`` documents."""
    trained = {tuple(ids) for ids in train_docs if ids}
    chosen: dict[tuple, str] = {}
    out = Selected([], [], [])
    for name, i, ids in [(name, i, ids) for name, docs in files for i, ids in enumerate(docs)]:
        if len(out.stream) == n_stream:
            break
        out.n_read += 1
        out.n_read_eval += len(out.eval) < n_eval
        origin = ("train" if tuple(ids) in trained else chosen.get(tuple(ids))) if ids else None
        if origin is not None:
            out.ignored.append((name, i, origin))
        elif len(ids) >= min_tokens:
            part = "eval_docs" if len(out.eval) < n_eval else "stream_val"
            (out.eval if part == "eval_docs" else out.stream).append((name, i))
            chosen[tuple(ids)] = part
    return out


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------- pool contents
def test_pool_matches_bruteforce_packing_and_selection(source, tmp_path):
    cfg = _cfg()
    pool_dir = tmp_path / "pool"
    pool = D.prepare_pool(cfg, FakeTokenizer(), pool_dir)

    # train: packed stream over both files, 13 sequences of 8, cut inside train_b document 2
    stream = _packed(source.docs["train_a.jsonl.zst"] + source.docs["train_b.jsonl"])
    assert len(stream) == 73 + 46
    assert pool.train.shape == (13, 8) and pool.train.dtype == np.int32
    assert np.array_equal(np.asarray(pool.train), np.array(stream[:104]).reshape(13, 8))
    # by hand: document 0 (5 tokens), EOS, the empty document 1 gives only its EOS, document 2 starts
    assert pool.train[0].tolist() == [10000000, 10000001, 10000002, 10000003, 10000004, EOS, EOS, 10002000]

    # eval_docs: the first 4 documents with >= 16 tokens in file order, first 16 tokens each
    held = [(name, i, ids) for name in ("held_a.jsonl", "held_b.jsonl.zst")
            for i, ids in enumerate(source.docs[name])]
    long = [k for k, (_, _, ids) in enumerate(held) if len(ids) >= 16][:4]
    assert pool.eval_docs.shape == (4, 16) and pool.eval_docs.dtype == np.int32
    assert np.array_equal(pool.eval_docs, np.array([held[k][2][:16] for k in long]))
    assert pool.manifest["eval_doc_meta"] == [
        {"file": "held_a.jsonl", "index": 1, "subset": "Code", "n_tokens": 16},
        {"file": "held_a.jsonl", "index": 3, "subset": "", "n_tokens": 40},  # record without "meta"
        {"file": "held_a.jsonl", "index": 5, "subset": "", "n_tokens": 22},  # "meta" without the name
        {"file": "held_b.jsonl.zst", "index": 1, "subset": "Code", "n_tokens": 17},
    ]
    assert pool.manifest["eval_subset_histogram"] == {"": 2, "Code": 2}
    assert EOS not in pool.eval_docs  # no separator, no BOS

    # stream_val: the next 3 documents with >= 16 tokens after the last evaluation document, the first
    # 8 tokens of each, one sequence per document; the short documents between them are skipped
    after = [(k, len(held[k][2])) for k in range(long[-1] + 1, len(held))]
    assert after == [(9, 2), (10, 31), (11, 12), (12, 0), (13, 26), (14, 19), (15, 7)]  # held_b 2 ... 8
    stream_docs = [k for k, n in after if n >= 16][:3]
    assert pool.stream_val.shape == (3, 8) and pool.stream_val.dtype == np.int32
    assert np.array_equal(pool.stream_val, np.array([held[k][2][:8] for k in stream_docs]))
    assert pool.stream_val[0].tolist() == list(range(40003000, 40003008))  # held_b document 3 from its start
    assert EOS not in pool.stream_val  # no separator, no BOS
    assert pool.manifest["stream_val_doc_meta"] == [
        {"file": "held_b.jsonl.zst", "index": 3, "subset": "Wiki", "n_tokens": 31},
        {"file": "held_b.jsonl.zst", "index": 6, "subset": "Wiki", "n_tokens": 26},
        {"file": "held_b.jsonl.zst", "index": 7, "subset": "Code", "n_tokens": 19},
    ]
    assert [(m["file"], m["index"]) for m in pool.manifest["stream_val_doc_meta"]] == [held[k][:2] for k in stream_docs]
    assert pool.manifest["stream_val_subset_histogram"] == {"Code": 1, "Wiki": 2}

    # counts of documents and tokens consumed per part
    counts = pool.manifest["counts"]
    assert counts["train"] == {"docs": 10, "tokens": 104, "seqs": 13, "seqs_requested": 13, "short": False,
                               "first_doc": {"file": "train_a.jsonl.zst", "index": 0},
                               "last_doc": {"file": "train_b.jsonl", "index": 2}}
    assert counts["eval_docs"] == {"docs": 4, "tokens": 64, "docs_scanned": 9, "tokens_scanned": 110 + 8 + 17}
    # read after the last evaluation document: held_b 2 ... 7 (reading stops at the last stream document)
    assert counts["stream_val"] == {"docs": 3, "tokens": 24, "seqs": 3, "seqs_requested": 3, "short": False,
                                    "docs_scanned": 6, "tokens_scanned": 2 + 31 + 12 + 0 + 26 + 19,
                                    "first_doc": {"file": "held_b.jsonl.zst", "index": 3},
                                    "last_doc": {"file": "held_b.jsonl.zst", "index": 7}}
    # no document occurs twice: nothing is passed over. 10 training documents, one of them empty;
    # 9 held-out documents scanned for the evaluation documents and 6 for the stream
    separation = pool.manifest["text_separation"]
    assert separation["ignored"] == [] and "identical" in separation["rule"]
    assert (separation["train_token_sequences"], separation["heldout_docs_checked"]) == (9, 15)
    # the same, from the brute-force selection on whole documents
    files = [(name, source.docs[name]) for name in ("held_a.jsonl", "held_b.jsonl.zst")]
    train_docs = _in_pool(source.docs["train_a.jsonl.zst"] + source.docs["train_b.jsonl"], 8 * 13 + 5, 8)
    want = _select_heldout(files, train_docs, 4, 3, 16)
    assert want.eval == [held[k][:2] for k in long] and want.stream == [held[k][:2] for k in stream_docs]
    assert (want.ignored, want.n_read, want.n_read_eval) == ([], 15, 9)


def test_heldout_stream_and_evaluation_documents_are_disjoint(source, tmp_path):
    pool = D.prepare_pool(_cfg(), FakeTokenizer(), tmp_path / "pool")
    eval_tokens = set()  # every token of every evaluation document, not only the stored prefix
    for m in pool.manifest["eval_doc_meta"]:
        eval_tokens.update(source.docs[m["file"]][m["index"]])
    stream_tokens = set(pool.stream_val.ravel().tolist())
    train_tokens = set(np.asarray(pool.train).ravel().tolist()) - {EOS}
    assert not stream_tokens & eval_tokens
    assert not train_tokens & (eval_tokens | stream_tokens)
    # the stream holds nothing from documents at or before the last evaluation document ...
    assert min(stream_tokens) >= 40002000
    # ... every sequence is the start of another document after it (tokens 0 ... 7 of the document) ...
    for row in pool.stream_val.tolist():
        assert row == list(range(row[0], row[0] + 8)) and row[0] % 1000 == 0
    assert len({row[0] // 1000 for row in pool.stream_val.tolist()}) == 3
    # ... and these documents are the long ones (held_b 2, 4 and 5 have fewer than 16 tokens)
    assert {t // 1000 for t in stream_tokens} == {40003, 40006, 40007}
    assert set(pool.eval_docs.ravel().tolist()) <= eval_tokens


def _run(start: int, n: int) -> list[int]:
    return list(range(start, start + n))


# training documents; packed, T[0] .. T[3] are 21 + 4 + 1 + 19 = 45 tokens and T[4] another 18
COPY_TRAIN = [_run(1000, 20), _run(2000, 3), [], _run(3000, 18), _run(4000, 17)]
COPY_HELD = [
    COPY_TRAIN[0],  # 0: 20 tokens, copy of a training document
    _run(5000, 16),  # 1
    COPY_TRAIN[4],  # 2: 17 tokens, copy of the training document the small pool does not reach
    _run(5000, 16),  # 3: copy of held-out document 1
    _run(6000, 19),  # 4
    [],  # 5: empty like COPY_TRAIN[2]: no copy (documents without tokens are exempt), and short
    COPY_TRAIN[1],  # 6: 3 tokens, copy of a training document
    _run(7000, 5),  # 7
    _run(6000, 19),  # 8: copy of held-out document 4
    _run(8000, 9),  # 9
    _run(7000, 5),  # 10: copy of held-out document 7, which is no evaluation document
    COPY_TRAIN[3][:-1] + [9],  # 11: 18 tokens, differs from a training document in its last token
    _run(9000, 12),  # 12
    COPY_TRAIN[3],  # 13: copy of the training document in which the small pool ends
    _run(9500, 7),  # 14
]
# a second held-out file, read after COPY_HELD: documents for the held-out stream (16 tokens or more)
# between short documents and copies
COPY_TAIL = [
    _run(10000, 16),  # 0
    _run(10000, 16),  # 1: copy of tail document 0, a stream document
    _run(11000, 10),  # 2: short
    COPY_HELD[11],  # 3: copy of held-out document 11 (a stream document with the pool of 40 tokens, an
    #                    evaluation document with the pool of 56 tokens)
    _run(12000, 30),  # 4
    COPY_TRAIN[0],  # 5: 20 tokens, copy of a training document
    _run(13000, 16),  # 6
    _run(14000, 17),  # 7
    _run(15000, 20),  # 8: not read, the stream is full before it
]
COPY_FILES = {"held": "copies_held.jsonl.zst", "tail": "copies_tail.jsonl"}
COPY_DOCS = {"held": COPY_HELD, "tail": COPY_TAIL}


@pytest.mark.parametrize("train_tokens, eval_index, stream_docs, ignored", [
    # pool of 40 tokens: T[0], T[1], T[2] and the first 14 tokens of T[3]; held-out document 11 is the
    # first stream document, so its copy in the tail is a copy of a stream document
    (40, [1, 2, 4], [("held", 11), ("tail", 0), ("tail", 4), ("tail", 6)],
     [("held", 0, "train"), ("held", 3, "eval_docs"), ("held", 6, "train"), ("held", 8, "eval_docs"),
      ("held", 13, "train"), ("tail", 1, "stream_val"), ("tail", 3, "stream_val"), ("tail", 5, "train")]),
    # pool of 56 tokens: T[4] is in it too, so held-out document 2 is no evaluation document and the
    # third one is found only at document 11; its copy in the tail is a copy of an evaluation document
    (56, [1, 4, 11], [("tail", 0), ("tail", 4), ("tail", 6), ("tail", 7)],
     [("held", 0, "train"), ("held", 2, "train"), ("held", 3, "eval_docs"), ("held", 6, "train"),
      ("held", 8, "eval_docs"), ("held", 13, "train"), ("tail", 1, "stream_val"), ("tail", 3, "eval_docs"),
      ("tail", 5, "train")]),
])
def test_copies_of_training_and_evaluation_documents_are_not_measured(source, tmp_path, train_tokens,
                                                                      eval_index, stream_docs, ignored):
    """Planted exact copies.  Expected by hand: a held-out document with the tokens of a
    document of the training pool, or of an evaluation or stream document before it, is used
    nowhere; everything else is selected as if those documents were not in the files."""
    source.add_docs("copies_train.jsonl", COPY_TRAIN)
    source.add_docs(COPY_FILES["held"], COPY_HELD)
    source.add_docs(COPY_FILES["tail"], COPY_TAIL)
    cfg = _cfg(train_files=["copies_train.jsonl"], eval_files=[COPY_FILES["held"], COPY_FILES["tail"]],
               train_tokens=train_tokens, eval_docs=3, stream_val_seqs=4)
    pool = D.prepare_pool(cfg, FakeTokenizer(), tmp_path / "pool")
    m = pool.manifest

    assert np.asarray(pool.train).ravel().tolist() == _packed(COPY_TRAIN)[:train_tokens]
    in_pool = 4 if train_tokens == 40 else 5
    assert m["counts"]["train"]["docs"] == in_pool and _in_pool(COPY_TRAIN, train_tokens, 8) == COPY_TRAIN[:in_pool]
    assert pool.eval_docs.tolist() == [COPY_HELD[i][:16] for i in eval_index]
    assert [e["index"] for e in m["eval_doc_meta"]] == eval_index
    # the stream: the first 8 tokens of each stream document, one sequence per document
    assert pool.stream_val.tolist() == [COPY_DOCS[f][i][:8] for f, i in stream_docs]
    assert [(e["file"], e["index"]) for e in m["stream_val_doc_meta"]] == [(COPY_FILES[f], i) for f, i in stream_docs]
    # the brute-force selection on whole documents gives the lists written down by hand
    want = _select_heldout([(COPY_FILES[k], COPY_DOCS[k]) for k in ("held", "tail")], COPY_TRAIN[:in_pool], 3, 4, 16)
    assert want.eval == [(COPY_FILES["held"], i) for i in eval_index]
    assert want.stream == [(COPY_FILES[f], i) for f, i in stream_docs]
    assert want.ignored == [(COPY_FILES[f], i, origin) for f, i, origin in ignored]

    separation = m["text_separation"]
    assert separation["ignored"] == [
        {"file": COPY_FILES[f], "index": i, "n_tokens": len(COPY_DOCS[f][i]), "copy_of": origin}
        for f, i, origin in ignored]
    assert separation["train_token_sequences"] == in_pool - 1  # the empty document is not compared
    last = stream_docs[-1][1]  # in the tail file in both cases; reading stops there
    assert separation["heldout_docs_checked"] == len(COPY_HELD) + last + 1 == want.n_read
    # the documents scanned for the evaluation documents include the ones passed over
    assert m["counts"]["eval_docs"] == {
        "docs": 3, "tokens": 48, "docs_scanned": eval_index[-1] + 1,
        "tokens_scanned": sum(len(ids) for ids in COPY_HELD[: eval_index[-1] + 1])}
    # ... and so do the ones scanned for the stream: everything read after the last evaluation document
    after = COPY_HELD[eval_index[-1] + 1:] + COPY_TAIL[: last + 1]
    first = stream_docs[0]
    assert m["counts"]["stream_val"] == {
        "docs": 4, "tokens": 32, "seqs": 4, "seqs_requested": 4, "short": False,
        "docs_scanned": len(after), "tokens_scanned": sum(len(ids) for ids in after),
        "first_doc": {"file": COPY_FILES[first[0]], "index": first[1]},
        "last_doc": {"file": COPY_FILES["tail"], "index": last}}

    # the guarantee itself, checked on whole documents without the manifest
    trained = {tuple(ids) for ids in COPY_TRAIN[:in_pool] if ids}
    measured = [tuple(COPY_HELD[i]) for i in eval_index] + [tuple(COPY_DOCS[f][i]) for f, i in stream_docs]
    assert not trained & set(measured)
    assert len(set(measured)) == len(measured) == 7  # no text is measured twice


def test_copies_do_not_count_as_evaluation_documents(source, tmp_path):
    """With the copies passed over, the planted file has only 4 documents of at least 16 tokens."""
    source.add_docs("copies_train.jsonl", COPY_TRAIN)
    source.add_docs(COPY_FILES["held"], COPY_HELD)
    source.add_docs(COPY_FILES["tail"], COPY_TAIL)
    kw = dict(train_files=["copies_train.jsonl"], train_tokens=40, stream_val_seqs=1)
    with pytest.raises(D.DataError, match=r"only 4 of 5 documents .*15 documents scanned, 5 of them passed over"):
        D.prepare_pool(_cfg(eval_docs=5, eval_files=[COPY_FILES["held"]], **kw), FakeTokenizer(), tmp_path / "pool5")
    # nor as stream documents: after the 4th evaluation document (11) come a short document, a copy of
    # a training document and another short document
    with pytest.raises(D.DataError, match=r"stream_val: the source is exhausted with only 0 of 1 documents with at "
                                          r"least 16 tokens among the 3 documents read after the last evaluation "
                                          r"document \(1 of them passed over as copies"):
        D.prepare_pool(_cfg(eval_docs=4, eval_files=[COPY_FILES["held"]], **kw), FakeTokenizer(), tmp_path / "pool4")
    pool = D.prepare_pool(_cfg(eval_docs=4, eval_files=list(COPY_FILES.values()), **kw), FakeTokenizer(),
                          tmp_path / "pool4tail")
    assert [e["index"] for e in pool.manifest["eval_doc_meta"]] == [1, 2, 4, 11]
    # the stream starts after them, with the next document of at least 16 tokens that is no copy
    assert pool.stream_val.tolist() == [COPY_TAIL[0][:8]]
    assert pool.manifest["stream_val_doc_meta"] == [
        {"file": COPY_FILES["tail"], "index": 0, "subset": "Wiki", "n_tokens": 16}]


SELECT_TRAIN = [_run(1000, 20), _run(2000, 18)]
SELECT_HELD = [  # with 2 evaluation documents of at least 16 tokens and a stream of 3 sequences of 8
    _run(5000, 16),  # 0: evaluation document
    _run(5100, 3),  # 1: short
    _run(5200, 20),  # 2: evaluation document, the last one
    _run(5300, 17),  # 3: stream
    _run(5400, 15),  # 4: one token short: skipped
    SELECT_TRAIN[0],  # 5: copy of a training document
    _run(5000, 16),  # 6: copy of evaluation document 0
    _run(5300, 17),  # 7: copy of stream document 3
    [],  # 8: no tokens (exempt from the copy check, and short)
    _run(5900, 40),  # 9: stream
    _run(6000, 16),  # 10: stream, the last one
    _run(6100, 30),  # 11: not read
]


def test_stream_val_is_the_next_qualifying_documents_after_the_evaluation_documents(source, tmp_path):
    """The definition, by hand: the stream documents are the next documents with at least
    ``eval_min_tokens`` tokens after the last evaluation document; short documents between them
    are skipped; copies of a training, an evaluation or an earlier stream document are skipped
    and listed with their origin."""
    source.add_docs("select_train.jsonl", SELECT_TRAIN)
    source.add_docs("select_held.jsonl", SELECT_HELD, subsets=["Wiki", "Code", "Law"] * 4)
    cfg = _cfg(train_files=["select_train.jsonl"], eval_files=["select_held.jsonl"], train_tokens=8 * 4,
               eval_docs=2, stream_val_seqs=3)
    pool = D.prepare_pool(cfg, FakeTokenizer(), tmp_path / "pool")
    m = pool.manifest
    assert m["counts"]["train"]["docs"] == 2  # both training documents are (partly) in the pool
    assert [e["index"] for e in m["eval_doc_meta"]] == [0, 2]
    assert pool.stream_val.tolist() == [SELECT_HELD[3][:8], SELECT_HELD[9][:8], SELECT_HELD[10][:8]]
    assert m["stream_val_doc_meta"] == [
        {"file": "select_held.jsonl", "index": 3, "subset": "Wiki", "n_tokens": 17},
        {"file": "select_held.jsonl", "index": 9, "subset": "Wiki", "n_tokens": 40},
        {"file": "select_held.jsonl", "index": 10, "subset": "Code", "n_tokens": 16}]
    assert m["stream_val_subset_histogram"] == {"Code": 1, "Wiki": 2}
    assert m["text_separation"]["ignored"] == [
        {"file": "select_held.jsonl", "index": 5, "n_tokens": 20, "copy_of": "train"},
        {"file": "select_held.jsonl", "index": 6, "n_tokens": 16, "copy_of": "eval_docs"},
        {"file": "select_held.jsonl", "index": 7, "n_tokens": 17, "copy_of": "stream_val"}]
    assert "copy_of: stream_val" in m["text_separation"]["rule"]
    assert m["text_separation"]["heldout_docs_checked"] == 11  # document 11 is not read
    assert m["counts"]["stream_val"] == {
        "docs": 3, "tokens": 24, "seqs": 3, "seqs_requested": 3, "short": False, "docs_scanned": 8,
        "tokens_scanned": 17 + 15 + 20 + 16 + 17 + 0 + 40 + 16,
        "first_doc": {"file": "select_held.jsonl", "index": 3},
        "last_doc": {"file": "select_held.jsonl", "index": 10}}
    want = _select_heldout([("select_held.jsonl", SELECT_HELD)], SELECT_TRAIN, 2, 3, 16)
    assert want.eval == [("select_held.jsonl", i) for i in (0, 2)]
    assert want.stream == [("select_held.jsonl", i) for i in (3, 9, 10)]
    assert want.ignored == [(e["file"], e["index"], e["copy_of"]) for e in m["text_separation"]["ignored"]]
    assert (want.n_read, want.n_read_eval) == (11, 3)


PREFIX_HELD = [  # with 2 evaluation documents of at least 16 tokens and a stream of 3 sequences of 8
    _run(5000, 20),  # 0: evaluation document
    _run(5000, 16) + [9],  # 1: its stored part (16 tokens) is that of document 0, then it differs: evaluation
    _run(6000, 30),  # 2: stream
    _run(6000, 8) + _run(6500, 10),  # 3: its stored part (8 tokens) is that of document 2, then it differs: stream
    _run(6000, 30),  # 4: copy of stream document 2
    _run(5000, 20),  # 5: copy of evaluation document 0
    _run(6000, 20),  # 6: the first 20 of the 30 tokens of document 2: stream, the last one
    _run(7000, 16),  # 7: not read
]


def test_documents_that_only_begin_like_a_selected_document_are_no_copies(source, tmp_path):
    """A copy has the whole token sequence of the earlier document (``_token_key``), not only its
    stored part: a document that begins like an evaluation or stream document selected before it
    and differs or ends later is selected, so two stored rows can be equal; exact copies are
    passed over."""
    source.add_docs("prefix_train.jsonl", SELECT_TRAIN)
    source.add_docs("prefix_held.jsonl", PREFIX_HELD)
    cfg = _cfg(train_files=["prefix_train.jsonl"], eval_files=["prefix_held.jsonl"], train_tokens=8 * 4,
               eval_docs=2, stream_val_seqs=3)
    pool = D.prepare_pool(cfg, FakeTokenizer(), tmp_path / "pool")
    m = pool.manifest
    assert [e["index"] for e in m["eval_doc_meta"]] == [0, 1]
    assert [e["index"] for e in m["stream_val_doc_meta"]] == [2, 3, 6]
    assert pool.eval_docs.tolist() == [_run(5000, 16)] * 2  # equal rows of two documents
    assert pool.stream_val.tolist() == [_run(6000, 8)] * 3
    ignored = [(e["index"], e["copy_of"]) for e in m["text_separation"]["ignored"]]
    assert ignored == [(4, "stream_val"), (5, "eval_docs")]
    assert (m["counts"]["stream_val"]["docs_scanned"], m["text_separation"]["heldout_docs_checked"]) == (5, 7)
    want = _select_heldout([("prefix_held.jsonl", PREFIX_HELD)], SELECT_TRAIN, 2, 3, 16)
    assert want.eval == [("prefix_held.jsonl", i) for i in (0, 1)]
    assert want.stream == [("prefix_held.jsonl", i) for i in (2, 3, 6)]
    assert want.ignored == [("prefix_held.jsonl", 4, "stream_val"), ("prefix_held.jsonl", 5, "eval_docs")]


@pytest.mark.parametrize("seed", range(4))
def test_random_heldout_files_give_the_bruteforce_selection(source, tmp_path, seed):
    """Random held-out files (three files, documents of 0 to 39 tokens, planted copies of
    training and of earlier held-out documents) against the brute-force selection."""
    rng = np.random.default_rng(seed)
    train = [_run(1_000_000 + 1000 * d, int(n)) for d, n in enumerate(rng.integers(0, 40, size=10))]
    source.add_docs("rand_train.jsonl", train)
    files, earlier = [], []
    for f in range(3):
        docs = []
        for d in range(25):
            u = rng.random()
            if u < 0.15:
                ids = list(train[rng.integers(len(train))])  # copy of a training document, in the pool or not
            elif u < 0.35 and earlier:
                ids = list(earlier[rng.integers(len(earlier))])  # copy of an earlier held-out document
            else:
                ids = _run(2_000_000 + 100_000 * f + 1000 * d, int(rng.integers(0, 40)))
            docs.append(ids)
            earlier.append(ids)
        source.add_docs(f"rand_{f}.jsonl", docs)
        files.append((f"rand_{f}.jsonl", docs))
    train_tokens = 8 * int(rng.integers(5, 25))
    in_pool = _in_pool(train, train_tokens, 8)
    n_stream = len(_select_heldout(files, in_pool, 4, 10**9, 16).stream) - int(rng.integers(0, 2))
    assert n_stream >= 3  # all stream documents the files hold, or all but the last
    want = _select_heldout(files, in_pool, 4, n_stream, 16)
    cfg = _cfg(train_files=["rand_train.jsonl"], eval_files=[name for name, _ in files], train_tokens=train_tokens,
               eval_docs=4, stream_val_seqs=n_stream)
    pool = D.prepare_pool(cfg, FakeTokenizer(), tmp_path / "pool")
    m, docs = pool.manifest, dict(files)
    assert m["counts"]["train"]["docs"] == len(in_pool)
    assert [(e["file"], e["index"]) for e in m["eval_doc_meta"]] == want.eval
    assert pool.eval_docs.tolist() == [docs[f][i][:16] for f, i in want.eval]
    assert [(e["file"], e["index"]) for e in m["stream_val_doc_meta"]] == want.stream
    assert pool.stream_val.tolist() == [docs[f][i][:8] for f, i in want.stream]
    assert [(e["file"], e["index"], e["copy_of"]) for e in m["text_separation"]["ignored"]] == want.ignored
    assert m["text_separation"]["heldout_docs_checked"] == want.n_read
    counts = m["counts"]["stream_val"]
    assert (counts["docs"], counts["short"]) == (n_stream, False)
    assert counts["docs_scanned"] == want.n_read - want.n_read_eval
    assert m["counts"]["eval_docs"]["docs_scanned"] == want.n_read_eval


def test_manifest_and_files_on_disk(source, tmp_path):
    cfg = _cfg()
    pool_dir = tmp_path / "pool"
    tokenizer = FakeTokenizer()
    pool = D.prepare_pool(cfg, tokenizer, pool_dir)
    m = pool.manifest
    assert m == read_json(pool_dir / "manifest.json")
    assert (m["dataset"], m["revision"], m["streaming"]) == ("org/synthetic", "rev1", False)
    assert m["train_files"] == cfg.data.train_files and m["eval_files"] == cfg.data.eval_files
    assert (m["tokenizer"], m["vocab_size"]) == ("fake/tokenizer", len(tokenizer))
    assert (m["separator_id"], m["separator_token"]) == (EOS, "<eos>")
    assert m["files"] == {
        name: {"sha256": _sha256(source.root / name), "size_bytes": (source.root / name).stat().st_size}
        for name in cfg.data.train_files + cfg.data.eval_files}
    payload = {"data": dataclasses.asdict(cfg.data), "tokenizer": "fake/tokenizer", "format": 2}
    assert m["fingerprint"] == hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    assert m["format_version"] == D.POOL_FORMAT_VERSION == 2
    assert {"git", "python", "torch", "time_utc"} <= set(m["provenance"])
    sizes = (m["seq_len"], m["n_train_seqs"], m["n_stream_val_seqs"], m["n_eval_docs"], m["eval_len"])
    assert sizes == (8, 13, 3, 4, 16)
    assert set(m) == {"format_version", "dataset", "revision", "train_files", "eval_files", "streaming", "files",
                      "tokenizer", "vocab_size", "separator_id", "separator_token", "counts", "eval_doc_meta",
                      "eval_subset_histogram", "stream_val_doc_meta", "stream_val_subset_histogram",
                      "text_separation", "eval_train_overlap", "fingerprint", "provenance", "seq_len",
                      "n_train_seqs", "n_stream_val_seqs", "n_eval_docs", "eval_len", "content_sha256"}
    assert set(m["text_separation"]) == {"rule", "train_token_sequences", "heldout_docs_checked", "ignored"}
    assert set(m["counts"]["stream_val"]) == {"docs", "tokens", "seqs", "seqs_requested", "short", "docs_scanned",
                                              "tokens_scanned", "first_doc", "last_doc"}
    # 16-token evaluation documents hold no run of 50 tokens
    assert m["eval_train_overlap"] == {"ngram": 50, "n_docs": 4, "n_docs_with_shared_run": 0, "docs": []}
    # nothing but the pool is left behind, and the returned pool reads the stored training file
    assert sorted(p.name for p in pool_dir.iterdir()) == ["eval_docs.npy", "manifest.json", "stream_val.npy",
                                                          "train.int32.bin"]
    assert (pool_dir / "train.int32.bin").stat().st_size == 13 * 8 * 4
    assert isinstance(pool.train, np.memmap) and Path(pool.train.filename) == pool_dir / "train.int32.bin"
    assert m["content_sha256"]["train"] == _sha256(pool_dir / "train.int32.bin")
    again = TokenPool.load(pool_dir)
    assert np.array_equal(again.train, pool.train) and np.array_equal(again.eval_docs, pool.eval_docs)
    assert pool.eval_windows(8).tolist() == pool.eval_docs[:, 8:16].tolist()


def test_reading_stops_as_soon_as_the_training_pool_is_full(source, tmp_path):
    cfg = _cfg(train_tokens=8 * 5)
    pool = D.prepare_pool(cfg, FakeTokenizer(), tmp_path / "pool")
    stream = _packed(source.docs["train_a.jsonl.zst"])
    assert np.array_equal(np.asarray(pool.train), np.array(stream[:40]).reshape(5, 8))
    assert pool.manifest["counts"]["train"]["docs"] == 5  # 6 + 1 + 14 + 8 = 29 < 40 <= 29 + 31
    assert pool.manifest["counts"]["train"]["last_doc"] == {"file": "train_a.jsonl.zst", "index": 4}
    assert all(filename != "train_b.jsonl" for _, filename, _ in source.resolved)
    assert "train_b.jsonl" not in pool.manifest["files"] and "train_a.jsonl.zst" in pool.manifest["files"]


def test_documents_are_tokenised_in_batches_and_keep_their_file_index(source, tmp_path, monkeypatch, capsys):
    """More documents than one tokenizer batch: order and indices survive the batch borders,
    and no batch is requested beyond the one in which a part became full."""
    monkeypatch.setattr(D, "LOG_EVERY_TOKENS", 500)
    source.add("many_train.jsonl", 4, [3] * 700)
    held_lengths = [2] * 300 + [16] + [2] * 2 + [20] + [1] * 200 + [16, 17] + [1] * 10 + [18, 19] + [1] * 300
    source.add("many_held.jsonl.zst", 5, held_lengths, frames=3)
    cfg = _cfg(train_files=["many_train.jsonl"], eval_files=["many_held.jsonl.zst"], train_tokens=8 * 250,
               eval_docs=2, stream_val_seqs=4)
    tokenizer = FakeTokenizer()
    pool = D.prepare_pool(cfg, tokenizer, tmp_path / "pool")
    train_stream = _packed(source.docs["many_train.jsonl"])
    assert np.array_equal(np.asarray(pool.train), np.array(train_stream[:2000]).reshape(250, 8))
    assert pool.manifest["counts"]["train"]["docs"] == 500  # 4 tokens per document
    assert [m["index"] for m in pool.manifest["eval_doc_meta"]] == [300, 303]
    held = source.docs["many_held.jsonl.zst"]
    assert [m["index"] for m in pool.manifest["stream_val_doc_meta"]] == [504, 505, 516, 517]
    assert pool.stream_val.tolist() == [held[i][:8] for i in (504, 505, 516, 517)]
    assert pool.manifest["counts"]["stream_val"]["docs"] == 4
    assert pool.manifest["counts"]["stream_val"]["docs_scanned"] == 517 - 303
    assert pool.manifest["counts"]["eval_docs"]["docs_scanned"] == 304
    # train: 500 documents = 2 batches of 256; held-out: the last stream document (517) is in the third
    # batch (512 ... 767), the fourth is not requested
    assert tokenizer.batch_sizes == [256] * 5
    progress = [line for line in capsys.readouterr().out.splitlines() if "train:" in line and "M tokens" in line]
    assert len(progress) == 4  # at 500, 1000, 1500 and 2000 tokens


# ---------------------------------------------------------------------------- separator
def test_configured_separator_token_is_used(source, tmp_path):
    cfg = _cfg(separator_token="<sep>")
    pool = D.prepare_pool(cfg, FakeTokenizer(eos_token_id=None), tmp_path / "pool")  # EOS is not needed
    stream = _packed(source.docs["train_a.jsonl.zst"] + source.docs["train_b.jsonl"], sep=SEP_ALT)
    assert np.array_equal(np.asarray(pool.train), np.array(stream[:104]).reshape(13, 8))
    assert EOS not in pool.train and EOS not in pool.stream_val
    assert SEP_ALT not in pool.stream_val  # the held-out stream is not packed: no separator at all
    assert (pool.manifest["separator_id"], pool.manifest["separator_token"]) == (SEP_ALT, "<sep>")


def test_separator_must_be_one_existing_token(source, tmp_path):
    assert D.separator(_cfg().data, FakeTokenizer()) == (EOS, "<eos>")
    assert D.separator(_cfg(separator_token="<sep>").data, FakeTokenizer()) == (SEP_ALT, "<sep>")
    # the fake maps unknown strings to id 0, exactly like a tokenizer with an UNK token
    with pytest.raises(ConfigError, match="not a single token"):
        D.separator(_cfg(separator_token="<nope>").data, FakeTokenizer())
    with pytest.raises(ConfigError, match="not a single token"):
        D.prepare_pool(_cfg(separator_token="t5 t6"), FakeTokenizer(), tmp_path / "pool")
    with pytest.raises(ConfigError, match="no EOS token"):
        D.separator(_cfg().data, FakeTokenizer(eos_token_id=None))

    class NoUnk(FakeTokenizer):  # tokenizers without an UNK token answer None
        def convert_tokens_to_ids(self, token):
            return self.specials.get(token)

    with pytest.raises(ConfigError, match="not a single token"):
        D.separator(_cfg(separator_token="<nope>").data, NoUnk())
    assert not (tmp_path / "pool" / "manifest.json").exists()


# ---------------------------------------------------------------------------- exhausted sources
def test_training_source_exhausted(source, tmp_path):
    with pytest.raises(D.DataError, match="train: the source is exhausted after 11 documents / 119 tokens"):
        D.prepare_pool(_cfg(train_tokens=8 * 20), FakeTokenizer(), tmp_path / "a")
    assert not TokenPool.exists(tmp_path / "a") and list((tmp_path / "a").iterdir()) == []

    pool = D.prepare_pool(_cfg(train_tokens=8 * 20, allow_short=True), FakeTokenizer(), tmp_path / "b")
    stream = _packed(source.docs["train_a.jsonl.zst"] + source.docs["train_b.jsonl"])
    assert pool.train.shape == (14, 8)  # 119 tokens -> 14 complete sequences, 7 tokens dropped
    assert np.array_equal(np.asarray(pool.train), np.array(stream[:112]).reshape(14, 8))
    assert pool.manifest["counts"]["train"] == {"docs": 11, "tokens": 119, "seqs": 14, "seqs_requested": 20,
                                                "short": True,
                                                "first_doc": {"file": "train_a.jsonl.zst", "index": 0},
                                                "last_doc": {"file": "train_b.jsonl", "index": 3}}
    assert pool.manifest["n_train_seqs"] == 14

    source.add("tiny.jsonl", 6, [2, 3])  # 7 packed tokens: not even one sequence
    with pytest.raises(D.DataError, match="less than one sequence"):
        D.prepare_pool(_cfg(train_files=["tiny.jsonl"], train_tokens=8, allow_short=True), FakeTokenizer(),
                       tmp_path / "c")


def test_heldout_source_exhausted(source, tmp_path):
    # held-out stream: of the 7 documents after the last evaluation document (held_b 2 ... 8) only
    # held_b 3, 6 and 7 have 16 tokens or more
    with pytest.raises(D.DataError, match=r"stream_val: the source is exhausted with only 3 of 4 documents with at "
                                          r"least 16 tokens among the 7 documents read after the last evaluation "
                                          r"document \(0 of them passed over as copies; use more files"):
        D.prepare_pool(_cfg(stream_val_seqs=4), FakeTokenizer(), tmp_path / "a")
    pool = D.prepare_pool(_cfg(stream_val_seqs=4, allow_short=True), FakeTokenizer(), tmp_path / "b")
    held_b = source.docs["held_b.jsonl.zst"]
    assert pool.stream_val.tolist() == [held_b[i][:8] for i in (3, 6, 7)]
    assert pool.manifest["counts"]["stream_val"] == {
        "docs": 3, "tokens": 24, "seqs": 3, "seqs_requested": 4, "short": True, "docs_scanned": 7,
        "tokens_scanned": 2 + 31 + 12 + 0 + 26 + 19 + 7,
        "first_doc": {"file": "held_b.jsonl.zst", "index": 3}, "last_doc": {"file": "held_b.jsonl.zst", "index": 7}}
    assert pool.manifest["n_stream_val_seqs"] == 3
    assert D.load_pool(_cfg(stream_val_seqs=4, allow_short=True), tmp_path / "b").stream_val.shape == (3, 8)

    # evaluation documents: 7 documents have 16 tokens or more; fewer than requested is always an error
    for allow_short in (False, True):
        with pytest.raises(D.DataError, match="only 7 of 8 documents with at least 16 tokens"):
            D.prepare_pool(_cfg(eval_docs=8, allow_short=allow_short), FakeTokenizer(), tmp_path / f"c{allow_short}")
    # no document of 16 tokens follows the last evaluation document: only document 6 of held_a (5 tokens)
    only_a = dict(eval_files=["held_a.jsonl"], eval_docs=3, stream_val_seqs=1)
    with pytest.raises(D.DataError, match=r"stream_val: the source is exhausted with only 0 of 1 documents with at "
                                          r"least 16 tokens among the 1 documents read after"):
        D.prepare_pool(_cfg(**only_a), FakeTokenizer(), tmp_path / "d")
    with pytest.raises(D.DataError, match=r"only 0 of 1 documents .*data\.allow_short accepts fewer documents, but not "
                                          r"none"):
        D.prepare_pool(_cfg(allow_short=True, **only_a), FakeTokenizer(), tmp_path / "e")
    # nothing follows it at all
    source.add("held_c.jsonl", 9, [4, 16])
    last = dict(eval_files=["held_c.jsonl"], eval_docs=1, stream_val_seqs=1)
    for allow_short, name in ((False, "f"), (True, "g")):
        with pytest.raises(D.DataError, match=r"stream_val: the source is exhausted with only 0 of 1 documents .* "
                                              r"among the 0 documents read after"):
            D.prepare_pool(_cfg(allow_short=allow_short, **last), FakeTokenizer(), tmp_path / name)
    assert not any(TokenPool.exists(tmp_path / d) for d in "adefg")


# ---------------------------------------------------------------------------- idempotence / fingerprint
def test_second_call_returns_the_pool_without_reading(source, tmp_path):
    cfg, tokenizer, pool_dir = _cfg(), FakeTokenizer(), tmp_path / "pool"
    first = D.prepare_pool(cfg, tokenizer, pool_dir)
    n_resolved, n_batches = len(source.resolved), len(tokenizer.batch_sizes)
    stamp = {p.name: p.stat().st_mtime_ns for p in pool_dir.iterdir()}
    for name in cfg.data.train_files + cfg.data.eval_files:
        (source.root / name).unlink()  # the source is not needed any more
    second = D.prepare_pool(cfg, tokenizer, pool_dir)
    assert len(source.resolved) == n_resolved and len(tokenizer.batch_sizes) == n_batches
    assert {p.name: p.stat().st_mtime_ns for p in pool_dir.iterdir()} == stamp
    assert second.manifest == first.manifest
    for part in ("train", "stream_val", "eval_docs"):
        assert np.array_equal(getattr(second, part), getattr(first, part))


def test_fingerprint_depends_on_data_settings_and_tokenizer_only():
    base = _cfg()
    assert D.pool_fingerprint(_cfg()) == D.pool_fingerprint(base)
    changed = [_cfg(seq_len=4), _cfg(train_tokens=8 * 12), _cfg(stream_val_seqs=8), _cfg(eval_docs=3),
               _cfg(eval_min_tokens=17), _cfg(eval_offsets=[0, 4]), _cfg(revision="rev2"),
               _cfg(dataset="org/other"), _cfg(train_files=["train_a.jsonl.zst"]), _cfg(eval_files=["held_a.jsonl"]),
               _cfg(separator_token="<sep>"), _cfg(streaming=True), _cfg(allow_short=True), _cfg(text_column="body"),
               _cfg(tag="x"), _cfg(model="other/tokenizer")]
    prints = {D.pool_fingerprint(c) for c in changed}
    assert len(prints) == len(changed) and D.pool_fingerprint(base) not in prints
    other = _cfg()
    other.name, other.model.layer, other.model.revision, other.seeds = "u", 3, "step1000", [5]
    other.arms.append(ArmSpec(name="A3", static_bias=True))
    other.train.lr, other.eval.batch_docs = 0.5, 2
    assert D.pool_fingerprint(other) == D.pool_fingerprint(base)


def test_other_fingerprint_is_refused_unless_forced(source, tmp_path):
    pool_dir = tmp_path / "pool"
    first = D.prepare_pool(_cfg(), FakeTokenizer(), pool_dir)
    for other in (_cfg(stream_val_seqs=2), _cfg(model="other/tokenizer")):
        with pytest.raises(RuntimeError, match="another fingerprint"):
            D.prepare_pool(other, FakeTokenizer(), pool_dir)
    assert TokenPool.load(pool_dir).manifest == first.manifest  # untouched
    rebuilt = D.prepare_pool(_cfg(stream_val_seqs=2), FakeTokenizer(), pool_dir, force=True)
    assert rebuilt.stream_val.shape == (2, 8) and np.array_equal(rebuilt.stream_val, first.stream_val[:2])
    assert rebuilt.manifest["fingerprint"] == D.pool_fingerprint(_cfg(stream_val_seqs=2))
    with pytest.raises(RuntimeError, match="another fingerprint"):
        D.prepare_pool(_cfg(), FakeTokenizer(), pool_dir)

    foreign = tmp_path / "foreign"  # a pool that was not written by prepare_pool has no fingerprint
    make_pool().save(foreign)
    with pytest.raises(RuntimeError, match="another fingerprint"):
        D.prepare_pool(_cfg(), FakeTokenizer(), foreign)


def test_a_pool_of_an_older_format_is_refused(source, tmp_path, monkeypatch):
    """``POOL_FORMAT_VERSION`` is part of the fingerprint: a pool whose parts were built by an
    older version of the build (here: the same code with the version set back to 1) is refused
    like a pool of other data settings, and so is the fingerprint of the code before the
    format version (no ``format`` in its payload)."""
    cfg, pool_dir = _cfg(), tmp_path / "pool"
    with monkeypatch.context() as patch:
        patch.setattr(D, "POOL_FORMAT_VERSION", 1)
        old = D.prepare_pool(cfg, FakeTokenizer(), pool_dir)
        assert old.manifest["format_version"] == 1
        D.check_pool(cfg, pool_dir)  # the code that wrote it accepts it
    assert D.POOL_FORMAT_VERSION == 2
    for check in (D.check_pool, D.load_pool):
        with pytest.raises(RuntimeError, match=r"another fingerprint .*\(pool format 1, this code 2\)"):
            check(cfg, pool_dir)
    with pytest.raises(RuntimeError, match="another fingerprint"):
        D.prepare_pool(cfg, FakeTokenizer(), pool_dir)  # neither taken nor silently rebuilt
    legacy = hashlib.sha256(json.dumps({"data": dataclasses.asdict(cfg.data), "tokenizer": cfg.model.name},
                                       sort_keys=True).encode()).hexdigest()
    manifest = read_json(pool_dir / "manifest.json")
    manifest["fingerprint"] = legacy
    del manifest["format_version"]  # as written by that code
    write_json(pool_dir / "manifest.json", manifest)
    with pytest.raises(RuntimeError, match=rf"another fingerprint \(stored {legacy[:12]}.*pool format not recorded"):
        D.load_pool(cfg, pool_dir)
    rebuilt = D.prepare_pool(cfg, FakeTokenizer(), pool_dir, force=True)
    assert rebuilt.manifest["format_version"] == 2 and D.load_pool(cfg, pool_dir).manifest == rebuilt.manifest


def test_force_rebuilds_and_a_failed_rebuild_keeps_the_old_pool(source, tmp_path):
    cfg, pool_dir = _cfg(), tmp_path / "pool"
    first = D.prepare_pool(cfg, FakeTokenizer(), pool_dir)
    n_resolved = len(source.resolved)
    again = D.prepare_pool(cfg, FakeTokenizer(), pool_dir, force=True)
    assert len(source.resolved) == 2 * n_resolved  # the source was read again
    assert again.manifest["content_sha256"] == first.manifest["content_sha256"]  # deterministic

    with pytest.raises(D.DataError, match="exhausted"):
        D.prepare_pool(_cfg(train_tokens=8 * 20), FakeTokenizer(), pool_dir, force=True)
    kept = TokenPool.load(pool_dir)
    assert kept.manifest == again.manifest and np.array_equal(kept.train, first.train)
    assert sorted(p.name for p in pool_dir.iterdir()) == ["eval_docs.npy", "manifest.json", "stream_val.npy",
                                                          "train.int32.bin"]


# configs that share the pool directory of _cfg() (same dataset, model, seq_len, train_tokens)
# but not its data settings: the situation of finding F1 of the wave-1 review
SAME_TAG_OTHER_DATA = [dict(eval_docs=3), dict(eval_min_tokens=24, eval_offsets=[0, 16]), dict(stream_val_seqs=2),
                       dict(separator_token="<sep>"), dict(revision="rev2"), dict(eval_files=["held_b.jsonl.zst"]),
                       dict(train_files=["train_b.jsonl", "train_a.jsonl.zst"])]


def test_a_stored_pool_serves_only_configs_with_its_fingerprint(source, tmp_path):
    """``load_pool`` / ``check_pool``: the check every reader of a stored pool needs, because
    the directory name (``data_tag``) leaves most data settings out."""
    cfg, pool_dir = _cfg(), tmp_path / "pool"
    built = D.prepare_pool(cfg, FakeTokenizer(), pool_dir)
    D.check_pool(cfg, pool_dir)
    loaded = D.load_pool(cfg, pool_dir)
    assert loaded.manifest == built.manifest and loaded.manifest["fingerprint"] == D.pool_fingerprint(cfg)
    for part in ("train", "stream_val", "eval_docs"):
        assert np.array_equal(getattr(loaded, part), getattr(built, part))
    for changes in SAME_TAG_OTHER_DATA:
        other = _cfg(**changes)
        assert data_tag(other) == data_tag(cfg), changes
        for check in (D.check_pool, D.load_pool):
            with pytest.raises(RuntimeError, match="another fingerprint"):
                check(other, pool_dir)
    other = _cfg()
    other.name, other.model.revision, other.arms = "u", "step1000", [ArmSpec(name="A9", static_bias=True)]
    assert D.load_pool(other, pool_dir).manifest == built.manifest  # not a data setting: same pool
    with pytest.raises(FileNotFoundError, match="prepare-data"):
        D.load_pool(cfg, tmp_path / "missing")
    make_pool().save(tmp_path / "foreign")  # written without a fingerprint
    with pytest.raises(RuntimeError, match=r"another fingerprint \(stored None"):
        D.check_pool(cfg, tmp_path / "foreign")


def test_load_pool_refuses_arrays_that_do_not_fit_the_config(source, tmp_path):
    cfg, pool_dir = _cfg(), tmp_path / "pool"
    built = D.prepare_pool(cfg, FakeTokenizer(), pool_dir)
    assert (built.n_train, built.stream_val.shape[0], built.eval_docs.shape) == (13, 3, (4, 16))
    for name, array in (("stream_val.npy", built.stream_val[:-1]), ("eval_docs.npy", built.eval_docs[:, :-1]),
                        ("eval_docs.npy", built.eval_docs[:-1]), ("stream_val.npy", built.stream_val[:, :-1])):
        kept = np.load(pool_dir / name)
        np.save(pool_dir / name, array)
        with pytest.raises(D.DataError, match=r"do not fit .* expected train \(13, 8\), stream_val \(3, 8\), "
                                              r"eval_docs \(4, 16\)"):
            D.load_pool(cfg, pool_dir)
        np.save(pool_dir / name, kept)
    D.load_pool(cfg, pool_dir)
    # a short pool fits only a config that allows it: 14 of 20 training sequences
    short = _cfg(train_tokens=8 * 20, allow_short=True)
    D.prepare_pool(short, FakeTokenizer(), tmp_path / "short")
    assert D.load_pool(short, tmp_path / "short").n_train == 14


@pytest.mark.xfail(raises=pytest.fail.Exception, strict=False,
                   reason="dauerfeuer/session.py and dauerfeuer/cli.py (shared, not of this package) do not "
                          "check a stored pool: open_session loads it without data.load_pool, and run-all skips "
                          "prepare-data when a pool exists; see the report of the data package, shared-file "
                          "requests")
@pytest.mark.parametrize("stored", ["other_data_settings", "older_format"])
def test_open_session_refuses_a_pool_of_other_data_settings(source, tmp_path, monkeypatch, stored):
    """Finding F1 of the wave-1 review, end to end: the pool of config A must not be used for
    config B of the same pool directory, nor a pool that an older version of the build left in the
    pool directory of the config (``POOL_FORMAT_VERSION`` is part of the fingerprint, not of the
    directory name).  prepare-data refuses it; the stages must refuse it too: ``open_session``,
    and ``run-all``, which must not skip prepare-data because a pool exists, so that no stage
    opens a session on it."""
    from dauerfeuer import cli, session

    monkeypatch.setattr(D, "load_tokenizer", lambda name, revision: FakeTokenizer())
    if stored == "other_data_settings":
        a, cfg = _cfg(), _cfg(eval_docs=3, separator_token="<sep>", revision="rev2")
        cfg.name = "other"
        assert data_tag(a) == data_tag(cfg)
        D.run_prepare_data(a, tmp_path / "out")
        refused = "another fingerprint"
    else:
        cfg = _cfg()
        with monkeypatch.context() as patch:
            patch.setattr(D, "POOL_FORMAT_VERSION", 1)
            D.run_prepare_data(cfg, tmp_path / "out")
        refused = r"another fingerprint .*\(pool format 1, this code 2\)"
    with pytest.raises(RuntimeError, match=refused):
        D.run_prepare_data(cfg, tmp_path / "out")
    with pytest.raises(RuntimeError, match=refused):
        session.open_session(cfg, tmp_path / "out", need_model=False)

    def no_session(*args, **kwargs):
        pytest.fail("run-all went on to the stages with a stored pool of another fingerprint")

    cfg_file = tmp_path / "cfg.yaml"
    cfg_file.write_text(yaml.safe_dump(config_to_dict(cfg)))
    monkeypatch.setattr(session, "open_session", no_session)  # the first stage of run-all opens a session
    with pytest.raises(RuntimeError, match=refused):
        cli.main(["run-all", "--config", str(cfg_file), "--out", str(tmp_path / "out")])


@pytest.mark.parametrize("damage", ["train_before_store", "eval_docs_values", "stream_val_values",
                                    "eval_docs_truncated"])
def test_a_pool_that_is_stored_wrongly_is_refused(source, tmp_path, monkeypatch, damage):
    """Planted damage between tokenising and the finished pool: the build must fail and leave
    no pool, never return tokens that differ from the ones that were produced."""
    pool_dir = tmp_path / "pool"
    read_heldout, save = D._read_heldout, TokenPool.save

    def damage_training_stream(*args, **kwargs):  # runs after the training stream was written
        partial = pool_dir / D.TRAIN_PARTIAL_FILE
        raw = bytearray(partial.read_bytes())
        raw[40] ^= 1  # one bit of token 10
        partial.write_bytes(bytes(raw))
        return read_heldout(*args, **kwargs)

    def damage_stored_array(self, directory):
        save(self, directory)
        path = Path(directory) / ("eval_docs.npy" if damage.startswith("eval_docs") else "stream_val.npy")
        if damage.endswith("truncated"):
            path.write_bytes(path.read_bytes()[:-4])
        else:
            array = np.load(path)
            array[-1, -1] += 1
            np.save(path, array)

    with monkeypatch.context() as patch:
        if damage == "train_before_store":
            patch.setattr(D, "_read_heldout", damage_training_stream)
        else:
            patch.setattr(TokenPool, "save", damage_stored_array)
        with pytest.raises(D.DataError, match="not what was written"):
            D.prepare_pool(_cfg(), FakeTokenizer(), pool_dir)
    assert not TokenPool.exists(pool_dir) and not (pool_dir / D.TRAIN_PARTIAL_FILE).exists()
    with pytest.raises(FileNotFoundError):
        TokenPool.load(pool_dir)
    # without the damage the same call builds the pool, and the stored hash is that of the tokens
    pool = D.prepare_pool(_cfg(), FakeTokenizer(), pool_dir)
    stream = _packed(source.docs["train_a.jsonl.zst"] + source.docs["train_b.jsonl"])[:104]
    written = hashlib.sha256(np.array(stream, dtype=np.int32).tobytes()).hexdigest()
    assert pool.manifest["content_sha256"]["train"] == written


# ---------------------------------------------------------------------------- file formats
@pytest.mark.parametrize("read_bytes", [7, 1 << 18])
def test_iter_documents_reads_all_formats_identically(source, monkeypatch, read_bytes):
    monkeypatch.setattr(D, "READ_BYTES", read_bytes)  # 7: every line and zstd frame spans many reads
    records = _records(7, [4, 0, 9, 2, 6, 1, 3], no_meta=(2,), empty_meta=(4,))
    want = [(r["text"], r.get("meta", {}).get("pile_set_name", "")) for r in records]
    assert [s for _, s in want] == ["Wiki", "Code", "", "Wiki", "", "Law", "Wiki"]
    _write(source.root / "f.jsonl", records)
    _write(source.root / "f.jsonl.zst", records, frames=3)
    _write(source.root / "f.parquet", records)
    for name in ("f.jsonl", "f.jsonl.zst", "f.parquet"):
        assert list(D.iter_documents("org/synthetic", name, "rev1", "text", False)) == want, name
    assert source.resolved[-1] == ("org/synthetic", "f.parquet", "rev1")

    # blank lines are not documents, a last line without terminator is one, CRLF is tolerated
    blob = (source.root / "f.jsonl").read_bytes().replace(b"\n", b"\r\n\n")
    (source.root / "g.jsonl").write_bytes(b"\n" + blob.rstrip(b"\r\n"))
    assert list(D.iter_documents("org/synthetic", "g.jsonl", None, "text", False)) == want

    # another text column
    _write(source.root / "h.jsonl", [{"body": "t1 t2", "text": 5}])
    assert list(D.iter_documents("org/synthetic", "h.jsonl", None, "body", False)) == [("t1 t2", "")]


def test_malformed_files_raise(source):
    with pytest.raises(ConfigError, match="unsupported dataset file"):
        list(D.iter_documents("org/synthetic", "f.jsonl.gz", None, "text", False))
    assert source.resolved == []  # refused before anything is resolved

    (source.root / "bad.jsonl").write_bytes(b'{"text": "t1"}\n{"text": "t2"\n')
    with pytest.raises(D.DataError, match="bad.jsonl: line 2 is not valid JSON"):
        list(D.iter_documents("org/synthetic", "bad.jsonl", None, "text", False))

    for name in ("nocol.jsonl", "nocol.parquet"):
        _write(source.root / name, [{"text": "t1"}, {"body": "t2"}])
        with pytest.raises(D.DataError, match="column 'text'"):
            list(D.iter_documents("org/synthetic", name, None, "text", False))
    _write(source.root / "other.parquet", [{"body": "t2"}])
    with pytest.raises(D.DataError, match="no column 'text'"):
        list(D.iter_documents("org/synthetic", "other.parquet", None, "text", False))


def test_truncated_zstd_file_is_an_error_not_a_short_file(source):
    """zstandard's own stream reader ends silently when a frame is cut off; this must not
    shorten a pool unnoticed."""
    records = _records(8, [50] * 40)
    _write(source.root / "ok.jsonl.zst", records, frames=2)
    blob = (source.root / "ok.jsonl.zst").read_bytes()
    assert len(list(D.iter_documents("org/synthetic", "ok.jsonl.zst", None, "text", False))) == 40
    for cut in (len(blob) - 1, len(blob) - 4, len(blob) * 3 // 4, 5):
        (source.root / "cut.jsonl.zst").write_bytes(blob[:cut])
        with pytest.raises(D.DataError, match="ends inside a frame"):
            list(D.iter_documents("org/synthetic", "cut.jsonl.zst", None, "text", False))


# ---------------------------------------------------------------------------- streaming
def test_streaming_reads_the_same_pool_without_resolving_files(source, tmp_path, monkeypatch):
    local = D.prepare_pool(_cfg(), FakeTokenizer(), tmp_path / "local")
    opened: list[tuple] = []
    handles = []

    def open_remote(dataset, filename, revision):
        opened.append((dataset, filename, revision))
        handles.append(open(source.root / filename, "rb"))
        return handles[-1]

    monkeypatch.setattr(D, "open_remote", open_remote)
    monkeypatch.setattr(D, "resolve_file", _no_network)
    streamed = D.prepare_pool(_cfg(streaming=True), FakeTokenizer(), tmp_path / "streamed")
    for part in ("train", "stream_val", "eval_docs"):
        assert np.array_equal(getattr(streamed, part), getattr(local, part))
    assert opened == [("org/synthetic", name, "rev1") for name in
                      ("train_a.jsonl.zst", "train_b.jsonl", "held_a.jsonl", "held_b.jsonl.zst")]
    assert all(h.closed for h in handles)  # also the file that was left before its end
    assert "files" not in streamed.manifest and streamed.manifest["streaming"] is True
    assert streamed.manifest["counts"] == local.manifest["counts"]
    assert streamed.manifest["fingerprint"] != local.manifest["fingerprint"]


def test_streaming_failures_name_the_file_and_the_remedy(source, tmp_path, monkeypatch):
    def refuse(dataset, filename, revision):
        raise OSError("connection refused")

    monkeypatch.setattr(D, "open_remote", refuse)
    with pytest.raises(D.DataError) as err:
        D.prepare_pool(_cfg(streaming=True), FakeTokenizer(), tmp_path / "pool")
    message = str(err.value)
    assert "'train_a.jsonl.zst'" in message and "'org/synthetic'" in message and "rev1" in message
    assert "streaming: false" in message and "connection refused" in message
    assert not TokenPool.exists(tmp_path / "pool")

    class Dropping:  # the connection is lost after the first read
        def __init__(self, path):
            self.raw, self.reads = open(path, "rb"), 0

        def read(self, n=-1):
            self.reads += 1
            if self.reads > 1:
                raise OSError("connection reset")
            return self.raw.read(10)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.raw.close()

    monkeypatch.setattr(D, "open_remote", lambda dataset, filename, revision: Dropping(source.root / filename))
    with pytest.raises(D.DataError, match="streaming: false") as err:
        list(D.iter_documents("org/synthetic", "train_b.jsonl", "rev1", "text", True))
    assert "'train_b.jsonl'" in str(err.value) and "connection reset" in str(err.value)
    # a malformed document is reported as such, not as a transport problem
    (source.root / "bad.jsonl").write_bytes(b'{"text": 3}\n')
    monkeypatch.setattr(D, "open_remote", lambda dataset, filename, revision: open(source.root / filename, "rb"))
    with pytest.raises(D.DataError, match="expected a record with a string") as err:
        list(D.iter_documents("org/synthetic", "bad.jsonl", "rev1", "text", True))
    assert "streaming" not in str(err.value)


class _FailingTransfer:
    """A remote file that delivers the bytes of a local file and fails on read number
    ``fail_at`` with an exception that is not an ``OSError`` (like the transport errors of the
    HTTP client of huggingface_hub)."""

    class ReadTimeout(Exception):
        pass

    def __init__(self, path: Path, fail_at: int) -> None:
        self.raw, self.reads, self.fail_at = open(path, "rb"), 0, fail_at

    def read(self, n=-1):
        self.reads += 1
        if self.reads >= self.fail_at:
            raise self.ReadTimeout("the read operation timed out")
        return self.raw.read(n)

    def seek(self, offset, whence=0):
        return self.raw.seek(offset, whence)

    def tell(self):
        return self.raw.tell()

    def close(self):
        self.raw.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.raw.close()


def test_damaged_content_is_a_data_error_and_only_a_failed_transfer_names_streaming(source, monkeypatch):
    """Finding F6 of the wave-1 review.  Corrupt zstd data (failed content checksum, or no zstd
    frame at all) and an unreadable parquet file are DataErrors that name the file, downloaded
    or streamed, and never suggest `streaming: false`; a failed transfer suggests it whatever
    exception type the HTTP client raises."""
    import zstandard

    records = _records(8, [50] * 200)
    blob = b"".join(json.dumps(r).encode() + b"\n" for r in records)
    frame = bytearray(zstandard.ZstdCompressor(write_checksum=True).compress(blob))
    frame[len(frame) // 2: len(frame) // 2 + 64] = b"\xff" * 64  # inside the only frame
    (source.root / "bad.jsonl.zst").write_bytes(bytes(frame))
    (source.root / "plain.jsonl.zst").write_bytes(blob)  # not compressed at all
    _write(source.root / "ok.parquet", records)
    good = (source.root / "ok.parquet").read_bytes()
    damaged = bytearray(good)
    damaged[len(good) // 4: len(good) // 2] = bytes(len(good) // 2 - len(good) // 4)  # a quarter zeroed
    (source.root / "damaged.parquet").write_bytes(bytes(damaged))
    (source.root / "cut.parquet").write_bytes(good[: len(good) // 2])
    want = [(r["text"], r["meta"]["pile_set_name"]) for r in records]
    assert list(D.iter_documents("org/synthetic", "ok.parquet", "rev1", "text", False)) == want

    handles = []

    def open_local(dataset, filename, revision):
        handles.append(open(source.root / filename, "rb"))
        return handles[-1]

    monkeypatch.setattr(D, "open_remote", open_local)
    # an intact file reads the same over the remote path (parquet needs seek and tell there)
    assert list(D.iter_documents("org/synthetic", "ok.parquet", "rev1", "text", True)) == want
    assert len(handles) == 1 and handles[0].closed
    cases = [("bad.jsonl.zst", "corrupt zstd data"), ("plain.jsonl.zst", "corrupt zstd data"),
             ("damaged.parquet", "unreadable parquet data"), ("cut.parquet", "unreadable parquet data")]
    for name, problem in cases:
        for streaming in (False, True):
            with pytest.raises(D.DataError, match=f"org/synthetic/{name}@rev1: {problem}") as err:
                list(D.iter_documents("org/synthetic", name, "rev1", "text", streaming))
            assert "streaming" not in str(err.value), (name, streaming)

    # the transfer fails (first read: before anything is decoded; third read: in the middle)
    monkeypatch.setattr(D, "READ_BYTES", 64)
    for name, fail_at in (("ok.parquet", 1), ("train_a.jsonl.zst", 1), ("train_a.jsonl.zst", 3)):
        monkeypatch.setattr(D, "open_remote",
                            lambda dataset, filename, revision: _FailingTransfer(source.root / filename, fail_at))
        with pytest.raises(D.DataError, match="streaming: false") as err:
            list(D.iter_documents("org/synthetic", name, "rev1", "text", True))
        assert f"{name!r}" in str(err.value) and "ReadTimeout: the read operation timed out" in str(err.value)


def test_subset_name_is_the_pile_set_name_only_if_that_is_a_string(source):
    _write(source.root / "n.jsonl", [{"text": "t1", "meta": {"pile_set_name": None}},
                                     {"text": "t2", "meta": {"pile_set_name": 7}},
                                     {"text": "t3", "meta": "Pile-CC"},
                                     {"text": "t4", "meta": {"pile_set_name": "Pile-CC"}}])
    assert list(D.iter_documents("org/synthetic", "n.jsonl", None, "text", False)) == [
        ("t1", ""), ("t2", ""), ("t3", ""), ("t4", "Pile-CC")]


def test_hub_calls_use_the_dataset_repo_and_revision(monkeypatch):
    """The two functions that touch the Hugging Face hub, with the hub replaced."""
    import huggingface_hub

    calls: list = []

    def hf_hub_download(repo_id, filename, **kwargs):
        calls.append((repo_id, filename, kwargs))
        return "/cache/" + filename

    class HfFileSystem:
        def open(self, path, mode):
            calls.append((path, mode))
            return "handle"

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", hf_hub_download)
    monkeypatch.setattr(huggingface_hub, "HfFileSystem", HfFileSystem)
    assert D.resolve_file("org/name", "sub/x.jsonl.zst", "abc") == Path("/cache/sub/x.jsonl.zst")
    assert calls.pop() == ("org/name", "sub/x.jsonl.zst", {"repo_type": "dataset", "revision": "abc"})
    assert D.open_remote("org/name", "sub/x.jsonl.zst", "abc") == "handle"
    assert calls.pop() == ("datasets/org/name@abc/sub/x.jsonl.zst", "rb")
    D.open_remote("org/name", "x.jsonl", None)
    assert calls.pop() == ("datasets/org/name/x.jsonl", "rb")


# ---------------------------------------------------------------------------- refused inputs
def test_token_ids_outside_the_vocabulary_are_refused(source, tmp_path):
    with pytest.raises(D.DataError, match=r"train_a.jsonl.zst: document 0: token ids .* outside \[0, 10000004\)"):
        D.prepare_pool(_cfg(), FakeTokenizer(vocab=10_000_004), tmp_path / "pool")
    assert D._token_array([], 5, "x").shape == (0,) and D._token_array([4, 0], 5, "x").dtype == np.int32
    for bad in ([5], [-1, 2], [[1, 2]]):
        with pytest.raises(D.DataError):
            D._token_array(bad, 5, "x")

    class Dropper(FakeTokenizer):  # loses a document
        def __call__(self, texts, add_special_tokens=True):
            return {"input_ids": super().__call__(texts, add_special_tokens)["input_ids"][:-1]}

    with pytest.raises(D.DataError, match="6 id lists for 7 documents"):
        D.prepare_pool(_cfg(), Dropper(), tmp_path / "pool")


def test_inconsistent_data_settings_are_refused(source, tmp_path):
    bad = [(_cfg(train_files=[]), "train_files is empty"),
           (_cfg(eval_files=[]), "eval_files is empty"),
           (_cfg(eval_files=["held_a.jsonl", "train_b.jsonl"]), "must be held out"),
           (_cfg(train_files=["train_b.jsonl", "train_b.jsonl"]), "lists a file twice"),
           (_cfg(eval_files=["held_a.csv"]), "unsupported dataset file"),
           (_cfg(train_tokens=7), "at least one sequence"),
           (_cfg(stream_val_seqs=0), "must be >= 1"),
           (_cfg(eval_docs=0), "must be >= 1")]
    for cfg, message in bad:
        with pytest.raises(ConfigError, match=message):
            D.prepare_pool(cfg, FakeTokenizer(), tmp_path / "pool")
    assert source.resolved == [] and not (tmp_path / "pool").exists()


def test_evaluation_length_must_cover_one_stream_sequence(source, tmp_path):
    """``stream_val`` stores the first ``seq_len`` tokens of documents selected by
    ``eval_min_tokens``.  ``DataCfg`` refuses ``eval_min_tokens < seq_len`` when it is built
    (``eval_offsets`` contain 0); the data check refuses it in a config changed afterwards."""
    with pytest.raises(ConfigError):
        _cfg(eval_min_tokens=7)
    cfg = _cfg()
    cfg.data.eval_min_tokens = 7  # seq_len 8
    with pytest.raises(ConfigError, match=r"eval_min_tokens \(7\) must be >= seq_len \(8\)"):
        D.prepare_pool(cfg, FakeTokenizer(), tmp_path / "pool")
    assert source.resolved == [] and not (tmp_path / "pool").exists()
    # equal lengths are allowed: every stream sequence is then a whole stored evaluation-length prefix
    pool = D.prepare_pool(_cfg(seq_len=16, train_tokens=16 * 7, eval_offsets=[0]), FakeTokenizer(), tmp_path / "eq")
    held_b = source.docs["held_b.jsonl.zst"]
    assert pool.stream_val.tolist() == [held_b[i][:16] for i in (3, 6, 7)]
    assert pool.eval_docs.shape == (4, 16)


# ---------------------------------------------------------------------------- CLI entry
def test_run_prepare_data_builds_once_in_the_data_root(source, tmp_path, monkeypatch):
    loaded: list[tuple] = []
    tokenizer = FakeTokenizer()

    def load_tokenizer(name, revision):
        loaded.append((name, revision))
        return tokenizer

    monkeypatch.setattr(D, "load_tokenizer", load_tokenizer)
    cfg = _cfg()
    cfg.model.revision = "step7"
    summary = D.run_prepare_data(cfg, tmp_path / "out")
    pool_dir = tmp_path / "out" / "data" / data_tag(cfg)
    assert loaded == [("fake/tokenizer", "step7")]
    assert summary["pool_dir"] == str(pool_dir) and summary["built"] is True
    pool = TokenPool.load(pool_dir)
    assert (summary["seq_len"], summary["n_train_seqs"], summary["n_stream_val_seqs"], summary["n_eval_docs"],
            summary["eval_len"]) == (8, 13, 3, 4, 16)
    assert summary["counts"] == pool.manifest["counts"] and summary["counts"]["train"]["docs"] == 10
    assert summary["fingerprint"] == D.pool_fingerprint(cfg)
    assert summary["eval_subset_histogram"] == {"": 2, "Code": 2} and summary["seconds"] >= 0
    assert summary["stream_val_subset_histogram"] == pool.manifest["stream_val_subset_histogram"] == {"Code": 1,
                                                                                                      "Wiki": 2}
    assert summary["text_separation"] == pool.manifest["text_separation"]
    assert summary["eval_train_overlap"] == {"ngram": 50, "n_docs": 4, "n_docs_with_shared_run": 0}
    assert set(summary) == {"pool_dir", "built", "fingerprint", "seq_len", "n_train_seqs", "n_stream_val_seqs",
                            "n_eval_docs", "eval_len", "counts", "eval_subset_histogram",
                            "stream_val_subset_histogram", "text_separation", "eval_train_overlap", "seconds"}
    assert not (tmp_path / "out" / "runs").exists()  # preparing data does not open a run directory

    # second call: same summary, neither tokenizer nor source are touched
    n_resolved = len(source.resolved)
    again = D.run_prepare_data(cfg, tmp_path / "out")
    assert loaded == [("fake/tokenizer", "step7")] and len(source.resolved) == n_resolved
    assert again["built"] is False
    assert {k: v for k, v in again.items() if k not in ("built", "seconds")} == \
           {k: v for k, v in summary.items() if k not in ("built", "seconds")}

    # another model revision shares the pool (the tokenizer is identified by the model name)
    cfg.model.revision = "step9"
    assert D.run_prepare_data(cfg, tmp_path / "out")["built"] is False and len(loaded) == 1
    # force reads the source again and rewrites the pool; another config in the same directory is refused
    stamp = (pool_dir / "train.int32.bin").stat().st_mtime_ns
    assert D.run_prepare_data(cfg, tmp_path / "out", force=True)["built"] is True
    assert loaded[-1] == ("fake/tokenizer", "step9") and len(source.resolved) == 2 * n_resolved
    assert (pool_dir / "train.int32.bin").stat().st_mtime_ns > stamp
    tagged = _cfg(stream_val_seqs=2, tag=data_tag(cfg))
    with pytest.raises(RuntimeError, match="another fingerprint"):
        D.run_prepare_data(tagged, tmp_path / "out")

    # the data root can be moved off the output root
    monkeypatch.setenv(DATA_ROOT_ENV, str(tmp_path / "elsewhere"))
    moved = D.run_prepare_data(cfg, tmp_path / "out")
    assert moved["built"] is True and moved["pool_dir"] == str(tmp_path / "elsewhere" / data_tag(cfg))
    assert np.array_equal(TokenPool.load(moved["pool_dir"]).train, pool.train)


# ---------------------------------------------------------------------------- overlap record
def _overlap_bruteforce(train_flat: list[int], docs: list[list[int]], n: int) -> list[dict]:
    """The overlap record from the definition, with every n-gram of the training stream as a tuple."""
    grams = {tuple(train_flat[i:i + n]) for i in range(len(train_flat) - n + 1)}
    out = []
    for d, doc in enumerate(docs):
        shared = [i for i in range(len(doc) - n + 1) if tuple(doc[i:i + n]) in grams]
        best = stretch = 0
        for k, i in enumerate(shared):
            stretch = stretch + 1 if k and i == shared[k - 1] + 1 else 1
            best = max(best, stretch)
        if shared:
            out.append({"doc": d, "longest_run": best + n - 1, "shared_starts": len(shared)})
    return out


def test_eval_train_overlap_finds_runs_of_n_shared_tokens():
    """Planted runs in evaluation documents of unique tokens against a training stream of unique
    tokens, so every shared run has exactly the planted length."""
    seq_len, n = 64, 50
    train = (1000 + np.arange(40 * seq_len)).astype(np.int32).reshape(40, seq_len)
    flat = train.reshape(-1)  # a view: planting into it changes train
    u = np.arange(9_000_000, 9_000_051, dtype=np.int32)
    flat[1000:1050], flat[1800:1850] = u[:50], u[1:51]  # two places that share 49 tokens
    docs = (5_000_000 + 1000 * np.arange(8)[:, None] + np.arange(200)[None, :]).astype(np.int32)

    def plant(doc: int, at: int, piece: np.ndarray) -> None:
        docs[doc, at:at + len(piece)] = piece

    plant(0, 10, flat[100:149])  # 49 tokens: no run of 50
    plant(1, 0, flat[300:350])  # exactly 50: one shared start
    plant(2, 140, flat[500:560])  # 60 tokens, up to the end of the document
    # document 3: nothing shared
    plant(4, 5, flat[1200:1255])  # two separate runs: 55 tokens ...
    plant(4, 100, flat[1500:1552])  # ... and 52 tokens
    plant(5, 50, flat[600:670])  # 70 tokens across the border of training rows 9 and 10 (position 640)
    plant(6, 20, u)  # 51 tokens; no place of the training stream holds all of them
    plant(7, 0, flat[2000:2060])  # two runs of 60 side by side: the n-grams across the junction are not shared
    plant(7, 60, flat[2200:2260])
    want = [{"doc": 1, "longest_run": 50, "shared_starts": 1},
            {"doc": 2, "longest_run": 60, "shared_starts": 11},
            {"doc": 4, "longest_run": 55, "shared_starts": 6 + 3},
            {"doc": 5, "longest_run": 70, "shared_starts": 21},
            {"doc": 6, "longest_run": 51, "shared_starts": 2},  # consecutive shared n-grams from two places
            {"doc": 7, "longest_run": 60, "shared_starts": 11 + 11}]
    assert _overlap_bruteforce(flat.tolist(), docs.tolist(), n) == want  # the planted data are what they seem
    # the result does not depend on the chunks; with 320 the only shared 50-gram of document 1 (training
    # positions 300 ... 349) crosses the border between the first two chunks, with 1 and 7 every one does
    for chunk_tokens in (1, 7, 49, 50, 64, 320, 1000, 1 << 22):
        got = D.eval_train_overlap(train, docs, n=n, chunk_tokens=chunk_tokens)
        assert got == {"ngram": n, "n_docs": 8, "n_docs_with_shared_run": 6, "docs": want}, chunk_tokens
    assert D.eval_train_overlap(flat, docs, n=n, chunk_tokens=320)["docs"] == want  # a flat stream is the same
    # other run lengths, against the brute force
    for ngram in (2, 49, 51, 60, 70, 71):
        assert D.eval_train_overlap(train, docs, n=ngram, chunk_tokens=100)["docs"] == \
               _overlap_bruteforce(flat.tolist(), docs.tolist(), ngram), ngram
    # nothing to find: a stream or documents shorter than n
    assert D.eval_train_overlap(train[:0], docs, n=n)["docs"] == []
    assert D.eval_train_overlap(train, docs[:, :49], n=n) == {"ngram": n, "n_docs": 8, "n_docs_with_shared_run": 0,
                                                              "docs": []}
    for bad in (dict(n=0), dict(chunk_tokens=0)):
        with pytest.raises(ValueError):
            D.eval_train_overlap(train, docs, **bad)


def test_eval_train_overlap_finds_runs_at_both_ends_of_the_stream():
    """Runs from the first token or up to the last token of the training stream are found with
    every chunk size, also when the last n-gram starts a chunk of its own (``total - n`` a
    multiple of ``chunk_tokens``) and when the stream is a single n-gram."""
    n = 6
    train = (1000 + np.arange(5 * 6)).astype(np.int32).reshape(5, 6)  # 30 tokens: n-grams start at 0 ... 24
    flat = train.reshape(-1)
    docs = (5000 + 100 * np.arange(3)[:, None] + np.arange(24)[None, :]).astype(np.int32)
    docs[0, 3:11] = flat[:8]  # 8 tokens from the first token of the stream on
    docs[1, 10:17] = flat[-7:]  # 7 tokens up to the last token of the stream
    # document 2: nothing shared
    want = [{"doc": 0, "longest_run": 8, "shared_starts": 3}, {"doc": 1, "longest_run": 7, "shared_starts": 2}]
    assert _overlap_bruteforce(flat.tolist(), docs.tolist(), n) == want
    for chunk_tokens in (1, 2, 3, 4, 5, 6, 7, 8, 12, 24, 25, 1 << 22):  # 1, 2, 3, 4, 6, 8, 12 and 24 divide 30 - 6
        for stream in (train, flat):
            assert D.eval_train_overlap(stream, docs, n=n, chunk_tokens=chunk_tokens)["docs"] == want, chunk_tokens
    for chunk_tokens in (1, 6, 1 << 22):  # a stream of exactly one n-gram: the first n tokens
        assert D.eval_train_overlap(train[:1], docs, n=n, chunk_tokens=chunk_tokens)["docs"] == [
            {"doc": 0, "longest_run": 6, "shared_starts": 1}]


def test_eval_train_overlap_hashes_whole_token_ids():
    """Token ids above 2**16 (the Qwen3 tokenizer has 151,669 tokens) are hashed whole: n-grams
    whose tokens differ from those of the stream only in a high bit are not shared."""
    n = 5
    train = (100_000 + np.arange(40)).astype(np.int32).reshape(4, 10)
    flat = train.reshape(-1)
    docs = (3_000_000 + 100 * np.arange(3)[:, None] + np.arange(30)[None, :]).astype(np.int32)
    docs[0, 2:12] = flat[5:15] + (1 << 16)  # differ from 10 tokens of the stream only in bit 16
    docs[1, 2:12] = flat[5:15] + (1 << 30)  # ... only in bit 30
    docs[2, 4:12] = flat[20:28]  # 8 tokens of the stream
    want = [{"doc": 2, "longest_run": 8, "shared_starts": 4}]
    assert _overlap_bruteforce(flat.tolist(), docs.tolist(), n) == want
    assert D.eval_train_overlap(train, docs, n=n, chunk_tokens=7)["docs"] == want


def test_manifest_records_stream_documents_and_overlap_and_run_prepare_data_reports_it(source, tmp_path,
                                                                                         monkeypatch):
    """Evaluation documents of 64 tokens, two of them with a passage of a training document."""
    train_docs = [_run(100_000 + 1000 * d, 120) for d in range(6)]
    held = [
        _run(200_000, 70),  # 0: evaluation document (row 0), nothing shared
        _run(201_000, 4) + train_docs[1][5:65],  # 1: row 1, 60 tokens of a training document
        _run(202_000, 20),  # 2: short
        train_docs[2][:49] + _run(203_000, 20),  # 3: row 2, only 49 tokens of a training document
        train_docs[3][10:60] + _run(204_000, 14),  # 4: row 3, 50 tokens of a training document
        _run(205_000, 64),  # 5: stream
        _run(206_000, 30),  # 6: short
        _run(207_000, 80),  # 7: stream
        _run(208_000, 64),  # 8: stream
    ]
    source.add_docs("long_train.jsonl", train_docs)
    source.add_docs("long_held.jsonl", held, subsets=["Wiki", "Code", "Law"] * 3)
    monkeypatch.setattr(D, "load_tokenizer", lambda name, revision: FakeTokenizer())
    cfg = _cfg(train_files=["long_train.jsonl"], eval_files=["long_held.jsonl"], train_tokens=8 * 80, eval_docs=4,
               eval_min_tokens=64, eval_offsets=[0, 8], stream_val_seqs=3)
    summary = D.run_prepare_data(cfg, tmp_path / "out")
    pool = TokenPool.load(summary["pool_dir"])
    m = pool.manifest
    assert m["format_version"] == D.POOL_FORMAT_VERSION == 2
    assert m["counts"]["train"]["docs"] == 6
    assert [e["index"] for e in m["eval_doc_meta"]] == [0, 1, 3, 4]
    assert m["eval_subset_histogram"] == {"Code": 2, "Wiki": 2}
    assert m["stream_val_doc_meta"] == [
        {"file": "long_held.jsonl", "index": 5, "subset": "Law", "n_tokens": 64},
        {"file": "long_held.jsonl", "index": 7, "subset": "Code", "n_tokens": 80},
        {"file": "long_held.jsonl", "index": 8, "subset": "Law", "n_tokens": 64}]
    assert m["stream_val_subset_histogram"] == {"Code": 1, "Law": 2}
    assert pool.stream_val.tolist() == [held[i][:8] for i in (5, 7, 8)]
    overlap = {"ngram": 50, "n_docs": 4, "n_docs_with_shared_run": 2,
               "docs": [{"doc": 1, "longest_run": 60, "shared_starts": 11},
                        {"doc": 3, "longest_run": 50, "shared_starts": 1}]}
    assert m["eval_train_overlap"] == overlap
    assert _overlap_bruteforce(np.asarray(pool.train).ravel().tolist(), pool.eval_docs.tolist(), 50) == overlap["docs"]
    assert summary["eval_train_overlap"] == {"ngram": 50, "n_docs": 4, "n_docs_with_shared_run": 2}
    assert summary["stream_val_subset_histogram"] == {"Code": 1, "Law": 2}
    again = D.run_prepare_data(cfg, tmp_path / "out")  # a pool that is reused reports the same
    assert again["built"] is False and again["eval_train_overlap"] == summary["eval_train_overlap"]


# ---------------------------------------------------------------------------- the real dataset
@pytest.mark.network
def test_smoke_config_streams_the_real_dataset(tmp_path, monkeypatch):
    """``run_prepare_data`` with the smoke config (streaming): requested sizes, and every part
    equals a brute-force packing or selection of an independent read of the same documents."""
    monkeypatch.delenv(DATA_ROOT_ENV, raising=False)
    cfg = load_config(CONFIGS / "smoke_pythia70m.yaml")
    data = cfg.data
    summary = D.run_prepare_data(cfg, tmp_path)
    pool = TokenPool.load(summary["pool_dir"])
    m = pool.manifest
    assert summary["built"] is True and m["streaming"] is True and "files" not in m
    assert pool.train.shape == (8192 // 128, 128) and pool.stream_val.shape == (12, 128)
    assert pool.eval_docs.shape == (8, 384)
    assert not m["counts"]["train"]["short"] and not m["counts"]["stream_val"]["short"]

    tokenizer = D.load_tokenizer(cfg.model.name, cfg.model.revision)
    eos = tokenizer.eos_token_id
    assert (m["separator_id"], m["vocab_size"]) == (eos, len(tokenizer))
    for part in (np.asarray(pool.train), pool.stream_val, pool.eval_docs):
        assert part.min() >= 0 and part.max() < len(tokenizer) and len(np.unique(part)) > 100

    def read(filename: str, n: int) -> list[list[int]]:  # one document per tokenizer call
        documents = D.iter_documents(data.dataset, filename, data.revision, data.text_column, True)
        return [tokenizer(text, add_special_tokens=False)["input_ids"] for text, _ in itertools.islice(documents, n)]

    train_docs = read(data.train_files[0], m["counts"]["train"]["docs"])
    assert len(_packed(train_docs[:-1], eos)) < 8192 <= len(_packed(train_docs, eos))
    assert np.asarray(pool.train).ravel().tolist() == _packed(train_docs, eos)[:8192]

    n_scanned, val_counts = m["counts"]["eval_docs"]["docs_scanned"], m["counts"]["stream_val"]
    held = read(data.eval_files[0], n_scanned + val_counts["docs_scanned"])
    long = [i for i, ids in enumerate(held) if len(ids) >= 384]  # no copies among them (checked below)
    assert len(long) == 8 + 12 and long[7] == n_scanned - 1 and long[-1] == len(held) - 1
    assert [e["index"] for e in m["eval_doc_meta"]] == long[:8]
    assert [e["n_tokens"] for e in m["eval_doc_meta"]] == [len(held[i]) for i in long[:8]]
    assert pool.eval_docs.tolist() == [held[i][:384] for i in long[:8]]
    # stream_val: the first 128 tokens of each of the next 12 documents with at least 384 tokens
    assert [e["index"] for e in m["stream_val_doc_meta"]] == long[8:]
    assert [e["n_tokens"] for e in m["stream_val_doc_meta"]] == [len(held[i]) for i in long[8:]]
    assert pool.stream_val.tolist() == [held[i][:128] for i in long[8:]]
    assert (val_counts["first_doc"]["index"], val_counts["last_doc"]["index"]) == (long[8], long[-1])
    assert val_counts["tokens_scanned"] == sum(len(ids) for ids in held[n_scanned:])
    # separation, compared here on whole documents: none of the held-out documents read is a copy
    trained = {tuple(ids) for ids in train_docs if ids}
    assert not [i for i, ids in enumerate(held) if tuple(ids) in trained]
    assert len({tuple(held[i]) for i in long}) == len(long)
    assert m["text_separation"]["ignored"] == [] and summary["text_separation"] == m["text_separation"]
    assert m["text_separation"]["train_token_sequences"] == len(trained)
    assert m["text_separation"]["heldout_docs_checked"] == len(held)
    subsets = {"ArXiv", "DM Mathematics", "Enron Emails", "EuroParl", "FreeLaw", "Github", "Gutenberg (PG-19)",
               "HackerNews", "NIH ExPorter", "PhilPapers", "Pile-CC", "PubMed Abstracts", "PubMed Central",
               "StackExchange", "USPTO Backgrounds", "Ubuntu IRC", "Wikipedia (en)"}
    assert set(m["eval_subset_histogram"]) <= subsets and set(m["stream_val_subset_histogram"]) <= subsets
    assert m["eval_train_overlap"] == D.eval_train_overlap(pool.train, pool.eval_docs)
    assert summary["eval_train_overlap"]["n_docs_with_shared_run"] == m["eval_train_overlap"]["n_docs_with_shared_run"]

    again = D.run_prepare_data(cfg, tmp_path)
    assert again["built"] is False and again["counts"] == summary["counts"]
