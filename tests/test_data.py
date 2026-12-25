"""Token pools: reading dataset files, packing with separators, selecting evaluation documents.

The hermetic tests write small dataset files with documents of known lengths, replace the
function that resolves a dataset file to a local path, and compare every pool with a
brute-force packing done here.  Token ids are unique per (file, document, position), so a
pool row shows which documents it came from; the tests of the separation of training and
measured text plant exact copies instead.
"""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from conftest import make_pool
from dauerfeuer import data as D
from dauerfeuer.config import ArmSpec, ConfigError, DataCfg, ExperimentCfg, ModelCfg, load_config
from dauerfeuer.paths import DATA_ROOT_ENV
from dauerfeuer.pool import TokenPool
from dauerfeuer.session import data_tag
from dauerfeuer.utils import read_json

CONFIGS = Path(__file__).resolve().parent.parent / "configs"
EOS, SEP_ALT = 0, 1
SUBSETS = ["Wiki", "Code", "Law"]

# document lengths in tokens, in file order
TRAIN_A = [5, 0, 13, 7, 30, 2, 9]  # packed: 73 tokens
TRAIN_B = [11, 4, 21, 6]  # packed: 46 tokens
HELD_A = [3, 16, 9, 40, 15, 22, 5]  # 110 tokens; at least 16 tokens: documents 1, 3, 5
HELD_B = [8, 17, 2, 31, 12, 0, 26, 19, 7]  # at least 16 tokens: documents 1, 3, 6, 7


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

    def add_docs(self, name: str, docs: list[list[int]]) -> None:
        """A file whose documents are exactly the given token ids (copies can be planted)."""
        _write(self.root / name, [{"text": " ".join(f"t{i}" for i in ids), "meta": {"pile_set_name": "Wiki"}}
                                  for ids in docs])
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
                stream_val_seqs=9, eval_docs=4, eval_min_tokens=16, eval_offsets=[0, 4, 8])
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

    # stream_val: ALL documents after the last evaluation document (short and empty ones too)
    after = [ids for _, _, ids in held[long[-1] + 1:]]
    assert [len(ids) for ids in after] == [2, 31, 12, 0, 26, 19, 7]
    assert pool.stream_val.shape == (9, 8) and pool.stream_val.dtype == np.int32
    assert np.array_equal(pool.stream_val, np.array(_packed(after)[:72]).reshape(9, 8))
    assert pool.stream_val[0].tolist() == [40002000, 40002001, EOS, 40003000, 40003001, 40003002, 40003003,
                                           40003004]

    # counts of documents and tokens consumed per part
    counts = pool.manifest["counts"]
    assert counts["train"] == {"docs": 10, "tokens": 104, "seqs": 13, "seqs_requested": 13, "short": False,
                               "first_doc": {"file": "train_a.jsonl.zst", "index": 0},
                               "last_doc": {"file": "train_b.jsonl", "index": 2}}
    assert counts["eval_docs"] == {"docs": 4, "tokens": 64, "docs_scanned": 9, "tokens_scanned": 110 + 8 + 17}
    assert counts["stream_val"] == {"docs": 5, "tokens": 72, "seqs": 9, "seqs_requested": 9, "short": False,
                                    "first_doc": {"file": "held_b.jsonl.zst", "index": 2},
                                    "last_doc": {"file": "held_b.jsonl.zst", "index": 6}}
    # no document occurs twice: nothing is passed over. 10 training documents, one of them empty;
    # 9 held-out documents scanned for the evaluation documents and 5 for the stream
    separation = pool.manifest["text_separation"]
    assert separation["ignored"] == [] and "identical" in separation["rule"]
    assert (separation["train_token_sequences"], separation["heldout_docs_checked"]) == (9, 14)


def test_heldout_stream_and_evaluation_documents_are_disjoint(source, tmp_path):
    pool = D.prepare_pool(_cfg(), FakeTokenizer(), tmp_path / "pool")
    eval_tokens = set()  # every token of every evaluation document, not only the stored prefix
    for m in pool.manifest["eval_doc_meta"]:
        eval_tokens.update(source.docs[m["file"]][m["index"]])
    stream_tokens = set(pool.stream_val.ravel().tolist()) - {EOS}
    train_tokens = set(np.asarray(pool.train).ravel().tolist()) - {EOS}
    assert not stream_tokens & eval_tokens
    assert not train_tokens & (eval_tokens | stream_tokens)
    # the stream holds nothing from documents at or before the last evaluation document ...
    assert min(stream_tokens) >= 40002000
    # ... and consists of exactly the documents that follow it (document 5 is empty)
    assert {t // 1000 for t in stream_tokens} == {40002, 40003, 40004, 40006}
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
    [],  # 5: empty like COPY_TRAIN[2]: no copy, it gives its separator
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


@pytest.mark.parametrize("train_tokens, eval_index, stream_index, ignored", [
    # pool of 40 tokens: T[0], T[1], T[2] and the first 14 tokens of T[3]
    (40, [1, 2, 4], [5, 7, 9, 10, 11, 12, 14],
     [(0, "train"), (3, "eval_docs"), (6, "train"), (8, "eval_docs"), (13, "train")]),
    # pool of 56 tokens: T[4] is in it too, so held-out document 2 is no evaluation document and the
    # third one is found only at document 11
    (56, [1, 4, 11], [12, 14],
     [(0, "train"), (2, "train"), (3, "eval_docs"), (6, "train"), (8, "eval_docs"), (13, "train")]),
])
def test_copies_of_training_and_evaluation_documents_are_not_measured(source, tmp_path, train_tokens,
                                                                      eval_index, stream_index, ignored):
    """Planted exact copies.  Expected by hand: a held-out document with the tokens of a
    document of the training pool, or of an evaluation document before it, is used nowhere;
    everything else is selected and packed as if those documents were not in the file."""
    source.add_docs("copies_train.jsonl", COPY_TRAIN)
    source.add_docs("copies_held.jsonl.zst", COPY_HELD)
    n_stream = sum(len(COPY_HELD[i]) + 1 for i in stream_index) // 8
    cfg = _cfg(train_files=["copies_train.jsonl"], eval_files=["copies_held.jsonl.zst"],
               train_tokens=train_tokens, eval_docs=3, stream_val_seqs=n_stream)
    pool = D.prepare_pool(cfg, FakeTokenizer(), tmp_path / "pool")
    m = pool.manifest

    assert np.asarray(pool.train).ravel().tolist() == _packed(COPY_TRAIN)[:train_tokens]
    in_pool = 4 if train_tokens == 40 else 5
    assert m["counts"]["train"]["docs"] == in_pool
    assert pool.eval_docs.tolist() == [COPY_HELD[i][:16] for i in eval_index]
    assert [e["index"] for e in m["eval_doc_meta"]] == eval_index
    stream = _packed([COPY_HELD[i] for i in stream_index])
    assert n_stream * 8 <= len(stream) < n_stream * 8 + 8  # the last document is needed to fill the stream
    assert pool.stream_val.ravel().tolist() == stream[: n_stream * 8]

    separation = m["text_separation"]
    assert separation["ignored"] == [
        {"file": "copies_held.jsonl.zst", "index": i, "n_tokens": len(COPY_HELD[i]), "copy_of": origin}
        for i, origin in ignored]
    assert separation["train_token_sequences"] == in_pool - 1  # the empty document is not compared
    assert separation["heldout_docs_checked"] == 15
    # the documents scanned for the evaluation documents include the ones passed over
    assert m["counts"]["eval_docs"] == {
        "docs": 3, "tokens": 48, "docs_scanned": eval_index[-1] + 1,
        "tokens_scanned": sum(len(ids) for ids in COPY_HELD[: eval_index[-1] + 1])}
    assert m["counts"]["stream_val"]["docs"] == len(stream_index)
    assert m["counts"]["stream_val"]["first_doc"] == {"file": "copies_held.jsonl.zst", "index": stream_index[0]}
    assert m["counts"]["stream_val"]["last_doc"] == {"file": "copies_held.jsonl.zst", "index": 14}

    # the guarantee itself, checked on whole documents without the manifest
    trained = {tuple(ids) for ids in COPY_TRAIN[:in_pool] if ids}
    measured = [tuple(COPY_HELD[i]) for i in eval_index + stream_index]
    assert not trained & set(measured)
    assert len(set(measured[:3])) == 3 and not set(measured[:3]) & set(measured[3:])


def test_copies_do_not_count_as_evaluation_documents(source, tmp_path):
    """With the copies passed over, the planted file has only 4 documents of at least 16 tokens."""
    source.add_docs("copies_train.jsonl", COPY_TRAIN)
    source.add_docs("copies_held.jsonl.zst", COPY_HELD)
    kw = dict(train_files=["copies_train.jsonl"], eval_files=["copies_held.jsonl.zst"], train_tokens=40,
              stream_val_seqs=1)
    with pytest.raises(D.DataError, match=r"only 4 of 5 documents .*15 documents scanned, 5 of them passed over"):
        D.prepare_pool(_cfg(eval_docs=5, **kw), FakeTokenizer(), tmp_path / "pool5")
    pool = D.prepare_pool(_cfg(eval_docs=4, **kw), FakeTokenizer(), tmp_path / "pool4")
    assert [e["index"] for e in pool.manifest["eval_doc_meta"]] == [1, 2, 4, 11]
    assert pool.stream_val.ravel().tolist() == _packed([COPY_HELD[12]])[:8]  # the stream starts after them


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
    payload = {"data": dataclasses.asdict(cfg.data), "tokenizer": "fake/tokenizer"}
    assert m["fingerprint"] == hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    assert {"git", "python", "torch", "time_utc"} <= set(m["provenance"])
    sizes = (m["seq_len"], m["n_train_seqs"], m["n_stream_val_seqs"], m["n_eval_docs"], m["eval_len"])
    assert sizes == (8, 13, 9, 4, 16)
    assert set(m) == {"dataset", "revision", "train_files", "eval_files", "streaming", "files", "tokenizer",
                      "vocab_size", "separator_id", "separator_token", "counts", "eval_doc_meta",
                      "eval_subset_histogram", "text_separation", "fingerprint", "provenance", "seq_len",
                      "n_train_seqs", "n_stream_val_seqs", "n_eval_docs", "eval_len", "content_sha256"}
    assert set(m["text_separation"]) == {"rule", "train_token_sequences", "heldout_docs_checked", "ignored"}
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
    held_lengths = [2] * 300 + [16] + [2] * 2 + [20] + [1] * 400
    source.add("many_held.jsonl.zst", 5, held_lengths, frames=3)
    cfg = _cfg(train_files=["many_train.jsonl"], eval_files=["many_held.jsonl.zst"], train_tokens=8 * 250,
               eval_docs=2, stream_val_seqs=4)
    tokenizer = FakeTokenizer()
    pool = D.prepare_pool(cfg, tokenizer, tmp_path / "pool")
    train_stream = _packed(source.docs["many_train.jsonl"])
    assert np.array_equal(np.asarray(pool.train), np.array(train_stream[:2000]).reshape(250, 8))
    assert pool.manifest["counts"]["train"]["docs"] == 500  # 4 tokens per document
    assert [m["index"] for m in pool.manifest["eval_doc_meta"]] == [300, 303]
    held_stream = _packed(source.docs["many_held.jsonl.zst"][304:])
    assert np.array_equal(pool.stream_val, np.array(held_stream[:32]).reshape(4, 8))
    assert pool.manifest["counts"]["stream_val"]["docs"] == 16  # 2 tokens per document
    assert pool.manifest["counts"]["eval_docs"]["docs_scanned"] == 304
    # train: 500 documents = 2 batches of 256; held-out: document 319 is in the second batch
    assert tokenizer.batch_sizes == [256, 256, 256, 256]
    progress = [line for line in capsys.readouterr().out.splitlines() if "train:" in line and "M tokens" in line]
    assert len(progress) == 4  # at 500, 1000, 1500 and 2000 tokens


# ---------------------------------------------------------------------------- separator
def test_configured_separator_token_is_used(source, tmp_path):
    cfg = _cfg(separator_token="<sep>")
    pool = D.prepare_pool(cfg, FakeTokenizer(eos_token_id=None), tmp_path / "pool")  # EOS is not needed
    stream = _packed(source.docs["train_a.jsonl.zst"] + source.docs["train_b.jsonl"], sep=SEP_ALT)
    assert np.array_equal(np.asarray(pool.train), np.array(stream[:104]).reshape(13, 8))
    assert EOS not in pool.train and EOS not in pool.stream_val
    assert int((pool.stream_val == SEP_ALT).sum()) == 4  # after documents 2, 3, 4 and the empty document 5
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
    # held-out stream: 104 packed tokens follow the last evaluation document
    with pytest.raises(D.DataError, match="stream_val: the source is exhausted after 7 documents / 104 tokens"):
        D.prepare_pool(_cfg(stream_val_seqs=14), FakeTokenizer(), tmp_path / "a")
    pool = D.prepare_pool(_cfg(stream_val_seqs=14, allow_short=True), FakeTokenizer(), tmp_path / "b")
    assert pool.stream_val.shape == (13, 8)
    assert pool.manifest["counts"]["stream_val"]["short"] is True
    assert pool.manifest["counts"]["stream_val"]["seqs_requested"] == 14
    assert np.array_equal(pool.stream_val, np.array(_packed(source.docs["held_b.jsonl.zst"][2:])).reshape(13, 8))

    # evaluation documents: 7 documents have 16 tokens or more; fewer than requested is always an error
    for allow_short in (False, True):
        with pytest.raises(D.DataError, match="only 7 of 8 documents with at least 16 tokens"):
            D.prepare_pool(_cfg(eval_docs=8, allow_short=allow_short), FakeTokenizer(), tmp_path / f"c{allow_short}")
    # too little follows the last evaluation document: document 6 of held_a (5 tokens + EOS)
    only_a = dict(eval_files=["held_a.jsonl"], eval_docs=3, stream_val_seqs=1)
    with pytest.raises(D.DataError, match="stream_val: the source is exhausted after 1 documents / 6 tokens"):
        D.prepare_pool(_cfg(**only_a), FakeTokenizer(), tmp_path / "d")
    with pytest.raises(D.DataError, match="stream_val: the source holds only 6 tokens, less than one sequence of 8"):
        D.prepare_pool(_cfg(allow_short=True, **only_a), FakeTokenizer(), tmp_path / "e")
    # nothing follows it at all
    source.add("held_c.jsonl", 9, [4, 16])
    last = dict(eval_files=["held_c.jsonl"], eval_docs=1, stream_val_seqs=1)
    with pytest.raises(D.DataError, match="stream_val: the source is exhausted after 0 documents / 0 tokens"):
        D.prepare_pool(_cfg(**last), FakeTokenizer(), tmp_path / "f")
    with pytest.raises(D.DataError, match="stream_val: the source holds only 0 tokens"):
        D.prepare_pool(_cfg(allow_short=True, **last), FakeTokenizer(), tmp_path / "g")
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
    for other in (_cfg(stream_val_seqs=3), _cfg(model="other/tokenizer")):
        with pytest.raises(RuntimeError, match="another fingerprint"):
            D.prepare_pool(other, FakeTokenizer(), pool_dir)
    assert TokenPool.load(pool_dir).manifest == first.manifest  # untouched
    rebuilt = D.prepare_pool(_cfg(stream_val_seqs=3), FakeTokenizer(), pool_dir, force=True)
    assert rebuilt.stream_val.shape == (3, 8) and np.array_equal(rebuilt.stream_val, first.stream_val[:3])
    assert rebuilt.manifest["fingerprint"] == D.pool_fingerprint(_cfg(stream_val_seqs=3))
    with pytest.raises(RuntimeError, match="another fingerprint"):
        D.prepare_pool(_cfg(), FakeTokenizer(), pool_dir)

    foreign = tmp_path / "foreign"  # a pool that was not written by prepare_pool has no fingerprint
    make_pool().save(foreign)
    with pytest.raises(RuntimeError, match="another fingerprint"):
        D.prepare_pool(_cfg(), FakeTokenizer(), foreign)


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
SAME_TAG_OTHER_DATA = [dict(eval_docs=3), dict(eval_min_tokens=24, eval_offsets=[0, 16]), dict(stream_val_seqs=3),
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
    assert (built.n_train, built.stream_val.shape[0], built.eval_docs.shape) == (13, 9, (4, 16))
    for name, array in (("stream_val.npy", built.stream_val[:-1]), ("eval_docs.npy", built.eval_docs[:, :-1]),
                        ("eval_docs.npy", built.eval_docs[:-1]), ("stream_val.npy", built.stream_val[:, :-1])):
        kept = np.load(pool_dir / name)
        np.save(pool_dir / name, array)
        with pytest.raises(D.DataError, match=r"do not fit .* expected train \(13, 8\), stream_val \(9, 8\), "
                                              r"eval_docs \(4, 16\)"):
            D.load_pool(cfg, pool_dir)
        np.save(pool_dir / name, kept)
    D.load_pool(cfg, pool_dir)
    # a short pool fits only a config that allows it: 14 of 20 training sequences
    short = _cfg(train_tokens=8 * 20, allow_short=True)
    D.prepare_pool(short, FakeTokenizer(), tmp_path / "short")
    assert D.load_pool(short, tmp_path / "short").n_train == 14


@pytest.mark.xfail(raises=pytest.fail.Exception, strict=False,
                   reason="dauerfeuer/session.py (shared, not of this package) loads the pool without "
                          "data.load_pool; see the report of the data package, shared-file requests")
def test_open_session_refuses_a_pool_of_other_data_settings(source, tmp_path, monkeypatch):
    """Finding F1 of the wave-1 review, end to end: the pool of config A must not be used for
    config B of the same pool directory.  prepare-data refuses B; the stages (open_session,
    and run-all, which skips prepare-data when a pool exists) must refuse it too."""
    from dauerfeuer.session import open_session

    monkeypatch.setattr(D, "load_tokenizer", lambda name, revision: FakeTokenizer())
    a, b = _cfg(), _cfg(eval_docs=3, separator_token="<sep>", revision="rev2")
    b.name = "other"
    assert data_tag(a) == data_tag(b)
    D.run_prepare_data(a, tmp_path / "out")
    with pytest.raises(RuntimeError, match="another fingerprint"):
        D.run_prepare_data(b, tmp_path / "out")
    with pytest.raises(RuntimeError, match="another fingerprint"):
        open_session(b, tmp_path / "out", need_model=False)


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
            summary["eval_len"]) == (8, 13, 9, 4, 16)
    assert summary["counts"] == pool.manifest["counts"] and summary["counts"]["train"]["docs"] == 10
    assert summary["fingerprint"] == D.pool_fingerprint(cfg)
    assert summary["eval_subset_histogram"] == {"": 2, "Code": 2} and summary["seconds"] >= 0
    assert summary["text_separation"] == pool.manifest["text_separation"]
    assert set(summary) == {"pool_dir", "built", "fingerprint", "seq_len", "n_train_seqs", "n_stream_val_seqs",
                            "n_eval_docs", "eval_len", "counts", "eval_subset_histogram", "text_separation",
                            "seconds"}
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
    tagged = _cfg(stream_val_seqs=3, tag=data_tag(cfg))
    with pytest.raises(RuntimeError, match="another fingerprint"):
        D.run_prepare_data(tagged, tmp_path / "out")

    # the data root can be moved off the output root
    monkeypatch.setenv(DATA_ROOT_ENV, str(tmp_path / "elsewhere"))
    moved = D.run_prepare_data(cfg, tmp_path / "out")
    assert moved["built"] is True and moved["pool_dir"] == str(tmp_path / "elsewhere" / data_tag(cfg))
    assert np.array_equal(TokenPool.load(moved["pool_dir"]).train, pool.train)


# ---------------------------------------------------------------------------- the real dataset
@pytest.mark.network
def test_smoke_config_streams_the_real_dataset(tmp_path, monkeypatch):
    """``run_prepare_data`` with the smoke config (streaming): requested sizes, and every part
    equals a brute-force packing of an independent read of the same documents."""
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
    held = read(data.eval_files[0], n_scanned + val_counts["docs"])
    long = [i for i, ids in enumerate(held) if len(ids) >= 384][:8]
    assert long[-1] == n_scanned - 1 and [e["index"] for e in m["eval_doc_meta"]] == long
    assert [e["n_tokens"] for e in m["eval_doc_meta"]] == [len(held[i]) for i in long]
    assert pool.eval_docs.tolist() == [held[i][:384] for i in long]
    assert pool.stream_val.ravel().tolist() == _packed(held[n_scanned:], eos)[: 12 * 128]
    assert val_counts["first_doc"]["index"] == n_scanned
    # separation, compared here on whole documents: none of the held-out documents read is a copy
    trained = {tuple(ids) for ids in train_docs if ids}
    assert not [i for i, ids in enumerate(held) if tuple(ids) in trained]
    assert m["text_separation"]["ignored"] == [] and summary["text_separation"] == m["text_separation"]
    assert m["text_separation"]["train_token_sequences"] == len(trained)
    assert m["text_separation"]["heldout_docs_checked"] == len(held)
    assert set(m["eval_subset_histogram"]) <= {
        "ArXiv", "DM Mathematics", "Enron Emails", "EuroParl", "FreeLaw", "Github", "Gutenberg (PG-19)",
        "HackerNews", "NIH ExPorter", "PhilPapers", "Pile-CC", "PubMed Abstracts", "PubMed Central",
        "StackExchange", "USPTO Backgrounds", "Ubuntu IRC", "Wikipedia (en)"}

    again = D.run_prepare_data(cfg, tmp_path)
    assert again["built"] is False and again["counts"] == summary["counts"]
