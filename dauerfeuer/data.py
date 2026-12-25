"""Token pools from the files of one Hugging Face dataset (``pool.py`` describes the parts).

Reading
    A dataset file is ``.jsonl.zst`` (zstandard frames, one JSON object per line), ``.jsonl``
    or ``.parquet``.  It is either downloaded once into the Hugging Face cache and read from
    disk, or (``data.streaming``) read over HTTP only as far as needed.

Tokenising
    ``tokenizer(texts, add_special_tokens=False)`` on batches of whole documents: nothing is
    truncated and no BOS token is added.

The three parts
    A *packed stream* is the concatenation of ``document tokens + [separator]`` over
    consecutive documents, cut into consecutive sequences of ``seq_len`` tokens.  Sequences
    therefore start anywhere inside a document, and a document without tokens contributes
    only its separator.

    ``train``       packed stream of the documents of ``data.train_files`` (in order, from the
                    first document on) until ``train_tokens // seq_len`` sequences are full;
    ``eval_docs``   the first ``data.eval_docs`` documents of ``data.eval_files`` (file order)
                    that have at least ``eval_min_tokens`` tokens; of each, the first
                    ``eval_min_tokens`` tokens are stored (no separator, no BOS);
    ``stream_val``  the next ``data.stream_val_seqs`` documents of the same files after the
                    last evaluation document that have at least ``eval_min_tokens`` tokens
                    (the same selection rule); of each, the first ``seq_len`` tokens are
                    stored, one sequence per document (no separator, no BOS, no packing).
                    Every stream document therefore has the same weight, and every sequence
                    starts at a document start, like the primary window of the evaluation
                    documents.  (``eval_min_tokens >= seq_len`` is required.)

Separation
    The text the neurons are trained on must not be the text they are measured on.  The file
    lists of the two must not share a file, and a held-out document is not used at all (neither
    as evaluation document nor in ``stream_val``) if its token sequence is identical to that
    of a document of the training pool, of an evaluation document selected before it or of a
    ``stream_val`` document selected before it.  Documents without tokens are exempt (they
    have no text).  Only exact copies of whole documents are passed over; near-duplicates and
    shared passages are not, nor a document that only begins like an earlier one (so two
    stored rows can be equal).  Which evaluation documents share a run of tokens with the
    training stream is recorded, not acted on (:func:`eval_train_overlap`).

The manifest stored with the pool says exactly which documents went where, which were left out
as copies (``text_separation``) and which evaluation documents share a run of at least 50 tokens
with the training stream (``eval_train_overlap``).

Format version
    ``POOL_FORMAT_VERSION`` is part of the fingerprint and of the manifest, so that a pool whose
    parts were built by another version of this module is refused like a pool of other data
    settings.

Using a stored pool
    The pool directory (``session.data_tag``) encodes neither every data setting nor the pool
    format, so a pool of other data settings, or one that an older version of this module left
    there, can sit where a config looks for its pool.  A reader must not take whatever pool sits
    there: :func:`load_pool` (or :func:`check_pool`) refuses a pool whose fingerprint is not that
    of the config; ``TokenPool.load`` checks nothing.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import itertools
import json
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Callable, Iterator

import numpy as np

from .config import ConfigError, DataCfg, ExperimentCfg
from .paths import RunPaths
from .pool import EVAL_DOCS_FILE, MANIFEST_FILE, STREAM_VAL_FILE, TRAIN_FILE, TokenPool
from .session import data_tag
from .utils import log, provenance, read_json, sha256_file, sha256_text

FILE_FORMATS = (".jsonl.zst", ".jsonl", ".parquet")
TOKENIZE_BATCH_DOCS = 256  # documents per tokenizer call
READ_BYTES = 1 << 18  # bytes requested from a (compressed) file per read
LOG_EVERY_TOKENS = 5_000_000  # progress line of the training stream
TRAIN_PARTIAL_FILE = TRAIN_FILE + ".partial"  # the training stream while it is being written
# How the parts are built from the source; part of the fingerprint (key "format") and stored in
# the manifest (format_version).  1: stream_val packed from ALL documents after the last
# evaluation document.  2: stream_val = the first seq_len tokens of each of the next
# stream_val_seqs documents with at least eval_min_tokens tokens (module docstring); the manifest
# also records the stream documents and eval_train_overlap.
POOL_FORMAT_VERSION = 2
OVERLAP_NGRAM = 50  # run length (tokens) of the overlap record of the manifest
OVERLAP_CHUNK_TOKENS = 1 << 22  # training tokens hashed at once by eval_train_overlap


class DataError(RuntimeError):
    """The data source is malformed, unreachable or too small for the configured pool."""


# ---------------------------------------------------------------------------- dataset files
def resolve_file(dataset: str, filename: str, revision: str | None) -> Path:
    """Local path of one dataset file (downloaded into the Hugging Face cache if missing)."""
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(dataset, filename, repo_type="dataset", revision=revision))


def open_remote(dataset: str, filename: str, revision: str | None) -> BinaryIO:
    """Binary file object that reads one dataset file over HTTP (no complete download)."""
    from huggingface_hub import HfFileSystem

    repo = f"datasets/{dataset}@{revision}" if revision else f"datasets/{dataset}"
    return HfFileSystem().open(f"{repo}/{filename}", "rb")


def _file_format(filename: str) -> str:
    for extension in FILE_FORMATS:
        if filename.endswith(extension):
            return extension
    raise ConfigError(f"unsupported dataset file {filename!r} (supported: {', '.join(FILE_FORMATS)})")


def _raw_chunks(raw: BinaryIO) -> Iterator[bytes]:
    while True:
        block = raw.read(READ_BYTES)
        if not block:
            return
        yield block


class _RemoteFile:
    """A dataset file read over HTTP whose transfer errors become ``DataError(hint ...)``.

    The wrapped file object only transfers bytes and does not look at them, so whatever its
    ``read``, ``seek`` or ``tell`` raises is a problem of the transfer (HTTP status, connection,
    timeout), whatever exception type the HTTP client uses for it.  Damaged content (corrupt
    zstd data, invalid JSON, unreadable parquet) is detected by the readers that decode the
    bytes and is never reported as a transfer problem."""

    def __init__(self, raw: BinaryIO, hint: str) -> None:
        self._raw = raw
        self._hint = hint

    def _transfer(self, method: str, *args: Any) -> Any:
        try:
            return getattr(self._raw, method)(*args)
        except Exception as exc:
            raise DataError(f"{self._hint} [{type(exc).__name__}: {exc}]") from exc

    def read(self, size: int = -1) -> bytes:
        return self._transfer("read", size)

    def seek(self, offset: int, whence: int = 0) -> int:
        return self._transfer("seek", offset, whence)

    def tell(self) -> int:
        return self._transfer("tell")

    @property
    def closed(self) -> bool:
        return bool(getattr(self._raw, "closed", False))

    def close(self) -> None:
        self._raw.close()

    def __enter__(self) -> "_RemoteFile":
        self._raw.__enter__()
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self._raw.__exit__(*exc_info)


def _zstd_chunks(raw: BinaryIO, where: str) -> Iterator[bytes]:
    """Decompressed content of a file that consists of one or more complete zstd frames.

    ``ZstdDecompressor.stream_reader`` reports a normal end of file when its input stops in
    the middle of a frame; here a truncated file or download raises ``DataError`` instead.
    Damaged data inside a frame (``zstandard.ZstdError``, e.g. a failed content checksum) is
    a ``DataError`` as well."""
    import zstandard

    context = zstandard.ZstdDecompressor()
    frame = None  # decompressor of the frame being read; None between frames
    for block in _raw_chunks(raw):
        while block:
            if frame is None:
                frame = context.decompressobj()
            try:
                out = frame.decompress(block)
            except zstandard.ZstdError as exc:
                raise DataError(f"{where}: corrupt zstd data ({exc})") from exc
            if frame.eof:
                block, frame = frame.unused_data, None
            else:
                block = b""
            if out:
                yield out
    if frame is not None:
        raise DataError(f"{where}: the zstd stream ends inside a frame (truncated file or download)")


def _lines(chunks: Iterator[bytes]) -> Iterator[bytes]:
    """Split a byte stream at ``\\n``; the last line may lack the terminator."""
    tail = b""
    for chunk in chunks:
        parts = (tail + chunk).split(b"\n")
        tail = parts.pop()
        yield from parts
    if tail:
        yield tail


def _document(record: Any, text_column: str, where: str) -> tuple[str, str]:
    """``(text, subset_name)`` of one record; the subset is ``meta["pile_set_name"]`` if that
    is a string, else ``""`` (no ``meta``, no name in it, or a name that is not a string)."""
    if not isinstance(record, dict) or not isinstance(record.get(text_column), str):
        raise DataError(f"{where}: expected a record with a string in column {text_column!r}")
    meta = record.get("meta")
    subset = meta.get("pile_set_name") if isinstance(meta, dict) else None
    return record[text_column], subset if isinstance(subset, str) else ""


def _read_jsonl(chunks: Iterator[bytes], text_column: str, where: str) -> Iterator[tuple[str, str]]:
    for number, line in enumerate(_lines(chunks), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError as exc:
            raise DataError(f"{where}: line {number} is not valid JSON ({exc})") from exc
        yield _document(record, text_column, f"{where}: line {number}")


def _read_parquet(raw: BinaryIO, text_column: str, where: str) -> Iterator[tuple[str, str]]:
    """Records of a parquet file.  pyarrow reports damaged content as ``ArrowException`` or as
    a plain ``OSError`` (e.g. a page header that cannot be deserialised); both become
    ``DataError``.  Transfer errors of a remote file arrive here already as ``DataError``
    (:class:`_RemoteFile`) and pass unchanged."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    try:
        table = pq.ParquetFile(raw)
        names = table.schema_arrow.names
        if text_column not in names:
            raise DataError(f"{where}: no column {text_column!r} (columns: {names})")
        columns = [text_column] + (["meta"] if "meta" in names and text_column != "meta" else [])
        row = 0
        for batch in table.iter_batches(batch_size=TOKENIZE_BATCH_DOCS, columns=columns):  # row group by row group
            for record in batch.to_pylist():
                row += 1
                yield _document(record, text_column, f"{where}: row {row}")
    except DataError:
        raise
    except (pa.ArrowException, OSError) as exc:
        raise DataError(f"{where}: unreadable parquet data ({type(exc).__name__}: {exc})") from exc


def iter_documents(dataset: str, filename: str, revision: str | None, text_column: str,
                   streaming: bool) -> Iterator[tuple[str, str]]:
    """Yield (text, subset_name) of every document of one dataset file, in file order.

    ``streaming=False`` downloads the file into the Hugging Face cache (once) and reads the
    local copy; ``streaming=True`` reads it over HTTP, so that a consumer that stops early
    transfers only the beginning of the file.  ``subset_name`` is ``meta["pile_set_name"]``
    of the record if that is a string, else ``""``.  Blank lines of a JSON-lines file are not
    documents.  Nothing is read before the first item is requested.

    Errors: ``DataError`` for damaged content (corrupt zstd data, truncated zstd stream,
    invalid JSON, unreadable parquet, a record without the text column) and, when streaming,
    for a failed transfer; only the latter names the remedy ``streaming: false``."""
    file_format = _file_format(filename)
    where = f"{dataset}/{filename}" + (f"@{revision}" if revision else "")
    hint = (f"cannot read {filename!r} of dataset {dataset!r} (revision {revision}) over HTTP; "
            "set `streaming: false` in the data section of the config to download the file instead")
    if streaming:
        try:
            raw: Any = _RemoteFile(open_remote(dataset, filename, revision), hint)
        except Exception as exc:
            raise DataError(f"{hint} [{type(exc).__name__}: {exc}]") from exc
    else:
        raw = open(resolve_file(dataset, filename, revision), "rb")
    with raw:
        if file_format == ".parquet":
            yield from _read_parquet(raw, text_column, where)
        else:
            chunks = _zstd_chunks(raw, where) if file_format == ".jsonl.zst" else _raw_chunks(raw)
            yield from _read_jsonl(chunks, text_column, where)


# ---------------------------------------------------------------------------- tokens
@dataclass
class _Doc:
    file: str  # dataset file the document comes from
    index: int  # 0-based position of the document in that file
    subset: str
    ids: np.ndarray  # [n_tokens] int32, no special tokens


def _token_array(ids: Any, vocab_size: int, where: str) -> np.ndarray:
    arr = np.asarray(ids, dtype=np.int64)
    if arr.ndim != 1:
        raise DataError(f"{where}: the tokenizer returned ids of shape {arr.shape}, expected one flat list")
    if arr.size and (int(arr.min()) < 0 or int(arr.max()) >= vocab_size):
        raise DataError(f"{where}: token ids {int(arr.min())}..{int(arr.max())} are outside [0, {vocab_size})")
    return arr.astype(np.int32)


def _token_key(ids: np.ndarray) -> bytes | None:
    """Identity of a document's token sequence (sha256 of its int32 values); ``None`` for a
    document without tokens, which has no text that could be a copy of another."""
    return hashlib.sha256(ids.tobytes()).digest() if ids.size else None


def _tokenized_documents(data: DataCfg, tokenizer: Any, files: list[str], vocab_size: int,
                         file_info: dict[str, dict]) -> Iterator[_Doc]:
    """Every document of ``files`` (in order) with its token ids, tokenised in batches of
    ``TOKENIZE_BATCH_DOCS`` whole documents.  A file is opened only when the consumer reaches
    it; for downloaded files its sha256 and size are entered into ``file_info`` first."""
    for filename in files:
        if not data.streaming:
            path = resolve_file(data.dataset, filename, data.revision)
            file_info[filename] = {"sha256": sha256_file(path), "size_bytes": path.stat().st_size}
            log(f"reading {filename} ({file_info[filename]['size_bytes']} bytes, "
                f"sha256 {file_info[filename]['sha256'][:12]})")
        else:
            log(f"streaming {filename}")
        documents = iter_documents(data.dataset, filename, data.revision, data.text_column, data.streaming)
        with contextlib.closing(documents):
            index = 0
            while True:
                batch = list(itertools.islice(documents, TOKENIZE_BATCH_DOCS))
                if not batch:
                    break
                encoded = tokenizer([text for text, _ in batch], add_special_tokens=False)["input_ids"]
                if len(encoded) != len(batch):
                    raise DataError(f"{filename}: the tokenizer returned {len(encoded)} id lists "
                                    f"for {len(batch)} documents")
                for (_, subset), ids in zip(batch, encoded):
                    yield _Doc(filename, index, subset,
                               _token_array(ids, vocab_size, f"{filename}: document {index}"))
                    index += 1


def separator(data: DataCfg, tokenizer: Any) -> tuple[int, str | None]:
    """``(id, token)`` of the separator that follows every document of a packed stream:
    ``data.separator_token`` if set (it must be one token of the vocabulary), else the
    tokenizer's EOS token."""
    vocab_size = len(tokenizer)
    if data.separator_token is not None:
        token = data.separator_token
        token_id = tokenizer.convert_tokens_to_ids(token)
        # tokenizers map unknown tokens to the id of their UNK token (or None): demand the round trip
        if (not isinstance(token_id, int) or not 0 <= token_id < vocab_size
                or tokenizer.convert_ids_to_tokens(token_id) != token):
            raise ConfigError(f"data.separator_token {token!r} is not a single token of the tokenizer's vocabulary")
        return token_id, token
    token_id = tokenizer.eos_token_id
    if token_id is None:
        raise ConfigError("the tokenizer has no EOS token: set data.separator_token")
    if not 0 <= int(token_id) < vocab_size:
        raise ConfigError(f"the tokenizer's EOS id {token_id} is outside its vocabulary of {vocab_size} tokens")
    return int(token_id), getattr(tokenizer, "eos_token", None)


class _PackedStream:
    """``document tokens + [separator]`` per document, cut off after ``limit`` tokens (the
    training stream; ``stream_val`` is not packed).

    ``sink`` receives the int32 pieces in order."""

    def __init__(self, limit: int, separator_id: int, sink: Callable[[np.ndarray], Any]) -> None:
        self.limit = limit
        self.separator_id = separator_id
        self.sink = sink
        self.tokens = 0  # tokens handed to the sink (document tokens and separators)
        self.docs = 0  # documents added (the last one is cut off where the stream is full)
        self.first_doc: dict | None = None  # position of the first / last document added
        self.last_doc: dict | None = None

    @property
    def full(self) -> bool:
        return self.tokens >= self.limit

    def add(self, doc: _Doc) -> None:
        assert not self.full, "packed stream is already full"
        piece = np.empty(doc.ids.size + 1, dtype=np.int32)
        piece[:-1] = doc.ids
        piece[-1] = self.separator_id
        piece = piece[: self.limit - self.tokens]
        self.sink(piece)
        self.tokens += int(piece.size)
        self.docs += 1
        self.last_doc = {"file": doc.file, "index": doc.index}
        if self.first_doc is None:
            self.first_doc = self.last_doc

    def n_sequences(self, seq_len: int, allow_short: bool, part: str) -> int:
        """Complete sequences of the finished stream.  If the source ran out before ``limit``
        tokens: error, unless ``allow_short`` and at least one sequence is complete."""
        n = self.tokens // seq_len
        if self.full:
            return n
        if not allow_short:
            raise DataError(f"{part}: the source is exhausted after {self.docs} documents / {self.tokens} "
                            f"tokens, but {self.limit} tokens are needed (use more files or a smaller "
                            "pool; data.allow_short accepts a smaller pool)")
        if n < 1:
            raise DataError(f"{part}: the source holds only {self.tokens} tokens, "
                            f"less than one sequence of {seq_len}")
        return n

    def counts(self, seq_len: int, n_seqs: int) -> dict:
        return {"docs": self.docs, "tokens": self.tokens, "seqs": n_seqs,
                "seqs_requested": self.limit // seq_len, "short": not self.full,
                "first_doc": self.first_doc, "last_doc": self.last_doc}


# ---------------------------------------------------------------------------- overlap record
def _ngram_multipliers(n: int) -> np.ndarray:
    """The ``n`` odd 64-bit multipliers of the n-gram hash, always the same
    (``np.random.default_rng(0)``)."""
    return np.random.default_rng(0).integers(0, 2**64, size=n, dtype=np.uint64) | np.uint64(1)


def _ngram_hashes(tokens: np.ndarray, mult: np.ndarray) -> np.ndarray:
    """``h[i] = sum_j tokens[i + j] * mult[j] mod 2**64`` for every start ``i`` of a complete
    n-gram (``n = len(mult)``); empty if there are fewer than ``n`` tokens."""
    n = mult.size
    m = tokens.size - n + 1
    if m <= 0:
        return np.empty(0, dtype=np.uint64)
    x = np.asarray(tokens).astype(np.uint64)  # uint64 arithmetic of arrays wraps around modulo 2**64
    h = x[:m] * mult[0]
    term = np.empty(m, dtype=np.uint64)
    for j in range(1, n):
        np.multiply(x[j:j + m], mult[j], out=term)
        h += term
    return h


def _flat_tokens(train: np.ndarray, start: int, stop: int) -> np.ndarray:
    """Tokens ``start:stop`` of the flat stream of ``train`` (``[n_seqs, seq_len]`` or flat),
    read from the rows that hold them only."""
    if train.ndim == 1:
        return np.asarray(train[start:stop])
    width = int(train.shape[1])
    first, last = start // width, -(-stop // width)
    rows = np.asarray(train[first:last]).reshape(-1)
    return rows[start - first * width: stop - first * width]


def _longest_true_run(mask: np.ndarray) -> int:
    edges = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return int((ends - starts).max()) if starts.size else 0


def eval_train_overlap(train: np.ndarray, eval_docs: np.ndarray, n: int = OVERLAP_NGRAM,
                       chunk_tokens: int = OVERLAP_CHUNK_TOKENS) -> dict:
    """Which evaluation documents share a run of at least ``n`` consecutive tokens with the
    training stream.  A record only: nothing is passed over because of it.

    ``train`` is the training stream, a ``[n_train, seq_len]`` int32 array or memmap whose rows
    are consecutive pieces of one packed stream (a run may cross a row border).  It is read in
    chunks of ``chunk_tokens`` tokens with ``n - 1`` tokens of overlap between consecutive
    chunks, so a run across a chunk border is found; only one chunk at a time is held as
    uint64.  ``eval_docs`` is ``[n_docs, eval_len]``; every row is a document of its own (no run
    crosses rows).

    Method: every n-gram ``t[i:i+n]`` gets the 64-bit hash ``h = sum_j t[i+j] * mult[j] mod
    2**64`` with odd random multipliers ``mult`` from ``np.random.default_rng(0)``.  The n-grams
    of every training chunk are looked up (``np.searchsorted``) among the sorted unique hashes of
    the n-grams of the evaluation documents.  A start position of an evaluation document is
    *shared* if the hash of its n-gram occurs in the training stream.  Equal n-grams have equal
    hashes, so no shared n-gram is missed, and a hash collision can only add a hit.  For two
    different n-grams the hashes agree with probability at most ``2**-(63 - v)`` over the
    multipliers, ``2**v`` the largest power of two that divides all their token differences
    (``v = 0`` for almost every pair): at these sizes (about 4e5 evaluation n-grams against 1e8
    training n-grams) the expected number of false hits is below 1e-5, far below one.

    Per document with at least one shared start: ``{"doc": row index, "longest_run": L,
    "shared_starts": k}``, ``k`` the number of shared start positions and ``L`` = (longest
    stretch of consecutive shared start positions) + ``n`` - 1.  Consecutive shared n-grams may
    come from different places of the training stream, so ``L`` is the longest stretch of the
    document covered by shared n-grams, not necessarily one passage of the training stream; two
    stretches of shared starts that are fewer than ``n`` positions apart are not joined.
    Documents without a shared n-gram are not listed.

    Returns ``{"ngram": n, "n_docs": n_docs, "n_docs_with_shared_run": number of listed
    documents, "docs": [...]}`` with ``docs`` in row order."""
    if n < 1 or chunk_tokens < 1:
        raise ValueError(f"eval_train_overlap: n ({n}) and chunk_tokens ({chunk_tokens}) must be >= 1")
    eval_docs = np.asarray(eval_docs)
    if eval_docs.ndim != 2 or train.ndim not in (1, 2):
        raise ValueError(f"eval_train_overlap: expected eval_docs [n_docs, eval_len] and train [n_train, seq_len], "
                         f"got shapes {eval_docs.shape} and {train.shape}")
    mult = _ngram_multipliers(n)
    doc_hashes = [_ngram_hashes(row, mult) for row in eval_docs]
    targets = np.unique(np.concatenate(doc_hashes)) if doc_hashes else np.empty(0, dtype=np.uint64)
    in_train = np.zeros(targets.size, dtype=bool)  # per target hash: occurs in the training stream
    total = int(train.size)
    if targets.size:
        for start in range(0, total - n + 1, chunk_tokens):  # n-grams starting at start ... start + chunk_tokens - 1
            hashes = _ngram_hashes(_flat_tokens(train, start, min(start + chunk_tokens + n - 1, total)), mult)
            where = np.searchsorted(targets, hashes)
            where[where == targets.size] = 0  # larger than every target: no match, any valid index
            found = targets[where] == hashes
            in_train[where[found]] = True
    docs = []
    for row, hashes in enumerate(doc_hashes):
        shared = in_train[np.searchsorted(targets, hashes)]
        if shared.any():
            docs.append({"doc": row, "longest_run": _longest_true_run(shared) + n - 1,
                         "shared_starts": int(shared.sum())})
    return {"ngram": n, "n_docs": int(eval_docs.shape[0]), "n_docs_with_shared_run": len(docs), "docs": docs}


# ---------------------------------------------------------------------------- pool
def pool_fingerprint(cfg: ExperimentCfg) -> str:
    """sha256 of the JSON of all ``DataCfg`` fields, the tokenizer name (``cfg.model.name``, the
    id the tokenizer is loaded by) and ``POOL_FORMAT_VERSION`` (key ``format``), so that a pool
    built by another version of this module is refused.  The model revision is not part of it."""
    payload = {"data": dataclasses.asdict(cfg.data), "tokenizer": cfg.model.name, "format": POOL_FORMAT_VERSION}
    return sha256_text(json.dumps(payload, sort_keys=True))


def _check_data_cfg(data: DataCfg) -> None:
    for key in ("train_files", "eval_files"):
        files = getattr(data, key)
        if not files:
            raise ConfigError(f"data.{key} is empty")
        if len(set(files)) != len(files):
            raise ConfigError(f"data.{key} lists a file twice: {files}")
        for filename in files:
            _file_format(filename)
    shared = sorted(set(data.train_files) & set(data.eval_files))
    if shared:
        raise ConfigError(f"data.train_files and data.eval_files share {shared}: "
                          "the evaluation data must be held out from training")
    if data.seq_len < 1 or data.train_tokens < data.seq_len:
        raise ConfigError("data: seq_len must be >= 1 and train_tokens at least one sequence")
    if data.stream_val_seqs < 1 or data.eval_docs < 1 or data.eval_min_tokens < 1:
        raise ConfigError("data: stream_val_seqs, eval_docs and eval_min_tokens must be >= 1")
    if data.eval_min_tokens < data.seq_len:
        raise ConfigError(f"data: eval_min_tokens ({data.eval_min_tokens}) must be >= seq_len ({data.seq_len}): "
                          "stream_val stores the first seq_len tokens of documents selected by eval_min_tokens")


def check_pool(cfg: ExperimentCfg, pool_dir: str | Path) -> None:
    """Raise unless ``pool_dir`` holds a complete token pool built from the data settings and
    the tokenizer of ``cfg`` by this version of the build (same :func:`pool_fingerprint`):
    ``FileNotFoundError`` if it holds no complete pool, ``RuntimeError`` (its message contains
    "another fingerprint") if the pool was built from other settings, by another version of the
    build (``POOL_FORMAT_VERSION``) or has no fingerprint.  Reads only the manifest.

    ``session.data_tag`` names the pool directory by dataset, model name, ``seq_len`` and
    ``train_tokens`` only (or by ``data.tag``), so configs that differ in any other data
    setting (evaluation documents, held-out stream, separator, files, dataset revision) meet in
    the same directory, and so do pools of different formats.  Every reader of a stored pool
    must therefore check it first, with this function or with :func:`load_pool`."""
    pool_dir = Path(pool_dir)
    if not TokenPool.exists(pool_dir):
        raise FileNotFoundError(f"no prepared token pool in {pool_dir} (run `dauerfeuer prepare-data` first)")
    manifest = read_json(pool_dir / MANIFEST_FILE)
    stored = manifest.get("fingerprint")
    wanted = pool_fingerprint(cfg)
    if stored != wanted:
        raise RuntimeError(
            f"{pool_dir} holds a token pool with another fingerprint (stored {str(stored)[:12]}, "
            f"this config {wanted[:12]}): data settings, tokenizer or pool format differ (pool format "
            f"{manifest.get('format_version', 'not recorded')}, this code {POOL_FORMAT_VERSION}). Use another "
            "data.tag or data root, or rebuild the pool with force=True (--force on the command line).")


def load_pool(cfg: ExperimentCfg, pool_dir: str | Path) -> TokenPool:
    """The token pool of ``cfg`` stored in ``pool_dir``: :func:`check_pool`, then
    ``TokenPool.load``, then the array shapes against ``cfg.data`` (``train`` and
    ``stream_val`` may have fewer sequences than requested, but at least one, only with
    ``data.allow_short``).  A shape that does not fit raises ``DataError``."""
    check_pool(cfg, pool_dir)
    pool = TokenPool.load(pool_dir)
    data = cfg.data
    n_train, n_val = int(pool.train.shape[0]), int(pool.stream_val.shape[0])
    want_train, want_val = data.train_tokens // data.seq_len, data.stream_val_seqs
    if data.allow_short:
        sizes_fit = 1 <= n_train <= want_train and 1 <= n_val <= want_val
    else:
        sizes_fit = (n_train, n_val) == (want_train, want_val)
    if not (sizes_fit and pool.seq_len == data.seq_len and pool.train.shape[1:] == (data.seq_len,)
            and pool.stream_val.shape[1:] == (data.seq_len,)
            and pool.eval_docs.shape == (data.eval_docs, data.eval_min_tokens)):
        raise DataError(
            f"{pool_dir}: the stored arrays do not fit the data settings of the config (train "
            f"{tuple(pool.train.shape)}, stream_val {tuple(pool.stream_val.shape)}, eval_docs "
            f"{tuple(pool.eval_docs.shape)}; expected train ({want_train}, {data.seq_len}), stream_val "
            f"({want_val}, {data.seq_len}), eval_docs ({data.eval_docs}, {data.eval_min_tokens})"
            f"{', fewer sequences allowed by data.allow_short' if data.allow_short else ''}); rebuild "
            "the pool with force=True (--force on the command line)")
    return pool


def _existing_pool(cfg: ExperimentCfg, pool_dir: Path) -> TokenPool | None:
    """The pool stored in ``pool_dir`` (:func:`load_pool`) if it was built from the same data
    settings and tokenizer; ``None`` if the directory holds no complete pool; an error if it
    holds another."""
    if not TokenPool.exists(pool_dir):
        return None
    pool = load_pool(cfg, pool_dir)
    log(f"token pool {pool_dir} exists with the fingerprint of this config: not rebuilt")
    return pool


def _write_train(data: DataCfg, tokenizer: Any, vocab_size: int, separator_id: int,
                 file_info: dict[str, dict], partial: Path) -> tuple[dict, str, set[bytes]]:
    """Write the packed training stream to ``partial`` (int32, whole sequences only) without
    holding it in memory.

    Returns its counts (``seqs`` = sequences in the file), the sha256 of the bytes of these
    sequences, computed from the tokens while they are written (not read back from the file),
    and the ``_token_key`` of every document that went into the stream (of the last one, which
    is cut off where the stream is full, the key of the whole document)."""
    seq_len = data.seq_len
    row_bytes = seq_len * 4
    digest = hashlib.sha256()
    keys: set[bytes] = set()
    pending = bytearray()  # bytes written but not hashed yet: less than one sequence
    with open(partial, "wb", buffering=1 << 20) as out:

        def sink(piece: np.ndarray) -> None:
            raw = piece.tobytes()
            out.write(raw)
            pending.extend(raw)
            whole = len(pending) - len(pending) % row_bytes
            digest.update(pending[:whole])
            del pending[:whole]

        stream = _PackedStream((data.train_tokens // seq_len) * seq_len, separator_id, sink)
        next_log = LOG_EVERY_TOKENS
        with contextlib.closing(_tokenized_documents(data, tokenizer, data.train_files, vocab_size,
                                                     file_info)) as documents:
            for doc in documents:
                stream.add(doc)
                key = _token_key(doc.ids)
                if key is not None:
                    keys.add(key)
                if stream.tokens >= next_log:
                    log(f"train: {stream.tokens / 1e6:.1f} of {stream.limit / 1e6:.1f} M tokens, "
                        f"{stream.docs} documents")
                    next_log += LOG_EVERY_TOKENS
                if stream.full:
                    break
        n_seqs = stream.n_sequences(seq_len, data.allow_short, "train")
        out.truncate(n_seqs * row_bytes)  # drops the incomplete last sequence of a short stream
    assert stream.tokens - n_seqs * seq_len == len(pending) // 4 < seq_len, "hashed bytes are not the whole sequences"
    return stream.counts(seq_len, n_seqs), digest.hexdigest(), keys


class _Selection:
    """The held-out documents chosen for one part: the first ``keep`` tokens of each of up to
    ``wanted`` documents, and what was read for the part (copies included)."""

    def __init__(self, wanted: int, keep: int) -> None:
        self.wanted, self.keep = wanted, keep
        self.rows: list[np.ndarray] = []
        self.meta: list[dict] = []
        self.docs_scanned = self.tokens_scanned = self.copies = 0

    @property
    def full(self) -> bool:
        return len(self.rows) >= self.wanted

    def scan(self, doc: _Doc) -> None:
        self.docs_scanned += 1
        self.tokens_scanned += int(doc.ids.size)

    def add(self, doc: _Doc) -> None:
        assert doc.ids.size >= self.keep and not self.full
        self.rows.append(doc.ids[: self.keep].copy())  # a copy: do not keep the whole document alive
        self.meta.append({"file": doc.file, "index": doc.index, "subset": doc.subset, "n_tokens": int(doc.ids.size)})


def _read_heldout(data: DataCfg, tokenizer: Any, vocab_size: int, file_info: dict[str, dict],
                  train_keys: set[bytes]) -> tuple[np.ndarray, list[dict], np.ndarray, list[dict], dict, dict, dict]:
    """One pass over ``data.eval_files`` (module docstring, "The three parts"): the evaluation
    documents, then the ``stream_val`` documents.  Reading stops at the last stream document.

    A document is passed over (and listed in the separation record) if its ``_token_key`` is
    in ``train_keys``, the keys of the training-pool documents, or is the key of an evaluation
    or stream document selected before it.  Of the other documents, every one with at least
    ``eval_min_tokens`` tokens is selected (for the evaluation documents until there are
    ``eval_docs``, then for the stream); shorter ones are skipped.

    Returns ``(eval_docs [n_docs, eval_min_tokens], eval_doc_meta, stream_val [n_seqs, seq_len],
    stream_val_doc_meta, counts of the evaluation part, counts of the stream, separation
    record)``."""
    seq_len, min_tokens = data.seq_len, data.eval_min_tokens
    assert min_tokens >= seq_len, "checked by _check_data_cfg"
    evals, stream = _Selection(data.eval_docs, min_tokens), _Selection(data.stream_val_seqs, seq_len)
    selected: dict[bytes, str] = {}  # _token_key of every selected document -> its part
    ignored: list[dict] = []
    docs_checked = 0
    with contextlib.closing(_tokenized_documents(data, tokenizer, data.eval_files, vocab_size,
                                                 file_info)) as documents:
        for doc in documents:
            docs_checked += 1
            name, part = ("eval_docs", evals) if not evals.full else ("stream_val", stream)
            part.scan(doc)
            key = _token_key(doc.ids)  # None (no tokens) is neither in train_keys nor in selected
            copy_of = "train" if key in train_keys else selected.get(key) if key is not None else None
            if copy_of is not None:
                part.copies += 1
                ignored.append({"file": doc.file, "index": doc.index, "n_tokens": int(doc.ids.size),
                                "copy_of": copy_of})
                continue
            if doc.ids.size < min_tokens:
                continue
            part.add(doc)
            selected[key] = name
            if stream.full:
                break
    if not evals.full:
        # no fallback: the evaluation documents must be the long ones
        raise DataError(f"eval_docs: only {len(evals.rows)} of {data.eval_docs} documents with at least "
                        f"{min_tokens} tokens in {data.eval_files} ({evals.docs_scanned} documents scanned, "
                        f"{evals.copies} of them passed over as copies)")
    if not stream.full and not (data.allow_short and stream.rows):
        hint = ("data.allow_short accepts fewer documents, but not none" if data.allow_short else
                "use more files or a smaller stream_val_seqs; data.allow_short accepts fewer documents")
        raise DataError(f"stream_val: the source is exhausted with only {len(stream.rows)} of {data.stream_val_seqs} "
                        f"documents with at least {min_tokens} tokens among the {stream.docs_scanned} documents "
                        f"read after the last evaluation document ({stream.copies} of them passed over as "
                        f"copies; {hint})")
    eval_docs, stream_val = np.stack(evals.rows), np.stack(stream.rows)
    eval_counts = {"docs": len(evals.rows), "tokens": int(eval_docs.size), "docs_scanned": evals.docs_scanned,
                   "tokens_scanned": evals.tokens_scanned}
    val_counts = {"docs": len(stream.rows), "tokens": int(stream_val.size), "seqs": len(stream.rows),
                  "seqs_requested": data.stream_val_seqs, "short": not stream.full,
                  "docs_scanned": stream.docs_scanned, "tokens_scanned": stream.tokens_scanned,
                  "first_doc": {"file": stream.meta[0]["file"], "index": stream.meta[0]["index"]},
                  "last_doc": {"file": stream.meta[-1]["file"], "index": stream.meta[-1]["index"]}}
    separation = {
        "rule": "a held-out document is not used if its token sequence is identical to that of a document "
                "of the training pool (copy_of: train), of an evaluation document selected before it "
                "(copy_of: eval_docs) or of a stream_val document selected before it (copy_of: stream_val); "
                "documents without tokens are exempt",
        "train_token_sequences": len(train_keys),  # distinct non-empty documents of the training pool
        "heldout_docs_checked": docs_checked,
        "ignored": ignored,
    }
    return eval_docs, evals.meta, stream_val, stream.meta, eval_counts, val_counts, separation


def prepare_pool(cfg: ExperimentCfg, tokenizer: Any, pool_dir: Path, force: bool = False) -> TokenPool:
    """Build the token pool of ``cfg.data`` with ``tokenizer`` in ``pool_dir`` and return it.

    A pool that is already there is returned without reading the source if its fingerprint
    (:func:`pool_fingerprint`) matches and its arrays have the shapes of ``cfg.data``
    (:func:`load_pool`); a pool with another fingerprint or other shapes is an error.
    ``force=True`` rebuilds in all cases (the old pool is replaced only after the new one has
    been read completely).

    Held-out documents that are exact copies of a training-pool document or of an earlier
    evaluation or ``stream_val`` document are not used (module docstring, "Separation"); the
    manifest lists them under ``text_separation``.  After the training stream is written, the
    evaluation documents that share a run of at least ``OVERLAP_NGRAM`` tokens with it are
    recorded under ``eval_train_overlap`` (:func:`eval_train_overlap`).

    The stored pool is checked against the tokens that were produced: the training file by its
    sha256, the two small arrays value by value.  A mismatch (unreliable disk, or two processes
    building the same pool at once) raises ``DataError`` and leaves no pool behind.

    If a source runs out: ``train`` and ``stream_val`` raise ``DataError`` unless
    ``data.allow_short``, which keeps what is there if it is at least one sequence (``train``:
    the complete sequences; ``stream_val``: the documents found) and records ``short: true`` in
    the manifest.  Fewer evaluation documents than ``data.eval_docs`` are always an error."""
    pool_dir = Path(pool_dir)
    data = cfg.data
    _check_data_cfg(data)
    if not force:
        existing = _existing_pool(cfg, pool_dir)
        if existing is not None:
            return existing

    vocab_size = len(tokenizer)
    if not 0 < vocab_size <= np.iinfo(np.int32).max:
        raise DataError(f"vocabulary size {vocab_size} does not fit the int32 token arrays")
    separator_id, separator_token = separator(data, tokenizer)
    seq_len = data.seq_len
    file_info: dict[str, dict] = {}
    pool_dir.mkdir(parents=True, exist_ok=True)
    partial = pool_dir / TRAIN_PARTIAL_FILE
    try:
        train_counts, train_sha256, train_keys = _write_train(data, tokenizer, vocab_size, separator_id,
                                                              file_info, partial)
        eval_docs, eval_meta, stream_val, val_meta, eval_counts, val_counts, separation = _read_heldout(
            data, tokenizer, vocab_size, file_info, train_keys)
        del train_keys

        n_train = train_counts["seqs"]
        assert partial.stat().st_size == n_train * seq_len * 4, "training stream file has the wrong size"
        assert eval_docs.shape == (data.eval_docs, data.eval_min_tokens) and eval_docs.dtype == np.int32
        assert stream_val.shape == (val_counts["seqs"], seq_len) and stream_val.dtype == np.int32
        assert 0 <= min(eval_docs.min(), stream_val.min()) and max(eval_docs.max(), stream_val.max()) < vocab_size

        train = np.memmap(partial, dtype=np.int32, mode="r", shape=(n_train, seq_len))
        overlap = eval_train_overlap(train, eval_docs)
        log(f"eval_train_overlap: {overlap['n_docs_with_shared_run']} of {overlap['n_docs']} evaluation documents "
            f"share a run of at least {overlap['ngram']} tokens with the training stream")
        manifest: dict[str, Any] = {
            "format_version": POOL_FORMAT_VERSION,
            "dataset": data.dataset,
            "revision": data.revision,
            "train_files": list(data.train_files),
            "eval_files": list(data.eval_files),
            "streaming": data.streaming,
            "tokenizer": cfg.model.name,
            "vocab_size": vocab_size,
            "separator_id": separator_id,
            "separator_token": separator_token,
            "counts": {"train": train_counts, "eval_docs": eval_counts, "stream_val": val_counts},
            "eval_doc_meta": eval_meta,
            "eval_subset_histogram": dict(sorted(Counter(m["subset"] for m in eval_meta).items())),
            "stream_val_doc_meta": val_meta,
            "stream_val_subset_histogram": dict(sorted(Counter(m["subset"] for m in val_meta).items())),
            "text_separation": separation,
            "eval_train_overlap": overlap,
            "fingerprint": pool_fingerprint(cfg),
            "provenance": provenance(),
        }
        if not data.streaming:
            manifest["files"] = file_info  # sha256 and size of every downloaded file that was read

        pool = TokenPool(seq_len=seq_len, train=train, stream_val=stream_val, eval_docs=eval_docs,
                         manifest=manifest)
        (pool_dir / MANIFEST_FILE).unlink(missing_ok=True)  # a pool that is being replaced is no pool
        pool.save(pool_dir)
        stored_sha256 = pool.manifest["content_sha256"]["train"]
        del pool, train  # release the mapping of the partial file before it is removed
    finally:
        partial.unlink(missing_ok=True)

    # read the pool back and compare it with what was produced
    loaded = None
    damaged = [] if stored_sha256 == train_sha256 else [f"{TRAIN_FILE} (sha256 {stored_sha256[:12]}, "
                                                        f"written {train_sha256[:12]})"]
    if not damaged:
        try:
            loaded = TokenPool.load(pool_dir)
            damaged = [name for name, stored, written in ((STREAM_VAL_FILE, loaded.stream_val, stream_val),
                                                          (EVAL_DOCS_FILE, loaded.eval_docs, eval_docs))
                       if not np.array_equal(stored, written)]
        except Exception as exc:  # whatever makes the stored pool unreadable
            damaged = [f"unreadable ({type(exc).__name__}: {exc})"]
    if damaged:
        loaded = None  # release the mapping of the training file
        (pool_dir / MANIFEST_FILE).unlink(missing_ok=True)
        raise DataError(f"{pool_dir}: the stored pool is not what was written: {'; '.join(damaged)}. The disk is "
                        "unreliable or another process built this pool at the same time; the pool was marked "
                        "incomplete, build it again")
    assert loaded is not None and loaded.train.shape == (n_train, seq_len)
    log(f"token pool written to {pool_dir}: train {n_train} x {seq_len} tokens from {train_counts['docs']} "
        f"documents; {eval_counts['docs']} evaluation documents (>= {data.eval_min_tokens} tokens) among the "
        f"first {eval_counts['docs_scanned']} documents; stream_val {val_counts['seqs']} x {seq_len} tokens, the "
        f"start of each of the next {val_counts['docs']} documents (>= {data.eval_min_tokens} tokens) among the "
        f"{val_counts['docs_scanned']} documents after them; {len(separation['ignored'])} of the "
        f"{separation['heldout_docs_checked']} held-out documents read were passed over as exact copies of a "
        "training, evaluation or stream document")
    return loaded


def load_tokenizer(name: str, revision: str | None) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name, revision=revision)


def run_prepare_data(cfg: ExperimentCfg, out_root: str | Path, force: bool = False) -> dict:
    """CLI entry: build or load the token pool of ``cfg`` in
    ``RunPaths(out_root, cfg.name).data_root / session.data_tag(cfg)``.

    The tokenizer is that of ``cfg.model.name`` at ``cfg.model.revision``; it is loaded only
    if the pool has to be built.  Returns a summary: ``pool_dir``, ``built`` (False if an
    existing pool was reused), ``fingerprint``, the pool sizes, the manifest's ``counts`` of
    documents and tokens per part, the subset histograms of the evaluation documents and of the
    ``stream_val`` documents, the manifest's record of held-out documents passed over as copies
    (``text_separation``), its overlap record without the per-document list
    (``eval_train_overlap``: ``ngram``, ``n_docs``, ``n_docs_with_shared_run``) and the
    wall-clock ``seconds`` of this call."""
    started = time.time()
    pool_dir = RunPaths.make(out_root, cfg.name).data_root / data_tag(cfg)
    pool = None if force else _existing_pool(cfg, pool_dir)
    built = pool is None
    if pool is None:
        tokenizer = load_tokenizer(cfg.model.name, cfg.model.revision)
        pool = prepare_pool(cfg, tokenizer, pool_dir, force=force)
    manifest = pool.manifest
    return {
        "pool_dir": str(pool_dir),
        "built": built,
        "fingerprint": manifest["fingerprint"],
        "seq_len": pool.seq_len,
        "n_train_seqs": pool.n_train,
        "n_stream_val_seqs": int(pool.stream_val.shape[0]),
        "n_eval_docs": pool.n_docs,
        "eval_len": pool.eval_len,
        "counts": manifest["counts"],
        "eval_subset_histogram": manifest["eval_subset_histogram"],
        "stream_val_subset_histogram": manifest["stream_val_subset_histogram"],
        "text_separation": manifest["text_separation"],
        "eval_train_overlap": {k: v for k, v in manifest["eval_train_overlap"].items() if k != "docs"},
        "seconds": round(time.time() - started, 2),
    }
