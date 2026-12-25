"""Prepared token pools of one (dataset, tokenizer) pair.

Three disjoint parts, all tokenised once by ``data.py``:

``train``       packed token stream cut into sequences of ``seq_len`` (documents separated by
                the separator token); one pass over it is one training run.
``stream_val``  held-out sequences, one per document: the first ``seq_len`` tokens of each
                of the next held-out documents after the evaluation documents that are at
                least ``eval_len`` tokens long (the selection rule of ``eval_docs``), not
                packed.  Used for everything that is *fitted* after training (budgets, means,
                regressions, layer-input statistics).
``eval_docs``   held-out documents, each at least ``eval_len`` tokens long, stored from
                their first token.  Everything that is *reported* is measured here, with
                windows starting at several offsets inside the document.

``data.py`` builds the parts, records in the manifest where every document came from, and
refuses a stored pool built by other settings or by another version of the build
(``data.POOL_FORMAT_VERSION``, part of the fingerprint).  ``TokenPool.load`` reads whatever
pool a directory holds and checks nothing: a reader that serves a config loads its pool with
``data.load_pool``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from .utils import read_json, sha256_file, write_json

TRAIN_FILE = "train.int32.bin"
STREAM_VAL_FILE = "stream_val.npy"
EVAL_DOCS_FILE = "eval_docs.npy"
MANIFEST_FILE = "manifest.json"


@dataclass
class TokenPool:
    seq_len: int
    train: np.ndarray  # [n_train, seq_len] int32 (memory-mapped when loaded from disk)
    stream_val: np.ndarray  # [n_val, seq_len] int32
    eval_docs: np.ndarray  # [n_docs, eval_len] int32
    manifest: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ sizes
    @property
    def n_train(self) -> int:
        return int(self.train.shape[0])

    @property
    def n_docs(self) -> int:
        return int(self.eval_docs.shape[0])

    @property
    def eval_len(self) -> int:
        return int(self.eval_docs.shape[1])

    # ------------------------------------------------------------------ access
    def train_batch(self, idx: np.ndarray) -> torch.Tensor:
        """Training sequences ``idx`` as int64 ``[len(idx), seq_len]`` (sorted read for memmap)."""
        idx = np.asarray(idx)
        order = np.argsort(idx)
        rows = np.asarray(self.train[idx[order]])
        out = np.empty_like(rows)
        out[order] = rows
        return torch.from_numpy(out.astype(np.int64))

    def stream_val_ids(self) -> torch.Tensor:
        return torch.from_numpy(np.asarray(self.stream_val).astype(np.int64))

    def eval_windows(self, offset: int = 0, n_docs: int | None = None) -> torch.Tensor:
        """Window of ``seq_len`` tokens starting ``offset`` tokens into every document."""
        if offset + self.seq_len > self.eval_len:
            raise ValueError(f"offset {offset} + seq_len {self.seq_len} exceeds stored length {self.eval_len}")
        docs = self.eval_docs if n_docs is None else self.eval_docs[:n_docs]
        return torch.from_numpy(np.asarray(docs[:, offset:offset + self.seq_len]).astype(np.int64))

    def order(self, seed: int) -> np.ndarray:
        """Order in which a seed visits the training sequences (a permutation)."""
        return np.random.default_rng([seed, 1]).permutation(self.n_train)

    def calib_indices(self, seed: int, n: int) -> np.ndarray:
        """Training sequences a seed uses for calibration (ICA, thresholds, gains)."""
        n = min(n, self.n_train)
        return np.sort(np.random.default_rng([seed, 2]).choice(self.n_train, size=n, replace=False))

    # ------------------------------------------------------------------ disk
    @staticmethod
    def from_arrays(seq_len: int, train: np.ndarray, stream_val: np.ndarray, eval_docs: np.ndarray,
                    manifest: dict | None = None) -> "TokenPool":
        return TokenPool(seq_len=seq_len, train=np.asarray(train, dtype=np.int32),
                         stream_val=np.asarray(stream_val, dtype=np.int32),
                         eval_docs=np.asarray(eval_docs, dtype=np.int32), manifest=dict(manifest or {}))

    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / (TRAIN_FILE + ".tmp")
        np.asarray(self.train, dtype=np.int32).tofile(tmp)
        tmp.replace(d / TRAIN_FILE)
        np.save(d / STREAM_VAL_FILE, np.asarray(self.stream_val, dtype=np.int32))
        np.save(d / EVAL_DOCS_FILE, np.asarray(self.eval_docs, dtype=np.int32))
        manifest = dict(self.manifest)
        manifest.update({"seq_len": self.seq_len, "n_train_seqs": self.n_train,
                         "n_stream_val_seqs": int(self.stream_val.shape[0]),
                         "n_eval_docs": self.n_docs, "eval_len": self.eval_len,
                         # identity of the token arrays: results of different sessions are only
                         # comparable if these agree (checked by the report stage)
                         "content_sha256": {"train": sha256_file(d / TRAIN_FILE),
                                            "stream_val": sha256_file(d / STREAM_VAL_FILE),
                                            "eval_docs": sha256_file(d / EVAL_DOCS_FILE)}})
        self.manifest = manifest
        write_json(d / MANIFEST_FILE, manifest)  # written last: its presence marks a complete pool

    @staticmethod
    def exists(directory: str | Path) -> bool:
        return (Path(directory) / MANIFEST_FILE).exists()

    @staticmethod
    def load(directory: str | Path) -> "TokenPool":
        d = Path(directory)
        if not TokenPool.exists(d):
            raise FileNotFoundError(f"no prepared token pool in {d} (run `dauerfeuer prepare-data` first)")
        manifest = read_json(d / MANIFEST_FILE)
        seq_len = int(manifest["seq_len"])
        n_train = int(manifest["n_train_seqs"])
        train = np.memmap(d / TRAIN_FILE, dtype=np.int32, mode="r", shape=(n_train, seq_len))
        return TokenPool(seq_len=seq_len, train=train, stream_val=np.load(d / STREAM_VAL_FILE),
                         eval_docs=np.load(d / EVAL_DOCS_FILE), manifest=manifest)
