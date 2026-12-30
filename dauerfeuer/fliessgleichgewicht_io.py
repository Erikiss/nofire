"""Checked entropy archives and frozen layer inputs for the flow measurements.

Call ``inputs`` only after the plan is on disk. The model stays on CPU until
interventions. Each context window starts afresh, exactly as in ``entropie``.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from . import entropie, measure, nullpunkt, precision, semantik
from .adapters import AttentionAdapter, make_adapter
from .config import ExperimentCfg, load_config
from .decompose import RATE_GUARD_ABS
from .entropie_script import _token_bytes
from .entropie_stats import BUDGET, SIDES, native_states
from .evaluate import _check_weights
from .neurons import FoldedQK, load_folded
from .paths import RunPaths
from .pool import MANIFEST_FILE
from .session import config_sha
from .utils import log, read_json, sha256_file

# Assumption for the CPU vs archive spot check, allowing for GPU rounding.
ACTIVATION_RTOL = 1e-3


def _conditions(pieces, ids, subsets, native, record):
    """Token masks only. Intersect both endpoints downstream, including complements."""
    if len(subsets) != len(ids):
        raise ValueError("Expected one Pile subset per document")
    with np.load(native, allow_pickle=False) as data:
        h, s = data["h"], data["surprisal"]
        if h.shape != ids.shape or s.shape != ids.shape:
            raise ValueError(f"Wrong shape of native entropy in {native}")
        state, cut = native_states(h, s, None)
        if (not np.isclose(cut, record["u_p70"]) or state["high_u"].sum() != record["n_high"]
                or not np.array_equal(data["high_u"], state["high_u"])
                or any(data[k].shape != ids.shape or not np.allclose(data[k], state[k], equal_nan=True)
                       for k in ("u", "prior_h"))):
            raise ValueError(f"Inconsistent u or prior entropy in {native}")
    masks = {"alle": np.ones_like(ids, dtype=bool), "u_hoch": state["high_u"],
             "u_rest": np.isfinite(state["u"]) & ~state["high_u"]}
    per_doc = [semantik.token_kinds(pieces, row) for row in ids]
    for kind in semantik.TOKEN_KINDS:
        masks[kind] = np.stack([item[0][kind] for item in per_doc])
    masks["ausserhalb"] = ~masks["wortinneres"]
    for name in ("linux", "fehler"):
        flags = np.asarray([item[1][name] for item in per_doc])
        masks[f"thema/{name}"] = np.broadcast_to(flags[:, None], ids.shape)
    for subset in sorted(set(subsets)):
        flags = np.asarray(subsets) == subset
        masks[f"pile/{subset}"] = np.broadcast_to(flags[:, None], ids.shape)
    return masks


class _Sparse:
    """One arm and side. Decode just the current head in document and token order."""

    def __init__(self, file, prefix, shape, width):
        with np.load(file, allow_pickle=False) as data:
            self.count, self.index, self.value = (data[prefix + "_" + key] for key in ("count", "neuron", "relu"))
        if (self.count.shape != shape or self.count.dtype != np.int16 or np.any(self.count < 0)
                or np.any(self.count > width) or self.index.dtype != np.uint8 or np.any(self.index >= width)
                or self.value.dtype != np.float32 or self.value.shape != (self.count.sum(),)
                or self.index.shape != self.value.shape or not np.isfinite(self.value).all() or np.any(self.value <= 0)):
            raise ValueError(f"Invalid sparse activations in {file} ({prefix})")
        self.width = width
        self.ends = np.cumsum(self.count, dtype=np.int64).reshape(shape)

    def head(self, h):
        count = self.count[..., h].ravel()
        rows = np.repeat(np.arange(count.size), count)
        # Translate the end of each head-only row to its end in the interleaved archive.
        shift = self.ends[..., h].ravel() - np.cumsum(count, dtype=np.int64)
        source = np.arange(rows.size) + shift[rows]
        cols = self.index[source]
        if np.any((rows[1:] == rows[:-1]) & (cols[1:] <= cols[:-1])):
            raise ValueError("Duplicate or unsorted neuron index in sparse row")
        z = np.zeros((count.size, self.width), dtype=np.float32)
        z[rows, cols] = self.value[source]
        return z.reshape(*self.count.shape[:2], self.width)


@dataclass
class Inputs:
    cfg: ExperimentCfg
    paths: RunPaths
    classes: list[str]
    model: torch.nn.Module
    adapter: AttentionAdapter
    ids: dict[int, np.ndarray]
    hashes: dict[str, str]
    x: dict[int, np.memmap] = field(default_factory=dict)
    conditions: dict[int, dict[str, np.ndarray]] = field(default_factory=dict)
    masks: dict[tuple[int, str, str], np.ndarray] = field(default_factory=dict)
    weights: dict[tuple[int, str], FoldedQK] = field(default_factory=dict)
    rates: dict[tuple[int, str, str], np.ndarray] = field(default_factory=dict)
    reference: dict = field(default_factory=dict)
    checks: dict = field(default_factory=lambda: dict(max_rate_error=0., max_activation_error=0.))

    @property
    def src(self):
        return self.paths.out_root / "explorativ" / "entropie"

    def heads(self, seed, arm, side):
        """Yield (head index, {offset: float32 [doc, token, neuron]}), including silent neurons."""
        weights = self.weights[seed, arm].side(side)
        sparse = {o: _Sparse(self.src / f"offset{o}" / f"seed{seed}.npz", f"{arm}_{side}",
                             (*ids.shape, weights.n_heads), weights.n_neurons) for o, ids in self.ids.items()}
        for h in range(weights.n_heads):
            z = {o: values.head(h) for o, values in sparse.items()}
            for o, values in z.items():
                oi = list(self.cfg.data.eval_offsets).index(o)
                expected = self.rates[seed, arm, side][oi, h]
                gap = np.abs((values > 0).mean((0, 1)) - expected).max()
                if gap > max(RATE_GUARD_ABS, 2 / self.ids[o].size):
                    raise ValueError(f"Rate mismatch for {seed}/{arm}/{side}/{h}, offset {o}")
                # The entropy run did not publish hashes of its sparse output. Check
                # document/window alignment against fresh CPU inputs at fixed positions.
                pos = [0, values.shape[1] // 2, values.shape[1] - 1]
                inputs = self.x[o][:, pos].reshape(-1, weights.W.shape[-1])
                pre = inputs @ weights.W[h].numpy().T + weights.b[h].numpy()
                sample = values[:, pos].reshape(-1, weights.n_neurons)
                delta = np.abs(sample - np.maximum(0, pre)).max() / max(1., float(sample.max()))
                if not delta <= ACTIVATION_RTOL:
                    raise ValueError(f"Activation mismatch for {seed}/{arm}/{side}/{h}, offset {o}")
                self.checks["max_activation_error"] = max(self.checks["max_activation_error"], float(delta))
                self.checks["max_rate_error"] = max(self.checks["max_rate_error"], float(gap))
            yield h, z

    def read_seed(self, seed, record):
        """Tie both sides to the original weights, evaluation and offset-zero masks."""
        cfg, paths, geometry = self.cfg, self.paths, self.adapter.geometry
        identity = dict(config_sha256=self.hashes["config_sha256"], experiment=cfg.name)
        mask_file = self.src / f"seed{seed}_masks.npz"
        self.hashes[mask_file.name] = sha256_file(mask_file)
        with np.load(mask_file, allow_pickle=False) as file:
            for arm in BUDGET:
                weights, archive = paths.weights(seed, arm), paths.eval_npz(seed, arm)
                hashes = dict(weights_sha256=sha256_file(weights), npz_sha256=sha256_file(archive))
                if hashes != record["sources"][arm]:
                    raise ValueError(f"Weights or evaluation differ from entropy run for {seed}/{arm}")
                self.hashes.update({f"seed{seed}/{arm}/{k}": v for k, v in hashes.items()})
                folded, meta = load_folded(str(weights))
                _check_weights(folded, cfg.arm(arm), geometry)
                expected = dict(identity, arm=arm, seed=str(seed))
                pool = json.loads(meta.get("pool_sha256", "null")) or {}
                if (any(meta.get(k) != v for k, v in expected.items())
                        or pool.get("eval_docs") != self.hashes["eval_docs_sha256"]
                        or any(v.dtype != torch.float32 for v in folded.state().values())):
                    raise ValueError(f"Unexpected weight metadata or dtype in {weights}")
                sidecar = paths.eval_json(seed, arm)
                if sidecar.exists():
                    stored = read_json(sidecar)
                    expected_eval = dict(expected, **hashes, seed=seed, pool_sha256=pool,
                                         offsets=list(cfg.data.eval_offsets))
                    if any(stored.get(k) != v for k, v in expected_eval.items()):
                        raise ValueError(f"Evaluation metadata mismatch in {sidecar}")
                    self.hashes[f"seed{seed}/{arm}/eval_json"] = sha256_file(sidecar)
                self.weights[seed, arm] = folded
                with np.load(archive, allow_pickle=False) as arrays:
                    if arm == "A2" and "kl_attn_doc_head" in arrays and "kl_next_tok" in arrays:
                        oi = list(cfg.data.eval_offsets).index(cfg.data.seq_len)
                        self.reference[seed] = (arrays["kl_attn_doc_head"][oi],
                                                arrays["kl_next_tok"][oi].mean(1, dtype=float))
                    for side in SIDES:
                        key = f"{arm}_{side}"
                        rate, dense = arrays["rate_" + side], file[key]
                        if (rate.shape != (len(cfg.data.eval_offsets), *folded.side(side).b.shape)
                                or not np.isfinite(rate).all() or rate.min() < 0 or rate.max() > 1
                                or dense.dtype != bool or not np.array_equal(
                                    dense, rate[0].astype(np.float64) >= cfg.eval.dense_primary)
                                or not np.array_equal(dense.sum(1), record["dense_sizes"][key])):
                            raise ValueError(f"Invalid rates or mask for seed {seed}, {key}")
                        self.rates[seed, arm, side] = rate
                        self.masks[seed, arm, side] = dense

    def capture(self, temp, batch_docs):
        """Single native prefix pass per window shared by every arm, seed and control."""
        with precision.measurement_mode():
            self.checks["adapter"] = self.adapter.self_check(self.model, torch.from_numpy(self.ids[0][:1]).long())
            for o, ids in self.ids.items():
                log(f"Capturing layer {self.cfg.model.layer} inputs on CPU, offset {o}")
                x = np.memmap(Path(temp) / f"x{o}", mode="w+", dtype=np.float32,
                              shape=(*ids.shape, self.adapter.geometry.d_model))
                for sl, block in measure.batches(torch.from_numpy(ids).long(), batch_docs, torch.device("cpu")):
                    x[sl] = self.adapter.capture_x(self.model, block).numpy()
                    if not np.isfinite(x[sl]).all():
                        raise ValueError(f"Nonfinite native inputs in offset {o}")
                x.flush()
                self.x[o] = x


def _cached(cfg):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(cfg.model.name, revision=cfg.model.revision, local_files_only=True)
    return nullpunkt._model(cfg, "cpu"), tokenizer


@contextmanager
def inputs(out, data_root=None, batch_docs=2, *, capture=True):
    """Read the pinned main grid with no network access. Never write to the input tree."""
    cfg = load_config(entropie.CONFIG)
    if config_sha(cfg) != nullpunkt.CONFIG_SHA or batch_docs < 1:
        raise ValueError("Expected the unchanged main-grid configuration and a positive batch size")
    paths = RunPaths.make(out, cfg.name)
    src = paths.out_root / "explorativ" / "entropie"
    summary = read_json(src / "summary.json")
    pool = semantik._pool(cfg, paths, data_root)
    docs, digest = entropie._documents(cfg, paths, pool)
    subsets = [item.get("subset") or "?" for item in read_json(pool / MANIFEST_FILE)["eval_doc_meta"]]
    classes, heads_hash = entropie._head_classes(cfg, paths.out_root)
    hashes = dict(config_sha256=config_sha(cfg), eval_docs_sha256=digest, heads_sha256=heads_hash)
    expected = dict(hashes, exploratory=True, experiment=cfg.name, model=cfg.model.name, revision=cfg.model.revision,
                    layer=cfg.model.layer, head_classes=classes, documents=len(docs), length=cfg.data.seq_len,
                    dense_threshold=cfg.eval.dense_primary, offsets=list(cfg.data.eval_offsets))
    for key, value in expected.items():
        if summary.get(key) != value:
            raise ValueError(f"Entropy summary mismatch for {key}")
    hashes["manifest"] = sha256_file(pool / MANIFEST_FILE)
    hashes["summary.json"] = sha256_file(src / "summary.json")
    model, tokenizer = _cached(cfg)
    ad = make_adapter(model, cfg.model.layer)
    if (ad.geometry.n_q_heads != len(classes) or ad.geometry.q_to_k != tuple(range(len(classes)))
            or any([i for i, k in enumerate(classes) if k == group] != hs for group, hs in nullpunkt.HEADS.items())):
        raise ValueError("Head classes disagree with the characterization")
    length = cfg.data.seq_len
    ids = {o: docs[:, o:o + length] for o in (0, length)}
    data = Inputs(cfg, paths, classes, model, ad, ids, hashes)
    for seed in cfg.seeds:
        data.read_seed(seed, summary["seeds"][str(seed)])
    if [[int(data.masks[s, "A2", k].sum()) for k in SIDES] for s in cfg.seeds] != nullpunkt.DENSE_COUNTS:
        raise ValueError("A2 dense masks disagree with docs/befund.md")
    pieces = _token_bytes(tokenizer, docs)
    for o, window in ids.items():
        folder = src / f"offset{o}"
        for name in ["native.npz", *(f"seed{s}.npz" for s in cfg.seeds)]:
            hashes[f"offset{o}/{name}"] = sha256_file(folder / name)
        data.conditions[o] = _conditions(pieces, window, subsets, folder / "native.npz", summary["windows"][str(o)])
    dest = paths.out_root / "explorativ" / "fliessgleichgewicht"
    dest.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest) as temp:
        if capture:
            data.capture(temp, batch_docs)
        try:
            yield data
        finally:
            data.x.clear()
