"""Read frozen A2 neurons on the native Pythia residual stream (primary window only)."""

from __future__ import annotations

from pathlib import Path

import torch

from . import nullpunkt, sequenzen_measure as seq
from .adapters import make_adapter
from .communities_pythia import _ids, _tokenizer
from .config import load_config
from .entropie import CONFIG, _head_classes
from .gegenereignis_tokens import WINDOW_SHA
from .laesion_scaling import HEADS, MODELS
from .paths import RunPaths
from .pool import EVAL_DOCS_FILE, MANIFEST_FILE
from .semantik import _pool
from .session import config_sha
from .utils import read_json, sha256_file, write_json


class Dense:
    """Stable [head, neuron] order for XOR distances and equal-head rates."""

    def __init__(self, norm, params):
        self.norm = norm
        self.sides, self.index, self.weights = {}, {}, {}
        for seed, (arms, masks) in params.items():
            for side in ("q", "k"):
                key = f"{side.upper()}{seed}"
                self.sides[key] = arms["A2"].side(side)
                mask = masks[f"A2_{side}"]
                head, neuron = mask.nonzero(as_tuple=True)
                if not len(head):
                    raise ValueError(f"No dense neurons for {key}")
                self.index[key] = head * mask.shape[1] + neuron
                # Same estimand as semantik.run: each nonempty head has equal weight.
                counts = mask.sum(-1)
                self.weights[key] = 1.0 / (counts[head] * (counts > 0).sum()).float()

    def __call__(self, residual):
        """Use the attention input, including the layer norm inside the GPT-NeoX block."""
        x = self.norm(residual)
        return {k: side.acts(x).flatten(-2).index_select(-1, self.index[k]) > 0
                for k, side in self.sides.items()}

    def rate(self, key, activity):
        """Fraction, not percentage. Only use head weighting here, never for distances."""
        return (activity * self.weights[key]).sum(-1)


def _snapshot(cfg, device):
    from huggingface_hub import hf_hub_download

    revision, digest = MODELS["410m"]
    file = hf_hub_download(cfg.model.name, "model.safetensors", revision=revision, local_files_only=True)
    if cfg.model.revision != revision or sha256_file(file) != digest:
        raise ValueError("Different Pythia-410m checkpoint")
    return nullpunkt._model(cfg, device), _tokenizer(cfg), digest


def prepare(out: Path, data_root: Path, dest: Path, *, device="cuda"):
    """Use the sequenzen preflight kernels and tolerances, retaining the full native LM."""
    cfg = load_config(CONFIG)
    if config_sha(cfg) != nullpunkt.CONFIG_SHA:
        raise ValueError("Expected the original Pythia core grid")
    paths = RunPaths.make(out, cfg.name)
    pool = _pool(cfg, paths, data_root)
    manifest = pool / MANIFEST_FILE
    digest = read_json(manifest)["content_sha256"]["eval_docs"]
    hashes = {manifest.name: sha256_file(manifest)}
    # The full-file hash is metadata only. Read and hash just [:, :seq_len].
    ids = _ids(pool / EVAL_DOCS_FILE, cfg, 0, digest, hashes)
    if digest != read_json(HEADS)["pool_sha256"]["eval_docs"] or hashes["offset0/token_ids"] != WINDOW_SHA:
        raise ValueError("Unexpected evaluation pool or primary tokens")

    root = out / "explorativ" / "entropie"
    summary = read_json(root / "summary.json")
    classes, class_hash = _head_classes(cfg, out)
    expected = dict(exploratory=True, experiment=cfg.name, config_sha256=config_sha(cfg),
                    model=cfg.model.name, revision=cfg.model.revision, layer=cfg.model.layer,
                    eval_docs_sha256=digest, documents=cfg.data.eval_docs, length=cfg.data.seq_len,
                    offsets=list(cfg.data.eval_offsets), dense_threshold=cfg.eval.dense_primary,
                    position_edges=list(cfg.eval.early_pos_edges), head_classes=classes, heads_sha256=class_hash)
    for key, value in expected.items():
        if summary[key] != value:
            raise ValueError(f"Mismatch in entropy summary: {key}")
    if set(summary["seeds"]) != set(map(str, cfg.seeds)):
        raise ValueError("Incompatible entropy seeds")

    device = torch.device(device)
    model, tokenizer, checkpoint = _snapshot(cfg, device)
    adapter = make_adapter(model, cfg.model.layer).to(device)
    if not len(classes) == adapter.geometry.n_q_heads == adapter.geometry.n_k_heads:
        raise ValueError("Incompatible head counts")
    params, weights = {}, {}
    for seed in cfg.seeds:
        params[seed], weights[seed] = seq._load_seed(
            paths, cfg, root, seed, summary["seeds"][str(seed)], adapter.geometry, device)
        hashes[f"seed{seed}_masks.npz"] = sha256_file(root / f"seed{seed}_masks.npz")
    sizes = [[int(masks["A2_" + s].sum()) for s in ("q", "k")] for _, masks in params.values()]
    if sizes != nullpunkt.DENSE_COUNTS:
        raise ValueError(f"A2 masks disagree with docs/befund.md: {sizes}")

    native, seeds = seq._measure(model, adapter, params, device, cfg.eval.batch_docs, ids[:3])
    check = seq._compare(root / "offset0", cfg, params, native, seeds)
    check.update(inputs=expected, hashes=hashes, checkpoint_sha256=checkpoint,
                 weights_sha256=weights, summary_sha256=sha256_file(root / "summary.json"),
                 dense_counts=sizes)
    write_json(dest / "pythia_checks.json", check)
    if not check["passed"]:
        raise ValueError("Pythia preflight failed, see pythia_checks.json")
    reader = Dense(model.gpt_neox.layers[cfg.model.layer].input_layernorm, params)
    return model, tokenizer, ids, reader, check
