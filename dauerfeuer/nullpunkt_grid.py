"""Read the main grid's frozen arms and A2 primary-window decomposition in place."""

from __future__ import annotations

from dataclasses import dataclass
import json

import numpy as np
import torch

from .adapters import Geometry
from .config import ExperimentCfg
from .evaluate import _check_weights
from .neurons import FoldedQK, load_folded
from .paths import RunPaths
from .session import config_sha
from .utils import read_json, sha256_file


@dataclass(frozen=True)
class Grid:
    a2: FoldedQK
    a3: FoldedQK
    masks: dict[str, torch.Tensor]  # dense neurons [head, neuron]
    means: dict[str, torch.Tensor]  # held-out stream means before RoPE [head, d_head]
    ka: np.ndarray  # KL(native || stage) [intact/none/mean, document, head]
    kn: np.ndarray  # KL(native || stage) [intact/none/mean, document]
    hashes: dict[str, str]


def load_seed(paths: RunPaths, cfg: ExperimentCfg, seed: int, device: torch.device,
              geometry: Geometry, digest: str) -> Grid:
    """Bind both weight files and the original reference KLs to this config and document pool."""
    heads, docs = geometry.n_q_heads, cfg.data.eval_docs
    if (geometry.layer != cfg.model.layer or geometry.n_k_heads != heads
            or geometry.q_to_k != tuple(range(heads)) or cfg.data.eval_offsets[0] != 0):
        raise ValueError("Expected the configured layer with one key per head and primary offset zero")
    sidecar = paths.decompose_json(seed, "A2")
    archive = paths.decompose_npz(seed, "A2")
    record = read_json(sidecar)
    hashes = {"decompose_json": sha256_file(sidecar), "decompose_npz": sha256_file(archive)}
    identity = dict(experiment=cfg.name, config_sha256=config_sha(cfg))
    expected = dict(identity, arm="A2", seed=seed, npz_sha256=hashes["decompose_npz"],
                    primary_definition="primary", n_docs=docs, seq_len=cfg.data.seq_len)
    for key, value in expected.items():
        if record.get(key) != value:
            raise ValueError(f"{sidecar}: inconsistent {key}")
    if (record.get("pool_sha256") or {}).get("eval_docs") != digest:
        raise ValueError(f"{sidecar}: evaluation document hash mismatch")

    arms = {}
    for name in ("A2", "A3"):
        file = paths.weights(seed, name)
        hashes[name] = sha256_file(file)
        if name == "A2" and hashes[name] != record.get("weights_sha256"):
            raise ValueError(f"{sidecar}: A2 weights hash mismatch")
        folded, meta = load_folded(str(file), device)
        _check_weights(folded, cfg.arm(name), geometry)
        if any(t.dtype != torch.float32 for t in folded.state().values()):
            raise ValueError(f"{file}: expected float32 weights")
        if name == "A3" and any(s.dp_bias.shape != (heads, geometry.d_head) for s in (folded.q, folded.k)):
            raise ValueError(f"{file}: invalid static bias shape")
        if (any(meta.get(k) != v for k, v in dict(identity, seed=str(seed), arm=name).items())
                or json.loads(meta.get("pool_sha256", "null")) != record["pool_sha256"]):
            raise ValueError(f"{file}: inconsistent weight metadata")
        if name == "A2":
            # train._run_identity stamps both training phases with the same pilot settings.
            identity["settings_sha256"] = meta.get("settings_sha256")
        arms[name] = folded

    masks, means = {}, {}
    with np.load(archive, allow_pickle=False) as data:
        # decompose._decompose stores the primary mask first and only that mask's means.
        if (data["def_names"][0] != "primary" or data["def_source"][0] != "offset:0"
                or data["def_tau"][0] != cfg.eval.dense_primary or data["scope_names"][0] != "both"
                or data["stage_names"][:3].tolist() != ["intact", "none", "mean"]
                or not data["computed"][0, 0, :3].all()):
            raise ValueError(f"{archive}: missing primary both-side decomposition")
        for side in ("q", "k"):
            dense, mu = data[f"dense_mask_{side}"][0], data[f"mu_{side}"]
            if (dense.dtype != np.bool_ or dense.shape != arms["A2"].side(side).b.shape
                    or mu.shape != (heads, geometry.d_head) or mu.dtype != np.float32
                    or not np.isfinite(mu).all() or mu[~dense.any(1)].any()):
                raise ValueError(f"{archive}: invalid {side} mask or stream mean")
            masks[side] = torch.as_tensor(dense, device=device)
            means[side] = torch.as_tensor(mu, device=device)
        ka = data["kl_attn_doc_head"][0, 0, :3].astype(np.float64)
        kn = data["kl_next_doc"][0, 0, :3].astype(np.float64)
        if (ka.shape != (3, docs, heads) or kn.shape != (3, docs)
                or not np.isfinite(ka).all() or not np.isfinite(kn).all()):
            raise ValueError(f"{archive}: invalid reference KLs")
    return Grid(arms["A2"], arms["A3"], masks, means, ka, kn, hashes)
