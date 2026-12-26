"""What every stage needs: config, paths, device, frozen model, adapter and token pool."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from .adapters import AttentionAdapter, load_model, make_adapter
from .config import ExperimentCfg, config_to_dict
from .paths import RunPaths
from .pool import TokenPool
from .utils import log, pick_device, provenance, read_json, sha256_text, write_json


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-")


def config_sha(cfg: ExperimentCfg) -> str:
    import json

    return sha256_text(json.dumps(config_to_dict(cfg), sort_keys=True, default=str))


def data_tag(cfg: ExperimentCfg) -> str:
    """Directory name of the token pool: dataset, tokenizer (= model) and sizes."""
    if cfg.data.tag:
        return cfg.data.tag
    return "__".join([_slug(cfg.data.dataset), _slug(cfg.model.name),
                      f"L{cfg.data.seq_len}", f"N{cfg.data.train_tokens}"])


@dataclass
class Session:
    cfg: ExperimentCfg
    paths: RunPaths
    device: torch.device
    model: nn.Module | None
    tokenizer: Any
    adapter: AttentionAdapter | None
    pool: TokenPool | None

    @property
    def sha(self) -> str:
        return config_sha(self.cfg)

    @property
    def pool_dir(self) -> Path:
        return self.paths.data_root / data_tag(self.cfg)

    def stamp(self) -> dict:
        """Fields every result file carries."""
        stamp = {"experiment": self.cfg.name, "config_sha256": self.sha, "provenance": provenance()}
        if self.pool is not None:
            # None for pools that were never written to disk (unit tests)
            stamp["pool_sha256"] = dict(self.pool.manifest.get("content_sha256") or {}) or None
        return stamp


def record_config(cfg: ExperimentCfg, paths: RunPaths) -> None:
    """Write the resolved config next to the results; refuse to mix two configs in one run."""
    sha = config_sha(cfg)
    if paths.config_json.exists():
        old = read_json(paths.config_json)
        if old.get("config_sha256") != sha:
            raise RuntimeError(
                f"{paths.root} already holds results of a different config "
                f"(stored {old.get('config_sha256', '?')[:12]}, now {sha[:12]}). "
                "Use another experiment name or output directory.")
        return
    write_json(paths.config_json, {"config": config_to_dict(cfg), "config_sha256": sha,
                                   "provenance": provenance()})


def open_session(cfg: ExperimentCfg, out_root: str | Path, device: str | None = None,
                 need_model: bool = True, need_pool: bool = True, self_check: bool = True) -> Session:
    paths = RunPaths.make(out_root, cfg.name)
    record_config(cfg, paths)
    dev = pick_device(device)
    model = tok = adapter = pool = None
    if need_pool:
        from .data import load_pool  # data imports data_tag from this module at import time

        pool = load_pool(cfg, paths.data_root / data_tag(cfg))  # refuses a pool of another fingerprint
    if need_model:
        model, tok = load_model(cfg.model.name, cfg.model.revision, dev)
        adapter = make_adapter(model, cfg.model.layer).to(dev)
        if self_check and pool is not None and not paths.selfcheck_json.exists():
            ids = pool.eval_windows(0, n_docs=min(2, pool.n_docs)).to(dev)
            report = adapter.self_check(model, ids)
            write_json(paths.selfcheck_json, {**report, "provenance": provenance()})
            log(f"adapter self-check passed: {report}")
    return Session(cfg=cfg, paths=paths, device=dev, model=model, tokenizer=tok, adapter=adapter, pool=pool)
