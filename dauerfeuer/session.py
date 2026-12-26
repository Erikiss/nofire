"""What every stage needs: config, paths, device, frozen model, adapter and token pool."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from .adapters import AttentionAdapter, load_model, make_adapter
from .config import ExperimentCfg, config_to_dict
from .paths import RunPaths
from .pool import MANIFEST_FILE, TokenPool
from .utils import log, pick_device, provenance, read_json, sha256_text, write_json


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-")


def config_sha(cfg: ExperimentCfg) -> str:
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
        """Fields every result file carries: ``experiment``, ``config_sha256``, ``provenance`` and
        the token pool -- ``pool_sha256``, the content hashes of its files (None for a pool that
        was never written to disk, as in unit tests), and ``pool_fingerprint``, the
        ``data.pool_fingerprint`` of the settings it was built from, wherever its manifest records
        one (every pool built by ``data.py`` does).  A session without a loaded pool takes both
        from the manifest stored in ``pool_dir`` (``pool_sha256`` None if there is none), so that
        a stored result is never compared without its pool."""
        stamp = {"experiment": self.cfg.name, "config_sha256": self.sha, "provenance": provenance()}
        manifest = self.pool.manifest if self.pool is not None else self._stored_manifest()
        stamp["pool_sha256"] = dict(manifest.get("content_sha256") or {}) or None
        if manifest.get("fingerprint") is not None:
            stamp["pool_fingerprint"] = manifest["fingerprint"]
        return stamp

    def _stored_manifest(self) -> dict:
        path = self.pool_dir / MANIFEST_FILE
        return read_json(path) if path.exists() else {}


# Files of a run directory that may exist before the first training step and stay valid when
# the config is cut (:func:`record_config`): the config itself, the adapter self-check (model and
# layer), the throughput measurement (rerun before the main grid) and the pilot's choice (checked
# against the pilot's own inputs by ``train.resolve_settings``).
PRE_TRAINING_FILES = ("config.json", "selfcheck.json", "bench.json", "pilot_choice.json")


def _normal(obj: Any) -> Any:
    """``obj`` as JSON reads it back (int keys become strings), the form ``config.json`` holds."""
    return json.loads(json.dumps(obj, sort_keys=True, default=str))


def cut_changes(old: dict, new: dict) -> list[str] | None:
    """The edits that turn the config ``old`` into ``new`` (both as :func:`config_to_dict` writes
    them) if they are only those docs/praeregistrierung.md lets change between the pilot and
    the first step of the main grid (sections 2, 12, 13): the seeds of the experiment, the
    planned seeds of single arms (``seeds``), and arms left out together with their entries in
    ``design.path`` / ``design.capacity``; one line per edit.  None for any other difference
    (another order of the remaining arms included); [] for none."""
    a, b = _normal(old), _normal(new)
    changes = []
    if a.get("seeds") != b.get("seeds"):
        changes.append(f"seeds {a.get('seeds')} -> {b.get('seeds')}")
    old_arms = {arm.get("name"): arm for arm in a.get("arms") or []}
    new_arms = {arm.get("name"): arm for arm in b.get("arms") or []}
    if set(new_arms) - set(old_arms) or [n for n in old_arms if n in new_arms] != list(new_arms):
        return None
    for name, arm in new_arms.items():
        if {**arm, "seeds": None} != {**old_arms[name], "seeds": None}:
            return None
        if arm.get("seeds") != old_arms[name].get("seeds"):
            changes.append(f"arm {name}: seeds {old_arms[name].get('seeds')} -> {arm.get('seeds')}")
    left_out = [n for n in old_arms if n not in new_arms]
    if left_out:
        changes.append(f"arms left out: {', '.join(left_out)}")
    design_a, design_b = dict(a.get("design") or {}), dict(b.get("design") or {})
    for role in ("path", "capacity"):
        kept = {rank: arm for rank, arm in (design_a.get(role) or {}).items() if arm not in left_out}
        if (design_b.get(role) or {}) != kept:
            return None
        design_a[role] = design_b[role] = None
    if design_a != design_b:
        return None
    rest = lambda d: {k: v for k, v in d.items() if k not in ("seeds", "arms", "design")}  # noqa: E731
    return changes if rest(a) == rest(b) else None


def record_config(cfg: ExperimentCfg, paths: RunPaths, allow_cuts: bool = False) -> None:
    """Write the resolved config next to the results; refuse to mix two configs in one run.

    A run directory holds the results of one config (every result file carries its hash).  The
    one exception, with ``allow_cuts`` (the experiment's own session, :func:`open_session`), is
    the step docs/praeregistrierung.md puts between the pilot (and ``dauerfeuer bench``) and the
    first step of the main grid (sections 12 and 13): when the recorded config differs from
    ``cfg`` only by :func:`cut_changes` and the directory holds nothing but
    ``PRE_TRAINING_FILES``, ``cfg`` replaces it; ``config.json`` keeps the replaced configs
    under ``history`` (hash, config, the edits, the provenance of the replacement).  Anything
    else is a ``RuntimeError`` that names the differing sections.  (A derived config, such as a
    round of the pilot, is never cut: :func:`derive_session` records it without
    ``allow_cuts``.)"""
    sha = config_sha(cfg)
    new = config_to_dict(cfg)
    if paths.config_json.exists():
        old = read_json(paths.config_json)
        if old.get("config_sha256") == sha:
            return
        stored = old.get("config") or {}
        changes = cut_changes(stored, new) if isinstance(stored, dict) else None
        results = sorted(p.name for p in paths.root.iterdir() if p.name not in PRE_TRAINING_FILES)
        if changes is None or results or not allow_cuts:
            a, b = _normal(stored), _normal(new)
            sections = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
            why = f"the config differs in {', '.join(sections) or 'its hash'}"
            if changes is not None and results:
                why += (f" (only {'; '.join(changes)}), but the directory already holds results "
                        f"({', '.join(results[:5])}{', ...' if len(results) > 5 else ''}): a cut or another seed "
                        "after the first step of the main grid is a deviation (docs/praeregistrierung.md, section 12)")
            elif changes is not None:
                why += (f" (only {'; '.join(changes)}; such a cut before the first training step is recorded only "
                        "where the experiment's own session is opened, session.open_session)")
            raise RuntimeError(
                f"{paths.root} already holds results of a different config "
                f"(stored {old.get('config_sha256', '?')[:12]}, now {sha[:12]}; {why}). "
                "Use another experiment name or output directory.")
        history = list(old.get("history") or []) + [
            {"config_sha256": old.get("config_sha256"), "config": stored, "provenance": old.get("provenance"),
             "replaced_by": {"config_sha256": sha, "changes": changes, "provenance": provenance()}}]
        write_json(paths.config_json, {"config": new, "config_sha256": sha, "provenance": provenance(),
                                       "history": history})
        log(f"{paths.config_json}: config replaced before the first training step ({'; '.join(changes)})")
        return
    write_json(paths.config_json, {"config": new, "config_sha256": sha, "provenance": provenance()})


def derive_session(sess: Session, cfg: ExperimentCfg) -> Session:
    """A session for another config that shares device, model, adapter and token pool with
    ``sess`` instead of loading them again.  ``cfg`` must name the same model (name, revision,
    layer) and the same data settings (hence the same token pool), else ``ValueError``.  Its
    config is recorded in its own run directory under the same output root, as
    :func:`open_session` does (``RuntimeError`` there for another config of the same name)."""
    if cfg.model != sess.cfg.model:
        raise ValueError(f"config {cfg.name} names model {cfg.model}, the session has {sess.cfg.model}")
    if cfg.data != sess.cfg.data:
        raise ValueError(f"config {cfg.name} has other data settings than {sess.cfg.name} (another token pool)")
    paths = RunPaths.make(sess.paths.out_root, cfg.name)
    record_config(cfg, paths)
    return Session(cfg=cfg, paths=paths, device=sess.device, model=sess.model, tokenizer=sess.tokenizer,
                   adapter=sess.adapter, pool=sess.pool)


def open_session(cfg: ExperimentCfg, out_root: str | Path, device: str | None = None,
                 need_model: bool = True, need_pool: bool = True, self_check: bool = True) -> Session:
    paths = RunPaths.make(out_root, cfg.name)
    record_config(cfg, paths, allow_cuts=True)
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
