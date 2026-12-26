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
# the config is cut or its rule switches are set (:func:`record_config`): the config itself, the
# adapter self-check (model and layer), the throughput measurement (rerun before the main grid) and
# the pilot's choice (checked against the pilot's own inputs by ``train.resolve_settings``).
PRE_TRAINING_FILES = ("config.json", "selfcheck.json", "bench.json", "pilot_choice.json")

# What the training writes into the ``meta.json`` of an arm that did not run
# (docs/praeregistrierung.md, section 4 "Gelaufen, austrainiert", and section 12): ``diverged``
# (``{"step", "error"}``) for an arm whose loss or gradient was not finite, ``not_trained``
# (``{"reason"}``) for a budget arm whose budget source did not run.  Such an arm has no weight
# file, is never trained again, and every later stage skips it (:func:`arm_not_run`).
NOT_RUN_KEYS = ("diverged", "not_trained")


def arm_not_run(paths: RunPaths, seed: int, arm: str) -> tuple[str, dict] | None:
    """``(key, record)`` if the ``meta.json`` of (``seed``, ``arm``) under ``paths`` records that
    the arm did not run: ``("diverged", {"step", "error"})`` or ``("not_trained", {"reason"})``
    (:data:`NOT_RUN_KEYS`; a record that is not a mapping is returned as ``{"error": text}`` /
    ``{"reason": text}``).  None if the meta file records neither, and if there is no meta file."""
    path = paths.arm_meta(seed, arm)
    if not path.exists():
        return None
    meta = read_json(path)
    for key in NOT_RUN_KEYS:
        record = meta.get(key) if isinstance(meta, dict) else None
        if record is not None:
            return key, (dict(record) if isinstance(record, dict) else
                         {("error" if key == "diverged" else "reason"): str(record)})
    return None


def not_run_text(state: tuple[str, dict]) -> str:
    """What :func:`arm_not_run` found, as a phrase for a log line: "its training diverged at step
    <s> (<error>)" or "it was not trained (<reason>)"."""
    key, record = state
    if key == "diverged":
        return f"its training diverged at step {record.get('step')} ({record.get('error')})"
    return f"it was not trained ({record.get('reason')})"


def _normal(obj: Any) -> Any:
    """``obj`` as JSON reads it back (int keys become strings), the form ``config.json`` holds."""
    return json.loads(json.dumps(obj, sort_keys=True, default=str))


def cut_changes(old: dict, new: dict) -> list[str] | None:
    """The edits that turn the config ``old`` into ``new`` (both as :func:`config_to_dict` writes
    them) if they are only those docs/praeregistrierung.md lets change between the pilot and
    the first step of the main grid (sections 2, 12, 13): the seeds of the experiment, the
    planned seeds of single arms (``seeds``), arms left out together with their entries in
    ``design.path`` / ``design.capacity``, and the switches of the decision rule (the ``rule``
    section, section 13); one line per edit, ``rule.<key>: <old> -> <new>`` per changed switch (a
    switch missing on one side, e.g. in a config recorded before the section existed, is
    ``None`` there).  None for any other difference (another order of the remaining arms
    included; also the centring of the encoder input and the budget mode, which are decided
    before the pilot); [] for none."""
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
    rule_a, rule_b = a.get("rule"), b.get("rule")
    if not isinstance(rule_a or {}, dict) or not isinstance(rule_b or {}, dict):
        return None
    rule_a, rule_b = rule_a or {}, rule_b or {}
    changes += [f"rule.{key}: {rule_a.get(key)} -> {rule_b.get(key)}" for key in sorted(set(rule_a) | set(rule_b))
                if rule_a.get(key) != rule_b.get(key)]
    rest = lambda d: {k: v for k, v in d.items() if k not in ("seeds", "arms", "design", "rule")}  # noqa: E731
    return changes if rest(a) == rest(b) else None


def cuts_not_allowed(cfg: ExperimentCfg) -> list[str]:
    """Why section 12 of docs/praeregistrierung.md does not allow the plan of the main grid
    ``cfg`` (one English line each; empty if it does): ``endpoints.cuts_not_allowed`` of the
    design of the analysis (``collect.design_of(cfg)``, with the planned seeds of every arm)
    and the seeds of the experiment.  Section 12 cuts only when the projection is above 48 hours on
    the GPU of the main grid, and then the ranks 2 and 4 (A4r2, A4r4, K2, K4); it never cuts A1, A2, A2dense, A3,
    K0, A4r1, K1, A4r8, K8, LIN, A1c5 and A2c5 (the rule itself is ``endpoints.cuts_not_allowed``).
    A design without cap or budget arm has no such design: then the line says that section 12
    never cuts these two roles."""
    from . import collect, endpoints  # the analysis modules are not needed to open a session otherwise

    design = collect.design_of(cfg)
    if design is None:
        missing = [role for role in ("cap", "budget") if getattr(cfg.design, role) is None]
        return [f"design.{' and design.'.join(missing)} name no arm; section 12 never cuts the cap arm and the "
                "budget arm"]
    return endpoints.cuts_not_allowed(design, list(cfg.seeds))


def record_config(cfg: ExperimentCfg, paths: RunPaths, allow_cuts: bool = False) -> None:
    """Write the resolved config next to the results; refuse to mix two configs in one run.

    A run directory holds the results of one config (every result file carries its hash).  The
    one exception, with ``allow_cuts`` (the experiment's own session, :func:`open_session`), is
    the step docs/praeregistrierung.md puts between the pilot (and ``dauerfeuer bench``) and the
    first step of the main grid (sections 2, 12 and 13: seeds, cuts and the switches of the
    decision rule): when the recorded config differs from ``cfg`` only by :func:`cut_changes`
    and the directory holds nothing but ``PRE_TRAINING_FILES``, ``cfg`` replaces it;
    ``config.json`` keeps the replaced configs under ``history`` (hash, config, the edits, the
    provenance of the replacement).  Anything else is a ``RuntimeError`` that names the
    differing sections.  (A derived config, such as a round of the pilot, is never cut:
    :func:`derive_session` records it without ``allow_cuts``.)

    With ``allow_cuts``, the plan of a main grid (``design.kind`` "main_grid") is recorded only
    if section 12 allows it, both when it replaces the recorded config and when it is the first
    config of the directory: otherwise ``RuntimeError`` listing the reasons
    (:func:`cuts_not_allowed`), and nothing is written."""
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
                        f"({', '.join(results[:5])}{', ...' if len(results) > 5 else ''}): a cut, another seed or "
                        "another switch of the decision rule after the first step of the main grid is a deviation "
                        "(docs/praeregistrierung.md, sections 12 and 13)")
            elif changes is not None:
                why += (f" (only {'; '.join(changes)}; such a cut before the first training step is recorded only "
                        "where the experiment's own session is opened, session.open_session, and so is a switch of "
                        "the decision rule)")
            raise RuntimeError(
                f"{paths.root} already holds results of a different config "
                f"(stored {old.get('config_sha256', '?')[:12]}, now {sha[:12]}; {why}). "
                "Use another experiment name or output directory.")
        _refuse_plan(cfg, paths, changes)
        history = list(old.get("history") or []) + [
            {"config_sha256": old.get("config_sha256"), "config": stored, "provenance": old.get("provenance"),
             "replaced_by": {"config_sha256": sha, "changes": changes, "provenance": provenance()}}]
        write_json(paths.config_json, {"config": new, "config_sha256": sha, "provenance": provenance(),
                                       "history": history})
        log(f"{paths.config_json}: config replaced before the first training step ({'; '.join(changes)})")
        return
    if allow_cuts:
        _refuse_plan(cfg, paths, None)
    write_json(paths.config_json, {"config": new, "config_sha256": sha, "provenance": provenance()})


def _refuse_plan(cfg: ExperimentCfg, paths: RunPaths, changes: list[str] | None) -> None:
    """``RuntimeError`` if ``cfg`` is a main grid (``design.kind`` "main_grid") whose plan
    section 12 does not allow (:func:`cuts_not_allowed`); ``changes`` are the edits of the cut
    that is being recorded (None for the first config of the directory)."""
    if cfg.design.kind != "main_grid":
        return
    refused = cuts_not_allowed(cfg)
    if refused:
        what = f"the cut of the main grid ({'; '.join(changes)})" if changes else "the plan of the main grid"
        raise RuntimeError(
            f"{paths.root}: {what} is not one that docs/praeregistrierung.md, section 12 allows, so it is not "
            f"recorded: {'; '.join(refused)}. Section 12 cuts only when the projection is above 48 hours on the "
            "GPU of the main grid, and then the ranks 2 and 4 (A4r2, A4r4, K2, K4); it never cuts A1, A2, A2dense, A3, "
            "K0, A4r1, K1, A4r8, K8, LIN, A1c5 or A2c5")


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


# The fields of the session's stamp (``Session.stamp``) that ``selfcheck.json`` must carry to
# count as the self-check of the session; ``pool_fingerprint`` is None on both sides where the
# pool records none.
SELFCHECK_STAMP = ("experiment", "config_sha256", "pool_sha256", "pool_fingerprint")


def run_self_check(sess: Session) -> dict:
    """The adapter self-check of the session (``adapter.self_check`` on the first two
    evaluation windows, at most the pool's documents), kept in ``sess.paths.selfcheck_json``
    together with the session's stamp (``Session.stamp``: experiment, config hash, pool hashes,
    pool fingerprint where recorded, provenance).  Run and written when the file is missing,
    cannot be read, or records another value of any field of :data:`SELFCHECK_STAMP` than the
    session has (also a file written before the stamp was recorded); otherwise left as it is.
    Returns the file's content."""
    path = sess.paths.selfcheck_json
    stamp = sess.stamp()
    want = _normal({k: stamp.get(k) for k in SELFCHECK_STAMP})
    if path.exists():
        try:
            stored = read_json(path)
        except ValueError:
            stored = None
        got = _normal({k: stored.get(k) for k in SELFCHECK_STAMP}) if isinstance(stored, dict) else None
        if got == want:
            return stored
        differ = [k for k in SELFCHECK_STAMP if got is None or got[k] != want[k]]
        log(f"{path} was written for other inputs ({', '.join(differ)} differ from this session's): the adapter "
            "self-check runs again")
    ids = sess.pool.eval_windows(0, n_docs=min(2, sess.pool.n_docs)).to(sess.device)
    report = sess.adapter.self_check(sess.model, ids)
    write_json(path, {**report, **stamp})
    log(f"adapter self-check passed: {report}")
    return read_json(path)


def open_session(cfg: ExperimentCfg, out_root: str | Path, device: str | None = None,
                 need_model: bool = True, need_pool: bool = True, self_check: bool = True) -> Session:
    """The session of ``cfg`` under ``out_root``: records the config (:func:`record_config`,
    cuts allowed), loads the token pool (``need_pool``) and the model with its adapter
    (``need_model``) on ``device`` (default: CUDA if available), and with both loaded and
    ``self_check`` keeps the adapter self-check current (:func:`run_self_check`)."""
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
    sess = Session(cfg=cfg, paths=paths, device=dev, model=model, tokenizer=tok, adapter=adapter, pool=pool)
    if need_model and self_check and pool is not None:
        run_self_check(sess)
    return sess
