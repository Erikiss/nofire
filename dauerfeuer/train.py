"""Training of the arms and the throughput benchmark.

All arms of a phase are trained CONCURRENTLY on the same frozen-prefix activations: every
step runs the frozen network once up to the replaced layer, computes the native attention
pattern and block output once, and then takes one optimiser step per arm, one arm after the
other (only one arm's graph is alive at a time).  Arms of one seed are therefore paired: same
calibration tokens, same ICA basis, same data order.  Phase 1 holds the arms without a
budget, phase 2 the budget arms, whose budget is measured on the trained source arm: an arm
of phase 1 of the same experiment, or (``budget_from: "<experiment>:<arm>"``) the trained arm
of another experiment under the same output root, same seed.

Per seed and phase (``run_training``):

1. calibration inputs of the layer (:func:`calibration_inputs`) and the ICA basis
   (``paths.basis(seed)``, fitted once per seed and reused);
2. one student per arm planned for the seed (``cfg.planned``; ``init_ica.build_student``,
   deterministic);
3. ``total_steps`` optimiser steps; batch ``i`` is ``pool.order(seed)[i*B:(i+1)*B]``; the loss
   of an arm is ``w_pattern * mean KL(native pattern || pattern) + w_output * output NMSE
   + coef * (hinge_q + hinge_k)``, the hinges with the straight-through carrier of
   :func:`_carrier`;
4. a checkpoint every ``ckpt_every`` steps (``paths.train_ckpt``), a JSON line per arm every
   ``log_every`` steps (``paths.train_log``);
5. at the end: held-out numbers on ``pool.stream_val`` with the folded weights, folded weights
   (``paths.weights``), ``paths.arm_meta`` and the done marker ``paths.train_done``.

Files written (``<run>/seed<k>/``): ``basis.pt``, ``train/phase<p>.ckpt.pt``,
``train/phase<p>.log.jsonl``, ``train/phase<p>.done.json``, ``train/budgets.json``,
``arms/<arm>/weights.safetensors`` (only for an arm that ran), ``arms/<arm>/meta.json``; and
``<run>/bench.json`` and, for the main grid, ``<run>/calibration_pin.json``.

Settings.  Learning-rate factor (``lr_scale``) and hinge coefficient (``cap_coef``) of an arm
come from the pilot's choice when the config has a ``pilot`` section, else from the arm itself
(:func:`resolve_settings`).  A choice whose gate is not clear (rules 5 and 6 of the pilot), or
that has no chosen setting for some arm (it then trains with the nearest setting of its family,
the setting of the cap arm of its family or the config's base values: docs/praeregistrierung.md,
section 10, rule 5), is refused unless ``accept_blockers``; only the cap arm of a calibration run
(``design.reference``) trains with the nearest setting without that decision (section 10,
"Kalibrierung").  The main grid (``design.calibration``) is refused while its calibration has
not passed unless ``accept_calibration`` (:func:`calibration_blockers`).  Both are decisions to
train anyway and are recorded in every ``meta.json``.  Every ``meta.json`` of the main grid also
records the fingerprint of the calibration report that existed before the main grid's first
training step (``calibration_sha256``, :mod:`dauerfeuer.pins`; null without one): for the
measuring chain counts that calibration (section 10).  The first training call of the main grid
records it in ``<run>/calibration_pin.json`` before that step, and every later call writes the
recorded value, whatever the report says by then (:func:`_pin_calibration`).

Identity of the products.  Every product records the inputs it was made from
(:func:`_identity`): the fields of ``sess.stamp()`` other than ``provenance`` (experiment,
config hash, content hashes and fingerprint of the token pool) and ``student_format``
(``neurons.STUDENT_FORMAT``, the parametrisation of the student); the training products
(checkpoints, done markers, ``budgets.json``, meta and weight files) also ``settings_sha256``,
the hash of the resolved settings of all arms, and ``trainer_format`` (``TRAINER_FORMAT``, the
version of the update rule; :func:`_run_identity`).  JSON files carry them at
the top level, weight files as safetensors metadata (other values than strings as JSON),
``basis.pt`` and checkpoints as top-level entries.  Before any work :func:`run_training` checks
the existing done markers, ``budgets.json``, meta and weight files of the requested seeds and
refuses (``RuntimeError`` naming files and fields) to skip, continue or pair with products of
other inputs; ``force`` exempts the products of the phases it retrains.  ``basis.pt`` is checked
when it is read and is never exempt (a forced run keeps the basis).  A checkpoint of another
config is ignored (that phase restarts at step 0 and overwrites it); one of the same config and
other inputs (another token pool, student format or settings) is refused.

Consistency rules beyond plain resumption:

* a phase counts as finished if its done marker and the meta file of every planned arm exist,
  and the weights of every such arm that the done marker does not list as not run (phase 2 also
  ``budgets.json``).  A finished phase with a missing output file is finalised again from its
  final checkpoint; without one, ``RuntimeError`` (restore the files or retrain with ``force``)
  instead of an implicit retraining of every arm;
* finalising never rewrites a weight file that already holds exactly the same tensors and
  metadata (later stages identify a weight file by the hash of its bytes, and safetensors
  writes its metadata in no fixed order);
* pairing with the budget sources: ``budgets.json``, the meta file of every budget arm and the
  phase-2 checkpoint record the :func:`_weights_sha256` (a hash over the tensors) of the
  budget-source weights they were made against.  Phase-2 products are removed only when such a
  record differs from the source weights on disk (e.g. phase 1 or the source experiment was
  retrained with other results) or with ``force``, never because a file is missing: a lost
  ``budgets.json`` is measured again and must equal the budgets recorded by the trained arms
  (:func:`_prepare_budgets`);
* an arm whose loss or gradient is not finite at some step diverges (docs/praeregistrierung.md,
  section 12, and section 4, "Gelaufen, austrainiert"): it stops before that optimiser step (no
  NaN ever reaches a checkpoint) and has not run, while the other arms of the phase are trained
  to the end and finalised.  Its ``meta.json`` records ``diverged`` (``{"step", "error"}``), it
  gets no weight file (one from an earlier run is deleted, with the evaluation, decomposition and
  pair check made from it), and the done marker of the phase, written as for any other phase,
  lists it under ``diverged``.  A diverged arm is never trained again: the checkpoint records it
  next to the next step of every arm (``arm_steps``), written at once after the step in which
  it diverged (not only at the next regular checkpoint), so neither a resumed run -- also after
  an interruption right after the divergence -- nor a rerun takes another step of it; only
  ``force`` retrains the whole phase from step 0.  A budget arm whose budget source did not run
  (an arm of this experiment or of another one, same seed, whose ``meta.json`` records
  ``diverged`` or ``not_trained``: ``session.arm_not_run``) is not trained and has not run
  either: its ``meta.json`` records ``not_trained`` (``{"reason"}``), it gets no weight file (nor
  results, as above), and the done marker of phase 2 lists it under ``not_trained``.  The
  training goes on with the later phases and seeds; :func:`run_training` returns both kinds of
  arms.

Precision.  The measurements of the trainer (calibration inputs, ICA basis, initial statistics
of the students, budgets, held-out numbers) run in IEEE float32 without autocast, whatever the
process has set (``precision.ieee_float32``); the held-out pattern KL is float64
(``measure.pattern_kl64``).  Only the training steps use the autocast prefix and TF32 matrix
products (CUDA only, :func:`_tf32_matmul`).

Constraint check.  ``meta.json`` states whether a cap or budget arm keeps its constraint on the
held-out stream (``constraint``, :func:`_constraint`); a violation is logged as a WARNING.  It
is a flag for the reader, not the preregistered acceptance rule (``gates.cap_holds``,
``gates.parity_holds``), which the analysis applies to the same held-out numbers.

Undefined entries of log lines and meta files are NaN (stored as the string ``"NaN"``, see
``utils.write_json`` / ``utils.as_float``): firing-rate statistics of the linear control,
``frac_over_cap`` of arms without a per-neuron cap and ``budget_gap_min`` of arms without a
budget.  The log entry ``n_over`` has two meanings (see :func:`_batch_rate_stats`): a count of
neurons for cap arms, a rate difference for budget arms.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
import math
import re
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import torch
from safetensors import safe_open

from . import losses, precision
from .adapters.base import AttentionAdapter
from .config import RESERVED_BUDGET_KEYS, ArmSpec, ExperimentCfg, TrainCfg, budget_source
from .gates import HEAD_RATIO
from .init_ica import Basis, build_student, fit_basis
from .measure import batches, pattern_kl64
from .neurons import STUDENT_FORMAT, FoldedQK, QKNeurons, QKSide, load_folded, save_folded
from .optim import build_optimizer, lr_factor, set_lr
from .paths import RunPaths
from .pins import calibration_report_path, read_calibration_fingerprint
from .session import Session, arm_not_run
from .utils import (atomic_torch_save, atomic_write_text, log, read_json, seed_everything, sha256_text, torch_load,
                    write_json)

CALIB_MAX_TOKENS = 200_000  # calibration rows kept per seed (more are subsampled)
CAP_TOLERANCE = 1.15  # a neuron with held-out rate above CAP_TOLERANCE x cap is over its cap (frac_over_cap)
BUDGET_RECHECK_TOL = 1e-6  # budgets measured again must equal those recorded by the trained arms this closely
BENCH_WARMUP_STEPS = 3  # untimed steps before the benchmark starts its clock
PHASES = (1, 2)
SIDES = ("q", "k")
AUTOCAST_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": None}
BUDGETS_KEYS = ("seed", "n_tokens", "weights_sha256", "matmul_tf32")  # top-level keys of budgets.json next to the stamp
# Version of the training procedure, recorded by every training product (``trainer_format``):
# products made by another version from the same inputs are neither skipped, continued nor
# paired with.  Change it whenever the trainer computes other updates from the same inputs.
# "pinned-carrier-1": the straight-through carrier of the hinges on a pinned side is the
# threshold (:func:`_carrier`; before, the mean pre-activation over all positions).
TRAINER_FORMAT = "pinned-carrier-1"
NAN = float("nan")
# The blocker of the pilot's gate when no cap setting holds (``gates.pilot_gate``); it does not stop
# the calibration run, whose Arm 1 then runs with the nearest setting (docs/praeregistrierung.md,
# section 10, "Kalibrierung").
NO_CAP_BLOCKER = "Bei keiner Einstellung hält der Deckel."
# File in the run directory of a main grid that records the calibration it started with
# (:func:`_pin_calibration`).
CALIBRATION_PIN_FILE = "calibration_pin.json"


class TrainingInterrupted(RuntimeError):
    """Raised by the private ``_stop_after`` argument of :func:`run_training` (tests only)."""


@dataclass
class _Arm:
    """One arm while it is being trained."""

    spec: ArmSpec
    student: QKNeurons
    opt: Any
    coef: float  # coefficient of the firing-rate hinge
    init_diag: dict[str, float]
    budget: dict[str, torch.Tensor] | None = None  # side -> [H] target mean rate per head
    budget_start: dict[str, torch.Tensor] | None = None  # side -> [H] mean rate per head at init


# ---------------------------------------------------------------------------- small helpers
def _parts(sess: Session):
    if sess.model is None or sess.adapter is None or sess.pool is None:
        raise ValueError("training needs a session with model, adapter and token pool")
    return sess.model, sess.adapter, sess.pool


def total_steps(sess: Session) -> int:
    """Optimiser steps of one phase: one pass over the training pool in batches of
    ``cfg.train.batch_seqs`` sequences (a trailing partial batch is dropped), limited by
    ``cfg.train.max_steps``."""
    tcfg = sess.cfg.train
    _, _, pool = _parts(sess)
    if tcfg.batch_seqs < 1:
        raise ValueError(f"train.batch_seqs must be >= 1, got {tcfg.batch_seqs}")
    total = pool.n_train // tcfg.batch_seqs
    if tcfg.max_steps is not None:
        total = min(total, tcfg.max_steps)
    if total < 1:
        raise ValueError(f"no training step possible: {pool.n_train} training sequences, "
                         f"batch_seqs={tcfg.batch_seqs}, max_steps={tcfg.max_steps}")
    return total


def _budget_sources(cfg, seed: int | None = None) -> list[str]:
    """The ``budget_from`` values of the budget arms (planned for ``seed``, if given), each
    once, in the order the arms name them: arm names of this config and
    ``"<experiment>:<arm>"`` of external sources."""
    out: list[str] = []
    for a in cfg.arms:
        if a.budget_from is not None and (seed is None or cfg.planned(seed, a.name)) and a.budget_from not in out:
            out.append(a.budget_from)
    return out


def _check_inputs(sess: Session) -> None:
    """Errors of the config or the token pool that would otherwise surface only after (part of)
    the training, raised as ``ValueError`` before any work (``ExperimentCfg.validate`` rejects
    the config errors too; a config built in code can skip it):

    * no training step possible (:func:`total_steps`), ``train.ckpt_every`` or
      ``train.log_every`` below 1;
    * a token pool of another sequence length than ``cfg.data.seq_len``, or an empty held-out
      stream (the budgets and the held-out numbers are measured on it);
    * a ReLU arm with neither ``rate_cap`` nor ``budget_from`` (the design has no unconstrained
      ReLU arm);
    * a budget source of this config that is not a ReLU arm (the linear control has no firing
      rates), or a budget source whose name is a reserved top-level key of ``budgets.json``."""
    _, _, pool = _parts(sess)
    cfg, tcfg = sess.cfg, sess.cfg.train
    total_steps(sess)
    if tcfg.ckpt_every < 1 or tcfg.log_every < 1:
        raise ValueError(f"train.ckpt_every and train.log_every must be >= 1, got {tcfg.ckpt_every}, {tcfg.log_every}")
    if pool.seq_len != cfg.data.seq_len:
        raise ValueError(f"token pool has seq_len {pool.seq_len}, the config says {cfg.data.seq_len}")
    if pool.stream_val.shape[0] < 1:
        raise ValueError("the held-out stream (pool.stream_val) is empty: neither budgets nor held-out numbers "
                         "can be measured")
    free = [a.name for a in cfg.arms if a.activation == "relu" and a.rate_cap is None and a.budget_from is None]
    if free:
        raise ValueError(f"arms {free}: a ReLU arm needs rate_cap or budget_from (an unconstrained ReLU arm is not "
                         "part of the design)")
    sources = _budget_sources(cfg)
    linear = [name for name in sources if budget_source(name)[0] is None and cfg.arm(name).activation != "relu"]
    if linear:
        raise ValueError(f"budget sources {linear} have no firing rates (activation identity)")
    clash = (set(RESERVED_BUDGET_KEYS) | set(sess.stamp()) | set(BUDGETS_KEYS)) & set(sources)
    if clash:
        raise ValueError(f"arm names {sorted(clash)} collide with reserved keys of budgets.json")


def prefix_autocast_dtype(tcfg: TrainCfg, device: torch.device) -> torch.dtype | None:
    """Autocast dtype of the frozen prefix during training: ``cfg.train.prefix_autocast`` on
    CUDA, always ``None`` (plain float32) elsewhere."""
    if device.type != "cuda":
        return None
    return AUTOCAST_DTYPES[tcfg.prefix_autocast]


def _matmul_precision() -> str | None:
    """``torch.get_float32_matmul_precision()``, or None where torch refuses to report it
    (newer versions, while the legacy TF32 switches and the precision setting disagree)."""
    try:
        return torch.get_float32_matmul_precision()
    except RuntimeError:
        return None


@contextlib.contextmanager
def _tf32_flags(matmul: bool, cudnn: bool | None = None) -> Iterator[None]:
    """Legacy switches (torch without per-backend float32 settings): set
    ``torch.backends.cuda.matmul.allow_tf32`` to ``matmul`` (and, unless ``cudnn`` is None,
    ``torch.backends.cudnn.allow_tf32`` to ``cudnn``) while the body runs; afterwards both
    switches and the float32 matmul precision are what they were.  The matmul switch is coupled
    to the precision, so the precision is set back by name whenever restoring the switch alone
    did not bring it back (e.g. "medium" becomes "high")."""
    old_matmul, old_cudnn = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    old_precision = _matmul_precision()
    torch.backends.cuda.matmul.allow_tf32 = matmul
    if cudnn is not None:
        torch.backends.cudnn.allow_tf32 = cudnn
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_matmul
        torch.backends.cudnn.allow_tf32 = old_cudnn
        if old_precision is not None and _matmul_precision() != old_precision:
            torch.set_float32_matmul_precision(old_precision)


@contextlib.contextmanager
def _tf32_matmul(device: torch.device) -> Iterator[None]:
    """TF32 matrix products on CUDA while the body runs (the training steps), restored
    afterwards; nothing changes on other devices.  Where torch keeps per-backend float32
    settings (``precision.fp32_backend_settings``), the cuBLAS setting is set to "tf32" and put
    back to its value before; this works nested inside ``precision.ieee_float32()``, which set
    it to "ieee".  Older torch versions have only the legacy switch (:func:`_tf32_flags`)."""
    if device.type != "cuda":
        yield
        return
    backends = precision.fp32_backend_settings()
    if "cuda.matmul" not in backends:
        with _tf32_flags(True):
            yield
        return
    setting = backends["cuda.matmul"]
    old = setting.fp32_precision
    setting.fp32_precision = "tf32"
    try:
        yield
    finally:
        setting.fp32_precision = old


def _cuda_matmul_tf32(device: torch.device) -> bool:
    """Whether float32 matrix products on ``device`` may run in TF32 right now: False off CUDA;
    on CUDA the per-backend cuBLAS setting where torch has one (anything but "ieee" counts:
    "none" inherits a parent setting that may be "tf32"), else the legacy switch."""
    if device.type != "cuda":
        return False
    backends = precision.fp32_backend_settings()
    if "cuda.matmul" in backends:
        return backends["cuda.matmul"].fp32_precision != "ieee"
    return bool(torch.backends.cuda.matmul.allow_tf32)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _encode(obj: Any) -> Any:
    """Plain JSON data with non-finite floats as the strings ``utils.as_float`` decodes."""
    if isinstance(obj, dict):
        return {str(k): _encode(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_encode(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return "NaN" if obj != obj else ("Infinity" if obj > 0 else "-Infinity")
    return obj


def _append_log(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(_encode(record), sort_keys=True, allow_nan=False) + "\n")


def read_log(path: Path) -> list[dict]:
    """All complete records of a training log (a line cut off by a crash is dropped)."""
    records = []
    if not path.exists():
        return records
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def _truncate_log(path: Path, arm_steps: dict[str, int]) -> None:
    """Keep only the records of each arm's steps before its next step ``arm_steps[arm]``
    (steps that are run again after a resume must not appear twice)."""
    if not path.exists():
        return
    kept = [r for r in read_log(path) if r["step"] < arm_steps.get(r["arm"], 0)]
    if kept:
        atomic_write_text(path, "".join(json.dumps(r, sort_keys=True, allow_nan=False) + "\n" for r in kept))
    else:
        path.unlink()


# ---------------------------------------------------------------------------- settings (pilot)
def _pilot_command(sess: Session, experiment: str) -> str:
    return f"dauerfeuer pilot --config <config of {experiment}> --out {sess.paths.out_root}"


def _read_choice(sess: Session, require: bool) -> tuple[dict | None, Path]:
    """The ``pilot_choice.json`` that holds this config's settings and its path; ``(None,
    path)`` if it is missing and not ``require``d.  Refused (``RuntimeError``): a missing file
    when ``require``d (naming the pilot command), an incomplete file, and a choice made from
    other pilot inputs (``pilot.pilot_inputs_sha256``: the sections and role arms the pilot's
    rounds are derived from, and the student and trainer formats).  For a pilot of its own the
    choice must carry this session's experiment, token pool (``pool_sha256``, and
    ``pool_fingerprint`` where recorded) and the pilot inputs of this config; for the pilot of
    another experiment (``pilot.source``) the pilot inputs of that experiment's recorded config
    (its ``config.json``).  The config hash itself is not compared: the cuts and seeds
    docs/praeregistrierung.md (sections 2, 12, 13) lets change after the pilot leave the choice
    valid (``session.record_config``)."""
    from .config import config_from_dict
    from .pilot import pilot_inputs_sha256

    pilot = sess.cfg.pilot
    experiment = pilot.source or sess.cfg.name
    paths = RunPaths.make(sess.paths.out_root, experiment)
    path = paths.pilot_choice_json
    if not path.exists():
        if not require:
            return None, path
        raise RuntimeError(f"no pilot choice for {sess.cfg.name}: {path} is missing. The learning-rate factor and "
                           f"the hinge coefficient of the arms are chosen by the pilot of {experiment}; run "
                           f"`{_pilot_command(sess, experiment)}` first and review its result")
    choice = read_json(path)
    pending = (choice.get("gate") or {}).get("pending")
    if choice.get("complete") is not True or pending != []:
        raise RuntimeError(f"{path} is not a complete pilot choice (complete={choice.get('complete')}, "
                           f"pending={pending}); finish the pilot: `{_pilot_command(sess, experiment)}`")
    if pilot.source is None:
        want = {k: v for k, v in sess.stamp().items() if k not in ("provenance", "config_sha256")}
        want["pilot_inputs_sha256"] = pilot_inputs_sha256(sess.cfg)
    else:
        if not paths.config_json.exists():
            raise RuntimeError(f"{path}: the pilot's experiment {experiment} has no recorded config "
                               f"({paths.config_json} is missing)")
        want = {"pilot_inputs_sha256": pilot_inputs_sha256(config_from_dict(read_json(paths.config_json)["config"],
                                                                            str(paths.config_json)))}
    differ = [k for k, v in want.items() if choice.get(k) != v]
    if differ:
        raise RuntimeError(f"{path} was made from other inputs than the pilot of {experiment} has now "
                           f"({', '.join(differ)} differ: pilot_inputs_sha256 covers model, data, train, eval and "
                           "pilot sections, the arms of the design roles the pilot trains, and the student and "
                           "trainer formats); rerun the pilot: "
                           f"`{_pilot_command(sess, experiment)} --force` (--force retrains its rounds)")
    return choice, path


def _setting(entry: Any, family: str, path: Path, with_coef: bool) -> tuple[float, float | None]:
    """``(lr_factor, coef)`` of one entry of a pilot choice, checked: a positive finite factor
    and (``with_coef``) a non-negative finite coefficient, else ``RuntimeError``."""
    if not isinstance(entry, dict):
        raise RuntimeError(f"{path}: entry {family!r} is {entry!r}, not a setting")
    factor, coef = entry.get("lr_factor"), entry.get("coef")
    ok = isinstance(factor, (int, float)) and math.isfinite(factor) and factor > 0
    if with_coef:
        ok = ok and isinstance(coef, (int, float)) and math.isfinite(coef) and coef >= 0
    if not ok:
        raise RuntimeError(f"{path}: entry {family!r} holds lr_factor={factor!r}, coef={coef!r}")
    return float(factor), (float(coef) if with_coef else None)


def _family(spec: ArmSpec, design) -> str:
    """Pilot family of an arm (docs/praeregistrierung.md, section 10, rules 4 and 5): "alt_cap"
    for the arm ``design.alt_cap`` (the cap arm at the alternative cap), "alt_budget" for
    ``design.alt_budget`` (its budget arm), else "linear" (identity), "cap" (per-neuron cap) or
    "budget"."""
    if spec.name == design.alt_cap:
        return "alt_cap"
    if spec.name == design.alt_budget:
        return "alt_budget"
    if spec.activation != "relu":
        return "linear"
    if spec.rate_cap is not None:
        return "cap"
    if spec.budget_from is not None:
        return "budget"
    raise ValueError(f"arm {spec.name}: a ReLU arm needs rate_cap or budget_from")


def _entries(family: str, choice: dict) -> list[tuple[str, str]]:
    """The entries of the pilot choice ``choice`` an arm of ``family`` (:func:`_family`) takes its
    setting from, in order, as ``(key of the choice, entry recorded)``; the first key whose value
    is not null wins (docs/praeregistrierung.md, section 10, rule 5), and without any the arm keeps
    the config's base values (entry "config"):

        cap          cap, cap_nearest
        budget       budget, cap (entry "cap_fallback" when the pilot had a budget arm,
                     ``roles.budget``; "cap" when it had none), cap_nearest
        linear       linear, cap, cap_nearest (the factor only)
        alt_cap      alt_cap, alt_cap_nearest
        alt_budget   alt_budget, alt_cap (entry "alt_cap_fallback"), alt_cap_nearest

    A key the choice does not have counts as null (W3c L.3): a choice without ``alt_cap`` (or
    ``alt_budget``), such as a file written before the pilot trained the 5 % pair, delivered no
    setting of that family, so an arm of the 5 % pair never takes a setting of the 7 % families;
    without any entry of its own order it keeps the config's base values, a decision
    (:func:`resolve_settings`; section 10, rule 5: "Nur wenn keine Einstellung der Familie
    geliefert hat, gelten die Grundwerte der Konfiguration")."""
    cap = [("cap", "cap"), ("cap_nearest", "cap_nearest")]
    if family == "cap":
        return cap
    if family == "budget":
        budget_role = (choice.get("roles") or {}).get("budget")
        return [("budget", "budget"), ("cap", "cap_fallback" if budget_role else "cap"), *cap[1:]]
    if family == "linear":
        return [("linear", "linear"), *cap]
    if family == "alt_cap":
        return [("alt_cap", "alt_cap"), ("alt_cap_nearest", "alt_cap_nearest")]
    if family == "alt_budget":
        return [("alt_budget", "alt_budget"), ("alt_cap", "alt_cap_fallback"), ("alt_cap_nearest", "alt_cap_nearest")]
    raise ValueError(f"unknown pilot family {family!r} (known: cap, budget, linear, alt_cap, alt_budget)")


def resolve_settings(sess: Session, specs: list[ArmSpec], require: bool = True) -> tuple[list[ArmSpec], dict]:
    """Learning-rate factor and hinge coefficient of ``specs``: ``(resolved specs, settings)``.

    Without ``cfg.pilot`` every arm keeps its own ``lr_scale`` and coefficient (``cap_coef``,
    else ``train.cap_coef``); source "config".  With ``cfg.pilot`` they come from the
    ``pilot_choice.json`` of the experiment that ran the pilot (``cfg.pilot.source``, else this
    one; checked by :func:`_read_choice`): each arm from the first entry of its family
    (:func:`_family`) that the choice holds, in the order of :func:`_entries`
    (docs/praeregistrierung.md, section 10, rule 5).  The linear control takes the factor only
    (it has no hinge).  An arm for which the choice holds none of its entries -- no setting of
    the family delivered, not even a nearest one; a key the file does not have counts as null,
    e.g. ``alt_cap`` and ``alt_budget`` in a file written before the pilot trained the 5 % pair --
    keeps the config's base values (its ``lr_scale``, 1 under a pilot, and ``train.cap_coef``;
    entry "config").

    The chosen setting of the arm's own family needs no decision.  Every other entry does
    (:func:`_accepted_blockers` trains the arm only with the blockers accepted, and names it):
    the config's base values (``settings["unchosen"]``), the cap arm's setting for a budget arm
    of a pilot that had a budget arm (``settings["cap_fallback"]``) and the alternative cap arm's
    setting for the alternative budget arm (``settings["alt_cap_fallback"]``), and a nearest
    setting (``settings["cap_nearest"]``, ``settings["alt_cap_nearest"]``).  The one exception is
    a calibration run (``design.reference``, section 10, "Kalibrierung": "Hält der Deckel im Pilot
    der Kalibrierung bei keiner Einstellung (nach der Erweiterung), läuft Arm 1 trotzdem, mit der
    nächstbesten Einstellung"): there an arm of the cap family on "cap_nearest" is listed nowhere
    and needs no decision (``settings["calibration_run"]``; :func:`_accepted_blockers` also lets
    the gate's blocker :data:`NO_CAP_BLOCKER` pass, :func:`_refuse_failed_calibration` refuses an
    arm without any setting).  The resolved specs are copies with ``lr_scale`` and ``cap_coef``
    set (the linear control keeps ``cap_coef``).  A missing choice is an error that names the
    pilot command when ``require``; otherwise (the benchmark: throughput does not depend on the
    values) the arms' own values are used, source "config".

    ``settings``: ``{"source": "pilot_choice" | "config", "file": path or None, "gate": the
    choice's gate or None, "arms": {name: {"lr_factor", "coef", "entry"}}, "unchosen": [names],
    "cap_fallback": [names], "alt_cap_fallback": [names], "cap_nearest": [names],
    "alt_cap_nearest": [names], "budget_role": the pilot's budget arm or None,
    "alt_budget_role": the pilot's budget arm of the alternative cap or None, "calibration_run":
    bool, "sha256"}`` with ``entry`` the entry of the choice the values come from ("cap",
    "cap_nearest", "cap_fallback", "budget", "linear", "alt_cap", "alt_cap_nearest",
    "alt_cap_fallback", "alt_budget") or "config", and ``sha256`` the hash of ``{name:
    [lr_factor, coef]}``."""
    tcfg, design = sess.cfg.train, sess.cfg.design
    choice, path = (None, None) if sess.cfg.pilot is None else _read_choice(sess, require)
    roles = {} if choice is None else (choice.get("roles") or {})
    calibration_run = bool(design.reference)
    resolved, arms = [], {}
    listed: dict[str, list[str]] = {key: [] for key in ("unchosen", "cap_fallback", "alt_cap_fallback", "cap_nearest",
                                                         "alt_cap_nearest")}
    for spec in specs:
        family = _family(spec, design)
        key = entry = None
        if choice is not None:
            key, entry = next(((k, e) for k, e in _entries(family, choice) if choice.get(k) is not None), (None, None))
        if key is None:
            entry = "config"
            factor = spec.lr_scale
            coef = None if family == "linear" else (tcfg.cap_coef if spec.cap_coef is None else spec.cap_coef)
            if choice is not None:
                listed["unchosen"].append(spec.name)
        else:
            factor, coef = _setting(choice[key], key, path, with_coef=family != "linear")
            exempt = calibration_run and family == "cap" and entry == "cap_nearest"
            if entry in listed and not exempt:
                listed[entry].append(spec.name)
        # the linear control has no hinge: its cap_coef stays what the config says (unused)
        resolved.append(dataclasses.replace(spec, lr_scale=factor, cap_coef=spec.cap_coef if family == "linear" else coef))
        arms[spec.name] = {"lr_factor": factor, "coef": coef, "entry": entry}
    digest = sha256_text(json.dumps({name: [a["lr_factor"], a["coef"]] for name, a in arms.items()}, sort_keys=True))
    settings = {"source": "config" if choice is None else "pilot_choice", "file": None if choice is None else str(path),
                "gate": None if choice is None else choice.get("gate"), "arms": arms, **listed,
                "budget_role": roles.get("budget"), "alt_budget_role": roles.get("alt_budget"),
                "calibration_run": calibration_run, "sha256": digest}
    return resolved, settings


def _refuse_failed_calibration(sess: Session, settings: dict) -> None:
    """An experiment with ``design.reference`` is the calibration run of docs/praeregistrierung.md,
    section 10, "Kalibrierung": its Arm 1 runs with the chosen setting of its pilot or, when the
    cap held at no setting, with the nearest one.  An arm of such an experiment for which the
    pilot delivered neither (``settings["unchosen"]``: no setting of the grid has a known
    nearness, e.g. every one diverged) has no setting to run with: ``RuntimeError``, which no
    decision on the blockers lifts.  The calibration has then failed (section 10: "Gibt es nach
    Regel 4 weder eine gewählte noch eine nächstbeste Einstellung ..., kann Arm 1 nicht laufen,
    und die Kalibrierung ist verfehlt")."""
    if sess.cfg.design.reference and settings.get("unchosen"):
        raise RuntimeError(f"{sess.cfg.name} is a calibration run (design.reference), and its pilot "
                           f"({settings['file']}) chose no setting for the arms {settings['unchosen']} and has no "
                           "nearest setting for them either (cap_nearest: no setting of the grid delivered a known "
                           "nearness to holding the cap, docs/praeregistrierung.md, section 10, rule 4): Arm 1 has no "
                           "setting to run with, also not with --accept-pilot-blockers, so the calibration has "
                           "failed (section 10, \"Kalibrierung\"); its report (dauerfeuer report) records it as "
                           "failed, with the reason")


def _accepted_blockers(settings: dict, accept_blockers: bool) -> list[str]:
    """What stands in the way of training that this run goes ahead with: the blockers of a
    pilot's gate that is not clear (in a calibration run without :data:`NO_CAP_BLOCKER`, see
    :func:`resolve_settings`) and one line for each kind of arm that trains without a chosen
    setting of its own family, naming the arms (:func:`resolve_settings`): the config's base
    values, the cap arm's setting (budget arms; the alternative cap arm's for the alternative
    budget arm), a nearest setting (cap family; alternative cap family); [] for a clear gate with
    every arm on its own chosen setting (or no pilot).  Anything else is refused
    (``RuntimeError`` listing it) unless ``accept_blockers`` (docs/praeregistrierung.md, section
    10, rules 5 and 6: the main grid does not start without a decision on the blockers)."""
    gate = settings.get("gate")
    blockers = [] if gate is None or gate.get("clear") is True else list(gate.get("blockers") or ["(none listed)"])
    if settings.get("calibration_run"):
        blockers = [b for b in blockers if b != NO_CAP_BLOCKER]
    if settings.get("unchosen"):
        blockers.append(f"no setting chosen by the pilot for the arms {settings['unchosen']}: they train with the "
                        "config's base values")
    if settings.get("cap_fallback"):
        blockers.append(f"no budget setting chosen by the pilot (its budget arm {settings.get('budget_role')} held at "
                        f"no setting): the budget arms {settings['cap_fallback']} train with the cap arm's setting, "
                        "which the pilot did not try on a budget arm")
    if settings.get("alt_cap_fallback"):
        blockers.append(f"no budget setting of the alternative cap chosen by the pilot (its budget arm "
                        f"{settings.get('alt_budget_role')} held at no setting): the arms "
                        f"{settings['alt_cap_fallback']} train with the setting of the alternative cap arm, which the "
                        "pilot did not try on a budget arm")
    if settings.get("cap_nearest"):
        blockers.append(f"no cap setting held in the pilot: the arms {settings['cap_nearest']} train with the nearest "
                        "setting (cap_nearest, docs/praeregistrierung.md, section 10, rule 4), at which the cap did "
                        "not hold")
    if settings.get("alt_cap_nearest"):
        blockers.append(f"no setting of the alternative cap held in the pilot: the arms {settings['alt_cap_nearest']} "
                        "train with its nearest setting (alt_cap_nearest), at which that cap did not hold")
    if not blockers:
        return []
    if not accept_blockers:
        raise RuntimeError(f"the pilot's gate is not clear ({settings['file']}), blockers {blockers}: the main grid "
                           "does not start without a decision on them; to start it anyway, rerun with "
                           "--accept-pilot-blockers (accept_blockers=True)")
    log(f"WARNING training despite the blockers of the pilot's gate (accepted): {blockers}")
    return blockers


def calibration_blockers(cfg: ExperimentCfg, out_root: str | Path) -> list[str]:
    """Why the main grid may not start yet because of the calibration (docs/praeregistrierung.md,
    section "Pilot und Kalibrierung": "Beide laufen vor dem Hauptraster" and "Wird die
    Kalibrierung verfehlt, startet das Hauptraster nicht ohne Eriks Entscheidung").  For an
    experiment with ``design.calibration`` (the main grid) read from that experiment's
    ``report/calibration.json`` under ``out_root`` (written by ``dauerfeuer report`` for it): one
    line if the file is missing or not that experiment's, if its result is pending (``passed``
    None, with its ``pending`` items) or if the calibration failed (``passed`` False, with the
    checks that failed).  [] when it passed, and for a config without ``design.calibration``."""
    name = cfg.design.calibration
    if not name:
        return []
    path = RunPaths.make(out_root, name).report_dir / "calibration.json"
    if not path.exists():
        return [f"Die Kalibrierung ({name}) fehlt: {path} gibt es nicht (Kalibrierung laufen lassen, dann "
                f"`dauerfeuer report` für {name})."]
    cal = read_json(path)
    if cal.get("experiment") != name:
        return [f"Die Kalibrierung fehlt: {path} gehört zum Experiment {cal.get('experiment')!r}, nicht zu {name}."]
    passed = cal.get("passed")
    if passed is True:
        return []
    if passed is None:
        pending = "; ".join(str(x) for x in cal.get("pending") or []) or "ohne Angabe"
        return [f"Die Kalibrierung ({name}) steht aus: {pending}."]
    failed = sorted(k for k, ok in (cal.get("checks") or {}).items() if ok is False)
    return [f"Die Kalibrierung ({name}) ist verfehlt" + (f" (nicht erfüllt: {', '.join(failed)})." if failed else ".")]


def _accepted_calibration(cfg: ExperimentCfg, out_root: str | Path, accept_calibration: bool) -> list[str]:
    """:func:`calibration_blockers`; refused (``RuntimeError`` listing them) unless
    ``accept_calibration`` (the decision to start anyway, recorded in every ``meta.json`` next
    to the accepted blockers of the pilot)."""
    blockers = calibration_blockers(cfg, out_root)
    if blockers and not accept_calibration:
        raise RuntimeError(f"{cfg.name} is the main grid (design.calibration: {cfg.design.calibration}) and its "
                           f"calibration has not passed: {blockers}. It does not start without a decision on that "
                           "(docs/praeregistrierung.md, section \"Pilot und Kalibrierung\"); to start it anyway, "
                           "rerun with --accept-calibration (accept_calibration=True)")
    if blockers:
        log(f"WARNING training although the calibration has not passed (accepted): {blockers}")
    return blockers


def calibration_pin_path(paths: RunPaths) -> Path:
    """``<run>/calibration_pin.json`` (:data:`CALIBRATION_PIN_FILE`): the calibration a main grid
    started with, recorded by :func:`_pin_calibration`."""
    return paths.root / CALIBRATION_PIN_FILE


def _training_products(sess: Session) -> list[str]:
    """The training products of ``sess`` on disk, relative to its run directory: checkpoints and
    training logs of every seed of the config and every phase, weight and meta files of every
    seed and arm of the config -- what the first training step leaves behind (``basis.pt``,
    fitted before it, is not among them)."""
    cfg, paths = sess.cfg, sess.paths
    files = [path for seed in cfg.seeds for path in (
        [paths.train_ckpt(seed, phase) for phase in PHASES] + [paths.train_log(seed, phase) for phase in PHASES]
        + [where(seed, spec.name) for spec in cfg.arms for where in (paths.weights, paths.arm_meta)])]
    return [str(path.relative_to(paths.root)) for path in files if path.exists()]


def _pin_calibration(sess: Session) -> str | None:
    """The fingerprint of the calibration that counts for the main grid ``sess`` (a config with
    ``design.calibration``), docs/praeregistrierung.md, section 10: "Für die Messkette zählt der
    letzte Kalibrierungslauf, dessen Bericht vor dem ersten Trainingsschritt des Hauptrasters
    vorliegt" -- a report written after that step is not it.

    :func:`run_training` calls this before the first phase it trains.  The first such call of
    the main grid reads the fingerprint (``pins.read_calibration_fingerprint``, None while there
    is no report) and records it, before any training step, in :func:`calibration_pin_path`:
    ``{**sess.stamp(), "calibration": the experiment design.calibration names, "report": the path
    of its report/calibration.json, "calibration_sha256": the fingerprint or null}``.  Every later
    call returns the recorded value and never rewrites the file, also with ``force`` and after the
    report changed; then a WARNING names both fingerprints (the collector, which compares the
    value every ``meta.json`` records with the report it reads, finds the calibration missing
    from the measuring chain).  ``RuntimeError`` for a pin that cannot be read, that names
    another experiment or calibration or whose ``calibration_sha256`` is neither null nor a
    SHA-256, and for a missing pin while the main grid already has training products
    (:func:`_training_products`): the calibration found before its first step is then unknown
    (restore the file, or move the products away and start the main grid anew)."""
    cfg, paths = sess.cfg, sess.paths
    name = cfg.design.calibration
    path = calibration_pin_path(paths)
    current = read_calibration_fingerprint(paths.out_root, name)
    if not path.exists():
        started = _training_products(sess)
        if not started:
            write_json(path, {**sess.stamp(), "calibration": name,
                              "report": str(calibration_report_path(paths.out_root, name)),
                              "calibration_sha256": current})
            log(f"calibration {name}: the main grid {cfg.name} starts with the report fingerprint "
                f"{current or 'none (no report)'}, recorded in {path} (docs/praeregistrierung.md, section 10)")
            return current
        if not path.exists():  # (and not recorded in the meantime by the process of another seed)
            raise RuntimeError(
                f"{path} is missing, but the main grid {cfg.name} has trained already ({', '.join(started[:4])}"
                f"{', ...' if len(started) > 4 else ''}): the calibration whose report existed before its first "
                "training step (docs/praeregistrierung.md, section 10) is not known here. Restore the file, or move "
                "the training products away and start the main grid anew")
    try:
        doc = read_json(path)
    except (OSError, ValueError) as err:
        raise RuntimeError(f"cannot read the calibration pin {path}: {err}") from err
    pinned = doc.get("calibration_sha256", "") if isinstance(doc, dict) else ""
    if (not isinstance(doc, dict) or doc.get("experiment") != cfg.name or doc.get("calibration") != name
            or not (pinned is None or (isinstance(pinned, str) and re.fullmatch(r"[0-9a-f]{64}", pinned)))):
        raise RuntimeError(f"{path} is not the calibration pin of the main grid {cfg.name}: it must name the "
                           f"experiment {cfg.name}, the calibration {name} and a calibration_sha256 that is null or a "
                           "SHA-256")
    if pinned != current:
        log(f"WARNING calibration {name}: its report now has the fingerprint {current or 'none (no report)'}, the "
            f"main grid started with {pinned or 'none (no report)'} ({path}); every meta.json records the latter, "
            "and the calibration is missing from the measuring chain (docs/praeregistrierung.md, section 10)")
    return pinned


# ---------------------------------------------------------------------------- identity of products
def _identity(sess: Session) -> dict:
    """What every training product records about its inputs: the fields of ``sess.stamp()``
    other than ``provenance`` (``experiment``, ``config_sha256``, ``pool_sha256`` -- content
    hashes of the token pool, None for a pool that was never written to disk -- and, where the
    pool records one, ``pool_fingerprint``) and ``student_format`` (``neurons.STUDENT_FORMAT``:
    products of another parametrisation of the student are never skipped, continued or paired
    with)."""
    return {**{k: v for k, v in sess.stamp().items() if k != "provenance"}, "student_format": STUDENT_FORMAT}


def _run_identity(sess: Session, settings: dict) -> dict:
    """:func:`_identity` plus ``settings_sha256`` (:func:`resolve_settings`) and
    ``trainer_format`` (``TRAINER_FORMAT``): the identity of checkpoints, done markers,
    ``budgets.json``, meta and weight files.  (``basis.pt`` depends on neither and records
    :func:`_identity`.)"""
    return {**_identity(sess), "settings_sha256": settings["sha256"], "trainer_format": TRAINER_FORMAT}


def _differing(stored: dict, ident: dict) -> list[str]:
    """Names of the fields of ``ident`` whose value in ``stored`` differs (or is absent)."""
    return [k for k, v in ident.items() if k not in stored or stored[k] != v]


def _metadata_identity(ident: dict) -> dict[str, str]:
    """``ident`` as safetensors metadata: strings as they are, other values (the pool hashes)
    as JSON with sorted keys."""
    return {k: v if isinstance(v, str) else json.dumps(v, sort_keys=True) for k, v in ident.items()}


def _weights_metadata(path: Path) -> dict[str, str]:
    """Metadata of a safetensors file (reads the header only)."""
    with safe_open(str(path), framework="pt", device="cpu") as f:
        return dict(f.metadata() or {})


def _foreign_products(sess: Session, seed: int, ident: dict, exempt: set[int]) -> list[str]:
    """Training products of ``seed`` made from other inputs than ``ident``, as
    ``"<file relative to the seed directory> (<differing fields>)"``: the done markers,
    ``budgets.json`` and the meta and weight files of the config's arms of every phase not in
    ``exempt``.  (``basis.pt`` and the checkpoints are checked where they are read.)"""
    paths = sess.paths
    root = paths.seed_dir(seed)
    as_metadata = _metadata_identity(ident)
    found = []
    for phase in PHASES:
        if phase in exempt:
            continue
        specs = sess.cfg.arms_in_phase(phase)
        checks = [(paths.train_done(seed, phase), read_json, ident)]
        if phase == 2:
            checks.append((paths.budgets(seed), read_json, ident))
        for spec in specs:
            checks += [(paths.arm_meta(seed, spec.name), read_json, ident),
                       (paths.weights(seed, spec.name), _weights_metadata, as_metadata)]
        for path, read, want in checks:
            if path.exists():
                fields = _differing(read(path), want)
                if fields:
                    found.append(f"{path.relative_to(root)} ({', '.join(fields)})")
    return found


# ---------------------------------------------------------------------------- calibration, basis
@torch.no_grad()
def calibration_inputs(sess: Session, seed: int) -> torch.Tensor:
    """Layer inputs ``[N, d_model]`` (float32, no autocast, on the session's device) at the
    calibration tokens of ``seed``: the sequences ``pool.calib_indices(seed,
    cfg.train.calib_seqs)``, positions ``>= cfg.train.calib_min_pos``, in (sequence, position)
    order.  If that is more than ``CALIB_MAX_TOKENS`` rows, a random subset of exactly
    ``CALIB_MAX_TOKENS`` rows (drawn without replacement by a generator seeded with ``seed``,
    kept in order) is returned; the full matrix is never materialised."""
    model, adapter, pool = _parts(sess)
    tcfg = sess.cfg.train
    T, d_model = pool.seq_len, adapter.geometry.d_model
    if not 0 <= tcfg.calib_min_pos < T:
        raise ValueError(f"train.calib_min_pos={tcfg.calib_min_pos} leaves no position of a {T}-token sequence")
    idx = pool.calib_indices(seed, tcfg.calib_seqs)
    per_seq = T - tcfg.calib_min_pos
    n_all = len(idx) * per_seq
    if n_all < 1:
        raise ValueError("no calibration tokens (train.calib_seqs must be >= 1)")
    keep = None
    if n_all > CALIB_MAX_TOKENS:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        keep = torch.randperm(n_all, generator=gen)[:CALIB_MAX_TOKENS].sort().values
    n_keep = n_all if keep is None else CALIB_MAX_TOKENS
    out = torch.empty(n_keep, d_model, dtype=torch.float32, device=sess.device)
    filled = seen = 0
    for i in range(0, len(idx), tcfg.batch_seqs):
        ids = pool.train_batch(idx[i:i + tcfg.batch_seqs]).to(sess.device)
        x = adapter.capture_x(model, ids)[:, tcfg.calib_min_pos:].reshape(-1, d_model)
        if keep is not None:
            local = keep[(keep >= seen) & (keep < seen + x.shape[0])] - seen
            seen += x.shape[0]
            x = x[local.to(sess.device)]
        out[filled:filled + x.shape[0]] = x
        filled += x.shape[0]
    if filled != n_keep:
        raise RuntimeError(f"calibration capture filled {filled} of {n_keep} rows")
    return out


def load_or_fit_basis(sess: Session, seed: int, x_calib: torch.Tensor, save: bool = True) -> Basis:
    """ICA basis of ``seed``: read from ``paths.basis(seed)`` if present, otherwise fitted on
    ``x_calib`` and (``save``) stored there: ``basis.state()`` plus the identity of the session
    (:func:`_identity`) as top-level entries.  A stored basis is always reused, also by forced
    re-runs (it is what pairs the arms and phases of a seed); one of other inputs (experiment,
    config, token pool or student format), of another seed or of the wrong shapes is refused
    with ``RuntimeError``."""
    _, adapter, _ = _parts(sess)
    g = adapter.geometry
    path = sess.paths.basis(seed)
    ident = _identity(sess)
    if path.exists():
        stored = torch_load(path)
        fields = _differing(stored, ident)
        if fields:
            raise RuntimeError(f"{path} was fitted for other inputs ({', '.join(fields)} differ); everything of "
                               f"seed {seed} was built on it: move the seed directory away")
        basis = Basis.from_state(stored)
        expected = {"M_k": g.n_k_heads, "D_k": g.n_k_heads, "M_q": g.n_q_heads, "D_q": g.n_q_heads}
        for name, heads in expected.items():
            shape = tuple(getattr(basis, name).shape)
            if shape != (heads, g.d_head, g.d_head):
                raise RuntimeError(f"{path}: {name} has shape {shape}, this layer needs "
                                   f"{(heads, g.d_head, g.d_head)}")
        if basis.info.get("seed") != seed:
            raise RuntimeError(f"{path} was fitted for seed {basis.info.get('seed')}, not {seed}")
        return basis
    basis = fit_basis(adapter, x_calib, seed)
    if save:
        state = {k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in basis.state().items()}
        atomic_torch_save(path, {**state, **ident})
    return basis


# ---------------------------------------------------------------------------- arms
@torch.no_grad()
def _initial_head_rates(student: QKNeurons, x_calib: torch.Tensor, chunk: int) -> dict[str, torch.Tensor]:
    """Mean firing rate per head and side of a freshly built student on ALL calibration tokens
    (eval mode, i.e. with the pinning statistics of the initialisation): side -> float32
    ``[H]``, the mean over the head's neurons of the fraction of tokens on which each fires."""
    was_training = student.training
    student.eval()
    counts = {"q": torch.zeros(student.q.n_heads, student.q.n_neurons, dtype=torch.int64, device=x_calib.device),
              "k": torch.zeros(student.k.n_heads, student.k.n_neurons, dtype=torch.int64, device=x_calib.device)}
    for i in range(0, x_calib.shape[0], chunk):
        qo, ko = student(x_calib[i:i + chunk][None])
        counts["q"] += qo.fired.sum(dim=(0, 1))
        counts["k"] += ko.fired.sum(dim=(0, 1))
    student.train(was_training)
    return {side: (c.double() / x_calib.shape[0]).mean(dim=1).float() for side, c in counts.items()}


def _build_arms(sess: Session, seed: int, specs: list[ArmSpec], x_calib: torch.Tensor, basis: Basis,
                budgets: dict[str, dict[str, torch.Tensor]] | None) -> list[_Arm]:
    """Students and optimisers of the given (resolved) arms (deterministic in seed, arm and
    calibration).

    Budget arms get their target (``rate_head`` of the source arm) and the start of the
    budget ramp: their own mean firing rate per head at initialisation on the calibration
    tokens."""
    _, adapter, pool = _parts(sess)
    tcfg = sess.cfg.train
    arms = []
    for spec in specs:
        student, diag = build_student(spec, adapter, basis, x_calib, seed, tcfg.pin_momentum)
        arm = _Arm(spec=spec, student=student, opt=None, init_diag=dict(diag),
                   coef=tcfg.cap_coef if spec.cap_coef is None else spec.cap_coef)
        if spec.budget_from is not None:
            if budgets is None or spec.budget_from not in budgets:
                raise RuntimeError(f"arm {spec.name}: no budget of source arm {spec.budget_from!r}")
            arm.budget = budgets[spec.budget_from]
            arm.budget_start = _initial_head_rates(student, x_calib, tcfg.batch_seqs * pool.seq_len)
            for side in SIDES:
                heads = student.side(side).n_heads
                if tuple(arm.budget[side].shape) != (heads,) or tuple(arm.budget_start[side].shape) != (heads,):
                    raise RuntimeError(f"arm {spec.name}: budget of side {side} must have shape ({heads},)")
        arm.opt = build_optimizer(student, tcfg, spec)
        arms.append(arm)
    return arms


# ---------------------------------------------------------------------------- one step
@torch.no_grad()
def _native_targets(adapter: AttentionAdapter, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Native values ``v`` ``[B, T, Hk, d]``, causal log-pattern ``[B, Hq, T, T]`` and attention
    block output ``[B, T, d_model]`` of the layer on inputs ``x``."""
    v = adapter.native_v(x)
    nat = adapter.attend(x, adapter.native_q(x), adapter.native_k(x), v=v)
    return v, nat["logp"], nat["out"]


def _side_hinge(arm: _Arm, side: str, rates: torch.Tensor, carrier: torch.Tensor, step: int, total: int,
                cap_margin: float = 1.0) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Firing-rate hinge of one side and the budget in force (``None`` for arms without one):
    ``losses.cap_hinge`` against ``rate_cap / cap_margin`` (``train.cap_margin``; the cap that is
    checked stays ``rate_cap``) for arms with a per-neuron cap, ``losses.budget_hinge`` against
    ``losses.budget_at(step, ...)`` for budget arms (two-sided for ``budget_mode`` "equal",
    one-sided for "max"), 0 for the linear control.  ``carrier`` ``[H, M]`` carries the
    straight-through gradient of the hard rates ``rates`` ``[H, M]`` (:func:`_carrier`)."""
    spec = arm.spec
    if spec.rate_cap is not None:
        return losses.cap_hinge(rates, carrier, spec.rate_cap / cap_margin), None
    if spec.budget_from is not None:
        budget = losses.budget_at(step, total, arm.budget[side], arm.budget_start[side], spec.budget_ramp_frac)
        return losses.budget_hinge(rates, carrier, budget, two_sided=spec.budget_mode == "equal"), budget
    if spec.activation != "relu":
        return rates.new_zeros(()), None
    raise ValueError(f"arm {spec.name}: a ReLU arm needs rate_cap or budget_from")


def _carrier(side: QKSide, pre: torch.Tensor, mode: str = "preact") -> torch.Tensor:
    """Straight-through carrier ``[H, M]`` of the batch firing rates of one side in training
    mode (``losses.cap_hinge`` / ``losses.budget_hinge``: only its gradient counts).  ``pre``
    ``[B, T, H, M]`` are the side's pre-activations on the batch.  ``mode`` is
    ``train.hinge_carrier``.

    ``mode == "threshold"``: the threshold ``enc_b`` on every side, so the hinges reach the
    thresholds only and never the encoder rows (docs/nachtrag.md, 27.12.2026: on the side without
    pinning the gradient along the batch mean of ``x - x_center`` silenced the query neurons at
    high learning rates in the pilot).  The pinned side below gets the same carrier in both modes.

    ``mode == "preact"``, side without pinning: the mean pre-activation of each neuron over all ``N = B T`` tokens of
    the batch, ``pre.mean((0, 1))``.  The derivative of a neuron's rate with respect to its
    pre-activation on a token is ``1 / N`` (docs/praeregistrierung.md, section 2), so the
    hinge's gradient reaches the threshold with derivative 1 and the encoder row along the batch
    mean of ``x - x_center``.

    Pinned side: the tokens whose pre-activations the side standardises with batch statistics
    are those at positions >= 1 (all positions when ``T == 1``; ``QKSide.preact``).  Over them
    the standardised part of the pre-activation has mean 0 for every encoder row, so their mean
    pre-activation is the threshold ``enc_b``: derivative 1 with respect to the threshold and 0
    with respect to the encoder row.  The carrier is ``enc_b`` itself.  Autograd through the
    batch statistics would give that 0 only up to rounding, and AdamW turns rounding on an
    element without other gradient (a silent neuron of a budget arm, whose head the hinge
    pushes) into a step of up to the learning rate.  A mean over ALL positions would keep the
    term of position 0, ``(raw_0 - mean) / (B T s)``, whose gradient pushes the encoder row
    along ``x_0`` minus the batch mean of the other positions: a drift that the batch
    statistics of training hide and the running statistics of inference expose."""
    if pre.dim() != 4 or tuple(pre.shape[2:]) != (side.n_heads, side.n_neurons):
        raise RuntimeError(f"pre-activations must be [B, T, {side.n_heads}, {side.n_neurons}], got {tuple(pre.shape)}")
    if mode not in ("preact", "threshold"):
        raise ValueError(f"unknown straight-through carrier {mode!r}")
    if side.pin:
        if not side.training:
            raise RuntimeError("the carrier of a pinned side is defined in training mode (batch statistics)")
        return side.enc_b
    if mode == "threshold":
        return side.enc_b
    return pre.mean(dim=(0, 1))


def _batch_rate_stats(spec: ArmSpec, rates: torch.Tensor, budget: torch.Tensor | None,
                      dense_threshold: float) -> dict[str, float]:
    """Statistics of the batch firing rates ``[H, M]`` of one side for the training log.

    rate_mean / rate_max   over all neurons of the side
    n_over                 cap arms: number of neurons whose batch rate exceeds the per-neuron
                           cap.  Budget arms (``budget`` = the budget in force): the largest
                           budget excess of a head, max over heads of (mean batch rate of the
                           head's neurons - budget in force) -- a rate difference, negative
                           when every head is under its budget
    budget_gap_min         budget arms: the smallest (mean batch rate of a head - budget in
                           force), negative when a head under-uses its budget; NaN for cap arms
    n_dead                 neurons with batch rate 0
    n_dense                neurons with batch rate >= ``dense_threshold``
    All NaN for the linear control (identity activation: "firing" is undefined)."""
    if spec.activation != "relu":
        return {"rate_mean": NAN, "rate_max": NAN, "n_over": NAN, "budget_gap_min": NAN, "n_dead": NAN,
                "n_dense": NAN}
    if spec.rate_cap is not None:
        n_over, gap_min = int((rates > spec.rate_cap).sum()), NAN
    elif spec.budget_from is not None and budget is not None:
        gap = rates.mean(dim=1) - budget
        n_over, gap_min = float(gap.max()), float(gap.min())
    else:
        raise ValueError(f"arm {spec.name}: rate statistics need a per-neuron cap or a budget in force")
    return {
        "rate_mean": float(rates.mean()),
        "rate_max": float(rates.max()),
        "n_over": n_over,
        "budget_gap_min": gap_min,
        "n_dead": int((rates == 0).sum()),
        "n_dense": int((rates >= dense_threshold).sum()),
    }


@torch.no_grad()
def _undo_step(student: QKNeurons, buffers: list[torch.Tensor]) -> None:
    """Undo what a training step did to ``student`` before its optimiser step: the buffers back
    to ``buffers`` (their values before the forward, in ``student.buffers()`` order) and no
    gradients."""
    for buf, before in zip(student.buffers(), buffers, strict=True):
        buf.copy_(before)
    student.zero_grad(set_to_none=True)


def _arm_step(arm: _Arm, adapter: AttentionAdapter, tcfg: TrainCfg, x: torch.Tensor, v: torch.Tensor,
              nat_logp: torch.Tensor, nat_out: torch.Tensor, step: int, total: int,
              dense_threshold: float, with_stats: bool) -> dict:
    """One optimiser step of one arm on the shared inputs; returns the log record.

    ``loss = w_pattern * loss_pattern + w_output * loss_output + coef * (hinge_q + hinge_k)``
    with ``loss_pattern`` = KL(native pattern || arm pattern) averaged over batch, heads and
    query positions, ``loss_output`` = ``losses.output_nmse`` of the attention block output,
    and the hinges of :func:`_side_hinge` on the batch firing rates (the cap hinge aims at
    ``rate_cap / tcfg.cap_margin``).  The straight-through carrier of a side is :func:`_carrier`
    with ``tcfg.hinge_carrier`` (identity estimator, docs/entscheidungen.md, section "Das Rezept:
    übernommen, offen, gefüllt"): with "threshold" (recipe B, docs/nachtrag.md, 27.12.2026) the
    hinge's gradient reaches only the thresholds; with "preact" it reaches the threshold and, on
    a side without pinning, the encoder weights along the batch mean of what the encoder reads
    (``x - x_center``), so the weights cannot rebuild an offset the hinge removes from the
    threshold; on a pinned side the batch standardisation removes it from the weights (0 up to
    rounding) in both modes.  ``grad_norm`` is the L2 norm of the gradient over all parameters of the arm
    BEFORE clipping.  The record also holds ``lr_schedule`` (the multiplier of the schedule at
    this step, ``optim.lr_factor``), ``lr_scale`` and ``coef`` (the arm's learning-rate factor
    and hinge coefficient, ``coef`` None for the linear control).  The graph is local to this
    call.  A non-finite loss or gradient norm raises ``FloatingPointError`` with the arm as it
    was before the call (weights, pinning statistics and optimiser state; no gradients)."""
    spec, student = arm.spec, arm.student
    buffers = [b.detach().clone() for b in student.buffers()]  # the forward updates the pinning statistics
    qo, ko = student(x)
    att = adapter.attend(x, qo.y, ko.y, v=v)
    loss_pattern = losses.pattern_kl(nat_logp, att["logp"]).mean()
    loss_output = losses.output_nmse(att["out"], nat_out)
    rates = {"q": losses.firing_rates(qo.fired), "k": losses.firing_rates(ko.fired)}
    hinge, budget = {}, {}
    for side, out in (("q", qo), ("k", ko)):
        carrier = _carrier(student.side(side), out.pre, tcfg.hinge_carrier)
        if carrier.shape != rates[side].shape:
            raise RuntimeError(f"arm {spec.name}, side {side}: straight-through carrier {tuple(carrier.shape)} and "
                               f"rates {tuple(rates[side].shape)} differ")
        hinge[side], budget[side] = _side_hinge(arm, side, rates[side], carrier, step, total, tcfg.cap_margin)
    loss = tcfg.w_pattern * loss_pattern + tcfg.w_output * loss_output + arm.coef * (hinge["q"] + hinge["k"])
    values = torch.stack([loss, loss_pattern, loss_output, hinge["q"], hinge["k"]]).detach().tolist()
    if not all(math.isfinite(val) for val in values):
        _undo_step(student, buffers)
        raise FloatingPointError(f"arm {spec.name}, step {step}: non-finite loss "
                                 f"(loss, pattern, output, hinge_q, hinge_k) = {values}")
    loss.backward()
    max_norm = tcfg.grad_clip if tcfg.grad_clip else math.inf
    grad_norm = float(torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm))
    if not math.isfinite(grad_norm):
        _undo_step(student, buffers)
        raise FloatingPointError(f"arm {spec.name}, step {step}: non-finite gradient norm {grad_norm}")
    factor = lr_factor(step, total, tcfg.warmup_frac, tcfg.decay_start_frac)
    set_lr(arm.opt, factor)
    arm.opt.step()
    if tcfg.retract:
        student.retract()
    arm.opt.zero_grad(set_to_none=True)
    record = {"step": step, "arm": spec.name, "lr_schedule": factor, "lr_scale": spec.lr_scale,
              "coef": arm.coef if spec.activation == "relu" else None,
              "loss": values[0], "loss_pattern": values[1],
              "loss_output": values[2], "hinge_q": values[3], "hinge_k": values[4], "grad_norm": grad_norm}
    if with_stats:
        for side in SIDES:
            record[side] = _batch_rate_stats(spec, rates[side], budget[side], dense_threshold)
    return record


# ---------------------------------------------------------------------------- held-out stream
@torch.no_grad()
def _stream_val_pass(sess: Session, folded: dict[str, FoldedQK], fidelity: bool) -> dict[str, dict]:
    """One float32 pass (no autocast) over ALL positions of ``pool.stream_val`` for several
    folded replacements on shared inputs.  Per arm:

    rate_q, rate_k   float64 ``[H, M]`` (CPU): fraction of tokens on which each neuron fires
                     (``FoldedSide.acts(x) > 0``); ``None`` for identity activation
    n_tokens         number of tokens (sequences x positions)
    matmul_tf32      whether TF32 matrix products were allowed during the pass
                     (:func:`_cuda_matmul_tf32`)
    and, with ``fidelity``:
    pattern_kl       mean over sequences, query heads and query positions of
                     ``measure.pattern_kl64(native, arm)`` (float64, the log-patterns
                     re-normalised in float64; one sequence at a time to bound the float64
                     temporaries)
    output_nmse      ``losses.output_nmse`` of the whole stream: summed squared error of the
                     attention block output over all tokens / summed squared norm of the native
                     output (same clamp of the denominator as the loss)
    Sums are accumulated in float64."""
    model, adapter, pool = _parts(sess)
    ids_all = pool.stream_val_ids()
    if ids_all.shape[0] < 1:
        raise ValueError("the held-out stream (pool.stream_val) is empty")
    dev = sess.device
    tf32 = _cuda_matmul_tf32(dev)
    acc = {}
    for name, f in folded.items():
        acc[name] = {"kl": torch.zeros((), dtype=torch.float64, device=dev), "kl_n": 0,
                     "err": torch.zeros((), dtype=torch.float64, device=dev),
                     "q": torch.zeros(f.q.n_heads, f.q.n_neurons, dtype=torch.int64, device=dev),
                     "k": torch.zeros(f.k.n_heads, f.k.n_neurons, dtype=torch.int64, device=dev)}
    ref = torch.zeros((), dtype=torch.float64, device=dev)
    n_tokens = 0
    for _, ids in batches(ids_all, sess.cfg.train.batch_seqs, dev):
        x = adapter.capture_x(model, ids)
        n_tokens += ids.numel()
        if fidelity:
            v, nat_logp, nat_out = _native_targets(adapter, x)
            ref += nat_out.double().pow(2).sum()
        for name, f in folded.items():
            a = acc[name]
            if f.activation == "relu":
                a["q"] += (f.q.acts(x) > 0).sum(dim=(0, 1))
                a["k"] += (f.k.acts(x) > 0).sum(dim=(0, 1))
            if fidelity:
                att = f.attend(adapter, x, v=v)
                for i in range(ids.shape[0]):
                    kl = pattern_kl64(nat_logp[i:i + 1], att["logp"][i:i + 1])
                    a["kl"] += kl.sum()
                    a["kl_n"] += kl.numel()
                a["err"] += (att["out"] - nat_out).double().pow(2).sum()
    out = {}
    for name, f in folded.items():
        a = acc[name]
        relu = f.activation == "relu"
        res = {"n_tokens": n_tokens, "matmul_tf32": tf32,
               "rate_q": (a["q"].double() / n_tokens).cpu() if relu else None,
               "rate_k": (a["k"].double() / n_tokens).cpu() if relu else None}
        if fidelity:
            res["pattern_kl"] = float(a["kl"] / a["kl_n"])
            res["output_nmse"] = float((a["err"] / n_tokens) / (ref / n_tokens).clamp_min(1e-12))
        out[name] = res
    return out


def _heldout_side(spec: ArmSpec, rate: torch.Tensor | None, n_heads: int, n_neurons: int,
                  dense_threshold: float) -> dict:
    """Summary of the held-out firing rates ``[H, M]`` of one side.

    rate_mean / rate_max   over all neurons of the side
    frac_over_cap          fraction of neurons with rate > CAP_TOLERANCE * cap (NaN without cap)
    n_dense                neurons with rate >= ``dense_threshold``
    rate_head              ``[H]`` mean rate over the neurons of each head
    NaN throughout for the linear control (``rate is None``)."""
    if rate is None:
        return {"rate_mean": NAN, "rate_max": NAN, "frac_over_cap": NAN, "n_dense": NAN,
                "n_neurons": n_heads * n_neurons, "rate_head": [NAN] * n_heads}
    if tuple(rate.shape) != (n_heads, n_neurons):
        raise RuntimeError(f"arm {spec.name}: rates have shape {tuple(rate.shape)}, expected {(n_heads, n_neurons)}")
    return {
        "rate_mean": float(rate.mean()),
        "rate_max": float(rate.max()),
        "frac_over_cap": (float((rate > CAP_TOLERANCE * spec.rate_cap).double().mean())
                          if spec.rate_cap is not None else NAN),
        "n_dense": int((rate >= dense_threshold).sum()),
        "n_neurons": rate.numel(),
        "rate_head": rate.mean(dim=1).tolist(),
    }


def _constraint(spec: ArmSpec, heldout_rates: dict[str, dict], target: dict[str, torch.Tensor] | None) -> dict:
    """Does the arm keep its firing-rate constraint on the held-out stream?

    ``heldout_rates``: side -> :func:`_heldout_side`; ``target``: side -> ``[H]`` budget
    target of a budget arm (``arm.budget``).  Returns

    kind       "cap" (per-neuron ``rate_cap``), "budget" (mean rate per head) or "none"
               (linear control)
    tolerance  cap arms ``CAP_TOLERANCE`` (1.15, as ``frac_over_cap``); budget arms
               ``gates.HEAD_RATIO`` (1.10, the head criterion of the preregistered budget
               parity); NaN for the linear control
    max_ratio  side -> cap arms: max over neurons of rate / rate_cap (``rate_max / rate_cap``);
               budget arms: max over heads of (mean rate of the head's neurons) / (its
               target), with x / 0 = inf for x > 0 and 0 / 0 = 0 (the ``head_ratio_max`` of
               the analysis); NaN for the linear control
    met        ``max_ratio <= tolerance`` on both sides (for cap arms the same as
               ``frac_over_cap == 0`` on both sides, stricter than ``gates.cap_holds``, which
               allows 1 % of the neurons over); None for the linear control"""
    if spec.activation != "relu":
        return {"kind": "none", "tolerance": NAN, "met": None, "max_ratio": {side: NAN for side in SIDES}}
    ratio = {}
    if spec.rate_cap is not None:
        kind, tolerance = "cap", CAP_TOLERANCE
        for side in SIDES:
            ratio[side] = heldout_rates[side]["rate_max"] / spec.rate_cap
    elif spec.budget_from is not None and target is not None:
        kind, tolerance = "budget", HEAD_RATIO
        for side in SIDES:
            heads, limits = heldout_rates[side]["rate_head"], target[side].double().tolist()
            if len(heads) != len(limits):
                raise RuntimeError(f"arm {spec.name}: {len(heads)} head rates against {len(limits)} budget targets")
            ratio[side] = max(h / t if t > 0 else (math.inf if h > 0 else 0.0) for h, t in zip(heads, limits))
    else:
        raise ValueError(f"arm {spec.name}: a ReLU arm needs rate_cap or a budget")
    return {"kind": kind, "tolerance": tolerance, "met": all(r <= tolerance for r in ratio.values()),
            "max_ratio": ratio}


# ---------------------------------------------------------------------------- budgets (phase 2)
def _source_weights(sess: Session, seed: int, source: str) -> Path:
    """Weight file of a budget source of ``seed``: an arm of this experiment, or
    ``"<experiment>:<arm>"`` of another experiment under the same output root."""
    experiment, arm = budget_source(source)
    paths = sess.paths if experiment is None else RunPaths.make(sess.paths.out_root, experiment)
    return paths.weights(seed, arm)


def _weights_sha256(path: Path) -> str:
    """SHA-256 over the tensors of a folded-weights file: name, dtype, shape and values (raw
    bytes on the CPU) of every tensor, in sorted name order.  Unlike the hash of the file it
    is a function of the weights alone."""
    folded, _ = load_folded(str(path))
    digest = hashlib.sha256()
    for name, tensor in sorted(folded.state().items()):
        tensor = tensor.detach().cpu().contiguous()
        digest.update(f"{name}|{tensor.dtype}|{tuple(tensor.shape)}|".encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


# What stands in the record of budget-source hashes for a source that did not run (it has no weights
# to pair with): the key its meta.json records it under (``session.NOT_RUN_KEYS``).  Neither is a
# SHA-256, so no weights ever equal them.
DIVERGED_SOURCE = "diverged"
NOT_TRAINED_SOURCE = "not_trained"
NOT_RUN_SOURCES = {DIVERGED_SOURCE: "diverged", NOT_TRAINED_SOURCE: "not trained"}  # marker -> word of the reason


def _source_state(sess: Session, seed: int, source: str) -> tuple[str, dict] | None:
    """``session.arm_not_run`` of a budget source of ``seed`` (an arm of this experiment, or
    ``"<experiment>:<arm>"`` of another one under the same output root): whether its
    ``meta.json`` records ``diverged`` or ``not_trained``."""
    experiment, arm = budget_source(source)
    paths = sess.paths if experiment is None else RunPaths.make(sess.paths.out_root, experiment)
    return arm_not_run(paths, seed, arm)


def _source_hashes(sess: Session, seed: int, internal_only: bool = False) -> dict[str, str]:
    """:func:`_weights_sha256` of every budget source of the budget arms planned for ``seed``
    (``internal_only``: only the sources that are arms of this experiment); for a source that did
    not run (:func:`_source_state`) instead the key its ``meta.json`` records it under,
    ``DIVERGED_SOURCE`` or ``NOT_TRAINED_SOURCE`` (it has no weights to pair with).
    ``FileNotFoundError`` naming the other sources whose weight file is missing (a source that
    was never trained: training stops rather than leave its budget arms out)."""
    sources = [s for s in _budget_sources(sess.cfg, seed) if not internal_only or budget_source(s)[0] is None]
    state = {s: _source_state(sess, seed, s) for s in sources}
    missing = [f"{s} ({_source_weights(sess, seed, s)})" for s in sources
               if state[s] is None and not _source_weights(sess, seed, s).exists()]
    if missing:
        raise FileNotFoundError(f"seed {seed}: phase 2 needs the trained weights of its budget sources {missing}: train "
                                "phase 1 first (an external source \"<experiment>:<arm>\": train that experiment first)")
    return {s: state[s][0] if state[s] is not None else _weights_sha256(_source_weights(sess, seed, s))
            for s in sources}


def _unrunnable(specs: list[ArmSpec], hashes: dict[str, str]) -> dict[str, str]:
    """The budget arms among ``specs`` whose budget source did not run (its entry in ``hashes``,
    :func:`_source_hashes`, is ``DIVERGED_SOURCE`` or ``NOT_TRAINED_SOURCE``), with the reason
    their ``meta.json`` records: "budget source <source> diverged" / "budget source <source> not
    trained" (docs/praeregistrierung.md, section 12: such an arm is not trained and has not run)."""
    return {s.name: f"budget source {s.budget_from} {NOT_RUN_SOURCES[hashes[s.budget_from]]}" for s in specs
            if s.budget_from is not None and hashes.get(s.budget_from) in NOT_RUN_SOURCES}


def _read_checkpoint(path: Path, device: torch.device) -> dict:
    try:
        return torch_load(path, map_location=device)
    except Exception as err:
        raise RuntimeError(f"cannot read checkpoint {path} ({err}); delete it or rerun with force=True") from err


def _hashes_differ(recorded: Any, hashes: dict[str, str], complete: bool) -> bool:
    """Whether a record of budget-source hashes is not ``hashes``: with ``complete`` any
    difference (also another set of sources); else only for the sources in ``hashes``."""
    if complete:
        return recorded != hashes
    recorded = recorded if isinstance(recorded, dict) else {}
    return any(recorded.get(source) != value for source, value in hashes.items())


def _stale_phase2(sess: Session, seed: int, hashes: dict[str, str], complete: bool = True) -> list[str]:
    """Phase-2 products of ``seed`` made against other budget-source weights than ``hashes``
    (:func:`_source_hashes`; with ``complete=False`` a part of the sources, compared one by
    one): ``budgets.json`` whose ``weights_sha256`` differs, meta files of budget arms whose
    ``budget.source_weights_sha256`` differs from the hash of their source (or is absent) and
    -- only while ``budgets.json`` is missing -- the phase-2 checkpoint whose
    ``budget_sources_sha256`` differs (a checkpoint of another config does not count: it is
    never continued).  While ``budgets.json`` exists the checkpoint needs no look: it was
    written against the budgets in that file, which are written only after every phase-2
    product was checked against the source weights or removed."""
    paths = sess.paths
    stale = []
    budgets_path = paths.budgets(seed)
    if budgets_path.exists() and _hashes_differ(read_json(budgets_path).get("weights_sha256"), hashes, complete):
        stale.append("train/budgets.json")
    for spec in sess.cfg.arms_in_phase(2):
        meta_path = paths.arm_meta(seed, spec.name)
        if spec.budget_from in hashes and meta_path.exists():
            budget = read_json(meta_path).get("budget") or {}
            if budget.get("source_weights_sha256") != hashes[spec.budget_from]:
                stale.append(f"arms/{spec.name}/meta.json")
    ckpt_path = paths.train_ckpt(seed, 2)
    if not budgets_path.exists() and ckpt_path.exists():
        ckpt = _read_checkpoint(ckpt_path, torch.device("cpu"))
        if ckpt.get("config_sha256") == sess.sha and _hashes_differ(ckpt.get("budget_sources_sha256"), hashes,
                                                                     complete):
            stale.append("train/phase2.ckpt.pt")
    return stale


def _remove_phase2_products(sess: Session, seed: int) -> list[str]:
    """Delete everything phase 2 of ``seed`` has written; returns the removed file names."""
    paths = sess.paths
    targets = [paths.budgets(seed), paths.train_ckpt(seed, 2), paths.train_log(seed, 2), paths.train_done(seed, 2)]
    for spec in sess.cfg.arms_in_phase(2):
        targets += [paths.weights(seed, spec.name), paths.arm_meta(seed, spec.name)]
    removed = []
    for path in targets:
        if path.exists():
            path.unlink()
            removed.append(str(path.relative_to(paths.seed_dir(seed))))
    return removed


def _measure_budgets(sess: Session, seed: int, hashes: dict[str, str], ident: dict) -> dict:
    """Content of ``budgets.json``: the stamp, the run identity ``ident``, ``seed``,
    ``weights_sha256`` (= ``hashes``, also for the sources that did not run), ``n_tokens``,
    ``matmul_tf32`` (TF32 allowed during the measurement; both None when no source ran) and per
    budget source that ran (the keys of ``hashes`` with a weights hash) ``{side: {"rate_head":
    [H], "rate_mean": x}}`` measured on ``pool.stream_val`` with its folded weights."""
    sources = [name for name, value in hashes.items() if value not in NOT_RUN_SOURCES]
    folded = {}
    for name in sources:
        folded[name] = load_folded(str(_source_weights(sess, seed, name)), sess.device)[0]
        if folded[name].activation != "relu":
            raise ValueError(f"budget source {name} has no firing rates (activation {folded[name].activation})")
    measured = _stream_val_pass(sess, folded, fidelity=False) if sources else {}
    first = measured[sources[0]] if sources else {"n_tokens": None, "matmul_tf32": None}
    data: dict[str, Any] = {**sess.stamp(), **ident, "seed": seed, "weights_sha256": hashes,
                            "n_tokens": first["n_tokens"], "matmul_tf32": first["matmul_tf32"]}
    for name in sources:
        data[name] = {side: {"rate_head": measured[name][f"rate_{side}"].mean(dim=1).tolist(),
                             "rate_mean": float(measured[name][f"rate_{side}"].mean())} for side in SIDES}
    return data


def _check_recorded_targets(sess: Session, seed: int, data: dict) -> list[str]:
    """``RuntimeError`` unless every planned budget arm with a meta file was trained against
    the budgets in ``data`` (recorded ``budget.<side>.target`` equal to the float32
    ``rate_head`` of its source within ``BUDGET_RECHECK_TOL``); an arm that was not trained (its
    budget source did not run) has no target and is not checked.  Returns the names of the arms
    checked."""
    checked = []
    for spec in sess.cfg.arms_in_phase(2):
        meta_path = sess.paths.arm_meta(seed, spec.name)
        if not sess.cfg.planned(seed, spec.name) or not meta_path.exists():
            continue
        state = arm_not_run(sess.paths, seed, spec.name)
        if state is not None and state[0] == "not_trained":
            continue
        checked.append(spec.name)
        recorded = read_json(meta_path)["budget"]
        for side in SIDES:
            want = torch.tensor(data[spec.budget_from][side]["rate_head"], dtype=torch.float32).double()
            got = torch.tensor(recorded[side]["target"], dtype=torch.float64)
            diff = float((got - want).abs().max()) if got.shape == want.shape else math.inf
            if not diff <= BUDGET_RECHECK_TOL:
                raise RuntimeError(f"seed {seed}: budgets.json was missing and has been measured again, but arm "
                                   f"{spec.name} was trained against other budgets (side {side}: largest difference "
                                   f"{diff:.3g}, tolerance {BUDGET_RECHECK_TOL}); rerun phase 2 with force=True")
    return checked


def _prepare_budgets(sess: Session, seed: int, force: bool, ident: dict
                     ) -> tuple[dict[str, dict[str, torch.Tensor]], dict[str, str]]:
    """Budgets of phase 2 and the weights they belong to: ``(budgets, hashes)`` with
    ``budgets`` source -> side -> float32 ``[H]`` on the session's device (for the sources that
    ran) and ``hashes`` source -> :func:`_weights_sha256` of its weight file, or the marker of a
    source that did not run (:func:`_source_hashes`; its budget arms are not trained,
    :func:`_unrunnable`).

    For every budget source of the budget arms planned for ``seed`` (an arm of this experiment,
    or ``"<experiment>:<arm>"`` of another one, :func:`_source_weights`) the budget is the mean
    firing rate per head and side of its trained (folded) weights on all positions of this
    session's ``pool.stream_val``: ``rate_head[h]`` = mean over the head's neurons of the
    fraction of tokens on which the neuron fires, ``rate_mean`` = mean over all neurons of the
    side (:func:`_measure_budgets`, stored in ``paths.budgets(seed)``).

    Needs a finished phase 1 (done marker) and the weight file of every source that ran;
    otherwise ``FileNotFoundError`` before anything is touched.  Then:

    * ``force``, or phase-2 products made against other source weights
      (:func:`_stale_phase2`): every phase-2 product is removed, the budgets are measured;
    * ``budgets.json`` present: it is used;
    * ``budgets.json`` missing: the budgets are measured again; every budget arm whose meta
      file exists must have been trained against exactly these budgets
      (:func:`_check_recorded_targets`, else ``RuntimeError``); nothing is removed."""
    paths = sess.paths
    if not paths.train_done(seed, 1).exists():
        raise FileNotFoundError(f"seed {seed}: phase 2 needs a finished phase 1 (no {paths.train_done(seed, 1)}); "
                                "train phase 1 first")
    hashes = _source_hashes(sess, seed)
    path = paths.budgets(seed)
    stale = [] if force else _stale_phase2(sess, seed, hashes)
    if force or stale:
        removed = _remove_phase2_products(sess, seed)
        if stale:
            log(f"seed {seed}: {stale} were made against other budget-source weights than those on disk; "
                f"removed the phase-2 products {removed}")
        elif removed:
            log(f"seed {seed}: phase 2 forced, removed its products {removed}")
    if force or stale or not path.exists():
        data = _measure_budgets(sess, seed, hashes, ident)
        checked = [] if force or stale else _check_recorded_targets(sess, seed, data)
        if checked:
            log(f"seed {seed}: budgets.json was missing; measured again, it equals the budgets of the trained "
                f"arms {checked}")
        write_json(path, data)
    data = read_json(path)
    budgets = {name: {side: torch.tensor(data[name][side]["rate_head"], dtype=torch.float32, device=sess.device)
                      for side in SIDES} for name, value in hashes.items() if value not in NOT_RUN_SOURCES}
    return budgets, hashes


# ---------------------------------------------------------------------------- checkpoints
def _save_checkpoint(sess: Session, seed: int, phase: int, arm_steps: dict[str, int], arms: list[_Arm],
                     wall_seconds: float, ident: dict, links: dict[str, str] | None,
                     diverged: dict[str, dict]) -> None:
    """``{"step", "arm_steps", "diverged", "seed", "phase", **ident, "budget_sources_sha256",
    "wall_seconds", "arms": {name: {"model", "opt"}}}`` with ``ident`` the run identity
    (:func:`_run_identity`) -- plain tensors, numbers, strings and None only (readable with
    ``weights_only``).  ``arm_steps``: the next step of every arm (for an arm that diverged, the
    step at which it did); ``step``: the smallest of them; ``diverged``: ``{arm: {"step",
    "error"}}`` of the arms that diverged (never trained again).  ``budget_sources_sha256`` is
    the :func:`_source_hashes` phase 2 trains against (None in phase 1)."""
    names = [arm.spec.name for arm in arms]
    if sorted(arm_steps) != sorted(names) or not set(diverged) <= set(names):
        raise RuntimeError(f"checkpoint of seed {seed} phase {phase}: steps of {sorted(arm_steps)} and divergences "
                           f"of {sorted(diverged)} for arms {names}")
    state = {"step": min(arm_steps.values()), "arm_steps": {name: int(arm_steps[name]) for name in names},
             "diverged": {name: {"step": int(d["step"]), "error": str(d["error"])} for name, d in diverged.items()},
             "seed": seed, "phase": phase, **ident, "budget_sources_sha256": links, "wall_seconds": wall_seconds,
             "arms": {arm.spec.name: {"model": dict(arm.student.state_dict()), "opt": arm.opt.state_dict()}
                      for arm in arms}}
    atomic_torch_save(sess.paths.train_ckpt(seed, phase), state)


def _restore_checkpoint(sess: Session, seed: int, phase: int, arms: list[_Arm], total: int, ident: dict,
                        links: dict[str, str] | None) -> tuple[dict[str, int], float, dict[str, dict]]:
    """Load the checkpoint of this phase into the arms; returns ``(arm_steps, wall_seconds,
    diverged)`` with ``arm_steps`` the next step of every arm and ``diverged`` the arms that
    diverged (``{arm: {"step", "error"}}``, their step in ``arm_steps``) -- all 0, 0.0 and none
    if there is no checkpoint or it belongs to another config.  ``RuntimeError`` for a
    checkpoint of the same config and other inputs (another token pool, student format or
    settings: the fields are named), or one that does not fit seed, phase, arms, step count,
    divergences or budget-source weights (``links``), and for a checkpoint written before
    divergences were recorded whose arms stand at different steps: there an arm diverged, and
    continuing would train it again (docs/praeregistrierung.md, section 12)."""
    names = [arm.spec.name for arm in arms]
    path = sess.paths.train_ckpt(seed, phase)
    if not path.exists():
        return dict.fromkeys(names, 0), 0.0, {}
    ckpt = _read_checkpoint(path, sess.device)
    if ckpt.get("config_sha256") != ident["config_sha256"]:
        log(f"seed {seed} phase {phase}: checkpoint of another config ignored, starting at step 0")
        return dict.fromkeys(names, 0), 0.0, {}
    fields = _differing(ckpt, ident)
    if fields:
        raise RuntimeError(f"checkpoint {path} was written for other inputs ({', '.join(fields)} differ); "
                           "delete it or rerun with force=True")
    step, arm_steps, diverged = ckpt.get("step"), ckpt.get("arm_steps"), ckpt.get("diverged", {})
    steps_fit = (isinstance(arm_steps, dict) and sorted(arm_steps) == sorted(names)
                 and all(isinstance(v, int) and 0 <= v <= total for v in arm_steps.values())
                 and step == min(arm_steps.values()))
    if steps_fit and "diverged" not in ckpt and len(set(arm_steps.values())) > 1:
        raise RuntimeError(f"checkpoint {path} was written before divergences were recorded, and its arms stand at "
                           f"different steps ({arm_steps}): an arm diverged there, and a diverged arm is not trained "
                           "again (docs/praeregistrierung.md, section 12); rerun with force=True")
    diverged_fit = steps_fit and isinstance(diverged, dict) and all(
        name in arm_steps and isinstance(d, dict) and d.get("step") == arm_steps[name]
        and isinstance(d.get("error"), str) for name, d in diverged.items())
    if (ckpt.get("seed") != seed or ckpt.get("phase") != phase or sorted(ckpt.get("arms", {})) != sorted(names)
            or not steps_fit or not diverged_fit or ckpt.get("budget_sources_sha256") != links):
        raise RuntimeError(f"checkpoint {path} does not fit seed {seed}, phase {phase}, arms {names}, "
                           f"{total} steps, budget sources {links}; delete it or rerun with force=True")
    for arm in arms:
        entry = ckpt["arms"][arm.spec.name]
        arm.student.load_state_dict(entry["model"])
        arm.opt.load_state_dict(entry["opt"])
    return ({name: int(arm_steps[name]) for name in names}, float(ckpt["wall_seconds"]),
            {name: {"step": int(d["step"]), "error": d["error"]} for name, d in diverged.items()})


# ---------------------------------------------------------------------------- one phase
def _phase_outputs(sess: Session, seed: int, phase: int, specs: list[ArmSpec], not_run: set[str]) -> list[Path]:
    """Files a finished phase must have besides its done marker (``specs``: the arms planned
    for the seed; ``not_run``: those of them that did not run, which have no weight file)."""
    paths = sess.paths
    outputs = [p for s in specs for p in ([] if s.name in not_run else [paths.weights(seed, s.name)])
               + [paths.arm_meta(seed, s.name)]]
    return outputs + ([paths.budgets(seed)] if phase == 2 and specs else [])


def _arm_results(paths: RunPaths, seed: int, name: str) -> list[Path]:
    """The result files the later stages make from the weights of an arm: evaluation
    (``eval/<arm>.json|.npz``), decomposition (``decompose/<arm>.json|.npz``) and pair check
    (``paircheck/<arm>.json``) of the seed."""
    return [paths.eval_json(seed, name), paths.eval_npz(seed, name), paths.decompose_json(seed, name),
            paths.decompose_npz(seed, name), paths.paircheck_json(seed, name)]


def _remove_not_run(paths: RunPaths, seed: int, name: str) -> list[str]:
    """Delete the weight file and the results (:func:`_arm_results`) of an arm that did not run,
    left from an earlier run of it: they are not the result of this training.  Returns the
    deleted files relative to the seed directory."""
    removed = []
    for path in [paths.weights(seed, name), *_arm_results(paths, seed, name)]:
        if path.exists():
            path.unlink()
            removed.append(str(path.relative_to(paths.seed_dir(seed))))
    return removed


def _marked_not_run(done: dict) -> set[str]:
    """The arms a done marker lists as not run: under ``diverged`` and ``not_trained``."""
    return {name for key in ("diverged", "not_trained") for name in (done.get(key) or {})}


def _phase_complete(sess: Session, seed: int, phase: int, specs: list[ArmSpec]) -> bool:
    """Done marker and every output of the phase exist (``specs``: the arms planned for the
    seed; no weight file for an arm the done marker lists as not run, :func:`_marked_not_run`).
    (That they were made from this session's inputs and, in phase 2, against the budget-source
    weights on disk is established before: :func:`_foreign_products`, :func:`_prepare_budgets`.)"""
    done = sess.paths.train_done(seed, phase)
    if not done.exists():
        return False
    not_run = _marked_not_run(read_json(done))
    return all(p.exists() for p in _phase_outputs(sess, seed, phase, specs, not_run))


def _holds(path: Path, folded: FoldedQK, metadata: dict) -> bool:
    """True if ``path`` holds exactly ``folded`` (tensor names, dtypes, shapes, values) with
    exactly the metadata ``save_folded(path, folded, metadata)`` writes."""
    if not path.exists():
        return False
    old, old_meta = load_folded(str(path))
    if old_meta != {**{k: str(v) for k, v in metadata.items()}, "activation": folded.activation}:
        return False
    a, b = old.state(), folded.state()
    return a.keys() == b.keys() and all(
        a[k].dtype == b[k].dtype and a[k].shape == b[k].shape and torch.equal(a[k], b[k].detach().cpu()) for k in a)


def _arm_settings(settings: dict, name: str, blockers: list[str]) -> dict:
    """The ``settings`` entry of an arm's ``meta.json``: ``lr_factor`` and ``coef`` of the arm
    (:func:`resolve_settings`), ``source`` ("pilot_choice", or "config" where the values are the
    config's), ``entry`` (the entry of the pilot choice the values come from, or "config"),
    ``file`` (the pilot choice read, or None) and ``blockers_accepted`` (what this run went
    ahead with by decision: the blockers of the pilot's gate, the line on arms without a chosen
    setting (:func:`_accepted_blockers`) and the lines on a calibration that has not passed
    (:func:`_accepted_calibration`); empty when there was none)."""
    arm = settings["arms"][name]
    source = "config" if arm["entry"] == "config" else settings["source"]
    return {"lr_factor": arm["lr_factor"], "coef": arm["coef"], "source": source, "entry": arm["entry"],
            "file": settings["file"], "blockers_accepted": list(blockers)}


def _finalize_phase(sess: Session, seed: int, phase: int, specs: list[ArmSpec], arms: list[_Arm], steps: int,
                    wall_seconds: float, links: dict[str, str] | None, ident: dict, settings: dict,
                    blockers: list[str], diverged: dict[str, dict], not_trained: dict[str, str],
                    extra: dict) -> None:
    """Held-out numbers, folded weights, meta files and the done marker of a trained phase.

    ``specs``: the (resolved) arms planned for the seed in this phase, in config order;
    ``arms``: those that were trained (all but ``not_trained``); ``extra``: entries every
    ``meta.json`` gets besides (``calibration_sha256`` of the main grid: its pinned calibration,
    :func:`_pin_calibration`).
    A weight file that already holds exactly these tensors and metadata is left untouched.
    After phase 1, the phase-2 products made against other weights of a budget source of this
    experiment than the ones just written -- or against weights of a source that has just
    diverged -- are removed (:func:`_stale_phase2`).

    ``diverged`` (``{arm: {"step", "error"}}``): these arms get no held-out pass and no weight
    file (one left from an earlier run is deleted, with the evaluation, decomposition and pair
    check made from it, :func:`_remove_not_run`: they are not the result of this training); their
    ``meta.json`` records ``diverged`` and the steps they took, with the held-out numbers NaN and
    ``heldout_rates`` and ``constraint`` null.  ``not_trained`` (``{arm: reason}``, budget arms
    whose budget source did not run, :func:`_unrunnable`): the same, with ``not_trained:
    {"reason"}``, no step, no student (``n_parameters``, ``init`` and ``lr`` null) and the
    budget-source marker in ``budget.source_weights_sha256``.  ``steps``: the steps of the arms
    that finished (the phase's step count); when every arm diverged, the most steps one of them
    took.  The done marker ``{**stamp, seed, phase, arms (every planned arm), steps, tokens_seen
    (``steps`` times the tokens of a step), wall_seconds, diverged, not_trained ({arm:
    {"reason"}})}`` is written in every case: the phase is finished, and an arm that did not run
    is never trained again (docs/praeregistrierung.md, section 12)."""
    _, adapter, pool = _parts(sess)
    cfg, paths = sess.cfg, sess.paths
    tcfg = cfg.train
    live = [arm for arm in arms if arm.spec.name not in diverged]
    for arm in arms:
        arm.student.eval()
    folded = {arm.spec.name: arm.student.fold() for arm in live}
    held = _stream_val_pass(sess, folded, fidelity=True) if live else {}
    last = {}
    for record in read_log(paths.train_log(seed, phase)):
        last[record["arm"]] = record
    stamp = {**sess.stamp(), **ident}
    dense_threshold = cfg.eval.dense_primary
    not_run_numbers = {"heldout_matmul_tf32": None, "heldout_n_tokens": 0, "heldout_pattern_kl": math.nan,
                       "heldout_output_nmse": math.nan, "heldout_loss": math.nan, "heldout_rates": None,
                       "constraint": None, "dense_threshold": dense_threshold, "cap_tolerance": CAP_TOLERANCE}
    kept, removed = [], []
    for arm in arms:
        spec, name = arm.spec, arm.spec.name
        arm_steps = diverged[name]["step"] if name in diverged else steps
        tokens_seen = arm_steps * tcfg.batch_seqs * pool.seq_len
        last_record = last.get(name)
        if name not in diverged and (last_record is None or last_record["step"] != steps - 1):
            log(f"seed {seed} phase {phase}: WARNING the training log has no record of the last step "
                f"({steps - 1}) for arm {name}; meta.last_log is null")
            last_record = None
        budget = None
        if spec.budget_from is not None:
            budget = {"source": spec.budget_from, "source_weights_sha256": links[spec.budget_from],
                      "ramp_frac": spec.budget_ramp_frac, "mode": spec.budget_mode,
                      **{side: {"target": arm.budget[side].double().tolist(),
                                "start": arm.budget_start[side].double().tolist()} for side in SIDES}}
        meta = {
            **stamp, "seed": seed, "arm": name, "phase": phase, "arm_spec": dataclasses.asdict(spec),
            "settings": _arm_settings(settings, name, blockers), **extra,
            "steps": arm_steps, "tokens_seen": tokens_seen, "n_parameters": arm.student.n_parameters(),
            "init": arm.init_diag, "optimizer": tcfg.optimizer,
            "lr": {group["name"]: group["initial_lr"] for group in arm.opt.param_groups},
            "sparsity": "cap" if spec.rate_cap is not None else ("budget" if spec.budget_from is not None else "none"),
            "cap_coef": arm.coef, "budget": budget,
            "prefix_autocast": tcfg.prefix_autocast if sess.device.type == "cuda" else "float32",
            "matmul_tf32": sess.device.type == "cuda",
        }
        if name in diverged:
            meta.update({"diverged": dict(diverged[name]), **not_run_numbers, "last_log": last_record,
                         "wall_seconds": wall_seconds})
            removed += _remove_not_run(paths, seed, name)
            write_json(paths.arm_meta(seed, name), meta)
            continue
        h = held[name]
        heldout_rates = {side: _heldout_side(spec, h[f"rate_{side}"], arm.student.side(side).n_heads,
                                             arm.student.side(side).n_neurons, dense_threshold) for side in SIDES}
        constraint = _constraint(spec, heldout_rates, arm.budget)
        if constraint["met"] is False:
            log(f"seed {seed} phase {phase}: WARNING arm {name} does not keep its {constraint['kind']} on the "
                f"held-out stream: max rate / limit q {constraint['max_ratio']['q']:.3g}, "
                f"k {constraint['max_ratio']['k']:.3g} (tolerance {constraint['tolerance']})")
        meta.update({
            "heldout_matmul_tf32": h["matmul_tf32"], "heldout_n_tokens": h["n_tokens"],
            "heldout_pattern_kl": h["pattern_kl"], "heldout_output_nmse": h["output_nmse"],
            "heldout_loss": tcfg.w_pattern * h["pattern_kl"] + tcfg.w_output * h["output_nmse"],
            "heldout_rates": heldout_rates, "constraint": constraint,
            "dense_threshold": dense_threshold, "cap_tolerance": CAP_TOLERANCE,
            "last_log": last_record, "wall_seconds": wall_seconds,
        })
        metadata = {**_metadata_identity(ident), "arm": name, "seed": seed, "phase": phase, "steps": steps,
                    "tokens_seen": tokens_seen, "n_parameters": meta["n_parameters"]}
        if _holds(paths.weights(seed, name), folded[name], metadata):
            kept.append(name)
        else:
            save_folded(str(paths.weights(seed, name)), folded[name], metadata)
        write_json(paths.arm_meta(seed, name), meta)
    for spec in specs:
        if spec.name not in not_trained:
            continue
        name = spec.name
        meta = {
            **stamp, "seed": seed, "arm": name, "phase": phase, "arm_spec": dataclasses.asdict(spec),
            "settings": _arm_settings(settings, name, blockers), **extra,
            "steps": 0, "tokens_seen": 0, "n_parameters": None, "init": None, "optimizer": tcfg.optimizer, "lr": None,
            "sparsity": "budget", "cap_coef": tcfg.cap_coef if spec.cap_coef is None else spec.cap_coef,
            "budget": {"source": spec.budget_from, "source_weights_sha256": links[spec.budget_from],
                       "ramp_frac": spec.budget_ramp_frac, "mode": spec.budget_mode},
            "prefix_autocast": None, "matmul_tf32": None,
            "not_trained": {"reason": not_trained[name]}, **not_run_numbers, "last_log": None, "wall_seconds": 0.0,
        }
        removed += _remove_not_run(paths, seed, name)
        write_json(paths.arm_meta(seed, name), meta)
    if kept:
        log(f"seed {seed} phase {phase}: weight files of {kept} already held these weights; left untouched")
    if removed:
        log(f"seed {seed} phase {phase}: removed the weights and results of the arms that did not run, left from an "
            f"earlier run of them: {removed}")
    if diverged or not_trained:
        log(f"seed {seed} phase {phase}: WARNING arms that did not run (docs/praeregistrierung.md, section 12; never "
            f"trained again): diverged {list(diverged)}, not trained {list(not_trained)}")
    if phase == 1 and any(cfg.planned(seed, s.name) for s in cfg.arms_in_phase(2)):
        internal = _source_hashes(sess, seed, internal_only=True)
        stale = _stale_phase2(sess, seed, internal, complete=False) if internal else []
        if stale:
            removed = _remove_phase2_products(sess, seed)
            log(f"seed {seed}: phase-1 weights changed ({stale} made against other weights), "
                f"removed the phase-2 products {removed}")
    write_json(paths.train_done(seed, phase), {
        **stamp, "seed": seed, "phase": phase, "arms": [spec.name for spec in specs], "steps": steps,
        "tokens_seen": steps * tcfg.batch_seqs * pool.seq_len, "wall_seconds": wall_seconds,
        "diverged": {name: dict(d) for name, d in diverged.items()},
        "not_trained": {name: {"reason": reason} for name, reason in not_trained.items()}})


def _train_phase(sess: Session, seed: int, phase: int, specs: list[ArmSpec], not_trained: dict[str, str],
                 shared: tuple[torch.Tensor, Basis] | None, budgets: dict[str, dict[str, torch.Tensor]] | None,
                 links: dict[str, str] | None, force: bool, stop_after: int | None, ident: dict, settings: dict,
                 blockers: list[str], extra: dict) -> dict[str, dict]:
    """Train (or finish training) the given (resolved, planned) arms of one phase of one seed;
    see the module docstring.  ``specs``: every arm planned for the seed in this phase;
    ``not_trained``: those of them not to be trained (:func:`_unrunnable`); ``shared``: the
    calibration inputs and the ICA basis of the seed (None when there is no arm to train);
    ``budgets`` and ``links`` are those of :func:`_prepare_budgets` (phase 2) or None; ``ident``
    the run identity (:func:`_run_identity`); ``extra`` what every ``meta.json`` gets besides.
    Returns the arms that diverged, ``{arm: {"step", "error"}}`` (also those of a checkpoint the
    phase continued from); they are finalised as not run (:func:`_finalize_phase`), never
    trained again, and nothing is raised for them."""
    model, adapter, pool = _parts(sess)
    cfg, paths = sess.cfg, sess.paths
    tcfg = cfg.train
    total = total_steps(sess)
    if force:
        paths.train_ckpt(seed, phase).unlink(missing_ok=True)
    trainable = [s for s in specs if s.name not in not_trained]
    if not trainable:  # every arm of the phase waits for a budget source that did not run
        paths.train_done(seed, phase).unlink(missing_ok=True)
        _finalize_phase(sess, seed, phase, specs, [], 0, 0.0, links, ident, settings, blockers, {}, not_trained, extra)
        return {}
    was_finished = not force and paths.train_done(seed, phase).exists()

    arms = _build_arms(sess, seed, trainable, shared[0], shared[1], budgets)
    arm_steps, wall_before, diverged = _restore_checkpoint(sess, seed, phase, arms, total, ident, links)
    start = min(arm_steps.values())
    unfinished = [name for name, k in arm_steps.items() if k < total and name not in diverged]
    if was_finished and unfinished:
        not_run = set(diverged) | set(not_trained)
        missing = [str(p.relative_to(paths.seed_dir(seed))) for p in _phase_outputs(sess, seed, phase, specs, not_run)
                   if not p.exists()]
        raise RuntimeError(f"seed {seed} phase {phase} is finished (done marker) but {missing} are missing and "
                           f"there is no final checkpoint to finalise them from (checkpoint step {start} of {total}); "
                           "restore the missing files, or rerun with force=True to retrain every arm of the phase")
    paths.train_done(seed, phase).unlink(missing_ok=True)  # not finished until finalised again
    _truncate_log(paths.train_log(seed, phase), arm_steps)
    behind = {name: k for name, k in arm_steps.items() if k < total and name not in diverged}
    log(f"seed {seed} phase {phase}: {len(arms)} arms, steps {start}..{total} of {total}"
        + (f" (arms continuing from their own step: {behind})" if len(set(arm_steps.values())) > 1 else "")
        + (f" (diverged before, not trained again: {list(diverged)})" if diverged else "")
        + (f" (not trained, their budget source did not run: {list(not_trained)})" if not_trained else "")
        + f", {tcfg.batch_seqs} x {pool.seq_len} tokens per step")

    order = pool.order(seed)
    B = tcfg.batch_seqs
    autocast = prefix_autocast_dtype(tcfg, sess.device)
    dense_threshold = cfg.eval.dense_primary
    t_loop = t_log = time.perf_counter()
    tokens_since_log = 0
    wall = wall_before
    saved = True  # the checkpoint on disk holds the current state of every arm
    with _tf32_matmul(sess.device):
        for step in range(start, total):
            stepping = [arm for arm in arms if arm_steps[arm.spec.name] == step and arm.spec.name not in diverged]
            if not stepping:
                if all(arm_steps[arm.spec.name] >= total or arm.spec.name in diverged for arm in arms):
                    break  # every arm is finished or has diverged
                continue  # (an arm continues from a later step of its own)
            ids = pool.train_batch(order[step * B:(step + 1) * B]).to(sess.device)
            x = adapter.capture_x(model, ids, autocast)
            v, nat_logp, nat_out = _native_targets(adapter, x)
            do_log = step % tcfg.log_every == 0 or step == total - 1
            records, newly_diverged = [], False
            for arm in stepping:
                try:
                    records.append(_arm_step(arm, adapter, tcfg, x, v, nat_logp, nat_out, step, total,
                                             dense_threshold, do_log))
                except FloatingPointError as err:  # the arm is as it was before this step (_arm_step)
                    diverged[arm.spec.name] = {"step": step, "error": str(err)}
                    newly_diverged = True
                    log(f"seed {seed} phase {phase}: WARNING {err}; arm {arm.spec.name} has diverged: it stops before "
                        f"step {step}, has not run and is not trained again (docs/praeregistrierung.md, section 12); "
                        "the other arms go on")
                    continue
                arm_steps[arm.spec.name] = step + 1
            saved = False
            tokens_since_log += ids.numel()
            next_step = step + 1
            if do_log and records:
                _sync(sess.device)
                now = time.perf_counter()
                for record in records:
                    record["tokens_per_s"] = tokens_since_log / max(now - t_log, 1e-9)
                _append_log(paths.train_log(seed, phase), records)
                t_log, tokens_since_log = now, 0
            # a divergence is recorded at once: an interruption before the next regular checkpoint must not
            # train the arm again from an earlier one (docs/praeregistrierung.md, section 12)
            if newly_diverged or next_step % tcfg.ckpt_every == 0 or next_step == total:
                wall = wall_before + time.perf_counter() - t_loop
                _save_checkpoint(sess, seed, phase, arm_steps, arms, wall, ident, links, diverged)
                saved = True
                loss_values = [record["loss"] for record in records]
                log(f"seed {seed} phase {phase}: step {next_step}/{total}"
                    + (f", lr schedule x{records[0]['lr_schedule']:.3f}, loss min/median/max {min(loss_values):.4g}/"
                       f"{statistics.median(loss_values):.4g}/{max(loss_values):.4g} over {len(records)} arms"
                       if records else ", no arm took this step")
                    + f", {next_step * B * pool.seq_len / max(wall, 1e-9):.0f} tokens/s")
            if stop_after is not None and next_step == stop_after:
                raise TrainingInterrupted(f"seed {seed} phase {phase}: stopped after step {next_step}")
    if not saved:  # the loop ended before a checkpoint was due (every arm left has diverged)
        wall = wall_before + time.perf_counter() - t_loop
        _save_checkpoint(sess, seed, phase, arm_steps, arms, wall, ident, links, diverged)
    # every arm that did not diverge has taken all ``total`` steps; a diverged arm keeps the steps it took
    _finalize_phase(sess, seed, phase, specs, arms, max(arm_steps.values()), wall, links, ident, settings, blockers,
                    diverged, not_trained, extra)
    return diverged


def _mark_empty_phase(sess: Session, seed: int, phase: int, ident: dict) -> None:
    """The done marker of a phase without arms planned for the seed: ``{**sess.stamp(), **ident,
    seed, phase, "arms": [], "steps": 0, "tokens_seen": 0, "wall_seconds": 0.0, "diverged": {},
    "not_trained": {}, "note": "no arms in this phase"}``.  An existing marker that says the same
    apart from its ``provenance`` is left untouched, so that a rerun which trains nothing writes
    nothing."""
    path = sess.paths.train_done(seed, phase)
    marker = {**sess.stamp(), **ident, "seed": seed, "phase": phase, "arms": [], "steps": 0, "tokens_seen": 0,
              "wall_seconds": 0.0, "diverged": {}, "not_trained": {}, "note": "no arms in this phase"}
    try:
        stored = read_json(path) if path.exists() else None
    except (OSError, ValueError):
        stored = None
    same = isinstance(stored, dict) and ({k: v for k, v in stored.items() if k != "provenance"}
                                         == {k: v for k, v in marker.items() if k != "provenance"})
    if not same:
        write_json(path, marker)


# ---------------------------------------------------------------------------- entry points
def run_training(sess: Session, seeds=None, phases=(1, 2), force: bool = False, *, accept_blockers: bool = False,
                 accept_calibration: bool = False, _stop_after: int | None = None) -> dict:
    """Train the arms of the given phases for the given seeds (default: all seeds of the
    config); an arm only for the seeds the config plans for it (``cfg.planned``).  A finished
    phase is skipped unless ``force``; an unfinished one continues from its checkpoint.
    ``force`` retrains from step 0 (the ICA basis of the seed is kept).

    Before any work: the config and the pool are checked (:func:`_check_inputs`), the settings
    are resolved (:func:`resolve_settings`: with a pilot in the config, a missing or
    inconsistent choice raises ``RuntimeError`` naming the pilot command) and the pilot's gate
    must be clear, and every arm on the chosen setting of its family, unless ``accept_blockers``
    (:func:`_accepted_blockers`; a calibration run whose pilot delivered no cap setting at all,
    neither a chosen nor a nearest one, is refused regardless, :func:`_refuse_failed_calibration`);
    the main grid (``design.calibration``) starts only after its calibration passed unless
    ``accept_calibration`` (:func:`_accepted_calibration`); and every existing
    training product of the requested seeds must have been made from this session's inputs and
    settings (:func:`_foreign_products`; products of phases retrained with ``force`` are
    exempt), else ``RuntimeError`` naming them.  For the main grid, before the first phase
    this call trains, the fingerprint of the calibration report that existed before the main
    grid's first training step is taken from its pin (:func:`_pin_calibration`, which records it
    at that first step: None while there was no report) and written as ``calibration_sha256``
    into the ``meta.json`` of every arm this call finalises, also of the arms that did not run
    and when the calibration was accepted as failed or missing -- the same value in every call,
    whatever the report says by then (docs/praeregistrierung.md, section 10); other configs get
    no such key.  Everything runs in IEEE float32 (``precision.ieee_float32``) except the
    training steps (:func:`_tf32_matmul`).

    Returns ``{"seeds", "phases", "trained", "skipped", "diverged", "not_trained"}``; the
    entries of ``trained`` and ``skipped`` are ``"seed<k>/phase<p>"``.  ``diverged``
    (``{"<seed>/<arm>": {"step", "error"}}``) and ``not_trained`` (``{"<seed>/<arm>": reason}``)
    are the arms of the requested seeds and phases that did not run, as the done markers of
    their phases record them (trained now or before).  A phase without arms planned for the seed
    is recorded as done and listed as skipped.  An arm that diverges does not stop the training
    (docs/praeregistrierung.md, section 12): the other arms of its phase are trained to the end,
    the phase gets its done marker, a budget arm whose budget source did not run is not trained,
    and the later phases and seeds go on; nothing of this is ever trained again except with
    ``force``.

    ``_stop_after`` (tests only) raises :class:`TrainingInterrupted` as soon as that many steps
    of a phase are done -- after the checkpoint of that step if one is due, like a crash."""
    _check_inputs(sess)
    cfg = sess.cfg
    seeds = list(cfg.seeds) if seeds is None else [int(s) for s in seeds]
    unknown = [s for s in seeds if s not in cfg.seeds]
    if unknown:
        raise ValueError(f"seeds {unknown} are not in the config (config seeds: {cfg.seeds})")
    phases = sorted({int(p) for p in phases})
    if not phases or any(p not in PHASES for p in phases):
        raise ValueError(f"phases must be a non-empty subset of {PHASES}, got {phases}")
    resolved, settings = resolve_settings(sess, cfg.arms, require=True)
    _refuse_failed_calibration(sess, settings)
    blockers = _accepted_blockers(settings, accept_blockers)
    blockers += _accepted_calibration(cfg, sess.paths.out_root, accept_calibration)
    log(f"settings ({settings['source']}): " + ", ".join(
        f"{name} lr x{a['lr_factor']:g}" + ("" if a["coef"] is None else f" coef {a['coef']:g}")
        + (f" [{a['entry']}]" if settings["source"] == "pilot_choice" else "")
        for name, a in settings["arms"].items()))
    ident = _run_identity(sess, settings)
    exempt = set(phases) if force else set()
    foreign = {seed: _foreign_products(sess, seed, ident, exempt) for seed in seeds}
    foreign = {seed: found for seed, found in foreign.items() if found}
    if foreign:
        listed = "; ".join(f"seed{seed}/: {', '.join(found)}" for seed, found in foreign.items())
        raise RuntimeError(f"{sess.paths.root} holds training products made from other inputs (experiment, config, "
                           f"token pool, student format or pilot settings) than this session's: {listed}. Move them "
                           "away, or retrain the phases they belong to with force=True (--force)")
    trained, skipped, diverged, not_trained = [], [], {}, {}
    extra: dict | None = None  # what every meta.json gets besides: set before the first phase this call trains
    with precision.ieee_float32():
        for seed in seeds:
            shared = None
            for phase in phases:
                tag = f"seed{seed}/phase{phase}"
                specs = [s for s in resolved if s.phase == phase and cfg.planned(seed, s.name)]
                if not specs:
                    _mark_empty_phase(sess, seed, phase, ident)
                    skipped.append(tag)
                    continue
                budgets, links = _prepare_budgets(sess, seed, force, ident) if phase == 2 else (None, None)
                unrunnable = _unrunnable(specs, links) if links is not None else {}
                if not force and _phase_complete(sess, seed, phase, specs):
                    skipped.append(tag)
                else:
                    if extra is None:
                        extra = {"calibration_sha256": _pin_calibration(sess)} if cfg.design.calibration else {}
                    if shared is None and len(unrunnable) < len(specs):
                        seed_everything(seed)
                        x_calib = calibration_inputs(sess, seed)
                        shared = (x_calib, load_or_fit_basis(sess, seed, x_calib))
                    _train_phase(sess, seed, phase, specs, unrunnable, shared, budgets, links, force, _stop_after,
                                 ident, settings, blockers, extra)
                    trained.append(tag)
                done = read_json(sess.paths.train_done(seed, phase))
                diverged.update({f"{seed}/{name}": dict(d) for name, d in (done.get("diverged") or {}).items()})
                not_trained.update({f"{seed}/{name}": d["reason"]
                                    for name, d in (done.get("not_trained") or {}).items()})
    return {"seeds": seeds, "phases": phases, "trained": trained, "skipped": skipped, "diverged": diverged,
            "not_trained": not_trained}


def benchmark(sess: Session, steps: int = 20) -> dict:
    """Throughput of training on this machine; writes (only) ``sess.paths.bench_json``.

    Builds the phase-1 students planned for the first seed of the config, with the settings of
    :func:`resolve_settings` (the pilot's choice where there is one, else the arms' own values:
    the throughput does not depend on them), and runs ``BENCH_WARMUP_STEPS`` untimed plus
    ``steps`` timed training steps (real batches in the seed's data order, wrapping around a
    small pool; nothing is saved).  Reported, as means over the timed steps:

    seconds_per_step_prefix   batch loading, frozen prefix and native targets (shared by arms)
    seconds_per_step_arm      forward, backward and optimiser step, per arm
    seconds_per_step          prefix + all phase-1 arms
    hours_phase1_per_seed     ``steps_full * seconds_per_step / 3600``
    hours_phase2_per_seed     ``steps_full * (prefix + n_phase2_arms * mean arm seconds) / 3600``
                              (phase-2 arms are assumed to cost the mean phase-1 arm; 0 without
                              phase-2 arms)
    with ``steps_full = total_steps(sess)`` and the arm counts of the first seed.  Calibration,
    ICA, checkpoints and the held-out pass at the end of a phase are not included.
    ``peak_memory_bytes`` is the CUDA peak allocation during the steps (NaN on other devices).
    The config and pool are checked as by :func:`run_training`.  Precision as in training: the
    set-up (calibration inputs, ICA basis, students) in IEEE float32
    (``precision.ieee_float32``), the steps with the autocast prefix and, on CUDA, TF32 matrix
    products (:func:`_tf32_matmul`)."""
    if steps < 1:
        raise ValueError(f"benchmark needs steps >= 1, got {steps}")
    _check_inputs(sess)
    model, adapter, pool = _parts(sess)
    cfg, dev = sess.cfg, sess.device
    tcfg = cfg.train
    seed = cfg.seeds[0]
    planned = [s for s in cfg.arms if cfg.planned(seed, s.name)]
    resolved, settings = resolve_settings(sess, planned, require=False)
    specs = [s for s in resolved if s.phase == 1]
    if not specs:
        raise ValueError("the config has no phase-1 arms to benchmark")
    total = total_steps(sess)
    order = pool.order(seed)
    B = tcfg.batch_seqs
    n_batches = pool.n_train // B
    autocast = prefix_autocast_dtype(tcfg, dev)
    t_prefix = 0.0
    with precision.ieee_float32():
        seed_everything(seed)
        x_calib = calibration_inputs(sess, seed)
        arms = _build_arms(sess, seed, specs, x_calib, load_or_fit_basis(sess, seed, x_calib, save=False), None)
        del x_calib
        t_arm = {arm.spec.name: 0.0 for arm in arms}
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        with _tf32_matmul(dev):
            for i in range(BENCH_WARMUP_STEPS + steps):
                timed = i >= BENCH_WARMUP_STEPS
                _sync(dev)
                t0 = time.perf_counter()
                j = i % n_batches
                ids = pool.train_batch(order[j * B:(j + 1) * B]).to(dev)
                x = adapter.capture_x(model, ids, autocast)
                v, nat_logp, nat_out = _native_targets(adapter, x)
                _sync(dev)
                t1 = time.perf_counter()
                if timed:
                    t_prefix += t1 - t0
                for arm in arms:
                    _arm_step(arm, adapter, tcfg, x, v, nat_logp, nat_out, min(i, total - 1), total,
                              cfg.eval.dense_primary, False)
                    _sync(dev)
                    t2 = time.perf_counter()
                    if timed:
                        t_arm[arm.spec.name] += t2 - t1
                    t1 = t2
    prefix = t_prefix / steps
    per_arm = {name: t / steps for name, t in t_arm.items()}
    per_step = prefix + sum(per_arm.values())
    n_phase2 = len([s for s in resolved if s.phase == 2])
    tokens_per_step = B * pool.seq_len
    result = {
        **sess.stamp(), "seed": seed, "settings_source": settings["source"],
        "device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else str(dev),
        "device_type": dev.type,
        "prefix_autocast": tcfg.prefix_autocast if dev.type == "cuda" else "float32",
        "matmul_tf32": dev.type == "cuda",
        "optimizer": tcfg.optimizer,
        "steps_timed": steps, "steps_warmup": BENCH_WARMUP_STEPS,
        "tokens_per_step": tokens_per_step, "batch_seqs": B, "seq_len": pool.seq_len,
        "seconds_per_step_prefix": prefix, "seconds_per_step_arm": per_arm, "seconds_per_step": per_step,
        "tokens_per_s": tokens_per_step / per_step,
        "steps_full": total, "n_arms_phase1": len(arms), "n_arms_phase2": n_phase2,
        "hours_phase1_per_seed": total * per_step / 3600.0,
        "hours_phase2_per_seed": (total * (prefix + n_phase2 * statistics.fmean(per_arm.values())) / 3600.0
                                  if n_phase2 else 0.0),
        "peak_memory_bytes": torch.cuda.max_memory_allocated(dev) if dev.type == "cuda" else NAN,
    }
    write_json(sess.paths.bench_json, result)
    return result
