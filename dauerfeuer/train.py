"""Training of the arms and the throughput benchmark.

All arms of a phase are trained CONCURRENTLY on the same frozen-prefix activations: every
step runs the frozen network once up to the replaced layer, computes the native attention
pattern and block output once, and then takes one optimiser step per arm, one arm after the
other (only one arm's graph is alive at a time).  Arms of one seed are therefore paired: same
calibration tokens, same ICA basis, same data order.  Phase 1 holds the arms without a
budget, phase 2 the budget arms, whose budget is measured on the trained phase-1 arm.

Per seed and phase (``run_training``):

1. calibration inputs of the layer (:func:`calibration_inputs`) and the ICA basis
   (``paths.basis(seed)``, fitted once per seed and reused);
2. one student per arm (``init_ica.build_student``, deterministic);
3. ``total_steps`` optimiser steps; batch ``i`` is ``pool.order(seed)[i*B:(i+1)*B]``; the loss
   of an arm is ``w_pattern * mean KL(native pattern || pattern) + w_output * output NMSE
   + coef * (hinge_q + hinge_k)``;
4. a checkpoint every ``ckpt_every`` steps (``paths.train_ckpt``), a JSON line per arm every
   ``log_every`` steps (``paths.train_log``);
5. at the end: held-out numbers on ``pool.stream_val`` with the folded weights, folded weights
   (``paths.weights``), ``paths.arm_meta`` and the done marker ``paths.train_done``.

Files written (``<run>/seed<k>/``): ``basis.pt``, ``train/phase<p>.ckpt.pt``,
``train/phase<p>.log.jsonl``, ``train/phase<p>.done.json``, ``train/budgets.json``,
``arms/<arm>/weights.safetensors``, ``arms/<arm>/meta.json``; and ``<run>/bench.json``.

Identity of the products.  Every product records the inputs it was made from: the fields of
``sess.stamp()`` other than ``provenance`` -- experiment, config hash and content hashes of the
token pool (:func:`_identity`): JSON files at the top level, weight files as safetensors
metadata (the pool hashes as a JSON string), ``basis.pt`` and checkpoints as top-level
entries.  Before any work :func:`run_training` checks the existing done markers,
``budgets.json``, meta and weight files of the requested seeds and refuses (``RuntimeError``
naming files and fields) to skip, continue or pair with products of other inputs; ``force``
exempts the products of the phases it retrains.  ``basis.pt`` is checked when it is read and
is never exempt (a forced run keeps the basis).  A checkpoint of another config is ignored
(that phase restarts at step 0 and overwrites it); one of the same config and other inputs
(another token pool) is refused.

Consistency rules beyond plain resumption:

* a phase counts as finished if its done marker and the weights and meta file of every arm
  exist (phase 2 also ``budgets.json``).  A finished phase with a missing output file is
  finalised again from its final checkpoint; without one, ``RuntimeError`` (restore the
  files or retrain with ``force``) instead of an implicit retraining of every arm;
* finalising never rewrites a weight file that already holds exactly the same tensors and
  metadata (later stages identify a weight file by the hash of its bytes, and safetensors
  writes its metadata in no fixed order);
* pairing across phases: ``budgets.json``, the meta file of every budget arm and the phase-2
  checkpoint record the :func:`_weights_sha256` (a hash over the tensors) of the budget-source
  weights they were made against.  Phase-2 products are removed only when such a record
  differs from the source weights on disk (e.g. phase 1 was retrained with other results) or
  with ``force``, never because a file is missing: a lost ``budgets.json`` is measured again
  and must equal the budgets recorded by the trained arms (:func:`_prepare_budgets`);
* a non-finite loss or gradient stops the run before the optimiser step (no NaN ever reaches
  a checkpoint).

Precision.  The measurements of the trainer (calibration inputs, ICA basis, initial statistics
of the students, budgets, held-out numbers) run in float32 without autocast and with TF32
switched off, whatever the process has set (:func:`_measurement_precision`); the held-out
pattern KL is float64 (``measure.pattern_kl64``).  Only the training steps use the autocast
prefix and TF32 matrix products (CUDA only).

Constraint check.  ``meta.json`` states whether a cap or budget arm keeps its constraint on the
held-out stream (``constraint``, :func:`_constraint`); a violation is logged as a WARNING.  It
is a flag for the reader, not the preregistered acceptance rule (``gates.cap_holds``,
``gates.parity_holds``), which the analysis applies to the same held-out numbers.

Undefined entries of log lines and meta files are NaN (stored as the string ``"NaN"``, see
``utils.write_json`` / ``utils.as_float``): firing-rate statistics of the linear control and
``frac_over_cap`` of arms without a per-neuron cap.  The log entry ``n_over`` has two meanings
(see :func:`_batch_rate_stats`): a count of neurons for cap arms, a rate difference for budget
arms.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
import math
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import torch
from safetensors import safe_open

from . import losses
from .adapters.base import AttentionAdapter
from .config import ArmSpec, TrainCfg
from .gates import HEAD_RATIO
from .init_ica import Basis, build_student, fit_basis
from .measure import batches, pattern_kl64
from .neurons import FoldedQK, QKNeurons, load_folded, save_folded
from .optim import build_optimizer, lr_factor, set_lr
from .session import Session
from .utils import atomic_torch_save, atomic_write_text, log, read_json, seed_everything, torch_load, write_json

CALIB_MAX_TOKENS = 200_000  # calibration rows kept per seed (more are subsampled)
CAP_TOLERANCE = 1.15  # a neuron with held-out rate above CAP_TOLERANCE x cap is over its cap (frac_over_cap)
BUDGET_RECHECK_TOL = 1e-6  # budgets measured again must equal those recorded by the trained arms this closely
BENCH_WARMUP_STEPS = 3  # untimed steps before the benchmark starts its clock
PHASES = (1, 2)
SIDES = ("q", "k")
AUTOCAST_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": None}
BUDGETS_KEYS = ("seed", "n_tokens", "weights_sha256", "matmul_tf32")  # top-level keys of budgets.json next to the stamp
NAN = float("nan")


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


def _check_inputs(sess: Session) -> None:
    """Errors of the config or the token pool that would otherwise surface only after (part of)
    the training, raised as ``ValueError`` before any work:

    * no training step possible (:func:`total_steps`), ``train.ckpt_every`` or
      ``train.log_every`` below 1;
    * a token pool of another sequence length than ``cfg.data.seq_len``, or an empty held-out
      stream (the budgets and the held-out numbers are measured on it);
    * a ReLU arm with neither ``rate_cap`` nor ``budget_from`` (the design has no unconstrained
      ReLU arm; ``ExperimentCfg.validate`` lets one pass);
    * a budget source that is not a ReLU arm (the linear control has no firing rates), or whose
      name is a reserved top-level key of ``budgets.json``."""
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
    sources = _budget_sources(sess)
    linear = [name for name in sources if cfg.arm(name).activation != "relu"]
    if linear:
        raise ValueError(f"budget sources {linear} have no firing rates (activation identity)")
    clash = (set(sess.stamp()) | set(BUDGETS_KEYS)) & set(sources)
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
    """Set ``torch.backends.cuda.matmul.allow_tf32`` to ``matmul`` (and, unless ``cudnn`` is
    None, ``torch.backends.cudnn.allow_tf32`` to ``cudnn``) while the body runs; afterwards
    both switches and the float32 matmul precision are what they were.  The matmul switch is
    coupled to the precision, so the precision is set back by name whenever restoring the
    switch alone did not bring it back (e.g. "medium" becomes "high")."""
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
    """TF32 matrix products on CUDA while the body runs (the training steps), everything
    restored afterwards (:func:`_tf32_flags`); nothing changes on other devices."""
    if device.type != "cuda":
        yield
        return
    with _tf32_flags(True):
        yield


def _measurement_precision() -> contextlib.AbstractContextManager:
    """No TF32 (matmul and cuDNN) while the body runs, whatever the process has set; the
    previous settings are restored afterwards.  :func:`run_training` and :func:`benchmark`
    run entirely inside it, the training steps inside :func:`_tf32_matmul` within it."""
    return _tf32_flags(False, False)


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


def _truncate_log(path: Path, next_step: int) -> None:
    """Keep only the records of steps before ``next_step`` (steps that are run again after a
    resume must not appear twice)."""
    if not path.exists():
        return
    kept = [r for r in read_log(path) if r["step"] < next_step]
    if kept:
        atomic_write_text(path, "".join(json.dumps(r, sort_keys=True, allow_nan=False) + "\n" for r in kept))
    else:
        path.unlink()


# ---------------------------------------------------------------------------- identity of products
def _identity(sess: Session) -> dict:
    """The fields of ``sess.stamp()`` that name the inputs of a training product: all but
    ``provenance``, i.e. ``experiment``, ``config_sha256`` and ``pool_sha256`` (content hashes
    of the token pool; None for a pool that was never written to disk)."""
    return {k: v for k, v in sess.stamp().items() if k != "provenance"}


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
    config or token pool), of another seed or of the wrong shapes is refused with
    ``RuntimeError``."""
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
    """Students and optimisers of the given arms (deterministic in seed, arm and calibration).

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


def _side_hinge(arm: _Arm, side: str, rates: torch.Tensor, bias: torch.Tensor, step: int, total: int
                ) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Firing-rate hinge of one side and the budget in force (``None`` for arms without one):
    ``losses.cap_hinge`` for arms with a per-neuron cap, ``losses.budget_hinge`` against
    ``losses.budget_at(step, ...)`` for budget arms, 0 for the linear control."""
    spec = arm.spec
    if spec.rate_cap is not None:
        return losses.cap_hinge(rates, bias, spec.rate_cap), None
    if spec.budget_from is not None:
        budget = losses.budget_at(step, total, arm.budget[side], arm.budget_start[side], spec.budget_ramp_frac)
        return losses.budget_hinge(rates, bias, budget), budget
    if spec.activation != "relu":
        return rates.new_zeros(()), None
    raise ValueError(f"arm {spec.name}: a ReLU arm needs rate_cap or budget_from")


def _batch_rate_stats(spec: ArmSpec, rates: torch.Tensor, budget: torch.Tensor | None,
                      dense_threshold: float) -> dict[str, float]:
    """Statistics of the batch firing rates ``[H, M]`` of one side for the training log.

    rate_mean / rate_max   over all neurons of the side
    n_over                 cap arms: number of neurons whose batch rate exceeds the per-neuron
                           cap.  Budget arms (``budget`` = the budget in force): the largest
                           budget excess of a head, max over heads of (mean batch rate of the
                           head's neurons - budget in force) -- a rate difference, negative
                           when every head is under its budget
    n_dead                 neurons with batch rate 0
    n_dense                neurons with batch rate >= ``dense_threshold``
    All NaN for the linear control (identity activation: "firing" is undefined)."""
    if spec.activation != "relu":
        return {"rate_mean": NAN, "rate_max": NAN, "n_over": NAN, "n_dead": NAN, "n_dense": NAN}
    if spec.rate_cap is not None:
        n_over = int((rates > spec.rate_cap).sum())
    elif spec.budget_from is not None and budget is not None:
        n_over = float((rates.mean(dim=1) - budget).max())
    else:
        raise ValueError(f"arm {spec.name}: rate statistics need a per-neuron cap or a budget in force")
    return {
        "rate_mean": float(rates.mean()),
        "rate_max": float(rates.max()),
        "n_over": n_over,
        "n_dead": int((rates == 0).sum()),
        "n_dense": int((rates >= dense_threshold).sum()),
    }


def _arm_step(arm: _Arm, adapter: AttentionAdapter, tcfg: TrainCfg, x: torch.Tensor, v: torch.Tensor,
              nat_logp: torch.Tensor, nat_out: torch.Tensor, step: int, total: int,
              dense_threshold: float, with_stats: bool) -> dict:
    """One optimiser step of one arm on the shared inputs; returns the log record.

    ``loss = w_pattern * loss_pattern + w_output * loss_output + coef * (hinge_q + hinge_k)``
    with ``loss_pattern`` = KL(native pattern || arm pattern) averaged over batch, heads and
    query positions, ``loss_output`` = ``losses.output_nmse`` of the attention block output,
    and the hinges of :func:`_side_hinge` on the batch firing rates.  ``grad_norm`` is the
    L2 norm of the gradient over all parameters of the arm BEFORE clipping.  The graph is
    local to this call."""
    spec, student = arm.spec, arm.student
    qo, ko = student(x)
    att = adapter.attend(x, qo.y, ko.y, v=v)
    loss_pattern = losses.pattern_kl(nat_logp, att["logp"]).mean()
    loss_output = losses.output_nmse(att["out"], nat_out)
    rates = {"q": losses.firing_rates(qo.fired), "k": losses.firing_rates(ko.fired)}
    hinge, budget = {}, {}
    for side in SIDES:
        hinge[side], budget[side] = _side_hinge(arm, side, rates[side], student.side(side).enc_b, step, total)
    loss = tcfg.w_pattern * loss_pattern + tcfg.w_output * loss_output + arm.coef * (hinge["q"] + hinge["k"])
    values = torch.stack([loss, loss_pattern, loss_output, hinge["q"], hinge["k"]]).detach().tolist()
    if not all(math.isfinite(val) for val in values):
        raise FloatingPointError(f"arm {spec.name}, step {step}: non-finite loss "
                                 f"(loss, pattern, output, hinge_q, hinge_k) = {values}")
    loss.backward()
    max_norm = tcfg.grad_clip if tcfg.grad_clip else math.inf
    grad_norm = float(torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm))
    if not math.isfinite(grad_norm):
        raise FloatingPointError(f"arm {spec.name}, step {step}: non-finite gradient norm {grad_norm}")
    factor = lr_factor(step, total, tcfg.warmup_frac, tcfg.decay_start_frac)
    set_lr(arm.opt, factor)
    arm.opt.step()
    if tcfg.retract:
        student.retract()
    arm.opt.zero_grad(set_to_none=True)
    record = {"step": step, "arm": spec.name, "lr_factor": factor, "loss": values[0], "loss_pattern": values[1],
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
    matmul_tf32      whether TF32 matrix products were allowed during the pass (CUDA only)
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
    tf32 = bool(dev.type == "cuda" and torch.backends.cuda.matmul.allow_tf32)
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
def _budget_sources(sess: Session) -> list[str]:
    """Arms named in some ``budget_from``, in config order."""
    wanted = {a.budget_from for a in sess.cfg.arms if a.budget_from is not None}
    return [a.name for a in sess.cfg.arms if a.name in wanted]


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


def _source_hashes(sess: Session, seed: int) -> dict[str, str]:
    """:func:`_weights_sha256` of every budget source arm; ``FileNotFoundError`` naming the
    sources whose weight file is missing."""
    paths = sess.paths
    sources = _budget_sources(sess)
    missing = [name for name in sources if not paths.weights(seed, name).exists()]
    if missing:
        raise FileNotFoundError(f"seed {seed}: phase 2 needs the trained weights of {missing} (train phase 1 first)")
    return {name: _weights_sha256(paths.weights(seed, name)) for name in sources}


def _read_checkpoint(path: Path, device: torch.device) -> dict:
    try:
        return torch_load(path, map_location=device)
    except Exception as err:
        raise RuntimeError(f"cannot read checkpoint {path} ({err}); delete it or rerun with force=True") from err


def _stale_phase2(sess: Session, seed: int, hashes: dict[str, str]) -> list[str]:
    """Phase-2 products of ``seed`` made against other budget-source weights than ``hashes``
    (:func:`_source_hashes`): ``budgets.json`` whose ``weights_sha256`` differs, meta files of
    budget arms whose ``budget.source_weights_sha256`` differs from the hash of their source
    (or is absent) and -- only while ``budgets.json`` is missing -- the phase-2 checkpoint
    whose ``budget_sources_sha256`` differs (a checkpoint of another config does not count: it
    is never continued).  While ``budgets.json`` exists the checkpoint needs no look: it was
    written against the budgets in that file, which are written only after every phase-2
    product was checked against the source weights or removed."""
    paths = sess.paths
    stale = []
    budgets_path = paths.budgets(seed)
    if budgets_path.exists() and read_json(budgets_path).get("weights_sha256") != hashes:
        stale.append("train/budgets.json")
    for spec in sess.cfg.arms_in_phase(2):
        meta_path = paths.arm_meta(seed, spec.name)
        if meta_path.exists():
            budget = read_json(meta_path).get("budget") or {}
            if budget.get("source_weights_sha256") != hashes[spec.budget_from]:
                stale.append(f"arms/{spec.name}/meta.json")
    ckpt_path = paths.train_ckpt(seed, 2)
    if not budgets_path.exists() and ckpt_path.exists():
        ckpt = _read_checkpoint(ckpt_path, torch.device("cpu"))
        if ckpt.get("config_sha256") == sess.sha and ckpt.get("budget_sources_sha256") != hashes:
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


def _measure_budgets(sess: Session, seed: int, hashes: dict[str, str]) -> dict:
    """Content of ``budgets.json``: the stamp, ``seed``, ``weights_sha256`` (= ``hashes``),
    ``n_tokens``, ``matmul_tf32`` (TF32 allowed during the measurement) and per source arm
    ``{side: {"rate_head": [H], "rate_mean": x}}`` measured on ``pool.stream_val``."""
    sources = _budget_sources(sess)
    folded = {}
    for name in sources:
        folded[name] = load_folded(str(sess.paths.weights(seed, name)), sess.device)[0]
        if folded[name].activation != "relu":
            raise ValueError(f"budget source {name} has no firing rates (activation {folded[name].activation})")
    measured = _stream_val_pass(sess, folded, fidelity=False)
    first = measured[sources[0]]
    data: dict[str, Any] = {**sess.stamp(), "seed": seed, "weights_sha256": hashes, "n_tokens": first["n_tokens"],
                            "matmul_tf32": first["matmul_tf32"]}
    for name in sources:
        data[name] = {side: {"rate_head": measured[name][f"rate_{side}"].mean(dim=1).tolist(),
                             "rate_mean": float(measured[name][f"rate_{side}"].mean())} for side in SIDES}
    return data


def _check_recorded_targets(sess: Session, seed: int, data: dict) -> list[str]:
    """``RuntimeError`` unless every budget arm with a meta file was trained against the
    budgets in ``data`` (recorded ``budget.<side>.target`` equal to the float32 ``rate_head``
    of its source within ``BUDGET_RECHECK_TOL``); returns the names of the arms checked."""
    checked = []
    for spec in sess.cfg.arms_in_phase(2):
        meta_path = sess.paths.arm_meta(seed, spec.name)
        if not meta_path.exists():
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


def _prepare_budgets(sess: Session, seed: int, force: bool
                     ) -> tuple[dict[str, dict[str, torch.Tensor]], dict[str, str]]:
    """Budgets of phase 2 and the weights they belong to: ``(budgets, hashes)`` with
    ``budgets`` source arm -> side -> float32 ``[H]`` on the session's device and ``hashes``
    source arm -> :func:`_weights_sha256` of its weight file.

    For every arm named in some ``budget_from`` the budget is the mean firing rate per head and
    side of its trained (folded) weights on all positions of ``pool.stream_val``:
    ``rate_head[h]`` = mean over the head's neurons of the fraction of tokens on which the
    neuron fires, ``rate_mean`` = mean over all neurons of the side (:func:`_measure_budgets`,
    stored in ``paths.budgets(seed)``).

    Needs a finished phase 1 (done marker) and the weight file of every source; otherwise
    ``FileNotFoundError`` before anything is touched.  Then:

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
            log(f"seed {seed}: {stale} were made against other phase-1 weights than those on disk; "
                f"removed the phase-2 products {removed}")
        elif removed:
            log(f"seed {seed}: phase 2 forced, removed its products {removed}")
    if force or stale or not path.exists():
        data = _measure_budgets(sess, seed, hashes)
        checked = [] if force or stale else _check_recorded_targets(sess, seed, data)
        if checked:
            log(f"seed {seed}: budgets.json was missing; measured again, it equals the budgets of the trained "
                f"arms {checked}")
        write_json(path, data)
    data = read_json(path)
    budgets = {name: {side: torch.tensor(data[name][side]["rate_head"], dtype=torch.float32, device=sess.device)
                      for side in SIDES} for name in _budget_sources(sess)}
    return budgets, hashes


# ---------------------------------------------------------------------------- checkpoints
def _save_checkpoint(sess: Session, seed: int, phase: int, next_step: int, arms: list[_Arm],
                     wall_seconds: float, ident: dict, links: dict[str, str] | None) -> None:
    """``{"step", "seed", "phase", "experiment", "config_sha256", "pool_sha256",
    "budget_sources_sha256", "wall_seconds", "arms": {name: {"model", "opt"}}}`` -- plain
    tensors, numbers, strings and None only (readable with ``weights_only``).
    ``budget_sources_sha256`` is the :func:`_source_hashes` phase 2 trains against (None in
    phase 1)."""
    state = {"step": next_step, "seed": seed, "phase": phase, **ident, "budget_sources_sha256": links,
             "wall_seconds": wall_seconds,
             "arms": {arm.spec.name: {"model": dict(arm.student.state_dict()), "opt": arm.opt.state_dict()}
                      for arm in arms}}
    atomic_torch_save(sess.paths.train_ckpt(seed, phase), state)


def _restore_checkpoint(sess: Session, seed: int, phase: int, arms: list[_Arm], total: int, ident: dict,
                        links: dict[str, str] | None) -> tuple[int, float]:
    """Load the checkpoint of this phase into the arms; returns ``(next_step, wall_seconds)``,
    ``(0, 0.0)`` if there is none or it belongs to another config.  ``RuntimeError`` for a
    checkpoint of the same config and other inputs (another token pool), or one that does not
    fit seed, phase, arms, step count or budget-source weights (``links``)."""
    path = sess.paths.train_ckpt(seed, phase)
    if not path.exists():
        return 0, 0.0
    ckpt = _read_checkpoint(path, sess.device)
    if ckpt.get("config_sha256") != ident["config_sha256"]:
        log(f"seed {seed} phase {phase}: checkpoint of another config ignored, starting at step 0")
        return 0, 0.0
    fields = _differing(ckpt, ident)
    if fields:
        raise RuntimeError(f"checkpoint {path} was written for other inputs ({', '.join(fields)} differ); "
                           "delete it or rerun with force=True")
    names = [arm.spec.name for arm in arms]
    step = ckpt.get("step")
    if (ckpt.get("seed") != seed or ckpt.get("phase") != phase or sorted(ckpt.get("arms", {})) != sorted(names)
            or not isinstance(step, int) or not 0 <= step <= total
            or ckpt.get("budget_sources_sha256") != links):
        raise RuntimeError(f"checkpoint {path} does not fit seed {seed}, phase {phase}, arms {names}, "
                           f"{total} steps, budget sources {links}; delete it or rerun with force=True")
    for arm in arms:
        entry = ckpt["arms"][arm.spec.name]
        arm.student.load_state_dict(entry["model"])
        arm.opt.load_state_dict(entry["opt"])
    return step, float(ckpt["wall_seconds"])


# ---------------------------------------------------------------------------- one phase
def _phase_outputs(sess: Session, seed: int, phase: int, specs: list[ArmSpec]) -> list[Path]:
    """Files a finished phase must have besides its done marker."""
    paths = sess.paths
    outputs = [p for s in specs for p in (paths.weights(seed, s.name), paths.arm_meta(seed, s.name))]
    return outputs + ([paths.budgets(seed)] if phase == 2 and specs else [])


def _phase_complete(sess: Session, seed: int, phase: int, specs: list[ArmSpec]) -> bool:
    """Done marker and every output of the phase exist.  (That they were made from this
    session's inputs and, in phase 2, against the phase-1 weights on disk is established
    before: :func:`_foreign_products`, :func:`_prepare_budgets`.)"""
    return sess.paths.train_done(seed, phase).exists() and all(p.exists() for p in _phase_outputs(sess, seed, phase, specs))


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


def _finalize_phase(sess: Session, seed: int, phase: int, arms: list[_Arm], steps: int,
                    wall_seconds: float, links: dict[str, str] | None) -> None:
    """Held-out numbers, folded weights, meta files and the done marker of a trained phase.

    A weight file that already holds exactly these tensors and metadata is left untouched.
    After phase 1, the phase-2 products made against other source weights than the ones just
    written are removed (:func:`_stale_phase2`)."""
    _, adapter, pool = _parts(sess)
    cfg, paths = sess.cfg, sess.paths
    tcfg = cfg.train
    for arm in arms:
        arm.student.eval()
    folded = {arm.spec.name: arm.student.fold() for arm in arms}
    held = _stream_val_pass(sess, folded, fidelity=True)
    last = {}
    for record in read_log(paths.train_log(seed, phase)):
        last[record["arm"]] = record
    stamp = sess.stamp()
    ident = {k: v for k, v in stamp.items() if k != "provenance"}
    tokens_seen = steps * tcfg.batch_seqs * pool.seq_len
    dense_threshold = cfg.eval.dense_primary
    kept = []
    for arm in arms:
        spec, name = arm.spec, arm.spec.name
        h = held[name]
        last_record = last.get(name)
        if last_record is None or last_record["step"] != steps - 1:
            log(f"seed {seed} phase {phase}: WARNING the training log has no record of the last step "
                f"({steps - 1}) for arm {name}; meta.last_log is null")
            last_record = None
        budget = None
        if spec.budget_from is not None:
            budget = {"source": spec.budget_from, "source_weights_sha256": links[spec.budget_from],
                      "ramp_frac": spec.budget_ramp_frac,
                      **{side: {"target": arm.budget[side].double().tolist(),
                                "start": arm.budget_start[side].double().tolist()} for side in SIDES}}
        heldout_rates = {side: _heldout_side(spec, h[f"rate_{side}"], arm.student.side(side).n_heads,
                                             arm.student.side(side).n_neurons, dense_threshold) for side in SIDES}
        constraint = _constraint(spec, heldout_rates, arm.budget)
        if constraint["met"] is False:
            log(f"seed {seed} phase {phase}: WARNING arm {name} does not keep its {constraint['kind']} on the "
                f"held-out stream: max rate / limit q {constraint['max_ratio']['q']:.3g}, "
                f"k {constraint['max_ratio']['k']:.3g} (tolerance {constraint['tolerance']})")
        meta = {
            **stamp, "seed": seed, "arm": name, "phase": phase, "arm_spec": dataclasses.asdict(spec),
            "steps": steps, "tokens_seen": tokens_seen, "n_parameters": arm.student.n_parameters(),
            "init": arm.init_diag, "optimizer": tcfg.optimizer,
            "lr": {group["name"]: group["initial_lr"] for group in arm.opt.param_groups},
            "sparsity": "cap" if spec.rate_cap is not None else ("budget" if spec.budget_from is not None else "none"),
            "cap_coef": arm.coef, "budget": budget,
            "prefix_autocast": tcfg.prefix_autocast if sess.device.type == "cuda" else "float32",
            "matmul_tf32": sess.device.type == "cuda", "heldout_matmul_tf32": h["matmul_tf32"],
            "heldout_n_tokens": h["n_tokens"],
            "heldout_pattern_kl": h["pattern_kl"], "heldout_output_nmse": h["output_nmse"],
            "heldout_loss": tcfg.w_pattern * h["pattern_kl"] + tcfg.w_output * h["output_nmse"],
            "heldout_rates": heldout_rates, "constraint": constraint,
            "dense_threshold": dense_threshold, "cap_tolerance": CAP_TOLERANCE,
            "last_log": last_record, "wall_seconds": wall_seconds,
        }
        metadata = {**_metadata_identity(ident), "arm": name, "seed": seed, "phase": phase, "steps": steps,
                    "tokens_seen": tokens_seen, "n_parameters": meta["n_parameters"]}
        if _holds(paths.weights(seed, name), folded[name], metadata):
            kept.append(name)
        else:
            save_folded(str(paths.weights(seed, name)), folded[name], metadata)
        write_json(paths.arm_meta(seed, name), meta)
    if kept:
        log(f"seed {seed} phase {phase}: weight files of {kept} already held these weights; left untouched")
    if phase == 1 and cfg.arms_in_phase(2):
        stale = _stale_phase2(sess, seed, _source_hashes(sess, seed))
        if stale:
            removed = _remove_phase2_products(sess, seed)
            log(f"seed {seed}: phase-1 weights changed ({stale} made against other weights), "
                f"removed the phase-2 products {removed}")
    write_json(paths.train_done(seed, phase), {
        **stamp, "seed": seed, "phase": phase, "arms": [arm.spec.name for arm in arms], "steps": steps,
        "tokens_seen": tokens_seen, "wall_seconds": wall_seconds})


def _train_phase(sess: Session, seed: int, phase: int, specs: list[ArmSpec], x_calib: torch.Tensor,
                 basis: Basis, budgets: dict[str, dict[str, torch.Tensor]] | None, links: dict[str, str] | None,
                 force: bool, stop_after: int | None) -> None:
    """Train (or finish training) all arms of one phase of one seed; see the module docstring.
    ``budgets`` and ``links`` are those of :func:`_prepare_budgets` (phase 2) or None."""
    model, adapter, pool = _parts(sess)
    cfg, paths = sess.cfg, sess.paths
    tcfg = cfg.train
    total = total_steps(sess)
    ident = _identity(sess)
    if force:
        paths.train_ckpt(seed, phase).unlink(missing_ok=True)
    was_finished = not force and paths.train_done(seed, phase).exists()

    arms = _build_arms(sess, seed, specs, x_calib, basis, budgets)
    start, wall_before = _restore_checkpoint(sess, seed, phase, arms, total, ident, links)
    if was_finished and start != total:
        missing = [str(p.relative_to(paths.seed_dir(seed))) for p in _phase_outputs(sess, seed, phase, specs)
                   if not p.exists()]
        raise RuntimeError(f"seed {seed} phase {phase} is finished (done marker) but {missing} are missing and "
                           f"there is no final checkpoint to finalise them from (checkpoint step {start} of {total}); "
                           "restore the missing files, or rerun with force=True to retrain every arm of the phase")
    paths.train_done(seed, phase).unlink(missing_ok=True)  # not finished until finalised again
    _truncate_log(paths.train_log(seed, phase), start)
    log(f"seed {seed} phase {phase}: {len(arms)} arms, steps {start}..{total} of {total}, "
        f"{tcfg.batch_seqs} x {pool.seq_len} tokens per step")

    order = pool.order(seed)
    B = tcfg.batch_seqs
    autocast = prefix_autocast_dtype(tcfg, sess.device)
    dense_threshold = cfg.eval.dense_primary
    t_loop = t_log = time.perf_counter()
    tokens_since_log = 0
    wall = wall_before
    with _tf32_matmul(sess.device):
        for step in range(start, total):
            ids = pool.train_batch(order[step * B:(step + 1) * B]).to(sess.device)
            x = adapter.capture_x(model, ids, autocast)
            v, nat_logp, nat_out = _native_targets(adapter, x)
            do_log = step % tcfg.log_every == 0 or step == total - 1
            records = [_arm_step(arm, adapter, tcfg, x, v, nat_logp, nat_out, step, total, dense_threshold, do_log)
                       for arm in arms]
            tokens_since_log += ids.numel()
            next_step = step + 1
            if do_log:
                _sync(sess.device)
                now = time.perf_counter()
                for record in records:
                    record["tokens_per_s"] = tokens_since_log / max(now - t_log, 1e-9)
                _append_log(paths.train_log(seed, phase), records)
                t_log, tokens_since_log = now, 0
            if next_step % tcfg.ckpt_every == 0 or next_step == total:
                wall = wall_before + time.perf_counter() - t_loop
                _save_checkpoint(sess, seed, phase, next_step, arms, wall, ident, links)
                loss_values = [record["loss"] for record in records]
                log(f"seed {seed} phase {phase}: step {next_step}/{total}, lr x{records[0]['lr_factor']:.3f}, "
                    f"loss min/median/max {min(loss_values):.4g}/{statistics.median(loss_values):.4g}/"
                    f"{max(loss_values):.4g} over {len(arms)} arms, "
                    f"{next_step * B * pool.seq_len / max(wall, 1e-9):.0f} tokens/s")
            if stop_after is not None and next_step == stop_after:
                raise TrainingInterrupted(f"seed {seed} phase {phase}: stopped after step {next_step}")
    _finalize_phase(sess, seed, phase, arms, total, wall, links)


# ---------------------------------------------------------------------------- entry points
def run_training(sess: Session, seeds=None, phases=(1, 2), force: bool = False, *,
                 _stop_after: int | None = None) -> dict:
    """Train the arms of the given phases for the given seeds (default: all seeds of the
    config).  A finished phase is skipped unless ``force``; an unfinished one continues from
    its checkpoint.  ``force`` retrains from step 0 (the ICA basis of the seed is kept).

    Before any work the config and the pool are checked (:func:`_check_inputs`) and every
    existing training product of the requested seeds must have been made from this session's
    inputs (:func:`_foreign_products`; products of phases retrained with ``force`` are
    exempt), else ``RuntimeError`` naming them.  Everything runs without TF32 except the
    training steps (:func:`_measurement_precision`).

    Returns ``{"seeds", "phases", "trained", "skipped"}``; the entries of the last two are
    ``"seed<k>/phase<p>"``.  A phase without arms is recorded as done and listed as skipped.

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
    ident = _identity(sess)
    exempt = set(phases) if force else set()
    foreign = {seed: _foreign_products(sess, seed, ident, exempt) for seed in seeds}
    foreign = {seed: found for seed, found in foreign.items() if found}
    if foreign:
        listed = "; ".join(f"seed{seed}/: {', '.join(found)}" for seed, found in foreign.items())
        raise RuntimeError(f"{sess.paths.root} holds training products made from other inputs (experiment, config "
                           f"or token pool) than this session's: {listed}. Move them away, or retrain the phases "
                           "they belong to with force=True")
    trained, skipped = [], []
    with _measurement_precision():
        for seed in seeds:
            shared = None
            for phase in phases:
                tag = f"seed{seed}/phase{phase}"
                specs = cfg.arms_in_phase(phase)
                if not specs:
                    write_json(sess.paths.train_done(seed, phase), {
                        **sess.stamp(), "seed": seed, "phase": phase, "arms": [], "steps": 0, "tokens_seen": 0,
                        "wall_seconds": 0.0, "note": "no arms in this phase"})
                    skipped.append(tag)
                    continue
                budgets, links = _prepare_budgets(sess, seed, force) if phase == 2 else (None, None)
                if not force and _phase_complete(sess, seed, phase, specs):
                    skipped.append(tag)
                    continue
                if shared is None:
                    seed_everything(seed)
                    x_calib = calibration_inputs(sess, seed)
                    shared = (x_calib, load_or_fit_basis(sess, seed, x_calib))
                _train_phase(sess, seed, phase, specs, shared[0], shared[1], budgets, links, force, _stop_after)
                trained.append(tag)
    return {"seeds": seeds, "phases": phases, "trained": trained, "skipped": skipped}


def benchmark(sess: Session, steps: int = 20) -> dict:
    """Throughput of training on this machine; writes (only) ``sess.paths.bench_json``.

    Builds the phase-1 students of the first seed of the config and runs
    ``BENCH_WARMUP_STEPS`` untimed plus ``steps`` timed training steps (real batches in the
    seed's data order, wrapping around a small pool; nothing is saved).  Reported, as means
    over the timed steps:

    seconds_per_step_prefix   batch loading, frozen prefix and native targets (shared by arms)
    seconds_per_step_arm      forward, backward and optimiser step, per arm
    seconds_per_step          prefix + all phase-1 arms
    hours_phase1_per_seed     ``steps_full * seconds_per_step / 3600``
    hours_phase2_per_seed     ``steps_full * (prefix + n_phase2_arms * mean arm seconds) / 3600``
                              (phase-2 arms are assumed to cost the mean phase-1 arm; 0 without
                              phase-2 arms)
    with ``steps_full = total_steps(sess)``.  Calibration, ICA, checkpoints and the held-out
    pass at the end of a phase are not included.  ``peak_memory_bytes`` is the CUDA peak
    allocation during the steps (NaN on other devices).  The config and pool are checked as by
    :func:`run_training`.  Precision as in training: the set-up (calibration inputs, ICA basis,
    students) without TF32 (:func:`_measurement_precision`), the steps with the autocast prefix
    and, on CUDA, TF32 matrix products (:func:`_tf32_matmul`)."""
    if steps < 1:
        raise ValueError(f"benchmark needs steps >= 1, got {steps}")
    _check_inputs(sess)
    model, adapter, pool = _parts(sess)
    cfg, dev = sess.cfg, sess.device
    tcfg = cfg.train
    seed = cfg.seeds[0]
    specs = cfg.arms_in_phase(1)
    if not specs:
        raise ValueError("the config has no phase-1 arms to benchmark")
    total = total_steps(sess)
    order = pool.order(seed)
    B = tcfg.batch_seqs
    n_batches = pool.n_train // B
    autocast = prefix_autocast_dtype(tcfg, dev)
    t_prefix = 0.0
    with _measurement_precision():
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
    n_phase2 = len(cfg.arms_in_phase(2))
    tokens_per_step = B * pool.seq_len
    result = {
        **sess.stamp(), "seed": seed,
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
