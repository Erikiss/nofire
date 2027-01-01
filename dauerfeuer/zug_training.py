"""Training and throughput of the two budget-only exploratory grids.

The control has its own checkpoint so that evaluation can stop the run before
the other arms. Each subsequent group shares one frozen prefix per step.
The existing trainer supplies the initialisation, unmodified zero-strength
update, checkpoint format, budget measurement and final held-out evaluation.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import math
from pathlib import Path
from time import perf_counter

import torch

from . import losses, optim, precision, train
from .paths import RunPaths
from .session import Session
from .utils import log, read_json, seed_everything, write_json
from .zug_training_inputs import STRENGTHS, config, open_run, prepare_data

CONTROLS = {"pythia410m_punkt": "A2", "pythia410m_zug": "L0"}
PULL_FORMAT = train.TRAINER_FORMAT + "+dense-variance-1"


@dataclass(frozen=True)
class _GroupPaths(RunPaths):
    """Keep a single basis, budget and weights layout, with separate logs and checkpoints."""

    group: str

    def train_dir(self, seed):
        return super().train_dir(seed) / self.group

    def budgets(self, seed):
        return super().train_dir(seed) / "budgets.json"


def variance(y: torch.Tensor) -> torch.Tensor:
    """Mean squared distance to each head's token mean (before RoPE)."""
    return (y - y.mean((0, 1), keepdim=True)).square().sum(-1).mean((0, 1))


def dense_pull(side, z, rates, native_variance, threshold):
    """One Q or K side. The effective decoder includes the learned head gain."""
    selected = rates.detach() >= threshold
    decoder = side.dec * selected[..., None]
    y = torch.einsum("bthm,hmd->bthd", z, decoder) * side.gain[:, None]
    return (variance(y) / native_variance.detach()).sum()


def _pull_step(arm, adapter, tcfg, x, targets, den, step, total, threshold, stats):
    """Positive lambda only. Add both penalties before clipping and AdamW."""
    v, nat_logp, nat_out = targets
    student, spec = arm.student, arm.spec
    q, k = student(x)
    att = adapter.attend(x, q.y, k.y, v=v)
    pattern = losses.pattern_kl(nat_logp, att["logp"]).mean()
    output = losses.output_nmse(att["out"], nat_out)
    rate, hinge, budget, pull = {}, {}, {}, {}
    for s, out in (("q", q), ("k", k)):
        side = student.side(s)
        rate[s] = losses.firing_rates(out.fired)
        carrier = train._carrier(side, out.pre, tcfg.hinge_carrier)
        hinge[s], budget[s] = train._side_hinge(arm, s, rate[s], carrier, step, total, tcfg.cap_margin)
        pull[s] = dense_pull(side, out.z, rate[s], den[s], threshold)
    strength = STRENGTHS[spec.name]
    loss = (tcfg.w_pattern * pattern + tcfg.w_output * output
            + arm.coef * (hinge["q"] + hinge["k"]) + strength * (pull["q"] + pull["k"]))
    terms = dict(loss=loss, loss_pattern=pattern, loss_output=output, hinge_q=hinge["q"], hinge_k=hinge["k"],
                 pull_q=pull["q"], pull_k=pull["k"])
    values = torch.stack(list(terms.values())).detach().tolist()
    if not all(map(math.isfinite, values)):
        raise FloatingPointError(f"Non-finite loss in {spec.name}, step {step}")
    loss.backward()
    norm = float(torch.nn.utils.clip_grad_norm_(student.parameters(), tcfg.grad_clip or math.inf,
                                              error_if_nonfinite=True))
    factor = optim.lr_factor(step, total, tcfg.warmup_frac, tcfg.decay_start_frac)
    optim.set_lr(arm.opt, factor)
    arm.opt.step()
    if tcfg.retract:
        student.retract()
    arm.opt.zero_grad(set_to_none=True)
    record = dict(zip(terms, values), step=step, arm=spec.name, lr_schedule=factor, lr_scale=spec.lr_scale,
                  coef=arm.coef, grad_norm=norm, pull_lambda=strength)
    if stats:
        for s in train.SIDES:
            record[s] = train._batch_rate_stats(spec, rate[s], budget[s], threshold)
    return record


def _batch(sess, arms, order, step, total, stats):
    tcfg, ad = sess.cfg.train, sess.adapter
    size = tcfg.batch_seqs
    ids = sess.pool.train_batch(order[step * size:(step + 1) * size]).to(sess.device)
    x = ad.capture_x(sess.model, ids, train.prefix_autocast_dtype(tcfg, sess.device))
    targets = train._native_targets(ad, x)
    threshold = sess.cfg.eval.dense_primary
    den = None
    records = []
    for arm in arms:
        if STRENGTHS.get(arm.spec.name, 0.) == 0.:
            records.append(train._arm_step(arm, ad, tcfg, x, *targets, step, total, threshold, stats))
            continue
        if den is None:
            with torch.no_grad():
                den = {"q": variance(ad.native_q(x)), "k": variance(ad.native_k(x))}
                if not all((d > 0).all() and d.isfinite().all() for d in den.values()):
                    raise ValueError(f"Degenerate native variance at step {step}")
        records.append(_pull_step(arm, ad, tcfg, x, targets, den, step, total, threshold, stats))
    return records


def _identity(sess):
    specs, settings = train.resolve_settings(sess, sess.cfg.arms)
    ident = train._run_identity(sess, settings)
    if sess.cfg.name == "pythia410m_zug":
        # A standard run-all has no pull and must never pass as a completed sweep.
        ident["trainer_format"] = PULL_FORMAT
    return specs, settings, ident


def _groups(sess):
    control = CONTROLS[sess.cfg.name]
    return [control], [spec.name for spec in sess.cfg.arms if spec.name != control]


def _train_group(sess, seed, names):
    train._check_inputs(sess)
    if not names or seed not in sess.cfg.seeds or any(not sess.cfg.planned(seed, n) for n in names):
        raise ValueError(f"Unplanned group {names} for seed {seed}")
    paths = _GroupPaths(sess.paths.out_root, sess.cfg.name, "-".join(names))
    sess = replace(sess, paths=paths)
    resolved, settings, ident = _identity(sess)
    specs = [a for a in resolved if a.name in names]
    foreign = train._foreign_products(sess, seed, ident, set())
    stale = train._stale_phase2(sess, seed, train._source_hashes(sess, seed))
    if foreign or stale:
        raise RuntimeError(f"Changed inputs in seed {seed}: {foreign + stale}")
    train._mark_empty_phase(sess, seed, 1, ident)
    budgets, links = train._prepare_budgets(sess, seed, False, ident)
    if train._unrunnable(specs, links):
        raise RuntimeError(f"Missing budget source in seed {seed}")
    if train._phase_complete(sess, seed, 2, specs):
        done = read_json(paths.train_done(seed, 2))
        if done["arms"] != names or train._marked_not_run(done):
            raise RuntimeError(f"Unexpected phase result: {paths.train_done(seed, 2)}")
        return
    seed_everything(seed)
    x = train.calibration_inputs(sess, seed)
    basis = train.load_or_fit_basis(sess, seed, x)
    if all(STRENGTHS.get(s.name, 0.) == 0. for s in specs):
        failed = train._train_phase(sess, seed, 2, specs, {}, (x, basis), budgets, links, False, None,
                                    ident, settings, [], {})
        if failed:
            raise FloatingPointError(f"Training failed: {failed}")
        return

    tcfg, total = sess.cfg.train, train.total_steps(sess)
    arms = train._build_arms(sess, seed, specs, x, basis, budgets)
    del x
    steps, previous, failed = train._restore_checkpoint(sess, seed, 2, arms, total, ident, links)
    if failed or len(set(steps.values())) != 1:
        raise RuntimeError(f"Inconsistent sweep checkpoint: {paths.train_ckpt(seed, 2)}")
    start = min(steps.values())
    train._truncate_log(paths.train_log(seed, 2), steps)
    order = sess.pool.order(seed)
    t0 = perf_counter()
    with train._tf32_matmul(sess.device):
        for step in range(start, total):
            stats = step % tcfg.log_every == 0 or step + 1 == total
            records = _batch(sess, arms, order, step, total, stats)
            if stats:
                train._append_log(paths.train_log(seed, 2), records)
            if (step + 1) % tcfg.ckpt_every == 0 or step + 1 == total:
                elapsed = previous + perf_counter() - t0
                train._save_checkpoint(sess, seed, 2, dict.fromkeys(names, step + 1), arms, elapsed, ident, links, {})
                log(f"{sess.cfg.name} seed {seed}: {step + 1}/{total} steps, {elapsed:.1f} s")
    train._finalize_phase(sess, seed, 2, specs, arms, total, previous + perf_counter() - t0,
                          links, ident, settings, [], {}, {}, {})


def train_arm(sess: Session, seed: int, arm_name: str):
    """Train the control before measuring it and deciding whether to continue."""
    if arm_name != CONTROLS[sess.cfg.name]:
        raise ValueError("Only the known-answer control is trained in isolation")
    with precision.ieee_float32():
        _train_group(sess, seed, [arm_name])


def train_seed(sess: Session, seed: int):
    """Train the other arms after the separate known-answer check."""
    control, others = _groups(sess)
    if not sess.paths.weights(seed, control[0]).exists():
        raise RuntimeError(f"Train and evaluate {control[0]} first")
    with precision.ieee_float32():
        _train_group(sess, seed, others)


def bench(sess: Session, steps: int = 20) -> dict:
    """Time both complete groups, including one frozen prefix per group."""
    if steps < 1:
        raise ValueError("bench requires at least one timed step")
    train._check_inputs(sess)
    cfg, dev = sess.cfg, sess.device
    seed = cfg.seeds[0]
    total = train.total_steps(sess)
    order = sess.pool.order(seed)
    specs, _, ident = _identity(sess)
    warmup = train.BENCH_WARMUP_STEPS
    timings = []
    with precision.ieee_float32():
        hashes = train._source_hashes(sess, seed)
        measured = train._measure_budgets(sess, seed, hashes, ident)
        budgets = {name: {s: torch.tensor(measured[name][s]["rate_head"], device=dev, dtype=torch.float32)
                          for s in train.SIDES} for name in hashes}
        seed_everything(seed)
        x = train.calibration_inputs(sess, seed)
        basis = train.load_or_fit_basis(sess, seed, x, save=False)
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        for names in _groups(sess):
            arms = train._build_arms(sess, seed, [s for s in specs if s.name in names], x, basis, budgets)
            with train._tf32_matmul(dev):
                for i in range(warmup + steps):
                    if i == warmup:
                        train._sync(dev)
                        start = perf_counter()
                    _batch(sess, arms, order, i % total, total, False)
                train._sync(dev)
                timings.append(dict(arms=names, seconds_per_step=(perf_counter() - start) / steps))
            del arms
    per_step = sum(t["seconds_per_step"] for t in timings)
    hours = per_step * total / 3600
    result = dict(**sess.stamp(), seed=seed, groups=timings, steps_timed=steps, steps_warmup=warmup,
                  device=torch.cuda.get_device_name(dev) if dev.type == "cuda" else str(dev),
                  steps_full=total, seconds_per_step=per_step, hours_per_seed=hours, hours_total=hours * len(cfg.seeds),
                  peak_memory_bytes=torch.cuda.max_memory_allocated(dev) if dev.type == "cuda" else None)
    write_json(sess.paths.bench_json, result)
    log(f"{cfg.name}, {result['device']}: {hours:.4f} h/seed, {result['hours_total']:.4f} h total")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare-data", "bench"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--grid-root", type=Path)
    parser.add_argument("--part", choices=("punkt", "zug"), default="punkt")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=20)
    args = parser.parse_args(argv)
    if args.command == "prepare-data":
        if args.grid_root is None:
            parser.error("prepare-data requires --grid-root")
        prepare_data(args.out, args.grid_root)
        return
    bench(open_run(args.out, args.part, args.device), args.steps)


if __name__ == "__main__":
    main()
