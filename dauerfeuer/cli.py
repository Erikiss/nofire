"""Command line: one resumable command per stage.

    dauerfeuer run-all --config configs/smoke_pythia70m.yaml --out /path/to/output

Every stage writes its results under ``<out>/runs/<experiment name>/`` and skips what is
already there, so an interrupted command is simply started again.  ``--force`` recomputes.
The stages, in pipeline order:

    prepare-data   tokenise the dataset into the token pool (CPU)
    characterize   native attention heads, layer choice (and the checkpoint proxy)
    bench          measure training throughput and extrapolate GPU hours
    pilot          the preregistered pilot: learning-rate factor and hinge coefficient
                   (writes pilot_choice.json, which training of a config with a pilot needs)
    train          train all arms (phase 1, then the budget arms of phase 2)
    evaluate       native baselines + fidelity, firing rates and credit of every arm
    decompose      replace the dense block of the budget arms step by step
    paircheck      pair-or-co-activation control
    compare        subspaces across arms and seeds
    report         tables, figures and the verdict from the result files (no model, no GPU)

``run-seeds`` chains train -> evaluate -> decompose -> paircheck for the given seeds;
``run-all`` is prepare-data -> run-seeds -> compare -> report; ``status`` lists what exists.

A config with a ``pilot`` section trains only with the pilot's choice: ``train``, ``run-seeds``
and ``run-all`` stop before any work while it is missing or incomplete (they never start the
pilot), and while its gate has blockers unless ``--accept-pilot-blockers`` is given.  A
calibration run (``design.reference``) whose pilot chose no cap setting does not start at all:
the calibration has failed.  The main grid (``design.calibration``) stops the same way until
the report of its calibration says it passed, unless ``--accept-calibration`` is given.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from .config import ExperimentCfg, load_config
from .paths import DATA_ROOT_ENV, RunPaths
from .utils import log, read_json

SEED_STAGES = ("train", "evaluate", "decompose", "paircheck")


# --------------------------------------------------------------------------- arguments
def _ints(text: str | None) -> list[int] | None:
    return None if text in (None, "") else [int(t) for t in text.split(",") if t.strip() != ""]


def _strs(text: str | None) -> list[str] | None:
    return None if text in (None, "") else [t.strip() for t in text.split(",") if t.strip()]


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", required=True, help="experiment YAML (see configs/)")
    common.add_argument("--out", required=True, help="output root (results, checkpoints; e.g. a Drive folder)")
    common.add_argument("--data-root", default=None,
                        help="where token pools live (default: <out>/data); e.g. a local disk on Colab")
    common.add_argument("--device", default=None, help="cuda, cuda:1, cpu (default: cuda if available)")
    common.add_argument("--seeds", default=None, help="comma-separated subset of the config's seeds")
    common.add_argument("--arms", default=None, help="comma-separated subset of arms (stages after training)")
    common.add_argument("--force", action="store_true", help="recompute existing results of this stage")
    common.add_argument("--revision", default=None,
                        help="override the model revision (e.g. step10000); the experiment name gets the "
                             "revision as suffix so that checkpoints do not share a run directory")
    common.add_argument("--gpus", default=None,
                        help="comma-separated GPU ids: run the seeds in parallel, one process per GPU "
                             "(train, evaluate, decompose, paircheck, run-seeds, run-all)")

    p = argparse.ArgumentParser(prog="dauerfeuer", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare-data", parents=[common], help="build the token pool")
    c = sub.add_parser("characterize", parents=[common], help="native head characterisation and layer choice")
    c.add_argument("--revisions", default=None,
                   help="comma-separated model revisions for the checkpoint proxy (e.g. step1000,step10000)")
    b = sub.add_parser("bench", parents=[common], help="training throughput and extrapolated GPU hours")
    b.add_argument("--steps", type=int, default=20)
    sub.add_parser("pilot", parents=[common],
                   help="preregistered pilot: choose learning-rate factor and hinge coefficient")
    accept = argparse.ArgumentParser(add_help=False)
    accept.add_argument("--accept-pilot-blockers", action="store_true",
                        help="train although the gate of the pilot's choice has blockers (rules 5 and 6 of the "
                             "pilot; recorded in every meta.json)")
    accept.add_argument("--accept-calibration", action="store_true",
                        help="train the main grid (design.calibration) although its calibration has not passed "
                             "(missing, pending or failed; recorded in every meta.json)")
    t = sub.add_parser("train", parents=[common, accept], help="train the arms")
    t.add_argument("--phases", default="1,2", help="1 = arms without budget, 2 = budget arms")
    for name, text in (("evaluate", "baselines and per-arm evaluation"),
                       ("decompose", "dense-block decomposition and neighbour control"),
                       ("paircheck", "pair-or-co-activation control"),
                       ("compare", "subspace comparison across arms and seeds"),
                       ("report", "tables, figures, verdict (CPU, result files only)"),
                       ("run-seeds", "train -> evaluate -> decompose -> paircheck"),
                       ("run-all", "the whole chain"),
                       ("status", "list which outputs exist")):
        sub.add_parser(name, parents=[common, accept] if name in ("run-seeds", "run-all") else [common], help=text)
    return p


def resolve_config(args: argparse.Namespace) -> ExperimentCfg:
    cfg = load_config(args.config)
    if args.revision:
        cfg.model.revision = args.revision
        suffix = re.sub(r"[^A-Za-z0-9]+", "", args.revision)
        cfg.name = re.sub(r"_step\d+$", "", cfg.name) + "_" + suffix
        cfg.validate()
    if args.data_root:
        os.environ[DATA_ROOT_ENV] = str(Path(args.data_root).expanduser())
    return cfg


def _pilot_command(cfg: ExperimentCfg, args: argparse.Namespace) -> str:
    """The command that runs the pilot whose choice ``cfg`` trains with."""
    config = args.config if cfg.pilot.source is None else f"<config of {cfg.pilot.source}>"
    data_root = f" --data-root {args.data_root}" if args.data_root else ""
    return f"dauerfeuer pilot --config {config} --out {args.out}{data_root}"


def check_pilot_choice(cfg: ExperimentCfg, args: argparse.Namespace) -> None:
    """For a config with a pilot: stop (``SystemExit``, reading the file system only) unless the
    pilot's choice exists, is complete, and its gate is clear or ``--accept-pilot-blockers`` is
    given; for a calibration run (``design.reference``) also unless the choice has a cap setting,
    flag or not (``train._refuse_failed_calibration``).  Training checks the choice in full (its inputs against the session:
    ``train.resolve_settings``); this check lets ``train``, ``run-seeds`` and ``run-all`` fail
    before any work instead of after building the token pool or loading the model."""
    if cfg.pilot is None:
        return
    experiment = cfg.pilot.source or cfg.name
    path = RunPaths.make(args.out, experiment).pilot_choice_json
    if not path.exists():
        raise SystemExit(f"{cfg.name}: no pilot choice ({path} is missing). Learning-rate factor and hinge "
                         f"coefficient are chosen by the pilot of {experiment}: run `{_pilot_command(cfg, args)}` "
                         "first and review its result")
    choice = read_json(path)
    pending = (choice.get("gate") or {}).get("pending")
    if choice.get("complete") is not True or pending != []:
        raise SystemExit(f"{cfg.name}: the pilot choice {path} is not complete (pending: {pending}); "
                         f"run `{_pilot_command(cfg, args)}`")
    if cfg.design.reference and choice.get("cap") is None:
        raise SystemExit(f"{cfg.name}: the pilot choice {path} has no cap setting (the cap holds at no setting): the "
                         "calibration has failed (docs/praeregistrierung.md, section \"Pilot und Kalibrierung\"), there "
                         "is no calibration run, also not with --accept-pilot-blockers; `dauerfeuer report --config "
                         f"{args.config} --out {args.out}` records the failed calibration")
    gate = choice["gate"]
    if not gate.get("clear") and not getattr(args, "accept_pilot_blockers", False):
        raise SystemExit(f"{cfg.name}: the gate of the pilot choice {path} has blockers {gate.get('blockers')}: the "
                         "main grid does not start without a decision on them; to start it anyway add "
                         "--accept-pilot-blockers")


def check_pilot_command(cfg: ExperimentCfg, args: argparse.Namespace) -> None:
    """``dauerfeuer pilot`` runs only on a config with a pilot of its own and without the options
    that select seeds, arms or GPUs (the pilot trains its own seed and the arms its rules ask
    for, in one process); else ``SystemExit`` saying what to run instead."""
    given = [f"--{name}" for name in ("seeds", "arms", "gpus") if getattr(args, name, None) not in (None, "")]
    if given:
        raise SystemExit(f"pilot: {', '.join(given)} do not apply: the pilot trains seed "
                         f"{cfg.pilot.seed if cfg.pilot else '(none)'} on the arms its rules choose, in one process")
    if cfg.pilot is None:
        raise SystemExit(f"{cfg.name} has no pilot section: its arms carry their own learning-rate factor and hinge "
                         "coefficient, there is no pilot to run")
    if cfg.pilot.source is not None:
        raise SystemExit(f"{cfg.name} has no pilot of its own: its settings come from the pilot of "
                         f"{cfg.pilot.source}; run that one: `{_pilot_command(cfg, args)}`")


def check_calibration(cfg: ExperimentCfg, args: argparse.Namespace) -> None:
    """For the main grid (``design.calibration``): stop (``SystemExit``, reading the file system
    only) unless the calibration passed (``train.calibration_blockers``: its
    ``report/calibration.json`` exists, is that experiment's and says ``passed``) or
    ``--accept-calibration`` is given (docs/praeregistrierung.md, section "Pilot und
    Kalibrierung": the main grid does not start without a decision on a failed calibration).
    Training checks the same again (``train.run_training``)."""
    from .train import calibration_blockers

    blockers = calibration_blockers(cfg, args.out)
    if blockers and not getattr(args, "accept_calibration", False):
        raise SystemExit(f"{cfg.name}: the calibration ({cfg.design.calibration}) has not passed: {blockers} The main "
                         "grid does not start without a decision on that; to start it anyway add "
                         "--accept-calibration")


def _seeds(cfg: ExperimentCfg, args: argparse.Namespace) -> list[int]:
    seeds = _ints(args.seeds)
    if seeds is None:
        return list(cfg.seeds)
    unknown = [s for s in seeds if s not in cfg.seeds]
    if unknown:
        raise SystemExit(f"seeds {unknown} are not in the config (config seeds: {cfg.seeds})")
    return seeds


# --------------------------------------------------------------------------- stages
def _session(cfg: ExperimentCfg, args: argparse.Namespace, **kw):
    from .session import open_session

    sess = open_session(cfg, args.out, device=args.device, **kw)
    log(f"experiment {cfg.name} | config {sess.sha[:12]} | device {sess.device} | run dir {sess.paths.root}")
    return sess


def stage_prepare_data(cfg: ExperimentCfg, args: argparse.Namespace) -> dict:
    from .data import run_prepare_data

    return run_prepare_data(cfg, args.out, force=args.force)


def run_stage(stage: str, sess, cfg: ExperimentCfg, args: argparse.Namespace) -> dict:
    """One model-backed stage on an open session."""
    seeds, arms = _seeds(cfg, args), _strs(args.arms)
    if stage == "train":
        from .train import run_training

        return run_training(sess, seeds=seeds, phases=tuple(_ints(getattr(args, "phases", "1,2")) or (1, 2)),
                            force=args.force, accept_blockers=getattr(args, "accept_pilot_blockers", False),
                            accept_calibration=getattr(args, "accept_calibration", False))
    if stage == "evaluate":
        from .evaluate import run_evaluation

        return run_evaluation(sess, seeds=seeds, arms=arms, force=args.force)
    if stage == "decompose":
        from .decompose import run_decomposition

        return run_decomposition(sess, seeds=seeds, arms=arms, force=args.force)
    if stage == "paircheck":
        from .paircheck import run_paircheck

        return run_paircheck(sess, seeds=seeds, arms=arms, force=args.force)
    if stage == "compare":
        from .subspace import run_comparison

        return run_comparison(sess, seeds=seeds, force=args.force)
    raise ValueError(stage)


def stage_report(cfg: ExperimentCfg, args: argparse.Namespace) -> dict:
    from .report import run_report

    return run_report(cfg, args.out, force=args.force)


def _pool_state(cfg: ExperimentCfg, pool_dir: Path) -> str:
    """"ok", "missing" or "other fingerprint" (``data.check_pool``, reads the manifest only)."""
    from .data import check_pool

    try:
        check_pool(cfg, pool_dir)
    except FileNotFoundError:
        return "missing"
    except RuntimeError:
        return "other fingerprint"
    return "ok"


def _pilot_state(cfg: ExperimentCfg, args: argparse.Namespace) -> dict | None:
    """The pilot's choice as far as status shows it: None for a config without a pilot."""
    if cfg.pilot is None:
        return None
    path = RunPaths.make(args.out, cfg.pilot.source or cfg.name).pilot_choice_json
    if not path.exists():
        return {"file": str(path), "exists": False}
    choice = read_json(path)
    settings = {family: None if choice.get(family) is None else
                {k: choice[family].get(k) for k in ("lr_factor", "coef") if k in choice[family]}
                for family in ("cap", "budget", "linear")}
    gate = choice.get("gate") or {}
    return {"file": str(path), "exists": True, "complete": choice.get("complete") is True, "settings": settings,
            "clear": gate.get("clear"), "blockers": gate.get("blockers") or [], "pending": gate.get("pending") or []}


def stage_status(cfg: ExperimentCfg, args: argparse.Namespace) -> dict:
    """Which outputs exist (reads the file system only): the token pool (and whether it fits the
    config: ``data.check_pool``), the pilot's choice for a config with a pilot, and per seed the
    training state and the result files of the arms planned for that seed."""
    paths = RunPaths.make(args.out, cfg.name)
    from .session import data_tag

    mark = lambda ok: "x" if ok else "."  # noqa: E731
    pool_dir = paths.data_root / data_tag(cfg)
    pool = _pool_state(cfg, pool_dir)
    pilot = _pilot_state(cfg, args)
    lines = [f"run dir: {paths.root}",
             f"token pool {pool_dir}: {pool}",
             f"baselines: {mark(paths.baselines_json.exists())}   "
             f"characterisation: {mark((paths.characterize_dir / 'heads.json').exists())}   "
             f"comparison: {mark(paths.compare_json.exists())}   report: {mark(paths.report_dir.exists())}"]
    if pilot is not None:
        if not pilot["exists"]:
            lines.append(f"pilot choice {pilot['file']}: missing (run `{_pilot_command(cfg, args)}`)")
        else:
            chosen = ", ".join(f"{family} " + ("-" if v is None else " ".join(f"{k} {x:g}" for k, x in v.items()))
                               for family, v in pilot["settings"].items())
            gate = "clear" if pilot["clear"] else "; ".join(pilot["blockers"] + pilot["pending"])
            lines.append(f"pilot choice {pilot['file']}: {chosen} | gate: {gate}")
    planned = {arm.name: cfg.arm_seeds(arm.name) for arm in cfg.arms}
    lines.append("planned seeds: " + ", ".join(f"{name} {seeds}" for name, seeds in planned.items()))
    summary: dict = {"pool": pool, "pilot": pilot, "planned": planned, "seeds": {}}
    for seed in cfg.seeds:
        done = {ph: paths.train_done(seed, ph).exists() for ph in (1, 2)}
        lines.append(f"seed {seed}: training phase 1 {mark(done[1])} phase 2 {mark(done[2])}")
        rows = {}
        for arm in cfg.arms:
            if not cfg.planned(seed, arm.name):
                lines.append(f"    {arm.name:<10} not planned for this seed")
                continue
            row = {"weights": paths.weights(seed, arm.name).exists(), "eval": paths.eval_json(seed, arm.name).exists(),
                   "decompose": paths.decompose_json(seed, arm.name).exists(),
                   "paircheck": paths.paircheck_json(seed, arm.name).exists()}
            rows[arm.name] = row
            lines.append(f"    {arm.name:<10} weights {mark(row['weights'])}  eval {mark(row['eval'])}  "
                         f"decompose {mark(row['decompose'])}  paircheck {mark(row['paircheck'])}")
        summary["seeds"][seed] = {"train_done": done, "arms": rows}
    print("\n".join(lines), flush=True)
    return summary


# --------------------------------------------------------------------------- seeds on several GPUs
def fan_out(command: str, cfg: ExperimentCfg, args: argparse.Namespace, argv: list[str]) -> None:
    """Run ``command`` once per seed, each in its own process pinned to one GPU.

    Seeds are independent (own basis, own checkpoints, own result files); experiment-level
    files that two processes may both compute (baselines, layer-input statistics) are written
    atomically and are deterministic functions of the model and the token pool."""
    gpus = _strs(args.gpus) or []
    seeds = _seeds(cfg, args)
    log_dir = RunPaths.make(args.out, cfg.name).root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    base = [a for a in argv[1:] if a]  # arguments after the command name
    cleaned, skip = [], False
    for a in base:  # drop --gpus / --seeds / --device (set per child)
        if skip:
            skip = False
            continue
        if a in ("--gpus", "--seeds", "--device"):
            skip = True
            continue
        if a.startswith(("--gpus=", "--seeds=", "--device=")):
            continue
        cleaned.append(a)
    pending, running, failed = list(seeds), {}, []
    free = list(gpus)
    while pending or running:
        while pending and free:
            seed, gpu = pending.pop(0), free.pop(0)
            logfile = log_dir / f"{command}_seed{seed}.log"
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
            cmd = [sys.executable, "-m", "dauerfeuer.cli", command, *cleaned, "--seeds", str(seed), "--device", "cuda"]
            handle = open(logfile, "a", encoding="utf-8")
            running[seed] = (subprocess.Popen(cmd, env=env, stdout=handle, stderr=subprocess.STDOUT), gpu, handle, logfile)
            log(f"seed {seed} -> GPU {gpu} (log: {logfile})")
        time.sleep(5)
        for seed in list(running):
            proc, gpu, handle, logfile = running[seed]
            code = proc.poll()
            if code is None:
                continue
            handle.close()
            del running[seed]
            free.append(gpu)
            if code != 0:
                failed.append(seed)
                tail = logfile.read_text(encoding="utf-8", errors="replace").splitlines()[-15:]
                log(f"seed {seed} FAILED with exit code {code}; last lines of {logfile}:\n" + "\n".join(tail))
            else:
                log(f"seed {seed} finished")
    if failed:
        raise SystemExit(f"{command}: seeds {failed} failed (see {log_dir})")


# --------------------------------------------------------------------------- entry point
def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    cfg = resolve_config(args)
    cmd = args.command
    many_gpus = bool(_strs(args.gpus)) and len(_seeds(cfg, args)) > 1

    if cmd == "prepare-data":
        log(str(stage_prepare_data(cfg, args)))
    elif cmd == "status":
        stage_status(cfg, args)
    elif cmd == "report":
        log(str(stage_report(cfg, args)))
    elif cmd == "characterize":
        revisions = _strs(args.revisions)
        if revisions:
            from .characterize import run_checkpoint_proxy

            log(str(run_checkpoint_proxy(cfg, args.out, revisions, device=args.device, force=args.force)))
        else:
            from .characterize import run_characterization

            log(str(run_characterization(_session(cfg, args), force=args.force)))
    elif cmd == "bench":
        from .train import benchmark

        log(str(benchmark(_session(cfg, args), steps=args.steps)))
    elif cmd == "pilot":
        from .pilot import run_pilot

        check_pilot_command(cfg, args)
        choice = run_pilot(cfg, args.out, device=args.device, force=args.force)
        gate = choice["gate"]
        log(f"pilot choice written: {RunPaths.make(args.out, cfg.name).pilot_choice_json} | gate "
            + ("clear" if gate["clear"] else "NOT clear: " + "; ".join(gate["blockers"])))
    elif cmd in SEED_STAGES:
        if cmd == "train":
            check_pilot_choice(cfg, args)
            check_calibration(cfg, args)
        if many_gpus:
            fan_out(cmd, cfg, args, argv)
        else:
            log(str(run_stage(cmd, _session(cfg, args), cfg, args)))
    elif cmd == "compare":
        log(str(run_stage("compare", _session(cfg, args), cfg, args)))
    elif cmd in ("run-seeds", "run-all"):
        check_pilot_choice(cfg, args)  # before any work, also before the token pool is built
        check_calibration(cfg, args)
        if cmd == "run-all":
            # never skipped because a pool exists: prepare-data reuses a pool of this config without reading
            # the source, refuses a pool of another fingerprint (other data settings or an older pool
            # format) and rebuilds with --force
            log(str(stage_prepare_data(cfg, args)))
        if many_gpus:
            fan_out("run-seeds", cfg, args, [cmd, *argv[1:]])
            sess = _session(cfg, args) if cmd == "run-all" else None
        else:
            sess = _session(cfg, args)
            for stage in SEED_STAGES:
                log(f"--- {stage}")
                log(str(run_stage(stage, sess, cfg, args)))
        if cmd == "run-all":
            log("--- compare")
            log(str(run_stage("compare", sess, cfg, args)))
            log("--- report")
            log(str(stage_report(cfg, args)))
    else:  # pragma: no cover - argparse rejects unknown commands
        raise SystemExit(f"unknown command {cmd}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
