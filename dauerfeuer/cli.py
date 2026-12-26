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
``evaluate --baselines-only`` computes (or checks) the native baselines and nothing else.
``--seeds`` names a subset of the config's seeds, ``--arms`` a subset of its arms (comma-separated,
spaces around an entry ignored, each once; anything else, also an empty list, stops every command
with a message before any work); without ``--arms`` every stage takes its own arms.  Options are
written in full (no abbreviations).  ``report --seeds`` (and the report step of ``run-all
--seeds``) reports on that subset when it is a proper subset: the staged option of
docs/praeregistrierung.md, section 13 (seeds 0 to 2 first); naming every seed of the config is
the full report.
With ``--gpus`` the seeds run in processes of their own, each pinned to one GPU of ``--gpus``
(``CUDA_VISIBLE_DEVICES``, on ``cuda``; ``--device`` does not apply), at most one process per GPU
at a time; a single seed runs the same way, as a fan-out of one on the first GPU of ``--gpus``.
The calling process itself uses no GPU: the native baselines of the experiment are computed (or
checked) once, by a process on the first GPU of ``--gpus``, before ``evaluate``, ``paircheck``,
``run-seeds`` and ``run-all`` fan out, and the comparison of ``run-all`` runs on that GPU after
the seeds.  With ``--force`` that baselines process alone recomputes the baselines: the processes
of the seeds of ``evaluate``, ``run-seeds`` and ``run-all`` then only check them (they are marked
``--baselines-from-fan-out``), so that the baselines have one writer and every seed's evaluation
reads the same strong links.  When a command
names pairs of seed and arm (``--seeds``, ``--arms``) that the config does not plan, the stage
leaves them out and says so ("nicht geplant und übersprungen: Seed s, Arm a"); a command that
names neither works on what the config plans and says nothing.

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
from typing import IO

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
    common.add_argument("--device", default=None,
                        help="cuda, cuda:1, cpu (default: cuda if available); does not apply with --gpus (the "
                             "processes started over --gpus run on cuda)")
    common.add_argument("--seeds", default=None, help="comma-separated subset of the config's seeds, each once")
    common.add_argument("--arms", default=None,
                        help="comma-separated subset of the config's arms, each once (stages after training); "
                             "without it every stage takes its own arms")
    common.add_argument("--force", action="store_true", help="recompute existing results of this stage")
    common.add_argument("--revision", default=None,
                        help="override the model revision (e.g. step10000); the experiment name gets the "
                             "revision as suffix so that checkpoints do not share a run directory")
    common.add_argument("--gpus", default=None,
                        help="comma-separated GPU ids: run each seed in a process of its own pinned to one of these "
                             "GPUs, at most one process per GPU at a time; a single seed on the first of them "
                             "(train, evaluate, decompose, paircheck, run-seeds, run-all)")
    # set by fan_out on the process of one seed when the command named no --seeds: that seed was not
    # named by the user (log_summary then names no pair as not planned, as the command would without
    # the fan-out)
    common.add_argument("--seed-from-fan-out", action="store_true", help=argparse.SUPPRESS)
    # set by fan_out on the processes of the seeds of a forced evaluate or run-seeds (also those of run-all) once
    # the baselines process of the fan-out has recomputed the baselines: such a process does not force them
    # again (evaluate.run_evaluation(force_baselines=False)) but checks and uses the stored ones, so that the
    # baselines process is their only writer
    marked = argparse.ArgumentParser(add_help=False)
    marked.add_argument("--baselines-from-fan-out", action="store_true", help=argparse.SUPPRESS)

    # Options are matched by their full names only (allow_abbrev=False): fan_out removes --gpus, --seeds and
    # --device from the options it passes to the process of a seed by these names, and an abbreviated --gpus
    # (e.g. --gpu) that reached such a process would make it fan out again, without end.
    p = argparse.ArgumentParser(prog="dauerfeuer", description=__doc__, allow_abbrev=False,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare-data", parents=[common], allow_abbrev=False, help="build the token pool")
    c = sub.add_parser("characterize", parents=[common], allow_abbrev=False,
                       help="native head characterisation and layer choice")
    c.add_argument("--revisions", default=None,
                   help="comma-separated model revisions for the checkpoint proxy (e.g. step1000,step10000)")
    b = sub.add_parser("bench", parents=[common], allow_abbrev=False,
                       help="training throughput and extrapolated GPU hours")
    b.add_argument("--steps", type=int, default=20)
    sub.add_parser("pilot", parents=[common], allow_abbrev=False,
                   help="preregistered pilot: choose learning-rate factor and hinge coefficient")
    accept = argparse.ArgumentParser(add_help=False)
    accept.add_argument("--accept-pilot-blockers", action="store_true",
                        help="train although the gate of the pilot's choice has blockers (rules 5 and 6 of the "
                             "pilot; recorded in every meta.json)")
    accept.add_argument("--accept-calibration", action="store_true",
                        help="train the main grid (design.calibration) although its calibration has not passed "
                             "(missing, pending or failed; recorded in every meta.json)")
    t = sub.add_parser("train", parents=[common, accept], allow_abbrev=False, help="train the arms")
    t.add_argument("--phases", default="1,2", help="1 = arms without budget, 2 = budget arms")
    e = sub.add_parser("evaluate", parents=[common, marked], allow_abbrev=False,
                       help="baselines and per-arm evaluation")
    e.add_argument("--baselines-only", action="store_true",
                   help="only the native baselines of the experiment (no --seeds, --arms or --gpus); what a fan-out "
                        "over --gpus computes first, in one process")
    parents = {"run-seeds": [common, accept, marked], "run-all": [common, accept]}
    for name, text in (("decompose", "dense-block decomposition and neighbour control"),
                       ("paircheck", "pair-or-co-activation control"),
                       ("compare", "subspace comparison across arms and seeds"),
                       ("report", "tables, figures, verdict (CPU, result files only)"),
                       ("run-seeds", "train -> evaluate -> decompose -> paircheck"),
                       ("run-all", "the whole chain"),
                       ("status", "list which outputs exist")):
        sub.add_parser(name, parents=parents.get(name, [common]), allow_abbrev=False, help=text)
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
    for, in one process; such an option counts as given also with an empty value); else
    ``SystemExit`` saying what to run instead."""
    given = [f"--{name}" for name in ("seeds", "arms", "gpus") if getattr(args, name, None) is not None]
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
    """The seeds a command works on: all seeds of the config without ``--seeds``, else the
    seeds ``--seeds`` names, in the order given.  ``SystemExit`` with a message for an empty
    list, an entry that is not an integer, a seed given twice and a seed the config does not
    plan."""
    if args.seeds is None:
        return list(cfg.seeds)
    entries = [t.strip() for t in args.seeds.split(",")]
    if not any(entries):
        raise SystemExit(f"--seeds {args.seeds!r} names no seed: name at least one seed of the config "
                         f"({list(cfg.seeds)}), or leave --seeds out for all of them")
    bad = [t for t in entries if not re.fullmatch(r"[+-]?\d+", t)]
    if bad:
        raise SystemExit(f"--seeds {args.seeds!r}: the entries {bad} are not integers (give the seeds of the config, "
                         f"{list(cfg.seeds)}, separated by commas)")
    seeds = [int(t) for t in entries]
    twice = sorted({s for s in seeds if seeds.count(s) > 1})
    if twice:
        raise SystemExit(f"--seeds {args.seeds!r}: the seeds {twice} are given more than once")
    unknown = [s for s in seeds if s not in cfg.seeds]
    if unknown:
        raise SystemExit(f"seeds {unknown} are not in the config (config seeds: {cfg.seeds})")
    return seeds


def _arms(cfg: ExperimentCfg, args: argparse.Namespace) -> list[str] | None:
    """The arms a command names: None without ``--arms`` (every stage then takes its own arms),
    else the arms ``--arms`` names, each stripped of surrounding spaces, in the order given.
    ``SystemExit`` with a message for an empty list (also ``""`` and ``" , "``), an empty entry
    (``"A1,,A2"``, ``"A1,"``), an arm the config does not have and an arm given twice -- checked
    as strictly as ``--seeds`` (:func:`_seeds`).  Whether the config plans an arm for a seed is
    the stage's business (its ``not_planned``)."""
    if args.arms is None:
        return None
    names = [arm.name for arm in cfg.arms]
    entries = [t.strip() for t in args.arms.split(",")]
    if not any(entries):
        raise SystemExit(f"--arms {args.arms!r} names no arm: name at least one arm of the config ({names}), "
                         "or leave --arms out (every stage then takes its own arms)")
    if not all(entries):
        raise SystemExit(f"--arms {args.arms!r} has an empty entry: give arms of the config ({names}), separated "
                         "by commas")
    unknown = [a for a in dict.fromkeys(entries) if a not in names]
    if unknown:
        raise SystemExit(f"--arms {args.arms!r}: the arms {unknown} are not in the config (config arms: {names})")
    twice = [a for a in dict.fromkeys(entries) if entries.count(a) > 1]
    if twice:
        raise SystemExit(f"--arms {args.arms!r}: the arms {twice} are given more than once")
    return entries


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
    """One model-backed stage on an open session.  The stage gets the seeds ``--seeds`` names (in
    the order given) and the arms ``--arms`` names (:func:`_arms`); for an option the command does
    not give it gets None and takes its own default (every seed of the config, the stage's arms),
    so that it lists no pair as not planned that nobody asked for (its ``not_planned``).

    ``evaluate`` forces the baselines together with the arms (``--force``), except in a process
    marked ``--baselines-from-fan-out``: there the baselines process of the fan-out has just
    recomputed them, and ``evaluate.run_evaluation`` gets ``force_baselines=False`` (the stored
    baselines are checked against the session and used, never written again by this process)."""
    seeds, arms = (None if args.seeds is None else _seeds(cfg, args)), _arms(cfg, args)
    if stage == "train":
        from .train import run_training

        return run_training(sess, seeds=seeds, phases=tuple(_ints(getattr(args, "phases", "1,2")) or (1, 2)),
                            force=args.force, accept_blockers=getattr(args, "accept_pilot_blockers", False),
                            accept_calibration=getattr(args, "accept_calibration", False))
    if stage == "evaluate":
        from .evaluate import run_evaluation

        keep_baselines = getattr(args, "baselines_from_fan_out", False)
        if keep_baselines and args.force:
            log("--force recomputes the arms; the baselines were recomputed by the baselines process of the fan-out "
                "and are only checked here (--baselines-from-fan-out)")
        return run_evaluation(sess, seeds=seeds, arms=arms, force=args.force,
                              force_baselines=False if keep_baselines else None)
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


def stage_baselines(cfg: ExperimentCfg, args: argparse.Namespace) -> dict:
    """``evaluate --baselines-only``: ``evaluate.run_baselines`` of the experiment (``--force``
    recomputes them) and nothing else; ``SystemExit`` before any work if ``--seeds``, ``--arms``
    or ``--gpus`` is given, also with an empty value (the baselines belong to the experiment, not
    to a seed or an arm), or ``--baselines-from-fan-out`` (it marks the processes of the seeds
    that a fan-out starts after this process).  Returns the path of ``baselines.json`` and its
    ``npz_sha256`` and ``links_sha256``."""
    from .evaluate import run_baselines

    given = [f"--{name}" for name in ("seeds", "arms", "gpus") if getattr(args, name, None) is not None]
    if given:
        raise SystemExit(f"evaluate --baselines-only: {', '.join(given)} do not apply: the native baselines belong to "
                         "the experiment, not to a seed or an arm, and are computed in one process")
    if getattr(args, "baselines_from_fan_out", False):
        raise SystemExit("evaluate --baselines-only: --baselines-from-fan-out does not apply: it marks the processes "
                         "of the seeds that a fan-out over --gpus starts after its baselines process")
    sess = _session(cfg, args)
    stored = run_baselines(sess, force=args.force)
    return {"baselines": str(sess.paths.baselines_json), "npz_sha256": stored["npz_sha256"],
            "links_sha256": stored["links_sha256"]}


def stage_report(cfg: ExperimentCfg, args: argparse.Namespace) -> dict:
    """``report.run_report`` of the experiment.  With ``--seeds`` naming a proper subset of the
    config's seeds: on that subset (``seeds=``, in the order of the config; the staged option of
    docs/praeregistrierung.md, section 13, reported apart from the full report).  Without
    ``--seeds``, and with ``--seeds`` naming every seed of the config (in any order): the full
    report, called as before (no ``seeds`` argument)."""
    from .report import run_report

    given = set(_seeds(cfg, args))
    if given == set(cfg.seeds):
        return run_report(cfg, args.out, force=args.force)
    return run_report(cfg, args.out, force=args.force, seeds=[s for s in cfg.seeds if s in given])


def _pairs_named(args: argparse.Namespace) -> bool:
    """Whether the command names the pairs of seed and arm it asks for: ``--arms``, or ``--seeds``
    as the user gave it.  The seed :func:`fan_out` gives the process of one seed of a command that
    named no ``--seeds`` (marked ``--seed-from-fan-out``) is not named."""
    user_seeds = args.seeds is not None and not getattr(args, "seed_from_fan_out", False)
    return args.arms is not None or user_seeds


def log_summary(summary: dict, named: bool) -> None:
    """Log a stage's summary.  If the command named the pairs it asks for (``named``,
    :func:`_pairs_named`), also the pairs of seed and arm the stage left out because the config
    does not plan them (its ``not_planned`` list of ``[seed, arm]``), as the German line
    "nicht geplant und übersprungen: Seed s, Arm a; ..." in the summary's order.  A command that
    names no pair asks for none the config does not plan: an unplanned pair is then skipped
    silently (W2_CONTRACT 1.1), also in the process of one seed of a fan-out."""
    log(str(summary))
    left_out = summary.get("not_planned") if isinstance(summary, dict) else None
    if named and left_out:
        log("nicht geplant und übersprungen: " + "; ".join(f"Seed {seed}, Arm {arm}" for seed, arm in left_out))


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
def _start_pinned(command_args: list[str], gpu: str, logfile: Path) -> tuple[subprocess.Popen, IO[str]]:
    """Start ``python -m dauerfeuer.cli <command_args> --device cuda`` in a process that sees only
    GPU ``gpu`` (``CUDA_VISIBLE_DEVICES``, set in place of this process's own value), its output
    appended to ``logfile``.  Returns the process and the open log file."""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    handle = open(logfile, "a", encoding="utf-8")
    cmd = [sys.executable, "-m", "dauerfeuer.cli", *command_args, "--device", "cuda"]
    return subprocess.Popen(cmd, env=env, stdout=handle, stderr=subprocess.STDOUT), handle


def _log_dir(cfg: ExperimentCfg, args: argparse.Namespace) -> Path:
    """``<run dir>/logs`` of the experiment, created if missing: where the processes started over
    ``--gpus`` write their output."""
    log_dir = RunPaths.make(args.out, cfg.name).root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir


def _experiment_options(args: argparse.Namespace) -> list[str]:
    """``--config`` and ``--out`` and, where given, ``--data-root`` and ``--revision``, with the
    values given: what another process needs to work on the same experiment (name and model
    revision), token pool and output root."""
    options = ["--config", args.config, "--out", args.out]
    for option, value in (("--data-root", args.data_root), ("--revision", args.revision)):
        if value:
            options += [option, value]
    return options


def run_pinned(label: str, command_args: list[str], cfg: ExperimentCfg, args: argparse.Namespace) -> None:
    """Run ``command_args`` (a command of this CLI with its options) in one process on the first
    GPU of ``--gpus``, pinned as :func:`fan_out` pins the process of a seed, and wait for it; its
    output goes to ``<run dir>/logs/<label>.log``.  ``SystemExit`` with the last lines of that log
    if the process fails."""
    gpu = _strs(args.gpus)[0]
    logfile = _log_dir(cfg, args) / f"{label}.log"
    proc, handle = _start_pinned(command_args, gpu, logfile)
    log(f"{label} -> GPU {gpu} (log: {logfile})")
    code = proc.poll()
    while code is None:
        time.sleep(5)
        code = proc.poll()
    handle.close()
    if code != 0:
        tail = logfile.read_text(encoding="utf-8", errors="replace").splitlines()[-15:]
        raise SystemExit(f"{label} FAILED with exit code {code}; last lines of {logfile}:\n" + "\n".join(tail))
    log(f"{label} finished")


def fan_out(command: str, cfg: ExperimentCfg, args: argparse.Namespace, argv: list[str],
            baselines_forced: bool = False) -> None:
    """Run ``command`` once per seed, each in its own process pinned to one GPU of ``--gpus``
    (:func:`_start_pinned`), at most one process per GPU at a time; a single seed is a fan-out of
    one, on the first GPU of ``--gpus``.

    The process of a seed gets the options of this command (``argv`` after the command name, every
    token as given, empty values included) without ``--gpus``, ``--seeds``, ``--device`` (each with
    its value) and the markers ``--seed-from-fan-out`` and ``--baselines-from-fan-out``, then the
    markers that apply, then ``--seeds <seed>``: ``--seed-from-fan-out`` if this command named no
    ``--seeds`` (the seed was not named by the user: :func:`_pairs_named`), and
    ``--baselines-from-fan-out`` if ``baselines_forced``.  Seeds are independent (own basis, own
    checkpoints, own result files).  The native baselines are
    computed before the fan-out (:func:`baselines_before_fan_out`, called by :func:`main`), so that
    the processes find them.  ``baselines_forced`` says that that baselines process has just
    recomputed them (``--force`` of ``evaluate``, ``run-seeds`` and ``run-all``): the processes of
    the seeds then check them without forcing them again (:func:`run_stage`), and the baselines
    have one writer.  The layer-input statistics may be computed by several processes; they are
    written atomically and are a deterministic function of the model and the token pool."""
    gpus = _strs(args.gpus) or []
    seeds = _seeds(cfg, args)
    log_dir = _log_dir(cfg, args)
    # The tokens after the command name, empty ones included: argparse has accepted argv (full option names
    # only, no bare "--", no token outside an option), so an empty token is the value of the option before
    # it ("--device ''", "--revision ''") and stays with it.  Dropped, the skip below would take the next
    # token as the value of --gpus, --seeds or --device and drop it ("--device '' --force": the processes of
    # the seeds lost --force), and the line of a seed would not parse after any other option ("--revision ''").
    base = list(argv[1:])
    cleaned, skip = [], False
    for a in base:  # drop --gpus / --seeds / --device and the markers (set per child)
        if skip:
            skip = False
            continue
        if a in ("--gpus", "--seeds", "--device"):
            skip = True
            continue
        if a.startswith(("--gpus=", "--seeds=", "--device=")) or a in ("--seed-from-fan-out",
                                                                        "--baselines-from-fan-out"):
            continue
        cleaned.append(a)
    marker = ([] if args.seeds is not None else ["--seed-from-fan-out"]) + (
        ["--baselines-from-fan-out"] if baselines_forced else [])
    pending, running, failed = list(seeds), {}, []
    free = list(gpus)
    while pending or running:
        while pending and free:
            seed, gpu = pending.pop(0), free.pop(0)
            logfile = log_dir / f"{command}_seed{seed}.log"
            proc, handle = _start_pinned([command, *cleaned, *marker, "--seeds", str(seed)], gpu, logfile)
            running[seed] = (proc, gpu, handle, logfile)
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


def baselines_before_fan_out(cfg: ExperimentCfg, args: argparse.Namespace, force: bool) -> None:
    """The native baselines of the experiment, recomputed (``force``) or checked once before the
    seeds fan out over GPUs: ``evaluate --baselines-only`` (:func:`stage_baselines`, ``--force``
    with ``force``) in one process on the first GPU of ``--gpus`` (:func:`run_pinned`).  One
    process writes the baselines, the processes of the seeds find them complete (after a forced
    recomputation they are marked ``--baselines-from-fan-out`` and do not force them again:
    :func:`fan_out`), and this process uses no GPU."""
    run_pinned("baselines", ["evaluate", *_experiment_options(args), *(["--force"] if force else []),
                             "--baselines-only"], cfg, args)


def compare_after_fan_out(cfg: ExperimentCfg, args: argparse.Namespace) -> None:
    """The comparison step of ``run-all`` after its seeds ran on several GPUs: ``compare`` of this
    experiment (with ``--force`` and ``--seeds`` as given) in one process on the first GPU of
    ``--gpus`` (:func:`run_pinned`), so that this process uses no GPU."""
    seeds = [] if args.seeds is None else ["--seeds", args.seeds]
    run_pinned("compare", ["compare", *_experiment_options(args), *(["--force"] if args.force else []), *seeds],
               cfg, args)


# --------------------------------------------------------------------------- entry point
def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    cfg = resolve_config(args)
    cmd = args.command
    if cmd == "pilot":
        check_pilot_command(cfg, args)  # before --seeds and --arms are read: the pilot takes neither
    # a --seeds or --arms that names no valid subset stops every command before any work
    _seeds(cfg, args)
    _arms(cfg, args)
    # --gpus: every seed in a process of its own, also a single seed (a fan-out of one on the first GPU)
    over_gpus = (bool(_strs(args.gpus)) and cmd in (*SEED_STAGES, "run-seeds", "run-all")
                 and not getattr(args, "baselines_only", False))
    if over_gpus and args.device is not None:
        log(f"--device {args.device} does not apply with --gpus: every process started over --gpus runs on cuda, "
            "pinned to one GPU of --gpus")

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

        choice = run_pilot(cfg, args.out, device=args.device, force=args.force)
        gate = choice["gate"]
        log(f"pilot choice written: {RunPaths.make(args.out, cfg.name).pilot_choice_json} | gate "
            + ("clear" if gate["clear"] else "NOT clear: " + "; ".join(gate["blockers"])))
    elif cmd == "evaluate" and args.baselines_only:
        log(str(stage_baselines(cfg, args)))
    elif cmd in SEED_STAGES:
        if cmd == "train":
            check_pilot_choice(cfg, args)
            check_calibration(cfg, args)
        if over_gpus:
            # the pair check only reads the baselines, never forces them; a forced evaluate forces them in the
            # baselines process alone, its processes of the seeds only check them
            forced = args.force and cmd == "evaluate"
            if cmd in ("evaluate", "paircheck"):
                baselines_before_fan_out(cfg, args, force=forced)
            fan_out(cmd, cfg, args, argv, baselines_forced=forced)
        else:
            log_summary(run_stage(cmd, _session(cfg, args), cfg, args), _pairs_named(args))
    elif cmd == "compare":
        log_summary(run_stage("compare", _session(cfg, args), cfg, args), _pairs_named(args))
    elif cmd in ("run-seeds", "run-all"):
        check_pilot_choice(cfg, args)  # before any work, also before the token pool is built
        check_calibration(cfg, args)
        if cmd == "run-all":
            # never skipped because a pool exists: prepare-data reuses a pool of this config without reading
            # the source, refuses a pool of another fingerprint (other data settings or an older pool
            # format) and rebuilds with --force
            log(str(stage_prepare_data(cfg, args)))
        if over_gpus:
            baselines_before_fan_out(cfg, args, force=args.force)
            fan_out("run-seeds", cfg, args, [cmd, *argv[1:]], baselines_forced=args.force)
            if cmd == "run-all":
                log("--- compare")
                compare_after_fan_out(cfg, args)
        else:
            sess = _session(cfg, args)
            for stage in (*SEED_STAGES, "compare") if cmd == "run-all" else SEED_STAGES:
                log(f"--- {stage}")
                log_summary(run_stage(stage, sess, cfg, args), _pairs_named(args))
        if cmd == "run-all":
            log("--- report")
            log(str(stage_report(cfg, args)))
    else:  # pragma: no cover - argparse rejects unknown commands
        raise SystemExit(f"unknown command {cmd}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
