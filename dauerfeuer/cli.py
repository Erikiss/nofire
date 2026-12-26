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
``run-all`` is prepare-data -> run-seeds -> compare -> report (compare only on the whole
experiment, below); ``status`` lists what exists.
``evaluate --baselines-only`` computes (or checks) the native baselines and nothing else.
``--seeds`` names a subset of the config's seeds, ``--arms`` a subset of its arms (comma-separated,
spaces around an entry ignored, each once; anything else, also an empty list, stops every command
with a message before any work); without ``--arms`` every stage takes its own arms.  Options are
written in full (no abbreviations).  ``report --seeds`` (and the report step of ``run-all
--seeds``) reports on that subset when it is a proper subset: a Zwischenstand einer Teilmenge der
Seeds (kein Befund); naming every seed of the config is the full report.
With ``--gpus`` (comma-separated GPU ids, each once: indices 0, 1, ... or UUIDs ``GPU-...`` /
``MIG-...``, not both; an empty list or entry, or another form, stops every command with a
message before any work, like ``--seeds``) the seeds run in processes of their own, each
pinned to one GPU of ``--gpus`` (``CUDA_VISIBLE_DEVICES``, on ``cuda``; ``--device`` does not
apply), at most one process per GPU at a time; a single seed runs the same way, as a fan-out of
one on the first GPU of ``--gpus``.  The calling process itself uses no GPU: the native baselines
of the experiment are computed (or checked) once, by a process on the first GPU of ``--gpus``,
before ``evaluate``, ``paircheck``, ``run-seeds`` and ``run-all`` fan out, and the comparison of
``run-all`` (on the whole experiment) runs on that GPU after the seeds.  With ``--force`` or
``--force-baselines`` the processes of the seeds of ``evaluate``, ``run-seeds`` and ``run-all``
are marked ``--baselines-from-fan-out``: the baselines process alone recomputes the baselines
where the command forces them (below), the processes of the seeds only check them, so that the
baselines have one writer and every seed's evaluation reads the same strong links, and they do
not repeat the line of the calling process on what a forced subset leaves unforced.
The token pool, the native baselines and the subspace comparison belong to the whole experiment
(W3c L.1, L.2): ``--force`` forces them only on the whole experiment, every seed and every arm of
the config (``--seeds`` and ``--arms`` left out or naming all of them).  A command that names a
proper subset of the seeds or of the arms checks or reuses them exactly as without ``--force``,
and one line in the log names them, says why -- a recomputation need not be bitwise the same
on other hardware and would change what the seeds and arms not named were computed from (for the
baselines: set aside their link-dependent numbers) -- and what forces them: the token pool of
``prepare-data`` (also the first step of ``run-all``; ``prepare-data --force`` without
``--seeds`` and ``--arms`` rebuilds it) and the baselines of ``evaluate``, ``run-seeds`` and
``run-all`` (``--force-baselines`` forces them anyway).  Training takes no ``--arms``: the arms of
a phase train together, so ``train``, ``run-seeds`` and ``run-all`` with ``--force`` and a proper
subset of the arms would retrain the arms not named too, whose results would then no longer
belong to their weights; they stop before any work, naming the commands that recompute only the
stages after training of the arms named.  ``compare`` (one file over every pair of seeds of the
design's arms) with a proper subset of the seeds or of the arms stops before any work, saying
what to run instead; ``run-all`` with one runs its seed stages on the subset, not ``compare`` (a
line in the log says to run it without ``--seeds`` and ``--arms`` once every seed has run), and
then its report as ``report --seeds`` does.  ``characterize`` (the native heads and the choice of
the layer: products of the whole experiment) takes neither ``--seeds`` nor ``--arms``, nor does
``pilot``: given either, whatever its value, they stop before any work.  When a command names
pairs of seed and arm (``--seeds``, ``--arms``) that the config does not plan, the stage leaves
them out and says so ("nicht geplant und übersprungen: Seed s, Arm a"); a command that names
neither works on what the config plans and says nothing.  An arm that did not run (its training
diverged, or it is a budget arm whose budget source did not run: docs/praeregistrierung.md,
section 12) is skipped by every later stage, which says so ("nicht gelaufen und übersprungen:
Seed s, Arm a") and goes on.

A config with a ``pilot`` section trains only with the pilot's choice: ``train``, ``run-seeds``
and ``run-all`` stop before any work while it is missing or incomplete (they never start the
pilot), and while its gate has blockers unless ``--accept-pilot-blockers`` is given.  A
calibration run (``design.reference``) whose pilot found no setting at which the cap holds trains
Arm 1 with the nearest setting (docs/praeregistrierung.md, section 10, "Kalibrierung"); one whose
pilot delivered no cap setting at all, neither a chosen nor a nearest one, does not start: the
calibration has failed.  The main grid (``design.calibration``) stops the same way until the
report of its calibration says it passed, unless ``--accept-calibration`` is given.
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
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
    common.add_argument("--force", action="store_true",
                        help="recompute existing results of this stage; the token pool, the native baselines and the "
                             "subspace comparison only on the whole experiment (--seeds and --arms left out or naming "
                             "all of the config's seeds and arms); train, run-seeds and run-all take it only with "
                             "--arms left out or naming every arm (the arms of a phase train together)")
    common.add_argument("--revision", default=None,
                        help="override the model revision (e.g. step10000); the experiment name gets the "
                             "revision as suffix so that checkpoints do not share a run directory")
    common.add_argument("--gpus", default=None,
                        help="comma-separated GPU ids, each once (indices 0, 1, ... or UUIDs GPU-... / MIG-..., not "
                             "both): run each seed in a process of its own pinned to one of these GPUs, at most one "
                             "process per GPU at a time; a single seed on the first of them (train, evaluate, "
                             "decompose, paircheck, run-seeds, run-all)")
    # set by fan_out on the process of one seed when the command named no --seeds: that seed was not
    # named by the user (log_summary then names no pair as not planned, as the command would without
    # the fan-out)
    common.add_argument("--seed-from-fan-out", action="store_true", help=argparse.SUPPRESS)
    # set by fan_out on the processes of the seeds of evaluate or run-seeds (also those of run-all) with --force or
    # --force-baselines, which start after the baselines process of the fan-out has recomputed the baselines (where
    # the command forces them) or checked them: such a process does not force them
    # (evaluate.run_evaluation(force_baselines=False)) but checks and uses the stored ones, so that the baselines
    # process is their only writer, and it does not log the line of a forced subset again (_not_forced_line: the
    # calling process has logged it once)
    marked = argparse.ArgumentParser(add_help=False)
    marked.add_argument("--baselines-from-fan-out", action="store_true", help=argparse.SUPPRESS)
    baselines = argparse.ArgumentParser(add_help=False)
    baselines.add_argument("--force-baselines", action="store_true",
                           help="recompute the native baselines of the experiment also when --seeds or --arms names "
                                "only some of the config's seeds or arms (--force alone forces them only on the whole "
                                "experiment): every seed evaluated before then loses its link-dependent numbers "
                                "(dense credit, DC denominator, link records and, for the budget arm, the neighbour "
                                "control) until it is evaluated again")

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
    e = sub.add_parser("evaluate", parents=[common, marked, baselines], allow_abbrev=False,
                       help="baselines and per-arm evaluation")
    e.add_argument("--baselines-only", action="store_true",
                   help="only the native baselines of the experiment (no --seeds, --arms or --gpus); what a fan-out "
                        "over --gpus computes first, in one process")
    parents = {"run-seeds": [common, accept, marked, baselines], "run-all": [common, accept, baselines]}
    for name, text in (("decompose", "dense-block decomposition and neighbour control"),
                       ("paircheck", "pair-or-co-activation control"),
                       ("compare", "subspace comparison across arms and seeds, on the whole experiment only (no "
                                   "--seeds or --arms naming a proper subset)"),
                       ("report", "tables, figures, verdict (CPU, result files only); with --seeds naming a proper "
                                  "subset of the config's seeds: Zwischenstand einer Teilmenge der Seeds (kein "
                                  "Befund)"),
                       ("run-seeds", "train -> evaluate -> decompose -> paircheck"),
                       ("run-all", "the whole chain; with --seeds or --arms naming a proper subset without the "
                                   "comparison"),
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
    given.  A calibration run (``design.reference``) trains Arm 1 with the nearest setting when
    the cap held at no setting (docs/praeregistrierung.md, section 10, "Kalibrierung"): there the
    gate's blocker ``train.NO_CAP_BLOCKER`` does not count, and the run stops, flag or not, only
    when the choice has no cap setting at all, neither ``cap`` nor ``cap_nearest``
    (``train._refuse_failed_calibration``).  Training checks the choice in full (its inputs
    against the session: ``train.resolve_settings``, ``train._accepted_blockers``); this check
    lets ``train``, ``run-seeds`` and ``run-all`` fail before any work instead of after building
    the token pool or loading the model."""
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
    if cfg.design.reference and choice.get("cap") is None and choice.get("cap_nearest") is None:
        raise SystemExit(f"{cfg.name}: the pilot choice {path} has no cap setting, neither a chosen nor a nearest one "
                         "(no setting of the grid delivered a known nearness to holding the cap): Arm 1 has no setting "
                         "to run with, so the calibration has failed (docs/praeregistrierung.md, section 10, "
                         "\"Kalibrierung\"); there is no calibration run, also not with --accept-pilot-blockers; "
                         f"`dauerfeuer report --config {args.config} --out {args.out}` records the failed calibration")
    gate = choice["gate"]
    blockers = [] if gate.get("clear") is True else list(gate.get("blockers") or ["(none listed)"])
    if cfg.design.reference:
        from .train import NO_CAP_BLOCKER

        blockers = [b for b in blockers if b != NO_CAP_BLOCKER]
    if blockers and not getattr(args, "accept_pilot_blockers", False):
        raise SystemExit(f"{cfg.name}: the gate of the pilot choice {path} has blockers {blockers}: the "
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


def check_characterize_command(cfg: ExperimentCfg, args: argparse.Namespace) -> None:
    """``dauerfeuer characterize`` characterises the native heads of the model and chooses the
    layer (with ``--revisions``: the checkpoint proxy): products of the whole experiment, which
    take no seeds and no arms.  ``--seeds`` or ``--arms`` (also with an empty value) stops it
    before any work with ``SystemExit`` saying so, as they stop the pilot
    (:func:`check_pilot_command`): taken without a word, they would be ignored, and with
    ``--force`` the whole characterisation would be recomputed (W3e B.5)."""
    given = [f"--{name}" for name in ("seeds", "arms") if getattr(args, name, None) is not None]
    if given:
        raise SystemExit(f"characterize: {', '.join(given)} do not apply: the characterisation of the native heads and "
                         f"the choice of the layer belong to the whole experiment {cfg.name}, not to seeds or arms; "
                         "run it without them")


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


GPU_INDEX = re.compile(r"0|[1-9][0-9]*")
GPU_UUID = re.compile(r"(GPU|MIG)-[0-9A-Za-z][0-9A-Za-z/-]*")


def _gpus(args: argparse.Namespace) -> list[str] | None:
    """The GPU ids ``--gpus`` names, each the ``CUDA_VISIBLE_DEVICES`` of one process: None
    without ``--gpus``, else its entries stripped of surrounding spaces, in the order given.  An
    entry is a GPU index (:data:`GPU_INDEX`: decimal digits without sign or leading zero) or a
    GPU UUID as ``nvidia-smi -L`` prints it (:data:`GPU_UUID`: ``GPU-...`` or ``MIG-...``).
    ``SystemExit`` with a message naming the value given, before any work, for an empty list
    (also ``""`` and ``" , "``: an empty value does not mean "no fan-out"), an empty entry
    (``"0,,1"``, ``"0,"``), an entry of another form (``"00"``, ``"+0"``, ``"0x1"``, ``"1gpu2"``:
    CUDA reads such a value like ``strtoul``, a prefix of it, so it may name the GPU of another
    entry), indices mixed with UUIDs (an index and a UUID may name the same GPU) and a GPU named
    twice -- the same index, the same UUID in any letter case, or a UUID that begins with another
    one (CUDA takes a unique prefix of a UUID): two processes on one GPU at once, contrary to at
    most one process per GPU.  Checked as strictly as ``--seeds`` and ``--arms``
    (:func:`_seeds`, :func:`_arms`)."""
    if args.gpus is None:
        return None
    entries = [t.strip() for t in args.gpus.split(",")]
    if not any(entries):
        raise SystemExit(f"--gpus {args.gpus!r} names no GPU: name at least one GPU id, or leave --gpus out (the "
                         "command then runs in this process)")
    if not all(entries):
        raise SystemExit(f"--gpus {args.gpus!r} has an empty entry: give GPU ids separated by commas")
    other = [g for g in entries if not (GPU_INDEX.fullmatch(g) or GPU_UUID.fullmatch(g))]
    if other:
        raise SystemExit(f"--gpus {args.gpus!r}: {other} are neither GPU indices (0, 1, 2, ... without sign or leading "
                         "zero) nor GPU UUIDs (GPU-... or MIG-..., as `nvidia-smi -L` prints them)")
    uuids = [g for g in entries if GPU_UUID.fullmatch(g)]
    if uuids and len(uuids) < len(entries):
        raise SystemExit(f"--gpus {args.gpus!r} mixes GPU indices and UUIDs: name the GPUs one way (an index and a "
                         "UUID may name the same GPU)")
    first: dict[str, str] = {}  # the entry as compared (a UUID in lower case) -> the entry as first given
    for g in entries:
        first.setdefault(g.lower(), g)
    keys = [g.lower() for g in entries]
    twice = [g for key, g in first.items() if keys.count(key) > 1]
    if twice:
        raise SystemExit(f"--gpus {args.gpus!r}: the GPUs {twice} are given more than once (at most one process per "
                         "GPU at a time)")
    begins = [(first[a], first[b]) for a in first for b in first if uuids and a != b and b.startswith(a)]
    if begins:
        raise SystemExit(f"--gpus {args.gpus!r}: the UUIDs {begins} may name the same GPU, the first being the "
                         "beginning of the second (CUDA takes a unique prefix of a UUID; at most one process per GPU "
                         "at a time)")
    return entries


def _all_seeds(cfg: ExperimentCfg, args: argparse.Namespace) -> bool:
    """Whether the command works on every seed of the config: ``--seeds`` left out, or naming
    all of them (in any order)."""
    return args.seeds is None or set(_seeds(cfg, args)) == set(cfg.seeds)


def _all_arms(cfg: ExperimentCfg, args: argparse.Namespace) -> bool:
    """Whether the command works on every arm of the config: ``--arms`` left out, or naming all
    of them (in any order)."""
    return args.arms is None or set(_arms(cfg, args)) == {arm.name for arm in cfg.arms}


def _whole_experiment(cfg: ExperimentCfg, args: argparse.Namespace) -> bool:
    """Whether the command works on the whole experiment: every seed (:func:`_all_seeds`) and
    every arm (:func:`_all_arms`) of the config.  The token pool, the native baselines and the
    subspace comparison belong to the whole experiment (W3c L.1, L.2): only such a command forces
    them (:func:`_experiment_force`, :func:`_baselines_forced`) and runs the comparison
    (:func:`check_compare_command`, :func:`main`)."""
    return _all_seeds(cfg, args) and _all_arms(cfg, args)


def _named_part(cfg: ExperimentCfg, args: argparse.Namespace) -> str:
    """The proper part of the experiment the command names, for its log lines and messages:
    ``--seeds`` and / or ``--arms`` as given, each with what the config has, e.g. "--seeds 1
    (not every seed of the config, [0, 1, 2])"; "" on the whole experiment."""
    parts = []
    if not _all_seeds(cfg, args):
        parts.append(f"--seeds {args.seeds} (not every seed of the config, {list(cfg.seeds)})")
    if not _all_arms(cfg, args):
        parts.append(f"--arms {args.arms} (not every arm of the config, {[arm.name for arm in cfg.arms]})")
    return " and ".join(parts)


def _experiment_force(cfg: ExperimentCfg, args: argparse.Namespace) -> bool:
    """Whether the command forces what belongs to the whole experiment (the token pool, the
    subspace comparison; for the baselines :func:`_baselines_forced`): ``--force`` on the whole
    experiment (:func:`_whole_experiment`).  With a proper subset of the seeds or of the arms they
    are checked or reused exactly as without ``--force`` (W3c L.1; :func:`_not_forced_line` says
    so in the log)."""
    return bool(args.force) and _whole_experiment(cfg, args)


def _baselines_forced(cfg: ExperimentCfg, args: argparse.Namespace) -> bool:
    """Whether ``evaluate``, ``run-seeds`` or ``run-all`` forces the native baselines of the
    experiment: with ``--force-baselines``, and with ``--force`` on the whole experiment (every
    seed and every arm of the config: :func:`_experiment_force`).  ``--force`` with a proper
    subset of the seeds or of the arms does not force them (W3b P2.6, W3c L.1;
    :func:`_not_forced_line` says so in the log): a recomputation need not be bitwise the same on
    another GPU type, and the strong links of the seeds and arms not named would then differ from
    ``baselines.json``, so that the collector sets aside their link-dependent numbers
    (``links_differ``)."""
    return bool(getattr(args, "force_baselines", False)) or _experiment_force(cfg, args)


def _not_forced_line(cfg: ExperimentCfg, args: argparse.Namespace) -> str | None:
    """The log line of a command with ``--force`` on a proper subset of the seeds or of the arms
    (W3c L.1): which products of the whole experiment it would otherwise force and does not, why,
    and what forces them -- the token pool (``prepare-data``, also the first step of ``run-all``;
    rebuilt by :func:`_prepare_data_command`, without ``--seeds`` and ``--arms``) and the native
    baselines (``evaluate``, ``run-seeds``, ``run-all``; recomputed by ``--force-baselines``; not
    named with ``--force-baselines``, which forces them, nor in a process of a seed marked
    ``--baselines-from-fan-out``, whose calling process has logged the line; ``evaluate
    --baselines-only`` takes no subset: :func:`stage_baselines`).  "is" goes with the token pool
    alone, "are" with the baselines (a plural) and with both.  None where nothing is left
    unforced.  The comparison is not named: a command on a subset does not run it
    (:func:`check_compare_command`, :func:`_compare_not_run_line`).  ``train``, ``run-seeds`` and
    ``run-all`` with ``--force`` and a proper subset of the arms stop before the line is logged
    (:func:`check_training_force`)."""
    if not args.force or _whole_experiment(cfg, args):
        return None
    pool = args.command in ("prepare-data", "run-all")
    baselines = (args.command in ("evaluate", "run-seeds", "run-all") and not getattr(args, "force_baselines", False)
                 and not getattr(args, "baselines_from_fan_out", False))
    products = [name for name, named in (("the token pool", pool), ("the native baselines", baselines)) if named]
    if not products:
        return None
    why = ("a recomputation need not be bitwise the same on other hardware and would change what the seeds and arms "
           "not named were computed from")
    if baselines:
        why += ", setting aside their link-dependent numbers"
    verb = "is" if products == ["the token pool"] else "are"
    line = (f"--force with {_named_part(cfg, args)}: {' and '.join(products)} of the whole experiment {verb} only "
            f"checked or reused, not recomputed (W3c L.1: {why})")
    if pool:
        line += f"; `{_prepare_data_command(args)}` (without --seeds and --arms) rebuilds the token pool"
    return line + ("; --force-baselines recomputes the baselines" if baselines else "")


def _compare_command(args: argparse.Namespace) -> str:
    """The command that computes the subspace comparison of this experiment: ``dauerfeuer compare``
    with the options that define the experiment (:func:`_experiment_options`) and ``--force`` if
    given, without ``--seeds`` and ``--arms``."""
    return shlex.join(["dauerfeuer", "compare", *_experiment_options(args), *(["--force"] if args.force else [])])


def _prepare_data_command(args: argparse.Namespace) -> str:
    """The command that rebuilds the token pool of this experiment: ``dauerfeuer prepare-data``
    with the options that define the experiment (:func:`_experiment_options`) and ``--force``,
    without ``--seeds`` and ``--arms`` (W3c L.1: only a command on the whole experiment forces the
    pool)."""
    return shlex.join(["dauerfeuer", "prepare-data", *_experiment_options(args), "--force"])


def _after_training_command(stage: str, args: argparse.Namespace) -> str:
    """``dauerfeuer <stage>`` (``evaluate``, ``decompose`` or ``paircheck``) with the options that
    define the experiment (:func:`_experiment_options`), ``--seeds``, ``--arms`` and ``--gpus`` as
    given, ``--force-baselines`` for ``evaluate`` where given, and ``--force``: the command that
    recomputes that stage for the arms the command names, without training."""
    options = [*_experiment_options(args)]
    for option, value in (("--seeds", args.seeds), ("--arms", args.arms), ("--gpus", args.gpus)):
        if value is not None:
            options += [option, value]
    if stage == "evaluate" and getattr(args, "force_baselines", False):
        options.append("--force-baselines")
    return shlex.join(["dauerfeuer", stage, *options, "--force"])


def check_training_force(cfg: ExperimentCfg, args: argparse.Namespace) -> None:
    """``train``, ``run-seeds`` and ``run-all`` take ``--force`` only with ``--arms`` left out or
    naming every arm of the config (review of W3c, L-F1): training takes no ``--arms`` -- the arms
    of a phase train together, so ``--force`` retrains every arm of the seeds the command names,
    also the arms ``--arms`` does not name, and a retraining need not be bitwise the same on other
    hardware: the evaluations, decompositions and pair checks of those arms would no longer belong
    to their weights (the collector counts such a run as not run: ``weights_sha256`` of the
    evaluation, ``dauerfeuer/collect.py``).  With a proper subset of the arms such a command stops
    (``SystemExit``) before any work, saying so and naming the commands that recompute only the
    stages after training of the arms named (:func:`_after_training_command`), and that
    ``--force`` without ``--arms`` retrains every arm of the seeds named.  Without ``--force``
    nothing changes: training continues or skips every arm, the stages after it take the arms
    named.  Every other command passes."""
    if args.command not in ("train", "run-seeds", "run-all") or not args.force or _all_arms(cfg, args):
        return
    later = ", ".join(f"`{_after_training_command(stage, args)}`" for stage in ("evaluate", "decompose", "paircheck"))
    raise SystemExit(f"{args.command}: --force with {_named_part(cfg, args)}: training takes no --arms -- the arms of "
                     "a phase train together, so --force would retrain every arm of the seeds named, also the arms not "
                     "named, and a retraining need not be bitwise the same on other hardware: their evaluations, "
                     "decompositions and pair checks would no longer belong to their weights; to recompute the stages "
                     f"after training of the arms named only, run {later}; to retrain every arm of the seeds named, "
                     "give --force without --arms")


def check_compare_command(cfg: ExperimentCfg, args: argparse.Namespace) -> None:
    """``compare`` runs on the whole experiment only (W3c L.2): with ``--seeds`` or ``--arms``
    naming a proper subset of the config's seeds or arms it stops (``SystemExit``) before any
    work, saying why -- the comparison is one file over every pair of seeds of the design's arms,
    and a run on a subset would replace it with the pairs of that subset -- and what to run
    instead (:func:`_compare_command`).  Naming every seed or arm changes nothing."""
    if not _whole_experiment(cfg, args):
        raise SystemExit(f"compare: {_named_part(cfg, args)}: the subspace comparison belongs to the whole experiment, "
                         "one file over every pair of seeds of the design's arms, and a run on a subset would replace "
                         f"it with the pairs of that subset; run `{_compare_command(args)}` (without --seeds and "
                         "--arms) once every seed has run")


def log_not_forced(cfg: ExperimentCfg, args: argparse.Namespace) -> None:
    """Log :func:`_not_forced_line` where the command has one (W3c L.1: one line per command,
    before its work)."""
    line = _not_forced_line(cfg, args)
    if line is not None:
        log(line)


def _compare_not_run_line(cfg: ExperimentCfg, args: argparse.Namespace) -> str:
    """The log line of ``run-all`` on a proper subset of the seeds or of the arms, in place of its
    comparison step, which it does not run (W3c L.2, :func:`check_compare_command`)."""
    return (f"--- compare: not run, {_named_part(cfg, args)}: the subspace comparison needs every seed and arm of the "
            "config (one file over every pair of seeds of the design's arms; a run on a subset would replace it); "
            f"run `{_compare_command(args)}` (without --seeds and --arms) once every seed has run")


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
    """``data.run_prepare_data`` of the experiment (``prepare-data``, and the first step of
    ``run-all``): the token pool belongs to the whole experiment, so it is rebuilt only by
    ``--force`` on the whole experiment (:func:`_experiment_force`); with a proper subset of the
    seeds or of the arms it is reused or refused exactly as without ``--force`` (W3c L.1).  Such a
    refusal of the stored pool -- a ``RuntimeError`` whose message asks for ``--force``: another
    fingerprint (``data.check_pool``), arrays that do not fit (``data.DataError`` of
    ``data.load_pool``) -- is raised again with the same type, its message completed (a period
    added where it has none): ``--force`` with that subset does not rebuild the pool,
    :func:`_prepare_data_command` (without ``--seeds`` and ``--arms``) does (review of W3c, L-F2).
    Every other error, also while a missing pool is built, and every error of a command on the
    whole experiment or without ``--force``, passes unchanged."""
    from .data import run_prepare_data
    from .pool import TokenPool
    from .session import data_tag

    force = _experiment_force(cfg, args)
    pool_dir = RunPaths.make(args.out, cfg.name).data_root / data_tag(cfg)
    stored_kept = bool(args.force) and not force and TokenPool.exists(pool_dir)
    try:
        return run_prepare_data(cfg, args.out, force=force)
    except RuntimeError as err:
        text = str(err)
        if not (stored_kept and "--force" in text):
            raise
        raise type(err)(f"{text if text.endswith('.') else text + '.'} --force with {_named_part(cfg, args)} does "
                        "not rebuild it: the token pool belongs to the whole experiment (W3c L.1); "
                        f"`{_prepare_data_command(args)}` (without --seeds and --arms) rebuilds it") from err


def run_stage(stage: str, sess, cfg: ExperimentCfg, args: argparse.Namespace) -> dict:
    """One model-backed stage on an open session.  The stage gets the seeds ``--seeds`` names (in
    the order given) and the arms ``--arms`` names (:func:`_arms`); for an option the command does
    not give it gets None and takes its own default (every seed of the config, the stage's arms),
    so that it lists no pair as not planned that nobody asked for (its ``not_planned``).

    ``train`` takes ``--force`` only with ``--arms`` left out or naming every arm
    (:func:`check_training_force`, checked here again: training takes no arms).

    ``evaluate`` forces the baselines together with the arms (``--force`` on the whole experiment,
    every seed and every arm of the config: ``force_baselines=None``, as ``force``) or alone
    (``--force-baselines``: ``force_baselines=True``).  It does not force them --
    ``evaluate.run_evaluation`` gets ``force_baselines=False``, so the stored baselines are checked
    against the session and used -- with ``--force`` on a proper subset of the seeds or of the arms
    (:func:`_baselines_forced`; W3b P2.6, W3c L.1), and in a process marked
    ``--baselines-from-fan-out``: there the baselines process of the fan-out has recomputed them
    (where the command forces them) or checked them before, and stays their only writer.
    ``compare`` (on the whole experiment only: :func:`check_compare_command`) lists, as
    ``skipped_not_run``, the pairs of seed and arm among its missing inputs whose arm did not run
    (:func:`_compare_not_run`)."""
    seeds, arms = (None if args.seeds is None else _seeds(cfg, args)), _arms(cfg, args)
    if stage == "train":
        from .train import run_training

        check_training_force(cfg, args)  # main never gets here with --force and a proper subset of the arms
        return run_training(sess, seeds=seeds, phases=tuple(_ints(getattr(args, "phases", "1,2")) or (1, 2)),
                            force=args.force, accept_blockers=getattr(args, "accept_pilot_blockers", False),
                            accept_calibration=getattr(args, "accept_calibration", False))
    if stage == "evaluate":
        from .evaluate import run_evaluation

        if getattr(args, "baselines_from_fan_out", False):
            if args.force or getattr(args, "force_baselines", False):
                log(("--force recomputes the arms; " if args.force else "")
                    + "the baselines process of the fan-out has recomputed or checked the baselines before this "
                    "process started; they are only checked here (--baselines-from-fan-out)")
            force_baselines = False
        elif getattr(args, "force_baselines", False):
            force_baselines = True
        elif args.force and not _experiment_force(cfg, args):
            force_baselines = False
        else:
            force_baselines = None
        return run_evaluation(sess, seeds=seeds, arms=arms, force=args.force, force_baselines=force_baselines)
    if stage == "decompose":
        from .decompose import run_decomposition

        return run_decomposition(sess, seeds=seeds, arms=arms, force=args.force)
    if stage == "paircheck":
        from .paircheck import run_paircheck

        return run_paircheck(sess, seeds=seeds, arms=arms, force=args.force)
    if stage == "compare":
        from .subspace import run_comparison

        check_compare_command(cfg, args)  # main never gets here on a subset; no other path may either
        return _compare_not_run(sess.paths, run_comparison(sess, seeds=seeds, force=args.force))
    raise ValueError(stage)


def _compare_not_run(paths: RunPaths, summary: dict) -> dict:
    """``summary`` of ``subspace.run_comparison`` with ``skipped_not_run``: the pairs ``[seed,
    arm]`` of its ``missing`` inputs (``{"seed", "arm", "file"}``) whose ``meta.json`` records
    that the arm did not run (``session.arm_not_run``; docs/praeregistrierung.md, section 12),
    each once, in the order of ``missing``, with a log line each.  The comparison leaves
    everything that needs a missing input out and goes on."""
    from .session import arm_not_run, not_run_text

    pairs = []
    for item in summary.get("missing") or []:
        pair = [item["seed"], item["arm"]]
        state = None if pair in pairs else arm_not_run(paths, *pair)
        if state is not None:
            log(f"compare seed {pair[0]} arm {pair[1]}: left out, {not_run_text(state)}; the arm has not run "
                "(docs/praeregistrierung.md, sections 4 and 12)")
            pairs.append(pair)
    return {**summary, "skipped_not_run": pairs}


def stage_baselines(cfg: ExperimentCfg, args: argparse.Namespace) -> dict:
    """``evaluate --baselines-only``: ``evaluate.run_baselines`` of the experiment (``--force`` or
    ``--force-baselines`` recomputes them) and nothing else; ``SystemExit`` before any work if ``--seeds``, ``--arms``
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
    stored = run_baselines(sess, force=args.force or getattr(args, "force_baselines", False))
    return {"baselines": str(sess.paths.baselines_json), "npz_sha256": stored["npz_sha256"],
            "links_sha256": stored["links_sha256"]}


def stage_report(cfg: ExperimentCfg, args: argparse.Namespace) -> dict:
    """``report.run_report`` of the experiment.  With ``--seeds`` naming a proper subset of the
    config's seeds: on that subset (``seeds=``, in the order of the config), a Zwischenstand
    einer Teilmenge der Seeds (kein Befund), reported apart from the full report; a line in the
    log says so.  Without ``--seeds``, and with ``--seeds`` naming every seed of the config (in
    any order): the full report, called as before (no ``seeds`` argument)."""
    from .report import run_report

    given = set(_seeds(cfg, args))
    if given == set(cfg.seeds):
        return run_report(cfg, args.out, force=args.force)
    subset = [s for s in cfg.seeds if s in given]
    log(f"report --seeds {args.seeds}: Zwischenstand einer Teilmenge der Seeds {subset} (kein Befund)")
    return run_report(cfg, args.out, force=args.force, seeds=subset)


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
    silently (W2_CONTRACT 1.1), also in the process of one seed of a fan-out.

    Arms that did not run (docs/praeregistrierung.md, section 12) are named whether or not the
    command named pairs: the pairs a stage skipped for that reason (its ``skipped_not_run``) as
    "nicht gelaufen und übersprungen: Seed s, Arm a; ...", and the arms of a training summary
    (``train.run_training``: ``diverged`` and ``not_trained``, keyed ``"<seed>/<arm>"``) as
    "nicht gelaufen: Seed s, Arm a (divergiert bei Schritt k); Seed s, Arm b (nicht trainiert:
    <reason>); ..."."""
    log(str(summary))
    if not isinstance(summary, dict):
        return
    left_out = summary.get("not_planned")
    if named and left_out:
        log("nicht geplant und übersprungen: " + "; ".join(f"Seed {seed}, Arm {arm}" for seed, arm in left_out))
    not_run = summary.get("skipped_not_run")
    if not_run:
        log("nicht gelaufen und übersprungen: " + "; ".join(f"Seed {seed}, Arm {arm}" for seed, arm in not_run))
    trained_not = [f"Seed {key.split('/', 1)[0]}, Arm {key.split('/', 1)[1]} (divergiert bei Schritt {d['step']})"
                   for key, d in (summary.get("diverged") or {}).items()]
    trained_not += [f"Seed {key.split('/', 1)[0]}, Arm {key.split('/', 1)[1]} (nicht trainiert: {reason})"
                    for key, reason in (summary.get("not_trained") or {}).items()]
    if trained_not:
        log("nicht gelaufen: " + "; ".join(trained_not))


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


def _not_run_status(state: tuple[str, dict]) -> str:
    """What ``status`` shows for an arm that did not run (``session.arm_not_run``): "divergiert
    (Schritt s)" or "nicht trainiert (<reason>)"."""
    key, record = state
    if key == "diverged":
        return f"divergiert (Schritt {record.get('step')})"
    return f"nicht trainiert ({record.get('reason')})"


# The files of an arm that ``status`` shows (the keys of its rows besides ``not_run`` and ``stale``).
STATUS_FILES = ("weights", "eval", "decompose", "paircheck")


def stage_status(cfg: ExperimentCfg, args: argparse.Namespace) -> dict:
    """Which outputs exist (reads the file system only): the token pool (and whether it fits the
    config: ``data.check_pool``), the pilot's choice for a config with a pilot, and per seed the
    training state and the result files of the arms planned for that seed, with an arm that did
    not run (``session.arm_not_run``) marked "divergiert (Schritt s)" or "nicht trainiert
    (<reason>)" and its row's ``not_run`` set to ``{key: record}`` (None for an arm that ran or
    has no ``meta.json``).  Files of an arm that did not run (weights, eval, decompose, paircheck)
    belong to an earlier run of it, not to the training its ``meta.json`` records (the training
    deletes them, ``train._remove_not_run``): the row lists such files under ``stale`` and the
    line marks them "veraltet" ([] for every other arm)."""
    paths = RunPaths.make(args.out, cfg.name)
    from .session import arm_not_run, data_tag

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
            state = arm_not_run(paths, seed, arm.name)
            row = {"weights": paths.weights(seed, arm.name).exists(), "eval": paths.eval_json(seed, arm.name).exists(),
                   "decompose": paths.decompose_json(seed, arm.name).exists(),
                   "paircheck": paths.paircheck_json(seed, arm.name).exists(),
                   "not_run": None if state is None else {state[0]: state[1]}}
            row["stale"] = [] if state is None else [kind for kind in STATUS_FILES if row[kind]]
            rows[arm.name] = row
            lines.append(f"    {arm.name:<10} weights {mark(row['weights'])}  eval {mark(row['eval'])}  "
                         f"decompose {mark(row['decompose'])}  paircheck {mark(row['paircheck'])}"
                         + ("" if state is None else f"  {_not_run_status(state)}")
                         + (f"  veraltet: {', '.join(row['stale'])}" if row["stale"] else ""))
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
    gpu = _gpus(args)[0]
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
            baselines_from_fan_out: bool = False) -> None:
    """Run ``command`` once per seed, each in its own process pinned to one GPU of ``--gpus``
    (:func:`_start_pinned`), at most one process per GPU at a time; a single seed is a fan-out of
    one, on the first GPU of ``--gpus``.

    The process of a seed gets the options of this command (``argv`` after the command name, every
    token as given, empty values included) without ``--gpus``, ``--seeds``, ``--device`` (each with
    its value) and the markers ``--seed-from-fan-out`` and ``--baselines-from-fan-out``, then the
    markers that apply, then ``--seeds <seed>``: ``--seed-from-fan-out`` if this command named no
    ``--seeds`` (the seed was not named by the user: :func:`_pairs_named`), and
    ``--baselines-from-fan-out`` if ``baselines_from_fan_out``.  Seeds are independent (own basis,
    own checkpoints, own result files).  The native baselines are computed before the fan-out
    (:func:`baselines_before_fan_out`, called by :func:`main`), so that the processes find them.
    :func:`main` sets ``baselines_from_fan_out`` for ``evaluate``, ``run-seeds`` and ``run-all``
    with ``--force`` or ``--force-baselines``: the baselines process has just recomputed the
    baselines where the command forces them (``--force`` on the whole experiment, every seed and
    every arm of the config, or ``--force-baselines``: :func:`_baselines_forced`) and checked them
    otherwise (``--force`` on a proper subset of the seeds or of the arms, W3c L.1); the processes
    of the seeds then check them without forcing them (:func:`run_stage`), so that the baselines
    have one writer, and do not log the line of :func:`_not_forced_line`, which the calling process
    has logged once (review of W3c, L-F4: each process of a seed named its own seed as the subset).
    ``--gpus`` names at least one GPU, each once (:func:`_gpus`).  The layer-input statistics may
    be computed by several processes; they are written atomically and are a deterministic function
    of the model and the token pool."""
    gpus = _gpus(args)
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
        ["--baselines-from-fan-out"] if baselines_from_fan_out else [])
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
    process writes the baselines, the processes of the seeds find them complete (with ``--force``
    or ``--force-baselines`` they are marked ``--baselines-from-fan-out`` and do not force them:
    :func:`fan_out`), and this process uses no GPU."""
    run_pinned("baselines", ["evaluate", *_experiment_options(args), *(["--force"] if force else []),
                             "--baselines-only"], cfg, args)


def compare_after_fan_out(cfg: ExperimentCfg, args: argparse.Namespace) -> None:
    """The comparison step of ``run-all`` on the whole experiment after its seeds ran on several
    GPUs: ``compare`` of this experiment (with ``--force`` and ``--seeds`` as given; ``--seeds``
    then names every seed, and ``--arms``, if given, every arm, so it is left out) in one process
    on the first GPU of ``--gpus`` (:func:`run_pinned`), so that this process uses no GPU.
    :func:`main` does not call it for ``run-all`` on a proper subset of the seeds or of the arms
    (W3c L.2: :func:`_compare_not_run_line`)."""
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
    elif cmd == "characterize":
        check_characterize_command(cfg, args)  # the same: the characterisation belongs to the whole experiment
    # a --seeds, --arms or --gpus that names no valid subset or list stops every command before any work
    # (evaluate --baselines-only refuses --gpus of any value itself: stage_baselines)
    _seeds(cfg, args)
    _arms(cfg, args)
    gpus = None if getattr(args, "baselines_only", False) else _gpus(args)
    # --gpus: every seed in a process of its own, also a single seed (a fan-out of one on the first GPU)
    over_gpus = (gpus is not None and cmd in (*SEED_STAGES, "run-seeds", "run-all")
                 and not getattr(args, "baselines_only", False))
    if over_gpus and args.device is not None:
        log(f"--device {args.device} does not apply with --gpus: every process started over --gpus runs on cuda, "
            "pinned to one GPU of --gpus")

    if cmd == "compare":
        check_compare_command(cfg, args)  # on the whole experiment only (W3c L.2), before any work
    check_training_force(cfg, args)  # train, run-seeds, run-all: --force with every arm only, before any work
    # with --force or --force-baselines the processes of the seeds of evaluate, run-seeds and run-all are marked
    # --baselines-from-fan-out: they only check the baselines, and leave the line of a forced subset to this process
    marked = bool(args.force or getattr(args, "force_baselines", False))

    if cmd == "prepare-data":
        log_not_forced(cfg, args)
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
        log_not_forced(cfg, args)
        if over_gpus:
            # the pair check only reads the baselines, never forces them; an evaluate that forces them
            # (_baselines_forced) forces them in the baselines process alone, its processes of the seeds only check them
            forced = cmd == "evaluate" and _baselines_forced(cfg, args)
            if cmd in ("evaluate", "paircheck"):
                baselines_before_fan_out(cfg, args, force=forced)
            fan_out(cmd, cfg, args, argv, baselines_from_fan_out=cmd == "evaluate" and marked)
        else:
            log_summary(run_stage(cmd, _session(cfg, args), cfg, args), _pairs_named(args))
    elif cmd == "compare":
        log_summary(run_stage("compare", _session(cfg, args), cfg, args), _pairs_named(args))
    elif cmd in ("run-seeds", "run-all"):
        check_pilot_choice(cfg, args)  # before any work, also before the token pool is built
        check_calibration(cfg, args)
        log_not_forced(cfg, args)
        if cmd == "run-all":
            # never skipped because a pool exists: prepare-data reuses a pool of this config without reading
            # the source, refuses a pool of another fingerprint (other data settings or an older pool
            # format) and rebuilds with --force on the whole experiment (W3c L.1)
            log(str(stage_prepare_data(cfg, args)))
        if over_gpus:
            baselines_before_fan_out(cfg, args, force=_baselines_forced(cfg, args))
            fan_out("run-seeds", cfg, args, [cmd, *argv[1:]], baselines_from_fan_out=marked)
        else:
            sess = _session(cfg, args)
            for stage in SEED_STAGES:
                log(f"--- {stage}")
                log_summary(run_stage(stage, sess, cfg, args), _pairs_named(args))
        if cmd == "run-all":
            # the comparison holds every pair of seeds of the design's arms: run-all on a proper subset of the
            # seeds or of the arms does not run it (W3c L.2), and reports on its subset as report --seeds does
            if not _whole_experiment(cfg, args):
                log(_compare_not_run_line(cfg, args))
            elif over_gpus:
                log("--- compare")
                compare_after_fan_out(cfg, args)
            else:
                log("--- compare")
                log_summary(run_stage("compare", sess, cfg, args), _pairs_named(args))
            log("--- report")
            log(str(stage_report(cfg, args)))
    else:  # pragma: no cover - argparse rejects unknown commands
        raise SystemExit(f"unknown command {cmd}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
