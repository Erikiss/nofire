"""Command line: one resumable command per stage.

    dauerfeuer run-all --config configs/smoke_pythia70m.yaml --out /path/to/output

Every stage writes its results under ``<out>/runs/<experiment name>/`` and skips what is
already there, so an interrupted command is simply started again.  ``--force`` recomputes.
The stages, in pipeline order:

    prepare-data   tokenise the dataset into the token pool (CPU)
    characterize   native attention heads, layer choice (and the checkpoint proxy)
    bench          measure training throughput and extrapolate GPU hours
    train          train all arms (phase 1, then the budget arms of phase 2)
    evaluate       native baselines + fidelity, firing rates and credit of every arm
    decompose      replace the dense block of the budget arms step by step
    paircheck      pair-or-co-activation control
    compare        subspaces across arms and seeds
    report         tables, figures and the verdict from the result files (no model, no GPU)

``run-seeds`` chains train -> evaluate -> decompose -> paircheck for the given seeds;
``run-all`` is prepare-data -> run-seeds -> compare -> report; ``status`` lists what exists.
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
from .utils import log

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
    t = sub.add_parser("train", parents=[common], help="train the arms")
    t.add_argument("--phases", default="1,2", help="1 = arms without budget, 2 = budget arms")
    for name, text in (("evaluate", "baselines and per-arm evaluation"),
                       ("decompose", "dense-block decomposition and neighbour control"),
                       ("paircheck", "pair-or-co-activation control"),
                       ("compare", "subspace comparison across arms and seeds"),
                       ("report", "tables, figures, verdict (CPU, result files only)"),
                       ("run-seeds", "train -> evaluate -> decompose -> paircheck"),
                       ("run-all", "the whole chain"),
                       ("status", "list which outputs exist")):
        sub.add_parser(name, parents=[common], help=text)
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
                            force=args.force)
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


def stage_status(cfg: ExperimentCfg, args: argparse.Namespace) -> dict:
    """Which outputs exist (reads the file system only)."""
    paths = RunPaths.make(args.out, cfg.name)
    from .pool import TokenPool
    from .session import data_tag

    mark = lambda ok: "x" if ok else "."  # noqa: E731
    lines = [f"run dir: {paths.root}",
             f"token pool {paths.data_root / data_tag(cfg)}: {mark(TokenPool.exists(paths.data_root / data_tag(cfg)))}",
             f"baselines: {mark(paths.baselines_json.exists())}   "
             f"characterisation: {mark((paths.characterize_dir / 'heads.json').exists())}   "
             f"comparison: {mark(paths.compare_json.exists())}   report: {mark(paths.report_dir.exists())}"]
    summary: dict = {"seeds": {}}
    for seed in cfg.seeds:
        done = {ph: paths.train_done(seed, ph).exists() for ph in (1, 2)}
        lines.append(f"seed {seed}: training phase 1 {mark(done[1])} phase 2 {mark(done[2])}")
        rows = {}
        for arm in cfg.arms:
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
    elif cmd in SEED_STAGES:
        if many_gpus:
            fan_out(cmd, cfg, args, argv)
        else:
            log(str(run_stage(cmd, _session(cfg, args), cfg, args)))
    elif cmd == "compare":
        log(str(run_stage("compare", _session(cfg, args), cfg, args)))
    elif cmd in ("run-seeds", "run-all"):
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
