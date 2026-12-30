"""Run ``dauerfeuer.fliessgleichgewicht`` with its twelve CPU analyses side by side.

    python -m dauerfeuer.stroemung_lauf --out OUT [--data-root DATA] [--phase all] [--resume] [--jobs 12]

The frozen run calls ``analyse_side`` for every seed, side and arm, one after the other. No call
uses the result of another one. Here forked processes make these calls and the run collects the
results in its own order. The files hashed in the plan stay as they are, and so do the
predictions, the ledger and every number (tests/test_stroemung_lauf.py). Every finished call is
kept on disk until the phase is complete, so a killed run loses only the calls under way.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
from itertools import product
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import shutil

import torch

from . import fliessgleichgewicht as study
from .communities_io import Ledger, canonical
from .utils import log, read_json, sha256_file

GIB_PER_CELL = 6  # 5.6 at the peak of one A2 side on 200 documents, see docs/fliessgleichgewicht_rueckgabe.md
GROUP = Path("/sys/fs/cgroup")
_shared = {}


@contextmanager
def forked(jobs):
    """Worker processes that inherit what the caller has opened. Weights and memory maps are shared.

    One torch thread each: after a fork, torch hangs in its first parallel region. NumPy does not."""
    with ProcessPoolExecutor(jobs, mp_context=mp.get_context("fork"),
                             initializer=torch.set_num_threads, initargs=(1,)) as pool:
        try:
            yield pool
        except BaseException:
            for child in mp.active_children():
                child.terminate()
            raise  # leaving the pool waits until they are gone


def _limit(path, default):
    """A cgroup limit, where a container has one. The host's figures would be too large there."""
    try:
        return int(Path(path).read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return default


def cores():
    file = GROUP / "cpu.max"
    quota = _limit(file, 0)
    usable = len(os.sched_getaffinity(0))
    return max(1, min(usable, quota // int(file.read_text().split()[1]))) if quota else usable


def default_jobs(tasks, gib):
    """At most one process per task, with OPENBLAS_NUM_THREADS cores (or two) and ``gib`` of memory each."""
    fields = dict(line.split(":") for line in Path("/proc/meminfo").read_text().splitlines())
    free = int(fields["MemAvailable"].split()[0]) * 1024
    cap = _limit(GROUP / "memory.max", None)
    if cap is not None:
        free = min(free, cap - _limit(GROUP / "memory.current", 0))
    threads = int(os.environ.get("OPENBLAS_NUM_THREADS", 2))
    return max(1, min(tasks, cores() // threads, int(free / (gib * 2**30))))


def more_torch_threads():
    """For the one process that lets the model read all documents, before the others start with one thread each."""
    torch.set_num_threads(max(torch.get_num_threads(), min(16, cores())))


@contextmanager
def interim(dest, name, plan, hashes):
    """A folder for finished calls, named after the plan and all input hashes. A complete run removes it."""
    key = sha256(canonical(dict(plan=plan, hashes=hashes))).hexdigest()[:16]
    folder = Path(dest) / f"zwischenstand_{name}_{key}"
    folder.mkdir(parents=True, exist_ok=True)
    yield folder
    for old in Path(dest).glob(f"zwischenstand_{name}_*"):
        shutil.rmtree(old)


def kept(file, call):
    """What an interrupted run has stored under ``file``. Otherwise the result of ``call``, now stored."""
    if file.exists():
        log(f"Keeping {file.stem}")
        return pickle.loads(file.read_bytes())
    result = call()
    part = file.with_suffix(".part")
    part.write_bytes(pickle.dumps(result, protocol=pickle.HIGHEST_PROTOCOL))
    part.replace(file)
    return result


def _cell(seed, arm, side):
    s = _shared
    return kept(s["folder"] / f"{seed}_{arm}_{side}.pkl", lambda: (
        s["analyse"](s["data"], seed, arm, side, s["w"], s["split"]), dict(s["data"].checks)))


def cpu_side_by_side(jobs, dest):
    """A drop-in for ``study._cpu`` with the same arguments and the same result. ``dest`` keeps finished calls."""
    serial, analyse = study._cpu, study.analyse_side

    def cpu(data, w, split, batch_docs):
        with interim(dest, "cpu", study.protocol(), data.hashes) as folder:
            return side_by_side(data, w, split, batch_docs, folder)

    def side_by_side(data, w, split, batch_docs, folder):
        _shared.update(data=data, w=w, split=split, analyse=analyse, folder=folder)
        with forked(jobs) as pool:
            waiting = {(seed, arm, side): pool.submit(_cell, seed, arm, side)
                       for seed, side, arm in product(study.SEEDS, study.SIDES, study.BUDGET)}

            def collect(data, seed, arm, side, w, split):
                result, checks = waiting.pop((seed, arm, side)).result()
                for name, value in checks.items():
                    if name.startswith("max_"):  # the largest deviation over all calls
                        data.checks[name] = max(data.checks.get(name, 0.), value)
                return result

            study.analyse_side = collect
            try:
                return serial(data, w, split, batch_docs)
            finally:
                study.analyse_side = analyse
                _shared.clear()

    return cpu


def cpu_done(out):
    """Whether OUT holds a finished CPU phase of this very plan and of the entropy run now on disk.

    A repeated entropy run writes a new summary, so its CPU phase has to be repeated, too. The run
    itself checks every input again."""
    dest, entropy = Path(out) / study.DEST, Path(out) / "explorativ" / "entropie" / "summary.json"
    file, entries = dest / "cpu.json", Ledger(dest).get("cpu")
    if not (entries and all(p.exists() for p in (file, dest / "bericht.md", entropy))
            and sha256_file(file) == entries[-1]["sha256"]):
        return False
    stored = read_json(file)
    return stored["plan"] == study.protocol() and stored["hashes"].get("summary.json") == sha256_file(entropy)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--phase", choices=("cpu", "wirkung", "all"), default="all")
    parser.add_argument("--resume", action="store_true", help="keep a finished CPU phase")
    parser.add_argument("--jobs", type=int, help="calls at the same time, by default from free cores and memory")
    args = parser.parse_args(argv)
    if args.jobs is not None and args.jobs < 1:
        parser.error("--jobs must be positive")
    phase, serial = args.phase, study._cpu
    if args.resume and phase != "wirkung" and cpu_done(args.out):
        log("Keeping the finished CPU phase")
        if phase == "cpu":
            return
        phase = "wirkung"
    if phase != "wirkung":
        jobs = args.jobs or default_jobs(12, GIB_PER_CELL)
        log(f"{jobs} of 12 CPU analyses at a time")
        study._cpu = cpu_side_by_side(jobs, args.out / study.DEST)
    try:
        study.run(args.out, args.data_root, phase)
    finally:
        study._cpu = serial


if __name__ == "__main__":
    more_torch_threads()
    main()
