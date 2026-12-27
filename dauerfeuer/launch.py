"""One machine with several GPUs: the whole experiment, from the Vorstufen to the archive.

    python -m dauerfeuer.launch upstream  --out OUT [--data-root DIR] [--gpus IDS | --device cpu]
    python -m dauerfeuer.launch main-grid --out OUT [--data-root DIR] [--gpus IDS | --device cpu]
                                          [--accept-pilot-blockers] [--accept-calibration] [--explorative]
                                          [--accept-other-gpu-type]
    python -m dauerfeuer.launch archive   --out OUT [--data-root DIR]

The launcher computes nothing itself: it runs commands of ``python -m dauerfeuer.cli``, each in a
process of its own, and reads their result files for its summaries.  Every command of the CLI
skips finished work, so each subcommand is simply started again after an interruption.  Its own
output is German; the output of every command is appended to ``OUT/launch/<chain>.log`` behind
a header line naming time, chain, GPUs and command line.  A line is printed when a command
starts and when it ends (with its duration; a failed one with the last lines of its log), and
every :attr:`Runtime.interval` seconds a line naming the running commands and their durations.

``upstream`` (die Vorstufen; docs/praeregistrierung.md, sections 10 and 11):

1. ``prepare-data`` of the calibration, the main and the characterisation config, one after the
   other, in processes that see no GPU; a pool that two configs share is built by the first and
   reused by the second, and two processes never build a pool at once.
2. Three chains, each command in a process of its own pinned to the chain's GPU, the chains in
   parallel on different GPUs; with fewer GPUs they queue in this order, with one GPU they run
   one after the other:

       kalibrierung       bench, pilot, run-all, report     (calibration config)
       pilot              bench, pilot                      (main config)
       charakterisierung  characterize                      (characterisation config)

   A chain stops at its first failing command, the other chains go on; the report of
   ``kalibrierung`` runs also after a failure in its chain (it records a pending or failed
   calibration; notebook 02 does the same).  A chain whose ``prepare-data`` failed does not start.
   Once the main grid has begun (:func:`begun`), ``bench`` of the main config is skipped: the
   decision on cuts is taken once, before its first step (section 12), and the measurement it
   rests on stays.
3. A summary: per chain the commands that ran, failed, were skipped or did not run; the gate of
   the main grid's pilot (its ``pilot_choice.json``); the calibration
   (``train.calibration_blockers`` of the main config); the projection of section 12
   (:class:`Projection`), the GPU it was measured on and whether it lies above
   :data:`CUT_THRESHOLD_HOURS` (for a main grid that has begun only as information:
   :func:`stored_projection`).

Exit code 0 if no command failed, 1 otherwise.  Blockers of the gates are no failures: the
guards of the notebooks (and ``run-all`` itself) decide on them.

``main-grid`` (das Hauptraster):

1. Before any work it refuses (exit code 2) if the preregistration is not frozen in this code
   state (:func:`prereg_problem`, the check of notebook 04; skipped only with ``--device cpu`` and
   a main config other than the default, for smoke runs) or the GPUs differ in type.  Then it
   asks whether the main grid has begun (:func:`begun`: its run directory holds anything besides
   ``session.PRE_TRAINING_FILES`` and the comparison and report, which ``dauerfeuer compare`` and
   ``dauerfeuer report`` write at any time, e.g. from notebook 05 before the first step; with
   those alone it says that ``session.record_config`` takes a cut only once they are removed).

   Not begun -- the decision on cuts of section 12, taken here, before the first step: if the
   main config's ``bench.json`` is missing, unreadable, from another GPU type or from another
   version of the config (:func:`bench_problem`; e.g. measured before the cut of section 12), it
   builds the token pool and reruns ``bench`` pinned to the first GPU, and uses the new
   projection.  It then refuses if the projection lies above the threshold: section 12 then
   requires the cut of the ranks 2 and 4 in the main config before the first step (the launcher
   never edits a config).  Otherwise it records the projection with the ``bench.json`` it rests
   on in :func:`decision_path` (``OUT/launch/``, never the run directory), rewritten at every
   start until the main grid has begun.

   Begun -- a resume: the decision has been taken, so it neither measures again nor applies the
   threshold, and prints the stored projection as information (:func:`stored_projection`).  It
   refuses GPUs of another type than the main grid has run on (the provenance of its result
   files, :func:`gpus_of_results`, and the type in :func:`decision_path`; where neither names
   one, the GPU of ``bench.json``; section 12: one GPU type for every run of the main grid and
   its baselines) unless ``--accept-other-gpu-type`` records Erik's decision to go on anyway.
2. ``prepare-data`` of every config it runs, one after the other as in ``upstream``, so that the
   parallel commands below never build a pool at once.
3. ``run-all --config <main> --gpus <G_main>`` with the acceptance flags given, in a process that
   is not pinned: its fan-out pins the seeds, after computing the native baselines once.
   ``G_main`` = the first ``min(n_seeds, n_GPUs)`` GPUs.  With ``--explorative``, the chains of
   notebook 06 (``run-all`` of the checkpoint config for each of :data:`CHECKPOINT_REVISIONS`,
   stopping at the first failure) and notebook 07 (``run-all`` of the Arm-2 config of Qwen3)
   run on the GPUs outside ``G_main`` as they become free and, when none is, on the GPUs of
   ``G_main`` once ``run-all`` has ended, each pinned to one GPU; a chain whose pilot gate has
   blockers (or whose pilot choice is missing or incomplete) is skipped with a line saying so;
   no acceptance flag is passed to them (exploratory).
4. ``report --config <main>`` once more after everything (it then sees every product, e.g. the
   characterisation), and a summary: the verdict of ``report/summary.json``, the path of
   ``report/bericht.md``, the failed commands.  The report runs only if ``run-all`` succeeded or
   the main grid has begun: a report directory in the run directory of a main grid that never
   started would make ``session.record_config`` refuse a cut, other seeds or another switch of
   the decision rule that sections 12 and 13 still allow before the first step.

Exit code 0 if ``run-all`` and the final report succeeded, 1 otherwise, 2 for a refusal.  The
main grid never runs in parallel with the calibration: section 10 needs the calibration report
before its first training step, and ``upstream`` and ``main-grid`` are separate subcommands.

``archive`` (sichern) writes ``OUT/sicherung/dauerfeuer_<UTC time>.tar.gz`` with every file under
``OUT/runs/`` and ``OUT/launch/`` except training checkpoints (``*.ckpt.pt`` and the temporary
files of an interrupted save), and weights are kept (stage 2 of the brief needs them).  Of the
token pools (``OUT/data/``, the data root) only the manifest, the evaluation documents and the
held-out stream of each pool go in (``POOL_KEPT_FILES``, a few MB; an analysis of the weights on the
evaluation documents needs them), under ``pools_ohne_training/<pool>/`` and not under the pool's own
path, so that an unpacked archive never holds a pool whose manifest marks it complete without its
training tokens; the training tokens are left out.  It prints size and SHA-256 and writes the
SHA-256 next to the archive (``<archive>.sha256``, in the format of ``sha256sum``).

GPUs (:func:`discover_gpus`).  ``--gpus`` names GPUs by index (as nvidia-smi counts them) or by
UUID; without it the entries of ``CUDA_VISIBLE_DEVICES`` if that is set, else every GPU
nvidia-smi lists.  MIG devices and GPUs in MIG mode are refused, and so are GPUs of different
names: every subcommand that uses GPUs checks this before any work.  A command on one GPU runs
with ``CUDA_VISIBLE_DEVICES=<that GPU>`` (replacing the inherited value) and ``--device cuda``,
as the CLI pins the processes of its seeds; every command that uses a GPU also gets
``CUDA_DEVICE_ORDER=PCI_BUS_ID``, so that an index means the GPU to which nvidia-smi gives it.
Commands without GPU work (``prepare-data``, the final report) see no GPU.  ``--device cpu`` is the
CPU mode for tests and smoke runs: no GPU is queried or pinned, the chains run one after the
other, and every command gets ``--device cpu``.

An interruption (Ctrl-C, SIGTERM, SIGHUP) stops every running command together with the
processes it started (each command runs in a process group of its own): SIGTERM to all of them
at once, SIGKILL to what still runs after :data:`STOP_GRACE_S` seconds or at a second
interruption.  Then the launcher exits with code 130, so that no command goes on unseen and a
restart never runs one twice.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import re
import shlex
import signal
import subprocess
import sys
import tarfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol

from .config import ExperimentCfg, load_config
from .paths import DATA_ROOT_ENV, RunPaths
from .utils import as_float, read_json, sha256_file, write_json

# docs/praeregistrierung.md, section 12 ("Rechenbudget und Kürzungen"): the ranks 2 and 4 are cut
# before the first step of the main grid when the projection lies above this many hours -- hours on
# the GPU of the main grid (which runs on one GPU type), summed over the planned seeds, however
# many GPUs run in parallel: hours_phase1_per_seed + hours_phase2_per_seed of `dauerfeuer bench`,
# times the number of seeds (:class:`Projection`).
CUT_THRESHOLD_HOURS = 48.0
CUT_RANKS = (2, 4)  # the ranks section 12 cuts (path arms and capacity controls)

STATUS_INTERVAL_S = 600.0  # a line naming the running commands every ten minutes
POLL_S = 5.0  # how often running commands are polled
TAIL_LINES = 15  # lines of its log printed for a failed command
STOP_GRACE_S = 30.0  # after SIGTERM, how long a stopped command may take before SIGKILL

DEFAULT_CONFIGS = {"calibration": "configs/qwen3_calibration.yaml", "main": "configs/pythia410m_core.yaml",
                   "characterize": "configs/pythia410m_characterize.yaml"}
CHECKPOINTS_CONFIG = "configs/pythia410m_checkpoints.yaml"  # notebook 06
CHECKPOINT_REVISIONS = ("step4000", "step16000", "step64000")  # notebook 06
QWEN_ARM2_CONFIG = "configs/qwen3_arm2.yaml"  # notebook 07

# the repository of this code: the preregistration whose hash main-grid checks (as utils.prereg_sha256)
REPO_ROOT = Path(__file__).resolve().parent.parent

GPU_INDEX = re.compile(r"0|[1-9][0-9]*")
GPU_UUID = re.compile(r"GPU-[0-9A-Za-z][0-9A-Za-z-]*")
SMI_GPUS = ["--query-gpu=index,uuid,name", "--format=csv,noheader"]
SMI_MIG = ["--query-gpu=index,mig.mode.current", "--format=csv,noheader"]

# how a command uses GPUs (:class:`Step`)
PINNED = "pinned"  # on the one GPU of its chain: CUDA_VISIBLE_DEVICES=<GPU>, --device cuda
FAN_OUT = "fan-out"  # run-all --gpus: not pinned, its own fan-out pins the seeds
NO_GPU = "no-gpu"  # sees no GPU (CUDA_VISIBLE_DEVICES empty)


class Refusal(Exception):
    """A reason, in German, not to start (exit code 2)."""


# --------------------------------------------------------------------------- processes
class Process(Protocol):
    def poll(self) -> int | None:
        """The exit code once the command has ended, else None."""

    def send(self, sig: int) -> None:
        """Send ``sig`` to the command and every process it started."""


class _Child:
    """A started command: its process (leader of a process group of its own) and its log file."""

    def __init__(self, proc: subprocess.Popen, handle) -> None:
        self.proc, self.handle = proc, handle

    def poll(self) -> int | None:
        code = self.proc.poll()
        if code is not None and not self.handle.closed:
            self.handle.close()
        return code

    def send(self, sig: int) -> None:
        if self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, sig)
            except ProcessLookupError:
                pass


def start_process(argv: list[str], env: dict[str, str], logfile: Path) -> Process:
    """Start ``argv`` with the environment ``env`` in a process group of its own (so that
    :meth:`_Child.send` also reaches the processes it starts, e.g. the seeds of ``run-all
    --gpus``), its output appended to ``logfile``."""
    handle = open(logfile, "a", encoding="utf-8")
    try:
        proc = subprocess.Popen(argv, env=env, stdout=handle, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                start_new_session=True)
    except BaseException:
        handle.close()
        raise
    return _Child(proc, handle)


def run_nvidia_smi(args: list[str]) -> str:
    """The output of ``nvidia-smi <args>``; ``RuntimeError`` (German) if it is missing or fails."""
    try:
        res = subprocess.run(["nvidia-smi", *args], capture_output=True, text=True, timeout=120)
    except FileNotFoundError as err:
        raise RuntimeError("nvidia-smi ist nicht installiert") from err
    except subprocess.TimeoutExpired as err:
        raise RuntimeError("nvidia-smi hat nicht geantwortet") from err
    if res.returncode != 0:
        raise RuntimeError(f"nvidia-smi {' '.join(args)} endete mit Code {res.returncode}: "
                           f"{(res.stderr or res.stdout).strip()}")
    return res.stdout


@dataclass
class Runtime:
    """What the launcher does to the outside world, injectable for tests: start a command, ask
    nvidia-smi, read the clocks (``clock`` for durations, ``now`` for time stamps), wait, and every
    how many seconds it names the running commands (``interval``)."""

    start: Callable[[list[str], dict[str, str], Path], Process] = start_process
    nvidia_smi: Callable[[list[str]], str] = run_nvidia_smi
    clock: Callable[[], float] = time.monotonic
    now: Callable[[], float] = time.time
    sleep: Callable[[float], None] = time.sleep
    interval: float = STATUS_INTERVAL_S


def say(rt: Runtime, text: str) -> None:
    print(f"[{time.strftime('%H:%M:%S', time.localtime(rt.now()))}] {text}", flush=True)


def duration(seconds: float) -> str:
    """A duration for the reader, rounded to the second: "42 s", "3 min 07 s", "2 h 05 min"
    (from one hour on without seconds)."""
    s = int(round(max(seconds, 0.0)))
    hours, rest = divmod(s, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours} h {minutes:02d} min"
    if minutes:
        return f"{minutes} min {secs:02d} s"
    return f"{secs} s"


def number(x: float, decimals: int = 2) -> str:
    """``x`` with ``decimals`` decimals and a decimal comma."""
    return f"{x:.{decimals}f}".replace(".", ",")


# --------------------------------------------------------------------------- GPUs
@dataclass(frozen=True)
class Gpu:
    """One GPU: ``ident`` as given (index or UUID; the ``CUDA_VISIBLE_DEVICES`` of a pinned
    command and an entry of ``run-all --gpus``) and what nvidia-smi says about it."""

    ident: str
    index: int
    uuid: str
    name: str


def _listed_gpus(rt: Runtime) -> list[Gpu]:
    """Every GPU nvidia-smi lists (``nvidia-smi --query-gpu=index,uuid,name``), ``ident`` its index."""
    try:
        text = rt.nvidia_smi(SMI_GPUS)
    except RuntimeError as err:
        raise Refusal(f"Die GPUs lassen sich nicht abfragen ({err}). Ohne GPU nur mit --device cpu.") from err
    gpus = []
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",", 2)]
        if len(parts) != 3 or not GPU_INDEX.fullmatch(parts[0]):
            raise Refusal(f"Unerwartete Zeile von nvidia-smi {' '.join(SMI_GPUS)}: {line!r}")
        gpus.append(Gpu(ident=parts[0], index=int(parts[0]), uuid=parts[1], name=parts[2]))
    return gpus


def _mig_enabled(rt: Runtime) -> set[int]:
    """The indices of the GPUs in MIG mode (``mig.mode.current`` "Enabled"); none if nvidia-smi
    cannot say (a driver older than MIG)."""
    try:
        text = rt.nvidia_smi(SMI_MIG)
    except RuntimeError:
        return set()
    enabled = set()
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",", 1)]
        if len(parts) == 2 and GPU_INDEX.fullmatch(parts[0]) and parts[1].lower() == "enabled":
            enabled.add(int(parts[0]))
    return enabled


def discover_gpus(given: str | None, rt: Runtime) -> list[Gpu]:
    """The GPUs a subcommand uses, in the order given: ``--gpus`` (``given``) if given, else the
    entries of ``CUDA_VISIBLE_DEVICES`` if that is set, else every GPU nvidia-smi lists.  An entry
    is a GPU index as nvidia-smi counts them (decimal, without sign or leading zero) or a GPU UUID
    as nvidia-smi prints it (``GPU-...``; a unique beginning of one is enough, as for CUDA).
    :class:`Refusal` before any work for an empty list or entry, an entry of another form, a MIG
    device (``MIG-...``), indices mixed with UUIDs, an entry that names no GPU nvidia-smi lists or
    more than one, a GPU named twice, and a GPU in MIG mode.  Whether the GPUs a subcommand uses are
    of one type is :func:`one_gpu_type`."""
    if given is not None:
        source, text = "--gpus", given
    elif "CUDA_VISIBLE_DEVICES" in os.environ:
        source, text = "CUDA_VISIBLE_DEVICES", os.environ["CUDA_VISIBLE_DEVICES"]
    else:
        source, text = "nvidia-smi", None
    entries: list[str] = []
    if text is not None:
        entries = [t.strip() for t in text.split(",")]
        if not any(entries):
            raise Refusal(f"{source}={text!r} nennt keine GPU: GPUs mit --gpus angeben (Indizes oder UUIDs, durch "
                          "Kommas getrennt) oder --device cpu.")
        if not all(entries):
            raise Refusal(f"{source}={text!r} hat einen leeren Eintrag.")
        mig = [e for e in entries if e.upper().startswith("MIG-")]
        if mig:
            raise Refusal(f"{source}={text!r} nennt MIG-Geräte {mig}: Der Launcher verteilt nur ganze GPUs.")
        other = [e for e in entries if not (GPU_INDEX.fullmatch(e) or GPU_UUID.fullmatch(e))]
        if other:
            raise Refusal(f"{source}={text!r}: {other} sind weder GPU-Indizes (0, 1, 2, ...) noch GPU-UUIDs "
                          "(GPU-..., wie nvidia-smi -L sie zeigt).")
        uuids = [e for e in entries if GPU_UUID.fullmatch(e)]
        if uuids and len(uuids) < len(entries):
            raise Refusal(f"{source}={text!r} mischt Indizes und UUIDs: die GPUs auf eine Art nennen.")
    listed = _listed_gpus(rt)
    if not listed:
        raise Refusal("nvidia-smi listet keine GPU. Ohne GPU nur mit --device cpu.")
    if text is None:
        gpus = listed
    else:
        gpus = []
        for entry in entries:
            found = ([g for g in listed if g.index == int(entry)] if GPU_INDEX.fullmatch(entry)
                     else [g for g in listed if g.uuid.lower().startswith(entry.lower())])
            if len(found) != 1:
                known = ", ".join(f"{g.index} {g.uuid}" for g in listed)
                raise Refusal(f"{source}: {entry!r} bezeichnet {'keine' if not found else 'mehr als eine'} GPU "
                              f"(nvidia-smi listet: {known}).")
            gpus.append(Gpu(ident=entry, index=found[0].index, uuid=found[0].uuid, name=found[0].name))
        indices = [g.index for g in gpus]
        twice = sorted({i for i in indices if indices.count(i) > 1})
        if twice:
            raise Refusal(f"{source}={text!r} nennt die GPUs {twice} (Indizes nach nvidia-smi) mehr als einmal: "
                          "höchstens ein Befehl je GPU.")
    in_mig = sorted(_mig_enabled(rt) & {g.index for g in gpus})
    if in_mig:
        raise Refusal(f"Die GPUs {in_mig} sind im MIG-Modus: Der Launcher verteilt nur ganze GPUs.")
    return gpus


def one_gpu_type(gpus: list[Gpu]) -> None:
    """:class:`Refusal` listing every GPU with its name unless the GPUs ``gpus`` (those a
    subcommand uses) all have the same name in nvidia-smi."""
    if len({g.name for g in gpus}) > 1:
        listing = ", ".join(f"GPU {g.ident}: {g.name}" for g in gpus)
        raise Refusal(f"Die GPUs sind nicht vom selben Typ ({listing}). Das Hauptraster läuft auf einem GPU-Typ "
                      "(Abschnitt 12 der Präregistrierung); mit --gpus GPUs eines Typs wählen.")


def same_gpu_type(device: object, gpu_type: str) -> bool:
    """Whether the device name of a result file (``device`` of ``bench.json``, from
    ``torch.cuda.get_device_name``, or "cpu") is ``gpu_type`` (nvidia-smi's name, or "cpu"):
    equal up to letter case and runs of white space."""
    return isinstance(device, str) and " ".join(device.split()).casefold() == " ".join(gpu_type.split()).casefold()


# --------------------------------------------------------------------------- reading result files
def prereg_problem(root: Path) -> str | None:
    """Why the preregistration is not frozen in the code state at ``root`` (the check of the guard
    of notebook 04): ``docs/praeregistrierung.sha256`` is missing, or its first token is not the
    SHA-256 of ``docs/praeregistrierung.md``.  None if it is frozen."""
    hash_file, text = root / "docs" / "praeregistrierung.sha256", root / "docs" / "praeregistrierung.md"
    if not hash_file.exists():
        return (f"{hash_file} fehlt: Die Präregistrierung ist in diesem Code-Stand nicht festgeschrieben. Das "
                "Hauptraster startet erst von einem Stand, der ihren Hash enthält.")
    if not text.exists():
        return f"{text} fehlt."
    tokens = hash_file.read_text(encoding="utf-8").split()
    actual = hashlib.sha256(text.read_bytes()).hexdigest()
    if not tokens or tokens[0] != actual:
        return (f"Die Präregistrierung weicht vom festgehaltenen Hash ab ({hash_file}: "
                f"{tokens[0] if tokens else 'leer'}; SHA-256 von {text}: {actual}).")
    return None


def pilot_gate(out: str, experiment: str) -> tuple[bool, str]:
    """``(clear, text)`` of the gate in ``pilot_choice.json`` of ``experiment``: clear only for a
    complete choice (``complete`` true, nothing pending) whose gate is clear; the text says
    "frei", names the blockers, what is pending, or that the file is missing."""
    path = RunPaths.make(out, experiment).pilot_choice_json
    if not path.exists():
        return False, f"keine Wahl des Piloten ({path} fehlt)"
    try:
        choice = read_json(path)
    except ValueError:
        return False, f"{path} ist nicht lesbar"
    gate = choice.get("gate") or {}
    pending = gate.get("pending")
    if choice.get("complete") is not True or pending != []:
        return False, f"Wahl des Piloten unvollständig (ausstehend: {'; '.join(map(str, pending or [])) or '?'})"
    if gate.get("clear") is True:
        return True, "frei"
    return False, "Blocker: " + " | ".join(str(b) for b in gate.get("blockers") or ["(keine genannt)"])


@dataclass(frozen=True)
class Projection:
    """The projection of section 12 from the main grid's ``bench.json``: ``hours_per_seed`` =
    ``hours_phase1_per_seed + hours_phase2_per_seed`` (bench measures them with the arms the
    config plans for its first seed), times ``n_seeds``, the number of seeds the config plans;
    hours on ``device``, the GPU bench ran on."""

    hours_per_seed: float
    n_seeds: int
    device: str

    @property
    def hours(self) -> float:
        return self.hours_per_seed * self.n_seeds

    @property
    def above(self) -> bool:
        """Above :data:`CUT_THRESHOLD_HOURS` (strictly: exactly 48 hours are not above it)."""
        return self.hours > CUT_THRESHOLD_HOURS

    def decimals(self) -> int:
        """How many decimals :meth:`text` shows for both numbers: the fewest from two on with which
        the hours per seed as shown, times the number of seeds, give the total as shown (at most
        six), and with which a total that is not exactly the threshold does not read as the
        threshold (as many as that takes).  0.014189 h x 2 shows as "0,014 h = 0,028 Stunden",
        16.0014 h x 3 as "16,0014 h = 48,0042 Stunden" (above), 16.5 h x 3 as "16,50 h = 49,50"."""
        d = 2
        while d < 17:
            shown = float(f"{self.hours_per_seed:.{d}f}")
            multiplies = f"{shown * self.n_seeds:.{d}f}" == f"{self.hours:.{d}f}"
            reads_as_threshold = (self.hours != CUT_THRESHOLD_HOURS
                                  and f"{self.hours:.{d}f}" == f"{CUT_THRESHOLD_HOURS:.{d}f}")
            if not reads_as_threshold and (multiplies or d >= 6):
                break
            d += 1
        return d

    def text(self) -> str:
        """"<n> Seeds × <hours per seed> h = <total> Stunden auf <device>; [nicht ]über der
        Schwelle von 48 Stunden", the numbers with :meth:`decimals` decimals."""
        d = self.decimals()
        seeds = f"{self.n_seeds} Seed{'' if self.n_seeds == 1 else 's'}"
        return (f"{seeds} × {number(self.hours_per_seed, d)} h = {number(self.hours, d)} Stunden auf {self.device}; "
                f"{'über' if self.above else 'nicht über'} der Schwelle von {CUT_THRESHOLD_HOURS:g} Stunden")

    def line(self) -> str:
        return f"Hochrechnung (Abschnitt 12): {self.text()}"


def read_bench(cfg: ExperimentCfg, out: str) -> tuple[dict | None, str | None]:
    """``(bench.json of cfg, None)``, or ``(None, why it is not usable)``: missing, unreadable, or
    without finite, non-negative ``hours_phase1_per_seed`` and ``hours_phase2_per_seed``."""
    path = RunPaths.make(out, cfg.name).bench_json
    if not path.exists():
        return None, f"{path} fehlt"
    try:
        bench = read_json(path)
        hours = [as_float(bench[k]) for k in ("hours_phase1_per_seed", "hours_phase2_per_seed")]
    except (ValueError, KeyError, TypeError):
        return None, f"{path} ist nicht lesbar oder hat keine Stundenwerte"
    if not all(math.isfinite(h) and h >= 0 for h in hours):
        return None, f"{path} hat keine endlichen, nicht negativen Stundenwerte"
    return bench, None


def projection(cfg: ExperimentCfg, bench: dict) -> Projection:
    return Projection(hours_per_seed=as_float(bench["hours_phase1_per_seed"]) + as_float(bench["hours_phase2_per_seed"]),
                      n_seeds=len(cfg.seeds), device=str(bench.get("device")))


def bench_problem(cfg: ExperimentCfg, out: str, gpu_type: str | None) -> str | None:
    """Why ``bench.json`` of ``cfg`` does not give the projection of section 12 for this run
    (:func:`read_bench`), or was measured on another GPU type than ``gpu_type`` (skipped for
    None) or with another version of the config (its ``config_sha256``, e.g. before the cut of
    the ranks 2 and 4); None if it does."""
    from .session import config_sha

    bench, problem = read_bench(cfg, out)
    if problem is not None:
        return problem
    if gpu_type is not None and not same_gpu_type(bench.get("device"), gpu_type):
        return f"gemessen auf {bench.get('device')!r}, nicht auf {gpu_type}"
    if bench.get("config_sha256") != config_sha(cfg):
        return "gemessen mit einer anderen Fassung der Config (etwa vor der Kürzung nach Abschnitt 12)"
    return None


def cut_text(cfg: ExperimentCfg) -> str:
    """What section 12 asks for when the projection lies above the threshold."""
    arms = [roles.get(r) for roles in (cfg.design.path, cfg.design.capacity) for r in CUT_RANKS if roles.get(r)]
    if not arms:
        return ("Die Ränge 2 und 4 sind schon gekürzt; reicht das nicht, entscheidet nach Abschnitt 12 Erik. Der "
                "Launcher startet das Hauptraster in diesem Fall nicht.")
    return (f"Abschnitt 12 verlangt dann vor dem ersten Schritt die Kürzung der Ränge 2 und 4 ({', '.join(arms)}) in "
            "der Config des Hauptrasters; der Launcher ändert keine Config. Die Kürzung gehört als Commit ins Repo (im "
            "Notebook über REF geholt; eine Änderung nur im Klon vermerkt jede Ergebnisdatei als „+dirty“) und mit "
            "Vermerk in den Nachtrag (Abschnitt 12).")


# what ``dauerfeuer compare`` and ``dauerfeuer report`` write into a run directory: both run at any
# time, also before the first step of the main grid (notebook 05 runs them)
ANALYSIS_ONLY = ("compare", "report")


def begun(cfg: ExperimentCfg, out: str) -> list[str]:
    """The entries of the run directory of ``cfg`` other than ``session.PRE_TRAINING_FILES`` (the
    config, the adapter self-check, ``bench.json`` and the pilot's choice) and
    :data:`ANALYSIS_ONLY`, sorted: empty while the main grid has not begun (docs/praeregistrierung.md,
    section 12: "Über Kürzungen wird einmal entschieden: nach dauerfeuer bench, vor dem ersten
    Schritt des Hauptrasters"; a later cut is a deviation).  ``session.record_config`` refuses a
    cut, other seeds or another switch of the decision rule once the directory holds anything
    besides ``PRE_TRAINING_FILES``, also a comparison or report made before the first step
    (:func:`early_analysis`)."""
    from .session import PRE_TRAINING_FILES

    root = RunPaths.make(out, cfg.name).root
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir() if p.name not in PRE_TRAINING_FILES + ANALYSIS_ONLY)


def early_analysis(cfg: ExperimentCfg, out: str) -> str | None:
    """For a main grid ``cfg`` that has not begun (:func:`begun`) but whose run directory holds
    entries of :data:`ANALYSIS_ONLY`: a sentence saying that ``session.record_config`` takes a
    cut, other seeds or another switch of the decision rule only once they are removed (the
    decision of section 12 is still due: no step has run).  None otherwise."""
    root = RunPaths.make(out, cfg.name).root
    found = [f"{name}/" for name in ANALYSIS_ONLY if (root / name).exists()]
    if not found or begun(cfg, out):
        return None
    return (f"Im Laufverzeichnis {root} liegen {', '.join(found)} aus dauerfeuer compare oder report vor dem ersten "
            "Schritt (etwa aus Notebook 05): Das Hauptraster hat nicht begonnen, aber session.record_config nimmt eine "
            "Kürzung, andere Seeds oder eine andere Schaltung der Entscheidungsregel erst an, wenn sie entfernt sind; "
            "nach dem Hauptraster entstehen sie neu.")


# directories of a run directory whose result files need not have run on the GPU of the main grid:
# the report and the comparison may run without GPU; logs/ holds the logs of run-all --gpus
NOT_GPU_RESULTS = ("report", "compare", "logs")


def gpu_of_result(doc: object) -> str | None:
    """The GPU type a result file records in its ``provenance`` (``utils.provenance``, which
    ``Session.stamp`` writes into every result file): "CPU" where ``cuda`` is false (the process
    had no CUDA), else ``gpu`` (the name of the process's CUDA device 0) with runs of white space
    as one space; None without a provenance or without a GPU name in it."""
    prov = doc.get("provenance") if isinstance(doc, dict) else None
    if not isinstance(prov, dict):
        return None
    if prov.get("cuda") is False:
        return "CPU"
    gpu = prov.get("gpu")
    if not isinstance(gpu, str) or not gpu.split():
        return None
    return " ".join(gpu.split())


def gpus_of_results(cfg: ExperimentCfg, out: str) -> dict[str, list[str]]:
    """The GPU types the main grid ``cfg`` has run on (:func:`gpu_of_result`), each with the
    result files that record it (paths relative to the run directory, sorted): every JSON file
    under the run directory except ``session.PRE_TRAINING_FILES`` at its top (they come before
    the first step) and the files under :data:`NOT_GPU_RESULTS`; a file that is not readable or
    records no GPU is left out."""
    from .session import PRE_TRAINING_FILES

    root = RunPaths.make(out, cfg.name).root
    types: dict[str, list[str]] = {}
    for path in sorted(root.rglob("*.json")) if root.is_dir() else []:
        rel = path.relative_to(root)
        if (len(rel.parts) == 1 and rel.name in PRE_TRAINING_FILES) or rel.parts[0] in NOT_GPU_RESULTS:
            continue
        try:
            gpu = gpu_of_result(read_json(path))
        except (OSError, ValueError):
            continue
        if gpu is not None:
            types.setdefault(gpu, []).append(rel.as_posix())
    return types


def decision_path(out: str, experiment: str) -> Path:
    """Where ``main-grid`` records the projection on which the decision on cuts rests:
    ``OUT/launch/hochrechnung_<experiment>.json``, outside the run directory, whose entries decide
    whether the main grid has begun (:func:`begun`)."""
    return Path(out) / "launch" / f"hochrechnung_{experiment}.json"


def record_decision(cfg: ExperimentCfg, config_path: str, out: str, bench: dict, proj: Projection,
                    gpu_type: str, rt: Runtime) -> Path:
    """Write :func:`decision_path` for a main grid that has not begun and whose projection
    ``proj`` (from ``bench``, its ``bench.json``) does not lie above the threshold: ``experiment``,
    ``config`` (the path given), ``config_sha256``, ``time_utc`` (ISO 8601), ``gpu_type`` (the
    name nvidia-smi gives the GPUs of this start, "cpu" in CPU mode), ``threshold_hours``,
    ``hours_per_seed``, ``n_seeds``, ``hours``, ``above``, ``device`` (the GPU bench ran on) and
    ``bench`` (the content of ``bench.json``).  Returns its path."""
    from .session import config_sha

    path = decision_path(out, cfg.name)
    write_json(path, {"experiment": cfg.name, "config": config_path, "config_sha256": config_sha(cfg),
                      "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(rt.now())), "gpu_type": gpu_type,
                      "threshold_hours": CUT_THRESHOLD_HOURS, "hours_per_seed": proj.hours_per_seed,
                      "n_seeds": proj.n_seeds, "hours": proj.hours, "above": proj.above, "device": proj.device,
                      "bench": bench})
    return path


def read_decision(cfg: ExperimentCfg, out: str) -> tuple[dict | None, str | None]:
    """``(record, None)`` of :func:`decision_path` for ``cfg``, or ``(None, why there is none)``:
    missing, unreadable, of another experiment, or without finite hours per seed, a positive
    number of seeds and a device."""
    path = decision_path(out, cfg.name)
    if not path.exists():
        return None, f"{path} fehlt"
    try:
        record = read_json(path)
        hours, n_seeds = as_float(record["hours_per_seed"]), record["n_seeds"]
        usable = (record.get("experiment") == cfg.name and math.isfinite(hours) and hours >= 0
                  and isinstance(n_seeds, int) and n_seeds > 0 and isinstance(record.get("device"), str))
    except (ValueError, KeyError, TypeError, AttributeError):
        usable = False
    return (record, None) if usable else (None, f"{path} ist nicht lesbar")


def stored_projection(cfg: ExperimentCfg, out: str) -> str:
    """The projection on which the decision on cuts rested, as a line for a main grid that has
    begun: from :func:`decision_path` (written by ``main-grid`` before the first step) if it holds
    one for ``cfg``, with a note if the config has changed since; else from ``bench.json``, with a
    note that it may have been measured after the first step; else "keine" with the reasons."""
    from .session import config_sha

    record, why = read_decision(cfg, out)
    if record is not None:
        proj = Projection(hours_per_seed=as_float(record["hours_per_seed"]), n_seeds=record["n_seeds"],
                          device=record["device"])
        changed = "" if record.get("config_sha256") == config_sha(cfg) else " (die Config hat sich seitdem geändert)"
        return (f"Hochrechnung vor dem ersten Schritt ({record.get('time_utc')}, {decision_path(out, cfg.name)}): "
                f"{proj.text()}{changed}")
    bench, problem = read_bench(cfg, out)
    if bench is None:
        return f"Hochrechnung: keine ({why}; {problem})"
    return (f"Hochrechnung aus bench.json ({why}; bench.json kann nach dem ersten Schritt neu gemessen sein): "
            f"{projection(cfg, bench).text()}")


def check_resume(cfg: ExperimentCfg, out: str, entries: list[str], gpu_type: str, accept_other: bool,
                 rt: Runtime) -> None:
    """For a main grid that has begun (``entries``: :func:`begun`): say so, with the stored
    projection (:func:`stored_projection`) as information only -- section 12 decides on cuts once,
    before the first step, so nothing is measured again and no threshold applies.  Then
    :class:`Refusal` if ``gpu_type`` (the GPUs of this start) differs from a type the main grid has
    run on, by its result files (:func:`gpus_of_results`) and the record of :func:`decision_path`,
    or, where neither names a GPU, by ``bench.json`` (measured before the first step, unless
    measured again since) -- section 12: "Alle Läufe des Hauptrasters samt Baselines laufen auf
    GPUs eines Typs" -- unless ``accept_other`` (``--accept-other-gpu-type``, Erik's decision to go
    on on this type; then a line says that section 12 puts a caveat next to the verdict)."""
    shown = ", ".join(entries[:5]) + (", ..." if len(entries) > 5 else "")
    say(rt, f"Das Hauptraster hat schon begonnen ({shown}): Über Kürzungen ist vor seinem ersten Schritt entschieden "
            "(Abschnitt 12); der Durchsatz wird nicht neu gemessen, die Schwelle gilt nicht mehr.")
    say(rt, f"{stored_projection(cfg, out)} (zur Information)")
    seen = gpus_of_results(cfg, out)
    record, _ = read_decision(cfg, out)
    if record is not None and isinstance(record.get("gpu_type"), str):
        seen.setdefault(record["gpu_type"], []).append(str(decision_path(out, cfg.name)))
    bench, _ = read_bench(cfg, out)
    if not seen and bench is not None and isinstance(bench.get("device"), str):
        seen[bench["device"]] = [RunPaths.make(out, cfg.name).bench_json.name]
    other = {gpu: files for gpu, files in seen.items() if not same_gpu_type(gpu, gpu_type)}
    if not other:
        return
    listing = "; ".join(f"{gpu} ({', '.join(files[:3])}{', ...' if len(files) > 3 else ''})"
                        for gpu, files in sorted(other.items()))
    if not accept_other:
        raise Refusal(f"Das Hauptraster lief bisher auf einem anderen GPU-Typ: {listing}; diese GPUs: {gpu_type}. "
                      "Abschnitt 12: Alle Läufe des Hauptrasters samt Baselines laufen auf GPUs eines Typs; laufen Teile "
                      "auf einem anderen Typ, steht das als Vorbehalt neben dem Urteil. Auf GPUs jenes Typs fortsetzen, "
                      "oder, wenn Erik das Fortsetzen auf diesem Typ entscheidet, mit --accept-other-gpu-type (mit "
                      "Vermerk im Nachtrag).")
    say(rt, f"Hinweis: Das Hauptraster lief bisher auf {listing} und geht auf {gpu_type} weiter "
            "(--accept-other-gpu-type): nach Abschnitt 12 ein Vorbehalt neben dem Urteil.")


def verdict_line(cfg: ExperimentCfg, out: str) -> str:
    """The verdict of ``report/summary.json`` of ``cfg`` (``analysis.verdict_label`` with its
    reasons), or why there is none."""
    path = RunPaths.make(out, cfg.name).report_dir / "summary.json"
    if not path.exists():
        return f"Urteil: keines ({path} fehlt)"
    try:
        analysis = read_json(path).get("analysis")
    except (ValueError, AttributeError):
        return f"Urteil: keines ({path} ist nicht lesbar)"
    if not analysis:
        return "Urteil: keines (der Bericht wendet die Entscheidungsregel nicht an)"
    reasons = "; ".join(str(r) for r in analysis.get("reasons") or [])
    return f"Urteil: {analysis.get('verdict_label') or analysis.get('verdict')}" + (f" ({reasons})" if reasons else "")


# --------------------------------------------------------------------------- commands and chains
@dataclass
class Step:
    """One command of the CLI: ``args`` without ``--out``, ``--data-root`` and ``--device``,
    which :class:`Launcher` adds; ``mode`` how it uses GPUs (:data:`PINNED`, :data:`FAN_OUT`,
    :data:`NO_GPU`); ``always``: it runs also after a failed command of its chain; ``skip``: why
    it does not run (the rest of its chain runs)."""

    label: str
    args: list[str]
    mode: str = PINNED
    always: bool = False
    skip: str | None = None
    code: int | None = None  # exit code once it ran
    seconds: float | None = None

    def status(self) -> str:
        if self.skip is not None:
            return f"{self.label} übersprungen ({self.skip})"
        if self.code is None:
            return f"{self.label} nicht gelaufen"
        if self.code == 0:
            return f"{self.label} ok ({duration(self.seconds or 0.0)})"
        return f"{self.label} FEHLGESCHLAGEN (Code {self.code}, nach {duration(self.seconds or 0.0)})"


@dataclass
class Chain:
    """Commands that run one after the other on the same GPUs.  The first failure stops the
    chain except for the steps marked ``always``.  ``fixed``: the GPUs it needs (bench on the
    first GPU, ``run-all`` of the main grid on ``G_main``); otherwise a chain with a GPU command
    takes one free GPU.  ``skipped``: why it does not start at all."""

    name: str
    steps: list[Step]
    fixed: list[Gpu] | None = None
    skipped: str | None = None
    gpus: list[Gpu] = field(default_factory=list)  # the GPUs it held

    def failed(self) -> list[Step]:
        return [s for s in self.steps if s.code not in (None, 0)]

    def line(self) -> str:
        where = f" (GPU {','.join(g.ident for g in self.gpus)})" if self.gpus else ""
        steps = "; ".join(step.status() for step in self.steps)
        return f"{self.name}{where}: " + (f"übersprungen, {self.skipped}: {steps}" if self.skipped else steps)


@dataclass
class _Running:
    chain: Chain
    step: Step
    proc: Process
    started: float


class Launcher:
    """Runs the chains of one subcommand: command lines, environments, log files and the lines
    printed on start, end and every :attr:`Runtime.interval` seconds."""

    def __init__(self, args: argparse.Namespace, rt: Runtime, gpus: list[Gpu] | None) -> None:
        self.args, self.rt, self.gpus = args, rt, gpus
        self.cpu = gpus is None
        self.log_dir = Path(args.out) / "launch"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.running: list[_Running] = []

    def command(self, chain: Chain, step: Step) -> tuple[list[str], dict[str, str], str]:
        """Command line and environment of ``step`` in ``chain``, and how the log header names
        the GPUs it sees: ``python -m dauerfeuer.cli <args> --out OUT [--data-root D]``, then
        ``--device cpu`` (CPU mode, environment unchanged) or, for a pinned step, ``--device cuda``
        with ``CUDA_VISIBLE_DEVICES`` = the chain's GPU; a fan-out step keeps the inherited
        ``CUDA_VISIBLE_DEVICES``; a step without GPU work gets an empty one.  Every step that uses
        a GPU gets ``CUDA_DEVICE_ORDER=PCI_BUS_ID``."""
        argv = [sys.executable, "-m", "dauerfeuer.cli", *step.args, "--out", self.args.out]
        if self.args.data_root:
            argv += ["--data-root", self.args.data_root]
        env = dict(os.environ)
        if self.cpu:
            return argv + ["--device", "cpu"], env, "CPU"
        if step.mode == NO_GPU:
            env["CUDA_VISIBLE_DEVICES"] = ""
            return argv, env, "ohne GPU"
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        if step.mode == FAN_OUT:
            return argv, env, f"GPUs {','.join(g.ident for g in chain.gpus)} über run-all --gpus"
        env["CUDA_VISIBLE_DEVICES"] = chain.gpus[0].ident
        return argv + ["--device", "cuda"], env, f"CUDA_VISIBLE_DEVICES={chain.gpus[0].ident}"

    def start(self, chain: Chain, step: Step) -> None:
        argv, env, where = self.command(chain, step)
        logfile = self.log_dir / f"{chain.name}.log"
        stamp = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(self.rt.now()))
        with open(logfile, "a", encoding="utf-8") as f:
            f.write(f"===== {stamp} | {chain.name} | {where} | {shlex.join(argv)}\n")
        say(self.rt, f"{chain.name}: {step.label} startet ({where}; Log {logfile})")
        self.running.append(_Running(chain, step, self.rt.start(argv, env, logfile), self.rt.clock()))

    def finish(self, run: _Running, code: int) -> None:
        step, logfile = run.step, self.log_dir / f"{run.chain.name}.log"
        step.code, step.seconds = code, self.rt.clock() - run.started
        if code == 0:
            say(self.rt, f"{run.chain.name}: {step.label} fertig nach {duration(step.seconds)}")
            return
        tail = logfile.read_text(encoding="utf-8", errors="replace").splitlines()[-TAIL_LINES:]
        say(self.rt, f"{run.chain.name}: {step.label} FEHLGESCHLAGEN mit Code {code} nach {duration(step.seconds)}; "
                     f"letzte Zeilen von {logfile}:\n" + "\n".join("    " + line for line in tail))

    @staticmethod
    def next_step(chain: Chain) -> Step | None:
        """The next step of ``chain`` to run: the first that has not run and is not skipped,
        after a failure the first such step marked ``always``."""
        failed = bool(chain.failed())
        return next((s for s in chain.steps if s.code is None and s.skip is None and (s.always or not failed)), None)

    def _take(self, chain: Chain, free: list[Gpu | None]) -> list[Gpu | None] | None:
        """The slots ``chain`` takes from ``free`` to start (None: it has to wait): in CPU mode the
        one slot; else its ``fixed`` GPUs, one free GPU if it has a GPU command, nothing if not."""
        if self.cpu:
            return free[:1] or None
        if chain.fixed is not None:
            return list(chain.fixed) if all(g in free for g in chain.fixed) else None
        if all(s.mode == NO_GPU for s in chain.steps):
            return []
        return free[:1] or None

    def run(self, chains: list[Chain]) -> None:
        """Run ``chains``, in the order given as priority: each as soon as what it needs is free
        (:meth:`_take`), keeping it until its last step has ended; in CPU mode one chain at a
        time.  On an interruption every running command is stopped (:meth:`stop_all`) and the
        ``KeyboardInterrupt`` raised again."""
        slots: list[Gpu | None] = [None] if self.cpu else list(self.gpus or [])
        free = list(slots)
        held: dict[int, list[Gpu | None]] = {}
        pending = []
        for chain in chains:
            if chain.skipped is not None:
                say(self.rt, f"{chain.name}: übersprungen, {chain.skipped}")
            elif self.next_step(chain) is not None:
                pending.append(chain)
        last_status = self.rt.clock()
        try:
            while pending or self.running:
                for chain in list(pending):
                    take = self._take(chain, free)
                    if take is None:
                        continue
                    pending.remove(chain)
                    for slot in take:
                        free.remove(slot)
                    held[id(chain)] = take
                    chain.gpus = [g for g in take if g is not None]
                    self.start(chain, self.next_step(chain))
                if not self.running:  # only if a chain needs GPUs this launcher does not have
                    raise RuntimeError(f"chains {[c.name for c in pending]} cannot start on the GPUs {slots}")
                self.rt.sleep(POLL_S)
                for run in list(self.running):
                    code = run.proc.poll()
                    if code is None:
                        continue
                    self.running.remove(run)
                    self.finish(run, code)
                    step = self.next_step(run.chain)
                    if step is not None:
                        self.start(run.chain, step)
                    else:
                        free.extend(held.pop(id(run.chain)))
                        free.sort(key=slots.index)
                if self.running and self.rt.clock() - last_status >= self.rt.interval:
                    last_status = now = self.rt.clock()
                    say(self.rt, "Stand: " + "; ".join(f"{r.chain.name}: {r.step.label} läuft seit "
                                                       f"{duration(now - r.started)}" for r in self.running))
        except KeyboardInterrupt:
            self.stop_all()
            raise

    def run_one(self, chain_name: str, step: Step, fixed: list[Gpu] | None = None) -> bool:
        """Run ``step`` alone (as a chain of its own, on the GPUs ``fixed`` if given) and wait for
        it; True if it succeeded."""
        self.run([Chain(chain_name, [step], fixed=None if self.cpu else fixed)])
        return step.code == 0

    def stop_all(self) -> None:
        """Stop every running command with the processes it started: SIGTERM to all of them at
        once, SIGKILL to those still running after :data:`STOP_GRACE_S` seconds or at a second
        interruption."""
        names = [f"{r.chain.name}: {r.step.label}" for r in self.running]
        for run in self.running:
            run.proc.send(signal.SIGTERM)
        deadline = self.rt.clock() + STOP_GRACE_S
        try:
            while any(run.proc.poll() is None for run in self.running) and self.rt.clock() < deadline:
                self.rt.sleep(0.5)
        except KeyboardInterrupt:
            pass  # a second interruption: no more grace
        for run in self.running:
            if run.proc.poll() is None:
                run.proc.send(signal.SIGKILL)
        self.running.clear()
        if names:
            say(self.rt, "Abgebrochen; beendet: " + "; ".join(names))


def prepare_data(launcher: Launcher, configs: list[tuple[str, ExperimentCfg]]) -> dict[str, Step]:
    """``prepare-data`` of each config (path, config), one after the other, without GPU, each path
    once; the steps by config path (log ``OUT/launch/daten.log``)."""
    steps: dict[str, Step] = {}
    for path, cfg in configs:
        if path not in steps:
            steps[path] = Step(f"prepare-data {cfg.name}", ["prepare-data", "--config", path], mode=NO_GPU)
            launcher.run_one("daten", steps[path])
    return steps


def _config(path: str, what: str) -> ExperimentCfg:
    if not Path(path).is_file():
        raise Refusal(f"Die Config {what} gibt es nicht: {path} (relativ zu {Path.cwd()}; den Launcher im "
                      "Verzeichnis des Repos starten).")
    try:
        return load_config(path)
    except Exception as err:  # ConfigError and the errors of YAML
        raise Refusal(f"Die Config {what} ({path}) lässt sich nicht laden: {err}") from err


def _gpus(args: argparse.Namespace, rt: Runtime, needed: int) -> list[Gpu] | None:
    """The GPUs a subcommand uses: the first ``needed`` of :func:`discover_gpus` (the most its
    chains can use at once), checked to be of one type (:func:`one_gpu_type`); None in CPU mode."""
    if args.device == "cpu":
        if args.gpus is not None:
            raise Refusal("--gpus gilt nicht mit --device cpu.")
        return None
    gpus = discover_gpus(args.gpus, rt)
    used = gpus[:needed]
    one_gpu_type(used)
    rest = gpus[needed:]
    say(rt, "GPUs: " + ", ".join(f"{g.ident} ({g.name})" for g in used)
        + (f"; nicht gebraucht: {', '.join(g.ident for g in rest)}" if rest else ""))
    return used


def _not_prepared(steps: dict[str, Step], path: str) -> str | None:
    step = steps.get(path)
    return None if step is None or step.code == 0 else f"prepare-data für {path} ist fehlgeschlagen"


# --------------------------------------------------------------------------- subcommands
def run_upstream(args: argparse.Namespace, rt: Runtime) -> int:
    """``upstream`` (module docstring)."""
    from .train import calibration_blockers

    cal_path, main_path, char_path = args.calibration_config, args.main_config, args.characterize_config
    cal = _config(cal_path, "der Kalibrierung")
    main = _config(main_path, "des Hauptrasters")
    char = _config(char_path, "der Charakterisierung")
    main_bench = Step("bench", ["bench", "--config", main_path])
    started = begun(main, args.out)
    if started:
        main_bench.skip = "das Hauptraster hat begonnen, Abschnitt 12"
    chains = [
        Chain("kalibrierung", [Step("bench", ["bench", "--config", cal_path]),
                               Step("pilot", ["pilot", "--config", cal_path]),
                               Step("run-all", ["run-all", "--config", cal_path]),
                               Step("report", ["report", "--config", cal_path], always=True)]),
        Chain("pilot", [main_bench, Step("pilot", ["pilot", "--config", main_path])]),
        Chain("charakterisierung", [Step("characterize", ["characterize", "--config", char_path])]),
    ]
    launcher = Launcher(args, rt, _gpus(args, rt, needed=len(chains)))
    say(rt, "Vorstufen: Token-Pools nacheinander, dann Kalibrierung, Pilot und Charakterisierung")
    if started:
        say(rt, f"Das Hauptraster hat schon begonnen ({', '.join(started[:5])}{', ...' if len(started) > 5 else ''}): "
                "bench des Hauptrasters entfällt. Über Kürzungen ist vor seinem ersten Schritt entschieden "
                "(Abschnitt 12), und die Messung, auf der das beruht, bleibt.")
    prepared = prepare_data(launcher, [(cal_path, cal), (main_path, main), (char_path, char)])
    for chain, path in zip(chains, (cal_path, main_path, char_path)):
        chain.skipped = _not_prepared(prepared, path)
    launcher.run(chains)

    lines = ["Zusammenfassung der Vorstufen",
             "Token-Pools: " + "; ".join(step.status() for step in prepared.values())]
    lines += [chain.line() for chain in chains]
    if main.pilot is not None:
        experiment = main.pilot.source or main.name
        lines.append(f"Gate des Piloten ({experiment}): {pilot_gate(args.out, experiment)[1]}")
    if main.design.calibration:
        blockers = calibration_blockers(main, args.out)
        lines.append(f"Kalibrierung ({main.design.calibration}): " + (" ".join(blockers) if blockers else "bestanden"))
    else:
        lines.append("Kalibrierung: die Config des Hauptrasters nennt keine")
    bench, problem = read_bench(main, args.out)
    if started:
        lines.append(f"{stored_projection(main, args.out)} (zur Information: das Hauptraster hat begonnen, über "
                     "Kürzungen ist vor seinem ersten Schritt entschieden, Abschnitt 12)")
    elif bench is None:
        lines.append(f"Hochrechnung (Abschnitt 12): keine ({problem})")
    else:
        proj = projection(main, bench)
        stale = bench_problem(main, args.out, None)
        early = early_analysis(main, args.out)
        lines.append(proj.line() + ("." if not proj.above else f". {cut_text(main)}")
                     + (f" (Achtung, bench.json: {stale}.)" if stale else "") + (f" {early}" if early else ""))
    print("\n".join(lines), flush=True)
    failed = [s for s in prepared.values() if s.code != 0] + [s for c in chains for s in c.failed()]
    return 1 if failed else 0


def decide_on_cuts(launcher: Launcher, main_path: str, main: ExperimentCfg, out: str, gpus: list[Gpu] | None,
                   gpu_type: str, rt: Runtime) -> dict[str, Step] | None:
    """The decision of section 12 for a main grid that has not begun (module docstring,
    ``main-grid`` step 1): measure again where :func:`bench_problem` finds ``bench.json`` unusable
    (the pool, then ``bench`` pinned to the first GPU), :class:`Refusal` above the threshold,
    else :func:`record_decision`; a comparison or report made before the first step
    (:func:`early_analysis`) is named first and in the refusal.  Returns the ``prepare-data`` steps
    it ran by config path, or None (after printing why) if the new measurement failed."""
    prepared: dict[str, Step] = {}
    early = early_analysis(main, out)
    if early:
        say(rt, f"Hinweis: {early}")
    problem = bench_problem(main, out, gpu_type)
    if problem is not None:
        say(rt, f"Der Durchsatz des Hauptrasters wird neu gemessen ({problem}).")
        prepared = prepare_data(launcher, [(main_path, main)])
        bench_step = Step("bench", ["bench", "--config", main_path])
        if prepared[main_path].code != 0 or not launcher.run_one("hauptraster", bench_step, fixed=(gpus or [])[:1]):
            print("Zusammenfassung des Hauptrasters\nNicht gestartet: Die neue Messung des Durchsatzes ist "
                  f"fehlgeschlagen ({prepared[main_path].status()}; {bench_step.status()}).", flush=True)
            return None
        problem = bench_problem(main, out, None)
        if problem is not None:
            raise Refusal(f"bench.json des Hauptrasters ist auch nach der neuen Messung nicht brauchbar: {problem}.")
    bench, _ = read_bench(main, out)
    proj = projection(main, bench)
    say(rt, proj.line())
    if not same_gpu_type(proj.device, gpu_type):
        say(rt, f"Hinweis: bench.json nennt die GPU {proj.device!r}, nvidia-smi {gpu_type!r}.")
    if proj.above:
        raise Refusal(f"{proj.line()}. {cut_text(main)}" + (f" {early}" if early else ""))
    path = record_decision(main, main_path, out, bench, proj, gpu_type, rt)
    say(rt, f"Die Hochrechnung, auf der die Entscheidung über Kürzungen beruht, steht in {path}.")
    return prepared


def run_main_grid(args: argparse.Namespace, rt: Runtime) -> int:
    """``main-grid`` (module docstring)."""
    main_path = args.main_config
    main = _config(main_path, "des Hauptrasters")
    explorative = [(CHECKPOINTS_CONFIG, _config(CHECKPOINTS_CONFIG, "der Checkpoints (Notebook 06)")),
                   (QWEN_ARM2_CONFIG, _config(QWEN_ARM2_CONFIG, "von Arm 2 an Qwen3 (Notebook 07)"))] \
        if args.explorative else []
    if args.device == "cpu" and Path(main_path).resolve() != Path(DEFAULT_CONFIGS["main"]).resolve():
        say(rt, "Präregistrierung nicht geprüft: CPU-Modus mit einer anderen Config des Hauptrasters (nur für "
                "Rauchtests).")
    else:
        problem = prereg_problem(REPO_ROOT)
        if problem is not None:
            raise Refusal(problem)
    gpus = _gpus(args, rt, needed=len(main.seeds) + len(explorative))
    launcher = Launcher(args, rt, gpus)
    gpu_type = "cpu" if gpus is None else gpus[0].name

    prepared: dict[str, Step] = {}
    entries = begun(main, args.out)
    if entries:
        check_resume(main, args.out, entries, gpu_type, args.accept_other_gpu_type, rt)
    else:
        prepared = decide_on_cuts(launcher, main_path, main, args.out, gpus, gpu_type, rt)
        if prepared is None:
            return 1

    prepared.update(prepare_data(launcher, [c for c in [(main_path, main), *explorative] if c[0] not in prepared]))
    n_main = len(main.seeds) if gpus is None else min(len(main.seeds), len(gpus))
    g_main = None if gpus is None else gpus[:n_main]
    accept = [flag for flag, given in (("--accept-pilot-blockers", args.accept_pilot_blockers),
                                       ("--accept-calibration", args.accept_calibration)) if given]
    run_all = Step("run-all", ["run-all", "--config", main_path,
                               *([] if g_main is None else ["--gpus", ",".join(g.ident for g in g_main)]), *accept],
                   mode=FAN_OUT)
    chains = [Chain("hauptraster", [run_all], fixed=g_main, skipped=_not_prepared(prepared, main_path))]
    for path, cfg in explorative:
        if path == CHECKPOINTS_CONFIG:
            name = "checkpoints"
            steps = [Step(f"run-all {rev}", ["run-all", "--config", path, "--revision", rev])
                     for rev in CHECKPOINT_REVISIONS]
        else:
            name, steps = "qwen3_arm2", [Step("run-all", ["run-all", "--config", path])]
        skipped = _not_prepared(prepared, path)
        if skipped is None and cfg.pilot is not None:
            source = cfg.pilot.source or cfg.name
            clear, text = pilot_gate(args.out, source)
            if not clear:
                skipped = f"explorativ, Gate des Piloten von {source}: {text}"
        chains.append(Chain(name, steps, skipped=skipped))
    launcher.run(chains)
    lines = ["Zusammenfassung des Hauptrasters", *(chain.line() for chain in chains)]
    failed = [s.label for s in prepared.values() if s.code != 0] + [f"{c.name}: {s.label}" for c in chains
                                                                     for s in c.failed()]
    report: Step | None = None
    if run_all.code == 0 or begun(main, args.out):
        report = Step("report", ["report", "--config", main_path], mode=NO_GPU)
        launcher.run_one("hauptraster", report)
        bericht = RunPaths.make(args.out, main.name).report_dir / "bericht.md"
        failed += ["report"] if report.code else []
        lines += [f"abschließender Bericht: {report.status()}",
                  verdict_line(main, args.out) + ("" if report.code == 0 else " (der Bericht ist fehlgeschlagen; "
                                                                             "summary.json kann veraltet sein)"),
                  f"bericht.md: {bericht}" + ("" if bericht.exists() else " (fehlt)")]
    else:
        lines.append("kein Bericht: das Hauptraster hat nicht begonnen (ein Bericht im Laufverzeichnis ließe vor dem "
                     "ersten Schritt keine Kürzung, keine anderen Seeds und keine andere Schaltung der "
                     "Entscheidungsregel mehr zu, Abschnitte 12 und 13)")
    lines.append("Fehlgeschlagen: " + ("; ".join(failed) if failed else "nichts"))
    print("\n".join(lines), flush=True)
    return 0 if run_all.code == 0 and report is not None and report.code == 0 else 1


def _checkpoint_file(name: str) -> bool:
    """A training checkpoint (``*.ckpt.pt``) or the temporary file of an interrupted save of one."""
    return name.endswith(".ckpt.pt") or (".ckpt.pt." in name and name.endswith(".tmp"))


# what the archive keeps of every token pool (the file names of dauerfeuer.pool: manifest, evaluation
# documents, held-out stream; not the training tokens) and the folder it puts them in
POOL_KEPT_FILES = ("manifest.json", "eval_docs.npy", "stream_val.npy")
POOL_ARCHIVE_DIR = "pools_ohne_training"


def run_archive(args: argparse.Namespace, rt: Runtime) -> int:
    """``archive`` (module docstring): the files are added sorted by their path relative to ``OUT``,
    under that path; the archive is written next to its final name and renamed when complete."""
    out = Path(args.out)
    if not out.is_dir():
        raise Refusal(f"{out} gibt es nicht.")
    pools = Path(args.data_root) if args.data_root else Path(os.environ.get(DATA_ROOT_ENV) or out / "data")
    pools = pools.expanduser().resolve()
    files: list[Path] = []
    for top in ("runs", "launch"):
        for dirpath, dirnames, filenames in os.walk(out / top):
            here = Path(dirpath)
            if here.resolve() == pools or pools in here.resolve().parents:
                dirnames[:] = []
                continue
            files += [here / f for f in filenames if not _checkpoint_file(f)]
    kept = [(path, path.relative_to(out).as_posix()) for path in files]
    pool_dirs = sorted(p for p in pools.iterdir() if (p / POOL_KEPT_FILES[0]).is_file()) if pools.is_dir() else []
    for pool_dir in pool_dirs:
        kept += [(pool_dir / name, f"{POOL_ARCHIVE_DIR}/{pool_dir.name}/{name}")
                 for name in POOL_KEPT_FILES if (pool_dir / name).is_file()]
    kept.sort(key=lambda item: item[1])
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(rt.now()))
    target = out / "sicherung" / f"dauerfeuer_{stamp}.tar.gz"
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    with tarfile.open(partial, "w:gz") as tar:
        for path, arcname in kept:
            tar.add(path, arcname=arcname, recursive=False)
    os.replace(partial, target)
    digest = sha256_file(target)
    checksum = target.with_name(target.name + ".sha256")
    checksum.write_text(f"{digest}  {target.name}\n", encoding="utf-8")
    size = target.stat().st_size
    print(f"Sicherung: {target}\n{len(kept)} Dateien: aus {out / 'runs'} und {out / 'launch'} ohne Trainings-"
          f"Checkpoints, dazu von {len(pool_dirs)} Token-Pools Manifest, Auswertungsdokumente und zurückgehaltener "
          f"Strom unter {POOL_ARCHIVE_DIR}/ (ohne Trainings-Tokens)\nGröße: {size} Bytes ({number(size / 2**30)} GiB)\nSHA-256: {digest} "
          f"(auch in {checksum})", flush=True)
    return 0


# --------------------------------------------------------------------------- entry point
def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", required=True, help="Ausgabe-Wurzel (dieselbe wie für dauerfeuer)")
    common.add_argument("--data-root", default=None, help="Ort der Token-Pools (an dauerfeuer weitergegeben)")
    machine = argparse.ArgumentParser(add_help=False)
    machine.add_argument("--gpus", default=None,
                         help="GPUs, durch Kommas getrennt: Indizes wie nvidia-smi sie zählt oder UUIDs (GPU-...); "
                              "ohne: CUDA_VISIBLE_DEVICES, wenn gesetzt, sonst alle GPUs von nvidia-smi")
    machine.add_argument("--device", choices=["cpu"], default=None,
                         help="cpu: ohne GPU (Tests und Rauchläufe), die Ketten nacheinander")
    main = argparse.ArgumentParser(add_help=False)
    main.add_argument("--main-config", default=DEFAULT_CONFIGS["main"],
                      help="Config des Hauptrasters (anders nur für Tests und Rauchläufe)")
    p = argparse.ArgumentParser(prog="python -m dauerfeuer.launch", description=__doc__, allow_abbrev=False,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    up = sub.add_parser("upstream", parents=[common, machine, main], allow_abbrev=False,
                        help="die Vorstufen: Token-Pools, Kalibrierung, Pilot, Charakterisierung")
    up.add_argument("--calibration-config", default=DEFAULT_CONFIGS["calibration"],
                    help="Config der Kalibrierung (anders nur für Tests und Rauchläufe)")
    up.add_argument("--characterize-config", default=DEFAULT_CONFIGS["characterize"],
                    help="Config der Charakterisierung (anders nur für Tests und Rauchläufe)")
    grid = sub.add_parser("main-grid", parents=[common, machine, main], allow_abbrev=False,
                          help="das Hauptraster, danach der Bericht")
    grid.add_argument("--accept-pilot-blockers", action="store_true",
                      help="an run-all des Hauptrasters weitergegeben (Entscheidung über die Blocker des Piloten)")
    grid.add_argument("--accept-calibration", action="store_true",
                      help="an run-all des Hauptrasters weitergegeben (Entscheidung über die Kalibrierung)")
    grid.add_argument("--explorative", action="store_true",
                      help="auch die Checkpoints (Notebook 06) und Arm 2 an Qwen3 (Notebook 07), auf freien GPUs")
    grid.add_argument("--accept-other-gpu-type", action="store_true",
                      help="ein begonnenes Hauptraster auf einem anderen GPU-Typ fortsetzen, als es bisher lief "
                           "(Entscheidung von Erik; nach Abschnitt 12 ein Vorbehalt neben dem Urteil)")
    sub.add_parser("archive", parents=[common], allow_abbrev=False,
                   help="OUT/runs und OUT/launch in ein Archiv (ohne Checkpoints und Token-Pools)")
    return p


def _interrupt(signum, frame) -> None:
    raise KeyboardInterrupt(f"signal {signum}")


def main(argv: list[str] | None = None, rt: Runtime | None = None) -> int:
    args = build_parser().parse_args(argv)
    rt = rt or Runtime()
    previous = {sig: signal.signal(sig, _interrupt) for sig in (signal.SIGTERM, signal.SIGHUP)}
    try:
        if args.command == "upstream":
            return run_upstream(args, rt)
        if args.command == "main-grid":
            return run_main_grid(args, rt)
        return run_archive(args, rt)
    except Refusal as err:
        say(rt, f"Nicht gestartet: {err}")
        return 2
    except KeyboardInterrupt:
        say(rt, "Abgebrochen.")
        return 130
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    raise SystemExit(main())
