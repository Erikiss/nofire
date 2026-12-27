"""The launcher of one machine with several GPUs (``dauerfeuer.launch``): which commands it starts,
in which order, on which GPUs and with which environment, what it refuses before any work, and
what it reads back for its summaries.  The process start is a fake (:class:`Machine`) that records
command lines and environments, ends each command after a planted number of polls with a planted
exit code, and writes planted result files when a command ends; nvidia-smi, the clocks and the
waiting are fakes as well.  Known answers throughout (docs/praeregistrierung.md, sections 10 to
12; the spec of wave 3d, package N)."""

from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import pytest
import yaml

from dauerfeuer import launch
from dauerfeuer.config import load_config
from dauerfeuer.paths import DATA_ROOT_ENV, RunPaths
from dauerfeuer.session import PRE_TRAINING_FILES, config_sha
from dauerfeuer.train import calibration_blockers
from test_pilot import _calibration_file

ROOT = Path(__file__).resolve().parent.parent
A100 = "NVIDIA A100-SXM4-80GB"
H100 = "NVIDIA H100 80GB HBM3"
L40S = "NVIDIA L40S"
CORE, CAL, CHAR = "configs/pythia410m_core.yaml", "configs/qwen3_calibration.yaml", "configs/pythia410m_characterize.yaml"
NOW = 1_700_000_000.0  # 2023-11-14 22:13:20 UTC


def uuid(i: int) -> str:
    return f"GPU-aaaa{i}{i}{i}{i}-0000-0000-0000-00000000000{i}"


class FakeProc:
    def __init__(self, machine: "Machine", rec: dict, ticks: int, logfile: Path) -> None:
        self.machine, self.rec, self.ticks, self.logfile, self.code = machine, rec, ticks, logfile, None

    def poll(self):
        if self.code is not None:
            return self.code
        self.ticks -= 1
        if self.ticks > 0:
            return None
        self.machine.live.remove(self)
        key = self.rec["key"]
        if key in self.machine.output:
            with open(self.logfile, "a", encoding="utf-8") as f:
                f.write("".join(line + "\n" for line in self.machine.output[key]))
        if key in self.machine.effects:
            self.machine.effects[key]()
        self.code = self.machine.codes.get(key, 0)
        return self.code

    def send(self, sig: int) -> None:
        """A command ends on SIGTERM unless it is in ``machine.stubborn``; SIGKILL ends it."""
        self.machine.signals.append((self.rec["key"], sig))
        if self.code is None and (sig == signal.SIGKILL or self.rec["key"] not in self.machine.stubborn):
            self.machine.live.remove(self)
            self.code = -sig


def command_key(argv: list[str]) -> str:
    """"<command> <config stem>[ <revision>]" of a command line of the CLI."""
    assert argv[1:3] == ["-m", "dauerfeuer.cli"], argv
    args = argv[3:]
    key = [args[0], Path(args[args.index("--config") + 1]).stem]
    if "--revision" in args:
        key.append(args[args.index("--revision") + 1])
    return " ".join(key)


class Machine:
    """A fake machine: the GPUs nvidia-smi lists (``names``; None: nvidia-smi missing), MIG modes,
    a clock that :meth:`sleep` advances, and a process start that records every command (key,
    command line, the CUDA variables of its environment, log file, start time, the commands
    running when it started).  A command ends after ``ticks[key]`` polls (default 1) with
    ``codes[key]`` (default 0), appending ``output[key]`` to its log and calling
    ``effects[key]``."""

    def __init__(self, names=(A100,) * 4, mig=None) -> None:
        self.names, self.mig = (None if names is None else list(names)), dict(mig or {})
        self.t = 0.0
        self.started: list[dict] = []
        self.codes: dict[str, int] = {}
        self.ticks: dict[str, int] = {}
        self.output: dict[str, list[str]] = {}
        self.effects: dict[str, object] = {}
        self.live: list[FakeProc] = []
        self.signals: list[tuple[str, int]] = []
        self.stubborn: set[str] = set()
        self.smi_calls: list[list[str]] = []
        self.interrupts: list[float] = []  # times of an interruption (Ctrl-C), each once

    def runtime(self, interval: float = launch.STATUS_INTERVAL_S) -> launch.Runtime:
        return launch.Runtime(start=self.start, nvidia_smi=self.nvidia_smi, clock=lambda: self.t,
                              now=lambda: NOW + self.t, sleep=self.sleep, interval=interval)

    def nvidia_smi(self, args: list[str]) -> str:
        self.smi_calls.append(args)
        if self.names is None:
            raise RuntimeError("nvidia-smi ist nicht installiert")
        if args == launch.SMI_GPUS:
            return "".join(f"{i}, {uuid(i)}, {name}\n" for i, name in enumerate(self.names))
        if args == launch.SMI_MIG:
            return "".join(f"{i}, {self.mig.get(i, 'Disabled')}\n" for i in range(len(self.names)))
        raise AssertionError(args)

    def sleep(self, seconds: float) -> None:
        if self.interrupts and self.t >= self.interrupts[0]:
            self.interrupts.pop(0)
            raise KeyboardInterrupt
        self.t += seconds

    def start(self, argv: list[str], env: dict[str, str], logfile: Path) -> FakeProc:
        rec = {"key": command_key(argv), "argv": argv, "cvd": env.get("CUDA_VISIBLE_DEVICES"),
               "order": env.get("CUDA_DEVICE_ORDER"), "log": Path(logfile).name, "t": self.t,
               "running": [p.rec["key"] for p in self.live]}
        self.started.append(rec)
        proc = FakeProc(self, rec, self.ticks.get(rec["key"], 1), Path(logfile))
        self.live.append(proc)
        return proc

    def table(self) -> list[tuple]:
        return [(r["key"], r["cvd"], r["t"]) for r in self.started]


@pytest.fixture
def repo(monkeypatch):
    """The repository as working directory (the configs are relative paths), no inherited CUDA
    variables."""
    monkeypatch.chdir(ROOT)
    for var in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", DATA_ROOT_ENV):
        monkeypatch.delenv(var, raising=False)


def frozen_prereg(tmp_path: Path, monkeypatch, frozen: bool = True, wrong: bool = False) -> None:
    """A code state with the preregistration (``REPO_ROOT`` of the launcher) frozen or not."""
    root = tmp_path / "code"
    (root / "docs").mkdir(parents=True)
    (root / "docs" / "praeregistrierung.md").write_text("Text", encoding="utf-8")
    if frozen:
        digest = "0" * 64 if wrong else hashlib.sha256(b"Text").hexdigest()
        (root / "docs" / "praeregistrierung.sha256").write_text(f"{digest}  docs/praeregistrierung.md\n")
    monkeypatch.setattr(launch, "REPO_ROOT", root)


def plant_bench(out: Path, cfg_path: str = CORE, device: str = A100, h1: float = 4.0, h2: float = 2.5,
                sha: str | None = None) -> None:
    cfg = load_config(cfg_path)
    path = RunPaths.make(out, cfg.name).bench_json
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"device": device, "hours_phase1_per_seed": h1, "hours_phase2_per_seed": h2,
                                "config_sha256": config_sha(cfg) if sha is None else sha}))


def plant_result(out: Path, rel: str, gpu: str | None = A100, experiment: str = "pythia410m_core") -> None:
    """A result file at ``rel`` in the run directory of ``experiment`` whose provenance names the
    GPU ``gpu`` (None: a process without CUDA), as ``Session.stamp`` writes it."""
    path = RunPaths.make(out, experiment).root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    prov = {"cuda": False, "gpu": None} if gpu is None else {"cuda": True, "gpu": gpu}
    path.write_text(json.dumps({"experiment": experiment, "provenance": prov}))


def plant_checkpoint(out: Path, experiment: str = "pythia410m_core") -> None:
    """A training checkpoint of seed 0: the main grid has begun."""
    path = RunPaths.make(out, experiment).train_ckpt(0, 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"checkpoint")


def plant_choice(out: Path, experiment: str, clear: bool = True, blockers=(), pending=()) -> None:
    path = RunPaths.make(out, experiment).pilot_choice_json
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"complete": not pending, "gate": {"clear": clear, "blockers": list(blockers),
                                                                  "pending": list(pending)}}))


def run(machine: Machine, argv: list[str], interval: float = launch.STATUS_INTERVAL_S) -> int:
    return launch.main(argv, machine.runtime(interval))


# --------------------------------------------------------------------------- small known answers
def test_durations_numbers_and_gpu_names():
    assert [launch.duration(s) for s in (0, 5, 42.4, 187, 3600, 7500)] == [
        "0 s", "5 s", "42 s", "3 min 07 s", "1 h 00 min", "2 h 05 min"]
    assert launch.number(49.5) == "49,50" and launch.number(48) == "48,00"
    assert launch.same_gpu_type("NVIDIA A100-SXM4-80GB", "nvidia  a100-sxm4-80gb")
    assert not launch.same_gpu_type("NVIDIA A100-SXM4-40GB", A100)
    assert not launch.same_gpu_type(None, A100)


def test_the_projection_of_section_12_and_its_threshold():
    """(hours_phase1_per_seed + hours_phase2_per_seed) x planned seeds, strictly above 48 hours."""
    assert launch.CUT_THRESHOLD_HOURS == 48.0
    at = launch.Projection(hours_per_seed=10.0 + 6.0, n_seeds=3, device=A100)
    assert at.hours == 48.0 and not at.above
    above = launch.Projection(hours_per_seed=10.0 + 6.5, n_seeds=3, device=A100)
    assert above.hours == 49.5 and above.above
    assert above.line() == ("Hochrechnung (Abschnitt 12): 3 Seeds × 16,50 h = 49,50 Stunden auf NVIDIA A100-SXM4-80GB; "
                            "über der Schwelle von 48 Stunden")
    cfg = load_config(ROOT / CORE)
    assert launch.projection(cfg, {"hours_phase1_per_seed": 10.0, "hours_phase2_per_seed": 6.5, "device": A100}) == above
    assert launch.Projection(hours_per_seed=0.25, n_seeds=1, device="cpu").line() == (
        "Hochrechnung (Abschnitt 12): 1 Seed × 0,25 h = 0,25 Stunden auf cpu; nicht über der Schwelle von 48 Stunden")
    assert "(A4r2, A4r4, K2, K4)" in launch.cut_text(cfg)


# --------------------------------------------------------------------------- GPU discovery
def test_gpu_discovery_from_the_option_the_environment_and_nvidia_smi(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    m = Machine([A100] * 4)
    rt = m.runtime()
    assert [(g.ident, g.index, g.uuid) for g in launch.discover_gpus(None, rt)] == [
        (str(i), i, uuid(i)) for i in range(4)]
    assert [g.ident for g in launch.discover_gpus("3, 1", rt)] == ["3", "1"]
    assert [(g.ident, g.index) for g in launch.discover_gpus(f"{uuid(2)},GPU-aaaa1111", rt)] == [
        (uuid(2), 2), ("GPU-aaaa1111", 1)]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,0")
    assert [g.ident for g in launch.discover_gpus(None, rt)] == ["2", "0"]
    assert [g.ident for g in launch.discover_gpus("1", rt)] == ["1"]  # --gpus wins over the environment
    for value, reason in [("", "nennt keine GPU"), (" , ", "nennt keine GPU"), ("0,,1", "leeren Eintrag"),
                          ("01", "weder GPU-Indizes"), ("-1", "weder GPU-Indizes"), ("cuda:0", "weder GPU-Indizes"),
                          ("MIG-aaaa1111-0000", "MIG-Geräte"), (f"0,{uuid(1)}", "mischt Indizes und UUIDs"),
                          ("7", "'7' bezeichnet keine GPU"), ("GPU-aaaa", "bezeichnet mehr als eine GPU"), ("GPU-", "weder GPU-Indizes"),
                          ("1,1", r"nennt die GPUs \[1\]"), (f"{uuid(2)},GPU-aaaa2222", r"nennt die GPUs \[2\]")]:
        with pytest.raises(launch.Refusal, match=reason):
            launch.discover_gpus(value, rt)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with pytest.raises(launch.Refusal, match="CUDA_VISIBLE_DEVICES='' nennt keine GPU"):
        launch.discover_gpus(None, rt)


def test_mig_mode_missing_nvidia_smi_and_mixed_types_are_refused(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    rt = Machine([A100] * 3, mig={1: "Enabled"}).runtime()
    with pytest.raises(launch.Refusal, match=r"GPUs \[1\] sind im MIG-Modus"):
        launch.discover_gpus(None, rt)
    assert [g.ident for g in launch.discover_gpus("0,2", rt)] == ["0", "2"]  # GPU 1 is not used
    with pytest.raises(launch.Refusal, match="nvidia-smi ist nicht installiert"):
        launch.discover_gpus(None, Machine(None).runtime())
    with pytest.raises(launch.Refusal, match="listet keine GPU"):
        launch.discover_gpus(None, Machine([]).runtime())
    gpus = launch.discover_gpus(None, Machine([A100, H100]).runtime())
    with pytest.raises(launch.Refusal, match=f"nicht vom selben Typ \\(GPU 0: {A100}, GPU 1: {H100}\\)"):
        launch.one_gpu_type(gpus)
    launch.one_gpu_type(gpus[:1])


def test_upstream_refuses_gpus_of_two_types_before_any_work(repo, tmp_path, capsys):
    """The type check covers the GPUs a subcommand uses: the first three in upstream."""
    m = Machine([A100, A100, H100, A100])
    assert run(m, ["upstream", "--out", str(tmp_path / "out")]) == 2
    assert m.started == [] and "nicht vom selben Typ" in capsys.readouterr().out
    m = Machine([A100, A100, A100, H100])  # the fourth GPU is not used
    assert run(m, ["upstream", "--out", str(tmp_path / "out")]) == 0
    assert {r["cvd"] for r in m.started} == {"", "0", "1", "2"}
    assert "nicht gebraucht: 3" in capsys.readouterr().out


# --------------------------------------------------------------------------- upstream
PREPARE = [("prepare-data qwen3_calibration", "", 0.0), ("prepare-data pythia410m_core", "", 5.0),
           ("prepare-data pythia410m_characterize", "", 10.0)]
UPSTREAM = {  # (command, CUDA_VISIBLE_DEVICES, start time) after the pools, each command one poll (5 s)
    1: [("bench qwen3_calibration", "0", 15.0), ("pilot qwen3_calibration", "0", 20.0),
        ("run-all qwen3_calibration", "0", 25.0), ("report qwen3_calibration", "0", 30.0),
        ("bench pythia410m_core", "0", 35.0), ("pilot pythia410m_core", "0", 40.0),
        ("characterize pythia410m_characterize", "0", 45.0)],
    2: [("bench qwen3_calibration", "0", 15.0), ("bench pythia410m_core", "1", 15.0),
        ("pilot qwen3_calibration", "0", 20.0), ("pilot pythia410m_core", "1", 20.0),
        ("run-all qwen3_calibration", "0", 25.0), ("characterize pythia410m_characterize", "1", 25.0),
        ("report qwen3_calibration", "0", 30.0)],
    3: [("bench qwen3_calibration", "0", 15.0), ("bench pythia410m_core", "1", 15.0),
        ("characterize pythia410m_characterize", "2", 15.0), ("pilot qwen3_calibration", "0", 20.0),
        ("pilot pythia410m_core", "1", 20.0), ("run-all qwen3_calibration", "0", 25.0),
        ("report qwen3_calibration", "0", 30.0)],
}
UPSTREAM[5] = UPSTREAM[3]


@pytest.mark.parametrize("n_gpus", [1, 2, 3, 5])
def test_upstream_runs_the_pools_first_then_the_chains_on_their_gpus(repo, tmp_path, capsys, n_gpus):
    """The pools one after the other without GPU; then the chains kalibrierung, pilot and
    charakterisierung, each command pinned to its chain's GPU, in parallel on different GPUs and
    queued in this order with fewer GPUs; more than three GPUs change nothing."""
    out = tmp_path / "out"
    m = Machine([A100] * n_gpus)
    assert run(m, ["upstream", "--out", str(out), "--data-root", str(tmp_path / "pools")]) == 0
    assert m.table() == PREPARE + UPSTREAM[n_gpus]
    for rec in m.started:
        common = ["--config", rec["argv"][rec["argv"].index("--config") + 1], "--out", str(out),
                  "--data-root", str(tmp_path / "pools")]
        if rec["key"].startswith("prepare-data"):
            assert rec["argv"][3:] == ["prepare-data", *common] and rec["order"] is None
            assert rec["running"] == [] and rec["log"] == "daten.log"
        else:
            assert rec["argv"][-2:] == ["--device", "cuda"] and rec["order"] == "PCI_BUS_ID"
            assert rec["argv"][4:-2] == common
    logs = {r["key"].split()[1]: set() for r in m.started}
    for rec in m.started[3:]:
        logs[rec["key"].split()[1]].add(rec["log"])
    assert logs["qwen3_calibration"] == {"kalibrierung.log"} and logs["pythia410m_core"] == {"pilot.log"}
    assert logs["pythia410m_characterize"] == {"charakterisierung.log"}
    if n_gpus >= 3:  # the three chains start together
        assert m.started[5]["running"] == ["bench qwen3_calibration", "bench pythia410m_core"]
    header = (out / "launch" / "kalibrierung.log").read_text().splitlines()[0]
    assert header.startswith("===== 2023-11-14 22:13:35 UTC | kalibrierung | CUDA_VISIBLE_DEVICES=0 | ")
    assert header.endswith(" -m dauerfeuer.cli bench --config configs/qwen3_calibration.yaml --out "
                           f"{out} --data-root {tmp_path / 'pools'} --device cuda")
    text = capsys.readouterr().out
    assert "kalibrierung: bench startet (CUDA_VISIBLE_DEVICES=0; Log " in text
    assert "kalibrierung: bench fertig nach 5 s" in text
    assert "kalibrierung (GPU 0): bench ok (5 s); pilot ok (5 s); run-all ok (5 s); report ok (5 s)" in text


def test_a_failing_command_stops_its_chain_only_and_shows_its_log(repo, tmp_path, capsys):
    out = tmp_path / "out"
    m = Machine([A100] * 3)
    m.codes["bench pythia410m_core"] = 3
    m.output["bench pythia410m_core"] = [f"zeile {i}" for i in range(1, 21)]
    assert run(m, ["upstream", "--out", str(out)]) == 1
    keys = [r["key"] for r in m.started]
    assert "pilot pythia410m_core" not in keys
    assert keys.count("report qwen3_calibration") == 1 and "characterize pythia410m_characterize" in keys
    text = capsys.readouterr().out
    tail = text.split(f"letzte Zeilen von {out / 'launch' / 'pilot.log'}:\n")[1].splitlines()[:launch.TAIL_LINES]
    assert tail == [f"    zeile {i}" for i in range(6, 21)]
    assert "pilot (GPU 1): bench FEHLGESCHLAGEN (Code 3, nach 5 s); pilot nicht gelaufen" in text


@pytest.mark.parametrize("failing, ran", [
    ("run-all qwen3_calibration", ["bench", "pilot", "run-all", "report"]),
    ("pilot qwen3_calibration", ["bench", "pilot", "report"]),
])
def test_the_calibration_report_runs_also_after_a_failure_in_its_chain(repo, tmp_path, failing, ran):
    m = Machine([A100] * 3)
    m.codes[failing] = 1
    assert run(m, ["upstream", "--out", str(tmp_path / "out")]) == 1
    assert [r["key"].split()[0] for r in m.started if r["key"].endswith("qwen3_calibration")
            and not r["key"].startswith("prepare")] == ran


def test_a_chain_whose_pool_failed_does_not_start(repo, tmp_path, capsys):
    m = Machine([A100] * 3)
    m.codes["prepare-data qwen3_calibration"] = 1
    assert run(m, ["upstream", "--out", str(tmp_path / "out")]) == 1
    assert not any(r["key"].endswith("qwen3_calibration") and not r["key"].startswith("prepare")
                   for r in m.started)
    assert "kalibrierung: übersprungen, prepare-data für configs/qwen3_calibration.yaml ist fehlgeschlagen" in \
        capsys.readouterr().out


@pytest.mark.parametrize("h2, verdict", [(6.0, "48,00 Stunden auf NVIDIA A100-SXM4-80GB; nicht über der Schwelle"),
                                         (6.5, "49,50 Stunden auf NVIDIA A100-SXM4-80GB; über der Schwelle")])
def test_the_summary_of_upstream_reads_what_the_commands_wrote(repo, tmp_path, capsys, h2, verdict):
    """Gate of the main grid's pilot, calibration (the real writer, failed and passed) and the
    projection of section 12 with its GPU, from the files the commands wrote."""
    out = tmp_path / "out"
    m = Machine([A100] * 3)
    m.effects["pilot pythia410m_core"] = lambda: plant_choice(out, "pythia410m_core", clear=False,
                                                              blockers=["Regel 5: X", "Regel 6: Y"])
    m.effects["bench pythia410m_core"] = lambda: plant_bench(out, h1=10.0, h2=h2)
    m.effects["report qwen3_calibration"] = lambda: _calibration_file(out, "failed", name="qwen3_calibration")
    assert run(m, ["upstream", "--out", str(out)]) == 0  # blockers of the gates are no failures
    text = capsys.readouterr().out
    assert "Gate des Piloten (pythia410m_core): Blocker: Regel 5: X | Regel 6: Y" in text
    blockers = calibration_blockers(load_config(CORE), out)
    assert len(blockers) == 1 and "ist verfehlt" in blockers[0]
    assert f"Kalibrierung (qwen3_calibration): {blockers[0]}" in text
    assert f"Hochrechnung (Abschnitt 12): 3 Seeds × {launch.number(10.0 + h2)} h = {verdict}" in text
    assert ("Abschnitt 12 verlangt dann vor dem ersten Schritt die Kürzung der Ränge 2 und 4 (A4r2, A4r4, K2, K4)"
            in text) == (h2 == 6.5)

    out2 = tmp_path / "out2"
    m = Machine([A100] * 3)
    m.effects["pilot pythia410m_core"] = lambda: plant_choice(out2, "pythia410m_core")
    m.effects["bench pythia410m_core"] = lambda: plant_bench(out2, h1=10.0, h2=h2, sha="anders")
    m.effects["report qwen3_calibration"] = lambda: _calibration_file(out2, "passed", name="qwen3_calibration")
    assert run(m, ["upstream", "--out", str(out2)]) == 0
    text = capsys.readouterr().out
    assert "Gate des Piloten (pythia410m_core): frei" in text and "Kalibrierung (qwen3_calibration): bestanden" in text
    assert "(Achtung, bench.json: gemessen mit einer anderen Fassung der Config" in text

    m = Machine([A100] * 3)
    assert run(m, ["upstream", "--out", str(tmp_path / "out3")]) == 0
    text = capsys.readouterr().out
    assert "Gate des Piloten (pythia410m_core): keine Wahl des Piloten" in text
    assert "Kalibrierung (qwen3_calibration): Die Kalibrierung (qwen3_calibration) fehlt" in text
    assert "Hochrechnung (Abschnitt 12): keine (" in text and "bench.json fehlt)" in text


def test_status_lines_at_the_interval(repo, tmp_path, capsys):
    m = Machine([A100] * 3)
    m.ticks["run-all qwen3_calibration"] = 130  # 650 s from t = 25 s; the chains started at t = 15 s
    assert run(m, ["upstream", "--out", str(tmp_path / "out")], interval=600) == 0
    status = [line for line in capsys.readouterr().out.splitlines() if "Stand: " in line]
    assert len(status) == 1 and status[0].endswith("Stand: kalibrierung: run-all läuft seit 9 min 50 s")


def test_an_interruption_stops_every_running_command(repo, tmp_path, capsys):
    """SIGTERM to every running command at once; SIGKILL after the grace time to a command still
    running then; exit code 130."""
    m = Machine([A100] * 3)
    m.interrupts = [15.0]  # while the three chains run
    m.stubborn = {"characterize pythia410m_characterize"}  # ignores SIGTERM and does not end by itself
    m.ticks["characterize pythia410m_characterize"] = 10**6
    assert run(m, ["upstream", "--out", str(tmp_path / "out")]) == 130
    running = ["bench qwen3_calibration", "bench pythia410m_core", "characterize pythia410m_characterize"]
    assert m.signals == [(key, signal.SIGTERM) for key in running] + [
        ("characterize pythia410m_characterize", signal.SIGKILL)]
    assert m.t == 15.0 + launch.STOP_GRACE_S
    assert "Abgebrochen; beendet: kalibrierung: bench; pilot: bench; charakterisierung: characterize" in \
        capsys.readouterr().out


def test_a_second_interruption_kills_at_once(repo, tmp_path, capsys):
    """An impatient second Ctrl-C during the grace time: SIGKILL at once to what still runs."""
    m = Machine([A100] * 3)
    m.interrupts = [15.0, 17.0]
    m.stubborn = {"characterize pythia410m_characterize"}
    m.ticks["characterize pythia410m_characterize"] = 10**6
    assert run(m, ["upstream", "--out", str(tmp_path / "out")]) == 130
    assert m.signals[-1] == ("characterize pythia410m_characterize", signal.SIGKILL)
    assert m.t == 17.0 and m.live == []


def test_a_started_process_writes_to_its_log_and_a_signal_ends_its_whole_group(tmp_path):
    """The real process start: output appended behind what the log held, the exit code by
    poll(); a signal reaches the processes the command started (its process group)."""
    log = tmp_path / "kette.log"
    log.write_text("===== Kopfzeile\n")
    proc = launch.start_process([sys.executable, "-c", "print('aus dem Befehl'); raise SystemExit(3)"],
                                dict(__import__("os").environ), log)
    for _ in range(600):
        if proc.poll() is not None:
            break
        time.sleep(0.05)
    assert proc.poll() == 3 and log.read_text() == "===== Kopfzeile\naus dem Befehl\n"
    pid_file = tmp_path / "enkel.pid"
    proc = launch.start_process(["sh", "-c", f"sleep 60 & echo $! > {pid_file}; wait"],
                                dict(__import__("os").environ), log)
    for _ in range(600):
        if pid_file.exists() and pid_file.read_text().strip():
            break
        time.sleep(0.05)
    grandchild = int(pid_file.read_text())
    assert proc.poll() is None
    proc.send(signal.SIGTERM)
    for _ in range(600):
        if proc.poll() is not None and not _alive(grandchild):
            break
        time.sleep(0.05)
    assert proc.poll() == -signal.SIGTERM and not _alive(grandchild)


def _alive(pid: int) -> bool:
    """Whether ``pid`` runs (a zombie, ended but not reaped, does not)."""
    try:
        status = Path(f"/proc/{pid}/status").read_text()
    except FileNotFoundError:
        return False
    return "\nState:\tZ" not in status


def test_cpu_mode_runs_everything_one_after_the_other_on_the_cpu(repo, tmp_path):
    m = Machine(None)  # no nvidia-smi
    assert run(m, ["upstream", "--out", str(tmp_path / "out"), "--device", "cpu"]) == 0
    assert m.smi_calls == []
    assert [r["key"] for r in m.started] == [k for k, _, _ in PREPARE + UPSTREAM[1]]
    assert all(r["running"] == [] and r["argv"][-2:] == ["--device", "cpu"] and r["cvd"] is None
               and r["order"] is None for r in m.started)
    assert run(m, ["upstream", "--out", str(tmp_path / "out"), "--device", "cpu", "--gpus", "0"]) == 2


# --------------------------------------------------------------------------- main-grid
def main_grid_ready(tmp_path, monkeypatch, out: Path, **bench) -> None:
    frozen_prereg(tmp_path, monkeypatch)
    plant_bench(out, **bench)


@pytest.mark.parametrize("n_gpus, g_main", [(1, "0"), (2, "0,1"), (3, "0,1,2"), (4, "0,1,2"), (5, "0,1,2")])
def test_main_grid_runs_run_all_on_the_first_gpus_then_the_report(repo, tmp_path, monkeypatch, capsys,
                                                                  n_gpus, g_main):
    out = tmp_path / "out"
    main_grid_ready(tmp_path, monkeypatch, out)
    m = Machine([A100] * n_gpus)
    m.effects["report pythia410m_core"] = lambda: (
        RunPaths.make(out, "pythia410m_core").report_dir.mkdir(parents=True, exist_ok=True),
        (RunPaths.make(out, "pythia410m_core").report_dir / "summary.json").write_text(json.dumps(
            {"analysis": {"verdict": "nein", "verdict_label": "Nein", "reasons": ["Grund 1", "Grund 2"]}})),
        (RunPaths.make(out, "pythia410m_core").report_dir / "bericht.md").write_text("# Bericht"))
    assert run(m, ["main-grid", "--out", str(out), "--accept-pilot-blockers", "--accept-calibration"]) == 0
    assert [(r["key"], r["cvd"], r["log"]) for r in m.started] == [
        ("prepare-data pythia410m_core", "", "daten.log"), ("run-all pythia410m_core", None, "hauptraster.log"),
        ("report pythia410m_core", "", "hauptraster.log")]
    run_all = m.started[1]
    assert run_all["argv"][3:] == ["run-all", "--config", CORE, "--gpus", g_main, "--accept-pilot-blockers",
                                   "--accept-calibration", "--out", str(out)]
    assert run_all["order"] == "PCI_BUS_ID"
    assert m.started[2]["argv"][3:] == ["report", "--config", CORE, "--out", str(out)]
    text = capsys.readouterr().out
    assert "Hochrechnung (Abschnitt 12): 3 Seeds × 6,50 h = 19,50 Stunden auf NVIDIA A100-SXM4-80GB" in text
    assert "Urteil: Nein (Grund 1; Grund 2)" in text
    assert f"bericht.md: {RunPaths.make(out, 'pythia410m_core').report_dir / 'bericht.md'}\n" in text
    assert "Fehlgeschlagen: nichts" in text
    if n_gpus > 3:
        assert "nicht gebraucht: " + ", ".join(str(i) for i in range(3, n_gpus)) in text
    else:
        assert "nicht gebraucht" not in text


def test_main_grid_with_gpus_from_the_environment(repo, tmp_path, monkeypatch):
    out = tmp_path / "out"
    main_grid_ready(tmp_path, monkeypatch, out)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5,6")
    m = Machine([A100] * 7)
    assert run(m, ["main-grid", "--out", str(out)]) == 0
    run_all = m.started[1]
    assert run_all["argv"][3:7] == ["run-all", "--config", CORE, "--gpus"] and run_all["argv"][7] == "4,5,6"
    assert run_all["cvd"] == "4,5,6"  # not pinned: run-all pins each seed itself


@pytest.mark.parametrize("state, message", [
    ("missing", "praeregistrierung.sha256 fehlt: Die Präregistrierung ist in diesem Code-Stand nicht festgeschrieben"),
    ("wrong", "Die Präregistrierung weicht vom festgehaltenen Hash ab"),
])
def test_main_grid_refuses_an_unfrozen_preregistration_before_any_work(repo, tmp_path, monkeypatch, capsys,
                                                                     state, message):
    out = tmp_path / "out"
    frozen_prereg(tmp_path, monkeypatch, frozen=state != "missing", wrong=state == "wrong")
    plant_bench(out)
    m = Machine([A100] * 3)
    assert run(m, ["main-grid", "--out", str(out)]) == 2
    assert m.started == [] and m.smi_calls == []
    assert message in capsys.readouterr().out
    assert run(m, ["main-grid", "--out", str(out), "--device", "cpu"]) == 2  # the default main config: checked


def test_main_grid_refuses_gpus_of_two_types_before_any_work(repo, tmp_path, monkeypatch, capsys):
    out = tmp_path / "out"
    main_grid_ready(tmp_path, monkeypatch, out)
    m = Machine([A100, H100, A100])
    assert run(m, ["main-grid", "--out", str(out)]) == 2
    assert m.started == [] and f"GPU 1: {H100}" in capsys.readouterr().out
    m = Machine([A100, A100, A100, H100])  # without --explorative the fourth GPU is not used
    assert run(m, ["main-grid", "--out", str(out)]) == 0


@pytest.mark.parametrize("planted", ["missing", "other gpu", "other config"])
def test_main_grid_first_measures_again_without_a_usable_bench(repo, tmp_path, monkeypatch, capsys, planted):
    """A missing bench.json, one from another GPU type or from another version of the config: the
    pool, then bench pinned to the first GPU, and the new projection decides."""
    out = tmp_path / "out"
    frozen_prereg(tmp_path, monkeypatch)
    if planted == "other gpu":
        plant_bench(out, device="Tesla V100-SXM2-16GB")
    elif planted == "other config":
        plant_bench(out, sha="0" * 64)
    m = Machine([A100] * 3)
    m.effects["bench pythia410m_core"] = lambda: plant_bench(out, h1=3.0, h2=1.0)
    assert run(m, ["main-grid", "--out", str(out)]) == 0
    assert [(r["key"], r["cvd"]) for r in m.started] == [
        ("prepare-data pythia410m_core", ""), ("bench pythia410m_core", "0"), ("run-all pythia410m_core", None),
        ("report pythia410m_core", "")]
    assert m.started[1]["argv"][-2:] == ["--device", "cuda"] and m.started[1]["order"] == "PCI_BUS_ID"
    assert "3 Seeds × 4,00 h = 12,00 Stunden auf NVIDIA A100-SXM4-80GB" in capsys.readouterr().out

    out2 = tmp_path / "out2"  # the new measurement lies above the threshold: no main grid
    m = Machine([A100] * 3)
    m.effects["bench pythia410m_core"] = lambda: plant_bench(out2, h1=12.0, h2=5.0)
    assert run(m, ["main-grid", "--out", str(out2)]) == 2
    assert [r["key"] for r in m.started] == ["prepare-data pythia410m_core", "bench pythia410m_core"]
    assert "51,00 Stunden" in capsys.readouterr().out


def test_main_grid_refuses_a_projection_above_the_threshold(repo, tmp_path, monkeypatch, capsys):
    out = tmp_path / "out"
    main_grid_ready(tmp_path, monkeypatch, out, h1=10.0, h2=6.5)
    m = Machine([A100] * 3)
    assert run(m, ["main-grid", "--out", str(out)]) == 2
    text = capsys.readouterr().out
    assert m.started == [] and "49,50 Stunden auf NVIDIA A100-SXM4-80GB; über der Schwelle von 48 Stunden" in text
    assert "die Kürzung der Ränge 2 und 4 (A4r2, A4r4, K2, K4) in der Config des Hauptrasters; der Launcher ändert " \
           "keine Config" in text
    main_grid_ready(tmp_path / "b", monkeypatch, out, h1=10.0, h2=6.0)  # 48 hours exactly: not above
    assert run(Machine([A100] * 3), ["main-grid", "--out", str(out)]) == 0

    raw = yaml.safe_load((ROOT / CORE).read_text(encoding="utf-8"))  # ranks 2 and 4 already cut
    raw["arms"] = [a for a in raw["arms"] if a["name"] not in ("A4r2", "A4r4", "K2", "K4")]
    for role in ("path", "capacity"):
        raw["design"][role] = {k: v for k, v in raw["design"][role].items() if k not in (2, 4)}
    cut = tmp_path / "cut.yaml"
    cut.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    plant_bench(out, cfg_path=str(cut), h1=10.0, h2=6.5)
    m = Machine([A100] * 3)
    assert run(m, ["main-grid", "--out", str(out), "--main-config", str(cut)]) == 2
    assert m.started == [] and "Die Ränge 2 und 4 sind schon gekürzt; reicht das nicht, entscheidet nach " \
                               "Abschnitt 12 Erik" in capsys.readouterr().out


@pytest.mark.parametrize("n_gpus, where", [
    (5, {"checkpoints": ("3", True), "qwen3_arm2": ("4", True)}),
    (4, {"checkpoints": ("3", True), "qwen3_arm2": ("3", True)}),  # GPU 3 is free again before run-all ends
    (3, {"checkpoints": ("0", False), "qwen3_arm2": ("1", False)}),
])
def test_explorative_chains_on_free_gpus_or_after_run_all(repo, tmp_path, monkeypatch, n_gpus, where):
    out = tmp_path / "out"
    main_grid_ready(tmp_path, monkeypatch, out)
    plant_choice(out, "pythia410m_core")
    plant_choice(out, "qwen3_calibration")
    m = Machine([A100] * n_gpus)
    m.ticks["run-all pythia410m_core"] = 10
    assert run(m, ["main-grid", "--out", str(out), "--explorative", "--accept-pilot-blockers"]) == 0
    keys = [r["key"] for r in m.started]
    assert keys[:3] == ["prepare-data pythia410m_core", "prepare-data pythia410m_checkpoints",
                        "prepare-data qwen3_arm2"]
    assert all(r["running"] == [] for r in m.started[:3])
    by_key = {r["key"]: r for r in m.started}
    checkpoints = [r for r in m.started if r["key"].startswith("run-all pythia410m_checkpoints")]
    assert [r["key"].split()[-1] for r in checkpoints] == ["step4000", "step16000", "step64000"]
    for chain, records in (("checkpoints", checkpoints), ("qwen3_arm2", [by_key["run-all qwen3_arm2"]])):
        gpu, during = where[chain]
        for rec in records:
            assert rec["cvd"] == gpu and rec["argv"][-2:] == ["--device", "cuda"] and rec["log"] == f"{chain}.log"
            assert "--accept-pilot-blockers" not in rec["argv"] and "--accept-calibration" not in rec["argv"]
        assert ("run-all pythia410m_core" in records[0]["running"]) == during
    assert "--accept-pilot-blockers" in by_key["run-all pythia410m_core"]["argv"]
    assert keys[-1] == "report pythia410m_core" and by_key["report pythia410m_core"]["running"] == []


def test_explorative_chains_skip_on_blockers_and_stop_at_their_first_failure(repo, tmp_path, monkeypatch, capsys):
    out = tmp_path / "out"
    main_grid_ready(tmp_path, monkeypatch, out)
    plant_choice(out, "pythia410m_core")
    plant_choice(out, "qwen3_calibration", clear=False, blockers=["Regel 5: X"])
    m = Machine([A100] * 5)
    m.codes["run-all pythia410m_checkpoints step16000"] = 1
    assert run(m, ["main-grid", "--out", str(out), "--explorative"]) == 0  # run-all and the report succeeded
    keys = [r["key"] for r in m.started]
    assert "run-all qwen3_arm2" not in keys and "run-all pythia410m_checkpoints step64000" not in keys
    text = capsys.readouterr().out
    assert "qwen3_arm2: übersprungen, explorativ, Gate des Piloten von qwen3_calibration: Blocker: Regel 5: X" in text
    assert "Fehlgeschlagen: checkpoints: run-all step16000" in text
    assert ("checkpoints (GPU 3): run-all step4000 ok (5 s); run-all step16000 FEHLGESCHLAGEN (Code 1, nach 5 s); "
            "run-all step64000 nicht gelaufen") in text


@pytest.mark.parametrize("failing", ["run-all pythia410m_core", "report pythia410m_core"])
def test_main_grid_exit_code_follows_run_all_and_the_final_report(repo, tmp_path, monkeypatch, capsys, failing):
    """The final report runs also after a run-all that failed mid-way (it left a checkpoint of
    seed 0, so the main grid has begun)."""
    out = tmp_path / "out"
    main_grid_ready(tmp_path, monkeypatch, out)
    m = Machine([A100] * 3)
    m.codes[failing] = 1
    m.effects["run-all pythia410m_core"] = lambda: plant_checkpoint(out)
    assert run(m, ["main-grid", "--out", str(out)]) == 1
    assert [r["key"] for r in m.started][-1] == "report pythia410m_core"  # also after a failed run-all
    text = capsys.readouterr().out
    assert "Urteil: keines (" in text
    assert ("Fehlgeschlagen: hauptraster: run-all" if failing.startswith("run-all") else "Fehlgeschlagen: report") \
        in text


def test_main_grid_writes_no_report_for_a_main_grid_that_never_began(repo, tmp_path, monkeypatch, capsys):
    """run-all fails before the first step (e.g. at the pilot gate): no final report, so that the
    run directory keeps only the files before the first step and a cut, other seeds or another
    switch of the decision rule stay possible (session.record_config, sections 12 and 13)."""
    out = tmp_path / "out"
    main_grid_ready(tmp_path, monkeypatch, out)
    m = Machine([A100] * 3)
    m.codes["run-all pythia410m_core"] = 1
    assert run(m, ["main-grid", "--out", str(out)]) == 1
    assert [r["key"] for r in m.started] == ["prepare-data pythia410m_core", "run-all pythia410m_core"]
    root = RunPaths.make(out, "pythia410m_core").root
    assert not (root / "report").exists() and launch.begun(load_config(CORE), str(out)) == []
    assert sorted(p.name for p in root.iterdir()) == ["bench.json"]
    text = capsys.readouterr().out
    assert "kein Bericht: das Hauptraster hat nicht begonnen" in text and "Urteil:" not in text
    assert "Fehlgeschlagen: hauptraster: run-all\n" in text


def test_begun_counts_what_a_step_of_the_main_grid_leaves_in_the_run_directory(tmp_path):
    """Everything but the files before the first step (as session.record_config reads them) and
    the comparison and report, which dauerfeuer compare and report write at any time."""
    cfg = load_config(ROOT / CORE)
    out = tmp_path / "out"
    assert launch.begun(cfg, str(out)) == [] and launch.early_analysis(cfg, str(out)) is None  # no run directory
    root = RunPaths.make(out, cfg.name).root
    root.mkdir(parents=True)
    for name in PRE_TRAINING_FILES:
        (root / name).write_text("{}")
    assert PRE_TRAINING_FILES == ("config.json", "selfcheck.json", "bench.json", "pilot_choice.json")
    assert launch.begun(cfg, str(out)) == [] and launch.early_analysis(cfg, str(out)) is None
    plant_result(out, "report/summary.json", gpu=None)
    plant_result(out, "compare/subspace.json", gpu=None)
    assert launch.ANALYSIS_ONLY == ("compare", "report")
    assert launch.begun(cfg, str(out)) == []
    assert launch.early_analysis(cfg, str(out)) == (
        f"Im Laufverzeichnis {root} liegen compare/, report/ aus dauerfeuer compare oder report vor dem ersten Schritt "
        "(etwa aus Notebook 05): Das Hauptraster hat nicht begonnen, aber session.record_config nimmt eine Kürzung, "
        "andere Seeds oder eine andere Schaltung der Entscheidungsregel erst an, wenn sie entfernt sind; nach dem "
        "Hauptraster entstehen sie neu.")
    (root / "logs").mkdir()
    plant_result(out, "baselines.json")
    assert launch.begun(cfg, str(out)) == ["baselines.json", "logs"]
    assert launch.early_analysis(cfg, str(out)) is None


def test_gpu_types_of_the_results_of_the_main_grid(tmp_path):
    """From the provenance of every result file except those before the first step and those of
    the report, the comparison and the logs; CPU for a process without CUDA."""
    cfg = load_config(ROOT / CORE)
    out = tmp_path / "out"
    assert launch.gpus_of_results(cfg, str(out)) == {}
    plant_result(out, "baselines.json")
    plant_result(out, "seed0/arms/A1/meta.json", gpu="NVIDIA  A100-SXM4-80GB")  # white space as nvidia-smi may differ
    plant_result(out, "seed1/eval/A1.json", gpu=H100)
    plant_result(out, "seed1/decompose/A1.json", gpu=None)
    plant_result(out, "bench.json", gpu=L40S)  # before the first step
    plant_result(out, "pilot_choice.json", gpu=L40S)
    plant_result(out, "report/summary.json", gpu=None)
    plant_result(out, "compare/subspace.json", gpu=None)
    plant_result(out, "logs/x.json", gpu=L40S)
    root = RunPaths.make(out, cfg.name).root
    (root / "seed1" / "eval" / "kaputt.json").write_text("{nicht json")
    (root / "seed1" / "eval" / "ohne.json").write_text(json.dumps({"provenance": {"cuda": True}}))
    assert launch.gpus_of_results(cfg, str(out)) == {
        A100: ["baselines.json", "seed0/arms/A1/meta.json"], H100: ["seed1/eval/A1.json"],
        "CPU": ["seed1/decompose/A1.json"]}
    assert launch.gpu_of_result({"provenance": {"cuda": True, "gpu": " "}}) is None
    assert launch.gpu_of_result({"provenance": "x"}) is None and launch.gpu_of_result([]) is None


def test_a_resume_of_the_main_grid_neither_measures_again_nor_applies_the_threshold(repo, tmp_path, monkeypatch,
                                                                                    capsys):
    """Once the main grid has begun, section 12 has decided on cuts: no new bench (even with a
    bench.json of another GPU or config version), no refusal above 48 hours; the projection is
    shown as information."""
    out = tmp_path / "out"
    main_grid_ready(tmp_path, monkeypatch, out, h1=10.0, h2=6.5)  # 49.5 hours: above the threshold
    plant_result(out, "baselines.json")
    plant_checkpoint(out)
    m = Machine([A100] * 3)
    assert run(m, ["main-grid", "--out", str(out)]) == 0
    assert [r["key"] for r in m.started] == ["prepare-data pythia410m_core", "run-all pythia410m_core",
                                             "report pythia410m_core"]
    text = capsys.readouterr().out
    assert "Das Hauptraster hat schon begonnen (baselines.json, seed0): Über Kürzungen ist vor seinem ersten " \
           "Schritt entschieden (Abschnitt 12); der Durchsatz wird nicht neu gemessen" in text
    assert (f"Hochrechnung aus bench.json ({launch.decision_path(str(out), 'pythia410m_core')} fehlt; bench.json kann "
            "nach dem ersten Schritt neu gemessen sein): 3 Seeds × 16,50 h = 49,50 Stunden auf NVIDIA A100-SXM4-80GB; "
            "über der Schwelle von 48 Stunden (zur Information)") in text
    assert "Nicht gestartet" not in text and "Abschnitt 12 verlangt dann" not in text

    plant_bench(out, device="Tesla V100-SXM2-16GB", sha="0" * 64)  # stale: would be measured again before the start
    m = Machine([A100] * 3)
    assert run(m, ["main-grid", "--out", str(out)]) == 0
    assert "bench pythia410m_core" not in [r["key"] for r in m.started]


def test_a_resume_on_another_gpu_type_is_refused_unless_accepted(repo, tmp_path, monkeypatch, capsys):
    out = tmp_path / "out"
    main_grid_ready(tmp_path, monkeypatch, out, h1=10.0, h2=5.0)
    plant_result(out, "baselines.json")
    plant_result(out, "seed0/arms/A1/meta.json")
    plant_result(out, "report/summary.json", gpu=None)  # without GPU: not a type of the main grid
    bench = RunPaths.make(out, "pythia410m_core").bench_json
    before = bench.read_bytes()
    m = Machine([L40S] * 3)
    assert run(m, ["main-grid", "--out", str(out)]) == 2
    assert m.started == [] and bench.read_bytes() == before
    text = capsys.readouterr().out
    assert ("Nicht gestartet: Das Hauptraster lief bisher auf einem anderen GPU-Typ: NVIDIA A100-SXM4-80GB "
            "(baselines.json, seed0/arms/A1/meta.json); diese GPUs: NVIDIA L40S. Abschnitt 12: Alle Läufe des "
            "Hauptrasters samt Baselines laufen auf GPUs eines Typs;") in text
    assert "mit --accept-other-gpu-type (mit Vermerk im Nachtrag)" in text

    m = Machine([L40S] * 3)
    assert run(m, ["main-grid", "--out", str(out), "--accept-other-gpu-type"]) == 0
    assert [r["key"] for r in m.started] == ["prepare-data pythia410m_core", "run-all pythia410m_core",
                                             "report pythia410m_core"]
    assert "--accept-other-gpu-type" not in m.started[1]["argv"]
    assert ("Hinweis: Das Hauptraster lief bisher auf NVIDIA A100-SXM4-80GB (baselines.json, seed0/arms/A1/meta.json) "
            "und geht auf NVIDIA L40S weiter (--accept-other-gpu-type): nach Abschnitt 12 ein Vorbehalt neben dem "
            "Urteil.") in capsys.readouterr().out

    m = Machine([A100] * 3)  # the type it ran on
    assert run(m, ["main-grid", "--out", str(out)]) == 0
    plant_result(out, "seed1/eval/A1.json", gpu=None)  # a result of a process without CUDA
    m = Machine([A100] * 3)
    assert run(m, ["main-grid", "--out", str(out)]) == 2
    assert "lief bisher auf einem anderen GPU-Typ: CPU (seed1/eval/A1.json)" in capsys.readouterr().out


def test_a_resume_without_result_files_takes_the_gpu_type_from_bench_json(repo, tmp_path, monkeypatch, capsys):
    """Begun (a checkpoint of seed 0), but no result file and no record names a GPU: bench.json,
    measured before the first step, names the type; it is not measured again."""
    out = tmp_path / "out"
    main_grid_ready(tmp_path, monkeypatch, out, h1=10.0, h2=5.0)
    plant_checkpoint(out)
    bench = RunPaths.make(out, "pythia410m_core").bench_json
    before = bench.read_bytes()
    m = Machine([L40S] * 3)
    assert run(m, ["main-grid", "--out", str(out)]) == 2
    assert m.started == [] and bench.read_bytes() == before
    assert ("Das Hauptraster lief bisher auf einem anderen GPU-Typ: NVIDIA A100-SXM4-80GB (bench.json); diese GPUs: "
            "NVIDIA L40S.") in capsys.readouterr().out
    plant_result(out, "calibration_pin.json", gpu=L40S)  # a result file names the type: bench.json no longer counts
    assert run(Machine([L40S] * 3), ["main-grid", "--out", str(out)]) == 0


def test_the_decision_record_is_written_before_the_first_step_and_kept_after_it(repo, tmp_path, monkeypatch,
                                                                                capsys):
    """main-grid records the projection its decision rests on in OUT/launch/ (not in the run
    directory); after the first step it neither rewrites it nor measures again, and a resume shows
    it; its GPU type counts as a type the main grid ran on."""
    out = tmp_path / "out"
    main_grid_ready(tmp_path, monkeypatch, out)
    m = Machine([A100] * 3)
    m.codes["run-all pythia410m_core"] = 1
    m.effects["run-all pythia410m_core"] = lambda: (RunPaths.make(out, "pythia410m_core").root / "logs").mkdir()
    assert run(m, ["main-grid", "--out", str(out)]) == 1
    path = launch.decision_path(str(out), "pythia410m_core")
    assert path == out / "launch" / "hochrechnung_pythia410m_core.json"
    record = json.loads(path.read_text())
    bench = json.loads(RunPaths.make(out, "pythia410m_core").bench_json.read_text())
    assert record == {"experiment": "pythia410m_core", "config": CORE, "config_sha256": config_sha(load_config(CORE)),
                      "time_utc": "2023-11-14T22:13:20Z", "gpu_type": A100, "threshold_hours": 48.0,
                      "hours_per_seed": 6.5, "n_seeds": 3, "hours": 19.5, "above": False, "device": A100,
                      "bench": bench}
    text = capsys.readouterr().out
    assert f"Die Hochrechnung, auf der die Entscheidung über Kürzungen beruht, steht in {path}." in text
    assert "kein Bericht" not in text  # logs/ shows that run-all has begun

    before = path.read_bytes()
    plant_bench(out, h1=12.0, h2=5.0)  # measured again later: 51 hours
    m = Machine([A100] * 3)
    m.t = 100.0
    assert run(m, ["main-grid", "--out", str(out)]) == 0
    assert path.read_bytes() == before
    assert (f"Hochrechnung vor dem ersten Schritt (2023-11-14T22:13:20Z, {path}): 3 Seeds × 6,50 h = 19,50 Stunden "
            "auf NVIDIA A100-SXM4-80GB; nicht über der Schwelle von 48 Stunden (zur Information)") in \
        capsys.readouterr().out
    m = Machine([H100] * 3)  # no result file yet, only logs/: the record names the type
    assert run(m, ["main-grid", "--out", str(out)]) == 2
    assert f"lief bisher auf einem anderen GPU-Typ: NVIDIA A100-SXM4-80GB ({path})" in capsys.readouterr().out


def test_a_comparison_or_report_before_the_first_step_does_not_skip_the_decision_on_cuts(repo, tmp_path, monkeypatch,
                                                                                         capsys):
    """Notebook 05 (dauerfeuer compare, report) run before the main grid: no step has run, so the
    decision of section 12 is still taken -- above the threshold a refusal that also says what
    keeps session.record_config from taking the cut; below it the record and run-all."""
    out = tmp_path / "out"
    main_grid_ready(tmp_path, monkeypatch, out, h1=12.0, h2=5.0)  # 3 x 17 h = 51 h
    plant_result(out, "report/summary.json", gpu=None)
    plant_result(out, "compare/subspace.json", gpu=None)
    note = launch.early_analysis(load_config(CORE), str(out))
    m = Machine([A100] * 3)
    assert run(m, ["main-grid", "--out", str(out)]) == 2
    assert m.started == []
    text = capsys.readouterr().out
    assert f"Hinweis: {note}" in text and "hat schon begonnen" not in text
    assert ("3 Seeds × 17,00 h = 51,00 Stunden auf NVIDIA A100-SXM4-80GB; über der Schwelle von 48 Stunden. Abschnitt "
            "12 verlangt dann vor dem ersten Schritt die Kürzung") in text
    assert text.rstrip().endswith(note)
    assert not launch.decision_path(str(out), "pythia410m_core").exists()

    plant_bench(out)  # 3 x 6,5 h
    m = Machine([A100] * 3)
    assert run(m, ["main-grid", "--out", str(out)]) == 0
    assert [s["key"] for s in m.started] == ["prepare-data pythia410m_core", "run-all pythia410m_core",
                                             "report pythia410m_core"]
    assert launch.decision_path(str(out), "pythia410m_core").exists()

    capsys.readouterr()
    m = Machine([A100] * 3)  # upstream: bench of the main config still runs
    assert run(m, ["upstream", "--out", str(out)]) == 0
    assert "bench pythia410m_core" in [s["key"] for s in m.started]
    assert ("Hochrechnung (Abschnitt 12): 3 Seeds × 6,50 h = 19,50 Stunden auf NVIDIA A100-SXM4-80GB; nicht über der "
            f"Schwelle von 48 Stunden. {note}") in capsys.readouterr().out


def test_upstream_skips_the_bench_of_a_main_grid_that_has_begun(repo, tmp_path, capsys):
    out = tmp_path / "out"
    plant_bench(out, h1=10.0, h2=6.5)
    plant_checkpoint(out)
    m = Machine([A100] * 3)
    assert run(m, ["upstream", "--out", str(out)]) == 0
    assert m.table() == PREPARE + [("bench qwen3_calibration", "0", 15.0), ("pilot pythia410m_core", "1", 15.0),
                                   ("characterize pythia410m_characterize", "2", 15.0),
                                   ("pilot qwen3_calibration", "0", 20.0), ("run-all qwen3_calibration", "0", 25.0),
                                   ("report qwen3_calibration", "0", 30.0)]
    text = capsys.readouterr().out
    assert "Das Hauptraster hat schon begonnen (seed0): bench des Hauptrasters entfällt." in text
    assert "pilot (GPU 1): bench übersprungen (das Hauptraster hat begonnen, Abschnitt 12); pilot ok (5 s)" in text
    assert ("3 Seeds × 16,50 h = 49,50 Stunden auf NVIDIA A100-SXM4-80GB; über der Schwelle von 48 Stunden (zur "
            "Information: das Hauptraster hat begonnen, über Kürzungen ist vor seinem ersten Schritt entschieden, "
            "Abschnitt 12)") in text
    assert "Abschnitt 12 verlangt dann" not in text


def test_the_projection_shows_numbers_that_multiply_and_the_side_of_the_threshold():
    """Known answers of the decimals (two, more until the product of the shown numbers gives the
    shown total, at most six, and until a total that is not 48 hours does not read as 48)."""
    cases = [(16.0014, 3, 4, "3 Seeds × 16,0014 h = 48,0042 Stunden auf X; über der Schwelle von 48 Stunden"),
             (0.014189, 2, 3, "2 Seeds × 0,014 h = 0,028 Stunden auf X; nicht über der Schwelle von 48 Stunden"),
             (15.99999, 3, 5, "3 Seeds × 15,99999 h = 47,99997 Stunden auf X; nicht über der Schwelle von 48 Stunden"),
             (16.0000001, 3, 7, "3 Seeds × 16,0000001 h = 48,0000003 Stunden auf X; über der Schwelle von 48 Stunden"),
             (16.0, 3, 2, "3 Seeds × 16,00 h = 48,00 Stunden auf X; nicht über der Schwelle von 48 Stunden"),
             (16.5, 3, 2, "3 Seeds × 16,50 h = 49,50 Stunden auf X; über der Schwelle von 48 Stunden"),
             (200 / 13, 3, 4, "3 Seeds × 15,3846 h = 46,1538 Stunden auf X; nicht über der Schwelle von 48 Stunden"),
             (11.343642441124013, 3, 6, "3 Seeds × 11,343642 h = 34,030927 Stunden auf X; nicht über der Schwelle "
                                        "von 48 Stunden")]  # six at most: 11,343642 x 3 = 34,030926
    for hours, n, decimals, text in cases:
        proj = launch.Projection(hours_per_seed=hours, n_seeds=n, device="X")
        assert (proj.decimals(), proj.text()) == (decimals, text), hours
        assert proj.line() == f"Hochrechnung (Abschnitt 12): {text}"
    assert launch.number(0.0284, 4) == "0,0284" and launch.number(2 / 3) == "0,67"


def test_the_cut_text_names_the_commit_and_the_nachtrag():
    assert launch.cut_text(load_config(ROOT / CORE)) == (
        "Abschnitt 12 verlangt dann vor dem ersten Schritt die Kürzung der Ränge 2 und 4 (A4r2, A4r4, K2, K4) in der "
        "Config des Hauptrasters; der Launcher ändert keine Config. Die Kürzung gehört als Commit ins Repo (im Notebook "
        "über REF geholt; eine Änderung nur im Klon vermerkt jede Ergebnisdatei als „+dirty“) und mit Vermerk in den "
        "Nachtrag (Abschnitt 12).")


def _with_seeds(tmp_path: Path, seeds: list[int]) -> Path:
    raw = yaml.safe_load((ROOT / CORE).read_text(encoding="utf-8"))
    raw["seeds"] = seeds
    path = tmp_path / f"core_{len(seeds)}seeds.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return path


@pytest.mark.parametrize("seeds, n_gpus, g_main, unused, total", [
    ([0], 6, "0", "3, 4, 5", "1 Seed × 6,50 h = 6,50 Stunden"),
    ([0, 1, 2, 3, 4], 8, "0,1,2,3,4", "7", "5 Seeds × 6,50 h = 32,50 Stunden"),
    ([0, 1, 2, 3, 4], 3, "0,1,2", None, "5 Seeds × 6,50 h = 32,50 Stunden"),
])
def test_projection_and_g_main_follow_the_seeds_of_the_main_config(repo, tmp_path, monkeypatch, capsys, seeds,
                                                                   n_gpus, g_main, unused, total):
    """hours x planned seeds; G_main = the first min(n_seeds, n_GPUs) GPUs; with --explorative it
    uses n_seeds + 2 GPUs at most (section 13 allows 5 seeds instead of 3)."""
    out = tmp_path / "out"
    config = _with_seeds(tmp_path, seeds)
    frozen_prereg(tmp_path, monkeypatch)
    plant_bench(out, cfg_path=str(config))
    plant_choice(out, "pythia410m_core")
    plant_choice(out, "qwen3_calibration")
    m = Machine([A100] * n_gpus)
    assert run(m, ["main-grid", "--out", str(out), "--main-config", str(config), "--explorative"]) == 0
    run_all = next(r for r in m.started if r["key"] == f"run-all {config.stem}")
    assert run_all["argv"][run_all["argv"].index("--gpus") + 1] == g_main
    text = capsys.readouterr().out
    assert f"Hochrechnung (Abschnitt 12): {total} auf NVIDIA A100-SXM4-80GB" in text
    assert (f"nicht gebraucht: {unused}\n" in text) if unused else "nicht gebraucht" not in text


def test_main_grid_checks_the_preregistration_for_any_main_config_on_gpus(repo, tmp_path, monkeypatch, capsys):
    out = tmp_path / "out"
    frozen_prereg(tmp_path, monkeypatch, frozen=False)
    copy = tmp_path / "core_copy.yaml"
    copy.write_text((ROOT / CORE).read_text(encoding="utf-8"), encoding="utf-8")
    plant_bench(out, cfg_path=str(copy))
    m = Machine([A100] * 3)
    assert run(m, ["main-grid", "--out", str(out), "--main-config", str(copy)]) == 2
    assert m.started == [] and "praeregistrierung.sha256 fehlt" in capsys.readouterr().out


@pytest.mark.parametrize("planted, message", [
    ({"hours_phase1_per_seed": -1.0, "hours_phase2_per_seed": 2.5}, "hat keine endlichen, nicht negativen Stundenwerte"),
    ({"hours_phase1_per_seed": "NaN", "hours_phase2_per_seed": 2.5}, "hat keine endlichen, nicht negativen Stundenwerte"),
    ({"hours_phase1_per_seed": 4.0, "hours_phase2_per_seed": "Infinity"},
     "hat keine endlichen, nicht negativen Stundenwerte"),
    ({"hours_phase1_per_seed": 4.0}, "ist nicht lesbar oder hat keine Stundenwerte"),
    ({"hours_phase1_per_seed": "vier", "hours_phase2_per_seed": 2.5}, "ist nicht lesbar oder hat keine Stundenwerte"),
])
def test_read_bench_refuses_negative_non_finite_and_missing_hours(tmp_path, planted, message):
    cfg = load_config(ROOT / CORE)
    path = RunPaths.make(tmp_path, cfg.name).bench_json
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"device": A100, **planted}))
    assert launch.read_bench(cfg, str(tmp_path)) == (None, f"{path} {message}")
    assert launch.bench_problem(cfg, str(tmp_path), A100) == f"{path} {message}"
    path.write_text(json.dumps({"device": A100, "hours_phase1_per_seed": 0, "hours_phase2_per_seed": 2.5,
                                "config_sha256": config_sha(cfg)}))
    assert launch.read_bench(cfg, str(tmp_path))[1] is None and launch.bench_problem(cfg, str(tmp_path), A100) is None


def test_main_grid_after_a_failed_pool_or_a_failed_new_measurement(repo, tmp_path, monkeypatch, capsys):
    frozen_prereg(tmp_path, monkeypatch)
    m = Machine([A100] * 3)  # no bench.json; the pool before the new measurement fails
    m.codes["prepare-data pythia410m_core"] = 1
    assert run(m, ["main-grid", "--out", str(tmp_path / "a")]) == 1
    assert [r["key"] for r in m.started] == ["prepare-data pythia410m_core"]
    assert ("Nicht gestartet: Die neue Messung des Durchsatzes ist fehlgeschlagen (prepare-data pythia410m_core "
            "FEHLGESCHLAGEN (Code 1, nach 5 s); bench nicht gelaufen).") in capsys.readouterr().out

    m = Machine([A100] * 3)  # the new measurement fails
    m.codes["bench pythia410m_core"] = 1
    assert run(m, ["main-grid", "--out", str(tmp_path / "b")]) == 1
    assert [r["key"] for r in m.started] == ["prepare-data pythia410m_core", "bench pythia410m_core"]
    assert "(prepare-data pythia410m_core ok (5 s); bench FEHLGESCHLAGEN (Code 1, nach 5 s))." in capsys.readouterr().out

    out = tmp_path / "c"  # the new measurement is still unusable
    m = Machine([A100] * 3)
    m.effects["bench pythia410m_core"] = lambda: plant_bench(out, sha="0" * 64)
    assert run(m, ["main-grid", "--out", str(out)]) == 2
    assert [r["key"] for r in m.started] == ["prepare-data pythia410m_core", "bench pythia410m_core"]
    assert ("bench.json des Hauptrasters ist auch nach der neuen Messung nicht brauchbar: gemessen mit einer anderen "
            "Fassung der Config") in capsys.readouterr().out

    out = tmp_path / "d"  # bench.json usable; the pool of the main grid fails: no run-all, no report
    plant_bench(out)
    m = Machine([A100] * 3)
    m.codes["prepare-data pythia410m_core"] = 1
    assert run(m, ["main-grid", "--out", str(out)]) == 1
    assert [r["key"] for r in m.started] == ["prepare-data pythia410m_core"]
    text = capsys.readouterr().out
    assert "hauptraster: übersprungen, prepare-data für configs/pythia410m_core.yaml ist fehlgeschlagen" in text
    assert "Fehlgeschlagen: prepare-data pythia410m_core\n" in text

    out = tmp_path / "e"  # the pool of an explorative config fails: that chain does not start
    plant_bench(out)
    plant_choice(out, "pythia410m_core")
    plant_choice(out, "qwen3_calibration")
    m = Machine([A100] * 5)
    m.codes["prepare-data qwen3_arm2"] = 1
    assert run(m, ["main-grid", "--out", str(out), "--explorative"]) == 0  # run-all and the report succeeded
    keys = [r["key"] for r in m.started]
    assert "run-all qwen3_arm2" not in keys and "run-all pythia410m_checkpoints step64000" in keys
    text = capsys.readouterr().out
    assert "qwen3_arm2: übersprungen, prepare-data für configs/qwen3_arm2.yaml ist fehlgeschlagen" in text
    assert "Fehlgeschlagen: prepare-data qwen3_arm2\n" in text


@pytest.mark.parametrize("choice, expected", [
    ({"complete": False, "gate": {"clear": True, "blockers": [], "pending": []}},
     (False, "Wahl des Piloten unvollständig (ausstehend: ?)")),
    ({"complete": True, "gate": {"clear": True, "blockers": [], "pending": ["Runde 2 von cap"]}},
     (False, "Wahl des Piloten unvollständig (ausstehend: Runde 2 von cap)")),
    ({"complete": True, "gate": {"clear": True, "blockers": []}}, (False, "Wahl des Piloten unvollständig (ausstehend: ?)")),
    ({"complete": True, "gate": {"clear": False, "blockers": ["Regel 5: X"], "pending": []}},
     (False, "Blocker: Regel 5: X")),
    ({"complete": True, "gate": {"clear": "ja", "blockers": [], "pending": []}}, (False, "Blocker: (keine genannt)")),
    ({"complete": True, "gate": {"clear": True, "blockers": [], "pending": []}}, (True, "frei")),
])
def test_the_pilot_gate_needs_a_complete_choice_with_nothing_pending(tmp_path, choice, expected):
    path = RunPaths.make(tmp_path, "x").pilot_choice_json
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(choice))
    assert launch.pilot_gate(str(tmp_path), "x") == expected


def test_the_pilot_gate_without_a_readable_choice(tmp_path):
    path = RunPaths.make(tmp_path, "x").pilot_choice_json
    assert launch.pilot_gate(str(tmp_path), "x") == (False, f"keine Wahl des Piloten ({path} fehlt)")
    path.parent.mkdir(parents=True)
    path.write_text("{kaputt")
    assert launch.pilot_gate(str(tmp_path), "x") == (False, f"{path} ist nicht lesbar")


def test_the_timing_constants():
    """Ten minutes between status lines, 30 s grace after SIGTERM, polls every 5 s, 15 log lines."""
    assert (launch.STATUS_INTERVAL_S, launch.STOP_GRACE_S, launch.POLL_S, launch.TAIL_LINES) == (600.0, 30.0, 5.0, 15)
    assert launch.Runtime().interval == 600.0


@pytest.mark.parametrize("line", ["GPU 0, GPU-aaaa, NVIDIA A100", "0, GPU-aaaa", "-1, GPU-aaaa, NVIDIA A100",
                                  "00, GPU-aaaa, NVIDIA A100", "x, GPU-aaaa, NVIDIA A100"])
def test_an_unexpected_line_of_nvidia_smi_is_refused(monkeypatch, line):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    rt = launch.Runtime(nvidia_smi=lambda args: f"1, GPU-bbbb, NVIDIA A100\n{line}\n")
    with pytest.raises(launch.Refusal, match="Unerwartete Zeile von nvidia-smi"):
        launch.discover_gpus(None, rt)


RUNNER = """
import os, sys
from dauerfeuer import launch
pid_file, out = sys.argv[1], sys.argv[2]
child = ("import os, time; open(%r, 'w').write(str(os.getpid())); time.sleep(120)" % pid_file)
rt = launch.Runtime(start=lambda argv, env, log: launch.start_process([sys.executable, "-c", child], env, log))
sys.exit(launch.main(["upstream", "--device", "cpu", "--out", out], rt))
"""


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGHUP])
def test_sigterm_and_sighup_stop_the_launcher_and_its_command(tmp_path, sig):
    """The real launcher in a process of its own, its first command a process that sleeps: SIGTERM
    or SIGHUP to the launcher stops that command too, and the launcher exits with 130."""
    pid_file = tmp_path / "befehl.pid"
    env = {k: v for k, v in os.environ.items() if k not in ("CUDA_VISIBLE_DEVICES", DATA_ROOT_ENV)}
    proc = subprocess.Popen([sys.executable, "-c", RUNNER, str(pid_file), str(tmp_path / "out")], cwd=ROOT, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    child = None
    try:
        for _ in range(1200):
            if pid_file.exists() and pid_file.read_text().strip():
                child = int(pid_file.read_text())
                break
            assert proc.poll() is None, proc.communicate()[0]
            time.sleep(0.05)
        assert child is not None and _alive(child)
        proc.send_signal(sig)
        output, _ = proc.communicate(timeout=60)
        assert proc.returncode == 130, output
        assert not _alive(child)
        assert "daten: prepare-data qwen3_calibration startet" in output and "Abgebrochen.\n" in output
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate()
        if child is not None and _alive(child):
            os.kill(child, signal.SIGKILL)


def test_main_grid_in_cpu_mode_with_a_smoke_config(repo, tmp_path, monkeypatch, capsys):
    """CPU mode with a main config other than the default skips the check of the preregistration
    (smoke runs only); every command gets --device cpu, run-all no --gpus."""
    out = tmp_path / "out"
    frozen_prereg(tmp_path, monkeypatch, frozen=False)
    smoke = tmp_path / "core_copy.yaml"
    smoke.write_text((ROOT / CORE).read_text(encoding="utf-8"), encoding="utf-8")
    plant_bench(out, cfg_path=str(smoke), device="cpu")
    m = Machine(None)
    assert run(m, ["main-grid", "--out", str(out), "--device", "cpu", "--main-config", str(smoke)]) == 0
    assert [r["argv"][3:] for r in m.started] == [
        ["prepare-data", "--config", str(smoke), "--out", str(out), "--device", "cpu"],
        ["run-all", "--config", str(smoke), "--out", str(out), "--device", "cpu"],
        ["report", "--config", str(smoke), "--out", str(out), "--device", "cpu"]]
    assert "Präregistrierung nicht geprüft" in capsys.readouterr().out


# --------------------------------------------------------------------------- archive
def test_archive_keeps_results_and_weights_without_checkpoints_and_pools(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv(DATA_ROOT_ENV, raising=False)
    out = tmp_path / "out"
    files = {
        "runs/x/seed0/train/phase1.ckpt.pt": b"checkpoint",
        "runs/x/seed0/train/phase1.ckpt.pt.k2j3.tmp": b"partial checkpoint",
        "runs/x/seed0/arms/A1/weights.pt": b"weights",
        "runs/x/report/bericht.md": b"# Bericht",
        "runs/x/report/summary.json": b"{}",
        "runs/pools/tag/tokens.bin": b"pool inside runs",
        "launch/hauptraster.log": b"log",
        "data/tag/tokens.bin": b"pool",
        "notiz.txt": b"not under runs or launch",
        "sicherung/dauerfeuer_alt.tar.gz": b"older archive",
    }
    for rel, data in files.items():
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        (out / rel).write_bytes(data)
    m = Machine(None)
    assert run(m, ["archive", "--out", str(out), "--data-root", str(out / "runs" / "pools")]) == 0
    archive = out / "sicherung" / "dauerfeuer_20231114T221320Z.tar.gz"
    with tarfile.open(archive) as tar:
        members = tar.getnames()
        assert members == ["launch/hauptraster.log", "runs/x/report/bericht.md", "runs/x/report/summary.json",
                           "runs/x/seed0/arms/A1/weights.pt"]
        assert tar.extractfile("runs/x/seed0/arms/A1/weights.pt").read() == b"weights"
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    assert (out / "sicherung" / f"{archive.name}.sha256").read_text() == f"{digest}  {archive.name}\n"
    text = capsys.readouterr().out
    assert f"SHA-256: {digest}" in text and f"Größe: {archive.stat().st_size} Bytes" in text
    assert "4 Dateien" in text and "von 0 Token-Pools" in text
    assert not (out / "sicherung" / f"{archive.name}.partial").exists()

    monkeypatch.setenv(DATA_ROOT_ENV, str(out / "runs" / "x" / "report"))  # the data root from the environment
    m.t = 1.0
    assert run(m, ["archive", "--out", str(out)]) == 0
    with tarfile.open(out / "sicherung" / "dauerfeuer_20231114T221321Z.tar.gz") as tar:
        assert tar.getnames() == ["launch/hauptraster.log", "runs/pools/tag/tokens.bin",
                                  "runs/x/seed0/arms/A1/weights.pt"]


def test_archive_keeps_the_evaluation_part_of_every_pool_outside_the_pool_path(tmp_path, monkeypatch, capsys):
    """Of a complete pool (one with a manifest) the archive keeps manifest, evaluation documents and
    held-out stream under pools_ohne_training/<pool>/, never the training tokens and never under the
    pool's own path (an unpacked archive must not look like a complete pool)."""
    from dauerfeuer import pool as pool_module

    assert launch.POOL_KEPT_FILES == (pool_module.MANIFEST_FILE, pool_module.EVAL_DOCS_FILE,
                                      pool_module.STREAM_VAL_FILE)
    assert pool_module.TRAIN_FILE not in launch.POOL_KEPT_FILES
    monkeypatch.delenv(DATA_ROOT_ENV, raising=False)
    out = tmp_path / "out"
    files = {
        "runs/x/seed0/arms/A1/weights.pt": b"weights",
        "data/pythia_tag/manifest.json": b"{}",
        "data/pythia_tag/eval_docs.npy": b"eval documents",
        "data/pythia_tag/stream_val.npy": b"held-out stream",
        "data/pythia_tag/train.int32.bin": b"training tokens",
        "data/half_built/train.int32.bin": b"a pool without manifest is not complete",
        "data/stray.txt": b"not a pool",
    }
    for rel, data in files.items():
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        (out / rel).write_bytes(data)
    assert run(Machine(None), ["archive", "--out", str(out)]) == 0
    with tarfile.open(out / "sicherung" / "dauerfeuer_20231114T221320Z.tar.gz") as tar:
        assert tar.getnames() == ["pools_ohne_training/pythia_tag/eval_docs.npy",
                                  "pools_ohne_training/pythia_tag/manifest.json",
                                  "pools_ohne_training/pythia_tag/stream_val.npy",
                                  "runs/x/seed0/arms/A1/weights.pt"]
        assert tar.extractfile("pools_ohne_training/pythia_tag/eval_docs.npy").read() == b"eval documents"
    text = capsys.readouterr().out
    assert "4 Dateien" in text and "von 1 Token-Pools" in text

    elsewhere = tmp_path / "pools"  # a data root outside OUT
    (elsewhere / "qwen_tag").mkdir(parents=True)
    for name in launch.POOL_KEPT_FILES + (pool_module.TRAIN_FILE,):
        (elsewhere / "qwen_tag" / name).write_bytes(name.encode())
    m = Machine(None)
    m.t = 1.0
    assert run(m, ["archive", "--out", str(out), "--data-root", str(elsewhere)]) == 0
    with tarfile.open(out / "sicherung" / "dauerfeuer_20231114T221321Z.tar.gz") as tar:
        assert [n for n in tar.getnames() if n.startswith("pools_ohne_training/")] == [
            "pools_ohne_training/qwen_tag/eval_docs.npy", "pools_ohne_training/qwen_tag/manifest.json",
            "pools_ohne_training/qwen_tag/stream_val.npy"]


def test_the_archive_is_named_by_utc_time_in_any_time_zone(tmp_path, monkeypatch, capsys):
    out = tmp_path / "out"
    (out / "launch").mkdir(parents=True)
    (out / "launch" / "hauptraster.log").write_text("log")
    monkeypatch.setenv("TZ", "Europe/Berlin")
    time.tzset()
    try:
        assert time.strftime("%H", time.localtime(NOW)) == "23"  # the zone is in effect
        assert run(Machine(None), ["archive", "--out", str(out)]) == 0
    finally:
        monkeypatch.undo()
        time.tzset()
    assert [p.name for p in (out / "sicherung").iterdir() if p.suffix == ".gz"] == ["dauerfeuer_20231114T221320Z.tar.gz"]
