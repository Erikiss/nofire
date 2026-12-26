"""Command line plumbing (no network; where a stage runs, on a tiny random model)."""

from __future__ import annotations

import re
import shlex
import types

import pytest

from dauerfeuer import cli
from dauerfeuer.paths import DATA_ROOT_ENV, RunPaths

YAML = """
name: clitest_step10000
model: {name: some/model, layer: 2, revision: step10000}
data: {dataset: some/dataset, train_files: [a.jsonl], eval_files: [b.jsonl]}
seeds: [0, 1, 2]
arms:
  - {name: A1, rate_cap: 0.07}
  - {name: A2, rate_cap: null, budget_from: A1}
"""


@pytest.fixture()
def cfg_file(tmp_path):
    path = tmp_path / "cfg.yaml"
    path.write_text(YAML)
    return path


def _args(cfg_file, tmp_path, *extra, command="status"):
    return cli.build_parser().parse_args([command, "--config", str(cfg_file), "--out", str(tmp_path / "out"), *extra])


def test_revision_override_renames_the_experiment(cfg_file, tmp_path, monkeypatch):
    monkeypatch.delenv(DATA_ROOT_ENV, raising=False)
    cfg = cli.resolve_config(_args(cfg_file, tmp_path))
    assert cfg.name == "clitest_step10000" and cfg.model.revision == "step10000"
    cfg = cli.resolve_config(_args(cfg_file, tmp_path, "--revision", "step2000"))
    assert cfg.name == "clitest_step2000" and cfg.model.revision == "step2000"


def test_data_root_option_sets_the_pool_location(cfg_file, tmp_path, monkeypatch):
    # the option sets the variable in os.environ (for processes started later); setting it here
    # first makes monkeypatch put back the state from before the test at teardown
    monkeypatch.setenv(DATA_ROOT_ENV, "set by the test, put back at teardown")
    monkeypatch.delenv(DATA_ROOT_ENV)
    cfg = cli.resolve_config(_args(cfg_file, tmp_path, "--data-root", str(tmp_path / "local")))
    assert RunPaths.make(tmp_path / "out", cfg.name).data_root == tmp_path / "local"


def test_seed_subset_must_come_from_the_config(cfg_file, tmp_path):
    """``--seeds``: seeds of the config, in the order given; an empty list, an entry that is not an
    integer, a seed given twice and a seed the config does not plan stop with a message."""
    args = _args(cfg_file, tmp_path, "--seeds", "2,0")
    cfg = cli.resolve_config(args)
    assert cli._seeds(cfg, args) == [2, 0]
    assert cli._seeds(cfg, _args(cfg_file, tmp_path, "--seeds", " 1 , 2")) == [1, 2]
    assert cli._seeds(cfg, _args(cfg_file, tmp_path)) == [0, 1, 2]  # without --seeds: all of them
    for given, message in (("7", r"seeds \[7\] are not in the config \(config seeds: \[0, 1, 2\]\)"),
                           ("", r"--seeds '' names no seed: name at least one seed of the config \(\[0, 1, 2\]\)"),
                           (",", r"--seeds ',' names no seed"),
                           (" , ", r"--seeds ' , ' names no seed"),
                           ("0,0", r"--seeds '0,0': the seeds \[0\] are given more than once"),
                           ("2,1,2,1", r"the seeds \[1, 2\] are given more than once"),
                           ("0,x", r"--seeds '0,x': the entries \['x'\] are not integers"),
                           ("0,,1", r"the entries \[''\] are not integers"),
                           ("1.0", r"the entries \['1.0'\] are not integers")):
        with pytest.raises(SystemExit, match=message):
            cli._seeds(cfg, _args(cfg_file, tmp_path, "--seeds", given))
        with pytest.raises(SystemExit, match=message):  # every command reads --seeds before any work
            cli.main(["status", "--config", str(cfg_file), "--out", str(tmp_path / "out"), "--seeds", given])
    assert not (tmp_path / "out").exists()


def test_status_reads_the_file_system(cfg_file, tmp_path, capsys):
    args = _args(cfg_file, tmp_path)
    cfg = cli.resolve_config(args)
    paths = RunPaths.make(tmp_path / "out", cfg.name)
    paths.weights(1, "A2").parent.mkdir(parents=True)
    paths.weights(1, "A2").write_bytes(b"x")
    paths.train_done(1, 1).parent.mkdir(parents=True)
    paths.train_done(1, 1).write_text("{}")
    summary = cli.stage_status(cfg, args)
    assert summary["seeds"][1]["arms"]["A2"]["weights"] is True
    assert summary["seeds"][1]["arms"]["A1"]["weights"] is False
    assert summary["seeds"][1]["train_done"] == {1: True, 2: False}
    assert summary["seeds"][0]["train_done"] == {1: False, 2: False}
    assert "seed 1" in capsys.readouterr().out


def test_fan_out_runs_one_process_per_seed_and_gpu(cfg_file, tmp_path, monkeypatch):
    started = []

    class FakeProc:
        def __init__(self, cmd, env, stdout, stderr):
            started.append((cmd, env["CUDA_VISIBLE_DEVICES"]))
            self.code = 1 if "--seeds 2" in " ".join(cmd) else 0

        def poll(self):
            return self.code

    monkeypatch.setattr(cli.subprocess, "Popen", FakeProc)
    monkeypatch.setattr(cli.time, "sleep", lambda s: None)
    argv = ["train", "--config", str(cfg_file), "--out", str(tmp_path / "out"), "--gpus", "3,5", "--seeds=0,1,2",
            "--phases", "1", "--force"]
    args = cli.build_parser().parse_args(argv)
    cfg = cli.resolve_config(args)
    with pytest.raises(SystemExit) as err:  # the fake fails seed 2
        cli.fan_out("train", cfg, args, argv)
    assert "[2]" in str(err.value)
    assert [gpu for _, gpu in started] == ["3", "5", "3"]
    for (cmd, _), seed in zip(started, (0, 1, 2)):
        tail = cmd[3:]
        assert tail[0] == "train" and tail[-4:] == ["--seeds", str(seed), "--device", "cuda"]
        assert "--gpus" not in tail and not any(t.startswith("--seeds=") for t in tail)
        assert "--phases" in tail and "--force" in tail and tail.count("--seeds") == 1


def test_pilot_command_and_the_accept_flag(cfg_file, tmp_path):
    parser = cli.build_parser()
    assert parser.parse_args(["pilot", "--config", str(cfg_file), "--out", "o"]).command == "pilot"
    for command in ("train", "run-seeds", "run-all"):
        args = parser.parse_args([command, "--config", str(cfg_file), "--out", "o", "--accept-pilot-blockers"])
        assert args.accept_pilot_blockers is True
        assert parser.parse_args([command, "--config", str(cfg_file), "--out", "o"]).accept_pilot_blockers is False
    for command in ("pilot", "evaluate", "status"):  # only training goes ahead despite blockers
        with pytest.raises(SystemExit):
            parser.parse_args([command, "--config", str(cfg_file), "--out", "o", "--accept-pilot-blockers"])


def test_a_config_without_pilot_needs_no_choice(cfg_file, tmp_path, capsys):
    args = _args(cfg_file, tmp_path, command="run-all")
    cfg = cli.resolve_config(args)
    assert cfg.pilot is None
    cli.check_pilot_choice(cfg, args)  # nothing to check: the arms carry their own settings
    summary = cli.stage_status(cfg, _args(cfg_file, tmp_path))
    out = capsys.readouterr().out
    assert summary["pilot"] is None and "pilot choice" not in out
    assert summary["pool"] == "missing" and "token pool" in out and ": missing" in out
    assert summary["planned"] == {"A1": [0, 1, 2], "A2": [0, 1, 2]}


def test_fan_out_passes_the_accept_flag_to_every_seed(cfg_file, tmp_path, monkeypatch):
    started = []

    class FakeProc:
        def __init__(self, cmd, env, stdout, stderr):
            started.append(cmd)

        def poll(self):
            return 0

    monkeypatch.setattr(cli.subprocess, "Popen", FakeProc)
    monkeypatch.setattr(cli.time, "sleep", lambda s: None)
    argv = ["run-seeds", "--config", str(cfg_file), "--out", str(tmp_path / "out"), "--gpus", "0,1",
            "--accept-pilot-blockers"]
    args = cli.build_parser().parse_args(argv)
    cli.fan_out("run-seeds", cli.resolve_config(args), args, argv)
    assert len(started) == 3 and all("--accept-pilot-blockers" in cmd for cmd in started)


def test_pilot_runs_only_on_a_config_with_a_pilot_of_its_own(cfg_file, tmp_path):
    """``dauerfeuer pilot`` stops with a message instead of a traceback on a config without a
    pilot or with the pilot of another experiment, and refuses --seeds, --arms and --gpus
    (it trains its own seed and arms in one process).  Nothing is written."""
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match=r"clitest_step10000 has no pilot section"):
        cli.main(["pilot", "--config", str(cfg_file), "--out", str(out)])
    source = tmp_path / "source.yaml"
    source.write_text(YAML + "pilot: {source: clitest_core}\n")
    with pytest.raises(SystemExit, match=r"settings come from the pilot of clitest_core; run that one: `dauerfeuer "
                                         r"pilot --config <config of clitest_core> --out "):
        cli.main(["pilot", "--config", str(source), "--out", str(out)])
    own = tmp_path / "own.yaml"
    own.write_text(YAML.replace("seeds: [0, 1, 2]", "seeds: [0, 1, 2]\ndesign: {kind: exploratory, cap: A1}")
                   + "pilot: {seed: 100, steps: 5}\n")
    for option in (["--seeds", "0"], ["--seeds", "100"], ["--arms", "A1"], ["--gpus", "0,1"]):
        with pytest.raises(SystemExit, match=rf"pilot: {option[0]} do not apply"):
            cli.main(["pilot", "--config", str(own), "--out", str(out), *option])
    assert not out.exists()


def test_the_main_grid_stops_before_any_work_until_its_calibration_passed(cfg_file, tmp_path, monkeypatch):
    """A config with ``design.calibration`` (the main grid) stops before any work -- before the
    token pool is built, nothing written -- while the calibration's ``report/calibration.json``
    is missing (or pending, or failed: tests/test_pilot.py); ``--accept-calibration`` lets it go
    ahead and reaches every process of a fan-out over GPUs."""
    main_cfg = tmp_path / "main.yaml"
    main_cfg.write_text(YAML + "design: {kind: main_grid, cap: A1, budget: A2, calibration: clitest_cal}\n")
    out = tmp_path / "out"
    for command in ("train", "run-seeds", "run-all"):
        with pytest.raises(SystemExit, match=r"clitest_step10000: the calibration \(clitest_cal\) has not passed: "
                                             r"\['Die Kalibrierung \(clitest_cal\) fehlt.*--accept-calibration"):
            cli.main([command, "--config", str(main_cfg), "--out", str(out)])
    assert not out.exists()
    started = []

    class FakeProc:
        def __init__(self, cmd, env, stdout, stderr):
            started.append(cmd)

        def poll(self):
            return 0

    monkeypatch.setattr(cli.subprocess, "Popen", FakeProc)
    monkeypatch.setattr(cli.time, "sleep", lambda s: None)
    monkeypatch.setattr(cli, "baselines_before_fan_out", lambda cfg, args, force: started.append("baselines"))
    cli.main(["run-seeds", "--config", str(main_cfg), "--out", str(out), "--gpus", "0,1", "--accept-calibration"])
    assert started[0] == "baselines"
    assert len(started) == 4 and all("--accept-calibration" in cmd for cmd in started[1:])


# ---------------------------------------------------------------------------- wave 2b
def _fake_fan_out(monkeypatch, events: list) -> None:
    """``Popen`` that records the command of each process and exits 0; ``baselines_before_fan_out``
    that records its call."""

    class FakeProc:
        def __init__(self, cmd, env, stdout, stderr):
            events.append(("process", cmd[3], cmd[cmd.index("--seeds") + 1], env["CUDA_VISIBLE_DEVICES"]))

        def poll(self):
            return 0

    monkeypatch.setattr(cli.subprocess, "Popen", FakeProc)
    monkeypatch.setattr(cli.time, "sleep", lambda s: None)
    monkeypatch.setattr(cli, "baselines_before_fan_out",
                        lambda cfg, args, force: events.append(("baselines", args.command, force)))


@pytest.mark.parametrize("argv, baselines", [
    (["evaluate"], ("baselines", "evaluate", False)),
    (["evaluate", "--force"], ("baselines", "evaluate", True)),
    (["paircheck"], ("baselines", "paircheck", False)),
    (["paircheck", "--force"], ("baselines", "paircheck", False)),  # the pair check never forces the baselines
    (["run-seeds"], ("baselines", "run-seeds", False)),
    (["run-seeds", "--force"], ("baselines", "run-seeds", True)),
    (["train"], None),
    (["decompose"], None),
])
def test_the_baselines_are_written_once_before_the_seeds_fan_out(cfg_file, tmp_path, monkeypatch, argv, baselines):
    """Before evaluate, paircheck or run-seeds fan out over GPUs, the native baselines are computed
    (or checked) once (``baselines_before_fan_out``, forced only by a forced ``evaluate`` or
    ``run-seeds`` on every seed of the config); training and decomposition do not read them.  With
    one seed and ``--gpus`` the command is a fan-out of one, on the first GPU of ``--gpus`` (the
    baselines likewise; ``--device`` does not apply), and the calling process opens no session;
    ``--force`` with that one seed, a proper subset of the config's seeds, does not force the
    baselines (W3b P2.6).  Without ``--gpus`` the command runs in this process, on ``--device``,
    and starts no other process."""
    events: list = []
    _fake_fan_out(monkeypatch, events)
    monkeypatch.setattr(cli, "_session", lambda cfg, args, **kw: pytest.fail("the calling process opened a session"))
    cli.main([argv[0], "--config", str(cfg_file), "--out", str(tmp_path / "out"), "--gpus", "0,1", *argv[1:]])
    processes = [("process", argv[0], str(seed), gpu) for seed, gpu in ((0, "0"), (1, "1"), (2, "0"))]
    assert events == ([baselines] if baselines else []) + processes
    del events[:]
    cli.main([argv[0], "--config", str(cfg_file), "--out", str(tmp_path / "out"), "--gpus", "3,5", "--seeds", "1",
              "--device", "cpu", *argv[1:]])
    assert events == ([(*baselines[:2], False)] if baselines else []) + [("process", argv[0], "1", "3")]
    del events[:]
    devices = []
    monkeypatch.setattr(cli, "_session", lambda cfg, args, **kw: devices.append(args.device) or "session")
    monkeypatch.setattr(cli, "run_stage", lambda stage, sess, cfg, args: events.append((stage, args.seeds)) or {})
    cli.main([argv[0], "--config", str(cfg_file), "--out", str(tmp_path / "out"), "--seeds", "1", "--device", "cpu",
              *argv[1:]])
    stages = list(cli.SEED_STAGES) if argv[0] == "run-seeds" else [argv[0]]
    assert events == [(stage, "1") for stage in stages] and devices == ["cpu"]


def _tiny_config_file(tmp_path, cfg):
    """``cfg`` as a config file (its design gives nothing: kind null is allowed)."""
    import yaml

    from dauerfeuer.config import config_to_dict

    path = tmp_path / f"{cfg.name}.yaml"
    path.write_text(yaml.safe_dump(config_to_dict(cfg)), encoding="utf-8")
    return path


def _run_baselines_process_here(monkeypatch, sess, started: list) -> None:
    """``Popen`` whose baselines process (``evaluate --baselines-only``) runs the command line the
    parent built through ``cli.main`` in this interpreter, on the tiny session ``sess`` (the only
    session anyone may open, and only inside that process); every process is recorded as (command
    line after ``python -m dauerfeuer.cli``, ``CUDA_VISIBLE_DEVICES``) and exits 0."""
    inside = []

    def child_session(cfg, args, **kw):
        assert inside, "the calling process opened a session"
        assert args.device == "cuda" and cfg.name == sess.cfg.name
        return sess

    class FakeProc:
        def __init__(self, cmd, env, stdout, stderr):
            assert cmd[:3] == [cli.sys.executable, "-m", "dauerfeuer.cli"]
            started.append((cmd[3:], env["CUDA_VISIBLE_DEVICES"]))
            if "--baselines-only" in cmd:
                inside.append(True)
                try:
                    cli.main(cmd[3:])
                finally:
                    inside.pop()

        def poll(self):
            return 0

    monkeypatch.setattr(cli, "_session", child_session)
    monkeypatch.setattr(cli.subprocess, "Popen", FakeProc)
    monkeypatch.setattr(cli.time, "sleep", lambda s: None)


def test_the_fan_out_finds_the_baselines_its_baselines_process_wrote(tmp_path, monkeypatch, capsys):
    """``evaluate --gpus 0,1`` on a tiny session: the calling process opens no session; one process
    on GPU 0 (``evaluate --baselines-only``, run here through ``cli.main``) writes the baselines
    once, then the processes of the seeds start.  What a process of a seed then does
    (``run_baselines`` without force, as ``evaluate`` without ``--force`` and the pair check)
    returns them without writing (the files stay byte for byte); started again without
    ``--force`` nothing is written, with ``--force`` the baselines process recomputes them (same
    bytes of the NPZ: deterministic), and the processes again find them complete."""
    from conftest import make_session
    from dauerfeuer import evaluate
    from dauerfeuer.utils import sha256_file

    sess = make_session(tmp_path / "out")
    config = str(_tiny_config_file(tmp_path, sess.cfg))
    out = str(tmp_path / "out")
    started: list = []
    _run_baselines_process_here(monkeypatch, sess, started)
    cli.main(["evaluate", "--config", config, "--out", out, "--gpus", "0,1"])
    experiment = ["--config", config, "--out", out]
    assert started == [
        (["evaluate", *experiment, "--baselines-only", "--device", "cuda"], "0"),
        (["evaluate", *experiment, "--seed-from-fan-out", "--seeds", "0", "--device", "cuda"], "0"),
        (["evaluate", *experiment, "--seed-from-fan-out", "--seeds", "1", "--device", "cuda"], "1")]
    paths = sess.paths
    assert (paths.root / "logs" / "baselines.log").exists()
    # what the baselines process logs: the file it wrote, with the SHA-256 of the NPZ
    assert (f"{{'baselines': '{paths.baselines_json}', 'npz_sha256': '{sha256_file(paths.baselines_npz)}', "
            "'links_sha256': '") in capsys.readouterr().out
    written = (paths.baselines_json.read_bytes(), paths.baselines_npz.read_bytes())
    stamp = {k: v for k, v in sess.stamp().items() if k != "provenance"}
    stored = evaluate.run_baselines(sess)
    assert {k: stored[k] for k in stamp} == stamp
    assert (paths.baselines_json.read_bytes(), paths.baselines_npz.read_bytes()) == written
    links, source = evaluate.strong_link_list(sess)  # what the pair check reads
    assert source == "baselines" and evaluate.links_sha256(links) == stored["links_sha256"]
    mtime = paths.baselines_json.stat().st_mtime_ns
    cli.main(["evaluate", "--config", config, "--out", out, "--gpus", "0,1"])  # stored and current: nothing written
    assert paths.baselines_json.stat().st_mtime_ns == mtime
    del started[:]
    cli.main(["evaluate", "--config", config, "--out", out, "--gpus", "0,1", "--force"])
    assert started[0] == (["evaluate", *experiment, "--force", "--baselines-only", "--device", "cuda"], "0")
    assert paths.baselines_json.stat().st_mtime_ns != mtime
    mtime = paths.baselines_json.stat().st_mtime_ns
    assert evaluate.run_baselines(sess)["npz_sha256"] == stored["npz_sha256"]  # deterministic
    assert paths.baselines_json.stat().st_mtime_ns == mtime  # a process of a seed finds them complete


def test_run_all_over_gpus_uses_no_gpu_in_the_calling_process(cfg_file, tmp_path, monkeypatch):
    """``run-all --gpus 2,3``: the baselines are computed by one process on GPU 2 (the first of
    ``--gpus``), the seeds by one process each on GPUs 2, 3, 2, the comparison by one process on
    GPU 2 after the seeds, the report (no model, no GPU) here; this process opens no session.
    The process of a seed is marked ``--seed-from-fan-out`` when the command named no
    ``--seeds``, and ``--baselines-from-fan-out`` when the command gives ``--force`` or
    ``--force-baselines``: the baselines process alone forces the baselines where the command
    forces them (``--force`` on every seed of the config, or ``--force-baselines``; ``--force``
    with a proper subset of the seeds only checks them, W3b P2.6), and the processes of the seeds
    only check them and leave the line of the forced subset to the calling process (review of
    W3c, L-F4: before, the processes of a forced subset were unmarked and each logged that line
    again, naming its own seed).  The options that define the experiment and ``--force`` (where it
    forces the baselines) reach the baselines process as given.  On a proper subset of the seeds
    no comparison process starts (W3c L.2; before, one ran with ``--seeds`` of the subset), and the
    report is the interim report of the subset."""
    from dauerfeuer import report

    started, reports = [], []

    class FakeProc:
        def __init__(self, cmd, env, stdout, stderr):
            assert cmd[:3] == [cli.sys.executable, "-m", "dauerfeuer.cli"]
            started.append((cmd[3:], env["CUDA_VISIBLE_DEVICES"]))

        def poll(self):
            return 0

    def no_session(cfg, args, **kw):
        raise AssertionError("the calling process opened a session")

    monkeypatch.setattr(cli.subprocess, "Popen", FakeProc)
    monkeypatch.setattr(cli.time, "sleep", lambda s: None)
    monkeypatch.setattr(cli, "_session", no_session)
    monkeypatch.setattr(cli, "stage_prepare_data", lambda cfg, args: {})
    monkeypatch.setattr(report, "run_report", lambda cfg, out, **kw: reports.append((cfg.name, kw)) or {})
    config, out = str(cfg_file), str(tmp_path / "out")
    cli.main(["run-all", "--config", config, "--out", out, "--gpus", "2,3"])
    experiment = ["--config", config, "--out", out]
    seed = ["run-seeds", *experiment, "--seed-from-fan-out", "--seeds"]
    assert started == [(["evaluate", *experiment, "--baselines-only", "--device", "cuda"], "2"),
                       ([*seed, "0", "--device", "cuda"], "2"), ([*seed, "1", "--device", "cuda"], "3"),
                       ([*seed, "2", "--device", "cuda"], "2"),
                       (["compare", *experiment, "--device", "cuda"], "2")]
    assert reports == [("clitest_step10000", {"force": False})]
    logs = RunPaths.make(out, "clitest_step10000").root / "logs"
    assert sorted(p.name for p in logs.iterdir()) == ["baselines.log", "compare.log", "run-seeds_seed0.log",
                                                      "run-seeds_seed1.log", "run-seeds_seed2.log"]

    # named seeds (a proper subset), forced, another revision and token pool location: the options as given;
    # --force does not force the baselines of a subset of the seeds, --force-baselines does; the processes of the
    # seeds are marked either way (review of W3c, L-F4)
    monkeypatch.setenv(DATA_ROOT_ENV, "set by the test, put back at teardown")
    data_root = str(tmp_path / "pool")
    experiment = ["--config", config, "--out", out, "--data-root", data_root, "--revision", "step2000"]
    for extra, forced in (([], False), (["--force-baselines"], True)):
        del started[:], reports[:]
        cli.main(["run-all", "--config", config, "--out", out, "--gpus=2,3", "--force", "--seeds", "2,1", "--data-root",
                  data_root, "--revision", "step2000", "--accept-pilot-blockers", *extra])
        seed = ["run-seeds", "--config", config, "--out", out, "--force", "--data-root", data_root, "--revision",
                "step2000", "--accept-pilot-blockers", *extra, "--baselines-from-fan-out", "--seeds"]
        assert started == [(["evaluate", *experiment, *(["--force"] if forced else []), "--baselines-only", "--device",
                             "cuda"], "2"),
                           ([*seed, "2", "--device", "cuda"], "2"), ([*seed, "1", "--device", "cuda"], "3")], extra
        assert reports == [("clitest_step2000", {"force": True, "seeds": [1, 2]})]


def test_a_failed_baselines_process_stops_the_fan_out_before_any_seed(cfg_file, tmp_path, monkeypatch):
    """The baselines process fails: no process of a seed starts, and the message names the log
    with its last lines."""
    started = []

    class FakeProc:
        def __init__(self, cmd, env, stdout, stderr):
            started.append(cmd[3])
            stdout.write("RuntimeError: CUDA out of memory\n")
            stdout.flush()

        def poll(self):
            return 1

    monkeypatch.setattr(cli.subprocess, "Popen", FakeProc)
    monkeypatch.setattr(cli.time, "sleep", lambda s: None)
    out = tmp_path / "out"
    log_file = RunPaths.make(out, "clitest_step10000").root / "logs" / "baselines.log"
    for command in ("evaluate", "paircheck", "run-seeds", "run-all"):
        if command == "run-all":
            monkeypatch.setattr(cli, "stage_prepare_data", lambda cfg, args: {})
        with pytest.raises(SystemExit, match=re.escape(f"baselines FAILED with exit code 1; last lines of {log_file}:\n"
                                                       "RuntimeError: CUDA out of memory")):
            cli.main([command, "--config", str(cfg_file), "--out", str(out), "--gpus", "0,1"])
        assert started == ["evaluate"], command
        del started[:]
        log_file.unlink()


def test_baselines_only_takes_no_seed_arm_or_gpu(cfg_file, tmp_path, monkeypatch):
    """``evaluate --baselines-only`` refuses ``--seeds``, ``--arms`` and ``--gpus`` before any work
    (no session, nothing written); the option exists only for ``evaluate``."""
    monkeypatch.setattr(cli, "_session", lambda cfg, args, **kw: pytest.fail("a session was opened"))
    out = tmp_path / "out"
    for option in (["--seeds", "0"], ["--arms", "A1"], ["--gpus", "0,1"], ["--seeds", "1", "--gpus", "0,1"]):
        given = ", ".join(o for o in option if o.startswith("--"))
        with pytest.raises(SystemExit, match=re.escape(f"evaluate --baselines-only: {given} do not apply")):
            cli.main(["evaluate", "--config", str(cfg_file), "--out", str(out), "--baselines-only", *option])
    for command in ("decompose", "paircheck", "run-seeds"):
        with pytest.raises(SystemExit):
            cli.build_parser().parse_args([command, "--config", str(cfg_file), "--out", str(out), "--baselines-only"])
    assert not out.exists()


def test_report_gets_the_seed_subset_only_with_seeds(cfg_file, tmp_path, monkeypatch):
    """``report --seeds`` naming a proper subset passes it to ``report.run_report`` (``seeds=``, in
    the order of the config); without ``--seeds``, and with ``--seeds`` naming every seed of the
    config, the call is the one of the full report (no ``seeds``).  ``run-all --seeds`` reports
    the same way; on a proper subset it does not run its compare step (W3c L.2; before, the
    comparison ran on the subset and replaced the file of every pair), with every seed named it
    runs it with the seeds as given."""
    from dauerfeuer import report

    calls = []
    monkeypatch.setattr(report, "run_report", lambda cfg, out, **kw: calls.append(kw) or {"report": kw})
    out = str(tmp_path / "out")
    cli.main(["report", "--config", str(cfg_file), "--out", out])
    cli.main(["report", "--config", str(cfg_file), "--out", out, "--seeds", "2,0"])
    cli.main(["report", "--config", str(cfg_file), "--out", out, "--seeds", "1", "--force"])
    cli.main(["report", "--config", str(cfg_file), "--out", out, "--seeds", "2,0,1"])  # every seed: the full report
    assert calls == [{"force": False}, {"force": False, "seeds": [0, 2]}, {"force": True, "seeds": [1]},
                     {"force": False}]
    for bad in ("0,0", "", "5"):
        with pytest.raises(SystemExit):
            cli.main(["report", "--config", str(cfg_file), "--out", out, "--seeds", bad])
    assert len(calls) == 4

    stages = []
    monkeypatch.setattr(cli, "stage_prepare_data", lambda cfg, args: {})
    monkeypatch.setattr(cli, "_session", lambda cfg, args, **kw: "session")
    monkeypatch.setattr(cli, "run_stage", lambda stage, sess, cfg, args: stages.append((stage, cli._seeds(cfg, args)))
                        or {})
    cli.main(["run-all", "--config", str(cfg_file), "--out", out, "--seeds", "2,1"])
    assert stages == [(s, [2, 1]) for s in ("train", "evaluate", "decompose", "paircheck")]
    assert calls[-1] == {"force": False, "seeds": [1, 2]}
    del stages[:]
    cli.main(["run-all", "--config", str(cfg_file), "--out", out, "--seeds", "1,2,0"])
    assert stages == [(s, [1, 2, 0]) for s in ("train", "evaluate", "decompose", "paircheck", "compare")]
    assert calls[-1] == {"force": False}


def test_pairs_the_config_does_not_plan_are_named_when_the_command_named_them(cfg_file, tmp_path, monkeypatch,
                                                                            capsys):
    """A stage summary with ``not_planned`` pairs gets the German line "nicht geplant und
    übersprungen: Seed s, Arm a" (one entry per pair, in the summary's order) when the command
    named the pairs it asks for (``--seeds`` as the user gave it, or ``--arms``); a command that
    names neither, and the process of one seed of a fan-out of such a command
    (``--seed-from-fan-out``), gets none; nor does an empty list or no list.  ``compare`` takes no
    proper subset of the seeds or arms (W3c L.2: it stops before any work), so it is asked with
    every seed or arm named."""
    left_out = {"decomposed": [[0, "A2"]], "not_planned": [[1, "A1"], [2, "A2"]]}
    monkeypatch.setattr(cli, "_session", lambda cfg, args, **kw: "session")
    monkeypatch.setattr(cli, "run_stage", lambda stage, sess, cfg, args: dict(left_out))
    out = str(tmp_path / "out")
    line = "nicht geplant und übersprungen: Seed 1, Arm A1; Seed 2, Arm A2\n"
    for options, named, whole in (([], False, True), (["--seeds", "1,2"], True, False),
                                  (["--arms", "A1,A2"], True, True),
                                  (["--seed-from-fan-out", "--seeds", "1"], False, False),
                                  (["--seed-from-fan-out", "--seeds", "1", "--arms", "A1"], True, False),
                                  (["--seeds", "2,0,1"], True, True),
                                  (["--seeds", "1,2,0", "--arms", "A2,A1"], True, True)):
        for command in ("decompose", "compare"):
            argv = [command, "--config", str(cfg_file), "--out", out, *options]
            if command == "compare" and not whole:
                with pytest.raises(SystemExit, match=r"^compare: --seeds .*belongs to the whole experiment"):
                    cli.main(argv)
                continue
            cli.main(argv)
            text = capsys.readouterr().out
            assert (line in text) is named and text.count("nicht geplant") == int(named), (command, options)
    for summary in ({"compared": 3, "not_planned": []}, {"evaluated": [[0, "A1"]]}):
        monkeypatch.setattr(cli, "run_stage", lambda stage, sess, cfg, args, s=summary: s)
        cli.main(["evaluate", "--config", str(cfg_file), "--out", out, "--seeds", "1"])
        assert "nicht geplant" not in capsys.readouterr().out


def _cut_session(tmp_path, monkeypatch):
    """A tiny session without trained arms of a config whose arms A1c5 and A2c5 are planned for
    seed 0 only (seeds 0 and 1; cut 1 of docs/praeregistrierung.md, section 12), its config file,
    and ``_session`` returning it."""
    from conftest import make_session, tiny_cfg
    from dauerfeuer.config import ArmSpec

    arms = [ArmSpec(name="A1", rate_cap=0.2), ArmSpec(name="A2", rate_cap=None, budget_from="A1"),
            ArmSpec(name="A1c5", rate_cap=0.2, seeds=[0]),
            ArmSpec(name="A2c5", rate_cap=None, budget_from="A1c5", seeds=[0])]
    sess = make_session(tmp_path / "out", cfg=tiny_cfg(name="cut", arms=arms, seeds=(0, 1)))
    monkeypatch.setattr(cli, "_session", lambda cfg, args, **kw: sess)
    return sess, str(_tiny_config_file(tmp_path, sess.cfg))


# the German line of each stage on the cut session, by the options of the command (None: no line)
NAMED = {
    ("evaluate", ()): None,
    ("evaluate", ("--seeds", "1")): "Seed 1, Arm A1c5; Seed 1, Arm A2c5",
    ("evaluate", ("--seeds", "1,0")): "Seed 1, Arm A1c5; Seed 1, Arm A2c5",
    ("evaluate", ("--arms", "A2c5")): "Seed 1, Arm A2c5",
    ("evaluate", ("--seed-from-fan-out", "--seeds", "1")): None,
    ("evaluate", ("--seed-from-fan-out", "--seeds", "1", "--arms", "A1c5,A1")): "Seed 1, Arm A1c5",
    ("decompose", ()): None,
    ("decompose", ("--seeds", "1")): "Seed 1, Arm A2c5",
    ("decompose", ("--seed-from-fan-out", "--seeds", "1")): None,
    ("paircheck", ()): None,
    ("paircheck", ("--seeds", "1")): None,  # the arms of the pair check (A1, A2) are planned for seed 1
    ("paircheck", ("--arms", "A1c5")): "Seed 1, Arm A1c5",
    ("compare", ()): None,
    # compare takes no proper subset of the seeds or arms (W3c L.2): every seed named, or every arm
    ("compare", ("--seeds", "1,0")): "Seed 1, Arm A2c5",
    ("compare", ("--arms", "A2c5,A1c5,A2,A1")): None,
}


def test_a_cut_arm_is_skipped_silently_unless_the_command_named_it(tmp_path, monkeypatch, capsys):
    """The stages on a tiny session whose config plans A1c5 and A2c5 for seed 0 only (seeds 0 and
    1), through ``cli.main``: a command that names neither ``--seeds`` nor ``--arms`` works on
    what the config plans and says nothing about the cut pairs (the stage gets no seeds and lists
    none: ``'not_planned': []``); a command that names them gets the German line with the pairs
    it asked for that the config does not plan (``NAMED``); the process of one seed of a fan-out
    of a command without ``--seeds`` says nothing either.  ``run-seeds`` (training replaced by a
    stub, the other stages real) names the pairs of each stage the same way."""
    from dauerfeuer import train

    sess, config = _cut_session(tmp_path, monkeypatch)

    def german_lines(argv: list[str]) -> list[str]:
        cli.main([*argv[:1], "--config", config, "--out", str(tmp_path / "out"), *argv[1:]])
        text = capsys.readouterr().out
        if len(argv) == 1:  # the stages got no seeds and no arms: every not_planned list is empty
            assert "'not_planned': []" in text and "'not_planned': [" not in text.replace("'not_planned': []", ""), argv
        return [line.split("] ", 1)[1] for line in text.splitlines() if "nicht geplant" in line]

    for (stage, options), expected in NAMED.items():
        lines = german_lines([stage, *options])
        assert lines == ([] if expected is None else [f"nicht geplant und übersprungen: {expected}"]), (stage, options)
    monkeypatch.setattr(train, "run_training", lambda s, **kw: {"trained": [], "skipped": []})
    assert german_lines(["run-seeds"]) == []
    assert german_lines(["run-seeds", "--seed-from-fan-out", "--seeds", "1"]) == []
    # evaluate, decompose and the pair check each name the pair the command asked for
    assert german_lines(["run-seeds", "--arms", "A1c5"]) == ["nicht geplant und übersprungen: Seed 1, Arm A1c5"] * 3


# ---------------------------------------------------------------------------- wave 2c
def _record_processes(monkeypatch, started: list) -> None:
    """``Popen`` that records every process (command line after ``python -m dauerfeuer.cli``,
    ``CUDA_VISIBLE_DEVICES``) and exits 0; the calling process may not open a session."""

    class FakeProc:
        def __init__(self, cmd, env, stdout, stderr):
            assert cmd[:3] == [cli.sys.executable, "-m", "dauerfeuer.cli"]
            started.append((cmd[3:], env["CUDA_VISIBLE_DEVICES"]))

        def poll(self):
            return 0

    monkeypatch.setattr(cli.subprocess, "Popen", FakeProc)
    monkeypatch.setattr(cli.time, "sleep", lambda s: None)
    monkeypatch.setattr(cli, "_session", lambda cfg, args, **kw: pytest.fail("the calling process opened a session"))


# (command, options) -> what the processes are: the GPUs of the seeds' processes, whether the baselines
# process runs (and is forced), whether the seeds' processes carry --baselines-from-fan-out
FAN_OUTS = [
    # command, options, seeds and their GPUs, baselines process (None: none; else forced?), marker on the seeds
    ("evaluate", [], [("0", "0"), ("1", "1"), ("2", "0")], False, False),
    ("evaluate", ["--force"], [("0", "0"), ("1", "1"), ("2", "0")], True, True),
    # --force with a proper subset of the seeds does not force the baselines (W3b P2.6); its processes of the seeds
    # are marked all the same and leave the line of the subset to the calling process (review of W3c, L-F4) ...
    ("evaluate", ["--force", "--seeds", "1"], [("1", "0")], False, True),
    # ... with every seed named it does, and --force-baselines does with any seeds
    ("evaluate", ["--force", "--seeds", "2,0,1"], [("2", "0"), ("0", "1"), ("1", "0")], True, True),
    ("evaluate", ["--force-baselines", "--seeds", "1"], [("1", "0")], True, True),
    ("evaluate", ["--force-baselines"], [("0", "0"), ("1", "1"), ("2", "0")], True, True),
    ("run-seeds", [], [("0", "0"), ("1", "1"), ("2", "0")], False, False),
    ("run-seeds", ["--force"], [("0", "0"), ("1", "1"), ("2", "0")], True, True),
    ("run-seeds", ["--force", "--seeds", "2"], [("2", "0")], False, True),
    ("run-seeds", ["--force", "--force-baselines", "--seeds", "2"], [("2", "0")], True, True),
    ("run-all", [], [("0", "0"), ("1", "1"), ("2", "0")], False, False),
    ("run-all", ["--force"], [("0", "0"), ("1", "1"), ("2", "0")], True, True),
    ("run-all", ["--force", "--seeds", "1"], [("1", "0")], False, True),
    ("run-all", ["--force-baselines", "--force", "--seeds", "1"], [("1", "0")], True, True),
    # W3c L.1: a proper subset of the arms does not force the baselines either, every arm named does; run-seeds and
    # run-all take --force only with every arm (review of W3c, L-F1: TRAINING_REFUSED), --force-baselines with any
    ("evaluate", ["--force", "--arms", "A2"], [("0", "0"), ("1", "1"), ("2", "0")], False, True),
    ("evaluate", ["--force", "--arms", "A2,A1"], [("0", "0"), ("1", "1"), ("2", "0")], True, True),
    ("run-seeds", ["--arms", "A1"], [("0", "0"), ("1", "1"), ("2", "0")], False, False),
    ("run-seeds", ["--force-baselines", "--arms", "A1"], [("0", "0"), ("1", "1"), ("2", "0")], True, True),
    ("run-seeds", ["--force", "--arms", "A2,A1"], [("0", "0"), ("1", "1"), ("2", "0")], True, True),
    ("run-all", ["--arms", "A2"], [("0", "0"), ("1", "1"), ("2", "0")], False, False),
    ("run-all", ["--force", "--seeds", "2,0,1", "--arms", "A1,A2"], [("2", "0"), ("0", "1"), ("1", "0")], True, True),
    ("run-all", ["--force-baselines", "--seeds", "1", "--arms", "A2"], [("1", "0")], True, True),
    ("paircheck", ["--force"], [("0", "0"), ("1", "1"), ("2", "0")], False, False),  # never forces them
    ("paircheck", ["--force", "--seeds", "1"], [("1", "0")], False, False),
    ("train", ["--force"], [("0", "0"), ("1", "1"), ("2", "0")], None, False),  # does not read them
    ("decompose", ["--force", "--seeds", "1"], [("1", "0")], None, False),
]


@pytest.mark.parametrize("command, options, seeds, baselines, marked", FAN_OUTS)
def test_the_command_lines_of_a_fan_out(cfg_file, tmp_path, monkeypatch, command, options, seeds, baselines, marked):
    """The exact command line of every process of a fan-out over ``--gpus 0,1``.  The baselines
    process (``evaluate``, ``paircheck``, ``run-seeds``, ``run-all``) runs first, on GPU 0, with
    ``--force`` only where ``evaluate``, ``run-seeds`` or ``run-all`` forces the baselines:
    ``--force`` on the whole experiment (every seed and every arm of the config), or
    ``--force-baselines`` (W3b P2.6, W3c L.1).  The processes of the seeds of exactly these three
    commands carry ``--baselines-from-fan-out`` besides the command's own options where the command
    gives ``--force`` or ``--force-baselines``: they do not force the baselines, and do not log the
    line of a forced subset again (review of W3c, L-F4: before, the marker went with forced
    baselines only, and the processes of a forced subset logged the line of the calling process
    again, each naming its own seed); without ``--force`` and ``--force-baselines`` the lines are
    those of the code before this marker existed.  A single seed is a fan-out of one on GPU
    0.  The comparison of ``run-all`` runs after the seeds, on GPU 0, unmarked, on the whole
    experiment only (W3c L.2: not with a proper subset of the seeds or of the arms).  Every line of a
    seed parses to that seed, on ``cuda``, without ``--gpus`` (so that no process of a seed fans
    out again).  The marker given by hand to ``evaluate`` or ``run-seeds`` itself changes no line
    (it is removed, then set by the rule above)."""
    from dauerfeuer import report

    started: list = []
    _record_processes(monkeypatch, started)
    monkeypatch.setattr(cli, "stage_prepare_data", lambda cfg, args: {})
    monkeypatch.setattr(report, "run_report", lambda cfg, out, **kw: {})
    config, out = str(cfg_file), str(tmp_path / "out")
    cli.main([command, "--config", config, "--out", out, "--gpus", "0,1", *options])
    experiment = ["--config", config, "--out", out]
    force = ["--force"] if "--force" in options else []
    named = "--seeds" in options
    own = [t for i, t in enumerate(options) if "--seeds" not in (t, options[i - 1] if i else None)]
    expected = []
    if baselines is not None:
        expected.append((["evaluate", *experiment, *(["--force"] if baselines else []), "--baselines-only",
                          "--device", "cuda"], "0"))
    child = "run-seeds" if command == "run-all" else command
    markers = ([] if named else ["--seed-from-fan-out"]) + (["--baselines-from-fan-out"] if marked else [])
    for seed, gpu in seeds:
        expected.append(([child, *experiment, *own, *markers, "--seeds", seed, "--device", "cuda"], gpu))
    seeds_given = options[options.index("--seeds") + 1] if named else None
    arms_given = options[options.index("--arms") + 1] if "--arms" in options else None
    whole = ((seeds_given is None or set(seeds_given.split(",")) == {"0", "1", "2"})
             and (arms_given is None or set(arms_given.split(",")) == {"A1", "A2"}))
    if command == "run-all" and whole:
        given = ["--seeds", seeds_given] if named else []
        expected.append((["compare", *experiment, *force, *given, "--device", "cuda"], "0"))
    assert started == expected
    for line, _ in started:
        parsed = cli.build_parser().parse_args(line)
        assert parsed.gpus is None and parsed.device == "cuda"
        if "--baselines-only" not in line and parsed.command != "compare":
            assert parsed.seeds in {seed for seed, _ in seeds}
            assert getattr(parsed, "baselines_from_fan_out", False) is marked
    if command in ("evaluate", "run-seeds"):
        del started[:]
        cli.main([command, "--config", config, "--out", out, "--gpus", "0,1", "--baselines-from-fan-out", *options])
        assert started == expected


def _run_every_process_here(monkeypatch, sess, started: list, calls: list, writes: list) -> None:
    """``Popen`` that runs the command line of every process the calling process starts through
    ``cli.main``, in this interpreter, one after the other, on the tiny session ``sess`` (opened
    only inside such a process, on ``--device cuda``).  Training, the comparison and the report are
    replaced by stubs; evaluation, decomposition and the pair check are real.  Records every process
    (command line, ``CUDA_VISIBLE_DEVICES``), every call of ``evaluate.run_baselines`` (process,
    force) and every write of a baselines file (process, file name).  A process started inside
    another one (a fan-out that never ends) fails the test."""
    from pathlib import Path

    from dauerfeuer import evaluate, report, subspace, train

    inside: list[str] = []

    def label() -> str:
        return inside[-1] if inside else "calling process"

    def child_session(cfg, args, **kw):
        assert inside, "the calling process opened a session"
        assert args.device == "cuda" and cfg.name == sess.cfg.name
        return sess

    class FakeProc:
        def __init__(self, cmd, env, stdout, stderr):
            assert cmd[:3] == [cli.sys.executable, "-m", "dauerfeuer.cli"]
            assert not inside, f"{cmd[3:]} started inside the process {inside[-1]}"
            line = cmd[3:]
            started.append((line, env["CUDA_VISIBLE_DEVICES"]))
            inside.append("baselines" if "--baselines-only" in line else "compare" if line[0] == "compare"
                          else f"seed {line[line.index('--seeds') + 1]}")
            try:
                cli.main(line)
            finally:
                inside.pop()

        def poll(self):
            return 0

    real_baselines, real_write = evaluate.run_baselines, evaluate.write_json
    real_save, real_save_sha256 = evaluate.atomic_save_npz, evaluate._save_npz_sha256
    baseline_files = {Path(sess.paths.baselines_json), Path(sess.paths.baselines_npz)}

    def spy_baselines(s, force=False):
        calls.append((label(), force))
        return real_baselines(s, force=force)

    def spy_write(path, obj):
        if Path(path) in baseline_files:
            writes.append((label(), Path(path).name))
        return real_write(path, obj)

    def spy_save(path, **arrays):
        if Path(path) in baseline_files:
            writes.append((label(), Path(path).name))
        return real_save(path, **arrays)

    def spy_save_sha256(path, **arrays):  # the baselines NPZ, with the hash of the bytes written (W3b P2.6)
        if Path(path) in baseline_files:
            writes.append((label(), Path(path).name))
        return real_save_sha256(path, **arrays)

    monkeypatch.setattr(evaluate, "run_baselines", spy_baselines)
    monkeypatch.setattr(evaluate, "write_json", spy_write)
    monkeypatch.setattr(evaluate, "atomic_save_npz", spy_save)
    monkeypatch.setattr(evaluate, "_save_npz_sha256", spy_save_sha256)
    monkeypatch.setattr(cli, "_session", child_session)
    monkeypatch.setattr(cli.subprocess, "Popen", FakeProc)
    monkeypatch.setattr(cli.time, "sleep", lambda s: None)
    monkeypatch.setattr(cli, "stage_prepare_data", lambda cfg, args: {})
    monkeypatch.setattr(train, "run_training", lambda s, **kw: {"trained": [], "skipped": []})
    monkeypatch.setattr(subspace, "run_comparison", lambda s, seeds=None, force=False: {"compared": []})
    monkeypatch.setattr(report, "run_report", lambda cfg, out, **kw: {})


def _fan_out_session(tmp_path, tiny_neox):
    """A tiny session (arm A1, seeds 0 and 1) with weights and complete evaluations of both seeds,
    and its config file."""
    from conftest import make_arm_weights, make_session, tiny_cfg
    from dauerfeuer import evaluate
    from dauerfeuer.config import ArmSpec

    spec = ArmSpec(name="A1", rate_cap=0.2)
    sess = make_session(tmp_path / "out", cfg=tiny_cfg(name="fan", arms=[spec], seeds=(0, 1)), model=tiny_neox)
    for seed in (0, 1):
        make_arm_weights(sess, seed, spec)
    evaluate.run_evaluation(sess)
    return sess, str(_tiny_config_file(tmp_path, sess.cfg))


@pytest.mark.parametrize("command", ["evaluate", "run-seeds", "run-all"])
def test_a_forced_fan_out_has_one_writer_of_the_baselines(command, tmp_path, tiny_neox, monkeypatch):
    """``<command> --force --gpus``, every process run for real in this interpreter: the baselines
    process alone calls ``run_baselines(force=True)`` and writes the baselines, once (NPZ, then
    JSON); every process of a seed carries ``--baselines-from-fan-out``, calls ``run_baselines``
    only without force, and still recomputes its arm (the evaluation files of its seed are written
    again, the other seed's not).  Two seeds on GPUs 0 and 1; one seed (``--seeds 1``, a proper
    subset of the config's seeds 0 and 1, so with ``--force-baselines``: W3b P2.6) on GPU 3, the
    first of ``--gpus 3,4``.  Without ``--force`` nobody writes the baselines."""
    sess, config = _fan_out_session(tmp_path, tiny_neox)
    paths = sess.paths
    started, calls, writes = [], [], []
    _run_every_process_here(monkeypatch, sess, started, calls, writes)
    out = str(tmp_path / "out")

    def identity(seed):
        return tuple((f.stat().st_ino, f.stat().st_mtime_ns) for f in (paths.eval_json(seed, "A1"),
                                                                       paths.eval_npz(seed, "A1")))

    for gpus, seeds in (("0,1", []), ("3,4", ["--seeds", "1", "--force-baselines"])):
        before = {seed: identity(seed) for seed in (0, 1)}
        del started[:], calls[:], writes[:]
        cli.main([command, "--config", config, "--out", out, "--gpus", gpus, "--force", *seeds])
        assert [c for c in calls if c[1] is not False] == [("baselines", True)]  # the only forced call
        assert {who for who, force in calls if force is False} == ({"seed 0", "seed 1"} if not seeds else {"seed 1"})
        assert writes == [("baselines", "baselines.npz"), ("baselines", "baselines.json")]
        lines = [line for line, _ in started if "--baselines-only" not in line and line[0] != "compare"]
        assert len(lines) == (1 if seeds else 2) and all("--baselines-from-fan-out" in line for line in lines)
        assert [gpu for line, gpu in started if "--baselines-only" in line] == [gpus[0]]
        assert [gpu for line, gpu in started if line in lines] == (["3"] if seeds else ["0", "1"])
        for seed in (0, 1):  # --force still recomputes the arm of every seed of the fan-out
            assert (identity(seed) != before[seed]) is (not seeds or seed == 1), (gpus, seed)
    del started[:], calls[:], writes[:]
    cli.main([command, "--config", config, "--out", out, "--gpus", "0,1"])
    assert writes == [] and calls and all(force is False for _, force in calls)
    assert not any("--baselines-from-fan-out" in line for line, _ in started)


def test_the_marker_passed_by_hand_does_no_harm(tmp_path, tiny_neox, monkeypatch, capsys):
    """``--baselines-from-fan-out`` given by hand: ``evaluate --force`` then recomputes the arms
    and only checks the stored baselines -- which still have to belong to this session and code:
    baselines of other code stop it (``RuntimeError`` asking for ``force=True``), nothing is
    written.  ``evaluate --baselines-only`` refuses the marker; the commands whose processes never
    carry it (all but ``evaluate`` and ``run-seeds``) do not take it."""
    from dauerfeuer.utils import read_json, write_json

    sess, config = _fan_out_session(tmp_path, tiny_neox)
    paths = sess.paths
    out = str(tmp_path / "out")
    monkeypatch.setattr(cli, "_session", lambda cfg, args, **kw: sess)
    files = [paths.baselines_json, paths.baselines_npz, paths.eval_json(0, "A1"), paths.eval_json(1, "A1")]
    before = [(f.stat().st_ino, f.stat().st_mtime_ns) for f in files]
    cli.main(["evaluate", "--config", config, "--out", out, "--force", "--baselines-from-fan-out"])
    after = [(f.stat().st_ino, f.stat().st_mtime_ns) for f in files]
    assert [x != y for x, y in zip(before, after)] == [False, False, True, True]
    assert "only checked here (--baselines-from-fan-out)" in capsys.readouterr().out
    stale = read_json(paths.baselines_json)
    assert "dauerfeuer.measure" in stale["code_sha256"]  # a module the baselines are computed with, changed
    stale["code_sha256"] = {**stale["code_sha256"], "dauerfeuer.measure": "0" * 64}
    write_json(paths.baselines_json, stale)
    before = [(f.stat().st_ino, f.stat().st_mtime_ns) for f in files]
    with pytest.raises(RuntimeError, match=r"the baselines in .*\(code_sha256 differ\); rerun with force=True"):
        cli.main(["evaluate", "--config", config, "--out", out, "--force", "--baselines-from-fan-out"])
    assert [(f.stat().st_ino, f.stat().st_mtime_ns) for f in files] == before
    with pytest.raises(SystemExit, match=r"evaluate --baselines-only: --baselines-from-fan-out does not apply"):
        cli.main(["evaluate", "--config", config, "--out", out, "--baselines-only", "--baselines-from-fan-out"])
    for command in ("prepare-data", "characterize", "bench", "pilot", "train", "decompose", "paircheck", "compare",
                    "report", "run-all", "status"):
        with pytest.raises(SystemExit) as err:
            cli.main([command, "--config", config, "--out", out, "--baselines-from-fan-out"])
        assert err.value.code == 2, command  # argparse: unrecognized argument
    assert read_json(paths.baselines_json) == stale


def test_options_are_matched_by_their_full_names_only(cfg_file, tmp_path, monkeypatch, capsys):
    """An abbreviated option stops the command before any work (argparse, exit code 2):
    ``fan_out`` removes ``--gpus``, ``--seeds`` and ``--device`` from the options of the process
    of a seed by their full names, so an abbreviated ``--gpus`` (``--gpu``, ``--g``) would reach
    that process, which would fan out again (one seed is a fan-out of one).  The full names, also
    as ``--name=value``, work, and no process of a seed sees ``--gpus``."""
    started: list = []
    _record_processes(monkeypatch, started)
    out = tmp_path / "out"
    for command, option in (("train", ["--gpu", "0,1"]), ("run-seeds", ["--g", "0,1"]), ("evaluate", ["--gp=0,1"]),
                            ("decompose", ["--dev", "cpu"]), ("evaluate", ["--arm", "A1"]), ("train", ["--forc"]),
                            ("run-all", ["--accept-pilot", "--gpus", "0"]), ("status", ["--revis", "step2000"])):
        with pytest.raises(SystemExit) as err:
            cli.main([command, "--config", str(cfg_file), "--out", str(out), *option])
        assert err.value.code == 2 and "unrecognized arguments" in capsys.readouterr().err, (command, option)
    assert started == [] and not out.exists()
    cli.main(["train", "--config", str(cfg_file), "--out", str(out), "--gpus=0,1", "--seeds=2,0", "--device=cpu"])
    assert [(line[-4:], gpu) for line, gpu in started] == [(["--seeds", "2", "--device", "cuda"], "0"),
                                                           (["--seeds", "0", "--device", "cuda"], "1")]
    assert all(not any(t.startswith(("--gpus", "--seeds=", "--device=")) for t in line) for line, _ in started)


# --arms value -> the message it stops with (config arms A1, A2)
BAD_ARMS = {
    "": r"^--arms '' names no arm: name at least one arm of the config \(\['A1', 'A2'\]\), or leave --arms out "
        r"\(every stage then takes its own arms\)$",
    " , ": r"^--arms ' , ' names no arm",
    ",": r"^--arms ',' names no arm",
    "A1,,A2": r"^--arms 'A1,,A2' has an empty entry: give arms of the config \(\['A1', 'A2'\]\), separated by commas$",
    "A1,": r"^--arms 'A1,' has an empty entry",
    "A1,A1": r"^--arms 'A1,A1': the arms \['A1'\] are given more than once$",
    "A2, A1 ,A2,A1": r"^--arms 'A2, A1 ,A2,A1': the arms \['A2', 'A1'\] are given more than once$",
    "A1,XX": r"^--arms 'A1,XX': the arms \['XX'\] are not in the config \(config arms: \['A1', 'A2'\]\)$",
    "XX,a1,XX": r"^--arms 'XX,a1,XX': the arms \['XX', 'a1'\] are not in the config",
}


def test_arms_must_come_from_the_config(cfg_file, tmp_path):
    """``--arms``: arms of the config, stripped, in the order given; an empty list, an empty entry,
    an arm the config does not have and an arm given twice stop with a message -- as strictly as
    ``--seeds``.  Only a missing ``--arms`` means "every stage takes its own arms" (None)."""
    args = _args(cfg_file, tmp_path, "--arms", "A2,A1")
    cfg = cli.resolve_config(args)
    assert cli._arms(cfg, args) == ["A2", "A1"]
    assert cli._arms(cfg, _args(cfg_file, tmp_path, "--arms", " A1 , A2 ")) == ["A1", "A2"]
    assert cli._arms(cfg, _args(cfg_file, tmp_path, "--arms", "A2")) == ["A2"]
    assert cli._arms(cfg, _args(cfg_file, tmp_path)) is None
    for given, message in BAD_ARMS.items():
        with pytest.raises(SystemExit, match=message):
            cli._arms(cfg, _args(cfg_file, tmp_path, "--arms", given))


@pytest.mark.parametrize("given", list(BAD_ARMS))
def test_every_command_checks_arms_before_any_work(cfg_file, tmp_path, monkeypatch, given):
    """Every command (each takes ``--arms``), also with ``--gpus`` and ``evaluate --baselines-only``,
    stops on a bad ``--arms`` with its message before any work: no session, no token pool, no
    process, no report, no pilot, nothing written.  The pilot and the characterisation, which
    take no arms, say so (W3e B.5: the characterisation used to check the value)."""
    from dauerfeuer import pilot, report

    def no_work(*args, **kwargs):
        pytest.fail("work started before --arms was checked")

    for target, name in ((cli, "_session"), (cli, "stage_prepare_data"), (cli.subprocess, "Popen"),
                         (cli, "stage_status"), (report, "run_report"), (pilot, "run_pilot")):
        monkeypatch.setattr(target, name, no_work)
    out = tmp_path / "out"
    commands = [[c] for c in ("prepare-data", "bench", "train", "evaluate", "decompose", "paircheck",
                              "compare", "report", "run-seeds", "run-all", "status")]
    commands += [["evaluate", "--baselines-only"], ["evaluate", "--gpus", "0,1"], ["run-all", "--gpus", "1"],
                 ["decompose", "--gpus", "0", "--seeds", "1"]]
    for command in commands:
        with pytest.raises(SystemExit, match=BAD_ARMS[given]):
            cli.main([*command, "--config", str(cfg_file), "--out", str(out), "--arms", given])
    with pytest.raises(SystemExit, match=r"^pilot: --arms do not apply"):
        cli.main(["pilot", "--config", str(cfg_file), "--out", str(out), "--arms", given])
    with pytest.raises(SystemExit, match=r"^characterize: --arms do not apply"):
        cli.main(["characterize", "--config", str(cfg_file), "--out", str(out), "--arms", given])
    assert not out.exists()


def test_characterize_takes_no_seeds_and_no_arms(cfg_file, tmp_path, monkeypatch):
    """``dauerfeuer characterize`` (the native heads and the choice of the layer, with
    ``--revisions`` the checkpoint proxy) belongs to the whole experiment: ``--seeds`` and
    ``--arms`` stop it before any work, whatever their value (a seed or arm of the config, one it
    does not have, an empty list) and also with ``--force``, saying that they do not apply, as for
    the pilot -- it used to take them, ignore them and, with ``--force``, recompute the whole
    characterisation (W3e B.5).  Without them it runs."""
    from dauerfeuer import characterize

    work = []
    monkeypatch.setattr(cli, "_session", lambda cfg, args, **kw: work.append("session") or "session")
    monkeypatch.setattr(characterize, "run_characterization", lambda sess, **kw: work.append(("heads", kw)) or {})
    monkeypatch.setattr(characterize, "run_checkpoint_proxy",
                        lambda cfg, out, revisions, **kw: work.append(("proxy", revisions)) or {})
    out = tmp_path / "out"
    base = ["characterize", "--config", str(cfg_file), "--out", str(out)]
    for options, named in ((["--seeds", "0"], "--seeds"), (["--seeds", "0,1,2"], "--seeds"),
                           (["--seeds", "7"], "--seeds"), (["--seeds", ""], "--seeds"), (["--arms", "A1"], "--arms"),
                           (["--arms", "A1,A2"], "--arms"),
                           (["--arms", "XX"], "--arms"), (["--seeds", "1", "--arms", "A2"], "--seeds, --arms"),
                           (["--seeds", "1", "--force"], "--seeds"),
                           (["--arms", "A1", "--revisions", "step1000"], "--arms")):
        with pytest.raises(SystemExit, match=rf"^characterize: {named} do not apply: the characterisation of the "
                                             r"native heads and the choice of the layer belong to the whole experiment "
                                             r"clitest_step10000, not to seeds or arms; run it without them$"):
            cli.main([*base, *options])
    assert work == [] and not out.exists()
    cli.main(base)
    cli.main([*base, "--force", "--revisions", "step1000"])
    assert work == ["session", ("heads", {"force": False}), ("proxy", ["step1000"])]


def test_the_stages_get_the_arms_as_named(cfg_file, tmp_path, monkeypatch):
    """``--arms " A2 , A1 "`` reaches evaluation, decomposition and pair check as ``["A2", "A1"]``
    (stripped, in the order given), alone and in ``run-seeds``; training takes no arms; and the
    command counts as naming its pairs (``_pairs_named``)."""
    from dauerfeuer import decompose, evaluate, paircheck, train

    got = []
    monkeypatch.setattr(cli, "_session", lambda cfg, args, **kw: "session")
    monkeypatch.setattr(evaluate, "run_evaluation", lambda s, **kw: got.append(("evaluate", kw["arms"])) or {})
    monkeypatch.setattr(decompose, "run_decomposition", lambda s, **kw: got.append(("decompose", kw["arms"])) or {})
    monkeypatch.setattr(paircheck, "run_paircheck", lambda s, **kw: got.append(("paircheck", kw["arms"])) or {})
    monkeypatch.setattr(train, "run_training", lambda s, **kw: got.append(("train", "arms" in kw)) or {})
    argv = ["--config", str(cfg_file), "--out", str(tmp_path / "out"), "--arms", " A2 , A1 "]
    for command in ("evaluate", "decompose", "paircheck"):
        cli.main([command, *argv])
    cli.main(["run-seeds", *argv])
    named = [("evaluate", ["A2", "A1"]), ("decompose", ["A2", "A1"]), ("paircheck", ["A2", "A1"])]
    assert got == [*named, ("train", False), *named]
    assert cli._pairs_named(_args(cfg_file, tmp_path, "--arms", "A1", command="decompose")) is True
    assert cli._pairs_named(_args(cfg_file, tmp_path, command="decompose")) is False


# ---------------------------------------------------------------------------- review of wave 2c
POOL = "<pool>"  # a directory of the test

# Options of a command that fans out over --gpus, in spellings that a copy of argv token by token can break: an
# empty value as a token of its own (also right before a flag) and as --name=, repeated options (the last one
# counts), the hidden markers given by hand.  Every command of a fan-out takes these.
SPELLINGS = [
    ["--gpus", "0,1", "--device", "", "--force"],
    ["--device=", "--force", "--seeds", "1", "--gpus=3"],
    ["--revision", "", "--force", "--gpus", "0,1"],
    ["--data-root", "", "--seeds", "2", "--force", "--gpus", "5"],
    ["--revision", "", "--data-root", "", "--device", "", "--arms", "A2", "--gpus", "0,1"],
    ["--gpus=0,1", "--revision", "step2000", "--data-root", POOL, "--device", "cpu", "--force"],
    ["--gpus", "7", "--seeds", "0", "--seeds", "2,0", "--force", "--force", "--gpus", "0,1"],
    ["--seed-from-fan-out", "--gpus", "0,1"],
    ["--seed-from-fan-out", "--seeds", "1,2", "--force", "--gpus", "0,1"],
    # W3c L.1, L.2: a proper subset of the arms, and every arm named (train, run-seeds and run-all stop before any
    # work with --force and a proper subset of the arms: review of W3c, L-F1)
    ["--force", "--arms", "A2", "--gpus", "0,1"],
    ["--arms", "A2,A1", "--force", "--gpus", "0,1"],
    ["--arms", "A2", "--seeds", "2,0", "--gpus", "0,1"],
]
# options that only some of these commands take
OWN_SPELLINGS = {
    "train": [["--phases", "", "--force", "--gpus", "0,1"],
              ["--phases=", "--accept-pilot-blockers", "--gpus", "0,1", "--seeds", "1"],
              ["--gpus", "0,1", "--phases", "2", "--accept-calibration", "--force"]],
    "evaluate": [["--baselines-from-fan-out", "--gpus", "0,1"],
                 ["--baselines-from-fan-out", "--force", "--seeds", "0", "--gpus", "0,1"],
                 ["--force-baselines", "--seeds", "1", "--gpus", "0,1"],
                 ["--force", "--seeds", "2,1,0", "--gpus", "0,1", "--device", ""]],
    "run-seeds": [["--baselines-from-fan-out", "--accept-pilot-blockers", "--gpus", "0,1"],
                  ["--accept-calibration", "--revision", "", "--force", "--baselines-from-fan-out", "--gpus", "0,1",
                   "--seeds", "1"],
                  ["--force-baselines", "--force-baselines", "--gpus", "0,1", "--seeds", "1,2"]],
    "run-all": [["--accept-pilot-blockers", "--accept-calibration", "--force", "--device", "", "--gpus", "0,1"],
                ["--force", "--force-baselines", "--seeds", "2", "--gpus", "3"],
                ["--force", "--seeds", "1,2", "--gpus", "0,1"]],
}
FAN_OUT_CASES = [(command, spelling) for command in ("train", "evaluate", "decompose", "paircheck", "run-seeds",
                                                     "run-all")
                 for spelling in SPELLINGS + OWN_SPELLINGS.get(command, [])]


def _expected_processes(command: str, given) -> list[tuple[dict, str]] | None:
    """Every process that ``<command>`` with the options ``given`` (as argparse read them, with
    ``--gpus``; seeds 0, 1, 2 and arms A1, A2 in the config) starts, in order: the options its
    command line must parse to, and its GPU -- worked out by hand from the rules of the fan-out;
    None where the command stops before any work (``train``, ``run-seeds`` and ``run-all`` with
    ``--force`` and a proper subset of the arms: review of W3c, L-F1).  The baselines
    process (``evaluate``, ``paircheck``, ``run-seeds``, ``run-all``) first, on the first GPU, with
    ``--config``, ``--out`` and a non-empty ``--data-root`` and ``--revision`` of the command, forced
    exactly where ``evaluate``, ``run-seeds`` or ``run-all`` forces the baselines: ``--force`` on
    the whole experiment (no ``--seeds`` or all of them, and no ``--arms`` or all of them), or
    ``--force-baselines`` (W3b P2.6, W3c L.1).
    Then one process per seed of ``--seeds`` (all seeds without it), the i-th on GPU i modulo the
    number of GPUs (every process ends at once here): the command's own options, every one with
    the value argparse read, except ``--seeds`` (that seed), ``--device`` (cuda), ``--gpus``
    (none), ``--seed-from-fan-out`` (set exactly when the command named no ``--seeds``) and, for
    ``evaluate``, ``run-seeds`` and ``run-all``, ``--baselines-from-fan-out`` (set exactly where
    the command gives ``--force`` or ``--force-baselines``: review of W3c, L-F4; before, exactly
    where the baselines process is forced); for ``run-all`` these are ``run-seeds`` processes.
    Last, for ``run-all`` on the whole experiment (W3c L.2: none on a proper subset of the seeds or
    of the arms), the comparison on the first GPU, with ``--force`` and ``--seeds`` of the
    command."""
    gpus = given.gpus.split(",")
    seeds = [0, 1, 2] if given.seeds is None else [int(s) for s in given.seeds.split(",")]
    every_seed = set(seeds) == {0, 1, 2}
    every_arm = given.arms is None or {a.strip() for a in given.arms.split(",")} == {"A1", "A2"}
    if command in ("train", "run-seeds", "run-all") and given.force and not every_arm:
        return None
    whole = every_seed and every_arm
    forced = command in ("evaluate", "run-seeds", "run-all") and (
        getattr(given, "force_baselines", False) or (given.force and whole))
    pinned = {"config": given.config, "out": given.out, "data_root": given.data_root or None,
              "revision": given.revision or None, "device": "cuda", "gpus": None, "arms": None,
              "seed_from_fan_out": False}
    processes = []
    if command in ("evaluate", "paircheck", "run-seeds", "run-all"):
        processes.append(({**pinned, "command": "evaluate", "seeds": None, "force": forced, "baselines_only": True,
                           "baselines_from_fan_out": False, "force_baselines": False}, gpus[0]))
    child = "run-seeds" if command == "run-all" else command
    for i, seed in enumerate(seeds):
        options = {**vars(given), "command": child, "seeds": str(seed), "device": "cuda", "gpus": None,
                   "seed_from_fan_out": given.seeds is None}
        if child in ("evaluate", "run-seeds"):
            options["baselines_from_fan_out"] = bool(given.force or getattr(given, "force_baselines", False))
        processes.append((options, gpus[i % len(gpus)]))
    if command == "run-all" and whole:
        processes.append(({**pinned, "command": "compare", "seeds": given.seeds, "force": given.force}, gpus[0]))
    return processes


@pytest.mark.parametrize("command, spelling", FAN_OUT_CASES)
def test_every_process_of_a_fan_out_gets_the_options_of_the_command(cfg_file, tmp_path, monkeypatch, command,
                                                                    spelling):
    """The command line of every process a fan-out over ``--gpus`` starts parses to exactly the
    options :func:`_expected_processes` works out by hand from the command's own options (known
    answer: the namespace argparse made of the command), also where an option has an empty value
    (``--device ''``, ``--revision ''``, ``--data-root ''``, ``--phases ''``: argparse accepts them,
    and the command reads them as not given), where an option is repeated, and where a hidden
    marker is given by hand (it is removed and set by the rule).  Review of wave 2c, L-1: the fan-out
    dropped empty tokens, so the option before one took the next token (after ``--device ''`` the
    processes of the seeds lost ``--force``) or its process did not parse (``--revision ''``); a
    hand-given ``--seed-from-fan-out`` that reached a process of a seed named by ``--seeds`` would
    silence its "nicht geplant" lines.  A command that stops before any work (review of W3c, L-F1)
    starts no process."""
    from dauerfeuer import report

    monkeypatch.setenv(DATA_ROOT_ENV, "set by the test, put back at teardown")
    started: list = []
    _record_processes(monkeypatch, started)
    monkeypatch.setattr(cli, "stage_prepare_data", lambda cfg, args: {})
    monkeypatch.setattr(report, "run_report", lambda cfg, out, **kw: {})
    argv = [command, "--config", str(cfg_file), "--out", str(tmp_path / "out"),
            *(str(tmp_path / "pool") if token == POOL else token for token in spelling)]
    given = cli.build_parser().parse_args(argv)
    expected = _expected_processes(command, given)
    if expected is None:
        with pytest.raises(SystemExit, match=f"^{command}: --force with .*training takes no --arms"):
            cli.main(argv)
        assert started == []
        return
    cli.main(argv)
    assert [(vars(cli.build_parser().parse_args(line)), gpu) for line, gpu in started] == expected


@pytest.mark.parametrize("command, empty", [("evaluate", ["--device", ""]), ("run-seeds", ["--revision", ""]),
                                            ("run-all", ["--data-root", ""])])
def test_an_empty_option_value_does_not_change_a_forced_fan_out(command, empty, tmp_path, tiny_neox, monkeypatch):
    """``<command> <option> '' --force --force-baselines --gpus 3 --seeds 1`` on a tiny session, every
    process run for real in this interpreter (review of wave 2c, L-1; an empty value means the
    option is not given: default device, no revision override, default token-pool location;
    ``--force-baselines`` because seed 1 alone is a proper subset of the seeds, with which
    ``--force`` alone no longer forces the baselines, W3b P2.6).  The process of seed 1, on GPU 3,
    gets ``--force`` and the option with its value (``--device`` and its value are replaced by
    ``--device cuda``), and recomputes the evaluation of seed 1 (seed 0's stays); the baselines
    process alone forces and writes the baselines, once.  Before the fix the empty token was
    dropped: after ``--device`` the process of the seed lost ``--force`` and kept the stored
    evaluation; after ``--revision`` or ``--data-root`` its command line did not parse."""
    sess, config = _fan_out_session(tmp_path, tiny_neox)
    paths = sess.paths
    started, calls, writes = [], [], []
    _run_every_process_here(monkeypatch, sess, started, calls, writes)
    out = str(tmp_path / "out")

    def identity(seed):
        return tuple((f.stat().st_ino, f.stat().st_mtime_ns) for f in (paths.eval_json(seed, "A1"),
                                                                       paths.eval_npz(seed, "A1")))

    before = {seed: identity(seed) for seed in (0, 1)}
    cli.main([command, "--config", config, "--out", out, *empty, "--force", "--force-baselines", "--gpus", "3",
              "--seeds", "1"])
    kept = [] if empty[0] == "--device" else empty
    child = "run-seeds" if command == "run-all" else command
    assert [line for line, _ in started if "--baselines-only" not in line and line[0] != "compare"] == [
        [child, "--config", config, "--out", out, *kept, "--force", "--force-baselines", "--baselines-from-fan-out",
         "--seeds", "1", "--device", "cuda"]]
    assert {gpu for _, gpu in started} == {"3"}
    assert [c for c in calls if c[1] is not False] == [("baselines", True)]
    assert writes == [("baselines", "baselines.npz"), ("baselines", "baselines.json")]
    assert identity(1) != before[1] and identity(0) == before[0]


def _spy_in_this_process(monkeypatch, sess, evaluations: list, forces: list, writes: list) -> None:
    """The calling process works on the tiny session ``sess`` and may start no process of this CLI
    (``cli._start_pinned``).  Training, the comparison, the token pool and the report are stubs;
    evaluation, decomposition and the pair check are real.  Records every call of
    ``evaluate.run_evaluation`` as (force, force_baselines), every call of ``evaluate.run_baselines``
    (force), and every write of a baselines file (name)."""
    from pathlib import Path

    from dauerfeuer import evaluate, report, subspace, train

    real_evaluation, real_baselines = evaluate.run_evaluation, evaluate.run_baselines
    real_write, real_save, real_save_sha256 = evaluate.write_json, evaluate.atomic_save_npz, evaluate._save_npz_sha256
    baseline_files = {Path(sess.paths.baselines_json), Path(sess.paths.baselines_npz)}

    def spy_evaluation(s, **kw):
        evaluations.append((kw["force"], kw["force_baselines"]))
        return real_evaluation(s, **kw)

    def spy_baselines(s, force=False):
        forces.append(force)
        return real_baselines(s, force=force)

    def spy_write(path, obj):
        if Path(path) in baseline_files:
            writes.append(Path(path).name)
        return real_write(path, obj)

    def spy_save(path, **arrays):
        if Path(path) in baseline_files:
            writes.append(Path(path).name)
        return real_save(path, **arrays)

    def spy_save_sha256(path, **arrays):  # the baselines NPZ, with the hash of the bytes written (W3b P2.6)
        if Path(path) in baseline_files:
            writes.append(Path(path).name)
        return real_save_sha256(path, **arrays)

    def no_process(*args, **kwargs):
        pytest.fail("a process was started without --gpus")

    monkeypatch.setattr(evaluate, "run_evaluation", spy_evaluation)
    monkeypatch.setattr(evaluate, "run_baselines", spy_baselines)
    monkeypatch.setattr(evaluate, "write_json", spy_write)
    monkeypatch.setattr(evaluate, "atomic_save_npz", spy_save)
    monkeypatch.setattr(evaluate, "_save_npz_sha256", spy_save_sha256)
    monkeypatch.setattr(cli, "_session", lambda cfg, args, **kw: sess)
    monkeypatch.setattr(cli, "_start_pinned", no_process)  # every process of this CLI starts there
    monkeypatch.setattr(cli, "stage_prepare_data", lambda cfg, args: {})
    monkeypatch.setattr(train, "run_training", lambda s, **kw: {"trained": [], "skipped": []})
    monkeypatch.setattr(subspace, "run_comparison", lambda s, seeds=None, force=False: {"compared": []})
    monkeypatch.setattr(report, "run_report", lambda cfg, out, **kw: {})


@pytest.mark.parametrize("command", ["evaluate", "run-seeds", "run-all"])
def test_without_gpus_a_forced_command_recomputes_the_baselines_in_its_own_process(command, tmp_path, tiny_neox,
                                                                                    monkeypatch):
    """Without ``--gpus`` the command runs in the calling process, on a tiny session with real
    stages (review of wave 2c, L-2).  ``--force``: ``evaluate.run_evaluation(force=True,
    force_baselines=None)``, so the baselines are recomputed once, by the run's own call of
    ``run_baselines`` (the only forced call, before every unforced one), NPZ then JSON written once,
    and the evaluation of every seed is recomputed.  ``--force --baselines-from-fan-out`` (by hand;
    ``evaluate`` and ``run-seeds`` take it): ``force_baselines=False``, so the arms are recomputed and
    the baselines only checked (no forced call, nothing written).  Without ``--force``:
    ``run_evaluation(force=False, force_baselines=None)``, nothing recomputed or written.  W3b
    P2.6: ``--force --seeds 1`` (a proper subset of the seeds 0 and 1) recomputes seed 1 and only
    checks the baselines (``force_baselines=False``); ``--seeds 1,0`` names every seed, so
    ``--force`` forces them as without ``--seeds``; ``--force-baselines`` alone recomputes the
    baselines and no arm (``force=False, force_baselines=True``)."""
    sess, config = _fan_out_session(tmp_path, tiny_neox)
    paths = sess.paths
    evaluations, forces, writes = [], [], []
    _spy_in_this_process(monkeypatch, sess, evaluations, forces, writes)

    def identity(seed):
        return tuple((f.stat().st_ino, f.stat().st_mtime_ns) for f in (paths.eval_json(seed, "A1"),
                                                                       paths.eval_npz(seed, "A1")))

    # options -> the call of run_evaluation, baselines recomputed, evaluations of seeds 0 and 1 recomputed
    cases = [(["--force"], (True, None), True, [True, True]), ([], (False, None), False, [False, False]),
             (["--force", "--seeds", "1"], (True, False), False, [False, True]),
             (["--force", "--seeds", "1,0"], (True, None), True, [True, True]),
             (["--force-baselines"], (False, True), True, [False, False]),
             (["--force-baselines", "--force", "--seeds", "0"], (True, True), True, [True, False])]
    if command != "run-all":  # run-all does not take the marker
        cases.append((["--force", "--baselines-from-fan-out"], (True, False), False, [True, True]))
        cases.append((["--force-baselines", "--baselines-from-fan-out"], (False, False), False, [False, False]))
    for options, call, baselines_recomputed, arms_recomputed in cases:
        before = {seed: identity(seed) for seed in (0, 1)}
        del evaluations[:], forces[:], writes[:]
        cli.main([command, "--config", config, "--out", str(tmp_path / "out"), *options])
        assert evaluations == [call], options
        assert forces[0] is baselines_recomputed and forces.count(True) == int(baselines_recomputed), (options, forces)
        assert writes == (["baselines.npz", "baselines.json"] if baselines_recomputed else []), options
        assert [identity(seed) != before[seed] for seed in (0, 1)] == arms_recomputed, options


# ---------------------------------------------------------------------------- run control of wave 3b
COMMANDS_WITH_GPUS = ("train", "evaluate", "decompose", "paircheck", "run-seeds", "run-all")


@pytest.mark.parametrize("value, message", [
    ("", "--gpus '' names no GPU"),
    (" , ", "--gpus ' , ' names no GPU"),
    ("0,,1", "--gpus '0,,1' has an empty entry"),
    ("0,", "--gpus '0,' has an empty entry"),
    ("0,0", "--gpus '0,0': the GPUs ['0'] are given more than once (at most one process per GPU at a time)"),
    (" 1 ,0, 1,0", "--gpus ' 1 ,0, 1,0': the GPUs ['1', '0'] are given more than once"),
    # W3b P2-F5: CUDA_VISIBLE_DEVICES reads an entry like strtoul, so these name GPU 0 or 1 once more
    ("0,00", "--gpus '0,00': ['00'] are neither GPU indices (0, 1, 2, ... without sign or leading zero) nor GPU "
             "UUIDs (GPU-... or MIG-..., as `nvidia-smi -L` prints them)"),
    ("0,+0", "--gpus '0,+0': ['+0'] are neither GPU indices"),
    (" 0x1,1", "--gpus ' 0x1,1': ['0x1'] are neither GPU indices"),
    ("1gpu2,2", "--gpus '1gpu2,2': ['1gpu2'] are neither GPU indices"),
    ("-1", "--gpus '-1': ['-1'] are neither GPU indices"),
    ("GPU-abc,gpu-ABC", "--gpus 'GPU-abc,gpu-ABC': ['gpu-ABC'] are neither GPU indices"),
    ("GPU-abc,GPU-ABC", "--gpus 'GPU-abc,GPU-ABC': the GPUs ['GPU-abc'] are given more than once"),
    ("GPU-8932f937,GPU-8932f937-d72c", "--gpus 'GPU-8932f937,GPU-8932f937-d72c': the UUIDs [('GPU-8932f937', "
                                       "'GPU-8932f937-d72c')] may name the same GPU"),
    ("MIG-1/2/3,0", "--gpus 'MIG-1/2/3,0' mixes GPU indices and UUIDs"),
])
def test_gpus_names_each_gpu_once_and_is_checked_before_any_work(cfg_file, tmp_path, monkeypatch, value, message):
    """W3b P2.6: ``--gpus`` is checked like ``--seeds`` and ``--arms``, before anything starts, by
    every command that fans out: no empty list (``--gpus ''`` or ``' , '`` does not mean "no
    fan-out"), no empty entry, no GPU id twice (two processes on one GPU at once); the message
    names the value given.  W3b P2-F5: an entry is a GPU index without sign or leading zero or a
    GPU UUID (``GPU-...``, ``MIG-...``), not both kinds in one list; a UUID is the same GPU in any
    letter case and as the beginning of another.  Nothing is started, no session opened, nothing
    written."""
    work: list = []
    monkeypatch.setattr(cli, "_session", lambda cfg, args, **kw: work.append("session"))
    monkeypatch.setattr(cli, "stage_prepare_data", lambda cfg, args: work.append("prepare-data") or {})
    monkeypatch.setattr(cli, "_start_pinned", lambda *a, **kw: work.append("process"))
    out = tmp_path / "out"
    for command in COMMANDS_WITH_GPUS:
        with pytest.raises(SystemExit, match=re.escape(message)):
            cli.main([command, "--config", str(cfg_file), "--out", str(out), "--gpus", value])
    assert work == [] and not out.exists()


def test_gpus_entries_are_stripped_and_baselines_only_keeps_its_own_message(cfg_file, tmp_path, monkeypatch):
    """``--gpus ' 3 , 5 '`` names GPUs 3 and 5 (entries stripped, in the order given): the baselines
    process on GPU 3, the seeds on 3, 5, 3.  ``evaluate --baselines-only`` refuses ``--gpus`` of any
    value (also an invalid one) with its own message, before any work."""
    started: list = []
    _record_processes(monkeypatch, started)
    out = str(tmp_path / "out")
    cli.main(["evaluate", "--config", str(cfg_file), "--out", out, "--gpus", " 3 , 5 "])
    assert [gpu for _, gpu in started] == ["3", "3", "5", "3"]
    assert cli._gpus(cli.build_parser().parse_args(["train", "--config", "c", "--out", "o", "--gpus", " 3 , 5 "])) == [
        "3", "5"]
    assert cli._gpus(cli.build_parser().parse_args(["train", "--config", "c", "--out", "o"])) is None
    for value, gpus in (("0,1,10", ["0", "1", "10"]),
                        ("GPU-8932f937-d72c-4106-c12f-20bd9faed9f6, GPU-1a2b",
                         ["GPU-8932f937-d72c-4106-c12f-20bd9faed9f6", "GPU-1a2b"]),
                        ("MIG-GPU-8932/1/0,MIG-GPU-8932/2/0", ["MIG-GPU-8932/1/0", "MIG-GPU-8932/2/0"])):
        args = cli.build_parser().parse_args(["train", "--config", "c", "--out", "o", "--gpus", value])
        assert cli._gpus(args) == gpus
    del started[:]
    for value in ("", "0,0", "1"):
        with pytest.raises(SystemExit, match=re.escape("evaluate --baselines-only: --gpus do not apply")):
            cli.main(["evaluate", "--config", str(cfg_file), "--out", out, "--baselines-only", "--gpus", value])
    assert started == []


def test_force_forces_the_baselines_only_on_the_whole_experiment(cfg_file, tmp_path, monkeypatch, capsys):
    """W3b P2.6 and W3c L.1 (``cli._baselines_forced``, the config's seeds 0, 1, 2 and arms A1,
    A2): ``--force`` forces the native baselines on the whole experiment -- ``--seeds`` and
    ``--arms`` left out or naming all of them, in any order; with a proper subset of the seeds, of
    the arms or of both it does not (before W3c L.1 a subset of the arms on every seed forced
    them), and ``--force-baselines`` forces them with any seeds and arms.  The decision itself
    logs nothing (the one line of a command is :func:`cli._not_forced_line`).  Only ``evaluate``,
    ``run-seeds`` and ``run-all`` take ``--force-baselines``; its help says what a seed evaluated
    before then loses."""
    def parse(command, *options):
        return cli.build_parser().parse_args([command, "--config", str(cfg_file), "--out", str(tmp_path), *options])

    cfg = cli.resolve_config(parse("evaluate"))
    for options, forced in ((["--force"], True), (["--force", "--seeds", "1,2,0"], True),
                            (["--force", "--arms", "A2,A1"], True),
                            (["--force", "--seeds", "2,0,1", "--arms", "A1,A2"], True),
                            (["--force", "--seeds", "1"], False), (["--force", "--arms", "A2"], False),
                            (["--force", "--seeds", "1", "--arms", "A2"], False),
                            (["--force", "--seeds", "0,1,2", "--arms", "A1"], False),
                            (["--force", "--seeds", "0,1", "--arms", "A1,A2"], False),
                            (["--seeds", "1"], False), (["--arms", "A2"], False), ([], False),
                            (["--force-baselines", "--seeds", "1"], True),
                            (["--force-baselines", "--arms", "A1"], True),
                            (["--force-baselines"], True), (["--force-baselines", "--force", "--seeds", "1"], True),
                            (["--force-baselines", "--force", "--seeds", "1", "--arms", "A2"], True)):
        for command in ("evaluate", "run-seeds", "run-all"):
            capsys.readouterr()
            assert cli._baselines_forced(cfg, parse(command, *options)) is forced, (command, options)
            assert capsys.readouterr().out == "", (command, options)
    for command in ("train", "decompose", "paircheck", "compare", "report", "status", "pilot", "prepare-data"):
        with pytest.raises(SystemExit):
            parse(command, "--force-baselines")
    capsys.readouterr()
    monkeypatch.setenv("COLUMNS", "1000")  # argparse wraps the help to the terminal width
    with pytest.raises(SystemExit):
        parse("evaluate", "--help")
    text = " ".join(capsys.readouterr().out.split())
    assert ("--force-baselines recompute the native baselines of the experiment also when --seeds or --arms names only "
            "some of the config's seeds or arms (--force alone forces them only on the whole experiment): every seed "
            "evaluated before then loses its link-dependent numbers (dense credit, DC denominator, link records and, "
            "for the budget arm, the neighbour control) until it is evaluated again") in text
    assert ("--force recompute existing results of this stage; the token pool, the native baselines and the subspace "
            "comparison only on the whole experiment (--seeds and --arms left out or naming all of the config's seeds "
            "and arms); train, run-seeds and run-all take it only with --arms left out or naming every arm (the arms "
            "of a phase train together)") in text  # the last part: review of W3c, L-F1


# the line of cli._not_forced_line, by the part of the experiment the command names and what it leaves unforced
SEEDS_1 = "--seeds 1 (not every seed of the config, [0, 1, 2])"
ARMS_A2 = "--arms A2 (not every arm of the config, ['A1', 'A2'])"
WHY = ("a recomputation need not be bitwise the same on other hardware and would change what the seeds and arms not "
       "named were computed from")


def _not_forced(part: str, products: str) -> str:
    """The line of ``cli._not_forced_line`` for the part ``part`` and the products ``products``;
    ``<config>`` and ``<out>`` stand for the config file and the output root of the test.  "is"
    goes with the token pool alone, "are" with the native baselines (a plural) and with both
    (review of W3c, L-F5: before, "the native baselines ... is"); a line that names the token pool
    names the command that rebuilds it (review of W3c, L-F2), one that names the baselines the
    option that recomputes them."""
    verb = "is" if products == "the token pool" else "are"
    line = (f"--force with {part}: {products} of the whole experiment {verb} only checked or reused, not recomputed "
            f"(W3c L.1: {WHY}" + (", setting aside their link-dependent numbers)" if "baselines" in products else ")"))
    if "the token pool" in products:
        line += ("; `dauerfeuer prepare-data --config <config> --out <out> --force` (without --seeds and --arms) "
                 "rebuilds the token pool")
    if "baselines" in products:
        line += "; --force-baselines recomputes the baselines"
    return line


NOT_FORCED = [
    # command, options, the line (None: none)
    ("prepare-data", ["--force", "--seeds", "1"], _not_forced(SEEDS_1, "the token pool")),
    ("prepare-data", ["--force", "--arms", "A2"], _not_forced(ARMS_A2, "the token pool")),
    ("prepare-data", ["--force", "--seeds", "1,0,2", "--arms", "A2,A1"], None),
    ("prepare-data", ["--seeds", "1"], None),
    ("evaluate", ["--force", "--seeds", "1"], _not_forced(SEEDS_1, "the native baselines")),
    ("evaluate", ["--force", "--arms", "A2"], _not_forced(ARMS_A2, "the native baselines")),
    ("evaluate", ["--force", "--seeds", "1", "--arms", "A2"],
     _not_forced(f"{SEEDS_1} and {ARMS_A2}", "the native baselines")),
    ("evaluate", ["--force", "--force-baselines", "--seeds", "1"], None),
    ("evaluate", ["--force", "--baselines-from-fan-out", "--seeds", "1"], None),
    ("evaluate", ["--force"], None),
    ("run-seeds", ["--force", "--seeds", "1"], _not_forced(SEEDS_1, "the native baselines")),
    ("run-seeds", ["--force", "--baselines-from-fan-out", "--seeds", "1"], None),  # a process of a fan-out: L-F4
    ("run-seeds", ["--force", "--seeds", "2,1,0", "--arms", "A1,A2"], None),
    ("run-all", ["--force", "--seeds", "1"], _not_forced(SEEDS_1, "the token pool and the native baselines")),
    ("run-all", ["--force", "--force-baselines", "--seeds", "1"], _not_forced(SEEDS_1, "the token pool")),
    # cli.main stops these before the line (review of W3c, L-F1: cli.check_training_force); the line itself is
    # the one of any proper subset
    ("run-seeds", ["--force", "--arms", "A2"], _not_forced(ARMS_A2, "the native baselines")),
    ("run-all", ["--force", "--arms", "A2"], _not_forced(ARMS_A2, "the token pool and the native baselines")),
    ("run-all", ["--force", "--seeds", "1", "--arms", "A2"],
     _not_forced(f"{SEEDS_1} and {ARMS_A2}", "the token pool and the native baselines")),
    ("run-all", ["--force", "--force-baselines", "--arms", "A2"], _not_forced(ARMS_A2, "the token pool")),
    ("run-all", ["--force"], None),
    ("run-all", ["--seeds", "1"], None),
    ("train", ["--force", "--seeds", "1"], None),
    ("decompose", ["--force", "--arms", "A2"], None),
    ("paircheck", ["--force", "--seeds", "1"], None),
    ("report", ["--force", "--seeds", "1"], None),
]


@pytest.mark.parametrize("command, options, line", NOT_FORCED)
def test_the_line_that_names_what_a_forced_subset_does_not_force(cfg_file, tmp_path, command, options, line):
    """W3c L.1, known answers (config seeds 0, 1, 2, arms A1, A2): ``--force`` with a proper subset
    of the seeds or of the arms names, in one line, the products of the whole experiment the
    command would force otherwise -- the token pool (``prepare-data``, ``run-all``) and the native
    baselines (``evaluate``, ``run-seeds``, ``run-all``; not with ``--force-baselines`` or in a
    process of a seed marked ``--baselines-from-fan-out``) -- why, and what forces them: the
    command that rebuilds the token pool, with the options of the experiment (review of W3c, L-F2),
    and ``--force-baselines``; the verb agrees with what is named (review of W3c, L-F5).  No line
    on the whole experiment, without ``--force`` and for commands that force none of them."""
    args = cli.build_parser().parse_args([command, "--config", str(cfg_file), "--out", str(tmp_path), *options])
    want = line if line is None else line.replace("<config>", shlex.quote(str(cfg_file))).replace(
        "<out>", shlex.quote(str(tmp_path)))
    assert cli._not_forced_line(cli.resolve_config(args), args) == want


def test_report_on_a_subset_of_the_seeds_is_an_interim_state(cfg_file, tmp_path, monkeypatch, capsys):
    """W3b P2.5: ``report --seeds`` naming a proper subset is a "Zwischenstand einer Teilmenge der
    Seeds (kein Befund)": the log says so, naming the subset in the order of the config, and the
    help of ``report`` says the same; nothing refers to section 13 for it (the staged-seeds
    alternative is withdrawn).  The full report logs no such line."""
    from dauerfeuer import report

    monkeypatch.setattr(report, "run_report", lambda cfg, out, **kw: {})
    out = str(tmp_path / "out")
    cli.main(["report", "--config", str(cfg_file), "--out", out, "--seeds", "2,0"])
    assert "report --seeds 2,0: Zwischenstand einer Teilmenge der Seeds [0, 2] (kein Befund)" in capsys.readouterr().out
    cli.main(["report", "--config", str(cfg_file), "--out", out, "--seeds", "2,0,1"])
    cli.main(["report", "--config", str(cfg_file), "--out", out])
    assert "Zwischenstand" not in capsys.readouterr().out
    monkeypatch.setenv("COLUMNS", "1000")  # argparse wraps the help to the terminal width
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert ("report tables, figures, verdict (CPU, result files only); with --seeds naming a proper subset of the "
            "config's seeds: Zwischenstand einer Teilmenge der Seeds (kein Befund)") in text
    for source in (cli.__doc__, text):
        assert not re.search(r"section 13|Abschnitt 13", source)


def test_status_shows_the_arms_that_did_not_run(cfg_file, tmp_path, capsys):
    """W3b P2.3: ``status`` marks an arm whose meta.json records that it did not run "divergiert
    (Schritt s)" or "nicht trainiert (<reason>)", and its row's ``not_run`` holds the record; an
    arm that ran, and one without meta.json, have ``not_run`` None and no mark."""
    from dauerfeuer.utils import write_json

    args = _args(cfg_file, tmp_path)
    cfg = cli.resolve_config(args)
    paths = RunPaths.make(tmp_path / "out", cfg.name)
    write_json(paths.arm_meta(0, "A1"), {"diverged": {"step": 12, "error": "loss is not finite"}})
    write_json(paths.arm_meta(0, "A2"), {"not_trained": {"reason": "budget source A1 diverged"}})
    write_json(paths.arm_meta(1, "A1"), {"steps": 100})
    summary = cli.stage_status(cfg, args)
    rows = {seed: summary["seeds"][seed]["arms"] for seed in (0, 1, 2)}
    assert rows[0]["A1"]["not_run"] == {"diverged": {"step": 12, "error": "loss is not finite"}}
    assert rows[0]["A2"]["not_run"] == {"not_trained": {"reason": "budget source A1 diverged"}}
    assert [rows[s][a]["not_run"] for s, a in ((1, "A1"), (1, "A2"), (2, "A1"))] == [None, None, None]
    lines = capsys.readouterr().out.splitlines()
    seed0 = lines[[line.strip() for line in lines].index("seed 0: training phase 1 . phase 2 .") + 1:][:2]
    assert seed0[0].strip().startswith("A1") and seed0[0].endswith("  divergiert (Schritt 12)")
    assert seed0[1].strip().startswith("A2") and seed0[1].endswith("  nicht trainiert (budget source A1 diverged)")
    others = [line for line in lines if line.strip().startswith(("A1", "A2"))][2:]
    assert len(others) == 4 and not any("divergiert" in line or "nicht trainiert" in line for line in others)


def test_status_marks_the_files_of_an_arm_that_did_not_run_as_stale(cfg_file, tmp_path, capsys):
    """W3b P2-F4: files of an arm whose meta.json records that it did not run belong to an earlier
    run of it (the training removes them, ``train._remove_not_run``; here they were left by
    hand): ``status`` lists them under ``stale`` and marks them "veraltet" after the not-run mark.
    The files of an arm that ran are not stale."""
    from dauerfeuer.utils import write_json

    args = _args(cfg_file, tmp_path)
    cfg = cli.resolve_config(args)
    paths = RunPaths.make(tmp_path / "out", cfg.name)
    write_json(paths.arm_meta(0, "A1"), {"diverged": {"step": 12, "error": "loss is not finite"}})
    write_json(paths.arm_meta(0, "A2"), {"not_trained": {"reason": "budget source A1 diverged"}})
    write_json(paths.arm_meta(1, "A1"), {"steps": 100})
    for path in (paths.weights(0, "A1"), paths.eval_json(0, "A1"), paths.paircheck_json(0, "A1"),
                 paths.decompose_json(0, "A2"), paths.weights(1, "A1"), paths.eval_json(1, "A1")):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
    summary = cli.stage_status(cfg, args)
    rows = {seed: summary["seeds"][seed]["arms"] for seed in (0, 1)}
    assert rows[0]["A1"]["stale"] == ["weights", "eval", "paircheck"] and rows[0]["A2"]["stale"] == ["decompose"]
    assert rows[0]["A1"]["weights"] is True and rows[0]["A1"]["eval"] is True
    assert rows[1]["A1"]["stale"] == [] and rows[1]["A1"]["eval"] is True and rows[1]["A2"]["stale"] == []
    lines = capsys.readouterr().out.splitlines()
    seed0 = lines[[line.strip() for line in lines].index("seed 0: training phase 1 . phase 2 .") + 1:][:2]
    assert seed0[0].endswith("  divergiert (Schritt 12)  veraltet: weights, eval, paircheck")
    assert seed0[1].endswith("  nicht trainiert (budget source A1 diverged)  veraltet: decompose")
    assert not any("veraltet" in line for line in lines if line not in seed0)


def test_the_log_names_the_arms_that_did_not_run(capsys):
    """W3b P2.3: a stage summary with ``skipped_not_run`` pairs gets the German line "nicht
    gelaufen und übersprungen: Seed s, Arm a; ..." whether or not the command named its pairs; a
    training summary with ``diverged`` and ``not_trained`` arms the line "nicht gelaufen: Seed s,
    Arm a (divergiert bei Schritt k); Seed s, Arm b (nicht trainiert: <reason>)", in the order of
    the summary.  Empty lists give no line."""
    cli.log_summary({"evaluated": [[1, "LIN"]], "not_planned": [[1, "B"]], "skipped_not_run": [[0, "A1"], [2, "A2"]]},
                    named=False)
    out = capsys.readouterr().out
    assert "nicht gelaufen und übersprungen: Seed 0, Arm A1; Seed 2, Arm A2\n" in out and "nicht geplant" not in out
    cli.log_summary({"trained": ["seed0/phase1"], "diverged": {"0/A1": {"step": 5, "error": "loss is not finite"}},
                     "not_trained": {"0/A2": "budget source A1 diverged", "1/A2": "budget source A1 not trained"}},
                    named=True)
    assert ("nicht gelaufen: Seed 0, Arm A1 (divergiert bei Schritt 5); Seed 0, Arm A2 (nicht trainiert: budget "
            "source A1 diverged); Seed 1, Arm A2 (nicht trainiert: budget source A1 not trained)\n"
            ) in capsys.readouterr().out
    cli.log_summary({"evaluated": [], "skipped_not_run": [], "diverged": {}, "not_trained": {}}, named=True)
    assert "nicht gelaufen" not in capsys.readouterr().out


def test_compare_names_the_inputs_of_arms_that_did_not_run(cfg_file, tmp_path, monkeypatch, capsys):
    """W3b P2.3: ``compare`` lists as ``skipped_not_run`` the pairs among the comparison's missing
    inputs whose meta.json records that the arm did not run, each once, in the order of
    ``missing``, with a log line each; a missing input of an arm that ran (or has no meta.json)
    is not listed.  The comparison itself is not changed."""
    from dauerfeuer import subspace
    from dauerfeuer.utils import write_json

    paths = RunPaths.make(tmp_path / "out", "clitest_step10000")
    write_json(paths.arm_meta(0, "A2"), {"not_trained": {"reason": "budget source A1 diverged"}})
    write_json(paths.arm_meta(1, "A1"), {"diverged": {"step": 3, "error": "loss is not finite"}})
    write_json(paths.arm_meta(2, "A1"), {"steps": 100})
    missing = [{"seed": 0, "arm": "A2", "file": "weights"}, {"seed": 2, "arm": "A1", "file": "decompose_npz"},
               {"seed": 0, "arm": "A2", "file": "decompose_npz"}, {"seed": 1, "arm": "A1", "file": "weights"},
               {"seed": 1, "arm": "A2", "file": "weights"}]
    result = {"compared": [], "missing": missing}
    calls = []
    monkeypatch.setattr(subspace, "run_comparison", lambda s, seeds=None, force=False: calls.append(seeds) or result)
    monkeypatch.setattr(cli, "_session", lambda cfg, args, **kw: types.SimpleNamespace(paths=paths))
    cli.main(["compare", "--config", str(cfg_file), "--out", str(tmp_path / "out")])
    out = capsys.readouterr().out
    assert calls == [None]
    assert ("compare seed 0 arm A2: left out, it was not trained (budget source A1 diverged); the arm has not run "
            "(docs/praeregistrierung.md, sections 4 and 12)") in out
    assert ("compare seed 1 arm A1: left out, its training diverged at step 3 (loss is not finite); the arm has not "
            "run (docs/praeregistrierung.md, sections 4 and 12)") in out
    assert "nicht gelaufen und übersprungen: Seed 0, Arm A2; Seed 1, Arm A1\n" in out
    assert cli._compare_not_run(paths, result) == {**result, "skipped_not_run": [[0, "A2"], [1, "A1"]]}
    assert cli._compare_not_run(paths, {"compared": []}) == {"compared": [], "skipped_not_run": []}


def test_run_seeds_goes_on_past_an_arm_that_did_not_run(tmp_path, tiny_neox, monkeypatch, capsys):
    """W3b P2.3, end to end in this process (``run-seeds`` without ``--gpus`` on a tiny session,
    every stage real): the training of the cap arm A1 diverges at step 1, so A1 has not run and
    the budget arm A2 whose budget comes from A1 is not trained; LIN trains.  Evaluation,
    decomposition and pair check skip A1 and A2 with a log line each, list them under
    ``skipped_not_run``, work on LIN, and the command finishes; the log names the arms that did
    not run, and ``status`` marks them.  The same command again trains nothing and ends the same
    way, and so does ``run-all`` (its pool exists: ``prepare-data`` is not run here), whose
    comparison leaves A1 and A2 out with a log line each and whose report is written."""
    from conftest import make_session, tiny_arms, tiny_cfg
    from dauerfeuer import losses, train

    cfg = tiny_cfg(name="notrun", arms=[a for a in tiny_arms() if a.name in ("A1", "A2", "LIN")], seeds=(0,))
    sess = make_session(tmp_path / "out", cfg=cfg, model=tiny_neox)
    config, out = str(_tiny_config_file(tmp_path, cfg)), str(tmp_path / "out")
    real_step, real_nmse = train._arm_step, losses.output_nmse
    steps: list = []

    def step(arm, adapter, tcfg, x, v, nat_logp, nat_out, step, total, dense_threshold, with_stats):
        steps.append((arm.spec.name, step))
        with monkeypatch.context() as patch:
            if arm.spec.name == "A1" and step >= 1:
                patch.setattr(losses, "output_nmse", lambda pred, target: real_nmse(pred, target) * float("nan"))
            return real_step(arm, adapter, tcfg, x, v, nat_logp, nat_out, step, total, dense_threshold, with_stats)

    monkeypatch.setattr(train, "_arm_step", step)
    monkeypatch.setattr(cli, "_session", lambda c, a, **kw: sess)
    summaries: list = []
    real_log_summary = cli.log_summary
    monkeypatch.setattr(cli, "log_summary", lambda summary, named: summaries.append(summary)
                        or real_log_summary(summary, named))
    for attempt in range(2):
        del summaries[:], steps[:]
        cli.main(["run-seeds", "--config", config, "--out", out])
        trained, evaluated, decomposed, checked = summaries
        assert trained["diverged"] == {"0/A1": {"step": 1, "error": trained["diverged"]["0/A1"]["error"]}}
        assert trained["not_trained"] == {"0/A2": "budget source A1 diverged"}
        assert evaluated["evaluated" if attempt == 0 else "skipped"] == [[0, "LIN"]]
        assert evaluated["skipped_not_run"] == [[0, "A1"], [0, "A2"]]
        assert decomposed["skipped_not_run"] == [[0, "A2"]] and decomposed["decomposed"] == []
        assert checked["skipped_not_run"] == [[0, "A1"], [0, "A2"]] and checked["checked"] == []
        text = capsys.readouterr().out
        assert ("nicht gelaufen: Seed 0, Arm A1 (divergiert bei Schritt 1); Seed 0, Arm A2 (nicht trainiert: budget "
                "source A1 diverged)") in text
        assert text.count("nicht gelaufen und übersprungen: Seed 0, Arm A1; Seed 0, Arm A2\n") == 2  # eval, pair check
        assert text.count("nicht gelaufen und übersprungen: Seed 0, Arm A2\n") == 1  # decomposition
        if attempt == 0:
            assert ("A1", 1) in steps and ("A2", 0) not in steps
        else:
            assert steps == []  # nothing trained again
    paths = sess.paths
    assert paths.eval_json(0, "LIN").exists() and not paths.weights(0, "A1").exists()
    assert not any(p.exists() for p in (paths.weights(0, "A2"), paths.eval_json(0, "A1"), paths.eval_json(0, "A2"),
                                        paths.decompose_json(0, "A2"), paths.paircheck_json(0, "A1")))
    status = cli.stage_status(cfg, cli.build_parser().parse_args(["status", "--config", config, "--out", out]))
    assert status["seeds"][0]["arms"]["A1"]["not_run"]["diverged"]["step"] == 1
    assert status["seeds"][0]["arms"]["A2"]["not_run"] == {"not_trained": {"reason": "budget source A1 diverged"}}
    text = capsys.readouterr().out
    assert "divergiert (Schritt 1)" in text and "nicht trainiert (budget source A1 diverged)" in text
    # run-all: the seed stages as above, then the comparison and the report
    monkeypatch.setattr(cli, "stage_prepare_data", lambda cfg, args: {})
    del summaries[:], steps[:]
    assert cli.main(["run-all", "--config", config, "--out", out]) == 0
    trained, evaluated, decomposed, checked, compared = summaries
    assert steps == [] and trained["not_trained"] == {"0/A2": "budget source A1 diverged"}
    assert evaluated["skipped_not_run"] == checked["skipped_not_run"] == [[0, "A1"], [0, "A2"]]
    order = [[item["seed"], item["arm"]] for item in compared["missing"]]  # subspace's order
    assert sorted(compared["skipped_not_run"]) == [[0, "A1"], [0, "A2"]]
    assert compared["skipped_not_run"] == sorted(compared["skipped_not_run"], key=order.index)
    text = capsys.readouterr().out
    for arm in ("A1", "A2"):
        assert f"compare seed 0 arm {arm}: left out, " in text
    assert "--- report" in text and (paths.report_dir / "bericht.md").exists()


# ---------------------------------------------------------------------------- run control of wave 3c
def _compare_refused(part: str, command: str) -> str:
    """The message of ``compare`` on ``part``, a proper subset of the seeds or arms (W3c L.2)."""
    return (f"compare: {part}: the subspace comparison belongs to the whole experiment, one file over every pair of "
            "seeds of the design's arms, and a run on a subset would replace it with the pairs of that subset; run "
            f"`{command}` (without --seeds and --arms) once every seed has run")


def test_compare_on_a_subset_of_the_seeds_or_arms_stops_before_any_work(cfg_file, tmp_path, monkeypatch):
    """W3c L.2 (config seeds 0, 1, 2, arms A1, A2): ``compare`` with ``--seeds`` or ``--arms``
    naming a proper subset stops before any work -- no session, nothing written; also
    :func:`cli.run_stage` itself, the one path of the CLI to ``subspace.run_comparison`` -- with a
    message that says why (the comparison is one file over every pair; a run on a subset would
    replace it) and what to run instead (``compare`` with the options of the experiment and
    ``--force`` as given, without ``--seeds`` and ``--arms``).  Before, it ran on the subset.
    Every seed or every arm named, in any order, runs it as without them (with the seeds as
    given)."""
    from dauerfeuer import subspace

    calls = []
    out = tmp_path / "out"
    config = str(cfg_file)
    monkeypatch.setenv(DATA_ROOT_ENV, "set by the test, put back at teardown")
    monkeypatch.setattr(cli, "_session", lambda cfg, args, **kw: pytest.fail("a session was opened"))
    instead = f"dauerfeuer compare --config {config} --out {out}"
    for options, part, command in (
            (["--seeds", "1"], SEEDS_1, instead),
            (["--seeds", "2,0"], "--seeds 2,0 (not every seed of the config, [0, 1, 2])", instead),
            (["--arms", "A2"], ARMS_A2, instead),
            (["--force", "--seeds", "1", "--arms", "A2"], f"{SEEDS_1} and {ARMS_A2}", instead + " --force"),
            (["--seeds", "0,1,2", "--arms", "A2", "--gpus", "0,1"], ARMS_A2, instead),
            (["--seeds", "1", "--data-root", str(tmp_path / "pool"), "--revision", "step2000", "--force"], SEEDS_1,
             f"dauerfeuer compare --config {config} --out {out} --data-root {tmp_path / 'pool'} --revision step2000 "
             "--force")):
        with pytest.raises(SystemExit) as err:
            cli.main(["compare", "--config", config, "--out", str(out), *options])
        assert str(err.value.code) == _compare_refused(part, command), options
    assert not out.exists()
    session = types.SimpleNamespace(paths=RunPaths.make(out, "clitest_step10000"))
    monkeypatch.setattr(cli, "_session", lambda cfg, args, **kw: session)
    monkeypatch.setattr(subspace, "run_comparison", lambda s, seeds=None, force=False: calls.append((seeds, force))
                        or {"compared": []})
    args = cli.build_parser().parse_args(["compare", "--config", config, "--out", str(out), "--arms", "A2"])
    with pytest.raises(SystemExit) as err:  # run_stage, the one path of the CLI to run_comparison, stops too
        cli.run_stage("compare", session, cli.resolve_config(args), args)
    assert str(err.value.code) == _compare_refused(ARMS_A2, instead) and calls == []
    for options in ([], ["--seeds", "2,0,1"], ["--arms", "A2,A1"], ["--force", "--seeds", "1,2,0", "--arms", "A1,A2"]):
        cli.main(["compare", "--config", config, "--out", str(out), *options])
    assert calls == [(None, False), ([2, 0, 1], False), (None, False), ([1, 2, 0], True)]


def test_run_all_on_a_subset_does_not_run_the_comparison(cfg_file, tmp_path, monkeypatch, capsys):
    """W3c L.2 (config seeds 0, 1, 2, arms A1, A2): ``run-all`` with ``--seeds`` or ``--arms``
    naming a proper subset runs its seed stages on the subset, not ``compare`` -- in this process
    and over GPUs (no comparison process) -- logs one line saying why and what to run, and then
    writes the report of the subset as ``report --seeds`` does (an interim report for a subset of
    the seeds; the full report for every seed).  Without a subset, or naming all, nothing changes:
    the comparison runs, with the seeds as given.  (``--force`` with a proper subset of the arms
    stops before any work: review of W3c, L-F1.)"""
    from dauerfeuer import report

    out, config = str(tmp_path / "out"), str(cfg_file)
    stages, reports, started = [], [], []
    monkeypatch.setattr(cli, "stage_prepare_data", lambda cfg, args: {})
    monkeypatch.setattr(report, "run_report", lambda cfg, out, **kw: reports.append(kw) or {})
    instead = f"dauerfeuer compare --config {config} --out {out}"
    cases = [
        # options, the comparison runs (with these seeds), the report's arguments, the line instead of compare
        (["--seeds", "2,1"], None, {"force": False, "seeds": [1, 2]},
         "--- compare: not run, --seeds 2,1 (not every seed of the config, [0, 1, 2])"),
        (["--arms", "A2"], None, {"force": False}, f"--- compare: not run, {ARMS_A2}"),
        # --force with a proper subset of the arms stops before any work (review of W3c, L-F1; this case had
        # --force --seeds 1 --arms A2): the subset of the seeds forced, and both subsets unforced
        (["--force", "--seeds", "1"], None, {"force": True, "seeds": [1]}, f"--- compare: not run, {SEEDS_1}"),
        (["--seeds", "1", "--arms", "A2"], None, {"force": False, "seeds": [1]},
         f"--- compare: not run, {SEEDS_1} and {ARMS_A2}"),
        ([], [None], {"force": False}, None),
        (["--seeds", "1,2,0", "--arms", "A2,A1"], ["1,2,0"], {"force": False}, None),
    ]
    for gpus in (False, True):
        with monkeypatch.context() as patch:
            if gpus:
                _record_processes(patch, started)
            else:
                patch.setattr(cli, "_session", lambda cfg, args, **kw: "session")
                patch.setattr(cli, "run_stage", lambda stage, sess, cfg, args: stages.append((stage, args.seeds)) or {})
            for options, compared, report_kw, line in cases:
                del stages[:], reports[:], started[:]
                capsys.readouterr()
                cli.main(["run-all", "--config", config, "--out", out, *(["--gpus", "0,1"] if gpus else []), *options])
                text = capsys.readouterr().out
                seeds = options[options.index("--seeds") + 1] if "--seeds" in options else None
                if gpus:
                    ran = [line_[line_.index("--seeds") + 1] if "--seeds" in line_ else None
                           for line_, _ in started if line_[0] == "compare"]
                    assert all(line_[0] != "compare" or "--arms" not in line_ for line_, _ in started)
                else:
                    assert [s for s, _ in stages] == ["train", "evaluate", "decompose", "paircheck",
                                                      *(["compare"] if compared else [])], options
                    assert {given for _, given in stages} == {seeds}
                    ran = [given for stage, given in stages if stage == "compare"]
                assert ran == (compared or []), (gpus, options)
                assert reports == [report_kw], (gpus, options)
                if line is None:
                    assert text.count("--- compare\n") == 1 and "--- compare: not run" not in text
                else:
                    force = " --force" if "--force" in options else ""
                    full = (f"{line}: the subspace comparison needs every seed and arm of the config (one file over "
                            "every pair of seeds of the design's arms; a run on a subset would replace it); run "
                            f"`{instead}{force}` (without --seeds and --arms) once every seed has run\n")
                    assert text.count(full) == 1 and "--- compare\n" not in text, (gpus, options)
                    assert text.index(full) < text.index("--- report"), options


def _write_source(root, name: str, n_docs: int, n_tokens: int, first: int) -> None:
    """A JSON-lines dataset file of ``n_docs`` documents of ``n_tokens`` words ``t<id>`` each, no id
    in two documents (none is a copy of another)."""
    import json

    root.mkdir(parents=True, exist_ok=True)
    with open(root / name, "w", encoding="utf-8") as f:
        for d in range(n_docs):
            f.write(json.dumps({"text": " ".join(f"t{first + 1000 * d + i}" for i in range(n_tokens))}) + "\n")


class _Words:
    """Whitespace tokenizer: the word ``t<k>`` is token id ``k``; id 0 is the EOS token."""

    eos_token_id, eos_token = 0, "<eos>"

    def __len__(self) -> int:
        return 1_000_000

    def __call__(self, texts, add_special_tokens=True):
        return {"input_ids": [[int(word[1:]) for word in text.split()] for text in texts]}


def _whole_experiment(tmp_path, tiny_neox, monkeypatch):
    """A tiny experiment with every product of the whole experiment on disk: arms A1 (cap) and A3
    (cap and static bias; every stage takes both when named), seeds 0 and 1, the weights of every
    arm, the token pool built by ``data.run_prepare_data`` from a synthetic local dataset
    (whitespace tokenizer, no network), the native baselines with the evaluations
    (``evaluate.run_evaluation``) and the subspace comparison (``subspace.run_comparison``).  The
    stages work on the tiny session, with the random tokens ``conftest.make_session`` gives it in
    memory (the pool on disk is only checked by its bytes and mtimes); evaluation and comparison
    are real, training, decomposition and pair check (per seed and arm, none of them writes a
    product of the whole experiment) are stubs that do nothing, the report a stub that records its
    arguments.  Returns the session, its config file, the output root and the list of the report's
    arguments."""
    from conftest import make_arm_weights, make_session, tiny_cfg
    from dauerfeuer import data, decompose, evaluate, paircheck, report, subspace, train
    from dauerfeuer.config import ArmSpec, DataCfg

    hub = tmp_path / "hub"
    _write_source(hub, "train.jsonl", 30, 40, 10_000)
    _write_source(hub, "held.jsonl", 12, 70, 500_000)
    monkeypatch.setattr(data, "resolve_file", lambda dataset, filename, revision: hub / filename)
    monkeypatch.setattr(data, "load_tokenizer", lambda name, revision: _Words())
    monkeypatch.delenv(DATA_ROOT_ENV, raising=False)
    arms = [ArmSpec(name="A1", rate_cap=0.2), ArmSpec(name="A3", rate_cap=0.2, static_bias=True)]
    cfg = tiny_cfg(name="whole", arms=arms, seeds=(0, 1))
    cfg.data = DataCfg(dataset="local/synthetic", train_files=["train.jsonl"], eval_files=["held.jsonl"], seq_len=32,
                       train_tokens=24 * 32, stream_val_seqs=6, eval_docs=5, eval_min_tokens=64,
                       eval_offsets=[0, 16, 32])
    cfg.validate()
    out = tmp_path / "out"
    sess = make_session(out, cfg=cfg, model=tiny_neox)
    for seed in cfg.seeds:
        for spec in arms:
            make_arm_weights(sess, seed, spec)
    assert data.run_prepare_data(cfg, out)["built"] is True
    evaluate.run_evaluation(sess)
    assert subspace.run_comparison(sess)["skipped"] is False
    reports: list = []
    monkeypatch.setattr(train, "run_training", lambda s, **kw: {"trained": [], "skipped": []})
    monkeypatch.setattr(decompose, "run_decomposition", lambda s, **kw: {"decomposed": []})
    monkeypatch.setattr(paircheck, "run_paircheck", lambda s, **kw: {"checked": []})
    monkeypatch.setattr(report, "run_report", lambda cfg, out, **kw: reports.append(kw) or {})
    return sess, str(_tiny_config_file(tmp_path, cfg)), str(out), reports


PRODUCTS = ("pool", "baselines", "comparison")


def _names_a_subset(options: list[str]) -> bool:
    """Whether ``options`` name a proper subset of the seeds 0, 1 or of the arms A1, A3 of
    :func:`_whole_experiment`."""
    seeds = options[options.index("--seeds") + 1].split(",") if "--seeds" in options else ["0", "1"]
    arms = options[options.index("--arms") + 1].split(",") if "--arms" in options else ["A1", "A3"]
    return set(seeds) != {"0", "1"} or set(arms) != {"A1", "A3"}


def _products(sess) -> dict[str, list[tuple[str, bytes, int]]]:
    """Name, bytes and mtime of every file of the products of the whole experiment: the token pool,
    the native baselines, the subspace comparison."""
    from dauerfeuer.session import data_tag

    paths = sess.paths
    files = {"pool": sorted((paths.data_root / data_tag(sess.cfg)).iterdir()),
             "baselines": [paths.baselines_json, paths.baselines_npz], "comparison": [paths.compare_json,
                                                                                    paths.compare_npz]}
    return {kind: [(f.name, f.read_bytes(), f.stat().st_mtime_ns) for f in found] for kind, found in files.items()}


def _recomputed(before: dict, after: dict) -> dict[str, bool]:
    """Per product, whether it was written again: False if every file has the bytes and the mtime
    it had, True if every file has another mtime (a product written in part fails)."""
    result = {}
    for kind in PRODUCTS:
        assert [name for name, _, _ in before[kind]] == [name for name, _, _ in after[kind]], kind
        if before[kind] == after[kind]:
            result[kind] = False
        else:
            assert all(b[2] != a[2] for b, a in zip(before[kind], after[kind])), f"{kind} written in part"
            result[kind] = True
    return result


def _evaluations(sess) -> dict[tuple[int, str], int]:
    """The mtime of the evaluation of every pair of seed and arm."""
    return {(seed, arm.name): sess.paths.eval_json(seed, arm.name).stat().st_mtime_ns
            for seed in sess.cfg.seeds for arm in sess.cfg.arms}


EVERY_PAIR = {(0, "A1"), (0, "A3"), (1, "A1"), (1, "A3")}
NOTHING = (False, False, False)
REFUSED = "stops before any work"  # train, run-seeds and run-all with --force and a proper subset of the arms (L-F1)
# command -> cases: options, whether the token pool, the baselines and the comparison are recomputed, the
# evaluations recomputed, and for run-all the report's arguments, REFUSED where the command stops before any work
# (seeds 0 and 1, arms A1 and A3)
WHOLE_CASES = {
    "run-all": [
        ([], NOTHING, set(), {"force": False}),
        (["--force", "--seeds", "1"], NOTHING, {(1, "A1"), (1, "A3")}, {"force": True, "seeds": [1]}),
        (["--arms", "A3"], NOTHING, set(), {"force": False}),
        (["--force-baselines", "--seeds", "1", "--arms", "A1"], (False, True, False), set(),
         {"force": False, "seeds": [1]}),
        # review of W3c, L-F1: before, these ran (the arms not named were retrained, and only the evaluations of
        # the arms named were recomputed)
        (["--force", "--arms", "A3"], NOTHING, set(), REFUSED),
        (["--force", "--seeds", "1", "--arms", "A3"], NOTHING, set(), REFUSED),
        (["--force", "--force-baselines", "--arms", "A1"], NOTHING, set(), REFUSED),
        (["--force", "--seeds", "1,0", "--arms", "A3,A1"], (True, True, True), EVERY_PAIR, {"force": True}),
        (["--force"], (True, True, True), EVERY_PAIR, {"force": True}),
    ],
    "run-seeds": [
        (["--force", "--seeds", "1"], NOTHING, {(1, "A1"), (1, "A3")}, None),
        (["--force-baselines", "--arms", "A3"], (False, True, False), set(), None),
        (["--force", "--arms", "A3"], NOTHING, set(), REFUSED),  # L-F1, as above
        (["--force", "--seeds", "1", "--arms", "A1"], NOTHING, set(), REFUSED),
        (["--force", "--force-baselines", "--seeds", "0"], (False, True, False), {(0, "A1"), (0, "A3")}, None),
        (["--force", "--arms", "A1,A3"], (False, True, False), EVERY_PAIR, None),
    ],
    "evaluate": [
        (["--force", "--arms", "A1"], (False, False, False), {(0, "A1"), (1, "A1")}, None),
        (["--force", "--seeds", "0", "--arms", "A3"], (False, False, False), {(0, "A3")}, None),
        (["--force", "--force-baselines", "--arms", "A3"], (False, True, False), {(0, "A3"), (1, "A3")}, None),
        (["--force", "--seeds", "1,0"], (False, True, False), EVERY_PAIR, None),
        ([], (False, False, False), set(), None),
    ],
}


@pytest.mark.parametrize("command", list(WHOLE_CASES))
def test_force_recomputes_the_products_of_the_whole_experiment_only_on_the_whole_experiment(
        command, tmp_path, tiny_neox, monkeypatch, capsys):
    """W3c L.1 and L.2, by the bytes and mtimes of the products (:func:`_whole_experiment`: token
    pool, evaluation and comparison real): the token pool (``prepare-data`` as the first step of
    ``run-all``), the native baselines and the subspace comparison are recomputed by ``--force``
    only on the whole experiment (every seed and every arm, also all of them named); with a proper
    subset of the seeds, of the arms or of both every one of them keeps its bytes and mtime, while
    ``--force`` still recomputes the evaluations of the pairs named, and ``--force-baselines``
    recomputes the baselines with any subset.  ``run-all`` on a subset does not run the comparison
    and reports on the subset of the seeds.  ``run-all`` and ``run-seeds`` with ``--force`` and a
    proper subset of the arms stop before any work: every product and every evaluation keeps its
    bytes and mtime, no report is written, no process starts (review of W3c, L-F1).  The same in
    this process and over GPUs (``--gpus 0,1``, every process run here through ``cli.main``; a
    comparison process only on the whole experiment).  The line of :func:`cli._not_forced_line`
    is the one line of the log that says what ``--force`` leaves unforced, in all processes
    together (review of W3c, L-F4: before, over GPUs every process of a seed logged its own such
    line).  Before W3c L.1 a subset of the arms forced the baselines and the token pool, a subset
    of the seeds the token pool, and ``run-all`` on a subset recomputed the comparison of the
    subset."""
    sess, config, out, reports = _whole_experiment(tmp_path, tiny_neox, monkeypatch)
    started: list = []
    for gpus in (False, True):
        with monkeypatch.context() as patch:
            if gpus:
                _run_processes_here(patch, sess, started)
            else:
                patch.setattr(cli, "_session", lambda cfg, args, **kw: sess)
                patch.setattr(cli, "_start_pinned", lambda *a, **kw: pytest.fail("a process was started"))
            for options, recomputed, evaluations, report_kw in WHOLE_CASES[command]:
                argv = [command, "--config", config, "--out", out, *(["--gpus", "0,1"] if gpus else []), *options]
                before, evaluated = _products(sess), _evaluations(sess)
                del reports[:], started[:]
                capsys.readouterr()
                where = (command, gpus, options)
                if report_kw == REFUSED:
                    with pytest.raises(SystemExit, match=f"^{command}: --force with .*training takes no --arms"):
                        cli.main(argv)
                else:
                    cli.main(argv)
                text = capsys.readouterr().out
                assert _recomputed(before, _products(sess)) == dict(zip(PRODUCTS, recomputed)), where
                evaluated_now = _evaluations(sess)
                assert {pair for pair, mtime in evaluated_now.items() if mtime != evaluated[pair]} == evaluations, where
                if report_kw == REFUSED:
                    assert reports == [] and started == [] and text == "", where
                    continue
                if command == "run-all":
                    assert reports == [report_kw], where
                args = cli.build_parser().parse_args(argv)
                line = cli._not_forced_line(cli.resolve_config(args), args)
                logged = re.findall(r"^\[\d\d:\d\d:\d\d\] (--force with .*)$", text, re.M)
                assert logged == ([] if line is None else [line]), where
                compares = command == "run-all" and not _names_a_subset(options)
                assert ("--- compare\n" in text) is compares, where
                assert ("--- compare: not run, " in text) is (command == "run-all" and not compares), where
                if gpus:
                    assert len([line_ for line_, _ in started if line_[0] == "compare"]) == int(compares), where


def _run_processes_here(monkeypatch, sess, started: list) -> None:
    """``Popen`` that runs the command line of every process the calling process starts through
    ``cli.main``, in this interpreter, one after the other, on the tiny session ``sess`` (opened only
    inside such a process, on ``--device cuda``); every process is recorded as (command line after
    ``python -m dauerfeuer.cli``, ``CUDA_VISIBLE_DEVICES``) and exits 0.  No stage is replaced
    here; a process started inside another one fails the test."""
    inside: list[bool] = []

    def child_session(cfg, args, **kw):
        assert inside, "the calling process opened a session"
        assert args.device == "cuda" and cfg.name == sess.cfg.name
        return sess

    class FakeProc:
        def __init__(self, cmd, env, stdout, stderr):
            assert cmd[:3] == [cli.sys.executable, "-m", "dauerfeuer.cli"]
            assert not inside, f"{cmd[3:]} started inside another process"
            started.append((cmd[3:], env["CUDA_VISIBLE_DEVICES"]))
            inside.append(True)
            try:
                cli.main(cmd[3:])
            finally:
                inside.pop()

        def poll(self):
            return 0

    monkeypatch.setattr(cli, "_session", child_session)
    monkeypatch.setattr(cli.subprocess, "Popen", FakeProc)
    monkeypatch.setattr(cli.time, "sleep", lambda s: None)


def test_prepare_data_rebuilds_the_token_pool_only_on_the_whole_experiment(tmp_path, tiny_neox, monkeypatch, capsys):
    """W3c L.1, by the bytes and mtimes of the token pool built from a synthetic local dataset:
    ``prepare-data --force`` with a proper subset of the seeds, of the arms or of both reuses the
    pool exactly as without ``--force`` (every file keeps its bytes and mtime; the summary says
    ``built: False``) and logs one line saying so; on the whole experiment, also with every seed
    and arm named, it rebuilds the pool (every file written again, the token arrays with the same
    bytes: the build is deterministic) and logs no such line.  Before W3c L.1 every ``--force``
    rebuilt it."""
    sess, config, out, _ = _whole_experiment(tmp_path, tiny_neox, monkeypatch)
    monkeypatch.setattr(cli, "_session", lambda cfg, args, **kw: pytest.fail("prepare-data opened a session"))
    for options, rebuilt in ((["--force", "--seeds", "1"], False), (["--force", "--arms", "A3"], False),
                             (["--force", "--seeds", "0", "--arms", "A1"], False), ([], False),
                             (["--force", "--seeds", "1,0", "--arms", "A3,A1"], True), (["--force"], True)):
        before = _products(sess)
        capsys.readouterr()
        cli.main(["prepare-data", "--config", config, "--out", out, *options])
        text = capsys.readouterr().out
        after = _products(sess)
        assert _recomputed(before, after) == {"pool": rebuilt, "baselines": False, "comparison": False}, options
        arrays = [(name, data) for name, data, _ in before["pool"] if name != "manifest.json"]  # it records the time
        assert [(name, data) for name, data, _ in after["pool"] if name != "manifest.json"] == arrays, options
        assert (f"'built': {rebuilt}," in text) and text.count("of the whole experiment is only checked or reused") == (
            int("--force" in options and not rebuilt)), options


# ---------------------------------------------------------------------------- review of wave 3c, run control
def _training_refused(command: str, part: str, later: str, evaluate_extra: str = "") -> str:
    """The message of ``train``, ``run-seeds`` or ``run-all`` with ``--force`` and ``part``, a
    proper subset of the arms (review of W3c, L-F1).  ``later``: the options of the commands it
    names between ``dauerfeuer <stage>`` and ``--force`` (the experiment's, then ``--seeds``,
    ``--arms`` and ``--gpus`` as given); ``evaluate_extra``: what ``evaluate`` takes besides."""
    commands = ", ".join(f"`dauerfeuer {stage} {later}{evaluate_extra if stage == 'evaluate' else ''} --force`"
                         for stage in ("evaluate", "decompose", "paircheck"))
    return (f"{command}: --force with {part}: training takes no --arms -- the arms of a phase train together, so "
            "--force would retrain every arm of the seeds named, also the arms not named, and a retraining need not "
            "be bitwise the same on other hardware: their evaluations, decompositions and pair checks would no "
            f"longer belong to their weights; to recompute the stages after training of the arms named only, run "
            f"{commands}; to retrain every arm of the seeds named, give --force without --arms")


def test_training_takes_force_only_with_every_arm(cfg_file, tmp_path, monkeypatch):
    """Review of W3c, L-F1 (config seeds 0, 1, 2, arms A1, A2): ``train``, ``run-seeds`` and
    ``run-all`` with ``--force`` and ``--arms`` naming a proper subset of the arms stop before any
    work -- in this process and over GPUs: no session, no process, no token pool, nothing written;
    also :func:`cli.run_stage` itself, the one path of the CLI to ``train.run_training`` -- with a
    message (known answers) that says why (training takes no arms: the arms of a phase train
    together, and a retraining of the arms not named would leave their results without their
    weights) and what to run instead: ``evaluate``, ``decompose`` and ``paircheck`` with the
    options of the experiment, ``--seeds``, ``--arms`` and ``--gpus`` as given
    (``--force-baselines`` for ``evaluate`` where given) and ``--force``; or ``--force`` without
    ``--arms``.  Before, they retrained every arm of the seeds named.  Every arm named (in any
    order), ``--force`` without ``--arms`` and ``--arms`` without ``--force`` (also with
    ``--force-baselines``) run as before, and the stages after training take ``--force`` with any
    arms."""
    from dauerfeuer import report, train

    monkeypatch.setenv(DATA_ROOT_ENV, "set by the test, put back at teardown")
    started: list = []
    _record_processes(monkeypatch, started)
    monkeypatch.setattr(cli, "stage_prepare_data", lambda cfg, args: pytest.fail("the token pool was touched"))
    monkeypatch.setattr(train, "run_training", lambda s, **kw: pytest.fail("run_training was called"))
    config, out, pool = str(cfg_file), str(tmp_path / "out"), str(tmp_path / "pool")
    experiment = f"--config {shlex.quote(config)} --out {shlex.quote(out)}"
    seeds_2_0 = "--seeds 2,0 (not every seed of the config, [0, 1, 2])"
    arms_a1 = "--arms A1 (not every arm of the config, ['A1', 'A2'])"
    for command, options, part, later, extra in (
            ("train", ["--force", "--arms", "A2"], ARMS_A2, f"{experiment} --arms A2", ""),
            ("run-seeds", ["--arms", "A1", "--force"], arms_a1, f"{experiment} --arms A1", ""),
            ("run-all", ["--force", "--arms", "A2"], ARMS_A2, f"{experiment} --arms A2", ""),
            ("run-seeds", ["--seeds", "1", "--force", "--arms", "A2", "--gpus", "0,1"], f"{SEEDS_1} and {ARMS_A2}",
             f"{experiment} --seeds 1 --arms A2 --gpus 0,1", ""),
            ("run-all", ["--force-baselines", "--force", "--seeds", "1", "--arms", "A2"], f"{SEEDS_1} and {ARMS_A2}",
             f"{experiment} --seeds 1 --arms A2", " --force-baselines"),
            ("train", ["--force", "--seeds", "2,0", "--arms", "A1", "--gpus", "3", "--phases", "2"],
             f"{seeds_2_0} and {arms_a1}", f"{experiment} --seeds 2,0 --arms A1 --gpus 3", ""),
            ("run-all", ["--force", "--arms", "A2", "--data-root", pool, "--revision", "step2000"], ARMS_A2,
             f"{experiment} --data-root {shlex.quote(pool)} --revision step2000 --arms A2", "")):
        with pytest.raises(SystemExit) as err:
            cli.main([command, "--config", config, "--out", out, *options])
        assert str(err.value.code) == _training_refused(command, part, later, extra), (command, options)
    assert started == [] and not (tmp_path / "out").exists() and not (tmp_path / "pool").exists()
    args = cli.build_parser().parse_args(["train", "--config", config, "--out", out, "--force", "--arms", "A2"])
    with pytest.raises(SystemExit) as err:  # run_stage, the one path of the CLI to run_training, stops too
        cli.run_stage("train", "session", cli.resolve_config(args), args)
    assert str(err.value.code) == _training_refused("train", ARMS_A2, f"{experiment} --arms A2")

    calls: list = []
    monkeypatch.setattr(cli, "_session", lambda cfg, args, **kw: "session")
    monkeypatch.setattr(cli, "run_stage", lambda stage, sess, cfg, args: calls.append((stage, args.force, args.arms))
                        or {})
    monkeypatch.setattr(cli, "stage_prepare_data", lambda cfg, args: {})
    monkeypatch.setattr(report, "run_report", lambda cfg, out, **kw: {})
    for command, options in (("train", ["--force", "--arms", "A2,A1"]), ("train", ["--arms", "A2"]),
                             ("train", ["--force"]), ("run-seeds", ["--force-baselines", "--arms", "A2"]),
                             ("run-seeds", ["--force", "--arms", "A1,A2"]), ("run-all", ["--arms", "A1"]),
                             ("evaluate", ["--force", "--arms", "A2"]), ("decompose", ["--force", "--arms", "A2"]),
                             ("paircheck", ["--force", "--arms", "A2"])):
        del calls[:]
        cli.main([command, "--config", config, "--out", out, *options])
        stages = list(cli.SEED_STAGES) if command in ("run-seeds", "run-all") else [command]
        arms = options[options.index("--arms") + 1] if "--arms" in options else None
        assert calls == [(stage, "--force" in options, arms) for stage in stages], (command, options)


def test_force_with_a_subset_of_the_arms_leaves_every_weight_and_result_as_it_was(tmp_path, tiny_neox, monkeypatch,
                                                                                    capsys):
    """Review of W3c, L-F1, end to end on a tiny session (arms A1 and A2, A2's budget from A1; seed
    0; training and evaluation real, decomposition and pair check stubs).  After ``run-seeds``,
    every later training is made not bitwise the same, as a retraining on other hardware need not
    be (every weight a phase writes moves by 1e-6, and no stored weight file holds).  ``run-seeds``,
    ``train`` and ``run-all`` with ``--force --arms A2`` then stop before any work: every file of
    the output root keeps its bytes and mtime, and the evaluation of every arm still belongs to its
    weights (``weights_sha256``, which the collector checks: a run whose evaluation does not belong
    to its weights counts as not run).  Before, ``--force`` retrained A1 too (the arms of a phase
    train together) while only A2 was evaluated again, so A1's evaluation no longer belonged to its
    weights.  The commands the message names do what it says: run as named, ``evaluate`` recomputes
    the evaluation of A2 alone (``decompose`` and ``paircheck`` are stubs here); ``run-seeds
    --force`` without ``--arms`` retrains both arms and evaluates both again, each evaluation
    belonging to its new weights."""
    import json
    from pathlib import Path

    from conftest import make_session, tiny_cfg
    from dauerfeuer import decompose, paircheck, train
    from dauerfeuer.config import ArmSpec
    from dauerfeuer.utils import sha256_file

    arms = [ArmSpec(name="A1", rate_cap=0.2), ArmSpec(name="A2", rate_cap=None, budget_from="A1")]
    cfg = tiny_cfg(name="armsforce", arms=arms, seeds=(0,))
    sess = make_session(tmp_path / "out", cfg=cfg, model=tiny_neox)
    config, out = str(_tiny_config_file(tmp_path, cfg)), str(tmp_path / "out")
    paths = sess.paths
    monkeypatch.setattr(cli, "_session", lambda c, a, **kw: sess)
    monkeypatch.setattr(decompose, "run_decomposition", lambda s, **kw: {"decomposed": []})
    monkeypatch.setattr(paircheck, "run_paircheck", lambda s, **kw: {"checked": []})
    monkeypatch.setattr(cli, "stage_prepare_data", lambda cfg, args: pytest.fail("the token pool was touched"))
    cli.main(["run-seeds", "--config", config, "--out", out])

    def files() -> dict:
        root = Path(out)
        return {str(f.relative_to(root)): (f.read_bytes(), f.stat().st_mtime_ns) for f in sorted(root.rglob("*"))
                if f.is_file()}

    def belongs(arm: str) -> bool:
        return json.loads(paths.eval_json(0, arm).read_text())["weights_sha256"] == sha256_file(paths.weights(0, arm))

    real_save = train.save_folded

    def save_not_bitwise_the_same(path, folded, metadata):
        for tensor in folded.state().values():
            if tensor.is_floating_point():
                tensor.data.add_(1e-6)
        return real_save(path, folded, metadata)

    monkeypatch.setattr(train, "save_folded", save_not_bitwise_the_same)
    monkeypatch.setattr(train, "_holds", lambda path, folded, metadata: False)
    assert belongs("A1") and belongs("A2")
    message = None
    for command in ("run-seeds", "train", "run-all"):
        before = files()
        capsys.readouterr()
        try:
            cli.main([command, "--config", config, "--out", out, "--force", "--arms", "A2"])
        except SystemExit as stop:
            message = str(stop.code)
        else:
            message = None
        assert belongs("A1") and belongs("A2"), command
        assert files() == before, command
        assert message == _training_refused(command, "--arms A2 (not every arm of the config, ['A1', 'A2'])",
                                            f"--config {shlex.quote(config)} --out {shlex.quote(out)} --arms A2")
        assert capsys.readouterr().out == "", command

    weights = {arm: sha256_file(paths.weights(0, arm)) for arm in ("A1", "A2")}
    evaluated = {arm: paths.eval_json(0, arm).stat().st_mtime_ns for arm in ("A1", "A2")}
    named = re.findall(r"`(dauerfeuer [a-z]+ [^`]*)`", message)
    assert [shlex.split(line)[1] for line in named] == ["evaluate", "decompose", "paircheck"]
    for line in named:
        cli.main(shlex.split(line)[1:])
    assert {arm: sha256_file(paths.weights(0, arm)) for arm in ("A1", "A2")} == weights
    assert paths.eval_json(0, "A1").stat().st_mtime_ns == evaluated["A1"]
    assert paths.eval_json(0, "A2").stat().st_mtime_ns != evaluated["A2"]
    assert belongs("A1") and belongs("A2")
    cli.main(["run-seeds", "--config", config, "--out", out, "--force"])
    assert all(sha256_file(paths.weights(0, arm)) != weights[arm] for arm in ("A1", "A2"))
    assert belongs("A1") and belongs("A2")


def test_a_refused_token_pool_names_the_command_that_rebuilds_it(tmp_path, tiny_neox, monkeypatch, capsys):
    """Review of W3c, L-F2 (W3c L.1).  The token pool of :func:`_whole_experiment` holds 5
    evaluation documents; a config of the same experiment that asks for 4 has another fingerprint.
    ``prepare-data --force`` with a proper subset of the seeds or of the arms (and ``run-all`` so,
    its first step) does not rebuild the pool, and ``data.check_pool`` refuses it as without
    ``--force`` -- with a message that asks for "--force on the command line", which the command
    had given.  The refusal is now raised again with the same type, ``data``'s refusal as its cause
    and its message completed: ``--force`` with that subset does not rebuild the pool, the command
    named (``prepare-data`` with the options of the experiment and ``--force``) does; the line of
    the log names that command too.  Every file of the pool keeps its bytes and mtime.  So also
    for a pool whose arrays do not fit the config (``data.DataError`` of ``data.load_pool``, whose
    message ends without a period).  Without ``--force``, the refusal is ``data``'s own, and so is
    an error whose message does not ask for ``--force``.  The command named rebuilds the pool."""
    import copy

    import numpy as np
    import yaml

    from dauerfeuer import data
    from dauerfeuer.config import config_to_dict
    from dauerfeuer.session import data_tag

    sess, config, out, _ = _whole_experiment(tmp_path, tiny_neox, monkeypatch)
    monkeypatch.setattr(cli, "_session", lambda cfg, args, **kw: pytest.fail("a session was opened"))
    fewer = copy.deepcopy(sess.cfg)
    fewer.data.eval_docs = 4
    fewer.validate()
    config_4 = tmp_path / "whole_4_docs.yaml"
    config_4.write_text(yaml.safe_dump(config_to_dict(fewer)), encoding="utf-8")
    config_4 = str(config_4)
    pool_dir = sess.paths.data_root / data_tag(sess.cfg)
    assert pool_dir == sess.paths.data_root / data_tag(fewer)  # the same directory: data_tag ignores eval_docs

    def rebuild(config_file: str) -> str:
        return f"dauerfeuer prepare-data --config {shlex.quote(config_file)} --out {shlex.quote(out)} --force"

    def refused(command: str, config_file: str, options: list[str], part: str, kind: type) -> str:
        before = _products(sess)
        capsys.readouterr()
        with pytest.raises(RuntimeError) as err:
            cli.main([command, "--config", config_file, "--out", out, *options])
        text = capsys.readouterr().out
        cause = err.value.__cause__
        assert type(err.value) is kind and type(cause) is kind, (command, options)
        head = str(cause) if str(cause).endswith(".") else f"{cause}."
        assert str(err.value) == (f"{head} --force with {part} does not rebuild it: the token pool belongs to the "
                                  f"whole experiment (W3c L.1); `{rebuild(config_file)}` (without --seeds and --arms) "
                                  "rebuilds it"), (command, options)
        assert text.count(f"; `{rebuild(config_file)}` (without --seeds and --arms) rebuilds the token pool") == 1
        assert _recomputed(before, _products(sess)) == {"pool": False, "baselines": False, "comparison": False}
        return str(cause)

    seeds_1 = "--seeds 1 (not every seed of the config, [0, 1])"
    arms_a3 = "--arms A3 (not every arm of the config, ['A1', 'A3'])"
    for command, options, part in (("prepare-data", ["--force", "--seeds", "1"], seeds_1),
                                   ("prepare-data", ["--force", "--arms", "A3"], arms_a3),
                                   ("run-all", ["--force", "--seeds", "1"], seeds_1)):
        cause = refused(command, config_4, options, part, RuntimeError)
        assert "holds a token pool with another fingerprint" in cause
        assert cause.endswith("rebuild the pool with force=True (--force on the command line).")
    with pytest.raises(RuntimeError) as err:  # without --force: data's own refusal
        cli.main(["prepare-data", "--config", config_4, "--out", out, "--seeds", "1"])
    assert err.value.__cause__ is None and str(err.value).endswith("(--force on the command line).")

    def unreadable(cfg):
        raise RuntimeError("the tokenizer could not be read")

    with monkeypatch.context() as patch:  # an error that does not ask for --force passes unchanged
        patch.setattr(data, "pool_fingerprint", unreadable)
        with pytest.raises(RuntimeError) as err:
            cli.main(["prepare-data", "--config", config_4, "--out", out, "--force", "--seeds", "1"])
    assert err.value.__cause__ is None and str(err.value) == "the tokenizer could not be read"

    # arrays that do not fit the config: the fingerprint is this config's, the evaluation documents are 4, not 5
    np.save(pool_dir / "eval_docs.npy", np.load(pool_dir / "eval_docs.npy")[:4])
    cause = refused("prepare-data", config, ["--force", "--arms", "A3"], arms_a3, data.DataError)
    assert "the stored arrays do not fit the data settings of the config" in cause and not cause.endswith(".")
    capsys.readouterr()
    cli.main(shlex.split(rebuild(config))[1:])
    assert "'built': True" in capsys.readouterr().out
    assert data.load_pool(sess.cfg, pool_dir).eval_docs.shape == (5, 64)


def test_a_forced_subset_over_gpus_logs_what_it_leaves_unforced_once(tmp_path, tiny_neox, monkeypatch, capsys):
    """Review of W3c, L-F4 (W3c L.1), every process run in this interpreter (:func:`_fan_out_session`:
    arm A1, seeds 0 and 1): ``evaluate``, ``run-seeds`` and ``run-all`` with ``--force --seeds 1
    --gpus 3,4`` log the line of :func:`cli._not_forced_line` once, in the calling process; the
    process of seed 1 is marked ``--baselines-from-fan-out`` and logs no such line of its own
    (before, it was unmarked and logged one naming "--seeds 1" again; with several seeds named,
    every process of a seed logged one naming its own seed).  Nobody forces the baselines (the
    baselines process and the process of the seed check them: ``run_baselines`` without force,
    nothing written), the process of the seed says so, and ``--force`` still recomputes the arm of
    seed 1 (seed 0's evaluation stays)."""
    sess, config = _fan_out_session(tmp_path, tiny_neox)
    paths = sess.paths
    started, calls, writes = [], [], []
    _run_every_process_here(monkeypatch, sess, started, calls, writes)
    out = str(tmp_path / "out")

    def identity(seed):
        return tuple((f.stat().st_ino, f.stat().st_mtime_ns) for f in (paths.eval_json(seed, "A1"),
                                                                       paths.eval_npz(seed, "A1")))

    for command in ("evaluate", "run-seeds", "run-all"):
        before = {seed: identity(seed) for seed in (0, 1)}
        del started[:], calls[:], writes[:]
        capsys.readouterr()
        argv = [command, "--config", config, "--out", out, "--force", "--seeds", "1", "--gpus", "3,4"]
        cli.main(argv)
        text = capsys.readouterr().out
        args = cli.build_parser().parse_args(argv)
        line = cli._not_forced_line(cli.resolve_config(args), args)
        assert line is not None and "--seeds 1 (not every seed of the config, [0, 1])" in line
        assert re.findall(r"^\[\d\d:\d\d:\d\d\] (--force with .*)$", text, re.M) == [line], command
        seed_lines = [line_ for line_, _ in started if "--baselines-only" not in line_]
        assert len(seed_lines) == 1 and "--baselines-from-fan-out" in seed_lines[0], command
        assert text.count("--force recomputes the arms; the baselines process of the fan-out has recomputed or "
                          "checked the baselines before this process started; they are only checked here "
                          "(--baselines-from-fan-out)\n") == 1, command
        assert writes == [] and calls and all(force is False for _, force in calls), command
        assert identity(1) != before[1] and identity(0) == before[0], command
