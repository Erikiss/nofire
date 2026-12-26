"""Command line plumbing (no network; where a stage runs, on a tiny random model)."""

from __future__ import annotations

import re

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
    ``run-seeds``); training and decomposition do not read them.  With one seed and ``--gpus``
    the command is a fan-out of one, on the first GPU of ``--gpus`` (the baselines likewise;
    ``--device`` does not apply), and the calling process opens no session.  Without ``--gpus``
    the command runs in this process, on ``--device``, and starts no other process."""
    events: list = []
    _fake_fan_out(monkeypatch, events)
    monkeypatch.setattr(cli, "_session", lambda cfg, args, **kw: pytest.fail("the calling process opened a session"))
    cli.main([argv[0], "--config", str(cfg_file), "--out", str(tmp_path / "out"), "--gpus", "0,1", *argv[1:]])
    processes = [("process", argv[0], str(seed), gpu) for seed, gpu in ((0, "0"), (1, "1"), (2, "0"))]
    assert events == ([baselines] if baselines else []) + processes
    del events[:]
    cli.main([argv[0], "--config", str(cfg_file), "--out", str(tmp_path / "out"), "--gpus", "3,5", "--seeds", "1",
              "--device", "cpu", *argv[1:]])
    assert events == ([baselines] if baselines else []) + [("process", argv[0], "1", "3")]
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
    ``--seeds``, and ``--baselines-from-fan-out`` when the command is forced (the baselines
    process alone forces the baselines); the options that define the experiment, ``--force`` and
    ``--seeds`` reach the baselines and comparison processes as given."""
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

    # named seeds, forced, another revision and token pool location: the options as given
    monkeypatch.setenv(DATA_ROOT_ENV, "set by the test, put back at teardown")
    del started[:], reports[:]
    data_root = str(tmp_path / "pool")
    cli.main(["run-all", "--config", config, "--out", out, "--gpus=2,3", "--force", "--seeds", "2,1", "--data-root",
              data_root, "--revision", "step2000", "--accept-pilot-blockers"])
    experiment = ["--config", config, "--out", out, "--data-root", data_root, "--revision", "step2000"]
    seed = ["run-seeds", "--config", config, "--out", out, "--force", "--data-root", data_root, "--revision",
            "step2000", "--accept-pilot-blockers", "--baselines-from-fan-out", "--seeds"]
    assert started == [(["evaluate", *experiment, "--force", "--baselines-only", "--device", "cuda"], "2"),
                       ([*seed, "2", "--device", "cuda"], "2"), ([*seed, "1", "--device", "cuda"], "3"),
                       (["compare", *experiment, "--force", "--seeds", "2,1", "--device", "cuda"], "2")]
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
    the same way (its compare step gets the seeds as given)."""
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
    assert stages == [(s, [2, 1]) for s in ("train", "evaluate", "decompose", "paircheck", "compare")]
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
    (``--seed-from-fan-out``), gets none; nor does an empty list or no list."""
    left_out = {"decomposed": [[0, "A2"]], "not_planned": [[1, "A1"], [2, "A2"]]}
    monkeypatch.setattr(cli, "_session", lambda cfg, args, **kw: "session")
    monkeypatch.setattr(cli, "run_stage", lambda stage, sess, cfg, args: dict(left_out))
    out = str(tmp_path / "out")
    line = "nicht geplant und übersprungen: Seed 1, Arm A1; Seed 2, Arm A2\n"
    for options, named in (([], False), (["--seeds", "1,2"], True), (["--arms", "A1,A2"], True),
                           (["--seed-from-fan-out", "--seeds", "1"], False),
                           (["--seed-from-fan-out", "--seeds", "1", "--arms", "A1"], True)):
        for command in ("decompose", "compare"):
            cli.main([command, "--config", str(cfg_file), "--out", out, *options])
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
    ("compare", ("--seeds", "1")): "Seed 1, Arm A2c5",
    ("compare", ("--seed-from-fan-out", "--seeds", "1")): None,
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
    ("evaluate", ["--force", "--seeds", "1"], [("1", "0")], True, True),
    ("run-seeds", [], [("0", "0"), ("1", "1"), ("2", "0")], False, False),
    ("run-seeds", ["--force"], [("0", "0"), ("1", "1"), ("2", "0")], True, True),
    ("run-seeds", ["--force", "--seeds", "2"], [("2", "0")], True, True),
    ("run-all", [], [("0", "0"), ("1", "1"), ("2", "0")], False, False),
    ("run-all", ["--force"], [("0", "0"), ("1", "1"), ("2", "0")], True, True),
    ("run-all", ["--force", "--seeds", "1"], [("1", "0")], True, True),
    ("paircheck", ["--force"], [("0", "0"), ("1", "1"), ("2", "0")], False, False),  # never forces them
    ("paircheck", ["--force", "--seeds", "1"], [("1", "0")], False, False),
    ("train", ["--force"], [("0", "0"), ("1", "1"), ("2", "0")], None, False),  # does not read them
    ("decompose", ["--force", "--seeds", "1"], [("1", "0")], None, False),
]


@pytest.mark.parametrize("command, options, seeds, baselines, marked", FAN_OUTS)
def test_the_command_lines_of_a_fan_out(cfg_file, tmp_path, monkeypatch, command, options, seeds, baselines, marked):
    """The exact command line of every process of a fan-out over ``--gpus 0,1``.  The baselines
    process (``evaluate``, ``paircheck``, ``run-seeds``, ``run-all``) runs first, on GPU 0, with
    ``--force`` only for a forced ``evaluate``, ``run-seeds`` or ``run-all``; the processes of the
    seeds of exactly these three commands then carry ``--baselines-from-fan-out`` (they do not
    force the baselines again); without ``--force`` the lines are those of the code before this
    marker existed.  A single seed is a fan-out of one on GPU 0.  The comparison of ``run-all``
    runs after the seeds, on GPU 0, unmarked.  Every line of a seed parses to that seed, on
    ``cuda``, without ``--gpus`` (so that no process of a seed fans out again).  The marker given
    by hand to ``evaluate`` or ``run-seeds`` itself changes no line (it is removed, then set by
    the rule above)."""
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
    expected = []
    if baselines is not None:
        expected.append((["evaluate", *experiment, *(force if baselines else []), "--baselines-only", "--device",
                          "cuda"], "0"))
    child = "run-seeds" if command == "run-all" else command
    markers = ([] if named else ["--seed-from-fan-out"]) + (["--baselines-from-fan-out"] if marked else [])
    for seed, gpu in seeds:
        expected.append(([child, *experiment, *force, *markers, "--seeds", seed, "--device", "cuda"], gpu))
    if command == "run-all":
        given = ["--seeds", options[options.index("--seeds") + 1]] if named else []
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

    real_baselines, real_write, real_save = evaluate.run_baselines, evaluate.write_json, evaluate.atomic_save_npz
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

    monkeypatch.setattr(evaluate, "run_baselines", spy_baselines)
    monkeypatch.setattr(evaluate, "write_json", spy_write)
    monkeypatch.setattr(evaluate, "atomic_save_npz", spy_save)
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
    again, the other seed's not).  Two seeds on GPUs 0 and 1; one seed (``--seeds 1``) on GPU 3, the
    first of ``--gpus 3,4``.  Without ``--force`` nobody writes the baselines."""
    sess, config = _fan_out_session(tmp_path, tiny_neox)
    paths = sess.paths
    started, calls, writes = [], [], []
    _run_every_process_here(monkeypatch, sess, started, calls, writes)
    out = str(tmp_path / "out")

    def identity(seed):
        return tuple((f.stat().st_ino, f.stat().st_mtime_ns) for f in (paths.eval_json(seed, "A1"),
                                                                       paths.eval_npz(seed, "A1")))

    for gpus, seeds in (("0,1", []), ("3,4", ["--seeds", "1"])):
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
    process, no report, no pilot, nothing written.  The pilot, which takes no arms, says so."""
    from dauerfeuer import pilot, report

    def no_work(*args, **kwargs):
        pytest.fail("work started before --arms was checked")

    for target, name in ((cli, "_session"), (cli, "stage_prepare_data"), (cli.subprocess, "Popen"),
                         (cli, "stage_status"), (report, "run_report"), (pilot, "run_pilot")):
        monkeypatch.setattr(target, name, no_work)
    out = tmp_path / "out"
    commands = [[c] for c in ("prepare-data", "characterize", "bench", "train", "evaluate", "decompose", "paircheck",
                              "compare", "report", "run-seeds", "run-all", "status")]
    commands += [["evaluate", "--baselines-only"], ["evaluate", "--gpus", "0,1"], ["run-all", "--gpus", "1"],
                 ["decompose", "--gpus", "0", "--seeds", "1"]]
    for command in commands:
        with pytest.raises(SystemExit, match=BAD_ARMS[given]):
            cli.main([*command, "--config", str(cfg_file), "--out", str(out), "--arms", given])
    with pytest.raises(SystemExit, match=r"^pilot: --arms do not apply"):
        cli.main(["pilot", "--config", str(cfg_file), "--out", str(out), "--arms", given])
    assert not out.exists()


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
]
# options that only some of these commands take
OWN_SPELLINGS = {
    "train": [["--phases", "", "--force", "--gpus", "0,1"],
              ["--phases=", "--accept-pilot-blockers", "--gpus", "0,1", "--seeds", "1"],
              ["--gpus", "0,1", "--phases", "2", "--accept-calibration", "--force"]],
    "evaluate": [["--baselines-from-fan-out", "--gpus", "0,1"],
                 ["--baselines-from-fan-out", "--force", "--seeds", "0", "--gpus", "0,1"]],
    "run-seeds": [["--baselines-from-fan-out", "--accept-pilot-blockers", "--gpus", "0,1"],
                  ["--accept-calibration", "--revision", "", "--force", "--baselines-from-fan-out", "--gpus", "0,1",
                   "--seeds", "1"]],
    "run-all": [["--accept-pilot-blockers", "--accept-calibration", "--force", "--device", "", "--gpus", "0,1"]],
}
FAN_OUT_CASES = [(command, spelling) for command in ("train", "evaluate", "decompose", "paircheck", "run-seeds",
                                                     "run-all")
                 for spelling in SPELLINGS + OWN_SPELLINGS.get(command, [])]


def _expected_processes(command: str, given) -> list[tuple[dict, str]]:
    """Every process that ``<command>`` with the options ``given`` (as argparse read them, with
    ``--gpus``; seeds 0, 1, 2 in the config) starts, in order: the options its command line must
    parse to, and its GPU -- worked out by hand from the rules of the fan-out.  The baselines
    process (``evaluate``, ``paircheck``, ``run-seeds``, ``run-all``) first, on the first GPU, with
    ``--config``, ``--out`` and a non-empty ``--data-root`` and ``--revision`` of the command, forced
    exactly for a forced ``evaluate``, ``run-seeds`` or ``run-all``.  Then one process per seed of
    ``--seeds`` (all seeds without it), the i-th on GPU i modulo the number of GPUs (every process
    ends at once here): the command's own options, every one with the value argparse read, except
    ``--seeds`` (that seed), ``--device`` (cuda), ``--gpus`` (none), ``--seed-from-fan-out`` (set
    exactly when the command named no ``--seeds``) and ``--baselines-from-fan-out`` (set exactly
    for a forced ``evaluate``, ``run-seeds`` or ``run-all``); for ``run-all`` these are ``run-seeds``
    processes.  Last, for ``run-all``, the comparison on the first GPU, with ``--force`` and
    ``--seeds`` of the command."""
    gpus = given.gpus.split(",")
    seeds = [0, 1, 2] if given.seeds is None else [int(s) for s in given.seeds.split(",")]
    forced = given.force and command in ("evaluate", "run-seeds", "run-all")
    pinned = {"config": given.config, "out": given.out, "data_root": given.data_root or None,
              "revision": given.revision or None, "device": "cuda", "gpus": None, "arms": None,
              "seed_from_fan_out": False}
    processes = []
    if command in ("evaluate", "paircheck", "run-seeds", "run-all"):
        processes.append(({**pinned, "command": "evaluate", "seeds": None, "force": forced, "baselines_only": True,
                           "baselines_from_fan_out": False}, gpus[0]))
    child = "run-seeds" if command == "run-all" else command
    for i, seed in enumerate(seeds):
        options = {**vars(given), "command": child, "seeds": str(seed), "device": "cuda", "gpus": None,
                   "seed_from_fan_out": given.seeds is None}
        if child in ("evaluate", "run-seeds"):
            options["baselines_from_fan_out"] = forced
        processes.append((options, gpus[i % len(gpus)]))
    if command == "run-all":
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
    silence its "nicht geplant" lines."""
    from dauerfeuer import report

    monkeypatch.setenv(DATA_ROOT_ENV, "set by the test, put back at teardown")
    started: list = []
    _record_processes(monkeypatch, started)
    monkeypatch.setattr(cli, "stage_prepare_data", lambda cfg, args: {})
    monkeypatch.setattr(report, "run_report", lambda cfg, out, **kw: {})
    argv = [command, "--config", str(cfg_file), "--out", str(tmp_path / "out"),
            *(str(tmp_path / "pool") if token == POOL else token for token in spelling)]
    given = cli.build_parser().parse_args(argv)
    cli.main(argv)
    assert [(vars(cli.build_parser().parse_args(line)), gpu) for line, gpu in started] == _expected_processes(command,
                                                                                                             given)


@pytest.mark.parametrize("command, empty", [("evaluate", ["--device", ""]), ("run-seeds", ["--revision", ""]),
                                            ("run-all", ["--data-root", ""])])
def test_an_empty_option_value_does_not_change_a_forced_fan_out(command, empty, tmp_path, tiny_neox, monkeypatch):
    """``<command> <option> '' --force --gpus 3 --seeds 1`` on a tiny session, every process run for
    real in this interpreter (review of wave 2c, L-1; an empty value means the option is not given:
    default device, no revision override, default token-pool location).  The process of seed 1, on
    GPU 3, gets ``--force`` and the option with its value (``--device`` and its value are replaced by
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
    cli.main([command, "--config", config, "--out", out, *empty, "--force", "--gpus", "3", "--seeds", "1"])
    kept = [] if empty[0] == "--device" else empty
    child = "run-seeds" if command == "run-all" else command
    assert [line for line, _ in started if "--baselines-only" not in line and line[0] != "compare"] == [
        [child, "--config", config, "--out", out, *kept, "--force", "--baselines-from-fan-out", "--seeds", "1",
         "--device", "cuda"]]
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
    real_write, real_save = evaluate.write_json, evaluate.atomic_save_npz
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

    def no_process(*args, **kwargs):
        pytest.fail("a process was started without --gpus")

    monkeypatch.setattr(evaluate, "run_evaluation", spy_evaluation)
    monkeypatch.setattr(evaluate, "run_baselines", spy_baselines)
    monkeypatch.setattr(evaluate, "write_json", spy_write)
    monkeypatch.setattr(evaluate, "atomic_save_npz", spy_save)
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
    ``run_evaluation(force=False, force_baselines=None)``, nothing recomputed or written."""
    sess, config = _fan_out_session(tmp_path, tiny_neox)
    paths = sess.paths
    evaluations, forces, writes = [], [], []
    _spy_in_this_process(monkeypatch, sess, evaluations, forces, writes)

    def identity(seed):
        return tuple((f.stat().st_ino, f.stat().st_mtime_ns) for f in (paths.eval_json(seed, "A1"),
                                                                       paths.eval_npz(seed, "A1")))

    # options -> the call of run_evaluation, baselines recomputed, evaluations recomputed
    cases = [(["--force"], (True, None), True, True), ([], (False, None), False, False)]
    if command != "run-all":  # run-all does not take the marker
        cases.append((["--force", "--baselines-from-fan-out"], (True, False), False, True))
    for options, call, baselines_recomputed, arms_recomputed in cases:
        before = {seed: identity(seed) for seed in (0, 1)}
        del evaluations[:], forces[:], writes[:]
        cli.main([command, "--config", config, "--out", str(tmp_path / "out"), *options])
        assert evaluations == [call], options
        assert forces[0] is baselines_recomputed and forces.count(True) == int(baselines_recomputed), (options, forces)
        assert writes == (["baselines.npz", "baselines.json"] if baselines_recomputed else []), options
        assert [identity(seed) != before[seed] for seed in (0, 1)] == [arms_recomputed] * 2, options
