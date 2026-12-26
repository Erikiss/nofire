"""Command line plumbing (no model, no network)."""

from __future__ import annotations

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
    args = _args(cfg_file, tmp_path, "--seeds", "2,0")
    cfg = cli.resolve_config(args)
    assert cli._seeds(cfg, args) == [2, 0]
    args = _args(cfg_file, tmp_path, "--seeds", "7")
    with pytest.raises(SystemExit):
        cli._seeds(cli.resolve_config(args), args)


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
    own.write_text(YAML.replace("seeds: [0, 1, 2]", "seeds: [0, 1, 2]\ndesign: {cap: A1}") + "pilot: {seed: 100, steps: 5}\n")
    for option in (["--seeds", "0"], ["--arms", "A1"], ["--gpus", "0,1"]):
        with pytest.raises(SystemExit, match=rf"pilot: {option[0]} do not apply"):
            cli.main(["pilot", "--config", str(own), "--out", str(out), *option])
    assert not out.exists()


def test_the_main_grid_stops_before_any_work_until_its_calibration_passed(cfg_file, tmp_path, monkeypatch):
    """A config with ``design.calibration`` (the main grid) stops before any work -- before the
    token pool is built, nothing written -- while the calibration's ``report/calibration.json``
    is missing (or pending, or failed: tests/test_pilot.py); ``--accept-calibration`` lets it go
    ahead and reaches every process of a fan-out over GPUs."""
    main_cfg = tmp_path / "main.yaml"
    main_cfg.write_text(YAML + "design: {cap: A1, budget: A2, calibration: clitest_cal}\n")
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
    cli.main(["run-seeds", "--config", str(main_cfg), "--out", str(out), "--gpus", "0,1", "--accept-calibration"])
    assert len(started) == 3 and all("--accept-calibration" in cmd for cmd in started)
