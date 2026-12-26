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
