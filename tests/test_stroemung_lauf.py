"""The side-by-side CPU phase must reproduce the frozen serial run bit for bit."""

from contextlib import contextmanager
import json
import multiprocessing as mp
import signal

import pytest
import torch

from dauerfeuer import fliessgleichgewicht as run, stroemung_lauf as script
from dauerfeuer.communities_io import Ledger
from dauerfeuer.utils import sha256_file, write_json
from test_fliessgleichgewicht_lauf import _fixture


def _inputs(monkeypatch, data):
    @contextmanager
    def inputs(*args, capture):
        yield data

    monkeypatch.setattr(run, "inputs", inputs)


def _record_check(data):
    """Let every head report a deviation, as the real inputs do."""
    heads = data.heads

    def checked(seed, arm, side):
        for h, z in heads(seed, arm, side):
            value = 1e-6 * (1 + h + 4 * seed + (side == "k"))
            data.checks["max_activation_error"] = max(data.checks.get("max_activation_error", 0.), value)
            yield h, z

    data.heads = checked
    return data


def test_side_by_side_equals_serial_bit_for_bit(tmp_path, tiny_neox, monkeypatch):
    results = {}
    for name in ("serial", "side_by_side"):
        _inputs(monkeypatch, _record_check(_fixture(tiny_neox)))
        if name == "serial":
            run.run(tmp_path / name, phase="cpu")
        else:
            script.main(["--out", str(tmp_path / name), "--phase", "cpu", "--jobs", "3"])
        dest = tmp_path / name / run.DEST
        results[name] = json.loads((dest / "cpu.json").read_text(encoding="utf-8"))
        assert Ledger(dest).get("vorhersagen")[0]["plan"] == run.protocol()
        for timing in ("cpu_seconds", "plan_sha256"):
            results[name].pop(timing)
    assert results["serial"]["checks"]["max_activation_error"] == pytest.approx(1.3e-5)
    assert results["serial"] == results["side_by_side"]
    assert run._cpu.__name__ == "_cpu" and run.analyse_side.__name__ == "analyse_side"  # restored


def test_failure_in_one_call_stops_the_run_and_the_next_one_continues(tmp_path, tiny_neox, monkeypatch, capfd):
    data = _fixture(tiny_neox)
    heads = data.heads

    def broken(seed, arm, side):
        if (seed, arm, side) == (1, "A2", "k"):
            raise ValueError("Activation mismatch")
        return heads(seed, arm, side)

    data.heads = broken
    _inputs(monkeypatch, data)
    with pytest.raises(ValueError, match="Activation mismatch"):
        script.main(["--out", str(tmp_path), "--phase", "cpu", "--jobs", "2"])
    dest = tmp_path / run.DEST
    assert Ledger(dest).get("abbruch")[0]["error"] == "ValueError"
    assert not (dest / "cpu.json").exists()
    assert not mp.active_children()  # the run has waited for them

    # The next run keeps what was finished, computes the rest and cleans up. Other inputs start afresh.
    done = {file.stem for file in dest.glob("zwischenstand_cpu_*/*.pkl")}
    assert "0_A2_q" in done and "1_A2_k" not in done
    data.heads, data.hashes = heads, {"summary.json": "other"}
    with pytest.raises(ZeroDivisionError):
        with script.interim(dest, "cpu", run.protocol(), data.hashes) as folder:
            assert not list(folder.iterdir())
            1 / 0
    data.hashes = {}
    capfd.readouterr()
    script.main(["--out", str(tmp_path / "again"), "--phase", "cpu", "--jobs", "2"])
    assert "Keeping" not in capfd.readouterr().out
    script.main(["--out", str(tmp_path), "--phase", "cpu", "--jobs", "2"])
    log = capfd.readouterr().out
    assert {line.split()[-1] for line in log.splitlines() if "Keeping" in line} == done
    first, second = (json.loads((folder / run.DEST / "cpu.json").read_text()) for folder in (tmp_path, tmp_path / "again"))
    assert first["study"] == second["study"] and first["predictions"] == second["predictions"]
    assert not list(dest.glob("zwischenstand_*"))


def _torch_in_a_call(*args):
    return float(torch.exp(torch.zeros(4_000_000)).sum()), torch.get_num_threads()


def test_torch_in_a_forked_call_does_not_hang(tmp_path, monkeypatch):
    def expired(*args):
        raise TimeoutError("torch hangs after the fork")

    threads, previous = torch.get_num_threads(), signal.signal(signal.SIGALRM, expired)
    signal.alarm(20)
    try:
        torch.set_num_threads(2)
        torch.exp(torch.zeros(4_000_000)).sum()  # starts the threads that do not survive a fork
        data = type("Data", (), {"checks": {}, "hashes": {}})()
        monkeypatch.setattr(run, "analyse_side", _torch_in_a_call)
        monkeypatch.setattr(run, "_cpu", lambda data, w, split, batch: run.analyse_side(data, 0, "A2", "q", w, split))
        assert script.cpu_side_by_side(2, tmp_path)(data, None, None, 1) == (4e6, 1)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
        torch.set_num_threads(threads)


def test_a_finished_cpu_phase_is_kept_until_its_inputs_change(tmp_path, monkeypatch):
    phases = []
    monkeypatch.setattr(run, "run", lambda out, data_root, phase: phases.append(phase))
    dest, entropy = tmp_path / run.DEST, tmp_path / "explorativ" / "entropie" / "summary.json"
    dest.mkdir(parents=True)
    write_json(entropy, dict(seconds=110))

    def phase(*options):
        """The phase the frozen run gets, None if there is nothing left to do."""
        phases.clear()
        script.main(["--out", str(tmp_path), *options])
        return phases[0] if phases else None

    def finish(plan):
        write_json(dest / "cpu.json", dict(plan=plan, hashes={"summary.json": sha256_file(entropy)}))
        Ledger(dest).append("cpu", sha256=sha256_file(dest / "cpu.json"))

    assert phase("--resume") == "all"  # nothing there
    finish(run.protocol())
    assert phase("--resume") == "all"  # stopped before the report
    (dest / "bericht.md").write_text("Bericht", encoding="utf-8")
    assert phase("--resume") == "wirkung" and phase("--resume", "--phase", "cpu") is None
    assert phase() == "all" and phase("--phase", "cpu") == "cpu"  # only on request
    write_json(entropy, dict(seconds=112))  # the entropy run was repeated
    assert phase("--resume") == "all"
    finish(dict(run.protocol(), reps=1))  # another plan
    assert phase("--resume") == "all"
    finish(run.protocol())
    assert phase("--resume") == "wirkung"
    (dest / "cpu.json").write_text("{}", encoding="utf-8")  # changed after the run
    assert phase("--resume") == "all"


def test_default_jobs_respect_cores_and_memory(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "2")
    monkeypatch.setattr(script.os, "sched_getaffinity", lambda pid: set(range(64)))
    monkeypatch.setattr(script, "GROUP", tmp_path)  # no container limits yet
    assert script.default_jobs(12, 1e-6) == 12 and script.default_jobs(60, 1e-6) == 32
    assert script.default_jobs(12, 1e6) == 1
    (tmp_path / "cpu.max").write_text("max 100000\n")
    assert script.cores() == 64
    (tmp_path / "cpu.max").write_text("600000 100000\n")
    assert script.cores() == 6 and script.default_jobs(12, 1e-6) == 3
    (tmp_path / "cpu.max").unlink()
    (tmp_path / "memory.max").write_text(f"{3 * 2**20}\n")
    (tmp_path / "memory.current").write_text(f"{2**20}\n")
    assert script.default_jobs(12, .5 / 1024) == 4  # 2 MiB are free
