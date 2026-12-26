"""The generated notebooks are current, valid, and only call commands the CLI has."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import re
from pathlib import Path

import nbformat
import pytest

from dauerfeuer import cli
from test_pilot import _calibration_file

ROOT = Path(__file__).resolve().parent.parent


def _builder():
    spec = importlib.util.spec_from_file_location("build_notebooks", ROOT / "scripts" / "build_notebooks.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_notebooks_on_disk_match_the_generator():
    mod = _builder()
    for name, nb in mod.NOTEBOOKS.items():
        assert (ROOT / "notebooks" / name).read_text(encoding="utf-8") == nbformat.writes(nb, version=4) + "\n", name


def test_notebook_cells_compile_and_use_known_commands_and_configs():
    mod = _builder()
    commands = set(cli.build_parser()._subparsers._group_actions[0].choices)
    seen = set()
    for name, nb in mod.NOTEBOOKS.items():
        nbformat.validate(nb)
        for cell in nb.cells:
            if cell.cell_type != "code":
                continue
            # shell lines (IPython "!") are not Python: check them separately
            python = "\n".join(re.sub(r"^(\s*)!.*$", r"\1pass", line) for line in cell.source.splitlines())
            ast.parse(python, filename=name)
            for line in cell.source.splitlines():
                m = re.match(r"\s*!dauerfeuer\s+(\S+)", line)
                if not m:
                    continue
                assert m.group(1) in commands, f"{name}: unknown command {m.group(1)}"
                seen.add(m.group(1))
                assert '--out "$OUT"' in line and '--data-root "$DATA_ROOT"' in line, f"{name}: {line}"
                for cfg in re.findall(r"--config (configs/\S+\.yaml)", line):
                    assert (ROOT / cfg).exists(), f"{name}: {cfg} does not exist"
        first_code = next(c for c in nb.cells if c.cell_type == "code")
        assert 'OUT = ""' in first_code.source, f"{name}: the output folder must not be pre-filled"
    assert {"run-all", "run-seeds", "prepare-data", "characterize", "bench", "pilot", "compare", "report",
            "status"} <= seen


def _commands(nb) -> list[str]:
    """The ``!dauerfeuer`` lines of a notebook, in order, without the common options."""
    lines = []
    for cell in nb.cells:
        if cell.cell_type == "code":
            for line in cell.source.splitlines():
                m = re.match(r"\s*!dauerfeuer\s+(.*)$", line)
                if m:
                    lines.append(m.group(1).replace(' --out "$OUT" --data-root "$DATA_ROOT"', ""))
    return lines


def test_the_notebooks_and_how_they_use_the_pilot():
    """The pilot is one command on the config it chooses for; training cells run after it and
    pass --accept-pilot-blockers only where a blocker was accepted (smoke test: always)."""
    mod = _builder()
    assert list(mod.NOTEBOOKS) == ["00_rauchtest.ipynb", "01_charakterisierung.ipynb", "02_kalibrierung_qwen.ipynb",
                                   "03_pilot_pythia.ipynb", "04_hauptraster_pythia.ipynb", "05_auswertung.ipynb",
                                   "06_checkpoints.ipynb", "07_qwen_arm2.ipynb"]
    nbs = mod.NOTEBOOKS
    assert _commands(nbs["00_rauchtest.ipynb"]) == [
        "prepare-data --config configs/smoke_pythia70m.yaml", "pilot --config configs/smoke_pythia70m.yaml",
        "run-all --config configs/smoke_pythia70m.yaml --accept-pilot-blockers",
        "status --config configs/smoke_pythia70m.yaml"]
    assert _commands(nbs["02_kalibrierung_qwen.ipynb"]) == [
        "prepare-data --config configs/qwen3_calibration.yaml", "bench --config configs/qwen3_calibration.yaml",
        "pilot --config configs/qwen3_calibration.yaml", "run-all --config configs/qwen3_calibration.yaml",
        "report --config configs/qwen3_calibration.yaml"]
    assert _commands(nbs["03_pilot_pythia.ipynb"]) == [
        "prepare-data --config configs/pythia410m_core.yaml", "bench --config configs/pythia410m_core.yaml",
        "pilot --config configs/pythia410m_core.yaml"]
    assert _commands(nbs["04_hauptraster_pythia.ipynb"])[-2:] == [
        'run-seeds --config configs/pythia410m_core.yaml --seeds "$SEEDS" $gpus $ACCEPT',
        "status --config configs/pythia410m_core.yaml"]
    assert _commands(nbs["07_qwen_arm2.ipynb"]) == ["run-all --config configs/qwen3_arm2.yaml $ACCEPT"]
    for name in ("04_hauptraster_pythia.ipynb", "06_checkpoints.ipynb", "07_qwen_arm2.ipynb"):
        sources = [c.source for c in nbs[name].cells if c.cell_type == "code"]
        guard = next(i for i, src in enumerate(sources) if src.startswith("# @title Wahl des Piloten prüfen"))
        first_run = next(i for i, src in enumerate(sources) if "$ACCEPT" in src)
        assert guard < first_run, name
        assert "PILOT_BLOCKER_AKZEPTIERT = False" in sources[0], name
    texts = {name: "\n".join(c.source for c in nb.cells) for name, nb in nbs.items()}
    assert "Abschnitt 10" in texts["03_pilot_pythia.ipynb"] and "Pilot und Kalibrierung" in texts["03_pilot_pythia.ipynb"]
    assert not any("pythia410m_pilot" in text or "Abschnitt 9," in text.replace("Abschnitt 9, „Explorativ“", "")
                   for text in texts.values())


def _cell(nb, title: str) -> str:
    return next(c.source for c in nb.cells if c.cell_type == "code" and c.source.startswith(f"# @title {title}"))


def _run(source: str, namespace: dict, exit_codes: list[int] | None = None) -> list[str]:
    """Execute a notebook cell: each IPython ``!`` line becomes a call that records the command
    (without expansion) and sets ``_exit_code`` to the next of ``exit_codes``.  Returns the
    commands in the order they ran."""
    ran, codes = [], list(exit_codes or [])

    def shell(command: str) -> None:
        ran.append(command)
        namespace["_exit_code"] = codes.pop(0)

    namespace["__shell__"] = shell
    lines = [re.sub(r"^(\s*)!(.*)$", lambda m: f"{m.group(1)}__shell__({m.group(2)!r})", line)
             for line in source.splitlines()]
    exec(compile("\n".join(lines), "<cell>", "exec"), namespace)
    return ran


def test_the_guards_of_the_main_grid_stop_with_their_reason(tmp_path, monkeypatch):
    """Notebook 04 runs the main grid only from a code state with the hash of the preregistration
    (docs/praeregistrierung.sha256, a missing file stops with that reason instead of a
    FileNotFoundError), an unchanged and read preregistration, and after a passed calibration
    (also one with a value outside a factor 3) or a decision on it (then with
    --accept-calibration).  The calibration files are written by the real writer
    (``report.run_report``, tests/test_pilot.py: ``_calibration_file``)."""
    mod = _builder()
    nb = mod.NOTEBOOKS["04_hauptraster_pythia.ipynb"]
    prereg = _cell(nb, "Präregistrierung prüfen")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "praeregistrierung.md").write_text("Text", encoding="utf-8")
    with pytest.raises(SystemExit, match=r"praeregistrierung.sha256 fehlt: Die Präregistrierung ist in diesem "
                                         r"Code-Stand \(REF\) nicht festgeschrieben"):
        _run(prereg, {"PRAEREGISTRIERUNG_GELESEN": True})
    (tmp_path / "docs" / "praeregistrierung.sha256").write_text("0" * 64 + "  docs/praeregistrierung.md\n")
    with pytest.raises(SystemExit, match="weicht vom festgehaltenen Hash ab"):
        _run(prereg, {"PRAEREGISTRIERUNG_GELESEN": True})
    digest = hashlib.sha256(b"Text").hexdigest()
    (tmp_path / "docs" / "praeregistrierung.sha256").write_text(f"{digest}  docs/praeregistrierung.md\n")
    with pytest.raises(SystemExit, match="PRAEREGISTRIERUNG_GELESEN setzen"):
        _run(prereg, {"PRAEREGISTRIERUNG_GELESEN": False})
    _run(prereg, {"PRAEREGISTRIERUNG_GELESEN": True})

    sources = [c.source for c in nb.cells if c.cell_type == "code"]
    guard = next(i for i, src in enumerate(sources) if src.startswith("# @title Kalibrierung prüfen"))
    assert sources.index(_cell(nb, "Wahl des Piloten prüfen")) < guard < min(
        i for i, src in enumerate(sources) if "$ACCEPT" in src)
    assert "KALIBRIERUNG_AKZEPTIERT = False" in sources[0]
    monkeypatch.chdir(ROOT)  # the guard reads configs/pythia410m_core.yaml
    out = tmp_path / "out"
    calibration = out / "runs" / "qwen3_calibration" / "report" / "calibration.json"
    with pytest.raises(SystemExit, match="KALIBRIERUNG_AKZEPTIERT setzen"):
        _run(_cell(nb, "Kalibrierung prüfen"), {"OUT": str(out), "ACCEPT": "", "KALIBRIERUNG_AKZEPTIERT": False})
    ns = {"OUT": str(out), "ACCEPT": "--accept-pilot-blockers", "KALIBRIERUNG_AKZEPTIERT": True}
    _run(_cell(nb, "Kalibrierung prüfen"), ns)
    assert ns["ACCEPT"] == "--accept-pilot-blockers --accept-calibration"
    for state in ("pending", "failed"):
        assert _calibration_file(out, state, name="qwen3_calibration") == calibration
        with pytest.raises(SystemExit, match="KALIBRIERUNG_AKZEPTIERT setzen"):
            _run(_cell(nb, "Kalibrierung prüfen"), {"OUT": str(out), "ACCEPT": "", "KALIBRIERUNG_AKZEPTIERT": False})
    for state in ("passed", "outside"):
        assert _calibration_file(out, state, name="qwen3_calibration") == calibration
        assert json.loads(calibration.read_text())["passed"] is True
        ns = {"OUT": str(out), "ACCEPT": "", "KALIBRIERUNG_AKZEPTIERT": False}
        _run(_cell(nb, "Kalibrierung prüfen"), ns)
        assert ns["ACCEPT"] == ""


def test_a_failed_checkpoint_stops_notebook_06():
    """IPython's ``!`` does not raise on a non-zero exit status: the checkpoint loop checks
    ``_exit_code`` after each revision, so a failure stops the cell and the later revisions do
    not run."""
    cell = _cell(_builder().NOTEBOOKS["06_checkpoints.ipynb"], "Checkpoints rechnen")
    ns = {"REVISIONS": "step4000, step16000,step64000"}
    assert len(_run(cell, ns, [0, 0, 0])) == 3
    with pytest.raises(SystemExit, match="Checkpoint step16000: dauerfeuer ist mit Code 1 abgebrochen"):
        _run(cell, ns, [0, 1, 0])
    assert ns["rev"] == "step16000"


def test_notebook_02_builds_the_report_also_after_a_failed_calibration():
    """A calibration whose pilot holds nowhere stops ``run-all`` before its report step; the next
    cell builds the report (which records the failure) before the report is shown."""
    nb = _builder().NOTEBOOKS["02_kalibrierung_qwen.ipynb"]
    sources = [c.source for c in nb.cells if c.cell_type == "code"]
    run_all = next(i for i, src in enumerate(sources) if "!dauerfeuer run-all" in src)
    report = next(i for i, src in enumerate(sources) if "!dauerfeuer report --config configs/qwen3_calibration.yaml"
                  in src)
    show = sources.index(_cell(nb, "Bericht anzeigen"))
    assert run_all + 1 == report < show
    assert "_exit_code" not in sources[run_all]  # a failed run-all does not stop the notebook before the report


def test_colab_links_point_at_the_notebooks():
    mod = _builder()
    for name in mod.NOTEBOOKS:
        url = mod.colab_url(name)
        assert url.startswith("https://colab.research.google.com/github/Erikiss/dauegoodfire/blob/")
        assert url.endswith(f"/notebooks/{name}")
