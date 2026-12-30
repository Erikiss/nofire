"""The generated notebooks are current, valid, and only call commands the CLI has."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import types
from pathlib import Path

import nbformat
import pytest

from dauerfeuer import cli, launch
from dauerfeuer.paths import DATA_ROOT_ENV, RunPaths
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
    launch_commands = set(launch.build_parser()._subparsers._group_actions[0].choices)
    seen, seen_launch = set(), set()
    for name, nb in mod.NOTEBOOKS.items():
        nbformat.validate(nb)
        for cell in nb.cells:
            if cell.cell_type != "code":
                continue
            # shell lines (IPython "!") are not Python: check them separately
            python = "\n".join(re.sub(r"^(\s*)!.*$", r"\1pass", line) for line in cell.source.splitlines())
            ast.parse(python, filename=name)
            for line in cell.source.splitlines():
                if not re.match(r"\s*!", line):
                    continue
                m = re.match(r"\s*!dauerfeuer\s+(\S+)", line)
                m_launch = re.match(r'\s*!"\{sys\.executable\}" -m dauerfeuer\.launch\s+(\S+)', line)
                assert m or m_launch, f"{name}: a shell line that is no dauerfeuer command: {line}"
                if m:
                    assert m.group(1) in commands, f"{name}: unknown command {m.group(1)}"
                    seen.add(m.group(1))
                else:
                    assert m_launch.group(1) in launch_commands, f"{name}: unknown launcher command {m_launch.group(1)}"
                    seen_launch.add(m_launch.group(1))
                assert '--out "$OUT"' in line and '--data-root "$DATA_ROOT"' in line, f"{name}: {line}"
                for cfg in re.findall(r"--config (configs/\S+\.yaml)", line):
                    assert (ROOT / cfg).exists(), f"{name}: {cfg} does not exist"
        first_code = next(c for c in nb.cells if c.cell_type == "code")
        assert 'OUT = ""' in first_code.source, f"{name}: the output folder must not be pre-filled"
        assert 'DATA_ROOT = ""' in first_code.source, f"{name}: the data root has a default per platform (SETUP)"
        assert nb.cells[2].source == mod.NOTEBOOKS["00_rauchtest.ipynb"].cells[2].source, f"{name}: one SETUP"
        assert nb.cells[2].source.startswith("# @title Repo holen und installieren"), name
    assert {"run-all", "run-seeds", "prepare-data", "characterize", "bench", "pilot", "compare", "report",
            "status"} <= seen
    assert seen_launch == {"upstream", "main-grid", "archive"}


def _commands(nb, prefix: str = "!dauerfeuer") -> list[str]:
    """The lines of a notebook that start with ``prefix`` (``!dauerfeuer``, or the launcher's
    ``!"{sys.executable}" -m dauerfeuer.launch``), in order, without the prefix and the common
    options."""
    lines = []
    for cell in nb.cells:
        if cell.cell_type == "code":
            for line in cell.source.splitlines():
                m = re.match(r"\s*" + re.escape(prefix) + r"\s+(.*)$", line)
                if m:
                    lines.append(m.group(1).replace(' --out "$OUT" --data-root "$DATA_ROOT"', ""))
    return lines


LAUNCH = '!"{sys.executable}" -m dauerfeuer.launch'


def test_the_notebooks_and_how_they_use_the_pilot():
    """The pilot is one command on the config it chooses for; training cells run after it and
    pass --accept-pilot-blockers only where a blocker was accepted (smoke test: always)."""
    mod = _builder()
    assert list(mod.NOTEBOOKS) == ["00_rauchtest.ipynb", "01_charakterisierung.ipynb", "02_kalibrierung_qwen.ipynb",
                                   "03_pilot_pythia.ipynb", "04_hauptraster_pythia.ipynb", "05_auswertung.ipynb",
                                   "06_checkpoints.ipynb", "07_qwen_arm2.ipynb", "08_eine_maschine.ipynb",
                                   "09_stroemung.ipynb"]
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
    for name in ("04_hauptraster_pythia.ipynb", "06_checkpoints.ipynb", "07_qwen_arm2.ipynb", "08_eine_maschine.ipynb"):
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


@pytest.mark.parametrize("backup", ("", "/drive/dauerfeuer.tar.gz"))
def test_notebook_09_runs_the_script_and_brings_the_result_to_out(tmp_path, monkeypatch, capsys, backup):
    """With a backup the run works on the local disk and only its result goes to OUT. A failed run
    stops the cell and copies nothing."""
    fake = tmp_path / "bin" / "bash"
    fake.parent.mkdir()
    fake.write_text('#!/bin/sh\necho "$1 | $OUT | $DATA | $SICHERUNG | $PY | $RESULT"\n'
                    'mkdir -p "$OUT/explorativ/fliessgleichgewicht"\n'
                    'echo neu > "$OUT/explorativ/fliessgleichgewicht/bericht.md"\nexit "$CODE"\n')
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake.parent}{os.pathsep}{os.environ['PATH']}")
    out, data = tmp_path / "out", tmp_path / "data"
    source = _cell(_builder().NOTEBOOKS["09_stroemung.ipynb"], "Rechnen")
    report = out / "explorativ" / "fliessgleichgewicht" / "bericht.md"
    names = dict(OUT=str(out), DATA_ROOT=str(data), SICHERUNG=backup)

    monkeypatch.setenv("CODE", "1")
    with pytest.raises(SystemExit, match="Code 1, Grund oben"):
        exec(source, dict(names))
    assert report.exists() is not bool(backup)

    monkeypatch.setenv("CODE", "0")
    exec(source, dict(names))
    grid = data / "raster" if backup else out
    line = f"scripts/fliessgleichgewicht_gpu.sh | {grid} | {data} | {backup} | {sys.executable} | {out}/stroemung_ergebnis.tar.gz"
    assert capsys.readouterr().out.splitlines() == [line, line]
    assert report.read_text() == "neu\n"


def test_colab_links_point_at_the_notebooks():
    mod = _builder()
    for name in mod.NOTEBOOKS:
        url = mod.colab_url(name)
        assert url.startswith("https://colab.research.google.com/github/Erikiss/nofire/blob/")
        assert url.endswith(f"/notebooks/{name}")


def test_the_texts_on_notebook_08_name_the_cells_and_keep_the_token_and_the_clone_clean():
    """The README section on machines without Colab and the introduction of notebook 08 name the
    cell that clones by its title, say to open a copy outside the clone (a notebook saved inside
    it makes every result file '+dirty'), and the README never types the token on a command line
    (it would end up in the shell history); the cut goes in as a commit with a Nachtrag, and the
    exploratory runs only run with EXPLORATIV."""
    mod = _builder()
    title = "Repo holen und installieren"
    assert mod.SETUP.startswith(f"# @title {title}\n")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    section = readme[readme.index("## Ohne Colab: eine Maschine mit mehreren GPUs"):readme.index("## Ohne Notebook")]
    intro = mod.NOTEBOOKS["08_eine_maschine.ipynb"].cells[0].source
    for text in (section, intro):
        assert f"Zelle „{title}“" in text and "erste Zelle" not in text
        assert "außerhalb des Klons" in text and "nie die Datei im Klon" in text and "„+dirty“" in text
    assert "read -rs GITHUB_TOKEN && export GITHUB_TOKEN" in section
    assert not re.search(r"GITHUB_TOKEN=\S", readme)
    assert "(als Commit, über `REF` geholt, mit Vermerk im Nachtrag)" in intro
    assert ("Mit `EXPLORATIV` laufen auch die Checkpoints (Notebook 06) und Arm 2 an Qwen3 (Notebook 07), auf freien "
            "GPUs neben dem Hauptraster, sind keine frei, nach ihm.") in intro


def test_notebook_08_runs_the_launcher_after_the_guards_of_notebook_04(tmp_path, monkeypatch, capsys):
    """Notebook 08: SETUP, the Vorstufen, what they gave, the guards of notebook 04 (computing
    ACCEPT), the main grid with $ACCEPT and --explorative if EXPLORATIV, the report, the archive.
    Exit code 2 of the launcher (not started) stops the cell; a failed command of the Vorstufen
    does not (the guards decide), one of the main grid or the archive does."""
    mod = _builder()
    nb, nb04 = mod.NOTEBOOKS["08_eine_maschine.ipynb"], mod.NOTEBOOKS["04_hauptraster_pythia.ipynb"]
    assert nb.cells[0].source.startswith("# Alles auf einer Maschine mit mehreren GPUs\n")
    assert _commands(nb, LAUNCH) == ["upstream $gpus", "main-grid $gpus $ACCEPT $explorativ", "archive"]
    assert _commands(nb) == []
    sources = [c.source for c in nb.cells if c.cell_type == "code"]
    titles = [src.splitlines()[0] for src in sources]
    assert titles == ["# @title Einstellungen { display-mode: \"form\" }", "# @title Repo holen und installieren",
                      "# @title Vorstufen", "# @title Ergebnis der Vorstufen anzeigen",
                      "# @title Präregistrierung prüfen", "# @title Wahl des Piloten prüfen",
                      "# @title Kalibrierung prüfen", "# @title Hauptraster", "# @title Bericht anzeigen",
                      "# @title Sichern"]
    for param in ('OUT = ""', "MOUNT_DRIVE = True", 'REF = "', 'DATA_ROOT = ""', 'GPUS = ""',
                  "PRAEREGISTRIERUNG_GELESEN = False", "PILOT_BLOCKER_AKZEPTIERT = False",
                  "KALIBRIERUNG_AKZEPTIERT = False", "EXPLORATIV = False"):
        assert param in sources[0], param
    # the guards are those of notebook 04
    assert _cell(nb, "Präregistrierung prüfen") == _cell(nb04, "Präregistrierung prüfen")
    assert _cell(nb, "Wahl des Piloten prüfen").replace("die Zelle Vorstufen", "Notebook 03 (Pilot)") == \
        _cell(nb04, "Wahl des Piloten prüfen")
    assert _cell(nb, "Kalibrierung prüfen").replace("Zelle Vorstufen", "Notebook 02") == \
        _cell(nb04, "Kalibrierung prüfen")
    assert _cell(nb, "Bericht anzeigen") == mod.SHOW_REPORT % {"experiment": "pythia410m_core"}

    upstream = _cell(nb, "Vorstufen")
    ns = {"GPUS": "", "OUT": "/out"}
    assert _run(upstream, ns, [0]) == [f'{LAUNCH[1:]} upstream --out "$OUT" --data-root "$DATA_ROOT" $gpus']
    assert ns["gpus"] == ""
    ns = {"GPUS": "0,1,2", "OUT": "/out"}
    _run(upstream, ns, [1])
    assert ns["gpus"] == "--gpus 0,1,2"
    assert "Mindestens ein Befehl der Vorstufen ist fehlgeschlagen (Code 1; siehe oben und /out/launch/)" in \
        capsys.readouterr().out
    with pytest.raises(SystemExit, match="hat die Vorstufen nicht gestartet"):
        _run(upstream, {"GPUS": "", "OUT": "/out"}, [2])

    grid = _cell(nb, "Hauptraster")
    ns = {"GPUS": "", "OUT": "/out", "ACCEPT": "--accept-calibration", "EXPLORATIV": True}
    _run(grid, ns, [0])
    assert ns["explorativ"] == "--explorative" and ns["gpus"] == ""
    ns["EXPLORATIV"] = False
    _run(grid, ns, [0])
    assert ns["explorativ"] == ""
    with pytest.raises(SystemExit, match="hat das Hauptraster nicht gestartet"):
        _run(grid, ns, [2])
    with pytest.raises(SystemExit, match=r"Mindestens ein Befehl ist fehlgeschlagen \(Code 1"):
        _run(grid, ns, [1])
    archive = _cell(nb, "Sichern")
    _run(archive, {"OUT": "/out"}, [0])
    with pytest.raises(SystemExit, match="Die Sicherung ist fehlgeschlagen"):
        _run(archive, {"OUT": "/out"}, [1])

    monkeypatch.chdir(ROOT)  # the cell reads configs/pythia410m_core.yaml
    out = tmp_path / "out"
    _run(_cell(nb, "Ergebnis der Vorstufen anzeigen"), {"OUT": str(out)})
    text = capsys.readouterr().out
    assert "Keine Wahl des Piloten in " in text and "Kalibrierung: Die Kalibrierung (qwen3_calibration) fehlt" in text
    _calibration_file(out, "passed", name="qwen3_calibration")
    _run(_cell(nb, "Ergebnis der Vorstufen anzeigen"), {"OUT": str(out)})
    assert "Kalibrierung: bestanden" in capsys.readouterr().out


# --------------------------------------------------------------------------- SETUP outside and on Colab
REPO_URL = "https://github.com/Erikiss/nofire.git"
SECRET, ENV_TOKEN, PROMPTED = "ghp_FAKEsecret0123456789", "ghp_FAKEenv000", "ghp_FAKEprompt42"  # made up
# AUTHORIZATION: basic base64("x-access-token:<token>"), the header of actions/checkout
HEADERS = {SECRET: "AUTHORIZATION: basic eC1hY2Nlc3MtdG9rZW46Z2hwX0ZBS0VzZWNyZXQwMTIzNDU2Nzg5",
           ENV_TOKEN: "AUTHORIZATION: basic eC1hY2Nlc3MtdG9rZW46Z2hwX0ZBS0VlbnYwMDA=",
           PROMPTED: "AUTHORIZATION: basic eC1hY2Nlc3MtdG9rZW46Z2hwX0ZBS0Vwcm9tcHQ0Mg=="}
NO_GPU = json.dumps({"torch": "2.4.0", "cuda": "12.1", "gpus": []})


def _headers(env: dict) -> list[str]:
    """The values of http.https://github.com/.extraheader that the GIT_CONFIG_* variables of
    ``env`` give git (``GIT_CONFIG_COUNT`` entries)."""
    count = int(env.get("GIT_CONFIG_COUNT") or 0)
    return [env[f"GIT_CONFIG_VALUE_{i}"] for i in range(count)
            if env.get(f"GIT_CONFIG_KEY_{i}") == "http.https://github.com/.extraheader"]


class Shell:
    """``subprocess.run`` for the SETUP cell: records each call (arguments, environment) and
    answers as a machine where git needs the header of one of ``tokens`` (none: a public
    repository), git has ``git_version``, an existing clone has the remote ``origin``, the
    checkout ends with ``checkout`` (exit code, stderr), ``git status --porcelain`` prints
    ``status``, nvidia-smi lists ``smi`` (None: not installed) and the GPU check of PyTorch prints
    ``check`` (or what ``check(env)`` returns for the environment it runs in)."""

    def __init__(self, tokens=(SECRET,), git_version="2.43.0", origin=REPO_URL, smi=None, check=(0, NO_GPU, ""),
                 checkout=(0, ""), status=""):
        self.tokens, self.git_version, self.origin, self.smi, self.check = tokens, git_version, origin, smi, check
        self.checkout, self.status = checkout, status
        self.calls: list[tuple[list[str], dict]] = []

    def authorized(self, env: dict) -> bool:
        return not self.tokens or bool(set(_headers(env)) & {HEADERS.get(t) for t in self.tokens})

    def answer(self, args: list[str], env: dict) -> tuple[int, str, str]:
        if args[0] == "git":
            if args[1:] == ["--version"]:
                return 0, f"git version {self.git_version}\n", ""
            if "clone" in args or "fetch" in args:
                if not self.authorized(env):
                    return 128, "", "fatal: could not read Username for 'https://github.com': terminal prompts disabled"
                if "clone" in args and args[-1].startswith(str(Path.home())):
                    Path(args[-1], ".git").mkdir(parents=True)  # not os.makedirs, which _setup records
                return 0, "", ""
            if args[3:5] == ["remote", "get-url"]:
                return 0, self.origin + "\n", ""
            if args[3:5] == ["remote", "set-url"]:
                return 0, "", ""
            if args[3:4] == ["checkout"]:
                return self.checkout[0], "", self.checkout[1]
            if args[3:5] == ["status", "--porcelain"]:
                return 0, self.status, ""
            if args[1:] == ["rev-parse", "HEAD"]:
                return 0, "0123abcd\n", ""
        if args[:3] == [sys.executable, "-m", "pip"]:
            return 0, "", ""
        if args[0] == "nvidia-smi":
            if self.smi is None:
                raise FileNotFoundError("nvidia-smi")
            return 0, "".join(f"{name}\n" for name in self.smi), ""
        if args[:2] == [sys.executable, "-c"]:
            return self.check(env) if callable(self.check) else self.check
        raise AssertionError(f"unexpected command {args}")

    def __call__(self, args, env=None, capture_output=False, text=False, check=False):
        args, env = list(args), dict(env or {})
        self.calls.append((args, env))
        code, out, err = self.answer(args, env)
        if check and code != 0:
            raise subprocess.CalledProcessError(code, args, out, err)
        return subprocess.CompletedProcess(args, code, out, err)

    def git(self) -> list[list[str]]:
        return [args for args, _ in self.calls if args[0] == "git"]


def _setup(tmp_path, monkeypatch, shell: Shell, *, colab: bool, secret=None, env_token=None, prompt=PROMPTED,
           params=None, environ=None):
    """Run the SETUP cell with ``shell`` as subprocess.run in a home of its own (HOME), on Colab
    (a fake google.colab with ``secret`` as Colab secret GITHUB_TOKEN; None: no secret) or not;
    ``env_token`` as environment variable GITHUB_TOKEN, ``prompt`` what getpass returns.  Returns
    the namespace of the cell and what was recorded (``data_root_env``: the DAUERFEUER_DATA_ROOT
    the cell left in the environment, which is restored afterwards)."""
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.setenv(DATA_ROOT_ENV, "")  # recorded, so that undo() also removes what the cell sets
    for var in ("GITHUB_TOKEN", "DAUERFEUER_REPO_DIR", "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", DATA_ROOT_ENV,
                *(k for k in os.environ if k.startswith("GIT_CONFIG_"))):
        monkeypatch.delenv(var, raising=False)
    if env_token is not None:
        monkeypatch.setenv("GITHUB_TOKEN", env_token)
    for var, value in (environ or {}).items():
        monkeypatch.setenv(var, value)
    seen = {"mount": [], "secret": 0, "prompt": 0, "chdir": [], "makedirs": []}
    if colab:
        def get(name):
            seen["secret"] += 1
            assert name == "GITHUB_TOKEN"
            if secret is None:
                raise RuntimeError("SecretNotFoundError")
            return secret
        colab_mod = types.ModuleType("google.colab")
        colab_mod.drive = types.SimpleNamespace(mount=lambda path: seen["mount"].append(path))
        colab_mod.userdata = types.SimpleNamespace(get=get)
        google = types.ModuleType("google")
        google.colab = colab_mod
        monkeypatch.setitem(sys.modules, "google", google)
        monkeypatch.setitem(sys.modules, "google.colab", colab_mod)
    else:
        monkeypatch.setitem(sys.modules, "google.colab", None)

    def getpass(text=""):
        seen["prompt"] += 1
        return prompt

    def makedirs(path, exist_ok=False):
        seen["makedirs"].append(str(path))
        if str(path).startswith(str(tmp_path)):
            Path(path).mkdir(parents=True, exist_ok=exist_ok)

    monkeypatch.setattr("getpass.getpass", getpass)
    monkeypatch.setattr(subprocess, "run", shell)
    monkeypatch.setattr(os, "makedirs", makedirs)
    monkeypatch.setattr(os, "chdir", lambda path: seen["chdir"].append(path))
    ns = {"OUT": str(tmp_path / "out"), "MOUNT_DRIVE": True, "REF": "claude/cool-thompson-krzd5p", "DATA_ROOT": ""}
    ns.update(params or {})
    try:
        exec(compile(_setup_source(), "<SETUP>", "exec"), ns)
        seen["PATH"] = os.environ["PATH"]
    finally:
        seen["data_root_env"] = os.environ.get(DATA_ROOT_ENV)
        monkeypatch.undo()
    return ns, seen


def _setup_source() -> str:
    return _builder().NOTEBOOKS["08_eine_maschine.ipynb"].cells[2].source


def _assert_token_kept(token: str, shell: Shell, text: str, tmp_path: Path) -> None:
    """The token is in no argument, no output and no file, and reaches git only as the header in
    the GIT_CONFIG_* environment of the retried clone or fetch; no command sees GITHUB_TOKEN, every
    git call has GIT_TERMINAL_PROMPT=0."""
    for args, env in shell.calls:
        assert token not in " ".join(args) and "GITHUB_TOKEN" not in env, args
        assert all(token not in value for value in env.values()), args
        if args[0] == "git":
            assert env["GIT_TERMINAL_PROMPT"] == "0", args
        if HEADERS.get(token) in env.values():
            last = int(env["GIT_CONFIG_COUNT"]) - 1
            assert "clone" in args or "fetch" in args, args
            assert env[f"GIT_CONFIG_KEY_{last}"] == "http.https://github.com/.extraheader"
            assert env[f"GIT_CONFIG_VALUE_{last}"] == HEADERS[token]
    assert token not in text
    for path in tmp_path.rglob("*"):
        if path.is_file():
            assert token not in path.read_text(errors="replace"), path


def test_setup_outside_colab_clones_with_the_prompted_token(tmp_path, monkeypatch, capsys):
    shell = Shell(tokens=(PROMPTED,))
    ns, seen = _setup(tmp_path, monkeypatch, shell, colab=False)
    home = tmp_path / "home"
    assert ns["REPO_DIR"] == str(home / "nofire") and ns["DATA_ROOT"] == str(home / "dauerfeuer_data")
    assert ns["OUT"] == str(tmp_path / "out") and not ns["ON_COLAB"] and seen["mount"] == []
    assert seen["prompt"] == 1 and seen["secret"] == 0  # one prompt for clone and fetch
    fetch = ["git", "-C", str(home / "nofire"), "fetch", "--quiet", "origin", "claude/cool-thompson-krzd5p"]
    assert shell.git() == [
        ["git", "clone", "--quiet", REPO_URL, str(home / "nofire")], ["git", "--version"],
        ["git", "clone", "--quiet", REPO_URL, str(home / "nofire")], fetch, ["git", "--version"], fetch,
        ["git", "-C", str(home / "nofire"), "checkout", "--quiet", "FETCH_HEAD"],
        ["git", "-C", str(home / "nofire"), "status", "--porcelain"], ["git", "rev-parse", "HEAD"]]
    retried = [env for args, env in shell.calls if _headers(env)]
    assert len(retried) == 2 and all(_headers(env) == [HEADERS[PROMPTED]] and env["GIT_CONFIG_COUNT"] == "1"
                                     and env["GIT_CONFIG_KEY_0"] == "http.https://github.com/.extraheader"
                                     for env in retried)
    assert seen["chdir"] == [str(home / "nofire")] and ns["_token"] == []
    text = capsys.readouterr().out
    assert "Code-Stand: 0123abcd" in text and "PyTorch 2.4.0, CUDA 12.1" in text
    assert "GPU: keine sichtbar (die Befehle laufen auf der CPU)" in text and "Achtung" not in text
    _assert_token_kept(PROMPTED, shell, text, tmp_path)
    assert seen["makedirs"] == [str(tmp_path / "out"), str(home / "dauerfeuer_data")]
    assert seen["data_root_env"] == str(home / "dauerfeuer_data")
    # the command dauerfeuer of this interpreter, whose directory the PATH of the runtime lacked
    assert seen["PATH"] == os.pathsep.join([os.path.dirname(sys.executable), "/usr/bin", "/bin"])


def test_setup_token_order_colab_secret_then_environment_then_prompt(tmp_path, monkeypatch, capsys):
    # on Colab the secret comes first, even with GITHUB_TOKEN in the environment
    shell = Shell(tokens=(SECRET,))
    ns, seen = _setup(tmp_path, monkeypatch, shell, colab=True, secret=SECRET, env_token=ENV_TOKEN)
    assert (seen["secret"], seen["prompt"]) == (1, 0) and seen["mount"] == ["/content/drive"]
    assert ns["REPO_DIR"] == "/content/nofire" and ns["DATA_ROOT"] == "/content/dauerfeuer_data"
    assert "/content/dauerfeuer_data" in seen["makedirs"]
    _assert_token_kept(SECRET, shell, capsys.readouterr().out, tmp_path)
    # without a secret: the environment variable, never the prompt
    shell = Shell(tokens=(ENV_TOKEN,))
    ns, seen = _setup(tmp_path / "b", monkeypatch, shell, colab=True, secret=None, env_token=ENV_TOKEN,
                      params={"MOUNT_DRIVE": False})
    assert (seen["secret"], seen["prompt"]) == (1, 0) and seen["mount"] == []
    _assert_token_kept(ENV_TOKEN, shell, capsys.readouterr().out, tmp_path)
    # outside Colab the environment variable comes first
    shell = Shell(tokens=(ENV_TOKEN,))
    ns, seen = _setup(tmp_path / "c", monkeypatch, shell, colab=False, env_token=ENV_TOKEN)
    assert (seen["secret"], seen["prompt"]) == (0, 0)
    _assert_token_kept(ENV_TOKEN, shell, capsys.readouterr().out, tmp_path)
    # on Colab without a secret and without the variable: the prompt
    shell = Shell(tokens=(PROMPTED,))
    ns, seen = _setup(tmp_path / "e", monkeypatch, shell, colab=True, secret=None)
    assert (seen["secret"], seen["prompt"]) == (1, 1)
    _assert_token_kept(PROMPTED, shell, capsys.readouterr().out, tmp_path)
    # a public repository: no token is asked for
    shell = Shell(tokens=())
    ns, seen = _setup(tmp_path / "d", monkeypatch, shell, colab=True, secret=SECRET)
    assert (seen["secret"], seen["prompt"]) == (0, 0)
    assert not any(_headers(env) for _, env in shell.calls)


def test_setup_stops_without_a_working_token_and_names_both_ways(tmp_path, monkeypatch, capsys):
    for prompt, tokens in (("", (SECRET,)), (PROMPTED, (SECRET,))):  # none given; a wrong one
        shell = Shell(tokens=tokens)
        with pytest.raises(SystemExit) as stop:
            _setup(tmp_path, monkeypatch, shell, colab=False, prompt=prompt)
        message = str(stop.value)
        assert message.startswith(f"Klonen von {REPO_URL} fehlgeschlagen: fatal: could not read Username")
        assert "auf Colab als Secret GITHUB_TOKEN" in message and "Umgebungsvariable GITHUB_TOKEN" in message
        assert "bei der Abfrage eingeben" in message and PROMPTED not in message
        assert [args[1] for args in shell.git()] == (["clone"] if prompt == "" else ["clone", "--version", "clone"])
    shell = Shell(tokens=(PROMPTED,), git_version="2.25.1")  # GIT_CONFIG_COUNT needs git 2.31
    with pytest.raises(SystemExit, match="git 2.25 kann das Token nicht ohne Adresse oder Datei übergeben"):
        _setup(tmp_path / "b", monkeypatch, shell, colab=False)
    assert not any(_headers(env) for _, env in shell.calls)
    _assert_token_kept(PROMPTED, shell, capsys.readouterr().out, tmp_path)


def test_setup_repo_dir_data_root_and_a_clone_with_credentials_in_its_url(tmp_path, monkeypatch, capsys):
    clone = tmp_path / "klon"
    (clone / ".git").mkdir(parents=True)
    shell = Shell(tokens=(), origin="https://x-access-token:ghp_FAKEold999@github.com/Erikiss/nofire.git")
    home = tmp_path / "home"
    ns, seen = _setup(tmp_path, monkeypatch, shell, colab=False, environ={"DAUERFEUER_REPO_DIR": str(clone)},
                      params={"OUT": str(home / "ergebnisse"), "DATA_ROOT": str(home / "pools")})
    assert ns["REPO_DIR"] == str(clone) and ns["OUT"] == str(home / "ergebnisse")
    assert ns["DATA_ROOT"] == str(home / "pools") and seen["data_root_env"] == str(home / "pools")
    assert ["git", "-C", str(clone), "remote", "set-url", "origin", REPO_URL] in shell.git()
    assert not any(args[1] == "clone" for args in shell.git())
    text = capsys.readouterr().out
    assert f"Die Adresse von origin enthielt Zugangsdaten; sie ist jetzt {REPO_URL}" in text
    assert "ghp_FAKEold999" not in text
    for origin in (REPO_URL, "git@github.com:Erikiss/nofire.git"):  # nothing to reset
        shell = Shell(tokens=(), origin=origin)
        _setup(tmp_path, monkeypatch, shell, colab=False, environ={"DAUERFEUER_REPO_DIR": str(clone)})
        assert not any(args[3:5] == ["remote", "set-url"] for args in shell.git())
    with pytest.raises(SystemExit, match="DAUERFEUER_REPO_DIR='klon' ist kein absoluter Pfad"):
        _setup(tmp_path, monkeypatch, Shell(tokens=()), colab=False, environ={"DAUERFEUER_REPO_DIR": "klon"})
    with pytest.raises(SystemExit, match="Bitte oben OUT setzen"):
        _setup(tmp_path, monkeypatch, Shell(tokens=()), colab=False, params={"OUT": ""})


def test_out_and_data_root_keep_their_meaning_when_the_settings_run_again(tmp_path, monkeypatch, capsys):
    """The settings, SETUP, then the settings alone once more in the directory SETUP left (every
    guard asks for that): the guards see the same OUT, and dauerfeuer and the launcher with
    --data-root "$DATA_ROOT" the same token pools.  A relative path or ~ is refused before any
    work, since it would mean another directory after SETUP's chdir."""
    params = _builder().NOTEBOOKS["08_eine_maschine.ipynb"].cells[1].source
    out = tmp_path / "ergebnisse"
    form = params.replace('OUT = ""', f"OUT = {str(out)!r}")  # what the form writes into the cell
    assert form != params
    settings: dict = {}
    exec(form, settings)
    ns, seen = _setup(tmp_path, monkeypatch, Shell(tokens=()), colab=False,
                      params={k: settings[k] for k in ("OUT", "MOUNT_DRIVE", "REF", "DATA_ROOT")})
    pools = tmp_path / "home" / "dauerfeuer_data"
    assert (ns["OUT"], ns["DATA_ROOT"], seen["data_root_env"]) == (str(out), str(pools), str(pools))
    capsys.readouterr()

    monkeypatch.setenv(DATA_ROOT_ENV, seen["data_root_env"])  # the kernel keeps the environment SETUP left
    monkeypatch.chdir(ROOT)  # and the working directory in the clone
    exec(form, ns)  # the settings again
    assert ns["OUT"] == str(out) and ns["DATA_ROOT"] == ""
    args = cli.build_parser().parse_args(["status", "--config", "configs/pythia410m_core.yaml", "--out", ns["OUT"],
                                          "--data-root", ns["DATA_ROOT"]])
    cfg = cli.resolve_config(args)
    assert RunPaths.make(args.out, cfg.name).data_root == pools
    largs = launch.build_parser().parse_args(["main-grid", "--out", ns["OUT"], "--data-root", ns["DATA_ROOT"],
                                              "--device", "cpu"])
    argv, env, _ = launch.Launcher(largs, launch.Runtime(), None).command(
        launch.Chain("x", []), launch.Step("status", ["status", "--config", "configs/pythia410m_core.yaml"]))
    assert "--data-root" not in argv and env[DATA_ROOT_ENV] == str(pools)

    for name, value in (("OUT", "ergebnisse"), ("OUT", "~/ergebnisse"), ("DATA_ROOT", "pools"),
                        ("DATA_ROOT", "~/pools")):
        shell = Shell(tokens=())
        with pytest.raises(SystemExit, match=re.escape(f"{name} = {value!r} ist kein absoluter Pfad: bitte oben den "
                                                       f"vollen Pfad eintragen (mit / am Anfang, ~ ausgeschrieben: "
                                                       f"{tmp_path / 'home'})")):
            _setup(tmp_path, monkeypatch, shell, colab=False, params={name: value})
        assert shell.calls == []


def test_setup_warns_about_local_changes_and_explains_a_failed_checkout(tmp_path, monkeypatch, capsys):
    """A clone with local changes (e.g. a notebook opened and saved inside it) marks every result
    file '+dirty': SETUP says so; a checkout that fails stops with git's message and the cause."""
    shell = Shell(tokens=(), status=" M notebooks/08_eine_maschine.ipynb\n?? ergebnisse/\n")
    _setup(tmp_path, monkeypatch, shell, colab=False)
    text = capsys.readouterr().out
    assert (f"Achtung: Der Klon {tmp_path / 'home' / 'nofire'} hat lokale Änderungen (2, z. B. "
            "notebooks/08_eine_maschine.ipynb). Jede Ergebnisdatei vermerkt den Code-Stand dann als „+dirty“") in text
    error = ("error: Your local changes to the following files would be overwritten by checkout:\n"
             "\tnotebooks/08_eine_maschine.ipynb")
    shell = Shell(tokens=(), checkout=(1, error))
    with pytest.raises(SystemExit) as stop:
        _setup(tmp_path, monkeypatch, shell, colab=False)
    assert str(stop.value).startswith(f"git checkout von claude/cool-thompson-krzd5p in "
                                      f"{tmp_path / 'home' / 'nofire'} fehlgeschlagen: {error} Meist sind es lokale "
                                      "Änderungen im Klon")
    assert not any(args[:3] == [sys.executable, "-m", "pip"] for args, _ in shell.calls)


def _gpu_check(gpus_by_visible: dict):
    """A GPU check of PyTorch (CUDA 12.1) that sees the GPUs ``gpus_by_visible[CUDA_VISIBLE_DEVICES]``
    (key None: the variable unset), recording the environments it ran in."""
    envs = []

    def check(env):
        envs.append(env)
        gpus = gpus_by_visible[env.get("CUDA_VISIBLE_DEVICES")]
        return 0, json.dumps({"torch": "2.4.0", "cuda": "12.1", "gpus": gpus}), ""
    return check, envs


def test_setup_with_gpus_hidden_on_purpose_or_chosen_by_gpus(tmp_path, monkeypatch, capsys):
    """CUDA_VISIBLE_DEVICES that names no GPU ("", "-1", "NoDevFiles": CUDA reads up to the first
    entry that is no GPU) hides the GPUs on purpose: SETUP only says that none is visible.  A CUDA
    build that sees none otherwise stops with the possible causes; with GPUS the check runs on
    those GPUs, counted as nvidia-smi counts them."""
    a100 = {"index": 0, "name": "NVIDIA A100-SXM4-80GB", "capability": "8.0", "error": None}
    for visible in ("", "-1", "NoDevFiles", " ,0"):
        check, envs = _gpu_check({visible: []})
        _setup(tmp_path, monkeypatch, Shell(tokens=(), smi=["NVIDIA A100-SXM4-80GB"] * 2, check=check), colab=False,
               environ={"CUDA_VISIBLE_DEVICES": visible})
        assert f"GPU: keine sichtbar (CUDA_VISIBLE_DEVICES={visible!r}; die Befehle laufen auf der CPU)" in \
            capsys.readouterr().out
        assert envs[0]["CUDA_VISIBLE_DEVICES"] == visible and "CUDA_DEVICE_ORDER" not in envs[0]
    for environ, shown in (({}, ""), ({"CUDA_VISIBLE_DEVICES": "7"}, " (CUDA_VISIBLE_DEVICES='7')")):
        check, _ = _gpu_check({environ.get("CUDA_VISIBLE_DEVICES"): []})
        with pytest.raises(SystemExit) as stop:
            _setup(tmp_path, monkeypatch, Shell(tokens=(), smi=["NVIDIA A100-SXM4-80GB"] * 2, check=check),
                   colab=False, environ=environ)
        assert str(stop.value) == (
            f"nvidia-smi zeigt NVIDIA A100-SXM4-80GB, NVIDIA A100-SXM4-80GB, aber PyTorch 2.4.0, CUDA 12.1 sieht keine "
            f"GPU{shown}. Mögliche Ursachen: Der Treiber ist zu alt für CUDA 12.1 (nvidia-smi nennt die höchste "
            "CUDA-Version des Treibers), die GPUs sind von anderen Prozessen belegt (Compute-Modus „Exclusive "
            "Process“) oder in einem Fehlerzustand, oder CUDA_VISIBLE_DEVICES (GPUS) nennt keine vorhandene GPU.")
    # GPUS of notebooks 04 and 08: the check sees those GPUs (a faulty GPU outside them does not stop SETUP)
    faulty = dict(a100, index=1, error="RuntimeError: CUDA error: uncorrectable ECC error encountered")
    check, envs = _gpu_check({"0,2": [a100, dict(a100, index=1)], None: [a100, faulty, dict(a100, index=2)]})
    _setup(tmp_path, monkeypatch, Shell(tokens=(), smi=["NVIDIA A100-SXM4-80GB"] * 3, check=check), colab=False,
           params={"GPUS": " 0, 2"})
    assert (envs[0]["CUDA_VISIBLE_DEVICES"], envs[0]["CUDA_DEVICE_ORDER"]) == ("0,2", "PCI_BUS_ID")
    assert "PyTorch 2.4.0, CUDA 12.1; geprüft werden die GPUs aus GPUS (0,2)" in capsys.readouterr().out
    with pytest.raises(SystemExit, match=r"kann auf GPU 1 \(NVIDIA A100-SXM4-80GB, Compute Capability 8.0\) keine "
                                         r"kleine Rechnung ausführen: RuntimeError: CUDA error: uncorrectable ECC"):
        _setup(tmp_path, monkeypatch, Shell(tokens=(), smi=["NVIDIA A100-SXM4-80GB"] * 3, check=check), colab=False,
               params={"GPUS": ""})


@pytest.mark.parametrize("code", [-2, -9, -15, 130])
def test_an_interrupted_launcher_stops_notebook_08(code):
    """IPython's ``!`` swallows Ctrl-C and stores an exit status above 128 as a negative number:
    an interrupted launcher (130, -2) or a killed shell (-9) stops the cell, so that "Run all"
    does not go on to the guards and the main grid."""
    nb = _builder().NOTEBOOKS["08_eine_maschine.ipynb"]
    with pytest.raises(SystemExit, match=re.escape(f"Die Vorstufen sind abgebrochen (Code {code}); die Zellen danach "
                                                   "laufen nicht.")):
        _run(_cell(nb, "Vorstufen"), {"GPUS": "", "OUT": "/out"}, [code])
    ns = {"GPUS": "", "OUT": "/out", "ACCEPT": "", "EXPLORATIV": False}
    with pytest.raises(SystemExit, match=re.escape(f"Das Hauptraster ist abgebrochen (Code {code})")):
        _run(_cell(nb, "Hauptraster"), ns, [code])


def test_setup_stops_when_pytorch_cannot_use_a_visible_gpu(tmp_path, monkeypatch, capsys):
    b300 = {"index": 0, "name": "NVIDIA B300", "capability": "10.3",
            "error": "AcceleratorError: CUDA error: no kernel image is available for execution on the device"}
    shell = Shell(tokens=(), smi=["NVIDIA B300"], check=(0, json.dumps({"torch": "2.4.0", "cuda": "12.1",
                                                                         "gpus": [b300]}), ""))
    with pytest.raises(SystemExit) as stop:
        _setup(tmp_path, monkeypatch, shell, colab=False)
    assert str(stop.value).startswith("PyTorch 2.4.0, CUDA 12.1 kann auf GPU 0 (NVIDIA B300, Compute Capability 10.3) "
                                      "keine kleine Rechnung ausführen: AcceleratorError: CUDA error: no kernel image")
    assert "Dieses PyTorch unterstützt diese GPU nicht" in str(stop.value)
    assert "GPU 0: NVIDIA B300 (Compute Capability 10.3)" in capsys.readouterr().out

    shell = Shell(tokens=(), smi=["NVIDIA B300", "NVIDIA B300"],
                  check=(0, json.dumps({"torch": "2.4.0+cpu", "cuda": None, "gpus": []}), ""))
    with pytest.raises(SystemExit, match=r"nvidia-smi zeigt NVIDIA B300, NVIDIA B300, aber PyTorch 2.4.0\+cpu, "
                                         r"CUDA keine \(PyTorch ohne CUDA\) sieht keine GPU\. Dieses PyTorch"):
        _setup(tmp_path, monkeypatch, shell, colab=False)
    with pytest.raises(SystemExit, match="PyTorch lässt sich nicht laden:\nModuleNotFoundError"):
        _setup(tmp_path, monkeypatch, Shell(tokens=(), check=(1, "", "ModuleNotFoundError: torch")), colab=False)

    a100 = {"index": 0, "name": "NVIDIA A100-SXM4-80GB", "capability": "8.0", "error": None}
    shell = Shell(tokens=(), smi=["NVIDIA A100-SXM4-80GB"],
                  check=(0, json.dumps({"torch": "2.4.0", "cuda": "12.1", "gpus": [a100]}), ""))
    _setup(tmp_path, monkeypatch, shell, colab=False)
    text = capsys.readouterr().out
    assert "GPU 0: NVIDIA A100-SXM4-80GB (Compute Capability 8.0)" in text and "keine sichtbar" not in text


def test_the_gpu_check_of_setup_runs_with_this_pytorch():
    """The check SETUP runs in a process of its own, run for real: without a GPU it reports the
    versions of this PyTorch and no GPU."""
    import torch

    res = subprocess.run([sys.executable, "-c", _builder().GPU_CHECK], capture_output=True, text=True, timeout=300)
    assert res.returncode == 0, res.stderr
    info = json.loads(res.stdout.strip().splitlines()[-1])
    assert info["torch"] == torch.__version__ and info["cuda"] == torch.version.cuda
    if not torch.cuda.is_available():
        assert info["gpus"] == []
    else:
        assert [g["error"] for g in info["gpus"]] == [None] * torch.cuda.device_count()


def test_setup_keeps_the_git_configuration_of_the_environment(tmp_path, monkeypatch, capsys):
    """GIT_CONFIG_* entries the environment already sets stay; the header is added after them."""
    shell = Shell(tokens=(PROMPTED,))
    _setup(tmp_path, monkeypatch, shell, colab=False,
           environ={"GIT_CONFIG_COUNT": "2", "GIT_CONFIG_KEY_0": "credential.interactive", "GIT_CONFIG_VALUE_0": "false",
                    "GIT_CONFIG_KEY_1": "http.sslVerify", "GIT_CONFIG_VALUE_1": "true"})
    retried = [env for _, env in shell.calls if _headers(env)]
    assert len(retried) == 2
    for env in retried:
        assert env["GIT_CONFIG_COUNT"] == "3" and env["GIT_CONFIG_KEY_2"] == "http.https://github.com/.extraheader"
        assert env["GIT_CONFIG_VALUE_2"] == HEADERS[PROMPTED]
        assert (env["GIT_CONFIG_KEY_0"], env["GIT_CONFIG_VALUE_0"]) == ("credential.interactive", "false")
        assert (env["GIT_CONFIG_KEY_1"], env["GIT_CONFIG_VALUE_1"]) == ("http.sslVerify", "true")
    first = shell.calls[0][1]
    assert first["GIT_CONFIG_COUNT"] == "2" and not _headers(first)
    _assert_token_kept(PROMPTED, shell, capsys.readouterr().out, tmp_path)
