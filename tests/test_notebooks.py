"""The generated notebooks are current, valid, and only call commands the CLI has."""

from __future__ import annotations

import ast
import importlib.util
import re
from pathlib import Path

import nbformat

from dauerfeuer import cli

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
    assert {"run-all", "run-seeds", "prepare-data", "characterize", "bench", "compare", "report", "status"} <= seen


def test_colab_links_point_at_the_notebooks():
    mod = _builder()
    for name in mod.NOTEBOOKS:
        url = mod.colab_url(name)
        assert url.startswith("https://colab.research.google.com/github/Erikiss/dauegoodfire/blob/")
        assert url.endswith(f"/notebooks/{name}")
