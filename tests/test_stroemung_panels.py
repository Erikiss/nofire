"""The supplement reads A2 like the frozen run, and a new panel per draw removes the panel's lottery."""

from contextlib import contextmanager
import json

import numpy as np
import pytest

from dauerfeuer import fliessgleichgewicht as study, stroemung_panels as panels
from dauerfeuer.communities_io import Ledger
from dauerfeuer.entropie_stats import interval
from test_fliessgleichgewicht_lauf import _fixture


@pytest.fixture
def small(tmp_path, tiny_neox, monkeypatch):
    """A finished frozen CPU phase on the tiny model, and few panels."""
    data = _fixture(tiny_neox)

    @contextmanager
    def inputs(*args, capture):
        yield data

    for module in (study, panels):
        monkeypatch.setattr(module, "inputs", inputs)
    monkeypatch.setattr(panels, "MAP_PANELS", 2)
    monkeypatch.setattr(panels, "DENSE_PANELS", 3)
    study.run(tmp_path, phase="cpu")
    return tmp_path, tmp_path / study.DEST, data


def test_the_supplement_runs_after_the_frozen_phase_and_leaves_it_alone(small, monkeypatch, capfd):
    out, dest, data = small
    names = "cpu.json", "summary.json", "bericht.md"
    before = {n: (dest / n).read_bytes() for n in names}
    with monkeypatch.context() as broken:
        broken.setattr(panels, "dense_nulls", lambda *args: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            panels.main(["--out", str(out), "--jobs", "2"])
    assert list(dest.glob("zwischenstand_zufallsgruppen_*/0_q_None.pkl"))  # finished tasks stay for the next run
    panels.main(["--out", str(out), "--jobs", "2"])  # checks every strength of A2 against the frozen run
    assert "Keeping 0_q_None" in capfd.readouterr().out and not list(dest.glob("zwischenstand_*"))
    assert before == {n: (dest / n).read_bytes() for n in names}
    result = json.loads((dest / "zufallsgruppen.json").read_text(encoding="utf-8"))
    assert set(result["predictions"]["V9"]) == {"q", "k"} and len(result["predictions"]["V10"]) == 12
    assert {r["panels"] for r in result["predictions"]["V10"].values()} == {3}
    assert set(result["map"]["all"]["q"]) == set(result["map"]["dense"]["q"]) == set(data.conditions[1024]) - {"leer"}
    frozen = json.loads(before["cpu.json"])
    assert result["predictions"]["V11"]["heads"]["value"] == pytest.approx(np.mean(
        [h["parts"]["v11"]["value"] for s in frozen["study"].values() for k in "qk" for h in s["A2"][k]["heads"]]))
    text = (dest / "zufallsgruppen.md").read_text(encoding="utf-8")
    assert "Dauerfeuer von A2 (dichter Block) strömt bei Query in" in text
    assert "Die Urteile des festgeschriebenen Laufs bleiben stehen" in text and "| V9 dicht | – |" in text
    assert "| V10 | Seed 0, Key, gegen Mischungen |" in text and "| V11 | alle Heads |" in text

    # Resuming keeps it. A new CPU phase or another plan does not.
    calls = []
    monkeypatch.setattr(panels, "run", lambda *args: calls.append(args))
    panels.main(["--out", str(out), "--resume"])
    assert not calls
    study.run(out, phase="cpu")
    panels.main(["--out", str(out), "--resume"])
    assert len(calls) == 1


def test_the_plan_comes_before_the_inputs(small, monkeypatch):
    out, dest, _ = small
    (dest / "zufallsgruppen.json").write_text("{}", encoding="utf-8")

    def refused(*args, **kwargs):
        assert Ledger(dest).entries[-1]["event"] == "ergaenzung_plan"
        assert Ledger(dest).get("ergaenzung_plan")[-1]["plan"] == panels.protocol()
        raise FileNotFoundError("no inputs")

    monkeypatch.setattr(panels, "inputs", refused)
    with pytest.raises(FileNotFoundError):
        panels.run(out)
    assert not (dest / "zufallsgruppen.json").exists()  # an older supplement does not stay beside a new CPU phase
    (dest / "cpu.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="changed CPU result"):
        panels.run(out)


def test_a_different_strength_stops_the_supplement(small, monkeypatch):
    out, dest, _ = small
    honest = panels.strengths
    monkeypatch.setattr(panels, "strengths", lambda *args: {k: v * 1.001 for k, v in honest(*args).items()})
    with pytest.raises(ValueError, match="differs from the frozen run"):
        panels.run(out, jobs=2)
    assert not (dest / "zufallsgruppen.json").exists()


def test_a_new_panel_per_draw_removes_the_lottery():
    """The learned block is one more random panel. Panels vary three times as much as documents."""
    rng = np.random.default_rng(0)
    fixed, redrawn, found = 0, 0, 0
    for _ in range(300):
        level = rng.normal(size=(42, 1)) * 3
        s = 20 + level + np.c_[np.zeros(42), rng.normal(size=(42, 2000))]
        fixed += not (lambda r: r["lo"] < 0 < r["hi"])(interval(s[0] - s[1]))
        redrawn += not (lambda r: r["lo"] < 0 < r["hi"])(interval(s[0] - panels.redraw(s[2:], rng)))
        found += interval(s[0] - level[0] + 20 - panels.redraw(s[2:], rng))["lo"] > 0
    assert fixed > 150 and redrawn < 30 and found == 300


def test_conditions_share_the_panel_in_v9(monkeypatch):
    """A panel's own level drops out of the difference between two conditions."""
    monkeypatch.setattr(study, "REPS", 2000)
    rng = np.random.default_rng(1)

    def noise():
        return np.r_[0, rng.normal(size=2000)] * .01

    def record(level, inside=0.):
        return {c: np.stack([level + shift + noise()] * 2) for c, shift in
                (("alle", 0), ("wortinneres", inside), ("ausserhalb", 0))}

    real = {(s, k): record(0, .2 if k == "q" else -.2) for s in study.SEEDS for k in "qk"}
    null = {k: [record(level) for level in rng.normal(size=8) * 5] for k in real}
    dense = {k: np.stack([[rng.normal() * 5 + noise() for _ in range(40)] for _ in range(2)]) for k in real}
    contrasts, table = panels.evaluate(real, null, dense)
    assert study.decision(contrasts["V9"]) == "bestätigt"
    assert contrasts["V9"]["q"]["value"] == pytest.approx(.2, abs=.02) == contrasts["V9"]["k"]["value"]
    assert study.decision(contrasts["V10"]) == "offen"
    assert not any(r["flows"] or r["below"] for scope in table.values() for side in scope.values() for r in side.values())


def test_committed_plan_of_the_supplement():
    record = Ledger(study.Path(study.__file__).resolve().parents[1] / "checks" / "stroemung_panels")
    assert record.get("ergaenzung_plan")[-1]["plan"] == panels.protocol()
