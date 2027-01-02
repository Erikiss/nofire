"""Paired decisions, sparse links and fail-closed sequencing on synthetic inputs."""

from types import SimpleNamespace

import numpy as np
import pytest

from dauerfeuer import zug
from dauerfeuer.zug_measure import GROUPS
from dauerfeuer.zug_report import render
from dauerfeuer.zug_stats import STRENGTHS, hypotheses, summarize


def sample(seed, base, n):
    ka = np.full((4, 16), base + seed * .0001) + np.arange(4)[:, None] * .002
    row = dict(ka=ka, dimmer=.1 * ka, temperature=.25 * ka, reorder=.65 * ka, null=.01 * ka)
    for g in GROUPS:
        row[f"kn_{g}"] = ka.mean(1) * .3
    for k in "qk":
        row[f"dense_{k}"] = np.arange(32).reshape(16, 2) < n
        row[f"bias_{k}"] = np.ones((16, 2))
    return row


def fixture():
    rows = {}
    for seed in range(3):
        for name in ("A1", "A2", "A3", "A4r1", "A4r2", "A4r4", "A4r8", "P0", "P1", "P2", "P4", "P8"):
            value = .15 if name.startswith("P") else (.16 if name == "A4r8" else .2)
            rows[seed, name] = sample(seed, value, 5 if name == "P8" else 10)
        rows[seed, "A3"]["ka"][:, GROUPS["positional"]] += .02
    for i, name in enumerate(STRENGTHS):
        row = sample(0, .15 + (.004 if i else 0) + (.02 if i > 3 else 0), 10)
        row.update(link_id="matched", link_doc=np.arange(4), cancellation=np.ones(4),
                   n80=np.array([100., 100., 120., np.nan]) if not i else np.array([90., 90., np.nan, 2.]))
        row.update(all_n80=row["n80"], all_cancellation=row["cancellation"])
        rows[0, name] = row
    return rows


def test_intervals_controls_and_verdict_table():
    rows = fixture()
    data = summarize(rows, {}, {}, reps=200)
    assert data["predictions"] == dict(V33="verfehlt", **{f"V{i}": "trifft zu" for i in range(34, 38)})
    ci = data["comparisons"]["A3−P0"]["all"]["ka"]
    assert ci["lo"] == pytest.approx(ci["hi"])
    assert ci["criterion"]["met"]
    assert data["sweep"]["L0.01"]["readability"]["n80"]["n"] == 2
    assert data["reorder_share"] == pytest.approx(.65)
    assert data["jump"]["start"] == .1 and data["jump"]["end"] == .3
    assert data["jump"]["share"] == pytest.approx(.02 / .024)
    data.update(cpu=[], bench={}, ledger=zug.HEAD, grid_sha256="sha")
    data["predictions"].update(V38="offen", V39="offen")
    text = render(data, zug.predictions())
    assert all(f"V{n}" in text for n in range(33, 40))
    assert "nicht entscheidbar" in text and "83,33 %" in text
    rows[0, "L10"]["link_id"] = "other"
    with pytest.raises(ValueError, match="paired"):
        summarize(rows, {}, {}, reps=200)


def test_disagreement_and_nonpositive_denominators_are_open():
    counts = {"P0": [4, 4, 5], "A2": [10] * 3, "P8": [3] * 3}
    result = hypotheses(counts, dict(mean=.2, significant=True), .1, .2)
    assert result["V33"] == result["V34"] == "offen"
    assert hypotheses(counts, dict(mean=.2, significant=False), .1, .2)["V33"] == "trifft zu"
    rows = fixture()
    rows[0, "L10"] = rows[0, "L0"]
    result = summarize(rows, {"0/P8": {"q": {"within": False}}}, {}, reps=100)
    assert result["jump"]["share"] is None and result["predictions"]["V37"] == "offen"
    assert result["predictions"]["V35"] == "offen (Budget)"


def test_failed_control_stops_before_sweep(monkeypatch, tmp_path):
    sess = SimpleNamespace(cfg=SimpleNamespace(name="pythia410m_punkt", seeds=[0, 1, 2]))
    monkeypatch.setattr(zug, "_identity", lambda *args: {})
    monkeypatch.setattr(zug, "replay_grid", lambda *args: sample(0, .1, 5))
    monkeypatch.setattr(zug, "_record", lambda *args: sample(0, .2, 5))
    trained = []
    monkeypatch.setattr(zug.training, "train_arm", lambda s, seed, name: trained.append(name))
    monkeypatch.setattr(zug.training, "train_seed", lambda *args: pytest.fail("must stop"))
    with pytest.raises(RuntimeError, match="Stop"):
        zug.run_part(tmp_path, sess, "punkt", None, {}, {}, {})
    assert trained == ["A2"]


def test_bad_intermediate_does_not_erase_valid_endpoint_or_other_match():
    rows = fixture()
    result = summarize(rows, {"0/L0.01": {"k": {"within": False}}}, {}, reps=200)
    assert .01 not in result["matches"] and .03 in result["matches"]
    assert result["predictions"]["V36"] == result["predictions"]["V37"] == "trifft zu"
    result = summarize(rows, {"0/L0": {"q": {"within": False}}}, {}, reps=200)
    assert result["predictions"]["V36"] == result["predictions"]["V37"] == "offen (Budget)"


def test_report_binds_cpu_and_supplement(tmp_path):
    data = summarize(fixture(), {}, {}, reps=100)
    data.update(bench={})
    cpu = zug.cpu_result()
    zug.write_json(tmp_path / "training_inputs.json", {})
    (tmp_path / "hauptdateien.sha256").write_text("fixture")
    zug.report(tmp_path, data)
    assert data["predictions"]["V38"] == cpu["predictions"]["V38"]
    assert "supplement_sha256" not in data
    raw = tmp_path / "teil1_seeds.json"
    zug.write_json(raw, {})
    merged = dict(cpu, pending={}, source_sha256=cpu["seeds_sha256"], seeds_sha256=zug.sha256_file(raw))
    zug.write_json(tmp_path / "teil1.json", merged)
    zug.report(tmp_path, data)
    assert "](teil1.md)" in (tmp_path / "bericht.md").read_text()
    raw.write_text("changed")
    with pytest.raises(ValueError, match="PC supplement"):
        zug.report(tmp_path, data)
