"""Tests of ``dauerfeuer/report.py``.

Known answers come from three places: the planted worlds of ``tests/test_collect.py`` (result
files written from a known bundle, ``Synthetic``), recomputation by hand (the seed criterion,
the code hash, the calibration values), and the files of the real stages run end to end on the
tiny random models of ``tests/conftest.py`` (both architectures), whose JSON files are read here
independently of the loader.
"""

from __future__ import annotations

import ast
import dataclasses
import json
import math
import os
import re
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import yaml

import test_collect as TC
import test_endpoints_rule_variants_gates as T
from dauerfeuer import collect, endpoints, gates, report, verdict
from dauerfeuer.config import DesignCfg, PilotCfg
from dauerfeuer.paths import RunPaths

SECTIONS = ("## 1. Kopf", "## 2. Urteil", "## 3. Messkette", "## 4. Bedingungen",
            "## 5. Endpunkte E1 bis E5 und Kapazität", "## 6. Kontrollen", "## 7. Lesarten nach Wortlaut", "## 8. Arme",
            "## 9. Explorativ (nicht Teil der Entscheidung)", "## 10. Pilot und Kalibrierung", "## 11. Was fehlt")
# t(0.975) with 2 degrees of freedom, from the closed form of that CDF, F(t) = 1/2 + t / (2 sqrt(2 + t^2))
T_CRIT_2 = math.sqrt(2 * 0.95 ** 2 / (1 - 0.95 ** 2))


def read(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sections_in_order(text: str) -> None:
    """Every section heading of the specification, in order, each exactly once."""
    lines = text.splitlines()
    at = []
    for head in SECTIONS:
        hits = [i for i, line in enumerate(lines) if line == head or line.startswith(head + " (")]
        assert len(hits) == 1, f"{head!r} occurs {len(hits)} times"
        at.append(hits[0])
    assert at == sorted(at), "sections out of order"


def section(text: str, number: int) -> str:
    """The text of section ``number`` (from its heading to the next ``## `` heading)."""
    start = text.index(f"\n## {number}. ")
    end = text.find("\n## ", start + 1)
    return text[start:] if end < 0 else text[start:end]


def table_of(text: str, *header: str) -> list[list[str]]:
    """The rows (lists of cells) of the one Markdown table whose header starts with ``header``."""
    lines = text.splitlines()
    head = "| " + " | ".join(header) + " |"
    starts = [i for i, line in enumerate(lines) if line.startswith(head)]
    assert len(starts) == 1, f"{len(starts)} tables start with {head!r}"
    rows = []
    for line in lines[starts[0] + 2:]:
        if not line.startswith("| "):
            break
        rows.append(line[2:-2].split(" | "))
    return rows


def row(rows: list[list[str]], *first: str) -> list[str]:
    """The one row whose leading cells are ``first``."""
    hits = [r for r in rows if r[:len(first)] == list(first)]
    assert len(hits) == 1, f"{len(hits)} rows start with {first}"
    return hits[0]


@pytest.fixture()
def fixed_code_hash(monkeypatch):
    """The code hash pinned: the shared modules may change on disk while a test runs."""
    monkeypatch.setattr(report, "code_sha256", lambda: "code-hash-pinned")


# =========================================================================== formatting
def test_numbers_are_written_the_german_way():
    assert report.fmt(0.000123456) == "0,0001235"
    assert report.fmt(1234.5678) == "1235"
    assert report.fmt(2.0) == "2"
    assert report.fmt(7) == "7" and report.fmt(np.int64(7)) == "7"
    assert report.fmt(float("nan")) == "unbekannt" and report.fmt("NaN") == "unbekannt"
    assert report.fmt(math.inf) == "∞" and report.fmt("-Infinity") == "−∞"
    assert report.fmt(True) == "ja" and report.fmt(np.bool_(False)) == "nein"
    assert report.fmt(None) == "–" and report.fmt({}) == "–"
    assert report.fmt([1, 2.5, None]) == "[1; 2,5; –]" and report.fmt(np.array([0.5, 1.0])) == "[0,5; 1]"
    assert report.fmt({"q": 0.25, "k": [1]}) == "q: 0,25; k: [1]"
    assert report.fmt("`A1`") == "`A1`"
    with pytest.raises(TypeError, match="no German format"):
        report.fmt(object())


def test_every_test_key_has_its_meaning(yes_world):
    res = yes_world.summary["analysis"]
    keys = [k for fam in res["tests"].values() for k in fam]
    assert len(keys) > 100
    for key in keys:
        assert report.meaning(key) != key.split(":", 1)[1], key
    assert report.meaning("main:R_KA_r0") == "E3: zurückgeholter Anteil der Lücke, Pfad vom Rang 0 (statischer Bias), KA (Attention)"
    assert report.meaning("cap5:DC_k") == "E1: Kreditanteil der dichten Neuronen an allen starken Links, Key-Seite"
    assert report.meaning("E5:n80_r8").startswith("E5: relative Änderung von n80")


def test_an_empty_table_says_why():
    assert report.table(["a"], [], "keine Werte") == ["nicht gelaufen: keine Werte", ""]
    assert report.table(["a", "b"], [["x|y", 0.5]], "–") == ["| a | b |", "|---|---|", "| x\\|y | 0,5 |", ""]


def belegt_by_hand(t: dict) -> str:
    """Section 4, "Belegt": the p-value after Holm below 0.05 (``reject``) and the estimate on that
    side of the null value."""
    value, null = collect.number(t["value"]), collect.number(t["null"])
    if t["reject"] is not True or value is None or math.isnan(value) or value == null:
        return "nein"
    return "ja, über dem Nullwert" if value > null else "ja, unter dem Nullwert"


def test_belegt_names_the_side_and_e5_has_no_values_per_seed():
    nan = float("nan")
    base = {"lo": 0.0, "hi": 1.0, "p": 0.001, "p_adj": 0.01, "n_boot": 100, "p_percentile": 0.001, "p_t": 0.001,
            "n_invalid": 0}
    tests = {"main:L_KN": {**base, "value": 0.3, "null": 0.0, "reject": True, "per_seed": [0.2, 0.3, 0.4]},
             "main:rho8_KA": {**base, "value": 0.05, "null": 0.1, "reject": True, "per_seed": [0.04, 0.05, 0.06]},
             "main:l_KA": {**base, "value": 0.3, "null": 0.1, "reject": False, "per_seed": [0.2, 0.3, 0.4]},
             "main:S_KN": {**base, "value": nan, "null": 0.0, "reject": True, "per_seed": [nan, nan, nan]},
             "E5:n80_r2": {**base, "value": 0.2, "null": 0.1, "reject": True, "per_seed": [0.2]}}
    rows = table_of("\n".join(report.tests_table(tests, "–")), "Test", "Bedeutung")
    assert [r[7] for r in rows] == ["ja, über dem Nullwert", "ja, unter dem Nullwert", "nein", "nein",
                                    "ja, über dem Nullwert"]
    assert [r[7] for r in rows] == [belegt_by_hand(t) for t in tests.values()]
    assert [r[8] for r in rows] == ["[0,2; 0,3; 0,4]", "[0,04; 0,05; 0,06]", "[0,2; 0,3; 0,4]",
                                    "[unbekannt; unbekannt; unbekannt]", "nur gesamt"]


# =========================================================================== wording of the rule code
def _english_wordings() -> list[str]:
    """The fixed English texts of endpoints.py the report shows: every string value of a "reason"
    key in a dict literal, and the note of the start variant."""
    tree = ast.parse(Path(endpoints.__file__).read_text(encoding="utf-8"))
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            out += [v.value for k, v in zip(node.keys, node.values) if isinstance(k, ast.Constant) and k.value == "reason"
                    and isinstance(v, ast.Constant) and isinstance(v.value, str)]
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Tuple):
            for target in node.targets:
                if isinstance(target, ast.Tuple):
                    out += [v.value for t, v in zip(target.elts, node.value.elts)
                            if isinstance(t, ast.Subscript) and isinstance(t.slice, ast.Constant) and t.slice.value == "note"
                            and isinstance(v, ast.Constant)]
    return out


def test_the_wording_of_the_rule_code_is_shown_in_german():
    english = _english_wordings()
    assert len(english) >= 12 and "A2dense does not hold budget parity" in english
    for text in english:
        assert "Wortlaut des Regelcodes" not in report.rule_text(text), text
    assert report.rule_text("no subspace comparison") == "kein Vergleich der Funktion über Seeds"
    assert report.rule_text("fewer than half of the planned draws count") == \
        "weniger als die Hälfte der geplanten Ziehungen zählt"
    assert report.rule_text("A2dense does not hold budget parity") == \
        "A2dense hält die Budget-Parität nicht ein: die Variante gilt als gelaufen, ohne zu widersprechen"
    # the items of the completeness check, as the rule code writes them
    bundle = {"design": {"cap": "A1", "budget": "A2", "n_seeds": 3}, "seeds": [0, 1],
              "arms": {"A2": {"seeds": [0], "kl": {"primary": {m: np.zeros((1, 2)) for m in collect.MEASURES}}}}}
    missing = endpoints._completeness(bundle)
    assert [report.rule_text(x) for x in missing] == [
        "das Design hat 3 Seeds, das Bündel 2", "A1 ist nicht gelaufen", "A2 lief mit den Seeds [0], nicht mit [0, 1]",
        *[f"A2: KL {m} der Lesart {rd} fehlt" for rd in ("shifted", "late") for m in collect.MEASURES]]
    assert report.rule_text("something new") == "„something new“ (Wortlaut des Regelcodes)"


# =========================================================================== seed criterion
def _arm(seed_means, seeds=(0, 1, 2)):
    spread = np.array([-0.1, 0.1, -0.2, 0.2])          # mean zero over the documents
    kl = np.array([[m + spread[d] for d in range(4)] for m in seed_means])
    return {"seeds": list(seeds), "kl": {"primary": {"KN": kl, "KA": 2.0 * kl}}, "objective": np.zeros(len(seeds))}


def _by_hand(a, b) -> dict:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    d = a - b
    n = len(d)
    mean = d.mean()
    sd_within = math.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2)
    paired = abs(mean) > T_CRIT_2 * np.std(d, ddof=1) / math.sqrt(n)
    sign = bool(all(np.sign(x) == np.sign(mean) for x in d))
    return {"diff": mean, "diff_per_seed": d.tolist(), "sd_within": sd_within, "consistent_sign": sign,
            "exceeds_within_sd": abs(mean) > sd_within, "paired_t": paired, "met": sign and abs(mean) > sd_within and paired}


def test_seed_criterion_parts_by_hand():
    a1, a2, a3, k0 = [1.0, 1.1, 1.2], [0.5, 0.6, 0.8], [0.7, 0.9, 0.95], [0.9, 1.0, 1.1]
    bundle = {"design": {"cap": "A1", "budget": "A2", "path": {0: "A3", 2: "A4r2"}, "capacity": {0: "K0", 2: "K2"}},
              "arms": {"A1": _arm(a1), "A2": _arm(a2), "A3": _arm(a3), "K0": _arm(k0),
                       "A4r2": _arm([0.6, 0.7, 0.8], seeds=(0, 1, 5)), "K2": _arm([0.6, 0.7, 0.8])}}
    got = report.seed_criteria(bundle)
    mid = [0.5 * (x + y) for x, y in zip(a1, a2)]
    want = [("E2", "KN", a1, a2), ("E3", "KN", mid, a3), ("Kapazität", "KN", k0, a3)]
    want += [(e, "KA", [2 * x for x in a], [2 * x for x in b]) for e, _, a, b in want]
    # rank 2: the path arm ran with other seeds, so neither E3 nor capacity has a pair there
    assert [(c["endpoint"], c["measure"]) for c in got] == [(e, m) for e, m, _, _ in sorted(want, key=lambda w: w[1] == "KN")]
    for c in got:
        e, m, a, b = next(w for w in want if (w[0], w[1]) == (c["endpoint"], c["measure"]))
        hand = _by_hand(a, b)
        for key, value in hand.items():
            if isinstance(value, bool):
                assert c[key] is value, (c["what"], m, key)
            else:
                np.testing.assert_allclose(c[key], value, rtol=1e-12, err_msg=f"{c['what']} {m} {key}")
        # stats.t_critical takes the printed table value (4.303); the planted margins are far from it
        assert c["n_seeds"] == 3 and c["t_critical"] == pytest.approx(T_CRIT_2, rel=2e-4)
    e2 = next(c for c in got if c["endpoint"] == "E2" and c["measure"] == "KN")
    assert (e2["a"], e2["b"], e2["met"]) == ("A1", "A2", True)
    e3 = next(c for c in got if c["endpoint"] == "E3" and c["measure"] == "KN")
    assert (e3["a"], e3["b"], e3["consistent_sign"], e3["met"]) == ("(A1 + A2) / 2", "A3", False, False)
    bundle["arms"]["A3"]["kl"]["primary"]["KN"] = np.zeros((2, 4))
    with pytest.raises(ValueError, match=r"A3: primary KN has shape \(2, 4\), expected \[3, D\]"):
        report.seed_criteria(bundle)
    assert report.seed_criteria(None) == []


# =========================================================================== the planted "Ja"
@pytest.fixture(scope="module")
def yes_world(tmp_path_factory):
    """The planted "Ja" world on 200 documents (bootstrap 4000 / 500 repetitions: with fewer the
    52 tests of the main family cannot reach Holm's level), reported once."""
    root = tmp_path_factory.mktemp("yes")
    cfg = TC.syn_cfg(n_docs=200, characterization="char")
    cfg.eval.bootstrap_reps, cfg.eval.bootstrap_reps_median = 4000, 500
    truth = TC.planted_truth(n_docs=200)
    syn = TC.Synthetic(root, cfg, truth).write()
    syn.write_heads("char", ["positional", "content"])
    out = report.run_report(cfg, root)
    rdir = Path(out["report_dir"])
    return types.SimpleNamespace(root=root, cfg=cfg, truth=truth, out=out, rdir=rdir, summary=read(rdir / "summary.json"),
                                 text=(rdir / "bericht.md").read_text(encoding="utf-8"))


def test_the_yes_world_is_reported_with_its_verdict(yes_world):
    w = yes_world
    assert w.out == {"report_dir": str(RunPaths.make(w.root, "syn").report_dir), "verdict": "ja", "verdict_label": "Ja",
                     "n_problems": 0, "skipped": False, "files": ["summary.json", "bericht.md"]}
    assert sorted(p.name for p in w.rdir.iterdir()) == ["bericht.md", "summary.json"]   # no calibration.json
    s = w.summary
    assert s["experiment"] == "syn" and s["problems"] == [] and s["n_problems"] == 0
    assert s["bootstrap"] == {"reps": 4000, "reps_median": 500, "seed": w.cfg.eval.bootstrap_seed}
    # the stored analysis is the rule applied to the loader's bundle, recomputed independently
    col = collect.collect(w.cfg, w.root)
    again = endpoints.analyse(col["bundle"], reps=4000, reps_median=500, boot_seed=w.cfg.eval.bootstrap_seed)
    assert s["analysis"] == collect.jsonable(again)
    assert s["inputs"] == col["inputs"] and s["config_sha256"] == collect.config_sha256(w.cfg)
    assert s["code_sha256"] == report.code_sha256()
    assert s["tables"] == collect.jsonable(col["tables"]) and s["calibration"] == collect.jsonable(col["calibration"])
    assert s["analysis"]["verdict"] == "ja" and s["analysis"]["chain"] == {k: "pass" for k in verdict.CHAIN}
    # the gap tests from the planted truth, not from the files: L_m is the mean over seeds and
    # documents of KL(A1) - KL(A2) in the primary reading, its per-seed values the seed means
    arms = w.truth["arms"]
    for m in collect.MEASURES:
        diff = (np.asarray(arms["A1"]["kl"]["primary"][m], dtype=np.float64)
                - np.asarray(arms["A2"]["kl"]["primary"][m], dtype=np.float64))
        t = s["analysis"]["tests"]["main"][f"main:L_{m}"]
        assert t["value"] == pytest.approx(diff.mean(), rel=1e-5) and t["null"] == 0.0
        np.testing.assert_allclose(t["per_seed"], diff.mean(axis=1), rtol=1e-5)


def test_the_seed_criterion_of_the_report_is_the_planted_one(yes_world):
    """Per-seed differences straight from the planted truth (not from the files)."""
    w = yes_world
    crit = w.summary["seed_criteria"]
    arms = w.truth["arms"]

    def means(arm, m):
        return np.asarray(arms[arm]["kl"]["primary"][m], dtype=np.float64).mean(axis=1)

    assert len(crit) == 2 * (1 + 2 * 5)                 # per measure: E2, and E3 and capacity for ranks 0, 1, 2, 4, 8
    for c in crit:
        m = c["measure"]
        if c["endpoint"] == "E2":
            a, b = means("A1", m), means("A2", m)
        elif c["endpoint"] == "E3":
            a, b = 0.5 * (means("A1", m) + means("A2", m)), means(c["b"], m)
        else:
            a, b = means(c["a"], m), means(c["b"], m)
        np.testing.assert_allclose(c["diff_per_seed"], a - b, rtol=1e-5, atol=1e-12, err_msg=c["what"])
        np.testing.assert_allclose(c["sd_within"], math.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2), rtol=1e-4)
        assert c["met"] is True, c


def test_the_german_report_shows_the_numbers_of_the_analysis(yes_world):
    w, text = yes_world, yes_world.text
    res = w.summary["analysis"]
    sections_in_order(text)
    assert "\n## 2. Urteil\n" in text and "Funktionstest" not in text       # the design names a calibration
    assert "**Urteil: Ja**" in text
    for reason in res["reasons"]:
        assert f"- {reason}" in text
    assert "Kein vorab festgelegter Vorbehalt ist ausgelöst." in text
    assert "nicht gelaufen" not in section(text, 2) + section(text, 3) + section(text, 4) + section(text, 5)
    # every variant ran and every reading counts, so the report may say that none contradicts
    assert res["contradictions"] == {}
    assert all(e["ran"] and not e["readings_not_counted"] for e in res["variants"].values())
    assert ("Keine Variante widerspricht einer Bedingung der Hauptanalyse: alle Varianten sind gelaufen, jede Lesart "
            "zählt.") in section(text, 2)
    # every test of the main family with its estimate, interval, p, Holm-adjusted p and seeds
    tests = table_of(section(text, 5), "Test", "Bedeutung")
    assert len(tests) == len(res["tests"]["main"])
    for key, t in res["tests"]["main"].items():
        cells = row(tests, f"`{key}`")
        assert cells[1] == report.meaning(key)
        assert cells[2:] == [report.fmt(t["value"]), f"[{report.fmt(t['lo'])}; {report.fmt(t['hi'])}]",
                             report.fmt(t["null"]), report.fmt(t["p"]), report.fmt(t["p_adj"]), belegt_by_hand(t),
                             "nur gesamt" if key.startswith("E5:") else report.fmt(t["per_seed"])]
    # a "Ja" rests on established gaps (E2, above the null) and on a replaceable block (E4: rho8
    # below its null for every measure in M_D)
    m_star, m_d = res["main"]["gap"]["M_star"], res["main"]["few_components"]["M_D"]
    assert m_star and m_d
    assert all(row(tests, f"`main:L_{m}`")[7] == "ja, über dem Nullwert" for m in m_star)
    assert all(row(tests, f"`main:rho8_{m}`")[7] == "ja, unter dem Nullwert" for m in m_d)
    # conditions of the main analysis and of every variant reading
    conditions = table_of(section(text, 4), "Variante", "Lesart", "gelaufen")
    assert row(conditions, "Hauptanalyse")[3:] == [verdict.STATE_LABELS[res["conditions"][c]] for c in verdict.CONDITIONS]
    for name, entry in res["variants"].items():
        for label, states in entry["readings"].items():
            assert row(conditions, verdict.LABELS[name], label, "ja")[3:] == [
                verdict.STATE_LABELS[states[c]] if c in states else "–" for c in verdict.CONDITIONS]
    # measuring chain: states and the planted cap numbers (A1, seed 1, key side)
    checks = table_of(section(text, 3), "Prüfung", "Zustand")
    for key in verdict.CHAIN:
        assert row(checks, verdict.LABELS[key])[1] == "erfüllt"
    caps = table_of(section(text, 3), "Arm", "Seed", "Seite", "Kreditanteil dicht")
    assert row(caps, "`A1`", "1", "Key")[3:] == [report.fmt(0.001 * (1 + 1 + 0.5)), report.fmt(0.001 * (2 + 1 + 0.25))]
    # controls: the planted parity numbers and the start variant
    parity = w.truth["chain"]["budget"]["A2"]
    cells = row(table_of(section(text, 6), "Arm", "Seed", "Seite", "aktiv (Strom)"), "`A2`", "2", "Key")
    assert cells[3:6] == [report.fmt(parity["active_ratio_stream"][2, 1]), report.fmt(parity["active_ratio_eval"][2, 1]),
                          report.fmt(parity["head_ratio_max"][2, 1])]
    assert "#### Startpunkt des Budget-Arms (A2dense) (`start`)" in text
    # neighbours: the rule's per-seed counts (every planted draw counts, none is as good as the
    # block) and the decomposition's planted share without comparison set
    nb = res["main"]["few_components"]["neighbors"]
    assert nb["specific"] is True and nb["n_counting"] == 3 * T.N_DRAWS
    counts = table_of(section(text, 6), "Seed", "gezählte Ziehungen")
    for p in nb["per_seed"]:
        assert row(counts, str(p["seed_index"])) == [str(p["seed_index"]), str(T.N_DRAWS), "0", "0",
                                                       report.fmt(p["rho_block"])]
    shares = table_of(section(text, 6), "Seed", "`n_draws`", "`target_ratio`", "`uncovered_share`")
    assert [row(shares, str(seed))[3] for seed in (0, 1, 2)] == ["0", "0,01", "0,02"]
    gap = w.summary["tables"]["training_gap"]
    assert gap is not None and f"bei 75 % der Schritte {report.fmt(gap['gap_75'])}" in text
    # literal readings, arms, exploratory, calibration of the main grid, nothing missing
    for m, v in res["literal_readings"]["gap"].items():
        assert f"- Lücke {m}: {report.fmt(v['gap'])}," in text
    summ = w.summary["tables"]["arms"]["A1"]["summary"]["KN"]
    assert row(table_of(section(text, 8), "Arm", "Rolle"), "`A1`")[6] == report.mean_sd(summ)
    assert "Klassen aus `runs/char/characterize/heads.json`" in text and "ohne Überlappung" in section(text, 9)
    assert "Aus `runs/calib/report/calibration.json`:" in text and "Kalibrierung bestanden: ja" in text
    assert section(text, 11).strip().endswith("Nichts: alle erwarteten Dateien sind gelesen und passen zusammen.")


def test_a_forced_report_is_byte_identical(yes_world, tmp_path):
    """The report of the planted world written again by another interpreter, with another hash
    seed (so another order of sets and dict-built strings, if any leaked into the output): both
    files are byte for byte the ones written by this process."""
    w = yes_world
    before = {p.name: p.read_bytes() for p in w.rdir.iterdir()}
    cfg_file = tmp_path / "syn.yaml"
    cfg_file.write_text(yaml.safe_dump(dataclasses.asdict(w.cfg)))
    code = ("import sys\n"
            "from dauerfeuer import report\n"
            "from dauerfeuer.config import load_config\n"
            "out = report.run_report(load_config(sys.argv[1]), sys.argv[2], force=True)\n"
            "assert out['skipped'] is False and out['verdict'] == 'ja', out\n")
    for hash_seed in ("1", "4242"):
        done = subprocess.run([sys.executable, "-c", code, str(cfg_file), str(w.root)], capture_output=True, text=True,
                              timeout=300, cwd=Path(report.__file__).parents[1],
                              env={**os.environ, "PYTHONHASHSEED": hash_seed})
        assert done.returncode == 0, done.stderr[-3000:]
        after = {p.name: p.read_bytes() for p in w.rdir.iterdir()}
        assert sorted(after) == sorted(before) == ["bericht.md", "summary.json"]
        assert after == before, hash_seed


# =========================================================================== skipping
def _small_world(root: Path, cfg_file: Path):
    """The planted world on 12 documents (bootstrap 200 / 100) under ``root`` and its config as a
    YAML file."""
    cfg = TC.syn_cfg()
    cfg.eval.bootstrap_reps, cfg.eval.bootstrap_reps_median = 200, 100
    TC.Synthetic(root, cfg, TC.planted_truth()).write()
    cfg_file.write_text(yaml.safe_dump(dataclasses.asdict(cfg)))
    return cfg


def test_the_code_hash_covers_every_file_the_report_path_runs_or_reads(tmp_path):
    """In a fresh interpreter, a whole report: the files of the package it imports (sys.modules)
    or opens (audit events) are exactly CODE_MODULES."""
    _small_world(tmp_path / "out", tmp_path / "syn.yaml")
    code = ("import json, os, sys\n"
            "from pathlib import Path\n"
            "opened = []\n"
            "sys.addaudithook(lambda event, args: opened.append(os.fsdecode(args[0])) if event == 'open' and "
            "isinstance(args[0], (str, bytes, os.PathLike)) else None)\n"
            "import dauerfeuer.report as r\n"
            "from dauerfeuer.config import load_config\n"
            "r.run_report(load_config(sys.argv[1]), sys.argv[2], force=True)\n"
            "pkg = Path(r.__file__).resolve().parent\n"
            "files = {Path(m.__file__).resolve() for n, m in list(sys.modules.items())\n"
            "         if n.split('.')[0] == 'dauerfeuer' and getattr(m, '__file__', None)}\n"
            "files |= {Path(p).resolve() for p in opened if p.endswith('.py')}\n"
            "print(json.dumps(sorted(f.relative_to(pkg).as_posix() for f in files if pkg in f.parents)))\n")
    done = subprocess.run([sys.executable, "-c", code, str(tmp_path / "syn.yaml"), str(tmp_path / "out")],
                          capture_output=True, text=True, timeout=300, cwd=Path(report.__file__).parents[1])
    assert done.returncode == 0, done.stderr[-3000:]
    assert json.loads(done.stdout.strip().splitlines()[-1]) == sorted(report.CODE_MODULES)


def test_another_pool_format_in_data_py_redoes_the_report(tmp_path):
    """collect reads POOL_FORMAT_VERSION from the source of data.py: in a copy of the package whose
    data.py names another version, the same result files give a new report (not the stored one),
    whose data check fails for the pool format."""
    root, cfg_file = tmp_path / "out", tmp_path / "syn.yaml"
    _small_world(root, cfg_file)
    pkg = tmp_path / "code"
    shutil.copytree(Path(report.__file__).parent, pkg / "dauerfeuer", ignore=shutil.ignore_patterns("__pycache__"))
    code = ("import json, sys\n"
            "from dauerfeuer import report\n"
            "from dauerfeuer.config import load_config\n"
            "assert report.__file__.startswith(sys.argv[3]), report.__file__\n"
            "out = report.run_report(load_config(sys.argv[1]), sys.argv[2])\n"
            "print(json.dumps(out['skipped']))\n")

    def skipped() -> bool:
        done = subprocess.run([sys.executable, "-c", code, str(cfg_file), str(root), str(pkg)], capture_output=True,
                              text=True, timeout=300, cwd=pkg)
        assert done.returncode == 0, done.stderr[-3000:]
        return json.loads(done.stdout.strip().splitlines()[-1])

    assert skipped() is False and skipped() is True
    summary = RunPaths.make(root, "syn").report_dir / "summary.json"
    assert read(summary)["tables"]["data_check"] == {"ok": True, "reasons": []}
    data_py = pkg / "dauerfeuer" / "data.py"
    source, n = re.subn(r"^POOL_FORMAT_VERSION = (\d+)$", lambda hit: f"POOL_FORMAT_VERSION = {int(hit[1]) + 1}",
                        data_py.read_text(encoding="utf-8"), flags=re.M)
    assert n == 1
    data_py.write_text(source, encoding="utf-8")
    assert skipped() is False
    s = read(summary)
    assert s["tables"]["data_check"]["ok"] is False and s["analysis"]["chain"]["data"] == "fail"
    assert any("POOL_FORMAT_VERSION" in r for r in s["tables"]["data_check"]["reasons"])


def test_nothing_is_redone_unless_something_changed(tmp_path, fixed_code_hash, monkeypatch):
    cfg = TC.syn_cfg()
    cfg.eval.bootstrap_reps, cfg.eval.bootstrap_reps_median = 200, 100
    TC.Synthetic(tmp_path, cfg, TC.planted_truth()).write()
    rdir = RunPaths.make(tmp_path, cfg.name).report_dir
    first = report.run_report(cfg, tmp_path)
    stamp = {p.name: p.stat().st_mtime_ns for p in rdir.iterdir()}
    again = report.run_report(cfg, tmp_path)
    assert again == {**first, "skipped": True}
    assert {p.name: p.stat().st_mtime_ns for p in rdir.iterdir()} == stamp
    assert report.run_report(cfg, tmp_path, force=True)["skipped"] is False
    # an input whose bytes change (same content), a missing output, a broken summary, other code
    selfcheck = RunPaths.make(tmp_path, cfg.name).selfcheck_json
    selfcheck.write_text(selfcheck.read_text() + "\n")
    assert report.run_report(cfg, tmp_path)["skipped"] is False
    assert report.run_report(cfg, tmp_path)["skipped"] is True
    (rdir / "bericht.md").unlink()
    assert report.run_report(cfg, tmp_path)["skipped"] is False and (rdir / "bericht.md").exists()
    (rdir / "summary.json").write_text("{")
    assert report.run_report(cfg, tmp_path)["skipped"] is False and read(rdir / "summary.json")["experiment"] == "syn"
    monkeypatch.setattr(report, "code_sha256", lambda: "other code")
    assert report.run_report(cfg, tmp_path)["skipped"] is False


def test_a_start_reading_that_does_not_count_is_still_shown(tmp_path):
    """A2dense above its budget (planted stream ratio 1.5): the rule does not count the variant
    "Startpunkt", and the report shows its states all the same, marked."""
    cfg = TC.syn_cfg()
    cfg.eval.bootstrap_reps, cfg.eval.bootstrap_reps_median = 200, 100
    truth = TC.planted_truth()
    truth["chain"]["budget"]["A2dense"]["active_ratio_stream"] = np.full((3, 2), 1.5)
    TC.Synthetic(tmp_path, cfg, truth).write()
    out = report.run_report(cfg, tmp_path)
    s = read(Path(out["report_dir"]) / "summary.json")
    start = s["analysis"]["variants"]["start"]
    assert start["ran"] is True and list(start["readings_not_counted"]) == ["start"]
    assert start["note"] == "A2dense does not hold budget parity"
    text = (Path(out["report_dir"]) / "bericht.md").read_text(encoding="utf-8")
    label = verdict.LABELS["start"]
    states = row(table_of(section(text, 4), "Variante", "Lesart"), label, "start (zählt nicht)", "ja")[3:]
    assert states == [verdict.STATE_LABELS[start["readings_not_counted"]["start"][c]]
                      if c in start["readings_not_counted"]["start"] else "–" for c in verdict.CONDITIONS]
    assert "- Lesart `start` zählt nicht (Zustände dennoch berichtet): " in section(text, 6)
    assert ("Hinweis: A2dense hält die Budget-Parität nicht ein: die Variante gilt als gelaufen, ohne zu "
            "widersprechen.") in section(text, 6)
    assert "does not hold" not in text
    verdict_text = section(text, 2)
    assert "Keine Variante widerspricht" not in verdict_text
    assert "Keine Lesart, die zählt, widerspricht einer Bedingung der Hauptanalyse." in verdict_text
    assert f"- gelaufen, Lesart zählt nicht: {label}, Lesart `start`\n" in verdict_text
    assert row(table_of(section(text, 6), "Arm", "Seed", "Seite", "aktiv (Strom)"), "`A2dense`", "0", "Query")[3] == "1,5"
    assert out["n_problems"] == len(s["problems"]) + len(s["analysis"]["input_problems"]) == s["n_problems"]


def test_what_the_variants_say_against_the_main_analysis():
    """The three forms of the sentence on the variants, on hand-made results of the rule."""
    def variants(**not_ok):
        out = {}
        for name in verdict.VARIANTS:
            ran, uncounted = not_ok.get(name, (True, []))
            out[name] = {"ran": ran, "readings": {} if not ran else {"primary": {}},
                         "readings_not_counted": {r: {} for r in uncounted}}
        return out
    all_ran = variants()
    assert report._contradictions({"variants": all_ran, "contradictions": {}}) == [
        "Keine Variante widerspricht einer Bedingung der Hauptanalyse: alle Varianten sind gelaufen, jede Lesart zählt.",
        ""]
    some = variants(cap5=(False, []), windows=(False, []), start=(True, ["start"]))
    cannot = ["- nicht gelaufen: Deckel 5 %; verschobene Fenster",
              "- gelaufen, Lesart zählt nicht: Startpunkt des Budget-Arms (A2dense), Lesart `start`"]
    assert report._contradictions({"variants": some, "contradictions": {}}) == [
        "Keine Lesart, die zählt, widerspricht einer Bedingung der Hauptanalyse. Das sagt nichts über die folgenden "
        "Varianten und Lesarten, die nicht widersprechen können:", "",
        *cannot, ""]
    against = {"dauerfeuer": ["dense_by_window: win512"]}
    assert report._contradictions({"variants": some, "contradictions": against}) == [
        "Widersprüche durch Varianten:", "", "- in A2 entsteht Dauerfeuer: dense_by_window: win512", "",
        "Nicht widersprechen können die folgenden Varianten und Lesarten:", "",
        *cannot, ""]
    assert report._contradictions({"variants": all_ran, "contradictions": against}) == [
        "Widersprüche durch Varianten:", "", "- in A2 entsteht Dauerfeuer: dense_by_window: win512", ""]


def test_a_variant_that_did_not_run_is_not_said_to_agree(tmp_path):
    """A2c5 without its evaluation in seed 1: the variant "Deckel 5 %" did not run, so it cannot
    contradict, and the report does not say that no variant contradicts."""
    cfg = TC.syn_cfg()
    cfg.eval.bootstrap_reps, cfg.eval.bootstrap_reps_median = 200, 100
    syn = TC.Synthetic(tmp_path, cfg, TC.planted_truth()).write()
    syn.paths.eval_npz(1, "A2c5").unlink()
    out = report.run_report(cfg, tmp_path)
    res = read(Path(out["report_dir"]) / "summary.json")["analysis"]
    assert res["variants"]["cap5"]["ran"] is False and res["contradictions"] == {}
    assert all(e["ran"] for name, e in res["variants"].items() if name != "cap5")
    verdict_text = section((Path(out["report_dir"]) / "bericht.md").read_text(encoding="utf-8"), 2)
    assert "Keine Variante widerspricht" not in verdict_text
    assert "Keine Lesart, die zählt, widerspricht einer Bedingung der Hauptanalyse." in verdict_text
    assert f"- nicht gelaufen: {verdict.LABELS['cap5']}\n" in verdict_text
    assert "- Variante nicht gelaufen: " + verdict.LABELS["cap5"] in verdict_text            # the rule's reason


def test_the_f_table_says_which_records_the_rule_gets(tmp_path):
    cfg = TC.syn_cfg()
    cfg.eval.bootstrap_reps, cfg.eval.bootstrap_reps_median = 200, 100
    syn = TC.Synthetic(tmp_path, cfg, TC.planted_truth()).write()
    syn.paths.weights(0, "A4r2").write_bytes(b"retrained")
    out = report.run_report(cfg, tmp_path)
    text = (Path(out["report_dir"]) / "bericht.md").read_text(encoding="utf-8")
    rows = table_of(section(text, 9), "Vergleich", "Rang", "Ziehung", "a", "b", "F", "F früh", "F spät", "verwendet")
    assert len(rows) == 3 + 3 + 3 * 10 + 3 * 5 * 3
    hit = [r for r in rows if "`A4r2` 0" in (r[3], r[4])]
    assert len(hit) == 5 and all(r[8] == "nein: Lauf unbrauchbar" for r in hit)
    assert all(r[8] == "ja" for r in rows if r not in hit)


def test_the_head_says_when_commits_are_mixed(tmp_path):
    cfg = TC.syn_cfg()
    cfg.eval.bootstrap_reps, cfg.eval.bootstrap_reps_median = 200, 100
    TC.Synthetic(tmp_path, cfg, TC.planted_truth()).write()
    paths = RunPaths.make(tmp_path, cfg.name)
    for path, git, when in ((paths.arm_meta(1, "A2"), "fedcba98+dirty", "2026-12-03T08:00:00Z"),
                            (paths.arm_meta(2, "A3"), "unknown", "2026-11-30T23:59:59Z")):
        obj = read(path)
        obj["provenance"] = {**obj["provenance"], "git": git, "time_utc": when}
        path.write_text(json.dumps(obj))
    out = report.run_report(cfg, tmp_path)
    s = read(Path(out["report_dir"]) / "summary.json")
    prov = s["tables"]["provenance"]
    n = prov["n_files"]
    assert prov == {"commits": [TC.GIT, "fedcba98+dirty"], "n_commits": 2, "dirty": True, "unknown": 1,
                    "first_utc": "2026-11-30T23:59:59Z", "last_utc": "2026-12-03T08:00:00Z", "n_files": n}
    # every run writes meta and evaluation, the budget arms their decompositions, and baselines, comparison
    runs = sum(len(cfg.arm_seeds(a.name)) for a in cfg.arms)
    assert n == 2 * runs + sum(len(cfg.arm_seeds(a)) for a in TC.BUDGET_ARMS) + 2
    head = section("\n" + (Path(out["report_dir"]) / "bericht.md").read_text(encoding="utf-8"), 1)
    assert (f"- Code: **Ergebnisse aus 2 verschiedenen Commits gemischt**: `{TC.GIT}`, `fedcba98+dirty` (mindestens "
            "eine Datei aus einem Arbeitsbaum mit nicht festgeschriebenen Änderungen)") in head
    assert f"- Code: für 1 von {n} Ergebnisdatei(en) ist der Commit unbekannt" in head
    assert f"- Ergebnisdateien: {n}, geschrieben 2026-11-30T23:59:59Z bis 2026-12-03T08:00:00Z (UTC)" in head


# =========================================================================== descriptive only
def test_a_design_without_budget_arm_is_described(tmp_path):
    cfg = TC.syn_cfg(only_cap=True)
    truth = TC.planted_truth()
    syn = TC.Synthetic(tmp_path, cfg, truth)
    for seed in cfg.arm_seeds("A1"):
        syn.write_run("A1", seed)
    syn.write_baselines()
    syn.write_selfcheck()
    out = report.run_report(cfg, tmp_path)
    assert (out["verdict"], out["verdict_label"], out["skipped"]) == (None, None, False)
    s = read(Path(out["report_dir"]) / "summary.json")
    assert s["analysis"] is None and s["seed_criteria"] == []
    assert out["n_problems"] == len(s["problems"]) == s["n_problems"] > 0
    assert any(p.startswith("Das Design nennt keinen Deckel- und Budget-Arm") for p in s["problems"])
    text = (Path(out["report_dir"]) / "bericht.md").read_text(encoding="utf-8")
    sections_in_order(text)
    assert "## 2. Urteil (Funktionstest der Regel, kein Befund)" in text
    for number in (2, 3, 4, 5, 7):
        assert "nicht gelaufen: " in section(text, number), number
    # the arm table holds the planted KL of A1: mean and sample SD over the seeds of the per-seed means
    kn = np.asarray(truth["arms"]["A1"]["kl"]["primary"]["KN"], dtype=np.float64).mean(axis=1)
    cells = row(table_of(section(text, 8), "Arm", "Rolle"), "`A1`")
    assert cells[6] == f"{report.fmt(kn.mean())} ± {report.fmt(kn.std(ddof=1))} (n = 3)", cells[6]
    assert "Das Design nennt keinen Deckel- und Budget-Arm" in section(text, 11)


# =========================================================================== calibration
def _pilot_choice(missing=(), outside=((0.03, 10.0),)) -> dict:
    """A pilot of the cap family on the 3 x 3 base grid whose best setting (1.0, 10.0) lies inside
    (final, no extension), every setting holding; ``missing``: settings without a result;
    ``outside``: settings trained off the grid."""
    arms = []
    for lr in gates.GRID_LR:
        for coef in gates.GRID_COEF:
            if (lr, coef) in missing:
                continue
            objective = 0.5 if (lr, coef) == (1.0, 10.0) else 0.6 + 0.01 * lr + 0.001 * coef
            arms.append({"family": "cap", "lr_factor": lr, "coef": coef, "objective": objective, "n_dense": 0,
                         "frac_over": 0.0})
    arms += [{"family": "cap", "lr_factor": lr, "coef": coef, "objective": 0.4, "n_dense": 0, "frac_over": 0.0}
             for lr, coef in outside]
    return {"seed": 100, "steps": 10, "complete": not missing, "cap": {"lr_factor": 1.0, "coef": 10.0},
            "arms": arms, "gate": {"blockers": [], "pending": [], "clear": True}}


def _put(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(collect.jsonable(obj), indent=1))


def test_the_calibration_is_written_and_picked_up(tmp_path):
    truth = TC.planted_truth()
    main = TC.syn_cfg()
    main.eval.bootstrap_reps, main.eval.bootstrap_reps_median = 200, 100
    TC.Synthetic(tmp_path, main, truth).write()      # also a stand-in calibration.json of `calib`, overwritten below
    cal = TC.syn_cfg("calib", seeds=(0,), only_cap=True, reference=dict(gates.TABLE7),
                     pilot=PilotCfg(seed=100, steps=10))
    syn = TC.Synthetic(tmp_path, cal, truth)
    syn.write_run("A1", 0)
    syn.write_baselines()
    syn.write_selfcheck()
    choice_path = RunPaths.make(tmp_path, "calib").pilot_choice_json
    _put(choice_path, _pilot_choice())

    out = report.run_report(cal, tmp_path)
    assert out["files"] == ["summary.json", "bericht.md", "calibration.json"] and out["verdict"] is None
    cj = read(Path(out["report_dir"]) / "calibration.json")
    a1 = truth["arms"]["A1"]["kl"]["primary"]
    want = {"KN": float(np.mean(a1["KN"][0])), "KA": float(np.mean(a1["KA"][0])), "n80": 322.0, "cancellation": 1.6,
            "cap_holds": True, "KN_mean_ablation": truth["chain"]["scale"]["KN_mean_ablation"],
            "KA_uniform": truth["chain"]["scale"]["KA_uniform"]}
    for key, value in want.items():
        assert cj["values"][key] == pytest.approx(value, rel=1e-5), key
    # the cap criterion of the chain from the planted seed-0 numbers of A1
    np.testing.assert_allclose(cj["values_read"]["dense_credit"], truth["chain"]["cap"]["A1"]["dense_credit"][0], rtol=1e-6)
    np.testing.assert_allclose(cj["values_read"]["frac_over"], truth["chain"]["cap"]["A1"]["frac_over"][0], rtol=1e-12)
    assert (cj["passed"], cj["outside_factor3"], cj["pending"], cj["missing"]) == (True, False, [], [])
    assert cj["checks"] == {"KN": True, "KA": True, "n80": True, "cancellation": True, "cap_holds": True,
                            "scale": True, "pilot_cap_held": True}
    assert (cj["experiment"], cj["arm"], cj["seed"]) == ("calib", "A1", 0)
    assert cj["reported"] == {"strong_links_per_24_docs": 24.0, "pair_share_ratio": 0.4, "pair_share_median": 0.3}
    text = (Path(out["report_dir"]) / "bericht.md").read_text(encoding="utf-8")
    sections_in_order(text)
    assert "## 2. Urteil (Funktionstest der Regel, kein Befund)" in text
    assert "Kalibrierung bestanden: ja; außerhalb eines Faktors 3: nein." in text
    assert row(table_of(section(text, 10), "Größe", "gemessen"), "`KN`")[1:] == [report.fmt(cj["values"]["KN"]),
                                                                                "0,0062", "ja"]
    assert row(table_of(section(text, 10), "Familie", "lr-Faktor"), "cap") == [
        "cap", "1", "10", "ja", "nein", "9", "[lr_factor: 0,03; coef: 10]"]

    res = report.run_report(main, tmp_path)
    s = read(Path(res["report_dir"]) / "summary.json")
    assert s["analysis"]["chain"]["calibration"] == "pass"
    assert {k: s["analysis"]["chain_details"]["calibration"][k] for k in ("passed", "outside_factor3")} == \
        {"passed": True, "outside_factor3": False}
    main_text = (Path(res["report_dir"]) / "bericht.md").read_text(encoding="utf-8")
    assert "Aus `runs/calib/report/calibration.json`:" in main_text and "Kalibrierung bestanden: ja" in main_text

    # pending: one setting of the base grid without a result
    _put(choice_path, _pilot_choice(missing=((3.0, 100.0),)))
    out = report.run_report(cal, tmp_path)
    cj = read(Path(out["report_dir"]) / "calibration.json")
    pending = "Pilot der Kalibrierung unvollständig: 1 Einstellung(en) ohne Ergebnis"
    assert (cj["passed"], cj["outside_factor3"], cj["pending"]) == (None, None, [pending])
    assert f"**Kalibrierung steht aus**: {pending}." in (Path(out["report_dir"]) / "bericht.md").read_text(encoding="utf-8")
    res = report.run_report(main, tmp_path)
    s = read(Path(res["report_dir"]) / "summary.json")
    assert s["analysis"]["chain"]["calibration"] == "na" and res["verdict"] == "nicht_entscheidbar"
    assert f"Die Kalibrierung (calib) steht aus: {pending}." in s["problems"]
    main_text = (Path(res["report_dir"]) / "bericht.md").read_text(encoding="utf-8")
    assert f"**Kalibrierung steht aus**: {pending}." in section(main_text, 10)
    checks = table_of(section(main_text, 3), "Prüfung", "Zustand")
    assert row(checks, verdict.LABELS["calibration"])[1] == "nicht auswertbar"
    assert [row(checks, verdict.LABELS[k])[1] for k in verdict.CHAIN] == \
        [verdict.STATE_LABELS[s["analysis"]["chain"][k]] for k in verdict.CHAIN]
    states = row(table_of(section(main_text, 4), "Variante", "Lesart"), "Hauptanalyse")[3:]
    assert states == [verdict.STATE_LABELS[s["analysis"]["conditions"][c]] for c in verdict.CONDITIONS]
    assert set(states) != {"erfüllt"}          # 12 documents and 200 repetitions establish nothing

    # missing: the check is missing in the chain, named under problems
    (RunPaths.make(tmp_path, "calib").report_dir / "calibration.json").unlink()
    res = report.run_report(main, tmp_path)
    s = read(Path(res["report_dir"]) / "summary.json")
    assert s["analysis"]["chain"]["calibration"] == "na"
    assert "runs/calib/report/calibration.json fehlt: die Kalibrierung fehlt in der Messkette." in s["problems"]
    main_text = (Path(res["report_dir"]) / "bericht.md").read_text(encoding="utf-8")
    assert "nicht gelaufen: `report/calibration.json` des Experiments `calib` fehlt" in section(main_text, 10)


def test_a_calibration_against_another_reference_is_not_checked(tmp_path):
    other = {**gates.TABLE7, "KN": 0.007}
    cal = TC.syn_cfg("calib", seeds=(0,), only_cap=True, reference=other, pilot=PilotCfg(seed=100, steps=10))
    syn = TC.Synthetic(tmp_path, cal, TC.planted_truth())
    syn.write_run("A1", 0)
    syn.write_baselines()
    out = report.run_report(cal, tmp_path)
    cj = read(Path(out["report_dir"]) / "calibration.json")
    assert cj["passed"] is None and cj["pending"] == [] and "ist nicht Tabelle 7" in cj["problems"][0]
    text = (Path(out["report_dir"]) / "bericht.md").read_text(encoding="utf-8")
    assert "**Kalibrierung nicht geprüft** (Gründe unten)." in text and "ist nicht Tabelle 7" in section(text, 10)


# =========================================================================== no torch
def test_the_report_path_does_not_import_torch(yes_world, tmp_path):
    """In a fresh interpreter: importing the module, and a whole report of the planted world from a
    config file, leave torch unloaded."""
    cfg_file = tmp_path / "syn.yaml"
    cfg_file.write_text(yaml.safe_dump(dataclasses.asdict(yes_world.cfg)))
    code = ("import sys\n"
            "import dauerfeuer.report as r\n"
            "assert 'torch' not in sys.modules, 'import'\n"
            "from dauerfeuer.config import load_config\n"
            f"out = r.run_report(load_config({str(cfg_file)!r}), {str(yes_world.root)!r}, force=True)\n"
            "assert out['verdict'] == 'ja', out\n"
            "print('torch' in sys.modules)\n")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300,
                          cwd=Path(report.__file__).parents[1])
    assert done.returncode == 0, done.stderr[-3000:]
    assert done.stdout.strip() == "False"


# =========================================================================== end to end
@pytest.mark.slow
@pytest.mark.parametrize("arch", ["neox", "qwen"])
def test_the_files_of_the_real_stages_load(tmp_path, arch, tiny_neox, tiny_qwen, fixed_code_hash):
    """Train a few steps, evaluate, decompose, paircheck and compare on the tiny model, then
    report: every file of the real stages loads (no input problem of the rule), and the bundle
    holds what those files say, read here without the loader."""
    from conftest import make_session, tiny_cfg

    from dauerfeuer import decompose, evaluate, paircheck, subspace, train
    from dauerfeuer.session import provenance
    from dauerfeuer.utils import write_json

    cfg = tiny_cfg(name="e2e", seeds=(0, 1))
    cfg.design = DesignCfg(cap="A1", budget="A2", budget_dense_start="A2dense", bias="A3", path={2: "A4r2"},
                           capacity={2: "K2"}, linear="LIN")
    cfg.validate()
    sess = make_session(tmp_path, arch=arch, cfg=cfg, model=tiny_neox if arch == "neox" else tiny_qwen)
    ids = sess.pool.eval_windows(0, n_docs=min(2, sess.pool.n_docs))   # the self-check of open_session
    write_json(sess.paths.selfcheck_json, {**sess.adapter.self_check(sess.model, ids), "provenance": provenance()})
    train.run_training(sess)
    evaluate.run_evaluation(sess)
    decompose.run_decomposition(sess)
    paircheck.run_paircheck(sess)
    subspace.run_comparison(sess)
    out = report.run_report(cfg, tmp_path)
    rdir = Path(out["report_dir"])
    s = read(rdir / "summary.json")
    res = s["analysis"]
    assert res["input_problems"] == [], res["input_problems"]
    # the tiny pool records no content hash, copy check or format: the data check fails for that
    # alone; four logged steps leave the windows of the training gap empty
    assert s["tables"]["data_check"]["ok"] is False
    assert s["tables"]["data_check"]["reasons"] and all("Pool" in r for r in s["tables"]["data_check"]["reasons"])
    assert all(p.startswith(("Datenprüfung:", "Lücke im Trainingsziel: Seed 0 hat im Fenster 70% bis 75%"))
               for p in s["problems"]), s["problems"]
    assert res["chain"]["data"] == "fail" and res["chain"]["calibration"] == "na"
    for key in ("adapter", "known_answer_identity", "credit_arithmetic", "completeness"):
        assert res["chain"][key] == "pass", key
    assert out["verdict"] == "nicht_entscheidbar"
    # the training logs carry what the gap needs: every step of both arms with both losses
    for seed in cfg.seeds:
        for arm in ("A1", "A2"):
            lines = sess.paths.train_log(seed, cfg.arm(arm).phase).read_text().splitlines()
            recs = [r for r in map(json.loads, lines) if r.get("arm") == arm]
            assert sorted(r["step"] for r in recs) == list(range(cfg.train.max_steps)), (seed, arm)
            assert all(math.isfinite(r["loss_pattern"]) and math.isfinite(r["loss_output"]) for r in recs)
            assert read(sess.paths.arm_meta(seed, arm))["steps"] == cfg.train.max_steps
    # the bundle against the files, read here directly
    col = collect.collect(cfg, tmp_path)
    b = col["bundle"]
    assert sorted(b["arms"]) == sorted(a.name for a in cfg.arms)
    for arm, entry in b["arms"].items():
        for i, seed in enumerate(entry["seeds"]):
            fid = read(sess.paths.eval_json(seed, arm))["fidelity"]["0"]
            assert np.mean(entry["kl"]["primary"]["KN"][i]) == pytest.approx(fid["kl_next"], rel=1e-5)
            assert np.mean(entry["kl"]["primary"]["KA"][i]) == pytest.approx(fid["kl_attn"], rel=1e-5)
            assert entry["objective"][i] == pytest.approx(read(sess.paths.arm_meta(seed, arm))["heldout_loss"], rel=1e-12)
    for arm in ("A2", "A2dense"):
        for i, seed in enumerate(b["arms"][arm]["seeds"]):
            blocks = read(sess.paths.decompose_json(seed, arm))["blocks"]
            for name, blk in b["blocks"][arm].items():
                assert list(blk["n_dense"][i]) == [blocks[name][side]["n_dense"] for side in collect.SIDES], (arm, name)
    sc = read(sess.paths.selfcheck_json)
    assert b["chain"]["adapter_rel_err"] == max(sc["rel_err_attn_out"], sc["rel_err_hook"])
    assert b["chain"]["adapter_kl"] == sc["kl_native_vs_rehooked"]
    pairs = {"0-1"}
    assert set(b["subspace"]["block"]) == pairs and set(b["subspace"]["path"]) == {0, 2}
    assert all(len(v) == b["design"]["n_nb_f"] for v in b["subspace"]["neighbors"].values())
    assert all(e["used"] for e in col["tables"]["subspace"])
    # the dense credit of the capped arms: credit on neurons with offset-0 rate >= eval.dense_primary
    # over all strong links, from the evaluation NPZ
    tau = cfg.eval.dense_primary
    assert sorted(b["chain"]["cap"]) == ["A1", "A3", "A4r2", "K2"]
    for arm, entry in b["chain"]["cap"].items():
        for i, seed in enumerate(b["arms"][arm]["seeds"]):
            with np.load(sess.paths.eval_npz(seed, arm)) as z:
                total = int(z["n_links_doc_head"].astype(np.int64).sum())
                want = [float((z[f"credit_{s}_doc"].astype(np.float64)
                               * (z[f"rate_{s}"][0].astype(np.float64) >= tau)).sum()) / total for s in collect.SIDES]
            np.testing.assert_allclose(entry["dense_credit"][i], want, rtol=1e-12)
    # the parity of the budget arms against their source: active neurons per token on the held-out
    # stream from meta.json, which the stream rates of the evaluation NPZ (another stage, the same
    # stream) confirm; the largest head rate over its budget; the summed offset-0 rates
    for arm in ("A2", "A2dense"):
        source, par = cfg.arm(arm).budget_from, b["chain"]["budget"][arm]
        for i, seed in enumerate(b["arms"][arm]["seeds"]):
            meta, src_meta = read(sess.paths.arm_meta(seed, arm)), read(sess.paths.arm_meta(seed, source))
            with np.load(sess.paths.eval_npz(seed, arm)) as z, np.load(sess.paths.eval_npz(seed, source)) as zs:
                for j, side in enumerate(collect.SIDES):
                    r, rs = meta["heldout_rates"][side], src_meta["heldout_rates"][side]
                    stream = r["rate_mean"] * r["n_neurons"] / (rs["rate_mean"] * rs["n_neurons"])
                    assert par["active_ratio_stream"][i, j] == pytest.approx(stream, rel=1e-12)
                    assert stream == pytest.approx(z[f"rate_{side}_stream"].astype(np.float64).sum()
                                                   / zs[f"rate_{side}_stream"].astype(np.float64).sum(), rel=1e-4)
                    heads = [h / t for h, t in zip(r["rate_head"], meta["budget"][side]["target"], strict=True)]
                    assert par["head_ratio_max"][i, j] == pytest.approx(max(heads), rel=1e-12)
                    assert par["active_ratio_eval"][i, j] == pytest.approx(
                        z[f"rate_{side}"][0].astype(np.float64).sum() / zs[f"rate_{side}"][0].astype(np.float64).sum(),
                        rel=1e-12)
    text = (rdir / "bericht.md").read_text(encoding="utf-8")
    sections_in_order(text)
    assert "**Urteil: nicht entscheidbar**" in text
    assert report.run_report(cfg, tmp_path) == {**out, "skipped": True}
