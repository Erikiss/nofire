"""Tests of ``dauerfeuer/report.py``.

Known answers come from three places: the planted worlds of ``tests/test_collect.py`` (result
files written from a known bundle, ``Synthetic``), recomputation by hand (the seed criterion,
the code hash, the calibration values), and the files of the real stages run end to end on the
tiny random models of ``tests/conftest.py`` (both architectures), whose JSON files are read here
independently of the loader.
"""

from __future__ import annotations

import ast
import copy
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
import test_endpoints_e1_e2_e4 as E
import test_endpoints_robust as R
import test_endpoints_rule_variants_gates as T
from dauerfeuer import collect, endpoints, gates, pins, report, verdict
from dauerfeuer.config import RULE_VALUES, DesignCfg, PilotCfg, RuleCfg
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
    assert report.meaning("cap5:DC_k") == ("E1: Kreditanteil der dichten Neuronen an den starken Links mit positiver "
                                           "Masse, Key-Seite")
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
    assert len(english) >= 11 and "A2dense does not hold budget parity" in english
    for text in english:
        assert "Wortlaut des Regelcodes" not in report.rule_text(text), text
    # the one reason of the neighbours that names what is missing (an f-string, not among the above)
    assert report.rule_text("the neighbour draws per query head are missing or not in the planned form "
                            "(covered, ka_dense_head)") == \
        "die Nachbarziehungen je Query-Head fehlen oder haben nicht die geplante Form (covered, ka_dense_head)"
    assert report.rule_text("no subspace comparison") == "kein Vergleich der Funktion über Seeds"
    assert report.rule_text("fewer than half of the planned draws count") == \
        "weniger als die Hälfte der geplanten Ziehungen zählt"
    assert report.rule_text("A2dense does not hold budget parity") == \
        "A2dense hält die Budget-Parität nicht ein: die Variante gilt als gelaufen, ohne zu widersprechen"
    # wave 2c: why the neighbour control of a seed is not used
    assert report.rule_text("the neighbour control of a seed with a dense block is not used: the strong links of its "
                            "evaluation are not those of baselines.json") == \
        ("die Nachbarkontrolle eines Seeds mit dichtem Block wird nicht verwendet: die starken Links seiner Auswertung "
         "sind nicht die von baselines.json")
    assert report.rule_text("whether the neighbour control of every seed with a dense block may be used is unknown "
                            "(links_differ is not in the planned form)") == \
        ("ob die Nachbarkontrolle jedes Seeds mit dichtem Block verwendet werden darf, ist unbekannt (links_differ hat "
         "nicht die geplante Form)")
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


def test_the_share_of_the_neighbour_draws_is_named_by_what_it_counts(yes_world):
    """Section 6, "Nachbarn": a draw counts when its residual damage ρ_KA (what is left of the
    neighbours' damage after their replacement) is at most that of the dense blocks in the same
    heads, ρ_D: then the neighbours are at least as replaceable as the dense neurons.  The report
    names the share so, not "höchstens so gut wie die dichten Blöcke" (the opposite reading).
    In the planted "Ja" no draw does (the shares are 0), and every planted draw counts."""
    text = section(yes_world.text, 6)
    nb = yes_world.summary["analysis"]["main"]["few_components"]["neighbors"]
    assert (nb["pooled_share"], nb["worst_seed_share"], nb["specific"]) == (0.0, 0.0, True)
    assert ("Anteil mit Restschaden ρ_KA höchstens so groß wie der der dichten Blöcke in denselben Heads (Nachbarn "
            "mindestens so gut ersetzbar): gepoolt 0, schlechtester Seed 0;") in text
    assert "höchstens so gut" not in yes_world.text
    rows = table_of(text, "Seed", "gezählte Ziehungen", "mit Restschaden ρ_KA höchstens so groß wie der der dichten "
                    "Blöcke", "Anteil", "ρ_D der dichten Blöcke (Mittel über die gezählten Ziehungen)")
    assert [r[:4] for r in rows] == [[str(s), str(T.N_DRAWS), "0", "0"] for s in (0, 1, 2)]


def test_the_report_says_which_neighbour_draws_count(yes_world):
    """Section 6, "Nachbarn" (wave 2c): a draw counts when its removal raises the attention KL by
    more than 0.1 % of KA(A2), the removal of the dense blocks in the same heads as well (measured
    as for the draw), and both residuals at c(σ) are known.  The report says so next to the counts;
    in the planted "Ja" no seed's neighbour control is set aside."""
    text = section(yes_world.text, 6)
    assert ("Eine Ziehung zählt, wenn ihr Entfernen die Attention-KL um mehr als 0,1 % von KA(A2) erhöht (Mittel über "
            "Seeds und Dokumente), wenn auch das Entfernen der dichten Blöcke in denselben Heads die Attention-KL um "
            "mehr als 0,1 % von KA(A2) erhöht, gemessen wie bei der Ziehung (bei einem kleineren Schaden wäre ihr "
            "Restschaden ein Verhältnis aus Rauschen), und wenn der Restschaden der Ziehung und der der dichten Blöcke "
            "bei c(σ) bekannt sind.") in text
    # section 6, as the lead made it precise: both removals are signed sums over the draw's covered heads over Hq
    assert ("bei c(σ) bekannt sind. Gemessen wird beides als Summe der Änderungen der Attention-KL je Head über die "
            "gedeckten Heads der Ziehung, mit Vorzeichen, geteilt durch die Zahl aller Heads der Schicht.") in text
    assert yes_world.summary["analysis"]["main"]["few_components"]["neighbors"]["links_differ"] == [False] * 3
    assert "Nachbarkontrolle" not in yes_world.text


def test_the_neighbour_control_of_a_budget_run_with_other_strong_links_is_named_as_not_used(tmp_path):
    """Wave 2c: A2 seed 1 evaluated on other strong links than baselines.json, in the planted "Ja"
    world.  Section 6 gives the German reason why the specificity is not testable and names the
    seed whose neighbour control is not used; section 5 shows the neighbour values of F of the
    pairs with seed 1 without value ("–"), those of 0-2 with theirs; the table of F names its
    neighbour records as not used and why; section 11 names collect's problem (with the neighbour
    control) and the rule code's."""
    cfg = TC.syn_cfg(n_docs=200)
    cfg.eval.bootstrap_reps, cfg.eval.bootstrap_reps_median = 4000, 500
    syn = TC.Synthetic(tmp_path, cfg, TC.planted_truth(n_docs=200)).write()
    TC.record(syn, syn.paths.eval_json(1, "A2"), links_sha256="d" * 64)
    out = report.run_report(cfg, tmp_path)
    text = (Path(out["report_dir"]) / "bericht.md").read_text(encoding="utf-8")
    nb = read(Path(out["report_dir"]) / "summary.json")["analysis"]["main"]["few_components"]["neighbors"]
    assert nb["links_differ"] == [False, True, False] and nb["testable"] is False
    six = section(text, 6)
    assert ("prüfbar: nein, Grund: die Nachbarkontrolle eines Seeds mit dichtem Block wird nicht verwendet: die starken "
            "Links seiner Auswertung sind nicht die von baselines.json;") in six
    assert ("Nicht verwendet ist die Nachbarkontrolle der Seeds [1]: die starken Links ihrer Auswertung sind nicht die "
            "von baselines.json, und ihre Nachbarziehungen sind passend zum Kredit dieser Links gezogen. Ihre "
            "Nachbarziehungen, Anteile ohne Vergleichsmenge und Nachbarwerte von F gelten als unbekannt.") in six
    rows = table_of(section(text, 5), "Vergleich", "Paar", "F", "Intervall")
    for pair in ("0-1", "1-2"):
        for label in ("Nachbarn", "Block, dieselben Heads"):
            assert row(rows, f"`neighbors` ({label})", pair)[2] == "[" + "; ".join(["–"] * 10) + "]"
    assert "–" not in row(rows, "`neighbors` (Nachbarn)", "0-2")[2]
    f_rows = table_of(section(text, 9), "Vergleich", "Rang", "Ziehung", "a", "b", "F", "F früh", "F spät", "verwendet")
    nb_rows = [r for r in f_rows if r[0] == "`neighbors`"]
    assert len(nb_rows) == 30
    for r in nb_rows:
        with_1 = "`A2` 1" in (r[3], r[4])
        assert r[8] == ("nein: " + collect.NB_LINKS_REASON if with_1 else "ja"), r
    assert sum(r[8] != "ja" for r in nb_rows) == 20
    missing = section(text, 11)
    assert ("- A2, Seed 1: die Auswertung wurde auf anderen starken Links gerechnet als baselines.json (links_sha256)"
            + TC.NB_LINKS_TAIL) in missing
    assert ("- neighbors: the strong links of the evaluation of the seeds [1] are not those of baselines.json "
            "(links_differ); their neighbour control is not used: every neighbour quantity of these seeds and every "
            "neighbour value of F with them is unknown") in missing


def test_the_neighbour_section_names_each_seed_by_the_rule_result_not_by_the_listing_of_the_bundle():
    """Review of wave 2c (RA-R1): the per-seed lists of the rule code's neighbour result are in the
    order of the bundle's seeds whatever order the results of the budget arm list theirs in (prepare
    puts every arm into the bundle's order), and the result names them (``seeds``,
    ``per_seed[i]["seed"]``).  A2 lists its seeds as 2, 0, 1, its neighbour arrays differ by seed and
    seed 1 is evaluated on other strong links than baselines.json: section 6 names seed 1 as not
    used and gives each seed its own counts, the text of the same bundle in the bundle's order."""
    plant = R._per_seed_neighbours([False, True, False])
    listed_raw = T.make_bundle(mutate=R._all(plant, R._list_seeds_as("A2", [2, 0, 1])))
    assert listed_raw["arms"]["A2"]["seeds"] == [2, 0, 1]
    assert listed_raw["neighbors"]["links_differ"].tolist() == [False, False, True]
    canonical, listed = T.analyse(T.make_bundle(mutate=plant)), T.analyse(listed_raw)
    col = {"tables": {"neighbors": {}}}
    text = "\n".join(report._neighbors(listed, col))
    assert text == "\n".join(report._neighbors(canonical, col))
    assert ("Nicht verwendet ist die Nachbarkontrolle der Seeds [1]: die starken Links ihrer Auswertung sind nicht die "
            "von baselines.json") in text
    assert "Anteil ohne Vergleichsmenge je Seed [0; 1; 2]: " in text
    nb = canonical["main"]["few_components"]["neighbors"]
    assert nb["seeds"] == [0, 1, 2] and [p["seed"] for p in nb["per_seed"]] == [0, 1, 2]
    counts = table_of(text, "Seed", "gezählte Ziehungen")
    assert [r[:2] for r in counts] == [[str(p["seed"]), str(p["counting"])] for p in nb["per_seed"]]
    assert [r[1] for r in counts] == [str(T.N_DRAWS), "0", str(T.N_DRAWS)]


def test_the_neighbour_section_of_seeds_that_are_not_positions_says_which_seed_is_not_used(tmp_path):
    """Review of wave 2c (RA-R1, RA-R2): the planted "Ja" world with the seeds 3, 5 and 7, A2 seed 5
    evaluated on other strong links than baselines.json.  Section 6 names seed 5 as the seed whose
    neighbour control is not used, gives each seed its row of counted draws (seed 5: none) and names
    the per-seed lists by their seeds; the table of the decomposition's summary shows the shares of
    seed 5 as read and marks them as not used, and why, those of 3 and 7 as used."""
    cfg = TC.syn_cfg(n_docs=200, seeds=(3, 5, 7))
    cfg.eval.bootstrap_reps, cfg.eval.bootstrap_reps_median = 4000, 500
    syn = TC.Synthetic(tmp_path, cfg, TC.planted_truth(n_docs=200, seeds=(3, 5, 7)), swap_pairs=("3-7",)).write()
    TC.record(syn, syn.paths.eval_json(5, "A2"), links_sha256="d" * 64)
    out = report.run_report(cfg, tmp_path)
    six = section((Path(out["report_dir"]) / "bericht.md").read_text(encoding="utf-8"), 6)
    assert ("Nicht verwendet ist die Nachbarkontrolle der Seeds [5]: die starken Links ihrer Auswertung sind nicht die "
            "von baselines.json") in six
    assert "Anteil ohne Vergleichsmenge je Seed [3; 5; 7]: " in six
    counts = table_of(six, "Seed", "gezählte Ziehungen")
    assert [r[:2] for r in counts] == [["3", str(T.N_DRAWS)], ["5", "0"], ["7", str(T.N_DRAWS)]]
    shares = table_of(six, "Seed", "`n_draws`", "`target_ratio`", "`uncovered_share`", "`uncovered_damage_share`")
    assert [[r[0], r[3], r[4], r[-1]] for r in shares] == [
        ["3", "0", "0", "ja"], ["5", "0,01", "0,03", "nein: " + collect.NB_LINKS_REASON], ["7", "0,02", "0,05", "ja"]]
    assert ("„verwendet“: ob die Nachbarziehungen und Anteile des Seeds in die Regel eingehen, sonst warum "
            "nicht):") in six


def test_naming_every_seed_of_the_config_is_the_full_report(yes_world):
    # section 13 reports a subset apart; every seed of the config, in any order, is no subset
    w = yes_world
    assert report.run_report(w.cfg, w.root, seeds=[2, 0, 1]) == {**w.out, "skipped": True}
    assert sorted(p.name for p in w.rdir.iterdir()) == ["bericht.md", "summary.json"]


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
    # dense blocks in the same heads), with rho_D of the dense blocks, and the decomposition's planted
    # shares of credit and damage without comparison set, its blocks without one and its credit ratio
    nb = res["main"]["few_components"]["neighbors"]
    assert nb["specific"] is True and nb["n_counting"] == 3 * T.N_DRAWS
    counts = table_of(section(text, 6), "Seed", "gezählte Ziehungen")
    for p in nb["per_seed"]:
        assert row(counts, str(p["seed_index"])) == [str(p["seed_index"]), str(T.N_DRAWS), "0", "0",
                                                       report.fmt(p["rho_dense_mean"])]
    shares = table_of(section(text, 6), "Seed", "`n_draws`", "`target_ratio`", "`uncovered_share`",
                      "`uncovered_damage_share`", "`uncovered_blocks`")
    assert [row(shares, str(seed))[3:6] for seed in (0, 1, 2)] == [
        ["0", "0", "q: []; k: []"], ["0,01", "0,03", "q: []; k: []"], ["0,02", "0,05", "q: []; k: [1]"]]
    assert [row(shares, str(seed))[8] for seed in (0, 1, 2)] == ["0,9", "0,91", "0,92"]       # credit_ratio_mean
    assert "am Schaden S_KA(nichts) [0; 0,03; 0,05]" in section(text, 6)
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
    # every run writes meta and evaluation, the budget arms their decompositions, and baselines,
    # comparison and the self-check of the adapter (a stamped file of the data check)
    runs = sum(len(cfg.arm_seeds(a.name)) for a in cfg.arms)
    assert n == 2 * runs + sum(len(cfg.arm_seeds(a)) for a in TC.BUDGET_ARMS) + 3
    head = section("\n" + (Path(out["report_dir"]) / "bericht.md").read_text(encoding="utf-8"), 1)
    assert (f"- Code: **Ergebnisse aus 2 verschiedenen Commits gemischt**: `{TC.GIT}`, `fedcba98+dirty` (mindestens "
            "eine Datei aus einem Arbeitsbaum mit nicht festgeschriebenen Änderungen)") in head
    assert f"- Code: für 1 von {n} Ergebnisdatei(en) ist der Commit unbekannt" in head
    assert f"- Ergebnisdateien: {n}, geschrieben 2026-11-30T23:59:59Z bis 2026-12-03T08:00:00Z (UTC)" in head


# =========================================================================== the kind of experiment
@pytest.mark.parametrize("kind, heading, sentence, plan", [
    ("main_grid", "## 2. Urteil", None,
     "Kürzungen aus der Konfiguration gelesen: ja; 5 %-Paar mit einem Seed: nein; gekürzte Ränge: []; nicht erlaubte "
     "Kürzungen: [„A1c5 (alt_cap) ist für die Seeds [0] geplant, nicht für jeden Seed [0, 1, 2]; Abschnitt 12 kürzt "
     "diesen Arm nie“; „A2c5 (alt_budget) ist für die Seeds [0] geplant, nicht für jeden Seed [0, 1, 2]; Abschnitt 12 "
     "kürzt diesen Arm nie“]; geplant, aber ohne Ergebnis: []."),
    ("exploratory", "## 2. Urteil (Explorativ (Abschnitt 9): kein Urteil im Sinn der Präregistrierung)",
     "Dieses Experiment ist explorativ (Abschnitt 9; design.kind exploratory): die Regel wird angewandt, ihr Ergebnis "
     "ist kein Urteil im Sinn der Präregistrierung.",
     "Kürzungen: Abschnitt 12 gilt nicht (kein Hauptraster); geplant, aber ohne Ergebnis: []."),
    ("smoke", "## 2. Urteil (Funktionstest der Regel, kein Befund)",
     "Dieses Experiment ist der Funktionstest (design.kind smoke): ein Urteil hier prüft nur, dass die Regel läuft, "
     "und ist kein Befund.",
     "Kürzungen: Abschnitt 12 gilt nicht (kein Hauptraster); geplant, aber ohne Ergebnis: []."),
    ("calibration", "## 2. Urteil (Funktionstest der Regel, kein Befund)",
     "Dieses Experiment ist die Kalibrierung (design.kind calibration), nicht das Hauptraster: ein Urteil hier prüft "
     "nur, dass die Regel läuft, und ist kein Befund.",
     "Kürzungen: Abschnitt 12 gilt nicht (kein Hauptraster); geplant, aber ohne Ergebnis: []."),
])
def test_the_verdict_is_headed_by_the_kind_of_experiment(tmp_path, kind, heading, sentence, plan):
    """Only the main grid (design.kind main_grid) has a verdict in the sense of the
    preregistration: an exploratory experiment (section 9) and the smoke test say so under the
    heading of section 2, and section 12 (the cuts of the main grid) does not apply to them; the
    calibration keeps the heading of a test of the rule.  The configuration plans the 5 % pair for
    seed 0 only: in the main grid the plan line names that as cuts section 12 does not allow (it
    never cuts the pair), and a pair on one seed of a configuration's plan is no "5 %-Paar mit
    einem Seed"."""
    cfg = TC.syn_cfg(kind=kind, arm_seeds={"A1c5": [0], "A2c5": [0]},
                     reference=dict(gates.TABLE7) if kind == "calibration" else None)
    cfg.eval.bootstrap_reps, cfg.eval.bootstrap_reps_median = 200, 100
    TC.Synthetic(tmp_path, cfg, TC.planted_truth()).write()
    out = report.run_report(cfg, tmp_path)
    s = read(Path(out["report_dir"]) / "summary.json")
    assert s["analysis"]["plan"]["main_grid"] is (kind == "main_grid")
    assert s["analysis"]["plan"]["one_seed_pair"] is False
    text = (Path(out["report_dir"]) / "bericht.md").read_text(encoding="utf-8")
    sections_in_order(text)
    verdict_section = section(text, 2)
    assert verdict_section.splitlines()[1] == heading
    if sentence is None:
        assert "Funktionstest" not in verdict_section and "Explorativ" not in verdict_section
    else:
        assert verdict_section.splitlines()[3] == sentence
    assert plan in verdict_section.splitlines()


def test_refuted_conditions_that_do_not_carry_the_verdict_are_named():
    """Rule 7(c) of the report: "nicht entscheidbar" because a variant did not run (section 7,
    rule 2) or because a cut outside section 12 stands in the configuration (section 12): the
    conditions refuted in the main analysis are named, with the sentence that they do not carry
    the verdict and why.  A "Nein" names no such sentence."""
    cfg = TC.syn_cfg()
    nein = T.run("nein")
    assert nein["verdict"] == "nein"
    refuted = [verdict.LABELS[c] for c, st in nein["conditions"].items() if st == "fail"]
    assert refuted
    assert not any(line.startswith("Widerlegt in der Hauptanalyse") for line in report._verdict(cfg, nein))
    not_run = T.run("nein_cap5_not_run")
    assert not_run["verdict"] == "nicht_entscheidbar"
    assert [verdict.LABELS[c] for c, st in not_run["conditions"].items() if st == "fail"] == refuted
    variant = ("eine Variante aus Abschnitt 6 ist nicht gelaufen, und dann ist das Urteil nicht entscheidbar (Abschnitt 7, "
               "Regel 2), auch wenn eine Bedingung widerlegt ist")
    cut = ("eine Kürzung, die Abschnitt 12 nicht erlaubt, steht in der Konfiguration, und dann ist das Urteil nicht "
           "entscheidbar (Abschnitt 12)")
    head = f"Widerlegt in der Hauptanalyse: {'; '.join(refuted)}. Diese Widerlegung trägt das Urteil nicht: "
    assert head + variant + "." in report._verdict(cfg, not_run)
    item = "K8 (capacity[8]) is not in the plan; section 12 never cuts it"
    both = endpoints.cut_not_allowed(not_run, [item])
    assert both["reasons"][0] == endpoints.CUT_NOT_ALLOWED + item
    lines = report._verdict(cfg, {**not_run, **both})
    assert head + cut + "; " + variant + "." in lines
    assert f"- {endpoints.CUT_NOT_ALLOWED}{item}" in lines


def _plan_of_the_arms_with_results(b: dict) -> None:
    """Mutation: ``design["planned"]`` names the arms that have results, each for its seeds (an arm without
    results is absent from the plan)."""
    b["design"]["planned"] = {a: list(entry["seeds"]) for a, entry in b["arms"].items()}


@pytest.mark.parametrize("intact", [True, False], ids=["chain_intact", "chain_not_intact"])
def test_refuted_conditions_are_not_named_with_a_measuring_chain_that_is_not_intact(intact):
    """Rule 7(c) of the report names the conditions refuted in the main analysis when a variant
    that did not run or a cut outside section 12 leaves the verdict open.  Rule 1 of section 7
    comes first: with a check of the measuring chain not passed, nothing is established, and no
    condition is named as refuted (the reasons say "Messkette: ...").  The planted "Nein" without
    rank 8 in the plan (a cut section 12 does not allow): with the chain intact, the line names the
    refuted conditions and the cut; with the data check failed it is absent."""
    res = T.analyse(T.make_nein(drop_ranks=(8,), mutate=T.mutations(_plan_of_the_arms_with_results,
                                                                     T.setitem("chain", "data_ok", intact))))
    items = ["A4r8 (path[8]) is not in the plan; section 12 never cuts it",
             "K8 (capacity[8]) is not in the plan; section 12 never cuts it"]
    assert res["verdict"] == "nicht_entscheidbar" and res["plan"]["not_allowed"] == items
    assert res["reasons"][0] == endpoints.CUT_NOT_ALLOWED + "; ".join(items)
    assert (res["chain"]["data"] == "pass") is intact
    assert ("Messkette: " + verdict.LABELS["data"] + " [" + verdict.STATE_LABELS["fail"] + "]" in res["reasons"]) \
        is not intact, res["reasons"]
    refuted = [verdict.LABELS[c] for c, st in res["conditions"].items() if st == "fail"]
    assert refuted == [verdict.LABELS[c] for c, st in T.run("nein")["conditions"].items() if st == "fail"] != []
    lines = report._verdict(TC.syn_cfg(), res)
    named = [line for line in lines if line.startswith("Widerlegt in der Hauptanalyse")]
    if intact:
        # without rank 8 the variant "Fenster" did not run either (it reads every rank that was not cut)
        assert res["reasons"][1:] == ["Variante nicht gelaufen: verschobene Fenster"], res["reasons"]
        assert named == [f"Widerlegt in der Hauptanalyse: {'; '.join(refuted)}. Diese Widerlegung trägt das Urteil "
                         "nicht: eine Kürzung, die Abschnitt 12 nicht erlaubt, steht in der Konfiguration, und dann ist "
                         "das Urteil nicht entscheidbar (Abschnitt 12); eine Variante aus Abschnitt 6 ist nicht "
                         "gelaufen, und dann ist das Urteil nicht entscheidbar (Abschnitt 7, Regel 2), auch wenn eine "
                         "Bedingung widerlegt ist."]
    else:
        assert named == [] and report._refuted_without_weight(res) == []


# one design for each message of endpoints.cuts_not_allowed (the syn design: path[0] = A3, seeds 0, 1, 2) and the
# German wording of the message (report.rule_text)
CUT_MESSAGES = {
    "role_never_cut": (lambda d: (d.update(linear=None), d["planned"].pop("LIN")),
                       "linear hat keinen Arm in der Konfiguration; Abschnitt 12 kürzt diese Rolle nie"),
    "rank_never_cut": (lambda d: (d["path"].pop(1), d["planned"].pop("A4r1")),
                       "path[1] hat keinen Arm in der Konfiguration; Abschnitt 12 kürzt diese Rolle nie"),
    "arm_never_cut": (lambda d: d["planned"].pop("K8"),
                      "K8 (capacity[8]) steht nicht im Plan; Abschnitt 12 kürzt diesen Arm nie"),
    "seeds_never_cut": (lambda d: d["planned"].update(K8=[0, 1]),
                        "K8 (capacity[8]) ist für die Seeds [0, 1] geplant, nicht für jeden Seed [0, 1, 2]; "
                        "Abschnitt 12 kürzt diesen Arm nie"),
    "alt_role_never_cut": (lambda d: (d.update(alt_cap=None), d["planned"].pop("A1c5")),
                           "alt_cap hat keinen Arm in der Konfiguration; Abschnitt 12 kürzt diese Rolle nie"),
    "alt_arm_never_cut": (lambda d: d["planned"].pop("A1c5"),
                          "A1c5 (alt_cap) steht nicht im Plan; Abschnitt 12 kürzt diesen Arm nie"),
    "alt_seeds_never_cut": (lambda d: d["planned"].update(A2c5=[1]),
                            "A2c5 (alt_budget) ist für die Seeds [1] geplant, nicht für jeden Seed [0, 1, 2]; "
                            "Abschnitt 12 kürzt diesen Arm nie"),
    "ranks_in_part": (lambda d: (d["path"].pop(2), d["planned"].pop("A4r2")),
                      "die Ränge 2 und 4 sind zum Teil gekürzt: ['path[2] (kein Arm)'] nicht im Plan, ['A4r4', 'K2', "
                      "'K4'] im Plan; Abschnitt 12 kürzt die vier Arme nur zusammen, die Ränge der Arme außerhalb des "
                      "Plans sind also nicht gelaufen"),
    "rank_arm_some_seeds": (lambda d: d["planned"].update(K2=[0, 1]),
                            "K2 ist für die Seeds [0, 1] geplant, nicht für jeden Seed [0, 1, 2]; Abschnitt 12 kürzt "
                            "keinen Seed dieses Arms"),
}


@pytest.mark.parametrize("name", list(CUT_MESSAGES))
def test_the_cuts_that_section_12_does_not_allow_are_shown_in_german(name):
    change, german = CUT_MESSAGES[name]
    design = collect.design_of(TC.syn_cfg())
    change(design)
    items = endpoints.cuts_not_allowed(design, [0, 1, 2])
    assert [report.rule_text(x) for x in items] == [german], items
    assert report.cut_items(items) == [f"„{german}“"]


def test_the_ranks_2_and_4_are_the_one_cut_that_section_12_allows():
    """Section 12: "Gekürzt wird ...: die Ränge 2 und 4 (A4r2, A4r4, K2, K4)", the four together and
    without any other cut; nothing to show in German."""
    design = collect.design_of(TC.syn_cfg())
    for arm in ("A4r2", "A4r4", "K2", "K4"):
        design["planned"].pop(arm)
    assert endpoints.cuts_not_allowed(design, [0, 1, 2]) == []


def test_a_cut_that_section_12_does_not_allow_is_named_in_german_in_section_2():
    """The reason "Kürzung außerhalb von Abschnitt 12: ..." and the plan line of section 2 show the
    cuts in German, each in quotes (an item holds a "; " itself); an item that the report does not
    know is quoted once, with the note that it is the rule code's wording."""
    b = T.make_bundle(drop_ranks=(8,), mutate=_plan_of_the_arms_with_results)
    res = T.analyse(b)
    assert res["plan"]["not_allowed"] == ["A4r8 (path[8]) is not in the plan; section 12 never cuts it",
                                          "K8 (capacity[8]) is not in the plan; section 12 never cuts it"]
    lines = report._verdict(TC.syn_cfg(), res)
    german = ("„A4r8 (path[8]) steht nicht im Plan; Abschnitt 12 kürzt diesen Arm nie“; „K8 (capacity[8]) steht nicht "
              "im Plan; Abschnitt 12 kürzt diesen Arm nie“")
    assert lines[lines.index("Gründe:") + 2] == f"- {endpoints.CUT_NOT_ALLOWED}{german}"
    plan = [line for line in lines if line.startswith("Kürzungen aus der Konfiguration gelesen: ja;")]
    assert len(plan) == 1 and f"; nicht erlaubte Kürzungen: [{german}]; " in plan[0], plan
    assert not any("section 12" in line or "Wortlaut des Regelcodes" in line for line in lines), lines
    unknown = {**res, "plan": {**res["plan"], "not_allowed": ["something new"]},
               "reasons": [endpoints.CUT_NOT_ALLOWED + "something new", *res["reasons"][1:]]}
    lines = report._verdict(TC.syn_cfg(), unknown)
    assert f"- {endpoints.CUT_NOT_ALLOWED}„something new“ (Wortlaut des Regelcodes)" in lines


# =========================================================================== wave 2b tables
def test_pair_check_links_without_mass_and_the_problems_of_collect_are_shown(tmp_path):
    """The planted pair check (9 links, 6 classified; the chance value given the query side,
    mean 0.35 of the classified links' 0.1 .. 0.6, first, the value under independence 0.05 next
    to it; 1 link without pair, 2 self-links, no silent key; links per head [4, 5]), the planted
    links without positive mass per run and side (``no_mass``), and collect's problems about the
    code and the strong links in section 11."""
    cfg = TC.syn_cfg()
    cfg.eval.bootstrap_reps, cfg.eval.bootstrap_reps_median = 200, 100
    syn = TC.Synthetic(tmp_path, cfg, TC.planted_truth()).write()
    TC.record(syn, syn.paths.eval_json(2, "K1"), code_sha256={**TC.CODE, "dauerfeuer.evaluate": "3" * 64})
    TC.record(syn, syn.paths.eval_json(1, "A3"), links_sha256="d" * 64)
    out = report.run_report(cfg, tmp_path)
    text = (Path(out["report_dir"]) / "bericht.md").read_text(encoding="utf-8")
    pairs = table_of(section(text, 6), "Arm", "Seed", "untersuchte Links", "klassifiziert",
                     "Zufallswert gegeben die Query-Seite", "Zufallswert bei Unabhängigkeit")
    assert len(pairs) == 6
    for arm in ("A1", "A2"):
        for seed in (0, 1, 2):
            assert row(pairs, f"`{arm}`", str(seed))[2:10] == [
                "9", "6", report.fmt(np.mean([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])), "0,05", "0,5",
                "ohne Paar 1; Selbst-Link 2; Key stumm 0", "[4; 5]", "[3; 3]"]
    credit = table_of(section(text, 8), "Arm", "Seed", "Parameter")
    for arm in ("A1", "A2", "K1"):
        for seed in (0, 1, 2):
            want = TC.no_mass(seed, cfg.data.eval_docs).sum(axis=1)
            assert row(credit, f"`{arm}`", str(seed))[8:10] == [str(int(want[0])), str(int(want[1]))], (arm, seed)
    assert row(credit, "`A3`", "1")[6:8] == ["unbekannt", "unbekannt"]          # links not those of the baselines
    missing = section(text, 11)
    assert ("- A3, Seed 1: die Auswertung wurde auf anderen starken Links gerechnet als baselines.json (links_sha256); "
            "dichter Kredit, Nenner von DC und Link-Datensätze dieses Laufs werden nicht verwendet.") in missing
    assert "- Die Ergebnisdateien wurden mit verschiedenem Code berechnet (code_sha256): dauerfeuer.evaluate: " in missing
    assert "333333333333 in runs/syn/seed2/eval/K1.json. Die Werte werden trotzdem verwendet." in missing


# =========================================================================== a subset of the seeds
def test_a_subset_of_the_seeds_is_reported_apart(tmp_path):
    """An interim report on the seeds that ran first, which is no finding (the staged evaluation
    of the seeds is no alternative of the preregistration any more).  Five seeds are planned and
    the planted "Ja" world has results for 0, 1 and 2: the full report cannot decide (every arm
    misses two of its planned seeds); the report on the subset 0, 1, 2 is the planted verdict,
    written apart (report/seeds_0_1_2), recording its seeds and saying in its head that it is an
    interim report and no finding, without referring to section 13; the full report is left as
    it is."""
    cfg = TC.syn_cfg(n_docs=200, seeds=(0, 1, 2, 3, 4))
    cfg.eval.bootstrap_reps, cfg.eval.bootstrap_reps_median = 4000, 500
    TC.Synthetic(tmp_path, cfg, TC.planted_truth(n_docs=200)).write()
    full = report.run_report(cfg, tmp_path)
    assert full["verdict"] == "nicht_entscheidbar" and full["report_dir"] == str(RunPaths.make(tmp_path, "syn").report_dir)
    s_full = read(Path(full["report_dir"]) / "summary.json")
    assert s_full["seeds"] == [0, 1, 2, 3, 4]
    # an arm without results for all of its planned seeds did not run (section 4)
    assert s_full["analysis"]["chain"]["completeness"] == "fail"
    assert s_full["analysis"]["chain_details"]["completeness"]["missing"] == ["A1 did not run", "A2 did not run"]
    before = {p.name: p.read_bytes() for p in Path(full["report_dir"]).iterdir() if p.is_file()}
    sub = report.run_report(cfg, tmp_path, seeds=[2, 0, 1])
    rdir = Path(sub["report_dir"])
    assert rdir == RunPaths.make(tmp_path, "syn").report_dir / "seeds_0_1_2"
    assert (sub["verdict"], sub["n_problems"], sub["skipped"]) == ("ja", 0, False)
    s = read(rdir / "summary.json")
    assert s["seeds"] == [0, 1, 2] and s["analysis"]["verdict"] == "ja"
    assert s["config_sha256"] == collect.config_sha256(cfg)               # the stamps of the full config
    assert s["analysis"] == collect.jsonable(endpoints.analyse(
        collect.collect(cfg, tmp_path, seeds=[0, 1, 2])["bundle"], reps=4000, reps_median=500,
        boot_seed=cfg.eval.bootstrap_seed))
    text = (rdir / "bericht.md").read_text(encoding="utf-8")
    sections_in_order(text)
    assert text.startswith("# Bericht: syn (Seeds 0, 1, 2)\n")
    seeds_line = [line for line in section("\n" + text, 1).splitlines() if line.startswith("- Seeds:")]
    assert seeds_line == ["- Seeds: **Zwischenstand: nur die Seeds 0, 1, 2; kein Befund.** Der Befund ist der Bericht "
                          "über alle geplanten Seeds in `report/`. (Geplant sind die Seeds 0, 1, 2, 3, 4.)"]
    assert "Abschnitt 13" not in seeds_line[0]
    assert "**Urteil: Ja**" in text
    assert {p.name: p.read_bytes() for p in Path(full["report_dir"]).iterdir() if p.is_file()} == before
    assert report.run_report(cfg, tmp_path, seeds=[0, 1, 2]) == {**sub, "skipped": True}


def test_the_5_percent_pair_on_a_seed_outside_the_subset_is_a_cut_that_section_12_does_not_allow(tmp_path):
    """Section 12 never cuts A1c5 and A2c5 ("Nie gekürzt werden ... A1c5 und A2c5"), and a cut
    stands in the configuration.  Five seeds are planned, the 5 % pair on seed 3 only, and the
    planted "Ja" world has results for the seeds 0, 1 and 2.  The report on that subset judges
    section 12 by the plan of the whole configuration: a cut outside section 12, named in German.
    In the subset the pair is not planned, so the variant "Deckel 5 %" did not run as well."""
    cfg = TC.syn_cfg(n_docs=200, seeds=(0, 1, 2, 3, 4), arm_seeds={"A1c5": [3], "A2c5": [3]})
    cfg.eval.bootstrap_reps, cfg.eval.bootstrap_reps_median = 4000, 500
    items = TC.pair_cut([3], [0, 1, 2, 3, 4])
    assert endpoints.cuts_not_allowed(collect.design_of(cfg), [0, 1, 2, 3, 4]) == items
    TC.Synthetic(tmp_path, cfg, TC.planted_truth(n_docs=200)).write()
    sub = report.run_report(cfg, tmp_path, seeds=[0, 1, 2])
    res = read(Path(sub["report_dir"]) / "summary.json")["analysis"]
    assert (res["plan"]["main_grid"], res["plan"]["not_allowed"], res["plan"]["one_seed_pair"]) == (True, items, False)
    assert [v for v, e in res["variants"].items() if not e["ran"]] == ["cap5"]
    assert res["verdict"] == "nicht_entscheidbar"
    assert res["reasons"][0] == endpoints.CUT_NOT_ALLOWED + "; ".join(items)
    assert "Variante nicht gelaufen: Deckel 5 %" in res["reasons"]
    text = (Path(sub["report_dir"]) / "bericht.md").read_text(encoding="utf-8")
    german = "; ".join(f"„{report.rule_text(x)}“" for x in items)
    verdict_section = section(text, 2)
    assert f"- {endpoints.CUT_NOT_ALLOWED}{german}" in verdict_section
    assert f"; nicht erlaubte Kürzungen: [{german}]; " in verdict_section and "section 12" not in verdict_section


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
    assert cfg.design.kind == "exploratory"
    assert "## 2. Urteil (Explorativ (Abschnitt 9): kein Urteil im Sinn der Präregistrierung)" in text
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
    """The calibration's report (section 10) is written by its own report and read by the main
    grid's, which started after it: every meta.json of the main grid records its fingerprint
    (``calibration_sha256``).  A calibration redone later (pending, then missing) is no longer
    the one the main grid started with."""
    truth = TC.planted_truth()
    main = TC.syn_cfg()
    main.eval.bootstrap_reps, main.eval.bootstrap_reps_median = 200, 100
    cal = TC.syn_cfg("calib", seeds=(0,), only_cap=True, reference=dict(gates.TABLE7),
                     pilot=PilotCfg(seed=100, steps=10))
    syn = TC.Synthetic(tmp_path, cal, truth)
    syn.write_run("A1", 0)
    syn.write_baselines()
    syn.write_selfcheck()
    choice_path = RunPaths.make(tmp_path, "calib").pilot_choice_json
    _put(choice_path, _pilot_choice())

    out = report.run_report(cal, tmp_path)
    # the main grid trains after the calibration: its runs record the fingerprint of this report
    started = TC.Synthetic(tmp_path, main, truth).write(calibration=False)
    assert started.cal_fp == pins.calibration_fingerprint(read(Path(out["report_dir"]) / "calibration.json"))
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
                            "scale": True}
    assert cj["pilot_cap_held"] is True
    assert (cj["experiment"], cj["arm"], cj["seed"]) == ("calib", "A1", 0)
    assert cj["reported"] == {"strong_links_per_24_docs": 24.0, "pair_share_ratio": 0.4, "pair_share_median": 0.3}
    text = (Path(out["report_dir"]) / "bericht.md").read_text(encoding="utf-8")
    sections_in_order(text)
    assert "## 2. Urteil (Funktionstest der Regel, kein Befund)" in text
    assert "Kalibrierung bestanden: ja; außerhalb eines Faktors 3: nein." in text
    # section 10: "der Deckel hält" of the calibration is the dense credit alone; the share of neurons over
    # 1.15 times the cap and whether the calibration's pilot found a holding setting are reported only
    assert (f"„Der Deckel hält“ heißt für die Kalibrierung: dichte Neuronen tragen je Seite höchstens 0,01 des Credits; "
            f"gemessen (Query; Key) {report.fmt(cj['values_read']['dense_credit'])}. Berichtet, entscheidet nicht: Anteil "
            f"der Neuronen über dem 1,15-Fachen des Deckels (Query; Key) {report.fmt(cj['values_read']['frac_over'])}.") \
        in section(text, 10).splitlines()
    assert ("Im Piloten der Kalibrierung hielt der Deckel bei einer Einstellung: ja (berichtet, entscheidet nicht)."
            in section(text, 10).splitlines())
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
    n_runs = sum(len(main.arm_seeds(a.name)) for a in main.arms)
    assert (f"Fingerabdruck des Kalibrierungsberichts jetzt `{started.cal_fp[:12]}`; {n_runs} von {n_runs} gelesenen "
            "Läufen halten ihn in ihrer meta.json fest (die Kalibrierung, mit der das Hauptraster gestartet ist); alle: "
            "ja: die Kalibrierung zählt für die Messkette.") in section(main_text, 10)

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
    # redone after the main grid started: no longer the calibration of the main grid either
    assert sum(p.startswith("Die Kalibrierung, mit der das Hauptraster gestartet ist, ist nicht die, die jetzt "
                            "vorliegt") for p in s["problems"]) == 1
    assert s["tables"]["calibration_pin"]["agrees"] is False
    main_text = (Path(res["report_dir"]) / "bericht.md").read_text(encoding="utf-8")
    assert f"**Kalibrierung steht aus**: {pending}." in section(main_text, 10)
    redone = pins.calibration_fingerprint(cj)
    assert redone != started.cal_fp
    assert (f"Fingerabdruck des Kalibrierungsberichts jetzt `{redone[:12]}`; 0 von {n_runs} gelesenen Läufen halten ihn "
            "in ihrer meta.json fest (die Kalibrierung, mit der das Hauptraster gestartet ist); alle: nein: die "
            "Kalibrierung fehlt in der Messkette.") in section(main_text, 10)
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


# section 10 of a calibration that failed before any value was checked (W3c G.1, G.2): no table of values,
# whose empty form would say "nicht gelaufen" although a run of Arm 1 may exist (review G-F2)
NO_VALUE_CHECKED = "Keine Werte geprüft: die Kalibrierung ist vor jeder Prüfung verfehlt."


def calibration_part(ten: str) -> str:
    """The part "Kalibrierung" of section 10 (from its heading to the end of the section)."""
    return ten[ten.index("### Kalibrierung"):]


@pytest.mark.parametrize("extension, with_run, cap_row, held, nearest_line, pending, failed", [
    ("holds", True, ["10", "100", "ja", "ja", "2"], "ja", None, None, None),
    ("nowhere", True, ["–", "–", "ja", "nein", "0"], "nein",
     "Familie `cap`: der Deckel hält bei keiner Einstellung; nächstbeste Einstellung (Regel 4): lr-Faktor 1, "
     "Koeffizient 1000, am Rand: ja.", None, None),
    ("none", True, ["–", "–", "nein", "nein", "0"], "–", None,
     "Raster des Piloten der Kalibrierung erweitern: 7 Einstellung(en)", None),
    ("diverged", False, ["–", "–", "ja", "nein", "0"], "nein",
     "Familie `cap`: der Deckel hält bei keiner Einstellung, und keine hat eine bekannte Nähe zum Halten: keine "
     "nächstbeste Einstellung (Regel 4).", None, TC.NO_SETTING),
])
def test_the_report_of_a_calibration_shows_the_pilot_choice_of_rule_4(tmp_path, extension, with_run, cap_row, held,
                                                                      nearest_line, pending, failed):
    """Section 10 of the report and ``calibration.json`` when the calibration's pilot extends
    its grid by rule 4 towards the setting that misses the cap least (``TC.fallback_cap_arms``):
    holding at (10, 100) of that extension, the choice is (10, 100) on the edge with 2 settings
    that hold, the pilot's cap held and the calibration is checked; holding nowhere, the
    next-best setting (1, 1000) is named and the pilot's cap did not hold; with the extension not
    trained the calibration is pending, nothing is final and the recomputed choice is not the
    stored one (named in section 11); with every cap arm diverged no setting has a nearness:
    no next-best setting, so Arm 1 cannot run and the calibration has failed, with the reason
    (W3c G.1; it used to be pending, "Kalibrierungslauf mit der nächstbesten Einstellung
    fehlt"), whether a value lies outside a factor 3 unknown (no value checked; review G-F1), and
    instead of a table of values the line that no value was checked (review G-F2)."""
    cal = TC.syn_cfg("calib", seeds=(0,), only_cap=True, reference=dict(gates.TABLE7),
                     pilot=PilotCfg(seed=100, steps=10))
    syn = TC.Synthetic(tmp_path, cal, TC.planted_truth())
    if with_run:
        syn.write_run("A1", 0)
    syn.write_baselines()
    syn.write_selfcheck()
    if extension == "diverged":
        arms = [TC.pilot_arm("cap", lr, coef, objective="NaN", holds=False,
                             diverged={"step": 3, "error": "loss is NaN"}) for lr, coef in TC.BASE_GRID]
        entries = {}
    else:
        arms = TC.fallback_cap_arms(extension)
        entries = {"holds": {"cap": TC.setting_entry("cap", 10.0, 100.0, at_edge=True, extended=True)},
                   "nowhere": {"cap_nearest": TC.setting_entry("cap", 1.0, 1000.0, at_edge=True, extended=True)},
                   "none": {}}[extension]
    _put(RunPaths.make(tmp_path, "calib").pilot_choice_json, TC.pilot_file(arms, **entries))
    out = report.run_report(cal, tmp_path)
    cj = read(Path(out["report_dir"]) / "calibration.json")
    assert cj["pilot_cap_held"] is {"ja": True, "nein": False, "–": None}[held]
    if failed is not None:
        assert (cj["passed"], cj["outside_factor3"], cj["pending"], cj["checks"], cj["problems"]) == (
            False, None, [], {}, [failed])
    elif pending is None:
        assert (cj["passed"], cj["pending"]) == (True, [])
    else:
        assert (cj["passed"], cj["pending"]) == (None, [pending])
    text = (Path(out["report_dir"]) / "bericht.md").read_text(encoding="utf-8")
    ten = section(text, 10)
    assert row(table_of(ten, "Familie", "lr-Faktor"), "cap") == ["cap", *cap_row, "[]"]
    consistent = "nein" if extension == "none" else "ja"
    assert (f"Pilot des Experiments `calib`, Seed 100, 10 Schritte; abgeschlossen: ja; nachgerechnete Wahl gleich der "
            f"gespeicherten (Wahl und nächstbeste Einstellung jeder Familie): {consistent}.") in ten.splitlines()
    assert [line for line in ten.splitlines() if line.startswith("Familie `cap`")] == \
        ([] if nearest_line is None else [nearest_line])
    assert (f"Im Piloten der Kalibrierung hielt der Deckel bei einer Einstellung: {held} (berichtet, entscheidet "
            "nicht).") in ten.splitlines()
    if pending is not None:
        assert f"**Kalibrierung steht aus**: {pending}." in ten.splitlines()
    if failed is not None:
        assert f"**Kalibrierung verfehlt**: {failed}" in ten.splitlines() and "steht aus" not in ten
        assert NO_VALUE_CHECKED in ten.splitlines() and "nicht gelaufen" not in calibration_part(ten)
    else:
        assert NO_VALUE_CHECKED not in ten
    if extension == "none":
        assert ("- Pilot: nach den Armen in runs/calib/pilot_choice.json ist die Wahl der Familie cap nicht endgültig "
                "(0 Einstellung(en) des Grundrasters ohne Ergebnis, 7 Einstellung(en) der Erweiterung ausstehend).") \
            in section(text, 11).splitlines()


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


def test_a_calibration_whose_pilot_delivered_no_setting_fails_and_the_main_grid_needs_a_decision(tmp_path):
    """W3c G.1, section 10: "Gibt es nach Regel 4 weder eine gewählte noch eine nächstbeste
    Einstellung (etwa weil jede divergiert ist), kann Arm 1 nicht laufen, und die Kalibrierung ist
    verfehlt"; "Wird die Kalibrierung verfehlt, startet das Hauptraster nicht ohne Eriks
    Entscheidung".  Every cap arm of the calibration's pilot diverged, and a run of Arm 1 exists
    anyway (it does not count): ``calibration.json`` says failed with the reasons, section 10 of
    both reports says "verfehlt" with them (not "steht aus"), the training of the main grid
    refuses without a decision (``train.calibration_blockers``), and the main grid that started
    with this report has a failed calibration in its chain.  No value was checked: whether one
    lies outside a factor 3 is unknown, so the main grid's analysis names that caveat as not
    checkable (section 7) and does not state it (review G-F1: ``outside_factor3`` used to be
    False, which dropped it), and section 10 has no table of values, whose empty form said
    "nicht gelaufen" although the run exists (review G-F2)."""
    from dauerfeuer import train

    truth = TC.planted_truth()
    main = TC.syn_cfg()
    main.eval.bootstrap_reps, main.eval.bootstrap_reps_median = 200, 100
    cal = TC.syn_cfg("calib", seeds=(0,), only_cap=True, reference=dict(gates.TABLE7),
                     pilot=PilotCfg(seed=100, steps=10))
    syn = TC.Synthetic(tmp_path, cal, truth)
    syn.write_run("A1", 0)
    syn.write_baselines()
    syn.write_selfcheck()
    _put(RunPaths.make(tmp_path, "calib").pilot_choice_json, TC.pilot_file(TC.no_setting_cap_arms("diverged")))
    out = report.run_report(cal, tmp_path)
    cj = read(Path(out["report_dir"]) / "calibration.json")
    assert (cj["passed"], cj["outside_factor3"], cj["pending"], cj["checks"], cj["values"], cj["values_read"]) == (
        False, None, [], {}, {}, {})
    assert (cj["problems"], cj["pilot_cap_held"]) == ([TC.NO_SETTING, TC.STRAY_RUN], False)
    line = (f"**Kalibrierung verfehlt**: {TC.NO_SETTING.rstrip('.')}; {TC.STRAY_RUN}")
    ten = section((Path(out["report_dir"]) / "bericht.md").read_text(encoding="utf-8"), 10)
    assert line in ten.splitlines() and "steht aus" not in ten
    assert ten.count(TC.NO_SETTING.rstrip(".")) == 1          # the reasons stand in the line, not again below it
    assert "Deckel-Arm `A1`, Seed 0." in ten.splitlines()
    assert NO_VALUE_CHECKED in ten.splitlines() and "nicht gelaufen" not in calibration_part(ten)
    assert train.calibration_blockers(main, tmp_path) == ["Die Kalibrierung (calib) ist verfehlt."]

    started = TC.Synthetic(tmp_path, main, truth).write(calibration=False)
    assert started.cal_fp == pins.calibration_fingerprint(cj)
    res = report.run_report(main, tmp_path)
    s = read(Path(res["report_dir"]) / "summary.json")
    assert s["analysis"]["chain"]["calibration"] == "fail"
    assert {k: s["analysis"]["chain_details"]["calibration"][k] for k in ("passed", "outside_factor3")} == \
        {"passed": False, "outside_factor3": None}
    assert not any(p.startswith("Die Kalibrierung (calib) steht aus") for p in s["problems"])
    factor3 = [c for c in s["analysis"]["caveats_not_checked"] if "außerhalb eines Faktors 3" in c]
    assert len(factor3) == 1 and factor3[0].startswith("Vorbehalt nicht prüfbar")
    assert not any("Tabelle 7" in c for c in s["analysis"]["notes"])        # not triggered: unknown
    main_text = (Path(res["report_dir"]) / "bericht.md").read_text(encoding="utf-8")
    assert line in section(main_text, 10).splitlines()
    assert NO_VALUE_CHECKED in section(main_text, 10).splitlines()
    assert "nicht gelaufen" not in calibration_part(section(main_text, 10))
    assert f"- {factor3[0]}" in main_text.splitlines()
    assert row(table_of(section(main_text, 3), "Prüfung", "Zustand"), verdict.LABELS["calibration"])[1] == "widerlegt"


def test_a_calibration_without_one_planned_cap_seed_is_reported_as_failed(tmp_path):
    """W3c G.2: a calibration whose cap arm plans two seeds is an error of the configuration:
    ``calibration.json`` says failed (not pending) with the problem, whether a value lies outside
    a factor 3 unknown (review G-F1), and section 10 says "verfehlt" with it and that no value was
    checked -- not "nicht gelaufen", although a run of the cap arm exists (review G-F2)."""
    cal = TC.syn_cfg("calib", seeds=(0, 1), only_cap=True, reference=dict(gates.TABLE7),
                     pilot=PilotCfg(seed=100, steps=10))
    syn = TC.Synthetic(tmp_path, cal, TC.planted_truth())
    syn.write_run("A1", 0)
    syn.write_baselines()
    syn.write_selfcheck()
    _put(RunPaths.make(tmp_path, "calib").pilot_choice_json, _pilot_choice(outside=()))
    out = report.run_report(cal, tmp_path)
    cj = read(Path(out["report_dir"]) / "calibration.json")
    text = "die Kalibrierung braucht einen Deckel-Arm mit genau einem geplanten Seed (Arm A1, Seeds [0, 1])."
    assert (cj["passed"], cj["outside_factor3"], cj["pending"], cj["checks"], cj["problems"], cj["pilot_cap_held"]) == (
        False, None, [], {}, [text], True)
    ten = section((Path(out["report_dir"]) / "bericht.md").read_text(encoding="utf-8"), 10)
    assert f"**Kalibrierung verfehlt**: {text}" in ten.splitlines() and "steht aus" not in ten
    assert NO_VALUE_CHECKED in ten.splitlines() and "nicht gelaufen" not in calibration_part(ten)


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


# =========================================================================== wave 3b
def test_every_value_of_a_rule_switch_has_its_text():
    """The switches of the decision rule (docs/praeregistrierung.md, section 13): the report knows
    every key and value of the configuration (``config.RULE_VALUES``) and of the rule code
    (``endpoints.RULE_VALUES``), in their order, the first value being the default ("Vorgabe");
    each line names the row of section 13 and what the value says."""
    assert list(report.RULE_SWITCHES) == list(RULE_VALUES) == list(endpoints.RULE_VALUES)
    for key, (_, texts) in report.RULE_SWITCHES.items():
        assert tuple(texts) == tuple(RULE_VALUES[key]) == tuple(endpoints.RULE_VALUES[key]), key
    defaults = dataclasses.asdict(RuleCfg())
    assert defaults == endpoints.RULE_DEFAULTS
    assert report.rule_switches(defaults) == [
        "Seed-Kriterium: Vorgabe (Wortlaut des Auftrags plus Vorzeichen und gepaarter t-Test)",
        "Kleinster relevanter Effekt: Vorgabe (eine belegte Lücke unter 10 % ist ein Nein)",
        "Nachbarn ohne Vergleich: Vorgabe (ist die Spezifität nicht prüfbar, ist E4 nicht erfüllt)",
        "Block und Pfad: Vorgabe (F zwischen Block und Pfad ist ein Vorbehalt)",
        "Sperre „L_m < 0 belegt“: Vorgabe (E2 ist weder erfüllt noch widerlegt, solange für ein Maß L_m < 0 belegt "
        "ist)"]
    lines = report.rule_switches({**defaults, "sesoi": "wortlaut", "negative_gap_lock": "jeder_seed"})
    assert lines[1] == ("Kleinster relevanter Effekt: **Alternative** `sesoi: wortlaut` (jede Lücke über dem "
                        "Seed-Rauschen zählt)")
    assert lines[4] == ("Sperre „L_m < 0 belegt“: **Alternative** `negative_gap_lock: jeder_seed` (die Sperre greift "
                        "nur, wenn L_m < 0 zusätzlich in jedem Seed als Punktschätzung gilt)")
    assert [lines[i] for i in (0, 2, 3)] == [report.rule_switches(defaults)[i] for i in (0, 2, 3)]
    with pytest.raises(ValueError, match=r"rule\.sesoi 'aus' is not one of \['an', 'wortlaut'\]"):
        report.rule_switches({**defaults, "sesoi": "aus"})


def test_the_head_names_the_rule_switches_and_the_analysis_applies_them(tmp_path):
    """The section ``rule`` of the configuration (section 13): the head names all five switches,
    "Vorgabe" or the alternative; summary.json records them under ``rule``; the stored analysis is
    the rule applied to the loader's bundle with these switches.  Planted (the world of
    test_collect, 12 documents): the seed criterion "nur Vorzeichen und gepaarter t-Test", and
    blocks without comparison set as a caveat, so the planted shares without comparison set
    (largest over the seeds with block: 2 % of the dense credit, 5 % of the damage) stand as that
    caveat next to the verdict.  A switch changed after the runs were written fails the check
    "Daten" through the configuration hash."""
    cfg = TC.syn_cfg()
    cfg.eval.bootstrap_reps, cfg.eval.bootstrap_reps_median = 200, 100
    cfg.rule = RuleCfg(seed_criterion="vorzeichen_t", uncovered_blocks="vorbehalt")
    cfg.validate()
    TC.Synthetic(tmp_path, cfg, TC.planted_truth()).write()
    out = report.run_report(cfg, tmp_path)
    rdir = Path(out["report_dir"])
    s = read(rdir / "summary.json")
    rule = {**endpoints.RULE_DEFAULTS, "seed_criterion": "vorzeichen_t", "uncovered_blocks": "vorbehalt"}
    assert s["rule"] == rule and s["analysis"]["rule"] == rule
    col = collect.collect(cfg, tmp_path)
    assert col["problems"] == []
    assert s["analysis"] == collect.jsonable(endpoints.analyse(col["bundle"], reps=200, reps_median=100,
                                                               boot_seed=cfg.eval.bootstrap_seed, rule=rule))
    assert s["seed_criteria"] and {c["mode"] for c in s["seed_criteria"]} == {"vorzeichen_t"}
    text = (rdir / "bericht.md").read_text(encoding="utf-8")
    head = section(text, 1).splitlines()
    at = head.index("- Schalter der Entscheidungsregel (Abschnitt 13, Abschnitt `rule` der Konfiguration):")
    assert head[at + 1:at + 6] == [
        "  - Seed-Kriterium: **Alternative** `seed_criterion: vorzeichen_t` (nur Vorzeichen und gepaarter t-Test)",
        "  - Kleinster relevanter Effekt: Vorgabe (eine belegte Lücke unter 10 % ist ein Nein)",
        "  - Nachbarn ohne Vergleich: **Alternative** `uncovered_blocks: vorbehalt` (Blöcke ohne Vergleichsmenge bleiben "
        "außen vor, ihr Anteil steht als Vorbehalt neben dem Urteil)",
        "  - Block und Pfad: Vorgabe (F zwischen Block und Pfad ist ein Vorbehalt)",
        "  - Sperre „L_m < 0 belegt“: Vorgabe (E2 ist weder erfüllt noch widerlegt, solange für ein Maß L_m < 0 belegt "
        "ist)"]
    caveat = ("Blöcke ohne Vergleichsmenge tragen bis zu 2 % des dichten Credits und bis zu 5 % des Schadens "
              "S_KA(nichts) (Abschnitt 13, Nachbarn ohne Vergleich).")
    assert caveat in s["analysis"]["notes"] and f"- {caveat}" in section(text, 2).splitlines()
    assert ("erfüllt, wenn das gleiche Vorzeichen in jedem Seed und der gepaarte t-Test über die Seeds gelten (Schalter "
            "`seed_criterion: vorzeichen_t`, Abschnitt 13); die SD innerhalb der Seeds wird berichtet):") in section(text, 5)
    # the same world under the defaults: no such caveat, the seed criterion of the wording
    default = TC.syn_cfg()
    default.eval.bootstrap_reps, default.eval.bootstrap_reps_median = 200, 100
    TC.Synthetic(tmp_path / "default", default, TC.planted_truth()).write()
    s0 = read(Path(report.run_report(default, tmp_path / "default")["report_dir"]) / "summary.json")
    assert s0["rule"] == endpoints.RULE_DEFAULTS and s0["analysis"]["rule"] == endpoints.RULE_DEFAULTS
    assert caveat not in s0["analysis"]["notes"] and {c["mode"] for c in s0["seed_criteria"]} == {"wortlaut_plus"}
    # a switch changed after the runs were written: every result file holds another configuration hash
    cfg.rule = RuleCfg(sesoi="wortlaut")
    col = collect.collect(cfg, tmp_path)
    assert col["bundle"]["chain"]["data_ok"] is False
    assert any(p.startswith("Datenprüfung: ") and "gehören zu einer anderen Konfiguration als der gelesenen "
               "(config_sha256)" in p for p in col["problems"]), col["problems"]


def test_the_seed_criterion_follows_its_switch():
    """Section 13, row "Seed-Kriterium": with ``seed_criterion: vorzeichen_t`` the criterion is met
    by the same sign in every seed and the paired t-test alone.  Planted: A1 against A2 with the
    per-seed differences 0.1, 0.1, 0.05 (KN; KA twice that): the same sign, and the paired t-test
    holds (KN: mean 0.0833 above 4.303 times 0.0289 / sqrt 3 = 0.0717), but the mean difference is
    far below the SD within the seeds (1.0): the default is not met, the alternative is.  The
    parts are those computed by hand, the same in both modes."""
    a1, a2 = [1.0, 2.0, 3.0], [0.9, 1.9, 2.95]
    bundle = {"design": {"cap": "A1", "budget": "A2", "path": {}, "capacity": {}},
              "arms": {"A1": _arm(a1), "A2": _arm(a2)}}
    default = report.seed_criteria(bundle)
    alt = report.seed_criteria(bundle, {**endpoints.RULE_DEFAULTS, "seed_criterion": "vorzeichen_t"})
    assert report.seed_criteria(bundle, dict(endpoints.RULE_DEFAULTS)) == default
    assert [(c["endpoint"], c["measure"]) for c in default] == [(c["endpoint"], c["measure"]) for c in alt] == \
        [("E2", m) for m in collect.MEASURES]
    for c0, c1 in zip(default, alt):
        factor = {"KN": 1.0, "KA": 2.0}[c0["measure"]]
        hand = _by_hand([factor * x for x in a1], [factor * x for x in a2])
        assert (hand["consistent_sign"], hand["exceeds_within_sd"], hand["paired_t"]) == (True, False, True)
        for c in (c0, c1):
            for key in ("consistent_sign", "exceeds_within_sd", "paired_t"):
                assert c[key] is bool(hand[key]), key
            np.testing.assert_allclose([c["diff"], c["sd_within"]], [hand["diff"], hand["sd_within"]], rtol=1e-12)
        assert (c0["mode"], c0["met"]) == ("wortlaut_plus", False) and (c1["mode"], c1["met"]) == ("vorzeichen_t", True)


def test_the_linear_known_answer_stands_next_to_the_verdict(yes_world):
    """Section 8, "Eigene Schwellen": "LIN/KL_m(A1) steht je Maß neben dem Urteil".  Recomputed by
    hand from the loader's bundle: per measure the largest per-seed mean KL of LIN over the mean
    KL of A1 over seeds and documents; planted LIN at 5 % of A1 with the seed factor 1 + 0.01 s,
    so about 0.05 times 1.02 / 1.01."""
    w = yes_world
    b = collect.collect(w.cfg, w.root)["bundle"]
    worst = {}
    for m in collect.MEASURES:
        lin, a1 = (np.asarray(b["arms"][a]["kl"]["primary"][m], dtype=np.float64) for a in ("LIN", "A1"))
        worst[m] = float(lin.mean(axis=1).max() / a1.mean())
        assert worst[m] == pytest.approx(0.05 * 1.02 / 1.01, rel=5e-3), m
    assert w.summary["analysis"]["chain_details"]["known_answer_linear"]["worst_relative"] == \
        pytest.approx(worst, rel=1e-12)
    line = (f"Bekannte Antwort LIN gegen KL_m(A1) (größte mittlere KL von LIN über die Seeds geteilt durch die mittlere "
            f"KL des Deckel-Arms, Grenze 0,1): KA {report.fmt(worst['KA'])}; KN {report.fmt(worst['KN'])}; Zustand "
            f"{verdict.STATE_LABELS['pass']} (Zeile „bekannte Antwort: lineare Neuanpassung erreicht KL nahe null“ "
            "unter „Messkette“).")
    assert line in section(w.text, 2).splitlines()
    assert report._linear_line({"chain": {"known_answer_linear": None}, "chain_details": {}})[0].endswith(
        "Grenze 0,1): unbekannt; Zustand fehlt (Zeile „bekannte Antwort: lineare Neuanpassung erreicht KL nahe null“ "
        "unter „Messkette“).")


SCALE_ROWS = ("L_m: Lücke KL(Deckel) − KL(Budget)", "S_m(nichts): Schaden ohne den dichten Block",
              "D_m(r*): KL(Kontrolle) − KL(Pfad), Rang r*")


def test_the_effects_are_shown_on_the_scale_of_the_measuring_chain(yes_world):
    """Section 5, "Effekte auf der Skala der Messkette" (descriptive): L_m, S_m(nichts) and D_m(r*),
    the estimates of the main family, each also over the scale that the chain row "Skala" reads:
    KN over the KL of the mean ablation, KA over the KL of uniform attention.  Known answers: a
    hand-made analysis (L 0.5 and 1 over the scales 2 and 4: 0.25 each; S 0.1 over 2; an unknown
    estimate; r* unknown: no D; no scale: no share), and the planted scale of the "Ja" world (20
    and 10 times SCALE of the measure)."""
    res = {"tests": {"main": {"main:L_KN": {"value": 0.5}, "main:L_KA": {"value": 1.0}, "main:S_KN": {"value": 0.1},
                              "main:S_KA": {"value": "NaN"}}},
           "main": {"r_star": None}}
    lines = report._scale(res, {"bundle": {"chain": {"scale": {"KN_mean_ablation": 2.0, "KA_uniform": 4.0}}}})
    assert lines[0] == ("Effekte auf der Skala der Messkette (beschreibend; Schätzwerte der Hauptfamilie, r* = –; Skala "
                        "KN: KL bei Mittelwert-Ablation der Attention-Schicht 2, KA: KL gegen gleichverteilte Attention "
                        "4):")
    assert collect.MEASURES == ("KA", "KN")
    assert table_of("\n".join(lines), "Größe", "Maß", "Wert", "Anteil an der Skala") == [
        [SCALE_ROWS[0], "KA", "1", "0,25"], [SCALE_ROWS[0], "KN", "0,5", "0,25"],
        [SCALE_ROWS[1], "KA", "unbekannt", "unbekannt"], [SCALE_ROWS[1], "KN", "0,1", "0,05"],
        [SCALE_ROWS[2], "KA", "r* unbekannt", "–"], [SCALE_ROWS[2], "KN", "r* unbekannt", "–"]]
    res["main"]["r_star"] = 2
    rows = table_of("\n".join(report._scale(res, {"bundle": {"chain": {}}})), "Größe", "Maß", "Wert")
    assert rows[1] == [SCALE_ROWS[0], "KN", "0,5", "–"] and rows[5] == [SCALE_ROWS[2], "KN", "–", "–"]
    # the planted "Ja"
    w = yes_world
    res = w.summary["analysis"]
    scale = w.truth["chain"]["scale"]
    assert (scale["KN_mean_ablation"], scale["KA_uniform"]) == (20 * T.SCALE["KN"], 10 * T.SCALE["KA"])
    r_star = res["main"]["r_star"]
    assert r_star is not None
    rows = table_of(section(w.text, 5), "Größe", "Maß", "Wert", "Anteil an der Skala")
    assert len(rows) == 6
    for key, label in zip("LSD", SCALE_ROWS):
        for m, ref in (("KN", scale["KN_mean_ablation"]), ("KA", scale["KA_uniform"])):
            value = res["tests"]["main"][f"main:{key}_{m}" + (f"_r{r_star}" if key == "D" else "")]["value"]
            assert row(rows, label, m)[2:] == [report.fmt(value), report.fmt(value / ref)], (key, m)


def _sized_neighbors(bundle: dict) -> None:
    """The ten draws of the pair 0-1 with sums constant over the documents: F 0.2 of the neighbours
    against F 0.95 of the block, Σ⟨x,x⟩(Nachbarn) / Σ⟨x,x⟩(Block) = 0.1 (j + 1) and the same for y
    0.15 (j + 1) for the draw j (medians 0.55 and 0.825); the pair 1-2 without a value."""
    def side(f, xx, yy):
        return {"xy": np.full(T.N_SUB, f * math.sqrt(xx * yy)), "xx": np.full(T.N_SUB, xx), "yy": np.full(T.N_SUB, yy)}
    bundle["subspace"]["neighbors"]["0-1"] = [{"nb": side(0.2, 0.3 * (j + 1), 0.3 * (j + 1)),
                                               "block": side(0.95, 3.0, 2.0)} for j in range(10)]
    bundle["subspace"]["neighbors"]["1-2"] = [None] * 10


def test_the_size_of_the_neighbours_stands_next_to_f():
    """Section 6, Nachbarn: next to F of the neighbour draws of each seed pair, how large the
    neighbours are against the block over the same heads -- the medians over the draws of
    Σ⟨x,x⟩(Nachbarn) / Σ⟨x,x⟩(Block) and of the same for y -- as the rule computes them
    (``subspace["neighbors"][pair]["size_ratio"]``).  Planted (:func:`_sized_neighbors`): 0.55 and
    0.825 for the pair 0-1; "–" for a pair without a value."""
    b = T.make_bundle(mutate=_sized_neighbors)
    res = endpoints.analyse(copy.deepcopy(b), reps=200, reps_median=100)
    assert res["subspace"]["neighbors"]["0-1"]["size_ratio"] == pytest.approx({"xx": 0.55, "yy": 0.825}, rel=1e-12)
    rows = table_of("\n".join(report._endpoints(res, [], {"bundle": b})), "Vergleich", "Paar", "F", "Intervall",
                    "Größe Nachbarn ÷ Block (x; y)")
    assert row(rows, "`neighbors` (Nachbarn)", "0-1") == ["`neighbors` (Nachbarn)", "0-1", report.fmt([0.2] * 10), "–",
                                                         "0,55; 0,825"]
    assert row(rows, "`neighbors` (Block, dieselben Heads)", "0-1")[2:] == [report.fmt([0.95] * 10), "–", "–"]
    assert row(rows, "`neighbors` (Nachbarn)", "1-2")[4] == "–; –"
    want = res["subspace"]["neighbors"]["0-2"]["size_ratio"]
    assert row(rows, "`neighbors` (Nachbarn)", "0-2")[4] == f"{report.fmt(want['xx'])}; {report.fmt(want['yy'])}"


def test_the_training_gap_is_shown_with_its_trigger(yes_world):
    """Section 4, "Gelaufen, austrainiert": the smoothed gap in the fidelity error on the training
    batches at 75 % and at the end, A1's error at the end, and the trigger "A2 holt noch auf" in
    words with its numbers.  Planted (test_collect's logs): the gap 0.10 at 75 % and 0.09 at the
    end, A1 at 1.09; the increase -0.01 is below 0.25 x 0.10 = 0.025 and 0.025 x 1.09 = 0.02725:
    not fired.  By hand: 0.1 -> 0.2 with A1 at 1 fires (0.1 above 0.025 and 0.025); a negative
    gap at 75 % counts as 0; without the trigger's numbers it is not checkable, and R's text
    saying so stands under the caveats that cannot be checked."""
    w = yes_world
    gap = w.summary["tables"]["training_gap"]
    assert gap == pytest.approx({"gap_75": 0.10, "gap_end": 0.09, "cap_end": 1.09}, rel=1e-9)
    main = w.summary["analysis"]["main"]
    assert (main["training_gap_grows"], main["budget_arm_trained_out"]) == (False, True)
    assert ("- Budget-Arm austrainiert: ja; „A2 holt noch auf“ ausgelöst: nein (siehe „Lücke im Treue-Fehler der "
            "Trainings-Batches“ unter „Kontrollen“); weil nicht austrainiert zurückgenommen: Widerlegungen [], "
            "Erfüllungen []") in section(w.text, 5).splitlines()
    lines = section(w.text, 6).splitlines()
    at = lines.index("### Lücke im Treue-Fehler der Trainings-Batches")
    assert lines[at + 2] == ("Geglättete Lücke im Treue-Fehler der Trainings-Batches zwischen Deckel- und Budget-Arm "
                             "(A1 minus A2, Mittel über die Seeds): bei 75 % der Schritte 0,1, am Ende 0,09; Treue-Fehler "
                             "des Deckel-Arms am Ende 1,09.")
    words = ("Auslöser „A2 holt noch auf“ (Abschnitt 4; dann ist A2 nicht austrainiert): Die Lücke am Ende ist positiv "
             "und liegt um mehr als 0,25 ihres Werts bei 75 % (ein Wert unter 0 zählt als 0) und um mehr als 0,025 des "
             "Treue-Fehlers des Deckel-Arms am Ende über diesem Wert.")
    assert lines[at + 4] == (f"{words} Hier: Zuwachs -0,01 gegen 0,025 (Anteil des Werts bei 75 %) und 0,02725 (Anteil "
                             "des Treue-Fehlers des Deckel-Arms). Ausgelöst: nein.")
    for g, fired, numbers in (({"gap_75": 0.1, "gap_end": 0.2, "cap_end": 1.0}, True, "Zuwachs 0,1 gegen 0,025"),
                              ({"gap_75": -0.05, "gap_end": 0.03, "cap_end": 1.0}, True, "Zuwachs 0,03 gegen 0")):
        assert endpoints.training_gap_grows({"training_gap": g}) is fired
        text = report._training_gap({"main": {"training_gap_grows": fired}}, g)[4]
        assert f" Hier: {numbers} (Anteil des Werts bei 75 %) und 0,025 (Anteil " in text and text.endswith(
            " Ausgelöst: ja.")
    old = report._training_gap({"main": {"training_gap_grows": None}}, {"gap_75": 0.1, "gap_end": 0.2})[4]
    assert old == f"{words} Ausgelöst: nicht prüfbar."
    assert report._training_gap(None, {"gap_75": 0.1, "gap_end": 0.2})[4] == \
        f"{words} Ausgelöst: nicht prüfbar (ohne Auswertung nach der Regel)."
    assert report._training_gap(None, None)[2].startswith("nicht gelaufen: die Trainingsprotokolle")
    res = endpoints.analyse(T.make_bundle(mutate=lambda b: b.pop("training_gap")), reps=200, reps_median=100)
    untested = ("Auslöser nicht prüfbar: Ob die Lücke im Treue-Fehler der Trainings-Batches im letzten Viertel weiter "
                "gewachsen ist (A2 holt noch auf), ist unbekannt.")
    assert untested in res["caveats_not_checked"]
    lines = report._verdict(TC.syn_cfg(), res)
    assert f"- {untested}" in lines[lines.index("Nicht prüfbare Vorbehalte:"):]


def test_the_budget_parity_on_the_evaluation_documents_is_named(yes_world):
    """Section 5, E2: "erfüllt" needs A2 at most at 105 % of A1's active neurons on the evaluation
    documents in every seed and side, "widerlegt" at least at 95 % (the gap details
    ``eval_ratio_ok``, ``eval_budget_used``).  Planted: ratios between 0.99 and 1.01, so both
    hold."""
    w = yes_world
    planted = np.asarray(w.truth["chain"]["budget"]["A2"]["active_ratio_eval"])
    assert planted.shape == (3, 2) and planted.min() >= 0.99 and planted.max() <= 1.01
    gap = w.summary["analysis"]["main"]["gap"]
    assert (gap["eval_ratio_ok"], gap["eval_budget_used"]) == (True, True)
    line = [x for x in section(w.text, 5).splitlines() if x.startswith(f"- {report.m_star_label({})}: ")]
    assert len(line) == 1 and line[0].endswith(
        "; auf den Auswertungsdokumenten höchstens 105 % der aktiven Neuronen des Deckel-Arms (für „erfüllt“): ja, "
        "mindestens 95 % (für „widerlegt“): ja"), line


def test_runs_that_did_not_run_are_listed_per_seed(tmp_path, yes_world):
    """Section 8: every run whose meta.json records that it diverged or that it was not trained,
    per arm and seed, with the step and the error or with the reason; the planted "Ja" world has
    none.  Planted: A1 seed 1 diverged at step 12 ("loss is NaN"), so A2 seed 1 was not trained;
    both are named once under the problems."""
    assert "Keiner: kein gelesener Lauf ist divergiert oder wurde nicht trainiert." in section(yes_world.text, 8)
    cfg = TC.syn_cfg()
    cfg.eval.bootstrap_reps, cfg.eval.bootstrap_reps_median = 200, 100
    syn = TC.write_world(tmp_path, cfg)
    reason = "die Budgetquelle A1, Seed 1 ist nicht gelaufen"
    TC.record(syn, syn.paths.arm_meta(1, "A1"), diverged={"step": 12, "error": "loss is NaN"})
    TC.record(syn, syn.paths.arm_meta(1, "A2"), not_trained={"reason": reason})
    for arm in ("A1", "A2"):
        for path in (syn.paths.weights(1, arm), syn.paths.eval_json(1, arm), syn.paths.eval_npz(1, arm),
                     syn.paths.paircheck_json(1, arm)):
            path.unlink()
    syn.paths.decompose_json(1, "A2").unlink()
    syn.paths.decompose_npz(1, "A2").unlink()
    out = report.run_report(cfg, tmp_path)
    s = read(Path(out["report_dir"]) / "summary.json")
    assert s["tables"]["runs"]["A1"]["not_run"] == {"1": {"status": "diverged", "step": 12, "error": "loss is NaN"}}
    assert s["tables"]["runs"]["A2"]["not_run"] == {"1": {"status": "not_trained", "reason": reason}}
    assert all(not s["tables"]["runs"][a.name]["not_run"] for a in cfg.arms if a.name not in ("A1", "A2"))
    text = (Path(out["report_dir"]) / "bericht.md").read_text(encoding="utf-8")
    assert table_of(section(text, 8), "Arm", "Seed", "Zustand") == [
        ["`A1`", "1", "divergiert bei Schritt 12: loss is NaN"], ["`A2`", "1", f"nicht trainiert: {reason}"]]
    for p in ("A1, Seed 1: Lauf divergiert bei Schritt 12: loss is NaN; der Lauf gilt als nicht gelaufen.",
              f"A2, Seed 1: der Lauf wurde nicht trainiert ({reason})."):
        assert s["problems"].count(p) == 1 and f"- {p}" in section(text, 11).splitlines()
    assert out["verdict"] == "nicht_entscheidbar"


def test_block_and_neighbours_are_reported_per_seed(tmp_path):
    """Section 6, Nachbarn: "Berichtet für Block und Nachbarn: Entfernungsschaden, Restschaden je
    Stufe und der Anteil der Varianz des Logit-Beitrags, den der relative Abstand erklärt"
    (descriptive; collect's ``block_neighbors``).  Planted (test_collect's world): the neighbour
    draws keep 0.8 of their removal damage in the attention KL at every stage (40 draws) and
    ``KN_NB_RESIDUAL`` in the next-token KL (8 fully matched draws); the distance R² of
    ``R2_BLOCK`` per block, dense blocks and neighbours over the same heads; A2 seed 1 evaluated
    on other strong links, so its row says "unbekannt" with the reason and shows no number."""
    cfg = TC.syn_cfg()
    cfg.eval.bootstrap_reps, cfg.eval.bootstrap_reps_median = 200, 100
    syn = TC.write_world(tmp_path, cfg)
    TC.record(syn, syn.paths.eval_json(1, "A2"), links_sha256="d" * 64)
    out = report.run_report(cfg, tmp_path)
    s = read(Path(out["report_dir"]) / "summary.json")
    tab = s["tables"]["block_neighbors"]
    assert tab["seeds"]["1"] == {"status": "unknown", "reason": collect.NB_LINKS_REASON}
    part = section((Path(out["report_dir"]) / "bericht.md").read_text(encoding="utf-8"), 6)
    ka = np.asarray(syn.truth["blocks"]["A2"]["primary"]["kl_stage"]["KA"])
    assert tab["reference"]["KA"] == pytest.approx(float(np.mean([ka[i, 0].mean() for i in range(3)])), rel=1e-6)
    assert f"Anteile an KA(A2) = {report.fmt(tab['reference']['KA'])} und KN(A2) = " in part
    rows = table_of(part, "Seed", "Maß", "Teil", "Größe")
    unknown = f"unbekannt: {collect.NB_LINKS_REASON}"
    assert row(rows, "1") == ["1", unknown, "–", "–", *["–"] * 6]
    stages = endpoints.STAGES[1:]
    for seed in ("0", "2"):
        assert row(rows, seed, "KA", "Nachbarn", "Rest ÷ Entfernung")[4:] == ["–", *["0,8 [0,8; 0,8] (n = 40)"] * 5]
        assert row(rows, seed, "KN", "Nachbarn", "Rest ÷ Entfernung")[4:] == [
            "–", *[f"{report.fmt(r)} [{report.fmt(r)}; {report.fmt(r)}] (n = 8)" for r in TC.KN_NB_RESIDUAL[1:]]]
        v = tab["seeds"][seed]
        for m in collect.MEASURES:
            for who, label in (("block", "dichte Blöcke"), ("neighbors", "Nachbarn")):
                cell = report.fmt if (m == "KN" and who == "block") else report.spread
                assert row(rows, seed, m, label, f"Anteil an {m}(A2)")[4:] == [cell(v[m][who][st]) for st in stages]
                assert row(rows, seed, m, label, "Rest ÷ Entfernung")[5:] == [cell(v[m][f"{who}_ratio"][st])
                                                                               for st in stages[1:]]
    # every draw has a covered head that reads a dense block (W3c G.3, W3e B.2): none left out, counted per seed
    # with neighbour draws
    assert ("Nachbarziehungen ohne gedeckten Query-Head, der einen dichten Block liest (gehen in keine Spanne ein): "
            "Seed 0: 0 von 40; Seed 2: 0 von 40.") in part.splitlines()
    assert ("eine Ziehung, in der kein Query-Head gedeckt ist, der einen dichten Block liest, geht in keine Spanne ein "
            "(E4 zählt sie nie; ihre Zahl je Seed steht unter der Tabelle).") in part
    # the distance R² per block, block and neighbours over the same heads of each draw (W3c G.4; the medians
    # of test_collect's planted world): ss has no block value at head 1, so the draws 1, 5, 9 (head 0
    # uncovered) are left out and its neighbours count head 0 alone (0,254; over every head it was 0,261)
    r2 = table_of(part, "Seed", "Block", "dichte Blöcke", "Nachbarn", "Ziehungen (n)", "ohne gemeinsamen Head")
    assert row(r2, "1") == ["1", unknown, "–", "–", "–", "–"]
    for seed in ("0", "2"):
        assert [r for r in r2 if r[0] == seed] == [
            [seed, "`dd`", "0,21", "0,111", "10", "0"], [seed, "`ds`", "0,31", "0,161", "10", "0"],
            [seed, "`sd`", "0,41", "0,211", "10", "0"], [seed, "`ss`", "0,5", "0,254", "7", "3"]]
    assert report._block_and_neighbors({"reference": None, "seeds": {}})[2] == "nicht gelaufen: kein Budget-Arm im Design"


def test_block_and_neighbours_name_the_draws_without_a_covered_head(tmp_path):
    """W3c G.3 and G.4 in the report (test_collect's :func:`uncovered_table`): per seed the draws
    without a covered query head that reads a dense block (W3e B.2) next to the stored draws
    (unknown where the covered heads are missing); a seed none of whose draws has one says
    "unbekannt" with that reason; the spreads of seed 0 come from its one covered draw; its
    distance R² over the same heads, with the draw left out counted."""
    lines = report._block_and_neighbors(TC.uncovered_table(tmp_path))
    text = "\n".join(lines)
    assert ("Nachbarziehungen ohne gedeckten Query-Head, der einen dichten Block liest (gehen in keine Spanne ein): "
            "Seed 0: 2 von 3; Seed 1: 2 von 2; Seed 2: unbekannt (welche Heads gedeckt sind und einen dichten Block "
            "lesen, fehlt).") in lines
    rows = table_of(text, "Seed", "Maß", "Teil", "Größe")
    assert row(rows, "1") == ["1", f"unbekannt: {collect.NB_UNCOVERED_REASON}", "–", "–", *["–"] * 6]
    assert row(rows, "0", "KA", "Nachbarn", "Anteil an KA(A2)")[4:6] == ["0,15 [0,15; 0,15] (n = 1)",
                                                                       "0,075 [0,075; 0,075] (n = 1)"]
    assert row(rows, "2", f"KA: unbekannt: {collect.NB_COVERED_MISSING}")[2:] == ["–", "–", *["–"] * 6]
    r2 = table_of(text, "Seed", "Block", "dichte Blöcke", "Nachbarn", "Ziehungen (n)", "ohne gemeinsamen Head")
    assert r2 == [["0", "`dd`", "0,5", "0,1", "1", "1"],
                  ["1", f"unbekannt: {collect.NB_UNCOVERED_REASON}", "–", "–", "–", "–"],
                  ["2", f"unbekannt: {collect.NB_COVERED_MISSING}", "–", "–", "–", "–"]]


# =========================================================================== end to end
@pytest.mark.slow
@pytest.mark.parametrize("arch", ["neox", "qwen"])
def test_the_files_of_the_real_stages_load(tmp_path, arch, tiny_neox, tiny_qwen, fixed_code_hash):
    """Train a few steps, evaluate, decompose, paircheck and compare on the tiny model, then
    report: every file of the real stages loads (no input problem of the rule, no key the loader
    reads is missing), and the bundle holds what those files say, read here without the loader:
    the dense credit over the links with positive mass equals the evaluation's own number, the
    neighbour arrays per query head and the F values of the neighbours over their covered heads
    are those of the decomposition and comparison files."""
    from conftest import make_session, tiny_cfg

    from dauerfeuer import decompose, evaluate, paircheck, subspace, train
    from dauerfeuer.session import run_self_check

    cfg = tiny_cfg(name="e2e", seeds=(0, 1))
    cfg.design = DesignCfg(cap="A1", budget="A2", budget_dense_start="A2dense", bias="A3", path={2: "A4r2"},
                           capacity={2: "K2"}, linear="LIN")
    cfg.validate()
    sess = make_session(tmp_path, arch=arch, cfg=cfg, model=tiny_neox if arch == "neox" else tiny_qwen)
    run_self_check(sess)                             # the self-check of open_session, with the session's stamp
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
    # besides those, only a share of the damage without comparison set that the decomposition records
    # as null, with its reason (on a tiny model the dense removal may damage no head): no key the
    # loader reads is missing, no stamp, hash or mass disagrees
    null_damage = {}
    for seed in cfg.seeds:
        dj = read(sess.paths.decompose_json(seed, "A2"))
        if dj["neighbors"]["uncovered_damage_share"] is None:
            null_damage[seed] = (f"A2, Seed {seed}: die Zerlegung hält keinen Anteil des Schadens ohne Vergleichsmenge "
                                 f"fest (uncovered_damage_share ist null): {dj['skipped']['neighbors/damage']}.")
    assert all(p.startswith(("Datenprüfung:", "Lücke im Treue-Fehler der Trainings-Batches: Seed 0 hat im Fenster 70% "
                             "bis 75%"))
               or p in null_damage.values() for p in s["problems"]), s["problems"]
    assert all(p in s["problems"] for p in null_damage.values())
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
    # F of a neighbour draw and of the block over the query heads the draw covers, from f_sums_head
    # of the comparison NPZ (xx and yy exchanged where a record holds the pair the other way round)
    recs = read(sess.paths.compare_json)["f_comparisons"]
    with np.load(sess.paths.compare_npz) as z:
        f_head = z["f_sums_head"].astype(np.float64)

    def head_sums(i: int, heads: list[int]) -> dict:
        xy, xx, yy = (f_head[i, j][:, heads].sum(axis=-1) for j in range(3))
        return {"xy": xy, "xx": yy, "yy": xx} if recs[i]["seed_a"] > recs[i]["seed_b"] else {"xy": xy, "xx": xx, "yy": yy}
    i_block = next(i for i, r in enumerate(recs) if r["kind"] == "block")
    n_entries = 0
    for k, entry in enumerate(b["subspace"]["neighbors"]["0-1"]):
        i = next(i for i, r in enumerate(recs) if r["kind"] == "neighbors" and r["draw"] == k)
        heads = recs[i]["covered_heads"]
        assert set(entry) == {"nb", "block"} and heads == sorted(set(heads)), (k, entry, heads)
        for part, rec in (("nb", i), ("block", i_block)):
            for key, value in head_sums(rec, heads).items():
                np.testing.assert_allclose(entry[part][key], value, rtol=1e-12, err_msg=f"draw {k} {part} {key}")
        n_entries += 1
    assert n_entries == b["design"]["n_nb_f"]
    # the neighbour arrays per query head: the dense blocks' damage per head (primary block, scope
    # both, stage minus intact, mean over the documents), the covered heads and the share of the
    # damage without comparison set of the decomposition
    nb = b["neighbors"]
    Hq = sess.adapter.geometry.n_q_heads
    for i, seed in enumerate(b["arms"]["A2"]["seeds"]):
        dj = read(sess.paths.decompose_json(seed, "A2"))
        with np.load(sess.paths.decompose_npz(seed, "A2")) as z:
            stages, scopes = [str(x) for x in z["stage_names"]], [str(x) for x in z["scope_names"]]
            ka = z["kl_attn_doc_head"][0, scopes.index("both")].astype(np.float64)        # [stage, D, Hq]
            covered = z["nb_covered_head"]
        intact = ka[stages.index("intact")]
        want = np.stack([(ka[stages.index(st)] - intact).mean(axis=0) for st in endpoints.STAGES[1:]])
        np.testing.assert_allclose(nb["ka_dense_head"][i], want, rtol=1e-12, atol=1e-15)
        assert nb["ka_dense_head"].shape[2] == Hq and nb["ka_damage_head"].shape[3] == Hq
        assert np.array_equal(nb["covered"][i], covered) and nb["covered"].dtype == np.bool_
        share = dj["neighbors"]["uncovered_damage_share"]
        if share is None:
            assert seed in null_damage and math.isnan(nb["uncovered_damage_share"][i])
        else:
            assert nb["uncovered_damage_share"][i] == share
    # the dense credit of every ReLU run: credit on neurons with offset-0 rate >= eval.dense_primary
    # over the strong links with positive mass on the side (the credit summed over all neurons; section
    # 3, "Credit"), from the evaluation NPZ, equal to the evaluation's own dense_credit; the links
    # without positive mass are the rest of the strong links
    tau = cfg.eval.dense_primary
    assert sorted(b["chain"]["cap"]) == ["A1", "A3", "A4r2", "K2"]
    n_relu = 0
    for arm, table in col["tables"]["arms"].items():
        if cfg.arm(arm).activation != "relu":
            continue
        for seed, row_ in table["per_seed"].items():
            ev = read(sess.paths.eval_json(seed, arm))
            with np.load(sess.paths.eval_npz(seed, arm)) as z:
                total = int(z["n_links_doc_head"].astype(np.int64).sum())
                credit = {s: z[f"credit_{s}_doc"].astype(np.float64) for s in collect.SIDES}
                dense = {s: z[f"rate_{s}"][0].astype(np.float64) >= tau for s in collect.SIDES}
            for s in collect.SIDES:
                got = row_["credit_side"][s]
                want = float((credit[s] * dense[s]).sum()) / float(credit[s].sum())
                assert got["dense_credit_positive_mass"] == pytest.approx(want, rel=1e-12), (arm, seed, s)
                assert got["dense_credit_positive_mass"] == pytest.approx(
                    ev["credit"][s]["dense_credit"][str(float(tau))], rel=1e-6, abs=1e-9), (arm, seed, s)
                assert got["n_links_no_mass"] == total - round(float(credit[s].sum())), (arm, seed, s)
                assert ev["credit"][s]["dense_credit_denominator"] == pytest.approx(float(credit[s].sum()), rel=1e-6)
            if arm in b["chain"]["cap"]:
                i = b["arms"][arm]["seeds"].index(seed)
                assert list(b["chain"]["cap"][arm]["dense_credit"][i]) == [
                    row_["credit_side"][s]["dense_credit_positive_mass"] for s in collect.SIDES]
            n_relu += 1
    assert n_relu == 2 * (len(cfg.arms) - 1)               # every arm but LIN, both seeds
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


# =========================================================================== wave 3e: GPU types (W3d H)
RECHNER = ("Rechner: der GPU-Typ jeder Ergebnisdatei je Stufe, aus ihrer Provenienz (`provenance.gpu`; „CPU“: der "
           "Prozess hatte kein CUDA; „unbekannt“: die Datei nennt keine GPU), als Zahl der Dateien. Abschnitt 12 "
           "verlangt für die Baselines und die Läufe des Hauptrasters einen Typ; der Vergleich F zählt dafür nicht.")
GPU_CAVEAT = ("Messaufbau: Das Hauptraster lief auf mehreren GPU-Typen (NVIDIA A100-SXM4-80GB, NVIDIA H100 80GB HBM3). "
              "Abschnitt 12 verlangt einen.")
TRIGGERED = "Ausgelöste vorab festgelegte Vorbehalte (sie ändern das Urteil nicht):"
NOT_CHECKED = "Nicht prüfbare Vorbehalte:"


def gpu_not_checked(n: int) -> str:
    """The line of section 2 when the GPU caveat of section 12 cannot be checked: ``n`` files of
    the baselines and the runs of the main grid name no GPU (review of wave 3e, B-1)."""
    return (f"- Vorbehalt nicht prüfbar: Ob die Baselines und die Läufe des Hauptrasters alle auf einem GPU-Typ "
            f"liefen, ist unbekannt ({n} Ergebnisdatei(en) ohne GPU-Angabe).")


def _gpu_report(root: Path, pick) -> types.SimpleNamespace:
    """The report of test_collect's planted main grid (12 documents, bootstrap 200 / 100) whose
    result files record the GPU ``pick(stage, arm, seed)`` (``TC.plant_gpu``; None: the
    provenance names no GPU, as the planted files do)."""
    cfg = TC.syn_cfg()
    cfg.eval.bootstrap_reps, cfg.eval.bootstrap_reps_median = 200, 100
    syn = TC.write_world(root, cfg)
    files = TC.gpu_files(syn)
    if pick is not None:
        for stage, items in files.items():
            for arm, seed, path in items:
                TC.plant_gpu(syn, path, pick(stage, arm, seed))
    out = report.run_report(cfg, root)
    rdir = Path(out["report_dir"])
    return types.SimpleNamespace(syn=syn, files=files, out=out, summary=read(rdir / "summary.json"),
                                 text=(rdir / "bericht.md").read_text(encoding="utf-8"))


def _without_gpus(text: str) -> list[str]:
    """The lines of a report without the table "Rechner" (its sentence, the table and the blank
    lines around it), without the GPU caveat next to the verdict and without the line that names
    it as not checkable (:func:`gpu_not_checked`)."""
    lines = text.splitlines()
    at = lines.index(RECHNER)
    assert lines[at + 1] == "" and lines[at + 2].startswith("| Stufe | ") and lines[at + 3].startswith("|---|")
    end = at + 4
    while end < len(lines) and lines[end].startswith("| "):
        end += 1
    assert lines[end] == ""
    lines = lines[:at] + lines[end + 1:]
    if f"- {GPU_CAVEAT}" in lines:
        i = lines.index(f"- {GPU_CAVEAT}")
        if lines[i - 2] == TRIGGERED and lines[i + 1] == "":       # the only caveat: its heading goes with it
            lines[i - 2:i + 2] = ["Kein vorab festgelegter Vorbehalt ist ausgelöst.", ""]
        else:
            del lines[i]
    unchecked = [i for i, line in enumerate(lines) if line.startswith(gpu_not_checked(0).split(" (")[0] + " (")]
    assert len(unchecked) <= 1, unchecked
    for i in unchecked:
        if lines[i - 2] == NOT_CHECKED and lines[i + 1] == "":     # the only one: its heading goes with it
            del lines[i - 2:i + 2]
        else:
            del lines[i]
    return lines


def test_the_report_names_the_gpu_types_and_the_caveat_of_section_12(tmp_path):
    """W3d H.2 (section 12: "Jede Ergebnisdatei hält die GPU ihres Prozesses fest, und der Bericht
    nennt die Typen. Laufen Teile des Hauptrasters auf einem anderen Typ, steht das als Vorbehalt
    neben dem Urteil; das Urteil selbst ändert sich dadurch nicht"), known answers: the training
    of seed 2 (every arm) ran on a second type.  Section 3 has the table "Rechner" (stage x GPU
    type, number of result files), section 2 the caveat next to the verdict, after the caveats of
    the rule; it is no failure of the chain, and the verdict, the analysis, the problems, every
    other table of summary.json and every other line of the report are those of the same world
    on one type."""
    def pick(stage, arm, seed):
        return TC.GPU_B if stage == "training" and seed == 2 else TC.GPU_A
    two = _gpu_report(tmp_path / "two", pick)
    one = _gpu_report(tmp_path / "one", lambda *_: TC.GPU_A)
    cfg = two.syn.cfg
    n_runs = sum(len(cfg.arm_seeds(a.name)) for a in cfg.arms)
    n_seed2 = sum(2 in cfg.arm_seeds(a.name) for a in cfg.arms)
    rows = table_of(section(two.text, 3), "Stufe", TC.GPU_A, TC.GPU_B)
    assert rows == [["Baselines", "1", "0"], ["Training", str(n_runs - n_seed2), str(n_seed2)],
                    ["Auswertung", str(n_runs), "0"], ["Zerlegung", "9", "0"], ["Paar oder Gleichlauf", "6", "0"],
                    ["Vergleich F", "1", "0"]]
    assert RECHNER in section(two.text, 3).splitlines()
    assert table_of(section(one.text, 3), "Stufe", TC.GPU_A) == [
        ["Baselines", "1"], ["Training", str(n_runs)], ["Auswertung", str(n_runs)], ["Zerlegung", "9"],
        ["Paar oder Gleichlauf", "6"], ["Vergleich F", "1"]]
    verdict_part = section(two.text, 2).splitlines()
    assert f"- {GPU_CAVEAT}" in verdict_part
    assert verdict_part.index(TRIGGERED) < verdict_part.index(f"- {GPU_CAVEAT}")
    assert two.summary["tables"]["gpus"]["caveat"] == GPU_CAVEAT
    assert GPU_CAVEAT not in one.text and one.summary["tables"]["gpus"]["caveat"] is None
    # nothing else changes: not the verdict, not the chain, not the analysis, not another line
    assert two.out["verdict"] == one.out["verdict"]
    assert two.summary["analysis"] == one.summary["analysis"]
    assert two.summary["problems"] == one.summary["problems"]
    assert {k: v for k, v in two.summary["tables"].items() if k != "gpus"} == \
        {k: v for k, v in one.summary["tables"].items() if k != "gpus"}
    assert _without_gpus(two.text) == _without_gpus(one.text)
    checks = table_of(section(two.text, 3), "Prüfung", "Zustand")
    assert [r[1] for r in checks] == [r[1] for r in table_of(section(one.text, 3), "Prüfung", "Zustand")]


def test_the_report_names_cpu_and_files_without_a_gpu(tmp_path):
    """W3d H.2: a file without provenance counts as "unbekannt" (the last column; no type, no
    caveat), the comparison on CPU leaves the main grid on one type; with the planted provenance,
    which names no GPU, the table has the column "unbekannt" alone.  In both, a file of the main
    grid names no GPU and at most one type is known, so whether the caveat of section 12 holds is
    unknown and section 2 names it as not checkable, with the number of such files (section 7;
    review of wave 3e, B-1).  Every other line of the report is that of the world on one type."""
    def pick(stage, arm, seed):
        if stage == "comparison":
            return None
        return False if (stage, arm, seed) == ("decomposition", "A2", 1) else TC.GPU_A
    mixed = _gpu_report(tmp_path / "mixed", pick)
    rows = table_of(section(mixed.text, 3), "Stufe", "CPU", TC.GPU_A, "unbekannt")
    assert row(rows, "Zerlegung") == ["Zerlegung", "0", "8", "1"]
    assert row(rows, "Vergleich F") == ["Vergleich F", "1", "0", "0"]
    assert row(rows, "Baselines") == ["Baselines", "0", "1", "0"]
    assert "Messaufbau" not in mixed.text and mixed.summary["tables"]["gpus"]["types"] == [TC.GPU_A]
    plain = _gpu_report(tmp_path / "plain", None)
    assert [r[0] for r in table_of(section(plain.text, 3), "Stufe", "unbekannt")] == [
        "Baselines", "Training", "Auswertung", "Zerlegung", "Paar oder Gleichlauf", "Vergleich F"]
    assert "Messaufbau" not in plain.text
    n_grid = sum(len(plain.files[stage]) for stage in collect.GPU_GRID_STAGES)
    for rep_, n in ((mixed, 1), (plain, n_grid)):
        part = section(rep_.text, 2).splitlines()
        assert part.index(NOT_CHECKED) < part.index(gpu_not_checked(n)) and part[part.index(gpu_not_checked(n)) + 1] == ""
        assert rep_.summary["tables"]["gpus"]["not_checked"] == gpu_not_checked(n)[2:]
    one = _gpu_report(tmp_path / "one", lambda *_: TC.GPU_A)
    assert one.summary["tables"]["gpus"]["not_checked"] is None and "GPU-Angabe" not in one.text
    assert _without_gpus(plain.text) == _without_gpus(one.text)
    # the file without provenance has no commit either, which the head says (as before)
    n_files = mixed.summary["tables"]["provenance"]["n_files"]
    unknown = f"- Code: für 1 von {n_files} Ergebnisdatei(en) ist der Commit unbekannt"
    lines = _without_gpus(mixed.text)
    assert lines.count(unknown) == 1 and unknown not in one.text
    lines.remove(unknown)
    assert lines == _without_gpus(one.text)
    assert mixed.summary["analysis"] == plain.summary["analysis"] == one.summary["analysis"]


def test_the_report_names_the_gpu_caveat_it_cannot_check(tmp_path):
    """Review of wave 3e, B-1 (section 7: "Lässt sich sein Auslöser nicht prüfen, weil ein Wert
    fehlt, und tritt er nach den bekannten Werten nicht schon ein, nennt der Bericht ihn als
    ungeprüft"), known answers: ``baselines.json`` has no provenance, every other file ran on one
    type.  The known types do not trigger the caveat of section 12, but whether the baselines ran
    on the type of the runs is unknown: section 2 names the caveat under "Nicht prüfbare
    Vorbehalte" (the last line there) and says, as for the world on one type, which caveats are
    triggered.  Nothing else changes -- not the verdict, not the analysis, not another line but
    the commit of the baselines, which is unknown too."""
    nogpu = _gpu_report(tmp_path / "nogpu", lambda stage, arm, seed: False if stage == "baselines" else TC.GPU_A)
    one = _gpu_report(tmp_path / "one", lambda *_: TC.GPU_A)
    gpus = nogpu.summary["tables"]["gpus"]
    assert (gpus["types"], gpus["caveat"], gpus["not_checked"]) == ([TC.GPU_A], None, gpu_not_checked(1)[2:])
    part = section(nogpu.text, 2).splitlines()
    at = part.index(gpu_not_checked(1))
    assert part.index(NOT_CHECKED) < at and part[at + 1] == ""
    assert "Messaufbau" not in nogpu.text and "GPU-Angabe" not in one.text
    triggered = [line for line in section(one.text, 2).splitlines() if line == TRIGGERED or
                 line == "Kein vorab festgelegter Vorbehalt ist ausgelöst."]
    assert triggered and [line for line in part if line in triggered] == triggered
    assert nogpu.out["verdict"] == one.out["verdict"]
    assert nogpu.summary["analysis"] == one.summary["analysis"]
    lines, base = _without_gpus(nogpu.text), _without_gpus(one.text)
    extra = [line for line in lines if line not in base]
    n_files = nogpu.summary["tables"]["provenance"]["n_files"]
    assert extra == [f"- Code: für 1 von {n_files} Ergebnisdatei(en) ist der Commit unbekannt"], extra
    lines.remove(extra[0])
    assert lines == base


def test_the_machines_table_of_a_report_without_the_rule(tmp_path):
    """The table "Rechner" stands in section 3 also when there is no measuring chain (a design
    without a budget arm): the files that were read; without any, "keine Ergebnisdatei gelesen"."""
    cfg = TC.syn_cfg(only_cap=True)
    syn = TC.Synthetic(tmp_path, cfg, TC.planted_truth())
    for seed in cfg.arm_seeds("A1"):
        syn.write_run("A1", seed)
    syn.write_baselines()
    syn.write_selfcheck()
    for seed in cfg.arm_seeds("A1"):
        TC.plant_gpu(syn, syn.paths.eval_json(seed, "A1"), None if seed == 1 else TC.GPU_A)
    text = (Path(report.run_report(cfg, tmp_path)["report_dir"]) / "bericht.md").read_text(encoding="utf-8")
    three = section(text, 3)
    assert "nicht gelaufen: ohne Auswertung nach der Regel gibt es keine Messkette" in three
    assert table_of(three, "Stufe", "CPU", TC.GPU_A, "unbekannt") == [
        ["Baselines", "0", "0", "1"], ["Training", "0", "0", "3"], ["Auswertung", "1", "2", "0"],
        ["Zerlegung", "0", "0", "0"], ["Paar oder Gleichlauf", "0", "0", "0"], ["Vergleich F", "0", "0", "0"]]
    assert "Messaufbau" not in text and "GPU-Angabe" not in text     # not the main grid: no caveat
    empty = report._machines({"tables": {"gpus": {"stages": {s: {} for s in collect.GPU_STAGES}, "types": [],
                                                    "caveat": None, "not_checked": None}}})
    assert empty == [RECHNER, "", *report.not_run("keine Ergebnisdatei gelesen")]


# =========================================================================== wave 3e: calibration, r*
def test_a_calibration_with_a_missing_value_has_its_factor_3_unknown(tmp_path):
    """W3e B.3 (section 7: "Lässt sich sein Auslöser nicht prüfen, weil ein Wert fehlt, ..., nennt
    der Bericht ihn als ungeprüft"): the run of Arm 1 of the calibration has no n80 (its
    evaluation records none).  The check of n80 fails, so the calibration has failed; whether a
    value lies outside a factor 3 is unknown -- the known values lie inside -- so
    ``calibration.json`` says None (it used to say False, "no value outside"), section 10 says
    "unbekannt", and the main grid that started with it has a failed calibration in its chain and
    names the caveat on the factor 3 as not checkable instead of dropping it."""
    truth = TC.planted_truth()
    main = TC.syn_cfg()
    main.eval.bootstrap_reps, main.eval.bootstrap_reps_median = 200, 100
    cal = TC.syn_cfg("calib", seeds=(0,), only_cap=True, reference=dict(gates.TABLE7),
                     pilot=PilotCfg(seed=100, steps=10))
    syn = TC.Synthetic(tmp_path, cal, truth)
    syn.write_run("A1", 0)
    syn.write_baselines()
    syn.write_selfcheck()
    _put(RunPaths.make(tmp_path, "calib").pilot_choice_json, _pilot_choice())
    ev = read(syn.paths.eval_json(0, "A1"))
    del ev["credit"]["n80_pos_median"]
    syn.put_json(syn.paths.eval_json(0, "A1"), ev)
    out = report.run_report(cal, tmp_path)
    cj = read(Path(out["report_dir"]) / "calibration.json")
    assert (cj["passed"], cj["outside_factor3"], cj["outside_factor3_values"], cj["pending"], cj["missing"]) == (
        False, None, [], [], ["n80"])
    assert cj["checks"] == {"KN": True, "KA": True, "n80": False, "cancellation": True, "cap_holds": True,
                            "scale": True}
    line = "Kalibrierung bestanden: nein; außerhalb eines Faktors 3: unbekannt."
    assert line in section((Path(out["report_dir"]) / "bericht.md").read_text(encoding="utf-8"), 10).splitlines()

    started = TC.Synthetic(tmp_path, main, truth).write(calibration=False)
    assert started.cal_fp == pins.calibration_fingerprint(cj)
    res = report.run_report(main, tmp_path)
    s = read(Path(res["report_dir"]) / "summary.json")
    assert s["analysis"]["chain"]["calibration"] == "fail"
    assert {k: s["analysis"]["chain_details"]["calibration"][k] for k in ("passed", "outside_factor3")} == \
        {"passed": False, "outside_factor3": None}
    factor3 = [c for c in s["analysis"]["caveats_not_checked"] if "außerhalb eines Faktors 3" in c]
    assert len(factor3) == 1 and factor3[0].startswith("Vorbehalt nicht prüfbar")
    assert not any("Tabelle 7" in c for c in s["analysis"]["notes"])        # not triggered: unknown
    main_text = (Path(res["report_dir"]) / "bericht.md").read_text(encoding="utf-8")
    assert line in section(main_text, 10).splitlines() and f"- {factor3[0]}" in main_text.splitlines()


M_STAR_LINE = "- M* (Maße mit belegter, relevanter Lücke, l_m ≥ 0,10; leer, solange E2 nicht erfüllt ist): "
M_L_LINE = ("- M_L (Maße mit belegter Lücke, ohne die weiteren Bedingungen von E2; gegen ihre Lücken messen E1 „klein“, "
            "E4 „verzichtbar“ und M_D den Schaden beim Entfernen des Blocks): ")


def test_the_report_names_m_star_and_m_l_apart():
    """Review of wave 3e, B-2 (wave 3e A.2: E1 "klein", E4 "verzichtbar" and M_D measure the
    removal damage against the gaps of M_L, the measures whose gap is shown by the test E2 applies
    to it, whatever the state of E2; M* stays the set of E2, empty unless E2 is met), known
    answers: in the world of test_endpoints_e1_e2_e4 in which E2 fails only by the budget parity on
    the evaluation documents (A2 at 110 % of A1's active neurons) and the block's removal costs at
    least half of each gap, M* is empty and M_L is KA and KN, against which M_D holds both and E4
    "verzichtbar" is not refuted.  Section 5 labels M* as the measures with a shown, relevant gap,
    empty while E2 is not met, and names M_L with what it is read for; in the clear "Ja" world both
    hold KA and KN, and with the switch ``sesoi: wortlaut`` the label of M* says l_m ≥ 0,10 is
    dropped."""
    name = "a2_half_the_gap_e2_fails_by_parity"
    res = E.result(name)
    gap, few = res["main"]["gap"], res["main"]["few_components"]
    assert (gap["M_star"], gap["M_L"], few["M_D"]) == ([], ["KA", "KN"], ["KA", "KN"]), (gap, few)
    assert res["conditions"]["gap"] == "unclear" and res["conditions"]["few_components"] == "pass", res["conditions"]
    lines = report._endpoints(res, [], {"bundle": E.bundle(name)})
    stars = [ln for ln in lines if ln.startswith("- M* (")]
    assert len(stars) == 1 and stars[0].startswith(M_STAR_LINE + "[]; belegt negative Lücke: []; "), stars
    at = lines.index(stars[0])
    assert lines[at + 1] == M_L_LINE + "[KA; KN]", lines[at + 1]
    assert any(ln.startswith("- c je Seed") and "M_D: [KA; KN]; verzichtbar nein" in ln for ln in lines), lines
    yes = T.analyse(T.make_bundle())
    assert (yes["verdict"], yes["main"]["gap"]["M_star"], yes["main"]["gap"]["M_L"]) == ("ja", ["KA", "KN"], ["KA", "KN"])
    lines = report._endpoints(yes, [], {"bundle": T.make_bundle()})
    assert [ln for ln in lines if ln.startswith(("- M* (", "- M_L ("))] == [
        lines[lines.index(M_L_LINE + "[KA; KN]") - 1], M_L_LINE + "[KA; KN]"]
    assert lines[lines.index(M_L_LINE + "[KA; KN]") - 1].startswith(M_STAR_LINE + "[KA; KN]; ")
    assert report.m_star_label({"rule": dict(endpoints.RULE_DEFAULTS, sesoi="wortlaut")}) == (
        "M* (Maße mit belegter Lücke, ohne l_m ≥ 0,10 nach dem Schalter `sesoi: wortlaut`; leer, solange E2 nicht "
        "erfüllt ist)")
    assert report.m_star_label({}) == report.m_star_label({"rule": endpoints.RULE_DEFAULTS}) == M_STAR_LINE[2:-2]


def _r_star_line(res: dict, bundle: dict) -> str:
    lines = report._endpoints(res, [], {"bundle": bundle})
    hits = [ln for ln in lines if ln.startswith("- r* (kleinster tragender Rang): ")]
    assert len(hits) == 1
    return hits[0]


def _without_rank_0(b):
    b["arms"].pop("A3")
    b["chain"]["cap"].pop("A3")


@pytest.mark.parametrize("world, line", [
    # A2 trained out, every rank carries: r* = 0, no reason, nothing withdrawn
    ("ja", "- r* (kleinster tragender Rang): 0, unbekannt: nein; tragende Ränge: [0; 1; 2; 4; 8]; gekürzte Ränge: []"),
    # rank 0 (A3) delivered nothing, ranks 1 to 8 carry (test_endpoints_robust F4)
    ("smaller_rank", "- r* (kleinster tragender Rang): –, unbekannt: ja, weil ein kleinerer Rang fehlt (weder "
                     "gelaufen und auswertbar noch nach Abschnitt 12 gekürzt); tragende Ränge: [1; 2; 4; 8]; "
                     "gekürzte Ränge: []"),
    # A2's objective 10 % above A1's in every seed: not trained out, every rank that carries by the tests withdrawn
    ("not_trained_out", "- r* (kleinster tragender Rang): –, unbekannt: ja, weil A2 nicht austrainiert ist; tragende "
                        "Ränge: []; zurückgezogen (A2 nicht austrainiert): [0; 1; 2; 4; 8]; gekürzte Ränge: []"),
    # A2's objective unknown in seed 1: whether it is trained out is unknown
    ("unknown", "- r* (kleinster tragender Rang): –, unbekannt: ja, weil unbekannt ist, ob A2 austrainiert ist; "
                "tragende Ränge: []; zurückgezogen (unbekannt, ob A2 austrainiert ist): [0; 1; 2; 4; 8]; gekürzte "
                "Ränge: []"),
])
def test_the_r_star_line_says_why_r_star_is_unknown(world, line):
    """W3e B.6: next to "unbekannt" the r* line gives the rule's reason (``r_star_unknown_reason``:
    "weil A2 nicht austrainiert ist", "weil ein kleinerer Rang fehlt"), and next to "tragende
    Ränge" the ranks withdrawn because A2 is not trained out
    (``carrying_ranks_withdrawn_not_trained_out``; section 4: then no rank carries) -- before, the
    line said "unbekannt: ja; tragende Ränge: []" without either.  Known answers of the endpoint
    tests' worlds (test_endpoints_robust F4, test_endpoints_rule_variants_gates R.1)."""
    if world == "ja":
        b = T.bundle_of("ja")
    elif world == "smaller_rank":
        b = R.make_bundle(f={"path": lambda r, p: 0.1 if r == 0 else 0.95}, mutate=_without_rank_0)
    elif world == "not_trained_out":
        b = T.make_bundle(objectives={"A2": 1.1})
    else:
        b = T.make_bundle(mutate=T.objective_of_a2_unknown_in_seed_1)
    res = T.analyse(copy.deepcopy(b))
    main = res["main"]
    assert main["r_star_unknown_reason"] == {"ja": None, "smaller_rank": "smaller_rank"}.get(world, "not_trained_out")
    assert main["budget_arm_trained_out"] is {"not_trained_out": False, "unknown": None}.get(world, True)
    assert _r_star_line(res, b) == line
