"""The report of one experiment, built on CPU from the result files alone.

:func:`run_report` ``(cfg, out_root, force=False, seeds=None)`` collects the result files
(:func:`dauerfeuer.collect.collect`), applies the decision rule (``endpoints.analyse`` with
``eval.bootstrap_reps``, ``eval.bootstrap_reps_median`` and ``eval.bootstrap_seed``) when the
design names a cap and a budget arm (otherwise the experiment is only described), and writes
into ``RunPaths.report_dir`` (a report on a subset of the seeds, an interim report that is no
finding, into its subdirectory ``seeds_<s1>_<s2>_...``):

    summary.json      everything machine-readable: ``analysis`` (the result of
                      ``endpoints.analyse`` with the switches of the decision rule,
                      ``rule=dataclasses.asdict(cfg.rule)``; None without a bundle), ``rule``
                      (those switches), ``seed_criteria`` (:func:`seed_criteria`), ``tables``,
                      ``pilot``, ``calibration``, ``problems``, ``n_problems``, ``inputs``
                      (SHA-256 of every file read),
                      ``config_sha256``, ``code_sha256`` (:func:`code_sha256`), ``seeds`` (the
                      seeds the report covers, config order) and ``bootstrap``; no time
                      stamp, so the same inputs give the same file
    bericht.md        the German report (:func:`render`), sections 1 to 11
    calibration.json  only for an experiment with ``design.reference`` (the calibration run):
                      the calibration check of ``collect`` (``gates.calibration_check`` plus the
                      values read)

With ``force=False`` nothing is recomputed when ``summary.json`` records the same inputs,
configuration hash and code hash and every output exists; the stored result is returned with
``skipped`` True.  The result files are read and hashed in either case: that is how a change is
seen.  This module and everything it imports work without torch.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any

import numpy as np

from . import collect, endpoints, stats, verdict
from .config import ExperimentCfg
from .paths import RunPaths

# the files whose code decides what the report says (the code hash of summary.json): every module
# of the package the report path imports, and data.py, whose POOL_FORMAT_VERSION collect reads
# from the source (importing data.py imports torch)
CODE_MODULES = ("__init__.py", "collect.py", "report.py", "endpoints.py", "stats.py", "verdict.py", "gates.py",
                "config.py", "paths.py", "pins.py", "data.py")
OUTPUTS = ("summary.json", "bericht.md")
SIDE_NAME = {"q": "Query", "k": "Key"}
# the switches of the decision rule (config.RULE_VALUES; docs/praeregistrierung.md, section 13): per
# key the name of the row of section 13 and, per value, what it says (the first value is the default,
# the "Vorgabe"); tests/test_report.py checks that every value of config.RULE_VALUES has its text
RULE_SWITCHES = {
    "seed_criterion": ("Seed-Kriterium", {
        "wortlaut_plus": "Wortlaut des Auftrags plus Vorzeichen und gepaarter t-Test",
        "vorzeichen_t": "nur Vorzeichen und gepaarter t-Test"}),
    "sesoi": ("Kleinster relevanter Effekt", {
        "an": "eine belegte Lücke unter 10 % ist ein Nein",
        "wortlaut": "jede Lücke über dem Seed-Rauschen zählt"}),
    "uncovered_blocks": ("Nachbarn ohne Vergleich", {
        "nicht_erfuellt": "ist die Spezifität nicht prüfbar, ist E4 nicht erfüllt",
        "vorbehalt": "Blöcke ohne Vergleichsmenge bleiben außen vor, ihr Anteil steht als Vorbehalt neben dem Urteil"}),
    "block_path": ("Block und Pfad", {
        "vorbehalt": "F zwischen Block und Pfad ist ein Vorbehalt",
        "bedingung": "F zwischen Block und Pfad ist Teil der Bedingung Unterraum"}),
    "negative_gap_lock": ("Sperre „L_m < 0 belegt“", {
        "belegt": "E2 ist weder erfüllt noch widerlegt, solange für ein Maß L_m < 0 belegt ist",
        "jeder_seed": "die Sperre greift nur, wenn L_m < 0 zusätzlich in jedem Seed als Punktschätzung gilt"}),
}
# the stages of a block replacement (endpoints.STAGES[1:]) as column heads
STAGE_HEAD = {"none": "entfernt (`none`)", "mean": "`mean`", "r1": "`r1`", "r2": "`r2`", "r4": "`r4`", "r8": "`r8`"}
# the stages of the table "Rechner" (collect.GPU_STAGES) by their German names
GPU_STAGE_NAME = {"baselines": "Baselines", "training": "Training", "evaluation": "Auswertung",
                  "decomposition": "Zerlegung", "paircheck": "Paar oder Gleichlauf", "comparison": "Vergleich F"}
MEASURE_NAME = {"KN": "KN (nächstes Token)", "KA": "KA (Attention)"}
RANK_NAME = {"0": "0 (statischer Bias)"}
# what a test key of a family means (the key without the prefix of its reading)
TEST_MEANING = (
    (re.compile(r"^DC_(q|k)$"), "E1: Kreditanteil der dichten Neuronen an den starken Links mit positiver Masse, "
                                "{0}-Seite"),
    (re.compile(r"^L_(KN|KA)$"), "E2: Lücke KL(Deckel) − KL(Budget), {0}"),
    (re.compile(r"^l_(KN|KA)$"), "E2: Lücke relativ zu KL(Deckel), {0}"),
    (re.compile(r"^S_(KN|KA)$"), "E4: Schaden durch Entfernen des dichten Blocks (KL ohne Block − KL unverändert), {0}"),
    (re.compile(r"^SK_(KN|KA)$"), "E1/E4: dieser Schaden relativ zur KL des unveränderten Budget-Arms, {0}"),
    (re.compile(r"^rho8_(KN|KA)$"), "E4: Restschaden nach Ersatz durch Rang 8 relativ zum Schaden ohne Block, {0}"),
    (re.compile(r"^R_(KN|KA)_r(\d+)$"), "E3: zurückgeholter Anteil der Lücke, Pfad vom Rang {1}, {0}"),
    (re.compile(r"^D_(KN|KA)_r(\d+)$"), "Kapazität: KL(Kontrolle) − KL(Pfad), Rang {1}, {0}"),
    (re.compile(r"^d_(KN|KA)_r(\d+)$"), "Kapazität: dieser Vorsprung relativ zur Lücke, Rang {1}, {0}"),
    (re.compile(r"^cancellation_r(\d+)$"), "E5: relative Änderung der Auslöschung (Median über Links), Pfad vom "
                                           "Rang {0} gegen Deckel"),
    (re.compile(r"^n80_r(\d+)$"), "E5: relative Änderung von n80 (Median über Links), Pfad vom Rang {0} gegen Deckel"),
)
# tests whose ``per_seed`` is not one value per seed: E5 compares the mean over the seeds of the
# per-seed medians over links, and the rule code stores that one value (endpoints.add_readability_tests)
NOT_PER_SEED = re.compile(r"^E5:")
# which neighbour draws count in E4 (endpoints.neighbor_specificity; prereg section 6, "Nachbarn")
COUNTING_DRAW = ("Eine Ziehung zählt, wenn ihr Entfernen die Attention-KL um mehr als 0,1 % von KA(A2) erhöht "
                 "(Mittel über Seeds und Dokumente), wenn auch das Entfernen der dichten Blöcke in denselben Heads die "
                 "Attention-KL um mehr als 0,1 % von KA(A2) erhöht, gemessen wie bei der Ziehung (bei einem kleineren "
                 "Schaden wäre ihr Restschaden ein Verhältnis aus Rauschen), und wenn der Restschaden der Ziehung und "
                 "der der dichten Blöcke bei c(σ) bekannt sind. Gemessen wird beides als Summe der Änderungen der "
                 "Attention-KL je Head über die gedeckten Heads der Ziehung, mit Vorzeichen, geteilt durch die Zahl "
                 "aller Heads der Schicht.")
# German for the English wordings of the rule code that the report shows: the reasons of the
# subspace state and of the neighbour specificity, the note of the start variant, the items of
# the completeness check and the cuts that section 12 does not allow (endpoints.cuts_not_allowed).
# Any other text is shown as it is, marked as the rule code's wording.
_SEEDS = r"(\[[^\]]*\])"            # a list of seeds as the rule code writes it, e.g. [0, 1, 2]
RULE_TEXT = (
    (re.compile(r"^no subspace comparison$"), "kein Vergleich der Funktion über Seeds"),
    (re.compile(r"^no neighbour draws$"), "keine Nachbarziehungen"),
    (re.compile(r"^no seed has a dense block$"), "kein Seed hat einen dichten Block"),
    (re.compile(r"^c\(σ\) is not defined in a seed with a dense block$"),
     "c(σ) ist in einem Seed mit dichtem Block nicht definiert"),
    (re.compile(r"^the neighbour draws per query head are missing or not in the planned form \((.+)\)$"),
     "die Nachbarziehungen je Query-Head fehlen oder haben nicht die geplante Form ({0})"),
    (re.compile(r"^whether the neighbour control of every seed with a dense block may be used is unknown "
                r"\(links_differ is not in the planned form\)$"),
     "ob die Nachbarkontrolle jedes Seeds mit dichtem Block verwendet werden darf, ist unbekannt (links_differ hat "
     "nicht die geplante Form)"),
    (re.compile(r"^the neighbour control of a seed with a dense block is not used: the strong links of its evaluation "
                r"are not those of baselines\.json$"),
     "die Nachbarkontrolle eines Seeds mit dichtem Block wird nicht verwendet: die starken Links seiner Auswertung "
     "sind nicht die von baselines.json"),
    (re.compile(r"^the share of the dense credit without comparison set is missing$"),
     "der Anteil des dichten Kredits ohne Vergleichsmenge fehlt"),
    (re.compile(r"^the share of the damage without comparison set is missing$"),
     "der Anteil des Schadens S_KA(nichts) ohne Vergleichsmenge fehlt"),
    (re.compile(r"^fewer than half of the planned draws count$"), "weniger als die Hälfte der geplanten Ziehungen zählt"),
    (re.compile(r"^no draw counts in some seed$"), "in einem Seed zählt keine Ziehung"),
    (re.compile(r"^blocks with more than half of the dense credit have no comparison set$"),
     "Blöcke mit mehr als der Hälfte des dichten Kredits haben keine Vergleichsmenge"),
    (re.compile(r"^blocks without comparison set carry more than half of the damage S_KA\(nichts\)$"),
     "Blöcke ohne Vergleichsmenge tragen mehr als die Hälfte des Schadens S_KA(nichts)"),
    (re.compile(r"^(\S+) does not hold budget parity$"),
     "{0} hält die Budget-Parität nicht ein: die Variante gilt als gelaufen, ohne zu widersprechen"),
    (re.compile(r"^(\S+) did not run$"), "{0} ist nicht gelaufen"),
    (re.compile(r"^(\S+) ran with the seeds (\[.*\]), not (\[.*\])$"), "{0} lief mit den Seeds {1}, nicht mit {2}"),
    (re.compile(r"^(\S+): KL (KN|KA), reading (\S+)$"), "{0}: KL {1} der Lesart {2} fehlt"),
    (re.compile(r"^the design has (\d+) seeds, the bundle (\d+)$"), "das Design hat {0} Seeds, das Bündel {1}"),
    (re.compile(r"^(\S+) has no arm in the configuration; section 12 never cuts it$"),
     "{0} hat keinen Arm in der Konfiguration; Abschnitt 12 kürzt diese Rolle nie"),
    (re.compile(r"^(\S+) \((\S+)\) is not in the plan; section 12 never cuts it$"),
     "{0} ({1}) steht nicht im Plan; Abschnitt 12 kürzt diesen Arm nie"),
    (re.compile(rf"^(\S+) \((\S+)\) is planned for the seeds {_SEEDS}, not for every seed {_SEEDS}; section 12 never "
                r"cuts it$"),
     "{0} ({1}) ist für die Seeds {2} geplant, nicht für jeden Seed {3}; Abschnitt 12 kürzt diesen Arm nie"),
    (re.compile(r"^the ranks 2 and 4 are cut in part: (\[.*\]) not in the plan, (\[.*\]) in it; section 12 cuts the "
                r"four arms only together, so the ranks of the arms not in the plan did not run$"),
     "die Ränge 2 und 4 sind zum Teil gekürzt: {0} nicht im Plan, {1} im Plan; Abschnitt 12 kürzt die vier Arme nur "
     "zusammen, die Ränge der Arme außerhalb des Plans sind also nicht gelaufen"),
    (re.compile(rf"^(\S+) is planned for the seeds {_SEEDS}, not for every seed {_SEEDS}; section 12 cuts no seed of "
                r"it$"),
     "{0} ist für die Seeds {1} geplant, nicht für jeden Seed {2}; Abschnitt 12 kürzt keinen Seed dieses Arms"),
)


# ============================================================================ formatting
def fmt(x: Any, digits: int = 4) -> str:
    """A value for the German text: numbers with ``digits`` significant digits and a decimal
    comma, NaN (also as the JSON string "NaN") as "unbekannt", booleans as ja / nein, None as
    "–", lists in brackets separated by "; ", mappings as "key: value; ..."."""
    if x is None:
        return "–"
    if isinstance(x, (bool, np.bool_)):
        return "ja" if x else "nein"
    if isinstance(x, str):
        if x not in collect.NONFINITE:
            return x
        x = collect.NONFINITE[x]
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if isinstance(x, (float, np.floating)):
        x = float(x)
        if math.isnan(x):
            return "unbekannt"
        if math.isinf(x):
            return "∞" if x > 0 else "−∞"
        return f"{x:.{digits}g}".replace(".", ",")
    if isinstance(x, np.ndarray):
        return fmt(x.tolist(), digits)
    if isinstance(x, (list, tuple)):
        return "[" + "; ".join(fmt(v, digits) for v in x) + "]"
    if isinstance(x, dict):
        return "; ".join(f"{k}: {fmt(v, digits)}" for k, v in x.items()) if x else "–"
    raise TypeError(f"no German format for {type(x).__name__}")


def state(s: Any) -> str:
    """German name of a condition state; "fehlt" for None or an unknown value."""
    return verdict.STATE_LABELS.get(s, "fehlt") if isinstance(s, str) else "fehlt"


def not_run(reason: str) -> list[str]:
    return [f"nicht gelaufen: {reason}", ""]


def table(header: list[str], rows: list[list[Any]], empty: str) -> list[str]:
    """A Markdown table (each value through :func:`fmt` unless it is text already); without rows
    the line "nicht gelaufen: <empty>"."""
    if not rows:
        return not_run(empty)

    def cell(v: Any) -> str:
        return (v if isinstance(v, str) else fmt(v)).replace("|", "\\|").replace("\n", " ")
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(cell(v) for v in row) + " |" for row in rows]
    return out + [""]


def meaning(key: str) -> str:
    """German meaning of a test key (``main:L_KA``, ``cap5:DC_q``, ``E5:n80_r2``, ...)."""
    bare = key.split(":", 1)[1] if ":" in key else key
    for pattern, text in TEST_MEANING:
        hit = pattern.match(bare)
        if hit:
            return text.format(*[MEASURE_NAME.get(g, SIDE_NAME.get(g, RANK_NAME.get(g, g))) for g in hit.groups()])
    return bare


def flat(obj: Any, prefix: str = "") -> list[tuple[str, Any]]:
    """Nested mappings as (dotted key, leaf) pairs; lists are leaves."""
    if isinstance(obj, dict):
        out: list[tuple[str, Any]] = []
        for k, v in obj.items():
            out += flat(v, f"{prefix}.{k}" if prefix else str(k))
        return out
    return [(prefix, obj)]


def mean_sd(entry: dict | None) -> str:
    """"mean ± sd (n = ...)" of a ``collect.seed_stats`` entry."""
    if not entry or entry.get("mean") is None:
        return "–"
    text = fmt(entry["mean"])
    if entry.get("sd") is not None:
        text += f" ± {fmt(entry['sd'])}"
    return f"{text} (n = {entry.get('n')})"


def interval(t: dict) -> str:
    return f"[{fmt(t.get('lo'))}; {fmt(t.get('hi'))}]"


def rule_text(text: str) -> str:
    """German for an English wording of the rule code (:data:`RULE_TEXT`; a role without arm,
    "(no arm)" in the rule code, as "(kein Arm)"); any other text as it is, in quotes and marked
    "(Wortlaut des Regelcodes)"."""
    for pattern, german in RULE_TEXT:
        hit = pattern.match(text)
        if hit:
            return german.format(*[g.replace(" (no arm)", " (kein Arm)") for g in hit.groups()])
    return f"„{text}“ (Wortlaut des Regelcodes)"


def cut_items(items: list[str]) -> list[str]:
    """The cuts that section 12 does not allow (``plan["not_allowed"]``, the rule code's English
    items) in German (:func:`rule_text`), each in quotes: an item may hold a "; " itself."""
    return [t if t.startswith("„") else f"„{t}“" for t in map(rule_text, items)]


def established(t: dict) -> str:
    """The cell "belegt" of a test (section 4, "Belegt": the Holm-adjusted test rejects and the
    estimate lies on that side of the null value, ``stats.established``): "ja, über dem
    Nullwert", "ja, unter dem Nullwert" or "nein"."""
    est = stats.Estimate(**{f.name: t[f.name] for f in dataclasses.fields(stats.Estimate)})
    if stats.established(est, t, ">"):
        return "ja, über dem Nullwert"
    if stats.established(est, t, "<"):
        return "ja, unter dem Nullwert"
    return "nein"


def tests_table(tests: dict, empty: str) -> list[str]:
    """The tests of one family: estimate, 95 % percentile interval, null value, p, Holm-adjusted
    p, whether and on which side it is established (:func:`established`), the values per seed
    ("nur gesamt" for the tests of :data:`NOT_PER_SEED`)."""
    rows = [[f"`{key}`", meaning(key), t.get("value"), interval(t), t.get("null"), t.get("p"), t.get("p_adj"),
             established(t), "nur gesamt" if NOT_PER_SEED.match(key) else t.get("per_seed")]
            for key, t in tests.items()]
    return table(["Test", "Bedeutung", "Schätzwert", "Intervall", "Nullwert", "p", "p (Holm)", "belegt", "je Seed"],
                 rows, empty)


# ============================================================================ seed criterion
def seed_criteria(bundle: dict | None, rule: dict | None = None) -> list[dict]:
    """The parts of the seed criterion (``stats.seed_criterion``) for the comparisons the rule
    makes in the main reading, per measure, on the per-seed means over the documents of the
    primary reading (``arms[arm]["kl"]["primary"][m].mean(axis=1)``): cap against budget arm
    (E2), the mean of cap and budget arm against each path arm (E3), each capacity control
    against its path arm (capacity).  Only pairs whose arms are both in the bundle with the
    same seeds; whether the rule uses a pair (the arm counts for its rank) is in the analysis.
    ``met`` follows the switch ``seed_criterion`` of ``rule`` (the decision rule's switches,
    docs/praeregistrierung.md, section 13; None: the defaults), passed to
    ``stats.seed_criterion`` as its ``mode``: with ``wortlaut_plus`` all three parts hold, with
    ``vorzeichen_t`` the same sign in every seed and the paired t-test; every entry names the
    switch under ``mode``."""
    if bundle is None:
        return []
    mode = (rule or {}).get("seed_criterion", "wortlaut_plus")
    d, arms = bundle["design"], bundle["arms"]

    def per_seed(name: str | None, m: str) -> tuple[list, np.ndarray] | None:
        arm = arms.get(name) if name is not None else None
        x = None if arm is None else (arm["kl"].get("primary") or {}).get(m)
        if x is None:
            return None
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[0] != len(arm["seeds"]):
            raise ValueError(f"{name}: primary {m} has shape {x.shape}, expected [{len(arm['seeds'])}, D]")
        return [int(s) for s in arm["seeds"]], x.mean(axis=1)

    out = []
    for m in collect.MEASURES:
        cap, budget = per_seed(d["cap"], m), per_seed(d["budget"], m)
        pairs = []
        both = cap is not None and budget is not None and cap[0] == budget[0]
        if both:
            pairs.append(("E2", "Deckel gegen Budget", d["cap"], d["budget"], cap[1], budget[1]))
        for r in sorted(d["path"]):
            path = per_seed(d["path"][r], m)
            if path is None:
                continue
            if both and path[0] == cap[0]:
                pairs.append(("E3", f"Mittel aus Deckel und Budget gegen Pfad Rang {r}",
                              f"({d['cap']} + {d['budget']}) / 2", d["path"][r], 0.5 * (cap[1] + budget[1]), path[1]))
            ctrl = per_seed(d["capacity"].get(r), m)
            if ctrl is not None and ctrl[0] == path[0]:
                pairs.append(("Kapazität", f"Kontrolle gegen Pfad Rang {r}", d["capacity"][r], d["path"][r], ctrl[1],
                              path[1]))
        for endpoint, what, a, b, xa, xb in pairs:
            out.append({"endpoint": endpoint, "what": what, "measure": m, "a": a, "b": b,
                        **stats.seed_criterion(xa, xb, mode=mode)})
    return out


# ============================================================================ sections
def rule_switches(rule: dict) -> list[str]:
    """One line per switch of the decision rule (:data:`RULE_SWITCHES`, the order of section 13):
    the row of section 13, "Vorgabe" or "Alternative" with the value, and what it says."""
    out = []
    for key, (name, values) in RULE_SWITCHES.items():
        value = rule[key]
        if value not in values:
            raise ValueError(f"rule.{key} {value!r} is not one of {list(values)}")
        kind = "Vorgabe" if value == next(iter(values)) else f"**Alternative** `{key}: {value}`"
        out.append(f"{name}: {kind} ({values[value]})")
    return out


def _head(cfg: ExperimentCfg, col: dict, subset: list[int] | None = None) -> list[str]:
    prov = col["tables"]["provenance"]
    model = f"`{cfg.model.name}`" + (f", Revision `{cfg.model.revision}`" if cfg.model.revision else "")
    every = ", ".join(str(s) for s in cfg.seeds)
    seeds = (f"- Seeds: {every}" if subset is None else
             f"- Seeds: **Zwischenstand: nur die Seeds {', '.join(map(str, subset))}; kein Befund.** Der Befund ist der "
             f"Bericht über alle geplanten Seeds in `report/`. (Geplant sind die Seeds {every}.)")
    lines = ["## 1. Kopf", "",
             f"- Experiment: `{cfg.name}`",
             f"- Konfiguration (SHA-256): `{collect.config_sha256(cfg)}`",
             f"- Modell: {model}, ersetzte Schicht {cfg.model.layer}",
             seeds,
             "- Schalter der Entscheidungsregel (Abschnitt 13, Abschnitt `rule` der Konfiguration):",
             *[f"  - {line}" for line in rule_switches(dataclasses.asdict(cfg.rule))]]
    if prov["n_files"] == 0:
        lines.append("- Code und Datum: keine Ergebnisdatei mit Herkunftsangabe gelesen")
    else:
        commits = ", ".join(f"`{c}`" for c in prov["commits"])
        tree = ("mindestens eine Datei aus einem Arbeitsbaum mit nicht festgeschriebenen Änderungen" if prov["dirty"]
                else "sauberer Arbeitsbaum")
        if prov["n_commits"] > 1:
            lines.append(f"- Code: **Ergebnisse aus {prov['n_commits']} verschiedenen Commits gemischt**: {commits} "
                         f"({tree})")
        elif prov["n_commits"] == 1:
            lines.append(f"- Code: Commit {commits} ({tree})")
        if prov["unknown"]:
            lines.append(f"- Code: für {prov['unknown']} von {prov['n_files']} Ergebnisdatei(en) ist der Commit "
                         "unbekannt")
        when = ("Zeitpunkt nicht festgehalten" if prov["first_utc"] is None
                else f"geschrieben {prov['first_utc']} bis {prov['last_utc']} (UTC)")
        lines.append(f"- Ergebnisdateien: {prov['n_files']}, {when}")
    return lines + [""]


# the heading of section 2 and the sentence under it by ``design.kind`` (None: a design built in
# code without a kind, which is not the main grid either)
KIND_HEADING = {
    "main_grid": ("", None),
    "exploratory": (" (Explorativ (Abschnitt 9): kein Urteil im Sinn der Präregistrierung)",
                    "Dieses Experiment ist explorativ (Abschnitt 9; design.kind exploratory): die Regel wird angewandt, "
                    "ihr Ergebnis ist kein Urteil im Sinn der Präregistrierung."),
    "smoke": (" (Funktionstest der Regel, kein Befund)",
              "Dieses Experiment ist der Funktionstest (design.kind smoke): ein Urteil hier prüft nur, dass die Regel "
              "läuft, und ist kein Befund."),
    "calibration": (" (Funktionstest der Regel, kein Befund)",
                    "Dieses Experiment ist die Kalibrierung (design.kind calibration), nicht das Hauptraster: ein Urteil "
                    "hier prüft nur, dass die Regel läuft, und ist kein Befund."),
    None: (" (Funktionstest der Regel, kein Befund)",
           "Das Design nennt keine Art (design.kind) und ist damit nicht das Hauptraster: ein Urteil hier prüft nur, "
           "dass die Regel läuft, und ist kein Befund."),
}


def _verdict(cfg: ExperimentCfg, res: dict | None, col: dict | None = None) -> list[str]:
    """Section 2.  ``col``: the collected data, whose caveat of section 12 on the GPU types
    (``tables["gpus"]["caveat"]`` of ``collect``) stands next to the verdict, after the caveats of
    the rule (it changes no verdict); where its trigger cannot be checked because a file names no
    GPU (``tables["gpus"]["not_checked"]``), that line follows the caveats of the rule that cannot
    be checked (section 7; review of wave 3e, B-1)."""
    suffix, sentence = KIND_HEADING[cfg.design.kind]
    lines = ["## 2. Urteil" + suffix, ""]
    if sentence:
        lines += [sentence, ""]
    if res is None:
        return lines + not_run("das Design nennt nicht Deckel- und Budget-Arm; das Experiment wird nur beschrieben")
    lines += [f"**Urteil: {res['verdict_label']}**", ""]
    reasons = list(res["reasons"])
    not_allowed = (res.get("plan") or {}).get("not_allowed") or []
    if not_allowed:
        # the reason "Kürzung außerhalb von Abschnitt 12: ..." joins the rule code's items
        # (endpoints.cut_not_allowed); they are shown in German
        cut = endpoints.CUT_NOT_ALLOWED + "; ".join(not_allowed)
        reasons = [endpoints.CUT_NOT_ALLOWED + "; ".join(cut_items(not_allowed)) if r == cut else r for r in reasons]
    if reasons:
        lines += ["Gründe:", "", *[f"- {r}" for r in reasons], ""]
    if res["rests_on"]:
        lines += ["Beruht auf: " + "; ".join(verdict.LABELS.get(c, c) for c in res["rests_on"]) + ".", ""]
    lines += _refuted_without_weight(res)
    lines += _contradictions(res)
    gpus = ((col or {}).get("tables") or {}).get("gpus") or {}
    gpu_caveat, gpu_not_checked = gpus.get("caveat"), gpus.get("not_checked")
    notes = [*res["notes"], *([gpu_caveat] if gpu_caveat else [])]
    if notes:
        lines += ["Ausgelöste vorab festgelegte Vorbehalte (sie ändern das Urteil nicht):", "",
                  *[f"- {n}" for n in notes], ""]
    else:
        lines += ["Kein vorab festgelegter Vorbehalt ist ausgelöst.", ""]
    not_checked = [*res["caveats_not_checked"], *([gpu_not_checked] if gpu_not_checked else [])]
    if not_checked:
        lines += ["Nicht prüfbare Vorbehalte:", "", *[f"- {n}" for n in not_checked], ""]
    lines += _linear_line(res)
    b = res["bootstrap"]
    lines += [f"Bootstrap über {fmt(b['n_docs'])} Dokumente: {fmt(b['reps'])} Wiederholungen, für Mediane "
              f"{fmt(b['reps_median'])}; Startwert {fmt(b['seed'])}.", ""]
    plan = res.get("plan") or {}
    if plan:
        without = f"geplant, aber ohne Ergebnis: {fmt(plan.get('without_results'))}."
        if not plan.get("main_grid"):
            lines += [f"Kürzungen: Abschnitt 12 gilt nicht (kein Hauptraster); {without}", ""]
        else:
            not_allowed = plan.get("not_allowed")
            lines += [f"Kürzungen aus der Konfiguration gelesen: {fmt(plan.get('from_configuration'))}; 5 %-Paar mit "
                      f"einem Seed: {fmt(plan.get('one_seed_pair'))}; gekürzte Ränge: {fmt(plan.get('ranks_cut'))}; "
                      f"nicht erlaubte Kürzungen: "
                      f"{fmt(not_allowed if not_allowed is None else cut_items(not_allowed))}; {without}", ""]
    return lines


def _linear_line(res: dict) -> list[str]:
    """LIN against KL_m(A1) per measure next to the verdict (docs/praeregistrierung.md, section 8,
    "Eigene Schwellen": "LIN/KL_m(A1) steht je Maß neben dem Urteil"): the numbers of the chain
    row "bekannte Antwort, linear" (``chain_details["known_answer_linear"]["worst_relative"]``,
    the largest per-seed mean KL of LIN over the mean KL of the cap arm), its limit and state;
    the row itself is in the report's section "Messkette"."""
    row = (res.get("chain_details") or {}).get("known_answer_linear") or {}
    worst = row.get("worst_relative") or {}
    numbers = "; ".join(f"{m} {fmt(worst.get(m))}" for m in collect.MEASURES) if worst else "unbekannt"
    return [f"Bekannte Antwort LIN gegen KL_m(A1) (größte mittlere KL von LIN über die Seeds geteilt durch die mittlere "
            f"KL des Deckel-Arms, Grenze {fmt(endpoints.CHAIN_LIMITS['linear_rel'])}): {numbers}; Zustand "
            f"{state(res['chain'].get('known_answer_linear'))} (Zeile „{verdict.LABELS['known_answer_linear']}“ unter "
            f"„Messkette“).", ""]


def _refuted_without_weight(res: dict) -> list[str]:
    """Rule 7(c) of the report: when the verdict is "nicht entscheidbar" because a variant did not
    run (rule 2 of section 7) or a cut outside section 12 stands in the configuration, the
    conditions refuted in the main analysis are named as refuted, with the sentence that they do
    not carry the verdict and why.  Not with a measuring chain that is not intact (a check of
    ``res["chain"]`` not passed, rule 1 of section 7, which comes first): then nothing is
    established, and the reasons say "Messkette: ..."."""
    if res["verdict"] != verdict.UNDECIDED:
        return []
    if any(res["chain"].get(k) != stats.PASS for k in verdict.CHAIN):
        return []
    refuted = [verdict.LABELS.get(c, c) for c, st in res["conditions"].items() if st == stats.FAIL]
    if not refuted:
        return []
    why = []
    if any(r.startswith(endpoints.CUT_NOT_ALLOWED) for r in res["reasons"]):
        why.append("eine Kürzung, die Abschnitt 12 nicht erlaubt, steht in der Konfiguration, und dann ist das Urteil "
                   "nicht entscheidbar (Abschnitt 12)")
    if any(r.startswith("Variante nicht gelaufen: ") for r in res["reasons"]):
        why.append("eine Variante aus Abschnitt 6 ist nicht gelaufen, und dann ist das Urteil nicht entscheidbar "
                   "(Abschnitt 7, Regel 2), auch wenn eine Bedingung widerlegt ist")
    if not why:
        return []
    return [f"Widerlegt in der Hauptanalyse: {'; '.join(refuted)}. Diese Widerlegung trägt das Urteil nicht: "
            + "; ".join(why) + ".", ""]


def _contradictions(res: dict) -> list[str]:
    """What the variants say against the main analysis: the contradictions of the readings that
    count, and which variants did not run and which readings ran but do not count (those can
    contradict nothing)."""
    variants = res["variants"]
    not_run = [verdict.LABELS.get(n, n) for n, e in variants.items() if not e["ran"]]
    not_counted = [f"{verdict.LABELS.get(n, n)}, Lesart " + ", ".join(f"`{r}`" for r in e["readings_not_counted"])
                   for n, e in variants.items() if e["ran"] and e["readings_not_counted"]]
    if res["contradictions"]:
        lines = ["Widersprüche durch Varianten:", "",
                 *[f"- {verdict.LABELS.get(c, c)}: {', '.join(v)}" for c, v in res["contradictions"].items()], ""]
        if not_run or not_counted:
            lines += ["Nicht widersprechen können die folgenden Varianten und Lesarten:", ""]
    elif not not_run and not not_counted:
        return ["Keine Variante widerspricht einer Bedingung der Hauptanalyse: alle Varianten sind gelaufen, jede "
                "Lesart zählt.", ""]
    else:
        lines = ["Keine Lesart, die zählt, widerspricht einer Bedingung der Hauptanalyse. Das sagt nichts über die "
                 "folgenden Varianten und Lesarten, die nicht widersprechen können:", ""]
    if not_run:
        lines += [f"- nicht gelaufen: {'; '.join(not_run)}"]
    if not_counted:
        lines += [f"- gelaufen, Lesart zählt nicht: {'; '.join(not_counted)}"]
    return lines + ([""] if not_run or not_counted else [])


def _machines(col: dict) -> list[str]:
    """The table "Rechner" (W3d H.2; docs/praeregistrierung.md, section 12: "Jede Ergebnisdatei
    hält die GPU ihres Prozesses fest, und der Bericht nennt die Typen"): per stage the number of
    result files computed on each GPU type (``tables["gpus"]`` of ``collect``), the known types in
    their order, then "unbekannt"."""
    stages = (col["tables"].get("gpus") or {}).get("stages") or {}
    seen = {gpu for by_gpu in stages.values() for gpu in by_gpu}
    names = sorted(seen - {collect.GPU_UNKNOWN}) + ([collect.GPU_UNKNOWN] if collect.GPU_UNKNOWN in seen else [])
    rows = [[GPU_STAGE_NAME.get(stage, stage), *[len(stages[stage].get(gpu, [])) for gpu in names]]
            for stage in collect.GPU_STAGES if stage in stages]
    lines = ["Rechner: der GPU-Typ jeder Ergebnisdatei je Stufe, aus ihrer Provenienz (`provenance.gpu`; „CPU“: der "
             "Prozess hatte kein CUDA; „unbekannt“: die Datei nennt keine GPU), als Zahl der Dateien. Abschnitt 12 "
             "verlangt für die Baselines und die Läufe des Hauptrasters einen Typ; der Vergleich F zählt dafür nicht.",
             ""]
    return lines + table(["Stufe", *names], rows if names else [], "keine Ergebnisdatei gelesen")


def _chain(res: dict | None, col: dict) -> list[str]:
    lines = ["## 3. Messkette", ""]
    if res is None:
        return lines + not_run("ohne Auswertung nach der Regel gibt es keine Messkette") + _machines(col)
    details = dict(res["chain_details"])
    completeness = details.get("completeness") or {}
    if completeness.get("missing"):
        details["completeness"] = {**completeness, "missing": [rule_text(x) for x in completeness["missing"]]}
    rows = [[verdict.LABELS[key], state(res["chain"].get(key)),
             "; ".join(f"{k}: {fmt(v)}" for k, v in flat(details.get(key) or {})) or "–"]
            for key in verdict.CHAIN]
    lines += table(["Prüfung", "Zustand", "Zahlen"], rows, "keine Prüfung")
    bundle = col["bundle"]
    rows = []
    for arm, v in (bundle["chain"].get("cap") or {}).items():
        seeds = (bundle["arms"].get(arm) or {}).get("seeds")
        credit, over = np.asarray(v["dense_credit"], dtype=np.float64), np.asarray(v["frac_over"], dtype=np.float64)
        if seeds is None or credit.shape != (len(seeds), len(collect.SIDES)) or over.shape != credit.shape:
            raise ValueError(f"chain.cap[{arm}]: shapes {credit.shape}, {over.shape} for the seeds {seeds}")
        rows += [[f"`{arm}`", seed, SIDE_NAME[side], credit[i, j], over[i, j]]
                 for i, seed in enumerate(seeds) for j, side in enumerate(collect.SIDES)]
    lines += [f"Zahlen hinter „der Deckel hält“ (Grenzen {fmt(endpoints.CHAIN_LIMITS['cap_dense_credit'])} und "
              f"{fmt(endpoints.CHAIN_LIMITS['cap_frac_over'])}): Kreditanteil der dichten Neuronen an den starken Links "
              "mit positiver Masse der Seite und Anteil der Neuronen über dem 1,15-Fachen des Deckels auf dem "
              "zurückgehaltenen Strom, je Arm mit Deckel, Seed und Seite:", ""]
    lines += table(["Arm", "Seed", "Seite", "Kreditanteil dicht", "Anteil über 1,15 × Deckel"], rows,
                   "kein Arm mit Deckel und allen Seeds gelesen")
    reasons = col["tables"]["data_check"]["reasons"]
    if reasons:
        lines += ["Warum die Prüfung „Daten“ nicht besteht:", "", *[f"- {r}" for r in reasons], ""]
    extra = col["tables"]["chain_extra"]
    if extra:
        lines += ["Berichtet, nicht beurteilt (Selbstprüfung des Adapters): "
                  + "; ".join(f"`{k}` {fmt(v)}" for k, v in extra.items()), ""]
    return lines + _machines(col)


def _conditions(res: dict | None) -> list[str]:
    lines = ["## 4. Bedingungen", ""]
    if res is None:
        return lines + not_run("ohne Auswertung nach der Regel gibt es keine Bedingungen")
    conds = verdict.CONDITIONS
    rows = [["Hauptanalyse", "–", "ja", *[state(res["conditions"].get(c)) for c in conds]]]
    for name, entry in res["variants"].items():
        readings = {**entry["readings"], **{k: v for k, v in entry["readings_not_counted"].items()
                                           if k not in entry["readings"]}}
        if not readings:
            rows.append([verdict.LABELS.get(name, name), "–", fmt(entry["ran"]), *["–"] * len(conds)])
        for label, states in readings.items():
            mark = " (zählt nicht)" if label in entry["readings_not_counted"] else ""
            rows.append([verdict.LABELS.get(name, name), label + mark, fmt(entry["ran"]),
                         *[state(states[c]) if c in states else "–" for c in conds]])
    lines += ["„–“: die Lesart wiederholt diese Bedingung nicht.", ""]
    return lines + table(["Variante", "Lesart", "gelaufen", *[verdict.LABELS[c] for c in conds]], rows, "keine")


def _scale(res: dict, col: dict) -> list[str]:
    """The table "Effekte auf der Skala der Messkette" (descriptive): per measure the gap L_m,
    the damage S_m(nichts) of the budget arm's primary block and, where r* is known, D_m(r*) =
    KL(capacity control) - KL(path arm) at the rank r* -- the estimates of the main family
    (``main:L_m``, ``main:S_m``, ``main:D_m_r<r*>``) -- each also as a share of the scale of the
    measuring chain: KN against the KL of the mean ablation of the attention layer, KA against the
    KL of uniform attention (``chain["scale"]`` of the bundle, from baselines.json, as the chain
    row "Skala" reads them)."""
    tests = res["tests"].get("main") or {}
    scale = (col["bundle"]["chain"].get("scale") or {}) if col.get("bundle") else {}
    ref = {"KN": scale.get("KN_mean_ablation"), "KA": scale.get("KA_uniform")}
    r_star = res["main"].get("r_star")
    rows = []
    for key, what in (("L", "L_m: Lücke KL(Deckel) − KL(Budget)"), ("S", "S_m(nichts): Schaden ohne den dichten Block"),
                      ("D", "D_m(r*): KL(Kontrolle) − KL(Pfad), Rang r*")):
        for m in collect.MEASURES:
            name = f"main:{key}_{m}" + (f"_r{r_star}" if key == "D" else "")
            if key == "D" and r_star is None:
                rows.append([what, m, "r* unbekannt", "–"])
                continue
            v, r = collect.number((tests.get(name) or {}).get("value")), ref[m]
            rows.append([what, m, v, None if v is None or r is None or not r > 0 else v / r])
    lines = [f"Effekte auf der Skala der Messkette (beschreibend; Schätzwerte der Hauptfamilie, r* = {fmt(r_star)}; Skala "
             f"KN: KL bei Mittelwert-Ablation der Attention-Schicht {fmt(ref['KN'])}, KA: KL gegen gleichverteilte "
             f"Attention {fmt(ref['KA'])}):", ""]
    return lines + table(["Größe", "Maß", "Wert", "Anteil an der Skala"], rows, "keine Zahlen")


def r_star_reason(main: dict) -> str:
    """Why r* is unknown, from the rule's ``r_star_unknown_reason`` (``endpoints.reading_states``),
    as the tail of the r* line: "not_trained_out" (no rank carries on an A2 that is not trained
    out, or of which that is unknown: section 4), "smaller_rank" (a rank carries, but a smaller
    rank neither ran and is evaluable nor was cut: section 5, Kapazität); "" without a reason."""
    reason = main.get("r_star_unknown_reason")
    if reason is None:
        return ""
    if reason == "not_trained_out":
        return (", weil A2 nicht austrainiert ist" if main.get("budget_arm_trained_out") is False
                else ", weil unbekannt ist, ob A2 austrainiert ist")
    if reason == "smaller_rank":
        return ", weil ein kleinerer Rang fehlt (weder gelaufen und auswertbar noch nach Abschnitt 12 gekürzt)"
    return f", Grund: {rule_text(str(reason))}"


def withdrawn_ranks(main: dict) -> str:
    """The ranks that carry by the tests but are withdrawn because A2 is not trained out, or that
    is unknown (``carrying_ranks_withdrawn_not_trained_out`` of ``endpoints.reading_states``;
    section 4: then no rank carries), as the tail of "tragende Ränge"; "" where the rule lists
    none (A2 trained out)."""
    if "carrying_ranks_withdrawn_not_trained_out" not in main:
        return ""
    why = ("A2 nicht austrainiert" if main.get("budget_arm_trained_out") is False
           else "unbekannt, ob A2 austrainiert ist")
    return f"; zurückgezogen ({why}): {fmt(main.get('carrying_ranks_withdrawn_not_trained_out'))}"


# the line of section 5 with M_L (``gap["M_L"]`` of the main analysis, wave 3e A.2): the measures whose gap
# L_m(σ) is shown by the test E2 applies to it (L_m > 0 belegt and the seed criterion), without E2's further
# conditions; the removal damage of E1 "klein", E4 "verzichtbar" and M_D is measured against these gaps, whether
# or not E2 is met (review of wave 3e, B-2)
M_L_LABEL = ("M_L (Maße mit belegter Lücke, ohne die weiteren Bedingungen von E2; gegen ihre Lücken messen E1 „klein“, "
             "E4 „verzichtbar“ und M_D den Schaden beim Entfernen des Blocks)")


def m_star_label(res: dict) -> str:
    """The label of M* in section 5 (``gap["M_star"]``): the measures with a shown gap that E2
    counts as relevant -- l_m ≥ 0,10, unless the rule's switch ``sesoi`` is "wortlaut" (section
    13) -- and empty unless E2 is met (review of wave 3e, B-2: M* is not M_L)."""
    if ((res.get("rule") or {}).get("sesoi") or endpoints.RULE_DEFAULTS["sesoi"]) == "wortlaut":
        return ("M* (Maße mit belegter Lücke, ohne l_m ≥ 0,10 nach dem Schalter `sesoi: wortlaut`; leer, solange E2 "
                "nicht erfüllt ist)")
    return "M* (Maße mit belegter, relevanter Lücke, l_m ≥ 0,10; leer, solange E2 nicht erfüllt ist)"


def _endpoints(res: dict | None, crit: list[dict], col: dict) -> list[str]:
    lines = ["## 5. Endpunkte E1 bis E5 und Kapazität", ""]
    if res is None:
        return lines + not_run("ohne Auswertung nach der Regel gibt es keine Endpunkte")
    lines += [f"Hauptfamilie: {res['family_sizes']['main']} geplante Tests, Holm-Korrektur über die Familie. Schätzwert "
              "auf allen Dokumenten, 95-%-Perzentilintervall des Bootstraps, p zweiseitig gegen den Nullwert; „belegt“: "
              "p nach Holm unter 0,05 und die Schätzung auf dieser Seite des Nullwerts (Abschnitt 4); Werte je Seed "
              "(E5: nur der Wert über alle Seeds).", ""]
    lines += tests_table(res["tests"].get("main") or {}, "kein Test der Hauptfamilie ließ sich berechnen")
    main = res["main"]
    gap, few, dau = main.get("gap") or {}, main.get("few_components") or {}, main.get("dauerfeuer") or {}
    usable = main.get("ranks_usable") or {}
    lines += [f"- Dichte Neuronen je Seed (Query, Key): {fmt(dau.get('n_dense'))}; Dauerfeuer belegt über den "
              f"Kreditanteil auf den Seiten {fmt(dau.get('by_credit'))}, über den Schaden in {fmt(dau.get('by_damage'))}",
              f"- {m_star_label(res)}: {fmt(gap.get('M_star'))}; belegt negative Lücke: "
              f"{fmt(gap.get('negative_gap_established'))}; Budget genutzt: {fmt(gap.get('budget_arm_uses_budget'))}; "
              f"auf den Auswertungsdokumenten höchstens 105 % der aktiven Neuronen des Deckel-Arms (für „erfüllt“): "
              f"{fmt(gap.get('eval_ratio_ok'))}, mindestens 95 % (für „widerlegt“): {fmt(gap.get('eval_budget_used'))}",
              f"- {M_L_LABEL}: {fmt(gap.get('M_L'))}",
              f"- Budget-Arm austrainiert: {fmt(main.get('budget_arm_trained_out'))}; „A2 holt noch auf“ ausgelöst: "
              f"{fmt(main.get('training_gap_grows'))} (siehe „Lücke im Treue-Fehler der Trainings-Batches“ unter "
              f"„Kontrollen“); "
              f"weil nicht austrainiert zurückgenommen: Widerlegungen "
              f"{fmt([verdict.LABELS.get(c, c) for c in main.get('refutations_withdrawn_not_trained_out') or []])}, "
              f"Erfüllungen "
              f"{fmt([verdict.LABELS.get(c, c) for c in main.get('fulfilments_withdrawn_not_trained_out') or []])}",
              f"- r* (kleinster tragender Rang): {fmt(main.get('r_star'))}, unbekannt: "
              f"{fmt(main.get('r_star_unknown'))}{r_star_reason(main)}; tragende Ränge: "
              f"{fmt(main.get('carrying_ranks'))}{withdrawn_ranks(main)}; gekürzte Ränge: {fmt(main.get('ranks_cut'))}",
              f"- c je Seed (kleinster Rang, der den dichten Block ersetzt): {fmt(few.get('c_per_seed'))}; M_D: "
              f"{fmt(few.get('M_D'))}; verzichtbar {fmt(few.get('dispensable'))}, unersetzlich "
              f"{fmt(few.get('irreplaceable'))}, ersetzbar {fmt(few.get('replaceable'))}",
              "- Zählt für seinen Rang (Pfad / Kontrolle): "
              + ("; ".join(f"{r}: {fmt(v.get('path'))} / {fmt(v.get('control'))}" for r, v in usable.items()) or "–"),
              ""]
    lines += _scale(res, col)
    ranks = main.get("ranks") or {}
    keys = sorted({k for v in ranks.values() for k in v})
    lines += ["Befunde je Rang:", ""]
    lines += table(["Rang", *[f"`{k}`" for k in keys]], [[r, *[v.get(k) for k in keys]] for r, v in ranks.items()],
                   "kein Rang ausgewertet")
    read = res.get("readability") or {}
    lines += ["Lesbarkeit (E5) je Rang: " + ("; ".join(f"Rang {r}: {v}" for r, v in read.items()) or "–"), ""]
    # the switch the analysis applied (``res["rule"]``), which run_report also passes to seed_criteria
    mode = (res.get("rule") or endpoints.RULE_DEFAULTS)["seed_criterion"]
    when = ("alle drei Teile gelten: gleiches Vorzeichen in jedem Seed, mittlere Differenz größer als die SD innerhalb "
            "der Seeds, gepaarter t-Test über die Seeds" if mode == "wortlaut_plus" else
            "das gleiche Vorzeichen in jedem Seed und der gepaarte t-Test über die Seeds gelten (Schalter "
            "`seed_criterion: vorzeichen_t`, Abschnitt 13); die SD innerhalb der Seeds wird berichtet")
    lines += [f"Seed-Kriterium (Werte je Seed: mittlere KL über die Dokumente der Hauptlesart; erfüllt, wenn {when}):",
              ""]
    lines += table(["Endpunkt", "Vergleich", "Maß", "a", "b", "mittlere Differenz a − b", "je Seed", "SD innerhalb",
                    "gleiches Vorzeichen", "> SD innerhalb", "gepaarter t-Test", "erfüllt"],
                   [[c["endpoint"], c["what"], c["measure"], c["a"], c["b"], c["diff"], c["diff_per_seed"],
                     c["sd_within"], c["consistent_sign"], c["exceeds_within_sd"], c["paired_t"], c["met"]]
                    for c in crit], "kein Paar von Armen mit denselben Seeds")
    sub = res["subspace"]
    lines += [f"Funktion über Seeds (F): Zustand {state(sub.get('state'))}"
              + (f", Grund: {rule_text(sub['reason'])}" if sub.get("reason") else ""), ""]
    rows = []
    for part in ("block", "block_full", "path", "path_full"):
        for key, v in (sub.get(part) or {}).items():
            if isinstance(v, dict) and "value" in v:
                rows.append([f"`{part}`", key, v.get("value"), interval(v), "–"])
            elif isinstance(v, dict):
                rows += [[f"`{part}`", f"Rang {key}, {pair}", w.get("value"), interval(w), "–"]
                         for pair, w in v.items() if isinstance(w, dict)]
    # per neighbour draw (in draw order) F of the neighbours and F of the block over the heads
    # covered in that draw in both seeds ("–": the draw has no value), and next to it how large the
    # neighbours' contribution is against the block's (the medians over the draws, section 6)
    for pair, v in (sub.get("neighbors") or {}).items():
        size = v.get("size_ratio") or {}
        size_text = f"{fmt(size.get('xx'))}; {fmt(size.get('yy'))}"
        if v.get("draws") is None:
            rows.append(["`neighbors`", pair, None, "–", size_text])
            continue
        for part, label in (("nb", "Nachbarn"), ("block", "Block, dieselben Heads")):
            rows.append([f"`neighbors` ({label})", pair, [None if d is None else d[part] for d in v["draws"]], "–",
                         size_text if part == "nb" else "–"])
    lines += ["F je Seed-Paar; bei den Nachbarn je Ziehung F der Nachbarn und F des Blocks über dieselben Heads und "
              "daneben die Größe der Nachbarn neben dem Block: Median über die Ziehungen von Σ⟨x, x⟩(Nachbarn) / "
              "Σ⟨x, x⟩(Block) und desselben Quotienten für y (Abschnitt 6, Nachbarn; „–“ ohne Wert).", ""]
    lines += table(["Vergleich", "Paar", "F", "Intervall", "Größe Nachbarn ÷ Block (x; y)"], rows, "kein F berechnet")
    flags = {k: sub.get(k) for k in ("block_same", "path_same", "block_above_neighbors", "block_other", "path_other")}
    return lines + ["Teilbefunde: " + "; ".join(f"`{k}` {fmt(v)}" for k, v in flags.items()), ""]


def _neighbors(res: dict | None, col: dict) -> list[str]:
    lines = ["### Nachbarn", ""]
    nb = (((res or {}).get("main") or {}).get("few_components") or {}).get("neighbors")
    if nb:
        lines += [f"Ist „ersetzbar“ eine Eigenschaft der dichten Neuronen? spezifisch: {fmt(nb.get('specific'))}; "
                  f"prüfbar: {fmt(nb.get('testable'))}" + (f", Grund: {rule_text(nb['reason'])}" if nb.get("reason") else "")
                  + f"; gezählte Ziehungen {fmt(nb.get('n_counting'))} von geplant {fmt(nb.get('n_draws'))} "
                  f"(gespeichert {fmt(nb.get('n_draws_stored'))}); Anteil mit Restschaden ρ_KA höchstens so groß wie "
                  f"der der dichten Blöcke in denselben Heads (Nachbarn mindestens so gut ersetzbar): gepoolt "
                  f"{fmt(nb.get('pooled_share'))}, schlechtester Seed "
                  f"{fmt(nb.get('worst_seed_share'))}; Anteil ohne Vergleichsmenge je Seed"
                  + (f" {fmt(nb['seeds'])}" if nb.get("seeds") else "") + ": am dichten Kredit "
                  f"{fmt(nb.get('uncovered_share'))}, am Schaden S_KA(nichts) {fmt(nb.get('uncovered_damage_share'))}.",
                  "", COUNTING_DRAW, ""]
        # every per-seed list of the result is in the order of its "seeds" (the budget arm's seeds)
        differ = ([s for s, d in zip(nb["seeds"], nb["links_differ"], strict=True) if d]
                  if nb.get("links_differ") is not None else [])
        if differ:
            lines += [f"Nicht verwendet ist die Nachbarkontrolle der Seeds {differ}: die starken Links ihrer Auswertung "
                      "sind nicht die von baselines.json, und ihre Nachbarziehungen sind passend zum Kredit dieser Links "
                      "gezogen. Ihre Nachbarziehungen, Anteile ohne Vergleichsmenge und Nachbarwerte von F gelten als "
                      "unbekannt.", ""]
        rows = [[p["seed"], p["counting"], p["at_most_block"], p["share"], p["rho_dense_mean"]]
                for p in nb.get("per_seed") or []]
        lines += table(["Seed", "gezählte Ziehungen", "mit Restschaden ρ_KA höchstens so groß wie der der dichten Blöcke",
                        "Anteil", "ρ_D der dichten Blöcke (Mittel über die gezählten Ziehungen)"], rows,
                       "keine Ziehung ausgewertet")
    elif res is not None:
        lines += not_run("die Regel hat die Nachbarn nicht ausgewertet")
    tab = col["tables"]["neighbors"]
    keys = ("n_draws", "target_ratio", "uncovered_share", "uncovered_damage_share", "uncovered_blocks", "matched_frac",
            "n_draws_fully_matched", "credit_ratio_mean", "n_zero_credit_mean", "n_draws_logits")
    lines += ["Aus der Zerlegung des Budget-Arms, wie gelesen (`target_ratio`: Zielverhältnis der Vergleichsmengen; "
              "`uncovered_share`, `uncovered_damage_share`: Anteil des dichten Kredits und des Schadens S_KA(nichts) "
              "ohne Vergleichsmenge; `uncovered_blocks`: die Blöcke ohne Vergleichsmenge (Heads je Seite); "
              "`credit_ratio_mean`: mittleres erreichtes Credit-Verhältnis je Block; „verwendet“: ob die "
              "Nachbarziehungen und Anteile des Seeds in die Regel eingehen, sonst warum nicht):", ""]
    rows = [[s, *[v.get(k) for k in keys], "ja" if v.get("used") else f"nein: {v.get('reason')}"] for s, v in tab.items()]
    return lines + table(["Seed", *[f"`{k}`" for k in keys], "verwendet"], rows, "keine Zerlegung des Budget-Arms gelesen")


def _variants(res: dict | None) -> list[str]:
    lines = ["### Varianten im Einzelnen", ""]
    if res is None:
        return lines + not_run("ohne Auswertung nach der Regel")
    for name, entry in res["variants"].items():
        size = res["family_sizes"].get(name)
        lines += [f"#### {verdict.LABELS.get(name, name)} (`{name}`)", "",
                  f"Gelaufen: {fmt(entry['ran'])}; geplante Tests der Familie: {fmt(size)}."
                  + (f" Hinweis: {rule_text(entry['note'])}." if entry.get("note") else ""), ""]
        not_counted = entry["readings_not_counted"]
        for label, states in {**entry["readings"], **not_counted}.items():
            lines.append(f"- Lesart `{label}`" + (" zählt nicht (Zustände dennoch berichtet)" if label in not_counted else "")
                         + ": " + "; ".join(f"{verdict.LABELS.get(c, c)} {state(s)}" for c, s in states.items()))
        for label, details in entry["details"].items():
            lines.append(f"- Einzelheiten `{label}`: " + "; ".join(f"`{k}` {fmt(v)}" for k, v in flat(details)))
        lines.append("")
        lines += tests_table(res["tests"].get(name) or {}, "kein Test dieser Variante ließ sich berechnen")
    return lines


def _training_gap(res: dict | None, gap: dict | None) -> list[str]:
    """The smoothed gap in the fidelity error on the training batches (docs/praeregistrierung.md,
    sections 4 and 7; ``collect``'s ``training_gap``) and whether the trigger "A2 holt noch auf"
    fired (``endpoints.training_gap_grows``, the main reading's detail ``training_gap_grows``),
    with the trigger in words and its numbers."""
    lines = ["### Lücke im Treue-Fehler der Trainings-Batches", ""]
    if gap is None:
        return lines + not_run("die Trainingsprotokolle von Deckel- und Budget-Arm fehlen oder passen nicht (siehe "
                               "„Was fehlt“)")
    g75, gend, cap = (collect.number(gap.get(k)) for k in ("gap_75", "gap_end", "cap_end"))
    lines += ["Geglättete Lücke im Treue-Fehler der Trainings-Batches zwischen Deckel- und Budget-Arm (A1 minus A2, "
              f"Mittel über die Seeds): bei 75 % der Schritte {fmt(g75)}, am Ende {fmt(gend)}; Treue-Fehler des "
              f"Deckel-Arms am Ende {fmt(cap)}.", ""]
    fired = ((res or {}).get("main") or {}).get("training_gap_grows")
    rel, absolute = endpoints.GAP_GROW_REL, endpoints.GAP_GROW_ABS
    lines += [f"Auslöser „A2 holt noch auf“ (Abschnitt 4; dann ist A2 nicht austrainiert): Die Lücke am Ende ist positiv "
              f"und liegt um mehr als {fmt(rel)} ihres Werts bei 75 % (ein Wert unter 0 zählt als 0) und um mehr als "
              f"{fmt(absolute)} des Treue-Fehlers des Deckel-Arms am Ende über diesem Wert."]
    if g75 is not None and gend is not None and cap is not None:
        base = max(g75, 0.0)
        lines[-1] += (f" Hier: Zuwachs {fmt(gend - base)} gegen {fmt(rel * base)} (Anteil des Werts bei 75 %) und "
                      f"{fmt(absolute * cap)} (Anteil des Treue-Fehlers des Deckel-Arms).")
    lines[-1] += (" Ausgelöst: " + ("nicht prüfbar" if fired is None else fmt(fired))
                  + ("" if res is not None else " (ohne Auswertung nach der Regel)") + ".")
    return lines + [""]


def spread(v: dict | None) -> str:
    """"median [min; max] (n)" of a spread of ``collect`` (median, min, max over the draws with a
    value and their number), "–" without a value."""
    if not v or v.get("median") is None:
        return "–" if not v else f"– (n = {fmt(v.get('n'))})"
    return f"{fmt(v['median'])} [{fmt(v['min'])}; {fmt(v['max'])}] (n = {fmt(v['n'])})"


def _block_and_neighbors(tab: dict) -> list[str]:
    """"Block und Nachbarn" (docs/praeregistrierung.md, section 6, Nachbarn: "Berichtet für Block
    und Nachbarn"), descriptive: the table ``block_neighbors`` of ``collect``; a seed whose
    numbers are unknown says why.  Below the damages, per seed the neighbour draws without a
    covered query head that reads a dense block (``nb_valid_head``), which enter no spread
    (``n_uncovered_draws`` of ``n_draws``); then the
    distance R² per logit block, dense blocks and neighbours over the same heads (medians over
    the draws with such a head, ``n``, and the draws left out)."""
    lines = ["### Block und Nachbarn (beschreibend)", ""]
    ref = tab.get("reference")
    seeds = tab.get("seeds") or {}
    if ref is None or not seeds:
        return lines + not_run("kein Budget-Arm im Design")
    lines += ["Entfernungsschaden (Stufe `none`) und Restschaden je Stufe der dichten Blöcke und der Nachbarziehungen des "
              "Budget-Arms. Attention-KL je Ziehung über die gedeckten Heads der Ziehung wie in E4 (Summe der Änderungen "
              "je Head mit Vorzeichen geteilt durch die Zahl aller Query-Heads), Median [Minimum; Maximum] über die "
              "Ziehungen mit Wert (n); eine Ziehung, in der kein Query-Head gedeckt ist, der einen dichten Block "
              "liest, geht in keine Spanne ein (E4 zählt sie nie; ihre Zahl je Seed steht unter der Tabelle). "
              "Next-Token-KL der Schicht: dichte Blöcke alle ersetzt (ein Wert), Nachbarn über die voll gedeckten "
              f"Ziehungen unter den ersten, für die sie gespeichert ist. Anteile an KA(A2) = {fmt(ref.get('KA'))} und "
              f"KN(A2) = {fmt(ref.get('KN'))} (unveränderter Budget-Arm, Mittel über die Seeds "
              f"{fmt(ref.get('seeds'))} und die Dokumente); Rest ÷ Entfernung nur, wo der Entfernungsschaden über "
              "0,1 % davon liegt (KA "
              f"{fmt((ref.get('floor') or {}).get('KA'))}, der Rauschboden von E4; KN "
              f"{fmt((ref.get('floor') or {}).get('KN'))}). Keine Regel liest diese Zahlen.", ""]
    stages = list(STAGE_HEAD)
    rows, r2_rows, uncovered = [], [], []
    for seed, v in seeds.items():
        if v.get("n_draws") is not None and "n_uncovered_draws" in v:
            count = v["n_uncovered_draws"]
            known = None if count is None else f"{fmt(count)} von {fmt(v['n_draws'])}"
            uncovered.append(f"Seed {seed}: " + (known or "unbekannt (welche Heads gedeckt sind und einen dichten "
                                                          "Block lesen, fehlt)"))
        if v["status"] != "known":
            text = "kein dichter Block" if v["status"] == "no_block" else f"unbekannt: {v['reason']}"
            rows.append([seed, text, "–", "–", *["–"] * len(stages)])
            r2_rows.append([seed, text, "–", "–", "–", "–"])
            continue
        for m, part_key in (("KA", "KA"), ("KN", "KN")):
            part = v.get(part_key)
            if part is None:
                rows.append([seed, f"{m}: unbekannt: {v.get(f'{part_key}_reason')}", "–", "–", *["–"] * len(stages)])
                continue
            for who, label in (("block", "dichte Blöcke"), ("neighbors", "Nachbarn")):
                values, ratio = part[who], part[f"{who}_ratio"]
                cell = (lambda x: fmt(x)) if (m == "KN" and who == "block") else spread
                rows.append([seed, m, label, f"Anteil an {m}(A2)", *[cell(values.get(st)) for st in stages]])
                rows.append([seed, m, label, "Rest ÷ Entfernung", "–", *[cell(ratio.get(st)) for st in stages[1:]]])
        if v.get("r2_dist") is None:
            r2_rows.append([seed, f"unbekannt: {v.get('r2_reason')}", "–", "–", "–", "–"])
        else:
            r2 = v["r2_dist"]
            r2_rows += [[seed, f"`{b}`", r2["blocks"][b], r2["neighbors"][b], r2["n"][b], r2["n_left_out"][b]]
                        for b in r2["blocks"]]
    lines += table(["Seed", "Maß", "Teil", "Größe", *[STAGE_HEAD[st] for st in stages]], rows, "kein Seed")
    if uncovered:
        lines += ["Nachbarziehungen ohne gedeckten Query-Head, der einen dichten Block liest (gehen in keine Spanne "
                  "ein): " + "; ".join(uncovered) + ".", ""]
    lines += ["Anteil der Varianz des Logit-Beitrags je Block (`d`: dichte Neuronen bzw. die Nachbarmenge, `s`: die "
              "übrigen, Query-Teil zuerst), den der relative Abstand erklärt (Abstands-R²), dichte Blöcke und Nachbarn "
              "über dieselben Heads: je Ziehung das Mittel über ihre gedeckten Heads, an denen beide einen Wert haben, "
              "Median über die Ziehungen mit einem solchen Head (n); Ziehungen ohne einen solchen Head bleiben draußen "
              "und sind gezählt.", ""]
    return lines + table(["Seed", "Block", "dichte Blöcke", "Nachbarn", "Ziehungen (n)", "ohne gemeinsamen Head"],
                         r2_rows, "kein Seed")


def _controls(res: dict | None, col: dict) -> list[str]:
    tab = col["tables"]
    lines = ["## 6. Kontrollen", ""]
    lines += _neighbors(res, col)
    lines += _variants(res)
    lines += ["### Aktive Neuronen pro Token: Budget-Arm gegen seine Quelle", "",
              "Verhältnis Budget-Arm / Quelle je Seite: aktive Neuronen pro Token auf dem zurückgehaltenen Strom "
              "(mittlere Feuerrate mal Zahl der Neuronen) und auf den Auswertungsdokumenten (Summe der Feuerraten), "
              "dazu das größte Verhältnis der Feuerrate eines Heads zu seinem Budget.", ""]
    rows = [[f"`{arm}`", seed, SIDE_NAME[side], sides[side]["active_ratio_stream"], sides[side]["active_ratio_eval"],
             sides[side]["head_ratio_max"], sides.get("constraint_met")]
            for arm, per_seed in tab["parity"].items() for seed, sides in per_seed.items() for side in collect.SIDES]
    lines += table(["Arm", "Seed", "Seite", "aktiv (Strom)", "aktiv (Auswertung)", "max. Head / Budget",
                    "Beschränkung im Training gehalten"], rows, "kein Budget-Arm mit allen Seeds und seiner Quelle gelesen")
    lines += _training_gap(res, tab["training_gap"])
    lines += _block_and_neighbors(tab["block_neighbors"])
    lines += ["### Paar oder Gleichlauf", "",
              "Zufallswert gegeben die Query-Seite: Wahrscheinlichkeit des Urteils „gemeinsamer Kontext“, wenn das "
              "Key-Neuron in den Kopien, in denen das Query-Neuron feuert, unabhängig mit seiner Rate feuerte; daneben "
              "der Zufallswert bei Unabhängigkeit beider Neuronen (Mittel über die klassifizierten Links). Ohne Urteil "
              "bleiben Links ohne Paar, Selbst-Links (s = t) und Links, deren Key-Neuron an s nicht feuert.", ""]
    rows = []
    for arm, per_seed in tab["paircheck"].items():
        for seed, v in per_seed.items():
            if "stale" in v:
                rows.append([f"`{arm}`", seed, "veraltet: " + ", ".join(v["stale"]), *["–"] * 9])
            else:
                ex = v.get("excluded") or {}
                rows.append([f"`{arm}`", seed, v.get("n_links"), v.get("n_classified"), v.get("mean_chance_given_query"),
                             v.get("mean_chance"), v.get("frac_shared_context"),
                             f"ohne Paar {fmt(ex.get('no_pair'))}; Selbst-Link {fmt(ex.get('self_link'))}; Key stumm "
                             f"{fmt(ex.get('key_silent'))}",
                             v.get("n_links_per_head"), v.get("n_classified_per_head"), v.get("by_class"),
                             v.get("known_answer")])
    lines += table(["Arm", "Seed", "untersuchte Links", "klassifiziert", "Zufallswert gegeben die Query-Seite",
                    "Zufallswert bei Unabhängigkeit", "Anteil gemeinsamer Kontext", "ohne Urteil",
                    "Links je Head", "klassifiziert je Head", "nach Klasse", "bekannte Antwort"],
                   rows, "keine Datei dieser Kontrolle gelesen")
    lines += ["### Rauschboden", ""]
    noise = ((res or {}).get("chain_details") or {}).get("noise_floor") or {}
    rows = []
    if noise.get("native"):
        rows.append(["nativ (Batch-Zusammensetzung)", *[noise["native"].get(m) for m in collect.MEASURES]])
    rows += [[f"`{arm}`", *[v.get(m) for m in collect.MEASURES]] for arm, v in (noise.get("arms") or {}).items()]
    lines += ["Größte Abweichung der KL bei erneuter Auswertung:", ""]
    return lines + table(["", *collect.MEASURES], rows, "keine Zahlen zum Rauschboden")


def _literal(res: dict | None) -> list[str]:
    lines = ["## 7. Lesarten nach Wortlaut", ""]
    if res is None:
        return lines + not_run("ohne Auswertung nach der Regel")
    lit = res["literal_readings"]
    lines.append(f"- In keinem Seed ein dichtes Neuron: {fmt(lit.get('no_dense_neuron_in_any_seed'))}")
    if not lit.get("gap"):
        lines.append("- Lücke: nicht gelaufen: Deckel- oder Budget-Arm fehlt")
    for m, v in (lit.get("gap") or {}).items():
        lines.append(f"- Lücke {m}: {fmt(v.get('gap'))}, SD innerhalb der Seeds {fmt(v.get('sd_within'))}, im Rauschen "
                     f"der Seeds: {fmt(v.get('within_seed_noise'))}")
    if not lit.get("capacity"):
        lines.append("- Kapazität: nicht gelaufen: kein Pfad mit Kontrolle")
    for m, per_rank in (lit.get("capacity") or {}).items():
        for r, v in per_rank.items():
            lines.append(f"- Vorsprung der Kontrolle vor dem Pfad, Rang {r}, {m}: {fmt(v.get('lead'))}, SD innerhalb "
                         f"{fmt(v.get('sd_within'))}, nicht über dem Rauschen der Seeds: "
                         f"{fmt(v.get('not_above_seed_noise'))}")
    lines.append(f"- F des Blocks je Paar: {fmt(lit.get('F_block'))}; F des Pfads je Paar: {fmt(lit.get('F_path'))}")
    return lines + [""]


def _arms(cfg: ExperimentCfg, col: dict) -> list[str]:
    tab = col["tables"]
    lines = ["## 8. Arme", "",
             "Mittel ± Standardabweichung über die Seeds (n = Seeds mit Wert). KN und KA: Mittel über alle Tokens des "
             "Hauptfensters; ΔCE: Änderung der Kreuzentropie; Ziel, Muster-KL und Ausgabe-NMSE: auf dem "
             "zurückgehaltenen Strom am Ende des Trainings.", ""]
    rows = []
    for spec in cfg.arms:
        run = tab["runs"][spec.name]
        summ = (tab["arms"].get(spec.name) or {}).get("summary") or {}
        rows.append([f"`{spec.name}`", run["design_role"] or "–", spec.role or "–", run["planned"], run["usable"],
                     run["in_bundle"], mean_sd(summ.get("KN")), mean_sd(summ.get("KA")), mean_sd(summ.get("ce_delta")),
                     mean_sd(summ.get("objective")), mean_sd(summ.get("pattern_kl")), mean_sd(summ.get("output_nmse"))])
    lines += table(["Arm", "Rolle", "Beschreibung", "Seeds geplant", "brauchbar", "im Bündel", "KN", "KA", "ΔCE", "Ziel",
                    "Muster-KL", "Ausgabe-NMSE"], rows, "die Konfiguration hat keine Arme")
    rows = []
    for spec in cfg.arms:
        for seed, v in (tab["runs"][spec.name].get("not_run") or {}).items():
            what = (f"divergiert bei Schritt {fmt(v.get('step'))}: {v.get('error')}" if v["status"] == "diverged"
                    else f"nicht trainiert: {v.get('reason')}")
            rows.append([f"`{spec.name}`", seed, what])
    lines += ["Läufe, die nach ihrer meta.json nicht gelaufen sind (divergiert, oder nicht trainiert, weil ihre "
              "Budgetquelle nicht gelaufen ist):", ""]
    lines += (table(["Arm", "Seed", "Zustand"], rows, "") if rows
              else ["Keiner: kein gelesener Lauf ist divergiert oder wurde nicht trainiert.", ""])
    offsets = [int(o) for o in cfg.data.eval_offsets]
    rows = [[f"`{name}`", *[(entry["summary"]["by_window"][m].get(o) or {}).get("mean")
                            for m in collect.MEASURES for o in offsets]] for name, entry in tab["arms"].items()]
    lines += ["Nach Fenster (Startposition im Dokument; Mittel über die Seeds):", ""]
    lines += table(["Arm", *[f"{m} ab {o}" for m in collect.MEASURES for o in offsets]], rows, "kein Arm gelesen")
    rows = []
    for name, entry in tab["arms"].items():
        for seed, row in entry["per_seed"].items():
            if "credit" not in row:
                continue
            cr, side = row["credit"], row["credit_side"]
            rows.append([f"`{name}`", seed, row["n_parameters"], cr.get("cancellation_median"), cr.get("n80_pos_median"),
                         cr.get("pair_share_ratio"), side["q"]["dense_credit_positive_mass"],
                         side["k"]["dense_credit_positive_mass"], side["q"]["n_links_no_mass"],
                         side["k"]["n_links_no_mass"], side["q"].get("top10_share"), side["k"].get("top10_share"),
                         {SIDE_NAME[s]: (row["heldout_rates"][s] or {}).get("n_dense") for s in collect.SIDES}])
    lines += ["Credit je Seed (Mediane über die starken Links; Kreditanteil der dichten Neuronen an den starken Links "
              "mit positiver Masse der Seite; Links ohne positive Masse je Seite, die für den Kredit nicht mitzählen; "
              "dichte Neuronen auf dem zurückgehaltenen Strom):", ""]
    lines += table(["Arm", "Seed", "Parameter", "Auslöschung", "n80", "Paaranteil", "dichter Kredit Query",
                    "dichter Kredit Key", "Links ohne Masse Query", "Links ohne Masse Key", "Top-10 Query",
                    "Top-10 Key", "dichte Neuronen"], rows, "kein Arm mit ReLU-Neuronen gelesen")
    rows = []
    for arm, per_def in tab["blocks"].items():
        for name, per_seed in per_def.items():
            for seed, v in per_seed.items():
                dmg = v.get("damage") or {}
                rows.append([f"`{arm}`", f"`{name}`", seed, v.get("n_dense"), v.get("dc"),
                             *[dmg.get(m) for m in collect.MEASURES]])
    lines += ["Dichte Blöcke der Budget-Arme je Definition (Schaden: mittlere KL der Stufe minus KL unverändert, "
              "Stufen `none` = Block entfernt, `mean` = durch seinen Mittelwert ersetzt, `rN` = durch Rang N ersetzt):", ""]
    lines += table(["Arm", "Definition", "Seed", "dichte Neuronen", "DC", *[f"Schaden {m}" for m in collect.MEASURES]],
                   rows, "keine Zerlegung eines Budget-Arms gelesen")
    if tab["unchecked_weights"]:
        lines += ["Ohne Gewichtsdatei (Zuordnung der Auswertung zum Training ungeprüft): "
                  + ", ".join(tab["unchecked_weights"]), ""]
    return lines


def _exploratory(col: dict) -> list[str]:
    tab = col["tables"]
    ex = tab["exploratory"]
    lines = ["## 9. Explorativ (nicht Teil der Entscheidung)", "",
             "Alles in diesem Abschnitt ist beschreibend und geht in kein Urteil ein.", "", "### Nach Head-Klasse", ""]
    hc = ex["head_classes"]
    if not hc.get("available"):
        lines += not_run(hc.get("reason") or "keine Head-Klassen")
    else:
        lines += [f"Klassen aus `{hc['source']}`: {fmt(hc['classes'])}. Mittel über die Heads der Klasse und die Seeds.",
                  ""]
        arms = sorted({a for v in hc["per_class"].values() for a in v["KA"]})
        rec = sorted({a for v in hc["per_class"].values() for a in (v.get("recovery") or {})})
        rows = [[cls, v["n_heads"], *[v["KA"].get(a) for a in arms], v.get("damage_none"),
                 *[(v.get("recovery") or {}).get(a) for a in rec]] for cls, v in hc["per_class"].items()]
        lines += table(["Klasse", "Heads", *[f"KA `{a}`" for a in arms], "Schaden ohne Block",
                        *[f"Rückholung `{a}`" for a in rec]], rows, "keine Klasse mit Heads")
    lines += ["### Nach Terzilen der Query-Tokens", ""]
    ter = ex["terciles"]
    if not ter:
        lines += not_run("Surprisal und vorherige Entropie aus `baselines.npz` fehlen oder sind nicht verwendet (siehe "
                         "„Was fehlt“)")
    else:
        lines += [f"Grenzen der Terzile: {fmt(ter['edges'])}", ""]
        rows = [[f"`{arm}`", seed, key, *[by_m[m] for m in collect.MEASURES]]
                for arm, per_seed in ter["kl"].items() for seed, by_key in per_seed.items()
                for key, by_m in (by_key or {}).items()]
        lines += table(["Arm", "Seed", "Terzile nach", *[f"{m} (unteres; mittleres; oberes)" for m in collect.MEASURES]],
                       rows, "kein Arm mit den Werten je Token")
        rows = [[seed, key, v] for seed, by_key in ter["block_share"].items() for key, v in (by_key or {}).items()]
        lines += ["Anteil des dichten Blocks am zentrierten Logit der starken Links (Budget-Arm):", ""]
        lines += table(["Seed", "Terzile nach", "Anteil (unteres; mittleres; oberes)"], rows,
                       "keine Links des Budget-Arms mit Blockanteil")
        rows = [[seed, key, *[by_m.get(m) for m in collect.MEASURES]] for seed, by_key in ter["damage"].items()
                for key, by_m in (by_key or {}).items()]
        lines += ["Schaden je Token beim Entfernen des dichten Blocks (Budget-Arm):", ""]
        lines += table(["Seed", "Terzile nach", *collect.MEASURES], rows, "keine Zerlegung mit Werten je Token")
    lines += ["### Ohne Überlappung mit dem Trainingsstrom", ""]
    ov = ex["overlap"]
    if not ov or not ov.get("recorded"):
        lines += ["Die Überlappung der Auswertungsdokumente mit dem Trainingsstrom ist nicht festgehalten.", ""]
    else:
        lines += [f"Dokumente mit einer gemeinsamen Folge von mindestens {fmt(ov.get('ngram'))} Tokens mit dem "
                  f"Trainingsstrom: {fmt(ov['docs'])}; ohne sie bleiben {fmt(ov['n_kept'])} Dokumente.", ""]
        rows = [[f"`{arm}`", m, mean_sd(v["all"]), mean_sd(v["without_overlap"])]
                for arm, by_m in ov["arms"].items() for m, v in by_m.items()]
        lines += table(["Arm", "Maß", "alle Dokumente", "ohne Überlappung"], rows, "Deckel- und Budget-Arm fehlen")
    lines += ["### Blöcke im Logit des Budget-Arms", ""]
    rows = [[seed, v.get("cov_share"), v.get("var_ratio"), v.get("r2_dist"), v.get("r2_dist_full"),
             v.get("r2_dist_native")] for seed, v in tab["logit_blocks"].items()]
    lines += ["Mittel über die Heads: Kovarianzanteil und Varianzverhältnis je Block, R² des Abstandsmodells je Block, "
              "für das ganze Logit und für das native Modell.", ""]
    lines += table(["Seed", "Kovarianzanteil", "Varianzverhältnis", "R² Abstand", "R² Abstand (ganz)", "R² Abstand (nativ)"],
                   rows, "keine Zerlegung des Budget-Arms gelesen")
    lines += ["### F nach Position", ""]
    rows = [[f"`{r['kind']}`", r.get("rank"), r.get("draw"), f"`{r['arm_a']}` {r['seed_a']}", f"`{r['arm_b']}` {r['seed_b']}",
             r.get("f"), r.get("f_early"), r.get("f_late"), "ja" if r.get("used") else f"nein: {r.get('reason')}"]
            for r in tab["subspace"]]
    lines += ["F ohne Bootstrap über alle Positionen, vor und ab der ersten Position der starken Links, aus der Datei "
              "der Vergleichsstufe; „verwendet“: ob der Vergleich in die Regel eingeht (sonst warum nicht):", ""]
    return lines + table(["Vergleich", "Rang", "Ziehung", "a", "b", "F", "F früh", "F spät", "verwendet"], rows,
                         "kein Vergleich der Funktion gelesen")


def _calibration_lines(cal: dict) -> list[str]:
    """The calibration check (``gates.calibration_check`` as ``collect`` read or computed it):
    the state, the arm, the values against Table 7 of the source with the checks, and reported
    beside them, deciding nothing: the dense credit and the share of neurons above 1.15 times the
    cap per side (docs/praeregistrierung.md, section 10: "der Deckel hält" of the calibration is
    the dense credit alone) and whether the calibration's pilot found a holding setting
    (``pilot_cap_held``).  The state: pending ("steht aus" with its ``pending`` items), not
    checked, failed before any check (``passed`` False without a check, e.g. its pilot delivered
    no setting for Arm 1 or the configuration has no cap arm with one seed: "verfehlt" with the
    reasons of ``problems``, section 10: "Gibt es nach Regel 4 weder eine gewählte noch eine
    nächstbeste Einstellung ..., kann Arm 1 nicht laufen, und die Kalibrierung ist verfehlt"), or
    checked (passed or not, and whether a value lies outside a factor 3: "unbekannt" when a value
    it compares is missing and no known one lies outside).  A calibration that
    failed before any check has no table of values, only the line that no value was checked: a
    run of Arm 1 may exist (it does not count, or the configuration is wrong), so the empty
    table's "nicht gelaufen" would say something false."""
    pending = [str(p) for p in cal.get("pending") or []]
    problems = [str(p) for p in cal.get("problems") or []]
    failed_unchecked = cal.get("passed") is False and not cal.get("checks") and bool(problems)
    if cal.get("passed") is None and pending:
        lines = ["**Kalibrierung steht aus**: " + "; ".join(pending) + ".", ""]
    elif cal.get("passed") is None:
        lines = ["**Kalibrierung nicht geprüft** (Gründe unten).", ""]
    elif failed_unchecked:
        lines = ["**Kalibrierung verfehlt**: " + "; ".join(p.rstrip(".") for p in problems) + ".", ""]
    else:
        outside = cal.get("outside_factor3_values") or []
        factor3 = cal.get("outside_factor3")
        lines = [f"Kalibrierung bestanden: {fmt(cal['passed'])}; außerhalb eines Faktors 3: "
                 f"{'unbekannt' if factor3 is None else fmt(factor3)}"
                 + (f" ({', '.join(map(str, outside))})" if outside else "") + ".", ""]
    if cal.get("arm") is not None:
        lines += [f"Deckel-Arm `{cal['arm']}`, Seed {fmt(cal.get('seed'))}.", ""]
    values = cal.get("values_read") or cal.get("values") or {}
    if failed_unchecked:
        lines += ["Keine Werte geprüft: die Kalibrierung ist vor jeder Prüfung verfehlt.", ""]
    else:
        ref, checks = cal.get("reference") or {}, cal.get("checks") or {}
        keys = list(dict.fromkeys([*("KN", "KA", "n80", "cancellation", "cap_holds", "KN_mean_ablation",
                                     "KA_uniform"), *checks]))
        rows = [[f"`{k}`", values.get(k), ref.get(k), checks.get(k)] for k in keys if k in values or k in checks]
        lines += table(["Größe", "gemessen", "Tabelle 7", "Prüfung bestanden"], rows, "keine Werte")
    if "dense_credit" in values or "frac_over" in values:
        lines += [f"„Der Deckel hält“ heißt für die Kalibrierung: dichte Neuronen tragen je Seite höchstens "
                  f"{fmt(endpoints.CHAIN_LIMITS['cap_dense_credit'])} des Credits; gemessen (Query; Key) "
                  f"{fmt(values.get('dense_credit'))}. Berichtet, entscheidet nicht: Anteil der Neuronen über dem "
                  f"1,15-Fachen des Deckels (Query; Key) {fmt(values.get('frac_over'))}.", ""]
    if "pilot_cap_held" in cal:
        lines += [f"Im Piloten der Kalibrierung hielt der Deckel bei einer Einstellung: {fmt(cal['pilot_cap_held'])} "
                  "(berichtet, entscheidet nicht).", ""]
    if cal.get("missing"):
        lines += [f"Fehlende Werte: {fmt(cal['missing'])}", ""]
    if cal.get("reported"):
        lines += ["Berichtet, nicht beurteilt: " + fmt(cal["reported"]), ""]
    if problems and not failed_unchecked:
        lines += [*[f"- {p}" for p in problems], ""]
    return lines


def _pin_lines(pin: dict | None) -> list[str]:
    """Whether the main grid started with the calibration that is there now (``collect``'s
    ``calibration_pin``; docs/praeregistrierung.md, section 10)."""
    if pin is None:
        return []
    runs = [(arm, seed, fp) for arm, by_seed in (pin.get("runs") or {}).items() for seed, fp in by_seed.items()]
    current = pin.get("current")
    if current is None:
        return ["Fingerabdruck des Kalibrierungsberichts: keiner (der Bericht fehlt oder ist unbrauchbar).", ""]
    agree = sum(fp == current for _, _, fp in runs)
    verdict_text = ("ja: die Kalibrierung zählt für die Messkette" if pin.get("agrees")
                    else "nein: die Kalibrierung fehlt in der Messkette")
    return [f"Fingerabdruck des Kalibrierungsberichts jetzt `{current[:12]}`; {agree} von {len(runs)} gelesenen Läufen "
            f"halten ihn in ihrer meta.json fest (die Kalibrierung, mit der das Hauptraster gestartet ist); alle: "
            f"{verdict_text}.", ""]


def _pilot_calibration(cfg: ExperimentCfg, col: dict) -> list[str]:
    """Section 10: the pilot as ``collect`` recomputed it (per family the choice of
    ``gates.choose_family``, whether it equals the file's, and for a cap family at which no
    setting holds the next-best setting of rule 4, docs/praeregistrierung.md, section 10) and
    its gate; then the calibration (:func:`_calibration_lines`, :func:`_pin_lines`)."""
    lines = ["## 10. Pilot und Kalibrierung", "", "### Pilot", ""]
    pilot = col["pilot"]
    if pilot is None:
        lines += not_run("die Konfiguration hat keinen Piloten")
    elif pilot["file"] is None:
        lines += not_run(f"`pilot_choice.json` des Experiments `{pilot['experiment']}` fehlt")
    else:
        f = pilot["file"]
        lines += [f"Pilot des Experiments `{pilot['experiment']}`, Seed {fmt(f.get('seed'))}, {fmt(f.get('steps'))} "
                  f"Schritte; abgeschlossen: {fmt(f.get('complete'))}; nachgerechnete Wahl gleich der gespeicherten "
                  f"(Wahl und nächstbeste Einstellung jeder Familie): {fmt(pilot['consistent'])}.", ""]
        rows = []
        for family, choice in pilot["recomputed"].items():
            chosen = choice.get("chosen") or {}
            rows.append([family, chosen.get("lr_factor"), chosen.get("coef"), choice.get("final"), choice.get("at_edge"),
                         choice.get("eligible"), choice.get("outside_grid") or []])
        lines += table(["Familie", "lr-Faktor", "Koeffizient", "endgültig", "am Rand", "geeignet",
                        "außerhalb des Rasters trainiert"], rows, "keine Familie im Piloten")
        for family, choice in pilot["recomputed"].items():
            if family not in collect.PILOT_NEAREST or not choice.get("final") or choice.get("chosen") is not None:
                continue
            nearest = choice.get("nearest")
            if nearest is None:
                lines += [f"Familie `{family}`: der Deckel hält bei keiner Einstellung, und keine hat eine bekannte "
                          "Nähe zum Halten: keine nächstbeste Einstellung (Regel 4).", ""]
            else:
                lines += [f"Familie `{family}`: der Deckel hält bei keiner Einstellung; nächstbeste Einstellung "
                          f"(Regel 4): lr-Faktor {fmt(nearest.get('lr_factor'))}, Koeffizient "
                          f"{fmt(nearest.get('coef'))}, am Rand: {fmt(choice.get('nearest_at_edge'))}.", ""]
        gate = f.get("gate") or {}
        if gate:
            lines += [f"Freigabe des Hauptlaufs: {fmt(gate.get('clear'))}; Blocker: {fmt(gate.get('blockers'))}; "
                      f"ausstehend: {fmt(gate.get('pending'))}.", ""]
    lines += ["### Kalibrierung", ""]
    cal = col["calibration"]
    if cfg.design.reference:
        if cal is None:
            return lines + not_run("keine Kalibrierungsprüfung")
        return lines + ["Dieses Experiment ist die Kalibrierung; das Ergebnis steht in `report/calibration.json`.", ""] \
            + _calibration_lines(cal)
    if cfg.design.calibration:
        if cal is None:
            return lines + not_run(f"`report/calibration.json` des Experiments `{cfg.design.calibration}` fehlt oder "
                                   "gehört zu einem anderen Experiment")
        return (lines + [f"Aus `runs/{cfg.design.calibration}/report/calibration.json`:", ""]
                + _pin_lines(col["tables"].get("calibration_pin")) + _calibration_lines(cal))
    return lines + not_run("das Design nennt weder eine Referenz noch ein Kalibrierungsexperiment")


def _missing(col: dict, res: dict | None) -> list[str]:
    lines = ["## 11. Was fehlt", ""]
    rule = (res or {}).get("input_problems") or []
    if not col["problems"] and not rule:
        return lines + ["Nichts: alle erwarteten Dateien sind gelesen und passen zusammen.", ""]
    lines += [f"- {p}" for p in col["problems"]]
    if rule:
        lines += ["", "Aus der Eingangsprüfung der Regel (Wortlaut des Regelcodes):", "", *[f"- {p}" for p in rule]]
    return lines + [""]


def render(cfg: ExperimentCfg, col: dict, res: dict | None, crit: list[dict], subset: list[int] | None = None) -> str:
    """bericht.md: sections 1 to 11 in the order of the specification; a section or table
    without its inputs says "nicht gelaufen" and why.  ``subset``: the seeds of a report on a
    subset of the config's seeds (None: the full report)."""
    lines = [f"# Bericht: {cfg.name}" + ("" if subset is None else f" (Seeds {', '.join(map(str, subset))})"), ""]
    lines += _head(cfg, col, subset)
    lines += _verdict(cfg, res, col)
    lines += _chain(res, col)
    lines += _conditions(res)
    lines += _endpoints(res, crit, col)
    lines += _controls(res, col)
    lines += _literal(res)
    lines += _arms(cfg, col)
    lines += _exploratory(col)
    lines += _pilot_calibration(cfg, col)
    lines += _missing(col, res)
    return "\n".join(lines).rstrip("\n") + "\n"


# ============================================================================ entry point
def code_sha256() -> str:
    """SHA-256 over the sources of :data:`CODE_MODULES` (name and bytes, in that order)."""
    h = hashlib.sha256()
    here = Path(__file__).parent
    for name in CODE_MODULES:
        h.update(name.encode() + b"\0" + (here / name).read_bytes() + b"\0")
    return h.hexdigest()


def run_report(cfg: ExperimentCfg, out_root: str | os.PathLike, force: bool = False,
               seeds: list[int] | None = None) -> dict:
    """Collect, analyse with the switches of the decision rule (``cfg.rule``) and write the
    report of ``cfg`` (module docstring).  Returns
    ``{"report_dir", "verdict", "verdict_label", "n_problems", "skipped", "files"}``; verdict and
    label are None without a bundle, ``n_problems`` counts the problems of ``collect`` and the
    input problems of the rule.  ``seeds``: a subset of the config's seeds (an interim report on
    the seeds that ran first, no finding): the report covers only these (``collect.collect(..., seeds=)``)
    and is written to ``report/seeds_<s1>_<s2>_...`` (seeds in config order); the full report
    stays in ``report/``.  ``seeds`` naming every seed of the config is the full report.
    summary.json records the seeds the report covers under ``seeds``."""
    chosen = collect.subset_seeds(cfg, seeds)
    subset = None if chosen == collect.subset_seeds(cfg, None) else chosen
    rdir = RunPaths.make(out_root, cfg.name).report_dir
    if subset is not None:
        rdir = rdir / ("seeds_" + "_".join(str(s) for s in subset))
    col = collect.collect(cfg, out_root, seeds=subset)
    key = collect.jsonable({"config_sha256": collect.config_sha256(cfg), "code_sha256": code_sha256(),
                            "inputs": col["inputs"], "seeds": chosen})
    outputs = list(OUTPUTS) + (["calibration.json"] if cfg.design.reference else [])
    if not force and all((rdir / name).exists() for name in outputs):
        try:
            stored = json.loads((rdir / "summary.json").read_text(encoding="utf-8"))
        except ValueError:
            stored = None
        if isinstance(stored, dict) and all(stored.get(k) == v for k, v in key.items()):
            analysis = stored.get("analysis") or {}
            return {"report_dir": str(rdir), "verdict": analysis.get("verdict"),
                    "verdict_label": analysis.get("verdict_label"), "n_problems": stored.get("n_problems"),
                    "skipped": True, "files": outputs}
    ev = cfg.eval
    res = None
    rule = dataclasses.asdict(cfg.rule)
    if col["bundle"] is not None:
        res = endpoints.analyse(col["bundle"], reps=int(ev.bootstrap_reps), reps_median=int(ev.bootstrap_reps_median),
                                boot_seed=int(ev.bootstrap_seed), rule=rule)
    crit = seed_criteria(col["bundle"], rule)
    n_problems = len(col["problems"]) + len((res or {}).get("input_problems") or [])
    if cfg.design.reference:
        collect.write_json(rdir / "calibration.json", col["calibration"])
    collect.write_text(rdir / "bericht.md", render(cfg, col, res, crit, subset=subset))
    collect.write_json(rdir / "summary.json", {
        **key, "experiment": cfg.name, "n_problems": n_problems, "rule": rule,
        "bootstrap": {"reps": int(ev.bootstrap_reps), "reps_median": int(ev.bootstrap_reps_median),
                      "seed": int(ev.bootstrap_seed)},
        "analysis": res, "seed_criteria": crit, "tables": col["tables"], "pilot": col["pilot"],
        "calibration": col["calibration"], "problems": col["problems"]})
    return {"report_dir": str(rdir), "verdict": None if res is None else res["verdict"],
            "verdict_label": None if res is None else res["verdict_label"], "n_problems": n_problems,
            "skipped": False, "files": outputs}
