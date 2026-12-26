"""Run simulated experiments through ``dauerfeuer.endpoints.analyse`` and store one compact row each.

One resumable command per run::

    nice -n 15 python checks/kennlinie/run.py --out checks/kennlinie/results/main.jsonl.gz \
        --worlds H1,A3,A4 --taus 0.01,0.02,0.05 --shared 0,3 --n 306 --seeds 3 --procs 3 --seconds 3600

Started again with the same arguments, it skips every experiment whose row is already in the
output file (key: world, tau, shared, idx, seeds) and appends the rest.  Experiments run in the
order idx 0, 1, 2, ... with all cells of one idx together, so a run that stops early (``--seconds``)
leaves every cell with about the same number of experiments.

The analysis is the package's own ``analyse`` (``reps=4000``, ``reps_median=500``, ``boot_seed=0``),
unchanged; which package is imported decides which rule code runs.  It needs the rule switches of
section 13 (``analyse(..., rule=...)``, since wave 3b; a package without them is refused at the
start), and every analysis checks that the rule the result names is the one asked for
(:func:`analyse`).  An analysis whose
``input_problems`` is not empty (``sim.py`` does not write the form that rule code reads) makes
the experiment an error row instead of a row with a verdict.  ``--expect-package DIR`` makes
every process check that ``dauerfeuer`` comes from ``DIR``.  The first row of every invocation
(``_meta``) records the package path and the SHA-256 of ``endpoints.py``, ``verdict.py``,
``stats.py`` and ``gates.py``; every row carries ``cv``, the first 12 hex digits of the SHA-256 of
those four hashes.  Workers are forked (they run the code the parent imported) and use one BLAS
thread each (``threadpoolctl`` plus ``OMP_NUM_THREADS=1``).

``--seeds 3``: the preregistered analysis of a 3-seed experiment (the defaults of every rule
switch), plus three counterfactual verdicts that only re-run ``verdict.decide`` (and
``subspace_state`` where the premise changes Unterraum) on the states of that analysis:

    cf.lock   E2 refuted if only the lock "für kein Maß ist L_m < 0 belegt" kept it from that:
              every other demand of "widerlegt" holds (section 5: l_m < 0,10 shown for every
              measure, A2 trained out, its budget used on the held-out stream and, since wave 3b,
              on the evaluation documents)
    cf.train  A2 counts as trained out: every consequence that section 4 gives an A2 that is not
              trained out (or of which that is unknown) is lifted.  "Ist A2 nicht austrainiert,
              sind E1, E2, E4 und der Teil „Block“ von Unterraum nicht widerlegt": E1, E2, E4
              refuted where only that kept them from it, and Unterraum evaluated with a block
              that may refute.  "... können E3 und Kapazität deshalb nicht erfüllt sein (ein
              „erfüllt“ wird unklar), und r* ist unbekannt" (wave 3b): E3 and Kapazität met where
              only that kept them from it, and r* the smallest rank that carries by the tests if
              every smaller rank is evaluable or cut (section 5, Kapazität; :func:`_r_star_trained`)
    cf.rstar  r* = the smallest carrying rank where r* is unknown because a smaller rank is
              neither evaluable nor cut (``r_star_unknown_reason`` "smaller_rank"); where it is
              unknown because A2 is not trained out, cf.rstar is the verdict, and cf.train lifts
              that if every rank below the smallest carrying one is evaluable or cut.  Otherwise r*
              is unknown for both reasons and no counterfactual lifts both: cf.train evaluates
              Unterraum with r* unknown (README, "Was die Regel ändert")

``--recompute-cf``: re-run the stored 3-seed experiments of the selection whose A2 was not trained
out (``tr`` != 1; only there can ``cf.train`` differ from the verdict) and replace their ``cf``.
Every other field must come out the same, else nothing is written; the file is rewritten with one
``_meta`` row (event ``recompute_cf``) that lists the rows whose ``cf`` changed.  A fresh run gives
the same rows directly.

``--seeds 5``: a 5-seed experiment (key with S = 5) analysed four times: its first three seeds and
all five, each with the preregistered seed criterion and with the section-13 alternative "nur
Vorzeichen und gepaarter t-Test".  The alternative is the package's rule switch
``seed_criterion: vorzeichen_t`` (:data:`RULES`; "met" = clause 1 and clause 3 wherever the seed
criterion applies).  Until wave 3b it was a monkeypatch of ``stats.seed_criterion`` with the same
"met" for the duration of one ``analyse`` call; the stored rows in ``results/`` come from that
(``run.py`` of commit 98a8d80 with the rule code of 2e1c46b).

Output: gzip, one JSON object per line, possibly several gzip members (one per invocation, with a
sync flush every ``FLUSH_ROWS`` rows).  A member cut off by a killed run is repaired on the next
start (its complete rows are kept).  Row fields are listed in README.md.

Exit status: 0 when every experiment this invocation ran has a row with a verdict (also when
``--seconds`` stopped it early: the same command continues); 5 when at least one ended in an error
row (stderr names how many and the first error; the next start retries it); 2 when another
process writes to the same file; 3 when the file holds rows of another rule code; 4 when
``--recompute-cf`` found a row that did not come out the same.
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse  # noqa: E402
import fcntl  # noqa: E402
import gzip  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import warnings  # noqa: E402
import zlib  # noqa: E402

import numpy as np  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

import sim  # noqa: E402

REPS, REPS_MEDIAN, BOOT_SEED = 4000, 500, 0
# the rule of each analysis (``analyse(..., rule=...)``, section 13): "pre" the preregistered
# defaults of every switch, "st" the alternative seed criterion "nur Vorzeichen und gepaarter t-Test"
RULES = {"pre": None, "st": {"seed_criterion": "vorzeichen_t"}}
RULE_FILES = ("endpoints.py", "verdict.py", "stats.py", "gates.py")
HARNESS_FILES = ("run.py", "sim.py")      # their SHA-256 go into the _meta rows (not into cv)
FLUSH_ROWS, FLUSH_SECONDS = 25, 30.0

VERDICT = {"ja": "ja", "nein": "nein", "nicht_entscheidbar": "ne"}
STATE = {"pass": "P", "fail": "F", "unclear": "U", "na": "A"}
COND_CODE = {"dauerfeuer": "E1", "gap": "E2", "few_components": "E4", "recovery": "E3", "beats_capacity": "Kap",
             "same_subspace": "Unt"}
CAP5_CONDS = ("dauerfeuer", "gap", "few_components")

ep = stats = verdict = None          # the package's modules, imported in main()


# --------------------------------------------------------------------------- code version
def code_version(root: str) -> dict:
    sha = {f: hashlib.sha256(open(os.path.join(root, f), "rb").read()).hexdigest() for f in RULE_FILES}
    cv = hashlib.sha256("".join(sha[f] for f in RULE_FILES).encode()).hexdigest()[:12]
    return {"package": root, "sha256": sha, "cv": cv}


def harness() -> dict:
    """SHA-256 of this simulation's own files (they decide the bundles and the counterfactuals)."""
    here = os.path.dirname(os.path.abspath(__file__))
    return {f: hashlib.sha256(open(os.path.join(here, f), "rb").read()).hexdigest() for f in HARNESS_FILES}


def _import_package(expect: str | None) -> dict:
    global ep, stats, verdict
    import dauerfeuer
    from dauerfeuer import endpoints as _ep, stats as _stats, verdict as _verdict
    ep, stats, verdict = _ep, _stats, _verdict
    root = os.path.dirname(os.path.realpath(dauerfeuer.__file__))
    for mod in (dauerfeuer, _ep, _stats, _verdict):
        if os.path.dirname(os.path.realpath(mod.__file__)) != root:
            raise RuntimeError(f"{mod.__name__} comes from {mod.__file__}, not from {root}")
    if expect is not None:
        want = os.path.realpath(expect)
        if not (root == want or root.startswith(want.rstrip("/") + "/")):
            raise RuntimeError(f"dauerfeuer comes from {root}, not from under {want}")
    if not hasattr(_ep, "normalise_rule"):
        raise RuntimeError(f"dauerfeuer from {root} has no rule switches (section 13, analyse(..., rule=...)), which "
                           "this run.py needs; the rule code of 2e1c46b runs with run.py and sim.py of 98a8d80 "
                           "(README, Befehle)")
    return code_version(root)


_CV: dict = {}


def _init_worker(expect: str | None, cv: str) -> None:
    """Every worker checks the package it runs (forked: the parent's modules) and its BLAS limit."""
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    got = _import_package(expect)
    if got["cv"] != cv:
        raise RuntimeError(f"worker {os.getpid()}: rule code {got['cv']} on disk differs from {cv} of the parent")
    threadpool_limits(limits=1, user_api="blas")
    _CV["cv"] = cv


# --------------------------------------------------------------------------- compact records
def reason_code(s: str) -> str:
    """A short code for one reason string of ``verdict.decide``; unknown wording gives '?:...'."""
    lab = {v: k for k, v in verdict.LABELS.items()}

    def cond(label: str) -> str:
        key = lab.get(label.strip())
        return COND_CODE.get(key, key) if key else "?" + label.strip()[:30]

    st = {v: STATE[k] for k, v in verdict.STATE_LABELS.items()}
    if s.startswith("Messkette: "):
        return "K:" + str(lab.get(s[len("Messkette: "):s.rfind(" [")], "?"))
    if s.startswith("Variante nicht gelaufen: "):
        return "R:" + str(lab.get(s[len("Variante nicht gelaufen: "):], "?"))
    if s.startswith("widerlegt: "):
        return "F:" + cond(s[len("widerlegt: "):])
    if s.startswith("dem widerspricht eine Variante ("):
        return "XF:" + cond(s[s.rfind("): ") + 3:])
    if s.startswith("eine Variante widerspricht ("):
        return "XP:" + cond(s[s.rfind("): ") + 3:])
    head = verdict.LABELS["cap5"] + ": "
    if s.startswith(head) and " nicht erfüllt [" in s:
        label, states = s[len(head):].split(" nicht erfüllt [", 1)
        return "C5:" + cond(label) + ":" + "".join(st.get(x.strip(), "-") for x in states.rstrip("]").split(","))
    for word, code in (("unklar: ", "U:"), ("nicht auswertbar: ", "A:")):
        if s.startswith(word):
            return code + cond(s[len(word):])
    if s.startswith("erfüllt: "):
        return ""
    return "?:" + s[:40]


def _r4(x) -> float | None:
    x = float(x)
    return round(x, 4) if np.isfinite(x) else None


def _counted(res: dict) -> dict:
    return {k: {"ran": v["ran"], "readings": {lab: st for lab, st in v["readings"].items()
                                              if lab not in v["readings_not_counted"]}}
            for k, v in res["variants"].items()}


def _every_seed_below(bundle: dict, m: str) -> bool:
    """The per-seed clause of "l_m < 0,10 shown", recomputed exactly as the analysis does it."""
    d = bundle["design"]
    k1 = np.asarray(bundle["arms"][d["cap"]]["kl"]["primary"][m], dtype=np.float64)
    k2 = np.asarray(bundle["arms"][d["budget"]]["kl"]["primary"][m], dtype=np.float64)
    num, den = (k1 - k2).mean(axis=1), k1.mean(axis=1)
    return bool(np.all(den > 0) and stats.every_seed(num, "<", ep.SESOI * den))


def _subspace(bundle: dict):
    """``subspace_state`` as ``analyse`` calls it (prepared bundle, the seeds of A2 with a dense
    block), with r* and "A2 trained out" left to the caller."""
    prep = ep.prepare(bundle)
    blk = ep._block(prep, ep._main_reading(prep["design"]))
    arm2 = ep._arm(prep, prep["design"]["budget"])
    with_block = [] if blk is None else [s for s, h in zip(arm2["seeds"], ep._has_block(blk)) if h]
    return lambda r_star, trained: ep.subspace_state(prep, r_star, with_block, BOOT_SEED, trained)


def _r_star_trained(main: dict) -> int | None:
    """r* of the main analysis if A2 counted as trained out (``cf.train``): the smallest of the
    ranks that carry by the tests but were withdrawn because A2 is not trained out
    (``carrying_ranks_withdrawn_not_trained_out``), if every smaller rank ran and is evaluable in
    the main analysis (path arm and control, ``ranks_usable``) or was cut (``ranks_cut``); else
    None.  Section 5, Kapazität: "r* ist der kleinste tragende Rang. Er steht nur fest, wenn A2
    austrainiert ist (Abschnitt 4) und jeder kleinere Rang gelaufen und auswertbar ist ... oder
    nach Abschnitt 12 gekürzt wurde", as ``endpoints.reading_states`` computes it.  Only for an A2
    that is not trained out (or of which that is unknown)."""
    if main.get("budget_arm_trained_out") is True:
        raise ValueError("_r_star_trained is for an A2 that is not trained out")
    carrying = main["carrying_ranks_withdrawn_not_trained_out"]
    if not carrying:
        return None
    usable, cut = main["ranks_usable"], set(main["ranks_cut"])
    below = [r for r in ep.RANKS if r < min(carrying)]
    if all((usable[r]["path"] and usable[r]["control"]) or r in cut for r in below):
        return int(min(carrying))
    return None


def counterfactuals(bundle: dict, res: dict) -> dict:
    """Verdicts with one premise lifted (see the module docstring); each only re-decides on the
    states of ``res``, the analysis of ``bundle`` with the defaults of every rule switch."""
    if res["rule"] != ep.RULE_DEFAULTS:
        raise ValueError(f"the counterfactuals need the analysis with the default rule, not {res['rule']}")
    main, T = res["main"], res["tests"]["main"]
    gap = main.get("gap") or {}
    trained = main.get("budget_arm_trained_out")
    negative = gap.get("negative_gap_established") or []
    # section 5, E2 "widerlegt": "Budget genutzt" on the held-out stream, and (wave 3b) on the
    # evaluation documents at least 95 % of the active neurons of A1 per side
    used = gap.get("budget_arm_uses_budget") is True and gap.get("eval_budget_used") is True
    small = all(f"main:l_{m}" in T and T[f"main:l_{m}"]["reject"] and T[f"main:l_{m}"]["value"] < ep.SESOI
                and _every_seed_below(bundle, m) for m in ep.MEASURES)
    cond = dict(res["conditions"])
    variants = _counted(res)
    withdrawn = main.get("refutations_withdrawn_not_trained_out") or []
    not_met = main.get("fulfilments_withdrawn_not_trained_out") or []
    smaller_rank = main.get("r_star_unknown_reason") == "smaller_rank"
    subspace = _subspace(bundle) if trained is not True or smaller_rank else None

    def decide(c: dict) -> str:
        return VERDICT[verdict.decide(res["chain"], c, variants)["verdict"]]

    out = {}
    e2_open = cond["gap"] in ("unclear", "na")
    # the lock: everything for "E2 widerlegt" holds except "für kein Maß ist L_m < 0 belegt"
    c = dict(cond)
    if e2_open and small and trained is True and used and negative:
        c["gap"] = "fail"
    out["lock"] = decide(c)
    # A2 not trained out (or unknown), section 4: "Ist A2 nicht austrainiert, sind E1, E2, E4 und
    # der Teil „Block“ von Unterraum nicht widerlegt ... Ist A2 nicht austrainiert oder ist das
    # unbekannt, können E3 und Kapazität deshalb nicht erfüllt sein (ein „erfüllt“ wird unklar), und
    # r* ist unbekannt."  All are lifted: the withdrawn refutations of E1 and E4, the E2 refutation
    # that needs a trained-out A2, the withdrawn fulfilments of E3 and Kapazität, and Unterraum
    # with a block that may refute and the r* of a trained-out A2.
    c = dict(cond)
    if trained is not True:
        for k in withdrawn:
            c[k] = "fail"
        for k in not_met:
            c[k] = "pass"
        if e2_open and small and used and not negative:
            c["gap"] = "fail"
        if subspace(main.get("r_star"), trained)["state"] != cond["same_subspace"]:
            raise RuntimeError("subspace_state called as analyse calls it gives another state than analyse")
        c["same_subspace"] = subspace(_r_star_trained(main), True)["state"]
    out["train"] = decide(c)
    # r* unknown because a smaller rank is neither evaluable nor cut: the path part of Unterraum
    # evaluated at the smallest carrying rank (A2 is trained out there: the reason would be
    # "not_trained_out" otherwise)
    out["rstar"] = VERDICT[res["verdict"]]
    if smaller_rank:
        sub = subspace(min(main["carrying_ranks"]), trained)
        out["rstar"] = decide({**cond, "same_subspace": sub["state"]})
    return out


def compact(bundle: dict, res: dict, full: bool = True) -> dict:
    """What the tables need from one analysis."""
    main, T = res["main"], res["tests"]["main"]
    gap = main.get("gap") or {}
    cap5 = (res["variants"].get("cap5") or {}).get("readings", {}).get("cap5", {})
    rec = {"v": VERDICT[res["verdict"]],
           "c": "".join(STATE[res["conditions"][k]] for k in verdict.CONDITIONS),
           "c5": "".join(STATE.get(cap5.get(k), "-") for k in CAP5_CONDS) if cap5 else "",
           "rs": [c for c in (reason_code(s) for s in res["reasons"]) if c],
           "ro": [COND_CODE[k] for k in res["rests_on"]],
           "ms": list(gap.get("M_star") or []),
           "ru": int(bool(main.get("r_star_unknown")))}
    if not full:
        return rec
    tr = main.get("budget_arm_trained_out")
    rec.update({
        "ch": [k for k, s in res["chain"].items() if s != "pass"],
        "nr": [k for k, v in res["variants"].items() if not v["ran"]],
        "x": {COND_CODE[k]: sorted({r.split(":")[0] for r in rs}) for k, rs in res["contradictions"].items()},
        "tr": None if tr is None else int(bool(tr)),
        "neg": list(gap.get("negative_gap_established") or []),
        "wd": [COND_CODE[k] for k in main.get("refutations_withdrawn_not_trained_out") or []],
        "rk": main.get("r_star"), "cr": list(main.get("carrying_ranks") or []),
        "maj": [int(r) for r, d in (main.get("ranks") or {}).items() if d.get("recovers_majority")],
        "bc": [int(r) for r, d in (main.get("ranks") or {}).items() if d.get("beats_control")],
        "cc": [int(r) for r, d in (main.get("ranks") or {}).items() if d.get("cannot_carry")],
        "lh": [int(r) for r, d in (main.get("ranks") or {}).items() if d.get("lead_below_half_gap_in_every_seed")],
    })
    for m in ("KA", "KN"):
        bits = ""
        for r in sim.RANKS:
            t = T.get(f"main:R_{m}_r{r}")
            bits += "1" if t is not None and t["reject"] and t["value"] is not None and t["value"] > t["null"] else "0"
        rec["R" + m] = bits               # R_m(r) > 0,5 belegt, ranks 0, 1, 2, 4, 8
    rec["l"] = {m: [_r4(x) for x in T[f"main:l_{m}"]["per_seed"]] for m in ("KA", "KN") if f"main:l_{m}" in T}
    T5 = res["tests"].get("cap5") or {}
    rec["l5"] = {m: [_r4(x) for x in T5[f"cap5:l_{m}"]["per_seed"]] for m in ("KA", "KN") if f"cap5:l_{m}" in T5}
    rec["L5"] = "".join("1" if T5.get(f"cap5:L_{m}", {}).get("reject") and (T5[f"cap5:L_{m}"]["value"] or 0) > 0 else "0"
                        for m in ("KA", "KN"))
    rec["cf"] = counterfactuals(bundle, res)
    return rec


# --------------------------------------------------------------------------- the analysis
def analyse(bundle: dict, criterion: str = "pre") -> dict:
    """The package's analysis with the rule ``RULES[criterion]``: "pre" the defaults of every
    switch of section 13, "st" the seed criterion "nur Vorzeichen und gepaarter t-Test"
    (``seed_criterion: vorzeichen_t``) with the other switches at their defaults.

    Raises ValueError for another ``criterion``, if the rule the result names is not that rule
    (normalised by the package, ``endpoints.normalise_rule``), and if the rule code names an input
    problem (``input_problems`` of its result): every simulated bundle is complete by construction,
    so a problem means that ``sim.py`` does not write the form this rule code reads.  The rule code
    sets such an input aside as unknown and goes on, so the verdict would change without an error;
    here the experiment becomes an error row instead (recorded, counted and retried on the next
    start)."""
    if criterion not in RULES:
        raise ValueError(f"criterion must be one of {list(RULES)}, not {criterion!r}")
    with threadpool_limits(limits=1, user_api="blas"):
        res = ep.analyse(bundle, reps=REPS, reps_median=REPS_MEDIAN, boot_seed=BOOT_SEED, rule=RULES[criterion])
    want = ep.normalise_rule(RULES[criterion])
    if res.get("rule") != want:
        raise ValueError(f"the analysis names the rule {res.get('rule')}, not {want}")
    problems = res["input_problems"]
    if problems:
        raise ValueError(f"the rule code names {len(problems)} input problems in the simulated bundle (sim.py does not "
                         f"write the form it reads); the first: {problems[0]}")
    return res


def experiment(key: tuple) -> dict:
    world, tau, shared, idx, S = key
    t0 = time.time()
    row = {"w": world, "t": tau, "sh": shared, "i": idx, "S": S}
    try:
        bundle, sg, su = sim.bundle_for(world, tau, shared, idx, S)
        row.update(sg=sg, su=su)
        if S == 3:
            row.update(compact(bundle, analyse(bundle)))
        else:
            b3 = sim.slice_seeds(bundle, 3)
            row["a"] = {"3": compact(b3, analyse(b3), full=False), "3st": compact(b3, analyse(b3, "st"), full=False),
                        "5": compact(bundle, analyse(bundle), full=False),
                        "5st": compact(bundle, analyse(bundle, "st"), full=False)}
    except Exception as exc:          # recorded, never silently dropped; retried on the next start
        row.update(error=repr(exc), tb=traceback.format_exc()[-2000:])
    row["cv"] = _CV.get("cv")
    row["sec"] = round(time.time() - t0, 2)
    return row


# --------------------------------------------------------------------------- output file
def read_rows(path: str) -> tuple[list[dict], bool]:
    """All complete rows of a (multi-member, possibly cut-off) gzip JSONL file; and whether the
    file was clean (every member complete)."""
    if not os.path.exists(path):
        return [], True
    data = open(path, "rb").read()
    text, clean = b"", True
    while data:
        d = zlib.decompressobj(wbits=31)
        try:
            text += d.decompress(data)
        except zlib.error:
            clean = False
            break
        if not d.eof:
            clean = False
            break
        data = d.unused_data
    lines = text.split(b"\n")
    rows = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i != len(lines) - 1:
                raise
            clean = False                  # a cut-off last line
    return rows, clean


def row_key(r: dict) -> tuple:
    return (r["w"], float(r["t"]), float(r["sh"]), int(r["i"]), int(r["S"]))


def write_rows(path: str, rows: list[dict]) -> None:
    """Replace ``path`` by ``rows`` (one gzip member; written to a temporary file first)."""
    tmp = path + ".tmp"
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    os.replace(tmp, path)


def recompute_cf(a, rows: list[dict], selection: set, cv: dict) -> int:
    """``--recompute-cf`` (module docstring): new ``cf`` for the rows with A2 not trained out."""
    keys = sorted({row_key(r) for r in rows if "_meta" not in r and "error" not in r and int(r["S"]) == 3
                   and r.get("tr") != 1 and row_key(r) in selection})
    print(f"rule code {cv['cv']} from {cv['package']}; recomputing the counterfactuals of {len(keys)} rows "
          f"(A2 not trained out) in {a.out}", flush=True)
    if not keys:
        print("nothing to recompute; file unchanged", flush=True)
        return 0
    t0, started, new = time.time(), time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), {}
    ctx = mp.get_context("fork")
    with ctx.Pool(a.procs, initializer=_init_worker, initargs=(a.expect_package, cv["cv"])) as pool:
        for row in pool.imap_unordered(experiment, keys, chunksize=1):
            new[row_key(row)] = json.loads(json.dumps(row, ensure_ascii=False))
    old = {row_key(r): r for r in rows if "_meta" not in r and "error" not in r}
    bad, changed = [], []
    for k in keys:
        n, o = new[k], old[k]
        diff = ["error"] if "error" in n else sorted(f for f in set(n) | set(o)
                                                      if f not in ("cf", "sec") and n.get(f) != o.get(f))
        if diff:
            bad.append((k, diff))
        elif n["cf"] != o["cf"]:
            changed.append({"key": list(k), "v": o["v"], "old": o["cf"], "new": n["cf"]})
    if bad:
        for k, diff in bad:
            print(f"{k}: differs in {diff}", file=sys.stderr)
        print(f"{len(bad)} of {len(keys)} rows did not come out the same: nothing written", file=sys.stderr)
        return 4
    out = [{**r, "cf": new[row_key(r)]["cf"]} if "_meta" not in r and "error" not in r and row_key(r) in new else r
           for r in rows]
    out.append({"_meta": {"event": "recompute_cf", "time": started,
                          "argv": sys.argv[1:], **cv, "harness": harness(), "rows": len(keys), "changed": changed,
                          "seconds": round(time.time() - t0, 1), "procs": a.procs, "python": platform.python_version(),
                          "numpy": np.__version__}})
    write_rows(a.out, out)
    print(f"finished: {len(keys)} rows recomputed in {time.time() - t0:.0f} s, cf changed in {len(changed)}; "
          f"{a.out} rewritten", flush=True)
    return 0


def parser() -> argparse.ArgumentParser:
    """The command line of :func:`main`.  ``compare.py`` reads the ``argv`` that the ``_meta`` rows
    record with it, to know which experiments an invocation asked for (:func:`selection`)."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, help="output file (.jsonl.gz), appended to")
    ap.add_argument("--worlds", default=",".join(sim.WORLD_ORDER))
    ap.add_argument("--taus", default="0.01,0.02,0.05")
    ap.add_argument("--shared", default="0,3")
    ap.add_argument("--n", type=int, default=100, help="experiments per cell (idx start .. start + n - 1)")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--seeds", type=int, choices=(3, 5), default=3)
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--seconds", type=float, default=float("inf"), help="stop after this many seconds")
    ap.add_argument("--expect-package", default=None, help="abort unless dauerfeuer is imported from under this directory")
    ap.add_argument("--allow-mixed-code", action="store_true",
                    help="append even if the file holds rows of another rule code (cv); off by default")
    ap.add_argument("--recompute-cf", action="store_true",
                    help="re-run the stored 3-seed rows of the selection with A2 not trained out and replace "
                         "their counterfactuals (cf); every other field must come out the same")
    return ap


def selection(a: argparse.Namespace) -> list[tuple]:
    """The experiments an invocation with the parsed arguments ``a`` asks for, in the order in which
    it runs them: idx ``start`` .. ``start + n - 1``, for each idx every world, tau and shared part;
    keys (world, tau, shared, idx, seeds) as :func:`row_key` makes them from a row."""
    worlds = a.worlds.split(",")
    taus = [float(x) for x in a.taus.split(",")]
    shared = [float(x) for x in a.shared.split(",")]
    return [(w, t, sh, i, a.seeds) for i in range(a.start, a.start + a.n) for w in worlds for t in taus
            for sh in shared]


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else [str(x) for x in argv]   # recorded in the _meta row
    ap = parser()
    a = ap.parse_args(args)
    warnings.filterwarnings("ignore", category=RuntimeWarning)

    cv = _import_package(a.expect_package)
    _CV["cv"] = cv["cv"]
    unknown = [w for w in a.worlds.split(",") if w not in sim.WORLDS]
    if unknown:
        ap.error(f"unknown worlds {unknown}")

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    # one writer per output file; the lock lives in the temporary directory, not next to the results
    tag = hashlib.sha1(os.path.abspath(a.out).encode()).hexdigest()[:16]
    lock = open(os.path.join(tempfile.gettempdir(), f"kennlinie-{tag}.lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"another run writes to {a.out}", file=sys.stderr)
        return 2
    rows, clean = read_rows(a.out)
    if not clean:                          # keep the complete rows of a cut-off member
        write_rows(a.out, rows)
        print(f"repaired {a.out}: kept {len(rows)} complete rows", flush=True)
    other = sorted({str(r.get("cv")) for r in rows if "_meta" not in r and r.get("cv") != cv["cv"]})
    if other and not a.allow_mixed_code:
        # existing keys would be skipped although another rule code computed them: use a new file
        print(f"{a.out} holds rows of another rule code (cv {', '.join(other)}; now {cv['cv']}): "
              "write to a new file", file=sys.stderr)
        return 3
    asked = selection(a)
    if a.recompute_cf:
        if a.seeds != 3:
            ap.error("--recompute-cf: only 3-seed rows carry counterfactuals")
        return recompute_cf(a, rows, {(w, float(t), float(sh), i, S) for w, t, sh, i, S in asked}, cv)
    done_keys = {row_key(r) for r in rows if "_meta" not in r and "error" not in r}
    todo = [k for k in asked if (k[0], float(k[1]), float(k[2]), k[3], k[4]) not in done_keys]
    print(f"rule code {cv['cv']} from {cv['package']}; {len(todo)} experiments to run, "
          f"{len(done_keys)} rows already in {a.out}", flush=True)

    meta = {"_meta": {"event": "start", "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "argv": args,
                      **cv, "harness": harness(), "reps": REPS, "reps_median": REPS_MEDIAN, "boot_seed": BOOT_SEED,
                      "procs": a.procs, "todo": len(todo), "python": platform.python_version(),
                      "numpy": np.__version__}}
    t0 = time.time()
    n_done = n_err = 0
    first_error = None
    stopped = False
    with gzip.open(a.out, "at", encoding="utf-8") as fh:
        fh.write(json.dumps(meta, separators=(",", ":")) + "\n")
        pending, last = 0, time.time()
        if todo:
            ctx = mp.get_context("fork")
            with ctx.Pool(a.procs, initializer=_init_worker, initargs=(a.expect_package, cv["cv"])) as pool:
                for row in pool.imap_unordered(experiment, todo, chunksize=1):
                    fh.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                    n_done += 1
                    if "error" in row:
                        n_err += 1
                        if first_error is None:
                            first_error = f"{row_key(row)}: {row['error'][:300]}"
                    pending += 1
                    if pending >= FLUSH_ROWS or time.time() - last > FLUSH_SECONDS:
                        fh.flush()             # GzipFile: sync flush, complete rows readable
                        pending, last = 0, time.time()
                    if n_done % 250 == 0:
                        print(f"{n_done}/{len(todo)} after {time.time() - t0:.0f} s", flush=True)
                    if time.time() - t0 > a.seconds:
                        stopped = True
                        print(f"time budget reached after {n_done} experiments", flush=True)
                        pool.terminate()
                        break
        end = {"_meta": {"event": "end", "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "cv": cv["cv"],
                         "done": n_done, "errors": n_err, "seconds": round(time.time() - t0, 1),
                         "stopped_by_budget": stopped, "procs": a.procs}}
        fh.write(json.dumps(end, separators=(",", ":")) + "\n")
    print(f"finished: {n_done} experiments ({n_err} errors) in {time.time() - t0:.0f} s", flush=True)
    if n_err:
        print(f"{n_err} of {n_done} experiments ended in an error row (retried on the next start); the first: "
              f"{first_error}", file=sys.stderr, flush=True)
        return 5
    return 0


if __name__ == "__main__":
    sys.exit(main())
