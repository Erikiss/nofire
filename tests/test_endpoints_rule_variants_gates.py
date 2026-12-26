"""Scenario tests with planted answers for the decision rule of ``docs/praeregistrierung.md``.

Scope: the measuring chain (section 6, "Messkette"), the variants (section 6, "Varianten"), the
decision rule end to end (section 7), the caveats fixed in advance (section 7), the "Lesarten
nach Wortlaut" (section 8), the Holm families (sections 4 and 6) and the gates of section 10
(``dauerfeuer/gates.py``).

Every expected value is derived from the TEXT of the preregistration, not from the
implementation: each scenario is a synthetic bundle in which, by the text, the state of a
condition or the verdict is known by construction (large planted effects, small noise), and
``endpoints.analyse(bundle, reps=4000, reps_median=500)`` has to return it.  Comments quote the
clause a test checks.  Where the text is ambiguous, the planted values are chosen so that every
reading gives the same answer, unless the test says which reading it takes.

The bundle factory below plants, relative to KL(A1) = 1 for both measures (KA, KN):

    gap                l_m = 0.4                 (A2 at 0.6; A1c5 at 1.2, A2c5 at 0.72; A2dense at 0.6)
    recovery           R_m = 0.8 for every path arm
    capacity           every control at 0.96, so D_m(r) = 0.28 and d_m(r) = 0.7
    dense block of A2  credit share 0.5 (query) and 0.4 (key); removing it costs 1.5 gaps;
                       residual damage 50 / 30 / 20 / 5 / 2 % at the stages mean, r1, r2, r4, r8
    neighbours         every draw counts and keeps 80 % of its damage at every stage
    subspace           F = 0.95 across seeds for block and path, 0.2 for the neighbours, 0.9
                       between block and path of one seed
    links              cancellation and n80 of every path arm 20 % below A1
    objectives         equal to the planted KL level of the arm (A2dense as A2), so every arm is
                       trained out
    chain, variants    every check passes, every variant ran and agrees with the main analysis

which by sections 5 to 7 is a "Ja" without any caveat.  Seeds 0, 1, 2 and 200 documents unless a
scenario says otherwise; every seed moves all arms by the same 1 %, every document by its own
factor (shared by all arms) and by 1 % noise of its own.
"""

from __future__ import annotations

import copy
import functools
import math
import zlib

import numpy as np
import pytest

from dauerfeuer import endpoints, gates
from dauerfeuer.stats import FAIL, NA, PASS, UNCLEAR

JA, NEIN, UNDECIDED = "ja", "nein", "nicht_entscheidbar"
UNKLAR = (UNCLEAR, NA)                     # "unklar" of the text may come back as either

MEASURES = ("KA", "KN")
RANKS = (0, 1, 2, 4, 8)
SCALE = {"KA": 0.2, "KN": 0.006}           # typical size of the two KL measures
PATH = {0: "A3", 1: "A4r1", 2: "A4r2", 4: "A4r4", 8: "A4r8"}
CTRL = {0: "K0", 1: "K1", 2: "K2", 4: "K4", 8: "K8"}
STAGES = ("intact", "none", "mean", "r1", "r2", "r4", "r8")
READINGS = ("primary", "shifted", "late")
DEFINITIONS = ("primary", "thr10", "thr50", "win512", "win1024", "stream")
ALL_BLOCKS = (*(("A2", d) for d in DEFINITIONS), ("A2c5", "primary"), ("A2dense", "primary"))
N_SUB = 48                                 # documents of the subspace comparison (section 5)
N_DRAWS = 40                               # neighbour draws per seed (section 6)

LEVELS = {"A1": 1.0, "A2": 0.6, "A2dense": 0.6, "LIN": 0.05, "A1c5": 1.2, "A2c5": 0.72,
          **{a: 0.68 for a in PATH.values()}, **{a: 0.96 for a in CTRL.values()}}
RHO = {"mean": 0.5, "r1": 0.3, "r2": 0.2, "r4": 0.05, "r8": 0.02}
RHO_NOT_REPLACEABLE = {"mean": 0.9, "r1": 0.8, "r2": 0.7, "r4": 0.6, "r8": 0.5}
BLOCK = {"n_dense": (6, 5), "dc": (0.5, 0.4), "snone": 0.6, "rho": RHO}
BLOCK_BY_DEFINITION = {"thr10": {"n_dense": (12, 10), "dc": (0.6, 0.5)}, "thr50": {"n_dense": (3, 2), "dc": (0.4, 0.3)}}

CONDITIONS = ("dauerfeuer", "gap", "few_components", "recovery", "beats_capacity", "same_subspace")
CHAIN_CHECKS = ("adapter", "data", "known_answer_identity", "known_answer_linear", "credit_arithmetic", "scale",
                "noise_floor", "cap_holds", "budget_parity", "completeness", "calibration")
VARIANTS = ("cap5", "windows", "dense_by_window", "dense_by_threshold", "start")
# section 6, table "Varianten", column "Wiederholt", and the readings of each variant ("je Lesart einmal")
REPEATED = {"cap5": {"dauerfeuer", "gap", "few_components"},
            "windows": {"gap", "recovery", "beats_capacity"},
            "dense_by_window": {"dauerfeuer", "few_components"},
            "dense_by_threshold": {"dauerfeuer", "few_components"},
            "start": {"dauerfeuer", "gap", "few_components"}}
N_READINGS = {"cap5": 1, "windows": 2, "dense_by_window": 3, "dense_by_threshold": 2, "start": 1}
# sections 4 and 6: planned family sizes
PLANNED_FAMILY = {"main": 52, "cap5": 12, "windows": 38, "dense_by_window": 24, "dense_by_threshold": 16, "start": 12}

# section 7, table "Vorab festgelegte Vorbehalte", in the order of its rows
CAVEATS = (
    "Der Nachbau trifft Tabelle 7 nur in der Größenordnung.",
    "Der Pfad holt die Lücke auf anderem Weg zurück als der Block.",
    "Das Dauerfeuer besteht überwiegend aus Neuronen, die auf 20 bis 50 % der Tokens feuern.",
    "Der dichte Pfad macht den sparsamen Teil unlesbarer.",
    "Die lineare Ersetzung kostet mehr als die ganze Lücke.",
    "A2 ist auch ohne seine dichten Neuronen treuer als A1; die Lücke stammt nicht allein vom Dauerfeuer.",
    "Der Startpunkt des Budget-Arms ist nicht geprüft.",
    "Der Pfad-Arm ist treuer als A2.",
    "Im Auswertungsfenster ist das Budget nicht gleich.",
    "Die Lücke schrumpft noch; mehr Training könnte sie schließen.",
    "Kontrolle mit einem Seed.",
)
(C_CALIBRATION, C_OTHER_WAY, C_MOSTLY_20_50, C_UNREADABLE, C_REPLACEMENT_COSTS, C_NOT_ONLY_DAUERFEUER,
 C_START, C_PATH_BEATS_A2, C_EVAL_BUDGET, C_GAP_SHRINKS, C_ONE_SEED) = CAVEATS
# section 12: "Eine Kürzung steht in der Konfiguration des Hauptrasters ..., und die Auswertung liest sie
# daraus."  A bundle without the plan of the configuration (design["planned"]; every bundle of this
# factory) cannot show it: the cuts are inferred from the results, and the report says so
C_CUTS_INFERRED = "Kürzungen erschlossen, nicht aus der Konfiguration gelesen."


@pytest.fixture(scope="module", autouse=True)
def _single_threaded_blas():
    """``analyse`` is thousands of small matrix products; several BLAS threads only fight each
    other (and other processes) on a shared machine.  Run time only, the numbers do not depend on it."""
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:                    # pragma: no cover - optional
        yield
        return
    with threadpool_limits(limits=1, user_api="blas"):
        yield


# =========================================================================== bundle factory
def _rng(*key) -> np.random.Generator:
    """A generator with a fixed seed per named component, so that a scenario differs from the
    clear "Ja" only in what it changes."""
    return np.random.default_rng(zlib.crc32("/".join(map(str, key)).encode()))


def _docbase(m: str, n_docs: int) -> np.ndarray:
    b = _rng("docbase", m, n_docs).lognormal(0.0, 0.3, n_docs)
    return b / b.mean()


def _level(levels: dict, arm: str, reading: str, m: str):
    for key in ((arm, reading, m), (arm, reading), (arm, m), arm):
        if key in levels:
            return levels[key]
    return LEVELS[arm]


def kl_values(arm: str, reading: str, m: str, seeds, n_docs: int, level) -> np.ndarray:
    """``[S, D]`` per-document KL: level (one number or one per seed) x seed factor x document
    factor x (1 + 1 % noise)."""
    level = np.broadcast_to(np.asarray(level, dtype=np.float64), (len(seeds),))
    out = np.empty((len(seeds), n_docs))
    for i, s in enumerate(seeds):
        xi = _rng("kl", arm, reading, m, s, n_docs).standard_normal(n_docs)
        out[i] = SCALE[m] * level[i] * (1 + 0.01 * s) * _docbase(m, n_docs) * (1 + 0.01 * xi)
    return out


def make_block(arm: str, definition: str, intact: dict, seeds, n_docs: int, spec: dict) -> dict:
    """One dense block.  ``spec``: ``n_dense`` per side (or ``n_dense_per_seed`` ``[S, 2]``),
    credit share ``dc`` per side, removal damage ``snone`` in units of SCALE[m] (a number or
    ``{m: number}``), residual shares ``rho`` per stage (``{stage: share}`` or ``{m: {stage: share}}``)."""
    S = len(seeds)
    if "n_dense_per_seed" in spec:
        n_dense = np.asarray(spec["n_dense_per_seed"], dtype=np.int64)
    else:
        n_dense = np.tile(np.asarray(spec["n_dense"], dtype=np.int64), (S, 1))
    has = n_dense.sum(axis=1) > 0
    den = _rng("links_per_doc", n_docs).integers(20, 60, n_docs).astype(np.float64)
    dc_num = np.zeros((S, 2, n_docs))
    kl_stage = {m: np.empty((S, len(STAGES), n_docs)) for m in MEASURES}
    for i, s in enumerate(seeds):
        for side in range(2):
            xi = _rng("dc", arm, definition, s, side, n_docs).standard_normal(n_docs)
            dc_num[i, side] = (n_dense[i, side] > 0) * spec["dc"][side] * den * (1 + 0.05 * xi)
        for m in MEASURES:
            snone = spec["snone"][m] if isinstance(spec["snone"], dict) else spec["snone"]
            rho = spec["rho"][m] if set(spec["rho"]) == set(MEASURES) else spec["rho"]
            xi = _rng("snone", arm, definition, m, s, n_docs).standard_normal(n_docs)
            s_none = has[i] * SCALE[m] * snone * (1 + 0.01 * s) * _docbase(m, n_docs) * (1 + 0.01 * xi)
            kl_stage[m][i, 0] = intact[m][i]
            kl_stage[m][i, 1] = intact[m][i] + s_none
            for j, stage in enumerate(STAGES[2:], start=2):
                xi = _rng("stage", arm, definition, m, s, stage, n_docs).standard_normal(n_docs)
                kl_stage[m][i, j] = intact[m][i] + rho[stage] * s_none * (1 + 0.01 * xi)
    return {"n_dense": n_dense, "dc_num": dc_num, "dc_den": den, "kl_stage": kl_stage}


def f_sums(key, f: float, n: int = N_SUB) -> dict:
    """Per-document sums with F close to ``f``: xx = a^2, yy = b^2, xy = f a b."""
    rng = _rng("f", *key)
    a, b = 1 + 0.1 * rng.standard_normal(n), 1 + 0.1 * rng.standard_normal(n)
    return {"xy": f * a * b, "xx": a * a, "yy": b * b}


# query heads of the per-head neighbour arrays that :func:`add_head_keys` writes: with two equal
# heads a sum over the heads divided by 2 is the layer value bitwise (x + x = 2x, 2x / 2 = x)
N_HEADS = 2


def add_head_keys(bundle: dict) -> dict:
    """The keys of the per-head form of wave 2b, derived in place from the layer form of a scenario,
    so that the analysis of the result is the layer form's wherever the dense blocks' damage
    S_KA(nichts) of a seed is above the noise floor of the draws, 0.1 % of KA(A2), which the per-head
    form also requires of the dense side (wave 2c; checked by
    ``test_the_per_head_form_of_add_head_keys_is_the_layer_form_where_the_dense_damage_passes_the_noise_floor``):
    ``neighbors`` gets ``ka_damage_head``
    (the layer damage ``ka_damage`` in each of :data:`N_HEADS` heads), ``covered`` (every head in
    every draw), ``ka_dense_head`` (per seed of the budget arm and stage none .. r8 the mean over the
    documents of KA(stage) - KA(intact) of its primary block, in each head: the dense blocks' damage
    that the layer form compared with) and ``uncovered_damage_share`` 0; every neighbour value of F
    in the layer form (sums) becomes ``{"nb": the sums, "block": the sums of the pair's block}`` (the
    block over all heads, which are all covered).  A key that is there already is kept, and a part
    whose source is missing or not in the layer form is left as it is (prepare names it)."""
    nb = bundle.get("neighbors")
    if isinstance(nb, dict):
        dmg = nb.get("ka_damage")
        try:
            dmg = None if dmg is None else np.asarray(dmg, dtype=np.float64)
        except (TypeError, ValueError):
            dmg = None
        if dmg is not None and dmg.ndim == 3:
            nb.setdefault("ka_damage_head", np.repeat(dmg[..., None], N_HEADS, axis=-1))
            nb.setdefault("covered", np.ones((*dmg.shape[:2], N_HEADS), dtype=bool))
        design = bundle.get("design") if isinstance(bundle.get("design"), dict) else {}
        blk = ((bundle.get("blocks") or {}).get(design.get("budget")) or {}).get("primary")
        try:
            ka = np.asarray(blk["kl_stage"]["KA"], dtype=np.float64)
        except (TypeError, KeyError, ValueError):
            ka = None
        if ka is not None and ka.ndim == 3 and ka.shape[1] >= len(STAGES):
            damage = ka[:, 1:len(STAGES)] - ka[:, :1]                # [S, 6, D]: as endpoints._damage
            per_seed = np.array([[float(damage[i, k].mean()) for k in range(len(STAGES) - 1)]
                                 for i in range(ka.shape[0])])
            nb.setdefault("ka_dense_head", np.repeat(per_seed[..., None], N_HEADS, axis=-1))
        unc = nb.get("uncovered_share")
        if unc is not None and np.ndim(unc) == 1:
            nb.setdefault("uncovered_damage_share", np.zeros(len(unc)))
    sub = bundle.get("subspace")
    if isinstance(sub, dict) and isinstance(sub.get("neighbors"), dict):
        block = sub.get("block") if isinstance(sub.get("block"), dict) else {}
        for pair, values in sub["neighbors"].items():
            if isinstance(values, list):
                sub["neighbors"][pair] = [
                    {"nb": v, "block": block.get(pair)} if isinstance(v, dict) and set(v) != {"nb", "block"} else v
                    for v in values]
    return bundle


def make_links(seeds, n_docs: int, factors: dict, n_links: int = 600) -> dict:
    """Aligned strong links.  ``factors``: arm -> (factor on cancellation, factor on n80)
    relative to the values of the cap arm."""
    out: dict = {a: {} for a in factors}
    for s in seeds:
        rng = _rng("links", s, n_docs)
        doc = np.sort(np.concatenate([np.arange(n_docs), rng.integers(0, n_docs, n_links - n_docs)]))
        canc = 1.0 + rng.lognormal(np.log(0.6), 0.4, n_links)
        n80 = rng.integers(100, 600, n_links).astype(np.float64)
        n80[rng.random(n_links) < 0.02] = np.nan          # a link without positive mass has no n80
        for a, (fc, fn) in factors.items():
            out[a][s] = {"doc": doc.copy(), "cancellation": canc * fc, "n80": np.round(n80 * fn)}
    return out


def make_bundle(seeds=(0, 1, 2), n_docs: int = 200, *, levels: dict | None = None, objectives: dict | None = None,
                blocks: dict | None = None, arm_seeds: dict | None = None, drop_ranks=(), with_links: bool = True,
                link_factors: dict | None = None, f: dict | None = None, neighbor_residual: float = 0.8,
                mutate=None) -> dict:
    """A complete bundle (layout: module docstring of ``dauerfeuer/endpoints.py``).  Without
    arguments: the clear "Ja" of the module docstring.

    levels             {arm | (arm, reading) | (arm, measure) | (arm, reading, measure): KL level
                       relative to KL(A1) = 1; one number or one per seed}
    objectives         {arm: level of the held-out training objective, one number or one per
                       seed}; default: LEVELS of the arm, A2dense as A2
    blocks             {(budget arm, definition): {field: value}}, overrides of BLOCK
    arm_seeds          {arm: seeds} for an arm that ran with other seeds than the design
    drop_ranks         ranks whose path arm and capacity control were cut (section 12)
    link_factors       {arm: (factor on cancellation, factor on n80)} relative to A1
    f                  planted F values: block, block_full, neighbors (number, {pair: number} or
                       callable(pair)); path, path_full (number or callable(rank, pair));
                       block_vs_path (number, {seed: number} or callable(rank, seed))
    neighbor_residual  share of its removal damage that a neighbour draw keeps at every stage
    mutate             callback on the finished bundle
    """
    seeds = list(seeds)
    levels, objectives, blocks, arm_seeds = levels or {}, objectives or {}, blocks or {}, arm_seeds or {}
    path = {r: a for r, a in PATH.items() if r not in drop_ranks}
    ctrl = {r: a for r, a in CTRL.items() if r not in drop_ranks}
    design = {"kind": "main_grid", "cap": "A1", "budget": "A2", "budget_dense_start": "A2dense", "linear": "LIN",
              "alt_cap": "A1c5", "alt_budget": "A2c5", "path": dict(PATH), "capacity": dict(CTRL)}
    names = ["A1", "A2", "A2dense", "LIN", "A1c5", "A2c5", *path.values(), *ctrl.values()]

    arms: dict = {}
    for a in names:
        sd = list(arm_seeds.get(a, seeds))
        if a in ("A1", "A2"):
            readings = READINGS
        elif a in (*PATH.values(), *CTRL.values()):
            readings = ("primary", "shifted")
        else:
            readings = ("primary",)
        kl = {rd: {m: kl_values(a, rd, m, sd, n_docs, _level(levels, a, rd, m)) for m in MEASURES} for rd in readings}
        default = objectives.get("A2", LEVELS["A2"]) if a == "A2dense" else LEVELS[a]
        obj = np.broadcast_to(np.asarray(objectives.get(a, default), dtype=np.float64), (len(sd),))
        arms[a] = {"seeds": sd, "kl": kl, "objective": obj * np.asarray([1 + 0.01 * s for s in sd])}

    blk: dict = {}
    for a, defs in (("A2", DEFINITIONS), ("A2c5", ("primary",)), ("A2dense", ("primary",))):
        blk[a] = {}
        for d in defs:
            spec = {**BLOCK, **BLOCK_BY_DEFINITION.get(d, {}), **({"snone": 0.72} if a == "A2c5" else {}),
                    **blocks.get((a, d), {})}
            blk[a][d] = make_block(a, d, arms[a]["kl"]["primary"], arms[a]["seeds"], n_docs, spec)

    ka_none = np.stack([SCALE["KA"] * 0.3 * (1 + 0.1 * _rng("nb", s).random(N_DRAWS)) for s in seeds])   # [S, draws]
    neighbors = {"ka_damage": np.concatenate([ka_none[:, :, None],
                                              np.repeat(neighbor_residual * ka_none[:, :, None], len(STAGES) - 2, axis=2)],
                                             axis=2),
                 "uncovered_share": np.zeros(len(seeds))}

    fv = {"block": 0.95, "block_full": 0.99, "neighbors": 0.2, "path": 0.95, "path_full": 0.99, "block_vs_path": 0.9,
          **(f or {})}

    def fval(kind, *key):
        v = fv[kind]
        if callable(v):
            return v(*key)
        return v[key[-1]] if isinstance(v, dict) else v

    pairs = [f"{a}-{b}" for i, a in enumerate(seeds) for b in seeds[i + 1:]]
    subspace = {
        "block": {p: f_sums(("block", p), fval("block", p)) for p in pairs},
        "block_full": {p: f_sums(("block_full", p), fval("block_full", p)) for p in pairs},
        "neighbors": {p: [f_sums(("nb", p, i), fval("neighbors", p)) for i in range(10)] for p in pairs},
        "path": {r: {p: f_sums(("path", r, p), fval("path", r, p)) for p in pairs} for r in path},
        "path_full": {r: {p: f_sums(("path_full", r, p), fval("path_full", r, p)) for p in pairs} for r in path},
        "block_vs_path": {r: {s: f_sums(("bvp", r, s), fval("block_vs_path", r, s)) for s in seeds} for r in path},
    }

    factors = {"A1": (1.0, 1.0), **{a: (0.8, 0.8) for a in path.values()}, **(link_factors or {})}
    links = make_links(seeds, n_docs, factors) if with_links else {}

    def per_side(a, value):
        return np.full((len(arms[a]["seeds"]), 2), value)

    chain = {
        "adapter_rel_err": 3e-6,
        "adapter_kl": 6e-9,
        "data_ok": True,
        "identity_kl": {"KA": 1e-9, "KN": 1e-10},
        "scale": {"KN_mean_ablation": 20 * SCALE["KN"], "KA_uniform": 10 * SCALE["KA"]},
        "noise_native": {m: 1e-5 * SCALE[m] for m in MEASURES},
        "noise_arm": {a: {m: np.full(len(arms[a]["seeds"]), 1e-4 * SCALE[m]) for m in MEASURES} for a in names},
        "credit_arith": {a: np.full(len(arms[a]["seeds"]), 1e-5) for a in ("A1", "A2")},
        "cap": {a: {"dense_credit": per_side(a, 0.001), "frac_over": per_side(a, 0.002)}
                for a in ("A1", "A1c5", *path.values(), *ctrl.values())},
        "budget": {a: {"active_ratio_stream": per_side(a, 0.99), "head_ratio_max": per_side(a, 1.03),
                       "active_ratio_eval": per_side(a, 1.0)} for a in ("A2", "A2c5", "A2dense")},
        "calibration": {"passed": True, "outside_factor3": False},
    }
    bundle = {"seeds": seeds, "design": design, "arms": arms, "blocks": blk, "neighbors": neighbors,
              "subspace": subspace, "links": links, "chain": chain, "training_gap": {"gap_75": 0.10, "gap_end": 0.09}}
    if mutate is not None:
        mutate(bundle)
    return add_head_keys(bundle)


# a clear refutation of the gap (E2, row "widerlegt"): l_m = 0.02 in the main analysis, with
# cap 5 %, in the shifted and late windows and with the dense start; A2 uses its budget (99 % of
# the active neurons of A1) and reaches a lower objective than A1
NEIN_LEVELS = {"A2": 0.98, "A2dense": 0.98, "A2c5": 1.176,
               **{a: 0.984 for a in PATH.values()}, **{a: 0.998 for a in CTRL.values()}}
NEIN_OBJECTIVES = {"A2": 0.98, "A2c5": 1.176}


def make_nein(levels: dict | None = None, objectives: dict | None = None, **kw) -> dict:
    return make_bundle(levels={**NEIN_LEVELS, **(levels or {})}, objectives={**NEIN_OBJECTIVES, **(objectives or {})}, **kw)


def mutations(*fns):
    def mutate(b):
        for fn in fns:
            fn(b)
    return mutate


def setitem(*path_and_value):
    """Mutation ``bundle[k0][k1]...[kn] = value`` (the last key may be an index tuple)."""
    *path, key, value = path_and_value

    def mutate(b):
        obj = b
        for k in path:
            obj = obj[k]
        obj[key] = value
    return mutate


# =========================================================================== scenarios
SCENARIOS: dict = {}


def scenario(name: str, fn) -> None:
    assert name not in SCENARIOS, name
    SCENARIOS[name] = fn


def analyse(bundle: dict) -> dict:
    return endpoints.analyse(bundle, reps=4000, reps_median=500)


@functools.lru_cache(maxsize=None)
def run(name: str) -> dict:
    """The analysis of a named scenario (computed once per test session; do not mutate)."""
    return analyse(SCENARIOS[name]())


def bundle_of(name: str) -> dict:
    """A fresh copy of the scenario's bundle, for values computed by hand."""
    return SCENARIOS[name]()


def brief(res: dict) -> str:
    return (f"verdict={res['verdict']} conditions={res['conditions']} "
            f"chain_not_pass={[k for k, v in res['chain'].items() if v != PASS]} "
            f"variants={ {k: (v['ran'], v['readings']) for k, v in res['variants'].items()} } "
            f"contradictions={res['contradictions']} rests_on={res['rests_on']} notes={res['notes']}")


scenario("ja", make_bundle)
scenario("ja5", lambda: make_bundle(seeds=(0, 1, 2, 3, 4)))
scenario("nein", make_nein)


# ---- the measuring chain: one way to fail each check, one way to lack its numbers
def _a2_two_seeds_of_three(b):
    """A2 delivered complete files for the seeds 0 and 1 only."""
    a2 = b["arms"]["A2"]
    a2["seeds"], a2["objective"] = a2["seeds"][:2], a2["objective"][:2]
    for rd in a2["kl"].values():
        for m in MEASURES:
            rd[m] = rd[m][:2]
    for blk in b["blocks"]["A2"].values():
        blk["n_dense"], blk["dc_num"] = blk["n_dense"][:2], blk["dc_num"][:2]
        blk["kl_stage"] = {m: v[:2] for m, v in blk["kl_stage"].items()}
    b["chain"]["budget"]["A2"] = {k: v[:2] for k, v in b["chain"]["budget"]["A2"].items()}
    b["chain"]["credit_arith"]["A2"] = b["chain"]["credit_arith"]["A2"][:2]
    b["chain"]["noise_arm"]["A2"] = {m: v[:2] for m, v in b["chain"]["noise_arm"]["A2"].items()}


def _no_a2(b):
    """A2 delivered nothing."""
    del b["arms"]["A2"], b["blocks"]["A2"], b["chain"]["budget"]["A2"]
    del b["chain"]["credit_arith"]["A2"], b["chain"]["noise_arm"]["A2"]


def _lin_seed1_kn_times_4(b):
    b["arms"]["LIN"]["kl"]["primary"]["KN"][1] *= 4.0     # 20 % of KN(A1) in seed 1, 5 % in the others


BREAK_CHECK = {
    "adapter": setitem("chain", "adapter_rel_err", 5e-4),
    "data": setitem("chain", "data_ok", False),
    "known_answer_identity": setitem("chain", "identity_kl", "KN", 5e-6),
    "known_answer_linear": _lin_seed1_kn_times_4,
    "credit_arithmetic": setitem("chain", "credit_arith", "A2", 2, 5e-3),
    "scale": setitem("chain", "scale", "KA_uniform", 0.5 * SCALE["KA"]),
    "noise_floor": setitem("chain", "noise_arm", "K8", "KN", 0, 0.01 * SCALE["KN"]),
    "cap_holds": setitem("chain", "cap", "A1", "dense_credit", (1, 0), 0.05),
    "budget_parity": setitem("chain", "budget", "A2", "active_ratio_stream", (2, 1), 1.05),
    "completeness": _a2_two_seeds_of_three,
    "calibration": setitem("chain", "calibration", "passed", False),
}
DROP_CHECK = {
    "adapter": lambda b: b["chain"].pop("adapter_rel_err"),
    "data": lambda b: b["chain"].pop("data_ok"),
    "known_answer_identity": lambda b: b["chain"].pop("identity_kl"),
    "known_answer_linear": lambda b: (b["arms"].pop("LIN"), b["chain"]["noise_arm"].pop("LIN")),
    "credit_arithmetic": lambda b: b["chain"]["credit_arith"].pop("A2"),
    "scale": lambda b: b["chain"].pop("scale"),
    "noise_floor": lambda b: b["chain"].pop("noise_native"),
    "cap_holds": lambda b: b["chain"]["cap"].pop("A1"),
    "budget_parity": lambda b: b["chain"]["budget"].pop("A2"),
    "completeness": _no_a2,
    "calibration": lambda b: b["chain"].pop("calibration"),
}
for _check in CHAIN_CHECKS:
    for _base, _make in (("ja", make_bundle), ("nein", make_nein)):
        scenario(f"chain_fail/{_check}/{_base}", functools.partial(_make, mutate=BREAK_CHECK[_check]))
    # missing numbers next to a clearly refuted condition (the "Ja" side: the bundle without any chain numbers)
    scenario(f"chain_missing/{_check}/nein", functools.partial(make_nein, mutate=DROP_CHECK[_check]))
for _base, _make in (("ja", make_bundle), ("nein", make_nein)):
    scenario(f"chain_absent/{_base}", functools.partial(_make, mutate=lambda b: b.pop("chain")))

# ---- arms that count as not run because they miss their own cap check (section 6)
# A4r2 is the only path arm that recovers the larger part of the gap (all others recover 10 %),
# and it misses "Deckel hält" (dense neurons carry 5 % of the credit on one side in seed 0)
_ONLY_R2_RECOVERS = {**{PATH[r]: 0.96 for r in (0, 1, 4, 8)}, "A4r2": 0.68}
scenario("only_r2_recovers", lambda: make_bundle(levels=_ONLY_R2_RECOVERS))
scenario("only_r2_recovers_r2_misses_cap", lambda: make_bundle(
    levels=_ONLY_R2_RECOVERS, mutate=setitem("chain", "cap", "A4r2", "dense_credit", (0, 0), 0.05)))
scenario("control_k0_misses_cap", lambda: make_bundle(mutate=setitem("chain", "cap", "K0", "dense_credit", (1, 1), 0.05)))


# ---- variants that did not run
def _drop_cap5(b):
    del b["arms"]["A1c5"], b["arms"]["A2c5"], b["blocks"]["A2c5"]
    del b["chain"]["cap"]["A1c5"], b["chain"]["budget"]["A2c5"]
    del b["chain"]["noise_arm"]["A1c5"], b["chain"]["noise_arm"]["A2c5"]


def _drop_windows(b):
    for arm in b["arms"].values():
        arm["kl"].pop("shifted", None)
        arm["kl"].pop("late", None)


def _drop_start(b):
    del b["arms"]["A2dense"], b["blocks"]["A2dense"], b["chain"]["budget"]["A2dense"], b["chain"]["noise_arm"]["A2dense"]


def _drop_definitions(*definitions):
    def mutate(b):
        for d in definitions:
            del b["blocks"]["A2"][d]
    return mutate


def _drop_reading(reading, arms):
    def mutate(b):
        for a in arms:
            del b["arms"][a]["kl"][reading]
    return mutate


DROP_VARIANT = {
    "cap5": _drop_cap5,
    "windows": _drop_windows,
    "dense_by_window": _drop_definitions("win512", "win1024", "stream"),
    "dense_by_threshold": _drop_definitions("thr10", "thr50"),
    "start": _drop_start,
}
for _name, _mut in DROP_VARIANT.items():
    scenario(f"not_run/{_name}", functools.partial(make_bundle, mutate=_mut))
# one reading of a variant is missing
PARTIAL_VARIANT = {
    "windows": _drop_reading("late", ("A1", "A2")),
    "dense_by_window": _drop_definitions("stream"),
    "dense_by_threshold": _drop_definitions("thr10"),
}
for _name, _mut in PARTIAL_VARIANT.items():
    scenario(f"partly_run/{_name}", functools.partial(make_bundle, mutate=_mut))
scenario("nein_cap5_not_run", lambda: make_nein(mutate=_drop_cap5))

# the 5 % pair misses its own cap check or its own budget parity (values that fail whether a
# criterion is read per seed and side or pooled over seeds)
CAP5_VIOLATIONS = {
    "A1c5 dense credit": setitem("chain", "cap", "A1c5", "dense_credit", (0, 1), 0.05),
    "A1c5 neurons over the cap": setitem("chain", "cap", "A1c5", "frac_over", 2, np.array([0.05, 0.05])),
    "A2c5 active neurons on the stream": setitem("chain", "budget", "A2c5", "active_ratio_stream", (1, 1), 1.05),
    "A2c5 budget of a head": setitem("chain", "budget", "A2c5", "head_ratio_max", (0, 0), 1.3),
    "A2c5 active neurons on the evaluation documents": setitem("chain", "budget", "A2c5", "active_ratio_eval", (2, 1), 1.5),
}
for _what, _mut in CAP5_VIOLATIONS.items():
    scenario(f"cap5_violation/{_what}", functools.partial(make_bundle, mutate=_mut))

# ---- cap 5 %: E2 is neither met nor refuted there (gap of 40 % in seeds 0 and 1, -4 % in seed 2:
# no seed criterion, "l < 0,10" not established); the main analysis is the clear "Ja"
scenario("ja_cap5_gap_unclear", lambda: make_bundle(levels={"A2c5": [0.72, 0.72, 1.25]}))

# ---- contradictions against a "Ja"
# cap 5 %: the gap is refuted there (l_m = 0.02; A2c5 uses its budget, objective below A1c5's)
scenario("ja_vs_cap5_gap", lambda: make_bundle(levels={"A2c5": 1.176}, objectives={"A2c5": 1.176}))
# windows: the gap is refuted in the primary window without the positions 0 to 31
scenario("ja_vs_late_gap", lambda: make_bundle(levels={("A2", "late"): 0.98}))
# windows: in the shifted windows every path arm recovers 10 % of the gap
scenario("ja_vs_shifted_recovery", lambda: make_bundle(levels={(a, "shifted"): 0.96 for a in PATH.values()}))
# dense by window: by the firing rates on the held-out stream no neuron is dense in any seed
scenario("ja_vs_stream_no_dense", lambda: make_bundle(blocks={("A2", "stream"): {"n_dense": (0, 0)}}))
# dense by window: the block by the stream firing rates is not replaceable (rho_m(8) = 0.5)
scenario("ja_vs_stream_not_replaceable", lambda: make_bundle(blocks={("A2", "stream"): {"rho": RHO_NOT_REPLACEABLE}}))
# start: with A2dense the gap is refuted; its objective equals A2's, so the refutation counts
scenario("ja_vs_start_gap", lambda: make_bundle(levels={"A2dense": 0.98}))
# start: A2dense has no dense neuron in any seed (E1 refuted there); objective as A2's
scenario("ja_vs_start_no_dense", lambda: make_bundle(blocks={("A2dense", "primary"): {"n_dense": (0, 0)}}))
# dense by threshold: with "dense from 10 %" the block is not replaceable (rho(8) = 0.5)
scenario("ja_vs_thr10_not_replaceable", lambda: make_bundle(blocks={("A2", "thr10"): {"rho": RHO_NOT_REPLACEABLE}}))

# ---- A2dense: objective and budget parity (section 6, "Varianten"; section 4)
# objective of A2dense 0.9 against 0.6 for A2 in every seed (seed criterion met)
scenario("ja_vs_start_gap_objective_higher", lambda: make_bundle(levels={"A2dense": 0.98}, objectives={"A2dense": 0.9}))
scenario("ja_vs_start_no_dense_objective_higher", lambda: make_bundle(
    blocks={("A2dense", "primary"): {"n_dense": (0, 0)}}, objectives={"A2dense": 0.9}))
# higher on average (0.77 against 0.61) but lower in seed 2: the seed criterion is not met
scenario("ja_vs_start_gap_objective_higher_not_by_criterion", lambda: make_bundle(
    levels={"A2dense": 0.98}, objectives={"A2dense": [0.9, 0.9, 0.5]}))
# A2dense misses budget parity on the stream (103 % of the active neurons of A1 in one seed and side)
_A2DENSE_NO_PARITY = setitem("chain", "budget", "A2dense", "active_ratio_stream", (1, 0), 1.03)
scenario("ja_vs_start_gap_no_parity", lambda: make_bundle(levels={"A2dense": 0.98}, mutate=_A2DENSE_NO_PARITY))

# ---- A2 not trained out because A2dense, with budget parity, reaches a lower objective
# (0.5 against 0.6 in every seed).  Section 4: "Ein nicht austrainierter Arm widerlegt nichts".
# The other variants that use A2 would refute: its stream block is not replaceable, it has no
# neuron dense from 10 %, it shows no gap in the window without the positions 0 to 31.
scenario("a2_not_trained_out/stream_not_replaceable", lambda: make_bundle(
    objectives={"A2dense": 0.5}, blocks={("A2", "stream"): {"rho": RHO_NOT_REPLACEABLE}}))
scenario("a2_not_trained_out/thr10_no_dense", lambda: make_bundle(
    objectives={"A2dense": 0.5}, blocks={("A2", "thr10"): {"n_dense": (0, 0)}}))
scenario("a2_not_trained_out/late_gap", lambda: make_bundle(objectives={"A2dense": 0.5}, levels={("A2", "late"): 0.98}))
# ... and in the main analysis: A2 has no dense neuron in any seed (E1 "widerlegt" if A2 counted)
scenario("a2_not_trained_out/main_no_dense", lambda: make_bundle(
    objectives={"A2dense": 0.5}, blocks={("A2", "primary"): {"n_dense": (0, 0)}}))

# ---- a "Nein" and the variants
# the only refuted condition (gap) is contradicted by cap 5 %, where the gap is 40 %
scenario("nein_vs_cap5", lambda: make_nein(levels={"A2c5": 0.72}, objectives={"A2c5": 0.72}))
# gap and few components are refuted everywhere, except that cap 5 % shows a gap
_ALL_NOT_REPLACEABLE = {key: {"rho": RHO_NOT_REPLACEABLE} for key in ALL_BLOCKS}
scenario("nein_two_refuted_one_contradicted", lambda: make_nein(
    levels={"A2c5": 0.72}, objectives={"A2c5": 0.72}, blocks=_ALL_NOT_REPLACEABLE))
# ... and "dense from 10 %" is replaceable, which contradicts the second refutation as well
scenario("nein_two_refuted_both_contradicted", lambda: make_nein(
    levels={"A2c5": 0.72}, objectives={"A2c5": 0.72},
    blocks={k: v for k, v in _ALL_NOT_REPLACEABLE.items() if k != ("A2", "thr10")}))
# few components is the only refuted condition; nothing contradicts it
scenario("nein_few_components", lambda: make_bundle(blocks=_ALL_NOT_REPLACEABLE))
# ... except "dense from 50 %"
scenario("nein_few_components_vs_thr50", lambda: make_bundle(
    blocks={k: v for k, v in _ALL_NOT_REPLACEABLE.items() if k != ("A2", "thr50")}))
# the dense start shows a gap of 40 % (objective as A2's, so A2 stays trained out)
scenario("nein_vs_start", lambda: make_nein(levels={"A2dense": 0.6}))
# the dense start reaches a clearly lower objective than A2 and holds budget parity
scenario("nein_dense_start_better", lambda: make_nein(levels={"A2dense": 0.6}, objectives={"A2dense": 0.6}))
# ... and the same without budget parity (one head at 130 % of its budget)
scenario("nein_dense_start_better_no_parity", lambda: make_nein(
    levels={"A2dense": 0.6}, objectives={"A2dense": 0.6},
    mutate=setitem("chain", "budget", "A2dense", "head_ratio_max", (2, 1), 1.3)))
# the only refuted condition is E3: every path arm recovers 10 % of the gap in the primary window;
# in the shifted windows every path arm recovers 80 %
scenario("nein_recovery_vs_shifted", lambda: make_bundle(levels={(a, "primary"): 0.96 for a in PATH.values()}))

# ---- the 5 % pair cut to one seed (section 12, first cut)
_ONE_SEED = {"A1c5": (0,), "A2c5": (0,)}
scenario("cap5_one_seed", lambda: make_bundle(arm_seeds=_ONE_SEED))
scenario("cap5_one_seed_gap_refuted", lambda: make_bundle(arm_seeds=_ONE_SEED, levels={"A2c5": 1.176},
                                                          objectives={"A2c5": 1.176}))
scenario("nein_cap5_one_seed_gap_met", lambda: make_nein(arm_seeds=_ONE_SEED, levels={"A2c5": 0.72},
                                                         objectives={"A2c5": 0.72}))

# ---- E4 in the variants has no specificity: every neighbour draw keeps only 1 % of its damage,
# less than the 5 % of the dense blocks at the stage c = 4
scenario("not_specific", lambda: make_bundle(neighbor_residual=0.01))

# ---- rule 5: nothing refuted, not everything met.  Every path arm recovers 20 % of the gap in
# seed 0 and 90 % in the seeds 1 and 2 (pooled 67 %): neither "in every seed" above nor below
scenario("recovery_unclear", lambda: make_bundle(
    levels={a: [1 - 0.2 * 0.4, 1 - 0.9 * 0.4, 1 - 0.9 * 0.4] for a in PATH.values()}))

# ---- caveats (section 7), one trigger each
scenario("caveat/calibration", lambda: make_bundle(mutate=lambda b: b["chain"].update(calibration=gates.calibration_check(
    {"KN": 0.0062 * 5, "KA": 0.200, "n80": 322.0, "cancellation": 1.6, "cap_holds": True,
     "KN_mean_ablation": 1.0, "KA_uniform": 5.0}))))
# F between block and path of rank r* = 0 is 0.3 in seed 1
scenario("caveat/block_vs_path", lambda: make_bundle(
    f={"block_vs_path": lambda r, s: 0.3 if (r == 0 and s == 1) else 0.9}))
# ... and the same for rank 8, which is not r*
scenario("caveat/block_vs_path_other_rank", lambda: make_bundle(
    f={"block_vs_path": lambda r, s: 0.3 if (r == 8 and s == 1) else 0.9}))
scenario("caveat/mostly_20_50", lambda: make_bundle(blocks={("A2", "thr50"): {"dc": (0.1, 0.1)}}))
scenario("caveat/none_from_50", lambda: make_bundle(blocks={("A2", "thr50"): {"n_dense": (0, 0)}}))
# the query side alone is below half (0.1 of 0.5), both sides together are not (0.5 of 0.9)
scenario("caveat/sides_together", lambda: make_bundle(blocks={("A2", "thr50"): {"dc": (0.1, 0.4)}}))
# rank r* = 0: cancellation of A3 50 % above A1, its n80 20 % below
scenario("caveat/unreadable", lambda: make_bundle(link_factors={"A3": (1.5, 0.8)}))
# ... and the same for an arm that is not the arm of rank r*
scenario("caveat/unreadable_other_rank", lambda: make_bundle(link_factors={"A4r8": (1.5, 1.5)}))
# S_KN(8) = 0.08 * 8 = 0.64 against a gap of 0.4 (KL units of A1 = 1); KA untouched
scenario("caveat/replacement_costs", lambda: make_bundle(blocks={("A2", "primary"): {
    "snone": {"KA": 0.6, "KN": 8.0}, "rho": {"KA": RHO, "KN": {**RHO, "r4": 0.09, "r8": 0.08}}}}))
# S_KA(none) = 0.2 against a gap of 0.4; KN untouched
scenario("caveat/not_only_dauerfeuer", lambda: make_bundle(blocks={("A2", "primary"): {"snone": {"KA": 0.2, "KN": 0.6}}}))
# KN is not in M* (gap 5 %; path arms and controls of KN placed for R = 0.8 and d = 0.7):
# S_KN(8) >= L_KN, and in a second bundle S_KN(none) < L_KN, both for a measure outside M*
_KN_OUTSIDE_MSTAR = {("A2", "KN"): 0.95, **{(a, "KN"): 0.96 for a in PATH.values()},
                     **{(a, "KN"): 0.995 for a in CTRL.values()}}
scenario("caveat/replacement_costs_outside_mstar", lambda: make_bundle(levels=_KN_OUTSIDE_MSTAR, blocks={
    ("A2", "primary"): {"snone": {"KA": 0.6, "KN": 1.2}, "rho": {"KA": RHO, "KN": {**RHO, "r8": 0.05}}}}))
scenario("caveat/not_only_dauerfeuer_outside_mstar", lambda: make_bundle(levels=_KN_OUTSIDE_MSTAR, blocks={
    ("A2", "primary"): {"snone": {"KA": 0.6, "KN": 0.03}}}))
scenario("caveat/start", lambda: make_bundle(mutate=_A2DENSE_NO_PARITY))
# R_m = 1.2 for the arm of rank r* = 0
scenario("caveat/path_beats_a2", lambda: make_bundle(levels={"A3": 1 - 1.2 * 0.4}))
# ... and the same for the arm of rank 8 only
scenario("caveat/other_rank_beats_a2", lambda: make_bundle(levels={"A4r8": 1 - 1.2 * 0.4}))
scenario("caveat/eval_budget", lambda: make_bundle(mutate=setitem("chain", "budget", "A2", "active_ratio_eval", (1, 1), 1.07)))
# 108 % on the evaluation documents for A2c5 and A2dense (within their parity), A2 at 100 %
scenario("caveat/eval_budget_other_arms", lambda: make_bundle(mutate=mutations(
    setitem("chain", "budget", "A2c5", "active_ratio_eval", (1, 1), 1.08),
    setitem("chain", "budget", "A2dense", "active_ratio_eval", (1, 1), 1.08))))
scenario("caveat/gap_shrinks", lambda: make_bundle(mutate=setitem("training_gap", "gap_end", 0.04)))
scenario("caveat/several_next_to_nein", lambda: make_nein(mutate=mutations(
    setitem("chain", "calibration", "outside_factor3", True),
    setitem("chain", "budget", "A2", "active_ratio_eval", (1, 1), 1.07),
    setitem("training_gap", "gap_end", 0.04))))

# ---- "Lesarten nach Wortlaut"
# all four simple readings say "Nein": no dense neuron, a gap small against the spread of the
# seeds, leads small (or negative) against the spread, F = 0.1
scenario("literal_nein", lambda: make_bundle(
    levels={"A1": [1.0, 1.3, 0.7], "A2": [0.98, 1.25, 0.72],
            **{PATH[r]: [0.9, 1.2, 0.6] for r in (0, 1, 2, 4)}, **{CTRL[r]: [0.91, 1.19, 0.62] for r in (0, 1, 2, 4)},
            "A4r8": 1.5, "K8": 0.96},
    blocks={("A2", "primary"): {"n_dense": (0, 0)}},
    f={"block": 0.1, "path": 0.1}))
# A2 is far LESS faithful than A1 (L_m = -0.4), and has dense neurons in seed 2 only
scenario("literal_mixed", lambda: make_bundle(
    levels={"A2": 1.4}, blocks={("A2", "primary"): {"n_dense_per_seed": [[0, 0], [0, 0], [6, 5]]}}))


# ---- Holm: the ranks 2 and 4 are cut, E5 has no links
def _noisy_r8(sd: float):
    """Document noise on the KA damage of stage 8 of the primary block, with mean zero in every
    seed: rho_KA(8) keeps its value of 0.02 and only its p-value against 0.10 moves."""
    def mutate(b):
        ka = b["blocks"]["A2"]["primary"]["kl_stage"]["KA"]
        for i in range(ka.shape[0]):
            eta = _rng("holm", i).standard_normal(ka.shape[2])
            ka[i, STAGES.index("r8")] += sd * SCALE["KA"] * (eta - eta.mean())
    return mutate


R8_NOISE = 0.45
scenario("cut", lambda: make_bundle(drop_ranks=(2, 4), with_links=False))
scenario("cut_marginal", lambda: make_bundle(drop_ranks=(2, 4), with_links=False, mutate=_noisy_r8(R8_NOISE)))


# =========================================================================== helpers of the tests
def holm_by_hand(pvalues: dict, size: int) -> dict:
    """Holm's step-down adjustment in a family of ``size`` planned tests: the i-th smallest
    p-value (i = 0, 1, ...) is multiplied by ``size - i``, capped at 1 and made monotone."""
    out, running = {}, 0.0
    for i, (key, p) in enumerate(sorted(pvalues.items(), key=lambda kv: kv[1])):
        running = max(running, min(1.0, (size - i) * p))
        out[key] = running
    return out


def computed_p(table: dict) -> dict:
    return {k: row["p"] for k, row in table.items() if row["p"] is not None and not math.isnan(row["p"])}


def seed_means(bundle: dict, arm: str, m: str, reading: str = "primary") -> np.ndarray:
    return np.asarray(bundle["arms"][arm]["kl"][reading][m], dtype=np.float64).mean(axis=1)


def pooled_sd(x, y) -> float:
    """Pooled standard deviation over the seeds within two series (section 4, seed criterion)."""
    return math.sqrt((np.var(x, ddof=1) + np.var(y, ddof=1)) / 2)


def f_by_hand(sums: dict) -> float:
    return float(np.sum(sums["xy"]) / math.sqrt(np.sum(sums["xx"]) * np.sum(sums["yy"])))


def by_key(d: dict, key):
    return d[key] if key in d else d[str(key)]


def reading_states(res: dict, variant: str, label_part: str) -> list[dict]:
    """The states of the readings of a variant whose label contains ``label_part``."""
    return [st for label, st in res["variants"][variant]["readings"].items() if label_part in label]


def refuted(res: dict) -> set:
    return {c for c, s in res["conditions"].items() if s == FAIL}


def assert_chain_passes(res: dict, *, except_for: tuple = ()):
    assert {k for k, v in res["chain"].items() if v != PASS} == set(except_for), brief(res)


def assert_all_variants_ran(res: dict):
    assert all(res["variants"][v]["ran"] for v in VARIANTS), brief(res)


def assert_all_met(res: dict):
    assert res["conditions"] == {c: PASS for c in CONDITIONS}, brief(res)


def assert_nein_rests_on(res: dict, condition: str):
    """Section 7: "bei einem Nein die widerlegten Bedingungen"; the refuted condition that no
    variant contradicts is among those the verdict names, and it names only refuted ones."""
    assert res["verdict"] == NEIN, brief(res)
    assert condition in res["rests_on"], brief(res)
    assert set(res["rests_on"]) <= refuted(res), brief(res)


# =========================================================================== the planted bundles
def test_clear_ja_is_ja_without_caveat():
    # section 7, step 4: "Sind alle sechs erfüllt: Ja, solange keine Variante einer Bedingung widerspricht."
    res = run("ja")
    assert res["verdict"] == JA, brief(res)
    assert_all_met(res)
    assert_chain_passes(res)
    assert_all_variants_ran(res)
    assert res["contradictions"] == {}
    # section 7: "bei einem Ja die Maße in M* und r*"; every rank carries, r* is the smallest
    assert sorted(res["main"]["gap"]["M_star"]) == ["KA", "KN"]
    assert res["main"]["r_star"] == 0
    # section 7, caveats: none of the triggers is planted
    assert res["notes"] == []


def test_clear_ja_reports_the_states_of_every_variant():
    # section 7: "Zu jedem Urteil nennt der Befund die Zustände aller Bedingungen in der Hauptanalyse und in
    # jeder Variante".  Section 6: the column "Wiederholt" of the table and "je Lesart einmal" (Fenster:
    # the shifted windows, and for E2 additionally the primary window without the positions 0 to 31;
    # dichte Menge nach Fenster: 512, 1 024, stream; nach Schwelle: 10 %, 50 %).
    res = run("ja")
    for variant in VARIANTS:
        readings = res["variants"][variant]["readings"]
        assert len(readings) == N_READINGS[variant], (variant, readings)
        assert set().union(*readings.values()) == REPEATED[variant], (variant, readings)
        assert all(state == PASS for st in readings.values() for state in st.values()), (variant, readings)
    assert set(reading_states(res, "windows", "late")[0]) == {"gap"}


def test_clear_ja_with_five_seeds():
    # section 2: "Alle Regeln gelten unverändert für mehr Seeds."
    res = run("ja5")
    assert res["verdict"] == JA, brief(res)
    assert_all_met(res)
    assert_chain_passes(res)
    assert res["notes"] == []
    assert res["main"]["r_star"] == 0
    assert res["family_sizes"] == PLANNED_FAMILY


def test_clear_nein_rests_on_the_refuted_gap():
    # section 5, E2 "widerlegt": l_m < 0.10 established for both measures, A2 trained out and
    # using its budget, no negative gap.  Section 7, step 3: "Ist eine Bedingung widerlegt: Nein,
    # solange mindestens einer widerlegten Bedingung keine Variante widerspricht."
    res = run("nein")
    assert res["conditions"]["gap"] == FAIL, brief(res)
    assert res["conditions"]["dauerfeuer"] == PASS and res["conditions"]["few_components"] == PASS, brief(res)
    # E3 and capacity need "E2 erfüllt", the path part of the subspace needs r*: "Unklar ist sie
    # auch, wenn sie sich nicht auswerten lässt, weil eine Voraussetzung fehlt."
    for cond in ("recovery", "beats_capacity", "same_subspace"):
        assert res["conditions"][cond] in UNKLAR, brief(res)
    assert_chain_passes(res)
    assert_all_variants_ran(res)
    assert res["contradictions"] == {}
    assert_nein_rests_on(res, "gap")
    assert res["rests_on"] == ["gap"]
    assert res["notes"] == []


# =========================================================================== measuring chain, end to end
@pytest.mark.parametrize("check", CHAIN_CHECKS)
@pytest.mark.parametrize("base", ["ja", "nein"])
def test_failing_chain_check_means_not_decidable(check, base):
    # section 6: "Jede dieser Prüfungen muss bestehen. Sonst wird nichts entschieden."
    # section 7, step 1: "Besteht eine Prüfung der Messkette nicht, oder fehlt sie: nicht entscheidbar."
    res = run(f"chain_fail/{check}/{base}")
    assert res["chain"][check] != PASS, brief(res)
    assert res["verdict"] == UNDECIDED, brief(res)
    if check != "completeness":            # a budget arm without a seed touches other checks too
        assert_chain_passes(res, except_for=(check,))
        # the conditions are what they were: all met, or the gap clearly refuted
        if base == "ja":
            assert_all_met(res)
        else:
            assert res["conditions"]["gap"] == FAIL, brief(res)


@pytest.mark.parametrize("check", CHAIN_CHECKS)
def test_chain_check_without_numbers_means_not_decidable(check):
    # section 7, step 1: "... oder fehlt sie: nicht entscheidbar."
    res = run(f"chain_missing/{check}/nein")
    assert res["chain"].get(check) != PASS, brief(res)
    assert res["verdict"] == UNDECIDED, brief(res)
    if check != "completeness":
        assert_chain_passes(res, except_for=(check,))
    if check not in ("completeness", "budget_parity"):
        # (without the budget numbers of A2 the row "widerlegt" of E2 cannot be evaluated either)
        assert res["conditions"]["gap"] == FAIL, brief(res)


@pytest.mark.parametrize("base", ["ja", "nein"])
def test_bundle_without_any_chain_numbers_is_not_decidable(base):
    # (without the budget numbers of A2, E2 cannot be refuted either: "A2 nutzt sein Budget" is part of
    # the row "widerlegt"; so this bundle is about step 1 alone)
    res = run(f"chain_absent/{base}")
    assert res["verdict"] == UNDECIDED, brief(res)
    # (completeness and the linear known answer are read from the arms themselves)
    from_arms = ("completeness", "known_answer_linear")
    assert all(res["chain"].get(k) != PASS for k in CHAIN_CHECKS if k not in from_arms), brief(res)


# =========================================================================== measuring chain, exact criteria
@functools.lru_cache(maxsize=None)
def _base_bundle(n_seeds: int = 3) -> dict:
    return make_bundle(seeds=tuple(range(n_seeds)))


def chain_state(check: str, mutate=None, n_seeds: int = 3) -> str:
    b = copy.deepcopy(_base_bundle(n_seeds))
    if mutate is not None:
        mutate(b)
    states, _ = endpoints.chain_states(b)
    return states.get(check)


def test_chain_states_of_the_clear_bundle_all_pass():
    states, _ = endpoints.chain_states(_base_bundle())
    assert states == {k: PASS for k in CHAIN_CHECKS}
    assert run("ja")["chain"] == states


@pytest.mark.parametrize("value, passes", [(1.9e-4, True), (2e-4, False), (2.1e-4, False)])
def test_adapter_threshold(value, passes):
    # "Adapter: ... relative Abweichung unter 2e-4"
    assert (chain_state("adapter", setitem("chain", "adapter_rel_err", value)) == PASS) is passes


@pytest.mark.parametrize("rel_err, kl, state", [
    (1.9e-4, 9.9e-7, PASS),         # both below their limits
    (3e-6, 1e-6, FAIL),             # "Mit dem nachgebauten Block eingehängt liegt KN unter 1e-6": strictly
    (3e-6, 2e-6, FAIL),             # KN fails alone
    (2e-4, 6e-9, FAIL),             # the relative deviation fails alone
    (None, 6e-9, NA),               # either number missing: the check is missing (section 7, rule 1)
    (3e-6, None, NA),
])
def test_adapter_needs_both_its_criteria(rel_err, kl, state):
    # section 6, Messkette, Adapter: "Der nachgebaute Attention-Block reproduziert die Ausgabe der Bibliothek
    # (relative Abweichung unter 2e-4). Die Ausgabe der Bibliothek selbst, an derselben Stelle eingehängt, lässt
    # die Logits unverändert (relative Abweichung unter 2e-4). Mit dem nachgebauten Block eingehängt liegt KN
    # unter 1e-6."  The bundle carries the larger of the two deviations and KN.
    def mutate(b):
        for key, value in (("adapter_rel_err", rel_err), ("adapter_kl", kl)):
            if value is None:
                b["chain"].pop(key)
            else:
                b["chain"][key] = value
    assert chain_state("adapter", mutate) == state


def test_adapter_logit_deviation_is_reported_and_no_criterion():
    # section 6: "Die größte relative Abweichung der Logits mit dem nachgebauten Block ist kein Kriterium. ...
    # Sie wird mit diesem Vergleichswert berichtet."  (Pythia-410m: 5e-3 to 7e-3 at a KN of about 6e-9.)
    b = copy.deepcopy(_base_bundle())
    b["chain"].update(rel_err_logits=6e-3, rel_err_logits_noise=5e-3, kl_noise=5e-9)
    states, info = endpoints.chain_states(b)
    assert states["adapter"] == PASS
    assert info["adapter"] == {"rel_err": 3e-6, "kl": 6e-9, "rel_err_logits": 6e-3, "rel_err_logits_noise": 5e-3,
                               "kl_noise": 5e-9}


def test_active_neuron_ratios_are_reported_per_side_also_below_one():
    # section 6: "Das Verhältnis aktiver Neuronen von A2 zu A1 wird je Seite für Strom und
    # Auswertungsdokumente berichtet, auch wenn es unter 1 liegt."  Planted: 0.99 on the stream, 1.0 on
    # the evaluation documents; 0.93 for the key side of seed 1 on the evaluation documents.
    b = copy.deepcopy(_base_bundle())
    b["chain"]["budget"]["A2"]["active_ratio_eval"][1, 1] = 0.93
    states, info = endpoints.chain_states(b)
    assert states["budget_parity"] == PASS
    assert info["budget_parity"]["active_ratio_stream_per_side"] == {"q": [0.99] * 3, "k": [0.99] * 3}
    assert info["budget_parity"]["active_ratio_eval_per_side"] == {"q": [1.0] * 3, "k": [1.0, 0.93, 1.0]}
    assert run("ja")["chain_details"]["budget_parity"]["active_ratio_stream_per_side"]["q"] == [0.99] * 3


def test_data_check():
    # "Daten: Alle Ergebnisdateien stammen von derselben Konfiguration und denselben Tokens (Hashes). Kein
    # Auswertungstext kommt wörtlich im Trainingspool vor."
    assert chain_state("data", setitem("chain", "data_ok", True)) == PASS
    assert chain_state("data", setitem("chain", "data_ok", False)) != PASS


@pytest.mark.parametrize("kl, passes", [
    ({"KA": 9e-7, "KN": 9e-7}, True),
    ({"KA": 1e-6, "KN": 1e-9}, False),      # "KN < 1e-6 und KA < 1e-6": strictly below
    ({"KA": 1e-9, "KN": 2e-6}, False),
    ({"KA": 2e-6, "KN": 1e-9}, False),
    pytest.param({"KA": 1e-9}, False, id="KN not measured"),
])
def test_identity_threshold_holds_for_both_measures(kl, passes):
    # "bekannte Antwort, exakt: Die exakte Identitäts-Initialisierung ergibt KN < 1e-6 und KA < 1e-6."
    assert (chain_state("known_answer_identity", setitem("chain", "identity_kl", kl)) == PASS) is passes


def _lin_at(fractions: dict):
    """LIN at the given fraction of KL_m(A1) on every document: {measure: fraction per seed}."""
    def mutate(b):
        for m in MEASURES:
            frac = np.broadcast_to(np.asarray(fractions.get(m, 0.05), dtype=np.float64), (len(b["seeds"]),))
            b["arms"]["LIN"]["kl"]["primary"][m] = frac[:, None] * b["arms"]["A1"]["kl"]["primary"][m]
    return mutate


@pytest.mark.parametrize("fractions, passes", [
    ({"KA": 0.09, "KN": 0.09}, True),
    # the reference is KL(A1): 8 % of KL(A1) is 13 % of KL(A2) and still passes
    ({"KA": 0.08, "KN": 0.08}, True),
    ({"KA": 0.11}, False),                  # "für beide Maße"
    ({"KN": 0.11}, False),
    # "in jedem Seed": the mean over the seeds is 8.3 %, one seed is at 15 %
    ({"KA": [0.05, 0.05, 0.15]}, False),
    ({"KN": [0.15, 0.05, 0.05]}, False),
])
def test_linear_known_answer_is_judged_per_seed_and_measure_against_a1(fractions, passes):
    # "bekannte Antwort, linear: LIN erreicht in jedem Seed höchstens 10 % von KL_m(A1), für beide Maße."
    # (the fractions are clear of 10 % whether KL_m(A1) is taken in the seed or over the seeds)
    assert (chain_state("known_answer_linear", _lin_at(fractions)) == PASS) is passes


def test_linear_known_answer_needs_every_seed():
    # LIN with complete files for the seeds 0 and 1 only has not run ("Ein Arm ist gelaufen, wenn für
    # jeden Seed alle Ergebnisdateien vorliegen"); "in jedem Seed" cannot be shown
    def mutate(b):
        lin = b["arms"]["LIN"]
        lin["seeds"], lin["objective"] = lin["seeds"][:2], lin["objective"][:2]
        lin["kl"]["primary"] = {m: v[:2] for m, v in lin["kl"]["primary"].items()}
    assert chain_state("known_answer_linear", mutate) != PASS


@pytest.mark.parametrize("arm", ["A1", "A2"])
@pytest.mark.parametrize("seed", [0, 2])
@pytest.mark.parametrize("value, passes", [(1e-3, True), (1.1e-3, False)])
def test_credit_arithmetic_threshold_in_a1_and_a2(arm, seed, value, passes):
    # "Credit-Arithmetik: In A1 und A2 ... Abweichung höchstens 1e-3 · Σ|C_ab|"
    assert (chain_state("credit_arithmetic", setitem("chain", "credit_arith", arm, seed, value)) == PASS) is passes


@pytest.mark.parametrize("arm", ["A1", "A2"])
def test_credit_arithmetic_needs_both_arms(arm):
    assert chain_state("credit_arithmetic", lambda b: b["chain"]["credit_arith"].pop(arm)) != PASS


@pytest.mark.parametrize("key, m", [("KN_mean_ablation", "KN"), ("KA_uniform", "KA")])
def test_scale_holds_in_every_seed(key, m):
    # "Skala: In jedem Seed liegt KN(A1) unter dem Wert bei Mittelwert-Ablation der Attention-Schicht und
    # KA(A1) unter dem Wert bei gleichverteilter Attention."
    per_seed = seed_means(_base_bundle(), "A1", m)
    assert per_seed.argmax() == 2 and per_seed.mean() < 0.995 * per_seed.max()
    assert chain_state("scale", setitem("chain", "scale", key, 1.001 * per_seed.max())) == PASS
    # above the mean over the seeds, below the value of seed 2
    between = 0.5 * (per_seed.mean() + per_seed.max())
    assert chain_state("scale", setitem("chain", "scale", key, between)) != PASS
    assert chain_state("scale", setitem("chain", "scale", key, 0.5 * per_seed.min())) != PASS


@pytest.mark.parametrize("m", MEASURES)
@pytest.mark.parametrize("share, passes", [(0.0009, True), (0.0011, False)])
def test_noise_floor_of_the_native_model(m, share, passes):
    # "Rauschboden ... Natives Modell: Die KL zwischen den beiden Durchläufen ... liegt für die
    # Next-Token-Verteilung und für das Attention-Muster unter 0,1 % von KL_m(A1)."
    kl_a1 = seed_means(_base_bundle(), "A1", m).mean()
    assert (chain_state("noise_floor", setitem("chain", "noise_native", m, share * kl_a1)) == PASS) is passes


@pytest.mark.parametrize("m", MEASURES)
def test_noise_floor_of_the_native_model_needs_both_measures(m):
    # "... liegt für die Next-Token-Verteilung und für das Attention-Muster unter 0,1 % von KL_m(A1)":
    # with one of the two not measured, the check is missing
    assert chain_state("noise_floor", lambda b: b["chain"]["noise_native"].pop(m)) != PASS


def test_chain_check_measured_for_one_measure_only_is_not_decidable_end_to_end():
    # section 7, step 1: "Besteht eine Prüfung der Messkette nicht, oder fehlt sie: nicht entscheidbar."
    # The clear "Ja", but the native noise floor was measured for the attention pattern only.
    res = analyse(make_bundle(mutate=lambda b: b["chain"]["noise_native"].pop("KN")))
    assert res["chain"]["noise_floor"] != PASS
    assert res["verdict"] == UNDECIDED


CONDITION_ARMS = ("A1", "A2", *PATH.values(), *CTRL.values())


@pytest.mark.parametrize("arm", CONDITION_ARMS)
def test_noise_floor_is_judged_for_every_arm_of_the_conditions(arm):
    # "Jeder Arm der Bedingungen: Auf jedem der erneut gemessenen Dokumente ändert sich das
    # Dokument-Mittel von KL_m um höchstens 0,1 % von KL_m(A1)."
    m = MEASURES[CONDITION_ARMS.index(arm) % 2]
    seed = CONDITION_ARMS.index(arm) % 3
    kl_a1 = seed_means(_base_bundle(), "A1", m)      # per seed; they differ by 1 % each

    def change_of(value):
        return setitem("chain", "noise_arm", arm, m, seed, value)

    assert chain_state("noise_floor", change_of(0.0009 * kl_a1.min())) == PASS
    assert chain_state("noise_floor", change_of(0.0015 * kl_a1.max())) != PASS
    # an arm of the conditions that ran but was not measured twice: the check lacks numbers
    assert chain_state("noise_floor", lambda b: b["chain"]["noise_arm"].pop(arm)) != PASS


def test_noise_floor_does_not_judge_the_linear_arm():
    # LIN is the known answer of the chain, not an arm of a condition; its criterion is the
    # 10 % of the row "bekannte Antwort, linear"
    def mutate(b):
        b["chain"]["noise_arm"]["LIN"] = {m: np.full(3, 0.05 * SCALE[m]) for m in MEASURES}
    assert chain_state("noise_floor", mutate) == PASS
    assert chain_state("noise_floor", lambda b: b["chain"]["noise_arm"].pop("LIN")) == PASS


def test_noise_floor_does_not_ask_for_arms_that_were_cut():
    # section 12: the ranks 2 and 4 may be cut; an arm that never ran has no second pass
    b = make_bundle(drop_ranks=(2, 4))
    assert not {"A4r2", "A4r4", "K2", "K4"} & set(b["chain"]["noise_arm"])
    states, _ = endpoints.chain_states(b)
    assert states["noise_floor"] == PASS


@pytest.mark.parametrize("field, entry, value, passes", [
    ("dense_credit", (0, 0), 0.01, True),       # "höchstens 1 % des Credits je Seite"
    ("dense_credit", (0, 1), 0.011, False),
    ("dense_credit", (2, 0), 0.011, False),     # "in jedem Seed"
    ("frac_over", (1, 1), 0.01, True),          # "höchstens 1 % der Neuronen über dem 1,15-Fachen des Deckels"
    # 5 % on both sides of one seed: above 1 % per side, per seed and pooled over all seeds
    ("frac_over", 0, np.array([0.05, 0.05]), False),
    ("frac_over", 2, np.array([0.05, 0.05]), False),
])
def test_cap_holds_criteria_of_a1(field, entry, value, passes):
    # "Deckel hält: In A1 tragen dichte Neuronen in jedem Seed höchstens 1 % des Credits je Seite, und auf dem
    # zurückgehaltenen Strom liegen höchstens 1 % der Neuronen über dem 1,15-Fachen des Deckels."
    assert (chain_state("cap_holds", setitem("chain", "cap", "A1", field, entry, value)) == PASS) is passes


@pytest.mark.parametrize("field, entry, value, passes", [
    ("active_ratio_stream", (0, 0), 1.02, True),    # "in jedem Seed je Seite höchstens 102 % ... von A1"
    ("active_ratio_stream", (0, 1), 1.021, False),
    ("active_ratio_stream", (2, 0), 1.021, False),
    ("head_ratio_max", (1, 0), 1.10, True),         # "je Head und Seite höchstens 110 % seines Budgets"
    ("head_ratio_max", (1, 1), 1.3, False),
    ("active_ratio_eval", (2, 1), 1.10, True),      # "auf den Auswertungsdokumenten je Seite höchstens 110 %"
    ("active_ratio_eval", (0, 0), 1.5, False),      # (above 110 % per seed and pooled over the seeds)
    ("active_ratio_stream", (1, 1), 0.5, True),     # fewer active neurons than A1 is not a violation
])
def test_budget_parity_criteria_of_a2(field, entry, value, passes):
    # "Budget-Parität: A2 hat in jedem Seed je Seite höchstens 102 % der aktiven Neuronen pro Token von A1 und
    # je Head und Seite höchstens 110 % seines Budgets (zurückgehaltener Strom), und auf den
    # Auswertungsdokumenten je Seite höchstens 110 % der aktiven Neuronen von A1."
    assert (chain_state("budget_parity", setitem("chain", "budget", "A2", field, entry, value)) == PASS) is passes


BUDGET_0 = [(0.0, PASS, True), (np.inf, FAIL, False), (np.nan, NA, None)]
BUDGET_0_IDS = ["budget_0_rate_0", "budget_0_rate_positive", "unknown"]


@pytest.mark.parametrize("value, state, holds", BUDGET_0, ids=BUDGET_0_IDS)
def test_budget_parity_with_a_head_whose_budget_is_zero(value, state, holds):
    # "je Head und Seite höchstens 110 % seines Budgets": a head with budget 0 that does not fire has the
    # ratio 0 (0 / 0 = 0, the convention of train and pilot; 0 <= 1.10 x 0) and is at parity; one that fires
    # over a budget of 0 has the ratio +inf and breaks the parity; an unknown ratio leaves the check missing
    # (section 4, "Fehlende Werte").  The same for the parity of A2dense, which decides whether the
    # variant "Startpunkt" counts.
    assert chain_state("budget_parity", setitem("chain", "budget", "A2", "head_ratio_max", (1, 0), value)) == state
    b = endpoints.prepare(make_bundle(mutate=setitem("chain", "budget", "A2dense", "head_ratio_max", (2, 1), value)))
    assert endpoints.parity_ok(b, "A2dense") is holds
    assert endpoints.parity_ok(b, "A2") is True


def test_a_dense_start_that_fires_over_a_budget_of_zero_does_not_count():
    # section 6, "Startpunkt des Budget-Arms": the variant counts only with A2dense at budget parity
    res = analyse(make_bundle(mutate=setitem("chain", "budget", "A2dense", "head_ratio_max", (2, 1), np.inf)))
    entry = res["variants"]["start"]
    assert entry["ran"] is True and entry["note"] == "A2dense does not hold budget parity"
    assert entry["readings_not_counted"] == entry["readings"] and list(entry["readings"]) == ["start"]
    assert res["chain"]["budget_parity"] == PASS


SILENT_SOURCE = ("active_ratio_stream", "active_ratio_eval")
SILENT_SOURCE_IDS = ["source_0_arm_0", "source_0_arm_active", "unknown"]


@pytest.mark.parametrize("field", SILENT_SOURCE)
@pytest.mark.parametrize("value, state, holds", BUDGET_0, ids=SILENT_SOURCE_IDS)
def test_budget_parity_on_a_side_on_which_the_source_has_no_active_neuron(field, value, state, holds):
    # "A2 hat in jedem Seed je Seite höchstens 102 % der aktiven Neuronen pro Token von A1 ... und auf den
    # Auswertungsdokumenten je Seite höchstens 110 % der aktiven Neuronen von A1": on a side on which A1 has no
    # active neuron, a budget arm without one is at parity (0 / 0 = 0), a budget arm with some is not (x / 0 = inf:
    # more than 102 % or 110 % of nothing, collect writes it so), and an unknown ratio leaves the check missing
    # (section 4, "Fehlende Werte").  The same for the parity of A2dense, which decides whether the variant
    # "Startpunkt" counts.
    assert chain_state("budget_parity", setitem("chain", "budget", "A2", field, (1, 0), value)) == state
    b = endpoints.prepare(make_bundle(mutate=setitem("chain", "budget", "A2dense", field, (2, 1), value)))
    assert endpoints.parity_ok(b, "A2dense") is holds
    assert endpoints.parity_ok(b, "A2") is True
    # an unknown ratio is named, a ratio of +inf (x / 0) is a number
    named = [p for p in b[endpoints.PREPARED]["problems"] if "budget" in p]
    assert bool(named) is (holds is None), named


@pytest.mark.parametrize("field", SILENT_SOURCE)
def test_a_dense_start_with_active_neurons_where_the_source_has_none_does_not_count(field):
    # section 6, "Startpunkt des Budget-Arms": "Die Variante zählt nur, wenn A2dense die Budget-Parität hält"; A2dense
    # with active neurons on a side on which A1 has none does not hold it.  The variant ran (its numbers are known)
    # and is not counted, so its caveat stands; the main analysis does not read A2dense
    res = analyse(make_bundle(mutate=setitem("chain", "budget", "A2dense", field, (2, 1), np.inf)))
    entry = res["variants"]["start"]
    assert entry["ran"] is True and entry["note"] == "A2dense does not hold budget parity"
    assert entry["readings_not_counted"] == entry["readings"] and list(entry["readings"]) == ["start"]
    assert res["chain"]["budget_parity"] == PASS and res["verdict"] == JA and res["notes"] == [C_START], brief(res)
    assert not any("budget" in p for p in res["input_problems"]), res["input_problems"]


@pytest.mark.parametrize("check, mutate", [
    ("credit_arithmetic", setitem("chain", "credit_arith", "A1", 4, 5e-3)),
    ("cap_holds", setitem("chain", "cap", "A1", "dense_credit", (4, 1), 0.05)),
    ("budget_parity", setitem("chain", "budget", "A2", "head_ratio_max", (4, 0), 1.3)),
    ("noise_floor", setitem("chain", "noise_arm", "A3", "KA", 4, 0.01 * SCALE["KA"])),
    ("known_answer_linear", _lin_at({"KA": [0.05, 0.05, 0.05, 0.05, 0.2]})),
], ids=["credit_arithmetic", "cap_holds", "budget_parity", "noise_floor", "known_answer_linear"])
def test_in_every_seed_includes_the_fifth_seed(check, mutate):
    assert chain_state(check, n_seeds=5) == PASS
    assert chain_state(check, mutate, n_seeds=5) != PASS


@pytest.mark.parametrize("arm", ["A4r2", "K0", "A1c5"])
def test_cap_check_of_the_chain_is_about_a1_only(arm):
    # "Verfehlt sie ein Pfad-Arm oder eine Kapazitätskontrolle, gilt der Arm als nicht gelaufen.
    # Verfehlt sie A1c5 oder A2c5, ist die Variante „Deckel 5 %“ nicht gelaufen."  Neither is a
    # failure of the chain.
    assert chain_state("cap_holds", setitem("chain", "cap", arm, "dense_credit", (0, 0), 0.05)) == PASS


@pytest.mark.parametrize("arm", ["A2c5", "A2dense"])
def test_parity_check_of_the_chain_is_about_a2_only(arm):
    # "Für A2dense gilt die Regel bei den Varianten."
    assert chain_state("budget_parity", setitem("chain", "budget", arm, "active_ratio_stream", (0, 0), 1.2)) == PASS


@pytest.mark.parametrize("mutate", [
    lambda b: b["arms"].pop("A1c5"),            # a control arm, not A1 or A2
    lambda b: b["arms"].pop("A4r2"),
], ids=["without A1c5", "without A4r2"])
def test_completeness_is_about_a1_and_a2(mutate):
    # "Vollständigkeit: A1 und A2 sind gelaufen."
    assert chain_state("completeness", mutate) == PASS


@pytest.mark.parametrize("arm", ["A1", "A2"])
def test_completeness_fails_without_a1_or_a2(arm):
    assert chain_state("completeness", lambda b: b["arms"].pop(arm)) != PASS


@pytest.mark.parametrize("calibration, passes", [
    ({"passed": True, "outside_factor3": True}, True),      # a caveat, not a failure
    ({"passed": False, "outside_factor3": True}, False),
    ({"passed": False, "outside_factor3": False}, False),
])
def test_calibration_check_of_the_chain(calibration, passes):
    # "Kalibrierung: bestanden nach Abschnitt 10."
    assert (chain_state("calibration", setitem("chain", "calibration", calibration)) == PASS) is passes


# =========================================================================== arms that count as not run
def test_path_arm_that_misses_its_cap_counts_as_not_run():
    # section 6: "Verfehlt sie ein Pfad-Arm oder eine Kapazitätskontrolle, gilt der Arm als nicht gelaufen."
    # Only A4r2 recovers the larger part of the gap.  With A4r2 the bundle is a "Ja" (r* = 2); without it
    # every path arm that ran recovers 10 %, which refutes E3 (section 5, E3 "widerlegt": "Für jeden
    # gelaufenen Pfad-Arm und jedes Maß in M* ist R_m(a) < 0,5 belegt. In jedem Seed gilt R_m < 0,5 für den
    # Arm mit dem größten gelaufenen Rang").
    res = run("only_r2_recovers")
    assert res["verdict"] == JA, brief(res)
    assert res["main"]["r_star"] == 2
    res = run("only_r2_recovers_r2_misses_cap")
    assert_chain_passes(res)
    assert res["conditions"]["recovery"] == FAIL, brief(res)
    assert res["contradictions"] == {}, brief(res)
    assert_nein_rests_on(res, "recovery")


def test_control_that_misses_its_cap_counts_as_not_run():
    # Without K0 rank 0 cannot beat its control ("Ein Rang trägt, wenn sein Pfad-Arm den Großteil
    # zurückholt und seine Kontrolle schlägt"), so rank 1 is the smallest carrying rank.  But rank 0
    # has not run ("Ein nicht austrainierter Pfad-Arm oder Kontroll-Arm zählt für seinen Rang als
    # nicht gelaufen"; a control that misses its cap counts as not run) and can never be cut, so
    # r* is not settled (section 5, Kapazität): "r* ist der kleinste tragende Rang. Er steht nur
    # fest, wenn jeder kleinere Rang gelaufen und auswertbar ist oder nach Abschnitt 12 gekürzt
    # wurde. Sonst ist r* unbekannt, und der Teil „Pfad“ der Bedingung Unterraum ist unklar."
    # Kapazität stays met: "Mindestens ein Rang trägt."
    res = run("control_k0_misses_cap")
    assert_chain_passes(res)
    assert res["main"]["r_star"] is None and res["main"]["r_star_unknown"] is True, brief(res)
    assert res["main"]["carrying_ranks"] == [1, 2, 4, 8], brief(res)
    assert res["conditions"]["beats_capacity"] == PASS, brief(res)
    assert res["conditions"]["same_subspace"] == UNCLEAR, brief(res)
    assert res["verdict"] == UNDECIDED, brief(res)
    assert any("r*" in c for c in res["caveats_not_checked"]), res["caveats_not_checked"]


# =========================================================================== variants
@pytest.mark.parametrize("variant", VARIANTS)
def test_variant_that_did_not_run_means_not_decidable(variant):
    # section 7, step 2: "Ist eine Variante aus Abschnitt 6 nicht gelaufen: nicht entscheidbar."
    res = run(f"not_run/{variant}")
    assert res["variants"][variant]["ran"] is False, brief(res)
    assert [v for v in VARIANTS if not res["variants"][v]["ran"]] == [variant], brief(res)
    # the windows are readings of A1 and A2 themselves: without them A1 and A2 have not run as
    # planned (section 4, "Fehlende Werte": "für jeden Seed des Arms, für beide Maße und jede
    # benutzte Lesart"), so "Vollständigkeit: A1 und A2 sind gelaufen" fails as well
    assert_chain_passes(res, except_for=("completeness",) if variant == "windows" else ())
    assert_all_met(res)
    assert res["verdict"] == UNDECIDED, brief(res)


@pytest.mark.parametrize("variant", list(PARTIAL_VARIANT))
def test_variant_with_a_missing_reading_did_not_run(variant):
    # section 6: "Fenster" repeats E2 "zusätzlich" without the positions 0 to 31, "dichte Menge nach
    # Fenster" has three definitions, "dichte Menge nach Schwelle" two ("je Lesart einmal").  A variant of
    # which one reading is missing has not run as registered.
    res = run(f"partly_run/{variant}")
    assert res["variants"][variant]["ran"] is False, brief(res)
    # as above: the late window is a reading of A1 and A2 ("jede benutzte Lesart")
    assert_chain_passes(res, except_for=("completeness",) if variant == "windows" else ())
    assert res["verdict"] == UNDECIDED, brief(res)


@pytest.mark.parametrize("what", list(CAP5_VIOLATIONS))
def test_cap5_pair_missing_its_own_cap_or_parity_means_the_variant_did_not_run(what):
    # section 6: "„Deckel hält“ und „Budget-Parität“ gelten sinngemäß für jeden weiteren Arm mit Pro-Neuron-Deckel
    # und jeden weiteren Budget-Arm (A2c5 gegen A1c5). ... Verfehlt sie A1c5 oder A2c5, ist die Variante
    # „Deckel 5 %“ nicht gelaufen."
    res = run(f"cap5_violation/{what}")
    assert res["variants"]["cap5"]["ran"] is False, brief(res)
    assert_chain_passes(res)               # the chain rows are about A1 and A2
    assert_all_met(res)
    assert res["verdict"] == UNDECIDED, brief(res)


@pytest.mark.parametrize("name, variant, label_part, condition", [
    ("ja_vs_cap5_gap", "cap5", "cap5", "gap"),
    ("ja_vs_late_gap", "windows", "late", "gap"),
    ("ja_vs_shifted_recovery", "windows", "shifted", "recovery"),
    ("ja_vs_stream_no_dense", "dense_by_window", "stream", "dauerfeuer"),
    ("ja_vs_stream_not_replaceable", "dense_by_window", "stream", "few_components"),
    ("ja_vs_start_gap", "start", "start", "gap"),
    ("ja_vs_start_no_dense", "start", "start", "dauerfeuer"),
])
def test_contradicting_variant_turns_ja_into_not_decidable(name, variant, label_part, condition):
    # section 6: "Eine Variante widerspricht einer Bedingung, wenn die Bedingung dort den entgegengesetzten
    # Zustand hat (erfüllt gegen widerlegt)."  Section 7, step 4: "Ja, solange keine Variante einer Bedingung
    # widerspricht. Sonst nicht entscheidbar."
    res = run(name)
    assert_chain_passes(res)
    assert_all_variants_ran(res)
    assert_all_met(res)                    # the main analysis is the clear "Ja"
    states = reading_states(res, variant, label_part)
    assert states and all(st[condition] == FAIL for st in states), brief(res)
    assert condition in res["contradictions"], brief(res)
    assert res["verdict"] == UNDECIDED, brief(res)


def test_threshold_variant_cannot_take_a_ja_away():
    # section 6: "„Dicht ab 10 %“ und „dicht ab 50 %“ können ein Nein entkräften, aber kein Ja: Für ein Ja gilt
    # die Definition der Quelle."
    res = run("ja_vs_thr10_not_replaceable")
    states = reading_states(res, "dense_by_threshold", "10")
    assert states and states[0]["few_components"] == FAIL, brief(res)      # the variant does have the opposite state
    assert_all_met(res)
    assert res["verdict"] == JA, brief(res)
    assert res["notes"] == []


def test_no_dense_neuron_from_50_percent_cannot_take_a_ja_away_either():
    # "dicht ab 50 %": no neuron in any seed, so E1 is refuted in that reading (E1, row "widerlegt");
    # the verdict stays "Ja" and only the caveat of section 7 appears
    res = run("caveat/none_from_50")
    states = reading_states(res, "dense_by_threshold", "50")
    assert states and states[0]["dauerfeuer"] == FAIL, brief(res)
    assert res["verdict"] == JA, brief(res)
    assert res["notes"] == [C_MOSTLY_20_50]


def test_nein_becomes_not_decidable_when_its_only_refutation_is_contradicted():
    # section 7, step 3: "Widersprechen Varianten jeder widerlegten Bedingung: nicht entscheidbar."
    res = run("nein_vs_cap5")
    assert res["conditions"]["gap"] == FAIL, brief(res)
    assert reading_states(res, "cap5", "cap5")[0]["gap"] == PASS, brief(res)
    assert set(res["contradictions"]) == {"gap"}, brief(res)
    assert res["verdict"] == UNDECIDED, brief(res)


def test_nein_stands_while_one_refuted_condition_is_not_contradicted():
    # section 7, step 3: "Nein, solange mindestens einer widerlegten Bedingung keine Variante widerspricht."
    res = run("nein_two_refuted_one_contradicted")
    assert refuted(res) == {"gap", "few_components"}, brief(res)
    assert set(res["contradictions"]) == {"gap"}, brief(res)
    assert_nein_rests_on(res, "few_components")


def test_nein_falls_when_every_refuted_condition_is_contradicted():
    res = run("nein_two_refuted_both_contradicted")
    assert refuted(res) == {"gap", "few_components"}, brief(res)
    assert set(res["contradictions"]) == {"gap", "few_components"}, brief(res)
    assert res["verdict"] == UNDECIDED, brief(res)


def test_refuted_few_components_is_a_nein():
    # section 5, E4 "widerlegt (nicht ersetzbar)": M_D is not empty and rho_m(8) > 0.10 is established for
    # every measure in M_D (planted: 0.5 in every definition of the dense set and for every budget arm)
    res = run("nein_few_components")
    assert res["conditions"] == {**{c: PASS for c in CONDITIONS}, "few_components": FAIL}, brief(res)
    assert res["contradictions"] == {}
    assert_nein_rests_on(res, "few_components")


def test_threshold_variant_can_weaken_a_nein():
    # section 6: "„Dicht ab 10 %“ und „dicht ab 50 %“ können ein Nein entkräften".  The same bundle as above,
    # except that the neurons firing on at least 50 % of the tokens are replaceable.
    res = run("nein_few_components_vs_thr50")
    assert res["conditions"]["few_components"] == FAIL, brief(res)
    assert reading_states(res, "dense_by_threshold", "50")[0]["few_components"] == PASS, brief(res)
    assert set(res["contradictions"]) == {"few_components"}, brief(res)
    assert res["verdict"] == UNDECIDED, brief(res)


def test_windows_variant_can_contradict_a_nein():
    # Every path arm recovers 10 % of the gap in the primary window (E3 refuted, section 5); in the shifted
    # windows every path arm recovers 80 %, so E3 is met there: the only refutation is contradicted,
    # "nicht entscheidbar" (section 7, step 3)
    res = run("nein_recovery_vs_shifted")
    assert refuted(res) == {"recovery"}, brief(res)
    assert reading_states(res, "windows", "shifted")[0]["recovery"] == PASS, brief(res)
    assert set(res["contradictions"]) == {"recovery"}, brief(res)
    assert res["verdict"] == UNDECIDED, brief(res)


def test_start_variant_can_contradict_a_nein():
    # section 6: "A2dense ... kann deshalb widersprechen"
    res = run("nein_vs_start")
    assert res["conditions"]["gap"] == FAIL, brief(res)
    assert reading_states(res, "start", "start")[0]["gap"] == PASS, brief(res)
    assert res["verdict"] == UNDECIDED, brief(res)


def test_a2dense_without_budget_parity_runs_contradicts_nothing_and_leaves_a_caveat():
    # section 6: "Hält A2dense die Budget-Parität nicht ein, gilt die Variante als gelaufen, ohne zu
    # widersprechen, und neben dem Urteil steht ein Vorbehalt."  Without the violation the same
    # bundle is not decidable (scenario "ja_vs_start_gap").
    res = run("ja_vs_start_gap_no_parity")
    assert res["variants"]["start"]["ran"] is True, brief(res)
    assert res["contradictions"] == {}, brief(res)
    assert_chain_passes(res)               # "Für A2dense gilt die Regel bei den Varianten."
    assert res["verdict"] == JA, brief(res)
    assert res["notes"] == [C_START]


def test_start_variant_without_parity_still_reports_its_states():
    # section 7: "Zu jedem Urteil nennt der Befund die Zustände aller Bedingungen in der Hauptanalyse und in jeder
    # Variante".  The start variant ran (section 6: "gilt die Variante als gelaufen, ohne zu widersprechen");
    # A2dense shows no gap (objective as A2's), so its gap is "widerlegt" there, which contradicts nothing.
    res = run("ja_vs_start_gap_no_parity")
    states = reading_states(res, "start", "start")
    assert states and set(states[0]) == REPEATED["start"], brief(res)
    assert states[0]["gap"] == FAIL, brief(res)
    # the report names it as a reading that the rule does not count
    assert res["variants"]["start"]["readings_not_counted"] == {"start": states[0]}, brief(res)
    assert res["variants"]["start"]["note"]
    assert res["contradictions"] == {} and res["verdict"] == JA, brief(res)
    assert run("ja_vs_start_gap")["variants"]["start"]["readings_not_counted"] == {}


def test_a_yes_needs_e1_e2_e4_met_with_cap_5_percent_end_to_end():
    # section 7, rule 4: "Sind alle sechs erfüllt und sind E1, E2 und E4 auch in der Variante Deckel 5 %
    # erfüllt: Ja ..."; section 6: "Für ein Ja genügt bei der Variante Deckel 5 % nicht, dass sie nicht
    # widerspricht".  The clear "Ja" has the three met at 5 %; with E2 unclear there it is no "Ja".
    assert reading_states(run("ja"), "cap5", "cap5") == [{c: PASS for c in REPEATED["cap5"]}]
    res = run("ja_cap5_gap_unclear")
    assert_all_met(res)
    assert_chain_passes(res)
    cap5 = reading_states(res, "cap5", "cap5")
    assert cap5[0]["gap"] in UNKLAR and cap5[0]["dauerfeuer"] == PASS and cap5[0]["few_components"] == PASS, brief(res)
    assert res["contradictions"] == {}, brief(res)
    assert res["verdict"] == UNDECIDED, brief(res)
    label = "unklar" if cap5[0]["gap"] == UNCLEAR else "nicht auswertbar"
    assert res["reasons"] == [f"Deckel 5 %: der Deckel kostet Treue (Lücke zwischen A1 und A2) nicht erfüllt [{label}]"]


@pytest.mark.parametrize("name", ["ja_vs_start_gap_objective_higher", "ja_vs_start_no_dense_objective_higher"])
def test_refutation_by_a2dense_does_not_count_when_its_objective_is_above_a2(name):
    # section 6: "Ein „widerlegt“ von A2dense zählt nur, wenn sein Trainingsziel nicht höher ist als das von A2
    # mit erfülltem Seed-Kriterium."  Planted: objective 0.9 against 0.6 in every seed; the refuted
    # condition is the gap in one bundle and E1 (no dense neuron in A2dense) in the other.
    res = run(name)
    assert res["contradictions"] == {}, brief(res)
    assert res["variants"]["start"]["ran"] is True
    assert res["verdict"] == JA, brief(res)
    assert res["notes"] == []


def test_refutation_by_a2dense_counts_when_its_higher_objective_misses_the_seed_criterion():
    # objective of A2dense 0.9 / 0.909 / 0.51 against 0.6 / 0.606 / 0.612: higher on average, lower in
    # seed 2, so not "höher ... mit erfülltem Seed-Kriterium" (section 4, criterion (1)); the refutation
    # of the gap by A2dense counts and contradicts the main analysis
    res = run("ja_vs_start_gap_objective_higher_not_by_criterion")
    assert_all_met(res)
    assert reading_states(res, "start", "start")[0]["gap"] == FAIL, brief(res)
    assert "gap" in res["contradictions"], brief(res)
    assert res["verdict"] == UNDECIDED, brief(res)


def test_a2_is_not_trained_out_when_a2dense_with_parity_reaches_a_lower_objective():
    # section 4: "Dasselbe gilt für A2, wenn A2dense die Budget-Parität einhält und ein auf diese Weise kleineres
    # Trainingsziel erreicht. Ein nicht austrainierter Arm widerlegt nichts".  The gap of the clear
    # "Nein" is then not refuted, and nothing else is.
    res = run("nein_dense_start_better")
    assert res["conditions"]["gap"] in UNKLAR, brief(res)
    assert FAIL not in res["conditions"].values(), brief(res)
    assert res["verdict"] == UNDECIDED, brief(res)


def test_a2dense_without_parity_cannot_prevent_a_nein():
    # section 6: "A2dense steht nicht im Auftrag. Es kann deshalb widersprechen, aber kein Urteil verhindern".
    # The same bundle, but A2dense misses budget parity: A2 stays trained out (section 4 asks for
    # parity), the variant contradicts nothing, the "Nein" stands with the caveat.
    res = run("nein_dense_start_better_no_parity")
    assert res["conditions"]["gap"] == FAIL, brief(res)
    assert res["contradictions"] == {}, brief(res)
    assert res["variants"]["start"]["ran"] is True
    assert_nein_rests_on(res, "gap")
    assert res["notes"] == [C_START]


def test_a2_that_is_not_trained_out_refutes_nothing_in_the_main_analysis():
    # section 4: "Ein nicht austrainierter Arm widerlegt nichts".  A2 without a dense neuron in any seed would
    # refute E1 (section 5, E1 "widerlegt": "A2 hat in keinem Seed ein dichtes Neuron"); not trained out, it
    # refutes nothing, so nothing is refuted and E1 is not met: step 5, "nicht entscheidbar".
    res = run("a2_not_trained_out/main_no_dense")
    assert res["main"]["budget_arm_trained_out"] is False, brief(res)
    assert res["conditions"]["dauerfeuer"] in UNKLAR, brief(res)
    assert FAIL not in res["conditions"].values(), brief(res)
    assert res["verdict"] == UNDECIDED, brief(res)


@pytest.mark.parametrize("name, variant, label_part, condition", [
    pytest.param("a2_not_trained_out/stream_not_replaceable", "dense_by_window", "stream", "few_components"),
    pytest.param("a2_not_trained_out/thr10_no_dense", "dense_by_threshold", "10", "dauerfeuer"),
    pytest.param("a2_not_trained_out/late_gap", "windows", "late", "gap"),
])
def test_a2_that_is_not_trained_out_refutes_nothing_in_the_variants_either(name, variant, label_part, condition):
    # section 4: "Dasselbe gilt für A2, wenn A2dense die Budget-Parität einhält und ein auf diese Weise kleineres
    # Trainingsziel erreicht. Ein nicht austrainierter Arm widerlegt nichts".  The arm is not trained out,
    # whichever window or definition of "dense" a variant reads from it.  Planted: A2dense at objective 0.5
    # against 0.6 for A2 in every seed (parity held); A2 itself would refute the condition in that reading.
    res = run(name)
    assert res["main"]["budget_arm_trained_out"] is False, brief(res)
    states = reading_states(res, variant, label_part)
    assert states and all(st[condition] in UNKLAR for st in states), brief(res)


@pytest.mark.parametrize("name", [
    "a2_not_trained_out/stream_not_replaceable",
    "a2_not_trained_out/late_gap",
])
def test_variant_reading_of_an_arm_that_is_not_trained_out_does_not_take_a_ja_away(name):
    # The main analysis is the clear "Ja" (an arm that is not trained out can still meet conditions); the
    # variant has no "widerlegt" that counts, so nothing contradicts and the verdict is "Ja".
    res = run(name)
    assert_all_met(res)
    assert_chain_passes(res)
    assert res["contradictions"] == {}, brief(res)
    assert res["verdict"] == JA, brief(res)
    assert res["notes"] == []


def test_cap5_pair_with_one_seed_is_judged_without_the_seed_criterion():
    # section 6: "Läuft ein Kontroll-Arm nach einer Kürzung mit einem Seed, wird sein Zustand ohne Seed-Kriterium
    # aus diesem Seed bestimmt, und das Urteil trägt den Vermerk „Kontrolle mit einem Seed“."
    res = run("cap5_one_seed")
    assert res["variants"]["cap5"]["ran"] is True, brief(res)
    # E2 "erfüllt" asks for the seed criterion, which one seed cannot meet; without it the planted
    # gap of 40 % is established in the family of 12
    assert reading_states(res, "cap5", "cap5") == [{"dauerfeuer": PASS, "gap": PASS, "few_components": PASS}], brief(res)
    assert res["verdict"] == JA, brief(res)
    assert res["notes"] == [C_ONE_SEED]
    assert res["family_sizes"]["cap5"] == 12


def test_cap5_pair_with_one_seed_can_still_contradict():
    res = run("cap5_one_seed_gap_refuted")
    assert reading_states(res, "cap5", "cap5")[0]["gap"] == FAIL, brief(res)
    assert res["verdict"] == UNDECIDED, brief(res)
    assert res["notes"] == [C_ONE_SEED]

    res = run("nein_cap5_one_seed_gap_met")
    assert reading_states(res, "cap5", "cap5")[0]["gap"] == PASS, brief(res)
    assert res["conditions"]["gap"] == FAIL
    assert res["verdict"] == UNDECIDED, brief(res)
    assert res["notes"] == [C_ONE_SEED]


def test_e4_in_the_variants_has_no_specificity():
    # section 6: "In den Varianten entfällt bei E4 die Spezifität (Nachbarn gibt es nur für die Hauptanalyse)."
    # Every neighbour draw keeps less residual damage than the dense blocks: in the main analysis E4 is not
    # met (section 5, E4 "erfüllt": "... und die Ersetzbarkeit ist spezifisch") and not refuted; in every
    # variant E4 is met.  Nothing is refuted, not everything met: step 5.
    res = run("not_specific")
    assert res["conditions"]["few_components"] in UNKLAR, brief(res)
    assert {c: s for c, s in res["conditions"].items() if c != "few_components"} == \
        {c: PASS for c in CONDITIONS if c != "few_components"}, brief(res)
    for variant in ("cap5", "dense_by_window", "dense_by_threshold", "start"):
        for st in res["variants"][variant]["readings"].values():
            assert st["few_components"] == PASS, (variant, brief(res))
    assert res["contradictions"] == {}
    assert res["verdict"] == UNDECIDED, brief(res)


@pytest.mark.parametrize("name", ["ja", "ja5", "not_specific"])
def test_the_per_head_form_of_add_head_keys_is_the_layer_form_where_the_dense_damage_passes_the_noise_floor(name):
    # add_head_keys writes the per-head form so that the analysis is the layer form's: two equal query heads, both
    # covered in every draw, so that a sum over the covered heads divided by Hq = 2 is the layer value bitwise.  A
    # draw also needs the dense blocks' removal to raise the attention KL in its heads by more than 0,1 % of KA(A2)
    # (section 6, "Nachbarn": "Auch das Entfernen der dichten Blöcke muss die Attention-KL in diesen Heads um mehr
    # als 0,1 % von KA(A2) erhöhen, gemessen wie bei der Ziehung"); in this form that is the block's layer damage
    # S_KA(nichts) of the seed, far above the floor in these scenarios.  So the draws count and compare as in the
    # layer form: a draw counts iff its layer removal damage is above the floor and its residual is finite, and it
    # is at most as large iff its residual ratio is at most the block's S_KA(c) / S_KA(nichts) of its seed.
    b = endpoints.prepare(bundle_of(name))
    few = run(name)["main"]["few_components"]
    nb, c_seed = few["neighbors"], few["c_per_seed"]
    floor = 1e-3 * b["arms"]["A2"]["kl"]["primary"]["KA"].mean()
    ka = b["blocks"]["A2"]["primary"]["kl_stage"]["KA"]
    layer = (ka[:, 1:len(STAGES)] - ka[:, :1]).mean(axis=2)                  # [S, 6]: S_KA at none .. r8
    assert (layer[:, 0] > 100 * floor).all()                                 # the dense side far above the floor
    np.testing.assert_array_equal(b["neighbors"]["ka_dense_head"][:, 0, 0], b["neighbors"]["ka_dense_head"][:, 0, 1])
    np.testing.assert_allclose(b["neighbors"]["ka_dense_head"][:, :, 0], layer, rtol=1e-12)
    assert len(nb["per_seed"]) == len(b["seeds"]) and None not in c_seed
    n_counting = 0
    for p in nb["per_seed"]:
        s = p["seed_index"]
        k = STAGES.index({0: "mean", 1: "r1", 2: "r2", 4: "r4", 8: "r8"}[c_seed[s]]) - 1
        removal, residual = b["neighbors"]["ka_damage"][s, :, 0], b["neighbors"]["ka_damage"][s, :, k]
        counts = np.isfinite(removal) & np.isfinite(residual) & (removal > floor)
        at_most = counts & (residual / removal <= layer[s, k] / layer[s, 0])
        assert p["counting"] == counts.sum() == N_DRAWS and p["at_most_block"] == at_most.sum()
        assert p["rho_dense_mean"] == pytest.approx(layer[s, k] / layer[s, 0], rel=1e-12)
        n_counting += int(counts.sum())
    assert nb["n_counting"] == n_counting and nb["testable"] is True
    assert nb["specific"] is (name != "not_specific")


# =========================================================================== the five steps in order
@pytest.mark.parametrize("name, step, verdict", [
    # 1. "Besteht eine Prüfung der Messkette nicht, oder fehlt sie: nicht entscheidbar." -- before a "Nein"
    #    and before a "Ja"
    ("chain_fail/data/nein", 1, UNDECIDED),
    ("chain_fail/data/ja", 1, UNDECIDED),
    # 2. "Ist eine Variante aus Abschnitt 6 nicht gelaufen: nicht entscheidbar." -- before "Nein" and "Ja"
    ("nein_cap5_not_run", 2, UNDECIDED),
    ("not_run/cap5", 2, UNDECIDED),
    # 3. "Ist eine Bedingung widerlegt: Nein, solange mindestens einer widerlegten Bedingung keine Variante
    #    widerspricht. Widersprechen Varianten jeder widerlegten Bedingung: nicht entscheidbar."
    ("nein", 3, NEIN),
    ("nein_vs_cap5", 3, UNDECIDED),
    # 4. "Sind alle sechs erfüllt: Ja, solange keine Variante einer Bedingung widerspricht. Sonst nicht
    #    entscheidbar."
    ("ja", 4, JA),
    ("ja_vs_cap5_gap", 4, UNDECIDED),
    # 5. "In jedem anderen Fall: nicht entscheidbar."
    ("recovery_unclear", 5, UNDECIDED),
])
def test_one_bundle_per_branch_of_the_rule(name, step, verdict):
    res = run(name)
    chain_ok = all(v == PASS for v in res["chain"].values())
    ran = all(res["variants"][v]["ran"] for v in VARIANTS)
    states = set(res["conditions"].values())
    # the bundle reaches exactly the step it is meant for
    assert (step == 1) is (not chain_ok), brief(res)
    assert (step <= 2) is (not (chain_ok and ran)), brief(res)
    if step >= 3:
        assert (FAIL in states) is (step == 3), brief(res)
        assert (states == {PASS}) is (step == 4), brief(res)
    if step in (1, 2):
        # what the conditions alone would give: a clear "Nein" or a clear "Ja"
        assert (FAIL in states) or states == {PASS}, brief(res)
    assert res["verdict"] == verdict, brief(res)


def test_step_1_comes_before_everything_else():
    # chain broken, a variant missing and a condition refuted at once
    res = analyse(make_nein(mutate=mutations(BREAK_CHECK["data"], _drop_cap5)))
    assert res["conditions"]["gap"] == FAIL and res["chain"]["data"] != PASS and not res["variants"]["cap5"]["ran"]
    assert res["verdict"] == UNDECIDED, brief(res)


def test_step_5_nothing_refuted_and_not_everything_met():
    # section 7, step 5: "In jedem anderen Fall: nicht entscheidbar."  Section 4: "Jede Aussage, die eine
    # Bedingung erfüllt oder widerlegt, muss zusätzlich in jedem Seed als Punktschätzung gelten."
    res = run("recovery_unclear")
    assert_chain_passes(res)
    assert_all_variants_ran(res)
    for cond in ("dauerfeuer", "gap", "few_components"):
        assert res["conditions"][cond] == PASS, brief(res)
    # no path arm recovers the larger part in seed 0, so no rank carries and r* does not exist
    for cond in ("recovery", "beats_capacity", "same_subspace"):
        assert res["conditions"][cond] in UNKLAR, brief(res)
    assert res["contradictions"] == {}
    assert res["verdict"] == UNDECIDED, brief(res)


# =========================================================================== caveats
@pytest.mark.parametrize("name, caveat", [
    ("caveat/calibration", C_CALIBRATION),
    ("caveat/block_vs_path", C_OTHER_WAY),
    ("caveat/mostly_20_50", C_MOSTLY_20_50),
    ("caveat/none_from_50", C_MOSTLY_20_50),
    ("caveat/unreadable", C_UNREADABLE),
    ("caveat/replacement_costs", C_REPLACEMENT_COSTS),
    ("caveat/not_only_dauerfeuer", C_NOT_ONLY_DAUERFEUER),
    ("caveat/start", C_START),
    ("caveat/path_beats_a2", C_PATH_BEATS_A2),
    ("caveat/eval_budget", C_EVAL_BUDGET),
    ("caveat/gap_shrinks", C_GAP_SHRINKS),
    ("cap5_one_seed", C_ONE_SEED),
])
def test_each_trigger_puts_exactly_its_caveat_next_to_the_verdict(name, caveat):
    # section 7: "Vorab festgelegte Vorbehalte. Sie ändern das Urteil nicht und stehen daneben, wenn ihr
    # Auslöser eintritt"
    res = run(name)
    assert res["notes"] == [caveat], brief(res)
    assert res["verdict"] == JA, brief(res)
    assert_chain_passes(res)


@pytest.mark.parametrize("name", [
    "caveat/sides_together",                      # row 3: "beide Seiten zusammen"
    "caveat/unreadable_other_rank",               # row 4: "Der Arm mit Rang r*", r* = 0 here
    "caveat/other_rank_beats_a2",                 # row 8: "R_m > 1 für den Arm mit Rang r*"
    "caveat/block_vs_path_other_rank",            # row 2: "F zwischen Block und Pfad", the path of rank r*
    "caveat/replacement_costs_outside_mstar",     # row 5: "S_m(8) ≥ L_m für ein Maß in M*"
    "caveat/not_only_dauerfeuer_outside_mstar",   # row 6: "S_m(nichts) < L_m für ein Maß in M*"
    "caveat/eval_budget_other_arms",              # row 9: "hat A2 ... mehr als 105 %"
])
def test_near_misses_trigger_no_caveat(name):
    res = run(name)
    assert res["main"]["r_star"] == 0, brief(res)
    assert res["notes"] == [], brief(res)
    assert res["verdict"] == JA, brief(res)


def test_near_misses_outside_mstar_are_what_they_claim():
    # KN is not in M* (l_KN = 0.05 < 0.10), KA is; by hand from the bundles
    for name, row in (("caveat/replacement_costs_outside_mstar", 5), ("caveat/not_only_dauerfeuer_outside_mstar", 6)):
        res, b = run(name), bundle_of(name)
        assert sorted(res["main"]["gap"]["M_star"]) == ["KA"], brief(res)
        stage = b["blocks"]["A2"]["primary"]["kl_stage"]
        gap = {m: seed_means(b, "A1", m).mean() - seed_means(b, "A2", m).mean() for m in MEASURES}
        assert gap["KN"] / seed_means(b, "A1", "KN").mean() == pytest.approx(0.05, abs=0.002)
        s8 = {m: (stage[m][:, STAGES.index("r8")] - stage[m][:, 0]).mean() for m in MEASURES}
        s_none = {m: (stage[m][:, 1] - stage[m][:, 0]).mean() for m in MEASURES}
        if row == 5:
            assert s8["KN"] >= gap["KN"] and s8["KA"] < gap["KA"] and s_none["KN"] >= gap["KN"]
        else:
            assert s_none["KN"] < gap["KN"] and s_none["KA"] >= gap["KA"]


def test_unreadable_caveat_rests_on_an_established_increase():
    # section 5, E5: "schlechter lesbar, wenn für eine der beiden Größen ein Anstieg über 10 % belegt ist";
    # planted: cancellation of A3 +50 %, n80 of A3 -20 %
    res = run("caveat/unreadable")
    assert by_key(res["readability"], 0) == "schlechter lesbar"
    assert all(by_key(res["readability"], r) == "nicht schlechter lesbar" for r in (1, 2, 4, 8))
    assert all(by_key(run("ja")["readability"], r) == "nicht schlechter lesbar" for r in RANKS)


def test_caveats_stand_next_to_a_nein_as_well():
    res = run("caveat/several_next_to_nein")
    assert res["verdict"] == NEIN, brief(res)
    assert sorted(res["notes"]) == sorted([C_CALIBRATION, C_EVAL_BUDGET, C_GAP_SHRINKS])


def test_caveat_triggers_are_what_the_table_says():
    # the planted numbers behind the rows 2, 5, 6 and 8, computed by hand from the bundles
    b = bundle_of("caveat/replacement_costs")
    stage = b["blocks"]["A2"]["primary"]["kl_stage"]
    gap = {m: seed_means(b, "A1", m).mean() - seed_means(b, "A2", m).mean() for m in MEASURES}
    s8 = {m: (stage[m][:, STAGES.index("r8")] - stage[m][:, 0]).mean() for m in MEASURES}
    s_none = {m: (stage[m][:, 1] - stage[m][:, 0]).mean() for m in MEASURES}
    assert s8["KN"] >= gap["KN"] and s8["KA"] < gap["KA"]              # "S_m(8) ≥ L_m für ein Maß in M*"
    assert all(s_none[m] >= gap[m] for m in MEASURES)                   # row 6 is not triggered

    b = bundle_of("caveat/not_only_dauerfeuer")
    stage = b["blocks"]["A2"]["primary"]["kl_stage"]
    s_none = {m: (stage[m][:, 1] - stage[m][:, 0]).mean() for m in MEASURES}
    assert s_none["KA"] < gap["KA"] and s_none["KN"] >= gap["KN"]       # "S_m(nichts) < L_m für ein Maß in M*"

    b = bundle_of("caveat/path_beats_a2")
    for m in MEASURES:                                                  # "R_m > 1 für den Arm mit Rang r*"
        assert seed_means(b, "A3", m).mean() < seed_means(b, "A2", m).mean()

    b = bundle_of("caveat/block_vs_path")                               # "liegt in einem Seed unter 0,5"
    f_seed = {s: f_by_hand(b["subspace"]["block_vs_path"][0][s]) for s in b["seeds"]}
    assert f_seed[1] < 0.31 and min(f_seed[0], f_seed[2]) > 0.85


# =========================================================================== Lesarten nach Wortlaut
def test_literal_readings_report_the_numbers_of_the_bundle():
    # section 8: "die vier Nein-Fälle des Auftrags in ihrer einfachsten Lesart: ob A2 in jedem Seed ohne dichtes
    # Neuron ist; ob |L_m| höchstens so groß ist wie die gepoolte Standardabweichung über die Seeds; ob D_m(r)
    # für jeden Rang höchstens so groß ist wie diese Standardabweichung; und F je Seed-Paar."
    res, b = run("ja"), bundle_of("ja")
    lit = res["literal_readings"]
    assert lit["no_dense_neuron_in_any_seed"] is False
    for m in MEASURES:
        a1, a2 = seed_means(b, "A1", m), seed_means(b, "A2", m)
        gap, sd = a1.mean() - a2.mean(), pooled_sd(a1, a2)
        assert gap == pytest.approx(0.4 * SCALE[m] * 1.01, rel=0.01)        # the planted gap
        assert lit["gap"][m]["gap"] == pytest.approx(gap, rel=1e-9)
        assert lit["gap"][m]["sd_within"] == pytest.approx(sd, rel=1e-9)
        assert lit["gap"][m]["within_seed_noise"] is False and abs(gap) > 10 * sd
        for r in RANKS:
            ctrl, path = seed_means(b, CTRL[r], m), seed_means(b, PATH[r], m)
            lead, sd_r = ctrl.mean() - path.mean(), pooled_sd(ctrl, path)
            row = by_key(lit["capacity"][m], r)
            assert row["lead"] == pytest.approx(lead, rel=1e-9)
            # "diese Standardabweichung": the pooled one of the two series compared (control and path arm)
            assert row["sd_within"] == pytest.approx(sd_r, rel=1e-9)
            # (both readings of "diese" agree here: the lead is far above either standard deviation)
            assert row["not_above_seed_noise"] is False and lead > 10 * max(sd_r, sd)
    for pair in ("0-1", "0-2", "1-2"):
        assert lit["F_block"][pair] == pytest.approx(f_by_hand(b["subspace"]["block"][pair]), rel=1e-9)
        assert lit["F_path"][pair] == pytest.approx(f_by_hand(b["subspace"]["path"][0][pair]), rel=1e-9)   # r* = 0
        assert 0.9 < lit["F_block"][pair] < 0.95


def test_literal_readings_when_all_four_say_nein():
    res, b = run("literal_nein"), bundle_of("literal_nein")
    lit = res["literal_readings"]
    # no dense neuron in any seed
    assert lit["no_dense_neuron_in_any_seed"] is True
    for m in MEASURES:
        # the gap is small against the spread over the seeds (levels 1.0 / 1.3 / 0.7)
        a1, a2 = seed_means(b, "A1", m), seed_means(b, "A2", m)
        gap, sd = a1.mean() - a2.mean(), pooled_sd(a1, a2)
        assert abs(gap) < 0.2 * sd
        assert lit["gap"][m]["gap"] == pytest.approx(gap, rel=1e-9)
        assert lit["gap"][m]["sd_within"] == pytest.approx(sd, rel=1e-9)
        assert lit["gap"][m]["within_seed_noise"] is True
        for r in RANKS:
            ctrl, path = seed_means(b, CTRL[r], m), seed_means(b, PATH[r], m)
            lead, sd_r = ctrl.mean() - path.mean(), pooled_sd(ctrl, path)
            row = by_key(lit["capacity"][m], r)
            assert row["lead"] == pytest.approx(lead, rel=1e-9)
            # ranks 0 to 4: a small lead against a large spread.  Rank 8: the path arm is far WORSE
            # than its control (lead -0.54 against a spread of 0.01); the text compares D_m(r)
            # itself, not its absolute value, so this is "höchstens so groß" as well
            assert (lead < 0.2 * min(sd_r, sd)) if r != 8 else (lead < -10 * sd_r)
            assert row["not_above_seed_noise"] is True
    for pair in ("0-1", "0-2", "1-2"):
        assert lit["F_block"][pair] == pytest.approx(f_by_hand(b["subspace"]["block"][pair]), rel=1e-9)
        assert lit["F_block"][pair] < 0.11
    # "ohne eigenes Urteil": E1 is refuted here ("A2 hat in keinem Seed ein dichtes Neuron")
    assert res["conditions"]["dauerfeuer"] == FAIL, brief(res)


def test_literal_readings_take_every_seed_and_the_absolute_gap():
    # "ob A2 in jedem Seed ohne dichtes Neuron ist": dense neurons in seed 2 only, so not in every seed
    # without; "ob |L_m| höchstens so groß ist ...": A2 is far less faithful than A1 (L_m = -0.4 KL(A1)),
    # |L_m| is far above the spread although L_m itself is below it
    res, b = run("literal_mixed"), bundle_of("literal_mixed")
    lit = res["literal_readings"]
    assert lit["no_dense_neuron_in_any_seed"] is False
    for m in MEASURES:
        a1, a2 = seed_means(b, "A1", m), seed_means(b, "A2", m)
        gap, sd = a1.mean() - a2.mean(), pooled_sd(a1, a2)
        assert gap < -10 * sd
        assert lit["gap"][m]["gap"] == pytest.approx(gap, rel=1e-9)
        assert lit["gap"][m]["within_seed_noise"] is False


# =========================================================================== Holm families
def test_family_sizes_are_the_planned_ones():
    # section 4: "Die Hauptfamilie sind die 52 Tests aus Abschnitt 5; sie schrumpft nicht, wenn Arme gekürzt
    # werden. Jede Kontrolle aus Abschnitt 6 bildet mit allen ihren Tests eine eigene Familie."  Section 6:
    # "Deckel 5 %: 12 Tests; Fenster: 38; dichte Menge nach Fenster: 24; dichte Menge nach Schwelle: 16;
    # Startpunkt: 12."
    for name in ("ja", "nein", "cut", "cap5_one_seed", "ja5"):
        assert run(name)["family_sizes"] == PLANNED_FAMILY, name


@pytest.mark.parametrize("family", list(PLANNED_FAMILY))
def test_each_family_is_adjusted_with_its_own_planned_size(family):
    table = run("ja")["tests"][family]
    # the complete bundle computes every planned test (section 5, "Hauptfamilie"; section 6)
    assert len(table) == PLANNED_FAMILY[family]
    pvals = computed_p(table)
    assert len(pvals) == PLANNED_FAMILY[family]
    expected = holm_by_hand(pvals, PLANNED_FAMILY[family])
    for key, row in table.items():
        assert row["p_adj"] == pytest.approx(expected[key], rel=1e-12), key
        assert row["reject"] is (expected[key] < 0.05), key
    # with reps=4000 the smallest p-value is 2/4001 ("mit +1 in Zähler und Nenner"); the first Holm
    # step multiplies it by the family size
    assert min(row["p_adj"] for row in table.values()) == pytest.approx(PLANNED_FAMILY[family] * 2 / 4001, rel=1e-12)


def test_cut_ranks_leave_a_ja_and_do_not_shrink_the_families():
    # section 12: "Nach einer Kürzung meinen „jeder gelaufene Pfad-Arm“ und „jeder gelaufene Rang“ die übrigen."
    # section 4: "sie schrumpft nicht, wenn Arme gekürzt werden."
    res, full = run("cut"), run("ja")
    assert res["verdict"] == JA, brief(res)
    assert res["notes"] == []
    assert res["family_sizes"] == PLANNED_FAMILY
    for family, n_missing in (("main", 22), ("windows", 12)):
        pvals = computed_p(res["tests"][family])
        # main: 4 (E3) + 8 (capacity) of the ranks 2 and 4, and the 10 of E5; windows: 4 + 8
        assert len(pvals) == PLANNED_FAMILY[family] - n_missing
        expected = holm_by_hand(pvals, PLANNED_FAMILY[family])
        for key in pvals:
            row = res["tests"][family][key]
            assert row["p_adj"] == pytest.approx(expected[key], rel=1e-12), key
            # no remaining test got easier through the cut
            assert row["p_adj"] >= full["tests"][family][key]["p_adj"] - 1e-15, key
        assert min(res["tests"][family][k]["p_adj"] for k in pvals) == pytest.approx(PLANNED_FAMILY[family] * 2 / 4001)


def test_statement_that_would_pass_in_a_family_of_its_own_size_fails_in_the_planned_one():
    # section 4: "Belegt. θ > θ₀ (oder θ < θ₀) ist belegt, wenn der p-Wert nach Holm-Korrektur in seiner Familie
    # unter 0,05 liegt ... Die Hauptfamilie sind die 52 Tests aus Abschnitt 5; sie schrumpft nicht, wenn Arme
    # gekürzt werden."  "Ein Test, der sich nicht rechnen lässt, bleibt in seiner Familie und belegt nichts."
    #
    # The bundle is the cut "Ja" (30 of 52 tests can be computed) with document noise on the KA
    # damage of stage 8: rho_KA(8) is still 0.02 in every seed, but its p-value against 0.10 is
    # the largest of the family and lies between 0.05 / 23 and 0.05.
    res = run("cut_marginal")
    table = res["tests"]["main"]
    key = "main:rho8_KA"
    b = bundle_of("cut_marginal")
    stage = b["blocks"]["A2"]["primary"]["kl_stage"]["KA"]
    rho8 = (stage[:, STAGES.index("r8")] - stage[:, 0]).mean(axis=1) / (stage[:, 1] - stage[:, 0]).mean(axis=1)
    assert np.allclose(rho8, 0.02, atol=0.002)                           # in every seed far below 0.10
    assert table[key]["value"] == pytest.approx(
        (stage[:, STAGES.index("r8")] - stage[:, 0]).mean() / (stage[:, 1] - stage[:, 0]).mean(), rel=1e-9)

    pvals = computed_p(table)
    assert len(pvals) == 30
    p = pvals[key]
    assert p == max(pvals.values())
    assert 0.05 / 23 < p < 0.05, p                                       # the construction
    own, planned = holm_by_hand(pvals, len(pvals)), holm_by_hand(pvals, 52)
    assert own[key] < 0.05 <= planned[key]
    # every other test is established in both families
    assert all(planned[k] < 0.05 for k in pvals if k != key)

    assert table[key]["p_adj"] == pytest.approx(planned[key], rel=1e-12)
    assert table[key]["reject"] is False
    # E4 "erfüllt" needs "für jedes Maß in M_D ist ρ_m(8) < 0,10 belegt": not established for KA,
    # so E4 is unclear and the cut "Ja" becomes "nicht entscheidbar"
    assert res["conditions"]["few_components"] in UNKLAR, brief(res)
    assert {c: s for c, s in res["conditions"].items() if c != "few_components"} == \
        {c: PASS for c in CONDITIONS if c != "few_components"}, brief(res)
    assert res["verdict"] == UNDECIDED, brief(res)
    assert run("cut")["verdict"] == JA


# =========================================================================== section 10: the pilot's choice
LRS, COEFS = (0.3, 1.0, 3.0), (1.0, 10.0, 100.0)       # "Raster: Lernraten-Faktor 0,3; 1; 3 × Koeffizient der Hinge 1; 10; 100."


def cap_arms(best=None, lrs=LRS, coefs=COEFS, scale: float = 1.0, **fields) -> list[dict]:
    """One capped arm per setting.  Objectives are distinct and between 2 and 2.3 times ``scale``;
    ``best`` = {(lr, coef): objective} overrides them.  The cap holds everywhere unless ``fields``
    says otherwise."""
    arms, best = [], best or {}
    for i, lr in enumerate(lrs):
        for j, coef in enumerate(coefs):
            arms.append({"lr_factor": lr, "coef": coef,
                         "objective": best.get((lr, coef), scale * (2.0 + 0.1 * i + 0.01 * j)),
                         "n_dense": 0, "frac_over": 0.0, **fields})
    return arms


def budget_arms(best=None, lrs=LRS, coefs=COEFS, scale: float = 1.0) -> list[dict]:
    arms = cap_arms(best, lrs, coefs, scale)
    for a in arms:
        del a["n_dense"], a["frac_over"]
        a.update(active_ratio_stream=[0.99, 1.0], head_ratio_max=[1.05, 1.02])
    return arms


def lin_arms(objectives: dict) -> list[dict]:
    return [{"lr_factor": lr, "objective": obj} for lr, obj in objectives.items()]


def setting(arm: dict | None):
    return None if arm is None else (arm["lr_factor"], arm.get("coef"))


def settings(extend: list[dict]) -> set:
    return {(round(e["lr_factor"], 9), None if e.get("coef") is None else round(e["coef"], 9)) for e in extend}


def arm_at(arms: list[dict], lr: float, coef: float | None = None) -> dict:
    return next(a for a in arms if a["lr_factor"] == lr and a.get("coef") == coef)


def test_rule_1_smallest_objective_among_settings_whose_cap_holds():
    # "1. Die Arme mit Pro-Neuron-Deckel bekommen die Einstellung, deren Deckel-Arm das kleinste Trainingsziel
    # hat, unter denen, bei denen der Deckel auf dem zurückgehaltenen Strom hält"
    arms = cap_arms({(1.0, 10.0): 1.0, (3.0, 10.0): 0.5, (0.3, 1.0): 0.7, (1.0, 100.0): 1.5})
    arm_at(arms, 3.0, 10.0)["n_dense"] = 2             # the best objective, but a dense neuron
    arm_at(arms, 0.3, 1.0)["frac_over"] = 0.05         # the second best, but 5 % of the neurons over the cap
    out = gates.choose_setting(arms, holds=gates.cap_holds)
    assert setting(out["chosen"]) == (1.0, 10.0)
    assert out["chosen"]["objective"] == 1.0
    assert out["eligible"] == 7
    assert out["final"] is True and out["extend"] == []    # the choice is the centre of the grid


def test_rule_1_without_violations_takes_the_smallest_objective():
    arms = cap_arms({(1.0, 10.0): 1.0})
    out = gates.choose_setting(arms, holds=gates.cap_holds)
    assert setting(out["chosen"]) == (1.0, 10.0) and out["eligible"] == 9


@pytest.mark.parametrize("fields, holds", [
    ({"n_dense": 0, "frac_over": 0.0}, True),
    ({"n_dense": 0, "frac_over": 0.01}, True),              # "höchstens 1 % der Neuronen über dem 1,15-Fachen des Deckels"
    ({"n_dense": [0, 0], "frac_over": [0.01, 0.0]}, True),
    ({"n_dense": 1, "frac_over": 0.0}, False),              # "kein dichtes Neuron"
    ({"n_dense": [0, 1], "frac_over": [0.0, 0.0]}, False),
    ({"n_dense": [3, 0], "frac_over": [0.0, 0.0]}, False),
    ({"n_dense": 0, "frac_over": 0.03}, False),
    ({"n_dense": [0, 0], "frac_over": [0.03, 0.03]}, False),
    ({"n_dense": [0, 0], "frac_over": [0.0, 0.05]}, False),  # above 1 % on one side and pooled over both
])
def test_rule_1_the_two_criteria_of_the_cap(fields, holds):
    # "(kein dichtes Neuron, höchstens 1 % der Neuronen über dem 1,15-Fachen des Deckels)"
    arm = {"lr_factor": 1.0, "coef": 10.0, "objective": 0.1, **fields}
    assert gates.cap_holds(arm) is holds
    arms = cap_arms()
    arms[4] = arm                                           # the centre of the grid, by far the best objective
    out = gates.choose_setting(arms, holds=gates.cap_holds)
    assert (out["chosen"] is arm) is holds
    assert out["eligible"] == (9 if holds else 8)


def test_rule_2_smallest_objective_among_budget_arms_with_parity():
    # "2. Die Budget-Arme (A2, A2dense und A2c5) bekommen die Einstellung, deren Budget-Arm das kleinste
    # Trainingsziel hat, unter denen, bei denen er die Budget-Parität gegenüber dem gewählten Deckel-Arm einhält
    # (die beiden Kriterien des zurückgehaltenen Stroms) und sein Budget nutzt: je Seite mindestens 95 % der
    # aktiven Neuronen pro Token des Deckel-Arms auf dem zurückgehaltenen Strom, wie in E2." (section 10)
    arms = budget_arms({(1.0, 10.0): 1.0, (0.3, 10.0): 0.5, (1.0, 1.0): 0.6})
    arm_at(arms, 0.3, 10.0)["active_ratio_stream"] = [1.0, 1.05]    # more than 102 % of the active neurons on one side
    arm_at(arms, 1.0, 1.0)["head_ratio_max"] = [1.25, 1.0]          # a head at 125 % of its budget
    out = gates.choose_setting(arms, holds=gates.parity_holds)
    assert setting(out["chosen"]) == (1.0, 10.0)
    assert out["eligible"] == 7
    assert out["final"] is True and out["extend"] == []


@pytest.mark.parametrize("fields, holds", [
    ({"active_ratio_stream": 1.02, "head_ratio_max": 1.10}, True),      # "höchstens 102 %", "höchstens 110 %"
    ({"active_ratio_stream": [1.02, 0.95], "head_ratio_max": [1.10, 1.0]}, True),    # uses its budget: >= 95 %
    ({"active_ratio_stream": [1.02, 0.949], "head_ratio_max": [1.10, 1.0]}, False),  # below 95 % on one side
    ({"active_ratio_stream": [0.94, 1.0], "head_ratio_max": [1.10, 1.0]}, False),
    ({"active_ratio_stream": 1.021, "head_ratio_max": 1.0}, False),
    ({"active_ratio_stream": [0.9, 1.03], "head_ratio_max": [1.0, 1.0]}, False),
    ({"active_ratio_stream": 1.0, "head_ratio_max": 1.11}, False),
    ({"active_ratio_stream": [1.0, 1.0], "head_ratio_max": [1.0, 1.2]}, False),
    # only the criteria of the held-out stream (parity and the budget use of at least 95 %, section
    # 10, rule 2): the pilot does not ask for the evaluation documents
    ({"active_ratio_stream": 1.0, "head_ratio_max": 1.0, "active_ratio_eval": 1.5}, True),
])
def test_rule_2_the_two_stream_criteria_of_parity(fields, holds):
    arm = {"lr_factor": 1.0, "coef": 10.0, "objective": 0.1, **fields}
    assert gates.parity_holds(arm) is holds
    arms = budget_arms()
    arms[4] = arm
    out = gates.choose_setting(arms, holds=gates.parity_holds)
    assert (out["chosen"] is arm) is holds


def test_rule_3_linear_arm_takes_the_smallest_objective_and_has_no_coefficient():
    # "3. LIN bekommt den Lernraten-Faktor mit dem kleinsten Trainingsziel."
    out = gates.choose_setting(lin_arms({0.3: 0.5, 1.0: 0.2, 3.0: 0.9}))
    assert setting(out["chosen"]) == (1.0, None)
    assert out["final"] is True and out["extend"] == [] and out["eligible"] == 3


@pytest.mark.parametrize("best, new_lr", [(0.3, 0.1), (3.0, 10.0)])
def test_rule_4_linear_arm_on_the_edge_extends_the_learning_rates_once(best, new_lr):
    objectives = {0.3: 0.5, 1.0: 0.4, 3.0: 0.6, best: 0.1}
    out = gates.choose_setting(lin_arms(objectives))
    assert setting(out["chosen"]) == (best, None)
    assert out["final"] is False
    assert settings(out["extend"]) == {(new_lr, None)}
    assert all("coef" not in e for e in out["extend"])
    # "... und die Regel erneut angewandt. Liegt die Wahl danach wieder am Rand, bleibt sie"
    for new_objective, chosen in ((0.05, new_lr), (0.3, best)):
        again = gates.choose_setting(lin_arms({**objectives, new_lr: new_objective}))
        assert setting(again["chosen"]) == (chosen, None)
        assert again["final"] is True and again["extend"] == []
        assert again["at_edge"] is (chosen == new_lr)


def test_rule_4_centre_of_the_grid_needs_no_extension():
    out = gates.choose_setting(cap_arms({(1.0, 10.0): 0.1}), holds=gates.cap_holds)
    assert out["final"] is True and out["extend"] == [] and out["at_edge"] is False


@pytest.mark.parametrize("best, expected", [
    # "wird es einmal in diese Richtung um eine Zeile oder Spalte erweitert (Lernraten-Faktor 0,1 oder 10,
    # Koeffizient 0,1 oder 1 000; ..."
    ((0.3, 10.0), {(0.1, 1.0), (0.1, 10.0), (0.1, 100.0)}),
    ((3.0, 10.0), {(10.0, 1.0), (10.0, 10.0), (10.0, 100.0)}),
    ((1.0, 1.0), {(0.3, 0.1), (1.0, 0.1), (3.0, 0.1)}),
    ((1.0, 100.0), {(0.3, 1000.0), (1.0, 1000.0), (3.0, 1000.0)}),
    # "... in einer Ecke beides samt der neuen Ecke)"
    ((0.3, 1.0), {(0.1, 1.0), (0.1, 10.0), (0.1, 100.0), (0.3, 0.1), (1.0, 0.1), (3.0, 0.1), (0.1, 0.1)}),
    ((0.3, 100.0), {(0.1, 1.0), (0.1, 10.0), (0.1, 100.0), (0.3, 1000.0), (1.0, 1000.0), (3.0, 1000.0), (0.1, 1000.0)}),
    ((3.0, 1.0), {(10.0, 1.0), (10.0, 10.0), (10.0, 100.0), (0.3, 0.1), (1.0, 0.1), (3.0, 0.1), (10.0, 0.1)}),
    ((3.0, 100.0), {(10.0, 1.0), (10.0, 10.0), (10.0, 100.0), (0.3, 1000.0), (1.0, 1000.0), (3.0, 1000.0), (10.0, 1000.0)}),
])
@pytest.mark.parametrize("make, holds", [(cap_arms, gates.cap_holds), (budget_arms, gates.parity_holds)],
                         ids=["cap arms", "budget arms"])
def test_rule_4_choice_on_an_edge_extends_the_grid_in_that_direction(best, expected, make, holds):
    out = gates.choose_setting(make({best: 0.1}), holds=holds)
    assert setting(out["chosen"]) == best
    assert out["final"] is False
    assert settings(out["extend"]) == expected
    assert len(out["extend"]) == len(expected)


def test_rule_4_looks_at_the_choice_not_at_the_best_objective():
    # the best objective lies in a corner but its cap does not hold; the choice is the centre
    arms = cap_arms({(0.3, 1.0): 0.1, (1.0, 10.0): 0.2})
    arm_at(arms, 0.3, 1.0)["n_dense"] = 1
    out = gates.choose_setting(arms, holds=gates.cap_holds)
    assert setting(out["chosen"]) == (1.0, 10.0)
    assert out["final"] is True and out["extend"] == [] and out["at_edge"] is False


def _extended(make, best: dict, extra: set) -> list[dict]:
    """The base grid plus the settings of an extension, with objectives from ``best``."""
    arms = make(best)
    for lr, coef in sorted(extra):
        arm = dict(arms[0])
        arm.update(lr_factor=lr, coef=coef, objective=best.get((lr, coef), 5.0))
        arms.append(arm)
    return arms


@pytest.mark.parametrize("chosen, at_edge", [
    ((0.1, 10.0), True),        # in the new column: "Liegt die Wahl danach wieder am Rand, bleibt sie"
    ((0.1, 1.0), True),         # in a corner of the extended grid: no second extension
    ((0.1, 100.0), True),       # on the edge of another direction too: the grid is extended only once
    ((0.3, 10.0), False),       # the old edge is now inside the grid
    ((1.0, 10.0), False),       # the centre: the column of 0.1 was not asked for, and it takes no part
])
def test_rule_4_after_one_extension_the_choice_is_final_wherever_it_lies(chosen, at_edge):
    # the choice on the base grid is (0.3, 10) (or the centre), so that the column of the
    # learning-rate factor 0.1 is its extension; a base choice on another edge would ask for its
    # own extension (test_rule_4_an_extension_in_another_direction_is_not_the_extension)
    new_column = {(0.1, 1.0), (0.1, 10.0), (0.1, 100.0)}
    arms = _extended(cap_arms, {(0.3, 10.0): 0.5, chosen: 0.1}, new_column)
    assert len(arms) == 12
    out = gates.choose_setting(arms, holds=gates.cap_holds)
    assert setting(out["chosen"]) == chosen
    assert out["final"] is True and out["extend"] == []
    assert out["at_edge"] is at_edge


@pytest.mark.parametrize("chosen, at_edge", [((10.0, 1000.0), True), ((3.0, 100.0), False), ((10.0, 10.0), True),
                                             ((0.3, 1000.0), True)])
def test_rule_4_after_a_corner_extension_the_choice_is_final(chosen, at_edge):
    # the choice on the base grid is the corner (3, 100); after its extension the rule is applied
    # again on the 16 settings, and the new choice stays wherever it lies
    extra = {(10.0, 1.0), (10.0, 10.0), (10.0, 100.0), (0.3, 1000.0), (1.0, 1000.0), (3.0, 1000.0), (10.0, 1000.0)}
    arms = _extended(budget_arms, {(3.0, 100.0): 0.5, chosen: 0.1}, extra)
    assert len(arms) == 16
    out = gates.choose_setting(arms, holds=gates.parity_holds)
    assert setting(out["chosen"]) == chosen
    assert out["final"] is True and out["extend"] == []
    assert out["at_edge"] is at_edge


@pytest.mark.parametrize("best, other, expected", [
    # the choice (0.3, 10) asks for the column of 0.1; the column of 10 ran instead
    ((0.3, 10.0), {(10.0, 1.0), (10.0, 10.0), (10.0, 100.0)}, {(0.1, 1.0), (0.1, 10.0), (0.1, 100.0)}),
    # the choice (1, 100) asks for the row of 1000; the column of 0.1 ran instead
    ((1.0, 100.0), {(0.1, 1.0), (0.1, 10.0), (0.1, 100.0)}, {(0.3, 1000.0), (1.0, 1000.0), (3.0, 1000.0)}),
    # the corner (0.3, 1) asks for the column of 0.1, the row of 0.1 and the new corner; the row of 1000 ran
    ((0.3, 1.0), {(0.3, 1000.0), (1.0, 1000.0), (3.0, 1000.0)},
     {(0.1, 1.0), (0.1, 10.0), (0.1, 100.0), (0.3, 0.1), (1.0, 0.1), (3.0, 0.1), (0.1, 0.1)}),
])
def test_rule_4_an_extension_in_another_direction_is_not_the_extension(best, other, expected):
    # "4. Liegt eine Wahl am Rand des Rasters, wird es einmal in diese Richtung um eine Zeile oder Spalte
    # erweitert ... Erweitert ist das Raster erst, wenn jede Einstellung der neuen Zeile oder Spalte gelaufen
    # ist; vorher ist keine Wahl endgültig."  Settings trained in another direction are not that extension:
    # complete as they are, the choice is not final, and although their objectives are the smallest they
    # are not chosen (the rule is applied again on the base grid and its own extension).
    arms = _extended(cap_arms, {best: 0.5, **{s: 0.1 for s in other}}, other)
    out = gates.choose_setting(arms, holds=gates.cap_holds)
    assert setting(out["chosen"]) == best
    assert out["final"] is False and out["at_edge"] is True
    assert settings(out["extend"]) == expected
    assert settings(out["outside_grid"]) == other
    # the pilot gate waits for the extension
    gate = gates.pilot_gate(out, _choices()[1], 0.9 * out["chosen"]["objective"], 0.9 * out["chosen"]["objective"],
                            CAP_KL, LIN_OK)
    assert gate["clear"] is False and "Raster erweitern (der Deckel)" in gate["pending"], gate


def test_rule_4_a_partly_trained_extension_is_not_yet_the_extended_grid():
    # "Liegt eine Wahl am Rand des Rasters, wird es einmal in diese Richtung um eine Zeile oder Spalte
    # erweitert (Lernraten-Faktor 0,1 ...) und die Regel erneut angewandt. ... Erweitert ist das Raster erst,
    # wenn jede Einstellung der neuen Zeile oder Spalte gelaufen ist; vorher ist keine Wahl endgültig."
    # The choice (0.3, 10) is on the edge; of the new column only (0.1, 10) has been trained.  (0.1, 1) and
    # (0.1, 100) are still missing, and either could still have the smallest objective.
    arms = _extended(cap_arms, {(0.3, 10.0): 0.5}, {(0.1, 10.0)})
    out = gates.choose_setting(arms, holds=gates.cap_holds)
    assert setting(out["chosen"]) == (0.3, 10.0)
    assert out["final"] is False
    assert settings(out["extend"]) == {(0.1, 1.0), (0.1, 100.0)}


def test_rule_4_in_a_corner_the_extension_is_complete_only_with_both_and_the_new_corner():
    # "... in einer Ecke beides samt der neuen Ecke ... Erweitert ist das Raster erst, wenn jede Einstellung der
    # neuen Zeile oder Spalte gelaufen ist; vorher ist keine Wahl endgültig."  The choice (0.3, 1) is in a
    # corner; only the new column of the learning-rate factor 0.1 has been trained.
    arms = _extended(cap_arms, {(0.3, 1.0): 0.5}, {(0.1, 1.0), (0.1, 10.0), (0.1, 100.0)})
    out = gates.choose_setting(arms, holds=gates.cap_holds)
    assert setting(out["chosen"]) == (0.3, 1.0)
    assert out["final"] is False
    assert settings(out["extend"]) == {(0.3, 0.1), (1.0, 0.1), (3.0, 0.1), (0.1, 0.1)}
    # with the row and the new corner as well, the choice is final
    arms = _extended(cap_arms, {(0.3, 1.0): 0.5}, {(0.1, 1.0), (0.1, 10.0), (0.1, 100.0), (0.3, 0.1), (1.0, 0.1),
                                                   (3.0, 0.1), (0.1, 0.1)})
    out = gates.choose_setting(arms, holds=gates.cap_holds)
    assert setting(out["chosen"]) == (0.3, 1.0) and out["final"] is True and out["extend"] == []


def test_nothing_holds_anywhere():
    # rule 5: "... wenn bei keiner Einstellung der Deckel oder das Budget hält"
    out = gates.choose_setting(cap_arms(n_dense=1), holds=gates.cap_holds)
    assert out["chosen"] is None and out["eligible"] == 0 and out["extend"] == []
    arms = budget_arms()
    for a in arms:
        a["active_ratio_stream"] = [1.2, 1.2]
    out = gates.choose_setting(arms, holds=gates.parity_holds)
    assert out["chosen"] is None and out["eligible"] == 0 and out["extend"] == []


# =========================================================================== section 10: rules 5 and 6
def _choices(cap_objective: float = 1.0):
    """A final cap choice at the centre with the given objective (every other setting worse) and a
    final budget choice."""
    cap = gates.choose_setting(cap_arms({(1.0, 10.0): cap_objective}, scale=cap_objective), holds=gates.cap_holds)
    budget = gates.choose_setting(budget_arms({(1.0, 10.0): 0.6 * cap_objective}, scale=cap_objective),
                                  holds=gates.parity_holds)
    assert cap["final"] and budget["final"] and cap["chosen"]["objective"] == cap_objective
    return cap, budget


CAP_KL = {"KA": 1.0, "KN": 0.5}
LIN_OK = {"KA": 0.05, "KN": 0.01}


def test_pilot_gate_is_clear_when_everything_holds():
    cap, budget = _choices()
    out = gates.pilot_gate(cap, budget, 0.9, 1.0, CAP_KL, LIN_OK)
    assert out["clear"] is True and out["blockers"] == [] and out["pending"] == []
    assert out["needs_full_lin"] is False


def test_rule_5_no_setting_holds_the_cap_or_the_budget():
    # "5. Das Hauptraster startet nicht ohne Rückfrage, wenn bei keiner Einstellung der Deckel oder das Budget hält"
    cap, budget = _choices()
    no_cap = gates.choose_setting(cap_arms(frac_over=0.2), holds=gates.cap_holds)
    out = gates.pilot_gate(no_cap, budget, 0.9, 1.0, CAP_KL, LIN_OK)
    assert out["clear"] is False and out["blockers"]
    arms = budget_arms()
    for a in arms:
        a["head_ratio_max"] = [1.5, 1.0]
    no_budget = gates.choose_setting(arms, holds=gates.parity_holds)
    out = gates.pilot_gate(cap, no_budget, 0.9, 1.0, CAP_KL, LIN_OK)
    assert out["clear"] is False and out["blockers"]


@pytest.mark.parametrize("path, capacity, clear", [
    (21.0, 21.0, True),         # "mehr als 5 % über dem des gewählten Deckel-Arms": exactly 5 % is not more
    (20.5, 19.0, True),
    (21.2, 20.0, False),
    (20.0, 21.2, False),
    (24.0, 24.0, False),
])
def test_rule_5_objective_of_path_arm_and_capacity_control(path, capacity, clear):
    # "... oder wenn das Trainingsziel des Pfad-Arms oder der Kapazitätskontrolle mehr als 5 % über dem des
    # gewählten Deckel-Arms liegt."  Chosen cap arm at 20, so 5 % above is exactly 21.
    cap, budget = _choices(cap_objective=20.0)
    out = gates.pilot_gate(cap, budget, path, capacity, CAP_KL, LIN_OK)
    assert out["clear"] is clear
    assert bool(out["blockers"]) is (not clear)            # "nicht ohne Rückfrage": a blocker, not pending


def test_rule_5_is_relative_to_the_objective_of_the_chosen_cap_arm():
    cap, budget = _choices(cap_objective=4.0)
    assert gates.pilot_gate(cap, budget, 4.1, 4.19, CAP_KL, LIN_OK)["clear"] is True
    assert gates.pilot_gate(cap, budget, 4.3, 4.0, CAP_KL, LIN_OK)["clear"] is False
    cap, budget = _choices(cap_objective=0.5)
    assert gates.pilot_gate(cap, budget, 0.9, 0.5, CAP_KL, LIN_OK)["clear"] is False


@pytest.mark.parametrize("path, capacity", [(None, 1.0), (0.9, None)])
def test_rule_5_cannot_be_checked_without_the_two_extra_arms(path, capacity):
    # stage 2: "dazu mit der nach Regel 1 gewählten Einstellung ein Pfad-Arm mit Rang 8 und eine
    # Kapazitätskontrolle mit 9 Neuronen" -- without their objectives rule 5 is not checked
    cap, budget = _choices()
    assert gates.pilot_gate(cap, budget, path, capacity, CAP_KL, LIN_OK)["clear"] is False


def test_choice_that_still_needs_an_extension_does_not_clear_the_gate():
    # rule 4 comes first: the grid is extended and the rule applied again before anything starts
    _, budget = _choices()
    cap = gates.choose_setting(cap_arms({(0.3, 10.0): 1.0}), holds=gates.cap_holds)
    assert cap["final"] is False
    assert gates.pilot_gate(cap, budget, 0.9, 1.0, CAP_KL, LIN_OK)["clear"] is False


@pytest.mark.parametrize("lin_kl, needs_full", [
    ({"KA": 0.1, "KN": 0.05}, False),       # "höchstens 10 % von KL_m dieses Deckel-Arms": exactly 10 % reaches it
    ({"KA": 0.02, "KN": 0.01}, False),
    ({"KA": 0.11, "KN": 0.01}, True),       # "für beide Maße"
    ({"KA": 0.02, "KN": 0.06}, True),
    ({"KA": 0.5, "KN": 0.4}, True),
])
def test_rule_6_linear_arm_against_ten_percent_of_the_cap_arm(lin_kl, needs_full):
    # "6. ... Erreicht LIN nicht für beide Maße höchstens 10 % von KL_m dieses Deckel-Arms, läuft vor dem
    # Hauptraster ein voller LIN-Lauf mit einem Seed."
    cap, budget = _choices()
    out = gates.pilot_gate(cap, budget, 0.9, 1.0, CAP_KL, lin_kl)
    assert out["needs_full_lin"] is needs_full
    assert out["clear"] is (not needs_full)
    assert out["blockers"] == []            # the full run is still to come; nothing is decided against the grid yet
    assert bool(out["pending"]) is needs_full


@pytest.mark.parametrize("full_lin_kl, clear", [
    ({"KA": 0.09, "KN": 0.04}, True),
    ({"KA": 0.1, "KN": 0.05}, True),
    # "Verfehlt auch er die Schwelle (gegen denselben Deckel-Arm des Piloten), startet das Hauptraster nicht
    # ohne Rückfrage."
    ({"KA": 0.12, "KN": 0.04}, False),
    ({"KA": 0.09, "KN": 0.06}, False),
])
def test_rule_6_full_linear_run(full_lin_kl, clear):
    cap, budget = _choices()
    out = gates.pilot_gate(cap, budget, 0.9, 1.0, CAP_KL, {"KA": 0.3, "KN": 0.01}, full_lin_kl)
    assert out["needs_full_lin"] is True
    assert out["clear"] is clear
    assert bool(out["blockers"]) is (not clear)
    assert out["pending"] == []


def test_rule_6_full_linear_run_is_not_asked_for_when_the_pilot_arm_reaches_the_threshold():
    cap, budget = _choices()
    out = gates.pilot_gate(cap, budget, 0.9, 1.0, CAP_KL, LIN_OK, {"KA": 0.9, "KN": 0.9})
    assert out["needs_full_lin"] is False and out["clear"] is True


def test_rule_6_needs_the_measurement_on_the_evaluation_documents():
    # "Der gewählte Deckel-Arm und der gewählte LIN-Arm werden auf den Auswertungsdokumenten gemessen."
    cap, budget = _choices()
    assert gates.pilot_gate(cap, budget, 0.9, 1.0, CAP_KL, None)["clear"] is False
    assert gates.pilot_gate(cap, budget, 0.9, 1.0, None, LIN_OK)["clear"] is False


# =========================================================================== section 10: calibration
SOURCE = {"KN": 0.0062, "KA": 0.200, "n80": 322.0, "cancellation": 1.60}    # the values the text names (0.60 + 1)


def calibration(**changes) -> dict:
    values = {**SOURCE, "cap_holds": True, "KN_mean_ablation": 1.0, "KA_uniform": 50.0, **changes}
    return gates.calibration_check(values)


def test_calibration_at_the_values_of_the_source_passes_without_caveat():
    out = calibration()
    assert out["passed"] is True and out["outside_factor3"] is False


@pytest.mark.parametrize("key, value, passes", [
    # "Next-Token-KL und Attention-KL liegen innerhalb eines Faktors 10 von 0,0062 und 0,200"
    ("KN", 0.00063, True), ("KN", 0.00061, False), ("KN", 0.061, True), ("KN", 0.063, False),
    ("KA", 0.0201, True), ("KA", 0.0199, False), ("KA", 1.99, True), ("KA", 2.01, False),
    # "n80 liegt innerhalb eines Faktors 10 von 322"
    ("n80", 32.3, True), ("n80", 32.1, False), ("n80", 3219.0, True), ("n80", 3221.0, False),
    # "Cancellation liegt zwischen 1,06 und 7,0 (ihr Überschuss über 1 innerhalb eines Faktors 10 von 0,60)"
    ("cancellation", 1.061, True), ("cancellation", 1.059, False), ("cancellation", 6.99, True),
    ("cancellation", 7.01, False), ("cancellation", 1.0, False), ("cancellation", 0.9, False),
])
def test_calibration_pass_window_of_each_value(key, value, passes):
    out = calibration(**{key: value})
    assert out["passed"] is passes


@pytest.mark.parametrize("cap_holds, passes", [(True, True), (False, False), (None, False)])
def test_calibration_needs_the_cap_to_hold(cap_holds, passes):
    # "der Deckel hält (Kriterium der Messkette)"
    assert calibration(cap_holds=cap_holds)["passed"] is passes


def test_calibration_without_the_cap_criterion_has_not_passed():
    values = {**SOURCE, "KN_mean_ablation": 1.0, "KA_uniform": 50.0}
    assert gates.calibration_check(values)["passed"] is False


@pytest.mark.parametrize("changes, passes", [
    # "beide KL liegen unter den Werten bei Mittelwert-Ablation und bei gleichverteilter Attention"
    ({"KN_mean_ablation": 0.0063, "KA_uniform": 0.201}, True),
    ({"KN_mean_ablation": 0.0061}, False),
    ({"KA_uniform": 0.199}, False),
    ({"KN_mean_ablation": 0.0062}, False),      # "unter": equal is not below
    ({"KA_uniform": 0.200}, False),
    ({"KN_mean_ablation": 0.001, "KA_uniform": 0.01}, False),
])
def test_calibration_scale(changes, passes):
    assert calibration(**changes)["passed"] is passes


@pytest.mark.parametrize("key, value, outside", [
    # "Liegt ein Wert außerhalb eines Faktors 3, gilt der Vorbehalt aus Abschnitt 7."
    ("KN", 0.0062 * 2.9, False), ("KN", 0.0062 * 3.1, True), ("KN", 0.0062 / 2.9, False), ("KN", 0.0062 / 3.1, True),
    ("KA", 0.2 * 2.9, False), ("KA", 0.2 * 3.1, True), ("KA", 0.2 / 2.9, False), ("KA", 0.2 / 3.1, True),
    ("n80", 322 * 2.9, False), ("n80", 322 * 3.1, True), ("n80", 322 / 2.9, False), ("n80", 322 / 3.1, True),
    # cancellation: 2.7 is inside and 5.5 outside a factor 3 whether the factor is taken on the
    # value (1.6) or on its excess over 1 (0.6)
    ("cancellation", 2.7, False), ("cancellation", 5.5, True),
])
def test_calibration_factor_3_caveat(key, value, outside):
    out = calibration(**{key: value})
    assert out["passed"] is True            # inside a factor 10: the caveat does not fail the calibration
    assert out["outside_factor3"] is outside


@pytest.mark.parametrize("value, outside", [(1.21, False), (1.19, True), (2.79, False), (2.81, True)])
def test_calibration_factor_3_of_cancellation_is_taken_on_its_excess_over_one(value, outside):
    # The text measures cancellation by "ihr Überschuss über 1" (factor 10 of 0.60 = 1.06 to 7.0);
    # the factor 3 of the caveat is read the same way: 1.2 to 2.8.  (Taken on the value 1.6, the
    # window would be 0.53 to 4.8; see the report: ambiguity of section 10.)
    out = calibration(cancellation=value)
    assert out["passed"] is True
    assert out["outside_factor3"] is outside


@pytest.mark.parametrize("key, value", [
    ("cancellation", 1.2), ("cancellation", 2.8), ("KN", 0.0062 * 3), ("KN", 0.0062 / 3),
    ("KA", 0.2 * 3), ("KA", 0.2 / 3), ("n80", 322 * 3), ("n80", 322 / 3),
])
def test_calibration_value_on_a_bound_of_the_factor_3_window_is_not_outside(key, value):
    # "Liegt ein Wert außerhalb eines Faktors 3 (Cancellation: ihr Überschuss über 1 außerhalb eines Faktors 3
    # von 0,60), gilt der Vorbehalt": a value on the bound is not outside, whatever the rounding of 1.2 - 1
    out = calibration(**{key: value})
    assert out["passed"] is True and out["outside_factor3"] is False


@pytest.mark.parametrize("key, value", [
    ("cancellation", 1.06), ("cancellation", 7.0), ("KN", 0.00062), ("KN", 0.062), ("KA", 0.02), ("KA", 2.0),
    ("n80", 32.2), ("n80", 3220.0),
])
def test_calibration_value_on_a_bound_of_the_factor_10_window_passes(key, value):
    # "innerhalb eines Faktors 10", "Cancellation liegt zwischen 1,06 und 7,0"
    assert calibration(**{key: value})["passed"] is True


@pytest.mark.parametrize("gap, shrinks", [
    ({"gap_75": 0.10, "gap_end": 0.049}, True),
    ({"gap_75": 0.10, "gap_end": 0.05}, False),       # "kleiner ist als die Hälfte": exactly half is not
    ({"gap_75": 0.10, "gap_end": -0.01}, True),
    ({"gap_75": 0.10, "gap_end": 0.09}, False),
    ({"gap_75": 0.0, "gap_end": -0.05}, False),       # "Ist die Lücke bei 75 % nicht positiv, entfällt er."
    ({"gap_75": -0.02, "gap_end": -0.5}, False),
    ({"gap_75": 0.10}, None),                         # without the numbers the trigger cannot be checked
    ({}, None),
    (None, None),
])
def test_training_gap_caveat_trigger(gap, shrinks):
    # section 7, "Geglättet": "Die Lücke wird über die protokollierten Schritte der letzten 5 % vor 75 % und vor
    # 100 % der Schritte gemittelt, dann über Seeds. Der Vorbehalt greift, wenn der Wert am Ende kleiner ist
    # als die Hälfte des Werts bei 75 %. Ist die Lücke bei 75 % nicht positiv, entfällt er."
    b = {} if gap is None else {"training_gap": gap}
    assert endpoints.training_gap_shrinks(b) is shrinks
    assert bool(endpoints.caveats_not_checked(b)) is (shrinks is None)


def test_training_gap_caveat_end_to_end():
    # the clear "Ja" carries a gap of 0.10 at 75 % and 0.09 at the end: no caveat, nothing unchecked but
    # the cuts, which a bundle without a plan cannot show; "caveat/gap_shrinks" has 0.04 at the end
    assert run("ja")["notes"] == [] and run("ja")["caveats_not_checked"] == [C_CUTS_INFERRED]
    assert run("caveat/gap_shrinks")["notes"] == [C_GAP_SHRINKS]
    res = analyse(make_bundle(mutate=lambda b: b.pop("training_gap")))
    assert res["notes"] == [] and res["verdict"] == JA, brief(res)
    unchecked = [c for c in res["caveats_not_checked"] if c != C_CUTS_INFERRED]
    assert len(unchecked) == 1 and "Trainingsziel" in unchecked[0], res["caveats_not_checked"]


def test_value_outside_a_factor_10_is_outside_a_factor_3_too():
    out = calibration(KA=3.0)
    assert out["passed"] is False and out["outside_factor3"] is True


def test_calibration_fails_when_the_cap_held_at_no_setting_of_its_pilot():
    # section 10, Kalibrierung: "Hält der Deckel im Pilot bei keiner Einstellung, ist die Kalibrierung verfehlt."
    held = gates.choose_setting(cap_arms({(1.0, 10.0): 1.0}), holds=gates.cap_holds)
    none_held = gates.choose_setting(cap_arms(n_dense=1), holds=gates.cap_holds)
    assert held["chosen"] is not None and none_held["chosen"] is None
    out = gates.calibration_check({**SOURCE, "cap_holds": True, "KN_mean_ablation": 1.0, "KA_uniform": 50.0}, held)
    assert out["passed"] is True and out["checks"]["pilot_cap_held"] is True
    out = gates.calibration_check({**SOURCE, "cap_holds": True, "KN_mean_ablation": 1.0, "KA_uniform": 50.0}, none_held)
    assert out["passed"] is False and out["checks"]["pilot_cap_held"] is False
    # without a chosen setting there is no calibration run to measure
    out = gates.calibration_check(None, none_held)
    assert out["passed"] is False and out["checks"] == {"pilot_cap_held": False}
    assert chain_state("calibration", setitem("chain", "calibration", out)) != PASS


def test_calibration_is_pending_while_the_choice_of_its_pilot_is_not_final():
    # section 10: "Gewählt wird nach den Regeln 1 und 4 ... Dann folgt ein Lauf von Arm 1 mit der gewählten
    # Einstellung"; rule 4: "solange eine Einstellung des Rasters nicht geliefert hat, ist keine Wahl
    # endgültig" and "Erweitert ist das Raster erst, wenn jede Einstellung der neuen Zeile oder Spalte gelaufen
    # ist; vorher ist keine Wahl endgültig."  Before the choice is final the calibration is neither passed
    # nor failed.
    values = {**SOURCE, "cap_holds": True, "KN_mean_ablation": 1.0, "KA_uniform": 50.0}
    # (a) one setting of the pilot has not delivered and the cap holds at none of the others: that is not
    # yet "Hält der Deckel im Pilot bei keiner Einstellung"
    arms = [a for a in cap_arms(n_dense=1) if (a["lr_factor"], a["coef"]) != (1.0, 10.0)]
    pilot = gates.choose_setting(arms, holds=gates.cap_holds)
    assert pilot["chosen"] is None and pilot["final"] is False and len(pilot["missing"]) == 1
    out = gates.calibration_check(None, pilot)
    assert out["passed"] is None and out["pending"], out
    # ... once it has delivered without holding, the calibration has failed
    pilot = gates.choose_setting(cap_arms(n_dense=1), holds=gates.cap_holds)
    assert gates.calibration_check(None, pilot)["passed"] is False
    # (b) the choice lies in a corner and the extension has not run: the run of that setting, with values
    # inside every window, is not yet the calibration
    pilot = gates.choose_setting(cap_arms({(0.3, 1.0): 1.0}), holds=gates.cap_holds)
    assert pilot["chosen"] is not None and pilot["final"] is False and len(pilot["extend"]) == 7
    out = gates.calibration_check(values, pilot)
    assert out["passed"] is None and out["outside_factor3"] is None and out["pending"], out
    # the chain reads a pending calibration as not passed ("fehlt sie: nicht entscheidbar"), and its caveat
    # as not checked
    assert chain_state("calibration", setitem("chain", "calibration", out)) == NA
    res = analyse(make_bundle(mutate=setitem("chain", "calibration", out)))
    assert res["chain"]["calibration"] == NA and res["verdict"] == UNDECIDED, brief(res)
    assert res["notes"] == [] and any("Kalibrierungswert" in c for c in res["caveats_not_checked"]), res


def test_calibration_result_feeds_the_chain_and_the_caveat():
    # a calibration that fails by section 10 breaks the chain; one that passes outside a factor 3
    # leaves the caveat (the scenario "caveat/calibration" is built from calibration_check as well)
    failed = calibration(n80=5000.0)
    assert failed["passed"] is False
    assert chain_state("calibration", setitem("chain", "calibration", failed)) != PASS
    res = run("caveat/calibration")
    assert res["chain"]["calibration"] == PASS and res["notes"] == [C_CALIBRATION]
