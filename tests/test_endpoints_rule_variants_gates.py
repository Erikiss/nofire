"""Scenario tests with planted answers for the decision rule of ``docs/praeregistrierung.md``.

Scope: the measuring chain (section 6, "Messkette"), the variants (section 6, "Varianten"), the
decision rule end to end (section 7), the caveats fixed in advance (section 7), the "Lesarten
nach Wortlaut" (section 8), the Holm families (sections 4 and 6), the parts of the gates of
section 10 that feed the rule (training gap, calibration in the chain) and the switches of the
decision rule (section 13, ``rule``).  The pilot's choice, its gate and the calibration check alone
(``dauerfeuer/gates.py``) are tested in tests/test_gates.py.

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

# section 7, table "Vorab festgelegte Vorbehalte", in the order of its rows; the last, for a variant arm that ran
# with one seed, is no longer in that table and stays for bundles without plan (wave 3b R.7, endpoints.one_seed_pair)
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
              "subspace": subspace, "links": links, "chain": chain,
              "training_gap": {"gap_75": 0.10, "gap_end": 0.09, "cap_end": 1.0}}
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
# A2 at exactly 105 % on the evaluation documents: not "mehr als 105 %" (row 9), and E2 "erfüllt" allows
# "höchstens 105 %" (section 5, E2, wave 3b R.4)
scenario("caveat/eval_budget_at_105", lambda: make_bundle(
    mutate=setitem("chain", "budget", "A2", "active_ratio_eval", (1, 1), 1.05)))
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
    if variant == "start":
        # without A2dense it is unknown whether A2 is trained out (section 4: "Ist ein Trainingsziel unbekannt,
        # ist auch unbekannt, ob der Arm austrainiert ist"), and since wave 3b (R.1) "Ist A2 nicht austrainiert
        # oder ist das unbekannt, können E3 und Kapazität deshalb nicht erfüllt sein (ein „erfüllt“ wird
        # unklar), und r* ist unbekannt", so that the part "Pfad" of Unterraum is unclear as well
        assert res["main"]["budget_arm_trained_out"] is None, brief(res)
        assert res["main"]["fulfilments_withdrawn_not_trained_out"] == ["recovery", "beats_capacity"], brief(res)
        assert res["main"]["r_star"] is None and res["main"]["r_star_unknown"] is True, brief(res)
        assert res["conditions"] == {**{c: PASS for c in CONDITIONS}, "recovery": UNCLEAR, "beats_capacity": UNCLEAR,
                                     "same_subspace": UNCLEAR}, brief(res)
    else:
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


# the notes on the caveats that need r*, by the reason r* is unknown (wave 3b R.1 and section 5, Kapazität)
R_STAR_NOT_TRAINED_OUT = ("Vorbehalte nicht prüfbar, die r* brauchen: r* ist unbekannt, weil A2 nicht austrainiert ist "
                          "oder unbekannt ist, ob es austrainiert ist (Abschnitt 4).")
R_STAR_SMALLER_RANK = ("Vorbehalte nicht prüfbar, die r* brauchen: Ein Rang trägt, aber r* ist unbekannt, weil ein "
                       "kleinerer Rang weder gelaufen und auswertbar ist noch nach Abschnitt 12 gekürzt wurde.")


@pytest.mark.parametrize("name", [
    "a2_not_trained_out/stream_not_replaceable",
    "a2_not_trained_out/late_gap",
])
def test_variant_reading_of_an_arm_that_is_not_trained_out_contradicts_nothing(name):
    # The variant has no "widerlegt" that counts, so nothing contradicts.  E1, E2 and E4 are met in the main
    # analysis (their rows "erfüllt" do not ask for a trained-out arm), but since wave 3b (R.1, section 4) "Ist
    # A2 nicht austrainiert oder ist das unbekannt, können E3 und Kapazität deshalb nicht erfüllt sein (ein
    # „erfüllt“ wird unklar), und r* ist unbekannt": the verdict is "nicht entscheidbar" (step 5), no longer
    # the "Ja" of before.
    res = run(name)
    assert_chain_passes(res)
    assert {c: res["conditions"][c] for c in ("dauerfeuer", "gap", "few_components")} == {
        "dauerfeuer": PASS, "gap": PASS, "few_components": PASS}, brief(res)
    assert res["conditions"]["recovery"] == UNCLEAR and res["conditions"]["beats_capacity"] == UNCLEAR, brief(res)
    assert res["conditions"]["same_subspace"] == UNCLEAR, brief(res)          # r* unknown: the part "Pfad"
    assert res["main"]["budget_arm_trained_out"] is False, brief(res)
    assert res["main"]["fulfilments_withdrawn_not_trained_out"] == ["recovery", "beats_capacity"], brief(res)
    assert res["main"]["r_star"] is None and res["main"]["r_star_unknown"] is True, brief(res)
    assert res["contradictions"] == {}, brief(res)
    assert res["verdict"] == UNDECIDED, brief(res)
    assert res["notes"] == []
    # the note names why r* is unknown; since the review of wave 3b (R-F2) it no longer says "Ein Rang trägt": on an
    # A2 that is not trained out no rank carries (test_no_rank_carries_on_an_a2_that_is_not_trained_out)
    assert R_STAR_NOT_TRAINED_OUT in res["caveats_not_checked"], res["caveats_not_checked"]


def objective_of_a2_unknown_in_seed_1(b):
    """Mutation: the held-out objective of A2 unknown (NaN) in seed 1."""
    obj = np.array(b["arms"]["A2"]["objective"], dtype=np.float64)
    obj[1] = np.nan
    b["arms"]["A2"]["objective"] = obj


@pytest.mark.parametrize("kw, trained", [
    ({"mutate": setitem("training_gap", "gap_end", 0.14)}, False),
    ({"objectives": {"A2": 1.1}}, False),
    ({"mutate": objective_of_a2_unknown_in_seed_1}, None),
], ids=["lead_still_grows", "objective_above_a1", "objective_unknown"])
def test_no_rank_carries_on_an_a2_that_is_not_trained_out(kw, trained):
    # section 4 (wave 3b R.1): "Ist A2 nicht austrainiert oder ist das unbekannt, können E3 und Kapazität deshalb
    # nicht erfüllt sein (ein „erfüllt“ wird unklar), und r* ist unbekannt."  Kapazität "erfüllt: Mindestens ein
    # Rang trägt" cannot hold, so no rank carries: the ranks that carry by the tests (every rank of the clear "Ja")
    # are reported as withdrawn, and the result names why r* is unknown (review of wave 3b, R-F2: before, the
    # carrying ranks stood and the note said "Ein Rang trägt").  A2 is not trained out because its lead still grows
    # (R.2), because its objective is 10 % above A1's in every seed, or it is unknown whether it is (its objective
    # unknown in seed 1).  The same holds in the windows, whose readings have E3 and Kapazität and the budget arm A2.
    res = analyse(make_bundle(**kw))
    assert res["main"]["budget_arm_trained_out"] is trained, brief(res)
    for details in (res["main"], res["variants"]["windows"]["details"]["windows_shifted"]):
        assert details["carrying_ranks"] == [] and details["carrying_ranks_withdrawn_not_trained_out"] == list(RANKS), \
            details
        assert details["r_star"] is None and details["r_star_unknown"] is True, details
        assert details["r_star_unknown_reason"] == "not_trained_out", details
        assert details["fulfilments_withdrawn_not_trained_out"] == ["recovery", "beats_capacity"], details
    assert res["conditions"]["recovery"] == UNCLEAR and res["conditions"]["beats_capacity"] == UNCLEAR, brief(res)
    assert res["verdict"] == UNDECIDED, brief(res)
    assert R_STAR_NOT_TRAINED_OUT in res["caveats_not_checked"], res["caveats_not_checked"]
    assert not any("Ein Rang trägt" in c for c in res["caveats_not_checked"]), res["caveats_not_checked"]
    # trained out: the carrying ranks stand, r* is the smallest, and nothing is withdrawn
    ja = run("ja")["main"]
    assert ja["carrying_ranks"] == list(RANKS) and ja["r_star"] == 0 and ja["r_star_unknown"] is False, ja
    assert ja["r_star_unknown_reason"] is None and "carrying_ranks_withdrawn_not_trained_out" not in ja, ja


def test_cap5_pair_with_one_seed_is_judged_without_the_seed_criterion():
    # A bundle without plan whose 5 % pair ran with one seed: the pair is judged from that seed without the seed
    # criterion, and the verdict carries "Kontrolle mit einem Seed" (the rule of section 6 before section 12
    # stopped cutting the pair to one seed; wave 3b R.7 keeps it for bundles without plan)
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
    "caveat/eval_budget_at_105",                  # row 9: "hat A2 ... mehr als 105 %"
])
def test_near_misses_trigger_no_caveat(name):
    res = run(name)
    assert res["main"]["r_star"] == 0, brief(res)
    assert res["notes"] == [], brief(res)
    assert res["verdict"] == JA, brief(res)


def test_eval_budget_caveat_stands_and_leaves_e2_at_most_unclear():
    # section 7, row 9: "Im Auswertungsfenster ist das Budget nicht gleich." when A2 has more than 105 % of A1's
    # active neurons on the evaluation documents; and since wave 3b (R.4, section 5, E2) "erfüllt" needs "A2 hat
    # auf den Auswertungsdokumenten (primäres Fenster) in jedem Seed je Seite höchstens 105 % der aktiven Neuronen
    # von A1; liegt es darüber, ist E2 höchstens unklar."  Planted: 107 % in seed 1, side 1, the clear "Ja"
    # otherwise.  Before wave 3b the caveat stood next to a "Ja".  Without E2 met, M* is empty, so E3 and
    # Kapazität cannot be evaluated (section 5: they read M*).
    res = run("caveat/eval_budget")
    assert res["notes"] == [C_EVAL_BUDGET], brief(res)
    assert_chain_passes(res)
    gap = res["main"]["gap"]
    assert gap["eval_ratio_ok"] is False and gap["eval_budget_used"] is True and gap["M_star"] == [], gap
    assert res["conditions"]["gap"] == UNCLEAR, brief(res)
    assert res["conditions"]["recovery"] == NA and res["conditions"]["beats_capacity"] == NA, brief(res)
    assert FAIL not in res["conditions"].values() and res["verdict"] == UNDECIDED, brief(res)
    # the windows read A2 as well: the same numbers of the evaluation documents, E2 unclear there too
    assert res["variants"]["windows"]["readings"]["windows_late"]["gap"] == UNCLEAR, brief(res)


def test_eval_budget_of_the_other_budget_arms_has_no_caveat_but_bounds_e2_of_their_variants():
    # row 9 names A2 alone; R.4 reads "the reading's budget arm against its cap arm (A2 vs A1; A2c5 vs A1c5;
    # A2dense vs A1)".  A2c5 and A2dense at 108 % in seed 1, side 1 (within their parity on the stream): no
    # caveat, but E2 of "Deckel 5 %" and of "Startpunkt" is at most unclear.  "Deckel 5 %" must repeat the
    # "Ja" of the main analysis (verdict.MUST_PASS_FOR_YES), so the verdict is "nicht entscheidbar"; the
    # unclear E2 of "Startpunkt" contradicts nothing (only a FAIL against a PASS of the main analysis
    # does).  Before wave 3b this was a near miss with the verdict "Ja".
    res = run("caveat/eval_budget_other_arms")
    assert res["notes"] == [], brief(res)
    assert_all_met(res)
    assert res["variants"]["cap5"]["readings"]["cap5"]["gap"] == UNCLEAR, brief(res)
    assert res["variants"]["start"]["readings"]["start"]["gap"] == UNCLEAR, brief(res)
    for variant in ("cap5", "start"):
        assert res["variants"][variant]["details"][variant]["gap"]["eval_ratio_ok"] is False, brief(res)
    assert res["contradictions"] == {} and res["verdict"] == UNDECIDED, brief(res)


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


def test_caveat_20_to_50_stands_when_no_neuron_is_dense_from_50_whatever_the_credit():
    # section 7, row 3 (wave 3b R.5): the caveat also stands when the primary block has dense neurons and the
    # block "dicht ab 50 %" has none, whatever the credit.  The trigger by the credit (the credit from 50 % below
    # half of the dense credit) needs a positive dense credit; planted: the clear "Ja" whose dense neurons carry
    # no credit on either side (E1 rests on the damage), and no neuron dense from 50 %.  Before wave 3b no caveat
    # stood.  One dense neuron from 50 % in one seed and side is a near miss.
    zero_credit = {("A2", "primary"): {"dc": (0.0, 0.0)}}
    b = make_bundle(blocks={**zero_credit, ("A2", "thr50"): {"n_dense": (0, 0)}})
    blocks = b["blocks"]["A2"]
    assert float(blocks["primary"]["dc_num"].sum()) == 0.0 and blocks["primary"]["n_dense"].sum() > 0
    assert blocks["thr50"]["n_dense"].sum() == 0
    res = analyse(b)
    assert res["notes"] == [C_MOSTLY_20_50], brief(res)
    assert res["conditions"]["dauerfeuer"] == PASS, brief(res)
    near = analyse(make_bundle(blocks={**zero_credit, ("A2", "thr50"): {"n_dense_per_seed": [[1, 0], [0, 0], [0, 0]]}}))
    assert near["notes"] == [] and near["conditions"]["dauerfeuer"] == PASS, brief(near)


CREDIT_NOT_CHECKED = ("Vorbehalt nicht prüfbar: Der Credit der dichten Neuronen (primär oder ab 50 %) ist nicht für "
                      "jedes Dokument bekannt.")


def primary_credit_unknown_in_one_document(b):
    """Mutation: the dense credit of A2's primary block unknown (NaN) in document 3 of seed 0, side 0."""
    num = np.array(b["blocks"]["A2"]["primary"]["dc_num"], dtype=np.float64)
    num[0, 0, 3] = np.nan
    b["blocks"]["A2"]["primary"]["dc_num"] = num


@pytest.mark.parametrize("dense_from_50, caveat", [((0, 0), True), ([[1, 0], [0, 0], [0, 0]], False)],
                         ids=["none_dense_from_50", "one_dense_from_50"])
def test_caveat_20_to_50_set_off_by_the_count_needs_no_credit(dense_from_50, caveat):
    # R.5: the count sets the caveat off "whatever the credit", so an unknown credit leaves it checked (section 7,
    # "Für jeden anderen Vorbehalt gilt dasselbe": not checked is only a trigger that no known number sets off;
    # review of wave 3b, R-T2).  The clear "Ja" with the dense credit of the primary block unknown in one document:
    # with no neuron dense from 50 % the caveat stands and nothing about the credit is unchecked; with one neuron
    # dense from 50 % (seed 0, side q) the count does not set it off, and the trigger by the credit is unchecked.
    key = "n_dense" if dense_from_50 == (0, 0) else "n_dense_per_seed"
    res = analyse(make_bundle(blocks={("A2", "thr50"): {key: dense_from_50}}, mutate=primary_credit_unknown_in_one_document))
    assert (res["notes"] == [C_MOSTLY_20_50]) is caveat and (res["notes"] == []) is not caveat, brief(res)
    assert (CREDIT_NOT_CHECKED in res["caveats_not_checked"]) is not caveat, res["caveats_not_checked"]
    assert res["conditions"]["dauerfeuer"] == PASS and res["verdict"] == JA, brief(res)


def test_caveat_20_to_50_is_not_checked_without_the_dense_set_from_50():
    # R.5: "when the primary block has dense neurons and the thr50 block is missing, „Vorbehalt nicht prüfbar:
    # Die dichte Menge ab 50 % fehlt.“"  The variant "dichte Menge nach Schwelle" did not run for that reason.
    note = "Vorbehalt nicht prüfbar: Die dichte Menge ab 50 % fehlt."
    res = analyse(make_bundle(mutate=lambda b: b["blocks"]["A2"].pop("thr50")))
    assert res["notes"] == [] and note in res["caveats_not_checked"], res["caveats_not_checked"]
    assert res["variants"]["dense_by_threshold"]["ran"] is False and res["verdict"] == UNDECIDED, brief(res)
    # without a dense neuron in the primary block the caveat has nothing to concern
    res = analyse(make_bundle(blocks={("A2", "primary"): {"n_dense": (0, 0)}},
                              mutate=lambda b: b["blocks"]["A2"].pop("thr50")))
    assert note not in res["caveats_not_checked"], res["caveats_not_checked"]
    assert run("ja")["caveats_not_checked"] == [C_CUTS_INFERRED]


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


# =========================================================================== section 10: the parts that need the rule code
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


SOURCE = {"KN": 0.0062, "KA": 0.200, "n80": 322.0, "cancellation": 1.60}    # the values the text names (0.60 + 1)


def calibration(**changes) -> dict:
    values = {**SOURCE, "cap_holds": True, "KN_mean_ablation": 1.0, "KA_uniform": 50.0, **changes}
    return gates.calibration_check(values)


# section 7 and section 4 (wave 3b R.2): the notes on the two triggers of the training gap that cannot be checked
GAP_SHRINK_NOT_CHECKED = ("Vorbehalt nicht prüfbar: Die Lücke im Treue-Fehler der Trainings-Batches (geglättet, bei "
                          "75 % und am Ende) fehlt.")
GAP_GROWTH_NOT_CHECKED = ("Auslöser nicht prüfbar: Ob die Lücke im Treue-Fehler der Trainings-Batches im letzten "
                          "Viertel weiter gewachsen ist (A2 holt noch auf), ist unbekannt.")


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
    # als die Hälfte des Werts bei 75 %. Ist die Lücke bei 75 % nicht positiv, entfällt er."  The note on the
    # unchecked caveat is named by its text: since wave 3b the list also holds the unchecked growth trigger
    # of section 4 (cap_end is not given here), so it is no longer the only entry
    b = {} if gap is None else {"training_gap": gap}
    assert endpoints.training_gap_shrinks(b) is shrinks
    assert (GAP_SHRINK_NOT_CHECKED in endpoints.caveats_not_checked(b)) is (shrinks is None)


def test_training_gap_caveat_end_to_end():
    # the clear "Ja" carries a gap of 0.10 at 75 % and 0.09 at the end (A1's error at the end 1.0): no caveat,
    # A2 is not catching up, nothing unchecked but the cuts, which a bundle without a plan cannot show;
    # "caveat/gap_shrinks" has 0.04 at the end
    assert run("ja")["notes"] == [] and run("ja")["caveats_not_checked"] == [C_CUTS_INFERRED]
    assert run("ja")["main"]["training_gap_grows"] is False
    assert run("caveat/gap_shrinks")["notes"] == [C_GAP_SHRINKS]
    # without the numbers both triggers are unchecked (section 7: "Fehlen die protokollierten Werte, ist er
    # nicht geprüft, und der Bericht nennt ihn als ungeprüft"; section 4 likewise for "A2 holt noch auf");
    # an unchecked growth does not withdraw "austrainiert", so the "Ja" stands
    res = analyse(make_bundle(mutate=lambda b: b.pop("training_gap")))
    assert res["notes"] == [] and res["verdict"] == JA, brief(res)
    assert res["main"]["training_gap_grows"] is None and res["main"]["budget_arm_trained_out"] is True
    assert res["caveats_not_checked"] == [C_CUTS_INFERRED, GAP_SHRINK_NOT_CHECKED, GAP_GROWTH_NOT_CHECKED], \
        res["caveats_not_checked"]
    # A1's error at the end alone missing: the shrinking is checked, the growth is not
    res = analyse(make_bundle(mutate=lambda b: b["training_gap"].pop("cap_end")))
    assert res["caveats_not_checked"] == [C_CUTS_INFERRED, GAP_GROWTH_NOT_CHECKED] and res["verdict"] == JA, brief(res)


@pytest.mark.parametrize("gap, grows", [
    ({"gap_75": 0.01, "gap_end": 0.0351, "cap_end": 1.0}, True),     # +0.0251: above 25 % of 0.01 and 2.5 % of 1.0
    ({"gap_75": 0.01, "gap_end": 0.0349, "cap_end": 1.0}, False),    # +0.0249: not above 2.5 % of A1's error
    ({"gap_75": 0.01, "gap_end": 0.0351, "cap_end": 2.0}, False),    # 2.5 % of 2.0 is 0.05
    ({"gap_75": 0.40, "gap_end": 0.501, "cap_end": 1.0}, True),      # +0.101: above 25 % of 0.40
    ({"gap_75": 0.40, "gap_end": 0.499, "cap_end": 1.0}, False),     # +0.099: not above 25 % of 0.40
    ({"gap_75": 0.5, "gap_end": 0.625, "cap_end": 1.0}, False),      # exactly a quarter more is not "mehr als"
    ({"gap_75": 0.0, "gap_end": 0.025, "cap_end": 1.0}, False),      # exactly 2.5 % of A1's error is not "mehr als"
    ({"gap_75": 0.0, "gap_end": 0.0251, "cap_end": 1.0}, True),      # (base 0: the quarter of it holds for any gain)
    ({"gap_75": -0.10, "gap_end": 0.03, "cap_end": 1.0}, True),      # "ein Wert unter null zählt als null"
    ({"gap_75": -0.10, "gap_end": 0.02, "cap_end": 1.0}, False),     # +0.02 over 0 (over -0.10 it would be +0.12)
    ({"gap_75": -0.50, "gap_end": -0.10, "cap_end": 1.0}, False),    # "am Ende positiv"
    ({"gap_75": -0.50, "gap_end": 0.0, "cap_end": 1.0}, False),
    ({"gap_75": 0.10, "gap_end": 0.30}, None),                       # A1's error at the end missing
    ({"gap_75": 0.10, "gap_end": float("nan"), "cap_end": 1.0}, None),
    ({"gap_75": float("inf"), "gap_end": 0.30, "cap_end": 1.0}, None),
    ({"gap_75": 0.10, "gap_end": 0.30, "cap_end": 0.0}, None),       # not a fidelity error (a KL is positive)
    ({"gap_75": 0.10, "gap_end": 0.30, "cap_end": -1.0}, None),
    ({"gap_75": 0.10, "gap_end": True, "cap_end": 1.0}, None),       # not a number
    ({}, None),
    (None, None),
], ids=["abs_above", "abs_below", "abs_scales_with_cap_end", "rel_above", "rel_below", "rel_exactly_a_quarter",
        "abs_exactly_2_5_percent", "abs_just_above_2_5_percent", "negative_base_counts_as_zero",
        "negative_base_not_as_itself", "end_negative", "end_zero", "no_cap_end",
        "nan", "inf", "cap_end_zero", "cap_end_negative", "bool", "empty", "absent"])
def test_training_gap_grows_by_the_two_thresholds_of_section_4(gap, grows):
    # section 4 (wave 3b R.2): "A2 ist auch dann nicht austrainiert, wenn sein Vorsprung vor A1 im letzten Viertel
    # noch deutlich wächst: wenn die geglättete Lücke ... am Ende positiv ist und um mehr als ein Viertel ihres
    # Werts bei 75 % (ein Wert unter null zählt als null) und um mehr als 2,5 % des geglätteten Treue-Fehlers von
    # A1 am Ende über diesem Wert liegt."  GAP_GROW_REL = 0.25, GAP_GROW_ABS = 0.025.
    assert (endpoints.GAP_GROW_REL, endpoints.GAP_GROW_ABS) == (0.25, 0.025)
    b = {} if gap is None else {"training_gap": gap}
    assert endpoints.training_gap_grows(b) is grows
    assert (GAP_GROWTH_NOT_CHECKED in endpoints.caveats_not_checked(b)) is (grows is None)


def test_a2_whose_lead_still_grows_is_not_trained_out():
    # The clear "Ja", but the gap grows from 0.10 at 75 % to 0.14 at the end (+0.04: above 0.025 and above 2.5 %
    # of A1's error 1.0): A2 is not trained out (section 4, R.2), whatever its objective, so E3 and Kapazität
    # cannot be met and r* is unknown (R.1): "nicht entscheidbar".  The same at +0.02 is no growth: "Ja".
    res = analyse(make_bundle(mutate=setitem("training_gap", "gap_end", 0.14)))
    assert res["main"]["training_gap_grows"] is True and res["main"]["budget_arm_trained_out"] is False, brief(res)
    assert res["main"]["fulfilments_withdrawn_not_trained_out"] == ["recovery", "beats_capacity"], brief(res)
    assert res["conditions"]["recovery"] == UNCLEAR and res["conditions"]["beats_capacity"] == UNCLEAR, brief(res)
    assert res["main"]["r_star"] is None and res["verdict"] == UNDECIDED, brief(res)
    assert res["contradictions"] == {} and res["notes"] == [], brief(res)
    # the trigger concerns the design's budget arm A2: A2c5 and A2dense are judged by their objectives alone
    for variant in ("cap5", "start"):
        assert res["variants"][variant]["details"][variant]["budget_arm_trained_out"] is True, brief(res)
    near = analyse(make_bundle(mutate=setitem("training_gap", "gap_end", 0.12)))
    assert near["main"]["training_gap_grows"] is False and near["verdict"] == JA, brief(near)



def none_held_arms() -> list[dict]:
    """A calibration pilot in which the cap holds at no setting: one dense neuron everywhere, except
    at the centre (1.0, 10.0), which misses rule 1 only by its share over the cap (2 %).  By rule 4
    the centre is the next-best setting ("die wenigsten dichten Neuronen"); it lies inside the grid,
    so nothing is extended and the choice is final once every setting has delivered."""
    arms = cap_arms(n_dense=1)
    for a in arms:
        if (a["lr_factor"], a["coef"]) == (1.0, 10.0):
            a.update(n_dense=0, frac_over=0.02)
    return arms


def test_calibration_reports_whether_the_cap_held_in_its_pilot_and_is_not_decided_by_it():
    # section 10, Kalibrierung (wave 3b P1.4, which changes the rule this test held before): "Hält der Deckel im
    # Pilot der Kalibrierung bei keiner Einstellung (nach der Erweiterung), läuft Arm 1 trotzdem, mit der
    # nächstbesten Einstellung."  Whether the pilot's cap held is reported (``pilot_cap_held``, no longer a check)
    # and does not decide; until the run of Arm 1 has values the calibration is pending.  The pilot without a
    # holding setting has a next-best one (wave 3c G.1: without one the calibration has failed, see
    # test_calibration_is_pending_while_the_choice_of_its_pilot_is_not_final; before G.1 this test chose without
    # the nearness key, so its pilot had no next-best setting)
    held = gates.choose_setting(cap_arms({(1.0, 10.0): 1.0}), holds=gates.cap_holds, nearness=gates.cap_nearness)
    none_held = gates.choose_setting(none_held_arms(), holds=gates.cap_holds, nearness=gates.cap_nearness)
    assert held["chosen"] is not None and none_held["chosen"] is None and none_held["final"] is True
    assert (none_held["nearest"]["lr_factor"], none_held["nearest"]["coef"]) == (1.0, 10.0), none_held
    values = {**SOURCE, "cap_holds": True, "KN_mean_ablation": 1.0, "KA_uniform": 50.0}
    for pilot, was_held in ((held, True), (none_held, False)):
        out = gates.calibration_check(values, pilot)
        assert out["passed"] is True and out["pilot_cap_held"] is was_held, out
        assert "pilot_cap_held" not in out["checks"] and out["pending"] == [], out
    # without the values of the run there is no calibration to judge yet: pending, read by the chain as not passed
    for pilot, setting in ((none_held, "nächstbesten"), (held, "gewählten")):
        out = gates.calibration_check(None, pilot)
        assert out["passed"] is None and out["pending"] == [f"Kalibrierungslauf mit der {setting} Einstellung fehlt"], out
        assert chain_state("calibration", setitem("chain", "calibration", out)) == NA


def test_calibration_is_pending_while_the_choice_of_its_pilot_is_not_final():
    # section 10: "Gewählt wird nach den Regeln 1 und 4 ... Dann folgt ein Lauf von Arm 1 mit der gewählten
    # Einstellung"; rule 4: "solange eine Einstellung des Rasters nicht geliefert hat, ist keine Wahl
    # endgültig" and "Erweitert ist das Raster erst, wenn jede Einstellung der neuen Zeile oder Spalte gelaufen
    # ist; vorher ist keine Wahl endgültig."  Before the choice is final the calibration is neither passed
    # nor failed.
    values = {**SOURCE, "cap_holds": True, "KN_mean_ablation": 1.0, "KA_uniform": 50.0}
    # (a) one setting of the pilot has not delivered and the cap holds at none of the others: that is not
    # yet "Hält der Deckel im Pilot bei keiner Einstellung"
    arms = [a for a in none_held_arms() if (a["lr_factor"], a["coef"]) != (1.0, 10.0)]
    pilot = gates.choose_setting(arms, holds=gates.cap_holds, nearness=gates.cap_nearness)
    assert pilot["chosen"] is None and pilot["final"] is False and len(pilot["missing"]) == 1
    out = gates.calibration_check(None, pilot)
    assert out["passed"] is None and out["pending"], out
    # ... once it has delivered without holding, the choice is final and Arm 1 runs with the nearest setting
    # (wave 3b P1.4; before, the calibration had failed here): pending until that run has values
    pilot = gates.choose_setting(none_held_arms(), holds=gates.cap_holds, nearness=gates.cap_nearness)
    out = gates.calibration_check(None, pilot)
    assert out["passed"] is None and out["pending"] == ["Kalibrierungslauf mit der nächstbesten Einstellung fehlt"], out
    # ... but a final pilot with neither a chosen nor a next-best setting (here: no nearness key is known, as
    # when every setting diverged) cannot run Arm 1, and the calibration has failed (wave 3c G.1, which changes
    # the rule this test held before: until then such a pilot was taken for "nächstbeste Einstellung fehlt").
    # The chain reads it as failed, and the verdict is "nicht entscheidbar"
    pilot = gates.choose_setting(cap_arms(n_dense=1), holds=gates.cap_holds)
    assert (pilot["final"], pilot["chosen"], pilot["nearest"]) == (True, None, None), pilot
    out = gates.calibration_check(None, pilot)
    assert (out["passed"], out["pending"], out["problems"]) == (False, [], [gates.NO_CALIBRATION_SETTING]), out
    assert chain_state("calibration", setitem("chain", "calibration", out)) == FAIL
    res = analyse(make_bundle(mutate=setitem("chain", "calibration", out)))
    assert res["chain"]["calibration"] == FAIL and res["verdict"] == UNDECIDED, brief(res)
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


# =========================================================================== section 13: the switches of the rule
# Section 13: "Ohne Entscheidung gilt die Vorgabe. ... Jede Alternative ist im festgeschriebenen Code
# umgesetzt und getestet: ... die Punkte der Entscheidungsregel als Schalter im Abschnitt `rule` der
# Konfiguration (Name in Klammern)".  ``endpoints.analyse(..., rule=...)`` (wave 3b R.8); every other test
# of these modules runs the defaults.  Each alternative has planted scenarios with a known verdict, in both
# directions where it can move the verdict both ways.
RULE_ALTERNATIVES = {"seed_criterion": "vorzeichen_t", "sesoi": "wortlaut", "uncovered_blocks": "vorbehalt",
                     "block_path": "bedingung", "negative_gap_lock": "jeder_seed"}
C_UNCOVERED = ("Blöcke ohne Vergleichsmenge tragen bis zu {credit} % des dichten Credits und bis zu {damage} % des "
               "Schadens S_KA(nichts) (Abschnitt 13, Nachbarn ohne Vergleich).")
UNCOVERED_NOT_CHECKED = ("Vorbehalt nicht prüfbar: Der Anteil der Blöcke ohne Vergleichsmenge am dichten Credit oder "
                         "am Schaden S_KA(nichts) ist nicht für jeden Seed mit Block bekannt.")


@functools.lru_cache(maxsize=None)
def run_rule(name: str, key: str | None) -> dict:
    """The analysis of a named scenario with the switch ``key`` at its alternative and every other switch
    at its default; ``key`` None: the defaults (computed once per test session; do not mutate)."""
    if key is None:
        return run(name)
    return endpoints.analyse(SCENARIOS[name](), reps=4000, reps_median=500, rule={key: RULE_ALTERNATIVES[key]})


def assert_rule(res: dict, key: str | None):
    """The result names the rule it was analysed under, every switch included."""
    assert res["rule"] == {**endpoints.RULE_DEFAULTS, **({} if key is None else {key: RULE_ALTERNATIVES[key]})}


# seed criterion: every arm of the main grid but the 5 % pair and LIN moves by -0.5, 0 and +0.5 of KL(A1) in
# the seeds 0, 1 and 2, a seed effect the arms of a seed share.  Gap (0.4), recovery (0.32) and the lead of
# the path arms over their controls (0.28) are then the same in every seed but below the pooled standard
# deviation over the seeds within the two series (about 0.5): "Wortlaut des Auftrags" fails, "Vorzeichen
# und gepaarter t-Test" holds
SEED_SHIFT = (-0.5, 0.0, 0.5)
scenario("rule/seeds_move_together", lambda: make_bundle(levels={
    a: [LEVELS[a] + d for d in SEED_SHIFT] for a in ("A1", "A2", "A2dense", *PATH.values(), *CTRL.values())}))
# ... and the training objective in the refutation of the gap: A2 (and A2dense) end 0.1 above A1 in every
# seed, the seeds' objectives 0.5 apart
scenario("rule/objective_moves_with_the_seed", lambda: make_nein(objectives={"A1": [0.5, 1.0, 1.5],
                                                                             "A2": [0.6, 1.1, 1.6]}))
# smallest relevant effect: a gap of 5 % (l_m = 0.05, in every budget arm), the path arms recovering 80 %
# of it and leading their controls by 70 % of it
scenario("rule/gap_of_5_percent", lambda: make_bundle(levels={
    "A2": 0.95, "A2dense": 0.95, "A2c5": 1.14, **{a: 0.96 for a in PATH.values()}, **{a: 0.995 for a in CTRL.values()}}))
# ... a lead of the path arms over their controls of 5 % of the gap (d_m(r) = 0.05; the gap as planted)
scenario("rule/lead_of_5_percent", lambda: make_bundle(levels={a: 0.70 for a in CTRL.values()}))
# ... a gap below 10 % in every seed whose sign differs between the seeds (A2 at 0.95, 0.95 and 1.01 of its
# cap arm in every budget arm) and a lead below 10 % of the gap whose sign differs (controls at 0.70, 0.70
# and 0.67 against the path arms' 0.68): neither is above the seed noise
MIXED_GAP = (0.95, 0.95, 1.01)
scenario("rule/small_gap_of_mixed_sign", lambda: make_nein(levels={
    "A2": list(MIXED_GAP), "A2dense": list(MIXED_GAP), "A2c5": [1.2 * x for x in MIXED_GAP]}))
scenario("rule/small_lead_of_mixed_sign", lambda: make_bundle(levels={a: [0.70, 0.70, 0.67] for a in CTRL.values()}))
# the lock "L_m < 0 belegt": KN of A2 5 % above A1 in the seeds 0 and 1 and 1 % below it in seed 2 (L_KN < 0
# established over the seeds, not in every seed), in the clear "Ja" and in the clear "Nein"; and 5, 5 and
# 3 % above it (in every seed)
scenario("rule/kn_of_a2_above_a1_in_two_seeds", lambda: make_bundle(levels={("A2", "KN"): [1.05, 1.05, 0.99]}))
scenario("rule/nein_kn_of_a2_above_a1_in_two_seeds", lambda: make_nein(levels={("A2", "KN"): [1.05, 1.05, 0.99]}))
scenario("rule/kn_of_a2_above_a1_in_every_seed", lambda: make_bundle(levels={("A2", "KN"): [1.05, 1.05, 1.03]}))


def uncovered(credit, damage):
    """Mutation: the shares of the blocks without comparison set per seed of A2 (section 6, "Nachbarn"):
    of the dense credit (``uncovered_share``) and of the damage S_KA(nichts) (``uncovered_damage_share``)."""
    def mutate(b):
        b["neighbors"]["uncovered_share"] = np.array(credit, dtype=np.float64)
        b["neighbors"]["uncovered_damage_share"] = np.array(damage, dtype=np.float64)
    return mutate


NO_BLOCK_IN_SEED_2 = {("A2", "primary"): {"n_dense_per_seed": [[6, 5], [6, 5], [0, 0]]}}
# blocks without comparison set, per seed: more than half of the dense credit (seed 1) ...
scenario("rule/uncovered_credit_60", lambda: make_bundle(mutate=uncovered([0.1, 0.6, 0.2], [0.0, 0.1, 0.35])))
# ... more than half of the damage, without credit ...
scenario("rule/uncovered_damage_55", lambda: make_bundle(mutate=uncovered([0.0, 0.0, 0.0], [0.2, 0.55, 0.1])))
# ... exactly half of both (not "mehr als die Hälfte") ...
scenario("rule/uncovered_half", lambda: make_bundle(mutate=uncovered([0.5, 0.3, 0.0], [0.2, 0.5, 0.1])))
# ... shares whose percentages are not whole (30.1 % and 0.4 %) ...
scenario("rule/uncovered_not_whole_percent", lambda: make_bundle(mutate=uncovered([0.301, 0.2, 0.0], [0.004, 0.001, 0.0])))
# ... shares whose percentages are whole, but just above it in binary floating point (100 * 0.28 =
# 28.000000000000004, 100 * 0.07 = 7.000000000000001) ...
scenario("rule/uncovered_whole_percent", lambda: make_bundle(mutate=uncovered([0.28, 0.14, 0.0], [0.07, 0.0, 0.0])))
# ... 90 % of both in seed 2, which has no dense block ...
scenario("rule/uncovered_in_a_seed_without_block", lambda: make_bundle(
    blocks=NO_BLOCK_IN_SEED_2, mutate=uncovered([0.2, 0.1, 0.9], [0.05, 0.3, 0.9])))
# ... and the share of the damage unknown in seed 1
scenario("rule/uncovered_damage_unknown", lambda: make_bundle(mutate=uncovered([0.2, 0.1, 0.0], [0.2, np.nan, 0.1])))


def f_sums_exact(key, f: float, n: int = N_SUB) -> dict:
    """Per-document sums whose F is ``f`` up to the rounding of one product (exactly 0.5 for f = 0.5, as the
    sum of the halved squares is the halved sum and sqrt(fl(s * s)) = s): xx = yy = a^2, xy = f a^2."""
    a = 1 + 0.1 * _rng("f_exact", *key).standard_normal(n)
    return {"xy": f * a * a, "xx": a * a, "yy": a * a}


def block_vs_path_in_seed(seed: int, sums: dict):
    """Mutation: the sums of F between the block and the path of rank 0 (r* of the clear "Ja") in ``seed``."""
    def mutate(b):
        b["subspace"]["block_vs_path"][0][seed] = sums
    return mutate


# block and path: F between the block and the path of r* in seed 1 exactly 0.5, just below it, unknown; and
# 0.4 in seed 2, which has no dense block
scenario("rule/block_vs_path_at_half", lambda: make_bundle(
    mutate=block_vs_path_in_seed(1, f_sums_exact(("bvp", 1), 0.5))))
scenario("rule/block_vs_path_just_below_half", lambda: make_bundle(
    mutate=block_vs_path_in_seed(1, f_sums_exact(("bvp", 1), 0.5 * (1 - 1e-12)))))
scenario("rule/block_vs_path_unknown", lambda: make_bundle(
    mutate=block_vs_path_in_seed(1, {**f_sums_exact(("bvp", 1), 0.9), "xy": np.full(N_SUB, np.nan)})))
scenario("rule/block_vs_path_low_in_a_seed_without_block", lambda: make_bundle(
    blocks=NO_BLOCK_IN_SEED_2, f={"block_vs_path": {0: 0.9, 1: 0.9, 2: 0.4}}))
# ... and r* unknown: A2's objective above A1's in every seed (A2 is not trained out, section 4)
scenario("rule/a2_not_trained_out", lambda: make_bundle(objectives={"A2": 1.2}))


def test_rule_has_the_five_switches_of_section_13_with_the_default_first():
    # section 13, the rows with a name in brackets: "Seed-Kriterium" (seed_criterion: vorzeichen_t), "Kleinster
    # relevanter Effekt" (sesoi: wortlaut), "Nachbarn ohne Vergleich" (uncovered_blocks: vorbehalt), "Block und
    # Pfad" (block_path: bedingung), "Sperre L_m < 0 belegt" (negative_gap_lock: jeder_seed)
    assert {k: v[1] for k, v in endpoints.RULE_VALUES.items()} == RULE_ALTERNATIVES
    assert endpoints.RULE_DEFAULTS == {"seed_criterion": "wortlaut_plus", "sesoi": "an", "uncovered_blocks": "nicht_erfuellt",
                                       "block_path": "vorbehalt", "negative_gap_lock": "belegt"}
    assert all(len(v) == 2 for v in endpoints.RULE_VALUES.values())
    # "Ohne Entscheidung gilt die Vorgabe": None and every missing key take the default
    rule = endpoints.normalise_rule(None)
    assert rule == endpoints.RULE_DEFAULTS and rule is not endpoints.RULE_DEFAULTS
    rule["sesoi"] = "wortlaut"
    assert endpoints.RULE_DEFAULTS["sesoi"] == "an"
    assert endpoints.normalise_rule({}) == endpoints.RULE_DEFAULTS
    assert endpoints.normalise_rule({"sesoi": "wortlaut"}) == {**endpoints.RULE_DEFAULTS, "sesoi": "wortlaut"}
    assert endpoints.normalise_rule(dict(RULE_ALTERNATIVES)) == RULE_ALTERNATIVES


@pytest.mark.parametrize("rule, message", [
    (["an"], r"rule must be a dict with keys among \['seed_criterion', 'sesoi', 'uncovered_blocks', 'block_path', "
             r"'negative_gap_lock'\], not list"),
    ({"sesoi_rows": "an"}, r"rule: unknown key\(s\) \['sesoi_rows'\]"),
    ({"sesoi": "aus"}, r"rule\['sesoi'\] must be one of \['an', 'wortlaut'\] .*, not 'aus'"),
    ({"block_path": True}, r"rule\['block_path'\] must be one of \['vorbehalt', 'bedingung'\] .*, not True"),
    ({"seed_criterion": None}, r"rule\['seed_criterion'\] must be one of \['wortlaut_plus', 'vorzeichen_t'\] .*, not None"),
    ({"negative_gap_lock": "jeder seed"}, r"rule\['negative_gap_lock'\] must be one of \['belegt', 'jeder_seed'\]"),
], ids=["not_a_dict", "unknown_key", "unknown_value", "not_a_string", "none", "misspelt"])
def test_rule_with_an_unknown_switch_or_value_raises_and_names_the_allowed_ones(rule, message):
    with pytest.raises(ValueError, match=message):
        endpoints.normalise_rule(rule)
    # the analysis refuses it before it reads the bundle, and so does prepare
    with pytest.raises(ValueError, match=message):
        endpoints.analyse({}, reps=10, reps_median=10, rule=rule)
    with pytest.raises(ValueError, match=message):
        endpoints.prepare(make_bundle(), rule)


def test_rule_of_the_analysis_is_in_its_result_and_in_the_prepared_bundle():
    # the result names the rule it was analysed under, every switch included (the report prints it)
    assert_rule(run("ja"), None)
    assert_rule(run_rule("rule/seeds_move_together", "seed_criterion"), "seed_criterion")
    # prepare keeps the normalised rule under endpoints.RULE, whatever the input holds there: a bundle cannot
    # switch the rule by a key of its own
    raw = make_bundle()
    raw[endpoints.RULE] = dict(RULE_ALTERNATIVES)
    prepared = endpoints.prepare(raw)
    assert prepared[endpoints.RULE] == endpoints.RULE_DEFAULTS
    alternative = endpoints.prepare(make_bundle(), {"seed_criterion": "vorzeichen_t"})
    assert alternative[endpoints.RULE] == {**endpoints.RULE_DEFAULTS, "seed_criterion": "vorzeichen_t"}
    # a prepared bundle again: itself without a rule, a shallow copy with another rule, the input unchanged
    assert endpoints.prepare(prepared) is prepared
    assert endpoints.prepare(prepared, {}) is prepared
    other = endpoints.prepare(prepared, {"block_path": "bedingung"})
    assert other is not prepared and other[endpoints.RULE] == {**endpoints.RULE_DEFAULTS, "block_path": "bedingung"}
    assert prepared[endpoints.RULE] == endpoints.RULE_DEFAULTS and other["arms"] is prepared["arms"]


def test_rule_none_analyses_with_the_defaults_also_a_bundle_prepared_with_another_rule():
    # analyse(rule=None) is the default ("Ohne Entscheidung gilt die Vorgabe"), whatever rule prepare left in
    # the bundle; the planted scenario turns from "nicht entscheidbar" into "Ja" only under the alternative
    prepared = endpoints.prepare(SCENARIOS["rule/seeds_move_together"](), {"seed_criterion": "vorzeichen_t"})
    res = endpoints.analyse(prepared, reps=4000, reps_median=500)
    assert_rule(res, None)
    assert res["verdict"] == UNDECIDED and res["verdict"] == run("rule/seeds_move_together")["verdict"], brief(res)
    res = endpoints.analyse(prepared, reps=4000, reps_median=500, rule={"seed_criterion": "vorzeichen_t"})
    assert_rule(res, "seed_criterion")
    assert res["verdict"] == JA, brief(res)


def test_seed_criterion_vorzeichen_t_lets_a_difference_below_the_seed_spread_count():
    # section 13, "Seed-Kriterium": "nur Vorzeichen und gepaarter t-Test (`seed_criterion: vorzeichen_t`),
    # überall, wo das Seed-Kriterium gilt"; section 4: "Seed-Kriterium: Die Differenz der Seed-Mittel ist
    # größer als die gepoolte Standardabweichung über Seeds innerhalb beider Reihen", plus sign and paired t.
    # By hand from the bundle: gap, recovery and the lead over the control have the same sign in every seed
    # and pass the paired t-test, but stay below the pooled standard deviation within the series.
    from dauerfeuer import stats
    name = "rule/seeds_move_together"
    b = bundle_of(name)
    for m in MEASURES:
        a1, a2 = seed_means(b, "A1", m), seed_means(b, "A2", m)
        for x, y in ((a1, a2), (0.5 * (a1 + a2), seed_means(b, "A3", m)), (seed_means(b, "K0", m), seed_means(b, "A3", m))):
            assert abs((x - y).mean()) < 0.85 * pooled_sd(x, y)
            assert np.all(x > y)
            wortlaut, vorzeichen = stats.seed_criterion(x, y), stats.seed_criterion(x, y, mode="vorzeichen_t")
            assert (wortlaut["exceeds_within_sd"], wortlaut["paired_t"], wortlaut["met"]) == (False, True, False)
            assert (vorzeichen["exceeds_within_sd"], vorzeichen["paired_t"], vorzeichen["met"]) == (False, True, True)
    # the default: no measure in M*, so E2 is unclear and E3 and Kapazität cannot be evaluated
    res = run_rule(name, None)
    assert_rule(res, None)
    assert res["main"]["gap"]["M_star"] == [] and res["conditions"]["gap"] == UNCLEAR, brief(res)
    assert res["conditions"]["recovery"] == NA and res["conditions"]["beats_capacity"] == NA, brief(res)
    assert res["verdict"] == UNDECIDED and res["notes"] == [], brief(res)
    # the alternative: every condition met, a "Ja" without caveat
    res = run_rule(name, "seed_criterion")
    assert_rule(res, "seed_criterion")
    assert sorted(res["main"]["gap"]["M_star"]) == ["KA", "KN"] and res["main"]["r_star"] == 0, brief(res)
    assert_all_met(res)
    assert res["verdict"] == JA and res["notes"] == [] and res["contradictions"] == {}, brief(res)


def test_seed_criterion_vorzeichen_t_also_judges_whether_a2_is_trained_out():
    # section 4: "A2 ist nicht austrainiert, wenn sein Trainingsziel auf den zurückgehaltenen Dokumenten über
    # dem von A1 liegt und das Seed-Kriterium erfüllt ist"; "ein Arm, der nicht austrainiert ist, widerlegt
    # nichts".  A2 ends 0.1 above A1 in every seed, the seeds 0.5 apart: by the default that is within the
    # seed spread and the clear "Nein" stands; by the alternative A2 is not trained out and refutes nothing.
    name = "rule/objective_moves_with_the_seed"
    b = bundle_of(name)
    a1, a2 = b["arms"]["A1"]["objective"], b["arms"]["A2"]["objective"]
    assert np.all(a2 > a1) and (a2 - a1).mean() < 0.25 * pooled_sd(a1, a2)
    res = run_rule(name, None)
    assert res["main"]["budget_arm_trained_out"] is True, brief(res)
    assert_nein_rests_on(res, "gap")
    res = run_rule(name, "seed_criterion")
    assert_rule(res, "seed_criterion")
    assert res["main"]["budget_arm_trained_out"] is False, brief(res)
    assert res["conditions"]["gap"] == UNCLEAR and res["verdict"] == UNDECIDED, brief(res)
    # A2dense has A2's objective: not trained out either, so the start variant refutes nothing
    assert res["variants"]["start"]["readings"]["start"]["gap"] == UNCLEAR, brief(res)


def test_sesoi_wortlaut_counts_an_established_gap_below_10_percent():
    # section 13, "Kleinster relevanter Effekt": default "Eine belegte Lücke unter 10 % ist ein Nein"; the
    # alternative "Jede Lücke über dem Seed-Rauschen zählt. In E2 und Kapazität entfällt dann „≥ 0,10" in der
    # Zeile „erfüllt"".  l_m = 0.05 by hand, established, above the seed noise.
    name = "rule/gap_of_5_percent"
    b = bundle_of(name)
    for m in MEASURES:
        a1, a2 = seed_means(b, "A1", m), seed_means(b, "A2", m)
        assert (a1 - a2) / a1 == pytest.approx([0.05] * 3, abs=0.002)
        assert (a1 - a2).mean() > pooled_sd(a1, a2)
    res = run_rule(name, None)
    assert res["conditions"]["gap"] == FAIL, brief(res)
    assert_nein_rests_on(res, "gap")
    res = run_rule(name, "sesoi")
    assert_rule(res, "sesoi")
    assert sorted(res["main"]["gap"]["M_star"]) == ["KA", "KN"], brief(res)
    assert_all_met(res)
    assert res["verdict"] == JA and res["notes"] == [], brief(res)


def test_sesoi_wortlaut_counts_an_established_lead_below_10_percent_of_the_gap():
    # the same for "Kapazität": d_m(r) = 0.05 in every seed for every rank (controls at 0.70, path arms at 0.68,
    # gap 0.4); by default "d_m(r) < 0,10 belegt" refutes it, by the alternative the lead counts
    name = "rule/lead_of_5_percent"
    b = bundle_of(name)
    for m in MEASURES:
        gap = seed_means(b, "A1", m) - seed_means(b, "A2", m)
        for r in RANKS:
            # 0.02 between two arms with 1 % noise per document each: within 0.005 of 0.05
            assert (seed_means(b, CTRL[r], m) - seed_means(b, PATH[r], m)) / gap == pytest.approx([0.05] * 3, abs=0.005)
    res = run_rule(name, None)
    assert res["conditions"]["recovery"] == PASS and res["conditions"]["beats_capacity"] == FAIL, brief(res)
    assert_nein_rests_on(res, "beats_capacity")
    res = run_rule(name, "sesoi")
    assert_rule(res, "sesoi")
    assert_all_met(res)
    assert res["verdict"] == JA and res["notes"] == [], brief(res)


@pytest.mark.parametrize("name, condition", [("rule/small_gap_of_mixed_sign", "gap"),
                                             ("rule/small_lead_of_mixed_sign", "beats_capacity")])
def test_sesoi_wortlaut_keeps_the_refutation_where_erfuellt_does_not_hold(name, condition):
    # "... und „widerlegt" verlangt zusätzlich, dass die Zeile „erfüllt" nicht gilt": a gap (a lead) below
    # 10 % whose sign differs between the seeds is not above the seed noise, so it is refuted under both rules
    b = bundle_of(name)
    for m in MEASURES:
        gap = seed_means(b, "A1", m) - seed_means(b, "A2", m)
        if condition == "gap":
            l = gap / seed_means(b, "A1", m)
        else:
            l = (seed_means(b, "K0", m) - seed_means(b, "A3", m)) / gap
        assert np.all(l < 0.10) and np.any(l > 0) and np.any(l < 0)
    for key in (None, "sesoi"):
        res = run_rule(name, key)
        assert_rule(res, key)
        assert res["conditions"][condition] == FAIL, brief(res)
        assert_nein_rests_on(res, condition)


@pytest.mark.parametrize("name, default, alternative, m_star", [
    # L_KN < 0 established, but in seed 2 KN of A2 lies below A1: the lock holds only by default
    ("rule/kn_of_a2_above_a1_in_two_seeds", UNDECIDED, JA, ["KA"]),
    # the same in the clear "Nein": by default E2 is neither met nor refuted, by the alternative refuted
    ("rule/nein_kn_of_a2_above_a1_in_two_seeds", UNDECIDED, NEIN, []),
    # L_KN < 0 in every seed: the lock holds by both
    ("rule/kn_of_a2_above_a1_in_every_seed", UNDECIDED, UNDECIDED, []),
], ids=["ja_unlocked", "nein_unlocked", "locked_by_both"])
def test_negative_gap_lock_jeder_seed_needs_l_below_zero_in_every_seed(name, default, alternative, m_star):
    # section 13, "Sperre „L_m < 0 belegt"": default "E2 ist weder erfüllt noch widerlegt, solange für ein Maß
    # L_m < 0 belegt ist"; alternative "Die Sperre greift nur, wenn L_m < 0 zusätzlich in jedem Seed als
    # Punktschätzung gilt (`negative_gap_lock: jeder_seed`)"
    b = bundle_of(name)
    kn = seed_means(b, "A1", "KN") - seed_means(b, "A2", "KN")
    assert kn.mean() < 0 and bool(np.all(kn < 0)) is (alternative == default)
    res = run_rule(name, None)
    assert res["main"]["gap"]["negative_gap_established"] == ["KN"], brief(res)
    assert res["conditions"]["gap"] == UNCLEAR and res["verdict"] == default, brief(res)
    res = run_rule(name, "negative_gap_lock")
    assert_rule(res, "negative_gap_lock")
    locked = alternative == default
    assert res["main"]["gap"]["negative_gap_established"] == (["KN"] if locked else []), brief(res)
    assert res["main"]["gap"]["M_star"] == m_star, brief(res)
    assert res["conditions"]["gap"] == {JA: PASS, NEIN: FAIL, UNDECIDED: UNCLEAR}[alternative], brief(res)
    assert res["verdict"] == alternative, brief(res)
    if alternative == JA:
        assert_all_met(res)
    if alternative == NEIN:
        assert_nein_rests_on(res, "gap")


@pytest.mark.parametrize("name, reason, credit, damage", [
    ("rule/uncovered_credit_60", "blocks with more than half of the dense credit have no comparison set", 60, 35),
    ("rule/uncovered_damage_55", "blocks without comparison set carry more than half of the damage S_KA(nichts)", 0, 55),
    ("rule/uncovered_half", None, 50, 50),                       # "mehr als die Hälfte": half is testable
    ("rule/uncovered_not_whole_percent", None, 31, 1),           # "bis zu": rounded up to a whole percent
    ("rule/uncovered_whole_percent", None, 28, 7),               # ... and 28 % stays 28 %
    ("ja", None, None, None),                                     # no share above 0: no caveat
], ids=["credit_60", "damage_55", "half", "not_whole_percent", "whole_percent", "none"])
def test_uncovered_blocks_vorbehalt_drops_condition_c_and_states_the_largest_share(name, reason, credit, damage):
    # section 13, "Nachbarn ohne Vergleich": default "Ist die Spezifität nicht prüfbar, ist E4 nicht erfüllt"
    # (section 6, condition (c): "Tragen Blöcke ohne Vergleichsmenge mehr als die Hälfte des dichten Credits
    # oder des Schadens S_KA(nichts), ist die Spezifität nicht prüfbar"); alternative "Bedingung (c) unter
    # Nachbarn entfällt ... Der größte Anteil solcher Blöcke am dichten Credit und am Schaden S_KA(nichts) über
    # die Seeds mit Block steht als Vorbehalt neben dem Urteil."
    res = run_rule(name, None)
    nb = res["main"]["few_components"]["neighbors"]
    if reason is None:
        assert nb["testable"] is True and nb["specific"] is True, nb
        assert res["verdict"] == JA and res["notes"] == [], brief(res)
    else:
        assert nb["testable"] is False and nb["specific"] is None and nb["reason"] == reason, nb
        assert res["conditions"]["few_components"] in UNKLAR and res["verdict"] == UNDECIDED, brief(res)
    res = run_rule(name, "uncovered_blocks")
    assert_rule(res, "uncovered_blocks")
    nb = res["main"]["few_components"]["neighbors"]
    assert nb["testable"] is True and nb["specific"] is True, nb
    assert_all_met(res)
    assert res["verdict"] == JA, brief(res)
    assert res["notes"] == ([] if credit is None else [C_UNCOVERED.format(credit=credit, damage=damage)]), brief(res)
    assert UNCOVERED_NOT_CHECKED not in res["caveats_not_checked"]


def test_uncovered_blocks_vorbehalt_reads_the_shares_of_the_seeds_with_block_only():
    # "über die Seeds mit Block": seed 2 has no dense block, its 90 % neither block the specificity (default)
    # nor enter the caveat (alternative, 20 % and 30 % from the seeds 0 and 1)
    name = "rule/uncovered_in_a_seed_without_block"
    default, alternative = run_rule(name, None), run_rule(name, "uncovered_blocks")
    for res in (default, alternative):
        nb = res["main"]["few_components"]["neighbors"]
        assert nb["testable"] is True and nb["specific"] is True, nb
    assert not any(n.startswith("Blöcke ohne Vergleichsmenge") for n in default["notes"]), brief(default)
    assert C_UNCOVERED.format(credit=20, damage=30) in alternative["notes"], brief(alternative)
    # section 5, E1 "erfüllt": "A2 hat in jedem Seed ein dichtes Neuron": neither rule gives more than that
    assert default["verdict"] == alternative["verdict"] == UNDECIDED, brief(alternative)


def test_uncovered_blocks_vorbehalt_still_needs_both_shares():
    # "... fehlende Angaben machen die Spezifität weiter unprüfbar": the share of the damage is unknown in
    # seed 1, which has a block.  By the alternative the caveat cannot be checked either.
    name = "rule/uncovered_damage_unknown"
    for key in (None, "uncovered_blocks"):
        res = run_rule(name, key)
        nb = res["main"]["few_components"]["neighbors"]
        assert nb["testable"] is False and nb["reason"] == "the share of the damage without comparison set is missing", nb
        assert res["conditions"]["few_components"] in UNKLAR and res["verdict"] == UNDECIDED, brief(res)
        assert not any(n.startswith("Blöcke ohne Vergleichsmenge") for n in res["notes"]), brief(res)
        assert (UNCOVERED_NOT_CHECKED in res["caveats_not_checked"]) is (key is not None), res["caveats_not_checked"]


@pytest.mark.parametrize("name, value, met", [
    ("caveat/block_vs_path", None, False),                       # F about 0.3 in seed 1
    ("rule/block_vs_path_just_below_half", 0.5 * (1 - 1e-12), False),
    ("rule/block_vs_path_at_half", 0.5, True),                    # "bei mindestens 0,5"
    ("rule/block_vs_path_unknown", float("nan"), False),
], ids=["low", "just_below_half", "at_half", "unknown"])
def test_block_path_bedingung_needs_f_of_at_least_half_in_every_seed_with_block(name, value, met):
    # section 13, "Block und Pfad": default "F zwischen Block und Pfad ist ein Vorbehalt"; alternative "Teil der
    # Bedingung (`block_path: bedingung`): Unterraum ist nur erfüllt, wenn F zwischen dem Block und dem Pfad
    # des Arms mit Rang r* in jedem Seed mit Block als Punktschätzung bei mindestens 0,5 liegt; sonst ... ist
    # Unterraum unklar. Der Vorbehalt bleibt."  Seeds 0 and 2 at about 0.9.
    default, alternative = run_rule(name, None), run_rule(name, "block_path")
    assert_rule(alternative, "block_path")
    f = alternative["subspace"]["block_vs_path"]
    if value is None:
        assert f["1"] < 0.35, f
    elif math.isnan(value):
        assert math.isnan(f["1"]), f
    else:
        assert f["1"] == value, f
    assert all(0.85 < f[s] < 0.95 for s in ("0", "2")), f
    # the default: Unterraum met and "Ja", with the caveat where F lies below 0.5
    caveat = [C_OTHER_WAY] if (value is None or value < 0.5) else []
    assert "block_path_met" not in default["subspace"], default["subspace"]
    assert default["conditions"]["same_subspace"] == PASS and default["verdict"] == JA, brief(default)
    assert default["notes"] == caveat, brief(default)
    # the alternative: met only at 0.5 and above; the caveat stays as it is
    assert alternative["main"]["r_star"] == 0 and alternative["subspace"]["block_path_met"] is met, brief(alternative)
    assert alternative["conditions"]["same_subspace"] == (PASS if met else UNCLEAR), brief(alternative)
    assert alternative["verdict"] == (JA if met else UNDECIDED), brief(alternative)
    assert alternative["notes"] == caveat, brief(alternative)
    assert alternative["caveats_not_checked"] == default["caveats_not_checked"]


def test_block_path_bedingung_reads_the_seeds_with_block_only():
    # "in jedem Seed mit Block": F = 0.4 in seed 2, which has no dense block, does not count
    name = "rule/block_vs_path_low_in_a_seed_without_block"
    res = run_rule(name, "block_path")
    assert res["subspace"]["block_vs_path"]["2"] < 0.5, res["subspace"]["block_vs_path"]
    assert res["main"]["r_star"] == 0 and res["subspace"]["block_path_met"] is True, brief(res)
    assert res["conditions"]["same_subspace"] == run_rule(name, None)["conditions"]["same_subspace"] == PASS, brief(res)


def test_block_path_bedingung_needs_r_star():
    # "... sonst, und wenn r* unbekannt ist, ist Unterraum unklar": A2 is not trained out, so r* is unknown
    # (section 5, "r* steht nur fest, wenn A2 austrainiert ist")
    for key in (None, "block_path"):
        res = run_rule("rule/a2_not_trained_out", key)
        assert res["main"]["budget_arm_trained_out"] is False and res["main"]["r_star"] is None, brief(res)
        assert res["conditions"]["same_subspace"] == UNCLEAR and res["verdict"] == UNDECIDED, brief(res)
        assert ("block_path_met" in res["subspace"]) is (key is not None)
    assert run_rule("rule/a2_not_trained_out", "block_path")["subspace"]["block_path_met"] is False


def test_every_alternative_at_once_on_the_clear_ja_and_the_clear_nein():
    # The clear "Ja" meets every alternative as well.  The clear "Nein" has a gap of 2 % (l_m = 0.02,
    # established, the same in every seed and above the pooled seed standard deviation), which its path arms
    # recover to 80 % (0.016 of 0.02) and by which they lead their controls to 70 % (0.014): with every
    # alternative the gap counts ("Jede Lücke über dem Seed-Rauschen zählt"), and so do recovery and lead (by
    # sign and paired t-test; by the default seed criterion they stay within the seed spread), so the text
    # gives a "Ja".  With every alternative but the smallest relevant effect it stays a "Nein".
    res = endpoints.analyse(make_bundle(), reps=4000, reps_median=500, rule=dict(RULE_ALTERNATIVES))
    assert res["rule"] == RULE_ALTERNATIVES
    assert_all_met(res)
    assert res["verdict"] == JA and res["notes"] == [] and res["subspace"]["block_path_met"] is True, brief(res)
    b = make_nein()
    for m in MEASURES:
        a1, a2 = seed_means(b, "A1", m), seed_means(b, "A2", m)
        assert (a1 - a2) / a1 == pytest.approx([0.02] * 3, abs=0.002) and (a1 - a2).mean() > pooled_sd(a1, a2)
        # 0.016 of 0.02 between arms with 1 % noise per document: between 0.7 and 0.9 in every seed
        assert np.all(np.abs((a1 - seed_means(b, "A3", m)) / (a1 - a2) - 0.8) < 0.1)
        assert (0.5 * (a1 + a2) - seed_means(b, "A3", m)).mean() < pooled_sd(0.5 * (a1 + a2), seed_means(b, "A3", m))
    res = endpoints.analyse(b, reps=4000, reps_median=500, rule=dict(RULE_ALTERNATIVES))
    assert_all_met(res)
    assert res["verdict"] == JA and res["notes"] == [], brief(res)
    res = endpoints.analyse(make_nein(), reps=4000, reps_median=500, rule={**RULE_ALTERNATIVES, "sesoi": "an"})
    assert_nein_rests_on(res, "gap")
