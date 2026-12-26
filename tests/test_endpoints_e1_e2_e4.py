"""Scenario tests with planted answers: E1 (Dauerfeuer), E2 (Preis des Deckels) and E4
(Komponentenzahl, with the neighbours clause of section 6) in the main analysis.

Every expectation is derived from ``docs/praeregistrierung.md`` (sections 3 to 7), not from the
implementation; ``endpoints.py`` is used only through its interface (bundle layout, ``analyse`` and
the keys of its result), except in ``test_r3_the_bound_is_half_the_gap_exactly``, which needs a
removal damage of exactly half the gap and sets it on a prepared bundle (document means of a
planted scenario are exact only up to rounding; the two scenarios ``a2_*_half_the_gap_e2_fails_by_parity``
set dyadic numbers instead, whose means are exact).  A scenario is a synthetic bundle in which the
planted numbers make the state of a condition known by construction; the test then asks
``endpoints.analyse`` for that state.
Each test quotes the clause it checks and, where the answer rests on point estimates, first asserts
that the bundle really has the planted property (``Facts``: the quantities of section 3 computed
straight from the arrays).

Planted effects are large and document noise is small.  Row means are exact (the noise is rescaled
to the planted mean), so every clause on point estimates is deterministic.  A statement that must
not be established is planted on the other side of its threshold, or its mass is put on four
documents (``concentrate``) so that no document bootstrap can pin the mean down;
``test_planted_statements_are_far_from_the_decision_edge`` checks that no test of these three
conditions sits near the 5 % level in any scenario.

Tests marked ``xfail(strict=True)`` (none at present) keep the expectation of the text where the
code returns something else; their reason names the clause.

``analyse`` is called once per scenario (cached).  BLAS is limited to one thread while it runs:
on a busy machine the threaded matrix products are slower by an order of magnitude.
"""

from __future__ import annotations

import copy
import functools
import zlib

import numpy as np
import pytest

import test_endpoints_rule_variants_gates as T
from dauerfeuer import endpoints
from dauerfeuer.stats import FAIL, NA, PASS, UNCLEAR
from dauerfeuer.verdict import JA, NEIN, UNDECIDED

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover - only slower without it
    threadpool_limits = None

REPS, REPS_MEDIAN = 4000, 500
E1, E2, E4 = "dauerfeuer", "gap", "few_components"
OPEN = (UNCLEAR, NA)                      # "unklar" of the text may come back as either

MEASURES = ("KA", "KN")
BASE = {"KA": 0.20, "KN": 0.010}          # scale of KL_m(A1): different per measure on purpose
RANKS = (0, 1, 2, 4, 8)
PATH = {0: "A3", 1: "A4r1", 2: "A4r2", 4: "A4r4", 8: "A4r8"}
CAPACITY = {0: "K0", 1: "K1", 2: "K2", 4: "K4", 8: "K8"}
STAGES = ("intact", "none", "mean", "r1", "r2", "r4", "r8")     # stage axis of kl_stage
RESIDUAL_INDEX = {0: 0, 1: 1, 2: 2, 4: 3, 8: 4}                 # stage j -> column of a residual profile
READINGS = ("primary", "shifted", "late")
DEFINITIONS = ("primary", "thr10", "thr50", "win512", "win1024", "stream")
BUDGET_ARMS = ("A2", "A2c5", "A2dense")
SEED_LEVEL = np.array([1.00, 1.03, 0.97, 1.02, 0.98])           # KL level of a seed, shared by its arms
CAP5 = 1.19                                                      # KL of the 5 % cap relative to the 7 % cap
N_DRAWS = 40
REPLACEABLE = (0.60, 0.30, 0.05, 0.03, 0.02)     # residual damage rho(j) for j = 0, 1, 2, 4, 8  ->  c = 2
IRREPLACEABLE = (0.90, 0.80, 0.70, 0.60, 0.50)   # never at or below 10 %
NON_MONOTONE = (0.50, 0.05, 0.30, 0.20, 0.02)    # at 5 % with rank 1, back at 30 % with rank 2
HEAVY_DOCS = [17, 58, 101, 163]                  # the four documents of a concentrated plant
T975 = {2: 4.3027, 4: 2.7764}                    # two-sided 5 % quantiles of Student's t (3 and 5 seeds)


# --------------------------------------------------------------------------- the bundle factory
def default_spec(n_seeds: int = 3, n_docs: int = 200) -> dict:
    """The planted numbers of a clear "Ja".  Every entry is per seed.

    ``kl[arm][m]``      mean KL of the arm in units of ``BASE[m]``                        [S]
    ``kl_noise``        sigma of the lognormal per-document factor of that series
    ``objective[arm]``  held-out training objective                                       [S]
    ``block``           the dense block, the same plant for every budget arm and every definition
                        of "dense": ``n_dense`` [S, 2], credit share ``dc`` [S, 2], removal damage
                        ``damage[m]`` = S_m(nichts, seed) / KL_m(budget arm, seed) [S] and the
                        residual profile ``rho[m]`` = S_m(j, seed) / S_m(nichts, seed) [S, 5]
    ``neighbors``       ``removal`` [S, 40] in units of KA(A2, seed), ``rho`` [S, 40, 5],
                        ``uncovered_share`` [S]
    ``heavy``           {key: share}: series whose mass sits on four documents, keys
                        ("kl", arm, m), ("dc", side) and ("stage", m, stage)
    """
    S = n_seeds
    level = SEED_LEVEL[:S].copy()
    rel = {"A1": 1.00, "A2": 0.60, "A2dense": 0.60, "LIN": 0.02, "A1c5": CAP5, "A2c5": 0.60 * CAP5}
    for r in RANKS:
        rel[PATH[r]] = 0.68          # recovers 80 % of the gap
        rel[CAPACITY[r]] = 0.98      # recovers 5 % of the gap
    objective = {arm: v * level for arm, v in rel.items()}
    objective["A2dense"] = objective["A2"] + np.resize([0.004, -0.004], S)    # no better than A2
    return {
        "seeds": tuple(range(S)), "n_docs": n_docs,
        "kl": {arm: {m: v * level for m in MEASURES} for arm, v in rel.items()},
        "kl_noise": {arm: {m: 0.03 for m in MEASURES} for arm in rel},
        "objective": objective,
        "block": {
            "n_dense": np.tile(np.array([[6, 5]]), (S, 1)),
            "dc": np.tile(np.array([[0.60, 0.40]]), (S, 1)),
            "damage": {m: np.full(S, 0.80) for m in MEASURES},
            "rho": {m: np.tile(np.array([REPLACEABLE]), (S, 1)) for m in MEASURES},
            "stage_noise": 0.10,
        },
        "neighbors": {
            "removal": np.full((S, N_DRAWS), 0.05),
            "rho": np.full((S, N_DRAWS, 5), 0.80),
            "uncovered_share": np.zeros(S),
        },
        "heavy": {},
    }


def _rng(*key) -> np.random.Generator:
    """An independent, fixed generator per named piece: the noise of one array does not depend on
    what a scenario plants elsewhere."""
    return np.random.default_rng([20261225, zlib.crc32("/".join(str(k) for k in key).encode())])


def concentrate(values: np.ndarray, share: float) -> np.ndarray:
    """The same row sums, but ``share`` of each on the four ``HEAVY_DOCS``."""
    out = (1.0 - share) * values
    out[..., HEAVY_DOCS] += share * values.sum(axis=-1, keepdims=True) / len(HEAVY_DOCS)
    return out


def build(spec: dict, mutate=None) -> dict:
    """The bundle of ``spec`` in the layout of the module docstring of ``dauerfeuer/endpoints.py``.
    ``mutate(bundle)`` may change the finished bundle in place."""
    seeds, D = list(spec["seeds"]), spec["n_docs"]
    S = len(seeds)
    heavy = spec["heavy"]
    doc_factor = _rng("doc_factor").lognormal(0.0, 0.30, size=D)     # documents differ in difficulty

    def series(means, sigma, share, *key) -> np.ndarray:
        """[S, D] positive per-document values whose row means are exactly ``means``."""
        x = doc_factor * _rng(*key).lognormal(0.0, sigma, size=(S, D))
        x = x * (np.asarray(means, dtype=np.float64) / x.mean(axis=1))[:, None]
        return x if share is None else concentrate(x, share)

    arms = {}
    for arm, levels in spec["kl"].items():
        kl = {rd: {m: series(BASE[m] * np.asarray(levels[m]), spec["kl_noise"][arm][m], heavy.get(("kl", arm, m)),
                             "kl", arm, rd, m) for m in MEASURES} for rd in READINGS}
        arms[arm] = {"seeds": list(seeds), "kl": kl, "objective": np.array(spec["objective"][arm], dtype=np.float64)}

    n_links = _rng("links_per_doc").integers(20, 60, size=D).astype(np.float64)   # strong links per document
    bs = spec["block"]

    def block(arm: str, definition: str) -> dict:
        intact = arms[arm]["kl"]["primary"]
        n_dense = np.array(bs["n_dense"], dtype=np.int64)
        dc_num = np.zeros((S, 2, D))
        for s in range(S):
            for side in range(2):
                share = float(bs["dc"][s, side]) if n_dense[s, side] > 0 else 0.0
                if share:
                    u = n_links * _rng("dc", arm, definition, s, side).lognormal(0.0, 0.20, size=D)
                    u = u * (share * n_links.sum() / u.sum())
                    dc_num[s, side] = concentrate(u, heavy[("dc", side)]) if ("dc", side) in heavy else u
        kl_stage = {}
        for m in MEASURES:
            arr = np.repeat(intact[m][:, None, :], len(STAGES), axis=1)   # no dense neuron: intact everywhere
            level = intact[m].mean(axis=1)
            for s in np.flatnonzero(n_dense.sum(axis=1) > 0):
                for j in range(1, len(STAGES)):
                    damage = bs["damage"][m][s] * level[s] * (1.0 if j == 1 else bs["rho"][m][s, j - 2])
                    pattern = doc_factor * _rng("stage", arm, definition, m, s, j).lognormal(0.0, bs["stage_noise"], size=D)
                    pattern = pattern / pattern.mean()
                    if ("stage", m, STAGES[j]) in heavy:
                        pattern = concentrate(pattern, heavy[("stage", m, STAGES[j])])
                    arr[s, j] += damage * pattern
            kl_stage[m] = arr
        return {"n_dense": n_dense, "dc_num": dc_num, "dc_den": n_links.copy(), "kl_stage": kl_stage}

    blocks = {arm: {d: block(arm, d) for d in (DEFINITIONS if arm == "A2" else ("primary",))} for arm in BUDGET_ARMS}

    ka_a2 = arms["A2"]["kl"]["primary"]["KA"].mean(axis=1)
    removal = np.asarray(spec["neighbors"]["removal"], dtype=np.float64) * ka_a2[:, None]
    neighbors = {
        "ka_damage": np.concatenate([removal[:, :, None], removal[:, :, None] * np.asarray(spec["neighbors"]["rho"])], axis=2),
        "uncovered_share": np.array(spec["neighbors"]["uncovered_share"], dtype=np.float64),
    }

    # same function across seeds for block and path, neighbours far below (condition "Unterraum")
    pairs = [f"{a}-{b}" for i, a in enumerate(seeds) for b in seeds[i + 1:]]

    def sums(f: float, *key) -> dict:
        g = _rng("subspace", *key)
        a = g.lognormal(0.0, 0.2, size=48)
        return {"xy": f * a * (1 + g.normal(0.0, 0.01, size=48)), "xx": a.copy(), "yy": a.copy()}

    subspace = {
        "block": {p: sums(0.90, "block", p) for p in pairs},
        "block_full": {p: sums(0.95, "block_full", p) for p in pairs},
        "neighbors": {p: [sums(0.20, "neighbors", p, i) for i in range(10)] for p in pairs},
        "path": {r: {p: sums(0.90, "path", r, p) for p in pairs} for r in RANKS},
        "path_full": {r: {p: sums(0.95, "path_full", r, p) for p in pairs} for r in RANKS},
        "block_vs_path": {r: {s: sums(0.80, "block_vs_path", r, s) for s in seeds} for r in RANKS},
    }

    # a few links for E5 (not part of the rule): path arms a little easier to read than A1
    links = {arm: {} for arm in ["A1"] + [PATH[r] for r in RANKS]}
    for s in seeds:
        g = _rng("links", s)
        doc = g.integers(0, D, size=60)
        cancellation = 1.0 + g.lognormal(-0.5, 0.5, size=60)
        n80 = g.integers(5, 400, size=60).astype(np.float64)
        for arm in links:
            f = 1.0 if arm == "A1" else 0.80
            links[arm][s] = {"doc": doc.copy(), "cancellation": 1.0 + (cancellation - 1.0) * f, "n80": np.ceil(n80 * f)}

    cap_arms = ["A1", "A1c5"] + [PATH[r] for r in RANKS] + [CAPACITY[r] for r in RANKS]
    chain = {
        "adapter_rel_err": 3e-6,
        "adapter_kl": 6e-9,
        "data_ok": True,
        "identity_kl": {m: 1e-9 for m in MEASURES},
        "scale": {"KN_mean_ablation": 100 * BASE["KN"], "KA_uniform": 100 * BASE["KA"]},
        "noise_native": {m: 1e-5 * BASE[m] for m in MEASURES},
        "noise_arm": {arm: {m: np.full(S, 1e-5 * BASE[m]) for m in MEASURES} for arm in arms},
        "credit_arith": {arm: np.full(S, 1e-6) for arm in arms},
        "cap": {arm: {"dense_credit": np.zeros((S, 2)), "frac_over": np.zeros((S, 2))} for arm in cap_arms},
        "budget": {arm: {"active_ratio_stream": np.full((S, 2), 1.00), "head_ratio_max": np.full((S, 2), 1.02),
                         "active_ratio_eval": np.full((S, 2), 1.00)} for arm in BUDGET_ARMS},
        "calibration": {"passed": True, "outside_factor3": False},
    }
    bundle = {
        "seeds": list(seeds),
        "design": {"kind": "main_grid", "cap": "A1", "budget": "A2", "budget_dense_start": "A2dense",
                   "linear": "LIN", "alt_cap": "A1c5", "alt_budget": "A2c5", "path": dict(PATH),
                   "capacity": dict(CAPACITY)},
        "arms": arms, "blocks": blocks, "neighbors": neighbors, "subspace": subspace, "links": links,
        "chain": chain, "training_gap": {"gap_75": 0.10, "gap_end": 0.09, "cap_end": 1.0},
    }
    if mutate is not None:
        mutate(bundle)
    return T.add_head_keys(bundle)


# --------------------------------------------------------------------------- planting helpers
def plant_gap(spec, a1, a2, measures=MEASURES, noise=None, heavy=None) -> None:
    """KL levels of the cap arm and the budget arm per seed (units of ``BASE[m]``); the 5 % pair and
    the dense-start arm follow, so that no variant contradicts the main analysis.  ``heavy``: that
    share of the budget arm's KL sits on four documents."""
    a1, a2 = np.asarray(a1, dtype=np.float64), np.asarray(a2, dtype=np.float64)
    for m in measures:
        for arm, v in (("A1", a1), ("A2", a2), ("A2dense", a2), ("A1c5", CAP5 * a1), ("A2c5", CAP5 * a2)):
            spec["kl"][arm][m] = v.copy()
            if noise is not None:
                spec["kl_noise"][arm][m] = noise
            if heavy is not None and arm != "A1" and arm != "A1c5":
                spec["heavy"][("kl", arm, m)] = heavy


def plant_damage(spec, ratio, measures=MEASURES) -> None:
    """S_m(nichts, seed) / KL_m(A2, seed), one number or one per seed."""
    for m in measures:
        spec["block"]["damage"][m][:] = ratio


def plant_profile(spec, seed, profile, measures=MEASURES) -> None:
    """Residual damage rho_m(j, seed) for j = 0, 1, 2, 4, 8 (``seed=None``: every seed)."""
    for m in measures:
        spec["block"]["rho"][m][slice(None) if seed is None else seed] = profile


def drop_dense(spec, seed) -> None:
    """The budget arm has no dense neuron in this seed (and so no block and no comparison sets)."""
    spec["block"]["n_dense"][seed] = 0
    spec["block"]["dc"][seed] = 0.0
    spec["neighbors"]["removal"][seed] = 0.0


def plant_a2_objective(spec, above_a1) -> None:
    """Training objective of A2 = that of A1 plus ``above_a1`` per seed; A2dense stays level with A2."""
    spec["objective"]["A2"] = spec["objective"]["A1"] + np.asarray(above_a1)
    spec["objective"]["A2dense"] = spec["objective"]["A2"] + np.resize([0.004, -0.004], len(spec["seeds"]))


def plant_a2dense_objective(spec, above_a2) -> None:
    """Training objective of A2dense = that of A2 plus ``above_a2`` per seed."""
    spec["objective"]["A2dense"] = spec["objective"]["A2"] + np.asarray(above_a2)


def plant_hits(spec, hits_per_seed, c=2, counting=None) -> None:
    """Neighbour draws.  The first ``hits_per_seed[s]`` draws of seed ``s`` get a residual of 1 % at
    stage ``c`` (below the block's 5 %), all others keep 80 %.  ``counting[s]``: only that many
    draws of the seed raise KA by more than 0.1 % of KA(A2); the rest raise it by 0.02 %."""
    for s, n in enumerate(hits_per_seed):
        spec["neighbors"]["rho"][s, :n, RESIDUAL_INDEX[c]] = 0.01
        if counting is not None:
            spec["neighbors"]["removal"][s, counting[s]:] = 0.0002


def two_point_removal(measures=MEASURES):
    """A ``mutate`` for a removal damage that is far from established: removing the block lowers KL
    by 90 % on 120 documents and raises it by about 150 % on 80 (the same documents in every seed);
    the planted mean damage per seed is kept exactly."""
    def mutate(bundle):
        sign = _rng("two_point").permutation(np.repeat([-0.9, 1.475], [120, 80]))
        for definitions in bundle["blocks"].values():
            for definition in definitions.values():
                for m in measures:
                    arr = definition["kl_stage"][m]
                    intact = arr[:, 0]
                    planted = (arr[:, 1] - intact).mean(axis=1)
                    shift = ((intact * sign).mean(axis=1) - planted) / intact.mean(axis=1)
                    arr[:, 1] = intact * (1.0 + sign - shift[:, None])
    return mutate


# --------------------------------------------------------------------------- scenarios
SCENARIOS: dict[str, tuple] = {}
A2_ABOVE_A1 = (0.10, 0.11, 0.09)                 # a difference of objectives that meets the seed criterion
A2_ABOVE_A1_ONE_SEED_BELOW = (0.30, 0.32, -0.01)  # above on average, clause (1) of the seed criterion fails
A2DENSE_BELOW_A2 = (-0.10, -0.11, -0.09)
A2DENSE_BELOW_A2_ONE_SEED_ABOVE = (-0.10, -0.11, 0.02)


def scenario(name: str, n_seeds: int = 3):
    def register(fn):
        SCENARIOS[name] = (fn, n_seeds)
        return fn
    return register


@scenario("baseline")
def _baseline(spec):
    pass


# ---- E1
@scenario("e1_credit_only")            # credit on the key side only, removing the block costs 3 % of KL(A2)
def _e1_credit_only(spec):
    spec["block"]["dc"][:] = (0.01, 0.30)
    plant_damage(spec, 0.03)


@scenario("e1_damage_only")            # credit share 1 %, removing the block costs 80 % of KL(A2)
def _e1_damage_only(spec):
    spec["block"]["dc"][:] = (0.01, 0.01)


@scenario("e1_damage_only_on_kn")
def _e1_damage_only_on_kn(spec):
    spec["block"]["dc"][:] = (0.01, 0.01)
    plant_damage(spec, 0.03, measures=("KA",))


@scenario("e1_credit_above_but_not_established")
def _e1_credit_above_but_not_established(spec):
    spec["block"]["dc"][:] = (0.08, 0.08)
    spec["heavy"].update({("dc", 0): 0.99, ("dc", 1): 0.99})
    plant_damage(spec, 0.03)


@scenario("e1_no_dense_anywhere")
def _e1_no_dense_anywhere(spec):
    for s in range(3):
        drop_dense(spec, s)


@scenario("e1_small_credit_small_damage")
def _e1_small_credit_small_damage(spec):
    spec["block"]["dc"][:] = (0.01, 0.01)
    plant_damage(spec, 0.03)


@scenario("e1_dc_every_link_with_mass")       # DC 4.5 % on both sides; every strong link has positive mass
def _e1_dc_every_link_with_mass(spec):
    spec["block"]["dc"][:] = (0.045, 0.045)
    plant_damage(spec, 0.03)


def fifth_of_links_without_mass(bundle):
    """In every seed and on both sides 20 % of the strong links of every document have no positive
    mass: ``dc_den`` (links with positive mass) is [S, 2, D] = 0.8 times the links of the plant."""
    for definitions in bundle["blocks"].values():
        for block in definitions.values():
            S = block["dc_num"].shape[0]
            block["dc_den"] = np.broadcast_to(0.8 * np.asarray(block["dc_den"]), (S, 2, block["dc_num"].shape[-1])).copy()


@scenario("e1_dc_fifth_of_links_without_mass")   # the same credit; 20 % of the links have no positive mass
def _e1_dc_fifth_of_links_without_mass(spec):
    _e1_dc_every_link_with_mass(spec)
    return fifth_of_links_without_mass


@scenario("e1_small_credit_not_established")
def _e1_small_credit_not_established(spec):
    spec["block"]["dc"][:] = (0.04, 0.01)
    spec["heavy"][("dc", 0)] = 0.99
    plant_damage(spec, 0.03)


@scenario("e1_small_credit_not_in_every_seed")
def _e1_small_credit_not_in_every_seed(spec):
    spec["block"]["dc"][:, 0] = (0.01, 0.01, 0.08)
    spec["block"]["dc"][:, 1] = 0.01
    plant_damage(spec, 0.03)


@scenario("e1_small_damage_not_in_every_seed")
def _e1_small_damage_not_in_every_seed(spec):
    spec["block"]["dc"][:] = (0.01, 0.01)
    plant_damage(spec, 0.03)
    plant_damage(spec, (0.01, 0.01, 0.15), measures=("KA",))


@scenario("e1_two_of_three_seeds_dense")
def _e1_two_of_three_seeds_dense(spec):
    drop_dense(spec, 2)


@scenario("e1_one_side_dense_in_one_seed")
def _e1_one_side_dense_in_one_seed(spec):
    spec["block"]["n_dense"][2] = (4, 0)


@scenario("e1_credit_below_in_one_seed")
def _e1_credit_below_in_one_seed(spec):
    spec["block"]["dc"][:, 0] = (0.30, 0.30, 0.02)
    spec["block"]["dc"][:, 1] = (0.25, 0.25, 0.02)
    plant_damage(spec, 0.03)


@scenario("e1_credit_below_in_different_seeds")
def _e1_credit_below_in_different_seeds(spec):
    spec["block"]["dc"][:, 0] = (0.30, 0.30, 0.02)
    spec["block"]["dc"][:, 1] = (0.02, 0.30, 0.30)
    plant_damage(spec, 0.03)


@scenario("e1_damage_below_in_one_seed")
def _e1_damage_below_in_one_seed(spec):
    spec["block"]["dc"][:] = (0.01, 0.01)
    plant_damage(spec, (0.80, 0.80, 0.05))


@scenario("e1_credit_and_damage_below_in_different_seeds")
def _e1_credit_and_damage_below_in_different_seeds(spec):
    spec["block"]["dc"][:, 0] = (0.30, 0.30, 0.02)
    spec["block"]["dc"][:, 1] = (0.30, 0.30, 0.02)
    plant_damage(spec, (0.05, 0.80, 0.80))


@scenario("e1_small_credit_small_damage_one_seed_without_dense")
def _e1_small_small_one_seed_without_dense(spec):
    spec["block"]["dc"][:] = (0.01, 0.01)
    plant_damage(spec, 0.03)
    drop_dense(spec, 2)


@scenario("e1_small_credit_small_damage_one_seed_without_dense_but_numbers")
def _e1_small_small_one_seed_without_dense_but_numbers(spec):
    _e1_small_small_one_seed_without_dense(spec)

    def mutate(bundle):
        # seed 2 has no dense neuron, but its arrays hold a credit of 30 % and a doubled KL at every stage
        for blk in bundle["blocks"]["A2"].values():
            blk["dc_num"][2] = 0.30 * blk["dc_den"]
            for m in MEASURES:
                blk["kl_stage"][m][2, 1:] = 2.0 * blk["kl_stage"][m][2, 0]
    return mutate


@scenario("e1_small_credit_small_damage_no_dense_query_neuron")
def _e1_small_small_no_dense_query_neuron(spec):
    spec["block"]["n_dense"][:, 0] = 0
    spec["block"]["dc"][:] = (0.0, 0.01)
    plant_damage(spec, 0.03)


@scenario("e1_no_dense_anywhere_a2_not_trained_out")
def _e1_no_dense_anywhere_a2_not_trained_out(spec):
    for s in range(3):
        drop_dense(spec, s)
    plant_a2_objective(spec, A2_ABOVE_A1)


@scenario("e1_small_credit_small_damage_a2_not_trained_out")
def _e1_small_small_a2_not_trained_out(spec):
    spec["block"]["dc"][:] = (0.01, 0.01)
    plant_damage(spec, 0.03)
    plant_a2_objective(spec, A2_ABOVE_A1)


@scenario("e1_small_credit_small_damage_a2dense_better")
def _e1_small_small_a2dense_better(spec):
    spec["block"]["dc"][:] = (0.01, 0.01)
    plant_damage(spec, 0.03)
    plant_a2dense_objective(spec, A2DENSE_BELOW_A2)


@scenario("baseline_a2_not_trained_out")
def _baseline_a2_not_trained_out(spec):
    plant_a2_objective(spec, A2_ABOVE_A1)


@scenario("no_blocks")
def _no_blocks(spec):
    def mutate(bundle):
        del bundle["blocks"]
    return mutate


# ---- E2
def _small_gap(spec):
    plant_gap(spec, SEED_LEVEL[:3], 0.98 * SEED_LEVEL[:3])     # l_m = 0.02 in every seed


@scenario("e2_gap_on_ka_only")
def _e2_gap_on_ka_only(spec):
    plant_gap(spec, SEED_LEVEL[:3], 0.98 * SEED_LEVEL[:3], measures=("KN",))


@scenario("e2_kn_one_seed_opposite_sign")
def _e2_kn_one_seed_opposite_sign(spec):
    plant_gap(spec, (1.0, 1.0, 1.0), (0.4, 0.4, 1.1), measures=("KN",))


@scenario("e2_kn_gap_below_in_one_seed")
def _e2_kn_gap_below_in_one_seed(spec):
    plant_gap(spec, (1.0, 1.0, 1.12), (0.86, 0.86, 1.02), measures=("KN",))


@scenario("e2_gap_of_12_percent")       # established above 0, far from established above 10 %
def _e2_gap_of_12_percent(spec):
    plant_gap(spec, SEED_LEVEL[:3], 0.88 * SEED_LEVEL[:3], noise=0.30)


@scenario("e2_gap_not_established")     # 20 % in every seed, but A2's KL sits on four documents
def _e2_gap_not_established(spec):
    plant_gap(spec, SEED_LEVEL[:3], 0.80 * SEED_LEVEL[:3], heavy=0.95)


@scenario("e2_large_spread_between_seeds")
def _e2_large_spread_between_seeds(spec):
    plant_gap(spec, (1.0, 2.0, 3.0), (0.6, 1.4, 2.4))


@scenario("e2_one_seed_opposite_sign")
def _e2_one_seed_opposite_sign(spec):
    plant_gap(spec, (1.0, 1.0, 1.0), (0.4, 0.4, 1.1))


@scenario("e2_gap_below_in_one_seed")
def _e2_gap_below_in_one_seed(spec):
    plant_gap(spec, (1.0, 1.0, 1.12), (0.86, 0.86, 1.02))


@scenario("e2_three_seeds_weak_paired_t")
def _e2_three_seeds_weak_paired_t(spec):
    plant_gap(spec, (1.0, 1.0, 1.0), (0.8, 0.4, 0.6))


@scenario("e2_five_seeds_paired_t", n_seeds=5)
def _e2_five_seeds_paired_t(spec):
    plant_gap(spec, (1.0, 1.0, 1.0, 1.0, 1.0), (0.8, 0.4, 0.6, 0.8, 0.4))


@scenario("e2_small_gap")
def _e2_small_gap(spec):
    _small_gap(spec)


@scenario("e2_small_gap_budget_unused")
def _e2_small_gap_budget_unused(spec):
    _small_gap(spec)

    def mutate(bundle):
        bundle["chain"]["budget"]["A2"]["active_ratio_stream"][1, 1] = 0.90
    return mutate


@scenario("e2_small_gap_budget_at_95")
def _e2_small_gap_budget_at_95(spec):
    _small_gap(spec)

    def mutate(bundle):
        bundle["chain"]["budget"]["A2"]["active_ratio_stream"][:] = 0.95
    return mutate


@scenario("e2_small_gap_few_active_on_eval_docs")
def _e2_small_gap_few_active_on_eval_docs(spec):
    _small_gap(spec)

    def mutate(bundle):
        bundle["chain"]["budget"]["A2"]["active_ratio_eval"][:] = 0.80
    return mutate


def _eval_ratio(value: float, seed=slice(None), side=slice(None)):
    """A ``mutate``: A2's active neurons on the evaluation documents against A1's (``active_ratio_eval``)
    at ``value`` in the given seed and side, every seed and side by default (wave 3b R.4)."""
    def mutate(bundle):
        bundle["chain"]["budget"]["A2"]["active_ratio_eval"][seed, side] = value
    return mutate


@scenario("e2_small_gap_eval_at_95")           # "mindestens 95 %" holds at 95 %
def _e2_small_gap_eval_at_95(spec):
    _small_gap(spec)
    return _eval_ratio(0.95)


@scenario("e2_small_gap_eval_below_95_in_one_seed")
def _e2_small_gap_eval_below_95_in_one_seed(spec):
    _small_gap(spec)
    return _eval_ratio(0.949, 1, 1)


@scenario("e2_small_gap_eval_unknown")
def _e2_small_gap_eval_unknown(spec):
    _small_gap(spec)
    return _eval_ratio(np.nan, 1, 1)


@scenario("baseline_eval_at_105")              # "höchstens 105 %" holds at 105 %
def _baseline_eval_at_105(spec):
    return _eval_ratio(1.05)


@scenario("baseline_eval_above_105_in_one_seed")
def _baseline_eval_above_105_in_one_seed(spec):
    return _eval_ratio(1.051, 1, 1)


@scenario("baseline_eval_unknown")
def _baseline_eval_unknown(spec):
    return _eval_ratio(np.nan, 1, 1)


# ---- the removal damage against the gap (wave 3b R.3, section 5, E1 and E4: "für jedes Maß in M* gilt in
# jedem Seed S_m(nichts, σ) < 0,5 · L_m(σ)"; since wave 3e A.2 M_L, the measures whose gap is shown, in place of M*)
GAP_11 = 0.11


def _gap_11(spec):
    """A gap of 11 % in both measures (A2 at 0.89 of A1 in every seed), path arms that recover 80 % of it and
    controls that recover 5 %, and dense neurons with 1 % of the credit on each side, so that E1 and E4 rest on
    the removal damage alone.  With S_m(nichts, σ) / KL_m(A2, σ) = ``ratio`` the damage against the gap is
    ``ratio`` · 0.89 / 0.11 in every seed: 0.405 at 0.05, 0.566 at 0.07."""
    plant_gap(spec, SEED_LEVEL[:3], (1 - GAP_11) * SEED_LEVEL[:3])
    for r in RANKS:
        for m in MEASURES:
            spec["kl"][PATH[r]][m] = (1 - 0.80 * GAP_11) * SEED_LEVEL[:3]
            spec["kl"][CAPACITY[r]][m] = (1 - 0.05 * GAP_11) * SEED_LEVEL[:3]
    spec["block"]["dc"][:] = 0.01


@scenario("r3_damage_below_half_the_gap")
def _r3_damage_below_half_the_gap(spec):
    _gap_11(spec)
    plant_damage(spec, 0.05)


@scenario("r3_damage_half_the_gap_in_one_seed")
def _r3_damage_half_the_gap_in_one_seed(spec):
    _gap_11(spec)
    plant_damage(spec, np.array([0.05, 0.05, 0.07]))


@scenario("r3_damage_half_the_gap_in_every_seed")
def _r3_damage_half_the_gap_in_every_seed(spec):
    _gap_11(spec)
    plant_damage(spec, 0.07)


@scenario("r3_damage_half_the_gap_irreplaceable")
def _r3_damage_half_the_gap_irreplaceable(spec):
    _gap_11(spec)
    plant_damage(spec, 0.07)
    plant_profile(spec, None, IRREPLACEABLE)


@scenario("r3_damage_half_the_gap_irreplaceable_seed_2_without_block")
def _r3_damage_half_the_gap_irreplaceable_seed_2_without_block(spec):
    _gap_11(spec)
    plant_damage(spec, 0.07)
    plant_profile(spec, None, IRREPLACEABLE)
    drop_dense(spec, 2)


# ---- the clause measured against the gaps that are shown (wave 3e A.2: M_L instead of M*).  The world of
# "r3_damage_half_the_gap_in_every_seed" (S = 0.566 L in every seed, E2 met there), in which E2 fails for one
# reason that is not the gap itself: the gap stays shown, and the removal still costs more than half of it.
@scenario("a2_half_the_gap_e2_fails_by_parity")         # A2 at 110 % of A1's active neurons on the eval documents
def _a2_half_the_gap_e2_fails_by_parity(spec):
    _gap_11(spec)
    plant_damage(spec, 0.07)
    return _eval_ratio(1.10)


@scenario("a2_half_the_gap_e2_eval_unknown")            # A2's active neurons on the eval documents unknown in one
def _a2_half_the_gap_e2_eval_unknown(spec):              # seed and side
    _gap_11(spec)
    plant_damage(spec, 0.07)
    return _eval_ratio(np.nan, 1, 1)


@scenario("a2_half_the_gap_on_ka_e2_fails_by_the_lock")  # KA: the gap of 11 %; KN: A2 30 % worse than A1
def _a2_half_the_gap_on_ka_e2_fails_by_the_lock(spec):
    _gap_11(spec)
    plant_gap(spec, SEED_LEVEL[:3], 1.30 * SEED_LEVEL[:3], measures=("KN",))
    plant_damage(spec, 0.07)


@scenario("a2_no_gap_shown")                            # the gap of 11 % in the seeds 0 and 1, A2 2 % worse than
def _a2_no_gap_shown(spec):                              # A1 in seed 2: L_m > 0 holds in no measure in every seed
    _gap_11(spec)
    plant_gap(spec, SEED_LEVEL[:3], np.array([0.89, 0.89, 1.02]) * SEED_LEVEL[:3])
    plant_damage(spec, 0.07)


# ---- the bound itself in the whole analysis (review of wave 3e, A-2): the world of
# "a2_half_the_gap_e2_fails_by_parity" (E2 fails by the evaluation ratio alone: M* empty, M_L = {KA, KN}) with
# S_m(nichts, σ) = 0,5 · L_m(σ) exactly in every seed, and 2^-40 below it.  Document means of a planted scenario are
# exact only up to rounding, so the primary KL of A1 and A2 and the stages of A2's blocks are set to dyadic numbers,
# whose document means, gap and half gap are exact in binary floating point: KL_m(A1, σ) = EXACT_BASE[m] ·
# EXACT_LEVEL[σ] and KL_m(A2, σ) = (1 - 7/64) times that, so l_m(σ) = 7/64 (above 0.10), each with a document pattern
# of ±1/64 of KL_m(A1, σ) that sums to zero; every block of A2 is KL(A2) intact, intact + S_m(nichts, σ) + a pattern of
# ±1/4 of it with the block removed, and intact + REPLACEABLE times such a damage at the residual stages (c = 2).
# S_m(nichts, σ) / KL_m(A2, σ) = 3.5 / 57 ≈ 0.061 and the credit is 1 % on each side, so that E1 "widerlegt" and E4
# "verzichtbar" turn on the clause against the gap alone.
EXACT_LEVEL = np.array([1.0, 1.03125, 0.96875])          # 1, 33/32, 31/32
EXACT_BASE = {"KA": 0.203125, "KN": 0.009765625}          # 13/64, 5/512
EXACT_GAP = 0.109375                                      # 7/64: L_m(σ) / KL_m(A1, σ)
JUST_BELOW = 2.0 ** -40


def _zero_sum(pattern, n_docs: int) -> np.ndarray:
    """``pattern`` repeated over the documents; it sums to zero over them."""
    assert n_docs % len(pattern) == 0 and sum(pattern) == 0
    return np.resize(np.asarray(pattern, dtype=np.float64), n_docs)


def _dyadic_half_the_gap(below: float):
    """A ``mutate``: the numbers above, with S_m(nichts, σ) = 0,5 · L_m(σ) - ``below`` in every seed."""
    def mutate(bundle):
        n_docs = bundle["arms"]["A1"]["kl"]["primary"]["KA"].shape[1]
        p_a1, p_a2, p_none = (_zero_sum(p, n_docs) for p in ([1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]))
        p_rest = _zero_sum([1, 1, -1, -1, -1, -1, 1, 1], n_docs)
        for m in MEASURES:
            a1 = EXACT_BASE[m] * EXACT_LEVEL
            gap = EXACT_GAP * a1
            kl1 = a1[:, None] + (a1 / 64)[:, None] * p_a1
            kl2 = (a1 - gap)[:, None] + (a1 / 64)[:, None] * p_a2
            bundle["arms"]["A1"]["kl"]["primary"][m] = kl1
            bundle["arms"]["A2"]["kl"]["primary"][m] = kl2
            s = (0.5 * gap - below)[:, None]
            for definition in bundle["blocks"]["A2"].values():
                stage = np.repeat(kl2[:, None, :], len(STAGES), axis=1)
                stage[:, 1] = kl2 + s + (s / 4) * p_none
                for j, rho in enumerate(REPLACEABLE):
                    stage[:, 2 + j] = kl2 + rho * (s + (s / 4) * p_rest)
                definition["kl_stage"][m] = stage
    return mutate


@scenario("a2_exactly_half_the_gap_e2_fails_by_parity")
def _a2_exactly_half_the_gap_e2_fails_by_parity(spec):
    _gap_11(spec)
    plant_damage(spec, 0.07)               # the blocks of A2c5 and A2dense, as in "a2_half_the_gap_e2_fails_by_parity"
    return T.mutations(_eval_ratio(1.10), _dyadic_half_the_gap(0.0))


@scenario("a2_just_below_half_the_gap_e2_fails_by_parity")
def _a2_just_below_half_the_gap_e2_fails_by_parity(spec):
    _gap_11(spec)
    plant_damage(spec, 0.07)
    return T.mutations(_eval_ratio(1.10), _dyadic_half_the_gap(JUST_BELOW))


@scenario("e2_small_gap_a2_objective_above_a1")
def _e2_small_gap_a2_objective_above_a1(spec):
    _small_gap(spec)
    plant_a2_objective(spec, A2_ABOVE_A1)


@scenario("e2_small_gap_a2_objective_above_a1_without_criterion")
def _e2_small_gap_a2_objective_above_without_criterion(spec):
    _small_gap(spec)
    plant_a2_objective(spec, A2_ABOVE_A1_ONE_SEED_BELOW)


@scenario("e2_small_gap_a2dense_better")
def _e2_small_gap_a2dense_better(spec):
    _small_gap(spec)
    plant_a2dense_objective(spec, A2DENSE_BELOW_A2)


@scenario("e2_small_gap_a2dense_better_without_criterion")
def _e2_small_gap_a2dense_better_without_criterion(spec):
    _small_gap(spec)
    plant_a2dense_objective(spec, A2DENSE_BELOW_A2_ONE_SEED_ABOVE)


def _a2dense_better_without_parity(key, value):
    def fn(spec):
        _small_gap(spec)
        plant_a2dense_objective(spec, A2DENSE_BELOW_A2)

        def mutate(bundle):
            bundle["chain"]["budget"]["A2dense"][key][0, 0] = value
        return mutate
    return fn


for _key, _value in (("active_ratio_stream", 1.20), ("head_ratio_max", 1.30), ("active_ratio_eval", 1.30)):
    scenario(f"e2_small_gap_a2dense_better_without_parity_{_key}")(_a2dense_better_without_parity(_key, _value))


@scenario("e2_negative_gap_on_kn")
def _e2_negative_gap_on_kn(spec):
    plant_gap(spec, SEED_LEVEL[:3], 1.30 * SEED_LEVEL[:3], measures=("KN",))


@scenario("e2_negative_gap_on_kn_not_established")
def _e2_negative_gap_on_kn_not_established(spec):
    plant_gap(spec, SEED_LEVEL[:3], 1.05 * SEED_LEVEL[:3], measures=("KN",), heavy=0.95)


@scenario("e2_small_gap_on_ka_negative_gap_on_kn")
def _e2_small_gap_on_ka_negative_gap_on_kn(spec):
    plant_gap(spec, SEED_LEVEL[:3], 0.98 * SEED_LEVEL[:3], measures=("KA",))
    plant_gap(spec, SEED_LEVEL[:3], 1.30 * SEED_LEVEL[:3], measures=("KN",))


@scenario("e2_gap_between_rows")       # l_m = 0.06 in every seed, A2's KL on four documents
def _e2_gap_between_rows(spec):
    plant_gap(spec, SEED_LEVEL[:3], 0.94 * SEED_LEVEL[:3], heavy=0.95)


@scenario("e2_small_gap_on_ka_noisy_gap_on_kn")
def _e2_small_gap_on_ka_noisy_gap_on_kn(spec):
    plant_gap(spec, SEED_LEVEL[:3], 0.98 * SEED_LEVEL[:3], measures=("KA",))
    plant_gap(spec, SEED_LEVEL[:3], 0.94 * SEED_LEVEL[:3], measures=("KN",), heavy=0.95)


@scenario("e2_small_gap_not_in_every_seed")
def _e2_small_gap_not_in_every_seed(spec):
    plant_gap(spec, (1.0, 1.0, 1.0), (1.03, 1.03, 0.88))


# ---- E4
@scenario("e4_irreplaceable")
def _e4_irreplaceable(spec):
    plant_profile(spec, None, IRREPLACEABLE)


@scenario("e4_irreplaceable_on_ka_only")
def _e4_irreplaceable_on_ka_only(spec):
    plant_profile(spec, None, IRREPLACEABLE, measures=("KA",))


@scenario("e4_irreplaceable_a2_not_trained_out")
def _e4_irreplaceable_a2_not_trained_out(spec):
    plant_profile(spec, None, IRREPLACEABLE)
    plant_a2_objective(spec, A2_ABOVE_A1)


@scenario("e4_residual_below_but_not_established")
def _e4_residual_below_but_not_established(spec):
    plant_profile(spec, None, (0.60, 0.30, 0.20, 0.15, 0.08))
    spec["heavy"].update({("stage", m, "r8"): 0.99 for m in MEASURES})


@scenario("e4_residual_above_but_not_established")
def _e4_residual_above_but_not_established(spec):
    plant_profile(spec, None, (0.90, 0.80, 0.70, 0.60, 0.15))
    spec["heavy"].update({("stage", m, "r8"): 0.99 for m in MEASURES})


@scenario("e4_removal_damage_not_established")
def _e4_removal_damage_not_established(spec):
    plant_damage(spec, 0.05)
    return two_point_removal()


@scenario("e4_md_empty_irreplaceable_outside")
def _e4_md_empty_irreplaceable_outside(spec):
    plant_profile(spec, None, IRREPLACEABLE)           # rho(8) = 0.50 on both measures
    plant_damage(spec, 0.03, measures=("KA",))         # KA: S / KL(A2) < 0.10 established -> not in M_D
    plant_damage(spec, 0.05, measures=("KN",))         # KN: S > 0 not established (two-point) -> not in M_D
    return two_point_removal(measures=("KN",))


@scenario("e4_md_only_ka")
def _e4_md_only_ka(spec):
    plant_damage(spec, 0.05, measures=("KN",))
    plant_profile(spec, None, IRREPLACEABLE, measures=("KN",))
    return two_point_removal(measures=("KN",))


@scenario("e4_md_only_kn")
def _e4_md_only_kn(spec):
    plant_damage(spec, 0.03, measures=("KA",))
    plant_profile(spec, None, IRREPLACEABLE, measures=("KA",))
    plant_profile(spec, None, (0.50, 0.05, 0.04, 0.03, 0.02), measures=("KN",))     # c = 1
    spec["neighbors"]["rho"][:] = 0.95          # above the block's rho_KA(1) = 0.80


@scenario("e4_md_only_kn_neighbors_below_block")
def _e4_md_only_kn_neighbors_below_block(spec):
    _e4_md_only_kn(spec)
    spec["neighbors"]["rho"][:] = 0.50          # below the block's rho_KA(1) = 0.80, above its rho_KN(1) = 0.05


def _c_profiles(spec, own_stage, elsewhere):
    plant_profile(spec, 1, NON_MONOTONE, measures=("KA",))
    plant_profile(spec, 1, (0.50, 0.04, 0.30, 0.20, 0.02), measures=("KN",))        # c = 1
    plant_profile(spec, 2, NON_MONOTONE, measures=("KA",))
    plant_profile(spec, 2, (0.50, 0.30, 0.05, 0.20, 0.02), measures=("KN",))        # c = 8
    spec["neighbors"]["rho"][:] = elsewhere
    for s, c in enumerate((2, 1, 8)):
        spec["neighbors"]["rho"][s, :, RESIDUAL_INDEX[c]] = own_stage


@scenario("e4_c_profiles")             # every draw: residual 80 % at the seed's own stage, 0.1 % elsewhere
def _e4_c_profiles(spec):
    _c_profiles(spec, own_stage=0.80, elsewhere=0.001)


@scenario("e4_c_profiles_neighbors_hit")   # every draw: 0.1 % at the seed's own stage, 80 % elsewhere
def _e4_c_profiles_neighbors_hit(spec):
    _c_profiles(spec, own_stage=0.001, elsewhere=0.80)


@scenario("five_seeds_c_profiles", n_seeds=5)
def _five_seeds_c_profiles(spec):
    plant_profile(spec, 0, (0.08, 0.50, 0.50, 0.50, 0.02), measures=("KA",))
    plant_profile(spec, 0, (0.09, 0.50, 0.50, 0.50, 0.02), measures=("KN",))        # c = 0
    plant_profile(spec, 1, NON_MONOTONE, measures=("KA",))
    plant_profile(spec, 1, (0.50, 0.04, 0.30, 0.20, 0.02), measures=("KN",))        # c = 1
    plant_profile(spec, 2, NON_MONOTONE, measures=("KA",))
    plant_profile(spec, 2, (0.50, 0.30, 0.05, 0.20, 0.02), measures=("KN",))        # c = 8
    plant_profile(spec, 3, (0.60, 0.30, 0.101, 0.099, 0.02), measures=("KA",))      # c = 4
    spec["neighbors"]["rho"][:] = 0.001
    for s, c in enumerate((0, 1, 8, 4, 2)):
        spec["neighbors"]["rho"][s, :, RESIDUAL_INDEX[c]] = 0.80


@scenario("five_seeds_last_without_dense", n_seeds=5)
def _five_seeds_last_without_dense(spec):
    drop_dense(spec, 4)


@scenario("e4_seed_without_block_irreplaceable")
def _e4_seed_without_block_irreplaceable(spec):
    plant_profile(spec, None, IRREPLACEABLE)
    drop_dense(spec, 2)


@scenario("e4_dispensable_not_in_every_seed")
def _e4_dispensable_not_in_every_seed(spec):
    plant_damage(spec, (0.01, 0.01, 0.15))


@scenario("e4_irreplaceable_not_in_every_seed")
def _e4_irreplaceable_not_in_every_seed(spec):
    plant_profile(spec, None, (0.90, 0.80, 0.70, 0.65, 0.60))
    plant_profile(spec, 2, (0.60, 0.30, 0.08, 0.06, 0.05))


@scenario("e4_replaceable_not_in_every_seed")
def _e4_replaceable_not_in_every_seed(spec):
    plant_profile(spec, 2, (0.60, 0.30, 0.20, 0.16, 0.14))


@scenario("e4_negative_removal_damage_small_residual")
def _e4_negative_removal_damage_small_residual(spec):
    plant_damage(spec, (0.80, 0.80, -0.01))          # seed 2: removing the block lowers KL
    plant_profile(spec, 2, (0.01,) * 5)              # S(j, 2) = 0.01 * S(nichts, 2), both negative


@scenario("e4_negative_removal_damage_large_residual")
def _e4_negative_removal_damage_large_residual(spec):
    plant_damage(spec, (0.80, 0.80, -0.01))
    plant_profile(spec, 2, (2.0,) * 5)               # S(j, 2) = 2 * S(nichts, 2), both negative
    spec["neighbors"]["rho"][2] = 50.0               # no draw of seed 2 can lie below the block


@scenario("e4_irreplaceable_negative_removal_damage")
def _e4_irreplaceable_negative_removal_damage(spec):
    plant_damage(spec, (0.80, 0.80, -0.01))
    plant_profile(spec, None, IRREPLACEABLE)
    plant_profile(spec, 2, (-40.0,) * 5)             # S(j, 2) = +0.4 * KL(A2, 2), S(nichts, 2) < 0


@scenario("e4_no_neighbors")
def _e4_no_neighbors(spec):
    def mutate(bundle):
        del bundle["neighbors"]
    return mutate


# ---- neighbours (unless stated, the block has c = 2 and rho_KA(2) = 5 % in every seed)
@scenario("nb_few_hits")
def _nb_few_hits(spec):
    plant_hits(spec, (2, 1, 0))                      # 3 of 120 = 2.5 %, at most 5 % in a seed


@scenario("nb_pooled_exactly_5_percent")
def _nb_pooled_exactly_5_percent(spec):
    plant_hits(spec, (2, 2, 2))                      # 6 of 120 = 5 %


@scenario("nb_pooled_above_5_percent")
def _nb_pooled_above_5_percent(spec):
    plant_hits(spec, (3, 3, 3))                      # 9 of 120 = 7.5 %, 7.5 % in every seed


@scenario("nb_one_seed_above_10_percent")
def _nb_one_seed_above_10_percent(spec):
    plant_hits(spec, (5, 0, 0))                      # 12.5 % in seed 0, 5 of 120 = 4.2 % pooled


@scenario("nb_one_seed_exactly_10_percent")
def _nb_one_seed_exactly_10_percent(spec):
    plant_hits(spec, (4, 0, 0))                      # 10 % in seed 0, 4 of 120 = 3.3 % pooled


@scenario("nb_too_few_draws_count")
def _nb_too_few_draws_count(spec):
    plant_hits(spec, (0, 0, 0), counting=(15, 15, 15))           # 45 of 120 count


@scenario("nb_no_draw_counts_in_one_seed")
def _nb_no_draw_counts_in_one_seed(spec):
    plant_hits(spec, (0, 0, 0), counting=(40, 40, 0))            # 80 of 120 count, none in seed 2


@scenario("nb_exactly_half_of_draws_count")
def _nb_exactly_half_of_draws_count(spec):
    plant_hits(spec, (0, 0, 0), counting=(20, 20, 20))           # 60 of 120 count


@scenario("nb_share_is_among_counting_draws")
def _nb_share_is_among_counting_draws(spec):
    plant_hits(spec, (3, 0, 0), counting=(24, 24, 24))           # 3 of 24 = 12.5 % in seed 0, 3 of 72 = 4.2 % pooled


@scenario("nb_hits_among_draws_that_do_not_count")
def _nb_hits_among_draws_that_do_not_count(spec):
    plant_hits(spec, (0, 0, 0), counting=(24, 24, 24))
    spec["neighbors"]["rho"][:, 24:, RESIDUAL_INDEX[2]] = 0.01   # would be hits, but they do not count


@scenario("nb_block_residual_differs_between_seeds")
def _nb_block_residual_differs_between_seeds(spec):
    plant_profile(spec, None, (0.60, 0.30, 0.01, 0.01, 0.01))
    plant_profile(spec, 0, (0.60, 0.30, 0.09, 0.03, 0.02))       # rho(2): 9 % in seed 0, 1 % in seeds 1 and 2
    spec["neighbors"]["rho"][:, :, RESIDUAL_INDEX[2]] = 0.05     # every draw: 5 % at stage 2


@scenario("nb_most_dense_credit_without_comparison")
def _nb_most_dense_credit_without_comparison(spec):
    spec["neighbors"]["uncovered_share"][:] = 0.60


@scenario("nb_uncovered_share_missing")
def _nb_uncovered_share_missing(spec):
    def mutate(bundle):
        del bundle["neighbors"]["uncovered_share"]
    return mutate


@scenario("nb_half_of_dense_credit_without_comparison")
def _nb_half_of_dense_credit_without_comparison(spec):
    spec["neighbors"]["uncovered_share"][:] = 0.50


def links_differ_in(*seeds):
    """Mutation: ``links_differ`` True for the seeds at these positions of the budget arm, False for the others: the
    strong links of their evaluation are not those of baselines.json, so their neighbour control is not used."""
    def mutate(bundle):
        differ = np.zeros(len(bundle["seeds"]), dtype=bool)
        differ[list(seeds)] = True
        bundle["neighbors"]["links_differ"] = differ
    return mutate


@scenario("nb_links_differ_in_seed_1")
def _nb_links_differ_in_seed_1(spec):
    return links_differ_in(1)


C_INDEX = STAGES.index("r2") - 1                 # c = 2 of the baseline: its column in the stages none .. r8


def heads_of_draws(bundle, dense_share) -> None:
    """Per-head arrays for two query heads of which every draw covers head 1 only: the draws
    remove nothing in head 0, and in head 1 twice the layer damage of the plant (so that the
    mean over the heads is the layer value ``ka_damage``); the dense blocks' damage of head h at
    stage k (none .. r8) is the layer damage of the block at that stage times
    ``dense_share[k, h]`` (each row averages to 1, so the mean over the heads is the layer
    damage).  Head 0 is covered in no draw, so its dense blocks have no comparison set (matched
    in fewer than half of the draws), and ``uncovered_damage_share`` is what they carry of the
    damage S_KA(nichts): max(S_0, 0) / (max(S_0, 0) + max(S_1, 0)) with S_h the dense blocks'
    damage of head h at the stage nichts.  The other layer arrays stay those of the plant."""
    nb = bundle["neighbors"]
    dmg = np.asarray(nb["ka_damage"], dtype=np.float64)                     # [S, n, 6]
    head = np.zeros((*dmg.shape, 2))
    head[..., 1] = 2.0 * dmg
    covered = np.zeros((*dmg.shape[:2], 2), dtype=bool)
    covered[..., 1] = True
    ka = np.asarray(bundle["blocks"]["A2"]["primary"]["kl_stage"]["KA"], dtype=np.float64)
    layer = (ka[:, 1:] - ka[:, :1]).mean(axis=2)                              # [S, 6]
    share = np.asarray(dense_share, dtype=np.float64)
    assert share.shape == (6, 2) and np.allclose(share.mean(axis=1), 1.0, rtol=0, atol=1e-15)
    dense = layer[:, :, None] * share[None]                                   # [S, 6, 2]
    s_none = np.maximum(dense[:, 0], 0.0)                                     # [S, 2]
    nb.update(ka_damage_head=head, covered=covered, ka_dense_head=dense,
              uncovered_damage_share=s_none[:, 0] / s_none.sum(axis=1))


# The two directions in which the comparison over the covered heads (section 6, "Nachbarn", wave 2b) and the
# comparison over the layer (the rule before wave 2b) disagree.  Every draw covers head 1 only; the neighbours keep
# the same share of their removal damage at c = 2 in head 1 as in the layer; the dense blocks keep 5 % in the layer,
# and head 0, covered in no draw, carries 40 % of their removal damage (testable: at most half).
NB_RESIDUAL_HEAD_1 = {"nb_partially_covered": 0.07, "nb_partially_covered_reverse": 0.03}    # rho_j of every draw
DENSE_SHARE_HEAD_1 = {"nb_partially_covered": (1.2, 1.9), "nb_partially_covered_reverse": (1.2, 0.4)}


def partially_covered(name: str):
    """The plant of ``name``: every draw keeps ``NB_RESIDUAL_HEAD_1[name]`` of its removal damage at
    c = 2; ``DENSE_SHARE_HEAD_1[name]`` = (n_1, c_1) is the dense blocks' damage in head 1 at the
    stage nichts and at c = 2 in units of the layer's (head 0 has 2 - n_1 and 2 - c_1, so that the
    mean over the two heads is the layer value), so that in head 1 they keep c_1 / n_1 x 5 % and
    head 0 carries (2 - n_1) / 2 of their damage S_KA(nichts)."""
    n_1, c_1 = DENSE_SHARE_HEAD_1[name]

    def plant(spec):
        spec["neighbors"]["rho"][:, :, RESIDUAL_INDEX[2]] = NB_RESIDUAL_HEAD_1[name]
        share = np.ones((6, 2))
        share[0], share[C_INDEX] = (2.0 - n_1, n_1), (2.0 - c_1, c_1)
        return lambda bundle: heads_of_draws(bundle, share)
    return plant


for _name in NB_RESIDUAL_HEAD_1:
    scenario(_name)(partially_covered(_name))


def sink_head(share: float):
    """Head 0 is a sink: its dense block has no credit, so no draw has a set for it (head 0 is
    covered in no draw) while the credit share without comparison set stays 0; at every stage it
    carries ``share`` of the dense blocks' damage, so that in head 1 the blocks keep the
    layer's residual.  ``uncovered_damage_share`` = ``share`` (:func:`heads_of_draws`)."""
    return lambda bundle: heads_of_draws(bundle, np.tile([2 * share, 2 * (1 - share)], (6, 1)))


for _pct in (60, 50, 40):
    scenario(f"nb_sink_head_{_pct}")(lambda spec, share=_pct / 100: sink_head(share))


# --------------------------------------------------------------------------- running a scenario
@functools.lru_cache(maxsize=None)
def bundle(name: str) -> dict:
    fn, n_seeds = SCENARIOS[name]
    spec = default_spec(n_seeds)
    return build(spec, fn(spec))


@functools.lru_cache(maxsize=None)
def result(name: str) -> dict:
    b = copy.deepcopy(bundle(name))
    if threadpool_limits is None:
        return endpoints.analyse(b, reps=REPS, reps_median=REPS_MEDIAN)
    with threadpool_limits(limits=1, user_api="blas"):
        return endpoints.analyse(b, reps=REPS, reps_median=REPS_MEDIAN)


def state(name: str, condition: str) -> str:
    return result(name)["conditions"][condition]


def few(name: str) -> dict:
    return result(name)["main"]["few_components"]


def m_star(name: str) -> set:
    return set(result(name)["main"]["gap"]["M_star"])


class Facts:
    """The quantities of section 3 as point estimates, straight from the arrays of a bundle.
    Ratios without a seed are formed from the means of numerator and denominator over seeds."""

    def __init__(self, name: str):
        b = bundle(name)
        self.arms, self.block, self.chain = b["arms"], b["blocks"]["A2"]["primary"], b["chain"]

    def kl(self, arm, m):                                   # KL_m(arm, seed)
        return self.arms[arm]["kl"]["primary"][m].mean(axis=1)

    def objective(self, arm):
        return self.arms[arm]["objective"]

    def gap(self, m):                                       # L_m(seed)
        return self.kl("A1", m) - self.kl("A2", m)

    def rel_gap(self, m):                                   # l_m
        return self.gap(m).mean() / self.kl("A1", m).mean()

    def rel_gap_seed(self, m):                              # l_m(seed); KL_m(A1, seed) is positive
        return self.gap(m) / self.kl("A1", m)

    def dc_seed(self, side):                                # DC(seed); side 0 = q, 1 = k
        return self.block["dc_num"][:, side].sum(axis=1) / self.block["dc_den"].sum()

    def damage(self, m, stage="none"):                      # S_m(stage, seed)
        arr = self.block["kl_stage"][m]
        return (arr[:, STAGES.index(stage)] - arr[:, 0]).mean(axis=1)

    def damage_ratio_seed(self, m):                         # S_m(nichts, seed) / KL_m(A2, seed)
        return self.damage(m) / self.kl("A2", m)

    def damage_ratio(self, m):
        return self.damage(m).mean() / self.kl("A2", m).mean()

    def rho(self, m, stage):                                # rho_m(stage)
        return self.damage(m, stage).mean() / self.damage(m).mean()

    def has_dense(self):
        return self.block["n_dense"].sum(axis=1) > 0

    def parity(self, arm):                                  # section 6, "Budget-Parität"
        b = self.chain["budget"][arm]
        return bool((b["active_ratio_stream"] <= 1.02).all() and (b["head_ratio_max"] <= 1.10).all()
                    and (b["active_ratio_eval"] <= 1.10).all())


def seed_criterion(x, y) -> tuple[bool, bool, bool]:
    """Section 4, "Seed-Kriterium", clause by clause: (1) every difference has the sign of the mean
    difference, (2) the mean difference exceeds the pooled standard deviation over seeds within the
    two series, (3) the paired t-test rejects at the two-sided 5 % level.  A plant must not depend
    on whether the standard deviation divides by n or by n - 1."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    d = x - y
    mean = d.mean()
    signs = bool(mean != 0 and np.all(np.sign(d) == np.sign(mean)))
    pooled = [bool(abs(mean) > np.sqrt((x.var(ddof=k) + y.var(ddof=k)) / 2)) for k in (0, 1)]
    assert pooled[0] == pooled[1], "the plant sits at the edge of clause (2)"
    paired = bool(abs(mean) > T975[d.size - 1] * d.std(ddof=1) / np.sqrt(d.size))
    return signs, pooled[1], paired


MET = (True, True, True)


# --------------------------------------------------------------------------- the factory itself
def test_factory_plants_exact_point_estimates():
    spec = default_spec()
    f = Facts("baseline")
    for m in MEASURES:
        np.testing.assert_allclose(f.kl("A1", m), BASE[m] * spec["kl"]["A1"][m], rtol=1e-12)
        np.testing.assert_allclose(f.rel_gap_seed(m), 0.40, rtol=1e-12)
        np.testing.assert_allclose(f.damage_ratio_seed(m), 0.80, rtol=1e-9)
        np.testing.assert_allclose(f.damage(m, "r8") / f.damage(m), 0.02, rtol=1e-9)
    np.testing.assert_allclose(f.dc_seed(0), 0.60, rtol=1e-12)
    np.testing.assert_allclose(f.dc_seed(1), 0.40, rtol=1e-12)
    assert all((v > 0).all() for arm in f.arms.values() for v in arm["kl"]["primary"].values())
    # A2 is trained out: its objective is below A1's, and A2dense is not below A2 by the seed criterion
    assert (f.objective("A2") < f.objective("A1")).all()
    assert seed_criterion(f.objective("A2"), f.objective("A2dense"))[0] is False


def test_factory_follows_the_convention_for_a_seed_without_dense_neuron():
    # bundle layout: "a seed without dense neuron holds the intact value at every stage and zeros in dc_num"
    block = bundle("e1_two_of_three_seeds_dense")["blocks"]["A2"]["primary"]
    assert block["n_dense"][2].sum() == 0 and not block["dc_num"][2].any()
    for m in MEASURES:
        assert (block["kl_stage"][m][2] == block["kl_stage"][m][2, :1]).all()
        assert (block["kl_stage"][m][0, 1] != block["kl_stage"][m][0, 0]).all()


def test_baseline_bundle_is_a_clear_yes():
    # Section 7, rule 4: "Sind alle sechs erfüllt: Ja, solange keine Variante einer Bedingung widerspricht."
    res = result("baseline")
    assert set(res["chain"].values()) == {PASS}
    assert all(v["ran"] for v in res["variants"].values())
    assert set(res["conditions"].values()) == {PASS}
    assert res["verdict"] == JA
    assert res["family_sizes"]["main"] == 52          # section 5, "Hauptfamilie"


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_planted_statements_are_far_from_the_decision_edge(name):
    # Section 4, "Belegt": Holm-adjusted p below 0.05 in the family of 52.  Every test of E1, E2 and
    # E4 is planted either clearly established or clearly not, so that no state depends on luck.
    table = result(name)["tests"]["main"]
    keys = ["main:DC_q", "main:DC_k"] + [f"main:{t}_{m}" for m in MEASURES for t in ("L", "l", "S", "SK", "rho8")]
    for key in keys:
        if key in table:
            p_adj = table[key]["p_adj"]
            assert np.isnan(p_adj) or p_adj < 0.03 or p_adj > 0.25, (key, p_adj)


# --------------------------------------------------------------------------- E1 Dauerfeuer in Arm 2
def test_e1_fulfilled_in_the_baseline():
    # Section 5, E1, row "erfüllt": "A2 hat in jedem Seed ein dichtes Neuron, und (a) für eine Seite
    # ist DC > 0,05 belegt, oder (b) für ein Maß ist S_m(nichts) / KL_m(A2) > 0,10 belegt."
    assert state("baseline", E1) == PASS


def test_e1_fulfilled_by_credit_alone():
    # E1 "erfüllt", route (a) on one side only: DC_K = 0.30, DC_Q = 0.01, removal costs 3 % of KL(A2)
    f = Facts("e1_credit_only")
    assert (f.dc_seed(1) > 0.05).all() and (f.dc_seed(0) < 0.05).all()
    assert all((f.damage_ratio_seed(m) < 0.10).all() for m in MEASURES)
    assert state("e1_credit_only", E1) == PASS


def test_e1_fulfilled_by_removal_damage_alone():
    # E1 "erfüllt", route (b): "für ein Maß ist S_m(nichts) / KL_m(A2) > 0,10 belegt"; credit share 1 %
    f = Facts("e1_damage_only")
    assert (f.dc_seed(0) < 0.05).all() and (f.dc_seed(1) < 0.05).all()
    assert all((f.damage_ratio_seed(m) > 0.10).all() for m in MEASURES)
    assert state("e1_damage_only", E1) == PASS


def test_e1_fulfilled_by_removal_damage_on_one_measure():
    # E1 "erfüllt", route (b) needs one measure: KN costs 80 % of KL(A2), KA 3 %, credit share 1 %
    f = Facts("e1_damage_only_on_kn")
    assert (f.damage_ratio_seed("KN") > 0.10).all() and (f.damage_ratio_seed("KA") < 0.10).all()
    assert state("e1_damage_only_on_kn", E1) == PASS


def test_e1_open_when_the_credit_share_is_above_but_not_established():
    # E1 "erfüllt", route (a): "... ist DC > 0,05 belegt".  DC = 0.08 in every seed on both sides, but
    # 99 % of the dense credit comes from four documents; route (b) fails (3 % of KL(A2)).
    # Section 0: "„Nicht gezeigt“ ist nie ein Nein."
    f = Facts("e1_credit_above_but_not_established")
    np.testing.assert_allclose([f.dc_seed(0), f.dc_seed(1)], 0.08, rtol=1e-9)
    assert state("e1_credit_above_but_not_established", E1) in OPEN


def test_e1_refuted_when_no_seed_has_a_dense_neuron():
    # E1 "widerlegt": "A2 hat in keinem Seed ein dichtes Neuron."
    assert not Facts("e1_no_dense_anywhere").has_dense().any()
    assert state("e1_no_dense_anywhere", E1) == FAIL


def test_no_dense_neuron_anywhere_is_a_no():
    # Section 7, rule 3: "Ist eine Bedingung widerlegt: Nein, solange mindestens einer widerlegten
    # Bedingung keine Variante widerspricht."  Every budget arm and every definition of "dense" is
    # planted without dense neuron, so no variant contradicts.
    res = result("e1_no_dense_anywhere")
    assert res["verdict"] == NEIN and E1 in res["rests_on"]


def test_e1_refuted_by_small_credit_and_small_damage():
    # E1 "widerlegt": "Für beide Seiten ist DC < 0,05 belegt, und für beide Maße ist
    # S_m(nichts) / KL_m(A2) < 0,10 belegt."
    f = Facts("e1_small_credit_small_damage")
    assert f.has_dense().all()
    assert (f.dc_seed(0) < 0.05).all() and (f.dc_seed(1) < 0.05).all()
    assert all((f.damage_ratio_seed(m) < 0.10).all() for m in MEASURES)
    assert state("e1_small_credit_small_damage", E1) == FAIL


def test_e1_credit_share_is_over_the_links_with_positive_mass():
    # Section 3, "Credit": "Ein Link ohne positive Masse auf einer Seite zählt für deren Mittel nicht",
    # so DC of a side is the dense credit over the strong links with positive mass on that side
    # (dc_den [S, 2, D], wave 2b).  Planted: the dense neurons carry 4.5 % of the credit of all strong
    # links on both sides, removing the block costs 3 % of KL(A2).  With every link carrying mass, DC =
    # 4.5 % on both sides: E1 refuted ("Für beide Seiten ist DC < 0,05 belegt, und für beide Maße ...").
    # With 20 % of the links of every document and seed without positive mass, DC = 4.5 % / 0.8 = 5.625 %:
    # route (a), "für eine Seite ist DC > 0,05 belegt", and E1 is met.
    every, fifth = result("e1_dc_every_link_with_mass"), result("e1_dc_fifth_of_links_without_mass")
    blk = bundle("e1_dc_fifth_of_links_without_mass")["blocks"]["A2"]["primary"]
    assert blk["dc_den"].shape == (3, 2, 200)
    for i, side in enumerate(("q", "k")):
        old, new = (r["tests"]["main"][f"main:DC_{side}"]["value"] for r in (every, fifth))
        assert old == pytest.approx(0.045, rel=1e-9)
        assert new == pytest.approx(blk["dc_num"][:, i].sum() / blk["dc_den"][:, i].sum(), rel=1e-12)
        assert new / old == pytest.approx(1 / 0.8, rel=1e-12) and old < endpoints.DC_MIN < new
    assert every["conditions"][E1] == FAIL and every["main"][E1]["by_credit"] == []
    assert fifth["conditions"][E1] == PASS and fifth["main"][E1]["by_credit"] == ["q", "k"]
    assert fifth["main"][E1]["by_damage"] == every["main"][E1]["by_damage"] == []


def test_e1_not_refuted_when_the_small_credit_share_is_not_established():
    # E1 "widerlegt": "Für beide Seiten ist DC < 0,05 belegt".  DC_Q = 0.04 in every seed, but 99 %
    # of it comes from four documents; DC_K = 0.01 and the removal damage (3 %) are established.
    f = Facts("e1_small_credit_not_established")
    np.testing.assert_allclose(f.dc_seed(0), 0.04, rtol=1e-9)
    assert state("e1_small_credit_not_established", E1) in OPEN


def test_e1_not_refuted_when_the_credit_share_reaches_5_percent_in_one_seed():
    # Section 4, "In jedem Seed", applied to "DC < 0,05": DC_Q = 0.033 over the seeds, 0.08 in seed 2
    f = Facts("e1_small_credit_not_in_every_seed")
    assert f.dc_seed(0).mean() < 0.035 and f.dc_seed(0)[2] > 0.05 and (f.dc_seed(1) < 0.05).all()
    assert state("e1_small_credit_not_in_every_seed", E1) in OPEN


def test_e1_not_refuted_when_the_removal_damage_reaches_10_percent_in_one_seed():
    # Section 4, "In jedem Seed", applied to "S_m(nichts) / KL_m(A2) < 0,10": on KA 0.055 over the
    # seeds, 0.15 in seed 2
    f = Facts("e1_small_damage_not_in_every_seed")
    assert f.damage_ratio("KA") < 0.06 and f.damage_ratio_seed("KA")[2] > 0.10
    assert (f.damage_ratio_seed("KN") < 0.10).all()
    assert state("e1_small_damage_not_in_every_seed", E1) in OPEN


def test_e1_open_when_only_two_of_three_seeds_have_a_dense_neuron():
    # E1 "erfüllt" needs "in jedem Seed ein dichtes Neuron"; "widerlegt" needs "in keinem Seed" or
    # small credit and damage, and here both are large in the two seeds with a block
    f = Facts("e1_two_of_three_seeds_dense")
    assert f.has_dense().tolist() == [True, True, False]
    assert state("e1_two_of_three_seeds_dense", E1) in OPEN


def test_a_seed_with_dense_neurons_on_one_side_only_has_a_dense_neuron_and_a_block():
    # E1 "erfüllt": "ein dichtes Neuron" in every seed; E4 "erfüllt": "in jedem Seed einen dichten
    # Block" (section 3: "Der dichte Block eines Heads und einer Seite sind seine dichten Neuronen").
    # Seed 2 has four dense neurons on the query side and none on the key side.
    f = Facts("e1_one_side_dense_in_one_seed")
    assert f.has_dense().all() and (f.dc_seed(0) > 0.05).all() and f.dc_seed(1)[2] == 0
    assert state("e1_one_side_dense_in_one_seed", E1) == PASS
    assert state("e1_one_side_dense_in_one_seed", E4) == PASS


def test_e1_open_when_the_credit_share_is_below_in_one_seed():
    # Section 4, "In jedem Seed": "Jede Aussage, die eine Bedingung erfüllt oder widerlegt, muss
    # zusätzlich in jedem Seed als Punktschätzung gelten."  DC is 0.21 and 0.17 over the seeds but
    # 0.02 in seed 2; route (b) fails as well (3 % of KL(A2)).
    f = Facts("e1_credit_below_in_one_seed")
    for side in (0, 1):
        assert f.dc_seed(side).mean() > 0.15 and f.dc_seed(side)[2] < 0.05
    assert all((f.damage_ratio_seed(m) < 0.10).all() for m in MEASURES)
    assert state("e1_credit_below_in_one_seed", E1) in OPEN


def test_e1_open_when_each_side_is_below_in_a_different_seed():
    # Section 4, "In jedem Seed", applied to "(a) für eine Seite ist DC > 0,05 belegt": the statement
    # that fulfils E1 is the one about a side, and for neither side does it hold in every seed
    # (DC_Q fails in seed 2, DC_K in seed 0).  Reading taken: the same side in every seed.
    f = Facts("e1_credit_below_in_different_seeds")
    assert f.dc_seed(0)[2] < 0.05 < f.dc_seed(0)[:2].min() and f.dc_seed(1)[0] < 0.05 < f.dc_seed(1)[1:].min()
    assert state("e1_credit_below_in_different_seeds", E1) in OPEN


def test_e1_open_when_the_removal_damage_is_below_in_one_seed():
    # Section 4, "In jedem Seed", applied to route (b): S / KL(A2) is 0.56 over the seeds but 0.05
    # in seed 2; route (a) fails (credit share 1 %)
    f = Facts("e1_damage_below_in_one_seed")
    for m in MEASURES:
        assert f.damage_ratio(m) > 0.5 and f.damage_ratio_seed(m)[2] < 0.10
    assert state("e1_damage_below_in_one_seed", E1) in OPEN


def test_e1_open_when_credit_and_damage_are_below_in_different_seeds():
    # Section 4, "In jedem Seed": neither statement holds in every seed.  DC > 0.05 fails in seed 2
    # (both sides), S / KL(A2) > 0.10 fails in seed 0 (both measures); both are established over the
    # seeds.  Reading taken: one and the same statement must hold in every seed.
    f = Facts("e1_credit_and_damage_below_in_different_seeds")
    assert all(f.dc_seed(side)[2] < 0.05 < f.dc_seed(side)[:2].min() for side in (0, 1))
    assert all(f.damage_ratio_seed(m)[0] < 0.10 < f.damage_ratio_seed(m)[1:].min() for m in MEASURES)
    assert state("e1_credit_and_damage_below_in_different_seeds", E1) in OPEN


def test_e1_refuted_with_a_seed_without_dense_neuron_by_convention():
    # Section 3: "In einem Seed ohne dichtes Neuron ist DC = 0 und jeder Schaden S = 0."  Two seeds
    # with credit 1 % and damage 3 %, one seed without dense neuron: the refuting statements hold in
    # that seed too (0 < 0.05 and 0 < 0.10 * KL), so E1 is refuted by its second alternative.
    name = "e1_small_credit_small_damage_one_seed_without_dense"
    f = Facts(name)
    assert f.has_dense().tolist() == [True, True, False]
    assert f.dc_seed(0)[2] == 0 and f.dc_seed(1)[2] == 0 and all(f.damage(m)[2] == 0 for m in MEASURES)
    assert state(name, E1) == FAIL


def test_pooled_credit_share_counts_a_seed_without_dense_neuron_as_zero():
    # Section 3: "Quotienten werden aus den Mitteln von Zähler und Nenner über Seeds und Dokumente
    # gebildet" and "In einem Seed ohne dichtes Neuron ist DC = 0": DC = (0.01 + 0.01 + 0) / 3
    table = result("e1_small_credit_small_damage_one_seed_without_dense")["tests"]["main"]
    for side in ("q", "k"):
        assert table[f"main:DC_{side}"]["value"] == pytest.approx(0.02 / 3, rel=1e-9)
        assert table[f"main:DC_{side}"]["per_seed"] == pytest.approx([0.01, 0.01, 0.0], rel=1e-9)


def test_a_seed_without_dense_neuron_counts_as_zero_whatever_its_arrays_hold():
    # Section 3: "In einem Seed ohne dichtes Neuron ist DC = 0 und jeder Schaden S = 0."  The same bundle
    # as "e1_small_credit_small_damage_one_seed_without_dense", but the arrays of seed 2 hold a credit and
    # a damage anyway: every estimate is that of the clean bundle.
    clean, unclean = ("e1_small_credit_small_damage_one_seed_without_dense",
                      "e1_small_credit_small_damage_one_seed_without_dense_but_numbers")
    blk = bundle(unclean)["blocks"]["A2"]["primary"]
    assert blk["n_dense"][2].sum() == 0 and blk["dc_num"][2].any()
    assert (blk["kl_stage"]["KA"][2, 1] > blk["kl_stage"]["KA"][2, 0]).all()
    a, b = result(clean)["tests"]["main"], result(unclean)["tests"]["main"]
    for key in ("main:DC_q", "main:DC_k", *(f"main:{t}_{m}" for t in ("S", "SK", "rho8") for m in MEASURES)):
        assert b[key]["value"] == pytest.approx(a[key]["value"], rel=1e-12), key
        assert b[key]["p"] == pytest.approx(a[key]["p"], rel=1e-12), key
    assert b["main:DC_q"]["per_seed"][2] == 0.0 and b["main:S_KA"]["per_seed"][2] == 0.0
    for condition in (E1, E4):
        assert state(unclean, condition) == state(clean, condition)
    assert state(unclean, E1) == FAIL


def test_e1_refuted_when_one_side_has_no_dense_neuron_at_all():
    # Section 4, "p-Wert": "Ist der Standardfehler einer Größe null oder kleiner als 1e-12 des mittleren
    # Betrags ihrer Dokumentwerte, gilt der Perzentil-p-Wert allein."  No seed has a dense query neuron,
    # so DC_Q = 0 on every document: its standard error is zero, the percentile p-value applies alone
    # and "DC_Q < 0,05" is established.  With DC_K = 0.01 and the damage of 3 % established as well,
    # E1 is refuted by its second alternative ("beide Seiten").
    name = "e1_small_credit_small_damage_no_dense_query_neuron"
    f = Facts(name)
    assert f.has_dense().all() and not f.block["dc_num"][:, 0].any()
    row = result(name)["tests"]["main"]["main:DC_q"]
    assert row["value"] == 0.0 and row["p"] == row["p_percentile"] and np.isnan(row["p_t"])
    assert row["reject"] is True
    assert state(name, E1) == FAIL


def test_e1_not_refuted_without_dense_neuron_when_a2_is_not_trained_out():
    # Section 4, "Gelaufen, austrainiert": "Ist das Trainingsziel eines solchen Arms höher als das
    # von A1 und das Seed-Kriterium dafür erfüllt, ist er nicht austrainiert. ... Ein nicht
    # austrainierter Arm widerlegt nichts".
    f = Facts("e1_no_dense_anywhere_a2_not_trained_out")
    assert seed_criterion(f.objective("A2"), f.objective("A1")) == MET
    assert (f.objective("A2") > f.objective("A1")).all()
    assert state("e1_no_dense_anywhere_a2_not_trained_out", E1) in OPEN


def test_e1_and_e4_not_refuted_when_the_objective_of_a2_is_above_a1():
    # Section 4: "Ist das Trainingsziel eines solchen Arms höher als das von A1 und das
    # Seed-Kriterium dafür erfüllt, ist er nicht austrainiert. ... Ein nicht austrainierter Arm
    # widerlegt nichts".  The bundle of "e1_small_credit_small_damage" (E1 refuted by its second
    # alternative, E4 "verzichtbar") with A2's objective above A1's by the seed criterion.
    name = "e1_small_credit_small_damage_a2_not_trained_out"
    f = Facts(name)
    assert seed_criterion(f.objective("A2"), f.objective("A1")) == MET
    assert state("e1_small_credit_small_damage", E1) == FAIL and state("e1_small_credit_small_damage", E4) == FAIL
    assert state(name, E1) in OPEN
    assert state(name, E4) in OPEN


def test_e1_and_e4_not_refuted_when_a2dense_reaches_a_lower_objective():
    # Section 4: "Dasselbe gilt für A2, wenn A2dense die Budget-Parität einhält und ein auf diese
    # Weise kleineres Trainingsziel erreicht.  Ein nicht austrainierter Arm widerlegt nichts".
    # Without that, this bundle refutes E1 (small credit, small damage) and E4 (verzichtbar).
    name = "e1_small_credit_small_damage_a2dense_better"
    f = Facts(name)
    assert seed_criterion(f.objective("A2"), f.objective("A2dense")) == MET
    assert (f.objective("A2dense") < f.objective("A2")).all() and f.parity("A2dense")
    assert state("e1_small_credit_small_damage", E1) == FAIL and state("e1_small_credit_small_damage", E4) == FAIL
    assert state(name, E1) in OPEN
    assert state(name, E4) in OPEN


def test_an_arm_that_is_not_trained_out_can_still_fulfil():
    # Section 4 only says "Ein nicht austrainierter Arm widerlegt nichts"; the rows "erfüllt" of E1,
    # E2 and E4 do not ask for a trained-out arm
    f = Facts("baseline_a2_not_trained_out")
    assert seed_criterion(f.objective("A2"), f.objective("A1")) == MET
    for condition in (E1, E2, E4):
        assert state("baseline_a2_not_trained_out", condition) == PASS


def test_e1_and_e4_open_without_block_data():
    # Section 4, "Zustände": "Unklar ist sie auch, wenn sie sich nicht auswerten lässt, weil eine
    # Voraussetzung fehlt."
    res = result("no_blocks")
    assert res["conditions"][E1] in OPEN and res["conditions"][E4] in OPEN
    assert res["conditions"][E2] == PASS


# --------------------------------------------------------------------------- E2 Preis des Deckels
def test_e2_fulfilled_with_a_clear_gap():
    # Section 5, E2, row "erfüllt": "Es gibt ein Maß, für das L_m > 0 belegt ist, das Seed-Kriterium
    # für KL_m(A1, σ) gegen KL_m(A2, σ) erfüllt ist und l_m ≥ 0,10 gilt. M* ist die Menge dieser Maße."
    f = Facts("baseline")
    for m in MEASURES:
        assert seed_criterion(f.kl("A1", m), f.kl("A2", m)) == MET
        assert (f.rel_gap_seed(m) >= 0.10).all()
    assert state("baseline", E2) == PASS
    assert m_star("baseline") == {"KA", "KN"}


def test_e2_m_star_holds_only_the_measure_with_a_gap():
    # E2 "erfüllt": "M* ist die Menge dieser Maße."  KA has a gap of 40 %, KN one of 2 %.
    f = Facts("e2_gap_on_ka_only")
    assert f.rel_gap("KA") == pytest.approx(0.40) and f.rel_gap("KN") == pytest.approx(0.02)
    assert state("e2_gap_on_ka_only", E2) == PASS
    assert m_star("e2_gap_on_ka_only") == {"KA"}


def test_e2_m_star_leaves_out_a_measure_that_fails_the_seed_criterion():
    # E2 "erfüllt": "... das Seed-Kriterium für KL_m(A1, σ) gegen KL_m(A2, σ) erfüllt ist ...".
    # KN has a gap of 37 % over the seeds, but seed 2 has the opposite sign.
    f = Facts("e2_kn_one_seed_opposite_sign")
    assert f.rel_gap("KN") > 0.30 and seed_criterion(f.kl("A1", "KN"), f.kl("A2", "KN"))[0] is False
    assert state("e2_kn_one_seed_opposite_sign", E2) == PASS
    assert m_star("e2_kn_one_seed_opposite_sign") == {"KA"}


def test_e2_m_star_leaves_out_a_measure_whose_gap_is_below_in_one_seed():
    # Section 4, "In jedem Seed", applied to "l_m ≥ 0,10": KN meets the seed criterion and has
    # l = 0.12 over the seeds, but l = 0.089 in seed 2, so it is not one of "dieser Maße".
    f = Facts("e2_kn_gap_below_in_one_seed")
    assert seed_criterion(f.kl("A1", "KN"), f.kl("A2", "KN")) == MET
    assert f.rel_gap("KN") >= 0.12 and f.rel_gap_seed("KN")[2] < 0.09
    assert state("e2_kn_gap_below_in_one_seed", E2) == PASS
    assert m_star("e2_kn_gap_below_in_one_seed") == {"KA"}


def test_e2_fulfilled_by_a_gap_of_12_percent_that_is_not_established_above_10():
    # E2 "erfüllt": "... l_m ≥ 0,10 gilt": a point estimate, unlike "L_m > 0 belegt".  l = 0.12 in
    # every seed; the document noise leaves L > 0 established but l > 0.10 far from established.
    f = Facts("e2_gap_of_12_percent")
    for m in MEASURES:
        np.testing.assert_allclose(f.rel_gap_seed(m), 0.12, rtol=1e-9)
        assert seed_criterion(f.kl("A1", m), f.kl("A2", m)) == MET
    table = result("e2_gap_of_12_percent")["tests"]["main"]
    assert all(table[f"main:L_{m}"]["reject"] for m in MEASURES)
    assert not any(table[f"main:l_{m}"]["reject"] for m in MEASURES)
    assert state("e2_gap_of_12_percent", E2) == PASS
    assert m_star("e2_gap_of_12_percent") == {"KA", "KN"}


def test_e2_open_when_the_gap_is_not_established():
    # E2 "erfüllt": "... für das L_m > 0 belegt ist ...".  l = 0.20 in every seed and the seed
    # criterion is met, but 95 % of KL(A2) comes from four documents.
    f = Facts("e2_gap_not_established")
    for m in MEASURES:
        np.testing.assert_allclose(f.rel_gap_seed(m), 0.20, rtol=1e-9)
        assert seed_criterion(f.kl("A1", m), f.kl("A2", m)) == MET
    assert state("e2_gap_not_established", E2) in OPEN
    assert m_star("e2_gap_not_established") == set()


def test_e2_open_when_the_spread_between_seeds_is_large():
    # Section 4, "Seed-Kriterium", clause (2): "der Betrag der mittleren Differenz größer ist als die
    # gepoolte Standardabweichung über die Seeds innerhalb der beiden Reihen".  Gap 0.4 to 0.6 in
    # every seed, but KL(A1) runs from 1 to 3 over the seeds.
    f = Facts("e2_large_spread_between_seeds")
    for m in MEASURES:
        assert seed_criterion(f.kl("A1", m), f.kl("A2", m)) == (True, False, True)
        assert (f.rel_gap_seed(m) >= 0.19).all()
    assert state("e2_large_spread_between_seeds", E2) in OPEN
    assert m_star("e2_large_spread_between_seeds") == set()


def test_e2_open_when_one_seed_has_the_opposite_sign():
    # "Seed-Kriterium", clause (1): "jede Differenz x(σ) − y(σ) das Vorzeichen der mittleren Differenz hat"
    f = Facts("e2_one_seed_opposite_sign")
    for m in MEASURES:
        assert seed_criterion(f.kl("A1", m), f.kl("A2", m))[0] is False
        assert f.rel_gap(m) > 0.30
    assert state("e2_one_seed_opposite_sign", E2) in OPEN


def test_e2_open_when_the_gap_is_below_10_percent_in_one_seed():
    # Section 4, "In jedem Seed", applied to "l_m ≥ 0,10"; read without division (section 3) as
    # L_m(σ) ≥ 0.10 * KL_m(A1, σ).  The seed criterion is met and l = 0.12 over the seeds.
    f = Facts("e2_gap_below_in_one_seed")
    for m in MEASURES:
        assert seed_criterion(f.kl("A1", m), f.kl("A2", m)) == MET
        assert f.rel_gap(m) >= 0.12
        assert f.gap(m)[2] < 0.09 * f.kl("A1", m)[2] and (f.gap(m)[:2] >= 0.13 * f.kl("A1", m)[:2]).all()
    assert state("e2_gap_below_in_one_seed", E2) in OPEN


def test_e2_open_when_the_paired_t_test_fails_with_three_seeds():
    # "Seed-Kriterium", clause (3): "ein gepaarter t-Test der Differenzen zweiseitig auf dem
    # 5-%-Niveau verwirft".  Gaps 0.2, 0.6, 0.4: t = 3.46 against 4.30 with two degrees of freedom.
    f = Facts("e2_three_seeds_weak_paired_t")
    for m in MEASURES:
        assert seed_criterion(f.kl("A1", m), f.kl("A2", m)) == (True, True, False)
    assert state("e2_three_seeds_weak_paired_t", E2) in OPEN


def test_e2_fulfilled_when_five_seeds_carry_the_paired_t_test():
    # Section 2: "Alle Regeln gelten unverändert für mehr Seeds."  Gaps 0.2, 0.6, 0.4, 0.2, 0.6:
    # t = 4.47 against 2.78 with four degrees of freedom; the first three seeds alone fail (above).
    f = Facts("e2_five_seeds_paired_t")
    for m in MEASURES:
        assert seed_criterion(f.kl("A1", m), f.kl("A2", m)) == MET
    assert state("e2_five_seeds_paired_t", E2) == PASS
    assert m_star("e2_five_seeds_paired_t") == {"KA", "KN"}


def test_e2_refuted_by_an_established_gap_of_two_percent():
    # E2 "widerlegt": "Für beide Maße ist l_m < 0,10 belegt. A2 ist austrainiert und nutzt sein
    # Budget: In jedem Seed hat es auf dem zurückgehaltenen Strom je Seite mindestens 95 % der aktiven
    # Neuronen pro Token von A1. Für kein Maß ist L_m < 0 belegt."
    f = Facts("e2_small_gap")
    for m in MEASURES:
        np.testing.assert_allclose(f.rel_gap_seed(m), 0.02, rtol=1e-9)
    assert (f.objective("A2") < f.objective("A1")).all()
    assert seed_criterion(f.objective("A2"), f.objective("A2dense"))[0] is False
    assert (f.chain["budget"]["A2"]["active_ratio_stream"] >= 0.95).all()
    assert state("e2_small_gap", E2) == FAIL


def test_an_established_small_gap_is_a_no():
    # Section 7, rule 3; section 8: "Eine belegte Lücke unter 10 % ist ein Nein".  The 5 % pair, the
    # other windows and the dense-start arm carry the same 2 %, so no variant contradicts.  E3 and
    # Kapazität need "E2 erfüllt" and cannot be refuted, E1 and E4 are fulfilled.
    res = result("e2_small_gap")
    assert res["verdict"] == NEIN and res["rests_on"] == [E2]


def test_e2_not_refuted_when_a2_leaves_its_budget_unused_in_one_seed():
    # E2 "widerlegt": "... In jedem Seed ... je Seite mindestens 95 % der aktiven Neuronen pro Token von A1."
    ratio = bundle("e2_small_gap_budget_unused")["chain"]["budget"]["A2"]["active_ratio_stream"]
    assert ratio[1, 1] == 0.90 and (np.delete(ratio.ravel(), 3) == 1.0).all()
    assert state("e2_small_gap_budget_unused", E2) in OPEN


def test_e2_refuted_when_a2_uses_exactly_95_percent():
    # E2 "widerlegt": "mindestens 95 %"
    assert state("e2_small_gap_budget_at_95", E2) == FAIL


def test_e2_budget_use_is_judged_on_the_held_out_stream_and_the_evaluation_documents():
    # E2 "widerlegt": "In jedem Seed hat es auf dem zurückgehaltenen Strom je Seite mindestens 95 %
    # der aktiven Neuronen pro Token von A1", and since wave 3b (R.4) "... und auf den
    # Auswertungsdokumenten je Seite mindestens 95 % der aktiven Neuronen von A1."  On the evaluation
    # documents A2 has only 80 % of A1's active neurons, on the held-out stream 100 %: before wave 3b
    # E2 was refuted, now it is unclear.
    b = bundle("e2_small_gap_few_active_on_eval_docs")["chain"]["budget"]["A2"]
    assert (b["active_ratio_eval"] == 0.80).all() and (b["active_ratio_stream"] == 1.0).all()
    assert state("e2_small_gap_few_active_on_eval_docs", E2) == UNCLEAR
    gap = result("e2_small_gap_few_active_on_eval_docs")["main"]["gap"]
    assert gap["budget_arm_uses_budget"] is True and gap["eval_budget_used"] is False and gap["eval_ratio_ok"] is True


@pytest.mark.parametrize("name, want, ratio_ok, used", [
    ("baseline", PASS, True, True),
    ("baseline_eval_at_105", PASS, True, True),
    ("baseline_eval_above_105_in_one_seed", UNCLEAR, False, True),
    ("baseline_eval_unknown", UNCLEAR, None, None),
    ("e2_small_gap", FAIL, True, True),
    ("e2_small_gap_eval_at_95", FAIL, True, True),
    ("e2_small_gap_eval_below_95_in_one_seed", UNCLEAR, True, False),
    ("e2_small_gap_eval_unknown", UNCLEAR, None, None),
])
def test_e2_needs_the_budget_arm_within_5_percent_of_a1_on_the_evaluation_documents(name, want, ratio_ok, used):
    # wave 3b R.4 (section 5, E2): "erfüllt" needs "A2 hat auf den Auswertungsdokumenten (primäres Fenster) in
    # jedem Seed je Seite höchstens 105 % der aktiven Neuronen von A1; liegt es darüber, ist E2 höchstens
    # unklar"; "widerlegt" needs "auf den Auswertungsdokumenten je Seite mindestens 95 %".  The bounds belong to
    # their side (105 % and 95 % themselves are inside); one value above 105 % (below 95 %) in one seed and
    # side is enough; an unknown value lets neither row hold (section 4, "Fehlende Werte").  The baseline has a
    # clear gap of 40 %, e2_small_gap one of 2 %.
    res = result(name)
    assert res["conditions"][E2] == want, res["conditions"]
    gap = res["main"]["gap"]
    assert gap["eval_ratio_ok"] is ratio_ok and gap["eval_budget_used"] is used, gap
    assert (gap["M_star"] == ["KA", "KN"]) is (want == PASS), gap


def test_r3_the_removal_damage_is_compared_with_half_the_gap_seed_by_seed():
    # wave 3b R.3: the details hold per measure in M_L (wave 3e A.2; here M_L = M*, E2 is met) and per seed
    # [S_m(nichts, σ), L_m(σ)], by hand from the bundle: S the mean over documents of KL_m with the block removed
    # minus KL_m intact (A2, primary block), L the mean KL_m of A1 minus that of A2.  In
    # "r3_damage_half_the_gap_in_one_seed" seed 2 has S = 0.566 L, the seeds 0 and 1 S = 0.405 L: neither "in
    # jedem Seed S < 0,5 L" nor "in jedem Seed S ≥ 0,5 L".
    name = "r3_damage_half_the_gap_in_one_seed"
    f, half = Facts(name), result(name)["main"]["removal_against_gap"]
    assert half["M_L"] == ["KA", "KN"]
    for m in MEASURES:
        np.testing.assert_allclose(np.asarray(half["per_seed"][m]), np.column_stack([f.damage(m), f.gap(m)]),
                                   rtol=1e-12)
        ratio = f.damage(m) / f.gap(m)
        np.testing.assert_allclose(ratio, [0.05 * 0.89 / 0.11, 0.05 * 0.89 / 0.11, 0.07 * 0.89 / 0.11], rtol=0.03)
    assert half["below_half_gap"] is False and half["below_half_gap_with_block"] is False, half
    assert half["at_least_half_gap"] == [], half
    every = result("r3_damage_half_the_gap_in_every_seed")["main"]["removal_against_gap"]
    assert every["at_least_half_gap"] == ["KA", "KN"] and every["below_half_gap"] is False, every
    below = result("r3_damage_below_half_the_gap")["main"]["removal_against_gap"]
    assert below["at_least_half_gap"] == [] and below["below_half_gap"] is True, below


@pytest.mark.parametrize("name, e1, e4, m_d", [
    ("r3_damage_below_half_the_gap", FAIL, FAIL, []),
    ("r3_damage_half_the_gap_in_one_seed", UNCLEAR, UNCLEAR, []),
    ("r3_damage_half_the_gap_in_every_seed", UNCLEAR, PASS, ["KA", "KN"]),
    ("r3_damage_half_the_gap_irreplaceable", UNCLEAR, FAIL, ["KA", "KN"]),
])
def test_r3_a_removal_damage_of_half_the_gap_is_neither_small_nor_dispensable(name, e1, e4, m_d):
    # wave 3b R.3 (section 5): E1 "widerlegt" and E4 "verzichtbar" need in addition "für jedes Maß in M* gilt in
    # jedem Seed S_m(nichts, σ) < 0,5 · L_m(σ)", and "Zu M_D gehört außerdem jedes Maß in M*, für das in jedem
    # Seed S_m(nichts, σ) ≥ 0,5 · L_m(σ) gilt".  Every scenario has 1 % of the credit on each side and a removal
    # damage below 10 % of KL(A2) (5 % or 7 %), so that before wave 3b E1 was refuted (small credit and small
    # damage) and E4 refuted as dispensable in all four.  Now:
    # - S = 0.405 L in every seed: both refutations stand;
    # - S ≥ 0.5 L in one seed only: neither refutation stands, and M_D gets no measure: E1 and E4 unclear;
    # - S = 0.566 L in every seed: M_D = {KA, KN}, whose residual at rank 8 is 2 % (REPLACEABLE): E4 is met;
    # - the same with a residual of 50 % at rank 8 (IRREPLACEABLE): E4 refuted as irreplaceable.
    f, res = Facts(name), result(name)
    assert all((f.damage_ratio_seed(m) < 0.10).all() and (f.dc_seed(side) < 0.05).all()
               for m in MEASURES for side in (0, 1))
    assert res["conditions"][E2] == PASS and res["main"]["gap"]["M_star"] == ["KA", "KN"], res["conditions"]
    assert res["main"]["gap"]["M_L"] == ["KA", "KN"], res["main"]["gap"]
    assert res["conditions"][E1] == e1 and res["conditions"][E4] == e4, res["conditions"]
    det = res["main"]["few_components"]
    assert det["M_D"] == m_d and det["dispensable"] is (name == "r3_damage_below_half_the_gap"), det
    if e4 == PASS:
        assert det["replaceable"] is True and det["c_per_seed"] == [2, 2, 2], det
    # the dense set by window has no E2 of its own: it reads M_L of the main analysis (R.3, wave 3e A.2)
    win = res["variants"]["dense_by_window"]["details"]["dense_win512"]["removal_against_gap"]
    assert win["M_L"] == ["KA", "KN"], win
    assert res["variants"]["dense_by_window"]["readings"]["dense_win512"] == {E1: e1, E4: e4}, res["variants"]["dense_by_window"]


def test_r3_m_d_grows_over_the_seeds_with_a_dense_block():
    # wave 3b R.3 (section 5, E4): "Zu M_D gehört außerdem jedes Maß in M*, für das in jedem Seed S_m(nichts, σ) ≥
    # 0,5 · L_m(σ) gilt", read with the sentence after the table of E4: "„A2 hat in jedem Seed einen dichten Block“
    # meint alle Seeds; in den übrigen Klauseln meint „in jedem Seed“ die Seeds mit dichtem Block" (review of wave
    # 3b, R-T1).  The irreplaceable world of "r3_damage_half_the_gap_irreplaceable" with seed 2 without a dense
    # neuron: there S = 0 ("In einem Seed ohne dichtes Neuron ist S_m(nichts, σ) null"), in the seeds 0 and 1
    # S = 0.566 L.  Over the seeds with block both measures join M_D, and their residual of 50 % at rank 8
    # refutes E4 as irreplaceable; E1 is unclear (not every seed has a dense block, and S < 0.5 L does not hold in
    # every seed): "Nein", resting on E4.  Read over every seed, M_D would stay empty, E4 unclear and the verdict
    # "nicht entscheidbar".
    name = "r3_damage_half_the_gap_irreplaceable_seed_2_without_block"
    f, res = Facts(name), result(name)
    assert f.has_dense().tolist() == [True, True, False]
    half = res["main"]["removal_against_gap"]
    for m in MEASURES:
        np.testing.assert_allclose(np.asarray(half["per_seed"][m]), np.column_stack([f.damage(m), f.gap(m)]),
                                   rtol=1e-12)
        assert f.damage(m)[2] == 0.0
        np.testing.assert_allclose(f.damage(m)[:2] / f.gap(m)[:2], 0.07 * 0.89 / 0.11, rtol=0.03)
    assert half["M_L"] == ["KA", "KN"] and half["at_least_half_gap"] == ["KA", "KN"], half
    assert half["below_half_gap"] is False and half["below_half_gap_with_block"] is False, half
    det = res["main"]["few_components"]
    assert det["M_D"] == ["KA", "KN"] and det["irreplaceable"] is True and det["dispensable"] is False, det
    assert res["conditions"][E1] == UNCLEAR and res["conditions"][E4] == FAIL, res["conditions"]
    assert res["verdict"] == NEIN and res["rests_on"] == [E4], (res["verdict"], res["reasons"])


@pytest.mark.parametrize("damage, below, below_with_block, at_least", [
    ((0.25, 0.25, 0.25), False, False, ["KA", "KN"]),
    ((0.2499999, 0.2499999, 0.2499999), True, True, []),
    ((0.25, 0.25, None), False, False, ["KA", "KN"]),
    ((0.2499999, 0.2499999, None), True, True, []),
], ids=["half_in_every_seed", "just_below_half_in_every_seed", "half_seed_2_without_block",
        "just_below_half_seed_2_without_block"])
def test_r3_the_bound_is_half_the_gap_exactly(damage, below, below_with_block, at_least):
    # wave 3b R.3: E1 "widerlegt" and E4 "verzichtbar" need "S_m(nichts, σ) < 0,5 · L_m(σ)"; M_D grows by
    # "S_m(nichts, σ) ≥ 0,5 · L_m(σ)" (review of wave 3b, R-T2: the bound itself).  Document means of a planted
    # scenario are exact only up to rounding, so this one test sets the numbers on a prepared bundle and asks the
    # function that computes the clauses, ``endpoints._removal_against_gap``, for the main reading: KL_m(A1) = 1 and
    # KL_m(A2) = 0.5 on every document (L = 0.5 in every seed), the block's KL 0.5 intact and 0.5 + S with the
    # block removed; 0.25, 0.5 and 0.75 are exact in binary floating point.  ``damage`` None: a seed without a dense
    # neuron (S = 0 there, its stages hold the intact value).  ``below``: "in jedem Seed S < 0,5 L" (E1);
    # ``below_with_block``: the same over the seeds with a dense block (E4); ``at_least``: the measures that join M_D.
    p = endpoints.prepare(T.make_bundle())
    rd = endpoints._main_reading(p["design"])
    blk = p["blocks"]["A2"]["primary"]
    none = STAGES.index("none")
    for m in MEASURES:
        n_docs = p["arms"]["A1"]["kl"]["primary"][m].shape[1]
        p["arms"]["A1"]["kl"]["primary"][m] = np.full((3, n_docs), 1.0)
        p["arms"]["A2"]["kl"]["primary"][m] = np.full((3, n_docs), 0.5)
        stage = np.full(blk["kl_stage"][m].shape, 0.5)
        for seed, s in enumerate(damage):
            stage[seed, none] = 0.5 + (0.0 if s is None else s)
        blk["kl_stage"][m] = stage
    blk["n_dense"] = np.array(blk["n_dense"], dtype=np.float64)
    blk["n_dense"][[s is None for s in damage]] = 0
    assert (blk["n_dense"].sum(axis=1)[:2] > 0).all()
    half = endpoints._removal_against_gap(p, rd, blk, ["KA", "KN"])
    want = [0.0 if s is None else s for s in damage]
    for m in MEASURES:
        got = np.asarray(half["per_seed"][m])                  # [S_m(nichts, σ), L_m(σ)] per seed
        assert got[:, 1].tolist() == [0.5, 0.5, 0.5], half["per_seed"]
        if 0.25 in damage:                                     # the bound itself: S = 0.25 = 0.5 · L, no rounding
            assert got[:, 0].tolist() == want, half["per_seed"]
        else:
            np.testing.assert_allclose(got[:, 0], want, rtol=1e-12, atol=0)
    assert half["below_half_gap"] is below and half["below_half_gap_with_block"] is below_with_block, half
    assert half["at_least_half_gap"] == at_least, half


# The clause of E1 "widerlegt" and E4 "verzichtbar" and the growth of M_D measure the removal damage against the
# gaps that are shown, M_L, not against M* (wave 3e A.2, review of wave 3b R.3, spec concern 2): M_L holds every
# measure whose gap passes the test that E2 applies to the gap ("L_m > 0 belegt" in every seed, and the seed
# criterion of the rule in force), without E2's further conditions (the budget arm's active neurons on the
# evaluation documents, the lock "L_m < 0 belegt", SESOI).  M* is empty whenever E2 is not met, so with M* a removal
# that costs more than half of a gap that is shown counted as small as soon as E2 failed for another reason.
A2_E2_FAILS_FOR_ANOTHER_REASON = {
    # name: (the measures of M_L, the reason E2 is not met)
    "a2_half_the_gap_e2_fails_by_parity": (["KA", "KN"], "eval_ratio_above_105"),
    "a2_half_the_gap_e2_eval_unknown": (["KA", "KN"], "eval_ratio_unknown"),
    "a2_half_the_gap_on_ka_e2_fails_by_the_lock": (["KA"], "lock"),
}


@pytest.mark.parametrize("name", list(A2_E2_FAILS_FOR_ANOTHER_REASON))
def test_a2_removal_of_half_a_shown_gap_is_not_small_when_e2_fails_for_another_reason(name):
    # The world of "r3_damage_half_the_gap_in_every_seed" (gap 11 %, S = 0.566 L in every seed, 1 % of the credit on
    # each side, removal damage 7 % of KL(A2)), with E2 not met for one reason that is not the gap:
    # - A2 has 110 % of A1's active neurons on the evaluation documents in every seed and side: above the 105 % of
    #   E2 "erfüllt" (section 5, E2: "liegt es darüber, ist E2 höchstens unklar"), within the 110 % of the budget
    #   parity, so the chain holds;
    # - that number is unknown in one seed and side: E2 is unclear, and the chain's budget parity cannot be checked
    #   (the verdict is "nicht entscheidbar" for the chain; the states are those of the rule all the same);
    # - on KN A2 is 30 % worse than A1 (L_KN < 0 belegt, the lock of E2); KA keeps its gap of 11 %.
    # M* is empty, M_L is not.  Before wave 3e E1 was refuted as small and E4 as dispensable in all three ("für
    # jedes Maß in M* ..." held for an empty M*), and M_D stayed empty.  Now the removal costs at least half of a gap
    # that is shown, in every seed: E1 is not refuted (unclear: the credit is small and the damage is below 10 %, so
    # the row "erfüllt" does not hold either), E4 is not refuted as dispensable, and every measure of M_L joins M_D,
    # whose residual at rank 8 is 2 % (REPLACEABLE): E4 is met.
    measures, why = A2_E2_FAILS_FOR_ANOTHER_REASON[name]
    f, res = Facts(name), result(name)
    # the states first (before wave 3e: E1 and E4 refuted, M_D empty)
    det = res["main"]["few_components"]
    assert res["conditions"][E1] == UNCLEAR and res["conditions"][E4] == PASS, res["conditions"]
    assert det["M_D"] == measures and det["dispensable"] is False, det
    assert det["replaceable"] is True and det["c_per_seed"] == [2, 2, 2], det
    gap = res["main"]["gap"]
    assert res["conditions"][E2] == UNCLEAR and gap["M_star"] == [], (res["conditions"], gap)
    assert gap["M_L"] == measures, gap
    if why == "eval_ratio_above_105":
        assert (f.chain["budget"]["A2"]["active_ratio_eval"] == 1.10).all() and f.parity("A2"), f.chain["budget"]["A2"]
        assert gap["eval_ratio_ok"] is False and gap["negative_gap_established"] == [], gap
        assert res["chain"]["budget_parity"] == PASS, res["chain"]
    elif why == "eval_ratio_unknown":
        assert gap["eval_ratio_ok"] is None and gap["negative_gap_established"] == [], gap
        assert res["chain"]["budget_parity"] == NA and res["verdict"] == UNDECIDED, res["chain"]
    else:
        assert gap["eval_ratio_ok"] is True and gap["negative_gap_established"] == ["KN"], gap
        assert (f.gap("KN") < 0).all(), f.gap("KN")
    # the other clauses of E1 "widerlegt" (small credit) and of "verzichtbar" (small damage) hold in every seed
    assert all((f.damage_ratio_seed(m) < 0.10).all() and (f.dc_seed(side) < 0.05).all()
               for m in MEASURES for side in (0, 1))
    half = res["main"]["removal_against_gap"]
    assert half["M_L"] == measures and half["at_least_half_gap"] == measures, half
    assert half["below_half_gap"] is False and half["below_half_gap_with_block"] is False, half
    for m in measures:                                   # S_m(nichts, σ) ≥ 0,5 · L_m(σ) > 0 in every seed
        np.testing.assert_allclose(np.asarray(half["per_seed"][m]), np.column_stack([f.damage(m), f.gap(m)]),
                                   rtol=1e-12)
        assert (f.gap(m) > 0).all() and (f.damage(m) >= 0.5 * f.gap(m)).all(), (f.damage(m), f.gap(m))
    # the dense set by window has no E2 of its own and reads M_L of the main analysis: neither refutation there
    window = res["variants"]["dense_by_window"]
    assert window["details"]["dense_win512"]["removal_against_gap"]["M_L"] == measures, window["details"]
    assert window["readings"]["dense_win512"] == {E1: UNCLEAR, E4: PASS}, window["readings"]


def test_a2_without_a_gap_that_is_shown_the_clause_holds_as_before():
    # The same block (S / KL(A2) = 7 %, 1 % of the credit on each side), but A2 is 2 % worse than A1 in seed 2: the
    # gap of 11 % in the seeds 0 and 1 is shown in no measure (not positive in every seed), so M_L is empty and the
    # clause is dropped ("Ist M_L leer, entfällt die Klausel"), although S ≥ 0.5 L in the seeds 0 and 1.  E1 is
    # refuted as small and E4 as dispensable, as before wave 3e (wave 3e A.2: the clause holds as before).
    name = "a2_no_gap_shown"
    f, res = Facts(name), result(name)
    for m in MEASURES:
        assert (f.damage(m)[:2] >= 0.5 * f.gap(m)[:2]).all() and f.gap(m)[2] < 0, (f.damage(m), f.gap(m))
    assert all((f.damage_ratio_seed(m) < 0.10).all() and (f.dc_seed(side) < 0.05).all()
               for m in MEASURES for side in (0, 1))
    # the states (the same before wave 3e), then the details that name M_L
    assert res["conditions"][E1] == FAIL and res["conditions"][E4] == FAIL, res["conditions"]
    det = res["main"]["few_components"]
    assert det["M_D"] == [] and det["dispensable"] is True, det
    assert res["verdict"] == NEIN and res["rests_on"] == [E1, E4], (res["verdict"], res["reasons"])
    half = res["main"]["removal_against_gap"]
    assert half["per_seed"] == {} and half["at_least_half_gap"] == [], half
    assert half["below_half_gap"] is True and half["below_half_gap_with_block"] is True, half
    gap = res["main"]["gap"]
    assert gap["M_star"] == [] and gap["M_L"] == [] and half["M_L"] == [], (gap, half)


@pytest.mark.parametrize("name, exactly_half", [("a2_exactly_half_the_gap_e2_fails_by_parity", True),
                                                ("a2_just_below_half_the_gap_e2_fails_by_parity", False)])
def test_a2_the_bound_is_half_a_shown_gap_exactly_in_the_whole_analysis(name, exactly_half):
    # Review of wave 3e, A-2: the bound itself, through the whole rule, where E2 fails by parity alone (A2 at 110 %
    # of A1's active neurons on the evaluation documents; M* empty, M_L = {KA, KN}).  Section 5 (wave 3b R.3, M_L by
    # wave 3e A.2): E1 "widerlegt" and E4 "widerlegt (verzichtbar)" need "für jedes Maß in M_L gilt in jedem Seed
    # S_m(nichts, σ) < 0,5 · L_m(σ)", and "Zu M_D gehört außerdem jedes Maß in M_L, für das in jedem Seed
    # S_m(nichts, σ) ≥ 0,5 · L_m(σ) gilt".  At S = 0,5 · L exactly ("<" fails, "≥" holds): neither refutation stands,
    # both measures join M_D, whose residual at rank 8 is 2 % (c = 2 in every seed): E4 is met, E1 unclear (small
    # credit, small damage: the row "erfüllt" does not hold either).  2^-40 below it the clause holds: E1 is refuted
    # as small, E4 as dispensable, M_D is empty, and the verdict is "Nein".  Before wave 3e the clause read M*, which
    # is empty here, so both worlds had E1 and E4 refuted (fails on the baseline at the bound).
    f, res = Facts(name), result(name)
    for m in MEASURES:                                    # the planted numbers are exact (dyadic)
        assert (f.gap(m) == EXACT_GAP * EXACT_BASE[m] * EXACT_LEVEL).all(), f.gap(m)
        assert (f.damage(m) == 0.5 * f.gap(m) - (0.0 if exactly_half else JUST_BELOW)).all(), (f.damage(m), f.gap(m))
        assert (f.damage_ratio_seed(m) < 0.07).all() and (f.dc_seed(0) < 0.05).all() and (f.dc_seed(1) < 0.05).all()
    gap = res["main"]["gap"]
    assert res["conditions"][E2] == UNCLEAR and gap["eval_ratio_ok"] is False, (res["conditions"], gap)
    assert gap["M_star"] == [] and gap["M_L"] == ["KA", "KN"], gap
    half = res["main"]["removal_against_gap"]
    for m in MEASURES:                                    # [S_m(nichts, σ), L_m(σ)] per seed, compared bit for bit
        assert half["per_seed"][m] == np.column_stack([f.damage(m), f.gap(m)]).tolist(), half["per_seed"]
    det = res["main"]["few_components"]
    if exactly_half:
        assert half["below_half_gap"] is False and half["below_half_gap_with_block"] is False, half
        assert half["at_least_half_gap"] == ["KA", "KN"], half
        assert det["M_D"] == ["KA", "KN"] and det["dispensable"] is False, det
        assert det["replaceable"] is True and det["c_per_seed"] == [2, 2, 2], det
        assert res["conditions"][E1] == UNCLEAR and res["conditions"][E4] == PASS, res["conditions"]
    else:
        assert half["below_half_gap"] is True and half["below_half_gap_with_block"] is True, half
        assert half["at_least_half_gap"] == [], half
        assert det["M_D"] == [] and det["dispensable"] is True, det
        assert res["conditions"][E1] == FAIL and res["conditions"][E4] == FAIL, res["conditions"]
        # (the blocks of A2c5 and A2dense keep the planted numbers, so the variants cap5 and start need not agree on E4)
        assert res["verdict"] == NEIN and E1 in res["rests_on"], (res["verdict"], res["reasons"])


def test_e2_not_refuted_when_the_objective_of_a2_is_above_a1():
    # Section 4: "Ist das Trainingsziel eines solchen Arms höher als das von A1 und das Seed-Kriterium
    # dafür erfüllt, ist er nicht austrainiert."  E2 "widerlegt" needs "A2 ist austrainiert".
    f = Facts("e2_small_gap_a2_objective_above_a1")
    assert seed_criterion(f.objective("A2"), f.objective("A1")) == MET
    assert state("e2_small_gap_a2_objective_above_a1", E2) in OPEN


def test_e2_refuted_when_the_objective_of_a2_is_above_a1_without_the_seed_criterion():
    # Section 4: "... und das Seed-Kriterium dafür erfüllt ...".  A2 is above A1 on average, but
    # below in seed 2, and A2dense is no better than A2: A2 counts as trained out.
    f = Facts("e2_small_gap_a2_objective_above_a1_without_criterion")
    assert f.objective("A2").mean() > f.objective("A1").mean()
    assert seed_criterion(f.objective("A2"), f.objective("A1"))[0] is False
    assert seed_criterion(f.objective("A2"), f.objective("A2dense"))[0] is False
    assert state("e2_small_gap_a2_objective_above_a1_without_criterion", E2) == FAIL


def test_e2_not_refuted_when_a2dense_reaches_a_lower_objective():
    # Section 4: "Dasselbe gilt für A2, wenn A2dense die Budget-Parität einhält und ein auf diese
    # Weise kleineres Trainingsziel erreicht."
    f = Facts("e2_small_gap_a2dense_better")
    assert seed_criterion(f.objective("A2"), f.objective("A2dense")) == MET and f.parity("A2dense")
    assert state("e2_small_gap_a2dense_better", E2) in OPEN


def test_e2_refuted_when_a2dense_is_lower_without_the_seed_criterion():
    # Section 4: "... ein auf diese Weise kleineres Trainingsziel ...": with the seed criterion met.
    # A2dense is below A2 on average, but above in seed 2.
    f = Facts("e2_small_gap_a2dense_better_without_criterion")
    assert f.objective("A2dense").mean() < f.objective("A2").mean() and f.parity("A2dense")
    assert seed_criterion(f.objective("A2"), f.objective("A2dense"))[0] is False
    assert state("e2_small_gap_a2dense_better_without_criterion", E2) == FAIL


@pytest.mark.parametrize("broken", ["active_ratio_stream", "head_ratio_max", "active_ratio_eval"])
def test_e2_refuted_when_the_better_a2dense_does_not_hold_parity(broken):
    # Section 4: "... wenn A2dense die Budget-Parität einhält ...".  Section 6, "Budget-Parität":
    # at most 102 % of A1's active neurons per token, at most 110 % of the budget per head and side
    # (held-out stream), at most 110 % of A1's active neurons on the evaluation documents.
    # A2dense breaks one of the three in one seed, so A2 counts as trained out.
    name = f"e2_small_gap_a2dense_better_without_parity_{broken}"
    f = Facts(name)
    assert seed_criterion(f.objective("A2"), f.objective("A2dense")) == MET and not f.parity("A2dense")
    assert state(name, E2) == FAIL


def test_e2_open_when_a_negative_gap_is_established_on_the_other_measure():
    # E2 "erfüllt": "Für kein Maß ist L_m < 0 belegt."  KA has a gap of 40 %, on KN A2 is 30 % worse.
    f = Facts("e2_negative_gap_on_kn")
    assert f.rel_gap("KA") == pytest.approx(0.40) and (f.gap("KN") < 0).all()
    assert state("e2_negative_gap_on_kn", E2) in OPEN


def test_e2_fulfilled_when_the_negative_gap_on_the_other_measure_is_not_established():
    # E2 "erfüllt": "Für kein Maß ist L_m < 0 belegt": only an established negative gap stands in the
    # way.  On KN A2 is 5 % worse in every seed, but 95 % of its KL comes from four documents.
    f = Facts("e2_negative_gap_on_kn_not_established")
    np.testing.assert_allclose(f.rel_gap_seed("KN"), -0.05, rtol=1e-9)
    assert state("e2_negative_gap_on_kn_not_established", E2) == PASS
    assert m_star("e2_negative_gap_on_kn_not_established") == {"KA"}


def test_e2_not_refuted_when_a_negative_gap_is_established():
    # E2 "widerlegt": "Für kein Maß ist L_m < 0 belegt."  l_KA = 0.02 and l_KN = -0.30 are both
    # established below 0.10, A2 is trained out and uses its budget.
    f = Facts("e2_small_gap_on_ka_negative_gap_on_kn")
    assert f.rel_gap("KA") == pytest.approx(0.02) and f.rel_gap("KN") == pytest.approx(-0.30)
    assert state("e2_small_gap_on_ka_negative_gap_on_kn", E2) in OPEN


def test_e2_open_for_a_gap_between_the_two_rows():
    # E2: l_m = 0.06 in every seed is below "l_m ≥ 0,10" (not erfüllt); 95 % of KL(A2) comes from
    # four documents, so "l_m < 0,10" is not established (not widerlegt).  Section 0: "Alles
    # zwischen Ja und Nein ist nicht entscheidbar."
    f = Facts("e2_gap_between_rows")
    for m in MEASURES:
        np.testing.assert_allclose(f.rel_gap_seed(m), 0.06, rtol=1e-9)
    assert state("e2_gap_between_rows", E2) in OPEN


def test_e2_not_refuted_when_the_small_gap_is_established_on_one_measure_only():
    # E2 "widerlegt": "Für beide Maße ist l_m < 0,10 belegt."  KA: 2 %, established; KN: 6 %, with
    # 95 % of KL(A2) on four documents.
    f = Facts("e2_small_gap_on_ka_noisy_gap_on_kn")
    assert f.rel_gap("KA") == pytest.approx(0.02) and f.rel_gap("KN") == pytest.approx(0.06)
    assert state("e2_small_gap_on_ka_noisy_gap_on_kn", E2) in OPEN


def test_e2_not_refuted_when_the_gap_reaches_10_percent_in_one_seed():
    # Section 4, "In jedem Seed", applied to "l_m < 0,10": l = 0.02 over the seeds, but 0.12 in seed 2
    f = Facts("e2_small_gap_not_in_every_seed")
    for m in MEASURES:
        assert f.rel_gap(m) == pytest.approx(0.02) and f.rel_gap_seed(m)[2] == pytest.approx(0.12)
    assert state("e2_small_gap_not_in_every_seed", E2) in OPEN


# --------------------------------------------------------------------------- E4 Komponentenzahl
def test_e4_fulfilled_in_the_baseline():
    # Section 5, E4, row "erfüllt": "A2 hat in jedem Seed einen dichten Block, M_D ist nicht leer, für
    # jedes Maß in M_D ist ρ_m(8) < 0,10 belegt, und die Ersetzbarkeit ist spezifisch für die dichten
    # Neuronen (Abschnitt 6, Nachbarn)."
    f = Facts("baseline")
    assert all(f.rho(m, "r8") == pytest.approx(0.02) for m in MEASURES)
    assert state("baseline", E4) == PASS
    assert set(few("baseline")["M_D"]) == {"KA", "KN"}
    assert few("baseline")["c_per_seed"] == [2, 2, 2]
    assert few("baseline")["neighbors"]["specific"] is True


def test_e4_refuted_as_dispensable():
    # E4 "widerlegt (verzichtbar)": "Für beide Maße ist S_m(nichts) / KL_m(A2) < 0,10 belegt."
    f = Facts("e1_credit_only")
    assert all((f.damage_ratio_seed(m) < 0.04).all() for m in MEASURES)
    assert state("e1_credit_only", E4) == FAIL


def test_e4_refutation_wins_where_the_block_is_dispensable_and_replaceable():
    # Section 4, "Zustände": "Wo beide Zeilen zuträfen, gilt „widerlegt“"; E4: "Die Zeilen gelten in
    # dieser Reihenfolge."  The same bundle: removal costs 3 % of KL(A2) (verzichtbar).  That damage
    # is established above 0 and gone at rank 8 (rho = 0.02, established below 0.10), every seed has
    # a block, and every comparison set keeps 80 % of its damage at every stage where the block keeps
    # at most 60 %: all the row "erfüllt" asks for, were the measures in M_D.
    f = Facts("e1_credit_only")
    b = bundle("e1_credit_only")
    assert f.has_dense().all()
    assert all((f.damage(m) > 0).all() and f.rho(m, "r8") == pytest.approx(0.02) for m in MEASURES)
    table = result("e1_credit_only")["tests"]["main"]
    assert all(table[f"main:{t}_{m}"]["reject"] for t in ("S", "SK", "rho8") for m in MEASURES)
    ka = b["neighbors"]["ka_damage"]
    assert (ka[:, :, 0] > 0.01 * f.kl("A2", "KA")[:, None]).all() and (ka[:, :, 1:] > 0.75 * ka[:, :, :1]).all()
    assert all(f.damage("KA", st).max() < 0.65 * f.damage("KA").min() for st in STAGES[2:])
    assert state("e1_credit_only", E4) == FAIL


def test_dispensable_dauerfeuer_with_small_credit_is_a_no_on_two_conditions():
    # Section 7: "bei einem Nein die widerlegten Bedingungen"
    res = result("e1_small_credit_small_damage")
    assert res["conditions"][E4] == FAIL
    assert res["verdict"] == NEIN and {E1, E4} <= set(res["rests_on"])


def test_e4_refuted_as_irreplaceable():
    # E4 "widerlegt (nicht ersetzbar)": "M_D ist nicht leer, und für jedes Maß in M_D ist ρ_m(8) > 0,10 belegt."
    f = Facts("e4_irreplaceable")
    for m in MEASURES:
        assert f.rho(m, "r8") == pytest.approx(0.50)
        assert (f.damage(m, "r8") > 0.10 * f.damage(m)).all()
    assert state("e4_irreplaceable", E4) == FAIL
    assert set(few("e4_irreplaceable")["M_D"]) == {"KA", "KN"}


def test_e4_reports_no_component_count_when_no_stage_suffices():
    # E4: "c(σ) die kleinste Stufe j mit S_m(j, σ) ≤ 0,10 · S_m(nichts, σ) für alle Maße in M_D":
    # there is none when rho stays at 50 % and above
    assert few("e4_irreplaceable")["c_per_seed"] == [None, None, None]


def test_e4_open_when_only_one_measure_of_m_d_is_irreplaceable():
    # Both refuting and fulfilling row quantify over "jedes Maß in M_D": rho_KA(8) = 0.50,
    # rho_KN(8) = 0.02, both measures in M_D
    f = Facts("e4_irreplaceable_on_ka_only")
    assert f.rho("KA", "r8") == pytest.approx(0.50) and f.rho("KN", "r8") == pytest.approx(0.02)
    assert set(few("e4_irreplaceable_on_ka_only")["M_D"]) == {"KA", "KN"}
    assert state("e4_irreplaceable_on_ka_only", E4) in OPEN


def test_e4_not_refuted_as_irreplaceable_when_a2_is_not_trained_out():
    # Section 4: "Ein nicht austrainierter Arm widerlegt nichts"
    f = Facts("e4_irreplaceable_a2_not_trained_out")
    assert seed_criterion(f.objective("A2"), f.objective("A1")) == MET
    assert state("e4_irreplaceable", E4) == FAIL
    assert state("e4_irreplaceable_a2_not_trained_out", E4) in OPEN


def test_e4_open_when_the_residual_is_below_10_percent_but_not_established():
    # E4 "erfüllt": "für jedes Maß in M_D ist ρ_m(8) < 0,10 belegt".  rho(8) = 0.08 in every seed,
    # but 99 % of the rank-8 damage comes from four documents.
    f = Facts("e4_residual_below_but_not_established")
    for m in MEASURES:
        np.testing.assert_allclose(f.damage(m, "r8") / f.damage(m), 0.08, rtol=1e-9)
    assert set(few("e4_residual_below_but_not_established")["M_D"]) == {"KA", "KN"}
    assert state("e4_residual_below_but_not_established", E4) in OPEN


def test_e4_open_when_the_residual_is_above_10_percent_but_not_established():
    # E4 "widerlegt (nicht ersetzbar)": "... ist ρ_m(8) > 0,10 belegt".  rho(8) = 0.15 in every seed,
    # but 99 % of the rank-8 damage comes from four documents.
    f = Facts("e4_residual_above_but_not_established")
    for m in MEASURES:
        np.testing.assert_allclose(f.damage(m, "r8") / f.damage(m), 0.15, rtol=1e-9)
    assert state("e4_residual_above_but_not_established", E4) in OPEN


def test_e4_open_when_m_d_is_empty():
    # E4: "M_D ist die Menge der Maße, für die S_m(nichts) > 0 belegt ist und S_m(nichts) / KL_m(A2)
    # < 0,10 nicht belegt ist."  The removal damage is 5 % of KL(A2), but removing the block lowers
    # KL on 120 documents and raises it on 80: neither S > 0 nor S / KL < 0.10 is established, so no
    # row applies.
    f = Facts("e4_removal_damage_not_established")
    for m in MEASURES:
        np.testing.assert_allclose(f.damage_ratio_seed(m), 0.05, rtol=1e-9)
        assert (f.block["kl_stage"][m] > 0).all()
    assert few("e4_removal_damage_not_established")["M_D"] == []
    assert state("e4_removal_damage_not_established", E4) in OPEN


def test_e4_not_refuted_as_irreplaceable_when_m_d_is_empty():
    # E4 "widerlegt (nicht ersetzbar)": "M_D ist nicht leer, und für jedes Maß in M_D ist ρ_m(8) >
    # 0,10 belegt."  On KA removal costs 3 % of KL(A2), established below 10 % (KA is not in M_D),
    # and rho_KA(8) = 0.50 is established above 0.10; on KN the removal damage of 5 % is not
    # established above 0 (KN is not in M_D either).  M_D is empty and "verzichtbar" fails on KN.
    name = "e4_md_empty_irreplaceable_outside"
    f = Facts(name)
    assert f.damage_ratio("KA") == pytest.approx(0.03) and f.rho("KA", "r8") == pytest.approx(0.50)
    table = result(name)["tests"]["main"]
    assert table["main:rho8_KA"]["reject"] and table["main:SK_KA"]["reject"] and table["main:S_KA"]["reject"]
    assert not table["main:S_KN"]["reject"] and not table["main:SK_KN"]["reject"]
    assert few(name)["M_D"] == []
    assert state(name, E4) in OPEN


def test_e4_m_d_leaves_out_a_measure_whose_removal_damage_is_not_established():
    # E4: M_D needs "S_m(nichts) > 0 belegt".  On KN the damage is 5 % of KL(A2) and not established
    # (as above) and its residual never falls below 50 %; KA is the baseline (80 %, rho(8) = 0.02).
    f = Facts("e4_md_only_ka")
    assert f.damage_ratio("KN") == pytest.approx(0.05) and f.damage_ratio("KA") == pytest.approx(0.80)
    assert set(few("e4_md_only_ka")["M_D"]) == {"KA"}
    assert few("e4_md_only_ka")["c_per_seed"] == [2, 2, 2]
    assert state("e4_md_only_ka", E4) == PASS


def test_e4_judged_on_the_measures_in_m_d_only():
    # E4: M_D leaves out a measure with "S_m(nichts) / KL_m(A2) < 0,10 belegt"; c(σ) and the rows
    # "nicht ersetzbar" and "erfüllt" speak about "Maße in M_D".  KA: removal costs 3 % and its
    # residual never falls below 50 %; KN: 80 %, residual 5 % from rank 1.  The neighbours keep a
    # residual of 95 %, above the block's rho_KA(1) = 80 %.
    f = Facts("e4_md_only_kn")
    assert f.damage_ratio("KA") == pytest.approx(0.03) and f.damage_ratio("KN") == pytest.approx(0.80)
    assert f.rho("KA", "r8") == pytest.approx(0.50) and f.rho("KN", "r8") == pytest.approx(0.02)
    assert set(few("e4_md_only_kn")["M_D"]) == {"KN"}
    assert few("e4_md_only_kn")["c_per_seed"] == [1, 1, 1]
    assert state("e4_md_only_kn", E4) == PASS


def test_e4_neighbours_are_compared_on_the_attention_kl_even_when_it_is_not_in_m_d():
    # Section 6, "Nachbarn": "... bei der Stufe c(σ) einen Restschaden ρ_KA haben, der höchstens so
    # groß ist wie der der dichten Blöcke."  Same block as above (c = 1, rho_KA(1) = 0.80,
    # rho_KN(1) = 0.05); every draw has a residual of 50 %: at most the block's on KA.
    name = "e4_md_only_kn_neighbors_below_block"
    assert few(name)["c_per_seed"] == [1, 1, 1]
    assert few(name)["neighbors"]["specific"] is False
    assert state(name, E4) in OPEN


def test_e4_component_count_per_seed_for_planted_profiles():
    # E4: "Für einen Seed mit dichtem Block ist c(σ) die kleinste Stufe j mit S_m(j, σ) ≤ 0,10 ·
    # S_m(nichts, σ) für alle Maße in M_D."  Seed 1 is not monotone (5 % at rank 1, 30 % at rank 2);
    # in seed 2 the two measures first agree at rank 8.
    f = Facts("e4_c_profiles")
    below = {m: np.stack([f.damage(m, st) <= 0.10 * f.damage(m) for st in STAGES[2:]], axis=1) for m in MEASURES}
    assert below["KA"].tolist() == [[False, False, True, True, True], [False, True, False, False, True],
                                    [False, True, False, False, True]]
    assert below["KN"].tolist() == [[False, False, True, True, True], [False, True, False, False, True],
                                    [False, False, True, False, True]]
    assert few("e4_c_profiles")["c_per_seed"] == [2, 1, 8]


def test_e4_neighbours_are_compared_at_the_stage_of_their_own_seed():
    # Section 6, "Nachbarn": "... bei der Stufe c(σ) ...".  c = 2, 1, 8; every draw keeps 80 % at the
    # stage of its seed and 0.1 % at every other stage: specific, E4 erfüllt.
    assert few("e4_c_profiles")["neighbors"]["specific"] is True
    assert state("e4_c_profiles", E4) == PASS


def test_e4_not_fulfilled_when_the_neighbours_match_the_block_at_the_stage_of_their_seed():
    # The mirror image: 0.1 % at the stage of the seed, 80 % at every other stage: every draw lies
    # at or below the block, the replaceability is not specific.
    name = "e4_c_profiles_neighbors_hit"
    assert few(name)["c_per_seed"] == [2, 1, 8]
    assert few(name)["neighbors"]["specific"] is False
    assert state(name, E4) in OPEN


def test_five_seeds_with_five_different_component_counts():
    # Section 2: "Alle Regeln gelten unverändert für mehr Seeds."  Profiles for c = 0, 1, 8, 4, 2
    # (seed 0 is at 8 % with the mean alone and at 50 % for ranks 1 to 4; seed 3 is at 10.1 % with
    # rank 2 and at 9.9 % with rank 4); neighbours at 80 % at the stage of their seed.
    res = result("five_seeds_c_profiles")
    assert res["main"]["few_components"]["c_per_seed"] == [0, 1, 8, 4, 2]
    assert [res["conditions"][c] for c in (E1, E2, E4)] == [PASS, PASS, PASS]
    assert res["verdict"] == JA


def test_five_seeds_one_without_dense_neuron():
    # E1 "erfüllt": "A2 hat in jedem Seed ein dichtes Neuron"; E4 "erfüllt": "A2 hat in jedem Seed
    # einen dichten Block".  Four of five seeds are not enough; nothing is refuted either.
    res = result("five_seeds_last_without_dense")
    assert res["conditions"][E1] in OPEN and res["conditions"][E4] in OPEN
    assert res["conditions"][E2] == PASS
    assert res["main"]["few_components"]["c_per_seed"] == [2, 2, 2, 2, None]


def test_e4_not_fulfilled_when_a_seed_has_no_dense_block():
    # E4 "erfüllt": "A2 hat in jedem Seed einen dichten Block".  The two seeds with a block are
    # replaceable (rho(8) = 0.02) and their neighbours specific.
    f = Facts("e1_two_of_three_seeds_dense")
    assert all(f.rho(m, "r8") == pytest.approx(0.02) for m in MEASURES)
    assert state("e1_two_of_three_seeds_dense", E4) in OPEN
    assert few("e1_two_of_three_seeds_dense")["c_per_seed"] == [2, 2, None]


def test_e4_refuted_as_irreplaceable_with_a_seed_without_dense_block():
    # E4: "„In jedem Seed“ meint hier die Seeds mit dichtem Block."  rho(8) = 0.50 in the two seeds
    # with a block; the seed without one (S = 0 at every stage) does not stand in the way.
    f = Facts("e4_seed_without_block_irreplaceable")
    assert f.has_dense().tolist() == [True, True, False]
    assert all(f.rho(m, "r8") == pytest.approx(0.50) and f.damage_ratio(m) > 0.5 for m in MEASURES)
    assert state("e4_seed_without_block_irreplaceable", E4) == FAIL


def test_e4_refuted_as_dispensable_with_a_seed_without_dense_block():
    # E4 "widerlegt (verzichtbar)" with section 3: "In einem Seed ohne dichtes Neuron ist ... jeder
    # Schaden S = 0."  Removal costs 3 % of KL(A2) in two seeds, the third has no dense neuron.
    name = "e1_small_credit_small_damage_one_seed_without_dense"
    f = Facts(name)
    assert all(f.damage_ratio(m) == pytest.approx(0.02, rel=0.02) for m in MEASURES)
    assert state(name, E4) == FAIL


def test_e4_not_refuted_as_dispensable_when_one_seed_is_above_10_percent():
    # Section 4, "In jedem Seed", applied to "S_m(nichts) / KL_m(A2) < 0,10": 0.055 over the seeds
    # (established), 0.15 in seed 2.  M_D is empty ("< 0,10 ... belegt" holds as a statistical
    # statement), so no other row applies either.
    f = Facts("e4_dispensable_not_in_every_seed")
    for m in MEASURES:
        assert f.damage_ratio(m) < 0.06 and f.damage_ratio_seed(m)[2] == pytest.approx(0.15)
    assert state("e4_dispensable_not_in_every_seed", E4) in OPEN


def test_e4_not_refuted_as_irreplaceable_when_one_seed_is_replaceable():
    # Section 4, "In jedem Seed", applied to "ρ_m(8) > 0,10": 0.42 over the seeds, 0.05 in seed 2
    f = Facts("e4_irreplaceable_not_in_every_seed")
    for m in MEASURES:
        assert f.rho(m, "r8") > 0.40 and f.damage(m, "r8")[2] < 0.06 * f.damage(m)[2]
    assert state("e4_irreplaceable_not_in_every_seed", E4) in OPEN


def test_e4_not_fulfilled_when_one_seed_is_not_replaceable():
    # Section 4, "In jedem Seed", applied to "ρ_m(8) < 0,10": 0.06 over the seeds (established),
    # 0.14 in seed 2
    f = Facts("e4_replaceable_not_in_every_seed")
    for m in MEASURES:
        assert f.rho(m, "r8") < 0.06 and f.damage(m, "r8")[2] > 0.13 * f.damage(m)[2]
    assert state("e4_replaceable_not_in_every_seed", E4) in OPEN


def test_e4_not_fulfilled_when_the_removal_damage_is_negative_in_one_seed():
    # Section 3: "Ungleichungen pro Seed werden ohne Division gelesen ... Ist der Nenner in einem
    # Seed nicht positiv, gilt eine Aussage über den Quotienten dort nicht."  In seed 2 removing the
    # block lowers KL (S(nichts) < 0) and S(8) = 0.01 * S(nichts): the quotient is 0.01, but the
    # statement rho(8) < 0.10 does not hold there.  Over the seeds rho(8) = 0.02 is established.
    f = Facts("e4_negative_removal_damage_small_residual")
    for m in MEASURES:
        assert f.damage(m)[2] < 0 and f.damage(m, "r8")[2] / f.damage(m)[2] == pytest.approx(0.01)
        assert not f.damage(m, "r8")[2] < 0.10 * f.damage(m)[2]
        assert f.rho(m, "r8") == pytest.approx(0.02, rel=0.02)
    assert f.has_dense().all()
    assert state("e4_negative_removal_damage_small_residual", E4) in OPEN


def test_e4_not_fulfilled_with_a_negative_denominator_even_if_the_product_form_holds():
    # Section 3: "Ist der Nenner in einem Seed nicht positiv, gilt eine Aussage über den Quotienten
    # dort nicht."  Seed 2: S(nichts) < 0 and S(8) = 2 * S(nichts), so S(8) < 0.10 * S(nichts) holds
    # as an inequality without division, yet the statement about rho(8) does not hold in that seed.
    f = Facts("e4_negative_removal_damage_large_residual")
    for m in MEASURES:
        assert f.damage(m)[2] < 0 and f.damage(m, "r8")[2] < 0.10 * f.damage(m)[2]
        assert 0 < f.rho(m, "r8") < 0.02
    assert state("e4_negative_removal_damage_large_residual", E4) in OPEN


def test_e4_not_refuted_as_irreplaceable_with_a_negative_denominator():
    # The same rule for the refuting row: rho(8) = 0.74 over the seeds is established above 0.10; in
    # seed 2 S(nichts) < 0 < S(8), so S(8) > 0.10 * S(nichts) holds without division, but a statement
    # about the quotient does not hold in a seed whose denominator is not positive.
    f = Facts("e4_irreplaceable_negative_removal_damage")
    for m in MEASURES:
        assert f.damage(m)[2] < 0 < f.damage(m, "r8")[2] and f.rho(m, "r8") > 0.7
    assert f.has_dense().all()
    assert state("e4_irreplaceable_negative_removal_damage", E4) in OPEN


def test_e4_not_fulfilled_without_neighbours():
    # Section 4, "Zustände": "Unklar ist sie auch, wenn sie sich nicht auswerten lässt, weil eine
    # Voraussetzung fehlt."  E4 "erfüllt" needs the comparison with the neighbours.
    assert "neighbors" not in bundle("e4_no_neighbors")
    assert state("e4_no_neighbors", E4) in OPEN


def test_e4_refuted_as_dispensable_when_no_seed_has_a_dense_neuron():
    # Section 5, E4: "Hat A2 in keinem Seed ein dichtes Neuron, ist jeder Schaden null (Abschnitt 3), und
    # E4 ist widerlegt (verzichtbar)."  Section 4, "p-Wert": with S = 0 on every document the standard
    # error is zero and the percentile p-value applies alone, so "S_m(nichts) / KL_m(A2) < 0,10" is
    # established for both measures.  (E1 is refuted in this bundle by its own first alternative.)
    name = "e1_no_dense_anywhere"
    assert not Facts(name).has_dense().any()
    assert few(name)["dispensable"] is True
    assert state(name, E4) == FAIL


# --------------------------------------------------------------------------- E4, neighbours
# Section 6, "Nachbarn", Ersetzbarkeit (E4): "Eine Ziehung zählt, wenn ihr Entfernen die Attention-KL
# um mehr als 0,1 % von KA(A2) erhöht. Die Ersetzbarkeit ist spezifisch, wenn über alle Seeds weniger
# als 5 % und in keinem Seed mehr als 10 % der zählenden Ziehungen bei der Stufe c(σ) einen
# Restschaden ρ_KA haben, der höchstens so groß ist wie der der dichten Blöcke. Zählt weniger als die
# Hälfte der Ziehungen, oder haben Blöcke mit mehr als der Hälfte des dichten Credits keine
# Vergleichsmenge, ist die Spezifität nicht prüfbar und E4 nicht erfüllt."
# Unless stated, the block is the baseline's (c = 2, rho_KA(2) = 5 %); a "hit" is a draw with a
# residual of 1 % at stage 2.
@pytest.mark.parametrize("name, pooled, worst", [
    ("nb_few_hits", 3 / 120, 2 / 40),                       # "weniger als 5 %" and "in keinem Seed mehr als 10 %"
    ("nb_one_seed_exactly_10_percent", 4 / 120, 4 / 40),    # exactly 10 % in a seed is not "mehr als 10 %"
    ("nb_hits_among_draws_that_do_not_count", 0.0, 0.0),    # "der zählenden Ziehungen": 16 hits per seed do not count
    ("nb_exactly_half_of_draws_count", 0.0, 0.0),           # half of the draws count: not "weniger als die Hälfte"
    ("nb_half_of_dense_credit_without_comparison", 0.0, 0.0),   # half of the credit: not "mehr als der Hälfte"
])
def test_e4_fulfilled_when_the_replaceability_is_specific(name, pooled, worst):
    nb = few(name)["neighbors"]
    assert nb["testable"] is True and nb["specific"] is True
    assert nb["pooled_share"] == pytest.approx(pooled) and nb["worst_seed_share"] == pytest.approx(worst)
    assert state(name, E4) == PASS


@pytest.mark.parametrize("name, pooled, worst", [
    ("nb_pooled_exactly_5_percent", 6 / 120, 2 / 40),       # 5 % over all seeds is not "weniger als 5 %"
    ("nb_pooled_above_5_percent", 9 / 120, 3 / 40),         # 7.5 % over all seeds, no seed above 10 %
    ("nb_one_seed_above_10_percent", 5 / 120, 5 / 40),      # 4.2 % over all seeds, 12.5 % in seed 0
    ("nb_share_is_among_counting_draws", 3 / 72, 3 / 24),   # 3 of the 24 counting draws of seed 0: 12.5 %
    ("nb_block_residual_differs_between_seeds", 40 / 120, 40 / 40),   # "der der dichten Blöcke": of the draw's own seed
])
def test_e4_not_fulfilled_when_the_replaceability_is_not_specific(name, pooled, worst):
    nb = few(name)["neighbors"]
    assert nb["testable"] is True and nb["specific"] is False
    assert nb["pooled_share"] == pytest.approx(pooled) and nb["worst_seed_share"] == pytest.approx(worst)
    assert state(name, E4) in OPEN


def test_the_block_residual_of_a_draw_is_that_of_its_own_seed():
    # The plant behind "nb_block_residual_differs_between_seeds": c = 2 in every seed; the block's
    # rho_KA(2) is 9 % in seed 0 and 1 % in seeds 1 and 2 (3.7 % over the seeds); every draw has 5 %.
    # Reading taken: a draw is compared with the blocks of its own seed, so all 40 draws of seed 0
    # lie at or below the block and none of the others do.
    f = Facts("nb_block_residual_differs_between_seeds")
    np.testing.assert_allclose(f.damage("KA", "r2") / f.damage("KA"), [0.09, 0.01, 0.01], rtol=1e-9)
    assert f.rho("KA", "r2") < 0.04
    assert few("nb_block_residual_differs_between_seeds")["c_per_seed"] == [2, 2, 2]


@pytest.mark.parametrize("name", [
    "nb_too_few_draws_count",                       # 45 of 120 draws count: "weniger als die Hälfte"
    "nb_most_dense_credit_without_comparison",      # 60 % of the dense credit without comparison set
    "nb_uncovered_share_missing",                   # "Fehlt diese Angabe, ist die Spezifität nicht prüfbar."
    "nb_no_draw_counts_in_one_seed",                # 80 of 120 count, but "in einem dieser Seeds keine"
])
def test_e4_not_fulfilled_when_the_specificity_cannot_be_tested(name):
    nb = few(name)["neighbors"]
    assert nb["testable"] is False and nb["specific"] is not True
    assert state(name, E4) in OPEN


@pytest.mark.parametrize("name, specific", [("nb_partially_covered", False), ("nb_partially_covered_reverse", True)],
                         ids=["at_most_over_the_covered_head", "above_over_the_covered_head"])
def test_e4_compares_a_partially_covered_draw_over_its_covered_heads(name, specific):
    # Section 6, "Nachbarn" (wave 2b): every comparison of a draw is made over the query heads it
    # covers, V_j: rho_j = sum_V D^nb_h(c) / sum_V D^nb_h(nichts) against the dense blocks' rho_D,j =
    # sum_V D_h(c) / sum_V D_h(nichts) in the same heads.  Planted (partially_covered): every draw covers
    # head 1 only and keeps 7 % (reverse: 3 %) of its removal damage at c = 2, in head 1 and in the layer;
    # the dense blocks keep 5 % in the layer, but 1.9 / 1.2 x 5 % = 7.9 % (reverse: 0.4 / 1.2 x 5 % = 1.7 %)
    # in head 1.  Over the covered head every counting draw is at most as large as the dense blocks: not
    # specific, E4 not met, no "Ja" (reverse: every draw is larger: specific, E4 met, "Ja" as in the
    # baseline).  The comparison over the layer, the rule before wave 2b, gives the other answer: 7 %
    # against 5 %, no draw at most as large (reverse: 3 % against 5 %, every draw).  Head 0, covered in no
    # draw, carries 40 % of the dense blocks' damage S_KA(nichts), so the specificity is testable.
    b, base = bundle(name), bundle("baseline")
    np.testing.assert_array_equal(b["neighbors"]["uncovered_share"], base["neighbors"]["uncovered_share"])
    np.testing.assert_array_equal(b["neighbors"]["ka_damage"][:, :, 0], base["neighbors"]["ka_damage"][:, :, 0])
    np.testing.assert_array_equal(b["blocks"]["A2"]["primary"]["kl_stage"]["KA"],
                                  base["blocks"]["A2"]["primary"]["kl_stage"]["KA"])
    np.testing.assert_allclose(b["neighbors"]["uncovered_damage_share"], 0.4, rtol=1e-12)
    f = Facts(name)
    layer_dense = f.damage("KA", "r2") / f.damage("KA")                                    # [S]
    layer_nb = b["neighbors"]["ka_damage"][:, :, C_INDEX] / b["neighbors"]["ka_damage"][:, :, 0]   # [S, n]
    np.testing.assert_allclose(layer_dense, 0.05, rtol=1e-9)
    np.testing.assert_allclose(layer_nb, NB_RESIDUAL_HEAD_1[name], rtol=1e-12)
    # the layer comparison: every draw at most as large (reverse), or none
    assert bool((layer_nb <= layer_dense[:, None]).all()) is specific
    assert bool((layer_nb > layer_dense[:, None]).all()) is not specific
    n_1, c_1 = DENSE_SHARE_HEAD_1[name]
    assert few(name)["c_per_seed"] == [2, 2, 2]
    nb = few(name)["neighbors"]
    assert nb["testable"] is True and nb["specific"] is specific and nb["n_counting"] == 3 * N_DRAWS
    assert nb["uncovered_damage_share"] == pytest.approx([0.4] * 3, rel=1e-12)
    hits = 0 if specific else N_DRAWS
    assert nb["pooled_share"] == nb["worst_seed_share"] == hits / N_DRAWS
    for p in nb["per_seed"]:
        assert p["counting"] == N_DRAWS and p["at_most_block"] == hits
        assert p["rho_dense_mean"] == pytest.approx(c_1 / n_1 * layer_dense[p["seed_index"]], rel=1e-9)
    if specific:
        assert state(name, E4) == PASS and result(name)["verdict"] == JA
    else:
        assert state(name, E4) in OPEN and result(name)["verdict"] != JA
    assert few("baseline")["neighbors"]["specific"] is True and result("baseline")["verdict"] == JA


@pytest.mark.parametrize("pct, testable", [(60, False), (50, True), (40, True)])
def test_e4_specificity_needs_most_of_the_damage_in_heads_with_a_comparison_set(pct, testable):
    # Section 6, "Nachbarn" (wave 2b): not testable when blocks without comparison set carry more than
    # half of the dense blocks' damage S_KA(nichts) (uncovered_damage_share) -- also when they carry no
    # credit.  Planted: a sink head 0 whose dense block has no credit, so that no draw has a set for it
    # (covered in no draw) and the credit share without comparison set is 0, carries pct % of the
    # damage; in head 1 the dense blocks keep the layer's 5 % at c = 2 and every draw 80 %.
    name = f"nb_sink_head_{pct}"
    b = bundle(name)
    assert not b["neighbors"]["covered"][..., 0].any() and b["neighbors"]["covered"][..., 1].all()
    assert (b["neighbors"]["uncovered_share"] == 0.0).all()
    np.testing.assert_allclose(b["neighbors"]["uncovered_damage_share"], pct / 100, rtol=1e-12)
    nb = few(name)["neighbors"]
    assert nb["uncovered_damage_share"] == pytest.approx([pct / 100] * 3, rel=1e-12)
    if testable:            # "mehr als die Hälfte": exactly half is testable
        f = Facts(name)
        assert nb["testable"] is True and nb["specific"] is True and nb["pooled_share"] == 0.0
        assert [p["rho_dense_mean"] for p in nb["per_seed"]] == pytest.approx(
            list(f.damage("KA", "r2") / f.damage("KA")), rel=1e-9)
        assert state(name, E4) == PASS
    else:
        assert nb["testable"] is False and nb["specific"] is None
        assert nb["reason"] == "blocks without comparison set carry more than half of the damage S_KA(nichts)"
        assert state(name, E4) in OPEN


@functools.lru_cache(maxsize=None)
def result_with_rule(name: str, key: str, value: str) -> dict:
    """``result`` with the switch ``key`` of the decision rule (section 13) at ``value``, the others at their
    default."""
    b = copy.deepcopy(bundle(name))
    if threadpool_limits is None:
        return endpoints.analyse(b, reps=REPS, reps_median=REPS_MEDIAN, rule={key: value})
    with threadpool_limits(limits=1, user_api="blas"):
        return endpoints.analyse(b, reps=REPS, reps_median=REPS_MEDIAN, rule={key: value})


@pytest.mark.parametrize("name, credit, damage", [("nb_most_dense_credit_without_comparison", 60, 0),
                                                  ("nb_sink_head_60", 0, 60)], ids=["credit_60", "damage_60"])
def test_e4_specificity_without_condition_c_by_the_rule_uncovered_blocks_vorbehalt(name, credit, damage):
    # Section 13, "Nachbarn ohne Vergleich", alternative (`uncovered_blocks: vorbehalt`): "Bedingung (c) unter
    # Nachbarn entfällt, fehlende Angaben machen die Spezifität weiter unprüfbar. Der größte Anteil solcher
    # Blöcke am dichten Credit und am Schaden S_KA(nichts) über die Seeds mit Block steht als Vorbehalt neben
    # dem Urteil."  The two plants that condition (c) leaves untestable by default (60 % of the dense credit;
    # a sink head with 60 % of the damage and no credit): by the alternative the draws decide as in the
    # baseline (each keeps 80 % of its damage, the dense blocks 5 %: specific), E4 is met, and the shares
    # stand as a caveat next to the "Ja".
    assert few(name)["neighbors"]["testable"] is False and state(name, E4) in OPEN and result(name)["verdict"] != JA
    res = result_with_rule(name, "uncovered_blocks", "vorbehalt")
    nb = res["main"]["few_components"]["neighbors"]
    assert nb["testable"] is True and nb["specific"] is True and nb["pooled_share"] == 0.0, nb
    assert res["conditions"][E4] == PASS and res["verdict"] == JA, res["reasons"]
    assert res["notes"] == [f"Blöcke ohne Vergleichsmenge tragen bis zu {credit} % des dichten Credits und bis zu "
                            f"{damage} % des Schadens S_KA(nichts) (Abschnitt 13, Nachbarn ohne Vergleich)."]


def test_neighbour_draws_are_counted_against_the_noise_threshold():
    # "Eine Ziehung zählt, wenn ihr Entfernen die Attention-KL um mehr als 0,1 % von KA(A2) erhöht."
    # Planted: 15 draws per seed raise KA by 5 % of KA(A2), 25 by 0.02 %.
    b = bundle("nb_too_few_draws_count")
    ka_a2 = b["arms"]["A2"]["kl"]["primary"]["KA"].mean()
    assert ((b["neighbors"]["ka_damage"][:, :, 0] > 1e-3 * ka_a2).sum(axis=1) == 15).all()
    nb = few("nb_too_few_draws_count")["neighbors"]
    assert nb["n_counting"] == 45 and nb["n_draws"] == 120


# --------------------------------------------------------------------------- E4, neighbours: arithmetic per head
# Known answers for each term of the comparison over the covered heads V_j (section 6, "Nachbarn", wave 2b), on the
# baseline's block (c = 2 in every seed) with per-head arrays for four query heads, the same in every seed and draw.
def per_head(covered, nb_none, nb_c, dense_none, dense_c):
    """Mutation: per-head neighbour arrays for Hq = len(covered) query heads, in units of the noise threshold of the
    draws, 0.1 % of KA(A2) (the budget arm's KA, mean over seeds and documents): every draw covers the heads where
    ``covered`` is True and raises the KA of head h by ``nb_none[h]`` at the stage nichts and by ``nb_c[h]`` at
    c = 2 (r2); the dense blocks raise it by ``dense_none[h]`` and ``dense_c[h]``.  The other stages repeat the stage
    nichts (the comparison reads none of them).  The layer arrays stay the plant's."""
    def mutate(bundle):
        nb = bundle["neighbors"]
        S, n = np.shape(nb["ka_damage"])[:2]
        unit = 1e-3 * bundle["arms"]["A2"]["kl"]["primary"]["KA"].mean()
        Hq = len(covered)
        head, dense = (np.repeat(np.asarray([none], dtype=np.float64), len(STAGES) - 1, axis=0)
                       for none in (nb_none, dense_none))
        head[C_INDEX], dense[C_INDEX] = nb_c, dense_c
        nb.update(ka_damage_head=np.broadcast_to(unit * head, (S, n, len(STAGES) - 1, Hq)).copy(),
                  covered=np.broadcast_to(np.asarray(covered, dtype=bool), (S, n, Hq)).copy(),
                  ka_dense_head=np.broadcast_to(unit * dense, (S, len(STAGES) - 1, Hq)).copy())
    return mutate


def specificity(mutate, spec_change=None, c=(2, 2, 2)) -> dict:
    """``endpoints.neighbor_specificity`` of the baseline (``spec_change`` applied to its spec) with ``mutate``
    applied to the bundle, at c(σ) = ``c`` per seed (2: the baseline's, see test_e4_fulfilled_in_the_baseline)."""
    spec = default_spec()
    if spec_change is not None:
        spec_change(spec)
    b = endpoints.prepare(build(spec, mutate))
    assert not [p for p in b[endpoints.PREPARED]["problems"] if "neighbors" in p], b[endpoints.PREPARED]["problems"]
    return endpoints.neighbor_specificity(b, b["blocks"]["A2"]["primary"], list(c))


@pytest.mark.parametrize("removal, counts", [(1.2, False), (1.4, True)])
def test_the_noise_threshold_of_a_draw_is_over_all_query_heads(removal, counts):
    # "Eine Ziehung zählt, wenn ihr Entfernen die Attention-KL um mehr als 0,1 % von KA(A2) erhöht": the attention KL
    # of the layer is the mean over its Hq query heads, so the removal damage of a draw is sum_{h in V_j}
    # D^nb_h(nichts) / Hq, not the mean over its covered heads.  Planted: four heads, every draw covers three and
    # raises the KA of each by `removal` times the threshold (of the fourth by 100 times, which is not the draw's).
    # So it raises the layer's KA by 3 x 1.2 / 4 = 0.9 times the threshold (no draw counts) or by 3 x 1.4 / 4 = 1.05
    # times (every draw counts).  The neighbours keep 80 %, the dense blocks 5 %: none is at most as large.  The
    # dense blocks raise the KA of every head by 2 times the threshold, over the three covered heads by 3 x 2 / 4 =
    # 1.5 times: above the threshold that their removal must pass as well.
    nb = specificity(per_head([True, True, True, False], [removal] * 3 + [100.0], [0.8 * removal] * 3 + [80.0],
                              [2.0] * 4, [0.1] * 4))
    assert [p["counting"] for p in nb["per_seed"]] == [N_DRAWS if counts else 0] * 3
    if counts:
        assert nb["n_counting"] == 3 * N_DRAWS and nb["testable"] is True and nb["specific"] is True
        assert nb["pooled_share"] == 0.0 and [p["rho_dense_mean"] for p in nb["per_seed"]] == pytest.approx([0.05] * 3)
    else:
        assert nb["n_counting"] == 0 and nb["testable"] is False and nb["specific"] is None
        assert nb["reason"] == "fewer than half of the planned draws count"


@pytest.mark.parametrize("dense_none", [[1.0, -1.0, 1.0, 1.0], [1.0, -2.0, 1.0, 2.0]], ids=["zero", "negative"])
def test_a_draw_whose_heads_hold_no_dense_damage_does_not_count(dense_none):
    # rho_D,j = sum_V D_h(c) / sum_V D_h(nichts) is the dense blocks' residual in the draw's heads.  Without dense
    # damage there (its sum over V_j zero or negative) the draw has nothing to be compared with and does not
    # count, though the dense blocks damage the layer (sum over the four heads 2 > 0).  Every draw covers heads 0
    # and 1 and raises their KA by 4 times the threshold each (2 times over the layer).
    assert sum(dense_none) > 0 and sum(dense_none[:2]) <= 0
    nb = specificity(per_head([True, True, False, False], [4.0, 4.0, 0.0, 0.0], [3.2, 3.2, 0.0, 0.0], dense_none,
                              [0.05 * x for x in dense_none]))
    assert nb["n_counting"] == 0 and [p["counting"] for p in nb["per_seed"]] == [0, 0, 0]
    assert nb["testable"] is False and nb["reason"] == "fewer than half of the planned draws count"


@pytest.mark.parametrize("nan_head, stage, counts", [(1, "c", False), (1, "none", False), (3, "c", True),
                                                     (3, "none", True)],
                         ids=["covered_c", "covered_none", "not_covered_c", "not_covered_none"])
def test_a_draw_counts_only_where_the_dense_damage_of_its_heads_is_known(nan_head, stage, counts):
    # An unknown dense damage (NaN) in a head the draw covers leaves rho_D,j unknown: the draw does not count
    # (section 4: "Ein unbekannter Wert zählt nie für ein Bestehen oder ein Widerlegen").  One in a head the draw
    # does not cover is not read.  Every draw covers heads 0 and 1; the dense blocks raise the KA of each head by 4
    # times the threshold (over the two covered heads by 2 x 4 / 4 = 2 times, above the threshold) and keep 5 %.
    dense_none, dense_c = [4.0] * 4, [0.2] * 4
    (dense_c if stage == "c" else dense_none)[nan_head] = np.nan
    nb = specificity(per_head([True, True, False, False], [4.0, 4.0, 0.0, 0.0], [3.2, 3.2, 0.0, 0.0], dense_none,
                              dense_c))
    assert nb["n_counting"] == (3 * N_DRAWS if counts else 0)
    assert nb["testable"] is counts and nb["specific"] is (True if counts else None)


@pytest.mark.parametrize("factor, counts", [(0.5, False), (1.0, False), (2.0, True)])
def test_a_draw_counts_only_if_removing_the_dense_blocks_in_its_heads_passes_the_noise_floor(factor, counts):
    # Section 6, "Nachbarn": "Auch das Entfernen der dichten Blöcke muss die Attention-KL in diesen Heads um mehr
    # als 0,1 % von KA(A2) erhöhen, gemessen wie bei der Ziehung; bei einem kleineren Schaden wäre ihr Restschaden
    # ein Verhältnis aus Rauschen."  Measured as for the draw: sum_{h in V_j} D_h(nichts) / Hq against the same
    # floor (0.1 % of KA(A2), mean over seeds and documents), strictly greater.  Every draw covers heads 0 and 1 of
    # four and raises their KA by 8 times the floor each (4 times over the layer) and keeps 80 % at c = 2; the dense
    # blocks raise the KA of every head by 2 x factor times the floor and keep 5 %, so that their removal raises
    # the layer's KA over the covered heads by 2 x (2 x factor) / 4 = factor times the floor: 0.5 and exactly 1.0
    # (not more) leave no draw counting, 2.0 leaves every draw counting (none at most as large: specific).
    dense = [2.0 * factor] * 4
    b = endpoints.prepare(build(default_spec(), per_head([True, True, False, False], [8.0, 8.0, 0.0, 0.0],
                                                         [6.4, 6.4, 0.0, 0.0], dense, [0.05 * x for x in dense])))
    floor = 1e-3 * b["arms"]["A2"]["kl"]["primary"]["KA"].mean()
    nb = b["neighbors"]
    assert (nb["ka_dense_head"][:, 0, :2].sum(axis=-1) / 4 == factor * floor).all()      # exactly the planted factor
    assert (nb["ka_damage_head"][:, :, 0, :2].sum(axis=-1) / 4 == 4.0 * floor).all()
    res = endpoints.neighbor_specificity(b, b["blocks"]["A2"]["primary"], [2, 2, 2])
    assert [p["counting"] for p in res["per_seed"]] == [N_DRAWS if counts else 0] * 3
    if counts:
        assert res["testable"] is True and res["specific"] is True and res["pooled_share"] == 0.0
        assert [p["rho_dense_mean"] for p in res["per_seed"]] == pytest.approx([0.05] * 3, rel=1e-12)
    else:
        assert res["testable"] is False and res["specific"] is None
        assert res["reason"] == "fewer than half of the planned draws count"


@pytest.mark.parametrize("side, covered_heads, counts", [
    ("draw", [6.0, -3.0], False), ("draw", [8.0, -2.0], True),
    ("dense", [6.0, -3.0], False), ("dense", [8.0, -2.0], True),
], ids=["draw_net_below", "draw_net_above", "dense_net_below", "dense_net_above"])
def test_both_removals_are_summed_with_their_sign_over_the_covered_heads(side, covered_heads, counts):
    # Section 6, "Nachbarn": "Gemessen wird beides als Summe der Änderungen der Attention-KL je Head über die
    # gedeckten Heads, mit Vorzeichen, geteilt durch die Zahl aller Heads der Schicht."  Every draw covers heads 0
    # and 1 of four.  On the side named, their KA changes by the two planted multiples of the floor (0.1 % of
    # KA(A2)), the other side raises each by 8 times the floor (4 times over the layer); the draws keep 80 % at c = 2,
    # the dense blocks 5 %.  With the sign, 6 and -3 raise the layer's KA by 3 / 4 = 0.75 times the floor, not more
    # than the floor (without the sign 6 / 4 = 1.5 times would pass), so no draw counts; 8 and -2 raise it by
    # 6 / 4 = 1.5 times, and every draw counts (none at most as large: specific).
    other = [8.0, 8.0, 0.0, 0.0]
    planted = [*covered_heads, 0.0, 0.0]
    nb_none, dense_none = (planted, other) if side == "draw" else (other, planted)
    res = specificity(per_head([True, True, False, False], nb_none, [0.8 * x for x in nb_none], dense_none,
                               [0.05 * x for x in dense_none]))
    assert [p["counting"] for p in res["per_seed"]] == [N_DRAWS if counts else 0] * 3
    if counts:
        assert res["testable"] is True and res["specific"] is True and res["pooled_share"] == 0.0
    else:
        assert res["testable"] is False and res["reason"] == "fewer than half of the planned draws count"


def test_a_draw_needs_a_positive_dense_damage_in_its_heads_also_below_a_negative_floor():
    # rho_D,j = sum_V D_h(c) / sum_V D_h(nichts) is a residual ratio only with a positive denominator.  The floor is
    # 0.1 % of KA(A2), a KL, so "removing the dense blocks raises the KL by more than the floor" implies it; the rule
    # code keeps the positive denominator as a condition of its own, so that a bundle whose intact KA(A2) is
    # negative (not a KL, floor below 0) cannot let a draw count on a ratio of two negative sums.  Planted: every
    # draw covers heads 0 and 1 and raises their KA by 4 times |floor|; the dense blocks lower the KA of the two
    # heads by 1 x |floor| in sum (1 and -2) and by 0.05 x that at c = 2, so that their ratio is a positive 5 %;
    # the intact KA of the block negated.  No draw counts.
    dense = [1.0, -2.0, 1.0, 2.0]
    b = endpoints.prepare(build(default_spec(), per_head([True, True, False, False], [4.0, 4.0, 0.0, 0.0],
                                                         [3.2, 3.2, 0.0, 0.0], dense, [0.05 * x for x in dense])))
    blk = b["blocks"]["A2"]["primary"]
    ka = blk["kl_stage"]["KA"].copy()
    ka[:, 0] = -ka[:, 0]
    negative = {**blk, "kl_stage": {**blk["kl_stage"], "KA": ka}}
    assert endpoints.NOISE_REL * ka[:, 0].mean() < 0
    res = endpoints.neighbor_specificity(b, negative, [2, 2, 2])
    assert [p["counting"] for p in res["per_seed"]] == [0, 0, 0] and res["testable"] is False
    assert res["reason"] == "fewer than half of the planned draws count"
    assert endpoints.neighbor_specificity(b, blk, [2, 2, 2])["n_counting"] == 0        # the positive floor: neither


def dense_removal_per_seed(factors):
    """Mutation: per-head arrays for four query heads, each covered in every draw.  Every draw raises the KA of every
    head by 4 times the noise floor of the draws (0.1 % of KA(A2)) and keeps 80 % of it at c = 2; the dense blocks
    raise the KA of every head of seed s by ``factors[s]`` times the floor and keep 5 % of it."""
    def mutate(bundle):
        per_head([True] * 4, [4.0] * 4, [3.2] * 4, [1.0] * 4, [0.05] * 4)(bundle)
        bundle["neighbors"]["ka_dense_head"] *= np.asarray(factors, dtype=np.float64)[:, None, None]
    return mutate


def test_the_noise_floor_of_the_dense_side_can_leave_the_specificity_not_testable():
    # A planted case in which the floor of the dense side moves E4 from "specific" to "not testable".  Every draw
    # raises the attention KL by 4 times the floor and keeps 80 % at c = 2; the dense blocks keep 5 %.  Removing
    # the dense blocks raises the KL by 2 times the floor in every seed (first) or, in the seeds 0 and 1, by half
    # of it (second).  First: all 120 draws count, none is at most as large: specific.  Second: the draws of the
    # seeds 0 and 1 pass the floor by their own damage, and the dense blocks' residual in their heads is known and
    # positive (the rule before wave 2c let them count), but the dense side does not pass the floor ("bei einem
    # kleineren Schaden wäre ihr Restschaden ein Verhältnis aus Rauschen"): only the 40 draws of seed 2 count.
    # "Zählt über die Seeds mit Block weniger als die Hälfte der geplanten Ziehungen ..., ist die Spezifität nicht
    # prüfbar": 40 < 60.
    specific = specificity(dense_removal_per_seed((2.0, 2.0, 2.0)))
    assert specific["n_counting"] == 3 * N_DRAWS and specific["testable"] is True and specific["specific"] is True
    b = endpoints.prepare(build(default_spec(), dense_removal_per_seed((0.5, 0.5, 2.0))))
    floor = 1e-3 * b["arms"]["A2"]["kl"]["primary"]["KA"].mean()
    nb = b["neighbors"]
    assert (nb["ka_damage_head"][:, :, 0].sum(axis=-1) / 4 == 4.0 * floor).all()        # every draw passes the floor
    assert (nb["ka_dense_head"][:, 0].sum(axis=-1) / 4 == [0.5 * floor, 0.5 * floor, 2.0 * floor]).all()
    assert np.isfinite(nb["ka_dense_head"]).all() and (nb["ka_dense_head"][:, [0, C_INDEX]] > 0).all()
    res = endpoints.neighbor_specificity(b, b["blocks"]["A2"]["primary"], [2, 2, 2])
    assert [p["counting"] for p in res["per_seed"]] == [0, 0, N_DRAWS] and res["n_counting"] == N_DRAWS
    assert res["n_draws"] == 3 * N_DRAWS and res["testable"] is False and res["specific"] is None
    assert res["reason"] == "fewer than half of the planned draws count"


# --------------------------------------------------------------------------- E4, neighbours: links of the evaluation
# Section 6, "Nachbarn": the neighbour sets of a seed are drawn to match the credit of the dense blocks on its strong
# links.  A seed whose evaluation has other strong links than baselines.json (neighbors["links_differ"]) has no
# usable neighbour control: every neighbour quantity of it is unknown.  "Fehlt eine dieser Angaben für einen Seed mit
# Block, ist die Spezifität nicht prüfbar."
def test_e4_specificity_is_not_testable_when_the_links_of_a_seed_with_a_block_differ():
    # The baseline with the links of seed 1 not those of baselines.json: its neighbour arrays hold finite values,
    # but they are not used (prepare makes them unknown), so the specificity is not testable for that reason, E4
    # is not met and the verdict is no "Ja".  Seeds 0 and 2 keep their draws.
    b = endpoints.prepare(bundle("nb_links_differ_in_seed_1"))
    nb = b["neighbors"]
    base = endpoints.prepare(bundle("baseline"))["neighbors"]
    assert nb["links_differ"].tolist() == [False, True, False]
    for key in endpoints.LINK_BASED_NEIGHBOR_ARRAYS:
        assert np.isnan(nb[key][1]).all() and np.isfinite(base[key][1]).all()
        np.testing.assert_array_equal(nb[key][[0, 2]], base[key][[0, 2]])
    for key in ("covered", "ka_dense_head"):
        np.testing.assert_array_equal(nb[key], base[key])
    assert ("neighbors: the strong links of the evaluation of the seeds [1] are not those of baselines.json "
            "(links_differ); their neighbour control is not used: every neighbour quantity of these seeds and every "
            "neighbour value of F with them is unknown") in b[endpoints.PREPARED]["problems"]
    res = endpoints.neighbor_specificity(b, b["blocks"]["A2"]["primary"], [2, 2, 2])
    assert res["testable"] is False and res["specific"] is None and res["links_differ"] == [False, True, False]
    assert res["reason"] == ("the neighbour control of a seed with a dense block is not used: the strong links of its "
                             "evaluation are not those of baselines.json")
    assert [p["counting"] for p in res["per_seed"]] == [N_DRAWS, 0, N_DRAWS]
    in_analysis = few("nb_links_differ_in_seed_1")["neighbors"]
    for key in ("specific", "testable", "reason", "links_differ", "n_counting", "n_draws"):
        assert in_analysis[key] == res[key], key
    assert state("nb_links_differ_in_seed_1", E4) in OPEN and result("nb_links_differ_in_seed_1")["verdict"] != JA
    assert state("baseline", E4) == PASS and result("baseline")["verdict"] == JA


def test_e4_specificity_does_not_read_the_neighbour_control_of_a_seed_without_block():
    # Only the seeds with a dense block take part: seed 2 without dense neuron and with links that differ leaves
    # the specificity testable on the draws of the seeds 0 and 1, as without the difference.
    def mutate(bundle):
        _damage_share_unknown_in(2)(bundle)
        links_differ_in(2)(bundle)
    spec = default_spec()
    drop_dense(spec, 2)
    b = endpoints.prepare(build(spec, mutate))
    assert [p for p in b[endpoints.PREPARED]["problems"] if "neighbors" in p] == [
        "neighbors: the strong links of the evaluation of the seeds [2] are not those of baselines.json "
        "(links_differ); their neighbour control is not used: every neighbour quantity of these seeds and every "
        "neighbour value of F with them is unknown"]
    nb = endpoints.neighbor_specificity(b, b["blocks"]["A2"]["primary"], [2, 2, None])
    assert nb["testable"] is True and nb["specific"] is True and nb["links_differ"] == [False, False, True]
    assert nb["n_counting"] == nb["n_draws"] == 2 * N_DRAWS
    without = specificity(_damage_share_unknown_in(2), spec_change=lambda spec: drop_dense(spec, 2), c=(2, 2, None))
    for key in ("specific", "testable", "reason", "per_seed", "n_draws", "n_draws_stored", "n_counting",
                "pooled_share", "worst_seed_share"):
        assert nb[key] == without[key], key
    assert without["links_differ"] == [False, False, False]
    assert nb["uncovered_share"][:2] == without["uncovered_share"][:2] == [0.0, 0.0]
    assert np.isnan(nb["uncovered_share"][2]) and without["uncovered_share"][2] == 0.0      # seed 2: not used


# The neighbour arrays that rest on the strong links of a seed's evaluation (its draws are matched to the credit of
# the dense blocks on these links; the shares without comparison set are shares of that credit and of the damage
# measured with these draws), named here and not read from the rule code: a key that the rule code leaves out of
# its list then shows.
LINK_BASED = ("ka_damage", "ka_damage_head", "uncovered_share", "uncovered_damage_share")


def _shares_without_comparison_set(bundle):
    """Mutation: finite shares without comparison set that differ by seed: 0.1, 0.2, 0.3 of the dense credit and
    0.05, 0.15, 0.25 of the damage S_KA(nichts)."""
    bundle["neighbors"]["uncovered_share"] = np.array([0.1, 0.2, 0.3])
    bundle["neighbors"]["uncovered_damage_share"] = np.array([0.05, 0.15, 0.25])


@pytest.mark.parametrize("seed", [1, 2], ids=["seed_with_block", "seed_without_block"])
def test_every_link_based_neighbour_quantity_of_a_seed_whose_links_differ_is_unknown(seed):
    # Review of wave 2c (RA-T2): every neighbour array of the seed whose links differ holds finite values, its shares
    # without comparison set among them (seed 1: 0.2 of the dense credit and 0.15 of the damage; seed 2: 0.3 and
    # 0.25).  prepare makes every link-based one of them unknown, in a seed with a dense block (seed 1) as in one
    # without (seed 2, no dense neuron), and leaves everything else as in the same bundle without the difference:
    # the other seeds, which heads a draw covers and the dense blocks' damage (not link-based).  With seed 1 the
    # specificity is not testable for that reason; with seed 2 the seeds 0 and 1 decide it as without the
    # difference, and the result shows the shares of seed 2 as unknown, not as the values of its evaluation.
    def spec_of_seed():
        spec = default_spec()
        if seed == 2:
            drop_dense(spec, 2)
        return spec

    def flag(bundle):
        _shares_without_comparison_set(bundle)
        links_differ_in(seed)(bundle)

    c = [2, 2, 2] if seed == 1 else [2, 2, None]
    b = endpoints.prepare(build(spec_of_seed(), flag))
    base = endpoints.prepare(build(spec_of_seed(), _shares_without_comparison_set))
    nb, nb_base = b["neighbors"], base["neighbors"]
    assert nb["links_differ"].tolist() == [s == seed for s in range(3)]
    assert nb_base["links_differ"].tolist() == [False] * 3
    assert nb_base["uncovered_share"].tolist() == [0.1, 0.2, 0.3]
    assert nb_base["uncovered_damage_share"].tolist() == [0.05, 0.15, 0.25]
    others = [s for s in range(3) if s != seed]
    for key in LINK_BASED:
        assert np.isfinite(nb_base[key]).all(), key
        assert np.isnan(nb[key][seed]).all(), key
        np.testing.assert_array_equal(nb[key][others], nb_base[key][others], err_msg=key)
    for key in ("covered", "ka_dense_head"):
        np.testing.assert_array_equal(nb[key], nb_base[key], err_msg=key)
    res = endpoints.neighbor_specificity(b, b["blocks"]["A2"]["primary"], c)
    without = endpoints.neighbor_specificity(base, base["blocks"]["A2"]["primary"], c)
    assert without["testable"] is True and without["specific"] is True
    assert without["uncovered_share"] == [0.1, 0.2, 0.3] and without["uncovered_damage_share"] == [0.05, 0.15, 0.25]
    if seed == 1:
        assert res["testable"] is False and res["specific"] is None
        assert res["reason"] == ("the neighbour control of a seed with a dense block is not used: the strong links of "
                                 "its evaluation are not those of baselines.json")
        assert [p["counting"] for p in res["per_seed"]] == [N_DRAWS, 0, N_DRAWS]
        assert "uncovered_share" not in res and "uncovered_damage_share" not in res
    else:
        for key in ("specific", "testable", "reason", "per_seed", "n_draws", "n_draws_stored", "n_counting",
                    "pooled_share", "worst_seed_share"):
            assert res[key] == without[key], key
        assert res["uncovered_share"][:2] == [0.1, 0.2] and np.isnan(res["uncovered_share"][2])
        assert res["uncovered_damage_share"][:2] == [0.05, 0.15] and np.isnan(res["uncovered_damage_share"][2])


@pytest.mark.parametrize("excess, at_most", [(0.0, True), (2.0 ** -4, False)], ids=["equal", "above"])
def test_a_draw_with_the_residual_of_the_dense_blocks_is_at_most_as_large(excess, at_most):
    # "einen Restschaden ρ_KA haben, der höchstens so groß ist wie der der dichten Blöcke": a draw whose residual
    # equals that of the dense blocks is at most as large.  Planted in powers of two, so that both residuals are
    # exactly 1/4: every draw raises the KA of its two heads (of four) by 8 times the threshold and keeps 2 (+
    # excess) at c; the dense blocks raise them by 4 and keep 1.  rho_j = 1/4 (+ excess / 8), rho_D,j = 1/4.  All
    # draws are at most as large (not specific) or none is (specific).
    nb = specificity(per_head([True, True, False, False], [8.0, 8.0, 0.0, 0.0],
                              [2.0 + excess, 2.0 + excess, 0.0, 0.0], [4.0] * 4, [1.0] * 4))
    assert nb["n_counting"] == 3 * N_DRAWS and nb["testable"] is True
    assert [p["rho_dense_mean"] for p in nb["per_seed"]] == [0.25] * 3
    assert [p["at_most_block"] for p in nb["per_seed"]] == [N_DRAWS if at_most else 0] * 3
    assert nb["pooled_share"] == (1.0 if at_most else 0.0) and nb["specific"] is (not at_most)


def _damage_share_unknown_in(seed: int):
    """Mutation: ``uncovered_damage_share`` 0 in every seed but ``seed``, where it is unknown (NaN)."""
    def mutate(bundle):
        share = np.zeros(len(bundle["seeds"]))
        share[seed] = np.nan
        bundle["neighbors"]["uncovered_damage_share"] = share
    return mutate


def test_e4_specificity_needs_the_damage_share_without_comparison_set_of_every_seed_with_a_block():
    # "Fehlt eine dieser Angaben für einen Seed mit Block, ist die Spezifität nicht prüfbar": the share of the damage
    # without comparison set unknown in seed 1 makes the specificity not testable.  In a seed without block it is
    # not read (the decomposition records it as unknown there by design): seed 2 without dense neuron, the share
    # unknown in seed 2, and the draws of the seeds 0 and 1 decide.
    nb = specificity(_damage_share_unknown_in(1))
    assert nb["testable"] is False and nb["specific"] is None
    assert nb["reason"] == "the share of the damage without comparison set is missing"
    without = specificity(_damage_share_unknown_in(2), spec_change=lambda spec: drop_dense(spec, 2), c=(2, 2, None))
    assert without["testable"] is True and without["specific"] is True
    assert without["n_counting"] == without["n_draws"] == 2 * N_DRAWS
    assert without["uncovered_damage_share"][:2] == [0.0, 0.0] and np.isnan(without["uncovered_damage_share"][2])


def fifth_of_key_links_without_mass(bundle):
    """In every seed every strong link has positive mass on the query side, and 20 % of the strong links of every
    document have none on the key side: ``dc_den`` [S, 2, D] holds the links of the plant on the query side and 0.8
    times them on the key side."""
    for definitions in bundle["blocks"].values():
        for block in definitions.values():
            S, D = block["dc_num"].shape[0], block["dc_num"].shape[-1]
            links = np.broadcast_to(np.asarray(block["dc_den"], dtype=np.float64), (S, D))
            block["dc_den"] = np.stack([links, 0.8 * links], axis=1)


@scenario("e1_dc_fifth_of_key_links_without_mass")   # the credit of e1_dc_every_link_with_mass; 20 % of the key links
def _e1_dc_fifth_of_key_links_without_mass(spec):    # without positive mass
    _e1_dc_every_link_with_mass(spec)
    return fifth_of_key_links_without_mass


def test_e1_credit_share_of_each_side_is_over_the_links_with_positive_mass_on_that_side():
    # Section 3, "Credit": "Ein Link ohne positive Masse auf einer Seite zählt für deren Mittel nicht", so the
    # denominator of DC_Q counts the links with positive mass on the query side and that of DC_K those on the key
    # side.  Planted: the dense neurons carry 4.5 % of the credit of all strong links on both sides, removing the
    # block costs 3 % of KL(A2); every link has mass on the query side, 80 % of them on the key side.  DC_Q = 4.5 %
    # (below 5 %), DC_K = 4.5 % / 0.8 = 5.625 % (above): E1 is met by the key side alone (route (a)).
    name = "e1_dc_fifth_of_key_links_without_mass"
    res, blk = result(name), bundle(name)["blocks"]["A2"]["primary"]
    links = bundle("e1_dc_every_link_with_mass")["blocks"]["A2"]["primary"]["dc_den"]
    assert blk["dc_den"].shape == (3, 2, 200)
    np.testing.assert_array_equal(blk["dc_den"][:, 0], np.broadcast_to(links, (3, 200)))
    np.testing.assert_array_equal(blk["dc_den"][:, 1], 0.8 * np.broadcast_to(links, (3, 200)))
    q, k = (res["tests"]["main"][f"main:DC_{side}"]["value"] for side in ("q", "k"))
    assert q == pytest.approx(0.045, rel=1e-9) and k == pytest.approx(0.045 / 0.8, rel=1e-9)
    assert q < endpoints.DC_MIN < k
    assert res["main"][E1]["by_credit"] == ["k"] and res["main"][E1]["by_damage"] == []
    assert res["conditions"][E1] == PASS
