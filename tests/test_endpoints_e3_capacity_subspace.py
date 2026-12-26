"""Scenario tests with planted answers: E3 (Rückgewinn), Kapazität, r*, Unterraum, E5 (Lesbarkeit) and
the cuts of section 12, in the main analysis.

Every expected state is derived from ``docs/praeregistrierung.md`` (sections 3 to 7 and 12), not from
the implementation.  ``dauerfeuer/endpoints.py`` is used through its interface only: the bundle layout
of its module docstring, :func:`endpoints.analyse` and the keys of the dict it returns.

A scenario is a synthetic bundle in which the text fixes the state of a condition by construction.
The per-seed mean of every KL array is planted EXACTLY, so every "in jedem Seed" clause and every seed
criterion is decided by the planted numbers and not by chance.  Document noise is tiny unless a
scenario plants a lot of it on purpose; that noise profile is the same in every seed, which keeps the
per-seed means exact.  Established statements are planted far beyond what a Holm family of 52 needs
(they sit at the smallest possible p-value), statements that must not be established are planted far
from it.  The ``plant`` tests recompute the planted numbers from the bundle, with the definitions of
the text (sections 3 and 4), before the states are checked.
"""

from __future__ import annotations

import copy
from functools import lru_cache

import numpy as np
import pytest
from scipy import stats as sps

import test_endpoints_rule_variants_gates as T
from dauerfeuer import endpoints
from dauerfeuer.stats import FAIL, NA, PASS, UNCLEAR, bootstrap_weights
from dauerfeuer.verdict import JA, NEIN, UNDECIDED

try:  # several test processes share the cores; one BLAS thread keeps an analysis under a second
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover
    threadpool_limits = None

REPS, REPS_MEDIAN = 4000, 500
P_MIN = 2 / (REPS + 1)                    # smallest p-value of a test on means and ratios
OPEN = (UNCLEAR, NA)                      # "unklar" (section 4, "Zustände"): unclear or not evaluable

MEASURES = ("KA", "KN")
BASE = {"KA": 0.20, "KN": 0.006}          # KL_m(A1); everything else is planted relative to it
READINGS = {"primary": 1.0, "shifted": 0.9, "late": 1.05}
RANKS = (0, 1, 2, 4, 8)
PATH = {0: "A3", 1: "A4r1", 2: "A4r2", 4: "A4r4", 8: "A4r8"}
CONTROL = {0: "K0", 1: "K1", 2: "K2", 4: "K4", 8: "K8"}
CUT = ("A4r2", "A4r4", "K2", "K4")        # section 12, cut 2
STAGES = ("intact", "none", "mean", "r1", "r2", "r4", "r8")
RHO = {"none": 1.0, "mean": 0.40, "r1": 0.20, "r2": 0.12, "r4": 0.05, "r8": 0.02}
DEFINITIONS = ("primary", "thr10", "thr50", "win512", "win1024", "stream")
ARMS = ("A1", "A2", "A2dense", "LIN", "A1c5", "A2c5", *PATH.values(), *CONTROL.values())
SEEDS3, SEEDS5 = (0, 1, 2), (0, 1, 2, 3, 4)
N_SUB = 48                                # documents of the comparison of functions (Unterraum)
LINKS_PER_DOC = 3
WORSE, NOT_WORSE, E5_OPEN = "schlechter lesbar", "nicht schlechter lesbar", "offen"
CAVEAT_READABILITY = "Der dichte Pfad macht den sparsamen Teil unlesbarer."
CAVEAT_OTHER_WAY = "Der Pfad holt die Lücke auf anderem Weg zurück als der Block."
CAVEAT_BETTER_THAN_A2 = "Der Pfad-Arm ist treuer als A2."


# =========================================================================== the bundle factory
def _rng(*key) -> np.random.Generator:
    return np.random.default_rng([int(k) for k in key])


def _profile(key: tuple, n: int, sigma: float) -> np.ndarray:
    """Positive factor per document, mean exactly 1."""
    x = np.exp(sigma * _rng(*key).standard_normal(n))
    return x / x.mean()


def _per_seed(spec, m: str, n_seeds: int) -> np.ndarray:
    """A number, one value per seed, or {measure: one of both} -> [S]."""
    if isinstance(spec, dict):
        spec = spec[m]
    out = np.asarray(spec, dtype=np.float64)
    if out.ndim == 0:
        return np.full(n_seeds, float(out))
    assert out.shape == (n_seeds,), "one value per seed"
    return out.copy()


def _pick(spec, default: float, *keys) -> float:
    """A number, or dicts nested along ``keys`` (a missing key gives the default)."""
    for key in keys:
        if not isinstance(spec, dict):
            break
        spec = spec.get(key, default)
    return default if isinstance(spec, dict) else float(spec)


def seed_effect(seed: int) -> float:
    """All arms of a seed are better or worse together, by about one per cent."""
    return 1.0 + 0.01 * float(np.cos(2.1 * seed + 0.3))


def sums(f: float, key: tuple, n: int = N_SUB) -> dict:
    """Per-document sums whose F = sum xy / sqrt(sum xx * sum yy) is ``f`` with a tight interval."""
    rng = _rng(21, *key)
    a = np.exp(0.3 * rng.standard_normal(n))
    return {"xy": f * a * (1.0 + 0.01 * rng.standard_normal(n)), "xx": a.copy(), "yy": a.copy()}


def heavy_sums(f_heavy: float, f_rest: float, n: int = N_SUB) -> dict:
    """Document 0 weighs as much as all others together: F is (f_heavy + f_rest) / 2 on all documents,
    f_rest in the third of the resamples that miss document 0, closer to f_heavy in those that draw it
    several times.  The interval is wide whatever else is planted."""
    a = np.ones(n)
    a[0] = n - 1.0
    f = np.full(n, float(f_rest))
    f[0] = f_heavy
    return {"xy": f * a, "xx": a.copy(), "yy": a.copy()}


def _link_factor(spec, doc: np.ndarray) -> np.ndarray | float:
    """A factor on the link values of A1; "split": unchanged on even documents, +20 % on odd ones."""
    if isinstance(spec, str):
        assert spec == "split"
        return np.where(doc % 2 == 1, 1.2, 1.0)
    return float(spec)


def make_bundle(seeds=SEEDS3, n_docs: int = 200, *, gap=0.30, recovery=None, doc_noise=None, absent=(),
                seed_effects=None, f_block=0.95, f_block_full=0.98, f_neighbors=0.20, f_path=0.92,
                f_path_full=0.98, f_block_vs_path=0.80, link_change=None, mutate=()) -> dict:
    """A complete bundle (layout: module docstring of ``dauerfeuer/endpoints.py``).

    Without arguments it is a clear "Ja": Dauerfeuer in A2 (credit share 0.5 per side), a gap of 30 %
    of KL_m(A1) in both measures, every path arm recovers 80 % of the gap and its control 20 % (lead
    60 % of the gap), the dense block is replaced at stage r4, the seeds agree on the function of block
    (F = 0.95) and path (0.92), the neighbours do not (0.20), no arm is less readable.

    gap           relative gap l_m: number, [S] or {measure: ...}
    recovery      {arm: R}: the share of the gap a path arm or control recovers (number, [S] or
                  {measure: ...}); KL_m(arm, s) = KL_m(A1, s) - R(s) * L_m(s) EXACTLY in every seed
    doc_noise     {arm: sigma}: lognormal document noise of the arm's own, the same in every seed
    absent        arms without result files
    seed_effects  [S] factor on every KL and objective of a seed (default: about one per cent)
    f_*           F across seeds: number or {pair: F}; for the path {rank: number or {pair: F}};
                  f_block_vs_path: number or {rank: number or {seed: F}}
    link_change   {arm: {"cancellation": factor or "split", "n80": factor or "split"}} on A1's links
    mutate        callable(bundle) or a tuple of them, for everything else
    """
    seeds = [int(s) for s in seeds]
    n_seeds = len(seeds)
    rec = {**{a: 0.8 for a in PATH.values()}, **{a: 0.2 for a in CONTROL.values()}, **(recovery or {})}
    doc_noise = dict(doc_noise or {})
    effects = np.array([seed_effect(s) for s in seeds] if seed_effects is None else seed_effects, dtype=np.float64)
    assert effects.shape == (n_seeds,)

    def level(arm: str, m: str) -> np.ndarray:
        g = _per_seed(gap, m, n_seeds)
        if arm == "A1":
            return np.ones(n_seeds)
        if arm in ("A2", "A2dense"):
            return 1.0 - g
        if arm == "A1c5":
            return np.full(n_seeds, 1.19)
        if arm == "A2c5":
            return 1.19 * (1.0 - g)
        if arm == "LIN":
            return np.full(n_seeds, 0.02)
        return 1.0 - g * _per_seed(rec[arm], m, n_seeds)

    objective = {"A1": 0.300, "A2": 0.210, "A2dense": 0.212, "LIN": 0.010, "A1c5": 0.357, "A2c5": 0.250}
    arms = {}
    for ai, arm in enumerate(ARMS):
        if arm in absent:
            continue
        kl = {}
        for ri, (reading, scale) in enumerate(READINGS.items()):
            kl[reading] = {}
            for mi, m in enumerate(MEASURES):
                common = _profile((11, ri, mi), n_docs, 0.3)          # difficulty of a document, all arms
                own = _profile((12, ai, ri, mi), n_docs, doc_noise[arm]) if arm in doc_noise else 1.0
                lv = level(arm, m)
                out = np.empty((n_seeds, n_docs))
                for i, s in enumerate(seeds):
                    x = common * own * (1.0 + 0.002 * _rng(13, ai, ri, mi, s).standard_normal(n_docs))
                    out[i] = BASE[m] * scale * effects[i] * lv[i] * x / x.mean()
                kl[reading][m] = out
        arms[arm] = {"seeds": list(seeds), "kl": kl, "objective": objective.get(arm, 0.250) * effects}

    blocks = {}
    for bi, arm in enumerate(("A2", "A2c5", "A2dense")):
        if arm not in arms:
            continue
        blocks[arm] = {}
        for di, definition in enumerate(DEFINITIONS):
            den = 40.0 * _profile((31, bi, di), n_docs, 0.3)
            num = np.stack([np.stack([0.5 * den * (1.0 + 0.01 * _rng(32, bi, di, s, side).standard_normal(n_docs))
                                      for side in range(2)]) for s in seeds])
            stage = {}
            for mi, m in enumerate(MEASURES):
                intact = arms[arm]["kl"]["primary"][m]
                arr = np.empty((n_seeds, len(STAGES), n_docs))
                arr[:, 0] = intact
                for ji, name in enumerate(STAGES[1:], start=1):
                    wobble = 1.0 + 0.01 * _rng(33, bi, di, mi, ji).standard_normal((n_seeds, n_docs))
                    arr[:, ji] = intact * (1.0 + 0.5 * RHO[name] * wobble)   # S(none) = KL(A2) / 2
                stage[m] = arr
            blocks[arm][definition] = {"n_dense": np.full((n_seeds, 2), 6), "dc_num": num, "dc_den": den,
                                       "kl_stage": stage}

    ka_budget = arms["A2"]["kl"]["primary"]["KA"].mean(axis=1)
    damage = np.empty((n_seeds, 40, len(STAGES) - 1))
    damage[:, :, 0] = 0.2 * ka_budget[:, None]                  # removing a neighbour set costs 20 % of KA(A2)
    damage[:, :, 1:] = 0.8 * 0.2 * ka_budget[:, None, None]     # and no linear stage repairs it
    neighbors = {"ka_damage": damage, "uncovered_share": np.zeros(n_seeds)}

    pairs = [f"{a}-{b}" for i, a in enumerate(seeds) for b in seeds[i + 1:]]
    ranks = [r for r in RANKS if PATH[r] in arms]
    subspace = {
        "block": {p: sums(_pick(f_block, 0.95, p), (41, i)) for i, p in enumerate(pairs)},
        "block_full": {p: sums(_pick(f_block_full, 0.98, p), (42, i)) for i, p in enumerate(pairs)},
        "neighbors": {p: [sums(_pick(f_neighbors, 0.20, p), (43, i, j)) for j in range(10)]
                      for i, p in enumerate(pairs)},
        "path": {r: {p: sums(_pick(f_path, 0.92, r, p), (44, r, i)) for i, p in enumerate(pairs)} for r in ranks},
        "path_full": {r: {p: sums(_pick(f_path_full, 0.98, r, p), (45, r, i)) for i, p in enumerate(pairs)}
                      for r in ranks},
        "block_vs_path": {r: {s: sums(_pick(f_block_vs_path, 0.80, r, s), (46, r, s)) for s in seeds} for r in ranks},
    }

    link_change = dict(link_change or {})
    links = {}
    for arm in ("A1", *PATH.values()):
        if arm not in arms:
            continue
        change = link_change.get(arm, {})
        links[arm] = {}
        for s in seeds:
            rng = _rng(51, s)                                   # the same links in every arm of a seed
            doc = np.repeat(np.arange(n_docs), LINKS_PER_DOC)
            cancellation = 2.0 + 0.05 * rng.uniform(-1.0, 1.0, doc.size)
            n80 = 20.0 + rng.integers(-2, 3, doc.size)
            links[arm][s] = {"doc": doc,
                             "cancellation": cancellation * _link_factor(change.get("cancellation", 1.0), doc),
                             "n80": np.round(n80 * _link_factor(change.get("n80", 1.0), doc))}

    chain = {
        "adapter_rel_err": 3e-6,
        "adapter_kl": 6e-9,
        "data_ok": True,
        "identity_kl": {m: 1e-9 for m in MEASURES},
        "scale": {"KN_mean_ablation": 20 * BASE["KN"], "KA_uniform": 20 * BASE["KA"]},
        "noise_native": {m: 1e-5 * BASE[m] for m in MEASURES},
        "noise_arm": {a: {m: np.full(n_seeds, 1e-4 * BASE[m]) for m in MEASURES} for a in arms},
        "credit_arith": {a: np.full(n_seeds, 1e-5) for a in ("A1", "A2")},
        "cap": {a: {"dense_credit": np.zeros((n_seeds, 2)), "frac_over": np.zeros((n_seeds, 2))}
                for a in ("A1", "A1c5", *PATH.values(), *CONTROL.values()) if a in arms},
        "budget": {a: {"active_ratio_stream": np.ones((n_seeds, 2)), "head_ratio_max": np.full((n_seeds, 2), 1.02),
                       "active_ratio_eval": np.ones((n_seeds, 2))}
                   for a in ("A2", "A2c5", "A2dense") if a in arms},
        "calibration": {"passed": True, "outside_factor3": False},
    }
    bundle = {
        "seeds": list(seeds),
        "design": {"kind": "main_grid", "cap": "A1", "budget": "A2", "budget_dense_start": "A2dense",
                   "linear": "LIN", "alt_cap": "A1c5", "alt_budget": "A2c5", "path": dict(PATH),
                   "capacity": dict(CONTROL)},
        "arms": arms, "blocks": blocks, "neighbors": neighbors, "subspace": subspace, "links": links,
        "chain": chain,
    }
    for mutation in (mutate if isinstance(mutate, (tuple, list)) else (mutate,)):
        mutation(bundle)
    return T.add_head_keys(bundle)


# =========================================================================== mutations
def not_trained_out(arm: str):
    """Section 4: training objective above A1's by the same amount in every seed (seed criterion met)."""
    def apply(bundle: dict) -> None:
        bundle["arms"][arm]["objective"] = bundle["arms"]["A1"]["objective"] + 0.05
    return apply


def objective_higher_without_criterion(arm: str):
    """Higher than A1's on average, lower in two of the three seeds: no seed criterion."""
    def apply(bundle: dict) -> None:
        bundle["arms"][arm]["objective"] = bundle["arms"]["A1"]["objective"] + np.array([0.09, -0.03, -0.03])
    return apply


def fails_cap(arm: str, what: str = "dense_credit"):
    """Section 6, "Deckel hält", for a further arm: 5 % in one seed and one side, the limit is 1 %."""
    def apply(bundle: dict) -> None:
        bundle["chain"]["cap"][arm][what][1, 0] = 0.05
    return apply


def cap_at_limit(arm: str):
    """Exactly 1 % on both numbers of "Deckel hält": "höchstens 1 %" still holds."""
    def apply(bundle: dict) -> None:
        bundle["chain"]["cap"][arm]["dense_credit"][1, 0] = 0.01
        bundle["chain"]["cap"][arm]["frac_over"][2, 1] = 0.01
    return apply


def only_seeds(arm: str, keep: list[int]):
    """The arm has complete result files for some of the seeds only."""
    def apply(bundle: dict) -> None:
        entry = bundle["arms"][arm]
        entry["seeds"] = [entry["seeds"][i] for i in keep]
        entry["objective"] = entry["objective"][keep]
        for per_measure in entry["kl"].values():
            for m in MEASURES:
                per_measure[m] = per_measure[m][keep]
        for m in MEASURES:
            bundle["chain"]["noise_arm"][arm][m] = bundle["chain"]["noise_arm"][arm][m][keep]
        for what in ("dense_credit", "frac_over"):
            bundle["chain"]["cap"][arm][what] = bundle["chain"]["cap"][arm][what][keep]
        if arm in bundle["links"]:
            bundle["links"][arm] = {s: v for s, v in bundle["links"][arm].items() if s in entry["seeds"]}
    return apply


def no_block_in(*seed_idx: int):
    """A2 has no dense neuron in these seeds (bundle docstring: the intact value at every stage and zeros
    in dc_num); comparisons of the block exist only between seeds that have one."""
    def apply(bundle: dict) -> None:
        gone = {bundle["seeds"][i] for i in seed_idx}
        for definition in bundle["blocks"]["A2"].values():
            for i in seed_idx:
                definition["n_dense"][i] = 0
                definition["dc_num"][i] = 0.0
                for m in MEASURES:
                    definition["kl_stage"][m][i] = definition["kl_stage"][m][i, 0]
        bundle["neighbors"]["ka_damage"][list(seed_idx)] = 0.0
        sub = bundle["subspace"]
        for part in ("block", "neighbors"):
            sub[part] = {p: v for p, v in sub[part].items() if not gone & {int(s) for s in p.split("-")}}
        sub["block_vs_path"] = {r: {s: v for s, v in per_seed.items() if s not in gone}
                                for r, per_seed in sub["block_vs_path"].items()}
    return apply


def set_block(pair: str, value: dict):
    def apply(bundle: dict) -> None:
        bundle["subspace"]["block"][pair] = value
    return apply


def set_neighbor(pair: str, draw: int, value: dict):
    def apply(bundle: dict) -> None:
        bundle["subspace"]["neighbors"][pair][draw] = value
    return apply


def neighbor_equals_block(pair: str, draw: int):
    def apply(bundle: dict) -> None:
        bundle["subspace"]["neighbors"][pair][draw] = copy.deepcopy(bundle["subspace"]["block"][pair])
    return apply


def neighbor_over_its_heads(pair: str, draw: int, f_nb: float, f_block: float):
    """The neighbour value of ``draw`` in ``pair`` of a draw that covers half of the query heads:
    F of the neighbours ``f_nb`` and F of the block ``f_block``, both over the covered heads."""
    def apply(bundle: dict) -> None:
        bundle["subspace"]["neighbors"][pair][draw] = {"nb": sums(f_nb, (71, draw)), "block": sums(f_block, (72, draw))}
    return apply


def n80_undefined(arm: str):
    """No link of ``arm`` has positive mass: n80 is defined nowhere, its change cannot be computed."""
    def apply(bundle: dict) -> None:
        for link in bundle["links"][arm].values():
            link["n80"] = np.full(link["n80"].shape, np.nan)
    return apply


def cancellation_per_seed(arm: str, seed_idx: int, every_arm: float, this_arm: float):
    """In one seed the links of every arm cancel ``every_arm`` times as much, those of ``arm`` ``this_arm``
    times (on top of any ``link_change``)."""
    def apply(bundle: dict) -> None:
        seed = bundle["seeds"][seed_idx]
        for name, per_seed in bundle["links"].items():
            per_seed[seed]["cancellation"] = per_seed[seed]["cancellation"] * (this_arm if name == arm else every_arm)
    return apply


def n80_on_a_third(arm: str):
    """In every arm two of three links need 10 pairs and the third 100.  In ``arm`` the first two have no
    positive mass (no n80).  On the links where n80 is defined in both arms nothing changes."""
    def apply(bundle: dict) -> None:
        for name, per_seed in bundle["links"].items():
            for link in per_seed.values():
                third = np.arange(link["doc"].size) % LINKS_PER_DOC == LINKS_PER_DOC - 1
                link["n80"] = np.where(third, 100.0, np.nan if name == arm else 10.0)
    return apply


# =========================================================================== scenarios
LOW = {**{a: 0.2 for a in PATH.values()}, **{a: 0.15 for a in CONTROL.values()}}       # no arm recovers
ONE_ARM = {**{a: 0.2 for a in PATH.values()}, "A4r8": 0.8, **{a: 0.3 for a in CONTROL.values()}, "K8": 0.2}
# ranks 0 and 1 recover 20 %; ranks 2, 4, 8 recover 80 % and lead their control by 5 % of the gap
CAP_REFUTED = {"A3": 0.2, "K0": 0.5, "A4r1": 0.2, "K1": 0.5,
               "A4r2": 0.8, "K2": 0.75, "A4r4": 0.8, "K4": 0.75, "A4r8": 0.8, "K8": 0.75}
# rank 0: recovers, K0 is better; rank 1: beats K1, recovers 30 %; rank 2: like rank 0; ranks 4, 8 carry
R_STAR_4 = {"A3": 0.8, "K0": 0.9, "A4r1": 0.3, "K1": 0.0, "A4r2": 0.8, "K2": 0.9,
            "A4r4": 0.8, "K4": 0.2, "A4r8": 0.8, "K8": 0.2}
ONLY_RANK_4_SAME = {0: 0.05, 1: 0.05, 2: 0.05, 4: 0.92, 8: 0.05}
ALL_WORSE = {a: {"cancellation": 1.3} for a in PATH.values()}
WIDE = (0.82, 1.0, 1.18)                  # seeds that differ by 18 % in every arm
KN_WITHOUT_CRITERION = {"KA": 0.30, "KN": [0.4, 0.4, -0.2]}

SCENARIOS = {
    "yes": lambda: make_bundle(),
    "yes_five_seeds": lambda: make_bundle(seeds=SEEDS5),
    # ---- E3
    "e3_one_arm": lambda: make_bundle(recovery=ONE_ARM),
    "e3_not_established": lambda: make_bundle(recovery={**LOW, "A4r8": 0.65}, doc_noise={"A4r8": 1.0}),
    "e3_no_midpoint_criterion": lambda: make_bundle(recovery={**LOW, "A4r8": [0.55, 0.9, 0.55]}),
    "e3_below_pooled_sd": lambda: make_bundle(seed_effects=WIDE,
                                              recovery={**LOW, "A4r8": [0.5 + 0.2 / e for e in WIDE]}),
    "e3_one_measure": lambda: make_bundle(recovery={**{a: {"KA": 0.8, "KN": 0.2} for a in PATH.values()},
                                                    **{a: {"KA": 0.2, "KN": 0.0} for a in CONTROL.values()}}),
    "m_star_ka": lambda: make_bundle(gap=KN_WITHOUT_CRITERION,
                                     recovery={**{a: {"KA": 0.8, "KN": 0.0} for a in PATH.values()},
                                               **{a: {"KA": 0.2, "KN": 0.0} for a in CONTROL.values()}}),
    "e3_refuted": lambda: make_bundle(recovery=LOW),
    "e3_refuted_five_seeds": lambda: make_bundle(seeds=SEEDS5, recovery=LOW),
    "e3_refuted_objective_higher_no_criterion": lambda: make_bundle(
        recovery=LOW, mutate=objective_higher_without_criterion("A4r8")),
    "e3_refuted_A4r8_two_seeds": lambda: make_bundle(recovery=LOW, mutate=only_seeds("A4r8", [0, 1])),
    "e3_refuted_cap_at_limit": lambda: make_bundle(recovery=LOW, mutate=cap_at_limit("A4r8")),
    "e3_largest_rank_one_seed": lambda: make_bundle(recovery={**LOW, "A4r8": [0.1, 0.1, 0.6]}),
    "e3_largest_rank_one_of_five_seeds": lambda: make_bundle(
        seeds=SEEDS5, recovery={**LOW, "A4r8": [0.1, 0.1, 0.1, 0.1, 0.6]}),
    "e3_smaller_rank_one_seed": lambda: make_bundle(recovery={**LOW, "A4r1": [0.1, 0.1, 0.6]}),
    "e3_one_arm_open": lambda: make_bundle(recovery={**LOW, "A4r2": 0.4}, doc_noise={"A4r2": 1.0}),
    "e3_one_arm_not_trained_out": lambda: make_bundle(recovery=ONE_ARM, mutate=not_trained_out("A4r8")),
    "e3_one_arm_fails_cap": lambda: make_bundle(recovery=ONE_ARM, mutate=fails_cap("A4r8")),
    "e3_refuted_A4r2_not_trained_out": lambda: make_bundle(recovery=LOW, mutate=not_trained_out("A4r2")),
    "e3_refuted_A4r2_recovers_not_trained_out": lambda: make_bundle(recovery={**LOW, "A4r2": 0.8},
                                                                    mutate=not_trained_out("A4r2")),
    "e2_refuted": lambda: make_bundle(gap=0.03),
    "e2_open": lambda: make_bundle(gap=[0.45, 0.45, -0.05]),
    # ---- Kapazitaet
    "r_star_4": lambda: make_bundle(recovery=R_STAR_4, f_path=ONLY_RANK_4_SAME),
    "cap_refuted": lambda: make_bundle(recovery=CAP_REFUTED),
    "cap_half_gap_in_one_seed_rank_4": lambda: make_bundle(recovery={**CAP_REFUTED, "K4": [1.1, 1.1, 0.2]}),
    "cap_half_gap_in_one_seed_rank_1": lambda: make_bundle(recovery={**CAP_REFUTED, "K1": [0.5, 0.5, -0.45]}),
    "cap_lead_above_sesoi_in_one_seed": lambda: make_bundle(recovery={**CAP_REFUTED, "K4": [1.0, 1.0, 0.5]}),
    "cap_refuted_without_K1": lambda: make_bundle(recovery=CAP_REFUTED, absent=("K1",)),
    "cap_refuted_without_A4r1": lambda: make_bundle(recovery=CAP_REFUTED, absent=("A4r1",)),
    "cap_refuted_K8_not_trained_out": lambda: make_bundle(recovery=CAP_REFUTED, mutate=not_trained_out("K8")),
    "cap_refuted_K0_fails_cap": lambda: make_bundle(recovery=CAP_REFUTED, mutate=fails_cap("K0", "frac_over")),
    "cap_refuted_K2_not_trained_out": lambda: make_bundle(recovery=CAP_REFUTED, mutate=not_trained_out("K2")),
    "cap_one_rank_open": lambda: make_bundle(recovery={**CAP_REFUTED, "K2": 0.5}, doc_noise={"K2": 1.0}),
    "cap_mixed_measures": lambda: make_bundle(recovery={**{a: {"KA": 0.2, "KN": 0.8} for a in PATH.values()},
                                                        **{a: {"KA": -0.2, "KN": 0.75} for a in CONTROL.values()}}),
    "lead_13_noisy": lambda: make_bundle(recovery={a: 0.67 for a in CONTROL.values()},
                                         doc_noise={a: 0.10 for a in CONTROL.values()}),
    "lead_8_noisy": lambda: make_bundle(recovery={a: 0.715 for a in CONTROL.values()},
                                        doc_noise={a: 0.06 for a in CONTROL.values()}),
    "lead_8_exact": lambda: make_bundle(recovery={a: 0.715 for a in CONTROL.values()}),
    "lead_below_sesoi_in_one_seed": lambda: make_bundle(recovery={a: [0.64, 0.64, 0.71] for a in CONTROL.values()}),
    "lead_without_seed_criterion": lambda: make_bundle(recovery={a: [0.68, -0.1, 0.68] for a in CONTROL.values()}),
    "lead_not_established": lambda: make_bundle(recovery={a: 0.5 for a in CONTROL.values()},
                                                doc_noise={a: 1.0 for a in CONTROL.values()}),
    "one_arm_K8_not_trained_out": lambda: make_bundle(recovery=ONE_ARM, mutate=not_trained_out("K8")),
    # ---- cuts (section 12)
    "yes_cut": lambda: make_bundle(absent=CUT),
    "e3_refuted_cut": lambda: make_bundle(recovery=LOW, absent=CUT),
    "cap_refuted_cut": lambda: make_bundle(recovery=CAP_REFUTED, absent=CUT),
    "r_star_8_cut": lambda: make_bundle(recovery={"K0": 0.9, "K1": 0.9}, absent=CUT),
    # ---- Unterraum
    "sub_block_other": lambda: make_bundle(f_block=0.05),
    "sub_path_other": lambda: make_bundle(f_path=0.05),
    "sub_path_other_rank_0_only": lambda: make_bundle(f_path={0: 0.05}, f_path_full={1: 0.4, 2: 0.4, 4: 0.4, 8: 0.4}),
    "sub_path_same_rank_0_only": lambda: make_bundle(f_path={1: 0.05, 2: 0.05, 4: 0.05, 8: 0.05}),
    "sub_block_other_full_low_in_one_pair": lambda: make_bundle(f_block=0.05, f_block_full={"0-2": 0.4}),
    "sub_path_other_full_low_in_one_pair": lambda: make_bundle(f_path={0: 0.05}, f_path_full={0: {"0-2": 0.4}}),
    "sub_block_full_low_path_other": lambda: make_bundle(f_block=0.05, f_block_full={"0-2": 0.4}, f_path={0: 0.05}),
    "sub_neighbor_above_block": lambda: make_bundle(mutate=set_neighbor("0-1", 3, sums(0.99, (61,)))),
    "sub_neighbor_equals_block": lambda: make_bundle(mutate=neighbor_equals_block("1-2", 7)),
    # a draw covering half of the heads: F of the block over all heads (0.95) is above the
    # neighbours' 0.6, over the covered heads (0.5) it is not; and the reverse (0.97 against 0.95
    # over all heads, against 0.99 over the covered heads)
    "sub_neighbor_above_block_over_its_heads": lambda: make_bundle(mutate=neighbor_over_its_heads("0-1", 3, 0.6, 0.5)),
    "sub_neighbor_below_block_over_its_heads": lambda: make_bundle(
        mutate=neighbor_over_its_heads("0-1", 3, 0.97, 0.99)),
    "sub_block_same_wide_interval": lambda: make_bundle(mutate=set_block("0-1", heavy_sums(0.5, 1.0))),
    "sub_block_other_wide_interval": lambda: make_bundle(f_block=0.05, mutate=set_block("0-1", heavy_sums(0.5, 0.0))),
    "sub_block_other_in_two_pairs": lambda: make_bundle(f_block={"0-1": 0.05, "0-2": 0.05}),
    "sub_path_middling_in_one_pair": lambda: make_bundle(f_path={0: {"0-2": 0.5}}),
    "sub_block_and_path_low_in_different_pairs": lambda: make_bundle(f_block={"0-1": 0.05, "1-2": 0.05},
                                                                     f_path={0: {"0-2": 0.05, "1-2": 0.05}}),
    "sub_no_r_star_block_other": lambda: make_bundle(recovery={**LOW, "A4r8": [0.55, 0.9, 0.55]}, f_block=0.05),
    "sub_block_in_two_seeds_same": lambda: make_bundle(mutate=no_block_in(2)),
    "sub_block_in_two_seeds_other": lambda: make_bundle(f_block=0.05, mutate=no_block_in(2)),
    "sub_block_in_one_seed": lambda: make_bundle(mutate=no_block_in(1, 2)),
    # ---- caveats that hang on r* (section 7)
    "bvp_low_for_r_star": lambda: make_bundle(f_block_vs_path={0: {1: 0.3}}),
    "bvp_low_for_other_rank": lambda: make_bundle(f_block_vs_path={8: 0.3}),
    "r_star_arm_better_than_A2": lambda: make_bundle(recovery={"A3": 1.2}),
    "other_arm_better_than_A2": lambda: make_bundle(recovery={"A4r8": 1.2}),
    # ---- E5
    "e5_all_worse": lambda: make_bundle(link_change=ALL_WORSE),
    "e5_mixed": lambda: make_bundle(link_change={"A4r8": {"n80": 1.3}, "A4r1": {"cancellation": 0.8, "n80": 0.8},
                                                 "A4r4": {"cancellation": "split"}}),
    "e5_common_links": lambda: make_bundle(mutate=n80_on_a_third("A4r2")),
    "e5_seed_medians_differ": lambda: make_bundle(link_change={"A4r8": {"cancellation": 1.2}},
                                                  mutate=cancellation_per_seed("A4r8", 2, 5.0, 5.5)),
    "r_star_4_A4r4_worse": lambda: make_bundle(recovery=R_STAR_4, f_path=ONLY_RANK_4_SAME,
                                               link_change={"A4r4": {"cancellation": 1.3}}),
    "r_star_4_A3_worse": lambda: make_bundle(recovery=R_STAR_4, f_path=ONLY_RANK_4_SAME,
                                             link_change={"A3": {"cancellation": 1.3}}),
    "e3_refuted_all_worse": lambda: make_bundle(recovery=LOW, link_change=ALL_WORSE),
}
# A2 is not trained out (objective above A1's by the seed criterion); E3 / Kapazität refuted by the path arms
SCENARIOS["e3_refuted_A2_not_trained_out"] = lambda: make_bundle(recovery=LOW, mutate=not_trained_out("A2"))
SCENARIOS["cap_refuted_A2_not_trained_out"] = lambda: make_bundle(recovery=CAP_REFUTED, mutate=not_trained_out("A2"))
# E5 of A3 with n80 defined on no link: cancellation 30 % up in one bundle, unchanged in the other
SCENARIOS["e5_worse_n80_not_computable"] = lambda: make_bundle(link_change={"A3": {"cancellation": 1.3}},
                                                                mutate=n80_undefined("A3"))
SCENARIOS["e5_unchanged_n80_not_computable"] = lambda: make_bundle(mutate=n80_undefined("A3"))
for _arm in ("A3", "A4r1", "A4r8"):          # the path arms a refutation of E3 needs (section 4)
    SCENARIOS[f"e3_refuted_without_{_arm}"] = lambda arm=_arm: make_bundle(recovery=LOW, absent=(arm,))
    SCENARIOS[f"e3_refuted_{_arm}_not_trained_out"] = lambda arm=_arm: make_bundle(
        recovery=LOW, mutate=not_trained_out(arm))
    SCENARIOS[f"e3_refuted_{_arm}_fails_cap"] = lambda arm=_arm: make_bundle(recovery=LOW, mutate=fails_cap(arm))


@lru_cache(maxsize=None)
def bundle_of(name: str) -> dict:
    return SCENARIOS[name]()


@lru_cache(maxsize=None)
def result(name: str) -> dict:
    """One analysis per scenario, shared by every test that looks at it (never modify it)."""
    bundle = copy.deepcopy(bundle_of(name))
    if threadpool_limits is None:  # pragma: no cover
        return endpoints.analyse(bundle, reps=REPS, reps_median=REPS_MEDIAN)
    with threadpool_limits(limits=1, user_api="blas"):
        return endpoints.analyse(bundle, reps=REPS, reps_median=REPS_MEDIAN)


def state(name: str, condition: str) -> str:
    return result(name)["conditions"][condition]


def refuted(name: str) -> list[str]:
    return sorted(k for k, v in result(name)["conditions"].items() if v == FAIL)


def has_note(name: str, text: str) -> bool:
    return any(text in note for note in result(name)["notes"])


def flags(name: str, rank: int) -> tuple[bool, bool]:
    """("holt den Großteil zurück", "schlägt seine Kontrolle") of a rank, as reported."""
    entry = result(name)["main"]["ranks"][rank]
    return bool(entry["recovers_majority"]), bool(entry["beats_control"])


# =========================================================================== the planted numbers, from the text
def kl(name: str, arm: str, m: str) -> np.ndarray:
    return bundle_of(name)["arms"][arm]["kl"]["primary"][m]


def seed_means(name: str, arm: str, m: str) -> np.ndarray:
    """KL_m(a, σ): the mean over the documents of one seed (section 3)."""
    return kl(name, arm, m).mean(axis=1)


def seed_criterion(x, y) -> bool:
    """Section 4, "Seed-Kriterium": (1) every difference has the sign of the mean difference, (2) the mean
    difference exceeds the pooled standard deviation over seeds within the two series, (3) a paired t-test
    of the differences rejects two-sided at 5 %."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    d = x - y
    n = d.size
    same_sign = bool(d.mean() != 0 and np.all(np.sign(d) == np.sign(d.mean())))
    above_pooled_sd = bool(abs(d.mean()) > np.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2))
    paired_t = bool(abs(d.mean()) > sps.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n))
    return same_sign and above_pooled_sd and paired_t


def ratio_z(num: np.ndarray, den: np.ndarray, null: float) -> tuple[float, float]:
    """θ = mean(num) / mean(den) over seeds and documents (section 3) and its distance from ``null`` in
    standard errors of the document bootstrap (delta method on the per-document means over seeds).  An
    established statement in a Holm family of 52 needs well over 3.3 standard errors."""
    num, den = num.mean(axis=0), den.mean(axis=0)
    theta = num.mean() / den.mean()
    se = np.sqrt(np.mean((num - theta * den) ** 2) / num.size) / abs(den.mean())
    return float(theta), float((theta - null) / se)


def recovery_z(name: str, arm: str, m: str) -> tuple[float, float]:
    """R_m(a) against 0.5."""
    return ratio_z(kl(name, "A1", m) - kl(name, arm, m), kl(name, "A1", m) - kl(name, "A2", m), 0.5)


def lead_z(name: str, rank: int, m: str, null: float) -> tuple[float, float]:
    """d_m(r) = D_m(r) / L_m against ``null`` (D_m(r) against 0 has the same z for null = 0)."""
    return ratio_z(kl(name, CONTROL[rank], m) - kl(name, PATH[rank], m),
                   kl(name, "A1", m) - kl(name, "A2", m), null)


def seed_recovery(name: str, arm: str, m: str) -> np.ndarray:
    a1, a2 = seed_means(name, "A1", m), seed_means(name, "A2", m)
    return (a1 - seed_means(name, arm, m)) / (a1 - a2)


def seed_lead(name: str, rank: int, m: str) -> np.ndarray:
    """d_m(r, σ) = D_m(r, σ) / L_m(σ)."""
    a1, a2 = seed_means(name, "A1", m), seed_means(name, "A2", m)
    return (seed_means(name, CONTROL[rank], m) - seed_means(name, PATH[rank], m)) / (a1 - a2)


def midpoint_criterion(name: str, arm: str, m: str) -> bool:
    """E3: the seed criterion for ½ (KL_m(A1, σ) + KL_m(A2, σ)) against KL_m(a, σ)."""
    a1, a2 = seed_means(name, "A1", m), seed_means(name, "A2", m)
    return seed_criterion(0.5 * (a1 + a2), seed_means(name, arm, m))


def control_criterion(name: str, rank: int, m: str) -> bool:
    """Kapazität: the seed criterion for KL_m(Kontrolle, σ) against KL_m(Pfad-Arm, σ)."""
    return seed_criterion(seed_means(name, CONTROL[rank], m), seed_means(name, PATH[rank], m))


def f_of(s: dict, weights: np.ndarray | None = None):
    """F = sum xy / sqrt(sum xx * sum yy) over documents (section 5, Unterraum); replicates with weights."""
    if weights is None:
        return float(np.sum(s["xy"]) / np.sqrt(np.sum(s["xx"]) * np.sum(s["yy"])))
    return (weights @ s["xy"]) / np.sqrt((weights @ s["xx"]) * (weights @ s["yy"]))


def f_interval(s: dict) -> tuple[float, float]:
    """The 95 % percentile interval of F over ``stats.bootstrap_weights(48, 10 000, seed=0)`` (section 5)."""
    reps = f_of(s, bootstrap_weights(N_SUB, 10_000, seed=0))
    lo, hi = np.quantile(reps, [0.025, 0.975])
    return float(lo), float(hi)


# =========================================================================== the factory itself
def test_plant_clear_yes():
    """Gap 30 % in both measures, path arms recover 80 %, controls 20 %: exactly, in every seed."""
    name = "yes"
    for m in MEASURES:
        a1, a2 = seed_means(name, "A1", m), seed_means(name, "A2", m)
        np.testing.assert_allclose((a1 - a2) / a1, 0.30, rtol=1e-9)
        assert seed_criterion(a1, a2)
        for rank in RANKS:
            np.testing.assert_allclose(seed_recovery(name, PATH[rank], m), 0.8, rtol=1e-9)
            np.testing.assert_allclose(seed_lead(name, rank, m), 0.6, rtol=1e-9)
            assert midpoint_criterion(name, PATH[rank], m) and control_criterion(name, rank, m)
            assert recovery_z(name, PATH[rank], m)[1] > 30
            assert lead_z(name, rank, m, 0.10)[1] > 30


def test_clear_yes():
    # 7, rule 4: "Sind alle sechs erfüllt: Ja, solange keine Variante einer Bedingung widerspricht."
    res = result("yes")
    assert res["chain"] == {k: PASS for k in res["chain"]}
    assert res["conditions"] == {k: PASS for k in res["conditions"]} and len(res["conditions"]) == 6
    assert res["verdict"] == JA
    # 7: "bei einem Ja die Maße in M* und r*".  Every rank carries, so r* is the smallest rank, 0.
    assert res["main"]["gap"]["M_star"] == ["KA", "KN"]
    assert res["main"]["r_star"] == 0
    # no trigger of a caveat fixed in advance is planted (7, "Vorab festgelegte Vorbehalte")
    assert res["notes"] == []


def test_main_family_holds_the_planned_tests_of_e3_capacity_and_e5():
    # 5, Hauptfamilie: "E1: 2. E2: 4. E3: 10. Kapazität: 20. E4: 6. E5: 10. Zusammen 52."  E3: "R_m(a) gegen
    # 0,5 für die fünf Pfad-Arme und beide Maße"; Kapazität: "D_m(r) gegen 0 und d_m(r) gegen 0,10 für die
    # fünf Ränge und beide Maße"; E5: "Änderung gegen 0,10, zehn Tests".
    res = result("yes")
    assert res["family_sizes"]["main"] == 52
    keys = list(res["tests"]["main"])
    assert len(keys) == 52
    assert sum(k.startswith("main:R_") for k in keys) == 10
    assert sum(k.startswith(("main:D_", "main:d_")) for k in keys) == 20
    assert sum(k.startswith("E5:") for k in keys) == 10
    for m in MEASURES:
        for rank in RANKS:
            assert res["tests"]["main"][f"main:R_{m}_r{rank}"]["null"] == 0.5
            assert res["tests"]["main"][f"main:D_{m}_r{rank}"]["null"] == 0.0
            assert res["tests"]["main"][f"main:d_{m}_r{rank}"]["null"] == pytest.approx(0.10)


def test_clear_yes_with_five_seeds():
    # 2: "Seeds. 0, 1 und 2 für jeden Arm ... Alle Regeln gelten unverändert für mehr Seeds."
    res = result("yes_five_seeds")
    assert res["conditions"] == {k: PASS for k in res["conditions"]}
    assert res["verdict"] == JA
    assert res["main"]["r_star"] == 0
    # Unterraum: "Für jedes Seed-Paar ..." -- ten pairs of five seeds
    assert len(res["subspace"]["block"]) == 10 and len(res["subspace"]["path"]) == 10
    assert all(v["lo"] >= 0.7 for part in ("block", "path") for v in res["subspace"][part].values())


# =========================================================================== E3 Rückgewinn
def test_e3_met_when_exactly_one_path_arm_recovers_the_majority():
    # 5, E3, erfüllt: "Mindestens ein Pfad-Arm holt den Großteil zurück."
    name = "e3_one_arm"
    for m in MEASURES:
        assert recovery_z(name, "A4r8", m)[1] > 30 and midpoint_criterion(name, "A4r8", m)
        for rank in (0, 1, 2, 4):
            assert recovery_z(name, PATH[rank], m)[1] < -30
    res = result(name)
    assert res["conditions"]["recovery"] == PASS
    assert {r: flags(name, r)[0] for r in RANKS} == {0: False, 1: False, 2: False, 4: False, 8: True}
    # Kapazität: rank 8 is the only rank that can carry, and it leads K8 by 60 % of the gap
    assert res["conditions"]["beats_capacity"] == PASS
    assert res["main"]["r_star"] == 8
    assert res["verdict"] == JA


def test_plant_recovery_not_established():
    """R(A4r8) = 0.65 in every seed with the seed criterion for the midpoint, but the documents of the
    arm are so noisy that R > 0.5 is less than one and a half standard errors from 0.5; d(8) = 0.45 is
    not established below 0.10 either."""
    name = "e3_not_established"
    for m in MEASURES:
        np.testing.assert_allclose(seed_recovery(name, "A4r8", m), 0.65, rtol=1e-9)
        assert midpoint_criterion(name, "A4r8", m)
        theta, z = recovery_z(name, "A4r8", m)
        assert theta == pytest.approx(0.65, abs=1e-9) and 0 < z < 1.5
        assert lead_z(name, 8, m, 0.10)[1] > 0
        for rank in (0, 1, 2, 4):
            assert recovery_z(name, PATH[rank], m)[1] < -30


def test_e3_majority_needs_an_established_recovery():
    # 5, E3: "holt den Großteil zurück, wenn für jedes Maß in M* gilt: R_m(a) > 0,5 ist belegt, und ..."
    res = result("e3_not_established")
    assert flags("e3_not_established", 8)[0] is False
    # not met (no arm recovers the majority), not refuted (R < 0.5 is not established for A4r8)
    assert res["conditions"]["recovery"] in OPEN
    # Kapazität: no rank carries; rank 8 is not established as unable to carry
    assert res["conditions"]["beats_capacity"] in OPEN
    assert res["main"]["r_star"] is None
    assert res["verdict"] == UNDECIDED


def test_plant_recovery_without_midpoint_criterion():
    """R(A4r8) = 0.55, 0.9, 0.55: above one half in every seed and far above it on all documents, but the
    differences to the midpoint vary too much for the paired t-test.  The seed criterion for A1 against
    the arm would be met: only the midpoint makes the difference."""
    name = "e3_no_midpoint_criterion"
    for m in MEASURES:
        assert np.all(seed_recovery(name, "A4r8", m) > 0.5)
        assert not midpoint_criterion(name, "A4r8", m)
        assert seed_criterion(seed_means(name, "A1", m), seed_means(name, "A4r8", m))
        theta, z = recovery_z(name, "A4r8", m)
        assert theta > 0.65 and z > 30


def test_e3_majority_needs_the_seed_criterion_for_the_midpoint():
    # 5, E3: "... und das Seed-Kriterium ist erfüllt für die Mitte zwischen A1 und A2,
    # ½ (KL_m(A1, σ) + KL_m(A2, σ)), gegen KL_m(a, σ)."
    res = result("e3_no_midpoint_criterion")
    assert flags("e3_no_midpoint_criterion", 8)[0] is False
    assert res["conditions"]["recovery"] in OPEN
    assert res["main"]["r_star"] is None
    assert res["verdict"] == UNDECIDED


def test_plant_recovery_below_pooled_seed_sd():
    """Seeds that differ by 18 % in every arm; R(A4r8, σ) = 0.5 + 0.2 / e(σ), so the difference to the
    midpoint is the same in every seed (signs and paired t-test hold), but smaller than the pooled
    standard deviation over seeds within the two series: part (2) of the seed criterion fails."""
    name = "e3_below_pooled_sd"
    for m in MEASURES:
        mid = 0.5 * (seed_means(name, "A1", m) + seed_means(name, "A2", m))
        arm = seed_means(name, "A4r8", m)
        d = mid - arm
        assert np.all(d > 0) and d.std(ddof=1) < 1e-3 * d.mean()
        assert abs(d.mean()) < np.sqrt((mid.var(ddof=1) + arm.var(ddof=1)) / 2)
        assert not midpoint_criterion(name, "A4r8", m)
        assert np.all(seed_recovery(name, "A4r8", m) > 0.65) and recovery_z(name, "A4r8", m)[1] > 30


def test_e3_majority_needs_the_difference_to_exceed_the_seed_spread():
    # 4, Seed-Kriterium: "(2) der Betrag der mittleren Differenz größer ist als die gepoolte
    # Standardabweichung über die Seeds innerhalb der beiden Reihen"
    res = result("e3_below_pooled_sd")
    assert res["conditions"]["gap"] == PASS
    assert flags("e3_below_pooled_sd", 8)[0] is False
    assert res["conditions"]["recovery"] in OPEN


def test_e3_majority_needs_every_measure_in_m_star():
    # 5, E3: "wenn für jedes Maß in M* gilt".  Both measures are in M*; the path arms recover 80 % in KA
    # and 20 % in KN.  Not refuted either: R_KA < 0.5 is not established.
    res = result("e3_one_measure")
    assert res["main"]["gap"]["M_star"] == ["KA", "KN"]
    assert not any(flags("e3_one_measure", r)[0] for r in RANKS)
    assert res["conditions"]["recovery"] in OPEN
    assert res["conditions"]["beats_capacity"] in OPEN
    assert res["verdict"] == UNDECIDED


def test_plant_m_star_without_kn():
    """The gap in KN is 40 %, 40 %, -20 %: no seed criterion, so KN is not in M*."""
    name = "m_star_ka"
    assert seed_criterion(seed_means(name, "A1", "KA"), seed_means(name, "A2", "KA"))
    assert not seed_criterion(seed_means(name, "A1", "KN"), seed_means(name, "A2", "KN"))
    np.testing.assert_allclose(seed_recovery(name, "A3", "KN"), 0.0, atol=1e-9)


def test_e3_and_capacity_look_only_at_measures_in_m_star():
    # 5, E2: "M* ist die Menge dieser Maße."  E3 and Kapazität: "für jedes Maß in M*".  In KN no path arm
    # recovers anything; with M* = {KA} that does not matter.  0: "Ein Ja kann allein auf der
    # Attention-KL beruhen".
    res = result("m_star_ka")
    assert res["main"]["gap"]["M_star"] == ["KA"]
    assert res["conditions"]["recovery"] == PASS
    assert res["conditions"]["beats_capacity"] == PASS
    assert res["main"]["r_star"] == 0
    assert res["verdict"] == JA


def test_plant_e3_refuted():
    name = "e3_refuted"
    for m in MEASURES:
        for rank in RANKS:
            np.testing.assert_allclose(seed_recovery(name, PATH[rank], m), 0.2, rtol=1e-9)
            assert recovery_z(name, PATH[rank], m)[1] < -30
            assert np.all(seed_lead(name, rank, m) < 0.5)


def test_e3_refuted():
    # 5, E3, widerlegt: "Für jeden gelaufenen Pfad-Arm und jedes Maß in M* ist R_m(a) < 0,5 belegt. In
    # jedem Seed gilt R_m < 0,5 für den Arm mit dem größten gelaufenen Rang".
    res = result("e3_refuted")
    assert res["conditions"]["recovery"] == FAIL
    # 7, rule 3: "Ist eine Bedingung widerlegt: Nein"; "bei einem Nein die widerlegten Bedingungen"
    assert refuted("e3_refuted") == ["recovery"]
    assert res["verdict"] == NEIN


def test_capacity_is_not_evaluated_when_e3_is_refuted():
    # 5, Kapazität: "Voraussetzung: E2 erfüllt und E3 nicht widerlegt."  4, Zustände: "Unklar ist sie auch,
    # wenn sie sich nicht auswerten lässt, weil eine Voraussetzung fehlt."  Without the precondition the
    # row "widerlegt" would hold here (R < 0.5 established for every rank, no lead near half the gap).
    res = result("e3_refuted")
    assert res["conditions"]["beats_capacity"] in OPEN
    assert res["main"]["r_star"] is None


def test_e3_refuted_with_five_seeds():
    res = result("e3_refuted_five_seeds")
    assert res["conditions"]["recovery"] == FAIL
    assert res["conditions"]["beats_capacity"] in OPEN
    assert res["verdict"] == NEIN


@pytest.mark.parametrize("arm", ["A3", "A4r1", "A4r8"])
def test_e3_not_refuted_when_a_required_arm_did_not_run(arm):
    # 4: "E3 kann nur widerlegt sein, wenn A3, A4r1 und A4r8 gelaufen und austrainiert sind, die Kapazität
    # nur, wenn das zusätzlich für K0, K1 und K8 gilt."
    res = result(f"e3_refuted_without_{arm}")
    assert res["chain"] == {k: PASS for k in res["chain"]}
    assert res["conditions"]["recovery"] in OPEN
    assert res["conditions"]["beats_capacity"] in OPEN
    assert res["verdict"] == UNDECIDED


@pytest.mark.parametrize("arm", ["A3", "A4r1", "A4r8"])
def test_e3_not_refuted_when_a_required_arm_is_not_trained_out(arm):
    # 4: "Ist das Trainingsziel eines solchen Arms höher als das von A1 und das Seed-Kriterium dafür
    # erfüllt, ist er nicht austrainiert. ... Ein nicht austrainierter Arm widerlegt nichts"
    arms = bundle_of(f"e3_refuted_{arm}_not_trained_out")["arms"]
    assert seed_criterion(arms[arm]["objective"], arms["A1"]["objective"])
    assert np.all(arms[arm]["objective"] > arms["A1"]["objective"])
    res = result(f"e3_refuted_{arm}_not_trained_out")
    assert res["conditions"]["recovery"] in OPEN
    assert res["conditions"]["beats_capacity"] in OPEN
    assert res["verdict"] == UNDECIDED


@pytest.mark.parametrize("arm", ["A3", "A4r1", "A4r8"])
def test_e3_not_refuted_when_a_required_arm_fails_its_cap_check(arm):
    # 6, Messkette: "„Deckel hält“ und „Budget-Parität“ gelten sinngemäß für jeden weiteren Arm mit
    # Pro-Neuron-Deckel ... Verfehlt sie ein Pfad-Arm oder eine Kapazitätskontrolle, gilt der Arm als nicht
    # gelaufen."  The check of the measuring chain (A1) still passes.
    res = result(f"e3_refuted_{arm}_fails_cap")
    assert res["chain"] == {k: PASS for k in res["chain"]}
    assert res["conditions"]["recovery"] in OPEN
    assert res["verdict"] == UNDECIDED


@pytest.mark.parametrize("name", ["e3_one_arm_not_trained_out", "e3_one_arm_fails_cap"])
def test_e3_not_met_by_a_path_arm_that_counts_as_not_run(name):
    # 4: "ein nicht austrainierter Pfad-Arm ... zählt für seinen Rang als nicht gelaufen"; 6: "Verfehlt sie ein
    # Pfad-Arm ..., gilt der Arm als nicht gelaufen."  A4r8 is the only arm that recovers the majority: nothing
    # is met, and without A4r8 nothing can be refuted.
    res = result(name)
    assert res["conditions"]["recovery"] in OPEN
    assert res["conditions"]["beats_capacity"] in OPEN
    assert res["main"]["r_star"] is None
    assert res["verdict"] == UNDECIDED


@pytest.mark.parametrize("name", ["e3_refuted_A4r2_not_trained_out", "e3_refuted_A4r2_recovers_not_trained_out"])
def test_e3_refuted_when_only_a_cuttable_path_arm_is_not_trained_out(name):
    # 4: a path arm that is not trained out "zählt für seinen Rang als nicht gelaufen"; E3, widerlegt: "Für
    # jeden gelaufenen Pfad-Arm ..."; A4r2 is not among A3, A4r1, A4r8.  Even an A4r2 that recovers 80 % of
    # the gap does not count.  4, Zustände: "Wo beide Zeilen zuträfen, gilt „widerlegt“."
    arms = bundle_of(name)["arms"]
    assert seed_criterion(arms["A4r2"]["objective"], arms["A1"]["objective"])
    res = result(name)
    assert res["conditions"]["recovery"] == FAIL
    assert res["verdict"] == NEIN


@pytest.mark.parametrize("name, condition", [("e3_refuted_A2_not_trained_out", "recovery"),
                                             ("cap_refuted_A2_not_trained_out", "beats_capacity")])
def test_a2_that_is_not_trained_out_leaves_refutations_of_e3_and_capacity_standing(name, condition):
    # 4, "Gelaufen, austrainiert": "Ist A2 nicht austrainiert, sind E1, E2, E4 und der Teil „Block“ von
    # Unterraum nicht widerlegt ... E3, Kapazität und der Teil „Pfad“ hängen nur an den dort genannten Armen:
    # Ein schlechter trainiertes A2 macht die Lücke kleiner und R_m und d_m damit größer, eine Widerlegung
    # dort gilt also erst recht."
    arms = bundle_of(name)["arms"]
    assert seed_criterion(arms["A2"]["objective"], arms["A1"]["objective"])
    assert np.all(arms["A2"]["objective"] > arms["A1"]["objective"])
    res = result(name)
    assert res["main"]["budget_arm_trained_out"] is False
    assert res["conditions"]["gap"] == PASS              # "erfüllt" does not ask for a trained-out arm
    assert res["conditions"][condition] == FAIL
    assert res["main"]["refutations_withdrawn_not_trained_out"] == []
    assert refuted(name) == [condition]
    assert res["verdict"] == NEIN and res["rests_on"] == [condition]


@pytest.mark.parametrize("name, rank", [("e3_refuted_A4r2_not_trained_out", 2), ("e3_one_arm_fails_cap", 8),
                                        ("e3_refuted_A4r8_two_seeds", 8)])
def test_tests_of_an_arm_that_counts_as_not_run_cannot_be_computed(name, rank):
    # 4, "p-Wert": "Die Tests eines Arms, der nicht gelaufen ist oder in einer Lesart als nicht gelaufen zählt,
    # lassen sich dort nicht rechnen."  "Ein Test, der sich nicht rechnen lässt, bleibt in seiner Familie und
    # belegt nichts."  The arm's files exist, but it is not trained out, misses its cap check, or lacks a
    # seed: its tests of E3, Kapazität and E5 stay in the family of 52 without a p-value.
    res = result(name)
    table = res["tests"]["main"]
    assert res["family_sizes"]["main"] == 52 and len(table) == 52
    keys = ([f"main:{t}_{m}_r{rank}" for t in ("R", "D", "d") for m in MEASURES]
            + [f"E5:{q}_r{rank}" for q in ("cancellation", "n80")])
    for key in keys:
        assert np.isnan(table[key]["p"]) and table[key]["reject"] is False, key
    assert res["readability"][rank] == E5_OPEN
    assert all(np.isfinite(table[f"main:R_{m}_r{r}"]["p"]) for m in MEASURES for r in RANKS if r != rank)
    # the same in the variant "Fenster", whose family keeps its 38 planned tests, when the arm is known not to
    # count for its rank (not trained out, or its cap check fails): the variant ran without it (6, Varianten,
    # wave 3b R.6 as wave 3e A.1 amends it: "Ein Arm, der den Deckel verfehlt, und einer, der nicht austrainiert
    # ist, zählen hier wie dort für ihren Rang als nicht gelaufen; die Variante ist trotzdem gelaufen").  A4r8
    # without seed 2 has no results for a planned seed, so whether it holds its cap and is trained out is unknown,
    # not known to fail: the variant did not run ("Ist ein Arm nicht gelaufen oder ist unbekannt, ob er den Deckel
    # hält oder ob er austrainiert ist, ... ist sie dann nicht gelaufen"), as before wave 3b; under wave 3b R.6 it
    # ran
    if name == "e3_refuted_A4r8_two_seeds":
        assert res["variants"]["windows"]["ran"] is False and "windows" not in res["tests"], res["variants"]["windows"]
        assert res["verdict"] == UNDECIDED and res["reasons"] == ["Variante nicht gelaufen: verschobene Fenster"]
        return
    assert res["variants"]["windows"]["ran"] is True, res["variants"]["windows"]
    windows = res["tests"]["windows"]
    assert res["family_sizes"]["windows"] == 38
    for key in [f"windows_shifted:{t}_{m}_r{rank}" for t in ("R", "D", "d") for m in MEASURES]:
        assert np.isnan(windows[key]["p"]) and windows[key]["reject"] is False, key


def test_e3_refuted_when_the_objective_is_higher_without_the_seed_criterion():
    # 4: "nicht austrainiert" needs a higher objective AND the seed criterion for it.  A4r8 is higher than
    # A1 on average but lower in two of three seeds: it is trained out, and the refutation stands.
    arms = bundle_of("e3_refuted_objective_higher_no_criterion")["arms"]
    assert arms["A4r8"]["objective"].mean() > arms["A1"]["objective"].mean()
    assert not seed_criterion(arms["A4r8"]["objective"], arms["A1"]["objective"])
    assert state("e3_refuted_objective_higher_no_criterion", "recovery") == FAIL


def test_e3_refuted_when_a_required_arm_is_exactly_at_its_cap_limit():
    # 6, Deckel hält: "höchstens 1 % des Credits je Seite ... höchstens 1 % der Neuronen über dem
    # 1,15-Fachen des Deckels".  Exactly 1 % passes, so A4r8 ran.
    assert state("e3_refuted_cap_at_limit", "recovery") == FAIL


def test_e3_not_refuted_when_a_required_arm_has_results_for_two_of_three_seeds():
    # 4: "Ein Arm ist gelaufen, wenn für jeden Seed alle Ergebnisdateien vorliegen."
    res = result("e3_refuted_A4r8_two_seeds")
    assert res["conditions"]["recovery"] in OPEN
    assert res["verdict"] == UNDECIDED


def test_plant_largest_rank_recovers_in_one_seed():
    """R(A4r8) = 0.1, 0.1, 0.6: established below one half on all documents, above it in seed 2; the
    largest lead in a seed is 45 % of the gap (rank 8, seed 2: 0.6 against 0.15 of K8)."""
    name = "e3_largest_rank_one_seed"
    for m in MEASURES:
        theta, z = recovery_z(name, "A4r8", m)
        assert theta < 0.3 and z < -30
        assert seed_recovery(name, "A4r8", m)[2] == pytest.approx(0.6)
        assert max(seed_lead(name, r, m).max() for r in RANKS) == pytest.approx(0.45)
        for rank in RANKS:
            assert recovery_z(name, PATH[rank], m)[1] < -30


def test_e3_not_refuted_when_the_largest_rank_recovers_the_majority_in_one_seed():
    # 5, E3, widerlegt: "In jedem Seed gilt R_m < 0,5 für den Arm mit dem größten gelaufenen Rang".
    res = result("e3_largest_rank_one_seed")
    assert res["conditions"]["recovery"] in OPEN
    # 3: "Quotienten werden aus den Mitteln von Zähler und Nenner über Seeds und Dokumente gebildet."
    for m in MEASURES:
        assert res["tests"]["main"][f"main:R_{m}_r8"]["value"] == pytest.approx(
            recovery_z("e3_largest_rank_one_seed", "A4r8", m)[0], rel=1e-9)


def test_capacity_refuted_while_e3_is_open():
    # Same bundle.  E3 is not refuted, so Kapazität is evaluated, and its row "widerlegt" holds: R < 0.5 is
    # established for every rank ("Für jedes Maß in M* ist R_m < 0,5 belegt"), and "In keinem Seed erreicht
    # der Vorsprung eines Rangs die Hälfte der Lücke".  Kapazität has its own per-seed clause (4, "In jedem
    # Seed"), so R(A4r8) = 0.6 in seed 2 does not stand in the way.
    res = result("e3_largest_rank_one_seed")
    assert res["conditions"]["beats_capacity"] == FAIL
    assert refuted("e3_largest_rank_one_seed") == ["beats_capacity"]
    assert res["verdict"] == NEIN


def test_e3_not_refuted_when_the_largest_rank_recovers_the_majority_in_the_last_of_five_seeds():
    name = "e3_largest_rank_one_of_five_seeds"
    for m in MEASURES:
        assert recovery_z(name, "A4r8", m)[1] < -30 and seed_recovery(name, "A4r8", m)[4] == pytest.approx(0.6)
    assert state(name, "recovery") in OPEN


def test_e3_refuted_although_a_smaller_rank_recovers_the_majority_in_one_seed():
    # 4, "In jedem Seed": "Zwei Zeilen nennen dafür eine eigene Fassung (E3 und Kapazität, jeweils
    # „widerlegt“)".  E3's own version names the arm with the largest rank only.  R(A4r1) = 0.1, 0.1, 0.6,
    # established below one half on all documents; A4r8 recovers 20 % in every seed.
    name = "e3_smaller_rank_one_seed"
    for m in MEASURES:
        assert recovery_z(name, "A4r1", m)[1] < -30 and seed_recovery(name, "A4r1", m)[2] == pytest.approx(0.6)
    res = result(name)
    assert res["conditions"]["recovery"] == FAIL
    assert refuted(name) == ["recovery"]
    assert res["verdict"] == NEIN


def test_plant_one_path_arm_open():
    name = "e3_one_arm_open"
    for m in MEASURES:
        theta, z = recovery_z(name, "A4r2", m)
        assert theta == pytest.approx(0.4) and -1.5 < z < 0
        assert lead_z(name, 2, m, 0.10)[1] > 0


def test_e3_not_refuted_when_one_path_arm_is_not_established_below_half():
    # 5, E3, widerlegt: "Für jeden gelaufenen Pfad-Arm ... ist R_m(a) < 0,5 belegt."  A4r2 recovers 40 %
    # with noisy documents: R < 0.5 is not established for it.
    res = result("e3_one_arm_open")
    assert res["conditions"]["recovery"] in OPEN
    assert res["conditions"]["beats_capacity"] in OPEN
    assert res["verdict"] == UNDECIDED


def test_e3_and_capacity_are_not_evaluated_when_e2_is_refuted():
    # 5, E3: "Voraussetzung: E2 erfüllt."  Kapazität: "Voraussetzung: E2 erfüllt und E3 nicht widerlegt."
    # The gap is 3 % (E2 refuted); of it the path arms recover 80 % and the controls 20 %.
    res = result("e2_refuted")
    assert res["conditions"]["gap"] == FAIL
    assert res["conditions"]["recovery"] in OPEN
    assert res["conditions"]["beats_capacity"] in OPEN
    assert res["main"]["r_star"] is None
    assert refuted("e2_refuted") == ["gap"]
    assert res["verdict"] == NEIN


def test_e3_and_capacity_are_not_evaluated_when_e2_is_open():
    # The gap is 45 %, 45 %, -5 % in both measures: established, but without seed criterion, so M* is empty
    # and E2 is not met.  "für jedes Maß in M*" must not become true because M* is empty.
    name = "e2_open"
    for m in MEASURES:
        assert not seed_criterion(seed_means(name, "A1", m), seed_means(name, "A2", m))
    res = result(name)
    assert res["main"]["gap"]["M_star"] == []
    assert res["conditions"]["gap"] in OPEN
    assert res["conditions"]["recovery"] in OPEN
    assert res["conditions"]["beats_capacity"] in OPEN
    assert res["main"]["r_star"] is None
    assert res["verdict"] == UNDECIDED


# =========================================================================== Kapazität and r*
def test_plant_r_star_4():
    name = "r_star_4"
    for m in MEASURES:
        expected = {0: (0.8, -0.1), 1: (0.3, 0.3), 2: (0.8, -0.1), 4: (0.8, 0.6), 8: (0.8, 0.6)}
        for rank, (rec, lead) in expected.items():
            np.testing.assert_allclose(seed_recovery(name, PATH[rank], m), rec, rtol=1e-9)
            np.testing.assert_allclose(seed_lead(name, rank, m), lead, rtol=1e-9, atol=1e-12)
            assert abs(recovery_z(name, PATH[rank], m)[1]) > 30 and abs(lead_z(name, rank, m, 0.0)[1]) > 30


def test_r_star_is_the_smallest_rank_that_recovers_the_majority_and_beats_its_control():
    # 5, Kapazität: "Ein Rang trägt, wenn sein Pfad-Arm den Großteil zurückholt und seine Kontrolle
    # schlägt. r* ist der kleinste tragende Rang."  Rank 0 recovers but K0 is better than A3; rank 1 beats
    # K1 but recovers 30 %; rank 2 is like rank 0; ranks 4 and 8 carry.
    name = "r_star_4"
    assert {r: flags(name, r) for r in RANKS} == {0: (True, False), 1: (False, True), 2: (True, False),
                                                  4: (True, True), 8: (True, True)}
    res = result(name)
    # 3: R_m(a) = (KL_m(A1) - KL_m(a)) / L_m; d_m(r) = D_m(r) / L_m with D_m(r) = KL_m(K) - KL_m(Pfad-Arm)
    for m in MEASURES:
        for rank, (rec, lead) in {0: (0.8, -0.1), 1: (0.3, 0.3), 2: (0.8, -0.1), 4: (0.8, 0.6), 8: (0.8, 0.6)}.items():
            assert res["tests"]["main"][f"main:R_{m}_r{rank}"]["value"] == pytest.approx(rec, abs=1e-3)
            assert res["tests"]["main"][f"main:d_{m}_r{rank}"]["value"] == pytest.approx(lead, abs=1e-3)
    assert res["main"]["r_star"] == 4
    assert res["conditions"]["recovery"] == PASS
    assert res["conditions"]["beats_capacity"] == PASS      # erfüllt: "Mindestens ein Rang trägt."


def test_subspace_compares_the_path_of_the_arm_with_rank_r_star():
    # 5, Unterraum: "einmal der dichte Pfad im Arm mit Rang r*".  Only the path of rank 4 is the same
    # function across seeds (F = 0.92); the paths of the other ranks are not (F = 0.05).
    res = result("r_star_4")
    assert res["subspace"]["r_star"] == 4
    assert res["conditions"]["same_subspace"] == PASS
    assert res["verdict"] == JA


def test_plant_capacity_refuted():
    name = "cap_refuted"
    for m in MEASURES:
        for rank in (0, 1):
            assert recovery_z(name, PATH[rank], m)[1] < -30
        for rank in (2, 4, 8):
            assert recovery_z(name, PATH[rank], m)[1] > 30 and midpoint_criterion(name, PATH[rank], m)
            assert lead_z(name, rank, m, 0.10)[1] < -30
        assert max(seed_lead(name, rank, m).max() for rank in RANKS) < 0.1


def test_capacity_refuted():
    # 5, Kapazität, widerlegt: "Für jeden gelaufenen Rang ist belegt, dass er nicht tragen kann: Für jedes
    # Maß in M* ist R_m < 0,5 belegt, oder für jedes Maß in M* ist d_m(r) < 0,10 belegt. In keinem Seed
    # erreicht der Vorsprung eines Rangs die Hälfte der Lücke".  Ranks 0 and 1 by the recovery (20 %),
    # ranks 2, 4, 8 by the lead (5 % of the gap); A3, A4r1, A4r8, K0, K1, K8 ran and are trained out.
    res = result("cap_refuted")
    assert res["conditions"]["recovery"] == PASS             # ranks 2, 4, 8 recover the majority
    assert res["conditions"]["beats_capacity"] == FAIL
    assert res["main"]["r_star"] is None
    assert refuted("cap_refuted") == ["beats_capacity"]
    assert res["verdict"] == NEIN


@pytest.mark.parametrize("name, rank", [("cap_half_gap_in_one_seed_rank_4", 4),
                                        ("cap_half_gap_in_one_seed_rank_1", 1)])
def test_capacity_not_refuted_when_a_lead_reaches_half_of_the_gap_in_one_seed(name, rank):
    # 5, Kapazität, widerlegt: "In keinem Seed erreicht der Vorsprung eines Rangs die Hälfte der Lücke:
    # D_m(r, σ) < 0,5 · L_m(σ)."  Every rank is still established as unable to carry (rank 4 by its lead,
    # established below 10 % on all documents; rank 1 by its recovery).
    for m in MEASURES:
        lead = seed_lead(name, rank, m)
        assert lead[2] > 0.55 and np.all(lead[:2] < 0)
        assert (recovery_z(name, PATH[rank], m) if rank == 1 else lead_z(name, rank, m, 0.10))[1] < -30
    res = result(name)
    assert res["conditions"]["recovery"] == PASS
    assert res["conditions"]["beats_capacity"] in OPEN
    assert res["main"]["r_star"] is None
    assert res["verdict"] == UNDECIDED


def test_capacity_refuted_although_one_seed_leads_by_more_than_ten_percent():
    # 4, "In jedem Seed": the row "widerlegt" of Kapazität has its own version ("die Hälfte der Lücke"),
    # "weil die allgemeine dort ein Nein fast ausschlösse".  d(4) = -0.2, -0.2, +0.3 per seed: established
    # below 0.10 on all documents, and no seed reaches half of the gap.
    name = "cap_lead_above_sesoi_in_one_seed"
    for m in MEASURES:
        np.testing.assert_allclose(seed_lead(name, 4, m), [-0.2, -0.2, 0.3], atol=1e-9)
        assert lead_z(name, 4, m, 0.10)[1] < -30
    res = result(name)
    assert res["conditions"]["beats_capacity"] == FAIL
    assert res["verdict"] == NEIN


@pytest.mark.parametrize("name", ["cap_refuted_without_K1", "cap_refuted_without_A4r1",
                                  "cap_refuted_K8_not_trained_out", "cap_refuted_K0_fails_cap"])
def test_capacity_not_refuted_without_the_required_arms(name):
    # 4: "E3 kann nur widerlegt sein, wenn A3, A4r1 und A4r8 gelaufen und austrainiert sind, die Kapazität
    # nur, wenn das zusätzlich für K0, K1 und K8 gilt."  6: an arm that fails "Deckel hält" counts as not run.
    res = result(name)
    assert res["chain"] == {k: PASS for k in res["chain"]}
    assert res["conditions"]["recovery"] == PASS
    assert res["conditions"]["beats_capacity"] in OPEN
    assert res["verdict"] == UNDECIDED


def test_capacity_refuted_when_only_a_cuttable_control_is_not_trained_out():
    # 4: "ein nicht austrainierter Pfad-Arm oder Kontroll-Arm zählt für seinen Rang als nicht gelaufen";
    # the row speaks of "jeden gelaufenen Rang", and K2 is not among K0, K1, K8.
    assert state("cap_refuted_K2_not_trained_out", "beats_capacity") == FAIL


def test_capacity_not_refuted_when_one_rank_is_not_established_as_unable_to_carry():
    # 5, Kapazität, widerlegt: "Für jeden gelaufenen Rang ist belegt, dass er nicht tragen kann".  Rank 2
    # recovers 80 % and leads K2 by 30 % of the gap with noisy documents of K2: neither R < 0.5 nor d < 0.10 is
    # established for it.  Not met either: D > 0 is less than two standard errors from 0 (and only the four
    # tests of rank 2 are not far beyond what Holm needs), so rank 2 does not beat K2; ranks 0 and 1 recover
    # 20 %, ranks 4 and 8 lead by 5 %.
    name = "cap_one_rank_open"
    for m in MEASURES:
        assert recovery_z(name, "A4r2", m)[1] > 30
        assert 0 < lead_z(name, 2, m, 0.0)[1] < 2 and np.all(seed_lead(name, 2, m) < 0.5)
    res = result(name)
    assert res["conditions"]["recovery"] == PASS
    assert res["conditions"]["beats_capacity"] in OPEN
    assert res["verdict"] == UNDECIDED


def test_capacity_not_refuted_when_each_measure_fails_a_different_requirement():
    # 5, Kapazität, widerlegt: "Für jedes Maß in M* ist R_m < 0,5 belegt, oder für jedes Maß in M* ist
    # d_m(r) < 0,10 belegt."  Every rank: R < 0.5 established in KA only (KN: 0.8), d < 0.10 established in KN
    # only (KA: 0.4).  Neither statement holds for every measure; no lead reaches half of the gap.
    name = "cap_mixed_measures"
    for rank in RANKS:
        assert recovery_z(name, PATH[rank], "KA")[1] < -30 and recovery_z(name, PATH[rank], "KN")[1] > 30
        assert lead_z(name, rank, "KN", 0.10)[1] < -30 and lead_z(name, rank, "KA", 0.10)[1] > 30
        assert all(np.all(seed_lead(name, rank, m) < 0.5) for m in MEASURES)
    res = result(name)
    assert res["conditions"]["recovery"] in OPEN          # R_KN > 0.5: not refuted; R_KA < 0.5: not met
    assert res["conditions"]["beats_capacity"] in OPEN
    assert res["verdict"] == UNDECIDED


def test_plant_leads_with_document_noise():
    """Leads of 13 % and of 8.5 % of the gap in every seed, with the seed criterion: D > 0 is far beyond
    what a Holm family of 52 needs, d against 0.10 is less than two standard errors away."""
    for name, lead in (("lead_13_noisy", 0.13), ("lead_8_noisy", 0.085)):
        for m in MEASURES:
            for rank in RANKS:
                np.testing.assert_allclose(seed_lead(name, rank, m), lead, rtol=1e-9)
                assert control_criterion(name, rank, m)
                assert lead_z(name, rank, m, 0.0)[1] > 6
                assert abs(lead_z(name, rank, m, 0.10)[1]) < 2


def test_control_beaten_with_a_lead_of_at_least_ten_percent_as_a_point_estimate():
    # 5, Kapazität: "schlägt seine Kontrolle, wenn ...: D_m(r) > 0 ist belegt, das Seed-Kriterium ... ist
    # erfüllt, und d_m(r) ≥ 0,10."  Only D > 0 has to be established; d = 0.13 is not established above
    # 0.10 here.
    res = result("lead_13_noisy")
    assert all(flags("lead_13_noisy", r)[1] for r in RANKS)
    assert res["conditions"]["beats_capacity"] == PASS
    assert res["main"]["r_star"] == 0
    assert res["verdict"] == JA


def test_control_not_beaten_with_a_lead_below_ten_percent():
    # 5, Kapazität: "... und d_m(r) ≥ 0,10."  d = 0.085: D > 0 is established and the seed criterion is met,
    # the lead is too small.  Not refuted: d < 0.10 is not established.
    res = result("lead_8_noisy")
    assert not any(flags("lead_8_noisy", r)[1] for r in RANKS)
    assert res["conditions"]["recovery"] == PASS
    assert res["conditions"]["beats_capacity"] in OPEN
    assert res["main"]["r_star"] is None
    assert res["verdict"] == UNDECIDED


def test_plant_lead_below_ten_percent_established():
    for m in MEASURES:
        for rank in RANKS:
            np.testing.assert_allclose(seed_lead("lead_8_exact", rank, m), 0.085, rtol=1e-9)
            assert lead_z("lead_8_exact", rank, m, 0.10)[1] < -10


def test_capacity_refuted_by_an_established_lead_below_ten_percent():
    # 8: "Eine belegte Lücke unter 10 % ist ein Nein ... Ebenso ein belegter Vorsprung des Pfads unter 10 %
    # der Lücke."  5, Kapazität, widerlegt: "oder für jedes Maß in M* ist d_m(r) < 0,10 belegt".
    res = result("lead_8_exact")
    assert res["conditions"]["recovery"] == PASS
    assert res["conditions"]["beats_capacity"] == FAIL
    assert res["verdict"] == NEIN


def test_plant_lead_below_ten_percent_in_one_seed():
    name = "lead_below_sesoi_in_one_seed"
    for m in MEASURES:
        for rank in RANKS:
            np.testing.assert_allclose(seed_lead(name, rank, m), [0.16, 0.16, 0.09], rtol=1e-9)
            assert control_criterion(name, rank, m)
            theta, z = lead_z(name, rank, m, 0.10)
            assert theta > 0.13 and z > 30


def test_control_not_beaten_when_the_lead_is_below_ten_percent_in_one_seed():
    # 4, "In jedem Seed": "Jede Aussage, die eine Bedingung erfüllt oder widerlegt, muss zusätzlich in jedem
    # Seed als Punktschätzung gelten."  d = 0.16, 0.16, 0.09: 0.137 on all documents, D > 0 established,
    # seed criterion met, but d ≥ 0.10 fails in seed 2.
    res = result("lead_below_sesoi_in_one_seed")
    assert not any(flags("lead_below_sesoi_in_one_seed", r)[1] for r in RANKS)
    assert res["conditions"]["beats_capacity"] in OPEN
    assert res["verdict"] == UNDECIDED


def test_control_not_beaten_without_the_seed_criterion():
    # 5, Kapazität: "das Seed-Kriterium für KL_m(Kontrolle, σ) gegen KL_m(Pfad-Arm, σ) ist erfüllt".
    # d = 0.12, 0.9, 0.12: established above 0 and above 0.10 in every seed, but no paired t-test.
    name = "lead_without_seed_criterion"
    for m in MEASURES:
        for rank in RANKS:
            assert not control_criterion(name, rank, m) and lead_z(name, rank, m, 0.0)[1] > 30
    res = result(name)
    assert not any(flags(name, r)[1] for r in RANKS)
    assert res["conditions"]["beats_capacity"] in OPEN
    assert res["verdict"] == UNDECIDED


def test_control_not_beaten_without_an_established_lead():
    # 5, Kapazität: "D_m(r) > 0 ist belegt".  d = 0.3 in every seed with the seed criterion, but the
    # documents of the controls are so noisy that D > 0 is about one standard error from 0.
    name = "lead_not_established"
    for m in MEASURES:
        for rank in RANKS:
            assert control_criterion(name, rank, m) and 0 < lead_z(name, rank, m, 0.0)[1] < 2
    res = result(name)
    assert not any(flags(name, r)[1] for r in RANKS)
    assert res["conditions"]["beats_capacity"] in OPEN
    assert res["verdict"] == UNDECIDED


def test_a_rank_whose_control_is_not_trained_out_cannot_carry():
    # 4: "ein nicht austrainierter Pfad-Arm oder Kontroll-Arm zählt für seinen Rang als nicht gelaufen".
    # Rank 8 is the only rank whose arm recovers the majority; K8 is not trained out, so no rank carries,
    # and Kapazität cannot be refuted without K8 either.
    res = result("one_arm_K8_not_trained_out")
    assert res["conditions"]["recovery"] == PASS
    assert res["conditions"]["beats_capacity"] in OPEN
    assert res["main"]["r_star"] is None
    assert res["verdict"] == UNDECIDED


# =========================================================================== cuts (section 12)
def test_cut_keeps_the_main_family_at_52_planned_tests():
    # 4, "Belegt": "Die Hauptfamilie sind die 52 Tests aus Abschnitt 5; sie schrumpft nicht, wenn Arme
    # gekürzt werden."  The first Holm step multiplies the smallest p-value by 52.
    res = result("yes_cut")
    assert res["family_sizes"]["main"] == 52
    rows = [row for row in res["tests"]["main"].values() if np.isfinite(row["p"])]
    smallest = min(rows, key=lambda row: row["p"])
    assert smallest["p"] == pytest.approx(P_MIN)
    assert smallest["p_adj"] == pytest.approx(52 * P_MIN)
    # no test of the cut ranks establishes anything
    for key, row in res["tests"]["main"].items():
        if key.endswith(("_r2", "_r4")):
            assert not row["reject"]


def test_cut_clear_yes_stays_yes():
    # 12: "gekürzt wird ... 2. die Ränge 2 und 4 (A4r2, A4r4, K2, K4). ... Nach einer Kürzung meinen „jeder
    # gelaufene Pfad-Arm“ und „jeder gelaufene Rang“ die übrigen."
    res = result("yes_cut")
    assert res["chain"] == {k: PASS for k in res["chain"]}
    assert res["conditions"] == {k: PASS for k in res["conditions"]}
    assert res["main"]["r_star"] == 0
    assert res["verdict"] == JA


def test_cut_e3_refuted_by_the_remaining_arms():
    res = result("e3_refuted_cut")
    assert res["conditions"]["recovery"] == FAIL
    assert res["verdict"] == NEIN


def test_cut_capacity_refuted_by_the_remaining_ranks():
    res = result("cap_refuted_cut")
    assert res["conditions"]["recovery"] == PASS          # A4r8 recovers the majority
    assert res["conditions"]["beats_capacity"] == FAIL
    assert res["verdict"] == NEIN


def test_cut_r_star_among_the_remaining_ranks():
    # K0 and K1 are better than A3 and A4r1; of the remaining ranks 0, 1, 8 only rank 8 carries.
    res = result("r_star_8_cut")
    assert {r: flags("r_star_8_cut", r) for r in (0, 1, 8)} == {0: (True, False), 1: (True, False), 8: (True, True)}
    assert res["main"]["r_star"] == 8
    assert res["conditions"]["beats_capacity"] == PASS
    assert res["verdict"] == JA


# =========================================================================== Unterraum
def test_plant_subspace_intervals():
    """F planted at 0.95 (block), 0.92 (path), 0.05 (other function), with intervals of about +-0.003;
    the heavy document gives intervals that reach across the thresholds."""
    b = bundle_of("yes")["subspace"]
    for pair, s in b["block"].items():
        lo, hi = f_interval(s)
        assert 0.94 < lo < hi < 0.96
    lo, hi = f_interval(bundle_of("sub_block_other")["subspace"]["block"]["0-1"])
    assert 0.04 < lo < hi < 0.06
    s = bundle_of("sub_block_same_wide_interval")["subspace"]["block"]["0-1"]
    assert f_of(s) == pytest.approx(0.75) and f_interval(s)[0] < 0.67
    s = bundle_of("sub_block_other_wide_interval")["subspace"]["block"]["0-1"]
    assert f_of(s) == pytest.approx(0.25) and f_interval(s)[1] > 0.33


def test_subspace_met():
    # 5, Unterraum, erfüllt: "Für jedes Seed-Paar liegt die untere Intervallgrenze von F bei mindestens 0,7,
    # für den Block und für den Pfad, und F des Blocks liegt über allen Werten der Nachbarn".
    res = result("yes")
    assert res["conditions"]["same_subspace"] == PASS
    assert all(v["lo"] >= 0.7 for part in ("block", "path") for v in res["subspace"][part].values())


def test_subspace_refuted_through_the_block():
    # 5, Unterraum, widerlegt: "Für jedes Seed-Paar liegt die obere Intervallgrenze von F bei höchstens 0,3,
    # für den Block oder für den Pfad."
    res = result("sub_block_other")
    assert res["conditions"]["same_subspace"] == FAIL
    assert refuted("sub_block_other") == ["same_subspace"]
    assert res["verdict"] == NEIN


def test_subspace_refuted_through_the_path():
    res = result("sub_path_other")
    assert res["main"]["r_star"] == 0
    assert res["conditions"]["same_subspace"] == FAIL
    assert refuted("sub_path_other") == ["same_subspace"]
    assert res["verdict"] == NEIN


def test_subspace_with_r_star_0_uses_the_static_vector_of_A3_refuted():
    # 5, Unterraum: "der dichte Pfad im Arm mit Rang r* (...; bei r* = 0 ist das der statische Vektor von
    # A3)".  r* = 0; only the path of rank 0 has F = 0.05.  F_voll of the other ranks (0.4) does not matter.
    res = result("sub_path_other_rank_0_only")
    assert res["main"]["r_star"] == 0 and res["subspace"]["r_star"] == 0
    assert res["conditions"]["same_subspace"] == FAIL
    assert res["verdict"] == NEIN


def test_subspace_with_r_star_0_uses_the_static_vector_of_A3_met():
    # r* = 0 and only the path of rank 0 is the same function across seeds.
    res = result("sub_path_same_rank_0_only")
    assert res["main"]["r_star"] == 0
    assert res["conditions"]["same_subspace"] == PASS
    assert res["verdict"] == JA


@pytest.mark.parametrize("name", ["sub_block_other_full_low_in_one_pair", "sub_path_other_full_low_in_one_pair"])
def test_subspace_not_refuted_when_f_voll_of_a_pair_is_below_07_for_that_part(name):
    # 5, Unterraum: "Liegt F_voll in einem Seed-Paar unter 0,7 (A2 für den Block, Arm mit Rang r* für den
    # Pfad), kann die Bedingung für diesen Teil nicht widerlegt sein."  F of the part is 0.05 in every pair,
    # F_voll of that part is 0.4 in the pair 0-2.
    res = result(name)
    assert res["conditions"]["same_subspace"] in OPEN
    assert res["verdict"] == UNDECIDED


def test_subspace_refuted_through_the_path_although_f_voll_of_the_block_is_low():
    # "... für diesen Teil": a low F_voll of A2 protects the block, not the path.
    res = result("sub_block_full_low_path_other")
    assert res["conditions"]["same_subspace"] == FAIL
    assert res["verdict"] == NEIN


@pytest.mark.parametrize("name", ["sub_neighbor_above_block", "sub_neighbor_equals_block"])
def test_subspace_not_met_when_a_neighbor_value_is_at_or_above_the_block(name):
    # 5, Unterraum, erfüllt: "F des Blocks liegt über allen Werten der Nachbarn (Abschnitt 6)".  6, Nachbarn:
    # "F wird für die ersten 10 Ziehungen gerechnet".  One of the thirty neighbour values is 0.99, or exactly
    # the F of the block of its pair.
    res = result(name)
    assert res["conditions"]["same_subspace"] in OPEN
    assert res["verdict"] == UNDECIDED


@pytest.mark.parametrize("name, above, verdict", [
    ("sub_neighbor_above_block_over_its_heads", False, UNDECIDED),
    ("sub_neighbor_below_block_over_its_heads", True, JA),
])
def test_the_block_is_compared_with_a_neighbour_draw_over_the_heads_it_covers(name, above, verdict):
    # 5, Unterraum, erfüllt: "F des Blocks liegt in jedem Seed-Paar über allen Werten der Nachbarn desselben
    # Paars, jeweils über dieselben Heads gerechnet" (wave 2b).  Draw 3 of the pair 0-1 covers half of the
    # query heads.  Planted: F of the block over all heads 0.95; over the covered heads the block has 0.5 and
    # the neighbours 0.6 (the block over all heads is above them, over the same heads it is not), or the block
    # 0.99 and the neighbours 0.97 (the block over all heads is not above them, over the same heads it is).
    b = bundle_of(name)
    entry = b["subspace"]["neighbors"]["0-1"][3]
    f_all, f_nb, f_same = (f_of(x) for x in (b["subspace"]["block"]["0-1"], entry["nb"], entry["block"]))
    assert f_all == pytest.approx(0.95, abs=0.01)
    assert (f_all > f_nb) is not above and (f_same > f_nb) is above
    res = result(name)
    got = res["subspace"]["neighbors"]["0-1"]["draws"][3]
    assert got["nb"] == pytest.approx(f_nb, rel=1e-12) and got["block"] == pytest.approx(f_same, rel=1e-12)
    assert res["subspace"]["block_above_neighbors"] is above
    assert (res["conditions"]["same_subspace"] == PASS) if above else (res["conditions"]["same_subspace"] in OPEN)
    assert res["verdict"] == verdict


def test_a_neighbour_value_in_the_layer_form_is_unknown():
    # wave 2b: a neighbour value of F is {"nb": sums, "block": sums} over the heads covered in the draw.  A
    # value in the layer form of before (the neighbours' sums alone, compared with the block over all
    # heads) is not accepted: that draw is unknown, so "über allen Werten der Nachbarn" is not shown and a
    # "Ja" cannot rest on it.  The same sums in the new form are the "Ja" of the scenario.
    b = copy.deepcopy(bundle_of("yes"))
    b["subspace"]["neighbors"]["0-1"][3] = b["subspace"]["neighbors"]["0-1"][3]["nb"]
    assert set(b["subspace"]["neighbors"]["0-1"][3]) == {"xy", "xx", "yy"}
    res = endpoints.analyse(b, reps=REPS, reps_median=REPS_MEDIAN)
    assert res["subspace"]["neighbors"]["0-1"]["draws"][3] is None
    assert all(v is not None for i, v in enumerate(res["subspace"]["neighbors"]["0-1"]["draws"]) if i != 3)
    # the size ratio is a median over every draw of the pair (R.9): one unknown draw leaves it unknown
    assert res["subspace"]["neighbors"]["0-1"]["size_ratio"] == {"xx": None, "yy": None}
    assert ("subspace[neighbors][0-1][3]: not {'nb': sums, 'block': sums} over the heads covered in the draw "
            "(unknown)") in res["input_problems"]
    assert res["subspace"]["block_above_neighbors"] is False
    assert res["conditions"]["same_subspace"] in OPEN and res["verdict"] == UNDECIDED
    yes = result("yes")
    assert yes["subspace"]["block_above_neighbors"] is True and yes["verdict"] == JA


def _sized_draw(f: float, xx: float, yy: float, f_block: float, xx_block: float, yy_block: float) -> dict:
    """A neighbour value of F over the heads of its draw whose sums are constant over the N_SUB documents: the
    neighbours with F ``f`` and ⟨x,x⟩, ⟨y,y⟩ per document ``xx``, ``yy``, the block likewise."""
    def side(fv, a, b):
        return {"xy": np.full(N_SUB, fv * np.sqrt(a * b)), "xx": np.full(N_SUB, float(a)), "yy": np.full(N_SUB, float(b))}
    return {"nb": side(f, xx, yy), "block": side(f_block, xx_block, yy_block)}


def _sized_neighbors(scale: float = 1.0):
    """Mutation: the ten draws of the pair 0-1 are :func:`_sized_draw` with F 0.20 against F 0.95 of the block
    and Σ⟨x,x⟩(nb) / Σ⟨x,x⟩(block) = ``scale`` · 0.1 · (j + 1), Σ⟨y,y⟩(nb) / Σ⟨y,y⟩(block) = ``scale`` · 0.15 · (j + 1)
    for the draw j: the medians over the ten draws are ``scale`` · 0.55 and ``scale`` · 0.825.  F does not depend
    on ``scale`` (⟨x,y⟩ grows with the square root of ⟨x,x⟩ · ⟨y,y⟩)."""
    def apply(bundle: dict) -> None:
        bundle["subspace"]["neighbors"]["0-1"] = [
            _sized_draw(0.20, scale * 0.1 * (j + 1) * 3.0, scale * 0.15 * (j + 1) * 2.0, 0.95, 3.0, 2.0)
            for j in range(10)]
    return apply


def test_the_size_of_the_neighbours_next_to_the_block_is_the_median_ratio_of_their_sums_and_only_described():
    # wave 3b R.9 (section 6, "Nachbarn"): next to F, how large the neighbours' contribution is against the
    # block's over the same heads: per draw Σ⟨x,x⟩(nb) / Σ⟨x,x⟩(block) and Σ⟨y,y⟩(nb) / Σ⟨y,y⟩(block), the median
    # over the pair's draws.  Planted for the pair 0-1: the ratios 0.1 .. 1.0 (median 0.55) and 0.15 .. 1.5
    # (median 0.825).  The other pairs keep the factory's draws, whose ratio is recomputed from the bundle.
    b = make_bundle(mutate=_sized_neighbors())
    res = endpoints.analyse(copy.deepcopy(b), reps=REPS, reps_median=REPS_MEDIAN)
    got = res["subspace"]["neighbors"]["0-1"]["size_ratio"]
    assert got["xx"] == pytest.approx(0.55, rel=1e-12) and got["yy"] == pytest.approx(0.825, rel=1e-12), got
    for pair in ("0-2", "1-2"):
        draws = b["subspace"]["neighbors"][pair]
        want = {k: float(np.median([np.sum(d["nb"][k]) / np.sum(d["block"][k]) for d in draws])) for k in ("xx", "yy")}
        assert res["subspace"]["neighbors"][pair]["size_ratio"] == pytest.approx(want, rel=1e-12), pair
    # descriptive only: neighbours 100 times as large (F unchanged) change the ratio and nothing else
    big = endpoints.analyse(make_bundle(mutate=_sized_neighbors(100.0)), reps=REPS, reps_median=REPS_MEDIAN)
    assert big["subspace"]["neighbors"]["0-1"]["size_ratio"] == pytest.approx({"xx": 55.0, "yy": 82.5}, rel=1e-12)
    for d_big, d in zip(big["subspace"]["neighbors"]["0-1"]["draws"], res["subspace"]["neighbors"]["0-1"]["draws"]):
        assert d_big == pytest.approx(d, rel=1e-12) and d["nb"] == pytest.approx(0.20, rel=1e-12), (d_big, d)
    for key in ("conditions", "verdict", "reasons", "notes", "caveats_not_checked", "contradictions"):
        assert big[key] == res[key], key
    assert res["subspace"]["block_above_neighbors"] is True and res["verdict"] == JA, res["verdict"]


@pytest.mark.parametrize("draws, want", [
    (None, {"xx": None, "yy": None}),
    ([], {"xx": None, "yy": None}),
    ([_sized_draw(0.2, 1.0, 1.0, 0.9, 2.0, 4.0), None], {"xx": None, "yy": None}),
    ([_sized_draw(0.2, 1.0, 1.0, 0.9, 2.0, 4.0), _sized_draw(0.2, 3.0, 2.0, 0.9, 2.0, 4.0)], {"xx": 1.0, "yy": 0.375}),
    ([_sized_draw(0.2, 1.0, 1.0, 0.9, 0.0, 4.0)], {"xx": None, "yy": 0.25}),
], ids=["no_draws", "empty", "one_draw_unknown", "two_draws", "block_without_xx"])
def test_the_size_ratio_is_unknown_unless_every_draw_is_known_with_a_positive_block_sum(draws, want):
    # the median of two ratios is their mean: xx (0.5 + 1.5) / 2 = 1.0, yy (0.25 + 0.5) / 2 = 0.375; a draw
    # without a value, or a block whose sum is not positive, leaves that ratio unknown (no partial median)
    assert endpoints._size_ratio(draws) == pytest.approx(want), draws


def test_the_neighbour_values_of_f_with_a_seed_whose_links_differ_have_no_value():
    # wave 2c: the neighbour sets of a seed are drawn to match the credit of its strong links.  Seed 1's evaluation
    # has other strong links than baselines.json (neighbors["links_differ"]), so its neighbour control is not used:
    # every neighbour comparison that involves seed 1 (pairs 0-1 and 1-2) has no value, whatever the bundle holds
    # (6, Unterraum: "hat die Ziehung keinen Wert"), so "über allen Werten der Nachbarn" is not shown and the
    # neighbours cannot carry a "Ja"; they never refute.  The pair 0-2 and F of the blocks (not link-based) are
    # those of the same bundle without the difference.  One problem names the seed, none each draw.
    b = copy.deepcopy(bundle_of("yes"))
    b["neighbors"]["links_differ"] = np.array([False, True, False])
    res = endpoints.analyse(b, reps=REPS, reps_median=REPS_MEDIAN)
    yes = result("yes")
    for pair in ("0-1", "1-2"):
        assert res["subspace"]["neighbors"][pair] == {"draws": [None] * 10, "size_ratio": {"xx": None, "yy": None}}
        assert all(v is not None for v in yes["subspace"]["neighbors"][pair]["draws"])
    assert res["subspace"]["neighbors"]["0-2"] == yes["subspace"]["neighbors"]["0-2"]
    assert res["subspace"]["block"] == yes["subspace"]["block"]
    assert {p: v["value"] for p, v in res["subspace"]["block_full"].items()} == \
        {p: v["value"] for p, v in yes["subspace"]["block_full"].items()}           # F_voll: a value without interval
    assert res["subspace"]["block_above_neighbors"] is False and yes["subspace"]["block_above_neighbors"] is True
    assert res["subspace"]["block_same"] is True and res["subspace"]["block_other"] is False
    assert res["conditions"]["same_subspace"] in OPEN and yes["conditions"]["same_subspace"] == PASS
    assert [p for p in res["input_problems"] if p.startswith("subspace")] == []
    assert ("neighbors: the strong links of the evaluation of the seeds [1] are not those of baselines.json "
            "(links_differ); their neighbour control is not used: every neighbour quantity of these seeds and every "
            "neighbour value of F with them is unknown") in res["input_problems"]
    assert res["verdict"] == UNDECIDED and yes["verdict"] == JA


def test_the_seed_whose_links_differ_is_found_by_its_name_not_by_its_position():
    # Review of wave 2c (RA-T1): links_differ holds one yes/no per position in the budget arm's seeds, a pair of F
    # names two seeds.  With the seeds 3, 5 and 7 no position is a seed.  Seed 5 (position 1) is evaluated on other
    # strong links than baselines.json: the pairs with seed 5 (3-5, 5-7) lose every neighbour value, the pair 3-7
    # keeps those of the same bundle without the difference, so "über allen Werten der Nachbarn" is not shown and
    # the condition stays open.  E4 is not testable for that reason; the result names the seeds of its per-seed
    # lists (3, 5, 7), and only seed 5 counts no draw.  The problem names seed 5.
    def flag_seed_5(bundle):
        bundle["neighbors"]["links_differ"] = np.array([False, True, False])

    base = endpoints.analyse(make_bundle(seeds=(3, 5, 7)), reps=REPS, reps_median=REPS_MEDIAN)
    res = endpoints.analyse(make_bundle(seeds=(3, 5, 7), mutate=flag_seed_5), reps=REPS, reps_median=REPS_MEDIAN)
    assert sorted(res["subspace"]["neighbors"]) == sorted(base["subspace"]["neighbors"]) == ["3-5", "3-7", "5-7"]
    for pair in ("3-5", "5-7"):
        assert res["subspace"]["neighbors"][pair] == {"draws": [None] * 10, "size_ratio": {"xx": None, "yy": None}}
        assert all(v is not None for v in base["subspace"]["neighbors"][pair]["draws"])
    assert all(v is not None for v in res["subspace"]["neighbors"]["3-7"]["draws"])
    assert res["subspace"]["neighbors"]["3-7"] == base["subspace"]["neighbors"]["3-7"]
    assert res["subspace"]["block"] == base["subspace"]["block"]
    assert res["subspace"]["block_above_neighbors"] is False and base["subspace"]["block_above_neighbors"] is True
    assert res["conditions"]["same_subspace"] in OPEN and base["conditions"]["same_subspace"] == PASS
    nb, nb_base = (r["main"]["few_components"]["neighbors"] for r in (res, base))
    assert nb["seeds"] == nb_base["seeds"] == [3, 5, 7]
    assert nb["links_differ"] == [False, True, False] and nb_base["links_differ"] == [False, False, False]
    assert nb["testable"] is False and nb["specific"] is None
    assert nb["reason"] == ("the neighbour control of a seed with a dense block is not used: the strong links of its "
                            "evaluation are not those of baselines.json")
    assert [(p["seed"], p["seed_index"], p["counting"]) for p in nb["per_seed"]] == [(3, 0, 40), (5, 1, 0), (7, 2, 40)]
    assert [(p["seed"], p["counting"]) for p in nb_base["per_seed"]] == [(3, 40), (5, 40), (7, 40)]
    assert nb_base["testable"] is True and nb_base["specific"] is True
    for i in (0, 2):
        assert nb["per_seed"][i] == nb_base["per_seed"][i]
    assert res["conditions"]["few_components"] in OPEN and base["conditions"]["few_components"] == PASS
    assert [p for p in res["input_problems"] if p.startswith("neighbors")] == [
        "neighbors: the strong links of the evaluation of the seeds [5] are not those of baselines.json "
        "(links_differ); their neighbour control is not used: every neighbour quantity of these seeds and every "
        "neighbour value of F with them is unknown"]
    assert [p for p in base["input_problems"] if p.startswith("neighbors")] == []
    assert res["verdict"] == UNDECIDED and base["verdict"] == JA


def test_subspace_not_met_on_the_point_estimate_alone():
    # erfüllt: "die untere Intervallgrenze von F bei mindestens 0,7".  F of the block in the pair 0-1 is 0.75;
    # one document carries half of it, the lower bound is near 0.6.
    res = result("sub_block_same_wide_interval")
    f = res["subspace"]["block"]["0-1"]
    assert f["value"] == pytest.approx(0.75) and f["lo"] < 0.7
    assert res["conditions"]["same_subspace"] in OPEN


def test_subspace_not_refuted_on_the_point_estimate_alone():
    # widerlegt: "die obere Intervallgrenze von F bei höchstens 0,3".  F of the block is 0.05 in two pairs
    # and 0.25 in the pair 0-1, where the upper bound is near 0.4.
    res = result("sub_block_other_wide_interval")
    f = res["subspace"]["block"]["0-1"]
    assert f["value"] == pytest.approx(0.25) and f["hi"] > 0.3
    assert res["conditions"]["same_subspace"] in OPEN


def test_subspace_needs_every_seed_pair():
    # "Für jedes Seed-Paar": F of the block is 0.05 in two pairs and 0.95 in the third (not refuted, not
    # met); F of the path of rank r* is 0.5 in one pair and 0.92 in the others (not met, not refuted).
    assert state("sub_block_other_in_two_pairs", "same_subspace") in OPEN
    assert state("sub_path_middling_in_one_pair", "same_subspace") in OPEN


def test_subspace_refuted_per_part_not_per_pair():
    # widerlegt: "Für jedes Seed-Paar liegt die obere Intervallgrenze von F bei höchstens 0,3, für den Block
    # oder für den Pfad", read per part, as in "kann die Bedingung für diesen Teil nicht widerlegt sein" and in
    # 8: "„Ein anderer Unterraum“ verlangt F höchstens 0,3 in jedem Seed-Paar".  The block is other in the
    # pairs 0-1 and 1-2, the path in 0-2 and 1-2: every pair has one low part, but neither part is low in
    # every pair.
    res = result("sub_block_and_path_low_in_different_pairs")
    assert res["main"]["r_star"] == 0
    assert res["conditions"]["same_subspace"] in OPEN
    assert res["verdict"] == UNDECIDED


def test_subspace_not_met_when_r_star_does_not_exist():
    # 5, Unterraum: "Voraussetzung für den Pfad: r* existiert."  Block, neighbours and the paths of all ranks
    # agree across seeds as in the clear "Ja", but no rank carries (Kapazität refuted, or E3 refuted).
    for name in ("cap_refuted", "e3_refuted"):
        res = result(name)
        assert res["main"]["r_star"] is None
        assert res["conditions"]["same_subspace"] in OPEN


def test_subspace_refuted_through_the_block_when_r_star_does_not_exist():
    # widerlegt: "... für den Block oder für den Pfad."  The block has its own precondition ("ein dichter
    # Block in mindestens zwei Seeds"), which is met; r* is the precondition of the path only.
    res = result("sub_no_r_star_block_other")
    assert res["main"]["r_star"] is None
    assert res["conditions"]["recovery"] in OPEN and res["conditions"]["beats_capacity"] in OPEN
    assert res["conditions"]["same_subspace"] == FAIL
    assert refuted("sub_no_r_star_block_other") == ["same_subspace"]
    assert res["verdict"] == NEIN


def test_subspace_with_a_block_in_two_of_three_seeds_met():
    # 5, Unterraum: "Voraussetzung für den Block: ein dichter Block in mindestens zwei Seeds; für den Block
    # zählen in beiden Zeilen die Seed-Paare, in denen beide Seeds einen dichten Block haben."  Seeds 0 and 1
    # have a block and agree (F = 0.95, above all neighbour values of their pair); the path agrees in all
    # three pairs.  So "für jedes Seed-Paar" are the pairs of seeds with a block, for "erfüllt" as for
    # "widerlegt" (see the next test).
    res = result("sub_block_in_two_seeds_same")
    assert list(res["subspace"]["block"]) == ["0-1"] and res["subspace"]["block"]["0-1"]["lo"] >= 0.7
    assert res["conditions"]["same_subspace"] == PASS
    # 5, E1 and E4: "A2 hat in jedem Seed ein dichtes Neuron" / "einen dichten Block" fail: no "Ja"
    assert res["conditions"]["dauerfeuer"] != PASS and res["conditions"]["few_components"] != PASS
    assert res["verdict"] == UNDECIDED


def test_subspace_with_a_block_in_two_of_three_seeds_refuted():
    res = result("sub_block_in_two_seeds_other")
    assert res["conditions"]["same_subspace"] == FAIL
    assert refuted("sub_block_in_two_seeds_other") == ["same_subspace"]
    assert res["verdict"] == NEIN


def test_subspace_not_met_with_a_block_in_one_seed():
    # The block's precondition fails; the path alone can neither meet the condition ("für den Block und für
    # den Pfad") nor refute it (F = 0.92).
    res = result("sub_block_in_one_seed")
    assert res["conditions"]["same_subspace"] in OPEN
    assert res["verdict"] == UNDECIDED


# =========================================================================== caveats that hang on r*
def test_caveat_block_and_path_differ_for_the_arm_with_rank_r_star():
    # 7, Vorbehalte: "F zwischen Block und Pfad im selben Seed liegt in einem Seed unter 0,5." ->
    # "Der Pfad holt die Lücke auf anderem Weg zurück als der Block."  5, Unterraum: "F zwischen Block (A2) und
    # Pfad (Arm mit Rang r*) im selben Seed".  r* = 0.  Caveats do not change the verdict.
    assert has_note("bvp_low_for_r_star", CAVEAT_OTHER_WAY)
    assert result("bvp_low_for_r_star")["verdict"] == JA
    assert not has_note("bvp_low_for_other_rank", CAVEAT_OTHER_WAY)
    assert not has_note("yes", CAVEAT_OTHER_WAY)


def test_caveat_path_arm_with_rank_r_star_more_faithful_than_A2():
    # 7, Vorbehalte: "R_m > 1 für den Arm mit Rang r*." -> "Der Pfad-Arm ist treuer als A2."
    assert result("r_star_arm_better_than_A2")["main"]["r_star"] == 0
    assert has_note("r_star_arm_better_than_A2", CAVEAT_BETTER_THAN_A2)
    assert result("r_star_arm_better_than_A2")["verdict"] == JA
    assert not has_note("other_arm_better_than_A2", CAVEAT_BETTER_THAN_A2)


# =========================================================================== E5 Lesbarkeit
def test_e5_not_less_readable_when_nothing_changes():
    # 5, E5: "nicht schlechter lesbar, wenn für beide belegt ist, dass der Anstieg unter 10 % liegt".
    res = result("yes")
    assert res["readability"] == {r: NOT_WORSE for r in RANKS}


def test_e5_less_readable_through_cancellation():
    # 5, E5: "schlechter lesbar, wenn für eine der beiden Größen ein Anstieg über 10 % belegt ist".
    # Cancellation of every link is 30 % higher in every path arm, n80 is unchanged.
    res = result("e5_all_worse")
    assert res["readability"] == {r: WORSE for r in RANKS}
    for r in RANKS:
        assert res["tests"]["main"][f"E5:cancellation_r{r}"]["value"] == pytest.approx(0.30, abs=0.01)
        assert res["tests"]["main"][f"E5:n80_r{r}"]["value"] == pytest.approx(0.0, abs=1e-9)


def test_e5_states_for_planted_link_medians():
    res = result("e5_mixed")
    assert res["readability"][8] == WORSE                 # n80 +30 %, cancellation unchanged
    assert res["readability"][1] == NOT_WORSE             # both 20 % lower
    assert res["readability"][0] == NOT_WORSE             # unchanged
    assert res["readability"][2] == NOT_WORSE
    # rank 4: the median of cancellation sits between links that are unchanged and links that are 20 % up,
    # and jumps with the resampled documents; neither "über 10 %" nor "unter 10 %" is established, n80 is
    # unchanged: the arm is neither of the two
    assert res["readability"][4] not in (WORSE, NOT_WORSE)
    assert res["readability"][4] == E5_OPEN
    assert res["tests"]["main"]["E5:cancellation_r4"]["p"] > 0.5


def test_e5_uses_the_links_defined_in_both_arms():
    # 5, E5: "Gerechnet wird auf den Links, für die die Größe in beiden Armen definiert ist; ein Link ohne
    # positive Masse hat kein n80."  A1: median 10 over all links, 100 over the links that have an n80 in
    # A4r2 too; A4r2: 100.  On the common links nothing changes.
    res = result("e5_common_links")
    assert res["tests"]["main"]["E5:n80_r2"]["value"] == pytest.approx(0.0, abs=1e-9)
    assert res["readability"][2] == NOT_WORSE


def test_e5_less_readable_through_one_quantity_when_the_other_cannot_be_computed():
    # 5, E5: "Ein Pfad-Arm ist schlechter lesbar, wenn für eine der beiden Größen ein Anstieg über 10 % belegt
    # ist, und nicht schlechter lesbar, wenn für beide belegt ist, dass der Anstieg unter 10 % liegt."  A3 has
    # no link with positive mass, so its change of n80 cannot be computed (it stays in the family).
    worse = result("e5_worse_n80_not_computable")
    assert np.isnan(worse["tests"]["main"]["E5:n80_r0"]["p"])
    assert worse["tests"]["main"]["E5:cancellation_r0"]["value"] == pytest.approx(0.30, abs=0.01)
    assert worse["readability"][0] == WORSE
    plain = result("e5_unchanged_n80_not_computable")
    assert np.isnan(plain["tests"]["main"]["E5:n80_r0"]["p"])
    assert plain["readability"][0] == E5_OPEN           # "für beide" cannot be established
    assert plain["readability"][8] == NOT_WORSE
    assert len(plain["tests"]["main"]) == 52


def lower_median(values: np.ndarray) -> float:
    return float(np.sort(values)[(values.size - 1) // 2])


def e5_medians(name: str, arm: str, quantity: str) -> tuple[np.ndarray, np.ndarray]:
    """5, E5: per seed the lower median over the links of the seed, of ``arm`` and of A1, on the links where
    the quantity is defined in both arms."""
    bundle = bundle_of(name)
    of_arm, of_a1 = [], []
    for s in bundle["seeds"]:
        x, y = bundle["links"][arm][s][quantity], bundle["links"]["A1"][s][quantity]
        both = np.isfinite(x) & np.isfinite(y)
        of_arm.append(lower_median(x[both]))
        of_a1.append(lower_median(y[both]))
    return np.array(of_arm), np.array(of_a1)


def test_e5_relative_change_of_the_means_over_seeds():
    # 5, E5: "relative Änderung von Cancellation und von n80 gegenüber A1 (unterer Median über die Links eines
    # Seeds, Mittel über die Seeds)"; 3: "Quotienten werden aus den Mitteln von Zähler und Nenner über Seeds
    # und Dokumente gebildet."  Medians per seed: A1 2, 2, 10; A4r8 2.4, 2.4, 13.2.  The change of the means
    # is 18 / 14 - 1 = +28.6 %; the mean of the per-seed changes would be +24 %.  Every seed rises by more
    # than 10 %, so "schlechter lesbar" holds under either aggregation.
    name = "e5_seed_medians_differ"
    of_arm, of_a1 = e5_medians(name, "A4r8", "cancellation")
    np.testing.assert_allclose(of_a1, [2, 2, 10], rtol=0.03)
    np.testing.assert_allclose(of_arm, [2.4, 2.4, 13.2], rtol=0.03)
    assert np.all(of_arm / of_a1 - 1 > 0.15)
    change = of_arm.mean() / of_a1.mean() - 1
    assert change - np.mean(of_arm / of_a1 - 1) > 0.03
    res = result(name)
    assert res["tests"]["main"]["E5:cancellation_r8"]["value"] == pytest.approx(change, rel=1e-9)
    assert res["readability"][8] == WORSE
    assert res["readability"][4] == NOT_WORSE


def test_e5_never_changes_a_verdict():
    # 5, E5: "E5 geht nicht in die Entscheidungsregel ein."
    worse, plain = result("e5_all_worse"), result("yes")
    assert worse["conditions"] == plain["conditions"] and worse["verdict"] == plain["verdict"] == JA
    assert result("e5_mixed")["conditions"] == plain["conditions"] and result("e5_mixed")["verdict"] == JA
    worse, plain = result("e3_refuted_all_worse"), result("e3_refuted")
    assert worse["readability"] == {r: WORSE for r in RANKS}
    assert worse["conditions"] == plain["conditions"]
    assert worse["verdict"] == plain["verdict"] == NEIN
    worse, plain = result("r_star_4_A4r4_worse"), result("r_star_4")
    assert worse["conditions"] == plain["conditions"] and worse["verdict"] == plain["verdict"] == JA


@pytest.mark.parametrize("name, expected", [
    ("yes", False),                         # r* = 0, no arm is worse
    ("e5_all_worse", True),                 # r* = 0, A3 is worse
    ("e5_mixed", False),                    # r* = 0; rank 8 is worse, rank 4 is open
    ("r_star_4", False),                    # r* = 4, no arm is worse
    ("r_star_4_A4r4_worse", True),          # r* = 4, A4r4 is worse
    ("r_star_4_A3_worse", False),           # r* = 4, only A3 is worse
    ("e3_refuted_all_worse", False),        # every arm is worse, but r* does not exist
])
def test_readability_caveat_exactly_when_the_arm_with_rank_r_star_is_less_readable(name, expected):
    # 7, Vorbehalte: "Der Arm mit Rang r* ist schlechter lesbar (E5)." ->
    # "Der dichte Pfad macht den sparsamen Teil unlesbarer."
    res = result(name)
    r_star = res["main"]["r_star"]
    assert (r_star is not None and res["readability"][r_star] == WORSE) is expected, "plant"
    assert has_note(name, CAVEAT_READABILITY) is expected
