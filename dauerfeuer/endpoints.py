"""Endpoints, conditions and the verdict from stored per-document numbers (numpy only, no GPU).

Literal implementation of ``docs/praeregistrierung.md``, sections 3 to 7.  Where code and text
disagree, the text holds.  Nothing here reads a file: :func:`analyse` takes a ``bundle`` of
plain arrays, which ``dauerfeuer/collect.py`` assembles from the result files.

The bundle
----------
``S`` seeds of an arm, ``D`` evaluation documents, measures ``m`` in :data:`MEASURES`::

    seeds     list of the design's seeds
    design    ``kind`` (the config's ``design.kind``: "main_grid", "exploratory", "smoke",
              "calibration" or None; only "main_grid" is the main grid, :func:`main_grid`);
              arm names by role: cap, budget, budget_dense_start, linear, alt_cap, alt_budget (str),
              path, capacity ({rank: arm} for the ranks 0, 1, 2, 4, 8); optional planned sizes:
              n_docs (D; without it, the documents of the cap arm's primary KL), n_seeds
              (checked by "Vollständigkeit" when given), n_draws (default 40), n_docs_subspace
              (48), n_nb_f (10); optional ``planned``: {arm: [seeds]}, every arm of the
              configuration with the seeds it is planned for (see "The plan" below); optional
              ``full_plan`` (a bundle of a seed subset): {"seeds": [...], "planned": {arm: [seeds]}},
              the seeds and the plan of the whole configuration
    arms      {arm: {"seeds": [...],
                     "kl": {reading: {m: [S, D]}},     per-document mean KL; readings "primary"
                                                        (window from 0), "shifted" (windows from
                                                        512 and from 1024 together), "late"
                                                        (window from 0 without positions 0..31)
                     "objective": [S]}}                 held-out training objective, no hinge
              only arms whose result files are complete for all of their seeds
    blocks    {budget arm: {definition: {"n_dense": [S, 2] dense neurons per side (q, k),
                                         "dc_num": [S, 2, D],
                                         "dc_den": [D], [S, D] or [S, 2, D],
                                         "kl_stage": {m: [S, n_stage, D]}}}}
              ``dc_den``: per document the strong links with positive mass, one array for every
              seed and side ([D]), per seed ([S, D]) or per seed and side ([S, 2, D], what
              collect writes: the credit summed over all neurons of a side);
              definitions: "primary", "thr10", "thr50", "win512", "win1024", "stream";
              stage axis in the order of :data:`STAGES`; a seed without dense neuron holds the
              intact value at every stage and zeros in ``dc_num`` (section 3: DC = 0 and every
              damage S = 0 there; the analysis enforces it whatever the arrays hold)
    neighbors {"ka_damage": [S, n_draws, n_stage - 1]  mean over documents and query heads of
                                                        KA(set replaced) minus KA(intact), stages
                                                        as STAGES[1:] (descriptive)
               "ka_damage_head": [S, n_draws, n_stage - 1, Hq]  the same per query head (mean
                                                        over documents): D^nb_h of section 6
               "covered": [S, n_draws, Hq]              bool: every dense block the head reads
                                                        has a comparison set in the draw
               "ka_dense_head": [S, n_stage - 1, Hq]    per query head the mean over documents
                                                        of KA(dense blocks removed at the stage)
                                                        minus KA(intact): D_h of section 6
               "uncovered_share": [S]                   share of the pooled dense credit (both
                                                        sides) in blocks without comparison set
               "uncovered_damage_share": [S]            share of the damage S_KA(nichts) of the
                                                        dense removal (per query head, negative
                                                        values as 0) in the query heads that read
                                                        a block without comparison set (a set in
                                                        fewer than half of the planned draws);
                                                        NaN where unknown; without these two the
                                                        specificity cannot be tested in a seed
                                                        with a block (section 6, "Nachbarn")
               "links_differ": [S]}                     optional, bool: the strong links of the
                                                        seed's evaluation are not those of
                                                        baselines.json, so its neighbour sets
                                                        (drawn to match the credit of its strong
                                                        links) are not used.  The analysis reads
                                                        every link-based neighbour quantity of
                                                        such a seed (ka_damage, ka_damage_head,
                                                        uncovered_share, uncovered_damage_share) as
                                                        unknown (NaN) and every neighbour value of
                                                        F of a pair with it as unknown (None),
                                                        whatever the arrays hold; covered and the
                                                        dense blocks' own ka_dense_head stay.
                                                        Absent or None: no seed's links differ
    subspace  {"block": {pair: sums}, "block_full": {pair: sums},
               "neighbors": {pair: [{"nb": sums, "block": sums} or None, ...]},
               "path": {rank: {pair: sums}}, "path_full": {rank: {pair: sums}},
               "block_vs_path": {rank: {seed: sums}}}
              pair = "s1-s2"; sums = {"xy": [n], "xx": [n], "yy": [n]} per document; a
              neighbour draw holds the sums of the neighbour and of the block comparison over the
              query heads covered in the draw in both seeds (None: unknown; every draw of a pair
              with a seed whose neighbour control is not used, see ``links_differ``)
    links     {arm: {seed: {"doc": [L], "cancellation": [L], "n80": [L]}}}  NaN = not defined;
              links of all arms of a seed are aligned
    chain     raw numbers of the measuring chain, see :func:`chain_states`
    training_gap  {"gap_75": x, "gap_end": y, "cap_end": z}   optional: the smoothed gap in the
                                                  fidelity error on the training batches (A1
                                                  minus A2), mean over the logged steps of the
                                                  last 5 % before 75 % and before 100 % of the
                                                  steps, then over the seeds; ``cap_end``: A1's
                                                  smoothed fidelity error over the same steps as
                                                  ``gap_end``.  For the caveat "Die Lücke schrumpft
                                                  noch" (section 7) and for "A2 holt noch auf"
                                                  (section 4: A2 is not trained out,
                                                  :func:`training_gap_grows`); without a value
                                                  the trigger that needs it is not checked

Everything optional may be missing; what cannot be computed establishes nothing.

Missing values (section 4, "Fehlende Werte"): :func:`prepare` reads the bundle once at the entry
of :func:`analyse` and :func:`chain_states`.  Seeds and ranks may come as integers, integral
floats or digit strings, as keys and in lists; they become int.  The per-seed values of an arm
(its KL and objective, its blocks, the neighbour draws of the budget arm, its numbers in the
chain) may list its seeds in any order: they are put into the order of the bundle's seeds, so
that two arms with the same seeds are paired seed by seed.  Every quantity must be in its
planned form: one value for every seed of its arm, both measures, every reading that is used,
all D documents (F: all n_docs_subspace), n_draws neighbour draws per seed, n_nb_f neighbour
values of F per seed pair, and finite.  A quantity that is not is unknown and set aside: the
chain check that needs it is not passed, a test that needs it cannot be computed, a premise that
rests on it (ran, trained out, uses its budget, budget parity of A2dense) is not given, a variant
that needs it did not run; an unknown value never counts for meeting or refuting anything.  An
arm entry without results, without a list of seeds or with a list of seeds that holds an entry
that is not an integer (or a seed twice) has not run; so has, for its rank, a path or control
arm without both measures of its primary KL.  The exception are the stages of the decomposition
in a seed without dense block, which are NaN by design (such a seed counts by the rules for
seeds without block).  The result lists what was set aside, and the unknown values of a
decomposition, under ``input_problems``.  Only a bundle whose sections have the wrong type,
whose design does not name the cap and budget arm, whose own seeds or keys of ranks and seeds
are not integers (or name one integer twice), or whose plan is malformed (see below), raises a
ValueError.

The plan (section 12)
---------------------
"Eine Kürzung steht in der Konfiguration des Hauptrasters (gekürzte Arme fehlen dort, gekürzte
Seeds ebenso), und die Auswertung liest sie daraus. Ein geplanter Arm oder Seed ohne Ergebnisse
ist nicht gelaufen, nicht gekürzt."  ``design["planned"]`` names every arm of the configuration
with its planned seeds: a dict of arm names, each with a non-empty list of seeds of the bundle
(integers, none twice); anything else raises.  A validated configuration cannot name an arm in
its design that it does not have, so an arm it cuts is missing from the design's roles as well:
the cuts are judged by ROLE (cap, budget, budget_dense_start, linear, alt_cap, alt_budget, and
path and capacity of every rank), and a role the design does not name is not planned.  Section
12 concerns the main grid only (:func:`main_grid`: ``design["kind"] == "main_grid"``); in the
design of another experiment nothing is cut and nothing is checked against section 12.  With a
plan the analysis reads the cuts from it:

* an arm counts as run only with results for exactly its planned seeds.  An arm entry for other
  seeds (fewer, more or others) did not run, and the entry of an arm that is not planned (a cut
  arm) is not used; both are set aside and named in ``input_problems``, as is every planned arm
  without results;
* the ranks 2 and 4 are cut iff none of their four roles (``design["path"]`` and
  ``design["capacity"]`` of the ranks 2 and 4: A4r2, A4r4, K2, K4) is planned ("Gekürzt wird,
  wenn die Hochrechnung über 48 Stunden auf der GPU des Hauptrasters liegt (...): die Ränge 2 und 4
  (A4r2, A4r4, K2, K4)").
  If some are planned and some are not, the others are a cut that section 12 does not allow: no
  rank is cut, and the rank of an unplanned role did not run (so r* stays unknown when it lies
  below the smallest carrying rank, and the variant "Fenster" did not run, see
  :func:`_windows_plan_known`; the variant also did not run when a path arm or control of the
  plan has no results, an unknown cap check or an unknown answer to whether it is trained out,
  unless it is known not to count for its rank, wave 3e A.1);
* section 12 cuts no seed: "Nie gekürzt werden A1, A2, A2dense, A3, K0, A4r1, K1, A4r8, K8, LIN,
  A1c5 und A2c5", and the arms of the ranks 2 and 4 are cut whole or not at all;
* every cut that section 12 does not allow (a never-cut role missing from the design or the plan,
  or planned for fewer seeds, the 5 % pair among them; the ranks 2 and 4 cut in part, or an arm
  of theirs planned for fewer seeds) is listed under ``plan["not_allowed"]`` of the result and in
  ``input_problems``, and makes the verdict "nicht entscheidbar" ("Steht eine solche Kürzung
  trotzdem in der Konfiguration, ist das Urteil nicht entscheidbar."; :func:`analyse`).  An arm
  of a variant (A1c5, A2c5, A2dense) planned for a single seed is such a cut; the table of
  section 7 has no caveat for it, and none stands next to the verdict.

A bundle of a subset of the configuration's seeds (an interim report, no finding) has as
``planned`` the plan restricted to its seeds (an arm planned for none of them is not planned)
and as ``full_plan`` the seeds and the plan of the whole configuration.  The arms are read
against ``planned``; the cuts are judged against ``full_plan`` (:func:`cuts_not_allowed`),
because a cut stands in the configuration.

Without ``planned`` (older bundles) the cuts are inferred from the results: the ranks 2 and 4
are cut when none of their four arms has results, and the 5 % pair runs with one seed when its
budget arm has results for exactly one seed (:func:`one_seed_pair`; it is then judged from that
seed without the seed criterion).  ``caveats_not_checked`` then carries :data:`CUTS_INFERRED`,
and every arm of a variant (A1c5, A2c5, A2dense) that ran with a single seed puts "Kontrolle mit
einem Seed." next to the verdict, whatever the reason for the single seed (wave 3b R.7 keeps
this caveat for bundles without plan; the table of section 7 no longer lists it).

The rule (section 13)
---------------------
"die Punkte der Entscheidungsregel als Schalter im Abschnitt ``rule`` der Konfiguration": the
switches of :data:`RULE_VALUES`, each with its default first (:data:`RULE_DEFAULTS`).
:func:`analyse` takes them as ``rule`` (``dataclasses.asdict`` of the configuration's
``RuleCfg``; None: every default), checks them (:func:`normalise_rule`), keeps the normalised
dict in the prepared bundle under :data:`RULE` (every function that reads a prepared bundle reads
the rule from there; a bundle without it follows the defaults) and returns it as ``rule``.  With
the defaults the analysis is that of sections 4 to 7.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from . import stats, verdict
from .stats import FAIL, NA, PASS, UNCLEAR

MEASURES = ("KA", "KN")
SIDES = ("q", "k")
RANKS = (0, 1, 2, 4, 8)
REQUIRED_RANKS = (0, 1, 8)                                   # never cut (section 12)
STAGES = ("intact", "none", "mean", "r1", "r2", "r4", "r8")  # leading stages of every kl_stage array
STAGE_OF_RANK = {0: "mean", 1: "r1", 2: "r2", 4: "r4", 8: "r8"}
READINGS = ("primary", "shifted", "late")                    # the KL readings of A1 and A2 that are used
CUT_RANKS = (2, 4)                                           # section 12: "die Ränge 2 und 4"
CUT_ARMS = {"path": CUT_RANKS, "capacity": CUT_RANKS}        # what section 12 may cut: A4r2, A4r4, K2, K4
# section 12: "Nie gekürzt werden A1, A2, A2dense, A3, K0, A4r1, K1, A4r8, K8, LIN, A1c5 und A2c5"
# (these roles and the path arms and controls of REQUIRED_RANKS); section 12 cuts no seed
NEVER_CUT_ROLES = ("cap", "budget", "budget_dense_start", "linear", "alt_cap", "alt_budget")
# the 5 % pair; a bundle without plan whose A2c5 has results for one seed is judged from that seed
# without the seed criterion (:func:`one_seed_pair`)
ONE_SEED_PAIR = ("alt_cap", "alt_budget")
CUTS_INFERRED = "Kürzungen erschlossen, nicht aus der Konfiguration gelesen."

# planned sizes (section 4, "Fehlende Werte"); the design may state them
N_DRAWS = 40            # neighbour draws per seed
N_DOCS_SUBSPACE = 48    # documents of F
N_NEIGHBOR_F = 10       # neighbour values of F per seed pair

# thresholds fixed in the preregistration
SESOI = 0.10            # smallest effect of interest, relative to the reference quantity of a row
DC_MIN = 0.05           # credit share of dense neurons that counts as Dauerfeuer (E1)
MAJORITY = 0.5          # "the larger part" of the gap (E3)
F_SAME, F_OTHER = 0.7, 0.3   # same / other function across seeds (Unterraum)
F_BLOCK_PATH = 0.5      # caveat: block and path of one seed do different things
NEIGHBOR_POOLED, NEIGHBOR_SEED = 0.05, 0.10
NOISE_REL = 1e-3        # noise floor relative to KL_m(A1)
BUDGET_USED = 0.95      # a budget arm that refutes a gap must use its budget
MAIN_FAMILY = 52
VARIANT_FAMILY = {"cap5": 12, "windows": 38, "dense_by_window": 24, "dense_by_threshold": 16, "start": 12}
F_BOOT_REPS = 10_000    # bootstrap draws for the intervals of F (48 documents)
GAP_SHRINK = 0.5        # caveat: the smoothed training gap at the end below half of its value at 75 %
# section 4, "Gelaufen, austrainiert": A2 is not trained out if the smoothed training gap at the end
# is positive and lies above its value at 75 % (a negative value counts as 0) by more than a quarter
# of that value and by more than 2.5 % of A1's smoothed fidelity error at the end
GAP_GROW_REL = 0.25
GAP_GROW_ABS = 0.025
# a budget arm that is not trained out refutes none of these (section 4, "Gelaufen, austrainiert")
WITHDRAWN_IF_NOT_TRAINED_OUT = ("dauerfeuer", "gap", "few_components")
# ... and fulfils none of these: "Ein schlechter trainiertes A2 macht die Lücke kleiner und R_m und
# d_m damit größer: Eine Widerlegung von E3 und Kapazität gilt dann erst recht, ein Erfüllen nicht"
# (section 4); r* is then unknown
FULFILMENTS_WITHDRAWN_IF_NOT_TRAINED_OUT = ("recovery", "beats_capacity")

CHAIN_LIMITS = {
    "adapter_rel_err": 2e-4, "adapter_kl": 1e-6, "identity_kl": 1e-6, "linear_rel": 0.10, "credit_arith": 1e-3,
    "cap_dense_credit": 0.01, "cap_frac_over": 0.01, "active_ratio_stream": 1.02,
    "head_ratio": 1.10, "active_ratio_eval": 1.10, "active_ratio_eval_note": 1.05,
}
# the numbers of the budget parity of a budget arm, each [S, 2] (``chain["budget"][arm]``)
BUDGET_FIELDS = ("active_ratio_stream", "head_ratio_max", "active_ratio_eval")
# the numbers of "Deckel hält" of an arm with a cap, each [S, 2] (``chain["cap"][arm]``), with their limits
CAP_FIELDS = {"dense_credit": "cap_dense_credit", "frac_over": "cap_frac_over"}
# key of the prepared chain: the arms whose cap check is known to fail while some of its numbers are
# unknown (:func:`_cap_fails_known`, :func:`cap_known_to_fail`)
CAP_FAILS_KNOWN = "cap_fails_known"

# section 13: "die Punkte der Entscheidungsregel als Schalter im Abschnitt `rule` der Konfiguration
# (Name in Klammern)"; per switch its values, the default ("Vorgabe") first, then the alternative:
#   seed_criterion     "nur Vorzeichen und gepaarter t-Test", wherever the seed criterion applies
#                      (stats.seed_criterion, mode)
#   sesoi              "Wortlaut": E2 and Kapazität drop "≥ 0,10" in the row "erfüllt"
#   uncovered_blocks   "Blöcke ohne Vergleichsmenge bleiben außen vor": their shares no longer make
#                      the specificity of E4 untestable, the largest stands as a caveat
#   block_path         F between block and path of r* "Teil der Bedingung" Unterraum
#   negative_gap_lock  the lock "L_m < 0 belegt" of E2 needs L_m < 0 in every seed as well
RULE_VALUES = {
    "seed_criterion": stats.SEED_CRITERION_MODES,
    "sesoi": ("an", "wortlaut"),
    "uncovered_blocks": ("nicht_erfuellt", "vorbehalt"),
    "block_path": ("vorbehalt", "bedingung"),
    "negative_gap_lock": ("belegt", "jeder_seed"),
}
RULE_DEFAULTS = {key: values[0] for key, values in RULE_VALUES.items()}
RULE = "rule"           # key of the normalised rule in the bundle that :func:`prepare` returns


def normalise_rule(rule: dict | None) -> dict:
    """The switches of section 13 as the analysis reads them: a new dict with every key of
    :data:`RULE_VALUES`, each the value given or, where none is given, its default.  None gives
    the defaults (:data:`RULE_DEFAULTS`).  Raises ValueError, naming the allowed keys or values,
    for a rule that is not a dict, an unknown key, or a value that is not one of the key's values."""
    if rule is None:
        return dict(RULE_DEFAULTS)
    if not isinstance(rule, dict):
        raise ValueError(f"rule must be a dict with keys among {list(RULE_VALUES)}, not {type(rule).__name__}")
    unknown = [key for key in rule if key not in RULE_VALUES]
    if unknown:
        raise ValueError(f"rule: unknown key(s) {unknown}; the keys are {list(RULE_VALUES)}")
    out = dict(RULE_DEFAULTS)
    for key, value in rule.items():
        if not (isinstance(value, str) and value in RULE_VALUES[key]):
            raise ValueError(f"rule[{key!r}] must be one of {list(RULE_VALUES[key])} (docs/praeregistrierung.md, "
                             f"section 13), not {value!r}")
        out[key] = value
    return out


def _rule(bundle: dict) -> dict:
    """The rule of a bundle (:data:`RULE`, put there by :func:`prepare`); the defaults without it."""
    return normalise_rule(bundle.get(RULE))


# --------------------------------------------------------------------------- tests and families
@dataclass
class _Test:
    est: stats.Estimate
    seed_num: np.ndarray            # per-seed mean of the numerator [S]
    seed_den: np.ndarray | None     # per-seed mean of the denominator [S]; None for a plain mean

    def every_seed(self, side: str, mask: np.ndarray | None = None, null: float | None = None) -> bool:
        """The same inequality as a point estimate in every seed, without division:
        ``num(s) side null * den(s)``.  A seed without a value, or with a denominator that is not
        positive, means "not shown".  ``null`` replaces the threshold of the test."""
        null = self.est.null if null is None else null
        num, den = self.seed_num, self.seed_den
        if mask is not None:
            num, den = num[mask], None if den is None else den[mask]
        if den is not None and not np.all(den > 0):
            return False
        return bool(stats.every_seed(num, side, null if den is None else null * den))

    def per_seed(self) -> list[float]:
        if self.seed_den is None:
            return [float(v) for v in self.seed_num]
        with np.errstate(divide="ignore", invalid="ignore"):
            return [float(v) for v in np.where(self.seed_den != 0, self.seed_num / self.seed_den, np.nan)]


@dataclass
class Family:
    """A Holm family with a FIXED number of planned tests (tests that could not be computed
    stay in the family and establish nothing)."""

    name: str
    size: int
    tests: dict[str, _Test] = field(default_factory=dict)
    rows: dict[str, dict] | None = None

    def add(self, key: str, est: stats.Estimate, seed_num, seed_den=None) -> None:
        if self.rows is not None:
            raise RuntimeError("family is closed")
        if key in self.tests:
            raise KeyError(f"test {key} twice in family {self.name}")
        self.tests[key] = _Test(est, np.asarray(seed_num, dtype=np.float64),
                                None if seed_den is None else np.asarray(seed_den, dtype=np.float64))

    def close(self) -> None:
        self.rows = stats.holm({k: t.est.p for k, t in self.tests.items()}, family_size=self.size)

    def belegt(self, key: str, side: str) -> bool:
        """Established: Holm-adjusted p below 0.05 and the estimate on the claimed side."""
        if self.rows is None:
            raise RuntimeError("close the family first")
        return key in self.tests and stats.established(self.tests[key].est, self.rows[key], side)

    def shown(self, key: str, side: str, mask: np.ndarray | None = None) -> bool:
        """Established AND true as a point estimate in every seed (what a statement needs to
        make a condition met or refuted)."""
        return self.belegt(key, side) and self.tests[key].every_seed(side, mask)

    def value(self, key: str) -> float:
        return self.tests[key].est.value if key in self.tests else float("nan")

    def table(self) -> dict[str, dict]:
        out = {}
        for key, t in self.tests.items():
            row = self.rows[key] if self.rows else {}
            out[key] = {**t.est.to_dict(), "p_adj": row.get("p_adj"), "reject": row.get("reject"),
                        "per_seed": t.per_seed()}
        return out


def _seedmean(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float64).mean(axis=0)


def _computable(W: np.ndarray, *xs: np.ndarray) -> bool:
    """Per-seed, per-document values ``[S, D]`` that a test can use: the same shape, at least one
    seed, all D documents of the bootstrap and every value finite (section 4, "Fehlende Werte":
    a test that needs an unknown value cannot be computed; NaN and inf alike)."""
    first = xs[0]
    return (first.ndim == 2 and first.shape[0] > 0 and first.shape[1] == W.shape[1]
            and all(x.shape == first.shape and np.isfinite(x).all() for x in xs))


def _add_mean(fam: Family, key: str, per_seed_doc: np.ndarray, W: np.ndarray, null: float) -> None:
    x = np.asarray(per_seed_doc, dtype=np.float64)
    if not _computable(W, x):
        _add_not_computable(fam, key, null, x.shape[0] if x.ndim == 2 else 0)
        return
    fam.add(key, stats.estimate_ratio(_seedmean(x), None, W, null=null), x.mean(axis=1))


def _add_ratio(fam: Family, key: str, num: np.ndarray, den: np.ndarray, W: np.ndarray, null: float) -> None:
    num, den = np.asarray(num, dtype=np.float64), np.asarray(den, dtype=np.float64)
    if not _computable(W, num, den):
        _add_not_computable(fam, key, null, num.shape[0] if num.ndim == 2 else 0)
        return
    fam.add(key, stats.estimate_ratio(_seedmean(num), _seedmean(den), W, null=null), num.mean(axis=1), den.mean(axis=1))


def _add_not_computable(fam: Family, key: str, null: float, n_seeds: int) -> None:
    """A planned test of an arm that did not run, or counts as not run in this reading: it cannot
    be computed there, stays in the family and establishes nothing (section 4, "p-Wert")."""
    fam.add(key, stats.not_computable(null=null), np.full(n_seeds, np.nan))


def _criterion(a, b, one_seed_ok: bool = False, mode: str = RULE_DEFAULTS["seed_criterion"]) -> bool:
    """Seed criterion (section 4) for two paired series of seed values, in the reading ``mode`` of
    section 13 (the rule's ``seed_criterion``, :func:`stats.seed_criterion`).  With
    ``one_seed_ok`` it is dropped for series of a single seed, which then count as met: for the
    5 % pair of a bundle without plan that ran with one seed (:func:`one_seed_pair`) and for the
    training objective (section 4, "bei einem Seed genügt ein höheres Trainingsziel")."""
    met = stats.seed_criterion(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64), mode=mode)["met"]
    if met is None:
        return bool(one_seed_ok and len(np.atleast_1d(a)) == 1)
    return bool(met)


# --------------------------------------------------------------------------- input check (section 4, "Fehlende Werte")
PREPARED = "_prepared"      # key of the record that :func:`prepare` leaves in the bundle it returns
SECTIONS = ("design", "arms", "blocks", "neighbors", "subspace", "links", "chain", "training_gap")
_SUMS = ("xy", "xx", "yy")
# the per-seed arrays of bundle["neighbors"] (one row per seed of the budget arm)
NEIGHBOR_ARRAYS = ("ka_damage", "ka_damage_head", "covered", "ka_dense_head", "uncovered_share",
                   "uncovered_damage_share", "links_differ")
# the neighbour quantities of a seed that rest on its strong links (its neighbour sets were drawn to
# match the credit of those links): unknown in a seed whose links differ from baselines.json
LINK_BASED_NEIGHBOR_ARRAYS = ("ka_damage", "ka_damage_head", "uncovered_share", "uncovered_damage_share")
_INT = re.compile(r"[+-]?[0-9]+")


def _int_key(x, what: str) -> int:
    """A seed or a rank as int: an integer, an integral float or a string of digits."""
    if isinstance(x, (bool, np.bool_)):
        raise ValueError(f"{what}: {x!r} is not an integer")
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)) and np.isfinite(x) and float(x).is_integer():
        return int(x)
    if isinstance(x, str) and _INT.fullmatch(x.strip()):
        return int(x.strip())
    raise ValueError(f"{what}: {x!r} is not an integer")


def _int_keys(d: dict, what: str) -> dict:
    """``d`` with int keys; two keys that name the same integer raise."""
    out: dict = {}
    for k, v in d.items():
        key = _int_key(k, f"key of {what}")
        if key in out:
            raise ValueError(f"{what}: the key {key} appears twice")
        out[key] = v
    return out


def _seed_list(x, what: str) -> list[int]:
    if x is None or isinstance(x, (str, bytes, dict)) or not np.iterable(x):
        raise ValueError(f"{what} must be a list of seeds")
    out = [_int_key(s, what) for s in x]
    if len(set(out)) != len(out):
        raise ValueError(f"{what} names a seed twice")
    return out


def _pair_seeds(p, what: str) -> tuple[int, int]:
    """The two seeds of a seed pair ("s1-s2", or a tuple or list of two seeds) as ints."""
    parts = p.split("-") if isinstance(p, str) else list(p) if isinstance(p, (tuple, list)) else []
    if len(parts) != 2:
        raise ValueError(f"{what}: {p!r} is not a seed pair 's1-s2'")
    a, b = (_int_key(s, what) for s in parts)
    return a, b


def _pair_key(p, what: str) -> str:
    """A seed pair as "s1-s2" with int seeds."""
    a, b = _pair_seeds(p, what)
    return f"{a}-{b}"


def _array(x, shape: tuple | None = None, finite: bool = True) -> np.ndarray | None:
    """``x`` as a new float64 array, or None if it is not numeric, has another shape than
    ``shape`` (``None`` in ``shape`` matches any length) or, with ``finite``, holds a value that
    is not finite."""
    if x is None:
        return None
    try:
        raw = np.asarray(x)
    except (TypeError, ValueError):
        return None
    if raw.dtype.kind not in "iuf":
        return None
    a = np.array(raw, dtype=np.float64)
    if shape is not None and (a.ndim != len(shape) or any(n is not None and a.shape[i] != n for i, n in enumerate(shape))):
        return None
    if finite and not np.isfinite(a).all():
        return None
    return a


def _scalar(x) -> float | None:
    a = _array(x, ())
    return None if a is None else float(a)


def _flag(x) -> bool | None:
    """A yes/no entry of the chain: True or False (Python or numpy); anything else is unknown."""
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, np.ndarray) and x.shape == () and x.dtype == np.bool_:
        return bool(x)
    return None


def _doc_count(arms: dict, design: dict) -> int | None:
    """D: as the design states it, else the documents of the cap arm's primary KL (if both
    measures agree), else the most common count among the primary KL of the cap and budget arm."""
    if design.get("n_docs") is not None:
        return design["n_docs"]
    counts: dict[str, list[int]] = {}
    for role in ("cap", "budget"):
        entry = arms.get(design[role])
        kl = entry.get("kl") if isinstance(entry, dict) else None
        primary = kl.get("primary") if isinstance(kl, dict) else None
        for m in MEASURES:
            x = primary.get(m) if isinstance(primary, dict) else None
            try:
                shape = np.shape(x) if x is not None else ()
            except ValueError:
                shape = ()
            if len(shape) == 2 and shape[1] > 0:
                counts.setdefault(role, []).append(int(shape[1]))
    cap = counts.get("cap", [])
    if len(cap) == len(MEASURES) and len(set(cap)) == 1:
        return cap[0]
    every = Counter(cap + counts.get("budget", []))
    if not every:
        return None
    top = max(every.values())
    return max(n for n, c in every.items() if c == top)


def _prepare_design(d) -> dict:
    if not isinstance(d, dict):
        raise ValueError("bundle['design'] must be a dict that names the arms")
    for role in ("cap", "budget"):
        if not isinstance(d.get(role), str):
            raise ValueError(f"design[{role!r}] must name an arm")
    out = dict(d)
    for role in ("path", "capacity"):
        v = d.get(role) or {}
        if not isinstance(v, dict):
            raise ValueError(f"design[{role!r}] must be a dict {{rank: arm}}")
        out[role] = _int_keys(v, f"design[{role!r}]")
    for key in ("n_docs", "n_seeds", "n_draws", "n_docs_subspace", "n_nb_f"):
        if d.get(key) is not None:
            n = _int_key(d[key], f"design[{key!r}]")
            if n < 1:
                raise ValueError(f"design[{key!r}] must be positive")
            out[key] = n
    return out


def _prepare_planned(planned, seeds: list[int], label: str = "design['planned']",
                     whose: str = "the bundle") -> dict[str, list[int]]:
    """``design["planned"]`` (named ``label`` in the messages) as ``{arm: [int seeds]}`` in the
    given order.  Raises for a plan that is not a dict keyed by arm names, and for a list of seeds
    that is not one (an entry that is not an integer, a seed twice), that is empty (a cut arm is
    absent from the plan, it is not planned for no seed) or that names a seed not in ``seeds``
    (the seeds of ``whose``)."""
    if not isinstance(planned, dict):
        raise ValueError(f"{label} must be a dict {{arm: [seeds]}}")
    out: dict[str, list[int]] = {}
    for arm, raw in planned.items():
        if not isinstance(arm, str):
            raise ValueError(f"{label}: the key {arm!r} is not an arm name")
        got = _seed_list(raw, f"{label}[{arm!r}]")
        if not got:
            raise ValueError(f"{label}[{arm!r}] names no seed (a cut arm is absent from the plan)")
        foreign = [s for s in got if s not in seeds]
        if foreign:
            raise ValueError(f"{label}[{arm!r}] names the seeds {foreign}, which are not seeds of {whose}")
        out[arm] = got
    return out


def _prepare_full_plan(full, planned: dict[str, list[int]] | None, seeds: list[int]) -> dict:
    """``design["full_plan"]`` of a bundle of a seed subset (module docstring, "The plan") as
    ``{"seeds": [int], "planned": {arm: [int seeds]}}``.  Raises unless it is a dict with exactly
    the keys "seeds" (the configuration's seeds, integers, none twice, every seed of the bundle
    among them) and "planned" (a plan for those seeds, :func:`_prepare_planned`), and unless the
    bundle's ``planned`` (``planned``, already prepared; required) is that plan restricted to the
    bundle's seeds: per arm its planned seeds among them (the order is not compared), an arm with
    none of them left out."""
    if not isinstance(full, dict) or set(full) != {"seeds", "planned"}:
        raise ValueError("design['full_plan'] must be a dict with the keys 'seeds' and 'planned'")
    every = _seed_list(full["seeds"], "design['full_plan']['seeds']")
    outside = [s for s in seeds if s not in every]
    if outside:
        raise ValueError(f"design['full_plan']['seeds'] {every} lacks the seeds {outside} of the bundle")
    plan = _prepare_planned(full["planned"], every, "design['full_plan']['planned']", "design['full_plan']")
    if planned is None:
        raise ValueError("design['full_plan'] needs design['planned'], the plan of the bundle's seeds")
    restricted = {arm: {s for s in got if s in seeds} for arm, got in plan.items()}
    if {arm: got for arm, got in restricted.items() if got} != {arm: set(got) for arm, got in planned.items()}:
        raise ValueError("design['planned'] is not design['full_plan']['planned'] restricted to the seeds of the "
                         "bundle")
    return {"seeds": every, "planned": plan}


def _arms_of_the_plan(arms: dict, raw_arms: dict, planned: dict[str, list[int]], problems: list[str]) -> dict:
    """The prepared arms that count as run under the plan (section 12): "gekürzte Arme fehlen
    dort, gekürzte Seeds ebenso, und die Auswertung liest sie daraus. Ein geplanter Arm oder Seed
    ohne Ergebnisse ist nicht gelaufen, nicht gekürzt."  So an arm that is not planned was cut
    and its results are not used, and an arm with results for other seeds than its planned ones
    (fewer, more or others; their order is not compared) did not run.  Both are set aside with a
    message in ``problems``, as is a planned arm without any entry in ``bundle["arms"]`` (an entry
    that :func:`_prepare_arm` rejected has its message already)."""
    out = {}
    for name, arm in arms.items():
        if name not in planned:
            problems.append(f"arms[{name}]: not in the plan of the configuration, so cut; its results are not used")
        elif set(arm["seeds"]) != set(planned[name]):
            problems.append(f"arms[{name}]: results for the seeds {list(arm['seeds'])}, planned for the seeds "
                            f"{planned[name]}; the arm did not run")
        else:
            out[name] = arm
    problems += [f"arms[{name}]: planned for the seeds {seeds}, no results; the arm did not run"
                 for name, seeds in planned.items() if name not in raw_arms]
    return out


def main_grid(design: dict) -> bool:
    """Is the design the plan of the main grid, the only one that section 12 cuts?  It is iff its
    ``kind`` (the config's ``design.kind``) is "main_grid"; a design without a kind (None) is not.
    Every role of the main grid that its design does not name was cut (a validated configuration
    removes a cut arm from its design too), so a main grid without the arms of rank 8, which
    section 12 never cuts, records them under ``plan["not_allowed"]``.  Another experiment's design
    cuts nothing, and section 12 does not apply to it."""
    return design.get("kind") == "main_grid"


def _role_arm(design: dict, role: str, rank: int | None = None) -> str | None:
    """The arm the design names for a role (with ``rank`` for the roles path and capacity), or None."""
    return design.get(role) if rank is None else design[role].get(rank)


def _role_label(role: str, rank: int | None = None) -> str:
    return role if rank is None else f"{role}[{rank}]"


def _role_of(design: dict, role: str, rank: int | None = None) -> str:
    """A role for a message: its arm, or the role followed by "(no arm)" if the design names none."""
    name = _role_arm(design, role, rank)
    return name if name is not None else f"{_role_label(role, rank)} (no arm)"


def _cut_2_planned(design: dict) -> bool:
    """The cut of section 12 in the plan, "die Ränge 2 und 4 (A4r2, A4r4, K2, K4)": none of the
    four roles of the ranks 2 and 4 (the design's path arms and controls of :data:`CUT_RANKS`; a
    role the design does not name is not planned) is planned."""
    planned = design["planned"]
    return not any(_role_arm(design, role, r) in planned for role, ranks in CUT_ARMS.items() for r in ranks)


def cuts_not_allowed(design: dict, seeds: list[int]) -> list[str]:
    """The cuts of the plan that section 12 does not allow, one message each; empty without a plan
    and for a design that is not the main grid's (:func:`main_grid`).

    Section 12: "Gekürzt wird, wenn die Hochrechnung über 48 Stunden auf der GPU des Hauptrasters
    liegt (...): die Ränge 2 und 4 (A4r2, A4r4, K2, K4). Nie gekürzt werden A1, A2, A2dense, A3, K0, A4r1, K1, A4r8, K8, LIN,
    A1c5 und A2c5."  A cut arm is absent from the design's roles as well as from the plan, so the
    roles are checked, a role the design does not name being a role that is not planned: every
    never-cut role (:data:`NEVER_CUT_ROLES`, A1c5 and A2c5 among them, and path and capacity of
    :data:`REQUIRED_RANKS`) is planned for every seed of the bundle, so that the 5 % pair planned
    for fewer seeds is a cut that section 12 does not allow; the four roles of the ranks 2 and 4
    are planned all, each for every seed, or none.  The messages only report: what the analysis
    does follows from the plan alone (a cut arm is not used, a planned arm without results for its
    planned seeds did not run, a rank cut in part did not run).

    A cut stands in the configuration, so the design of a seed subset (``design["full_plan"]``,
    module docstring) is judged by the plan of the whole configuration and against its seeds,
    ``full_plan["seeds"]`` in place of ``seeds``."""
    full = design.get("full_plan")
    if full is not None:
        design, seeds = {**design, "planned": full["planned"]}, list(full["seeds"])
    planned = design.get("planned")
    if planned is None or not main_grid(design):
        return []
    every, out = set(seeds), []
    never = [(role, None) for role in NEVER_CUT_ROLES] + [(role, r) for role in ("path", "capacity") for r in REQUIRED_RANKS]
    for role, rank in never:
        name, label = _role_arm(design, role, rank), _role_label(role, rank)
        if name is None:
            out.append(f"{label} has no arm in the configuration; section 12 never cuts it")
        elif name not in planned:
            out.append(f"{name} ({label}) is not in the plan; section 12 never cuts it")
        elif set(planned[name]) != every:
            out.append(f"{name} ({label}) is planned for the seeds {planned[name]}, not for every seed {seeds}; "
                       f"section 12 never cuts it")
    four = [(role, r) for role, ranks in CUT_ARMS.items() for r in ranks]
    unplanned = [_role_of(design, role, r) for role, r in four if _role_arm(design, role, r) not in planned]
    if 0 < len(unplanned) < len(four):
        out.append(f"the ranks 2 and 4 are cut in part: {unplanned} not in the plan, "
                   f"{[_role_arm(design, role, r) for role, r in four if _role_arm(design, role, r) in planned]} in "
                   f"it; section 12 cuts the four arms only together, so the ranks of the arms not in the plan did "
                   f"not run")
    out += [f"{name} is planned for the seeds {planned[name]}, not for every seed {seeds}; section 12 cuts no "
            f"seed of it" for name in (_role_arm(design, role, r) for role, r in four)
            if name in planned and set(planned[name]) != every]
    return out


def _prepare_arm(name, entry, n_docs: int | None, problems: list[str]) -> dict | None:
    """One arm's results, or None if the arm did not run: no results, no list of seeds (an arm
    without its files has not run, section 4), or a list of seeds that holds an entry that is not
    an integer (NaN, inf, a fraction, a word, a bool) or names a seed twice: the arm's seeds are
    then unknown, and so is every number of it (section 4, "Fehlende Werte")."""
    raw_seeds = entry.get("seeds") if isinstance(entry, dict) else None
    if raw_seeds is None or isinstance(raw_seeds, (str, bytes, dict)) or not np.iterable(raw_seeds):
        problems.append(f"arms[{name}]: no results with a list of seeds; the arm did not run")
        return None
    try:
        seeds = _seed_list(raw_seeds, f"arms[{name}]['seeds']")
    except ValueError as err:
        problems.append(f"{err}; the arm did not run")
        return None
    if not seeds:
        problems.append(f"arms[{name}]: no seed; the arm did not run")
        return None
    S = len(seeds)
    kl = entry.get("kl")
    if not isinstance(kl, dict):
        problems.append(f"arms[{name}]: no KL")
        kl = {}
    kl_out: dict = {}
    for reading, per_m in kl.items():
        kl_out[reading] = {}
        for m in MEASURES:
            x = per_m.get(m) if isinstance(per_m, dict) else None
            a = _array(x, (S, n_docs)) if n_docs else None
            if a is None:
                problems.append(f"arms[{name}]['kl'][{reading}][{m}]: not {S} x {n_docs} finite values")
            else:
                kl_out[reading][m] = a
    objective = _array(entry.get("objective"), (S,))
    if objective is None:
        problems.append(f"arms[{name}]['objective']: not {S} finite values")
    rest = {k: v for k, v in entry.items() if k not in ("seeds", "kl", "objective")}
    return {**rest, "seeds": seeds, "kl": kl_out, "objective": objective}


def _prepare_block(blk, S: int, D: int | None) -> dict | None:
    """One definition of a dense block, or None if it is not decomposed in the planned form.
    ``n_dense`` must be known for every seed (an unknown count is not "no dense neuron"); NaN in
    the other arrays stays (the stages of a seed without block are NaN by design)."""
    if not isinstance(blk, dict) or not D:
        return None
    n_dense = _array(blk.get("n_dense"), (S, len(SIDES)))
    if n_dense is None or (n_dense < 0).any():
        return None
    dc_num = _array(blk.get("dc_num"), (S, len(SIDES), D), finite=False)
    dc_den = None
    for shape in ((D,), (S, D), (S, len(SIDES), D)):
        dc_den = _array(blk.get("dc_den"), shape, finite=False) if dc_den is None else dc_den
    stage = blk.get("kl_stage")
    if dc_num is None or dc_den is None or not isinstance(stage, dict):
        return None
    kl_stage = {}
    for m in MEASURES:
        a = _array(stage.get(m), (S, None, D), finite=False)
        if a is None or a.shape[1] < len(STAGES):
            return None
        kl_stage[m] = a
    rest = {k: v for k, v in blk.items() if k not in ("n_dense", "dc_num", "dc_den", "kl_stage")}
    return {**rest, "n_dense": n_dense, "dc_num": dc_num, "dc_den": dc_den, "kl_stage": kl_stage}


def decomposition_unknown(blk: dict, seeds) -> list[str]:
    """The values of a decomposition that a reading of E1 or E4 reads and that are not finite,
    one entry per seed (empty if every one is known): the credit denominator and the intact KL
    in every seed, the dense credit and the stages in every seed with a dense block.  The credit
    and the stages of a seed without block are not read (section 4, "Fehlende Werte":
    "Ausgenommen sind die Stufen der Zerlegung in einem Seed ohne dichten Block")."""
    has = _has_block(blk)
    den = np.asarray(blk["dc_den"], dtype=np.float64)       # [D], [S, D] or [S, 2, D]
    out = [] if den.ndim != 1 or np.isfinite(den).all() else ["dc_den"]
    for i, s in enumerate(seeds):
        what = []
        if den.ndim >= 2 and not np.isfinite(den[i]).all():
            what.append("dc_den")
        if has[i] and not np.isfinite(np.asarray(blk["dc_num"][i], dtype=np.float64)).all():
            what.append("dc_num")
        for m in MEASURES:
            st = np.asarray(blk["kl_stage"][m][i], dtype=np.float64)
            if not np.isfinite(st[0]).all():
                what.append(f"kl_stage[{m}] intact")
            if has[i] and not np.isfinite(st[1:len(STAGES)]).all():
                what.append(f"kl_stage[{m}] stages none to r8")
        if what:
            out.append(f"seed {s}: {'; '.join(what)}")
    return out


def _prepare_blocks(raw: dict, arms: dict, D: int | None, problems: list[str]) -> dict:
    out: dict = {}
    for name, defs in raw.items():
        if name not in arms:
            problems.append(f"blocks[{name}]: the arm did not run")
            continue
        if not isinstance(defs, dict):
            problems.append(f"blocks[{name}]: not a dict of definitions")
            continue
        out[name] = {}
        for d, blk in defs.items():
            got = _prepare_block(blk, len(arms[name]["seeds"]), D)
            if got is None:
                problems.append(f"blocks[{name}][{d}]: not decomposed in the planned form for the arm's "
                                f"{len(arms[name]['seeds'])} seeds and {D} documents")
            else:
                # kept: the tests that need an unknown value cannot be computed, and a variant
                # that reads this definition did not run (see :func:`_variant_ran`)
                problems += [f"blocks[{name}][{d}]: {u} not finite"
                             for u in decomposition_unknown(got, arms[name]["seeds"])]
                out[name][d] = got
    return out


def _bool_array(x, shape: tuple) -> np.ndarray | None:
    """``x`` as a new bool array of ``shape`` (``None`` matches any length): a bool array, or a
    numeric one that holds only 0 and 1; None otherwise."""
    if x is None:
        return None
    try:
        raw = np.asarray(x)
    except (TypeError, ValueError):
        return None
    if raw.ndim != len(shape) or any(n is not None and raw.shape[i] != n for i, n in enumerate(shape)):
        return None
    if raw.dtype.kind == "b":
        return raw.astype(bool)
    if raw.dtype.kind not in "iuf" or not np.isin(raw, (0, 1)).all():
        return None
    return raw.astype(bool)


def _prepare_neighbors(raw, budget_arm: dict | None, design: dict, problems: list[str]) -> dict | None:
    """The neighbour draws of the budget arm (S its seeds, n at most the planned draws; missing
    draws count as draws that do not count): ``ka_damage`` [S, n, >= 6]; ``ka_damage_head``
    [S, n, >= 6, Hq] and ``covered`` [S, n, Hq] (bool, or 0/1) with the same n and Hq;
    ``ka_dense_head`` [S, >= 6, Hq]; ``uncovered_share`` and ``uncovered_damage_share`` [S];
    ``links_differ`` [S] (bool, or 0/1; absent or None: False for every seed).  Each becomes None
    (and a problem) if it is not in that form; the per-head arrays all become None if they do not
    agree in n and Hq; ``links_differ`` None means that whether a seed's neighbour control may be
    used is unknown.  NaN stays: whether a draw counts is decided per draw.  In a seed whose links
    differ, every array of :data:`LINK_BASED_NEIGHBOR_ARRAYS` is NaN whatever the bundle holds (its
    neighbour control is not used; one problem names these seeds)."""
    if raw is None:
        return None
    S = len(budget_arm["seeds"]) if budget_arm is not None else None
    n_max, n_st = design.get("n_draws", N_DRAWS), len(STAGES) - 1
    out = dict(raw)
    dmg = _array(raw.get("ka_damage"), (S, None, None), finite=False) if S else None
    if dmg is not None and (dmg.shape[1] > n_max or dmg.shape[2] < n_st):
        dmg = None
    if dmg is None and raw.get("ka_damage") is not None:
        problems.append("neighbors['ka_damage']: not [seeds of the budget arm, at most the planned draws, stages]")
    head = _array(raw.get("ka_damage_head"), (S, None, None, None), finite=False) if S else None
    if head is not None and (head.shape[1] > n_max or head.shape[2] < n_st or head.shape[3] < 1):
        head = None
    if head is None and raw.get("ka_damage_head") is not None:
        problems.append("neighbors['ka_damage_head']: not [seeds of the budget arm, at most the planned draws, stages, "
                        "query heads]")
    cov = _bool_array(raw.get("covered"), (S, None, None)) if S else None
    if cov is None and raw.get("covered") is not None:
        problems.append("neighbors['covered']: not [seeds of the budget arm, draws, query heads] of yes/no")
    dense = _array(raw.get("ka_dense_head"), (S, None, None), finite=False) if S else None
    if dense is not None and dense.shape[1] < n_st:
        dense = None
    if dense is None and raw.get("ka_dense_head") is not None:
        problems.append("neighbors['ka_dense_head']: not [seeds of the budget arm, stages, query heads]")
    if head is not None and cov is not None and dense is not None \
            and not (cov.shape == head.shape[:2] + head.shape[3:] and dense.shape[2] == head.shape[3]):
        problems.append(f"neighbors: ka_damage_head {head.shape}, covered {cov.shape} and ka_dense_head {dense.shape} "
                        "do not agree in draws and query heads")
        head = cov = dense = None
    shares = {}
    for key in ("uncovered_share", "uncovered_damage_share"):
        shares[key] = _array(raw.get(key), (S,), finite=False) if S else None
        if shares[key] is None and raw.get(key) is not None:
            problems.append(f"neighbors['{key}']: not one value per seed of the budget arm")
    if raw.get("links_differ") is None:
        differ = np.zeros(S, dtype=bool) if S else None
    else:
        differ = _bool_array(raw.get("links_differ"), (S,)) if S else None
        if differ is None:
            problems.append("neighbors['links_differ']: not one yes/no per seed of the budget arm; whether the "
                            "neighbour control of a seed may be used is unknown, so no neighbour value of F is used and "
                            "the specificity is not testable")
    out.update(ka_damage=dmg, ka_damage_head=head, covered=cov, ka_dense_head=dense, **shares, links_differ=differ)
    if differ is not None and differ.any():
        for key in LINK_BASED_NEIGHBOR_ARRAYS:
            if out[key] is not None:              # a new array of _array: the bundle is not changed
                out[key][differ] = np.nan
        seeds = [s for s, d in zip(budget_arm["seeds"], differ) if d]
        problems.append(f"neighbors: the strong links of the evaluation of the seeds {seeds} are not those of "
                        "baselines.json (links_differ); their neighbour control is not used: every neighbour quantity "
                        "of these seeds and every neighbour value of F with them is unknown")
    return out


def _neighbors_not_used(nb: dict | None, budget_arm: dict | None) -> set[int] | None:
    """The seeds whose neighbour control is not used (``links_differ`` of the prepared neighbours,
    by the seeds of the budget arm); None if that is unknown (``links_differ`` not in its planned
    form); empty without neighbours or without the budget arm."""
    if nb is None or budget_arm is None:
        return set()
    if nb["links_differ"] is None:
        return None
    return {s for s, d in zip(budget_arm["seeds"], nb["links_differ"]) if d}


def _prepare_subspace(raw, design: dict, problems: list[str], nb_not_used: set[int] | None) -> dict | None:
    """Per-document sums of F: ``xy``, ``xx``, ``yy`` with exactly n_docs_subspace finite values
    each, else None (F not computable for that pair).  Neighbour lists with exactly n_nb_f
    entries, else None (whether the block lies above the neighbours is unknown); an entry is
    ``{"nb": sums, "block": sums}`` (the neighbour draw and the block over the heads covered in
    it), anything else (None, or sums in the earlier form without the block's part over the same
    heads) is an unknown entry, None.  ``nb_not_used``: the seeds whose neighbour control is not
    used (:func:`_neighbors_not_used`; None: unknown for every seed): every neighbour value of a
    pair with such a seed is unknown, n_nb_f entries None, whatever the bundle holds (named once
    by :func:`_prepare_neighbors`)."""
    if raw is None:
        return None
    n, k = design.get("n_docs_subspace", N_DOCS_SUBSPACE), design.get("n_nb_f", N_NEIGHBOR_F)

    def sums(x, what: str) -> dict | None:
        arrays = [_array(x.get(key), (n,)) for key in _SUMS] if isinstance(x, dict) else [None]
        if any(a is None for a in arrays):
            problems.append(f"{what}: not {n} finite per-document sums xy, xx, yy")
            return None
        return dict(zip(_SUMS, arrays))

    def pairs(d, what: str) -> dict:
        if not isinstance(d, dict):
            problems.append(f"{what}: not a dict of seed pairs")
            return {}
        out: dict = {}
        for p, v in d.items():
            key = _pair_key(p, what)
            if key in out:
                raise ValueError(f"{what}: the seed pair {key} appears twice")
            out[key] = sums(v, f"{what}[{key}]")
        return out

    def by_int(d, what: str) -> dict:
        if not isinstance(d, dict):
            problems.append(f"{what}: not a dict")
            return {}
        return _int_keys(d, what)

    out = {part: pairs(raw.get(part) or {}, f"subspace[{part}]") for part in ("block", "block_full")}
    out["neighbors"] = {}
    neighbors = raw.get("neighbors") or {}
    if not isinstance(neighbors, dict):
        problems.append("subspace[neighbors]: not a dict of seed pairs")
        neighbors = {}
    def draw(v, what: str) -> dict | None:
        if not (isinstance(v, dict) and set(v) == {"nb", "block"}):
            problems.append(f"{what}: not {{'nb': sums, 'block': sums}} over the heads covered in the draw (unknown)")
            return None
        parts = {part: sums(v[part], f"{what}[{part}]") for part in ("nb", "block")}
        return None if any(x is None for x in parts.values()) else parts

    for p, values in neighbors.items():
        key = _pair_key(p, "subspace[neighbors]")
        got = None
        if nb_not_used is None or not nb_not_used.isdisjoint(_pair_seeds(p, "subspace[neighbors]")):
            got = [None] * k
        elif isinstance(values, (list, tuple)) and len(values) == k:
            got = [draw(v, f"subspace[neighbors][{key}][{i}]") for i, v in enumerate(values)]
        else:
            problems.append(f"subspace[neighbors][{key}]: not {k} neighbour values of F")
        if key in out["neighbors"]:
            raise ValueError(f"subspace[neighbors]: the seed pair {key} appears twice")
        out["neighbors"][key] = got
    for part in ("path", "path_full"):
        out[part] = {r: pairs(v, f"subspace[{part}][{r}]") for r, v in by_int(raw.get(part) or {}, f"subspace[{part}]").items()}
    out["block_vs_path"] = {
        r: {s: sums(v, f"subspace[block_vs_path][{r}][{s}]") for s, v in by_int(per_seed, f"subspace[block_vs_path][{r}]").items()}
        for r, per_seed in by_int(raw.get("block_vs_path") or {}, "subspace[block_vs_path]").items()}
    return out


def _prepare_links(raw: dict, D: int | None, problems: list[str]) -> dict:
    """Links per arm and seed: ``doc`` integral document indices in [0, D), each quantity one
    value per link (NaN = not defined for that link).  A seed's links that are not in this form
    become None, a quantity of the wrong length None (the change of that quantity cannot be
    computed)."""
    out: dict = {}
    for arm, per_seed in raw.items():
        if not isinstance(per_seed, dict):
            problems.append(f"links[{arm}]: not a dict of seeds")
            continue
        out[arm] = {}
        for s, link in _int_keys(per_seed, f"links[{arm}]").items():
            doc = _array(link.get("doc"), (None,)) if isinstance(link, dict) and D else None
            if doc is None or not np.all(doc == np.round(doc)) or (doc.size and (doc.min() < 0 or doc.max() >= D)):
                problems.append(f"links[{arm}][{s}]: no document indices in [0, {D})")
                out[arm][s] = None
                continue
            got = {"doc": doc.astype(np.int64)}
            for q in ("cancellation", "n80"):
                got[q] = _array(link.get(q), (doc.size,), finite=False)
                if got[q] is None and q in link:
                    problems.append(f"links[{arm}][{s}][{q}]: not one value per link")
            out[arm][s] = got
    return out


def _cap_fails_known(raw, n_seeds) -> list[str]:
    """The arms of the chain's ``cap`` whose cap check is known to fail: an entry with
    ``dense_credit`` or ``frac_over`` in the planned shape ``[S, 2]`` (``S`` = ``n_seeds(arm)``,
    the arm's seeds) that holds a finite value above its limit (:data:`CAP_FIELDS`,
    :data:`CHAIN_LIMITS`), whatever its other values hold (NaN, +-inf: unknown).  "Deckel hält"
    needs every seed and side (:func:`cap_ok`), so one known value above its limit settles that
    the arm misses its cap (review of wave 3e, A-1: the collector writes NaN for a seed whose
    strong links are unusable, whose ``meta.json`` lacks the held-out share above the cap, or
    whose side has no positive credit mass).  An entry or field of another form is not read.  In
    the order of ``raw``."""
    if not isinstance(raw, dict):
        return []
    out = []
    for arm, x in raw.items():
        if not isinstance(x, dict):
            continue
        for field, limit in CAP_FIELDS.items():
            a = _array(x.get(field), (n_seeds(arm), len(SIDES)), finite=False)
            if a is not None and bool(np.any(np.isfinite(a) & (a > CHAIN_LIMITS[limit]))):
                out.append(arm)
                break
    return out


def _prepare_chain(raw, arms: dict, seeds: list[int], design: dict, problems: list[str]) -> dict:
    """The numbers of the measuring chain in their planned form, see :func:`chain_states`; an
    entry that is not becomes None (a flag, a scalar, a dict of scalars) or is left out (an arm's
    numbers), so that the check that needs it is "na".  The three numbers of the budget parity
    of an arm (``budget``) are each a quantity of their own (section 4, "Fehlende Werte"): one
    that is not in its planned form is left out alone, so that the parity is unknown
    (:func:`parity_ok`) while E2 still reads the two others (:func:`reading_states`).  An arm
    whose cap numbers are left out because one of them is unknown is listed under
    :data:`CAP_FAILS_KNOWN` when a known one already misses its limit (:func:`_cap_fails_known`;
    an arm whose numbers are all known and miss the cap is listed as well)."""
    ch = raw or {}
    out = {k: v for k, v in ch.items()}

    def n_seeds(arm: str) -> int:
        return len(arms[arm]["seeds"]) if arm in arms else len(seeds)

    def note(key: str, what: str) -> None:
        problems.append(f"chain[{key}]: {what}")

    for key in ("adapter_rel_err", "adapter_kl"):
        if key in ch:
            out[key] = _scalar(ch[key])
            if out[key] is None:
                note(key, "not one finite number")
    if "data_ok" in ch:
        out["data_ok"] = _flag(ch["data_ok"])
        if out["data_ok"] is None:
            note("data_ok", "neither True nor False")
    for key in ("identity_kl", "noise_native"):
        if key in ch:
            v = ch[key]
            got = {m: _scalar(v.get(m)) for m in MEASURES} if isinstance(v, dict) else None
            out[key] = None if got is None or any(x is None for x in got.values()) else got
            if out[key] is None:
                note(key, "not one finite number per measure")
    if "scale" in ch:
        v, S = ch["scale"], n_seeds(design["cap"])
        got = None
        if isinstance(v, dict):         # one number, or one per seed of the cap arm
            got = {k: _array(v.get(k)) for k in ("KN_mean_ablation", "KA_uniform")}
            got = {k: x if x is not None and x.shape in ((), (S,)) else None for k, x in got.items()}
        out["scale"] = None if got is None or any(x is None for x in got.values()) else got
        if out["scale"] is None:
            note("scale", "not finite numbers for KN_mean_ablation and KA_uniform")

    def per_arm(key: str, fields: tuple[str, ...] | None, shape, plus_inf: tuple[str, ...] = (),
                each_field: bool = False) -> dict:
        """Per arm the ``fields`` (or one array) of ``ch[key]``, [S, *shape] finite; a field in
        ``plus_inf`` may also hold +inf (NaN and -inf stay unknown).  An arm whose entry is not
        in that form is left out; with ``each_field`` an arm whose entry is a dict keeps the
        fields that are in that form, leaves the others out (each named in the problems) and is
        left out only if it keeps none."""
        v = ch.get(key)
        if v is None:
            return {}
        if not isinstance(v, dict):
            note(key, "not a dict of arms")
            return {}

        def field(x, f: str) -> np.ndarray | None:
            a = _array(x.get(f), (S, *shape), finite=f not in plus_inf)
            return None if a is None or np.isnan(a).any() or (a == -np.inf).any() else a

        got: dict = {}
        for arm, x in v.items():
            S = n_seeds(arm)
            if fields is None:
                a = _array(x, (S, *shape))
                ok = a is not None
            else:
                a = {f: field(x, f) for f in fields} if isinstance(x, dict) else None
                ok = a is not None and all(y is not None for y in a.values())
            if ok:
                got[arm] = a
            elif each_field and a is not None:
                kept = {f: y for f, y in a.items() if y is not None}
                if kept:
                    got[arm] = kept
                for f in (f for f, y in a.items() if y is None):
                    note(f"{key}][{arm}][{f}", f"not {S} seeds of values that are finite"
                         + (" or +inf" if f in plus_inf else ""))
            else:
                note(f"{key}][{arm}", f"not {S} seeds of finite values" + (
                    f" ({', '.join(plus_inf)}: finite or +inf)" if plus_inf else ""))
        return got

    out["noise_arm"] = per_arm("noise_arm", MEASURES, ())
    out["credit_arith"] = per_arm("credit_arith", None, ())
    out["cap"] = per_arm("cap", ("dense_credit", "frac_over"), (len(SIDES),))
    # an arm left out of ``cap`` for an unknown number may still be known to miss its cap: a known
    # number above its limit settles "in every seed" (:func:`cap_known_to_fail`, read only by the
    # variant "Fenster"); its cap check stays unknown for everything else (:func:`cap_ok` None)
    out[CAP_FAILS_KNOWN] = _cap_fails_known(ch.get("cap"), n_seeds)
    # a ratio whose reference is 0 while the arm fires is +inf (x / 0 = inf for x > 0, the convention
    # of train, pilot and collect): a head that fires over a budget of 0, or a side on which the
    # source arm has no active neuron (on the held-out stream or on the evaluation documents) while
    # the budget arm has; the parity does not hold (section 6), it is not unknown.  Each of the three
    # numbers is read on its own: E2 reads the active neurons on the stream and on the evaluation
    # documents, never the head ratio (section 5, E2)
    out["budget"] = per_arm("budget", BUDGET_FIELDS, (len(SIDES),), plus_inf=BUDGET_FIELDS, each_field=True)
    if "calibration" in ch:
        cal = ch["calibration"]
        if isinstance(cal, dict):
            out["calibration"] = {**cal, "passed": _flag(cal.get("passed")),
                                  "outside_factor3": _flag(cal.get("outside_factor3"))}
        else:
            out["calibration"] = {"passed": None, "outside_factor3": None}
        if out["calibration"]["passed"] is None:
            note("calibration", "'passed' is neither True nor False")
    return out


def _bundle_order(arm_seeds: list[int], seeds: list[int]) -> np.ndarray | None:
    """The indices that put an arm's seeds into the order of the bundle's seeds, or None if they
    are in that order already or name a seed that the bundle does not have (such an arm has other
    seeds than every arm it would be paired with, so it is paired with none)."""
    pos = {s: i for i, s in enumerate(seeds)}
    if any(s not in pos for s in arm_seeds):
        return None
    idx = np.argsort(np.array([pos[s] for s in arm_seeds], dtype=np.int64), kind="stable")
    return None if np.array_equal(idx, np.arange(len(arm_seeds))) else idx


def _into_bundle_order(out: dict, seeds: list[int]) -> None:
    """Put the per-seed values of every prepared arm into the order of the bundle's seeds, in place
    (``out`` holds only arrays and dicts that :func:`prepare` made): the arm's seeds, KL and
    objective, every definition of its block (``n_dense``, ``dc_num``, ``dc_den`` with one row per
    seed, ``kl_stage``), for the budget arm the neighbour arrays, and its numbers in the chain
    (``noise_arm``, ``credit_arith``, ``cap``, ``budget``; for the cap arm ``scale`` with one
    value per seed).  Each of these has one row per seed of its arm, in the order of the arm's
    list of seeds, as :func:`prepare` checked; afterwards two arms with the same seeds are paired
    seed by seed whatever order their results listed them in."""
    d, ch, nb = out["design"], out["chain"], out["neighbors"]
    for name, arm in out["arms"].items():
        idx = _bundle_order(arm["seeds"], seeds)
        if idx is None:
            continue
        arm["seeds"] = [arm["seeds"][i] for i in idx]
        arm["kl"] = {rd: {m: x[idx] for m, x in per_m.items()} for rd, per_m in arm["kl"].items()}
        if arm["objective"] is not None:
            arm["objective"] = arm["objective"][idx]
        for blk in out["blocks"].get(name, {}).values():
            blk["n_dense"], blk["dc_num"] = blk["n_dense"][idx], blk["dc_num"][idx]
            if blk["dc_den"].ndim >= 2:
                blk["dc_den"] = blk["dc_den"][idx]
            blk["kl_stage"] = {m: x[idx] for m, x in blk["kl_stage"].items()}
        if name == d["budget"] and nb is not None:
            for key in NEIGHBOR_ARRAYS:
                if nb[key] is not None:
                    nb[key] = nb[key][idx]
        for key in ("noise_arm", "cap", "budget"):
            if name in ch[key]:
                ch[key][name] = {f: x[idx] for f, x in ch[key][name].items()}
        if name in ch["credit_arith"]:
            ch["credit_arith"][name] = ch["credit_arith"][name][idx]
        if name == d["cap"] and ch.get("scale") is not None:
            ch["scale"] = {k: x[idx] if x.ndim == 1 else x for k, x in ch["scale"].items()}


def prepare(bundle: dict, rule: dict | None = None) -> dict:
    """The bundle as the analysis reads it (section 4, "Fehlende Werte"); the input is not changed.

    Seeds and ranks become int, every number a float64 array, and every quantity is either in its
    planned form or set aside: the arrays of an arm (per reading and measure) and its objective,
    a definition of a dense block, the neighbour arrays, the sums of F, the links of a seed and
    the numbers of the chain.  What is set aside is missing for everything that reads it, so that
    it is not computable, not passed or not run.  NaN inside a decomposition stays (the stages of
    a seed without block are NaN by design); the tests of the seeds with a block check their own
    values, and a variant that reads an unknown one did not run.  The neighbour control of a seed
    whose strong links differ from baselines.json (``neighbors["links_differ"]``) is set aside:
    its link-based neighbour arrays become NaN and every neighbour value of F of a pair with it
    None (:func:`_prepare_neighbors`, :func:`_prepare_subspace`).  ``result[PREPARED]["problems"]``
    lists what was set aside and the unknown values of a decomposition that is read (see
    :func:`decomposition_unknown`).  An arm whose list of seeds holds an entry that is not an
    integer, or a seed twice, did not run.  With a plan (``design["planned"]``, see the module
    docstring) the arms are read against it (:func:`_arms_of_the_plan`), and every cut that section
    12 does not allow is listed (:func:`cuts_not_allowed`: in the plan of the whole configuration,
    ``design["full_plan"]``, where the bundle is that of a seed subset).  Last, the per-seed values
    of every arm are put into the order of the bundle's seeds (:func:`_into_bundle_order`); the
    messages above name the seeds of an arm as its results listed them.  The rule (section 13,
    :func:`normalise_rule` of ``rule``; None: the defaults) is kept under :data:`RULE`, whatever
    the input holds there.  Calling it again on its own result returns that result (with another
    ``rule`` given: a shallow copy with that rule).  Raises only for a bundle that is malformed as a
    whole: a section of the wrong type, a design without cap or budget arm, the bundle's seeds or
    keys of ranks and seeds that are not integers or name one twice, a malformed plan
    (:func:`_prepare_planned`, :func:`_prepare_full_plan`), or a rule that :func:`normalise_rule`
    refuses."""
    if not isinstance(bundle, dict):
        raise ValueError("the bundle must be a dict")
    if isinstance(bundle.get(PREPARED), dict):
        if rule is None:
            return bundle
        rule = normalise_rule(rule)
        return bundle if bundle.get(RULE) == rule else {**bundle, RULE: rule}
    rule = normalise_rule(rule)
    for key in SECTIONS:
        if bundle.get(key) is not None and not isinstance(bundle[key], dict):
            raise ValueError(f"bundle[{key!r}] must be a dict, not {type(bundle[key]).__name__}")
    design = _prepare_design(bundle.get("design"))
    seeds = _seed_list(bundle.get("seeds"), "bundle['seeds']")
    if not seeds:
        raise ValueError("bundle['seeds'] names no seed")
    if design.get("planned") is not None:
        design["planned"] = _prepare_planned(design["planned"], seeds)
    if design.get("full_plan") is not None:
        design["full_plan"] = _prepare_full_plan(design["full_plan"], design.get("planned"), seeds)
    problems: list[str] = []
    raw_arms = bundle.get("arms") or {}
    n_docs = _doc_count(raw_arms, design)
    if n_docs is None:
        problems.append("the number of evaluation documents is unknown: no arm has a primary KL")
    arms = {}
    for name, entry in raw_arms.items():
        got = _prepare_arm(name, entry, n_docs, problems)
        if got is not None:
            arms[name] = got
    if design.get("planned") is not None:
        arms = _arms_of_the_plan(arms, raw_arms, design["planned"], problems)
        problems += [f"plan: {p}" for p in cuts_not_allowed(design, seeds)]
    out = {k: v for k, v in bundle.items() if k not in (*SECTIONS, "seeds")}
    out.update(seeds=seeds, design=design, arms=arms)
    out["blocks"] = _prepare_blocks(bundle.get("blocks") or {}, arms, n_docs, problems)
    out["neighbors"] = _prepare_neighbors(bundle.get("neighbors"), arms.get(design["budget"]), design, problems)
    out["subspace"] = _prepare_subspace(bundle.get("subspace"), design, problems,
                                        _neighbors_not_used(out["neighbors"], arms.get(design["budget"])))
    out["links"] = _prepare_links(bundle.get("links") or {}, n_docs, problems)
    out["chain"] = _prepare_chain(bundle.get("chain"), arms, seeds, design, problems)
    out["training_gap"] = bundle.get("training_gap")
    _into_bundle_order(out, seeds)
    out[RULE] = rule
    out[PREPARED] = {"problems": problems, "n_docs": n_docs}
    return out


# --------------------------------------------------------------------------- access to the prepared bundle
def _arm(bundle: dict, name: str | None) -> dict | None:
    return bundle.get("arms", {}).get(name) if name else None


def _kl(bundle: dict, name: str | None, reading: str, m: str) -> np.ndarray | None:
    """The validated ``[S, D]`` KL of an arm, or None if it is missing (or not in planned form)."""
    arm = _arm(bundle, name)
    return None if arm is None else arm["kl"].get(reading, {}).get(m)


def _same_seeds(bundle: dict, *names: str) -> bool:
    arms = [_arm(bundle, n) for n in names]
    return all(a is not None for a in arms) and all(list(a["seeds"]) == list(arms[0]["seeds"]) for a in arms)


def cap_ok(bundle: dict, name: str) -> bool | None:
    """'Deckel hält' for one capped arm: dense neurons carry at most 1 % of the credit per side
    and at most 1 % of the neurons lie above 1.15 times the cap on the held-out stream, in
    every seed.  None if the numbers are missing or not one finite value per seed and side."""
    c = (bundle.get("chain") or {}).get("cap", {}).get(name)
    if c is None:
        return None
    return bool(np.all(c["dense_credit"] <= CHAIN_LIMITS["cap_dense_credit"])
                and np.all(c["frac_over"] <= CHAIN_LIMITS["cap_frac_over"]))


def cap_known_to_fail(bundle: dict, name: str | None) -> bool:
    """Is it known that the arm misses its cap?  True iff :func:`cap_ok` is False, or a known
    number of the arm lies above its limit while another of its numbers is unknown (NaN in a
    seed: :func:`prepare` lists the arm under ``chain[CAP_FAILS_KNOWN]``, see
    :func:`_cap_fails_known`): "Deckel hält" needs every seed and side, so a miss in a seed whose
    numbers are known settles it whatever the unknown seed holds.  Only the variant "Fenster"
    reads this (:func:`known_not_to_count`, review of wave 3e A-1); for everything else the cap
    check of such an arm stays unknown (:func:`cap_ok` None), and the arm does not count for its
    rank either way (:func:`counts_as_run`)."""
    if cap_ok(bundle, name) is False:
        return True
    return name is not None and name in ((bundle.get("chain") or {}).get(CAP_FAILS_KNOWN) or ())


def parity_ok(bundle: dict, name: str | None) -> bool | None:
    """Budget parity of one budget arm against the arm its budget comes from; None if one of its
    three numbers (:data:`BUDGET_FIELDS`) is missing or not one known value per seed and side
    (unknown, not violated).  A ratio of +inf (x / 0 for x > 0) breaks the parity: a head that
    fires over a budget of 0, or a side on which the source arm has no active neuron while the
    budget arm has; a head with budget 0 and rate 0 (a side where neither arm fires) has the
    ratio 0 and is at parity (0 <= 1.10 x 0)."""
    b = (bundle.get("chain") or {}).get("budget", {}).get(name) if name else None
    if b is None or any(f not in b for f in BUDGET_FIELDS):
        return None
    return bool(np.all(b["active_ratio_stream"] <= CHAIN_LIMITS["active_ratio_stream"])
                and np.all(b["head_ratio_max"] <= CHAIN_LIMITS["head_ratio"])
                and np.all(b["active_ratio_eval"] <= CHAIN_LIMITS["active_ratio_eval"]))


def _objective_higher(bundle: dict, name: str | None, than: str | None) -> bool | None:
    """Is the held-out training objective of ``name`` higher than that of ``than``, with the
    seed criterion met (in the rule's reading, section 13)?  With one seed (both arms ran with
    the same single seed) a higher objective suffices (section 4, "Gelaufen, austrainiert": "bei
    einem Seed genügt ein höheres Trainingsziel").  None if that is unknown: an arm missing, the
    two arms with other seeds, or an objective that is not one finite value per seed."""
    a, b = _arm(bundle, name), _arm(bundle, than)
    if a is None or b is None or not _same_seeds(bundle, name, than):
        return None
    oa, ob = a["objective"], b["objective"]
    if oa is None or ob is None:
        return None
    return bool(oa.mean() > ob.mean() and _criterion(oa, ob, one_seed_ok=True, mode=_rule(bundle)["seed_criterion"]))


def usable(bundle: dict, name: str | None, cap: str, reading: str = "primary") -> bool:
    """A path or capacity arm counts for its rank only if it ran (with both measures of the KL of
    the primary reading -- without them its result files are missing -- and of this reading),
    its cap holds and it is trained out (its objective is known and not above the cap arm's, see
    :func:`_objective_higher`).  A cap check without numbers counts as not passed."""
    if any(_kl(bundle, name, rd, m) is None for rd in {"primary", reading} for m in MEASURES):
        return False
    return counts_as_run(bundle, name, cap)


def counts_as_run(bundle: dict, name: str | None, cap: str) -> bool:
    """An arm with a cap that ran with the cap arm's seeds, holds its cap and is trained out
    (section 4, "Gelaufen, austrainiert"; section 6, "Verfehlt sie ein Pfad-Arm oder eine
    Kapazitätskontrolle, gilt der Arm als nicht gelaufen")."""
    if _arm(bundle, name) is None or not _same_seeds(bundle, name, cap):
        return False
    if cap_ok(bundle, name) is not True:
        return False
    return _objective_higher(bundle, name, cap) is False


def cut_ranks(bundle: dict) -> set[int]:
    """Ranks cut under section 12.  Only "die Ränge 2 und 4 (A4r2, A4r4, K2, K4)" can be cut, all
    four together, and only in the main grid (:func:`main_grid`; any other design cuts nothing).
    With a plan the cut is read from it: the ranks are cut iff none of the four roles is planned
    (if some are, the others are a cut that section 12 does not allow, see
    :func:`cuts_not_allowed`: nothing is cut, and their ranks did not run).  Without a plan it is
    inferred: the ranks are cut iff none of the four arms has results."""
    d = bundle["design"]
    if not main_grid(d):
        return set()
    if d.get("planned") is not None:
        return set(CUT_RANKS) if _cut_2_planned(d) else set()
    names = [d[role].get(r) for role, ranks in CUT_ARMS.items() for r in ranks]
    return set(CUT_RANKS) if all(_arm(bundle, a) is None for a in names) else set()


def one_seed_pair(bundle: dict) -> bool:
    """Does the 5 % pair (A1c5, A2c5) run with one seed, so that it is judged from that seed
    without the seed criterion?  Only in a bundle without plan, where it is inferred as the budget
    arm A2c5 having results for exactly one seed (bundles from before section 12 stopped cutting
    the pair to one seed).  With a plan never: section 12 cuts no seed of A1c5 and A2c5, and a plan
    that plans them for fewer seeds is a cut that section 12 does not allow
    (:func:`cuts_not_allowed`)."""
    d = bundle["design"]
    if d.get("planned") is not None:
        return False
    arm5 = _arm(bundle, d.get("alt_budget"))
    return arm5 is not None and len(arm5["seeds"]) == 1


def trained_out(bundle: dict, budget: str, cap: str, other_start: str | None = None) -> bool | None:
    """A budget arm contains its cap arm as a special case.  It is NOT trained out if its
    held-out objective is above the cap arm's with the seed criterion met (with one seed: above
    it), or if the other budget arm (same budget, other starting point) holds budget parity and
    reaches a lower objective in that sense (:func:`_objective_higher`).  The design's budget arm
    (A2) is also not trained out if its lead over A1 still grows in the last quarter of the
    training (:func:`training_gap_grows` True: "A2 ist auch dann nicht austrainiert, wenn ...",
    section 4), whatever the other clauses give; an unchecked growth (None) changes nothing.  An
    arm that is not trained out refutes nothing (section 4), and in the readings of A2 it fulfils
    neither E3 nor Kapazität (:func:`reading_states`).

    None if it is unknown (section 4, "Fehlende Werte": "eine Voraussetzung, die von ihr abhängt
    (gelaufen, austrainiert, ...), gilt als nicht gegeben"): an objective is unknown, or the other
    arm's parity or objective is unknown while the other half of that clause does not already
    rule it out.  Like an arm that is not trained out, it then refutes nothing."""
    if budget == bundle["design"]["budget"] and training_gap_grows(bundle) is True:
        return False
    higher = _objective_higher(bundle, budget, cap)
    if higher is True:
        return False
    unknown = higher is None
    if other_start:
        parity, lower = parity_ok(bundle, other_start), _objective_higher(bundle, budget, other_start)
        if parity is True and lower is True:
            return False
        if parity is not False and lower is not False:
            unknown = True
    return None if unknown else True


# --------------------------------------------------------------------------- readings
@dataclass
class Reading:
    """One evaluation of conditions: which arms play which role, which KL windows and which
    definition of the dense block are used."""

    label: str
    conditions: tuple[str, ...]
    cap: str
    budget: str
    kl: str = "primary"
    block: str = "primary"
    other_start: str | None = None   # the other budget arm, for "trained out"
    neighbors: bool = False          # E4 with the specificity clause (main analysis only)
    one_seed_ok: bool = False        # the KL seed criteria of arms that run with one seed (section 6)


def _block(bundle: dict, rd: Reading) -> dict | None:
    return bundle.get("blocks", {}).get(rd.budget, {}).get(rd.block)


def _no_dense(blk: dict) -> np.ndarray:
    """[S] True for a seed without any dense neuron (the counts are known: :func:`prepare` sets
    a definition with an unknown count aside)."""
    return np.asarray(blk["n_dense"]).sum(axis=1) == 0


def _has_block(blk: dict) -> np.ndarray:
    """[S] True for a seed with a dense block."""
    return ~_no_dense(blk)


def _damage(blk: dict, m: str, stage: str) -> np.ndarray:
    """S_m(stage) per seed and document: KL with the block replaced minus KL of the intact arm.
    In a seed without dense neuron every damage is 0 (section 3), whatever the arrays hold."""
    x = np.asarray(blk["kl_stage"][m], dtype=np.float64)
    out = x[:, STAGES.index(stage)] - x[:, 0]
    out[_no_dense(blk)] = 0.0
    return out


def _dc_num(blk: dict) -> np.ndarray:
    """Numerator of DC per seed, side and document [S, 2, D]; 0 in a seed without dense neuron
    (section 3: "In einem Seed ohne dichtes Neuron ist DC = 0")."""
    num = np.array(blk["dc_num"], dtype=np.float64)
    num[_no_dense(blk)] = 0.0
    return num


def add_tests(fam: Family, rd: Reading, bundle: dict, W: np.ndarray) -> None:
    """Add the tests of the reading's conditions to the family (keys prefixed by its label)."""
    tag = rd.label + ":"
    design = bundle["design"]
    pair = _same_seeds(bundle, rd.cap, rd.budget)
    blk = _block(bundle, rd)
    if "dauerfeuer" in rd.conditions and blk is not None:
        # DC per side over the links with positive mass on that side: dc_den [S, 2, D] per seed
        # and side, or one denominator for both sides ([D] or [S, D])
        num, den = _dc_num(blk), np.asarray(blk["dc_den"], dtype=np.float64)
        for i, side in enumerate(SIDES):
            den_side = den[:, i] if den.ndim == 3 else np.broadcast_to(den, (num.shape[0], num.shape[-1]))
            _add_ratio(fam, f"{tag}DC_{side}", num[:, i], den_side, W, DC_MIN)
    # path and control arms count for their rank only where they are usable (ran with this
    # reading's KL, cap holds, trained out); the tests of one that ran but counts as not run
    # cannot be computed (section 4, "p-Wert")
    paths = {r: design["path"].get(r) for r in RANKS}
    ctrls = {r: design["capacity"].get(r) for r in RANKS}
    path_ok = {r: usable(bundle, paths[r], rd.cap, rd.kl) for r in RANKS}
    ctrl_ok = {r: usable(bundle, ctrls[r], rd.cap, rd.kl) for r in RANKS}
    for m in MEASURES:
        k1, k2 = _kl(bundle, rd.cap, rd.kl, m), _kl(bundle, rd.budget, rd.kl, m)
        have = pair and k1 is not None and k2 is not None
        if "gap" in rd.conditions and have:
            _add_mean(fam, f"{tag}L_{m}", k1 - k2, W, 0.0)
            _add_ratio(fam, f"{tag}l_{m}", k1 - k2, k1, W, SESOI)
        n_seeds = len(_arm(bundle, rd.cap)["seeds"]) if have else 0
        for r in RANKS:
            ran_path, ran_ctrl = _arm(bundle, paths[r]) is not None, _arm(bundle, ctrls[r]) is not None
            if "recovery" in rd.conditions and have and ran_path:
                if path_ok[r]:
                    ka = _kl(bundle, paths[r], rd.kl, m)
                    _add_ratio(fam, f"{tag}R_{m}_r{r}", k1 - ka, k1 - k2, W, MAJORITY)
                else:
                    _add_not_computable(fam, f"{tag}R_{m}_r{r}", MAJORITY, n_seeds)
            if "beats_capacity" in rd.conditions and have and ran_path and ran_ctrl:
                if path_ok[r] and ctrl_ok[r]:
                    ka, kc = _kl(bundle, paths[r], rd.kl, m), _kl(bundle, ctrls[r], rd.kl, m)
                    _add_mean(fam, f"{tag}D_{m}_r{r}", kc - ka, W, 0.0)
                    _add_ratio(fam, f"{tag}d_{m}_r{r}", kc - ka, k1 - k2, W, SESOI)
                else:
                    _add_not_computable(fam, f"{tag}D_{m}_r{r}", 0.0, n_seeds)
                    _add_not_computable(fam, f"{tag}d_{m}_r{r}", SESOI, n_seeds)
        if "few_components" in rd.conditions and blk is not None:
            intact = np.asarray(blk["kl_stage"][m], dtype=np.float64)[:, 0]
            s_none, s_8 = _damage(blk, m, "none"), _damage(blk, m, "r8")
            _add_mean(fam, f"{tag}S_{m}", s_none, W, 0.0)
            _add_ratio(fam, f"{tag}SK_{m}", s_none, intact, W, SESOI)
            _add_ratio(fam, f"{tag}rho8_{m}", s_8, s_none, W, SESOI)


def _seed_means(x: np.ndarray | None) -> np.ndarray | None:
    return None if x is None else np.asarray(x, dtype=np.float64).mean(axis=1)


def _removal_against_gap(bundle: dict, rd: Reading, blk: dict, m_l: list[str]) -> dict:
    """The removal damage of the reading's block against the gap (section 5: E1 row "widerlegt",
    E4 row "widerlegt (verzichtbar)" and the definition of M_D).  Per measure in ``m_l`` and seed
    of the budget arm: ``S_m(nichts, σ)``, the seed mean over the documents of the block's damage
    at the stage "none" (:func:`_damage`; "in einem Seed ohne dichtes Neuron ist S_m(nichts, σ)
    null"), and ``L_m(σ)``, the seed mean of KL_m(cap arm) minus that of KL_m(budget arm) in the
    reading's KL (NaN where the two arms did not run with the same seeds or a KL is missing; a
    NaN, here or in the damage, makes every clause on that measure unknown, so not given).

    ``m_l``: M_L (wave 3e A.2, amending wave 3b R.3, which measured against M* of E2): the
    measures whose gap is shown by the seed criterion of the rule in force, the test that E2
    applies to the gap ("L_m > 0 belegt" in every seed and the seed criterion of KL_m(cap arm, σ)
    against KL_m(budget arm, σ)), without E2's further conditions (budget parity on the evaluation
    documents, the 105 % note, SESOI, the lock "L_m < 0 belegt", an unknown evaluation ratio), so
    whatever the state of E2: a removal that costs half of a gap that is shown is not small,
    whether or not E2 is met.  M_L of the same pair of arms and KL reading; in a reading without E2
    (dense set by window or by threshold) that of the main analysis.  Every clause holds for an
    empty M_L (the clause is dropped).

    ``below_half_gap`` (E1): "für jedes Maß in M_L gilt in jedem Seed S_m(nichts, σ) < 0,5 ·
    L_m(σ)", over every seed.  ``below_half_gap_with_block`` (E4, "verzichtbar"): the same over
    the seeds with a dense block (E4: "in den übrigen Klauseln meint „in jedem Seed“ die Seeds mit
    dichtem Block"; True without such a seed).  ``at_least_half_gap`` (E4, M_D): the measures of
    M_L, in the order of M_L, for which S_m(nichts, σ) ≥ 0,5 · L_m(σ) holds in every seed with a
    dense block, given at least one such seed (without one there is no block whose removal could
    cost half of the gap).  ``M_L``: the measures read; ``per_seed``: per measure in M_L the pairs
    [S_m(nichts, σ), L_m(σ)] in the order of the budget arm's seeds."""
    has = _has_block(blk)
    pair = _same_seeds(bundle, rd.cap, rd.budget)
    per_seed: dict = {}
    below, below_with_block, at_least = True, True, []
    for m in m_l:
        s = _damage(blk, m, "none").mean(axis=1)
        k1, k2 = _seed_means(_kl(bundle, rd.cap, rd.kl, m)), _seed_means(_kl(bundle, rd.budget, rd.kl, m))
        known = pair and k1 is not None and k2 is not None and k1.shape == s.shape == k2.shape
        gap = k1 - k2 if known else np.full(s.shape, np.nan)
        per_seed[m] = [[float(a), float(b)] for a, b in zip(s, gap)]
        below = below and stats.every_seed(s, "<", 0.5 * gap) is True
        if has.any():
            below_with_block = below_with_block and stats.every_seed(s[has], "<", 0.5 * gap[has]) is True
            if stats.every_seed(s[has], ">=", 0.5 * gap[has]) is True:
                at_least.append(m)
    return {"M_L": list(m_l), "per_seed": per_seed, "below_half_gap": bool(below),
            "below_half_gap_with_block": bool(below_with_block), "at_least_half_gap": at_least}


def reading_states(fam: Family, rd: Reading, bundle: dict, m_l_main: list[str] | None = None) -> dict:
    """States of the reading's conditions (section 5) once the family is closed.  ``m_l_main``:
    M_L of the main analysis, which a reading without E2 (the dense set by window or by threshold)
    uses for the removal damage against the gap in E1 and E4 (:func:`_removal_against_gap`).  In a
    reading with E2 the details of the gap hold M* (``M_star``, empty unless E2 is met) and M_L
    (``M_L``, the measures whose gap is shown, whatever the state of E2; wave 3e A.2).

    In a reading with E3 or Kapazität the details name the carrying ranks (``carrying_ranks``), r*
    (``r_star``, None if unknown or if no rank carries), whether a rank carries but r* is unknown
    (``r_star_unknown``) and why (``r_star_unknown_reason``: "smaller_rank" if a smaller rank
    neither ran and is evaluable nor was cut, "not_trained_out" if the budget arm is not trained
    out or that is unknown; None otherwise).  With the budget arm not trained out (or that unknown)
    no rank carries (section 4): ``carrying_ranks`` is empty, and the ranks that carry by the tests
    are listed under ``carrying_ranks_withdrawn_not_trained_out``, next to the withdrawn
    refutations and fulfilments (``refutations_withdrawn_not_trained_out``,
    ``fulfilments_withdrawn_not_trained_out``)."""
    tag = rd.label + ":"
    design = bundle["design"]
    rule = _rule(bundle)
    mode = rule["seed_criterion"]
    # section 13, "Kleinster relevanter Effekt": with sesoi "wortlaut" the row "erfüllt" of E2 and
    # of Kapazität drops "l_m ≥ 0,10" and "d_m(r) ≥ 0,10"; the rows "widerlegt" are unchanged and
    # are read, as always, only when "erfüllt" does not hold
    sesoi_on = rule["sesoi"] == "an"
    out: dict = {"label": rd.label, "states": {}, "details": {}}
    blk = _block(bundle, rd)
    has_block = None if blk is None else _has_block(blk)     # [S]
    # True, False, or None when it is unknown (section 4, "Fehlende Werte"); only True lets the
    # budget arm refute anything
    trained = trained_out(bundle, rd.budget, rd.cap, rd.other_start)
    out["details"]["budget_arm_trained_out"] = trained

    # ---- E2 gap (first: E1 and E4 read its M_L; the states keep the order of the conditions)
    m_star: list[str] = []
    # M_L (wave 3e A.2): the measures whose gap is shown by the test that E2 applies to the gap,
    # "L_m > 0 belegt" (in every seed) and the seed criterion of KL_m(cap arm, σ) against
    # KL_m(budget arm, σ) in the rule's reading, without E2's further conditions (SESOI, the lock,
    # the evaluation documents); the removal damage of E1 and E4 is measured against these gaps
    m_l: list[str] = []
    gap_state = gap_details = None
    if "gap" in rd.conditions:
        # the lock "Für kein Maß ist L_m < 0 belegt"; with negative_gap_lock "jeder_seed" (section
        # 13) a measure locks only if L_m < 0 also holds in every seed as a point estimate
        if rule["negative_gap_lock"] == "belegt":
            negative = [m for m in MEASURES if fam.belegt(f"{tag}L_{m}", "<")]
        else:
            negative = [m for m in MEASURES if fam.shown(f"{tag}L_{m}", "<")]
        for m in MEASURES:
            k1, k2 = _seed_means(_kl(bundle, rd.cap, rd.kl, m)), _seed_means(_kl(bundle, rd.budget, rd.kl, m))
            if k1 is None or k2 is None or f"{tag}L_{m}" not in fam.tests:
                continue
            if not (fam.shown(f"{tag}L_{m}", ">") and _criterion(k1, k2, rd.one_seed_ok, mode)):
                continue
            m_l.append(m)
            relevant = not sesoi_on or bool(fam.value(f"{tag}l_{m}") >= SESOI
                                            and fam.tests[f"{tag}l_{m}"].every_seed(">="))
            if relevant:
                m_star.append(m)
        # "Budget genutzt" on the held-out stream (``active_ratio_stream``), and the budget arm's
        # active neurons on the evaluation documents (primary window, ``active_ratio_eval``) against
        # those of its cap arm: at most 105 % for "erfüllt", at least 95 % for "widerlegt".  Each is
        # unknown (None) without one known value per seed and side (prepare leaves that number out
        # then), whatever the other numbers of the parity (section 4, "Fehlende Werte")
        b = (bundle.get("chain") or {}).get("budget", {}).get(rd.budget) or {}
        stream, on_eval = b.get("active_ratio_stream"), b.get("active_ratio_eval")
        uses_budget = None if stream is None else bool(np.all(stream >= BUDGET_USED))
        eval_ok = None if on_eval is None else bool(np.all(on_eval <= CHAIN_LIMITS["active_ratio_eval_note"]))
        eval_used = None if on_eval is None else bool(np.all(on_eval >= BUDGET_USED))
        small = all(fam.shown(f"{tag}l_{m}", "<") for m in MEASURES)
        if m_star and not negative and eval_ok is True:
            gap_state = PASS
        elif small and trained is True and uses_budget is True and eval_used is True and not negative:
            gap_state = FAIL
        else:
            gap_state = UNCLEAR
        if gap_state != PASS:
            m_star = []
        gap_details = {"M_star": list(m_star), "M_L": list(m_l), "negative_gap_established": negative,
                       "budget_arm_uses_budget": uses_budget, "eval_ratio_ok": eval_ok, "eval_budget_used": eval_used}

    # ---- the removal damage against the gap (E1 "widerlegt", E4 "verzichtbar" and M_D), against
    # the gaps of M_L whatever the state of E2 (wave 3e A.2); M_L of the main analysis in a reading
    # without E2
    half = None
    if blk is not None and {"dauerfeuer", "few_components"} & set(rd.conditions):
        half = _removal_against_gap(bundle, rd, blk, m_l if "gap" in rd.conditions else list(m_l_main or []))
        out["details"]["removal_against_gap"] = half

    # ---- E1 Dauerfeuer
    if "dauerfeuer" in rd.conditions:
        if blk is None:
            out["states"]["dauerfeuer"] = UNCLEAR
        else:
            by_credit = [s for s in SIDES if fam.shown(f"{tag}DC_{s}", ">")]
            by_damage = [m for m in MEASURES if fam.shown(f"{tag}SK_{m}", ">")]
            small = (all(fam.shown(f"{tag}DC_{s}", "<") for s in SIDES)
                     and all(fam.shown(f"{tag}SK_{m}", "<") for m in MEASURES) and half["below_half_gap"])
            if not has_block.any() or small:
                state = FAIL
            elif has_block.all() and (by_credit or by_damage):
                state = PASS
            else:
                state = UNCLEAR
            out["states"]["dauerfeuer"] = state
            out["details"]["dauerfeuer"] = {"n_dense": [[int(v) if float(v).is_integer() else float(v) for v in row]
                                                        for row in blk["n_dense"]],
                                            "dense_in_every_seed": bool(has_block.all()),
                                            "dense_in_no_seed": bool(not has_block.any()),
                                            "by_credit": by_credit, "by_damage": by_damage}

    if gap_state is not None:
        out["states"]["gap"] = gap_state
        out["details"]["gap"] = gap_details

    # ---- E3 recovery and capacity (need E2 met)
    wants_rec, wants_cap = "recovery" in rd.conditions, "beats_capacity" in rd.conditions
    if wants_rec or wants_cap:
        path_ok = {r: usable(bundle, design["path"].get(r), rd.cap, rd.kl) for r in RANKS}
        ctrl_ok = {r: usable(bundle, design["capacity"].get(r), rd.cap, rd.kl) for r in RANKS}
        majority, below, beats, cannot, lead_small = {}, {}, {}, {}, {}
        for r in RANKS:
            if not (m_star and path_ok[r]):
                continue
            flags = []
            for m in m_star:
                k1, k2 = _seed_means(_kl(bundle, rd.cap, rd.kl, m)), _seed_means(_kl(bundle, rd.budget, rd.kl, m))
                ka = _seed_means(_kl(bundle, design["path"][r], rd.kl, m))
                flags.append(fam.shown(f"{tag}R_{m}_r{r}", ">") and _criterion(0.5 * (k1 + k2), ka, rd.one_seed_ok, mode))
            majority[r] = all(flags)
            below[r] = all(fam.belegt(f"{tag}R_{m}_r{r}", "<") for m in m_star)
            if ctrl_ok[r]:
                flags = []
                for m in m_star:
                    kc = _seed_means(_kl(bundle, design["capacity"][r], rd.kl, m))
                    ka = _seed_means(_kl(bundle, design["path"][r], rd.kl, m))
                    t = fam.tests.get(f"{tag}d_{m}_r{r}")
                    relevant = not sesoi_on or (t is not None and bool(t.est.value >= SESOI and t.every_seed(">=")))
                    flags.append(fam.shown(f"{tag}D_{m}_r{r}", ">") and _criterion(kc, ka, rd.one_seed_ok, mode)
                                 and relevant)
                beats[r] = all(flags)
                cannot[r] = below[r] or all(fam.belegt(f"{tag}d_{m}_r{r}", "<") for m in m_star)
                # own seed clause of the row: in no seed does the lead reach half of the gap
                lead_small[r] = all(f"{tag}d_{m}_r{r}" in fam.tests
                                    and fam.tests[f"{tag}d_{m}_r{r}"].every_seed("<", null=MAJORITY) for m in m_star)
            out["details"].setdefault("ranks", {})[r] = {"recovers_majority": majority[r], "recovery_below_half": below[r],
                                                         "beats_control": beats.get(r), "cannot_carry": cannot.get(r),
                                                         "lead_below_half_gap_in_every_seed": lead_small.get(r)}
        carrying = [r for r in RANKS if majority.get(r) and beats.get(r)]
        # "r* ist der kleinste tragende Rang. Er steht nur fest, wenn A2 austrainiert ist (Abschnitt
        # 4) und jeder kleinere Rang gelaufen und auswertbar ist ... oder nach Abschnitt 12 gekürzt
        # wurde. Sonst ist r* unbekannt, und der Teil „Pfad“ der Bedingung Unterraum ist unklar."
        # Auswertbar: path arm and control count in this reading (ran with its KL, cap holds,
        # trained out).  A budget arm that is not trained out is handled below, with the states.
        cut = cut_ranks(bundle)
        r_star = None
        if carrying and all((path_ok[r] and ctrl_ok[r]) or r in cut for r in RANKS if r < min(carrying)):
            r_star = min(carrying)
        need_paths = all(path_ok[r] for r in REQUIRED_RANKS)
        need_ctrls = need_paths and all(ctrl_ok[r] for r in REQUIRED_RANKS)
        # own seed clause of "E3 widerlegt": every seed, for the arm of the largest rank that ran
        top = max(majority) if majority else None
        top_below = top is not None and all(f"{tag}R_{m}_r{top}" in fam.tests
                                            and fam.tests[f"{tag}R_{m}_r{top}"].every_seed("<") for m in m_star)
        if not m_star:
            rec = NA
        elif any(majority.values()):
            rec = PASS
        elif need_paths and all(below.values()) and top_below:
            rec = FAIL
        else:
            rec = UNCLEAR
        if not m_star or rec == FAIL:
            capa = NA
        elif carrying:                  # "erfüllt: Mindestens ein Rang trägt." (r* may be unknown)
            capa = PASS
        elif need_ctrls and cannot and all(cannot.values()) and all(lead_small.values()):
            capa = FAIL
        else:
            capa = UNCLEAR
        if wants_rec:
            out["states"]["recovery"] = rec
        if wants_cap:
            out["states"]["beats_capacity"] = capa
        out["details"]["r_star"] = r_star
        out["details"]["r_star_unknown"] = bool(carrying) and r_star is None
        out["details"]["r_star_unknown_reason"] = "smaller_rank" if bool(carrying) and r_star is None else None
        out["details"]["carrying_ranks"] = carrying
        out["details"]["ranks_cut"] = sorted(cut)
        out["details"]["ranks_usable"] = {r: {"path": path_ok[r], "control": ctrl_ok[r]} for r in RANKS}

    # ---- E4 few components
    if "few_components" in rd.conditions:
        if blk is None:
            out["states"]["few_components"] = UNCLEAR
        else:
            # "Zu M_D gehört außerdem jedes Maß in M_L, für das in jedem Seed mit dichtem Block
            # S_m(nichts, σ) ≥ 0,5 · L_m(σ) gilt" (wave 3b R.3, M_L by wave 3e A.2); in the order of
            # MEASURES
            m_d = [m for m in MEASURES if (fam.belegt(f"{tag}S_{m}", ">") and not fam.belegt(f"{tag}SK_{m}", "<"))
                   or m in half["at_least_half_gap"]]
            dispensable = all(fam.shown(f"{tag}SK_{m}", "<") for m in MEASURES) and half["below_half_gap_with_block"]
            irreplaceable = bool(m_d) and all(fam.shown(f"{tag}rho8_{m}", ">", has_block) for m in m_d)
            replaceable = bool(m_d) and all(fam.shown(f"{tag}rho8_{m}", "<", has_block) for m in m_d)
            c_seed = component_counts(blk, m_d)
            det = {"M_D": m_d, "dispensable": dispensable, "irreplaceable": irreplaceable,
                   "replaceable": replaceable, "c_per_seed": c_seed}
            specific = None
            if rd.neighbors:
                det["neighbors"] = neighbor_specificity(bundle, blk, c_seed)
                specific = det["neighbors"]["specific"]
            if dispensable or irreplaceable:
                state = FAIL
            elif has_block.all() and replaceable and (specific is True or not rd.neighbors):
                state = PASS
            else:
                state = UNCLEAR
            out["states"]["few_components"] = state
            out["details"]["few_components"] = det
    if trained is not True:
        # section 4: "Ist A2 nicht austrainiert, sind E1, E2, E4 und der Teil „Block“ von Unterraum
        # nicht widerlegt ... Ein schlechter trainiertes A2 macht die Lücke kleiner und R_m und d_m
        # damit größer: Eine Widerlegung von E3 und Kapazität gilt dann erst recht, ein Erfüllen
        # nicht. Ist A2 nicht austrainiert oder ist das unbekannt, können E3 und Kapazität deshalb
        # nicht erfüllt sein (ein „erfüllt“ wird unklar), und r* ist unbekannt."  The same for the
        # budget arm of a variant's reading ("Fehlende Werte": an unknown premise is not given).
        withdrawn = [c for c, s in out["states"].items() if s == FAIL and c in WITHDRAWN_IF_NOT_TRAINED_OUT]
        not_met = [c for c, s in out["states"].items() if s == PASS and c in FULFILMENTS_WITHDRAWN_IF_NOT_TRAINED_OUT]
        out["states"] = {c: (UNCLEAR if c in withdrawn or c in not_met else s) for c, s in out["states"].items()}
        out["details"]["refutations_withdrawn_not_trained_out"] = withdrawn
        out["details"]["fulfilments_withdrawn_not_trained_out"] = not_met
        if "carrying_ranks" in out["details"]:
            # Kapazität "erfüllt: Mindestens ein Rang trägt" cannot hold, so no rank carries: the
            # ranks that carry by the tests are withdrawn, and r* is unknown for that reason
            # (whatever the smaller ranks) if one of them would have carried
            carrying = out["details"]["carrying_ranks"]
            out["details"]["carrying_ranks_withdrawn_not_trained_out"] = carrying
            out["details"]["carrying_ranks"] = []
            out["details"]["r_star"] = None
            out["details"]["r_star_unknown"] = bool(carrying)
            out["details"]["r_star_unknown_reason"] = "not_trained_out" if carrying else None
    return out


def component_counts(blk: dict, m_d: list[str]) -> list[int | None]:
    """c(seed): the smallest replacement stage (0 = mean, 1, 2, 4, 8) that leaves at most 10 %
    of the removal damage for every measure in M_D; None if there is none (or no block).  None
    also when a stage up to the one that would be found has no finite mean damage, or the removal
    damage has none (section 4, "Fehlende Werte": an unknown stage cannot be skipped)."""
    has = _has_block(blk)
    out: list[int | None] = []
    for s in range(has.size):
        found = None
        if m_d and has[s]:
            none = {m: float(_damage(blk, m, "none")[s].mean()) for m in m_d}
            for j in RANKS:
                at = {m: float(_damage(blk, m, STAGE_OF_RANK[j])[s].mean()) for m in m_d}
                if not all(np.isfinite(at[m]) and np.isfinite(none[m]) for m in m_d):
                    break
                if all(at[m] <= SESOI * none[m] for m in m_d):
                    found = j
                    break
        out.append(found)
    return out


def neighbor_specificity(bundle: dict, blk: dict, c_seed: list[int | None]) -> dict:
    """Section 6, "Nachbarn": is being replaceable specific to the dense neurons?

    Every comparison of a draw ``j`` is made over its covered query heads ``V_j`` (a head is
    covered when every dense block it reads has a set in the draw), with ``Hq`` query heads,
    ``D^nb_h`` = ``ka_damage_head`` (KA of head h with the draw's sets removed, at a stage,
    minus intact) and ``D_h`` = ``ka_dense_head`` (the same for the dense blocks):

        removal_j  = sum_{h in V_j} D^nb_h(none) / Hq,   residual_j = sum_{h in V_j} D^nb_h(c) / Hq
        dense_j    = sum_{h in V_j} D_h(none) / Hq
        rho_j      = residual_j / removal_j,             rho_D,j = sum_{V_j} D_h(c) / sum_{V_j} D_h(none)

    (every sum with the sign of its terms: section 6, "Gemessen wird beides als Summe der
    Änderungen der Attention-KL je Head über die gedeckten Heads, mit Vorzeichen, geteilt durch die
    Zahl aller Heads der Schicht"), with ``c`` = c(seed) and the noise floor ``floor`` = 0.1 % of
    KA(A2) (``NOISE_REL`` times the intact KA of the budget arm's block, mean over seeds and
    documents).  A draw counts if removal_j > floor and removal_j and residual_j are finite (its
    removal raises the attention KL by more than 0.1 % of KA(A2) and its residual at c is known),
    if the dense blocks' residual in the same heads is known (D_h(c) and D_h(none) finite on V_j),
    and if the dense blocks' removal raises the attention KL of the same heads, measured as the
    draw's, by more than the same floor: dense_j > floor and dense_j > 0 (section 6: "Auch das
    Entfernen der dichten Blöcke muss die Attention-KL in diesen Heads um mehr als 0,1 % von KA(A2)
    erhöhen, gemessen wie bei der Ziehung"; the second inequality only matters for a floor <= 0,
    which a KL does not give, and keeps rho_D,j a ratio with a positive denominator).  A counting
    draw is "at most as large" iff rho_j <= rho_D,j.  Specific: over all seeds fewer than 5 %, and
    in no seed more than 10 %, of the counting draws are at most as large.  Only the seeds with a
    dense block take part.  Not testable when, over these seeds, fewer than half of the PLANNED
    draws (n_draws per seed) count or none counts in one of them, when c(seed) is undefined in one
    of them, when a per-head array is missing or not in the planned form (prepare set it aside),
    when the neighbour control of one of them is not used because the strong links of its
    evaluation differ from baselines.json (``links_differ``; prepare made its link-based quantities
    NaN) or when that is unknown (``links_differ`` not in its planned form), or when in one of them
    blocks without comparison set carry more than half of its dense credit (``uncovered_share``) or
    more than half of its damage S_KA(nichts) (``uncovered_damage_share``; condition (c), which
    the rule's ``uncovered_blocks`` "vorbehalt" drops, section 13, see :func:`caveats`), or either
    share is unknown (section 6: "Fehlt eine dieser Angaben für einen Seed mit Block, ist die
    Spezifität nicht prüfbar").  ``specific`` is None when this cannot be tested.  ``bundle``: as
    :func:`prepare` returns it.  With neighbour draws the result holds ``seeds``, the seeds of the
    budget arm in the order of every per-seed list of the result: ``links_differ`` (one bool per
    seed, whenever it is known), ``uncovered_share`` and ``uncovered_damage_share``; an entry of
    ``per_seed`` names its seed (``seed``) and its position in ``seeds`` (``seed_index``)."""
    nb = bundle.get("neighbors")
    out = {"specific": None, "testable": False, "reason": None}
    if nb is None:
        return {**out, "reason": "no neighbour draws"}
    # prepare put every per-seed array of the budget arm, its neighbour arrays included, into the order
    # of its seeds; naming them keeps a reader from taking a position for a seed
    seeds = list(bundle["arms"][bundle["design"]["budget"]]["seeds"])
    out["seeds"] = seeds
    differ = nb.get("links_differ")
    if differ is not None:
        out["links_differ"] = differ.tolist()
    with_block = [s for s, h in enumerate(_has_block(blk)) if h]
    if not with_block:
        return {**out, "reason": "no seed has a dense block"}
    if any(c_seed[s] is None for s in with_block):
        return {**out, "reason": "c(σ) is not defined in a seed with a dense block"}
    head, covered, dense = (nb.get(k) for k in ("ka_damage_head", "covered", "ka_dense_head"))
    missing = [k for k, v in (("ka_damage_head", head), ("covered", covered), ("ka_dense_head", dense)) if v is None]
    if missing:
        return {**out, "reason": "the neighbour draws per query head are missing or not in the planned form "
                                 f"({', '.join(missing)})"}
    planned = bundle["design"].get("n_draws", N_DRAWS)
    Hq = head.shape[3]
    ka = np.asarray(blk["kl_stage"]["KA"], dtype=np.float64)
    floor = NOISE_REL * ka[:, 0].mean()
    n_le = n_count = 0
    per_seed = []
    for s in with_block:
        k = STAGES.index(STAGE_OF_RANK[c_seed[s]]) - 1                 # index into STAGES[1:]
        v = covered[s]                                                   # [n, Hq]
        removal = np.where(v, head[s, :, 0, :], 0.0).sum(axis=-1) / Hq
        residual = np.where(v, head[s, :, k, :], 0.0).sum(axis=-1) / Hq
        d_none, d_c = dense[s, 0][None, :], dense[s, k][None, :]       # [1, Hq]
        dense_known = (np.isfinite(d_none) | ~v).all(axis=-1) & (np.isfinite(d_c) | ~v).all(axis=-1)
        den_d = np.where(v, d_none, 0.0).sum(axis=-1)
        num_d = np.where(v, d_c, 0.0).sum(axis=-1)
        dense_above = (den_d / Hq > floor) & (den_d > 0)                 # the dense side above the same floor
        counts = np.isfinite(removal) & np.isfinite(residual) & (removal > floor) & dense_known & dense_above
        with np.errstate(divide="ignore", invalid="ignore"):
            rho, rho_d = residual / removal, num_d / den_d
        le = counts & (rho <= rho_d)
        per_seed.append({"seed_index": s, "seed": seeds[s], "counting": int(counts.sum()),
                         "at_most_block": int(le.sum()),
                         "share": float(le.sum() / counts.sum()) if counts.any() else float("nan"),
                         "rho_dense_mean": float(rho_d[counts].mean()) if counts.any() else float("nan")})
        n_le, n_count = n_le + int(le.sum()), n_count + int(counts.sum())
    n_planned = planned * len(with_block)
    out.update(per_seed=per_seed, n_draws=int(n_planned), n_draws_stored=int(head.shape[1] * len(with_block)),
               n_counting=n_count)
    # the neighbour sets of a seed were drawn to match the credit of its strong links: "Fehlt eine dieser
    # Angaben für einen Seed mit Block, ist die Spezifität nicht prüfbar"
    if differ is None:
        return {**out, "reason": "whether the neighbour control of every seed with a dense block may be used is "
                                 "unknown (links_differ is not in the planned form)"}
    if differ[with_block].any():
        return {**out, "reason": "the neighbour control of a seed with a dense block is not used: the strong links of "
                                 "its evaluation are not those of baselines.json"}
    uncovered, damage_share = nb.get("uncovered_share"), nb.get("uncovered_damage_share")
    if uncovered is None or not np.isfinite(uncovered[with_block]).all():
        # "Fehlt eine dieser Angaben für einen Seed mit Block, ist die Spezifität nicht prüfbar."
        return {**out, "reason": "the share of the dense credit without comparison set is missing"}
    out["uncovered_share"] = uncovered.tolist()
    if damage_share is None or not np.isfinite(damage_share[with_block]).all():
        return {**out, "reason": "the share of the damage without comparison set is missing"}
    out["uncovered_damage_share"] = damage_share.tolist()
    if n_count < 0.5 * n_planned:
        return {**out, "reason": "fewer than half of the planned draws count"}
    if any(p["counting"] == 0 for p in per_seed):       # "... oder in einem dieser Seeds keine"
        return {**out, "reason": "no draw counts in some seed"}
    # condition (c); with uncovered_blocks "vorbehalt" (section 13: "Bedingung (c) unter Nachbarn
    # entfällt, fehlende Angaben machen die Spezifität weiter unprüfbar") the shares stand as a caveat
    if _rule(bundle)["uncovered_blocks"] == "nicht_erfuellt":
        if np.any(uncovered[with_block] > 0.5):
            return {**out, "reason": "blocks with more than half of the dense credit have no comparison set"}
        if np.any(damage_share[with_block] > 0.5):
            return {**out, "reason": "blocks without comparison set carry more than half of the damage S_KA(nichts)"}
    pooled = n_le / n_count
    worst = max(p["share"] for p in per_seed)
    return {**out, "testable": True, "pooled_share": float(pooled), "worst_seed_share": float(worst),
            "specific": bool(pooled < NEIGHBOR_POOLED and worst <= NEIGHBOR_SEED)}


# --------------------------------------------------------------------------- subspace (function across seeds)
def f_value(sums: dict | None, W: np.ndarray | None = None) -> dict:
    """F = sum xy / sqrt(sum xx * sum yy) from per-document sums, with a 95 % bootstrap interval
    over the documents.  Without a defined value in every replicate there is no interval.  Sums
    that are missing, of unequal length or not finite give no F (NaN)."""
    nan = {"value": float("nan"), "lo": float("nan"), "hi": float("nan")}
    if not isinstance(sums, dict) or any(k not in sums for k in _SUMS):
        return nan
    try:
        xy, xx, yy = (np.asarray(sums[k], dtype=np.float64) for k in _SUMS)
    except (TypeError, ValueError):          # not numbers
        return nan
    if xy.ndim != 1 or xx.shape != xy.shape or yy.shape != xy.shape or not all(np.isfinite(a).all() for a in (xy, xx, yy)):
        return nan
    den = xx.sum() * yy.sum()
    value = float(xy.sum() / np.sqrt(den)) if den > 0 else float("nan")
    lo = hi = float("nan")
    if W is not None and den > 0 and W.shape[1] == xy.size:
        with np.errstate(divide="ignore", invalid="ignore"):
            boot = (W @ xy) / np.sqrt((W @ xx) * (W @ yy))
        if np.isfinite(boot).all():
            lo, hi = (float(v) for v in np.percentile(boot, [2.5, 97.5]))
    return {"value": value, "lo": lo, "hi": hi}


def _size_ratio(draws: list | None) -> dict:
    """How large the neighbours' logit contribution is next to the block's over the same heads
    (descriptive, next to F; section 6, "Nachbarn"): per neighbour draw of a seed pair, Σ⟨x,x⟩ of
    the neighbours over Σ⟨x,x⟩ of the block, each summed over the documents of the draw's sums
    (which are summed over its heads, as F uses them), and the same for ⟨y,y⟩; ``xx`` and ``yy``
    are the medians (``np.median``) over the pair's draws.  None where not computable: a value
    needs every one of the pair's draws known (the planned n_nb_f, :func:`_prepare_subspace`) with
    a positive sum of the block."""
    out: dict = {"xx": None, "yy": None}
    if draws is None:
        return out
    for key in ("xx", "yy"):
        ratios = []
        for v in draws:
            den = None if v is None else float(np.sum(v["block"][key]))
            if den is None or not den > 0:
                break
            ratios.append(float(np.sum(v["nb"][key])) / den)
        else:
            out[key] = float(np.median(ratios)) if ratios else None
    return out


def subspace_state(bundle: dict, r_star: int | None, seeds_with_block: list[int], boot_seed: int = 0,
                   block_arm_trained_out: bool | None = True) -> dict:
    """The condition "the seeds find the same function" (section 5, Unterraum).  A budget arm
    that is not trained out (or of which that is unknown) cannot refute it through its block.
    Without r* (none carries, or r* is unknown, also because A2 is not trained out) the part
    "Pfad" is unclear.

    ``neighbors`` of the result: per seed pair with neighbour values in the bundle ``{"draws":
    [{"nb": F, "block": F} or None, ...] or None, "size_ratio": {"xx": .., "yy": ..}}``, the F of
    each draw (see below) and the size of the neighbours next to the block
    (:func:`_size_ratio`).

    For the block, "every seed pair" means the pairs in which both seeds have a dense block, in
    both rows (met and refuted), and the block needs a dense block in at least two seeds.  For
    the path every pair counts.

    "F des Blocks liegt in jedem Seed-Paar über allen Werten der Nachbarn desselben Paars,
    jeweils über dieselben Heads gerechnet": each of the n_nb_f neighbour draws of a pair holds
    F of the neighbours and F of the block over the heads covered in that draw in both seeds;
    the block lies above the neighbours in the pair iff every draw has both values finite and
    F(block) > F(neighbours).  A draw without a value (unknown, or one F not defined there) or
    a pair without the planned draws leaves "above" not shown.

    With the rule's ``block_path`` "bedingung" (section 13, "Block und Pfad") a met condition
    also needs r* and, in every seed of ``seeds_with_block``, F between the block and the path of
    r* (``block_vs_path``, point estimate) of at least ``F_BLOCK_PATH``; otherwise it is unclear.
    ``block_path_met`` of the result says whether that holds (only with this switch)."""
    sub = bundle.get("subspace")
    out: dict = {"state": UNCLEAR, "block": {}, "path": {}, "neighbors": {}, "block_full": {}, "path_full": {}}
    if not sub:
        return {**out, "reason": "no subspace comparison"}
    seeds = list(bundle["seeds"])
    pairs = [f"{a}-{b}" for i, a in enumerate(seeds) for b in seeds[i + 1:]]
    block_pairs = [f"{a}-{b}" for i, a in enumerate(seeds) for b in seeds[i + 1:]
                   if a in seeds_with_block and b in seeds_with_block]
    # "F hat ein Bootstrap-Intervall über die 48 Dokumente (stats.bootstrap_weights(48, 10 000,
    # seed=0))": sums of any other length were set aside by prepare() (F not computable there)
    n_sub = bundle["design"].get("n_docs_subspace", N_DOCS_SUBSPACE)
    weights: list[np.ndarray] = []

    def f(sums: dict | None) -> dict:
        if not weights:
            weights.append(stats.bootstrap_weights(n_sub, F_BOOT_REPS, seed=boot_seed))
        return f_value(sums, weights[0])

    for p in pairs:
        if p in sub.get("block", {}):
            out["block"][p] = f(sub["block"][p])
        if p in sub.get("block_full", {}):
            out["block_full"][p] = f_value(sub["block_full"][p])
        if p in sub.get("neighbors", {}):
            # draws None: not the planned n_nb_f values, so "über allen Werten der Nachbarn" is
            # unknown; an entry None: that draw is unknown
            values = sub["neighbors"][p]
            out["neighbors"][p] = {
                "draws": None if values is None else [
                    None if v is None else {part: f_value(v[part])["value"] for part in ("nb", "block")} for v in values],
                "size_ratio": _size_ratio(values)}
        if r_star is not None and p in sub.get("path", {}).get(r_star, {}):
            out["path"][p] = f(sub["path"][r_star][p])
        if r_star is not None and p in sub.get("path_full", {}).get(r_star, {}):
            out["path_full"][p] = f_value(sub["path_full"][r_star][p])

    def all_pairs(part: str, test, which: list[str]) -> bool:
        return bool(which) and all(p in out[part] and test(out[part][p]) for p in which)

    block_ok = len(seeds_with_block) >= 2            # precondition of the block
    block_same = block_ok and all_pairs("block", lambda v: v["lo"] >= F_SAME, block_pairs)
    path_same = r_star is not None and all_pairs("path", lambda v: v["lo"] >= F_SAME, pairs)
    def above(draws: list | None) -> bool:
        return bool(draws) and all(d is not None and np.isfinite(d["block"]) and np.isfinite(d["nb"])
                                   and d["block"] > d["nb"] for d in draws)

    above_neighbors = block_ok and bool(block_pairs) and all(
        p in out["block"] and above((out["neighbors"].get(p) or {}).get("draws")) for p in block_pairs)
    block_other = (block_arm_trained_out is True and block_ok
                   and all_pairs("block", lambda v: v["hi"] <= F_OTHER, block_pairs)
                   and all_pairs("block_full", lambda v: v["value"] >= F_SAME, pairs))
    path_other = (r_star is not None and all_pairs("path", lambda v: v["hi"] <= F_OTHER, pairs)
                  and all_pairs("path_full", lambda v: v["value"] >= F_SAME, pairs))
    if block_other or path_other:
        state = FAIL
    elif block_same and path_same and above_neighbors:
        state = PASS
    else:
        state = UNCLEAR
    out.update(state=state, block_same=block_same, path_same=path_same, block_above_neighbors=above_neighbors,
               block_other=block_other, path_other=path_other, r_star=r_star)
    if r_star is not None:
        out["block_vs_path"] = {str(s): f_value(v)["value"] for s, v in sub.get("block_vs_path", {}).get(r_star, {}).items()}
    if _rule(bundle)["block_path"] == "bedingung":
        # section 13, "Block und Pfad": "Unterraum ist nur erfüllt, wenn F zwischen dem Block und dem
        # Pfad des Arms mit Rang r* in jedem Seed mit Block als Punktschätzung bei mindestens 0,5
        # liegt; sonst, und wenn r* unbekannt ist, ist Unterraum unklar."
        values = [(out.get("block_vs_path") or {}).get(str(s), float("nan")) for s in seeds_with_block]
        out["block_path_met"] = bool(r_star is not None and all(np.isfinite(v) and v >= F_BLOCK_PATH for v in values))
        if state == PASS and not out["block_path_met"]:
            out["state"] = UNCLEAR
    return out


# --------------------------------------------------------------------------- E5 readability
def _link_change(bundle: dict, arm: str, ref: str, quantity: str, Wm: np.ndarray) -> stats.Estimate:
    """Relative change of the lower median over links (per seed, then mean over seeds) of ``arm``
    against ``ref``, on the links where the quantity is defined in both arms.  Not computable
    unless both arms have aligned links of the quantity for every seed of the arm (section 4,
    "Fehlende Werte")."""
    la, lr = bundle.get("links", {}).get(arm), bundle.get("links", {}).get(ref)
    seeds = sorted(_arm(bundle, arm)["seeds"]) if _arm(bundle, arm) is not None else None
    if not la or not lr or sorted(la) != sorted(lr) or sorted(la) != seeds:
        return stats.not_computable(null=SESOI)
    pa, pr, ba, br = [], [], [], []
    for seed in seeds:
        a, b = la[seed], lr[seed]
        if a is None or b is None or a.get(quantity) is None or b.get(quantity) is None:
            return stats.not_computable(null=SESOI)
        va, vr, doc = a[quantity], b[quantity], a["doc"]
        if va.shape != vr.shape or not np.array_equal(doc, b["doc"]):
            return stats.not_computable(null=SESOI)      # the links of the two arms are not aligned
        both = np.isfinite(va) & np.isfinite(vr)
        point_a, boot_a = stats.boot_median_over_links(va[both], doc[both], Wm)
        point_r, boot_r = stats.boot_median_over_links(vr[both], doc[both], Wm)
        pa.append(point_a), pr.append(point_r), ba.append(boot_a), br.append(boot_r)
    a, r = float(np.mean(pa)), float(np.mean(pr))
    if not np.isfinite(a) or not np.isfinite(r) or r == 0:
        return stats.not_computable(null=SESOI)
    with np.errstate(divide="ignore", invalid="ignore"):
        boot = (np.mean(ba, axis=0) - np.mean(br, axis=0)) / np.mean(br, axis=0)
    return stats.estimate((a - r) / r, boot, null=SESOI)


def add_readability_tests(fam: Family, bundle: dict, Wm: np.ndarray) -> None:
    """E5 for every path arm that ran.  Only an arm that counts in the main reading (cap holds,
    trained out) is computed; the tests of one that counts as not run, or whose change cannot be
    computed, stay in the family as not computable (section 4, "p-Wert")."""
    design = bundle["design"]
    for r in RANKS:
        arm = design["path"].get(r)
        if _arm(bundle, arm) is None:
            continue
        ok = usable(bundle, arm, design["cap"])
        for q in ("cancellation", "n80"):
            est = _link_change(bundle, arm, design["cap"], q, Wm) if ok else stats.not_computable(null=SESOI)
            fam.add(f"E5:{q}_r{r}", est, np.array([est.value]))


def readability(fam: Family) -> dict:
    """E5 per rank: "schlechter lesbar" if an increase above 10 % is established for one of the
    two quantities (whether or not the other can be computed), "nicht schlechter lesbar" if an
    increase below 10 % is established for both, otherwise "offen"."""
    out = {}
    for r in RANKS:
        keys = [f"E5:{q}_r{r}" for q in ("cancellation", "n80")]
        if not any(k in fam.tests for k in keys):
            continue
        worse = any(fam.belegt(k, ">") for k in keys)
        not_worse = all(fam.belegt(k, "<") for k in keys)
        out[r] = "schlechter lesbar" if worse else "nicht schlechter lesbar" if not_worse else "offen"
    return out


# --------------------------------------------------------------------------- measuring chain
def _completeness(bundle: dict) -> list[str]:
    """What keeps "Vollständigkeit: A1 und A2 sind gelaufen" from passing (empty if it passes):
    each of the two arms ran with the design's seeds, with both measures of every reading that
    is used (section 4, "Fehlende Werte": "für jeden Seed des Arms, für beide Maße und jede
    benutzte Lesart"), and the bundle has the design's number of seeds where the design states it."""
    d, seeds = bundle["design"], list(bundle["seeds"])
    missing = []
    if d.get("n_seeds") is not None and d["n_seeds"] != len(seeds):
        missing.append(f"the design has {d['n_seeds']} seeds, the bundle {len(seeds)}")
    for a in (d["cap"], d["budget"]):
        arm = _arm(bundle, a)
        if arm is None:
            missing.append(f"{a} did not run")
            continue
        if list(arm["seeds"]) != seeds:
            missing.append(f"{a} ran with the seeds {list(arm['seeds'])}, not {seeds}")
        missing += [f"{a}: KL {m}, reading {rd}" for rd in READINGS for m in MEASURES if _kl(bundle, a, rd, m) is None]
    return missing


def _plain(x):
    """A validated number or array for the report."""
    return float(x) if isinstance(x, np.ndarray) and x.ndim == 0 else x.tolist() if isinstance(x, np.ndarray) else x


def chain_states(bundle: dict) -> tuple[dict[str, str], dict]:
    """The checks of section 6, "Messkette".  A check without its numbers is ``na`` (the rule
    treats it as not passed); so is a check whose numbers are not in the planned form (one finite
    value per seed of the arm and side where the row says "in jedem Seed", one finite number
    otherwise; section 4, "Fehlende Werte").  Expected in ``bundle["chain"]``::

        adapter_rel_err   max(rel_err_attn_out, rel_err_hook) of ``AttentionAdapter.self_check``: the
                          rebuilt attention block against the library's output, and the logits with
                          the library's own output hooked back in against the native logits
        adapter_kl        kl_native_vs_rehooked of the same check: KN with the rebuilt block hooked in
        rel_err_logits, rel_err_logits_noise, kl_noise
                          optional, reported only: the largest relative logit deviation with the
                          rebuilt block and its yardstick (noise of the same size); no criterion
        data_ok           same configuration and tokens everywhere, no evaluation text in the pool
                          (True or False, Python or numpy; anything else is unknown)
        identity_kl       {m: KL of the exact-identity initialisation}
        scale             {"KN_mean_ablation": x, "KA_uniform": y}, one number or one per seed of A1
        noise_native      {m: KL between two passes of the native model}
        noise_arm         {arm: {m: [S]}} largest change of a document mean between two passes
        credit_arith      {arm: [S]} largest |sum of pairs - centred logit| / sum |C| over strong links
        cap               {arm: {"dense_credit": [S, 2], "frac_over": [S, 2]}}; with a NaN in a
                          seed the arm's cap check is unknown ("na" for the cap arm), unless a
                          known number already lies above its limit (:func:`cap_known_to_fail`,
                          read by the variant "Fenster" alone)
        budget            {arm: {"active_ratio_stream": [S, 2], "head_ratio_max": [S, 2], "active_ratio_eval": [S, 2]}}
                          each may be +inf (x / 0 for x > 0): a head fires over a budget of 0, or
                          the source arm has no active neuron on a side where the budget arm has;
                          the parity then does not hold (NaN and -inf are unknown).  Each of the
                          three is a quantity of its own: one that is unknown makes the parity
                          unknown and leaves the two others as they are
        calibration       {"passed": bool, "outside_factor3": bool}

    ``S`` is the number of seeds the arm ran with.  The adapter passes if both of its numbers are
    below their limits (2e-4 and 1e-6).  The details report the active-neuron ratio of A2 to A1
    per side, on the stream and on the evaluation documents, also where it is below 1 (section 6).
    """
    bundle = prepare(bundle)
    ch, design = bundle["chain"], bundle["design"]
    cap, budget, lin = design["cap"], design["budget"], design.get("linear")
    states: dict[str, str] = {}
    info: dict = {}

    def put(key: str, ok: bool | None, **details) -> None:
        states[key] = NA if ok is None else PASS if ok else FAIL
        info[key] = details

    missing = _completeness(bundle)
    put("completeness", not missing, missing=missing)
    k1 = {m: _kl(bundle, cap, "primary", m) for m in MEASURES}
    ref = {m: float(k1[m].mean()) for m in MEASURES} if all(v is not None for v in k1.values()) else None

    rel, kl = ch.get("adapter_rel_err"), ch.get("adapter_kl")
    put("adapter", None if rel is None or kl is None
        else bool(rel < CHAIN_LIMITS["adapter_rel_err"] and kl < CHAIN_LIMITS["adapter_kl"]),
        rel_err=rel, kl=kl, **{k: ch[k] for k in ("rel_err_logits", "rel_err_logits_noise", "kl_noise") if k in ch})
    put("data", ch.get("data_ok"))
    v = ch.get("identity_kl")
    put("known_answer_identity", None if v is None else all(v[m] < CHAIN_LIMITS["identity_kl"] for m in MEASURES), kl=v)

    klin = {m: _kl(bundle, lin, "primary", m) for m in MEASURES}
    if ref is None or any(x is None for x in klin.values()) or not _same_seeds(bundle, cap, lin):
        put("known_answer_linear", None)
    else:
        worst = {m: float(klin[m].mean(axis=1).max() / ref[m]) for m in MEASURES}
        put("known_answer_linear", all(w <= CHAIN_LIMITS["linear_rel"] for w in worst.values()), worst_relative=worst)

    v = ch.get("credit_arith") or {}
    if cap in v and budget in v:
        worst = float(np.max(np.concatenate([v[cap], v[budget]])))
        put("credit_arithmetic", worst <= CHAIN_LIMITS["credit_arith"], worst=worst)
    else:
        put("credit_arithmetic", None)

    v = ch.get("scale")
    if v is None or ref is None:
        put("scale", None)
    else:
        put("scale", bool(np.all(k1["KN"].mean(axis=1) < v["KN_mean_ablation"]) and np.all(k1["KA"].mean(axis=1) < v["KA_uniform"])),
            **{k: _plain(x) for k, x in v.items()})

    nat, arms_noise = ch.get("noise_native"), ch.get("noise_arm") or {}
    judged = [a for a in [cap, budget, *design["path"].values(), *design["capacity"].values()] if _arm(bundle, a) is not None]
    if nat is None or ref is None or any(a not in arms_noise for a in judged):
        put("noise_floor", None)
    else:
        rel = {a: {m: float(np.max(arms_noise[a][m]) / ref[m]) for m in MEASURES} for a in judged}
        ok = all(nat[m] < NOISE_REL * ref[m] for m in MEASURES) and all(x <= NOISE_REL for d in rel.values() for x in d.values())
        put("noise_floor", ok, native={m: float(nat[m] / ref[m]) for m in MEASURES}, arms=rel)

    put("cap_holds", cap_ok(bundle, cap))
    b = (ch.get("budget") or {}).get(budget) or {}
    put("budget_parity", parity_ok(bundle, budget),
        **{f"{k}_per_side": _per_side(b[k]) for k in ("active_ratio_stream", "active_ratio_eval") if k in b})
    cal = ch.get("calibration")
    put("calibration", None if cal is None else cal["passed"], **(cal or {}))
    return states, info


def _per_side(x) -> dict | list:
    """[S, 2] -> {"q": [S], "k": [S]} for the report."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 2 and x.shape[1] == len(SIDES):
        return {side: x[:, i].tolist() for i, side in enumerate(SIDES)}
    return x.tolist()


# --------------------------------------------------------------------------- everything together
def _main_reading(design: dict) -> Reading:
    return Reading("main", verdict.CONDITIONS[:5], design["cap"], design["budget"],
                   other_start=design.get("budget_dense_start"), neighbors=True)


def _variant_readings(bundle: dict) -> dict[str, list[Reading]]:
    d = bundle["design"]
    cap, budget, dense, c5, b5 = d["cap"], d["budget"], d.get("budget_dense_start"), d.get("alt_cap"), d.get("alt_budget")
    return {
        "cap5": [Reading("cap5", ("dauerfeuer", "gap", "few_components"), c5, b5, one_seed_ok=one_seed_pair(bundle))],
        "windows": [Reading("windows_shifted", ("gap", "recovery", "beats_capacity"), cap, budget, kl="shifted",
                            other_start=dense),
                    Reading("windows_late", ("gap",), cap, budget, kl="late", other_start=dense)],
        "dense_by_window": [Reading(f"dense_{b}", ("dauerfeuer", "few_components"), cap, budget, block=b,
                                    other_start=dense) for b in ("win512", "win1024", "stream")],
        "dense_by_threshold": [Reading(f"dense_{b}", ("dauerfeuer", "few_components"), cap, budget, block=b,
                                       other_start=dense) for b in ("thr10", "thr50")],
        "start": [Reading("start", ("dauerfeuer", "gap", "few_components"), cap, dense)],
    }


def known_not_to_count(bundle: dict, name: str | None, cap: str) -> bool:
    """Is it KNOWN that a path or control arm does not count for its rank (wave 3e A.1)?  True iff
    its cap check is known to fail (:func:`cap_known_to_fail`: :func:`cap_ok` False, or a known
    number above its limit while the number of another seed is unknown) or it is known not to be
    trained out (:func:`_objective_higher` True: its objective is above the cap arm's with the
    seed criterion met).  Either settles that the arm does not count, whatever else of it is
    unknown; an arm without results, without a known cap check (every known number within its
    limit, some unknown) or without a known answer to whether it is trained out is not known not
    to count (section 4, "Fehlende Werte": "Ein unbekannter Wert zählt nie für ein Bestehen oder
    ein Widerlegen")."""
    return cap_known_to_fail(bundle, name) or _objective_higher(bundle, name, cap) is True


def _windows_plan_known(bundle: dict) -> bool:
    """What the variant "Fenster" needs of the plan's path arms and controls (section 6, wave 3b
    R.6 as wave 3e A.1 amends it): "Die Variante Fenster liest zudem jeden Pfad- und Kontroll-Arm
    des Plans, denn an ihnen hängt, ob E3 und die Kapazität dort widerlegt sein können. Sie ist
    deshalb nur gelaufen, wenn die nie gekürzten unter ihnen (Abschnitt 12) im Plan stehen und
    jeder Arm, der in der Hauptanalyse für seinen Rang zählt, auch die verschobenen Fenster hat.
    Ein Arm, der den Deckel verfehlt, und einer, der nicht austrainiert ist, zählen hier wie dort
    für ihren Rang als nicht gelaufen; die Variante ist trotzdem gelaufen. Ist ein Arm nicht
    gelaufen oder ist unbekannt, ob er den Deckel hält oder ob er austrainiert ist, zählt er in
    der Hauptanalyse für seinen Rang als nicht gelaufen. Damit dabei kein Widerspruch der
    Variante verloren geht, ist sie dann nicht gelaufen, außer es steht schon fest, dass der Arm
    den Deckel verfehlt oder nicht austrainiert ist." (the text proposed for the lead, wave 3e
    A.4).  Without the last sentence missing data of an arm would remove a contradiction the
    windows could carry and turn "nicht entscheidbar" into "Ja" (review of wave 3b, rule R, spec
    concern 1).

    The path arms and controls of the plan are those of every rank that section 12 did not cut
    (:func:`cut_ranks`): a cut that section 12 does not allow takes no rank out of the plan
    (section 12: "Ein geplanter Arm oder Seed ohne Ergebnisse ist nicht gelaufen, nicht
    gekürzt"), whether the configuration still names its arms or not, so that the unknown rank
    cannot carry a refutation in the windows.  True iff, for every rank that is not cut, the path
    arm and the control are (1) named by the design and, with a plan, planned, and (2) each either
    counts for its rank in the main analysis (:func:`usable`: both measures of the primary KL for
    the cap arm's seeds, cap holds, trained out) or is known not to count
    (:func:`known_not_to_count`: cap check known to fail, also by a known number above its limit
    next to an unknown one, or known not to be trained out).  So an arm without results (no
    entry, results for other seeds than planned, or without both measures of its primary KL),
    with its cap check unknown (every known number within its limit, some unknown) or with an
    unknown answer to whether it is trained out (its own objective unknown, or A1's) makes the
    variant not run, unless a known failure already settles that it does not count.  The ranks
    of :data:`REQUIRED_RANKS` are never cut, so a design without the arms of rank 8 never meets
    (1).  The main analysis is not
    changed by this: there every arm that does not count for its rank, known or not, counts as not
    run (:func:`usable`).  The shifted KL of the arms that count is checked by
    :func:`_variant_ran`."""
    d = bundle["design"]
    planned, cut = d.get("planned"), cut_ranks(bundle)
    for r in RANKS:
        if r in cut:
            continue
        for role in ("path", "capacity"):
            a = d[role].get(r)
            if a is None or (planned is not None and a not in planned):
                return False
            if not (usable(bundle, a, d["cap"]) or known_not_to_count(bundle, a, d["cap"])):
                return False
    return True


def _variant_ran(bundle: dict, name: str, readings: list[Reading]) -> bool:
    """Did the variant run?  "Eine Variante ist gelaufen, wenn ihre eigenen Arme gelaufen sind
    (Deckel 5 %: A1c5 und A2c5, mit bestandenem „Deckel hält“ und „Budget-Parität“; Startpunkt:
    A2dense) und jede Größe vorliegt, die ihre Lesarten von den Armen lesen, die gelaufen sind"
    (section 6).  So: the cap and budget arm of every reading ran with the same seeds and have
    both measures of the reading's KL; its blocks are decomposed, with every value that E1 and
    E4 read known (:func:`decomposition_unknown`: in a seed with a dense block all of them, in a
    seed without one the credit denominator and the intact KL); and for the windows the plan's
    path arms and controls of every rank that is not cut are named and planned, and each counts
    for its rank in the main analysis or is known not to (:func:`_windows_plan_known`, wave 3e
    A.1), and every one that counts there (:func:`usable`: primary KL, cap holds, trained out) has
    both measures of the shifted KL.
    The cap5 variant also needs "Deckel hält" of A1c5 and the budget parity of A2c5 passed.  The
    start variant also needs A2dense's budget parity (a violated parity is the case of "gilt als
    gelaufen, ohne zu widersprechen") and its objective against A2's ("Ein „widerlegt“ von
    A2dense zählt nur, wenn sein Trainingsziel nicht höher ist als das von A2"; "Fehlen Ergebnisse
    von A2dense, ist die Variante nicht gelaufen"): if either is unknown, the variant did not run
    (section 4, "Fehlende Werte": "eine Variante, die sie braucht, ist nicht gelaufen")."""
    d = bundle["design"]
    for rd in readings:
        if not _same_seeds(bundle, rd.cap, rd.budget):
            return False
        if any(_kl(bundle, a, rd.kl, m) is None for a in (rd.cap, rd.budget) for m in MEASURES):
            return False
        if {"dauerfeuer", "few_components"} & set(rd.conditions):
            blk = _block(bundle, rd)
            if blk is None or decomposition_unknown(blk, _arm(bundle, rd.budget)["seeds"]):
                return False
        if {"recovery", "beats_capacity"} & set(rd.conditions):
            if not _windows_plan_known(bundle):
                return False
            for r in RANKS:
                for a in (d["path"].get(r), d["capacity"].get(r)):
                    if usable(bundle, a, rd.cap) and any(
                            _kl(bundle, a, rd.kl, m) is None for m in MEASURES):
                        return False
    if name == "cap5":
        rd = readings[0]
        return cap_ok(bundle, rd.cap) is True and parity_ok(bundle, rd.budget) is True
    if name == "start":
        rd = readings[0]
        return (parity_ok(bundle, rd.budget) is not None
                and _objective_higher(bundle, rd.budget, d["budget"]) is not None)
    return True


def literal_readings(bundle: dict, main: dict, sub: dict) -> dict:
    """The four "Nein" cases of the brief in their simplest reading, reported without a verdict
    of their own (section 8)."""
    d = bundle["design"]
    blk = bundle.get("blocks", {}).get(d["budget"], {}).get("primary")
    out: dict = {"no_dense_neuron_in_any_seed": None if blk is None else bool(_no_dense(blk).all())}
    gap, cap = {}, {}
    for m in MEASURES:
        k1, k2 = _seed_means(_kl(bundle, d["cap"], "primary", m)), _seed_means(_kl(bundle, d["budget"], "primary", m))
        if k1 is not None and k2 is not None and k1.shape == k2.shape:
            c = stats.seed_criterion(k1, k2)
            gap[m] = {"gap": c["diff"], "sd_within": c["sd_within"], "within_seed_noise": None if c["exceeds_within_sd"] is None
                      else not c["exceeds_within_sd"]}
        for r in RANKS:
            kc, ka = (_seed_means(_kl(bundle, d[role].get(r), "primary", m)) for role in ("capacity", "path"))
            if kc is not None and ka is not None and kc.shape == ka.shape:
                c = stats.seed_criterion(kc, ka)
                cap.setdefault(m, {})[r] = {"lead": c["diff"], "sd_within": c["sd_within"],
                                            "not_above_seed_noise": None if c["exceeds_within_sd"] is None
                                            else bool(c["diff"] <= c["sd_within"])}
    out.update(gap=gap, capacity=cap, F_block={p: v["value"] for p, v in sub.get("block", {}).items()},
               F_path={p: v["value"] for p, v in sub.get("path", {}).items()})
    return out


def training_gap_shrinks(bundle: dict) -> bool | None:
    """Section 7, "Geglättet": the caveat "Die Lücke schrumpft noch" holds if the smoothed gap in
    the fidelity error on the training batches (``training_gap``, module docstring) at the end is
    below half of its value at 75 % of the steps; not if the gap at 75 % is not positive.  None
    without the numbers (the caveat could not be checked)."""
    g = bundle.get("training_gap")
    g = g if isinstance(g, dict) else {}
    at_75, at_end = _scalar(g.get("gap_75")), _scalar(g.get("gap_end"))
    if at_75 is None or at_end is None:
        return None
    return bool(at_75 > 0 and at_end < GAP_SHRINK * at_75)


def training_gap_grows(bundle: dict) -> bool | None:
    """Section 4, "Gelaufen, austrainiert": "A2 ist auch dann nicht austrainiert, wenn sein
    Vorsprung vor A1 im letzten Viertel noch deutlich wächst: wenn die geglättete Lücke im
    Treue-Fehler der Trainings-Batches (A1 minus A2, Mittel über die Seeds; Fenster und Glättung
    wie in Abschnitt 7) am Ende positiv ist und um mehr als ein Viertel ihres Werts bei 75 % (ein
    Wert unter null zählt als null) und um mehr als 2,5 % des geglätteten Treue-Fehlers von A1 am
    Ende über diesem Wert liegt."  With g = ``training_gap`` and ``base = max(gap_75, 0)``: True
    iff ``gap_end > 0``, ``gap_end - base > GAP_GROW_REL * base`` and ``gap_end - base >
    GAP_GROW_ABS * cap_end``.  None ("Fehlen diese Werte, ist dieser Auslöser nicht geprüft")
    if one of ``gap_75``, ``gap_end``, ``cap_end`` is missing or not a finite number, or if
    ``cap_end`` is not positive (A1's fidelity error is a KL: not positive means it is not the
    planned quantity)."""
    g = bundle.get("training_gap")
    g = g if isinstance(g, dict) else {}
    at_75, at_end, cap_end = (_scalar(g.get(key)) for key in ("gap_75", "gap_end", "cap_end"))
    if at_75 is None or at_end is None or cap_end is None or cap_end <= 0:
        return None
    base = max(at_75, 0.0)
    return bool(at_end > 0 and at_end - base > GAP_GROW_REL * base and at_end - base > GAP_GROW_ABS * cap_end)


def _damage_against_gap(bundle: dict, m_star) -> dict[str, tuple[float, float, float]]:
    """Per measure in M*: the gap L_m and the mean damage S_m(8) and S_m(nichts) of A2's primary
    block, for the caveats of section 7; a damage is NaN where the block is not decomposed or a
    value of a seed with block is unknown (it then never sets a caveat off)."""
    d = bundle["design"]
    blk = (bundle.get("blocks") or {}).get(d["budget"], {}).get("primary")
    out = {}
    for m in m_star:
        k1, k2 = _kl(bundle, d["cap"], "primary", m), _kl(bundle, d["budget"], "primary", m)
        gap = float((k1 - k2).mean())
        s8, s_none = ((float("nan") if blk is None else float(_damage(blk, m, stage).mean())) for stage in ("r8", "none"))
        out[m] = (gap, s8, s_none)
    return out


def _no_dense_from_50(blocks: dict) -> bool:
    """Of A2's blocks (``blocks``: by definition), the primary one has dense neurons (``n_dense``
    summed over seeds and sides above 0) and the one "dicht ab 50 %" none (sum 0): the trigger
    "oder es gibt keine, obwohl es dichte Neuronen gibt" of the caveat on neurons with a firing
    rate from 50 % (section 7), whatever the credit."""
    if "primary" not in blocks or "thr50" not in blocks:
        return False
    n_primary, n_50 = (float(np.asarray(blocks[k]["n_dense"]).sum()) for k in ("primary", "thr50"))
    return n_primary > 0 and n_50 == 0


def caveats_not_checked(bundle: dict, main_details: dict | None = None, sub: dict | None = None,
                        seeds_with_block=(), fam: Family | None = None, readable: dict | None = None) -> list[str]:
    """Caveats fixed in advance whose trigger could not be checked for lack of numbers: a number
    the trigger reads is unknown, and no known number already sets the caveat off.  Section 7
    says it for the gap in the fidelity error on the training batches ("Fehlen die protokollierten
    Werte, ist er nicht geprüft, und der Bericht nennt ihn als ungeprüft") and for every other
    caveat ("Für jeden anderen Vorbehalt gilt dasselbe"); section 4 says it for the trigger "A2
    holt noch auf" of "nicht austrainiert" (:func:`training_gap_grows`), which is listed here
    too.  Reported next to the caveats; like them they do not change the verdict.
    ``main_details``, ``sub``, ``seeds_with_block``, ``fam`` and
    ``readable``: the main reading's details, the subspace result, the seeds of A2 with a dense
    block, the main family and E5 per rank, for the caveats that need M*, r*, F, the dense credit
    or E5.  The caveats on numbers of the measuring chain are checked on a prepared bundle only,
    and so is the plan: without ``design["planned"]`` the cuts of section 12 are inferred from the
    results (:func:`cut_ranks`, :func:`one_seed_pair`), not read from the configuration as section
    12 requires, and the list starts with :data:`CUTS_INFERRED`."""
    out = []
    main_details = main_details or {}
    if PREPARED in bundle:
        d, ch = bundle["design"], bundle.get("chain") or {}
        if d.get("planned") is None:
            out.append(CUTS_INFERRED)
        if (ch.get("calibration") or {}).get("outside_factor3") is None:
            out.append("Vorbehalt nicht prüfbar: Ob ein Kalibrierungswert außerhalb eines Faktors 3 der Quelle liegt, "
                       "ist unbekannt.")
        if d.get("budget_dense_start") and parity_ok(bundle, d["budget_dense_start"]) is None:
            out.append("Vorbehalt nicht prüfbar: Ob A2dense die Budget-Parität einhält, ist unbekannt.")
        if ((ch.get("budget") or {}).get(d["budget"]) or {}).get("active_ratio_eval") is None:
            out.append("Vorbehalt nicht prüfbar: Die aktiven Neuronen von A2 gegenüber A1 auf den Auswertungsdokumenten "
                       "fehlen.")
    if training_gap_shrinks(bundle) is None:
        out.append("Vorbehalt nicht prüfbar: Die Lücke im Treue-Fehler der Trainings-Batches (geglättet, bei 75 % und "
                   "am Ende) fehlt.")
    if training_gap_grows(bundle) is None:
        # section 4: "Fehlen diese Werte, ist dieser Auslöser nicht geprüft, und der Bericht nennt ihn als ungeprüft."
        out.append("Auslöser nicht prüfbar: Ob die Lücke im Treue-Fehler der Trainings-Batches im letzten Viertel "
                   "weiter gewachsen ist (A2 holt noch auf), ist unbekannt.")
    if main_details.get("r_star_unknown"):
        # by the reason r* is unknown (:func:`reading_states`): on an A2 that is not trained out (or of
        # which that is unknown) no rank carries (section 4: "können E3 und Kapazität deshalb nicht
        # erfüllt sein ..., und r* ist unbekannt"); otherwise a rank carries below which a rank neither
        # ran nor was cut (section 5, Kapazität)
        if main_details.get("r_star_unknown_reason") == "not_trained_out":
            out.append("Vorbehalte nicht prüfbar, die r* brauchen: r* ist unbekannt, weil A2 nicht austrainiert ist "
                       "oder unbekannt ist, ob es austrainiert ist (Abschnitt 4).")
        else:
            out.append("Vorbehalte nicht prüfbar, die r* brauchen: Ein Rang trägt, aber r* ist unbekannt, weil ein "
                       "kleinerer Rang weder gelaufen und auswertbar ist noch nach Abschnitt 12 gekürzt wurde.")
    blocks = (bundle.get("blocks") or {}).get((bundle.get("design") or {}).get("budget"), {})
    if "primary" in blocks and "thr50" in blocks and not _no_dense_from_50(blocks) and not all(
            np.isfinite(_dc_num(blocks[k]).sum()) for k in ("primary", "thr50")):
        out.append("Vorbehalt nicht prüfbar: Der Credit der dichten Neuronen (primär oder ab 50 %) ist nicht "
                   "für jedes Dokument bekannt.")
    if "primary" in blocks and "thr50" not in blocks and np.asarray(blocks["primary"]["n_dense"]).sum() > 0:
        out.append("Vorbehalt nicht prüfbar: Die dichte Menge ab 50 % fehlt.")
    largest = _uncovered_largest(bundle) if _rule(bundle)["uncovered_blocks"] == "vorbehalt" else None
    if largest is not None and None in largest:
        out.append("Vorbehalt nicht prüfbar: Der Anteil der Blöcke ohne Vergleichsmenge am dichten Credit oder am "
                   "Schaden S_KA(nichts) ist nicht für jeden Seed mit Block bekannt.")
    r_star = main_details.get("r_star")
    if r_star is not None and fam is not None and readable is not None and readable.get(r_star) != "schlechter lesbar":
        # "schlechter lesbar" needs one established increase; with one of the two changes not
        # computable, the trigger is open
        if any(k not in fam.tests or not np.isfinite(fam.tests[k].est.p)
               for k in (f"E5:{q}_r{r_star}" for q in ("cancellation", "n80"))):
            out.append("Vorbehalt nicht prüfbar: Die Lesbarkeit (E5) des Arms mit Rang r* lässt sich nicht rechnen.")
    m_star = (main_details.get("gap") or {}).get("M_star") or []
    if m_star and PREPARED in bundle:
        rows = _damage_against_gap(bundle, m_star).values()
        if (not any(s8 >= gap for gap, s8, _ in rows)) and not all(np.isfinite(s8) for _, s8, _ in rows):
            out.append("Vorbehalt nicht prüfbar: S_m(8) ist für ein Maß in M* unbekannt.")
        if (not any(s_none < gap for gap, _, s_none in rows)) and not all(np.isfinite(s_none) for _, _, s_none in rows):
            out.append("Vorbehalt nicht prüfbar: S_m(nichts) ist für ein Maß in M* unbekannt.")
    if sub and sub.get("r_star") is not None:
        values = [(sub.get("block_vs_path") or {}).get(str(s), np.nan) for s in seeds_with_block]
        # unchecked only if no known value already triggers the caveat
        if any(not np.isfinite(v) for v in values) and not any(np.isfinite(v) and v < F_BLOCK_PATH for v in values):
            out.append("Vorbehalt nicht prüfbar: F zwischen Block und Pfad desselben Seeds fehlt.")
    return out


def _uncovered_largest(bundle: dict) -> tuple[float | None, float | None] | None:
    """The largest share of the blocks without comparison set (section 6, "Nachbarn") over the
    seeds with a dense block of A2's primary block: (``uncovered_share``, the share of the pooled
    dense credit; ``uncovered_damage_share``, the share of the damage S_KA(nichts)), each None if
    it is unknown in one of these seeds (missing, not in the planned form, or NaN, as for a seed
    whose neighbour control is not used).  None without a decomposed block or without a seed with
    a dense block (no such block, nothing to state)."""
    d = bundle["design"]
    blk = (bundle.get("blocks") or {}).get(d["budget"], {}).get("primary")
    if blk is None or not _has_block(blk).any():
        return None
    with_block = _has_block(blk)
    nb = bundle.get("neighbors") or {}
    out = []
    for key in ("uncovered_share", "uncovered_damage_share"):
        v = nb.get(key)
        v = None if v is None else np.asarray(v, dtype=np.float64)
        known = v is not None and v.shape == with_block.shape and np.isfinite(v[with_block]).all()
        out.append(float(v[with_block].max()) if known else None)
    return out[0], out[1]


def caveats(bundle: dict, fam: Family, main: dict, sub: dict, readable: dict) -> list[str]:
    """Caveats fixed in advance (section 7).  They stand next to the verdict and do not change it,
    and each stands whenever its trigger occurs, whether or not the variant it concerns ran."""
    notes: list[str] = []
    d, ch = bundle["design"], bundle.get("chain", {})
    m_star = main["details"].get("gap", {}).get("M_star", [])
    r_star = main["details"].get("r_star")
    if (ch.get("calibration") or {}).get("outside_factor3") is True:
        notes.append("Der Nachbau trifft Tabelle 7 nur in der Größenordnung.")
    if any(np.isfinite(v) and v < F_BLOCK_PATH for v in sub.get("block_vs_path", {}).values()):
        notes.append("Der Pfad holt die Lücke auf anderem Weg zurück als der Block.")
    blocks = bundle.get("blocks", {}).get(d["budget"], {})
    if "primary" in blocks and "thr50" in blocks:
        # "Neuronen mit Feuerrate ab 50 % tragen, beide Seiten zusammen, weniger als die Hälfte des
        # Credits der dichten Neuronen, oder es gibt keine, obwohl es dichte Neuronen gibt"
        dc, dc50 = (float(_dc_num(blocks[k]).sum()) for k in ("primary", "thr50"))
        if (dc > 0 and dc50 < 0.5 * dc) or _no_dense_from_50(blocks):
            notes.append("Das Dauerfeuer besteht überwiegend aus Neuronen, die auf 20 bis 50 % der Tokens feuern.")
    if r_star is not None and readable.get(r_star) == "schlechter lesbar":
        notes.append("Der dichte Pfad macht den sparsamen Teil unlesbarer.")
    for m, (gap, s8, s_none) in _damage_against_gap(bundle, m_star).items():
        if s8 >= gap:
            notes.append("Die lineare Ersetzung kostet mehr als die ganze Lücke.")
        if s_none < gap:
            notes.append("A2 ist auch ohne seine dichten Neuronen treuer als A1; die Lücke stammt nicht allein vom Dauerfeuer.")
        if r_star is not None and fam.value(f"main:R_{m}_r{r_star}") > 1:
            notes.append("Der Pfad-Arm ist treuer als A2.")
    on_eval = ((ch.get("budget") or {}).get(d["budget"]) or {}).get("active_ratio_eval")
    if on_eval is not None and np.any(on_eval > CHAIN_LIMITS["active_ratio_eval_note"]):
        notes.append("Im Auswertungsfenster ist das Budget nicht gleich.")
    if training_gap_shrinks(bundle):
        notes.append("Die Lücke schrumpft noch; mehr Training könnte sie schließen.")
    # a variant's own arm (section 6: A1c5 and A2c5, A2dense) ran with one seed, whether or not the
    # variant counts as run.  The table of section 7 no longer lists this caveat; wave 3b R.7 keeps it
    # for bundles without plan (where the 5 % pair may run with one seed, :func:`one_seed_pair`), and
    # there it stands, whatever the reason, for every such arm.  With a plan such an arm is a cut that
    # section 12 does not allow (:func:`cuts_not_allowed`), which leaves the verdict open, and no
    # caveat stands
    own = (d.get("alt_cap"), d.get("alt_budget"), d.get("budget_dense_start"))
    if d.get("planned") is None and any(_arm(bundle, a) is not None and len(_arm(bundle, a)["seeds"]) == 1
                                        for a in own):
        notes.append("Kontrolle mit einem Seed.")
    # "A2dense hält die Budget-Parität nicht ein", whether or not the start variant ran
    if parity_ok(bundle, d.get("budget_dense_start")) is False:
        notes.append("Der Startpunkt des Budget-Arms ist nicht geprüft.")
    # section 13, "Nachbarn ohne Vergleich", alternative: "Der größte Anteil solcher Blöcke am
    # dichten Credit und am Schaden S_KA(nichts) über die Seeds mit Block steht als Vorbehalt neben
    # dem Urteil."
    largest = _uncovered_largest(bundle) if _rule(bundle)["uncovered_blocks"] == "vorbehalt" else None
    if largest is not None and None not in largest and max(largest) > 0:
        c, dmg = (math.ceil(round(100 * v, 6)) for v in largest)
        notes.append(f"Blöcke ohne Vergleichsmenge tragen bis zu {c} % des dichten Credits und bis zu {dmg} % des "
                     f"Schadens S_KA(nichts) (Abschnitt 13, Nachbarn ohne Vergleich).")
    return list(dict.fromkeys(notes))


def plan_record(bundle: dict) -> dict:
    """The plan and its cuts as the analysis took them (section 12): ``from_configuration``
    (True: read from ``design["planned"]``; False: inferred from the results, see
    :data:`CUTS_INFERRED`), ``main_grid`` (:func:`main_grid`: False for the design of another
    experiment, which section 12 does not concern and which cuts nothing), ``one_seed_pair``
    (:func:`one_seed_pair`: the 5 % pair of a bundle without plan ran with one seed; always False
    with a plan), ``ranks_cut`` (the ranks 2 and 4, :func:`cut_ranks`), ``not_allowed``
    (:func:`cuts_not_allowed`, for a seed subset in the plan of the whole configuration; None
    without a plan and for a design that is not the main grid's: nothing was checked against
    section 12) and ``without_results``: the planned arms, in the
    plan's order, that did not run because the prepared bundle has no results of them for exactly
    their planned seeds (no entry, an entry that :func:`_prepare_arm` rejects, or results for
    other seeds); None without a plan (there is nothing to compare with)."""
    d = bundle["design"]
    planned, grid = d.get("planned"), main_grid(d)
    return {
        "from_configuration": planned is not None,
        "main_grid": grid,
        "one_seed_pair": one_seed_pair(bundle),
        "ranks_cut": sorted(cut_ranks(bundle)),
        "not_allowed": None if planned is None or not grid else cuts_not_allowed(d, list(bundle["seeds"])),
        "without_results": None if planned is None else [a for a in planned if _arm(bundle, a) is None],
    }


CUT_NOT_ALLOWED = "Kürzung außerhalb von Abschnitt 12: "


def cut_not_allowed(decision: dict, items: list[str]) -> dict:
    """Section 12: "Steht eine solche Kürzung trotzdem in der Konfiguration, ist das Urteil nicht
    entscheidbar."  ``decision`` (of ``verdict.decide``) with the verdict "nicht entscheidbar",
    first reason :data:`CUT_NOT_ALLOWED` followed by ``items`` (the cuts that section 12 does not
    allow, :func:`cuts_not_allowed`), then the reasons of ``decision`` if it was undecided already;
    the verdict rests on no refuted condition."""
    reasons = [CUT_NOT_ALLOWED + "; ".join(items)]
    if decision["verdict"] == verdict.UNDECIDED:
        reasons += list(decision["reasons"])
    return {**decision, "verdict": verdict.UNDECIDED, "verdict_label": verdict.VERDICT_LABELS[verdict.UNDECIDED],
            "reasons": reasons, "rests_on": []}


def analyse(bundle: dict, *, reps: int = 100_000, reps_median: int = 10_000, boot_seed: int = 0,
            rule: dict | None = None) -> dict:
    """Everything of sections 5 to 7: estimates, families, states, caveats and the verdict.

    ``rule``: the switches of the decision rule (section 13, :data:`RULE_VALUES`; a dict with
    some or all of its keys, the others at their default; None: every default, also for a bundle
    that :func:`prepare` returned with another rule).  The result holds the rule as analysed
    under ``rule`` (every key).  An unknown key or value raises a ValueError (:func:`normalise_rule`).

    Missing or malformed quantities do not raise (section 4, "Fehlende Werte"; see
    :func:`prepare`): they make tests not computable, checks not passed and variants not run,
    and the result lists them under ``input_problems``.  Only a bundle that is malformed as a
    whole raises (a ValueError naming the section)."""
    rule = normalise_rule(rule)
    bundle = prepare(bundle, rule)
    design = bundle["design"]
    n_docs = bundle[PREPARED]["n_docs"]
    # without any primary KL there is nothing to resample: every test is then not computable
    W = stats.bootstrap_weights(n_docs, reps, seed=boot_seed) if n_docs else np.zeros((reps, 0))
    Wm = W[:min(reps_median, reps)]

    # main analysis: one family of 52 planned tests
    fam = Family("main", MAIN_FAMILY)
    rd_main = _main_reading(design)
    add_tests(fam, rd_main, bundle, W)
    add_readability_tests(fam, bundle, Wm)
    fam.close()
    main = reading_states(fam, rd_main, bundle)
    # section 4, "A2 holt noch auf": part of "trained out" (trained_out), recorded for the report
    main["details"]["training_gap_grows"] = training_gap_grows(bundle)
    # M_L of the main analysis: the gaps against which the readings without E2 (the dense set by
    # window or by threshold) measure the removal damage of E1 and E4 (wave 3e A.2)
    m_l_main = list(main["details"]["gap"]["M_L"])
    readable = readability(fam)
    r_star = main["details"].get("r_star")
    blk = _block(bundle, rd_main)          # None if A2 did not run or its block is not decomposed
    seeds_with_block = [] if blk is None else [s for s, h in zip(_arm(bundle, design["budget"])["seeds"],
                                                                 _has_block(blk)) if h]
    sub = subspace_state(bundle, r_star, seeds_with_block, boot_seed, main["details"]["budget_arm_trained_out"])
    conditions = {**{c: main["states"].get(c, UNCLEAR) for c in verdict.CONDITIONS[:5]}, "same_subspace": sub["state"]}

    # variants: each its own family
    variants: dict[str, dict] = {}
    families = {"main": fam}
    for name, readings in _variant_readings(bundle).items():
        entry: dict = {"ran": _variant_ran(bundle, name, readings), "readings": {}, "details": {},
                       "readings_not_counted": {}}
        if entry["ran"]:
            vfam = Family(name, VARIANT_FAMILY[name])
            for rd in readings:
                add_tests(vfam, rd, bundle, W)
            vfam.close()
            families[name] = vfam
            counts = True
            if name == "start":
                dense = design.get("budget_dense_start")
                if parity_ok(bundle, dense) is not True:
                    counts, entry["note"] = False, "A2dense does not hold budget parity"
            for rd in readings:
                res = reading_states(vfam, rd, bundle, m_l_main)
                states = dict(res["states"])
                # "Ein „widerlegt“ von A2dense zählt nur, wenn sein Trainingsziel nicht höher ist als
                # das von A2 mit erfülltem Seed-Kriterium": worse than A2 refutes nothing (unknown,
                # the variant did not run, see _variant_ran)
                if name == "start" and _objective_higher(bundle, rd.budget, design["budget"]) is True:
                    states = {c: (UNCLEAR if s == FAIL else s) for c, s in states.items()}
                entry["details"][rd.label] = res["details"]
                # every reading is reported (section 7: the states "in jeder Variante"); one of a
                # variant that "gilt als gelaufen, ohne zu widersprechen" is not counted by the rule
                entry["readings"][rd.label] = states
                if not counts:
                    entry["readings_not_counted"][rd.label] = states
        variants[name] = entry

    chain, chain_info = chain_states(bundle)
    notes = caveats(bundle, fam, main, sub, readable)
    counted = {k: {"ran": v["ran"], "readings": {label: st for label, st in v["readings"].items()
                                                 if label not in v["readings_not_counted"]}}
               for k, v in variants.items()}
    decision = verdict.decide(chain, conditions, counted, notes=notes)
    plan = plan_record(bundle)
    if plan["not_allowed"]:
        decision = cut_not_allowed(decision, plan["not_allowed"])
    return {
        "verdict": decision["verdict"], "verdict_label": decision["verdict_label"], "reasons": decision["reasons"],
        "rests_on": decision["rests_on"], "contradictions": decision["contradictions"], "notes": notes,
        "caveats_not_checked": caveats_not_checked(bundle, main["details"], sub, seeds_with_block, fam, readable),
        "conditions": conditions, "chain": decision["chain"], "chain_details": chain_info,
        "main": main["details"], "subspace": sub, "readability": readable,
        "variants": {k: {"ran": v["ran"], "readings": v["readings"], "readings_not_counted": v["readings_not_counted"],
                         "details": v["details"], "note": v.get("note")}
                     for k, v in variants.items()},
        "tests": {k: f.table() for k, f in families.items()},
        "family_sizes": {k: f.size for k, f in families.items()},
        "literal_readings": literal_readings(bundle, main, sub),
        "bootstrap": {"reps": int(reps), "reps_median": int(min(reps_median, reps)), "seed": int(boot_seed),
                      "n_docs": None if n_docs is None else int(n_docs)},
        "plan": plan,
        "input_problems": list(bundle[PREPARED]["problems"]),
        "rule": dict(rule),
    }
