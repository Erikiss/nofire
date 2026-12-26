"""Endpoints, conditions and the verdict from stored per-document numbers (numpy only, no GPU).

Literal implementation of ``docs/praeregistrierung.md``, sections 3 to 7.  Where code and text
disagree, the text holds.  Nothing here reads a file: :func:`analyse` takes a ``bundle`` of
plain arrays, which ``dauerfeuer/collect.py`` assembles from the result files.

The bundle
----------
``S`` seeds of an arm, ``D`` evaluation documents, measures ``m`` in :data:`MEASURES`::

    seeds     list of the design's seeds
    design    arm names by role: cap, budget, budget_dense_start, linear, alt_cap, alt_budget (str),
              path, capacity ({rank: arm} for the ranks 0, 1, 2, 4, 8); optional planned sizes:
              n_docs (D; without it, the documents of the cap arm's primary KL), n_seeds
              (checked by "Vollständigkeit" when given), n_draws (default 40), n_docs_subspace
              (48), n_nb_f (10)
    arms      {arm: {"seeds": [...],
                     "kl": {reading: {m: [S, D]}},     per-document mean KL; readings "primary"
                                                        (window from 0), "shifted" (windows from
                                                        512 and from 1024 together), "late"
                                                        (window from 0 without positions 0..31)
                     "objective": [S]}}                 held-out training objective, no hinge
              only arms whose result files are complete for all of their seeds
    blocks    {budget arm: {definition: {"n_dense": [S, 2] dense neurons per side (q, k),
                                         "dc_num": [S, 2, D], "dc_den": [D] or [S, D],
                                         "kl_stage": {m: [S, n_stage, D]}}}}
              definitions: "primary", "thr10", "thr50", "win512", "win1024", "stream";
              stage axis in the order of :data:`STAGES`; a seed without dense neuron holds the
              intact value at every stage and zeros in ``dc_num`` (section 3: DC = 0 and every
              damage S = 0 there; the analysis enforces it whatever the arrays hold)
    neighbors {"ka_damage": [S, n_draws, n_stage - 1]  mean over documents of KA(set replaced)
                                                        minus KA(intact), stages as STAGES[1:]
               "uncovered_share": [S]}                  share of the dense credit in blocks for
                                                        which no comparison set could be drawn;
                                                        without it the specificity cannot be
                                                        tested (section 6, "Nachbarn")
    subspace  {"block": {pair: sums}, "block_full": {pair: sums}, "neighbors": {pair: [sums, ...]},
               "path": {rank: {pair: sums}}, "path_full": {rank: {pair: sums}},
               "block_vs_path": {rank: {seed: sums}}}
              pair = "s1-s2"; sums = {"xy": [n], "xx": [n], "yy": [n]} per document
    links     {arm: {seed: {"doc": [L], "cancellation": [L], "n80": [L]}}}  NaN = not defined;
              links of all arms of a seed are aligned
    chain     raw numbers of the measuring chain, see :func:`chain_states`
    training_gap  {"gap_75": x, "gap_end": y}     optional, for a caveat: the smoothed gap of the
                                                  training objective (A1 minus A2, fidelity error
                                                  on the training batches), mean over the logged
                                                  steps of the last 5 % before 75 % and before
                                                  100 % of the steps, then over the seeds

Everything optional may be missing; what cannot be computed establishes nothing.

Missing values (section 4, "Fehlende Werte"): :func:`prepare` reads the bundle once at the entry
of :func:`analyse` and :func:`chain_states`.  Seeds and ranks may come as integers, integral
floats or digit strings, as keys and in lists; they become int.  Every quantity must be in its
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
whose design does not name the cap and budget arm, or whose own seeds or keys of ranks and seeds
are not integers (or name one integer twice), raises a ValueError.
"""

from __future__ import annotations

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
CUT_ARMS = {"path": (2, 4), "capacity": (2, 4)}              # what section 12 may cut: A4r2, A4r4, K2, K4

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
# a budget arm that is not trained out refutes none of these (section 4, "Gelaufen, austrainiert");
# E3, Kapazität and the path part of the Unterraum depend only on the arms named there
WITHDRAWN_IF_NOT_TRAINED_OUT = ("dauerfeuer", "gap", "few_components")

CHAIN_LIMITS = {
    "adapter_rel_err": 2e-4, "adapter_kl": 1e-6, "identity_kl": 1e-6, "linear_rel": 0.10, "credit_arith": 1e-3,
    "cap_dense_credit": 0.01, "cap_frac_over": 0.01, "active_ratio_stream": 1.02,
    "head_ratio": 1.10, "active_ratio_eval": 1.10, "active_ratio_eval_note": 1.05,
}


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


def _criterion(a, b, one_seed_ok: bool = False) -> bool:
    """Seed criterion for two paired series of seed values.  For a control arm that ran with one
    seed after a cut the criterion is dropped (``one_seed_ok``)."""
    met = stats.seed_criterion(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64))["met"]
    if met is None:
        return bool(one_seed_ok and len(np.atleast_1d(a)) == 1)
    return bool(met)


# --------------------------------------------------------------------------- input check (section 4, "Fehlende Werte")
PREPARED = "_prepared"      # key of the record that :func:`prepare` leaves in the bundle it returns
SECTIONS = ("design", "arms", "blocks", "neighbors", "subspace", "links", "chain", "training_gap")
_SUMS = ("xy", "xx", "yy")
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


def _pair_key(p, what: str) -> str:
    """A seed pair as "s1-s2" with int seeds."""
    parts = p.split("-") if isinstance(p, str) else list(p) if isinstance(p, (tuple, list)) else []
    if len(parts) != 2:
        raise ValueError(f"{what}: {p!r} is not a seed pair 's1-s2'")
    a, b = (_int_key(s, what) for s in parts)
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
    dc_den = _array(blk.get("dc_den"), (D,), finite=False)
    if dc_den is None:
        dc_den = _array(blk.get("dc_den"), (S, D), finite=False)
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
    den = np.asarray(blk["dc_den"], dtype=np.float64)
    out = [] if den.ndim != 1 or np.isfinite(den).all() else ["dc_den"]
    for i, s in enumerate(seeds):
        what = []
        if den.ndim == 2 and not np.isfinite(den[i]).all():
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


def _prepare_neighbors(raw, budget_arm: dict | None, design: dict, problems: list[str]) -> dict | None:
    """``ka_damage`` [S, n, >= 6] with S the budget arm's seeds and n at most the planned draws
    (missing draws count as draws that do not count); ``uncovered_share`` [S].  Either becomes
    None otherwise.  NaN stays: whether a draw counts is decided per draw."""
    if raw is None:
        return None
    S = len(budget_arm["seeds"]) if budget_arm is not None else None
    out = dict(raw)
    dmg = _array(raw.get("ka_damage"), (S, None, None), finite=False) if S else None
    if dmg is not None and (dmg.shape[1] > design.get("n_draws", N_DRAWS) or dmg.shape[2] < len(STAGES) - 1):
        dmg = None
    if dmg is None and raw.get("ka_damage") is not None:
        problems.append("neighbors['ka_damage']: not [seeds of the budget arm, at most the planned draws, stages]")
    unc = _array(raw.get("uncovered_share"), (S,), finite=False) if S else None
    if unc is None and raw.get("uncovered_share") is not None:
        problems.append("neighbors['uncovered_share']: not one value per seed of the budget arm")
    out.update(ka_damage=dmg, uncovered_share=unc)
    return out


def _prepare_subspace(raw, design: dict, problems: list[str]) -> dict | None:
    """Per-document sums of F: ``xy``, ``xx``, ``yy`` with exactly n_docs_subspace finite values
    each, else None (F not computable for that pair); neighbour lists with exactly n_nb_f such
    sums, else None (whether the block lies above the neighbours is unknown)."""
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
    for p, values in neighbors.items():
        key = _pair_key(p, "subspace[neighbors]")
        got = [sums(v, f"subspace[neighbors][{key}]") for v in values] if isinstance(values, (list, tuple)) else None
        if got is None or len(got) != k or any(v is None for v in got):
            problems.append(f"subspace[neighbors][{key}]: not {k} neighbour values of F")
            got = None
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


def _prepare_chain(raw, arms: dict, seeds: list[int], design: dict, problems: list[str]) -> dict:
    """The numbers of the measuring chain in their planned form, see :func:`chain_states`; an
    entry that is not becomes None (a flag, a scalar, a dict of scalars) or is left out (an arm's
    numbers), so that the check that needs it is "na"."""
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

    def per_arm(key: str, fields: tuple[str, ...] | None, shape) -> dict:
        v = ch.get(key)
        if v is None:
            return {}
        if not isinstance(v, dict):
            note(key, "not a dict of arms")
            return {}
        got: dict = {}
        for arm, x in v.items():
            S = n_seeds(arm)
            if fields is None:
                a = _array(x, (S, *shape))
                ok = a is not None
            else:
                a = {f: _array(x.get(f), (S, *shape)) for f in fields} if isinstance(x, dict) else None
                ok = a is not None and all(y is not None for y in a.values())
            if ok:
                got[arm] = a
            else:
                note(f"{key}][{arm}", f"not {S} seeds of finite values")
        return got

    out["noise_arm"] = per_arm("noise_arm", MEASURES, ())
    out["credit_arith"] = per_arm("credit_arith", None, ())
    out["cap"] = per_arm("cap", ("dense_credit", "frac_over"), (len(SIDES),))
    out["budget"] = per_arm("budget", ("active_ratio_stream", "head_ratio_max", "active_ratio_eval"), (len(SIDES),))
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


def prepare(bundle: dict) -> dict:
    """The bundle as the analysis reads it (section 4, "Fehlende Werte"); the input is not changed.

    Seeds and ranks become int, every number a float64 array, and every quantity is either in its
    planned form or set aside: the arrays of an arm (per reading and measure) and its objective,
    a definition of a dense block, the neighbour arrays, the sums of F, the links of a seed and
    the numbers of the chain.  What is set aside is missing for everything that reads it, so that
    it is not computable, not passed or not run.  NaN inside a decomposition stays (the stages of
    a seed without block are NaN by design); the tests of the seeds with a block check their own
    values, and a variant that reads an unknown one did not run.  ``result[PREPARED]["problems"]``
    lists what was set aside and the unknown values of a decomposition that is read (see
    :func:`decomposition_unknown`).  An arm whose list of seeds holds an entry that is not an
    integer, or a seed twice, did not run.  Calling it again on its own result returns that
    result.  Raises only for a bundle that is malformed as a whole: a section of the wrong type,
    a design without cap or budget arm, the bundle's seeds or keys of ranks and seeds that are
    not integers or name one twice."""
    if not isinstance(bundle, dict):
        raise ValueError("the bundle must be a dict")
    if isinstance(bundle.get(PREPARED), dict):
        return bundle
    for key in SECTIONS:
        if bundle.get(key) is not None and not isinstance(bundle[key], dict):
            raise ValueError(f"bundle[{key!r}] must be a dict, not {type(bundle[key]).__name__}")
    design = _prepare_design(bundle.get("design"))
    seeds = _seed_list(bundle.get("seeds"), "bundle['seeds']")
    if not seeds:
        raise ValueError("bundle['seeds'] names no seed")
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
    out = {k: v for k, v in bundle.items() if k not in (*SECTIONS, "seeds")}
    out.update(seeds=seeds, design=design, arms=arms)
    out["blocks"] = _prepare_blocks(bundle.get("blocks") or {}, arms, n_docs, problems)
    out["neighbors"] = _prepare_neighbors(bundle.get("neighbors"), arms.get(design["budget"]), design, problems)
    out["subspace"] = _prepare_subspace(bundle.get("subspace"), design, problems)
    out["links"] = _prepare_links(bundle.get("links") or {}, n_docs, problems)
    out["chain"] = _prepare_chain(bundle.get("chain"), arms, seeds, design, problems)
    out["training_gap"] = bundle.get("training_gap")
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


def parity_ok(bundle: dict, name: str | None) -> bool | None:
    """Budget parity of one budget arm against the arm its budget comes from; None if the
    numbers are missing or not one finite value per seed and side (unknown, not violated)."""
    b = (bundle.get("chain") or {}).get("budget", {}).get(name) if name else None
    if b is None:
        return None
    return bool(np.all(b["active_ratio_stream"] <= CHAIN_LIMITS["active_ratio_stream"])
                and np.all(b["head_ratio_max"] <= CHAIN_LIMITS["head_ratio"])
                and np.all(b["active_ratio_eval"] <= CHAIN_LIMITS["active_ratio_eval"]))


def _objective_higher(bundle: dict, name: str | None, than: str | None, one_seed_ok: bool = False) -> bool | None:
    """Is the held-out training objective of ``name`` higher than that of ``than``, with the
    seed criterion met?  None if that is unknown: an arm missing, the two arms with other
    seeds, or an objective that is not one finite value per seed."""
    a, b = _arm(bundle, name), _arm(bundle, than)
    if a is None or b is None or not _same_seeds(bundle, name, than):
        return None
    oa, ob = a["objective"], b["objective"]
    if oa is None or ob is None:
        return None
    return bool(oa.mean() > ob.mean() and _criterion(oa, ob, one_seed_ok))


def usable(bundle: dict, name: str | None, cap: str, reading: str = "primary", one_seed_ok: bool = False) -> bool:
    """A path or capacity arm counts for its rank only if it ran (with both measures of the KL of
    the primary reading -- without them its result files are missing -- and of this reading),
    its cap holds and it is trained out (its objective is known and not above the cap arm's by
    the seed criterion).  A cap check without numbers counts as not passed."""
    if any(_kl(bundle, name, rd, m) is None for rd in {"primary", reading} for m in MEASURES):
        return False
    return counts_as_run(bundle, name, cap, one_seed_ok)


def counts_as_run(bundle: dict, name: str | None, cap: str, one_seed_ok: bool = False) -> bool:
    """An arm with a cap that ran with the cap arm's seeds, holds its cap and is trained out
    (section 4, "Gelaufen, austrainiert"; section 6, "Verfehlt sie ein Pfad-Arm oder eine
    Kapazitätskontrolle, gilt der Arm als nicht gelaufen")."""
    if _arm(bundle, name) is None or not _same_seeds(bundle, name, cap):
        return False
    if cap_ok(bundle, name) is not True:
        return False
    return _objective_higher(bundle, name, cap, one_seed_ok) is False


def cut_ranks(bundle: dict) -> set[int]:
    """Ranks cut under section 12.  Only "die Ränge 2 und 4 (A4r2, A4r4, K2, K4)" can be cut, all
    four arms together; the bundle shows the cut as none of the four with results."""
    d = bundle["design"]
    names = [d[role].get(r) for role, ranks in CUT_ARMS.items() for r in ranks]
    return {r for ranks in CUT_ARMS.values() for r in ranks} if all(_arm(bundle, a) is None for a in names) else set()


def trained_out(bundle: dict, budget: str, cap: str, other_start: str | None = None,
                one_seed_ok: bool = False) -> bool | None:
    """A budget arm contains its cap arm as a special case.  It is NOT trained out if its
    held-out objective is above the cap arm's with the seed criterion met, or if the other
    budget arm (same budget, other starting point) holds budget parity and reaches a lower
    objective in that sense.  An arm that is not trained out refutes nothing.

    None if it is unknown (section 4, "Fehlende Werte": "eine Voraussetzung, die von ihr abhängt
    (gelaufen, austrainiert, ...), gilt als nicht gegeben"): an objective is unknown, or the other
    arm's parity or objective is unknown while the other half of that clause does not already
    rule it out.  Like an arm that is not trained out, it then refutes nothing."""
    higher = _objective_higher(bundle, budget, cap, one_seed_ok)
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
    one_seed_ok: bool = False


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
        num, den = _dc_num(blk), np.asarray(blk["dc_den"], dtype=np.float64)
        den = np.broadcast_to(den, (num.shape[0], num.shape[-1]))
        for i, side in enumerate(SIDES):
            _add_ratio(fam, f"{tag}DC_{side}", num[:, i], den, W, DC_MIN)
    # path and control arms count for their rank only where they are usable (ran with this
    # reading's KL, cap holds, trained out); the tests of one that ran but counts as not run
    # cannot be computed (section 4, "p-Wert")
    paths = {r: design["path"].get(r) for r in RANKS}
    ctrls = {r: design["capacity"].get(r) for r in RANKS}
    path_ok = {r: usable(bundle, paths[r], rd.cap, rd.kl, rd.one_seed_ok) for r in RANKS}
    ctrl_ok = {r: usable(bundle, ctrls[r], rd.cap, rd.kl, rd.one_seed_ok) for r in RANKS}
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


def reading_states(fam: Family, rd: Reading, bundle: dict) -> dict:
    """States of the reading's conditions (section 5) once the family is closed."""
    tag = rd.label + ":"
    design = bundle["design"]
    out: dict = {"label": rd.label, "states": {}, "details": {}}
    blk = _block(bundle, rd)
    has_block = None if blk is None else _has_block(blk)     # [S]
    # True, False, or None when it is unknown (section 4, "Fehlende Werte"); only True lets the
    # budget arm refute anything
    trained = trained_out(bundle, rd.budget, rd.cap, rd.other_start, rd.one_seed_ok)
    out["details"]["budget_arm_trained_out"] = trained

    # ---- E1 Dauerfeuer
    if "dauerfeuer" in rd.conditions:
        if blk is None:
            out["states"]["dauerfeuer"] = UNCLEAR
        else:
            by_credit = [s for s in SIDES if fam.shown(f"{tag}DC_{s}", ">")]
            by_damage = [m for m in MEASURES if fam.shown(f"{tag}SK_{m}", ">")]
            small = (all(fam.shown(f"{tag}DC_{s}", "<") for s in SIDES)
                     and all(fam.shown(f"{tag}SK_{m}", "<") for m in MEASURES))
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

    # ---- E2 gap
    m_star: list[str] = []
    if "gap" in rd.conditions:
        negative = [m for m in MEASURES if fam.belegt(f"{tag}L_{m}", "<")]
        for m in MEASURES:
            k1, k2 = _seed_means(_kl(bundle, rd.cap, rd.kl, m)), _seed_means(_kl(bundle, rd.budget, rd.kl, m))
            if k1 is None or k2 is None or f"{tag}L_{m}" not in fam.tests:
                continue
            relevant = bool(fam.value(f"{tag}l_{m}") >= SESOI and fam.tests[f"{tag}l_{m}"].every_seed(">="))
            if fam.shown(f"{tag}L_{m}", ">") and _criterion(k1, k2, rd.one_seed_ok) and relevant:
                m_star.append(m)
        # "Budget genutzt": unknown (None) without one finite value per seed and side
        b = (bundle.get("chain") or {}).get("budget", {}).get(rd.budget)
        uses_budget = None if b is None else bool(np.all(b["active_ratio_stream"] >= BUDGET_USED))
        small = all(fam.shown(f"{tag}l_{m}", "<") for m in MEASURES)
        if m_star and not negative:
            state = PASS
        elif small and trained is True and uses_budget is True and not negative:
            state = FAIL
        else:
            state = UNCLEAR
        if state != PASS:
            m_star = []
        out["states"]["gap"] = state
        out["details"]["gap"] = {"M_star": list(m_star), "negative_gap_established": negative,
                                 "budget_arm_uses_budget": uses_budget}

    # ---- E3 recovery and capacity (need E2 met)
    wants_rec, wants_cap = "recovery" in rd.conditions, "beats_capacity" in rd.conditions
    if wants_rec or wants_cap:
        path_ok = {r: usable(bundle, design["path"].get(r), rd.cap, rd.kl, rd.one_seed_ok) for r in RANKS}
        ctrl_ok = {r: usable(bundle, design["capacity"].get(r), rd.cap, rd.kl, rd.one_seed_ok) for r in RANKS}
        majority, below, beats, cannot, lead_small = {}, {}, {}, {}, {}
        for r in RANKS:
            if not (m_star and path_ok[r]):
                continue
            flags = []
            for m in m_star:
                k1, k2 = _seed_means(_kl(bundle, rd.cap, rd.kl, m)), _seed_means(_kl(bundle, rd.budget, rd.kl, m))
                ka = _seed_means(_kl(bundle, design["path"][r], rd.kl, m))
                flags.append(fam.shown(f"{tag}R_{m}_r{r}", ">") and _criterion(0.5 * (k1 + k2), ka, rd.one_seed_ok))
            majority[r] = all(flags)
            below[r] = all(fam.belegt(f"{tag}R_{m}_r{r}", "<") for m in m_star)
            if ctrl_ok[r]:
                flags = []
                for m in m_star:
                    kc = _seed_means(_kl(bundle, design["capacity"][r], rd.kl, m))
                    ka = _seed_means(_kl(bundle, design["path"][r], rd.kl, m))
                    t = fam.tests.get(f"{tag}d_{m}_r{r}")
                    relevant = t is not None and bool(t.est.value >= SESOI and t.every_seed(">="))
                    flags.append(fam.shown(f"{tag}D_{m}_r{r}", ">") and _criterion(kc, ka, rd.one_seed_ok) and relevant)
                beats[r] = all(flags)
                cannot[r] = below[r] or all(fam.belegt(f"{tag}d_{m}_r{r}", "<") for m in m_star)
                # own seed clause of the row: in no seed does the lead reach half of the gap
                lead_small[r] = all(f"{tag}d_{m}_r{r}" in fam.tests
                                    and fam.tests[f"{tag}d_{m}_r{r}"].every_seed("<", null=MAJORITY) for m in m_star)
            out["details"].setdefault("ranks", {})[r] = {"recovers_majority": majority[r], "recovery_below_half": below[r],
                                                         "beats_control": beats.get(r), "cannot_carry": cannot.get(r),
                                                         "lead_below_half_gap_in_every_seed": lead_small.get(r)}
        carrying = [r for r in RANKS if majority.get(r) and beats.get(r)]
        # "r* ist der kleinste tragende Rang. Er steht nur fest, wenn jeder kleinere Rang gelaufen
        # und auswertbar ist oder nach Abschnitt 12 gekürzt wurde. Sonst ist r* unbekannt, und der
        # Teil „Pfad“ der Bedingung Unterraum ist unklar."  Auswertbar: path arm and control count
        # in this reading (ran with its KL, cap holds, trained out).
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
        out["details"]["carrying_ranks"] = carrying
        out["details"]["ranks_cut"] = sorted(cut)
        out["details"]["ranks_usable"] = {r: {"path": path_ok[r], "control": ctrl_ok[r]} for r in RANKS}

    # ---- E4 few components
    if "few_components" in rd.conditions:
        if blk is None:
            out["states"]["few_components"] = UNCLEAR
        else:
            m_d = [m for m in MEASURES if fam.belegt(f"{tag}S_{m}", ">") and not fam.belegt(f"{tag}SK_{m}", "<")]
            dispensable = all(fam.shown(f"{tag}SK_{m}", "<") for m in MEASURES)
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
        # nicht widerlegt"; E3 and Kapazität depend only on the arms named there, and a worse
        # trained budget arm makes their refutation hold all the more.  The same if it is unknown
        # whether A2 is trained out ("Fehlende Werte": the premise is not given).
        withdrawn = [c for c, s in out["states"].items() if s == FAIL and c in WITHDRAWN_IF_NOT_TRAINED_OUT]
        out["states"] = {c: (UNCLEAR if c in withdrawn else s) for c, s in out["states"].items()}
        out["details"]["refutations_withdrawn_not_trained_out"] = withdrawn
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

    A draw counts if removing its sets raises the attention KL by more than 0.1 % of KA(A2) and
    its residual damage at c(seed) is known (both values finite).  Specific: over all seeds
    fewer than 5 %, and in no seed more than 10 %, of the counting draws have, at the stage
    c(seed), a residual damage at most as large as the dense blocks' of that seed.  Only the
    seeds with a dense block take part.  Not testable when, over these seeds, fewer than half of
    the PLANNED draws (n_draws per seed) count or none counts in one of them, when c(seed) is
    undefined in one of them, when the residual of the blocks themselves is unknown, or when in
    one of them blocks with more than half of its dense credit have no comparison set (or that
    share is unknown).  ``specific`` is None when this cannot be tested."""
    nb = bundle.get("neighbors")
    out = {"specific": None, "testable": False, "reason": None}
    if nb is None:
        return {**out, "reason": "no neighbour draws"}
    with_block = [s for s, h in enumerate(_has_block(blk)) if h]
    if not with_block:
        return {**out, "reason": "no seed has a dense block"}
    if any(c_seed[s] is None for s in with_block):
        return {**out, "reason": "c(σ) is not defined in a seed with a dense block"}
    dmg = nb.get("ka_damage")                       # [S, n <= n_draws, n_stage - 1] or None
    if dmg is None:
        return {**out, "reason": "the neighbour draws are not in the planned form"}
    planned = bundle["design"].get("n_draws", N_DRAWS)
    ka = np.asarray(blk["kl_stage"]["KA"], dtype=np.float64)
    floor = NOISE_REL * ka[:, 0].mean()
    n_le = n_count = 0
    per_seed = []
    for s in with_block:
        c = c_seed[s]
        stage = STAGES.index(STAGE_OF_RANK[c])
        own_none, own = _damage(blk, "KA", "none")[s].mean(), _damage(blk, "KA", STAGE_OF_RANK[c])[s].mean()
        if not (np.isfinite(own_none) and np.isfinite(own)):
            return {**out, "reason": "the residual damage of the dense blocks is unknown in a seed"}
        if not own_none > 0:
            return {**out, "reason": "removing the dense blocks does not raise the attention KL in some seed"}
        removal, residual = dmg[s, :, 0], dmg[s, :, stage - 1]
        counts = np.isfinite(removal) & np.isfinite(residual) & (removal > floor)
        with np.errstate(divide="ignore", invalid="ignore"):
            rho = residual / removal
        le = counts & (rho <= own / own_none)
        per_seed.append({"seed_index": s, "counting": int(counts.sum()), "at_most_block": int(le.sum()),
                         "share": float(le.sum() / counts.sum()) if counts.any() else float("nan"),
                         "rho_block": float(own / own_none)})
        n_le, n_count = n_le + int(le.sum()), n_count + int(counts.sum())
    n_planned = planned * len(with_block)
    out.update(per_seed=per_seed, n_draws=int(n_planned), n_draws_stored=int(dmg.shape[1] * len(with_block)),
               n_counting=n_count)
    uncovered = nb.get("uncovered_share")
    if uncovered is None or not np.isfinite(uncovered[with_block]).all():
        # "Fehlt diese Angabe, ist die Spezifität nicht prüfbar." (one value per seed with a block)
        return {**out, "reason": "the share of the dense credit without comparison set is missing"}
    out["uncovered_share"] = uncovered.tolist()
    if n_count < 0.5 * n_planned:
        return {**out, "reason": "fewer than half of the planned draws count"}
    if any(p["counting"] == 0 for p in per_seed):       # "... oder in einem dieser Seeds keine"
        return {**out, "reason": "no draw counts in some seed"}
    if np.any(uncovered[with_block] > 0.5):
        return {**out, "reason": "blocks with more than half of the dense credit have no comparison set"}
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


def subspace_state(bundle: dict, r_star: int | None, seeds_with_block: list[int], boot_seed: int = 0,
                   block_arm_trained_out: bool | None = True) -> dict:
    """The condition "the seeds find the same function" (section 5, Unterraum).  A budget arm
    that is not trained out (or of which that is unknown) cannot refute it through its block.
    Without r* (none carries, or r* is unknown) the part "Pfad" is unclear.

    For the block, "every seed pair" means the pairs in which both seeds have a dense block, in
    both rows (met and refuted), and the block needs a dense block in at least two seeds.  For
    the path every pair counts."""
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
            # None: not the planned n_nb_f values, so "über allen Werten der Nachbarn" is unknown
            values = sub["neighbors"][p]
            out["neighbors"][p] = None if values is None else [f_value(s)["value"] for s in values]
        if r_star is not None and p in sub.get("path", {}).get(r_star, {}):
            out["path"][p] = f(sub["path"][r_star][p])
        if r_star is not None and p in sub.get("path_full", {}).get(r_star, {}):
            out["path_full"][p] = f_value(sub["path_full"][r_star][p])

    def all_pairs(part: str, test, which: list[str]) -> bool:
        return bool(which) and all(p in out[part] and test(out[part][p]) for p in which)

    block_ok = len(seeds_with_block) >= 2            # precondition of the block
    block_same = block_ok and all_pairs("block", lambda v: v["lo"] >= F_SAME, block_pairs)
    path_same = r_star is not None and all_pairs("path", lambda v: v["lo"] >= F_SAME, pairs)
    above_neighbors = block_ok and bool(block_pairs) and all(
        p in out["block"] and out["neighbors"].get(p) and np.all(out["block"][p]["value"] > np.asarray(out["neighbors"][p]))
        for p in block_pairs)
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
        cap               {arm: {"dense_credit": [S, 2], "frac_over": [S, 2]}}
        budget            {arm: {"active_ratio_stream": [S, 2], "head_ratio_max": [S, 2], "active_ratio_eval": [S, 2]}}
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
    arm5 = _arm(bundle, b5)
    one = arm5 is not None and len(arm5["seeds"]) == 1
    return {
        "cap5": [Reading("cap5", ("dauerfeuer", "gap", "few_components"), c5, b5, one_seed_ok=one)],
        "windows": [Reading("windows_shifted", ("gap", "recovery", "beats_capacity"), cap, budget, kl="shifted",
                            other_start=dense),
                    Reading("windows_late", ("gap",), cap, budget, kl="late", other_start=dense)],
        "dense_by_window": [Reading(f"dense_{b}", ("dauerfeuer", "few_components"), cap, budget, block=b,
                                    other_start=dense) for b in ("win512", "win1024", "stream")],
        "dense_by_threshold": [Reading(f"dense_{b}", ("dauerfeuer", "few_components"), cap, budget, block=b,
                                       other_start=dense) for b in ("thr10", "thr50")],
        "start": [Reading("start", ("dauerfeuer", "gap", "few_components"), cap, dense)],
    }


def _variant_ran(bundle: dict, name: str, readings: list[Reading]) -> bool:
    """Did the variant run?  "Eine Variante ist gelaufen, wenn ihre eigenen Arme gelaufen sind
    (Deckel 5 %: A1c5 und A2c5, mit bestandenem „Deckel hält“ und „Budget-Parität“; Startpunkt:
    A2dense) und jede Größe vorliegt, die ihre Lesarten von den Armen lesen, die gelaufen sind"
    (section 6).  So: the cap and budget arm of every reading ran with the same seeds and have
    both measures of the reading's KL; its blocks are decomposed, with every value that E1 and
    E4 read known (:func:`decomposition_unknown`: in a seed with a dense block all of them, in a
    seed without one the credit denominator and the intact KL); and for the windows every path
    arm and control that ran in the main analysis (primary KL, cap holds, trained out; after a
    cut only those that exist) has both measures of the shifted KL.  The start variant also
    needs A2dense's budget parity (a violated parity is the case of "gilt als gelaufen, ohne zu
    widersprechen") and its objective against A2's ("Ein „widerlegt“ von A2dense zählt nur, wenn
    sein Trainingsziel nicht höher ist als das von A2"; "Fehlen Ergebnisse von A2dense, ist die
    Variante nicht gelaufen"): if either is unknown, the variant did not run (section 4, "Fehlende
    Werte": "eine Variante, die sie braucht, ist nicht gelaufen")."""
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
            for r in RANKS:
                for a in (d["path"].get(r), d["capacity"].get(r)):
                    if usable(bundle, a, rd.cap, "primary", rd.one_seed_ok) and any(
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
    """Section 7, "Geglättet": the caveat holds if the smoothed gap at the end is below half of
    its value at 75 % of the steps; not if the gap at 75 % is not positive.  None without the
    numbers (the caveat could not be checked)."""
    g = bundle.get("training_gap")
    g = g if isinstance(g, dict) else {}
    at_75, at_end = _scalar(g.get("gap_75")), _scalar(g.get("gap_end"))
    if at_75 is None or at_end is None:
        return None
    return bool(at_75 > 0 and at_end < GAP_SHRINK * at_75)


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


def caveats_not_checked(bundle: dict, main_details: dict | None = None, sub: dict | None = None,
                        seeds_with_block=(), fam: Family | None = None, readable: dict | None = None) -> list[str]:
    """Caveats fixed in advance whose trigger could not be checked for lack of numbers: a number
    the trigger reads is unknown, and no known number already sets the caveat off.  Section 7
    says it for the gap in the training objective ("Fehlen die protokollierten Werte, ist er
    nicht geprüft, und der Bericht nennt ihn als ungeprüft"); an unknown value never counts
    (section 4), so the same holds for every caveat.  Reported next to the caveats; like them
    they do not change the verdict.  ``main_details``, ``sub``, ``seeds_with_block``, ``fam`` and
    ``readable``: the main reading's details, the subspace result, the seeds of A2 with a dense
    block, the main family and E5 per rank, for the caveats that need M*, r*, F, the dense credit
    or E5.  The caveats on numbers of the measuring chain are checked on a prepared bundle only."""
    out = []
    main_details = main_details or {}
    if PREPARED in bundle:
        d, ch = bundle["design"], bundle.get("chain") or {}
        if (ch.get("calibration") or {}).get("outside_factor3") is None:
            out.append("Vorbehalt nicht prüfbar: Ob ein Kalibrierungswert außerhalb eines Faktors 3 der Quelle liegt, "
                       "ist unbekannt.")
        if d.get("budget_dense_start") and parity_ok(bundle, d["budget_dense_start"]) is None:
            out.append("Vorbehalt nicht prüfbar: Ob A2dense die Budget-Parität einhält, ist unbekannt.")
        if (ch.get("budget") or {}).get(d["budget"]) is None:
            out.append("Vorbehalt nicht prüfbar: Die aktiven Neuronen von A2 gegenüber A1 auf den Auswertungsdokumenten "
                       "fehlen.")
    if training_gap_shrinks(bundle) is None:
        out.append("Vorbehalt nicht prüfbar: Die Lücke im Trainingsziel (geglättet, bei 75 % und am Ende) fehlt.")
    if main_details.get("r_star_unknown"):
        out.append("Vorbehalte nicht prüfbar, die r* brauchen: Ein Rang trägt, aber r* ist unbekannt, weil ein "
                   "kleinerer Rang weder gelaufen und auswertbar ist noch nach Abschnitt 12 gekürzt wurde.")
    blocks = (bundle.get("blocks") or {}).get((bundle.get("design") or {}).get("budget"), {})
    if "primary" in blocks and "thr50" in blocks and not all(
            np.isfinite(_dc_num(blocks[k]).sum()) for k in ("primary", "thr50")):
        out.append("Vorbehalt nicht prüfbar: Der Credit der dichten Neuronen (primär oder ab 50 %) ist nicht "
                   "für jedes Dokument bekannt.")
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
        dc, dc50 = (float(_dc_num(blocks[k]).sum()) for k in ("primary", "thr50"))
        if dc > 0 and dc50 < 0.5 * dc:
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
    b = (ch.get("budget") or {}).get(d["budget"])
    if b is not None and np.any(b["active_ratio_eval"] > CHAIN_LIMITS["active_ratio_eval_note"]):
        notes.append("Im Auswertungsfenster ist das Budget nicht gleich.")
    if training_gap_shrinks(bundle):
        notes.append("Die Lücke schrumpft noch; mehr Training könnte sie schließen.")
    # "Ein Arm einer Variante lief mit einem Seed": the variants' own arms (section 6: A1c5 and
    # A2c5, A2dense), whether or not the variant counts as run
    own = (d.get("alt_cap"), d.get("alt_budget"), d.get("budget_dense_start"))
    if any(_arm(bundle, a) is not None and len(_arm(bundle, a)["seeds"]) == 1 for a in own):
        notes.append("Kontrolle mit einem Seed.")
    # "A2dense hält die Budget-Parität nicht ein", whether or not the start variant ran
    if parity_ok(bundle, d.get("budget_dense_start")) is False:
        notes.append("Der Startpunkt des Budget-Arms ist nicht geprüft.")
    return list(dict.fromkeys(notes))


def analyse(bundle: dict, *, reps: int = 100_000, reps_median: int = 10_000, boot_seed: int = 0) -> dict:
    """Everything of sections 5 to 7: estimates, families, states, caveats and the verdict.

    Missing or malformed quantities do not raise (section 4, "Fehlende Werte"; see
    :func:`prepare`): they make tests not computable, checks not passed and variants not run,
    and the result lists them under ``input_problems``.  Only a bundle that is malformed as a
    whole raises (a ValueError naming the section)."""
    bundle = prepare(bundle)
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
                res = reading_states(vfam, rd, bundle)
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
        "input_problems": list(bundle[PREPARED]["problems"]),
    }
