"""Endpoints, conditions and the verdict from stored per-document numbers (numpy only, no GPU).

Literal implementation of ``docs/praeregistrierung.md``, sections 3 to 7.  Where code and text
disagree, the text holds.  Nothing here reads a file: :func:`analyse` takes a ``bundle`` of
plain arrays, which ``dauerfeuer/collect.py`` assembles from the result files.

The bundle
----------
``S`` seeds of an arm, ``D`` evaluation documents, measures ``m`` in :data:`MEASURES`::

    seeds     list of the design's seeds
    design    arm names by role: cap, budget, budget_dense_start, linear, alt_cap, alt_budget (str),
              path, capacity ({rank: arm} for the ranks 0, 1, 2, 4, 8)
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
              intact value at every stage and zeros in ``dc_num``
    neighbors {"ka_damage": [S, n_draws, n_stage - 1]  mean over documents of KA(set replaced)
                                                        minus KA(intact), stages as STAGES[1:]
               "uncovered_share": [S]}                  share of the dense credit in blocks for
                                                        which no comparison set could be drawn
    subspace  {"block": {pair: sums}, "block_full": {pair: sums}, "neighbors": {pair: [sums, ...]},
               "path": {rank: {pair: sums}}, "path_full": {rank: {pair: sums}},
               "block_vs_path": {rank: {seed: sums}}}
              pair = "s1-s2"; sums = {"xy": [n], "xx": [n], "yy": [n]} per document
    links     {arm: {seed: {"doc": [L], "cancellation": [L], "n80": [L]}}}  NaN = not defined;
              links of all arms of a seed are aligned
    chain     raw numbers of the measuring chain, see :func:`chain_states`
    training  {"gap_ratio_last_quarter": float}  optional, for a caveat

Everything optional may be missing; what cannot be computed establishes nothing.
"""

from __future__ import annotations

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

CHAIN_LIMITS = {
    "adapter_rel_err": 2e-4, "identity_kl": 1e-6, "linear_rel": 0.10, "credit_arith": 1e-3,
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


def _add_mean(fam: Family, key: str, per_seed_doc: np.ndarray, W: np.ndarray, null: float) -> None:
    x = np.asarray(per_seed_doc, dtype=np.float64)
    fam.add(key, stats.estimate_ratio(_seedmean(x), None, W, null=null), x.mean(axis=1))


def _add_ratio(fam: Family, key: str, num: np.ndarray, den: np.ndarray, W: np.ndarray, null: float) -> None:
    num, den = np.asarray(num, dtype=np.float64), np.asarray(den, dtype=np.float64)
    fam.add(key, stats.estimate_ratio(_seedmean(num), _seedmean(den), W, null=null), num.mean(axis=1), den.mean(axis=1))


def _criterion(a, b, one_seed_ok: bool = False) -> bool:
    """Seed criterion for two paired series of seed values.  For a control arm that ran with one
    seed after a cut the criterion is dropped (``one_seed_ok``)."""
    met = stats.seed_criterion(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64))["met"]
    if met is None:
        return bool(one_seed_ok and len(np.atleast_1d(a)) == 1)
    return bool(met)


# --------------------------------------------------------------------------- access to the bundle
def _arm(bundle: dict, name: str | None) -> dict | None:
    return bundle.get("arms", {}).get(name) if name else None


def _kl(bundle: dict, name: str | None, reading: str, m: str) -> np.ndarray | None:
    arm = _arm(bundle, name)
    if arm is None or reading not in arm.get("kl", {}) or m not in arm["kl"][reading]:
        return None
    return np.asarray(arm["kl"][reading][m], dtype=np.float64)


def _same_seeds(bundle: dict, *names: str) -> bool:
    arms = [_arm(bundle, n) for n in names]
    return all(a is not None for a in arms) and all(list(a["seeds"]) == list(arms[0]["seeds"]) for a in arms)


def cap_ok(bundle: dict, name: str) -> bool | None:
    """'Deckel hält' for one capped arm: dense neurons carry at most 1 % of the credit per side
    and at most 1 % of the neurons lie above 1.15 times the cap on the held-out stream, in
    every seed.  None if the numbers are missing."""
    c = bundle.get("chain", {}).get("cap", {}).get(name)
    if c is None:
        return None
    return bool(np.all(np.asarray(c["dense_credit"]) <= CHAIN_LIMITS["cap_dense_credit"])
                and np.all(np.asarray(c["frac_over"]) <= CHAIN_LIMITS["cap_frac_over"]))


def parity_ok(bundle: dict, name: str) -> bool | None:
    """Budget parity of one budget arm against the arm its budget comes from."""
    b = bundle.get("chain", {}).get("budget", {}).get(name)
    if b is None:
        return None
    return bool(np.all(np.asarray(b["active_ratio_stream"]) <= CHAIN_LIMITS["active_ratio_stream"])
                and np.all(np.asarray(b["head_ratio_max"]) <= CHAIN_LIMITS["head_ratio"])
                and np.all(np.asarray(b["active_ratio_eval"]) <= CHAIN_LIMITS["active_ratio_eval"]))


def _objective_higher(bundle: dict, name: str, than: str, one_seed_ok: bool = False) -> bool:
    """Is the held-out training objective of ``name`` higher than that of ``than``, with the
    seed criterion met?"""
    a, b = _arm(bundle, name), _arm(bundle, than)
    if a is None or b is None or not _same_seeds(bundle, name, than):
        return False
    oa, ob = np.asarray(a["objective"], dtype=np.float64), np.asarray(b["objective"], dtype=np.float64)
    if np.isnan(oa).any() or np.isnan(ob).any():
        return False
    return bool(oa.mean() > ob.mean() and _criterion(oa, ob, one_seed_ok))


def usable(bundle: dict, name: str | None, cap: str, reading: str = "primary", one_seed_ok: bool = False) -> bool:
    """A path or capacity arm counts for its rank only if it ran (with the KL of this reading),
    its cap holds and it is trained out (its objective is not above the cap arm's by the seed
    criterion).  A cap check without numbers counts as not passed."""
    if _arm(bundle, name) is None or not _same_seeds(bundle, name, cap):
        return False
    if any(_kl(bundle, name, reading, m) is None for m in MEASURES):
        return False
    if cap_ok(bundle, name) is not True:
        return False
    return not _objective_higher(bundle, name, cap, one_seed_ok)


def trained_out(bundle: dict, budget: str, cap: str, other_start: str | None = None, one_seed_ok: bool = False) -> bool:
    """A budget arm contains its cap arm as a special case.  It is NOT trained out if its
    held-out objective is above the cap arm's with the seed criterion met, or if the other
    budget arm (same budget, other starting point) holds budget parity and reaches a lower
    objective in that sense.  An arm that is not trained out refutes nothing."""
    if _objective_higher(bundle, budget, cap, one_seed_ok):
        return False
    if other_start and parity_ok(bundle, other_start) is True and _objective_higher(bundle, budget, other_start):
        return False
    return True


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


def _damage(blk: dict, m: str, stage: str) -> np.ndarray:
    """S_m(stage) per seed and document: KL with the block replaced minus KL of the intact arm."""
    x = np.asarray(blk["kl_stage"][m], dtype=np.float64)
    return x[:, STAGES.index(stage)] - x[:, 0]


def add_tests(fam: Family, rd: Reading, bundle: dict, W: np.ndarray) -> None:
    """Add the tests of the reading's conditions to the family (keys prefixed by its label)."""
    tag = rd.label + ":"
    design = bundle["design"]
    pair = _same_seeds(bundle, rd.cap, rd.budget)
    blk = _block(bundle, rd)
    if "dauerfeuer" in rd.conditions and blk is not None:
        num, den = np.asarray(blk["dc_num"], dtype=np.float64), np.asarray(blk["dc_den"], dtype=np.float64)
        den = np.broadcast_to(den, (num.shape[0], num.shape[-1]))
        for i, side in enumerate(SIDES):
            _add_ratio(fam, f"{tag}DC_{side}", num[:, i], den, W, DC_MIN)
    for m in MEASURES:
        k1, k2 = _kl(bundle, rd.cap, rd.kl, m), _kl(bundle, rd.budget, rd.kl, m)
        have = pair and k1 is not None and k2 is not None
        if "gap" in rd.conditions and have:
            _add_mean(fam, f"{tag}L_{m}", k1 - k2, W, 0.0)
            _add_ratio(fam, f"{tag}l_{m}", k1 - k2, k1, W, SESOI)
        for r in RANKS:
            ka = _kl(bundle, design["path"].get(r), rd.kl, m)
            kc = _kl(bundle, design["capacity"].get(r), rd.kl, m)
            if "recovery" in rd.conditions and have and ka is not None and _same_seeds(bundle, rd.cap, design["path"][r]):
                _add_ratio(fam, f"{tag}R_{m}_r{r}", k1 - ka, k1 - k2, W, MAJORITY)
            if ("beats_capacity" in rd.conditions and have and ka is not None and kc is not None
                    and _same_seeds(bundle, rd.cap, design["path"][r], design["capacity"][r])):
                _add_mean(fam, f"{tag}D_{m}_r{r}", kc - ka, W, 0.0)
                _add_ratio(fam, f"{tag}d_{m}_r{r}", kc - ka, k1 - k2, W, SESOI)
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
    has_block = None if blk is None else np.asarray(blk["n_dense"]).sum(axis=1) > 0     # [S]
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
            out["details"]["dauerfeuer"] = {"n_dense": np.asarray(blk["n_dense"]).tolist(),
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
        b = bundle.get("chain", {}).get("budget", {}).get(rd.budget)
        uses_budget = b is not None and bool(np.all(np.asarray(b["active_ratio_stream"]) >= BUDGET_USED))
        small = all(fam.shown(f"{tag}l_{m}", "<") for m in MEASURES)
        if m_star and not negative:
            state = PASS
        elif small and trained and uses_budget and not negative:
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
        r_star = min(carrying) if carrying else None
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
        elif r_star is not None:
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
    if not trained:   # "Ein nicht austrainierter Arm widerlegt nichts."
        withdrawn = [c for c, s in out["states"].items() if s == FAIL]
        out["states"] = {c: (UNCLEAR if s == FAIL else s) for c, s in out["states"].items()}
        out["details"]["refutations_withdrawn_not_trained_out"] = withdrawn
    return out


def component_counts(blk: dict, m_d: list[str]) -> list[int | None]:
    """c(seed): the smallest replacement stage (0 = mean, 1, 2, 4, 8) that leaves at most 10 %
    of the removal damage for every measure in M_D; None if there is none (or no block)."""
    n_seeds = np.asarray(blk["n_dense"]).shape[0]
    has = np.asarray(blk["n_dense"]).sum(axis=1) > 0
    out: list[int | None] = []
    for s in range(n_seeds):
        found = None
        if m_d and has[s]:
            for j in RANKS:
                if all(_damage(blk, m, STAGE_OF_RANK[j])[s].mean() <= SESOI * _damage(blk, m, "none")[s].mean() for m in m_d):
                    found = j
                    break
        out.append(found)
    return out


def neighbor_specificity(bundle: dict, blk: dict, c_seed: list[int | None]) -> dict:
    """Section 6, "Nachbarn": is being replaceable specific to the dense neurons?

    A draw counts if removing its sets raises the attention KL by more than the noise floor.
    Specific: over all seeds fewer than 5 %, and in no seed more than 10 %, of the counting
    draws have, at the stage c(seed), a residual damage at most as large as the dense blocks'.
    ``specific`` is None when this cannot be tested."""
    nb = bundle.get("neighbors")
    out = {"specific": None, "testable": False, "reason": None}
    if nb is None:
        return {**out, "reason": "no neighbour draws"}
    if any(c is None for c in c_seed):
        return {**out, "reason": "no stage reaches 10 % of the removal damage in some seed"}
    dmg = np.asarray(nb["ka_damage"], dtype=np.float64)                 # [S, n_draws, n_stage - 1]
    ka = np.asarray(blk["kl_stage"]["KA"], dtype=np.float64)
    floor = NOISE_REL * ka[:, 0].mean()
    n_le = n_count = 0
    per_seed = []
    for s, c in enumerate(c_seed):
        stage = STAGES.index(STAGE_OF_RANK[c])
        own_none, own = _damage(blk, "KA", "none")[s].mean(), _damage(blk, "KA", STAGE_OF_RANK[c])[s].mean()
        if not own_none > 0:
            return {**out, "reason": "removing the dense blocks does not raise the attention KL in some seed"}
        counts = dmg[s, :, 0] > floor
        with np.errstate(divide="ignore", invalid="ignore"):
            rho = dmg[s, :, stage - 1] / dmg[s, :, 0]
        le = counts & (rho <= own / own_none)
        per_seed.append({"counting": int(counts.sum()), "at_most_block": int(le.sum()),
                         "share": float(le.sum() / counts.sum()) if counts.any() else float("nan"),
                         "rho_block": float(own / own_none)})
        n_le, n_count = n_le + int(le.sum()), n_count + int(counts.sum())
    out.update(per_seed=per_seed, n_draws=int(dmg.shape[0] * dmg.shape[1]), n_counting=n_count)
    uncovered = np.asarray(nb.get("uncovered_share", np.zeros(len(c_seed))), dtype=np.float64)
    out["uncovered_share"] = uncovered.tolist()
    if n_count < 0.5 * dmg.shape[0] * dmg.shape[1]:
        return {**out, "reason": "fewer than half of the draws count"}
    if np.any(uncovered > 0.5):
        return {**out, "reason": "blocks with more than half of the dense credit have no comparison set"}
    pooled = n_le / n_count
    worst = max((p["share"] for p in per_seed if p["counting"]), default=0.0)
    return {**out, "testable": True, "pooled_share": float(pooled), "worst_seed_share": float(worst),
            "specific": bool(pooled < NEIGHBOR_POOLED and worst <= NEIGHBOR_SEED)}


# --------------------------------------------------------------------------- subspace (function across seeds)
def f_value(sums: dict, W: np.ndarray | None = None) -> dict:
    """F = sum xy / sqrt(sum xx * sum yy) from per-document sums, with a 95 % bootstrap interval
    over the documents.  Without a defined value in every replicate there is no interval."""
    xy, xx, yy = (np.asarray(sums[k], dtype=np.float64) for k in ("xy", "xx", "yy"))
    den = xx.sum() * yy.sum()
    value = float(xy.sum() / np.sqrt(den)) if den > 0 else float("nan")
    lo = hi = float("nan")
    if W is not None and den > 0:
        with np.errstate(divide="ignore", invalid="ignore"):
            boot = (W @ xy) / np.sqrt((W @ xx) * (W @ yy))
        if np.isfinite(boot).all():
            lo, hi = (float(v) for v in np.percentile(boot, [2.5, 97.5]))
    return {"value": value, "lo": lo, "hi": hi}


def subspace_state(bundle: dict, r_star: int | None, seeds_with_block: list[int], boot_seed: int = 0,
                   block_arm_trained_out: bool = True) -> dict:
    """The condition "the seeds find the same function" (section 5, Unterraum).  A budget arm
    that is not trained out cannot refute it through its block."""
    sub = bundle.get("subspace")
    out: dict = {"state": UNCLEAR, "block": {}, "path": {}, "neighbors": {}, "block_full": {}, "path_full": {}}
    if not sub:
        return {**out, "reason": "no subspace comparison"}
    seeds = list(bundle["seeds"])
    pairs = [f"{a}-{b}" for i, a in enumerate(seeds) for b in seeds[i + 1:]]
    block_pairs = [f"{a}-{b}" for i, a in enumerate(seeds) for b in seeds[i + 1:]
                   if a in seeds_with_block and b in seeds_with_block]
    weights: dict[int, np.ndarray] = {}

    def f(sums: dict) -> dict:
        n = len(sums["xy"])
        if n not in weights:
            weights[n] = stats.bootstrap_weights(n, F_BOOT_REPS, seed=boot_seed)
        return f_value(sums, weights[n])

    for p in pairs:
        if p in sub.get("block", {}):
            out["block"][p] = f(sub["block"][p])
        if p in sub.get("block_full", {}):
            out["block_full"][p] = f_value(sub["block_full"][p])
        if p in sub.get("neighbors", {}):
            out["neighbors"][p] = [f_value(s)["value"] for s in sub["neighbors"][p]]
        if r_star is not None and p in sub.get("path", {}).get(r_star, {}):
            out["path"][p] = f(sub["path"][r_star][p])
        if r_star is not None and p in sub.get("path_full", {}).get(r_star, {}):
            out["path_full"][p] = f_value(sub["path_full"][r_star][p])

    def all_pairs(part: str, test, which: list[str]) -> bool:
        return bool(which) and all(p in out[part] and test(out[part][p]) for p in which)

    block_same = all_pairs("block", lambda v: v["lo"] >= F_SAME, pairs)
    path_same = r_star is not None and all_pairs("path", lambda v: v["lo"] >= F_SAME, pairs)
    above_neighbors = bool(pairs) and all(
        p in out["block"] and out["neighbors"].get(p) and np.all(out["block"][p]["value"] > np.asarray(out["neighbors"][p]))
        for p in pairs)
    block_other = (block_arm_trained_out and len(seeds_with_block) >= 2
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
    against ``ref``, on the links where the quantity is defined in both arms."""
    la, lr = bundle.get("links", {}).get(arm), bundle.get("links", {}).get(ref)
    if not la or not lr or sorted(la) != sorted(lr):
        return stats.not_computable(null=SESOI)
    pa, pr, ba, br = [], [], [], []
    for seed in sorted(la):
        va, vr = np.asarray(la[seed][quantity], dtype=np.float64), np.asarray(lr[seed][quantity], dtype=np.float64)
        doc = np.asarray(la[seed]["doc"])
        if va.shape != vr.shape or not np.array_equal(doc, np.asarray(lr[seed]["doc"])):
            raise ValueError(f"links of {arm} and {ref} are not aligned in seed {seed}")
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
    design = bundle["design"]
    for r in RANKS:
        arm = design["path"].get(r)
        if _arm(bundle, arm) is None:
            continue
        for q in ("cancellation", "n80"):
            est = _link_change(bundle, arm, design["cap"], q, Wm)
            if est.n_boot:
                fam.add(f"E5:{q}_r{r}", est, np.array([est.value]))


def readability(fam: Family) -> dict:
    out = {}
    for r in RANKS:
        keys = [f"E5:{q}_r{r}" for q in ("cancellation", "n80")]
        if not all(k in fam.tests for k in keys):
            continue
        worse = any(fam.belegt(k, ">") for k in keys)
        not_worse = all(fam.belegt(k, "<") for k in keys)
        out[r] = "schlechter lesbar" if worse else "nicht schlechter lesbar" if not_worse else "offen"
    return out


# --------------------------------------------------------------------------- measuring chain
def chain_states(bundle: dict) -> tuple[dict[str, str], dict]:
    """The checks of section 6, "Messkette".  A check without its numbers is ``na`` (the rule
    treats it as not passed).  Expected in ``bundle["chain"]``::

        adapter_rel_err   largest relative deviation of the rebuilt forward pass from the native logits
        data_ok           same configuration and tokens everywhere, no evaluation text in the pool
        identity_kl       {m: KL of the exact-identity initialisation}
        scale             {"KN_mean_ablation": x, "KA_uniform": y}
        noise_native      {m: KL between two passes of the native model}
        noise_arm         {arm: {m: [S]}} largest change of a document mean between two passes
        credit_arith      {arm: [S]} largest |sum of pairs - centred logit| / sum |C| over strong links
        cap               {arm: {"dense_credit": [S, 2], "frac_over": [S, 2]}}
        budget            {arm: {"active_ratio_stream": [S, 2], "head_ratio_max": [S, 2], "active_ratio_eval": [S, 2]}}
        calibration       {"passed": bool, "outside_factor3": bool}
    """
    ch, design = bundle.get("chain", {}), bundle["design"]
    cap, budget, lin = design["cap"], design["budget"], design.get("linear")
    seeds = list(bundle["seeds"])
    states: dict[str, str] = {}
    info: dict = {}

    def put(key: str, ok: bool | None, **details) -> None:
        states[key] = NA if ok is None else PASS if ok else FAIL
        info[key] = details

    complete = all(_arm(bundle, a) is not None and list(_arm(bundle, a)["seeds"]) == seeds for a in (cap, budget))
    put("completeness", complete)
    k1 = {m: _kl(bundle, cap, "primary", m) for m in MEASURES}
    ref = {m: float(k1[m].mean()) for m in MEASURES} if all(v is not None for v in k1.values()) else None

    v = ch.get("adapter_rel_err")
    put("adapter", None if v is None else bool(v < CHAIN_LIMITS["adapter_rel_err"]), rel_err=v)
    put("data", ch.get("data_ok"))
    v = ch.get("identity_kl")
    put("known_answer_identity", None if v is None else all(v[m] < CHAIN_LIMITS["identity_kl"] for m in MEASURES), kl=v)

    klin = {m: _kl(bundle, lin, "primary", m) for m in MEASURES}
    if ref is None or any(x is None for x in klin.values()) or not _same_seeds(bundle, cap, lin):
        put("known_answer_linear", None)
    else:
        worst = {m: float(klin[m].mean(axis=1).max() / ref[m]) for m in MEASURES}
        put("known_answer_linear", all(w <= CHAIN_LIMITS["linear_rel"] for w in worst.values()), worst_relative=worst)

    v = ch.get("credit_arith", {})
    if cap in v and budget in v:
        worst = float(max(np.max(v[cap]), np.max(v[budget])))
        put("credit_arithmetic", worst <= CHAIN_LIMITS["credit_arith"], worst=worst)
    else:
        put("credit_arithmetic", None)

    v = ch.get("scale")
    if v is None or ref is None:
        put("scale", None)
    else:
        put("scale", bool(np.all(k1["KN"].mean(axis=1) < v["KN_mean_ablation"]) and np.all(k1["KA"].mean(axis=1) < v["KA_uniform"])),
            **v)

    nat, arms_noise = ch.get("noise_native"), ch.get("noise_arm", {})
    judged = [a for a in [cap, budget, *design["path"].values(), *design["capacity"].values()] if _arm(bundle, a) is not None]
    if nat is None or ref is None or any(a not in arms_noise for a in judged):
        put("noise_floor", None)
    else:
        rel = {a: {m: float(np.max(arms_noise[a][m]) / ref[m]) for m in MEASURES} for a in judged}
        ok = all(nat[m] < NOISE_REL * ref[m] for m in MEASURES) and all(x <= NOISE_REL for d in rel.values() for x in d.values())
        put("noise_floor", ok, native={m: float(nat[m] / ref[m]) for m in MEASURES}, arms=rel)

    put("cap_holds", cap_ok(bundle, cap))
    put("budget_parity", parity_ok(bundle, budget))
    cal = ch.get("calibration")
    put("calibration", None if cal is None else bool(cal.get("passed")), **(cal or {}))
    return states, info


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
        "dense_by_window": [Reading(f"dense_{b}", ("dauerfeuer", "few_components"), cap, budget, block=b)
                            for b in ("win512", "win1024", "stream")],
        "dense_by_threshold": [Reading(f"dense_{b}", ("dauerfeuer", "few_components"), cap, budget, block=b)
                               for b in ("thr10", "thr50")],
        "start": [Reading("start", ("dauerfeuer", "gap", "few_components"), cap, dense)],
    }


def _variant_ran(bundle: dict, name: str, readings: list[Reading]) -> bool:
    """Did the variant run?  Its arms exist with complete files, its blocks are decomposed, and
    the 5 % pair holds its own cap and budget."""
    for rd in readings:
        if _arm(bundle, rd.cap) is None or _arm(bundle, rd.budget) is None or not _same_seeds(bundle, rd.cap, rd.budget):
            return False
        if rd.kl not in _arm(bundle, rd.cap)["kl"] or rd.kl not in _arm(bundle, rd.budget)["kl"]:
            return False
        if ({"dauerfeuer", "few_components"} & set(rd.conditions)) and _block(bundle, rd) is None:
            return False
    if name == "cap5":
        rd = readings[0]
        return cap_ok(bundle, rd.cap) is True and parity_ok(bundle, rd.budget) is True
    return True


def literal_readings(bundle: dict, main: dict, sub: dict) -> dict:
    """The four "Nein" cases of the brief in their simplest reading, reported without a verdict
    of their own (section 8)."""
    d = bundle["design"]
    blk = bundle.get("blocks", {}).get(d["budget"], {}).get("primary")
    out: dict = {"no_dense_neuron_in_any_seed": None if blk is None else bool((np.asarray(blk["n_dense"]).sum(axis=1) == 0).all())}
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


def caveats(bundle: dict, fam: Family, main: dict, sub: dict, readable: dict, variants: dict, one_seed: bool) -> list[str]:
    """Caveats fixed in advance (section 7).  They stand next to the verdict and do not change it."""
    notes: list[str] = []
    d, ch = bundle["design"], bundle.get("chain", {})
    m_star = main["details"].get("gap", {}).get("M_star", [])
    r_star = main["details"].get("r_star")
    if (ch.get("calibration") or {}).get("outside_factor3"):
        notes.append("Der Nachbau trifft Tabelle 7 nur in der Größenordnung.")
    if any(np.isfinite(v) and v < F_BLOCK_PATH for v in sub.get("block_vs_path", {}).values()):
        notes.append("Der Pfad holt die Lücke auf anderem Weg zurück als der Block.")
    blocks = bundle.get("blocks", {}).get(d["budget"], {})
    if "primary" in blocks and "thr50" in blocks:
        dc, dc50 = (float(np.asarray(blocks[k]["dc_num"], dtype=np.float64).sum()) for k in ("primary", "thr50"))
        if dc > 0 and dc50 < 0.5 * dc:
            notes.append("Das Dauerfeuer besteht überwiegend aus Neuronen, die auf 20 bis 50 % der Tokens feuern.")
    if r_star is not None and readable.get(r_star) == "schlechter lesbar":
        notes.append("Der dichte Pfad macht den sparsamen Teil unlesbarer.")
    blk = blocks.get("primary")
    for m in m_star:
        k1, k2 = _kl(bundle, d["cap"], "primary", m), _kl(bundle, d["budget"], "primary", m)
        gap = float((k1 - k2).mean())
        if blk is not None and float(_damage(blk, m, "r8").mean()) >= gap:
            notes.append("Die lineare Ersetzung kostet mehr als die ganze Lücke.")
        if blk is not None and float(_damage(blk, m, "none").mean()) < gap:
            notes.append("A2 ist auch ohne seine dichten Neuronen treuer als A1; die Lücke stammt nicht allein vom Dauerfeuer.")
        if r_star is not None and fam.value(f"main:R_{m}_r{r_star}") > 1:
            notes.append("Der Pfad-Arm ist treuer als A2.")
    b = ch.get("budget", {}).get(d["budget"])
    if b is not None and np.any(np.asarray(b["active_ratio_eval"]) > CHAIN_LIMITS["active_ratio_eval_note"]):
        notes.append("Im Auswertungsfenster ist das Budget nicht gleich.")
    ratio = (bundle.get("training") or {}).get("gap_ratio_last_quarter")
    if ratio is not None and np.isfinite(ratio) and ratio < 0.5:
        notes.append("Die Lücke schrumpft noch; mehr Training könnte sie schließen.")
    if one_seed:
        notes.append("Kontrolle mit einem Seed.")
    if variants.get("start", {}).get("note"):
        notes.append("Der Startpunkt des Budget-Arms ist nicht geprüft.")
    return list(dict.fromkeys(notes))


def analyse(bundle: dict, *, reps: int = 100_000, reps_median: int = 10_000, boot_seed: int = 0) -> dict:
    """Everything of sections 5 to 7: estimates, families, states, caveats and the verdict."""
    design = bundle["design"]
    cap_arm = _arm(bundle, design["cap"])
    if cap_arm is None:
        raise ValueError("the cap arm has no results: nothing can be analysed")
    n_docs = np.asarray(next(iter(cap_arm["kl"]["primary"].values()))).shape[1]
    W = stats.bootstrap_weights(n_docs, reps, seed=boot_seed)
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
    blk = _block(bundle, rd_main)
    seeds_with_block = [] if blk is None else [s for s, n in zip(_arm(bundle, design["budget"])["seeds"],
                                                                 np.asarray(blk["n_dense"]).sum(axis=1)) if n > 0]
    sub = subspace_state(bundle, r_star, seeds_with_block, boot_seed, main["details"]["budget_arm_trained_out"])
    conditions = {**{c: main["states"].get(c, UNCLEAR) for c in verdict.CONDITIONS[:5]}, "same_subspace": sub["state"]}

    # variants: each its own family
    variants: dict[str, dict] = {}
    families = {"main": fam}
    one_seed = False
    for name, readings in _variant_readings(bundle).items():
        entry: dict = {"ran": _variant_ran(bundle, name, readings), "readings": {}, "details": {}}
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
                if name == "start" and _objective_higher(bundle, rd.budget, design["budget"]):
                    states = {c: (UNCLEAR if s == FAIL else s) for c, s in states.items()}   # worse than A2: refutes nothing
                entry["details"][rd.label] = res["details"]
                if counts:
                    entry["readings"][rd.label] = states
                one_seed = one_seed or rd.one_seed_ok
        variants[name] = entry

    chain, chain_info = chain_states(bundle)
    notes = caveats(bundle, fam, main, sub, readable, variants, one_seed)
    decision = verdict.decide(chain, conditions, {k: {"ran": v["ran"], "readings": v["readings"]} for k, v in variants.items()},
                              notes=notes)
    return {
        "verdict": decision["verdict"], "verdict_label": decision["verdict_label"], "reasons": decision["reasons"],
        "rests_on": decision["rests_on"], "contradictions": decision["contradictions"], "notes": notes,
        "conditions": conditions, "chain": decision["chain"], "chain_details": chain_info,
        "main": main["details"], "subspace": sub, "readability": readable,
        "variants": {k: {"ran": v["ran"], "readings": v["readings"], "details": v["details"], "note": v.get("note")}
                     for k, v in variants.items()},
        "tests": {k: f.table() for k, f in families.items()},
        "family_sizes": {k: f.size for k, f in families.items()},
        "literal_readings": literal_readings(bundle, main, sub),
        "bootstrap": {"reps": int(reps), "reps_median": int(min(reps_median, reps)), "seed": int(boot_seed), "n_docs": int(n_docs)},
    }
