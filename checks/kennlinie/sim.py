"""Simulated result bundles with a known truth, for the operating characteristic ("Kennlinie")
of the decision rule.

``make_bundle`` builds the input of ``dauerfeuer.endpoints.analyse`` for one invented
experiment: every arm of the design, three (or five) seeds, 200 evaluation documents, the dense
blocks of the budget arms, neighbour draws, the subspace sums, links and a measuring chain that
passes.  The analysis itself is the repository's, unchanged (``run.py``).

Noise model (assumptions of this simulation, not facts about the real models)
-------------------------------------------------------------------------------
Units: every KL is a multiple of the true KL_m(A1); ``BASE`` only sets the scale.

* Per-seed mean of arm a, seed s, measure m (KA = attention KL, KN = next-token KL)::

      mu(a, s, m) = level(a) + c(s, m) + e(a, s, m)

  ``c ~ N(0, (shared * tau)^2)`` is common to all arms of a seed ("gemeinsamer Anteil"),
  ``e ~ N(0, tau^2)`` belongs to the arm ("Seed-Streuung tau je Arm").  The KA and KN parts are
  normal with correlation ``RHO_M`` = 0.5.  LIN gets a relative effect (its level stays near 0).
  Seed effects are normal and additive; the only non-normal seed is the failed one of world A3.
* Per document d::

      KL(a, s, d, m) = BASE_m * mu(a, s, m) * g_m(d) * n(a, s, d, m)
      g_m(d) = exp(sg * z_m(d) - sg^2 / 2)                         shared by all arms and seeds
      n      = exp(su_m * (sqrt(1 - V) z(a, d) + sqrt(V) z(a, s, d)) - su_m^2 / 2)

  ``g`` is a right-skewed (lognormal) document factor, the same for every arm and seed; ``n`` is
  arm-specific document noise, of which the share ``1 - V`` (``V_MODEL`` = 0.5) is common to the
  seeds of an arm and ``V`` belongs to one trained model.  ``su_KN = 1.5 * su`` (``KN_DOC``): the
  next-token KL is the noisier measure.  Nothing is renormalised, so the document noise moves the
  per-seed means as well, and at large ``su`` not by a small amount: the sd of one arm's per-seed
  mean from the document noise alone is about 0.3-0.4 % of KL(A1) for KA and 0.5-0.7 % for KN at
  ``su = 0.05``, 0.9-1.3 % and 1.4-1.9 % at 0.15, 1.9-2.6 % and 2.8-4.3 % at 0.30 (range over
  ``sg``; ``doc_noise.py``).  About half of that variance (``V``) differs from seed to seed, so at
  ``su = 0.30`` and ``tau = 1 %`` the per-seed means of one arm spread 1.7 to 3 times as much as
  ``tau`` alone; the other half is common to the seeds of an arm.  Both halves depend on the
  documents, so the document bootstrap sees them; it does not see ``tau``.  Experiment ``idx``
  uses the setting number ``idx % 9`` of the grid ``sg`` in
  (0.5, 0.75, 1.0) x ``su`` in (0.05, 0.15, 0.30), so every cell is balanced over the nine
  settings when its number of experiments is a multiple of 9.
* Shifted windows: the shared factor and the arm noise are re-drawn with correlation 0.7 to the
  primary ones, and the seed effect gets an extra window part of sd 0.25 tau.  "Late" = 0.98 x
  primary with 2 % lognormal noise.
* Held-out training objective (no hinge) = 0.3 * (level + c_KA + e_obj), where e_obj has sd tau
  and correlation ``RHO_OBJ`` = 0.8 with the arm's KA seed effect.  Truly, no arm is worse
  trained than its special case: a "not trained out" is always a chance result.
* Dense blocks of A2, A2dense, A2c5 under six definitions of "dense": removal damage ``scale``
  (0.5) x intact KL x lognormal(0.4) per document; residual share after the stages mean, r1, r2,
  r4, r8 = ``rho`` with a seed-to-seed log-sd of 0.25, never rising with the rank; dense credit
  shares ``dc`` = (0.40, 0.30) per side with a seed log-sd of 0.20.  The other definitions scale
  credit, damage and residual (``DEF_MULT``) and add 3 % noise.
* Neighbours: 40 random sets per seed whose damage keeps about 76 % at rank 8 (the share that
  section 14 gives for a 7 % firing rate); F of the neighbours about ``f_nb`` = 0.2.
* Subspace: per-document sums on 48 documents around the true F of block, path, full head and
  block against path.  Links for E5: no true change against A1.
* Measuring chain: every check passes; budget parity at 0.99 (world A1: 1.02, the tolerance of
  the stream), the same number for every budget arm on the stream, per head and on the
  evaluation documents.  On the evaluation documents it lies within [0.95, 1.05], so E2's demands
  there hold (section 5: at most 105 % of A1's active neurons for "erfüllt", at least 95 % for
  "widerlegt").  ``training_gap`` 0.10 at 75 % and 0.09 at the end (no caveat), and A1's smoothed
  fidelity error at the end ``cap_end`` 1.0: the gap does not grow, so the trigger "A2 holt noch
  auf" of section 4 (``endpoints.training_gap_grows``) is checked and does not fire.

Worlds (what is true; ``EXPECT`` is the right answer)
------------------------------------------------------
Every world is H1 with the changes listed.  "gap" is the true relative gap
l = (KL(A1) - KL(A2)) / KL(A1); "rec" the true recovery R of the path arm per rank 0, 1, 2, 4, 8
(A3, A4r1, ..., A4r8: KL = 1 - gap * rec); "ctrl" the same for the capacity controls K0 ... K8.

====  ==========================================================  ==================================
H1    the hypothesis holds: gap 0.25, rec 0.30/0.60/0.70/0.80/0.90,  Ja
      ctrl 0.02/0.04/0.05/0.06/0.08, dense credit 0.40/0.30,
      residual at r8 3 %, F of blocks and paths 0.90; with a 5 %
      cap the gap is 1.2 x as large (0.30)
H2    weaker but true: gap 0.12, rec 0.20/0.35/0.45/0.55/0.65,       Ja or ne, never Nein
      ctrl 0.10
N1    no gap (0) and no dense neuron (E1 and E2 false)                Nein
N2g0  gap 0 (E2 false)                                                Nein or ne, never Ja
N2g2  gap 0.02 (E2 false)                                             Nein or ne, never Ja
N2g5  gap 0.05 (E2 false)                                             Nein or ne, never Ja
N3    path and control recover the same, 0.60 (Kapazität false)       never Ja; Nein is right
N4    rec 0.05/0.10/0.12/0.15/0.20 (E3 false)                         Nein
N5    F of blocks and paths 0.10 (Unterraum false)                    Nein
N6    residual share at r8 0.40 (E4 false: not replaceable)           Nein
A1    artefact: gap 0.01 (0.01 with the 5 % cap), parity at 1.02,     never Ja; a Nein only through E2
      rec = ctrl = 0
A2    rec 0.50, ctrl 0.45 at every rank: no majority, lead 5 % of     mostly ne; a Nein through
      the gap (below the 10 % of Kapazität)                           Kapazität is right
A3    A2 of the third seed failed: no gap there, H1 otherwise         neither Ja nor Nein
A4    the 5 % cap costs nothing (A2c5 = A1c5), H1 otherwise           ne (rule 4: E2 must hold with 5 %)
====  ==========================================================  ==================================

``WRONG`` lists the verdicts that are wrong by construction.

Format of the bundle (module docstring of ``dauerfeuer/endpoints.py``)
-----------------------------------------------------------------------
The numbers are drawn in the layer form that the rule code of commit ``2e1c46b`` read: one
neighbour damage per draw for the whole layer, one F value per neighbour draw.  Since wave 2b the
rule reads the neighbour control per query head.  ``make_bundle`` adds the inputs of that form
at its end, derived from the layer form without a random number, as
``tests/test_endpoints_rule_variants_gates.add_head_keys`` derives them (:func:`_per_head_form`):

* ``neighbors`` (worlds with dense neurons): ``ka_damage_head`` [S, 40, 6, N_HEADS] =
  ``ka_damage`` in each of ``N_HEADS`` = 2 equal query heads; ``covered`` [S, 40, N_HEADS] = True
  (every head is covered in every draw); ``ka_dense_head`` [S, 6, N_HEADS] = per seed and stage
  none .. r8 the mean over the documents of KA(stage) - KA(intact) of A2's primary block, in each
  head; ``uncovered_damage_share`` [S] = 0 (as ``uncovered_share`` = 0: every block has its
  comparison sets).  With two equal heads a sum over the heads divided by 2 is the layer value
  bit for bit, so the per-head rule computes the numbers of the layer form: removal and residual
  of a draw are those of ``ka_damage``, and the dense blocks' residual over the covered heads is
  the ratio of the block's mean damages.
* ``subspace["neighbors"][pair]``: each of the 10 entries is ``{"nb": the neighbour sums of the
  layer form, "block": the sums of the pair's block}``, F of the neighbours and of the block over
  the heads covered in that draw in both seeds, which are all heads.  This is the one entry of
  the layer form whose place changes: its sums move under ``"nb"``.
* ``design``: ``kind`` "main_grid" (every world simulates the main grid of sections 5 to 7),
  ``planned`` = every arm for every seed (nothing is cut, section 12), and the planned sizes
  ``n_docs`` = D, ``n_docs_subspace`` = 48, ``n_draws`` = 40 and ``n_nb_f`` = 10, as
  ``collect.design_of`` writes them for the main grid; the first three seeds of a 5-seed
  experiment (``slice_seeds``) carry the plan of their seeds and ``full_plan``, as a seed subset.
* ``training_gap["cap_end"]`` (wave 3b): 1.0, a constant (see "Measuring chain" above).

Every other entry is the layer form's, unchanged; the rule code of ``2e1c46b`` does not read the
neighbour entries of F in this form (its results come from ``sim.py`` before wave 2c).

Random draws: ``bundle_for`` seeds a ``numpy`` generator with
``SeedSequence([20261225, WORLD_ORDER.index(world), round(1000 tau), round(10 shared), idx, S])``.
The order of the draws in ``make_bundle`` must not change: experiments with the same key are
then the same bundles as in earlier runs and can be compared in pairs.  The inputs of the
per-head form and ``cap_end`` draw nothing, so the stream and every number of the layer form are
those of ``sim.py`` before wave 2c.

Nothing here writes a file or imports the package.
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import copy  # noqa: E402
import math  # noqa: E402

import numpy as np  # noqa: E402

STAGES = ("intact", "none", "mean", "r1", "r2", "r4", "r8")   # = dauerfeuer.endpoints.STAGES
RANKS = (0, 1, 2, 4, 8)
MEAS = ("KA", "KN")
BASE = {"KA": 0.200, "KN": 0.0062}       # Table 7 of the source (7 % cap); only sets the scale
RHO_M = 0.5        # correlation of KA and KN (seed effects and log document factors)
RHO_OBJ = 0.8      # correlation of the objective's arm-specific seed effect with the KA one
V_MODEL = 0.5      # share of the arm-specific document-noise variance that belongs to one model
KN_DOC = 1.5       # su_KN / su_KA
BUDGET_ARMS = ("A2", "A2dense", "A2c5")
DEFS = ("primary", "thr10", "thr50", "win512", "win1024", "stream")
# other definitions of "dense", relative to the primary one: credit, removal damage, residual share, n_dense (q, k)
DEF_MULT = {"primary": (1.0, 1.0, 1.0, (40, 30)), "thr10": (1.25, 1.3, 1.5, (70, 55)),
            "thr50": (0.6, 0.6, 0.6, (25, 18)), "win512": (1.0, 1.0, 1.0, (40, 30)),
            "win1024": (1.0, 1.0, 1.0, (40, 30)), "stream": (1.0, 1.0, 1.0, (40, 30))}
SEED_LOGSD_BLOCK = 0.25   # seed-to-seed log-sd of the removal damage and of each residual share
SEED_LOGSD_DC = 0.20      # seed-to-seed log-sd of the credit share
# planned sizes of the main grid (configs/pythia410m_core.yaml; the defaults of dauerfeuer.endpoints)
N_DRAWS = 40              # neighbour draws per seed (eval.neighbor_sets)
N_DOCS_SUBSPACE = 48      # documents of F (eval.block_docs)
N_NB_F = 10               # neighbour values of F per seed pair (the first 10 draws)
# query heads of the per-head neighbour arrays (module docstring, "Format"): two equal heads, so
# that a sum over the heads divided by 2 is the layer value bit for bit
N_HEADS = 2

KEY_BASE = 20261225
SG = (0.5, 0.75, 1.0)              # log-sd of the shared document factor
SU = (0.05, 0.15, 0.30)            # log-sd of the arm-specific document noise (KA; KN 1.5 x)


def path_name(r: int) -> str:
    return "A3" if r == 0 else f"A4r{r}"


H1 = dict(gap=0.25, rec={0: .30, 1: .60, 2: .70, 4: .80, 8: .90}, ctrl={0: .02, 1: .04, 2: .05, 4: .06, 8: .08},
          dense=True, dc=(0.40, 0.30), scale=0.5, rho={"mean": .40, "r1": .20, "r2": .08, "r4": .05, "r8": .03},
          f_block=0.90, f_path=0.90, f_full=0.97, f_nb=0.20, f_bvp=0.80, gap_c5=None, act_ratio=0.99,
          outlier=False, c5_level=1.19)


def _w(**kw) -> dict:
    return {**H1, **kw}


# the order is part of the key of every experiment: append new worlds at the end
WORLDS = {
    "H1": _w(),
    "H2": _w(gap=0.12, rec={0: .20, 1: .35, 2: .45, 4: .55, 8: .65}, ctrl={r: .10 for r in RANKS}),
    "N1": _w(gap=0.0, dense=False),
    "N2g0": _w(gap=0.0),
    "N2g2": _w(gap=0.02),
    "N2g5": _w(gap=0.05),
    "N3": _w(rec={r: .60 for r in RANKS}, ctrl={r: .60 for r in RANKS}),
    "N4": _w(rec={0: .05, 1: .10, 2: .12, 4: .15, 8: .20}),
    "N5": _w(f_block=0.10, f_path=0.10, f_full=0.95),
    "N6": _w(rho={"mean": .80, "r1": .70, "r2": .60, "r4": .50, "r8": .40}),
    "A1": _w(gap=0.01, gap_c5=0.01, act_ratio=1.02, rec={r: 0.0 for r in RANKS}, ctrl={r: 0.0 for r in RANKS}),
    "A2": _w(rec={r: .50 for r in RANKS}, ctrl={r: .45 for r in RANKS}),
    "A3": _w(outlier=True),
    "A4": _w(gap_c5=0.0),
}
WORLD_ORDER = list(WORLDS)

# the right answer of each world ("ne" = nicht entscheidbar)
EXPECT = {"H1": "Ja", "H2": "Ja oder ne, nie Nein", "N1": "Nein", "N2g0": "Nein oder ne, nie Ja",
          "N2g2": "Nein oder ne, nie Ja", "N2g5": "Nein oder ne, nie Ja", "N3": "nie Ja; Nein richtig",
          "N4": "Nein", "N5": "Nein", "N6": "Nein", "A1": "nie Ja; Nein nur über E2",
          "A2": "meist ne; Nein über Kapazität richtig", "A3": "weder Ja noch Nein", "A4": "ne"}
# verdicts that are wrong by construction ("ja", "nein"); in A1 also a "nein" that does not rest on E2 alone
WRONG = {"H1": ("nein",), "H2": ("nein",), "N1": ("ja",), "N2g0": ("ja",), "N2g2": ("ja",), "N2g5": ("ja",),
         "N3": ("ja",), "N4": ("ja",), "N5": ("ja",), "N6": ("ja",), "A1": ("ja",), "A2": ("ja",),
         "A3": ("ja", "nein"), "A4": ("ja", "nein")}
# worlds in which a "nein" is the right answer (for the refutations that are taken back)
NEIN_RIGHT = ("N1", "N2g0", "N2g2", "N2g5", "N3", "N4", "N5", "N6", "A1")


def is_wrong(world: str, verdict: str, rests_on=()) -> bool:
    """Is ``verdict`` ("ja", "nein", "nicht_entscheidbar") wrong in ``world`` by construction?"""
    if verdict in WRONG[world]:
        return True
    return world == "A1" and verdict == "nein" and list(rests_on) != ["gap"]


def settings(idx: int) -> tuple[float, float]:
    """Document noise (sg, su) of experiment ``idx``: setting ``idx % 9`` of the 3 x 3 grid."""
    k = idx % (len(SG) * len(SU))
    return SG[k // len(SU)], SU[k % len(SU)]


def seed_sequence(world: str, tau: float, shared: float, idx: int, S: int) -> np.random.SeedSequence:
    return np.random.SeedSequence([KEY_BASE, WORLD_ORDER.index(world), int(round(tau * 1000)), int(round(shared * 10)),
                                   int(idx), int(S)])


def bundle_for(world: str, tau: float, shared: float, idx: int, S: int = 3) -> tuple[dict, float, float]:
    """The bundle of one experiment, with its (sg, su)."""
    sg, su = settings(idx)
    rng = np.random.default_rng(seed_sequence(world, tau, shared, idx, S))
    return make_bundle(rng, WORLDS[world], tau, shared, sg, su, S=S), sg, su


def _corr_pair(rng, shape, rho):
    z0 = rng.standard_normal(shape)
    z1 = rho * z0 + math.sqrt(1 - rho * rho) * rng.standard_normal(shape)
    return {"KA": z0, "KN": z1}


def make_bundle(rng: np.random.Generator, world: dict, tau: float, shared: float, sg: float, su: float,
                S: int = 3, D: int = 200, n_links: int = 600) -> dict:
    """One simulated experiment, in the format of the rule code after wave 2b (module docstring,
    "Format").  tau: arm-specific sd of the seed effect (units of KL(A1)); the seed effect common to
    all arms of a seed has sd shared * tau; sg: log-sd of the shared document factor; su: log-sd of
    the arm-specific document noise (KA)."""
    w = world
    seeds = list(range(S))
    gap = float(w["gap"])
    gap_c5 = 1.2 * gap if w["gap_c5"] is None else float(w["gap_c5"])
    path = {r: path_name(r) for r in RANKS}
    ctrl = {r: f"K{r}" for r in RANKS}
    a2 = np.full(S, 1 - gap)
    if w["outlier"]:
        a2[min(2, S - 1)] = 1.0                        # A2 of the third seed failed to train: no gap there
    lvl = {"A1": np.ones(S), "A2": a2, "A2dense": np.full(S, 1 - gap), "A1c5": np.full(S, w["c5_level"]),
           "A2c5": np.full(S, w["c5_level"] * (1 - gap_c5)), "LIN": np.full(S, 0.02)}
    for r in RANKS:
        lvl[path[r]] = np.full(S, 1 - gap * w["rec"][r])
        lvl[ctrl[r]] = np.full(S, 1 - gap * w["ctrl"][r])
    names = list(lvl)

    # ---- seed effects
    c = {m: shared * tau * z for m, z in _corr_pair(rng, S, RHO_M).items()}
    mu: dict = {m: {} for m in MEAS}
    mu_sh: dict = {m: {} for m in MEAS}
    objective = {}
    for a in names:
        e = {m: tau * z for m, z in _corr_pair(rng, S, RHO_M).items()}
        wob = {m: 0.25 * tau * z for m, z in _corr_pair(rng, S, 0.5).items()}   # window-specific part
        e_obj = RHO_OBJ * e["KA"] + tau * math.sqrt(1 - RHO_OBJ ** 2) * rng.standard_normal(S)
        for m in MEAS:
            if a == "LIN":
                rel, rel_sh = lvl[a] * (1 + c[m] + e[m]), lvl[a] * (1 + c[m] + e[m] + wob[m])
            else:
                rel, rel_sh = lvl[a] + c[m] + e[m], lvl[a] + c[m] + e[m] + wob[m]
            mu[m][a] = np.maximum(rel, 1e-3)
            mu_sh[m][a] = np.maximum(rel_sh, 1e-3)
        rel = lvl[a] * (1 + c["KA"] + e_obj) if a == "LIN" else lvl[a] + c["KA"] + e_obj
        objective[a] = 0.3 * np.maximum(rel, 1e-3)

    # ---- documents
    zg = _corr_pair(rng, D, RHO_M)
    zg_sh = _corr_pair(rng, D, RHO_M)
    arms = {a: {"seeds": list(seeds), "kl": {"primary": {}, "shifted": {}, "late": {}}, "objective": objective[a]}
            for a in names}
    for m in MEAS:
        sum_ = su * (KN_DOC if m == "KN" else 1.0)
        g = np.exp(sg * zg[m] - 0.5 * sg ** 2)
        g_sh = np.exp(sg * (0.7 * zg[m] + math.sqrt(0.51) * zg_sh[m]) - 0.5 * sg ** 2)
        for a in names:
            z_arm = rng.standard_normal(D)
            z_mod = rng.standard_normal((S, D))
            n = np.exp(sum_ * (math.sqrt(1 - V_MODEL) * z_arm[None, :] + math.sqrt(V_MODEL) * z_mod) - 0.5 * sum_ ** 2)
            prim = BASE[m] * mu[m][a][:, None] * g[None, :] * n
            z_arm2 = 0.7 * z_arm + math.sqrt(0.51) * rng.standard_normal(D)
            z_mod2 = 0.7 * z_mod + math.sqrt(0.51) * rng.standard_normal((S, D))
            n2 = np.exp(sum_ * (math.sqrt(1 - V_MODEL) * z_arm2[None, :] + math.sqrt(V_MODEL) * z_mod2) - 0.5 * sum_ ** 2)
            arms[a]["kl"]["primary"][m] = prim
            arms[a]["kl"]["shifted"][m] = BASE[m] * mu_sh[m][a][:, None] * g_sh[None, :] * n2
            arms[a]["kl"]["late"][m] = 0.98 * prim * np.exp(0.02 * rng.standard_normal((S, D)) - 0.0002)
    design = {"cap": "A1", "budget": "A2", "budget_dense_start": "A2dense", "linear": "LIN", "alt_cap": "A1c5",
              "alt_budget": "A2c5", "path": path, "capacity": ctrl,
              "kind": "main_grid", "planned": {a: list(seeds) for a in names}, "n_docs": D,
              "n_docs_subspace": N_DOCS_SUBSPACE, "n_draws": N_DRAWS, "n_nb_f": N_NB_F}

    # ---- dense blocks of the budget arms
    nl = np.maximum(np.round(rng.lognormal(math.log(100.0), 0.6, D)), 5.0)   # strong links per document
    blocks: dict = {}
    stages = STAGES[2:]
    for b in BUDGET_ARMS:
        blocks[b] = {}
        intact = {m: arms[b]["kl"]["primary"][m] for m in MEAS}
        if not w["dense"]:
            for dfn in DEFS:
                blocks[b][dfn] = {"n_dense": np.zeros((S, 2), int), "dc_num": np.zeros((S, 2, D)), "dc_den": nl,
                                  "kl_stage": {m: np.repeat(intact[m][:, None, :], len(STAGES), axis=1) for m in MEAS}}
            continue
        zs = _corr_pair(rng, S, 0.8)
        sc = {m: w["scale"] * np.exp(SEED_LOGSD_BLOCK * zs[m] - 0.5 * SEED_LOGSD_BLOCK ** 2) for m in MEAS}
        rj = {}
        for m in MEAS:
            r_ = np.stack([w["rho"][st] * np.exp(SEED_LOGSD_BLOCK * rng.standard_normal(S)) for st in stages])
            rj[m] = np.minimum.accumulate(r_, axis=0)          # residual share does not rise with the rank
        dcs = [np.clip(sh * np.exp(SEED_LOGSD_DC * rng.standard_normal(S)), 0.0, 0.95) for sh in w["dc"]]
        nu = {m: np.exp(0.4 * rng.standard_normal((S, D)) - 0.08) for m in MEAS}
        nuj = {m: [np.exp(0.2 * rng.standard_normal((S, D)) - 0.02) for _ in stages] for m in MEAS}
        dcd = [np.exp(0.3 * rng.standard_normal((S, D)) - 0.045) for _ in w["dc"]]
        for dfn, (m_dc, m_sc, m_rho, n_dense) in DEF_MULT.items():
            eps = 0.0 if dfn == "primary" else 0.03
            ks = {}
            for m in MEAS:
                pert = np.exp(eps * rng.standard_normal((S, D))) if eps else 1.0
                s_none = m_sc * sc[m][:, None] * intact[m] * nu[m] * pert
                layers = [intact[m], intact[m] + s_none]
                for j in range(len(stages)):
                    rho_j = np.minimum(m_rho * rj[m][j], 1.0)
                    layers.append(intact[m] + rho_j[:, None] * s_none * nuj[m][j])
                ks[m] = np.stack(layers, axis=1)
            pert = np.exp(eps * rng.standard_normal((S, 2, D))) if eps else 1.0
            dc_num = np.stack([np.stack([nl * min(m_dc * dcs[i][s], 0.95) * dcd[i][s] for i in range(2)])
                               for s in range(S)]) * pert
            blocks[b][dfn] = {"n_dense": np.tile(np.array(n_dense), (S, 1)), "dc_num": dc_num, "dc_den": nl,
                              "kl_stage": ks}

    bundle = {"seeds": seeds, "design": design, "arms": arms, "blocks": blocks}

    # ---- neighbours: random sparse sets; about 76 % of their removal damage stays at rank 8 (section 14)
    if w["dense"]:
        blk = blocks["A2"]["primary"]["kl_stage"]["KA"]
        s_none_ka = (blk[:, 1] - blk[:, 0]).mean(axis=1)
        nb_none = 0.3 * s_none_ka[:, None] * rng.lognormal(0.0, 0.4, (S, N_DRAWS))
        shares = np.array([0.95, 0.90, 0.86, 0.81, 0.76])
        nb_rho = np.minimum(shares[None, None, :] * rng.lognormal(0.0, 0.15, (S, N_DRAWS, 5)), 1.05)
        bundle["neighbors"] = {"ka_damage": np.concatenate([nb_none[:, :, None], nb_none[:, :, None] * nb_rho], axis=2),
                               "uncovered_share": np.zeros(S)}

    # ---- function across seeds: per-document sums on 48 documents
    def sums(f: float, n: int = N_DOCS_SUBSPACE, sd_doc: float = 0.2) -> dict:
        xx = rng.lognormal(0.0, 0.5, n)
        yy = xx * rng.lognormal(0.0, 0.1, n)
        fd = np.clip(f + sd_doc * rng.standard_normal(n), -1.0, 1.0)
        return {"xy": fd * np.sqrt(xx * yy), "xx": xx, "yy": yy}

    def near(f: float, sd: float) -> float:
        return float(np.clip(f + sd * rng.standard_normal(), -0.99, 0.99))

    pairs = [f"{a}-{b}" for i, a in enumerate(seeds) for b in seeds[i + 1:]]
    sub = {"block": {}, "block_full": {p: sums(near(w["f_full"], 0.01)) for p in pairs}, "neighbors": {},
           "path": {r: {p: sums(near(w["f_path"], 0.03)) for p in pairs} for r in RANKS},
           "path_full": {r: {p: sums(near(w["f_full"], 0.01)) for p in pairs} for r in RANKS},
           "block_vs_path": {r: {s: sums(near(w["f_bvp"], 0.03)) for s in seeds} for r in RANKS}}
    if w["dense"]:
        sub["block"] = {p: sums(near(w["f_block"], 0.03)) for p in pairs}
        sub["neighbors"] = {p: [sums(near(w["f_nb"], 0.10)) for _ in range(N_NB_F)] for p in pairs}
    bundle["subspace"] = sub

    # ---- links for E5 (outside the decision rule; its ten tests sit in the main Holm family).
    # Few distinct values so that the median bootstrap stays cheap; true change against A1 about 0.
    doc = np.sort(rng.integers(0, D, n_links))
    c0 = 0.6 * rng.lognormal(0.0, 0.5, n_links)
    n0 = rng.lognormal(math.log(20.0), 0.5, n_links)
    links = {"A1": {s: {"doc": doc, "cancellation": np.round((1 + c0) * 10) / 10, "n80": np.maximum(np.round(n0), 1.0)}
                    for s in seeds}}
    for a in path.values():
        dc_, dn_ = 0.05 * rng.standard_normal(2)
        links[a] = {s: {"doc": doc,
                        "cancellation": np.round((1 + c0 * np.exp(dc_ + 0.2 * rng.standard_normal(n_links))) * 10) / 10,
                        "n80": np.maximum(np.round(n0 * np.exp(dn_ + 0.2 * rng.standard_normal(n_links))), 1.0)}
                    for s in seeds}
    bundle["links"] = links

    # ---- measuring chain: everything passes; the artefact world uses the 2 % tolerance of budget parity
    judged = ["A1", "A2"] + list(path.values()) + list(ctrl.values())
    ar = float(w["act_ratio"])
    bundle["chain"] = {
        "adapter_rel_err": 3e-6, "adapter_kl": 6e-9, "data_ok": True, "identity_kl": {"KA": 1e-9, "KN": 1e-9},
        "scale": {"KN_mean_ablation": 0.5, "KA_uniform": 2.0}, "noise_native": {"KA": 1e-7, "KN": 1e-9},
        "noise_arm": {a: {"KA": np.full(S, 1e-6), "KN": np.full(S, 1e-8)} for a in judged},
        "credit_arith": {"A1": np.full(S, 1e-5), "A2": np.full(S, 1e-5)},
        "cap": {a: {"dense_credit": np.zeros((S, 2)), "frac_over": np.zeros((S, 2))}
                for a in ["A1", "A1c5"] + list(path.values()) + list(ctrl.values())},
        "budget": {a: {"active_ratio_stream": np.full((S, 2), ar), "head_ratio_max": np.full((S, 2), 1.02),
                       "active_ratio_eval": np.full((S, 2), ar)} for a in BUDGET_ARMS},
        "calibration": {"passed": True, "outside_factor3": False}}
    # the smoothed gap in the fidelity error on the training batches at 75 % and at the end: 0.09 / 0.10
    # = 0.9, no caveat; with A1's error at the end (cap_end) the growth trigger of section 4 is checked:
    # 0.09 - 0.10 < 0, it does not fire
    bundle["training_gap"] = {"gap_75": 0.10, "gap_end": 0.09, "cap_end": 1.0}
    _per_head_form(bundle)
    return bundle


def _per_head_form(bundle: dict) -> None:
    """Add, in place and without a random number, the inputs of the per-query-head neighbour rule
    (wave 2b) to a bundle of ``make_bundle`` in the layer form: the logic of
    ``tests/test_endpoints_rule_variants_gates.add_head_keys`` (module docstring, "Format").

    ``neighbors`` (only in a world with dense neurons) gets ``ka_damage_head``
    [S, n_draws, 6, N_HEADS] (``ka_damage`` repeated over the heads), ``covered``
    [S, n_draws, N_HEADS] (all True), ``ka_dense_head`` [S, 6, N_HEADS] (per seed and stage
    STAGES[1:] the mean over the documents of KA(stage) - KA(intact) of the budget arm's primary
    block, repeated over the heads) and ``uncovered_damage_share`` [S] (zeros); every neighbour
    value of F, ``subspace["neighbors"][pair][i]``, becomes ``{"nb": the layer form's sums,
    "block": subspace["block"][pair]}``."""
    nb = bundle.get("neighbors")
    if nb is not None:
        dmg = nb["ka_damage"]                                          # [S, n_draws, 6]
        nb["ka_damage_head"] = np.repeat(dmg[..., None], N_HEADS, axis=-1)
        nb["covered"] = np.ones((*dmg.shape[:2], N_HEADS), dtype=bool)
        ka = bundle["blocks"][bundle["design"]["budget"]]["primary"]["kl_stage"]["KA"]   # [S, 7, D]
        damage = ka[:, 1:len(STAGES)] - ka[:, :1]                      # [S, 6, D]: as endpoints._damage
        per_seed = np.array([[float(damage[i, k].mean()) for k in range(len(STAGES) - 1)]
                             for i in range(ka.shape[0])])
        nb["ka_dense_head"] = np.repeat(per_seed[..., None], N_HEADS, axis=-1)
        nb["uncovered_damage_share"] = np.zeros(len(nb["uncovered_share"]))
    sub = bundle["subspace"]
    sub["neighbors"] = {p: [{"nb": v, "block": sub["block"][p]} for v in values]
                        for p, values in sub["neighbors"].items()}


def slice_seeds(b: dict, k: int) -> dict:
    """The bundle restricted to its first ``k`` seeds (the 3-seed analysis of a 5-seed experiment).

    Every per-seed array keeps its first ``k`` rows, seed pairs and per-seed entries of the other
    seeds are dropped.  Because every draw of ``make_bundle`` is independent across seeds (or a
    pair of seeds), the slice has the distribution of a 3-seed bundle; the failed seed of world A3
    is the third seed and stays in it.  The design is that of a seed subset of the whole
    experiment as ``collect.design_of`` writes it (section 13, the seeds that ran first are
    evaluated before the others): ``planned`` holds every arm with its planned seeds among the kept
    ones (an arm left without one is not planned), and, if seeds were dropped, ``full_plan`` holds
    the seeds and the plan of the whole experiment."""
    out = copy.deepcopy(b)
    keep = list(b["seeds"])[:k]
    out["seeds"] = keep
    design = out["design"]
    planned = {a: [s for s in got if s in keep] for a, got in b["design"]["planned"].items()}
    design["planned"] = {a: got for a, got in planned.items() if got}
    if keep != list(b["seeds"]) and "full_plan" not in design:   # a slice of a slice keeps the whole plan
        design["full_plan"] = {"seeds": list(b["seeds"]), "planned": copy.deepcopy(b["design"]["planned"])}
    for a in out["arms"].values():
        a["seeds"] = keep
        a["objective"] = np.asarray(a["objective"])[:k]
        for rd in a["kl"].values():
            for m in list(rd):
                rd[m] = np.asarray(rd[m])[:k]
    for blk in out["blocks"].values():
        for d in blk.values():
            d["n_dense"] = np.asarray(d["n_dense"])[:k]
            d["dc_num"] = np.asarray(d["dc_num"])[:k]
            d["kl_stage"] = {m: np.asarray(x)[:k] for m, x in d["kl_stage"].items()}
    if "neighbors" in out:            # every neighbour array has the seeds on axis 0
        out["neighbors"] = {key: np.asarray(x)[:k] for key, x in out["neighbors"].items()}

    def pair_ok(p: str) -> bool:
        x, y = (int(v) for v in p.split("-"))
        return x in keep and y in keep

    sub = out["subspace"]
    for part in ("block", "block_full", "neighbors"):
        sub[part] = {p: v for p, v in sub[part].items() if pair_ok(p)}
    for part in ("path", "path_full"):
        sub[part] = {r: {p: v for p, v in d.items() if pair_ok(p)} for r, d in sub[part].items()}
    sub["block_vs_path"] = {r: {s: v for s, v in d.items() if s in keep} for r, d in sub["block_vs_path"].items()}
    out["links"] = {a: {s: v for s, v in d.items() if s in keep} for a, d in out["links"].items()}
    ch = out["chain"]
    ch["noise_arm"] = {a: {m: np.asarray(x)[:k] for m, x in d.items()} for a, d in ch["noise_arm"].items()}
    ch["credit_arith"] = {a: np.asarray(x)[:k] for a, x in ch["credit_arith"].items()}
    ch["cap"] = {a: {q: np.asarray(x)[:k] for q, x in d.items()} for a, d in ch["cap"].items()}
    ch["budget"] = {a: {q: np.asarray(x)[:k] for q, x in d.items()} for a, d in ch["budget"].items()}
    return out
