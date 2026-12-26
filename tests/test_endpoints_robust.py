"""Robustness of the analysis against quantities that are missing, partial, not finite or of the
wrong shape (``docs/praeregistrierung.md``, section 4, "Fehlende Werte"):

    "Jede Größe muss in der geplanten Form vorliegen: für jeden Seed des Arms, für beide Maße und
    jede benutzte Lesart, für jedes der 200 Auswertungsdokumente (für F jedes der 48), mit 40
    Nachbar-Ziehungen je Seed und 10 Nachbar-Werten von F je Seed-Paar, und endlich. Fehlt eine
    Größe ganz oder teilweise oder ist sie nicht endlich, ist sie unbekannt. Eine Prüfung der
    Messkette, die sie braucht, ist dann nicht bestanden; ein Test, der sie braucht, lässt sich
    nicht rechnen; eine Voraussetzung, die von ihr abhängt (gelaufen, austrainiert, Budget
    genutzt, Budget-Parität von A2dense), gilt als nicht gegeben, sodass nichts auf ihr ruhen
    kann; eine Variante, die sie braucht, ist nicht gelaufen. Ein unbekannter Wert zählt nie für
    ein Bestehen oder ein Widerlegen. Ausgenommen sind die Stufen der Zerlegung in einem Seed
    ohne dichten Block: Dort gibt es nichts zu ersetzen, und dieser Seed zählt nach den Regeln
    für Seeds ohne Block."

Each test plants one defect into a bundle of the scenario factory of
``test_endpoints_rule_variants_gates`` (a clear "Ja" or a clear "Nein" without the defect) and
checks that ``endpoints.analyse`` neither raises nor lets the unknown value decide anything.
The tests are numbered after the findings F1 to F21 of the robustness review.  The gates of
section 10 (F17, F18) are checked on plain numbers.  The tests ``test_a_*``, ``test_b_*``,
``test_c3_*``, ``test_d_*``, ``test_e_*`` and ``test_f_*`` at the end follow the findings of the
second review: unknown objectives and the start variant (A, B), caveats whose variant did not run
(C3), unknown values of a variant's decomposition (D), seed lists that are not integers (E) and
caveats whose numbers are unknown (F).  The tests ``test_plan_*``, ``test_without_a_plan_*`` and
``test_a_design_that_is_not_the_main_grid_*`` read the cuts from the plan of the configuration
(``design["planned"]``, section 12), also from copies of ``configs/pythia410m_core.yaml`` as
``collect.design_of`` turns them into a design, and the tests ``test_plan_of_a_seed_subset_*`` judge
the plan of a seed subset (section 13) by the plan of the whole configuration
(``design["full_plan"]``); the tests ``test_windows_*`` check what the variant "Fenster" needs of
the plan's path arms and controls (section 6); ``test_prepare_puts_*`` and
``test_arms_that_list_*`` check that the order in which an arm lists its seeds changes nothing, and
``test_one_seed_*`` the rule "bei einem Seed genügt ein höheres Trainingsziel" (section 4).
"""

from __future__ import annotations

import functools
from pathlib import Path

import numpy as np
import pytest
import yaml

import test_endpoints_rule_variants_gates as T
from dauerfeuer import collect, config, endpoints, gates, stats, verdict
from dauerfeuer.stats import FAIL, NA, PASS, UNCLEAR
from test_endpoints_rule_variants_gates import (C_MOSTLY_20_50, DEFINITIONS, JA, NEIN, PATH, STAGES, UNDECIDED, analyse,
                                                brief, make_bundle, make_nein, setitem)

NB_STAGE = STAGES[1:]                      # stage axis of neighbors["ka_damage"]: none, mean, r1, r2, r4, r8
C_STAGE = "r4"                             # c(σ) of the planted block (RHO: 0.2 at r2, 0.05 at r4)
E3_REFUTED = {a: 0.96 for a in PATH.values()}       # every path arm recovers 10 %: E3 refuted
NO_DENSE = {**{("A2", d): {"n_dense": (0, 0)} for d in DEFINITIONS},
            ("A2c5", "primary"): {"n_dense": (0, 0)}, ("A2dense", "primary"): {"n_dense": (0, 0)}}


@pytest.fixture(scope="module", autouse=True)
def _single_threaded_blas():
    """``analyse`` is thousands of small matrix products; several BLAS threads only fight each
    other on a shared machine.  Run time only, the numbers do not depend on it."""
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:                    # pragma: no cover - optional
        yield
        return
    with threadpool_limits(limits=1, user_api="blas"):
        yield


def neighbors_of(res: dict) -> dict:
    return res["main"]["few_components"]["neighbors"]


WINDOWS_NOT_RUN = "Variante nicht gelaufen: verschobene Fenster"
WINDOWS_TEXT = ("section 6 (wave 3b R.6 as wave 3e A.1 amends it): \"Die Variante Fenster liest zudem jeden Pfad- und "
                "Kontroll-Arm des Plans, denn an ihnen hängt, ob E3 und die Kapazität dort widerlegt sein können. Sie "
                "ist deshalb nur gelaufen, wenn die nie gekürzten unter ihnen (Abschnitt 12) im Plan stehen und jeder "
                "Arm, der in der Hauptanalyse für seinen Rang zählt, auch die verschobenen Fenster hat. Ein Arm, der den "
                "Deckel verfehlt, und einer, der nicht austrainiert ist, zählen hier wie dort für ihren Rang als nicht "
                "gelaufen; die Variante ist trotzdem gelaufen. Ist ein Arm nicht gelaufen oder ist unbekannt, ob er den "
                "Deckel hält oder ob er austrainiert ist, zählt er in der Hauptanalyse für seinen Rang als nicht "
                "gelaufen. Damit dabei kein Widerspruch der Variante verloren geht, ist sie dann nicht gelaufen, außer "
                "es steht schon fest, dass der Arm den Deckel verfehlt oder nicht austrainiert ist.\"")


def _assert_main_ja_but_the_windows_did_not_run(res: dict, rank: int):
    """The main analysis is the clear "Ja" with r* = 0, the path arm of ``rank`` counting as not run for its rank
    there; the arm is not known not to count (its results are not all there), so the variant "Fenster" did not run,
    every other variant ran, and the verdict is "nicht entscheidbar" (section 7, step 2; wave 3e A.1,
    :data:`WINDOWS_TEXT`).  Under wave 3b R.6 the variant ran without the arm and the verdict was "Ja"; before wave 3b
    it did not run, as now."""
    assert res["conditions"] == {c: PASS for c in T.CONDITIONS} and res["main"]["r_star"] == 0, brief(res)
    assert res["main"]["ranks_usable"][rank]["path"] is False, brief(res)
    assert [v for v in T.VARIANTS if not res["variants"][v]["ran"]] == ["windows"], WINDOWS_TEXT
    assert res["verdict"] == UNDECIDED and res["reasons"] == [WINDOWS_NOT_RUN], brief(res)


def set_values(*path, index, value):
    """Mutation: a float copy of ``bundle[path]`` with ``value`` at ``index``."""
    def mutate(b):
        obj = b
        for k in path[:-1]:
            obj = obj[k]
        x = np.array(obj[path[-1]], dtype=np.float64)
        x[index] = value
        obj[path[-1]] = x
    return mutate


def neighbor_draws(index, value):
    """Mutation of the neighbour draws ``ka_damage[S, draws, stage]``."""
    return set_values("neighbors", "ka_damage", index=index, value=value)


# =========================================================================== F1 uncovered share
@pytest.mark.parametrize("value", [None, [], 0.0, np.array([0.0, np.nan, 0.0]), np.array([0.0, np.inf, 0.0]),
                                   np.array([0.0, 0.0]), "0"],
                         ids=["missing", "empty", "scalar", "nan_in_a_seed", "inf_in_a_seed", "two_of_three_seeds",
                              "text"])
def test_f1_uncovered_share_not_in_the_planned_form_makes_specificity_not_testable(value):
    # section 6, "Nachbarn": "Fehlt diese Angabe, ist die Spezifität nicht prüfbar."  The planned
    # form is one finite value per seed with a dense block (section 4, "Fehlende Werte").
    res = analyse(make_bundle(mutate=setitem("neighbors", "uncovered_share", value)))
    nb = neighbors_of(res)
    assert nb["testable"] is False and nb["specific"] is None, nb
    assert nb["reason"] == "the share of the dense credit without comparison set is missing", nb
    assert res["conditions"]["few_components"] in (UNCLEAR, NA), brief(res)
    assert res["verdict"] == UNDECIDED, brief(res)


def test_f1_a_seed_without_dense_block_needs_no_uncovered_share():
    # only the seeds with a block take part in the neighbour comparison; seed 2 has none
    b = make_bundle(blocks={("A2", "primary"): {"n_dense_per_seed": [[6, 5], [6, 5], [0, 0]]}},
                    mutate=setitem("neighbors", "uncovered_share", np.array([0.0, 0.0, np.nan])))
    nb = neighbors_of(analyse(b))
    assert nb["testable"] is True and nb["specific"] is True, nb


# =========================================================================== F2 a draw counts only with both values
@pytest.mark.parametrize("stage", ["none", C_STAGE], ids=["removal_unknown", "residual_at_c_unknown"])
def test_f2_draw_with_an_unknown_value_does_not_count(stage):
    # "Eine Ziehung zählt, wenn ihr Entfernen die Attention-KL um mehr als 0,1 % von KA(A2)
    # erhöht und ihr Restschaden bei c(σ) bekannt ist."  25 of the 40 draws of every seed lose
    # one of the two values: 45 of the 120 planned draws count, fewer than half.
    res = analyse(make_bundle(mutate=neighbor_draws((slice(None), slice(0, 25), NB_STAGE.index(stage)), np.nan)))
    nb = neighbors_of(res)
    assert nb["n_counting"] == 45 and nb["n_draws"] == 120, nb
    assert nb["testable"] is False and nb["reason"] == "fewer than half of the planned draws count", nb
    assert res["verdict"] == UNDECIDED, brief(res)


def test_f2_the_other_draws_still_decide():
    # 15 of 40 draws per seed unknown: 75 of 120 count, and they decide
    res = analyse(make_bundle(mutate=neighbor_draws((slice(None), slice(0, 15), NB_STAGE.index(C_STAGE)), np.inf)))
    nb = neighbors_of(res)
    assert nb["n_counting"] == 75 and nb["testable"] is True and nb["specific"] is True, nb
    assert res["verdict"] == JA, brief(res)


# =========================================================================== F3 planned draws
def _keep_draws(n):
    def mutate(b):
        b["neighbors"]["ka_damage"] = np.asarray(b["neighbors"]["ka_damage"])[:, :n]
    return mutate


@pytest.mark.parametrize("n_stored", [10, 0])
def test_f3_half_rule_counts_against_the_planned_draws(n_stored):
    # "Zählt über die Seeds mit Block weniger als die Hälfte der geplanten Ziehungen ... ist die
    # Spezifität nicht prüfbar"; "es gibt 40 je Seed".  10 stored draws that all count are 30
    # of 120 planned; no stored draw at all is not testable either (and no crash).
    res = analyse(make_bundle(mutate=_keep_draws(n_stored)))
    nb = neighbors_of(res)
    assert nb["n_draws"] == 120 and nb["n_draws_stored"] == 3 * n_stored, nb
    assert nb["testable"] is False and nb["reason"] == "fewer than half of the planned draws count", nb
    assert res["verdict"] == UNDECIDED, brief(res)


def test_f3_no_counting_draw_in_one_seed_is_not_testable():
    # "... oder in einem dieser Seeds keine": seed 0's draws do not raise the attention KL
    res = analyse(make_bundle(mutate=neighbor_draws((0, slice(None), 0), 0.0)))
    nb = neighbors_of(res)
    assert nb["n_counting"] == 80, nb                       # more than half overall
    assert nb["testable"] is False and nb["reason"] == "no draw counts in some seed", nb
    assert res["verdict"] == UNDECIDED, brief(res)


def _head_array(key, fn):
    """Change of a finished bundle: ``fn`` applied to its per-head array ``neighbors[key]``."""
    def change(b):
        b["neighbors"][key] = fn(np.asarray(b["neighbors"][key]))
    return change


def _without(key):
    """Change of a finished bundle: without its per-head array ``neighbors[key]``."""
    return lambda b: b["neighbors"].pop(key)


ALL_HEAD_ARRAYS = "ka_damage_head, covered, ka_dense_head"


@pytest.mark.parametrize("change, missing", [
    (_head_array("ka_damage_head", lambda d: d[:2]), "ka_damage_head"),                    # two of three seeds
    (_head_array("ka_damage_head", lambda d: d[:, :, :4]), "ka_damage_head"),              # four stages
    (_head_array("ka_damage_head", lambda d: np.concatenate([d, d], axis=1)[:, :41]), "ka_damage_head"),
    (_head_array("ka_dense_head", lambda d: d[:, :4]), "ka_dense_head"),                   # four stages
    (_head_array("covered", lambda d: d.astype(np.float64) * 0.5), "covered"),             # not yes/no
    (_head_array("covered", lambda d: d[:, :, :1]), ALL_HEAD_ARRAYS),                      # one head of two
    (_head_array("ka_dense_head", lambda d: np.concatenate([d, d], axis=2)), ALL_HEAD_ARRAYS),
    (_without("ka_damage_head"), "ka_damage_head"),
    (_without("covered"), "covered"),
    (_without("ka_dense_head"), "ka_dense_head"),
], ids=["two_of_three_seeds", "four_stages", "41_draws", "dense_four_stages", "covered_not_yes_no",
        "covered_other_heads", "dense_other_heads", "no_damage_head", "no_covered", "no_dense_head"])
def test_f3_draws_not_in_the_planned_form_are_not_testable(change, missing):
    # section 6, Nachbarn: every comparison is made over the covered query heads of the draw, so the
    # decision reads the per-head arrays; one missing or not in the planned form (prepare sets it
    # aside, and all three when they do not agree in draws and heads) leaves the specificity not testable
    b = make_bundle()                  # with the per-head arrays of T.add_head_keys: specific, "Ja"
    change(b)
    res = analyse(b)
    nb = neighbors_of(res)
    want = f"the neighbour draws per query head are missing or not in the planned form ({missing})"
    assert nb["testable"] is False and nb["reason"] == want, nb
    assert res["verdict"] == UNDECIDED, brief(res)


@pytest.mark.parametrize("value", [np.array([0.0, 0.5, 0.0]), np.array([False, True]), np.array([[False] * 3]),
                                   "no", np.array([0.0, np.nan, 0.0])],
                         ids=["not_yes_no", "two_of_three_seeds", "wrong_shape", "text", "nan"])
def test_f3_links_differ_not_in_the_planned_form_leaves_every_neighbour_quantity_unknown(value):
    # wave 2c: neighbors["links_differ"] says per seed of the budget arm whether the strong links of its evaluation
    # are those of baselines.json; only then is its neighbour control (drawn to match the credit of those links)
    # used.  Not one yes/no per seed: for no seed is it known that its neighbour control may be used.  The
    # specificity is not testable for that reason ("Fehlt eine dieser Angaben für einen Seed mit Block, ist die
    # Spezifität nicht prüfbar"), and every neighbour value of F is unknown, so the block is not shown above them.
    b = make_bundle()                  # without the defect: specific, block above the neighbours, "Ja"
    b["neighbors"]["links_differ"] = value
    res = analyse(b)
    nb = neighbors_of(res)
    assert nb["testable"] is False and nb["specific"] is None and "links_differ" not in nb, nb
    assert nb["reason"] == ("whether the neighbour control of every seed with a dense block may be used is unknown "
                            "(links_differ is not in the planned form)"), nb
    assert all(v == {"draws": [None] * 10, "size_ratio": {"xx": None, "yy": None}}
               for v in res["subspace"]["neighbors"].values()) and res["subspace"]["neighbors"]
    assert res["subspace"]["block_above_neighbors"] is False
    assert ("neighbors['links_differ']: not one yes/no per seed of the budget arm; whether the neighbour control of a "
            "seed may be used is unknown, so no neighbour value of F is used and the specificity is not testable") \
        in res["input_problems"]
    assert res["verdict"] == UNDECIDED, brief(res)


@pytest.mark.parametrize("value", [None, np.array([0, 0, 0]), [False, False, False]], ids=["none", "zeros", "list"])
def test_f3_links_differ_absent_or_all_no_changes_nothing(value):
    # Absent, None or no seed whose links differ: the analysis is that of the bundle without the key, bitwise
    # (the scenario factories and the bundles written before wave 2c have none).
    b = make_bundle()
    b["neighbors"]["links_differ"] = value
    res, base = analyse(b), T.run("ja")         # T.run("ja"): the analysis of make_bundle()
    _assert_same(res, base)
    assert res["verdict"] == JA and neighbors_of(res)["links_differ"] == [False, False, False]


def test_f3_planned_number_of_draws_comes_from_the_design():
    res = analyse(make_bundle(mutate=lambda b: (_keep_draws(20)(b), b["design"].__setitem__("n_draws", 20))))
    nb = neighbors_of(res)
    assert nb["n_draws"] == 60 and nb["testable"] is True and nb["specific"] is True, nb
    assert res["verdict"] == JA, brief(res)


# =========================================================================== F4 r*
R_STAR_TEXT = ("section 5, Kapazität: \"r* ist der kleinste tragende Rang. Er steht nur fest, wenn jeder kleinere "
               "Rang gelaufen und auswertbar ist oder nach Abschnitt 12 gekürzt wurde. Sonst ist r* unbekannt, und "
               "der Teil „Pfad“ der Bedingung Unterraum ist unklar.\"")


def _assert_r_star_unknown(res: dict, carrying: list[int]):
    assert res["main"]["r_star"] is None and res["main"]["r_star_unknown"] is True, R_STAR_TEXT
    assert res["main"]["carrying_ranks"] == carrying, brief(res)
    # A2 is trained out: a smaller rank is the reason, and no rank is withdrawn (review of wave 3b, R-F2)
    assert res["main"]["r_star_unknown_reason"] == "smaller_rank", brief(res)
    assert "carrying_ranks_withdrawn_not_trained_out" not in res["main"], brief(res)
    assert res["conditions"]["beats_capacity"] == PASS, brief(res)        # "Mindestens ein Rang trägt."
    assert res["conditions"]["same_subspace"] in (UNCLEAR, NA), brief(res)
    assert res["verdict"] == UNDECIDED, brief(res)
    assert T.R_STAR_SMALLER_RANK in res["caveats_not_checked"], res["caveats_not_checked"]


def test_f4_r_star_unknown_when_a_smaller_rank_did_not_run():
    # A3 (rank 0) delivered nothing; rank 0 can never be cut (section 12), so rank 1 carrying
    # does not make it r*; and a planted F of 0.1 for rank 0 could have refuted Unterraum
    b = make_bundle(f={"path": lambda r, p: 0.1 if r == 0 else 0.95},
                    mutate=lambda b: (b["arms"].pop("A3"), b["chain"]["cap"].pop("A3")))
    _assert_r_star_unknown(analyse(b), [1, 2, 4, 8])


def test_f4_r_star_unknown_when_a_smaller_rank_is_not_usable():
    # rank 0 runs but does not carry (K0 as good as A3); A4r1 ran with two seeds of three, so
    # rank 1 is not usable ("gelaufen und auswertbar"), and rank 2 carrying is not r*
    _assert_r_star_unknown(analyse(make_bundle(levels={"K0": 0.68}, arm_seeds={"A4r1": (0, 1)})), [2, 4, 8])


def test_f4_r_star_settled_when_the_smaller_ranks_were_cut_under_section_12():
    # section 12: "2. die Ränge 2 und 4 (A4r2, A4r4, K2, K4)".  Ranks 0 and 1 run and do not
    # carry, 2 and 4 were cut: r* = 8.  A variant runs with the arms that exist after the cut.
    res = analyse(make_bundle(levels={"K0": 0.68, "K1": 0.68}, drop_ranks=(2, 4)))
    assert res["main"]["r_star"] == 8 and res["main"]["r_star_unknown"] is False, brief(res)
    assert res["main"]["ranks_cut"] == [2, 4]
    assert all(v["ran"] for v in res["variants"].values()), brief(res)
    assert res["verdict"] == JA, brief(res)


def test_f4_a_partial_cut_is_not_a_cut():
    # K2 still delivered: ranks 2 and 4 were not cut as registered, they did not run
    b = make_bundle(levels={"K0": 0.68, "K1": 0.68},
                    mutate=lambda b: [b["arms"].pop(a) for a in ("A4r2", "A4r4", "K4")])
    res = analyse(b)
    assert res["main"]["ranks_cut"] == []
    _assert_r_star_unknown(res, [8])


# =========================================================================== the plan of the configuration (section 12)
CUTS_TEXT = ("section 12: \"Eine Kürzung steht in der Konfiguration des Hauptrasters (gekürzte Arme fehlen dort, "
             "gekürzte Seeds ebenso), und die Auswertung liest sie daraus. Ein geplanter Arm oder Seed ohne "
             "Ergebnisse ist nicht gelaufen, nicht gekürzt.\"")
ALL_ARMS = ("A1", "A2", "A2dense", "LIN", "A1c5", "A2c5", *PATH.values(), *T.CTRL.values())   # the factory's arms
RANKS_2_4 = ("A4r2", "A4r4", "K2", "K4")                  # section 12, cut 2: "die Ränge 2 und 4"
# the 5 % pair on seed 0: cut 1 of section 12 before wave 3b ("A1c5 und A2c5 auf einen Seed"); since then section 12
# never cuts A1c5 and A2c5 (R.7), and only a bundle without plan is judged from one seed of the pair
ONE_SEED = {"A1c5": (0,), "A2c5": (0,)}
NOT_CARRYING_0_1 = {"K0": 0.68, "K1": 0.68}               # K0 and K1 as good as A3 and A4r1: ranks 0 and 1 do not carry
# a "Ja" that rests on rank 2 (r* = 2): A4r2 recovers 80 % of the gap in both windows, every other path arm 10 %,
# as little as its control; without rank 2 no rank that ran can carry
RANK_2_CARRIES = {**{(a, w): 0.96 for a in PATH.values() for w in ("primary", "shifted")},
                  **{("A4r2", w): 0.68 for w in ("primary", "shifted")}}


def planned(*, cut=(), seeds=None):
    """Mutation: ``design["planned"]`` names every arm of the factory but those in ``cut``, each for
    every seed of the bundle unless ``seeds`` gives its planned seeds."""
    def mutate(b):
        b["design"]["planned"] = {a: list((seeds or {}).get(a, b["seeds"])) for a in ALL_ARMS if a not in cut}
    return mutate


def _plan(from_configuration=True, one_seed_pair=False, ranks_cut=(), not_allowed=(), without_results=()):
    """``result["plan"]`` (:func:`endpoints.plan_record`) of a bundle of the main grid with a plan."""
    return {"from_configuration": from_configuration, "main_grid": True, "one_seed_pair": one_seed_pair,
            "ranks_cut": list(ranks_cut), "not_allowed": list(not_allowed), "without_results": list(without_results)}


def _fewer_seeds(arm: str, label: str, seeds, every=(0, 1, 2)) -> str:
    """The message of :func:`endpoints.cuts_not_allowed` for an arm that section 12 never cuts planned for the
    seeds ``seeds`` only."""
    return (f"{arm} ({label}) is planned for the seeds {list(seeds)}, not for every seed {list(every)}; section 12 "
            f"never cuts it")


# the 5 % pair planned for seed 0 alone (wave 3b R.7: "a 5 % pair on fewer seeds is a cut that section 12 does not
# allow")
PAIR_ON_SEED_0 = (_fewer_seeds("A1c5", "alt_cap", [0]), _fewer_seeds("A2c5", "alt_budget", [0]))


def _partial_cut(not_in_the_plan: list[str], in_the_plan: list[str]) -> str:
    """The message of :func:`endpoints.cuts_not_allowed` for the ranks 2 and 4 cut in part."""
    return (f"the ranks 2 and 4 are cut in part: {not_in_the_plan} not in the plan, {in_the_plan} in it; section 12 "
            f"cuts the four arms only together, so the ranks of the arms not in the plan did not run")


def _all(*mutations):
    """Mutation: the mutations one after the other."""
    def mutate(b):
        for m in mutations:
            m(b)
    return mutate


@pytest.mark.parametrize("cut_arms_have_results", [False, True], ids=["cut_arms_absent", "cut_arms_with_results"])
def test_plan_cut_2_settles_r_star_at_rank_8(cut_arms_have_results):
    # Ranks 0 and 1 run and do not carry, rank 8 carries.  The plan makes the one cut of section 12, the ranks 2
    # and 4 (wave 3b R.7: "cut 2 (ranks 2 and 4, all four together) needs no cut 1"; before, the plan also cut the
    # 5 % pair to one seed first).  r* = 8 is settled ("Er steht nur fest, wenn jeder kleinere Rang gelaufen und
    # auswertbar ist oder nach Abschnitt 12 gekürzt wurde").  Results of the cut arms, should a bundle hold them,
    # are not read: the cut is read from the plan.
    b = make_bundle(levels=NOT_CARRYING_0_1, drop_ranks=() if cut_arms_have_results else (2, 4),
                    mutate=planned(cut=RANKS_2_4))
    res = analyse(b)
    assert res["main"]["r_star"] == 8 and res["main"]["r_star_unknown"] is False, CUTS_TEXT
    assert res["main"]["ranks_cut"] == [2, 4] and res["main"]["carrying_ranks"] == [8], brief(res)
    assert all(v["ran"] for v in res["variants"].values()), brief(res)
    assert res["verdict"] == JA and res["notes"] == [], brief(res)
    assert res["plan"] == _plan(ranks_cut=(2, 4))
    assert res["caveats_not_checked"] == []
    assert res["input_problems"] == ([f"arms[{a}]: not in the plan of the configuration, so cut; its results are not "
                                      f"used" for a in RANKS_2_4] if cut_arms_have_results else [])


def test_plan_ranks_2_and_4_planned_without_results_did_not_run():
    # the same results, but the plan has the four arms: "Ein geplanter Arm ... ohne Ergebnisse ist nicht
    # gelaufen, nicht gekürzt."  Ranks 2 and 4 did not run, so r* is unknown and the part "Pfad" of
    # Unterraum is unclear.  The four arms are planned and did not run, so the variant "Fenster" did not run (wave
    # 3e A.1, WINDOWS_TEXT: "Ist ein Arm nicht gelaufen ..., ist sie dann nicht gelaufen"; under wave 3b R.6 it ran
    # without them)
    b = make_bundle(levels=NOT_CARRYING_0_1, drop_ranks=(2, 4), mutate=planned())
    res = analyse(b)
    assert res["main"]["ranks_cut"] == [], CUTS_TEXT
    _assert_r_star_unknown(res, [8])
    # section 5, Unterraum: without r* the part "Pfad" is unclear; no seed pair of a path is read
    assert res["conditions"]["same_subspace"] == UNCLEAR and res["subspace"]["path"] == {}, res["subspace"]["state"]
    assert [v for v in T.VARIANTS if not res["variants"][v]["ran"]] == ["windows"], WINDOWS_TEXT
    assert res["verdict"] == UNDECIDED and res["reasons"] == [WINDOWS_NOT_RUN], brief(res)
    assert res["plan"] == _plan(without_results=RANKS_2_4)
    assert res["input_problems"] == [f"arms[{a}]: planned for the seeds [0, 1, 2], no results; the arm did not run"
                                     for a in RANKS_2_4]


@pytest.mark.parametrize("a4r2_has_results", [False, True], ids=["A4r2_absent", "A4r2_with_results"])
def test_plan_that_cuts_the_ranks_2_and_4_in_part_is_recorded_and_the_rank_did_not_run(a4r2_has_results):
    # the plan lacks A4r2 alone.  Section 12 cuts "die Ränge 2 und 4 (A4r2, A4r4, K2, K4)" together:
    # nothing is cut, the cut of A4r2 is recorded as one section 12 does not allow, and rank 2 did not
    # run, whatever results A4r2 has.  Rank 4 and rank 8 carry; below them rank 2 neither ran nor was
    # cut, so r* is unknown.
    def mutate(b):
        planned(cut=("A4r2",))(b)
        if not a4r2_has_results:
            del b["arms"]["A4r2"]
    res = analyse(make_bundle(levels=NOT_CARRYING_0_1, mutate=mutate))
    assert res["main"]["ranks_cut"] == [] and res["main"]["ranks_usable"][2] == {"path": False, "control": True}
    _assert_r_star_unknown(res, [4, 8])
    # rank 2 was not cut, so the variant "Fenster" reads it, and A4r2 is not in the plan (section 6)
    assert [v for v in T.VARIANTS if not res["variants"][v]["ran"]] == ["windows"], WINDOWS_TEXT
    not_allowed = res["plan"]["not_allowed"]
    assert len(not_allowed) == 1, not_allowed
    assert "['A4r2'] not in the plan, ['A4r4', 'K2', 'K4'] in it" in not_allowed[0], not_allowed
    assert not_allowed == [_partial_cut(["A4r2"], ["A4r4", "K2", "K4"])]
    assert f"plan: {not_allowed[0]}" in res["input_problems"]
    assert ("arms[A4r2]: not in the plan of the configuration, so cut; its results are not used"
            in res["input_problems"]) is a4r2_has_results


def test_plan_pair_planned_for_every_seed_with_results_for_one_did_not_run():
    # A1c5 and A2c5 are planned for the seeds 0, 1, 2 (section 12 cuts neither) and have results for seed 0 only:
    # they did not run, they were not cut.  So the variant "Deckel 5 %" did not run (section 6: "wenn
    # ihre eigenen Arme gelaufen sind"); it is not judged from one seed, and no arm ran with one seed.
    res = analyse(make_bundle(arm_seeds=ONE_SEED, mutate=planned()))
    assert [v for v in T.VARIANTS if not res["variants"][v]["ran"]] == ["cap5"], CUTS_TEXT
    assert res["verdict"] == UNDECIDED and res["reasons"] == ["Variante nicht gelaufen: Deckel 5 %"], brief(res)
    assert res["notes"] == []
    assert res["plan"] == _plan(without_results=("A1c5", "A2c5"))
    for a in ("A1c5", "A2c5"):
        assert f"arms[{a}]: results for the seeds [0], planned for the seeds [0, 1, 2]; the arm did not run" \
            in res["input_problems"], res["input_problems"]


def test_plan_pair_on_one_seed_is_a_cut_that_section_12_does_not_allow():
    # Before wave 3b this was cut 1, read from the plan: the pair ran with its one seed and was judged without the
    # seed criterion.  Since R.7 section 12 never cuts A1c5 and A2c5 ("Nie gekürzt werden ... A1c5 und A2c5"): the
    # plan is recorded as a cut that section 12 does not allow, which leaves the verdict open, and the pair is
    # judged with the seed criterion, which one seed cannot meet ("one_seed_pair ... with a plan a one-seed 5 %
    # pair is never allowed").  "Kontrolle mit einem Seed" is not in the table of section 7 and stays for bundles
    # without plan only (R.7; review of wave 3b, R-F3: before, it stood next to this verdict as well).
    res = analyse(make_bundle(arm_seeds=ONE_SEED, mutate=planned(seeds=ONE_SEED)))
    assert res["plan"] == _plan(not_allowed=PAIR_ON_SEED_0), CUTS_TEXT
    assert res["verdict"] == UNDECIDED and res["reasons"][0] == endpoints.CUT_NOT_ALLOWED + "; ".join(PAIR_ON_SEED_0)
    assert res["notes"] == [], brief(res)
    assert res["variants"]["cap5"]["readings"]["cap5"]["gap"] != PASS, brief(res)
    assert res["caveats_not_checked"] == [], res["caveats_not_checked"]


def test_plan_variant_arm_planned_with_one_seed_is_a_cut_not_allowed_without_the_one_seed_caveat():
    # A2dense planned and run with one seed.  Section 12 never cuts A2dense, so the plan is recorded as a cut it
    # does not allow; A2dense cannot be compared with A1 seed by seed, so the start variant did not run.  Before
    # the review of wave 3b (R-F3) the verdict also carried "Kontrolle mit einem Seed."; that caveat stays for
    # bundles without plan only (R.7)
    res = analyse(make_bundle(arm_seeds={"A2dense": (1,)}, mutate=planned(seeds={"A2dense": (1,)})))
    assert res["notes"] == [], brief(res)
    assert [v for v in T.VARIANTS if not res["variants"][v]["ran"]] == ["start"], brief(res)
    assert res["verdict"] == UNDECIDED, brief(res)
    assert res["plan"]["not_allowed"] == ["A2dense (budget_dense_start) is planned for the seeds [1], not for every "
                                          "seed [0, 1, 2]; section 12 never cuts it"]


@pytest.mark.parametrize("seeds", [ONE_SEED, {"A1c5": (0,), "A2c5": (1,)}, {"A1c5": (0,)}, {"A2dense": (1,)}],
                         ids=["pair_on_seed_0", "pair_on_seeds_0_and_1", "a1c5_on_seed_0", "a2dense_on_seed_1"])
@pytest.mark.parametrize("with_plan", [False, True], ids=["without_plan", "with_plan"])
def test_the_one_seed_caveat_stands_only_without_a_plan(seeds, with_plan):
    # wave 3b R.7: "one_seed_pair and the „Kontrolle mit einem Seed“ machinery stay for inferred designs without a
    # plan, but with a plan a one-seed 5 % pair is never allowed"; section 7 does not list the caveat.  An own arm of
    # a variant (A1c5, A2c5, A2dense) that ran with one seed: without a plan the caveat stands; with the plan that
    # plans it so, the plan is a cut that section 12 does not allow, which leaves the verdict open, and no caveat
    # stands (review of wave 3b, R-F3)
    res = analyse(make_bundle(arm_seeds=seeds, mutate=planned(seeds=seeds) if with_plan else None))
    assert res["notes"] == ([] if with_plan else [T.C_ONE_SEED]), brief(res)
    assert bool(res["plan"]["not_allowed"]) is with_plan, res["plan"]
    # without a plan the pair is judged from one seed iff A2c5 ran with one seed (endpoints.one_seed_pair)
    assert res["plan"]["one_seed_pair"] is (not with_plan and len(seeds.get("A2c5", (0, 1, 2))) == 1), res["plan"]


def test_plan_cut_2_needs_no_cut_1():
    # Before wave 3b section 12 cut "in dieser Reihenfolge: 1. A1c5 und A2c5 auf einen Seed; 2. die Ränge 2 und 4",
    # and a plan that cut the ranks with the pair on every seed was recorded as a cut it does not allow (verdict
    # "nicht entscheidbar").  Since R.7 the ranks 2 and 4 are the only cut, and it needs no other: r* = 8 is
    # settled, every condition is met, and the verdict is "Ja".
    res = analyse(make_bundle(levels=NOT_CARRYING_0_1, drop_ranks=(2, 4), mutate=planned(cut=RANKS_2_4)))
    assert res["main"]["r_star"] == 8 and res["notes"] == [], brief(res)
    assert res["conditions"] == {c: PASS for c in T.CONDITIONS} and all(v["ran"] for v in res["variants"].values())
    assert res["plan"] == _plan(ranks_cut=(2, 4)), CUTS_TEXT
    assert res["verdict"] == JA and res["verdict_label"] == verdict.VERDICT_LABELS[JA], brief(res)


def test_without_a_plan_the_cuts_are_inferred_and_the_report_says_so():
    # a bundle without design["planned"] (older bundles): both cuts are inferred from the results as
    # before (none of the four arms of the ranks 2 and 4 has results; the pair has results for one seed)
    res = analyse(make_bundle(levels=NOT_CARRYING_0_1, arm_seeds=ONE_SEED, drop_ranks=(2, 4)))
    assert res["main"]["r_star"] == 8 and res["verdict"] == JA and res["notes"] == [T.C_ONE_SEED], brief(res)
    assert res["caveats_not_checked"] == [T.C_CUTS_INFERRED]
    assert res["plan"] == {"from_configuration": False, "main_grid": True, "one_seed_pair": True, "ranks_cut": [2, 4],
                           "not_allowed": None, "without_results": None}


def test_plan_seeds_are_read_like_the_other_seeds():
    # integers as int, integral float or digits, in any order
    def mutate(b):
        planned()(b)
        b["design"]["planned"]["A1"] = ["2", 1.0, np.int64(0)]
    res = analyse(make_bundle(mutate=mutate))
    assert res["verdict"] == JA and res["input_problems"] == [] and res["plan"] == _plan(), brief(res)


@pytest.mark.parametrize("plan, match", [
    ([["A1", [0, 1, 2]]], "must be a dict"),
    ({1: [0, 1, 2]}, "not an arm name"),
    ({"A1": "012"}, "must be a list of seeds"),
    ({"A1": None}, "must be a list of seeds"),
    ({"A1": [0, 1, 1]}, "names a seed twice"),
    ({"A1": [0, 0.5, 2]}, "not an integer"),
    ({"A1": [0, True, 2]}, "not an integer"),
    ({"A1": []}, "names no seed"),
    ({"A1": [0, 1, 3]}, "not seeds of the bundle"),
], ids=["list", "key_no_name", "word", "none", "duplicate", "fraction", "bool", "empty", "foreign_seed"])
def test_plan_that_is_malformed_raises(plan, match):
    # a malformed plan is a malformed bundle, like a malformed list of the bundle's seeds
    with pytest.raises(ValueError, match=match):
        analyse(make_bundle(mutate=setitem("design", "planned", plan)))


def test_plan_pair_planned_for_two_different_single_seeds_is_not_allowed():
    # section 12 never cuts A1c5 and A2c5 (wave 3b R.7; before, it cut both to the same single seed).  A1c5 planned
    # and run on seed 0, A2c5 on seed 1: each is a cut that section 12 does not allow, and the pair cannot be
    # compared seed by seed, so the variant "Deckel 5 %" did not run
    seeds = {"A1c5": (0,), "A2c5": (1,)}
    res = analyse(make_bundle(arm_seeds=seeds, mutate=planned(seeds=seeds)))
    assert res["plan"] == _plan(not_allowed=(_fewer_seeds("A1c5", "alt_cap", [0]),
                                             _fewer_seeds("A2c5", "alt_budget", [1]))), CUTS_TEXT
    assert [v for v in T.VARIANTS if not res["variants"][v]["ran"]] == ["cap5"], brief(res)
    # no "Kontrolle mit einem Seed." with a plan (R.7; review of wave 3b, R-F3: before, it stood here)
    assert res["verdict"] == UNDECIDED and res["notes"] == [], brief(res)


def test_plan_with_one_arm_of_the_pair_on_one_seed_is_not_allowed():
    # A1c5 planned and run on seed 0, A2c5 planned and run on every seed: section 12 never cuts A1c5 (R.7)
    res = analyse(make_bundle(arm_seeds={"A1c5": (0,)}, mutate=planned(seeds={"A1c5": (0,)})))
    assert res["plan"] == _plan(not_allowed=(_fewer_seeds("A1c5", "alt_cap", [0]),)), CUTS_TEXT
    assert [v for v in T.VARIANTS if not res["variants"][v]["ran"]] == ["cap5"], brief(res)
    assert res["verdict"] == UNDECIDED, brief(res)


def test_plan_pair_on_one_seed_without_results_did_not_run():
    # the plan has the pair on seed 0 (a cut that section 12 does not allow since wave 3b R.7, recorded as such).
    # The bundle holds no results of it: "Ein geplanter Arm oder Seed ohne Ergebnisse ist nicht gelaufen, nicht
    # gekürzt."  The variant "Deckel 5 %" did not run, and no arm ran with one seed, so the verdict carries no
    # "Kontrolle mit einem Seed"
    def mutate(b):
        planned(seeds=ONE_SEED)(b)
        del b["arms"]["A1c5"], b["arms"]["A2c5"]
    res = analyse(make_bundle(arm_seeds=ONE_SEED, mutate=mutate))
    assert res["plan"] == _plan(not_allowed=PAIR_ON_SEED_0, without_results=("A1c5", "A2c5")), CUTS_TEXT
    assert [v for v in T.VARIANTS if not res["variants"][v]["ran"]] == ["cap5"], brief(res)
    assert res["verdict"] == UNDECIDED and res["notes"] == [], brief(res)


def test_plan_arm_with_results_for_more_seeds_than_planned_did_not_run():
    # the plan has the pair on seed 0 (not allowed since wave 3b R.7), but the pair has results for every seed: the
    # results are not those of the plan, and the arms did not run
    res = analyse(make_bundle(mutate=planned(seeds=ONE_SEED)))
    assert res["plan"] == _plan(not_allowed=PAIR_ON_SEED_0, without_results=("A1c5", "A2c5")), CUTS_TEXT
    assert [v for v in T.VARIANTS if not res["variants"][v]["ran"]] == ["cap5"], brief(res)
    assert res["verdict"] == UNDECIDED and res["notes"] == [], brief(res)
    for a in ("A1c5", "A2c5"):
        assert f"arms[{a}]: results for the seeds [0, 1, 2], planned for the seeds [0]; the arm did not run" \
            in res["input_problems"], res["input_problems"]


# ----------------------------------------------------------------- cuts as the configuration holds them
# A validated configuration cannot name in its design an arm it does not have ("design: unknown arms"), so an arm
# that it cuts ("gekürzte Arme fehlen dort", section 12) is absent from the design's roles as well as from the
# plan that collect.design_of writes.  The cuts are judged by role.
REPO = Path(__file__).resolve().parents[1]
CORE_CONFIG = REPO / "configs" / "pythia410m_core.yaml"
PAIR = ("A1c5", "A2c5")


def _core_design_without(tmp_path, arms=(), one_seed=()) -> dict:
    """The design that ``collect.design_of`` writes for a copy of ``configs/pythia410m_core.yaml`` in which the
    arms ``arms`` are cut as a configuration holds a cut: absent from ``arms`` and from the design's roles (the
    validator refuses a design that names them); the arms ``one_seed`` are planned for seed 0 alone."""
    raw = yaml.safe_load(CORE_CONFIG.read_text(encoding="utf-8"))
    raw["arms"] = [a for a in raw["arms"] if a["name"] not in arms]
    for a in raw["arms"]:
        if a["name"] in one_seed:
            a["seeds"] = [0]
    design = raw["design"]
    for role in ("path", "capacity"):
        design[role] = {r: a for r, a in design[role].items() if a not in arms}
    for role in ("bias", "budget_dense_start", "linear", "alt_cap", "alt_budget"):
        if design.get(role) in arms:
            design[role] = None
    path = tmp_path / "pythia410m_core_cut.yaml"
    path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return collect.design_of(config.load_config(path))


def _never_cut(role: str) -> str:
    return f"{role} has no arm in the configuration; section 12 never cuts it"


@pytest.mark.parametrize("arms, one_seed, want", [
    ((), (), []),
    (RANKS_2_4, (), []),
    (RANKS_2_4, PAIR, list(PAIR_ON_SEED_0)),
    ((), PAIR, list(PAIR_ON_SEED_0)),
    (("A4r2", "K2"), (), [_partial_cut(["path[2] (no arm)", "capacity[2] (no arm)"], ["A4r4", "K4"])]),
    (("K2",), (), [_partial_cut(["capacity[2] (no arm)"], ["A4r2", "A4r4", "K4"])]),
    (("A4r4", "K4"), PAIR, [*PAIR_ON_SEED_0, _partial_cut(["path[4] (no arm)", "capacity[4] (no arm)"], ["A4r2", "K2"])]),
    (("A3", "K0"), (), [_never_cut("path[0]"), _never_cut("capacity[0]")]),
    (("A4r1", "K1"), (), [_never_cut("path[1]"), _never_cut("capacity[1]")]),
    (("K8",), (), [_never_cut("capacity[8]")]),
    (("A2dense",), (), [_never_cut("budget_dense_start")]),
    (("LIN",), (), [_never_cut("linear")]),
    (PAIR, (), [_never_cut("alt_cap"), _never_cut("alt_budget")]),
    ((), ("A2c5",), [_fewer_seeds("A2c5", "alt_budget", [0])]),
], ids=["uncut", "ranks_2_and_4", "ranks_2_and_4_and_pair_on_one_seed", "pair_on_one_seed", "rank_2_alone",
        "K2_alone", "rank_4_alone_and_pair_on_one_seed", "A3_and_K0", "A4r1_and_K1", "K8", "A2dense", "LIN", "pair",
        "A2c5_alone_on_one_seed"])
def test_plan_cuts_written_into_the_configuration_are_judged_by_role(tmp_path, arms, one_seed, want):
    # section 12 (wave 3b R.7): "die Ränge 2 und 4 (A4r2, A4r4, K2, K4). Nie gekürzt werden A1, A2, A2dense, A3,
    # K0, A4r1, K1, A4r8, K8, LIN, A1c5 und A2c5."  Before wave 3b the 5 % pair on one seed was cut 1 and had to
    # come before the ranks 2 and 4 (the cases "ranks_2_and_4", "ranks_2_and_4_and_pair_on_one_seed",
    # "pair_on_one_seed", "rank_4_alone_and_pair_on_one_seed", "pair" and "A2c5_alone_on_one_seed" had other
    # messages).
    design = _core_design_without(tmp_path, arms, one_seed)
    assert endpoints.main_grid(design) is True
    assert endpoints.cuts_not_allowed(design, [0, 1, 2]) == want, CUTS_TEXT


def _not_read(arms):
    """Mutation: what collect leaves out when the arms ``arms`` are not in the configuration (it reads no file of
    them): their results, links, blocks, numbers of the chain and the path comparisons of their ranks."""
    def mutate(b):
        for a in arms:
            del b["arms"][a]
            b["links"].pop(a, None)
            b["blocks"].pop(a, None)
            for section in ("noise_arm", "cap", "budget", "credit_arith"):
                b["chain"][section].pop(a, None)
        for r, a in PATH.items():
            if a in arms:
                for part in ("path", "path_full", "block_vs_path"):
                    b["subspace"][part].pop(r, None)
    return mutate


@pytest.mark.parametrize("cut", ["ranks_2_and_4", "rank_2_alone"])
def test_plan_cut_of_rank_2_alone_written_into_the_configuration_leaves_the_verdict_open(tmp_path, cut):
    # The "Ja" of RANK_2_CARRIES rests on rank 2.  The configuration cuts (with the 5 % pair on every seed; before
    # wave 3b it also cut the pair to one seed, cut 1):
    # - the ranks 2 and 4, as section 12 allows: every rank that ran cannot carry, and the verdict is "Nein"
    #   ("Nach einer Kürzung meinen „jeder gelaufene Pfad-Arm“ und „jeder gelaufene Rang“ die übrigen");
    # - rank 2 alone (A4r2 and K2), which section 12 does not allow: rank 2 was not cut, so it is a planned rank
    #   that did not run ("nicht gelaufen, nicht gekürzt").  The main analysis refutes E3 over the other ranks,
    #   but the variant "Fenster" reads every rank that was not cut and did not run, so the unknown rank carries
    #   no "Nein" (section 4: "Ein unbekannter Wert zählt nie für ein Bestehen oder ein Widerlegen").
    arms = RANKS_2_4 if cut == "ranks_2_and_4" else ("A4r2", "K2")
    design = _core_design_without(tmp_path, arms)
    res = analyse(make_bundle(levels=RANK_2_CARRIES, mutate=_all(setitem("design", design), _not_read(arms))))
    assert res["main"]["r_star"] is None and res["conditions"]["recovery"] == FAIL, brief(res)
    assert res["notes"] == [] and res["caveats_not_checked"] == [], brief(res)
    if cut == "ranks_2_and_4":
        assert res["plan"] == _plan(ranks_cut=(2, 4)), CUTS_TEXT
        assert all(v["ran"] for v in res["variants"].values()), brief(res)
        assert res["verdict"] == NEIN and res["contradictions"] == {}, brief(res)
    else:
        item = _partial_cut(["path[2] (no arm)", "capacity[2] (no arm)"], ["A4r4", "K4"])
        assert res["plan"] == _plan(not_allowed=(item,)), CUTS_TEXT
        assert [v for v in T.VARIANTS if not res["variants"][v]["ran"]] == ["windows"], WINDOWS_TEXT
        # section 12: the cut leaves the verdict open, and so does the variant that did not run
        assert res["verdict"] == UNDECIDED and res["reasons"] == [endpoints.CUT_NOT_ALLOWED + item, WINDOWS_NOT_RUN], \
            brief(res)


def test_a_design_that_is_not_the_main_grid_cuts_nothing():
    # configs/pythia410m_checkpoints.yaml: the cap and the budget arm, one seed.  Section 12 cuts the main grid
    # ("Eine Kürzung steht in der Konfiguration des Hauptrasters"); this design has no 5 % pair and no rank, and
    # none was cut
    design = collect.design_of(config.load_config(REPO / "configs" / "pythia410m_checkpoints.yaml"))
    assert endpoints.main_grid(design) is False
    assert endpoints.cuts_not_allowed(design, [0]) == []

    def only_a1_a2(b):
        for a in set(b["arms"]) - {"A1", "A2"}:
            del b["arms"][a]
    for plan in (True, False):
        d = dict(design) if plan else {k: v for k, v in design.items() if k != "planned"}
        res = analyse(make_bundle(seeds=(0,), mutate=_all(only_a1_a2, setitem("design", d))))
        assert res["plan"] == {"from_configuration": plan, "main_grid": False, "one_seed_pair": False, "ranks_cut": [],
                               "not_allowed": None, "without_results": [] if plan else None}, res["plan"]
        assert not any(p.startswith("plan:") for p in res["input_problems"]), res["input_problems"]


# ----------------------------------------------------------------- the plan of a seed subset
# A report on the seeds that ran first is an interim report, no finding (collect(cfg, out, seeds=...)).  The bundle
# of such a subset holds the plan of its seeds (design["planned"]) and the plan of the whole configuration
# (design["full_plan"], as collect.design_of writes it); section 12 judges the plan of the configuration.
CONFIG_SEEDS = [0, 1, 2, 3, 4]      # the configuration of the subset: the bundle's seeds 0, 1, 2 and the seeds 3, 4


def subset_of(full_plan: dict, config_seeds=CONFIG_SEEDS):
    """Mutation: the bundle (seeds 0, 1, 2) is the seed subset of a configuration with the seeds ``config_seeds``
    whose plan is ``full_plan``: ``design["planned"]`` is that plan restricted to the bundle's seeds and
    ``design["full_plan"]`` the plan of the whole configuration; an arm planned for no seed of the subset is not
    read (collect reads no file of it)."""
    def mutate(b):
        here = {a: [s for s in got if s in b["seeds"]] for a, got in full_plan.items()}
        _not_read([a for a in ALL_ARMS if not here.get(a)])(b)
        b["design"]["planned"] = {a: got for a, got in here.items() if got}
        b["design"]["full_plan"] = {"seeds": list(config_seeds), "planned": full_plan}
    return mutate


def _pair_on(alt_cap: int, alt_budget: int) -> dict:
    """The plan of :data:`CONFIG_SEEDS` with every arm on every seed but the 5 % pair, A1c5 on the seed ``alt_cap``
    and A2c5 on the seed ``alt_budget``."""
    return {a: {"A1c5": [alt_cap], "A2c5": [alt_budget]}.get(a, CONFIG_SEEDS) for a in ALL_ARMS}


def test_plan_of_a_seed_subset_is_judged_against_the_plan_of_the_whole_configuration():
    # The configuration plans every arm for its five seeds; the seeds 0, 1, 2 that ran first hold that plan
    # restricted to them: no cut, the "Ja" of the factory.
    res = analyse(make_bundle(mutate=subset_of({a: CONFIG_SEEDS for a in ALL_ARMS})))
    assert res["plan"] == _plan(), CUTS_TEXT
    assert res["verdict"] == JA and res["input_problems"] == [] and res["notes"] == [], brief(res)
    # The configuration plans the 5 % pair for seed 3 alone, outside the subset.  Before wave 3b that was cut 1, a
    # cut that section 12 allows, and the subset was open only because its pair did not run; since R.7 section 12
    # never cuts A1c5 and A2c5, so it is a cut that section 12 does not allow, named with the seeds of the whole
    # configuration.  In the subset the pair did not run, so the variant "Deckel 5 %" did not run either.
    res = analyse(make_bundle(mutate=subset_of(_pair_on(3, 3))))
    items = tuple(_fewer_seeds(a, role, [3], CONFIG_SEEDS) for a, role in (("A1c5", "alt_cap"), ("A2c5", "alt_budget")))
    assert res["plan"] == _plan(not_allowed=items), CUTS_TEXT
    assert [v for v in T.VARIANTS if not res["variants"][v]["ran"]] == ["cap5"], brief(res)
    assert res["verdict"] == UNDECIDED and res["reasons"][0] == endpoints.CUT_NOT_ALLOWED + "; ".join(items), brief(res)
    # the same plan judged by the subset's seeds alone (no full_plan): the pair is not in the plan at all
    alone = analyse(make_bundle(mutate=_all(subset_of(_pair_on(3, 3)), lambda b: b["design"].pop("full_plan"))))
    assert alone["plan"]["not_allowed"] == [f"{a} ({role}) is not in the plan; section 12 never cuts it"
                                            for a, role in (("A1c5", "alt_cap"), ("A2c5", "alt_budget"))]


def test_plan_of_a_seed_subset_names_a_cut_of_the_whole_configuration_that_section_12_does_not_allow():
    # the configuration plans A1c5 on seed 3 and A2c5 on seed 4, both outside the subset: section 12 never cuts
    # either (wave 3b R.7; before, the message said that the pair was not cut to the same single seed)
    res = analyse(make_bundle(mutate=subset_of(_pair_on(3, 4))))
    items = (_fewer_seeds("A1c5", "alt_cap", [3], CONFIG_SEEDS), _fewer_seeds("A2c5", "alt_budget", [4], CONFIG_SEEDS))
    assert res["plan"] == _plan(not_allowed=items), CUTS_TEXT
    assert res["verdict"] == UNDECIDED and res["reasons"][0] == endpoints.CUT_NOT_ALLOWED + "; ".join(items), brief(res)
    # and a configuration that plans K8 for some seeds only (every other arm for every seed): section 12 never
    # cuts it, although the subset holds K8 for each of its seeds
    plan = {**{a: CONFIG_SEEDS for a in ALL_ARMS}, "K8": [0, 1, 2, 3]}
    got = analyse(make_bundle(mutate=subset_of(plan)))["plan"]["not_allowed"]
    assert got == ["K8 (capacity[8]) is planned for the seeds [0, 1, 2, 3], not for every seed [0, 1, 2, 3, 4]; "
                   "section 12 never cuts it"], got


@pytest.mark.parametrize("change, match", [
    (lambda d: d.update(full_plan=[CONFIG_SEEDS, d["full_plan"]["planned"]]), "must be a dict with the keys"),
    (lambda d: d["full_plan"].update(extra=1), "must be a dict with the keys"),
    (lambda d: d["full_plan"].update(seeds=[0, 1, 3, 4]), r"lacks the seeds \[2\] of the bundle"),
    (lambda d: d["full_plan"].update(seeds=[0, 1, 2, 2, 3, 4]), "twice"),
    (lambda d: d["full_plan"]["planned"].update(A1=[0, 1, 2, 3, 5]), r"names the seeds \[5\], which are not seeds of "
                                                                     r"design\['full_plan'\]"),
    (lambda d: d["full_plan"]["planned"].update(A1=[0, 1, 3, 4]), "is not design\\['full_plan'\\]\\['planned'\\] "
                                                                  "restricted to the seeds of the bundle"),
    (lambda d: d["full_plan"]["planned"].pop("A3"), "restricted to the seeds of the bundle"),
    (lambda d: d.pop("planned"), r"needs design\['planned'\]"),
], ids=["list", "extra_key", "bundle_seed_outside", "seed_twice", "foreign_seed", "not_the_restriction",
        "arm_absent_from_full_plan", "no_plan_of_the_bundle"])
def test_plan_of_a_seed_subset_that_is_malformed_raises(change, match):
    # a malformed plan is a malformed bundle (design["planned"] likewise, test_plan_that_is_malformed_raises)
    def mutate(b):
        subset_of(_pair_on(3, 3))(b)
        change(b["design"])
    with pytest.raises(ValueError, match=match):
        analyse(make_bundle(mutate=mutate))


# =========================================================================== F5 measures and readings
@pytest.mark.parametrize("arm, reading, m", [("A2", "primary", "KA"), ("A1", "late", "KN"), ("A2", "shifted", "KA")])
def test_f5_completeness_needs_both_measures_in_every_reading_of_a1_and_a2(arm, reading, m):
    # "Vollständigkeit: A1 und A2 sind gelaufen."; "für beide Maße und jede benutzte Lesart"
    res = analyse(make_bundle(mutate=lambda b: b["arms"][arm]["kl"][reading].pop(m)))
    assert res["chain"]["completeness"] == FAIL, brief(res)
    assert f"{arm}: KL {m}, reading {reading}" in res["chain_details"]["completeness"]["missing"]
    assert res["verdict"] == UNDECIDED, brief(res)


def test_f5_a_variant_needs_both_measures_of_every_arm_it_reads():
    # the windows read the path arms: without their KA in the shifted window the variant did not
    # run, even though the KN readings would refute E3 there ("eine Variante, die sie braucht,
    # ist nicht gelaufen")
    b = make_bundle(levels={(a, "shifted"): 1.0 for a in PATH.values()},
                    mutate=lambda b: [b["arms"][a]["kl"]["shifted"].pop("KA") for a in PATH.values()])
    res = analyse(b)
    assert res["variants"]["windows"]["ran"] is False, brief(res)
    assert res["chain"]["completeness"] == PASS, brief(res)     # only A1 and A2 are checked there
    assert res["verdict"] == UNDECIDED, brief(res)


# =========================================================================== F6 parity of A2dense unknown
@pytest.mark.parametrize("mutate", [
    lambda b: b["chain"]["budget"].pop("A2dense"),
    set_values("chain", "budget", "A2dense", "active_ratio_stream", index=(0, 0), value=np.nan),
    setitem("chain", "budget", "A2dense", "head_ratio_max", np.ones((2, 2))),
], ids=["missing", "nan", "two_of_three_seeds"])
def test_f6_start_variant_with_unknown_parity_did_not_run(mutate):
    # unknown is not "violated": "dass es die Budget-Parität nicht einhält, verhindert aber kein
    # Urteil: Dann gilt die Variante als gelaufen" needs a known violation; unknown parity is a
    # premise not given (section 4), and the variant needs it
    res = analyse(make_bundle(mutate=mutate))
    assert res["variants"]["start"]["ran"] is False, brief(res)
    assert res["verdict"] == UNDECIDED, brief(res)


def test_f6_unknown_parity_of_a_lower_a2dense_leaves_a2_trained_out_unknown():
    # section 4: "Dasselbe gilt für A2, wenn A2dense die Budget-Parität einhält und ein auf diese
    # Weise kleineres Trainingsziel erreicht."  With the parity unknown, A2's being trained out
    # is unknown, and nothing rests on it: E2 is not refuted.
    res = analyse(make_nein(objectives={"A2dense": 0.8}, mutate=lambda b: b["chain"]["budget"].pop("A2dense")))
    assert res["main"]["budget_arm_trained_out"] is None, brief(res)
    assert res["conditions"]["gap"] != FAIL and res["verdict"] != NEIN, brief(res)


def test_f6_known_violation_of_parity_does_not_stop_the_verdict():
    # the contrast: A2dense breaks parity (known), so A2 stays trained out and the "Nein" stands
    b = make_nein(objectives={"A2dense": 0.8},
                  mutate=setitem("chain", "budget", "A2dense", "active_ratio_stream", np.full((3, 2), 1.2)))
    res = analyse(b)
    assert res["main"]["budget_arm_trained_out"] is True and res["variants"]["start"]["ran"] is True, brief(res)
    assert res["verdict"] == NEIN, brief(res)


# =========================================================================== F7 training objective unknown
@pytest.mark.parametrize("objective", [
    lambda o: o * np.array([np.nan, 1.0, 1.0]), lambda o: o * np.array([np.inf, 1.0, 1.0]),
    lambda o: o[:2], lambda o: 0.98, lambda o: None, lambda o: "0.98",
], ids=["nan_seed0", "inf_seed0", "two_of_three_seeds", "scalar", "missing", "text"])
def test_f7_unknown_objective_of_a2_leaves_trained_out_unknown(objective):
    # "eine Voraussetzung, die von ihr abhängt (gelaufen, austrainiert, ...) gilt als nicht
    # gegeben, sodass nichts auf ihr ruhen kann": the clear "Nein" of E2 needs A2 trained out
    b = make_nein(mutate=lambda b: b["arms"]["A2"].__setitem__("objective", objective(b["arms"]["A2"]["objective"])))
    res = analyse(b)
    assert res["main"]["budget_arm_trained_out"] is None, brief(res)
    assert res["conditions"]["gap"] != FAIL and res["verdict"] != NEIN, brief(res)


def test_f7_path_arms_with_unknown_objective_cannot_refute_e3():
    # "E3 kann nur widerlegt sein, wenn A3, A4r1 und A4r8 gelaufen und austrainiert sind."
    assert analyse(make_bundle(levels=E3_REFUTED))["conditions"]["recovery"] == FAIL
    b = make_bundle(levels=E3_REFUTED,
                    mutate=lambda b: [b["arms"][a].__setitem__("objective", np.full(3, np.nan)) for a in PATH.values()])
    res = analyse(b)
    assert res["conditions"]["recovery"] != FAIL and res["verdict"] != NEIN, brief(res)


def test_f7_usable_and_trained_out_on_an_unknown_objective():
    b = make_bundle(mutate=lambda b: (b["arms"]["A3"].__setitem__("objective", np.array([0.68, np.nan, 0.7])),
                                      b["arms"]["A2"].__setitem__("objective", np.array([0.6]))))
    p = endpoints.prepare(b)
    assert endpoints.usable(p, "A3", "A1") is False
    assert endpoints.usable(p, "A4r1", "A1") is True
    assert endpoints.trained_out(p, "A2", "A1") is None
    assert endpoints.prepare(p) is p                          # idempotent


# =========================================================================== F8 chain arrays per seed and side
@pytest.mark.parametrize("check, mutate", [
    ("cap_holds", setitem("chain", "cap", "A1", "frac_over", np.zeros((1, 2)))),
    ("cap_holds", setitem("chain", "cap", "A1", "dense_credit", 0.0)),
    ("cap_holds", lambda b: b["chain"]["cap"].pop("A1")),
    ("budget_parity", setitem("chain", "budget", "A2", "active_ratio_stream", np.full((2, 2), 0.99))),
    ("budget_parity", set_values("chain", "budget", "A2", "head_ratio_max", index=(1, 1), value=np.nan)),
    ("noise_floor", setitem("chain", "noise_arm", "A2", "KA", np.full(1, 1e-6))),
    ("credit_arithmetic", setitem("chain", "credit_arith", "A2", np.full(1, 1e-5))),
], ids=["cap_one_seed", "cap_scalar", "cap_missing", "parity_two_seeds", "parity_nan", "noise_one_seed",
        "credit_one_seed"])
def test_f8_chain_check_with_values_not_in_the_planned_form_is_missing(check, mutate):
    # "Eine Prüfung der Messkette, die sie braucht, ist dann nicht bestanden" -- it is missing
    # ("fehlt sie: nicht entscheidbar"), neither passed nor failed on a guess
    res = analyse(make_bundle(mutate=mutate))
    assert res["chain"][check] == NA, brief(res)
    assert res["verdict"] == UNDECIDED, brief(res)


def test_f8_unknown_budget_use_cannot_refute_e2():
    # E2 "widerlegt" needs A2 to use its budget; a missing row of the parity numbers leaves that unknown
    b = make_nein(mutate=setitem("chain", "budget", "A2", "active_ratio_stream", np.full((2, 2), 0.99)))
    res = analyse(b)
    assert res["main"]["gap"]["budget_arm_uses_budget"] is None, brief(res)
    assert res["conditions"]["gap"] != FAIL and res["verdict"] != NEIN, brief(res)


EVAL_NOT_CHECKED = "Vorbehalt nicht prüfbar: Die aktiven Neuronen von A2 gegenüber A1 auf den Auswertungsdokumenten fehlen."


@pytest.mark.parametrize("field, eval_known, uses_budget, gap_ja, gap_nein", [
    ("head_ratio_max", True, True, PASS, FAIL),
    ("active_ratio_stream", True, None, PASS, UNCLEAR),
    ("active_ratio_eval", False, True, UNCLEAR, UNCLEAR),
])
def test_f8_each_number_of_the_budget_parity_is_a_quantity_of_its_own(field, eval_known, uses_budget, gap_ja,
                                                                       gap_nein):
    # section 4, "Fehlende Werte": "Fehlt eine Größe ganz oder teilweise ..., ist sie unbekannt.  Eine Prüfung der
    # Messkette, die sie braucht, ist dann nicht bestanden; ... eine Voraussetzung, die von ihr abhängt (...,
    # Budget genutzt, ...), gilt als nicht gegeben".  The parity needs all three numbers; E2 reads two of them
    # (section 5, E2 "erfüllt": "Auf den Auswertungsdokumenten (primäres Fenster) hat A2 in jedem Seed je Seite
    # höchstens 105 % der aktiven Neuronen pro Token von A1"; "widerlegt": "nutzt sein Budget: In jedem Seed hat es
    # je Seite auf dem zurückgehaltenen Strom und auf den Auswertungsdokumenten (primäres Fenster) mindestens 95 %
    # ..."), and the head ratio neither (review of wave 3b, R-F1: before, any unknown number of the three left E2
    # unclear).  One value of A2 unknown in seed 1, side q: the chain check of the parity is missing in each case
    # (verdict "nicht entscheidbar"); E2 of the clear "Ja" and of the clear "Nein" is what the two known numbers
    # give, and the note that the numbers of the evaluation documents are missing stands only when they are.
    mutate = set_values("chain", "budget", "A2", field, index=(1, 0), value=np.nan)
    res = analyse(make_bundle(mutate=mutate))
    assert res["chain"]["budget_parity"] == NA and res["verdict"] == UNDECIDED, brief(res)
    gap = res["main"]["gap"]
    want_eval = True if eval_known else None
    assert (gap["eval_ratio_ok"], gap["eval_budget_used"], gap["budget_arm_uses_budget"]) == (
        want_eval, want_eval, uses_budget), gap
    assert res["conditions"]["gap"] == gap_ja, brief(res)
    assert gap["M_star"] == (["KA", "KN"] if gap_ja == PASS else []), gap
    if gap_ja == PASS:                     # with M*, E3 and Kapazität are read as in the clear "Ja"
        assert res["conditions"] == {c: PASS for c in T.CONDITIONS}, brief(res)
    assert (EVAL_NOT_CHECKED in res["caveats_not_checked"]) is not eval_known, res["caveats_not_checked"]
    assert res["notes"] == [], brief(res)
    assert f"chain[budget][A2][{field}]: not 3 seeds of values that are finite or +inf" in res["input_problems"], \
        res["input_problems"]
    nein = analyse(make_nein(mutate=mutate))
    assert nein["conditions"]["gap"] == gap_nein and nein["verdict"] == UNDECIDED, brief(nein)
    assert nein["chain"]["budget_parity"] == NA, brief(nein)


def test_f8_cap_check_of_path_arms_without_numbers_counts_them_as_not_run():
    b = make_bundle(levels=E3_REFUTED,
                    mutate=lambda b: [b["chain"]["cap"][a].__setitem__("dense_credit", np.zeros((0, 2)))
                                      for a in PATH.values()])
    res = analyse(b)
    assert res["conditions"]["recovery"] != FAIL and res["verdict"] != NEIN, brief(res)


def test_f8_chain_arrays_follow_the_seeds_of_their_arm():
    # a bundle without plan whose 5 % pair ran with one seed (cut 1 of section 12 before wave 3b, still judged from
    # that seed without a plan, endpoints.one_seed_pair): their chain numbers come for that one seed
    res = analyse(make_bundle(arm_seeds={"A1c5": (0,), "A2c5": (0,)}))
    assert res["variants"]["cap5"]["ran"] is True, brief(res)


# =========================================================================== F9 credit arithmetic
@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_f9_unknown_credit_arithmetic_is_missing_not_passed(value):
    res = analyse(make_bundle(mutate=setitem("chain", "credit_arith", "A2", np.array([1e-5, value, 1e-5]))))
    assert res["chain"]["credit_arithmetic"] == NA, brief(res)
    assert res["verdict"] == UNDECIDED, brief(res)


# =========================================================================== F10 blocks for every seed
def _blocks_of_seeds(keep):
    def mutate(b):
        for blk in b["blocks"]["A2"].values():
            blk["n_dense"], blk["dc_num"] = np.asarray(blk["n_dense"])[keep], np.asarray(blk["dc_num"])[keep]
            blk["kl_stage"] = {m: np.asarray(v)[keep] for m, v in blk["kl_stage"].items()}
    return mutate


def test_f10_block_arrays_for_fewer_seeds_leave_the_definition_undecomposed():
    res = analyse(make_bundle(mutate=_blocks_of_seeds([0, 1])))
    assert res["conditions"]["dauerfeuer"] in (UNCLEAR, NA), brief(res)
    assert res["conditions"]["few_components"] in (UNCLEAR, NA), brief(res)
    assert not res["variants"]["dense_by_window"]["ran"] and not res["variants"]["dense_by_threshold"]["ran"]
    assert res["verdict"] == UNDECIDED, brief(res)


def test_f10_a_block_of_one_seed_cannot_show_that_no_seed_has_a_dense_neuron():
    # E1 "widerlegt": "A2 hat in keinem Seed ein dichtes Neuron" -- unknown for seeds 1 and 2
    assert analyse(make_bundle(blocks=NO_DENSE))["conditions"]["dauerfeuer"] == FAIL
    res = analyse(make_bundle(blocks=NO_DENSE, mutate=_blocks_of_seeds([0])))
    assert res["conditions"]["dauerfeuer"] != FAIL and res["verdict"] != NEIN, brief(res)


# =========================================================================== F11 c(σ) with an unknown stage
@pytest.mark.parametrize("stage, expected", [("none", [None, 4, 4]), ("r2", [None, 4, 4]), ("r8", [4, 4, 4])])
def test_f11_component_count_stops_at_an_unknown_stage(stage, expected):
    # c(σ) is the smallest stage that replaces the block; an unknown stage up to it cannot be
    # skipped, one beyond it does not matter
    b = make_bundle(mutate=set_values("blocks", "A2", "primary", "kl_stage", "KA",
                                      index=(0, STAGES.index(stage), 0), value=np.nan))
    blk = endpoints.prepare(b)["blocks"]["A2"]["primary"]
    assert endpoints.component_counts(blk, ["KA", "KN"]) == expected


def test_f11_unknown_c_makes_the_neighbour_comparison_not_testable():
    b = make_bundle(mutate=set_values("blocks", "A2", "primary", "kl_stage", "KA", index=(0, STAGES.index("r2"), 0),
                                      value=np.nan))
    res = analyse(b)
    assert res["main"]["few_components"]["c_per_seed"] == [None, 4, 4]
    assert neighbors_of(res)["reason"] == "c(σ) is not defined in a seed with a dense block"
    assert res["conditions"]["few_components"] in (UNCLEAR, NA) and res["verdict"] == UNDECIDED, brief(res)


# =========================================================================== F12 F on the planned documents
def _block_sums(fn):
    def mutate(b):
        for p, s in b["subspace"]["block"].items():
            b["subspace"]["block"][p] = fn(s)
    return mutate


@pytest.mark.parametrize("fn", [
    lambda s: {k: v[:47] for k, v in s.items()},
    lambda s: {k: v[:1] for k, v in s.items()},
    lambda s: {**s, "xx": s["xx"][:47]},
    lambda s: {**s, "yy": np.where(np.arange(48) == 3, np.nan, s["yy"])},
    lambda s: {"xy": s["xy"], "xx": s["xx"]},
], ids=["47_documents", "one_document", "unequal_lengths", "nan", "yy_missing"])
def test_f12_f_needs_the_planned_documents(fn):
    # "für F jedes der 48": a block F from other documents is unknown, so the block part of
    # Unterraum cannot be met
    res = analyse(make_bundle(mutate=_block_sums(fn)))
    assert res["subspace"]["block_same"] is False, brief(res)
    assert res["conditions"]["same_subspace"] in (UNCLEAR, NA) and res["verdict"] == UNDECIDED, brief(res)
    assert any(p.startswith("subspace[block]") for p in res["input_problems"]), res["input_problems"]


def test_f12_planned_number_of_documents_comes_from_the_design():
    def mutate(b):
        cut = lambda s: {k: v[:47] for k, v in s.items()}       # noqa: E731
        for part in ("block", "block_full"):
            b["subspace"][part] = {p: cut(s) for p, s in b["subspace"][part].items()}
        b["subspace"]["neighbors"] = {p: [cut(s) for s in v] for p, v in b["subspace"]["neighbors"].items()}
        for part in ("path", "path_full", "block_vs_path"):
            b["subspace"][part] = {r: {k: cut(s) for k, s in d.items()} for r, d in b["subspace"][part].items()}
        b["design"]["n_docs_subspace"] = 47
    assert analyse(make_bundle(mutate=mutate))["verdict"] == JA


@pytest.mark.parametrize("sums", [None, {}, {"xy": [1.0], "xx": [1.0]}, {"xy": [1.0, 2.0], "xx": [1.0], "yy": [1.0]},
                                  {"xy": [np.inf], "xx": [1.0], "yy": [1.0]}, {"xy": "a", "xx": [1.0], "yy": [1.0]}])
def test_f12_f_value_of_sums_not_in_the_planned_form_is_unknown(sums):
    out = endpoints.f_value(sums)
    assert np.isnan(out["value"]) and np.isnan(out["lo"]) and np.isnan(out["hi"])


# =========================================================================== F13 neighbour values of F
@pytest.mark.parametrize("mutate", [
    lambda b: [b["subspace"]["neighbors"].__setitem__(p, v[:9]) for p, v in list(b["subspace"]["neighbors"].items())],
    lambda b: b["subspace"]["neighbors"]["0-1"][4].__setitem__("xy", np.full(48, np.nan)),
    lambda b: b["subspace"]["neighbors"].pop("1-2"),
], ids=["nine_values", "one_value_nan", "pair_missing"])
def test_f13_block_above_its_neighbours_needs_the_planned_ten_values(mutate):
    # "mit ... 10 Nachbar-Werten von F je Seed-Paar": "über allen Werten der Nachbarn" is unknown
    # with nine, and a "Ja" cannot rest on it
    res = analyse(make_bundle(mutate=mutate))
    assert res["subspace"]["block_above_neighbors"] is False, brief(res)
    assert res["conditions"]["same_subspace"] in (UNCLEAR, NA) and res["verdict"] == UNDECIDED, brief(res)


def test_f13_planned_number_of_neighbour_values_comes_from_the_design():
    def mutate(b):
        for p, v in list(b["subspace"]["neighbors"].items()):
            b["subspace"]["neighbors"][p] = v[:9]
        b["design"]["n_nb_f"] = 9
    assert analyse(make_bundle(mutate=mutate))["verdict"] == JA


# =========================================================================== F14 NaN and inf per document
@pytest.mark.parametrize("arm, reading, value", [
    ("A2", "primary", np.nan), ("A2", "primary", np.inf), ("A1", "primary", -np.inf), ("A2", "shifted", np.nan),
])
def test_f14_unknown_document_value_of_a1_or_a2_is_not_computable_and_does_not_abort(arm, reading, value):
    res = analyse(make_bundle(mutate=set_values("arms", arm, "kl", reading, "KN", index=(0, 7), value=value)))
    assert res["chain"]["completeness"] == FAIL, brief(res)
    assert res["verdict"] == UNDECIDED, brief(res)
    if reading == "primary":
        assert "main:L_KN" not in res["tests"]["main"] and res["main"]["gap"]["M_star"] == ["KA"]


def test_f14_unknown_document_value_of_a_path_arm_makes_only_its_tests_not_computable():
    res = analyse(make_bundle(mutate=set_values("arms", "A4r8", "kl", "primary", "KN", index=(1, 3), value=np.nan)))
    assert res["main"]["ranks_usable"][8] == {"path": False, "control": True}
    row = res["tests"]["main"]["main:R_KN_r8"]
    assert np.isnan(row["p"]) and row["reject"] is False
    # in the main analysis ranks 0 to 4 decide and r* = 0 is settled; but A4r8 lacks a known value, so it is not
    # known not to count, and the variant "Fenster" did not run (wave 3e A.1)
    _assert_main_ja_but_the_windows_did_not_run(res, 8)


def test_f14_unknown_document_value_of_a2dense_means_the_start_variant_did_not_run():
    res = analyse(make_bundle(mutate=set_values("arms", "A2dense", "kl", "primary", "KA", index=(2, 0), value=np.nan)))
    assert res["variants"]["start"]["ran"] is False and res["verdict"] == UNDECIDED, brief(res)


def test_f14_stages_of_a_seed_without_dense_block_may_be_unknown():
    # "Ausgenommen sind die Stufen der Zerlegung in einem Seed ohne dichten Block"
    def mutate(b):
        blk = b["blocks"]["A2"]["thr50"]
        blk["n_dense"] = np.array([[3, 2], [3, 2], [0, 0]])
        num = np.array(blk["dc_num"], dtype=np.float64)
        num[2] = np.nan
        blk["dc_num"] = num
        for m in T.MEASURES:
            x = np.array(blk["kl_stage"][m], dtype=np.float64)
            x[2, 1:] = np.nan
            blk["kl_stage"][m] = x
    res = analyse(make_bundle(mutate=mutate))
    assert res["variants"]["dense_by_threshold"]["ran"] is True and res["verdict"] == JA, brief(res)
    assert not any("thr50" in p for p in res["input_problems"]), res["input_problems"]


def test_f14_caveat_whose_numbers_are_unknown_is_reported_as_not_checked():
    # section 7: "Das Dauerfeuer besteht überwiegend aus Neuronen, die auf 20 bis 50 % der Tokens
    # feuern" compares the dense credit of the primary threshold and of 50 %; with one document
    # of it unknown the trigger cannot be checked (and an unknown value never triggers it)
    res = analyse(make_bundle(mutate=set_values("blocks", "A2", "thr50", "dc_num", index=(0, 0, 3), value=np.nan)))
    assert C_MOSTLY_20_50 not in res["notes"]
    assert any("Credit der dichten Neuronen" in c for c in res["caveats_not_checked"]), res["caveats_not_checked"]
    # "Der Pfad holt die Lücke auf anderem Weg zurück als der Block" needs F of block and path of
    # each seed with a block at r* (= 0 here)
    res = analyse(make_bundle(mutate=lambda b: b["subspace"]["block_vs_path"][0].pop(1)))
    assert any("F zwischen Block und Pfad" in c for c in res["caveats_not_checked"]), res["caveats_not_checked"]


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_f14_stats_refuses_unknown_document_values(value):
    x = np.ones(10)
    x[3] = value
    W = stats.bootstrap_weights(10, 50, seed=0)
    with pytest.raises(ValueError, match="NaN"):
        stats.estimate_ratio(x, None, W)
    with pytest.raises(ValueError, match="NaN"):
        stats.estimate_ratio(np.ones(10), x, W)
    with pytest.raises(ValueError, match="NaN"):
        stats.boot_mean(x, W)


# =========================================================================== F15 an arm missing, its blocks present
@pytest.mark.parametrize("arm", ["A1", "A2"])
def test_f15_missing_cap_or_budget_arm_fails_completeness_without_an_exception(arm):
    res = analyse(make_bundle(mutate=lambda b: b["arms"].pop(arm)))
    assert res["chain"]["completeness"] == FAIL, brief(res)
    assert res["verdict"] == UNDECIDED, brief(res)
    assert res["conditions"]["dauerfeuer"] != FAIL and res["conditions"]["gap"] != FAIL, brief(res)


@pytest.mark.parametrize("entry", [None, [1, 2], {"kl": {}, "objective": [0.68] * 3}],
                         ids=["none", "list", "no_seed_list"])
def test_f15_arm_entry_without_results_means_the_arm_did_not_run(entry):
    # "Ein Arm ist gelaufen, wenn für jeden Seed alle Ergebnisdateien vorliegen."  Without A3
    # rank 0 did not run, and it can never be cut: r* is unknown (section 5, Kapazität)
    res = analyse(make_bundle(mutate=setitem("arms", "A3", entry)))
    assert "arms[A3]: no results with a list of seeds; the arm did not run" in res["input_problems"]
    _assert_r_star_unknown(res, [1, 2, 4, 8])


def test_f15_path_arm_without_its_primary_kl_did_not_run():
    # A4r2 without its primary KL: rank 2 did not run; r* = 0 is settled (no smaller rank).  A4r2 does not
    # count for its rank in the main analysis, but it has no results (its result files are missing), so it is not
    # known not to count: the variant "Fenster" did not run (wave 3e A.1; under wave 3b R.6 it ran without it)
    def mutate(b):
        b["arms"]["A4r2"]["kl"] = {"shifted": b["arms"]["A4r2"]["kl"]["shifted"]}
    res = analyse(make_bundle(mutate=mutate))
    assert res["main"]["ranks_usable"][2] == {"path": False, "control": True}
    _assert_main_ja_but_the_windows_did_not_run(res, 2)


# =========================================================================== "Fenster" reads the plan (section 6)
# Two clear "Ja" in the main analysis that the shifted windows contradict: in the first every path arm
# recovers 10 % of the gap there (E3 refuted, which needs A3, A4r1 and A4r8 run and trained out); in the
# second every control is as good as its path arm there (Kapazität refuted, which needs K0, K1 and K8 as
# well).  If the windows did not read the arm a refutation needs, the contradiction would be lost and the
# verdict would be "Ja".
SHIFTED_RECOVERY_10 = {(a, "shifted"): 0.96 for a in PATH.values()}
SHIFTED_CONTROLS_AS_GOOD = {(a, "shifted"): 0.68 for a in T.CTRL.values()}
WINDOWS_WORLDS = {"shifted_recovery_10": (SHIFTED_RECOVERY_10, "recovery"),
                  "shifted_controls_as_good": (SHIFTED_CONTROLS_AS_GOOD, "beats_capacity")}
ROLE_OF = {"A3": ("path", 0), "A4r1": ("path", 1), "A4r8": ("path", 8), "K0": ("capacity", 0), "K1": ("capacity", 1),
           "K8": ("capacity", 8)}


@functools.lru_cache(maxsize=None)
def _windows_world(world: str) -> dict:
    """The analysis of a world without a defect (computed once; do not mutate)."""
    return analyse(make_bundle(levels=WINDOWS_WORLDS[world][0]))


def _objective_nan_in_seed_2(arm):
    return set_values("arms", arm, "objective", index=2, value=np.nan)


def _cap_seeds(field, value_in_seeds_0_1):
    """Mutation of an arm: its number ``field`` of "Deckel hält" at ``value_in_seeds_0_1`` on both sides in the seeds
    0 and 1 and unknown (NaN) in seed 2, as the collector writes it for a seed whose strong links are unusable, whose
    meta.json lacks the held-out share above the cap, or whose side has no positive credit mass (review of wave 3e,
    A-1)."""
    def mutation(arm):
        def mutate(b):
            x = np.array(b["chain"]["cap"][arm][field], dtype=np.float64)
            x[:2], x[2] = value_in_seeds_0_1, np.nan
            b["chain"]["cap"][arm][field] = x
        return mutate
    return mutation


UNKNOWN_FOR_THE_WINDOWS = {
    "no_results": lambda arm: (lambda b: b["arms"].pop(arm)),
    "objective_unknown": _objective_nan_in_seed_2,
    "cap_check_unknown": lambda arm: (lambda b: b["chain"]["cap"].pop(arm)),
    # every known number within its limit (dense credit 0.1 %, limit 1 %), seed 2 unknown: whether the cap holds is
    # unknown (review of wave 3e, A-1)
    "cap_check_unknown_in_a_seed": _cap_seeds("dense_credit", 0.001),
    "no_primary_KN": lambda arm: (lambda b: b["arms"][arm]["kl"]["primary"].pop("KN")),
    "not_in_the_design": lambda arm: (lambda b: b["design"][ROLE_OF[arm][0]].pop(ROLE_OF[arm][1])),
    "not_in_the_plan": lambda arm: planned(cut=(arm,)),
}


# the routes by which the plan of the windows is not known, and those by which the arm counts as not run for its
# rank in the main analysis without being known not to count (no results, an unknown cap check, an unknown
# objective); by either the variant did not run (wave 3e A.1; under wave 3b R.6 it ran by the second)
PLAN_UNKNOWN_ROUTES = ("not_in_the_design", "not_in_the_plan")
NOT_RUN_ROUTES = tuple(r for r in UNKNOWN_FOR_THE_WINDOWS if r not in PLAN_UNKNOWN_ROUTES)
NEVER_CUT_ARMS_AND_WORLDS = [("A4r8", "shifted_recovery_10"), ("A3", "shifted_recovery_10"),
                             ("K8", "shifted_controls_as_good"), ("A4r1", "shifted_recovery_10"),
                             ("K1", "shifted_controls_as_good"), ("K0", "shifted_controls_as_good")]


def _assert_the_windows_world_without_a_defect(world: str):
    levels, condition = WINDOWS_WORLDS[world]
    base = _windows_world(world)           # without the defect: the windows contradict the main analysis
    assert base["conditions"] == {c: PASS for c in T.CONDITIONS} and all(v["ran"] for v in base["variants"].values())
    assert base["variants"]["windows"]["readings"]["windows_shifted"][condition] == FAIL, brief(base)
    assert set(base["contradictions"]) == {condition} and base["verdict"] == UNDECIDED, brief(base)


@pytest.mark.parametrize("route", PLAN_UNKNOWN_ROUTES)
@pytest.mark.parametrize("arm, world", NEVER_CUT_ARMS_AND_WORLDS)
def test_windows_did_not_run_when_a_never_cut_arm_is_not_in_the_plan(arm, world, route):
    # every arm of the plan that is never cut must be named by the design and planned; otherwise the variant did
    # not run (WINDOWS_TEXT: "nur gelaufen, wenn die nie gekürzten unter ihnen (Abschnitt 12) im Plan stehen")
    _assert_the_windows_world_without_a_defect(world)
    levels, condition = WINDOWS_WORLDS[world]
    res = analyse(make_bundle(levels=levels, mutate=UNKNOWN_FOR_THE_WINDOWS[route](arm)))
    assert res["variants"]["windows"]["ran"] is False, WINDOWS_TEXT
    assert [v for v in T.VARIANTS if not res["variants"][v]["ran"]] == ["windows"], brief(res)
    # an arm that section 12 never cuts is not in the plan: a cut it does not allow (section 12)
    cut = ([f"{arm} ({ROLE_OF[arm][0]}[{ROLE_OF[arm][1]}]) is not in the plan; section 12 never cuts it"]
           if route == "not_in_the_plan" else [])
    assert (res["plan"]["not_allowed"] or []) == cut, CUTS_TEXT
    assert res["verdict"] == UNDECIDED and res["reasons"] == [endpoints.CUT_NOT_ALLOWED + c for c in cut] + [
        WINDOWS_NOT_RUN], brief(res)
    if ROLE_OF[arm][1] == 0:     # rank 0 is the smallest rank: without A3 or K0 r* is unknown as well
        assert res["main"]["r_star"] is None and res["main"]["r_star_unknown"] is True, brief(res)
    else:
        assert res["conditions"] == {c: PASS for c in T.CONDITIONS} and res["main"]["r_star"] == 0, brief(res)


@pytest.mark.parametrize("route", NOT_RUN_ROUTES)
@pytest.mark.parametrize("arm, world", NEVER_CUT_ARMS_AND_WORLDS)
def test_windows_did_not_run_when_a_never_cut_arm_is_unknown(arm, world, route):
    # An arm without results, without a known cap check, without a known objective or without its primary KN does
    # not count for its rank in the main analysis (unchanged).  It is not known not to count, so the variant
    # "Fenster" did not run (wave 3e A.1, WINDOWS_TEXT: "Ist ein Arm nicht gelaufen oder ist unbekannt, ob er den
    # Deckel hält oder ob er austrainiert ist, ... ist sie dann nicht gelaufen"): otherwise the refutation that the
    # arm could carry in the windows would be lost, and a "nicht entscheidbar" (the world without the defect) would
    # turn into "Ja".  Under wave 3b R.6 the variant ran without the arm and the verdict was "Ja" at the ranks 1 and
    # 8 (review of wave 3b, rule R, spec concern 1).  E3 can be
    # refuted only if A3, A4r1 and A4r8 ran and are trained out, Kapazität only if K0, K1 and K8 did as well
    # (section 4).  With rank 1 or 8 missing the main analysis is the clear "Ja" with r* = 0; without rank 0 r* is
    # unknown and the part "Pfad" of Unterraum is unclear.  The verdict is "nicht entscheidbar" for the variant that
    # did not run (section 7, step 2).
    _assert_the_windows_world_without_a_defect(world)
    levels, condition = WINDOWS_WORLDS[world]
    role, rank = ROLE_OF[arm]
    res = analyse(make_bundle(levels=levels, mutate=UNKNOWN_FOR_THE_WINDOWS[route](arm)))
    key = "path" if role == "path" else "control"
    assert res["main"]["ranks_usable"][rank][key] is False, brief(res)
    assert [v for v in T.VARIANTS if not res["variants"][v]["ran"]] == ["windows"], WINDOWS_TEXT
    assert res["variants"]["windows"]["readings"] == {}, res["variants"]["windows"]
    assert res["plan"]["not_allowed"] is None, brief(res)
    assert res["verdict"] == UNDECIDED and res["reasons"] == [WINDOWS_NOT_RUN], brief(res)
    if rank == 0:
        assert res["main"]["r_star"] is None and res["main"]["r_star_unknown"] is True, brief(res)
        assert res["conditions"]["same_subspace"] == UNCLEAR, brief(res)
    else:
        assert res["conditions"] == {c: PASS for c in T.CONDITIONS} and res["main"]["r_star"] == 0, brief(res)


def test_windows_did_not_run_when_the_objective_of_a1_is_unknown():
    # whether a path arm, a control or A2 is trained out compares its objective with A1's; with A1's objective
    # unknown in seed 2 it is unknown for each of them ("Ist ein Trainingsziel unbekannt, ist auch unbekannt, ob
    # der Arm austrainiert ist").  Every path arm and control counts as not run for its rank in the main analysis,
    # and since it is unknown whether A2 is trained out, E3 and Kapazität cannot be met (wave 3b R.1).  No arm is
    # known not to count, so the variant "Fenster" did not run (wave 3e A.1; under wave 3b R.6 it ran; before wave
    # 3b it did not run, as now).
    res = analyse(make_bundle(levels=SHIFTED_RECOVERY_10, mutate=_objective_nan_in_seed_2("A1")))
    assert res["main"]["budget_arm_trained_out"] is None, brief(res)
    assert all(u == {"path": False, "control": False} for u in res["main"]["ranks_usable"].values()), brief(res)
    assert res["conditions"]["recovery"] == UNCLEAR and res["conditions"]["beats_capacity"] == UNCLEAR, brief(res)
    assert [v for v in T.VARIANTS if not res["variants"][v]["ran"]] == ["windows"], WINDOWS_TEXT
    assert res["verdict"] == UNDECIDED and res["reasons"] == [WINDOWS_NOT_RUN], brief(res)


# An arm that is known not to count for its rank (its cap check known to fail, or known not to be trained out)
# counts as not run in the main analysis and in the windows alike, and the variant still ran (wave 3e A.1,
# WINDOWS_TEXT: "außer es steht schon fest, dass der Arm den Deckel verfehlt oder nicht austrainiert ist"), also
# when something else of the arm is unknown: the known failure settles that it does not count.
CAP_FAILS = np.full((3, 2), 0.5)                 # 50 % of the credit on dense neurons on both sides (limit 1 %)


def _cap_fails(arm):
    return setitem("chain", "cap", arm, "dense_credit", CAP_FAILS)


KNOWN_NOT_TO_COUNT = {
    # route: (objective of the arm relative to A1's or None, mutation)
    "cap_fails": (None, _cap_fails),
    "not_trained_out": (1.2, lambda arm: None),
    "cap_fails_objective_unknown": (None, lambda arm: _all(_cap_fails(arm), _objective_nan_in_seed_2(arm))),
    "cap_fails_no_results": (None, lambda arm: _all(_cap_fails(arm), lambda b: b["arms"].pop(arm))),
    "not_trained_out_cap_check_unknown": (1.2, lambda arm: (lambda b: b["chain"]["cap"].pop(arm))),
    # the cap missed in the seeds whose numbers are known, a seed unknown: "Deckel hält" needs every seed and side,
    # so the miss is known (review of wave 3e, A-1; before the fix the variant did not run)
    "cap_fails_in_two_seeds_unknown_in_the_third": (None, _cap_seeds("dense_credit", 0.5)),
    "cap_fails_share_over_unknown_in_a_seed": (None, lambda arm: _all(_cap_fails(arm),
                                                                      _cap_seeds("frac_over", 0.002)(arm))),
}


@pytest.mark.parametrize("route", list(KNOWN_NOT_TO_COUNT))
@pytest.mark.parametrize("arm, world", NEVER_CUT_ARMS_AND_WORLDS)
def test_windows_ran_when_a_never_cut_arm_is_known_not_to_count(arm, world, route):
    # The worlds of test_windows_did_not_run_when_a_never_cut_arm_is_unknown, with the arm known not to count: its
    # cap check fails (dense credit 50 % on both sides in every seed; the chain checks the cap of A1 alone), or its
    # objective is 20 % above A1's in every seed (seed criterion met), alone or next to an unknown objective, missing
    # results or an unknown cap check.  An arm that misses its cap or is not trained out refutes nothing (section
    # 4), so the windows cannot refute E3 or Kapazität there: no contradiction.  At the ranks 1 and 8 the verdict
    # is the "Ja" of the main analysis; without rank 0 r* is unknown, the part "Pfad" of Unterraum is unclear and
    # the verdict "nicht entscheidbar", but not for the variant.
    _assert_the_windows_world_without_a_defect(world)
    levels, condition = WINDOWS_WORLDS[world]
    role, rank = ROLE_OF[arm]
    objective, mutation = KNOWN_NOT_TO_COUNT[route]
    res = analyse(make_bundle(levels=levels, objectives=None if objective is None else {arm: objective},
                              mutate=mutation(arm)))
    assert res["chain"]["cap_holds"] == PASS, brief(res)
    key = "path" if role == "path" else "control"
    assert res["main"]["ranks_usable"][rank][key] is False, brief(res)
    assert all(v["ran"] for v in res["variants"].values()), WINDOWS_TEXT
    assert res["variants"]["windows"]["details"]["windows_shifted"]["ranks_usable"][rank][key] is False, brief(res)
    assert res["variants"]["windows"]["readings"]["windows_shifted"][condition] in (UNCLEAR, NA), brief(res)
    assert res["contradictions"] == {} and WINDOWS_NOT_RUN not in res["reasons"], brief(res)
    if rank == 0:
        assert res["main"]["r_star"] is None and res["main"]["r_star_unknown"] is True, brief(res)
        assert res["conditions"]["same_subspace"] == UNCLEAR and res["verdict"] == UNDECIDED, brief(res)
    else:
        assert res["conditions"] == {c: PASS for c in T.CONDITIONS} and res["main"]["r_star"] == 0, brief(res)
        assert res["verdict"] == JA, brief(res)


# The arms of the ranks 2 and 4 are read as well unless section 12 cut both ranks: a rank that was not cut is a
# rank of the plan, also when the design does not name one of its arms or the plan lacks one (a cut that section
# 12 does not allow).  In the world RANK_2_CARRIES the main analysis without rank 2 refutes E3 or Kapazität over
# the other ranks; that unknown rank 2 must not carry a "Nein" (section 4: "Ein unbekannter Wert zählt nie für ein
# Bestehen oder ein Widerlegen").
RANK_OF = {"A4r2": ("path", 2), "K2": ("capacity", 2)}


def _drop_role(arm):
    role, rank = RANK_OF[arm]
    return lambda b: b["design"][role].pop(rank)


RANK_2_UNKNOWN = {
    "role_not_in_the_design": _drop_role,
    "role_not_in_the_design_with_a_plan": lambda arm: _all(planned(), _drop_role(arm)),
    "arm_not_in_the_plan": lambda arm: planned(cut=(arm,)),
}
RANK_2_NOT_ALLOWED = {
    ("A4r2", "role_not_in_the_design_with_a_plan"): _partial_cut(["path[2] (no arm)"], ["A4r4", "K2", "K4"]),
    ("K2", "role_not_in_the_design_with_a_plan"): _partial_cut(["capacity[2] (no arm)"], ["A4r2", "A4r4", "K4"]),
    ("A4r2", "arm_not_in_the_plan"): _partial_cut(["A4r2"], ["A4r4", "K2", "K4"]),
    ("K2", "arm_not_in_the_plan"): _partial_cut(["K2"], ["A4r2", "A4r4", "K4"]),
}


@functools.lru_cache(maxsize=None)
def _rank_2_world(with_plan: bool) -> dict:
    """The analysis of RANK_2_CARRIES without a defect (computed once; do not mutate)."""
    return analyse(make_bundle(levels=RANK_2_CARRIES, mutate=planned() if with_plan else None))


@pytest.mark.parametrize("route", list(RANK_2_UNKNOWN))
@pytest.mark.parametrize("arm", list(RANK_OF))
def test_windows_did_not_run_when_a_rank_that_was_not_cut_is_unknown(arm, route):
    base = _rank_2_world(route != "role_not_in_the_design")
    assert base["verdict"] == JA and base["main"]["r_star"] == 2 and base["plan"]["not_allowed"] in ([], None), \
        brief(base)
    res = analyse(make_bundle(levels=RANK_2_CARRIES, mutate=RANK_2_UNKNOWN[route](arm)))
    assert res["main"]["ranks_cut"] == [] and res["main"]["r_star"] is None, brief(res)
    assert FAIL in res["conditions"].values(), brief(res)        # the main analysis alone would say "Nein"
    assert [v for v in T.VARIANTS if not res["variants"][v]["ran"]] == ["windows"], WINDOWS_TEXT
    want = RANK_2_NOT_ALLOWED.get((arm, route))
    assert res["plan"]["not_allowed"] == (None if want is None else [want]), CUTS_TEXT
    # a cut that section 12 does not allow leaves the verdict open before the variant that did not run
    cut = [] if want is None else [endpoints.CUT_NOT_ALLOWED + want]
    assert res["verdict"] == UNDECIDED and res["reasons"] == cut + [WINDOWS_NOT_RUN], brief(res)


@pytest.mark.parametrize("arm, world", [("A4r8", "shifted_recovery_10"), ("K8", "shifted_controls_as_good")])
def test_windows_ran_when_an_arm_is_known_not_to_be_trained_out(arm, world):
    # objective 20 % above A1's in every seed (seed criterion met): the arm is known not to be trained
    # out.  "Ein Arm, der den Deckel verfehlt oder nicht austrainiert ist, zählt dort wie in der
    # Hauptanalyse für seinen Rang als nicht gelaufen; die Variante ist trotzdem gelaufen."  An arm that
    # is not trained out refutes nothing (section 4), so the windows cannot refute E3 or Kapazität, and
    # the verdict is the "Ja" of the main analysis
    res = analyse(make_bundle(levels=WINDOWS_WORLDS[world][0], objectives={arm: 1.2}))
    assert all(v["ran"] for v in res["variants"].values()), brief(res)
    assert res["contradictions"] == {} and res["verdict"] == JA, brief(res)


# A rank-2/4 arm that is planned -- section 12 did not cut the ranks 2 and 4 -- is read by the windows as the arms
# that are never cut (WINDOWS_TEXT; wave 3e A.1: "a never-cut arm, or a rank-2/4 arm that is planned"; review of
# wave 3e, A-2).  Here the bundle has no plan, and the ranks 2 and 4 count as cut only when none of their four arms
# has results (section 12, inferred), so an arm of theirs without results leaves them in the plan.
RANK_2_4_ARMS = {"A4r2": ("path", 2), "K4": ("capacity", 4)}


@pytest.mark.parametrize("route", NOT_RUN_ROUTES)
@pytest.mark.parametrize("arm", list(RANK_2_4_ARMS))
def test_windows_did_not_run_when_a_planned_arm_of_rank_2_or_4_is_unknown(arm, route):
    # The clear "Ja" (r* = 0) with A4r2 or K4 without results, with its objective, its cap check (or one seed of
    # it) unknown, or without its primary KN: the arm does not count for its rank in the main analysis, whose "Ja"
    # stands (the ranks 0 and 1 carry), but it is not known not to count, so the variant "Fenster" did not run and
    # the verdict is "nicht entscheidbar" (section 7, step 2).  Under wave 3b R.6 the variant ran without the arm and
    # the verdict was "Ja" (fails on the baseline of wave 3e for every route).
    role, rank = RANK_2_4_ARMS[arm]
    res = analyse(make_bundle(mutate=UNKNOWN_FOR_THE_WINDOWS[route](arm)))
    assert res["main"]["ranks_cut"] == [] and res["plan"]["not_allowed"] is None, brief(res)
    assert res["main"]["ranks_usable"][rank]["path" if role == "path" else "control"] is False, brief(res)
    assert res["conditions"] == {c: PASS for c in T.CONDITIONS} and res["main"]["r_star"] == 0, brief(res)
    assert [v for v in T.VARIANTS if not res["variants"][v]["ran"]] == ["windows"], WINDOWS_TEXT
    assert res["verdict"] == UNDECIDED and res["reasons"] == [WINDOWS_NOT_RUN], brief(res)


@pytest.mark.parametrize("route", list(KNOWN_NOT_TO_COUNT))
@pytest.mark.parametrize("arm", list(RANK_2_4_ARMS))
def test_windows_ran_when_a_planned_arm_of_rank_2_or_4_is_known_not_to_count(arm, route):
    # The same arms known not to count: the cap missed (in every seed, or in the seeds whose numbers are known), or
    # the objective 20 % above A1's, alone or next to something unknown.  The arm counts as not run for its rank in
    # the main analysis and in the windows alike, the variant ran, and the "Ja" stands (WINDOWS_TEXT: "außer es
    # steht schon fest, dass der Arm den Deckel verfehlt oder nicht austrainiert ist").
    role, rank = RANK_2_4_ARMS[arm]
    key = "path" if role == "path" else "control"
    objective, mutation = KNOWN_NOT_TO_COUNT[route]
    res = analyse(make_bundle(objectives=None if objective is None else {arm: objective}, mutate=mutation(arm)))
    assert res["chain"]["cap_holds"] == PASS and res["main"]["ranks_cut"] == [], brief(res)
    assert res["main"]["ranks_usable"][rank][key] is False, brief(res)
    assert all(v["ran"] for v in res["variants"].values()), WINDOWS_TEXT
    assert res["variants"]["windows"]["details"]["windows_shifted"]["ranks_usable"][rank][key] is False, brief(res)
    assert res["conditions"] == {c: PASS for c in T.CONDITIONS} and res["main"]["r_star"] == 0, brief(res)
    assert res["contradictions"] == {} and res["verdict"] == JA, brief(res)


def test_a_known_cap_miss_next_to_an_unknown_seed_is_read_by_the_windows_alone():
    # Review of wave 3e, A-1: "Deckel hält" needs every seed and side (section 6), so a number of a seed whose
    # numbers are known above its limit settles that the arm misses its cap whatever an unknown seed holds; only
    # the variant "Fenster" reads that (endpoints.known_not_to_count).  The cap check itself stays unknown, for the
    # chain (the cap arm A1) and for whether the arm counts for its rank (it does not, either way), and a number
    # that is not finite, or an entry of another shape, says nothing.
    limit = endpoints.CHAIN_LIMITS["cap_dense_credit"]
    rows = {
        "A1": [[0.5, 0.5], [0.001, 0.001], [np.nan, np.nan]],      # the cap arm: missed in seed 0, seed 2 unknown
        "A4r8": [[0.001, 0.001], [0.001, 0.5], [np.nan, 0.001]],   # missed in seed 1 (side k), seed 2 q unknown
        "K8": [[0.001, 0.001], [0.001, 0.001], [np.nan, 0.001]],   # every known number within the limit
        "A4r1": [[np.inf, np.inf], [0.001, 0.001], [np.nan, 0.001]],   # +inf is no known number
        "K1": [[0.5, 0.5], [0.5, 0.5]],                             # two seeds of three: another shape, not read
    }

    def mutate(b):
        for arm, x in rows.items():
            b["chain"]["cap"][arm]["dense_credit"] = np.array(x)
        b["chain"]["cap"]["A4r4"]["frac_over"] = np.array([[0.002, 0.002], [0.002, 0.002], [np.nan, 0.5]])
    p = endpoints.prepare(make_bundle(mutate=mutate))
    assert limit == 0.01 and endpoints.CHAIN_LIMITS["cap_frac_over"] == 0.01
    assert sorted(p["chain"][endpoints.CAP_FAILS_KNOWN]) == ["A1", "A4r4", "A4r8"]
    known = {a: endpoints.cap_known_to_fail(p, a) for a in (*rows, "A4r4", "A3", "K0")}
    assert known == {"A1": True, "A4r8": True, "K8": False, "A4r1": False, "K1": False, "A4r4": True, "A3": False,
                     "K0": False}, known
    assert all(endpoints.cap_ok(p, a) is None for a in (*rows, "A4r4")), "the cap check itself stays unknown"
    assert endpoints.cap_ok(p, "A3") is True and endpoints.known_not_to_count(p, "A3", "A1") is False
    assert [endpoints.known_not_to_count(p, a, "A1") for a in ("A4r8", "A4r4", "K8", "A4r1", "K1")] == [
        True, True, False, False, False]
    assert not any(endpoints.usable(p, a, "A1") for a in (*rows, "A4r4"))
    assert endpoints.chain_states(p)[0]["cap_holds"] == NA          # the chain reads the cap arm as before


@pytest.mark.parametrize("arm", list(RANK_OF))
def test_windows_need_the_shifted_kl_of_the_arms_that_count_and_of_no_other(arm):
    # WINDOWS_TEXT: "nur gelaufen, wenn ... jeder Arm, der in der Hauptanalyse für seinen Rang zählt, auch die
    # verschobenen Fenster hat"; one "der den Deckel verfehlt ... zählt hier wie dort für ihren Rang als nicht
    # gelaufen; die Variante ist trotzdem gelaufen" (review of wave 3b, R-T1).  The clear "Ja" (r* = 0) with the
    # shifted KL of A4r2 or K2 missing: the arm counts for rank 2, so the variant did not run.  The same arm also
    # missing its cap (dense credit 50 % on both sides in every seed, the limit is 1 %): it counts for its rank in
    # neither analysis, its missing shifted KL is not needed, the variant ran, and the "Ja" stands.
    role, rank = RANK_OF[arm]
    key = "path" if role == "path" else "control"

    def without_shifted(b):
        b["arms"][arm]["kl"].pop("shifted")

    res = analyse(make_bundle(mutate=without_shifted))
    assert res["main"]["ranks_usable"][rank][key] is True, brief(res)
    assert [v for v in T.VARIANTS if not res["variants"][v]["ran"]] == ["windows"], WINDOWS_TEXT
    assert res["verdict"] == UNDECIDED and res["reasons"] == [WINDOWS_NOT_RUN], brief(res)
    res = analyse(make_bundle(mutate=_all(setitem("chain", "cap", arm, "dense_credit", np.full((3, 2), 0.5)),
                                          without_shifted)))
    assert res["chain"]["cap_holds"] == PASS, brief(res)          # the chain checks the cap of A1 alone
    assert res["main"]["ranks_usable"][rank][key] is False, brief(res)
    assert res["variants"]["windows"]["details"]["windows_shifted"]["ranks_usable"][rank][key] is False, brief(res)
    assert all(v["ran"] for v in res["variants"].values()), WINDOWS_TEXT
    assert res["conditions"] == {c: PASS for c in T.CONDITIONS} and res["main"]["r_star"] == 0, brief(res)
    assert res["contradictions"] == {} and res["verdict"] == JA, brief(res)


# =========================================================================== the order of an arm's seeds
# Two arms are compared seed by seed (the seed criterion pairs the seeds; "arms of one seed share data order and
# starting basis").  The results of an arm may list its seeds in another order than the bundle; prepare puts every
# per-seed value of the arm into the order of the bundle's seeds, so the order of the listing changes nothing.
_PERMUTATIONS = ([1, 2, 0], [2, 0, 1], [2, 1, 0], [1, 0, 2], [0, 2, 1])
SEED_ORDER = {a: _PERMUTATIONS[i % len(_PERMUTATIONS)] for i, a in enumerate(ALL_ARMS)}   # every arm, all orders
# the per-seed neighbour arrays of the budget arm (module docstring of dauerfeuer/endpoints.py), named here and not
# read from the rule code: an array that the rule code leaves out of its reordering then shows
NEIGHBOR_KEYS = ("ka_damage", "ka_damage_head", "covered", "ka_dense_head", "uncovered_share", "uncovered_damage_share",
                 "links_differ")


def _list_seeds_as(arm: str, order: list[int]):
    """Mutation: the results of ``arm`` listed in the order ``order`` of positions in the bundle's seeds, every
    per-seed value of the arm permuted alike: KL, objective, blocks, every neighbour array of the budget arm A2
    that the bundle holds (``NEIGHBOR_KEYS``; the factory derives the per-head arrays it lacks from the permuted
    layer form and blocks afterwards) and the numbers of the chain (``scale`` with the cap arm A1)."""
    idx = np.asarray(order)

    def mutate(b):
        e = b["arms"][arm]
        e["seeds"] = [e["seeds"][i] for i in idx]
        e["kl"] = {rd: {m: np.asarray(x)[idx] for m, x in per_m.items()} for rd, per_m in e["kl"].items()}
        e["objective"] = np.asarray(e["objective"])[idx]
        for blk in b["blocks"].get(arm, {}).values():
            blk["n_dense"], blk["dc_num"] = np.asarray(blk["n_dense"])[idx], np.asarray(blk["dc_num"])[idx]
            if np.ndim(blk["dc_den"]) == 2:
                blk["dc_den"] = np.asarray(blk["dc_den"])[idx]
            blk["kl_stage"] = {m: np.asarray(x)[idx] for m, x in blk["kl_stage"].items()}
        if arm == "A2":
            for key in NEIGHBOR_KEYS:
                if b["neighbors"].get(key) is not None:
                    b["neighbors"][key] = np.asarray(b["neighbors"][key])[idx]
        ch = b["chain"]
        for section in ("noise_arm", "cap", "budget"):
            if arm in ch[section]:
                ch[section][arm] = {k: np.asarray(x)[idx] for k, x in ch[section][arm].items()}
        if arm in ch["credit_arith"]:
            ch["credit_arith"][arm] = np.asarray(ch["credit_arith"][arm])[idx]
        if arm == "A1":
            ch["scale"] = {k: np.asarray(x)[idx] if np.ndim(x) == 1 else x for k, x in ch["scale"].items()}
    return mutate


def _per_seed_numbers(b):
    """Mutation: numbers that the factory writes alike for every seed made different per seed (1, 1.01, 1.02
    times the value): the numbers of the chain, ``scale``, and the credit denominator of A2's primary block as
    [S, D].  A value that was not put into the order of the seeds then shows."""
    f = np.array([1.0, 1.01, 1.02])
    ch = b["chain"]
    ch["noise_arm"] = {a: {m: x * f for m, x in v.items()} for a, v in ch["noise_arm"].items()}
    ch["credit_arith"] = {a: x * f for a, x in ch["credit_arith"].items()}
    for section in ("cap", "budget"):
        ch[section] = {a: {k: x * f[:, None] for k, x in v.items()} for a, v in ch[section].items()}
    ch["scale"] = {k: v * f for k, v in ch["scale"].items()}
    blk = b["blocks"]["A2"]["primary"]
    blk["dc_den"] = np.outer(f, blk["dc_den"])


def _per_seed_neighbours(differ: list[bool]):
    """Mutation: the neighbour arrays of A2 that the factory derives alike for every seed made different per seed,
    and ``links_differ`` = ``differ``: per query head the layer damage of a draw times ``1 + 0.1 s + 0.05 h`` (seed
    position s, head h); head ``s % 2`` of seed s not covered in every fourth draw (from draw 1); the dense blocks'
    damage per head the layer damage of A2's primary block at each stage none .. r8 (mean over the documents) times
    the same factor; 0.1, 0.2, 0.3 of the dense credit and 0.05, 0.15, 0.25 of the damage S_KA(nichts) without
    comparison set.  A value that is not put into the order of the bundle's seeds then shows."""
    def mutate(b):
        nb = b["neighbors"]
        dmg = np.asarray(nb["ka_damage"], dtype=np.float64)                                  # [S, n, 6]
        S, n = dmg.shape[:2]
        factor = 1.0 + 0.1 * np.arange(S)[:, None] + 0.05 * np.arange(T.N_HEADS)[None, :]   # [S, Hq]
        nb["ka_damage_head"] = dmg[..., None] * factor[:, None, None, :]
        covered = np.ones((S, n, T.N_HEADS), dtype=bool)
        for s in range(S):
            covered[s, 1::4, s % T.N_HEADS] = False
        nb["covered"] = covered
        ka = np.asarray(b["blocks"]["A2"]["primary"]["kl_stage"]["KA"], dtype=np.float64)   # [S, stages, D]
        layer = (ka[:, 1:len(STAGES)] - ka[:, :1]).mean(axis=2)                             # [S, 6]
        nb["ka_dense_head"] = layer[:, :, None] * factor[:, None, :]
        nb["uncovered_share"] = np.array([0.1, 0.2, 0.3])[:S]
        nb["uncovered_damage_share"] = np.array([0.05, 0.15, 0.25])[:S]
        nb["links_differ"] = np.asarray(differ, dtype=bool)
    return mutate


def _assert_same(got, want, where: str = "result"):
    """``got`` equals ``want`` exactly: the same keys, lists, numbers and arrays (NaN equal to NaN)."""
    if isinstance(want, dict):
        assert isinstance(got, dict) and set(got) == set(want), (where, sorted(map(str, got)), sorted(map(str, want)))
        for k in want:
            _assert_same(got[k], want[k], f"{where}[{k!r}]")
    elif isinstance(want, (list, tuple)):
        assert isinstance(got, (list, tuple)) and len(got) == len(want), (where, got, want)
        for i, (g, w) in enumerate(zip(got, want)):
            _assert_same(g, w, f"{where}[{i}]")
    elif isinstance(want, (np.ndarray, float, np.floating)):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want), err_msg=where)
    else:
        assert got == want, (where, got, want)


def test_prepare_puts_the_per_seed_values_of_every_arm_into_the_order_of_the_bundles_seeds():
    canonical = endpoints.prepare(make_bundle(mutate=_per_seed_numbers))
    listed = endpoints.prepare(make_bundle(mutate=_all(_per_seed_numbers,
                                                       *(_list_seeds_as(a, o) for a, o in SEED_ORDER.items()))))
    assert all(listed["arms"][a]["seeds"] == [0, 1, 2] for a in ALL_ARMS), {a: v["seeds"] for a, v in listed["arms"].items()}
    for section in ("arms", "blocks", "neighbors", "chain"):
        _assert_same(listed[section], canonical[section], section)
    assert listed[endpoints.PREPARED] == canonical[endpoints.PREPARED] == {"problems": [], "n_docs": 200}


@pytest.mark.parametrize("differ", [[False, False, False], [False, True, False]],
                         ids=["links_as_baselines", "links_of_seed_1_differ"])
def test_the_neighbour_arrays_and_links_differ_follow_the_seeds_of_the_budget_arm(differ):
    # Review of wave 2c (RA-T1): every neighbour array of A2, links_differ among them, holds one row per seed of A2.
    # Every arm lists its seeds in another order (A2: 2, 0, 1), every per-seed value permuted alike; the neighbour
    # arrays differ by seed, and in the second case seed 1 is evaluated on other strong links than baselines.json.
    # prepare puts them into the order of the bundle's seeds, so the prepared bundle and the analysis are those of
    # the bundle in that order, to the last number: the seed whose neighbour control is not used is found by its
    # name (its pairs 0-1 and 1-2 lose their neighbour values of F, 0-2 keeps them), and the per-seed lists of the
    # specificity are in the order of the result's seeds.
    plant = _all(_per_seed_numbers, _per_seed_neighbours(differ))
    canonical_raw = make_bundle(mutate=plant)
    listed_raw = make_bundle(mutate=_all(plant, *(_list_seeds_as(a, o) for a, o in SEED_ORDER.items())))
    assert listed_raw["arms"]["A2"]["seeds"] == [2, 0, 1]
    assert listed_raw["neighbors"]["links_differ"].tolist() == [differ[2], differ[0], differ[1]]
    canonical, listed = endpoints.prepare(canonical_raw), endpoints.prepare(listed_raw)
    for section in ("arms", "blocks", "neighbors", "subspace", "chain"):
        _assert_same(listed[section], canonical[section], section)
    assert listed[endpoints.PREPARED] == canonical[endpoints.PREPARED]
    nb = canonical["neighbors"]
    assert nb["links_differ"].tolist() == differ
    if differ[1]:
        assert np.isnan(nb["uncovered_damage_share"][1]) and nb["uncovered_damage_share"][[0, 2]].tolist() == [0.05, 0.25]
    else:
        assert nb["uncovered_damage_share"].tolist() == [0.05, 0.15, 0.25]
    without_values = sorted(p for p, v in canonical["subspace"]["neighbors"].items() if all(e is None for e in v))
    assert without_values == (["0-1", "1-2"] if differ[1] else [])
    res, res_listed = analyse(canonical_raw), analyse(listed_raw)
    _assert_same(res_listed, res)
    spec = res["main"]["few_components"]["neighbors"]
    assert spec["seeds"] == [0, 1, 2] and spec["links_differ"] == differ
    assert [p["seed"] for p in spec["per_seed"]] == [0, 1, 2]
    if differ[1]:
        assert spec["testable"] is False and spec["reason"] == (
            "the neighbour control of a seed with a dense block is not used: the strong links of its evaluation are "
            "not those of baselines.json")
        assert spec["per_seed"][1]["counting"] == 0 and spec["per_seed"][0]["counting"] > 0
    else:
        assert spec["testable"] is True and spec["specific"] is True
        assert spec["uncovered_share"] == [0.1, 0.2, 0.3] and spec["uncovered_damage_share"] == [0.05, 0.15, 0.25]


def test_the_neighbour_result_names_the_seeds_of_the_budget_arm_where_it_ran_on_fewer_seeds():
    # Review of wave 2c (RA-R1): the per-seed lists of the specificity are per seed of the budget arm, which may have
    # run on fewer seeds than the bundle.  A2 ran on the seeds 0 and 2 of 0, 1, 2 (its neighbour arrays have two
    # rows), and seed 2 is evaluated on other strong links than baselines.json: the result names the seeds 0 and 2,
    # not the bundle's, seed 2 (position 1) counts no draw, and the problem names seed 2.
    def two_seeds(b):
        nb = b["neighbors"]
        nb["ka_damage"] = nb["ka_damage"][[0, 2]]
        nb["uncovered_share"] = np.array([0.1, 0.3])
        nb["links_differ"] = np.array([False, True])

    res = analyse(make_bundle(arm_seeds={"A2": [0, 2]}, mutate=two_seeds))
    nb = res["main"]["few_components"]["neighbors"]
    assert nb["seeds"] == [0, 2] and nb["links_differ"] == [False, True]
    assert [(p["seed"], p["seed_index"], p["counting"]) for p in nb["per_seed"]] == [(0, 0, T.N_DRAWS), (2, 1, 0)]
    assert nb["testable"] is False and nb["reason"] == (
        "the neighbour control of a seed with a dense block is not used: the strong links of its evaluation are not "
        "those of baselines.json")
    assert ("neighbors: the strong links of the evaluation of the seeds [2] are not those of baselines.json "
            "(links_differ); their neighbour control is not used: every neighbour quantity of these seeds and every "
            "neighbour value of F with them is unknown") in res["input_problems"]


def test_arms_that_list_their_seeds_in_another_order_are_paired_seed_by_seed():
    # the world of SHIFTED_RECOVERY_10: the shifted windows contradict the "Ja" of the main analysis, which needs
    # every path arm compared with A1 and A2 seed by seed.  Every arm lists its seeds in another order: the
    # analysis is the same, to the last number
    listed = analyse(make_bundle(levels=SHIFTED_RECOVERY_10,
                                 mutate=_all(*(_list_seeds_as(a, o) for a, o in SEED_ORDER.items()))))
    base = _windows_world("shifted_recovery_10")
    assert base["contradictions"] == {"recovery": ["windows: windows_shifted"]}, brief(base)
    _assert_same(listed, base)


# =========================================================================== one seed: "ein höheres Trainingsziel genügt"
# Section 4, "Gelaufen, austrainiert": "Ist das Trainingsziel eines solchen Arms höher als das seines Spezialfalls
# und das Seed-Kriterium dafür erfüllt (bei einem Seed genügt ein höheres Trainingsziel), ist er nicht
# austrainiert."  In a bundle of one seed the seed criterion cannot be evaluated; a higher objective alone counts.
@pytest.mark.parametrize("objectives, usable_8", [
    ({}, {"path": True, "control": True}),
    ({"A4r8": 1.3}, {"path": False, "control": True}),
    ({"K8": 1.3}, {"path": True, "control": False}),
], ids=["lower_than_a1", "A4r8_above_a1", "K8_above_a1"])
def test_one_seed_a_path_arm_or_control_above_the_objective_of_a1_is_not_trained_out(objectives, usable_8):
    # objective of A1: 1.0; of A4r8 and K8 without change 0.68 and 0.96.  An arm that is not trained out counts
    # for its rank as not run
    res = analyse(make_bundle(seeds=(0,), objectives=objectives))
    assert res["main"]["ranks_usable"][8] == usable_8, brief(res)


@pytest.mark.parametrize("a2, trained_out", [(0.6, True), (1.0, True), (1.3, False)])
def test_one_seed_a2_above_the_objective_of_a1_is_not_trained_out(a2, trained_out):
    # objective of A1: 1.0, of A2dense the same as A2's.  "höher" is strict: the same objective is not higher
    res = analyse(make_bundle(seeds=(0,), objectives={"A2": a2}))
    assert res["main"]["budget_arm_trained_out"] is trained_out, brief(res)
    p = endpoints.prepare(make_bundle(seeds=(0,), objectives={"A2": a2}))
    assert endpoints.trained_out(p, "A2", "A1", "A2dense") is trained_out


# =========================================================================== F16 documents and seeds of the design
@pytest.mark.parametrize("mutate, missing", [
    (setitem("design", "n_docs", 201), "A1: KL KA, reading primary"),
    (setitem("design", "n_seeds", 5), "the design has 5 seeds, the bundle 3"),
    (lambda b: b["arms"]["A2"]["kl"]["primary"].__setitem__("KA", b["arms"]["A2"]["kl"]["primary"]["KA"][:, :199]),
     "A2: KL KA, reading primary"),
], ids=["design_201_documents", "design_5_seeds", "a2_199_documents"])
def test_f16_documents_and_seeds_are_checked_against_the_design(mutate, missing):
    res = analyse(make_bundle(mutate=mutate))
    assert res["chain"]["completeness"] == FAIL, brief(res)
    assert missing in res["chain_details"]["completeness"]["missing"], res["chain_details"]["completeness"]
    assert res["verdict"] == UNDECIDED, brief(res)


# =========================================================================== F17, F18 gates
@pytest.mark.parametrize("arm, holds", [
    ({"n_dense": [0, 0], "frac_over": [0.005, np.nan]}, False),
    ({"n_dense": [0, 0], "frac_over": [np.nan, 0.005]}, False),
    ({"n_dense": [0, 0], "frac_over": []}, False),
    ({"n_dense": [], "frac_over": [0.0, 0.0]}, False),
    ({"n_dense": [0, np.nan], "frac_over": [0.0, 0.0]}, False),
    ({"frac_over": [0.0, 0.0]}, False),
    ({"n_dense": np.array([0, 0]), "frac_over": np.array([0.002, 0.004])}, True),
    ({"n_dense": np.int64(0), "frac_over": np.float32(0.0)}, True),
    ({"n_dense": [[0, 0], [0, 0]], "frac_over": [[0.0, 0.01], [0.0, 0.0]]}, True),
    ({"n_dense": [[0, 0], [0, 0]], "frac_over": [[0.0, 0.02], [0.0, 0.0]]}, False),
])
def test_f17_cap_holds_only_on_known_numbers(arm, holds):
    assert gates.cap_holds(arm) is holds


@pytest.mark.parametrize("arm, holds", [
    ({"active_ratio_stream": [1.0, np.nan], "head_ratio_max": [1.0, 1.0]}, False),
    ({"active_ratio_stream": [np.nan, 1.0], "head_ratio_max": [1.0, 1.0]}, False),
    ({"active_ratio_stream": [], "head_ratio_max": [1.0]}, False),
    ({"active_ratio_stream": np.array([1.0, 1.02]), "head_ratio_max": np.array([[1.1, 1.0]])}, True),
])
def test_f17_parity_holds_only_on_known_numbers(arm, holds):
    assert gates.parity_holds(arm) is holds


def _grid(objective, **extra):
    return [{"lr_factor": lr, "coef": c, "objective": objective(lr, c), "n_dense": [0, 0], "frac_over": [0.0, 0.0],
             **extra} for lr in gates.GRID_LR for c in gates.GRID_COEF]


def _centre_best(lr, c):
    return 1.0 + 0.1 * (abs(lr - 1.0) + abs(np.log10(c) - 1.0))


def test_f18_hidden_unknown_cap_number_makes_the_best_setting_ineligible():
    arms = [dict(a, frac_over=[0.0, np.nan]) if (a["lr_factor"], a["coef"]) == (1.0, 10.0) else a
            for a in _grid(_centre_best)]
    out = gates.choose_setting(arms, holds=gates.cap_holds)
    assert out["eligible"] == 8 and (out["chosen"]["lr_factor"], out["chosen"]["coef"]) != (1.0, 10.0)


@pytest.mark.parametrize("bad", [np.nan, np.inf, None, "1.0"])
def test_f18_setting_with_an_unknown_objective_has_not_delivered(bad):
    # an unknown objective is missing, not "above": the choice is not final until it is known
    arms = [dict(a, objective=bad) if (a["lr_factor"], a["coef"]) == (0.3, 100.0) else a for a in _grid(_centre_best)]
    out = gates.choose_setting(arms, holds=gates.cap_holds)
    assert out["missing"] == [{"lr_factor": 0.3, "coef": 100.0}] and out["final"] is False
    assert (out["chosen"]["lr_factor"], out["chosen"]["coef"]) == (1.0, 10.0)
    gate = gates.pilot_gate(out, gates.choose_setting(_grid(_centre_best), holds=gates.cap_holds), 1.0, 1.0,
                            {"KA": 1.0, "KN": 1.0}, {"KA": 0.05, "KN": 0.05})
    assert gate["blockers"] == [] and gate["clear"] is False
    assert any(p.startswith("Raster unvollständig (der Deckel)") for p in gate["pending"]), gate


def test_f18_missing_points_of_the_base_grid_are_listed():
    # rule 4: "Erweitert ist das Raster erst, wenn jede Einstellung ... gelaufen ist; vorher ist
    # keine Wahl endgültig" -- the base grid itself as well: the column lr 0.3 never delivered
    arms = [a for a in _grid(lambda lr, c: lr + c / 1000) if a["lr_factor"] != 0.3]
    out = gates.choose_setting(arms, holds=gates.cap_holds)
    assert out["final"] is False
    assert out["missing"] == [{"lr_factor": 0.3, "coef": c} for c in gates.GRID_COEF]


def test_f18_all_objectives_unknown_is_pending_not_a_blocker():
    out = gates.choose_setting(_grid(lambda lr, c: np.nan), holds=gates.cap_holds)
    assert out["chosen"] is None and out["final"] is False and len(out["missing"]) == 9
    gate = gates.pilot_gate(out, out, 1.0, 1.0, {"KA": 1.0, "KN": 1.0}, {"KA": 0.05, "KN": 0.05})
    assert gate["blockers"] == [] and gate["clear"] is False


def test_f18_mixed_linear_and_hinge_arms_are_refused():
    arms = _grid(_centre_best) + [{"lr_factor": 1.0, "objective": 0.5}]
    with pytest.raises(ValueError, match="hinge coefficient"):
        gates.choose_setting(arms)


@pytest.mark.parametrize("path_objective, cap_objective, cap_kl, lin_kl, full_lin_kl, pending", [
    (np.nan, 1.0, {"KA": 1.0, "KN": 1.0}, {"KA": 0.05, "KN": 0.05}, None, "Trainingsziel des Pfad-Arms fehlt"),
    (np.float64(1.0), np.nan, {"KA": 1.0, "KN": 1.0}, {"KA": 0.05, "KN": 0.05}, None,
     "Trainingsziel des Deckel-Arms fehlt"),
    (1.0, 1.0, {"KA": np.nan, "KN": 1.0}, {"KA": 0.05, "KN": 0.05}, None,
     "Messung von Deckel-Arm und LIN auf den Auswertungsdokumenten fehlt"),
    (1.0, 1.0, {"KA": 1.0, "KN": 1.0}, {"KA": 0.05}, None,
     "Messung von Deckel-Arm und LIN auf den Auswertungsdokumenten fehlt"),
    (1.0, 1.0, {"KA": 1.0, "KN": 1.0}, {"KA": 0.5, "KN": 0.5}, {"KA": np.nan, "KN": 0.05},
     "Messung des vollen LIN-Laufs auf den Auswertungsdokumenten fehlt"),
])
def test_f18_pilot_gate_treats_unknown_numbers_as_pending(path_objective, cap_objective, cap_kl, lin_kl, full_lin_kl,
                                                          pending):
    cap = {"chosen": {"lr_factor": 1.0, "coef": 10.0, "objective": cap_objective}, "extend": [], "missing": [],
           "final": True}
    budget = {"chosen": {"lr_factor": 1.0, "coef": 10.0, "objective": 0.9}, "extend": [], "missing": [], "final": True}
    gate = gates.pilot_gate(cap, budget, path_objective, np.float32(1.0), cap_kl, lin_kl, full_lin_kl)
    assert gate["blockers"] == [] and pending in gate["pending"] and gate["clear"] is False, gate


@pytest.mark.parametrize("changes, passed, missing", [
    ({"cap_holds": np.True_}, True, []),
    ({"n80": np.array([322.0])}, True, []),
    ({"KN": np.float32(0.0062)}, True, []),
    ({"cap_holds": 1}, False, []),
    ({"n80": None}, False, ["n80"]),
    ({"KN": np.nan}, False, ["KN"]),
    ({"KA_uniform": "50"}, False, ["KA_uniform"]),
])
def test_f18_calibration_accepts_numpy_values_and_fails_on_unknown_ones(changes, passed, missing):
    values = {"KN": 0.0062, "KA": 0.2, "n80": 322.0, "cancellation": 1.6, "cap_holds": True,
              "KN_mean_ablation": 1.0, "KA_uniform": 50.0}
    for k, v in changes.items():
        if v is None:
            values.pop(k)
        else:
            values[k] = v
    out = gates.calibration_check(values)
    assert out["passed"] is passed and out["missing"] == missing, out
    assert out["outside_factor3_values"] == []            # an unknown value puts no caveat


# =========================================================================== F19 keys of ranks and seeds
def _str_keys(b):
    for role in ("path", "capacity"):
        b["design"][role] = {str(k): v for k, v in b["design"][role].items()}
    for part in ("path", "path_full", "block_vs_path"):
        b["subspace"][part] = {str(k): {str(s) if part == "block_vs_path" else s: v for s, v in d.items()}
                               for k, d in b["subspace"][part].items()}
    for arm, per_seed in b["links"].items():
        b["links"][arm] = {str(s): v for s, v in per_seed.items()}


def test_f19_rank_and_seed_keys_as_strings_give_the_same_analysis():
    res, ref = analyse(make_bundle(levels=E3_REFUTED, mutate=_str_keys)), analyse(make_bundle(levels=E3_REFUTED))
    assert res["verdict"] == ref["verdict"] == NEIN, brief(res)
    assert res["conditions"] == ref["conditions"] and res["input_problems"] == [], brief(res)
    assert res["tests"]["main"].keys() == ref["tests"]["main"].keys()
    assert all(res["tests"]["main"][k]["p"] == ref["tests"]["main"][k]["p"] for k in ref["tests"]["main"]
               if np.isfinite(ref["tests"]["main"][k]["p"]))


def test_f19_integral_float_seeds_and_mixed_link_keys_are_normalised():
    def mutate(b):
        b["seeds"] = [0.0, 1.0, np.float64(2.0)]
        for arm in b["arms"].values():
            arm["seeds"] = [float(s) for s in arm["seeds"]]
        b["links"]["A3"] = {(str(s) if s == 1 else np.int64(s)): v for s, v in b["links"]["A3"].items()}
    res = analyse(make_bundle(mutate=mutate))
    assert res["verdict"] == JA and res["input_problems"] == [], brief(res)


@pytest.mark.parametrize("mutate, match", [
    (lambda b: b["design"]["path"].__setitem__("two", "A4r2"), "not an integer"),
    (lambda b: b["design"]["capacity"].__setitem__(2.5, "K2"), "not an integer"),
    (lambda b: b["design"]["path"].__setitem__("1", "A4r1"), "twice"),
    (lambda b: b.__setitem__("seeds", [0, 0.5, 2]), "not an integer"),
    (lambda b: b.__setitem__("seeds", [0, 1, 1]), "twice"),
    # True would hash as the existing key 1: replace that key by it
    (lambda b: b["design"].__setitem__("path", {**{k: v for k, v in b["design"]["path"].items() if k != 1},
                                                True: "A4r1"}), "not an integer"),
], ids=["word", "fraction", "duplicate", "fractional_seed", "duplicate_seed", "bool"])
def test_f19_keys_that_are_no_integers_are_a_malformed_bundle(mutate, match):
    with pytest.raises(ValueError, match=match):
        analyse(make_bundle(mutate=mutate))


@pytest.mark.parametrize("bundle, match", [
    ([], "bundle"), ({"seeds": [0], "design": [], "arms": {}}, "design"),
])
def test_f19_sections_of_the_wrong_type_raise(bundle, match):
    with pytest.raises(ValueError, match=match):
        endpoints.analyse(bundle, reps=10, reps_median=10)


# =========================================================================== F20 chain flags and numbers
@pytest.mark.parametrize("value, state", [
    (True, PASS), (np.True_, PASS), (np.array(True), PASS), (False, FAIL), (np.False_, FAIL),
    (np.nan, NA), ("True", NA), ([True], NA), (1, NA), (0.5, NA), (None, NA),
])
def test_f20_data_flag_counts_only_as_a_boolean(value, state):
    assert analyse(make_bundle(mutate=setitem("chain", "data_ok", value)))["chain"]["data"] == state


@pytest.mark.parametrize("value, state", [(np.True_, PASS), (np.nan, NA), ("True", NA), ([True], NA)])
def test_f20_calibration_flag_counts_only_as_a_boolean(value, state):
    res = analyse(make_bundle(mutate=setitem("chain", "calibration", "passed", value)))
    assert res["chain"]["calibration"] == state


@pytest.mark.parametrize("check, mutate", [
    ("adapter", setitem("chain", "adapter_rel_err", np.full(3, 3e-6))),
    ("adapter", setitem("chain", "adapter_kl", "small")),
    ("known_answer_identity", setitem("chain", "identity_kl", [1e-9, 1e-9])),
    ("known_answer_identity", setitem("chain", "identity_kl", "KN", np.nan)),
    ("credit_arithmetic", setitem("chain", "credit_arith", "A2", np.array([]))),
    ("scale", setitem("chain", "scale", "KA_uniform", np.full(2, 2.0))),
])
def test_f20_chain_numbers_not_in_the_planned_form_are_missing(check, mutate):
    res = analyse(make_bundle(mutate=mutate))
    assert res["chain"][check] == NA and res["verdict"] == UNDECIDED, brief(res)


# =========================================================================== F21 unknown number of dense neurons
def _n_dense_unknown(arms, seed=slice(None)):
    def mutate(b):
        for a in arms:
            for blk in b["blocks"][a].values():
                n = np.array(blk["n_dense"], dtype=np.float64)
                n[seed] = np.nan
                blk["n_dense"] = n
    return mutate


def test_f21_unknown_number_of_dense_neurons_is_not_no_dense_neuron():
    # E1 "widerlegt": "A2 hat in keinem Seed ein dichtes Neuron" needs the counts
    assert analyse(make_bundle(blocks=NO_DENSE))["verdict"] == NEIN
    res = analyse(make_bundle(blocks=NO_DENSE, mutate=_n_dense_unknown(("A2", "A2c5", "A2dense"))))
    assert res["conditions"]["dauerfeuer"] in (UNCLEAR, NA), brief(res)
    assert res["conditions"]["few_components"] in (UNCLEAR, NA), brief(res)
    assert res["literal_readings"]["no_dense_neuron_in_any_seed"] is None
    assert res["verdict"] == UNDECIDED, brief(res)


def test_f21_unknown_count_in_one_seed_leaves_the_block_unknown():
    res = analyse(make_bundle(mutate=_n_dense_unknown(("A2",), seed=1)))
    assert res["conditions"]["dauerfeuer"] in (UNCLEAR, NA), brief(res)
    assert res["verdict"] == UNDECIDED, brief(res)


# =========================================================================== second review: unknown objectives (A, B)
START_NOT_RUN = "Variante nicht gelaufen: Startpunkt des Budget-Arms (A2dense)"


def _objective(arm, fn):
    """Mutation: the objective of ``arm`` replaced by ``fn(objective)``; None deletes it."""
    def mutate(b):
        v = fn(np.asarray(b["arms"][arm]["objective"], dtype=np.float64))
        if v is None:
            b["arms"][arm].pop("objective")
        else:
            b["arms"][arm]["objective"] = v
    return mutate


_UNKNOWN_OBJECTIVE = {
    "A2dense_missing": ("A2dense", lambda o: None),
    "A2dense_nan_seed0": ("A2dense", lambda o: o * np.array([np.nan, 1.0, 1.0])),
    "A2dense_two_of_three_seeds": ("A2dense", lambda o: o[:2]),
    "A2_missing": ("A2", lambda o: None),
    "A2_inf_seed1": ("A2", lambda o: o * np.array([1.0, np.inf, 1.0])),
}


@pytest.mark.parametrize("arm, objective", list(_UNKNOWN_OBJECTIVE.values()), ids=list(_UNKNOWN_OBJECTIVE))
def test_a_start_variant_needs_the_objectives_of_a2dense_and_a2(arm, objective):
    # section 6: "Ein „widerlegt“ von A2dense zählt nur, wenn sein Trainingsziel nicht höher ist als das
    # von A2 mit erfülltem Seed-Kriterium", "Fehlen Ergebnisse von A2dense, ist die Variante nicht gelaufen
    # (Regel 2)"; section 4: "eine Variante, die sie braucht, ist nicht gelaufen".  In "ja_vs_start_gap"
    # A2dense refutes the gap, which contradicts the "Ja".  With either objective unknown it is unknown
    # whether that refutation counts: the variant did not run.  (Withdrawing the refutation instead
    # turned the verdict into "Ja" on an unknown value.)
    res = analyse(make_bundle(levels={"A2dense": 0.98}, mutate=_objective(arm, objective)))
    assert res["variants"]["start"]["ran"] is False, brief(res)
    assert res["verdict"] == UNDECIDED and START_NOT_RUN in res["reasons"], brief(res)


@pytest.mark.parametrize("arm, objective", [_UNKNOWN_OBJECTIVE[k] for k in ("A2_missing", "A2_inf_seed1",
                                                                             "A2dense_missing")],
                         ids=["A2_missing", "A2_inf_seed1", "A2dense_missing"])
def test_b_unknown_objective_does_not_turn_a_contradiction_into_a_ja(arm, objective):
    # "dichte Menge nach Fenster" refutes E4 (the stream block is not replaceable) and contradicts the "Ja".
    # With the objective of A2 or A2dense unknown it is unknown whether A2 is trained out, and the
    # refutation of the variant is withdrawn (section 4: "was ein austrainiertes A2 voraussetzt, ist nicht
    # widerlegt").  "Ein unbekannter Wert zählt nie für ein Bestehen": the start variant, which needs both
    # objectives, did not run, so that the verdict stays "nicht entscheidbar".
    res = analyse(make_bundle(blocks={("A2", "stream"): {"rho": T.RHO_NOT_REPLACEABLE}}, mutate=_objective(arm, objective)))
    assert res["main"]["budget_arm_trained_out"] is None, brief(res)
    assert res["variants"]["dense_by_window"]["details"]["dense_stream"]["refutations_withdrawn_not_trained_out"] \
        == ["few_components"], brief(res)
    assert res["variants"]["start"]["ran"] is False and res["verdict"] == UNDECIDED, brief(res)


# =========================================================================== second review: decomposition of a variant (D)
def _stage(arm, definition, measure, index, value):
    return set_values("blocks", arm, definition, "kl_stage", measure, index=index, value=value)


@pytest.mark.parametrize("mutate, seed", [
    (_stage("A2", "stream", "KA", (0, STAGES.index("r8"), 0), np.nan), 0),
    (_stage("A2", "stream", "KN", (1, STAGES.index("none"), 5), np.inf), 1),
    (set_values("blocks", "A2", "stream", "dc_num", index=(2, 1, 3), value=np.nan), 2),
    (_stage("A2", "stream", "KA", (0, STAGES.index("intact"), 7), -np.inf), 0),
], ids=["nan_r8", "inf_none", "nan_credit", "inf_intact"])
def test_d_unknown_decomposition_value_in_a_seed_with_block_means_the_variant_did_not_run(mutate, seed):
    # section 4: "eine Variante, die sie braucht, ist nicht gelaufen"; the exception is only for "die Stufen
    # der Zerlegung in einem Seed ohne dichten Block".  The stream block (every seed has one) refutes E4 and
    # contradicts the "Ja"; one unknown value of it made its tests not computable, the refutation vanished
    # and the verdict became "Ja".
    res = analyse(make_bundle(blocks={("A2", "stream"): {"rho": T.RHO_NOT_REPLACEABLE}}, mutate=mutate))
    assert res["variants"]["dense_by_window"]["ran"] is False, brief(res)
    assert res["verdict"] == UNDECIDED, brief(res)
    assert "Variante nicht gelaufen: dichte Menge nach den Feuerraten anderer Fenster" in res["reasons"], brief(res)
    assert any(p.startswith(f"blocks[A2][stream]: seed {seed}: ") for p in res["input_problems"]), res["input_problems"]


@pytest.mark.parametrize("arm, variant", [("A2c5", "cap5"), ("A2dense", "start")])
def test_d_unknown_stage_of_the_variant_block_does_not_let_a_nein_stand(arm, variant):
    # E4 is refuted everywhere except in the block of ``arm``, which is replaceable and contradicts the
    # refutation: "nicht entscheidbar".  One unknown stage of that block in a seed with block: the variant
    # did not run (it was "Nein" when the contradiction vanished).
    blocks = {k: {"rho": T.RHO_NOT_REPLACEABLE} for k in T.ALL_BLOCKS if k != (arm, "primary")}
    assert analyse(make_bundle(blocks=blocks))["verdict"] == UNDECIDED
    res = analyse(make_bundle(blocks=blocks, mutate=_stage(arm, "primary", "KA", (0, STAGES.index("r8"), 0), np.nan)))
    assert res["variants"][variant]["ran"] is False and res["verdict"] == UNDECIDED, brief(res)


# =========================================================================== second review: seed lists of an arm (E)
@pytest.mark.parametrize("value", [np.nan, np.inf, 0.5, "x", True, 0], ids=["nan", "inf", "fraction", "word", "bool",
                                                                          "duplicate"])
def test_e_seed_list_with_an_entry_that_is_no_integer_means_the_arm_did_not_run(value):
    # section 4, "Fehlende Werte": the seeds of the arm are unknown, so is every number of it; no exception.
    # A4r2 did not run: in the main analysis rank 2 is missing and r* = 0 is settled; A4r2 has no results, so the
    # variant "Fenster" did not run (section 6, wave 3e A.1; under wave 3b R.6 it ran without it).
    def mutate(b):
        b["arms"]["A4r2"]["seeds"][1] = value
    res = analyse(make_bundle(mutate=mutate))
    assert any(p.startswith("arms[A4r2]['seeds']") and p.endswith("; the arm did not run") for p in res["input_problems"]), \
        res["input_problems"]
    assert res["main"]["ranks_usable"][2] == {"path": False, "control": True}, brief(res)
    _assert_main_ja_but_the_windows_did_not_run(res, 2)


def test_e_seed_list_of_a2_with_nan_fails_completeness_without_an_exception():
    def mutate(b):
        b["arms"]["A2"]["seeds"] = [0, np.nan, 2]
    res = analyse(make_bundle(mutate=mutate))
    assert "arms[A2]['seeds']: nan is not an integer; the arm did not run" in res["input_problems"]
    assert res["chain"]["completeness"] == FAIL and res["verdict"] == UNDECIDED, brief(res)


# =========================================================================== second review: caveats (C3, F)
def test_c3_caveats_stand_whether_or_not_their_variant_ran():
    # section 7: "Sie ändern das Urteil nicht und stehen daneben, wenn ihr Auslöser eintritt".
    # a variant's arm ran with one seed ("Kontrolle mit einem Seed"): the 5 % pair with one seed, and A2c5
    # misses budget parity, so that the variant did not run
    res = analyse(make_bundle(arm_seeds={"A1c5": (0,), "A2c5": (0,)},
                              mutate=setitem("chain", "budget", "A2c5", "active_ratio_stream", np.full((1, 2), 1.2))))
    assert res["variants"]["cap5"]["ran"] is False and res["verdict"] == UNDECIDED, brief(res)
    assert res["notes"] == [T.C_ONE_SEED], brief(res)
    # "A2dense hält die Budget-Parität nicht ein", and its block is not decomposed, so that the start
    # variant did not run
    def mutate(b):
        b["chain"]["budget"]["A2dense"]["active_ratio_stream"] = np.full((3, 2), 1.2)
        b["blocks"]["A2dense"].pop("primary")
    res = analyse(make_bundle(mutate=mutate))
    assert res["variants"]["start"]["ran"] is False and res["verdict"] == UNDECIDED, brief(res)
    assert res["notes"] == [T.C_START], brief(res)


@pytest.mark.parametrize("links, unchecked", [("A3", True), ("A4r8", False)], ids=["rank_r_star", "other_rank"])
def test_f_readability_caveat_with_an_unknown_change_at_r_star_is_not_checked(links, unchecked):
    # "Der Arm mit Rang r* ist schlechter lesbar (E5)": r* = 0 (A3); without its links neither change can
    # be computed, so the trigger is open; the links of rank 8 do not matter
    res = analyse(make_bundle(mutate=lambda b: b["links"].pop(links)))
    assert res["main"]["r_star"] == 0 and res["notes"] == [], brief(res)
    assert any("Lesbarkeit (E5)" in c for c in res["caveats_not_checked"]) is unchecked, res["caveats_not_checked"]


@pytest.mark.parametrize("stage, unchecked", [("r8", "S_m(8)"), ("none", "S_m(nichts)")])
def test_f_damage_caveats_with_an_unknown_mean_damage_are_not_checked(stage, unchecked):
    # "S_m(8) ≥ L_m für ein Maß in M*" and "S_m(nichts) < L_m für ein Maß in M*": one unknown stage value in
    # a seed with block leaves the mean damage unknown; that never sets a caveat off, and the report names it
    res = analyse(make_bundle(mutate=_stage("A2", "primary", "KN", (0, STAGES.index(stage), 0), np.nan)))
    assert sorted(res["main"]["gap"]["M_star"]) == ["KA", "KN"], brief(res)
    assert res["notes"] == [], brief(res)
    got = [c for c in res["caveats_not_checked"] if "ist für ein Maß in M* unbekannt" in c]
    assert len(got) == 1 and unchecked in got[0], res["caveats_not_checked"]


def test_f_caveats_on_unknown_chain_numbers_are_not_checked():
    # "A2dense hält die Budget-Parität nicht ein" with the parity of A2dense unknown (the start variant did
    # not run), and "hat A2 ... mehr als 105 % der aktiven Neuronen von A1" without the numbers of A2
    res = analyse(make_bundle(mutate=lambda b: b["chain"]["budget"].pop("A2dense")))
    assert T.C_START not in res["notes"]
    assert any("A2dense die Budget-Parität" in c for c in res["caveats_not_checked"]), res["caveats_not_checked"]
    res = analyse(make_bundle(mutate=lambda b: b["chain"]["budget"].pop("A2")))
    assert any("aktiven Neuronen von A2" in c for c in res["caveats_not_checked"]), res["caveats_not_checked"]
    res = analyse(make_bundle(mutate=setitem("chain", "calibration", "outside_factor3", np.nan)))
    assert res["chain"]["calibration"] == PASS and res["notes"] == [], brief(res)
    assert any("Kalibrierungswert" in c for c in res["caveats_not_checked"]), res["caveats_not_checked"]
