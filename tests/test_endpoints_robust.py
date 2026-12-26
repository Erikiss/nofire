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
caveats whose numbers are unknown (F).
"""

from __future__ import annotations

import numpy as np
import pytest

import test_endpoints_rule_variants_gates as T
from dauerfeuer import endpoints, gates, stats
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


def _draws(fn):
    def mutate(b):
        b["neighbors"]["ka_damage"] = fn(np.asarray(b["neighbors"]["ka_damage"]))
    return mutate


@pytest.mark.parametrize("mutate", [
    _draws(lambda d: d[:2]),                                          # two of three seeds
    _draws(lambda d: d[:, :, :4]),                                    # four stages
    _draws(lambda d: np.concatenate([d, d], axis=1)[:, :41]),         # more draws than planned
    lambda b: b["neighbors"].pop("ka_damage"),
], ids=["two_of_three_seeds", "four_stages", "41_draws", "missing"])
def test_f3_draws_not_in_the_planned_form_are_not_testable(mutate):
    res = analyse(make_bundle(mutate=mutate))
    nb = neighbors_of(res)
    assert nb["testable"] is False and nb["reason"] == "the neighbour draws are not in the planned form", nb
    assert res["verdict"] == UNDECIDED, brief(res)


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
    assert res["conditions"]["beats_capacity"] == PASS, brief(res)        # "Mindestens ein Rang trägt."
    assert res["conditions"]["same_subspace"] in (UNCLEAR, NA), brief(res)
    assert res["verdict"] == UNDECIDED, brief(res)
    assert any("r*" in c for c in res["caveats_not_checked"]), res["caveats_not_checked"]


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


def test_f8_cap_check_of_path_arms_without_numbers_counts_them_as_not_run():
    b = make_bundle(levels=E3_REFUTED,
                    mutate=lambda b: [b["chain"]["cap"][a].__setitem__("dense_credit", np.zeros((0, 2)))
                                      for a in PATH.values()])
    res = analyse(b)
    assert res["conditions"]["recovery"] != FAIL and res["verdict"] != NEIN, brief(res)


def test_f8_chain_arrays_follow_the_seeds_of_their_arm():
    # section 12, cut 1: "A1c5 und A2c5 auf einen Seed": their chain numbers come for that one seed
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
    assert res["verdict"] == JA, brief(res)                 # ranks 0 to 4 decide, r* = 0 is settled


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
    # A4r2 without any KL: rank 2 did not run; r* = 0 is settled (no smaller rank) and the windows
    # do not read an arm that did not run ("von den Armen lesen, die gelaufen sind")
    def mutate(b):
        b["arms"]["A4r2"]["kl"] = {"shifted": b["arms"]["A4r2"]["kl"]["shifted"]}
    res = analyse(make_bundle(mutate=mutate))
    assert res["main"]["ranks_usable"][2] == {"path": False, "control": True}
    assert res["variants"]["windows"]["ran"] is True and res["main"]["r_star"] == 0, brief(res)
    assert res["verdict"] == JA, brief(res)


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
    # A4r2 may be missing (rank 2 did not run, r* = 0 is settled): the verdict stays "Ja".
    def mutate(b):
        b["arms"]["A4r2"]["seeds"][1] = value
    res = analyse(make_bundle(mutate=mutate))
    assert any(p.startswith("arms[A4r2]['seeds']") and p.endswith("; the arm did not run") for p in res["input_problems"]), \
        res["input_problems"]
    assert res["main"]["ranks_usable"][2] == {"path": False, "control": True}, brief(res)
    assert res["verdict"] == JA, brief(res)


def test_e_seed_list_of_a2_with_nan_fails_completeness_without_an_exception():
    def mutate(b):
        b["arms"]["A2"]["seeds"] = [0, np.nan, 2]
    res = analyse(make_bundle(mutate=mutate))
    assert "arms[A2]['seeds']: nan is not an integer; the arm did not run" in res["input_problems"]
    assert res["chain"]["completeness"] == FAIL and res["verdict"] == UNDECIDED, brief(res)


# =========================================================================== second review: caveats (C3, F)
def test_c3_caveats_stand_whether_or_not_their_variant_ran():
    # section 7: "Sie ändern das Urteil nicht und stehen daneben, wenn ihr Auslöser eintritt".
    # "Ein Arm einer Variante lief mit einem Seed": the 5 % pair with one seed, and A2c5 misses budget
    # parity, so that the variant did not run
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
