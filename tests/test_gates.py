"""Section 10 of docs/praeregistrierung.md: the pilot's choice (rules 1 to 4), its gate (rules 5 and 6)
and the calibration check, as :mod:`dauerfeuer.gates` implements them.

Moved here from tests/test_endpoints_rule_variants_gates.py (the tests that need the rule code of
:mod:`dauerfeuer.endpoints` stay there)."""
from __future__ import annotations

import pytest

from dauerfeuer import gates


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


# =========================================================================== rule 4: no setting holds the cap
NAN = float("nan")
DIVERGED = {"step": 20, "error": "arm cap_l3_c100, step 20: non-finite loss"}
NOT_TRAINED = {"reason": "budget source exp__pilot_s1:cap_l1_c10 diverged"}


def failing_cap_arms(near=None, lrs=LRS, coefs=COEFS) -> list[dict]:
    """Cap arms at which the cap holds nowhere: five dense neurons per side (nearness (10, 0.0)),
    except at the settings of ``near`` = {(lr, coef): (n_dense per side, frac_over per side)}.
    Objectives as in :func:`cap_arms`."""
    arms = cap_arms(lrs=lrs, coefs=coefs)
    for a in arms:
        a.update(n_dense=[5, 5], frac_over=[0.0, 0.0])
    for (lr, coef), (n_dense, frac_over) in (near or {}).items():
        arm_at(arms, lr, coef).update(n_dense=n_dense, frac_over=frac_over)
    return arms


def _arm(lr: float, coef: float, n_dense, frac_over, objective: float = 5.0) -> dict:
    return {"lr_factor": lr, "coef": coef, "objective": objective, "n_dense": n_dense, "frac_over": frac_over}


def choose_cap(arms: list[dict]) -> dict:
    return gates.choose_setting(arms, holds=gates.cap_holds, nearness=gates.cap_nearness)


@pytest.mark.parametrize("arm, key", [
    # "die wenigsten dichten Neuronen, bei Gleichstand der kleinste größere der beiden Anteile über dem
    # 1,15-Fachen des Deckels (Query, Key)": dense neurons summed over both sides, the larger share
    ({"n_dense": [1, 2], "frac_over": [0.03, 0.05]}, (3.0, 0.05)),
    ({"n_dense": 0, "frac_over": 0.02}, (0.0, 0.02)),
    ({"n_dense": [0, 0], "frac_over": [0.0, 0.0]}, (0.0, 0.0)),
    ({"n_dense": [[0, 1], [2, 0]], "frac_over": [[0.0, 0.1], [0.02, 0.0]]}, (3.0, 0.1)),   # per head and side
    # unknown: missing, empty, not finite, not a number
    ({"frac_over": [0.0, 0.0]}, None),
    ({"n_dense": [0, 0]}, None),
    ({"n_dense": [], "frac_over": [0.0, 0.0]}, None),
    ({"n_dense": [0, 0], "frac_over": [0.0, NAN]}, None),
    ({"n_dense": [0, float("inf")], "frac_over": [0.0, 0.0]}, None),
    ({"n_dense": "0", "frac_over": [0.0, 0.0]}, None),
    # an arm that did not run has no nearness, whatever numbers it carries (rule 4)
    ({"n_dense": [0, 0], "frac_over": [0.0, 0.0], "diverged": DIVERGED}, None),
    ({"n_dense": [0, 0], "frac_over": [0.0, 0.0], "not_trained": NOT_TRAINED}, None),
])
def test_rule_4_how_far_a_cap_arm_misses(arm, key):
    assert gates.cap_nearness({"lr_factor": 1.0, "coef": 10.0, "objective": 1.0, **arm}) == key


@pytest.mark.parametrize("nearest, expected", [
    # "Hält bei keiner Einstellung des Grundrasters der Deckel, wird das Raster einmal in Richtung der
    # Einstellung erweitert, bei der der Deckel am wenigsten verfehlt wird" -- as an edge choice does
    ((0.3, 10.0), {(0.1, 1.0), (0.1, 10.0), (0.1, 100.0)}),
    ((3.0, 10.0), {(10.0, 1.0), (10.0, 10.0), (10.0, 100.0)}),
    ((1.0, 1.0), {(0.3, 0.1), (1.0, 0.1), (3.0, 0.1)}),
    ((1.0, 100.0), {(0.3, 1000.0), (1.0, 1000.0), (3.0, 1000.0)}),
    ((0.3, 1.0), {(0.1, 1.0), (0.1, 10.0), (0.1, 100.0), (0.3, 0.1), (1.0, 0.1), (3.0, 0.1), (0.1, 0.1)}),
    ((0.3, 100.0), {(0.1, 1.0), (0.1, 10.0), (0.1, 100.0), (0.3, 1000.0), (1.0, 1000.0), (3.0, 1000.0), (0.1, 1000.0)}),
    ((3.0, 1.0), {(10.0, 1.0), (10.0, 10.0), (10.0, 100.0), (0.3, 0.1), (1.0, 0.1), (3.0, 0.1), (10.0, 0.1)}),
    ((3.0, 100.0), {(10.0, 1.0), (10.0, 10.0), (10.0, 100.0), (0.3, 1000.0), (1.0, 1000.0), (3.0, 1000.0),
                    (10.0, 1000.0)}),
    # "liegt sie im Inneren, wird nicht erweitert"
    ((1.0, 10.0), set()),
])
def test_rule_4_no_setting_holds_extends_towards_the_setting_that_misses_least(nearest, expected):
    # the nearest setting has no dense neuron and 2 % over 1.15 x cap on the query side (it does not
    # hold); it has the WORST objective, so that only the nearness can single it out
    arms = failing_cap_arms({nearest: ([0, 0], [0.02, 0.0])})
    arm_at(arms, *nearest)["objective"] = 9.0
    out = choose_cap(arms)
    assert out["chosen"] is None and out["eligible"] == 0 and out["missing"] == []
    assert settings(out["extend"]) == expected and len(out["extend"]) == len(expected)
    assert out["final"] is (not expected)
    assert out["nearest"] is arm_at(arms, *nearest)
    assert out["nearest_at_edge"] is bool(expected)
    # without a nearness (the budget family, rule 5 handles it): no extension, no next-best setting
    plain = gates.choose_setting(arms, holds=gates.cap_holds)
    assert plain["extend"] == [] and plain["final"] is True and plain["nearest"] is None


@pytest.mark.parametrize("near, nearest", [
    # the fewest dense neurons come first, whatever the shares
    ({(0.3, 10.0): ([0, 1], [0.0, 0.0]), (3.0, 10.0): ([0, 0], [0.5, 0.5])}, (3.0, 10.0)),
    # dense neurons summed over query and key: 3 (0 + 3) is fewer than 4 (2 + 2)
    ({(1.0, 1.0): ([2, 2], [0.0, 0.0]), (1.0, 100.0): ([0, 3], [0.0, 0.0])}, (1.0, 100.0)),
    # as many dense neurons: "der kleinste größere der beiden Anteile" -- 0.02 (max of 0.02, 0.02) before
    # 0.03 (max of 0.0, 0.03), although 0.03 is the smaller sum
    ({(0.3, 10.0): ([0, 0], [0.02, 0.02]), (3.0, 10.0): ([0, 0], [0.0, 0.03])}, (0.3, 10.0)),
    # the same key: "dann der kleinere Lernraten-Faktor, dann der größere Koeffizient"
    ({(1.0, 10.0): ([0, 0], [0.02, 0.0]), (3.0, 10.0): ([0, 0], [0.0, 0.02])}, (1.0, 10.0)),
    ({(1.0, 1.0): ([1, 0], [0.02, 0.0]), (1.0, 100.0): ([0, 1], [0.0, 0.02])}, (1.0, 100.0)),
    # every setting misses alike: the smaller factor and the larger coefficient, a corner
    ({}, (0.3, 100.0)),
])
def test_rule_4_ties_of_the_nearness(near, nearest):
    arms = failing_cap_arms(near)
    out = choose_cap(arms)
    assert out["chosen"] is None and out["nearest"] is arm_at(arms, *nearest)


@pytest.mark.parametrize("make, holds", [(cap_arms, gates.cap_holds), (budget_arms, gates.parity_holds)],
                         ids=["cap arms", "budget arms"])
def test_rule_3_ties_go_to_the_smaller_learning_rate_factor_before_the_larger_coefficient(make, holds):
    # "Bei Gleichstand gilt in jeder Regel der kleinere Lernraten-Faktor, dann der größere Koeffizient."  (0.3, 1)
    # and (1, 100) share the smallest objective: the smaller factor wins although its coefficient is the
    # smaller one, and the extension is that of the corner (0.3, 1), not the row of the coefficient 1000
    out = gates.choose_setting(make({(0.3, 1.0): 0.5, (1.0, 100.0): 0.5}), holds=holds)
    assert setting(out["chosen"]) == (0.3, 1.0) and out["eligible"] == 9
    assert settings(out["extend"]) == {(0.1, 1.0), (0.1, 10.0), (0.1, 100.0), (0.3, 0.1), (1.0, 0.1), (3.0, 0.1),
                                       (0.1, 0.1)}
    # the same factor: the larger coefficient
    out = gates.choose_setting(make({(1.0, 1.0): 0.5, (1.0, 100.0): 0.5}), holds=holds)
    assert setting(out["chosen"]) == (1.0, 100.0)
    assert settings(out["extend"]) == {(0.3, 1000.0), (1.0, 1000.0), (3.0, 1000.0)}
    # the tie of the extended grid: the new corner (0.1, 0.1) against the base choice (0.3, 1)
    corner = {(0.1, 1.0), (0.1, 10.0), (0.1, 100.0), (0.3, 0.1), (1.0, 0.1), (3.0, 0.1), (0.1, 0.1)}
    arms = _extended(make, {(0.3, 1.0): 0.5, (1.0, 100.0): 0.5, (0.1, 0.1): 0.5}, corner)
    out = gates.choose_setting(arms, holds=holds)
    assert setting(out["chosen"]) == (0.1, 0.1) and out["final"] is True and out["at_edge"] is True


def test_rule_3_ties_of_the_linear_control_go_to_the_smaller_factor():
    out = gates.choose_setting(lin_arms({0.3: 0.9, 1.0: 0.5, 3.0: 0.5}))
    assert setting(out["chosen"]) == (1.0, None) and out["extend"] == [] and out["final"] is True
    out = gates.choose_setting(lin_arms({0.3: 0.5, 1.0: 0.9, 3.0: 0.5}))
    assert setting(out["chosen"]) == (0.3, None) and settings(out["extend"]) == {(0.1, None)}


def test_rule_4_ties_of_the_nearness_go_to_the_smaller_learning_rate_factor_before_the_larger_coefficient():
    # "... dann der kleinere Lernraten-Faktor, dann der größere Koeffizient": (0.3, 1) and (1, 100) miss the cap
    # alike (no dense neuron, 2 % above 1.15 x cap on one side), every other setting has dense neurons
    near = {(0.3, 1.0): ([0, 0], [0.02, 0.0]), (1.0, 100.0): ([0, 0], [0.0, 0.02])}
    corner = {(0.1, 1.0), (0.1, 10.0), (0.1, 100.0), (0.3, 0.1), (1.0, 0.1), (3.0, 0.1), (0.1, 0.1)}
    base = failing_cap_arms(near)
    out = choose_cap(base)
    assert out["chosen"] is None and out["nearest"] is arm_at(base, 0.3, 1.0)
    assert settings(out["extend"]) == corner and out["final"] is False      # the corner's extension, not row 1000
    # the extension misses more everywhere: the next-best setting stays (0.3, 1), now inside the grid
    arms = base + [_arm(lr, c, [1, 1], [0.0, 0.0]) for lr, c in sorted(corner)]
    out = choose_cap(arms)
    assert out["final"] is True and out["nearest"] is arm_at(arms, 0.3, 1.0) and out["nearest_at_edge"] is False
    # the new corner misses alike: the tie over the extended grid goes to its smaller factor, (0.1, 0.1)
    arms = base + [_arm(lr, c, [0, 0], [0.02, 0.0] if (lr, c) == (0.1, 0.1) else [0.5, 0.0])
                   for lr, c in sorted(corner)]
    out = choose_cap(arms)
    assert out["final"] is True and out["nearest"] is arm_at(arms, 0.1, 0.1) and out["nearest_at_edge"] is True


def test_rule_4_the_next_best_setting_is_taken_over_the_base_grid_and_its_extension():
    # "Hält er auch dann nirgends, ist die Einstellung dieser Art über das erweiterte Raster die nächstbeste."
    # The base grid points to (3, 10): the column of the factor 10 is its extension.
    column = [(10.0, 1.0), (10.0, 10.0), (10.0, 100.0)]
    base = failing_cap_arms({(3.0, 10.0): ([0, 0], [0.02, 0.0])})
    before = choose_cap(base)
    assert settings(before["extend"]) == set(column) and before["final"] is False
    assert before["nearest"] is arm_at(base, 3.0, 10.0)        # reported before the extension has run
    # the extension misses less at (10, 1): the next-best setting lies there, on the edge of the extended grid
    arms = base + [_arm(lr, c, [0, 0], [0.015 if (lr, c) == (10.0, 1.0) else 0.5, 0.0]) for lr, c in column]
    out = choose_cap(arms)
    assert out["chosen"] is None and out["final"] is True and out["extend"] == [] and out["missing"] == []
    assert out["nearest"] is arm_at(arms, 10.0, 1.0) and out["nearest_at_edge"] is True
    # the extension misses more: the next-best setting stays (3, 10), now inside the extended grid
    arms = base + [_arm(lr, c, [0, 1], [0.0, 0.0]) for lr, c in column]
    out = choose_cap(arms)
    assert out["final"] is True and out["nearest"] is arm_at(arms, 3.0, 10.0) and out["nearest_at_edge"] is False
    # a setting in another direction takes no part, however near it is
    other = _arm(0.1, 10.0, [0, 0], [0.011, 0.0])
    out = choose_cap(arms + [other])
    assert out["nearest"] is arm_at(arms, 3.0, 10.0) and settings(out["outside_grid"]) == {(0.1, 10.0)}
    # a setting of the extension at which the cap holds is chosen (rules 1 and 4)
    arms = base + [_arm(lr, c, [0, 0], [0.0 if (lr, c) == (10.0, 100.0) else 0.5, 0.0]) for lr, c in column]
    out = choose_cap(arms)
    assert setting(out["chosen"]) == (10.0, 100.0) and out["final"] is True and out["at_edge"] is True
    assert out["nearest"] is None and out["nearest_at_edge"] is False


def test_rule_4_the_next_best_setting_needs_a_known_nearness():
    # a setting whose nearness is unknown (a number missing or not finite) is never the next-best one;
    # without a known nearness on the base grid there is no direction to extend in
    arms = failing_cap_arms({(3.0, 10.0): ([0, 0], [0.02, NAN])})
    out = choose_cap(arms)
    assert out["nearest"] is arm_at(arms, 0.3, 100.0)     # the tie of every other setting (10, 0.0)
    for a in arms:
        a["frac_over"] = None
    out = choose_cap(arms)
    assert out["nearest"] is None and out["extend"] == [] and out["final"] is True and out["chosen"] is None
    # a setting without objective has not delivered: it neither points the way nor is the next-best one
    arms = failing_cap_arms({(3.0, 10.0): ([0, 0], [0.02, 0.0])})
    arm_at(arms, 3.0, 10.0)["objective"] = NAN
    out = choose_cap(arms)
    assert settings(out["missing"]) == {(3.0, 10.0)} and out["final"] is False
    assert out["nearest"] is arm_at(arms, 0.3, 100.0)


def test_rule_4_a_held_setting_needs_no_nearness():
    # "If some arm of the base grid holds, everything is as today": the extension follows the choice
    arms = cap_arms({(0.3, 10.0): 0.1})
    arm_at(arms, 3.0, 10.0).update(n_dense=[0, 0], frac_over=[0.02, 0.0])
    with_nearness, without = choose_cap(arms), gates.choose_setting(arms, holds=gates.cap_holds)
    assert with_nearness == without
    assert settings(with_nearness["extend"]) == {(0.1, 1.0), (0.1, 10.0), (0.1, 100.0)}
    assert with_nearness["nearest"] is None and with_nearness["nearest_at_edge"] is False


# =========================================================================== rule 4: a setting that did not run
@pytest.mark.parametrize("record", [{"diverged": DIVERGED}, {"not_trained": NOT_TRAINED}])
def test_rule_4_a_setting_that_did_not_run_has_delivered_and_does_not_hold(record):
    # "Divergiert eine Einstellung oder wird sie wegen einer Divergenz nicht trainiert, hat sie geliefert:
    # Ihr Deckel oder ihre Budget-Parität hält nicht, und ihr Trainingsziel zählt nicht."
    arms = cap_arms({(1.0, 10.0): 1.0})
    arm_at(arms, 3.0, 100.0).update(objective=NAN, **record)
    out = gates.choose_setting(arms, holds=gates.cap_holds)
    assert out["missing"] == [] and out["final"] is True and out["extend"] == []
    assert setting(out["chosen"]) == (1.0, 10.0) and out["eligible"] == 8
    # its numbers do not count, also when they are finite: the smallest objective, numbers that would hold,
    # on an edge -- not chosen, and its edge asks for no extension
    for make, holds in ((cap_arms, gates.cap_holds), (budget_arms, gates.parity_holds)):
        arms = make({(1.0, 10.0): 1.0, (1.0, 1.0): 0.5})
        arm_at(arms, 1.0, 1.0).update(record)
        assert holds(arm_at(arms, 1.0, 1.0)) is False
        out = gates.choose_setting(arms, holds=holds)
        assert setting(out["chosen"]) == (1.0, 10.0) and out["final"] is True and out["extend"] == []
    # the linear control (no criterion): the setting that did not run is not chosen either
    lin = lin_arms({0.3: 0.5, 1.0: 0.1, 3.0: 0.4})
    arm_at(lin, 1.0).update(record)
    out = gates.choose_setting(lin)
    assert setting(out["chosen"]) == (3.0, None) and out["final"] is False      # 3 lies on the edge
    # a missing or non-finite objective WITHOUT that record has not delivered
    arms = cap_arms({(1.0, 10.0): 1.0})
    arm_at(arms, 3.0, 100.0)["objective"] = NAN
    out = gates.choose_setting(arms, holds=gates.cap_holds)
    assert settings(out["missing"]) == {(3.0, 100.0)} and out["final"] is False


def test_rule_4_a_diverged_setting_is_never_the_next_best_one():
    # (1, 10) carries numbers that would hold and the smallest objective, but it diverged
    arms = failing_cap_arms({(3.0, 10.0): ([0, 0], [0.02, 0.0]), (1.0, 10.0): ([0, 0], [0.0, 0.0])})
    arm_at(arms, 1.0, 10.0).update(objective=0.1, diverged=dict(DIVERGED))
    out = choose_cap(arms)
    assert out["chosen"] is None and out["nearest"] is arm_at(arms, 3.0, 10.0)
    assert settings(out["extend"]) == {(10.0, 1.0), (10.0, 10.0), (10.0, 100.0)}
    # every setting of the grid diverged: delivered, final, nothing chosen and nothing next-best
    for a in arms:
        a.update(objective=NAN, diverged=dict(DIVERGED))
    out = choose_cap(arms)
    assert out["missing"] == [] and out["final"] is True and out["extend"] == []
    assert out["chosen"] is None and out["nearest"] is None and out["eligible"] == 0
    out = gates.choose_setting([{**a, "diverged": DIVERGED} for a in lin_arms({0.3: NAN, 1.0: NAN, 3.0: NAN})])
    assert out["final"] is True and out["chosen"] is None and out["missing"] == []


def test_rule_4_a_diverged_setting_completes_the_extension_and_stays_part_of_the_grid():
    # the choice (0.3, 10) asks for the column of 0.1; (0.1, 100) of it diverged: the grid is extended
    column = {(0.1, 1.0), (0.1, 10.0), (0.1, 100.0)}
    arms = _extended(cap_arms, {(0.3, 10.0): 0.5}, column)
    arm_at(arms, 0.1, 100.0).update(objective=NAN, diverged=dict(DIVERGED))
    out = gates.choose_setting(arms, holds=gates.cap_holds)
    assert setting(out["chosen"]) == (0.3, 10.0) and out["final"] is True and out["extend"] == []
    assert out["eligible"] == 11 and out["at_edge"] is False
    # without the record of the divergence, the NaN objective has not delivered: the extension misses it
    del arm_at(arms, 0.1, 100.0)["diverged"]
    out = gates.choose_setting(arms, holds=gates.cap_holds)
    assert out["final"] is False and settings(out["extend"]) == {(0.1, 100.0)}
    # every arm of the factor 3 diverged: the grid still reaches 3, so the choice at 1 is not on its edge
    arms = cap_arms({(1.0, 10.0): 0.5})
    for coef in COEFS:
        arm_at(arms, 3.0, coef).update(objective=NAN, diverged=dict(DIVERGED))
    out = gates.choose_setting(arms, holds=gates.cap_holds)
    assert setting(out["chosen"]) == (1.0, 10.0) and out["final"] is True and out["at_edge"] is False


def test_choose_setting_reports_nearest_in_every_result():
    for out in (gates.choose_setting(cap_arms(), holds=gates.cap_holds), choose_cap(cap_arms()),
                gates.choose_setting(lin_arms({0.3: 1.0, 1.0: 0.5, 3.0: 2.0})), choose_cap(failing_cap_arms())):
        assert {"chosen", "nearest", "nearest_at_edge", "extend", "missing", "final", "at_edge", "eligible",
                "outside_grid"} <= set(out)


@pytest.mark.parametrize("family", ["cap", "alt_cap"])
def test_choose_family_chooses_a_cap_family_by_rules_1_and_4_with_the_nearness(family):
    # The cap holds nowhere on the base grid; (3, 10) misses it least, on the edge: the column of the factor 10 is
    # the extension, and the cap holds at (10, 10) there.  The family's rule chooses (10, 10), final.
    column = [(10.0, 1.0), (10.0, 10.0), (10.0, 100.0)]
    arms = failing_cap_arms({(3.0, 10.0): ([0, 0], [0.02, 0.0])}) + [
        _arm(lr, c, [0, 0], [0.0, 0.0] if (lr, c) == (10.0, 10.0) else [0.5, 0.0]) for lr, c in column]
    out = gates.choose_family(family, arms)
    assert out == choose_cap(arms)
    assert setting(out["chosen"]) == (10.0, 10.0) and out["final"] is True and out["outside_grid"] == []
    # without the nearness of rule 4 (the rule of the budget families) the column is no extension: it lies
    # outside the grid, takes no part, and nothing is chosen -- a recomputation must use the family's rule
    plain = gates.choose_setting(arms, holds=gates.cap_holds)
    assert plain["chosen"] is None and plain["nearest"] is None and settings(plain["outside_grid"]) == set(column)
    # the cap holds nowhere, also in the column: the next-best setting over the extended grid
    arms[-2]["frac_over"] = [0.015, 0.0]
    out = gates.choose_family(family, arms)
    assert out["chosen"] is None and out["final"] is True and setting(out["nearest"]) == (10.0, 10.0)


@pytest.mark.parametrize("family", ["budget", "alt_budget"])
def test_choose_family_chooses_a_budget_family_by_rule_2_without_a_fallback_extension(family):
    arms = budget_arms({(1.0, 10.0): 0.4, (0.3, 10.0): 0.5})
    arm_at(arms, 1.0, 10.0)["active_ratio_stream"] = [0.94, 1.0]      # the best, but uses less than 95 % of its budget
    assert gates.choose_family(family, arms) == gates.choose_setting(arms, holds=gates.parity_holds)
    assert setting(gates.choose_family(family, arms)["chosen"]) == (0.3, 10.0)
    for a in arms:
        a["head_ratio_max"] = [1.5, 1.0]                                 # parity holds nowhere: no extension
    out = gates.choose_family(family, arms)
    assert out["chosen"] is None and out["nearest"] is None and out["extend"] == [] and out["final"] is True


def test_choose_family_chooses_the_linear_control_by_its_objective_and_knows_no_other_family():
    out = gates.choose_family("linear", lin_arms({0.3: 0.5, 1.0: 0.2, 3.0: 0.9}))
    assert setting(out["chosen"]) == (1.0, None) and out["final"] is True
    assert gates.PILOT_FAMILIES == ("cap", "budget", "linear", "alt_cap", "alt_budget")
    for family in ("path", "capacity", "linear_full", "Deckel"):
        with pytest.raises(ValueError, match=rf"unknown family '{family}'"):
            gates.choose_family(family, cap_arms())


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


# =========================================================================== rule 5: the 5 % pair
NO_ALT_CAP = "Bei keiner Einstellung hält der Deckel 5 %."
NO_ALT_BUDGET = "Bei keiner Einstellung hält das Budget 5 %."


def test_rule_5_the_5_percent_cap_and_its_budget_have_their_own_blockers():
    # "Das Hauptraster startet nicht ohne Rückfrage, wenn bei keiner Einstellung der Deckel (7 % oder 5 %) oder
    # das Budget hält"; "Hält bei 5 % keine Einstellung, startet das Hauptraster nicht ohne Rückfrage (Regel 5)."
    cap, budget = _choices()
    no_cap = choose_cap(failing_cap_arms({(1.0, 10.0): ([0, 0], [0.02, 0.0])}))     # next-best inside: final
    arms = budget_arms()
    for a in arms:
        a["head_ratio_max"] = [1.5, 1.0]
    no_budget = gates.choose_setting(arms, holds=gates.parity_holds)
    assert no_cap["final"] and no_budget["final"] and no_cap["chosen"] is None and no_budget["chosen"] is None
    args = (0.9, 1.0, CAP_KL, LIN_OK)
    assert gates.pilot_gate(cap, budget, *args, alt_cap_choice=cap, alt_budget_choice=budget) == \
        {"blockers": [], "pending": [], "needs_full_lin": False, "clear": True}
    out = gates.pilot_gate(cap, budget, *args, alt_cap_choice=no_cap, alt_budget_choice=budget)
    assert out["blockers"] == [NO_ALT_CAP] and out["pending"] == [] and out["clear"] is False
    out = gates.pilot_gate(cap, budget, *args, alt_cap_choice=cap, alt_budget_choice=no_budget)
    assert out["blockers"] == [NO_ALT_BUDGET] and out["clear"] is False
    # every family on its own, in the order 7 % cap, its budget, 5 % cap, its budget
    out = gates.pilot_gate(no_cap, no_budget, *args, alt_cap_choice=no_cap, alt_budget_choice=no_budget)
    assert out["blockers"] == ["Bei keiner Einstellung hält der Deckel.", "Bei keiner Einstellung hält das Budget.",
                               NO_ALT_CAP, NO_ALT_BUDGET]
    # without the 5 % pair (the calibration, a design without it) nothing of it is checked
    assert gates.pilot_gate(cap, budget, *args) == gates.pilot_gate(cap, budget, *args, alt_cap_choice=None,
                                                                    alt_budget_choice=None)


def test_rule_4_the_5_percent_grids_are_pending_until_they_have_delivered_and_are_extended():
    cap, budget = _choices()
    args = (0.9, 1.0, CAP_KL, LIN_OK)
    one_missing = gates.choose_setting([a for a in cap_arms({(1.0, 10.0): 0.5}) if setting(a) != (3.0, 100.0)],
                                       holds=gates.cap_holds)
    to_extend = gates.choose_setting(budget_arms({(0.3, 10.0): 0.5}), holds=gates.parity_holds)
    assert one_missing["final"] is False and to_extend["final"] is False and to_extend["extend"]
    out = gates.pilot_gate(cap, budget, *args, alt_cap_choice=one_missing, alt_budget_choice=to_extend)
    assert out["pending"] == ["Raster unvollständig (der Deckel 5 %): 1 Einstellung(en) ohne Ergebnis",
                              "Raster erweitern (das Budget 5 %)"]
    assert out["blockers"] == [] and out["clear"] is False
    # the fallback extension of the 5 % cap (no setting holds yet) is pending too, not a blocker
    towards = choose_cap(failing_cap_arms({(3.0, 10.0): ([0, 0], [0.02, 0.0])}))
    out = gates.pilot_gate(cap, budget, *args, alt_cap_choice=towards, alt_budget_choice=budget)
    assert out["pending"] == ["Raster erweitern (der Deckel 5 %)"] and out["blockers"] == []


# =========================================================================== rules 5 and 6: arms that diverged
@pytest.mark.parametrize("role, line", [
    ("path", "Der Pfad-Arm ist divergiert."),
    ("capacity", "Die Kapazitätskontrolle ist divergiert."),
])
def test_rule_5_a_diverged_path_arm_or_capacity_control_is_a_blocker(role, line):
    # its objective will never come (a diverged arm is not trained again, section 12), so rule 5 cannot
    # be checked: a decision instead of an item that stays pending for ever
    cap, budget = _choices()
    path, capacity = (NAN, 1.0) if role == "path" else (0.9, NAN)
    assert gates.pilot_gate(cap, budget, path, capacity, CAP_KL, LIN_OK)["pending"] == [
        f"Trainingsziel {'des Pfad-Arms' if role == 'path' else 'der Kapazitätskontrolle'} fehlt"]
    out = gates.pilot_gate(cap, budget, path, capacity, CAP_KL, LIN_OK, diverged=[role])
    assert out == {"blockers": [line], "pending": [], "needs_full_lin": False, "clear": False}


def test_rule_6_a_diverged_full_linear_run_is_a_blocker():
    # "Verfehlt auch er die Schwelle (gegen denselben Deckel-Arm des Piloten) oder divergiert er, startet das
    # Hauptraster nicht ohne Rückfrage."
    cap, budget = _choices()
    short = {"KA": 0.3, "KN": 0.01}                 # misses 10 %: the full run is asked for
    assert gates.pilot_gate(cap, budget, 0.9, 1.0, CAP_KL, short)["pending"] == ["voller LIN-Lauf mit einem Seed"]
    out = gates.pilot_gate(cap, budget, 0.9, 1.0, CAP_KL, short, None, diverged=["linear_full"])
    assert out == {"blockers": ["Der volle LIN-Lauf ist divergiert."], "pending": [], "needs_full_lin": True,
                   "clear": False}
    # the short run reaches the threshold: no full run, its divergence is not asked about
    assert gates.pilot_gate(cap, budget, 0.9, 1.0, CAP_KL, LIN_OK, diverged=["linear_full"])["clear"] is True


def test_rule_6_linear_control_diverged_at_every_factor_is_a_blocker():
    # rule 6 needs the chosen LIN arm; when LIN diverged at every factor there is none, and the rule is not
    # silently skipped
    cap, budget = _choices()
    out = gates.pilot_gate(cap, budget, 0.9, 1.0, CAP_KL, None, diverged=["linear"])
    assert out == {"blockers": ["LIN ist bei jedem Lernraten-Faktor divergiert."], "pending": [],
                   "needs_full_lin": False, "clear": False}
    with pytest.raises(ValueError, match=r"unknown diverged roles \['cap'\]"):
        gates.pilot_gate(cap, budget, 0.9, 1.0, CAP_KL, LIN_OK, diverged=["cap"])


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


def test_value_outside_a_factor_10_is_outside_a_factor_3_too():
    out = calibration(KA=3.0)
    assert out["passed"] is False and out["outside_factor3"] is True


# =========================================================================== calibration and its pilot
NEXT_BEST_MISSING = "Kalibrierungslauf mit der nächstbesten Einstellung fehlt"


def _calibration_pilots() -> dict:
    """Final choices of the calibration's own pilot (rules 1 and 4): ``held`` (the cap holds at the
    centre), ``none_held`` (it holds nowhere; the next-best setting lies inside, so the choice is
    final without an extension), ``pending`` (one setting has not delivered)."""
    held = choose_cap(cap_arms({(1.0, 10.0): 1.0}))
    none_held = choose_cap(failing_cap_arms({(1.0, 10.0): ([0, 0], [0.02, 0.0])}))
    pending = choose_cap([a for a in cap_arms({(1.0, 10.0): 1.0}) if setting(a) != (3.0, 100.0)])
    assert held["final"] and setting(held["chosen"]) == (1.0, 10.0)
    assert none_held["final"] and none_held["chosen"] is None and setting(none_held["nearest"]) == (1.0, 10.0)
    assert pending["final"] is False
    return {"held": held, "none_held": none_held, "pending": pending}


GOOD = {**SOURCE, "cap_holds": True, "KN_mean_ablation": 1.0, "KA_uniform": 50.0}


def test_calibration_whether_the_cap_held_in_its_pilot_is_reported_and_does_not_decide():
    # "Hält der Deckel im Pilot der Kalibrierung bei keiner Einstellung (nach der Erweiterung), läuft Arm 1
    # trotzdem, mit der nächstbesten Einstellung"; "Der Anteil der Neuronen über dem 1,15-Fachen des Deckels
    # und ob der Deckel im Pilot gehalten hat, werden berichtet und entscheiden nicht"
    pilots = _calibration_pilots()
    for name, held in (("held", True), ("none_held", False)):
        out = gates.calibration_check(GOOD, pilots[name])
        assert out["passed"] is True and out["pending"] == [] and out["pilot_cap_held"] is held, name
        assert "pilot_cap_held" not in out["checks"]
        assert out["checks"] == {"KN": True, "KA": True, "n80": True, "cancellation": True, "cap_holds": True,
                                 "scale": True}
        failed = gates.calibration_check({**GOOD, "KN": 0.1}, pilots[name])
        assert failed["passed"] is False and failed["pilot_cap_held"] is held, name
    # without the pilot's choice it is not known
    assert gates.calibration_check(GOOD)["pilot_cap_held"] is None


def test_calibration_without_its_run_is_pending():
    # "Solange die Wahl dieses Piloten nach Regel 4 nicht endgültig ist oder der Lauf von Arm 1 fehlt, steht
    # die Kalibrierung aus": no values with a final choice is pending, not failed -- with the next-best
    # setting (none held) as with the chosen one
    pilots = _calibration_pilots()
    out = gates.calibration_check(None, pilots["none_held"])
    assert (out["passed"], out["outside_factor3"], out["pending"], out["checks"]) == (
        None, None, [NEXT_BEST_MISSING], {})
    assert out["pilot_cap_held"] is False
    out = gates.calibration_check(None, pilots["held"])
    assert (out["passed"], out["pending"], out["pilot_cap_held"]) == (
        None, ["Kalibrierungslauf mit der gewählten Einstellung fehlt"], True)
    # while the pilot's choice is not final, the calibration is pending for that reason, whatever the values
    for values in (None, GOOD):
        out = gates.calibration_check(values, pilots["pending"])
        assert out["passed"] is None and out["pilot_cap_held"] is None
        assert out["pending"] == ["Pilot der Kalibrierung unvollständig: 1 Einstellung(en) ohne Ergebnis"]
    # a next-best setting whose extension has not run yet: pending, the extension named
    towards = choose_cap(failing_cap_arms({(3.0, 10.0): ([0, 0], [0.02, 0.0])}))
    out = gates.calibration_check(GOOD, towards)
    assert out["passed"] is None
    assert out["pending"] == ["Raster des Piloten der Kalibrierung erweitern: 3 Einstellung(en)"]
    # without the pilot's choice, values that are missing fail their checks (section 4, "Fehlende Werte")
    out = gates.calibration_check(None)
    assert out["passed"] is False and out["pending"] == [] and out["pilot_cap_held"] is None


@pytest.mark.parametrize("pilot", ["held", "none_held"])
def test_calibration_with_a_run_whose_values_are_missing_has_failed_not_pending(pilot):
    # Only a missing run of Arm 1 (values None) leaves the calibration pending; values that are missing from a
    # run -- an empty dict, as a caller passes for a calibration that cannot be checked (no cap arm, not exactly
    # one seed) -- fail their checks (section 4, "Fehlende Werte"), and the calibration is missed.  Whether a
    # value lies outside a factor 3 is then unknown (None, W3e B.3; it used to be False, "no value outside"):
    # section 7, "Lässt sich sein Auslöser nicht prüfen, weil ein Wert fehlt, ..., nennt der Bericht ihn als
    # ungeprüft"
    choice = _calibration_pilots()[pilot]
    out = gates.calibration_check({}, choice)
    assert (out["passed"], out["outside_factor3"], out["outside_factor3_values"], out["pending"]) == (
        False, None, [], [])
    assert out["checks"] == dict.fromkeys(("KN", "KA", "n80", "cancellation", "cap_holds", "scale"), False)
    assert out["missing"] == ["KN", "KA", "n80", "cancellation", "KN_mean_ablation", "KA_uniform"]
    assert out["pilot_cap_held"] is (pilot == "held")
    # one value missing from a run: that check fails, the others stand; the known values lie inside a factor 3,
    # so whether one lies outside is unknown
    out = gates.calibration_check({k: v for k, v in GOOD.items() if k != "n80"}, choice)
    assert out["passed"] is False and out["pending"] == [] and out["missing"] == ["n80"]
    assert [k for k, ok in out["checks"].items() if not ok] == ["n80"]
    assert (out["outside_factor3"], out["outside_factor3_values"]) == (None, [])


@pytest.mark.parametrize("values, outside, named", [
    # every value it compares is known: a yes or no, as before
    (GOOD, False, []),
    ({**GOOD, "KN": 0.0062 * 3.1}, True, ["KN"]),
    # a value it compares is missing (absent, None, not finite, not one number) and no known one is outside:
    # unknown
    ({k: v for k, v in GOOD.items() if k != "KN"}, None, []),
    ({**GOOD, "KA": None}, None, []),
    ({**GOOD, "n80": float("nan")}, None, []),
    ({**GOOD, "cancellation": [1.6, 1.7]}, None, []),
    ({k: v for k, v in GOOD.items() if k not in ("KN", "KA", "n80", "cancellation")}, None, []),
    # a known value outside stays True whatever is missing
    ({**{k: v for k, v in GOOD.items() if k != "n80"}, "KA": 0.2 * 3.1}, True, ["KA"]),
    ({"cancellation": 5.5}, True, ["cancellation"]),
    # a missing value that is not compared with a factor 3 (the scale, the cap) leaves it known
    ({k: v for k, v in GOOD.items() if k not in ("KN_mean_ablation", "KA_uniform", "cap_holds")}, False, []),
])
def test_calibration_factor_3_is_unknown_while_a_value_is_missing(values, outside, named):
    # W3e B.3: "outside_factor3 is None (unknown) when a value is missing and no known value lies outside a
    # factor 3; True stays True; with all values known it stays a bool" -- the values compared with a factor 3
    # of the source (KN, KA, n80, cancellation)
    for choice in (None, *_calibration_pilots().values()):
        if choice is not None and choice.get("final") is not True:
            continue                                       # pending: no value is checked
        out = gates.calibration_check(values, choice)
        assert out["outside_factor3"] is outside and out["outside_factor3_values"] == named, (values, choice)
        # a missing value fails its check: never passed with the factor 3 unknown
        assert out["passed"] is False or outside is not None


# =========================================================================== calibration: its pilot gave no setting
NO_SETTING = ("Im Pilot der Kalibrierung hat keine Einstellung ein Trainingsziel mit bekanntem Abstand geliefert "
              "(Regel 4): Arm 1 kann nicht laufen.")


def _no_setting_pilots() -> dict:
    """Final choices of the calibration's own pilot with neither a chosen nor a next-best setting:
    every setting of the grid diverged, every one was not trained, every one delivered an objective
    but no known nearness to holding the cap (a share over the cap is not finite), and a mix of
    diverged settings and settings without a known nearness."""
    diverged, not_trained, unknown, mixed = cap_arms(), cap_arms(), cap_arms(), cap_arms()
    for a in diverged:
        a.update(objective=NAN, diverged=dict(DIVERGED))
    for a in not_trained:
        a.update(objective=NAN, not_trained=dict(NOT_TRAINED))
    for a in unknown:
        a.update(n_dense=[5, 5], frac_over=[0.0, NAN])
    for i, a in enumerate(mixed):
        a.update(**({"objective": NAN, "diverged": dict(DIVERGED)} if i % 2 else {"n_dense": None}))
    out = {"diverged": choose_cap(diverged), "not_trained": choose_cap(not_trained), "unknown": choose_cap(unknown),
           "mixed": choose_cap(mixed)}
    for name, choice in out.items():
        assert (choice["final"], choice["chosen"], choice["nearest"], choice["missing"], choice["extend"]) == (
            True, None, None, [], []), name
    return out


@pytest.mark.parametrize("pilot", ["diverged", "not_trained", "unknown", "mixed"])
def test_calibration_whose_pilot_delivered_no_setting_has_failed(pilot):
    # "Gibt es nach Regel 4 weder eine gewählte noch eine nächstbeste Einstellung (etwa weil jede divergiert
    # ist), kann Arm 1 nicht laufen, und die Kalibrierung ist verfehlt" (W3c G.1; it used to stay pending:
    # "Kalibrierungslauf mit der nächstbesten Einstellung fehlt"): failed, not pending, with the reason --
    # whatever values a run of Arm 1 would bring, none (a run that exists anyway is not the calibration's).
    # No value was checked, so whether one lies outside a factor 3 is unknown (None; section 7: a caveat whose
    # trigger cannot be checked is named as unchecked), not "no value outside" (False)
    choice = _no_setting_pilots()[pilot]
    want = {"passed": False, "outside_factor3": None, "outside_factor3_values": [], "checks": {},
            "reference": dict(gates.TABLE7), "values": {}, "missing": [], "pending": [], "pilot_cap_held": False,
            "problems": [NO_SETTING]}
    assert gates.NO_CALIBRATION_SETTING == NO_SETTING
    for values in (None, GOOD, {}, {**GOOD, "KN": 0.1}):
        assert gates.calibration_check(values, choice) == want
    assert gates.no_calibration_setting(choice) is True
    assert gates.failed_calibration([NO_SETTING], choice) == want


def test_calibration_every_other_state_of_its_pilot_is_unchanged_and_has_no_problem():
    # every other state keeps its result (pending while the choice is not final or the run is missing; the
    # checks once there are values; without the pilot's choice the values alone), and has no problem of its own
    pilots = _calibration_pilots()
    cases = [(GOOD, pilots["held"], True, [], True), (GOOD, pilots["none_held"], True, [], False),
             ({**GOOD, "KN": 0.1}, pilots["none_held"], False, [], False),
             (None, pilots["none_held"], None, [NEXT_BEST_MISSING], False),
             (None, pilots["held"], None, ["Kalibrierungslauf mit der gewählten Einstellung fehlt"], True),
             (GOOD, pilots["pending"], None, ["Pilot der Kalibrierung unvollständig: 1 Einstellung(en) ohne Ergebnis"],
              None),
             (GOOD, None, True, [], None), (None, None, False, [], None)]
    for values, choice, passed, pending, held in cases:
        out = gates.calibration_check(values, choice)
        assert (out["passed"], out["pending"], out["pilot_cap_held"], out["problems"]) == (passed, pending, held, []), \
            (values, choice and choice.get("final"))
        assert gates.no_calibration_setting(choice) is False


def test_the_predicates_of_a_calibration_pilot_by_hand():
    # no_calibration_setting: final, and neither chosen nor next-best; pilot_cap_held: whether a setting held,
    # once the choice is final
    chosen, nearest = {"lr_factor": 1.0, "coef": 10.0}, {"lr_factor": 3.0, "coef": 10.0}
    for choice, none, held in ((None, False, None), ({"final": False, "chosen": None, "nearest": None}, False, None),
                               ({"final": True, "chosen": chosen, "nearest": None}, False, True),
                               ({"final": True, "chosen": None, "nearest": nearest}, False, False),
                               ({"final": True, "chosen": None, "nearest": None}, True, False)):
        assert gates.no_calibration_setting(choice) is none and gates.pilot_cap_held(choice) is held, choice
    # the failed result without the pilot's choice: nothing known about the pilot, the reasons as given, and no
    # value checked, so whether one lies outside a factor 3 is unknown
    out = gates.failed_calibration(["a.", "b."])
    assert (out["passed"], out["pending"], out["checks"], out["pilot_cap_held"], out["problems"]) == (
        False, [], {}, None, ["a.", "b."])
    assert (out["outside_factor3"], out["outside_factor3_values"], out["values"], out["missing"]) == (None, [], {}, [])
