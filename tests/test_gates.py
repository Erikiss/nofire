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
