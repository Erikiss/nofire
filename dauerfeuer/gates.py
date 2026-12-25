"""The two gates before the main grid: the pilot's choice of settings and the calibration check.

Literal implementation of ``docs/praeregistrierung.md``, section 10, as pure functions over plain
numbers.  Where code and text disagree, the text holds.

The pilot trains short arms on a grid of settings (learning-rate factor x hinge coefficient):

    stage 1   one arm with the per-neuron cap per setting, plus the linear arm at every
              learning-rate factor                                   -> rules 1, 3 and 4
    stage 2   one budget arm per setting, all with the budget of the cap arm chosen in stage 1,
              plus one path arm and one capacity control at the chosen setting
                                                                      -> rules 2, 4 and 5
    then      the chosen cap arm and the chosen linear arm are measured on the evaluation
              documents                                               -> rule 6
"""

from __future__ import annotations

import math

MEASURES = ("KA", "KN")
GRID_LR = (0.3, 1.0, 3.0)
GRID_COEF = (1.0, 10.0, 100.0)
EXTEND_LR = {0.3: 0.1, 3.0: 10.0}          # edge of the base grid -> the value added in that direction
EXTEND_COEF = {1.0: 0.1, 100.0: 1000.0}

CAP_FRAC_OVER = 0.01          # at most 1 % of the neurons above 1.15 x cap on the held-out stream
ACTIVE_RATIO_STREAM = 1.02    # budget arm: at most 102 % of the cap arm's active neurons per token, per side
HEAD_RATIO = 1.10             # budget arm: at most 110 % of its budget per head and side
OBJECTIVE_SLACK = 1.05        # path arm / capacity control: at most 5 % above the cap arm's objective
LINEAR_REL = 0.10             # the linear arm reaches at most 10 % of the cap arm's KL

TABLE7 = {"KN": 0.0062, "KA": 0.200, "n80": 322.0, "cancellation": 1.60}   # source, Table 7, "Ours (7% cap)"
CAL_FACTOR, CAL_NOTE_FACTOR = 10.0, 3.0


def _max(x) -> float:
    return float(max(x)) if isinstance(x, (list, tuple)) else float(x)


def _same(a: float, b: float) -> bool:
    return math.isclose(float(a), float(b), rel_tol=1e-9)


def cap_holds(arm: dict) -> bool:
    """Rule 1: no dense neuron and at most 1 % of the neurons above 1.15 times the cap, on the
    held-out stream.  ``n_dense`` and ``frac_over``: one number or one per side."""
    n_dense = arm["n_dense"]
    n_dense = sum(n_dense) if isinstance(n_dense, (list, tuple)) else n_dense
    return bool(n_dense == 0 and _max(arm["frac_over"]) <= CAP_FRAC_OVER)


def parity_holds(arm: dict) -> bool:
    """Rule 2: the two stream criteria of budget parity against the chosen cap arm."""
    return bool(_max(arm["active_ratio_stream"]) <= ACTIVE_RATIO_STREAM and _max(arm["head_ratio_max"]) <= HEAD_RATIO)


def choose_setting(arms: list[dict], holds=None) -> dict:
    """The setting with the smallest held-out objective among those that hold (rules 1 to 3),
    and whether the grid has to be extended first (rule 4).

    ``arms``: one dict per trained arm with ``lr_factor``, ``objective`` and (unless it is the
    linear arm) ``coef``, plus whatever ``holds`` reads.  Returns

        chosen     the arm's dict, or None if no arm holds
        extend     settings still to train before the choice is final: a list of
                   ``{"lr_factor": x, "coef": y}`` (``coef`` missing for the linear arm); empty
                   if the choice is final
        final      True if ``chosen`` is the final choice
        at_edge    True if the final choice lies on the edge of the (extended) grid
        eligible   how many arms hold

    The grid is extended ONCE: as soon as a value outside the base grid has been trained, the
    choice is final wherever it lies."""
    with_coef = any("coef" in a for a in arms)
    ok = [a for a in arms if math.isfinite(float(a["objective"])) and (holds is None or holds(a))]
    out = {"chosen": None, "extend": [], "final": True, "at_edge": False, "eligible": len(ok)}
    if not ok:
        return out
    # ties are broken towards the smaller learning-rate factor, then the larger coefficient
    best = min(ok, key=lambda a: (float(a["objective"]), float(a["lr_factor"]), -float(a.get("coef", 0.0))))
    lrs = sorted({float(a["lr_factor"]) for a in arms})
    coefs = sorted({float(a["coef"]) for a in arms}) if with_coef else []
    extended = (any(not any(_same(x, g) for g in GRID_LR) for x in lrs)
                or any(not any(_same(x, g) for g in GRID_COEF) for x in coefs))
    new_lr = next((v for k, v in EXTEND_LR.items() if _same(best["lr_factor"], k)), None)
    new_coef = next((v for k, v in EXTEND_COEF.items() if _same(best["coef"], k)), None) if with_coef else None
    on_edge = (_same(best["lr_factor"], lrs[0]) or _same(best["lr_factor"], lrs[-1])
               or (with_coef and (_same(best["coef"], coefs[0]) or _same(best["coef"], coefs[-1]))))
    out.update(chosen=best, at_edge=bool(on_edge))
    if extended or (new_lr is None and new_coef is None):
        return out
    if not with_coef:
        extend = [{"lr_factor": new_lr}]
    else:
        extend = [{"lr_factor": new_lr, "coef": c} for c in GRID_COEF] if new_lr is not None else []
        if new_coef is not None:
            extend += [{"lr_factor": x, "coef": new_coef} for x in GRID_LR]
        if new_lr is not None and new_coef is not None:
            extend.append({"lr_factor": new_lr, "coef": new_coef})
    out.update(extend=extend, final=False)
    return out


def pilot_gate(cap_choice: dict, budget_choice: dict, path_objective: float | None, capacity_objective: float | None,
               cap_kl: dict | None, lin_kl: dict | None, full_lin_kl: dict | None = None) -> dict:
    """Rules 5 and 6: what stands in the way of the main grid after the pilot.

    ``cap_choice`` / ``budget_choice``: results of :func:`choose_setting`; ``path_objective`` /
    ``capacity_objective``: held-out objectives of the two extra arms at the chosen cap setting;
    ``cap_kl`` / ``lin_kl``: ``{"KA": x, "KN": y}`` of the chosen cap arm and the chosen linear
    arm on the evaluation documents; ``full_lin_kl``: the same for a full linear run, once it
    exists.  ``blockers`` lists what needs Erik's decision; ``pending`` what still has to run."""
    blockers, pending = [], []
    for name, choice in (("der Deckel", cap_choice), ("das Budget", budget_choice)):
        if not choice.get("final", True):
            pending.append(f"Raster erweitern ({name})")
        elif choice.get("chosen") is None:
            blockers.append(f"Bei keiner Einstellung hält {name}.")
    cap = cap_choice.get("chosen")
    if cap is not None:
        limit = OBJECTIVE_SLACK * float(cap["objective"])
        for name, obj in (("des Pfad-Arms", path_objective), ("der Kapazitätskontrolle", capacity_objective)):
            if obj is None:
                pending.append(f"Trainingsziel {name} fehlt")
            elif not float(obj) <= limit:
                blockers.append(f"Das Trainingsziel {name} liegt mehr als 5 % über dem des Deckel-Arms.")
    needs_full_lin = False
    if cap_kl is None or lin_kl is None:
        pending.append("Messung von Deckel-Arm und LIN auf den Auswertungsdokumenten fehlt")
    else:
        def reaches(kl: dict) -> bool:
            return all(float(kl[m]) <= LINEAR_REL * float(cap_kl[m]) for m in MEASURES)
        if not reaches(lin_kl):
            needs_full_lin = True
            if full_lin_kl is None:
                pending.append("voller LIN-Lauf mit einem Seed")
            elif not reaches(full_lin_kl):
                blockers.append("LIN erreicht auch im vollen Lauf nicht 10 % der KL des Deckel-Arms.")
    return {"blockers": blockers, "pending": pending, "needs_full_lin": needs_full_lin,
            "clear": not blockers and not pending}


def calibration_check(values: dict) -> dict:
    """The calibration run against Table 7 of the source (section 10).

    ``values``: ``KN``, ``KA`` (mean KL on the evaluation documents), ``n80`` and ``cancellation``
    (medians over strong links), ``cap_holds`` (bool, criterion of the measuring chain),
    ``KN_mean_ablation`` and ``KA_uniform`` (the scale).  Passed: both KL and n80 within a factor
    10 of the source, cancellation between 1.06 and 7.0 (its excess over 1 within a factor 10 of
    0.60), the cap holds, both KL below the scale.  ``outside_factor3``: some value is outside a
    factor 3 (cancellation: outside 1.2 to 2.8), which puts a caveat next to the verdict."""
    def within(x: float, ref: float, factor: float) -> bool:
        return bool(math.isfinite(x) and ref / factor <= x <= ref * factor)

    checks, outside3 = {}, []
    for key in ("KN", "KA", "n80"):
        x = float(values[key])
        checks[key] = within(x, TABLE7[key], CAL_FACTOR)
        if not within(x, TABLE7[key], CAL_NOTE_FACTOR):
            outside3.append(key)
    excess, ref = float(values["cancellation"]) - 1.0, TABLE7["cancellation"] - 1.0
    checks["cancellation"] = within(excess, ref, CAL_FACTOR)
    if not within(excess, ref, CAL_NOTE_FACTOR):
        outside3.append("cancellation")
    checks["cap_holds"] = values.get("cap_holds") is True
    checks["scale"] = bool(float(values["KN"]) < float(values["KN_mean_ablation"])
                           and float(values["KA"]) < float(values["KA_uniform"]))
    return {"passed": all(checks.values()), "outside_factor3": bool(outside3), "outside_factor3_values": outside3,
            "checks": checks, "reference": dict(TABLE7), "values": {k: values.get(k) for k in
                                                                     ("KN", "KA", "n80", "cancellation", "cap_holds",
                                                                      "KN_mean_ablation", "KA_uniform")}}
