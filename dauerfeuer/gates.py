"""The two gates before the main grid: the pilot's choice of settings and the calibration check.

Literal implementation of ``docs/praeregistrierung.md``, section 10, as pure functions over plain
numbers.  Where code and text disagree, the text holds.

Numbers may come as Python or numpy scalars, lists or arrays; yes/no values as Python or numpy
booleans.  A number that is missing, empty or not finite is unknown (section 4, "Fehlende
Werte"): a criterion that needs it does not hold, a setting whose objective is unknown has not
delivered its result, and a measurement that is unknown is still pending; it never counts as a
value above or below a limit.

The pilot trains short arms on a grid of settings (learning-rate factor x hinge coefficient):

    stage 1   one arm with the per-neuron cap per setting, plus the linear arm at every
              learning-rate factor                                   -> rules 1, 3 and 4
    stage 2   one budget arm per setting, all with the budget of the cap arm chosen in stage 1,
              plus one path arm and one capacity control at the chosen setting
                                                                      -> rules 2, 4 and 5
              (rule 2: budget parity, and the budget used: at least 95 % of the cap arm's
              active neurons per token on each side)
    then      the chosen cap arm and the chosen linear arm are measured on the evaluation
              documents                                               -> rule 6
"""

from __future__ import annotations

import math

import numpy as np

MEASURES = ("KA", "KN")
GRID_LR = (0.3, 1.0, 3.0)
GRID_COEF = (1.0, 10.0, 100.0)
EXTEND_LR = {0.3: 0.1, 3.0: 10.0}          # edge of the base grid -> the value added in that direction
EXTEND_COEF = {1.0: 0.1, 100.0: 1000.0}

CAP_FRAC_OVER = 0.01          # at most 1 % of the neurons above 1.15 x cap on the held-out stream
ACTIVE_RATIO_STREAM = 1.02    # budget arm: at most 102 % of the cap arm's active neurons per token, per side
ACTIVE_RATIO_STREAM_MIN = 0.95  # ... and at least 95 % of them: it uses its budget (as in E2, endpoints.BUDGET_USED)
HEAD_RATIO = 1.10             # budget arm: at most 110 % of its budget per head and side
OBJECTIVE_SLACK = 1.05        # path arm / capacity control: at most 5 % above the cap arm's objective
LINEAR_REL = 0.10             # the linear arm reaches at most 10 % of the cap arm's KL

TABLE7 = {"KN": 0.0062, "KA": 0.200, "n80": 322.0, "cancellation": 1.60}   # source, Table 7, "Ours (7% cap)"
CAL_FACTOR, CAL_NOTE_FACTOR = 10.0, 3.0
BOUND_REL_TOL = 1e-9    # a calibration value this close to a bound of its window counts as on the bound


def _values(x) -> np.ndarray | None:
    """``x`` (a number, a list or an array of numbers) as a float array; None if it is missing,
    empty, not numeric or holds a value that is not finite."""
    if x is None or isinstance(x, (str, bytes)):
        return None
    try:
        a = np.asarray(x, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    return a if a.size and np.isfinite(a).all() else None


def _number(x) -> float | None:
    """One finite number (a Python or numpy scalar, or an array with one element); else None."""
    a = _values(x)
    return None if a is None or a.size != 1 else float(a.reshape(()))


def _true(x) -> bool:
    """A yes that is a Python or numpy True (not 1, not "True")."""
    return isinstance(x, (bool, np.bool_)) and bool(x)


def _same(a: float, b: float) -> bool:
    return math.isclose(float(a), float(b), rel_tol=1e-9)


def cap_holds(arm: dict) -> bool:
    """Rule 1: no dense neuron and at most 1 % of the neurons above 1.15 times the cap, on the
    held-out stream.  ``n_dense`` and ``frac_over``: one number, one per side or one per head and
    side.  Holds only if both are known: present, not empty and finite (an unknown value never
    lets a criterion hold)."""
    n_dense, frac = _values(arm.get("n_dense")), _values(arm.get("frac_over"))
    return bool(n_dense is not None and frac is not None and np.all(n_dense == 0) and np.all(frac <= CAP_FRAC_OVER))


def parity_holds(arm: dict) -> bool:
    """Rule 2: the budget arm keeps budget parity against the chosen cap arm and uses its budget,
    on the held-out stream.  ``active_ratio_stream`` (active neurons per token of the budget arm
    over those of the cap arm, one number or one per side) lies in
    [``ACTIVE_RATIO_STREAM_MIN``, ``ACTIVE_RATIO_STREAM``] = [0.95, 1.02] everywhere, and
    ``head_ratio_max`` (the largest mean rate of a head over its budget, one number or one per
    side) is at most ``HEAD_RATIO`` = 1.10 everywhere.  Holds only if both are known (present,
    not empty, finite)."""
    stream, head = _values(arm.get("active_ratio_stream")), _values(arm.get("head_ratio_max"))
    return bool(stream is not None and head is not None
                and np.all(stream >= ACTIVE_RATIO_STREAM_MIN) and np.all(stream <= ACTIVE_RATIO_STREAM)
                and np.all(head <= HEAD_RATIO))


def _rank(a: dict) -> tuple:
    # ties are broken towards the smaller learning-rate factor, then the larger coefficient (rule 3)
    return _number(a.get("objective")), float(a["lr_factor"]), -float(a.get("coef", 0.0))


def _in_grid(x: float, grid) -> bool:
    return any(_same(x, g) for g in grid)


def _extension(new_lr: float | None, new_coef: float | None, with_coef: bool) -> list[dict]:
    """The settings of one extension of the base grid: the new column (learning-rate factor
    ``new_lr``), the new row (coefficient ``new_coef``), in a corner both with the new corner."""
    if not with_coef:
        return [{"lr_factor": new_lr}] if new_lr is not None else []
    out = [{"lr_factor": new_lr, "coef": c} for c in GRID_COEF] if new_lr is not None else []
    if new_coef is not None:
        out += [{"lr_factor": x, "coef": new_coef} for x in GRID_LR]
    if new_lr is not None and new_coef is not None:
        out.append({"lr_factor": new_lr, "coef": new_coef})
    return out


def _ran(arms: list[dict], s: dict) -> bool:
    """Has the setting ``s`` been trained with a known (finite) held-out objective?"""
    return any(_number(a.get("objective")) is not None and _same(a["lr_factor"], s["lr_factor"])
               and ("coef" not in s or _same(a["coef"], s["coef"])) for a in arms)


def _same_setting(a: dict, s: dict) -> bool:
    return (_same(a["lr_factor"], s["lr_factor"]) and ("coef" in a) == ("coef" in s)
            and ("coef" not in s or _same(a["coef"], s["coef"])))


def _base_grid(with_coef: bool) -> list[dict]:
    if with_coef:
        return [{"lr_factor": x, "coef": y} for x in GRID_LR for y in GRID_COEF]
    return [{"lr_factor": x} for x in GRID_LR]


def choose_setting(arms: list[dict], holds=None) -> dict:
    """The setting with the smallest held-out objective among those that hold (rules 1 to 3),
    and whether the grid has to be extended first (rule 4).

    ``arms``: one dict per trained arm with ``lr_factor``, ``objective`` and (unless it is the
    linear arm) ``coef``, plus whatever ``holds`` reads.  Returns

        chosen        the arm's dict, or None if no arm of the grid holds
        extend        settings of the planned extension still to train before the choice is
                      final: a list of ``{"lr_factor": x, "coef": y}`` (``coef`` missing for the
                      linear arm); empty if there is none or it has run
        missing       settings of the base grid without a result (no arm, or an objective that is
                      missing or not finite); the choice is not final until they have one
        final         True if ``chosen`` is the final choice
        at_edge       True if the choice lies on the edge of the grid it was chosen from (the
                      base grid, extended once it is)
        eligible      how many arms of that grid hold (with a known objective)
        outside_grid  settings that were trained but lie neither on the base grid nor in its
                      planned extension; they take no part in the choice

    The grid is extended ONCE, in the direction of the choice on the base grid (a column, a
    row, in a corner both with the new corner), and the rule is applied again on the base grid
    and that extension.  The grid counts as extended only when every setting of that extension
    has been trained; until then no choice is final, and ``extend`` lists the settings still
    missing.  Once extended, the choice is final wherever it lies.  Settings trained in another
    direction are not that extension: they neither complete it nor take part in the choice.  The
    same holds for the base grid itself: a choice among the settings that delivered is not final
    while another setting of the grid has no result (it could have the smallest objective, and it
    decides the direction of the extension)."""
    with_coef = any("coef" in a for a in arms)
    if with_coef and not all("coef" in a for a in arms):
        raise ValueError("choose_setting: arms with and without a hinge coefficient; the linear arm (rule 3) "
                         "is chosen on its own list")

    def on_base(a: dict) -> bool:
        return _in_grid(a["lr_factor"], GRID_LR) and (not with_coef or _in_grid(a["coef"], GRID_COEF))

    def holding(candidates: list[dict]) -> list[dict]:
        return [a for a in candidates if _number(a.get("objective")) is not None and (holds is None or holds(a))]

    missing = [s for s in _base_grid(with_coef) if not _ran(arms, s)]
    # the extension the choice on the base grid asks for (none if it is not on the edge)
    base_ok = holding([a for a in arms if on_base(a)])
    planned: list[dict] = []
    if base_ok:
        base_best = min(base_ok, key=_rank)
        new_lr = next((v for k, v in EXTEND_LR.items() if _same(base_best["lr_factor"], k)), None)
        new_coef = next((v for k, v in EXTEND_COEF.items() if _same(base_best["coef"], k)), None) if with_coef else None
        planned = _extension(new_lr, new_coef, with_coef)
    in_grid = [a for a in arms if on_base(a) or any(_same_setting(a, s) for s in planned)]
    still: list[dict] = []
    for s in planned:
        if not _ran(arms, s) and not any(_same_setting(t, s) for t in still):
            still.append(s)
    ok = holding(in_grid)
    outside = [{k: a[k] for k in ("lr_factor", "coef") if k in a} for a in arms
               if not any(a is b for b in in_grid)]
    out = {"chosen": None, "extend": still, "missing": missing, "final": not missing and not still, "at_edge": False,
           "eligible": len(ok), "outside_grid": outside}
    if not ok:
        return out
    best = min(ok, key=_rank)
    known = [a for a in in_grid if _number(a.get("objective")) is not None]
    lrs = sorted({float(a["lr_factor"]) for a in known})
    coefs = sorted({float(a["coef"]) for a in known}) if with_coef else []
    on_edge = (_same(best["lr_factor"], lrs[0]) or _same(best["lr_factor"], lrs[-1])
               or (with_coef and (_same(best["coef"], coefs[0]) or _same(best["coef"], coefs[-1]))))
    out.update(chosen=best, at_edge=bool(on_edge))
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
        missing = choice.get("missing") or []
        if missing:
            pending.append(f"Raster unvollständig ({name}): {len(missing)} Einstellung(en) ohne Ergebnis")
        if choice.get("extend") or (not choice.get("final", True) and not missing):
            pending.append(f"Raster erweitern ({name})")
        if choice.get("final", True) and choice.get("chosen") is None:
            blockers.append(f"Bei keiner Einstellung hält {name}.")
    cap = cap_choice.get("chosen")
    if cap is not None:
        cap_objective = _number(cap.get("objective"))
        if cap_objective is None:
            pending.append("Trainingsziel des Deckel-Arms fehlt")
        for name, obj in (("des Pfad-Arms", path_objective), ("der Kapazitätskontrolle", capacity_objective)):
            value = _number(obj)
            if value is None:                    # missing or not finite: still to come, never "above"
                pending.append(f"Trainingsziel {name} fehlt")
            elif cap_objective is not None and not value <= OBJECTIVE_SLACK * cap_objective:
                blockers.append(f"Das Trainingsziel {name} liegt mehr als 5 % über dem des Deckel-Arms.")

    def kl_of(d) -> dict | None:
        """{m: finite number} for both measures, or None if a value is missing or not finite."""
        got = {m: _number(d.get(m)) for m in MEASURES} if isinstance(d, dict) else None
        return None if got is None or any(v is None for v in got.values()) else got

    needs_full_lin = False
    cap_v, lin_v = kl_of(cap_kl), kl_of(lin_kl)
    if cap_v is None or lin_v is None:
        pending.append("Messung von Deckel-Arm und LIN auf den Auswertungsdokumenten fehlt")
    else:
        def reaches(kl: dict) -> bool:
            return all(kl[m] <= LINEAR_REL * cap_v[m] for m in MEASURES)
        if not reaches(lin_v):
            needs_full_lin = True
            full_v = kl_of(full_lin_kl)
            if full_lin_kl is None:
                pending.append("voller LIN-Lauf mit einem Seed")
            elif full_v is None:
                pending.append("Messung des vollen LIN-Laufs auf den Auswertungsdokumenten fehlt")
            elif not reaches(full_v):
                blockers.append("LIN erreicht auch im vollen Lauf nicht 10 % der KL des Deckel-Arms.")
    return {"blockers": blockers, "pending": pending, "needs_full_lin": needs_full_lin,
            "clear": not blockers and not pending}


def calibration_check(values: dict | None, pilot_choice: dict | None = None) -> dict:
    """The calibration run against Table 7 of the source (section 10).

    ``values``: ``KN``, ``KA`` (mean KL on the evaluation documents), ``n80`` and ``cancellation``
    (medians over strong links), ``cap_holds`` (bool, criterion of the measuring chain),
    ``KN_mean_ablation`` and ``KA_uniform`` (the scale).  Passed: both KL and n80 within a factor
    10 of the source, cancellation between 1.06 and 7.0 (its excess over 1 within a factor 10 of
    0.60), the cap holds, both KL below the scale.  ``outside_factor3``: some value is outside a
    factor 3 (cancellation: outside 1.2 to 2.8), which puts a caveat next to the verdict.

    ``pilot_choice``: the result of :func:`choose_setting` for the calibration's own pilot
    ("Gewählt wird nach den Regeln 1 und 4"; the calibration run uses "die gewählte
    Einstellung").  While the pilot's choice is not final (rule 4: a setting of the grid has not
    delivered, or the extension has not run), there is no chosen setting to calibrate with: the
    result is pending, ``passed`` and ``outside_factor3`` are None (the chain reads that as not
    passed), and ``pending`` lists what is missing.  "Hält der Deckel im Pilot bei keiner
    Einstellung, ist die Kalibrierung verfehlt": a final pilot without a chosen setting fails
    the calibration (then ``values`` may be missing).  Not checked when the pilot's choice is not
    given."""
    def within(x: float, ref: float, factor: float) -> bool:
        # a value on a bound is inside ("außerhalb eines Faktors"); compared with a relative
        # tolerance, so that rounding does not put it outside (cancellation 1.2 = 1 + 0.60 / 3)
        lo, hi = ref / factor, ref * factor
        return bool(math.isfinite(x) and (lo <= x or math.isclose(x, lo, rel_tol=BOUND_REL_TOL))
                    and (x <= hi or math.isclose(x, hi, rel_tol=BOUND_REL_TOL)))

    if pilot_choice is not None and pilot_choice.get("final") is not True:
        missing_settings = list(pilot_choice.get("missing") or [])
        extend = list(pilot_choice.get("extend") or [])
        pending = []
        if missing_settings:
            pending.append(f"Pilot der Kalibrierung unvollständig: {len(missing_settings)} Einstellung(en) ohne Ergebnis")
        if extend:
            pending.append(f"Raster des Piloten der Kalibrierung erweitern: {len(extend)} Einstellung(en)")
        if not pending:
            pending.append("Wahl im Pilot der Kalibrierung nicht endgültig")
        return {"passed": None, "outside_factor3": None, "outside_factor3_values": [], "checks": {},
                "reference": dict(TABLE7), "values": {}, "missing": [], "pending": pending}
    pilot_held = None if pilot_choice is None else pilot_choice.get("chosen") is not None
    if pilot_held is False and not values:
        return {"passed": False, "outside_factor3": False, "outside_factor3_values": [],
                "checks": {"pilot_cap_held": False}, "reference": dict(TABLE7), "values": {}, "missing": [],
                "pending": []}
    values = values if isinstance(values, dict) else {}
    # a value that is missing or not one finite number fails its check (section 4, "Fehlende
    # Werte": the calibration is a check of the measuring chain) and puts no caveat
    num = {k: _number(values.get(k)) for k in ("KN", "KA", "n80", "cancellation", "KN_mean_ablation", "KA_uniform")}
    missing = [k for k, v in num.items() if v is None]
    checks, outside3 = {}, []
    for key in ("KN", "KA", "n80"):
        x = num[key]
        checks[key] = x is not None and within(x, TABLE7[key], CAL_FACTOR)
        if x is not None and not within(x, TABLE7[key], CAL_NOTE_FACTOR):
            outside3.append(key)
    c, ref = num["cancellation"], TABLE7["cancellation"] - 1.0
    checks["cancellation"] = c is not None and within(c - 1.0, ref, CAL_FACTOR)
    if c is not None and not within(c - 1.0, ref, CAL_NOTE_FACTOR):
        outside3.append("cancellation")
    checks["cap_holds"] = _true(values.get("cap_holds"))
    checks["scale"] = bool(all(num[k] is not None for k in ("KN", "KA", "KN_mean_ablation", "KA_uniform"))
                           and num["KN"] < num["KN_mean_ablation"] and num["KA"] < num["KA_uniform"])
    if pilot_held is not None:
        checks["pilot_cap_held"] = pilot_held
    return {"passed": all(checks.values()), "outside_factor3": bool(outside3), "outside_factor3_values": outside3,
            "checks": checks, "reference": dict(TABLE7), "missing": missing, "pending": [],
            "values": {k: values.get(k) for k in ("KN", "KA", "n80", "cancellation", "cap_holds",
                                                  "KN_mean_ablation", "KA_uniform")}}
