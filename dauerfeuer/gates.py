"""The two gates before the main grid: the pilot's choice of settings and the calibration check.

Literal implementation of ``docs/praeregistrierung.md``, section 10, as pure functions over plain
numbers.  Where code and text disagree, the text holds.

Numbers may come as Python or numpy scalars, lists or arrays; yes/no values as Python or numpy
booleans.  A number that is missing, empty or not finite is unknown (section 4, "Fehlende
Werte"): a criterion that needs it does not hold, a setting whose objective is unknown has not
delivered its result, and a measurement that is unknown is still pending; it never counts as a
value above or below a limit.  The one exception is an arm that did not run (section 10, rule 4:
"Divergiert eine Einstellung oder wird sie wegen einer Divergenz nicht trainiert, hat sie
geliefert: Ihr Deckel oder ihre Budget-Parität hält nicht, und ihr Trainingsziel zählt nicht"):
an arm dict with ``diverged`` or ``not_trained`` (truthy, as the pilot copies them from the arm's
``meta.json``) has delivered its setting, never holds, has no nearness and is never chosen,
whatever else it holds.

The pilot trains short arms on a grid of settings (learning-rate factor x hinge coefficient):

    stage 1   per setting one arm with the per-neuron cap and, when the design has the 5 % pair
              (``design.alt_cap``, ``design.alt_budget``), one with the 5 % cap; the linear arm
              at every learning-rate factor                          -> rules 1, 3 and 4
    stage 2   per setting one budget arm with the budget of the cap arm chosen in stage 1 and,
              with the 5 % pair, one with the budget of the 5 % cap arm chosen there; one path
              arm and one capacity control at the chosen setting      -> rules 2, 4 and 5
              (rule 2: budget parity, and the budget used: at least 95 % of the cap arm's
              active neurons per token on each side)
    then      the chosen cap arm and the chosen linear arm are measured on the evaluation
              documents                                               -> rule 6

Every family (cap, 5 % cap, the budget arms against each of the two, the linear arm) is chosen
and extended on its own (rule 4), each by its rule (:func:`choose_family`), the same in the pilot
and wherever its choice is recomputed from the arms of ``pilot_choice.json``.
"""

from __future__ import annotations

import math
from collections.abc import Collection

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

# The families of the pilot's grid (rules 1 to 4), in the order of the entries of pilot_choice.json.
PILOT_FAMILIES = ("cap", "budget", "linear", "alt_cap", "alt_budget")
# The families of the gate (rule 5) and the names its lines give them.
GATE_FAMILIES = {"cap": "der Deckel", "budget": "das Budget", "alt_cap": "der Deckel 5 %",
                 "alt_budget": "das Budget 5 %"}
# A single arm of the pilot that did not run (it diverged) -> the line of the gate: the number the
# rule needs from it will never come, so the main grid does not start without a decision.
DIVERGED_BLOCKERS = {
    "path": "Der Pfad-Arm ist divergiert.",
    "capacity": "Die Kapazitätskontrolle ist divergiert.",
    "linear": "LIN ist bei jedem Lernraten-Faktor divergiert.",
    "linear_full": "Der volle LIN-Lauf ist divergiert.",
}

TABLE7 = {"KN": 0.0062, "KA": 0.200, "n80": 322.0, "cancellation": 1.60}   # source, Table 7, "Ours (7% cap)"
CAL_FACTOR, CAL_NOTE_FACTOR = 10.0, 3.0
FACTOR3_VALUES = ("KN", "KA", "n80", "cancellation")    # the values compared with a factor 3 of the source
BOUND_REL_TOL = 1e-9    # a calibration value this close to a bound of its window counts as on the bound
# section 10, "Kalibrierung", with rule 4: why the calibration has failed when its pilot delivered no
# setting at all for Arm 1, neither a chosen nor a next-best one (:func:`no_calibration_setting`)
NO_CALIBRATION_SETTING = ("Im Pilot der Kalibrierung hat keine Einstellung ein Trainingsziel mit bekanntem Abstand "
                          "geliefert (Regel 4): Arm 1 kann nicht laufen.")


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


def did_not_run(arm: dict) -> bool:
    """Rule 4: the arm diverged or was not trained (``diverged`` or ``not_trained`` truthy).  Such
    a setting has delivered; it never holds and its objective does not count."""
    return bool(arm.get("diverged")) or bool(arm.get("not_trained"))


def _objective(arm: dict) -> float | None:
    """The held-out objective that counts: None if it is unknown or the arm did not run."""
    return None if did_not_run(arm) else _number(arm.get("objective"))


def _delivered(arm: dict) -> bool:
    """Rule 4: the arm has delivered its setting -- a known objective, or it did not run."""
    return did_not_run(arm) or _number(arm.get("objective")) is not None


def cap_holds(arm: dict) -> bool:
    """Rule 1: no dense neuron and at most 1 % of the neurons above 1.15 times the cap, on the
    held-out stream.  ``n_dense`` and ``frac_over``: one number, one per side or one per head and
    side.  Holds only if both are known: present, not empty and finite (an unknown value never
    lets a criterion hold), and never for an arm that did not run (rule 4)."""
    if did_not_run(arm):
        return False
    n_dense, frac = _values(arm.get("n_dense")), _values(arm.get("frac_over"))
    return bool(n_dense is not None and frac is not None and np.all(n_dense == 0) and np.all(frac <= CAP_FRAC_OVER))


def cap_nearness(arm: dict) -> tuple[float, float] | None:
    """Rule 4, how far a cap arm misses rule 1 ("die wenigsten dichten Neuronen, bei Gleichstand
    der kleinste größere der beiden Anteile über dem 1,15-Fachen des Deckels (Query, Key)"):
    ``(n_dense summed over all entries, the largest frac_over)``, smaller is nearer to holding.
    None if either is unknown (missing, empty, not finite) or the arm did not run."""
    if did_not_run(arm):
        return None
    n_dense, frac = _values(arm.get("n_dense")), _values(arm.get("frac_over"))
    if n_dense is None or frac is None:
        return None
    return float(n_dense.sum()), float(frac.max())


def parity_holds(arm: dict) -> bool:
    """Rule 2: the budget arm keeps budget parity against the chosen cap arm and uses its budget,
    on the held-out stream.  ``active_ratio_stream`` (active neurons per token of the budget arm
    over those of the cap arm, one number or one per side) lies in
    [``ACTIVE_RATIO_STREAM_MIN``, ``ACTIVE_RATIO_STREAM``] = [0.95, 1.02] everywhere, and
    ``head_ratio_max`` (the largest mean rate of a head over its budget, one number or one per
    side) is at most ``HEAD_RATIO`` = 1.10 everywhere.  Holds only if both are known (present,
    not empty, finite), and never for an arm that did not run (rule 4)."""
    if did_not_run(arm):
        return False
    stream, head = _values(arm.get("active_ratio_stream")), _values(arm.get("head_ratio_max"))
    return bool(stream is not None and head is not None
                and np.all(stream >= ACTIVE_RATIO_STREAM_MIN) and np.all(stream <= ACTIVE_RATIO_STREAM)
                and np.all(head <= HEAD_RATIO))


def _tie_break(a: dict) -> tuple:
    # ties are broken towards the smaller learning-rate factor, then the larger coefficient (rule 3)
    return float(a["lr_factor"]), -float(a.get("coef", 0.0))


def _rank(a: dict) -> tuple:
    return (_objective(a), *_tie_break(a))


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


def _extension_from(a: dict, with_coef: bool) -> list[dict]:
    """The extension a setting of the base grid asks for: in the direction of each edge it lies
    on (none for an interior setting)."""
    new_lr = next((v for k, v in EXTEND_LR.items() if _same(a["lr_factor"], k)), None)
    new_coef = next((v for k, v in EXTEND_COEF.items() if _same(a["coef"], k)), None) if with_coef else None
    return _extension(new_lr, new_coef, with_coef)


def _at(a: dict, s: dict) -> bool:
    return _same(a["lr_factor"], s["lr_factor"]) and ("coef" not in s or _same(a["coef"], s["coef"]))


def _delivered_at(arms: list[dict], s: dict) -> bool:
    """Has the setting ``s`` delivered: an arm with a known (finite) held-out objective, or one
    that did not run (rule 4)?"""
    return any(_delivered(a) and _at(a, s) for a in arms)


def _same_setting(a: dict, s: dict) -> bool:
    return (_same(a["lr_factor"], s["lr_factor"]) and ("coef" in a) == ("coef" in s)
            and ("coef" not in s or _same(a["coef"], s["coef"])))


def _base_grid(with_coef: bool) -> list[dict]:
    if with_coef:
        return [{"lr_factor": x, "coef": y} for x in GRID_LR for y in GRID_COEF]
    return [{"lr_factor": x} for x in GRID_LR]


def _on_edge(a: dict, grid: list[dict], with_coef: bool) -> bool:
    """Does the setting of ``a`` lie on the edge of ``grid`` (the settings that delivered)?"""
    lrs = sorted({float(g["lr_factor"]) for g in grid})
    coefs = sorted({float(g["coef"]) for g in grid}) if with_coef else []
    return bool(_same(a["lr_factor"], lrs[0]) or _same(a["lr_factor"], lrs[-1])
                or (with_coef and (_same(a["coef"], coefs[0]) or _same(a["coef"], coefs[-1]))))


def choose_setting(arms: list[dict], holds=None, nearness=None) -> dict:
    """The setting with the smallest held-out objective among those that hold (rules 1 to 3),
    whether the grid has to be extended first, and the next-best setting when none holds
    (rule 4).

    ``arms``: one dict per trained arm with ``lr_factor``, ``objective`` and (unless it is the
    linear arm) ``coef``, plus whatever ``holds`` and ``nearness`` read; an arm with ``diverged``
    or ``not_trained`` (truthy) did not run: it has delivered its setting, never holds, has no
    nearness and is never chosen (rule 4).  ``nearness``: a function arm -> sortable key,
    smaller = nearer to holding, or None where the key is unknown (:func:`cap_nearness` for the
    cap families; the budget and linear families have none).  Returns

        chosen           the arm's dict, or None if no arm of the grid holds
        nearest          when ``chosen`` is None and ``nearness`` is given: the arm with the
                         smallest key over the base grid and its planned extension, among the
                         arms with a counted objective and a known key (ties: the smaller
                         learning-rate factor, then the larger coefficient, as for ``chosen``),
                         the setting rule 4 calls "die nächstbeste"; None otherwise (also when
                         no such arm exists)
        nearest_at_edge  True if ``nearest`` lies on the edge of the grid it was found in (as
                         ``at_edge``); False without ``nearest``
        extend           settings of the planned extension still to deliver before the choice
                         is final: a list of ``{"lr_factor": x, "coef": y}`` (``coef`` missing
                         for the linear arm); empty if there is none or it has delivered
        missing          settings of the base grid that have not delivered (no arm, or only
                         arms whose objective is missing or not finite and that did run); the
                         choice is not final until they deliver
        final            True if nothing of the base grid and of its planned extension is
                         missing: ``chosen`` -- or, without one, that no setting holds and
                         ``nearest`` -- is final
        at_edge          True if ``chosen`` lies on the edge of the grid it was chosen from (the
                         base grid, extended once it is; its extent is that of the settings
                         that delivered)
        eligible         how many arms of that grid hold (with a counted objective)
        outside_grid     settings that were trained but lie neither on the base grid nor in its
                         planned extension; they take no part in the choice

    Rule 4.  The grid is extended ONCE, in the direction of the choice on the base grid (a
    column, a row, in a corner both with the new corner), and the rule is applied again on the
    base grid and that extension.  When no setting of the base grid holds and ``nearness`` is
    given, the base setting with the smallest known key takes the place of the choice ("Hält bei
    keiner Einstellung des Grundrasters der Deckel, wird das Raster einmal in Richtung der
    Einstellung erweitert, bei der der Deckel am wenigsten verfehlt wird ...; liegt sie im
    Inneren, wird nicht erweitert"); without a known key on the base grid nothing is extended.
    The grid counts as extended only when every setting of that extension has delivered; until
    then no choice is final, and ``extend`` lists the settings still missing.  Once extended,
    the choice is final wherever it lies, and so is the next-best setting when nothing holds
    there either ("Hält er auch dann nirgends, ist die Einstellung dieser Art über das
    erweiterte Raster die nächstbeste").  Settings trained in another direction are not that
    extension: they neither complete it nor take part in the choice.  The same holds for the
    base grid itself: a choice among the settings that delivered is not final while another
    setting of the grid has not delivered (it could have the smallest objective, and it decides
    the direction of the extension)."""
    with_coef = any("coef" in a for a in arms)
    if with_coef and not all("coef" in a for a in arms):
        raise ValueError("choose_setting: arms with and without a hinge coefficient; the linear arm (rule 3) "
                         "is chosen on its own list")

    def on_base(a: dict) -> bool:
        return _in_grid(a["lr_factor"], GRID_LR) and (not with_coef or _in_grid(a["coef"], GRID_COEF))

    def holding(candidates: list[dict]) -> list[dict]:
        return [a for a in candidates if _objective(a) is not None and (holds is None or holds(a))]

    def near(candidates: list[dict]) -> list[tuple]:
        """(key, tie-break, arm) of the candidates with a counted objective and a known key."""
        if nearness is None:
            return []
        out = []
        for a in candidates:
            key = None if _objective(a) is None else nearness(a)
            if key is not None:
                out.append((key, _tie_break(a), a))
        return out

    def nearest_of(candidates: list[dict]) -> dict | None:
        keyed = near(candidates)
        return min(keyed, key=lambda t: (t[0], t[1]))[2] if keyed else None

    base = [a for a in arms if on_base(a)]
    missing = [s for s in _base_grid(with_coef) if not _delivered_at(arms, s)]
    # the extension the choice on the base grid asks for, or without one the nearest base setting
    base_ok = holding(base)
    anchor = min(base_ok, key=_rank) if base_ok else nearest_of(base)
    planned = [] if anchor is None else _extension_from(anchor, with_coef)
    in_grid = [a for a in arms if on_base(a) or any(_same_setting(a, s) for s in planned)]
    still: list[dict] = []
    for s in planned:
        if not _delivered_at(arms, s) and not any(_same_setting(t, s) for t in still):
            still.append(s)
    ok = holding(in_grid)
    outside = [{k: a[k] for k in ("lr_factor", "coef") if k in a} for a in arms
               if not any(a is b for b in in_grid)]
    out = {"chosen": None, "nearest": None, "nearest_at_edge": False, "extend": still, "missing": missing,
           "final": not missing and not still, "at_edge": False, "eligible": len(ok), "outside_grid": outside}
    grid = [a for a in in_grid if _delivered(a)]
    if ok:
        best = min(ok, key=_rank)
        out.update(chosen=best, at_edge=_on_edge(best, grid, with_coef))
        return out
    nearest = nearest_of(in_grid)
    if nearest is not None:
        out.update(nearest=nearest, nearest_at_edge=_on_edge(nearest, grid, with_coef))
    return out


def choose_family(family: str, arms: list[dict]) -> dict:
    """:func:`choose_setting` for one family of the pilot (:data:`PILOT_FAMILIES`) with the rule
    docs/praeregistrierung.md, section 10, gives it: the cap families (``cap``: cap 7 %,
    ``alt_cap``: cap 5 %) by rule 1
    (:func:`cap_holds`) with the fallback extension and the next-best setting of rule 4
    (:func:`cap_nearness`); the budget families (``budget``, ``alt_budget``, each against the
    chosen arm of its own cap family) by rule 2 (:func:`parity_holds`), without a fallback
    extension; the linear control (``linear``) by rule 3, its objective alone.  The one place
    that maps a family to its rule: the pilot chooses with it, and a choice recomputed from the
    arms of ``pilot_choice.json`` is the pilot's only if it is recomputed with it (without the
    nearness, the settings of a fallback extension lie outside the grid and the next-best setting
    is missing).  ``ValueError`` for any other family."""
    if family in ("cap", "alt_cap"):
        return choose_setting(arms, holds=cap_holds, nearness=cap_nearness)
    if family in ("budget", "alt_budget"):
        return choose_setting(arms, holds=parity_holds)
    if family == "linear":
        return choose_setting(arms)
    raise ValueError(f"choose_family: unknown family {family!r}; known: {list(PILOT_FAMILIES)}")


def pilot_gate(cap_choice: dict, budget_choice: dict, path_objective: float | None, capacity_objective: float | None,
               cap_kl: dict | None, lin_kl: dict | None, full_lin_kl: dict | None = None, *,
               alt_cap_choice: dict | None = None, alt_budget_choice: dict | None = None,
               diverged: Collection[str] = ()) -> dict:
    """Rules 5 and 6: what stands in the way of the main grid after the pilot.

    ``cap_choice`` / ``budget_choice``: results of :func:`choose_setting`; ``alt_cap_choice`` /
    ``alt_budget_choice``: the same for the 5 % pair, when the design has it (None: no 5 % pair,
    nothing about it is checked); ``path_objective`` / ``capacity_objective``: held-out
    objectives of the two extra arms at the chosen cap setting; ``cap_kl`` / ``lin_kl``:
    ``{"KA": x, "KN": y}`` of the chosen cap arm and the chosen linear arm on the evaluation
    documents; ``full_lin_kl``: the same for a full linear run, once it exists.  ``diverged``:
    the single arms among ``"path"``, ``"capacity"``, ``"linear"`` (every setting of the linear
    family) and ``"linear_full"`` that diverged: the number the rule needs from them never comes,
    so each is a blocker (:data:`DIVERGED_BLOCKERS`; rule 6: "Verfehlt auch er die Schwelle ...
    oder divergiert er, startet das Hauptraster nicht ohne Rückfrage") instead of an item still
    to come.  ``blockers`` lists what needs Erik's decision; ``pending`` what still has to run.

    Per family (cap, budget, then the 5 % cap and its budget): pending while a setting of its
    base grid has not delivered or its extension has not run (rule 4); the blocker "Bei keiner
    Einstellung hält <family>." when its choice is final and nothing holds (rule 5: "wenn bei
    keiner Einstellung der Deckel (7 % oder 5 %) oder das Budget hält")."""
    unknown = sorted(set(diverged) - set(DIVERGED_BLOCKERS))
    if unknown:
        raise ValueError(f"pilot_gate: unknown diverged roles {unknown}; known: {list(DIVERGED_BLOCKERS)}")
    blockers, pending = [], []
    families = [("cap", cap_choice), ("budget", budget_choice)]
    families += [(family, choice) for family, choice in (("alt_cap", alt_cap_choice), ("alt_budget", alt_budget_choice))
                 if choice is not None]
    for family, choice in families:
        name = GATE_FAMILIES[family]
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
        for role, name, obj in (("path", "des Pfad-Arms", path_objective),
                                ("capacity", "der Kapazitätskontrolle", capacity_objective)):
            value = _number(obj)
            if role in diverged:
                blockers.append(DIVERGED_BLOCKERS[role])
            elif value is None:                  # missing or not finite: still to come, never "above"
                pending.append(f"Trainingsziel {name} fehlt")
            elif cap_objective is not None and not value <= OBJECTIVE_SLACK * cap_objective:
                blockers.append(f"Das Trainingsziel {name} liegt mehr als 5 % über dem des Deckel-Arms.")

    def kl_of(d) -> dict | None:
        """{m: finite number} for both measures, or None if a value is missing or not finite."""
        got = {m: _number(d.get(m)) for m in MEASURES} if isinstance(d, dict) else None
        return None if got is None or any(v is None for v in got.values()) else got

    needs_full_lin = False
    cap_v, lin_v = kl_of(cap_kl), kl_of(lin_kl)
    if "linear" in diverged:
        blockers.append(DIVERGED_BLOCKERS["linear"])
    elif cap_v is None or lin_v is None:
        pending.append("Messung von Deckel-Arm und LIN auf den Auswertungsdokumenten fehlt")
    else:
        def reaches(kl: dict) -> bool:
            return all(kl[m] <= LINEAR_REL * cap_v[m] for m in MEASURES)
        if not reaches(lin_v):
            needs_full_lin = True
            full_v = kl_of(full_lin_kl)
            if "linear_full" in diverged:
                blockers.append(DIVERGED_BLOCKERS["linear_full"])
            elif full_lin_kl is None:
                pending.append("voller LIN-Lauf mit einem Seed")
            elif full_v is None:
                pending.append("Messung des vollen LIN-Laufs auf den Auswertungsdokumenten fehlt")
            elif not reaches(full_v):
                blockers.append("LIN erreicht auch im vollen Lauf nicht 10 % der KL des Deckel-Arms.")
    return {"blockers": blockers, "pending": pending, "needs_full_lin": needs_full_lin,
            "clear": not blockers and not pending}


def pilot_cap_held(pilot_choice: dict | None) -> bool | None:
    """Whether the calibration's own pilot found a setting at which the cap holds (section 10,
    "Kalibrierung": reported, it never decides): ``chosen`` is not None once the choice
    ``pilot_choice`` (:func:`choose_family` ``("cap", arms)``) is final; None without
    ``pilot_choice`` and while its choice is not final."""
    if pilot_choice is None or pilot_choice.get("final") is not True:
        return None
    return pilot_choice.get("chosen") is not None


def no_calibration_setting(pilot_choice: dict | None) -> bool:
    """Section 10, "Kalibrierung", with rule 4: the choice of the calibration's own pilot is final
    and holds neither a chosen nor a next-best setting (``chosen`` and ``nearest`` both None):
    every setting of the base grid and of its extension diverged or was not trained, or none that
    delivered an objective has a known :func:`cap_nearness`.  Then "Gibt es nach Regel 4 weder
    eine gewählte noch eine nächstbeste Einstellung (etwa weil jede divergiert ist), kann Arm 1
    nicht laufen, und die Kalibrierung ist verfehlt" (:func:`calibration_check`).  False without
    ``pilot_choice`` and while its choice is not final."""
    return (pilot_choice is not None and pilot_choice.get("final") is True
            and pilot_choice.get("chosen") is None and pilot_choice.get("nearest") is None)


def failed_calibration(problems: list[str], pilot_choice: dict | None = None) -> dict:
    """The result of a calibration that has failed before any value of a run was checked, in the
    layout of :func:`calibration_check`: ``passed`` False, ``pending`` [], no check and no value
    (``checks``, ``values`` {}, ``missing`` []), ``outside_factor3`` None and
    ``outside_factor3_values`` []: no value was measured, so whether one lies outside a factor 3
    of the source is unknown, and the caveat of section 7 that this triggers is not checkable
    (section 7: "Lässt sich sein Auslöser nicht prüfen, weil ein Wert fehlt, ..., nennt der
    Bericht ihn als ungeprüft"; ``endpoints`` names it so for None), ``pilot_cap_held``
    (:func:`pilot_cap_held` of ``pilot_choice``), and the reasons ``problems`` (German
    sentences).  :func:`calibration_check` returns it when the calibration's pilot delivered no
    setting for Arm 1 (:data:`NO_CALIBRATION_SETTING`); the collector when the configuration has
    no cap arm with exactly one planned seed (its own reason)."""
    return {"passed": False, "outside_factor3": None, "outside_factor3_values": [], "checks": {},
            "reference": dict(TABLE7), "values": {}, "missing": [], "pending": [],
            "pilot_cap_held": pilot_cap_held(pilot_choice), "problems": list(problems)}


def calibration_check(values: dict | None, pilot_choice: dict | None = None) -> dict:
    """The calibration run against Table 7 of the source (section 10).

    ``values``: None when the run of Arm 1 is missing; else the values of that run: ``KN``, ``KA``
    (mean KL on the evaluation documents), ``n80`` and ``cancellation`` (medians over strong
    links), ``cap_holds`` (bool: "Dichte Neuronen tragen je Seite höchstens 1 % des Credits (wie
    in der Quelle)"), ``KN_mean_ablation`` and ``KA_uniform`` (the scale); a value that is
    missing (also every value of ``{}``) or not one finite number fails its check.  Passed: both
    KL and n80 within a factor 10 of the source, cancellation between 1.06 and 7.0 (its excess
    over 1 within a factor 10 of 0.60), the cap holds, both KL below the scale.
    ``outside_factor3``: some value is outside a factor 3 (cancellation: outside 1.2 to 2.8),
    which puts a caveat next to the verdict (``outside_factor3_values`` names them).  It is True
    as soon as one known value is outside; None (unknown) when none of the known values is
    outside but one of the four values it compares (``KN``, ``KA``, ``n80``, ``cancellation``) is
    missing -- that value might lie outside, so the caveat of section 7 that it triggers is not
    checkable ("Lässt sich sein Auslöser nicht prüfen, weil ein Wert fehlt, ..., nennt der Bericht
    ihn als ungeprüft"; ``endpoints`` names it so for None, as for :func:`failed_calibration`);
    False only when all four are known and inside (W3e B.3).

    ``pilot_choice``: the choice of the cap family of the calibration's own pilot,
    ``choose_family("cap", arms)`` over the arms of its ``pilot_choice.json`` ("Gewählt wird nach
    den Regeln 1 und 4", with the fallback extension; the calibration run uses "die gewählte
    Einstellung", or, when the cap holds at no setting after the extension, "die nächstbeste").
    ``pilot_cap_held`` reports whether that pilot found a setting at which the cap holds (True,
    False; None without ``pilot_choice`` or while its choice is not final); it is reported and
    never decides ("Der Anteil der Neuronen über dem 1,15-Fachen des Deckels und ob der Deckel
    im Pilot gehalten hat, werden berichtet und entscheiden nicht").  The calibration is pending
    -- ``passed`` and ``outside_factor3`` None (the chain reads that as not passed), ``pending``
    the reason -- while the pilot's choice is not final (rule 4: a setting of the grid has not
    delivered, or the extension has not run), and when it is final but the run of Arm 1 is
    missing, ``values`` None ("Solange die Wahl dieses Piloten nach Regel 4 nicht endgültig ist
    oder der Lauf von Arm 1 fehlt, steht die Kalibrierung aus"): "Kalibrierungslauf mit der
    gewählten Einstellung fehlt", or "... mit der nächstbesten Einstellung fehlt" when no setting
    held and the choice has a next-best one.  The calibration has failed, whatever ``values``
    holds, when the pilot's choice is final and holds neither a chosen nor a next-best setting
    (:func:`no_calibration_setting`; rule 4: no setting delivered an objective with a known
    nearness to holding the cap; "Gibt es nach Regel 4 weder eine gewählte noch eine nächstbeste
    Einstellung ..., kann Arm 1 nicht laufen, und die Kalibrierung ist verfehlt"): Arm 1 has no
    setting to run with, so no run of it is the calibration's, and the result is
    :func:`failed_calibration` with the reason :data:`NO_CALIBRATION_SETTING` ("Im Pilot der
    Kalibrierung hat keine Einstellung ein Trainingsziel mit bekanntem Abstand geliefert (Regel
    4): Arm 1 kann nicht laufen.") in ``problems``, ``pilot_cap_held`` False and
    ``outside_factor3`` None (no value checked: unknown).  A run whose values are missing (a
    dict, ``{}`` included) is not a missing run: its checks fail and the calibration is missed.
    Without ``pilot_choice`` the pilot is not checked, and ``values`` None fails every check.
    Every result has the keys ``passed``, ``outside_factor3``,
    ``outside_factor3_values``, ``checks``, ``reference``, ``values``, ``missing``, ``pending``,
    ``pilot_cap_held`` and ``problems`` (empty except in a failed result of
    :func:`failed_calibration`)."""
    def within(x: float, ref: float, factor: float) -> bool:
        # a value on a bound is inside ("außerhalb eines Faktors"); compared with a relative
        # tolerance, so that rounding does not put it outside (cancellation 1.2 = 1 + 0.60 / 3)
        lo, hi = ref / factor, ref * factor
        return bool(math.isfinite(x) and (lo <= x or math.isclose(x, lo, rel_tol=BOUND_REL_TOL))
                    and (x <= hi or math.isclose(x, hi, rel_tol=BOUND_REL_TOL)))

    def pending_result(items: list[str], held: bool | None) -> dict:
        return {"passed": None, "outside_factor3": None, "outside_factor3_values": [], "checks": {},
                "reference": dict(TABLE7), "values": {}, "missing": [], "pending": items, "pilot_cap_held": held,
                "problems": []}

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
        return pending_result(pending, None)
    if no_calibration_setting(pilot_choice):
        return failed_calibration([NO_CALIBRATION_SETTING], pilot_choice)
    pilot_held = pilot_cap_held(pilot_choice)
    if pilot_held is not None and values is None:
        setting = "gewählten" if pilot_held else "nächstbesten"
        return pending_result([f"Kalibrierungslauf mit der {setting} Einstellung fehlt"], pilot_held)
    values = values if isinstance(values, dict) else {}
    # a value that is missing or not one finite number fails its check (section 4, "Fehlende
    # Werte": the calibration is a check of the measuring chain); whether it lies outside a factor 3
    # is unknown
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
    # True as soon as a known value is outside; unknown (None) while a value it compares is missing
    outside = True if outside3 else (None if any(num[k] is None for k in FACTOR3_VALUES) else False)
    return {"passed": all(checks.values()), "outside_factor3": outside, "outside_factor3_values": outside3,
            "checks": checks, "reference": dict(TABLE7), "missing": missing, "pending": [],
            "pilot_cap_held": pilot_held,
            "values": {k: values.get(k) for k in ("KN", "KA", "n80", "cancellation", "cap_holds",
                                                  "KN_mean_ablation", "KA_uniform")},
            "problems": []}
