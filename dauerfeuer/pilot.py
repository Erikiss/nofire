"""The pilot: learning-rate factor and hinge coefficient of the arms, chosen by the
preregistered rules (docs/praeregistrierung.md, section "Pilot und Kalibrierung"; the rules
themselves are ``dauerfeuer.gates``).

The pilot of an experiment trains short arms (``cfg.pilot.steps`` steps, seed
``cfg.pilot.seed``) in ROUNDS.  A round is an experiment of its own under the same output root,
``<experiment>__pilot_<tag>``: the config of the experiment with only the round's arms, the
pilot's seed and ``train.max_steps``, no design roles and no pilot section; the round shares
model and token pool with the experiment (``session.derive_session``) and is trained by
``train.run_training``.  The arms of a round are copies of the design-role arms of the
experiment (``cfg.design``) with the round's ``lr_scale`` and ``cap_coef``:

    s1    stage 1: the cap arm at every setting of the base grid
          (``gates.GRID_LR`` x ``gates.GRID_COEF``), arms ``cap_l<lr>_c<coef>``; when the design
          has the 5 % pair (``design.alt_cap``, ``design.alt_budget``) the 5 % cap arm at every
          setting too, ``c5cap_l<lr>_c<coef>``; and the linear control at every learning-rate
          factor, ``lin_l<lr>`` (when the design has one)
    s1x   the extensions rule 4 asks for after s1 (``gates.choose_setting(...)["extend"]``, each
          family its own), exactly those settings
    s2    stage 2: the budget arm at every setting of the base grid, ``bud_l<lr>_c<coef>``, all
          with the budget of the chosen cap arm (``budget_from: "<round>:<arm>"``), and the path
          arm and capacity control of the largest rank r that has both at the chosen cap
          setting, ``path<r>`` and ``kap<r>`` (when the design has them and a cap setting was
          chosen); with the 5 % pair the 5 % budget arm at every setting, ``c5bud_l<lr>_c<coef>``,
          with the budget of the chosen 5 % cap arm (when one was chosen)
    s2x   the extensions of the budget grids rule 4 asks for after s2
    lin   only when rule 6 asks for it: the linear control at its chosen factor over the full
          training length of the experiment (``train.max_steps`` of the config), one seed

(``<lr>``, ``<coef>``: the number with "p" for the decimal point, e.g. ``cap_l0p3_c100``.)  The
families are chosen and extended each on its own (rule 4: "Jede Familie (Deckel 7 %, Deckel 5 %,
die Budget-Arme gegen jeden der beiden, LIN) wird für sich erweitert"), with
``gates.choose_family``: ``cap`` and ``alt_cap`` by rules 1 and 4 with the fallback extension
towards the setting that misses the cap least when none holds (``gates.cap_nearness``),
``budget`` and ``alt_budget`` by rules 2 and 4, ``linear`` by rules 3 and 4.

Numbers per trained arm come from its ``meta.json`` (held-out stream, folded weights):
``objective`` = ``heldout_loss``; cap arms (both caps) ``n_dense`` and ``frac_over`` per side
(``heldout_rates[side]["n_dense"]``, ``["frac_over_cap"]``, the latter against the arm's own
cap; rule 1, ``gates.cap_holds``); budget arms ``active_ratio_stream`` per side = (mean firing
rate x neurons of the budget arm) / (the same of the chosen cap arm of its family), i.e. the
ratio of active neurons per token, and ``head_ratio_max`` per side = max over heads of (mean
rate of the head's neurons) / (its budget target), x / 0 = inf for x > 0 and 0 / 0 = 0 (rule 2,
``gates.parity_holds``: a budget arm holds when it keeps parity, ``active_ratio_stream`` at most
1.02 and ``head_ratio_max`` at most 1.10 on both sides, and uses its budget,
``active_ratio_stream`` at least 0.95 on both sides).  Rule 6 measures the chosen cap arm and the
chosen linear control on the evaluation documents (``evaluate.evaluate_arm``; ``KA`` =
``fidelity["0"]["kl_attn"]``, ``KN`` = ``fidelity["0"]["kl_next"]``, the means over the offset-0
window).

An arm that did not run has delivered its setting (rule 4: "Divergiert eine Einstellung oder
wird sie wegen einer Divergenz nicht trainiert, hat sie geliefert: Ihr Deckel oder ihre
Budget-Parität hält nicht, und ihr Trainingsziel zählt nicht").  ``train.run_training`` records
such an arm in its ``meta.json``: ``diverged`` (``{"step", "error"}``) or ``not_trained``
(``{"reason"}``); its record here has ``objective`` NaN, ``holds`` false and that field, and the
pilot goes on (``gates.choose_setting`` never chooses it).  The budget arms of stage 2 take
their budget from a chosen cap arm, which always ran; the pilot refuses (``RuntimeError``)
to start stage 2 when that arm's weight file is missing, so that a budget arm is never "not
trained" for a reason other than a divergence.  A single arm of the pilot that diverged is a
blocker of the gate (``gates.DIVERGED_BLOCKERS``): the path arm, the capacity control, the
linear control at every factor, the full linear run of rule 6 ("oder divergiert er").  A
setting whose objective is unknown for another reason (missing or not finite without
``diverged`` / ``not_trained``) has not delivered: the pilot stops with ``RuntimeError`` and the
table of every arm so far (:func:`format_table`) in the message, and writes no file.

Rule 5 also asks that the rounds of the pilot have the same ICA basis (all arms of a seed share
it, docs/praeregistrierung.md, section 2).  Every round fits or reads the basis of the pilot's
seed in its own run directory (``train.load_or_fit_basis``); ``basis_sha256`` (:func:`basis_sha256`,
a hash of the basis tensors, not of the file, which also records the round's identity) is
recorded per round, and when the rounds' hashes differ, or a round has no basis file, the gate
gets the blocker "Die Runden des Piloten haben nicht dieselbe ICA-Basis (Seed s): ..." naming
the rounds, so that training needs the blockers accepted.

Roles the design does not have are left out, and the gate (``gates.pilot_gate``) gets a
neutral stand-in for them: no budget arm (or no chosen cap setting to take a budget from) ->
a budget choice that is final and holds, the same for the 5 % budget arm without a chosen 5 %
cap setting; no 5 % pair -> nothing of it is checked; no path arm with capacity control ->
their objectives equal to the cap arm's; no linear control (or no chosen cap setting) -> rule 6
is not applied (both KL set to 0).  The calibration (a design with the cap arm only) thus
applies rules 1 and 4 alone; its blocker, when no setting holds, is "Bei keiner Einstellung
hält der Deckel."

The result is ``<run>/pilot_choice.json`` (``RunPaths.pilot_choice_json``), written only when the
gate has nothing pending; training reads it (``train.resolve_settings``).  Its keys:

    cap, budget, linear      the chosen setting of each family (:func:`_choice_entry`: lr_factor,
    alt_cap, alt_budget      coef except for linear, experiment and arm of the round, at_edge,
                             extended), null where the design has no such role or nothing held
    cap_nearest,             the next-best setting of the cap family (rule 4: "Hält er auch dann
    alt_cap_nearest          nirgends, ist die Einstellung dieser Art über das erweiterte Raster
                             die nächstbeste"), same format; null unless no setting of the family
                             held and its choice is final
    roles                    the arm of every role (cap, budget, linear, path, capacity,
                             alt_cap, alt_budget; null where the design has none), path_rank, and
                             rule6 (whether rule 6 was applied)
    choices                  per family (cap, budget, linear, alt_cap, alt_budget) the summary
                             of ``gates.choose_family`` (final, at_edge, eligible, outside_grid,
                             extended), null where the family was not chosen; the same function
                             over the family's records in ``arms`` gives the chosen and the
                             next-best setting and the summary again (all but ``extended``)
    arms, eval, gate, rounds, basis_sha256, seed, steps, complete, pilot_inputs_sha256 and the
    session's stamp

``budget`` is null in three cases, told apart by ``roles`` and ``gate``: the design has no budget
arm (``roles.budget`` null), no cap setting held (no stage 2; ``cap`` null too, blocker "Bei
keiner Einstellung hält der Deckel."), or no budget setting held (blocker "Bei keiner Einstellung
hält das Budget."); ``alt_budget`` likewise with ``roles.alt_budget``, ``alt_cap`` and the
blockers "... der Deckel 5 %." and "... das Budget 5 %.".  Every round is resumable and skipped
when finished, so the pilot is idempotent (it trains and measures nothing twice; the choice is
written anew, its ``provenance`` records the last call); ``force`` moves every existing round
directory of the pilot aside (``<name>.replaced-<UTC time>``) and trains and measures every round
anew.  ``run_pilot`` opens the session (model and token pool) once for all rounds;
``pilot_on_session`` runs the pilot on a session that is already open.  A round directory
holding another config (because the config of the experiment, or the result of an earlier
round, changed) is refused (``session.record_config``), naming the round directories to move
away; ``force`` does that.  The choice records ``pilot_inputs_sha256``
(:func:`pilot_inputs_sha256`), which training compares with the config it trains; the 5 % pair
enters it only in a design that has the pair.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

from . import gates
from .config import ArmSpec, DesignCfg, ExperimentCfg
from .paths import RunPaths
from .session import Session, derive_session, open_session
from .utils import as_float, log, read_json, sha256_text, torch_load, write_json

SIDES = ("q", "k")
STAND_IN_CHOICE = {"chosen": {}, "extend": [], "missing": [], "final": True}  # a role the pilot does not have
STAND_IN_KL = {"KA": 0.0, "KN": 0.0}  # rule 6 not applied
FAMILY_LABEL = {"cap": "Deckel", "budget": "Budget", "linear": "LIN", "path": "Pfad", "capacity": "Kapazität",
                "linear_full": "LIN voll", "alt_cap": "Deckel 5 %", "alt_budget": "Budget 5 %"}
# the families of the grid, in the order of the file's entries; the cap families have a next-best setting
FAMILIES = gates.PILOT_FAMILIES
CAP_FAMILIES = ("cap", "alt_cap")
BUDGET_FAMILIES = ("budget", "alt_budget")
NO_COEF = ("linear", "linear_full")   # families without a hinge coefficient


# ---------------------------------------------------------------------------- names and configs
def round_name(cfg: ExperimentCfg, tag: str) -> str:
    """Experiment name of the round ``tag`` of the pilot of ``cfg``."""
    return f"{cfg.name}__pilot_{tag}"


def _num(x: float) -> str:
    return f"{float(x):g}".replace(".", "p")


def _arm_name(family: str, lr_factor: float, coef: float | None = None) -> str:
    prefix = {"cap": "cap", "budget": "bud", "linear": "lin", "alt_cap": "c5cap", "alt_budget": "c5bud"}[family]
    return f"{prefix}_l{_num(lr_factor)}" + ("" if coef is None else f"_c{_num(coef)}")


def _roles(cfg: ExperimentCfg) -> dict[str, Any]:
    """Design-role arms the pilot uses: ``cap`` (required), ``budget``, ``linear``, the path arm
    and capacity control of the largest rank r > 0 that has both (``path``, ``capacity``,
    ``path_rank``), and the 5 % pair (``alt_cap``, ``alt_budget``); None where the design has no
    such role."""
    d = cfg.design
    if cfg.pilot is None or cfg.pilot.source is not None:
        raise ValueError(f"config {cfg.name} has no pilot of its own (pilot: {cfg.pilot}); its settings come from "
                         f"{'nowhere' if cfg.pilot is None else 'the pilot of ' + cfg.pilot.source}")
    if d.cap is None:
        raise ValueError(f"config {cfg.name}: the pilot needs design.cap")
    ranks = sorted(r for r in d.path if r in d.capacity and r > 0)
    rank = ranks[-1] if ranks else None
    return {"cap": cfg.arm(d.cap), "budget": cfg.arm(d.budget) if d.budget else None,
            "linear": cfg.arm(d.linear) if d.linear else None,
            "path": cfg.arm(d.path[rank]) if rank is not None else None,
            "capacity": cfg.arm(d.capacity[rank]) if rank is not None else None, "path_rank": rank,
            "alt_cap": cfg.arm(d.alt_cap) if d.alt_cap else None,
            "alt_budget": cfg.arm(d.alt_budget) if d.alt_budget else None}


def pilot_inputs(cfg: ExperimentCfg) -> dict[str, Any]:
    """What the pilot of ``cfg`` is made from: the experiment's name, its model, data, train,
    eval and pilot sections, the design-role arms the pilot uses (:func:`_roles`, as
    ``dataclasses.asdict`` without their planned ``seeds``; the roles cap, budget, linear, path
    and capacity always, None where the design has none, and the 5 % pair ``alt_cap``,
    ``alt_budget`` only when the design has it), the largest rank of the path role, and the
    formats of the student and of the trainer (``neurons.STUDENT_FORMAT``,
    ``train.TRAINER_FORMAT``).  A design without the 5 % pair thus has the inputs, and the
    ``pilot_inputs_sha256``, it had before the pilot trained the pair (a pilot_choice.json of such
    a design written before has no keys of the pair: an old file, ``train.resolve_settings``).
    Not part of it: the experiment's seeds, the planned seeds of single arms, the
    arms the pilot does not use and the switches of the decision rule (section ``rule``) -- the
    edits docs/praeregistrierung.md (sections 2, 12 and 13) allows after the pilot leave its
    choice valid."""
    from .neurons import STUDENT_FORMAT
    from .train import TRAINER_FORMAT

    roles = {k: v for k, v in _roles(cfg).items() if not (k in ("alt_cap", "alt_budget") and v is None)}
    arm = lambda spec: None if spec is None else {**dataclasses.asdict(spec), "seeds": None}  # noqa: E731
    return {"name": cfg.name, "model": dataclasses.asdict(cfg.model), "data": dataclasses.asdict(cfg.data),
            "train": dataclasses.asdict(cfg.train), "eval": dataclasses.asdict(cfg.eval),
            "pilot": dataclasses.asdict(cfg.pilot),
            "roles": {k: (v if k == "path_rank" else arm(v)) for k, v in roles.items()},
            "student_format": STUDENT_FORMAT, "trainer_format": TRAINER_FORMAT}


def pilot_inputs_sha256(cfg: ExperimentCfg) -> str:
    """SHA-256 of :func:`pilot_inputs` (JSON with sorted keys), recorded in ``pilot_choice.json``
    as ``pilot_inputs_sha256`` and compared by training (``train.resolve_settings``)."""
    return sha256_text(json.dumps(pilot_inputs(cfg), sort_keys=True, default=str))


def _variant(spec: ArmSpec, name: str, lr_factor: float, coef: float | None, budget_from: str | None = None,
             role: str = "") -> ArmSpec:
    """A copy of the role arm ``spec`` for a pilot round: its own name, learning-rate factor,
    hinge coefficient (None for the linear control) and, for budget arms, budget source; planned
    for every seed of the round."""
    return dataclasses.replace(spec, name=name, lr_scale=float(lr_factor),
                               cap_coef=None if coef is None else float(coef),
                               budget_from=budget_from if spec.budget_from is not None else None,
                               seeds=None, role=role)


def round_config(cfg: ExperimentCfg, tag: str, arms: list[ArmSpec], max_steps: int | None) -> ExperimentCfg:
    """Config of the round ``tag``: ``cfg`` with the round's name and arms, the pilot's seed as
    the only seed, ``train.max_steps = max_steps``, no design roles and no pilot section."""
    out = ExperimentCfg(name=round_name(cfg, tag), model=cfg.model, data=cfg.data, arms=list(arms),
                        seeds=[cfg.pilot.seed], train=dataclasses.replace(cfg.train, max_steps=max_steps),
                        eval=cfg.eval, design=DesignCfg(), pilot=None,
                        notes=f"round {tag} of the pilot of {cfg.name} (dauerfeuer.pilot)")
    out.validate()
    return out


# ---------------------------------------------------------------------------- numbers of a round
def _side_values(meta: dict, key: str) -> list[float]:
    return [as_float(meta["heldout_rates"][side][key]) for side in SIDES]


def _check_recorded(meta: dict, entry: dict, path: Path, required: bool) -> None:
    """``RuntimeError`` if ``meta`` records another hinge coefficient (``cap_coef``) or
    learning-rate factor (``settings.lr_factor``) than the round's config gave the arm (in
    ``entry``); with ``required`` both must be recorded (every arm that trained), else they are
    compared where present (an arm that was not trained)."""
    if "coef" in entry and (required or meta.get("cap_coef") is not None):
        coef = float(meta["cap_coef"])
        if not math.isclose(coef, entry["coef"], rel_tol=1e-12):
            raise RuntimeError(f"{path}: trained with coefficient {coef}, the round's config says {entry['coef']}")
    settings = meta.get("settings")
    if required or (isinstance(settings, dict) and settings.get("lr_factor") is not None):
        lr_recorded = meta["settings"]["lr_factor"]
        if not math.isclose(float(lr_recorded), entry["lr_factor"], rel_tol=1e-12):
            raise RuntimeError(f"{path}: trained with learning-rate factor {lr_recorded}, the round's config says "
                               f"{entry['lr_factor']}")


def _entry(rsess: Session, seed: int, name: str, family: str, cap_meta: dict | None) -> dict:
    """The record of one pilot arm (see the module docstring); ``cap_meta``: the meta file of
    the chosen cap arm of the family (budget families only).  An arm that diverged or was not
    trained (``diverged`` / ``not_trained`` in its ``meta.json``) gets ``objective`` NaN,
    ``holds`` false and that field ({"step", "error"} / {"reason"}).  ``RuntimeError`` when the
    ``meta.json`` is missing: ``train.run_training`` records every arm of a round."""
    path = rsess.paths.arm_meta(seed, name)
    if not path.exists():
        raise RuntimeError(f"{path} is missing after the training of round {rsess.cfg.name}: train.run_training "
                           "records every arm of a round in its meta.json, also one that diverged or was not trained")
    meta = read_json(path)
    spec = rsess.cfg.arm(name)
    entry: dict[str, Any] = {"experiment": rsess.cfg.name, "arm": name, "family": family,
                             "lr_factor": float(spec.lr_scale)}
    if family not in NO_COEF:
        entry["coef"] = float(spec.cap_coef)
    not_run = {"objective": math.nan, "holds": False, "pattern_kl": None, "output_nmse": None, "rate_mean": None}
    if meta.get("not_trained"):
        reason = meta["not_trained"].get("reason") if isinstance(meta["not_trained"], dict) else None
        if not isinstance(reason, str):
            raise RuntimeError(f"{path}: not_trained is {meta['not_trained']!r}, not {{\"reason\": <text>}}")
        _check_recorded(meta, entry, path, required=False)
        entry.update(not_run, steps=int(meta.get("steps") or 0), not_trained={"reason": reason})
        return entry
    _check_recorded(meta, entry, path, required=True)
    if meta.get("diverged"):  # no objective that counts; the setting has delivered (rule 4)
        entry.update(not_run, steps=int(meta["steps"]), diverged={"step": int(meta["diverged"]["step"]),
                                                                  "error": str(meta["diverged"]["error"])})
        return entry
    planned = rsess.cfg.train.max_steps
    if planned is not None and int(meta["steps"]) != planned:
        raise RuntimeError(f"{path}: trained {meta['steps']} steps, the round plans "
                           f"{planned} (pilot.steps): the token pool holds fewer training sequences than the config "
                           "plans, so the pilot would be shorter than preregistered")
    entry.update(objective=as_float(meta["heldout_loss"]), steps=int(meta["steps"]), holds=None,
                 pattern_kl=as_float(meta["heldout_pattern_kl"]), output_nmse=as_float(meta["heldout_output_nmse"]),
                 rate_mean=None if spec.activation != "relu" else _side_values(meta, "rate_mean"))
    if family in CAP_FAMILIES:
        entry.update(n_dense=_side_values(meta, "n_dense"), frac_over=_side_values(meta, "frac_over_cap"))
        entry["holds"] = gates.cap_holds(entry)
    elif family in BUDGET_FAMILIES:
        stream, heads = [], []
        for side in SIDES:
            rates = meta["heldout_rates"][side]
            ref = cap_meta["heldout_rates"][side]
            active = as_float(rates["rate_mean"]) * int(rates["n_neurons"])
            active_ref = as_float(ref["rate_mean"]) * int(ref["n_neurons"])
            stream.append(_ratio(active, active_ref))
            target = [as_float(t) for t in meta["budget"][side]["target"]]
            head = [as_float(h) for h in rates["rate_head"]]
            if len(target) != len(head):
                raise RuntimeError(f"{path}: {len(head)} head rates against {len(target)} budget targets on side "
                                   f"{side}")
            heads.append(max(_ratio(h, t) for h, t in zip(head, target)))
        entry.update(active_ratio_stream=stream, head_ratio_max=heads)
        entry["holds"] = gates.parity_holds(entry)
    return entry


def _ratio(x: float, ref: float) -> float:
    """x / ref with x / 0 = inf for x > 0 and 0 / 0 = 0 (NaN stays NaN)."""
    if math.isnan(x) or math.isnan(ref):
        return math.nan
    if ref == 0:
        return math.inf if x > 0 else 0.0
    return x / ref


BASIS_TENSORS = ("M_k", "D_k", "M_q", "D_q")  # the tensors of init_ica.Basis


def basis_sha256(path: Path) -> str | None:
    """SHA-256 of the ICA basis stored in ``path`` by ``train.load_or_fit_basis``: over the
    tensors :data:`BASIS_TENSORS` in this order, each as the line ``"<name> <dtype> <shape>"``
    followed by its bytes (C order, on the CPU); None if the file does not exist.  Not the hash
    of the file: the file also records the identity of the round that fitted the basis
    (experiment and config hash), which differs from round to round."""
    path = Path(path)
    if not path.exists():
        return None
    state = torch_load(path)
    h = hashlib.sha256()
    for name in BASIS_TENSORS:
        t = state[name].detach().cpu().contiguous()
        h.update(f"{name} {t.dtype} {tuple(t.shape)}\n".encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def basis_blocker(seed: int, shas: dict[str, str | None]) -> str | None:
    """The blocker of rule 5 when the rounds ``shas`` (round -> :func:`basis_sha256` of its basis
    of seed ``seed``, None without a basis file) do not all have the same basis; None when they
    do.  The line names the rounds of each basis (in the order of ``shas``) and those without
    one."""
    groups: dict[str | None, list[str]] = {}
    for name, sha in shas.items():
        groups.setdefault(sha, []).append(name)
    if None not in groups and len(groups) <= 1:
        return None
    parts = [f"{', '.join(names)}: " + ("keine Basis (basis.pt fehlt)" if sha is None else f"Basis {sha[:12]}")
             for sha, names in groups.items()]
    return f"Die Runden des Piloten haben nicht dieselbe ICA-Basis (Seed {seed}): {'; '.join(parts)}."


def _kl(rsess: Session, seed: int, arm: str, force: bool) -> dict:
    """``{"KA", "KN"}`` of a trained pilot arm on the evaluation documents (rule 6)."""
    from .evaluate import evaluate_arm

    fidelity = evaluate_arm(rsess, seed, arm, force=force)["fidelity"]["0"]
    return {"KA": as_float(fidelity["kl_attn"]), "KN": as_float(fidelity["kl_next"])}


# ---------------------------------------------------------------------------- the pilot
class _Pilot:
    """State of one pilot run (rounds trained so far, their sessions and records)."""

    def __init__(self, sess: Session, force: bool) -> None:
        self.sess, self.cfg, self.force = sess, sess.cfg, force
        self.roles = _roles(self.cfg)
        self.seed, self.steps = self.cfg.pilot.seed, self.cfg.pilot.steps
        self.sessions: dict[str, Session] = {}
        self.rounds: list[str] = []
        self.entries: list[dict] = []

    def train_round(self, tag: str, arms: list[ArmSpec], max_steps: int | None) -> Session:
        """Train (or skip, when finished) the round ``tag`` and return its session.  An arm that
        diverges or is not trained is recorded by the training in its ``meta.json``
        (:meth:`collect` reads it); any exception of the training propagates."""
        from .train import run_training

        rcfg = round_config(self.cfg, tag, arms, max_steps)
        try:
            rsess = derive_session(self.sess, rcfg)
        except RuntimeError as err:  # session.record_config: the directory holds a round of another config
            dirs = [str(d) for d in existing_rounds(self.cfg, self.sess.paths.out_root)]
            raise RuntimeError(
                f"pilot round {rcfg.name}: {err} The config of a round follows from the experiment's config and "
                "from the choices of the rounds before it, so this directory holds a round of other inputs or of "
                f"another earlier choice. Move the round directories of this pilot away ({', '.join(dirs)}), or "
                "rerun the pilot with --force, which moves them aside before it trains anything") from err
        log(f"pilot of {self.cfg.name}: round {rcfg.name}, {len(arms)} arms")
        run_training(rsess, seeds=[self.seed], force=self.force)
        self.sessions[rcfg.name] = rsess
        self.rounds.append(rcfg.name)
        return rsess

    def collect(self, rsess: Session, families: dict[str, str], cap_meta: dict | None = None) -> list[dict]:
        """The records (:func:`_entry`) of the arms ``families`` (name -> family) of the round
        ``rsess``; an arm that did not run is named in the log."""
        out = [_entry(rsess, self.seed, name, family, cap_meta) for name, family in families.items()]
        for e in out:
            if gates.did_not_run(e):
                why = (f"diverged at step {e['diverged']['step']}" if e.get("diverged")
                       else f"not trained ({e['not_trained']['reason']})")
                log(f"pilot round {rsess.cfg.name}: arm {e['arm']} {why}; its setting has delivered and does not "
                    "hold (rule 4)")
        self.entries += out
        return out

    def table(self, gate: dict) -> str:
        """:func:`format_table` of every arm collected so far, with ``gate``."""
        return format_table({"experiment": self.cfg.name, "seed": self.seed, "steps": self.steps,
                             "arms": self.entries, "gate": gate})

    def delivered(self, choice: dict, family: str) -> None:
        """``RuntimeError`` if a setting that the rounds trained has not delivered: its objective
        is missing or not finite, and it neither diverged nor stayed untrained (the choice could
        never become final), with the table of every arm collected so far."""
        left = list(choice["missing"]) + list(choice["extend"])
        if not left:
            return
        item = f"{len(left)} Einstellung(en) ohne Trainingsziel ({FAMILY_LABEL.get(family, family)})"
        table = self.table({"clear": False, "blockers": [], "pending": [item]})
        log("\n" + table)
        raise RuntimeError(f"pilot: the settings {left} of family {family!r} have no finite held-out objective after "
                           f"the rounds {self.rounds}, and they neither diverged nor were left untrained; by rule 4 "
                           "the choice cannot become final without them (docs/praeregistrierung.md, section \"Pilot "
                           f"und Kalibrierung\"): this needs a decision. Every arm so far:\n{table}")

    def grid_arms(self, family: str, settings: list[dict], budget_from: str | None = None) -> dict[str, ArmSpec]:
        spec = self.roles[family]
        arms = {}
        for s in settings:
            coef = s.get("coef")
            name = _arm_name(family, s["lr_factor"], coef)
            arms[name] = _variant(spec, name, s["lr_factor"], coef, budget_from,
                                  role=f"pilot: {spec.name} ({spec.role})" if spec.role else f"pilot: {spec.name}")
        return arms

    def source(self, chosen: dict) -> tuple[str, dict]:
        """The budget source ``"<round>:<arm>"`` of the chosen cap arm ``chosen`` and its meta
        file.  ``RuntimeError`` when its weight file is missing: the budget arms would not be
        trained, and by rule 4 only an arm not trained because of a divergence has delivered."""
        rsess = self.sessions[chosen["experiment"]]
        weights = rsess.paths.weights(self.seed, chosen["arm"])
        if not weights.exists():
            raise RuntimeError(f"pilot of {self.cfg.name}: the chosen cap arm {chosen['experiment']}/{chosen['arm']} "
                               f"has no weight file ({weights}); the budget arms of stage 2 take their budget from it. "
                               "Restore the file or rerun the pilot with --force")
        return f"{chosen['experiment']}:{chosen['arm']}", read_json(rsess.paths.arm_meta(self.seed, chosen["arm"]))


def _base_grid(with_coef: bool) -> list[dict]:
    if with_coef:
        return [{"lr_factor": x, "coef": y} for x in gates.GRID_LR for y in gates.GRID_COEF]
    return [{"lr_factor": x} for x in gates.GRID_LR]


def _setting_entry(arm: dict, at_edge: bool, extended: bool) -> dict:
    out = {"lr_factor": arm["lr_factor"]}
    if "coef" in arm:
        out["coef"] = arm["coef"]
    out.update(experiment=arm["experiment"], arm=arm["arm"], at_edge=bool(at_edge), extended=extended)
    return out


def _choice_entry(choice: dict, extended: bool) -> dict | None:
    chosen = choice["chosen"]
    return None if chosen is None else _setting_entry(chosen, choice["at_edge"], extended)


def _nearest_entry(choice: dict, extended: bool) -> dict | None:
    """The next-best setting of a cap family in the format of :func:`_choice_entry` (``at_edge``:
    whether it lies on the edge of its grid); None unless no setting held and the choice is
    final (rule 4)."""
    nearest = choice["nearest"]
    if choice["chosen"] is not None or not choice["final"] or nearest is None:
        return None
    return _setting_entry(nearest, choice["nearest_at_edge"], extended)


def _summary(choice: dict | None, extended: bool) -> dict | None:
    if choice is None:
        return None
    return {"final": bool(choice["final"]), "at_edge": bool(choice["at_edge"]), "eligible": int(choice["eligible"]),
            "outside_grid": choice["outside_grid"], "extended": extended}


def run_pilot(cfg: ExperimentCfg, out_root, device: str | None = None, force: bool = False) -> dict:
    """The pilot of ``cfg`` under the output root ``out_root`` (CLI ``dauerfeuer pilot``): checks
    that ``cfg`` has a pilot of its own and a cap role (``ValueError``) before it loads model and
    token pool (``session.open_session``), then :func:`pilot_on_session`."""
    _roles(cfg)
    sess = open_session(cfg, out_root, device=device)
    log(f"pilot of {cfg.name} | config {sess.sha[:12]} | device {sess.device} | run dir {sess.paths.root}")
    return pilot_on_session(sess, force=force)


ROUND_TAGS = ("s1", "s1x", "s2", "s2x", "lin")


def existing_rounds(cfg: ExperimentCfg, out_root) -> list[Path]:
    """Run directories of the rounds of the pilot of ``cfg`` that exist under ``out_root``."""
    roots = [RunPaths.make(out_root, round_name(cfg, tag)).root for tag in ROUND_TAGS]
    return [root for root in roots if root.exists()]


def _move_rounds_aside(cfg: ExperimentCfg, out_root) -> list[Path]:
    """Rename every existing round directory of the pilot of ``cfg`` to
    ``<name>.replaced-<UTC time>`` (kept, never deleted); returns the new paths."""
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    moved = []
    for root in existing_rounds(cfg, out_root):
        target = root.with_name(f"{root.name}.replaced-{stamp}")
        if target.exists():
            raise RuntimeError(f"cannot move {root} aside: {target} exists")
        root.rename(target)
        log(f"pilot of {cfg.name}: --force, {root} moved aside to {target}")
        moved.append(target)
    return moved


def pilot_on_session(sess: Session, force: bool = False) -> dict:
    """Run the pilot of ``sess.cfg`` (rounds as in the module docstring), apply the rules and
    write ``sess.paths.pilot_choice_json``; returns its content.

    ``RuntimeError`` (and no file) when a setting of a round has not delivered (an objective that
    is missing or not finite although the arm neither diverged nor stayed untrained), when the
    weight file of a chosen cap arm is missing before stage 2, or when the gate still has
    something pending at the end.  An arm that diverged or was not trained does not stop the
    pilot (rule 4).  The choice is written also when the gate has blockers (``gate.clear``
    false): training then refuses it unless the blockers are accepted
    (``--accept-pilot-blockers``).

    ``force`` first moves every existing round directory of this pilot aside
    (:func:`_move_rounds_aside`) and then trains every round anew: the rounds after stage 1
    depend on its choice, which retraining may change."""
    p = _Pilot(sess, force)
    if force:
        _move_rounds_aside(p.cfg, sess.paths.out_root)
    cfg, roles = p.cfg, p.roles
    # stage 1: the cap arms (both caps) on the grid, the linear control at every factor
    stage1 = {"cap": p.grid_arms("cap", _base_grid(True))}
    if roles["alt_cap"]:
        stage1["alt_cap"] = p.grid_arms("alt_cap", _base_grid(True))
    if roles["linear"]:
        stage1["linear"] = p.grid_arms("linear", _base_grid(False))
    s1 = p.train_round("s1", [spec for arms in stage1.values() for spec in arms.values()], p.steps)
    results = {family: p.collect(s1, dict.fromkeys(arms, family)) for family, arms in stage1.items()}
    choices = {family: gates.choose_family(family, records) for family, records in results.items()}
    for family, choice in choices.items():
        p.delivered({**choice, "extend": []}, family)
    extend = {family: p.grid_arms(family, choice["extend"]) for family, choice in choices.items()}
    if any(extend.values()):
        s1x = p.train_round("s1x", [spec for arms in extend.values() for spec in arms.values()], p.steps)
        for family in stage1:
            results[family] += p.collect(s1x, dict.fromkeys(extend[family], family))
            choices[family] = gates.choose_family(family, results[family])
            p.delivered(choices[family], family)
    extended = {family: bool(arms) for family, arms in extend.items()}
    cap = choices["cap"]["chosen"]
    alt_cap = choices["alt_cap"]["chosen"] if "alt_cap" in choices else None

    # stage 2: the budget arms of each cap family on the grid with the budget of its chosen cap
    # arm; path arm and capacity control at the chosen cap setting
    stage2: dict[str, tuple[dict[str, ArmSpec], str, dict]] = {}   # family -> (arms, source, meta of the source)
    for family, chosen, role in (("budget", cap, "budget"), ("alt_budget", alt_cap, "alt_budget")):
        if chosen is not None and roles[role]:
            source, source_meta = p.source(chosen)
            stage2[family] = (p.grid_arms(family, _base_grid(True), budget_from=source), source, source_meta)
    extra: dict[str, tuple[str, ArmSpec]] = {}
    if cap is not None and roles["path"]:
        rank = roles["path_rank"]
        for family, name in (("path", f"path{rank}"), ("capacity", f"kap{rank}")):
            spec = roles[family]
            extra[name] = (family, _variant(spec, name, cap["lr_factor"], cap["coef"],
                                            role=f"pilot: {spec.name} at the chosen cap setting"))
    cap_objective = None if cap is None else cap["objective"]
    objectives = {"path": cap_objective, "capacity": cap_objective}   # stand-ins without path role
    diverged: set[str] = set()   # single arms that did not run (gates.DIVERGED_BLOCKERS)
    extend2: dict[str, dict[str, ArmSpec]] = {}
    if stage2 or extra:
        budget_arms = lambda family: list(stage2[family][0].values()) if family in stage2 else []  # noqa: E731
        arms2 = [*budget_arms("budget"), *(spec for _, spec in extra.values()), *budget_arms("alt_budget")]
        s2 = p.train_round("s2", arms2, p.steps)
        for name, (family, _) in extra.items():
            record = p.collect(s2, {name: family})[0]
            objectives[family] = record["objective"]
            if gates.did_not_run(record):
                diverged.add(family)
        for family, (arms, source, source_meta) in stage2.items():
            results[family] = p.collect(s2, dict.fromkeys(arms, family), source_meta)
            choices[family] = gates.choose_family(family, results[family])
            p.delivered({**choices[family], "extend": []}, family)
            extend2[family] = p.grid_arms(family, choices[family]["extend"], budget_from=source)
        if any(extend2.values()):
            s2x = p.train_round("s2x", [spec for arms in extend2.values() for spec in arms.values()], p.steps)
            for family, (_, _, source_meta) in stage2.items():
                results[family] += p.collect(s2x, dict.fromkeys(extend2[family], family), source_meta)
                choices[family] = gates.choose_family(family, results[family])
                p.delivered(choices[family], family)
    extended.update({family: bool(arms) for family, arms in extend2.items()})

    # rule 6: the chosen cap arm and the chosen linear control on the evaluation documents
    kl = {"cap": None, "linear": None, "linear_full": None}
    lin_choice = choices.get("linear")
    lin = None if lin_choice is None else lin_choice["chosen"]
    if lin_choice is not None and lin is None:   # final without a choice: no setting of LIN ran
        diverged.add("linear")
    rule6 = cap is not None and lin is not None
    if rule6:
        kl["cap"] = _kl(p.sessions[cap["experiment"]], p.seed, cap["arm"], force)
        kl["linear"] = _kl(p.sessions[lin["experiment"]], p.seed, lin["arm"], force)
        first = gates.pilot_gate(choices["cap"], choices.get("budget") or STAND_IN_CHOICE, objectives["path"],
                                 objectives["capacity"], kl["cap"], kl["linear"])
        if first["needs_full_lin"]:
            name = _arm_name("linear", lin["lr_factor"])
            full = _variant(roles["linear"], name, lin["lr_factor"], None,
                            role=f"pilot: {roles['linear'].name}, full training length")
            lin_sess = p.train_round("lin", [full], cfg.train.max_steps)
            if gates.did_not_run(p.collect(lin_sess, {name: "linear_full"})[0]):
                diverged.add("linear_full")
            else:
                kl["linear_full"] = _kl(lin_sess, p.seed, name, force)
    alt_gate = {}
    if roles["alt_cap"]:
        alt_gate = {"alt_cap_choice": choices["alt_cap"],
                    "alt_budget_choice": choices.get("alt_budget") or STAND_IN_CHOICE}
    gate = gates.pilot_gate(choices["cap"], choices.get("budget") or STAND_IN_CHOICE, objectives["path"],
                            objectives["capacity"], kl["cap"] if rule6 else STAND_IN_KL,
                            kl["linear"] if rule6 else STAND_IN_KL, kl["linear_full"], diverged=sorted(diverged),
                            **alt_gate)
    # rule 5: the rounds of the pilot have the same ICA basis
    bases = {name: basis_sha256(p.sessions[name].paths.basis(p.seed)) for name in p.rounds}
    different = basis_blocker(p.seed, bases)
    if different is not None:
        gate = {**gate, "blockers": [*gate["blockers"], different], "clear": False}
    entry = {family: None if family not in choices else _choice_entry(choices[family], extended[family])
             for family in FAMILIES}
    nearest = {f"{family}_nearest": None if family not in choices else _nearest_entry(choices[family], extended[family])
               for family in CAP_FAMILIES}
    role_names = {role: roles[role] and roles[role].name
                  for role in ("cap", "budget", "linear", "path", "capacity", "alt_cap", "alt_budget")}
    doc = {**sess.stamp(), "pilot_inputs_sha256": pilot_inputs_sha256(cfg), "seed": p.seed, "steps": p.steps,
           "complete": not gate["pending"], **entry, **nearest,
           "roles": {**role_names, "path_rank": roles["path_rank"], "rule6": rule6},
           "choices": {family: None if family not in choices else _summary(choices[family], extended[family])
                       for family in FAMILIES},
           "arms": p.entries, "eval": kl, "gate": gate, "rounds": p.rounds, "basis_sha256": bases}
    table = format_table(doc)
    log("\n" + table)
    if gate["pending"]:
        raise RuntimeError(f"pilot of {cfg.name}: the gate still has pending items {gate['pending']}; "
                           f"{sess.paths.pilot_choice_json} was not written. Every arm trained:\n{table}")
    write_json(sess.paths.pilot_choice_json, doc)
    return read_json(sess.paths.pilot_choice_json)


# ---------------------------------------------------------------------------- table
def _fmt(x: Any) -> str:
    if x is None:
        return "-"
    value = as_float(x)
    if math.isnan(value):
        return "NaN"
    return f"{value:.4g}"


def _decimal(x: float) -> str:
    """``x`` with a decimal comma, e.g. 1.15 -> "1,15"."""
    return f"{x:g}".replace(".", ",")


def holds_legend(alt: bool = False) -> str:
    """The line of :func:`format_table` that says what "hält" means (German), from the constants
    of rules 1 and 2 (``gates``, ``train.CAP_TOLERANCE``); ``alt``: the pilot has the 5 % pair,
    whose arms hold by the same rules against their own cap and their own chosen cap arm."""
    from .train import CAP_TOLERANCE

    if alt:
        cap, budget = "Deckel und Deckel 5 %", "Budget und Budget 5 %"
        own, chosen = "des eigenen Deckels", "des für ihre Familie gewählten Deckel-Arms (Deckel oder Deckel 5 %)"
    else:
        cap, budget, own, chosen = "Deckel", "Budget", "des Deckels", "des gewählten Deckel-Arms"
    return (f"hält: {cap} = kein dichtes Neuron und höchstens {_decimal(gates.CAP_FRAC_OVER * 100)} % der Neuronen "
            f"über dem {_decimal(CAP_TOLERANCE)}-Fachen {own} (Regel 1); {budget} = je Seite "
            f"{_decimal(gates.ACTIVE_RATIO_STREAM_MIN * 100)} % bis {_decimal(gates.ACTIVE_RATIO_STREAM * 100)} % der "
            f"aktiven Neuronen pro Token {chosen} und je Head höchstens "
            f"{_decimal(gates.HEAD_RATIO * 100)} % des Budgets (Regel 2); beides auf dem zurückgehaltenen Strom")


def format_table(doc: dict) -> str:
    """The pilot's result as a text table (German labels): one row per trained arm with
    family, setting, objective and whether it holds; the chosen settings marked "<- gewählt",
    the next-best setting of a cap family where none held "<- nächstbeste", settings outside the
    grid "(außerhalb des Rasters)", arms that did not run "(divergiert bei Schritt n)" or
    "(nicht trainiert)"; the KL of rule 6 where measured; the meaning of "hält"
    (:func:`holds_legend`); then the gate."""
    marked = lambda keys: {(c["experiment"], c["arm"]) for c in (doc.get(k) for k in keys) if c}  # noqa: E731
    chosen = marked(FAMILIES)
    nearest = marked([f"{family}_nearest" for family in CAP_FAMILIES])
    outside = []
    for family, summary in (doc.get("choices") or {}).items():
        for s in (summary or {}).get("outside_grid") or []:
            outside.append((family, s))
    lines = [f"Pilot von {doc.get('experiment')} (Seed {doc.get('seed')}, {doc.get('steps')} Schritte)",
             f"{'Familie':<11}{'lr-Faktor':>10}{'Koeff.':>9}{'Ziel':>12}{'hält':>7}  {'Runde / Arm'}"]
    for e in doc["arms"]:
        holds = {True: "ja", False: "nein", None: "-"}[e.get("holds")]
        key = (e["experiment"], e["arm"])
        mark = "  <- gewählt" if key in chosen else "  <- nächstbeste" if key in nearest else ""
        is_outside = any(f == e["family"] and math.isclose(s["lr_factor"], e["lr_factor"])
                         and ("coef" not in s or math.isclose(s["coef"], e.get("coef", math.nan))) for f, s in outside)
        if is_outside:
            mark += "  (außerhalb des Rasters)"
        if e.get("diverged"):
            mark += f"  (divergiert bei Schritt {e['diverged']['step']})"
        if e.get("not_trained"):
            mark += "  (nicht trainiert)"
        lines.append(f"{FAMILY_LABEL.get(e['family'], e['family']):<11}{_fmt(e['lr_factor']):>10}"
                     f"{_fmt(e.get('coef')):>9}{_fmt(e['objective']):>12}{holds:>7}  "
                     f"{e['experiment']}/{e['arm']}{mark}")
    ev = doc.get("eval") or {}
    for key, label in (("cap", "Deckel-Arm"), ("linear", "LIN"), ("linear_full", "LIN voll")):
        if ev.get(key):
            lines.append(f"KL auf den Auswertungsdokumenten, {label}: KA {_fmt(ev[key]['KA'])}, "
                         f"KN {_fmt(ev[key]['KN'])}")
    lines.append(holds_legend(alt=any(e["family"] in ("alt_cap", "alt_budget") for e in doc["arms"])))
    gate = doc["gate"]
    if gate["clear"]:
        lines.append("Gate: frei")
    else:
        for b in gate["blockers"]:
            lines.append(f"Blocker: {b}")
        for item in gate["pending"]:
            lines.append(f"Ausstehend: {item}")
    return "\n".join(lines)
