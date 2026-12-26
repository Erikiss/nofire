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
          (``gates.GRID_LR`` x ``gates.GRID_COEF``), arms ``cap_l<lr>_c<coef>``, and the linear
          control at every learning-rate factor, ``lin_l<lr>`` (when the design has one)
    s1x   the extension rule 4 asks for after s1 (``gates.choose_setting(...)["extend"]``),
          exactly those settings, for the cap arm and the linear control
    s2    stage 2 (when the design has a budget arm, or a path arm with a capacity control of
          the same rank): the budget arm at every setting of the base grid, ``bud_l<lr>_c<coef>``,
          all with the budget of the chosen cap arm (``budget_from: "<round>:<arm>"``), and the
          path arm and capacity control of the largest such rank r at the chosen cap setting,
          ``path<r>`` and ``kap<r>``
    s2x   the extension of the budget grid rule 4 asks for after s2
    lin   only when rule 6 asks for it: the linear control at its chosen factor over the full
          training length of the experiment (``train.max_steps`` of the config), one seed

(``<lr>``, ``<coef>``: the number with "p" for the decimal point, e.g. ``cap_l0p3_c100``.)

Numbers per trained arm come from its ``meta.json`` (held-out stream, folded weights):
``objective`` = ``heldout_loss``; cap arms ``n_dense`` and ``frac_over`` per side
(``heldout_rates[side]["n_dense"]``, ``["frac_over_cap"]``; rule 1, ``gates.cap_holds``);
budget arms ``active_ratio_stream`` per side = (mean firing rate x neurons of the budget arm) /
(the same of the chosen cap arm), i.e. the ratio of active neurons per token, and
``head_ratio_max`` per side = max over heads of (mean rate of the head's neurons) / (its budget
target), x / 0 = inf for x > 0 and 0 / 0 = 0 (rule 2, ``gates.parity_holds``: a budget arm holds
when it keeps parity, ``active_ratio_stream`` at most 1.02 and ``head_ratio_max`` at most 1.10 on
both sides, and uses its budget, ``active_ratio_stream`` at least 0.95 on both sides).  Rule 6 measures
the chosen cap arm and the chosen linear control on the evaluation documents
(``evaluate.evaluate_arm``; ``KA`` = ``fidelity["0"]["kl_attn"]``, ``KN`` =
``fidelity["0"]["kl_next"]``, the means over the offset-0 window).

An arm whose training diverged (``train.TrainingDiverged``: the other arms of its phase are
trained to the end) has no objective: its record has ``objective`` NaN, ``holds`` null and
``diverged`` (``{"step", "error"}`` from its ``meta.json``); the arms of a later phase of that
round (the budget arms of s2 after a divergence of the path arm or the capacity control) are
not trained and get ``objective`` NaN and ``not_trained``.  By rule 4 such a setting has not
delivered, so no choice is final: the pilot stops with ``RuntimeError`` and the table of every
arm so far (:func:`format_table`) in the message, and writes no file.

Rule 5 also asks that the rounds of the pilot have the same ICA basis (all arms of a seed share
it, docs/praeregistrierung.md, section 2).  Every round fits or reads the basis of the pilot's
seed in its own run directory (``train.load_or_fit_basis``); ``basis_sha256`` (:func:`basis_sha256`,
a hash of the basis tensors, not of the file, which also records the round's identity) is
recorded per round, and when the rounds' hashes differ, or a round has no basis file, the gate
gets the blocker "Die Runden des Piloten haben nicht dieselbe ICA-Basis (Seed s): ..." naming
the rounds, so that training needs the blockers accepted.

Roles the design does not have are left out, and the gate (``gates.pilot_gate``) gets a
neutral stand-in for them: no budget arm (or no chosen cap setting to take a budget from) ->
a budget choice that is final and holds; no path arm with capacity control -> their objectives
equal to the cap arm's; no linear control (or no chosen cap setting) -> rule 6 is not applied
(both KL set to 0).  The calibration (a design with the cap arm only) thus applies rules 1 and
4 alone; its blocker, when no setting holds, is "Bei keiner Einstellung hält der Deckel."

The result is ``<run>/pilot_choice.json`` (``RunPaths.pilot_choice_json``), written only when the
gate has nothing pending; training reads it (``train.resolve_settings``).  ``basis_sha256`` maps
every round to the hash of its basis (None for a round without one).  Its ``budget`` is
null in three cases, told apart by ``roles`` and ``gate``: the design has no budget arm
(``roles.budget`` null), no cap setting held (no stage 2; ``cap`` null too, blocker "Bei keiner
Einstellung hält der Deckel."), or no budget setting held (blocker "Bei keiner Einstellung hält
das Budget.").  Every round is
resumable and skipped when finished, so the pilot is idempotent (it trains and measures nothing
twice; the choice is written anew, its ``provenance`` records the last call); ``force`` moves
every existing round directory of the pilot aside (``<name>.replaced-<UTC time>``) and trains
and measures every round anew.  ``run_pilot`` opens the session (model and token pool) once for
all rounds; ``pilot_on_session`` runs the pilot on a session that is already open.  A round
directory holding another config (because the config of the experiment, or the result of an
earlier round, changed) is refused (``session.record_config``), naming the round directories
to move away; ``force`` does that.  The choice records ``pilot_inputs_sha256``
(:func:`pilot_inputs_sha256`), which training compares with the config it trains.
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
                "linear_full": "LIN voll"}


# ---------------------------------------------------------------------------- names and configs
def round_name(cfg: ExperimentCfg, tag: str) -> str:
    """Experiment name of the round ``tag`` of the pilot of ``cfg``."""
    return f"{cfg.name}__pilot_{tag}"


def _num(x: float) -> str:
    return f"{float(x):g}".replace(".", "p")


def _arm_name(family: str, lr_factor: float, coef: float | None = None) -> str:
    prefix = {"cap": "cap", "budget": "bud", "linear": "lin"}[family]
    return f"{prefix}_l{_num(lr_factor)}" + ("" if coef is None else f"_c{_num(coef)}")


def _roles(cfg: ExperimentCfg) -> dict[str, Any]:
    """Design-role arms the pilot uses: ``cap`` (required), ``budget``, ``linear``, and the path
    arm and capacity control of the largest rank r > 0 that has both (``path``, ``capacity``,
    ``path_rank``); None where the design has no such role."""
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
            "capacity": cfg.arm(d.capacity[rank]) if rank is not None else None, "path_rank": rank}


def pilot_inputs(cfg: ExperimentCfg) -> dict[str, Any]:
    """What the pilot of ``cfg`` is made from: the experiment's name, its model, data, train,
    eval and pilot sections, the design-role arms the pilot uses (:func:`_roles`, as
    ``dataclasses.asdict`` without their planned ``seeds``), the largest rank of the path role,
    and the formats of the student and of the trainer (``neurons.STUDENT_FORMAT``,
    ``train.TRAINER_FORMAT``).  Not part of it: the experiment's seeds, the planned seeds of
    single arms and the arms the pilot does not use -- the edits docs/praeregistrierung.md
    (sections 2, 12 and 13) allows after the pilot leave its choice valid."""
    from .neurons import STUDENT_FORMAT
    from .train import TRAINER_FORMAT

    roles = _roles(cfg)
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


def _entry(rsess: Session, seed: int, name: str, family: str, cap_meta: dict | None) -> dict:
    """The record of one trained pilot arm (see the module docstring); ``cap_meta``: the meta
    file of the chosen cap arm (budget arms only)."""
    meta = read_json(rsess.paths.arm_meta(seed, name))
    spec = rsess.cfg.arm(name)
    entry: dict[str, Any] = {"experiment": rsess.cfg.name, "arm": name, "family": family,
                             "lr_factor": float(spec.lr_scale)}
    if family != "linear" and family != "linear_full":
        entry["coef"] = float(meta["cap_coef"])
        if not math.isclose(entry["coef"], float(spec.cap_coef), rel_tol=1e-12):
            raise RuntimeError(f"{rsess.paths.arm_meta(seed, name)}: trained with coefficient {entry['coef']}, the "
                               f"round's config says {spec.cap_coef}")
    lr_recorded = meta["settings"]["lr_factor"]
    if not math.isclose(float(lr_recorded), entry["lr_factor"], rel_tol=1e-12):
        raise RuntimeError(f"{rsess.paths.arm_meta(seed, name)}: trained with learning-rate factor {lr_recorded}, "
                           f"the round's config says {spec.lr_scale}")
    if meta.get("diverged") is not None:  # no objective: the setting has not delivered (rule 4)
        entry.update(objective=math.nan, steps=int(meta["steps"]), holds=None, pattern_kl=None, output_nmse=None,
                     rate_mean=None, diverged={"step": int(meta["diverged"]["step"]),
                                               "error": str(meta["diverged"]["error"])})
        return entry
    planned = rsess.cfg.train.max_steps
    if planned is not None and int(meta["steps"]) != planned:
        raise RuntimeError(f"{rsess.paths.arm_meta(seed, name)}: trained {meta['steps']} steps, the round plans "
                           f"{planned} (pilot.steps): the token pool holds fewer training sequences than the config "
                           "plans, so the pilot would be shorter than preregistered")
    entry.update(objective=as_float(meta["heldout_loss"]), steps=int(meta["steps"]), holds=None,
                 pattern_kl=as_float(meta["heldout_pattern_kl"]), output_nmse=as_float(meta["heldout_output_nmse"]),
                 rate_mean=None if spec.activation != "relu" else _side_values(meta, "rate_mean"))
    if family == "cap":
        entry.update(n_dense=_side_values(meta, "n_dense"), frac_over=_side_values(meta, "frac_over_cap"))
        entry["holds"] = gates.cap_holds(entry)
    elif family == "budget":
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
                raise RuntimeError(f"{rsess.paths.arm_meta(seed, name)}: {len(head)} head rates against "
                                   f"{len(target)} budget targets on side {side}")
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
        self.diverged: dict[str, dict] = {}  # "<round>/<arm>" -> {"step", "error"}
        self.stopped: dict[str, str] = {}  # round -> why arms of a later phase of it were not trained

    def train_round(self, tag: str, arms: list[ArmSpec], max_steps: int | None) -> Session:
        """Train (or skip, when finished) the round ``tag`` and return its session."""
        from .train import TrainingDiverged, run_training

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
        try:
            run_training(rsess, seeds=[self.seed], force=self.force)
        except TrainingDiverged as err:  # the other arms of the phase are finished: their numbers count
            log(f"pilot round {rcfg.name}: {err}")
            self.diverged.update({f"{rcfg.name}/{name}": d for name, d in err.diverged.items()})
            self.stopped[rcfg.name] = f"phase {err.phase} of the round diverged ({', '.join(err.diverged)})"
        except FloatingPointError as err:
            raise RuntimeError(
                f"pilot round {rcfg.name}: {err}. A setting whose training diverges has no held-out objective; by "
                "rule 4 the pilot's choice cannot become final without it (docs/praeregistrierung.md, section "
                "\"Pilot und Kalibrierung\"): this needs a decision") from err
        self.sessions[rcfg.name] = rsess
        self.rounds.append(rcfg.name)
        return rsess

    def collect(self, rsess: Session, families: dict[str, str], cap_meta: dict | None = None) -> list[dict]:
        """The records (:func:`_entry`) of the arms ``families`` (name -> family) of the round
        ``rsess``.  An arm without ``meta.json`` in a round whose training diverged was not
        trained (it belongs to a later phase, which does not start after a divergence): its
        record has ``objective`` NaN and ``not_trained`` (the reason); without a divergence a
        missing ``meta.json`` is an error."""
        out = []
        for name, family in families.items():
            if rsess.cfg.name in self.stopped and not rsess.paths.arm_meta(self.seed, name).exists():
                spec = rsess.cfg.arm(name)
                entry = {"experiment": rsess.cfg.name, "arm": name, "family": family,
                         "lr_factor": float(spec.lr_scale)}
                if family not in ("linear", "linear_full"):
                    entry["coef"] = float(spec.cap_coef)
                entry.update(objective=math.nan, steps=0, holds=None, not_trained=self.stopped[rsess.cfg.name])
                out.append(entry)
            else:
                out.append(_entry(rsess, self.seed, name, family, cap_meta))
        self.entries += out
        return out

    def table(self, gate: dict) -> str:
        """:func:`format_table` of every arm collected so far, with ``gate``."""
        return format_table({"experiment": self.cfg.name, "seed": self.seed, "steps": self.steps,
                             "arms": self.entries, "gate": gate})

    def delivered(self, choice: dict, family: str) -> None:
        """``RuntimeError`` if a setting that the rounds trained still has no finite objective
        (the choice could never become final), with the table of every arm collected so far."""
        left = list(choice["missing"]) + list(choice["extend"])
        if not left:
            return
        item = f"{len(left)} Einstellung(en) ohne Trainingsziel ({FAMILY_LABEL.get(family, family)})"
        table = self.table({"clear": False, "blockers": [], "pending": [item]})
        log("\n" + table)
        raise RuntimeError(f"pilot: the settings {left} of family {family!r} have no finite held-out objective after "
                           f"the rounds {self.rounds}{_diverged_note(self.diverged)}; by rule 4 the choice cannot "
                           "become final without them (docs/praeregistrierung.md, section \"Pilot und "
                           f"Kalibrierung\"): this needs a decision. Every arm so far:\n{table}")

    def grid_arms(self, family: str, settings: list[dict], budget_from: str | None = None) -> dict[str, ArmSpec]:
        spec = self.roles[family]
        arms = {}
        for s in settings:
            coef = s.get("coef")
            name = _arm_name(family, s["lr_factor"], coef)
            arms[name] = _variant(spec, name, s["lr_factor"], coef, budget_from,
                                  role=f"pilot: {spec.name} ({spec.role})" if spec.role else f"pilot: {spec.name}")
        return arms


def _base_grid(with_coef: bool) -> list[dict]:
    if with_coef:
        return [{"lr_factor": x, "coef": y} for x in gates.GRID_LR for y in gates.GRID_COEF]
    return [{"lr_factor": x} for x in gates.GRID_LR]


def _diverged_note(diverged: dict[str, dict]) -> str:
    if not diverged:
        return ""
    return " (diverged: " + "; ".join(f"{arm} at step {d['step']}" for arm, d in diverged.items()) + ")"


def _choice_entry(choice: dict, extended: bool) -> dict | None:
    chosen = choice["chosen"]
    if chosen is None:
        return None
    out = {"lr_factor": chosen["lr_factor"]}
    if "coef" in chosen:
        out["coef"] = chosen["coef"]
    out.update(experiment=chosen["experiment"], arm=chosen["arm"], at_edge=bool(choice["at_edge"]), extended=extended)
    return out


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

    ``RuntimeError`` (and no file) when a setting of a round has no finite objective (e.g. its
    training diverged), or when the gate still has something pending at the end.  The choice is
    written also when the gate has blockers (``gate.clear`` false): training then refuses it
    unless the blockers are accepted (``--accept-pilot-blockers``).

    ``force`` first moves every existing round directory of this pilot aside
    (:func:`_move_rounds_aside`) and then trains every round anew: the rounds after stage 1
    depend on its choice, which retraining may change."""
    p = _Pilot(sess, force)
    if force:
        _move_rounds_aside(p.cfg, sess.paths.out_root)
    cfg, roles = p.cfg, p.roles
    # stage 1: cap arm on the grid, linear control at every factor
    cap_arms = p.grid_arms("cap", _base_grid(True))
    lin_arms = p.grid_arms("linear", _base_grid(False)) if roles["linear"] else {}
    s1 = p.train_round("s1", list(cap_arms.values()) + list(lin_arms.values()), p.steps)
    cap_results = p.collect(s1, {name: "cap" for name in cap_arms})
    lin_results = p.collect(s1, {name: "linear" for name in lin_arms})
    cap_choice = gates.choose_setting(cap_results, holds=gates.cap_holds)
    lin_choice = gates.choose_setting(lin_results) if lin_arms else None
    p.delivered({**cap_choice, "extend": []}, "cap")
    if lin_choice is not None:
        p.delivered({**lin_choice, "extend": []}, "linear")
    extend_cap = p.grid_arms("cap", cap_choice["extend"])
    extend_lin = p.grid_arms("linear", lin_choice["extend"]) if lin_choice is not None else {}
    if extend_cap or extend_lin:
        s1x = p.train_round("s1x", list(extend_cap.values()) + list(extend_lin.values()), p.steps)
        cap_results += p.collect(s1x, {name: "cap" for name in extend_cap})
        cap_choice = gates.choose_setting(cap_results, holds=gates.cap_holds)
        p.delivered(cap_choice, "cap")
        if lin_choice is not None:
            lin_results += p.collect(s1x, {name: "linear" for name in extend_lin})
            lin_choice = gates.choose_setting(lin_results)
            p.delivered(lin_choice, "linear")
    cap = cap_choice["chosen"]
    cap_objective = None if cap is None else cap["objective"]

    # stage 2: budget arm on the grid with the chosen cap arm's budget, path arm and capacity control
    budget_choice, extended_budget = None, False
    path_objective = capacity_objective = cap_objective
    if cap is not None and (roles["budget"] or roles["path"]):
        cap_meta = read_json(p.sessions[cap["experiment"]].paths.arm_meta(p.seed, cap["arm"]))
        source = f"{cap['experiment']}:{cap['arm']}"
        bud_arms = p.grid_arms("budget", _base_grid(True), budget_from=source) if roles["budget"] else {}
        extra = {}
        if roles["path"]:
            rank = roles["path_rank"]
            for family, name in (("path", f"path{rank}"), ("capacity", f"kap{rank}")):
                spec = roles[family]
                extra[name] = (family, _variant(spec, name, cap["lr_factor"], cap["coef"],
                                                role=f"pilot: {spec.name} at the chosen cap setting"))
        s2 = p.train_round("s2", list(bud_arms.values()) + [spec for _, spec in extra.values()], p.steps)
        for name, (family, _) in extra.items():
            objective = p.collect(s2, {name: family})[0]["objective"]
            if family == "path":
                path_objective = objective
            else:
                capacity_objective = objective
        if bud_arms:
            bud_results = p.collect(s2, {name: "budget" for name in bud_arms}, cap_meta)
            budget_choice = gates.choose_setting(bud_results, holds=gates.parity_holds)
            p.delivered({**budget_choice, "extend": []}, "budget")
            extend_bud = p.grid_arms("budget", budget_choice["extend"], budget_from=source)
            if extend_bud:
                extended_budget = True
                s2x = p.train_round("s2x", list(extend_bud.values()), p.steps)
                bud_results += p.collect(s2x, {name: "budget" for name in extend_bud}, cap_meta)
                budget_choice = gates.choose_setting(bud_results, holds=gates.parity_holds)
                p.delivered(budget_choice, "budget")

    # rule 6: the chosen cap arm and the chosen linear control on the evaluation documents
    kl = {"cap": None, "linear": None, "linear_full": None}
    lin = None if lin_choice is None else lin_choice["chosen"]
    rule6 = cap is not None and lin is not None
    if rule6:
        kl["cap"] = _kl(p.sessions[cap["experiment"]], p.seed, cap["arm"], force)
        kl["linear"] = _kl(p.sessions[lin["experiment"]], p.seed, lin["arm"], force)
        first = gates.pilot_gate(cap_choice, budget_choice or STAND_IN_CHOICE, path_objective, capacity_objective,
                                 kl["cap"], kl["linear"])
        if first["needs_full_lin"]:
            name = _arm_name("linear", lin["lr_factor"])
            full = _variant(roles["linear"], name, lin["lr_factor"], None,
                            role=f"pilot: {roles['linear'].name}, full training length")
            lin_sess = p.train_round("lin", [full], cfg.train.max_steps)
            if p.collect(lin_sess, {name: "linear_full"})[0].get("diverged") is None:
                kl["linear_full"] = _kl(lin_sess, p.seed, name, force)
    gate = gates.pilot_gate(cap_choice, budget_choice or STAND_IN_CHOICE, path_objective, capacity_objective,
                            kl["cap"] if rule6 else STAND_IN_KL, kl["linear"] if rule6 else STAND_IN_KL,
                            kl["linear_full"])
    # rule 5: the rounds of the pilot have the same ICA basis
    bases = {name: basis_sha256(p.sessions[name].paths.basis(p.seed)) for name in p.rounds}
    different = basis_blocker(p.seed, bases)
    if different is not None:
        gate = {**gate, "blockers": [*gate["blockers"], different], "clear": False}
    doc = {**sess.stamp(), "pilot_inputs_sha256": pilot_inputs_sha256(cfg), "seed": p.seed, "steps": p.steps,
           "complete": not gate["pending"],
           "cap": _choice_entry(cap_choice, bool(extend_cap)),
           "budget": None if budget_choice is None else _choice_entry(budget_choice, extended_budget),
           "linear": None if lin_choice is None else _choice_entry(lin_choice, bool(extend_lin)),
           "roles": {"cap": roles["cap"].name, "budget": roles["budget"] and roles["budget"].name,
                     "linear": roles["linear"] and roles["linear"].name,
                     "path": roles["path"] and roles["path"].name,
                     "capacity": roles["capacity"] and roles["capacity"].name, "path_rank": roles["path_rank"],
                     "rule6": rule6},
           "choices": {"cap": _summary(cap_choice, bool(extend_cap)),
                       "budget": _summary(budget_choice, extended_budget),
                       "linear": _summary(lin_choice, bool(extend_lin))},
           "arms": p.entries, "eval": kl, "gate": gate, "rounds": p.rounds, "basis_sha256": bases}
    table = format_table(doc)
    log("\n" + table)
    if gate["pending"]:
        raise RuntimeError(f"pilot of {cfg.name}: the gate still has pending items {gate['pending']}"
                           f"{_diverged_note(p.diverged)}; {sess.paths.pilot_choice_json} was not written. "
                           f"Every arm trained:\n{table}")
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


def holds_legend() -> str:
    """The line of :func:`format_table` that says what "hält" means (German), from the constants
    of rules 1 and 2 (``gates``, ``train.CAP_TOLERANCE``)."""
    from .train import CAP_TOLERANCE

    return (f"hält: Deckel = kein dichtes Neuron und höchstens {_decimal(gates.CAP_FRAC_OVER * 100)} % der Neuronen "
            f"über dem {_decimal(CAP_TOLERANCE)}-Fachen des Deckels (Regel 1); Budget = je Seite "
            f"{_decimal(gates.ACTIVE_RATIO_STREAM_MIN * 100)} % bis {_decimal(gates.ACTIVE_RATIO_STREAM * 100)} % der "
            f"aktiven Neuronen pro Token des gewählten Deckel-Arms und je Head höchstens "
            f"{_decimal(gates.HEAD_RATIO * 100)} % des Budgets (Regel 2); beides auf dem zurückgehaltenen Strom")


def format_table(doc: dict) -> str:
    """The pilot's result as a text table (German labels): one row per trained arm with
    family, setting, objective and whether it holds; the chosen settings marked "<- gewählt",
    settings outside the grid "(außerhalb des Rasters)"; the KL of rule 6 where measured; the
    meaning of "hält" (:func:`holds_legend`); then the gate."""
    chosen = {(c["experiment"], c["arm"]) for c in (doc.get("cap"), doc.get("budget"), doc.get("linear")) if c}
    outside = []
    for family, summary in (doc.get("choices") or {}).items():
        for s in (summary or {}).get("outside_grid") or []:
            outside.append((family, s))
    lines = [f"Pilot von {doc.get('experiment')} (Seed {doc.get('seed')}, {doc.get('steps')} Schritte)",
             f"{'Familie':<11}{'lr-Faktor':>10}{'Koeff.':>9}{'Ziel':>12}{'hält':>7}  {'Runde / Arm'}"]
    for e in doc["arms"]:
        holds = {True: "ja", False: "nein", None: "-"}[e.get("holds")]
        mark = "  <- gewählt" if (e["experiment"], e["arm"]) in chosen else ""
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
    lines.append(holds_legend())
    gate = doc["gate"]
    if gate["clear"]:
        lines.append("Gate: frei")
    else:
        for b in gate["blockers"]:
            lines.append(f"Blocker: {b}")
        for item in gate["pending"]:
            lines.append(f"Ausstehend: {item}")
    return "\n".join(lines)
