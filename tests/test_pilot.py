"""The pilot (``dauerfeuer.pilot``, docs/praeregistrierung.md, section "Pilot und Kalibrierung")
and the settings it hands to training (``train.resolve_settings``, the gate, the CLI checks).

Two kinds of tests.  With a MOCKED training (``train.run_training`` replaced by a function that
writes the ``meta.json`` files a world of known objectives and rates dictates and the ICA basis
of each round, ``pilot._kl`` replaced by known KL values) on the real 3 x 3 grid of ``gates``:
the round sequence, the extensions of rule 4, the stand-ins of absent roles, rule 6, the basis
of rule 5 and the file.  With REAL training on
the tiny models and a 2 x 2 grid (``gates`` constants monkeypatched, no extension): the budget
arms are measured against the chosen cap arm's weights, resumption, idempotence, and the
settings training takes from the choice, also through the command line."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import re
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

import test_collect as TC
from conftest import make_session, tiny_arms, tiny_cfg
from dauerfeuer import cli, endpoints, evaluate, gates, pilot, report, train
from dauerfeuer.config import ArmSpec, ConfigError, DesignCfg, PilotCfg, load_config
from dauerfeuer.neurons import load_folded
from dauerfeuer.paths import RunPaths
from dauerfeuer.session import Session, config_sha, config_to_dict, open_session, record_config
from dauerfeuer.utils import atomic_torch_save, read_json, write_json

SIDES = ("q", "k")
FULL = DesignCfg(cap="A1", budget="A2", budget_dense_start="A2dense", bias="A3", path={2: "A4r2"}, capacity={2: "K2"},
                 linear="LIN")
ALT = dataclasses.replace(FULL, alt_cap="A1c5", alt_budget="A2c5")   # with the 5 % pair (a tiny head: 10 %)
ALT_ARMS = [*tiny_arms(), ArmSpec(name="A1c5", rate_cap=0.1, role="cap 5 %"),
            ArmSpec(name="A2c5", rate_cap=None, budget_from="A1c5", init_rate=0.1, role="budget cap 5 %")]
NO_CAP = "Bei keiner Einstellung hält der Deckel."
NO_ALT_CAP = "Bei keiner Einstellung hält der Deckel 5 %."
NO_ALT_BUDGET = "Bei keiner Einstellung hält das Budget 5 %."
PATH_DIVERGED = "Der Pfad-Arm ist divergiert."
CAPACITY_DIVERGED = "Die Kapazitätskontrolle ist divergiert."
LIN_DIVERGED = "LIN ist bei jedem Lernraten-Faktor divergiert."
FULL_LIN_DIVERGED = "Der volle LIN-Lauf ist divergiert."
NO_BUDGET = "Bei keiner Einstellung hält das Budget."
PATH_ABOVE = "Das Trainingsziel des Pfad-Arms liegt mehr als 5 % über dem des Deckel-Arms."
LIN_MISSES = "LIN erreicht auch im vollen Lauf nicht 10 % der KL des Deckel-Arms."
ROOT = Path(__file__).resolve().parents[1]
LEGEND = ("hält: Deckel = kein dichtes Neuron und höchstens 1 % der Neuronen über dem 1,15-Fachen des Deckels "
          "(Regel 1); Budget = je Seite 95 % bis 102 % der aktiven Neuronen pro Token des gewählten Deckel-Arms und je "
          "Head höchstens 110 % des Budgets (Regel 2); beides auf dem zurückgehaltenen Strom")
LEGEND_ALT = ("hält: Deckel und Deckel 5 % = kein dichtes Neuron und höchstens 1 % der Neuronen über dem "
              "1,15-Fachen des eigenen Deckels (Regel 1); Budget und Budget 5 % = je Seite 95 % bis 102 % der aktiven "
              "Neuronen pro Token des für ihre Familie gewählten Deckel-Arms (Deckel oder Deckel 5 %) und je Head "
              "höchstens 110 % des Budgets (Regel 2); beides auf dem zurückgehaltenen Strom")


def _cfg(name: str = "exp", design: DesignCfg = FULL, arms=None, seeds=(0,), steps: int = 3):
    """Tiny config with a pilot of its own (seed 100, ``steps`` steps per pilot arm)."""
    cfg = tiny_cfg(name=name, arms=tiny_arms() if arms is None else arms, seeds=seeds)
    cfg.design = dataclasses.replace(design)
    cfg.pilot = PilotCfg(seed=100, steps=steps)
    cfg.validate()
    return cfg


def _bare_session(tmp_path, cfg) -> Session:
    """A session without model and pool (the mocked training needs neither)."""
    paths = RunPaths.make(tmp_path, cfg.name)
    record_config(cfg, paths)
    return Session(cfg=cfg, paths=paths, device=torch.device("cpu"), model=None, tokenizer=None, adapter=None,
                   pool=None)


def _lg(x: float) -> float:
    return math.log10(x)


def _assert_lr(meta: dict, lr: float) -> None:
    """Every parameter group of the arm started at the learning rate ``lr``."""
    assert meta["lr"] and all(v == pytest.approx(lr, rel=1e-12) for v in meta["lr"].values()), meta["lr"]


# ---------------------------------------------------------------------------- the mocked world
class World:
    """What the mocked training writes: objective per family and setting, whether a cap or a
    budget arm holds (or the mean rate of a budget arm, against the cap arms' 0.05; or, with
    ``cap_miss``, the dense neurons and the share above 1.15 x cap of a cap arm on each side),
    the factors of path arm and capacity control over the cap arm's objective at the same
    setting, the KL values of rule 6, and which basis each round fits (``basis_of``: round name
    -> variant of :func:`_basis_tensors`, None for a round that writes no basis.pt).  The arms of
    the 5 % pair (``c5cap_...``, ``c5bud_...``) have their own objectives and criteria (``alt_*``)
    and their own rates: a 5 % cap arm runs at ``alt_cap_rate`` (by default 0.033 to 0.038, a
    different rate at every setting, never the 7 % cap arms' 0.05), and a 5 % budget arm at the
    rate its budget source (``budget_from``, read from the source's meta.json) ran at -- per head
    its budget target -- when it holds, at 1.2 times that rate when it does not; so its parity is
    1.0 or 1.2 only against the 5 % cap arm it took its budget from.  ``diverges``: arm -> the
    step at which its training diverges (``"<round tag>/<arm>"`` for one round only);
    ``not_trained``: arm -> the reason the training records for not training it."""

    def __init__(self, **kw):
        self.cap = kw.get("cap", lambda lr, c: 1.0 + _lg(lr) ** 2 + (_lg(c) - 1.0) ** 2)
        self.cap_holds = kw.get("cap_holds", lambda lr, c: True)
        self.cap_miss = kw.get("cap_miss")      # (lr, c) -> (n_dense, frac_over) on each side
        self.budget = kw.get("budget", lambda lr, c: 2.0 + _lg(lr) ** 2 + (_lg(c) - 1.0) ** 2)
        self.budget_holds = kw.get("budget_holds", lambda lr, c: True)
        self.alt_cap = kw.get("alt_cap", lambda lr, c: 1.5 + _lg(lr) ** 2 + (_lg(c) - 1.0) ** 2)
        self.alt_cap_holds = kw.get("alt_cap_holds", lambda lr, c: True)
        self.alt_cap_miss = kw.get("alt_cap_miss")
        self.alt_cap_rate = kw.get("alt_cap_rate", lambda lr, c: 0.035 + 0.002 * _lg(lr) + 0.0003 * _lg(c))
        self.alt_budget = kw.get("alt_budget", lambda lr, c: 2.5 + _lg(lr) ** 2 + (_lg(c) - 1.0) ** 2)
        self.alt_budget_holds = kw.get("alt_budget_holds", lambda lr, c: True)
        self.linear = kw.get("linear", lambda lr: 3.0 + _lg(lr) ** 2)
        self.path_factor = kw.get("path_factor", 1.01)
        self.capacity_factor = kw.get("capacity_factor", 1.02)
        self.kl_cap = kw.get("kl_cap", {"KA": 0.2, "KN": 0.01})
        self.kl_lin = kw.get("kl_lin", {"KA": 0.001, "KN": 0.0001})
        self.kl_lin_full = kw.get("kl_lin_full", {"KA": 0.001, "KN": 0.0001})
        self.diverges = kw.get("diverges", {})
        self.not_trained = kw.get("not_trained", {})
        self.budget_rate = kw.get("budget_rate", lambda lr, c: 0.05 if self.budget_holds(lr, c) else 0.06)
        self.basis_of = kw.get("basis_of", lambda round_name: 0)

    @staticmethod
    def _rates(rate: float, n_dense: int = 0, frac_over: float = 0.0, heads: int = 2) -> dict:
        return {"rate_mean": rate, "rate_max": rate, "frac_over_cap": frac_over, "n_dense": n_dense,
                "n_neurons": 64 * heads, "rate_head": [rate] * heads}

    @staticmethod
    def source_rate(rsess, source: str) -> float:
        """The mean rate the budget source ``"<round>:<arm>"`` ran at, from its meta.json."""
        experiment, arm = source.split(":")
        meta = read_json(RunPaths.make(rsess.paths.out_root, experiment).arm_meta(rsess.cfg.seeds[0], arm))
        return meta["heldout_rates"]["q"]["rate_mean"]

    def meta(self, rsess, spec: ArmSpec) -> dict:
        lr, c = spec.lr_scale, spec.cap_coef
        alt = spec.name.startswith("c5")
        target = 0.05                                   # the budget per head: the 7 % cap arms run at 0.05
        if spec.activation != "relu":
            objective = self.linear(lr)
            rates = {side: self._rates(math.nan) for side in SIDES}
        elif spec.budget_from is not None:
            objective = (self.alt_budget if alt else self.budget)(lr, c)
            if alt:
                target = self.source_rate(rsess, spec.budget_from)
                rate = target * (1.0 if self.alt_budget_holds(lr, c) else 1.2)
            else:
                rate = self.budget_rate(lr, c)
            rates = {side: self._rates(rate) for side in SIDES}
        else:
            holds = (self.alt_cap_holds if alt else self.cap_holds)(lr, c)
            miss = self.alt_cap_miss if alt else self.cap_miss
            n_dense, frac_over = (0 if holds else 1, 0.0) if miss is None else miss(lr, c)
            objective = (self.alt_cap if alt else self.cap)(lr, c) * {"path": self.path_factor,
                                                                      "kap": self.capacity_factor}.get(
                spec.name.rstrip("0123456789"), 1.0)
            rate = self.alt_cap_rate(lr, c) if alt else 0.05
            rates = {side: self._rates(rate, n_dense=n_dense, frac_over=frac_over) for side in SIDES}
        meta = {"arm": spec.name, "steps": rsess.cfg.train.max_steps, "cap_coef": c,
                "settings": {"lr_factor": lr, "coef": c, "source": "config"}, "heldout_loss": objective,
                "heldout_pattern_kl": objective / 2, "heldout_output_nmse": objective / 2, "heldout_rates": rates}
        tag = rsess.cfg.name.split("__pilot_")[1]
        step = self.diverges.get(f"{tag}/{spec.name}", self.diverges.get(spec.name))
        if step is not None:  # as train._finalize_phase writes it for a diverged arm
            meta.update(steps=step, heldout_loss=math.nan, heldout_pattern_kl=math.nan, heldout_output_nmse=math.nan,
                        heldout_rates=None, diverged={"step": step, "error": f"arm {spec.name}, step {step}: non-finite "
                                                                            "loss (simulated)"})
        if spec.name in self.not_trained:  # as train._finalize_phase writes it for an arm it did not train
            meta.update(steps=0, heldout_loss=math.nan, heldout_pattern_kl=math.nan, heldout_output_nmse=math.nan,
                        heldout_rates=None, not_trained={"reason": self.not_trained[spec.name]})
        if spec.budget_from is not None:
            meta["budget"] = {"source": spec.budget_from, **{side: {"target": [target, target]} for side in SIDES}}
        return meta

    def kl(self, rsess, arm: str) -> dict:
        if arm.startswith("cap_"):
            return dict(self.kl_cap)
        return dict(self.kl_lin_full if rsess.cfg.name.endswith("__pilot_lin") else self.kl_lin)


def _basis_tensors(variant: int) -> dict[str, torch.Tensor]:
    """The tensors of an ICA basis of the tiny geometry (2 heads, d_head 16; float64 as
    ``init_ica.fit_basis`` makes them), drawn from ``variant``."""
    gen = torch.Generator().manual_seed(1000 + variant)
    return {name: torch.randn(2, 16, 16, generator=gen, dtype=torch.float64) for name in ("M_k", "D_k", "M_q", "D_q")}


def _basis_sha(variant: int) -> str:
    """:func:`pilot.basis_sha256` recomputed by hand from its definition: for M_k, D_k, M_q, D_q
    the line "<name> <dtype> <shape>" and the bytes of the tensor."""
    h = hashlib.sha256()
    for name, t in _basis_tensors(variant).items():
        h.update(f"{name} torch.float64 (2, 16, 16)\n".encode() + t.numpy().tobytes())
    return h.hexdigest()


def _mock(monkeypatch, world: World) -> list[tuple[str, list[str], int | None]]:
    """Replace training and rule-6 measurement by ``world``; returns the log of rounds:
    (round tag, arms written, train.max_steps of the round).  Like ``train.run_training``, the
    first training of a round stores its basis (``world.basis_of``) with the round's identity,
    every arm gets its ``meta.json`` (one that diverged or was not trained with ``diverged`` /
    ``not_trained``) and every arm that ran a weight file, an arm that did not run none; nothing
    raises, and a finished arm is not trained again."""
    rounds = []

    def fake_training(rsess, seeds=None, phases=(1, 2), force=False, accept_blockers=False):
        assert seeds == [rsess.cfg.pilot.seed if rsess.cfg.pilot else rsess.cfg.seeds[0]] == rsess.cfg.seeds
        variant, basis = world.basis_of(rsess.cfg.name), rsess.paths.basis(seeds[0])
        if variant is not None and not basis.exists():
            basis.parent.mkdir(parents=True, exist_ok=True)
            atomic_torch_save(basis, {**_basis_tensors(variant), "info": {"seed": seeds[0]},
                                      "experiment": rsess.cfg.name, "config_sha256": rsess.sha})
        written = []
        for spec in rsess.cfg.arms:  # the budget sources of a round are arms of an earlier round
            path = rsess.paths.arm_meta(seeds[0], spec.name)
            if path.exists() and not force:
                continue
            meta = world.meta(rsess, spec)
            write_json(path, meta)
            weights = rsess.paths.weights(seeds[0], spec.name)
            if meta.get("diverged") or meta.get("not_trained"):
                weights.unlink(missing_ok=True)
            else:
                weights.write_bytes(b"weights of the mocked training")
            written.append(spec.name)
        rounds.append((rsess.cfg.name.split("__pilot_")[1], written, rsess.cfg.train.max_steps))
        return {}

    monkeypatch.setattr(train, "run_training", fake_training)
    monkeypatch.setattr(pilot, "_kl", lambda rsess, seed, arm, force: world.kl(rsess, arm))
    return rounds


def _round_cfg(tmp_path, name: str) -> dict:
    return read_json(RunPaths.make(tmp_path, name).config_json)["config"]


def _grid(prefix: str, lrs, coefs=None) -> list[str]:
    num = lambda x: f"{x:g}".replace(".", "p")  # noqa: E731
    if coefs is None:
        return [f"{prefix}_l{num(lr)}" for lr in lrs]
    return [f"{prefix}_l{num(lr)}_c{num(c)}" for lr in lrs for c in coefs]


# ---------------------------------------------------------------------------- names and configs
def test_round_config_is_the_experiment_with_the_rounds_arms_seed_and_steps():
    cfg = _cfg()
    cfg.train.max_steps = None
    arms = [pilot._variant(cfg.arm("A1"), "cap_l0p3_c100", 0.3, 100.0, role="x"),
            pilot._variant(cfg.arm("A2"), "bud_l3_c1", 3.0, 1.0, budget_from="exp__pilot_s1:cap_l0p3_c100"),
            pilot._variant(cfg.arm("LIN"), "lin_l10", 10.0, None)]
    rcfg = pilot.round_config(cfg, "s2", arms, 3)
    assert rcfg.name == "exp__pilot_s2" == pilot.round_name(cfg, "s2")
    assert rcfg.seeds == [100] and rcfg.train.max_steps == 3 and rcfg.pilot is None and rcfg.design == DesignCfg()
    assert rcfg.model == cfg.model and rcfg.data == cfg.data and rcfg.eval == cfg.eval
    assert dataclasses.replace(rcfg.train, max_steps=None) == cfg.train
    got = {a.name: (a.lr_scale, a.cap_coef, a.budget_from, a.seeds) for a in rcfg.arms}
    assert got == {"cap_l0p3_c100": (0.3, 100.0, None, None), "bud_l3_c1": (3.0, 1.0, "exp__pilot_s1:cap_l0p3_c100", None),
                   "lin_l10": (10.0, None, None, None)}
    # everything else is the role's arm
    assert dataclasses.replace(rcfg.arm("bud_l3_c1"), name="A2", lr_scale=1.0, cap_coef=None, budget_from="A1",
                               role=cfg.arm("A2").role) == cfg.arm("A2")
    assert [pilot._arm_name(f, lr, c) for f, lr, c in (("cap", 0.1, 1000.0), ("budget", 1.0, 0.1), ("linear", 10.0, None))] \
        == ["cap_l0p1_c1000", "bud_l1_c0p1", "lin_l10"]


def test_roles_of_the_pilot_and_configs_without_a_pilot_of_their_own(tmp_path):
    cfg = _cfg()
    roles = pilot._roles(cfg)
    assert {k: (v.name if isinstance(v, ArmSpec) else v) for k, v in roles.items()} == {
        "cap": "A1", "budget": "A2", "linear": "LIN", "path": "A4r2", "capacity": "K2", "path_rank": 2,
        "alt_cap": None, "alt_budget": None}
    alt = _cfg(arms=ALT_ARMS, design=ALT)
    assert {k: v.name for k, v in pilot._roles(alt).items() if k.startswith("alt_")} == {"alt_cap": "A1c5",
                                                                                         "alt_budget": "A2c5"}
    # the largest rank with both a path arm and a capacity control
    arms = tiny_arms() + [ArmSpec(name="A4r1", rate_cap=0.2, static_bias=True, dense_rank=1),
                          ArmSpec(name="K4", rate_cap=0.2, extra_neurons=5)]
    wide = _cfg(arms=arms, design=dataclasses.replace(FULL, path={1: "A4r1", 2: "A4r2"}, capacity={0: "K4"}))
    assert pilot._roles(wide)["path_rank"] is None and pilot._roles(wide)["path"] is None
    wide = _cfg(arms=arms, design=dataclasses.replace(FULL, path={1: "A4r1", 2: "A4r2"}, capacity={0: "K4", 1: "K2"}))
    assert pilot._roles(wide)["path_rank"] == 1 and pilot._roles(wide)["capacity"].name == "K2"
    no_pilot = tiny_cfg()
    with pytest.raises(ValueError, match="has no pilot of its own"):
        pilot.run_pilot(no_pilot, tmp_path)
    borrowed = tiny_cfg(name="b")
    borrowed.pilot = PilotCfg(source="exp")
    borrowed.validate()
    with pytest.raises(ValueError, match="come from the pilot of exp"):
        pilot.run_pilot(borrowed, tmp_path)
    with pytest.raises(ConfigError, match="a pilot of its own needs design.cap"):
        _cfg(design=DesignCfg(budget="A2"))
    assert not (tmp_path / "runs").exists()  # refused before anything was loaded or written


# ---------------------------------------------------------------------------- mocked training, 3 x 3 grid
def test_interior_choice_two_rounds_and_the_file(tmp_path, monkeypatch):
    rounds = _mock(monkeypatch, World())
    sess = _bare_session(tmp_path, _cfg())
    doc = pilot.pilot_on_session(sess)
    assert (gates.GRID_LR, gates.GRID_COEF) == ((0.3, 1.0, 3.0), (1.0, 10.0, 100.0))  # the real grid
    assert rounds == [("s1", _grid("cap", (0.3, 1, 3), (1, 10, 100)) + _grid("lin", (0.3, 1, 3)), 3),
                      ("s2", _grid("bud", (0.3, 1, 3), (1, 10, 100)) + ["path2", "kap2"], 3)]
    assert doc == read_json(sess.paths.pilot_choice_json)
    assert doc["cap"] == {"lr_factor": 1.0, "coef": 10.0, "experiment": "exp__pilot_s1", "arm": "cap_l1_c10",
                          "at_edge": False, "extended": False}
    assert doc["budget"] == {"lr_factor": 1.0, "coef": 10.0, "experiment": "exp__pilot_s2", "arm": "bud_l1_c10",
                             "at_edge": False, "extended": False}
    assert doc["linear"] == {"lr_factor": 1.0, "experiment": "exp__pilot_s1", "arm": "lin_l1", "at_edge": False,
                             "extended": False}
    assert doc["gate"] == {"blockers": [], "pending": [], "needs_full_lin": False, "clear": True}
    assert doc["complete"] is True and (doc["seed"], doc["steps"]) == (100, 3)
    assert doc["rounds"] == ["exp__pilot_s1", "exp__pilot_s2"]
    assert doc["basis_sha256"] == {"exp__pilot_s1": _basis_sha(0), "exp__pilot_s2": _basis_sha(0)}
    assert doc["eval"] == {"cap": {"KA": 0.2, "KN": 0.01}, "linear": {"KA": 0.001, "KN": 0.0001}, "linear_full": None}
    assert doc["roles"] == {"cap": "A1", "budget": "A2", "linear": "LIN", "path": "A4r2", "capacity": "K2",
                            "path_rank": 2, "alt_cap": None, "alt_budget": None, "rule6": True}
    # no 5 % pair in this design, and a setting held in every family: none of the new entries
    assert {k: doc[k] for k in ("alt_cap", "alt_budget", "cap_nearest", "alt_cap_nearest")} == dict.fromkeys(
        ("alt_cap", "alt_budget", "cap_nearest", "alt_cap_nearest"))
    assert doc["choices"]["alt_cap"] is None and doc["choices"]["alt_budget"] is None
    stamp = {k: v for k, v in sess.stamp().items() if k != "provenance"}
    assert {k: doc[k] for k in stamp} == stamp
    # one record per trained arm, with the numbers the gates read
    assert [(e["experiment"], e["arm"], e["family"]) for e in doc["arms"]] == (
        [("exp__pilot_s1", a, "cap") for a in _grid("cap", (0.3, 1, 3), (1, 10, 100))]
        + [("exp__pilot_s1", a, "linear") for a in _grid("lin", (0.3, 1, 3))]
        + [("exp__pilot_s2", "path2", "path"), ("exp__pilot_s2", "kap2", "capacity")]
        + [("exp__pilot_s2", a, "budget") for a in _grid("bud", (0.3, 1, 3), (1, 10, 100))])
    by_arm = {e["arm"]: e for e in doc["arms"]}
    assert by_arm["cap_l3_c100"] == {
        "experiment": "exp__pilot_s1", "arm": "cap_l3_c100", "family": "cap", "lr_factor": 3.0, "coef": 100.0,
        "objective": pytest.approx(1 + _lg(3) ** 2 + 1), "steps": 3, "holds": True,
        "pattern_kl": pytest.approx((1 + _lg(3) ** 2 + 1) / 2), "output_nmse": pytest.approx((1 + _lg(3) ** 2 + 1) / 2),
        "rate_mean": [0.05, 0.05], "n_dense": [0, 0], "frac_over": [0.0, 0.0]}
    assert by_arm["bud_l1_c1"]["active_ratio_stream"] == [1.0, 1.0] and by_arm["bud_l1_c1"]["head_ratio_max"] == [1.0, 1.0]
    assert by_arm["lin_l3"]["rate_mean"] is None and "coef" not in by_arm["lin_l3"]
    assert by_arm["path2"]["objective"] == pytest.approx(1.01) and by_arm["kap2"]["objective"] == pytest.approx(1.02)
    # stage 2: every budget arm takes the chosen cap arm's budget; path arm and control at its setting
    arms2 = {a["name"]: a for a in _round_cfg(tmp_path, "exp__pilot_s2")["arms"]}
    assert {a["budget_from"] for n, a in arms2.items() if n.startswith("bud_")} == {"exp__pilot_s1:cap_l1_c10"}
    assert {n: (a["lr_scale"], a["cap_coef"], a["dense_rank"], a["extra_neurons"]) for n, a in arms2.items()
            if not n.startswith("bud_")} == {"path2": (1.0, 10.0, 2, 0), "kap2": (1.0, 10.0, 0, 3)}
    table = pilot.format_table(doc)
    assert "cap_l1_c10  <- gewählt" in table and "bud_l1_c10  <- gewählt" in table and "lin_l1  <- gewählt" in table
    assert table.splitlines()[-2:] == [LEGEND, "Gate: frei"]


def test_a_choice_on_the_edge_extends_the_grid_once_in_its_direction(tmp_path, monkeypatch):
    """Cap arm best at the largest learning-rate factor: the column lr 10 is added (s1x), and the
    choice over base grid and extension is final even though it lies on the edge again."""
    world = World(cap=lambda lr, c: 5.0 - _lg(lr) + (_lg(c) - 1.0) ** 2)
    rounds = _mock(monkeypatch, world)
    doc = pilot.pilot_on_session(_bare_session(tmp_path, _cfg()))
    assert [(tag, names) for tag, names, _ in rounds] == [
        ("s1", _grid("cap", (0.3, 1, 3), (1, 10, 100)) + _grid("lin", (0.3, 1, 3))),
        ("s1x", _grid("cap", (10,), (1, 10, 100))),
        ("s2", _grid("bud", (0.3, 1, 3), (1, 10, 100)) + ["path2", "kap2"])]
    assert doc["cap"] == {"lr_factor": 10.0, "coef": 10.0, "experiment": "exp__pilot_s1x", "arm": "cap_l10_c10",
                          "at_edge": True, "extended": True}
    assert doc["choices"]["cap"] == {"final": True, "at_edge": True, "eligible": 12, "outside_grid": [],
                                     "extended": True}
    assert {a["budget_from"] for a in _round_cfg(tmp_path, "exp__pilot_s2")["arms"] if a["name"].startswith("bud_")} \
        == {"exp__pilot_s1x:cap_l10_c10"}
    assert doc["gate"]["clear"] is True


def test_a_corner_choice_adds_row_column_and_corner(tmp_path, monkeypatch):
    world = World(cap=lambda lr, c: 1.0 + (_lg(lr) - _lg(0.3)) ** 2 + (_lg(c) - 2.0) ** 2)
    rounds = _mock(monkeypatch, world)
    doc = pilot.pilot_on_session(_bare_session(tmp_path, _cfg()))
    assert rounds[1][:2] == ("s1x", _grid("cap", (0.1,), (1, 10, 100)) + _grid("cap", (0.3, 1, 3), (1000,))
                             + ["cap_l0p1_c1000"])
    assert doc["cap"] == {"lr_factor": 0.3, "coef": 100.0, "experiment": "exp__pilot_s1", "arm": "cap_l0p3_c100",
                          "at_edge": False, "extended": True}
    assert doc["choices"]["cap"]["eligible"] == 16


def test_the_linear_control_and_the_budget_arm_are_extended_on_their_own(tmp_path, monkeypatch):
    """Linear control best at the smallest factor: lin_l0p1 runs in s1x without any cap arm;
    budget arm best at the largest coefficient: the row coef 1000 runs in s2x with the same
    budget source."""
    world = World(linear=lambda lr: 3.0 + _lg(lr), budget=lambda lr, c: 2.0 + _lg(lr) ** 2 - _lg(c))
    rounds = _mock(monkeypatch, world)
    doc = pilot.pilot_on_session(_bare_session(tmp_path, _cfg()))
    assert [(tag, names) for tag, names, _ in rounds] == [
        ("s1", _grid("cap", (0.3, 1, 3), (1, 10, 100)) + _grid("lin", (0.3, 1, 3))),
        ("s1x", ["lin_l0p1"]),
        ("s2", _grid("bud", (0.3, 1, 3), (1, 10, 100)) + ["path2", "kap2"]),
        ("s2x", _grid("bud", (0.3, 1, 3), (1000,)))]
    assert doc["linear"] == {"lr_factor": 0.1, "experiment": "exp__pilot_s1x", "arm": "lin_l0p1", "at_edge": True,
                             "extended": True}
    assert doc["cap"]["extended"] is False and doc["cap"]["arm"] == "cap_l1_c10"
    assert doc["budget"] == {"lr_factor": 1.0, "coef": 1000.0, "experiment": "exp__pilot_s2x", "arm": "bud_l1_c1000",
                             "at_edge": True, "extended": True}
    assert {a["budget_from"] for a in _round_cfg(tmp_path, "exp__pilot_s2x")["arms"]} == {"exp__pilot_s1:cap_l1_c10"}
    assert doc["rounds"] == ["exp__pilot_s1", "exp__pilot_s1x", "exp__pilot_s2", "exp__pilot_s2x"]


def test_no_cap_setting_holds_gives_a_file_with_the_blocker(tmp_path, monkeypatch):
    """Rule 4: the cap holds at no setting of the base grid, and every setting misses it alike (one
    dense neuron per side): the grid is extended once towards the setting that misses least, the
    tie (0.3, 100) (the smaller factor, then the larger coefficient), a corner -- the column 0.1, the
    row 1000 and the new corner run in s1x.  The cap holds there neither: no choice, the blocker of
    rule 5, and ``cap_nearest`` is the next-best setting over the extended grid, (0.1, 1000) by the
    same tie-break, on its edge.  No budget to take: no stage 2, no rule 6."""
    rounds = _mock(monkeypatch, World(cap_holds=lambda lr, c: False))
    sess = _bare_session(tmp_path, _cfg())
    doc = pilot.pilot_on_session(sess)
    corner = _grid("cap", (0.1,), (1, 10, 100)) + _grid("cap", (0.3, 1, 3), (1000,)) + ["cap_l0p1_c1000"]
    assert [(tag, names) for tag, names, _ in rounds] == [
        ("s1", _grid("cap", (0.3, 1, 3), (1, 10, 100)) + _grid("lin", (0.3, 1, 3))), ("s1x", corner)]
    assert doc["cap"] is None and doc["budget"] is None and doc["linear"]["arm"] == "lin_l1"
    assert doc["cap_nearest"] == {"lr_factor": 0.1, "coef": 1000.0, "experiment": "exp__pilot_s1x",
                                  "arm": "cap_l0p1_c1000", "at_edge": True, "extended": True}
    assert doc["alt_cap_nearest"] is None and doc["alt_cap"] is None
    assert doc["choices"]["cap"] == {"final": True, "at_edge": False, "eligible": 0, "outside_grid": [],
                                     "extended": True}
    assert doc["gate"] == {"blockers": [NO_CAP], "pending": [], "needs_full_lin": False, "clear": False}
    assert doc["complete"] is True and doc["eval"] == {"cap": None, "linear": None, "linear_full": None}
    assert doc["roles"]["rule6"] is False
    assert read_json(sess.paths.pilot_choice_json) == doc
    # the arms of the file give the same next-best setting (collect recomputes it)
    again = gates.choose_setting([a for a in doc["arms"] if a["family"] == "cap"], holds=gates.cap_holds,
                                 nearness=gates.cap_nearness)
    assert again["chosen"] is None and again["final"] is True and again["nearest"]["arm"] == "cap_l0p1_c1000"
    table = pilot.format_table(doc)
    assert [line.split()[-3:] for line in table.splitlines() if "  <- " in line] == [
        ["exp__pilot_s1/lin_l1", "<-", "gewählt"], ["exp__pilot_s1x/cap_l0p1_c1000", "<-", "nächstbeste"]]
    assert table.splitlines()[-2:] == [LEGEND, f"Blocker: {NO_CAP}"]
    assert doc["basis_sha256"] == {"exp__pilot_s1": _basis_sha(0), "exp__pilot_s1x": _basis_sha(0)}


def test_without_a_held_setting_the_extension_follows_the_setting_that_misses_least(tmp_path, monkeypatch):
    """Rule 4 ("in Richtung der Einstellung erweitert, bei der der Deckel am wenigsten verfehlt wird: die
    wenigsten dichten Neuronen, bei Gleichstand der kleinste größere der beiden Anteile über dem
    1,15-Fachen des Deckels"): every setting has a dense neuron per side except (3, 1), which has none
    and 2 % above 1.15 x cap -- it misses least although its objective is the worst.  It lies in a
    corner: the column of the factor 10, the row of the coefficient 0.1 and the corner (10, 0.1) run.
    There (10, 1) misses less still (1.5 %): it is the next-best setting.  If (10, 10) of the extension
    holds, it is chosen instead."""
    def miss(lr, c):
        return {(3.0, 1.0): (0, 0.02), (10.0, 1.0): (0, 0.015)}.get((lr, c), (1, 0.0))

    world = World(cap_miss=miss, cap=lambda lr, c: 9.0 if (lr, c) == (3.0, 1.0) else 1.0 + _lg(lr) ** 2)
    rounds = _mock(monkeypatch, world)
    doc = pilot.pilot_on_session(_bare_session(tmp_path, _cfg()))
    assert rounds[1][:2] == ("s1x", _grid("cap", (10,), (1, 10, 100)) + _grid("cap", (0.3, 1, 3), (0.1,))
                             + ["cap_l10_c0p1"])
    assert doc["cap"] is None and doc["gate"]["blockers"] == [NO_CAP]
    assert doc["cap_nearest"] == {"lr_factor": 10.0, "coef": 1.0, "experiment": "exp__pilot_s1x", "arm": "cap_l10_c1",
                                  "at_edge": True, "extended": True}
    by_arm = {e["arm"]: e for e in doc["arms"]}
    assert by_arm["cap_l3_c1"]["n_dense"] == [0, 0] and by_arm["cap_l3_c1"]["frac_over"] == [0.02, 0.02]
    assert by_arm["cap_l3_c1"]["holds"] is False
    # a setting of the extension holds: it is chosen, the next-best setting is gone, stage 2 runs
    world = World(cap_miss=lambda lr, c: (0, 0.0) if (lr, c) == (10.0, 10.0) else miss(lr, c))
    rounds = _mock(monkeypatch, world)
    doc = pilot.pilot_on_session(_bare_session(tmp_path / "b", _cfg()))
    assert doc["cap"] == {"lr_factor": 10.0, "coef": 10.0, "experiment": "exp__pilot_s1x", "arm": "cap_l10_c10",
                          "at_edge": True, "extended": True}
    assert doc["cap_nearest"] is None and doc["gate"]["clear"] is True
    assert [tag for tag, _, _ in rounds] == ["s1", "s1x", "s2"]


def _assert_recomputed(doc: dict) -> None:
    """Every family of ``doc`` (``pilot_choice.json`` as read back) recomputed from the arms of the
    file with the rule of its family (``gates.choose_family``) is the file's: the chosen setting,
    for a cap family the next-best setting, and final, at the edge, eligible, outside the grid."""
    pick = lambda a: None if a is None else (a["experiment"], a["arm"], a["lr_factor"], a.get("coef"))  # noqa: E731
    families = [family for family in gates.PILOT_FAMILIES if doc["choices"][family] is not None]
    assert families == [family for family in gates.PILOT_FAMILIES
                        if any(a["family"] == family for a in doc["arms"])]
    for family in families:
        choice = gates.choose_family(family, [a for a in doc["arms"] if a["family"] == family])
        assert pick(choice["chosen"]) == pick(doc[family]), family
        if family in ("cap", "alt_cap"):
            nearest = choice["nearest"] if choice["chosen"] is None and choice["final"] else None
            assert pick(nearest) == pick(doc[f"{family}_nearest"]), family
        summary = doc["choices"][family]
        assert (choice["final"], choice["at_edge"], choice["eligible"], choice["outside_grid"]) == (
            summary["final"], summary["at_edge"], summary["eligible"], summary["outside_grid"]), family


def test_a_choice_held_only_in_the_fallback_extension_is_recomputed_from_the_file_by_its_rule(tmp_path, monkeypatch):
    """Rule 4: nothing holds on the base grid of either cap.  The 7 % cap misses least at (3, 10)
    (no dense neuron, 2 % above 1.15 x cap), on the edge: the column 10 runs, and the cap holds at
    (10, 10) there.  The 5 % cap misses least at (0.3, 1), a corner: the column 0.1, the row 0.1
    and the corner (0.1, 0.1) run, and the 5 % cap holds at (0.3, 0.1).  Both are chosen from s1x,
    the budget arms take their budgets there.  Recomputed from the arms of the file with the rule
    of each family, every choice is the pilot's; without the nearness of rule 4 (the rule of the
    budget families) the arms of the extension lie outside the grid and nothing is chosen."""
    world = World(cap_miss=lambda lr, c: {(10.0, 10.0): (0, 0.0), (3.0, 10.0): (0, 0.02)}.get((lr, c), (1, 0.0)),
                  alt_cap_miss=lambda lr, c: {(0.3, 0.1): (0, 0.0), (0.3, 1.0): (0, 0.02)}.get((lr, c), (1, 0.0)))
    rounds = _mock(monkeypatch, world)
    sess = _bare_session(tmp_path, _cfg(arms=ALT_ARMS, design=ALT))
    pilot.pilot_on_session(sess)
    doc = read_json(sess.paths.pilot_choice_json)
    assert [(tag, set(names)) for tag, names, _ in rounds[:2]] == [
        ("s1", set(_grid("cap", (0.3, 1, 3), (1, 10, 100)) + _grid("c5cap", (0.3, 1, 3), (1, 10, 100))
                   + _grid("lin", (0.3, 1, 3)))),
        ("s1x", set(_grid("cap", (10,), (1, 10, 100)) + _grid("c5cap", (0.1,), (1, 10, 100))
                    + _grid("c5cap", (0.3, 1, 3), (0.1,)) + ["c5cap_l0p1_c0p1"]))]
    assert [tag for tag, _, _ in rounds] == ["s1", "s1x", "s2"]
    assert doc["cap"] == {"lr_factor": 10.0, "coef": 10.0, "experiment": "exp__pilot_s1x", "arm": "cap_l10_c10",
                          "at_edge": True, "extended": True}
    assert doc["alt_cap"] == {"lr_factor": 0.3, "coef": 0.1, "experiment": "exp__pilot_s1x", "arm": "c5cap_l0p3_c0p1",
                              "at_edge": True, "extended": True}
    assert doc["cap_nearest"] is None and doc["alt_cap_nearest"] is None
    for family in ("cap", "alt_cap"):
        assert doc["choices"][family] == {"final": True, "at_edge": True, "eligible": 1, "outside_grid": [],
                                          "extended": True}
    s2 = {a["name"]: a for a in _round_cfg(tmp_path, "exp__pilot_s2")["arms"]}
    assert {a["budget_from"] for n, a in s2.items() if n.startswith("bud_")} == {"exp__pilot_s1x:cap_l10_c10"}
    assert {a["budget_from"] for n, a in s2.items() if n.startswith("c5bud_")} == {"exp__pilot_s1x:c5cap_l0p3_c0p1"}
    assert (s2["path2"]["lr_scale"], s2["path2"]["cap_coef"]) == (10.0, 10.0)
    assert doc["gate"] == {"blockers": [], "pending": [], "needs_full_lin": False, "clear": True}
    _assert_recomputed(doc)
    for family, extension in (("cap", [(10.0, 1.0), (10.0, 10.0), (10.0, 100.0)]),
                              ("alt_cap", [(0.1, 1.0), (0.1, 10.0), (0.1, 100.0), (0.3, 0.1), (1.0, 0.1), (3.0, 0.1),
                                           (0.1, 0.1)])):
        plain = gates.choose_setting([a for a in doc["arms"] if a["family"] == family], holds=gates.cap_holds)
        assert plain["chosen"] is None and plain["nearest"] is None and plain["eligible"] == 0
        assert sorted((s["lr_factor"], s["coef"]) for s in plain["outside_grid"]) == sorted(extension)


def test_the_next_best_settings_are_recomputed_from_the_file_by_their_rule(tmp_path, monkeypatch):
    """Rule 4: neither cap holds anywhere.  The 7 % cap misses least at (1, 10), inside: no
    extension, ``cap_nearest`` (1, 10).  The 5 % cap misses least at (3, 100), a corner: the
    column 10, the row 1000 and the corner (10, 1000) run, miss more, and ``alt_cap_nearest``
    stays (3, 100), now inside the extended grid.  Both recompute from the file by the rule of
    their family; without the nearness there is no next-best setting at all."""
    world = World(cap_miss=lambda lr, c: (0, 0.02) if (lr, c) == (1.0, 10.0) else (1, 0.0),
                  alt_cap_miss=lambda lr, c: (0, 0.02) if (lr, c) == (3.0, 100.0) else (1, 0.0))
    rounds = _mock(monkeypatch, world)
    sess = _bare_session(tmp_path, _cfg(arms=ALT_ARMS, design=ALT))
    pilot.pilot_on_session(sess)
    doc = read_json(sess.paths.pilot_choice_json)
    assert [(tag, set(names)) for tag, names, _ in rounds][1:] == [
        ("s1x", set(_grid("c5cap", (10,), (1, 10, 100)) + _grid("c5cap", (0.3, 1, 3), (1000,)) + ["c5cap_l10_c1000"]))]
    assert doc["cap"] is None and doc["alt_cap"] is None and doc["budget"] is None and doc["alt_budget"] is None
    assert doc["cap_nearest"] == {"lr_factor": 1.0, "coef": 10.0, "experiment": "exp__pilot_s1", "arm": "cap_l1_c10",
                                  "at_edge": False, "extended": False}
    assert doc["alt_cap_nearest"] == {"lr_factor": 3.0, "coef": 100.0, "experiment": "exp__pilot_s1",
                                      "arm": "c5cap_l3_c100", "at_edge": False, "extended": True}
    assert doc["gate"]["blockers"] == [NO_CAP, NO_ALT_CAP]
    _assert_recomputed(doc)
    for family in ("cap", "alt_cap"):
        plain = gates.choose_setting([a for a in doc["arms"] if a["family"] == family], holds=gates.cap_holds)
        assert plain["chosen"] is None and plain["nearest"] is None


def test_blockers_of_rule_5(tmp_path, monkeypatch):
    world = World(budget_holds=lambda lr, c: False, path_factor=1.06, capacity_factor=1.05)
    _mock(monkeypatch, world)
    doc = pilot.pilot_on_session(_bare_session(tmp_path, _cfg()))
    assert doc["budget"] is None and doc["cap"]["arm"] == "cap_l1_c10"
    assert doc["gate"] == {"blockers": [NO_BUDGET, PATH_ABOVE], "pending": [], "needs_full_lin": False, "clear": False}


def test_the_basis_hash_is_over_the_tensors_not_the_file(tmp_path):
    """``pilot.basis_sha256``: SHA-256 over M_k, D_k, M_q, D_q, each as "<name> <dtype> <shape>" and
    its bytes (recomputed by hand: :func:`_basis_sha`).  Two files with the same tensors and the
    identities of two rounds (experiment, config hash) have the same hash; one changed element,
    another dtype or another shape change it; no file: None."""
    assert pilot.BASIS_TENSORS == ("M_k", "D_k", "M_q", "D_q")  # what train.load_or_fit_basis stores
    a, b = tmp_path / "a.pt", tmp_path / "b.pt"
    atomic_torch_save(a, {**_basis_tensors(0), "info": {"seed": 100}, "experiment": "x__pilot_s1", "config_sha256": "1"})
    atomic_torch_save(b, {**_basis_tensors(0), "info": {"seed": 100}, "experiment": "x__pilot_s2", "config_sha256": "2"})
    assert a.read_bytes() != b.read_bytes()
    assert pilot.basis_sha256(a) == pilot.basis_sha256(b) == _basis_sha(0) != _basis_sha(1)
    changed = _basis_tensors(0)
    changed["D_q"][1, 2, 3] = torch.nextafter(changed["D_q"][1, 2, 3], torch.tensor(math.inf, dtype=torch.float64))
    for variant in (changed, {k: v.float() for k, v in _basis_tensors(0).items()},
                    {**_basis_tensors(0), "M_k": _basis_tensors(0)["M_k"].reshape(2, 256)}):
        atomic_torch_save(b, {**variant, "info": {"seed": 100}})
        assert pilot.basis_sha256(b) != _basis_sha(0)
    assert pilot.basis_sha256(tmp_path / "missing.pt") is None
    assert pilot.basis_blocker(100, {"r1": "a" * 64, "r2": "a" * 64}) is None
    assert pilot.basis_blocker(100, {"r1": "a" * 64, "r2": None}) == (
        "Die Runden des Piloten haben nicht dieselbe ICA-Basis (Seed 100): r1: Basis aaaaaaaaaaaa; r2: keine Basis "
        "(basis.pt fehlt).")


@pytest.mark.parametrize("variant, line", [
    (lambda name: 1 if name.endswith("__pilot_s2") else 0,
     f"Die Runden des Piloten haben nicht dieselbe ICA-Basis (Seed 100): exp__pilot_s1: Basis {_basis_sha(0)[:12]}; "
     f"exp__pilot_s2: Basis {_basis_sha(1)[:12]}."),
    (lambda name: None if name.endswith("__pilot_s2") else 0,
     f"Die Runden des Piloten haben nicht dieselbe ICA-Basis (Seed 100): exp__pilot_s1: Basis {_basis_sha(0)[:12]}; "
     "exp__pilot_s2: keine Basis (basis.pt fehlt)."),
])
def test_rounds_with_another_basis_need_a_decision(tmp_path, monkeypatch, variant, line):
    """Rule 5 (docs/praeregistrierung.md, section "Pilot und Kalibrierung"): the main grid does not
    start without a decision when the rounds of the pilot do not have the same ICA basis (all arms
    of a seed share it).  A round whose basis differs (planted) or that has none: the choice is
    written with ``basis_sha256`` per round and the blocker naming the rounds, the gate is not
    clear, and training needs --accept-pilot-blockers."""
    _mock(monkeypatch, World(basis_of=variant))
    sess = _bare_session(tmp_path, _cfg())
    doc = pilot.pilot_on_session(sess)
    assert doc["basis_sha256"]["exp__pilot_s1"] == _basis_sha(0)
    assert doc["basis_sha256"]["exp__pilot_s2"] == (None if variant("exp__pilot_s2") is None else _basis_sha(1))
    assert doc["cap"]["arm"] == "cap_l1_c10" and doc["budget"]["arm"] == "bud_l1_c10"  # the choices stand
    assert doc["gate"] == {"blockers": [line], "pending": [], "needs_full_lin": False, "clear": False}
    assert read_json(sess.paths.pilot_choice_json) == doc
    assert pilot.format_table(doc).splitlines()[-1] == f"Blocker: {line}"
    args = cli.build_parser().parse_args(["train", "--config", "c.yaml", "--out", str(tmp_path)])
    with pytest.raises(SystemExit, match=r"has blockers \['Die Runden des Piloten haben nicht dieselbe ICA-Basis"):
        cli.check_pilot_choice(sess.cfg, args)
    cli.check_pilot_choice(sess.cfg, cli.build_parser().parse_args(
        ["train", "--config", "c.yaml", "--out", str(tmp_path), "--accept-pilot-blockers"]))
    _, settings = train.resolve_settings(sess, sess.cfg.arms)
    with pytest.raises(RuntimeError, match=r"gate is not clear .*ICA-Basis.*--accept-pilot-blockers"):
        train._accepted_blockers(settings, False)
    assert train._accepted_blockers(settings, True) == [line]


def test_rule_2_holds_only_for_a_budget_arm_that_uses_its_budget():
    """Rule 2 as preregistered: parity (at most 102 % of the cap arm's active neurons per token on
    each side, at most 110 % of the budget per head) and the budget used (at least 95 % on each
    side, the bound of E2: ``endpoints.BUDGET_USED``).  Bounds inclusive; an unknown value never
    holds."""
    assert gates.ACTIVE_RATIO_STREAM_MIN == endpoints.BUDGET_USED == 0.95
    assert (gates.ACTIVE_RATIO_STREAM, gates.HEAD_RATIO) == (1.02, 1.10)
    holds = lambda stream, head=(1.0, 1.0): gates.parity_holds(  # noqa: E731
        {"active_ratio_stream": stream, "head_ratio_max": list(head)})
    assert holds([0.95, 1.02]) and holds([1.0, 1.0], (1.10, 0.0)) and holds(0.97)
    assert not holds([0.9499, 1.0]) and not holds([1.0, 0.94]) and not holds([0.0, 0.0])
    assert not holds([1.0, 1.0201]) and not holds([1.0, 1.0], (1.1001, 1.0))
    for unknown in (None, [], [1.0, math.nan], "1.0"):
        assert not holds(unknown)


def test_a_budget_setting_that_uses_less_than_95_percent_does_not_hold(tmp_path, monkeypatch):
    """The best budget setting by objective, (1, 10), uses 94 % of the cap arm's active neurons per
    token: it does not hold, and the choice is the best setting that keeps parity and uses at least
    95 % (every other uses 95.2 %): (3, 10), objective 2 + lg(3)^2 = 2.228 against 2 + lg(0.3)^2 =
    2.273 at (0.3, 10); it lies on the edge of the base grid, so the row lr 10 runs (objective 3 at
    best) and the choice stays, inside the extended grid.  When every setting uses less than 95 %,
    no budget setting holds: the blocker of rule 5."""
    rate = lambda lr, c: 0.047 if (lr, c) == (1.0, 10.0) else 0.0476  # noqa: E731  (cap arms: 0.05)
    rounds = _mock(monkeypatch, World(budget_rate=rate))
    doc = pilot.pilot_on_session(_bare_session(tmp_path, _cfg()))
    by_arm = {e["arm"]: e for e in doc["arms"]}
    assert by_arm["bud_l1_c10"]["active_ratio_stream"] == pytest.approx([0.94, 0.94], rel=1e-12)
    assert by_arm["bud_l1_c10"]["holds"] is False
    assert by_arm["bud_l1_c100"]["active_ratio_stream"] == pytest.approx([0.952, 0.952], rel=1e-12)
    assert all(e["holds"] is True for e in doc["arms"] if e["family"] == "budget" and e["arm"] != "bud_l1_c10")
    assert [tag for tag, _, _ in rounds] == ["s1", "s2", "s2x"]
    assert doc["budget"] == {"lr_factor": 3.0, "coef": 10.0, "experiment": "exp__pilot_s2", "arm": "bud_l3_c10",
                             "at_edge": False, "extended": True}
    assert doc["gate"]["clear"] is True
    _mock(monkeypatch, World(budget_rate=lambda lr, c: 0.0474))  # 94.8 % everywhere
    doc = pilot.pilot_on_session(_bare_session(tmp_path / "b", _cfg()))
    assert doc["budget"] is None and doc["gate"]["blockers"] == [NO_BUDGET]
    assert all(e["holds"] is False for e in doc["arms"] if e["family"] == "budget")


@pytest.mark.parametrize("full_reaches", [True, False])
def test_rule_6_runs_the_full_linear_control_when_the_short_one_misses(tmp_path, monkeypatch, full_reaches):
    world = World(kl_lin={"KA": 0.03, "KN": 0.0001},
                  kl_lin_full={"KA": 0.01, "KN": 0.0001} if full_reaches else {"KA": 0.01, "KN": 0.002})
    rounds = _mock(monkeypatch, world)
    cfg = _cfg()
    doc = pilot.pilot_on_session(_bare_session(tmp_path, cfg))
    assert rounds[-1] == ("lin", ["lin_l1"], cfg.train.max_steps)  # the full training length of the experiment
    assert doc["rounds"][-1] == "exp__pilot_lin"
    assert doc["eval"]["linear_full"] == world.kl_lin_full
    assert doc["gate"] == {"blockers": [] if full_reaches else [LIN_MISSES], "pending": [], "needs_full_lin": True,
                           "clear": full_reaches}
    assert [e["family"] for e in doc["arms"]][-1] == "linear_full"


def test_a_design_with_the_cap_role_only_applies_rules_1_and_4(tmp_path, monkeypatch):
    """The calibration: stage 1 without linear control, no stage 2, no rule 6."""
    rounds = _mock(monkeypatch, World())
    cfg = _cfg(arms=[ArmSpec(name="A1", rate_cap=0.07)], design=DesignCfg(cap="A1"))
    doc = pilot.pilot_on_session(_bare_session(tmp_path, cfg))
    assert rounds == [("s1", _grid("cap", (0.3, 1, 3), (1, 10, 100)), 3)]
    assert doc["cap"]["arm"] == "cap_l1_c10" and doc["budget"] is None and doc["linear"] is None
    assert doc["gate"] == {"blockers": [], "pending": [], "needs_full_lin": False, "clear": True}
    assert doc["roles"] == {"cap": "A1", "budget": None, "linear": None, "path": None, "capacity": None,
                            "path_rank": None, "alt_cap": None, "alt_budget": None, "rule6": False}
    assert doc["choices"]["budget"] is None and doc["choices"]["linear"] is None


def test_a_changed_stage_1_choice_is_refused_before_training_and_force_moves_the_rounds_aside(tmp_path, monkeypatch):
    """The configs of the rounds after stage 1 follow from its choice.  When that choice changes,
    the existing later round is refused before it trains, naming the round directories and
    --force; --force first moves every round directory of the pilot aside (kept) and then trains
    every round anew, so a forced rerun whose stage-1 choice changes ends with a choice instead of
    failing at the later round after retraining stage 1."""
    world = World()
    rounds = _mock(monkeypatch, world)
    sess = _bare_session(tmp_path, _cfg())
    assert pilot.pilot_on_session(sess)["cap"]["arm"] == "cap_l1_c10"
    # stage 1 reads differently now (its chosen arm got worse): s2 holds the budget of the old choice
    meta_path = RunPaths.make(tmp_path, "exp__pilot_s1").arm_meta(100, "cap_l1_c10")
    write_json(meta_path, {**read_json(meta_path), "heldout_loss": 2.0})
    del rounds[:]
    with pytest.raises(RuntimeError, match=r"pilot round exp__pilot_s2: .*another earlier choice.*exp__pilot_s1, .*"
                                           r"exp__pilot_s2.*--force, which moves them aside"):
        pilot.pilot_on_session(sess)
    assert [tag for tag, _, _ in rounds] == ["s1", "s1x"]  # s2 refused before it trained
    # a forced rerun in a world where stage 1 now prefers learning-rate factor 3
    world.cap = lambda lr, c: 1.0 + (_lg(lr) - _lg(3.0)) ** 2 + (_lg(c) - 1.0) ** 2
    del rounds[:]
    doc = pilot.pilot_on_session(sess, force=True)
    assert doc["cap"]["arm"] == "cap_l3_c10" and doc["gate"]["clear"]
    assert [tag for tag, _, _ in rounds] == ["s1", "s1x", "s2"]
    aside = sorted(d.name.split(".replaced-")[0] for d in (tmp_path / "runs").iterdir() if ".replaced-" in d.name)
    assert aside == ["exp__pilot_s1", "exp__pilot_s1x", "exp__pilot_s2"]


def test_a_round_that_trained_fewer_steps_than_pilot_steps_is_refused(tmp_path, monkeypatch):
    """A round trains ``train.total_steps``: at most one pass over the token pool.  A pool with
    fewer training sequences than the config plans would make the pilot silently shorter than
    ``pilot.steps``; the pilot refuses such an arm (and the config loader a ``pilot.steps`` above
    the planned training length, tests/test_configs.py)."""
    world = World()
    real = world.meta
    world.meta = lambda rsess, spec: {**real(rsess, spec), "steps": rsess.cfg.train.max_steps - 1}
    _mock(monkeypatch, world)
    sess = _bare_session(tmp_path, _cfg())
    with pytest.raises(RuntimeError, match=r"trained 2 steps, the round plans 3 \(pilot\.steps\)"):
        pilot.pilot_on_session(sess)
    assert not sess.paths.pilot_choice_json.exists()


def test_a_setting_without_objective_or_measurement_writes_no_file(tmp_path, monkeypatch):
    world = World(cap=lambda lr, c: math.nan if (lr, c) == (3.0, 100.0) else 1.0 + _lg(lr) ** 2)
    _mock(monkeypatch, world)
    sess = _bare_session(tmp_path, _cfg())
    with pytest.raises(RuntimeError, match=r"the settings \[\{'lr_factor': 3.0, 'coef': 100.0\}\] of family 'cap'"):
        pilot.pilot_on_session(sess)
    assert not sess.paths.pilot_choice_json.exists()
    _mock(monkeypatch, World(kl_cap={"KA": math.nan, "KN": 0.01}))
    sess = _bare_session(tmp_path / "b", _cfg())
    with pytest.raises(RuntimeError, match="pending items.*Messung von Deckel-Arm und LIN"):
        pilot.pilot_on_session(sess)
    assert not sess.paths.pilot_choice_json.exists()


def _without_provenance(doc: dict) -> dict:
    """The choice without its ``provenance`` (which records the time of the call)."""
    return {k: v for k, v in doc.items() if k != "provenance"}


def test_a_diverged_setting_has_delivered_and_the_pilot_goes_on(tmp_path, monkeypatch):
    """Rule 4: "Divergiert eine Einstellung ..., hat sie geliefert: Ihr Deckel oder ihre
    Budget-Parität hält nicht, und ihr Trainingsziel zählt nicht."  The setting with the smallest
    objective, (1, 10), diverges at step 20 (the training records it in its meta.json and goes on):
    its record has objective NaN, holds false and the divergence.  The choice is the best setting
    that ran, (3, 10) (1 + lg(3)^2 = 1.228 against 1 + lg(0.3)^2 = 1.274 at (0.3, 10)), on the
    edge: the column of the factor 10 runs (its best, (10, 10), is 2), and the choice stays,
    inside the extended grid.  The pilot runs to the end and writes the choice (the objective of
    the diverged arm as "NaN", the encoding of ``write_json``); a rerun trains nothing again and
    writes the same choice."""
    rounds = _mock(monkeypatch, World(diverges={"cap_l1_c10": 20}))
    sess = _bare_session(tmp_path, _cfg())
    doc = pilot.pilot_on_session(sess)
    assert [(tag, names) for tag, names, _ in rounds] == [
        ("s1", _grid("cap", (0.3, 1, 3), (1, 10, 100)) + _grid("lin", (0.3, 1, 3))),
        ("s1x", _grid("cap", (10,), (1, 10, 100))),
        ("s2", _grid("bud", (0.3, 1, 3), (1, 10, 100)) + ["path2", "kap2"])]
    by_arm = {e["arm"]: e for e in doc["arms"]}
    diverged = by_arm["cap_l1_c10"]
    assert diverged["objective"] == "NaN" and diverged["holds"] is False and diverged["steps"] == 20
    assert diverged["diverged"] == {"step": 20, "error": "arm cap_l1_c10, step 20: non-finite loss (simulated)"}
    assert doc["cap"] == {"lr_factor": 3.0, "coef": 10.0, "experiment": "exp__pilot_s1", "arm": "cap_l3_c10",
                          "at_edge": False, "extended": True}
    assert doc["choices"]["cap"] == {"final": True, "at_edge": False, "eligible": 11, "outside_grid": [],
                                     "extended": True}
    assert doc["gate"] == {"blockers": [], "pending": [], "needs_full_lin": False, "clear": True}
    assert _without_provenance(read_json(sess.paths.pilot_choice_json)) == _without_provenance(doc)
    # the arms as the file holds them (objective "NaN") give the same choice (collect recomputes it)
    again = gates.choose_setting([a for a in doc["arms"] if a["family"] == "cap"], holds=gates.cap_holds,
                                 nearness=gates.cap_nearness)
    assert again["chosen"]["arm"] == "cap_l3_c10" and again["final"] is True and again["eligible"] == 11
    assert {a["budget_from"] for a in _round_cfg(tmp_path, "exp__pilot_s2")["arms"] if a["name"].startswith("bud_")} \
        == {"exp__pilot_s1:cap_l3_c10"}
    row = next(line for line in pilot.format_table(doc).splitlines() if "/cap_l1_c10" in line)
    assert row.split()[3:5] == ["NaN", "nein"] and row.endswith("exp__pilot_s1/cap_l1_c10  (divergiert bei Schritt 20)")
    del rounds[:]
    again = pilot.pilot_on_session(sess)
    assert [names for _, names, _ in rounds] == [[], [], []]   # nothing trained again
    assert _without_provenance(again) == _without_provenance(doc)


def test_a_budget_arm_that_was_not_trained_has_delivered_and_does_not_hold(tmp_path, monkeypatch):
    """Rule 4, "oder wird sie wegen einer Divergenz nicht trainiert": the training records an arm it
    did not train (its budget source did not run) with ``not_trained``.  Its setting has delivered
    and does not hold; the budget choice is the best one that ran, (3, 10) (2.228 against 2.273 at
    (0.3, 10)), on the edge: the column of the factor 10 runs in s2x and the choice stays."""
    reason = "budget source exp__pilot_s1:cap_l1_c10 diverged (simulated)"
    rounds = _mock(monkeypatch, World(not_trained={"bud_l1_c10": reason}))
    doc = pilot.pilot_on_session(_bare_session(tmp_path, _cfg()))
    assert [tag for tag, _, _ in rounds] == ["s1", "s2", "s2x"]
    record = next(e for e in doc["arms"] if e["arm"] == "bud_l1_c10")
    assert record["objective"] == "NaN" and record["holds"] is False and record["steps"] == 0
    assert record["not_trained"] == {"reason": reason} and "active_ratio_stream" not in record
    assert doc["budget"] == {"lr_factor": 3.0, "coef": 10.0, "experiment": "exp__pilot_s2", "arm": "bud_l3_c10",
                             "at_edge": False, "extended": True}
    assert doc["gate"]["clear"] is True
    row = next(line for line in pilot.format_table(doc).splitlines() if "/bud_l1_c10" in line)
    assert row.split()[3:5] == ["NaN", "nein"] and row.endswith("(nicht trainiert)")


@pytest.mark.parametrize("not_trained", [{"reason": 7}, {"reason": None}, {"step": 3}, True, "divergence"],
                         ids=["number", "null", "no reason", "true", "text"])
def test_a_not_trained_record_without_the_text_of_its_reason_is_refused(tmp_path, monkeypatch, not_trained):
    """The training records an arm it did not train as ``not_trained: {"reason": <text>}``
    (docs W3b, interface 2); any other form is not read as a setting that delivered: the pilot
    stops with the arm's meta.json, before it writes a choice."""
    world = World()
    real = world.meta

    def meta(rsess, spec):
        out = real(rsess, spec)
        if spec.name == "bud_l1_c10":
            out.update(steps=0, heldout_loss=math.nan, heldout_rates=None, not_trained=not_trained)
        return out

    world.meta = meta
    _mock(monkeypatch, world)
    sess = _bare_session(tmp_path, _cfg())
    with pytest.raises(RuntimeError, match=r"bud_l1_c10.*meta\.json: not_trained is .*, not \{\"reason\": <text>\}"):
        pilot.pilot_on_session(sess)
    assert not sess.paths.pilot_choice_json.exists()


def test_a_diverged_path_arm_is_a_blocker_and_the_budget_arms_of_its_round_are_trained(tmp_path, monkeypatch):
    """In round s2 the path arm and the capacity control are phase 1, the budget arms phase 2; the
    path arm diverges.  The training goes on to phase 2 (the budget arms take their budget from the
    chosen cap arm of s1, which ran), so the budget choice stands.  Rule 5 compares the path arm's
    objective with the cap arm's; a diverged arm has none and is not trained again (section 12), so
    the gate gets a blocker instead of an item that would stay pending for ever."""
    rounds = _mock(monkeypatch, World(diverges={"path2": 2}))
    sess = _bare_session(tmp_path, _cfg())
    doc = pilot.pilot_on_session(sess)
    assert [tag for tag, _, _ in rounds] == ["s1", "s2"]
    by_arm = {e["arm"]: e for e in doc["arms"]}
    assert by_arm["path2"]["diverged"]["step"] == 2 and by_arm["path2"]["holds"] is False
    assert by_arm["path2"]["objective"] == "NaN" and by_arm["kap2"]["objective"] == pytest.approx(1.02)
    assert doc["budget"]["arm"] == "bud_l1_c10"
    assert all(e["holds"] is True for e in doc["arms"] if e["family"] == "budget")
    assert doc["gate"] == {"blockers": [PATH_DIVERGED], "pending": [], "needs_full_lin": False, "clear": False}
    assert sess.paths.pilot_choice_json.exists()
    lines = pilot.format_table(doc).splitlines()
    assert next(line for line in lines if "/path2" in line).endswith("(divergiert bei Schritt 2)")
    assert lines[-1] == f"Blocker: {PATH_DIVERGED}"


@pytest.mark.parametrize("diverges, blockers", [({"kap2": 1}, [CAPACITY_DIVERGED]),
                                                ({"path2": 2, "kap2": 1}, [PATH_DIVERGED, CAPACITY_DIVERGED])],
                         ids=["capacity control", "path arm and capacity control"])
def test_a_diverged_capacity_control_is_a_blocker_of_its_own(tmp_path, monkeypatch, diverges, blockers):
    """Rule 5 compares the capacity control's objective with the cap arm's as it does the path
    arm's; a capacity control that diverged has none and is not trained again (section 12): the
    gate names it, "Die Kapazitätskontrolle ist divergiert.", not the path arm, and the budget
    choice of the same round stands."""
    rounds = _mock(monkeypatch, World(diverges=diverges))
    doc = pilot.pilot_on_session(_bare_session(tmp_path, _cfg()))
    assert [tag for tag, _, _ in rounds] == ["s1", "s2"]
    by_arm = {e["arm"]: e for e in doc["arms"]}
    assert by_arm["kap2"]["diverged"]["step"] == 1 and by_arm["kap2"]["objective"] == "NaN"
    assert by_arm["kap2"]["holds"] is False
    if "path2" not in diverges:
        assert by_arm["path2"]["objective"] == pytest.approx(1.01)
    assert doc["budget"]["arm"] == "bud_l1_c10"
    assert doc["gate"] == {"blockers": blockers, "pending": [], "needs_full_lin": False, "clear": False}
    assert pilot.format_table(doc).splitlines()[-len(blockers):] == [f"Blocker: {b}" for b in blockers]


def test_rule_6_a_diverged_full_linear_run_is_a_blocker(tmp_path, monkeypatch):
    """Rule 6: "Verfehlt auch er die Schwelle ... oder divergiert er, startet das Hauptraster nicht
    ohne Rückfrage."  The short linear control misses 10 % of the cap arm's KL, the full run
    (round lin) diverges: a blocker, the choice is written."""
    world = World(kl_lin={"KA": 0.03, "KN": 0.0001}, diverges={"lin/lin_l1": 7})
    rounds = _mock(monkeypatch, world)
    cfg = _cfg()
    sess = _bare_session(tmp_path, cfg)
    doc = pilot.pilot_on_session(sess)
    assert rounds[-1] == ("lin", ["lin_l1"], cfg.train.max_steps)
    full = doc["arms"][-1]
    assert (full["family"], full["experiment"], full["diverged"]["step"]) == ("linear_full", "exp__pilot_lin", 7)
    assert doc["linear"]["arm"] == "lin_l1" and doc["eval"]["linear_full"] is None
    assert doc["gate"] == {"blockers": [FULL_LIN_DIVERGED], "pending": [], "needs_full_lin": True, "clear": False}
    assert sess.paths.pilot_choice_json.exists()


def test_a_linear_control_diverged_at_every_factor_is_a_blocker(tmp_path, monkeypatch):
    """Rule 6 needs the chosen linear control; when it diverged at every factor there is none, and
    the rule is not left out silently (as for a design without linear control): a blocker."""
    rounds = _mock(monkeypatch, World(diverges={"lin_l0p3": 5, "lin_l1": 5, "lin_l3": 5}))
    doc = pilot.pilot_on_session(_bare_session(tmp_path, _cfg()))
    assert [tag for tag, _, _ in rounds] == ["s1", "s2"]          # no extension of the linear control
    assert doc["linear"] is None and doc["choices"]["linear"]["final"] is True
    assert doc["choices"]["linear"]["eligible"] == 0 and doc["cap"]["arm"] == "cap_l1_c10"
    assert doc["roles"]["rule6"] is False and doc["eval"] == {"cap": None, "linear": None, "linear_full": None}
    assert doc["gate"] == {"blockers": [LIN_DIVERGED], "pending": [], "needs_full_lin": False, "clear": False}


def test_an_error_of_the_training_stops_the_pilot_as_it_is(tmp_path, monkeypatch):
    """The training records a divergence in the arm's meta.json and returns; what it raises is an
    error, which stops the pilot unchanged before it writes anything."""
    def failing(rsess, **kw):
        raise FloatingPointError("arm cap_l3_c1: loss is not finite at step 2")

    monkeypatch.setattr(train, "run_training", failing)
    sess = _bare_session(tmp_path, _cfg())
    with pytest.raises(FloatingPointError, match=r"arm cap_l3_c1: loss is not finite at step 2"):
        pilot.pilot_on_session(sess)
    assert not sess.paths.pilot_choice_json.exists()


def test_an_arm_without_its_record_or_a_budget_source_without_weights_stops_the_pilot(tmp_path, monkeypatch):
    """Never a silent gap: an arm of a round without ``meta.json`` after its training, and a chosen
    cap arm without weight file before stage 2 (its budget arms would not be trained, and only an
    arm not trained because of a divergence has delivered), stop the pilot with ``RuntimeError``
    before it writes a choice."""
    rounds = _mock(monkeypatch, World())
    mocked = train.run_training

    def losing(rsess, **kw):
        out = mocked(rsess, **kw)
        rsess.paths.arm_meta(100, "cap_l3_c100").unlink(missing_ok=True)
        return out

    monkeypatch.setattr(train, "run_training", losing)
    sess = _bare_session(tmp_path, _cfg())
    with pytest.raises(RuntimeError, match=r"cap_l3_c100/meta.json is missing after the training of round "
                                           r"exp__pilot_s1: train.run_training records every arm"):
        pilot.pilot_on_session(sess)
    assert not sess.paths.pilot_choice_json.exists()

    def no_weights(rsess, **kw):
        out = mocked(rsess, **kw)
        rsess.paths.weights(100, "cap_l1_c10").unlink(missing_ok=True)
        return out

    monkeypatch.setattr(train, "run_training", no_weights)
    del rounds[:]
    sess = _bare_session(tmp_path / "b", _cfg())
    with pytest.raises(RuntimeError, match=r"the chosen cap arm exp__pilot_s1/cap_l1_c10 has no weight file"):
        pilot.pilot_on_session(sess)
    assert [tag for tag, _, _ in rounds] == ["s1"] and not sess.paths.pilot_choice_json.exists()


# ---------------------------------------------------------------------------- the 5 % pair
def test_the_5_percent_pair_has_its_own_rounds_families_and_choices(tmp_path, monkeypatch):
    """Section 10: "Stufe 1: je Einstellung ein Arm mit Pro-Neuron-Deckel 7 % und einer mit Deckel
    5 %"; "Stufe 2: je Einstellung ein Budget-Arm, der sein Budget von dem nach Regel 1 gewählten
    Deckel-Arm nimmt, und einer, der es von dem für 5 % gewählten Deckel-Arm nimmt"; "Jede Familie
    ... wird für sich erweitert".  The 5 % cap is best at (0.3, 10), on the edge: only its column
    0.1 runs in s1x (the 7 % cap and the linear control are best inside); the choice stays.  The
    5 % budget arms take the budget of c5cap_l0p3_c10."""
    world = World(alt_cap=lambda lr, c: 1.0 + (_lg(lr) - _lg(0.3)) ** 2 + (_lg(c) - 1.0) ** 2)
    rounds = _mock(monkeypatch, world)
    sess = _bare_session(tmp_path, _cfg(arms=ALT_ARMS, design=ALT))
    doc = pilot.pilot_on_session(sess)
    assert [(tag, names) for tag, names, _ in rounds] == [
        ("s1", _grid("cap", (0.3, 1, 3), (1, 10, 100)) + _grid("c5cap", (0.3, 1, 3), (1, 10, 100))
         + _grid("lin", (0.3, 1, 3))),
        ("s1x", _grid("c5cap", (0.1,), (1, 10, 100))),
        ("s2", _grid("bud", (0.3, 1, 3), (1, 10, 100)) + ["path2", "kap2"] + _grid("c5bud", (0.3, 1, 3), (1, 10, 100)))]
    s1 = {a["name"]: a for a in _round_cfg(tmp_path, "exp__pilot_s1")["arms"]}
    s2 = {a["name"]: a for a in _round_cfg(tmp_path, "exp__pilot_s2")["arms"]}
    assert {(a["rate_cap"], a["budget_from"]) for n, a in s1.items() if n.startswith("c5cap_")} == {(0.1, None)}
    assert {a["budget_from"] for n, a in s2.items() if n.startswith("bud_")} == {"exp__pilot_s1:cap_l1_c10"}
    assert {(a["rate_cap"], a["init_rate"], a["budget_from"]) for n, a in s2.items() if n.startswith("c5bud_")} == {
        (None, 0.1, "exp__pilot_s1:c5cap_l0p3_c10")}
    assert doc["alt_cap"] == {"lr_factor": 0.3, "coef": 10.0, "experiment": "exp__pilot_s1", "arm": "c5cap_l0p3_c10",
                              "at_edge": False, "extended": True}
    assert doc["alt_budget"] == {"lr_factor": 1.0, "coef": 10.0, "experiment": "exp__pilot_s2",
                                 "arm": "c5bud_l1_c10", "at_edge": False, "extended": False}
    assert (doc["cap"]["arm"], doc["cap"]["extended"], doc["budget"]["arm"]) == ("cap_l1_c10", False, "bud_l1_c10")
    assert doc["cap_nearest"] is None and doc["alt_cap_nearest"] is None
    assert (doc["roles"]["alt_cap"], doc["roles"]["alt_budget"]) == ("A1c5", "A2c5")
    assert doc["choices"]["alt_cap"] == {"final": True, "at_edge": False, "eligible": 12, "outside_grid": [],
                                         "extended": True}
    assert doc["choices"]["alt_budget"] == {"final": True, "at_edge": False, "eligible": 9, "outside_grid": [],
                                            "extended": False}
    assert doc["gate"] == {"blockers": [], "pending": [], "needs_full_lin": False, "clear": True}
    by_arm = {e["arm"]: e for e in doc["arms"]}
    assert [by_arm[a]["family"] for a in ("c5cap_l0p1_c10", "c5bud_l3_c100")] == ["alt_cap", "alt_budget"]
    assert by_arm["c5bud_l1_c10"]["active_ratio_stream"] == [1.0, 1.0]   # against the chosen 5 % cap arm
    table = pilot.format_table(doc).splitlines()
    chosen = [line for line in table if line.endswith("<- gewählt")]
    assert [line.split()[-3] for line in chosen] == ["exp__pilot_s1/cap_l1_c10", "exp__pilot_s1/c5cap_l0p3_c10",
                                                      "exp__pilot_s1/lin_l1", "exp__pilot_s2/bud_l1_c10",
                                                      "exp__pilot_s2/c5bud_l1_c10"]
    assert chosen[1].startswith("Deckel 5 % ") and chosen[4].startswith("Budget 5 % ")
    assert table[-2:] == [LEGEND_ALT, "Gate: frei"]


def test_no_5_percent_setting_holds_gives_its_blockers(tmp_path, monkeypatch):
    """Rule 5: "wenn bei keiner Einstellung der Deckel (7 % oder 5 %) oder das Budget hält".  The 5 %
    cap holds nowhere and misses least at (1, 10), inside: no extension, ``alt_cap_nearest`` (1, 10),
    no 5 % budget arms in s2, the blocker of the 5 % cap.  Then the 5 % budget holds nowhere: its
    blocker."""
    world = World(alt_cap_miss=lambda lr, c: (0, 0.02) if (lr, c) == (1.0, 10.0) else (1, 0.0))
    rounds = _mock(monkeypatch, world)
    doc = pilot.pilot_on_session(_bare_session(tmp_path, _cfg(arms=ALT_ARMS, design=ALT)))
    assert [tag for tag, _, _ in rounds] == ["s1", "s2"]
    assert not any(name.startswith("c5bud_") for name in rounds[1][1])
    assert doc["alt_cap"] is None and doc["alt_budget"] is None and doc["choices"]["alt_budget"] is None
    assert doc["alt_cap_nearest"] == {"lr_factor": 1.0, "coef": 10.0, "experiment": "exp__pilot_s1",
                                      "arm": "c5cap_l1_c10", "at_edge": False, "extended": False}
    assert doc["cap"]["arm"] == "cap_l1_c10" and doc["cap_nearest"] is None
    assert doc["gate"] == {"blockers": [NO_ALT_CAP], "pending": [], "needs_full_lin": False, "clear": False}
    assert "c5cap_l1_c10  <- nächstbeste" in pilot.format_table(doc)
    rounds = _mock(monkeypatch, World(alt_budget_holds=lambda lr, c: False))
    doc = pilot.pilot_on_session(_bare_session(tmp_path / "b", _cfg(arms=ALT_ARMS, design=ALT)))
    assert doc["alt_cap"]["arm"] == "c5cap_l1_c10" and doc["alt_budget"] is None
    assert doc["choices"]["alt_budget"]["eligible"] == 0 and doc["budget"]["arm"] == "bud_l1_c10"
    assert doc["gate"]["blockers"] == [NO_ALT_BUDGET]


def test_the_5_percent_budget_arms_and_their_extension_take_and_are_measured_against_the_chosen_5_percent_cap_arm(
        tmp_path, monkeypatch):
    """Section 10, Stufe 2: the 5 % budget arms take their budget "von dem für 5 % gewählten
    Deckel-Arm", and rule 2 measures their parity against it -- in s2 and in their extension s2x
    (rule 4).  The 5 % cap is chosen at (0.3, 10) (s1; its column 0.1 runs in s1x and is worse) and
    runs at the mean rate 0.035 + 0.002 lg 0.3 + 0.0003 = 0.03425; the 7 % cap at (1, 10) at 0.05.  The
    5 % budget is best at (3, 100) on the base grid, a corner: the column 10, the row 1000 and the
    corner (10, 1000) run in s2x, and (10, 1000) is chosen there.  Every 5 % budget arm runs at its
    source's rate, so against c5cap_l0p3_c10 its active ratio is exactly 1 per side (against the
    7 % cap arm it would be 0.68 and none would hold)."""
    world = World(alt_cap=lambda lr, c: 1.0 + (_lg(lr) - _lg(0.3)) ** 2 + (_lg(c) - 1.0) ** 2,
                  alt_budget=lambda lr, c: 2.5 + (_lg(lr) - 1.0) ** 2 + (_lg(c) - 3.0) ** 2)
    rounds = _mock(monkeypatch, world)
    doc = pilot.pilot_on_session(_bare_session(tmp_path, _cfg(arms=ALT_ARMS, design=ALT)))
    extension = _grid("c5bud", (10,), (1, 10, 100)) + _grid("c5bud", (0.3, 1, 3), (1000,)) + ["c5bud_l10_c1000"]
    assert [tag for tag, _, _ in rounds] == ["s1", "s1x", "s2", "s2x"]
    assert set(rounds[3][1]) == set(extension)
    source = "exp__pilot_s1:c5cap_l0p3_c10"
    for tag in ("s2", "s2x"):
        arms = {a["name"]: a for a in _round_cfg(tmp_path, f"exp__pilot_{tag}")["arms"]}
        assert {(a["rate_cap"], a["init_rate"], a["budget_from"]) for n, a in arms.items() if n.startswith("c5bud_")} \
            == {(None, 0.1, source)}, tag
    assert doc["alt_cap"]["arm"] == "c5cap_l0p3_c10" and doc["cap"]["arm"] == "cap_l1_c10"
    rate = 0.035 + 0.002 * math.log10(0.3) + 0.0003
    by_arm = {e["arm"]: e for e in doc["arms"]}
    assert by_arm["c5cap_l0p3_c10"]["rate_mean"] == [pytest.approx(rate, rel=1e-12)] * 2
    c5bud = [e for e in doc["arms"] if e["family"] == "alt_budget"]
    assert len(c5bud) == 16 and {e["experiment"] for e in c5bud} == {"exp__pilot_s2", "exp__pilot_s2x"}
    for e in c5bud:
        assert e["rate_mean"] == [pytest.approx(rate, rel=1e-12)] * 2, e["arm"]
        assert (e["active_ratio_stream"], e["head_ratio_max"], e["holds"]) == ([1.0, 1.0], [1.0, 1.0], True), e["arm"]
    assert all(e["active_ratio_stream"] == [1.0, 1.0] for e in doc["arms"] if e["family"] == "budget")
    assert doc["alt_budget"] == {"lr_factor": 10.0, "coef": 1000.0, "experiment": "exp__pilot_s2x",
                                 "arm": "c5bud_l10_c1000", "at_edge": True, "extended": True}
    assert doc["choices"]["alt_budget"] == {"final": True, "at_edge": True, "eligible": 16, "outside_grid": [],
                                            "extended": True}
    assert doc["budget"] == {"lr_factor": 1.0, "coef": 10.0, "experiment": "exp__pilot_s2", "arm": "bud_l1_c10",
                             "at_edge": False, "extended": False}
    assert doc["gate"]["clear"] is True


def test_the_pilot_inputs_leave_out_what_may_change_after_the_pilot():
    """``pilot_inputs`` is an explicit list of sections: the switches of the decision rule (section
    ``rule``, decided up to the first step of the main grid) are not among them, so changing one
    changes the config hash and leaves the pilot's choice valid.  The arms of the 5 % pair are
    roles of the pilot: changing one invalidates it."""
    from dauerfeuer.config import RULE_VALUES

    cfg = _cfg(arms=ALT_ARMS, design=ALT)
    inputs = pilot.pilot_inputs(cfg)
    assert set(inputs) == {"name", "model", "data", "train", "eval", "pilot", "roles", "student_format",
                           "trainer_format"}
    assert set(inputs["roles"]) == {"cap", "budget", "linear", "path", "capacity", "path_rank", "alt_cap", "alt_budget"}
    sha = pilot.pilot_inputs_sha256(cfg)
    for key, values in RULE_VALUES.items():
        other = dataclasses.replace(cfg, rule=dataclasses.replace(cfg.rule, **{key: values[1]}))
        other.validate()
        assert config_sha(other) != config_sha(cfg) and pilot.pilot_inputs_sha256(other) == sha, key
    changed = dataclasses.replace(cfg, arms=[dataclasses.replace(a, rate_cap=0.15) if a.name == "A1c5" else a
                                             for a in cfg.arms])
    changed.validate()
    assert pilot.pilot_inputs_sha256(changed) != sha


@pytest.mark.parametrize("design", ["FULL", "ALT", "cap only"])
def test_the_pilot_inputs_written_out_by_hand(design):
    """``pilot_inputs`` from its definition: the sections, and the role arms as ``asdict`` without
    their seeds -- cap, budget, linear, path and capacity always (None where the design has none),
    the 5 % pair only in a design that has it; a design without the pair thus has the inputs, and
    the hash, it had before the pilot trained the pair, and its pilot_choice.json stays valid.
    The hash is SHA-256 of the JSON with sorted keys."""
    from dauerfeuer.neurons import STUDENT_FORMAT
    from dauerfeuer.train import TRAINER_FORMAT

    cfg = {"FULL": lambda: _cfg(), "ALT": lambda: _cfg(arms=ALT_ARMS, design=ALT),
           "cap only": lambda: _cfg(design=DesignCfg(cap="A1"))}[design]()
    role = lambda name: {**dataclasses.asdict(cfg.arm(name)), "seeds": None}  # noqa: E731
    if design == "cap only":
        roles = {"cap": role("A1"), "budget": None, "linear": None, "path": None, "capacity": None, "path_rank": None}
    else:
        roles = {"cap": role("A1"), "budget": role("A2"), "linear": role("LIN"), "path": role("A4r2"),
                 "capacity": role("K2"), "path_rank": 2}
    if design == "ALT":
        roles.update(alt_cap=role("A1c5"), alt_budget=role("A2c5"))
    expected = {"name": "exp", "model": dataclasses.asdict(cfg.model), "data": dataclasses.asdict(cfg.data),
                "train": dataclasses.asdict(cfg.train), "eval": dataclasses.asdict(cfg.eval),
                "pilot": dataclasses.asdict(cfg.pilot), "roles": roles, "student_format": STUDENT_FORMAT,
                "trainer_format": TRAINER_FORMAT}
    assert pilot.pilot_inputs(cfg) == expected
    assert pilot.pilot_inputs_sha256(cfg) == hashlib.sha256(
        json.dumps(expected, sort_keys=True, default=str).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------- settings in training
def _choice(sess, cap=(1.0, 10.0), budget=(3.0, 100.0), linear=0.3, blockers=(), roles=None) -> dict:
    """A pilot choice for ``sess`` as the pilot writes it (only the keys training reads; ``roles``
    only when given)."""
    entry = lambda s: None if s is None else {"lr_factor": s[0], "coef": s[1]}  # noqa: E731
    doc = {**sess.stamp(), "pilot_inputs_sha256": pilot.pilot_inputs_sha256(sess.cfg), "seed": 100, "steps": 3,
           "complete": True, "cap": entry(cap), "budget": entry(budget),
           "linear": None if linear is None else {"lr_factor": linear},
           "gate": {"blockers": list(blockers), "pending": [], "needs_full_lin": False, "clear": not blockers}}
    if roles is not None:
        doc["roles"] = roles
    write_json(sess.paths.pilot_choice_json, doc)
    return doc


def test_resolve_settings_by_family(tmp_path):
    sess = _bare_session(tmp_path, _cfg())
    _choice(sess)
    specs, settings = train.resolve_settings(sess, sess.cfg.arms)
    got = {s.name: (s.lr_scale, s.cap_coef) for s in specs}
    assert got == {"A1": (1.0, 10.0), "A3": (1.0, 10.0), "A4r2": (1.0, 10.0), "K2": (1.0, 10.0), "LIN": (0.3, None),
                   "A2": (3.0, 100.0), "A2dense": (3.0, 100.0)}
    assert settings["arms"]["LIN"] == {"lr_factor": 0.3, "coef": None, "entry": "linear"}
    assert settings["arms"]["A2dense"]["entry"] == "budget" and settings["arms"]["K2"]["entry"] == "cap"
    assert settings["source"] == "pilot_choice" and settings["unchosen"] == []
    assert settings["file"] == str(sess.paths.pilot_choice_json)
    # no budget entry (a design without budget arm): the cap setting; no linear entry: the cap's factor
    _choice(sess, budget=None, linear=None)
    specs, settings = train.resolve_settings(sess, sess.cfg.arms)
    assert {s.name: (s.lr_scale, s.cap_coef) for s in specs}["A2"] == (1.0, 10.0)
    assert settings["arms"]["A2"]["entry"] == "cap" and settings["arms"]["LIN"] == {"lr_factor": 1.0, "coef": None,
                                                                                     "entry": "cap"}
    # no cap setting held: every arm keeps the config's base values and is listed as unchosen
    _choice(sess, cap=None, budget=None, linear=0.3, blockers=[NO_CAP])
    specs, settings = train.resolve_settings(sess, sess.cfg.arms)
    assert {s.name: (s.lr_scale, s.cap_coef) for s in specs}["A1"] == (1.0, sess.cfg.train.cap_coef)
    assert settings["unchosen"] == ["A1", "A3", "A4r2", "K2", "A2", "A2dense"]
    assert settings["arms"]["LIN"]["entry"] == "linear"
    with pytest.raises(RuntimeError, match=r"Bei keiner Einstellung hält der Deckel\..*no setting chosen by the "
                                           r"pilot for the arms \['A1', 'A3', 'A4r2', 'K2', 'A2', 'A2dense'\]"):
        train._accepted_blockers(settings, False)
    # the digest is the mapping arm -> (factor, coefficient)
    _choice(sess)
    a = train.resolve_settings(sess, sess.cfg.arms)[1]["sha256"]
    _choice(sess, budget=(3.0, 10.0))
    assert train.resolve_settings(sess, sess.cfg.arms)[1]["sha256"] != a


def test_budget_arms_on_the_cap_setting_are_a_decision_when_the_pilot_had_a_budget_arm(tmp_path):
    """``budget`` null in a pilot choice has three meanings.  The design has no budget arm (roles:
    budget null; e.g. the calibration's pilot used by configs/qwen3_arm2.yaml): the budget arms
    take the cap setting, entry "cap", no further line.  No cap setting held: every arm is
    unchosen (see test_resolve_settings_by_family).  The pilot had a budget arm and no budget
    setting held: the budget arms train at the cap arm's setting, entry "cap_fallback", and the
    accepted blockers name them -- that setting was never tried on a budget arm."""
    sess = _bare_session(tmp_path, _cfg())
    roles = {"cap": "A1", "budget": "A2", "linear": "LIN", "path": "A4r2", "capacity": "K2", "path_rank": 2,
             "rule6": True}
    _choice(sess, budget=None, blockers=[NO_BUDGET], roles=roles)
    specs, settings = train.resolve_settings(sess, sess.cfg.arms)
    assert {s.name: (s.lr_scale, s.cap_coef) for s in specs}["A2dense"] == (1.0, 10.0)
    assert {n: a["entry"] for n, a in settings["arms"].items() if n.startswith("A2")} == {
        "A2": "cap_fallback", "A2dense": "cap_fallback"}
    assert settings["cap_fallback"] == ["A2", "A2dense"] and settings["unchosen"] == []
    line = ("no budget setting chosen by the pilot (its budget arm A2 held at no setting): the budget arms "
            "['A2', 'A2dense'] train with the cap arm's setting, which the pilot did not try on a budget arm")
    with pytest.raises(RuntimeError, match=re.escape(line)):
        train._accepted_blockers(settings, False)
    assert train._accepted_blockers(settings, True) == [NO_BUDGET, line]
    # the pilot had no budget arm: the cap setting is the budget arms' setting by design
    _choice(sess, budget=None, roles={**roles, "budget": None})
    _, settings = train.resolve_settings(sess, sess.cfg.arms)
    assert settings["arms"]["A2"]["entry"] == "cap" and settings["cap_fallback"] == []
    assert train._accepted_blockers(settings, False) == []


def test_resolve_settings_refuses_what_it_cannot_trust(tmp_path):
    sess = _bare_session(tmp_path, _cfg())
    with pytest.raises(RuntimeError, match=r"pilot_choice.json is missing.*run `dauerfeuer pilot --config <config of "
                                           r"exp> --out "):
        train.resolve_settings(sess, sess.cfg.arms)
    assert train.resolve_settings(sess, sess.cfg.arms, require=False)[1]["source"] == "config"
    doc = _choice(sess)
    write_json(sess.paths.pilot_choice_json, {**doc, "complete": False})
    with pytest.raises(RuntimeError, match="is not a complete pilot choice"):
        train.resolve_settings(sess, sess.cfg.arms)
    write_json(sess.paths.pilot_choice_json, {**doc, "pilot_inputs_sha256": "0" * 64})
    with pytest.raises(RuntimeError, match=r"made from other inputs than the pilot of exp has now "
                                           r"\(pilot_inputs_sha256 differ.*--force"):
        train.resolve_settings(sess, sess.cfg.arms)
    without = {k: v for k, v in doc.items() if k != "pilot_inputs_sha256"}  # written by an older pilot
    for key, bad in (("pilot_inputs_sha256", without), ("pool_sha256", {**doc, "pool_sha256": {"train": "0" * 64}})):
        write_json(sess.paths.pilot_choice_json, bad)
        with pytest.raises(RuntimeError, match=rf"\({key} differ"):
            train.resolve_settings(sess, sess.cfg.arms)
    # the config hash alone is not compared (a cut after the pilot keeps the choice, see the cut test)
    write_json(sess.paths.pilot_choice_json, {**doc, "config_sha256": "0" * 64})
    assert train.resolve_settings(sess, sess.cfg.arms)[1]["source"] == "pilot_choice"
    write_json(sess.paths.pilot_choice_json, {**doc, "cap": {"lr_factor": -1.0, "coef": 10.0}})
    with pytest.raises(RuntimeError, match=r"entry 'cap' holds lr_factor=-1.0"):
        train.resolve_settings(sess, sess.cfg.arms)
    # the pilot of another experiment: its choice must be that of its recorded config
    _choice(sess)
    other = tiny_cfg(name="other", arms=[ArmSpec(name="A1", rate_cap=0.2)], seeds=(0,))
    other.pilot = PilotCfg(source="exp")
    other.validate()
    osess = _bare_session(tmp_path, other)
    assert train.resolve_settings(osess, other.arms)[1]["file"] == str(sess.paths.pilot_choice_json)
    recorded = read_json(sess.paths.config_json)
    changed = {**recorded["config"], "train": {**recorded["config"]["train"], "lr": 0.5}}
    write_json(sess.paths.config_json, {**recorded, "config": changed})
    with pytest.raises(RuntimeError, match=r"made from other inputs than the pilot of exp has now "
                                           r"\(pilot_inputs_sha256 differ"):
        train.resolve_settings(osess, other.arms)


def test_cuts_after_the_pilot_keep_its_choice_until_the_main_grid_starts(tmp_path, monkeypatch):
    """docs/praeregistrierung.md, sections 2, 12 and 13: after the pilot (and ``bench``) and before
    the first step of the main grid, the seeds and cuts are written into the main grid's config.
    The run directory then takes the edited config (``config.json`` keeps the replaced one under
    ``history``), and the pilot's choice stays valid as long as what the pilot trained on is
    unchanged; a cut of a role arm the pilot trains (here the path arm and capacity control of
    its rank) invalidates it.  Any other edit, and a cut once results exist, are refused."""
    rounds = _mock(monkeypatch, World())
    cfg = _cfg(seeds=(0, 1, 2))
    sess = _bare_session(tmp_path, cfg)
    write_json(sess.paths.bench_json, {"bench": "measured on the uncut config"})
    pilot.pilot_on_session(sess)
    n_rounds = len(rounds)
    _, settings = train.resolve_settings(sess, cfg.arms)
    # the cut: two seeds, the dense-start budget arm on one seed
    cut = dataclasses.replace(cfg, seeds=[0, 1], arms=[dataclasses.replace(a, seeds=[0]) if a.name == "A2dense" else a
                                                       for a in cfg.arms])
    cut.validate()
    with pytest.raises(RuntimeError, match=r"differs in arms, seeds \(only seeds \[0, 1, 2\] -> \[0, 1\]; arm A2dense: "
                                           r"seeds None -> \[0\]; such a cut before the first training step is "
                                           r"recorded only where the experiment's own session is opened"):
        record_config(cut, sess.paths)  # without allow_cuts (e.g. a round of the pilot): strict
    assert read_json(sess.paths.config_json)["config_sha256"] == config_sha(cfg)
    open_session(cut, tmp_path, need_model=False, need_pool=False)  # the experiment's own session records the cut
    stored = read_json(sess.paths.config_json)
    assert stored["config_sha256"] == config_sha(cut) and stored["history"][0]["config_sha256"] == config_sha(cfg)
    assert [h["replaced_by"]["changes"] for h in stored["history"]] == [
        ["seeds [0, 1, 2] -> [0, 1]", "arm A2dense: seeds None -> [0]"]]
    csess = dataclasses.replace(sess, cfg=cut)
    assert train.resolve_settings(csess, cut.arms)[1] == settings  # same choice, same settings
    pilot.pilot_on_session(csess)  # the pilot of the cut config: nothing trained again
    assert len(rounds) > n_rounds and all(written == [] for _, written, _ in rounds[n_rounds:])
    # staged seeds before the main grid: seeds 3 and 4 added
    more = dataclasses.replace(cut, seeds=[0, 1, 2, 3, 4])
    more.validate()
    record_config(more, sess.paths, allow_cuts=True)
    assert len(read_json(sess.paths.config_json)["history"]) == 2
    # a cut of the pilot's path role changes what the pilot trained on: its choice is refused
    no_r2 = dataclasses.replace(more, arms=[a for a in more.arms if a.name not in ("A4r2", "K2")],
                                design=dataclasses.replace(more.design, path={}, capacity={}))
    no_r2.validate()
    record_config(no_r2, sess.paths, allow_cuts=True)
    assert read_json(sess.paths.config_json)["history"][-1]["replaced_by"]["changes"] == ["arms left out: A4r2, K2"]
    with pytest.raises(RuntimeError, match=r"pilot_inputs_sha256 differ.*--force"):
        train.resolve_settings(dataclasses.replace(sess, cfg=no_r2), no_r2.arms)
    with pytest.raises(RuntimeError, match=r"different config .*differs in arms, design\)"):
        record_config(more, sess.paths, allow_cuts=True)  # an arm put back is not a cut
    # any other edit is refused, naming the section
    other = dataclasses.replace(no_r2, train=dataclasses.replace(no_r2.train, lr=0.5))
    with pytest.raises(RuntimeError, match=r"different config .*differs in train\)"):
        record_config(other, sess.paths, allow_cuts=True)
    # once the main grid has results, a cut is a deviation
    sess.paths.train_done(0, 1).parent.mkdir(parents=True)
    sess.paths.train_done(0, 1).write_text("{}")
    late = dataclasses.replace(no_r2, seeds=[0, 1])
    with pytest.raises(RuntimeError, match=r"only seeds \[0, 1, 2, 3, 4\] -> \[0, 1\]\), but the directory already "
                                           r"holds results \(seed0\).*deviation"):
        record_config(late, sess.paths, allow_cuts=True)


def test_training_follows_the_gate_and_refuses_a_changed_choice(tmp_path, tiny_neox):
    arms = [ArmSpec(name="A1", rate_cap=0.2), ArmSpec(name="A2", rate_cap=None, budget_from="A1"),
            ArmSpec(name="LIN", activation="identity", init="random", rate_cap=None)]
    cfg = _cfg(arms=arms, design=DesignCfg(cap="A1", budget="A2", linear="LIN"))
    sess = make_session(tmp_path, cfg=cfg, model=tiny_neox)
    with pytest.raises(RuntimeError, match=r"no pilot choice for exp.*dauerfeuer pilot --config"):
        train.run_training(sess)
    _choice(sess, blockers=[PATH_ABOVE])
    with pytest.raises(RuntimeError, match=r"gate is not clear .*Pfad-Arms.*--accept-pilot-blockers"):
        train.run_training(sess)
    assert not sess.paths.seed_dir(0).exists()  # refused before any work
    train.run_training(sess, accept_blockers=True)
    for name, (factor, coef, entry) in {"A1": (1.0, 10.0, "cap"), "A2": (3.0, 100.0, "budget"),
                                        "LIN": (0.3, None, "linear")}.items():
        meta = read_json(sess.paths.arm_meta(0, name))
        assert meta["settings"] == {"lr_factor": factor, "coef": coef, "source": "pilot_choice", "entry": entry,
                                    "file": str(sess.paths.pilot_choice_json), "blockers_accepted": [PATH_ABOVE]}
        _assert_lr(meta, cfg.train.lr * factor)
        assert (meta["arm_spec"]["lr_scale"], meta["arm_spec"]["cap_coef"]) == (factor, coef)
    # a changed choice (another budget setting): the products of the old settings are not reused
    _choice(sess, budget=(1.0, 100.0))
    with pytest.raises(RuntimeError, match=r"made from other inputs.*settings_sha256"):
        train.run_training(sess)
    assert train.run_training(sess, force=True)["trained"] == ["seed0/phase1", "seed0/phase2"]
    assert read_json(sess.paths.arm_meta(0, "A2"))["settings"]["lr_factor"] == 1.0
    # no cap setting held: training only with the blockers accepted, on the config's base values
    _choice(sess, cap=None, budget=None, blockers=[NO_CAP])
    with pytest.raises(RuntimeError, match=r"Bei keiner Einstellung hält der Deckel\..*no setting chosen"):
        train.run_training(sess, force=True)
    train.run_training(sess, force=True, accept_blockers=True)
    meta = read_json(sess.paths.arm_meta(0, "A1"))
    assert meta["settings"]["source"] == "config" and meta["settings"]["entry"] == "config"
    assert meta["cap_coef"] == cfg.train.cap_coef
    _assert_lr(meta, cfg.train.lr)
    assert meta["settings"]["blockers_accepted"][0] == NO_CAP
    assert read_json(sess.paths.arm_meta(0, "LIN"))["settings"]["source"] == "pilot_choice"


def _calibration_pilot(experiment: str, held: bool = True, missing=()) -> dict:
    """The choice of the calibration's own pilot (cap family on the 3 x 3 base grid, seed 100), the
    keys the report reads, as the pilot writes them: every setting holds and (1, 10) has the
    smallest objective, inside the grid; ``held`` False: the cap holds at no setting -- a dense
    neuron in every arm but (1, 10), which has none and 2 % of its neurons above 1.15 x cap on one
    side --, so no choice, the blocker of rule 5, and (1, 10) the next-best setting
    (``cap_nearest``; inside the grid, so no extension and the choice is final, rule 4);
    ``missing``: settings without a result (the choice is not final, rule 4)."""
    def miss(lr: float, c: float) -> tuple[list, list]:
        if held or (lr, c) == (1.0, 10.0):
            return [0, 0], [0.0 if held else 0.02, 0.0]
        return [1, 0], [0.0, 0.0]

    arms = [{"family": "cap", "lr_factor": lr, "coef": c, "n_dense": miss(lr, c)[0], "frac_over": miss(lr, c)[1],
             "objective": 0.5 if (lr, c) == (1.0, 10.0) else 0.6 + 0.01 * lr + 0.001 * c}
            for lr in gates.GRID_LR for c in gates.GRID_COEF if (lr, c) not in missing]
    centre = {"lr_factor": 1.0, "coef": 10.0}
    nearest = None if held else {**centre, "experiment": f"{experiment}__pilot_s1", "arm": "cap_l1_c10",
                                 "at_edge": False, "extended": False}
    return {"seed": 100, "steps": 10, "complete": not missing, "cap": centre if held else None, "cap_nearest": nearest,
            "arms": arms, "gate": {"blockers": [] if held else [NO_CAP], "pending": [], "clear": held}}


def _calibration_file(root: Path, state: str, name: str = "calib") -> Path:
    """``report/calibration.json`` of the calibration experiment ``name`` under ``root``, written
    by the real writer (``report.run_report``) from the result files of the synthetic calibration
    of tests/test_collect.py (Arm 1, seed 0; planted KN 0.0060, KA 0.198 near Table 7's 0.0062 and
    0.200, n80 322, cancellation 1.6, scale KN 0.12 and KA 2.0), in ``state``: "passed";
    "outside" (KN x 5 = 0.030: within a factor 10 of 0.0062, outside a factor 3, the caveat);
    "failed" (KN x 12 = 0.072, outside a factor 10); "nearest" (the cap held at no setting of the
    calibration's pilot, and Arm 1 ran with the next-best setting); "nearest_missing" (the same
    pilot, and the run of Arm 1 is missing); "pending" (one setting of that pilot without a
    result); "other" (the file of the calibration experiment ``other``, copied to the place of
    ``name``).  Each state is written in a directory of its own and the file copied to ``root``."""
    truth = TC.planted_truth()
    factor = {"outside": 5.0, "failed": 12.0}.get(state)
    if factor is not None:
        primary = truth["arms"]["A1"]["kl"]["primary"]
        primary["KN"] = np.asarray(primary["KN"], dtype=np.float64) * factor
    experiment, where = ("other" if state == "other" else name), root / f"world_{state}"
    cal = TC.syn_cfg(experiment, seeds=(0,), only_cap=True, reference=dict(gates.TABLE7),
                     pilot=PilotCfg(seed=100, steps=10))
    syn = TC.Synthetic(where, cal, truth)
    if state != "nearest_missing":
        syn.write_run("A1", 0)
    syn.write_baselines()
    syn.write_selfcheck()
    write_json(RunPaths.make(where, experiment).pilot_choice_json, _calibration_pilot(
        experiment, held=not state.startswith("nearest"), missing=((3.0, 100.0),) if state == "pending" else ()))
    written = Path(report.run_report(cal, where)["report_dir"]) / "calibration.json"
    target = RunPaths.make(root, name).report_dir / "calibration.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(written, target)
    return target


def test_the_main_grid_waits_for_a_passed_calibration(tmp_path, tiny_neox, monkeypatch):
    """docs/praeregistrierung.md, section "Pilot und Kalibrierung": pilot and calibration run before
    the main grid; while the calibration's pilot is not final or the run of Arm 1 is missing the
    calibration is pending; after a failed calibration the main grid does not start without a
    decision; a value outside a factor 3 is a caveat, not a stop; whether the cap held in the
    calibration's pilot is reported and does not decide (Arm 1 then runs with the next-best
    setting).  A config with ``design.calibration`` (every main grid) trains only when that
    experiment's ``report/calibration.json`` (written here by the real writer) says passed: a
    missing file, another experiment's, a pending and a failed result are refused before any work
    by training, by ``cli.check_calibration`` and by the commands train, run-seeds and run-all,
    unless the decision is given (``--accept-calibration``), which every ``meta.json`` records; a
    passed calibration, also outside a factor 3 or with the cap held at no setting of its pilot,
    goes.  The calibration experiment itself (``design.reference``) and a config without
    ``design.calibration`` are not checked."""
    arms = [ArmSpec(name="A1", rate_cap=0.2), ArmSpec(name="A2", rate_cap=None, budget_from="A1"),
            ArmSpec(name="LIN", activation="identity", init="random", rate_cap=None)]
    cfg = _cfg(arms=arms, design=DesignCfg(kind="main_grid", cap="A1", budget="A2", linear="LIN", calibration="calib"))
    sess = make_session(tmp_path, cfg=cfg, model=tiny_neox)
    _choice(sess)
    cfg_path = tmp_path / "main.yaml"
    cfg_path.write_text(yaml.safe_dump(config_to_dict(cfg)), encoding="utf-8")
    argv = ["--config", str(cfg_path), "--out", str(tmp_path)]
    parser = cli.build_parser()
    work = []
    monkeypatch.setattr(cli, "_session", lambda c, a, **kw: work.append("session"))
    monkeypatch.setattr(cli, "stage_prepare_data", lambda c, a: work.append("prepare-data") or {})
    monkeypatch.setattr(cli, "run_stage", lambda stage, s, c, a: work.append(stage) or {})
    monkeypatch.setattr(cli, "stage_report", lambda c, a: work.append("report") or {})
    cal_path = RunPaths.make(tmp_path, "calib").report_dir / "calibration.json"
    refused = {
        "missing": f"Die Kalibrierung (calib) fehlt: {cal_path} gibt es nicht (Kalibrierung laufen lassen, dann "
                   "`dauerfeuer report` für calib).",
        "other": f"Die Kalibrierung fehlt: {cal_path} gehört zum Experiment 'other', nicht zu calib.",
        "pending": "Die Kalibrierung (calib) steht aus: Pilot der Kalibrierung unvollständig: 1 Einstellung(en) ohne "
                   "Ergebnis.",
        "nearest_missing": "Die Kalibrierung (calib) steht aus: Kalibrierungslauf mit der nächstbesten Einstellung "
                           "fehlt.",
        "failed": "Die Kalibrierung (calib) ist verfehlt (nicht erfüllt: KN).",
    }
    for state, line in refused.items():
        if state != "missing":
            _calibration_file(tmp_path, state)
        assert train.calibration_blockers(cfg, tmp_path) == [line]
        with pytest.raises(RuntimeError, match=r"calibration has not passed.*--accept-calibration"):
            train.run_training(sess)
        with pytest.raises(SystemExit, match=r"has not passed.*--accept-calibration"):
            cli.check_calibration(cfg, parser.parse_args(["train", *argv]))
        for command in ("train", "run-seeds", "run-all"):
            with pytest.raises(SystemExit, match=re.escape(f"exp: the calibration (calib) has not passed: {[line]}")):
                cli.main([command, *argv])
        assert work == [] and not sess.paths.seed_dir(0).exists(), state  # refused before any work
    # the decision: training starts and every meta.json records the line it was taken on
    cli.check_calibration(cfg, parser.parse_args(["train", *argv, "--accept-calibration"]))
    cli.main(["train", *argv, "--accept-calibration"])
    assert work == ["session", "train"]
    train.run_training(sess, accept_calibration=True)
    for name in ("A1", "A2", "LIN"):
        assert read_json(sess.paths.arm_meta(0, name))["settings"]["blockers_accepted"] == [refused["failed"]]
    # passed, passed with a value outside a factor 3, and passed with the cap held at no setting of
    # the calibration's pilot (reported, not judged): goes without a decision
    for state in ("passed", "outside", "nearest"):
        cal = read_json(_calibration_file(tmp_path, state))
        assert (cal["passed"], cal["outside_factor3"], cal["outside_factor3_values"]) == (
            True, state == "outside", ["KN"] if state == "outside" else [])
        assert cal["pilot_cap_held"] is (state != "nearest") and "pilot_cap_held" not in cal["checks"]
        assert train.calibration_blockers(cfg, tmp_path) == []
        cli.check_calibration(cfg, parser.parse_args(["train", *argv]))
        del work[:]
        for command in ("train", "run-seeds", "run-all"):
            cli.main([command, *argv])
        assert work == ["session", "train", "session", "train", "evaluate", "decompose", "paircheck",
                        "prepare-data", "session", "train", "evaluate", "decompose", "paircheck", "compare", "report"]
        assert train.run_training(sess)["skipped"] == ["seed0/phase1", "seed0/phase2"]  # not refused: nothing left
    # not checked: the calibration experiment itself (design.reference) and a config without
    # design.calibration, also with no calibration file anywhere
    empty = tmp_path / "empty"
    shipped = {name: load_config(ROOT / "configs" / f"{name}.yaml")
               for name in ("pythia410m_core", "qwen3_calibration", "qwen3_arm2", "pythia410m_checkpoints",
                            "smoke_pythia70m")}
    assert train.calibration_blockers(shipped["pythia410m_core"], empty) == [
        f"Die Kalibrierung (qwen3_calibration) fehlt: {RunPaths.make(empty, 'qwen3_calibration').report_dir / 'calibration.json'} "
        "gibt es nicht (Kalibrierung laufen lassen, dann `dauerfeuer report` für qwen3_calibration)."]
    for name in ("qwen3_calibration", "qwen3_arm2", "pythia410m_checkpoints", "smoke_pythia70m"):
        assert train.calibration_blockers(shipped[name], empty) == [], name
    calibration = TC.syn_cfg("calib", seeds=(0,), only_cap=True, reference=dict(gates.TABLE7))
    assert calibration.design.reference and calibration.design.calibration is None
    assert train.calibration_blockers(calibration, empty) == []
    other = dataclasses.replace(cfg, name="free", design=DesignCfg(cap="A1", budget="A2", linear="LIN"))
    assert train.calibration_blockers(other, empty) == []
    cli.check_calibration(other, parser.parse_args(["train", "--config", "c", "--out", str(empty)]))
    for command in ("train", "run-seeds", "run-all"):
        assert parser.parse_args([command, "--config", "c", "--out", "o", "--accept-calibration"]).accept_calibration
    with pytest.raises(SystemExit):
        parser.parse_args(["pilot", "--config", "c", "--out", "o", "--accept-calibration"])


# ---------------------------------------------------------------------------- real training, 2 x 2 grid
@pytest.fixture()
def small_grid(monkeypatch):
    """A 2 x 2 grid without extension; every setting holds (the plumbing is under test here,
    the rules themselves above and in the tests of gates)."""
    monkeypatch.setattr(gates, "GRID_LR", (1.0, 3.0))
    monkeypatch.setattr(gates, "GRID_COEF", (1.0, 10.0))
    monkeypatch.setattr(gates, "EXTEND_LR", {})
    monkeypatch.setattr(gates, "EXTEND_COEF", {})
    monkeypatch.setattr(gates, "cap_holds", lambda arm: True)
    monkeypatch.setattr(gates, "parity_holds", lambda arm: True)


def _count_steps(monkeypatch) -> list[tuple[int, str]]:
    steps = []
    real_step = train._arm_step

    def counting(arm, *args):
        steps.append((args[6], arm.spec.name))
        return real_step(arm, *args)

    monkeypatch.setattr(train, "_arm_step", counting)
    return steps


def test_pilot_on_the_tiny_model_resumes_and_measures_budgets_on_the_chosen_cap_arm(tmp_path, tiny_neox, small_grid,
                                                                                  monkeypatch):
    sess = make_session(tmp_path, cfg=_cfg(), model=tiny_neox)
    # stage 2 is interrupted after 2 of its 3 steps
    real_training = train.run_training

    def interrupting(rsess, **kw):
        stop = 2 if rsess.cfg.name.endswith("__pilot_s2") else None
        return real_training(rsess, **kw, _stop_after=stop)

    monkeypatch.setattr(train, "run_training", interrupting)
    with pytest.raises(train.TrainingInterrupted):
        pilot.pilot_on_session(sess)
    assert not sess.paths.pilot_choice_json.exists()
    monkeypatch.setattr(train, "run_training", real_training)
    steps = _count_steps(monkeypatch)
    doc = pilot.pilot_on_session(sess)
    # s1 was finished and is skipped; the phase 1 of s2 (path arm and capacity control) continues
    # from its checkpoint at step 2 (of 3), then its phase 2 (the budget arms) runs; a full linear
    # run (rule 6) has the 4 steps of the experiment
    budget_arms = {"bud_l1_c1", "bud_l1_c10", "bud_l3_c1", "bud_l3_c10"}
    assert sorted(step for step, name in steps if name in ("path2", "kap2")) == [2, 2]
    assert sorted(step for step, name in steps if name in budget_arms) == [0] * 4 + [1] * 4 + [2] * 4
    full = [(step, name) for step, name in steps if name not in budget_arms | {"path2", "kap2"}]
    lin_name = "lin_l" + f"{doc['linear']['lr_factor']:g}"
    assert full == ([(i, lin_name) for i in range(4)] if doc["gate"]["needs_full_lin"] else [])
    assert doc["rounds"][:2] == ["exp__pilot_s1", "exp__pilot_s2"]
    assert doc["rounds"][2:] == (["exp__pilot_lin"] if doc["gate"]["needs_full_lin"] else [])
    # rule 5: every round fitted its own basis.pt (seed 100, the same calibration inputs) and they
    # are the same basis, so the gate has no basis line
    shas = {name: pilot.basis_sha256(RunPaths.make(tmp_path, name).basis(100)) for name in doc["rounds"]}
    assert doc["basis_sha256"] == shas and None not in shas.values() and len(set(shas.values())) == 1
    files = {RunPaths.make(tmp_path, name).basis(100).read_bytes() for name in doc["rounds"]}
    assert len(files) == len(doc["rounds"])  # the files differ (each records its round's identity)
    assert not any("ICA-Basis" in line for line in doc["gate"]["blockers"])
    # rules 1 and 3 on the real objectives: the smallest held-out loss (every setting holds here)
    cap_entries = [e for e in doc["arms"] if e["family"] == "cap"]
    best = min(cap_entries, key=lambda e: (e["objective"], e["lr_factor"], -e["coef"]))
    assert (doc["cap"]["arm"], doc["cap"]["experiment"]) == (best["arm"], "exp__pilot_s1")
    meta = read_json(RunPaths.make(tmp_path, "exp__pilot_s1").arm_meta(100, best["arm"]))
    assert best["objective"] == meta["heldout_loss"] and best["n_dense"] == [meta["heldout_rates"][s]["n_dense"]
                                                                             for s in SIDES]
    # the budget of every budget arm is that of the chosen cap arm, measured on its weights
    s2 = RunPaths.make(tmp_path, "exp__pilot_s2")
    source = f"exp__pilot_s1:{best['arm']}"
    weights = RunPaths.make(tmp_path, "exp__pilot_s1").weights(100, best["arm"])
    x = sess.adapter.capture_x(sess.model, sess.pool.stream_val_ids())
    folded = load_folded(str(weights))[0]
    budgets = read_json(s2.budgets(100))
    assert budgets["weights_sha256"] == {source: train._weights_sha256(weights)}
    for side in SIDES:
        want = (getattr(folded, side).acts(x) > 0).double().mean(dim=(0, 1)).mean(dim=1)
        assert budgets[source][side]["rate_head"] == pytest.approx(want.tolist(), abs=1e-12)
        for name in ("bud_l1_c1", "bud_l3_c10"):
            m = read_json(s2.arm_meta(100, name))
            assert m["budget"]["source"] == source
            assert m["budget"][side]["target"] == pytest.approx(want.tolist(), abs=1e-6)
    by_arm = {e["arm"]: e for e in doc["arms"] if e["family"] == "budget"}
    cap_meta = meta
    m = read_json(s2.arm_meta(100, "bud_l3_c1"))
    for i, side in enumerate(SIDES):
        ratio = (m["heldout_rates"][side]["rate_mean"] * m["heldout_rates"][side]["n_neurons"]) / (
            cap_meta["heldout_rates"][side]["rate_mean"] * cap_meta["heldout_rates"][side]["n_neurons"])
        assert by_arm["bud_l3_c1"]["active_ratio_stream"][i] == pytest.approx(ratio, rel=1e-12)
        head = max(h / t for h, t in zip(m["heldout_rates"][side]["rate_head"], m["budget"][side]["target"]))
        assert by_arm["bud_l3_c1"]["head_ratio_max"][i] == pytest.approx(head, rel=1e-12)
    # rule 6 reads the ordinary evaluation of the chosen arms
    ev = read_json(RunPaths.make(tmp_path, "exp__pilot_s1").eval_json(100, best["arm"]))
    assert doc["eval"]["cap"] == {"KA": ev["fidelity"]["0"]["kl_attn"], "KN": ev["fidelity"]["0"]["kl_next"]}
    # a third call trains and measures nothing and writes the same choice
    steps.clear()
    monkeypatch.setattr(evaluate, "_evaluate", lambda *a: pytest.fail("measured again"))
    again = pilot.pilot_on_session(sess)
    assert steps == []
    assert {k: v for k, v in again.items() if k != "provenance"} == {k: v for k, v in doc.items() if k != "provenance"}


@pytest.mark.parametrize("arch", ["neox", "qwen"])
def test_rule_1_on_real_training_reads_the_rates_of_the_folded_weights(tmp_path, tiny_neox, tiny_qwen, monkeypatch,
                                                                       arch):
    """Rule 1 with the real gate on really trained cap arms (2 x 2 grid, no extension), on both
    tiny architectures: ``n_dense`` and ``frac_over`` of every cap arm equal the counts over the
    neurons' firing rates on all tokens of the held-out stream, computed here from the folded
    weights of the arm (dense: rate >= eval.dense_primary; over: rate > 1.15 x cap), ``holds``
    is "no dense neuron and at most 1 % over" on both sides, and the choice is the smallest
    held-out objective among the arms that hold -- or none, with the blocker of rule 5."""
    monkeypatch.setattr(gates, "GRID_LR", (1.0, 3.0))
    monkeypatch.setattr(gates, "GRID_COEF", (1.0, 10.0))
    monkeypatch.setattr(gates, "EXTEND_LR", {})
    monkeypatch.setattr(gates, "EXTEND_COEF", {})
    cfg = _cfg(arms=[ArmSpec(name="A1", rate_cap=0.2)], design=DesignCfg(cap="A1"))
    sess = make_session(tmp_path, arch=arch, cfg=cfg, model=tiny_neox if arch == "neox" else tiny_qwen)
    doc = pilot.pilot_on_session(sess)
    x = sess.adapter.capture_x(sess.model, sess.pool.stream_val_ids())
    s1 = RunPaths.make(tmp_path, "exp__pilot_s1")
    holding = []
    for entry in doc["arms"]:
        folded = load_folded(str(s1.weights(100, entry["arm"])))[0]
        n_dense, frac_over = [], []
        for side in SIDES:
            rate = (getattr(folded, side).acts(x) > 0).double().mean(dim=(0, 1))  # [H, M]: tokens a neuron fires on
            n_dense.append(int((rate >= cfg.eval.dense_primary).sum()))
            frac_over.append(float((rate > 1.15 * 0.2).double().mean()))
        assert entry["n_dense"] == n_dense and entry["frac_over"] == pytest.approx(frac_over, abs=1e-12), entry["arm"]
        holds = all(n == 0 for n in n_dense) and all(f <= 0.01 for f in frac_over)
        assert entry["holds"] is holds, entry["arm"]
        if holds:
            holding.append(entry)
    assert len(doc["arms"]) == 4
    if holding:
        best = min(holding, key=lambda e: (e["objective"], e["lr_factor"], -e["coef"]))
        assert doc["cap"]["arm"] == best["arm"] and doc["gate"]["blockers"] == []
    else:
        assert doc["cap"] is None and doc["gate"]["blockers"] == ["Bei keiner Einstellung hält der Deckel."]


def test_cli_pilot_then_run_seeds_trains_with_the_chosen_settings(tmp_path, tiny_neox, small_grid, monkeypatch, capsys):
    arms = [ArmSpec(name="A1", rate_cap=0.2), ArmSpec(name="LIN", activation="identity", init="random", rate_cap=None),
            ArmSpec(name="A2", rate_cap=None, budget_from="A1")]
    # a config file names the kind of its design (config.load_config)
    cfg = _cfg(arms=arms, design=DesignCfg(kind="exploratory", cap="A1", budget="A2", linear="LIN"))
    path = tmp_path / "exp.yaml"
    path.write_text(yaml.safe_dump(config_to_dict(cfg)), encoding="utf-8")
    out = tmp_path / "out"

    def tiny_session(c, out_root, device=None, **kw):
        return make_session(out_root, cfg=c, model=tiny_neox)

    monkeypatch.setattr(pilot, "open_session", tiny_session)
    monkeypatch.setattr(cli, "_session", lambda c, args, **kw: tiny_session(c, args.out))
    argv = ["--config", str(path), "--out", str(out)]
    # without the pilot's choice, run-seeds stops before any work and names the pilot command
    with pytest.raises(SystemExit, match=rf"run `dauerfeuer pilot --config {path} --out {out}` first"):
        cli.main(["run-seeds", *argv])
    assert not (out / "runs" / "exp" / "seed0").exists()
    cli.main(["pilot", *argv])
    choice = read_json(RunPaths.make(out, "exp").pilot_choice_json)
    status = cli.stage_status(cfg, cli.build_parser().parse_args(["status", *argv]))
    assert status["pilot"]["exists"] is True and status["pilot"]["clear"] == choice["gate"]["clear"]
    assert status["planned"] == {"A1": [0], "LIN": [0], "A2": [0]}
    assert "pilot choice" in capsys.readouterr().out
    flag = [] if choice["gate"]["clear"] else ["--accept-pilot-blockers"]
    if flag:
        with pytest.raises(SystemExit, match="has blockers"):
            cli.main(["run-seeds", *argv])
    cli.main(["run-seeds", *argv, *flag])
    paths = RunPaths.make(out, "exp")
    for name, family in (("A1", "cap"), ("A2", "budget"), ("LIN", "linear")):
        meta = read_json(paths.arm_meta(0, name))
        factor = choice[family]["lr_factor"]
        _assert_lr(meta, cfg.train.lr * factor)
        assert meta["settings"]["lr_factor"] == factor and meta["settings"]["entry"] == family
        if family != "linear":
            assert meta["cap_coef"] == choice[family]["coef"]
        assert paths.eval_json(0, name).exists()


def test_cli_checks_the_choice_before_any_work(tmp_path, monkeypatch):
    cfg_path = tmp_path / "c.yaml"
    cfg = _cfg(arms=[ArmSpec(name="A1", rate_cap=0.2)], design=DesignCfg(kind="exploratory", cap="A1"))
    cfg_path.write_text(yaml.safe_dump(config_to_dict(cfg)), encoding="utf-8")
    out = tmp_path / "out"
    work = []
    real_run_stage = cli.run_stage
    monkeypatch.setattr(cli, "stage_prepare_data", lambda c, a: work.append("prepare-data") or {})
    monkeypatch.setattr(cli, "_session", lambda c, a, **kw: work.append("session"))
    monkeypatch.setattr(cli, "run_stage", lambda stage, sess, c, a: work.append(stage) or {})
    monkeypatch.setattr(cli, "stage_report", lambda c, a: work.append("report") or {})
    argv = ["--config", str(cfg_path), "--out", str(out)]
    for command in ("run-all", "run-seeds", "train"):
        with pytest.raises(SystemExit, match=r"no pilot choice .*pilot_choice.json is missing.*dauerfeuer pilot"):
            cli.main([command, *argv])
    assert work == []
    paths = RunPaths.make(out, "exp")
    record_config(cfg, paths)
    write_json(paths.pilot_choice_json, {"complete": False, "gate": {"pending": ["Raster erweitern (der Deckel)"]}})
    with pytest.raises(SystemExit, match=r"is not complete \(pending: \['Raster erweitern \(der Deckel\)'\]\)"):
        cli.main(["run-all", *argv])
    write_json(paths.pilot_choice_json, {"complete": True, "cap": None, "gate": {
        "blockers": [NO_CAP], "pending": [], "needs_full_lin": False, "clear": False}})
    with pytest.raises(SystemExit, match=r"has blockers \['Bei keiner Einstellung hält der Deckel\.'\]: the main "
                                         r"grid does not start without a decision on them; to start it anyway add "
                                         r"--accept-pilot-blockers"):
        cli.main(["run-all", *argv])
    assert work == []
    cli.main(["run-all", *argv, "--accept-pilot-blockers"])
    assert work == ["prepare-data", "session", "train", "evaluate", "decompose", "paircheck", "compare", "report"]
    args = cli.build_parser().parse_args(["run-seeds", *argv, "--accept-pilot-blockers"])
    assert args.accept_pilot_blockers is True
    # the flag reaches the trainer (fan_out passes it on to the process of every seed unchanged)
    seen = {}
    monkeypatch.setattr(train, "run_training", lambda sess, **kw: seen.update(kw) or {})
    real_run_stage("train", None, cfg, args)
    assert seen["accept_blockers"] is True


def test_a_calibration_whose_pilot_held_the_cap_nowhere_runs_arm_1_with_the_next_best_setting(tmp_path, tiny_neox,
                                                                                              monkeypatch):
    """docs/praeregistrierung.md, section 10, "Kalibrierung": "Hält der Deckel im Pilot der
    Kalibrierung bei keiner Einstellung (nach der Erweiterung), läuft Arm 1 trotzdem, mit der
    nächstbesten Einstellung".  The pilot of a calibration run (mocked training) in which the cap
    holds nowhere and misses least at (3, 10) (on the edge: the column of the factor 10 runs, and
    misses more) writes no cap setting, ``cap_nearest`` (3, 10) and the blocker of rule 5; the
    real training then trains Arm 1 on (3, 10) without a decision.  When no setting has a known
    nearness (every cap arm diverged) there is no setting to run with: no calibration run, also
    not with the blockers accepted, and the calibration has failed (W3e B.4: training and the
    command line say so; they used to say that it stays pending).  A config without
    ``design.reference`` trains with a choice without cap setting only with the blockers
    accepted, on the config's base values."""
    real_training = train.run_training
    cfg = _cfg(arms=[ArmSpec(name="A1", rate_cap=0.2)],
               design=DesignCfg(kind="calibration", cap="A1", reference=dict(gates.TABLE7)))
    cfg_path = tmp_path / "c.yaml"
    cfg_path.write_text(yaml.safe_dump(config_to_dict(cfg)), encoding="utf-8")
    sess = make_session(tmp_path / "out", cfg=cfg, model=tiny_neox)
    rounds = _mock(monkeypatch, World(cap_miss=lambda lr, c: (0, 0.02) if (lr, c) == (3.0, 10.0) else (1, 0.0)))
    doc = pilot.pilot_on_session(sess)
    assert [(tag, names) for tag, names, _ in rounds] == [("s1", _grid("cap", (0.3, 1, 3), (1, 10, 100))),
                                                          ("s1x", _grid("cap", (10,), (1, 10, 100)))]
    assert doc["cap"] is None and doc["cap_nearest"] == {"lr_factor": 3.0, "coef": 10.0, "experiment": "exp__pilot_s1",
                                                         "arm": "cap_l3_c10", "at_edge": False, "extended": True}
    assert doc["gate"] == {"blockers": [NO_CAP], "pending": [], "needs_full_lin": False, "clear": False}
    monkeypatch.setattr(train, "run_training", real_training)
    cli.check_pilot_choice(cfg, cli.build_parser().parse_args(["train", "--config", str(cfg_path), "--out",
                                                                str(tmp_path / "out")]))
    assert train.run_training(sess)["trained"] == ["seed0/phase1"]     # no decision needed
    meta = read_json(sess.paths.arm_meta(0, "A1"))
    assert meta["settings"] == {"lr_factor": 3.0, "coef": 10.0, "source": "pilot_choice", "entry": "cap_nearest",
                                "file": str(sess.paths.pilot_choice_json), "blockers_accepted": []}
    assert meta["cap_coef"] == 10.0
    _assert_lr(meta, cfg.train.lr * 3.0)
    # no setting with a known nearness: no setting to run with, the calibration has failed
    sess = make_session(tmp_path / "out3", cfg=cfg, model=tiny_neox)
    _mock(monkeypatch, World(diverges=dict.fromkeys(_grid("cap", (0.3, 1, 3), (1, 10, 100)), 1)))
    doc = pilot.pilot_on_session(sess)
    assert doc["cap"] is None and doc["cap_nearest"] is None and doc["gate"]["blockers"] == [NO_CAP]
    monkeypatch.setattr(train, "run_training", real_training)
    for accept in (False, True):
        with pytest.raises(RuntimeError, match=r"exp is a calibration run \(design.reference\), and its pilot .* chose "
                                               r"no setting for the arms \['A1'\] and has no nearest setting .*the "
                                               r"calibration has failed .*records it as failed, with the reason$"):
            train.run_training(sess, accept_blockers=accept)
    assert not any(sess.paths.root.glob("seed*"))
    work = []
    monkeypatch.setattr(cli, "_session", lambda c, a, **kw: work.append("session"))
    monkeypatch.setattr(cli, "stage_prepare_data", lambda c, a: work.append("prepare-data") or {})
    for command in ("run-all", "run-seeds", "train"):
        with pytest.raises(SystemExit, match=r"has no cap setting, neither a chosen nor a nearest one .*the "
                                             r"calibration has failed.*also not with --accept-pilot-blockers; "
                                             r"`dauerfeuer report --config .*` records the failed calibration$"):
            cli.main([command, "--config", str(cfg_path), "--out", str(tmp_path / "out3"), "--accept-pilot-blockers"])
    assert work == []
    # a choice without cap setting for an experiment that is not a calibration run: trained with the
    # blockers accepted
    other = _cfg(arms=[ArmSpec(name="A1", rate_cap=0.2)], design=DesignCfg(cap="A1"), steps=2)
    osess = make_session(tmp_path / "out2", cfg=other, model=tiny_neox)
    _choice(osess, cap=None, budget=None, linear=None, blockers=[NO_CAP])
    assert train.run_training(osess, accept_blockers=True)["trained"] == ["seed0/phase1"]  # phase 2: no arms
    meta = read_json(osess.paths.arm_meta(0, "A1"))
    assert meta["settings"]["entry"] == "config" and meta["settings"]["source"] == "config"
    assert meta["settings"]["blockers_accepted"][0] == NO_CAP


def test_status_shows_the_choice_and_the_planned_seeds(tmp_path, capsys):
    arms = [ArmSpec(name="A1", rate_cap=0.2), ArmSpec(name="A1c", rate_cap=0.1, seeds=[1])]
    cfg = _cfg(arms=arms, design=DesignCfg(cap="A1"), seeds=(0, 1))
    out = tmp_path / "out"
    args = cli.build_parser().parse_args(["status", "--config", "unused.yaml", "--out", str(out)])
    summary = cli.stage_status(cfg, args)
    text = capsys.readouterr().out
    assert summary["pilot"] == {"file": str(RunPaths.make(out, "exp").pilot_choice_json), "exists": False}
    assert "pilot choice" in text and "missing (run `dauerfeuer pilot --config unused.yaml --out" in text
    assert summary["planned"] == {"A1": [0, 1], "A1c": [1]} and "planned seeds: A1 [0, 1], A1c [1]" in text
    assert "A1c        not planned for this seed" in text and set(summary["seeds"][0]["arms"]) == {"A1"}
    assert summary["pool"] == "missing"
    write_json(RunPaths.make(out, "exp").pilot_choice_json, {
        "complete": True, "cap": {"lr_factor": 3.0, "coef": 100.0}, "budget": None, "linear": None,
        "gate": {"blockers": [PATH_ABOVE], "pending": [], "needs_full_lin": False, "clear": False}})
    summary = cli.stage_status(cfg, args)
    assert summary["pilot"]["settings"] == {"cap": {"lr_factor": 3.0, "coef": 100.0}, "budget": None, "linear": None}
    assert f"cap lr_factor 3 coef 100, budget -, linear - | gate: {PATH_ABOVE}" in capsys.readouterr().out
