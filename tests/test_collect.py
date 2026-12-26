"""Tests of :mod:`dauerfeuer.collect`.

The synthetic writer (:class:`Synthetic`) writes the result files of a complete experiment
(every design role, three seeds) as the exact encoding of a KNOWN bundle: the bundle factory of
the rule tests (``test_endpoints_rule_variants_gates.make_bundle``), possibly changed.  The
encoding is planted structure, not a copy of collect's arithmetic:

* per-token KL whose window means are the planted per-document values: the shifted windows hold
  the "shifted" value at every token, the primary window holds the "late" value from
  ``link_min_query_pos`` on and before it the value that makes the window mean the "primary" one;
* firing rates with a fixed number of neurons above each threshold of each definition of
  "dense", and credit arrays in which the sum over the dense neurons of every definition is the
  planted ``dc_num`` (one carrier neuron per nested set, one private neuron per window and the
  stream, the threshold-10 carrier compensating the private ones) and the sum over all neurons
  of a document is its number of strong links with positive mass (the planted ``dc_den``; a
  filler neuron below every threshold carries the rest);
* decomposition stages in a permuted ``stage_names`` order, other values in the scopes q and k,
  the damage of the primary block per query head the planted ``ka_dense_head``;
* neighbour damage as raw KL of the draws per query head (intact plus the planted damage of the
  head) with the planted covered heads;
* F sums split over the two query-position halves and, per query head, in the shares
  ``F_HEAD``, some pairs stored the other way round; a neighbour draw whose planted block value
  is that of query head 1 alone covers head 1 alone, and its other head holds other sums;
* per-link values with ``|total|`` 1 or 2 and the planted cancellation in ``abs``;
* training logs in which only the steps of the two windows of the gap carry the planted gap;
* the descriptive arrays of "Block und Nachbarn" in the budget arm's decomposition: next-token KL
  of the first ``neighbor_sets_logits`` draws whose damage is ``KN_NB_STEP (j + 1)`` times
  ``KN_NB_RESIDUAL`` per stage (draws ``j % 4 == 3`` not fully matched, holding values that must
  not count), and the distance R² of the blocks and of the draws (``R2_BLOCK``);
* with ``design.calibration`` the calibration's report first, its fingerprint in every
  ``meta.json`` (``calibration_sha256``), as the training writes it for the main grid.

Every array collect assembles must then be the planted one, to float32 storage precision.
"""

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import math
import re
import struct
import zipfile
import zlib
from pathlib import Path

import numpy as np
import pytest

import test_endpoints_rule_variants_gates as T
from dauerfeuer import collect, endpoints, gates, pins
from dauerfeuer.config import ArmSpec, DataCfg, DesignCfg, EvalCfg, ExperimentCfg, ModelCfg, PilotCfg, TrainCfg
from dauerfeuer.paths import RunPaths

T_LEN = 16                     # tokens per window
L_LATE = 8                     # eval.link_min_query_pos
OFFSETS = [0, 512, 1024]       # the window names of the rule tests: win512, win1024
M_NEURONS = 12                 # neurons per head and side (capacity arms: + EXTRA)
EXTRA = 4
STEPS = 100                    # training steps of every arm
PATH = {1: "A4r1", 2: "A4r2", 4: "A4r4", 8: "A4r8"}
CAPACITY = {0: "K0", 1: "K1", 2: "K2", 4: "K4", 8: "K8"}
CAP_ARMS = ("A1", "A3", *PATH.values(), *CAPACITY.values(), "A1c5")
BUDGET_ARMS = {"A2": "A1", "A2dense": "A1", "A2c5": "A1c5"}
LINK_ARMS = ("A1", "A3", *PATH.values())
POOL_SHA = {"train": "a" * 64, "stream_val": "b" * 64, "eval": "c" * 64}
POOL_FP = "f" * 16
REAL_STAGES = ("intact", "none", "mean", "r1", "r2", "r4", "r8", "lin")
PERMUTED_STAGES = ("lin", "r8", "intact", "mean", "none", "r4", "r1", "r2")
PERMUTED_NB = ("r2", "none", "r8", "mean", "r1", "r4")
SCOPES = ("both", "q", "k")
# dense neurons per side under each definition (the BLOCK of the rule tests): threshold 0.1, 0.2
# (primary), 0.5 at offset 0, and the primary threshold in the other windows and on the stream
LAYOUT = {"q": {"thr10": 12, "primary": 6, "thr50": 3, "window": 6},
          "k": {"thr10": 10, "primary": 5, "thr50": 2, "window": 5}}
GIT = "0123abcd"
LINKS_SHA = "e" * 64            # links_sha256 of baselines.json and of every evaluation with ReLU neurons
CODE = {"dauerfeuer.evaluate": "1" * 64, "dauerfeuer.credit": "2" * 64}      # code_sha256 of the result JSONs
HEAD_NB = (0.6, 1.4)            # planted_truth: neighbour damage per query head, times the draw's layer value
HEAD_DENSE = (0.7, 1.3)         # planted_truth: damage of the dense blocks per query head, times the layer value
F_HEAD = (0.25, 0.75)           # the share of each query head in the per-head F sums of the writer
# "Block und Nachbarn": the next-token damage of neighbour draw j (among the first neighbor_sets_logits)
# is KN_NB_STEP (j + 1) times KN_NB_RESIDUAL[stage] (stages none .. r8); draws j % 4 == 3 are not
# fully matched and hold KN_NB_UNMATCHED instead, which must not count
KN_NB_STEP = 2e-4
KN_NB_RESIDUAL = (1.0, 0.85, 0.7, 0.55, 0.4, 0.25)
KN_NB_UNMATCHED = 5.0
BLOCK_NAMES = ("dd", "ds", "sd", "ss")
# distance R² of block b and query head h: R2_BLOCK[0] + R2_BLOCK[1] b + R2_BLOCK[2] h, NaN at block
# "ss", head 1; of neighbour draw j half of it plus 0.001 j, NaN at a head the draw does not cover
R2_BLOCK = (0.2, 0.1, 0.02)


def no_mass(seed: int, n_docs: int) -> np.ndarray:
    """``[2, n_docs]``: the strong links without positive mass per side (q, k) and document that
    planted_truth plants in a run with seed ``seed``: on side q one in document 0 of seed 1, on
    side k one in every document d with (d + seed) % 4 == 1."""
    out = np.zeros((2, n_docs), dtype=np.int64)
    if seed == 1:
        out[0, 0] = 1
    out[1, (np.arange(n_docs) + seed) % 4 == 1] = 1
    return out


# =========================================================================== the synthetic config
def syn_arms(arm_seeds: dict | None = None, drop=()) -> list[ArmSpec]:
    arm_seeds = arm_seeds or {}
    arms = [ArmSpec(name="A1", rate_cap=0.07, role="Deckel je Neuron"),
            ArmSpec(name="A2", rate_cap=None, budget_from="A1", role="Budget"),
            ArmSpec(name="A2dense", rate_cap=None, budget_from="A1", init="ica_identity", budget_ramp_frac=0.5),
            ArmSpec(name="A3", rate_cap=0.07, static_bias=True),
            *[ArmSpec(name=a, rate_cap=0.07, static_bias=True, dense_rank=r) for r, a in PATH.items()],
            *[ArmSpec(name=a, rate_cap=0.07, extra_neurons=EXTRA) for a in CAPACITY.values()],
            ArmSpec(name="LIN", activation="identity", init="random", rate_cap=None),
            ArmSpec(name="A1c5", rate_cap=0.05),
            ArmSpec(name="A2c5", rate_cap=None, budget_from="A1c5")]
    for a in arms:
        if a.name in arm_seeds:
            a.seeds = list(arm_seeds[a.name])
    return [a for a in arms if a.name not in drop]


def syn_cfg(name: str = "syn", n_docs: int = 12, *, arm_seeds: dict | None = None, drop=(), seeds=(0, 1, 2),
            calibration: str | None = "calib", characterization: str | None = None,
            reference: dict | None = None, pilot: PilotCfg | None = None, only_cap: bool = False,
            kind: str | None = None) -> ExperimentCfg:
    """The synthetic experiment.  ``kind`` (``design.kind``), if not given: a full design with a
    calibration is the main grid, one without is exploratory; ``only_cap`` (the cap arm alone) is
    a calibration with a ``reference``, else exploratory."""
    arms = syn_arms(arm_seeds, drop)
    names = {a.name for a in arms}
    if only_cap:
        arms = [a for a in arms if a.name == "A1"]
        design = DesignCfg(kind=kind or ("calibration" if reference else "exploratory"), cap="A1",
                           reference=dict(reference or {}), characterization=characterization)
    else:
        design = DesignCfg(kind=kind or ("main_grid" if calibration else "exploratory"),
                           cap="A1", budget="A2", budget_dense_start="A2dense", bias="A3",
                           path={r: a for r, a in PATH.items() if a in names},
                           capacity={r: a for r, a in CAPACITY.items() if a in names}, linear="LIN",
                           alt_cap="A1c5", alt_budget="A2c5", calibration=calibration,
                           characterization=characterization, reference=dict(reference or {}))
    cfg = ExperimentCfg(
        name=name, model=ModelCfg(name="synthetic/model", layer=1),
        data=DataCfg(dataset="synthetic", seq_len=T_LEN, eval_docs=n_docs, eval_min_tokens=1040, eval_offsets=OFFSETS),
        arms=arms, seeds=list(seeds),
        train=TrainCfg(w_pattern=1.0, w_output=0.5, calib_min_pos=4, log_every=1),
        eval=EvalCfg(link_min_query_pos=L_LATE, early_pos_edges=[4, 8], neighbor_sets=T.N_DRAWS, neighbor_sets_logits=10,
                     block_docs=T.N_SUB, bootstrap_reps=2000, bootstrap_reps_median=400),
        design=design, pilot=pilot)
    cfg.validate()
    return cfg


def _np_bytes(**arrays) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# =========================================================================== the writer
class Synthetic:
    """The result files of ``cfg`` encoding the bundle ``truth`` (see the module docstring).

    ``heads``: (query heads, key heads); ``write_seeds``: {arm: seeds} written although the
    config may not plan them (default: the seeds of the arm in ``truth``)."""

    def __init__(self, root: Path, cfg: ExperimentCfg, truth: dict, heads=(2, 2), write_seeds: dict | None = None,
                 stage_names=PERMUTED_STAGES, nb_stage_names=PERMUTED_NB, swap_pairs=("0-2",)):
        self.root, self.cfg, self.truth = Path(root), cfg, truth
        self.paths = RunPaths.make(root, cfg.name)
        self.Hq, self.Hk = heads
        self.D = int(cfg.data.eval_docs)
        self.stage_names, self.nb_stage_names, self.swap_pairs = stage_names, nb_stage_names, swap_pairs
        self.write_seeds = write_seeds or {}
        assert self.Hq == 2, "the writer spreads the strong links over two query heads"
        # the planted dc_den: [D] (every strong link has positive mass on both sides) or [S, 2, D]
        # (planted_truth: the links without mass of no_mass(seed) subtracted)
        dc_den = np.asarray(truth["blocks"]["A2"]["primary"]["dc_den"], dtype=np.float64)
        self.planted_no_mass = dc_den.ndim == 3
        if self.planted_no_mass:
            s0 = int(truth["arms"]["A2"]["seeds"][0])
            self.den = (dc_den[0, 0] + no_mass(s0, self.D)[0]).astype(np.int64)          # links per document
        else:
            self.den = dc_den.astype(np.int64)
        for arm, defs in truth["blocks"].items():
            for name, blk in defs.items():
                want = np.stack([self.mass(int(s)) for s in truth["arms"][arm]["seeds"]])
                have = np.asarray(blk["dc_den"], dtype=np.float64)
                assert np.array_equal(np.broadcast_to(have, want.shape) if have.ndim == 1 else have, want), \
                    f"the writer cannot encode dc_den of {arm}/{name}: not the links less no_mass(seed)"
        self.links_doc_head = np.stack([self.den // 2, self.den - self.den // 2], axis=1)
        self.weights_sha: dict = {}
        self.eval_sha: dict = {}
        self.dec_sha: dict = {}
        self.cal_fp: str | None = None    # the calibration pin of the main grid (:meth:`write`)

    # ------------------------------------------------------------------ helpers
    def stamp(self) -> dict:
        return {"experiment": self.cfg.name, "config_sha256": collect.config_sha256(self.cfg),
                "pool_sha256": dict(POOL_SHA), "pool_fingerprint": POOL_FP,
                "provenance": {"git": GIT, "time_utc": "2026-12-01T10:00:00+00:00", "python": "3.11"}}

    def put(self, path: Path, data: bytes) -> str:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return sha(data)

    def put_json(self, path: Path, obj: dict) -> str:
        return self.put(path, (json.dumps(collect.jsonable(obj), indent=1, sort_keys=True) + "\n").encode())

    def seeds_of(self, arm: str) -> list[int]:
        if arm in self.write_seeds:
            return list(self.write_seeds[arm])
        return list(self.truth["arms"][arm]["seeds"])

    def index(self, arm: str, seed: int) -> int:
        return list(self.truth["arms"][arm]["seeds"]).index(seed)

    def n_heads(self, side: str) -> int:
        return self.Hq if side == "q" else self.Hk

    def mass(self, seed: int) -> np.ndarray:
        """``[2, D]`` float64: the strong links with positive mass per side and document of a run
        with seed ``seed`` (the sum of its credit over all neurons of the side)."""
        lost = no_mass(seed, self.D) if self.planted_no_mass else np.zeros((2, self.D), dtype=np.int64)
        return (self.den[None, :] - lost).astype(np.float64)

    def m_neurons(self, arm: str) -> int:
        return M_NEURONS + (EXTRA if arm in CAPACITY.values() else 0)

    # ------------------------------------------------------------------ firing rates and credit
    def sets(self, side: str) -> dict:
        lay = LAYOUT[side]
        n10, n20, n50, nw = lay["thr10"], lay["primary"], lay["thr50"], lay["window"]
        carriers = {"a0": 0, "b0": n50, "c0": n20, "c1": n20 + 1, "c2": n20 + 2, "c3": n20 + 3}
        zero = [n for n in range(n10) if n not in carriers.values()]
        assert len(zero) >= nw - 1, "the layout has too few zero-credit neurons"
        windows = {key: [carriers[c]] + zero[:nw - 1] for key, c in (("win512", "c1"), ("win1024", "c2"),
                                                                       ("stream", "c3"))}
        return {"n10": n10, "n20": n20, "n50": n50, "carriers": carriers, "windows": windows}

    def rates(self, arm: str, seed: int) -> dict:
        """``{side: (rate [n_off, H, M], stream [H, M])}`` float32; the filler neurons (below
        every threshold) of a budget arm carry the planted ratio of its summed offset-0 rates to
        its source's."""
        out = {}
        for side in collect.SIDES:
            H, M = self.n_heads(side), self.m_neurons(arm)
            N = H * M
            st = self.sets(side)
            base = np.full(N, 0.01)
            base[:st["n50"]], base[st["n50"]:st["n20"]], base[st["n20"]:st["n10"]] = 0.6, 0.3, 0.15
            filler = np.arange(st["n10"], N)
            if arm in BUDGET_ARMS:
                ratio = self.truth["chain"]["budget"][arm]["active_ratio_eval"][self.index(arm, seed),
                                                                                collect.SIDES.index(side)]
                src = base.astype(np.float32).astype(np.float64).sum()
                base[filler] = 0.01 + (ratio - 1.0) * src / len(filler)
                assert 0 <= base[filler].min() and base[filler].max() < 0.1
            rate = np.empty((len(OFFSETS), N))
            rate[0] = base
            for oi, key in ((1, "win512"), (2, "win1024")):
                rate[oi] = 0.01
                rate[oi, st["windows"][key]] = 0.3
            stream = np.full(N, 0.01)
            stream[st["windows"]["stream"]] = 0.3
            out[side] = (rate.reshape(len(OFFSETS), H, M).astype(np.float32), stream.reshape(H, M).astype(np.float32))
        return out

    def credit(self, arm: str, seed: int) -> dict:
        """``{side: [D, H, M]}`` float32 whose sum over the neurons of a document is its number of
        strong links with positive mass (:meth:`mass`): for a budget-role arm the planted
        ``dc_num`` of every definition, the rest on a filler neuron below every threshold; for a
        cap arm the planted dense credit share of the links with positive mass on one dense
        neuron, the rest on a neuron dense only at threshold 0.1 and on one that is not dense
        (neither may count)."""
        out = {}
        mass = self.mass(seed)
        for j, side in enumerate(collect.SIDES):
            H, M = self.n_heads(side), self.m_neurons(arm)
            c = np.zeros((self.D, H * M))
            st = self.sets(side)
            car = st["carriers"]
            if arm in BUDGET_ARMS:
                blocks = self.truth["blocks"][arm]
                i = self.index(arm, seed)

                def dc(name):
                    return np.asarray((blocks.get(name) or blocks["primary"])["dc_num"])[i, j]
                c[:, car["a0"]] = dc("thr50")
                c[:, car["b0"]] = dc("primary") - dc("thr50")
                c[:, car["c1"]], c[:, car["c2"]], c[:, car["c3"]] = dc("win512"), dc("win1024"), dc("stream")
                c[:, car["c0"]] = dc("thr10") - dc("primary") - dc("win512") - dc("win1024") - dc("stream")
                c[:, st["n10"]] = mass[j] - dc("thr10")                  # the filler: below every threshold
            elif arm in CAP_ARMS:
                share = self.truth["chain"]["cap"][arm]["dense_credit"][self.index(arm, seed), j]
                c[:, car["a0"]] = share * mass[j]
                c[:, car["c0"]] = 0.6 * (1 - share) * mass[j]
                c[:, H * M - 1] = 0.4 * (1 - share) * mass[j]
            out[side] = c.reshape(self.D, H, M).astype(np.float32)
        return out

    # ------------------------------------------------------------------ one run
    def tok(self, arm: str, seed: int) -> dict:
        kl = self.truth["arms"][arm]["kl"]
        i = self.index(arm, seed)
        out = {}
        for m in collect.MEASURES:
            p = np.asarray(kl["primary"][m])[i]
            late = np.asarray(kl["late"][m])[i] if "late" in kl else p
            shifted = np.asarray(kl["shifted"][m])[i] if "shifted" in kl else p
            t = np.empty((len(OFFSETS), self.D, T_LEN))
            t[0, :, L_LATE:] = late[:, None]
            t[0, :, :L_LATE] = ((T_LEN * p - (T_LEN - L_LATE) * late) / L_LATE)[:, None]
            # the shifted windows differ from each other by +-10 % and average to the planted value
            spread = np.linspace(-0.1, 0.1, len(OFFSETS) - 1)
            t[1:] = (shifted[None, :] * (1 + spread[:, None]))[:, :, None]
            out[m] = t.astype(np.float32)
        return out

    def link_records(self, arm: str, seed: int) -> dict:
        links = self.truth.get("links") or {}
        ref = links.get("A1", {}).get(seed) if links else None
        if ref is None:
            n = 50
            doc, canc, n80 = np.arange(n) % self.D, np.full(n, 1.5), np.full(n, 200.0)
        else:
            src = links[arm][seed] if arm in links and seed in links[arm] else ref
            doc, canc, n80 = np.asarray(ref["doc"]), np.asarray(src["cancellation"]), np.asarray(src["n80"])
        n = len(doc)
        k = np.arange(n)
        mag = np.where(k % 3 == 0, 2.0, 1.0)
        total = np.where(np.isnan(canc), 0.0, np.where(k % 2 == 0, -mag, mag))
        absv = np.where(np.isnan(canc), 1.0, canc * mag)
        rng = np.random.default_rng(seed)
        return {"link_doc": doc.astype(np.int32), "link_head": (k % self.Hq).astype(np.uint8),
                "link_t": (L_LATE + k % (T_LEN - L_LATE)).astype(np.int16), "link_s": (k % L_LATE).astype(np.int16),
                "link_total": total.astype(np.float32), "link_abs": absv.astype(np.float32),
                "link_n80": np.where(np.isnan(n80), -1, n80).astype(np.int32),
                **{f"link_{b}": rng.uniform(0.0, 0.3, n).astype(np.float32) for b in ("dd", "ds", "sd")}}

    def write_run(self, arm: str, seed: int) -> None:
        cfg, p, truth = self.cfg, self.paths, self.truth
        spec = cfg.arm(arm)
        i = self.index(arm, seed)
        relu = spec.activation == "relu"
        wsha = self.put(p.weights(seed, arm), f"weights {arm} {seed}".encode())
        self.weights_sha[arm, seed] = wsha
        tok = self.tok(arm, seed)
        arrays = {"kl_next_tok": tok["KN"], "kl_attn_tok": tok["KA"]}
        meta_rates, ev_rates = {}, {}
        if relu:
            rates, credit = self.rates(arm, seed), self.credit(arm, seed)
            for s in collect.SIDES:
                arrays[f"rate_{s}"], arrays[f"rate_{s}_stream"] = rates[s]
                arrays[f"credit_{s}_doc"] = credit[s]
            arrays["n_links_doc_head"] = self.links_doc_head.astype(np.int32)
            arrays.update(self.link_records(arm, seed))
            for j, s in enumerate(collect.SIDES):
                H, M = self.n_heads(s), self.m_neurons(arm)
                if arm in BUDGET_ARMS:
                    src_mean = 0.1
                    n_src = H * M_NEURONS
                    rate_mean = truth["chain"]["budget"][arm]["active_ratio_stream"][i, j] * src_mean * n_src / (H * M)
                    hr = truth["chain"]["budget"][arm]["head_ratio_max"][i, j]
                    rate_head = [0.1 * hr] + [0.05 * hr] * (H - 1)
                    frac = math.nan
                else:
                    rate_mean, rate_head = 0.1, [0.1] * H
                    frac = truth["chain"]["cap"][arm]["frac_over"][i, j]
                meta_rates[s] = {"rate_mean": rate_mean, "rate_max": 0.6, "frac_over_cap": frac, "n_dense": 6,
                                 "n_neurons": H * M, "rate_head": rate_head}
                ev_rates[s] = {"mean": float(rates[s][0][0].mean()), "n_dense": {"0.2": 6}, "n_neurons": H * M}
        else:
            for s in collect.SIDES:
                meta_rates[s] = {"rate_mean": math.nan, "rate_max": math.nan, "frac_over_cap": math.nan,
                                 "n_dense": math.nan, "n_neurons": self.n_heads(s) * M_NEURONS,
                                 "rate_head": [math.nan] * self.n_heads(s)}
        npz = _np_bytes(**arrays)
        self.eval_sha[arm, seed] = self.put(p.eval_npz(seed, arm), npz)
        objective = float(np.asarray(truth["arms"][arm]["objective"])[i])
        budget = None
        if arm in BUDGET_ARMS:
            budget = {"source": BUDGET_ARMS[arm], "ramp_frac": 0.0,
                      **{s: {"target": [0.1] * self.n_heads(s), "start": [0.1] * self.n_heads(s)} for s in collect.SIDES}}
        self.put_json(p.arm_meta(seed, arm), {
            **self.stamp(), "seed": seed, "arm": arm, "phase": spec.phase, "steps": STEPS,
            "heldout_loss": objective, "heldout_pattern_kl": objective / 2, "heldout_output_nmse": objective,
            "heldout_rates": meta_rates, "budget": budget, "n_parameters": 1000 + i,
            "constraint": {"kind": "budget" if arm in BUDGET_ARMS else "cap", "met": True},
            **({"calibration_sha256": self.cal_fp} if cfg.design.calibration else {})})
        fidelity = {}
        for oi, off in enumerate(OFFSETS):
            kn, ka = (float(tok[m][oi].astype(np.float64).mean()) for m in ("KN", "KA"))
            fidelity[str(off)] = {"kl_next": kn, "kl_attn": ka, "ce_delta": 0.01, "out_nmse": 0.02,
                                  "kl_attn_head": [ka * (1 + 0.1 * h) for h in range(self.Hq)],
                                  "kl_next_by_stratum": [kn] * 3, "kl_attn_by_stratum": [ka] * 3}
        noise = truth["chain"]["noise_arm"].get(arm, {})
        ev = {**self.stamp(), "code_sha256": dict(CODE), "seed": seed, "arm": arm, "n_docs": self.D, "seq_len": T_LEN,
              "offsets": OFFSETS, "weights_sha256": wsha, "npz_sha256": self.eval_sha[arm, seed],
              "n_parameters": 1000 + i, "fidelity": fidelity,
              "noise_recheck": {f"{collect.KL_KEY[m]}_max_abs_diff": (float(np.asarray(noise[m])[i]) if m in noise
                                                                       else 1e-9) for m in collect.MEASURES}}
        if relu:
            arith = truth["chain"]["credit_arith"].get(arm)
            mass = self.mass(seed)
            # the evaluation's own dense credit: credit of the neurons with offset-0 rate >= 0.2 over
            # the links with positive mass (its dense_credit_denominator)
            dense = {s: float(np.einsum("dhm,hm->", credit[s].astype(np.float64),
                                        rates[s][0][0].astype(np.float64) >= 0.2)) for s in collect.SIDES}
            ev["links_sha256"] = LINKS_SHA
            ev["credit"] = {"arith_max_rel": 1e-5 if arith is None else float(np.asarray(arith)[i]),
                            "n80_pos_median": 322.0, "cancellation_median": 1.6, "pair_share_ratio": 0.4,
                            "pair_share_median": 0.3, "n_links": int(self.den.sum()),
                            **{s: {"dense_credit": {"0.2": dense[s] / float(mass[j].sum())},
                                   "dense_credit_denominator": float(mass[j].sum())}
                               for j, s in enumerate(collect.SIDES)}}
            ev["rates"] = ev_rates
            ev["shards"] = {s: {"n_clusters": 1} for s in collect.SIDES}
        else:
            ev["credit"] = ev["rates"] = ev["shards"] = {"skipped": "linear control"}
        self.put_json(p.eval_json(seed, arm), ev)
        if arm in BUDGET_ARMS:
            self.write_decomposition(arm, seed)

    def write_decomposition(self, arm: str, seed: int) -> None:
        cfg, p, truth = self.cfg, self.paths, self.truth
        i = self.index(arm, seed)
        defs = collect.definitions_of(cfg)
        blocks = truth["blocks"][arm]
        rates = self.rates(arm, seed)
        D, Hq = self.D, self.Hq
        n_def, n_stage = len(defs), len(self.stage_names)
        kn = np.zeros((n_def, 3, n_stage, D))
        ka = np.zeros((n_def, 3, n_stage, D, Hq))
        masks = {s: np.zeros((n_def, self.n_heads(s), self.m_neurons(arm)), dtype=bool) for s in collect.SIDES}
        head_factor = self.dense_head_factor(arm, i)                     # [6, Hq], stages none .. r8
        for di, d in enumerate(defs):
            blk = blocks.get(d["name"]) or blocks["primary"]
            for s in collect.SIDES:
                rate, stream = rates[s]
                src = stream if d["source"] == "stream" else rate[OFFSETS.index(int(d["source"].split(":")[1]))]
                masks[s][di] = src.astype(np.float64) >= d["tau"]
                if d["name"] in blocks:
                    assert masks[s][di].sum() == blocks[d["name"]]["n_dense"][i, collect.SIDES.index(s)], \
                        "the layout does not give the planted n_dense"
            intact_ka = np.asarray(blk["kl_stage"]["KA"])[i, 0]
            for j, stage in enumerate(self.stage_names):
                st = stage if stage != "lin" else "intact"
                v = {m: np.asarray(blk["kl_stage"][m])[i, endpoints.STAGES.index(st)] for m in collect.MEASURES}
                extra = 0.5 if stage == "lin" else 0.0
                # heads hold the value plus/minus a spread that averages out over the heads; in the scope
                # both of the primary block the damage of each head is its planted share (head_factor,
                # mean 1 over the heads, so the mean over the heads stays the planted value)
                spread = (np.arange(Hq) - (Hq - 1) / 2) * 1e-3
                g = (head_factor[endpoints.STAGES.index(st) - 1] if d["name"] == "primary" and st != "intact"
                     else np.ones(Hq))
                for ci in range(3):
                    kn[di, ci, j] = v["KN"] + extra + ci
                    per_head = (intact_ka[:, None] + (v["KA"] - intact_ka)[:, None] * g[None, :]) if ci == 0 \
                        else v["KA"][:, None]
                    ka[di, ci, j] = per_head + extra + ci + spread[None, :]
        kn32, ka32 = kn.astype(np.float32), ka.astype(np.float32)
        arrays = {"def_names": np.asarray([d["name"] for d in defs]), "def_source": np.asarray([d["source"] for d in defs]),
                  "def_tau": np.asarray([d["tau"] for d in defs], dtype=np.float64),
                  "dense_mask_q": masks["q"], "dense_mask_k": masks["k"], "kl_next_doc": kn32, "kl_attn_doc_head": ka32,
                  "computed": np.ones((n_def, 3, n_stage), dtype=bool), "stage_names": np.asarray(self.stage_names),
                  "scope_names": np.asarray(SCOPES)}
        intact_idx = self.stage_names.index("intact")
        intact_mean = float(ka32[0, 0, intact_idx].astype(np.float64).mean())
        intact_head = ka32[0, 0, intact_idx].astype(np.float64)                          # [D, Hq]
        tnb = truth["neighbors"]
        nb = (np.asarray(tnb["ka_damage_head"])[i] if arm == "A2"
              else np.zeros((T.N_DRAWS, 6, Hq)))                                         # [draws, 6, Hq]
        covered = np.asarray(tnb["covered"])[i] if arm == "A2" else np.ones((T.N_DRAWS, Hq), dtype=bool)
        nb_arr = np.empty((nb.shape[0], 6, D, Hq))
        for j, stage in enumerate(self.nb_stage_names):
            nb_arr[:, j] = intact_head[None, :, :] + nb[:, endpoints.STAGES[1:].index(stage)][:, None, :]
        arrays["nb_kl_attn_doc_head"] = nb_arr.astype(np.float32)
        arrays["nb_stage_names"] = np.asarray(self.nb_stage_names)
        arrays["nb_covered_head"] = covered.astype(bool)
        # the planted world takes its covered heads as the valid ones (covered and reading a dense block)
        arrays["nb_valid_head"] = covered.astype(bool)
        # "Block und Nachbarn" (module docstring): raw next-token KL of the first draws, distance R²
        n_logit = min(int(cfg.eval.neighbor_sets_logits), nb.shape[0])
        matched = np.arange(nb.shape[0]) % 4 != 3
        kn_intact_doc = kn32[0, 0, self.stage_names.index("intact")].astype(np.float64)          # [D]
        nb_next = np.empty((n_logit, len(self.nb_stage_names), D))
        for j, stage in enumerate(self.nb_stage_names):
            damage = KN_NB_STEP * (np.arange(n_logit) + 1) * KN_NB_RESIDUAL[endpoints.STAGES[1:].index(stage)]
            nb_next[:, j] = kn_intact_doc[None, :] + np.where(matched[:n_logit], damage, KN_NB_UNMATCHED)[:, None]
        blk_r2 = R2_BLOCK[0] + R2_BLOCK[1] * np.arange(len(BLOCK_NAMES))[:, None] + R2_BLOCK[2] * np.arange(Hq)[None, :]
        nb_blk_r2 = 0.5 * blk_r2[None] + 0.001 * np.arange(n_logit)[:, None, None]
        blk_r2[BLOCK_NAMES.index("ss"), 1] = np.nan
        arrays.update(nb_kl_next_doc=nb_next.astype(np.float32), nb_fully_matched=matched, blk_r2_dist=blk_r2,
                      nb_blk_r2_dist=np.where(covered[:n_logit, None, :], nb_blk_r2, np.nan),
                      block_names=np.asarray(BLOCK_NAMES))
        primary = truth["blocks"][arm]["primary"]["kl_stage"]
        for m in collect.MEASURES:
            base = np.repeat(np.asarray(primary[m])[i, 0][:, None], T_LEN, axis=1)
            arrays[f"{collect.KL_KEY[m]}_tok_intact"] = base.astype(np.float32)
            arrays[f"{collect.KL_KEY[m]}_tok_none"] = (base + np.arange(T_LEN)[None, :] * 0.01).astype(np.float32)
        npz = _np_bytes(**arrays)
        zsha = self.put(p.decompose_npz(seed, arm), npz)
        self.dec_sha[arm, seed] = zsha
        uncovered = float(tnb["uncovered_share"][i]) if arm == "A2" else 0.0
        damage_share = float(tnb["uncovered_damage_share"][i]) if arm == "A2" else 0.0
        self.put_json(p.decompose_json(seed, arm), {
            **self.stamp(), "code_sha256": dict(CODE), "weights_sha256": self.weights_sha[arm, seed],
            "eval_npz_sha256": self.eval_sha[arm, seed], "npz_sha256": zsha, "seed": seed, "arm": arm, "n_docs": D,
            "definitions": [{**d, "same_set_as": None} for d in defs],
            "blocks": {d["name"]: {s: {"n_dense": int(masks[s][di].sum()),
                                       "n_dense_head": masks[s][di].sum(1).tolist(),
                                       "credit_head": [0.1] * self.n_heads(s)} for s in collect.SIDES}
                       for di, d in enumerate(defs)},
            "intact": {"kl_next": float(kn32[0, 0, intact_idx].mean()), "kl_attn": intact_mean,
                       "kl_attn_head": ka32[0, 0, intact_idx].astype(np.float64).mean(0).tolist()},
            "per_head_attn": {d["name"]: {st: ka32[di, 0, self.stage_names.index(st)].astype(np.float64).mean(0).tolist()
                                          for st in REAL_STAGES[1:]} for di, d in enumerate(defs)},
            "neighbors": {"n_draws": T.N_DRAWS, "uncovered_share": uncovered, "uncovered_damage_share": damage_share,
                          "uncovered_blocks": {"q": [], "k": [1] if i == 2 else []},
                          "credit_ratio_mean": 0.9 + 0.01 * i},
            "blocks_logit": {"per_head": {"cov_share": {"dd": [0.5] * Hq}, "r2_dist_full": [0.9] * Hq}},
        })

    def dense_head_factor(self, arm: str, i: int) -> np.ndarray:
        """``[6, Hq]``: per stage none .. r8 the share of each query head in the damage of the
        primary block of the budget arm (index ``i`` of its seeds), times the layer damage: the
        planted ``ka_dense_head`` over the mean over the documents of the planted stage minus
        intact; 1 for another arm and where the planted damage is 0.  Its mean over the heads must
        be 1 (the layer value is the mean over the heads)."""
        out = np.ones((len(endpoints.STAGES) - 1, self.Hq))
        dense = self.truth["neighbors"].get("ka_dense_head") if arm == "A2" else None
        if dense is None:
            return out
        ka = np.asarray(self.truth["blocks"][arm]["primary"]["kl_stage"]["KA"])[i]
        for k in range(out.shape[0]):
            layer = float((ka[k + 1] - ka[0]).mean())
            if layer != 0.0:
                out[k] = np.asarray(dense)[i, k] / layer
            else:
                assert np.all(np.asarray(dense)[i, k] == 0.0), "a planted head damage where the layer has none"
        assert np.allclose(out.mean(axis=1), 1.0, rtol=0, atol=1e-12), "ka_dense_head does not average to the layer"
        return out

    # ------------------------------------------------------------------ experiment level
    def write_baselines(self, overlap_docs=(3, 7), pool: dict | None = None) -> None:
        p, ch = self.paths, self.truth["chain"]
        n_off = len(OFFSETS)
        links = np.repeat(self.links_doc_head[None], n_off, axis=0).astype(np.int32)
        rng = np.random.default_rng(5)
        # whole-number surprisal: the tercile edges fall on values that occur (ties at the edges)
        sur = rng.integers(0, 9, (n_off, self.D, T_LEN)).astype(np.float64)
        ent = rng.gamma(2.0, 1.0, (n_off, self.D, T_LEN))
        sur[:, :, 0] = ent[:, :, 0] = np.nan
        zsha = self.put(p.baselines_npz, _np_bytes(strong_links_doc_head=links, surprisal=sur.astype(np.float32),
                                                   prior_entropy=ent.astype(np.float32)))
        pool_facts = {"text_separation": {"min_gap": 50}, "counts": {"eval": self.D}, "content_sha256": dict(POOL_SHA),
                      "format_version": collect.pool_format_version(), "fingerprint": POOL_FP,
                      "eval_train_overlap": {"ngram": 50, "n_docs": self.D, "n_docs_with_shared_run": len(overlap_docs),
                                             "docs": [{"doc": d, "longest_run": 60, "shared_starts": [0]}
                                                      for d in overlap_docs]}}
        pool_facts.update(pool or {})
        self.put_json(p.baselines_json, {
            **self.stamp(), "npz_sha256": zsha, "links_sha256": LINKS_SHA, "n_docs": self.D, "seq_len": T_LEN,
            "offsets": OFFSETS,
            "native": {"ce": 3.0, "strong_links_per_doc": float(self.den.mean()),
                       "strong_links_head": links[0].astype(np.int64).sum(0).tolist(), "strong_links_per_24_docs": 24.0},
            "noise_floor": {"kl_next_mean": ch["noise_native"]["KN"], "kl_attn_mean": ch["noise_native"]["KA"]},
            "mean_ablation": {"kl_next": ch["scale"]["KN_mean_ablation"]},
            "uniform_attention": {"kl_attn": ch["scale"]["KA_uniform"]},
            "identity_known_answer": {"kl_next": ch["identity_kl"]["KN"], "kl_attn": ch["identity_kl"]["KA"]},
            "pool": pool_facts})

    def write_selfcheck(self) -> None:
        ch = self.truth["chain"]
        self.put_json(self.paths.selfcheck_json, {
            **{k: v for k, v in self.stamp().items() if k != "provenance"},
            "rel_err_attn_out": ch["adapter_rel_err"], "rel_err_hook": ch["adapter_rel_err"] / 3,
            "kl_native_vs_rehooked": ch["adapter_kl"], "rel_err_logits": 1e-5, "rel_err_logits_noise": 2e-5,
            "kl_noise": 1e-9, "provenance": {"git": GIT}})

    def write_compare(self) -> None:
        """The comparison files: ``f_sums`` split over the two query-position halves and
        ``f_sums_head`` over the query heads in the shares ``F_HEAD``.  A neighbour draw
        ``{"nb": sums, "block": sums}`` whose block value is the pair's block sums covers both heads
        (its neighbour sums split as the others); one whose block value is ``F_HEAD[1]`` times them
        (planted_truth) covers head 1 alone: head 1 holds its neighbour sums, head 0 other sums
        that must not count."""
        sub, seeds = self.truth["subspace"], [int(s) for s in self.cfg.seeds]
        records, sums, heads = [], [], []

        def add(kind, rank, draw, arms, pair, value, head=None, covered=None):
            """One record of ``value`` (sums xy, xx, yy over the query heads), split over the heads in
            the shares F_HEAD, or with the per-head sums ``head`` [3, D_sub, Hq] (xy, xx, yy) as
            given (``value`` their sum over the covered heads); f_sums holds the sums over all heads
            split over the two halves."""
            a, b = (int(x) for x in pair.split("-")) if isinstance(pair, str) else (pair, pair)
            if head is None:
                total = np.stack([np.asarray(value[k], dtype=np.float64) for k in ("xy", "xx", "yy")])   # [3, D_sub]
                head = total[..., None] * np.asarray(F_HEAD)
            else:
                total = head.sum(axis=-1)
            if isinstance(pair, str) and pair in self.swap_pairs:
                a, b, total, head = b, a, total[[0, 2, 1]], head[[0, 2, 1]]
            records.append({"kind": kind, "rank": rank, "draw": draw, "arm_a": arms[0], "seed_a": a, "arm_b": arms[1],
                            "seed_b": b, "f": 0.9, "f_early": 0.9, "f_late": 0.9, "covered_heads": covered})
            sums.append(np.stack([np.stack([0.25 * t, 0.75 * t]) for t in total]))
            heads.append(head)

        def neighbor(pair, k, entry):
            block = sub["block"].get(pair)
            nb = [np.asarray(entry["nb"][key], dtype=np.float64) for key in ("xy", "xx", "yy")]
            if block is None or all(np.array_equal(entry["block"][key], block[key]) for key in ("xy", "xx", "yy")):
                return None, [0, 1]
            assert all(np.array_equal(entry["block"][key], F_HEAD[1] * np.asarray(block[key])) for key in block), \
                f"the writer cannot encode the neighbour draw {k} of {pair}: its block value is neither the pair's " \
                "nor that of head 1"
            other = (-2.0 * nb[0], 3.0 * nb[1], 0.5 * nb[2])           # head 0, not covered: must not count
            return np.stack([np.stack([o, v], axis=-1) for o, v in zip(other, nb)]), [1]

        budget, path = "A2", {0: "A3", **PATH}
        for kind in ("block", "block_full"):
            for pair, v in sub[kind].items():
                add(kind, None, None, (budget, budget), pair, v)
        for pair, draws in sub["neighbors"].items():
            for k in reversed(range(len(draws))):
                head, covered = neighbor(pair, k, draws[k])
                add("neighbors", None, k, (budget, budget), pair, draws[k]["nb"], head, covered)
        for kind in ("path", "path_full"):
            for r, pairs in sub[kind].items():
                for pair, v in pairs.items():
                    add(kind, r, None, (path[r], path[r]), pair, v)
        for r, per_seed in sub["block_vs_path"].items():
            for s, v in per_seed.items():
                add("block_vs_path", r, None, (budget, path[r]), int(s), v)
        npz = _np_bytes(f_sums=np.stack(sums), f_sums_head=np.stack(heads))
        zsha = self.put(self.paths.compare_npz, npz)
        inputs = []
        for (arm, seed), w in sorted(self.weights_sha.items()):
            if arm in ("A2", "A3", *PATH.values()):
                inputs.append({"seed": seed, "arm": arm, "file": "weights", "sha256": w})
        for (arm, seed), z in sorted(self.dec_sha.items()):
            if arm == "A2":
                inputs.append({"seed": seed, "arm": arm, "file": "decompose_npz", "sha256": z})
        self.put_json(self.paths.compare_json, {**self.stamp(), "code_sha256": dict(CODE), "seeds": seeds,
                                                "inputs": inputs, "missing": [], "rejected": [],
                                                "compare_npz_sha256": zsha, "f_comparisons": records})

    def write_logs(self) -> None:
        gap = self.truth.get("training_gap")
        cfg = self.cfg
        for seed in cfg.seeds:
            by_phase: dict[int, list[str]] = {1: [], 2: []}
            for arm in ("A1", "A2", "A3"):
                for step in range(STEPS):
                    # fidelity error f = loss_pattern + 0.5 loss_output (the config's weights)
                    f, out = 1.0, 1.0
                    if arm == "A1" and gap is not None:
                        f, out = 1.0 + 7.0, 1.6                   # outside both windows: must not count
                        if 70 <= step < 75:
                            f = 1.0 + gap["gap_75"] + 0.01 * (seed - 1)
                        elif 95 <= step < 100:
                            f = 1.0 + gap["gap_end"] + 0.02 * (seed - 1)
                    rec = {"step": step, "arm": arm, "loss_pattern": f - 0.5 * out, "loss_output": out,
                           "loss": f + 0.3, "hinge_q": 0.3, "hinge_k": 0.0}
                    by_phase[cfg.arm(arm).phase].append(json.dumps(rec))
            for phase, lines in by_phase.items():
                path = self.paths.train_log(seed, phase)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("\n".join(lines[:5] + ['{"step": 3, "arm": "A1", "loss_pat'] + lines[5:]) + "\n")

    def write_paircheck(self) -> None:
        for arm in ("A1", "A2"):
            for seed in self.cfg.arm_seeds(arm):
                if (arm, seed) not in self.eval_sha:
                    continue
                self.put_json(self.paths.paircheck_json(seed, arm), {
                    **self.stamp(), "code_sha256": dict(CODE), "weights_sha256": self.weights_sha[arm, seed],
                    "eval_npz_sha256": self.eval_sha[arm, seed], "links_sha256": LINKS_SHA, "seed": seed, "arm": arm,
                    "n_links": 9, "n_no_pair": 1, "n_self_link": 2, "n_key_silent": 0,
                    "links": {"chance_given_query": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, None, None, None],
                              "chance": [0.05] * 6 + [None] * 3},
                    "summary": {"n_classified": 6, "frac_shared_context": 0.5, "mean_chance_given_query": 0.35,
                                "mean_chance": 0.05, "n_links_per_head": [4, 5], "n_classified_per_head": [3, 3],
                                "by_class": {"dense_dense": {"n_links": 4, "frac_shared_context": 0.5},
                                             "dense_sparse": {"n_links": 2, "frac_shared_context": 0.5},
                                             "sparse_sparse": {"n_links": 0, "frac_shared_context": None}},
                                "known_answer": {"passed": True}},
                    "skipped": {}})

    def write_calibration(self, name: str, passed=True, outside=False) -> None:
        cal = self.truth["chain"].get("calibration") or {"passed": passed, "outside_factor3": outside}
        path = RunPaths.make(self.root, name).report_dir / "calibration.json"
        self.put_json(path, {"experiment": name, "passed": cal["passed"], "outside_factor3": cal["outside_factor3"],
                             "pending": []})

    def write_heads(self, name: str, classes: list[str]) -> None:
        path = RunPaths.make(self.root, name).characterize_dir / "heads.json"
        self.put_json(path, {"model": self.cfg.model.name, "revision": self.cfg.model.revision,
                             "choice": {"layer": self.cfg.model.layer, "head_classes": classes}})

    def write(self, calibration: bool = True) -> "Synthetic":
        """Every result file.  With ``design.calibration`` the calibration's report comes first
        (a stand-in, :meth:`write_calibration`; ``calibration`` False keeps the report that is
        there), and every run records its fingerprint, as the training of the main grid does."""
        name = self.cfg.design.calibration
        if name:
            if calibration:
                self.write_calibration(name)
            self.cal_fp = pins.read_calibration_fingerprint(self.root, name)
        for spec in self.cfg.arms:
            if spec.name not in self.truth["arms"]:
                continue
            for seed in self.seeds_of(spec.name):
                self.write_run(spec.name, seed)
        self.write_baselines()
        self.write_selfcheck()
        self.write_compare()
        self.write_logs()
        self.write_paircheck()
        return self


# =========================================================================== comparison
def assert_same(got, want, where: str = "bundle", rtol: float = 2e-6, atol: float = 0.0) -> None:
    """Every entry of ``want`` is in ``got`` with the same value (arrays to ``rtol``, NaN where
    ``want`` has NaN); ``got`` may hold more keys (the caller checks them)."""
    if isinstance(want, dict):
        assert isinstance(got, dict), f"{where}: {type(got).__name__} instead of a mapping"
        for k, v in want.items():
            assert k in got, f"{where}: key {k!r} missing (has {sorted(map(str, got))})"
            assert_same(got[k], v, f"{where}[{k!r}]", rtol, atol)
    elif isinstance(want, (list, tuple)) and want and isinstance(want[0], dict):
        assert len(got) == len(want), f"{where}: {len(got)} entries instead of {len(want)}"
        for i, (g, w) in enumerate(zip(got, want)):
            assert_same(g, w, f"{where}[{i}]", rtol, atol)
    elif isinstance(want, (bool, str)) or want is None:
        assert got == want, f"{where}: {got!r} != {want!r}"
    else:
        w = np.asarray(want, dtype=np.float64)
        g = np.asarray(got, dtype=np.float64)
        assert g.shape == w.shape, f"{where}: shape {g.shape} instead of {w.shape}"
        np.testing.assert_allclose(g, w, rtol=rtol, atol=atol, equal_nan=True, err_msg=where)


def planted_truth(n_docs: int = 12, **kw) -> dict:
    """The clear "Ja" of the rule tests with values that differ by seed and side wherever the
    chain has a per-seed entry, a link without a total and the arms' objectives; strong links
    without positive mass (:func:`no_mass`, in every ``dc_den``); neighbour damage and dense
    damage that differ by query head (``HEAD_NB``, ``HEAD_DENSE``), heads not covered in some
    draws, a share of the damage without comparison set; F neighbour draws that cover one head
    (every third draw: its block value is that of head 1, ``F_HEAD[1]`` times the pair's)."""
    truth = T.make_bundle(n_docs=n_docs, **kw)
    ch = truth["chain"]
    for a, v in ch["cap"].items():
        S = len(truth["arms"][a]["seeds"])
        v["dense_credit"] = 0.001 * (1 + np.arange(S)[:, None] + 0.5 * np.arange(2)[None, :])
        v["frac_over"] = 0.001 * (2 + np.arange(S)[:, None] + 0.25 * np.arange(2)[None, :])
    for a, v in ch["budget"].items():
        S = len(truth["arms"][a]["seeds"])
        v["active_ratio_stream"] = 0.99 + 0.001 * (np.arange(S)[:, None] + 3 * np.arange(2)[None, :])
        v["head_ratio_max"] = 1.03 + 0.002 * (np.arange(S)[:, None] + 2 * np.arange(2)[None, :])
        v["active_ratio_eval"] = 1.0 + 0.004 * (np.arange(S)[:, None] - np.arange(2)[None, :])
    for a, v in ch["noise_arm"].items():
        for m in v:
            v[m] = v[m] * (1 + 0.1 * np.arange(len(v[m])))
    ch["credit_arith"] = {a: 1e-5 * (1 + np.arange(len(v))) for a, v in ch["credit_arith"].items()}
    for s, entry in truth["links"]["A1"].items():
        for a in truth["links"]:
            truth["links"][a][s]["cancellation"] = truth["links"][a][s]["cancellation"].copy()
            truth["links"][a][s]["cancellation"][5] = np.nan
    S = len(truth["seeds"])
    nb = truth["neighbors"]
    nb["uncovered_share"] = np.array([0.0, 0.01, 0.02])[:S]
    nb["uncovered_damage_share"] = np.array([0.0, 0.03, 0.05])[:S]
    # per query head: the neighbour damage HEAD_NB times the layer value, head 0 not covered in every
    # fourth draw (from draw 1), the damage of the dense blocks HEAD_DENSE times the layer value
    nb["ka_damage_head"] = np.asarray(nb["ka_damage"])[..., None] * np.asarray(HEAD_NB)
    nb["covered"] = np.ones(nb["ka_damage_head"].shape[:2] + (2,), dtype=bool)
    nb["covered"][:, 1::4, 0] = False
    nb["ka_dense_head"] = np.asarray(nb["ka_dense_head"]) * np.asarray(HEAD_DENSE)
    # strong links without positive mass (no_mass): dc_den [S, 2, D] of every block
    links = np.asarray(truth["blocks"]["A2"]["primary"]["dc_den"], dtype=np.float64)
    for a, defs in truth["blocks"].items():
        den = np.stack([links[None, :] - no_mass(int(s), len(links)) for s in truth["arms"][a]["seeds"]])
        for blk in defs.values():
            blk["dc_den"] = den.copy()
    # F: every third neighbour draw covers query head 1 alone, its block value is that head's share
    for pair, draws in truth["subspace"]["neighbors"].items():
        block = truth["subspace"]["block"][pair]
        truth["subspace"]["neighbors"][pair] = [
            {"nb": e["nb"], "block": {key: F_HEAD[1] * np.asarray(v) for key, v in block.items()}} if k % 3 == 2 else e
            for k, e in enumerate(draws)]
    return truth


def expected_design(cfg) -> dict:
    return {"kind": cfg.design.kind, "cap": "A1", "budget": "A2", "budget_dense_start": "A2dense", "linear": "LIN", "alt_cap": "A1c5",
            "alt_budget": "A2c5", "path": {0: "A3", **{r: a for r, a in PATH.items() if a in {x.name for x in cfg.arms}}},
            "capacity": {r: a for r, a in CAPACITY.items() if a in {x.name for x in cfg.arms}},
            "n_docs": cfg.data.eval_docs, "n_docs_subspace": T.N_SUB, "n_draws": T.N_DRAWS, "n_nb_f": 10,
            "planned": {a.name: cfg.arm_seeds(a.name) for a in cfg.arms}}


@pytest.fixture(scope="module", params=[(2, 2), (2, 1)], ids=["heads2-2", "heads2-1"])
def planted(request, tmp_path_factory):
    """The planted world on 12 documents, written once per head layout (key sharing: 2-1)."""
    root = tmp_path_factory.mktemp(f"planted{request.param[0]}{request.param[1]}")
    cfg = syn_cfg(characterization="char")
    truth = planted_truth()
    syn = Synthetic(root, cfg, truth, heads=request.param).write()
    syn.write_heads("char", ["positional", "content"])
    return syn, collect.collect(cfg, root)


# =========================================================================== known answers
def test_helpers_agree_with_the_modules_that_import_torch():
    from dauerfeuer import data, decompose, evaluate
    from dauerfeuer.session import config_sha

    assert collect.pool_format_version() == data.POOL_FORMAT_VERSION
    assert collect.RATIO_GUARD_REL == evaluate.RATIO_GUARD_REL
    for cfg in (syn_cfg(), syn_cfg(seeds=(3, 1, 2), arm_seeds={"A1c5": [3], "A2c5": [3]})):
        assert collect.config_sha256(cfg) == config_sha(cfg)
        assert collect.definitions_of(cfg) == decompose.block_definitions(cfg)
    from conftest import tiny_cfg

    cfg = tiny_cfg()
    assert collect.definitions_of(cfg) == decompose.block_definitions(cfg)
    assert collect.config_sha256(cfg) == config_sha(cfg)


def test_design_lists_roles_sizes_and_the_plan():
    cfg = syn_cfg(arm_seeds={"A1c5": [0], "A2c5": [0]})
    assert collect.design_of(cfg) == expected_design(cfg)
    assert collect.design_of(cfg)["planned"]["A2c5"] == [0]
    assert collect.design_of(syn_cfg(only_cap=True)) is None


def test_every_bundle_array_is_the_planted_one(planted):
    syn, res = planted
    truth, b = syn.truth, res["bundle"]
    assert b["seeds"] == [0, 1, 2]
    assert b["design"] == expected_design(syn.cfg)
    # arms: every reading of the truth, the objective, the seeds
    assert sorted(b["arms"]) == sorted(truth["arms"])
    for a, want in truth["arms"].items():
        assert b["arms"][a]["seeds"] == list(want["seeds"])
        assert_same(b["arms"][a]["kl"], want["kl"], f"arms[{a}].kl")
        assert_same(b["arms"][a]["objective"], want["objective"], f"arms[{a}].objective", rtol=1e-12)
        # readings the truth does not have are the window mean (the writer's constant value)
        for rd in set(b["arms"][a]["kl"]) - set(want["kl"]):
            assert_same(b["arms"][a]["kl"][rd], want["kl"]["primary"], f"arms[{a}].kl[{rd}]")
    # blocks: every planted definition, stage order by name; dc_den [S, 2, D] = per side the
    # credit over all neurons = the strong links with positive mass (no_mass subtracted)
    for a, defs in truth["blocks"].items():
        assert list(b["blocks"][a]) == [d["name"] for d in collect.definitions_of(syn.cfg)]
        for name, blk in defs.items():
            assert_same(b["blocks"][a][name]["n_dense"], blk["n_dense"], f"blocks[{a}][{name}].n_dense", rtol=0)
            assert_same(b["blocks"][a][name]["dc_num"], blk["dc_num"], f"blocks[{a}][{name}].dc_num", rtol=1e-5)
            assert_same(b["blocks"][a][name]["dc_den"], blk["dc_den"], f"blocks[{a}][{name}].dc_den", rtol=1e-6)
            assert_same(b["blocks"][a][name]["kl_stage"], blk["kl_stage"], f"blocks[{a}][{name}].kl_stage")
    assert b["blocks"]["A2"]["primary"]["dc_den"].shape == (3, 2, syn.D)
    den = b["blocks"]["A2"]["primary"]["dc_den"]
    assert np.allclose(den[1, 0], syn.den - no_mass(1, syn.D)[0]) and not np.allclose(den[1, 0], den[1, 1])
    # neighbours: raw draws minus the intact mean, stages by name; per query head minus the head's
    # intact mean, the dense blocks' damage per head, the covered heads and both shares
    nb, want = b["neighbors"], truth["neighbors"]
    assert_same(nb["ka_damage"], want["ka_damage"], "neighbors.ka_damage", atol=2e-8)
    assert_same(nb["ka_damage_head"], want["ka_damage_head"], "neighbors.ka_damage_head", atol=4e-8)
    assert nb["covered"].dtype == np.bool_ and np.array_equal(nb["covered"], want["covered"])
    assert not nb["covered"][:, 1, 0].any() and nb["covered"][:, 0].all()
    assert_same(nb["ka_dense_head"], want["ka_dense_head"], "neighbors.ka_dense_head", atol=4e-8)
    assert not np.allclose(nb["ka_dense_head"][:, :, 0], nb["ka_dense_head"][:, :, 1])
    assert_same(nb["uncovered_share"], want["uncovered_share"], "neighbors.uncovered")
    assert_same(nb["uncovered_damage_share"], want["uncovered_damage_share"], "neighbors.uncovered_damage_share")
    # F sums: both query-position halves, the swapped pair 0-2 restored, draws in order; a neighbour
    # draw holds its sums and the block's over the heads it covers (draw 2: head 1 alone)
    assert_same(b["subspace"], truth["subspace"], "subspace", rtol=1e-12)
    assert sorted(b["subspace"]["block"]) == ["0-1", "0-2", "1-2"]
    for pair in ("0-1", "0-2"):
        draw2, block = b["subspace"]["neighbors"][pair][2], truth["subspace"]["block"][pair]
        np.testing.assert_array_equal(draw2["block"]["xx"], F_HEAD[1] * np.asarray(block["xx"]))
        np.testing.assert_array_equal(draw2["nb"]["yy"], truth["subspace"]["neighbors"][pair][2]["nb"]["yy"])
    # links: cap arm and path arms, NaN cancellation where the total is 0
    assert sorted(b["links"]) == sorted(LINK_ARMS)
    assert_same(b["links"], truth["links"], "links", rtol=1e-6)
    assert np.isnan(b["links"]["A1"][0]["cancellation"][5])
    assert all(b["links"][a][s]["doc"] is b["links"]["A1"][s]["doc"] for a in LINK_ARMS for s in (0, 1, 2))
    # chain: every number
    ch, want = b["chain"], truth["chain"]
    for key in ("adapter_rel_err", "adapter_kl", "identity_kl", "scale", "noise_native", "noise_arm", "calibration"):
        assert_same(ch[key], want[key], f"chain.{key}", rtol=1e-12)
    assert_same(ch["cap"], want["cap"], "chain.cap", rtol=1e-5)
    assert sorted(ch["cap"]) == sorted(CAP_ARMS)
    assert_same(ch["budget"], want["budget"], "chain.budget", rtol=1e-6)
    assert sorted(ch["budget"]) == sorted(BUDGET_ARMS)
    assert_same(ch["credit_arith"], want["credit_arith"], "chain.credit_arith", rtol=1e-12)
    others = sorted(set(ch["credit_arith"]) - set(want["credit_arith"]))
    assert others == sorted((set(CAP_ARMS) | set(BUDGET_ARMS)) - {"A1", "A2"})
    assert all(np.all(ch["credit_arith"][a] == 1e-5) for a in others)
    assert ch["data_ok"] is True
    assert ch["rel_err_logits"] == 1e-5 and ch["rel_err_logits_noise"] == 2e-5 and ch["kl_noise"] == 1e-9
    # training gap: the windows [70 %, 75 %) and [95 %, 100 %), mean over seeds
    assert b["training_gap"]["gap_75"] == pytest.approx(truth["training_gap"]["gap_75"], rel=1e-12)
    assert b["training_gap"]["gap_end"] == pytest.approx(truth["training_gap"]["gap_end"], rel=1e-12)


def test_nothing_is_missing_in_the_planted_world(planted):
    syn, res = planted
    assert res["problems"] == []
    assert res["tables"]["data_check"] == {"ok": True, "reasons": []}
    assert res["tables"]["provenance"]["commits"] == [GIT]
    assert res["inputs"][syn.paths.eval_npz(0, "A1").relative_to(syn.root).as_posix()] == syn.eval_sha["A1", 0]


def test_tables_hold_the_planted_numbers(planted):
    syn, res = planted
    tab, truth = res["tables"], syn.truth
    a1 = tab["arms"]["A1"]
    kn = [float(np.asarray(truth["arms"]["A1"]["kl"]["primary"]["KN"])[i].mean()) for i in range(3)]
    assert a1["summary"]["KN"]["mean"] == pytest.approx(np.mean(kn), rel=1e-6)
    assert a1["summary"]["KN"]["sd"] == pytest.approx(np.std(kn, ddof=1), rel=1e-5)
    assert a1["summary"]["KN"]["n"] == 3
    # dense credit over the links with positive mass next to the evaluation's own number, and the
    # links without positive mass per side (section 3, "Credit")
    for s in (0, 1, 2):
        for j, side in enumerate(collect.SIDES):
            row = a1["per_seed"][s]["credit_side"][side]
            share = truth["chain"]["cap"]["A1"]["dense_credit"][s, j]
            assert row["dense_credit_positive_mass"] == pytest.approx(share, rel=1e-5)
            assert row["dense_credit_evaluation"] == pytest.approx(share, rel=1e-5)
            assert row["n_links_no_mass"] == int(no_mass(s, syn.D)[j].sum())
    assert a1["per_seed"][1]["credit_side"]["q"]["n_links_no_mass"] == 1
    assert a1["per_seed"][2]["credit_side"]["k"]["n_links_no_mass"] == 3          # documents 3, 7, 11
    # E1 table: DC per seed and side = sum of dc_num over the sum of dc_den of that side
    blk = tab["blocks"]["A2"]["thr10"][2]
    t10 = truth["blocks"]["A2"]["thr10"]
    want = t10["dc_num"][2].sum(axis=1) / t10["dc_den"][2].sum(axis=1)
    assert [blk["dc"]["q"], blk["dc"]["k"]] == pytest.approx(want.tolist(), rel=1e-5)
    stage = truth["blocks"]["A2"]["thr10"]["kl_stage"]["KA"][2]
    assert blk["damage"]["KA"]["none"] == pytest.approx(float(np.mean(stage[1] - stage[0])), rel=1e-5)
    # parity table, paircheck summaries, logs
    assert tab["parity"]["A2"][1]["k"]["head_ratio_max"] == pytest.approx(truth["chain"]["budget"]["A2"]["head_ratio_max"][1, 1])
    pc = tab["paircheck"]["A1"][0]
    assert pc["n_classified"] == 6 and pc["n_links"] == 9 and pc["mean_chance_given_query"] == 0.35
    assert pc["excluded"] == {"no_pair": 1, "self_link": 2, "key_silent": 0}
    assert pc["chance_given_query"][:2] == [0.1, 0.2] and pc["n_links_per_head"] == [4, 5]
    assert pc["mean_chance"] == 0.05 and pc["by_class"]["dense_dense"]["n_links"] == 4
    # the neighbour summary of the decomposition per seed
    assert tab["neighbors"][2]["uncovered_damage_share"] == 0.05
    assert tab["neighbors"][2]["uncovered_blocks"] == {"q": [], "k": [1]}
    assert tab["neighbors"][1]["credit_ratio_mean"] == pytest.approx(0.91)
    # the F records with the heads a neighbour draw covers
    nb_rec = [e for e in tab["subspace"] if e["kind"] == "neighbors"]
    assert {tuple(e["covered_heads"]) for e in nb_rec} == {(0, 1), (1,)}
    assert all(e["covered_heads"] is None for e in tab["subspace"] if e["kind"] != "neighbors")
    assert tab["training_gap"] == res["bundle"]["training_gap"]


def test_exploratory_splits_by_hand(planted):
    syn, res = planted
    ex = res["tables"]["exploratory"]
    # head classes: per class the KA of the arms (kl_attn_head = KA (1 + 0.1 h)), the recovery as a
    # ratio of sums over the class's heads
    hc = ex["head_classes"]
    assert hc["available"] and hc["classes"] == ["positional", "content"]
    ka = {a: np.mean([np.asarray(syn.truth["arms"][a]["kl"]["primary"]["KA"])[i].mean() for i in range(3)])
          for a in ("A1", "A2", "A4r2")}
    for h, cls in enumerate(("positional", "content")):
        row = hc["per_class"][cls]
        assert row["KA"]["A1"] == pytest.approx(ka["A1"] * (1 + 0.1 * h), rel=1e-5)
        want = (ka["A1"] - ka["A4r2"]) / (ka["A1"] - ka["A2"])
        assert row["recovery"]["A4r2"] == pytest.approx(want, rel=1e-4)
    # damage per head: per_head_attn primary/none minus intact; the planted none - intact at head h
    # is the planted stage difference times the head's share HEAD_DENSE[h] (spread cancels)
    stage = syn.truth["blocks"]["A2"]["primary"]["kl_stage"]["KA"]
    want = float(np.mean([(stage[i, 1] - stage[i, 0]).mean() for i in range(3)]))
    assert hc["per_class"]["content"]["damage_none"] == pytest.approx(HEAD_DENSE[1] * want, rel=1e-4)
    assert hc["per_class"]["positional"]["damage_none"] == pytest.approx(HEAD_DENSE[0] * want, rel=1e-4)
    # overlap: KN and KA of A1 and A2 without documents 3 and 7
    ov = ex["overlap"]
    assert ov["recorded"] and ov["docs"] == [3, 7] and ov["n_kept"] == 10
    keep = np.ones(12, dtype=bool)
    keep[[3, 7]] = False
    for a in ("A1", "A2"):
        kn = np.asarray(syn.truth["arms"][a]["kl"]["primary"]["KN"])
        assert ov["arms"][a]["KN"]["without_overlap"]["mean"] == pytest.approx(np.mean([v[keep].mean() for v in kn]),
                                                                                 rel=1e-6)
    # terciles of the query tokens: the per-token damage of the budget arm's block (none - intact =
    # 0.01 t) by surprisal tercile, recomputed by brute force over the tokens
    ter = ex["terciles"]
    with np.load(syn.paths.baselines_npz) as z:
        s0 = z["surprisal"][0].astype(np.float64)
    finite = np.sort(s0[np.isfinite(s0)])
    e1, e2 = np.quantile(finite, [1 / 3, 2 / 3])
    assert ter["edges"]["surprisal"] == pytest.approx([e1, e2])
    damage = np.broadcast_to(np.arange(T_LEN) * 0.01, s0.shape)
    for k, (lo, hi) in enumerate(((-np.inf, e1), (e1, e2), (e2, np.inf))):
        sel = np.isfinite(s0) & (s0 >= lo) & (s0 < hi)
        assert ter["damage"][0]["surprisal"]["KN"][k] == pytest.approx(damage[sel].mean(), rel=1e-5)


# =========================================================================== what makes a run unusable
def write_world(root, cfg=None, truth=None, **kw) -> Synthetic:
    cfg = cfg or syn_cfg()
    return Synthetic(root, cfg, truth or planted_truth(), **kw).write()


def test_missing_evaluation_file_removes_the_arm(tmp_path):
    syn = write_world(tmp_path)
    syn.paths.eval_npz(1, "A3").unlink()
    res = collect.collect(syn.cfg, tmp_path)
    b = res["bundle"]
    assert "A3" not in b["arms"] and "A3" not in b["links"] and "A3" not in b["chain"]["cap"]
    assert b["design"]["planned"]["A3"] == [0, 1, 2]
    assert any("A3, Seed 1" in p and "nicht gelaufen" in p for p in res["problems"])
    assert res["tables"]["runs"]["A3"] == {**res["tables"]["runs"]["A3"], "usable": [0, 2], "complete": False}
    # the comparisons with the unusable run are left out, the others stay
    assert sorted(b["subspace"]["path"][0]) == ["0-2"] and sorted(b["subspace"]["block_vs_path"][0]) == [0, 2]


def test_stale_weights_make_the_run_unusable(tmp_path):
    syn = write_world(tmp_path)
    syn.paths.weights(0, "A4r2").write_bytes(b"retrained")
    res = collect.collect(syn.cfg, tmp_path)
    b = res["bundle"]
    assert "A4r2" not in b["arms"] and "A4r2" not in b["links"]
    assert any("A4r2, Seed 0" in p and "weights_sha256" in p for p in res["problems"])
    # the comparisons with seed 0 of rank 2 were computed from other weights than those on disk now
    assert sorted(b["subspace"]["path"][2]) == ["1-2"] and sorted(b["subspace"]["block_vs_path"][2]) == [1, 2]
    assert sorted(b["subspace"]["path"][4]) == ["0-1", "0-2", "1-2"]
    assert any("Vergleich F" in p and "A4r2/Seed 0" in p for p in res["problems"])


def test_every_f_record_is_in_the_table_with_its_use(tmp_path):
    # the records with the unusable run A4r2, seed 0 (path and path_full 0-1 and 0-2, block_vs_path 0)
    syn = write_world(tmp_path)
    syn.paths.weights(0, "A4r2").write_bytes(b"retrained")
    res = collect.collect(syn.cfg, tmp_path)
    tab, sub = res["tables"]["subspace"], res["bundle"]["subspace"]
    records = json.loads(syn.paths.compare_json.read_text())["f_comparisons"]
    # block and block_full: 3 pairs; neighbours: 10 draws per pair; path, path_full, block_vs_path: 5 ranks x 3
    assert len(tab) == len(records) == 3 + 3 + 3 * 10 + 3 * 5 * 3
    for rec, entry in zip(records, tab):
        assert {k: entry[k] for k in rec} == rec
        hit = ("A4r2", 0) in ((rec["arm_a"], rec["seed_a"]), (rec["arm_b"], rec["seed_b"]))
        assert (entry["used"], entry["reason"]) == ((False, "Lauf unbrauchbar") if hit else (True, None)), rec
    assert sum(not e["used"] for e in tab) == 5
    in_bundle = (len(sub["block"]) + len(sub["block_full"]) + sum(len(v) for v in sub["neighbors"].values())
                 + sum(len(v) for k in ("path", "path_full", "block_vs_path") for v in sub[k].values()))
    assert sum(e["used"] for e in tab) == in_bundle == len(records) - 5
    assert "Der Vergleich F mit A4r2/Seed 0 fehlt: der Lauf ist unbrauchbar (siehe oben)." in res["problems"]


def rewrite_compare(syn: Synthetic, change):
    """``change(records, sums, heads)`` on the records of the comparison JSON and the rows of its
    ``f_sums`` and ``f_sums_head``; both files are written again, the JSON recording the new NPZ.
    Returns what ``change`` returns."""
    cj = json.loads(syn.paths.compare_json.read_text())
    with np.load(syn.paths.compare_npz) as z:
        sums, heads = list(z["f_sums"]), list(z["f_sums_head"])
    out = change(cj["f_comparisons"], sums, heads)
    cj["compare_npz_sha256"] = syn.put(syn.paths.compare_npz, _np_bytes(f_sums=np.stack(sums),
                                                                         f_sums_head=np.stack(heads)))
    syn.put_json(syn.paths.compare_json, cj)
    return out


def test_f_records_that_cannot_be_used_are_marked(tmp_path):
    syn = write_world(tmp_path)

    def change(records, sums, heads):
        first = [i for i, r in enumerate(records) if r["kind"] == "block"][0]
        records.append(dict(records[first]))                     # the same comparison twice
        sums.append(sums[first])
        heads.append(heads[first])
        path = [i for i, r in enumerate(records) if r["kind"] == "path" and r["rank"] == 4][1]
        records[path]["arm_b"] = "A4r8"                           # the arm of another rank
        nb = [i for i, r in enumerate(records) if r["kind"] == "neighbors"][0]
        records[nb]["draw"] = None                                # a neighbour draw without its number
        bvp = [i for i, r in enumerate(records) if r["kind"] == "block_vs_path"][2]
        records[bvp]["seed_b"] = 0                                # two seeds in a comparison within one seed
        return {first: "kommt mehrfach vor", len(records) - 1: "kommt mehrfach vor",
                path: "Art, Rang oder Arme nicht die des Designs", nb: "Nachbarziehung ohne Nummer",
                bvp: "zwei Seeds in einem Vergleich innerhalb eines Seeds"}, records
    marked, records = rewrite_compare(syn, change)
    res = collect.collect(syn.cfg, tmp_path)
    tab, sub = res["tables"]["subspace"], res["bundle"]["subspace"]
    assert len(tab) == len(records)
    for i, entry in enumerate(tab):
        assert (entry["used"], entry["reason"]) == ((False, marked[i]) if i in marked else (True, None)), (i, entry)
    # the first block record is pair 0-1; the path record of rank 4 the second pair, 0-2 (stored the
    # other way round); the first neighbour record is the last draw of pair 0-1; block_vs_path of
    # rank 0, seed 2
    assert sorted(sub["block"]) == ["0-2", "1-2"] and sorted(sub["path"][4]) == ["0-1", "1-2"]
    assert len(sub["neighbors"]["0-1"]) == len(syn.truth["subspace"]["neighbors"]["0-1"]) - 1
    assert sorted(sub["block_vs_path"][0]) == [0, 1]
    first = min(i for i, m in marked.items() if m == "kommt mehrfach vor")
    assert (f"Vergleich F: (block, Rang None, 0-1, Ziehung None) kommt 2-mal vor (Nr. {first}, {len(records) - 1}); "
            "alle fehlen.") in res["problems"]
    assert sum(p.startswith("Vergleich F Nr. ") and p.endswith("; nicht verwendet.") for p in res["problems"]) == 3


def test_f_records_of_seeds_the_config_does_not_plan_are_named_as_such(tmp_path):
    # A4r2 planned for seeds 0 and 1; the files and F records of its seed 2 lie there all the same
    cfg = syn_cfg(arm_seeds={"A4r2": [0, 1]})
    syn = Synthetic(tmp_path, cfg, planted_truth()).write()
    res = collect.collect(cfg, tmp_path)
    b = res["bundle"]
    assert b["arms"]["A4r2"]["seeds"] == [0, 1]
    assert sorted(b["subspace"]["path"][2]) == ["0-1"] and sorted(b["subspace"]["path_full"][2]) == ["0-1"]
    assert sorted(b["subspace"]["block_vs_path"][2]) == [0, 1]
    assert ("Der Vergleich F enthält A4r2/Seed 2: die Konfiguration plant diesen Seed für den Arm nicht; diese "
            "Vergleiche fehlen.") in res["problems"]
    assert not any("aus anderen Dateien" in p or "unbrauchbar" in p for p in res["problems"])
    unused = [e for e in res["tables"]["subspace"] if not e["used"]]
    assert len(unused) == 5 and {e["reason"] for e in unused} == {"Seed für den Arm nicht geplant"}
    assert syn.paths.eval_npz(2, "A4r2").exists()


def test_f_records_without_recorded_inputs_are_not_used(tmp_path):
    # the comparison names no file it read for A3, seed 1
    syn = write_world(tmp_path)
    cj = json.loads(syn.paths.compare_json.read_text())
    cj["inputs"] = [item for item in cj["inputs"] if (item["arm"], item["seed"]) != ("A3", 1)]
    syn.put_json(syn.paths.compare_json, cj)
    res = collect.collect(syn.cfg, tmp_path)
    assert sorted(res["bundle"]["subspace"]["path"][0]) == ["0-2"]
    assert sorted(res["bundle"]["subspace"]["block_vs_path"][0]) == [0, 2]
    assert ("Der Vergleich F hält für A3/Seed 1 nicht fest, aus welchen Dateien er berechnet wurde (inputs); diese "
            "Vergleiche fehlen.") in res["problems"]


def test_the_training_gap_says_why_it_is_not_checked(tmp_path):
    # the run A2, seed 0 is unusable (no decomposition); its meta.json is there
    syn = write_world(tmp_path / "a")
    syn.paths.decompose_npz(0, "A2").unlink()
    res = collect.collect(syn.cfg, tmp_path / "a")
    assert "training_gap" not in res["bundle"]
    assert ("Lücke im Treue-Fehler der Trainings-Batches: der Lauf A2, Seed 0 ist unbrauchbar (siehe oben); nicht "
            "geprüft.") in res["problems"]
    assert not any("meta.json von" in p for p in res["problems"])
    # a meta.json without the number of steps
    syn = write_world(tmp_path / "b")
    record(syn, syn.paths.arm_meta(1, "A1"), steps=None)
    res = collect.collect(syn.cfg, tmp_path / "b")
    assert "training_gap" not in res["bundle"] and "A1" in res["bundle"]["arms"]
    assert ("Lücke im Treue-Fehler der Trainings-Batches: meta.json von A1, Seed 1 nennt keine Zahl der Schritte "
            "(steps = None); nicht geprüft.") in res["problems"]


def test_stale_decomposition_makes_the_budget_arm_unusable(tmp_path):
    syn = write_world(tmp_path)
    # a decomposition computed from another evaluation file
    dj = json.loads(syn.paths.decompose_json(2, "A2c5").read_text())
    dj["eval_npz_sha256"] = "0" * 64
    syn.put_json(syn.paths.decompose_json(2, "A2c5"), dj)
    res = collect.collect(syn.cfg, tmp_path)
    assert "A2c5" not in res["bundle"]["arms"] and "A2c5" not in res["bundle"]["blocks"]
    assert res["bundle"]["chain"]["data_ok"] is False
    assert any("eval_npz_sha256" in r for r in res["tables"]["data_check"]["reasons"])


def test_other_config_hash_fails_the_data_check(tmp_path):
    syn = write_world(tmp_path)
    meta = json.loads(syn.paths.arm_meta(2, "K1").read_text())
    meta["config_sha256"] = "1" * 64
    syn.put_json(syn.paths.arm_meta(2, "K1"), meta)
    res = collect.collect(syn.cfg, tmp_path)
    assert res["bundle"]["chain"]["data_ok"] is False
    assert "K1" in res["bundle"]["arms"]              # the run is read; the data check fails
    reasons = res["tables"]["data_check"]["reasons"]
    assert any("config_sha256" in r and "seed2/arms/K1/meta.json" in r for r in reasons)


@pytest.mark.parametrize("pool, reason", [
    ({"text_separation": None}, "text_separation"),
    ({"format_version": 1}, "POOL_FORMAT_VERSION"),
    ({"content_sha256": {"train": "x"}}, "anderen Token-Pool"),
    ({"fingerprint": "other"}, "Fingerabdruck"),
])
def test_pool_facts_fail_the_data_check(tmp_path, pool, reason):
    syn = write_world(tmp_path)
    syn.write_baselines(pool=pool)
    res = collect.collect(syn.cfg, tmp_path)
    assert res["bundle"]["chain"]["data_ok"] is False
    assert any(reason in r for r in res["tables"]["data_check"]["reasons"]), res["tables"]["data_check"]


def test_partial_overlap_is_not_a_data_failure(tmp_path):
    syn = write_world(tmp_path)
    syn.write_baselines(overlap_docs=(0, 1, 2, 3, 4, 5))
    res = collect.collect(syn.cfg, tmp_path)
    assert res["bundle"]["chain"]["data_ok"] is True
    assert res["tables"]["exploratory"]["overlap"]["n_kept"] == 6


def test_unrecorded_overlap_is_said(tmp_path):
    syn = write_world(tmp_path)
    syn.write_baselines(pool={"eval_train_overlap": None})
    res = collect.collect(syn.cfg, tmp_path)
    assert res["tables"]["exploratory"]["overlap"] == {"recorded": False}


def test_without_baselines_the_data_check_is_missing(tmp_path):
    syn = write_world(tmp_path)
    syn.paths.baselines_json.unlink()
    res = collect.collect(syn.cfg, tmp_path)
    ch = res["bundle"]["chain"]
    assert "data_ok" not in ch and "identity_kl" not in ch and "scale" not in ch
    assert any("baselines.json fehlt" in p for p in res["problems"])


def test_one_seed_arm_and_unplanned_seeds(tmp_path):
    # A1c5 and A2c5 are planned for seed 0 only; files of seeds 1 and 2 lie there and are ignored
    cfg = syn_cfg(arm_seeds={"A1c5": [0], "A2c5": [0]})
    truth = planted_truth()
    syn = Synthetic(tmp_path, cfg, truth).write()
    assert syn.paths.eval_npz(2, "A2c5").exists()
    res = collect.collect(cfg, tmp_path)
    b = res["bundle"]
    for a in ("A1c5", "A2c5"):
        assert b["arms"][a]["seeds"] == [0]
        assert_same(b["arms"][a]["kl"]["primary"], {m: v[:1] for m, v in truth["arms"][a]["kl"]["primary"].items()},
                    f"arms[{a}]")
    assert b["blocks"]["A2c5"]["primary"]["n_dense"].shape == (1, 2)
    assert b["chain"]["budget"]["A2c5"]["head_ratio_max"].shape == (1, 2)
    assert b["design"]["planned"]["A2c5"] == [0]
    assert not any("seed1" in rel and "A2c5" in rel for rel in res["inputs"])


def test_planned_arms_follow_the_config(tmp_path):
    # section 12: the cut of ranks 2 and 4 stands in the config; a planned arm with a missing seed
    # did not run (absent from arms, present in the plan)
    cut = ("A4r2", "A4r4", "K2", "K4")
    cfg = syn_cfg(drop=cut)
    truth = planted_truth(drop_ranks=(2, 4))
    syn = Synthetic(tmp_path, cfg, truth).write()
    syn.paths.eval_json(1, "K8").unlink()
    res = collect.collect(cfg, tmp_path)
    b = res["bundle"]
    assert not set(cut) & set(b["design"]["planned"])
    assert b["design"]["path"] == {0: "A3", 1: "A4r1", 8: "A4r8"}
    assert "K8" not in b["arms"] and b["design"]["planned"]["K8"] == [0, 1, 2]
    res_rule = endpoints.analyse(b, reps=200, reps_median=50)
    assert endpoints.CUTS_INFERRED not in res_rule["notes"]


def rewrite_npz(syn: Synthetic, path: Path, change) -> str:
    with np.load(path) as z:
        arrays = {k: z[k] for k in z.files}
    change(arrays)
    return syn.put(path, _np_bytes(**arrays))


def record(syn: Synthetic, path: Path, **values) -> None:
    """Set ``values`` (recorded hashes) in the JSON result file ``path``."""
    obj = json.loads(path.read_text())
    obj.update(values)
    syn.put_json(path, obj)


def test_link_identity_mismatch_removes_links(tmp_path):
    syn = write_world(tmp_path)
    with np.load(syn.paths.eval_npz(1, "A4r8")) as z:
        arrays = {k: z[k] for k in z.files}
    arrays["link_t"] = arrays["link_t"][::-1].copy()
    npz = _np_bytes(**arrays)
    record(syn, syn.paths.eval_json(1, "A4r8"), npz_sha256=syn.put(syn.paths.eval_npz(1, "A4r8"), npz))
    res = collect.collect(syn.cfg, tmp_path)
    assert res["bundle"]["links"] == {}
    assert any("Links der Arme stimmen" in p for p in res["problems"])


def test_evaluation_npz_must_match_its_json(tmp_path):
    # the JSON records the changed NPZ: only the KL means it reports can tell
    syn = write_world(tmp_path)
    with np.load(syn.paths.eval_npz(0, "LIN")) as z:
        arrays = {k: z[k] for k in z.files}
    arrays["kl_attn_tok"] = arrays["kl_attn_tok"] * 1.01
    record(syn, syn.paths.eval_json(0, "LIN"), npz_sha256=syn.put(syn.paths.eval_npz(0, "LIN"), _np_bytes(**arrays)))
    res = collect.collect(syn.cfg, tmp_path)
    assert "LIN" not in res["bundle"]["arms"]
    assert any("LIN, Seed 0" in p and "passt nicht zu ihrem JSON" in p for p in res["problems"])


def test_an_evaluation_npz_its_json_does_not_record_removes_the_run(tmp_path):
    """Another NPZ under the evaluation's name, with other credit and per-link values but the same
    KL arrays (so the KL means the JSON reports still agree): not the file the JSON was written
    with (npz_sha256), the run did not run."""
    syn = write_world(tmp_path)

    def other_credit(arrays):
        arrays["credit_q_doc"] = arrays["credit_q_doc"] * 0.01
        arrays["link_abs"] = arrays["link_abs"] * 3
    rewrite_npz(syn, syn.paths.eval_npz(0, "A1"), other_credit)
    res = collect.collect(syn.cfg, tmp_path)
    b = res["bundle"]
    assert "A1" not in b["arms"] and "A1" not in b["links"] and "A1" not in b["chain"]["cap"]
    assert ("A1, Seed 0: runs/syn/seed0/eval/A1.npz ist nicht die Datei, mit der runs/syn/seed0/eval/A1.json "
            "geschrieben wurde (npz_sha256); der Lauf gilt als nicht gelaufen.") in res["problems"]
    assert not any("passt nicht zu ihrem JSON" in p for p in res["problems"])      # the KL means agree
    assert res["tables"]["runs"]["A1"]["usable"] == [1, 2]


def test_a_baselines_npz_its_json_does_not_record_is_not_used(tmp_path):
    # other surprisal values (other terciles), the same strong links: only the hash can tell
    syn = write_world(tmp_path)

    def other_surprisal(arrays):
        arrays["surprisal"] = arrays["surprisal"][:, :, ::-1].copy()
    rewrite_npz(syn, syn.paths.baselines_npz, other_surprisal)
    res = collect.collect(syn.cfg, tmp_path)
    assert ("runs/syn/baselines.npz ist nicht die Datei, mit der runs/syn/baselines.json geschrieben wurde "
            "(npz_sha256): Linkzahlen und Terzile fehlen.") in res["problems"]
    assert res["tables"]["exploratory"]["terciles"] is None
    # baselines.json carries its own stamp and stays: the chain has its numbers, the data check passes
    ch = res["bundle"]["chain"]
    assert ch["data_ok"] is True and ch["scale"] == syn.truth["chain"]["scale"]
    assert len(res["problems"]) == 1


def test_a_damaged_npz_member_makes_the_run_unusable(tmp_path):
    """A compressed NPZ (as the evaluation writes it) whose zip directory is intact but whose
    member data is damaged: decompressing fails in zlib.  The JSON records the damaged file, so
    only the reading can tell; the run is unusable and named, collect goes on."""
    syn = write_world(tmp_path)
    path = syn.paths.eval_npz(0, "A2")
    with np.load(path) as z:
        arrays = {k: z[k] for k in z.files}
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    raw = bytearray(buf.getvalue())
    with zipfile.ZipFile(io.BytesIO(bytes(raw))) as zf:
        off = zf.getinfo("kl_next_tok.npy").header_offset
    n_name, n_extra = struct.unpack("<HH", raw[off + 26:off + 30])      # local file header
    start = off + 30 + n_name + n_extra                                   # the member's compressed bytes
    raw[start + 8:start + 72] = bytes(b ^ 0xFF for b in raw[start + 8:start + 72])
    damaged = bytes(raw)
    with pytest.raises(zlib.error), np.load(io.BytesIO(damaged)) as z:
        z["kl_next_tok"]
    record(syn, syn.paths.eval_json(0, "A2"), npz_sha256=syn.put(path, damaged))
    res = collect.collect(syn.cfg, tmp_path)
    assert "A2" not in res["bundle"]["arms"] and "A2" not in res["bundle"]["blocks"]
    assert any(p.startswith("runs/syn/seed0/eval/A2.npz ist keine lesbare NPZ-Datei (Error -3 while decompressing")
               for p in res["problems"]), res["problems"]
    assert "A2, Seed 0: die NPZ-Datei der Auswertung ist unbrauchbar; der Lauf gilt als nicht gelaufen." in res["problems"]


def test_dense_credit_and_parity_by_hand(tmp_path):
    """Numbers set by hand in the files (not through the writer's inversion of the formulas):
    the dense credit of A1 is the credit on neurons with offset-0 rate >= 0.2 over the strong
    links with positive mass on the side (section 3, "Credit": the credit of a link sums to 1 over
    the neurons; "Ein Link ohne positive Masse auf einer Seite zählt für deren Mittel nicht"), so
    over the sum of the credit over all neurons, 8 here; the links without positive mass are the
    rest of the strong links.  The parity of A2 against A1 (section 6, "Budget-Parität") is the
    ratio of active neurons per token on the held-out stream (rate_mean * n_neurons), the largest
    ratio of a head's rate to its budget, and the ratio of the summed offset-0 rates on the
    evaluation documents."""
    syn = write_world(tmp_path)
    Hq = syn.Hq
    rate = np.full((Hq, M_NEURONS), 0.015625, dtype=np.float32)          # 1/64, not dense
    rate[0, 0], rate[1, 5], rate[0, 1] = 0.25, 0.5, 0.1875                 # dense, dense, below 0.2
    credit = np.zeros((syn.D, Hq, M_NEURONS), dtype=np.float32)
    credit[0, 0, 0], credit[1, 1, 5], credit[2, 0, 1] = 2.0, 1.0, 5.0     # the 5.0 is on a neuron that is not dense

    def change(arrays):
        arrays["rate_q"] = arrays["rate_q"].copy()
        arrays["rate_q"][0] = rate
        arrays["credit_q_doc"] = credit
    record(syn, syn.paths.eval_json(0, "A1"), npz_sha256=rewrite_npz(syn, syn.paths.eval_npz(0, "A1"), change))
    with np.load(syn.paths.eval_npz(0, "A1")) as z:
        n_links = int(z["n_links_doc_head"].astype(np.int64).sum())
    with np.load(syn.paths.eval_npz(0, "A2")) as z:
        a2_rate_sum = float(z["rate_q"][0].astype(np.float64).sum())
    for arm, rate_mean, heads, target in (("A1", 0.0625, None, None),
                                          ("A2", 0.06640625, [0.140625, 0.0625], [0.125, 0.0625])):
        meta = json.loads(syn.paths.arm_meta(0, arm).read_text())
        meta["heldout_rates"]["q"]["rate_mean"] = rate_mean
        if heads is not None:
            meta["heldout_rates"]["q"]["rate_head"] = heads
            meta["budget"]["q"]["target"] = target
        syn.put_json(syn.paths.arm_meta(0, arm), meta)
    res = collect.collect(syn.cfg, tmp_path)
    # the pair check names the evaluation it was computed from; nothing else changes
    assert res["problems"] == ["A1, Seed 0: runs/syn/seed0/paircheck/A1.json passt nicht (andere Auswertung); nicht "
                               "gezeigt."]
    chain = res["bundle"]["chain"]
    assert chain["cap"]["A1"]["dense_credit"][0, 0] == pytest.approx(3.0 / 8.0, rel=1e-12)
    assert n_links > 8                       # the credit of the 8.0 does not fill the links: some carry none
    parity = chain["budget"]["A2"]
    assert parity["active_ratio_stream"][0, 0] == pytest.approx(1.0625, rel=1e-12)       # 0.06640625 / 0.0625
    assert parity["head_ratio_max"][0, 0] == pytest.approx(1.125, rel=1e-12)             # 0.140625 / 0.125
    # 21 neurons at 1/64, 0.1875, 0.25 and 0.5
    assert parity["active_ratio_eval"][0, 0] == pytest.approx(a2_rate_sum / 1.265625, rel=1e-12)
    side = res["tables"]["arms"]["A1"]["per_seed"][0]["credit_side"]["q"]
    assert side["dense_credit_positive_mass"] == pytest.approx(3.0 / 8.0, rel=1e-12)
    assert side["n_links_no_mass"] == n_links - 8
    assert res["tables"]["parity"]["A2"][0]["q"]["head_ratio_max"] == pytest.approx(1.125, rel=1e-12)


def test_dense_mask_must_follow_the_rates(tmp_path):
    syn = write_world(tmp_path)
    with np.load(syn.paths.decompose_npz(1, "A2")) as z:
        arrays = {k: z[k] for k in z.files}
    arrays["dense_mask_k"][2] = ~arrays["dense_mask_k"][2]          # definition thr50
    npz = _np_bytes(**arrays)
    zsha = syn.put(syn.paths.decompose_npz(1, "A2"), npz)
    dj = json.loads(syn.paths.decompose_json(1, "A2").read_text())
    dj["npz_sha256"] = zsha
    syn.put_json(syn.paths.decompose_json(1, "A2"), dj)
    res = collect.collect(syn.cfg, tmp_path)
    blocks = res["bundle"]["blocks"]["A2"]
    assert "thr50" not in blocks and "primary" in blocks
    assert any("Definition thr50" in p for p in res["problems"])


def test_missing_log_leaves_the_gap_out(tmp_path):
    syn = write_world(tmp_path)
    syn.paths.train_log(2, 2).unlink()
    res = collect.collect(syn.cfg, tmp_path)
    assert "training_gap" not in res["bundle"]
    assert any("Trainingsprotokoll von Seed 2, Phase 2" in p for p in res["problems"])


def test_missing_calibration_file_is_a_problem(tmp_path):
    syn = write_world(tmp_path)
    (RunPaths.make(tmp_path, "calib").report_dir / "calibration.json").unlink()
    res = collect.collect(syn.cfg, tmp_path)
    assert "calibration" not in res["bundle"]["chain"]
    assert any("calibration.json fehlt" in p for p in res["problems"])


def test_seeds_without_a_block_keep_their_nan_stages(tmp_path):
    # addendum 3: under threshold 0.5 seed 1 of A2 has no dense neuron, and its stages are NaN
    # (nothing was removed); that is legitimate.  The same NaN with a block is a problem.
    syn = write_world(tmp_path)

    def lower(arrays):
        for s in collect.SIDES:
            arrays[f"rate_{s}"][0][arrays[f"rate_{s}"][0] > 0.5] = 0.45
    esha = rewrite_npz(syn, syn.paths.eval_npz(1, "A2"), lower)
    record(syn, syn.paths.eval_json(1, "A2"), npz_sha256=esha)

    def no_block(arrays):
        names = [str(x) for x in arrays["def_names"]]
        i = names.index("thr50")
        arrays["dense_mask_q"][i] = arrays["dense_mask_k"][i] = False
        arrays["kl_next_doc"][i] = np.nan
        arrays["kl_attn_doc_head"][i] = np.nan
    zsha = rewrite_npz(syn, syn.paths.decompose_npz(1, "A2"), no_block)
    dj = json.loads(syn.paths.decompose_json(1, "A2").read_text())
    dj.update(eval_npz_sha256=esha, npz_sha256=zsha)
    syn.put_json(syn.paths.decompose_json(1, "A2"), dj)
    pj = json.loads(syn.paths.paircheck_json(1, "A2").read_text())
    pj["eval_npz_sha256"] = esha
    syn.put_json(syn.paths.paircheck_json(1, "A2"), pj)
    cj = json.loads(syn.paths.compare_json.read_text())
    for item in cj["inputs"]:
        if (item["arm"], item["seed"], item["file"]) == ("A2", 1, "decompose_npz"):
            item["sha256"] = zsha
    syn.put_json(syn.paths.compare_json, cj)
    res = collect.collect(syn.cfg, tmp_path)
    assert res["problems"] == []
    blk = res["bundle"]["blocks"]["A2"]["thr50"]
    assert blk["n_dense"][1].tolist() == [0, 0] and np.isnan(blk["kl_stage"]["KA"][1]).all()
    assert np.all(blk["dc_num"][1] == 0)

    def nan_with_block(arrays):
        arrays["kl_next_doc"][0, 0, 3, 4] = np.nan
    zsha = rewrite_npz(syn, syn.paths.decompose_npz(2, "A2"), nan_with_block)
    dj = json.loads(syn.paths.decompose_json(2, "A2").read_text())
    dj["npz_sha256"] = zsha
    syn.put_json(syn.paths.decompose_json(2, "A2"), dj)
    res = collect.collect(syn.cfg, tmp_path)
    assert any("A2, Seed 2: nicht endliche KL in den Stufen der Definition primary" in p for p in res["problems"])


# =========================================================================== verdict through the files
@pytest.fixture(scope="module")
def _blas():
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:                    # pragma: no cover - optional
        yield
        return
    with threadpool_limits(limits=1, user_api="blas"):
        yield


@pytest.mark.parametrize("world, verdict", [("ja", T.JA), ("nein", T.NEIN)])
def test_planted_worlds_give_their_verdict_through_the_files(tmp_path, _blas, world, verdict):
    truth = T.make_bundle() if world == "ja" else T.make_nein()
    cfg = syn_cfg(n_docs=200)
    Synthetic(tmp_path, cfg, truth).write()
    res = collect.collect(cfg, tmp_path)
    assert res["problems"] == []
    b = res["bundle"]
    for a, want in truth["arms"].items():
        assert_same(b["arms"][a]["kl"], want["kl"], f"arms[{a}].kl")
    # the factory's dc_den [D] (every link has positive mass) is collect's [S, 2, D] for every seed and side
    blocks = {a: {name: {**blk, "dc_den": np.broadcast_to(blk["dc_den"], (len(truth["arms"][a]["seeds"]), 2,
                                                                         len(blk["dc_den"])))}
                  for name, blk in defs.items()} for a, defs in truth["blocks"].items()}
    assert_same(b["blocks"], blocks, "blocks", rtol=1e-5)
    assert_same(b["subspace"], truth["subspace"], "subspace", rtol=1e-12)
    out = endpoints.analyse(b, reps=4000, reps_median=500)
    assert out["verdict"] == verdict, T.brief(out)
    assert out["notes"] == []
    assert out["input_problems"] == []


# =========================================================================== wave 2b: stamps, links, code, plan
def test_a_diverged_run_did_not_run(tmp_path):
    """The training records a diverged arm in its meta.json (``diverged``: step and error) and
    keeps no weights of it, so there is no evaluation either: the run is named as diverged and
    counts as not run; its missing files are not named besides."""
    syn = write_world(tmp_path)
    record(syn, syn.paths.arm_meta(1, "A3"), diverged={"step": 37, "error": "loss is NaN"})
    for path in (syn.paths.weights(1, "A3"), syn.paths.eval_json(1, "A3"), syn.paths.eval_npz(1, "A3")):
        path.unlink()
    res = collect.collect(syn.cfg, tmp_path)
    b = res["bundle"]
    assert "A3" not in b["arms"] and b["design"]["planned"]["A3"] == [0, 1, 2]
    assert [p for p in res["problems"] if "A3, Seed 1" in p] == [
        "A3, Seed 1: Lauf divergiert bei Schritt 37: loss is NaN; der Lauf gilt als nicht gelaufen."]
    assert not any("fehlt" in p and "seed1" in p and "A3" in p for p in res["problems"]), res["problems"]
    assert res["tables"]["runs"]["A3"]["usable"] == [0, 2]


@pytest.mark.parametrize("change, reason", [
    (lambda sc: {k: v for k, v in sc.items() if k not in ("experiment", "config_sha256", "pool_sha256",
                                                            "pool_fingerprint")},
     "runs/syn/selfcheck.json trägt den Stempel der Sitzung nicht (es fehlen experiment, config_sha256, "
     "pool_sha256); die Prüfung des Adapters ist keiner Sitzung dieser Konfiguration zuzuordnen."),
    (lambda sc: {**sc, "config_sha256": "1" * 64},
     "runs/syn/selfcheck.json trägt den Stempel einer anderen Sitzung (config_sha256 anders); die Prüfung des "
     "Adapters gehört nicht zu dieser Konfiguration."),
    (lambda sc: {**sc, "experiment": "calib"},
     "runs/syn/selfcheck.json trägt den Stempel einer anderen Sitzung (experiment anders); die Prüfung des "
     "Adapters gehört nicht zu dieser Konfiguration."),
    (lambda sc: {**sc, "pool_sha256": {**POOL_SHA, "eval": "9" * 64}},
     "die Ergebnisdateien stammen aus verschiedenen Token-Pools (pool_sha256)."),
], ids=["without_stamp", "other_config", "other_experiment", "other_pool"])
def test_the_self_check_carries_the_stamp_of_the_session(tmp_path, change, reason):
    """selfcheck.json is a stamped file of the data check (session.run_self_check writes the
    session's stamp into it): without the stamp, or with another session's, the check "Daten"
    fails; its numbers are still read."""
    syn = write_world(tmp_path)
    syn.put_json(syn.paths.selfcheck_json, change(json.loads(syn.paths.selfcheck_json.read_text())))
    res = collect.collect(syn.cfg, tmp_path)
    ch = res["bundle"]["chain"]
    assert ch["data_ok"] is False and reason in res["tables"]["data_check"]["reasons"], res["tables"]["data_check"]
    assert f"Datenprüfung: {reason}" in res["problems"]
    assert ch["adapter_kl"] == syn.truth["chain"]["adapter_kl"]


def test_strong_links_of_another_evaluation_are_not_used(tmp_path):
    """The strong links of every ReLU evaluation must be those of baselines.json
    (``links_sha256``): otherwise the run's dense credit, its denominator of DC and its link
    records are not used (NaN, absent), for a run of the budget arm also its neighbour control
    (wave 2c); its other numbers are."""
    syn = write_world(tmp_path)
    record(syn, syn.paths.eval_json(1, "A3"), links_sha256="d" * 64)
    record(syn, syn.paths.eval_json(2, "A2"), links_sha256=None)
    res = collect.collect(syn.cfg, tmp_path)
    b = res["bundle"]
    assert b["arms"]["A3"]["seeds"] == b["arms"]["A2"]["seeds"] == [0, 1, 2]
    cap = b["chain"]["cap"]["A3"]["dense_credit"]
    assert np.isnan(cap[1]).all() and np.isfinite(cap[[0, 2]]).all()
    assert sorted(b["links"]["A3"]) == [0, 2] and sorted(b["links"]["A1"]) == [0, 1, 2]
    for blk in b["blocks"]["A2"].values():
        assert np.isnan(blk["dc_den"][2]).all() and np.isfinite(blk["dc_den"][:2]).all()
    side = res["tables"]["arms"]["A3"]["per_seed"][1]["credit_side"]["q"]
    assert math.isnan(side["dense_credit_positive_mass"])
    assert b["neighbors"]["links_differ"].tolist() == [False, False, True]
    assert np.isnan(b["neighbors"]["ka_damage"][2]).all() and np.isfinite(b["neighbors"]["ka_damage"][:2]).all()
    tail = "; dichter Kredit, Nenner von DC und Link-Datensätze dieses Laufs werden nicht verwendet."
    assert ("A3, Seed 1: die Auswertung wurde auf anderen starken Links gerechnet als baselines.json (links_sha256)"
            + tail) in res["problems"]
    assert ("A2, Seed 2: die Auswertung hält ihre starken Links nicht fest (links_sha256)" + NB_LINKS_TAIL
            in res["problems"])


# the problem of a run of the budget arm whose strong links are not those of baselines.json (wave 2c)
NB_LINKS_TAIL = ("; dichter Kredit, Nenner von DC, Link-Datensätze und Nachbarkontrolle (Nachbarziehungen, Anteile "
                 "ohne Vergleichsmenge, Nachbarwerte von F) dieses Laufs werden nicht verwendet.")


def assert_bitwise(got, want, where: str = "bundle") -> None:
    """``got`` is ``want`` exactly: the same keys in the same order, the same lengths, arrays of the
    same dtype and shape with the same values (NaN where ``want`` has NaN), the same scalars."""
    if isinstance(want, dict):
        assert isinstance(got, dict) and list(got) == list(want), f"{where}: keys {list(got)} != {list(want)}"
        for k in want:
            assert_bitwise(got[k], want[k], f"{where}[{k!r}]")
    elif isinstance(want, (list, tuple)):
        assert type(got) is type(want) and len(got) == len(want), f"{where}: {got!r} != {want!r}"
        for i, (g, w) in enumerate(zip(got, want)):
            assert_bitwise(g, w, f"{where}[{i}]")
    elif isinstance(want, np.ndarray):
        assert isinstance(got, np.ndarray) and (got.dtype, got.shape) == (want.dtype, want.shape), where
        assert np.array_equal(got, want, equal_nan=want.dtype.kind == "f"), where
    elif isinstance(want, float) and math.isnan(want):
        assert isinstance(got, float) and math.isnan(got), f"{where}: {got!r} != nan"
    else:
        assert type(got) is type(want) and got == want, f"{where}: {got!r} != {want!r}"


def test_a_budget_run_with_other_strong_links_loses_its_neighbour_control(tmp_path, _blas):
    """Wave 2c: the neighbour sets of a run of the budget arm were drawn to match the credit of its
    strong links, so with links that are not those of baselines.json its neighbour control is not
    used either.  Planted: the clear "Ja" world, A2 seed 1 evaluated on other strong links.  Every
    neighbour quantity of seed 1 enters the bundle as unknown (NaN; ``links_differ`` marks it), every
    neighbour value of F with seed 1 has no value (None), its records of F are named as not used;
    the dense blocks' own quantities stay; everything else is the bundle without the difference,
    bitwise (the denominator of DC of seed 1 was dropped before wave 2c already).  Through the rule:
    E4 is not testable for that reason, the neighbour values of F of the pairs 0-1 and 1-2 have no
    value, those of 0-2 and the draws of seeds 0 and 2 are those without the difference.  Without
    the difference the analysis is that of the bundle without ``links_differ`` (the form before
    wave 2c), bitwise."""
    cfg = syn_cfg(n_docs=200)
    syn = Synthetic(tmp_path, cfg, T.make_bundle()).write()
    base = collect.collect(cfg, tmp_path)
    record(syn, syn.paths.eval_json(1, "A2"), links_sha256="d" * 64)
    res = collect.collect(cfg, tmp_path)
    assert base["problems"] == []
    assert res["problems"] == ["A2, Seed 1: die Auswertung wurde auf anderen starken Links gerechnet als baselines.json "
                               "(links_sha256)" + NB_LINKS_TAIL]
    b, b0 = res["bundle"], base["bundle"]
    assert b0["neighbors"]["links_differ"].dtype == np.bool_ and b0["neighbors"]["links_differ"].tolist() == [False] * 3
    assert b["neighbors"]["links_differ"].tolist() == [False, True, False]
    for key in ("ka_damage", "ka_damage_head", "uncovered_share", "uncovered_damage_share"):
        assert np.isnan(b["neighbors"][key][1]).all() and np.isfinite(b0["neighbors"][key][1]).all(), key
    want = {**b0, "blocks": {a: {name: dict(blk) for name, blk in defs.items()} for a, defs in b0["blocks"].items()},
            "neighbors": dict(b0["neighbors"]), "subspace": {**b0["subspace"], "neighbors": dict(b0["subspace"]["neighbors"])}}
    for blk in want["blocks"]["A2"].values():
        blk["dc_den"] = blk["dc_den"].copy()
        blk["dc_den"][1] = np.nan
    for key in ("ka_damage", "ka_damage_head", "uncovered_share", "uncovered_damage_share"):
        want["neighbors"][key] = want["neighbors"][key].copy()
        want["neighbors"][key][1] = np.nan
    want["neighbors"]["links_differ"] = np.array([False, True, False])
    for pair in ("0-1", "1-2"):
        want["subspace"]["neighbors"][pair] = [None] * 10
    assert_bitwise(b, want)
    for e, e0 in zip(res["tables"]["subspace"], base["tables"]["subspace"]):
        hit = e["kind"] == "neighbors" and 1 in (e["seed_a"], e["seed_b"])
        assert (e["used"], e["reason"]) == ((False, collect.NB_LINKS_REASON) if hit else (e0["used"], e0["reason"]))
    assert sum(e["kind"] == "neighbors" and not e["used"] for e in res["tables"]["subspace"]) == 20
    # through the rule
    out, out0 = (endpoints.analyse(x, reps=4000, reps_median=500) for x in (b, b0))
    assert out0["verdict"] == T.JA and out0["input_problems"] == []
    nb, nb0 = out["main"]["few_components"]["neighbors"], out0["main"]["few_components"]["neighbors"]
    assert nb["testable"] is False and nb["specific"] is None and nb0["specific"] is True
    assert nb["reason"] == ("the neighbour control of a seed with a dense block is not used: the strong links of its "
                            "evaluation are not those of baselines.json")
    assert nb["links_differ"] == [False, True, False] and nb0["links_differ"] == [False] * 3
    assert [p["counting"] for p in nb["per_seed"]] == [nb0["per_seed"][0]["counting"], 0, nb0["per_seed"][2]["counting"]]
    assert nb["per_seed"][0] == nb0["per_seed"][0] and nb["per_seed"][2] == nb0["per_seed"][2]
    sub, sub0 = out["subspace"]["neighbors"], out0["subspace"]["neighbors"]
    assert sub["0-1"] == sub["1-2"] == {"draws": [None] * 10, "size_ratio": {"xx": None, "yy": None}}
    assert sub["0-2"] == sub0["0-2"]
    assert all(v is not None for p in ("0-1", "1-2") for v in sub0[p]["draws"])
    assert out["subspace"]["block_above_neighbors"] is False and out0["subspace"]["block_above_neighbors"] is True
    assert out["conditions"]["few_components"] in (T.UNCLEAR, T.NA) and out["verdict"] == T.UNDECIDED
    legacy = {**b0, "neighbors": {k: v for k, v in b0["neighbors"].items() if k != "links_differ"}}
    assert_bitwise(endpoints.analyse(legacy, reps=4000, reps_median=500), out0, "analysis")
    # the descriptive tables: the per-head credit of seed 1 (computed on its own strong links) is set
    # aside like its DC; "Block und Nachbarn" shows seed 1 as unknown with the reason, never a number,
    # and seeds 0 and 2 as without the difference
    for name, rows in res["tables"]["blocks"]["A2"].items():
        rows0 = base["tables"]["blocks"]["A2"][name]
        for side in collect.SIDES:
            assert math.isnan(rows[1]["per_head"][side]["credit_head"]), (name, side)
            assert rows0[1]["per_head"][side]["credit_head"] == [0.1] * syn.n_heads(side)
            assert rows[0]["per_head"][side] == rows0[0]["per_head"][side]
            assert rows[1]["per_head"][side]["n_dense_head"] == rows0[1]["per_head"][side]["n_dense_head"]
    bn, bn0 = res["tables"]["block_neighbors"], base["tables"]["block_neighbors"]
    assert bn["seeds"][1] == {"status": "unknown", "reason": collect.NB_LINKS_REASON}
    assert bn0["seeds"][1]["status"] == "known" and bn0["seeds"][1]["KA"] is not None
    assert bn["seeds"][0] == bn0["seeds"][0] and bn["seeds"][2] == bn0["seeds"][2]
    assert bn["reference"] == bn0["reference"]


@pytest.mark.parametrize("arm", ["A2dense", "A2c5", "A1"])
def test_other_strong_links_of_a_run_of_another_role_leave_the_neighbour_control(tmp_path, arm):
    """Only the run of the budget arm has the neighbour control the rule reads: a run of another
    role (also A2dense and A2c5, whose decompositions draw neighbour sets too) evaluated on other
    strong links loses its dense credit, denominator of DC and link records as before, and the
    neighbour control and the neighbour values of F stay those without the difference, bitwise."""
    syn = write_world(tmp_path)
    base = collect.collect(syn.cfg, tmp_path)
    record(syn, syn.paths.eval_json(1, arm), links_sha256="d" * 64)
    res = collect.collect(syn.cfg, tmp_path)
    assert res["problems"] == [f"{arm}, Seed 1: die Auswertung wurde auf anderen starken Links gerechnet als "
                               "baselines.json (links_sha256); dichter Kredit, Nenner von DC und Link-Datensätze dieses "
                               "Laufs werden nicht verwendet."]
    assert_bitwise(res["bundle"]["neighbors"], base["bundle"]["neighbors"], "neighbors")
    assert_bitwise(res["bundle"]["subspace"], base["bundle"]["subspace"], "subspace")
    assert_bitwise(res["tables"]["subspace"], base["tables"]["subspace"], "tables.subspace")
    assert res["bundle"]["neighbors"]["links_differ"].tolist() == [False] * 3
    assert_bitwise(res["tables"]["neighbors"], base["tables"]["neighbors"], "tables.neighbors")


def test_the_neighbour_summary_of_each_budget_seed_says_whether_the_rule_uses_it(tmp_path):
    """Review of wave 2c (RA-R2): the table of the decomposition's neighbour summary shows, per seed
    of the budget arm, the numbers as read and whether that seed's neighbour control enters the
    bundle with its values (``used``) and why not (``reason``).  Planted: the clear "Ja" world (every
    seed used); A2 seed 1 evaluated on other strong links (seed 1 not used, ``NB_LINKS_REASON``, its
    summary still the decomposition's: 0.01 of the dense credit and 0.03 of the damage without
    comparison set); in addition the decomposition of A2 seed 2 without its neighbour draws, so that
    the bundle holds no neighbour control (seeds 0 and 2 not used, ``NB_ABSENT_REASON``; seed 1
    keeps its own reason)."""
    def summary(tab):
        return {s: {k: v for k, v in row.items() if k not in ("used", "reason")} for s, row in tab.items()}

    syn = write_world(tmp_path)
    tab0 = collect.collect(syn.cfg, tmp_path)["tables"]["neighbors"]
    assert {s: (row["used"], row["reason"]) for s, row in tab0.items()} == {s: (True, None) for s in (0, 1, 2)}
    record(syn, syn.paths.eval_json(1, "A2"), links_sha256="d" * 64)
    tab = collect.collect(syn.cfg, tmp_path)["tables"]["neighbors"]
    assert {s: (row["used"], row["reason"]) for s, row in tab.items()} == {
        0: (True, None), 1: (False, collect.NB_LINKS_REASON), 2: (True, None)}
    assert summary(tab) == summary(tab0)
    assert (tab[1]["uncovered_share"], tab[1]["uncovered_damage_share"]) == (0.01, 0.03)

    def no_draws(arrays):
        del arrays["nb_kl_attn_doc_head"]
    record(syn, syn.paths.decompose_json(2, "A2"),
           npz_sha256=rewrite_npz(syn, syn.paths.decompose_npz(2, "A2"), no_draws))
    res = collect.collect(syn.cfg, tmp_path)
    assert res["bundle"]["neighbors"] is None
    assert "A2: die Nachbarkontrolle fehlt in mindestens einem Seed; sie fehlt im Bündel." in res["problems"]
    assert {s: (row["used"], row["reason"]) for s, row in res["tables"]["neighbors"].items()} == {
        0: (False, collect.NB_ABSENT_REASON), 1: (False, collect.NB_LINKS_REASON), 2: (False, collect.NB_ABSENT_REASON)}
    assert summary(res["tables"]["neighbors"]) == summary(tab0)


def test_results_computed_with_other_code_are_named_not_excluded(tmp_path):
    """Every result JSON that records the SHA-256 of a module (``code_sha256``) must record the
    same one: a disagreement is named with the modules and files, and nothing is excluded."""
    syn = write_world(tmp_path)
    record(syn, syn.paths.eval_json(2, "K1"), code_sha256={**CODE, "dauerfeuer.evaluate": "3" * 64})
    res = collect.collect(syn.cfg, tmp_path)
    b = res["bundle"]
    assert b["arms"]["K1"]["seeds"] == [0, 1, 2] and b["chain"]["data_ok"] is True
    named = [p for p in res["problems"] if "code_sha256" in p]
    assert len(named) == 1 and "dauerfeuer.credit" not in named[0]
    assert named[0].startswith("Die Ergebnisdateien wurden mit verschiedenem Code berechnet (code_sha256): "
                               "dauerfeuer.evaluate: 111111111111 in runs/syn/compare/")
    assert named[0].endswith("; 333333333333 in runs/syn/seed2/eval/K1.json. Die Werte werden trotzdem verwendet.")


@pytest.mark.parametrize("rate_head, target, want, named", [
    ([0.0, 0.05], [0.0, 0.0625], 0.8, False),            # budget 0, rate 0: 0 / 0 = 0, the head is at parity
    ([0.01, 0.05], [0.0, 0.0625], math.inf, True),       # a head fires over a budget of 0: the parity breaks
    ([0.2, "NaN"], [0.1, 0.1], math.nan, False),          # an unknown head leaves the largest ratio unknown
], ids=["budget_0_rate_0", "budget_0_rate_positive", "unknown_head"])
def test_head_ratio_of_the_parity_with_a_budget_of_zero(tmp_path, rate_head, target, want, named):
    """Section 6, "Budget-Parität", "je Head und Seite höchstens 110 % seines Budgets": the
    largest ratio of a head's held-out rate to its budget, with ``x / 0 = inf`` for ``x > 0``
    and ``0 / 0 = 0`` (the convention of train and pilot); +inf wherever a head is +inf, NaN
    wherever a head is unknown, whatever the order of the heads."""
    syn = write_world(tmp_path)
    meta = json.loads(syn.paths.arm_meta(1, "A2").read_text())
    meta["heldout_rates"]["k"]["rate_head"] = rate_head
    meta["budget"]["k"]["target"] = target
    syn.put_json(syn.paths.arm_meta(1, "A2"), meta)
    res = collect.collect(syn.cfg, tmp_path)
    got = res["bundle"]["chain"]["budget"]["A2"]["head_ratio_max"]
    if math.isnan(want):
        assert math.isnan(got[1, 1])
    else:
        assert got[1, 1] == pytest.approx(want, rel=1e-15)
    assert np.isfinite(np.delete(got.ravel(), 3)).all()
    problem = "A2: ein Head feuert, obwohl sein Budget 0 ist (Verhältnis unendlich); die Budget-Parität hält nicht."
    assert (problem in res["problems"]) is named


def test_a_side_on_which_the_budget_source_is_silent_breaks_the_parity(tmp_path):
    """Section 6, "Budget-Parität": "A2 hat in jedem Seed je Seite höchstens 102 % der aktiven
    Neuronen pro Token von A1".  On a side on which A1 has no active neuron on the held-out stream
    (``rate_mean`` 0) while A2 and A2dense (both budgeted from A1) have some, the ratio is
    x / 0 = inf (the convention of train and pilot): it is named, and the rule reads the parity as
    not held ("widerlegt"), not as unknown.  The heads stay at their budgets; A2c5 (budgeted from
    A1c5) is not touched."""
    syn = write_world(tmp_path)
    meta = json.loads(syn.paths.arm_meta(1, "A1").read_text())
    meta["heldout_rates"]["k"]["rate_mean"] = 0.0
    syn.put_json(syn.paths.arm_meta(1, "A1"), meta)
    res = collect.collect(syn.cfg, tmp_path)
    budget = res["bundle"]["chain"]["budget"]
    for arm in ("A2", "A2dense"):
        stream = budget[arm]["active_ratio_stream"]
        assert stream[1, 1] == math.inf and np.isfinite(np.delete(stream.ravel(), 3)).all()
        assert np.isfinite(budget[arm]["head_ratio_max"]).all() and np.isfinite(budget[arm]["active_ratio_eval"]).all()
        assert (f"{arm}: die Budgetquelle A1 hat auf dem zurückgehaltenen Strom keine aktiven Neuronen, {arm} schon "
                "(Seed 1, Seite k; Verhältnis unendlich); die Budget-Parität hält nicht.") in res["problems"]
    assert np.isfinite(budget["A2c5"]["active_ratio_stream"]).all()
    assert not any("Budget 0" in p or "A2c5:" in p for p in res["problems"]), res["problems"]
    prepared = endpoints.prepare(res["bundle"])
    assert endpoints.parity_ok(prepared, "A2") is False and endpoints.parity_ok(prepared, "A2dense") is False
    assert endpoints.chain_states(prepared)[0]["budget_parity"] == "fail"


def test_more_links_with_positive_mass_than_strong_links_is_named(tmp_path):
    """The credit of a link sums to 1 over the neurons of a side (section 3, "Credit"), so the
    links with positive mass are at most the strong links: credit that sums to more is named."""
    syn = write_world(tmp_path)
    with np.load(syn.paths.eval_npz(0, "K2")) as z:
        n_links = int(z["n_links_doc_head"].astype(np.int64).sum())
        with_mass = 2.0 * float(z["credit_q_doc"].astype(np.float64).sum())

    def double(arrays):
        arrays["credit_q_doc"] = arrays["credit_q_doc"] * np.float32(2.0)
    record(syn, syn.paths.eval_json(0, "K2"), npz_sha256=rewrite_npz(syn, syn.paths.eval_npz(0, "K2"), double))
    assert with_mass > n_links + 1e-3
    res = collect.collect(syn.cfg, tmp_path)
    assert (f"K2, Seed 0: auf der Seite q haben {with_mass:.6g} Links positive Masse, mehr als die {n_links} starken "
            "Links; die Summe des Credits je Link ist nicht 1.") in res["problems"]
    assert not any("Seite k haben" in p for p in res["problems"])


@pytest.mark.parametrize("what", ["covered", "damage_share_null", "damage_share_absent", "damage_share_outside"])
def test_missing_neighbour_inputs_of_the_decomposition_are_named(tmp_path, what):
    """The neighbour draws per query head need ``nb_covered_head`` [n_draws, Hq] (bool) and the
    share of the dense blocks' damage without comparison set; without them the per-head arrays,
    or the share of that seed, are missing (the rule names it), and so is said here."""
    syn = write_world(tmp_path)
    reason = "no query head has a positive damage S_h of the dense removal: the denominator is 0"
    if what == "covered":
        def drop(arrays):
            del arrays["nb_covered_head"]
        record(syn, syn.paths.decompose_json(1, "A2"),
               npz_sha256=rewrite_npz(syn, syn.paths.decompose_npz(1, "A2"), drop))
    else:
        dj = json.loads(syn.paths.decompose_json(1, "A2").read_text())
        if what == "damage_share_null":
            dj["neighbors"]["uncovered_damage_share"] = None
            dj["skipped"] = {"neighbors/damage": reason}
        elif what == "damage_share_absent":
            del dj["neighbors"]["uncovered_damage_share"]
        else:
            dj["neighbors"]["uncovered_damage_share"] = 1.5
        syn.put_json(syn.paths.decompose_json(1, "A2"), dj)
    res = collect.collect(syn.cfg, tmp_path)
    nb = res["bundle"]["neighbors"]
    want = {"covered": "A2, Seed 1: der Zerlegung fehlt, welche Heads in den Nachbarziehungen abgedeckt sind "
                       f"(nb_covered_head [{T.N_DRAWS}, 2], bool); die Nachbarkontrolle je Head fehlt.",
            "damage_share_null": "A2, Seed 1: die Zerlegung hält keinen Anteil des Schadens ohne Vergleichsmenge fest "
                                 f"(uncovered_damage_share ist null): {reason}.",
            "damage_share_absent": "A2, Seed 1: der Zerlegung fehlt der Anteil des Schadens ohne Vergleichsmenge "
                                   "(uncovered_damage_share).",
            "damage_share_outside": "A2, Seed 1: der Anteil des Schadens ohne Vergleichsmenge der Zerlegung ist 1.5, "
                                    "kein Anteil zwischen 0 und 1 (uncovered_damage_share); er gilt als unbekannt."}[what]
    assert want in res["problems"], res["problems"]
    planted = np.asarray(syn.truth["neighbors"]["uncovered_damage_share"])
    if what == "covered":
        assert "covered" not in nb and "ka_damage_head" in nb and "ka_dense_head" in nb
        np.testing.assert_array_equal(nb["uncovered_damage_share"], planted)
    else:
        np.testing.assert_array_equal(nb["covered"], syn.truth["neighbors"]["covered"])
        assert math.isnan(nb["uncovered_damage_share"][1])
        np.testing.assert_array_equal(nb["uncovered_damage_share"][[0, 2]], planted[[0, 2]])


def without_primary_block(syn: Synthetic, seed: int, decomposition: dict) -> None:
    """Seed ``seed`` of A2 without a dense neuron under the primary definition: every offset-0 rate
    of 0.2 or more is lowered to 0.15 in the evaluation, the decomposition's masks follow the rates
    (the definitions above 0.15 lose every neuron and hold the intact arm's values at every stage:
    nothing was removed), and its JSON gets ``decomposition`` merged in; every file that names the
    changed files by hash follows."""
    def lower(arrays):
        for s in collect.SIDES:
            arrays[f"rate_{s}"][0][arrays[f"rate_{s}"][0] >= 0.2] = 0.15
    esha = rewrite_npz(syn, syn.paths.eval_npz(seed, "A2"), lower)
    record(syn, syn.paths.eval_json(seed, "A2"), npz_sha256=esha)
    defs = collect.definitions_of(syn.cfg)

    def no_block(arrays):
        intact = list(syn.stage_names).index("intact")
        for i, d in enumerate(defs):
            if d["source"] == "offset:0" and d["tau"] > 0.15:
                arrays["dense_mask_q"][i] = arrays["dense_mask_k"][i] = False
                for key in ("kl_next_doc", "kl_attn_doc_head"):
                    arrays[key][i] = arrays[key][i][:, intact:intact + 1].copy()
    zsha = rewrite_npz(syn, syn.paths.decompose_npz(seed, "A2"), no_block)
    dj = json.loads(syn.paths.decompose_json(seed, "A2").read_text())
    dj.update(eval_npz_sha256=esha, npz_sha256=zsha)
    for key, value in decomposition.items():
        dj[key] = {**dj.get(key, {}), **value} if isinstance(value, dict) else value
    syn.put_json(syn.paths.decompose_json(seed, "A2"), dj)
    pj = json.loads(syn.paths.paircheck_json(seed, "A2").read_text())
    pj["eval_npz_sha256"] = esha
    syn.put_json(syn.paths.paircheck_json(seed, "A2"), pj)
    cj = json.loads(syn.paths.compare_json.read_text())
    for item in cj["inputs"]:
        if (item["arm"], item["seed"], item["file"]) == ("A2", seed, "decompose_npz"):
            item["sha256"] = zsha
    syn.put_json(syn.paths.compare_json, cj)


def test_a_seed_without_a_dense_block_records_its_shares_without_comparison_set_as_unknown(tmp_path):
    """The decomposition records the shares without comparison set of a seed whose primary
    definition has no dense neuron as unknown by design (``uncovered_share`` NaN,
    ``uncovered_damage_share`` null, ``skipped["neighbors"]``): that seed has no block, and the rule
    reads the shares only for the seeds with a block (section 6, "Nachbarn": "Fehlt eine dieser
    Angaben für einen Seed mit Block, ist die Spezifität nicht prüfbar").  Seed 1 of A2 without a
    dense neuron: both shares are NaN, nothing is named.  The same null for a seed with a block is
    named (:func:`test_missing_neighbour_inputs_of_the_decomposition_are_named`), and so is a share
    that is absent or outside [0, 1] for a seed without one (a file of another form)."""
    syn = write_world(tmp_path)
    no_neighbours = {"neighbors": {"uncovered_share": math.nan, "uncovered_damage_share": None},
                     "skipped": {"neighbors": "no dense neuron under the primary definition"}}
    without_primary_block(syn, 1, no_neighbours)
    res = collect.collect(syn.cfg, tmp_path)
    assert res["problems"] == []
    b = res["bundle"]
    assert b["blocks"]["A2"]["primary"]["n_dense"][1].tolist() == [0, 0]
    assert b["blocks"]["A2"]["primary"]["n_dense"][[0, 2]].min() > 0
    nb = b["neighbors"]
    for key in ("uncovered_share", "uncovered_damage_share"):
        assert math.isnan(nb[key][1])
        np.testing.assert_array_equal(nb[key][[0, 2]], np.asarray(syn.truth["neighbors"][key])[[0, 2]])
    # another form of the file is named whether or not the seed has a block
    for share, problem in ((1.5, "A2, Seed 1: der Anteil des Schadens ohne Vergleichsmenge der Zerlegung ist 1.5, "
                                 "kein Anteil zwischen 0 und 1 (uncovered_damage_share); er gilt als unbekannt."),
                           (None, "A2, Seed 1: der Zerlegung fehlt der Anteil des Schadens ohne Vergleichsmenge "
                                  "(uncovered_damage_share).")):
        dj = json.loads(syn.paths.decompose_json(1, "A2").read_text())
        if share is None:
            del dj["neighbors"]["uncovered_damage_share"]
        else:
            dj["neighbors"]["uncovered_damage_share"] = share
        syn.put_json(syn.paths.decompose_json(1, "A2"), dj)
        got = collect.collect(syn.cfg, tmp_path)
        assert got["problems"] == [problem]
        assert math.isnan(got["bundle"]["neighbors"]["uncovered_damage_share"][1])


def test_neighbour_values_of_f_without_their_heads_are_unknown(tmp_path):
    """A neighbour value of F is computed over the heads its record lists as covered, from
    ``f_sums_head``: a record without valid covered heads gives an unknown value (and a problem);
    a comparison file without ``f_sums_head`` gives no neighbour value at all (named once); the
    other comparisons stay."""
    syn = write_world(tmp_path)

    def change(records, sums, heads):
        i = next(i for i, r in enumerate(records) if r["kind"] == "neighbors" and r["draw"] == 4
                 and {r["seed_a"], r["seed_b"]} == {0, 1})
        records[i]["covered_heads"] = [1, 1]
        return i
    i = rewrite_compare(syn, change)
    res = collect.collect(syn.cfg, tmp_path)
    values = res["bundle"]["subspace"]["neighbors"]["0-1"]
    assert values[4] is None and all(v is not None for k, v in enumerate(values) if k != 4)
    assert (f"Vergleich F Nr. {i} (Nachbarn, Ziehung 4, Seeds 0/1): die Ziehung nennt keine gültigen abgedeckten "
            "Heads (covered_heads = [1, 1]); ihr Wert ist unbekannt.") in res["problems"]
    cj = json.loads(syn.paths.compare_json.read_text())
    with np.load(syn.paths.compare_npz) as z:
        f_sums = z["f_sums"]
    cj["compare_npz_sha256"] = syn.put(syn.paths.compare_npz, _np_bytes(f_sums=f_sums))
    syn.put_json(syn.paths.compare_json, cj)
    res = collect.collect(syn.cfg, tmp_path)
    sub = res["bundle"]["subspace"]
    assert all(v is None for values in sub["neighbors"].values() for v in values)
    assert sorted(sub["neighbors"]) == sorted(sub["block"]) == ["0-1", "0-2", "1-2"]
    rel = syn.paths.compare_npz.relative_to(tmp_path).as_posix()
    assert [p for p in res["problems"] if "f_sums_head" in p or "covered_heads" in p] == [
        f"{rel}: f_sums_head fehlt; die Werte der Nachbarziehungen (F über die abgedeckten Heads) sind unbekannt."]


def pair_cut(planned: list[int], every: list[int]) -> list[str]:
    """What the analysis says of a 5 % pair planned for the seeds ``planned`` only: section 12
    never cuts A1c5 and A2c5 (``endpoints.cuts_not_allowed``)."""
    return [f"{arm} ({role}) is planned for the seeds {planned}, not for every seed {every}; section 12 never cuts it"
            for arm, role in (("A1c5", "alt_cap"), ("A2c5", "alt_budget"))]


def test_a_seed_subset_is_collected_against_the_full_config(tmp_path):
    """An interim report on the seeds that ran first (no finding).  The files carry the stamp of
    the whole config, against which they are checked; the bundle holds the subset's seeds (in
    config order), and every arm is planned for its planned seeds among them.  The config plans
    the 5 % pair for seed 0 only, a cut that section 12 does not allow; the subset's design names
    it, as the full design would."""
    cfg = syn_cfg(arm_seeds={"A1c5": [0], "A2c5": [0]})
    truth = planted_truth()
    Synthetic(tmp_path, cfg, truth).write()
    res = collect.collect(cfg, tmp_path, seeds=[2, 0])
    assert res["problems"] == []
    b = res["bundle"]
    assert b["seeds"] == [0, 2] and b["chain"]["data_ok"] is True
    want = {a.name: ([0] if a.name in ("A1c5", "A2c5") else [0, 2]) for a in cfg.arms}
    assert b["design"]["planned"] == want and b["design"]["kind"] == "main_grid"
    for arm, entry in b["arms"].items():
        assert entry["seeds"] == want[arm], arm
        rows = [truth["arms"][arm]["seeds"].index(s) for s in want[arm]]
        assert_same(entry["kl"]["primary"], {m: np.asarray(v)[rows] for m, v in truth["arms"][arm]["kl"]["primary"].items()},
                    f"arms[{arm}]")
    assert sorted(b["subspace"]["block"]) == ["0-2"] and sorted(b["subspace"]["block_vs_path"][2]) == [0, 2]
    assert b["neighbors"]["ka_damage_head"].shape[0] == 2
    assert endpoints.cuts_not_allowed(b["design"], b["seeds"]) == pair_cut([0], [0, 1, 2])
    assert collect.subset_seeds(cfg, None) == [0, 1, 2] and collect.subset_seeds(cfg, [2, 1]) == [1, 2]
    for bad, match in (([], "empty or names a seed twice"), ([1, 1], "empty or names a seed twice"),
                       ([0, 5], r"names the seeds \[5\], which the config does not have")):
        with pytest.raises(ValueError, match=match):
            collect.collect(cfg, tmp_path, seeds=bad)


def test_a_seed_subset_without_a_seed_of_the_5_percent_pair_leaves_the_pair_out(tmp_path):
    """The configuration plans the 5 % pair for seed 0 only; the subset 1, 2 holds no seed of it.
    There the pair is planned for no seed: neither arm nor its block enters the bundle and nothing
    is named missing, while ``full_plan`` keeps the plan of the whole configuration, in which the
    cut is one that section 12 does not allow (it never cuts the pair): the subset names it too.
    The arms of the subset are those of the plant."""
    cfg = syn_cfg(arm_seeds={"A1c5": [0], "A2c5": [0]})
    truth = planted_truth()
    Synthetic(tmp_path, cfg, truth).write()
    res = collect.collect(cfg, tmp_path, seeds=[2, 1])
    assert res["problems"] == []
    b = res["bundle"]
    pair = ("A1c5", "A2c5")
    assert b["seeds"] == [1, 2] and b["chain"]["data_ok"] is True
    assert b["design"]["planned"] == {a.name: [1, 2] for a in cfg.arms if a.name not in pair}
    assert b["design"]["full_plan"] == {"seeds": [0, 1, 2], "planned": collect.design_of(cfg)["planned"]}
    assert sorted(b["arms"]) == sorted(b["design"]["planned"]) and "A2c5" not in b["blocks"]
    assert not any(a in b["chain"][part] for a in pair for part in ("cap", "budget", "noise_arm", "credit_arith"))
    for arm, entry in b["arms"].items():
        assert_same(entry["kl"]["primary"], {m: np.asarray(v)[[1, 2]] for m, v in truth["arms"][arm]["kl"]["primary"].items()},
                    f"arms[{arm}]")
    for arm in pair:
        assert res["tables"]["runs"][arm] == {**res["tables"]["runs"][arm], "planned": [], "usable": [], "in_bundle": False}
    assert endpoints.cuts_not_allowed(b["design"], b["seeds"]) == pair_cut([0], [0, 1, 2])
    plan = endpoints.plan_record(endpoints.prepare(b))
    assert (plan["not_allowed"], plan["one_seed_pair"], plan["without_results"]) == (pair_cut([0], [0, 1, 2]), False, [])


def test_the_design_of_a_seed_subset_carries_the_plan_of_the_whole_config():
    """Section 12 judges the plan of the configuration, also in the interim report of a seed
    subset.  A configuration with the seeds 0 to 4 plans the 5 % pair for seed 3 only: the design
    of the subset 0, 1, 2 plans neither arm of the pair, and ``full_plan`` holds the seeds and the
    plan of the whole configuration, so the cut is named as one that section 12 does not allow
    ("Nie gekürzt werden ... A1c5 und A2c5"), in the subset as in the whole.  The design of every
    seed (in any order) is the full design, without ``full_plan``."""
    cfg = syn_cfg(seeds=(0, 1, 2, 3, 4), arm_seeds={"A1c5": [3], "A2c5": [3]})
    every = [0, 1, 2, 3, 4]
    full = {a.name: ([3] if a.name in ("A1c5", "A2c5") else every) for a in cfg.arms}
    for seeds in (None, every, [4, 0, 3, 2, 1]):
        design = collect.design_of(cfg, seeds=seeds)
        assert "full_plan" not in design and design["planned"] == full
        assert endpoints.cuts_not_allowed(design, every) == pair_cut([3], every)
    sub = collect.design_of(cfg, seeds=[2, 0, 1])
    assert sub["planned"] == {a: [0, 1, 2] for a in full if a not in ("A1c5", "A2c5")}
    assert sub["full_plan"] == {"seeds": every, "planned": full}
    assert {k: v for k, v in sub.items() if k not in ("planned", "full_plan")} == \
        {k: v for k, v in collect.design_of(cfg).items() if k != "planned"}
    assert endpoints.cuts_not_allowed(sub, [0, 1, 2]) == pair_cut([3], every)
    assert endpoints.prepare({**T.make_bundle(), "design": sub})["design"]["full_plan"] == sub["full_plan"]
    with_pair = collect.design_of(cfg, seeds=[3, 4])
    assert with_pair["planned"]["A1c5"] == [3] and with_pair["full_plan"]["planned"] == full
    assert endpoints.cuts_not_allowed(with_pair, [3, 4]) == pair_cut([3], every)
    # the pair on the seeds 1 and 3: named with the seeds of the whole plan, also in the subset 0, 1, 2, in which
    # it is on one seed, seed 1
    other = syn_cfg(seeds=(0, 1, 2, 3, 4), arm_seeds={"A1c5": [1, 3], "A2c5": [1, 3]})
    assert endpoints.cuts_not_allowed(collect.design_of(other), every) == pair_cut([1, 3], every)
    part = collect.design_of(other, seeds=[0, 1, 2])
    assert part["planned"]["A1c5"] == part["planned"]["A2c5"] == [1]
    assert endpoints.cuts_not_allowed(part, [0, 1, 2]) == pair_cut([1, 3], every)
    # the pair on every seed is no cut
    assert endpoints.cuts_not_allowed(collect.design_of(syn_cfg(seeds=(0, 1, 2, 3, 4))), every) == []


def test_a_main_grid_without_rank_8_is_refused_and_not_allowed(tmp_path):
    """Section 12 never cuts A4r8 and K8.  A main grid (``design.kind`` main_grid) is one by its
    kind, not by the arms it names: the session refuses to replace the recorded plan of the main
    grid by one without them (``open_session`` without model and pool), and the analysis records
    them under the cuts that section 12 does not allow."""
    from dauerfeuer import session

    full = syn_cfg()
    session.open_session(full, tmp_path, need_model=False, need_pool=False)
    path = RunPaths.make(tmp_path, full.name).config_json
    recorded = json.loads(path.read_text())
    assert recorded["config_sha256"] == collect.config_sha256(full)
    cut = syn_cfg(drop=("A4r8", "K8"))
    assert cut.design.kind == "main_grid" and 8 not in cut.design.path and 8 not in cut.design.capacity
    never = ["path[8] has no arm in the configuration; section 12 never cuts it",
             "capacity[8] has no arm in the configuration; section 12 never cuts it"]
    with pytest.raises(RuntimeError, match=re.escape("section 12 allows, so it is not recorded: " + "; ".join(never))):
        session.open_session(cut, tmp_path, need_model=False, need_pool=False)
    assert json.loads(path.read_text()) == recorded
    design = collect.design_of(cut)
    assert design["kind"] == "main_grid" and endpoints.main_grid(design)
    assert endpoints.cuts_not_allowed(design, [0, 1, 2]) == never
    # another experiment's design without them cuts nothing
    assert endpoints.cuts_not_allowed(collect.design_of(syn_cfg(drop=("A4r8", "K8"), kind="exploratory")), [0, 1, 2]) == []


# =========================================================================== wave 3b
def test_the_training_gap_records_the_fidelity_error_of_the_cap_arm_at_the_end(planted):
    """``training_gap`` (section 4, "Gelaufen, austrainiert"): besides the gap at 75 % and at the
    end, ``cap_end``, A1's smoothed fidelity error on the training batches over the steps of the
    gap at the end, mean over the seeds.  The writer plants A1's error 1 + gap_end + 0.02 (seed - 1)
    in the steps 95 to 99 (and 8 outside both windows, which must not count): 1 + gap_end."""
    syn, res = planted
    gap, want = res["bundle"]["training_gap"], syn.truth["training_gap"]
    assert set(gap) == {"gap_75", "gap_end", "cap_end"}
    assert gap["cap_end"] == pytest.approx(1.0 + want["gap_end"], rel=1e-12)
    assert gap["gap_end"] == pytest.approx(want["gap_end"], rel=1e-12)
    assert res["tables"]["training_gap"] == gap


def test_a_run_that_was_not_trained_did_not_run(tmp_path):
    """The training records an arm it did not train because its budget source did not run
    (``not_trained``: the reason) and keeps no weights of it, so it has no evaluation, no
    decomposition and no pair check: named once as not trained, recorded under ``not_run`` next
    to the diverged source, counted as not run; neither run is asked for a pair check."""
    syn = write_world(tmp_path)
    reason = "die Budgetquelle A1, Seed 1 ist nicht gelaufen"
    record(syn, syn.paths.arm_meta(1, "A1"), diverged={"step": 12, "error": "loss is NaN"})
    record(syn, syn.paths.arm_meta(1, "A2"), not_trained={"reason": reason})
    for arm in ("A1", "A2"):
        for path in (syn.paths.weights(1, arm), syn.paths.eval_json(1, arm), syn.paths.eval_npz(1, arm),
                     syn.paths.paircheck_json(1, arm)):
            path.unlink()
    syn.paths.decompose_json(1, "A2").unlink()
    syn.paths.decompose_npz(1, "A2").unlink()
    res = collect.collect(syn.cfg, tmp_path)
    assert [p for p in res["problems"] if p.startswith("A1, Seed 1")] == [
        "A1, Seed 1: Lauf divergiert bei Schritt 12: loss is NaN; der Lauf gilt als nicht gelaufen."]
    assert [p for p in res["problems"] if p.startswith("A2, Seed 1")] == [
        f"A2, Seed 1: der Lauf wurde nicht trainiert ({reason})."]
    assert not any("fehlt" in p and "seed1" in p for p in res["problems"]), res["problems"]
    runs = res["tables"]["runs"]
    assert runs["A1"]["not_run"] == {1: {"status": "diverged", "step": 12, "error": "loss is NaN"}}
    assert runs["A2"]["not_run"] == {1: {"status": "not_trained", "reason": reason}}
    assert runs["A3"]["not_run"] == {} and runs["A2"]["usable"] == [0, 2] and runs["A1"]["usable"] == [0, 2]
    assert "A1" not in res["bundle"]["arms"] and "A2" not in res["bundle"]["arms"]
    assert sorted(res["tables"]["paircheck"]["A1"]) == [0, 2] and sorted(res["tables"]["paircheck"]["A2"]) == [0, 2]
    # the calibration pin of the main grid is in their meta.json too, and agrees
    assert res["tables"]["calibration_pin"]["agrees"] is True
    assert res["tables"]["calibration_pin"]["runs"]["A2"][1] == syn.cal_fp
    # a reason that is not a mapping is the reason; none at all is said so
    for value, said in (("Quelle fehlt", "Quelle fehlt"), ({"reason": ""}, "ohne Angabe eines Grundes"),
                        ({}, "ohne Angabe eines Grundes")):
        record(syn, syn.paths.arm_meta(1, "A2"), not_trained=value)
        res = collect.collect(syn.cfg, tmp_path)
        assert [p for p in res["problems"] if p.startswith("A2, Seed 1")] == [
            f"A2, Seed 1: der Lauf wurde nicht trainiert ({said})."]
        assert res["tables"]["runs"]["A2"]["not_run"] == {1: {"status": "not_trained", "reason": said}}


def test_every_budget_arm_is_held_to_its_own_cap_arm(tmp_path):
    """The budget parity of the chain (section 6, Messkette) for every budget arm of the design:
    A2 and A2dense against A1, A2c5 against A1c5, each with ``active_ratio_stream``,
    ``head_ratio_max`` and ``active_ratio_eval`` [S, 2].  With A1c5's mean firing rate on the
    held-out stream halved, A2c5's ratio on the stream doubles and nothing else changes."""
    syn = write_world(tmp_path)
    base = collect.collect(syn.cfg, tmp_path)["bundle"]["chain"]["budget"]
    for seed in (0, 1, 2):
        path = syn.paths.arm_meta(seed, "A1c5")
        meta = json.loads(path.read_text())
        for side in collect.SIDES:
            meta["heldout_rates"][side]["rate_mean"] /= 2
        syn.put_json(path, meta)
    got = collect.collect(syn.cfg, tmp_path)["bundle"]["chain"]["budget"]
    assert sorted(got) == ["A2", "A2c5", "A2dense"]
    keys = ("active_ratio_stream", "head_ratio_max", "active_ratio_eval")
    for arm, want in syn.truth["chain"]["budget"].items():
        assert all(base[arm][k].shape == (3, 2) for k in keys), arm
        for k in keys:
            np.testing.assert_allclose(base[arm][k], want[k], rtol=1e-6, err_msg=f"{arm}.{k}")
            if arm == "A2c5" and k == "active_ratio_stream":
                np.testing.assert_allclose(got[arm][k], 2 * base[arm][k], rtol=1e-12, err_msg=f"{arm}.{k}")
            else:
                np.testing.assert_array_equal(got[arm][k], base[arm][k], err_msg=f"{arm}.{k}")


def _stub_run(dense_credit, frac_over) -> collect._Run:
    """A cap arm's run as :meth:`calibration_values` reads it."""
    return collect._Run(
        seed=0, arm="A1", eval_npz_sha256="0" * 64, readings={},
        meta={"heldout_rates": {s: {"frac_over_cap": f} for s, f in zip(collect.SIDES, frac_over)}},
        ev={"fidelity": {"0": {"kl_next": 0.006, "kl_attn": 0.2}},
            "credit": {"n80_pos_median": 300.0, "cancellation_median": 1.5}},
        relu={"dense_credit": dict(zip(collect.SIDES, dense_credit))})


@pytest.mark.parametrize("dense_credit, frac_over, holds", [
    ((0.004, 0.009), (0.03, 0.5), True),         # many neurons over 1.15 times the cap: reported, decides nothing
    ((0.01, 0.01), (0.0, 0.0), True),            # at most 1 % of the credit on each side
    ((0.004, 0.0101), (0.0, 0.0), False),
    ((0.02, 0.0), (0.0, 0.0), False),
    ((0.004, math.nan), (0.0, 0.0), False),      # the dense credit of a side unknown
    ((0.004, 0.004), (math.nan, math.nan), True),
])
def test_the_cap_of_the_calibration_holds_by_the_dense_credit_alone(tmp_path, dense_credit, frac_over, holds):
    """Section 10, "Kalibrierung": "Dichte Neuronen tragen je Seite höchstens 1 % des Credits (wie
    in der Quelle); der Anteil der Neuronen über dem 1,15-Fachen des Deckels wird berichtet und
    entscheidet nicht"."""
    cfg = syn_cfg("calib", seeds=(0,), only_cap=True, reference={"KN": 0.0062})
    v = collect._Collector(cfg, tmp_path).calibration_values(_stub_run(dense_credit, frac_over))
    assert v["cap_holds"] is holds
    np.testing.assert_array_equal(v["dense_credit"], dense_credit)
    np.testing.assert_array_equal(v["frac_over"], frac_over)


def test_the_cap_of_the_calibration_run_holds_with_neurons_over_the_cap(tmp_path):
    """Through the files: the calibration run's cap arm with 40 % and 30 % of its neurons over
    1.15 times the cap and its planted dense credit below 1 % holds."""
    cal = syn_cfg("calib", seeds=(0,), only_cap=True, reference=dict(gates.TABLE7))
    truth = planted_truth()
    truth["chain"]["cap"]["A1"]["frac_over"][0] = [0.4, 0.3]
    syn = Synthetic(tmp_path, cal, truth)
    syn.write_run("A1", 0)
    syn.write_baselines()
    syn.write_selfcheck()
    got = collect.collect(cal, tmp_path)["calibration"]["values_read"]
    assert got["cap_holds"] is True and got["frac_over"] == pytest.approx([0.4, 0.3])
    assert got["dense_credit"] == pytest.approx(truth["chain"]["cap"]["A1"]["dense_credit"][0].tolist(), rel=1e-6)


# =========================================================================== the pilot, recomputed
BASE_GRID = [(lr, coef) for lr in gates.GRID_LR for coef in gates.GRID_COEF]
# rule 4's fallback extension towards the corner (3, 100) of the base grid: the column of the factor 10,
# the row of the coefficient 1000 and the new corner (10, 1000)
FALLBACK = [(10.0, 1.0), (10.0, 10.0), (10.0, 100.0), (0.3, 1000.0), (1.0, 1000.0), (3.0, 1000.0), (10.0, 1000.0)]


def pilot_arm(family: str, lr: float, coef: float | None = None, objective=0.6, **fields) -> dict:
    """One arm record of ``pilot_choice.json`` as the pilot writes it (``pilot._entry``): the
    fields the rules read; ``experiment`` and ``arm`` only label it."""
    arm = {"experiment": "pilot_s1", "arm": f"{family}_l{lr:g}" + ("" if coef is None else f"_c{coef:g}"),
           "family": family, "lr_factor": float(lr), "objective": objective, **fields}
    if coef is not None:
        arm["coef"] = float(coef)
    return arm


def setting_entry(family: str, lr: float, coef: float | None, at_edge: bool, extended: bool) -> dict:
    """A chosen or next-best setting as ``pilot_choice.json`` holds it (``pilot._setting_entry``)."""
    entry = {"lr_factor": float(lr), "experiment": "pilot_s1",
             "arm": f"{family}_l{lr:g}" + ("" if coef is None else f"_c{coef:g}"), "at_edge": at_edge,
             "extended": extended}
    if coef is not None:
        entry["coef"] = float(coef)
    return entry


def fallback_cap_arms(extension: str, family: str = "cap") -> list[dict]:
    """A cap family whose cap holds at no setting of the base grid: every setting has dense
    neurons, (3, 100) the fewest (one, so rule 4 extends towards the corner: :data:`FALLBACK`), and
    (0.3, 1) diverged (objective "NaN" as the result files write it; it has delivered).
    ``extension``: "none" (not trained yet), "part" (the column of the factor 10 only), "holds"
    (the cap holds at (10, 100) and (1, 1000), objectives 0.55 and 0.58) or "nowhere" (it holds
    nowhere; (1, 1000) has no dense neuron and 1.5 % of its query neurons over 1.15 times the
    cap: the least miss over the base grid and the extension)."""
    arms = []
    for lr, coef in BASE_GRID:
        if (lr, coef) == (0.3, 1.0):
            arms.append(pilot_arm(family, lr, coef, objective="NaN", holds=False,
                                  diverged={"step": 7, "error": "loss is NaN"}))
        else:
            arms.append(pilot_arm(family, lr, coef, objective=0.6 + 0.01 * lr + 0.001 * coef, holds=False,
                                  n_dense=[1, 0] if (lr, coef) == (3.0, 100.0) else [2, 1], frac_over=[0.02, 0.0]))
    trained = {"none": [], "part": FALLBACK[:3], "holds": FALLBACK, "nowhere": FALLBACK}[extension]
    for lr, coef in trained:
        if extension == "holds" and (lr, coef) in ((10.0, 100.0), (1.0, 1000.0)):
            arms.append(pilot_arm(family, lr, coef, objective=0.55 if lr == 10.0 else 0.58, holds=True,
                                  n_dense=[0, 0], frac_over=[0.004, 0.0]))
        elif extension == "nowhere" and (lr, coef) == (1.0, 1000.0):
            arms.append(pilot_arm(family, lr, coef, objective=0.58, holds=False, n_dense=[0, 0],
                                  frac_over=[0.015, 0.0]))
        else:
            arms.append(pilot_arm(family, lr, coef, objective=0.7, holds=False, n_dense=[1, 1], frac_over=[0.02, 0.0]))
    return arms


def pilot_file(arms: list[dict], **entries) -> dict:
    """A ``pilot_choice.json``: every family entry null unless given in ``entries``."""
    doc = {"seed": 100, "steps": 10, "complete": True, "arms": arms,
           "gate": {"blockers": [], "pending": [], "needs_full_lin": False, "clear": True},
           **{family: None for family in gates.PILOT_FAMILIES}, "cap_nearest": None, "alt_cap_nearest": None}
    doc.update(entries)
    return doc


def setting_of(arm: dict | None) -> tuple | None:
    return None if arm is None else (arm["lr_factor"], arm.get("coef"))


@pytest.mark.parametrize("extension, chosen, nearest, held, n_extend", [
    ("holds", (10.0, 100.0), None, True, 0),
    ("nowhere", None, (1.0, 1000.0), False, 0),
    ("none", None, (3.0, 100.0), None, 7),
    ("part", None, (3.0, 100.0), None, 4),
])
def test_the_calibration_takes_the_choice_of_its_pilot_by_rules_1_and_4(tmp_path, extension, chosen, nearest, held,
                                                                         n_extend):
    """Section 10, "Kalibrierung": "Gewählt wird nach den Regeln 1 und 4"; "Hält der Deckel im
    Pilot der Kalibrierung bei keiner Einstellung (nach der Erweiterung), läuft Arm 1 trotzdem,
    mit der nächstbesten Einstellung (Regel 4). Solange die Wahl dieses Piloten nach Regel 4
    nicht endgültig ist oder der Lauf von Arm 1 fehlt, steht die Kalibrierung aus."  The cap
    holds nowhere on the base grid, so rule 4 extends towards the setting that misses least,
    the corner (3, 100) (:func:`fallback_cap_arms`).  Known answers: with the cap holding at
    (10, 100) and (1, 1000) of that extension the choice is (10, 100) (the smaller objective; the
    factor 10 is the edge of the extended grid) and the pilot's cap held; holding nowhere, the
    next-best setting over the base grid and the extension is (1, 1000) (no dense neuron, 1.5 %
    over 1.15 times the cap; the coefficient 1000 is the edge) and it did not; with the extension
    not trained, or 3 of its 7 settings, the calibration is pending with the settings still to
    train (the least miss so far is (3, 100); the pilot writes no next-best setting before the
    choice is final).  Without the run of Arm 1 a final choice leaves the calibration pending as
    well."""
    cal = syn_cfg("calib", seeds=(0,), only_cap=True, reference=dict(gates.TABLE7), pilot=PilotCfg(seed=100, steps=10))
    entries = {"cap": None if chosen is None else setting_entry("cap", *chosen, at_edge=True, extended=True),
               "cap_nearest": (setting_entry("cap", *nearest, at_edge=True, extended=True)
                               if nearest is not None and not n_extend else None)}
    for root, with_run in ((tmp_path / "run", True), (tmp_path / "no_run", False)):
        syn = Synthetic(root, cal, planted_truth())
        if with_run:
            syn.write_run("A1", 0)
        syn.write_baselines()
        syn.write_selfcheck()
        syn.put_json(RunPaths.make(root, "calib").pilot_choice_json,
                     pilot_file(fallback_cap_arms(extension), **entries))
        res = collect.collect(cal, root)
        got = res["calibration"]
        choice = got["pilot"]
        assert (setting_of(choice["chosen"]), setting_of(choice["nearest"])) == (chosen, nearest)
        assert (choice["final"], len(choice["extend"]), choice["outside_grid"]) == (n_extend == 0, n_extend, [])
        assert got["pilot_cap_held"] is held
        if n_extend:
            pending = f"Raster des Piloten der Kalibrierung erweitern: {n_extend} Einstellung(en)"
            assert (got["passed"], got["pending"]) == (None, [pending])
            assert res["pilot"]["consistent"] is False
            assert [p for p in res["problems"] if p.startswith("Pilot")] == [
                "Pilot: nach den Armen in runs/calib/pilot_choice.json ist die Wahl der Familie cap nicht endgültig "
                f"(0 Einstellung(en) des Grundrasters ohne Ergebnis, {n_extend} Einstellung(en) der Erweiterung "
                "ausstehend)."]
        elif with_run:
            assert (got["passed"], got["pending"]) == (True, [])
            assert res["pilot"]["consistent"] is True
            assert not any(p.startswith(("Pilot", "Kalibrierung")) for p in res["problems"]), res["problems"]
        else:
            setting = "gewählten" if held else "nächstbesten"
            assert (got["passed"], got["pending"]) == (None, [f"Kalibrierungslauf mit der {setting} Einstellung fehlt"])
            assert res["pilot"]["consistent"] is True


NO_SETTING = ("Im Pilot der Kalibrierung hat keine Einstellung ein Trainingsziel mit bekanntem Abstand geliefert "
              "(Regel 4): Arm 1 kann nicht laufen.")
STRAY_RUN = ("der Lauf A1, Seed 0 liegt vor, zählt aber nicht: der Pilot der Kalibrierung hat keine Einstellung "
             "geliefert, mit der Arm 1 laufen kann.")


def no_setting_cap_arms(kind: str) -> list[dict]:
    """A cap family of the calibration's pilot that delivered no setting for Arm 1 (rule 4: final,
    neither a chosen nor a next-best setting): ``kind`` "diverged" (every setting of the base grid
    diverged; objective "NaN" as the result files write it) or "unknown" (every setting delivered
    an objective, but the share over the cap of its key side is unknown, so no nearness is known,
    and (0.3, 1) diverged)."""
    diverged = {"step": 7, "error": "loss is NaN"}
    if kind == "diverged":
        return [pilot_arm("cap", lr, coef, objective="NaN", holds=False, diverged=diverged) for lr, coef in BASE_GRID]
    return [pilot_arm("cap", lr, coef, objective="NaN", holds=False, diverged=diverged) if (lr, coef) == (0.3, 1.0)
            else pilot_arm("cap", lr, coef, objective=0.6 + 0.01 * lr, holds=False, n_dense=[2, 1],
                           frac_over=[0.02, None])
            for lr, coef in BASE_GRID]


@pytest.mark.parametrize("kind", ["diverged", "unknown"])
@pytest.mark.parametrize("with_run", [False, True])
def test_the_calibration_whose_pilot_delivered_no_setting_has_failed(tmp_path, kind, with_run):
    """Section 10, "Kalibrierung": "Gibt es nach Regel 4 weder eine gewählte noch eine
    nächstbeste Einstellung (etwa weil jede divergiert ist), kann Arm 1 nicht laufen, und die
    Kalibrierung ist verfehlt" (W3c G.1; it used to stay pending, "Kalibrierungslauf mit der
    nächstbesten Einstellung fehlt").  The collector's calibration report: failed, not pending,
    the reason of gates first, no check and no value, so whether a value lies outside a factor 3
    is unknown (``outside_factor3`` None, review G-F1: not False); the run of Arm 1 is not asked
    for (no problem that it is missing), and a run of it that exists anyway does not count:
    named, its values not read."""
    cal = syn_cfg("calib", seeds=(0,), only_cap=True, reference=dict(gates.TABLE7), pilot=PilotCfg(seed=100, steps=10))
    syn = Synthetic(tmp_path, cal, planted_truth())
    if with_run:
        syn.write_run("A1", 0)
    syn.write_baselines()
    syn.write_selfcheck()
    syn.put_json(RunPaths.make(tmp_path, "calib").pilot_choice_json, pilot_file(no_setting_cap_arms(kind)))
    res = collect.collect(cal, tmp_path)
    got = res["calibration"]
    assert (got["passed"], got["outside_factor3"], got["pending"], got["checks"], got["values"], got["missing"]) == (
        False, None, [], {}, {}, [])
    assert got["problems"] == [NO_SETTING, *([STRAY_RUN] if with_run else [])]
    assert (got["values_read"], got["reported"], got["arm"], got["seed"], got["pilot_cap_held"]) == ({}, {}, "A1", 0,
                                                                                                      False)
    choice = got["pilot"]
    assert (choice["final"], choice["chosen"], choice["nearest"], choice["extend"]) == (True, None, None, [])
    assert res["pilot"]["consistent"] is True
    assert [p for p in res["problems"] if p.startswith("Kalibrierung")] == (
        [f"Kalibrierung: {STRAY_RUN}"] if with_run else [])


@pytest.mark.parametrize("config", ["two_seeds", "no_cap"])
def test_a_calibration_without_one_planned_cap_seed_has_failed_and_a_missing_run_is_pending(tmp_path, config):
    """``own_calibration`` needs a cap arm with exactly one planned seed.  A configuration without
    one is an error of the configuration, not a missing run: failed (``passed`` False,
    ``pending`` [], ``outside_factor3`` None: no value checked) with the problem it names, and
    ``gates.calibration_check`` is not asked -- also while the pilot's choice is not final (W3c
    G.2; it used to read as pending).  A missing run of Arm 1 under a configuration with one
    planned seed stays pending."""
    one = syn_cfg("calib", seeds=(0,), only_cap=True, reference=dict(gates.TABLE7), pilot=PilotCfg(seed=100, steps=10))
    bad = (syn_cfg("calib", seeds=(0, 1), only_cap=True, reference=dict(gates.TABLE7),
                   pilot=PilotCfg(seed=100, steps=10)) if config == "two_seeds"
           else dataclasses.replace(one, design=dataclasses.replace(one.design, cap=None)))
    text = ("die Kalibrierung braucht einen Deckel-Arm mit genau einem geplanten Seed "
            + ("(Arm A1, Seeds [0, 1])." if config == "two_seeds" else "(Arm None, Seeds [])."))
    held = setting_entry("cap", 10.0, 100.0, at_edge=True, extended=True)
    for pilot, cap_held in (("final", True), ("missing", None)):
        root = tmp_path / pilot
        syn = Synthetic(root, one, planted_truth())
        syn.write_baselines()
        syn.write_selfcheck()
        if pilot == "final":
            syn.put_json(RunPaths.make(root, "calib").pilot_choice_json,
                         pilot_file(fallback_cap_arms("holds"), cap=held))
        c = collect._Collector(bad, root)
        got = c.own_calibration()
        assert (got["passed"], got["outside_factor3"], got["pending"], got["checks"], got["values"]) == (
            False, None, [], {}, {})
        assert (got["problems"], got["values_read"], got["pilot_cap_held"]) == ([text], {}, cap_held)
        assert f"Kalibrierung: {text}" in c.problems
        assert got["pilot"]["final"] is (pilot == "final")
        # the same world under the configuration with one planned seed: the run of Arm 1 is missing, pending
        got = collect._Collector(one, root).own_calibration()
        assert (got["passed"], got["outside_factor3"]) == (None, None)
        assert got["pending"] == (["Kalibrierungslauf mit der gewählten Einstellung fehlt"] if pilot == "final"
                                  else ["Wahl im Pilot der Kalibrierung nicht endgültig"])
        assert got["problems"] == ["der Lauf A1, Seed 0 fehlt oder ist unbrauchbar."]


ABSENT = "<absent>"   # an entry a pilot_choice.json written before the key existed does not hold


def main_grid_pilot(world: str = "holds", **entries) -> dict:
    """A pilot of the main grid (section 10).  ``world`` "holds": the cap family of
    :func:`fallback_cap_arms` holds at (10, 100) of the fallback extension, and the budget family
    (with the budget of that arm), the path arm and the capacity control at that setting are
    trained; "nowhere": the cap holds nowhere, its next-best setting is (1, 1000), and without a
    chosen cap arm the pilot trains no budget family, path arm or capacity control.  In both the
    5 % cap and its budget family hold everywhere on the base grid with their smallest objective
    at the interior setting (1, 10), the linear control has its smallest objective at the factor
    1, and none of them is extended.  ``entries`` replace the entries the pilot wrote
    (:data:`ABSENT`: the key is missing)."""
    arms = fallback_cap_arms(world)
    families = ("alt_cap", "alt_budget") + (("budget",) if world == "holds" else ())
    for family in families:
        for lr, coef in BASE_GRID:
            fields = ({"n_dense": [0, 0], "frac_over": [0.0, 0.0]} if family == "alt_cap"
                      else {"active_ratio_stream": [1.0, 0.99], "head_ratio_max": [1.05, 1.0]})
            arms.append(pilot_arm(family, lr, coef, objective=0.5 if (lr, coef) == (1.0, 10.0) else 0.6 + 0.01 * lr,
                                  holds=True, **fields))
    arms += [pilot_arm("linear", lr, objective=0.4 if lr == 1.0 else 0.45) for lr in gates.GRID_LR]
    stored = {family: setting_entry(family, 1.0, 10.0, at_edge=False, extended=False) for family in families}
    stored["linear"] = setting_entry("linear", 1.0, None, at_edge=False, extended=False)
    if world == "holds":
        arms += [pilot_arm("path", 10.0, 100.0, objective=0.56), pilot_arm("capacity", 10.0, 100.0, objective=0.57)]
        stored["cap"] = setting_entry("cap", 10.0, 100.0, at_edge=True, extended=True)
    else:
        stored["cap_nearest"] = setting_entry("cap", 1.0, 1000.0, at_edge=True, extended=True)
    doc = pilot_file(arms, **{**stored, **entries})
    return {k: v for k, v in doc.items() if v != ABSENT}


@pytest.mark.parametrize("world, entries, problem", [
    ("holds", {}, None),
    ("nowhere", {}, None),
    ("holds", {"cap": setting_entry("cap", 3.0, 100.0, at_edge=True, extended=False)},
     "die Wahl der Familie cap in runs/syn/pilot_choice.json ist nicht die nachgerechnete (gespeichert lr-Faktor 3, "
     "Koeffizient 100; nachgerechnet lr-Faktor 10, Koeffizient 100)."),
    ("holds", {"alt_cap": setting_entry("alt_cap", 3.0, 100.0, at_edge=True, extended=False)},
     "die Wahl der Familie alt_cap in runs/syn/pilot_choice.json ist nicht die nachgerechnete (gespeichert lr-Faktor "
     "3, Koeffizient 100; nachgerechnet lr-Faktor 1, Koeffizient 10)."),
    ("nowhere", {"alt_budget": setting_entry("alt_budget", 0.3, 1.0, at_edge=True, extended=False)},
     "die Wahl der Familie alt_budget in runs/syn/pilot_choice.json ist nicht die nachgerechnete (gespeichert "
     "lr-Faktor 0.3, Koeffizient 1; nachgerechnet lr-Faktor 1, Koeffizient 10)."),
    ("holds", {"linear": setting_entry("linear", 3.0, None, at_edge=True, extended=False)},
     "die Wahl der Familie linear in runs/syn/pilot_choice.json ist nicht die nachgerechnete (gespeichert lr-Faktor 3; "
     "nachgerechnet lr-Faktor 1)."),
    ("nowhere", {"cap_nearest": setting_entry("cap", 3.0, 100.0, at_edge=True, extended=False)},
     "die nächstbeste Einstellung der Familie cap (cap_nearest) in runs/syn/pilot_choice.json ist nicht die "
     "nachgerechnete (gespeichert lr-Faktor 3, Koeffizient 100; nachgerechnet lr-Faktor 1, Koeffizient 1000)."),
    ("nowhere", {"cap_nearest": ABSENT},
     "die nächstbeste Einstellung der Familie cap (cap_nearest) in runs/syn/pilot_choice.json ist nicht die "
     "nachgerechnete (gespeichert keine; nachgerechnet lr-Faktor 1, Koeffizient 1000)."),
    ("nowhere", {"cap": setting_entry("cap", 1.0, 1000.0, at_edge=True, extended=True)},
     "die Wahl der Familie cap in runs/syn/pilot_choice.json ist nicht die nachgerechnete (gespeichert lr-Faktor 1, "
     "Koeffizient 1000; nachgerechnet keine)."),
    ("holds", {"cap_nearest": setting_entry("cap", 1.0, 1000.0, at_edge=True, extended=True)},
     "die nächstbeste Einstellung der Familie cap (cap_nearest) in runs/syn/pilot_choice.json ist nicht die "
     "nachgerechnete (gespeichert lr-Faktor 1, Koeffizient 1000; nachgerechnet keine)."),
    ("holds", {"alt_cap_nearest": setting_entry("alt_cap", 1.0, 10.0, at_edge=False, extended=False)},
     "die nächstbeste Einstellung der Familie alt_cap (alt_cap_nearest) in runs/syn/pilot_choice.json ist nicht die "
     "nachgerechnete (gespeichert lr-Faktor 1, Koeffizient 10; nachgerechnet keine)."),
])
def test_the_pilot_is_recomputed_for_every_family_and_its_next_best_setting(tmp_path, world, entries, problem):
    """``_Collector.pilot`` recomputes every family of the pilot (``gates.PILOT_FAMILIES``) with
    the rule section 10 gives it (``gates.choose_family``) and compares the file's entries with
    it: the choice of each family and, for a cap family at which no setting holds, its next-best
    setting (``<family>_nearest``, which the training of the main grid takes; a file without the
    key holds none).  Known answers (:func:`main_grid_pilot`): the cap (10, 100) of the fallback
    extension, or none and the next-best setting (1, 1000); the 5 % cap and both budget families
    (1, 10); LIN the factor 1; the path arm and the capacity control belong to no family of the
    choice.  Every entry changed in the file is named, with what is stored and what the rule
    gives, and the pilot is not consistent."""
    cfg = syn_cfg(pilot=PilotCfg(seed=100, steps=10))
    Synthetic(tmp_path, cfg, planted_truth()).put_json(RunPaths.make(tmp_path, "syn").pilot_choice_json,
                                                       main_grid_pilot(world, **entries))
    c = collect._Collector(cfg, tmp_path)
    got = c.pilot()
    rec = got["recomputed"]
    assert got["experiment"] == "syn"
    assert sorted(rec) == sorted(set(gates.PILOT_FAMILIES) - ({"budget"} if world == "nowhere" else set()))
    if world == "holds":
        assert setting_of(rec["cap"]["chosen"]) == (10.0, 100.0) and rec["cap"]["nearest"] is None
        assert (rec["cap"]["at_edge"], rec["cap"]["eligible"], rec["cap"]["outside_grid"]) == (True, 2, [])
    else:
        assert setting_of(rec["cap"]["chosen"]) is None and setting_of(rec["cap"]["nearest"]) == (1.0, 1000.0)
        assert (rec["cap"]["nearest_at_edge"], rec["cap"]["eligible"], rec["cap"]["outside_grid"]) == (True, 0, [])
    for family in set(rec) - {"cap", "linear"}:
        assert setting_of(rec[family]["chosen"]) == (1.0, 10.0), family
        assert (rec[family]["final"], rec[family]["at_edge"], rec[family]["eligible"]) == (True, False, 9), family
    assert setting_of(rec["linear"]["chosen"]) == (1.0, None) and rec["linear"]["eligible"] == 3
    assert all(choice["final"] is True for choice in rec.values())
    if problem is None:
        assert (got["consistent"], c.problems) == (True, [])
    else:
        assert (got["consistent"], c.problems) == (False, [f"Pilot: {problem}"])


def test_a_pilot_entry_without_arms_of_its_family_is_named(tmp_path):
    """An entry of ``pilot_choice.json`` whose family has no arm in the file cannot be
    recomputed: named, and the pilot is not consistent; a family without arms and without an
    entry (a design without the 5 % pair) is left out without a problem."""
    cfg = syn_cfg(pilot=PilotCfg(seed=100, steps=10))
    syn = Synthetic(tmp_path, cfg, planted_truth())
    doc = main_grid_pilot()
    doc["arms"] = [a for a in doc["arms"] if a["family"] != "alt_budget"]
    syn.put_json(RunPaths.make(tmp_path, "syn").pilot_choice_json, doc)
    c = collect._Collector(cfg, tmp_path)
    got = c.pilot()
    assert "alt_budget" not in got["recomputed"] and got["consistent"] is False
    assert c.problems == ["Pilot: runs/syn/pilot_choice.json hält alt_budget, aber keinen Arm der Familie alt_budget; "
                          "nicht nachgerechnet."]
    doc["alt_budget"] = None
    doc["arms"] = [a for a in doc["arms"] if a["family"] != "alt_cap"]
    doc["alt_cap"] = None
    syn.put_json(RunPaths.make(tmp_path, "syn").pilot_choice_json, doc)
    c = collect._Collector(cfg, tmp_path)
    got = c.pilot()
    assert sorted(got["recomputed"]) == ["budget", "cap", "linear"]
    assert (got["consistent"], c.problems) == (True, [])


def test_the_pilot_file_is_read_once(tmp_path, monkeypatch):
    """The calibration check and the pilot check read the same ``pilot_choice.json`` once (one
    call of ``read_json`` for it), and a file that is no JSON object is named once."""
    cal = syn_cfg("calib", seeds=(0,), only_cap=True, reference=dict(gates.TABLE7), pilot=PilotCfg(seed=100, steps=10))
    syn = Synthetic(tmp_path, cal, planted_truth())
    syn.write_run("A1", 0)
    syn.write_baselines()
    syn.write_selfcheck()
    path = RunPaths.make(tmp_path, "calib").pilot_choice_json
    syn.put(path, b"[1, 2]")
    calls = []
    real = collect._Collector.read_json

    def counting(self, p):
        calls.append(Path(p))
        return real(self, p)
    monkeypatch.setattr(collect._Collector, "read_json", counting)
    c = collect._Collector(cal, tmp_path)
    assert c.calibration_pilot()["final"] is False and c.pilot()["file"] is None
    assert calls.count(path) == 1
    assert c.problems.count("runs/calib/pilot_choice.json enthält kein JSON-Objekt; nicht verwendet.") == 1


def pin_problem(now: str, n_runs: int, n_held: int, others: list[tuple[str | None, dict]]) -> str:
    """The problem of a calibration pin that does not agree (``others``: per fingerprint held
    instead, None for none, the arms and their seeds)."""
    parts = "; ".join(f"{'keinen' if fp is None else fp[:12]}: " + ", ".join(
        f"{arm} (Seed{'s' if len(seeds) > 1 else ''} {', '.join(map(str, seeds))})" for arm, seeds in by_arm.items())
        for fp, by_arm in others)
    return (f"Die Kalibrierung, mit der das Hauptraster gestartet ist, ist nicht die, die jetzt vorliegt (Fingerabdruck "
            f"jetzt {now[:12]}; {n_held} von {n_runs} Läufen halten ihn fest, die übrigen halten {parts}): die "
            "Kalibrierung fehlt in der Messkette.")


def test_the_calibration_counts_only_if_the_main_grid_started_with_it(tmp_path):
    """Section 10: "Für die Messkette zählt der letzte Kalibrierungslauf, dessen Bericht vor dem
    ersten Trainingsschritt des Hauptrasters vorliegt; sein Fingerabdruck steht in jeder meta.json
    des Hauptrasters" (``pins``).  The chain has the calibration only if every run of the main grid
    records the fingerprint of the report there now: a report written after the start (the runs
    hold another fingerprint), a run without the key (trained before the pin) and a run that did
    not run holding another one each leave the check missing, with one problem; without a report
    nothing is compared."""
    syn = write_world(tmp_path)
    cfg = syn.cfg
    fp = pins.read_calibration_fingerprint(tmp_path, "calib")
    assert fp is not None and syn.cal_fp == fp
    every = {a.name: cfg.arm_seeds(a.name) for a in cfg.arms}
    n = sum(len(v) for v in every.values())
    res = collect.collect(cfg, tmp_path)
    assert res["problems"] == []
    assert res["bundle"]["chain"]["calibration"] == {"passed": True, "outside_factor3": False}
    assert res["tables"]["calibration_pin"] == {"experiment": "calib", "current": fp, "agrees": True,
                                                "runs": {a: {s: fp for s in seeds} for a, seeds in every.items()}}
    # the calibration redone after the main grid started
    syn.put_json(pins.calibration_report_path(tmp_path, "calib"),
                 {"experiment": "calib", "passed": True, "outside_factor3": True, "pending": []})
    new = pins.read_calibration_fingerprint(tmp_path, "calib")
    assert new not in (None, fp)
    res = collect.collect(cfg, tmp_path)
    assert "calibration" not in res["bundle"]["chain"]
    assert res["problems"] == [pin_problem(new, n, 0, [(fp, every)])]
    assert res["tables"]["calibration_pin"]["current"] == new and res["tables"]["calibration_pin"]["agrees"] is False
    # back to the report the grid started with; one run without the key
    syn.write_calibration("calib")
    meta = json.loads(syn.paths.arm_meta(1, "A2").read_text())
    del meta["calibration_sha256"]
    syn.put_json(syn.paths.arm_meta(1, "A2"), meta)
    res = collect.collect(cfg, tmp_path)
    assert "calibration" not in res["bundle"]["chain"]
    assert res["problems"] == [pin_problem(fp, n, n - 1, [(None, {"A2": [1]})])]
    assert res["tables"]["calibration_pin"]["runs"]["A2"] == {0: fp, 1: None, 2: fp}
    record(syn, syn.paths.arm_meta(1, "A2"), calibration_sha256=fp)
    assert collect.collect(cfg, tmp_path)["problems"] == []
    # a run that did not run holds the pin as well: another fingerprint there is a disagreement too
    record(syn, syn.paths.arm_meta(2, "A3"), diverged={"step": 5, "error": "loss is NaN"}, calibration_sha256="0" * 64)
    for path in (syn.paths.weights(2, "A3"), syn.paths.eval_json(2, "A3"), syn.paths.eval_npz(2, "A3")):
        path.unlink()
    res = collect.collect(cfg, tmp_path)
    assert pin_problem(fp, n, n - 1, [("0" * 64, {"A3": [2]})]) in res["problems"]
    assert "calibration" not in res["bundle"]["chain"]
    # without the report: missing, named once, nothing compared
    pins.calibration_report_path(tmp_path, "calib").unlink()
    res = collect.collect(cfg, tmp_path)
    pin = res["tables"]["calibration_pin"]
    assert (pin["current"], pin["agrees"]) == (None, None) and pin["runs"]["A3"] == {0: fp, 1: fp, 2: "0" * 64}
    assert "runs/calib/report/calibration.json fehlt: die Kalibrierung fehlt in der Messkette." in res["problems"]
    assert not any("Fingerabdruck" in p for p in res["problems"])
    # an experiment without a calibration has no pin
    other = syn_cfg(calibration=None)
    Synthetic(tmp_path / "x", other, planted_truth()).write()
    assert "calibration_sha256" not in json.loads(RunPaths.make(tmp_path / "x", "syn").arm_meta(0, "A1").read_text())
    assert collect.collect(other, tmp_path / "x")["tables"]["calibration_pin"] is None


def test_the_calibration_pin_survives_writing_the_same_report_again(tmp_path):
    """pins: the fingerprint hashes only the decisive content of ``report/calibration.json``
    (``pins.CALIBRATION_KEYS``), "so that writing the same result again (another run of
    ``dauerfeuer report``) does not change it".  A calibration report with its checks and
    values, written again with the keys in another order, another indentation, other spellings
    of the same numbers and other entries that decide nothing (pending, reported, problems, the
    pilot), keeps the calibration in the chain of the main grid that started with it; a decisive
    value changed (KN) does not."""
    cfg = syn_cfg()
    syn = Synthetic(tmp_path, cfg, planted_truth())
    path = pins.calibration_report_path(tmp_path, "calib")
    doc = {"experiment": "calib", "passed": True, "outside_factor3": False,
           "checks": {"KN": True, "KA": True, "n80": True, "cancellation": True, "cap_holds": True, "scale": True},
           "values": {"KN": 0.0062, "KA": 0.2, "n80": 322.0, "cancellation": 1.6, "cap_holds": True,
                      "KN_mean_ablation": 1.5, "KA_uniform": 2.5},
           "pending": [], "reported": {"pair_share_ratio": 0.4}, "pilot_cap_held": True}
    syn.put_json(path, doc)
    syn.write(calibration=False)
    fp = syn.cal_fp
    assert fp == pins.calibration_fingerprint(doc)
    res = collect.collect(cfg, tmp_path)
    assert (res["tables"]["calibration_pin"]["agrees"], res["problems"]) == (True, [])
    again = {k: doc[k] for k in reversed(list(doc))}
    again.update(pending=["x"], reported={"pair_share_ratio": 0.41}, problems=["y"], pilot={"chosen": None})
    text = json.dumps(again, indent=4).replace("0.0062", "6.2e-3").replace("322.0", "3.22e2")
    assert "6.2e-3" in text and "3.22e2" in text
    path.write_text(text, encoding="utf-8")
    res = collect.collect(cfg, tmp_path)
    assert res["tables"]["calibration_pin"]["current"] == fp and res["tables"]["calibration_pin"]["agrees"] is True
    assert res["bundle"]["chain"]["calibration"] == {"passed": True, "outside_factor3": False}
    assert not any("Fingerabdruck" in p for p in res["problems"])
    path.write_text(text.replace("6.2e-3", "6.3e-3"), encoding="utf-8")
    res = collect.collect(cfg, tmp_path)
    assert res["tables"]["calibration_pin"]["agrees"] is False and "calibration" not in res["bundle"]["chain"]


def test_the_chain_takes_a_calibration_that_failed_before_any_check_with_its_factor_3_unknown(tmp_path):
    """``chain["calibration"]`` of the main grid (``calibration_for_chain``) from the calibration
    report it started with: ``passed`` and ``outside_factor3`` when both are a yes or no, and also
    a failed calibration (``passed`` False) whose ``outside_factor3`` is None -- failed before any
    value was checked (``gates.failed_calibration``: its pilot delivered no setting for Arm 1, or
    the configuration has no cap arm with one seed; W3c G.1, G.2).  The chain then has the failed
    check, and the analysis names the caveat on the factor 3 as not checkable (section 7) instead
    of reading "no value outside a factor 3" (review G-F1: before, such a report either left the
    check missing or, with False, dropped that caveat).  A passed calibration without a known
    factor 3 (a passed one was checked, so it is known) and a factor 3 that is not a yes or no
    leave the check missing.  Every report here is the one the main grid started with (its runs
    record its fingerprint)."""
    cfg = syn_cfg()
    syn = write_world(tmp_path, cfg)
    path = pins.calibration_report_path(tmp_path, "calib")
    metas = [syn.paths.arm_meta(seed, spec.name) for spec in cfg.arms for seed in cfg.arm_seeds(spec.name)
             if syn.paths.arm_meta(seed, spec.name).exists()]
    for passed, outside, want in ((False, None, {"passed": False, "outside_factor3": None}),
                                  (False, True, {"passed": False, "outside_factor3": True}),
                                  (True, None, None), (False, "nein", None)):
        syn.put_json(path, {"experiment": "calib", "passed": passed, "outside_factor3": outside, "checks": {},
                            "values": {}, "pending": []})
        fp = pins.read_calibration_fingerprint(tmp_path, "calib")
        for meta in metas:
            record(syn, meta, calibration_sha256=fp)
        res = collect.collect(cfg, tmp_path)
        assert res["tables"]["calibration_pin"]["agrees"] is True, (passed, outside)
        assert res["bundle"]["chain"].get("calibration") == want, (passed, outside)
        if want is not None:
            assert not any("Kalibrierung" in p for p in res["problems"]), (passed, outside)


def test_the_5_percent_budget_arm_is_held_to_the_evaluation_rates_of_its_own_cap_arm(tmp_path):
    """The parity on the evaluation documents (``active_ratio_eval``, section 6, Messkette) of
    A2c5 is taken against A1c5, that of A2 and A2dense against A1.  The planted world gives A1
    and A1c5 the same summed offset-0 rates, so here A1c5's filler neurons (0.01, below every
    threshold of "dicht") fire more, raising its summed rate on each side and seed by a quarter.
    Known answer: A2c5's ratio is the planted one divided by 1.25; every other number of the
    parity, and A1c5's dense credit, stay as they were."""
    syn = write_world(tmp_path)
    base = collect.collect(syn.cfg, tmp_path)

    def more(arrays):
        for side in collect.SIDES:
            rate = arrays[f"rate_{side}"].astype(np.float64)
            filler = rate[0] < 0.05
            rate[0][filler] += 0.25 * rate[0].sum() / filler.sum()
            assert rate[0][filler].max() < min(syn.cfg.eval.dense_thresholds)
            arrays[f"rate_{side}"] = rate.astype(np.float32)
    for seed in syn.cfg.arm_seeds("A1c5"):
        record(syn, syn.paths.eval_json(seed, "A1c5"),
               npz_sha256=rewrite_npz(syn, syn.paths.eval_npz(seed, "A1c5"), more))
    got = collect.collect(syn.cfg, tmp_path)
    b0, b1 = base["bundle"]["chain"]["budget"], got["bundle"]["chain"]["budget"]
    np.testing.assert_allclose(b1["A2c5"]["active_ratio_eval"],
                               np.asarray(syn.truth["chain"]["budget"]["A2c5"]["active_ratio_eval"]) / 1.25, rtol=1e-6)
    for arm, keys in (("A2c5", ("active_ratio_stream", "head_ratio_max")),
                      ("A2", ("active_ratio_stream", "head_ratio_max", "active_ratio_eval")),
                      ("A2dense", ("active_ratio_stream", "head_ratio_max", "active_ratio_eval"))):
        for k in keys:
            np.testing.assert_array_equal(b1[arm][k], b0[arm][k], err_msg=f"{arm}.{k}")
    np.testing.assert_array_equal(got["bundle"]["chain"]["cap"]["A1c5"]["dense_credit"],
                                  base["bundle"]["chain"]["cap"]["A1c5"]["dense_credit"])


def test_block_and_neighbours_by_hand(tmp_path):
    """Section 6, Nachbarn, "Berichtet für Block und Nachbarn", with numbers that differ by draw,
    head and stage and are computed by hand (``_block_neighbor_table`` on one seed of the budget
    arm: two query heads, four neighbour draws, KA(A2) = 2, KN(A2) = 0.5).  Per draw j the sums
    run over its covered heads V_j and are divided by the two heads; a ratio residual / removal
    counts only where the removal lies above the floor (0.1 % of KA(A2), of KN(A2)).  Draw 0
    covers both heads, draw 1 head 0, draw 2 head 1, draw 3 none; both heads read a dense block,
    so the valid heads (``nb_valid_head``) are the covered ones and draw 3 has none: E4 never
    counts draw 3 (its sums over an empty V_j are 0), so it enters no spread, and the seed counts
    it (``n_uncovered_draws`` 1 of ``n_draws`` 4; W3c G.3: it used to enter the damages as 0, with
    n = 4).  An uncovered head carries 9, which must not count.  The residual of draw j at stage
    k is its removal times f_j m_k (f = 0.5, 0.2, 0.45, 0.9; m = 1, 0.9, 0.8, 0.7, 0.6 for mean to
    r8); the dense blocks remove 0.3 and 0.1 and keep 0.3 d_k and 0.02 (d = 0.7, 0.6, 0.5, 0.4,
    0.3).  The distance R² (W3c G.4) of the blocks dd and ss, block and neighbours over the same
    heads of V_j (both finite): dd draw 0 both heads (block 0.25, neighbours 0.2), draw 1 head 0
    (0.4, 0.2; its finite 0.9 at the uncovered head 1 must not count), draw 2 none (the
    neighbours' head 1 has no value): medians 0.325 and 0.2 over n = 2, one draw left out; ss
    (block head 1 unknown) draw 0 head 0 (0.6, 0.5), draws 1 and 2 none: 0.6 and 0.5 over n = 1,
    two left out."""
    cfg = syn_cfg()
    c = collect._Collector(cfg, tmp_path)
    f, m, d = [0.5, 0.2, 0.45, 0.9], [1.0, 1.0, 0.9, 0.8, 0.7, 0.6], [1.0, 0.7, 0.6, 0.5, 0.4, 0.3]
    removal = np.array([[0.4, 0.2], [0.5, 9.0], [9.0, 0.8], [9.0, 9.0]])
    head = np.stack([removal * (1.0 if k == 0 else np.array(f)[:, None] * m[k]) for k in range(6)], axis=1)
    dense = np.array([[0.3 * (1.0 if k == 0 else d[k]), 0.1 if k == 0 else 0.02] for k in range(6)])
    kn_draws = np.array([[0.1, 0.05, 0.04, 0.03, 0.02, 0.01], [np.nan] * 6, [0.3, 0.06, 0.03, 0.03, 0.03, 0.03]])
    nan = np.nan
    r2 = {"names": ["dd", "ss"], "block": np.array([[0.4, 0.1], [0.6, nan]]),
          "draws": np.array([[[0.3, 0.1], [0.5, 0.7]], [[0.2, 0.9], [nan, nan]], [[nan, nan], [nan, 0.9]]])}
    covered = np.array([[True, True], [True, False], [False, True], [False, False]])
    dec = {"blocks": {"primary": {"kl_stage": {"KA": np.full((7, 4), 2.0)}, "n_dense": np.array([3, 1])}},
           "neighbors": {"ka_damage": np.zeros((4, 6)), "ka_damage_head": head, "covered": covered,
                         "ka_dense_head": dense},
           "descriptive": {"kn_intact": 0.5, "kn_block": np.array([0.2, 0.1, 0.08, 0.06, 0.04, 0.02]),
                           "kn_draws": kn_draws, "kn_reason": None, "valid": covered.copy(), "r2": r2,
                           "r2_reason": None}}
    c.runs[("A2", 0)] = collect._Run(seed=0, arm="A2", meta={}, ev={}, eval_npz_sha256="0" * 64, readings={}, dec=dec)
    tab = c._block_neighbor_table({})
    assert tab["reference"] == {"KA": 2.0, "KN": 0.5, "floor": {"KA": 0.002, "KN": 0.0005}, "seeds": [0]}
    row = tab["seeds"][0]
    assert (row["status"], row["n_draws"], row["n_uncovered_draws"], row["KA_reason"], row["KN_reason"],
            row["r2_reason"]) == ("known", 4, 1, None, None, None)
    assert tab["seeds"][1]["status"] == tab["seeds"][2]["status"] == "unknown"

    def spread(median, low, high, n):
        return {"median": pytest.approx(median, rel=1e-12, abs=1e-15), "min": pytest.approx(low, abs=1e-15),
                "max": pytest.approx(high, rel=1e-12), "n": n}
    ka = row["KA"]
    # draws 0, 1, 2, sums over V_j / 2 heads: removal 0.3, 0.25, 0.4; at mean 0.15, 0.05, 0.18; at r8 0.6 of that;
    # as shares of KA(A2) = 2
    assert ka["neighbors"]["none"] == spread(0.15, 0.125, 0.2, 3)
    assert ka["neighbors"]["mean"] == spread(0.075, 0.025, 0.09, 3)
    assert ka["neighbors"]["r8"] == spread(0.045, 0.015, 0.054, 3)
    assert ka["neighbors_ratio"]["mean"] == spread(0.45, 0.2, 0.5, 3)
    assert ka["neighbors_ratio"]["r1"] == spread(0.405, 0.18, 0.45, 3)
    assert ka["neighbors_ratio"]["r8"] == spread(0.27, 0.12, 0.3, 3)
    # the dense blocks in the same heads, sums / 2 heads: removal 0.2, 0.15, 0.05; at mean 0.115, 0.105, 0.01
    assert ka["block"]["none"] == spread(0.075, 0.025, 0.1, 3)
    assert ka["block"]["mean"] == spread(0.0525, 0.005, 0.0575, 3)
    assert ka["block_ratio"]["mean"] == spread(0.575, 0.2, 0.7, 3)
    assert ka["block_ratio"]["r8"] == spread(0.275, 0.2, 0.3, 3)
    assert set(ka["neighbors_ratio"]) == set(ka["block_ratio"]) == {"mean", "r1", "r2", "r4", "r8"}
    kn = row["KN"]
    assert (kn["n_draws_logits"], kn["n_fully_matched"]) == (3, 2)
    assert kn["block"] == pytest.approx({"none": 0.4, "mean": 0.2, "r1": 0.16, "r2": 0.12, "r4": 0.08, "r8": 0.04},
                                        rel=1e-12)
    assert kn["block_ratio"] == pytest.approx({"mean": 0.5, "r1": 0.4, "r2": 0.3, "r4": 0.2, "r8": 0.1}, rel=1e-12)
    assert kn["neighbors"]["none"] == spread(0.4, 0.2, 0.6, 2)
    assert kn["neighbors"]["mean"] == spread(0.11, 0.1, 0.12, 2)
    assert kn["neighbors_ratio"]["mean"] == spread(0.35, 0.2, 0.5, 2)
    assert kn["neighbors_ratio"]["r1"] == spread(0.25, 0.1, 0.4, 2)
    assert row["r2_dist"] == {"blocks": {"dd": pytest.approx(0.325, rel=1e-12), "ss": pytest.approx(0.6, rel=1e-12)},
                              "neighbors": {"dd": pytest.approx(0.2, rel=1e-12), "ss": pytest.approx(0.5, rel=1e-12)},
                              "n": {"dd": 2, "ss": 1}, "n_left_out": {"dd": 1, "ss": 2}}


def uncovered_table(tmp_path) -> dict:
    """``_block_neighbor_table`` on three seeds of the budget arm with draws that cover no query
    head (two query heads, both reading a dense block, so the valid heads are the covered ones;
    KA(A2) = 2, KN(A2) = 0.5; residual half the removal at every stage):

        seed 0   three draws; draws 0 and 2 cover no head (their damages, 5 per head, do not
                 count), draw 1 head 0 (removal 0.6, the dense blocks 0.2 there); the next-token
                 KL of the first two draws: draw 0 (uncovered, though marked as fully matched)
                 0.4, draw 1 0.1 (half kept); distance R² of the block dd 0.5 and 0.3 per head,
                 of the draws 0.2 and 0.4 (draw 0), 0.1 and 0.8 (draw 1)
        seed 1   two draws, neither covers a head
        seed 2   two draws, which heads they cover is not known (``covered`` and ``valid`` None)"""
    cfg = syn_cfg()
    c = collect._Collector(cfg, tmp_path)
    stage = np.array([1.0, 0.5, 0.5, 0.5, 0.5, 0.5])

    def dec(covered, removal, kn_draws, r2):
        removal = np.asarray(removal, dtype=np.float64)
        return {"blocks": {"primary": {"kl_stage": {"KA": np.full((7, 4), 2.0)}, "n_dense": np.array([3, 1])}},
                "neighbors": {"ka_damage": np.zeros((removal.shape[0], 6)),
                              "ka_damage_head": removal[:, None, :] * stage[None, :, None],
                              "covered": None if covered is None else np.array(covered),
                              "ka_dense_head": np.array([[0.2, 0.4]]) * stage[:, None]},
                "descriptive": {"kn_intact": 0.5, "kn_block": 0.2 * stage, "kn_draws": np.asarray(kn_draws),
                                "kn_reason": None, "valid": None if covered is None else np.array(covered), "r2": r2,
                                "r2_reason": None}}
    r2 = {"names": ["dd"], "block": np.array([[0.5, 0.3]]), "draws": np.array([[[0.2, 0.4]], [[0.1, 0.8]]])}
    decs = {0: dec([[False, False], [True, False], [False, False]], [[5.0, 5.0], [0.6, 7.0], [5.0, 5.0]],
                   [0.4 * stage, 0.1 * stage], r2),
            1: dec([[False, False], [False, False]], [[5.0, 5.0], [5.0, 5.0]], [0.4 * stage], r2),
            2: dec(None, [[0.6, 0.2], [0.4, 0.4]], [0.1 * stage], r2)}
    for seed, d in decs.items():
        c.runs[("A2", seed)] = collect._Run(seed=seed, arm="A2", meta={}, ev={}, eval_npz_sha256="0" * 64,
                                            readings={}, dec=d)
    return c._block_neighbor_table({})


def test_block_and_neighbours_leave_out_draws_without_a_covered_head(tmp_path):
    """W3c G.3 (section 6, Nachbarn: compared per draw over its covered heads; E4 never counts a
    draw without one): such a draw enters no spread of its seed, and the seed counts it next to
    ``n``; a seed none of whose draws covers a head is unknown with that reason.  Known answers of
    :func:`uncovered_table`: seed 0 has draw 1 alone (KA: removal 0.6 / 2 heads = 0.3, share 0.15,
    residual share 0.075, ratio 0.5; the dense blocks 0.2 / 2 = 0.1, share 0.05, residual 0.025;
    KN: draw 1 alone, share 0.2 and ratio 0.5, the uncovered draw 0 not, one fully matched draw;
    distance R² of dd over the same heads: draw 1 head 0, block 0.5, neighbours 0.1, draw 0 left
    out); seed 1 unknown; seed 2 knows no covered heads: its attention part and its distance R²
    unknown with the reason, its next-token part as read, its uncovered draws unknown (None)."""
    tab = uncovered_table(tmp_path)

    def single(x):
        return {"median": pytest.approx(x, rel=1e-12), "min": pytest.approx(x, rel=1e-12),
                "max": pytest.approx(x, rel=1e-12), "n": 1}
    row = tab["seeds"][0]
    assert (row["status"], row["n_draws"], row["n_uncovered_draws"]) == ("known", 3, 2)
    ka = row["KA"]
    assert ka["neighbors"]["none"] == single(0.15) and ka["neighbors"]["r8"] == single(0.075)
    assert ka["block"]["none"] == single(0.05) and ka["block"]["mean"] == single(0.025)
    assert ka["neighbors_ratio"]["mean"] == single(0.5) and ka["block_ratio"]["r8"] == single(0.5)
    kn = row["KN"]
    assert (kn["n_draws_logits"], kn["n_fully_matched"]) == (2, 1)
    assert kn["neighbors"]["none"] == single(0.2) and kn["neighbors_ratio"]["mean"] == single(0.5)
    assert row["r2_dist"] == {"blocks": {"dd": pytest.approx(0.5)}, "neighbors": {"dd": pytest.approx(0.1)},
                              "n": {"dd": 1}, "n_left_out": {"dd": 1}}
    assert tab["seeds"][1] == {"status": "unknown", "reason": collect.NB_UNCOVERED_REASON, "n_draws": 2,
                               "n_uncovered_draws": 2}
    assert collect.NB_UNCOVERED_REASON == ("in keiner Nachbarziehung des Seeds ist ein Query-Head gedeckt, der einen "
                                           "dichten Block liest; E4 zählt keine solche Ziehung")
    row = tab["seeds"][2]
    assert (row["status"], row["n_draws"], row["n_uncovered_draws"]) == ("known", 2, None)
    assert (row["KA"], row["KA_reason"], row["r2_dist"], row["r2_reason"]) == (
        None, collect.NB_COVERED_MISSING, None, collect.NB_COVERED_MISSING)
    assert row["KN"]["neighbors"]["none"] == single(0.2) and row["KN"]["n_fully_matched"] == 1


def densefree_table(tmp_path, has_block_q, matched_q, head, dense) -> dict:
    """``_block_neighbor_table`` on seed 0 of the budget arm with four query heads, each reading
    its own key head, no dense key block; ``has_block_q`` ``[4]``: the heads with a dense query
    block; ``matched_q`` ``[4 draws, 4]``: the blocks that found a neighbour set in the draw.
    Coverage as the decomposition gives it (``decompose._head_coverage``: ``nb_covered_head``
    and ``nb_valid_head``); ``head`` ``[4, 6, 4]`` the attention damages of the draws per stage
    and head, ``dense`` ``[6, 4]`` those of the dense blocks; KA(A2) = 1, KN(A2) = 0.5."""
    from dauerfeuer import decompose

    has_block = {"q": np.array(has_block_q), "k": np.zeros(4, bool)}
    matched = {"q": np.array(matched_q), "k": np.zeros((4, 4), bool)}
    covered, valid = decompose._head_coverage(matched, has_block, [0, 1, 2, 3])
    c = collect._Collector(syn_cfg(), tmp_path)
    dec = {"blocks": {"primary": {"kl_stage": {"KA": np.full((7, 4), 1.0)},
                                  "n_dense": np.array([int(np.sum(has_block_q)), 0])}},
           "neighbors": {"ka_damage": np.zeros((4, 6)), "ka_damage_head": np.asarray(head, dtype=np.float64),
                         "covered": covered, "ka_dense_head": np.asarray(dense, dtype=np.float64)},
           "descriptive": {"kn_intact": 0.5, "kn_block": np.full(6, 0.1), "kn_draws": None,
                           "kn_reason": "Felder fehlen", "valid": valid, "r2": None, "r2_reason": "Felder fehlen"}}
    c.runs[("A2", 0)] = collect._Run(seed=0, arm="A2", meta={}, ev={}, eval_npz_sha256="0" * 64, readings={}, dec=dec)
    return c._block_neighbor_table({})


def test_block_and_neighbours_leave_out_draws_whose_covered_heads_read_no_dense_block(tmp_path):
    """W3e B.2 (review of W3c G.3; section 6: "ein Head ohne dichten Block ist immer gedeckt"):
    a draw without a valid head -- one that is covered and reads a dense block,
    ``nb_valid_head[j].any()`` false -- enters no spread and is counted as uncovered, although
    its covered heads ``V_j`` are not empty.  Dense query blocks in heads 0 and 1, none in heads 2
    and 3: draws 0 and 1 find a set for both blocks (every head covered, heads 0 and 1 valid);
    in draws 2 and 3 no block finds one, so heads 0 and 1 are uncovered (their 9 must not count)
    and ``V_j`` = {2, 3}, where nothing is replaced (damage 0): E4 never counts them (removal 0,
    below the floor).  W3c G.3 left out only a draw with ``V_j`` empty, so draws 2 and 3 entered
    every spread with 0 for the neighbours and for the block over the same heads (``n`` 4,
    ``n_uncovered_draws`` 0).  Known answers (KA(A2) = 1, sums over ``V_j`` / 4 heads; the
    reviewer's world): the neighbours remove 0.4 and 0.6 per head in draws 0 and 1 (0.3 and 0.5 at
    mean, 0.05 and 0.1 at r8): 0.2 and 0.3, median 0.25 [0.2; 0.3]; at mean 0.15 and 0.25, median
    0.2; residual / removal at mean 0.75 and 5 / 6; the dense blocks 0.5 per head (0.4 at mean,
    0.05 at r8): 0.25 in both draws, 0.2 at mean, ratio 0.8 -- each over n = 2, two draws
    uncovered."""
    head = np.zeros((4, 6, 4))
    head[0, :, :2] = np.array([0.4, 0.3, 0.2, 0.15, 0.1, 0.05])[:, None]
    head[1, :, :2] = np.array([0.6, 0.5, 0.4, 0.3, 0.2, 0.1])[:, None]
    head[2:, :, :2] = 9.0
    dense = np.zeros((6, 4))
    dense[:, :2] = np.array([0.5, 0.4, 0.3, 0.2, 0.1, 0.05])[:, None]
    matched = [[True, True, False, False], [True, True, False, False], [False] * 4, [False] * 4]
    row = densefree_table(tmp_path, [True, True, False, False], matched, head, dense)["seeds"][0]
    assert (row["status"], row["n_draws"], row["n_uncovered_draws"], row["KA_reason"]) == ("known", 4, 2, None)

    def spread(median, low, high, n):
        return {"median": pytest.approx(median, rel=1e-12), "min": pytest.approx(low, rel=1e-12),
                "max": pytest.approx(high, rel=1e-12), "n": n}
    ka = row["KA"]
    assert ka["neighbors"]["none"] == spread(0.25, 0.2, 0.3, 2)
    assert ka["neighbors"]["mean"] == spread(0.2, 0.15, 0.25, 2)
    assert ka["neighbors"]["r8"] == spread(0.0375, 0.025, 0.05, 2)
    assert ka["neighbors_ratio"]["mean"] == spread((0.75 + 5 / 6) / 2, 0.75, 5 / 6, 2)
    assert ka["block"]["none"] == spread(0.25, 0.25, 0.25, 2)
    assert ka["block"]["mean"] == spread(0.2, 0.2, 0.2, 2)
    assert ka["block_ratio"]["mean"] == spread(0.8, 0.8, 0.8, 2)
    assert ka["block_ratio"]["r8"] == spread(0.1, 0.1, 0.1, 2)


def test_block_and_neighbours_of_a_seed_whose_dense_block_never_finds_a_set_are_unknown(tmp_path):
    """W3e B.2: one dense query block (head 0) that finds a neighbour set in no draw, heads 1 to 3
    reading no dense block: every draw covers heads 1 to 3 (``V_j`` never empty) but has no valid
    head, so E4 counts none and the seed is unknown with :data:`collect.NB_UNCOVERED_REASON`, all
    four draws uncovered -- not a spread of zeros over four draws (the reviewer's world; W3c G.3
    gave the block 0 [0; 0] and the neighbours 0 [0; 0] with n = 4)."""
    dense = np.zeros((6, 4))
    dense[:, 0] = [0.5, 0.4, 0.3, 0.2, 0.1, 0.05]
    tab = densefree_table(tmp_path, [True, False, False, False], [[False] * 4] * 4, np.zeros((4, 6, 4)), dense)
    assert tab["seeds"][0] == {"status": "unknown", "reason": collect.NB_UNCOVERED_REASON, "n_draws": 4,
                               "n_uncovered_draws": 4}


def _spread_of(values) -> dict:
    v = np.asarray(values, dtype=np.float64)
    return {"median": float(np.median(v)), "min": float(v.min()), "max": float(v.max()), "n": int(v.size)}


def assert_spread(got: dict, want: dict, where: str, rel: float = 1e-5) -> None:
    assert got["n"] == want["n"], f"{where}: n {got['n']} != {want['n']}"
    for k in ("median", "min", "max"):
        assert got[k] == pytest.approx(want[k], rel=rel), f"{where}.{k}"


def test_block_and_neighbours_are_described_per_seed(planted):
    """Section 6, Nachbarn: "Berichtet für Block und Nachbarn: Entfernungsschaden, Restschaden je
    Stufe und der Anteil der Varianz des Logit-Beitrags, den der relative Abstand erklärt"
    (descriptive; ``tables["block_neighbors"]``).  Known answers of the planted world: per draw
    the attention KL over its covered query heads as E4 measures it -- the neighbours' damage
    ``HEAD_NB`` times the layer value per head, so 1.0 times the layer value with both heads
    covered and 1.4 / 2 with head 0 alone uncovered (draws 1, 5, 9, ...); the dense blocks'
    ``HEAD_DENSE``, so 1.0 and 1.3 / 2 -- as shares of KA(A2), and residual over removal (the
    planted neighbour residual 0.8; for the block the planted stage over the removal); the
    next-token KL of the draws ``KN_NB_STEP (j + 1) KN_NB_RESIDUAL`` over the fully matched
    among the first ten (eight draws); the distance R² of ``R2_BLOCK``, block and neighbours over
    the same heads of each draw."""
    syn, res = planted
    truth = syn.truth
    tab = res["tables"]["block_neighbors"]
    stages = endpoints.STAGES[1:]
    ka = np.asarray(truth["blocks"]["A2"]["primary"]["kl_stage"]["KA"])
    kn = np.asarray(truth["blocks"]["A2"]["primary"]["kl_stage"]["KN"])
    ka_ref = float(np.mean([ka[i, 0].mean() for i in range(3)]))
    kn_ref = float(np.mean([kn[i, 0].mean() for i in range(3)]))
    ref = tab["reference"]
    assert ref["KA"] == pytest.approx(ka_ref, rel=1e-6) and ref["KN"] == pytest.approx(kn_ref, rel=1e-6)
    assert ref["floor"] == pytest.approx({"KA": 1e-3 * ka_ref, "KN": 1e-3 * kn_ref}, rel=1e-6)
    assert ref["seeds"] == [0, 1, 2] and sorted(tab["seeds"]) == [0, 1, 2]
    nb_damage = np.asarray(truth["neighbors"]["ka_damage"])                      # [S, draws, 6]
    for i in range(3):
        row = tab["seeds"][i]
        assert (row["status"], row["reason"], row["n_draws"]) == ("known", None, T.N_DRAWS)
        factor_nb = np.where(np.arange(T.N_DRAWS) % 4 == 1, 1.4 / 2, 1.0)
        factor_blk = np.where(np.arange(T.N_DRAWS) % 4 == 1, 1.3 / 2, 1.0)
        layer = [float((ka[i, k + 1] - ka[i, 0]).mean()) for k in range(6)]
        for k, st in enumerate(stages):
            assert_spread(row["KA"]["neighbors"][st], _spread_of(nb_damage[i, :, k] * factor_nb / ka_ref), f"KA nb {st}")
            assert_spread(row["KA"]["block"][st], _spread_of(layer[k] * factor_blk / ka_ref), f"KA block {st}")
            if k:
                assert_spread(row["KA"]["neighbors_ratio"][st], _spread_of(np.full(T.N_DRAWS, 0.8)), f"KA nb ratio {st}")
                assert_spread(row["KA"]["block_ratio"][st], _spread_of(np.full(T.N_DRAWS, layer[k] / layer[0])),
                              f"KA block ratio {st}")
        assert set(row["KA"]["neighbors_ratio"]) == set(stages[1:])
        # next-token KL: the block (all dense blocks replaced) one value per stage; the draws 0, 1, 2, 4, 5, 6, 8, 9
        kn_layer = [float((kn[i, k + 1] - kn[i, 0]).mean()) for k in range(6)]
        counted = np.array([0, 1, 2, 4, 5, 6, 8, 9])
        assert (row["KN"]["n_draws_logits"], row["KN"]["n_fully_matched"]) == (10, 8)
        for k, st in enumerate(stages):
            assert row["KN"]["block"][st] == pytest.approx(kn_layer[k] / kn_ref, rel=1e-4)
            assert_spread(row["KN"]["neighbors"][st], _spread_of(KN_NB_STEP * (counted + 1) * KN_NB_RESIDUAL[k] / kn_ref),
                          f"KN nb {st}", rel=1e-3)
            if k:
                assert row["KN"]["block_ratio"][st] == pytest.approx(kn_layer[k] / kn_layer[0], rel=1e-4)
                assert_spread(row["KN"]["neighbors_ratio"][st], _spread_of(np.full(8, KN_NB_RESIDUAL[k])),
                              f"KN nb ratio {st}", rel=1e-3)
        assert row["KN"]["neighbors"]["none"]["median"] == pytest.approx(KN_NB_STEP * 5.5 / kn_ref, rel=1e-3)
        # distance R², block and neighbours over the same heads per draw (the first ten; W3c G.4): dd, ds, sd both
        # heads, draws 1, 5, 9 head 1 alone -- block 0.21 + 0.1 b seven times and 0.22 + 0.1 b three times, the
        # neighbours half of that plus 0.001 j: medians 0.21 + 0.1 b and 0.111 + 0.05 b; ss (block head 1 unknown)
        # head 0 alone, draws 1, 5, 9 left out (head 0 uncovered): block 0.5, neighbours 0.25 + 0.001 j over
        # j = 0, 2, 3, 4, 6, 7, 8, median 0.254 (over every head with a value it was 0.261)
        assert row["r2_dist"]["blocks"] == pytest.approx({"dd": 0.21, "ds": 0.31, "sd": 0.41, "ss": 0.5}, rel=1e-12)
        assert row["r2_dist"]["neighbors"] == pytest.approx({"dd": 0.111, "ds": 0.161, "sd": 0.211, "ss": 0.254},
                                                            rel=1e-12)
        assert row["r2_dist"]["n"] == {"dd": 10, "ds": 10, "sd": 10, "ss": 7}
        assert row["r2_dist"]["n_left_out"] == {"dd": 0, "ds": 0, "sd": 0, "ss": 3}
        # every draw covers head 1: none is left out of the damages
        assert row["n_uncovered_draws"] == 0
        assert (row["KA_reason"], row["KN_reason"], row["r2_reason"]) == (None, None, None)


@pytest.mark.parametrize("change, kn_reason, r2_reason, problem", [
    ("drop", "Felder der Nachbarziehungen für die Next-Token-KL fehlen", "Felder des Abstands-R² fehlen",
     "A2, Seed 2: der Zerlegung fehlen die Felder nb_kl_next_doc, nb_blk_r2_dist; Block und Nachbarn sind dort nicht "
     "beschrieben (bleiben unbekannt)."),
    ("misshapen", "Felder der Nachbarziehungen für die Next-Token-KL nicht in der geplanten Form",
     "Felder des Abstands-R² nicht in der geplanten Form",
     "A2, Seed 2: nb_kl_next_doc und nb_fully_matched der Zerlegung haben nicht die geplante Form; die Next-Token-KL "
     "der Nachbarn bleibt unbekannt."),
])
def test_block_and_neighbours_without_their_arrays_are_unknown(tmp_path, change, kn_reason, r2_reason, problem):
    """A decomposition without the descriptive arrays, or with them in another form, leaves that
    part of the seed unknown with the reason, never a number, and names it once; the other seeds
    and the attention part stay."""
    syn = write_world(tmp_path)
    base = collect.collect(syn.cfg, tmp_path)["tables"]["block_neighbors"]

    def edit(arrays):
        if change == "drop":
            del arrays["nb_kl_next_doc"], arrays["nb_blk_r2_dist"]
        else:
            arrays["nb_fully_matched"] = arrays["nb_fully_matched"].astype(np.int8)
            arrays["blk_r2_dist"] = arrays["blk_r2_dist"][:, :1]
    record(syn, syn.paths.decompose_json(2, "A2"), npz_sha256=rewrite_npz(syn, syn.paths.decompose_npz(2, "A2"), edit))
    res = collect.collect(syn.cfg, tmp_path)
    assert problem in res["problems"]
    assert sum("Block und Nachbarn" in p or "geplante Form" in p for p in res["problems"]) == (1 if change == "drop" else 2)
    row = res["tables"]["block_neighbors"]["seeds"][2]
    assert row["status"] == "known" and row["KA"] == base["seeds"][2]["KA"]
    assert (row["KN"], row["KN_reason"], row["r2_dist"], row["r2_reason"]) == (None, kn_reason, None, r2_reason)
    assert res["tables"]["block_neighbors"]["seeds"][0] == base["seeds"][0]


# what stays unknown without nb_valid_head, as the problem names it (review of wave 3e, B-3: not "Block und Nachbarn
# sind dort nicht beschrieben", since the next-token KL and the distance R² stay)
NB_VALID_UNKNOWN = ("in Block und Nachbarn bleiben damit der Teil KA und die Zahl der Nachbarziehungen ohne gedeckten "
                    "Query-Head, der einen dichten Block liest, unbekannt (Next-Token-KL und Abstands-R² brauchen es "
                    "nicht).")


@pytest.mark.parametrize("change, problem", [
    ("drop", f"A2, Seed 2: der Zerlegung fehlt das Feld nb_valid_head; {NB_VALID_UNKNOWN}"),
    ("int", f"A2, Seed 2: nb_valid_head der Zerlegung hat nicht die geplante Form [40, 2] (bool); {NB_VALID_UNKNOWN}"),
    ("narrow", f"A2, Seed 2: nb_valid_head der Zerlegung hat nicht die geplante Form [40, 2] (bool); {NB_VALID_UNKNOWN}"),
])
def test_block_and_neighbours_without_the_valid_heads_are_unknown(tmp_path, change, problem):
    """W3e B.2 (as W3c G.4 for ``nb_covered_head``): without ``nb_valid_head`` in the planned form
    ``[n_draws, Hq]`` bool it is unknown which draws are covered, so the attention part of the
    seed and its number of uncovered draws are unknown with the reason
    (:data:`collect.NB_VALID_MISSING`), never a number over every draw, and the decomposition's
    problem is named once; the next-token part (a fully matched draw is covered) and the distance
    R² (over the covered heads) stay as they were, and so do the other seeds.  The problem names
    just what stays unknown (review of wave 3e, B-3; it used to say that block and neighbours are
    not described there)."""
    syn = write_world(tmp_path)
    base = collect.collect(syn.cfg, tmp_path)["tables"]["block_neighbors"]
    assert base["seeds"][2]["n_uncovered_draws"] == 0 and base["seeds"][2]["KA"] is not None

    def edit(arrays):
        if change == "drop":
            del arrays["nb_valid_head"]
        elif change == "int":
            arrays["nb_valid_head"] = arrays["nb_valid_head"].astype(np.int8)
        else:
            arrays["nb_valid_head"] = arrays["nb_valid_head"][:, :1]
    record(syn, syn.paths.decompose_json(2, "A2"), npz_sha256=rewrite_npz(syn, syn.paths.decompose_npz(2, "A2"), edit))
    res = collect.collect(syn.cfg, tmp_path)
    assert res["problems"].count(problem) == 1
    assert sum("nb_valid_head" in p for p in res["problems"]) == 1
    tab = res["tables"]["block_neighbors"]
    row, was = tab["seeds"][2], base["seeds"][2]
    assert (row["status"], row["n_draws"], row["n_uncovered_draws"], row["KA"], row["KA_reason"]) == (
        "known", was["n_draws"], None, None, collect.NB_VALID_MISSING)
    assert collect.NB_VALID_MISSING == ("welche Heads in den Nachbarziehungen gedeckt sind und einen dichten Block "
                                        "lesen, fehlt (nb_valid_head)")
    assert (row["KN"], row["KN_reason"], row["r2_dist"], row["r2_reason"]) == (
        was["KN"], was["KN_reason"], was["r2_dist"], was["r2_reason"])
    assert tab["seeds"][0] == base["seeds"][0] and tab["seeds"][1] == base["seeds"][1]
    assert tab["reference"] == base["reference"]


def test_block_and_neighbours_name_a_missing_valid_head_apart_from_other_arrays(tmp_path):
    """Review of wave 3e, B-3: a decomposition without ``nb_valid_head`` and without
    ``nb_kl_next_doc`` names each once -- the next-token KL of the neighbours among the missing
    fields that leave block and neighbours undescribed, ``nb_valid_head`` with what it leaves
    unknown (the part KA, the uncovered draws) --; the next-token part is unknown for its own
    missing field, the distance R² stays."""
    syn = write_world(tmp_path)
    base = collect.collect(syn.cfg, tmp_path)["tables"]["block_neighbors"]

    def edit(arrays):
        del arrays["nb_valid_head"], arrays["nb_kl_next_doc"]
    record(syn, syn.paths.decompose_json(2, "A2"), npz_sha256=rewrite_npz(syn, syn.paths.decompose_npz(2, "A2"), edit))
    res = collect.collect(syn.cfg, tmp_path)
    named = [p for p in res["problems"] if p.startswith("A2, Seed 2: ")]
    assert named == ["A2, Seed 2: der Zerlegung fehlen die Felder nb_kl_next_doc; Block und Nachbarn sind dort nicht "
                     "beschrieben (bleiben unbekannt).",
                     f"A2, Seed 2: der Zerlegung fehlt das Feld nb_valid_head; {NB_VALID_UNKNOWN}"], named
    row, was = res["tables"]["block_neighbors"]["seeds"][2], base["seeds"][2]
    assert (row["status"], row["n_uncovered_draws"], row["KA"], row["KA_reason"]) == (
        "known", None, None, collect.NB_VALID_MISSING)
    assert (row["KN"], row["KN_reason"]) == (None, "Felder der Nachbarziehungen für die Next-Token-KL fehlen")
    assert (row["r2_dist"], row["r2_reason"]) == (was["r2_dist"], was["r2_reason"]) and was["r2_dist"] is not None


def test_block_and_neighbours_of_a_seed_without_a_dense_block_or_without_a_run(tmp_path):
    """A seed of the budget arm without a dense neuron under the primary definition has nothing
    to describe ("no_block"); a run of the budget arm that did not run is unknown with the reason,
    and the other seeds as well: without that seed the budget arm, and with it the neighbour
    control, is not in the bundle (the rule uses none of them)."""
    syn = write_world(tmp_path / "a")
    base = collect.collect(syn.cfg, tmp_path / "a")["tables"]["block_neighbors"]
    without_primary_block(syn, 1, {})
    tab = collect.collect(syn.cfg, tmp_path / "a")["tables"]["block_neighbors"]
    assert tab["seeds"][1] == {"status": "no_block", "reason": "kein dichtes Neuron unter der primären Definition"}
    assert tab["seeds"][0]["status"] == tab["seeds"][2]["status"] == "known"
    assert tab["seeds"][0]["KN"] == base["seeds"][0]["KN"] and tab["reference"]["seeds"] == [0, 1, 2]
    syn = write_world(tmp_path / "b")
    record(syn, syn.paths.arm_meta(2, "A2"), not_trained={"reason": "Quelle fehlt"})
    for path in (syn.paths.weights(2, "A2"), syn.paths.eval_json(2, "A2"), syn.paths.eval_npz(2, "A2"),
                 syn.paths.decompose_json(2, "A2"), syn.paths.decompose_npz(2, "A2")):
        path.unlink()
    tab = collect.collect(syn.cfg, tmp_path / "b")["tables"]["block_neighbors"]
    assert tab["seeds"][2] == {"status": "unknown", "reason": "Lauf des Budget-Arms unbrauchbar oder nicht gelaufen (der "
                                                              "Grund steht bei den Problemen)"}
    assert tab["seeds"][0] == tab["seeds"][1] == {"status": "unknown", "reason": collect.NB_ABSENT_REASON}
    assert tab["reference"]["seeds"] == [0, 1]


# =========================================================================== wave 3e: GPU types (W3d H)
GPU_A, GPU_B = "NVIDIA A100-SXM4-80GB", "NVIDIA H100 80GB HBM3"


def plant_gpu(syn: Synthetic, path: Path, gpu) -> None:
    """Write into the result file ``path`` the provenance ``utils.provenance`` records in a process
    on the GPU ``gpu`` (``cuda`` true and the device's name), in one without CUDA (``gpu`` None:
    ``cuda`` false, no name), one with CUDA whose name is missing (``gpu`` True), or no provenance
    at all (``gpu`` False).  Commit and time stay."""
    obj = json.loads(path.read_text())
    if gpu is False:
        obj.pop("provenance", None)
    else:
        prov = {k: v for k, v in obj["provenance"].items() if k not in ("cuda", "gpu")}
        obj["provenance"] = {**prov, "cuda": gpu is not None, **({} if gpu is None or gpu is True else {"gpu": gpu})}
    syn.put_json(path, obj)


def gpu_files(syn: Synthetic) -> dict[str, list[tuple]]:
    """The result files of the world whose GPU the collector gathers, by stage (W3d H.1): ``(arm,
    seed, path)``, arm and seed None for the baselines and the comparison."""
    p, cfg = syn.paths, syn.cfg
    out: dict[str, list[tuple]] = {"baselines": [(None, None, p.baselines_json)], "training": [], "evaluation": [],
                                   "decomposition": [], "paircheck": [], "comparison": [(None, None, p.compare_json)]}
    for spec in cfg.arms:
        for seed in cfg.arm_seeds(spec.name):
            for stage, path in (("training", p.arm_meta(seed, spec.name)), ("evaluation", p.eval_json(seed, spec.name)),
                                ("decomposition", p.decompose_json(seed, spec.name)),
                                ("paircheck", p.paircheck_json(seed, spec.name))):
                if path.exists():
                    out[stage].append((spec.name, seed, path))
    return out


def gpu_world(root, pick, cfg=None) -> tuple[Synthetic, dict]:
    """The planted world whose result files record the GPU ``pick(stage, arm, seed)`` (as
    :func:`plant_gpu`), and its files by stage (:func:`gpu_files`)."""
    syn = write_world(root, cfg)
    files = gpu_files(syn)
    for stage, items in files.items():
        for arm, seed, path in items:
            plant_gpu(syn, path, pick(stage, arm, seed))
    return syn, files


def gpu_stages(syn: Synthetic, files: dict, pick) -> dict:
    """The table ``gpus["stages"]`` the collector must give for the world of :func:`gpu_world`."""
    out = {}
    for stage, items in files.items():
        by_gpu: dict[str, list[str]] = {}
        for arm, seed, path in items:
            got = pick(stage, arm, seed)
            name = collect.GPU_UNKNOWN if got is False or got is True else collect.GPU_CPU if got is None else got
            by_gpu.setdefault(name, []).append(path.relative_to(syn.root).as_posix())
        out[stage] = {gpu: sorted(paths) for gpu, paths in sorted(by_gpu.items())}
    return out


def same_but_gpus(got: dict, want: dict) -> None:
    """Bundle, problems, pilot, calibration and every table but ``gpus`` agree: the GPU types
    change nothing else (W3d H.2)."""
    def text(x):
        return json.dumps(collect.jsonable(x), sort_keys=True)
    assert got["problems"] == want["problems"]
    for key in ("bundle", "pilot", "calibration"):
        assert text(got[key]) == text(want[key]), key
    assert set(got["tables"]) == set(want["tables"])
    for key in got["tables"]:
        if key != "gpus":
            assert text(got["tables"][key]) == text(want["tables"][key]), key


def test_gpu_of_reads_the_provenance():
    """W3d H.1: the GPU of a result file is ``provenance.gpu`` (``utils.provenance``: the name of
    the process's CUDA device), "CPU" when ``provenance.cuda`` is false, "unbekannt" when the
    file has no provenance or no GPU in it."""
    assert collect.gpu_of({"provenance": {"git": GIT, "cuda": True, "gpu": GPU_A}}) == GPU_A
    assert collect.gpu_of({"provenance": {"cuda": True, "gpu": "  NVIDIA   A100\tPCIe "}}) == "NVIDIA A100 PCIe"
    assert collect.gpu_of({"provenance": {"gpu": GPU_B}}) == GPU_B
    assert collect.gpu_of({"provenance": {"git": GIT, "cuda": False}}) == "CPU"
    assert collect.gpu_of({"provenance": {"cuda": False, "gpu": GPU_A}}) == "CPU"
    for obj in ({}, {"provenance": None}, {"provenance": "GPU"}, {"provenance": {"git": GIT}},
                {"provenance": {"cuda": True}}, {"provenance": {"cuda": True, "gpu": ""}},
                {"provenance": {"cuda": True, "gpu": 3}}, {"provenance": {"cuda": None, "gpu": None}}):
        assert collect.gpu_of(obj) == "unbekannt", obj
    assert (collect.GPU_CPU, collect.GPU_UNKNOWN) == ("CPU", "unbekannt")
    assert collect.GPU_STAGES == ("baselines", "training", "evaluation", "decomposition", "paircheck", "comparison")


def test_gpu_types_of_a_main_grid_on_one_type(tmp_path):
    """W3d H.1, known answers: every result file of the planted main grid records the same GPU:
    per stage one type with its files -- the baselines, per seed and arm the training
    (``meta.json``) and the evaluation, the decomposition of the budget arms, the pair check of
    the cap and the budget arm, and the comparison --, one type, no caveat.  Bundle, problems and
    every other table are those of the world without a GPU in its provenance; there every file is
    "unbekannt", which is no type either, so whether the caveat is triggered is unknown (section 7;
    review of wave 3e, B-1)."""
    syn, files = gpu_world(tmp_path / "a", lambda stage, arm, seed: GPU_A)
    res = collect.collect(syn.cfg, tmp_path / "a")
    gpus = res["tables"]["gpus"]
    assert gpus == {"stages": gpu_stages(syn, files, lambda stage, arm, seed: GPU_A), "types": [GPU_A],
                    "caveat": None, "not_checked": None}
    n_runs = sum(len(syn.cfg.arm_seeds(a.name)) for a in syn.cfg.arms)
    assert [len(gpus["stages"][s][GPU_A]) for s in collect.GPU_STAGES] == [1, n_runs, n_runs, 9, 6, 1]
    assert gpus["stages"]["paircheck"][GPU_A] == sorted(syn.paths.paircheck_json(s, a).relative_to(tmp_path / "a")
                                                         .as_posix() for a in ("A1", "A2") for s in (0, 1, 2))
    plain = write_world(tmp_path / "b")
    base = collect.collect(plain.cfg, tmp_path / "b")
    same_but_gpus(res, base)
    # there the provenance names no GPU: every file "unbekannt", 1 + 2 * n_runs + 9 + 6 of them in the main grid
    assert base["tables"]["gpus"] == {
        "stages": gpu_stages(plain, gpu_files(plain), lambda *_: False), "types": [], "caveat": None,
        "not_checked": ("Vorbehalt nicht prüfbar: Ob die Baselines und die Läufe des Hauptrasters alle auf einem "
                        f"GPU-Typ liefen, ist unbekannt ({1 + 2 * n_runs + 15} Ergebnisdatei(en) ohne GPU-Angabe).")}


def test_gpu_types_with_the_training_on_two_types_give_the_caveat(tmp_path):
    """W3d H.1 and H.2, known answers: the training of seed 2 (every arm) ran on a second type:
    the training stage has both types with their files, the types of the main grid are both, and
    the caveat of section 12 names them; it is not a failure of the chain, and bundle, problems and
    every other table are those of the world on one type."""
    def pick(stage, arm, seed):
        return GPU_B if stage == "training" and seed == 2 else GPU_A
    syn, files = gpu_world(tmp_path / "a", pick)
    res = collect.collect(syn.cfg, tmp_path / "a")
    gpus = res["tables"]["gpus"]
    assert gpus["stages"] == gpu_stages(syn, files, pick)
    assert sorted(gpus["stages"]["training"]) == [GPU_A, GPU_B]
    assert all(f.startswith("runs/syn/seed2/") for f in gpus["stages"]["training"][GPU_B])
    assert gpus["types"] == [GPU_A, GPU_B]
    assert gpus["caveat"] == ("Messaufbau: Das Hauptraster lief auf mehreren GPU-Typen (NVIDIA A100-SXM4-80GB, NVIDIA "
                              "H100 80GB HBM3). Abschnitt 12 verlangt einen.")
    assert gpus["not_checked"] is None
    one, _ = gpu_world(tmp_path / "b", lambda *_: GPU_A)
    same_but_gpus(res, collect.collect(one.cfg, tmp_path / "b"))


@pytest.mark.parametrize("stage", ["baselines", "evaluation", "decomposition", "paircheck"])
def test_gpu_types_with_one_file_on_cpu_give_the_caveat(tmp_path, stage):
    """W3d H.2: CPU counts as a type: one result file of the main grid computed without CUDA (the
    first of its stage) makes two types and the caveat, whichever stage it is."""
    syn = write_world(tmp_path)
    files = gpu_files(syn)
    first = files[stage][0]

    def pick(st, arm, seed):
        return None if (st, arm, seed) == (stage, *first[:2]) else GPU_A
    for st, items in files.items():
        for arm, seed, path in items:
            plant_gpu(syn, path, pick(st, arm, seed))
    gpus = collect.collect(syn.cfg, tmp_path)["tables"]["gpus"]
    assert gpus["stages"] == gpu_stages(syn, files, pick)
    assert gpus["stages"][stage]["CPU"] == [first[2].relative_to(tmp_path).as_posix()]
    assert gpus["types"] == ["CPU", GPU_A]
    assert gpus["caveat"] == ("Messaufbau: Das Hauptraster lief auf mehreren GPU-Typen (CPU, NVIDIA A100-SXM4-80GB). "
                              "Abschnitt 12 verlangt einen.")


def test_gpu_types_leave_out_the_comparison_and_unknown_files(tmp_path):
    """W3d H.2: the comparison may run on CPU (it is no type of the main grid), and a file
    without provenance is "unbekannt" (no type): with the comparison on CPU, the evaluation of
    A3, seed 1 without provenance and every other file on one GPU, the table names them and the
    main grid has one type, no caveat -- whose trigger, with one file of the main grid that names
    no GPU, cannot be checked (section 7; review of wave 3e, B-1)."""
    def pick(stage, arm, seed):
        if stage == "comparison":
            return None
        if (stage, arm, seed) == ("evaluation", "A3", 1):
            return False
        return GPU_A
    syn, files = gpu_world(tmp_path, pick)
    gpus = collect.collect(syn.cfg, tmp_path)["tables"]["gpus"]
    assert gpus["stages"]["comparison"] == {"CPU": [syn.paths.compare_json.relative_to(tmp_path).as_posix()]}
    assert gpus["stages"]["evaluation"]["unbekannt"] == [syn.paths.eval_json(1, "A3").relative_to(tmp_path).as_posix()]
    assert gpus["stages"] == gpu_stages(syn, files, pick)
    assert (gpus["types"], gpus["caveat"]) == ([GPU_A], None)
    assert gpus["not_checked"] == collect.GPU_NOT_CHECKED.format(n=1)


def test_gpu_types_of_a_run_that_did_not_run_and_of_other_experiments(tmp_path):
    """W3d H.1 and H.2: a run that did not run (its ``meta.json`` records ``diverged``) has its
    training on the table (the training ran until it diverged), and no evaluation; the caveat
    belongs to the main grid alone -- an exploratory experiment on two types names them, without
    the caveat of section 12."""
    def pick(stage, arm, seed):
        return GPU_B if (stage, arm, seed) == ("training", "A3", 1) else GPU_A
    syn, files = gpu_world(tmp_path / "a", pick)
    record(syn, syn.paths.arm_meta(1, "A3"), diverged={"step": 7, "error": "nan loss"})
    for path in (syn.paths.weights(1, "A3"), syn.paths.eval_json(1, "A3"), syn.paths.eval_npz(1, "A3")):
        path.unlink()
    gpus = collect.collect(syn.cfg, tmp_path / "a")["tables"]["gpus"]
    assert gpus["stages"]["training"][GPU_B] == [syn.paths.arm_meta(1, "A3").relative_to(tmp_path / "a").as_posix()]
    evaluated = [syn.paths.eval_json(s, a.name).relative_to(tmp_path / "a").as_posix() for a in syn.cfg.arms
                 for s in syn.cfg.arm_seeds(a.name) if (a.name, s) != ("A3", 1)]
    assert gpus["stages"]["evaluation"] == {GPU_A: sorted(evaluated)}
    assert gpus["types"] == [GPU_A, GPU_B] and gpus["caveat"] is not None and gpus["not_checked"] is None
    cfg = syn_cfg(calibration=None)
    assert cfg.design.kind == "exploratory"
    syn, files = gpu_world(tmp_path / "b", lambda stage, arm, seed: GPU_B if seed == 0 else GPU_A, cfg)
    gpus = collect.collect(cfg, tmp_path / "b")["tables"]["gpus"]
    assert gpus["types"] == [GPU_A, GPU_B] and gpus["caveat"] is None and gpus["not_checked"] is None
    assert gpus["stages"] == gpu_stages(syn, files, lambda stage, arm, seed: GPU_B if seed == 0 else GPU_A)
    # nor is the caveat "not checkable" there: a file without a GPU in an exploratory experiment
    syn, files = gpu_world(tmp_path / "c", lambda stage, arm, seed: True if seed == 0 else GPU_A, cfg)
    gpus = collect.collect(cfg, tmp_path / "c")["tables"]["gpus"]
    assert (gpus["types"], gpus["caveat"], gpus["not_checked"]) == ([GPU_A], None, None)


GPU_NOT_CHECKED_WORLDS = {
    # world: (pick(stage, arm, seed), types, number of files of the main grid without a GPU, or None: no line)
    # the evidence of the review of wave 3e, B-1: baselines.json without provenance, all else on one type
    "baselines_without_provenance": (lambda st, arm, seed: False if st == "baselines" else GPU_A, [GPU_A], 1),
    # every file with CUDA and no device name (utils.provenance before it recorded one)
    "cuda_without_a_name": (lambda st, arm, seed: True, [], "all"),
    # a pair check without a name and the rest on CPU: one known type
    "a_pair_check_on_cpu_unknown": (lambda st, arm, seed: True if (st, arm, seed) == ("paircheck", "A2", 1) else None,
                                    ["CPU"], 1),
    # the comparison without a GPU is no file of the main grid
    "only_the_comparison_unknown": (lambda st, arm, seed: False if st == "comparison" else GPU_A, [GPU_A], None),
    # two known types: the caveat is triggered whatever the unknown files hold, so it is checked
    "two_types_and_unknown": (lambda st, arm, seed: GPU_B if st == "training" and seed == 2 else
                              False if st == "evaluation" and seed == 0 else GPU_A, [GPU_A, GPU_B], None),
}


@pytest.mark.parametrize("world", list(GPU_NOT_CHECKED_WORLDS))
def test_gpu_caveat_that_cannot_be_checked_is_named(tmp_path, world):
    """Review of wave 3e, B-1 (section 7: "Lässt sich sein Auslöser nicht prüfen, weil ein Wert
    fehlt, und tritt er nach den bekannten Werten nicht schon ein, nennt der Bericht ihn als
    ungeprüft"; section 12: the baselines and the runs of the main grid on one GPU type): when a
    file of the baselines or of a run of the main grid names no GPU and at most one type is known,
    whether the caveat of section 12 holds is unknown -- ``not_checked`` names it with the number of
    such files; with two known types the caveat is triggered (and checked), and a comparison
    without a GPU is no file of the main grid.  Bundle, problems and every other table are those
    of the world on one type (but for the commits: a file without provenance has none either)."""
    pick, want_types, n = GPU_NOT_CHECKED_WORLDS[world]
    syn, files = gpu_world(tmp_path / "a", pick)
    res = collect.collect(syn.cfg, tmp_path / "a")
    gpus = res["tables"]["gpus"]
    assert gpus["stages"] == gpu_stages(syn, files, pick)
    assert gpus["types"] == want_types
    assert (gpus["caveat"] is not None) == (len(want_types) > 1)
    if n == "all":
        n = sum(len(files[stage]) for stage in collect.GPU_GRID_STAGES)
        assert collect.GPU_GRID_STAGES == ("baselines", "training", "evaluation", "decomposition", "paircheck")
    assert gpus["not_checked"] == (None if n is None else (
        "Vorbehalt nicht prüfbar: Ob die Baselines und die Läufe des Hauptrasters alle auf einem GPU-Typ liefen, ist "
        f"unbekannt ({n} Ergebnisdatei(en) ohne GPU-Angabe)."))
    one, _ = gpu_world(tmp_path / "b", lambda *_: GPU_A)
    base = collect.collect(one.cfg, tmp_path / "b")
    if any(pick(stage, arm, seed) is False for stage, items in files.items() for arm, seed, _ in items):
        res, base = ({**c, "tables": {k: v for k, v in c["tables"].items() if k != "provenance"}} for c in (res, base))
    same_but_gpus(res, base)
