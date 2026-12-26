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
  stream, the threshold-10 carrier compensating the private ones);
* decomposition stages in a permuted ``stage_names`` order, other values in the scopes q and k;
* neighbour damage as raw KL of the draws (intact mean plus the planted damage);
* F sums split over the two query-position halves, some pairs stored the other way round;
* per-link values with ``|total|`` 1 or 2 and the planted cancellation in ``abs``;
* training logs in which only the steps of the two windows of the gap carry the planted gap.

Every array collect assembles must then be the planted one, to float32 storage precision.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import struct
import zipfile
import zlib
from pathlib import Path

import numpy as np
import pytest

import test_endpoints_rule_variants_gates as T
from dauerfeuer import collect, endpoints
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
            reference: dict | None = None, pilot: PilotCfg | None = None, only_cap: bool = False) -> ExperimentCfg:
    arms = syn_arms(arm_seeds, drop)
    names = {a.name for a in arms}
    if only_cap:
        arms = [a for a in arms if a.name == "A1"]
        design = DesignCfg(cap="A1", reference=dict(reference or {}), characterization=characterization)
    else:
        design = DesignCfg(cap="A1", budget="A2", budget_dense_start="A2dense", bias="A3",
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
        self.den = np.asarray(truth["blocks"]["A2"]["primary"]["dc_den"], dtype=np.int64)    # links per document
        self.links_doc_head = np.stack([self.den // 2, self.den - self.den // 2], axis=1)
        self.weights_sha: dict = {}
        self.eval_sha: dict = {}
        self.dec_sha: dict = {}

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
        """``{side: [D, H, M]}`` float32: for a budget-role arm the planted ``dc_num`` of every
        definition; for a cap arm the planted dense credit share (all of it on one dense neuron)."""
        out = {}
        for j, side in enumerate(collect.SIDES):
            H, M = self.n_heads(side), self.m_neurons(arm)
            c = np.zeros((self.D, H * M))
            car = self.sets(side)["carriers"]
            if arm in BUDGET_ARMS:
                blocks = self.truth["blocks"][arm]
                i = self.index(arm, seed)

                def dc(name):
                    return np.asarray((blocks.get(name) or blocks["primary"])["dc_num"])[i, j]
                c[:, car["a0"]] = dc("thr50")
                c[:, car["b0"]] = dc("primary") - dc("thr50")
                c[:, car["c1"]], c[:, car["c2"]], c[:, car["c3"]] = dc("win512"), dc("win1024"), dc("stream")
                c[:, car["c0"]] = dc("thr10") - dc("primary") - dc("win512") - dc("win1024") - dc("stream")
            elif arm in CAP_ARMS:
                # the dense credit on a neuron above the primary threshold; credit on a neuron dense
                # only at threshold 0.1 and on one that is not dense must not count
                share = self.truth["chain"]["cap"][arm]["dense_credit"][self.index(arm, seed), j]
                c[:, car["a0"]] = share * self.den
                c[:, car["c0"]] = 0.37 * self.den
                c[:, H * M - 1] = 0.21 * self.den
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
            "constraint": {"kind": "budget" if arm in BUDGET_ARMS else "cap", "met": True}})
        fidelity = {}
        for oi, off in enumerate(OFFSETS):
            kn, ka = (float(tok[m][oi].astype(np.float64).mean()) for m in ("KN", "KA"))
            fidelity[str(off)] = {"kl_next": kn, "kl_attn": ka, "ce_delta": 0.01, "out_nmse": 0.02,
                                  "kl_attn_head": [ka * (1 + 0.1 * h) for h in range(self.Hq)],
                                  "kl_next_by_stratum": [kn] * 3, "kl_attn_by_stratum": [ka] * 3}
        noise = truth["chain"]["noise_arm"].get(arm, {})
        ev = {**self.stamp(), "seed": seed, "arm": arm, "n_docs": self.D, "seq_len": T_LEN, "offsets": OFFSETS,
              "weights_sha256": wsha, "npz_sha256": self.eval_sha[arm, seed], "n_parameters": 1000 + i,
              "fidelity": fidelity,
              "noise_recheck": {f"{collect.KL_KEY[m]}_max_abs_diff": (float(np.asarray(noise[m])[i]) if m in noise
                                                                       else 1e-9) for m in collect.MEASURES}}
        if relu:
            arith = truth["chain"]["credit_arith"].get(arm)
            ev["credit"] = {"arith_max_rel": 1e-5 if arith is None else float(np.asarray(arith)[i]),
                            "n80_pos_median": 322.0, "cancellation_median": 1.6, "pair_share_ratio": 0.4,
                            "pair_share_median": 0.3, "n_links": int(self.den.sum()),
                            **{s: {"dense_credit": {"0.2": 0.5}} for s in collect.SIDES}}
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
        for di, d in enumerate(defs):
            blk = blocks.get(d["name"]) or blocks["primary"]
            for s in collect.SIDES:
                rate, stream = rates[s]
                src = stream if d["source"] == "stream" else rate[OFFSETS.index(int(d["source"].split(":")[1]))]
                masks[s][di] = src.astype(np.float64) >= d["tau"]
                if d["name"] in blocks:
                    assert masks[s][di].sum() == blocks[d["name"]]["n_dense"][i, collect.SIDES.index(s)], \
                        "the layout does not give the planted n_dense"
            for j, stage in enumerate(self.stage_names):
                st = stage if stage != "lin" else "intact"
                v = {m: np.asarray(blk["kl_stage"][m])[i, endpoints.STAGES.index(st)] for m in collect.MEASURES}
                extra = 0.5 if stage == "lin" else 0.0
                for ci in range(3):
                    kn[di, ci, j] = v["KN"] + extra + ci
                    # heads hold the value plus/minus a spread that averages out over the heads
                    spread = (np.arange(Hq) - (Hq - 1) / 2) * 1e-3
                    ka[di, ci, j] = (v["KA"] + extra + ci)[:, None] + spread[None, :]
        kn32, ka32 = kn.astype(np.float32), ka.astype(np.float32)
        arrays = {"def_names": np.asarray([d["name"] for d in defs]), "def_source": np.asarray([d["source"] for d in defs]),
                  "def_tau": np.asarray([d["tau"] for d in defs], dtype=np.float64),
                  "dense_mask_q": masks["q"], "dense_mask_k": masks["k"], "kl_next_doc": kn32, "kl_attn_doc_head": ka32,
                  "computed": np.ones((n_def, 3, n_stage), dtype=bool), "stage_names": np.asarray(self.stage_names),
                  "scope_names": np.asarray(SCOPES)}
        intact_idx = self.stage_names.index("intact")
        intact_mean = float(ka32[0, 0, intact_idx].astype(np.float64).mean())
        nb = truth["neighbors"]["ka_damage"][i] if arm == "A2" else np.zeros((T.N_DRAWS, 6))
        nb_arr = np.empty((nb.shape[0], 6, D, Hq))
        for j, stage in enumerate(self.nb_stage_names):
            nb_arr[:, j] = (intact_mean + nb[:, endpoints.STAGES[1:].index(stage)])[:, None, None]
        arrays["nb_kl_attn_doc_head"] = nb_arr.astype(np.float32)
        arrays["nb_stage_names"] = np.asarray(self.nb_stage_names)
        primary = truth["blocks"][arm]["primary"]["kl_stage"]
        for m in collect.MEASURES:
            base = np.repeat(np.asarray(primary[m])[i, 0][:, None], T_LEN, axis=1)
            arrays[f"{collect.KL_KEY[m]}_tok_intact"] = base.astype(np.float32)
            arrays[f"{collect.KL_KEY[m]}_tok_none"] = (base + np.arange(T_LEN)[None, :] * 0.01).astype(np.float32)
        npz = _np_bytes(**arrays)
        zsha = self.put(p.decompose_npz(seed, arm), npz)
        self.dec_sha[arm, seed] = zsha
        uncovered = float(truth["neighbors"]["uncovered_share"][i]) if arm == "A2" else 0.0
        self.put_json(p.decompose_json(seed, arm), {
            **self.stamp(), "weights_sha256": self.weights_sha[arm, seed], "eval_npz_sha256": self.eval_sha[arm, seed],
            "npz_sha256": zsha, "seed": seed, "arm": arm, "n_docs": D,
            "definitions": [{**d, "same_set_as": None} for d in defs],
            "blocks": {d["name"]: {s: {"n_dense": int(masks[s][di].sum()),
                                       "n_dense_head": masks[s][di].sum(1).tolist(),
                                       "credit_head": [0.1] * self.n_heads(s)} for s in collect.SIDES}
                       for di, d in enumerate(defs)},
            "intact": {"kl_next": float(kn32[0, 0, intact_idx].mean()), "kl_attn": intact_mean,
                       "kl_attn_head": ka32[0, 0, intact_idx].astype(np.float64).mean(0).tolist()},
            "per_head_attn": {d["name"]: {st: ka32[di, 0, self.stage_names.index(st)].astype(np.float64).mean(0).tolist()
                                          for st in REAL_STAGES[1:]} for di, d in enumerate(defs)},
            "neighbors": {"n_draws": T.N_DRAWS, "uncovered_share": uncovered},
            "blocks_logit": {"per_head": {"cov_share": {"dd": [0.5] * Hq}, "r2_dist_full": [0.9] * Hq}},
        })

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
            **self.stamp(), "npz_sha256": zsha, "n_docs": self.D, "seq_len": T_LEN, "offsets": OFFSETS,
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
            "rel_err_attn_out": ch["adapter_rel_err"], "rel_err_hook": ch["adapter_rel_err"] / 3,
            "kl_native_vs_rehooked": ch["adapter_kl"], "rel_err_logits": 1e-5, "rel_err_logits_noise": 2e-5,
            "kl_noise": 1e-9, "provenance": {"git": GIT}})

    def write_compare(self) -> None:
        sub, seeds = self.truth["subspace"], [int(s) for s in self.cfg.seeds]
        records, sums = [], []

        def add(kind, rank, draw, arms, pair, value):
            a, b = (int(x) for x in pair.split("-")) if isinstance(pair, str) else (pair, pair)
            xy, xx, yy = (np.asarray(value[k], dtype=np.float64) for k in ("xy", "xx", "yy"))
            if isinstance(pair, str) and pair in self.swap_pairs:
                a, b, xx, yy = b, a, yy, xx
            records.append({"kind": kind, "rank": rank, "draw": draw, "arm_a": arms[0], "seed_a": a, "arm_b": arms[1],
                            "seed_b": b, "f": 0.9, "f_early": 0.9, "f_late": 0.9})
            sums.append(np.stack([np.stack([0.25 * v, 0.75 * v]) for v in (xy, xx, yy)]))

        budget, path = "A2", {0: "A3", **PATH}
        for kind in ("block", "block_full"):
            for pair, v in sub[kind].items():
                add(kind, None, None, (budget, budget), pair, v)
        for pair, draws in sub["neighbors"].items():
            for k in reversed(range(len(draws))):
                add("neighbors", None, k, (budget, budget), pair, draws[k])
        for kind in ("path", "path_full"):
            for r, pairs in sub[kind].items():
                for pair, v in pairs.items():
                    add(kind, r, None, (path[r], path[r]), pair, v)
        for r, per_seed in sub["block_vs_path"].items():
            for s, v in per_seed.items():
                add("block_vs_path", r, None, (budget, path[r]), int(s), v)
        npz = _np_bytes(f_sums=np.stack(sums))
        zsha = self.put(self.paths.compare_npz, npz)
        inputs = []
        for (arm, seed), w in sorted(self.weights_sha.items()):
            if arm in ("A2", "A3", *PATH.values()):
                inputs.append({"seed": seed, "arm": arm, "file": "weights", "sha256": w})
        for (arm, seed), z in sorted(self.dec_sha.items()):
            if arm == "A2":
                inputs.append({"seed": seed, "arm": arm, "file": "decompose_npz", "sha256": z})
        self.put_json(self.paths.compare_json, {**self.stamp(), "seeds": seeds, "inputs": inputs, "missing": [],
                                                "rejected": [], "compare_npz_sha256": zsha, "f_comparisons": records})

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
                    **self.stamp(), "weights_sha256": self.weights_sha[arm, seed],
                    "eval_npz_sha256": self.eval_sha[arm, seed], "seed": seed, "arm": arm, "n_links": 6,
                    "summary": {"n_classified": 6, "frac_shared_context": 0.5, "known_answer": {"passed": True}},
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

    def write(self) -> "Synthetic":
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
        if self.cfg.design.calibration:
            self.write_calibration(self.cfg.design.calibration)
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
    chain has a per-seed entry, a link without a total and the arms' objectives."""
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
    truth["neighbors"]["uncovered_share"] = np.array([0.0, 0.01, 0.02])[:len(truth["seeds"])]
    return truth


def expected_design(cfg) -> dict:
    return {"cap": "A1", "budget": "A2", "budget_dense_start": "A2dense", "linear": "LIN", "alt_cap": "A1c5",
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
    # blocks: every planted definition, stage order by name, dc_den shared by all
    for a, defs in truth["blocks"].items():
        assert list(b["blocks"][a]) == [d["name"] for d in collect.definitions_of(syn.cfg)]
        for name, blk in defs.items():
            assert_same(b["blocks"][a][name]["n_dense"], blk["n_dense"], f"blocks[{a}][{name}].n_dense", rtol=0)
            assert_same(b["blocks"][a][name]["dc_num"], blk["dc_num"], f"blocks[{a}][{name}].dc_num", rtol=1e-5)
            assert_same(b["blocks"][a][name]["dc_den"], blk["dc_den"], f"blocks[{a}][{name}].dc_den", rtol=0)
            assert_same(b["blocks"][a][name]["kl_stage"], blk["kl_stage"], f"blocks[{a}][{name}].kl_stage")
    # neighbours: raw draws minus the intact mean, stages by name
    assert_same(b["neighbors"]["ka_damage"], truth["neighbors"]["ka_damage"], "neighbors.ka_damage", atol=2e-8)
    assert_same(b["neighbors"]["uncovered_share"], truth["neighbors"]["uncovered_share"], "neighbors.uncovered")
    # F sums: both query-position halves, the swapped pair 0-2 restored, draws in order
    assert_same(b["subspace"], truth["subspace"], "subspace", rtol=1e-12)
    assert sorted(b["subspace"]["block"]) == ["0-1", "0-2", "1-2"]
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
    # dense credit as a share of all strong links next to the evaluation's own normalisation
    side = a1["per_seed"][1]["credit_side"]["k"]
    assert side["dense_credit_all_links"] == pytest.approx(truth["chain"]["cap"]["A1"]["dense_credit"][1, 1], rel=1e-5)
    assert side["dense_credit_evaluation"] == 0.5
    # E1 table: DC per seed and side = sum of dc_num over sum of dc_den
    blk = tab["blocks"]["A2"]["thr10"][2]
    want = truth["blocks"]["A2"]["thr10"]["dc_num"][2].sum(axis=1) / truth["blocks"]["A2"]["thr10"]["dc_den"].sum()
    assert [blk["dc"]["q"], blk["dc"]["k"]] == pytest.approx(want.tolist(), rel=1e-5)
    stage = truth["blocks"]["A2"]["thr10"]["kl_stage"]["KA"][2]
    assert blk["damage"]["KA"]["none"] == pytest.approx(float(np.mean(stage[1] - stage[0])), rel=1e-5)
    # parity table, paircheck summaries, logs
    assert tab["parity"]["A2"][1]["k"]["head_ratio_max"] == pytest.approx(truth["chain"]["budget"]["A2"]["head_ratio_max"][1, 1])
    assert tab["paircheck"]["A1"][0]["n_classified"] == 6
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
    # is the planted stage difference (spread cancels)
    stage = syn.truth["blocks"]["A2"]["primary"]["kl_stage"]["KA"]
    want = float(np.mean([(stage[i, 1] - stage[i, 0]).mean() for i in range(3)]))
    assert hc["per_class"]["content"]["damage_none"] == pytest.approx(want, rel=1e-4)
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
    """``change(records, sums)`` on the records of the comparison JSON and the rows of its
    ``f_sums``; both files are written again, the JSON recording the new NPZ.  Returns what
    ``change`` returns."""
    cj = json.loads(syn.paths.compare_json.read_text())
    with np.load(syn.paths.compare_npz) as z:
        sums = list(z["f_sums"])
    out = change(cj["f_comparisons"], sums)
    cj["compare_npz_sha256"] = syn.put(syn.paths.compare_npz, _np_bytes(f_sums=np.stack(sums)))
    syn.put_json(syn.paths.compare_json, cj)
    return out


def test_f_records_that_cannot_be_used_are_marked(tmp_path):
    syn = write_world(tmp_path)

    def change(records, sums):
        first = [i for i, r in enumerate(records) if r["kind"] == "block"][0]
        records.append(dict(records[first]))                     # the same comparison twice
        sums.append(sums[first])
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
    assert "Lücke im Trainingsziel: der Lauf A2, Seed 0 ist unbrauchbar (siehe oben); nicht geprüft." in res["problems"]
    assert not any("meta.json von" in p for p in res["problems"])
    # a meta.json without the number of steps
    syn = write_world(tmp_path / "b")
    record(syn, syn.paths.arm_meta(1, "A1"), steps=None)
    res = collect.collect(syn.cfg, tmp_path / "b")
    assert "training_gap" not in res["bundle"] and "A1" in res["bundle"]["arms"]
    assert ("Lücke im Trainingsziel: meta.json von A1, Seed 1 nennt keine Zahl der Schritte (steps = None); nicht "
            "geprüft.") in res["problems"]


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
    the dense credit of A1 is the credit on neurons with offset-0 rate >= 0.2 over all strong links
    (section 3: averaged over all strong links of the layer, links without credit included); the
    parity of A2 against A1 (section 6, "Budget-Parität") is the ratio of active neurons per token
    on the held-out stream (rate_mean * n_neurons), the largest ratio of a head's rate to its
    budget, and the ratio of the summed offset-0 rates on the evaluation documents."""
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
    assert chain["cap"]["A1"]["dense_credit"][0, 0] == pytest.approx(3.0 / n_links, rel=1e-12)
    assert n_links > 8                       # the credit of the 8.0 does not fill the links: some carry none
    parity = chain["budget"]["A2"]
    assert parity["active_ratio_stream"][0, 0] == pytest.approx(1.0625, rel=1e-12)       # 0.06640625 / 0.0625
    assert parity["head_ratio_max"][0, 0] == pytest.approx(1.125, rel=1e-12)             # 0.140625 / 0.125
    # 21 neurons at 1/64, 0.1875, 0.25 and 0.5
    assert parity["active_ratio_eval"][0, 0] == pytest.approx(a2_rate_sum / 1.265625, rel=1e-12)
    side = res["tables"]["arms"]["A1"]["per_seed"][0]["credit_side"]["q"]
    assert side["dense_credit_all_links"] == pytest.approx(3.0 / n_links, rel=1e-12)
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
    assert_same(b["blocks"], truth["blocks"], "blocks", rtol=1e-5)
    assert_same(b["subspace"], truth["subspace"], "subspace", rtol=1e-12)
    out = endpoints.analyse(b, reps=4000, reps_median=500)
    assert out["verdict"] == verdict, T.brief(out)
    assert out["notes"] == []
    assert out["input_problems"] == []

