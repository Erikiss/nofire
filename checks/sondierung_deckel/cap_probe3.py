"""Probe 3. Does a budget arm with centred query input grow its dense neurons within the pilot length?

Probe 2 (cap_probe2.py) compressed the learning-rate schedule into 240 steps. A threshold moves at most
about lr per AdamW step, so there it could move by about 0.2, against about 5 over the 6103 steps of the
main grid; the pre-activations have a spread of about 1 at the quantile start. This probe runs the length
of the pilot (1220 steps, schedule compressed to it, as in the pilot) on the chosen layer and logs the
upper quantiles of the firing rates. Criteria, fixed before the run: checks/sondierung_deckel/README.md.

Differences to probe 2: variants (below, with an optional factor on the learning rate of the thresholds,
gains and static bias, train.lr_vec), more cached training sequences, quantiles in the log, 24 log points.

Original header of probe 2 follows.

Probe 2. CPU probe on the real model: does the per-neuron cap hold, and does a budget arm use its budget?

Two readings of the source's "straight-through hinge loss ReLU(r_j - 0.07)^2":
  bias  as built: the gradient of the hinge reaches only the threshold b_j (dr_j/db_j := 1);
  pre   the textbook straight-through estimator: the step function is passed as the identity, so
        dr_j/dpre_tj := 1/N for every token of the batch, and the gradient reaches everything that
        makes the pre-activation, i.e. also the encoder weights along the batch mean of x.
For the threshold both readings give the same gradient; they differ only in the encoder weights.
(With the key pinning the batch mean of the standardised pre-activation is the threshold, so on
the key side the two readings nearly coincide.)

Cached layer inputs, the package's own student, optimiser, losses and schedule; all arms see the
same batches.  Usage:
  python cap_probe.py CONFIG LAYER OUT_DIR DATA_ROOT STEPS BATCH_SEQS LR_SCALE N_TRAIN_SEQS
"""
from __future__ import annotations

import os
import dataclasses
import json
import sys
import time

import torch

from dauerfeuer import losses, train
from dauerfeuer.config import ArmSpec, load_config
from dauerfeuer.init_ica import build_student, fit_basis
from dauerfeuer.optim import build_optimizer, lr_factor, set_lr
from dauerfeuer.session import open_session

SIDES = ("q", "k")
os.environ["DAUERFEUER_DATA_ROOT"] = sys.argv[4]
cfg_path, layer, out_dir, data_root = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
steps, batch_seqs, lr_scale, n_train = int(sys.argv[5]), int(sys.argv[6]), float(sys.argv[7]), int(sys.argv[8])
torch.set_num_threads(2)
import dauerfeuer
print("package:", dauerfeuer.__file__, flush=True)

cfg = load_config(cfg_path)
cfg.model.layer = layer
sess = open_session(cfg, out_dir, device="cpu", self_check=False)
adapter, pool, tcfg = sess.adapter, sess.pool, cfg.train
seed = 0
t0 = time.time()


def log(msg):
    print(f"[{time.time() - t0:7.0f}s] {msg}", flush=True)


x_calib = train.calibration_inputs(sess, seed)
log(f"calibration inputs {tuple(x_calib.shape)}")
basis = fit_basis(adapter, x_calib, seed)
log("basis fitted")
xbar = x_calib.mean(0)
log(f"|mean x| / rms|x| = {float(xbar.norm() / x_calib.pow(2).sum(1).mean().sqrt()):.3f}")

with torch.no_grad():
    gen = torch.Generator().manual_seed(1)
    idx = torch.randperm(pool.n_train, generator=gen)[:n_train].sort().values.numpy()
    xs = []
    for i in range(0, n_train, 8):
        xs.append(adapter.capture_x(sess.model, pool.train_batch(idx[i:i + 8])))
    x_train = torch.cat(xs)
    x_val = adapter.capture_x(sess.model, pool.stream_val_ids()[:6])
log(f"cached x: train {tuple(x_train.shape)}, held-out {tuple(x_val.shape)}")


# (name, spec, centred q input, two-sided budget, factor on the learning rate of the vectors)
VARIANTS = [
    ("A2_pre_lr1", ArmSpec(name="A2_pre_lr1", rate_cap=None, budget_from="A1", lr_scale=1.0), False, True, 1.0),
    ("A2_cen_lr1", ArmSpec(name="A2_cen_lr1", rate_cap=None, budget_from="A1", lr_scale=1.0), True, True, 1.0),
    ("A2_cen_lr3", ArmSpec(name="A2_cen_lr3", rate_cap=None, budget_from="A1", lr_scale=3.0), True, True, 1.0),
    ("A2_cen_lr1_vec10", ArmSpec(name="A2_cen_lr1_vec10", rate_cap=None, budget_from="A1", lr_scale=1.0), True, True, 10.0),
    ("A1_cen_lr1_vec10", ArmSpec(name="A1_cen_lr1_vec10", rate_cap=0.07, lr_scale=1.0), True, False, 10.0),
]


def centre_q(student, xbar):
    """Query encoder reads x - xbar (fixed calibration mean); threshold shifted so that the
    function is unchanged: W (x - xbar) + (b + W xbar) = W x + b."""
    side = student.side("q")
    with torch.no_grad():
        side.enc_b.add_(torch.einsum("hmd,d->hm", side.enc_w, xbar))
    side.register_buffer("x_center", xbar.clone())
    orig = side.preact
    side.preact = lambda x, _o=orig, _s=side: _o(x - _s.x_center)


arms = []
for name, spec, centred, two_sided, vec_factor in VARIANTS:
    student, _ = build_student(spec, adapter, basis, x_calib, seed, tcfg.pin_momentum)
    if centred:
        centre_q(student, xbar)
    budget = None
    if spec.budget_from is not None:
        budget = {s: torch.full((student.side(s).n_heads,), 0.07) for s in SIDES}
    tcfg_v = dataclasses.replace(tcfg, lr_vec=(tcfg.lr if tcfg.lr_vec is None else tcfg.lr_vec) * vec_factor)
    arms.append({"name": name, "spec": spec, "two_sided": two_sided, "student": student, "budget": budget,
                 "opt": build_optimizer(student, tcfg_v, spec), "hist": []})
    log(f"{name}: lr groups " + ", ".join(f"{g.get('name')}={g['lr']:.2e}" for g in arms[-1]["opt"].param_groups))
del x_calib
with torch.no_grad():
    _a, _b = arms[0]["student"], arms[1]["student"]  # uncentred and centred budget arm
    _xs = x_val[:1, :256]
    _d = float((_a(_xs)[0].y - _b(_xs)[0].y).abs().max() / _a(_xs)[0].y.abs().max())
log(f"centred vs plain student at init, max rel diff of q: {_d:.2e}")


@torch.no_grad()
def measure(arm):
    st = arm["student"]
    st.eval()
    qo, ko = st(x_val)
    st.train()
    out = {}
    for s, o in (("q", qo), ("k", ko)):
        r = o.fired.double().mean(dim=(0, 1))  # [H, M]
        d = {"rate_mean": float(r.mean()), "rate_max": float(r.max()),
             "frac_over_1.15cap": float((r > 0.07 * 1.15).double().mean()),
             "frac_dead": float((r == 0).double().mean()), "frac_below_1pct": float((r < 0.01).double().mean()),
             "n_dense": int((r >= 0.2).sum()), "head_rate_max": float(r.mean(1).max()),
             "head_rate_min": float(r.mean(1).min()),
             "pre_mean": float(o.pre.double().mean()), "b_mean": float(st.side(s).enc_b.double().mean()),
             "rate_p50": float(r.flatten().quantile(0.5)), "rate_p90": float(r.flatten().quantile(0.9)),
             "rate_p99": float(r.flatten().quantile(0.99)), "n_ge_50pct": int((r >= 0.5).sum()),
             "b_std": float(st.side(s).enc_b.double().std())}
        out[s] = d
    return out


def one_step(arm, x, v, nat_logp, nat_out, step):
    spec, st = arm["spec"], arm["student"]
    qo, ko = st(x)
    att = adapter.attend(x, qo.y, ko.y, v=v)
    loss_pattern = losses.pattern_kl(nat_logp, att["logp"]).mean()
    loss_output = losses.output_nmse(att["out"], nat_out)
    hinge = {}
    for s, o in (("q", qo), ("k", ko)):
        rates = losses.firing_rates(o.fired)
        anchor = o.pre.mean(dim=(0, 1))  # identity straight-through, as in train.py
        if spec.rate_cap is not None:
            hinge[s] = losses.cap_hinge(rates, anchor, spec.rate_cap)
        else:
            hinge[s] = losses.budget_hinge(rates, anchor, arm["budget"][s], two_sided=arm["two_sided"])
    loss = tcfg.w_pattern * loss_pattern + tcfg.w_output * loss_output + tcfg.cap_coef * (hinge["q"] + hinge["k"])
    loss.backward()
    torch.nn.utils.clip_grad_norm_(st.parameters(), tcfg.grad_clip if tcfg.grad_clip else float("inf"))
    set_lr(arm["opt"], lr_factor(step, steps, tcfg.warmup_frac, tcfg.decay_start_frac))
    arm["opt"].step()
    if tcfg.retract:
        st.retract()
    arm["opt"].zero_grad(set_to_none=True)
    return float(loss_pattern), float(loss_output), float(hinge["q"]), float(hinge["k"])


out_log = open(f"{out_dir}/cap_probe3_L{layer}.jsonl", "w")
for arm in arms:
    rec = {"step": 0, "arm": arm["name"], **measure(arm)}
    out_log.write(json.dumps(rec) + "\n")
log("start: " + " | ".join(f"{a['name']} q {measure(a)['q']['rate_mean']:.3f}" for a in arms))
gen = torch.Generator().manual_seed(2)
every = max(1, steps // 24)
acc = {a["name"]: [] for a in arms}
for step in range(steps):
    b = torch.randint(0, x_train.shape[0], (batch_seqs,), generator=gen)
    x = x_train[b]
    v, nat_logp, nat_out = train._native_targets(adapter, x)
    for arm in arms:
        acc[arm["name"]].append(one_step(arm, x, v, nat_logp, nat_out, step))
    if (step + 1) % every == 0 or step + 1 == steps:
        lines = []
        for arm in arms:
            m = measure(arm)
            losses_mean = [sum(c) / len(c) for c in zip(*acc[arm["name"]])]
            rec = {"step": step + 1, "arm": arm["name"], **m, "loss_pattern": losses_mean[0],
                   "loss_output": losses_mean[1], "hinge_q": losses_mean[2], "hinge_k": losses_mean[3]}
            out_log.write(json.dumps(rec) + "\n")
            out_log.flush()
            acc[arm["name"]] = []
            lines.append(f"{arm['name']}: q mean {m['q']['rate_mean']:.3f} max {m['q']['rate_max']:.2f} "
                         f">1.15cap {m['q']['frac_over_1.15cap']:.2f} <1% {m['q']['frac_below_1pct']:.2f} dead {m['q']['frac_dead']:.2f} dense {m['q']['n_dense']} head max {m['q']['head_rate_max']:.3f} | "
                         f"p99 {m['q']['rate_p99']:.3f} >=50% {m['q']['n_ge_50pct']} | "
                         f"k mean {m['k']['rate_mean']:.3f} >1.15cap {m['k']['frac_over_1.15cap']:.2f} dense {m['k']['n_dense']} | "
                         f"pat {losses_mean[0]:.4f} out {losses_mean[1]:.4f}")
        log(f"step {step + 1}/{steps}\n    " + "\n    ".join(lines))
log("done")
