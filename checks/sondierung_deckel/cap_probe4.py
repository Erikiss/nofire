"""Probe 4. Does the key side of Arm 1 hold the cap within the pilot length, with the new carrier?

The pilot's review (wave 2) found that the straight-through carrier of the hinge, the mean
pre-activation over ALL positions of the batch, gives a pinned (key) side an encoder-weight
gradient from position 0 alone: the pinning standardises positions >= 1, so over them the mean
pre-activation is the threshold, and only position 0 is left.  That gradient pushes the encoder
rows along x_0 minus the batch mean of the other positions; on the tiny test models it made a
larger hinge coefficient RAISE the held-out key rates.  The fix (train._carrier) carries the
hinge of a pinned side by the threshold alone.  Probe 3 (cap_probe3.py) still trained with the
old carrier; at its end 2.3 to 2.9 % of the key neurons of A1 were above 1.15 times the cap,
against at most 1 % in rule 1 of the pilot.

This probe trains Arm 1 on the chosen layer for the pilot's length with the package's own
training step (train._arm_step), 2 x 2 variants:

  carrier  new: train._carrier (threshold on a pinned side; mean pre-activation elsewhere)
           old: mean pre-activation over all positions on both sides (the code before the fix)
  coef     10 (the config's assumed value) and 100 (a value of the pilot's grid)

The query side is the same in both carriers.  At the end every arm is measured as the pilot
measures it (train._stream_val_pass on the whole held-out stream with folded weights, rule 1 by
gates.cap_holds); during training on the first 16 sequences of the stream.  Criteria, fixed
before the run: checks/sondierung_deckel/README.md, section "Lauf 4".

Setup as in probe 3: cached layer inputs of 256 training sequences, 2 sequences per step, the
schedule compressed to the run, seed 0 of the main grid's initialisation, CPU.  Usage:
  python cap_probe4.py CONFIG OUT_DIR DATA_ROOT STEPS BATCH_SEQS N_TRAIN_SEQS THREADS
"""
from __future__ import annotations

import json
import os
import sys
import time

import torch

os.environ["DAUERFEUER_DATA_ROOT"] = sys.argv[3]

from dauerfeuer import gates, train  # noqa: E402
from dauerfeuer.config import ArmSpec, load_config  # noqa: E402
from dauerfeuer.init_ica import build_student, fit_basis  # noqa: E402
from dauerfeuer.optim import build_optimizer  # noqa: E402
from dauerfeuer.session import open_session  # noqa: E402

import dauerfeuer  # noqa: E402

SIDES = ("q", "k")
cfg_path, out_dir = sys.argv[1], sys.argv[2]
steps, batch_seqs, n_train, threads = int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7])
torch.set_num_threads(threads)
print("package:", dauerfeuer.__file__, flush=True)
print("trainer format:", train.TRAINER_FORMAT, flush=True)

cfg = load_config(cfg_path)
sess = open_session(cfg, out_dir, device="cpu", self_check=False)
adapter, pool, tcfg = sess.adapter, sess.pool, cfg.train
dense_threshold = cfg.eval.dense_primary
seed = 0
t0 = time.time()


def log(msg):
    print(f"[{time.time() - t0:7.0f}s] {msg}", flush=True)


NEW_CARRIER = train._carrier


def old_carrier(side, pre):
    """The carrier before the fix: the mean pre-activation over all positions, on every side."""
    return pre.mean(dim=(0, 1))


x_calib = train.calibration_inputs(sess, seed)
log(f"calibration inputs {tuple(x_calib.shape)}")
basis = fit_basis(adapter, x_calib, seed)
log("basis fitted")

with torch.no_grad():
    gen = torch.Generator().manual_seed(1)  # the same training sequences as probe 3
    idx = torch.randperm(pool.n_train, generator=gen)[:n_train].sort().values.numpy()
    xs = []
    for i in range(0, n_train, 8):
        xs.append(adapter.capture_x(sess.model, pool.train_batch(idx[i:i + 8])))
    x_train = torch.cat(xs)
    del xs
    x_val = adapter.capture_x(sess.model, pool.stream_val_ids()[:16])
log(f"cached x: train {tuple(x_train.shape)}, held-out {tuple(x_val.shape)}")

# (name, carrier, hinge coefficient); every arm is A1 of the main grid at learning-rate factor 1
VARIANTS = [("A1_new_c10", "new", 10.0), ("A1_new_c100", "new", 100.0),
            ("A1_old_c10", "old", 10.0), ("A1_old_c100", "old", 100.0)]
arms = []
for name, carrier, coef in VARIANTS:
    spec = ArmSpec(name=name, rate_cap=0.07, lr_scale=1.0)
    student, init_diag = build_student(spec, adapter, basis, x_calib, seed, tcfg.pin_momentum)
    student.train()
    arm = train._Arm(spec=spec, student=student, opt=build_optimizer(student, tcfg, spec), coef=coef,
                     init_diag=init_diag)
    arms.append({"name": name, "carrier": carrier, "coef": coef, "arm": arm, "acc": [], "seconds": 0.0})
    log(f"{name}: carrier {carrier}, coef {coef:g}, lr groups "
        + ", ".join(f"{g.get('name')}={g['lr']:.2e}" for g in arm.opt.param_groups))
del x_calib


@torch.no_grad()
def measure(a):
    """Rates on the cached held-out sequences, all positions, running statistics (as folded)."""
    st = a["arm"].student
    st.eval()
    counts = {s: 0 for s in SIDES}
    n = 0
    for i in range(0, x_val.shape[0], 4):
        qo, ko = st(x_val[i:i + 4])
        for s, o in (("q", qo), ("k", ko)):
            counts[s] = counts[s] + o.fired.sum(dim=(0, 1)).double()
        n += x_val[i:i + 4].shape[0] * x_val.shape[1]
    st.train()
    out = {}
    for s in SIDES:
        r = counts[s] / n
        out[s] = {"rate_mean": float(r.mean()), "rate_max": float(r.max()),
                  "frac_over_1.15cap": float((r > train.CAP_TOLERANCE * 0.07).double().mean()),
                  "n_dense": int((r >= dense_threshold).sum()),
                  "frac_below_1pct": float((r < 0.01).double().mean()), "frac_dead": float((r == 0).double().mean()),
                  "rate_p99": float(r.flatten().quantile(0.99)),
                  "b_mean": float(st.side(s).enc_b.double().mean()), "b_std": float(st.side(s).enc_b.double().std())}
    return out


out_log = open(f"{out_dir}/cap_probe4.jsonl", "w")
for a in arms:
    out_log.write(json.dumps({"step": 0, "arm": a["name"], "carrier": a["carrier"], "coef": a["coef"],
                              **measure(a)}) + "\n")
out_log.flush()
log("start: " + " | ".join(f"{a['name']} k >1.15cap {measure(a)['k']['frac_over_1.15cap']:.3f}" for a in arms))

gen = torch.Generator().manual_seed(2)  # the same batches as probe 3
every = max(1, steps // 24)
for step in range(steps):
    b = torch.randint(0, x_train.shape[0], (batch_seqs,), generator=gen)
    x = x_train[b]
    v, nat_logp, nat_out = train._native_targets(adapter, x)
    with_stats = (step + 1) % every == 0 or step + 1 == steps
    for a in arms:
        train._carrier = NEW_CARRIER if a["carrier"] == "new" else old_carrier
        t1 = time.time()
        rec = train._arm_step(a["arm"], adapter, tcfg, x, v, nat_logp, nat_out, step, steps, dense_threshold,
                              with_stats)
        a["seconds"] += time.time() - t1
        a["acc"].append((rec["loss_pattern"], rec["loss_output"], rec["hinge_q"], rec["hinge_k"]))
        if with_stats:
            a["batch"] = {s: rec[s] for s in SIDES}
    train._carrier = NEW_CARRIER
    if with_stats:
        lines = []
        for a in arms:
            m = measure(a)
            mean = [sum(c) / len(c) for c in zip(*a["acc"])]
            a["acc"] = []
            rec = {"step": step + 1, "arm": a["name"], "carrier": a["carrier"], "coef": a["coef"], **m,
                   "loss_pattern": mean[0], "loss_output": mean[1], "hinge_q": mean[2], "hinge_k": mean[3],
                   "batch": a["batch"], "seconds": a["seconds"]}
            out_log.write(json.dumps(rec) + "\n")
            out_log.flush()
            lines.append(f"{a['name']}: q >1.15cap {m['q']['frac_over_1.15cap']:.4f} dense {m['q']['n_dense']} "
                         f"<1% {m['q']['frac_below_1pct']:.3f} | k mean {m['k']['rate_mean']:.4f} "
                         f">1.15cap {m['k']['frac_over_1.15cap']:.4f} dense {m['k']['n_dense']} "
                         f"p99 {m['k']['rate_p99']:.3f} | pat {mean[0]:.4f} out {mean[1]:.4f}")
        log(f"step {step + 1}/{steps}\n    " + "\n    ".join(lines))

# the pilot's measurement: whole held-out stream, folded weights, rule 1 on both sides
del x_train
folded = {}
for a in arms:
    a["arm"].student.eval()
    folded[a["name"]] = a["arm"].student.fold()
held = train._stream_val_pass(sess, folded, fidelity=True)
final = {}
for a in arms:
    h, spec, st = held[a["name"]], a["arm"].spec, a["arm"].student
    rates = {s: train._heldout_side(spec, h[f"rate_{s}"], st.side(s).n_heads, st.side(s).n_neurons,
                                    dense_threshold) for s in SIDES}
    entry = {"n_dense": [rates[s]["n_dense"] for s in SIDES], "frac_over": [rates[s]["frac_over_cap"] for s in SIDES]}
    final[a["name"]] = {
        "carrier": a["carrier"], "coef": a["coef"], "n_tokens": h["n_tokens"],
        "heldout_pattern_kl": h["pattern_kl"], "heldout_output_nmse": h["output_nmse"],
        "heldout_loss": tcfg.w_pattern * h["pattern_kl"] + tcfg.w_output * h["output_nmse"],
        "rates": {s: {k: v for k, v in rates[s].items() if k != "rate_head"} for s in SIDES},
        "rule1_holds": gates.cap_holds(entry), "train_seconds": a["seconds"]}
    log(f"final {a['name']}: holds {final[a['name']]['rule1_holds']} | "
        + " | ".join(f"{s} >1.15cap {rates[s]['frac_over_cap']:.4f} dense {rates[s]['n_dense']}" for s in SIDES)
        + f" | objective {final[a['name']]['heldout_loss']:.4f}")
with open(f"{out_dir}/cap_probe4_final.json", "w") as f:
    json.dump(final, f, indent=1)
log("done")
