"""Evaluate probe 3 against the criteria fixed before the run (checks/sondierung_deckel/README.md,
"Lauf 3"): (a) caught up: the centred variant's training objective (pattern + output loss of the
training batches, mean over the last log interval of 50 steps) at the end is at most 5 % above the
reference's; (b) formed: over the last quarter (the last 6 of the 24 log points) the number of
dense query neurons and the 99th percentile of the query rates vary by at most 10 % of their final
value (largest minus smallest).  For A1 with the x10 vector learning rate: at most 10 % of the
query neurons below 1 % and at most 1 % never active at the end.

Usage: python checks/sondierung_deckel/auswertung_lauf3.py checks/sondierung_deckel/sondierung3_L10.jsonl
"""
import json
import sys

REF = "A2_pre_lr1"


def main(path: str) -> None:
    rows = [json.loads(line) for line in open(path)]
    arms = sorted({r["arm"] for r in rows}, key=lambda a: [r["arm"] for r in rows].index(a))
    by_arm = {a: sorted((r for r in rows if r["arm"] == a), key=lambda r: r["step"]) for a in arms}
    out = {}
    for a, rs in by_arm.items():
        logged = [r for r in rs if r["step"] > 0]
        last = logged[-1]
        tail = logged[-6:]
        obj = last["loss_pattern"] + last["loss_output"]
        nd = [r["q"]["n_dense"] for r in tail]
        p99 = [r["q"]["rate_p99"] for r in tail]
        out[a] = {
            "steps_logged": len(logged), "last_step": last["step"],
            "objective": obj, "loss_pattern": last["loss_pattern"], "loss_output": last["loss_output"],
            "q_n_dense_tail": nd, "q_p99_tail": p99,
            "q_rate_max": last["q"]["rate_max"], "q_n_ge_50pct": last["q"]["n_ge_50pct"],
            "q_frac_below_1pct": last["q"]["frac_below_1pct"], "q_frac_dead": last["q"]["frac_dead"],
            "q_frac_over_1.15cap": last["q"]["frac_over_1.15cap"], "q_rate_mean": last["q"]["rate_mean"],
            "k_n_dense": last["k"]["n_dense"],
            "b_formed": (max(nd) - min(nd) <= 0.10 * nd[-1]) and (max(p99) - min(p99) <= 0.10 * p99[-1]),
            "b_detail": {"n_dense_range": max(nd) - min(nd), "n_dense_limit": 0.10 * nd[-1],
                         "p99_range": max(p99) - min(p99), "p99_limit": 0.10 * p99[-1]},
        }
    ref = out[REF]["objective"]
    for a, o in out.items():
        o["objective_vs_ref"] = o["objective"] / ref - 1.0
        o["a_caught_up"] = None if a == REF or not a.startswith("A2") else o["objective"] <= 1.05 * ref
    a1 = out.get("A1_cen_lr1_vec10")
    if a1 is not None:
        a1["a1_not_silent"] = a1["q_frac_below_1pct"] <= 0.10 and a1["q_frac_dead"] <= 0.01
    json.dump(out, sys.stdout, indent=1)
    print()
    for a, o in out.items():
        print(f"{a:18s} step {o['last_step']:5d}  obj {o['objective']:.4f} ({100 * o['objective_vs_ref']:+.1f} % vs ref)"
              f"  (a) {o['a_caught_up']}  (b) {o['b_formed']}  dense {o['q_n_dense_tail']}  p99 "
              f"{[round(x, 3) for x in o['q_p99_tail']]}  >=50% {o['q_n_ge_50pct']}  max {o['q_rate_max']:.2f}"
              f"  <1% {o['q_frac_below_1pct']:.3f} dead {o['q_frac_dead']:.3f}")


if __name__ == "__main__":
    main(sys.argv[1])
