"""Layer choice under the preregistered rule (section 11), from a characterisation run.

Usage: python choose_layer_v3.py <heads.json> [<raw_stats.npz>]

Rule (docs/praeregistrierung.md, section 11):
- candidates n/4 <= L < 3n/4 (real-valued bounds);
- positional: r2_dist >= 0.50; content: r2_pos <= 0.10 (positional wins if both);
- score(L) = min(#positional, #content); ties: more strong links per 1k summed over the layer's
  heads, then the smaller L;
- fallback if no candidate reaches 2: positional = r2_dist >= Q75(r2_dist), content =
  r2_pos <= Q25(r2_pos), quantiles over all heads of the candidate layers (numpy linear),
  a head in both counts as positional.
With raw_stats.npz, r2_dist and r2_pos of the primary variant are recomputed from the
sufficient statistics and compared with the table.
"""
import json
import math
import sys

import numpy as np

POS_MIN, CON_MAX, MIN_SCORE = 0.50, 0.10, 2


def as_float(v):
    if v is None:
        return float("nan")
    if isinstance(v, str):
        return float(v)  # "NaN", "Infinity"
    return float(v)


def classify(r2, r2pos, pos_min, con_max):
    out = []
    for a, b in zip(r2, r2pos):
        if np.isfinite(a) and a >= pos_min:
            out.append("positional")
        elif np.isfinite(b) and b <= con_max:
            out.append("content")
        else:
            out.append("mixed")
    return out


def counts(classes):
    p, c = classes.count("positional"), classes.count("content")
    return {"n_positional": p, "n_content": c, "n_mixed": len(classes) - p - c, "score": min(p, c)}


def choose(table, n_layers):
    rows = {int(k): v for k, v in table.items()}
    cands = [L for L in range(n_layers) if n_layers / 4 <= L < 3 * n_layers / 4]
    r2 = {L: np.array([as_float(v) for v in rows[L]["r2_dist"]]) for L in rows}
    r2p = {L: np.array([as_float(v) for v in rows[L]["r2_pos"]]) for L in rows}
    links = {L: float(np.nansum([as_float(v) for v in rows[L]["links_per_1k"]])) for L in rows}
    cls = {L: classify(r2[L], r2p[L], POS_MIN, CON_MAX) for L in rows}
    scores = {L: {**counts(cls[L]), "links_per_1k_sum": links[L], "candidate": L in cands} for L in sorted(rows)}
    deciding = {L: scores[L]["score"] for L in cands}
    fb = None
    thr = {"positional_min_r2": POS_MIN, "content_max_r2_pos": CON_MAX}
    if max(deciding.values()) < MIN_SCORE:
        a = np.concatenate([r2[L] for L in cands]); a = a[np.isfinite(a)]
        b = np.concatenate([r2p[L] for L in cands]); b = b[np.isfinite(b)]
        pos_min = float(np.quantile(a, 0.75)); con_max = float(np.quantile(b, 0.25))
        thr.update(fallback_positional_min_r2=pos_min, fallback_content_max_r2_pos=con_max)
        cls = {L: classify(r2[L], r2p[L], pos_min, con_max) for L in cands}
        fb = {L: counts(cls[L]) for L in cands}
        deciding = {L: fb[L]["score"] for L in cands}
    best = min(cands, key=lambda L: (-deciding[L], -links[L], L))
    outside = {L: s["score"] for L, s in scores.items() if not s["candidate"] and s["score"] > deciding[best]}
    return {"layer": best, "score": deciding[best], "fallback_used": fb is not None, "candidates": cands,
            "thresholds": thr, "head_classes": cls[best], "layer_scores": scores, "fallback_scores": fb,
            "non_candidates_with_larger_score": outside}


def recompute(raw_path, table, seq_len, key_min, query_min):
    sys.path.insert(0, "/home/user/dauegoodfire")
    from dauerfeuer import measure  # noqa: E402

    z = np.load(raw_path)
    T = seq_len
    idx = np.arange(T)
    mask = (idx[None, :] <= idx[:, None]) & (idx[None, :] >= key_min) & (idx[:, None] >= query_min)
    t = idx[:, None].repeat(T, 1); s = idx[None, :].repeat(T, 0)
    G_d = measure.cell_gram(measure.distance_cells(mask)); Gp_d = measure.gram_pinv(G_d)
    G_p = measure.factor_gram(mask, [((t - s).clip(0, None), T), (s, T)]); Gp_p = measure.gram_pinv(G_p)
    worst = 0.0
    for L in z["layers"]:
        pre = f"L{int(L)}_primary_"
        sd, sk, sq, nd = (z[pre + k] for k in ("sum_dist", "sum_key", "sum_sq", "n_docs"))
        a = measure.cv_r2_cells(sd, sq, nd, G_d, Gp_d)
        b = measure.cv_r2_cells(np.concatenate([sd, sk], -1), sq, nd, G_p, Gp_p)
        ta = np.array([as_float(v) for v in table[str(int(L))]["r2_dist"]])
        tb = np.array([as_float(v) for v in table[str(int(L))]["r2_pos"]])
        worst = max(worst, float(np.nanmax(np.abs(a - ta))), float(np.nanmax(np.abs(b - tb))))
    return worst


def main():
    rec = json.load(open(sys.argv[1]))
    table = rec["table"]
    res = choose(table, int(rec["n_layers"]))
    print(json.dumps({k: v for k, v in res.items() if k != "layer_scores"}, indent=1))
    print("layer  pos con mixed score links  cand")
    for L, s in res["layer_scores"].items():
        print(f"{L:5d} {s['n_positional']:4d} {s['n_content']:3d} {s['n_mixed']:5d} {s['score']:5d} "
              f"{s['links_per_1k_sum']:7.1f} {'*' if s['candidate'] else ''}")
    if len(sys.argv) > 2:
        w = recompute(sys.argv[2], table, int(rec["seq_len"]), 1, int(rec["min_query_pos"]))
        print("max |table - recomputed| r2_dist/r2_pos:", w)


if __name__ == "__main__":
    main()
