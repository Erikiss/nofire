"""Estimation on a single window, always with frozen IDs and comparison groups."""

from __future__ import annotations

import numpy as np

from .communities_llama import D_MLP
from .communities_null import curveball, hs
from .communities_selection import (OUTCOMES, TARGETS, controls, counts, incidence, letter_profiles,
                                    similarity, valid_mask)
from .communities_stats import (ALPHA, Partial, accounts, history_columns, holm, intervals, pvalue,
                                variant_rows)
from .entropie_stats import interval

H_MIN = 0.3


def check_bridge(win, ll, w):
    mask = ll["identical"] & ll["exact"]
    n = w @ mask.sum(1)
    x, y = np.where(mask, win.native["h"], 0.), np.where(mask, ll["h"], 0.).astype(float)

    def cov(a, b):
        return w @ (a * b).sum(1) - (w @ a.sum(1)) * (w @ b.sum(1)) / n

    with np.errstate(divide="ignore", invalid="ignore"):
        r = cov(x, y) / np.sqrt(cov(x, x) * cov(y, y))
    if not np.isfinite(r[0]) or r[0] < H_MIN:
        raise ValueError(f"Failed entropy bridge check: r={r[0]}")
    return dict(identical=int(mask.sum()), exact=int(ll["exact"].sum()), correlation=interval(r))


def _stack(cols):
    return np.stack(list(cols), axis=-1)


def _shift(a, lag):
    out = np.zeros_like(a)
    out[:, lag:] = a[:, :-lag]
    return out


def panels(win, ll, x):
    """Use a common support for each comparison with the current state."""
    base = controls(win, ll)
    valid = valid_mask(base)
    yield "alle", valid, base, x
    yield "exakt", valid & ll["exact"], base, x
    yield "ohne_overlap", valid & ~win.overlap[:, None], base, x
    common = valid & _shift(valid, 1) & _shift(valid, 2)
    yield "zeitgleich", common, base, x
    for lag in (1, 2):
        moved = {k: _shift(v, lag) if k.startswith("Llama") else v for k, v in base.items()}
        yield f"lag{lag}", common, moved, _shift(x, lag)
    donors, ok = variant_rows(win.groups, win.bootstrap_seed)
    other = {k: v[donors] if k.startswith("Llama") else v for k, v in base.items()}
    yield "tausch", valid & valid[donors] & ok[:, None], other, x[donors]


def _controlled(windows, key, sign, p):
    """Do not infer a null effect from an unestimable document swap."""
    main = windows["alle"]
    if main is None or not p <= ALPHA or np.sign(main["value"]) != sign:
        return False
    if key.startswith("zwischen_"):
        return True  # Document composition has no token-local timing hypothesis.
    now, one, two, swap = (windows[k] for k in ("zeitgleich", "lag1", "lag2", "tausch"))
    if not all([now, one, two, swap]) or swap["lo"] is None:
        return False
    return (max(abs(one["value"]), abs(two["value"])) < abs(now["value"])
            and swap["lo"] <= 0 <= swap["hi"])


def main_effects(win, ll, x, selected, w, confirm):
    y = _stack(o[k] for o in win.outcomes.values() for k in OUTCOMES)
    results = {r["id"]: {str(seed): {k: {} for k in TARGETS} for seed in win.outcomes}
               for r in selected}
    for label, valid, base, signal in panels(win, ll, x):
        if not confirm and label != "alle":
            continue
        values = Partial(valid, base, y, w).score(signal)
        gap = Partial(valid, base, y[..., [i for i in range(y.shape[-1]) if i % 6 < 2]],
                      w, between=True).score(signal)
        for i, seed in enumerate(win.outcomes):
            for j, key in enumerate(TARGETS):
                scores = values[..., i*6+j] if j < 6 else gap[..., 2*i+j-6]
                if confirm and label == "alle":
                    adj = holm([pvalue(a) for a in scores.T])
                for col, row in enumerate(selected):
                    target = results[row["id"]][str(seed)][key]
                    target[label] = interval(scores[:, col])
                    if confirm and label == "alle":
                        target["holm"] = float(adj[col]) if np.isfinite(adj[col]) else None
    if confirm:
        for row in selected:
            for rec in results[row["id"]].values():
                for k, target in rec.items():
                    target["confirmed"] = bool(_controlled(target, k, row["signs"][k],
                                                          target["holm"] or 1.))
    return results


def ledger_models(y, valid, base, ids, strength, n, labels, w):
    context = dict(zip(ids, np.moveaxis(strength, -1, 0)))
    refs, statements = history_columns(ids, n)
    both = {**base, **context}
    # A distinct model for end balances avoids conditioning a current token on the future.
    specs = {"Kontrollen": (base, base), "Communities": (both, both),
             "Verweise": ({**both, **refs}, {**both, **statements})}
    fits = {name: accounts(y, inside, outside, valid, labels, w)
            for name, (inside, outside) in specs.items()}
    changes = {}
    for question, pre, post in (("F1", "Kontrollen", "Communities"), ("F7", "Communities", "Verweise")):
        for part in ("unexplained", "unassigned"):
            a, b = (fits[key] and fits[key][part] for key in (pre, post))
            level = "within" if part == "unexplained" else "between"
            added = fits[post] and fits[pre] and (fits[post][level].keys() - fits[pre][level].keys())
            changes[question + "_" + part] = (interval(a - b) if added and a is not None
                                               and b is not None else None)
    return dict(models=intervals(fits), changes=changes)


def books(win, ll, selected, n, x, w):
    """All three scales, all seeds. Repeat the principal accounts on both subpopulations."""
    result = {}
    labels = win.labels
    for gamma in sorted({r["gamma"] for r in selected}):
        take = [i for i, r in enumerate(selected) if r["gamma"] == gamma]
        ids = [selected[i]["id"] for i in take]
        records = result[str(gamma)] = {}
        for label, valid, base, _ in panels(win, ll, x):
            if label == "zeitgleich":
                break
            by_seed = records[label] = {}
            for seed, o in win.outcomes.items():
                by_seed[str(seed)] = {k: ledger_models(o[k], valid, base, ids, x[..., take],
                                                       n[..., take], labels, w) for k in OUTCOMES[:2]}
    return result


def feature_probes(win, base, valid, x, selected, w, confirm):
    """Selection association plus held-out partial correlations conditional on each feature."""
    records = {}
    y = _stack(o[k] for o in win.outcomes.values() for k in OUTCOMES[:4])
    structural = {k: v for k, v in base.items() if k not in ("wortinneres", "wiederholung")}
    flags = Partial(valid, structural, _stack(win.kinds.values()), w).score(x)
    for k in [*win.kinds, "Buchstaben"]:
        cols = [i for i, r in enumerate(selected) if k in r["reasons"]]
        if not cols:
            continue
        rec = records[k] = {}
        if k == "Buchstaben":
            profile = letter_profiles(valid, base, win, x[..., cols], w)
            target = letter_profiles(valid, base, win, y[..., 2::4], w)
            extra = {chr(97+i): win.letters[..., i] for i in range(26)}
        else:
            extra = {k: win.kinds[k]}
        if confirm:
            adjusted = Partial(valid, {**base, **extra}, y, w).score(x)
        for s, seed in enumerate(win.outcomes):
            if k == "Buchstaben":
                link = similarity(profile, target[..., s:s+1])
            else:
                link = flags[:, cols, list(win.kinds).index(k)]
            if confirm:
                corrected = [holm([pvalue(a) for a in adjusted[..., 4*s+j].T]) for j in range(4)]
            for i, c in enumerate(cols):
                cid = selected[c]["id"]
                r = rec.setdefault(cid, {})[str(seed)] = dict(link=interval(link[:, i]))
                if confirm:
                    for j, key in enumerate(OUTCOMES[:4]):
                        p = corrected[j][c]
                        r[key] = dict(r=interval(adjusted[:, c, 4*s+j]),
                                      holm=float(p) if np.isfinite(p) else None)
    return records


def compare(r, single, step, matches, shuffled):
    """Paired differences of absolute partial correlations. Null groups are not documents."""
    def null(a):
        pool = np.abs(a)
        ok = np.isfinite(pool)
        mean = np.divide(np.nansum(pool, axis=1), ok.sum(1), out=np.full(len(r), np.nan),
                         where=ok.any(1))
        return dict(mean=interval(mean), advantage=interval(np.abs(r) - mean),
                    distribution=[interval(v) for v in pool.T],
                    tail=float((1 + (pool[0, ok[0]] >= abs(r[0])).sum()) / (1 + ok[0].sum()))
                    if ok[0].any() and np.isfinite(r[0]) else None)

    return dict(community=interval(r), single=interval(single), step=interval(step),
                advantage=interval(np.abs(r) - np.abs(single)),
                nonlinear=interval(np.abs(step) - np.abs(r)),
                matched=null(matches), curveball=null(shuffled))


def emergence(win, ll, matrix, valid, base, n, x, selected, primary, w):
    result = {}
    rng = np.random.default_rng(win.bootstrap_seed)
    y = _stack(o[k] for o in win.outcomes.values() for k in OUTCOMES)
    within = Partial(valid, base, y, w)
    between = Partial(valid, base, y[..., [i for i in range(y.shape[-1]) if i % 6 < 2]], w, True)
    for c, row in enumerate(selected):
        cid = row["id"]
        requested = [(s, str(seed), j, k) for s, seed in enumerate(win.outcomes)
                     for j, k in enumerate(TARGETS) if primary[cid][str(seed)][k]["confirmed"]]
        if not requested:
            continue
        out = result[cid] = {}
        members = row["members"]
        best = sorted({row["best"][k] for _, _, _, k in requested} - {None})
        grid = sorted({row["m"][k] for _, _, _, k in requested} - {None})
        comp = [x[..., c], np.zeros_like(x[..., c])]
        comp.extend(matrix[:, neuron].toarray().reshape(valid.shape) for neuron in best)
        comp.extend(n[..., c] >= m for m in grid)
        start = len(comp)
        matched = counts(matrix, valid.shape, row["matches"]) / len(members)
        comp.extend(np.moveaxis(matched, -1, 0))
        end = len(comp)
        comp.extend(curveball(ll["top"], members, rng, controls=row["matches"]))
        probes = _stack(comp)
        a, b = within.score(probes), between.score(probes)
        for s, seed, j, k in requested:
            values = a[..., 6*s+j] if j < 6 else b[..., 2*s+j-6]
            neuron, m = row["best"][k], row["m"][k]
            single = 2 + best.index(neuron) if neuron is not None else 1
            step = 2 + len(best) + grid.index(m) if m is not None else 1
            out.setdefault(seed, {})[k] = dict(neuron=neuron, m=m, **compare(
                values[:, 0], values[:, single], values[:, step], values[:, start:end], values[:, end:]))
    return result


def secondary(win, ll, matrix, valid, base, selected, x, w):
    """Layer-specific shares, standardized activations and cross-validated HS."""
    y = _stack(o[k] for o in win.outcomes.values() for k in OUTCOMES[:4])
    design = Partial(valid, base, y, w)
    details = {}
    for c, row in enumerate(selected):
        layers = {}
        for gid in row["members"]:
            layers.setdefault(gid // D_MLP, []).append(gid)
        cols = counts(matrix, valid.shape, list(layers.values())) / [len(g) for g in layers.values()]
        signals = np.concatenate([ll["z"][..., c:c+1], cols], axis=2)
        r = design.score(signals)
        details[row["id"]] = {
            str(seed): {key: {label: interval(r[:, i, s*4+j]) for i, label in
                              enumerate(["z", *(f"L{l}" for l in layers)])}
                        for j, key in enumerate(OUTCOMES[:4])}
            for s, seed in enumerate(win.outcomes)}
    sites = {}
    for gamma in sorted({r["gamma"] for r in selected}):
        subset = x[..., [r["gamma"] == gamma for r in selected]]
        sites[str(gamma)] = {}
        for seed in win.outcomes:
            scores = {k: hs(subset, v, valid, w) for k, v in win.heads[seed].items()}
            scores["mean"] = np.mean([v["hs"] for v in scores.values()], axis=0)
            sites[str(gamma)][str(seed)] = intervals(scores)
    return details, sites


def analyze(win, ll, selection, w, rules=None):
    selected = selection["selected"]
    ids = [r["id"] for r in selected]
    matrix = incidence(ll["top"])
    base = controls(win, ll)
    valid = valid_mask(base)
    n = counts(matrix, valid.shape, [row["members"] for row in selected])
    x = n / [len(row["members"]) for row in selected]
    confirm = rules is not None
    primary = main_effects(win, ll, x, selected, w, confirm)
    result = dict(primary=primary, features=feature_probes(win, base, valid, x, selected, w, confirm))
    if confirm:
        from .communities_rules import simulate

        result["books"] = books(win, ll, selected, n, x, w)
        result["emergence"] = emergence(win, ll, matrix, valid, base, n, x, selected, primary, w)
        result["layers"], result["hs"] = secondary(win, ll, matrix, valid, base, selected, x, w)
        result["rules"] = simulate(win, valid, base, ids, x, rules, w)
    else:
        from .communities_selection import examples

        result["examples"] = {cid: examples(win, x[..., j], valid) for j, cid in enumerate(ids)}
    return result
