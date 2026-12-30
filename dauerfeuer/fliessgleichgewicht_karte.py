"""CPU state map, paired null readers, pathway comparison and conditional replacement."""
from __future__ import annotations

import numpy as np

from .entropie_stats import SIDES, interval
from .fliessgleichgewicht_ersatz import gains
from .fliessgleichgewicht_mass import Pairs, Lag, cross, match, ratio, skew
from . import fliessgleichgewicht_teile as parts
from .utils import log


def panels(w, seed, side, head):
    """Share directions across offsets, conditions and starts. No output basis enters."""
    rng = np.random.default_rng([seed, SIDES.index(side), head, 13])
    unit = w / np.maximum(np.linalg.norm(w, axis=1, keepdims=True), np.finfo(np.float32).tiny)
    def gaussian(shape):
        return rng.standard_normal(shape, dtype=np.float32)

    return gaussian(w.shape), gaussian((len(w), len(w))) @ unit, gaussian(w.shape)


def _matched(scores, p, counts):
    return match(p.take(scores), counts)


def _rate(x, p, dense):
    a = (x > 0)
    by_token = a.mean(1)
    rate = np.bincount(p.doc, weights=by_token, minlength=len(p.n))
    if dense.any():
        d = np.bincount(p.doc, weights=a[:, dense].mean(1), minlength=len(p.n))
    else:
        d = np.full(len(p.n), np.nan)
    return np.stack([rate, d])


class Pool:
    """Accumulate Gram matrices over heads before multiplying by bootstrap weights."""

    def __init__(self, p):
        self.p = p
        self.n = np.zeros(2, int)
        self.grams = np.zeros((2, 3, len(p.n), len(p.n)))
        self.rate = np.zeros((2, len(p.n)))

    def add(self, rates, grams):
        for i, r in enumerate(rates):
            if np.isfinite(r).all():
                self.rate[i] += r
                self.n[i] += 1
                self.grams[i] += grams[i]

    def samples(self, w):
        result = {}
        for i, name in enumerate(("all", "dense")):
            if not self.n[i]:
                continue
            g = self.grams[i] / self.n[i]
            a, r, m = [cross(matrix, self.p.n, w) for matrix in g]
            rate = ratio(w @ self.rate[i], self.n[i] * (w @ self.p.count))
            result[name] = dict(rate=rate, strength=a, random=r, mixture=m, own=a-r, over_mix=a-m)
        return result


def _leading(lag):
    if len(lag.ids) < 2 or not lag.current.any():
        return []
    i, j = np.unravel_index(np.argmax(lag.current), lag.current.shape)
    return lag.ids[[i, j]].tolist()


def _directed(lag, lead):
    if not lead:
        return None
    if not np.isin(lead, lag.ids).all():
        return 0.
    i, j = np.searchsorted(lag.ids, lead)
    return float(lag.current[i, j])


def _average(samples, w):
    valid = [v for v in samples if np.isfinite(v[0])]
    return np.mean(valid, 0) if valid else np.full(len(w), np.nan)


def _put(z, r, ids, w):
    # Compute marginal skewness per neuron, then average, never pool unequal scales.
    real, null = skew(z[..., ids], w), skew(r[..., ids], w)
    ok = np.isfinite(real[0]) & np.isfinite(null[0])
    diff = real - null
    stats = [np.mean(x[:, ok], 1) if ok.any() else np.full(len(w), np.nan) for x in (real, null, diff)]
    return dict(neurons=np.flatnonzero(ids)[ok], real=real[0, ok], random=null[0, ok]), stats


def _v13_correlation(own, gain, w):
    names = [k for k in gain if k in own and np.isfinite([own[k][0], gain[k][0]]).all()]
    corr = np.full(len(w), np.nan)
    count = np.zeros(len(w), int)
    if names:
        x, y = (np.stack([a[k] for k in names], axis=0) for a in (own, gain))
        # The same condition must be observable on both axes of each resample.
        valid = np.isfinite(x) & np.isfinite(y)
        count = valid.sum(0)
        for a in (x, y):
            a[~valid] = 0
            a -= valid * (a.sum(0) / np.maximum(count, 1))
        corr = ratio((x*y).sum(0), np.sqrt((x*x).sum(0)*(y*y).sum(0)))
        corr[count < 3] = np.nan
    return dict(conditions={k: dict(own=interval(own[k]), gain=interval(gain[k])) for k in names},
                unavailable=sorted(set(gain)-set(names)), correlation=interval(corr),
                bootstrap_condition_counts=np.bincount(count[1:])), corr


def _odd(z, scores, p, dense):
    a = p.take(z[1::2][..., dense])
    b = _matched(scores[1::2][..., dense], p, (a > 0).sum(0))
    return Lag(a, p).gram() - Lag(b, p).gram()


def _across(blocks, p, w):
    """Search also for parts whose starting edge connects different heads."""
    if not blocks:
        return None, None
    labels = [item for ids, _ in blocks for item in ids]
    heads = np.array([h for h, i in labels])
    series = {}
    for o in (0, 1024):
        series[o] = [np.concatenate([block[o][i] for _, block in blocks], axis=-1) for i in range(3)]
    z, r, ref = series[0]
    selection = parts.select(z, Lag(z, p[0]), Lag(r, p[0]), Lag(ref, p[0]), heads)
    a, b, _ = series[1024]
    result, _ = parts.evaluate(a, b, p[1024], Lag(a, p[1024]), Lag(b, p[1024]), selection, w)
    result["columns_head_neuron"] = labels
    return result, parts.signature({o: series[o][0] for o in series}, selection["parts"])


def analyse_side(data, seed, arm, side, weights, split_weights):
    """One CPU side. No choices depend on any held-out test estimate."""
    w = weights
    offsets = (0, 1024)
    pairs = {o: {k: Pairs(v) for k, v in data.conditions[o].items()} for o in offsets}
    # Preserve missing cells instead of removing conditions after inspection.
    cfg = data.cfg
    pools, comparisons, candidates, signatures = {}, {}, [], {}
    fw = data.weights[seed, arm].side(side)
    masks = data.masks[seed, arm, side]
    across, checks, puts, records, paired = [], [], [], [], []
    if arm == "A2":
        target = {o: np.empty((*data.ids[o].shape, fw.n_heads, fw.dec.shape[-1]), np.float32) for o in offsets}
        train = {k: Pairs(v[::2]) for k, v in data.conditions[0].items() if k != "alle"}
        odd = {k: Pairs(data.conditions[1024][k][1::2]) for k, p in train.items()
               if np.count_nonzero(p.n) >= 2 and len(p.tokens) > data.x[0].shape[-1]}
        odd_grams = {k: [] for k in odd}

    for h, z in data.heads(seed, arm, side):
        dense = masks[h]
        dense_ids = np.flatnonzero(dense)
        directions = panels(fw.W[h].numpy(), seed, side, h)
        record = dict(head=h, head_class=data.classes[h], dense=dense_ids, windows={})
        lead = []
        blocks = {}
        for o in offsets:
            # Projection is invariant to token order. Threshold afresh under each condition.
            scores, mixtures = [data.x[o] @ v.T for v in directions[:2]]
            x = z[o]
            if arm == "A2":
                target[o][:, :, h] = x[..., dense] @ fw.dec[h].numpy()[dense]
                if o == 1024 and dense.any():
                    for k, p in odd.items():
                        if np.count_nonzero(p.n) >= 2:
                            odd_grams[k].append(_odd(x, scores, p, dense))
            detail = {}
            for name, p in pairs[o].items():
                if np.count_nonzero(p.n) < 2:
                    continue
                real = p.take(x)
                counts = (real > 0).sum(0)
                random = _matched(scores, p, counts)
                lag, null = Lag(real, p), Lag(random, p)
                mixed = Lag(_matched(mixtures, p, counts), p)
                grams = np.array([[a.gram(ids) for a in (lag, null, mixed)] for ids in (None, dense_ids)])
                rates = _rate(real, p, dense)
                for group in ("all", data.classes[h]):
                    key = o, group, name
                    if key not in pools:
                        pools[key] = Pool(p)
                    pools[key].add(rates, grams)
                if name == "alle" and o == 0:
                    lead = _leading(lag)
                    record["oriented_edge"] = lead
                a, b, c = [cross(g, p.n, w[:1])[0] for g in grams[0]]
                detail[name] = dict(rate=counts.sum()/real.size, strength=a, own=a-b, over_mix=a-c,
                                    signed=_directed(lag, lead))
                if name != "alle":
                    continue
                # The second random panel is only used by the common selection procedure.
                r = random.reshape(x.shape)
                ref = match((data.x[o] @ directions[2].T).reshape(-1, x.shape[-1]), counts).reshape(x.shape)
                record.setdefault("neuron_rates", {})[o] = counts / len(real)
                if o == 0:
                    sel = parts.select(x, lag, null, Lag(ref, p))
                    if sel["first"]:
                        candidates.append(dict(head=h, side=side, first=sel["first"],
                                               second=sel["second"], control=sel["control"]))
                    keep = sorted(set(sum([*sel["parts"], *sel["null_parts"]], [])))
                else:
                    result, contrast = parts.evaluate(x, r, p, lag, null, sel, w)
                    record["parts"] = result
                    checks.append(contrast)
                    if sel["second"]:
                        # Use exactly the union and head that enter the KA interaction test.
                        union = sel["first"] + sel["second"]
                        paired.append((h, int(dense[union].sum()), len(union),
                                       parts.excess(lag, null, union, w),
                                       parts.excess(lag, mixed, union, w), contrast))
                    signatures[h] = parts.signature(z, sel["parts"])
                    record["put"], values = _put(x, r, dense, w)
                    puts.append(values)
                if keep:
                    blocks[o] = [v[..., keep] > 0 for v in (x, r, ref)]
            record["windows"][o] = detail
        if keep:
            across.append(([(h, j) for j in keep], blocks))
        records.append(record)
        log(f"Flow {seed}/{arm}/{side}: head {h+1}/{len(masks)}")
    joint, sig = _across(across, {o: pairs[o]["alle"] for o in offsets}, w)
    if sig:
        signatures["across"] = sig
    v11 = _average(checks, w)
    put = [_average(s, w) for s in zip(*puts)]
    summary = dict(heads=records, across=joint, v11=interval(v11), n_v11=sum(int(np.isfinite(v[0])) for v in checks),
                   put=dict(zip(("real", "random", "delta"), map(interval, put))), windows={})
    if paired:
        hs, nd, size, own, delta, interference = zip(*paired)
        summary["paired"] = dict(heads=hs, dense=sum(nd), neurons=sum(size),
                                 own=interval(np.mean(own, 0)), over_mix=interval(np.mean(delta, 0)),
                                 v11=interval(np.mean(interference, 0)))
    for (o, group, name), pool in pools.items():
        values = pool.samples(w if o == 1024 else w[:1])
        result = {k: {metric: interval(v) for metric, v in row.items()} for k, row in values.items()}
        result["heads"] = pool.n
        summary["windows"].setdefault(o, {}).setdefault(group, {})[name] = result
        if o == 1024 and group == "all":
            comparisons[name] = values
    v13 = np.full(len(w), np.nan)
    if arm == "A2":
        y = {o: v.reshape(*v.shape[:2], -1) for o, v in target.items()}
        gain = gains(data.x, y, data.conditions, split_weights, cfg.eval.rrr_ridge)
        own = {k: cross(np.mean(gs, 0), odd[k].n, split_weights[:, 1::2]) for k, gs in odd_grams.items() if gs}
        summary["replacement"], v13 = _v13_correlation(own, gain, w)
        summary["replacement"]["ineligible_fit"] = sorted(set(train)-set(gain))
    return summary, comparisons, signatures, candidates, v11, v13
