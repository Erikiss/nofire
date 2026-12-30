"""Native, pre-RoPE CPU controls on the first block of documents. No A2 readout."""

from __future__ import annotations

from hashlib import sha256

import numpy as np
import torch

from . import measure, precision
from .entropie_stats import draws, interval
from .fliessgleichgewicht_mass import Lag, Pairs, cross, match, skew

GROUPS, WIDTH = 8, 10
RATES = (7, 30, 70)
REPS = 2000


def _reversible(ids, rng):
    """Stationary walk on the symmetrized token multigraph, including self-loops."""
    a, b = ids[:, :-1].ravel(), ids[:, 1:].ravel()
    src, dst = np.r_[a, b], np.r_[b, a]
    # Uniform edge starts sample tokens proportionally to their degree. Uniform
    # outgoing edges then make pi(i) P(i,j) proportional to the undirected count.
    degree = np.bincount(src)
    start = degree.cumsum() - degree
    neighbours = dst[np.argsort(src, kind="stable")]
    result = np.empty_like(ids)
    result[:, 0] = rng.choice(src, size=len(ids))
    for i in range(1, ids.shape[1]):
        prev = result[:, i-1]
        result[:, i] = neighbours[start[prev] + rng.integers(degree[prev])]
    return result


def _estimates(grams, pairs, weights):
    """Equal weight per head and draw. Use the same metric with and without the diagonal."""
    if not grams:
        return dict(naive=None, corrected=None)
    g = np.mean(grams, axis=0)
    return dict(naive=float(g.sum() / pairs.n.sum()**2),
                corrected=interval(cross(g, pairs.n, weights)))


def _views(data, x, artificial, side, seed):
    """Native linear outputs, or paired random projections of the same width."""
    ad = data.adapter
    if side != "random":
        read = ad.native_q if side == "q" else ad.native_k
        real, other = (read(torch.from_numpy(v)).numpy() for v in (x, artificial))
    for h in range(ad.geometry.n_q_heads):
        if side == "random":
            rng = np.random.default_rng([seed, 1, h])
            w = rng.standard_normal((x.shape[-1], ad.geometry.d_head), dtype=np.float32)
            yield x @ w, artificial @ w, x
        else:
            yield real[:, :, h], other[:, :, h], real[:, :, h]


def _panel(side, views, pairs, shuffle, weights, seed):
    all_pairs = pairs["real"]
    continuous = {**pairs, "shuffled": all_pairs, "markov": all_pairs}
    cells = {str(r): (r, all_pairs) for r in RATES}
    cells.update({name + "_70": (70, p) for name, p in pairs.items() if name != "real"})
    grams = {k: [] for k in continuous}
    groups = {k: [] for k in cells}
    skewness = []
    for h, (real, other, source) in enumerate(views):
        shuffled = real[np.arange(len(real))[:, None], shuffle]
        for name, p in continuous.items():
            if np.count_nonzero(p.n) < 2:
                continue
            values = {"shuffled": shuffled, "markov": other}.get(name, real)
            grams[name].append(Lag(values, p, binary=False).gram())

        # Directions stay fixed across rates and contexts. The ranks use only
        # distinct token positions taking part in a valid adjacent pair.
        rng = np.random.default_rng([seed, 2, ("q", "k", "random").index(side), h])
        w = rng.standard_normal((source.shape[-1], GROUPS * WIDTH), dtype=np.float32)
        scores = source @ w
        for name, (rate, p) in cells.items():
            if np.count_nonzero(p.n) < 2:
                continue
            counts = np.full(GROUPS * WIDTH, round(len(p.tokens) * rate / 100))
            values = match(p.take(scores), counts)
            for group in np.split(values, GROUPS, axis=1):
                groups[name].append(Lag(group, p).gram())
                if name == "70":
                    skewness.extend(skew(group.reshape(*real.shape[:2], WIDTH), weights[:1])[0])

    # Variance across panel x rate, before averaging the panels.
    strength = np.array([[cross(g, all_pairs.n, weights[:1])[0] for g in groups[str(r)]] for r in RATES])
    eta = strength.mean(1).var() / strength.var() if strength.var() > 0 else None
    finite = np.asarray(skewness)[np.isfinite(skewness)]
    return dict(continuous={k: _estimates(gs, continuous[k], weights) for k, gs in grams.items()},
                groups={k: _estimates(gs, cells[k][1], weights) for k, gs in groups.items()},
                rate_eta_squared=None if eta is None else float(eta),
                skew_70=dict(n=len(finite), mean=float(finite.mean()) if len(finite) else None,
                             std=float(finite.std()) if len(finite) else None))


def probe(data, batch_docs=2):
    """Descriptive replication using only offset zero and fixed native CPU weights."""
    n, seed = data.cfg.eval.block_docs, data.cfg.eval.bootstrap_seed
    ids, x = data.ids[0][:n], data.x[0][:n]
    if (batch_docs < 1 or n < 2 or len(ids) != n or ids.shape[1] < 2
            or x.shape[:2] != ids.shape or data.adapter.device.type != "cpu"):
        raise ValueError("Need the configured CPU block of complete documents")
    walk = _reversible(ids, np.random.default_rng(seed))
    shuffle = np.random.default_rng([seed, 3]).permuted(
        np.broadcast_to(np.arange(ids.shape[1]), ids.shape), axis=1)
    weights = (draws(n, REPS, seed) * n).round()
    pairs = {"real": Pairs(np.ones_like(ids, bool))}
    for name in ("wortinneres", "ausserhalb"):
        pairs[name] = Pairs(data.conditions[0][name][:n])

    result = dict(documents=n, seed=seed, offset=0, width=data.adapter.geometry.d_head,
                  groups_per_head=GROUPS, group_width=WIDTH, rates_percent=list(RATES),
                  markov_sha256=sha256(walk.astype("<i8").tobytes()).hexdigest(),
                  pairs={k: int(p.n.sum()) for k, p in pairs.items()})
    with precision.measurement_mode():
        synthetic = np.empty(x.shape, dtype=np.float32)
        for sl, block in measure.batches(torch.from_numpy(walk).long(), batch_docs, data.adapter.device):
            synthetic[sl] = data.adapter.capture_x(data.model, block).numpy()
        if not np.isfinite(synthetic).all():
            raise ValueError("Non-finite layer input on the reversible control")
        for side in ("q", "k", "random"):
            views = _views(data, x, synthetic, side, seed)
            result[side] = _panel(side, views, pairs, shuffle, weights, seed)
    return result
