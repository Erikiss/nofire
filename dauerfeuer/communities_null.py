"""Matched sets, degree-preserving nulls and cross-validated state similarity."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from .communities_llama import D_MLP, N_LAYERS

# neuron-communities 31b1720, neuron_communities/{config,graph/census}.py.
REPLICATES = 20
SWEEPS = 20
HUBS = {2: 4786, 3: 6390, 5: 7012, 6: 5866, 7: 6673, 9: 4255, 10: 11570, 11: 11321,
        12: 13860, 13: 4208, 16: 1241, 18: 7417, 20: 3972, 23: 306, 24: 5326,
        27: 8140, 29: 12010}


def _members(members):
    ids = np.asarray(members)
    if (ids.ndim != 1 or not ids.size or ids.dtype.kind not in "iu" or
            np.any(ids < 0) or np.any(ids >= N_LAYERS * D_MLP) or len(np.unique(ids)) != len(ids)):
        raise ValueError("Expected distinct global neuron IDs")
    return ids.astype(int)


def matched_sets(freq: np.ndarray, members: list[int], rng: np.random.Generator) -> list[list[int]]:
    """Greedy matching on window 0, with no reuse across sets or within a set."""
    ids = _members(members)
    freq = np.asarray(freq, dtype=float)
    if freq.shape != (N_LAYERS * D_MLP,) or not np.isfinite(freq).all() or (freq < 0).any():
        raise ValueError("Expected one nonnegative frequency per neuron")
    available = np.ones(len(freq), bool)
    available[ids] = False
    available[[layer * D_MLP + i for layer, i in HUBS.items()]] = False
    out = np.empty((REPLICATES, len(ids)), int)
    for j in rng.permutation(len(ids)):
        start = ids[j] // D_MLP * D_MLP
        pool = start + np.flatnonzero(available[start:start + D_MLP])
        if len(pool) < REPLICATES:
            raise ValueError("Insufficient controls in the member's layer")
        # Break frequency ties at random. Spread the closest remaining neighbours
        # randomly over replicates so the first null is not systematically closer.
        error = np.abs(freq[pool] - freq[ids[j]])
        threshold = np.partition(error, REPLICATES - 1)[REPLICATES - 1]
        near, tied = pool[error < threshold], pool[error == threshold]
        match = np.r_[near, rng.choice(tied, REPLICATES - len(near), replace=False)]
        out[:, j] = rng.permutation(match)
        available[match] = False
    return out.tolist()


def _trade(rows, rng):
    """Shuffle a row-packed binary matrix in place. -1 denotes an unused slot."""
    n, width = rows.shape
    half = n // 2
    if not half:
        return
    singles = (rows >= 0).sum(1) == 1
    for _ in range(SWEEPS):
        a, b = rng.permutation(n)[:2 * half].reshape(2, half)
        # A pair of singletons is equivalent to a fair swap of their first slots.
        both = singles[a] & singles[b]
        swap = both & (rng.random(half) < .5)
        i, j = a[swap], b[swap]
        rows[i, 0], rows[j, 0] = rows[j, 0], rows[i, 0]
        a, b = a[~both], b[~both]
        if not a.size:
            continue
        left, right = rows[a], rows[b]
        common = left[:, :, None] == right[:, None, :]
        pair = np.column_stack((left, right))
        free = (pair >= 0) & ~np.column_stack((common.any(2), common.any(1)))
        # Randomly permute the symmetric difference within each pair. Keeping
        # the free slots fixed preserves both degrees and all shared columns.
        key = rng.random(pair.shape)
        key[~free] = 2
        shuffled = np.take_along_axis(pair, key.argsort(axis=1), axis=1)
        pair[free] = shuffled[np.arange(2 * width) < free.sum(1, keepdims=True)]
        rows[a], rows[b] = pair[:, :width], pair[:, width:]


def curveball(top: np.ndarray, members: list[int], rng: np.random.Generator,
              controls: list[list[int]] | None = None) -> Iterator[np.ndarray]:
    """Trade per layer, conditioning on columns outside the frozen comparison pool.

    Inputs are global top-k IDs [document, time, layer, rank]. Restricting trades
    to the nonempty rows of the submatrix leaves all other positions untouched.
    With no supplied controls the entire member layer participates.
    """
    ids = _members(members)
    pool = None if controls is None else _members(np.asarray(controls).ravel())
    if pool is not None and np.intersect1d(pool, ids).size:
        raise ValueError("Controls must exclude the community")
    matrices = []
    for layer in np.unique(ids // D_MLP):
        base = layer * D_MLP
        slots = top[:, :, layer, :].reshape(-1, top.shape[-1]).astype(np.int32) - base
        if (slots < 0).any() or (slots >= D_MLP).any():
            raise ValueError("Wrong layer in the top-k IDs")
        # Reserve the last lookup entry for padding (-1).
        member = np.zeros(D_MLP + 1, bool)
        member[ids[ids // D_MLP == layer] - base] = True
        if pool is not None:
            allowed = member.copy()
            allowed[pool[pool // D_MLP == layer] - base] = True
            slots[~allowed[slots]] = -1
        index = np.flatnonzero((slots >= 0).any(1))
        packed = np.sort(slots[index], axis=1)[:, ::-1].copy()
        if ((packed[:, 1:] >= 0) & (np.diff(packed, axis=1) == 0)).any():
            raise ValueError("Duplicate neuron in a binary row")
        matrices.append((index, packed, member))
    for _ in range(REPLICATES):
        counts = np.zeros(top.shape[0] * top.shape[1], int)
        for index, packed, member in matrices:
            rows = packed.copy()
            _trade(rows, rng)
            counts[index] += member[rows].sum(1)
        yield counts.reshape(top.shape[:2]) / len(ids)


def _errors(train, test, x, y):
    """Held-out SSE and SST, pooled over target coordinates, for one fold."""
    g = train[:, x, x].copy()
    ridge = 1e-6 * g.trace(axis1=1, axis2=2) / g.shape[1] + 1e-12
    diagonal = np.arange(g.shape[1])
    g[:, diagonal, diagonal] += ridge[:, None]
    w = np.linalg.solve(g, train[:, x, y])
    sst = test[:, y, y].trace(axis1=1, axis2=2)
    sse = sst + (w * (test[:, x, x] @ w - 2 * test[:, x, y])).sum((1, 2))
    return np.column_stack((sse, sst))


def hs(x: np.ndarray, y: np.ndarray, valid: np.ndarray, weights: np.ndarray) -> dict:
    """One HS site, with document folds and a full ridge refit per document draw.

    BurnyCoder a11184d, src/vmi/grader/metrics.py (folds, ridge_map, cv_r2,
    site_score). All copies of a document stay together in the same fold.
    """
    docs = len(valid)
    if (x.ndim != 3 or y.ndim != 3 or x.shape[:2] != valid.shape or y.shape[:2] != valid.shape
            or weights.ndim != 2 or weights.shape[1] != docs or valid.dtype != bool):
        raise ValueError("Inconsistent state, mask or bootstrap shapes")
    if not x.shape[2] or not y.shape[2] or not valid.any():
        return {k: np.full(len(weights), np.nan) for k in ("forward", "reverse", "hs")}
    # Document moments suffice for every training and held-out sum of squares.
    z = np.concatenate((x, y, valid[..., None]), axis=2, dtype=np.float64)
    # Translation cancels in the fold-specific centring. Use an observed origin
    # so even a large constant coordinate has exactly zero second moment.
    z[..., :-1] -= z.reshape(-1, z.shape[-1])[valid.argmax(), :-1].copy()
    z[~valid] = 0
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite states at a valid position")
    gram = z.transpose(0, 2, 1) @ z
    p = z.shape[2]
    del z
    counts = np.rint(weights * docs)
    total = (counts @ gram.reshape(docs, -1)).reshape(-1, p, p)
    n = total[:, -1, -1]
    good = n > 0
    left, right = slice(None, x.shape[2]), slice(x.shape[2], None)
    errors = np.zeros((2, len(weights), 2))
    for fold in np.array_split(np.random.default_rng(0).permutation(docs), 5):
        if not len(fold):
            continue
        held = (counts[:, fold] @ gram[fold].reshape(len(fold), -1)).reshape(-1, p, p)
        fit = total - held
        size = fit[:, -1, -1]
        good &= size > 0
        mu = fit[:, :-1, -1:] / np.maximum(size[:, None, None], 1)
        train = fit[:, :-1, :-1] - mu * fit[:, -1:, :-1]
        # SST also uses the training mean in the test fold.
        shift = mu * held[:, -1:, :-1]
        test = (held[:, :-1, :-1] - shift - shift.transpose(0, 2, 1)
                + mu * mu.transpose(0, 2, 1) * held[:, -1:, -1:])
        errors[0] += _errors(train, test, left, right)
        errors[1] += _errors(train, test, right, left)
    sse, sst = errors.transpose(2, 0, 1)
    loss = np.divide(sse, sst, out=np.ones_like(sse), where=sst > 1e-12 * n)
    forward, reverse = np.clip(1 - loss, 0, 1)
    both = forward + reverse
    score = np.divide(2 * forward * reverse, both, out=np.zeros_like(both), where=both > 0)
    return {name: np.where(good, a, np.nan)
            for name, a in (("forward", forward), ("reverse", reverse), ("hs", score))}
