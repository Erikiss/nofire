"""Exact token order statistics for a paired bootstrap over whole documents."""

import numpy as np


def median_tail(values: np.ndarray, counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the median and the top 1% contribution to the mean for each draw.

    Each row of counts specifies document multiplicities. Each document has the
    same number of tokens. Rank all tokens anew under those multiplicities and
    include exactly ceil(N / 100) tokens at the high end, even across ties.
    """
    values = np.asarray(values, dtype=np.float64)
    counts = np.asarray(counts)
    if values.ndim != 2 or not values.size or not np.isfinite(values).all():
        raise ValueError("Expected a finite, nonempty document by token array")
    docs, length = values.shape
    if (counts.ndim != 2 or counts.shape[1] != docs or not np.issubdtype(counts.dtype, np.integer)
            or (counts < 0).any() or (counts.sum(axis=1) != docs).any()):
        raise ValueError("Expected nonnegative integer multiplicities summing to the document count")
    counts = counts.astype(np.int64, copy=False)

    # Sort once. Keep document counts and sums at block boundaries so that
    # each draw needs to expand only the one block containing the target rank.
    n = values.size
    order = np.argsort(values, axis=None)[::-1]
    descending = values.ravel()[order]
    document = order // length
    width = 128
    blocks = (n + width - 1) // width
    index = (np.arange(n) // width + 1) * docs + document

    def prefix(weights=None):
        bins = np.bincount(index, weights=weights, minlength=(blocks + 1) * docs)
        return bins.reshape(-1, docs).cumsum(axis=0)

    def weighted(table, block):
        return np.einsum("ij,ij->i", table[block], counts)

    totals = prefix()
    rows = np.arange(len(counts))

    def select(rank, tail=False):
        # One-based rank. lo complete blocks contain strictly fewer tokens.
        lo = np.zeros_like(rows)
        hi = np.full_like(rows, blocks)
        while (hi - lo > 1).any():
            mid = (lo + hi) // 2
            below = weighted(totals, mid) < rank
            lo = np.where(below, mid, lo)
            hi = np.where(below, hi, mid)
        remaining = rank - weighted(totals, lo)
        # The rank is reached before any padding of the final block.
        pos = np.minimum(lo[:, None] * width + np.arange(width), n - 1)
        weights = counts[rows[:, None], document[pos]]
        cumulative = weights.cumsum(axis=1)
        if tail:
            used = np.clip(remaining[:, None] - cumulative + weights, 0, weights)
            return weighted(prefix(descending), lo) + (used * descending[pos]).sum(axis=1)
        offset = (cumulative >= remaining[:, None]).argmax(axis=1)
        return descending[pos[rows, offset]]

    median = select(n // 2 + 1)
    if n % 2 == 0:
        median = (select(n // 2) + median) / 2
    return median, select((n + 99) // 100, tail=True) / n
