"""Whitened one-step area, estimated with products across distinct documents."""
from __future__ import annotations

import numpy as np

from .rrr import METRIC_EIG_REL


class Pairs:
    """Keep both endpoints, never stitch the remaining tokens together."""

    def __init__(self, mask):
        edge = mask[:, :-1] & mask[:, 1:]
        self.n = edge.sum(1)
        self.tokens = np.flatnonzero(np.pad(edge, ((0, 0), (0, 1))) | np.pad(edge, ((0, 0), (1, 0))))
        self.left = np.searchsorted(self.tokens, np.flatnonzero(np.pad(edge, ((0, 0), (0, 1)))))
        self.right = self.left + 1
        self.slices = [slice(int(i-j), int(i)) for i, j in zip(self.n.cumsum(), self.n)]
        self.doc = self.tokens // mask.shape[1]
        self.count = np.bincount(self.doc, minlength=len(mask))

    def take(self, x):
        return x.reshape(-1, x.shape[-1])[self.tokens]


def ratio(x, y):
    return np.divide(x, y, out=np.full(np.broadcast_shapes(np.shape(x), np.shape(y)), np.nan), where=y > 0)


def cross(gram, n, weights):
    """Row r is one resampling of document IDs. All copies of ID i share a diagonal."""
    w = np.asarray(weights, dtype=np.float64)
    g = gram.copy()
    np.fill_diagonal(g, 0)
    wn = w * n
    den = wn.sum(1)**2 - (wn**2).sum(1)
    return ratio(np.einsum('ij,ij->i', w @ g, w), den)


def inverse_root(cov):
    values, vectors = np.linalg.eigh(cov)
    live = values > METRIC_EIG_REL * values.max(initial=0)
    return vectors[:, live] / np.sqrt(values[live])


class Lag:
    """Per-document signed area sums and pooled covariance of the two endpoints.

    Input: a full [doc, time, channel] array or the selected token rows in order.
    Drop constant columns only in the numerical work, retaining original indices.
    """

    def __init__(self, z, pairs, *, binary=True):
        x = pairs.take(z) if z.ndim == 3 else z
        if not len(x) or len(x) != len(pairs.tokens):
            raise ValueError("Need exactly the selected endpoints of at least one edge")
        if binary:
            x = x > 0
        self.ids = np.flatnonzero(x.max(0) != x.min(0))
        # Binary sufficient statistics are exact integers at the grid's window size.
        x = np.ascontiguousarray(x[:, self.ids], dtype=np.float32 if binary else np.float64)
        self.n = pairs.n
        d = x.shape[1]
        a = np.zeros((len(self.n), d, d))
        cov = np.zeros((d, d))
        for i in np.flatnonzero(self.n):
            sl = pairs.slices[i]
            l, r = x[pairs.left[sl]], x[pairs.right[sl]]
            u, v = l.sum(0, dtype=float), r.sum(0, dtype=float)
            # One symmetric centre per document, including at run boundaries.
            mean = (u + v) / (2 * self.n[i])
            lag = (l.T @ r).astype(float) - np.outer(u, mean) - np.outer(mean, v)
            a[i] = (lag - lag.T) * .5
            cov += (l.T @ l + r.T @ r) * .5 - self.n[i] * np.outer(mean, mean)
        self.area = a
        self.current = a.sum(0) / self.n.sum()
        self.cov = cov / self.n.sum()

    def gram(self, indices=None):
        """Frobenius products in the supported whitened subspace, no ridge."""
        use = np.arange(len(self.ids)) if indices is None else np.flatnonzero(np.isin(self.ids, indices))
        w = inverse_root(self.cov[np.ix_(use, use)])
        a = self.area if len(use) == len(self.ids) else self.area[:, use][:, :, use]
        x = (w.T @ a @ w).reshape(len(self.n), -1)
        return x @ x.T

    def edges(self, size):
        """Signed cross-document estimates of squared raw current per neuron pair."""
        a = self.area
        e = np.zeros((size, size))
        e[np.ix_(self.ids, self.ids)] = ratio(a.sum(0)**2 - np.einsum('ijk,ijk->jk', a, a),
                                             self.n.sum()**2 - self.n @ self.n)
        return e


def flow(z, mask, *, binary=True):
    pairs = Pairs(mask)
    if np.count_nonzero(pairs.n) < 2:
        return np.nan
    lag = Lag(z, pairs, binary=binary)
    return cross(lag.gram(), pairs.n, np.ones((1, len(z))))[0]


def match(scores, counts):
    """Threshold fixed random projections using unordered marginal counts only.

    Use float64 gaps and exact ranks, resolving a tie by a fixed independent draw.
    A fully active unit gets an arbitrary offset which does not affect differences.
    """
    result = np.zeros(scores.shape, dtype=np.float32, order="F")
    scores = np.asfortranarray(scores)
    for j in np.flatnonzero(counts):
        col = scores[:, j].astype(float)
        k = len(col) - int(counts[j])
        if k == 0:
            result[:, j] = col - col.min() + 1
            continue
        low, high = np.partition(col, [k-1, k])[k-1:k+1]
        result[:, j] = np.maximum(col - (low + high) / 2, 0)
        if low == high:
            tied = np.flatnonzero(col == high)
            need = counts[j] - np.count_nonzero(result[:, j])
            idx = np.random.default_rng(j).choice(tied, need, replace=False)
            result[idx, j] = np.finfo(np.float32).eps
    if not np.array_equal((result > 0).sum(0), counts):
        raise ValueError("Unmatched firing rates")
    return result


def skew(z, weights):
    """Standardized central third moment of a ReLU increment. Constant = missing."""
    delta = np.diff(z.astype(float), axis=1)
    a, b, c = [np.average(delta**k, axis=1) for k in (1, 2, 3)]
    w = weights / weights.sum(1, keepdims=True)
    mu, second, third = w @ a, w @ b, w @ c
    return ratio(third - 3*mu*second + 2*mu**3, np.maximum(second-mu**2, 0)**1.5)
