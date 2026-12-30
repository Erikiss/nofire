"""Joint Q/K block replacements before rotation. Shapes [B,T,2,H,d]."""

from __future__ import annotations

import numpy as np
import torch

from .entstehung_stats import FRACTIONS, mix, summarize
from .gegenereignis_tokens import accounts


def native(adapter, x):
    return torch.stack((adapter.native_q(x), adapter.native_k(x)), dim=-3)


def dense(arm, masks, x, *, keep=False):
    """Dense output of A2, or the intact remainder computed on the clean x."""
    return torch.stack([arm.side(s)(x, ~masks[s] if keep else masks[s]) for s in ("q", "k")], dim=-3)


class Table:
    """Means estimated outside the sample. Store only IDs meeting the cutoff."""

    def __init__(self, ids, minimum=20):
        counts = ids.flatten().bincount()
        self.counts = counts[counts >= minimum]
        # 0 is the sentinel for IDs never seen or too rare in the fitting sample.
        self.index = (counts >= minimum).long().cumsum(0) * (counts >= minimum)
        self.total = self.sums = None
        self.n = 0

    def add(self, ids, y):
        if self.total is None:
            self.sums = y.new_zeros((len(self.counts) + 1, *y.shape[2:]), dtype=torch.float64)
            self.total = torch.zeros_like(self.sums[0])
        self.total += y.sum((0, 1), dtype=torch.float64)
        self.sums.index_add_(0, self.index[ids].flatten(), y.flatten(0, 1).double())
        self.n += ids.numel()

    def finish(self):
        self.mu = (self.total / self.n).float()
        self.sums[1:] /= self.counts[:, None, None, None]
        self.values = self.sums.float()
        del self.sums

    def lookup(self, ids, y):
        slots = self.index[ids.clamp_max(len(self.index) - 1)]
        eligible = ((ids < len(self.index)) & (slots > 0))[..., None, None, None]
        return torch.where(eligible, self.values[slots], y), eligible


def donors(outputs, doc):
    """One uniformly sampled other document and position per recipient token."""
    n, length = outputs.shape[:2]
    rng = np.random.default_rng(1314 + doc)
    docs = rng.integers(n - 1, size=length)
    docs += docs >= doc
    return outputs[docs, rng.integers(length, size=length)].unsqueeze(0)


def calibration(y, table, eligible, other):
    """The table and its own calibration leave rare IDs alone. Masks affect all IDs."""
    for i, f in enumerate(FRACTIONS[1:], 1):
        value = mix(y, table.mu, other, f)
        yield f"full_{i}", value
        yield f"eligible_{i}", torch.where(eligible, value, y)


def estimates(damage, states):
    def curve(prefix):
        columns = [damage["all"]] + [damage[f"{prefix}_{i}"] for i in range(1, len(FRACTIONS))]
        return np.column_stack(columns)

    return dict(token=summarize(curve("eligible"), dict(table=damage["table"])),
                context=summarize(curve("full"), {key: damage[key] for key in states}))


def book(logits, ids, lists):
    """Logits[t-1] predict ID[t]. Never reach across a document boundary."""
    p, z = lists
    mass = accounts(logits[:-1], ids[1:], p[1:], z[1:])
    return mass[:, :4].astype(np.float64).mean(0)
