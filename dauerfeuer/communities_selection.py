"""Selection on the first window. Identifiers refer to complete released communities."""

from __future__ import annotations

import numpy as np
from scipy import sparse

from .communities_llama import D_MLP, N_LAYERS
from .communities_null import matched_sets
from .communities_stats import Partial, balances
from .semantik import POST_HOC

GAMMAS = (256, 64, 1024)
OUTCOMES = ("gap_alle", "gap_inhalt", "dicht_q", "dicht_k", "aus_q", "aus_k")
TARGETS = (*OUTCOMES, "zwischen_alle", "zwischen_inhalt")
SLOTS = ("gap_alle", "gap_inhalt", "dicht_q", "dicht_k", "Aus Q oder K",
         "zwischen_alle", "zwischen_inhalt", "Verweise", *POST_HOC, "einzelbuchstabe",
         "zahl", "nicht_ascii", "abkuerzung", "switch", "Buchstaben")
MIN_DOCS = 10
N_EXAMPLES = 8


def controls(win, ll):
    return {"S": win.native["surprisal"], "H(t−1)": win.native["prior_h"],
            "H(t)": win.native["h"], "Llama H": ll["h"], "Llama S": ll["surprisal"],
            **{k: win.kinds[k] for k in POST_HOC}}


def valid_mask(base):
    return np.logical_and.reduce([np.isfinite(x) for x in base.values()])


def incidence(top):
    """Sparse token by neuron table. Count each aligned Pythia position once."""
    ids = top.reshape(np.prod(top.shape[:2]), -1)
    ptr = np.arange(len(ids) + 1, dtype=np.int32) * ids.shape[1]
    return sparse.csr_matrix((np.ones(ids.size, np.int16), ids.ravel(), ptr),
                             shape=(len(ids), D_MLP * N_LAYERS))


def counts(matrix, shape, groups):
    members = np.concatenate(groups)
    col = np.repeat(np.arange(len(groups)), [len(g) for g in groups])
    lookup = sparse.csr_matrix((np.ones(len(col), np.int16), (members, col)),
                               shape=(matrix.shape[1], len(groups)))
    return (matrix @ lookup).toarray().reshape(*shape, len(groups))


def letter_profiles(valid, base, win, y, weights):
    """Joint 26 letter weights as in semantik, with the Llama controls added."""
    design = {k: v for k, v in base.items() if k not in POST_HOC}
    design.update({chr(97 + j): x for j, x in enumerate(np.moveaxis(win.letters, -1, 0))})
    fit = Partial(valid, design, y, weights)
    if fit.by.shape[1] != len(design):
        return np.full((len(weights), 26, y.shape[-1]), np.nan)
    return fit.by[:, -26:]


def similarity(a, b):
    """Correlation between 26-vectors, across letters."""
    def normalize(x):
        centered = x - x.mean(axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            return centered / np.linalg.norm(centered, axis=1, keepdims=True)
    return (normalize(a) * normalize(b)).sum(1)


def _top(score):
    ok = np.flatnonzero(np.isfinite(score))
    return int(ok[np.argmax(np.abs(score[ok]))]) if len(ok) else None


def _pick(rows, ranks, reasons):
    """Choose one per objective per gamma, breaking ties by release order."""
    result = {}
    for gamma in GAMMAS:
        pool = np.array([i for i, r in enumerate(rows) if r["gamma"] == gamma], int)
        for reason, scores in zip(reasons, ranks.T):
            if reason == "Buchstaben":
                scores = np.where(scores > 0, scores, np.nan)
            k = _top(scores[pool])
            if k is not None:
                result.setdefault(int(pool[k]), []).append(reason)
    if not result:
        raise ValueError("No estimable communities")
    return result


def choose(win, ll, rows, offset):
    """No holdout argument or IO. Freeze all choices before requesting window 1024."""
    if offset != 0:
        raise ValueError("Selection requires offset 0")
    base = controls(win, ll)
    valid = valid_mask(base)
    w = np.full((1, len(valid)), 1. / len(valid))
    y = np.stack([np.mean([o[key] for o in win.outcomes.values()], axis=0)
                  for key in OUTCOMES], -1)
    within = Partial(valid, base, y, w)
    between = Partial(valid, base, y[..., :2], w, between=True)

    def rank(x):
        return np.concatenate([within.score(x)[0], between.score(x)[0]], axis=1)

    flags = np.stack(list(win.kinds.values()), -1)
    structural = {k: v for k, v in base.items() if k not in POST_HOC}
    features = Partial(valid, structural, flags, w)
    profile = letter_profiles(valid, base, win, y[..., 2:3], w)
    matrix = incidence(ll["top"])
    freq = np.bincount(ll["top"].ravel(), minlength=matrix.shape[1])
    # Scan past activity for every candidate, including communities with weak current scores.
    past = Partial(valid, base, y[..., :2], w)
    pos = np.maximum(1, np.arange(valid.shape[1]))[None, :, None]
    ranks, signs = [], []
    for start in range(0, len(rows), 48):
        groups = [row["members"] for row in rows[start:start + 48]]
        x = counts(matrix, valid.shape, groups)
        letters = letter_profiles(valid, base, win, x, w)
        current = rank(x)
        signs.append(np.sign(np.nan_to_num(current)).astype(int))
        prior, age, statement = balances(x)
        end = np.broadcast_to(statement[:, None, :], x.shape)
        refs = np.column_stack([past.score(prior / pos)[0], past.score(age / pos)[0],
                                between.score(end)[0]])
        strongest = np.fmax.reduce(np.abs(refs), axis=1)
        off = np.fmax(np.abs(current[:, 4]), np.abs(current[:, 5]))
        score = np.column_stack([current[:, :4], off, current[:, 6:], strongest,
                                 features.score(x)[0], similarity(letters, profile)[0]])
        score[((x > 0) & valid[..., None]).any(1).sum(0) < MIN_DOCS] = np.nan
        ranks.append(score)
    ranks = np.concatenate(ranks)
    signs = np.concatenate(signs)
    reasons = [*SLOTS[:8], *win.kinds, "Buchstaben"]
    chosen = _pick(rows, ranks, reasons)
    selected = []
    rng = np.random.default_rng(win.bootstrap_seed)
    for i, why in chosen.items():
        row = rows[i]
        members = row["members"]
        member_x = matrix[:, members].toarray().reshape(*valid.shape, -1)
        member_scores = rank(member_x)
        total = member_x.sum(-1)
        # Thresholds above the largest observed count are constant.
        grid = np.arange(2, total.max() + 1)
        thresholds = rank(total[..., None] >= grid) if len(grid) else None
        best, m = {}, {}
        for j, key in enumerate(TARGETS):
            k = _top(member_scores[:, j])
            best[key] = members[k] if k is not None else None
            k = _top(thresholds[:, j]) if len(grid) else None
            m[key] = int(grid[k]) if k is not None else None
        selected.append(dict(**row, reasons=why, best=best, m=m,
                             signs=dict(zip(TARGETS, signs[i].tolist())),
                             matches=matched_sets(freq, members, rng)))
    candidates = {}
    for g in GAMMAS:
        pool = [i for i, row in enumerate(rows) if row["gamma"] == g]
        candidates[str(g)] = dict(total=len(pool), eligible=int(np.isfinite(ranks[pool]).any(1).sum()))
    return dict(candidates=candidates, selected=selected)


def examples(win, x, valid):
    """Only the visible prefix of each example, at most one hit per document."""
    out = []
    score = np.where(valid, x, -1.)
    for d in np.argsort(-score.max(1), kind="stable"):
        t = int(score[d].argmax())
        if score[d, t] <= 0 or len(out) == N_EXAMPLES:
            break
        a, b = win.starts[d, t:t + 2]
        raw = win.raw[d]
        out.append(dict(document=int(d), position=t, signal=float(score[d, t]),
                        prefix=raw[max(0, b - 160):b].decode("utf-8", "replace"),
                        token=raw[a:b].decode("utf-8", "replace")))
    return out
