"""Subspace comparison across arms and seeds: canonical correlations, dense-part score maps,
neuron matching, the function comparison F and the stage."""

from __future__ import annotations

import dataclasses
import itertools
import math
import shutil
import weakref
from collections import Counter

import numpy as np
import pytest
import torch

from conftest import make_arm_weights, make_session, make_tiny_gptneox, make_tiny_qwen3, tiny_arms, tiny_cfg
from dauerfeuer import measure
from dauerfeuer import subspace as sp
from dauerfeuer.config import DesignCfg
from dauerfeuer.neurons import FoldedQK, FoldedSide, load_folded, save_folded
from dauerfeuer.paths import RunPaths
from dauerfeuer.precision import measurement_mode
from dauerfeuer.utils import as_float, atomic_save_npz, read_json, sha256_file, write_json

ARMS = ("A1", "A2", "A2dense", "A3", "A4r2")  # the arms of tiny_arms() that the comparison reads
FULL_COUNTS = {"read_block_path": 8, "read_block_path_euclid": 8, "read_block_block": 16,
               "read_block_block_euclid": 16, "read_path_path": 2, "read_path_path_euclid": 2,
               "write_block_path": 8, "func_block_path": 4, "func_block_bias": 4, "func_block_block": 2,
               "func_path_path": 1, "func_bias_bias": 1, "neuron_match": 4}
F_KEY = ("kind", "rank", "draw", "arm_a", "seed_a", "arm_b", "seed_b")  # identifies a comparison of F
WITHIN_ARM = ("block", "block_full", "neighbors", "path", "path_full")  # F kinds that compare one arm in two seeds
F_SPLIT = 32  # preregistration, section 5: F also for the query positions below 32 and from 32 on
SEQ_LEN = 48  # windows of the runs here: both sides of the split of F hold query positions


# --------------------------------------------------------------------------- independent references
def spd(m: int, seed: int) -> torch.Tensor:
    """An anisotropic, full-rank covariance (feature scales from 1 down to 0.1)."""
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(4 * m, m, generator=g, dtype=torch.float64) * torch.logspace(0, -1, m, dtype=torch.float64)
    return X.T @ X / (4 * m)


def cov_orthonormal(cov: torch.Tensor, seed: int) -> torch.Tensor:
    """``[m, m]`` rows ``a_i`` with ``a_i cov a_j^T = delta_ij``: unit-variance, uncorrelated features."""
    m = cov.shape[0]
    g = torch.Generator().manual_seed(seed)
    E = torch.linalg.qr(torch.randn(m, m, generator=g, dtype=torch.float64))[0].T
    return torch.linalg.solve_triangular(torch.linalg.cholesky(cov), E, upper=False, left=False)  # E L^-1


def cca_reference(A1, A2, cov) -> float:
    """Mean squared canonical correlation from orthonormal bases of the row spaces in whitened
    coordinates (QR) and the singular values of their product: no ridge, no eigen-whitening."""
    A1, A2, cov = (np.asarray(a, dtype=np.float64) for a in (A1, A2, cov))
    lam, U = np.linalg.eigh(cov)
    root = U * np.sqrt(np.clip(lam, 0.0, None))  # x = root z with white z
    Q1 = np.linalg.qr((A1 @ root).T)[0]
    Q2 = np.linalg.qr((A2 @ root).T)[0]
    s = np.linalg.svd(Q1.T @ Q2, compute_uv=False)
    return float((s ** 2).sum() / min(len(A1), len(A2)))


def reference_sim(A1, A2, cov) -> np.ndarray:
    """Head-by-head matrix of :func:`cca_reference`; 0 where either set is all zero (the
    specification: "0 if either set is empty")."""
    A1, A2 = np.asarray(A1, dtype=np.float64), np.asarray(A2, dtype=np.float64)
    out = np.zeros((len(A1), len(A2)))
    for h, g in itertools.product(range(len(A1)), range(len(A2))):
        if A1[h].any() and A2[g].any():
            out[h, g] = cca_reference(A1[h], A2[g], cov)
    return out


class LibraryPost:
    """Normalisation and rotary embedding of raw queries / keys of one layer, written out from
    the Hugging Face modules in float64 (nothing from ``dauerfeuer.adapters``): per-head RMSNorm
    (Qwen3) at given denominators, rotate-half rotation of the first ``rot`` dimensions, query
    head h reading key head ``key_head[h]``."""

    def __init__(self, model, layer: int) -> None:
        cfg = model.config
        self.base = float(cfg.rope_parameters["rope_theta"])
        if cfg.model_type == "gpt_neox":
            H = Hk = cfg.num_attention_heads
            d = cfg.hidden_size // H
            self.rot, self.norm = int(d * cfg.rope_parameters.get("partial_rotary_factor", 1.0)), None
        else:
            att = model.model.layers[layer].self_attn
            H, Hk, d = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
            self.rot = d
            self.norm = {"q": (att.q_norm.weight.detach().double(), att.q_norm.variance_epsilon),
                         "k": (att.k_norm.weight.detach().double(), att.k_norm.variance_epsilon)}
        self.d, self.key_head = d, torch.arange(H) // (H // Hk)

    def denom(self, side: str, raw: torch.Tensor) -> torch.Tensor | None:
        return None if self.norm is None else (raw.square().mean(-1, keepdim=True) + self.norm[side][1]).sqrt()

    def post(self, side: str, raw: torch.Tensor, den: torch.Tensor | None) -> torch.Tensor:
        if self.norm is not None:
            raw = raw / den * self.norm[side][0]
        T, rot = raw.shape[1], self.rot
        inv = 1.0 / self.base ** (torch.arange(0, rot, 2, dtype=torch.float64) / rot)
        angle = torch.arange(T, dtype=torch.float64)[:, None] * inv[None, :]
        cos, sin = torch.cat([angle, angle], -1).cos()[:, None, :], torch.cat([angle, angle], -1).sin()[:, None, :]
        head, tail = raw[..., :rot], raw[..., rot:]
        turned = torch.cat([-head[..., rot // 2:], head[..., :rot // 2]], -1)
        return torch.cat([head * cos + turned * sin, tail], -1)

    def scores(self, q_t: torch.Tensor, k_t: torch.Tensor) -> torch.Tensor:
        return torch.einsum("nthd,nshd->nhts", q_t, k_t[:, :, self.key_head]) / math.sqrt(self.d)


def fold64(folded: FoldedQK) -> FoldedQK:
    return FoldedQK.from_state({k: v.double() for k, v in folded.state().items()}, activation=folded.activation)


def reference_parts(lib: LibraryPost, folded, x, dense_q=None, dense_k=None):
    """``(full, dense part)`` score maps in float64 from the explicit bilinear split.

    Raw query ``q = qS + qD`` and key ``k = kS + kD`` (D = the dense part: the dense neurons
    given by the masks, or the dense path without masks; S = the rest).  With the denominators
    of the full forward pass held fixed the scores are bilinear, so the dense part is
    ``S(qD, kS) + S(qS, kD) + S(qD, kD)``."""
    f64 = fold64(folded)
    rest, dense = {}, {}
    for side, mask in (("q", dense_q), ("k", dense_k)):
        fs = f64.side(side)
        z, neuron, path = fs.forward_parts(x.double())
        if mask is None:
            dense[side], rest[side] = path, neuron
        else:
            dense[side] = torch.einsum("bthm,hmd->bthd", z * mask.double(), fs.dec)
            rest[side] = neuron - dense[side] + (0.0 if path is None else path)
    q_den = lib.denom("q", rest["q"] + dense["q"])
    k_den = lib.denom("k", rest["k"] + dense["k"])

    def scores(q, k):
        return lib.scores(lib.post("q", q, q_den), lib.post("k", k, k_den))

    full = scores(rest["q"] + dense["q"], rest["k"] + dense["k"])
    part = scores(dense["q"], rest["k"]) + scores(rest["q"], dense["k"]) + scores(dense["q"], dense["k"])
    return full, part


def cosine_reference(ca: torch.Tensor, cb: torch.Tensor) -> np.ndarray:
    """Head-by-head cosine of two centred maps ``[N, H, T, T]``; 0 where exactly one of the two
    heads has an identically zero map (a dense part against none), NaN where both have."""
    gram = torch.einsum("nhts,ngts->hg", ca, cb)
    na, nb = ca.square().sum((0, 2, 3)).sqrt(), cb.square().sum((0, 2, 3)).sqrt()
    out = np.zeros((len(na), len(nb)))
    for h, g in itertools.product(range(len(na)), range(len(nb))):
        if na[h] > 0 and nb[g] > 0:
            out[h, g] = float(gram[h, g] / (na[h] * nb[g]))
        elif na[h] == 0 and nb[g] == 0:
            out[h, g] = np.nan
    return out


def centre_by_hand(scores: torch.Tensor, mq: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Centred over the keys ``1 <= s <= t`` for the queries ``t >= mq`` (explicit loop)."""
    T = scores.shape[-1]
    c = torch.zeros_like(scores)
    mask = torch.zeros(T, T, dtype=torch.bool)
    for t in range(max(mq, 1), T):
        c[..., t, 1:t + 1] = scores[..., t, 1:t + 1] - scores[..., t, 1:t + 1].mean(-1, keepdim=True)
        mask[t, 1:t + 1] = True
    return c, mask


def brute_r2(c: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """2-fold (document parity) cross-validated R2 ``[H]`` of the distance model f(t - s) plus one
    constant per document and query (the model of ``characterize.DistanceR2``), by explicit least
    squares on the admissible entries of the centred maps ``[N, H, T, T]``: f is fitted on one
    fold, the constants of a held-out document are fitted on that document."""
    import numpy as _np
    N, H, T, _ = c.shape
    entries = [(t, s) for t in range(T) for s in range(T) if bool(mask[t, s])]
    D = _np.zeros((len(entries), T))
    for r, (t, s) in enumerate(entries):
        D[r, t - s] = 1.0
    queries = sorted({t for t, _ in entries})
    Q = _np.zeros((len(entries), len(queries)))
    for r, (t, _) in enumerate(entries):
        Q[r, queries.index(t)] = 1.0
    ti, si = (_np.array(v) for v in zip(*entries))
    y = c.double().numpy()[:, :, ti, si]
    folds = _np.arange(N) % 2
    sst = (y ** 2).sum((0, 2))
    sse = _np.zeros(H)
    for f in (0, 1):
        train, test = _np.nonzero(folds != f)[0], _np.nonzero(folds == f)[0]
        X = _np.hstack([_np.tile(D, (len(train), 1)), _np.kron(_np.eye(len(train)), Q)])
        for h in range(H):
            beta = _np.linalg.lstsq(X, y[train, h].reshape(-1), rcond=None)[0]
            pred = D @ beta[: D.shape[1]]
            for i in test:
                resid = y[i, h] - pred
                resid = resid - Q @ _np.linalg.lstsq(Q, resid, rcond=None)[0]
                sse[h] += float((resid ** 2).sum())
    with _np.errstate(invalid="ignore", divide="ignore"):
        return torch.from_numpy(1.0 - sse / sst)


def neuron_match_reference(za: np.ndarray, zb: np.ndarray, dense_a=None, dense_b=None) -> dict:
    """The neuron-matching statistics by ``np.corrcoef`` and explicit loops over neurons.
    ``za`` ``[N, H, Ma]``, ``zb`` ``[N, H, Mb]`` activations, masks ``[H, M]`` bool or None."""
    tot, per_head = Counter(), []
    for h in range(za.shape[1]):
        a, b = za[:, h], zb[:, h]
        with np.errstate(invalid="ignore", divide="ignore"):
            c = np.corrcoef(a.T, b.T)[: a.shape[1], a.shape[1]:]
        head = Counter()
        sides = (("ab", c, (a > 0).any(0), None if dense_a is None else (dense_a[h], dense_b[h])),
                 ("ba", c.T, (b > 0).any(0), None if dense_a is None else (dense_b[h], dense_a[h])))
        for name, corr, fired, masks in sides:
            for i, row in enumerate(corr):
                finite = np.isfinite(row)
                best = row[finite].max() if finite.any() else -np.inf
                matched = bool(fired[i]) and best > 0.7
                head[f"fired_{name}"] += int(fired[i])
                head[f"matched_{name}"] += int(matched)
                if masks is not None and masks[0][i]:
                    partner_dense = bool(masks[1][int(np.nanargmax(row))]) if finite.any() else False
                    head["n_dense"] += 1
                    head["dense_matched"] += int(matched)
                    head["dense_defined"] += int(finite.any())
                    head["dense_best_dense"] += int(partner_dense)
                    head["dense_matched_best_dense"] += int(matched and partner_dense)
        fired_h = head["fired_ab"] + head["fired_ba"]
        per_head.append((head["matched_ab"] + head["matched_ba"]) / fired_h if fired_h else float("nan"))
        tot.update(head)

    def frac(num, den):
        return num / den if den else float("nan")

    out = {"matched": per_head, "n_fired": tot["fired_ab"] + tot["fired_ba"],
           "matched_frac": frac(tot["matched_ab"] + tot["matched_ba"], tot["fired_ab"] + tot["fired_ba"]),
           "matched_frac_a_to_b": frac(tot["matched_ab"], tot["fired_ab"]),
           "matched_frac_b_to_a": frac(tot["matched_ba"], tot["fired_ba"])}
    if dense_a is not None:
        out["dense"] = {"n_dense": tot["n_dense"], "matched_frac": frac(tot["dense_matched"], tot["n_dense"]),
                        "best_is_dense_frac": frac(tot["dense_best_dense"], tot["dense_defined"]),
                        "matched_best_is_dense_frac": frac(tot["dense_matched_best_dense"], tot["dense_matched"])}
    return out


def floats(values) -> np.ndarray:
    return np.array([as_float(v) for v in values], dtype=np.float64)


def eager_pattern(arch: str, ids: torch.Tensor, layer: int) -> torch.Tensor:
    """Attention weights ``[N, Hq, T, T]`` (float64) of layer ``layer`` as the Hugging Face model
    returns them with eager attention: a fresh copy of the tiny model (the weights of the
    session's model), nothing from the attention arithmetic of ``dauerfeuer``."""
    model = make_tiny_gptneox() if arch == "neox" else make_tiny_qwen3()
    model.set_attn_implementation("eager")
    with measurement_mode():
        out = model(input_ids=ids, output_attentions=True, use_cache=False)
    return out.attentions[layer].double()


def literal_cov(p: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``[N, 3, H, T]`` float64: per document, head and query the p-weighted covariances
    ``cov(u, v)[h, t] = sum_s p u v - (sum_s p u)(sum_s p v)`` of (a, b), (a, a) and (b, b): the
    formula as written (no centring).  ``p`` ``[N, H, T, T]`` weighs the keys (0 above the
    diagonal)."""
    out = []
    for u, v in ((a, b), (a, a), (b, b)):
        u, v = u.double(), v.double()
        out.append((p * u * v).sum(-1) - (p * u).sum(-1) * (p * v).sum(-1))
    return torch.stack(out, 1)


def literal_f_sums(p: torch.Tensor, a: torch.Tensor, b: torch.Tensor, mq: int) -> np.ndarray:
    """``[N, 3, 2]`` float64: :func:`literal_cov` summed over the heads and over the queries
    ``t < mq`` / ``t >= mq``."""
    per_query = literal_cov(p, a, b).sum(2)  # [N, 3, T]
    return torch.stack([per_query[..., :mq].sum(-1), per_query[..., mq:].sum(-1)], -1).numpy()


def literal_f_sums_head(p: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> np.ndarray:
    """``[3, N, H]`` float64: :func:`literal_cov` summed over all queries, per document and head
    (the layout of ``f_sums_head``: documents on axis 1 here, axis 2 there)."""
    return literal_cov(p, a, b).sum(-1).transpose(0, 1).numpy()


def f_over_heads(sums_head: np.ndarray, heads) -> float:
    """F over the documents and the given query heads from per-head sums ``[3, n_docs, Hq]``,
    written out: ``sum xy / sqrt(sum xx * sum yy)``."""
    xy, xx, yy = (float(sums_head[i][:, list(heads)].sum()) for i in range(3))
    return xy / math.sqrt(xx * yy)


def f_from_sums(sums) -> float:
    """``sum xy / sqrt(sum xx * sum yy)`` of sums ``[3, ...]``, written out."""
    xy, xx, yy = (float(np.sum(s)) for s in sums)
    return xy / math.sqrt(xx * yy)


def expected_f(seeds=(0, 1), draws: int = 4, budget: str = "A2", paths: dict | None = None) -> list[tuple]:
    """``F_KEY`` of every comparison of F in the documented order (contract 1.3): kinds block,
    block_full, neighbors, path, path_full, block_vs_path; pairs ``s1 < s2``; draws and ranks
    ascending.  ``paths`` = rank -> path arm (``design.bias`` for 0, ``design.path`` otherwise)."""
    paths = {0: "A3", 2: "A4r2"} if paths is None else paths
    pairs = list(itertools.combinations(sorted(seeds), 2))
    rows = [("block", None, None, budget, s1, budget, s2) for s1, s2 in pairs]
    rows += [("block_full", None, None, budget, s1, budget, s2) for s1, s2 in pairs]
    rows += [("neighbors", None, i, budget, s1, budget, s2) for s1, s2 in pairs for i in range(draws)]
    for kind in ("path", "path_full"):
        rows += [(kind, r, None, arm, s1, arm, s2) for r, arm in sorted(paths.items()) for s1, s2 in pairs]
    rows += [("block_vs_path", r, None, budget, s, arm, s) for r, arm in sorted(paths.items()) for s in sorted(seeds)]
    return rows


def f_rows(rec: dict) -> list[tuple]:
    return [tuple(r[k] for k in F_KEY) for r in rec["f_comparisons"]]


def f_of(rec: dict) -> dict:
    """``F_KEY -> (f, f_early, f_late)`` of a stored comparison."""
    return {tuple(r[k] for k in F_KEY): tuple(as_float(r[k]) for k in ("f", "f_early", "f_late"))
            for r in rec["f_comparisons"]}


def assert_f(rec: dict, kinds, value: float, tol: float) -> int:
    """Every F (total, early, late) of the given kinds is ``value`` within ``tol``; returns how many were checked."""
    n = 0
    for key, fs in f_of(rec).items():
        if key[0] in kinds:
            assert all(abs(f - value) <= tol for f in fs), (key, fs)
            n += 1
    return n


def versus(rec: dict) -> dict:
    """``(rank, seed) -> (f, f_early, f_late)`` of the block_vs_path comparisons."""
    return {(key[1], key[4]): fs for key, fs in f_of(rec).items() if key[0] == "block_vs_path"}


def remap(folded: FoldedQK, maps: dict) -> None:
    """The raw queries / keys of side ``s`` mapped by ``raw -> raw @ maps[s][h]`` (``[H, d_head,
    d_head]``, one matrix per head of that side), in place: every decoder row, the static bias
    and the low-rank map."""
    for name, M in maps.items():
        side = folded.side(name)
        side.dec = torch.einsum("hmd,hde->hme", side.dec, M)
        if side.dp_bias is not None:
            side.dp_bias = torch.einsum("hd,hde->he", side.dp_bias, M)
        if side.dp_B is not None:
            side.dp_B = torch.einsum("hdr,hde->her", side.dp_B, M)


# --------------------------------------------------------------------------- tiny runs
def long_windows(cfg, seq_len: int = SEQ_LEN):
    """``cfg`` with evaluation windows of ``seq_len`` tokens (training stream and documents grown
    to match), so that the windows reach past the split of F at query position 32."""
    data = dataclasses.replace(cfg.data, seq_len=seq_len, train_tokens=24 * seq_len,
                               eval_min_tokens=max(cfg.data.eval_offsets) + seq_len)
    cfg = dataclasses.replace(cfg, data=data)
    cfg.validate()
    return cfg


def with_design(cfg):
    """``cfg`` with the roles of the decision rule given to those of its arms that tiny_arms()
    names for them: cap A1, budget A2, dense start A2dense, bias A3, path of rank 2 A4r2,
    capacity K2, linear LIN."""
    names = {a.name for a in cfg.arms}
    single = {"cap": "A1", "budget": "A2", "budget_dense_start": "A2dense", "bias": "A3", "linear": "LIN"}
    design = DesignCfg(**{role: arm for role, arm in single.items() if arm in names},
                       path={2: "A4r2"} if "A4r2" in names else {},
                       capacity={2: "K2"} if {"K2", "A4r2"} <= names else {})
    cfg = dataclasses.replace(cfg, design=design)
    cfg.validate()
    return cfg


def definitions(cfg) -> list[tuple[str, str, float]]:
    """``(name, source, tau)`` of the definitions of "dense" in a decomposition file, in the
    documented order: primary, the other thresholds, the other window offsets, the stream."""
    tau = cfg.eval.dense_primary
    out = [("primary", "offset:0", tau)]
    out += [(f"thr{round(100 * t)}", "offset:0", t) for t in cfg.eval.dense_thresholds if t != tau]
    out += [(f"win{off}", f"offset:{off}", tau) for off in cfg.data.eval_offsets if off != 0]
    return out + [("stream", "stream", tau)]


def block_arrays(cfg, g, gen: torch.Generator, empty_heads: int = 0, n_draws: int | None = None) -> dict:
    """A synthetic decomposition file with the documented keys (random content).  The masks
    differ between the definitions of "dense", so reading the wrong one is detected; the
    neighbour draws (``eval.neighbor_sets`` by default) are random sets of neurons.  The first
    ``empty_heads`` query and key heads have no dense neuron, no neighbour set and zero
    directions."""
    defs = definitions(cfg)
    n_draws = cfg.eval.neighbor_sets if n_draws is None else n_draws
    arrays = {"def_names": np.array([d[0] for d in defs]), "def_source": np.array([d[1] for d in defs]),
              "def_tau": np.array([d[2] for d in defs], dtype=np.float64)}
    for side, H in (("q", g.n_q_heads), ("k", g.n_k_heads)):
        mask = torch.rand(len(defs), H, 2 * g.d_head, generator=gen) < 0.2
        nb = torch.rand(n_draws, H, 2 * g.d_head, generator=gen) < 0.15
        mask[:, :empty_heads], nb[:, :empty_heads] = False, False
        arrays[f"dense_mask_{side}"], arrays[f"nb_mask_{side}"] = mask.numpy(), nb.numpy()
        arrays[f"mu_{side}"] = torch.randn(H, g.d_head, generator=gen).numpy()
        for r in cfg.eval.rrr_ranks:
            A = torch.randn(H, r, g.d_model, generator=gen)
            V = torch.randn(H, g.d_head, r, generator=gen)
            A[:empty_heads], V[:empty_heads] = 0.0, 0.0
            arrays[f"rrr_A_{side}_r{r}"], arrays[f"rrr_V_{side}_r{r}"] = A.numpy(), V.numpy()
    return arrays


def save_block(sess, seed: int, arm: str, arrays: dict, **record) -> None:
    """A decomposition of (seed, arm) as the decomposition stage leaves it: the NPZ, then the
    JSON record with the session's stamp and the SHA-256 of the weights file that is there now
    and of the NPZ; ``record`` overrides entries of the JSON."""
    paths = sess.paths
    atomic_save_npz(paths.decompose_npz(seed, arm), **arrays)
    write_json(paths.decompose_json(seed, arm), {
        **sess.stamp(), "weights_sha256": sha256_file(paths.weights(seed, arm)),
        "npz_sha256": sha256_file(paths.decompose_npz(seed, arm)), **record})


def restamp(sess) -> None:
    """The decomposition records rewritten with the stamp of ``sess`` (what rerunning the
    decomposition under its config leaves; the NPZ files stay as they are)."""
    for seed in sess.cfg.seeds:
        for arm in ("A2", "A2dense"):
            path = sess.paths.decompose_json(seed, arm)
            write_json(path, {**read_json(path), **sess.stamp()})


def build_run(root, arch: str, cfg=None, empty: dict | None = None):
    """A tiny session (roles of the decision rule: :func:`with_design`; windows of ``SEQ_LEN``
    tokens: :func:`long_windows`) with the weights the comparison reads (dense paths made
    non-zero) and decomposition files for every seed.  ``empty`` = ``{(arm, seed): number of
    leading heads without a dense neuron}``; by default the block of A2 in seed 1 has no dense
    neuron in query head 0 and key head 0."""
    sess = make_session(root, arch=arch, cfg=with_design(long_windows(cfg if cfg is not None else tiny_cfg())))
    cfg, g = sess.cfg, sess.adapter.geometry
    empty = {("A2", 1): 1} if empty is None else empty
    names = [name for name in ARMS if name in {spec.name for spec in cfg.arms}]
    gen = torch.Generator().manual_seed(11)
    for seed in cfg.seeds:
        for spec in map(cfg.arm, names):
            folded = make_arm_weights(sess, seed, spec, save=False)
            for side in (folded.q, folded.k):  # an untrained dense path is exactly zero
                if side.dp_bias is not None:
                    side.dp_bias.copy_(0.5 * torch.randn(side.dp_bias.shape, generator=gen))
                if side.dp_B is not None:
                    side.dp_B.copy_(0.3 * torch.randn(side.dp_B.shape, generator=gen))
            save_folded(str(sess.paths.weights(seed, spec.name)), folded, {"arm": spec.name, "seed": str(seed)})
            if spec.budget_from:
                save_block(sess, seed, spec.name, block_arrays(cfg, g, gen, empty_heads=empty.get((spec.name, seed), 0)))
    return sess


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    """The tests of this file run with one intra-op thread in torch and one BLAS thread in numpy
    (both put back afterwards).  Run time only: every comparison here is within a tolerance or
    between two runs under the same setting.  The tiny models and the small reference problems
    gain nothing from more threads; on a shared machine threads that wait for each other
    multiplied the CPU time of this file (OMP_NUM_THREADS=2 at a load of 12 on 4 cores: about
    130 s instead of 17 s)."""
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:  # pragma: no cover - optional (it comes with scikit-learn)
        yield
    else:
        with threadpool_limits(limits=1, user_api="blas"):
            yield
    finally:
        torch.set_num_threads(before)


@pytest.fixture(scope="module")
def base_runs(tmp_path_factory):
    return {arch: build_run(tmp_path_factory.mktemp(f"run_{arch}"), arch) for arch in ("neox", "qwen")}


@dataclasses.dataclass
class Done:
    """A base run with the comparison computed: the session and what ``run_comparison`` returned."""

    sess: object
    out: dict


@pytest.fixture(scope="module")
def done_runs(base_runs, tmp_path_factory):
    """The base runs with the comparison computed once.  It is checked against the independent
    recomputation in :func:`test_run_comparison_equals_independent_recomputation`; the other
    tests clone it as the complete result (they never write into it)."""
    out = {}
    for arch, base in base_runs.items():
        sess = clone(base, tmp_path_factory.mktemp(f"done_{arch}"))
        out[arch] = Done(sess, sp.run_comparison(sess))
    return out


@pytest.fixture()
def matmul_precision():
    """Sets the float32 matmul precision for one test and puts torch's settings back afterwards
    (torch's own snapshot where it has one: the legacy setter alone would leave the per-backend
    settings explicit instead of inherited, which changes later tests in this process)."""
    snapshot = getattr(torch.backends, "_get_fp32_precision_state", None)
    state = snapshot() if snapshot is not None else torch.get_float32_matmul_precision()
    yield torch.set_float32_matmul_precision
    if snapshot is not None:
        torch.backends._set_fp32_precision_state(state)
    else:
        torch.set_float32_matmul_precision(state)


def clone(base, tmp_path):
    """The base run copied into a fresh output root (same model, adapter, pool and config)."""
    shutil.copytree(base.paths.out_root, tmp_path / "out")
    return dataclasses.replace(base, paths=RunPaths.make(tmp_path / "out", base.cfg.name))


def load_outputs(sess) -> tuple[dict, dict, dict]:
    """JSON, NPZ arrays and an index ``(kind, side, rank, arm_a, seed_a, arm_b, seed_b) -> row``."""
    rec = read_json(sess.paths.compare_json)
    with np.load(sess.paths.compare_npz) as f:
        npz = {k: f[k] for k in f.files}
    index = {(r["kind"], r["side"], r["rank"], r["arm_a"], r["seed_a"], r["arm_b"], r["seed_b"]): i
             for i, r in enumerate(rec["records"])}
    assert len(index) == len(rec["records"])
    return rec, npz, index


def block_file(sess, seed: int, arm: str) -> dict:
    with np.load(sess.paths.decompose_npz(seed, arm)) as f:
        return {k: f[k] for k in f.files}


def copy_seed(sess, transform=None) -> None:
    """Seed 1 made from seed 0: the weights of every arm, ``transform(arm, folded)`` applied in
    place, and the decompositions of seed 0 (their masks index the same neurons) recorded for
    the new weights."""
    for arm in ARMS:
        folded = load_folded(str(sess.paths.weights(0, arm)))[0]
        if transform is not None:
            transform(arm, folded)
        save_folded(str(sess.paths.weights(1, arm)), folded, {"arm": arm, "seed": "1"})
    for arm in ("A2", "A2dense"):
        save_block(sess, 1, arm, block_file(sess, 0, arm))


# --------------------------------------------------------------------------- read_similarity
def test_read_similarity_identities():
    m = 24
    cov = spd(m, 0)
    g = torch.Generator().manual_seed(1)
    A = torch.randn(3, m, generator=g, dtype=torch.float64)
    B = torch.randn(5, m, generator=g, dtype=torch.float64)
    R3 = torch.eye(3, dtype=torch.float64) + 0.4 * torch.randn(3, 3, generator=g, dtype=torch.float64)
    R5 = torch.eye(5, dtype=torch.float64) + 0.3 * torch.randn(5, 5, generator=g, dtype=torch.float64)
    assert abs(torch.linalg.det(R3)) > 0.1 and abs(torch.linalg.det(R5)) > 0.1
    assert sp.read_similarity(A, A, cov) == pytest.approx(1.0, abs=1e-7)
    assert sp.read_similarity(A, R3 @ A, cov) == pytest.approx(1.0, abs=1e-6)  # same subspace, re-mixed rows
    s_ab = sp.read_similarity(A, B, cov)
    assert 0.05 < s_ab < 0.95
    assert sp.read_similarity(B, A, cov) == pytest.approx(s_ab, abs=1e-12)  # symmetric
    scale = torch.tensor([0.3, 5.0, 1.7], dtype=torch.float64)
    assert sp.read_similarity(scale[:, None] * A, B, cov) == pytest.approx(s_ab, abs=1e-6)  # row scaling
    assert sp.read_similarity(-3.0 * A, 0.01 * B, cov) == pytest.approx(s_ab, abs=1e-10)
    assert sp.read_similarity(R3 @ A, R5 @ B, cov) == pytest.approx(s_ab, abs=1e-6)
    assert sp.read_similarity(A.float(), B.numpy(), cov.numpy()) == pytest.approx(s_ab, abs=1e-5)
    # it is the covariance that defines the correlation: another metric gives another number
    assert abs(sp.read_similarity(A, B, torch.eye(m, dtype=torch.float64)) - s_ab) > 1e-3


def test_read_similarity_known_values():
    m = 10
    cov = spd(m, 3)
    e = cov_orthonormal(cov, 4)  # e[i] cov e[j]^T = delta_ij
    assert torch.allclose(e @ cov @ e.T, torch.eye(m, dtype=torch.float64), atol=1e-10)
    eye = torch.eye(m, dtype=torch.float64)
    # uncorrelated features: 0 under the covariance, although the directions are not orthogonal
    assert sp.read_similarity(e[:2], e[2:5], cov) == pytest.approx(0.0, abs=1e-12)
    assert sp.read_similarity(e[:2], e[2:5], eye) > 1e-3
    # one direction each with correlation cos(theta)
    c, s = np.cos(0.6), np.sin(0.6)
    assert sp.read_similarity(e[:1], c * e[:1] + s * e[1:2], cov) == pytest.approx(c ** 2, abs=1e-7)
    # two canonical correlations c1, c2: the mean of their squares
    c1, c2 = 0.9, 0.3
    A2 = torch.stack([c1 * e[0] + np.sqrt(1 - c1 ** 2) * e[2], c2 * e[1] + np.sqrt(1 - c2 ** 2) * e[3]])
    assert sp.read_similarity(e[:2], A2, cov) == pytest.approx((c1 ** 2 + c2 ** 2) / 2, abs=1e-7)
    mix = torch.tensor([[1.0, 2.0], [-0.5, 1.5]], dtype=torch.float64)
    assert sp.read_similarity(mix @ e[:2], mix.T @ A2, cov) == pytest.approx((c1 ** 2 + c2 ** 2) / 2, abs=1e-6)
    # different ranks: the mean runs over min(r1, r2)
    assert sp.read_similarity(e[:3], c * e[:1] + s * e[5:6], cov) == pytest.approx(c ** 2, abs=1e-7)
    assert sp.read_similarity(e[:4], mix @ e[1:3], cov) == pytest.approx(1.0, abs=1e-6)  # contained subspace
    # independent implementation (QR + SVD in whitened coordinates) on random sets, several heads at once
    g = torch.Generator().manual_seed(5)
    A = torch.randn(3, 3, m, generator=g, dtype=torch.float64)
    B = torch.randn(2, 5, m, generator=g, dtype=torch.float64)
    for metric in (cov, eye):
        sim = sp.read_similarity_matrix(A, B, metric)
        assert sim.shape == (3, 2) and sim.dtype == torch.float64
        assert np.allclose(sim.numpy(), reference_sim(A, B, metric), atol=1e-6)
        for h, k in itertools.product(range(3), range(2)):
            assert sp.read_similarity(A[h], B[k], metric) == pytest.approx(float(sim[h, k]), abs=1e-12)
    # Euclidean metric = mean squared cosine of the principal angles
    assert sp.read_similarity(eye[:2], eye[1:3], eye) == pytest.approx(0.5, abs=1e-7)


def test_read_similarity_degenerate_sets():
    m = 8
    cov = spd(m, 6)
    e = cov_orthonormal(cov, 7)
    zero = torch.zeros(1, m, dtype=torch.float64)
    assert sp.read_similarity(torch.zeros(0, m), e[:2], cov) == 0.0  # empty set
    assert sp.read_similarity(e[:2], torch.zeros(0, m), cov) == 0.0
    assert sp.read_similarity(torch.zeros(2, m), e[:2], cov) == 0.0  # a set that reads nothing
    assert sp.read_similarity_matrix(torch.zeros(3, 0, m), e[None, :2], cov).tolist() == [[0.0]] * 3
    # linearly dependent rows count as missing directions (the mean still runs over min(r1, r2))
    assert sp.read_similarity(torch.cat([e[:1], zero]), e[:1], cov) == pytest.approx(1.0, abs=1e-7)
    assert sp.read_similarity(torch.cat([e[:1], zero]), e[:2], cov) == pytest.approx(0.5, abs=1e-7)
    assert sp.read_similarity(torch.cat([e[:1], e[:1]]), e[:2], cov) == pytest.approx(0.5, abs=1e-7)
    assert sp.read_similarity(torch.cat([e[:1], (1 + 1e-12) * e[:1]]), e[:2], cov) == pytest.approx(0.5, abs=1e-6)
    # the scale of a row is irrelevant, however small: a weak direction is still a direction
    for scale in (1e-2, 1e-4, 1e-5, 1e-9, 1e-30):
        assert sp.read_similarity(torch.cat([e[:1], scale * e[1:2]]), e[:2], cov) == pytest.approx(1.0, abs=1e-7)
        assert sp.read_similarity(torch.cat([scale * e[:1], e[1:2]]), e[:2], cov) == pytest.approx(1.0, abs=1e-7)
    # reading directions of a reduced-rank fit: uncorrelated features whose variances span 1e-12 .. 1
    rrr = torch.logspace(0, -6, 4, dtype=torch.float64)[:, None] * e[:4]
    assert sp.read_similarity(rrr, e[:4], cov) == pytest.approx(1.0, abs=1e-7)
    assert sp.read_similarity(rrr, e[2:6], cov) == pytest.approx(0.5, abs=1e-7)  # shares the two weakest
    # the empty sets: no row, only zero rows, or rows in which the input does not vary
    g = torch.Generator().manual_seed(8)
    v = torch.nn.functional.normalize(torch.randn(m, generator=g, dtype=torch.float64), dim=0)
    X = torch.randn(4 * m, m, generator=g, dtype=torch.float64) @ (torch.eye(m, dtype=torch.float64) - torch.outer(v, v))
    singular = X.T @ X / (4 * m)  # x . v is constant: the direction v reads nothing
    w = torch.nn.functional.normalize((torch.randn(m, generator=g, dtype=torch.float64) @ (
        torch.eye(m, dtype=torch.float64) - torch.outer(v, v)))[None], dim=1)  # orthogonal to v
    sets = torch.stack([torch.cat([e[:1], e[1:2]]), torch.zeros(2, m, dtype=torch.float64),
                        torch.cat([v[None], 3.0 * v[None]]), torch.cat([v[None] + 1e-3 * w, zero])])
    assert sp.empty_sets(sets, singular).tolist() == [False, True, True, False]
    assert sp.empty_sets(sets, torch.eye(m, dtype=torch.float64)).tolist() == [False, True, False, False]
    assert sp.empty_sets(torch.zeros(2, 0, m), cov).tolist() == [True, True]
    sim = sp.read_similarity_matrix(sets, sets, singular)
    assert sim[1].tolist() == [0.0] * 4 and sim[:, 2].tolist() == [0.0] * 4  # 0 if either set is empty ...
    assert sim[1, 1] == 0.0 and sim[2, 1] == 0.0  # ... also if both are
    # a direction that varies only through a small component reads that component
    assert sp.read_similarity(v[None] + 1e-3 * w, w, singular) == pytest.approx(1.0, abs=1e-6)
    with pytest.raises(ValueError):
        sp.read_similarity(e[:2], e[:2, :5], cov)
    with pytest.raises(ValueError):
        sp.read_similarity(e[None, :2], e[:2], cov)
    with pytest.raises(ValueError):
        sp.read_similarity(e[:2] * float("nan"), e[:2], cov)


# --------------------------------------------------------------------------- dense part in score space
@pytest.mark.parametrize("arch", ["neox", "qwen"])
def test_dense_part_is_the_sum_of_the_blocks_that_involve_it(base_runs, arch):
    sess = base_runs[arch]
    ad, g = sess.adapter, sess.adapter.geometry
    lib = LibraryPost(sess.model, g.layer)
    x = ad.capture_x(sess.model, sess.pool.eval_windows(0, n_docs=2))
    gen = torch.Generator().manual_seed(3)

    def close(got: torch.Tensor, want: torch.Tensor, full_map: torch.Tensor) -> bool:
        """float32 against float64 within 1e-4 of the size of the full map.  Qwen3's query norm
        divides by the RMS of the raw query, which magnifies the float32 rounding where a raw
        query is small (in these runs down to 1e-4 of its typical size): 1.6e-5 of the map for
        the replacement A2 of Qwen3 here, below 1e-6 everywhere else."""
        return torch.allclose(got.double(), want, rtol=0, atol=1e-4 * float(full_map.abs().max()))

    for arm in ("A4r2", "A3"):  # dense path: low-rank map + static bias, static bias only
        folded = load_folded(str(sess.paths.weights(0, arm)))[0]
        full, without = sp.dense_part_scores(ad, folded, x)
        assert torch.equal(full, folded.attend(ad, x)["scores"])  # the arm's own forward pass
        ref_full, ref_part = reference_parts(lib, folded, x)
        assert ref_part.abs().max() > 0.05
        assert close(full, ref_full, ref_full) and close(full - without, ref_part, ref_full)
    folded = load_folded(str(sess.paths.weights(0, "A2")))[0]
    dense_q = torch.rand(g.n_q_heads, 2 * g.d_head, generator=gen) < 0.3
    dense_k = torch.rand(g.n_k_heads, 2 * g.d_head, generator=gen) < 0.3
    full, without = sp.dense_part_scores(ad, folded, x, (~dense_q).float(), (~dense_k).float())
    ref_full, ref_part = reference_parts(lib, folded, x, dense_q, dense_k)
    assert ref_part.abs().max() > 0.05
    assert close(full, ref_full, ref_full) and close(full - without, ref_part, ref_full)
    # no dense neuron: nothing is removed; every neuron dense: nothing is left
    keep_q, keep_k = torch.ones(g.n_q_heads, 2 * g.d_head), torch.ones(g.n_k_heads, 2 * g.d_head)
    full, without = sp.dense_part_scores(ad, folded, x, keep_q, keep_k)
    assert torch.equal(full, without)
    full, without = sp.dense_part_scores(ad, folded, x, 0 * keep_q, 0 * keep_k)
    assert float(without.abs().max()) == 0.0 and float(full.abs().max()) > 0.1
    # a block of a path arm: the dense path stays in "without"
    folded = load_folded(str(sess.paths.weights(0, "A4r2")))[0]
    full, without = sp.dense_part_scores(ad, folded, x, (~dense_q).float(), (~dense_k).float())
    ref_full, ref_part = reference_parts(lib, folded, x, dense_q, dense_k)
    assert close(full - without, ref_part, ref_full)
    with pytest.raises(ValueError):
        sp.dense_part_scores(ad, folded, x, keep_q, None)


# --------------------------------------------------------------------------- neuron matching
def test_activation_correlation_equals_numpy():
    g = torch.Generator().manual_seed(0)
    N, H, Ma, Mb = 300, 2, 5, 4
    shared = torch.randn(N, H, 3, generator=g, dtype=torch.float64)
    za = torch.relu(shared @ torch.randn(3, Ma, generator=g, dtype=torch.float64)
                    + 0.5 * torch.randn(N, H, Ma, generator=g, dtype=torch.float64))
    zb = torch.relu(shared @ torch.randn(3, Mb, generator=g, dtype=torch.float64)
                    + 0.5 * torch.randn(N, H, Mb, generator=g, dtype=torch.float64))
    za[:, 0, 1] = 0.0  # never fires
    zb[:, 1, 2] = 3.0  # fires always with the same value: no variance
    zb[:, 0, 0] = 2.0 * za[:, 0, 0] + 1.0  # an exact positive affine copy
    acc = sp.ActivationCorrelation(H, Ma, Mb)
    for chunk in (slice(0, 100), slice(100, 130), slice(130, N)):
        acc.update(za[chunk], zb[chunk])
    corr = acc.corr()
    assert acc.n == N and corr.shape == (H, Ma, Mb)
    for h in range(H):
        with np.errstate(invalid="ignore", divide="ignore"):
            ref = np.corrcoef(za[:, h].numpy().T, zb[:, h].numpy().T)[:Ma, Ma:]
        assert np.allclose(corr[h].numpy(), ref, atol=1e-10, equal_nan=True)
    assert torch.isnan(corr[0, 1]).all() and torch.isnan(corr[1, :, 2]).all()
    assert torch.isfinite(corr[0, 0]).all() and float(corr[0, 0, 0]) == pytest.approx(1.0, abs=1e-12)
    assert torch.equal(acc.fire_a, (za > 0).sum(0)) and torch.equal(acc.fire_b, (zb > 0).sum(0))
    assert int(acc.fire_a[0, 1]) == 0 and int(acc.fire_b[1, 2]) == N
    with pytest.raises(ValueError):
        acc.update(za.float(), zb.float())
    with pytest.raises(ValueError):
        acc.update(za[:, :, :4], zb)
    with pytest.raises(ValueError):
        acc.update(za[:10], zb[:11])


def test_match_neurons_counts():
    nan = float("nan")
    corr = torch.tensor([[[0.9, 0.1], [0.2, 0.3]],
                         [[0.8, 0.75], [nan, nan]]], dtype=torch.float64)
    fired_a = torch.tensor([[True, True], [True, False]])
    fired_b = torch.ones(2, 2, dtype=torch.bool)
    out = sp.match_neurons(corr, fired_a, fired_b)
    # head 0: a0 <-> b0 match in both directions, a1 and b1 do not; head 1: a0, b0 and b1 match, a1 never fires
    assert out["matched_head"].tolist() == [0.5, 1.0]
    assert out["n_fired"] == 7 and out["matched_frac"] == pytest.approx(5 / 7)
    assert out["matched_frac_a_to_b"] == pytest.approx(2 / 3) and out["matched_frac_b_to_a"] == pytest.approx(3 / 4)
    assert "dense" not in out
    dense_a = torch.tensor([[True, False], [True, False]])
    dense_b = torch.tensor([[False, True], [True, True]])
    dense = sp.match_neurons(corr, fired_a, fired_b, dense_a, dense_b)["dense"]
    # a -> b: (h0, a0) matched, partner b0 not dense; (h1, a0) matched, partner b0 dense
    # b -> a: (h0, b1) unmatched, partner a1 not dense; (h1, b0) and (h1, b1) matched, partner a0 dense
    assert dense == {"n_dense": 5, "matched_frac": pytest.approx(4 / 5), "best_is_dense_frac": pytest.approx(3 / 5),
                     "matched_best_is_dense_frac": pytest.approx(3 / 4)}
    # "exceeds 0.7": the threshold itself is not a match
    edge = sp.match_neurons(torch.tensor([[[0.7]]], dtype=torch.float64), torch.ones(1, 1, dtype=torch.bool),
                            torch.ones(1, 1, dtype=torch.bool))
    assert edge["matched_frac"] == 0.0 and edge["matched_head"].tolist() == [0.0]
    # nothing fires: undefined, not zero
    none = sp.match_neurons(torch.full((1, 2, 2), nan, dtype=torch.float64), torch.zeros(1, 2, dtype=torch.bool),
                            torch.zeros(1, 2, dtype=torch.bool), torch.zeros(1, 2, dtype=torch.bool),
                            torch.zeros(1, 2, dtype=torch.bool))
    assert np.isnan(none["matched_frac"]) and torch.isnan(none["matched_head"]).all() and none["n_fired"] == 0
    assert none["dense"]["n_dense"] == 0 and np.isnan(none["dense"]["matched_frac"])
    # the neurons of only one side fire: they have no partner, the head scores 0 (not NaN)
    lone = sp.match_neurons(torch.full((1, 2, 2), nan, dtype=torch.float64), torch.ones(1, 2, dtype=torch.bool),
                            torch.zeros(1, 2, dtype=torch.bool))
    assert lone["matched_head"].tolist() == [0.0] and lone["n_fired"] == 2 and lone["matched_frac"] == 0.0
    with pytest.raises(ValueError):
        sp.match_neurons(corr, fired_a, fired_b, dense_a, None)
    with pytest.raises(ValueError):
        sp.match_neurons(corr, fired_a[:, :1], fired_b)
    with pytest.raises(ValueError):
        sp.match_neurons(corr, fired_a.float(), fired_b)


def test_comparison_record_summarises_matched_against_the_null():
    nan = float("nan")
    sim = np.array([[0.9, 0.1, 0.2],
                    [0.3, 0.8, nan],
                    [0.5, 0.0, nan]])
    none3 = np.zeros(3, dtype=bool)
    rec = sp.comparison_record("read_block_path", "q", 2, "A2", 0, "A4r2", 0, sim, np.array([False, False, True]),
                               np.array([False, True, True]))
    null = np.array([0.1, 0.2, 0.3, 0.5, 0.0])
    assert {k: rec[k] for k in ("kind", "side", "rank", "arm_a", "seed_a", "arm_b", "seed_b")} == {
        "kind": "read_block_path", "side": "q", "rank": 2, "arm_a": "A2", "seed_a": 0, "arm_b": "A4r2", "seed_b": 0}
    # head 1: only the second entity is empty, head 2: both are
    assert (rec["n_empty_a"], rec["n_empty_b"], rec["n_one_empty"], rec["n_both_empty"]) == (1, 2, 1, 1)
    assert rec["matched"][:2] == [0.9, 0.8] and np.isnan(rec["matched"][2])
    assert rec["n_null"] == 5 and rec["null_mean"] == pytest.approx(null.mean())
    assert rec["null_q95"] == pytest.approx(np.quantile(null, 0.95)) == pytest.approx(0.46)
    assert rec["n_matched"] == 2 and rec["matched_median"] == pytest.approx(0.85)
    assert rec["frac_above_null_q95"] == 1.0
    none2 = np.zeros(2, dtype=bool)
    low = sp.comparison_record("func_path_path", "both", 2, "A4r2", 0, "A4r2", 1, np.array([[0.4, 0.5], [0.6, 0.58]]),
                               none2, none2)
    assert (low["n_empty_a"], low["n_empty_b"], low["n_one_empty"], low["n_both_empty"]) == (0, 0, 0, 0)
    assert low["null_q95"] == pytest.approx(0.595) and low["frac_above_null_q95"] == 0.0
    # no null (one head, or neuron matching): undefined, never a number that looks like a result
    lone = sp.comparison_record("neuron_match", "q", None, "A1", 0, "A1", 1, np.array([[0.25, nan], [nan, 0.75]]),
                                none2, none2)
    assert lone["n_null"] == 0 and lone["matched_median"] == 0.5
    assert all(np.isnan(lone[k]) for k in ("null_mean", "null_q95", "frac_above_null_q95"))
    with pytest.raises(ValueError):
        sp.comparison_record("x", "q", 1, "a", 0, "b", 0, np.zeros((2, 3)), none2, none2)
    with pytest.raises(ValueError):
        sp.comparison_record("x", "q", 1, "a", 0, "b", 0, sim, none2, none3)
    with pytest.raises(ValueError):
        sp.comparison_record("x", "q", 1, "a", 0, "b", 0, sim, none3.astype(int), none3)


# --------------------------------------------------------------------------- the function comparison F
@pytest.mark.parametrize("arch", ["neox", "qwen"])
def test_parts_of_the_scores_and_the_native_pattern(base_runs, arch):
    sess = base_runs[arch]
    ad, g = sess.adapter, sess.adapter.geometry
    lib = LibraryPost(sess.model, g.layer)
    ids = sess.pool.eval_windows(0, n_docs=2)
    x = ad.capture_x(sess.model, ids)
    M, T = 2 * g.d_head, SEQ_LEN
    # the native pattern is the attention of the Hugging Face layer (eager attention)
    p = sp.native_pattern(ad, x)
    assert p.dtype == torch.float64 and p.shape == (2, g.n_q_heads, T, T)
    assert torch.allclose(p, eager_pattern(arch, ids, g.layer), atol=1e-5, rtol=0)
    assert float(p.triu(1).abs().max()) == 0.0 and torch.allclose(p.sum(-1), torch.ones(2, g.n_q_heads, T,
                                                                                          dtype=torch.float64))
    # "full": the arm's own forward pass; "path": every term that involves the dense path
    for arm in ("A4r2", "A3"):
        folded = load_folded(str(sess.paths.weights(0, arm)))[0]
        assert torch.equal(sp.part_scores(ad, folded, x, "full"), folded.attend(ad, x)["scores"])
        path = sp.part_scores(ad, folded, x, "path")
        ref_part = reference_parts(lib, folded, x)[1]
        assert ref_part.abs().max() > 0.05 and torch.allclose(path.double(), ref_part, atol=1e-4)
    # "neurons": every term that involves a neuron of the sets, the explicit bilinear split
    folded = load_folded(str(sess.paths.weights(0, "A2")))[0]
    gen = torch.Generator().manual_seed(4)
    q_set = torch.rand(g.n_q_heads, M, generator=gen) < 0.3
    k_set = torch.rand(g.n_k_heads, M, generator=gen) < 0.3
    q_set[0], k_set[0] = False, False  # nothing in query head 0 and key head 0
    part = sp.part_scores(ad, folded, x, "neurons", q_set, k_set)
    assert part.shape == (2, g.n_q_heads, T, T)
    assert torch.allclose(part.double(), reference_parts(lib, folded, x, q_set, k_set)[1], atol=1e-4)
    # a head without the part contributes exactly 0: query head 0 reads key head 0 (Qwen3: so does query head 1,
    # whose own query neurons are in the part)
    assert g.q_to_k[0] == 0 and float(part[:, 0].abs().max()) == 0.0 and float(part[:, 1].abs().max()) > 0.01
    # key neurons only, of key head 1: exactly the query heads that read key head 1 get a part
    k_only = torch.zeros_like(k_set)
    k_only[1] = k_set[1]
    part = sp.part_scores(ad, folded, x, "neurons", torch.zeros_like(q_set), k_only)
    assert torch.allclose(part.double(), reference_parts(lib, folded, x, torch.zeros_like(q_set), k_only)[1],
                          atol=1e-4)
    for h in range(g.n_q_heads):
        size = float(part[:, h].abs().max())
        assert size > 0.01 if g.q_to_k[h] == 1 else size == 0.0, h
    # no neuron in the part: exactly 0; every neuron of an arm without a path: the whole map
    assert float(sp.part_scores(ad, folded, x, "neurons", torch.zeros_like(q_set), torch.zeros_like(k_set))
                 .abs().max()) == 0.0
    every = sp.part_scores(ad, folded, x, "neurons", torch.ones_like(q_set), torch.ones_like(k_set))
    assert torch.equal(every, sp.part_scores(ad, folded, x, "full"))
    for args, match in (((folded, x, "path"), "dense path"),
                        ((folded, x, "block"), "full, path or neurons"),
                        ((folded, x, "full", q_set, k_set), "no neuron sets"),
                        ((folded, x, "neurons", q_set.float(), k_set), "q_set must be a bool mask"),
                        ((folded, x, "neurons", q_set, k_set[:, :5]), "k_set must be a bool mask"),
                        ((folded, x, "neurons", q_set, None), "k_set must be a bool mask")):
        with pytest.raises(ValueError, match=match):
            sp.part_scores(ad, *args)


def _pattern(B: int, H: int, T: int, gen: torch.Generator) -> torch.Tensor:
    """A causal softmax pattern ``[B, H, T, T]`` (float64) of random scores."""
    causal = torch.ones(T, T, dtype=torch.bool).tril()
    scores = 3.0 * torch.randn(B, H, T, T, generator=gen, dtype=torch.float64)
    return torch.softmax(scores.masked_fill(~causal, float("-inf")), -1)


def _F(sums: torch.Tensor) -> float:
    """F of sums ``[B, 3, 2]`` (documents on axis 0)."""
    return sp.f_value(sums.transpose(0, 1).numpy())


def test_f_sums_equal_the_covariance_formula():
    gen = torch.Generator().manual_seed(0)
    B, H, T, mq = 3, 2, 9, 4
    causal = torch.ones(T, T, dtype=torch.bool).tril()
    p = _pattern(B, H, T, gen)
    a = torch.randn(B, H, T, T, generator=gen, dtype=torch.float64)
    b = 0.5 * a + torch.randn(B, H, T, T, generator=gen, dtype=torch.float64)

    def literal(u: torch.Tensor, v: torch.Tensor) -> np.ndarray:  # one document, head and query at a time
        out = np.zeros((B, 2))
        for n, h, t in itertools.product(range(B), range(H), range(T)):
            w, uu, vv = p[n, h, t, : t + 1], u[n, h, t, : t + 1].double(), v[n, h, t, : t + 1].double()
            out[n, int(t >= mq)] += float((w * uu * vv).sum() - (w * uu).sum() * (w * vv).sum())
        return out

    got = sp.f_sums(p, a, b, mq)
    assert got.shape == (B, 3, 2) and got.dtype == torch.float64
    for i, (u, v) in enumerate(((a, b), (a, a), (b, b))):
        assert np.allclose(got[:, i].numpy(), literal(u, v), rtol=1e-12, atol=1e-12)
    # float32 maps are accumulated in float64
    got32 = sp.f_sums(p, a.float(), b.float(), mq)
    assert got32.dtype == torch.float64
    assert np.allclose(got32[:, 0].numpy(), literal(a.float(), b.float()), rtol=1e-12, atol=1e-12)
    # (f) the split by query position adds up to the total
    total = sp.f_sums(p, a, b, 0)
    assert float(total[:, :, 0].abs().max()) == 0.0
    assert torch.allclose(got.sum(-1), total[:, :, 1], rtol=1e-12, atol=1e-12)
    every_early = sp.f_sums(p, a, b, T)
    assert float(every_early[:, :, 1].abs().max()) == 0.0
    assert torch.allclose(every_early[:, :, 0], total[:, :, 1], rtol=1e-12, atol=1e-12)
    # (h) swapping the two parts swaps xx and yy and changes nothing else
    swapped = sp.f_sums(p, b, a, mq)
    assert torch.equal(swapped[:, 0], got[:, 0]) and torch.equal(swapped[:, 1], got[:, 2])
    assert torch.equal(swapped[:, 2], got[:, 1])
    # what lies where the pattern is 0 does not count, whatever it is (not even NaN or inf)
    junk_a, junk_b = a.clone(), b.clone()
    junk_a[..., ~causal], junk_b[..., ~causal] = float("nan"), float("inf")
    assert torch.equal(sp.f_sums(p, junk_a, junk_b, mq), got)
    for bad in ((p.float(), a, b), (p, a[..., :-1, :], b), (p[0], a[0], b[0])):
        with pytest.raises(ValueError):
            sp.f_sums(*bad, mq)
    with pytest.raises(ValueError, match="one shape"):
        sp.split_dot(a, b[:, :1], mq)
    # per query head and query position: what the per-head sums of the stage add up over the queries
    w = sp.PatternWeights(p)
    per_query = sp.query_dot(w.centred(a), w.centred(b))
    assert per_query.shape == (B, H, T) and per_query.dtype == torch.float64
    by_hand = np.zeros((B, H, T))
    for n, h, t in itertools.product(range(B), range(H), range(T)):
        wt, uu, vv = p[n, h, t, : t + 1], a[n, h, t, : t + 1], b[n, h, t, : t + 1]
        by_hand[n, h, t] = float((wt * uu * vv).sum() - (wt * uu).sum() * (wt * vv).sum())
    assert np.allclose(per_query.numpy(), by_hand, rtol=1e-12, atol=1e-12)
    assert torch.allclose(sp.split_sums(per_query, mq), got[:, 0], rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError, match="one shape"):
        sp.query_dot(a, b[:, :1])


def test_covered_heads_known_answers():
    """A query head is covered in a draw if neither its query block nor the key block of its key
    head lacks a set; a head that reads no dense block never lacks one.  Planted masks with
    shared key heads (query heads 0, 1 read key head 0; 2, 3 key head 1; 4, 5 key head 2)."""
    q_to_k = (0, 0, 1, 1, 2, 2)
    unmatched = {"q": torch.tensor([[False] * 6,  # draw 0: every block has its set
                                    [False] * 6,  # draw 1: the key block of key head 1 lacks its set
                                    [False, True, False, False, False, True],  # draw 2: query blocks 1 and 5
                                    [True, False, True, True, True, False]]),  # draw 3: all but heads 1 and 5
                 "k": torch.tensor([[False, False, False],
                                    [False, True, False],
                                    [False, False, False],
                                    [True, True, False]])}
    want = [[True] * 6,
            [True, True, False, False, True, True],  # key head 1 uncovers both query heads that read it
            [True, False, True, True, True, False],
            [False, False, False, False, False, True]]  # head 5 reads no block lacking a set
    got = sp.covered_heads(unmatched, q_to_k)
    assert got.dtype == torch.bool and got.tolist() == want
    # without shared key heads the key block uncovers its own query head only
    assert sp.covered_heads({"q": torch.zeros(1, 3, dtype=torch.bool), "k": torch.tensor([[False, True, False]])},
                            (0, 1, 2)).tolist() == [[True, False, True]]


def test_f_known_answers():
    gen = torch.Generator().manual_seed(1)
    B, H, T, mq = 3, 2, 10, 4
    p = _pattern(B, H, T, gen)
    a = torch.randn(B, H, T, T, generator=gen, dtype=torch.float64)
    per_query = 5.0 * torch.randn(B, H, T, 1, generator=gen, dtype=torch.float64)  # a constant per query and head
    # (a) a part against itself, (b) against a scaled copy plus a constant per query, and against its negative
    assert _F(sp.f_sums(p, a, a, mq)) == pytest.approx(1.0, abs=1e-12)
    for c, want in ((2.5, 1.0), (0.01, 1.0), (-0.7, -1.0), (-1.0, -1.0)):
        sums = sp.f_sums(p, a, c * a + per_query, mq)
        for cols in ([0], [1], [0, 1]):
            assert _F(sums[:, :, cols]) == pytest.approx(want, abs=1e-12), (c, cols)
    # (c) uncorrelated by construction: b minus its p-weighted regression on a, query by query
    b = torch.randn(B, H, T, T, generator=gen, dtype=torch.float64)
    mean_a, mean_b = (p * a).sum(-1, keepdim=True), (p * b).sum(-1, keepdim=True)
    beta = ((p * a * b).sum(-1, keepdim=True) - mean_a * mean_b) / ((p * a * a).sum(-1, keepdim=True) - mean_a ** 2)
    beta[..., 0, :] = 0.0  # the first query has one key: no variance
    sums = sp.f_sums(p, a, b - beta * a, mq)
    assert abs(_F(sums)) < 1e-12 and float(sums[:, 1].sum()) > 1.0 and float(sums[:, 2].sum()) > 1.0
    assert abs(_F(sp.f_sums(p, a, b, mq))) > 0.01  # without the construction: not 0
    # (e) keys of weight 0 inside the causal triangle: what the parts hold there does not count
    t, s = torch.arange(T)[:, None], torch.arange(T)[None, :]
    hole = (s < t) & ((t + 2 * s) % 3 == 0)
    p0 = p.masked_fill(hole, 0.0)
    p0 = p0 / p0.sum(-1, keepdim=True)
    want = sp.f_sums(p0, a, b, mq)
    assert torch.equal(sp.f_sums(p0, a + 1e3 * hole, b - 7e2 * hole * a, mq), want)
    assert not torch.equal(sp.f_sums(p, a + 1e3 * hole, b - 7e2 * hole * a, mq), sp.f_sums(p, a, b, mq))
    # F from the sums: written out; NaN where a part is empty or a sum is not finite
    sums = sp.f_sums(p, a, b, mq).transpose(0, 1).numpy()
    assert sp.f_value(sums) == pytest.approx(f_from_sums(sums), rel=1e-14)
    assert sp.f_value(sums[:, :, 0]) == pytest.approx(f_from_sums(sums[:, :, 0]), rel=1e-14)
    empty = sp.f_sums(p, a, torch.zeros_like(a), mq)
    assert float(empty[:, 2].abs().max()) == 0.0 and float(empty[:, 0].abs().max()) == 0.0
    assert math.isnan(_F(empty)) and math.isnan(sp.f_value(np.zeros((3, 2, 4))))
    assert math.isnan(sp.f_value([[1.0], [float("inf")], [1.0]])) and math.isnan(sp.f_value([[0.0], [-1.0], [1.0]]))
    with pytest.raises(ValueError, match="xy, xx, yy"):
        sp.f_value(np.zeros((2, 4)))
    with pytest.raises(ValueError, match="float64"):
        sp.PatternWeights(p.float())
    with pytest.raises(ValueError, match="does not fit"):
        sp.PatternWeights(p).centred(a[:, :1])


# --------------------------------------------------------------------------- the stage
@pytest.mark.parametrize("arch", ["neox", "qwen"])
def test_run_comparison_equals_independent_recomputation(done_runs, tmp_path, arch):
    done = done_runs[arch]  # the comparison computed on the base run
    sess = clone(done.sess, tmp_path)
    cfg, ad, g = sess.cfg, sess.adapter, sess.adapter.geometry
    out = done.out
    assert out["skipped"] is False and out["seeds"] == [0, 1] and out["missing"] == [] and out["rejected"] == []
    assert out["n_records"] == FULL_COUNTS and out["n_f_comparisons"] == len(expected_f())
    rec, npz, index = load_outputs(sess)

    # ---- documented structure
    for key in ("experiment", "config_sha256", "provenance", "seeds", "primary_tau", "ridge_rel", "match_corr",
                "arms", "function_pass", "inputs", "xstats_sha256", "missing", "rejected", "f_docs", "f_split_pos",
                "f_comparisons", "f_skipped", "no_common_rank", "entities", "records", "summary", "n_records",
                "caveats", "compare_npz_sha256", "timing_s"):
        assert key in rec, key
    assert rec["config_sha256"] == sess.sha and rec["n_records"] == FULL_COUNTS and rec["no_common_rank"] == []
    assert rec["compare_npz_sha256"] == sha256_file(sess.paths.compare_npz)
    assert out == {"skipped": False, "compare_json": str(done.sess.paths.compare_json),
                   "compare_npz": str(done.sess.paths.compare_npz), "seeds": [0, 1], "n_records": FULL_COUNTS,
                   "n_f_comparisons": len(expected_f()), "missing": [], "rejected": [], "f_skipped": rec["f_skipped"],
                   "not_planned": []}
    # every file that was read is recorded with its content hash
    files = {(seed, arm, "weights"): sess.paths.weights(seed, arm) for seed in (0, 1) for arm in ARMS}
    files.update({(seed, arm, "decompose_npz"): sess.paths.decompose_npz(seed, arm)
                  for seed in (0, 1) for arm in ("A2", "A2dense")})
    assert {(item["seed"], item["arm"], item["file"]): item["sha256"] for item in rec["inputs"]} == {
        key: sha256_file(path) for key, path in files.items()}
    assert len(rec["inputs"]) == len(files) and rec["xstats_sha256"] == sha256_file(sess.paths.xstats_npz)
    assert rec["arms"] == {"budget": ["A2", "A2dense"], "path": ["A4r2"], "bias_only": ["A3"],
                           "neuron_stability": ["A1", "A2"]}
    assert rec["function_pass"] == {"n_docs": 4, "seq_len": SEQ_LEN, "window_offset": 0, "min_query_pos": 8,
                                    "fold_rule": rec["function_pass"]["fold_rule"], "n_entities": 8}
    assert rec["f_split_pos"] == F_SPLIT == sp.F_SPLIT_POS and rec["f_docs"] == 4
    assert "comparable only up to" in rec["caveats"]["write_block_path"]
    n_rec = sum(FULL_COUNTS.values())
    assert len(rec["records"]) == n_rec and npz["sim"].shape == (n_rec, g.n_q_heads, g.n_q_heads)
    assert npz["sim"].dtype == np.float32
    assert npz["record_empty_a"].shape == npz["record_empty_b"].shape == (n_rec, g.n_q_heads)
    assert npz["record_empty_a"].dtype == npz["record_empty_b"].dtype == np.bool_
    for i, r in enumerate(rec["records"]):
        for key in ("kind", "side", "rank", "arm_a", "seed_a", "arm_b", "seed_b", "matched", "null_mean", "null_q95",
                    "n_null", "matched_median", "frac_above_null_q95", "n_empty_a", "n_empty_b", "n_one_empty",
                    "n_both_empty"):
            assert key in r, key
        H = g.n_k_heads if r["side"] == "k" else g.n_q_heads
        assert int(npz["record_n_heads"][i]) == H == len(r["matched"])
        assert (str(npz["record_kind"][i]), str(npz["record_side"][i]), str(npz["record_arm_a"][i]),
                int(npz["record_seed_a"][i]), str(npz["record_arm_b"][i]), int(npz["record_seed_b"][i])) == (
            r["kind"], r["side"], r["arm_a"], r["seed_a"], r["arm_b"], r["seed_b"])
        assert int(npz["record_rank"][i]) == (-1 if r["rank"] is None else r["rank"])
        sim = npz["sim"][i]
        assert np.isnan(sim[H:]).all() and np.isnan(sim[:, H:]).all()  # padding of key-side records
        empty_a, empty_b = npz["record_empty_a"][i], npz["record_empty_b"][i]
        assert not empty_a[H:].any() and not empty_b[H:].any()
        again = sp.comparison_record(r["kind"], r["side"], r["rank"], r["arm_a"], r["seed_a"], r["arm_b"],
                                     r["seed_b"], sim[:H, :H], empty_a[:H], empty_b[:H])
        assert np.allclose(floats(r["matched"]), again["matched"], atol=1e-6, equal_nan=True)
        for key in ("null_mean", "null_q95", "matched_median", "frac_above_null_q95"):
            assert np.isclose(as_float(r[key]), again[key], atol=1e-6, equal_nan=True), key
        for key in ("n_null", "n_matched", "n_empty_a", "n_empty_b", "n_one_empty", "n_both_empty"):
            assert r[key] == again[key], key
        # the only empty head of this run: query and key head 0 of the block of A2 in seed 1
        for name, (arm, seed) in (("a", (r["arm_a"], r["seed_a"])), ("b", (r["arm_b"], r["seed_b"]))):
            only_head0 = (arm, seed) == ("A2", 1) and r["kind"] != "neuron_match"
            assert r[f"n_empty_{name}"] == int(only_head0), (r["kind"], name)
        assert r["n_both_empty"] == 0

    def sim_of(*key) -> np.ndarray:
        i = index[key]
        H = int(npz["record_n_heads"][i])
        return npz["sim"][i][:H, :H].astype(np.float64)

    # ---- (1) reading subspaces and (4) writing directions against QR + SVD
    with np.load(sess.paths.xstats_npz) as f:
        cov = f["cov"]
    assert cov.shape == (g.d_model, g.d_model)
    weights = {(arm, seed): load_folded(str(sess.paths.weights(seed, arm)))[0] for arm in ARMS for seed in (0, 1)}
    blocks = {(arm, seed): block_file(sess, seed, arm) for arm in ("A2", "A2dense") for seed in (0, 1)}
    metrics = {"": cov, "_euclid": np.eye(g.d_model)}
    for side, H in (("q", g.n_q_heads), ("k", g.n_k_heads)):
        dp_A = {seed: weights["A4r2", seed].side(side).dp_A.numpy() for seed in (0, 1)}
        dp_B = {seed: weights["A4r2", seed].side(side).dp_B.numpy() for seed in (0, 1)}
        for suffix, metric in metrics.items():
            for arm, seed in blocks:
                got = sim_of("read_block_path" + suffix, side, 2, arm, seed, "A4r2", seed)
                want = reference_sim(blocks[arm, seed][f"rrr_A_{side}_r2"], dp_A[seed], metric)
                assert got.shape == (H, H) and np.allclose(got, want, atol=1e-4, equal_nan=True)
            for arm in ("A2", "A2dense"):
                for r in cfg.eval.rrr_ranks:
                    got = sim_of("read_block_block" + suffix, side, r, arm, 0, arm, 1)
                    want = reference_sim(blocks[arm, 0][f"rrr_A_{side}_r{r}"], blocks[arm, 1][f"rrr_A_{side}_r{r}"],
                                         metric)
                    assert np.allclose(got, want, atol=1e-4, equal_nan=True)
            got = sim_of("read_path_path" + suffix, side, 2, "A4r2", 0, "A4r2", 1)
            assert np.allclose(got, reference_sim(dp_A[0], dp_A[1], metric), atol=1e-4)
        for arm, seed in blocks:
            got = sim_of("write_block_path", side, 2, arm, seed, "A4r2", seed)
            want = reference_sim(blocks[arm, seed][f"rrr_V_{side}_r2"].transpose(0, 2, 1),
                                 dp_B[seed].transpose(0, 2, 1), np.eye(g.d_head))
            assert np.allclose(got, want, atol=1e-4, equal_nan=True)
        # the block of A2 in seed 1 reads nothing in head 0: 0 there (and in the null), positive elsewhere
        empty = sim_of("read_block_path", side, 2, "A2", 1, "A4r2", 1)
        assert (empty[0] == 0).all() and (empty[1:] > 0).all()
        empty = sim_of("read_block_block", side, 4, "A2", 0, "A2", 1)
        assert (empty[:, 0] == 0).all() and (empty[:, 1:] > 0).all()
        stored = rec["records"][index["read_block_block", side, 4, "A2", 0, "A2", 1]]
        assert stored["n_null"] == H * (H - 1) and stored["n_matched"] == H and stored["matched"][0] == 0.0
        assert (stored["n_empty_a"], stored["n_empty_b"], stored["n_one_empty"]) == (0, 1, 1)

    # ---- (2) function comparison against the explicit bilinear split in float64
    primary = [d[0] for d in definitions(cfg)].index("primary")
    ids = sess.pool.eval_windows(0, n_docs=cfg.eval.block_docs)
    x = ad.capture_x(sess.model, ids)
    mq = cfg.eval.link_min_query_pos  # the extras centre from here on; F does not use it
    lib = LibraryPost(sess.model, g.layer)
    centred = {}
    for seed in (0, 1):
        for arm in ("A2", "A2dense"):
            masks = [torch.from_numpy(blocks[arm, seed][f"dense_mask_{s}"][primary]) for s in "qk"]
            centred["block", arm, seed] = reference_parts(lib, weights[arm, seed], x, *masks)
        centred["path", "A4r2", seed] = reference_parts(lib, weights["A4r2", seed], x)
        centred["bias", "A3", seed] = reference_parts(lib, weights["A3", seed], x)
    mask = None
    for key, (full, part) in centred.items():
        (c_full, mask), c_part = centre_by_hand(full, mq), centre_by_hand(part, mq)[0]
        centred[key] = (c_full, c_part)
    assert [(e["kind"], e["arm"], e["seed"]) for e in rec["entities"]] == [
        ("block", "A2", 0), ("block", "A2dense", 0), ("path", "A4r2", 0), ("bias", "A3", 0),
        ("block", "A2", 1), ("block", "A2dense", 1), ("path", "A4r2", 1), ("bias", "A3", 1)]
    for i, ent in enumerate(rec["entities"]):
        c_full, c_part = centred[ent["kind"], ent["arm"], ent["seed"]]
        share = (c_part * c_full).sum((0, 2, 3)) / c_full.square().sum((0, 2, 3))
        r2 = brute_r2(c_part, mask)
        if (ent["kind"], ent["arm"], ent["seed"]) == ("block", "A2", 1):  # query head 0 has no dense part
            assert float(c_part[:, 0].abs().max()) == 0.0
            assert ent["n_dense_q"][0] == 0 and ent["n_dense_k"][0] == 0
            assert np.isnan(as_float(ent["cov_share"][0])) and np.isnan(as_float(ent["r2_dist"][0]))
            share[0] = float("nan")
        assert np.allclose(floats(ent["cov_share"]), share.numpy(), atol=1e-4, equal_nan=True)
        assert np.allclose(floats(ent["r2_dist"]), r2.numpy(), atol=1e-4, equal_nan=True)
        assert np.allclose(npz["entity_cov_share"][i], share.numpy(), atol=1e-4, equal_nan=True)
        assert np.allclose(npz["entity_r2_dist"][i], r2.numpy(), atol=1e-4, equal_nan=True)
        assert (str(npz["entity_kind"][i]), str(npz["entity_arm"][i]), int(npz["entity_seed"][i])) == (
            ent["kind"], ent["arm"], ent["seed"])
        assert ent["rank"] == {"block": None, "path": 2, "bias": 0}[ent["kind"]]
        if ent["kind"] == "block":
            file = blocks[ent["arm"], ent["seed"]]
            assert ent["n_dense_q"] == file["dense_mask_q"][primary].sum(1).tolist()
            assert ent["n_dense_k"] == file["dense_mask_k"][primary].sum(1).tolist()

    def cosine(a, b) -> np.ndarray:
        return cosine_reference(centred[a][1], centred[b][1])

    n_func = 0
    for seed in (0, 1):
        for arm in ("A2", "A2dense"):
            got = sim_of("func_block_path", "both", 2, arm, seed, "A4r2", seed)
            assert np.allclose(got, cosine(("block", arm, seed), ("path", "A4r2", seed)), atol=5e-5, equal_nan=True)
            got = sim_of("func_block_bias", "both", 0, arm, seed, "A3", seed)
            assert np.allclose(got, cosine(("block", arm, seed), ("bias", "A3", seed)), atol=5e-5, equal_nan=True)
            n_func += 2
    for kind, arm, rank in (("block", "A2", None), ("block", "A2dense", None), ("path", "A4r2", 2), ("bias", "A3", 0)):
        got = sim_of(f"func_{kind}_{kind}", "both", rank, arm, 0, arm, 1)
        want = cosine((kind, arm, 0), (kind, arm, 1))
        assert np.allclose(got, want, atol=5e-5, equal_nan=True) and np.isfinite(got).all()
        # a dense part against none: 0 (head 0 of the block of A2 in seed 1)
        assert (got[:, 0] == 0).all() == ((kind, arm) == ("block", "A2"))
        n_func += 1
    assert (sim_of("func_block_path", "both", 2, "A2", 1, "A4r2", 1)[0] == 0).all()
    assert n_func == sum(v for k, v in FULL_COUNTS.items() if k.startswith("func_"))

    # ---- (3) neuron matching against np.corrcoef and explicit loops
    for arm in ("A1", "A2"):
        for side in "qk":
            r = rec["records"][index["neuron_match", side, None, arm, 0, arm, 1]]
            z = [weights[arm, seed].side(side).forward_parts(x)[0].double().flatten(0, 1).numpy() for seed in (0, 1)]
            dense = [blocks[arm, seed][f"dense_mask_{side}"][primary] for seed in (0, 1)] if arm == "A2" else [None,
                                                                                                             None]
            want = neuron_match_reference(z[0], z[1], *dense)
            assert r["n_tokens"] == 4 * SEQ_LEN and r["threshold"] == 0.7 and r["n_null"] == 0
            assert np.allclose(floats(r["matched"]), want["matched"], atol=1e-12, equal_nan=True)
            assert r["n_fired"] == want["n_fired"] and 0 < r["n_fired"]
            for key in ("matched_frac", "matched_frac_a_to_b", "matched_frac_b_to_a"):
                assert as_float(r[key]) == pytest.approx(want[key], abs=1e-12), key
            if arm == "A2":
                assert r["dense"]["n_dense"] == want["dense"]["n_dense"] > 0
                for key in ("matched_frac", "best_is_dense_frac", "matched_best_is_dense_frac"):
                    assert np.isclose(as_float(r["dense"][key]), want["dense"][key], atol=1e-12, equal_nan=True), key
            else:
                assert r["dense"] == {"skipped": "not a budget arm"}

    # ---- summary per comparison type and pair of arms: matched values against the pooled null
    def group(key: tuple) -> tuple:
        return key[0], key[1], key[2], key[3], key[5]  # kind, side, rank, arm_a, arm_b

    for row in rec["summary"]:
        keys = [key for key in index if group(key) == (row["kind"], row["side"], row["rank"], row["arm_a"],
                                                       row["arm_b"])]
        mats = [sim_of(*key) for key in keys]
        assert row["n_records"] == len(mats) > 0
        for name in ("n_one_empty", "n_both_empty"):
            assert row[name] == sum(rec["records"][index[key]][name] for key in keys), name
        matched = np.concatenate([np.diag(m) for m in mats])
        null = np.concatenate([m[~np.eye(len(m), dtype=bool)] for m in mats])
        matched, null = matched[np.isfinite(matched)], null[np.isfinite(null)]
        assert row["n_matched"] == matched.size and row["n_null"] == null.size
        assert as_float(row["matched_median"]) == pytest.approx(np.median(matched), abs=1e-6)
        if null.size:
            q95 = np.quantile(null, 0.95)
            assert as_float(row["null_q95"]) == pytest.approx(q95, abs=1e-6)
            assert as_float(row["frac_above_null_q95"]) == pytest.approx((matched > q95).mean(), abs=1e-12)
    assert len(rec["summary"]) == len({group(key) for key in index})
    assert {(row["kind"], row["arm_a"], row["arm_b"]) for row in rec["summary"] if row["side"] == "q"} >= {
        ("read_block_block", "A2", "A2"), ("read_block_block", "A2dense", "A2dense"),
        ("neuron_match", "A1", "A1"), ("neuron_match", "A2", "A2")}

    # ---- (5) the function comparison F: the covariance formula as written, on the pattern of the
    # Hugging Face layer, with every part from the explicit bilinear split in float64
    assert f_rows(rec) == expected_f() and rec["f_docs"] == cfg.eval.block_docs
    assert rec["f_skipped"] == [{"kind": "neighbors", "rank": None, "draw": None, "arm_a": "A2", "seed_a": 0,
                                 "arm_b": "A2", "seed_b": 1, "reason": "the decompositions hold 4 and 4 neighbour "
                                                                       "draws: F for the first 4 of 10"}]
    assert npz["f_sums"].shape == (len(expected_f()), 3, 2, cfg.eval.block_docs)
    assert npz["f_sums"].dtype == np.float64
    p = eager_pattern(arch, ids, g.layer)
    p = p / p.sum(-1, keepdim=True)
    nothing = [torch.zeros(H, 2 * g.d_head, dtype=torch.bool) for H in (g.n_q_heads, g.n_k_heads)]
    parts = {}

    def part(kind: str, arm: str, seed: int, draw: int | None) -> torch.Tensor:
        if (kind, arm, seed, draw) not in parts:
            folded = weights[arm, seed]
            if kind == "full":
                parts[kind, arm, seed, draw] = reference_parts(lib, folded, x, *nothing)[0]
            elif kind == "path":
                parts[kind, arm, seed, draw] = reference_parts(lib, folded, x)[1]
            else:
                name, index_ = ("dense_mask", primary) if kind == "block" else ("nb_mask", draw)
                masks = [torch.from_numpy(blocks[arm, seed][f"{name}_{s}"][index_]) for s in "qk"]
                parts[kind, arm, seed, draw] = reference_parts(lib, folded, x, *masks)[1]
        return parts[kind, arm, seed, draw]

    sides = {"block": ("block", "block"), "block_full": ("full", "full"), "neighbors": ("neighbors", "neighbors"),
             "path": ("path", "path"), "path_full": ("full", "full"), "block_vs_path": ("block", "path")}
    n_docs = cfg.eval.block_docs
    assert npz["f_sums"].shape == (len(expected_f()), 3, 2, n_docs) and npz["f_sums"].dtype == np.float64
    assert npz["f_sums_head"].shape == (len(expected_f()), 3, n_docs, g.n_q_heads)
    assert npz["f_sums_head"].dtype == np.float64
    for j, r in enumerate(rec["f_comparisons"]):
        kind_a, kind_b = sides[r["kind"]]
        part_a = part(kind_a, r["arm_a"], r["seed_a"], r["draw"])
        part_b = part(kind_b, r["arm_b"], r["seed_b"], r["draw"])
        # split at query position 32, whatever eval.link_min_query_pos (8 here) says
        want = literal_f_sums(p, part_a, part_b, F_SPLIT)  # [N, 3, 2]
        got = npz["f_sums"][j].transpose(2, 0, 1)
        scale = np.abs(want).max()
        assert scale > 1e-2 and np.allclose(got, want, rtol=1e-4, atol=1e-6 * scale), r
        assert np.abs(want[..., 1]).max() > 1e-3 * scale  # the windows reach past the split
        # (f) the split by query position adds up to the sums over all queries
        assert np.allclose(got.sum(-1), literal_f_sums(p, part_a, part_b, 0)[..., 1], rtol=1e-4, atol=1e-6 * scale)
        # the sums per query head (over all queries), and the two reductions agree
        want_head = literal_f_sums_head(p, part_a, part_b)  # [3, N, Hq]
        assert np.allclose(npz["f_sums_head"][j], want_head, rtol=1e-4, atol=1e-6 * scale), r
        assert np.allclose(npz["f_sums_head"][j].sum(-1), npz["f_sums"][j].sum(1), rtol=1e-12, atol=1e-12 * scale)
        for name, cols in (("f", [0, 1]), ("f_early", [0]), ("f_late", [1])):
            assert as_float(r[name]) == pytest.approx(f_from_sums(want[:, :, cols].transpose(1, 0, 2)), abs=1e-5)
            # and exactly the formula (written out here) applied to the sums the NPZ stores
            assert as_float(r[name]) == pytest.approx(f_from_sums(npz["f_sums"][j][:, cols]), rel=1e-12, abs=0)
        assert as_float(r["f"]) == pytest.approx(f_over_heads(npz["f_sums_head"][j], range(g.n_q_heads)), rel=1e-12)
        # the dense blocks without a set in a neighbour draw, and the query heads covered in both seeds, read off
        # the files: a head is covered if neither its query block nor the key block of its key head lacks a set
        if r["kind"] != "neighbors":
            assert r["unmatched_a"] is None and r["unmatched_b"] is None and r["covered_heads"] is None
            continue
        covered = set(range(g.n_q_heads))
        for who in "ab":
            file = blocks[r[f"arm_{who}"], r[f"seed_{who}"]]
            lacking = {s: [h for h in range(file[f"nb_mask_{s}"].shape[1]) if file[f"dense_mask_{s}"][primary][h].any()
                           and not file[f"nb_mask_{s}"][r["draw"]][h].any()] for s in "qk"}
            assert r[f"unmatched_{who}"] == lacking, (r, who)
            covered -= {h for h in range(g.n_q_heads) if h in lacking["q"] or g.q_to_k[h] in lacking["k"]}
        assert r["covered_heads"] == sorted(covered), r

    # ---- idempotent
    here = {**out, "compare_json": str(sess.paths.compare_json), "compare_npz": str(sess.paths.compare_npz)}
    stamp = (sess.paths.compare_json.stat().st_mtime_ns, sess.paths.compare_npz.stat().st_mtime_ns)
    again = sp.run_comparison(sess)
    assert again == {**here, "skipped": True}
    assert (sess.paths.compare_json.stat().st_mtime_ns, sess.paths.compare_npz.stat().st_mtime_ns) == stamp
    forced = sp.run_comparison(sess, force=True)
    assert forced == here and sess.paths.compare_json.stat().st_mtime_ns != stamp[0]
    assert read_json(sess.paths.compare_json)["records"] == rec["records"]
    assert read_json(sess.paths.compare_json)["f_comparisons"] == rec["f_comparisons"]


@pytest.mark.parametrize("arch", ["neox", "qwen"])
def test_same_function_in_another_basis_is_recognised(base_runs, tmp_path, arch):
    """Planted known answer.  Seed 1 is seed 0 written differently: neurons permuted within
    every head, the low-rank path re-mixed (``B R^-1 R A``), the block's reading directions
    re-mixed.  Function and subspaces are identical, coordinates are not."""
    sess = clone(base_runs[arch], tmp_path)
    cfg, g = sess.cfg, sess.adapter.geometry
    gen = torch.Generator().manual_seed(5)
    primary = [d[0] for d in definitions(cfg)].index("primary")

    def mixing(*shape) -> torch.Tensor:
        r = shape[-1]
        return torch.eye(r) * 1.5 + 0.4 * torch.randn(*shape, generator=gen)

    perms = {}
    for arm in ARMS:
        folded = load_folded(str(sess.paths.weights(0, arm)))[0]
        for name in "qk":
            side = folded.side(name)
            perm = torch.stack([torch.randperm(side.n_neurons, generator=gen) for _ in range(side.n_heads)])
            perms[arm, name] = perm
            rows = torch.arange(side.n_heads)[:, None]
            side.W, side.b, side.dec = side.W[rows, perm], side.b[rows, perm], side.dec[rows, perm]
            if side.dp_A is not None:
                R = mixing(side.n_heads, 2, 2)
                side.dp_A, side.dp_B = R @ side.dp_A, side.dp_B @ torch.linalg.inv(R)
        save_folded(str(sess.paths.weights(1, arm)), folded, {"arm": arm, "seed": "1"})
    path0 = load_folded(str(sess.paths.weights(0, "A4r2")))[0]
    for arm in ("A2", "A2dense"):
        files = {0: block_file(sess, 0, arm)}
        if arm == "A2":  # plant: at rank 2 the block reads and writes what the path of its seed does
            for name in "qk":
                side = path0.side(name)
                files[0][f"rrr_A_{name}_r2"] = (mixing(side.n_heads, 2, 2) @ side.dp_A).numpy()
                files[0][f"rrr_V_{name}_r2"] = (side.dp_B @ mixing(side.n_heads, 2, 2)).numpy()
        files[1] = dict(files[0])
        for name in "qk":
            H = g.n_q_heads if name == "q" else g.n_k_heads
            for key in ("dense_mask", "nb_mask"):  # the same neurons, in the new order
                mask0 = torch.from_numpy(files[0][f"{key}_{name}"])
                files[1][f"{key}_{name}"] = torch.stack(
                    [m[torch.arange(H)[:, None], perms[arm, name]] for m in mask0]).numpy()
            for r in cfg.eval.rrr_ranks:
                files[1][f"rrr_A_{name}_r{r}"] = (mixing(H, r, r) @ torch.from_numpy(files[0][f"rrr_A_{name}_r{r}"])
                                                  ).numpy()
        for seed in (0, 1):
            save_block(sess, seed, arm, files[seed])

    out = sp.run_comparison(sess)
    assert out["n_records"] == FULL_COUNTS and out["missing"] == [] and out["rejected"] == []
    rec, npz, index = load_outputs(sess)

    def record(*key) -> dict:
        return rec["records"][index[key]]

    def sim_of(*key) -> np.ndarray:
        i = index[key]
        H = int(npz["record_n_heads"][i])
        return npz["sim"][i][:H, :H].astype(np.float64)

    # every seed finds the same reading subspace again; mismatched heads are at chance
    for side, H in (("q", g.n_q_heads), ("k", g.n_k_heads)):
        keys = [("read_path_path", side, 2, "A4r2", 0, "A4r2", 1)]
        keys += [("read_block_block", side, r, arm, 0, arm, 1) for arm in ("A2", "A2dense") for r in cfg.eval.rrr_ranks]
        keys += [("read_block_path", side, 2, "A2", seed, "A4r2", seed) for seed in (0, 1)]
        keys += [("write_block_path", side, 2, "A2", seed, "A4r2", seed) for seed in (0, 1)]
        for key in keys:
            r = record(*key)
            assert np.allclose(floats(r["matched"]), 1.0, atol=1e-4), key
            assert as_float(r["matched_median"]) == pytest.approx(1.0, abs=1e-4)
            null = sim_of(*key)[~np.eye(H, dtype=bool)]
            assert null.max() < 0.9 and as_float(r["null_mean"]) < 0.6, key
            assert as_float(r["frac_above_null_q95"]) == 1.0, key
            euclid = record(key[0] + "_euclid", *key[1:]) if key[0].startswith("read") else None
            assert euclid is None or np.allclose(floats(euclid["matched"]), 1.0, atol=1e-4)
        # the unplanted block (A2dense) does not read what the path reads
        other = record("read_block_path", side, 2, "A2dense", 0, "A4r2", 0)
        assert floats(other["matched"]).max() < 0.9
    # the function comparison gives cosine 1 for an entity with itself, in whatever coordinates
    for kind, arm, rank in (("block", "A2", None), ("block", "A2dense", None), ("path", "A4r2", 2), ("bias", "A3", 0)):
        r = record(f"func_{kind}_{kind}", "both", rank, arm, 0, arm, 1)
        assert np.allclose(floats(r["matched"]), 1.0, atol=1e-4), (kind, arm)
        assert as_float(r["null_q95"]) < 0.95 and as_float(r["frac_above_null_q95"]) == 1.0
    for arm in ("A2", "A2dense"):  # identical functions: within-seed comparisons agree between the seeds
        for kind, other, rank in (("func_block_path", "A4r2", 2), ("func_block_bias", "A3", 0)):
            within = [sim_of(kind, "both", rank, arm, seed, other, seed) for seed in (0, 1)]
            assert np.allclose(within[0], within[1], atol=1e-4)
    ent = {(e["kind"], e["arm"], e["seed"]): e for e in rec["entities"]}
    for kind, arm in (("block", "A2"), ("block", "A2dense"), ("path", "A4r2"), ("bias", "A3")):
        for key in ("cov_share", "r2_dist"):
            assert np.allclose(floats(ent[kind, arm, 0][key]), floats(ent[kind, arm, 1][key]), atol=1e-4), key
    # so does F: 1 for every part of one arm in the two seeds, the same block-vs-path value in both
    assert assert_f(rec, WITHIN_ARM, 1.0, tol=1e-9) == len(expected_f()) - 4
    for (rank, seed), fs in versus(rec).items():
        assert np.allclose(fs, versus(rec)[rank, 0], atol=1e-5, rtol=0), (rank, seed)
    # every neuron that fires has an exact partner; the partner of a dense neuron is dense
    x = sess.adapter.capture_x(sess.model, sess.pool.eval_windows(0, n_docs=cfg.eval.block_docs))
    for arm in ("A1", "A2"):
        for side in "qk":
            r = record("neuron_match", side, None, arm, 0, arm, 1)
            assert floats(r["matched"]).tolist() == [1.0] * len(r["matched"])
            assert r["matched_frac"] == r["matched_frac_a_to_b"] == r["matched_frac_b_to_a"] == 1.0
            if arm == "A2":
                folded = load_folded(str(sess.paths.weights(0, arm)))[0]
                fires = (folded.side(side).forward_parts(x)[0] > 0).flatten(0, 1).any(0)
                dense = torch.from_numpy(block_file(sess, 0, arm)[f"dense_mask_{side}"][primary])
                assert r["dense"]["n_dense"] == 2 * int(dense.sum()) > 0
                assert r["dense"]["matched_frac"] == pytest.approx(float((fires & dense).sum() / dense.sum()))
                assert r["dense"]["best_is_dense_frac"] == 1.0 and r["dense"]["matched_best_is_dense_frac"] == 1.0
    # control: with the masks of seed 1 left in the old neuron order the partners are no longer dense
    stale = block_file(sess, 1, "A2")
    for name in "qk":
        for key in ("dense_mask", "nb_mask"):
            stale[f"{key}_{name}"] = block_file(sess, 0, "A2")[f"{key}_{name}"]
    save_block(sess, 1, "A2", stale)
    sp.run_comparison(sess, force=True)
    rec, npz, index = load_outputs(sess)
    for side in "qk":
        r = record("neuron_match", side, None, "A2", 0, "A2", 1)
        assert r["matched_frac"] == 1.0 and as_float(r["dense"]["best_is_dense_frac"]) < 0.6
        assert floats(record("func_block_block", "both", None, "A2", 0, "A2", 1)["matched"]).max() < 0.9
    fs = f_of(rec)
    assert fs["block", None, None, "A2", 0, "A2", 1][0] < 0.9
    assert all(fs["neighbors", None, i, "A2", 0, "A2", 1][0] < 0.9 for i in range(4))


@pytest.mark.parametrize("arch", ["neox", "qwen"])
def test_f_of_an_arm_against_its_negation(done_runs, tmp_path, arch):
    """Known answer (b), F = -1.  Seed 1 is seed 0 with the raw queries of every arm negated
    (both architectures: the query/key norm of Qwen3 is odd, RoPE linear): every score map, and
    so every part, is negated exactly.  F is -1 for every part of one arm (a seed compared with
    itself, or a covariance that lost its sign, would give +1), and block-vs-path is the same in
    both seeds, F(-a, -b) = F(a, b).  (Known answer (a), F = 1 for the same function, is
    :func:`test_same_function_in_another_basis_is_recognised`: there seed 1 holds the neurons in
    another order, so a part that does not follow its neurons gives F < 1.)"""
    sess = clone(done_runs[arch].sess, tmp_path)
    g = sess.adapter.geometry
    flip = -torch.eye(g.d_head).repeat(g.n_q_heads, 1, 1)
    copy_seed(sess, lambda arm, folded: remap(folded, {"q": flip}))
    sp.run_comparison(sess, force=True)
    rec = read_json(sess.paths.compare_json)
    assert f_rows(rec) == expected_f() and rec["rejected"] == []
    assert assert_f(rec, WITHIN_ARM, -1.0, tol=1e-9) == len(expected_f()) - 4
    for rank in (0, 2):
        assert versus(rec)[rank, 1] == versus(rec)[rank, 0] and abs(versus(rec)[rank, 0][0]) < 0.999


@pytest.mark.parametrize("arch", ["neox", "qwen"])
def test_f_is_invariant_under_maps_that_keep_the_scores(base_runs, tmp_path, arch):
    """Known answers (d) and (b).  Seed 1 is seed 0 in other coordinates.  GPT-NeoX (no query/key
    norm, RoPE on the first dimensions): the same random rotation of the non-rotary dimensions of
    the raw queries and keys (scores unchanged), queries x 2.5 and keys x 0.5 (every map x 1.25),
    and a constant key offset in the non-rotary dimensions for the arms with a static bias (a
    constant per query added to their path and full maps).  Qwen3 (per-dimension norm weights,
    RoPE on every pair ``(i, i + d/2)``): the same random sign of every RoPE pair on both sides,
    which commutes with the norm and RoPE.  (A scale of the raw queries is not a symmetry of
    Qwen3: the norm's epsilon counts where the raw query is small, and the raw query of a
    replacement is exactly 0 where none of its neurons fires.)  F is 1 for every part of one arm."""
    sess = clone(base_runs[arch], tmp_path)
    g = sess.adapter.geometry
    gen = torch.Generator().manual_seed(8)
    d, rot = g.d_head, g.rotary_dims
    if arch == "neox":
        assert 0 < rot < d and g.n_q_heads == g.n_k_heads
        R = torch.eye(d).repeat(g.n_q_heads, 1, 1)
        R[:, rot:, rot:] = torch.linalg.qr(torch.randn(g.n_q_heads, d - rot, d - rot, generator=gen))[0]
        maps = {"q": 2.5 * R, "k": 0.5 * R}
        offset = torch.zeros(g.n_k_heads, d)
        offset[:, rot:] = torch.randn(g.n_k_heads, d - rot, generator=gen)
    else:
        assert rot == d
        half = torch.where(torch.rand(d // 2, generator=gen) < 0.5, -1.0, 1.0)
        assert (half < 0).any() and (half > 0).any()
        signs = torch.diag(torch.cat([half, half]))
        maps = {"q": signs.repeat(g.n_q_heads, 1, 1), "k": signs.repeat(g.n_k_heads, 1, 1)}
        offset = None

    def keep_scores(arm: str, folded: FoldedQK) -> None:
        remap(folded, maps)
        if offset is not None and folded.k.dp_bias is not None:
            folded.k.dp_bias = folded.k.dp_bias + offset

    copy_seed(sess, keep_scores)
    sp.run_comparison(sess)
    rec = read_json(sess.paths.compare_json)
    assert f_rows(rec) == expected_f() and rec["rejected"] == []
    assert assert_f(rec, WITHIN_ARM, 1.0, tol=1e-9) == len(expected_f()) - 4
    for rank in (0, 2):
        assert np.allclose(versus(rec)[rank, 1], versus(rec)[rank, 0], atol=1e-5, rtol=0)
    # the maps did change the coordinates: the raw keys of the bias arm are not those of seed 0
    k0, k1 = (load_folded(str(sess.paths.weights(seed, "A3")))[0].k.dp_bias for seed in (0, 1))
    assert float((k0 - k1).abs().max()) > 0.1


def plant_block_as_path(sess, seed: int, path_arm: str) -> None:
    """Seed ``seed`` rewritten so that the dense block of A2 computes exactly what the dense path
    of ``path_arm`` computes.  The first ``n = 1 + 2 r`` neurons of every head of ``path_arm`` are
    silenced (they never fire); A2 becomes ``path_arm`` without its path, the path moved into these
    neurons: neuron 0 is always 1 and writes the static bias, neurons ``1 + 2 j`` and ``2 + 2 j``
    are ``relu(+-A_j x)`` and write ``+-B_j`` (``relu(u) - relu(-u) = u``).  The dense neurons of
    A2 (primary definition) are exactly these ``n`` on both sides: the raw queries and keys of
    the two arms are equal, and A2's block is the path."""
    folded = load_folded(str(sess.paths.weights(seed, path_arm)))[0]
    sides, masks = {}, {}
    for name in "qk":
        s = folded.side(name)
        r = 0 if s.dp_A is None else int(s.dp_A.shape[1])
        n = 1 + 2 * r
        W, b, dec = s.W.clone(), s.b.clone(), s.dec.clone()
        W[:, 0], b[:, 0], dec[:, 0] = 0.0, 1.0, s.dp_bias
        for j in range(r):
            for k, sign in ((1 + 2 * j, 1.0), (2 + 2 * j, -1.0)):
                W[:, k], b[:, k], dec[:, k] = sign * s.dp_A[:, j], 0.0, sign * s.dp_B[:, :, j]
        s.W[:, :n], s.b[:, :n] = 0.0, -1.0
        sides[name] = FoldedSide(W=W, b=b, dec=dec, activation=s.activation)
        masks[name] = np.zeros((s.n_heads, s.n_neurons), dtype=bool)
        masks[name][:, :n] = True
    save_folded(str(sess.paths.weights(seed, path_arm)), folded, {"arm": path_arm, "seed": str(seed)})
    save_folded(str(sess.paths.weights(seed, "A2")), FoldedQK(q=sides["q"], k=sides["k"], activation=folded.activation),
                {"arm": "A2", "seed": str(seed)})
    arrays = block_file(sess, seed, "A2")
    for name in "qk":
        arrays[f"dense_mask_{name}"][0] = masks[name]  # the primary definition
    save_block(sess, seed, "A2", arrays)


@pytest.mark.parametrize("arch", ["neox", "qwen"])
def test_f_finds_a_block_that_computes_what_a_path_computes(base_runs, tmp_path, arch):
    """Planted known answer for block_vs_path.  In seed 0 the block of A2 is the static bias of
    A3 (rank 0), in seed 1 the static bias and rank-2 map of A4r2: F is 1 for exactly these two
    and below 1 for the other two."""
    sess = clone(base_runs[arch], tmp_path)
    plant_block_as_path(sess, 0, "A3")
    plant_block_as_path(sess, 1, "A4r2")
    sp.run_comparison(sess)
    rec, _, index = load_outputs(sess)
    assert rec["rejected"] == [] and f_rows(rec) == expected_f()
    found = versus(rec)
    assert np.allclose(found[0, 0], 1.0, atol=1e-9, rtol=0) and np.allclose(found[2, 1], 1.0, atol=1e-9, rtol=0)
    assert found[2, 0][0] < 0.99 and found[0, 1][0] < 0.99
    # the extras agree: cosine 1 of the centred dense-part maps in every head
    for key in (("func_block_bias", "both", 0, "A2", 0, "A3", 0), ("func_block_path", "both", 2, "A2", 1, "A4r2", 1)):
        assert np.allclose(floats(rec["records"][index[key]]["matched"]), 1.0, atol=1e-6), key


@pytest.mark.parametrize("arch", ["neox", "qwen"])
def test_f_of_parts_in_different_heads_is_zero(base_runs, tmp_path, arch):
    """Known answer (c): two parts in different query heads are uncorrelated under any pattern,
    because in every head one of them is exactly 0.  The dense neurons of A2 are query neurons
    of query head 0 in seed 0 and of query head 2 in seed 1 (no key neuron); its neighbour draws
    query neurons of head 1 and of head 3."""
    sess = clone(base_runs[arch], tmp_path)
    g = sess.adapter.geometry
    for seed, (dense_head, nb_head) in ((0, (0, 1)), (1, (2, 3))):
        arrays = block_file(sess, seed, "A2")
        for key, head in (("dense_mask", dense_head), ("nb_mask", nb_head)):
            q = np.zeros_like(arrays[f"{key}_q"])
            q[:, head, : g.d_head] = True
            arrays[f"{key}_q"], arrays[f"{key}_k"] = q, np.zeros_like(arrays[f"{key}_k"])
        save_block(sess, seed, "A2", arrays)
    sp.run_comparison(sess)
    rec, npz, _ = load_outputs(sess)
    n = 0
    for j, key in enumerate(f_rows(rec)):
        if key[0] in ("block", "neighbors"):
            xy, xx, yy = npz["f_sums"][j]  # [2, n_docs] each
            assert (xy == 0).all() and xx.sum(-1).min() > 0 and yy.sum(-1).min() > 0, key
            assert f_of(rec)[key] == (0.0, 0.0, 0.0)
            n += 1
    assert n == 5


@pytest.mark.parametrize("arch", ["neox", "qwen"])
def test_scores_where_the_native_pattern_is_zero_do_not_count(base_runs, tmp_path, monkeypatch, arch):
    """Known answer (e).  The native pattern gets exact zeros at causal keys (what a softmax gives
    for a score far below the others).  Parts changed only there and above the diagonal leave
    every sum of F unchanged, bit for bit; changed where the weight is not zero, they do not."""
    T = base_runs[arch].cfg.data.seq_len
    t, s = torch.arange(T)[:, None], torch.arange(T)[None, :]
    hole = (s < t) & ((t + 2 * s) % 3 == 0)
    native = sp.native_pattern

    def holed(adapter, x):
        p = native(adapter, x).masked_fill(hole, 0.0)
        return p / p.sum(-1, keepdim=True)

    monkeypatch.setattr(sp, "native_pattern", holed)
    clean = clone(base_runs[arch], tmp_path / "clean")
    sp.run_comparison(clean)
    with np.load(clean.paths.compare_npz) as f:
        want = f["f_sums"]
    part_scores = sp.part_scores
    gen = torch.Generator().manual_seed(0)

    def junk_at(where: torch.Tensor):
        def scores(adapter, folded, x, kind, *sets):
            c = part_scores(adapter, folded, x, kind, *sets)
            return torch.where(where, c + 1e3 * torch.randn(c.shape, generator=gen), c)
        return scores

    for name, where, same in (("weight 0", hole | (s > t), True), ("weight > 0", (s <= t) & ~hole, False)):
        monkeypatch.setattr(sp, "part_scores", junk_at(where))
        sess = clone(base_runs[arch], tmp_path / name.replace(" ", "_").replace(">", "gt"))
        sp.run_comparison(sess)
        with np.load(sess.paths.compare_npz) as f:
            assert np.array_equal(f["f_sums"], want) == same, name


def neighbour_sets(dense: np.ndarray, n_draws: int, gen: torch.Generator) -> np.ndarray:
    """``[n_draws, H, M]`` bool neighbour sets as the decomposition stage writes them for the
    dense masks ``dense`` ``[H, M]``: in every draw a non-empty random set of non-dense neurons
    for every head with a dense block, no set (all False) for a head without one."""
    H, M = dense.shape
    pick = torch.rand(n_draws, H, M, generator=gen) < 0.2
    pick[:, torch.arange(H), torch.from_numpy(np.argmin(dense, axis=1))] = True  # a non-dense neuron of every head
    return pick.numpy() & ~dense[None] & dense.any(1)[None, :, None]


def test_which_comparisons_f_makes(done_runs, tmp_path):
    base = done_runs["neox"].sess
    # more neighbour draws than the rule uses: the first 10, draw i of one seed against draw i of the other.
    # Seed 1 is seed 0, with the same neighbour sets except two planted gaps: in draw 2 of seed 0 no block has
    # a set; in draw 3 of seed 1 the blocks of head 1 have none.
    sess = clone(base, tmp_path / "draws")
    copy_seed(sess)
    dense = {name: block_file(sess, 0, "A2")[f"dense_mask_{name}"][0] for name in "qk"}  # the primary blocks
    assert all(dense[name].any(1).all() for name in "qk")  # every head has a block on both sides
    gen = torch.Generator().manual_seed(9)
    nb = {name: neighbour_sets(dense[name], 12, gen) for name in "qk"}
    assert all(nb[name].any(2).all() for name in "qk")  # before the gaps: a set for every block in every draw
    for seed, n in ((0, 12), (1, 11)):
        arrays = block_file(sess, seed, "A2")
        arrays.update({f"nb_mask_{name}": nb[name][:n].copy() for name in "qk"})
        draw, heads = (2, slice(None)) if seed == 0 else (3, 1)
        for name in "qk":
            arrays[f"nb_mask_{name}"][draw, heads] = False
        save_block(sess, seed, "A2", arrays)
    out = sp.run_comparison(sess, force=True)
    rec, npz, _ = load_outputs(sess)
    assert f_rows(rec) == expected_f(draws=10) and rec["f_skipped"] == [] and out["f_skipped"] == []
    complete, every = {"q": [], "k": []}, {name: list(range(len(dense[name]))) for name in "qk"}
    for j, r in enumerate(rec["f_comparisons"]):
        if r["kind"] != "neighbors":
            assert r["unmatched_a"] is None and r["unmatched_b"] is None and r["covered_heads"] is None
            continue
        f, (xy, xx, yy) = [as_float(r[k]) for k in ("f", "f_early", "f_late")], npz["f_sums"][j].sum((1, 2))
        if r["draw"] == 2:  # seed 0 holds no set at all: an empty part, F undefined, its sums stored
            assert (r["unmatched_a"], r["unmatched_b"]) == (every, complete) and r["covered_heads"] == []
            assert all(np.isnan(f)) and xy == 0.0 and xx == 0.0 and yy > 0, r
        elif r["draw"] == 3:  # seed 1 lacks head 1, the other heads meet their own copies: F = sqrt(yy / xx) < 1
            assert (r["unmatched_a"], r["unmatched_b"]) == (complete, {"q": [1], "k": [1]})
            assert xy == pytest.approx(yy, rel=1e-12) and 0 < yy < 0.99 * xx
            assert f[0] == pytest.approx(math.sqrt(yy / xx), rel=1e-12)
            # over the heads covered in both seeds the two parts are the same: F = 1 from the per-head sums
            assert r["covered_heads"] == [0, 2, 3]
            assert f_over_heads(npz["f_sums_head"][j], r["covered_heads"]) == pytest.approx(1.0, abs=1e-9)
            assert npz["f_sums_head"][j][2][:, 1].sum() == 0.0 < npz["f_sums_head"][j][1][:, 1].sum()
        else:  # draw i meets its own copy
            assert (r["unmatched_a"], r["unmatched_b"]) == (complete, complete) and r["covered_heads"] == [0, 1, 2, 3]
            assert all(abs(v - 1.0) <= 1e-9 for v in f), r

    # (seed, arm) pairs the config does not plan (ArmSpec.seeds) are left out without a word
    def planned_only(name: str, seeds: dict[str, list[int]]):
        cfg = dataclasses.replace(base.cfg, arms=[dataclasses.replace(a, seeds=seeds.get(a.name, a.seeds))
                                                  for a in base.cfg.arms])
        cfg.validate()
        sess = dataclasses.replace(clone(base, tmp_path / name), cfg=cfg)
        restamp(sess)  # the decompositions as the decomposition stage writes them under this config
        out = sp.run_comparison(sess, force=True)
        return out, read_json(sess.paths.compare_json)

    out, rec = planned_only("planned", {"A3": [0], "A2dense": [1]})
    assert out["missing"] == [] and out["rejected"] == [] and [r["kind"] for r in rec["f_skipped"]] == ["neighbors"]
    assert out["not_planned"] == []  # nothing asked for: nothing to name
    assert f_rows(rec) == [row for row in expected_f() if not (row[5] == "A3" and row[6] == 1)]
    read = {(item["seed"], item["arm"]) for item in rec["inputs"]}
    assert (1, "A3") not in read and (0, "A2dense") not in read and (0, "A3") in read and (1, "A2dense") in read
    assert {(e["kind"], e["arm"], e["seed"]) for e in rec["entities"]} == {
        ("block", "A2", 0), ("path", "A4r2", 0), ("bias", "A3", 0),
        ("block", "A2", 1), ("block", "A2dense", 1), ("path", "A4r2", 1)}
    # the budget arm not planned in seed 1: no comparison of its block or its full map
    out, rec = planned_only("budget", {"A2": [0]})
    assert out["missing"] == [] and rec["f_skipped"] == [] and out["not_planned"] == []
    assert f_rows(rec) == [row for row in expected_f() if row[0] in ("path", "path_full")
                           or (row[0] == "block_vs_path" and row[4] == 0)]


def test_pairs_the_config_does_not_plan_are_named_when_seeds_are_asked_for(done_runs, tmp_path):
    """``not_planned``: the pairs (seed, arm) of the seeds asked for and the arms the stage reads
    that the config does not plan, seeds in the order of the config; empty when the seeds take
    their default.  The same whether the stage computes or keeps the stored comparison."""
    base = done_runs["neox"].sess
    cfg = dataclasses.replace(base.cfg, arms=[dataclasses.replace(a, seeds={"A3": [0], "A2dense": [1]}.get(a.name,
                                                                                                         a.seeds))
                                              for a in base.cfg.arms])
    cfg.validate()
    sess = dataclasses.replace(clone(base, tmp_path), cfg=cfg)
    restamp(sess)
    out = sp.run_comparison(sess, seeds=[1, 0], force=True)
    assert out["skipped"] is False and out["seeds"] == [0, 1]
    assert out["not_planned"] == [[0, "A2dense"], [1, "A3"]]
    assert sp.run_comparison(sess) == {**out, "skipped": True, "not_planned": []}
    assert sp.run_comparison(sess, seeds=[1]) == {**out, "skipped": True, "not_planned": [[1, "A3"]]}
    assert sp.run_comparison(sess, seeds=[0])["not_planned"] == [[0, "A2dense"]]
    every = clone(base, tmp_path / "every")  # the base run plans every arm for every seed
    assert sp.run_comparison(every, seeds=[0, 1]) == {**done_runs["neox"].out, "skipped": True,
                                                      "compare_json": str(every.paths.compare_json),
                                                      "compare_npz": str(every.paths.compare_npz)}


@pytest.mark.parametrize("arch", ["neox", "qwen"])
def test_covered_heads_and_the_f_of_their_heads_on_planted_gaps(done_runs, tmp_path, arch):
    """Planted known answer for the neighbour comparison over the covered heads (preregistration,
    section 6).  Seed 1 is seed 0 with the same neighbour sets except planted gaps, and query
    head ``h0`` reads no dense block (no query block, and its key head 0 has no key block).
    Draw 1: the key block of key head 1 lacks its set in seed 1, which uncovers every query head
    that reads key head 1 (Qwen3: two).  Draw 2: the query block of head 2 lacks its set in seed
    0.  Draw 3: seed 0 holds no set at all; only ``h0`` stays covered.  Over the covered heads the
    two neighbour parts are the same, so F from the per-head sums is 1 there."""
    sess = clone(done_runs[arch].sess, tmp_path)
    g = sess.adapter.geometry
    copy_seed(sess)
    readers = {k: [h for h in range(g.n_q_heads) if g.q_to_k[h] == k] for k in range(g.n_k_heads)}
    h0 = readers[0][-1]
    arrays = block_file(sess, 0, "A2")
    dense = {s: arrays[f"dense_mask_{s}"][0].copy() for s in "qk"}  # the primary definition comes first
    for s in "qk":
        dense[s][~dense[s].any(1), 0] = True  # every block non-empty ...
    dense["q"][h0], dense["k"][0] = False, False  # ... except the two that head h0 would read
    nb = {s: neighbour_sets(dense[s], 4, torch.Generator().manual_seed(6)) for s in "qk"}
    assert all((nb[s].any(2) == dense[s].any(1)[None]).all() for s in "qk")  # a set for every block, every draw
    for seed in (0, 1):
        masks = {s: nb[s].copy() for s in "qk"}
        if seed == 0:
            masks["q"][2, 2] = False  # draw 2: the query block of head 2 lacks its set
            masks["q"][3], masks["k"][3] = False, False  # draw 3: no set at all
        else:
            masks["k"][1, 1] = False  # draw 1: the key block of key head 1 lacks its set
        for s in "qk":
            arrays[f"dense_mask_{s}"][0], arrays[f"nb_mask_{s}"] = dense[s], masks[s]
        save_block(sess, seed, "A2", arrays)
    sp.run_comparison(sess, force=True)
    rec, npz, _ = load_outputs(sess)
    every = set(range(g.n_q_heads))
    want = {0: every, 1: every - set(readers[1]), 2: every - {2}, 3: {h0}}
    assert h0 not in readers[1] + [2] and len(readers[1]) == (2 if arch == "qwen" else 1)
    rows = {r["draw"]: j for j, r in enumerate(rec["f_comparisons"]) if r["kind"] == "neighbors"}
    assert sorted(rows) == [0, 1, 2, 3]
    for draw, j in rows.items():
        r, sums = rec["f_comparisons"][j], npz["f_sums_head"][j]
        assert r["covered_heads"] == sorted(want[draw]), (draw, r["covered_heads"])
        assert (sums[:, :, h0] == 0.0).all()  # a head that reads no dense block has no neighbour part
        assert np.allclose(sums.sum(-1), npz["f_sums"][j].sum(1), rtol=1e-12, atol=0)
        if draw < 3:  # the same parts in the covered heads: F = 1 there
            assert f_over_heads(sums, r["covered_heads"]) == pytest.approx(1.0, abs=1e-9), draw
        if draw in (1, 2):  # ... but not over every head
            assert as_float(r["f"]) < 1.0 - 1e-6 and as_float(r["f"]) == pytest.approx(
                f_over_heads(sums, every), rel=1e-12)
    assert math.isnan(as_float(rec["f_comparisons"][rows[3]]["f"]))  # seed 0 holds no set: an empty part


@pytest.mark.parametrize("arch", ["neox", "qwen"])
def test_the_split_of_f_does_not_follow_link_min_query_pos(done_runs, tmp_path, arch):
    """The preregistration (section 5) splits F at query position 32; ``eval.link_min_query_pos``
    (from where links and the extras count) does not move it.  Known answer with 16: the sums of
    the dense parts (kind block) and of the full maps (kind block_full) of A2 in seeds 0 and 1,
    the covariance formula as written on the pattern of the Hugging Face layer with the parts
    from the explicit bilinear split in float64, split at 32 -- and not at 16.  Against the run
    with 8: every sum of F -- both sides of the split and the per-head sums -- and every value of
    F comes out bit for bit as before, while the extras, which centre from
    ``link_min_query_pos`` on, change."""
    done = done_runs[arch].sess
    cfg = dataclasses.replace(done.cfg, eval=dataclasses.replace(done.cfg.eval, link_min_query_pos=16))
    cfg.validate()
    sess = dataclasses.replace(clone(done, tmp_path), cfg=cfg)
    restamp(sess)
    sp.run_comparison(sess, force=True)
    (rec8, npz8, _), (rec16, npz16, _) = load_outputs(done), load_outputs(sess)
    assert rec16["function_pass"]["min_query_pos"] == 16 and rec8["function_pass"]["min_query_pos"] == 8
    assert rec16["f_split_pos"] == rec8["f_split_pos"] == F_SPLIT

    g = sess.adapter.geometry
    ids = sess.pool.eval_windows(0, n_docs=cfg.eval.block_docs)
    x = sess.adapter.capture_x(sess.model, ids)
    lib = LibraryPost(sess.model, g.layer)
    p = eager_pattern(arch, ids, g.layer)
    p = p / p.sum(-1, keepdim=True)
    primary = [d[0] for d in definitions(cfg)].index("primary")
    nothing = [torch.zeros(H, 2 * g.d_head, dtype=torch.bool) for H in (g.n_q_heads, g.n_k_heads)]
    rows = f_rows(rec16)
    for kind in ("block", "block_full"):
        maps = []
        for seed in (0, 1):
            folded = load_folded(str(sess.paths.weights(seed, "A2")))[0]
            masks = [torch.from_numpy(block_file(sess, seed, "A2")[f"dense_mask_{s}"][primary]) for s in "qk"]
            full, part = reference_parts(lib, folded, x, *(masks if kind == "block" else nothing))
            maps.append(part if kind == "block" else full)
        got = npz16["f_sums"][rows.index((kind, None, None, "A2", 0, "A2", 1))].transpose(2, 0, 1)  # [N, 3, 2]
        want = literal_f_sums(p, maps[0], maps[1], F_SPLIT)
        scale = np.abs(want).max()
        assert scale > 1e-2 and np.allclose(got, want, rtol=1e-4, atol=1e-6 * scale), kind
        at_16 = literal_f_sums(p, maps[0], maps[1], 16)  # where the old code put the split
        assert np.abs(at_16 - want).max() > 1e-2 * scale and not np.allclose(got, at_16, rtol=1e-4, atol=1e-6 * scale)
    for key in ("f_sums", "f_sums_head"):
        assert np.array_equal(npz16[key], npz8[key]), key
    assert rec16["f_comparisons"] == rec8["f_comparisons"]
    assert (npz8["f_sums"][:, 1:, :, :].min(axis=(0, 1, 3)) > 0).all()  # sums of squares on both sides of 32
    assert rec16["records"] != rec8["records"]


def test_f_does_not_depend_on_the_order_of_the_seeds(base_runs, done_runs, tmp_path):
    """Pairs are formed by seed value (``seed_a < seed_b``), whatever the order of the config."""
    base = base_runs["neox"]
    forward = done_runs["neox"].sess  # seeds [0, 1]
    backward = dataclasses.replace(clone(base, tmp_path / "backward"),
                                   cfg=dataclasses.replace(base.cfg, seeds=[1, 0]))
    restamp(backward)  # the decompositions as the decomposition stage writes them under this config
    out = sp.run_comparison(backward)
    assert out["seeds"] == [1, 0] and out["rejected"] == []
    (rec_f, npz_f, _), (rec_b, npz_b, _) = load_outputs(forward), load_outputs(backward)
    assert rec_b["f_comparisons"] == rec_f["f_comparisons"] and np.array_equal(npz_b["f_sums"], npz_f["f_sums"])
    assert all(r["seed_a"] < r["seed_b"] for r in rec_b["f_comparisons"] if r["kind"] != "block_vs_path")


def test_unusable_decompositions_are_skipped_with_the_reason(done_runs, tmp_path):
    """Known answer (g).  The masks of a decomposition index the neurons of the weights it was
    computed from: one computed from other weights, without its record, not the file its
    record names, of another config, or not in the layout the stage reads is not used.  What
    needs it is skipped with the reason; everything else is computed as in a complete run."""
    sess = clone(done_runs["neox"].sess, tmp_path)
    paths = sess.paths
    complete, complete_npz, _ = load_outputs(sess)
    rows = {key: j for j, key in enumerate(f_rows(complete))}
    record = read_json(paths.decompose_json(0, "A2"))
    arrays = block_file(sess, 0, "A2")

    def skipped_with(out: dict, reason: str) -> None:
        """The decomposition of A2 in seed 0 is rejected for ``reason``; nothing else is lost."""
        rec, npz, index = load_outputs(sess)
        assert out["missing"] == [] and [(r["seed"], r["arm"], r["file"]) for r in out["rejected"]] == [
            (0, "A2", "decompose_npz")]
        assert out["rejected"] == rec["rejected"] and out["rejected"][0]["reason"] == reason
        assert out["rejected"][0]["npz_sha256"] == sha256_file(paths.decompose_npz(0, "A2"))
        assert out["rejected"][0]["json_sha256"] == sha256_file(paths.decompose_json(0, "A2"))
        assert Counter(r["kind"] for r in rec["f_comparisons"]) == {"block_full": 1, "path": 2, "path_full": 2,
                                                                    "block_vs_path": 2}
        assert {(r["kind"], r["rank"], r["seed_a"], r["seed_b"]) for r in rec["f_skipped"]} == {
            ("block", None, 0, 1), ("neighbors", None, 0, 1), ("block_vs_path", 0, 0, 0), ("block_vs_path", 2, 0, 0)}
        for r in rec["f_skipped"]:
            assert f"decomposition of seed 0, arm A2 unusable: {reason}" in r["reason"], r
        # what is computed is what the complete run computed, bit for bit: nothing guessed, nothing shifted
        for j, key in enumerate(f_rows(rec)):
            assert rec["f_comparisons"][j] == complete["f_comparisons"][rows[key]]
            assert np.array_equal(npz["f_sums"][j], complete_npz["f_sums"][rows[key]])
        # the extras leave that block out as well
        assert ("block", "A2", 0) not in {(e["kind"], e["arm"], e["seed"]) for e in rec["entities"]}
        assert not any(key[3:5] == ("A2", 0) for key in index if key[0] != "neuron_match")
        assert rec["records"][index["neuron_match", "q", None, "A2", 0, "A2", 1]]["dense"] == {
            "skipped": "no usable decomposition (see missing, rejected)"}
        inputs = {(item["seed"], item["arm"], item["file"]) for item in rec["inputs"]}
        assert (0, "A2", "decompose_npz") not in inputs and (1, "A2", "decompose_npz") in inputs

    # computed from other weights
    write_json(paths.decompose_json(0, "A2"), {**record, "weights_sha256": sha256_file(paths.weights(0, "A2dense"))})
    skipped_with(sp.run_comparison(sess, force=True),
                 "computed from other weights than are there now (weights_sha256 differs)")
    # nothing changed: kept; the decomposition rewritten: recomputed without force
    assert sp.run_comparison(sess)["skipped"] is True
    write_json(paths.decompose_json(0, "A2"), record)
    out = sp.run_comparison(sess)
    assert out["skipped"] is False and out["rejected"] == [] and out["n_f_comparisons"] == len(expected_f())
    assert read_json(paths.compare_json)["f_comparisons"] == complete["f_comparisons"]
    # a complete record of these weights and this config, but a file in another layout (here: the threshold
    # layout of an earlier version, without def_names) does not stop the stage
    save_block(sess, 0, "A2", {k: v for k, v in arrays.items() if k != "def_names"})
    skipped_with(sp.run_comparison(sess, force=True),
                 "not in the layout this stage reads: A2.npz lacks the array 'def_names'")
    # the other reasons (the stage handles every reason alike, as above)
    weights_sha = sha256_file(paths.weights(0, "A2"))
    json_path = paths.decompose_json(0, "A2")
    for spoil, reason in (
            (lambda now: json_path.unlink(), "A2.json is missing next to A2.npz (an unfinished decomposition)"),
            (lambda now: atomic_save_npz(paths.decompose_npz(0, "A2"), **{**arrays, "mu_q": arrays["mu_q"] + 1}),
             "A2.npz is not the file A2.json records (an interrupted rerun)"),
            (lambda now: write_json(json_path, {**now, "config_sha256": "0" * 64}),
             "computed under another config or token pool (config_sha256 differ)"),
            (lambda now: write_json(json_path, {k: v for k, v in now.items() if k != "npz_sha256"}),
             "A2.json records no npz_sha256"),
            (lambda now: write_json(json_path, {k: v for k, v in now.items() if k != "weights_sha256"}),
             "A2.json records no weights_sha256")):
        save_block(sess, 0, "A2", arrays)
        assert sp._decomposition_problem(sess, 0, "A2", weights_sha) is None
        spoil(read_json(json_path))
        assert sp._decomposition_problem(sess, 0, "A2", weights_sha) == reason
    # the weights hash is checked against the weights that are there; without weights file it is not checked
    save_block(sess, 0, "A2", arrays)
    write_json(json_path, {**read_json(json_path), "weights_sha256": "0" * 64})
    assert sp._decomposition_problem(sess, 0, "A2", weights_sha).startswith("computed from other weights")
    assert sp._decomposition_problem(sess, 0, "A2", None) is None


@pytest.mark.parametrize("arch", ["neox", "qwen"])
def test_measurement_does_not_depend_on_the_float32_matmul_precision(base_runs, done_runs, tmp_path, arch,
                                                                     matmul_precision):
    """The stage measures in IEEE float32 whatever the process has set: under the precision
    "medium" (oneDNN may multiply float32 matrices in bfloat16 on CPU) it writes the same numbers
    as under the default "highest" (the completed base run), and leaves the setting as it found it."""
    assert torch.get_float32_matmul_precision() == "highest"
    highest = done_runs[arch].sess
    medium = clone(base_runs[arch], tmp_path / "medium")
    matmul_precision("medium")
    gen = torch.Generator().manual_seed(0)
    a, b = (torch.randn(256, 256, generator=gen) for _ in range(2))
    reduced = float(((a @ b).double() - a.double() @ b.double()).abs().max()) > 1e-2  # bfloat16 products here
    sp.run_comparison(medium)
    assert torch.get_float32_matmul_precision() == "medium"
    (rec_h, npz_h, _), (rec_m, npz_m, _) = load_outputs(highest), load_outputs(medium)
    for key in ("f_sums", "sim", "entity_r2_dist", "entity_cov_share"):
        assert np.array_equal(npz_m[key], npz_h[key], equal_nan=True), key
    for key in ("f_comparisons", "records", "entities", "summary"):
        assert rec_m[key] == rec_h[key], key
    if reduced:  # the setting has teeth here: unguarded, the same score map comes out differently
        sess = base_runs[arch]
        folded = load_folded(str(sess.paths.weights(0, "A4r2")))[0]
        with measurement_mode():
            x = sess.adapter.capture_x(sess.model, sess.pool.eval_windows(0, n_docs=1))
            guarded = sp.part_scores(sess.adapter, folded, x, "full")
        with torch.no_grad():
            unguarded = sp.part_scores(sess.adapter, folded, x, "full")
        assert float((unguarded - guarded).abs().max()) > 1e-3


def test_missing_inputs_are_listed_and_picked_up_later(base_runs, done_runs, tmp_path):
    sess = clone(base_runs["neox"], tmp_path)
    paths = sess.paths
    hidden = tmp_path / "hidden"
    hidden.mkdir()
    shutil.move(paths.weights(1, "A3"), hidden / "weights.safetensors")
    shutil.move(paths.decompose_npz(0, "A2dense"), hidden / "A2dense.npz")
    out = sp.run_comparison(sess)
    missing = [{"seed": 0, "arm": "A2dense", "file": "decompose_npz"}, {"seed": 1, "arm": "A3", "file": "weights"}]
    assert out["missing"] == missing and read_json(paths.compare_json)["missing"] == missing
    assert out["n_records"] == {
        "read_block_path": 6, "read_block_path_euclid": 6, "read_block_block": 8, "read_block_block_euclid": 8,
        "read_path_path": 2, "read_path_path_euclid": 2, "write_block_path": 6, "func_block_path": 3,
        "func_block_bias": 1, "func_block_block": 1, "func_path_path": 1, "neuron_match": 4}
    rec, _, index = load_outputs(sess)
    assert [(e["kind"], e["arm"], e["seed"]) for e in rec["entities"]] == [
        ("block", "A2", 0), ("path", "A4r2", 0), ("bias", "A3", 0),
        ("block", "A2", 1), ("block", "A2dense", 1), ("path", "A4r2", 1)]
    assert not any("A2dense" in (key[3], key[5]) and 0 in (key[4], key[6]) for key in index)
    # F: the comparisons that need the weights of A3 in seed 1 are skipped with the reason
    without_a3 = [row for row in expected_f() if not (row[5] == "A3" and row[6] == 1)]
    assert f_rows(rec) == without_a3 and out["n_f_comparisons"] == len(expected_f()) - 3
    assert [(r["kind"], r["rank"], r["reason"]) for r in rec["f_skipped"] if r["kind"] != "neighbors"] == [
        ("path", 0, "weights of seed 1, arm A3 missing"), ("path_full", 0, "weights of seed 1, arm A3 missing"),
        ("block_vs_path", 0, "weights of seed 1, arm A3 missing")]
    assert sp.run_comparison(sess)["skipped"] is True  # nothing new: kept
    # one input appears: the stored comparison is out of date and is recomputed without force
    shutil.move(hidden / "weights.safetensors", paths.weights(1, "A3"))
    out = sp.run_comparison(sess)
    assert out["skipped"] is False and out["missing"] == missing[:1]
    assert out["n_records"]["func_bias_bias"] == 1 and out["n_records"]["func_block_bias"] == 3
    assert out["n_f_comparisons"] == len(expected_f())
    shutil.move(hidden / "A2dense.npz", paths.decompose_npz(0, "A2dense"))
    out = sp.run_comparison(sess)
    assert out["skipped"] is False and out["missing"] == [] and out["n_records"] == FULL_COUNTS
    full, full_f = (read_json(paths.compare_json)[key] for key in ("records", "f_comparisons"))
    # the result does not depend on the history of the file: same records as a fresh run
    fresh = done_runs["neox"].sess
    assert read_json(fresh.paths.compare_json)["records"] == full
    assert read_json(fresh.paths.compare_json)["f_comparisons"] == full_f

    # seeds: a subset is answered by the stored comparison, a forced subset is computed as asked
    assert sp.run_comparison(sess, seeds=[1]) == {**out, "skipped": True}
    one = sp.run_comparison(sess, seeds=[1], force=True)
    assert one["seeds"] == [1] and one["skipped"] is False
    assert one["n_records"] == {"read_block_path": 4, "read_block_path_euclid": 4, "write_block_path": 4,
                                "func_block_path": 2, "func_block_bias": 2}
    assert f_rows(read_json(paths.compare_json)) == [row for row in expected_f() if row[0] == "block_vs_path"
                                                     and row[4] == 1]
    before = read_json(paths.compare_json)
    assert before["seeds"] == [1]
    # asking for more seeds recomputes, but never silently at the price of comparisons that are stored:
    # while a file they were computed from is gone, the recomputation would drop them
    shutil.move(paths.weights(1, "A4r2"), hidden / "A4r2.safetensors")
    with pytest.raises(RuntimeError, match="are gone .*weights of seed 1, arm A4r2.*force=True"):
        sp.run_comparison(sess)
    assert read_json(paths.compare_json) == before
    assert sp.run_comparison(sess, seeds=[1])["skipped"] is True  # what is stored still stands
    shutil.move(hidden / "A4r2.safetensors", paths.weights(1, "A4r2"))
    both = sp.run_comparison(sess, seeds=[0])  # keeps the stored seed; seeds in the order of the config
    assert both["skipped"] is False and both["seeds"] == [0, 1] and both["missing"] == []
    assert both["n_records"] == FULL_COUNTS
    rec = read_json(paths.compare_json)
    assert rec["seeds"] == [0, 1] and rec["records"] == full and rec["f_comparisons"] == full_f
    for bad in ([0, 0], []):
        with pytest.raises(ValueError, match="non-empty list of distinct seeds"):
            sp.run_comparison(sess, seeds=bad, force=True)
    assert read_json(paths.compare_json)["records"] == full
    # the order in which the seeds are asked for does not change the result
    swapped = sp.run_comparison(sess, seeds=[1, 0], force=True)
    assert swapped["seeds"] == [0, 1] and read_json(paths.compare_json)["records"] == full


@pytest.mark.parametrize("arch", ["neox", "qwen"])
def test_reading_a_decomposition_file(base_runs, tmp_path, arch):
    """What :func:`sp._load_block` takes from a decomposition file, and that every break of the
    documented layout is named (the array and the file) by the error type the stage catches."""
    base = base_runs[arch]
    cfg, g = base.cfg, base.adapter.geometry
    n_def, M = len(definitions(cfg)), 2 * g.d_head
    n_heads, ranks = {"q": g.n_q_heads, "k": g.n_k_heads}, cfg.eval.rrr_ranks
    arrays = block_file(base, 1, "A2")
    path = tmp_path / "A2.npz"

    def load(arrays: dict, neighbors: bool = True) -> dict:
        atomic_save_npz(path, **arrays)
        return sp._load_block(path, n_heads, M, g.d_model, g.d_head, ranks, neighbors)

    # the primary definition is found by its name, wherever it stands; directions as float64
    order = np.roll(np.arange(n_def), 2)
    assert [d[0] for d in definitions(cfg)][order[2]] == "primary"
    moved = {**arrays, "def_names": arrays["def_names"][order]}
    moved.update({f"dense_mask_{s}": arrays[f"dense_mask_{s}"][order] for s in "qk"})
    # neighbour sets with planted gaps: draw 1 has no set in query head 0 and key head 1, draw 3 none at all
    nb = {s: arrays[f"nb_mask_{s}"].copy() for s in "qk"}
    nb["q"][1, 0], nb["k"][1, 1], nb["q"][3], nb["k"][3] = False, False, False, False
    moved.update({f"nb_mask_{s}": nb[s] for s in "qk"})
    got = load(moved)
    for s, H in n_heads.items():
        dense = arrays[f"dense_mask_{s}"][0]  # "primary" is the first definition of block_arrays
        assert np.array_equal(got["dense"][s].numpy(), dense) and not np.array_equal(dense, moved[f"dense_mask_{s}"][0])
        assert np.array_equal(got["nb"][s].numpy(), nb[s])
        for r in ranks:
            assert got["A"][s, r].dtype == torch.float64 and got["V"][s, r].dtype == torch.float64
            assert np.array_equal(got["A"][s, r].numpy(), arrays[f"rrr_A_{s}_r{r}"].astype(np.float64))
            assert np.array_equal(got["V"][s, r].numpy(), arrays[f"rrr_V_{s}_r{r}"].astype(np.float64))
        assert got["nb_unmatched"][s].shape == (cfg.eval.neighbor_sets, H)
        # a block without a set: the head has dense neurons on that side and an empty set
        want = np.array([[dense[h].any() and not nb[s][i, h].any() for h in range(H)]
                         for i in range(cfg.eval.neighbor_sets)])
        assert np.array_equal(got["nb_unmatched"][s].numpy(), want)
    # the planted gaps (seed 1 of A2 has no dense neuron in query head 0 and key head 0: build_run)
    assert got["nb_unmatched"]["q"][3].tolist() == [h > 0 for h in range(g.n_q_heads)]
    assert got["nb_unmatched"]["k"][3].tolist() == [h > 0 for h in range(g.n_k_heads)]
    assert got["nb_unmatched"]["k"][1, 1] and not got["nb_unmatched"]["q"][1, 0]
    assert set(load(arrays, neighbors=False)) == {"A", "V", "dense"}  # an arm without neighbour draws

    # every break of the layout
    names = [d[0] for d in definitions(cfg)]
    for key, value, error in (
            ("rrr_A_q_r4", None, KeyError),
            ("rrr_A_k_r2", np.zeros((g.n_k_heads, 3, g.d_model), dtype=np.float32), ValueError),
            ("rrr_A_k_r2", np.zeros((g.n_q_heads + 1, 2, g.d_model), dtype=np.float32), ValueError),
            ("rrr_V_q_r1", np.zeros((g.n_q_heads, 1, g.d_head), dtype=np.float32), ValueError),
            ("dense_mask_q", np.zeros((2, g.n_q_heads, M), dtype=bool), ValueError),
            ("dense_mask_k", np.zeros((n_def, g.n_k_heads, M + 1), dtype=bool), ValueError),
            ("dense_mask_k", np.zeros((n_def, g.n_q_heads + 1, M), dtype=bool), ValueError),
            ("dense_mask_q", np.zeros((n_def, g.n_q_heads, M), dtype=np.float32), ValueError),
            ("def_names", None, KeyError),
            ("def_names", np.array(names[1:] + ["stream"]), ValueError),
            ("def_names", np.array(names[:1] + names[:1] + names[2:]), ValueError),
            ("nb_mask_q", None, KeyError),
            ("nb_mask_k", np.zeros((3, g.n_k_heads, M), dtype=bool), ValueError),
            ("nb_mask_k", np.zeros((cfg.eval.neighbor_sets, g.n_k_heads + 1, M), dtype=bool), ValueError),
            ("nb_mask_q", np.zeros((4, g.n_q_heads, M), dtype=np.float32), ValueError)):
        broken = {k: v for k, v in arrays.items() if k != key} | ({} if value is None else {key: value})
        with pytest.raises(error, match=key) as caught:
            load(broken)
        assert "A2.npz" in caught.value.args[0] and str(tmp_path) not in caught.value.args[0]


def test_inconsistent_inputs_are_refused(base_runs, done_runs, tmp_path):
    base = base_runs["neox"]
    g = base.adapter.geometry
    n_def, M = len(definitions(base.cfg)), 2 * g.d_head
    # weights that are not what the config says the arm is
    sess = clone(base, tmp_path / "a")
    shutil.copy(sess.paths.weights(0, "A4r2"), sess.paths.weights(0, "A3"))
    with pytest.raises(ValueError, match="low-rank path of rank 2"):
        sp.run_comparison(sess)
    sess = clone(base, tmp_path / "b")
    shutil.copy(sess.paths.weights(0, "A1"), sess.paths.weights(0, "A3"))
    with pytest.raises(ValueError, match="static bias"):
        sp.run_comparison(sess)
    # decomposition files (complete, of these weights) that break the documented layout
    # (test_reading_a_decomposition_file) are rejected with the error as reason; the stage goes on
    sess = clone(done_runs["neox"].sess, tmp_path / "c")
    complete = read_json(sess.paths.compare_json)
    arrays = block_file(sess, 1, "A2")
    del arrays["nb_mask_q"]
    save_block(sess, 1, "A2", arrays)
    arrays = block_file(sess, 1, "A2dense")
    arrays["dense_mask_k"] = np.zeros((n_def, g.n_k_heads, M + 1), dtype=bool)
    save_block(sess, 1, "A2dense", arrays)
    out = sp.run_comparison(sess, force=True)
    rec = read_json(sess.paths.compare_json)
    assert out["missing"] == [] and out["rejected"] == rec["rejected"]
    assert [(r["seed"], r["arm"], r["file"], r["reason"]) for r in rec["rejected"]] == [
        (1, "A2", "decompose_npz", "not in the layout this stage reads: A2.npz lacks the array 'nb_mask_q'"),
        (1, "A2dense", "decompose_npz", (f"not in the layout this stage reads: A2dense.npz: dense_mask_k has shape "
                                         f"({n_def}, {g.n_k_heads}, {M + 1}), expected ({n_def}, {g.n_k_heads}, "
                                         f"{M}) (None = any)"))]
    assert {(r["kind"], r["rank"], r["seed_a"], r["seed_b"]) for r in rec["f_skipped"]} == {
        ("block", None, 0, 1), ("neighbors", None, 0, 1), ("block_vs_path", 0, 1, 1), ("block_vs_path", 2, 1, 1)}
    assert [r for r in complete["f_comparisons"] if r["kind"] in ("block_full", "path", "path_full")
            or (r["kind"] == "block_vs_path" and r["seed_a"] == 0)] == rec["f_comparisons"]
    assert {(e["kind"], e["arm"], e["seed"]) for e in rec["entities"]} == {
        ("block", "A2", 0), ("block", "A2dense", 0), ("path", "A4r2", 0), ("bias", "A3", 0),
        ("path", "A4r2", 1), ("bias", "A3", 1)}
    # layer-input statistics of another token stream
    sess = clone(base, tmp_path / "e")
    xs = measure.load_or_compute_xstats(sess.paths.xstats_npz, sess.model, sess.adapter, sess.pool.stream_val_ids())
    atomic_save_npz(sess.paths.xstats_npz, **{**xs, "n": xs["n"] + 1})
    with pytest.raises(RuntimeError, match="do not describe the held-out stream"):
        sp.run_comparison(sess)
    # no model: nothing can be computed
    sess = clone(base, tmp_path / "f")
    with pytest.raises(ValueError, match="model"):
        sp.run_comparison(dataclasses.replace(sess, model=None))


def test_stored_comparison_stands_only_for_the_inputs_that_are_there(done_runs, tmp_path):
    sess = clone(done_runs["neox"].sess, tmp_path)
    paths = sess.paths
    out = {**done_runs["neox"].out, "compare_json": str(paths.compare_json), "compare_npz": str(paths.compare_npz)}
    stored = read_json(paths.compare_json)
    mtime = paths.compare_json.stat().st_mtime_ns

    def refused(match: str) -> None:
        with pytest.raises(RuntimeError, match=match):
            sp.run_comparison(sess)
        with pytest.raises(RuntimeError, match=match):
            sp.run_comparison(sess, seeds=[0])  # also when only untouched seeds are asked for
        assert paths.compare_json.stat().st_mtime_ns == mtime

    # another config, another token pool; a result of a version of this stage without F
    for key, value in (("config_sha256", "0" * 64), ("pool_sha256", {"eval_docs": "0" * 64}), ("experiment", "x")):
        write_json(paths.compare_json, {**stored, key: value})
        mtime = paths.compare_json.stat().st_mtime_ns
        refused(f"{key} differ.*force=True")
    write_json(paths.compare_json, {k: v for k, v in stored.items() if k not in ("f_comparisons", "rejected")})
    mtime = paths.compare_json.stat().st_mtime_ns
    refused("without the function comparison F.*force=True")
    # a result of a version without the per-head sums and the split at query position 32
    write_json(paths.compare_json, {k: v for k, v in stored.items() if k != "f_split_pos"})
    mtime = paths.compare_json.stat().st_mtime_ns
    refused("without the per-head sums of F.*split at query position 32.*force=True")
    write_json(paths.compare_json, stored)
    mtime = paths.compare_json.stat().st_mtime_ns
    assert sp.run_comparison(sess) == {**out, "skipped": True}

    # weights retrained after the comparison: the stored numbers are no longer those of the files
    folded = load_folded(str(paths.weights(1, "A3")))[0]
    folded.q.dp_bias.add_(0.25)
    save_folded(str(paths.weights(1, "A3")), folded, {"arm": "A3", "seed": "1"})
    refused("weights of seed 1, arm A3 differ.*force=True")
    forced = sp.run_comparison(sess, force=True)
    assert forced["skipped"] is False and forced["n_records"] == FULL_COUNTS
    new = read_json(paths.compare_json)
    changed = [r["kind"] for r, r0 in zip(new["records"], stored["records"], strict=True) if r != r0]
    assert sorted(set(changed)) == ["func_bias_bias", "func_block_bias"] and len(changed) == 3
    changed = [tuple(r[k] for k in F_KEY) for r, r0 in zip(new["f_comparisons"], stored["f_comparisons"], strict=True)
               if r != r0]
    assert changed == [("path", 0, None, "A3", 0, "A3", 1), ("path_full", 0, None, "A3", 0, "A3", 1),
                       ("block_vs_path", 0, None, "A2", 1, "A3", 1)]
    assert sp.run_comparison(sess)["skipped"] is True
    mtime = paths.compare_json.stat().st_mtime_ns

    # a decomposition that was redone, layer-input statistics that were recomputed; with the old
    # file back in place the stored comparison stands again
    original = tmp_path / "original.npz"
    arrays = block_file(sess, 0, "A2dense")
    arrays["rrr_A_q_r2"] = arrays["rrr_A_q_r2"] * 1.5
    with np.load(paths.xstats_npz) as f:
        xstats = {"mean": f["mean"], "cov": f["cov"] * 1.01, "n": f["n"]}
    for path, content, match in ((paths.decompose_npz(0, "A2dense"), arrays, "decompose_npz of seed 0, arm A2dense"),
                                 (paths.xstats_npz, xstats, "layer-input statistics")):
        shutil.copy(path, original)
        atomic_save_npz(path, **content)
        refused(f"{match} differ.*force=True")
        shutil.copy(original, path)
        assert sp.run_comparison(sess)["skipped"] is True

    # inputs that were removed afterwards (weights cleared to save space) leave the stored comparison valid
    done = read_json(paths.compare_json)
    mtime = paths.compare_json.stat().st_mtime_ns
    paths.weights(0, "A4r2").unlink()
    paths.decompose_npz(1, "A2").unlink()
    paths.xstats_npz.unlink()
    again = sp.run_comparison(sess)
    assert again["skipped"] is True and again["n_records"] == FULL_COUNTS and again["missing"] == []
    assert paths.compare_json.stat().st_mtime_ns == mtime and read_json(paths.compare_json) == done


def test_a_seed_without_dense_neurons_counts_as_dissimilar(tmp_path, monkeypatch):
    """Three seeds; the block of A2 has no dense neuron at all in seed 2 and none in head 0 in
    seed 1.  Every pair of seeds is compared; a head with a dense block in one seed and none in
    the other scores 0 (it is the clearest sign of instability and must not drop out of the
    summary), two empty heads read 0 (the specification) or, for the function, are undefined
    and counted; the summaries never pool two arms.  F of an empty part is undefined (NaN),
    its sums are stored.  The model pass holds at most two parts of F per seed at a time, with
    paths of two ranks (the bias A3: 0, A4r2: 2)."""
    cfg = tiny_cfg(seeds=(0, 1, 2),
                   arms=[a for a in tiny_arms() if a.name in ("A1", "A3", "A4r2", "A2", "A2dense")])
    sess = build_run(tmp_path, "neox", cfg=cfg, empty={("A2", 1): 1, ("A2", 2): 4})
    g = sess.adapter.geometry
    H = g.n_q_heads
    alive: list[weakref.ref] = []
    peak = [0]
    centred = sp.PatternWeights.centred

    def counted(self, c):
        peak[0] = max(peak[0], sum(ref() is not None for ref in alive) + 1)
        u = centred(self, c)
        alive.append(weakref.ref(u))
        return u

    monkeypatch.setattr(sp.PatternWeights, "centred", counted)
    out = sp.run_comparison(sess)
    monkeypatch.undo()
    # parts per document: block, full map, 4 neighbour draws of A2; path and full map of A3 and of A4r2; 3 seeds
    assert len(alive) == cfg.eval.block_docs * 3 * (1 + 1 + 4 + 2 + 2) and peak[0] == 2 * 3
    rec, npz, index = load_outputs(sess)
    pairs = [(0, 1), (0, 2), (1, 2)]
    assert out["seeds"] == [0, 1, 2] and out["n_records"] == {
        "read_block_path": 12, "read_block_path_euclid": 12, "read_block_block": 48, "read_block_block_euclid": 48,
        "read_path_path": 6, "read_path_path_euclid": 6, "write_block_path": 12, "func_block_path": 6,
        "func_block_bias": 6, "func_bias_bias": 3, "func_block_block": 6, "func_path_path": 3, "neuron_match": 12}
    for kind, arm, rank in (("read_block_block", "A2", 4), ("func_block_block", "A2", None),
                            ("read_path_path", "A4r2", 2), ("neuron_match", "A1", None)):
        side = "both" if kind.startswith("func") else "q"
        assert [key[4::2] for key in index if key[:4] == (kind, side, rank, arm)] == pairs, kind

    def record(*key) -> dict:
        return rec["records"][index[key]]

    for kind, side, rank in (("read_block_block", "q", 4), ("read_block_block_euclid", "k", 2),
                             ("func_block_block", "both", None)):
        r01, r02, r12 = (record(kind, side, rank, "A2", s1, "A2", s2) for s1, s2 in pairs)
        assert floats(r02["matched"]).tolist() == [0.0] * H  # a block against none
        assert (r02["n_empty_a"], r02["n_empty_b"], r02["n_one_empty"], r02["n_both_empty"]) == (0, H, H, 0)
        assert (r12["n_empty_a"], r12["n_empty_b"], r12["n_one_empty"], r12["n_both_empty"]) == (1, H, H - 1, 1)
        assert floats(r12["matched"])[1:].tolist() == [0.0] * (H - 1) and r02["n_matched"] == H
        both_empty = floats(r12["matched"])[0]
        assert (np.isnan(both_empty) and r12["n_matched"] == H - 1) if kind.startswith("func") else (
            both_empty == 0.0 and r12["n_matched"] == H)
        assert floats(r01["matched"])[0] == 0.0 and (floats(r01["matched"])[1:] != 0).all()
        # the summary of A2 contains the zeros of every pair; A2dense has its own row
        row = next(row for row in rec["summary"] if (row["kind"], row["side"], row["rank"], row["arm_a"],
                                                     row["arm_b"]) == (kind, side, rank, "A2", "A2"))
        matched = np.concatenate([floats(r["matched"]) for r in (r01, r02, r12)])
        matched = matched[np.isfinite(matched)]
        assert row["n_records"] == 3 and row["n_matched"] == matched.size
        assert as_float(row["matched_median"]) == pytest.approx(np.median(matched), abs=1e-6)
        assert row["n_one_empty"] == 1 + H + (H - 1) and row["n_both_empty"] == 1
        other = next(row for row in rec["summary"] if (row["kind"], row["side"], row["rank"], row["arm_a"],
                                                       row["arm_b"]) == (kind, side, rank, "A2dense", "A2dense"))
        assert other["n_records"] == 3 and other["n_one_empty"] == other["n_both_empty"] == 0
    # within a seed: the empty block against the path reads 0, its function is 0 against the path's
    assert floats(record("read_block_path", "q", 2, "A2", 2, "A4r2", 2)["matched"]).tolist() == [0.0] * H
    assert floats(record("func_block_path", "both", 2, "A2", 2, "A4r2", 2)["matched"]).tolist() == [0.0] * H
    # every summary row belongs to one pair of arms
    for row in rec["summary"]:
        arms = {(r["arm_a"], r["arm_b"]) for r in rec["records"]
                if (r["kind"], r["side"], r["rank"], r["arm_a"], r["arm_b"]) == (
                    row["kind"], row["side"], row["rank"], row["arm_a"], row["arm_b"])}
        assert arms == {(row["arm_a"], row["arm_b"])}
    # the entity without dense part records that fact (n_dense 0, NaN share), not a share of 0
    ent = next(e for e in rec["entities"] if (e["kind"], e["arm"], e["seed"]) == ("block", "A2", 2))
    assert ent["n_dense_q"] == [0] * H and np.isnan(floats(ent["cov_share"])).all()
    # F: every pair; the empty block (and the empty neighbour sets) of seed 2 has F NaN, its sums are stored
    assert f_rows(rec) == expected_f(seeds=(0, 1, 2))
    for j, key in enumerate(f_rows(rec)):
        fs, (xy, xx, yy) = f_of(rec)[key], npz["f_sums"][j].sum((1, 2))
        if key[0] in ("block", "neighbors") and key[6] == 2 or key[0] == "block_vs_path" and key[4] == 2:
            assert all(np.isnan(fs)) and (yy == 0.0 if key[0] != "block_vs_path" else xx == 0.0) and xy == 0.0, key
        else:
            assert all(np.isfinite(fs)) and xx > 0 and yy > 0, key


def test_planted_opposite_function_has_cosine_minus_one(base_runs, tmp_path):
    """Known answer (GPT-NeoX, no query/key norm): the scores are bilinear, so an arm whose
    dense part is a static key bias only has the dense part ``S(q, b_k)``; negating ``b_k`` in
    the other seed negates the map exactly, and the cosine is -1 in every head (F: -1)."""
    sess = clone(base_runs["neox"], tmp_path)
    folded = load_folded(str(sess.paths.weights(0, "A3")))[0]
    folded.q.dp_bias.zero_()
    save_folded(str(sess.paths.weights(0, "A3")), folded, {"arm": "A3", "seed": "0"})
    folded.k.dp_bias.neg_()
    save_folded(str(sess.paths.weights(1, "A3")), folded, {"arm": "A3", "seed": "1"})
    sp.run_comparison(sess)
    rec, _, index = load_outputs(sess)
    matched = floats(rec["records"][index["func_bias_bias", "both", 0, "A3", 0, "A3", 1]]["matched"])
    assert np.allclose(matched, -1.0, atol=1e-5)
    within = [floats(rec["records"][index["func_block_bias", "both", 0, "A2dense", s, "A3", s]]["matched"])
              for s in (0, 1)]
    assert np.abs(within[0]).max() > 0.05 and not np.allclose(within[0], -within[1], atol=1e-3)
    assert np.allclose(f_of(rec)["path", 0, None, "A3", 0, "A3", 1], -1.0, atol=1e-9, rtol=0)


def test_interrupted_rerun_and_foreign_npz_are_not_taken_for_a_result(done_runs, tmp_path, monkeypatch):
    sess = clone(done_runs["neox"].sess, tmp_path)
    paths = sess.paths
    stored = read_json(paths.compare_json)

    def interrupted(*_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(sp, "write_json", interrupted)
    with pytest.raises(KeyboardInterrupt):
        sp.run_comparison(sess, force=True)
    monkeypatch.undo()
    assert not paths.compare_json.exists() and paths.compare_npz.exists()
    again = sp.run_comparison(sess)
    assert again["skipped"] is False and read_json(paths.compare_json)["records"] == stored["records"]
    assert read_json(paths.compare_json)["f_comparisons"] == stored["f_comparisons"]
    # an NPZ that is not the one the JSON was written with
    with np.load(paths.compare_npz) as f:
        arrays = {key: f[key] for key in f.files}
    atomic_save_npz(paths.compare_npz, **{**arrays, "f_sums": arrays["f_sums"] * 0.5})
    with pytest.raises(RuntimeError, match="subspace.npz is not the file subspace.json was written with.*force=True"):
        sp.run_comparison(sess)
    assert sp.run_comparison(sess, force=True)["skipped"] is False


def test_the_number_of_function_documents_is_enforced(base_runs, done_runs, tmp_path):
    base = base_runs["neox"]
    cfg = dataclasses.replace(base.cfg, eval=dataclasses.replace(base.cfg.eval,
                                                                  block_docs=base.cfg.data.eval_docs + 1))
    sess = dataclasses.replace(clone(base, tmp_path), cfg=cfg)
    with pytest.raises(ValueError, match=f"{base.cfg.data.eval_docs} evaluation windows.*block_docs"):
        sp.run_comparison(sess)
    assert not sess.paths.compare_json.exists()
    # a stored comparison on another number of documents does not stand either
    sess = clone(done_runs["neox"].sess, tmp_path / "stored")
    stored = read_json(sess.paths.compare_json)
    write_json(sess.paths.compare_json, {**stored, "function_pass": {**stored["function_pass"], "n_docs": 3}})
    with pytest.raises(RuntimeError, match="function pass on 3 documents instead of block_docs 4.*force=True"):
        sp.run_comparison(sess)
