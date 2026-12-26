"""Subspace comparison across arms and seeds: canonical correlations, dense-part score maps,
neuron matching and the stage."""

from __future__ import annotations

import dataclasses
import itertools
import math
import shutil
from collections import Counter

import numpy as np
import pytest
import torch

from conftest import make_arm_weights, make_session, tiny_arms, tiny_cfg
from dauerfeuer import measure
from dauerfeuer import subspace as sp
from dauerfeuer.neurons import FoldedQK, load_folded, save_folded
from dauerfeuer.paths import RunPaths
from dauerfeuer.utils import as_float, atomic_save_npz, read_json, sha256_file, write_json

ARMS = ("A1", "A2", "A2dense", "A3", "A4r2")  # the arms of tiny_arms() that the comparison reads
FULL_COUNTS = {"read_block_path": 8, "read_block_path_euclid": 8, "read_block_block": 16,
               "read_block_block_euclid": 16, "read_path_path": 2, "read_path_path_euclid": 2,
               "write_block_path": 8, "func_block_path": 4, "func_block_bias": 4, "func_block_block": 2,
               "func_path_path": 1, "func_bias_bias": 1, "neuron_match": 4}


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


# --------------------------------------------------------------------------- tiny runs
def block_arrays(cfg, g, gen: torch.Generator, empty_heads: int = 0) -> dict:
    """A synthetic decomposition file with the documented keys (random content).  The masks
    differ between the thresholds, so reading the wrong threshold is detected.  The first
    ``empty_heads`` query and key heads have no dense neuron (and zero directions)."""
    arrays = {}
    for side, H in (("q", g.n_q_heads), ("k", g.n_k_heads)):
        mask = torch.rand(len(cfg.eval.dense_thresholds), H, 2 * g.d_head, generator=gen) < 0.2
        mask[:, :empty_heads] = False
        arrays[f"dense_mask_{side}"] = mask.numpy()
        arrays[f"mu_{side}"] = torch.randn(H, g.d_head, generator=gen).numpy()
        for r in cfg.eval.rrr_ranks:
            A = torch.randn(H, r, g.d_model, generator=gen)
            V = torch.randn(H, g.d_head, r, generator=gen)
            A[:empty_heads], V[:empty_heads] = 0.0, 0.0
            arrays[f"rrr_A_{side}_r{r}"], arrays[f"rrr_V_{side}_r{r}"] = A.numpy(), V.numpy()
    return arrays


def build_run(root, arch: str, cfg=None, empty: dict | None = None):
    """A tiny session with the weights the comparison reads (dense paths made non-zero) and
    decomposition files for every seed.  ``empty`` = ``{(arm, seed): number of leading heads
    without a dense neuron}``; by default the block of A2 in seed 1 has no dense neuron in
    query head 0 and key head 0."""
    sess = make_session(root, arch=arch, cfg=cfg)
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
                atomic_save_npz(sess.paths.decompose_npz(seed, spec.name),
                                **block_arrays(cfg, g, gen, empty_heads=empty.get((spec.name, seed), 0)))
    return sess


@pytest.fixture(scope="module")
def base_runs(tmp_path_factory):
    return {arch: build_run(tmp_path_factory.mktemp(f"run_{arch}"), arch) for arch in ("neox", "qwen")}


def clone(base, tmp_path):
    """The base run copied into a fresh output root (same model, adapter and pool)."""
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
    for arm in ("A4r2", "A3"):  # dense path: low-rank map + static bias, static bias only
        folded = load_folded(str(sess.paths.weights(0, arm)))[0]
        full, without = sp.dense_part_scores(ad, folded, x)
        assert torch.equal(full, folded.attend(ad, x)["scores"])  # the arm's own forward pass
        ref_full, ref_part = reference_parts(lib, folded, x)
        assert ref_part.abs().max() > 0.05
        assert torch.allclose(full.double(), ref_full, atol=1e-4)
        assert torch.allclose((full - without).double(), ref_part, atol=1e-4)
    folded = load_folded(str(sess.paths.weights(0, "A2")))[0]
    dense_q = torch.rand(g.n_q_heads, 2 * g.d_head, generator=gen) < 0.3
    dense_k = torch.rand(g.n_k_heads, 2 * g.d_head, generator=gen) < 0.3
    full, without = sp.dense_part_scores(ad, folded, x, (~dense_q).float(), (~dense_k).float())
    ref_full, ref_part = reference_parts(lib, folded, x, dense_q, dense_k)
    assert ref_part.abs().max() > 0.05
    assert torch.allclose(full.double(), ref_full, atol=1e-4)
    assert torch.allclose((full - without).double(), ref_part, atol=1e-4)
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
    assert torch.allclose((full - without).double(), ref_part, atol=1e-4)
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


# --------------------------------------------------------------------------- the stage
@pytest.mark.parametrize("arch", ["neox", "qwen"])
def test_run_comparison_equals_independent_recomputation(base_runs, tmp_path, arch):
    sess = clone(base_runs[arch], tmp_path)
    cfg, ad, g = sess.cfg, sess.adapter, sess.adapter.geometry
    out = sp.run_comparison(sess)
    assert out["skipped"] is False and out["seeds"] == [0, 1] and out["missing"] == []
    assert out["n_records"] == FULL_COUNTS
    rec, npz, index = load_outputs(sess)

    # ---- documented structure
    for key in ("experiment", "config_sha256", "provenance", "seeds", "primary_tau", "ridge_rel", "match_corr",
                "arms", "function_pass", "inputs", "xstats_sha256", "missing", "no_common_rank", "entities",
                "records", "summary", "n_records", "caveats", "compare_npz_sha256", "timing_s"):
        assert key in rec, key
    assert rec["config_sha256"] == sess.sha and rec["n_records"] == FULL_COUNTS and rec["no_common_rank"] == []
    assert rec["compare_npz_sha256"] == sha256_file(sess.paths.compare_npz)
    # every file that was read is recorded with its content hash
    files = {(seed, arm, "weights"): sess.paths.weights(seed, arm) for seed in (0, 1) for arm in ARMS}
    files.update({(seed, arm, "decompose_npz"): sess.paths.decompose_npz(seed, arm)
                  for seed in (0, 1) for arm in ("A2", "A2dense")})
    assert {(item["seed"], item["arm"], item["file"]): item["sha256"] for item in rec["inputs"]} == {
        key: sha256_file(path) for key, path in files.items()}
    assert len(rec["inputs"]) == len(files) and rec["xstats_sha256"] == sha256_file(sess.paths.xstats_npz)
    assert rec["arms"] == {"budget": ["A2", "A2dense"], "path": ["A4r2"], "bias_only": ["A3"],
                           "neuron_stability": ["A1", "A2"]}
    assert rec["function_pass"] == {"n_docs": 4, "seq_len": 32, "window_offset": 0, "min_query_pos": 8,
                                    "fold_rule": rec["function_pass"]["fold_rule"], "n_entities": 8}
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
    tau = cfg.eval.dense_thresholds.index(cfg.eval.dense_primary)
    ids = sess.pool.eval_windows(0, n_docs=cfg.eval.block_docs)
    x = ad.capture_x(sess.model, ids)
    mq = cfg.eval.link_min_query_pos
    lib = LibraryPost(sess.model, g.layer)
    centred = {}
    for seed in (0, 1):
        for arm in ("A2", "A2dense"):
            masks = [torch.from_numpy(blocks[arm, seed][f"dense_mask_{s}"][tau]) for s in "qk"]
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
            assert ent["n_dense_q"] == file["dense_mask_q"][tau].sum(1).tolist()
            assert ent["n_dense_k"] == file["dense_mask_k"][tau].sum(1).tolist()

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
            dense = [blocks[arm, seed][f"dense_mask_{side}"][tau] for seed in (0, 1)] if arm == "A2" else [None, None]
            want = neuron_match_reference(z[0], z[1], *dense)
            assert r["n_tokens"] == 4 * 32 and r["threshold"] == 0.7 and r["n_null"] == 0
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

    # ---- idempotent
    stamp = (sess.paths.compare_json.stat().st_mtime_ns, sess.paths.compare_npz.stat().st_mtime_ns)
    again = sp.run_comparison(sess)
    assert again == {**out, "skipped": True}
    assert (sess.paths.compare_json.stat().st_mtime_ns, sess.paths.compare_npz.stat().st_mtime_ns) == stamp
    forced = sp.run_comparison(sess, force=True)
    assert forced == out and sess.paths.compare_json.stat().st_mtime_ns != stamp[0]
    assert read_json(sess.paths.compare_json)["records"] == rec["records"]


@pytest.mark.parametrize("arch", ["neox", "qwen"])
def test_same_function_in_another_basis_is_recognised(base_runs, tmp_path, arch):
    """Planted known answer.  Seed 1 is seed 0 written differently: neurons permuted within
    every head, the low-rank path re-mixed (``B R^-1 R A``), the block's reading directions
    re-mixed.  Function and subspaces are identical, coordinates are not."""
    sess = clone(base_runs[arch], tmp_path)
    cfg, g = sess.cfg, sess.adapter.geometry
    gen = torch.Generator().manual_seed(5)
    tau = cfg.eval.dense_thresholds.index(cfg.eval.dense_primary)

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
            mask0 = torch.from_numpy(files[0][f"dense_mask_{name}"])
            files[1][f"dense_mask_{name}"] = torch.stack(
                [mask0[t][torch.arange(H)[:, None], perms[arm, name]] for t in range(mask0.shape[0])]).numpy()
            for r in cfg.eval.rrr_ranks:
                files[1][f"rrr_A_{name}_r{r}"] = (mixing(H, r, r) @ torch.from_numpy(files[0][f"rrr_A_{name}_r{r}"])
                                                  ).numpy()
        for seed in (0, 1):
            atomic_save_npz(sess.paths.decompose_npz(seed, arm), **files[seed])

    out = sp.run_comparison(sess)
    assert out["n_records"] == FULL_COUNTS and out["missing"] == []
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
                dense = torch.from_numpy(block_file(sess, 0, arm)[f"dense_mask_{side}"][tau])
                assert r["dense"]["n_dense"] == 2 * int(dense.sum()) > 0
                assert r["dense"]["matched_frac"] == pytest.approx(float((fires & dense).sum() / dense.sum()))
                assert r["dense"]["best_is_dense_frac"] == 1.0 and r["dense"]["matched_best_is_dense_frac"] == 1.0
    # control: with the masks of seed 1 left in the old neuron order the partners are no longer dense
    stale = block_file(sess, 1, "A2")
    for name in "qk":
        stale[f"dense_mask_{name}"] = block_file(sess, 0, "A2")[f"dense_mask_{name}"]
    atomic_save_npz(sess.paths.decompose_npz(1, "A2"), **stale)
    sp.run_comparison(sess, force=True)
    rec, npz, index = load_outputs(sess)
    for side in "qk":
        r = record("neuron_match", side, None, "A2", 0, "A2", 1)
        assert r["matched_frac"] == 1.0 and as_float(r["dense"]["best_is_dense_frac"]) < 0.6
        assert floats(record("func_block_block", "both", None, "A2", 0, "A2", 1)["matched"]).max() < 0.9


def test_missing_inputs_are_listed_and_picked_up_later(base_runs, tmp_path):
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
    assert sp.run_comparison(sess)["skipped"] is True  # nothing new: kept
    # one input appears: the stored comparison is out of date and is recomputed without force
    shutil.move(hidden / "weights.safetensors", paths.weights(1, "A3"))
    out = sp.run_comparison(sess)
    assert out["skipped"] is False and out["missing"] == missing[:1]
    assert out["n_records"]["func_bias_bias"] == 1 and out["n_records"]["func_block_bias"] == 3
    shutil.move(hidden / "A2dense.npz", paths.decompose_npz(0, "A2dense"))
    out = sp.run_comparison(sess)
    assert out["skipped"] is False and out["missing"] == [] and out["n_records"] == FULL_COUNTS
    full = read_json(paths.compare_json)["records"]
    # the result does not depend on the history of the file: same records as a fresh run
    fresh = clone(base_runs["neox"], tmp_path / "fresh")
    sp.run_comparison(fresh)
    assert read_json(fresh.paths.compare_json)["records"] == full

    # seeds: a subset is answered by the stored comparison, a forced subset is computed as asked
    assert sp.run_comparison(sess, seeds=[1]) == {**out, "skipped": True}
    one = sp.run_comparison(sess, seeds=[1], force=True)
    assert one["seeds"] == [1] and one["skipped"] is False
    assert one["n_records"] == {"read_block_path": 4, "read_block_path_euclid": 4, "write_block_path": 4,
                                "func_block_path": 2, "func_block_bias": 2}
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
    assert rec["seeds"] == [0, 1] and rec["records"] == full
    for bad in ([0, 0], []):
        with pytest.raises(ValueError, match="non-empty list of distinct seeds"):
            sp.run_comparison(sess, seeds=bad, force=True)
    assert read_json(paths.compare_json)["records"] == full
    # the order in which the seeds are asked for does not change the result
    swapped = sp.run_comparison(sess, seeds=[1, 0], force=True)
    assert swapped["seeds"] == [0, 1] and read_json(paths.compare_json)["records"] == full


def test_inconsistent_inputs_are_refused(base_runs, tmp_path):
    base = base_runs["neox"]
    g = base.adapter.geometry
    # weights that are not what the config says the arm is
    sess = clone(base, tmp_path / "a")
    shutil.copy(sess.paths.weights(0, "A4r2"), sess.paths.weights(0, "A3"))
    with pytest.raises(ValueError, match="low-rank path of rank 2"):
        sp.run_comparison(sess)
    sess = clone(base, tmp_path / "b")
    shutil.copy(sess.paths.weights(0, "A1"), sess.paths.weights(0, "A3"))
    with pytest.raises(ValueError, match="static bias"):
        sp.run_comparison(sess)
    # decomposition files that break the documented layout
    for i, (key, value, error) in enumerate((
            ("rrr_A_q_r4", None, KeyError),
            ("rrr_A_k_r2", np.zeros((g.n_k_heads, 3, g.d_model), dtype=np.float32), ValueError),
            ("rrr_V_q_r1", np.zeros((g.n_q_heads, 1, g.d_head), dtype=np.float32), ValueError),
            ("dense_mask_q", np.zeros((2, g.n_q_heads, 2 * g.d_head), dtype=bool), ValueError),
            ("dense_mask_k", np.zeros((3, g.n_k_heads, 2 * g.d_head + 1), dtype=bool), ValueError),
            ("dense_mask_q", np.zeros((3, g.n_q_heads, 2 * g.d_head), dtype=np.float32), ValueError))):
        sess = clone(base, tmp_path / f"c{i}")
        arrays = block_file(sess, 1, "A2dense")
        if value is None:
            del arrays[key]
        else:
            arrays[key] = value
        atomic_save_npz(sess.paths.decompose_npz(1, "A2dense"), **arrays)
        with pytest.raises(error, match=key):
            sp.run_comparison(sess)
        assert not sess.paths.compare_json.exists()
    # a decomposition that was computed from other weights than the ones compared (its masks index neurons)
    sess = clone(base, tmp_path / "d")
    record = sess.paths.decompose_json(0, "A2")
    write_json(record, {"weights_sha256": sha256_file(sess.paths.weights(0, "A2dense"))})
    with pytest.raises(RuntimeError, match="rerun the decomposition"):
        sp.run_comparison(sess)
    write_json(record, {"weights_sha256": sha256_file(sess.paths.weights(0, "A2"))})
    assert sp.run_comparison(sess)["n_records"] == FULL_COUNTS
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


def test_stored_comparison_stands_only_for_the_inputs_that_are_there(base_runs, tmp_path):
    sess = clone(base_runs["neox"], tmp_path)
    paths = sess.paths
    out = sp.run_comparison(sess)
    stored = read_json(paths.compare_json)
    mtime = paths.compare_json.stat().st_mtime_ns

    def refused(match: str) -> None:
        with pytest.raises(RuntimeError, match=match):
            sp.run_comparison(sess)
        with pytest.raises(RuntimeError, match=match):
            sp.run_comparison(sess, seeds=[0])  # also when only untouched seeds are asked for
        assert paths.compare_json.stat().st_mtime_ns == mtime

    # another config, another token pool
    for key, value in (("config_sha256", "0" * 64), ("pool_sha256", {"eval_docs": "0" * 64}), ("experiment", "x")):
        write_json(paths.compare_json, {**stored, key: value})
        mtime = paths.compare_json.stat().st_mtime_ns
        refused(f"{key} differ.*force=True")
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


def test_a_seed_without_dense_neurons_counts_as_dissimilar(tmp_path):
    """Three seeds; the block of A2 has no dense neuron at all in seed 2 and none in head 0 in
    seed 1.  Every pair of seeds is compared; a head with a dense block in one seed and none in
    the other scores 0 (it is the clearest sign of instability and must not drop out of the
    summary), two empty heads read 0 (the specification) or, for the function, are undefined
    and counted; the summaries never pool two arms."""
    cfg = tiny_cfg(seeds=(0, 1, 2), arms=[a for a in tiny_arms() if a.name in ("A1", "A4r2", "A2", "A2dense")])
    sess = build_run(tmp_path, "neox", cfg=cfg, empty={("A2", 1): 1, ("A2", 2): 4})
    g = sess.adapter.geometry
    H = g.n_q_heads
    out = sp.run_comparison(sess)
    rec, npz, index = load_outputs(sess)
    pairs = [(0, 1), (0, 2), (1, 2)]
    assert out["seeds"] == [0, 1, 2] and out["n_records"] == {
        "read_block_path": 12, "read_block_path_euclid": 12, "read_block_block": 48, "read_block_block_euclid": 48,
        "read_path_path": 6, "read_path_path_euclid": 6, "write_block_path": 12, "func_block_path": 6,
        "func_block_block": 6, "func_path_path": 3, "neuron_match": 12}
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


def test_planted_opposite_function_has_cosine_minus_one(base_runs, tmp_path):
    """Known answer (GPT-NeoX, no query/key norm): the scores are bilinear, so an arm whose
    dense part is a static key bias only has the dense part ``S(q, b_k)``; negating ``b_k`` in
    the other seed negates the map exactly, and the cosine is -1 in every head."""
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


def test_interrupted_rerun_and_foreign_npz_are_not_taken_for_a_result(base_runs, tmp_path, monkeypatch):
    sess = clone(base_runs["neox"], tmp_path)
    paths = sess.paths
    sp.run_comparison(sess)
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
    # an NPZ that is not the one the JSON was written with
    with np.load(paths.compare_npz) as f:
        arrays = {key: f[key] for key in f.files}
    atomic_save_npz(paths.compare_npz, **{**arrays, "sim": arrays["sim"] * 0.5})
    with pytest.raises(RuntimeError, match="subspace.npz is not the file subspace.json was written with.*force=True"):
        sp.run_comparison(sess)
    assert sp.run_comparison(sess, force=True)["skipped"] is False


def test_the_number_of_function_documents_is_enforced(base_runs, tmp_path):
    base = base_runs["neox"]
    cfg = dataclasses.replace(base.cfg, eval=dataclasses.replace(base.cfg.eval,
                                                                  block_docs=base.cfg.data.eval_docs + 1))
    sess = dataclasses.replace(clone(base, tmp_path), cfg=cfg)
    with pytest.raises(ValueError, match=f"{base.cfg.data.eval_docs} evaluation windows.*block_docs"):
        sp.run_comparison(sess)
    assert not sess.paths.compare_json.exists()
    # a stored comparison on another number of documents does not stand either
    sess = clone(base, tmp_path / "stored")
    sp.run_comparison(sess)
    stored = read_json(sess.paths.compare_json)
    write_json(sess.paths.compare_json, {**stored, "function_pass": {**stored["function_pass"], "n_docs": 3}})
    with pytest.raises(RuntimeError, match="function pass on 3 documents instead of block_docs 4.*force=True"):
        sp.run_comparison(sess)
