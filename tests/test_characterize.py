"""Native head characterisation: distance model, static decomposition, layer rule, stages."""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from conftest import make_pool, make_session, make_tiny_gptneox, make_tiny_qwen3, tiny_cfg
from dauerfeuer import characterize as ch
from dauerfeuer import measure
from dauerfeuer.adapters import make_adapter
from dauerfeuer.paths import RunPaths
from dauerfeuer.data import pool_fingerprint
from dauerfeuer.session import data_tag
from dauerfeuer.utils import as_float, atomic_save_npz, read_json, sha256_file, write_json


# --------------------------------------------------------------------------- brute-force references
def centre_by_hand(scores: torch.Tensor, key_min: int, query_min: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Centred maps and admissible mask by explicit loops (independent of measure.centered)."""
    T = scores.shape[-1]
    c = torch.zeros_like(scores)
    mask = torch.zeros(T, T, dtype=torch.bool)
    for t in range(max(query_min, key_min), T):
        keys = slice(key_min, t + 1)
        c[..., t, keys] = scores[..., t, keys] - scores[..., t, keys].mean(-1, keepdim=True)
        mask[t, keys] = True
    return c, mask


def brute_r2(scores: torch.Tensor, key_min: int, query_min: int, folds, model: str = "dist") -> torch.Tensor:
    """Cross-validated R2 ``[H]`` of a cell model plus one constant per document and query, by
    explicit least squares on the uncentred scores ``[N, H, T, T]`` of every head (float64).

    Cells of an admissible entry ``(t, s)``: ``dist`` the distance ``t - s``; ``sink`` the
    distance for the keys ``s >= 1`` and one cell per query for the sink key ``s = 0``; ``key``
    the key position ``s``; ``pos`` the distance and the key position (two factors).  The cell
    values are fitted on one fold of documents together with free constants per document and
    query and predict the other fold, where every document keeps its own best constants.  SST:
    the squared scores centred per query over the admissible keys (by hand)."""
    N, H, T, _ = scores.shape
    scores = scores.double()
    entries = [(t, s) for t in range(max(query_min, key_min), T) for s in range(key_min, t + 1)]
    cells = {"dist": lambda t, s: (t - s,), "sink": lambda t, s: (T + t,) if s == 0 else (t - s,),
             "key": lambda t, s: (s,), "pos": lambda t, s: (t - s, T + s)}[model]
    D = np.zeros((len(entries), 2 * T))
    for r, (t, s) in enumerate(entries):
        for cell in cells(t, s):
            D[r, cell] = 1.0
    queries = sorted({t for t, _ in entries})
    Q = np.zeros((len(entries), len(queries)))
    for r, (t, _) in enumerate(entries):
        Q[r, queries.index(t)] = 1.0
    ti, si = (np.array(v) for v in zip(*entries, strict=True))
    y = scores.numpy()[:, :, ti, si]  # [N, H, entries]
    folds = np.asarray(folds)
    c, _ = centre_by_hand(scores, key_min, query_min)
    sst = (c ** 2).sum((0, 2, 3)).numpy()
    sse = np.zeros(H)
    for f in (0, 1):
        train, test = np.nonzero(folds != f)[0], np.nonzero(folds == f)[0]
        X = np.hstack([np.tile(D, (len(train), 1)), np.kron(np.eye(len(train)), Q)])
        for h in range(H):
            beta = np.linalg.lstsq(X, y[train, h].reshape(-1), rcond=None)[0]
            pred = D @ beta[: D.shape[1]]
            for i in test:
                resid = y[i, h] - pred
                resid = resid - Q @ np.linalg.lstsq(Q, resid, rcond=None)[0]  # this document's best constants
                sse[h] += float((resid ** 2).sum())
    return torch.from_numpy(1.0 - sse / sst)


def brute_profile(scores: torch.Tensor, key_min: int, query_min: int) -> torch.Tensor:
    c, mask = centre_by_hand(scores, key_min, query_min)
    T = scores.shape[-1]
    out = torch.full((scores.shape[1], T), float("nan"), dtype=torch.float64)
    for d in range(T):
        pairs = [(t, t - d) for t in range(d, T) if mask[t, t - d]]
        if pairs:
            ts, ss = zip(*pairs, strict=True)
            out[:, d] = c[:, :, list(ts), list(ss)].mean((0, 2))
    return out


class LibraryLayer:
    """One attention layer of a float64 copy of a model, read from the Hugging Face modules.

    Nothing comes from ``dauerfeuer.adapters``: the layer input is the block's input norm of
    the library's hidden state, raw queries / keys come from the projection modules, and the
    per-head RMSNorm (Qwen3), rotary embedding (rotate-half on the first ``rot`` dimensions)
    and key-head mapping are written out here.  ``library_p`` holds the library's own attention
    probabilities (eager attention), the anchor of the reference; the library computes the
    rotary angles and the softmax in float32, so the two agree to about 1e-6."""

    def __init__(self, model, layer: int, ids: torch.Tensor) -> None:
        m = copy.deepcopy(model).double()
        m.set_attn_implementation("eager")
        with torch.no_grad():
            out = m(input_ids=ids, output_hidden_states=True, output_attentions=True, use_cache=False)
            N, T = ids.shape
            cfg = m.config
            self.base = float(cfg.rope_parameters["rope_theta"])
            if cfg.model_type == "gpt_neox":
                blk = m.gpt_neox.layers[layer]
                H = Hk = cfg.num_attention_heads
                d = cfg.hidden_size // H
                x = blk.input_layernorm(out.hidden_states[layer])
                qkv = blk.attention.query_key_value(x).view(N, T, H, 3 * d)
                self.q, self.k = qkv[..., :d].clone(), qkv[..., d:2 * d].clone()
                self.rot = int(d * cfg.rope_parameters.get("partial_rotary_factor", 1.0))
                self.norm = None
            else:
                blk = m.model.layers[layer]
                att = blk.self_attn
                H, Hk, d = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
                x = blk.input_layernorm(out.hidden_states[layer])
                self.q, self.k = att.q_proj(x).view(N, T, H, d), att.k_proj(x).view(N, T, Hk, d)
                self.rot = d
                self.norm = {"q": (att.q_norm.weight.detach().clone(), att.q_norm.variance_epsilon),
                             "k": (att.k_norm.weight.detach().clone(), att.k_norm.variance_epsilon)}
        self.d, self.key_head = d, torch.arange(H) // (H // Hk)
        self.library_p = out.attentions[layer].double()

    def denom(self, side: str, raw: torch.Tensor) -> torch.Tensor | None:
        return None if self.norm is None else (raw.square().mean(-1, keepdim=True) + self.norm[side][1]).sqrt()

    def post(self, side: str, raw: torch.Tensor, den: torch.Tensor | None = None) -> torch.Tensor:
        """Normalised (at ``den``, default: the vector's own) and rotated ``[N, T, H, d]``."""
        if self.norm is not None:
            raw = raw / (self.denom(side, raw) if den is None else den) * self.norm[side][0]
        T, rot = raw.shape[1], self.rot
        inv = 1.0 / self.base ** (torch.arange(0, rot, 2, dtype=torch.float64) / rot)
        angle = torch.arange(T, dtype=torch.float64)[:, None] * inv[None, :]
        cos, sin = torch.cat([angle, angle], -1).cos()[:, None, :], torch.cat([angle, angle], -1).sin()[:, None, :]
        head, tail = raw[..., :rot], raw[..., rot:]
        turned = torch.cat([-head[..., rot // 2:], head[..., :rot // 2]], -1)
        return torch.cat([head * cos + turned * sin, tail], -1)

    def scores(self, q_t: torch.Tensor, k_t: torch.Tensor) -> torch.Tensor:
        """Pre-softmax scores ``[N, H, T, T]`` (no mask); query head h reads key head ``key_head[h]``."""
        return torch.einsum("nthd,nshd->nhts", q_t, k_t[:, :, self.key_head]) / math.sqrt(self.d)


def causal_logsoftmax(scores: torch.Tensor) -> torch.Tensor:
    T = scores.shape[-1]
    causal = torch.ones(T, T, dtype=torch.bool).tril()
    return torch.log_softmax(scores.masked_fill(~causal, float("-inf")), -1)


def tiny_model(arch: str, seed: int = 0):
    return make_tiny_gptneox(seed) if arch == "neox" else make_tiny_qwen3(seed)


def doc_ids(n_docs: int = 5, T: int = 32, seed: int = 7) -> torch.Tensor:
    return torch.randint(0, 257, (n_docs, T), generator=torch.Generator().manual_seed(seed))


def distance_map(profile: torch.Tensor, T: int) -> torch.Tensor:
    """Score map ``[T, T]`` with ``l(t, s) = profile[t - s]`` on and below the diagonal."""
    idx = torch.arange(T)
    return profile[(idx[:, None] - idx[None, :]).clamp_min(0)].tril()


# --------------------------------------------------------------------------- the accumulator, no model
def _sdp_switches():
    names = ["flash_sdp_enabled", "mem_efficient_sdp_enabled", "math_sdp_enabled", "cudnn_sdp_enabled"]
    return {n: getattr(torch.backends.cuda, n)() for n in names if hasattr(torch.backends.cuda, n)}


def test_exact_matmul_runs_the_library_attention_on_the_math_backend():
    """Inside ``exact_matmul`` the library's ``scaled_dot_product_attention`` may use only its
    MATH backend (docs/nachtrag.md, 27.12.2026: the adapter check of layer 13 failed on the GPU;
    a fused float32 kernel as the cause is an assumption); afterwards the backends are as before."""
    before = _sdp_switches()
    with ch.exact_matmul():
        inside = _sdp_switches()
    assert inside.pop("math_sdp_enabled") is True
    assert not any(inside.values()), inside  # flash, memory-efficient and (where torch has it) cuDNN are off
    assert _sdp_switches() == before


def test_math_attention_falls_back_to_the_backend_switches_of_torch_before_2_3(monkeypatch):
    """``pyproject.toml`` admits torch 2.2, which has no ``torch.nn.attention.sdpa_kernel``: there
    the switch is ``torch.backends.cuda.sdp_kernel`` with flash and memory-efficient attention off."""
    if not hasattr(torch.backends.cuda, "sdp_kernel"):
        pytest.skip("this torch no longer has torch.backends.cuda.sdp_kernel")
    import warnings

    monkeypatch.setattr(ch, "_sdpa_kernel", lambda: None)  # as on torch 2.2: no torch.nn.attention.sdpa_kernel
    before = _sdp_switches()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # newer torch warns that sdp_kernel is deprecated
        with ch._math_attention():
            inside = _sdp_switches()
    assert inside["math_sdp_enabled"] and not inside["flash_sdp_enabled"] and not inside["mem_efficient_sdp_enabled"]
    assert _sdp_switches() == before


def test_exact_matmul_gives_ieee_float32_products_whatever_the_process_has_set():
    """Under the float32 matmul precision "medium" oneDNN may multiply float32 matrices in
    bfloat16 on CPU (a deviation of about 0.2 from the float64 product of two 256 x 256 standard
    normal matrices).  Inside ``exact_matmul`` no setting allows reduced precision, the product
    equals the float64 product to float32 accuracy, and afterwards the setting is as before."""
    from dauerfeuer import precision

    gen = torch.Generator().manual_seed(0)
    a, b = (torch.randn(256, 256, generator=gen) for _ in range(2))
    exact = a.double() @ b.double()
    # torch's own snapshot where it has one: the legacy setter would leave the per-backend
    # settings explicit instead of inheriting, which changes later tests in this process
    snapshot = getattr(torch.backends, "_get_fp32_precision_state", None)
    state = snapshot() if snapshot is not None else torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("medium")
    try:
        with ch.exact_matmul():
            assert precision.reduced_precision_left() == {}
            err = float(((a @ b).double() - exact).abs().max())
        assert err < 1e-3
        assert torch.get_float32_matmul_precision() == "medium"
    finally:
        if snapshot is not None:
            torch.backends._set_fp32_precision_state(state)
        else:
            torch.set_float32_matmul_precision(state)


def test_pure_distance_map_gives_r2_one_and_recovers_the_profile():
    """Known answer.  A profile that vanishes beyond distance 5 and sums to zero has a zero mean
    over the admissible keys of every query t >= 8, so the centred map is the profile itself."""
    T, H, mq = 24, 3, 8
    g = torch.Generator().manual_seed(0)
    prof = torch.zeros(H, T, dtype=torch.float64)
    prof[:, :6] = torch.randn(H, 6, generator=g, dtype=torch.float64)
    prof[:, :6] -= prof[:, :6].mean(1, keepdim=True)
    maps = torch.stack([distance_map(prof[h], T) for h in range(H)])[None].expand(4, H, T, T).clone()
    for key_min in (1, 0):
        acc = ch.DistanceR2(H, T, key_min=key_min, query_min=mq)
        centred = acc.update(maps, [0, 1, 0, 1])
        assert torch.allclose(acc.r2(), torch.ones(H, dtype=torch.float64), atol=1e-12)
        assert torch.allclose(acc.r2_pos(), torch.ones(H, dtype=torch.float64), atol=1e-12)
        assert torch.allclose(centred[0][:, acc.mask], maps[0][:, acc.mask], atol=1e-12)
        assert (centred[:, :, ~acc.mask] == 0).all()
        n_dist = T - key_min  # distances 0 .. T-1-key_min have admissible entries
        assert torch.allclose(acc.profile()[:, :n_dist], prof[:, :n_dist], atol=1e-12)
        assert torch.isnan(acc.profile()[:, n_dist:]).all()
        if key_min == 0:
            assert torch.allclose(acc.r2_sink(), torch.ones(H, dtype=torch.float64), atol=1e-12)
    # a different profile in the other fold: the cross-validated fit must get worse than 1
    acc = ch.DistanceR2(H, T, key_min=1, query_min=mq)
    acc.update(maps[:1], 0)
    acc.update(-maps[:1], 1)
    assert torch.allclose(acc.r2(), torch.full((H,), -3.0, dtype=torch.float64), atol=1e-12)  # SSE = (2c)^2
    assert torch.allclose(acc.r2_pos(), torch.full((H,), -3.0, dtype=torch.float64), atol=1e-12)


def test_noise_is_not_explained_by_distance():
    T, H = 40, 2
    maps = torch.randn(12, H, T, T, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    folds = [i % 2 for i in range(12)]
    primary = ch.DistanceR2(H, T, key_min=1, query_min=8)
    everything = ch.DistanceR2(H, T, key_min=0, query_min=1)
    primary.update(maps, folds)
    everything.update(maps, folds)
    for r2 in (primary.r2(), primary.r2_pos(), primary.r2_key(), everything.r2(), everything.r2_sink(),
               everything.r2_pos()):
        assert (r2 < 0.01).all() and (r2 > -0.05).all()


def test_sink_column_is_seen_by_the_sink_model_only():
    """Only the sink column carries signal (one value per query position, shared by all
    documents): neither the distance, nor the key position, nor both explain it; the sink model
    does.  Without the sink key nothing is left to explain."""
    T, H, N = 96, 2, 6
    g = torch.Generator().manual_seed(2)
    maps = torch.zeros(N, H, T, T, dtype=torch.float64)
    maps[:, :, :, 0] = 5.0 * torch.randn(H, T, generator=g, dtype=torch.float64)
    maps += 0.05 * torch.randn(N, H, T, T, generator=g, dtype=torch.float64)
    folds = [i % 2 for i in range(N)]
    acc = ch.DistanceR2(H, T, key_min=0, query_min=1)
    acc.update(maps, folds)
    for r2 in (acc.r2(), acc.r2_key(), acc.r2_pos()):
        assert (r2 < 0.15).all(), r2
    assert (acc.r2_sink() > 0.99).all()
    primary = ch.DistanceR2(H, T, key_min=1, query_min=8)
    primary.update(maps, folds)
    for r2 in (primary.r2(), primary.r2_key(), primary.r2_pos()):
        assert (r2.abs() < 0.05).all(), r2


@pytest.mark.parametrize("key_min,query_min", [(1, 6), (0, 1), (0, 5), (1, 1)])
def test_distance_r2_equals_explicit_cross_validation(key_min, query_min):
    """Sufficient statistics == explicit least squares with one constant per document and query
    (every model), and the profile == the mean centred score per distance."""
    T, H, N = 17, 3, 5
    g = torch.Generator().manual_seed(3)
    prof = torch.randn(H, T, generator=g, dtype=torch.float64)
    maps = torch.stack([distance_map(prof[h], T) for h in range(H)])[None]
    maps = maps + 0.7 * torch.randn(N, H, T, T, generator=g, dtype=torch.float64)
    maps[:, :, :, 0] += 2.0 * torch.randn(H, T, generator=g, dtype=torch.float64)
    maps[:, 1] += 1.5 * torch.randn(T, generator=g, dtype=torch.float64)  # a key-position profile a(s)
    maps[:, 2] = 0.3 * torch.randn(N, T, T, generator=g, dtype=torch.float64)  # one head without structure
    folds = [0, 1, 1, 0, 1]
    acc = ch.DistanceR2(H, T, key_min=key_min, query_min=query_min)
    acc.update(maps, folds)
    for name, model in (("r2", "dist"), ("r2_pos", "pos"), ("r2_key", "key")):
        assert torch.allclose(getattr(acc, name)(), brute_r2(maps, key_min, query_min, folds, model), atol=1e-10), name
    assert torch.allclose(acc.profile(), brute_profile(maps, key_min, query_min), atol=1e-10, equal_nan=True)
    if key_min == 0:
        assert torch.allclose(acc.r2_sink(), brute_r2(maps, key_min, query_min, folds, "sink"), atol=1e-10)
    else:
        with pytest.raises(ValueError):
            acc.r2_sink()
    # the statistics do not depend on how the documents are batched, nor on float32 input
    one_by_one = ch.DistanceR2(H, T, key_min=key_min, query_min=query_min)
    for i in range(N):
        one_by_one.update(maps[i:i + 1], folds[i])
    for name in ("sum_dist", "sum_key", "sum_sq", "sum_sink", "n_docs"):
        assert torch.allclose(getattr(one_by_one, name), getattr(acc, name), atol=1e-12), name
    assert torch.allclose(one_by_one.r2_pos(), acc.r2_pos(), atol=1e-12)
    single = ch.DistanceR2(H, T, key_min=key_min, query_min=query_min)
    single.update(maps.float(), folds)
    assert torch.allclose(single.r2(), acc.r2(), atol=1e-5)
    assert torch.allclose(single.r2_pos(), acc.r2_pos(), atol=1e-5)


def test_distance_r2_counts_and_undefined_cases():
    T, H = 11, 2
    for key_min, query_min in ((1, 4), (0, 1), (0, 0)):
        acc = ch.DistanceR2(H, T, key_min=key_min, query_min=query_min)
        expect = [max(0, T - max(query_min, d + key_min)) for d in range(T)]
        assert acc.count_dist.tolist() == expect
        assert int(acc.mask.sum()) == sum(expect)
    acc = ch.DistanceR2(H, T, key_min=1, query_min=4)
    maps = torch.randn(3, H, T, T, dtype=torch.float64)
    acc.update(maps, 0)
    for r2 in (acc.r2(), acc.r2_pos(), acc.r2_key()):
        assert torch.isnan(r2).all()  # second fold empty: undefined, not a number that looks real
    acc.update(maps[:1], 1)
    for r2 in (acc.r2(), acc.r2_pos(), acc.r2_key()):
        assert torch.isfinite(r2).all()
    flat = ch.DistanceR2(H, T, key_min=1, query_min=4)
    const = torch.ones(2, H, T, T, dtype=torch.float64)
    const[:, 1] = maps[:2, 1]
    const[:, 0] += torch.arange(T, dtype=torch.float64)[:, None]  # constant per query: no centred variance
    flat.update(const, [0, 1])
    for r2 in (flat.r2(), flat.r2_pos(), flat.r2_key()):
        assert torch.isnan(r2[0]) and torch.isfinite(r2[1])  # a constant map has no centred variance
    with pytest.raises(ValueError):
        acc.update(torch.zeros(1, H, T, T + 1), 0)
    with pytest.raises(ValueError):
        acc.update(torch.zeros(2, H, T, T), [0])
    with pytest.raises(ValueError):
        acc.update(torch.zeros(1, H, T, T), 2)
    with pytest.raises(ValueError):
        ch.DistanceR2(H, T, key_min=2, query_min=4)


# --------------------------------------------------------------------------- the model pass
def direct_reference(model, ids: torch.Tensor, layer: int, mq: int, w_min: float) -> dict:
    """Every metric of one layer recomputed in float64 from :class:`LibraryLayer` (no adapter,
    no ``measure`` function) by explicit loops and stacked maps of all documents."""
    lib = LibraryLayer(model, layer, ids)
    q, k = lib.q, lib.k
    q_den, k_den = lib.denom("q", q), lib.denom("k", k)
    full = lib.scores(lib.post("q", q), lib.post("k", k))
    logp = causal_logsoftmax(full)
    N, H, T, _ = logp.shape
    p = logp.exp()
    ref = {"library_gap": float((p - lib.library_p).abs().max())}
    folds = [i % 2 for i in range(N)]
    ref.update({"r2_dist": brute_r2(full, 1, mq, folds), "r2_pos": brute_r2(full, 1, mq, folds, "pos"),
                "r2_key": brute_r2(full, 1, mq, folds, "key"), "r2_dist_all": brute_r2(full, 0, 1, folds),
                "r2_dist_sink": brute_r2(full, 0, 1, folds, "sink"), "profile": brute_profile(full, 1, mq)})
    tq = torch.arange(mq, T)
    ref["attn_sink"] = p[:, :, tq, 0].mean((0, 2))
    ref["attn_prev"] = p[:, :, tq, tq - 1].mean((0, 2))
    ref["attn_self"] = p[:, :, tq, tq].mean((0, 2))
    plogp = torch.where(p > 0, p * logp, torch.zeros_like(p))
    ref["attn_entropy"] = -plogp[:, :, mq:].sum(-1).mean((0, 2))
    n_links, n_dist1, margin = torch.zeros(H), torch.zeros(H), float("inf")
    weights = p.numpy()
    for n, h, t in np.ndindex(N, H, T):
        for s in range(1, t + 1):
            if t >= mq:
                margin = min(margin, abs(weights[n, h, t, s] - w_min))
                if weights[n, h, t, s] >= w_min:
                    n_links[h] += 1
                    n_dist1[h] += int(t - s == 1)
    ref["link_margin"] = margin  # how far the closest weight is from the threshold
    ref["n_links"] = n_links
    ref["links_per_1k"] = 1000.0 * n_links / (N * T)
    ref["links_dist1_share"] = n_dist1 / n_links

    q_mean, k_mean = q.mean((0, 1)), k.mean((0, 1))
    parts_q, parts_k = {"m": q_mean.expand_as(q), "c": q - q_mean}, {"m": k_mean.expand_as(k), "c": k - k_mean}
    blocks = {name: lib.scores(lib.post("q", parts_q[name[0]], q_den), lib.post("k", parts_k[name[1]], k_den))
              for name in ch.STATIC_BLOCKS}
    ref["blocks_sum_gap"] = float((sum(blocks.values()) - full).abs().max())
    c_full, _ = centre_by_hand(full, 1, mq)
    sst = (c_full ** 2).sum((0, 2, 3))
    for name, block in blocks.items():
        ref[f"static_share_{name}"] = (centre_by_hand(block, 1, mq)[0] * c_full).sum((0, 2, 3)) / sst
    ref["static_r2_dist_mm"] = brute_r2(blocks["mm"], 1, mq, folds)
    for name, (dq, dk) in {"q": (q_mean, 0.0), "k": (0.0, k_mean), "both": (q_mean, k_mean)}.items():
        removed = causal_logsoftmax(lib.scores(lib.post("q", q - dq), lib.post("k", k - dk)))
        kl = torch.where(p > 0, p * (logp - removed), torch.zeros_like(p)).sum(-1)  # [N, H, T]
        ref[f"kl_static_{name}"] = kl.mean((0, 2))
    return ref


@pytest.mark.parametrize("arch", ["neox", "qwen"])
def test_characterize_equals_direct_recomputation(arch):
    model = tiny_model(arch)
    ids = doc_ids(n_docs=5, T=32)
    mq, w_min = 8, 0.3
    # batches of 3 and 2 documents: the fold of a document must follow its index in ``ids``
    res = ch.characterize_model(model, ids, None, mq, w_min, 3, "cpu")
    H = model.config.num_attention_heads
    assert res["layers"] == [0, 1, 2] and res["n_layers"] == 3 and res["n_heads"] == H
    assert res["n_docs"] == 5 and res["seq_len"] == 32 and res["profile"].shape == (3, H, 32)
    assert res["profile"].dtype == np.float32
    assert max(res["adapter_check"]["rel_err_attn_out"]) < 1e-4
    for layer in (0, 1, 2):
        row = res["table"][layer]
        ref = direct_reference(model, ids, layer, mq, w_min)
        # the reference is the library's attention (independent of the adapter) ...
        assert ref["library_gap"] < 1e-5
        assert ref["blocks_sum_gap"] < 1e-9  # ... and the four static blocks add up to the full score map
        assert ref["link_margin"] > 1e-4  # no weight so close to the threshold that float32 could flip a link
        assert all(len(v) == H for v in row.values())
        for key in ("r2_dist", "r2_pos", "r2_key", "r2_dist_all", "r2_dist_sink", "static_r2_dist_mm"):
            assert np.allclose(row[key], ref[key].numpy(), atol=2e-5), key
        for key in ("attn_sink", "attn_prev", "attn_self", "attn_entropy"):
            assert np.allclose(row[key], ref[key].numpy(), rtol=1e-5, atol=1e-7), key
        assert row["n_links"] == ref["n_links"].long().tolist() and sum(row["n_links"]) > 0
        assert np.allclose(row["links_per_1k"], ref["links_per_1k"].numpy(), rtol=1e-12)
        assert np.allclose(row["links_dist1_share"], ref["links_dist1_share"].numpy(), rtol=1e-12, equal_nan=True)
        for name in ch.STATIC_BLOCKS:
            assert np.allclose(row[f"static_share_{name}"], ref[f"static_share_{name}"].numpy(), atol=1e-4), name
        assert np.allclose(row["static_share_sum"], 1.0, atol=1e-4)
        assert np.allclose(row["static_share_sum"], sum(np.array(row[f"static_share_{n}"]) for n in ch.STATIC_BLOCKS))
        assert row["kl_static_none"] == [0.0] * H  # exactly zero: nothing removed, same code path
        for name in ("q", "k", "both"):
            assert np.allclose(row[f"kl_static_{name}"], ref[f"kl_static_{name}"].numpy(), rtol=1e-4, atol=1e-8), name
            assert min(row[f"kl_static_{name}"]) > 1e-5
        assert np.allclose(res["profile"][layer], ref["profile"].numpy(), atol=1e-5, equal_nan=True)
        assert np.isnan(res["profile"][layer][:, -1]).all()  # distance T-1 needs the sink key


@pytest.mark.parametrize("arch", ["neox", "qwen"])
def test_attention_maps_is_the_adapters_attention(arch):
    model = tiny_model(arch)
    ad = make_adapter(model, 1)
    x = ad.capture_x(model, doc_ids(2))
    q, k = ad.native_q(x) + 0.1, ad.native_k(x) * 1.3
    att = ad.attend(x, q, k)
    scores, logp, q_den, k_den = ch.attention_maps(ad, q, k)
    assert torch.equal(scores, att["scores"]) and torch.equal(logp, att["logp"])
    if ad.geometry.qk_norm:
        assert torch.equal(q_den, att["q_denom"]) and torch.equal(k_den, att["k_denom"])
    else:
        assert q_den is None and k_den is None


def test_constant_queries_and_keys_are_pure_mean_field():
    """Known answer: with zero Q/K weights every query and key equals its bias, so the whole
    score map is the mean x mean block and removing either mean leaves uniform attention."""
    model = make_tiny_gptneox(seed=3)
    n_heads = model.config.num_attention_heads
    d = model.config.hidden_size // n_heads
    with torch.no_grad():
        for block in model.gpt_neox.layers:
            qkv = block.attention.query_key_value
            qkv.weight.view(n_heads, 3 * d, -1)[:, : 2 * d] = 0.0
            qkv.bias.view(n_heads, 3 * d)[:, : 2 * d] *= 4.0  # make the constant vectors matter
    ids = doc_ids(4, 32)
    mq = 8
    res = ch.characterize_model(model, ids, [1], mq, 0.3, 4, "cpu")
    row = res["table"][1]
    ad = make_adapter(model, 1)
    logp = ad.attend_native(ad.capture_x(model, ids))["logp"]
    uniform = torch.log_softmax(torch.zeros_like(logp).masked_fill(~torch.isfinite(logp), float("-inf")), -1)
    kl_uniform = measure.pattern_kl64(logp, uniform).mean((0, 2)).numpy()
    assert kl_uniform.min() > 1e-3
    for name in ("q", "k", "both"):
        assert np.allclose(row[f"kl_static_{name}"], kl_uniform, rtol=1e-9, atol=1e-12)
    assert np.allclose(row["static_share_mm"], 1.0, atol=1e-9)
    for name in ("mc", "cm", "cc"):
        assert row[f"static_share_{name}"] == [0.0] * len(kl_uniform)
    assert np.allclose(row["static_r2_dist_mm"], row["r2_dist"], atol=1e-12)
    # known answer: rotary scores of constant vectors depend on t - s only, so the distance model
    # explains them completely, with and without the sink key (the model without the per-query
    # constant gave less than 1 here, the less the broader the profile)
    for key in ("r2_dist", "r2_pos", "r2_dist_all", "r2_dist_sink"):
        assert np.allclose(row[key], 1.0, atol=1e-6), (key, row[key])


def test_layer_subset_and_input_validation():
    model = make_tiny_gptneox(seed=1)
    ids = doc_ids(4, 32)
    full = ch.characterize_model(model, ids, None, 8, 0.3, 4, "cpu")
    part = ch.characterize_model(model, ids, [2, 0], 8, 0.3, 3, "cpu")
    assert part["layers"] == [2, 0] and part["profile"].shape[0] == 2
    for i, layer in enumerate(part["layers"]):
        for key, values in part["table"][layer].items():
            assert np.allclose(values, full["table"][layer][key], atol=1e-6, equal_nan=True), key
        assert np.allclose(part["profile"][i], full["profile"][layer], atol=1e-6, equal_nan=True)
    with pytest.raises(ValueError):
        ch.characterize_model(model, ids[:1], None, 8, 0.3, 4, "cpu")  # no cross-validation with one document
    with pytest.raises(ValueError):
        ch.characterize_model(model, ids, None, 0, 0.3, 4, "cpu")
    with pytest.raises(ValueError):
        ch.characterize_model(model, ids, [3], 8, 0.3, 4, "cpu")
    with pytest.raises(ValueError):
        ch.characterize_model(model, ids, [1, 1], 8, 0.3, 4, "cpu")
    model.train()
    with pytest.raises(ValueError):
        ch.characterize_model(model, ids, None, 8, 0.3, 4, "cpu")


def test_wrong_adapter_arithmetic_is_detected(monkeypatch):
    model = make_tiny_gptneox(seed=2)

    def broken(model_, layer):
        ad = make_adapter(model_, layer)
        ad.Wv = ad.Wv * 1.01
        return ad

    monkeypatch.setattr(ch, "make_adapter", broken)
    with pytest.raises(AssertionError, match="differs from the library"):
        ch.characterize_model(model, doc_ids(2, 32), None, 8, 0.3, 2, "cpu")


@pytest.mark.parametrize("arch", ["neox", "qwen"])
def test_forward_pass_stops_after_the_deepest_layer(arch):
    """Nothing after the attention of the deepest characterised layer runs (no later block, no
    MLP of that block, no LM head), and stopping early does not change a single number."""
    model = tiny_model(arch)
    ids = doc_ids(4, 32)
    blocks = model.gpt_neox.layers if arch == "neox" else model.model.layers
    calls = []
    watch = {"lm head": model.get_output_embeddings(), "block 2": blocks[2], "mlp of block 1": blocks[1].mlp}
    handles = [module.register_forward_pre_hook(lambda *_args, name=name: calls.append(name))
               for name, module in watch.items()]
    try:
        part = ch.characterize_model(model, ids, [1, 0], 8, 0.3, 2, "cpu")
    finally:
        for handle in handles:
            handle.remove()
    assert calls == []
    for layer in (0, 1):  # every hook of the stage is gone again
        attn = make_adapter(model, layer).attn
        assert not attn._forward_pre_hooks and not attn._forward_hooks
    full = ch.characterize_model(model, ids, None, 8, 0.3, 2, "cpu")
    for layer in (0, 1):
        for key, values in part["table"][layer].items():
            assert np.array_equal(values, full["table"][layer][key], equal_nan=True), key
    # the library output kept for the adapter check is the first document's, in its own storage
    adapters = {1: make_adapter(model, 1)}
    xs, outs = ch._capture_layers(model, adapters, ids[:3], with_outputs=True)
    d_model = model.config.hidden_size
    assert xs[1].shape == (3, 32, d_model) and outs[1].shape == (1, 32, d_model)
    assert outs[1].untyped_storage().nbytes() == 32 * d_model * 4
    reference = adapters[1].capture_native(model, ids[:1])["hf_out"]
    assert torch.allclose(outs[1], reference, atol=1e-6)


def test_accumulators_share_their_index_tensors():
    """The admissible-entry index tensors (9.5 MB at T = 1,024) exist once per (T, key_min,
    query_min, device), not once per accumulator; the accumulators themselves are separate."""
    a = ch.DistanceR2(4, 64, key_min=1, query_min=8)
    b = ch.DistanceR2(2, 64, key_min=1, query_min=8)
    c = ch.DistanceR2(4, 64, key_min=0, query_min=1)
    for name in ("mask", "_adm", "_adm_dist", "count_dist", "count_sink"):
        assert getattr(a, name).data_ptr() == getattr(b, name).data_ptr(), name
        assert getattr(a, name).data_ptr() != getattr(c, name).data_ptr(), name
    assert a.sum_dist.data_ptr() != ch.DistanceR2(4, 64, key_min=1, query_min=8).sum_dist.data_ptr()
    counts = a.count_dist.clone()
    a.update(torch.randn(3, 4, 64, 64, dtype=torch.float64), [0, 1, 0])
    assert torch.equal(b.count_dist, counts) and float(b.sum_sq.abs().sum()) == 0.0


# --------------------------------------------------------------------------- the layer rule
# Heads of the synthetic tables: (r2_dist, r2_pos).  "S" is a sink-like head: the distance
# explains almost nothing (r2_dist <= 0.10, so it was content under the old rule), distance and
# key position together almost everything.
HEAD = {"P": (0.9, 0.95), "C": (0.02, 0.05), "S": (0.05, 0.9), "M": (0.3, 0.4)}


def _table(layers: dict, links: dict | None = None, with_links: bool = True) -> dict:
    """``{layer: heads}`` -> a table for ``choose_layer``; a head is a letter of ``HEAD`` or a
    pair ``(r2_dist, r2_pos)``; ``links``: ``{layer: links_per_1k of every head}`` (default 1)."""
    table = {}
    for layer, heads in layers.items():
        pairs = [HEAD[h] if isinstance(h, str) else h for h in heads]
        table[layer] = {"r2_dist": [p[0] for p in pairs], "r2_pos": [p[1] for p in pairs]}
        if with_links:
            table[layer]["links_per_1k"] = [(links or {}).get(layer, 1.0)] * len(pairs)
    return table


def _stored(table: dict) -> dict:
    """The table as ``heads.json`` holds it: string keys, NaN as the text "NaN"."""
    return json.loads(json.dumps({str(k): {m: ["NaN" if v != v else v for v in vals] for m, vals in row.items()}
                                  for k, row in table.items()}))


def test_choose_layer_picks_the_balanced_layer_and_sink_heads_are_not_content():
    """Known answer: layer 2 has 4 positional and 4 sink heads (score 4 under the old content
    criterion r2_dist <= 0.10, score 0 now), layer 3 is balanced (3/3).  The rule picks 3 and
    reports the non-candidate layer 0, which would have scored more."""
    table = _table({
        0: "PPPPCCCC",  # balanced (4), but not a candidate (8 layers: candidates 2..5)
        1: "MMMMMMMM",
        2: "PPPPSSSS",  # 4 positional, 0 content: the sink heads are mixed -> 0
        3: [(0.9, 0.9), (0.6, 0.7), (0.5, 0.6), (0.4, 0.1), (0.0, 0.05), (-0.2, -0.1), (0.3, 0.4), (0.08, 0.3)],
        4: "PPCCMMMM",  # 2
        5: "PPPPPPPP",  # 0
        6: "PPPCCCMM",  # 3, not larger than the chosen layer's score
        7: "SSSSPPPP",
    }, {2: 9.0})
    out = ch.choose_layer(table, 8)
    assert out["layer"] == 3 and out["score"] == 3 and out["fallback_used"] is False
    assert out["rule"] == ch.LAYER_RULE and "r2_pos <= 0.10" in out["rule"] and "n/4 <= L < 3n/4" in out["rule"]
    assert out["candidate_layers"] == [2, 3, 4, 5]
    # boundaries: r2_dist 0.5 is positional, r2_pos 0.1 is content; r2_dist 0.08 with r2_pos 0.3 is not content
    assert out["head_classes"] == ["positional"] * 3 + ["content"] * 3 + ["mixed"] * 2
    assert out["fallback_layer_scores"] is None
    assert out["thresholds"] == {"positional_min_r2": 0.5, "content_max_r2_pos": 0.1, "min_score": 2,
                                 "fallback_quantiles": [0.75, 0.25], "fallback_positional_min_r2": None,
                                 "fallback_content_max_r2_pos": None}
    scores = {layer: row["score"] for layer, row in out["layer_scores"].items()}
    assert scores == {0: 4, 1: 0, 2: 0, 3: 3, 4: 2, 5: 0, 6: 3, 7: 0}
    assert out["layer_scores"][2] == {"n_positional": 4, "n_content": 0, "n_mixed": 4, "score": 0,
                                      "n_links_sum": None, "links_per_1k_sum": 72.0, "candidate": True}
    assert out["layer_scores"][0]["candidate"] is False
    assert out["non_candidates_with_larger_score"] == {0: 4}
    assert "links" in out["tie_break"]
    # the stored JSON (string keys, NaN as text) gives the same decision; a NaN head is mixed
    table[1]["r2_dist"][0] = table[1]["r2_pos"][0] = float("nan")
    again = ch.choose_layer(_stored(table), 8)
    assert again["layer_scores"][1]["n_mixed"] == 8 and again == out


def test_sink_heads_measured_on_maps_are_not_content():
    """The same known answer from measured values: heads that favour key 1 (a second sink) have
    r2_dist below 0.10 but a large r2_pos, so they are mixed; the noise heads are content.  Layer
    1 (2 distance heads, 4 noise heads) scores 2, layer 2 (2 distance heads, 3 sink heads, 1 noise
    head) scores 1 -- under the old criterion both scored 2 and the links chose layer 2."""
    T, N = 64, 6
    rng = np.random.default_rng(21)
    t = np.arange(T)[:, None].repeat(T, 1)
    s = np.arange(T)[None, :].repeat(T, 0)
    dist = (t - s).clip(0, None)
    zero = np.zeros((T, T))
    kinds = {"dist": [5.0 * np.exp(-dist / 4.0), -0.05 * dist + np.where(dist == 0, 2.0, 0.0)],
             "sink": [np.where(s == 1, 4.0, 0.0), np.where(s == 1, 3.0, 0.0) + np.where(s == 2, 2.0, 0.0),
                      np.where(s == 1, 5.0, 0.0)]}
    layers = {1: kinds["dist"] + [zero] * 4, 2: kinds["dist"] + kinds["sink"] + [zero]}
    table = {}
    for layer, heads in layers.items():
        maps = np.stack(heads)[None] + 0.5 * rng.normal(size=(N, len(heads), T, T)) \
            + rng.normal(size=(N, len(heads), T, 1))  # noise and a constant per document and query
        acc = ch.DistanceR2(len(heads), T, key_min=1, query_min=8)
        acc.update(torch.from_numpy(maps), [i % 2 for i in range(N)])
        table[layer] = {"r2_dist": acc.r2().tolist(), "r2_pos": acc.r2_pos().tolist(),
                        "links_per_1k": [1.0 if layer == 1 else 2.0] * len(heads)}
    sink = slice(2, 5)
    assert max(table[2]["r2_dist"][sink]) < 0.1 < 0.5 < min(table[2]["r2_pos"][sink])  # the premise
    out = ch.choose_layer(table, 4)
    assert out["candidate_layers"] == [1, 2] and out["fallback_used"] is False
    assert out["layer"] == 1 and out["score"] == 2
    assert out["head_classes"] == ["positional"] * 2 + ["content"] * 4
    assert out["layer_scores"][2] == {"n_positional": 2, "n_content": 1, "n_mixed": 3, "score": 1,
                                      "n_links_sum": None, "links_per_1k_sum": 12.0, "candidate": True}


def test_choose_layer_positional_has_priority():
    """A head that meets both conditions is positional, under the fixed thresholds and in the
    fallback.  (With r2_pos >= r2_dist up to noise this hardly occurs; the rule still fixes it.)"""
    both = (0.6, 0.05)
    out = ch.choose_layer(_table({0: "MM", 1: [both, both, "C", "C"], 2: "PPPP", 3: "MM"}), 4)
    assert out["layer"] == 1 and out["score"] == 2 and out["head_classes"] == ["positional"] * 2 + ["content"] * 2
    # fallback (nothing reaches 0.5), by hand: r2_dist of the candidates sorted 0.1 0.1 0.2 0.3 0.3
    # 0.4 0.4 0.45 -> Q75 = 0.4; r2_pos sorted 0.1 0.2 0.2 0.3 0.5 0.6 0.6 0.6 -> Q25 = 0.2.  The
    # head (0.45, 0.2) is in both classes and counts as positional: score 2 (as content: 1)
    out = ch.choose_layer(_table({0: "MM", 1: [(0.45, 0.2), (0.4, 0.5), (0.1, 0.1), (0.1, 0.2)],
                                  2: [(0.4, 0.6), (0.3, 0.6), (0.3, 0.6), (0.2, 0.3)], 3: "MM"}), 4)
    assert out["fallback_used"] is True
    assert out["thresholds"]["fallback_positional_min_r2"] == pytest.approx(0.4, abs=1e-12)
    assert out["thresholds"]["fallback_content_max_r2_pos"] == pytest.approx(0.2, abs=1e-12)
    assert out["layer"] == 1 and out["head_classes"] == ["positional", "positional", "content", "content"]
    assert out["score"] == 2 and out["fallback_layer_scores"][2]["score"] == 0


def test_content_is_decided_by_r2_pos_alone():
    """Section 11: content means "Abstand und absolute Schlüsselposition zusammen höchstens 10 %"
    (r2_pos <= 0.10), and r2_pos decides alone.  Cross-validated, the larger model can fall
    slightly below the smaller one, so a head with r2_dist 0.12 and r2_pos 0.09 is content
    (requiring r2_dist <= 0.10 as well would make it mixed and leave the rule to the fallback)."""
    out = ch.choose_layer(_table({0: "MM", 1: ["P", "P", (0.12, 0.09), "C"], 2: "PPMM", 3: "MM"}), 4)
    assert out["layer"] == 1 and out["score"] == 2 and out["fallback_used"] is False
    assert out["head_classes"] == ["positional", "positional", "content", "content"]


def test_choose_layer_nan_is_mixed():
    """Every condition needs a finite value: a head with NaN R2 (centred maps that vanish) is
    mixed; r2_dist 0.05 with r2_pos NaN is mixed (it was content under the old rule); r2_dist
    0.9 with r2_pos NaN is positional; r2_dist NaN with r2_pos 0.05 is content."""
    nan = float("nan")
    table = _table({0: "MM", 1: [(nan, nan), (0.05, nan), (0.9, nan), (nan, 0.05), "P", "C"], 2: "PCMMMM", 3: "MM"})
    for stored in (table, _stored(table)):
        out = ch.choose_layer(stored, 4)
        assert out["layer_scores"][1] == {"n_positional": 2, "n_content": 2, "n_mixed": 2, "score": 2,
                                          "n_links_sum": None, "links_per_1k_sum": 6.0, "candidate": True}
        assert out["layer"] == 1 and out["head_classes"] == ["mixed", "mixed", "positional", "content",
                                                             "positional", "content"]
    # links_per_1k may hold NaN too: the sum leaves it out
    table[2]["links_per_1k"] = [nan, 5.0, 5.0, 5.0, 5.0, 5.0]
    assert ch.choose_layer(table, 4)["layer_scores"][2]["links_per_1k_sum"] == 25.0


def test_choose_layer_tie_breaks():
    layers = {layer: "PPCC" for layer in range(8)}  # every layer scores 2
    out = ch.choose_layer(_table(layers, {2: 1.0, 3: 5.0, 4: 5.0, 5: 2.0, 7: 50.0}), 8)
    assert out["layer"] == 3 and out["score"] == 2  # most links among the candidates; 3 before 4
    assert out["tie_break"].startswith("more strong links (links_per_1k summed")  # the table has no n_links
    assert out["non_candidates_with_larger_score"] == {}  # layer 7: more links, not a larger score
    assert ch.choose_layer(_table(layers, {2: 1.0, 3: 5.0, 4: 5.5, 5: 2.0}), 8)["layer"] == 4
    assert ch.choose_layer(_table(layers), 8)["layer"] == 2  # all equal: the smallest candidate
    assert ch.choose_layer(_table({**layers, 5: "PPPCCC"}, {3: 100.0}), 8)["layer"] == 5  # the score outranks links
    # a NaN link count does not make a layer's sum NaN (which would make the order arbitrary)
    table = _table(layers, {4: 2.0})
    table[3]["links_per_1k"] = [float("nan"), 3.0, 3.0, 3.0]
    assert ch.choose_layer(table, 8)["layer"] == 3
    # a table without links: the smaller layer decides ties; a table with links for some
    # candidates only is an error
    bare = _table({**layers, 4: "PPPCCC", 5: "PPPCCC"}, with_links=False)
    out = ch.choose_layer(bare, 8)
    assert out["layer"] == 4 and "neither n_links nor links_per_1k" in out["tie_break"]
    assert out["layer_scores"][4]["links_per_1k_sum"] is None and out["layer_scores"][4]["n_links_sum"] is None
    partial = _table(layers)
    del partial[4]["links_per_1k"]
    with pytest.raises(ValueError, match="links_per_1k is missing for the candidate layers \\[4\\]"):
        ch.choose_layer(partial, 8)
    del partial[0]["links_per_1k"]  # a non-candidate without links is no problem
    partial[4]["links_per_1k"] = [1.0] * 4
    assert ch.choose_layer(partial, 8)["layer"] == 2


def test_tie_break_counts_strong_links_exactly():
    """Ties go to the layer with more strong links, then to the earlier one.  The links are
    counted as integers (n_links): links_per_1k = 1000 n / (n_docs T) is not exact when
    1000 / (n_docs T) is not.  Known answer: 10 documents of 1,000 tokens, layers 1 and 2 both
    have 3 strong links, but their links_per_1k sum to 0.3 and to 0.1 + 0.2 = 0.30000000000000004,
    which made layer 2 win; the rule wants layer 1.  (At 48 x 1,024 tokens a third of random ties
    of 16-head layers came out unequal in the float sums.)"""
    n_token = 10 * 1000
    n_links = {0: [0, 0, 0, 0], 1: [3, 0, 0, 0], 2: [1, 2, 0, 0], 3: [0, 0, 0, 0]}
    table = _table({layer: "PPCC" for layer in range(4)}, with_links=False)  # every layer scores 2
    for layer, row in table.items():  # both counts as characterize_model writes them
        row["n_links"] = n_links[layer]
        row["links_per_1k"] = (1000.0 * torch.tensor(n_links[layer], dtype=torch.float64) / n_token).tolist()
    assert np.nansum(table[2]["links_per_1k"]) > np.nansum(table[1]["links_per_1k"])  # the premise
    for stored in (table, _stored(table)):
        out = ch.choose_layer(stored, 4)
        assert out["candidate_layers"] == [1, 2] and out["fallback_used"] is False
        assert out["layer"] == 1 and out["score"] == 2
        assert out["tie_break"] == "more strong links (n_links summed over the heads), then the smaller layer"
        assert out["layer_scores"][1]["n_links_sum"] == out["layer_scores"][2]["n_links_sum"] == 3
        assert out["layer_scores"][2]["links_per_1k_sum"] == pytest.approx(0.3)
    # n_links decide where they are present, also against links_per_1k
    table[2]["n_links"] = [2, 2, 0, 0]
    assert ch.choose_layer(table, 4)["layer"] == 2
    table[1]["links_per_1k"] = [50.0] * 4
    assert ch.choose_layer(table, 4)["layer"] == 2
    # a candidate without n_links: every candidate falls back to links_per_1k
    del table[2]["n_links"]
    out = ch.choose_layer(table, 4)
    assert out["layer"] == 1 and "links_per_1k summed" in out["tie_break"]
    assert out["layer_scores"][2]["n_links_sum"] is None and out["layer_scores"][1]["n_links_sum"] == 3
    # counts must be whole numbers
    table[2]["n_links"] = [1.5, 1.5, 0, 0]
    with pytest.raises(ValueError, match="n_links of layer 2 must be whole numbers"):
        ch.choose_layer(table, 4)


def test_choose_layer_fallback_uses_quartiles_of_r2_dist_and_r2_pos():
    """No head reaches r2_dist 0.5.  Fallback thresholds over the heads of the candidate layers 1
    and 2 (NaN left out): Q75(r2_dist) = 0.44 and Q25(r2_pos) = 0.13 + 0.75 (0.50 - 0.13) =
    0.4075 (numpy's linear interpolation; by hand).  Layer 1: two heads at 0.44, two sink-like
    heads (low r2_dist, high r2_pos) -> 2 positional, 0 content; layer 2: 2 and 2.  The old
    fallback on the quartiles of r2_dist alone counted the sink heads as content and chose 1."""
    nan = float("nan")
    table = _table({
        0: [(0.44, 0.10), (0.44, 0.10), (0.02, 0.05), (0.01, 0.05)],  # not a candidate: 2 under the fallback
        1: [(0.44, 0.50), (0.44, 0.50), (0.02, 0.80), (0.01, 0.85), (nan, nan)],
        2: [(0.44, 0.50), (0.44, 0.50), (0.12, 0.13), (0.11, 0.12)],
        3: [(0.9, 0.95)] * 3 + [(0.0, 0.05)] * 3,  # not a candidate: 3 under either thresholds
    }, {1: 9.0, 2: 1.0})
    out = ch.choose_layer(table, 4)
    assert out["fallback_used"] is True and out["candidate_layers"] == [1, 2]
    assert out["thresholds"]["fallback_positional_min_r2"] == pytest.approx(0.44, abs=1e-12)
    assert out["thresholds"]["fallback_content_max_r2_pos"] == pytest.approx(0.4075, abs=1e-12)
    assert out["fallback_layer_scores"] == {
        0: {"n_positional": 2, "n_content": 2, "n_mixed": 0, "score": 2, "candidate": False},
        1: {"n_positional": 2, "n_content": 0, "n_mixed": 3, "score": 0, "candidate": True},
        2: {"n_positional": 2, "n_content": 2, "n_mixed": 0, "score": 2, "candidate": True},
        3: {"n_positional": 3, "n_content": 3, "n_mixed": 0, "score": 3, "candidate": False}}
    assert out["layer"] == 2 and out["score"] == 2
    assert out["head_classes"] == ["positional", "positional", "content", "content"]
    assert out["non_candidates_with_larger_score"] == {3: 3}
    # the table of all layers keeps the counts under the fixed thresholds
    assert out["layer_scores"][2] == {"n_positional": 0, "n_content": 0, "n_mixed": 4, "score": 0,
                                      "n_links_sum": None, "links_per_1k_sum": 4.0, "candidate": True}
    assert out["layer_scores"][3]["score"] == 3 and out["layer_scores"][3]["candidate"] is False
    # one qualifying pair is not enough (score 1 < 2 everywhere): still the fallback
    assert ch.choose_layer(_table({0: "M", 1: "PCM", 2: "MMM", 3: "M"}), 4)["fallback_used"] is True


def test_fallback_quantiles_interpolate_and_non_candidates_count_with_the_fallback_classes():
    """Known answer by hand.  Over the 8 heads of the candidate layers 1 and 2, r2_dist sorted is
    0.01 0.02 0.3 0.3 0.3 0.3 0.40 0.45 -> Q75 = 0.3 + 0.25 (0.40 - 0.3) = 0.325, and r2_pos
    sorted is 0.30 0.32 0.6 0.6 0.6 0.6 0.9 0.9 -> Q25 = 0.32 + 0.75 (0.6 - 0.32) = 0.53 (linear
    interpolation between distinct values; numpy's "higher" would give 0.40 and 0.6, "lower" 0.3
    and 0.32).  Layer 3 holds heads in those gaps: (0.35, .) is positional, (., 0.45) content,
    (., 0.55) mixed.  Layers 1 and 2 score 1 each, the earlier wins.  Layer 0 is no candidate; it
    scores 0 under the fixed thresholds and 2 under the fallback classes, which decided, so it is
    reported with 2 (comparing its fixed-threshold score would report nothing)."""
    table = _table({
        0: [(0.45, 0.9), (0.44, 0.9), (0.01, 0.30), (0.02, 0.31)],
        1: [(0.45, 0.9), (0.01, 0.30), (0.3, 0.6), (0.3, 0.6)],
        2: [(0.40, 0.9), (0.02, 0.32), (0.3, 0.6), (0.3, 0.6)],
        3: [(0.35, 0.6), (0.2, 0.45), (0.2, 0.55), (0.3, 0.6)],
    })
    out = ch.choose_layer(table, 4)
    assert out["fallback_used"] is True and out["candidate_layers"] == [1, 2]
    assert out["thresholds"]["fallback_positional_min_r2"] == pytest.approx(0.325, abs=1e-12)
    assert out["thresholds"]["fallback_content_max_r2_pos"] == pytest.approx(0.53, abs=1e-12)
    assert out["fallback_layer_scores"] == {
        0: {"n_positional": 2, "n_content": 2, "n_mixed": 0, "score": 2, "candidate": False},
        1: {"n_positional": 1, "n_content": 1, "n_mixed": 2, "score": 1, "candidate": True},
        2: {"n_positional": 1, "n_content": 1, "n_mixed": 2, "score": 1, "candidate": True},
        3: {"n_positional": 1, "n_content": 1, "n_mixed": 2, "score": 1, "candidate": False}}
    assert out["layer"] == 1 and out["score"] == 1
    assert out["head_classes"] == ["positional", "content", "mixed", "mixed"]
    assert out["layer_scores"][0]["score"] == 0
    assert out["non_candidates_with_larger_score"] == {0: 2}


@pytest.mark.parametrize("n_layers,candidates", [
    (1, []), (2, [1]), (3, [1, 2]), (4, [1, 2]), (5, [2, 3]), (6, [2, 3, 4]), (7, [2, 3, 4, 5]),
    (8, [2, 3, 4, 5]), (24, list(range(6, 18))), (28, list(range(7, 21)))])
def test_candidate_layers_use_real_valued_bounds(n_layers, candidates):
    """n/4 <= L < 3n/4 with real-valued bounds (the old integer bounds gave 1, 2, 3 for n = 6)."""
    assert ch.candidate_layers(n_layers) == candidates
    table = _table({layer: "PPCC" for layer in range(n_layers)})
    if candidates:
        out = ch.choose_layer(table, n_layers)
        assert out["candidate_layers"] == candidates and out["layer"] == candidates[0]
    else:
        with pytest.raises(ValueError, match="no candidate layer"):
            ch.choose_layer(table, n_layers)


def test_choose_layer_six_layers_reports_layer_one():
    """n = 6: candidates 2, 3, 4.  Layer 1 is the most balanced layer, but not a candidate: the
    rule chooses among 2..4 (layer 4 by its links) and reports layer 1."""
    table = _table({0: "MMMMMM", 1: "PPPCCC", 2: "PCMMMM", 3: "PPCCMM", 4: "PPPPCC", 5: "PPPCCC"}, {4: 3.0})
    out = ch.choose_layer(table, 6)
    assert out["candidate_layers"] == [2, 3, 4]
    assert out["layer"] == 4 and out["score"] == 2
    assert out["non_candidates_with_larger_score"] == {1: 3, 5: 3}


def test_choose_layer_refuses_incomplete_tables():
    table = _table({layer: "PC" for layer in (0, 1, 3)})
    with pytest.raises(ValueError, match="candidate layers"):
        ch.choose_layer(table, 4)
    with pytest.raises(ValueError, match="outside"):
        ch.choose_layer(_table({layer: "PC" for layer in range(5)}), 4)
    with pytest.raises(ValueError, match="undefined"):
        ch.choose_layer(_table({layer: [(float("nan"),) * 2] * 2 for layer in range(4)}), 4)
    # a table written before the rule used r2_pos
    old = _table({layer: "PC" for layer in range(4)})
    for row in old.values():
        del row["r2_pos"]
    with pytest.raises(ValueError, match="no r2_pos for the layers \\[0, 1, 2, 3\\].*raw_stats.npz"):
        ch.choose_layer(old, 4)
    unequal = _table({layer: "PC" for layer in range(4)})
    unequal[2]["r2_pos"].append(0.5)
    with pytest.raises(ValueError, match="different numbers of heads in the layers \\[2\\]"):
        ch.choose_layer(unequal, 4)


# --------------------------------------------------------------------------- stages
@pytest.mark.parametrize("arch", ["neox", "qwen"])
def test_run_characterization_writes_documented_files(tmp_path, arch):
    sess = make_session(tmp_path, arch=arch)
    out = ch.run_characterization(sess)
    heads_json = sess.paths.characterize_dir / "heads.json"
    profile_npz = sess.paths.characterize_dir / "profile.npz"
    raw_npz = sess.paths.characterize_dir / "raw_stats.npz"
    assert out["skipped"] is False and heads_json.exists() and profile_npz.exists() and raw_npz.exists()
    assert out["raw_stats_npz"] == str(raw_npz)
    rec = read_json(heads_json)
    g = sess.adapter.geometry
    for key in ("experiment", "config_sha256", "provenance", "model", "n_docs", "seq_len", "min_query_pos",
                "link_min_weight", "n_layers", "n_heads", "layers", "table", "choice", "adapter_check", "timing_s",
                "profile_npz_sha256", "raw_stats_npz_sha256", "distance_model"):
        assert key in rec, key
    assert rec["config_sha256"] == sess.sha and rec["distance_model"] == ch.DISTANCE_MODEL
    assert rec["n_docs"] == sess.cfg.eval.char_docs == 4 and rec["seq_len"] == 32 and rec["min_query_pos"] == 8
    assert rec["layers"] == [0, 1, 2] and sorted(rec["table"]) == ["0", "1", "2"]
    assert rec["raw_stats_npz_sha256"] == sha256_file(raw_npz)
    metrics = {"r2_dist", "r2_pos", "r2_key", "r2_dist_all", "r2_dist_sink", "attn_sink", "attn_prev", "attn_self",
               "attn_entropy",
               "n_links", "links_per_1k", "links_dist1_share", "static_share_mm", "static_share_mc",
               "static_share_cm", "static_share_cc", "static_share_sum", "static_r2_dist_mm", "kl_static_none",
               "kl_static_q", "kl_static_k", "kl_static_both"}
    for row in rec["table"].values():
        assert set(row) == metrics and all(len(v) == g.n_q_heads for v in row.values())
    with np.load(profile_npz) as f:
        assert f["profile"].shape == (3, g.n_q_heads, 32) and f["profile"].dtype == np.float32
        assert f["layers"].tolist() == [0, 1, 2]
        profile = f["profile"]
    # the stored numbers are those of characterize_model on the first char_docs documents
    ids = sess.pool.eval_windows(0, n_docs=4)
    direct = ch.characterize_model(sess.model, ids, None, 8, sess.cfg.eval.link_min_weight,
                                   sess.cfg.eval.batch_docs, "cpu")
    for layer in (0, 1, 2):
        for key in metrics:
            stored = [as_float(v) for v in rec["table"][str(layer)][key]]
            assert np.allclose(stored, direct["table"][layer][key], rtol=1e-12, atol=1e-12, equal_nan=True), key
    assert np.array_equal(profile, direct["profile"], equal_nan=True)
    # raw_stats.npz: the sufficient statistics of every distance accumulator under the keys of
    # checks/char_patch_v3.py; the models refitted from them with Gram matrices built here
    # (measure, not the class) give the stored table values
    with np.load(raw_npz) as f:
        raw = {name: f[name] for name in f.files}
    fields = ("sum_dist", "sum_sq", "sum_key", "sum_sink", "n_docs", "key_min", "query_min")
    assert set(raw) == {"layers"} | {f"L{layer}_{variant}_{field}" for layer in (0, 1, 2)
                                     for variant in ("primary", "all_keys", "block_mm") for field in fields}
    assert raw["layers"].dtype == np.int16 and raw["layers"].tolist() == [0, 1, 2]
    H, T = g.n_q_heads, 32
    tt, ss = np.arange(T)[:, None].repeat(T, 1), np.arange(T)[None, :].repeat(T, 0)
    dist_cell, key_cell = (tt - ss).clip(0, None), ss
    for layer in (0, 1, 2):
        for variant, (key_min, query_min) in (("primary", (1, 8)), ("all_keys", (0, 1)), ("block_mm", (1, 8))):
            pre = f"L{layer}_{variant}_"
            assert raw[pre + "sum_dist"].shape == raw[pre + "sum_key"].shape == raw[pre + "sum_sink"].shape == (2, H, T)
            assert raw[pre + "sum_sq"].shape == (2, H) and raw[pre + "n_docs"].tolist() == [2.0, 2.0]
            assert (int(raw[pre + "key_min"]), int(raw[pre + "query_min"])) == (key_min, query_min)
        mask = (ss <= tt) & (ss >= 1) & (tt >= 8)
        stat = {name: raw[f"L{layer}_primary_{name}"] for name in fields}
        for metric, sums, factors in (
                ("r2_dist", stat["sum_dist"], [(dist_cell, T)]),
                ("r2_pos", np.concatenate([stat["sum_dist"], stat["sum_key"]], -1), [(dist_cell, T), (key_cell, T)]),
                ("r2_key", stat["sum_key"], [(key_cell, T)])):
            want = measure.cv_r2_cells(sums, stat["sum_sq"], stat["n_docs"], measure.factor_gram(mask, factors))
            stored = [as_float(v) for v in rec["table"][str(layer)][metric]]
            assert np.allclose(stored, want, rtol=0.0, atol=1e-10, equal_nan=True), (layer, metric)
    refitted = ch.r2_from_raw_stats(raw)
    for layer in (0, 1, 2):
        assert set(refitted[layer]) == {"r2_dist", "r2_pos", "r2_key", "r2_dist_all", "r2_dist_sink",
                                        "static_r2_dist_mm"}
        for metric, values in refitted[layer].items():
            stored = [as_float(v) for v in rec["table"][str(layer)][metric]]
            assert np.allclose(stored, values, rtol=0.0, atol=1e-12, equal_nan=True), (layer, metric)
    # the layer rule: 3 layers, candidates 1 and 2 (real-valued bounds; the old rule had 0 and 1)
    choice = ch.choose_layer(rec["table"], rec["n_layers"])
    assert rec["choice"]["rule"] == choice["rule"] == ch.LAYER_RULE
    assert rec["choice"]["candidate_layers"] == [1, 2]
    assert rec["choice"]["layer"] == choice["layer"] == out["layer"] and choice["layer"] in (1, 2)
    assert rec["choice"]["head_classes"] == choice["head_classes"] and out["score"] == choice["score"]
    assert sorted(rec["choice"]["layer_scores"]) == ["0", "1", "2"]
    # idempotent: nothing is recomputed or rewritten without force
    stamp = (heads_json.stat().st_mtime_ns, profile_npz.stat().st_mtime_ns, raw_npz.stat().st_mtime_ns)
    again = ch.run_characterization(sess)
    assert again["skipped"] is True and again["layer"] == out["layer"]
    assert (heads_json.stat().st_mtime_ns, profile_npz.stat().st_mtime_ns, raw_npz.stat().st_mtime_ns) == stamp
    forced = ch.run_characterization(sess, force=True)
    assert forced["skipped"] is False and heads_json.stat().st_mtime_ns != stamp[0]
    assert read_json(heads_json)["table"] == rec["table"]
    # a file of another config or another token pool is not passed off as this session's result
    assert "pool_sha256" in rec
    for key, value in (("config_sha256", "0" * 64), ("pool_sha256", {"eval_docs": "0" * 64}), ("experiment", "x")):
        write_json(heads_json, {**rec, key: value})
        with pytest.raises(RuntimeError, match=f"{key} differ.*force=True"):
            ch.run_characterization(sess)
    assert ch.run_characterization(sess, force=True)["skipped"] is False
    assert read_json(heads_json)["table"] == rec["table"] and ch.run_characterization(sess)["skipped"] is True
    assert read_json(heads_json)["profile_npz_sha256"] == sha256_file(profile_npz)
    with pytest.raises(ValueError, match="model"):
        ch.run_characterization(dataclasses.replace(sess, model=None), force=True)


def test_raw_stats_and_the_rule_guard_the_stored_result(tmp_path):
    """heads.json stands for this session only next to the raw_stats.npz it was written with
    and with a choice made under the current rule; otherwise the stage asks for force=True."""
    sess = make_session(tmp_path, arch="qwen")
    ch.run_characterization(sess)
    heads_json = sess.paths.characterize_dir / "heads.json"
    raw_npz = sess.paths.characterize_dir / "raw_stats.npz"
    with np.load(raw_npz) as f:
        raw = {name: f[name] for name in f.files}
    atomic_save_npz(raw_npz, **{**raw, "L1_primary_sum_sq": 2 * raw["L1_primary_sum_sq"]})
    with pytest.raises(RuntimeError, match="raw_stats.npz is not the file heads.json was written with.*force=True"):
        ch.run_characterization(sess)
    raw_npz.unlink()
    with pytest.raises(RuntimeError, match="raw_stats.npz is missing.*force=True"):
        ch.run_characterization(sess)
    assert ch.run_characterization(sess, force=True)["skipped"] is False
    rec = read_json(heads_json)
    # a heads.json of an earlier version: no hash of raw_stats.npz, a choice under another rule
    write_json(heads_json, {key: value for key, value in rec.items() if key != "raw_stats_npz_sha256"})
    with pytest.raises(RuntimeError, match="records no raw_stats_npz_sha256.*force=True"):
        ch.run_characterization(sess)
    choice = {key: value for key, value in rec["choice"].items() if key != "rule"}
    for stored in (choice, {**choice, "rule": "content: r2_dist <= 0.10"}):
        write_json(heads_json, {**rec, "choice": stored})
        with pytest.raises(RuntimeError, match="not made under the current rule.*python -m dauerfeuer.characterize"):
            ch.run_characterization(sess)
    # R2 values of another distance model (or of a version that recorded none) do not stand either
    for stored in ({key: value for key, value in rec.items() if key != "distance_model"},
                   {**rec, "distance_model": "one mean per distance of the centred maps"}):
        write_json(heads_json, stored)
        with pytest.raises(RuntimeError, match="not computed with the current distance model.*force=True"):
            ch.run_characterization(sess)
    write_json(heads_json, rec)
    assert ch.run_characterization(sess)["skipped"] is True


def test_rechoose_layer_without_the_model(tmp_path):
    """The rule re-applied to the stored files gives the stage's choice; a table written before
    r2_pos existed (and with R2 values of another model) is refitted from raw_stats.npz, and
    refused without it; the command line writes the result to --out, never to heads.json."""
    sess = make_session(tmp_path, arch="neox")
    ch.run_characterization(sess)
    heads_json = sess.paths.characterize_dir / "heads.json"
    raw_npz = sess.paths.characterize_dir / "raw_stats.npz"
    rec = read_json(heads_json)
    res = ch.rechoose_layer(heads_json)
    assert res["choice"] == ch.choose_layer(rec["table"], rec["n_layers"])
    assert res["choice"]["layer"] == rec["choice"]["layer"] and res["refit"] is None
    assert res["stored_choice"] == {key: rec["choice"][key] for key in ("layer", "score", "fallback_used", "rule")}
    assert res["heads_json_sha256"] == sha256_file(heads_json) and res["raw_stats_npz_sha256"] is None
    assert res["pairing"] is None and res["warnings"] == [] and res["distance_model"] == ch.DISTANCE_MODEL
    res = ch.rechoose_layer(heads_json, raw_npz)
    assert set(res["refit"]) == {"r2_dist", "r2_pos", "r2_key", "r2_dist_all", "r2_dist_sink", "static_r2_dist_mm"}
    assert all(gap == 0.0 for gap in res["refit"].values()), res["refit"]
    assert res["choice"]["layer"] == rec["choice"]["layer"]
    assert res["raw_stats_npz_sha256"] == rec["raw_stats_npz_sha256"]
    assert res["pairing"] == "sha256" and res["warnings"] == [] and res["distance_model"] == ch.DISTANCE_MODEL
    # a heads.json of the old version: no r2_pos / r2_key, r2 values of the old model, no rule and
    # no distance model recorded (here with the hash of raw_stats.npz, which ties the two files)
    old_table = {layer: {key: value for key, value in row.items() if key not in ("r2_pos", "r2_key")}
                 for layer, row in rec["table"].items()}
    for row in old_table.values():
        row["r2_dist"] = [0.0] * len(row["r2_dist"])
    old_json = tmp_path / "old" / "heads.json"
    write_json(old_json, {**{key: value for key, value in rec.items() if key != "distance_model"},
                          "table": old_table, "choice": {"layer": 0, "score": 0, "fallback_used": True}})
    with pytest.raises(ValueError, match="no r2_pos.*raw_stats.npz"):
        ch.rechoose_layer(old_json)
    res = ch.rechoose_layer(old_json, raw_npz)
    assert res["choice"] == ch.choose_layer(rec["table"], rec["n_layers"])  # the refitted values replace the stored
    assert res["refit"]["r2_pos"] is None and res["refit"]["r2_key"] is None and res["refit"]["r2_dist"] > 0
    assert res["stored_choice"] == {"layer": 0, "score": 0, "fallback_used": True, "rule": None}
    assert res["pairing"] == "sha256" and res["distance_model"] == ch.DISTANCE_MODEL
    assert len(res["warnings"]) == 1 and "differ from the refit" in res["warnings"][0]
    assert "records another distance model or none" in res["warnings"][0]
    with np.load(raw_npz) as f:
        raw = {name: f[name] for name in f.files}
    other = tmp_path / "other_raw_stats.npz"
    atomic_save_npz(other, **{**raw, "layers": np.array([0, 1], dtype=np.int16)})
    with pytest.raises(ValueError, match="is not the raw_stats.npz"):
        ch.rechoose_layer(heads_json, other)  # heads.json records the hash of raw_stats.npz
    no_hash = tmp_path / "no_hash" / "heads.json"
    write_json(no_hash, {key: value for key, value in rec.items() if key != "raw_stats_npz_sha256"})
    with pytest.raises(ValueError, match="holds the layers \\[0, 1\\]"):
        ch.rechoose_layer(no_hash, other)
    # the command line
    before = sha256_file(heads_json)
    out_json = tmp_path / "choice.json"
    cmd = [sys.executable, "-m", "dauerfeuer.characterize", str(old_json), str(raw_npz), "--out", str(out_json)]
    run = subprocess.run(cmd, capture_output=True, text=True, timeout=600, env={**os.environ, "HF_HUB_OFFLINE": "1"})
    assert run.returncode == 0, run.stderr
    assert f"chosen layer {rec['choice']['layer']} " in run.stdout and "another or no recorded rule" in run.stdout
    assert "WARNING: the stored R2 values differ from the refit" in run.stderr
    assert run.stdout.startswith("WARNING: the stored R2 values differ from the refit")
    written = read_json(out_json)
    assert written["choice"]["layer"] == rec["choice"]["layer"] and written["choice"]["rule"] == ch.LAYER_RULE
    assert "provenance" in written and written["raw_stats_npz"] == str(raw_npz)
    cmd = [sys.executable, "-m", "dauerfeuer.characterize", str(heads_json), "--out", str(heads_json)]
    run = subprocess.run(cmd, capture_output=True, text=True, timeout=600, env={**os.environ, "HF_HUB_OFFLINE": "1"})
    assert run.returncode != 0 and "--out must not be the heads.json" in run.stderr
    assert sha256_file(heads_json) == before


def test_rechoose_layer_refuses_statistics_of_another_run(tmp_path, capsys):
    """Run B has the same architecture, documents and settings as run A, other weights.  A's
    heads.json with B's raw_stats.npz is refused: by the hash a heads.json of this version
    records, and for a heads.json without it (as checks/char_patch_v3.py writes it) by the
    refit, which reproduces the stored values exactly with A's statistics and not with B's.
    Statistics with another key or query window, number of documents, heads or window length
    are refused whatever the hash says.  Before, every such pair gave a choice (exit status 0)."""
    sess_a = make_session(tmp_path / "a", arch="neox")
    sess_b = make_session(tmp_path / "b", arch="neox", model=make_tiny_gptneox(seed=5))
    for sess in (sess_a, sess_b):
        ch.run_characterization(sess)
    heads_a = sess_a.paths.characterize_dir / "heads.json"
    raw_a, raw_b = (sess.paths.characterize_dir / "raw_stats.npz" for sess in (sess_a, sess_b))
    rec = read_json(heads_a)
    with pytest.raises(ValueError, match="raw_stats.npz is not the raw_stats.npz .*heads.json was written with"):
        ch.rechoose_layer(heads_a, raw_b)
    assert ch.main([str(heads_a), str(raw_b)]) == 1
    assert "error: " in capsys.readouterr().err
    # a heads.json without the hash: the refit verifies the right pair and refuses the wrong one
    v3_json = tmp_path / "v3" / "heads.json"
    v3_rec = {key: value for key, value in rec.items() if key not in ("raw_stats_npz_sha256", "distance_model")}
    write_json(v3_json, v3_rec)
    res = ch.rechoose_layer(v3_json, raw_a)
    assert res["pairing"] == "refit" and res["warnings"] == [] and max(res["refit"].values()) <= ch.REFIT_TOL
    assert res["choice"] == ch.choose_layer(rec["table"], rec["n_layers"])
    with pytest.raises(ValueError, match="nothing verifies .* records no raw_stats_npz_sha256 and the refit does not "
                                         "reproduce .*--accept-unverified-pair"):
        ch.rechoose_layer(v3_json, raw_b)
    assert ch.main([str(v3_json), str(raw_b)]) == 1
    capsys.readouterr()
    res = ch.rechoose_layer(v3_json, raw_b, accept_unverified_pair=True)
    assert res["pairing"] == "unverified" and res["refit"]["r2_dist"] > 0.01
    assert len(res["warnings"]) == 1 and "accepted on request" in res["warnings"][0]
    assert ch.main([str(v3_json), str(raw_b), "--accept-unverified-pair"]) == 0
    assert "WARNING: nothing verifies" in capsys.readouterr().err
    # a table without any refitted metric gives nothing to verify the pair with
    bare = {**v3_rec, "table": {layer: {"links_per_1k": row["links_per_1k"]} for layer, row in rec["table"].items()}}
    write_json(v3_json, bare)
    with pytest.raises(ValueError, match="its table holds none of the refitted R2 values"):
        ch.rechoose_layer(v3_json, raw_a)
    # statistics that contradict the run in heads.json, with and without the hash
    with np.load(raw_a) as f:
        raw = {name: f[name] for name in f.files}
    H = rec["n_heads"]
    cases = [
        ({"L1_primary_query_min": np.int64(4)}, {},
         "layer 1 primary: \\(key_min, query_min\\) \\(1, 4\\) instead of \\(1, 8\\)"),
        ({"L0_all_keys_key_min": np.int64(1)}, {},
         "layer 0 all_keys: \\(key_min, query_min\\) \\(1, 1\\) instead of \\(0, 1\\)"),
        ({"L2_block_mm_n_docs": 2 * raw["L2_block_mm_n_docs"]}, {}, "layer 2 block_mm: documents 8.0 instead of 4.0"),
        ({}, {"min_query_pos": 16}, "layer 0 primary: \\(key_min, query_min\\) \\(1, 8\\) instead of \\(1, 16\\)"),
        ({}, {"n_heads": H + 1}, f"\\(heads, window length\\) \\({H}, 32\\) instead of \\({H + 1}, 32\\)"),
        ({}, {"seq_len": 64}, f"\\(heads, window length\\) \\({H}, 32\\) instead of \\({H}, 64\\)"),
        ({}, {"n_docs": 6}, "documents 4.0 instead of 6.0")]
    for i, (raw_change, rec_change, pattern) in enumerate(cases):
        npz = tmp_path / f"case{i}" / "raw_stats.npz"
        atomic_save_npz(npz, **{**raw, **raw_change})
        for hash_recorded in (False, True):
            stored = {**v3_rec, **rec_change}
            if hash_recorded:
                stored["raw_stats_npz_sha256"] = sha256_file(npz)
            write_json(v3_json, stored)
            with pytest.raises(ValueError, match="does not hold the statistics of the run in .*" + pattern):
                ch.rechoose_layer(v3_json, npz, accept_unverified_pair=True)


def test_command_line_never_overwrites_an_input_or_an_existing_file(tmp_path, capsys):
    """--out must not be one of the files that are read, however it is spelled (another path, a
    symbolic or a hard link), not even with --force; an existing file is overwritten only with
    --force.  Before, --out = the raw_stats.npz replaced the statistics by JSON (exit status 0)."""
    sess = make_session(tmp_path, arch="qwen")
    ch.run_characterization(sess)
    heads_json = sess.paths.characterize_dir / "heads.json"
    raw_npz = sess.paths.characterize_dir / "raw_stats.npz"
    hashes = {path: sha256_file(path) for path in (heads_json, raw_npz)}
    symlink, hardlink = tmp_path / "symlink.npz", tmp_path / "hardlink.npz"
    symlink.symlink_to(raw_npz)
    os.link(raw_npz, hardlink)
    other = tmp_path / "notes.txt"
    other.write_text("keep me\n")
    inputs = [(raw_npz, "raw_stats.npz"), (raw_npz.parent / ".." / raw_npz.parent.name / raw_npz.name, "raw_stats.npz"),
              (symlink, "raw_stats.npz"), (hardlink, "raw_stats.npz"), (heads_json, "heads.json")]
    for out, name in inputs:
        for force in ([], ["--force"]):
            with pytest.raises(SystemExit) as exc:
                ch.main([str(heads_json), str(raw_npz), "--out", str(out), *force])
            assert exc.value.code == 2 and f"--out must not be the {name} that is read" in capsys.readouterr().err
    with pytest.raises(SystemExit) as exc:
        ch.main([str(heads_json), str(raw_npz), "--out", str(other)])
    assert exc.value.code == 2 and "exists; pass --force to overwrite it" in capsys.readouterr().err
    assert {path: sha256_file(path) for path in hashes} == hashes and other.read_text() == "keep me\n"
    assert ch.main([str(heads_json), str(raw_npz), "--out", str(other), "--force"]) == 0
    written = read_json(other)
    assert written["choice"]["layer"] == read_json(heads_json)["choice"]["layer"] and written["pairing"] == "sha256"
    new = tmp_path / "new" / "choice.json"
    assert ch.main([str(heads_json), "--out", str(new)]) == 0 and read_json(new)["pairing"] is None
    assert {path: sha256_file(path) for path in hashes} == hashes


def test_interrupted_forced_rerun_leaves_no_result(tmp_path, monkeypatch):
    """A forced rerun after a change (here: other weights) that dies between the two files must
    not leave the old heads.json standing next to the new profile.npz."""
    sess = make_session(tmp_path, arch="neox")
    ch.run_characterization(sess)
    heads_json = sess.paths.characterize_dir / "heads.json"
    profile_npz = sess.paths.characterize_dir / "profile.npz"
    with torch.no_grad():
        sess.model.gpt_neox.layers[1].attention.query_key_value.weight.mul_(1.5)

    def interrupted(*_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(ch, "write_json", interrupted)
    with pytest.raises(KeyboardInterrupt):
        ch.run_characterization(sess, force=True)
    monkeypatch.undo()
    assert not heads_json.exists()
    out = ch.run_characterization(sess)
    assert out["skipped"] is False
    direct = ch.characterize_model(sess.model, sess.pool.eval_windows(0, n_docs=4), None, 8,
                                   sess.cfg.eval.link_min_weight, sess.cfg.eval.batch_docs, "cpu")
    rec = read_json(heads_json)
    assert np.allclose([as_float(v) for v in rec["table"]["1"]["r2_dist"]], direct["table"][1]["r2_dist"],
                       rtol=1e-12, atol=1e-12)
    with np.load(profile_npz) as f:
        assert np.array_equal(f["profile"], direct["profile"], equal_nan=True)
    # a profile.npz that is not the one heads.json was written with is not passed off as the result
    atomic_save_npz(profile_npz, profile=2 * direct["profile"], layers=np.arange(3, dtype=np.int16))
    with pytest.raises(RuntimeError, match="profile.npz is not the file heads.json was written with.*force=True"):
        ch.run_characterization(sess)
    assert ch.run_characterization(sess, force=True)["skipped"] is False


def test_the_number_of_documents_is_enforced(tmp_path, monkeypatch):
    """char_docs is preregistered: a token pool with fewer evaluation windows is an error, not a
    smaller characterisation, and a stored result on another number of documents does not stand."""
    cfg = tiny_cfg()
    short = dataclasses.replace(cfg, eval=dataclasses.replace(cfg.eval, char_docs=cfg.data.eval_docs + 1))
    sess = make_session(tmp_path / "short", arch="qwen", cfg=short)
    assert sess.pool.eval_windows(0, n_docs=short.eval.char_docs).shape[0] == cfg.data.eval_docs
    with pytest.raises(ValueError, match=f"{cfg.data.eval_docs} evaluation windows.*char_docs = {cfg.data.eval_docs + 1}"):
        ch.run_characterization(sess)
    assert not sess.paths.characterize_dir.joinpath("heads.json").exists()
    sess.pool.manifest["fingerprint"] = pool_fingerprint(short)  # open_session checks it (data.load_pool)
    sess.pool.save(RunPaths.make(tmp_path / "proxy", short.name).data_root / data_tag(short))
    monkeypatch.setattr(ch, "load_model", lambda *_args, **_kwargs: (make_tiny_qwen3(seed=1), None))
    with pytest.raises(ValueError, match="char_docs"):
        ch.run_checkpoint_proxy(short, tmp_path / "proxy", ["step1"], device="cpu")
    assert not RunPaths.make(tmp_path / "proxy", short.name).characterize_dir.joinpath("checkpoints.json").exists()
    # a stored characterisation of another number of documents (written before this check existed)
    sess = make_session(tmp_path / "ok", arch="qwen", cfg=cfg)
    ch.run_characterization(sess)
    heads_json = sess.paths.characterize_dir / "heads.json"
    rec = read_json(heads_json)
    write_json(heads_json, {**rec, "n_docs": 3})
    with pytest.raises(RuntimeError, match="n_docs 3 instead of char_docs 4.*force=True"):
        ch.run_characterization(sess)
    assert ch.run_characterization(sess, force=True)["n_docs"] == 4


def _proxy_setup(tmp_path, monkeypatch, arch: str):
    """Config, run paths, token pool on disk and a fake ``load_model`` (revision ``stepN`` = tiny
    model of seed N) for the checkpoint proxy; returns ``(cfg, paths, pool, loaded revisions)``."""
    cfg = tiny_cfg()
    paths = RunPaths.make(tmp_path, cfg.name)
    pool = make_pool(seq_len=cfg.data.seq_len, eval_len=cfg.data.eval_min_tokens, n_docs=cfg.data.eval_docs,
                     n_val=cfg.data.stream_val_seqs, n_train=cfg.data.train_tokens // cfg.data.seq_len)
    pool.manifest["fingerprint"] = pool_fingerprint(cfg)  # open_session checks it (data.load_pool)
    pool.save(paths.data_root / data_tag(cfg))
    loaded = []

    def fake_load_model(name, revision=None, device="cpu"):
        loaded.append(revision)
        return tiny_model(arch, seed=int(revision.removeprefix("step"))), None

    monkeypatch.setattr(ch, "load_model", fake_load_model)
    return cfg, paths, pool, loaded


@pytest.mark.parametrize("arch", ["neox", "qwen"])
def test_checkpoint_proxy_is_resumable(tmp_path, monkeypatch, arch):
    cfg, paths, pool, loaded = _proxy_setup(tmp_path, monkeypatch, arch)
    out = ch.run_checkpoint_proxy(cfg, tmp_path, ["step1", "step2"], device="cpu")
    path = paths.characterize_dir / "checkpoints.json"
    assert out == {"path": str(path), "computed": ["step1", "step2"], "skipped": [], "revisions": ["step1", "step2"]}
    rec = read_json(path)
    for key in ("experiment", "config_sha256", "provenance", "model", "n_docs", "seq_len", "min_query_pos",
                "link_min_weight", "revisions", "revision_info"):
        assert key in rec, key
    assert sorted(rec["revisions"]) == ["step1", "step2"] and rec["n_docs"] == cfg.eval.char_docs
    assert sorted(rec["revisions"]["step1"]) == ["0", "1", "2"]
    assert rec["revisions"]["step1"]["1"]["r2_dist"] != rec["revisions"]["step2"]["1"]["r2_dist"]
    assert rec["revision_info"]["step2"]["n_layers"] == 3
    # the numbers are those of characterize_model on the experiment's documents
    ids = pool.eval_windows(0, n_docs=cfg.eval.char_docs)
    direct = ch.characterize_model(tiny_model(arch, seed=2), ids, None, cfg.eval.link_min_query_pos,
                                   cfg.eval.link_min_weight, cfg.eval.batch_docs, "cpu")
    for key, values in direct["table"][1].items():
        stored = [as_float(v) for v in rec["revisions"]["step2"]["1"][key]]
        assert np.allclose(stored, values, rtol=1e-12, atol=1e-12, equal_nan=True), key
    # resume: only the new revision is loaded and computed, earlier results stay untouched
    loaded.clear()
    out = ch.run_checkpoint_proxy(cfg, tmp_path, ["step1", "step3", "step2"], device="cpu")
    assert loaded == ["step3"] and out["computed"] == ["step3"] and out["skipped"] == ["step1", "step2"]
    rec2 = read_json(path)
    assert sorted(rec2["revisions"]) == ["step1", "step2", "step3"]
    assert rec2["revisions"]["step1"] == rec["revisions"]["step1"]
    assert rec2["revision_info"]["step1"] == rec["revision_info"]["step1"]
    loaded.clear()
    out = ch.run_checkpoint_proxy(cfg, tmp_path, ["step1"], device="cpu", force=True)
    assert loaded == ["step1"] and out["computed"] == ["step1"] and out["revisions"] == ["step1", "step2", "step3"]
    assert read_json(path)["revisions"]["step1"] == rec["revisions"]["step1"]
    with pytest.raises(ValueError):
        ch.run_checkpoint_proxy(cfg, tmp_path, ["step1", "step1"], device="cpu")
    # results of another config or another token pool are never extended, not even with force
    good = read_json(path)
    assert set(good["pool_sha256"]) == {"train", "stream_val", "eval_docs"}  # the pool on disk is identified
    loaded.clear()
    for key, value in (("config_sha256", "0" * 64), ("pool_sha256", {**good["pool_sha256"], "eval_docs": "0" * 64})):
        write_json(path, {**good, key: value})
        for force in (False, True):
            with pytest.raises(RuntimeError, match=f"{key} differ"):
                ch.run_checkpoint_proxy(cfg, tmp_path, ["step4"], device="cpu", force=force)
    assert loaded == []
    write_json(path, good)
    assert ch.run_checkpoint_proxy(cfg, tmp_path, ["step2"], device="cpu")["skipped"] == ["step2"]


def test_checkpoint_proxy_never_mixes_distance_models(tmp_path, monkeypatch):
    """checkpoints.json records the distance model of its R2 values.  A file of another model,
    or of a version that recorded none (its r2_dist came from the model without g(t), r2_pos and
    r2_key were missing), is never extended, not even with force; before, new revisions were
    added next to the old ones."""
    cfg, paths, _, loaded = _proxy_setup(tmp_path, monkeypatch, "neox")
    ch.run_checkpoint_proxy(cfg, tmp_path, ["step1"], device="cpu")
    path = paths.characterize_dir / "checkpoints.json"
    rec = read_json(path)
    assert rec["distance_model"] == ch.DISTANCE_MODEL
    old = copy.deepcopy(rec)
    del old["distance_model"]
    for row in old["revisions"]["step1"].values():
        del row["r2_pos"], row["r2_key"]
    for stored in (old, {**rec, "distance_model": "one mean per distance of the centred maps"}):
        write_json(path, stored)
        loaded.clear()
        for force in (False, True):
            with pytest.raises(RuntimeError, match="not computed with the current distance model.*move it away"):
                ch.run_checkpoint_proxy(cfg, tmp_path, ["step1", "step2"], device="cpu", force=force)
        assert loaded == [] and read_json(path) == stored
    write_json(path, rec)
    assert ch.run_checkpoint_proxy(cfg, tmp_path, ["step1", "step2"], device="cpu")["computed"] == ["step2"]


@pytest.mark.parametrize("arch", ["neox", "qwen"])
def test_adapter_check_runs_in_float64_and_leaves_the_model_unchanged(arch):
    """The known-answer check compares the library and the adapter in float64 (in float32 they
    round differently, which in the deep layers of Pythia-410m exceeds the tolerance on its own:
    docs/nachtrag.md, 27.12.2026).  The model keeps its float32 weights and carries no hook
    afterwards, and the characterisation records the precision."""
    model = tiny_model(arch, seed=3)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    ids = doc_ids(3, 32)
    layers = list(range(make_adapter(model, 0).geometry.n_layers))
    with ch.exact_matmul():
        check = ch._check_adapters(model, layers, ids[:1], "cpu")
    assert sorted(check) == layers
    # Qwen3's RMSNorm and both rotations compute in float32 inside the library, even in float64
    assert max(check.values()) < (1e-12 if arch == "neox" else 1e-5)
    after = model.state_dict()
    assert after.keys() == before.keys()
    for k, v in before.items():
        assert after[k].dtype == v.dtype and torch.equal(after[k], v), k
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in model.modules())
    res = ch.characterize_model(model, ids, None, 8, 0.3, 2, "cpu")
    assert res["adapter_check"]["dtype"] == "float64"
    assert res["adapter_check"]["rel_err_attn_out"] == [check[layer] for layer in layers]
