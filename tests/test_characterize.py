"""Native head characterisation: distance model, static decomposition, layer rule, stages."""

from __future__ import annotations

import copy
import dataclasses
import json
import math

import numpy as np
import pytest
import torch

from conftest import make_pool, make_session, make_tiny_gptneox, make_tiny_qwen3, tiny_cfg
from dauerfeuer import characterize as ch
from dauerfeuer import measure
from dauerfeuer.adapters import make_adapter
from dauerfeuer.paths import RunPaths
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


def brute_r2(scores: torch.Tensor, key_min: int, query_min: int, folds, sink: bool = False) -> torch.Tensor:
    """Cross-validated R2 ``[H]`` by explicit prediction of every admissible entry.

    ``scores`` ``[N, H, T, T]`` float64.  Cells: the distance ``t - s``; with ``sink`` the key 0
    of every query position is a cell of its own.  Each fold is predicted by the cell means of
    the other fold."""
    N, H, T, _ = scores.shape
    c, mask = centre_by_hand(scores, key_min, query_min)
    idx = torch.arange(T)
    cell = (idx[:, None] - idx[None, :]).clone()
    if sink:
        cell[:, 0] = T + idx
    folds = torch.as_tensor(folds)
    sse, sst = torch.zeros(H, dtype=torch.float64), torch.zeros(H, dtype=torch.float64)
    for f in (0, 1):
        train, test = c[folds != f], c[folds == f]
        pred = torch.zeros(H, T, T, dtype=torch.float64)
        for cid in cell[mask].unique():
            sel = mask & (cell == cid)
            pred[:, sel] = train[:, :, sel].mean((0, 2))[:, None]
        sse += ((test - pred) ** 2)[:, :, mask].sum((0, 2))
        sst += (test ** 2)[:, :, mask].sum((0, 2))
    return 1.0 - sse / sst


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


def test_noise_is_not_explained_by_distance():
    T, H = 40, 2
    maps = torch.randn(12, H, T, T, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    folds = [i % 2 for i in range(12)]
    primary = ch.DistanceR2(H, T, key_min=1, query_min=8)
    everything = ch.DistanceR2(H, T, key_min=0, query_min=1)
    primary.update(maps, folds)
    everything.update(maps, folds)
    for r2 in (primary.r2(), everything.r2(), everything.r2_sink()):
        assert (r2 < 0.01).all() and (r2 > -0.05).all()


def test_sink_column_is_seen_by_the_sink_model_only():
    """Only the sink column carries signal (one value per query position, shared by all documents)."""
    T, H, N = 96, 2, 6
    g = torch.Generator().manual_seed(2)
    maps = torch.zeros(N, H, T, T, dtype=torch.float64)
    maps[:, :, :, 0] = 5.0 * torch.randn(H, T, generator=g, dtype=torch.float64)
    maps += 0.05 * torch.randn(N, H, T, T, generator=g, dtype=torch.float64)
    folds = [i % 2 for i in range(N)]
    acc = ch.DistanceR2(H, T, key_min=0, query_min=1)
    acc.update(maps, folds)
    assert (acc.r2() < 0.15).all()
    assert (acc.r2_sink() > 0.9).all()
    assert torch.allclose(acc.r2(), brute_r2(maps, 0, 1, folds), atol=1e-10)
    assert torch.allclose(acc.r2_sink(), brute_r2(maps, 0, 1, folds, sink=True), atol=1e-10)
    # without the sink key nothing is left to explain
    primary = ch.DistanceR2(H, T, key_min=1, query_min=8)
    primary.update(maps, folds)
    assert (primary.r2().abs() < 0.05).all()


@pytest.mark.parametrize("key_min,query_min", [(1, 6), (0, 1), (0, 5), (1, 1)])
def test_distance_r2_equals_explicit_cross_validation(key_min, query_min):
    """Sufficient statistics == predicting every entry from the other fold's cell means."""
    T, H, N = 17, 3, 5
    g = torch.Generator().manual_seed(3)
    prof = torch.randn(H, T, generator=g, dtype=torch.float64)
    maps = torch.stack([distance_map(prof[h], T) for h in range(H)])[None]
    maps = maps + 0.7 * torch.randn(N, H, T, T, generator=g, dtype=torch.float64)
    maps[:, :, :, 0] += 2.0 * torch.randn(H, T, generator=g, dtype=torch.float64)
    maps[:, 2] = 0.3 * torch.randn(N, T, T, generator=g, dtype=torch.float64)  # one head without structure
    folds = [0, 1, 1, 0, 1]
    acc = ch.DistanceR2(H, T, key_min=key_min, query_min=query_min)
    acc.update(maps, folds)
    assert torch.allclose(acc.r2(), brute_r2(maps, key_min, query_min, folds), atol=1e-10)
    assert torch.allclose(acc.profile(), brute_profile(maps, key_min, query_min), atol=1e-10, equal_nan=True)
    if key_min == 0:
        assert torch.allclose(acc.r2_sink(), brute_r2(maps, key_min, query_min, folds, sink=True), atol=1e-10)
    else:
        with pytest.raises(ValueError):
            acc.r2_sink()
    # the statistics do not depend on how the documents are batched, nor on float32 input
    one_by_one = ch.DistanceR2(H, T, key_min=key_min, query_min=query_min)
    for i in range(N):
        one_by_one.update(maps[i:i + 1], folds[i])
    assert torch.allclose(one_by_one.sum_dist, acc.sum_dist, atol=1e-12)
    assert torch.allclose(one_by_one.r2(), acc.r2(), atol=1e-12)
    single = ch.DistanceR2(H, T, key_min=key_min, query_min=query_min)
    single.update(maps.float(), folds)
    assert torch.allclose(single.r2(), acc.r2(), atol=1e-5)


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
    assert torch.isnan(acc.r2()).all()  # second fold empty: undefined, not a number that looks real
    acc.update(maps[:1], 1)
    assert torch.isfinite(acc.r2()).all()
    flat = ch.DistanceR2(H, T, key_min=1, query_min=4)
    const = torch.ones(2, H, T, T, dtype=torch.float64)
    const[:, 1] = maps[:2, 1]
    flat.update(const, [0, 1])
    r2 = flat.r2()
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
    ref.update({"r2_dist": brute_r2(full, 1, mq, folds), "r2_dist_all": brute_r2(full, 0, 1, folds),
                "r2_dist_sink": brute_r2(full, 0, 1, folds, sink=True), "profile": brute_profile(full, 1, mq)})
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
        for key in ("r2_dist", "r2_dist_all", "r2_dist_sink", "static_r2_dist_mm"):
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
    # rotary scores of constant vectors depend on t - s only: such heads are positional
    assert min(row["r2_dist"]) > ch.POSITIONAL_MIN_R2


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
def _table(r2_by_layer: dict, links: dict | None = None) -> dict:
    return {layer: {"r2_dist": list(r2), "links_per_1k": [(links or {}).get(layer, 1.0)] * len(r2)}
            for layer, r2 in r2_by_layer.items()}


def test_choose_layer_picks_the_balanced_layer():
    table = _table({
        0: [0.9, 0.9, 0.9, 0.0, 0.0, 0.0],   # balanced, but not a candidate (8 layers: candidates 2..5)
        1: [0.3] * 6,
        2: [0.9, 0.0, 0.0, 0.0, 0.0, 0.05],  # 1 positional, 5 content -> 1
        3: [0.9, 0.6, 0.5, 0.1, 0.0, -0.2],  # 3 positional (0.5 counts), 3 content (0.1 counts) -> 3
        4: [0.7, 0.8, 0.3, 0.3, 0.0, 0.0],   # 2 / 2 / 2 mixed -> 2
        5: [0.9] * 6,                         # 6 positional, no content -> 0
        6: [0.9, 0.9, 0.9, 0.0, 0.0, 0.0],
        7: [0.2] * 6,
    })
    out = ch.choose_layer(table, 8)
    assert out["layer"] == 3 and out["score"] == 3 and out["fallback_used"] is False
    assert out["candidate_layers"] == [2, 3, 4, 5]
    assert out["head_classes"] == ["positional"] * 3 + ["content"] * 3
    assert out["fallback_layer_scores"] is None
    assert out["thresholds"]["positional_min_r2"] == 0.5 and out["thresholds"]["content_max_r2"] == 0.1
    assert out["thresholds"]["fallback_positional_min_r2"] is None
    scores = {layer: row["score"] for layer, row in out["layer_scores"].items()}
    assert scores == {0: 3, 1: 0, 2: 1, 3: 3, 4: 2, 5: 0, 6: 3, 7: 0}
    assert out["layer_scores"][4] == {"n_positional": 2, "n_content": 2, "n_mixed": 2, "score": 2,
                                      "links_per_1k_sum": 6.0, "candidate": True}
    assert out["layer_scores"][0]["candidate"] is False
    # the stored JSON (string keys, NaN as text) gives the same decision
    table[1]["r2_dist"][0] = float("nan")
    stored = json.loads(json.dumps({str(k): {m: ["NaN" if v != v else v for v in vals] for m, vals in row.items()}
                                    for k, row in table.items()}))
    again = ch.choose_layer(stored, 8)
    assert again["layer"] == 3 and again["layer_scores"][1]["n_mixed"] == 6  # NaN is neither class


def test_choose_layer_tie_breaks():
    r2 = {layer: [0.9, 0.9, 0.0, 0.0] for layer in range(8)}  # every layer scores 2
    out = ch.choose_layer(_table(r2, {2: 1.0, 3: 5.0, 4: 5.0, 5: 2.0, 7: 50.0}), 8)
    assert out["layer"] == 3 and out["score"] == 2  # most links among the candidates; 3 before 4
    out = ch.choose_layer(_table(r2, {2: 1.0, 3: 5.0, 4: 5.5, 5: 2.0}), 8)
    assert out["layer"] == 4
    out = ch.choose_layer(_table(r2), 8)
    assert out["layer"] == 2  # all equal: the smallest candidate
    r2[5] = [0.9, 0.9, 0.9, 0.0, 0.0, 0.0]
    out = ch.choose_layer(_table(r2, {3: 100.0}), 8)
    assert out["layer"] == 5 and out["score"] == 3  # the score outranks the links


def test_choose_layer_fallback_uses_quartiles():
    # no head is positional (>= 0.5); candidates of 4 layers are 1 and 2
    table = _table({
        0: [0.45, 0.45, 0.0, 0.0],
        1: [0.40, 0.30, 0.20, 0.12],
        2: [0.44, 0.42, 0.11, 0.02],
        3: [0.9, 0.9, 0.0, 0.0],
    }, {1: 9.0, 2: 1.0})
    out = ch.choose_layer(table, 4)
    pooled = np.array([0.40, 0.30, 0.20, 0.12, 0.44, 0.42, 0.11, 0.02])
    lo, hi = np.quantile(pooled, [0.25, 0.75])
    assert out["fallback_used"] is True
    assert out["thresholds"]["fallback_content_max_r2"] == pytest.approx(lo)
    assert out["thresholds"]["fallback_positional_min_r2"] == pytest.approx(hi)
    assert 0.11 < lo < 0.12 and 0.40 < hi < 0.42  # by hand: 0.1175 and 0.405
    # layer 1: nothing above 0.405, nothing below 0.1175 -> 0; layer 2: two and two -> 2
    assert out["fallback_layer_scores"] == {
        1: {"n_positional": 0, "n_content": 0, "n_mixed": 4, "score": 0},
        2: {"n_positional": 2, "n_content": 2, "n_mixed": 0, "score": 2}}
    assert out["layer"] == 2 and out["score"] == 2
    assert out["head_classes"] == ["positional", "positional", "content", "content"]
    # the table for all layers keeps the counts under the fixed thresholds
    assert out["layer_scores"][2] == {"n_positional": 0, "n_content": 1, "n_mixed": 3, "score": 0,
                                      "links_per_1k_sum": 4.0, "candidate": True}
    assert out["layer_scores"][3]["score"] == 2 and out["layer_scores"][3]["candidate"] is False
    # a single qualifying pair is not enough either (score 1 < 2 everywhere): still the fallback
    assert ch.choose_layer(_table({0: [0.3], 1: [0.9, 0.0, 0.3], 2: [0.3, 0.3, 0.3], 3: [0.3]}), 4)["fallback_used"]


def test_choose_layer_refuses_incomplete_tables():
    table = _table({layer: [0.9, 0.0] for layer in (0, 1, 3)})
    with pytest.raises(ValueError, match="candidate layers"):
        ch.choose_layer(table, 4)
    with pytest.raises(ValueError):
        ch.choose_layer(_table({0: [0.9, 0.0]}), 1)
    with pytest.raises(ValueError, match="undefined"):
        ch.choose_layer(_table({layer: [float("nan")] * 2 for layer in range(4)}), 4)


# --------------------------------------------------------------------------- stages
@pytest.mark.parametrize("arch", ["neox", "qwen"])
def test_run_characterization_writes_documented_files(tmp_path, arch):
    sess = make_session(tmp_path, arch=arch)
    out = ch.run_characterization(sess)
    heads_json = sess.paths.characterize_dir / "heads.json"
    profile_npz = sess.paths.characterize_dir / "profile.npz"
    assert out["skipped"] is False and heads_json.exists() and profile_npz.exists()
    rec = read_json(heads_json)
    g = sess.adapter.geometry
    for key in ("experiment", "config_sha256", "provenance", "model", "n_docs", "seq_len", "min_query_pos",
                "link_min_weight", "n_layers", "n_heads", "layers", "table", "choice", "adapter_check", "timing_s"):
        assert key in rec, key
    assert rec["config_sha256"] == sess.sha
    assert rec["n_docs"] == sess.cfg.eval.char_docs == 4 and rec["seq_len"] == 32 and rec["min_query_pos"] == 8
    assert rec["layers"] == [0, 1, 2] and sorted(rec["table"]) == ["0", "1", "2"]
    metrics = {"r2_dist", "r2_dist_all", "r2_dist_sink", "attn_sink", "attn_prev", "attn_self", "attn_entropy",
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
    choice = ch.choose_layer(rec["table"], rec["n_layers"])
    assert rec["choice"]["layer"] == choice["layer"] == out["layer"] and choice["layer"] in (0, 1)
    assert rec["choice"]["head_classes"] == choice["head_classes"] and out["score"] == choice["score"]
    # idempotent: nothing is recomputed or rewritten without force
    stamp = (heads_json.stat().st_mtime_ns, profile_npz.stat().st_mtime_ns)
    again = ch.run_characterization(sess)
    assert again["skipped"] is True and again["layer"] == out["layer"]
    assert (heads_json.stat().st_mtime_ns, profile_npz.stat().st_mtime_ns) == stamp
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


@pytest.mark.parametrize("arch", ["neox", "qwen"])
def test_checkpoint_proxy_is_resumable(tmp_path, monkeypatch, arch):
    cfg = tiny_cfg()
    paths = RunPaths.make(tmp_path, cfg.name)
    pool = make_pool(seq_len=cfg.data.seq_len, eval_len=cfg.data.eval_min_tokens, n_docs=cfg.data.eval_docs,
                     n_val=cfg.data.stream_val_seqs, n_train=cfg.data.train_tokens // cfg.data.seq_len)
    pool.save(paths.data_root / data_tag(cfg))
    loaded = []

    def fake_load_model(name, revision=None, device="cpu"):
        loaded.append(revision)
        return tiny_model(arch, seed=int(revision.removeprefix("step"))), None

    monkeypatch.setattr(ch, "load_model", fake_load_model)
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
