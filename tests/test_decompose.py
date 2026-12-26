"""Dense-block decomposition: every stored number is recomputed here from first principles on
tiny models (both architectures), plus exact cases with a known answer."""

from __future__ import annotations

import inspect
import itertools
import math
import os
import re
import sys
import types
import zlib

import numpy as np
import pytest
import torch

from conftest import make_arm_weights, make_session, make_tiny_gptneox, make_tiny_qwen3, tiny_cfg
from dauerfeuer import characterize, credit, measure, neurons, precision
from dauerfeuer import decompose as dc
from dauerfeuer.adapters import make_adapter
from dauerfeuer.characterize import DistanceR2
from dauerfeuer.neurons import save_folded
from dauerfeuer.utils import as_float, atomic_save_npz, read_json, sha256_file, write_json

SIDES = ("q", "k")
NO_DENSE = "no dense neuron under this definition: its stages hold the intact arm's values"
NO_DENSE_PRIMARY = "no dense neuron under the primary definition"


# --------------------------------------------------------------------------- helpers
def acts(side, x):
    """ReLU activations [B, T, H, M], written out (not via FoldedSide)."""
    return torch.relu(torch.einsum("btm,hnm->bthn", x, side.W) + side.b)


def raw_side(side, x, keep=None, add=None):
    """Raw queries / keys [B, T, H, d]: neurons (optionally masked) + dense path + additive term."""
    z = acts(side, x)
    if keep is not None:
        z = z * keep
    out = torch.einsum("bthn,hnd->bthd", z, side.dec)
    path = side.dense_path(x)
    if path is not None:
        out = out + path
    return out if add is None else out + add


def kl_rows(logp_ref, logp):
    """KL(ref || other) per query for causal log-patterns [..., T, T], float64."""
    a = logp_ref.double() - torch.logsumexp(logp_ref.double(), -1, keepdim=True)
    b = logp.double() - torch.logsumexp(logp.double(), -1, keepdim=True)
    p = a.exp()
    return torch.where(p > 0, p * (a - b), torch.zeros_like(p)).sum(-1)


def kl_tokens(logits_ref, logits):
    lp, lq = torch.log_softmax(logits_ref.double(), -1), torch.log_softmax(logits.double(), -1)
    return (lp.exp() * (lp - lq)).sum(-1)


def hooked_logits(sess, ids, out):
    with sess.adapter.replaced(lambda x: out):
        return sess.model(input_ids=ids, use_cache=False).logits.float()


def write_eval_npz(sess, seed, arm, folded, random_credit=None):
    """An evaluation file as the evaluation stage would write it: firing rates of every offset
    and of the held-out stream computed directly, credit from the credit kernel on the strong
    links (or random positive credit from the generator ``random_credit``)."""
    cfg, ad, pool = sess.cfg, sess.adapter, sess.pool
    g = ad.geometry
    offsets = list(cfg.data.eval_offsets)
    rate = {s: np.zeros((len(offsets), folded.side(s).n_heads, folded.side(s).n_neurons), np.float32) for s in SIDES}
    for oi, off in enumerate(offsets):
        x = ad.capture_x(sess.model, pool.eval_windows(off))
        for s in SIDES:
            rate[s][oi] = (folded.side(s).acts(x) > 0).double().mean((0, 1)).numpy()
    x_stream = ad.capture_x(sess.model, pool.stream_val_ids())
    stream = {s: (folded.side(s).acts(x_stream) > 0).double().mean((0, 1)).numpy().astype(np.float32) for s in SIDES}
    n_docs = pool.n_docs
    cq = np.zeros((n_docs, g.n_q_heads, folded.q.n_neurons), np.float32)
    ck = np.zeros((n_docs, g.n_k_heads, folded.k.n_neurons), np.float32)
    n_links = np.zeros((n_docs, g.n_q_heads), np.int32)
    nat = measure.native_pass(sess.model, ad, pool.eval_windows(0))
    links = measure.strong_links(nat["logp"], cfg.eval.link_min_weight, cfg.eval.link_min_query_pos,
                                 cfg.eval.link_exclude_key0)
    att = folded.attend(ad, nat["x"])
    zq, zk = folded.q.forward_parts(nat["x"])[0], folded.k.forward_parts(nat["x"])[0]
    for b in range(n_docs):
        for h in range(g.n_q_heads):
            sel = links[(links[:, 0] == b) & (links[:, 1] == h)]
            n_links[b, h] = len(sel)
            if not len(sel):
                continue
            kh = g.q_to_k[h]
            q_den = None if att["q_denom"] is None else att["q_denom"][b, :, h]
            k_den = None if att["k_denom"] is None else att["k_denom"][b, :, kh]
            met = credit.link_metrics(credit.link_pair_matrix(ad, folded, h, zq[b, :, h], zk[b, :, kh], q_den, k_den,
                                                              sel[:, 2], sel[:, 3]))
            cq[b, h] += met["cq"].sum(0).numpy()
            ck[b, kh] += met["ck"].sum(0).numpy()
    if random_credit is not None:
        cq = random_credit.uniform(0.5, 1.5, cq.shape).astype(np.float32)
        ck = random_credit.uniform(0.5, 1.5, ck.shape).astype(np.float32)
    arrays = {"rate_q": rate["q"], "rate_k": rate["k"], "rate_q_stream": stream["q"], "rate_k_stream": stream["k"],
              "credit_q_doc": cq, "credit_k_doc": ck, "n_links_doc_head": n_links}
    atomic_save_npz(sess.paths.eval_npz(seed, arm), **arrays)
    return arrays


def store(sess, seed, arm, folded):
    save_folded(str(sess.paths.weights(seed, arm)), folded, {"arm": arm, "seed": str(seed)})


def load_npz(path):
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def numbers(values):
    """JSON list (NaN stored as string) -> float array."""
    return np.asarray([as_float(v) for v in values], dtype=np.float64)


def expected_definitions(cfg):
    """The definitions of "dense", written out by hand from the config: (name, rate source, tau)
    with the source an offset of the evaluation windows or "stream"."""
    primary = cfg.eval.dense_primary
    out = [("primary", 0, primary)]
    out += [(f"thr{int(round(100 * tau))}", 0, tau) for tau in cfg.eval.dense_thresholds if tau != primary]
    out += [(f"win{off}", off, primary) for off in cfg.data.eval_offsets if off != 0]
    out.append(("stream", "stream", primary))
    return out


def masks_by_hand(eval_arrays, cfg):
    """{side: [n_def, H, M]}: the stored float32 rates of each definition's source, read as
    float64, against its threshold."""
    offsets = list(cfg.data.eval_offsets)
    out = {}
    for s in SIDES:
        rows = []
        for _, source, tau in expected_definitions(cfg):
            rate = (eval_arrays[f"rate_{s}_stream"] if source == "stream"
                    else eval_arrays[f"rate_{s}"][offsets.index(source)])
            rows.append(rate.astype(np.float64) >= tau)
        out[s] = np.stack(rows)
    return out


def computed_by_hand(n_def, n_stage):
    """[n_def, 3, 1 + n_stage]: the primary definition everything; every other one scope both
    with the intact column and the stages none, mean, r* (no lin)."""
    out = np.zeros((n_def, 3, 1 + n_stage), dtype=bool)
    out[0] = True
    out[1:, 0, :n_stage] = True
    return out


SCENARIOS = {
    # name: (architecture, arm, dense thresholds, ranks, documents per batch, neighbour draws per pass)
    "neox": ("neox", "A2", [0.2, 0.5], [1, 4], 3, 2),  # untrained budget arm as it is: few dense neurons
    "qwen": ("qwen", "A2", [0.1, 0.2, 0.5], [1, 2, 4, 8], 5, 3),  # the documented default layout
    "neox_dense": ("neox", "A2dense", [0.2], [2, 8], 5, 8),  # ica_identity start: most neurons are dense
    "qwen_path": ("qwen", "A4r2", [0.2], [1], 5, 8),  # an arm with a dense path (static bias + rank-2 map)
}


def full_run(tmp_path, name):
    """A complete decomposition on a tiny model, under every definition the config derives
    (offsets 0, 16, 32 and the stream).

    neox        the untrained budget arm as it is (a few naturally dense neurons, none above
                50 %), credit from the credit kernel: only some heads find neighbour sets
    qwen        two neurons per head and side made dense by a bias shift (one of them above
                50 %), random positive credit: every draw is fully matched
    neox_dense  the ica_identity arm as it is: blocks of more than eight neurons per head (all
                ranks truncate) with almost all of the credit: the target is half the rest's
                credit, most blocks find no set, most dense credit stays uncovered
    qwen_path   a cap arm with a non-zero dense path (nine logit blocks) and the bias shift of
                qwen: about half of its neurons are dense, blocks with more than a third of
                their head's credit, matched at half the rest's credit in every draw

    neox runs the five documents in two batches (the others in one); neox and qwen run the
    four neighbour draws in two passes, the second one without a full-model measurement."""
    arch, arm, taus, ranks, batch_docs, chunk = SCENARIOS[name]
    cfg = tiny_cfg(seeds=(0,))
    cfg.eval.dense_thresholds, cfg.eval.rrr_ranks, cfg.eval.batch_docs = list(taus), list(ranks), batch_docs
    sess = make_session(tmp_path, arch, cfg=cfg)
    folded = make_arm_weights(sess, 0, cfg.arm(arm), save=False)
    if arch == "qwen":
        gen = torch.Generator().manual_seed(5)
        for side in (folded.q, folded.k):
            side.b[:, 0] += 1.0
            side.b[:, 1] += 2.5
            if name == "qwen_path":  # an untrained dense path is exactly zero: give it content
                side.dp_bias.copy_(0.5 * torch.randn(side.dp_bias.shape, generator=gen))
                side.dp_B.copy_(0.5 * torch.randn(side.dp_B.shape, generator=gen))
    store(sess, 0, arm, folded)
    stored = write_eval_npz(sess, 0, arm, folded,
                            random_credit=np.random.default_rng(3) if arch == "qwen" else None)
    default_chunk = dc.NEIGHBOR_CHUNK
    dc.NEIGHBOR_CHUNK = chunk  # bounds memory only: the results must not depend on it
    try:
        res = dc.decompose_arm(sess, 0, arm)
    finally:
        dc.NEIGHBOR_CHUNK = default_chunk
    ad, pool = sess.adapter, sess.pool
    ids = pool.eval_windows(0)
    nat = measure.native_pass(sess.model, ad, ids)
    xs = load_npz(sess.paths.xstats_npz)
    stream_x = ad.capture_x(sess.model, pool.stream_val_ids())
    stream_z = {s: acts(folded.side(s), stream_x).reshape(-1, folded.side(s).n_heads, folded.side(s).n_neurons)
                .double().numpy() for s in SIDES}
    return types.SimpleNamespace(
        name=name, arch=arch, arm=arm, sess=sess, cfg=cfg, folded=folded, eval=stored, res=res,
        npz=load_npz(sess.paths.decompose_npz(0, arm)), ids=ids, nat=nat, x=nat["x"],
        x_mean=torch.from_numpy(xs["mean"]).float(), xstats=xs, stream_x=stream_x, stream_z=stream_z,
        taus=list(taus), ranks=list(ranks), stages=dc.stage_names(ranks),
        def_names=[d[0] for d in expected_definitions(cfg)])


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    cache = {}

    def get(name):
        if name not in cache:
            cache[name] = full_run(tmp_path_factory.mktemp(f"decompose_{name}"), name)
        return cache[name]

    return get


@pytest.fixture(params=list(SCENARIOS))
def run(request, runs):
    return runs(request.param)


def direct_regression(run, side_name, head, mask, ridge):
    """Ridge regression of the block output on the layer input, straight from the raw stream
    tokens in float64 numpy: returns mu [d], B [m, d], S = B^T cov_xx B [d, d], cov_yy [d, d]."""
    side = run.folded.side(side_name)
    m = run.stream_x.shape[-1]
    X = run.stream_x.reshape(-1, m).double().numpy()
    Y = (run.stream_z[side_name][:, head] * mask[None, :]) @ side.dec[head].double().numpy()
    Xc, mu = X - X.mean(0), Y.mean(0)
    Yc = Y - mu
    cov_xx, cov_xy, cov_yy = Xc.T @ Xc / len(X), Xc.T @ Yc / len(X), Yc.T @ Yc / len(X)
    B = np.linalg.solve(cov_xx + ridge * np.trace(cov_xx) / m * np.eye(m), cov_xy)
    return mu, B, B.T @ cov_xx @ B, cov_yy


def rank_r(B, S, r):
    """Rank-r truncation B V_r V_r^T with the top-r eigenvectors of S."""
    _, vec = np.linalg.eigh(S)
    V = vec[:, ::-1][:, :r]
    return B @ V @ V.T


def walk_once(credit_head, order, target, tol):
    """One attempt of the preregistered walk, written out: add the neurons of ``order`` one by
    one until the credit reaches or passes ``target``; of the last prefix below and the first at
    or above, take the closer one (the one at or above on a tie); all of them if even all stay
    below.  Returns (the taken neurons, their credit, accepted = not empty and within
    ``target * (1 +- tol)``)."""
    total = before = 0.0
    n = 0
    while n < len(order) and total < target:
        before, total, n = total, total + credit_head[order[n]], n + 1
    if total < target:
        take, value = n, total
    elif target - before < total - target:
        take, value = n - 1, before
    else:
        take, value = n, total
    return list(order[:take]), value, take > 0 and target * (1 - tol) <= value <= target * (1 + tol)


def reference_neighbor_sets(credit, dense, rate, n_draws, tol, seed, arm, attempts=200):
    """The neighbour draws as the preregistration and the module docstring describe them,
    written out without the module: draw ``j`` has one generator
    ``np.random.default_rng([seed, crc32(arm), j])``, used for the query heads 0.., then the key
    heads 0..; a head with a dense block and credit gets the target ``min(c_D, 0.5 * c_S)``
    (none if it is not positive); its candidates are the non-dense neurons with a rate above 0
    in ascending index order; every attempt walks one permutation of them (:func:`walk_once`),
    up to ``attempts``; when all candidates together stay below the target, the first attempt
    decides (every order ends with the same set).  ``credit[side]`` ``[H, M]`` within-head
    shares (NaN rows: no credit), ``dense`` / ``rate`` ``[H, M]``.  Returns {side: [n_draws, H,
    M] bool}."""
    out = {s: np.zeros((n_draws,) + dense[s].shape, dtype=bool) for s in SIDES}
    tag = zlib.crc32(arm.encode("utf-8"))
    for j in range(n_draws):
        rng = np.random.default_rng([seed, tag, j])
        for s in SIDES:
            for h in range(dense[s].shape[0]):
                c, d = np.asarray(credit[s][h], dtype=np.float64), dense[s][h]
                if not d.any() or not np.isfinite(c).all():
                    continue
                target = min(c[d].sum(), 0.5 * c[~d].sum())
                if not target > 0:
                    continue
                cand = [i for i in range(len(c)) if not d[i] and rate[s][h][i] > 0]
                for _ in range(attempts):
                    order = [cand[i] for i in rng.permutation(len(cand))]
                    taken, value, accepted = walk_once(c, order, target, tol)
                    if accepted:
                        out[s][j, h, taken] = True
                        break
                    if value < target and len(taken) == len(order):  # all below: no order helps
                        break
    return out


# --------------------------------------------------------------------------- files
def test_output_files_have_the_documented_keys_and_shapes(run):
    res, npz, cfg = run.res, run.npz, run.cfg
    g = run.sess.adapter.geometry
    n_docs, T, Hq, Hk, M = 5, 32, g.n_q_heads, g.n_k_heads, 2 * g.d_head
    stages, n_fit, names = run.stages, len(run.ranks) + 1, run.def_names
    n_stage, n_def = len(stages), len(names)
    assert names == {"neox": ["primary", "thr50", "win16", "win32", "stream"],
                     "qwen": ["primary", "thr10", "thr50", "win16", "win32", "stream"],
                     "neox_dense": ["primary", "win16", "win32", "stream"],
                     "qwen_path": ["primary", "win16", "win32", "stream"]}[run.name]
    if run.name == "qwen":  # the layout as documented for the default configuration: six definitions
        assert stages == ["none", "mean", "r1", "r2", "r4", "r8", "lin"] and run.taus == [0.1, 0.2, 0.5]
    assert res == read_json(run.sess.paths.decompose_json(0, run.arm))
    assert set(res) == {"experiment", "config_sha256", "pool_sha256", "provenance", "weights_sha256",
                        "eval_npz_sha256", "code_sha256", "npz_sha256", "xstats_sha256", "seed", "arm",
                        "definitions", "primary_definition", "stages", "scopes", "n_docs", "seq_len",
                        "n_stream_tokens", "rate_guard_max_abs_diff", "blocks", "layer", "intact", "per_head_attn",
                        "fit", "neighbors", "blocks_logit", "skipped", "timing_s", "timing_parts_s"}
    # the inputs and the companion file the result belongs to
    paths = run.sess.paths
    assert res["weights_sha256"] == sha256_file(paths.weights(0, run.arm))
    assert res["eval_npz_sha256"] == sha256_file(paths.eval_npz(0, run.arm))
    assert res["npz_sha256"] == sha256_file(paths.decompose_npz(0, run.arm))
    assert res["xstats_sha256"] == sha256_file(paths.xstats_npz)
    modules = {"dauerfeuer.decompose", "dauerfeuer.rrr", "dauerfeuer.measure", "dauerfeuer.neurons",
               "dauerfeuer.characterize", "dauerfeuer.precision", "dauerfeuer.adapters.base",
               type(run.sess.adapter).__module__}
    assert set(res["code_sha256"]) == modules
    for name, digest in res["code_sha256"].items():
        assert digest == sha256_file(inspect.getsourcefile(sys.modules[name])), name
    assert (res["seed"], res["arm"], res["n_docs"], res["primary_definition"]) == (0, run.arm, n_docs, "primary")
    assert res["seq_len"] == T and res["n_stream_tokens"] == run.stream_x.shape[0] * run.stream_x.shape[1] == 192
    assert set(res["timing_parts_s"]) == {"rates", "fit", "damage", "neighbors", "total"}
    assert res["stages"] == stages and res["scopes"] == ["both", "q", "k"]
    assert isinstance(res["timing_s"], float)
    # the definitions: name, rate source and threshold, in the order of the arrays
    assert [d["name"] for d in res["definitions"]] == names
    for entry, (name, source, tau) in zip(res["definitions"], expected_definitions(cfg)):
        assert set(entry) == {"name", "source", "tau", "same_set_as"}
        assert entry["source"] == ("stream" if source == "stream" else f"offset:{source}")
        assert entry["tau"] == tau
    assert set(res["blocks"]) == set(res["layer"]) == set(res["per_head_attn"]) == set(names)
    for i, name in enumerate(names):
        for s, H in (("q", Hq), ("k", Hk)):
            block = res["blocks"][name][s]
            assert len(block["n_dense_head"]) == H and len(block["credit_head"]) == H
        # the primary definition: every scope and stage; every other one: scope both, no lin
        want_scopes = {"both", "q", "k"} if i == 0 else {"both"}
        want_stages = stages if i == 0 else stages[:-1]
        assert set(res["layer"][name]) == want_scopes
        for scope in want_scopes:
            assert list(res["layer"][name][scope]) == sorted(want_stages)  # JSON objects are stored with sorted keys
            for st in want_stages:
                assert set(res["layer"][name][scope][st]) == {"kl_next", "kl_attn", "kl_next_vs_intact",
                                                              "kl_attn_vs_intact"}
        assert set(res["per_head_attn"][name]) == set(want_stages)
        assert all(len(v) == Hq for v in res["per_head_attn"][name].values())
    assert {"kl_next", "kl_attn"} <= set(res["intact"])
    for s, H in (("q", Hq), ("k", Hk)):
        for kind in ("r2_in", "r2_out"):
            assert set(res["fit"][s][kind]) == set(stages[2:])
            assert all(len(v) == H for v in res["fit"][s][kind].values())
        assert len(res["neighbors"]["matched_frac"][s]) == H
        assert set(res["neighbors"]["fit"][s]["r2_out"]) == set(stages[2:])
    nb = res["neighbors"]
    assert set(nb) == {"n_draws", "n_draws_logits", "n_matched", "matched_frac", "target_ratio", "credit_ratio_mean",
                       "n_zero_credit_mean", "block_credit", "uncovered_share", "uncovered_blocks",
                       "uncovered_damage_share", "dense_damage_head", "fully_matched",
                       "n_draws_fully_matched", "n_draws_head", "layer", "per_head_attn", "fit"}
    assert (nb["n_draws"], nb["n_draws_logits"]) == (cfg.eval.neighbor_sets, cfg.eval.neighbor_sets_logits) == (4, 2)
    for s, H in (("q", Hq), ("k", Hk)):
        for key in ("n_matched", "block_credit", "target_ratio", "credit_ratio_mean", "n_zero_credit_mean"):
            assert len(nb[key][s]) == H, key
        # the blocks without a comparison set: head indices of that side, ascending
        assert nb["uncovered_blocks"][s] == sorted(set(nb["uncovered_blocks"][s]))
        assert all(isinstance(h, int) and 0 <= h < H for h in nb["uncovered_blocks"][s])
    assert set(nb["uncovered_blocks"]) == {"q", "k"}
    assert len(nb["dense_damage_head"]) == Hq and all(isinstance(v, float) for v in nb["dense_damage_head"])
    assert nb["uncovered_damage_share"] is None or isinstance(nb["uncovered_damage_share"], float)
    assert set(nb["layer"]) == set(stages[:-1])
    for entry in nb["layer"].values():
        assert set(entry) == {"kl_attn_draws", "kl_attn_mean_over_draws", "kl_next_draws"}
        assert len(entry["kl_attn_draws"]) == 4 and len(entry["kl_next_draws"]) == 2
    blocks = (["dd", "ds", "dp", "sd", "ss", "sp", "pd", "ps", "pp"] if run.name == "qwen_path"
              else ["dd", "ds", "sd", "ss"])
    n_block = len(blocks)
    assert res["blocks_logit"]["block_names"] == blocks
    assert set(res["blocks_logit"]) == {"block_names", "n_docs", "identity_max_rel_err", "per_head", "neighbors"}
    # the arm's own distance R2 of the full and the native map is not repeated among the neighbours
    assert set(res["blocks_logit"]["per_head"]) == {"cov_share", "var_ratio", "r2_dist", "r2_dist_full",
                                                    "r2_dist_native"}
    assert set(res["blocks_logit"]["neighbors"]) == {"cov_share", "var_ratio", "r2_dist", "n_draws_head"}
    for part in ("per_head", "neighbors"):
        entry = res["blocks_logit"][part]
        for key in ("cov_share", "var_ratio", "r2_dist"):
            assert set(entry[key]) == set(blocks) and all(len(v) == Hq for v in entry[key].values())
    assert len(res["blocks_logit"]["per_head"]["r2_dist_full"]) == Hq
    assert len(res["blocks_logit"]["per_head"]["r2_dist_native"]) == Hq
    assert len(res["blocks_logit"]["neighbors"]["n_draws_head"]) == Hq

    shapes = {
        "kl_next_doc": (n_def, 3, n_stage + 1, n_docs), "kl_attn_doc_head": (n_def, 3, n_stage + 1, n_docs, Hq),
        "kl_next_vs_intact_doc": (n_def, 3, n_stage + 1, n_docs),
        "kl_attn_vs_intact_doc_head": (n_def, 3, n_stage + 1, n_docs, Hq), "computed": (n_def, 3, n_stage + 1),
        "kl_next_tok_none": (n_docs, T), "kl_next_tok_mean": (n_docs, T), "kl_attn_tok_none": (n_docs, T),
        "kl_attn_tok_mean": (n_docs, T), "kl_next_tok_intact": (n_docs, T), "kl_attn_tok_intact": (n_docs, T),
        "nb_kl_attn_doc_head": (4, n_stage - 1, n_docs, Hq), "nb_kl_next_doc": (2, n_stage - 1, n_docs),
        "nb_credit_ratio_q": (4, Hq), "nb_credit_ratio_k": (4, Hk), "nb_size_q": (4, Hq), "nb_size_k": (4, Hk),
        "nb_target_ratio_q": (Hq,), "nb_target_ratio_k": (Hk,), "nb_n_zero_credit_q": (4, Hq),
        "nb_n_zero_credit_k": (4, Hk),
        "nb_mask_q": (4, Hq, M), "nb_mask_k": (4, Hk, M), "nb_valid_head": (4, Hq), "nb_covered_head": (4, Hq),
        "nb_fully_matched": (4,),
        "nb_r2_out_q": (4, n_fit, Hq), "nb_r2_out_k": (4, n_fit, Hk),
        "r2_in_q": (n_fit, Hq), "r2_in_k": (n_fit, Hk), "r2_out_q": (n_fit, Hq), "r2_out_k": (n_fit, Hk),
        "mu_q": (Hq, g.d_head), "mu_k": (Hk, g.d_head),
        "dense_mask_q": (n_def, Hq, M), "dense_mask_k": (n_def, Hk, M),
        "blk_cov_share": (n_block, Hq), "blk_var_ratio": (n_block, Hq), "blk_r2_dist": (n_block, Hq),
        "blk_r2_dist_full": (Hq,), "blk_r2_dist_native": (Hq,),
        "nb_blk_cov_share": (2, n_block, Hq), "nb_blk_var_ratio": (2, n_block, Hq),
        "nb_blk_r2_dist": (2, n_block, Hq),
        "def_names": (n_def,), "def_source": (n_def,), "def_tau": (n_def,),
        "stage_names": (n_stage + 1,), "scope_names": (3,), "nb_stage_names": (n_stage - 1,),
        "fit_stage_names": (n_fit,), "block_names": (n_block,),
    }
    for r in run.ranks:
        shapes.update({f"rrr_A_q_r{r}": (Hq, r, g.d_model), f"rrr_V_q_r{r}": (Hq, g.d_head, r),
                       f"rrr_A_k_r{r}": (Hk, r, g.d_model), f"rrr_V_k_r{r}": (Hk, g.d_head, r)})
    assert set(npz) == set(shapes)  # nothing undocumented, nothing missing
    for key, shape in shapes.items():
        assert npz[key].shape == shape, (key, npz[key].shape)
    for key in ("kl_next_doc", "kl_attn_doc_head", "nb_kl_attn_doc_head", f"rrr_A_q_r{run.ranks[0]}", "mu_k",
                "kl_next_tok_none", "nb_credit_ratio_q", "nb_target_ratio_k"):
        assert npz[key].dtype == np.float32, key
    assert npz["nb_size_q"].dtype == np.int16 and npz["nb_n_zero_credit_k"].dtype == np.int16
    assert npz["dense_mask_q"].dtype == bool and npz["nb_mask_k"].dtype == bool and npz["computed"].dtype == bool
    assert npz["nb_covered_head"].dtype == bool and npz["nb_valid_head"].dtype == bool
    assert npz["def_tau"].dtype == np.float64 and npz["def_names"].dtype.kind == "U"
    # the axes: definitions, the intact arm first on the stage axis, then the stages
    assert npz["def_names"].tolist() == names
    assert npz["stage_names"].tolist() == ["intact"] + stages
    assert npz["scope_names"].tolist() == ["both", "q", "k"]
    assert npz["nb_stage_names"].tolist() == stages[:-1] and npz["fit_stage_names"].tolist() == stages[2:]
    assert npz["block_names"].tolist() == blocks
    assert np.array_equal(npz["computed"], computed_by_hand(n_def, n_stage))


def test_dense_sets_are_the_stored_rates_of_each_definition(run):
    npz, res, cfg = run.npz, run.res, run.cfg
    defs = expected_definitions(cfg)
    assert npz["def_source"].tolist() == [("stream" if src == "stream" else f"offset:{src}") for _, src, _ in defs]
    assert npz["def_tau"].tolist() == [tau for *_, tau in defs]
    masks = masks_by_hand(run.eval, cfg)
    for s in SIDES:
        assert np.array_equal(npz[f"dense_mask_{s}"], masks[s])
    # definitions with the same dense set on both sides share the first one's numbers
    n_def = len(defs)
    same = [next((j for j in range(i) if all(np.array_equal(masks[s][i], masks[s][j]) for s in SIDES)), None)
            for i in range(n_def)]
    assert [d["same_set_as"] for d in res["definitions"]] == [None if j is None else run.def_names[j] for j in same]
    with np.errstate(invalid="ignore"):
        share = {s: run.eval[f"credit_{s}_doc"].astype(np.float64).sum(0) for s in SIDES}
        share = {s: share[s] / share[s].sum(1, keepdims=True) for s in SIDES}
    for i, name in enumerate(run.def_names):
        block = res["blocks"][name]
        assert block["n_dense"] == int(masks["q"][i].sum() + masks["k"][i].sum())
        for s in SIDES:
            assert block[s]["n_dense_head"] == masks[s][i].sum(1).tolist() and block[s]["n_dense"] == masks[s][i].sum()
            np.testing.assert_allclose(numbers(block[s]["credit_head"]), (share[s] * masks[s][i]).sum(1), rtol=1e-9,
                                       atol=1e-12, equal_nan=True)
    assert res["rate_guard_max_abs_diff"] <= 1e-3
    # the scenarios really are what the tests below rely on
    assert masks["q"][0].any() and masks["k"][0].any()
    no_dense = [name for i, name in enumerate(run.def_names) if not (masks["q"][i].any() or masks["k"][i].any())]
    definition_skips = {key: why for key, why in res["skipped"].items() if key in run.def_names}
    assert definition_skips == dict.fromkeys(no_dense, NO_DENSE)
    if run.name == "neox":  # nothing fires on half of the tokens: thr50 has no block (test below)
        assert "thr50" in no_dense
    else:
        assert no_dense == []
    if run.name == "neox_dense":  # every rank up to 8 truncates
        assert masks["q"][0].sum(1).min() > 8 and masks["k"][0].sum(1).min() > 8
        assert not masks["q"][0].all(1).any() and not masks["k"][0].all(1).any()


def expected_skips(res, eval_arrays, npz, cfg):
    """Every entry ``skipped`` must have, derived from the evaluation arrays, the stored dense
    masks, the stored neighbour ratios and the stored per-head attention KL alone: {key: the
    exact text (str), None (any text), the heads the text names (list) or the heads with the
    cause of each (dict)}."""
    out = {}
    side_name = {"q": "query", "k": "key"}
    for i, name in enumerate(npz["def_names"].tolist()):
        has = {s: npz[f"dense_mask_{s}"][i].any() for s in SIDES}
        if not (has["q"] or has["k"]):
            out[name] = NO_DENSE
        elif i == 0:
            for s in SIDES:
                if not has[s]:
                    out[f"primary/{s}"] = (f"no dense neuron on the {side_name[s]} side: scope {s} holds the intact "
                                           "arm's values")
    p = {s: eval_arrays[f"credit_{s}_doc"].astype(np.float64).sum(0) for s in SIDES}  # [H, M]
    for s in SIDES:
        no_credit = p[s].sum(1) == 0
        if no_credit.any():
            out[f"credit/{s}"] = np.flatnonzero(no_credit).tolist()
    dense_p = {s: npz[f"dense_mask_{s}"][0] for s in SIDES}
    any_dense = dense_p["q"].any() or dense_p["k"].any()
    n_draws, n_logit = cfg.eval.neighbor_sets, min(cfg.eval.neighbor_sets_logits, cfg.eval.neighbor_sets)
    n_block_docs = min(cfg.eval.block_docs, res["n_docs"])
    if not any_dense:
        out["neighbors"] = out["blocks_logit"] = NO_DENSE_PRIMARY
        return out
    T = res["seq_len"]
    if n_block_docs == 0:
        out["blocks_logit"] = "eval.block_docs is 0"
    elif cfg.eval.link_min_query_pos >= T:
        out["blocks_logit"] = None
    else:
        if n_block_docs < 2:
            out["blocks_logit/r2_dist"] = None
        vanished = ~np.isfinite(npz["blk_cov_share"]).all(0)
        if vanished.any():
            out["blocks_logit/heads"] = np.flatnonzero(vanished).tolist()
    if n_draws == 0:
        out["neighbors"] = "eval.neighbor_sets is 0"
        return out
    if n_logit == 0:
        out["neighbors_logits"] = "eval.neighbor_sets_logits is 0"
    for s in SIDES:
        matched = np.isfinite(npz[f"nb_credit_ratio_{s}"]).any(0)
        never = dense_p[s].any(1) & ~matched
        causes = {}
        for h in np.flatnonzero(never):
            c_d, c_s = p[s][h][dense_p[s][h]].sum(), p[s][h][~dense_p[s][h]].sum()
            causes[int(h)] = ("no credit in the head" if c_d + c_s == 0 else "no credit in the block" if c_d == 0
                              else "the block holds all of the head's credit" if c_s == 0
                              else "no set of firing non-dense neurons within the tolerance of the target credit")
        if causes:
            out[f"neighbors/{s}"] = causes
    full = npz["nb_fully_matched"]
    if not full.any():
        out["neighbors/layer"] = None
    elif n_logit and not full[:n_logit].any():
        out["neighbors/layer_next"] = None
    kl = npz["kl_attn_doc_head"][0, 0].astype(np.float64)  # primary definition, scope both
    with np.errstate(invalid="ignore"):
        damage = (kl[1] - kl[0]).mean(0)  # S_h: stage none minus the intact arm
    if not np.isfinite(damage).all():  # the share of the damage is unknown
        out["neighbors/damage"] = np.flatnonzero(~np.isfinite(damage)).tolist()
    elif not np.maximum(damage, 0.0).sum() > 0:  # the share of the damage has the denominator 0
        out["neighbors/damage"] = ("no query head has a positive damage S_h of the dense removal: the denominator of "
                                   "uncovered_damage_share is 0, the share is null")
    return out


def check_skips(skipped, expected):
    """``skipped`` has exactly the keys of ``expected``, the fixed texts, and names exactly its
    heads and causes."""
    assert set(skipped) == set(expected), (sorted(skipped), sorted(expected))
    for key, want in expected.items():
        if isinstance(want, str):
            assert skipped[key] == want, (key, skipped[key])
        elif isinstance(want, list):
            assert ("heads " + str(want) + " ") in skipped[key], (key, skipped[key])
        elif isinstance(want, dict):
            named = [int(h) for h in re.findall(r"head (\d+) \(", skipped[key])]
            assert named == sorted(want), (key, skipped[key])
            for h, cause in want.items():
                assert f"head {h} ({cause})" in skipped[key], (key, skipped[key])


def test_skip_reasons_follow_from_the_inputs(run):
    """Everything that could not be computed has its entry in ``skipped``, nothing else has one;
    the entries are derived here from the inputs and the stored masks and sets."""
    expected = expected_skips(run.res, run.eval, run.npz, run.cfg)
    check_skips(run.res["skipped"], expected)
    if run.name == "neox":  # the scenario has a block that cannot be matched: the control says so
        assert "neighbors/q" in expected and "neighbors/layer" in expected


def test_json_numbers_are_means_of_the_stored_arrays(run):
    """Bookkeeping, not a known answer: every number of the JSON is the stated mean of the NPZ
    arrays (tight tolerance), so the files cannot disagree.  That the numbers themselves are
    right is checked against direct computations elsewhere: the layer and per-head numbers in
    test_every_stage_and_scope_matches_a_direct_computation, every number of the neighbour
    control in test_neighbour_damage_and_fit_match_a_direct_computation and
    test_neighbour_sets_match_credit_avoid_dense_and_silent_neurons_and_are_reproducible, the
    logit blocks in test_logit_blocks_match_a_direct_computation_and_shares_sum_to_one."""
    res, npz = run.res, run.npz
    stages = res["stages"]
    computed = npz["computed"]
    for i, name in enumerate(run.def_names):
        for ci, scope in enumerate(res["scopes"]):
            for si, st in enumerate(stages):
                if not computed[i, ci, si + 1]:
                    assert st not in res["layer"][name].get(scope, {})
                    continue
                entry = res["layer"][name][scope][st]
                for key, arr in (("kl_next", "kl_next_doc"), ("kl_attn", "kl_attn_doc_head"),
                                 ("kl_next_vs_intact", "kl_next_vs_intact_doc"),
                                 ("kl_attn_vs_intact", "kl_attn_vs_intact_doc_head")):
                    want = float(npz[arr][i, ci, si + 1].astype(np.float64).mean())
                    assert as_float(entry[key]) == pytest.approx(want, rel=1e-5, abs=1e-12)
        for si, st in enumerate(stages):
            if computed[i, 0, si + 1]:
                np.testing.assert_allclose(numbers(res["per_head_attn"][name][st]),
                                           npz["kl_attn_doc_head"][i, 0, si + 1].astype(np.float64).mean(0), rtol=1e-5)
    # computed means finite, not computed means NaN
    for arr in ("kl_next_doc", "kl_attn_doc_head", "kl_next_vs_intact_doc", "kl_attn_vs_intact_doc_head"):
        assert np.isfinite(npz[arr][computed]).all() and np.isnan(npz[arr][~computed]).all(), arr
    assert res["intact"]["kl_next"] == pytest.approx(float(npz["kl_next_doc"][0, 0, 0].astype(np.float64).mean()),
                                                     rel=1e-5)
    assert res["intact"]["kl_attn"] == pytest.approx(float(npz["kl_attn_doc_head"][0, 0, 0].astype(np.float64).mean()),
                                                     rel=1e-5)
    np.testing.assert_allclose(numbers(res["intact"]["kl_attn_head"]),
                               npz["kl_attn_doc_head"][0, 0, 0].astype(np.float64).mean(0), rtol=1e-5)
    # the intact arm: the same in every computed row, and zero against itself
    intact_col = computed[:, :, 0]
    assert (npz["kl_next_doc"][:, :, 0][intact_col] == npz["kl_next_doc"][0, 0, 0]).all()
    assert (npz["kl_attn_doc_head"][:, :, 0][intact_col] == npz["kl_attn_doc_head"][0, 0, 0]).all()
    assert (npz["kl_next_vs_intact_doc"][:, :, 0][intact_col] == 0).all()
    assert (npz["kl_attn_vs_intact_doc_head"][:, :, 0][intact_col] == 0).all()
    nb = res["neighbors"]
    full = npz["nb_fully_matched"]  # layer numbers only from draws in which every block found its set
    n_logit = npz["nb_kl_next_doc"].shape[0]
    assert np.array_equal(npz["nb_stage_names"], np.asarray(stages[:-1]))
    for si, st in enumerate(stages[:-1]):
        draws = np.where(full, npz["nb_kl_attn_doc_head"][:, si].astype(np.float64).mean((1, 2)), np.nan)
        np.testing.assert_allclose(numbers(nb["layer"][st]["kl_attn_draws"]), draws, rtol=1e-5, equal_nan=True)
        mean = as_float(nb["layer"][st]["kl_attn_mean_over_draws"])
        if full.any():
            assert mean == pytest.approx(draws[full].mean(), rel=1e-5)
        else:
            assert np.isnan(mean)
        np.testing.assert_allclose(numbers(nb["layer"][st]["kl_next_draws"]),
                                   np.where(full[:n_logit], npz["nb_kl_next_doc"][:, si].astype(np.float64).mean(1),
                                            np.nan), rtol=1e-5, equal_nan=True)
    for s in SIDES:
        for fi, st in enumerate(stages[2:]):
            np.testing.assert_allclose(numbers(res["fit"][s]["r2_in"][st]), npz[f"r2_in_{s}"][fi], equal_nan=True)
            np.testing.assert_allclose(numbers(res["fit"][s]["r2_out"][st]), npz[f"r2_out_{s}"][fi], equal_nan=True)
            draws = npz[f"nb_r2_out_{s}"][:, fi].astype(np.float64)  # [n_draws, H]
            want = np.array([np.nanmean(col) if np.isfinite(col).any() else np.nan for col in draws.T])
            np.testing.assert_allclose(numbers(nb["fit"][s]["r2_out"][st]), want, rtol=1e-6, equal_nan=True)
        # per block: target, achieved ratio and neurons without credit, means over the draws with a set
        ratio = npz[f"nb_credit_ratio_{s}"].astype(np.float64)
        matched = np.isfinite(ratio)
        np.testing.assert_allclose(numbers(nb["target_ratio"][s]), npz[f"nb_target_ratio_{s}"], rtol=1e-6,
                                   equal_nan=True)
        with np.errstate(invalid="ignore"):
            np.testing.assert_allclose(numbers(nb["credit_ratio_mean"][s]),
                                       np.where(matched.any(0), np.nansum(ratio, 0) / matched.sum(0), np.nan),
                                       rtol=1e-6, equal_nan=True)
            zero = np.where(matched, npz[f"nb_n_zero_credit_{s}"], 0).sum(0) / matched.sum(0)
        np.testing.assert_allclose(numbers(nb["n_zero_credit_mean"][s]), np.where(matched.any(0), zero, np.nan),
                                   equal_nan=True)


# --------------------------------------------------------------------------- known answers: damage
def test_intact_arm_matches_a_direct_computation(run):
    ad, folded, nat = run.sess.adapter, run.folded, run.nat
    att = ad.attend(run.x, raw_side(folded.q, run.x), raw_side(folded.k, run.x))
    kl_attn = kl_rows(nat["logp"], att["logp"])  # [n_docs, Hq, T]
    kl_next = kl_tokens(nat["logits"], hooked_logits(run.sess, run.ids, att["out"]))  # [n_docs, T]
    np.testing.assert_allclose(run.npz["kl_attn_doc_head"][0, 0, 0], kl_attn.mean(2).numpy(), rtol=2e-4, atol=1e-8)
    np.testing.assert_allclose(run.npz["kl_next_doc"][0, 0, 0], kl_next.mean(1).numpy(), rtol=2e-4, atol=1e-9)
    np.testing.assert_allclose(run.npz["kl_attn_tok_intact"], kl_attn.mean(1).numpy(), rtol=2e-4, atol=1e-8)
    np.testing.assert_allclose(run.npz["kl_next_tok_intact"], kl_next.numpy(), rtol=2e-4, atol=1e-9)
    # the JSON numbers: means over documents, tokens and heads of the same direct computation
    intact = run.res["intact"]
    assert intact["kl_attn"] == pytest.approx(float(kl_attn.double().mean()), rel=2e-4)
    assert intact["kl_next"] == pytest.approx(float(kl_next.double().mean()), rel=2e-4)
    np.testing.assert_allclose(numbers(intact["kl_attn_head"]), kl_attn.double().mean((0, 2)).numpy(), rtol=2e-4)
    assert run.res["intact"]["kl_attn"] > 1e-3  # the arm is not the native model: the KLs mean something


def test_every_stage_and_scope_matches_a_direct_computation(run):
    """Masks, means and maps applied by hand, for every definition with a block: the maps come
    from a regression on the raw stream tokens, not from the module.  The primary definition is
    checked in every scope and stage, every other one in scope both, stages none, mean, r*.  A
    definition that shares its dense set with an earlier one holds that one's numbers.  All
    combinations of a definition go through the model as one stacked batch."""
    sess, folded, nat, npz = run.sess, run.folded, run.nat, run.npz
    ad, g = sess.adapter, sess.adapter.geometry
    ridge = run.cfg.eval.rrr_ridge
    n_docs, T = run.ids.shape
    xc = run.x - run.x_mean
    intact_raw = {s: raw_side(folded.side(s), run.x) for s in SIDES}
    att0 = ad.attend(run.x, intact_raw["q"], intact_raw["k"])
    logits0 = hooked_logits(sess, run.ids, att0["out"])
    arrays = ("kl_attn_doc_head", "kl_attn_vs_intact_doc_head", "kl_next_doc", "kl_next_vs_intact_doc")
    n_checked = n_expected = 0
    for i, entry in enumerate(run.res["definitions"]):
        name = entry["name"]
        if not (npz["dense_mask_q"][i].any() or npz["dense_mask_k"][i].any()):
            continue  # test_definition_without_dense_neuron_holds_the_intact_values
        if entry["same_set_as"] is not None:
            j = run.def_names.index(entry["same_set_as"])
            for key in arrays:
                assert np.array_equal(npz[key][i], np.where(npz["computed"][i][..., None] if key.endswith("_doc")
                                                            else npz["computed"][i][..., None, None], npz[key][j],
                                                            np.nan), equal_nan=True), (name, key)
            continue
        fitted = {}
        for s in SIDES:
            mask = npz[f"dense_mask_{s}"][i]
            fitted[s] = {h: direct_regression(run, s, h, mask[h], ridge) for h in range(len(mask)) if mask[h].any()}
        stages = run.stages if i == 0 else run.stages[:-1]
        scopes = ("both", "q", "k") if i == 0 else ("both",)
        combos, q_raws, k_raws = [], [], []
        for stage in stages:
            si = 1 + run.stages.index(stage)
            replaced = {}
            for s in SIDES:
                side, mask = folded.side(s), npz[f"dense_mask_{s}"][i]
                add = None
                if stage != "none":
                    add = torch.zeros(n_docs, T, side.n_heads, side.dec.shape[-1])
                    for h, (mu, B, S, _) in fitted[s].items():
                        add[:, :, h] = torch.from_numpy(mu).float()
                        if stage == "lin":
                            add[:, :, h] += xc @ torch.from_numpy(B).float()
                        elif stage != "mean":
                            add[:, :, h] += xc @ torch.from_numpy(rank_r(B, S, int(stage[1:]))).float()
                replaced[s] = raw_side(side, run.x, keep=torch.from_numpy(~mask).float(), add=add)
            for scope in scopes:
                ci = ("both", "q", "k").index(scope)
                n_expected += 1
                if scope != "both" and not npz[f"dense_mask_{scope}"][i].any():
                    # nothing to replace: the intact arm, copied
                    assert np.array_equal(npz["kl_attn_doc_head"][i, ci, si], npz["kl_attn_doc_head"][0, 0, 0])
                    n_checked += 1
                    continue
                combos.append((si, stage, ci, scope))
                q_raws.append(replaced["q"] if scope in ("both", "q") else intact_raw["q"])
                k_raws.append(replaced["k"] if scope in ("both", "k") else intact_raw["k"])
        n = len(combos)
        att = ad.attend(run.x.repeat(n, 1, 1), torch.cat(q_raws), torch.cat(k_raws))
        logits = hooked_logits(sess, run.ids.repeat(n, 1), att["out"])
        attn_native = kl_rows(nat["logp"].repeat(n, 1, 1, 1), att["logp"]).view(n, n_docs, g.n_q_heads, T)
        attn_intact = kl_rows(att0["logp"].repeat(n, 1, 1, 1), att["logp"]).view(n, n_docs, g.n_q_heads, T)
        next_native = kl_tokens(nat["logits"].repeat(n, 1, 1), logits).view(n, n_docs, T)
        next_intact = kl_tokens(logits0.repeat(n, 1, 1), logits).view(n, n_docs, T)
        for c, (si, stage, ci, scope) in enumerate(combos):
            where = f"definition {name}, scope {scope}, stage {stage}"
            np.testing.assert_allclose(npz["kl_attn_doc_head"][i, ci, si], attn_native[c].mean(2), rtol=2e-3,
                                       atol=1e-6, err_msg=where)
            np.testing.assert_allclose(npz["kl_attn_vs_intact_doc_head"][i, ci, si], attn_intact[c].mean(2),
                                       rtol=2e-3, atol=1e-6, err_msg=where)
            np.testing.assert_allclose(npz["kl_next_doc"][i, ci, si], next_native[c].mean(1), rtol=2e-3, atol=1e-8,
                                       err_msg=where)
            np.testing.assert_allclose(npz["kl_next_vs_intact_doc"][i, ci, si], next_intact[c].mean(1), rtol=2e-3,
                                       atol=1e-8, err_msg=where)
            entry_json = run.res["layer"][name][scope][stage]  # JSON: means over docs (tokens, heads)
            for key, direct in (("kl_attn", attn_native[c]), ("kl_attn_vs_intact", attn_intact[c]),
                                ("kl_next", next_native[c]), ("kl_next_vs_intact", next_intact[c])):
                assert as_float(entry_json[key]) == pytest.approx(float(direct.double().mean()), rel=2e-3,
                                                                  abs=1e-9), (where, key)
            if scope == "both":
                np.testing.assert_allclose(numbers(run.res["per_head_attn"][name][stage]),
                                           attn_native[c].double().mean((0, 2)), rtol=2e-3, atol=1e-8)
            if i == 0 and scope == "both" and stage in ("none", "mean"):
                np.testing.assert_allclose(npz[f"kl_attn_tok_{stage}"], attn_native[c].mean(1), rtol=2e-3, atol=1e-6)
                np.testing.assert_allclose(npz[f"kl_next_tok_{stage}"], next_native[c], rtol=2e-3, atol=1e-8)
            # removing (every definition) or replacing (primary) a block really changes the patterns
            if stage == "none" or i == 0:
                assert npz["kl_attn_vs_intact_doc_head"][i, ci, si].max() > 1e-4, where
            n_checked += 1
    assert n_checked == n_expected >= len(run.stages) * 3


def test_definition_without_dense_neuron_holds_the_intact_values(runs):
    """(b) neox, definition thr50: no neuron fires on half of the tokens.  Every computed entry
    is the intact arm's, bit for bit, its damage against the intact arm exactly 0, and the JSON
    says so; the definition after it with the same (empty) set shares the numbers."""
    run = runs("neox")
    npz, res = run.npz, run.res
    i = run.def_names.index("thr50")
    assert res["blocks"]["thr50"]["n_dense"] == 0 and not npz["dense_mask_q"][i].any()
    assert not npz["dense_mask_k"][i].any() and res["skipped"]["thr50"] == NO_DENSE
    comp = npz["computed"][i]
    assert comp.sum() == len(run.stages)  # scope both: intact, none, mean, r1, r4
    for key in ("kl_attn_doc_head", "kl_next_doc"):
        intact = npz[key][0, 0, 0]
        for si in np.flatnonzero(comp[0]):
            assert np.array_equal(npz[key][i, 0, si], intact), (key, si)
        assert np.isnan(npz[key][i][~comp]).all()
    for key in ("kl_attn_vs_intact_doc_head", "kl_next_vs_intact_doc"):
        assert (npz[key][i][comp] == 0).all()
    intact_json = {"kl_next": res["intact"]["kl_next"], "kl_attn": res["intact"]["kl_attn"],
                   "kl_next_vs_intact": 0.0, "kl_attn_vs_intact": 0.0}
    assert res["layer"]["thr50"] == {"both": dict.fromkeys(run.stages[:-1], intact_json)}
    assert res["per_head_attn"]["thr50"] == dict.fromkeys(run.stages[:-1], res["intact"]["kl_attn_head"])
    for entry in res["definitions"]:  # every other definition without a dense neuron: the same numbers
        j = run.def_names.index(entry["name"])
        if not (npz["dense_mask_q"][j].any() or npz["dense_mask_k"][j].any()):
            for key in ("kl_attn_doc_head", "kl_next_doc", "kl_attn_vs_intact_doc_head", "kl_next_vs_intact_doc"):
                assert np.array_equal(npz[key][j], npz[key][i], equal_nan=True)


def test_scope_both_per_head_is_this_heads_block_replaced(run):
    """A head's pattern depends only on its own queries and keys: the stored per-head damage of
    removing all blocks of a scope (stage ``none``) equals a direct computation in which ONLY
    this head's blocks of that scope are removed (its own query block, the block of its key
    head) and every other head keeps all its neurons.  A head without a block of the scope holds
    the intact arm's numbers, bit for bit, in every stage."""
    sess, folded, npz, nat = run.sess, run.folded, run.npz, run.nat
    ad, g = sess.adapter, sess.adapter.geometry
    dense = {s: npz[f"dense_mask_{s}"][0] for s in SIDES}
    combos, q_raws, k_raws = [], [], []
    for ci, scope in enumerate(("both", "q", "k")):
        for h in range(g.n_q_heads):
            kh = g.q_to_k[h]
            keep = {s: torch.ones(folded.side(s).n_heads, folded.side(s).n_neurons) for s in SIDES}
            if scope in ("both", "q"):
                keep["q"][h] = torch.from_numpy(~dense["q"][h]).float()
            if scope in ("both", "k"):
                keep["k"][kh] = torch.from_numpy(~dense["k"][kh]).float()
            if all(bool((keep[s] == 1).all()) for s in SIDES):
                continue  # nothing of this scope in this head: covered by the comparison with intact below
            combos.append((ci, h))
            q_raws.append(raw_side(folded.q, run.x, keep=keep["q"]))
            k_raws.append(raw_side(folded.k, run.x, keep=keep["k"]))
    assert combos
    n, n_docs = len(combos), run.ids.shape[0]
    att = ad.attend(run.x.repeat(n, 1, 1), torch.cat(q_raws), torch.cat(k_raws))
    attn = kl_rows(nat["logp"].repeat(n, 1, 1, 1), att["logp"]).view(n, n_docs, g.n_q_heads, -1).mean(3)
    arr, vs = npz["kl_attn_doc_head"][0], npz["kl_attn_vs_intact_doc_head"][0]  # [scope, stage, doc, head]
    none = npz["stage_names"].tolist().index("none")
    for c, (ci, h) in enumerate(combos):
        np.testing.assert_allclose(arr[ci, none, :, h], attn[c, :, h], rtol=2e-3, atol=1e-6, err_msg=f"{ci} {h}")
    q_block = dense["q"].any(1)
    k_block = dense["k"].any(1)[list(g.q_to_k)]
    for ci, scope in enumerate(("both", "q", "k")):
        touched = {"both": q_block | k_block, "q": q_block, "k": k_block}[scope]
        assert np.array_equal(dc.affected_heads(dense["q"].any(1), dense["k"].any(1), g.q_to_k, scope), touched)
        for h in np.flatnonzero(~touched):
            assert np.array_equal(arr[ci, 1:, :, h], np.broadcast_to(arr[0, 0, :, h], arr[ci, 1:, :, h].shape)), \
                (scope, h)
            assert (vs[ci, 1:, :, h] == 0).all()


# --------------------------------------------------------------------------- known answers: fit
def test_fit_matches_a_direct_regression_on_the_raw_stream(run):
    npz, res = run.npz, run.res
    ridge = run.cfg.eval.rrr_ridge
    xc = (run.x.double() - torch.from_numpy(run.xstats["mean"])).numpy()
    checked = 0
    for s in SIDES:
        side = run.folded.side(s)
        mask = npz[f"dense_mask_{s}"][0]
        z_eval = acts(side, run.x)
        for h in range(side.n_heads):
            if not mask[h].any():
                assert not npz[f"mu_{s}"][h].any()  # empty block: zero maps, nothing fitted
                assert all(not npz[f"rrr_A_{s}_r{r}"][h].any() for r in run.ranks)
                assert res["fit"][s]["r2_in"]["lin"][h] == "NaN" and res["fit"][s]["r2_out"]["lin"][h] == "NaN"
                continue
            mu, B, S, cov_yy = direct_regression(run, s, h, mask[h], ridge)
            np.testing.assert_allclose(npz[f"mu_{s}"][h], mu, rtol=1e-4, atol=1e-6)
            y = (z_eval[:, :, h].double().numpy() * mask[h]) @ side.dec[h].double().numpy()  # [n_docs, T, d]
            sst = ((y - mu) ** 2).sum()
            eig = np.sort(np.linalg.eigvalsh(S))[::-1]
            for r in run.ranks:
                B_r = rank_r(B, S, r)
                stored = npz[f"rrr_A_{s}_r{r}"][h].astype(np.float64).T @ npz[f"rrr_V_{s}_r{r}"][h].astype(np.float64).T
                np.testing.assert_allclose(stored, B_r, rtol=0, atol=2e-4 * np.abs(B).max())
                V = npz[f"rrr_V_{s}_r{r}"][h].astype(np.float64)
                live = np.abs(V).sum(0) > 0  # directions beyond the rank of the block are exact zeros
                assert live.sum() == min(r, int(mask[h].sum()), V.shape[0])
                np.testing.assert_allclose((V.T @ V)[np.ix_(live, live)], np.eye(int(live.sum())), atol=1e-5)
                assert as_float(res["fit"][s]["r2_in"][f"r{r}"][h]) == pytest.approx(
                    eig[:r].sum() / np.trace(cov_yy), rel=1e-6)
                assert as_float(res["fit"][s]["r2_out"][f"r{r}"][h]) == pytest.approx(
                    1 - ((y - mu - xc @ B_r) ** 2).sum() / sst, rel=1e-4, abs=1e-5)
            assert as_float(res["fit"][s]["r2_in"]["lin"][h]) == pytest.approx(np.trace(S) / np.trace(cov_yy), rel=1e-6)
            assert as_float(res["fit"][s]["r2_out"]["lin"][h]) == pytest.approx(
                1 - ((y - mu - xc @ B) ** 2).sum() / sst, rel=1e-4, abs=1e-5)
            checked += 1
    assert checked >= 4
    if run.name == "neox_dense":  # ranks really truncate: the fit improves with the rank and stays below lin
        for s in SIDES:
            fit = res["fit"][s]["r2_in"]
            assert (numbers(fit["r2"]) < numbers(fit["r8"]) - 1e-3).all()
            assert (numbers(fit["r8"]) < numbers(fit["lin"]) - 1e-3).all()


# --------------------------------------------------------------------------- neighbour control
def test_neighbour_sets_match_credit_avoid_dense_and_silent_neurons_and_are_reproducible(run):
    """The preregistered target, by hand: a set's credit is ``min(c_D, 0.5 * c_S)`` within the
    tolerance, ``c_D`` / ``c_S`` the within-head credit of the block / of the other neurons; a
    set holds only non-dense neurons that fire on the documents (offset-0 rate above 0)."""
    npz, cfg, res = run.npz, run.cfg, run.res
    g = run.sess.adapter.geometry
    tol = cfg.eval.neighbor_credit_tol
    n_draws = cfg.eval.neighbor_sets
    nb = res["neighbors"]
    credit_head, dense, rate0, c_d, n_matched = {}, {}, {}, {}, {}
    for s in SIDES:
        p = run.eval[f"credit_{s}_doc"].astype(np.float64).sum(0)
        with np.errstate(invalid="ignore"):
            credit_head[s] = p / p.sum(1, keepdims=True)
        dense[s], rate0[s] = npz[f"dense_mask_{s}"][0], run.eval[f"rate_{s}"][0]
        mask, ratio, size = npz[f"nb_mask_{s}"], npz[f"nb_credit_ratio_{s}"], npz[f"nb_size_{s}"]
        has_block = dense[s].any(1)
        c_d[s] = (credit_head[s] * dense[s]).sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            target_ratio = np.where(has_block, np.minimum(c_d[s], 0.5 * (1 - c_d[s])) / c_d[s], np.nan)
        np.testing.assert_allclose(npz[f"nb_target_ratio_{s}"], target_ratio, rtol=1e-6, equal_nan=True)
        assert not (mask & dense[s][None]).any()  # never a dense neuron ...
        assert not (mask & (rate0[s] == 0)[None]).any()  # ... nor one that never fires
        matched = np.isfinite(ratio)
        assert np.array_equal(matched, mask.any(2)) and np.array_equal(matched, size > 0)
        assert (size[~matched] == -1).all() and np.array_equal(size[matched], mask.sum(2)[matched])
        assert not matched[:, ~has_block].any()  # no block, nothing to match
        achieved = (mask * credit_head[s][None]).sum(2) / np.where(has_block, c_d[s], 1)
        np.testing.assert_allclose(ratio[matched], achieved[matched], rtol=1e-5)
        within = np.abs(achieved / target_ratio[None] - 1)  # the set's credit against the target credit
        assert (within[matched] <= tol + 1e-6).all()
        zero = (mask & (credit_head[s][None] == 0)).sum(2)
        assert np.array_equal(npz[f"nb_n_zero_credit_{s}"], np.where(matched, zero, -1))
        n_matched[s] = matched.sum(0)
        assert np.array_equal(nb["n_matched"][s], np.where(has_block, n_matched[s], -1))
        frac = numbers(nb["matched_frac"][s])
        np.testing.assert_allclose(frac[has_block], matched.mean(0)[has_block])
        assert np.isnan(frac[~has_block]).all()
    # pooled block credit -- each side over its strong links with positive mass, which is the sum of
    # its stored credit (every such link contributes shares summing to 1) -- and the share of it in
    # blocks matched in fewer than half of the draws
    block_credit = {s: (run.eval[f"credit_{s}_doc"].astype(np.float64).sum(0) * dense[s]).sum(1)
                    / run.eval[f"credit_{s}_doc"].astype(np.float64).sum() for s in SIDES}
    for s in SIDES:
        np.testing.assert_allclose(numbers(nb["block_credit"][s]), block_credit[s], rtol=1e-9)
        # the blocks of a side add up to its dense credit DC (decision 3 of the preregistration)
        assert sum(nb["block_credit"][s]) == pytest.approx(
            float((run.eval[f"credit_{s}_doc"].astype(np.float64) * dense[s][None]).sum()
                  / run.eval[f"credit_{s}_doc"].astype(np.float64).sum()), rel=1e-9)
    uncovered = sum(block_credit[s][n_matched[s] < n_draws / 2].sum() for s in SIDES)
    total = sum(block_credit[s].sum() for s in SIDES)
    assert as_float(nb["uncovered_share"]) == pytest.approx(uncovered / total, rel=1e-9, abs=1e-15)
    # the blocks without a comparison set and the share of the removal damage in the heads that read them,
    # by hand from the stored per-head attention KL (primary definition, scope both, stage none minus intact)
    without = {s: dense[s].any(1) & (n_matched[s] < n_draws / 2) for s in SIDES}
    assert nb["uncovered_blocks"] == {s: [int(h) for h in np.flatnonzero(without[s])] for s in SIDES}
    kl = npz["kl_attn_doc_head"][0, 0].astype(np.float64)
    damage = (kl[1] - kl[0]).mean(0)
    assert numbers(nb["dense_damage_head"]).tolist() == pytest.approx(damage.tolist(), rel=1e-12, abs=1e-15)
    reads = without["q"] | without["k"][list(g.q_to_k)]
    positive = np.maximum(damage, 0.0)
    if positive.sum() > 0:
        assert nb["uncovered_damage_share"] == pytest.approx(positive[reads].sum() / positive.sum(), rel=1e-12)
    else:
        assert nb["uncovered_damage_share"] is None
    # The sets themselves: the documented protocol (generator per (seed, arm, draw), heads in
    # order, the closer of the last prefix below and the first at or above, up to 200 attempts),
    # written out independently of the module, gives the stored sets neuron for neuron.  The
    # per-block summaries of the JSON follow from them by hand.
    want = reference_neighbor_sets(credit_head, dense, rate0, n_draws, tol, 0, run.arm)
    for s in SIDES:
        assert np.array_equal(npz[f"nb_mask_{s}"], want[s])
        has_set = want[s].any(2)  # [n_draws, H]
        n_sets = has_set.sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio_sum = np.where(has_set, (want[s] * credit_head[s][None]).sum(2), 0).sum(0) / c_d[s]
            zero_sum = np.where(has_set, (want[s] & (credit_head[s][None] == 0)).sum(2), 0).sum(0)
            ratio_mean = np.where(n_sets > 0, ratio_sum / n_sets, np.nan)
            zero_mean = np.where(n_sets > 0, zero_sum / n_sets, np.nan)
            target_ratio = np.where(dense[s].any(1), np.minimum(c_d[s], 0.5 * (1 - c_d[s])) / c_d[s], np.nan)
        np.testing.assert_allclose(numbers(nb["credit_ratio_mean"][s]), ratio_mean, rtol=1e-9, equal_nan=True)
        np.testing.assert_allclose(numbers(nb["n_zero_credit_mean"][s]), zero_mean, rtol=1e-12, equal_nan=True)
        np.testing.assert_allclose(numbers(nb["target_ratio"][s]), target_ratio, rtol=1e-6, equal_nan=True)

    matched = {s: np.isfinite(npz[f"nb_credit_ratio_{s}"]) for s in SIDES}
    has = {s: dense[s].any(1) for s in SIDES}
    q2k = list(g.q_to_k)
    valid = ((matched["q"] | ~has["q"][None]) & (matched["k"] | ~has["k"][None])[:, q2k]
             & (has["q"] | has["k"][q2k])[None])
    full = (matched["q"] | ~has["q"][None]).all(1) & (matched["k"] | ~has["k"][None]).all(1)
    assert np.array_equal(npz["nb_valid_head"], valid) and np.array_equal(npz["nb_fully_matched"], full)
    # covered: every block the head reads has its set; a head that reads no block is covered
    for j in range(n_draws):
        for h in range(g.n_q_heads):
            read = [("q", h), ("k", q2k[h])]
            assert npz["nb_covered_head"][j, h] == all(matched[s][j, i] for s, i in read if has[s][i]), (j, h)
    assert nb["fully_matched"] == full.tolist()
    assert nb["n_draws_fully_matched"] == int(full.sum())
    assert nb["n_draws_head"] == valid.sum(0).tolist()
    if run.name == "qwen":  # every block holds less than a third of its head's credit: target c_D, all matched
        assert all((c_d[s] < 1 / 3).all() for s in SIDES)
        assert all((npz[f"nb_target_ratio_{s}"] == 1).all() for s in SIDES)
        assert full.all() and valid.all() and as_float(nb["uncovered_share"]) == 0
        other_seed = dc.draw_neighbor_sets(credit_head, dense, rate0, n_draws, tol, 1, run.arm)
        other_arm = dc.draw_neighbor_sets(credit_head, dense, rate0, n_draws, tol, 0, "another arm")
        for s in SIDES:
            assert not np.array_equal(other_seed[s]["mask"], npz[f"nb_mask_{s}"])
            assert not np.array_equal(other_arm[s]["mask"], npz[f"nb_mask_{s}"])
            assert not np.array_equal(npz[f"nb_mask_{s}"][0], npz[f"nb_mask_{s}"][1])
    elif run.name == "neox":  # a block too small to be matched (query head 3): flagged, the others are used
        assert not full.any() and valid.any() and not valid.all()
        assert matched["q"].any() and matched["k"].any()
        assert has["q"][3] and not matched["q"][:, 3].any() and c_d["q"][3] < 0.01
        assert 0 < as_float(nb["uncovered_share"]) < 0.05
        # the credit kernel leaves firing neurons without credit: they are candidates like any other
        assert any((~dense[s] & (rate0[s] > 0) & (credit_head[s] == 0)).any() for s in SIDES)
    elif run.name == "qwen_path":
        # blocks with more than a third (some with more than half) of their head's credit: the
        # target is half the credit of the other neurons, and every block finds its sets -- a
        # target of c_D could not be met where c_D * (1 - tol) exceeds everything else
        for s in SIDES:
            assert (c_d[s] > 1 / 3).all() and (npz[f"nb_target_ratio_{s}"] < 1).all()
        assert any((c_d[s] * (1 - tol) > 1 - c_d[s]).any() for s in SIDES)
        assert full.all() and valid.all() and as_float(nb["uncovered_share"]) == 0
    else:  # the blocks hold almost all credit: only some blocks are matched, most of the dense credit is not
        for s in SIDES:
            assert (c_d[s] > 0.85).all() and (npz[f"nb_target_ratio_{s}"] < 0.1).all()
        assert matched["q"].any() and not matched["q"].all() and not full.any()
        assert as_float(nb["uncovered_share"]) > 0.5  # the control cannot test this arm (endpoints rule)
        intact = npz["kl_attn_doc_head"][0, 0, 0]
        assert (npz["nb_kl_attn_doc_head"] != intact[None, None]).any()  # the raw arrays keep what was measured
        assert np.isnan(numbers(nb["layer"]["none"]["kl_attn_draws"])).all()  # no draw is fully matched


def test_neighbour_damage_and_fit_match_a_direct_computation(run):
    """Every draw and every neighbour stage recomputed directly: the draw's sets taken out of
    the raw queries and keys, their mean and rank-r maps from a regression on the raw stream.
    Every number of the JSON's neighbour control then follows from these direct values: per
    draw the layer mean (fully matched draws only, NaN in any other), its mean over the draws,
    the per-head mean over the head's valid draws, and the mean out-of-sample R2 of every fit
    stage over the draws in which the head has a set."""
    sess, folded, nat, npz, nb = run.sess, run.folded, run.nat, run.npz, run.res["neighbors"]
    ad, g = sess.adapter, sess.adapter.geometry
    ridge = run.cfg.eval.rrr_ridge
    n_docs, T = run.ids.shape
    n_draws, n_logit = run.cfg.eval.neighbor_sets, run.cfg.eval.neighbor_sets_logits
    xc = run.x - run.x_mean
    xc64 = (run.x.double() - torch.from_numpy(run.xstats["mean"])).numpy()
    nb_stages = ["none", "mean"] + [f"r{r}" for r in run.ranks]
    fit_stages = [f"r{r}" for r in run.ranks] + ["lin"]
    assert npz["nb_stage_names"].tolist() == nb_stages
    r2_direct = {s: np.full((n_draws, len(fit_stages), folded.side(s).n_heads), np.nan) for s in SIDES}
    combos, q_raws, k_raws = [], [], []
    for j in range(n_draws):
        raw = {st: {} for st in nb_stages}
        for s in SIDES:
            side, mask = folded.side(s), npz[f"nb_mask_{s}"][j]
            mu_all = torch.zeros(side.n_heads, g.d_head)
            lin = {r: torch.zeros(n_docs, T, side.n_heads, g.d_head) for r in run.ranks}
            for h in range(side.n_heads):
                if not mask[h].any():
                    continue
                mu, B, S, _ = direct_regression(run, s, h, mask[h], ridge)
                mu_all[h] = torch.from_numpy(mu).float()
                y = (acts(side, run.x)[:, :, h].double().numpy() * mask[h]) @ side.dec[h].double().numpy()
                sst = ((y - mu) ** 2).sum()
                for fi, r in enumerate(run.ranks):
                    B_r = rank_r(B, S, r)
                    lin[r][:, :, h] = xc @ torch.from_numpy(B_r).float()
                    r2_direct[s][j, fi, h] = 1 - ((y - mu - xc64 @ B_r) ** 2).sum() / sst
                r2_direct[s][j, -1, h] = 1 - ((y - mu - xc64 @ B) ** 2).sum() / sst
            keep = torch.from_numpy(~mask).float()
            raw["none"][s] = raw_side(side, run.x, keep=keep)
            raw["mean"][s] = raw_side(side, run.x, keep=keep, add=mu_all[None, None])
            for r in run.ranks:
                raw[f"r{r}"][s] = raw_side(side, run.x, keep=keep, add=mu_all[None, None] + lin[r])
        for st in nb_stages:
            combos.append((j, st))
            q_raws.append(raw[st]["q"])
            k_raws.append(raw[st]["k"])
    for s in SIDES:  # NaN exactly where the head has no set in the draw
        np.testing.assert_allclose(npz[f"nb_r2_out_{s}"], r2_direct[s], rtol=1e-3, atol=1e-4, equal_nan=True)
    n = len(combos)
    att = ad.attend(run.x.repeat(n, 1, 1), torch.cat(q_raws), torch.cat(k_raws))
    logits = hooked_logits(sess, run.ids.repeat(n, 1), att["out"])
    attn = kl_rows(nat["logp"].repeat(n, 1, 1, 1), att["logp"]).view(n, n_docs, g.n_q_heads, T)
    nxt = kl_tokens(nat["logits"].repeat(n, 1, 1), logits).view(n, n_docs, T)
    d_attn = np.zeros((n_draws, len(nb_stages), n_docs, g.n_q_heads))  # direct: mean over query positions
    d_next = np.zeros((n_logit, len(nb_stages), n_docs))
    for c, (j, st) in enumerate(combos):
        si = nb_stages.index(st)
        d_attn[j, si] = attn[c].double().mean(2).numpy()
        np.testing.assert_allclose(npz["nb_kl_attn_doc_head"][j, si], d_attn[j, si], rtol=2e-3, atol=1e-6,
                                   err_msg=f"draw {j}, stage {st}")
        if j < n_logit:  # only the first draws get the full-model measurement
            d_next[j, si] = nxt[c].double().mean(1).numpy()
            np.testing.assert_allclose(npz["nb_kl_next_doc"][j, si], d_next[j, si], rtol=2e-3, atol=1e-8,
                                       err_msg=f"draw {j}, stage {st}")
    # the JSON, from the direct values
    full, valid = npz["nb_fully_matched"], npz["nb_valid_head"]  # checked against the sets elsewhere
    for si, st in enumerate(nb_stages):
        layer = nb["layer"][st]
        draws = np.where(full, d_attn[:, si].mean((1, 2)), np.nan)
        np.testing.assert_allclose(numbers(layer["kl_attn_draws"]), draws, rtol=2e-3, atol=1e-9, equal_nan=True)
        over = as_float(layer["kl_attn_mean_over_draws"])
        if full.any():
            assert over == pytest.approx(draws[full].mean(), rel=2e-3, abs=1e-9), st
        else:
            assert np.isnan(over), st
        next_draws = np.where(full[:n_logit], d_next[:, si].mean(1), np.nan)
        np.testing.assert_allclose(numbers(layer["kl_next_draws"]), next_draws, rtol=2e-3, atol=1e-9,
                                   equal_nan=True)
        per_head = numbers(nb["per_head_attn"][st])
        for h in range(g.n_q_heads):
            if valid[:, h].any():
                assert per_head[h] == pytest.approx(d_attn[valid[:, h], si, :, h].mean(), rel=2e-3, abs=1e-9)
            else:
                assert np.isnan(per_head[h])
    for s in SIDES:
        for fi, st in enumerate(fit_stages):
            values = r2_direct[s][:, fi]  # [n_draws, H]
            n_set = np.isfinite(values).sum(0)
            with np.errstate(invalid="ignore", divide="ignore"):
                want = np.where(n_set > 0, np.where(np.isfinite(values), values, 0).sum(0) / n_set, np.nan)
            np.testing.assert_allclose(numbers(nb["fit"][s]["r2_out"][st]), want, rtol=1e-3, atol=1e-4,
                                       equal_nan=True, err_msg=f"side {s}, stage {st}")
    # a head whose blocks found no neighbour set in a draw is left untouched: the intact arm, bit for bit
    intact = npz["kl_attn_doc_head"][0, 0, 0]  # [n_docs, Hq]
    touched = npz["nb_mask_q"].any(2) | npz["nb_mask_k"].any(2)[:, list(g.q_to_k)]  # [n_draws, Hq]
    n_stage = len(nb_stages)
    for j, h in zip(*np.nonzero(~touched)):
        assert np.array_equal(npz["nb_kl_attn_doc_head"][j, :, :, h],
                              np.broadcast_to(intact[:, h], (n_stage, intact.shape[0])))
    # ... and a touched head differs from it
    for j, h in zip(*np.nonzero(touched)):
        assert np.abs(npz["nb_kl_attn_doc_head"][j, 0, :, h] - intact[:, h]).max() > 1e-6
    # bookkeeping, tighter than the direct check: the per-head JSON is the mean of the stored arrays
    per_head = numbers(nb["per_head_attn"]["none"])
    for h in range(g.n_q_heads):
        if valid[:, h].any():
            want = npz["nb_kl_attn_doc_head"][valid[:, h], 0, :, h].astype(np.float64).mean()
            assert per_head[h] == pytest.approx(want, rel=1e-5)
        else:
            assert np.isnan(per_head[h])


def test_neighbour_targets_and_uncovered_share_on_planted_credit(tmp_path):
    """(d) and (e), on Qwen3 (two query heads per key head).  Neuron 0 of every head and side is
    dense; the credit is planted per head: query head 0 has 80 % of its credit in the block,
    query heads 1-3 and key head 0 have 20 % in it, the rest spread evenly over the firing
    non-dense neurons; key head 1 has 10 % in the block and the rest in ONE firing non-dense
    neuron (no set can come close to the target).  The heads carry different total credit.

    Expected: target ratios 0.5 * 0.2 / 0.8 = 0.125 and 1, every set within the tolerance of its
    target, key head 1 never matched, and the uncovered share its block credit over all block
    credit, each side's credit over its own links with positive mass (here: the planted totals
    1 + 2 + 3 + 4 on the query side, 2 + 5 on the key side):
    (0.1 * 5 / 7) / ((0.8 * 1 + 0.2 * (2 + 3 + 4)) / 10 + (0.2 * 2 + 0.1 * 5) / 7) = 25 / 136;
    the query heads reading key head 1 are never covered (GQA: one key block uncovers both)."""
    cfg = small_decompose_cfg(neighbor_sets=6, neighbor_sets_logits=0)
    sess = make_session(tmp_path, "qwen", cfg=cfg)
    g = sess.adapter.geometry
    assert tuple(g.q_to_k) == (0, 0, 1, 1)
    _, stored = shifted_arm(sess, cfg)
    n_docs, tol = sess.pool.n_docs, cfg.eval.neighbor_credit_tol
    dense = {s: stored[f"rate_{s}"][0].astype(np.float64) >= 0.2 for s in SIDES}
    fires = {s: stored[f"rate_{s}"][0] > 0 for s in SIDES}
    plan = {"q": [(0.8, "even", 1.0), (0.2, "even", 2.0), (0.2, "even", 3.0), (0.2, "even", 4.0)],
            "k": [(0.2, "even", 2.0), (0.1, "one", 5.0)]}
    for s in SIDES:
        share = np.zeros(dense[s].shape)
        for h, (in_block, rest, total) in enumerate(plan[s]):
            cand = np.flatnonzero(~dense[s][h] & fires[s][h])
            assert len(cand) >= 10  # enough candidates for the even spread
            share[h, dense[s][h]] = in_block / dense[s][h].sum()
            if rest == "even":
                share[h, cand] = (1 - in_block) / len(cand)
            else:
                share[h, cand[0]] = 1 - in_block
            share[h] *= total
        stored[f"credit_{s}_doc"] = np.repeat(share[None] / n_docs, n_docs, axis=0).astype(np.float32)
    atomic_save_npz(sess.paths.eval_npz(0, "A2"), **stored)
    res = dc.decompose_arm(sess, 0, "A2")
    npz = load_npz(sess.paths.decompose_npz(0, "A2"))
    np.testing.assert_allclose(npz["nb_target_ratio_q"], [0.125, 1.0, 1.0, 1.0], rtol=1e-6)
    np.testing.assert_allclose(npz["nb_target_ratio_k"], [1.0, 1.0], rtol=1e-6)
    ratio_q = npz["nb_credit_ratio_q"].astype(np.float64)
    assert np.isfinite(ratio_q).all()  # every query block finds its set in every draw ...
    assert (np.abs(ratio_q / npz["nb_target_ratio_q"][None] - 1) <= tol + 1e-6).all()  # ... at its target
    assert np.isfinite(npz["nb_credit_ratio_k"][:, 0]).all() and np.isnan(npz["nb_credit_ratio_k"][:, 1]).all()
    assert abs(npz["nb_credit_ratio_k"][:, 0].astype(np.float64) - 1).max() <= tol + 1e-6
    assert (npz["nb_n_zero_credit_q"] == 0).all()  # every firing candidate has credit here
    nb = res["neighbors"]
    assert nb["n_matched"] == {"q": [6, 6, 6, 6], "k": [6, 0]}
    np.testing.assert_allclose(numbers(nb["block_credit"]["q"]), [0.08, 0.04, 0.06, 0.08], rtol=1e-6)
    np.testing.assert_allclose(numbers(nb["block_credit"]["k"]), [0.4 / 7, 0.5 / 7], rtol=1e-6)
    assert as_float(nb["uncovered_share"]) == pytest.approx(25 / 136, rel=1e-6)
    np.testing.assert_allclose(numbers(nb["target_ratio"]["q"]), [0.125, 1.0, 1.0, 1.0], rtol=1e-6)
    assert nb["uncovered_blocks"] == {"q": [], "k": [1]}
    assert np.array_equal(npz["nb_covered_head"], np.tile([True, True, False, False], (6, 1)))
    assert np.array_equal(npz["nb_valid_head"], np.tile([True, True, False, False], (6, 1)))
    assert not npz["nb_fully_matched"].any() and res["neighbors"]["n_draws_fully_matched"] == 0
    assert res["skipped"]["neighbors/k"] == ("key blocks without a neighbour set in any draw: head 1 (no set of "
                                             "firing non-dense neurons within the tolerance of the target credit)")
    check_skips(res["skipped"], expected_skips(res, stored, npz, cfg))
    # the endpoints read the share from here: the control counts as able to test the arm below 1/2
    assert as_float(nb["uncovered_share"]) < 0.5


# --------------------------------------------------------------------------- logit blocks
def brute_force_block_maps(run, block_q, block_k, n_docs):
    """Centred score maps {block name: [n_docs, Hq, T, T]} and the full map, from explicit sums
    in float64 with the denominators of the intact forward pass, plus the admissible mask.
    Parts per side: ``d`` block neurons, ``s`` other neurons, ``p`` dense path (if any)."""
    sess, folded = run.sess, run.folded
    ad, g = sess.adapter, sess.adapter.geometry
    T = run.x.shape[1]
    min_t = run.cfg.eval.link_min_query_pos
    att = folded.attend(ad, run.x)
    zq, zk = acts(folded.q, run.x).double(), acts(folded.k, run.x).double()
    paths = {"q": folded.q.dense_path(run.x), "k": folded.k.dense_path(run.x)}
    mask = torch.zeros(T, T, dtype=torch.bool)
    for t in range(min_t, T):
        mask[t, 1:t + 1] = True
    pos = torch.arange(T)
    maps: dict[str, torch.Tensor] = {}
    full = torch.zeros(n_docs, g.n_q_heads, T, T, dtype=torch.float64)

    def centre(scores):
        out = torch.zeros(T, T, dtype=torch.float64)
        for t in range(min_t, T):
            out[t, 1:t + 1] = scores[t, 1:t + 1] - scores[t, 1:t + 1].mean()
        return out

    for b in range(n_docs):
        for h in range(g.n_q_heads):
            kh = g.q_to_k[h]
            parts = {"q": {}, "k": {}}
            for side, z, dec, block, head in (("q", zq[b, :, h], folded.q.dec[h].double(), block_q[h], h),
                                              ("k", zk[b, :, kh], folded.k.dec[kh].double(), block_k[kh], kh)):
                den = att[f"{side}_denom"]
                den = None if den is None else den[b, :, head].double()
                member = torch.from_numpy(block.astype(np.float64))
                raw = {"d": (z * member) @ dec, "s": (z * (1 - member)) @ dec}
                if paths[side] is not None:
                    raw["p"] = paths[side][b, :, head].double()
                for name, value in raw.items():
                    parts[side][name] = ad.post(side, value, denom=den, pos=pos)[0]  # [T, d]
            for qn, qp in parts["q"].items():
                for kn, kp in parts["k"].items():
                    maps.setdefault(qn + kn, torch.zeros(n_docs, g.n_q_heads, T, T, dtype=torch.float64))
                    maps[qn + kn][b, h] = centre(qp @ kp.T * g.scaling)
            q_all, k_all = sum(parts["q"].values()), sum(parts["k"].values())
            full[b, h] = centre(q_all @ k_all.T * g.scaling)
    return maps, full, mask


def centre_by_hand(maps, mask):
    """Every admissible row of ``maps`` ``[..., T, T]`` centred over its admissible keys, zero
    outside the mask ``[T, T]`` (numpy)."""
    maps, mask = np.asarray(maps, dtype=np.float64), np.asarray(mask, dtype=bool)
    count = mask.sum(1)
    mean = np.where(mask, maps, 0.0).sum(-1) / np.maximum(count, 1)
    return np.where(mask, maps - mean[..., None], 0.0)


def distance_r2_least_squares(maps, mask):
    """Cross-validated R2 of ``f(t - s) + g(t)`` by explicit least squares, independent of the
    module (numpy, float64).  ``maps`` ``[N, T, T]`` (with or without per-query constants),
    ``mask`` ``[T, T]`` the admissible entries.  Document ``i`` is in fold ``i % 2``.  On the
    documents of one fold, one value per distance and one free constant per document and query
    are fitted; on every document of the other fold the distance values predict, with the
    document's own best constants per query.  R2 = 1 - (residual sum of squares of both folds)
    / (sum of the squared maps centred per query over the admissible keys, all documents).  NaN
    if a fold is empty or the centred maps vanish."""
    maps, mask = np.asarray(maps, dtype=np.float64), np.asarray(mask, dtype=bool)
    N, T, _ = maps.shape
    t_idx, s_idx = np.nonzero(mask)
    queries = np.unique(t_idx)
    D = np.zeros((len(t_idx), T))
    D[np.arange(len(t_idx)), t_idx - s_idx] = 1.0
    Q = (t_idx[:, None] == queries[None, :]).astype(np.float64)
    y = maps[:, t_idx, s_idx]  # [N, n_entries]
    sst = (centre_by_hand(maps, mask) ** 2).sum()
    folds = np.arange(N) % 2
    if not ((folds == 0).any() and (folds == 1).any()) or not sst > 0:
        return np.nan
    sse = 0.0
    for f in (0, 1):
        train, test = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
        X = np.hstack([np.tile(D, (len(train), 1)), np.kron(np.eye(len(train)), Q)])
        beta = np.linalg.lstsq(X, y[train].reshape(-1), rcond=None)[0]
        pred = D @ beta[:T]
        for i in test:
            resid = y[i] - pred
            resid = resid - Q @ np.linalg.lstsq(Q, resid, rcond=None)[0]
            sse += float((resid ** 2).sum())
    return 1.0 - sse / sst


def test_logit_blocks_match_a_direct_computation_and_shares_sum_to_one(run):
    sess, npz, res = run.sess, run.npz, run.res
    g = sess.adapter.geometry
    n_block_docs = run.cfg.eval.block_docs
    names = npz["block_names"].tolist()
    assert res["blocks_logit"]["n_docs"] == n_block_docs == 4 and res["blocks_logit"]["identity_max_rel_err"] < 1e-4
    maps, full, mask = brute_force_block_maps(run, npz["dense_mask_q"][0], npz["dense_mask_k"][0], n_block_docs)
    assert list(maps) == names  # query part first, then key part
    np.testing.assert_allclose(sum(maps.values()), full, atol=1e-9)  # the blocks add up to the full map
    full_sq = full.pow(2).sum((0, 2, 3))
    for bi, name in enumerate(names):
        np.testing.assert_allclose(npz["blk_cov_share"][bi], (maps[name] * full).sum((0, 2, 3)) / full_sq, rtol=1e-4,
                                   atol=1e-7)
        np.testing.assert_allclose(npz["blk_var_ratio"][bi], maps[name].pow(2).sum((0, 2, 3)) / full_sq, rtol=1e-4,
                                   atol=1e-9)
        np.testing.assert_allclose(numbers(res["blocks_logit"]["per_head"]["cov_share"][name]),
                                   npz["blk_cov_share"][bi])
        np.testing.assert_allclose(numbers(res["blocks_logit"]["per_head"]["r2_dist"][name]), npz["blk_r2_dist"][bi],
                                   equal_nan=True)
        for h in range(g.n_q_heads):  # the distance model f(t - s) + g(t), by explicit least squares
            want = distance_r2_least_squares(maps[name][:, h].numpy(), mask.numpy())
            np.testing.assert_allclose(npz["blk_r2_dist"][bi, h], want, rtol=1e-4, atol=1e-6, equal_nan=True,
                                       err_msg=f"block {name}, head {h}")
    np.testing.assert_allclose(npz["blk_cov_share"].sum(0), 1.0, atol=1e-9)
    for h in range(g.n_q_heads):
        assert npz["blk_r2_dist_full"][h] == pytest.approx(
            distance_r2_least_squares(full[:, h].numpy(), mask.numpy()), rel=1e-4, abs=1e-6)
        native = centre_by_hand(run.nat["scores"][:n_block_docs, h].double().numpy(), mask.numpy())
        assert npz["blk_r2_dist_native"][h] == pytest.approx(distance_r2_least_squares(native, mask.numpy()),
                                                             rel=1e-4, abs=1e-6)
    np.testing.assert_allclose(numbers(res["blocks_logit"]["per_head"]["r2_dist_full"]), npz["blk_r2_dist_full"])
    np.testing.assert_allclose(numbers(res["blocks_logit"]["per_head"]["r2_dist_native"]), npz["blk_r2_dist_native"])
    assert (npz["blk_var_ratio"][0] > 1e-4).any()  # the dense block carries part of the map
    if run.name == "qwen_path":
        assert (npz["blk_var_ratio"][names.index("pp")] > 1e-4).all()  # ... and so does the dense path

    # the neighbour sets in the role of the blocks, in every draw with the full-model measurement;
    # the JSON means over each head's valid draws follow from these brute-force values
    n_logit = run.cfg.eval.neighbor_sets_logits
    valid = npz["nb_valid_head"][:n_logit]  # [n_logit, Hq]
    direct = {key: np.full((n_logit, len(names), g.n_q_heads), np.nan) for key in ("cov_share", "var_ratio", "r2_dist")}
    for j in range(n_logit):
        nb_maps, nb_full, _ = brute_force_block_maps(run, npz["nb_mask_q"][j], npz["nb_mask_k"][j], n_block_docs)
        np.testing.assert_allclose(nb_full, full, atol=1e-9)  # another split of the same map
        for bi, name in enumerate(names):
            direct["cov_share"][j, bi] = np.where(valid[j], ((nb_maps[name] * full).sum((0, 2, 3)) / full_sq).numpy(),
                                                  np.nan)
            direct["var_ratio"][j, bi] = np.where(valid[j], (nb_maps[name].pow(2).sum((0, 2, 3)) / full_sq).numpy(),
                                                  np.nan)
            for h in np.flatnonzero(valid[j]):
                direct["r2_dist"][j, bi, h] = distance_r2_least_squares(nb_maps[name][:, h].numpy(), mask.numpy())
    for key, atol in (("cov_share", 1e-7), ("var_ratio", 1e-9), ("r2_dist", 1e-6)):
        np.testing.assert_allclose(npz[f"nb_blk_{key}"], direct[key], rtol=1e-4, atol=atol, equal_nan=True, err_msg=key)
        for bi, name in enumerate(names):
            values = direct[key][:, bi]  # [n_logit, Hq]
            n_val = np.isfinite(values).sum(0)
            with np.errstate(invalid="ignore", divide="ignore"):
                want = np.where(n_val > 0, np.where(np.isfinite(values), values, 0).sum(0) / n_val, np.nan)
            np.testing.assert_allclose(numbers(res["blocks_logit"]["neighbors"][key][name]), want, rtol=1e-4,
                                       atol=atol, equal_nan=True, err_msg=f"{key} {name}")
    assert res["blocks_logit"]["neighbors"]["n_draws_head"] == valid.sum(0).tolist()


def test_block_accumulator_known_answers():
    """The statistics of one block assignment on planted maps (three heads, 24 positions, six
    documents in two folds, queries from position 6): distance profiles of three widths plus
    arbitrary constants per document and query give a distance R2 of 1 in every head; noise
    about 0, equal to the explicit least-squares value; half of the full map (with other
    constants per query) has covariance share 1/2, variance ratio 1/4 and a distance R2 of 1."""
    T, H, n_docs, query_min = 24, 3, 6, 6
    gen = torch.Generator().manual_seed(0)
    idx = torch.arange(T)
    dist = (idx[:, None] - idx[None, :]).clamp_min(0).double()
    profiles = torch.stack([torch.exp(-dist / w) for w in (0.5, 4.0, 24.0)])  # [H, T, T]

    def constants():
        return 3.0 * torch.randn(1, H, T, 1, generator=gen, dtype=torch.float64)

    maps = [profiles[None] + constants() for _ in range(n_docs)]  # [1, H, T, T] each
    noise = [torch.randn(1, H, T, T, generator=gen, dtype=torch.float64) for _ in range(n_docs)]
    half = [0.5 * m + constants() for m in maps]
    acc = dc._BlockAccumulator(["dist", "noise", "half"], H, T, query_min, torch.device("cpu"))
    full = DistanceR2(H, T, key_min=1, query_min=query_min, device=torch.device("cpu"))
    full_sq = torch.zeros(H, dtype=torch.float64)
    for b in range(n_docs):
        c_full = full.update(maps[b], b % 2)[0]
        full_sq += c_full.pow(2).sum((-1, -2))
        for i, block in enumerate((maps, noise, half)):
            acc.update(i, block[b], c_full, b % 2)
    out = acc.result(full_sq)
    np.testing.assert_allclose(out["r2_dist"][0], 1.0, atol=1e-9)  # every width
    np.testing.assert_allclose(full.r2().numpy(), 1.0, atol=1e-9)
    np.testing.assert_allclose(out["r2_dist"][2], 1.0, atol=1e-9)
    np.testing.assert_allclose(out["cov_share"][0], 1.0, rtol=1e-12)
    np.testing.assert_allclose(out["var_ratio"][0], 1.0, rtol=1e-12)
    np.testing.assert_allclose(out["cov_share"][2], 0.5, rtol=1e-12)
    np.testing.assert_allclose(out["var_ratio"][2], 0.25, rtol=1e-12)
    assert (np.abs(out["r2_dist"][1]) < 0.2).all()  # noise: nothing the other fold could predict
    mask = np.zeros((T, T), dtype=bool)
    for t in range(query_min, T):
        mask[t, 1:t + 1] = True
    noise_maps = torch.cat(noise).numpy()
    for h in range(H):
        assert out["r2_dist"][1, h] == pytest.approx(distance_r2_least_squares(noise_maps[:, h], mask), abs=1e-9)
    # the full map vanishes in a head: shares and ratios undefined there
    zero_sq = full_sq.clone()
    zero_sq[1] = 0.0
    vanished = acc.result(zero_sq)
    assert np.isnan(vanished["cov_share"][:, 1]).all() and np.isfinite(vanished["cov_share"][:, [0, 2]]).all()


def test_the_distance_model_is_the_one_of_the_characterization():
    """One distance model for the whole study: the block statistics use the characterization's
    ``DistanceR2`` itself (same object, no copy, no subclass), and the module defines no model
    of its own."""
    assert dc.DistanceR2 is characterize.DistanceR2
    acc = dc._BlockAccumulator(["dd", "ds"], 2, 12, 4, torch.device("cpu"))
    assert len(acc.dist) == 2 and all(type(model) is characterize.DistanceR2 for model in acc.dist)
    own = [name for name, obj in vars(dc).items()
           if inspect.isclass(obj) and obj.__module__ == dc.__name__ and "distance" in name.lower()]
    assert own == []


@pytest.mark.parametrize("arch", ["neox", "qwen"])
def test_distance_only_score_maps_have_distance_r2_one(tmp_path, arch):
    """Planted score maps that depend on the relative distance alone, up to constants per query.

    Arm: on both sides two neurons with zero input weights and positive thresholds fire with the
    same value on every token (rate 1, dense under every definition); every other decoder is
    zero.  Queries and keys are then constant before the positional rotation, and every score
    map depends on ``t - s`` alone.  NeoX also gets a dense query neuron that reads the token
    (a large threshold keeps it in its linear range) and writes only to the dimensions without
    rotation: a content-dependent constant per document and query.  So the block map ``dd`` and
    the full map are ``f(t - s) + g(t)``: distance R2 1.  The other blocks vanish (shares 0).

    NeoX native model: the rotated query dimensions and all key dimensions of the studied layer
    read nothing but their biases; the native map is ``f(t - s) + g(t)`` with the unrotated
    query dimensions as ``g``: distance R2 1 as well."""
    cfg = small_decompose_cfg(neighbor_sets=0, neighbor_sets_logits=0)
    # the arm is initialised on the unmodified model (ICA needs keys that vary); its weights are replaced below
    folded = make_arm_weights(make_session(tmp_path / "donor", arch, cfg=cfg), 0, cfg.arm("A2"), save=False)
    model = make_tiny_gptneox() if arch == "neox" else make_tiny_qwen3()
    gen = torch.Generator().manual_seed(11)
    if arch == "neox":
        qkv = model.gpt_neox.layers[cfg.model.layer].attention.query_key_value
        geometry = make_adapter(model, cfg.model.layer).geometry  # the adapter of the session copies the weights
        H, d, rot = geometry.n_q_heads, geometry.d_head, geometry.rotary_dims
        assert 0 < rot < d
        with torch.no_grad():
            W, b = qkv.weight.view(H, 3 * d, -1), qkv.bias.view(H, 3 * d)
            W[:, :rot] = 0.0  # rotated query dimensions: the bias alone
            W[:, d:2 * d] = 0.0  # keys: the bias alone
            b[:, :rot] = torch.randn(H, rot, generator=gen)
            b[:, d:2 * d] = torch.randn(H, d, generator=gen)
    sess = make_session(tmp_path / "planted", arch, cfg=cfg, model=model)
    g = sess.adapter.geometry
    with torch.no_grad():
        for side in (folded.q, folded.k):
            side.dec.zero_()
            side.W[:, :2] = 0.0
            side.b[:, :2] = torch.tensor([1.0, 0.5])
            side.dec[:, :2] = torch.randn(side.n_heads, 2, g.d_head, generator=gen)
        if arch == "neox":
            folded.q.W[:, 2] = 0.1 * torch.randn(folded.q.n_heads, g.d_model, generator=gen)
            folded.q.b[:, 2] = 100.0
            folded.q.dec[:, 2, g.rotary_dims:] = torch.randn(folded.q.n_heads, g.d_head - g.rotary_dims,
                                                             generator=gen)
    store(sess, 0, "A2", folded)
    stored = write_eval_npz(sess, 0, "A2", folded, random_credit=np.random.default_rng(1))
    assert (stored["rate_q"][0][:, :2] == 1).all() and (stored["rate_k"][0][:, :2] == 1).all()
    if arch == "neox":
        assert (stored["rate_q"][0][:, 2] == 1).all()
    res = dc.decompose_arm(sess, 0, "A2")
    npz = load_npz(sess.paths.decompose_npz(0, "A2"))
    names = npz["block_names"].tolist()
    assert names == ["dd", "ds", "sd", "ss"]
    np.testing.assert_allclose(npz["blk_r2_dist"][0], 1.0, atol=1e-8)
    np.testing.assert_allclose(npz["blk_r2_dist_full"], 1.0, atol=1e-8)
    np.testing.assert_allclose(npz["blk_cov_share"][0], 1.0, atol=1e-9)
    assert (npz["blk_cov_share"][1:] == 0).all() and (npz["blk_var_ratio"][1:] == 0).all()
    assert np.isnan(npz["blk_r2_dist"][1:]).all()  # vanishing block maps: nothing to explain
    assert res["blocks_logit"]["per_head"]["r2_dist"]["ss"] == ["NaN"] * g.n_q_heads
    if arch == "neox":
        np.testing.assert_allclose(npz["blk_r2_dist_native"], 1.0, atol=1e-8)
        # the constants per query are really there: the uncentred map is no distance map
        x = sess.adapter.capture_x(sess.model, sess.pool.eval_windows(0)[:2])
        scores = sess.adapter.attend(x, sess.adapter.native_q(x), sess.adapter.native_k(x))["scores"].double()
        rows = scores[:, :, 8:, 1:8].mean(-1)  # [B, H, T - 8]: mean over keys every query sees
        assert float((rows[0] - rows[1]).abs().max()) > 1e-2 * float(scores[:, :, 8:, 1:8].abs().max())
    else:
        assert np.isfinite(npz["blk_r2_dist_native"]).all()


# --------------------------------------------------------------------------- exact cases
@pytest.mark.parametrize("arch", ["neox", "qwen"])
def test_exactly_linear_blocks_are_reproduced_at_their_rank(tmp_path, arch):
    """(a) Planted pairs +w / -w with zero thresholds and decoders +D / -D are the linear unit
    (w.x) D.  Query head 0 holds one pair (rank 1), query head 1 two pairs (rank 2), one key
    head one pair; no other neuron is dense.  The full-rank map and the rank-2 regression must
    reproduce the arm, rank 1 must fail exactly in query head 1, and removing the blocks or
    replacing them by their mean must damage.  Definitions with the primary set share its
    numbers."""
    cfg = tiny_cfg(seeds=(0,))
    cfg.eval.dense_thresholds, cfg.eval.rrr_ranks, cfg.eval.batch_docs = [0.2], [1, 2], 5
    n_draws = 0 if arch == "qwen" else 1  # the control is not the subject here (and "no draws" must work too)
    cfg.eval.neighbor_sets = cfg.eval.neighbor_sets_logits = n_draws
    sess = make_session(tmp_path, arch, cfg=cfg)
    ad, g = sess.adapter, sess.adapter.geometry
    folded = make_arm_weights(sess, 0, cfg.arm("A2"), save=False)
    x = ad.capture_x(sess.model, sess.pool.eval_windows(0)).reshape(-1, g.d_model)
    gen = torch.Generator().manual_seed(5)
    key_head = g.n_k_heads - 1
    for side in (folded.q, folded.k):
        side.b -= 1.5  # every ordinary neuron far below 20 %

    def plant(side, head, i, j):
        w = torch.randn(g.d_model, generator=gen)
        w = w - (w @ x.mean(0)) / (x.mean(0) @ x.mean(0)) * x.mean(0)  # fires on about half of the tokens
        w = w / (x @ w).std()
        D = torch.randn(g.d_head, generator=gen)
        D = 2.0 * D / D.norm() * side.dec[head].norm(dim=1).median()
        side.W[head, i], side.W[head, j] = w, -w
        side.b[head, i] = side.b[head, j] = 0.0
        side.dec[head, i], side.dec[head, j] = D, -D

    plant(folded.q, 0, 3, 7)
    plant(folded.q, 1, 0, 1)
    plant(folded.q, 1, 2, 3)
    plant(folded.k, key_head, 4, 5)
    store(sess, 0, "A2", folded)
    stored = write_eval_npz(sess, 0, "A2", folded)
    dense_q, dense_k = stored["rate_q"][0] >= 0.2, stored["rate_k"][0] >= 0.2
    assert dense_q.sum(1).tolist() == [2, 4, 0, 0] and dense_q[0, [3, 7]].all() and dense_q[1, :4].all()
    assert dense_k.sum() == 2 and dense_k[key_head, [4, 5]].all()

    res = dc.decompose_arm(sess, 0, "A2")
    npz = load_npz(sess.paths.decompose_npz(0, "A2"))
    stage = {st: i for i, st in enumerate(npz["stage_names"].tolist())}
    assert list(stage) == ["intact", "none", "mean", "r1", "r2", "lin"]
    vs_attn, vs_next = npz["kl_attn_vs_intact_doc_head"][0], npz["kl_next_vs_intact_doc"][0]  # [scope, stage, ...]
    reads_planted_key = np.asarray(g.q_to_k) == key_head
    affected = np.array([True, True, False, False]) | reads_planted_key
    for ci in range(3):
        damage_none = vs_attn[ci, stage["none"]].mean(0)  # [Hq]
        hit = {0: affected, 1: np.array([True, True, False, False]), 2: reads_planted_key}[ci]
        assert (damage_none[hit] > 1e-4).all() and (damage_none[~hit] == 0).all()
        assert (vs_attn[ci, stage["mean"]].mean(0)[hit] > 1e-4).all()
        for st in ("r2", "lin"):  # exact: nothing left of the damage
            assert vs_attn[ci, stage[st]].max() < 1e-9
            assert vs_next[ci, stage[st]].max() < 1e-10 * max(1.0, vs_next[ci, stage["none"]].max() / 1e-6)
        # relative damage against native: ~0, on a scale where "none" is far from 0
        native = npz["kl_attn_doc_head"][0, ci].astype(np.float64).mean((1, 2))  # [stage]
        assert abs(native[stage["none"]] - native[0]) > 1e-4
        for st in ("r2", "lin"):
            assert abs(native[stage[st]] - native[0]) < 1e-5 * abs(native[stage["none"]] - native[0])
    r1 = vs_attn[0, stage["r1"]].mean(0)
    assert r1[1] > 1e-3  # two pairs do not fit into rank 1 ...
    rank1_heads = [h for h in range(g.n_q_heads) if h != 1]
    assert (r1[rank1_heads] < 1e-9).all()  # ... one pair does (query head 0 and the key pair)
    assert vs_attn[2, stage["r1"]].max() < 1e-9  # key side alone: a single pair
    for s, head, in_r1 in (("q", 0, True), ("q", 1, False), ("k", key_head, True)):
        for kind in ("r2_in", "r2_out"):
            fit = res["fit"][s][kind]
            assert as_float(fit["lin"][head]) > 1 - 1e-5 and as_float(fit["r2"][head]) > 1 - 1e-5
            assert (as_float(fit["r1"][head]) > 1 - 1e-5) == in_r1
    assert as_float(res["fit"]["q"]["r2_in"]["r1"][1]) < 0.95
    assert res["fit"]["q"]["r2_in"]["lin"][2] == "NaN"  # no block in this head
    # every other definition with the planted set holds the primary numbers of scope both (no lin)
    for i, entry in enumerate(res["definitions"][1:], start=1):
        if entry["same_set_as"] == "primary":
            for key in ("kl_attn_doc_head", "kl_attn_vs_intact_doc_head", "kl_next_doc", "kl_next_vs_intact_doc"):
                assert np.array_equal(npz[key][i, 0, :stage["lin"]], npz[key][0, 0, :stage["lin"]])
                assert np.isnan(npz[key][i, 0, stage["lin"]]).all()
    # the neighbour control with one draw / without any draw
    nb = res["neighbors"]
    assert npz["nb_kl_attn_doc_head"].shape == (n_draws, 4, 5, g.n_q_heads)
    assert npz["nb_kl_next_doc"].shape == (n_draws, 4, 5) and npz["nb_mask_q"].shape[0] == n_draws
    assert len(nb["layer"]["none"]["kl_attn_draws"]) == n_draws == len(nb["fully_matched"])
    check_skips(res["skipped"], expected_skips(res, stored, npz, cfg))
    assert not any(key.startswith("blocks_logit") for key in res["skipped"])
    if n_draws == 0:
        assert res["skipped"]["neighbors"] == "eval.neighbor_sets is 0"
        assert nb["layer"]["mean"]["kl_attn_mean_over_draws"] == "NaN" and nb["n_draws_fully_matched"] == 0
        assert set(nb["matched_frac"]["q"]) == {"NaN"} and nb["per_head_attn"]["none"] == ["NaN"] * g.n_q_heads
        assert res["blocks_logit"]["neighbors"]["cov_share"]["dd"] == ["NaN"] * g.n_q_heads
        assert np.isfinite(numbers(res["blocks_logit"]["per_head"]["cov_share"]["dd"])).all()
        assert nb["uncovered_share"] == "NaN"  # no draw: nothing is covered or uncovered
    else:
        assert "neighbors" not in res["skipped"]


def test_empty_block_equals_intact_and_silent_block_mean_equals_none(tmp_path):
    cfg = tiny_cfg(seeds=(0,))
    sess = make_session(tmp_path, "neox", cfg=cfg)
    ad, g = sess.adapter, sess.adapter.geometry
    folded = make_arm_weights(sess, 0, cfg.arm("A2"), save=False)
    silent = {"q": (1, [2, 9]), "k": (3, [0, 5, 6])}  # neurons that never fire
    for s, (h, idx) in silent.items():
        folded.side(s).b[h, idx] = -1e4
    xs = measure.load_or_compute_xstats(sess.paths.xstats_npz, sess.model, ad, sess.pool.stream_val_ids())
    x_mean, cov_xx = torch.from_numpy(xs["mean"]), torch.from_numpy(xs["cov"])
    stats = dc.stream_neuron_stats(sess, folded, x_mean, cov_xx, int(xs["n"]))
    ranks = [1]
    stages = ("none", "mean", "r1", "lin")

    def block_set(blocks, logit_blocks=False):
        fits = {s: dc.fit_side(stats[s], cov_xx, folded.side(s), blocks[s], ranks, cfg.eval.rrr_ridge) for s in SIDES}
        return dc.BlockSet(q=fits["q"], k=fits["k"], scopes=("both", "k"), stages=stages,
                           fit_stages=("r1", "lin"), logits=True, vs_intact=True, token_stages=("none",),
                           logit_blocks=logit_blocks), fits

    empty = {s: torch.zeros(folded.side(s).n_heads, folded.side(s).n_neurons, dtype=torch.bool) for s in SIDES}
    quiet = {s: empty[s].clone() for s in SIDES}
    for s, (h, idx) in silent.items():
        quiet[s][h, idx] = True
    (set_empty, fits_empty), (set_quiet, fits_quiet) = block_set(empty), block_set(quiet)
    with dc.measurement_mode():
        out = dc.evaluate_sets(sess, folded, x_mean, [set_empty, set_quiet], record_intact=True)
    intact = out["intact"]
    for res in out["sets"]:
        # nothing is replaced (empty block) / nothing that ever fires (silent block): the intact arm, exactly
        assert (res["kl_attn_vs"] == 0).all() and (res["kl_next_vs"] == 0).all()
        assert (res["kl_attn"] == intact["kl_attn"][None, None]).all()
        assert (res["kl_next"] == intact["kl_next"][None, None]).all()
        assert (res["tok_next"]["none"] == intact["kl_next_tok"]).all()
        assert (res["tok_attn"]["none"] == intact["kl_attn_tok"]).all()
        for s in SIDES:
            assert np.isnan(res["r2_out"][s]).all()  # no variance to explain
    assert not out["sets"][0]["affected"].any()
    # scope both: query head 1 and the query heads reading key head 3; scope k: only the latter
    reads_3 = np.asarray(g.q_to_k) == 3
    assert np.array_equal(out["sets"][1]["affected"], np.stack([reads_3 | (np.arange(g.n_q_heads) == 1), reads_3]))
    quiet_res = out["sets"][1]
    assert (quiet_res["kl_attn"][:, 1] == quiet_res["kl_attn"][:, 0]).all()  # mean == none
    for s, (h, _) in silent.items():
        fit = fits_quiet[s]
        assert not fit.mu.any() and not fit.A_lin.any() and all(not a.any() for a in fit.A.values())
        assert np.isnan(fit.r2_in["lin"]).all() and fit.any and not fits_empty[s].any
    assert intact["kl_attn"].mean() > 1e-3 and np.isfinite(intact["kl_next_tok"]).all()
    # requests that cannot be measured are refused
    with pytest.raises(ValueError, match="record_intact"):
        dc.evaluate_sets(sess, folded, x_mean, [set_empty], record_intact=False)
    with pytest.raises(ValueError, match="layer-input mean"):
        dc.evaluate_sets(sess, folded, None, [set_empty], record_intact=True)
    with pytest.raises(ValueError, match="bool tensor"):
        dc.fit_side(stats["q"], cov_xx, folded.q, empty["q"].float(), ranks, 1e-6)
    sess.cfg.eval.block_docs = 0
    with pytest.raises(ValueError, match="logit blocks need a document"):
        dc.evaluate_sets(sess, folded, x_mean, [block_set(quiet, logit_blocks=True)[0]], record_intact=True)


def test_untouched_heads_take_the_intact_values_only_if_they_agree():
    """``affected_heads`` with key sharing, and the guard of the copy: a head outside the
    affected set gets the intact arm's per-query KL only if its measured one agrees."""
    q_to_k = (0, 0, 1, 1)
    q_block, k_block = np.array([True, False, False, False]), np.array([False, True])
    assert dc.affected_heads(q_block, k_block, q_to_k, "both").tolist() == [True, False, True, True]
    assert dc.affected_heads(q_block, k_block, q_to_k, "q").tolist() == [True, False, False, False]
    assert dc.affected_heads(q_block, k_block, q_to_k, "k").tolist() == [False, False, True, True]
    gen = torch.Generator().manual_seed(0)
    kl0 = torch.rand(2, 4, 6, generator=gen, dtype=torch.float64)
    kl = torch.rand(2, 4, 6, generator=gen, dtype=torch.float64)
    affected = torch.tensor([True, False, True, True])
    kl[:, 1] = kl0[:, 1] + 1e-7  # float noise in the untouched head
    out = dc._untouched_as_intact(kl, kl0, affected)
    assert torch.equal(out[:, 1], kl0[:, 1]) and torch.equal(out[:, [0, 2, 3]], kl[:, [0, 2, 3]])
    assert torch.equal(dc._untouched_as_intact(kl, kl0, torch.ones(4, dtype=torch.bool)), kl)
    kl[:, 1] = kl0[:, 1] + 1e-3  # the head did change: blocks and heads were assigned wrongly
    with pytest.raises(RuntimeError, match="blocks and heads do not belong together"):
        dc._untouched_as_intact(kl, kl0, affected)


def nudged_attention(small, large, passes):
    """A ``load_folded`` whose arm, in every pass that replaces something (any mask or additive
    term), changes the log-pattern of every query head: ``log_softmax(logp + eps * cos(0.7 s))``
    (``s`` the key position) with ``eps = large`` for a head whose queries or keys this pass
    changes (read off the masks and additive terms themselves) and ``eps = small`` for every
    other head (a head with ``eps = 0`` keeps its log-pattern bit for bit).  The intact pass is
    left as it is.  Appends the number of heads of each changed pass that got ``small`` to the
    list ``passes``."""
    def load(path, device):
        folded, meta = neurons.load_folded(path, device)
        plain = folded.attend

        def changed(mask, add, n_heads):
            out = torch.zeros(n_heads, dtype=torch.bool)
            if mask is not None:
                out |= (mask != 1).any(-1).cpu()
            if add is not None:
                out |= (add != 0).reshape(-1, n_heads, add.shape[-1]).any(0).any(-1).cpu()
            return out

        def attend(adapter, x, q_mask=None, k_mask=None, q_add=None, k_add=None, v=None):
            out = plain(adapter, x, q_mask=q_mask, k_mask=k_mask, q_add=q_add, k_add=k_add, v=v)
            if q_mask is None and k_mask is None and q_add is None and k_add is None:
                return out
            q_to_k = list(adapter.geometry.q_to_k)
            heads = changed(q_mask, q_add, folded.q.n_heads) | changed(k_mask, k_add, folded.k.n_heads)[q_to_k]
            passes.append(int((~heads).sum()))
            logp = out["logp"]
            eps = torch.where(heads, large, small).to(logp.dtype).to(logp.device)  # [Hq]
            bump = torch.cos(0.7 * torch.arange(logp.shape[-1], dtype=logp.dtype, device=logp.device))
            nudged = torch.log_softmax(logp + eps[None, :, None, None] * bump, -1)
            return {**out, "logp": torch.where((eps != 0)[None, :, None, None], nudged, logp)}

        folded.attend = attend
        return folded, meta

    return load


@pytest.mark.parametrize("arch", ["neox", "qwen"])
def test_heads_without_a_replaced_block_hold_the_intact_values_end_to_end(tmp_path, monkeypatch, arch):
    """The copy of the intact values, end to end.  All biases lowered by 0.5 (no neuron fires on
    a fifth of the tokens, nearly all still fire: neighbour candidates), neuron 0 of query head 0
    and of key head 1 (neox) / key head 0 (qwen, shared by query heads 0 and 1) raised by 2: the
    only dense neurons.  Under scope both, query heads 2 and 3 have no replaced block.
    (1) A plain run.  (2) Every pass that replaces something also changes the pattern of every
    head it does not touch (:func:`nudged_attention`, 4e-6, below the guard; that moves what is
    measured there): every stored number -- per head, per token, of the neighbour draws, and in
    the JSON -- is bit for bit that of the plain run, so those heads hold copies of the intact
    values; ``evaluate_sets`` itself returns the intact KLs for them and a KL of exactly 0
    against the intact arm.  (3) The change on the touched heads instead (1e-3): every affected
    head of every scope and draw moves, no other one.  (4) A change above the guard on the
    untouched heads stops the run with the guard's error."""
    cfg = small_decompose_cfg()
    cfg.data.eval_offsets = [0]  # definitions: primary and stream
    cfg.validate()
    sess = make_session(tmp_path, arch, cfg=cfg)
    g = sess.adapter.geometry
    k_head = 1 if arch == "neox" else 0
    folded = make_arm_weights(sess, 0, cfg.arm("A2"), save=False)
    for side in (folded.q, folded.k):
        side.b -= 0.5
    folded.q.b[0, 0] += 2.0
    folded.k.b[k_head, 0] += 2.0
    store(sess, 0, "A2", folded)
    stored = write_eval_npz(sess, 0, "A2", folded, random_credit=np.random.default_rng(3))
    for s, head in (("q", 0), ("k", k_head)):
        dense = stored[f"rate_{s}"][0].astype(np.float64) >= 0.2
        assert np.argwhere(dense).tolist() == [[head, 0]], s
    affected = {"both": np.array([True, True, False, False]), "q": np.array([True, False, False, False]),
                "k": np.array([False, True, False, False]) if arch == "neox" else np.array([True, True, False, False])}
    q_block, k_block = np.arange(g.n_q_heads) == 0, np.arange(g.n_k_heads) == k_head
    for scope, want in affected.items():  # the rule, by hand, against the module's
        assert dc.affected_heads(q_block, k_block, g.q_to_k, scope).tolist() == want.tolist()
    parts = ("layer", "intact", "per_head_attn", "fit", "neighbors", "blocks_logit", "blocks", "skipped")

    # (1)
    res_plain = dc.decompose_arm(sess, 0, "A2")
    plain = load_npz(sess.paths.decompose_npz(0, "A2"))
    nb_touched = plain["nb_mask_q"].any(2) | plain["nb_mask_k"].any(2)[:, list(g.q_to_k)]  # [n_draws, Hq]
    assert nb_touched.any() and not nb_touched.all()
    # (2)
    passes = []
    monkeypatch.setattr(dc, "load_folded", nudged_attention(4e-6, 0.0, passes))
    res = dc.decompose_arm(sess, 0, "A2", force=True)
    assert len(passes) > 0 and min(passes) > 0  # every pass changed some heads it does not touch
    copied = load_npz(sess.paths.decompose_npz(0, "A2"))
    assert set(copied) == set(plain)
    for key, value in plain.items():
        assert np.array_equal(copied[key], value, equal_nan=value.dtype.kind == "f"), key
    for part in parts:
        assert res[part] == res_plain[part], part
    with dc.measurement_mode():  # the same, one level down
        nudged, _ = nudged_attention(4e-6, 0.0, passes)(str(sess.paths.weights(0, "A2")), sess.device)
        xs = load_npz(sess.paths.xstats_npz)
        x_mean, cov_xx = torch.from_numpy(xs["mean"]).to(sess.device), torch.from_numpy(xs["cov"]).to(sess.device)
        stats = dc.stream_neuron_stats(sess, nudged, x_mean, cov_xx, int(xs["n"]))
        blocks = {s: torch.zeros(nudged.side(s).n_heads, nudged.side(s).n_neurons, dtype=torch.bool) for s in SIDES}
        blocks["q"][0, 0] = blocks["k"][k_head, 0] = True  # the planted dense neurons
        fits = {s: dc.fit_side(stats[s], cov_xx, nudged.side(s), blocks[s].to(sess.device), [1], cfg.eval.rrr_ridge)
                for s in SIDES}
        one = dc.BlockSet(q=fits["q"], k=fits["k"], scopes=dc.SCOPES, stages=("none", "mean"), fit_stages=(),
                          logits=False, vs_intact=True, token_stages=(), logit_blocks=False)
        out = dc.evaluate_sets(sess, nudged, x_mean, [one], record_intact=True)
        # what such a pass measures in the untouched heads does move (so the copy above is a copy)
        nat = measure.native_pass(sess.model, sess.adapter, sess.pool.eval_windows(0))
        keep = {s: (~blocks[s]).float().to(sess.device) for s in SIDES}
        removed = nudged.attend(sess.adapter, nat["x"], q_mask=keep["q"], k_mask=keep["k"])
        moved_kl = dc._attn_kl(nat["logp"], removed["logp"]).mean(2).cpu().numpy()  # [n_docs, Hq]
    untouched = ~affected["both"]
    assert (moved_kl[:, untouched] != out["intact"]["kl_attn"][:, untouched]).all()
    for ci, scope in enumerate(dc.SCOPES):
        untouched = ~affected[scope]
        for si in range(2):
            measured, against_intact = out["sets"][0]["kl_attn"][ci, si], out["sets"][0]["kl_attn_vs"][ci, si]
            assert np.array_equal(measured[:, untouched], out["intact"]["kl_attn"][:, untouched]), (scope, si)
            assert (against_intact[:, untouched] == 0).all() and (against_intact[:, ~untouched] > 0).all()
    # (3)
    monkeypatch.setattr(dc, "load_folded", nudged_attention(0.0, 1e-3, passes))
    dc.decompose_arm(sess, 0, "A2", force=True)
    moved = load_npz(sess.paths.decompose_npz(0, "A2"))
    n_stage = len(dc.stage_names(cfg.eval.rrr_ranks))
    for ci, scope in enumerate(dc.SCOPES):
        aff = affected[scope]
        for si in range(1 + n_stage):
            where = f"scope {scope}, stage {si}"
            got, before = moved["kl_attn_doc_head"][0, ci, si], plain["kl_attn_doc_head"][0, ci, si]
            assert np.array_equal(got[:, ~aff], before[:, ~aff]), where
            assert (got[:, aff] != before[:, aff]).all() if si > 0 else np.array_equal(got, before), where
    for j in range(cfg.eval.neighbor_sets):
        got, before = moved["nb_kl_attn_doc_head"][j], plain["nb_kl_attn_doc_head"][j]  # [n_stage, n_docs, Hq]
        assert np.array_equal(got[:, :, ~nb_touched[j]], before[:, :, ~nb_touched[j]]), j
        assert (got[:, :, nb_touched[j]] != before[:, :, nb_touched[j]]).all(), j
    # (4)
    monkeypatch.setattr(dc, "load_folded", nudged_attention(1e-2, 0.0, passes))
    with pytest.raises(RuntimeError, match="blocks and heads do not belong together"):
        dc.decompose_arm(sess, 0, "A2", force=True)


def test_stream_statistics_are_the_moments_of_the_raw_stream(tmp_path):
    sess = make_session(tmp_path, "qwen", cfg=tiny_cfg(seeds=(0,)))
    ad, g = sess.adapter, sess.adapter.geometry
    folded = make_arm_weights(sess, 0, sess.cfg.arm("A2"), save=False)
    xs = measure.load_or_compute_xstats(sess.paths.xstats_npz, sess.model, ad, sess.pool.stream_val_ids())
    x_mean, cov_xx = torch.from_numpy(xs["mean"]), torch.from_numpy(xs["cov"])
    stats = dc.stream_neuron_stats(sess, folded, x_mean, cov_xx, int(xs["n"]))
    x = ad.capture_x(sess.model, sess.pool.stream_val_ids())
    X = x.reshape(-1, g.d_model).double()
    Xc = X - X.mean(0)
    for s in SIDES:
        side = folded.side(s)
        z = acts(side, x).reshape(len(X), side.n_heads, side.n_neurons).double()
        zc = z - z.mean(0)
        np.testing.assert_allclose(stats[s].mean_z, z.mean(0), rtol=1e-6, atol=1e-9)
        np.testing.assert_allclose(stats[s].cov_xz, torch.einsum("nm,nha->hma", Xc, zc) / len(X), rtol=1e-5, atol=1e-7)
        np.testing.assert_allclose(stats[s].cov_zz, torch.einsum("nha,nhb->hab", zc, zc) / len(X), rtol=1e-5, atol=1e-7)
    # statistics of another stream are refused: wrong count, shifted mean, rescaled covariance
    with pytest.raises(RuntimeError, match="do not describe the held-out stream"):
        dc.stream_neuron_stats(sess, folded, x_mean, cov_xx, int(xs["n"]) + 1)
    with pytest.raises(RuntimeError, match="do not describe the held-out stream"):
        dc.stream_neuron_stats(sess, folded, x_mean + 0.05 * X.std(0), cov_xx, int(xs["n"]))
    with pytest.raises(RuntimeError, match="do not describe the held-out stream"):
        dc.stream_neuron_stats(sess, folded, x_mean, cov_xx * 1.05, int(xs["n"]))
    # count, mean and variances right, the correlations wrong (every off-diagonal entry halved)
    halved = cov_xx.clone()
    halved[~torch.eye(g.d_model, dtype=torch.bool)] *= 0.5
    np.testing.assert_array_equal(torch.diagonal(halved), torch.diagonal(cov_xx))
    with pytest.raises(RuntimeError, match="do not describe the held-out stream.*covariance"):
        dc.stream_neuron_stats(sess, folded, x_mean, halved, int(xs["n"]))
    # the regression refuses moments that do not belong together: with the layer-input covariance
    # scaled by 1/10 the in-sample R2 of the full map is ten times the true one, above 1
    block = torch.zeros(g.n_q_heads, folded.q.n_neurons, dtype=torch.bool)
    block[:, :6] = True
    fit = dc.fit_side(stats["q"], cov_xx, folded.q, block, [1], sess.cfg.eval.rrr_ridge)
    assert (fit.r2_in["lin"] > 0.1).any() and (fit.r2_in["lin"] <= 1).all()
    with pytest.raises(RuntimeError, match="more than all of it"):
        dc.fit_side(stats["q"], cov_xx * 0.1, folded.q, block, [1], sess.cfg.eval.rrr_ridge)


# --------------------------------------------------------------------------- neighbour sampling
def test_sample_neighbor_set_matches_credit_within_tolerance():
    rng = np.random.default_rng(0)
    credit_head = rng.dirichlet(np.ones(40))
    dense = np.zeros(40, dtype=bool)
    dense[:3] = True
    fires = np.ones(40)
    c_d = credit_head[dense].sum()
    sizes = set()
    for seed in range(50):
        mask = dc.sample_neighbor_set(credit_head, dense, fires, 0.10, np.random.default_rng(seed))
        assert mask is not None and mask.dtype == bool and mask.shape == (40,)
        assert not (mask & dense).any()
        assert c_d * 0.9 <= credit_head[mask].sum() <= c_d * 1.1
        sizes.add(int(mask.sum()))
    assert len(sizes) > 1  # random sets, not one fixed answer
    a = dc.sample_neighbor_set(credit_head, dense, fires, 0.10, np.random.default_rng(7))
    b = dc.sample_neighbor_set(credit_head, dense, fires, 0.10, np.random.default_rng(7))
    assert np.array_equal(a, b)
    with pytest.raises(ValueError, match="equal length"):
        dc.sample_neighbor_set(credit_head, dense[:-1], fires[:-1], 0.10, rng)
    with pytest.raises(ValueError, match="equal length"):
        dc.sample_neighbor_set(credit_head, dense, fires[:-1], 0.10, rng)


@pytest.mark.parametrize("credit_kind", ["dirichlet", "lognormal"])
def test_neighbour_walk_has_no_downward_bias(credit_kind):
    """Over 200 draws on a planted credit distribution the achieved credit, relative to the
    target, averages 1 within 0.02: the set closer to the target is taken, the last prefix below
    or the first at or above it, not the first prefix that enters the tolerance band (which
    stops below the target)."""
    rng = np.random.default_rng(4)
    M = 64
    credit_head = rng.dirichlet(np.ones(M)) if credit_kind == "dirichlet" else rng.lognormal(0.0, 1.5, M)
    credit_head = credit_head / credit_head.sum()
    dense = np.zeros(M, dtype=bool)
    dense[:5] = True
    target = dc.neighbor_target(credit_head, dense)
    ratios = []
    for j in range(200):
        mask = dc.sample_neighbor_set(credit_head, dense, np.ones(M), 0.10, np.random.default_rng([3, j]))
        assert mask is not None
        ratios.append(credit_head[mask].sum() / target)
    ratios = np.asarray(ratios)
    assert abs(ratios.mean() - 1) < 0.02
    assert (np.abs(ratios - 1) <= 0.10 + 1e-12).all() and ratios.std() > 0.01  # random, within the band
    assert (ratios < 1).mean() > 0.2 and (ratios > 1).mean() > 0.2  # below and above the target


class _SecondAttempt(Exception):
    pass


class _OneOrder:
    """Stands in for the generator of one attempt: hands out ``order`` once; a second attempt
    (the first one was rejected) raises ``_SecondAttempt``."""

    def __init__(self, order):
        self.order, self.used = np.asarray(order), False

    def permutation(self, n):
        if self.used:
            raise _SecondAttempt
        assert n == self.order.size
        self.used = True
        return self.order.copy()


@pytest.mark.parametrize("sparse, exact_mean", [
    ([1.37, 0.45, 0.11, 0.13, 0.09, 0.14, 0.12], 0.98636),  # one candidate above the band, one at half
    ([0.95, 0.95, 0.11, 0.13, 0.09, 0.14, 0.12], 1.01182),  # two candidates just below the band
], ids=["one_above_one_half", "two_below_the_band"])
def test_neighbour_walk_on_lumpy_credit_is_the_rule_for_every_order(sparse, exact_mean):
    """Lumpy credit, seven candidates (credit in units of the block's credit, which is the
    target): for every one of the 5040 orders, one attempt of the module takes exactly the set
    :func:`walk_once` takes, and rejects exactly the orders the rule rejects.  Attempts are
    independent, so an accepted set is a uniformly random one of the accepted orders: the exact
    mean credit of the module's sets is the mean over those orders.  On these profiles it is
    not 1 (the rule keeps every set within the band, not the mean at the target), and the
    module's draws with a real generator reproduce the exact value within 4 standard errors."""
    sparse = np.asarray(sparse, dtype=np.float64)
    credit_head = np.concatenate([[0.5, 0.5], sparse]) / (1.0 + sparse.sum())
    dense = np.zeros(credit_head.size, dtype=bool)
    dense[:2] = True
    rate = np.ones(credit_head.size)
    target = dc.neighbor_target(credit_head, dense)
    assert target == pytest.approx(1.0 / (1.0 + sparse.sum()), rel=1e-12)  # c_D: below half the rest
    cand = np.flatnonzero(~dense)
    accepted_ratios, n_rejected = [], 0
    for order in itertools.permutations(range(cand.size)):
        taken, value, accepted = walk_once(credit_head, cand[list(order)], target, 0.10)
        try:
            mask = dc.sample_neighbor_set(credit_head, dense, rate, 0.10, _OneOrder(order))
        except _SecondAttempt:
            mask = None
        assert (mask is not None) == accepted, order
        if accepted:
            assert np.array_equal(np.flatnonzero(mask), np.sort(taken)), order
            accepted_ratios.append(value / target)
        else:
            n_rejected += 1
    assert 0 < n_rejected < 5040
    exact = float(np.mean(accepted_ratios))
    assert exact == pytest.approx(exact_mean, abs=1e-5)
    assert abs(exact - 1) > 0.01
    drawn = []
    for j in range(3000):
        mask = dc.sample_neighbor_set(credit_head, dense, rate, 0.10, np.random.default_rng([7, j]))
        drawn.append(credit_head[mask].sum() / target)
    drawn = np.asarray(drawn)
    assert abs(drawn.mean() - exact) < 4 * drawn.std() / np.sqrt(drawn.size)


def test_neighbour_candidates_fire_and_may_lack_credit():
    """Candidates are the non-dense neurons that fire on the documents (rate above 0), with or
    without credit: a silent neuron never joins a set, a firing one without credit can."""
    dense = np.zeros(12, dtype=bool)
    dense[:2] = True
    credit_head = np.concatenate([[0.1, 0.1], np.full(4, 0.2), np.zeros(6)])  # target 0.2: one neuron + zeros
    rate = np.concatenate([[0.6, 0.5], np.full(4, 0.1), [0.05, 0.05, 0.05, 0.0, 0.0, 0.0]])
    zero_in_sets = np.zeros(12, dtype=int)
    for j in range(40):
        mask = dc.sample_neighbor_set(credit_head, dense, rate, 0.10, np.random.default_rng(j))
        assert mask is not None and credit_head[mask].sum() == pytest.approx(0.2)
        assert not mask[9:].any()  # never a silent neuron
        zero_in_sets += mask
    assert zero_in_sets[6:9].sum() > 0  # firing neurons without credit do join the sets
    # without any firing candidate there is no set
    assert dc.sample_neighbor_set(credit_head, dense, np.r_[0.6, 0.5, np.zeros(10)], 0.10,
                                  np.random.default_rng(0)) is None


def test_neighbour_target_is_the_smaller_of_the_block_credit_and_half_the_rest():
    """Preregistration: target ``min(c_D, 0.5 * c_S)``; equal to ``c_D`` up to a third of the
    head's credit, half the credit of the other neurons above."""
    tol = 0.10
    dense = np.zeros(12, dtype=bool)
    dense[:2] = True
    fires = np.ones(12)
    for c_d, want in ((0.2, 0.2), (1 / 3, 1 / 3), (0.8, 0.1)):
        credit_head = np.concatenate([[c_d / 2, c_d / 2], np.full(10, (1 - c_d) / 10)])
        assert dc.neighbor_target(credit_head, dense) == pytest.approx(want, rel=1e-12)
    # 80 % in the block: every set carries 0.1 of the head's credit (ratio 0.125 of the block's)
    credit_head = np.concatenate([[0.5, 0.3], np.full(10, 0.02)])
    for seed in range(20):
        mask = dc.sample_neighbor_set(credit_head, dense, fires, tol, np.random.default_rng(seed))
        assert mask is not None and not (mask & dense).any()
        assert 0.1 * (1 - tol) - 1e-12 <= credit_head[mask].sum() <= 0.1 * (1 + tol) + 1e-12
        assert mask.sum() == 5  # 5 x 0.02: the only sums of 0.02 steps within [0.09, 0.11]
    # undefined or zero targets: no set
    assert np.isnan(dc.neighbor_target(np.full(12, np.nan), dense))  # no credit in the head
    assert np.isnan(dc.neighbor_target(np.full(12, 1 / 12), np.zeros(12, dtype=bool)))  # no block
    all_in_block = np.concatenate([[0.6, 0.4], np.zeros(10)])
    assert dc.neighbor_target(all_in_block, dense) == 0.0
    assert dc.sample_neighbor_set(all_in_block, dense, fires, tol, np.random.default_rng(0)) is None
    with pytest.raises(ValueError, match="equal length"):
        dc.neighbor_target(credit_head, dense[:-1])
    # in a draw: target ratios and the number of neurons without credit in every set
    credit = {"q": np.stack([np.concatenate([[0.5, 0.3], np.full(10, 0.02)]),
                             np.concatenate([[0.05, 0.05], np.full(6, 0.15), np.zeros(4)]),
                             all_in_block]),
              "k": np.full((1, 12), 1 / 12)}
    blocks = {"q": np.stack([dense, dense, dense]), "k": np.zeros((1, 12), dtype=bool)}
    rates = {"q": np.ones((3, 12)), "k": np.ones((1, 12))}
    sets = dc.draw_neighbor_sets(credit, blocks, rates, 6, tol, seed=3, arm="A2")
    np.testing.assert_allclose(sets["q"]["target_ratio"], [0.125, 1.0, 0.0], rtol=1e-12)
    assert np.isnan(sets["k"]["target_ratio"]).all()
    ratio = sets["q"]["ratio"]
    assert (np.abs(ratio[:, 0] / 0.125 - 1) <= tol + 1e-9).all()
    assert np.isnan(ratio[:, 1:]).all()  # 0.1 cannot be formed from 0.15 steps; all credit in the block
    assert (sets["q"]["zero_credit"][:, 0] == 0).all() and (sets["q"]["zero_credit"][:, 1:] == -1).all()
    with_zero = np.concatenate([[0.1, 0.1], np.full(4, 0.2), np.zeros(6)])  # target 0.2: one neuron + zeros
    sets = dc.draw_neighbor_sets({"q": with_zero[None], "k": np.full((1, 12), 1 / 12)},
                                 {"q": dense[None], "k": np.zeros((1, 12), dtype=bool)},
                                 {"q": np.ones((1, 12)), "k": np.ones((1, 12))}, 20, tol, seed=0, arm="A2")
    zero = sets["q"]["zero_credit"][:, 0]
    np.testing.assert_array_equal(zero, (sets["q"]["mask"][:, 0] & (with_zero == 0)).sum(1))
    np.testing.assert_array_equal(sets["q"]["size"][:, 0], zero + 1)
    assert zero.max() > 0  # neurons without credit do join the sets (the walk adds them for free)
    with pytest.raises(ValueError, match="do not match the dense mask"):
        dc.draw_neighbor_sets(credit, blocks, {"q": np.ones((3, 11)), "k": np.ones((1, 12))}, 1, tol, seed=0, arm="A2")


def test_pooled_block_credit_and_uncovered_share_known_answers():
    """Five strong links, written out as their credit shares over the four neurons of one side:
    L1 = (.5, .5, 0, 0) and L2 = (.25, .25, .25, .25) in head 0 of document 0, L3 in head 0 of
    document 1 without positive mass on this side (all shares 0), L4 = (0, 0, 1, 0) and
    L5 = (.1, .2, .3, .4) in head 1 of document 1.  Four links have positive mass: the block of
    head 0 (neuron 0) holds (.5 + .25) / 4, that of head 1 (neuron 2) (1 + .3) / 4, that of
    head 2 nothing; dividing by the five strong links instead would give .15 and .26."""
    links = {"L1": (0, 0, [0.5, 0.5, 0.0, 0.0]), "L2": (0, 0, [0.25, 0.25, 0.25, 0.25]),
             "L3": (1, 0, [0.0, 0.0, 0.0, 0.0]), "L4": (1, 1, [0.0, 0.0, 1.0, 0.0]),
             "L5": (1, 1, [0.1, 0.2, 0.3, 0.4])}
    credit_doc = np.zeros((2, 3, 4))
    for doc, head, shares in links.values():
        credit_doc[doc, head] += shares
    dense = np.array([[True, False, False, False], [False, False, True, False], [True, True, False, False]])
    got = dc.pooled_block_credit(credit_doc, dense)
    np.testing.assert_allclose(got, [0.75 / 4, 1.3 / 4, 0.0], rtol=1e-15)
    assert got.sum() == pytest.approx((credit_doc * dense[None]).sum() / 4, rel=1e-15)  # the side's dense credit
    # no link with positive mass on this side: no credit anywhere
    np.testing.assert_array_equal(dc.pooled_block_credit(np.zeros((2, 3, 4)), dense), [0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="does not match"):
        dc.pooled_block_credit(credit_doc, dense[:2])
    block = {"q": np.array([0.2, 0.3, 0.0]), "k": np.array([0.1, 0.4])}
    # a block counts as uncovered if fewer than half of the draws found its set (here: fewer than 2 of 4)
    n_matched = {"q": np.array([1, 2, 0]), "k": np.array([4, 0])}
    assert dc.uncovered_share(block, n_matched, 4) == pytest.approx((0.2 + 0.4) / 1.0)
    n_matched = {"q": np.array([2, 2, 0]), "k": np.array([4, 3])}
    assert dc.uncovered_share(block, n_matched, 4) == 0.0
    assert dc.uncovered_share(block, {"q": np.array([1, 1, 1]), "k": np.array([1, 1])}, 3) == pytest.approx(1.0)
    assert np.isnan(dc.uncovered_share(block, n_matched, 0))
    assert np.isnan(dc.uncovered_share({"q": np.zeros(3), "k": np.zeros(2)}, n_matched, 4))


def test_coverage_and_uncovered_damage_share_known_answers():
    """Planted masks, six query heads reading three key heads (GQA, q_to_k = 0 0 1 1 2 2), three
    draws.  Key head 0 has a block without a set in draw 1: neither query head reading it is
    covered there.  Key head 1 and query heads 2 and 4 have no block: query head 2 reads none and
    is covered in every draw (but never valid).  Query head 3 finds its set in draw 0 only, key
    head 2 in no draw (a block with target 0): both lack a comparison set (fewer than half of
    three draws), and so query heads 3, 4 and 5 read an uncovered block."""
    q2k = (0, 0, 1, 1, 2, 2)
    has = {"q": np.array([True, True, False, True, False, True]), "k": np.array([True, False, True])}
    T, F = True, False
    matched = {"q": np.array([[T, T, F, T, F, T], [T, T, F, F, F, T], [T, T, F, F, F, T]]),
               "k": np.array([[T, F, F], [F, F, F], [T, F, F]])}
    covered, valid = dc._head_coverage(matched, has, q2k)
    assert covered.tolist() == [[T, T, T, T, F, F], [F, F, T, F, F, F], [T, T, T, F, F, F]]
    assert valid.tolist() == [[T, T, F, T, F, F], [F, F, F, F, F, F], [T, T, F, F, F, F]]
    n_matched = {s: matched[s].sum(0) for s in SIDES}
    uncovered = dc.uncovered_blocks(has, n_matched, 3)
    assert uncovered["q"].tolist() == [F, F, F, T, F, F] and uncovered["k"].tolist() == [F, F, T]
    # two of four draws is half: covered; one of four is not
    assert dc.uncovered_blocks({"q": np.array([T, T]), "k": np.array([T])},
                               {"q": np.array([2, 1]), "k": np.array([0])}, 4)["q"].tolist() == [F, T]
    # the damage share: negative damage counts as 0 in numerator and denominator
    damage = np.array([0.4, -0.2, 0.0, 0.3, 0.5, -0.1])
    assert dc.uncovered_damage_share(damage, has, uncovered, q2k) == pytest.approx((0.3 + 0.5) / (0.4 + 0.3 + 0.5),
                                                                                  rel=1e-15)
    assert dc.uncovered_damage_share(np.array([0.4, 0.2, 0.0, 0.0, 0.0, 0.0]), has, uncovered, q2k) == 0.0
    assert np.isnan(dc.uncovered_damage_share(np.minimum(damage, 0.0), has, uncovered, q2k))  # no positive damage
    nothing = {s: np.zeros_like(has[s]) for s in SIDES}
    assert np.isnan(dc.uncovered_damage_share(damage, nothing, nothing, q2k))  # no dense block
    with pytest.raises(ValueError, match="one entry per query head"):
        dc.uncovered_damage_share(damage[:4], has, uncovered, q2k)
    # S_h from the stored float32 KL: stage none minus the intact arm, primary definition, scope both
    gen = np.random.default_rng(0)
    kl = gen.uniform(0.0, 1.0, (2, 3, 4, 5, 6)).astype(np.float32)
    want = (kl[0, 0, 1].astype(np.float64) - kl[0, 0, 0].astype(np.float64)).mean(0)
    np.testing.assert_array_equal(dc.dense_damage_head(kl), want)
    # a KL that is not finite: S_h is what the float arithmetic gives, and the damage share is unknown
    kl[0, 0, 1, 2, 4] = np.inf  # stage none of head 4 in one document: S_4 = +inf
    kl[0, 0, :2, :, 1] = np.inf  # head 1 at the intact arm and at stage none: inf - inf, S_1 = NaN
    kl[0, 0, 0, 3, 5] = np.nan  # the intact arm of head 5 in one document: S_5 = NaN
    kl[1, 0, 1, :, 0] = np.inf  # another definition: not part of S_h
    kl[0, 1, 1, :, 0] = np.inf  # another scope: not part of S_h
    want[4], want[1], want[5] = np.inf, np.nan, np.nan
    np.testing.assert_array_equal(dc.dense_damage_head(kl), want)  # NaN where NaN, inf where inf
    finite = np.array([0.4, 0.2, 0.0, 0.3, 0.5, 0.1])
    for head in range(6):  # heads 0-2 read no uncovered block, heads 3-5 do
        for value in (np.inf, -np.inf, np.nan):
            unknown = finite.copy()
            unknown[head] = value
            assert np.isnan(dc.uncovered_damage_share(unknown, has, uncovered, q2k)), (head, value)


@pytest.mark.parametrize("arch", ["neox", "qwen"])
def test_uncovered_blocks_and_damage_share_on_planted_heads(tmp_path, arch):
    """End to end on the near-native start (A2dense): half of the neurons of every head moved to
    a 10 % firing rate (candidates for the neighbour sets), all of query head 3 and of the key
    head it reads, so that head reads no dense block.  Query head 1 and key head 0 get no
    credit at all (no strong link there): their blocks have target 0 and never a set.  Expected:
    uncovered blocks q [1], k [0]; covered heads 2 and 3 in every draw (head 3 reads no block,
    head 2 only blocks with sets), valid head 2 only; the credit share of the uncovered blocks
    0, their damage share -- the removal damage of the heads that read them, by hand from the
    stored per-head attention KL -- above one half; head 3's damage exactly 0."""
    cfg = small_decompose_cfg(neighbor_sets=4, neighbor_sets_logits=0)
    sess = make_session(tmp_path, arch, cfg=cfg)
    g = sess.adapter.geometry
    q2k = list(g.q_to_k)
    no_block = {"q": 3, "k": q2k[3]}
    _, stored = sparse_half_arm(sess, cfg, no_block)
    dense = {s: stored[f"rate_{s}"][0].astype(np.float64) >= 0.2 for s in SIDES}
    assert dense["q"].any(1).tolist() == [True, True, True, False]
    assert dense["k"].any(1).tolist() == [h != no_block["k"] for h in range(g.n_k_heads)]
    stored["credit_q_doc"][:, 1] = 0.0
    stored["credit_k_doc"][:, 0] = 0.0
    atomic_save_npz(sess.paths.eval_npz(0, "A2dense"), **stored)
    res = dc.decompose_arm(sess, 0, "A2dense")
    npz = load_npz(sess.paths.decompose_npz(0, "A2dense"))
    check_skips(res["skipped"], expected_skips(res, stored, npz, cfg))
    nb = res["neighbors"]
    assert nb["n_matched"]["q"] == [4, 0, 4, -1] and nb["n_matched"]["k"][0] == 0
    assert nb["uncovered_blocks"] == {"q": [1], "k": [0]}
    assert np.array_equal(npz["nb_covered_head"], np.tile([False, False, True, True], (4, 1)))
    assert np.array_equal(npz["nb_valid_head"], np.tile([False, False, True, False], (4, 1)))
    assert as_float(nb["uncovered_share"]) == 0.0  # the credit does not see these blocks ...
    kl = npz["kl_attn_doc_head"][0, 0].astype(np.float64)  # primary definition, scope both
    damage = (kl[1] - kl[0]).mean(0)  # stage none minus the intact arm, mean over the documents
    assert numbers(nb["dense_damage_head"]).tolist() == damage.tolist()
    assert damage[3] == 0.0 and (damage[:3] > 0).all()  # head 3 reads no block: nothing removed
    want = damage[[0, 1]].sum() / damage[:3].sum()  # heads 0 and 1 read an uncovered block
    assert nb["uncovered_damage_share"] == pytest.approx(want, rel=1e-12)
    assert nb["uncovered_damage_share"] > 0.5  # ... the damage does


@pytest.mark.parametrize("arch", ["neox", "qwen"])
def test_a_damage_that_is_not_finite_leaves_the_share_unknown(tmp_path, arch, monkeypatch):
    """Planted: the attention KL of query head 1 is +inf wherever its pattern is modified (the
    intact arm's KL stays finite), on the near-native start of :func:`sparse_half_arm`, where
    every head has a positive damage.  The stage runs to the end: S_1 is stored as it is
    (inf in the NPZ, "Infinity" in the JSON), the other S_h are the recomputation from the NPZ,
    uncovered_damage_share is null (preregistration, section 6: missing for a seed with a block
    is "nicht prüfbar") and ``skipped["neighbors/damage"]`` names head 1; the rest of the
    neighbour control is computed as usual."""
    cfg = small_decompose_cfg(neighbor_sets=2, neighbor_sets_logits=0)
    sess = make_session(tmp_path, arch, cfg=cfg)
    _, stored = sparse_half_arm(sess, cfg)
    real = dc._untouched_as_intact

    def planted(kl, kl0, affected):
        out = real(kl, kl0, affected)
        if bool(affected[1]):
            out = out.clone()
            out[:, 1] = float("inf")
        return out

    monkeypatch.setattr(dc, "_untouched_as_intact", planted)
    summary = dc.run_decomposition(sess, arms=["A2dense"])
    assert summary["decomposed"] == [[0, "A2dense"]]
    res = read_json(sess.paths.decompose_json(0, "A2dense"))
    npz = load_npz(sess.paths.decompose_npz(0, "A2dense"))
    kl = npz["kl_attn_doc_head"][0, 0].astype(np.float64)  # primary definition, scope both
    assert np.isinf(kl[1, :, 1]).all() and np.isfinite(kl[0]).all() and np.isfinite(np.delete(kl[1], 1, 1)).all()
    damage = (kl[1] - kl[0]).mean(0)
    nb = res["neighbors"]
    assert nb["dense_damage_head"][1] == "Infinity"
    stored_damage = numbers(nb["dense_damage_head"])
    assert np.delete(stored_damage, 1).tolist() == np.delete(damage, 1).tolist()
    assert (np.delete(damage, 1) > 0).all()  # without the planted KL the share would be a number
    assert nb["uncovered_damage_share"] is None
    assert res["skipped"]["neighbors/damage"] == (
        "the damage S_h of the dense removal is not finite in query heads [1] (an attention KL of the intact arm or "
        "of stage none, scope both, is not finite): uncovered_damage_share is null")
    assert math.isfinite(as_float(nb["uncovered_share"])) and set(nb["uncovered_blocks"]) == {"q", "k"}
    check_skips(res["skipped"], expected_skips(res, stored, npz, cfg))


def lumpy_credit(dense, rate, kind, offset):
    """Within-head credit ``[M]`` of one head on which the walk rarely ends within the tolerance:
    the block ``dense`` holds T; the firing non-dense candidates (ascending index, rolled by
    ``offset``) all carry credit -- "thirds": the first three T/3 each, every other one 0.8 T;
    "halves": the first two T/2 each, every other one 0.7 T (T such that the head sums to 1).
    The target is T, and a walk ends within T (1 +- 0.1) only if the thirds (halves) come first:
    any other start passes T by at least 0.13 T or stops below it by at least 0.2 T."""
    cand = np.roll(np.flatnonzero(~dense & (rate > 0)), -offset)
    n_first, first, other = {"thirds": (3, 1 / 3, 0.8), "halves": (2, 1 / 2, 0.7)}[kind]
    t = 1.0 / (2 + other * (len(cand) - n_first))
    share = np.zeros(dense.shape)
    share[dense] = t / dense.sum()
    share[cand[:n_first]] = first * t
    share[cand[n_first:]] = other * t
    return share


@pytest.mark.parametrize("arch, plants", [("neox", {("q", 0): ("halves", 0)}),
                                          ("qwen", {("q", 0): ("thirds", 1), ("k", 0): ("halves", 2)})])
def test_a_block_needs_its_set_in_half_of_the_planned_draws(tmp_path, arch, plants):
    """Coverage counts the PLANNED draws (eval.neighbor_sets = 4), not the draws in which some
    block found its set.  The near-native start of :func:`sparse_half_arm` (every head and side
    has a block and at least 16 firing non-dense candidates) with :func:`lumpy_credit` in every
    head ("thirds", offset 0, except ``plants``), so that a block finds its set in some draws
    and not in others.  The exceptions are chosen so that, with the generator of seed 0 and arm
    A2dense, no block finds its set in more than two of the four draws, some in exactly one, and
    query head 0 and the key head it reads in exactly two (checked below).  A block found in one
    of the four planned draws has no comparison set, one found in two (exactly half) has one;
    dividing by the largest number of draws in which any block matched (two) would cover both.
    Expected numbers: the matched draws of the reference walk (:func:`reference_neighbor_sets`),
    and from them uncovered_blocks, nb_covered_head, uncovered_share (block credit of the
    uncovered blocks over all block credit, from the stored credit) and uncovered_damage_share
    (by hand from the stored per-head attention KL), which lies strictly between 0 and 1."""
    n_draws = 4
    cfg = small_decompose_cfg(neighbor_sets=n_draws, neighbor_sets_logits=0)
    sess = make_session(tmp_path, arch, cfg=cfg)
    q2k = list(sess.adapter.geometry.q_to_k)
    _, stored = sparse_half_arm(sess, cfg)
    n_docs, tol = sess.pool.n_docs, cfg.eval.neighbor_credit_tol
    dense = {s: stored[f"rate_{s}"][0].astype(np.float64) >= 0.2 for s in SIDES}
    rate0 = {s: stored[f"rate_{s}"][0] for s in SIDES}
    for s in SIDES:
        assert dense[s].any(1).all() and ((~dense[s] & (rate0[s] > 0)).sum(1) >= 16).all()
        share = np.stack([lumpy_credit(dense[s][h], rate0[s][h], *plants.get((s, h), ("thirds", 0)))
                          for h in range(dense[s].shape[0])])
        stored[f"credit_{s}_doc"] = np.repeat(share[None] / n_docs, n_docs, axis=0).astype(np.float32)
    atomic_save_npz(sess.paths.eval_npz(0, "A2dense"), **stored)
    res = dc.decompose_arm(sess, 0, "A2dense")
    npz = load_npz(sess.paths.decompose_npz(0, "A2dense"))
    nb = res["neighbors"]
    assert nb["n_draws"] == n_draws

    p = {s: stored[f"credit_{s}_doc"].astype(np.float64).sum(0) for s in SIDES}  # [H, M]
    credit_head = {s: p[s] / p[s].sum(1, keepdims=True) for s in SIDES}
    want_sets = reference_neighbor_sets(credit_head, dense, rate0, n_draws, tol, 0, "A2dense")
    for s in SIDES:
        assert np.array_equal(npz[f"nb_mask_{s}"], want_sets[s]), s
    matched = {s: want_sets[s].any(2) for s in SIDES}  # [n_draws, H]
    counts = {s: matched[s].sum(0) for s in SIDES}
    # the plant: no block is matched in more than half of the planned draws, some in exactly one
    # (uncovered only when the planned draws count), query head 0 and its key block in exactly half
    every = np.concatenate([counts["q"], counts["k"]]).tolist()
    assert max(every) == n_draws // 2 and 1 in every
    assert counts["q"][0] == counts["k"][q2k[0]] == n_draws // 2
    assert nb["n_matched"] == {s: counts[s].tolist() for s in SIDES}
    uncovered = {s: counts[s] < n_draws / 2 for s in SIDES}  # every head has a block here
    assert nb["uncovered_blocks"] == {s: np.flatnonzero(uncovered[s]).tolist() for s in SIDES}
    covered = matched["q"] & matched["k"][:, q2k]
    assert np.array_equal(npz["nb_covered_head"], covered) and np.array_equal(npz["nb_valid_head"], covered)
    block_credit = {s: (p[s] * dense[s]).sum(1) / p[s].sum() for s in SIDES}
    want_share = (sum(block_credit[s][uncovered[s]].sum() for s in SIDES)
                  / sum(block_credit[s].sum() for s in SIDES))
    assert 0 < want_share < 1 and as_float(nb["uncovered_share"]) == pytest.approx(want_share, rel=1e-9)
    kl = npz["kl_attn_doc_head"][0, 0].astype(np.float64)  # primary definition, scope both
    damage = np.maximum((kl[1] - kl[0]).mean(0), 0.0)  # stage none minus the intact arm
    reads = uncovered["q"] | uncovered["k"][q2k]
    assert not reads[0] and reads.any() and damage[0] > 0 and damage[reads].sum() > 0
    assert nb["uncovered_damage_share"] == pytest.approx(damage[reads].sum() / damage.sum(), rel=1e-12)
    check_skips(res["skipped"], expected_skips(res, stored, npz, cfg))


def test_impossible_neighbour_matches_are_flagged_not_forced():
    rng = np.random.default_rng(1)
    dense = np.zeros(10, dtype=bool)
    dense[:2] = True
    fires = np.ones(10)
    # the dense block holds all of the head's credit: nothing left to match
    assert dc.sample_neighbor_set(np.array([0.6, 0.4] + [0.0] * 8), dense, fires, 0.10, rng) is None
    # a block with 70 % of the credit is matched at half the rest: 4 x 0.0375 = 0.15
    heavy = np.array([0.4, 0.3] + [0.3 / 8] * 8)
    mask = dc.sample_neighbor_set(heavy, dense, fires, 0.10, rng)
    assert mask is not None and mask.sum() == 4 and heavy[mask].sum() == pytest.approx(0.15)
    # no credit on the dense block / no credit in the head at all / no dense block
    assert dc.sample_neighbor_set(np.array([0.0, 0.0] + [1 / 8] * 8), dense, fires, 0.10, rng) is None
    assert dc.sample_neighbor_set(np.full(10, np.nan), dense, fires, 0.10, rng) is None
    assert dc.sample_neighbor_set(np.full(10, 0.1), np.zeros(10, dtype=bool), fires, 0.10, rng) is None
    # every sparse neuron alone overshoots the target beyond the tolerance
    lumpy = np.array([0.05, 0.05] + [0.9 / 8] * 8)
    assert dc.sample_neighbor_set(lumpy, dense, fires, 0.10, rng) is None
    # the sums that can be formed (multiples of 0.2 / 0.9) miss the window around 0.3 / 0.9
    grid = np.array([0.15, 0.15, 0.2, 0.2, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0])
    grid = grid / grid.sum()
    assert dc.sample_neighbor_set(grid, dense, fires, 0.05, rng) is None
    # in a whole draw: one head matchable, one not
    credit = {"q": np.stack([np.full(10, 0.1), lumpy]), "k": np.full((1, 10), 0.1)}
    blocks = {"q": np.stack([dense, dense]), "k": np.zeros((1, 10), dtype=bool)}
    rates = {"q": np.ones((2, 10)), "k": np.ones((1, 10))}
    sets = dc.draw_neighbor_sets(credit, blocks, rates, 5, 0.10, seed=0, arm="A2")
    assert np.isfinite(sets["q"]["ratio"][:, 0]).all() and (sets["q"]["size"][:, 0] == 2).all()
    assert np.isnan(sets["q"]["ratio"][:, 1]).all() and (sets["q"]["size"][:, 1] == -1).all()
    assert not sets["q"]["mask"][:, 1].any() and np.isnan(sets["k"]["ratio"]).all()
    covered, valid = dc._head_coverage({s: np.isfinite(sets[s]["ratio"]) for s in SIDES},
                                       {s: blocks[s].any(1) for s in SIDES}, q_to_k=(0, 0))
    assert valid[:, 0].all() and not valid[:, 1].any()
    assert np.array_equal(covered, valid)  # both heads read a block


def test_neighbour_draws_follow_the_documented_protocol_on_planted_heads():
    """Every kind of head in one draw, in an order where each one's use of the generator moves
    the sets of the heads after it: no block, no credit in the head, a block with all of the
    credit (no permutation is drawn for these), candidates that even all together stay below
    the target (silent neurons hold most of the credit: one attempt, then no set), a target no
    sum of candidates meets (200 attempts, no set), and ordinary heads on both sides.  The sets
    of :func:`reference_neighbor_sets` (the protocol written out) and the module's are the same
    neuron for neuron, over 12 draws, two seeds and two arms; the summaries follow from them."""
    M = 12
    gen = np.random.default_rng(11)
    dense = np.zeros((7, M), dtype=bool)
    dense[1:, :2] = True
    credit_head = gen.uniform(0.5, 1.5, (7, M))
    rate = np.ones((7, M))
    credit_head[2] = np.nan  # no credit in the head
    credit_head[3, 2:] = 0.0  # the block holds all of the credit
    credit_head[4, :2], credit_head[4, 2:6], credit_head[4, 6:] = 2.0, 0.1, 3.0  # target 2 out of reach ...
    rate[4, 6:] = 0.0  # ... of the firing candidates (0.4 together)
    credit_head[5, :2], credit_head[5, 2:] = 0.025, 0.09  # target 0.05: one neuron overshoots, none fits
    credit_head[6, 2:] = gen.uniform(0.2, 0.4, M - 2)  # target about 2: sets of several neurons
    k_dense = np.zeros((3, M), dtype=bool)
    k_dense[:, :3] = True
    k_credit = gen.uniform(0.5, 1.5, (3, M))
    credit = {"q": credit_head / credit_head.sum(1, keepdims=True), "k": k_credit / k_credit.sum(1, keepdims=True)}
    blocks, rates = {"q": dense, "k": k_dense}, {"q": rate, "k": np.ones((3, M))}
    assert all(np.isnan(dc.neighbor_target(credit["q"][h], dense[h])) for h in (0, 2))
    assert dc.neighbor_target(credit["q"][3], dense[3]) == 0.0
    assert credit["q"][4][~dense[4] & (rate[4] > 0)].sum() < dc.neighbor_target(credit["q"][4], dense[4])
    for seed, arm in ((0, "A2"), (3, "A2dense")):
        got = dc.draw_neighbor_sets(credit, blocks, rates, 12, 0.10, seed, arm)
        want = reference_neighbor_sets(credit, blocks, rates, 12, 0.10, seed, arm)
        for s in SIDES:
            assert np.array_equal(got[s]["mask"], want[s]), (seed, arm, s)
            has = want[s].any(2)
            c_d = (credit[s] * blocks[s]).sum(1)
            with np.errstate(invalid="ignore"):
                ratio = np.where(has, (want[s] * credit[s][None]).sum(2) / c_d[None], np.nan)
            np.testing.assert_allclose(got[s]["ratio"], ratio, rtol=1e-12, equal_nan=True)
            assert np.array_equal(got[s]["size"], np.where(has, want[s].sum(2), -1))
        assert not got["q"]["mask"][:, [0, 2, 3, 4, 5]].any()  # the heads planted to find no set
        assert got["q"]["mask"][:, [1, 6]].any(2).all() and got["k"]["mask"].any(2).all()


# --------------------------------------------------------------------------- definitions
def test_block_definitions_follow_the_config():
    cfg = tiny_cfg(seeds=(0,))
    assert dc.block_definitions(cfg) == [
        {"name": "primary", "source": "offset:0", "tau": 0.2}, {"name": "thr10", "source": "offset:0", "tau": 0.1},
        {"name": "thr50", "source": "offset:0", "tau": 0.5}, {"name": "win16", "source": "offset:16", "tau": 0.2},
        {"name": "win32", "source": "offset:32", "tau": 0.2}, {"name": "stream", "source": "stream", "tau": 0.2}]
    cfg.eval.dense_thresholds, cfg.eval.dense_primary, cfg.data.eval_offsets = [0.25, 0.125], 0.25, [0, 512, 1024]
    assert [d["name"] for d in dc.block_definitions(cfg)] == ["primary", "thr12.5", "win512", "win1024", "stream"]
    rates = {"rate_q": np.array([[[0.1, 0.3]], [[0.3, 0.1]], [[0.0, 0.0]]], np.float32),
             "rate_k": np.zeros((3, 1, 2), np.float32), "rate_q_stream": np.array([[0.25, 0.2]], np.float32),
             "rate_k_stream": np.zeros((1, 2), np.float32)}
    got = dc.definition_rates(rates, dc.block_definitions(cfg), cfg.data.eval_offsets)
    np.testing.assert_array_equal(got["q"][:, 0], np.array([[0.1, 0.3], [0.1, 0.3], [0.3, 0.1], [0.0, 0.0],
                                                            [0.25, 0.2]], np.float32))
    assert got["q"].dtype == np.float32  # as stored
    masks = dc.dense_masks(got["q"], [d["tau"] for d in dc.block_definitions(cfg)])
    assert masks[:, 0].tolist() == [[False, True], [False, True], [True, False], [False, False], [True, False]]
    # the comparison is made on the stored float32 value read as float64, as the evaluation makes it
    assert not dc.dense_masks(np.full((1, 1, 1), 0.7, np.float32), [0.7])[0, 0, 0]  # float32(0.7) < 0.7
    assert dc.dense_masks(np.full((1, 1, 1), 0.7, np.float64), [0.7])[0, 0, 0]
    assert dc.dense_masks(np.full((1, 1, 1), 0.2, np.float32), [0.2])[0, 0, 0]  # float32(0.2) > 0.2
    with pytest.raises(ValueError, match="one threshold per definition"):
        dc.dense_masks(got["q"], [0.2])


def test_definitions_with_one_dense_set_share_numbers_and_primary_ignores_the_others(tmp_path, monkeypatch):
    """(c) Rates planted in the evaluation file (offsets 0, 4, 8, 16, 32): with P the primary
    set, A = P without one dense query neuron and B = P without one dense key neuron, the
    definitions primary, win4, win8, win16, win32, stream have the sets P, A, B, A, P, A.  Each
    one shares the numbers of the FIRST earlier definition with its set on both sides: win16
    and the stream those of win4 (not win16's, the stream's nearest), win32 the primary ones;
    win4 and win8 have their own, each that of its set removed by hand (B has P's query side, A
    has P's key side: a rule that compared one side only would give them P's numbers).  (f) The
    primary numbers do not depend on how many definitions are computed: with the primary
    definition alone they are identical."""
    cfg = small_decompose_cfg()  # thresholds [0.2]: no definition by threshold besides primary
    cfg.data.eval_offsets = [0, 4, 8, 16, 32]
    cfg.validate()
    assert [d[0] for d in expected_definitions(cfg)] == ["primary", "win4", "win8", "win16", "win32", "stream"]
    sess = make_session(tmp_path, "neox", cfg=cfg)
    ad = sess.adapter
    folded, stored = shifted_arm(sess, cfg)
    dense0 = {s: stored[f"rate_{s}"][0].astype(np.float64) >= 0.2 for s in SIDES}
    hq, aq = (int(v) for v in np.argwhere(dense0["q"])[0])
    hk, ak = (int(v) for v in np.argwhere(dense0["k"])[0])
    planted = dict(stored)
    for s in SIDES:
        planted[f"rate_{s}"] = np.stack([stored[f"rate_{s}"][0]] * 5)  # offset 0 stays as measured (rate guard)
    for row in (1, 3):  # win4, win16: A
        planted["rate_q"][row, hq, aq] = 0.0
    planted["rate_k"][2, hk, ak] = 0.0  # win8: B
    planted["rate_q_stream"], planted["rate_k_stream"] = planted["rate_q"][1].copy(), planted["rate_k"][1].copy()
    atomic_save_npz(sess.paths.eval_npz(0, "A2"), **planted)
    res = dc.decompose_arm(sess, 0, "A2")
    npz = load_npz(sess.paths.decompose_npz(0, "A2"))
    assert [d["same_set_as"] for d in res["definitions"]] == [None, None, None, "win4", "primary", "win4"]
    keys = ("kl_attn_doc_head", "kl_attn_vs_intact_doc_head", "kl_next_doc", "kl_next_vs_intact_doc")
    n_stage = len(res["stages"])
    for key in keys:
        for i, j in ((3, 1), (5, 1)):  # win16, stream: win4's arrays
            assert np.array_equal(npz[key][i], npz[key][j], equal_nan=True), (key, i)
        assert np.array_equal(npz[key][4, 0, :n_stage], npz[key][0, 0, :n_stage]), key  # win32: the primary's
        assert np.isnan(npz[key][4, 1:]).all() and np.isnan(npz[key][4, 0, n_stage:]).all()
        assert not np.array_equal(npz[key][1, 0, 1:n_stage], npz[key][2, 0, 1:n_stage]), key  # A and B differ
    for part in ("layer", "per_head_attn"):
        assert res[part]["win16"] == res[part]["win4"] == res[part]["stream"] != res[part]["win8"], part
    assert res["layer"]["win32"]["both"] == {st: res["layer"]["primary"]["both"][st] for st in res["stages"][:-1]}
    assert res["per_head_attn"]["win32"] == {st: res["per_head_attn"]["primary"][st] for st in res["stages"][:-1]}
    # the own sets of win4 (A) and win8 (B), removed by hand
    ids = sess.pool.eval_windows(0)
    nat = measure.native_pass(sess.model, ad, ids)
    for i, (side, head, neuron) in ((1, ("q", hq, aq)), (2, ("k", hk, ak))):
        keep = {s: torch.from_numpy(~npz[f"dense_mask_{s}"][i]).float() for s in SIDES}
        assert keep[side][head, neuron] == 1
        assert int((keep["q"] == 0).sum() + (keep["k"] == 0).sum()) == int(dense0["q"].sum() + dense0["k"].sum()) - 1
        att = ad.attend(nat["x"], raw_side(folded.q, nat["x"], keep=keep["q"]),
                        raw_side(folded.k, nat["x"], keep=keep["k"]))
        np.testing.assert_allclose(npz["kl_attn_doc_head"][i, 0, 1], kl_rows(nat["logp"], att["logp"]).mean(2),
                                   rtol=2e-3, atol=1e-6, err_msg=f"definition {i}")
        assert not np.allclose(npz["kl_attn_doc_head"][i, 0, 1], npz["kl_attn_doc_head"][0, 0, 1])

    # (f) the primary definition alone: the same numbers, bit for bit
    definitions = dc.block_definitions
    monkeypatch.setattr(dc, "block_definitions", lambda cfg: definitions(cfg)[:1])
    alone = dc.decompose_arm(sess, 0, "A2", force=True)
    alone_npz = load_npz(sess.paths.decompose_npz(0, "A2"))
    assert [d["name"] for d in alone["definitions"]] == ["primary"] and set(alone["layer"]) == {"primary"}
    assert set(alone_npz) == set(npz)
    for key, value in npz.items():
        per_definition = key in keys or key in ("computed", "dense_mask_q", "dense_mask_k", "def_names", "def_source",
                                                "def_tau")
        want = value[:1] if per_definition else value
        assert np.array_equal(alone_npz[key], want, equal_nan=value.dtype.kind == "f"), key
    for part in ("intact", "fit", "neighbors", "blocks_logit"):
        assert alone[part] == res[part], part
    assert alone["layer"]["primary"] == res["layer"]["primary"]
    assert alone["blocks"]["primary"] == res["blocks"]["primary"]


# --------------------------------------------------------------------------- special arms, guards
def test_pairs_the_config_does_not_plan_are_left_out_and_named_when_asked_for(tmp_path):
    """A (seed, arm) the config does not plan (the arm's ``seeds``) is neither decomposed nor
    missing.  Asked for by name (``seeds`` or ``arms`` given) it is listed under ``not_planned``;
    with both defaults nothing is listed.  A planned pair without weights is listed; a seed the
    config does not have raises."""
    cfg = tiny_cfg(seeds=(0, 1))
    cfg.arm("A2").seeds = [1]
    cfg.validate()
    assert [a.name for a in cfg.arms if a.budget_from is not None] == ["A2", "A2dense"]
    assert not cfg.planned(0, "A2") and cfg.planned(1, "A2") and cfg.planned(0, "A2dense")
    sess = make_session(tmp_path, "neox", cfg=cfg)
    nothing = {"decomposed": [], "skipped": [], "missing_eval": []}
    assert dc.run_decomposition(sess) == {**nothing, "missing_weights": [[0, "A2dense"], [1, "A2"], [1, "A2dense"]],
                                          "not_planned": [], "skipped_not_run": []}
    assert dc.run_decomposition(sess, seeds=[0], arms=["A2"]) == {**nothing, "missing_weights": [],
                                                                 "not_planned": [[0, "A2"]], "skipped_not_run": []}
    # the seeds given, the default arms; the arms given, every seed of the config
    assert dc.run_decomposition(sess, seeds=[1, 0]) == {
        **nothing, "missing_weights": [[1, "A2"], [1, "A2dense"], [0, "A2dense"]], "not_planned": [[0, "A2"]],
        "skipped_not_run": []}
    assert dc.run_decomposition(sess, arms=["A2dense", "A2"]) == {
        **nothing, "missing_weights": [[0, "A2dense"], [1, "A2dense"], [1, "A2"]], "not_planned": [[0, "A2"]],
        "skipped_not_run": []}
    assert dc.run_decomposition(sess, seeds=[1], arms=["A2"])["not_planned"] == []
    with pytest.raises(ValueError, match=r"seeds \[2\] are not in the config"):
        dc.run_decomposition(sess, seeds=[0, 2])


def sparse_arm(sess, seed=0, arm="A2", shift=-3.0):
    folded = make_arm_weights(sess, seed, sess.cfg.arm(arm), save=False)
    for side in (folded.q, folded.k):
        side.b += shift
    store(sess, seed, arm, folded)
    return folded


def test_arm_without_dense_neurons_holds_intact_values_and_stays_idempotent(tmp_path):
    """(b) for a whole arm: no definition has a dense neuron; every computed entry is the intact
    arm's (damage exactly 0), the neighbour draws replace nothing and hold the intact values,
    what needs a block is NaN, and the JSON names all of it."""
    cfg = tiny_cfg(seeds=(0, 1))
    sess = make_session(tmp_path, "qwen", cfg=cfg)
    g = sess.adapter.geometry
    folded = sparse_arm(sess)
    stored = write_eval_npz(sess, 0, "A2", folded)
    assert stored["rate_q"].max() < 0.1 and stored["rate_k"].max() < 0.1
    assert stored["rate_q_stream"].max() < 0.1 and stored["rate_k_stream"].max() < 0.1
    summary = dc.run_decomposition(sess)
    assert summary == {"decomposed": [[0, "A2"]], "skipped": [], "missing_eval": [],
                       "missing_weights": [[0, "A2dense"], [1, "A2"], [1, "A2dense"]], "not_planned": [],
                       "skipped_not_run": []}
    res = read_json(sess.paths.decompose_json(0, "A2"))
    npz = load_npz(sess.paths.decompose_npz(0, "A2"))
    names = [d[0] for d in expected_definitions(cfg)]
    assert all(res["blocks"][name]["n_dense"] == 0 for name in names)
    assert res["blocks"]["primary"]["q"]["n_dense_head"] == [0] * g.n_q_heads
    assert [d["same_set_as"] for d in res["definitions"]] == [None] + ["primary"] * (len(names) - 1)
    check_skips(res["skipped"], expected_skips(res, stored, npz, cfg))
    assert set(names) | {"neighbors", "blocks_logit"} <= set(res["skipped"])
    assert res["skipped"]["neighbors"] == res["skipped"]["blocks_logit"] == NO_DENSE_PRIMARY
    assert not any(key.startswith("neighbors/") or key.startswith("primary/") for key in res["skipped"])
    computed = npz["computed"]
    for key in ("kl_next_doc", "kl_attn_doc_head"):
        intact = npz[key][0, 0, 0]
        assert np.array_equal(npz[key][computed], np.broadcast_to(intact, (int(computed.sum()),) + intact.shape))
        assert np.isnan(npz[key][~computed]).all()
    for key in ("kl_next_vs_intact_doc", "kl_attn_vs_intact_doc_head"):
        assert (npz[key][computed] == 0).all()
    assert res["intact"]["kl_attn"] > 0
    assert res["layer"]["primary"]["q"]["none"] == {"kl_next": res["intact"]["kl_next"],
                                                    "kl_attn": res["intact"]["kl_attn"],
                                                    "kl_next_vs_intact": 0.0, "kl_attn_vs_intact": 0.0}
    # neighbour draws: nothing is replaced, the raw arrays hold the intact arm; no head is valid
    assert np.array_equal(npz["nb_kl_attn_doc_head"], np.broadcast_to(npz["kl_attn_doc_head"][0, 0, 0],
                                                                      npz["nb_kl_attn_doc_head"].shape))
    assert np.array_equal(npz["nb_kl_next_doc"], np.broadcast_to(npz["kl_next_doc"][0, 0, 0],
                                                                 npz["nb_kl_next_doc"].shape))
    assert np.isnan(npz["nb_credit_ratio_q"]).all() and (npz["nb_size_k"] == -1).all() and not npz["nb_mask_q"].any()
    assert np.isnan(npz["nb_target_ratio_q"]).all() and (npz["nb_n_zero_credit_k"] == -1).all()
    assert res["neighbors"]["block_credit"]["q"] == [0.0] * g.n_q_heads and res["neighbors"]["uncovered_share"] == "NaN"
    assert np.array_equal(npz["kl_next_tok_none"], npz["kl_next_tok_intact"])  # nothing removed
    assert np.array_equal(npz["kl_attn_tok_mean"], npz["kl_attn_tok_intact"])
    assert np.isnan(npz["blk_cov_share"]).all() and np.isnan(npz["blk_r2_dist_full"]).all()
    assert res["neighbors"]["n_draws_fully_matched"] == 0 and not npz["nb_valid_head"].any()
    assert not npz["nb_fully_matched"].any()
    # no head reads a dense block: every head is covered in every draw, none valid; nothing is uncovered
    assert npz["nb_covered_head"].all() and npz["nb_covered_head"].shape == (cfg.eval.neighbor_sets, g.n_q_heads)
    assert res["neighbors"]["uncovered_blocks"] == {"q": [], "k": []}
    assert res["neighbors"]["dense_damage_head"] == [0.0] * g.n_q_heads
    assert res["neighbors"]["uncovered_damage_share"] is None
    assert res["neighbors"]["layer"]["none"]["kl_attn_mean_over_draws"] == "NaN"
    assert res["fit"]["q"]["r2_in"]["lin"] == ["NaN"] * g.n_q_heads
    assert res["xstats_sha256"] is None and res["n_stream_tokens"] == 0  # nothing to fit: no stream pass
    for r in (1, 2, 4, 8):  # the comparison stage still finds its arrays: zero maps of empty blocks
        assert npz[f"rrr_A_k_r{r}"].shape == (g.n_k_heads, r, g.d_model) and not npz[f"rrr_A_k_r{r}"].any()
        assert npz[f"rrr_V_q_r{r}"].shape == (g.n_q_heads, g.d_head, r) and not npz[f"rrr_V_q_r{r}"].any()
    assert not npz["mu_q"].any() and not npz["dense_mask_q"].any()

    # idempotent: nothing is recomputed or rewritten
    stamp = [os.stat(p).st_mtime_ns for p in (sess.paths.decompose_json(0, "A2"), sess.paths.decompose_npz(0, "A2"))]
    assert dc.decompose_arm(sess, 0, "A2") == res
    assert dc.run_decomposition(sess, seeds=[0], arms=["A2"]) == {"decomposed": [], "skipped": [[0, "A2"]],
                                                                 "missing_eval": [], "missing_weights": [],
                                                                 "not_planned": [], "skipped_not_run": []}
    assert stamp == [os.stat(p).st_mtime_ns for p in (sess.paths.decompose_json(0, "A2"),
                                                      sess.paths.decompose_npz(0, "A2"))]
    forced = dc.run_decomposition(sess, seeds=[0], arms=["A2"], force=True)
    assert forced["decomposed"] == [[0, "A2"]]
    again = read_json(sess.paths.decompose_json(0, "A2"))
    assert again["intact"] == res["intact"] and again["layer"] == res["layer"]
    again_npz = load_npz(sess.paths.decompose_npz(0, "A2"))
    assert all(np.array_equal(again_npz[k], npz[k], equal_nan=npz[k].dtype.kind == "f") for k in npz)

    # weights without an evaluation file are reported, not guessed
    make_arm_weights(sess, 1, cfg.arm("A2"))
    assert dc.run_decomposition(sess, seeds=[1], arms=["A2"])["missing_eval"] == [[1, "A2"]]
    with pytest.raises(FileNotFoundError, match="no evaluation file"):
        dc.decompose_arm(sess, 1, "A2")
    with pytest.raises(FileNotFoundError, match="no weights"):
        dc.decompose_arm(sess, 1, "A2dense")
    with pytest.raises(ValueError, match="unknown arms"):
        dc.run_decomposition(sess, arms=["nope"])

    # changed inputs behind an existing result are not silently reused
    stored["credit_q_doc"] = stored["credit_q_doc"] + 1.0
    atomic_save_npz(sess.paths.eval_npz(0, "A2"), **stored)
    with pytest.raises(RuntimeError, match="eval_npz_sha256"):
        dc.decompose_arm(sess, 0, "A2")
    forced = dc.decompose_arm(sess, 0, "A2", force=True)
    assert forced["eval_npz_sha256"] != res["eval_npz_sha256"]
    # ... nor is a result that was computed under another config or on another token pool
    sess.cfg.eval.neighbor_sets = 3
    with pytest.raises(RuntimeError, match="config_sha256 differ.*force=True"):
        dc.decompose_arm(sess, 0, "A2")
    with pytest.raises(RuntimeError, match="config_sha256 differ.*force=True"):
        dc.run_decomposition(sess, seeds=[0], arms=["A2"])
    sess.cfg.eval.neighbor_sets = 4
    assert dc.decompose_arm(sess, 0, "A2") == forced  # the config of the stored result again: reused
    sess.pool.manifest["content_sha256"] = {"eval_docs": "0" * 64}
    with pytest.raises(RuntimeError, match="pool_sha256 differ.*force=True"):
        dc.decompose_arm(sess, 0, "A2")
    assert dc.decompose_arm(sess, 0, "A2", force=True)["pool_sha256"] == {"eval_docs": "0" * 64}


def test_one_sided_block_holds_the_intact_values_in_the_other_scope(tmp_path):
    cfg = tiny_cfg(seeds=(0,))
    cfg.eval.dense_thresholds, cfg.eval.rrr_ranks, cfg.eval.batch_docs = [0.2], [1], 5
    cfg.eval.neighbor_sets, cfg.eval.neighbor_sets_logits = 1, 0
    sess = make_session(tmp_path, "qwen", cfg=cfg)
    folded = sparse_arm(sess, shift=-1.5)  # sparse, but the keys still carry a signal
    folded.q.b[2, 5] += 3.5  # one dense query neuron, nothing on the key side
    store(sess, 0, "A2", folded)
    stored = write_eval_npz(sess, 0, "A2", folded)
    assert (stored["rate_q"][0] >= 0.2).sum() == 1 and (stored["rate_k"][0] >= 0.2).sum() == 0
    res = dc.decompose_arm(sess, 0, "A2")
    npz = load_npz(sess.paths.decompose_npz(0, "A2"))
    check_skips(res["skipped"], expected_skips(res, stored, npz, cfg))
    assert res["skipped"]["primary/k"] == "no dense neuron on the key side: scope k holds the intact arm's values"
    assert res["skipped"]["neighbors_logits"] == "eval.neighbor_sets_logits is 0"
    assert npz["nb_kl_next_doc"].shape == (0, 3, 5) and npz["nb_kl_attn_doc_head"].shape == (1, 3, 5, 4)
    for key in ("kl_attn_doc_head", "kl_next_doc"):  # scope k: the intact arm in every stage
        intact = npz[key][0, 0, 0]
        assert np.array_equal(npz[key][0, 2, 1:], np.broadcast_to(intact, npz[key][0, 2, 1:].shape))
        assert np.array_equal(npz[key][0, 0], npz[key][0, 1])  # both == query side
    assert (npz["kl_attn_vs_intact_doc_head"][0, 2] == 0).all() and (npz["kl_next_vs_intact_doc"][0, 2] == 0).all()
    changed = npz["kl_attn_vs_intact_doc_head"][0, 0, 1].mean(0)
    assert changed[2] > 0 and (changed[[0, 1, 3]] == 0).all()
    # a single neuron's output has rank 1: r1 and the full-rank map coincide
    np.testing.assert_allclose(npz["kl_attn_doc_head"][0, 0, 3], npz["kl_attn_doc_head"][0, 0, 4], rtol=1e-4)
    assert res["blocks"]["primary"]["k"]["n_dense"] == 0
    assert res["blocks"]["primary"]["q"]["n_dense_head"] == [0, 0, 1, 0]


def test_block_outside_the_primary_definition_is_measured_but_feeds_nothing_primary(tmp_path):
    """One key neuron that is dense at 10 % but not at the primary 20 %: the damage of its block
    is measured under thr10; the primary definition holds the intact values, and everything
    tied to it (the maps for the subspace comparison, fit quality, neighbours, logit blocks) is
    recorded as not measurable."""
    cfg = tiny_cfg(seeds=(0,))
    cfg.eval.rrr_ranks, cfg.eval.batch_docs = [1], 5
    sess = make_session(tmp_path, "neox", cfg=cfg)
    ad, g = sess.adapter, sess.adapter.geometry
    ids = sess.pool.eval_windows(0)
    folded = sparse_arm(sess, shift=-1.5)
    x = ad.capture_x(sess.model, ids)
    # the bias at which the neuron fires on exactly 24 of the 160 tokens (15 %)
    pre = (x.reshape(-1, g.d_model) @ folded.k.W[1, 4]).sort(descending=True).values
    folded.k.b[1, 4] = -0.5 * float(pre[23] + pre[24])
    store(sess, 0, "A2", folded)
    stored = write_eval_npz(sess, 0, "A2", folded)
    assert stored["rate_k"][0, 1, 4] == pytest.approx(0.15)
    assert (stored["rate_q"][0] >= 0.1).sum() == 0 and (stored["rate_k"][0] >= 0.1).sum() == 1
    res = dc.decompose_arm(sess, 0, "A2")
    npz = load_npz(sess.paths.decompose_npz(0, "A2"))
    names = npz["def_names"].tolist()
    thr10 = names.index("thr10")
    assert [res["blocks"][t]["n_dense"] for t in ("primary", "thr10", "thr50")] == [0, 1, 0]
    assert res["blocks"]["thr10"]["k"]["n_dense_head"] == [0, 1, 0, 0]
    check_skips(res["skipped"], expected_skips(res, stored, npz, cfg))
    assert res["skipped"]["primary"] == res["skipped"]["thr50"] == NO_DENSE and "thr10" not in res["skipped"]
    assert res["skipped"]["neighbors"] == res["skipped"]["blocks_logit"] == NO_DENSE_PRIMARY
    assert npz["dense_mask_k"][thr10].sum() == 1 and npz["dense_mask_k"][thr10, 1, 4]

    # measured under thr10: the key neuron removed by hand
    keep = torch.ones(g.n_k_heads, folded.k.n_neurons)
    keep[1, 4] = 0.0
    nat = measure.native_pass(sess.model, ad, ids)
    att0 = ad.attend(x, raw_side(folded.q, x), raw_side(folded.k, x))
    att = ad.attend(x, raw_side(folded.q, x), raw_side(folded.k, x, keep=keep))
    np.testing.assert_allclose(npz["kl_attn_doc_head"][thr10, 0, 1], kl_rows(nat["logp"], att["logp"]).mean(2),
                               rtol=2e-3, atol=1e-6)
    vs_intact = kl_rows(att0["logp"], att["logp"]).mean(2)  # [n_docs, Hq]
    np.testing.assert_allclose(npz["kl_attn_vs_intact_doc_head"][thr10, 0, 1], vs_intact, rtol=2e-3, atol=1e-9)
    assert vs_intact[:, 1].max() > 1e-6 and (npz["kl_attn_vs_intact_doc_head"][thr10, 0, 1][:, [0, 2, 3]] == 0).all()
    np.testing.assert_allclose(npz["kl_next_doc"][thr10, 0, 1],
                               kl_tokens(nat["logits"], hooked_logits(sess, ids, att["out"])).mean(1),
                               rtol=2e-3, atol=1e-8)
    assert np.isnan(npz["kl_attn_doc_head"][thr10, 1:]).all()  # other definitions: scope both only
    assert as_float(res["layer"]["thr10"]["both"]["none"]["kl_attn_vs_intact"]) == pytest.approx(
        float(vs_intact.mean()), rel=2e-3)
    # the primary definition replaces nothing: the intact values in every scope and stage
    intact = npz["kl_attn_doc_head"][0, 0, 0]
    assert np.array_equal(npz["kl_attn_doc_head"][0], np.broadcast_to(intact, npz["kl_attn_doc_head"][0].shape))
    assert (npz["kl_next_vs_intact_doc"][0] == 0).all()
    assert res["layer"]["primary"]["both"]["none"]["kl_attn"] == res["intact"]["kl_attn"]

    # nothing tied to the primary definition
    assert not npz["rrr_A_k_r1"].any() and not npz["rrr_V_k_r1"].any() and not npz["mu_k"].any()
    assert np.isnan(npz["r2_in_k"]).all() and np.isnan(npz["r2_out_k"]).all()
    assert np.array_equal(npz["kl_next_tok_none"], npz["kl_next_tok_intact"])
    assert np.isnan(npz["blk_cov_share"]).all() and not npz["nb_valid_head"].any()
    assert res["neighbors"]["n_matched"]["k"] == [-1] * g.n_k_heads and not npz["nb_fully_matched"].any()
    assert res["fit"]["k"]["r2_out"]["lin"] == ["NaN"] * g.n_k_heads


def test_inconsistent_inputs_are_refused(tmp_path):
    cfg = tiny_cfg(seeds=(0, 1))
    sess = make_session(tmp_path, "neox", cfg=cfg)
    folded = make_arm_weights(sess, 0, cfg.arm("A2"))
    good = write_eval_npz(sess, 0, "A2", folded)

    def expect(error, match, **changes):
        arrays = {**good, **changes}
        atomic_save_npz(sess.paths.eval_npz(0, "A2"), **{k: v for k, v in arrays.items() if v is not None})
        with pytest.raises(error, match=match):
            dc.decompose_arm(sess, 0, "A2")
        assert not sess.paths.decompose_json(0, "A2").exists()

    expect(KeyError, "lacks the arrays", credit_k_doc=None)
    expect(KeyError, "lacks the arrays", rate_q_stream=None)
    expect(ValueError, "rate_q has shape", rate_q=good["rate_q"][:, :, :-1])
    expect(ValueError, "rate_k_stream has shape", rate_k_stream=good["rate_k_stream"][:-1])
    expect(ValueError, "credit_q_doc has shape", credit_q_doc=good["credit_q_doc"][:-1])
    expect(ValueError, "not a firing rate", rate_k=good["rate_k"] + 1.0)
    expect(ValueError, "not a firing rate", rate_q_stream=good["rate_q_stream"] - 1.0)
    expect(ValueError, "finite and non-negative", credit_q_doc=-good["credit_q_doc"] - 1.0)
    # rates of other weights (here: another seed of the same arm) are a stale evaluation file
    other = make_arm_weights(sess, 1, cfg.arm("A2"), save=False)
    stale = write_eval_npz(sess, 0, "A2", other)
    assert np.abs(stale["rate_q"] - good["rate_q"]).max() > 0.05
    with pytest.raises(RuntimeError, match="stale"):
        dc.decompose_arm(sess, 0, "A2")
    # layer-input statistics of other data
    atomic_save_npz(sess.paths.eval_npz(0, "A2"), **good)
    xs = measure.load_or_compute_xstats(sess.paths.xstats_npz, sess.model, sess.adapter, sess.pool.stream_val_ids())
    atomic_save_npz(sess.paths.xstats_npz, **{**xs, "mean": xs["mean"] + 0.5})
    with pytest.raises(RuntimeError, match="do not describe the held-out stream"):
        dc.decompose_arm(sess, 0, "A2")
    # a linear arm has no firing rates
    make_arm_weights(sess, 0, cfg.arm("LIN"))
    atomic_save_npz(sess.paths.eval_npz(0, "LIN"), **good)
    with pytest.raises(ValueError, match="without a ReLU"):
        dc.decompose_arm(sess, 0, "LIN")
    # sessions the measurements cannot rely on
    sess.model.train()
    with pytest.raises(ValueError, match="eval mode"):
        dc.decompose_arm(sess, 0, "A2")
    sess.model.eval()
    blind = types.SimpleNamespace(model=None, adapter=sess.adapter, pool=sess.pool, cfg=cfg)
    with pytest.raises(ValueError, match="model, adapter and token pool"):
        dc.check_session(blind)


def shifted_arm(sess, cfg, arm="A2", random_credit=True):
    """Neuron 0 of every head and side made dense by a bias shift; the evaluation file with
    random positive credit (or the credit kernel's)."""
    folded = make_arm_weights(sess, 0, cfg.arm(arm), save=False)
    for side in (folded.q, folded.k):
        side.b[:, 0] += 1.5
    store(sess, 0, arm, folded)
    stored = write_eval_npz(sess, 0, arm, folded,
                            random_credit=np.random.default_rng(3) if random_credit else None)
    assert (stored["rate_q"][0] >= 0.2).any(1).all() and (stored["rate_k"][0] >= 0.2).any(1).all()
    return folded, stored


def sparse_half_arm(sess, cfg, no_block=None):
    """The near-native start (A2dense) with neurons M/2 .. M-1 of every head moved to a 10 %
    firing rate (16 of the 160 tokens: candidates for the neighbour sets); in the heads
    ``no_block[side]`` all neurons, so that head has no dense block.  The evaluation file with
    random positive credit.  Returns the folded arm and the evaluation arrays."""
    g = sess.adapter.geometry
    folded = make_arm_weights(sess, 0, cfg.arm("A2dense"), save=False)
    x = sess.adapter.capture_x(sess.model, sess.pool.eval_windows(0)).reshape(-1, g.d_model)
    for s in SIDES:
        side = folded.side(s)
        M = side.n_neurons
        for h in range(side.n_heads):
            for m in range(0 if no_block is not None and h == no_block[s] else M // 2, M):
                pre = (x @ side.W[h, m]).sort(descending=True).values
                side.b[h, m] = -0.5 * float(pre[15] + pre[16])  # fires on 16 of the 160 tokens
    store(sess, 0, "A2dense", folded)
    return folded, write_eval_npz(sess, 0, "A2dense", folded, random_credit=np.random.default_rng(3))


def small_decompose_cfg(**eval_overrides):
    cfg = tiny_cfg(seeds=(0,))
    cfg.eval.dense_thresholds, cfg.eval.rrr_ranks, cfg.eval.batch_docs = [0.2], [1], 5
    cfg.eval.neighbor_sets, cfg.eval.neighbor_sets_logits = 3, 1
    for key, value in eval_overrides.items():
        setattr(cfg.eval, key, value)
    return cfg


def test_unmeasurable_parts_are_nan_and_named(tmp_path):
    """One document for the logit blocks, a query head without any credit, a key head whose
    block holds all of its credit: what cannot be computed is NaN and named in ``skipped``; the
    neighbour layer numbers are NaN (no draw matches every block) and the uncovered share is
    the planted one."""
    cfg = small_decompose_cfg(block_docs=1)
    sess = make_session(tmp_path, "neox", cfg=cfg)
    g = sess.adapter.geometry
    _, stored = shifted_arm(sess, cfg)
    dense_k = stored["rate_k"][0] >= 0.2
    stored["credit_q_doc"][:, 0] = 0.0  # query head 0: no credit at all
    stored["credit_k_doc"][:, 1][:, ~dense_k[1]] = 0.0  # key head 1: all credit in the block
    atomic_save_npz(sess.paths.eval_npz(0, "A2"), **stored)
    res = dc.decompose_arm(sess, 0, "A2")
    npz = load_npz(sess.paths.decompose_npz(0, "A2"))
    skipped = res["skipped"]
    check_skips(skipped, expected_skips(res, stored, npz, cfg))
    assert skipped["credit/q"].startswith("query heads [0] have no credit") and "credit/k" not in skipped
    assert "head 0 (no credit in the head)" in skipped["neighbors/q"]
    assert "head 1 (the block holds all of the head's credit)" in skipped["neighbors/k"]
    assert "neighbors/layer" in skipped
    assert skipped["blocks_logit/r2_dist"].startswith("1 document for the logit blocks")
    assert res["blocks"]["primary"]["q"]["credit_head"][0] == "NaN"
    assert np.isnan(npz["nb_target_ratio_q"][0]) and npz["nb_target_ratio_k"][1] == 0.0
    assert not npz["nb_mask_q"][:, 0].any() and not npz["nb_mask_k"][:, 1].any()
    # neighbour layer numbers: no draw replaces every block, so none is reported
    nb = res["neighbors"]
    assert not npz["nb_fully_matched"].any() and nb["n_draws_fully_matched"] == 0
    for st in ("none", "mean", "r1"):
        assert set(nb["layer"][st]["kl_attn_draws"]) == {"NaN"} and set(nb["layer"][st]["kl_next_draws"]) == {"NaN"}
        assert nb["layer"][st]["kl_attn_mean_over_draws"] == "NaN"
    # the planted share: the block of key head 1 (never matched) and nothing from query head 0 (no credit);
    # each side's credit over its links with positive mass (the sum of its stored credit)
    block_credit = {s: (stored[f"credit_{s}_doc"].astype(np.float64).sum(0) * npz[f"dense_mask_{s}"][0]).sum(1)
                    / stored[f"credit_{s}_doc"].astype(np.float64).sum() for s in SIDES}
    assert block_credit["q"][0] == 0 and block_credit["k"][1] > 0
    n_matched = {s: np.isfinite(npz[f"nb_credit_ratio_{s}"]).sum(0) for s in SIDES}
    assert n_matched["q"][0] == 0 and n_matched["k"][1] == 0
    uncovered = sum(block_credit[s][n_matched[s] < 1.5].sum() for s in SIDES)
    total = sum(block_credit[s].sum() for s in SIDES)
    assert as_float(nb["uncovered_share"]) == pytest.approx(uncovered / total, rel=1e-9)
    assert as_float(nb["uncovered_share"]) >= block_credit["k"][1] / total
    # one document: shares and variance ratios are measured, the cross-validated distance R2 is not
    assert res["blocks_logit"]["n_docs"] == 1
    assert np.isfinite(npz["blk_cov_share"]).all() and np.isnan(npz["blk_r2_dist"]).all()
    assert np.isnan(npz["blk_r2_dist_full"]).all() and np.isnan(npz["blk_r2_dist_native"]).all()
    assert res["blocks_logit"]["per_head"]["r2_dist"]["dd"] == ["NaN"] * g.n_q_heads


def test_no_admissible_query_position_is_named(tmp_path):
    """``link_min_query_pos = seq_len``: no strong link (no credit anywhere) and no admissible
    entry of the score maps."""
    cfg = small_decompose_cfg()
    cfg.eval.link_min_query_pos = cfg.data.seq_len
    sess = make_session(tmp_path, "neox", cfg=cfg)
    g = sess.adapter.geometry
    _, stored = shifted_arm(sess, cfg, random_credit=False)
    assert stored["n_links_doc_head"].sum() == 0 and not stored["credit_q_doc"].any()
    res = dc.decompose_arm(sess, 0, "A2")
    npz = load_npz(sess.paths.decompose_npz(0, "A2"))
    skipped = res["skipped"]
    check_skips(skipped, expected_skips(res, stored, npz, cfg))
    assert skipped["blocks_logit"] == ("no admissible entry of the score maps: no query position at or after "
                                       f"eval.link_min_query_pos = {cfg.data.seq_len} in windows of "
                                       f"{cfg.data.seq_len} tokens")
    heads = list(range(g.n_q_heads))
    assert skipped["credit/q"].startswith(f"query heads {heads} have no credit")
    assert skipped["neighbors/q"].count("(no credit in the head)") == g.n_q_heads
    assert np.isnan(npz["blk_cov_share"]).all() and np.isnan(npz["blk_r2_dist_full"]).all()
    assert res["neighbors"]["uncovered_share"] == "NaN" and res["neighbors"]["block_credit"]["q"] == [0.0] * 4
    assert np.isfinite(npz["kl_attn_doc_head"][0, 0, 1]).all()  # the damage itself is measured


class Interrupted(Exception):
    """Stands for a run killed between two file writes."""


def test_interrupted_rerun_and_other_code_are_not_reused(tmp_path, monkeypatch):
    """A forced rerun killed after the NPZ and before the JSON leaves a pair of files that do
    not belong together: the next call recomputes both instead of returning the old JSON.  A
    result computed by other code is refused."""
    # what is checked here does not depend on the measurements: the lightest configuration
    # (definitions primary and stream, two neighbour draws, one document for the logit blocks)
    cfg = small_decompose_cfg(neighbor_sets=2, neighbor_sets_logits=0, block_docs=1)
    cfg.data.eval_offsets = [0]
    cfg.validate()
    sess = make_session(tmp_path, "neox", cfg=cfg)
    shifted_arm(sess, cfg)
    assert [d["name"] for d in dc.block_definitions(cfg)] == ["primary", "stream"]
    json_path, npz_path = sess.paths.decompose_json(0, "A2"), sess.paths.decompose_npz(0, "A2")
    first = dc.decompose_arm(sess, 0, "A2")
    first_npz = load_npz(npz_path)
    assert first["npz_sha256"] == sha256_file(npz_path)

    draw = dc.draw_neighbor_sets
    monkeypatch.setattr(dc, "draw_neighbor_sets", lambda credit, dense, rate, n, tol, seed, arm:
                        draw(credit, dense, rate, n, tol, seed + 1, arm))  # another run: other neighbour sets

    def killed(*args, **kwargs):
        raise Interrupted("killed between the two writes")

    monkeypatch.setattr(dc, "write_json", killed)
    with pytest.raises(Interrupted):
        dc.decompose_arm(sess, 0, "A2", force=True)
    monkeypatch.undo()
    assert not np.array_equal(load_npz(npz_path)["nb_mask_q"], first_npz["nb_mask_q"])  # the new NPZ, the old JSON
    assert read_json(json_path)["npz_sha256"] != sha256_file(npz_path)

    again = dc.decompose_arm(sess, 0, "A2")  # not forced: recomputed, both files from one run
    again_npz = load_npz(npz_path)
    assert again == read_json(json_path) and again["npz_sha256"] == sha256_file(npz_path)
    assert np.array_equal(again_npz["nb_mask_q"], first_npz["nb_mask_q"])
    full = again_npz["nb_fully_matched"]
    draws = np.where(full, again_npz["nb_kl_attn_doc_head"][:, 0].astype(np.float64).mean((1, 2)), np.nan)
    np.testing.assert_allclose(numbers(again["neighbors"]["layer"]["none"]["kl_attn_draws"]), draws, rtol=1e-5,
                               equal_nan=True)
    assert dc.run_decomposition(sess, seeds=[0], arms=["A2"])["skipped"] == [[0, "A2"]]

    # a result of other code (here: another version of the regression module) does not stand in
    write_json(json_path, {**again, "code_sha256": {**again["code_sha256"], "dauerfeuer.rrr": "0" * 64}})
    with pytest.raises(RuntimeError, match="code_sha256 differ.*force=True"):
        dc.decompose_arm(sess, 0, "A2")
    assert dc.run_decomposition(sess, seeds=[0], arms=["A2"], force=True)["decomposed"] == [[0, "A2"]]
    assert read_json(json_path)["code_sha256"] == again["code_sha256"]


def test_a_stale_result_stops_the_run_at_its_pair(tmp_path):
    """``run_decomposition`` takes the pairs seed by seed: a stored result whose inputs changed
    raises at its pair (naming it); the pairs before it are computed and written, the ones after
    it are not touched; with ``force`` that pair is computed again from the inputs there now."""
    cfg = tiny_cfg(seeds=(0, 1, 2))
    sess = make_session(tmp_path, "qwen", cfg=cfg)
    for seed in (0, 1, 2):  # arms without dense neurons: the cheapest decomposition
        write_eval_npz(sess, seed, "A2", sparse_arm(sess, seed=seed))
    old = dc.decompose_arm(sess, 1, "A2")
    stored = load_npz(sess.paths.eval_npz(1, "A2"))
    stored["credit_q_doc"] = stored["credit_q_doc"] + 1.0  # the evaluation of seed 1 was redone
    atomic_save_npz(sess.paths.eval_npz(1, "A2"), **stored)
    with pytest.raises(RuntimeError, match=r"seed 1, arm A2 .*eval_npz_sha256.*force=True"):
        dc.run_decomposition(sess, arms=["A2"])
    assert sess.paths.decompose_json(0, "A2").exists()  # done before the stale pair
    assert read_json(sess.paths.decompose_json(1, "A2")) == old  # the stale result is left as it was
    assert not sess.paths.decompose_json(2, "A2").exists() and not sess.paths.decompose_npz(2, "A2").exists()
    summary = dc.run_decomposition(sess, seeds=[1], arms=["A2"], force=True)
    assert summary == {"decomposed": [[1, "A2"]], "skipped": [], "missing_eval": [], "missing_weights": [],
                       "not_planned": [], "skipped_not_run": []}
    assert read_json(sess.paths.decompose_json(1, "A2"))["eval_npz_sha256"] == sha256_file(sess.paths.eval_npz(1, "A2"))
    assert dc.run_decomposition(sess, arms=["A2"]) == {"decomposed": [[2, "A2"]], "skipped": [[0, "A2"], [1, "A2"]],
                                                       "missing_eval": [], "missing_weights": [], "not_planned": [],
                                                       "skipped_not_run": []}


@pytest.mark.parametrize("arch", ["neox", "qwen"])
def test_passes_with_and_without_the_full_model_have_the_same_native_reference(tmp_path, arch):
    """A pass without the next-token measurement takes the native reference from the layer input
    alone (``capture_x``), one with it from the full forward pass (``measure.native_pass``): the
    attention KLs of the same set are identical bit for bit either way, so neighbour draws
    without the full-model measurement are measured against the same reference."""
    cfg = small_decompose_cfg()
    sess = make_session(tmp_path, arch, cfg=cfg)
    folded, _ = shifted_arm(sess, cfg)
    xs = measure.load_or_compute_xstats(sess.paths.xstats_npz, sess.model, sess.adapter, sess.pool.stream_val_ids())
    x_mean, cov_xx = torch.from_numpy(xs["mean"]), torch.from_numpy(xs["cov"])
    out = []
    with dc.measurement_mode():
        stats = dc.stream_neuron_stats(sess, folded, x_mean, cov_xx, int(xs["n"]))
        block = {s: torch.zeros(folded.side(s).n_heads, folded.side(s).n_neurons, dtype=torch.bool) for s in SIDES}
        block["q"][1, :5] = True
        block["k"][0, 3:9] = True
        fits = {s: dc.fit_side(stats[s], cov_xx, folded.side(s), block[s], [1], cfg.eval.rrr_ridge) for s in SIDES}
        for logits in (True, False):
            one = dc.BlockSet(q=fits["q"], k=fits["k"], scopes=("both",), stages=("none", "mean", "r1"),
                              fit_stages=("r1", "lin"), logits=logits, vs_intact=False, token_stages=(),
                              logit_blocks=False)
            out.append(dc.evaluate_sets(sess, folded, x_mean, [one], record_intact=False)["sets"][0])
    with_model, without = out
    assert with_model["kl_next"] is not None and without["kl_next"] is None
    assert np.isfinite(without["kl_attn"]).all() and (without["kl_attn"] > 0).any()
    assert np.array_equal(with_model["kl_attn"], without["kl_attn"])
    for s in SIDES:
        assert np.array_equal(with_model["r2_out"][s], without["r2_out"][s], equal_nan=True)


# --------------------------------------------------------------------------- precision
@pytest.fixture()
def precision_sandbox():
    """Puts torch's float32 precision settings back after a test that changes them: through
    torch's own snapshot where it has one, else by name."""
    snapshot = getattr(torch.backends, "_get_fp32_precision_state", None)
    if snapshot is not None:
        state = snapshot()
    else:
        state = (torch.get_float32_matmul_precision(), torch.backends.cudnn.allow_tf32)
    yield
    if snapshot is not None:
        torch.backends._set_fp32_precision_state(state)
    else:
        torch.set_float32_matmul_precision(state[0])
        torch.backends.cudnn.allow_tf32 = state[1]


@pytest.mark.parametrize("arch", ["neox", "qwen"])
def test_decomposition_under_reduced_float32_precision_equals_the_exact_one(tmp_path, precision_sandbox, arch):
    """The measurements run in the shared IEEE float32 mode (``precision.measurement_mode``):
    a decomposition with torch's float32 matmul precision set to "medium" (on this platform:
    bfloat16 products, checked first) gives the same files as one under "highest", on both
    architectures."""
    assert dc.measurement_mode is precision.measurement_mode
    gen = torch.Generator().manual_seed(0)
    a, b = torch.randn(256, 256, generator=gen), torch.randn(256, 256, generator=gen)
    exact = a.double() @ b.double()

    def error():
        return float(((a @ b).double() - exact).abs().max() / exact.abs().max())

    torch.set_float32_matmul_precision("medium")
    if not error() > 1e-3:
        pytest.skip('precision "medium" does not lower float32 products on this platform: nothing to compare')
    with dc.measurement_mode():
        assert error() < 1e-5 and not torch.is_grad_enabled()
    assert error() > 1e-3 and torch.is_grad_enabled()  # the setting is back after the measurement

    cfg = small_decompose_cfg()
    sess = make_session(tmp_path, arch, cfg=cfg)
    torch.set_float32_matmul_precision("highest")
    shifted_arm(sess, cfg)
    torch.set_float32_matmul_precision("medium")
    medium = dc.decompose_arm(sess, 0, "A2")
    medium_npz = load_npz(sess.paths.decompose_npz(0, "A2"))
    medium_xstats = load_npz(sess.paths.xstats_npz)
    sess.paths.xstats_npz.unlink()  # recomputed under the other setting
    torch.set_float32_matmul_precision("highest")
    highest = dc.decompose_arm(sess, 0, "A2", force=True)
    highest_npz = load_npz(sess.paths.decompose_npz(0, "A2"))
    for key, value in medium_npz.items():
        assert np.array_equal(highest_npz[key], value, equal_nan=value.dtype.kind == "f"), key
    xstats = load_npz(sess.paths.xstats_npz)
    assert all(np.array_equal(xstats[k], medium_xstats[k]) for k in ("mean", "cov"))
    for key in ("layer", "intact", "fit", "neighbors", "blocks_logit", "npz_sha256", "xstats_sha256"):
        assert highest[key] == medium[key], key


def test_arms_that_did_not_run_are_skipped_named_and_never_fail_the_stage(tmp_path, capsys):
    """docs/praeregistrierung.md, sections 4 and 12 (W3b P2.3): a planned pair whose meta.json
    records that the arm did not run (``diverged``, or ``not_trained`` for a budget arm whose
    source did not run) is skipped with a log line and listed under ``skipped_not_run`` before
    its inputs are looked at -- weights and an evaluation next to such a record are not
    decomposed, and nothing is written for it -- and the stage goes on with the other pairs (a
    pair decomposed, pairs without inputs listed as before)."""
    cfg = tiny_cfg(seeds=(0, 1))
    sess = make_session(tmp_path, "neox", cfg=cfg)
    paths = sess.paths
    write_eval_npz(sess, 1, "A2", sparse_arm(sess, seed=1, arm="A2"))  # complete inputs, but A2 diverged
    write_json(paths.arm_meta(1, "A2"), {"diverged": {"step": 4, "error": "loss is not finite"}})
    write_json(paths.arm_meta(0, "A2"), {"not_trained": {"reason": "budget source A1 diverged"}})
    write_eval_npz(sess, 0, "A2dense", sparse_arm(sess, seed=0, arm="A2dense"))
    capsys.readouterr()
    assert dc.run_decomposition(sess) == {"decomposed": [[0, "A2dense"]], "skipped": [], "missing_eval": [],
                                          "missing_weights": [[1, "A2dense"]], "not_planned": [],
                                          "skipped_not_run": [[0, "A2"], [1, "A2"]]}
    out = capsys.readouterr().out
    assert ("decompose seed 0 arm A2: skipped, it was not trained (budget source A1 diverged); the arm has not run "
            "(docs/praeregistrierung.md, sections 4 and 12)") in out
    assert ("decompose seed 1 arm A2: skipped, its training diverged at step 4 (loss is not finite); the arm has not "
            "run (docs/praeregistrierung.md, sections 4 and 12)") in out
    for seed in (0, 1):
        assert not paths.decompose_json(seed, "A2").exists() and not paths.decompose_npz(seed, "A2").exists()
    assert dc.run_decomposition(sess, force=True, arms=["A2"]) == {
        "decomposed": [], "skipped": [], "missing_eval": [], "missing_weights": [], "not_planned": [],
        "skipped_not_run": [[0, "A2"], [1, "A2"]]}
