"""Dense-block decomposition: every stored number is recomputed here from first principles on
tiny models (both architectures), plus exact cases with a known answer."""

from __future__ import annotations

import inspect
import os
import re
import sys
import types

import numpy as np
import pytest
import torch

from conftest import make_arm_weights, make_session, tiny_cfg
from dauerfeuer import credit, measure
from dauerfeuer import decompose as dc
from dauerfeuer.neurons import save_folded
from dauerfeuer.utils import as_float, atomic_save_npz, read_json, sha256_file, write_json

SIDES = ("q", "k")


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
    computed directly, credit from the credit kernel on the strong links (or random positive
    credit from the generator ``random_credit``)."""
    cfg, ad, pool = sess.cfg, sess.adapter, sess.pool
    g = ad.geometry
    offsets = list(cfg.data.eval_offsets)
    rate = {s: np.zeros((len(offsets), folded.side(s).n_heads, folded.side(s).n_neurons), np.float32) for s in SIDES}
    for oi, off in enumerate(offsets):
        x = ad.capture_x(sess.model, pool.eval_windows(off))
        for s in SIDES:
            rate[s][oi] = (folded.side(s).acts(x) > 0).double().mean((0, 1)).numpy()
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
    arrays = {"rate_q": rate["q"], "rate_k": rate["k"], "credit_q_doc": cq, "credit_k_doc": ck,
              "n_links_doc_head": n_links}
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


SCENARIOS = {
    # name: (architecture, arm, dense thresholds, ranks, documents per batch, neighbour draws per pass)
    "neox": ("neox", "A2", [0.2, 0.5], [1, 4], 3, 2),  # untrained budget arm as it is: few dense neurons
    "qwen": ("qwen", "A2", [0.1, 0.2, 0.5], [1, 2, 4, 8], 5, 3),  # the documented default layout
    "neox_dense": ("neox", "A2dense", [0.2], [2, 8], 5, 8),  # ica_identity start: most neurons are dense
    "qwen_path": ("qwen", "A4r2", [0.2], [1], 5, 8),  # an arm with a dense path (static bias + rank-2 map)
}


def full_run(tmp_path, name):
    """A complete decomposition on a tiny model.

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
        taus=list(taus), ranks=list(ranks), stages=dc.stage_names(ranks), primary=list(taus).index(0.2))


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


# --------------------------------------------------------------------------- files
def test_output_files_have_the_documented_keys_and_shapes(run):
    res, npz, cfg = run.res, run.npz, run.cfg
    g = run.sess.adapter.geometry
    n_docs, T, Hq, Hk, M = 5, 32, g.n_q_heads, g.n_k_heads, 2 * g.d_head
    stages, n_tau, n_fit = run.stages, len(run.taus), len(run.ranks) + 1
    n_stage = len(stages)
    if run.name == "qwen":  # the layout as documented for the default configuration
        assert stages == ["none", "mean", "r1", "r2", "r4", "r8", "lin"] and run.taus == [0.1, 0.2, 0.5]
    assert res == read_json(run.sess.paths.decompose_json(0, run.arm))
    assert set(res) == {"experiment", "config_sha256", "pool_sha256", "provenance", "weights_sha256",
                        "eval_npz_sha256", "code_sha256", "npz_sha256", "xstats_sha256", "seed", "arm", "taus",
                        "primary_tau", "stages", "scopes", "n_docs", "seq_len", "n_stream_tokens",
                        "rate_guard_max_abs_diff", "blocks", "layer", "intact", "per_head_attn", "fit", "neighbors",
                        "blocks_logit", "skipped", "timing_s", "timing_parts_s"}
    # the inputs and the companion file the result belongs to
    paths = run.sess.paths
    assert res["weights_sha256"] == sha256_file(paths.weights(0, run.arm))
    assert res["eval_npz_sha256"] == sha256_file(paths.eval_npz(0, run.arm))
    assert res["npz_sha256"] == sha256_file(paths.decompose_npz(0, run.arm))
    assert res["xstats_sha256"] == sha256_file(paths.xstats_npz)
    modules = {"dauerfeuer.decompose", "dauerfeuer.rrr", "dauerfeuer.measure", "dauerfeuer.neurons",
               "dauerfeuer.adapters.base", type(run.sess.adapter).__module__}
    assert set(res["code_sha256"]) == modules
    for name, digest in res["code_sha256"].items():
        assert digest == sha256_file(inspect.getsourcefile(sys.modules[name])), name
    assert (res["seed"], res["arm"], res["n_docs"], res["primary_tau"]) == (0, run.arm, n_docs, 0.2)
    assert res["seq_len"] == T and res["n_stream_tokens"] == run.stream_x.shape[0] * run.stream_x.shape[1] == 192
    assert set(res["timing_parts_s"]) == {"rates", "fit", "damage", "neighbors", "total"}
    assert res["taus"] == run.taus and res["stages"] == stages and res["scopes"] == ["both", "q", "k"]
    assert isinstance(res["timing_s"], float)
    assert set(res["blocks"]) == set(res["layer"]) == set(res["per_head_attn"]) == {str(t) for t in run.taus}
    for tau in map(str, run.taus):
        for s, H in (("q", Hq), ("k", Hk)):
            block = res["blocks"][tau][s]
            assert len(block["n_dense_head"]) == H and len(block["credit_head"]) == H
        assert set(res["layer"][tau]) == {"both", "q", "k"}
        for scope in ("both", "q", "k"):
            assert list(res["layer"][tau][scope]) == sorted(stages)  # JSON objects are stored with sorted keys
            for st in stages:
                assert set(res["layer"][tau][scope][st]) == {"kl_next", "kl_attn", "kl_next_vs_intact",
                                                             "kl_attn_vs_intact"}
        assert set(res["per_head_attn"][tau]) == set(stages)
        assert all(len(v) == Hq for v in res["per_head_attn"][tau].values())
    assert {"kl_next", "kl_attn"} <= set(res["intact"])
    for s, H in (("q", Hq), ("k", Hk)):
        for kind in ("r2_in", "r2_out"):
            assert set(res["fit"][s][kind]) == set(stages[2:])
            assert all(len(v) == H for v in res["fit"][s][kind].values())
        assert len(res["neighbors"]["matched_frac"][s]) == H
        assert set(res["neighbors"]["fit"][s]["r2_out"]) == set(stages[2:])
    nb = res["neighbors"]
    assert set(nb) == {"n_draws", "n_draws_logits", "n_matched", "matched_frac", "block_credit", "uncovered_share",
                       "fully_matched", "n_draws_fully_matched", "n_draws_head", "layer", "per_head_attn", "fit"}
    assert (nb["n_draws"], nb["n_draws_logits"]) == (cfg.eval.neighbor_sets, cfg.eval.neighbor_sets_logits) == (4, 2)
    for s, H in (("q", Hq), ("k", Hk)):
        assert len(nb["n_matched"][s]) == len(nb["block_credit"][s]) == H
    assert set(nb["layer"]) == set(stages[:-1])
    for entry in nb["layer"].values():
        assert set(entry) == {"kl_attn_draws", "kl_attn_mean_over_draws", "kl_next_draws"}
        assert len(entry["kl_attn_draws"]) == 4 and len(entry["kl_next_draws"]) == 2
    names = (["dd", "ds", "dp", "sd", "ss", "sp", "pd", "ps", "pp"] if run.name == "qwen_path"
             else ["dd", "ds", "sd", "ss"])
    n_block = len(names)
    assert res["blocks_logit"]["block_names"] == names
    assert set(res["blocks_logit"]) == {"block_names", "n_docs", "identity_max_rel_err", "per_head", "neighbors"}
    # the arm's own distance R2 of the full and the native map is not repeated among the neighbours
    assert set(res["blocks_logit"]["per_head"]) == {"cov_share", "var_ratio", "r2_dist", "r2_dist_full",
                                                    "r2_dist_native"}
    assert set(res["blocks_logit"]["neighbors"]) == {"cov_share", "var_ratio", "r2_dist", "n_draws_head"}
    for part in ("per_head", "neighbors"):
        entry = res["blocks_logit"][part]
        for key in ("cov_share", "var_ratio", "r2_dist"):
            assert set(entry[key]) == set(names) and all(len(v) == Hq for v in entry[key].values())
    assert len(res["blocks_logit"]["per_head"]["r2_dist_full"]) == Hq
    assert len(res["blocks_logit"]["per_head"]["r2_dist_native"]) == Hq
    assert len(res["blocks_logit"]["neighbors"]["n_draws_head"]) == Hq

    shapes = {
        "kl_next_doc": (n_tau, 3, n_stage + 1, n_docs), "kl_attn_doc_head": (n_tau, 3, n_stage + 1, n_docs, Hq),
        "kl_next_vs_intact_doc": (n_tau, 3, n_stage + 1, n_docs),
        "kl_attn_vs_intact_doc_head": (n_tau, 3, n_stage + 1, n_docs, Hq),
        "kl_next_tok_none": (n_docs, T), "kl_next_tok_mean": (n_docs, T), "kl_attn_tok_none": (n_docs, T),
        "kl_attn_tok_mean": (n_docs, T), "kl_next_tok_intact": (n_docs, T), "kl_attn_tok_intact": (n_docs, T),
        "nb_kl_attn_doc_head": (4, n_stage - 1, n_docs, Hq), "nb_kl_next_doc": (2, n_stage - 1, n_docs),
        "nb_credit_ratio_q": (4, Hq), "nb_credit_ratio_k": (4, Hk), "nb_size_q": (4, Hq), "nb_size_k": (4, Hk),
        "nb_target_ratio_q": (Hq,), "nb_target_ratio_k": (Hk,), "nb_n_zero_credit_q": (4, Hq),
        "nb_n_zero_credit_k": (4, Hk),
        "nb_mask_q": (4, Hq, M), "nb_mask_k": (4, Hk, M), "nb_valid_head": (4, Hq), "nb_fully_matched": (4,),
        "nb_r2_out_q": (4, n_fit, Hq), "nb_r2_out_k": (4, n_fit, Hk),
        "r2_in_q": (n_fit, Hq), "r2_in_k": (n_fit, Hk), "r2_out_q": (n_fit, Hq), "r2_out_k": (n_fit, Hk),
        "mu_q": (Hq, g.d_head), "mu_k": (Hk, g.d_head),
        "dense_mask_q": (n_tau, Hq, M), "dense_mask_k": (n_tau, Hk, M),
        "blk_cov_share": (n_block, Hq), "blk_var_ratio": (n_block, Hq), "blk_r2_dist": (n_block, Hq),
        "blk_r2_dist_full": (Hq,), "blk_r2_dist_native": (Hq,),
        "nb_blk_cov_share": (2, n_block, Hq), "nb_blk_var_ratio": (2, n_block, Hq),
        "nb_blk_r2_dist": (2, n_block, Hq),
        "taus": (n_tau,), "stage_names": (n_stage + 1,), "scope_names": (3,), "nb_stage_names": (n_stage - 1,),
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
    assert npz["dense_mask_q"].dtype == bool and npz["nb_mask_k"].dtype == bool
    # the stage axis of the per-document arrays: the intact arm first, then the stages
    assert npz["stage_names"].tolist() == ["intact"] + stages
    assert npz["scope_names"].tolist() == ["both", "q", "k"]
    assert npz["nb_stage_names"].tolist() == stages[:-1] and npz["fit_stage_names"].tolist() == stages[2:]
    assert npz["block_names"].tolist() == names and npz["taus"].tolist() == run.taus


def test_dense_blocks_are_the_stored_offset0_rates(run):
    for s in SIDES:
        rate0 = run.eval[f"rate_{s}"][0].astype(np.float64)
        for ti, tau in enumerate(run.taus):
            mask = run.npz[f"dense_mask_{s}"][ti]
            assert np.array_equal(mask, rate0 >= tau)
            block = run.res["blocks"][str(tau)][s]
            assert block["n_dense_head"] == mask.sum(1).tolist() and block["n_dense"] == int(mask.sum())
            p = run.eval[f"credit_{s}_doc"].astype(np.float64).sum(0)
            p = p / p.sum(1, keepdims=True)
            np.testing.assert_allclose(numbers(block["credit_head"]), (p * mask).sum(1), rtol=1e-9, atol=1e-12)
    for ti, tau in enumerate(run.taus):
        assert run.res["blocks"][str(tau)]["n_dense"] == int(run.npz["dense_mask_q"][ti].sum()
                                                             + run.npz["dense_mask_k"][ti].sum())
    assert run.res["rate_guard_max_abs_diff"] <= 1e-3
    # the scenarios really are what the tests below rely on
    primary_q, primary_k = (run.npz[f"dense_mask_{s}"][run.primary] for s in SIDES)
    assert primary_q.any() and primary_k.any()
    threshold_skips = {key: why for key, why in run.res["skipped"].items() if key.split("/")[0] in map(str, run.taus)}
    if run.name == "neox":  # nothing fires on half of the tokens: that threshold is recorded as not measurable
        half = run.taus.index(0.5)
        assert run.res["blocks"]["0.5"]["n_dense"] == 0
        assert threshold_skips == {"0.5": "no dense neuron at this threshold"}
        assert np.isnan(run.npz["kl_next_doc"][half, :, 1:]).all()
        assert np.isnan(run.npz["kl_attn_doc_head"][half, :, 1:]).all()
        assert np.isnan(run.npz["kl_attn_vs_intact_doc_head"][half, :, 1:]).all()
        assert np.isfinite(run.npz["kl_next_doc"][half, :, 0]).all()  # the intact arm does not depend on the block
        assert run.res["layer"]["0.5"]["both"]["mean"] == {"kl_next": "NaN", "kl_attn": "NaN",
                                                           "kl_next_vs_intact": "NaN", "kl_attn_vs_intact": "NaN"}
        assert run.res["per_head_attn"]["0.5"]["none"] == ["NaN"] * 4
    else:
        assert threshold_skips == {}  # the other entries: test_skip_reasons_follow_from_the_inputs
        assert all(run.res["blocks"][str(tau)]["n_dense"] > 0 for tau in run.taus)
        assert np.isfinite(run.npz["kl_next_doc"]).all() and np.isfinite(run.npz["kl_attn_vs_intact_doc_head"]).all()
    if run.name == "neox_dense":  # every rank up to 8 truncates
        assert primary_q.sum(1).min() > 8 and primary_k.sum(1).min() > 8
        assert not primary_q.all(1).any() and not primary_k.all(1).any()


def expected_skips(res, eval_arrays, npz, cfg):
    """Every entry ``skipped`` must have, derived from the evaluation arrays, the stored dense
    masks and the stored neighbour ratios alone: {key: None (fixed text) or the heads the text
    names (with the cause of each for never-matched blocks)}."""
    out = {}
    taus = [str(t) for t in res["taus"]]
    primary = taus.index(str(res["primary_tau"]))
    for ti, tau in enumerate(taus):
        has = {s: npz[f"dense_mask_{s}"][ti].any() for s in SIDES}
        if not (has["q"] or has["k"]):
            out[tau] = None
            continue
        for s in SIDES:
            if not has[s]:
                out[f"{tau}/{s}"] = None
    p = {s: eval_arrays[f"credit_{s}_doc"].astype(np.float64).sum(0) for s in SIDES}  # [H, M]
    for s in SIDES:
        no_credit = p[s].sum(1) == 0
        if no_credit.any():
            out[f"credit/{s}"] = np.flatnonzero(no_credit).tolist()
    dense_p = {s: npz[f"dense_mask_{s}"][primary] for s in SIDES}
    any_dense = dense_p["q"].any() or dense_p["k"].any()
    n_draws, n_logit = cfg.eval.neighbor_sets, min(cfg.eval.neighbor_sets_logits, cfg.eval.neighbor_sets)
    n_block_docs = min(cfg.eval.block_docs, res["n_docs"])
    if not any_dense:
        out["neighbors"] = out["blocks_logit"] = None
        return out
    T = res["seq_len"]
    if n_block_docs == 0 or cfg.eval.link_min_query_pos >= T:
        out["blocks_logit"] = None
    else:
        if n_block_docs < 2:
            out["blocks_logit/r2_dist"] = None
        vanished = ~np.isfinite(npz["blk_cov_share"]).all(0)
        if vanished.any():
            out["blocks_logit/heads"] = np.flatnonzero(vanished).tolist()
    if n_draws == 0:
        out["neighbors"] = None
        return out
    if n_logit == 0:
        out["neighbors_logits"] = None
    for s in SIDES:
        matched = np.isfinite(npz[f"nb_credit_ratio_{s}"]).any(0)
        never = dense_p[s].any(1) & ~matched
        causes = {}
        for h in np.flatnonzero(never):
            c_d, c_s = p[s][h][dense_p[s][h]].sum(), p[s][h][~dense_p[s][h]].sum()
            causes[int(h)] = ("no credit in the head" if c_d + c_s == 0 else "no credit in the block" if c_d == 0
                              else "the block holds all of the head's credit" if c_s == 0
                              else "no set of non-dense neurons within the tolerance of the target credit")
        if causes:
            out[f"neighbors/{s}"] = causes
    full = npz["nb_fully_matched"]
    if not full.any():
        out["neighbors/layer"] = None
    elif n_logit and not full[:n_logit].any():
        out["neighbors/layer_next"] = None
    return out


def check_skips(skipped, expected):
    """``skipped`` has exactly the keys of ``expected`` and names exactly its heads and causes."""
    assert set(skipped) == set(expected), (sorted(skipped), sorted(expected))
    for key, heads in expected.items():
        if isinstance(heads, list):
            assert ("heads " + str(heads) + " ") in skipped[key], (key, skipped[key])
        elif isinstance(heads, dict):
            named = [int(h) for h in re.findall(r"head (\d+) \(", skipped[key])]
            assert named == sorted(heads), (key, skipped[key])
            for h, cause in heads.items():
                assert f"head {h} ({cause})" in skipped[key], (key, skipped[key])


def test_skip_reasons_follow_from_the_inputs(run):
    """Everything that could not be computed has its entry in ``skipped``, nothing else has one;
    the entries are derived here from the inputs and the stored masks and sets."""
    expected = expected_skips(run.res, run.eval, run.npz, run.cfg)
    check_skips(run.res["skipped"], expected)
    if run.name == "neox":  # the scenario has a block that cannot be matched: the control says so
        assert "neighbors/q" in expected and "neighbors/layer" in expected


def test_json_numbers_are_means_of_the_stored_arrays(run):
    res, npz = run.res, run.npz
    stages = res["stages"]
    for ti, tau in enumerate(run.taus):
        for ci, scope in enumerate(res["scopes"]):
            for si, st in enumerate(stages):
                entry = res["layer"][str(tau)][scope][st]
                for key, arr in (("kl_next", "kl_next_doc"), ("kl_attn", "kl_attn_doc_head"),
                                 ("kl_next_vs_intact", "kl_next_vs_intact_doc"),
                                 ("kl_attn_vs_intact", "kl_attn_vs_intact_doc_head")):
                    np.testing.assert_allclose(as_float(entry[key]), npz[arr][ti, ci, si + 1].astype(np.float64).mean(),
                                               rtol=1e-5, atol=1e-12, equal_nan=True)
        for si, st in enumerate(stages):
            np.testing.assert_allclose(numbers(res["per_head_attn"][str(tau)][st]),
                                       npz["kl_attn_doc_head"][ti, 0, si + 1].astype(np.float64).mean(0),
                                       rtol=1e-5, equal_nan=True)
    assert res["intact"]["kl_next"] == pytest.approx(float(npz["kl_next_doc"][0, 0, 0].astype(np.float64).mean()),
                                                     rel=1e-5)
    assert res["intact"]["kl_attn"] == pytest.approx(float(npz["kl_attn_doc_head"][0, 0, 0].astype(np.float64).mean()),
                                                     rel=1e-5)
    np.testing.assert_allclose(numbers(res["intact"]["kl_attn_head"]),
                               npz["kl_attn_doc_head"][0, 0, 0].astype(np.float64).mean(0), rtol=1e-5)
    # the intact arm: the same in every row, and zero against itself
    assert (npz["kl_next_doc"][:, :, 0] == npz["kl_next_doc"][0, 0, 0]).all()
    assert (npz["kl_attn_doc_head"][:, :, 0] == npz["kl_attn_doc_head"][0, 0, 0]).all()
    assert (npz["kl_next_vs_intact_doc"][:, :, 0] == 0).all()
    assert (npz["kl_attn_vs_intact_doc_head"][:, :, 0] == 0).all()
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


# --------------------------------------------------------------------------- known answers: damage
def test_intact_arm_matches_a_direct_computation(run):
    ad, folded, nat = run.sess.adapter, run.folded, run.nat
    att = ad.attend(run.x, raw_side(folded.q, run.x), raw_side(folded.k, run.x))
    kl_attn = kl_rows(nat["logp"], att["logp"])  # [n_docs, Hq, T]
    kl_next = kl_tokens(nat["logits"], hooked_logits(run.sess, run.ids, att["out"]))  # [n_docs, T]
    np.testing.assert_allclose(run.npz["kl_attn_doc_head"][run.primary, 0, 0], kl_attn.mean(2).numpy(), rtol=2e-4,
                               atol=1e-8)
    np.testing.assert_allclose(run.npz["kl_next_doc"][run.primary, 0, 0], kl_next.mean(1).numpy(), rtol=2e-4,
                               atol=1e-9)
    np.testing.assert_allclose(run.npz["kl_attn_tok_intact"], kl_attn.mean(1).numpy(), rtol=2e-4, atol=1e-8)
    np.testing.assert_allclose(run.npz["kl_next_tok_intact"], kl_next.numpy(), rtol=2e-4, atol=1e-9)
    # the JSON numbers: means over documents, tokens and heads of the same direct computation
    intact = run.res["intact"]
    assert intact["kl_attn"] == pytest.approx(float(kl_attn.double().mean()), rel=2e-4)
    assert intact["kl_next"] == pytest.approx(float(kl_next.double().mean()), rel=2e-4)
    np.testing.assert_allclose(numbers(intact["kl_attn_head"]), kl_attn.double().mean((0, 2)).numpy(), rtol=2e-4)
    assert run.res["intact"]["kl_attn"] > 1e-3  # the arm is not the native model: the KLs mean something


def test_every_stage_and_scope_matches_a_direct_computation(run):
    """Masks, means and maps applied by hand, for all thresholds that have a block: the maps
    come from a regression on the raw stream tokens, not from the module.  All combinations of
    a threshold go through the model as one stacked batch."""
    sess, folded, nat, npz = run.sess, run.folded, run.nat, run.npz
    ad, g = sess.adapter, sess.adapter.geometry
    ridge = run.cfg.eval.rrr_ridge
    n_docs, T = run.ids.shape
    xc = run.x - run.x_mean
    intact_raw = {s: raw_side(folded.side(s), run.x) for s in SIDES}
    att0 = ad.attend(run.x, intact_raw["q"], intact_raw["k"])
    logits0 = hooked_logits(sess, run.ids, att0["out"])
    n_checked = 0
    for ti in range(len(run.taus)):
        if not (npz["dense_mask_q"][ti].any() or npz["dense_mask_k"][ti].any()):
            continue
        fitted = {}
        for s in SIDES:
            mask = npz[f"dense_mask_{s}"][ti]
            fitted[s] = {h: direct_regression(run, s, h, mask[h], ridge) for h in range(len(mask)) if mask[h].any()}
        combos, q_raws, k_raws = [], [], []
        for si, stage in enumerate(run.stages, start=1):
            replaced = {}
            for s in SIDES:
                side, mask = folded.side(s), npz[f"dense_mask_{s}"][ti]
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
            for ci, scope in enumerate(("both", "q", "k")):
                if scope != "both" and not npz[f"dense_mask_{scope}"][ti].any():
                    assert np.isnan(npz["kl_attn_doc_head"][ti, ci, si]).all()  # nothing to replace: not measured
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
        for i, (si, stage, ci, scope) in enumerate(combos):
            where = f"tau {run.taus[ti]}, scope {scope}, stage {stage}"
            np.testing.assert_allclose(npz["kl_attn_doc_head"][ti, ci, si], attn_native[i].mean(2), rtol=2e-3,
                                       atol=1e-6, err_msg=where)
            np.testing.assert_allclose(npz["kl_attn_vs_intact_doc_head"][ti, ci, si], attn_intact[i].mean(2),
                                       rtol=2e-3, atol=1e-6, err_msg=where)
            np.testing.assert_allclose(npz["kl_next_doc"][ti, ci, si], next_native[i].mean(1), rtol=2e-3, atol=1e-8,
                                       err_msg=where)
            np.testing.assert_allclose(npz["kl_next_vs_intact_doc"][ti, ci, si], next_intact[i].mean(1), rtol=2e-3,
                                       atol=1e-8, err_msg=where)
            entry = run.res["layer"][str(run.taus[ti])][scope][stage]  # JSON: means over docs (tokens, heads)
            for key, direct in (("kl_attn", attn_native[i]), ("kl_attn_vs_intact", attn_intact[i]),
                                ("kl_next", next_native[i]), ("kl_next_vs_intact", next_intact[i])):
                assert as_float(entry[key]) == pytest.approx(float(direct.double().mean()), rel=2e-3, abs=1e-9), \
                    (where, key)
            if ti == run.primary and scope == "both":
                np.testing.assert_allclose(numbers(run.res["per_head_attn"][str(run.taus[ti])][stage]),
                                           attn_native[i].double().mean((0, 2)), rtol=2e-3, atol=1e-8)
            if ti == run.primary and scope == "both" and stage in ("none", "mean"):
                np.testing.assert_allclose(npz[f"kl_attn_tok_{stage}"], attn_native[i].mean(1), rtol=2e-3, atol=1e-6)
                np.testing.assert_allclose(npz[f"kl_next_tok_{stage}"], next_native[i], rtol=2e-3, atol=1e-8)
            # removing or replacing a block really changes the patterns (not a comparison 0 == 0)
            assert npz["kl_attn_vs_intact_doc_head"][ti, ci, si].max() > 1e-4, where
            n_checked += 1
    assert n_checked >= len(run.stages) * 3


def test_scope_both_per_head_is_this_heads_block_replaced(run):
    """A head's pattern depends only on its own queries and keys: the stored per-head damage of
    removing all blocks of a scope (stage ``none``) equals a direct computation in which ONLY
    this head's blocks of that scope are removed (its own query block, the block of its key
    head) and every other head keeps all its neurons."""
    sess, folded, npz, nat = run.sess, run.folded, run.npz, run.nat
    ad, g = sess.adapter, sess.adapter.geometry
    ti = run.primary
    dense = {s: npz[f"dense_mask_{s}"][ti] for s in SIDES}
    intact = {s: raw_side(folded.side(s), run.x) for s in SIDES}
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
            if scope != "both" and not dense[scope].any():
                continue  # the scope is not measured at all (NaN)
            combos.append((ci, h))
            q_raws.append(raw_side(folded.q, run.x, keep=keep["q"]))
            k_raws.append(raw_side(folded.k, run.x, keep=keep["k"]))
    assert combos
    n, n_docs = len(combos), run.ids.shape[0]
    att = ad.attend(run.x.repeat(n, 1, 1), torch.cat(q_raws), torch.cat(k_raws))
    attn = kl_rows(nat["logp"].repeat(n, 1, 1, 1), att["logp"]).view(n, n_docs, g.n_q_heads, -1).mean(3)
    arr = npz["kl_attn_doc_head"][ti]  # [scope, stage, doc, head]
    none = npz["stage_names"].tolist().index("none")
    for i, (ci, h) in enumerate(combos):
        np.testing.assert_allclose(arr[ci, none, :, h], attn[i, :, h], rtol=2e-3, atol=1e-6, err_msg=f"{ci} {h}")
    # heads without any block of the scope: the intact arm, exactly, in every stage
    q_block = dense["q"].any(1)
    k_block = dense["k"].any(1)[list(g.q_to_k)]
    for ci, scope in enumerate(("both", "q", "k")):
        if scope != "both" and not dense[scope].any():
            assert np.isnan(arr[ci, 1:]).all()
            continue
        touched = {"both": q_block | k_block, "q": q_block, "k": k_block}[scope]
        for h in np.flatnonzero(~touched):
            np.testing.assert_allclose(arr[ci, 1:, :, h], np.broadcast_to(arr[0, 0, :, h], arr[ci, 1:, :, h].shape),
                                       rtol=1e-6, err_msg=f"{scope} {h}")


# --------------------------------------------------------------------------- known answers: fit
def test_fit_matches_a_direct_regression_on_the_raw_stream(run):
    npz, res = run.npz, run.res
    ridge = run.cfg.eval.rrr_ridge
    xc = (run.x.double() - torch.from_numpy(run.xstats["mean"])).numpy()
    checked = 0
    for s in SIDES:
        side = run.folded.side(s)
        mask = npz[f"dense_mask_{s}"][run.primary]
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
def test_neighbour_sets_match_credit_avoid_dense_neurons_and_are_reproducible(run):
    """The preregistered target, by hand: a set's credit is ``min(c_D, 0.5 * c_S)`` within the
    tolerance, ``c_D`` / ``c_S`` the within-head credit of the block / of the other neurons."""
    npz, cfg, res = run.npz, run.cfg, run.res
    g = run.sess.adapter.geometry
    tol = cfg.eval.neighbor_credit_tol
    n_draws = cfg.eval.neighbor_sets
    nb = res["neighbors"]
    credit_head, dense, c_d, n_matched = {}, {}, {}, {}
    for s in SIDES:
        p = run.eval[f"credit_{s}_doc"].astype(np.float64).sum(0)
        credit_head[s], dense[s] = p / p.sum(1, keepdims=True), npz[f"dense_mask_{s}"][run.primary]
        mask, ratio, size = npz[f"nb_mask_{s}"], npz[f"nb_credit_ratio_{s}"], npz[f"nb_size_{s}"]
        has_block = dense[s].any(1)
        c_d[s] = (credit_head[s] * dense[s]).sum(1)
        target_ratio = np.where(has_block, np.minimum(c_d[s], 0.5 * (1 - c_d[s])) / c_d[s], np.nan)
        np.testing.assert_allclose(npz[f"nb_target_ratio_{s}"], target_ratio, rtol=1e-6, equal_nan=True)
        assert not (mask & dense[s][None]).any()  # never a dense neuron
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
    # pooled block credit and the share of it in blocks matched in fewer than half of the draws
    n_links = run.eval["n_links_doc_head"].astype(np.float64).sum()
    block_credit = {s: (run.eval[f"credit_{s}_doc"].astype(np.float64).sum(0) * dense[s]).sum(1) / n_links
                    for s in SIDES}
    for s in SIDES:
        np.testing.assert_allclose(numbers(nb["block_credit"][s]), block_credit[s], rtol=1e-9)
    uncovered = sum(block_credit[s][n_matched[s] < n_draws / 2].sum() for s in SIDES)
    total = sum(block_credit[s].sum() for s in SIDES)
    assert as_float(nb["uncovered_share"]) == pytest.approx(uncovered / total, rel=1e-9, abs=1e-15)
    again = dc.draw_neighbor_sets(credit_head, dense, n_draws, tol, 0, run.arm)
    for s in SIDES:
        assert np.array_equal(again[s]["mask"], npz[f"nb_mask_{s}"])  # same (seed, arm, draw): same sets
        np.testing.assert_allclose(again[s]["ratio"], npz[f"nb_credit_ratio_{s}"], rtol=1e-6, equal_nan=True)

    matched = {s: np.isfinite(npz[f"nb_credit_ratio_{s}"]) for s in SIDES}
    has = {s: dense[s].any(1) for s in SIDES}
    q2k = list(g.q_to_k)
    valid = ((matched["q"] | ~has["q"][None]) & (matched["k"] | ~has["k"][None])[:, q2k]
             & (has["q"] | has["k"][q2k])[None])
    full = (matched["q"] | ~has["q"][None]).all(1) & (matched["k"] | ~has["k"][None]).all(1)
    assert np.array_equal(npz["nb_valid_head"], valid) and np.array_equal(npz["nb_fully_matched"], full)
    assert nb["fully_matched"] == full.tolist()
    assert nb["n_draws_fully_matched"] == int(full.sum())
    assert nb["n_draws_head"] == valid.sum(0).tolist()
    if run.name == "qwen":  # every block holds less than a third of its head's credit: target c_D, all matched
        assert all((c_d[s] < 1 / 3).all() for s in SIDES)
        assert all((npz[f"nb_target_ratio_{s}"] == 1).all() for s in SIDES)
        assert full.all() and valid.all() and as_float(nb["uncovered_share"]) == 0
        other_seed = dc.draw_neighbor_sets(credit_head, dense, n_draws, tol, 1, run.arm)
        other_arm = dc.draw_neighbor_sets(credit_head, dense, n_draws, tol, 0, "another arm")
        for s in SIDES:
            assert not np.array_equal(other_seed[s]["mask"], npz[f"nb_mask_{s}"])
            assert not np.array_equal(other_arm[s]["mask"], npz[f"nb_mask_{s}"])
            assert not np.array_equal(npz[f"nb_mask_{s}"][0], npz[f"nb_mask_{s}"][1])
    elif run.name == "neox":  # a block too small to be matched (query head 3): flagged, the others are used
        assert not full.any() and valid.any() and not valid.all()
        assert matched["q"].any() and matched["k"].any()
        assert has["q"][3] and not matched["q"][:, 3].any() and c_d["q"][3] < 0.01
        assert 0 < as_float(nb["uncovered_share"]) < 0.05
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
        intact = npz["kl_attn_doc_head"][run.primary, 0, 0]
        assert (npz["nb_kl_attn_doc_head"] != intact[None, None]).any()  # the raw arrays keep what was measured
        assert np.isnan(numbers(nb["layer"]["none"]["kl_attn_draws"])).all()  # no draw is fully matched


def test_neighbour_damage_and_fit_match_a_direct_computation(run):
    sess, folded, nat, npz = run.sess, run.folded, run.nat, run.npz
    ad, g = sess.adapter, sess.adapter.geometry
    ridge = run.cfg.eval.rrr_ridge
    n_docs, T = run.ids.shape
    xc = run.x - run.x_mean
    xc64 = (run.x.double() - torch.from_numpy(run.xstats["mean"])).numpy()
    rank = run.ranks[0]
    stage_idx = {st: i for i, st in enumerate(npz["nb_stage_names"].tolist())}
    combos, q_raws, k_raws = [], [], []
    for j in (0, 3):
        raw = {st: {} for st in ("none", "mean", f"r{rank}")}
        for s in SIDES:
            side, mask = folded.side(s), npz[f"nb_mask_{s}"][j]
            mu_all = torch.zeros(side.n_heads, g.d_head)
            lin = torch.zeros(n_docs, T, side.n_heads, g.d_head)
            for h in range(side.n_heads):
                if not mask[h].any():
                    continue
                mu, B, S, _ = direct_regression(run, s, h, mask[h], ridge)
                mu_all[h] = torch.from_numpy(mu).float()
                lin[:, :, h] = xc @ torch.from_numpy(rank_r(B, S, rank)).float()
                y = (acts(side, run.x)[:, :, h].double().numpy() * mask[h]) @ side.dec[h].double().numpy()
                want = 1 - ((y - mu - xc64 @ B) ** 2).sum() / ((y - mu) ** 2).sum()
                assert npz[f"nb_r2_out_{s}"][j, -1, h] == pytest.approx(want, rel=1e-3, abs=1e-4)
            assert np.isnan(npz[f"nb_r2_out_{s}"][j][:, ~mask.any(1)]).all()
            keep = torch.from_numpy(~mask).float()
            raw["none"][s] = raw_side(side, run.x, keep=keep)
            raw["mean"][s] = raw_side(side, run.x, keep=keep, add=mu_all[None, None])
            raw[f"r{rank}"][s] = raw_side(side, run.x, keep=keep, add=mu_all[None, None] + lin)
        for st, parts in raw.items():
            combos.append((j, st))
            q_raws.append(parts["q"])
            k_raws.append(parts["k"])
    n = len(combos)
    att = ad.attend(run.x.repeat(n, 1, 1), torch.cat(q_raws), torch.cat(k_raws))
    logits = hooked_logits(sess, run.ids.repeat(n, 1), att["out"])
    attn = kl_rows(nat["logp"].repeat(n, 1, 1, 1), att["logp"]).view(n, n_docs, g.n_q_heads, T)
    nxt = kl_tokens(nat["logits"].repeat(n, 1, 1), logits).view(n, n_docs, T)
    for i, (j, st) in enumerate(combos):
        np.testing.assert_allclose(npz["nb_kl_attn_doc_head"][j, stage_idx[st]], attn[i].mean(2), rtol=2e-3,
                                   atol=1e-6, err_msg=f"draw {j}, stage {st}")
        if j < 2:  # only the first draws get the full-model measurement
            np.testing.assert_allclose(npz["nb_kl_next_doc"][j, stage_idx[st]], nxt[i].mean(1), rtol=2e-3,
                                       atol=1e-8, err_msg=f"draw {j}, stage {st}")
        # JSON layer numbers: the mean of the direct computation in a fully matched draw, NaN in any other
        layer = run.res["neighbors"]["layer"][st]
        full = bool(npz["nb_fully_matched"][j])
        for key, direct, there in (("kl_attn_draws", attn[i], True), ("kl_next_draws", nxt[i], j < 2)):
            if not there:
                continue
            value = as_float(layer[key][j])
            if full:
                assert value == pytest.approx(float(direct.double().mean()), rel=2e-3, abs=1e-9), (j, st, key)
            else:
                assert np.isnan(value), (j, st, key)
    # a head whose blocks found no neighbour set in a draw is left untouched: the intact arm
    intact = npz["kl_attn_doc_head"][run.primary, 0, 0]  # [n_docs, Hq]
    touched = npz["nb_mask_q"].any(2) | npz["nb_mask_k"].any(2)[:, list(g.q_to_k)]  # [n_draws, Hq]
    n_stage = len(stage_idx)
    for j, h in zip(*np.nonzero(~touched)):
        np.testing.assert_allclose(npz["nb_kl_attn_doc_head"][j, :, :, h],
                                   np.broadcast_to(intact[:, h], (n_stage, intact.shape[0])), rtol=1e-6)
    # ... and a touched head differs from it
    for j, h in zip(*np.nonzero(touched)):
        assert np.abs(npz["nb_kl_attn_doc_head"][j, 0, :, h] - intact[:, h]).max() > 1e-6
    valid = npz["nb_valid_head"]
    per_head = numbers(run.res["neighbors"]["per_head_attn"]["none"])
    for h in range(g.n_q_heads):
        if valid[:, h].any():
            want = npz["nb_kl_attn_doc_head"][valid[:, h], 0, :, h].astype(np.float64).mean()
            assert per_head[h] == pytest.approx(want, rel=1e-5)
        else:
            assert np.isnan(per_head[h])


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


def distance_r2_by_hand(maps, mask):
    """Two-fold cross-validated distance R2 in numpy, independent of the module: the even
    documents predict the odd ones and back; the prediction of an admissible entry ``(t, s)`` is
    the mean of the other fold's admissible entries at the same distance ``t - s`` (0 if there is
    none); ``R2 = 1 - SSE / (sum of squares of the predicted entries)``.  ``maps`` ``[n_docs, T,
    T]``, ``mask`` ``[T, T]`` bool.  NaN with fewer than two documents or nothing to explain."""
    maps, mask = np.asarray(maps, dtype=np.float64), np.asarray(mask, dtype=bool)
    if maps.shape[0] < 2:
        return np.nan
    t_idx, s_idx = np.nonzero(mask)
    dist = t_idx - s_idx
    T = mask.shape[0]
    folds = (maps[0::2], maps[1::2])
    sse = sst = 0.0
    for own, other in ((folds[0], folds[1]), (folds[1], folds[0])):
        sums = np.bincount(dist, weights=other[:, t_idx, s_idx].sum(0), minlength=T)
        counts = np.bincount(dist, minlength=T) * len(other)
        fit = np.divide(sums, counts, out=np.zeros(T), where=counts > 0)
        values = own[:, t_idx, s_idx]
        sse += ((values - fit[dist][None]) ** 2).sum()
        sst += (values ** 2).sum()
    return 1.0 - sse / sst if sst > 0 else np.nan


def centre_by_hand(maps, mask):
    """Every admissible row of ``maps`` ``[..., T, T]`` centred over its admissible keys, zero
    outside the mask ``[T, T]`` (numpy)."""
    maps, mask = np.asarray(maps, dtype=np.float64), np.asarray(mask, dtype=bool)
    count = mask.sum(1)
    mean = np.where(mask, maps, 0.0).sum(-1) / np.maximum(count, 1)
    return np.where(mask, maps - mean[..., None], 0.0)


def test_logit_blocks_match_a_direct_computation_and_shares_sum_to_one(run):
    sess, npz, res = run.sess, run.npz, run.res
    g = sess.adapter.geometry
    n_block_docs = run.cfg.eval.block_docs
    names = npz["block_names"].tolist()
    assert res["blocks_logit"]["n_docs"] == n_block_docs == 4 and res["blocks_logit"]["identity_max_rel_err"] < 1e-4
    maps, full, mask = brute_force_block_maps(run, npz["dense_mask_q"][run.primary], npz["dense_mask_k"][run.primary],
                                              n_block_docs)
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
        for h in range(g.n_q_heads):
            want = distance_r2_by_hand(maps[name][:, h].numpy(), mask.numpy())
            np.testing.assert_allclose(npz["blk_r2_dist"][bi, h], want, rtol=1e-4, atol=1e-6, equal_nan=True)
    np.testing.assert_allclose(npz["blk_cov_share"].sum(0), 1.0, atol=1e-9)
    for h in range(g.n_q_heads):
        assert npz["blk_r2_dist_full"][h] == pytest.approx(distance_r2_by_hand(full[:, h].numpy(), mask.numpy()),
                                                           rel=1e-4, abs=1e-6)
        native = centre_by_hand(run.nat["scores"][:n_block_docs, h].double().numpy(), mask.numpy())
        assert npz["blk_r2_dist_native"][h] == pytest.approx(distance_r2_by_hand(native, mask.numpy()),
                                                             rel=1e-4, abs=1e-6)
    assert (npz["blk_var_ratio"][0] > 1e-4).any()  # the dense block carries part of the map
    if run.name == "qwen_path":
        assert (npz["blk_var_ratio"][names.index("pp")] > 1e-4).all()  # ... and so does the dense path

    # the neighbour sets in the role of the block: draw 1
    nb_maps, nb_full, _ = brute_force_block_maps(run, npz["nb_mask_q"][1], npz["nb_mask_k"][1], n_block_docs)
    np.testing.assert_allclose(nb_full, full, atol=1e-9)  # another split of the same map
    valid = npz["nb_valid_head"][1]
    for bi, name in enumerate(names):
        want = (nb_maps[name] * full).sum((0, 2, 3)) / full_sq
        np.testing.assert_allclose(npz["nb_blk_cov_share"][1, bi][valid], want[valid], rtol=1e-4, atol=1e-7)
        assert np.isnan(npz["nb_blk_cov_share"][1, bi][~valid]).all()
    mean_dd = numbers(res["blocks_logit"]["neighbors"]["cov_share"]["dd"])
    for h in range(g.n_q_heads):
        draws = npz["nb_blk_cov_share"][:, 0, h]
        if np.isfinite(draws).any():
            assert mean_dd[h] == pytest.approx(np.nanmean(draws), rel=1e-9, abs=1e-12)
        else:
            assert np.isnan(mean_dd[h])
    assert res["blocks_logit"]["neighbors"]["n_draws_head"] == npz["nb_valid_head"][:2].sum(0).tolist()


# --------------------------------------------------------------------------- exact cases
@pytest.mark.parametrize("arch", ["neox", "qwen"])
def test_exactly_linear_blocks_are_reproduced_at_their_rank(tmp_path, arch):
    """Planted pairs +w / -w with zero thresholds and decoders +D / -D are the linear unit
    (w.x) D.  Query head 0 holds one pair (rank 1), query head 1 two pairs (rank 2), one key
    head one pair; no other neuron is dense.  The full-rank map and the rank-2 regression must
    reproduce the arm, rank 1 must fail exactly in query head 1, and removing the blocks or
    replacing them by their mean must damage."""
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
    ad = sess.adapter
    folded = make_arm_weights(sess, 0, cfg.arm("A2"), save=False)
    silent = {"q": (1, [2, 9]), "k": (3, [0, 5, 6])}  # neurons that never fire
    for s, (h, idx) in silent.items():
        folded.side(s).b[h, idx] = -1e4
    xs = measure.load_or_compute_xstats(sess.paths.xstats_npz, sess.model, ad, sess.pool.stream_val_ids())
    x_mean, cov_xx = torch.from_numpy(xs["mean"]), torch.from_numpy(xs["cov"])
    stats = dc.stream_neuron_stats(sess, folded, x_mean, cov_xx, int(xs["n"]))
    ranks = [1]
    stages = ("none", "mean", "r1", "lin")

    def block_set(blocks):
        fits = {s: dc.fit_side(stats[s], cov_xx, folded.side(s), blocks[s], ranks, cfg.eval.rrr_ridge) for s in SIDES}
        return dc.BlockSet(q=fits["q"], k=fits["k"], scopes=("both", "k"), stages=stages,
                           fit_stages=("r1", "lin"), logits=True, vs_intact=True, token_stages=("none",),
                           logit_blocks=False), fits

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
    c_d = credit_head[dense].sum()
    sizes = set()
    for seed in range(50):
        mask = dc.sample_neighbor_set(credit_head, dense, 0.10, np.random.default_rng(seed))
        assert mask is not None and mask.dtype == bool and mask.shape == (40,)
        assert not (mask & dense).any()
        assert c_d * 0.9 <= credit_head[mask].sum() <= c_d * 1.1
        sizes.add(int(mask.sum()))
    assert len(sizes) > 1  # random sets, not one fixed answer
    a = dc.sample_neighbor_set(credit_head, dense, 0.10, np.random.default_rng(7))
    b = dc.sample_neighbor_set(credit_head, dense, 0.10, np.random.default_rng(7))
    assert np.array_equal(a, b)
    with pytest.raises(ValueError, match="equal length"):
        dc.sample_neighbor_set(credit_head, dense[:-1], 0.10, rng)


def test_neighbour_target_is_the_smaller_of_the_block_credit_and_half_the_rest():
    """Preregistration: target ``min(c_D, 0.5 * c_S)``; equal to ``c_D`` up to a third of the
    head's credit, half the credit of the other neurons above."""
    tol = 0.10
    dense = np.zeros(12, dtype=bool)
    dense[:2] = True
    for c_d, want in ((0.2, 0.2), (1 / 3, 1 / 3), (0.8, 0.1)):
        credit = np.concatenate([[c_d / 2, c_d / 2], np.full(10, (1 - c_d) / 10)])
        assert dc.neighbor_target(credit, dense) == pytest.approx(want, rel=1e-12)
    # 80 % in the block: every set carries 0.1 of the head's credit (ratio 0.125 of the block's)
    credit = np.concatenate([[0.5, 0.3], np.full(10, 0.02)])
    for seed in range(20):
        mask = dc.sample_neighbor_set(credit, dense, tol, np.random.default_rng(seed))
        assert mask is not None and not (mask & dense).any()
        assert 0.1 * (1 - tol) - 1e-12 <= credit[mask].sum() <= 0.1 * (1 + tol) + 1e-12
        assert mask.sum() == 5  # 5 x 0.02: the only sums of 0.02 steps within [0.09, 0.11]
    # undefined or zero targets: no set
    assert np.isnan(dc.neighbor_target(np.full(12, np.nan), dense))  # no credit in the head
    assert np.isnan(dc.neighbor_target(np.full(12, 1 / 12), np.zeros(12, dtype=bool)))  # no block
    all_in_block = np.concatenate([[0.6, 0.4], np.zeros(10)])
    assert dc.neighbor_target(all_in_block, dense) == 0.0
    assert dc.sample_neighbor_set(all_in_block, dense, tol, np.random.default_rng(0)) is None
    with pytest.raises(ValueError, match="equal length"):
        dc.neighbor_target(credit, dense[:-1])
    # in a draw: target ratios and the number of neurons without credit in every set
    credit_head = {"q": np.stack([np.concatenate([[0.5, 0.3], np.full(10, 0.02)]),
                                  np.concatenate([[0.05, 0.05], np.full(6, 0.15), np.zeros(4)]),
                                  all_in_block]),
                   "k": np.full((1, 12), 1 / 12)}
    blocks = {"q": np.stack([dense, dense, dense]), "k": np.zeros((1, 12), dtype=bool)}
    sets = dc.draw_neighbor_sets(credit_head, blocks, 6, tol, seed=3, arm="A2")
    np.testing.assert_allclose(sets["q"]["target_ratio"], [0.125, 1.0, 0.0], rtol=1e-12)
    assert np.isnan(sets["k"]["target_ratio"]).all()
    ratio = sets["q"]["ratio"]
    assert (np.abs(ratio[:, 0] / 0.125 - 1) <= tol + 1e-9).all()
    assert np.isnan(ratio[:, 1:]).all()  # 0.1 cannot be formed from 0.15 steps; all credit in the block
    assert (sets["q"]["zero_credit"][:, 0] == 0).all() and (sets["q"]["zero_credit"][:, 1:] == -1).all()
    with_zero = np.concatenate([[0.1, 0.1], np.full(4, 0.2), np.zeros(6)])  # target 0.2: one neuron + zeros
    sets = dc.draw_neighbor_sets({"q": with_zero[None], "k": np.full((1, 12), 1 / 12)},
                                 {"q": dense[None], "k": np.zeros((1, 12), dtype=bool)}, 20, tol, seed=0, arm="A2")
    zero = sets["q"]["zero_credit"][:, 0]
    np.testing.assert_array_equal(zero, (sets["q"]["mask"][:, 0] & (with_zero == 0)).sum(1))
    np.testing.assert_array_equal(sets["q"]["size"][:, 0], zero + 1)
    assert zero.max() > 0  # neurons without credit do join the sets (the walk adds them for free)


def test_pooled_block_credit_and_uncovered_share_known_answers():
    credit_doc = np.zeros((2, 3, 4))
    credit_doc[0, 0] = [1.0, 2.0, 0.0, 1.0]
    credit_doc[1, 0] = [1.0, 0.0, 0.0, 1.0]
    credit_doc[1, 1] = [0.5, 0.5, 3.0, 0.0]
    dense = np.array([[True, False, False, False], [False, False, True, False], [True, True, False, False]])
    got = dc.pooled_block_credit(credit_doc, dense, n_links=10)
    np.testing.assert_allclose(got, [0.2, 0.3, 0.0])
    np.testing.assert_allclose(dc.pooled_block_credit(credit_doc, dense, n_links=0), [2.0, 3.0, 0.0])
    with pytest.raises(ValueError, match="does not match"):
        dc.pooled_block_credit(credit_doc, dense[:2], n_links=10)
    block = {"q": np.array([0.2, 0.3, 0.0]), "k": np.array([0.1, 0.4])}
    # a block counts as uncovered if fewer than half of the draws found its set (here: fewer than 2 of 4)
    n_matched = {"q": np.array([1, 2, 0]), "k": np.array([4, 0])}
    assert dc.uncovered_share(block, n_matched, 4) == pytest.approx((0.2 + 0.4) / 1.0)
    n_matched = {"q": np.array([2, 2, 0]), "k": np.array([4, 3])}
    assert dc.uncovered_share(block, n_matched, 4) == 0.0
    assert dc.uncovered_share(block, {"q": np.array([1, 1, 1]), "k": np.array([1, 1])}, 3) == pytest.approx(1.0)
    assert np.isnan(dc.uncovered_share(block, n_matched, 0))
    assert np.isnan(dc.uncovered_share({"q": np.zeros(3), "k": np.zeros(2)}, n_matched, 4))


def test_impossible_neighbour_matches_are_flagged_not_forced():
    rng = np.random.default_rng(1)
    dense = np.zeros(10, dtype=bool)
    dense[:2] = True
    # the dense block holds all of the head's credit: nothing left to match
    assert dc.sample_neighbor_set(np.array([0.6, 0.4] + [0.0] * 8), dense, 0.10, rng) is None
    # a block with 70 % of the credit is matched at half the rest: 4 x 0.0375 = 0.15
    heavy = np.array([0.4, 0.3] + [0.3 / 8] * 8)
    mask = dc.sample_neighbor_set(heavy, dense, 0.10, rng)
    assert mask is not None and mask.sum() == 4 and heavy[mask].sum() == pytest.approx(0.15)
    # no credit on the dense block / no credit in the head at all / no dense block
    assert dc.sample_neighbor_set(np.array([0.0, 0.0] + [1 / 8] * 8), dense, 0.10, rng) is None
    assert dc.sample_neighbor_set(np.full(10, np.nan), dense, 0.10, rng) is None
    assert dc.sample_neighbor_set(np.full(10, 0.1), np.zeros(10, dtype=bool), 0.10, rng) is None
    # every sparse neuron alone overshoots the target
    lumpy = np.array([0.05, 0.05] + [0.9 / 8] * 8)
    assert dc.sample_neighbor_set(lumpy, dense, 0.10, rng) is None
    # the sums that can be formed (multiples of 0.2 / 0.9) miss the window around 0.3 / 0.9
    grid = np.array([0.15, 0.15, 0.2, 0.2, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0])
    grid = grid / grid.sum()
    assert dc.sample_neighbor_set(grid, dense, 0.05, rng) is None
    # in a whole draw: one head matchable, one not
    credit_head = {"q": np.stack([np.full(10, 0.1), lumpy]), "k": np.full((1, 10), 0.1)}
    blocks = {"q": np.stack([dense, dense]), "k": np.zeros((1, 10), dtype=bool)}
    sets = dc.draw_neighbor_sets(credit_head, blocks, 5, 0.10, seed=0, arm="A2")
    assert np.isfinite(sets["q"]["ratio"][:, 0]).all() and (sets["q"]["size"][:, 0] == 2).all()
    assert np.isnan(sets["q"]["ratio"][:, 1]).all() and (sets["q"]["size"][:, 1] == -1).all()
    assert not sets["q"]["mask"][:, 1].any() and np.isnan(sets["k"]["ratio"]).all()
    valid = dc._head_validity({s: np.isfinite(sets[s]["ratio"]) for s in SIDES},
                              {s: blocks[s].any(1) for s in SIDES}, q_to_k=(0, 0))
    assert valid[:, 0].all() and not valid[:, 1].any()


# --------------------------------------------------------------------------- distance R2
def test_distance_r2_known_answers():
    T, n_docs = 24, 6
    gen = torch.Generator().manual_seed(0)
    mask = dc.link_query_mask(T, 8, torch.device("cpu"))
    idx = torch.arange(T)
    assert mask[8, 1] and mask[8, 8] and not mask[8, 0] and not mask[8, 9] and not mask[7, 3]
    dist = (idx[:, None] - idx[None, :]).clamp_min(0)
    profile = torch.randn(T, generator=gen, dtype=torch.float64)
    pure = profile[dist][None].repeat(n_docs, 1, 1)
    assert dc.distance_r2(pure, mask) == pytest.approx(1.0, abs=1e-12)
    noise = torch.randn(n_docs, T, T, generator=gen, dtype=torch.float64)
    assert dc.distance_r2(noise, mask) < 0.02  # nothing to learn from the other fold
    mixed = pure + noise
    r2 = dc.distance_r2(mixed, mask)
    assert 0.2 < r2 < 0.8

    def by_hand(maps):
        folds = [maps[0::2], maps[1::2]]
        sse = sst = 0.0
        for a, b in ((0, 1), (1, 0)):
            fit = {}
            for d in range(T):
                values = [float(m[t, t - d]) for m in folds[b] for t in range(d, T) if mask[t, t - d]]
                fit[d] = sum(values) / len(values) if values else 0.0
            for m in folds[a]:
                for t in range(T):
                    for s in range(t + 1):
                        if mask[t, s]:
                            sse += (float(m[t, s]) - fit[t - s]) ** 2
                            sst += float(m[t, s]) ** 2
        return 1 - sse / sst

    assert r2 == pytest.approx(by_hand(mixed), abs=1e-10)
    assert dc.distance_r2(noise, mask) == pytest.approx(by_hand(noise), abs=1e-10)
    # entries outside the mask are ignored, whatever they hold
    polluted = mixed.clone()
    polluted[:, ~mask] = 1e6
    assert dc.distance_r2(polluted, mask) == pytest.approx(r2, abs=1e-10)
    assert r2 == pytest.approx(distance_r2_by_hand(mixed.numpy(), mask.numpy()), abs=1e-10)
    # the score maps of the pipeline are centred per query over its admissible keys: a map of the
    # distance alone then is no longer one (the row mean depends on t) and its distance R2 stays
    # below 1, the further the broader the profile
    centred = {}
    for width in (0.5, 24.0):
        uncentred = torch.exp(-dist.double() / width)[None].repeat(n_docs, 1, 1)
        assert dc.distance_r2(uncentred, mask) == pytest.approx(1.0, abs=1e-12)
        maps = torch.from_numpy(centre_by_hand(uncentred.numpy(), mask.numpy()))
        centred[width] = dc.distance_r2(maps, mask)
        assert centred[width] == pytest.approx(by_hand(maps), abs=1e-10)
    assert 0.8 < centred[24.0] < centred[0.5] < 1 - 1e-3
    # undefined cases
    assert np.isnan(dc.distance_r2(pure[:1], mask)) and np.isnan(dc.distance_r2(torch.zeros(4, T, T), mask))
    with pytest.raises(ValueError, match="n_docs"):
        dc.distance_r2(pure[0], mask)
    # the accumulator with a leading head axis gives the per-head numbers
    acc = dc.DistanceR2(mask, (2,))
    for i in range(n_docs):
        acc.update(torch.stack([pure[i], mixed[i]]), i % 2)
    np.testing.assert_allclose(acc.result().numpy(), [1.0, r2], atol=1e-10)


# --------------------------------------------------------------------------- special arms, guards
def sparse_arm(sess, seed=0, arm="A2", shift=-3.0):
    folded = make_arm_weights(sess, seed, sess.cfg.arm(arm), save=False)
    for side in (folded.q, folded.k):
        side.b += shift
    store(sess, seed, arm, folded)
    return folded


def test_arm_without_dense_neurons_writes_nan_and_stays_idempotent(tmp_path):
    cfg = tiny_cfg(seeds=(0, 1))
    sess = make_session(tmp_path, "qwen", cfg=cfg)
    g = sess.adapter.geometry
    folded = sparse_arm(sess)
    stored = write_eval_npz(sess, 0, "A2", folded)
    assert stored["rate_q"][0].max() < 0.1 and stored["rate_k"][0].max() < 0.1
    summary = dc.run_decomposition(sess)
    assert summary == {"decomposed": [[0, "A2"]], "skipped": [], "missing_eval": [],
                       "missing_weights": [[0, "A2dense"], [1, "A2"], [1, "A2dense"]]}
    res = read_json(sess.paths.decompose_json(0, "A2"))
    npz = load_npz(sess.paths.decompose_npz(0, "A2"))
    assert all(res["blocks"][t]["n_dense"] == 0 for t in ("0.1", "0.2", "0.5"))
    assert res["blocks"]["0.2"]["q"]["n_dense_head"] == [0] * g.n_q_heads
    check_skips(res["skipped"], expected_skips(res, stored, npz, cfg))
    assert {"0.1", "0.2", "0.5", "neighbors", "blocks_logit"} <= set(res["skipped"])
    assert res["skipped"]["neighbors"] == res["skipped"]["blocks_logit"] == "no dense neuron at the primary threshold"
    assert not any(key.startswith("neighbors/") for key in res["skipped"])
    assert np.isnan(npz["kl_next_doc"][:, :, 1:]).all() and np.isnan(npz["kl_attn_vs_intact_doc_head"][:, :, 1:]).all()
    assert np.isfinite(npz["kl_next_doc"][:, :, 0]).all() and res["intact"]["kl_attn"] > 0
    assert res["layer"]["0.2"]["both"]["none"] == {"kl_next": "NaN", "kl_attn": "NaN", "kl_next_vs_intact": "NaN",
                                                   "kl_attn_vs_intact": "NaN"}
    assert np.isnan(npz["nb_kl_attn_doc_head"]).all() and np.isnan(npz["nb_kl_next_doc"]).all()
    assert np.isnan(npz["nb_credit_ratio_q"]).all() and (npz["nb_size_k"] == -1).all() and not npz["nb_mask_q"].any()
    assert np.isnan(npz["nb_target_ratio_q"]).all() and (npz["nb_n_zero_credit_k"] == -1).all()
    assert res["neighbors"]["block_credit"]["q"] == [0.0] * g.n_q_heads and res["neighbors"]["uncovered_share"] == "NaN"
    assert np.isnan(npz["kl_next_tok_none"]).all() and np.isfinite(npz["kl_next_tok_intact"]).all()
    assert np.isnan(npz["blk_cov_share"]).all() and np.isnan(npz["blk_r2_dist_full"]).all()
    assert res["neighbors"]["n_draws_fully_matched"] == 0 and not npz["nb_valid_head"].any()
    assert res["neighbors"]["layer"]["none"]["kl_attn_mean_over_draws"] == "NaN"
    assert res["fit"]["q"]["r2_in"]["lin"] == ["NaN"] * g.n_q_heads
    for r in (1, 2, 4, 8):  # the comparison stage still finds its arrays: zero maps of empty blocks
        assert npz[f"rrr_A_k_r{r}"].shape == (g.n_k_heads, r, g.d_model) and not npz[f"rrr_A_k_r{r}"].any()
        assert npz[f"rrr_V_q_r{r}"].shape == (g.n_q_heads, g.d_head, r) and not npz[f"rrr_V_q_r{r}"].any()
    assert not npz["mu_q"].any() and not npz["dense_mask_q"].any()

    # idempotent: nothing is recomputed or rewritten
    stamp = [os.stat(p).st_mtime_ns for p in (sess.paths.decompose_json(0, "A2"), sess.paths.decompose_npz(0, "A2"))]
    assert dc.decompose_arm(sess, 0, "A2") == res
    assert dc.run_decomposition(sess, seeds=[0], arms=["A2"]) == {"decomposed": [], "skipped": [[0, "A2"]],
                                                                 "missing_eval": [], "missing_weights": []}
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


def test_one_sided_block_skips_the_other_scope(tmp_path):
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
    assert res["skipped"]["0.2/k"] == "no dense neuron on the key side"
    assert res["skipped"]["neighbors_logits"] == "eval.neighbor_sets_logits is 0"
    assert npz["nb_kl_next_doc"].shape == (0, 3, 5) and npz["nb_kl_attn_doc_head"].shape == (1, 3, 5, 4)
    assert np.isnan(npz["kl_attn_doc_head"][0, 2, 1:]).all() and np.isnan(npz["kl_next_doc"][0, 2, 1:]).all()
    assert np.array_equal(npz["kl_attn_doc_head"][0, 0], npz["kl_attn_doc_head"][0, 1])  # both == query side
    assert np.array_equal(npz["kl_next_doc"][0, 0], npz["kl_next_doc"][0, 1])
    changed = npz["kl_attn_vs_intact_doc_head"][0, 0, 1].mean(0)
    assert changed[2] > 0 and (changed[[0, 1, 3]] == 0).all()
    # a single neuron's output has rank 1: r1 and the full-rank map coincide
    np.testing.assert_allclose(npz["kl_attn_doc_head"][0, 0, 3], npz["kl_attn_doc_head"][0, 0, 4], rtol=1e-4)
    assert res["blocks"]["0.2"]["k"]["n_dense"] == 0 and res["blocks"]["0.2"]["q"]["n_dense_head"] == [0, 0, 1, 0]


def test_block_below_the_primary_threshold_is_measured_but_feeds_nothing_primary(tmp_path):
    """One key neuron that is dense at 10 % but not at the primary 20 %: the damage of its block
    is measured for the 10 % threshold; everything tied to the primary threshold (the maps for
    the subspace comparison, fit quality, per-token arrays, neighbours, logit blocks) is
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
    assert [res["blocks"][t]["n_dense"] for t in ("0.1", "0.2", "0.5")] == [1, 0, 0]
    assert res["blocks"]["0.1"]["k"]["n_dense_head"] == [0, 1, 0, 0]
    check_skips(res["skipped"], expected_skips(res, stored, npz, cfg))
    assert {key: why for key, why in res["skipped"].items() if not key.startswith("credit/")} == {
        "0.1/q": "no dense neuron on the query side",
        "0.2": "no dense neuron at this threshold", "0.5": "no dense neuron at this threshold",
        "neighbors": "no dense neuron at the primary threshold",
        "blocks_logit": "no dense neuron at the primary threshold"}
    assert npz["dense_mask_k"][0].sum() == 1 and npz["dense_mask_k"][0, 1, 4] and not npz["dense_mask_k"][1:].any()

    # measured at 10 %: the key neuron removed by hand
    keep = torch.ones(g.n_k_heads, folded.k.n_neurons)
    keep[1, 4] = 0.0
    nat = measure.native_pass(sess.model, ad, ids)
    att0 = ad.attend(x, raw_side(folded.q, x), raw_side(folded.k, x))
    att = ad.attend(x, raw_side(folded.q, x), raw_side(folded.k, x, keep=keep))
    np.testing.assert_allclose(npz["kl_attn_doc_head"][0, 0, 1], kl_rows(nat["logp"], att["logp"]).mean(2),
                               rtol=2e-3, atol=1e-6)
    vs_intact = kl_rows(att0["logp"], att["logp"]).mean(2)  # [n_docs, Hq]
    np.testing.assert_allclose(npz["kl_attn_vs_intact_doc_head"][0, 0, 1], vs_intact, rtol=2e-3, atol=1e-9)
    assert vs_intact[:, 1].max() > 1e-6 and (npz["kl_attn_vs_intact_doc_head"][0, 0, 1][:, [0, 2, 3]] == 0).all()
    np.testing.assert_allclose(npz["kl_next_doc"][0, 0, 1],
                               kl_tokens(nat["logits"], hooked_logits(sess, ids, att["out"])).mean(1),
                               rtol=2e-3, atol=1e-8)
    assert np.array_equal(npz["kl_attn_doc_head"][0, 0], npz["kl_attn_doc_head"][0, 2])  # both == key side
    assert np.isnan(npz["kl_attn_doc_head"][0, 1, 1:]).all()  # nothing to replace on the query side
    assert np.isnan(npz["kl_attn_doc_head"][1:, :, 1:]).all() and np.isnan(npz["kl_next_doc"][1:, :, 1:]).all()
    assert as_float(res["layer"]["0.1"]["both"]["none"]["kl_attn_vs_intact"]) == pytest.approx(
        float(vs_intact.mean()), rel=2e-3)
    assert res["layer"]["0.2"]["both"]["none"]["kl_attn"] == "NaN"

    # nothing for the primary threshold
    assert not npz["rrr_A_k_r1"].any() and not npz["rrr_V_k_r1"].any() and not npz["mu_k"].any()
    assert np.isnan(npz["r2_in_k"]).all() and np.isnan(npz["r2_out_k"]).all()
    assert np.isnan(npz["kl_next_tok_none"]).all() and np.isnan(npz["kl_attn_tok_mean"]).all()
    assert np.isnan(npz["blk_cov_share"]).all() and np.isnan(npz["nb_kl_attn_doc_head"]).all()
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
    expect(ValueError, "rate_q has shape", rate_q=good["rate_q"][:, :, :-1])
    expect(ValueError, "credit_q_doc has shape", credit_q_doc=good["credit_q_doc"][:-1])
    expect(ValueError, "not a firing rate", rate_k=good["rate_k"] + 1.0)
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
    atomic_save_npz(sess.paths.xstats_npz, mean=xs["mean"] + 0.5, cov=xs["cov"], n=xs["n"])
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
    assert res["blocks"]["0.2"]["q"]["credit_head"][0] == "NaN"
    assert np.isnan(npz["nb_target_ratio_q"][0]) and npz["nb_target_ratio_k"][1] == 0.0
    assert not npz["nb_mask_q"][:, 0].any() and not npz["nb_mask_k"][:, 1].any()
    # neighbour layer numbers: no draw replaces every block, so none is reported
    nb = res["neighbors"]
    assert not npz["nb_fully_matched"].any() and nb["n_draws_fully_matched"] == 0
    for st in ("none", "mean", "r1"):
        assert set(nb["layer"][st]["kl_attn_draws"]) == {"NaN"} and set(nb["layer"][st]["kl_next_draws"]) == {"NaN"}
        assert nb["layer"][st]["kl_attn_mean_over_draws"] == "NaN"
    # the planted share: the block of key head 1 (never matched) and nothing from query head 0 (no credit)
    n_links = stored["n_links_doc_head"].sum()
    block_credit = {s: (stored[f"credit_{s}_doc"].astype(np.float64).sum(0) * npz[f"dense_mask_{s}"][0]).sum(1)
                    / n_links for s in SIDES}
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
    cfg = small_decompose_cfg()
    sess = make_session(tmp_path, "neox", cfg=cfg)
    shifted_arm(sess, cfg)
    json_path, npz_path = sess.paths.decompose_json(0, "A2"), sess.paths.decompose_npz(0, "A2")
    first = dc.decompose_arm(sess, 0, "A2")
    first_npz = load_npz(npz_path)
    assert first["npz_sha256"] == sha256_file(npz_path)

    draw = dc.draw_neighbor_sets
    monkeypatch.setattr(dc, "draw_neighbor_sets", lambda credit, dense, n, tol, seed, arm:
                        draw(credit, dense, n, tol, seed + 1, arm))  # another run: other neighbour sets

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


def precision_view():
    """Torch's process-wide float32 precision switches (cuBLAS TF32, cuDNN TF32, matmul
    precision; None where torch refuses to report the precision)."""
    try:
        precision = torch.get_float32_matmul_precision()
    except RuntimeError:
        precision = None
    return torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, precision


@pytest.fixture()
def precision_sandbox():
    """Puts torch's float32 precision settings back after a test that changes them: through
    torch's own snapshot where it has one, else by name."""
    snapshot = getattr(torch.backends, "_get_fp32_precision_state", None)
    state = snapshot() if snapshot is not None else precision_view()
    yield
    if snapshot is not None:
        torch.backends._set_fp32_precision_state(state)
    else:
        torch.set_float32_matmul_precision(state[2])
        torch.backends.cudnn.allow_tf32 = state[1]


@pytest.mark.parametrize("precision", ["highest", "high", "medium", "mixed"])
def test_measurement_mode_switches_tf32_off_and_restores_the_state(precision, precision_sandbox):
    if precision == "mixed":  # new and legacy API disagree: newer torch versions cannot name the precision
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = False
    else:
        torch.set_float32_matmul_precision(precision)
    torch.backends.cudnn.allow_tf32 = True
    before = precision_view()
    assert before[:2] == (precision in ("high", "medium"), True)
    if precision != "mixed":
        assert before[2] == precision
    with dc.measurement_mode():
        assert torch.backends.cuda.matmul.allow_tf32 is False and torch.backends.cudnn.allow_tf32 is False
        assert not torch.is_grad_enabled()
    assert precision_view() == before and torch.is_grad_enabled()
    with pytest.raises(KeyError):  # also when the measurement fails
        with dc.measurement_mode():
            raise KeyError("boom")
    assert precision_view() == before and torch.is_grad_enabled()
