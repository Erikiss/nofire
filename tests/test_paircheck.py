"""Pair-or-co-activation control: every record is recomputed here by explicit, unbatched
arithmetic on tiny models (both architectures), plus constructed neurons with a known verdict."""

from __future__ import annotations

import dataclasses
import inspect
import itertools
import math
import os
import re
import sys
import types

import numpy as np
import pytest
import torch

from conftest import make_arm_weights, make_session, tiny_cfg
from dauerfeuer import evaluate, measure
from dauerfeuer import paircheck as pc
from dauerfeuer.config import ConfigError, EvalCfg
from dauerfeuer.neurons import save_folded
from dauerfeuer.utils import as_float, atomic_save_npz, read_json, sha256_file, write_json

SIDES = ("q", "k")
ARMS = ("A1", "A2", "A2dense", "A4r2")  # cap / budget / budget with many dense neurons / dense path
N_LINKS, N_COPIES = 12, 3
LABELS = {"shared_context", "mechanism_candidate", "no_pair", "self_link", "key_silent"}


# --------------------------------------------------------------------------- helpers
def acts(side, x):
    """ReLU activations [..., H, M], written out (not via FoldedSide)."""
    return torch.relu(torch.einsum("...m,hnm->...hn", x, side.W) + side.b)


def raw_side(side, x):
    """Raw queries / keys [..., H, d]: neurons plus dense path."""
    out = torch.einsum("...hn,hnd->...hd", acts(side, x), side.dec)
    path = side.dense_path(x)
    return out if path is None else out + path


def store(sess, seed, arm, folded):
    save_folded(str(sess.paths.weights(seed, arm)), folded, {"arm": arm, "seed": str(seed)})


def write_rates(sess, seed, arm, folded):
    """An evaluation file holding the firing rates of every offset, computed directly."""
    rates = {}
    for s in SIDES:
        per_offset = []
        for off in sess.cfg.data.eval_offsets:
            x = sess.adapter.capture_x(sess.model, sess.pool.eval_windows(off))
            per_offset.append((acts(folded.side(s), x) > 0).double().mean((0, 1)).numpy())
        rates[s] = np.stack(per_offset).astype(np.float32)
    atomic_save_npz(sess.paths.eval_npz(seed, arm), rate_q=rates["q"], rate_k=rates["k"])
    return rates


def cpu_matmul_error():
    """Largest deviation of a float32 CPU matrix product from the float64 product: about 4e-5
    in IEEE float32 arithmetic, about 0.2 when oneDNN multiplies in bfloat16."""
    gen = torch.Generator().manual_seed(0)
    a, b = torch.randn(256, 256, generator=gen), torch.randn(256, 256, generator=gen)
    return float((a @ b - (a.double() @ b.double()).float()).abs().max())


def bf16_cpu():
    """Whether oneDNN has bfloat16 products on this CPU (torch's own report): only then does
    "medium" change a float32 CPU product, and only then can a test tell the precisions apart."""
    supported = getattr(torch.ops.mkldnn, "_is_mkldnn_bf16_supported", None)
    return supported is None or bool(supported())


def numbers(values):
    """JSON list (NaN stored as string), possibly nested -> float array."""
    return np.asarray([[as_float(v) for v in row] if isinstance(row, list) else as_float(row) for row in values],
                      dtype=np.float64)


def small_cfg(**eval_overrides):
    cfg = tiny_cfg(seeds=(0, 1))
    cfg.eval.paircheck_links, cfg.eval.paircheck_resamples = N_LINKS, N_COPIES
    for key, value in eval_overrides.items():
        setattr(cfg.eval, key, value)
    return cfg


def build(tmp_path, arch):
    """All four arms of seed 0 checked on one tiny model; the two budget arms have an evaluation
    file (true firing rates), the other two have none."""
    sess = make_session(tmp_path, arch, cfg=small_cfg())
    folded, rates = {}, {}
    gen = torch.Generator().manual_seed(5)
    for arm in ARMS:
        folded[arm] = make_arm_weights(sess, 0, sess.cfg.arm(arm), save=False)
        if arm == "A4r2":  # an untrained dense path is exactly zero: give it content
            for side in (folded[arm].q, folded[arm].k):
                side.dp_bias.copy_(0.5 * torch.randn(side.dp_bias.shape, generator=gen))
                side.dp_B.copy_(0.5 * torch.randn(side.dp_B.shape, generator=gen))
        store(sess, 0, arm, folded[arm])
    for arm in ("A2", "A2dense"):
        rates[arm] = write_rates(sess, 0, arm, folded[arm])
    summary = pc.run_paircheck(sess)
    res = {arm: pc.paircheck_arm(sess, 0, arm) for arm in ARMS}
    return types.SimpleNamespace(arch=arch, sess=sess, folded=folded, rates=rates, summary=summary, res=res,
                                 ids=sess.pool.eval_windows(0))


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    cache = {}

    def get(arch):
        if arch not in cache:
            cache[arch] = build(tmp_path_factory.mktemp(f"paircheck_{arch}"), arch)
        return cache[arch]

    return get


@pytest.fixture(params=["neox", "qwen"])
def run(request, runs):
    return runs(request.param)


def brute_force_link(sess, folded, x, head, t, s):
    """One link from first principles (float64): the pair matrix by its definition, and the
    centred logit / attention weight recomputed with single activations zeroed.

    ``x`` [T, m] is the layer input of the link's document.  Returns a dict of the quantities
    the module records (for the top pair of the matrix computed here)."""
    ad, g = sess.adapter, sess.adapter.geometry
    kh = g.q_to_k[head]
    zq, zk = acts(folded.q, x)[:, head].double(), acts(folded.k, x)[:, kh].double()  # [T, M]
    dec_q, dec_k = folded.q.dec[head].double(), folded.k.dec[kh].double()
    path_q, path_k = folded.q.dense_path(x), folded.k.dense_path(x)
    path_q = torch.zeros(len(x), g.d_head, dtype=torch.float64) if path_q is None else path_q[:, head].double()
    path_k = torch.zeros(len(x), g.d_head, dtype=torch.float64) if path_k is None else path_k[:, kh].double()
    q_raw, k_raw = zq @ dec_q + path_q, zk @ dec_k + path_k  # [T, d]
    q_den = ad.post("q", q_raw[t][None], pos=torch.tensor([t]))[1]  # [1, 1] | None: the forward pass's own
    k_den = [ad.post("k", k_raw[p][None], pos=torch.tensor([p]))[1] for p in range(t + 1)]

    def post_q(vectors):  # [N, d] query-side vectors at position t, fixed denominator
        return ad.post("q", vectors, denom=q_den, pos=torch.full((len(vectors),), t))[0]

    def post_k(vectors, p):  # [N, d] key-side vectors at position p, fixed denominator
        return ad.post("k", vectors, denom=k_den[p], pos=torch.full((len(vectors),), p))[0]

    q_neuron = post_q(zq[t][:, None] * dec_q)  # [Mq, d] write vector of every query neuron at t
    k_neuron = torch.stack([post_k(zk[p][:, None] * dec_k, p) for p in range(t + 1)])  # [t+1, Mk, d]
    k_centred = k_neuron[s] - k_neuron.mean(0)  # [Mk, d]
    C = g.scaling * q_neuron @ k_centred.T  # [Mq, Mk]
    a, b = np.unravel_index(int(C.argmax()), C.shape)

    def row(q_vec, k_at_s=None):
        """Scores of query t against the keys 0..t for a raw query and an optional raw key at s."""
        q_tilde = post_q(q_vec[None])[0]
        keys = torch.stack([post_k((k_at_s if (k_at_s is not None and p == s) else k_raw[p])[None], p)[0]
                            for p in range(t + 1)])
        return g.scaling * keys @ q_tilde

    def centred(scores):
        return float(scores[s] - scores.mean())

    def weight(scores):
        return float(torch.softmax(scores, 0)[s])

    base = row(q_raw[t])
    q_without_a = q_raw[t] - zq[t, a] * dec_q[a]
    k_without_b = k_raw[s] - zk[s, b] * dec_k[b]
    # the model's real arithmetic after silencing: the changed vector gets its own denominator
    q_real = ad.post("q", q_without_a[None], pos=torch.tensor([t]))[0][0]
    k_real = ad.post("k", k_without_b[None], pos=torch.tensor([s]))[0][0]
    keys = torch.stack([post_k(k_raw[p][None], p)[0] for p in range(t + 1)])
    real_q = g.scaling * keys @ q_real
    real_k = base.clone()
    real_k[s] = g.scaling * float(post_q(q_raw[t][None])[0] @ k_real)
    # predictions from the pair matrix (plus the pairing with a dense path, which C does not contain)
    kp = torch.stack([post_k(path_k[p][None], p)[0] for p in range(t + 1)])
    pred_q = -float(C[a].sum()) - g.scaling * float(q_neuron[a] @ (kp[s] - kp.mean(0)))
    q_all = q_neuron.sum(0) + post_q(path_q[t][None])[0]
    pred_k = -(1 - 1 / (t + 1)) * g.scaling * float(q_all @ k_neuron[s, b])
    return {"C": C, "a": int(a), "b": int(b), "c_top": float(C[a, b]),
            "c_top_share": float(C[a, b] / C.clamp_min(0).sum()) if float(C.max()) > 0 else float("nan"),
            "z_a": float(zq[t, a]), "z_b": float(zk[s, b]), "pred_q": pred_q, "pred_k": pred_k,
            "actual_q": centred(row(q_without_a)) - centred(base),
            "actual_k": centred(row(q_raw[t], k_without_b)) - centred(base),
            "w_before": weight(base), "w_after_q": weight(real_q), "w_after_k": weight(real_k)}


# --------------------------------------------------------------------------- files
def test_default_arms_and_run_summary(run):
    assert pc.default_arms(run.sess.cfg) == ["A1", "A2"]  # first cap arm without dense path, first budget arm
    roles = small_cfg()  # with design roles: the cap arm and the budget arm of the design, as preregistered
    roles.design.cap, roles.design.budget = "A1", "A2dense"
    assert pc.default_arms(roles) == ["A1", "A2dense"]
    roles.design.budget = None
    assert pc.default_arms(roles) == ["A1"]
    assert run.summary == {"checked": [[0, "A1"], [0, "A2"]], "skipped": [],
                           "missing_weights": [[1, "A1"], [1, "A2"]], "not_planned": [], "skipped_not_run": []}
    assert pc.run_paircheck(run.sess, seeds=[0], arms=["A2"]) == {"checked": [], "skipped": [[0, "A2"]],
                                                                 "missing_weights": [], "not_planned": [],
                                                                 "skipped_not_run": []}
    with pytest.raises(ValueError, match="unknown arms"):
        pc.run_paircheck(run.sess, arms=["nope"])


@pytest.mark.parametrize("arm", ARMS)
def test_records_have_the_documented_keys_and_equal_length(run, arm):
    res = run.res[arm]
    sess = run.sess
    assert res == read_json(sess.paths.paircheck_json(0, arm))
    assert set(res) == {"experiment", "config_sha256", "pool_sha256", "provenance", "weights_sha256",
                        "eval_npz_sha256", "code_sha256", "links_sha256", "seed", "arm", "n_docs", "seq_len",
                        "n_strong_links", "n_links", "n_no_pair", "n_self_link", "n_key_silent", "n_resamples",
                        "primary_tau", "shared_context_min", "rate_guard_max_abs_diff", "links_from", "links",
                        "summary", "skipped", "timing_s"}
    assert res["weights_sha256"] == sha256_file(sess.paths.weights(0, arm))
    # the links are those of the evaluation's strong-link list (no baselines here: a native pass)
    assert res["links_from"] == "native_pass" and not sess.paths.baselines_json.exists()
    listed = evaluate.strong_link_list(sess)
    assert listed[1] == "native_pass" and res["links_sha256"] == evaluate.links_sha256(listed[0])
    assert res["n_strong_links"] == len(listed[0]["link_doc"])
    modules = {"dauerfeuer.paircheck", "dauerfeuer.credit", "dauerfeuer.decompose", "dauerfeuer.evaluate",
               "dauerfeuer.measure", "dauerfeuer.neurons", "dauerfeuer.precision", "dauerfeuer.adapters.base",
               type(sess.adapter).__module__}
    assert set(res["code_sha256"]) == modules
    for name, digest in res["code_sha256"].items():
        assert digest == sha256_file(inspect.getsourcefile(sys.modules[name])), name
    assert (res["seed"], res["arm"], res["n_links"], res["n_resamples"]) == (0, arm, N_LINKS, N_COPIES)
    assert res["n_strong_links"] > N_LINKS and res["primary_tau"] == 0.2 and res["shared_context_min"] == 0.5
    per_link = ("doc", "head", "key_head", "t", "s", "w_native", "a", "b", "c_top", "c_top_share", "rate_a",
                "rate_b", "a_dense", "b_dense", "z_a", "z_b", "pred_q", "actual_q", "rel_err_q", "pred_k",
                "actual_k", "rel_err_k", "w_before", "w_after_q", "w_after_k", "w_repl", "key_token", "query_token",
                "both_fire_keysub", "a_fire_keysub", "b_fire_keysub", "both_fire_querysub", "a_fire_querysub",
                "b_fire_querysub", "w_native_keysub", "w_repl_keysub", "w_native_querysub", "w_repl_querysub",
                "chance", "chance_given_query", "label")
    per_copy = ("keysub_tokens", "querysub_tokens", "a_fires_keysub", "b_fires_keysub", "a_fires_querysub",
                "b_fires_querysub", "w_native_keysub_copies", "w_repl_keysub_copies", "w_native_querysub_copies",
                "w_repl_querysub_copies")
    assert set(res["links"]) == set(per_link) | set(per_copy)
    for key in per_link:
        assert len(res["links"][key]) == N_LINKS, key
    for key in per_copy:
        assert np.asarray(res["links"][key]).shape == (N_LINKS, N_COPIES), key
    labels = res["links"]["label"]
    assert set(labels) <= LABELS
    assert res["n_no_pair"] == labels.count("no_pair") and res["n_self_link"] == labels.count("self_link")
    assert res["n_key_silent"] == labels.count("key_silent")
    summary = res["summary"]
    assert set(summary) == {"n_classified", "frac_shared_context", "mean_chance", "mean_chance_given_query",
                            "n_links_per_head", "n_classified_per_head", "by_class", "by_density", "known_answer",
                            "attention"}
    assert set(summary["by_class"]) == {"dense_dense", "dense_sparse", "sparse_sparse"}
    assert set(summary["by_density"]) == {"dense_dense", "dense_sparse", "sparse_dense", "sparse_sparse"}
    cells = [*summary["by_class"].values(), *summary["by_density"].values()]
    assert all(set(cell) == {"n_links", "frac_shared_context", "mean_chance", "mean_chance_given_query"}
               for cell in cells)
    H = sess.adapter.geometry.n_q_heads
    for key in ("n_links_per_head", "n_classified_per_head"):
        assert len(summary[key]) == H and all(isinstance(v, int) and v >= 0 for v in summary[key]), key
    assert set(summary["known_answer"]) == {"median_rel_err_q", "median_rel_err_k", "max_rel_err_q", "max_rel_err_k",
                                            "n_checked_q", "n_checked_k", "rtol", "passed"}
    assert summary["known_answer"]["passed"] is True and summary["known_answer"]["rtol"] == 1e-4
    has_rates = arm in run.rates
    assert (res["eval_npz_sha256"] is not None) == has_rates
    assert res["skipped"] == ({} if has_rates else {"rates": res["skipped"].get("rates")})
    if has_rates:
        assert res["rate_guard_max_abs_diff"] <= 1e-3
    else:  # nothing known about rates: NaN and -1, never a made-up "sparse"
        assert res["rate_guard_max_abs_diff"] == "NaN" and "no evaluation file" in res["skipped"]["rates"]
        assert set(res["links"]["rate_a"]) == {"NaN"} and set(res["links"]["a_dense"]) == {-1}
        assert set(res["links"]["chance"]) == {"NaN"} and summary["mean_chance"] == "NaN"
        assert set(res["links"]["chance_given_query"]) == {"NaN"} and summary["mean_chance_given_query"] == "NaN"
        assert all(cell["n_links"] == -1 and cell["mean_chance"] == "NaN" and cell["mean_chance_given_query"] == "NaN"
                   for cell in cells)


def test_sampled_links_are_strong_links_of_the_native_model(run):
    sess, cfg = run.sess, run.sess.cfg
    nat = measure.native_pass(sess.model, sess.adapter, run.ids)
    strong = measure.strong_links(nat["logp"], cfg.eval.link_min_weight, cfg.eval.link_min_query_pos,
                                  cfg.eval.link_exclude_key0)
    strong_set = {tuple(row) for row in strong.tolist()}
    links = run.res["A1"]["links"]
    sampled = list(zip(links["doc"], links["head"], links["t"], links["s"]))
    assert run.res["A1"]["n_strong_links"] == len(strong_set)
    assert len(set(sampled)) == N_LINKS and set(sampled) <= strong_set  # without replacement, all strong
    assert min(links["t"]) >= cfg.eval.link_min_query_pos and min(links["s"]) >= 1
    assert all(s <= t for s, t in zip(links["s"], links["t"]))
    want = [float(nat["logp"][d, h, t, s].double().exp()) for d, h, t, s in sampled]
    np.testing.assert_allclose(links["w_native"], want, rtol=1e-4)
    assert min(links["w_native"]) >= cfg.eval.link_min_weight * (1 - 1e-5)
    g = sess.adapter.geometry
    assert links["key_head"] == [g.q_to_k[h] for h in links["head"]]
    assert links["key_token"] == [int(run.ids[d, s]) for d, s in zip(links["doc"], links["s"])]
    assert links["query_token"] == [int(run.ids[d, t]) for d, t in zip(links["doc"], links["t"])]
    # the generator is seeded by the seed alone: every arm of a seed looks at the same links and copies
    for arm in ARMS[1:]:
        other = run.res[arm]["links"]
        for key in ("doc", "head", "t", "s", "keysub_tokens", "querysub_tokens"):
            assert other[key] == links[key], (arm, key)


# --------------------------------------------------------------------------- known answers
@pytest.mark.parametrize("arm", ARMS)
def test_known_answer_errors_are_tiny(run, arm):
    """Spec: predicted and recomputed change of the centred logit agree to < 1e-4 relative."""
    res = run.res[arm]
    links, known = res["links"], res["summary"]["known_answer"]
    for side in SIDES:
        err, pred, actual = (numbers(links[f"{k}_{side}"]) for k in ("rel_err", "pred", "actual"))
        ok = ~np.isnan(err)
        assert ok.sum() >= N_LINKS // 2 and known[f"n_checked_{side}"] == int(ok.sum())
        assert err[ok].max() < 1e-4
        np.testing.assert_allclose(err[ok], np.abs(actual[ok] - pred[ok]) / np.abs(pred[ok]), rtol=1e-9, atol=1e-300)
        assert as_float(known[f"max_rel_err_{side}"]) == pytest.approx(err[ok].max(), rel=1e-12)
        assert as_float(known[f"median_rel_err_{side}"]) == pytest.approx(np.median(err[ok]), rel=1e-12)
        assert np.abs(pred[ok]).max() > 1e-2  # the changes that are predicted are not all tiny
        # no error (NaN) only where nothing is silenced: predicted change exactly 0, recomputed change 0
        silent = ~ok & np.isfinite(pred)
        assert (pred[silent] == 0).all() and (np.abs(actual[silent]) < 1e-12).all()
        if side == "k":
            assert np.array_equal(silent, numbers(links["z_b"]) == 0)
        else:
            assert not silent.any()  # the query neuron of a pair with positive credit is active
    # both sides of the comparison against first principles (pair matrix by its definition, scores
    # recomputed with single activations zeroed), for the first three links with a pair
    sess, folded = run.sess, run.folded[arm]
    x_all = sess.adapter.capture_x(sess.model, run.ids)
    paired = [i for i in range(N_LINKS) if links["label"][i] != "no_pair"][:3]
    assert len(paired) == 3
    for i in paired:
        d, h, t, s = (links[k][i] for k in ("doc", "head", "t", "s"))
        bf = brute_force_link(sess, folded, x_all[d], h, t, s)
        for key in ("pred_q", "actual_q", "pred_k", "actual_k"):
            assert as_float(links[key][i]) == pytest.approx(bf[key], rel=2e-3, abs=1e-6), (i, key)


@pytest.mark.parametrize("arm", ["A1", "A2dense", "A4r2"])
def test_top_pair_and_silencing_match_a_brute_force_computation(run, arm):
    sess, folded, links = run.sess, run.folded[arm], run.res[arm]["links"]
    ad = sess.adapter
    x_all = ad.capture_x(sess.model, run.ids)
    logp_repl = ad.attend(x_all, raw_side(folded.q, x_all), raw_side(folded.k, x_all))["logp"]
    if arm == "A4r2":
        assert folded.q.dense_path(x_all).abs().max() > 0.1 and folded.k.dense_path(x_all).abs().max() > 0.1
    n_pairs = 0
    for i in range(N_LINKS):
        d, h, t, s = (links[k][i] for k in ("doc", "head", "t", "s"))
        bf = brute_force_link(sess, folded, x_all[d], h, t, s)
        assert as_float(links["w_repl"][i]) == pytest.approx(float(logp_repl[d, h, t, s].double().exp()), rel=1e-4)
        assert as_float(links["w_before"][i]) == pytest.approx(bf["w_before"], rel=1e-4, abs=1e-9)
        assert as_float(links["w_before"][i]) == pytest.approx(as_float(links["w_repl"][i]), abs=1e-4)
        if links["label"][i] == "no_pair":
            assert float(bf["C"].max()) <= 0 and (links["a"][i], links["b"][i]) == (-1, -1)
            assert as_float(links["c_top"][i]) <= 0
            for key in ("c_top_share", "z_a", "z_b", "pred_q", "actual_q", "pred_k", "actual_k", "w_after_q",
                        "w_after_k", "both_fire_keysub", "b_fire_keysub", "a_fire_querysub"):
                assert links[key][i] == "NaN", key
            continue
        n_pairs += 1
        # the stored pair is the largest entry of the matrix computed here
        assert float(bf["C"][links["a"][i], links["b"][i]]) >= float(bf["C"].max()) * (1 - 1e-4)
        assert (links["a"][i], links["b"][i]) == (bf["a"], bf["b"])
        for key in ("c_top", "c_top_share", "z_a", "z_b", "pred_q", "actual_q", "pred_k", "actual_k", "w_after_q",
                    "w_after_k"):
            assert as_float(links[key][i]) == pytest.approx(bf[key], rel=2e-3, abs=1e-6), (i, key)
        assert bf["z_a"] > 0  # a pair with positive credit has an active query neuron
        # links without a verdict: the key position is the query position, or the top key neuron is silent there
        silent = as_float(links["z_b"][i]) == 0
        assert not silent or bf["z_b"] < 1e-6  # silent here too (up to float32 noise at the threshold)
        want = "self_link" if s == t else "key_silent" if silent else None
        if want is not None:
            assert links["label"][i] == want, i
        else:
            assert links["label"][i] in ("shared_context", "mechanism_candidate"), i
    assert n_pairs >= N_LINKS // 2
    res = run.res[arm]
    assert res["n_links"] - res["n_no_pair"] == n_pairs
    assert res["summary"]["n_classified"] + res["n_key_silent"] + res["n_self_link"] == n_pairs


def test_relative_error_does_not_hide_an_unexplained_change():
    pred = np.array([-2.0, 0.0, 0.0, np.nan, 1.0])
    actual = np.array([-2.0002, 1e-15, 0.3, np.nan, 1.0])
    err = pc._relative_error(pred, actual)
    assert err[0] == pytest.approx(1e-4) and err[4] == 0.0
    assert np.isnan(err[1])  # nothing predicted, nothing happened (up to rounding)
    assert np.isinf(err[2])  # nothing predicted, but the logit moved: flagged, not dropped
    assert np.isnan(err[3])  # link without a pair


def test_known_answer_check_fails_when_the_arithmetic_is_off(tmp_path, monkeypatch):
    """The control can fail: a pair matrix that is off by 1 % is caught, recorded and not hidden."""
    sess = make_session(tmp_path, "qwen", cfg=small_cfg())
    make_arm_weights(sess, 0, sess.cfg.arm("A1"))
    exact = pc.credit.link_pair_matrix
    monkeypatch.setattr(pc.credit, "link_pair_matrix", lambda *args, **kwargs: 1.01 * exact(*args, **kwargs))
    res = pc.paircheck_arm(sess, 0, "A1")
    known = res["summary"]["known_answer"]
    assert known["passed"] is False
    assert as_float(known["max_rel_err_q"]) == pytest.approx(0.01 / 1.01, rel=1e-6)  # |x - 1.01 x| / |1.01 x|
    assert as_float(known["max_rel_err_k"]) < 1e-4  # the key-side prediction does not use the matrix
    monkeypatch.undo()
    assert pc.paircheck_arm(sess, 0, "A1", force=True)["summary"]["known_answer"]["passed"] is True


# --------------------------------------------------------------------------- same context without the trigger
@pytest.mark.parametrize("arm", ["A2dense", "A4r2"])
def test_counterfactual_copies_match_a_direct_computation(run, arm):
    """Every copy is rebuilt from the stored substitute token and run on its own."""
    sess, folded, links = run.sess, run.folded[arm], run.res[arm]["links"]
    ad, g = sess.adapter, sess.adapter.geometry
    vocab = set(np.unique(sess.pool.eval_docs).tolist())
    for i in range(N_LINKS):
        d, h, t, s, a, b = (links[k][i] for k in ("doc", "head", "t", "s", "a", "b"))
        kh = g.q_to_k[h]
        for cond, position, original in (("keysub", s, links["key_token"][i]),
                                         ("querysub", t, links["query_token"][i])):
            tokens = links[f"{cond}_tokens"][i]
            assert original not in tokens and set(tokens) <= vocab  # never the original token
            ids = run.ids[d][None].repeat(N_COPIES, 1)
            ids[:, position] = torch.tensor(tokens)
            assert ((ids != run.ids[d][None]).sum(1) == 1).all()  # exactly one position differs
            nat = measure.native_pass(sess.model, ad, ids)
            x = nat["x"]
            # the replaced token changes the layer input at its own position and leaves every earlier one alone
            x_doc = ad.capture_x(sess.model, run.ids[d][None])
            np.testing.assert_allclose(x[:, :position], x_doc[:, :position].expand(N_COPIES, -1, -1), rtol=0,
                                       atol=1e-5)
            assert ((x[:, position] - x_doc[:, position]).abs().amax(1) > 1e-3).all()
            logp = ad.attend(x, raw_side(folded.q, x), raw_side(folded.k, x))["logp"]
            np.testing.assert_allclose(numbers(links[f"w_native_{cond}_copies"][i]),
                                       nat["logp"][:, h, t, s].double().exp(), rtol=1e-3, atol=1e-7)
            np.testing.assert_allclose(numbers(links[f"w_repl_{cond}_copies"][i]),
                                       logp[:, h, t, s].double().exp(), rtol=1e-3, atol=1e-7)
            assert as_float(links[f"w_native_{cond}"][i]) == pytest.approx(
                numbers(links[f"w_native_{cond}_copies"][i]).mean(), rel=1e-9)
            assert as_float(links[f"w_repl_{cond}"][i]) == pytest.approx(
                numbers(links[f"w_repl_{cond}_copies"][i]).mean(), rel=1e-9)
            if links["label"][i] == "no_pair":
                assert links[f"a_fires_{cond}"][i] == [False] * N_COPIES == links[f"b_fires_{cond}"][i]
                continue
            pre_a = (x[:, t] @ folded.q.W[h, a] + folded.q.b[h, a]).numpy()
            pre_b = (x[:, s] @ folded.k.W[kh, b] + folded.k.b[kh, b]).numpy()
            fires_a, fires_b = np.asarray(links[f"a_fires_{cond}"][i]), np.asarray(links[f"b_fires_{cond}"][i])
            clear_a, clear_b = np.abs(pre_a) > 1e-4, np.abs(pre_b) > 1e-4  # not within float32 noise of 0
            assert np.array_equal(fires_a[clear_a], pre_a[clear_a] > 0)
            assert np.array_equal(fires_b[clear_b], pre_b[clear_b] > 0)
            assert as_float(links[f"a_fire_{cond}"][i]) == pytest.approx(fires_a.mean())
            assert as_float(links[f"b_fire_{cond}"][i]) == pytest.approx(fires_b.mean())
            assert as_float(links[f"both_fire_{cond}"][i]) == pytest.approx((fires_a & fires_b).mean())
    # replacing the query token cannot change what the key neuron sees at an earlier position
    earlier = [i for i in range(N_LINKS) if links["s"][i] < links["t"][i] and links["label"][i] != "no_pair"]
    assert earlier
    for i in earlier:
        assert links["b_fires_querysub"][i] == [as_float(links["z_b"][i]) > 0] * N_COPIES


@pytest.mark.parametrize("arm", ARMS)
def test_labels_and_summaries_follow_from_the_records(run, arm):
    """Labels from a direct computation -- the firing of ``a`` at ``t`` and of ``b`` at ``s`` in
    the copies with the key token replaced (their layer inputs computed here, one link at a
    time), ``s == t`` and the activation of ``b`` at ``s`` -- and the summaries from the labels."""
    sess, folded, res = run.sess, run.folded[arm], run.res[arm]
    ad, g = sess.adapter, sess.adapter.geometry
    links, summary = res["links"], res["summary"]
    label = np.asarray(links["label"])
    paired = label != "no_pair"
    assert np.array_equal(paired, numbers(links["c_top"]) > 0)
    x_docs = ad.capture_x(sess.model, run.ids)
    want = np.full(N_LINKS, "no_pair", dtype=object)
    both = np.full(N_LINKS, np.nan)
    for i in np.flatnonzero(paired):
        d, h, t, s, a, b = (links[k][i] for k in ("doc", "head", "t", "s", "a", "b"))
        kh = g.q_to_k[h]
        ids = run.ids[d][None].repeat(N_COPIES, 1)
        ids[:, s] = torch.tensor(links["keysub_tokens"][i])
        x = ad.capture_x(sess.model, ids)
        pre_a = (x[:, t] @ folded.q.W[h, a] + folded.q.b[h, a]).numpy()
        pre_b = (x[:, s] @ folded.k.W[kh, b] + folded.k.b[kh, b]).numpy()
        # within float32 noise of the threshold the sign is not a known answer: take the stored flag there
        fires_a = np.where(np.abs(pre_a) > 1e-4, pre_a > 0, np.asarray(links["a_fires_keysub"][i]))
        fires_b = np.where(np.abs(pre_b) > 1e-4, pre_b > 0, np.asarray(links["b_fires_keysub"][i]))
        both[i] = (fires_a & fires_b).mean()
        pre_at_s = float(x_docs[d, s] @ folded.k.W[kh, b] + folded.k.b[kh, b])
        silent = pre_at_s <= 0 if abs(pre_at_s) > 1e-4 else as_float(links["z_b"][i]) == 0
        want[i] = ("self_link" if s == t else "key_silent" if silent
                   else "shared_context" if both[i] >= 0.5 else "mechanism_candidate")
    np.testing.assert_allclose(numbers(links["both_fire_keysub"]), both, equal_nan=True)
    assert label.tolist() == want.tolist()
    classified = np.isin(label, ["shared_context", "mechanism_candidate"])
    shared = label == "shared_context"
    assert summary["n_classified"] == int(classified.sum())
    head = np.asarray(links["head"])
    assert summary["n_links_per_head"] == [int((head == h).sum()) for h in range(g.n_q_heads)]
    assert summary["n_classified_per_head"] == [int((classified & (head == h)).sum()) for h in range(g.n_q_heads)]
    assert sum(summary["n_links_per_head"]) == N_LINKS and sum(summary["n_classified_per_head"]) == classified.sum()
    assert (res["n_no_pair"], res["n_self_link"], res["n_key_silent"]) == (
        int((~paired).sum()), int((label == "self_link").sum()), int((label == "key_silent").sum()))
    if classified.any():
        assert as_float(summary["frac_shared_context"]) == pytest.approx(shared[classified].mean())
    else:
        assert summary["frac_shared_context"] == "NaN"
    a_dense, b_dense = np.asarray(links["a_dense"]), np.asarray(links["b_dense"])
    if arm in run.rates:
        rate = run.rates[arm]
        for i in np.flatnonzero(paired):
            ra = float(rate["q"][0, links["head"][i], links["a"][i]])
            rb = float(rate["k"][0, links["key_head"][i], links["b"][i]])
            assert as_float(links["rate_a"][i]) == pytest.approx(ra)
            assert as_float(links["rate_b"][i]) == pytest.approx(rb)
            assert (a_dense[i], b_dense[i]) == (int(ra >= 0.2), int(rb >= 0.2))
        assert (a_dense[~paired] == -1).all() and all(links["rate_a"][i] == "NaN" for i in np.flatnonzero(~paired))
        # chance under independence by enumeration of the 2^R outcomes of "both fire" in the copies
        chance = np.full(N_LINKS, np.nan)
        for i in np.flatnonzero(paired):
            p = as_float(links["rate_a"][i]) * as_float(links["rate_b"][i])
            chance[i] = sum(np.prod([p if hit else 1 - p for hit in outcome])
                            for outcome in itertools.product((True, False), repeat=N_COPIES)
                            if sum(outcome) >= N_COPIES / 2)
        np.testing.assert_allclose(numbers(links["chance"]), chance, rtol=1e-12, equal_nan=True)
        assert as_float(summary["mean_chance"]) == pytest.approx(chance[classified].mean(), rel=1e-12)
        # given the query side: the copies with the key token replaced in which a fires, counted from the
        # stored flags; the key neuron fires in each of them with its rate (enumeration of its 2^n_a outcomes)
        given = np.full(N_LINKS, np.nan)
        for i in np.flatnonzero(paired):
            n_a, rb = int(np.sum(links["a_fires_keysub"][i])), as_float(links["rate_b"][i])
            given[i] = sum(np.prod([rb if hit else 1 - rb for hit in outcome])
                           for outcome in itertools.product((True, False), repeat=n_a)
                           if sum(outcome) >= N_COPIES / 2)
        np.testing.assert_allclose(numbers(links["chance_given_query"]), given, rtol=1e-12, atol=1e-300,
                                   equal_nan=True)
        assert as_float(summary["mean_chance_given_query"]) == pytest.approx(given[classified].mean(), rel=1e-12)
        n_dense = a_dense + b_dense
        total = 0
        for name, count in (("dense_dense", 2), ("dense_sparse", 1), ("sparse_sparse", 0)):
            cell = classified & (n_dense == count)
            entry = summary["by_class"][name]
            assert entry["n_links"] == int(cell.sum())
            total += entry["n_links"]
            if cell.any():
                assert as_float(entry["frac_shared_context"]) == pytest.approx(shared[cell].mean())
                assert as_float(entry["mean_chance"]) == pytest.approx(chance[cell].mean(), rel=1e-12)
                assert as_float(entry["mean_chance_given_query"]) == pytest.approx(given[cell].mean(), rel=1e-12)
            else:
                assert entry["frac_shared_context"] == "NaN" and entry["mean_chance"] == "NaN"
                assert entry["mean_chance_given_query"] == "NaN"
        assert total == int(classified.sum())  # the class split adds up
        by = summary["by_density"]
        assert summary["by_class"]["dense_sparse"]["n_links"] == by["dense_sparse"]["n_links"] + by["sparse_dense"]["n_links"]
        total = 0
        for name_a, flag_a in (("dense", 1), ("sparse", 0)):
            for name_b, flag_b in (("dense", 1), ("sparse", 0)):
                cell = classified & (a_dense == flag_a) & (b_dense == flag_b)  # links with a verdict only
                entry = summary["by_density"][f"{name_a}_{name_b}"]
                assert entry["n_links"] == int(cell.sum())
                total += entry["n_links"]
                if cell.any():
                    assert as_float(entry["frac_shared_context"]) == pytest.approx(shared[cell].mean())
                    assert as_float(entry["mean_chance"]) == pytest.approx(chance[cell].mean(), rel=1e-12)
                    assert as_float(entry["mean_chance_given_query"]) == pytest.approx(given[cell].mean(),
                                                                                       rel=1e-12)
                else:
                    assert entry["frac_shared_context"] == "NaN" and entry["mean_chance_given_query"] == "NaN"
        assert total == int(classified.sum())
    attention = summary["attention"]
    for key in ("w_before", "w_native", "w_native_keysub", "w_repl_keysub", "w_native_querysub", "w_repl_querysub"):
        assert as_float(attention[key]) == pytest.approx(numbers(links[key]).mean(), rel=1e-9)
    for key in ("w_after_q", "w_after_k"):
        assert as_float(attention[key]) == pytest.approx(np.nanmean(numbers(links[key])), rel=1e-9)


def test_density_split_sees_dense_and_sparse_pairs(runs):
    """The fixtures really exercise the split: the ica_identity arm has dense top pairs, the
    untrained budget arm sparse and mixed ones."""
    res = runs("neox").res
    dense, sparse = res["A2dense"]["summary"]["by_density"], res["A2"]["summary"]["by_density"]
    assert dense["dense_dense"]["n_links"] > 0 and sparse["sparse_sparse"]["n_links"] > 0
    assert sparse["dense_sparse"]["n_links"] + sparse["sparse_dense"]["n_links"] > 0
    classes = {arm: res[arm]["summary"]["by_class"] for arm in ("A2", "A2dense")}
    assert classes["A2dense"]["dense_dense"]["n_links"] > 0 and classes["A2"]["sparse_sparse"]["n_links"] > 0
    assert classes["A2"]["dense_sparse"]["n_links"] > 0
    # dense neurons fire together often by their rates alone: the chance value says so
    assert (as_float(classes["A2dense"]["dense_dense"]["mean_chance"])
            > as_float(classes["A2"]["sparse_sparse"]["mean_chance"]))
    # links whose top key neuron is silent at the key position exist, and are kept out of the verdicts
    assert res["A2"]["n_key_silent"] > 0 and res["A2"]["summary"]["n_classified"] > 0


# --------------------------------------------------------------------------- constructed neurons
@pytest.mark.parametrize("arch", ["neox", "qwen"])
def test_always_firing_key_neuron_is_shared_context(tmp_path, arch):
    """A key neuron with a large positive bias fires on every token, whatever stands at the key
    position: whenever it is the top key neuron, the pair is shared context."""
    sess = make_session(tmp_path, arch, cfg=small_cfg(paircheck_links=24, paircheck_resamples=4))
    folded = make_arm_weights(sess, 0, sess.cfg.arm("A1"), save=False)
    folded.q.b += 50.0  # every query neuron fires everywhere
    folded.k.b[:, 0] += 50.0  # key neuron 0 of every head fires everywhere
    folded.k.dec[:, 0] *= 0.2
    store(sess, 0, "A1", folded)
    rates = write_rates(sess, 0, "A1", folded)
    assert (rates["q"][0] == 1).all() and (rates["k"][0][:, 0] == 1).all()
    res = pc.paircheck_arm(sess, 0, "A1")
    links = res["links"]
    top = [i for i in range(res["n_links"]) if links["b"][i] == 0]
    assert len(top) >= res["n_links"] // 2  # the construction works: it usually is the top key neuron
    for i in top:
        assert links["b_fires_keysub"][i] == [True] * 4 and links["a_fires_keysub"][i] == [True] * 4
        assert links["both_fire_keysub"][i] == 1.0 and as_float(links["z_b"][i]) > 40
        # both fire on every token: under independence they fire together in every copy as well
        assert links["chance"][i] == 1.0 and (links["a_dense"][i], links["b_dense"][i]) == (1, 1)
        # a link from a position to itself has no "same context without the trigger": no verdict
        assert links["label"][i] == ("self_link" if links["s"][i] == links["t"][i] else "shared_context")
    n_shared = sum(links["s"][i] != links["t"][i] for i in top)
    assert n_shared > 0 and as_float(res["summary"]["frac_shared_context"]) >= n_shared / res["summary"]["n_classified"]
    assert as_float(res["summary"]["known_answer"]["max_rel_err_q"]) < 1e-4
    assert as_float(res["summary"]["known_answer"]["max_rel_err_k"]) < 1e-4


@pytest.mark.parametrize("arch", ["neox", "qwen"])
def test_trigger_specific_key_neuron_is_a_mechanism_candidate(tmp_path, arch):
    """A key neuron built to fire on the layer input of ONE key position (and on none of the
    copies with another token there), with a decoder pointing at the query: it is the top key
    neuron of that link, stops firing without its trigger, and the pair is a candidate."""
    sess = make_session(tmp_path, arch, cfg=small_cfg())
    ad, g = sess.adapter, sess.adapter.geometry
    folded = make_arm_weights(sess, 0, sess.cfg.arm("A1"))
    base = pc.paircheck_arm(sess, 0, "A1")["links"]
    ids_all = sess.pool.eval_windows(0)
    done = 0
    for i in range(N_LINKS):
        d, h, t, s = (base[k][i] for k in ("doc", "head", "t", "s"))
        if s == t:
            continue  # a link from a position to itself gets no verdict (self_link)
        kh = g.q_to_k[h]
        copies = ids_all[d][None].repeat(N_COPIES, 1)
        copies[:, s] = torch.tensor(base["keysub_tokens"][i])
        x_doc = ad.capture_x(sess.model, ids_all[d][None])[0]  # [T, m]
        x_copies = ad.capture_x(sess.model, copies)[:, s]  # [R, m]: the key position without its token
        w = x_doc[s] - x_copies.mean(0)
        w = w / w.norm()
        gap = float(w @ x_doc[s] - (x_copies @ w).max())
        if gap < 0.2 * float((x_doc[s] - x_copies.mean(0)).norm()):
            continue  # this key position is not separable enough from its copies; try the next link
        theta = float(w @ x_doc[s]) - gap / 2
        # decoder: the raw key whose post-processed image at position s is the strongest query write vector
        zq = acts(folded.q, x_doc)[t, h].double()
        q_raw = zq @ folded.q.dec[h].double()
        q_den = ad.post("q", q_raw[None], pos=torch.tensor([t]))[1]
        q_vec = ad.post("q", zq[:, None] * folded.q.dec[h].double(), denom=q_den,
                        pos=torch.full((len(zq),), t))[0]
        target = q_vec[q_vec.norm(dim=1).argmax()]
        basis = ad.post("k", torch.eye(g.d_head, dtype=torch.float64),
                        denom=torch.ones(g.d_head, 1, dtype=torch.float64), pos=torch.full((g.d_head,), s))[0]
        dec = torch.linalg.solve(basis.T, target)  # dec @ basis == target
        modified = make_arm_weights(sess, 0, sess.cfg.arm("A1"), save=False)
        modified.k.W[kh, 0] = (2.0 / gap) * w  # activation 1 at the trigger, 0 at every copy
        modified.k.b[kh, 0] = -(2.0 / gap) * theta
        modified.k.dec[kh, 0] = (20.0 * modified.k.dec[kh].norm(dim=1).median() * dec / dec.norm()).float()
        store(sess, 0, "A1", modified)
        rates = write_rates(sess, 0, "A1", modified)
        res = pc.paircheck_arm(sess, 0, "A1", force=True)
        links = res["links"]
        assert links["keysub_tokens"] == base["keysub_tokens"] and links["t"] == base["t"]  # same links, same copies
        assert links["b"][i] == 0 and as_float(links["z_b"][i]) == pytest.approx(1.0, abs=1e-3)
        assert links["b_fires_keysub"][i] == [False] * N_COPIES and links["both_fire_keysub"][i] == 0.0
        assert links["label"][i] == "mechanism_candidate"
        # a key neuron that fires on a few tokens of the documents: both neurons of the pair firing
        # together in half of the copies is next to impossible under independence
        rate_b = float(rates["k"][0][kh, 0])
        assert 0 < rate_b < 0.1 and links["b_dense"][i] == 0 and as_float(links["rate_b"][i]) == pytest.approx(rate_b)
        p = as_float(links["rate_a"][i]) * rate_b
        expected = sum(math.comb(N_COPIES, k) * p ** k * (1 - p) ** (N_COPIES - k)
                       for k in range(math.ceil(N_COPIES / 2), N_COPIES + 1))
        assert as_float(links["chance"][i]) == pytest.approx(expected, rel=1e-9) and expected < 0.03
        # silencing it at s takes attention away from s (the pair carries the link in this arm)
        assert as_float(links["pred_k"][i]) < 0 and as_float(links["w_after_k"][i]) < as_float(links["w_before"][i])
        assert as_float(links["rel_err_k"][i]) < 1e-4 and as_float(links["rel_err_q"][i]) < 1e-4
        done += 1
        if done == 2:
            break
    assert done >= 1


# --------------------------------------------------------------------------- sampling helpers
def test_make_copies_changes_exactly_one_position():
    window = np.arange(100, 132)
    copies = pc.make_copies(window, 7, [5, 6, 9])
    assert copies.shape == (3, 32) and copies.dtype == window.dtype
    assert copies[:, 7].tolist() == [5, 6, 9]
    assert ((copies != window[None]).sum(1) == 1).all()
    assert window[7] == 107  # the original is not modified


def test_substitute_tokens_follow_the_unigram_distribution_without_the_original():
    rng = np.random.default_rng(0)
    two = np.array([[3, 3, 3, 9], [3, 9, 3, 3]])
    out = pc.sample_other_tokens(two, np.array([3, 9, 3]), 1, rng)
    assert out.shape == (3, 1) and out.dtype == np.int64 and out[:, 0].tolist() == [9, 3, 9]
    with pytest.raises(ValueError, match="fewer than the 2 distinct substitutes"):
        pc.sample_other_tokens(two, np.array([3]), 2, rng)  # one other token, two substitutes asked for
    docs = np.array([1] * 800 + [2] * 150 + [3] * 50).reshape(10, 100)
    out = pc.sample_other_tokens(docs, np.full(4000, 1), 1, rng)[:, 0]
    assert set(out.tolist()) == {2, 3}
    assert abs((out == 2).mean() - 0.75) < 0.03  # 150 : 50 among the tokens that remain
    out = pc.sample_other_tokens(docs, np.full(4000, 3), 1, rng)[:, 0]
    assert abs((out == 1).mean() - 800 / 950) < 0.03
    # several substitutes: distinct, drawn one after another without the tokens drawn before
    out = pc.sample_other_tokens(docs, np.full(4000, 1), 2, rng)
    assert (np.sort(out, 1) == [2, 3]).all() and abs((out[:, 0] == 2).mean() - 0.75) < 0.03
    many = np.arange(40).repeat(np.arange(1, 41)).reshape(1, -1)  # token i occurs i + 1 times
    out = pc.sample_other_tokens(many, np.arange(40), 8, rng)
    assert out.shape == (40, 8) and all(len(set(row)) == 8 for row in out.tolist())
    assert not (out == np.arange(40)[:, None]).any()
    assert pc.sample_other_tokens(docs, np.zeros(0, dtype=np.int64), 3, rng).shape == (0, 3)
    with pytest.raises(ValueError, match="single distinct token"):
        pc.sample_other_tokens(np.full((2, 5), 7), np.array([7]), 2, rng)


def test_chance_value_under_independence():
    """``P(Binomial(R, r_a r_b) >= ceil(R / 2))`` against the sum over the outcomes, for an even
    and an odd number of copies; 1 for two neurons that always fire, 0 for a silent one."""
    rate_a = np.array([1.0, 0.0, 0.5, 0.9, 0.05, np.nan])
    rate_b = np.array([1.0, 0.7, 0.5, 0.8, 0.10, 0.3])
    for R in (8, 3, 1):
        expected = [sum(math.comb(R, k) * (a * b) ** k * (1 - a * b) ** (R - k) for k in range(math.ceil(R / 2), R + 1))
                    for a, b in zip(rate_a, rate_b)]
        got = pc.chance_both_fire(rate_a, rate_b, R)
        np.testing.assert_allclose(got, expected, rtol=1e-12, equal_nan=True)
        assert got[0] == 1.0 and got[1] == 0.0 and np.isnan(got[-1])
    # 8 copies (the preregistered number): both in at least 4 of 8
    assert pc.chance_both_fire(np.array([0.5]), np.array([0.5]), 8)[0] == pytest.approx(
        1 - sum(math.comb(8, k) * 0.25 ** k * 0.75 ** (8 - k) for k in range(4)), rel=1e-12)
    assert pc.chance_both_fire(np.array([0.05]), np.array([0.1]), 8)[0] < 1e-7  # two sparse neurons: ~0
    for bad_a, bad_b, R in ((rate_a[:1], rate_b, 8), (rate_a[None], rate_b[None], 8), (rate_a, rate_b, 0)):
        with pytest.raises(ValueError, match="vectors of equal length"):
            pc.chance_both_fire(bad_a, bad_b, R)  # no broadcasting of a single rate


def test_chance_value_given_the_query_side():
    """``P(Binomial(n_a, r_b) >= ceil(R / 2))`` against the sum over all 2^R outcomes of the key
    neuron in the R copies, of which only the n_a copies where the query neuron fires can count,
    for every n_a = 0..R and an even and an odd R; 0 below ceil(R / 2) copies, NaN without a rate."""
    rates = np.array([0.0, 0.05, 0.3, 0.5, 0.9, 1.0])
    for R in (8, 3, 1):
        need = math.ceil(R / 2)
        for n_a in range(R + 1):
            expected = [sum(np.prod([rb if key_fires else 1 - rb for key_fires in outcome])
                            for outcome in itertools.product((True, False), repeat=R)
                            if sum(key_fires for key_fires in outcome[:n_a]) >= need)
                        for rb in rates]
            got = pc.chance_given_query(np.full(len(rates), n_a), rates, R)
            np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-15)
            if n_a < need:
                assert (got == 0.0).all(), (R, n_a)
        # a key neuron that always fires: 1 exactly when the query neuron fires often enough
        assert pc.chance_given_query(np.arange(R + 1), np.ones(R + 1), R).tolist() == [
            float(n >= need) for n in range(R + 1)]
    # mixed counts in one call, a NaN rate, and n_a = R gives the unconditional chance of the key neuron
    got = pc.chance_given_query(np.array([8, 4, 3, 6]), np.array([0.5, 0.5, 0.5, np.nan]), 8)
    assert got[0] == pytest.approx(1 - sum(math.comb(8, k) * 0.5 ** 8 for k in range(4)), rel=1e-12)
    assert got[1] == pytest.approx(0.5 ** 4, rel=1e-12) and got[2] == 0.0 and np.isnan(got[3])
    assert np.allclose(pc.chance_given_query(np.full(3, 8), np.array([0.2, 0.6, 0.9]), 8),
                       pc.chance_both_fire(np.ones(3), np.array([0.2, 0.6, 0.9]), 8), rtol=1e-12)
    assert pc.chance_given_query(np.zeros(0, dtype=np.int64), np.zeros(0), 8).shape == (0,)
    for n_a, rb, R in ((np.array([1, 2]), np.array([0.5]), 8), (np.array([9]), np.array([0.5]), 8),
                       (np.array([-1]), np.array([0.5]), 8), (np.array([1.0]), np.array([0.5]), 8),
                       (np.array([1]), np.array([0.5]), 0)):
        with pytest.raises(ValueError):
            pc.chance_given_query(n_a, rb, R)


def test_links_are_sampled_over_heads_first_then_within_the_head():
    # head 0 has 500 links, head 1 has 5, head 2 none
    links = np.zeros((505, 4), dtype=np.int64)
    links[500:, 1] = 1
    links[:, 2] = np.arange(505)
    first = []
    for seed in range(400):
        chosen = pc.sample_links(links, 3, 4, np.random.default_rng(seed))
        assert len(set(chosen.tolist())) == 4
        first.append(links[chosen[0], 1])
    assert abs(np.mean(first) - 0.5) < 0.08  # the head is drawn uniformly, not in proportion to its links
    chosen = pc.sample_links(links, 3, 100, np.random.default_rng(1))
    assert len(chosen) == 100 and len(set(chosen.tolist())) == 100
    assert (links[chosen, 1] == 1).sum() == 5  # the small head is used up, then only head 0 is left
    assert np.array_equal(chosen, pc.sample_links(links, 3, 100, np.random.default_rng(1)))
    everything = pc.sample_links(links, 3, 10_000, np.random.default_rng(2))
    assert sorted(everything.tolist()) == list(range(505))  # fewer links than asked for: each one once
    assert len(pc.sample_links(links[:0], 3, 5, np.random.default_rng(0))) == 0
    # within a head every link is equally likely
    counts = np.zeros(5)
    for seed in range(600):
        chosen = pc.sample_links(links[500:], 2, 1, np.random.default_rng(seed))
        counts[chosen[0]] += 1
    assert counts.min() > 80 and counts.max() < 165


# --------------------------------------------------------------------------- state and guards
def test_results_are_deterministic_idempotent_and_guarded(tmp_path):
    sess = make_session(tmp_path, "qwen", cfg=small_cfg())
    cfg = sess.cfg
    folded = make_arm_weights(sess, 0, cfg.arm("A2"))
    path = sess.paths.paircheck_json(0, "A2")
    first = pc.paircheck_arm(sess, 0, "A2")
    stamp = os.stat(path).st_mtime_ns
    assert pc.paircheck_arm(sess, 0, "A2") == first and os.stat(path).st_mtime_ns == stamp  # not recomputed
    again = pc.paircheck_arm(sess, 0, "A2", force=True)
    assert again["links"] == first["links"] and again["summary"] == first["summary"]  # same seed, same answer
    # a result computed under another config or on another token pool does not stand in
    sess.cfg.eval.paircheck_resamples += 1
    with pytest.raises(RuntimeError, match="config_sha256 differ.*force=True"):
        pc.paircheck_arm(sess, 0, "A2")
    with pytest.raises(RuntimeError, match="config_sha256 differ.*force=True"):
        pc.run_paircheck(sess, seeds=[0], arms=["A2"])
    sess.cfg.eval.paircheck_resamples -= 1
    assert pc.paircheck_arm(sess, 0, "A2") == again
    content, sess.pool.manifest["content_sha256"] = sess.pool.manifest.get("content_sha256"), {"eval_docs": "0" * 64}
    with pytest.raises(RuntimeError, match="pool_sha256 differ.*force=True"):
        pc.paircheck_arm(sess, 0, "A2")
    sess.pool.manifest["content_sha256"] = content
    assert pc.paircheck_arm(sess, 0, "A2") == again
    # ... nor one computed by other code (here: another version of the credit kernel)
    tampered = {**again, "code_sha256": {**again["code_sha256"], "dauerfeuer.credit": "0" * 64}}
    write_json(path, tampered)
    with pytest.raises(RuntimeError, match="code_sha256 differ.*force=True"):
        pc.paircheck_arm(sess, 0, "A2")
    assert pc.paircheck_arm(sess, 0, "A2", force=True)["links"] == again["links"]
    # another seed draws other links (weights of seed 0 stored under seed 1: only the generator differs)
    store(sess, 1, "A2", folded)
    other = pc.paircheck_arm(sess, 1, "A2")["links"]
    assert list(zip(other["doc"], other["head"], other["t"], other["s"])) != list(
        zip(first["links"]["doc"], first["links"]["head"], first["links"]["t"], first["links"]["s"]))
    # an evaluation file that appears later, or other weights, invalidate the stored result
    rates = write_rates(sess, 0, "A2", folded)
    with pytest.raises(RuntimeError, match="eval_npz_sha256"):
        pc.paircheck_arm(sess, 0, "A2")
    with_rates = pc.paircheck_arm(sess, 0, "A2", force=True)
    assert with_rates["skipped"] == {} and "NaN" not in [with_rates["links"]["rate_a"][i] for i in range(N_LINKS)
                                                          if with_rates["links"]["label"][i] != "no_pair"]
    make_arm_weights(sess, 0, cfg.arm("A2"), perturb=0.2)
    with pytest.raises(RuntimeError, match="weights_sha256"):
        pc.paircheck_arm(sess, 0, "A2")
    # ... and the rates on file are now those of other weights: refused, not used
    with pytest.raises(RuntimeError, match="stale"):
        pc.paircheck_arm(sess, 0, "A2", force=True)
    atomic_save_npz(sess.paths.eval_npz(0, "A2"), rate_q=rates["q"])
    with pytest.raises(KeyError, match="rate_q / rate_k"):
        pc.paircheck_arm(sess, 0, "A2", force=True)
    with pytest.raises(FileNotFoundError, match="no weights"):
        pc.paircheck_arm(sess, 0, "A1")
    make_arm_weights(sess, 0, cfg.arm("LIN"))
    with pytest.raises(ValueError, match="without a ReLU"):
        pc.paircheck_arm(sess, 0, "LIN")
    assert not sess.paths.paircheck_json(0, "LIN").exists()


def test_pairs_that_are_not_planned_are_left_out(tmp_path):
    """``cfg.planned(seed, arm)`` (contract 1.1), from the config itself: arms whose ``seeds``
    leave a seed out are not checked for that seed, even where their weights exist and even when
    asked for by name -- then they are named in ``not_planned``; a planned pair without weights
    is listed as missing."""
    cfg = small_cfg()  # the cap arm and the budget arms that take their budget from it: seed 0 only
    cfg.arms = [dataclasses.replace(a, seeds=[0]) if a.name in ("A1", "A2", "A2dense") else a for a in cfg.arms]
    cfg.validate()
    assert [cfg.planned(s, a) for s in (0, 1) for a in ("A1", "A2", "A3")] == [True, True, True, False, False, True]
    sess = make_session(tmp_path, "neox", cfg=cfg)
    for seed in (0, 1):
        make_arm_weights(sess, seed, sess.cfg.arm("A1"))
    assert pc.run_paircheck(sess) == {"checked": [[0, "A1"]], "skipped": [], "missing_weights": [[0, "A2"]],
                                      "not_planned": [], "skipped_not_run": []}
    assert not sess.paths.paircheck_json(1, "A1").exists()
    # asked for by name: left out all the same, and named
    assert pc.run_paircheck(sess, seeds=[1], arms=["A1", "A2"]) == {
        "checked": [], "skipped": [], "missing_weights": [], "not_planned": [[1, "A1"], [1, "A2"]],
        "skipped_not_run": []}
    assert pc.run_paircheck(sess, arms=["A1", "A3"]) == {"checked": [], "skipped": [[0, "A1"]],
                                                         "missing_weights": [[0, "A3"], [1, "A3"]],
                                                         "not_planned": [[1, "A1"]], "skipped_not_run": []}
    assert pc.run_paircheck(sess, seeds=[1, 0]) == {"checked": [], "skipped": [[0, "A1"]],
                                                    "missing_weights": [[0, "A2"]],
                                                    "not_planned": [[1, "A1"], [1, "A2"]], "skipped_not_run": []}
    assert not sess.paths.paircheck_json(1, "A1").exists()


def test_seeds_that_are_not_in_the_config_are_refused(tmp_path):
    """A seed the config does not have is an error, not an empty result: nothing runs."""
    sess = make_session(tmp_path, "neox", cfg=small_cfg())
    make_arm_weights(sess, 0, sess.cfg.arm("A1"))
    for seeds, unknown in (([7], [7]), ([0, 2], [2]), ([1, 0, 3, 4], [3, 4])):
        message = f"seeds {unknown} are not in the config (config seeds: [0, 1])"
        with pytest.raises(ValueError, match=re.escape(message)):
            pc.run_paircheck(sess, seeds=seeds)
    assert not sess.paths.paircheck_json(0, "A1").exists()
    assert pc.run_paircheck(sess, seeds=[0], arms=["A1"])["checked"] == [[0, "A1"]]


@pytest.mark.parametrize("arch", ["neox", "qwen"])
def test_links_are_those_of_the_evaluation_and_of_the_baselines(tmp_path, arch, monkeypatch):
    """The pair check draws from the strong-link list every arm's evaluation uses: without
    baselines a native pass finds it, with baselines it is their stored list -- a native pass
    that now loses links (as a weight within rounding of ``eval.link_min_weight`` can on another
    device) changes nothing.  Baselines with another list make a stored result stale."""
    sess = make_session(tmp_path, arch, cfg=small_cfg())
    make_arm_weights(sess, 0, sess.cfg.arm("A1"))
    alone = pc.paircheck_arm(sess, 0, "A1")
    assert alone["links_from"] == "native_pass" and alone["n_strong_links"] > 50
    base = evaluate.run_baselines(sess)
    assert alone["links_sha256"] == base["links_sha256"]
    with np.load(sess.paths.baselines_npz) as f:
        assert alone["n_strong_links"] == len(f["link_doc"]) == int(f["strong_links_doc_head"][0].sum())
    assert pc.paircheck_arm(sess, 0, "A1") == alone  # the same list: the stored result stands
    real = measure.strong_links

    def lossy(logp, *settings):  # the first link of every batch is not found
        return real(logp, *settings)[1:]

    monkeypatch.setattr(measure, "strong_links", lossy)
    again = pc.paircheck_arm(sess, 0, "A1", force=True)
    monkeypatch.setattr(measure, "strong_links", real)
    assert again["links_from"] == "baselines" and again["links_sha256"] == base["links_sha256"]
    for key in ("n_strong_links", "n_links", "links", "summary"):
        assert again[key] == alone[key], key
    monkeypatch.setattr(measure, "strong_links", lossy)
    other = evaluate.run_baselines(sess, force=True)
    monkeypatch.setattr(measure, "strong_links", real)
    assert other["links_sha256"] != base["links_sha256"]
    with pytest.raises(RuntimeError, match=r"\(links_sha256 differ\); rerun with force=True"):
        pc.paircheck_arm(sess, 0, "A1")
    fewer = pc.paircheck_arm(sess, 0, "A1", force=True)
    assert fewer["links_from"] == "baselines" and fewer["n_strong_links"] < alone["n_strong_links"]


@pytest.mark.parametrize("arch", ["neox", "qwen"])
def test_results_do_not_follow_a_reduced_float32_precision(tmp_path, arch):
    """A process that set the float32 matmul precision "medium" (oneDNN then multiplies float32
    matrices in bfloat16 on CPU): every record equals that of a process at "highest"."""
    snapshot = getattr(torch.backends, "_get_fp32_precision_state", None)  # torch's own, where it has one
    before = snapshot() if snapshot is not None else torch.get_float32_matmul_precision()
    results = {}
    try:
        for matmul_precision in ("highest", "medium"):
            torch.set_float32_matmul_precision("highest")
            sess = make_session(tmp_path / matmul_precision, arch, cfg=small_cfg())
            folded = make_arm_weights(sess, 0, sess.cfg.arm("A2"))
            write_rates(sess, 0, "A2", folded)
            torch.set_float32_matmul_precision(matmul_precision)
            if matmul_precision == "medium":  # precondition: the setting reduces a plain float32 product
                if not bf16_cpu():
                    pytest.skip('oneDNN has no bfloat16 on this CPU: "medium" leaves float32 products exact')
                assert cpu_matmul_error() > 1e-3
            results[matmul_precision] = pc.paircheck_arm(sess, 0, "A2")
            assert torch.get_float32_matmul_precision() == matmul_precision  # left as it was
    finally:
        if snapshot is not None:
            torch.backends._set_fp32_precision_state(before)
        else:
            torch.set_float32_matmul_precision(before)
    high, medium = results["highest"], results["medium"]
    assert medium["summary"]["known_answer"]["passed"] is True
    assert as_float(medium["summary"]["known_answer"]["max_rel_err_q"]) < 1e-4
    for key in ("links", "summary", "n_links", "n_strong_links", "rate_guard_max_abs_diff"):
        assert medium[key] == high[key], key


def test_all_links_are_used_when_fewer_than_requested_and_none_is_recorded_as_none(tmp_path):
    sess = make_session(tmp_path, "neox", cfg=small_cfg(paircheck_links=10_000, paircheck_resamples=1))
    make_arm_weights(sess, 0, sess.cfg.arm("A1"))
    res = pc.paircheck_arm(sess, 0, "A1")
    links = res["links"]
    assert res["n_links"] == res["n_strong_links"] > 50
    assert len(set(zip(links["doc"], links["head"], links["t"], links["s"]))) == res["n_links"]
    assert as_float(res["summary"]["known_answer"]["max_rel_err_q"]) < 1e-4
    assert as_float(res["summary"]["known_answer"]["max_rel_err_k"]) < 1e-4
    assert sorted(set(links["head"])) == sorted(set(evaluate.strong_link_list(sess)[0]["link_head"].tolist()))
    # links from a position to itself are among the strong links; they carry their own label, no verdict
    self_links = [i for i in range(res["n_links"]) if links["s"][i] == links["t"][i]]
    assert self_links and res["n_self_link"] == sum(links["label"][i] != "no_pair" for i in self_links)
    assert all(links["label"][i] in ("self_link", "no_pair") for i in self_links)
    assert "self_link" not in [links["label"][i] for i in range(res["n_links"]) if i not in set(self_links)]
    assert res["summary"]["n_classified"] == sum(lab in ("shared_context", "mechanism_candidate")
                                                 for lab in links["label"])

    # no link requested: the config refuses it, and a config changed after its check is refused here
    with pytest.raises(ConfigError, match="paircheck_links must be an integer >= 1, got 0"):
        EvalCfg(paircheck_links=0)
    sess.cfg.eval.paircheck_links = 0
    with pytest.raises(ValueError, match="paircheck_links must be at least 1, got 1 and 0"):
        pc.paircheck_arm(sess, 0, "A1", force=True)
    sess.cfg.eval.paircheck_links = 10_000

    # no query position is admissible: no strong link, and the result says so
    sess.cfg.eval.link_min_query_pos = sess.cfg.data.seq_len
    res = pc.paircheck_arm(sess, 0, "A1", force=True)
    assert res["n_links"] == 0 and res["n_strong_links"] == 0 and res["n_no_pair"] == 0
    assert res["skipped"]["links"] == "no strong link on the evaluation documents"
    assert all(value == [] for value in res["links"].values())
    assert res["summary"]["frac_shared_context"] == "NaN" and res["summary"]["n_classified"] == 0
    assert res["summary"]["known_answer"] == {"median_rel_err_q": "NaN", "median_rel_err_k": "NaN",
                                              "max_rel_err_q": "NaN", "max_rel_err_k": "NaN",
                                              "n_checked_q": 0, "n_checked_k": 0, "rtol": 1e-4, "passed": None}
    assert res["summary"]["attention"]["w_before"] == "NaN"
    with pytest.raises(ValueError, match="paircheck_resamples"):
        sess.cfg.eval.paircheck_resamples = 0
        pc.paircheck_arm(sess, 0, "A1", force=True)


def test_arms_that_did_not_run_are_skipped_named_and_never_fail_the_stage(tmp_path, capsys):
    """docs/praeregistrierung.md, sections 4 and 12 (W3b P2.3): a planned pair whose meta.json
    records that the arm did not run (``diverged``, or ``not_trained`` for a budget arm whose
    source did not run) is skipped with a log line and listed under ``skipped_not_run`` before
    its weights are looked at -- weights next to such a record are not checked, and nothing is
    written for it -- and the stage goes on with the other pairs."""
    sess = make_session(tmp_path, "neox", cfg=small_cfg())
    paths = sess.paths
    for seed in (0, 1):
        make_arm_weights(sess, seed, sess.cfg.arm("A1"))
    write_json(paths.arm_meta(0, "A1"), {"diverged": {"step": 3, "error": "gradient is not finite"}})
    write_json(paths.arm_meta(0, "A2"), {"not_trained": {"reason": "budget source A1 diverged"}})
    capsys.readouterr()
    assert pc.run_paircheck(sess) == {"checked": [[1, "A1"]], "skipped": [], "missing_weights": [[1, "A2"]],
                                      "not_planned": [], "skipped_not_run": [[0, "A1"], [0, "A2"]]}
    out = capsys.readouterr().out
    assert ("paircheck seed 0 arm A1: skipped, its training diverged at step 3 (gradient is not finite); the arm has "
            "not run (docs/praeregistrierung.md, sections 4 and 12)") in out
    assert ("paircheck seed 0 arm A2: skipped, it was not trained (budget source A1 diverged); the arm has not run "
            "(docs/praeregistrierung.md, sections 4 and 12)") in out
    assert not paths.paircheck_json(0, "A1").exists() and not paths.paircheck_json(0, "A2").exists()
    assert pc.run_paircheck(sess, seeds=[0], arms=["A2", "A1"], force=True) == {
        "checked": [], "skipped": [], "missing_weights": [], "not_planned": [],
        "skipped_not_run": [[0, "A2"], [0, "A1"]]}
