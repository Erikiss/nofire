"""Baselines and per-arm evaluation: every number against a direct recomputation, an exact
identity or a planted case.  Arms are built without training (``conftest.make_arm_weights``)."""

from __future__ import annotations

import math
import types

import numpy as np
import pytest
import torch

from conftest import make_arm_weights, make_session, make_tiny_gptneox, tiny_cfg
from dauerfeuer import credit, evaluate, measure, precision
from dauerfeuer.config import ArmSpec
from dauerfeuer.neurons import load_folded, save_folded
from dauerfeuer.utils import as_float, read_json, sha256_file, write_json

ARCHS = ["neox", "qwen"]


# ---------------------------------------------------------------------------- building blocks
def _arms():
    return [
        ArmSpec(name="IDENT", init="ica_identity", rate_cap=None, role="exact native map"),
        ArmSpec(name="A1", rate_cap=0.2, role="perturbed cap arm"),
        ArmSpec(name="A4", rate_cap=0.2, static_bias=True, dense_rank=2, role="perturbed arm with a dense path"),
        ArmSpec(name="LIN", activation="identity", init="random", rate_cap=None, role="linear control"),
    ]


def _session(tmp, arch, model, arms=None, seeds=(0,), name="evaltest", **eval_overrides):
    cfg = tiny_cfg(name=name, arms=arms if arms is not None else _arms(), seeds=seeds)
    cfg.eval.link_chunk = 7  # several chunks of links per (document, head)
    for key, value in eval_overrides.items():
        setattr(cfg.eval, key, value)
    return make_session(tmp, arch=arch, cfg=cfg, model=model)


def _store(sess, arm, folded, seed=0, **meta):
    save_folded(str(sess.paths.weights(seed, arm)), folded, {"arm": arm, "seed": str(seed), **meta})


def _load(sess, arm, seed=0):
    with np.load(sess.paths.eval_npz(seed, arm)) as f:
        arrays = {k: f[k] for k in f.files}
    return read_json(sess.paths.eval_json(seed, arm)), arrays


def _folded(sess, arm, seed=0):
    return load_folded(str(sess.paths.weights(seed, arm)))[0]


def _kl(logits_p, logits_q):
    """KL(p || q) per position straight from the definition (float64 probabilities)."""
    p, q = torch.softmax(logits_p.double(), -1), torch.softmax(logits_q.double(), -1)
    return (p * (p.log() - q.log())).sum(-1)


def _pattern_kl(logp, logq):
    """KL between causal attention patterns from the definition; masked keys carry no mass."""
    p, q = logp.double().exp(), logq.double().exp()
    return torch.where(p > 0, p * (p.log() - q.log()), torch.zeros_like(p)).sum(-1)


def _batch_size_of(doc, batch, n_docs):
    """Size of the batch that holds ``doc`` when ``n_docs`` documents are cut into ``batch``."""
    return min(batch, n_docs - (doc // batch) * batch)


def _close(a, b, rtol=1e-4, atol=1e-8):
    return np.allclose(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64), rtol=rtol, atol=atol,
                       equal_nan=True)


def _precision_view():
    """The process-wide float32 precision switches as torch's legacy API reports them
    (cuBLAS TF32, cuDNN TF32, matmul precision); None where torch cannot report one."""
    def read(getter):
        try:
            return getter()
        except RuntimeError:
            return None

    return (read(lambda: torch.backends.cuda.matmul.allow_tf32), read(lambda: torch.backends.cudnn.allow_tf32),
            read(torch.get_float32_matmul_precision))


def _backend_precision():
    """Per-backend float32 precision (cuBLAS and oneDNN matrix products, cuDNN convolutions and
    recurrent layers) of torch versions that have such settings; None where a setting is absent."""
    settings = (torch.backends.cuda.matmul, getattr(torch.backends.mkldnn, "matmul", None),
                getattr(torch.backends.cudnn, "conv", None), getattr(torch.backends.cudnn, "rnn", None))
    return tuple(getattr(s, "fp32_precision", None) for s in settings)


def _cpu_matmul_error():
    """Largest deviation of a float32 CPU matrix product from the float64 product: about 4e-5
    in IEEE float32 arithmetic, about 0.2 when oneDNN multiplies in bfloat16."""
    gen = torch.Generator().manual_seed(0)
    a, b = torch.randn(256, 256, generator=gen), torch.randn(256, 256, generator=gen)
    return float((a @ b - (a.double() @ b.double()).float()).abs().max())


@pytest.fixture()
def precision_sandbox():
    """Lets a test change torch's process-wide float32 precision and puts everything back:
    through torch's own snapshot of its precision settings where it has one, else by name."""
    snapshot = getattr(torch.backends, "_get_fp32_precision_state", None)
    state = snapshot() if snapshot is not None else _precision_view()
    yield
    if snapshot is not None:
        torch.backends._set_fp32_precision_state(state)
    else:
        torch.set_float32_matmul_precision(state[2])
        torch.backends.cudnn.allow_tf32 = state[1]


@pytest.fixture(scope="module", params=ARCHS)
def run(request, tmp_path_factory, tiny_neox, tiny_qwen):
    """One full ``run_evaluation`` per architecture: four arms of seed 0, no weights for seed 1."""
    arch = request.param
    sess = _session(tmp_path_factory.mktemp(f"eval_{arch}"), arch, tiny_neox if arch == "neox" else tiny_qwen,
                    seeds=(0, 1))
    specs = {a.name: a for a in sess.cfg.arms}
    make_arm_weights(sess, 0, specs["IDENT"], perturb=0.0)
    make_arm_weights(sess, 0, specs["A1"])
    write_json(sess.paths.arm_meta(0, "A1"), {"n_parameters": 777})
    dense = make_arm_weights(sess, 0, specs["A4"], save=False)
    gen = torch.Generator().manual_seed(5)
    for side in (dense.q, dense.k):  # an untrained dense path is exactly zero: give it content
        side.dp_bias.copy_(0.5 * torch.randn(side.dp_bias.shape, generator=gen))
        side.dp_B.copy_(0.5 * torch.randn(side.dp_B.shape, generator=gen))
    _store(sess, "A4", dense, n_parameters="4321")
    make_arm_weights(sess, 0, specs["LIN"])
    summary = evaluate.run_evaluation(sess)
    return types.SimpleNamespace(arch=arch, sess=sess, summary=summary, cache={})


def _strong_links_by_definition(weight, ev):
    """Mask ``[docs, heads, T, T]`` of the strong links (SPEC section 3) from the native
    attention weights ``weight`` (float64): weight >= link_min_weight at a query position
    >= link_min_query_pos onto a key position > 0 (with link_exclude_key0)."""
    pos = torch.arange(weight.shape[-1])
    admissible = (pos[:, None] >= ev.link_min_query_pos) & (pos[None, :] >= (1 if ev.link_exclude_key0 else 0))
    # no weight so close to the threshold that the float32 rounding of the pattern could decide
    assert not (admissible & ((weight - ev.link_min_weight).abs() < 1e-6)).any()
    return admissible & (weight >= ev.link_min_weight)


def _links_by_definition(sess, folded):
    """Every strong link of the primary windows from the definitions alone, one at a time: all
    documents in ONE batch, no credit kernel.  The pair matrix of a link is
    ``C[a, b] = scaling * <q_a(t), k_b(s) - mean_{p<=t} k_b(p)>`` with the per-neuron write
    vectors ``q_a(t)`` / ``k_b(p)`` (activation times decoder row, through the adapter's
    post-operations with the forward pass's denominators held fixed); ``dl`` is the centred
    score of the replacement's forward pass, ``max_score`` the largest |score| of the query row
    up to t; the per-link counts and credit shares follow SPEC section 3."""
    ad, ev, g = sess.adapter, sess.cfg.eval, sess.adapter.geometry
    ids = sess.pool.eval_windows(0)
    T = ids.shape[1]
    pos = torch.arange(T)
    with torch.no_grad():
        x = ad.capture_x(sess.model, ids)
        weight = ad.attend_native(x)["logp"].double().exp()
        att = folded.attend(ad, x)
        z = {"q": folded.q.acts(x).double(), "k": folded.k.acts(x).double()}  # [docs, T, heads, M]

    def write_vectors(side, b, head):  # [T, M, d]
        den = att[f"{side}_denom"]
        raw = z[side][b, :, head, :, None] * folded.side(side).dec[head].double()
        return ad.post(side, raw, denom=None if den is None else den[b, :, head].double()[:, None, :],
                       pos=pos[:, None].expand(raw.shape[:2]))[0]

    out, vectors = [], {}
    for b, h, t, s in _strong_links_by_definition(weight, ev).nonzero().tolist():
        kh = g.q_to_k[h]
        for key in (("q", b, h), ("k", b, kh)):
            if key not in vectors:
                vectors[key] = write_vectors(*key)
        q, k = vectors["q", b, h], vectors["k", b, kh]
        C = g.scaling * q[t] @ (k[s] - k[: t + 1].mean(0)).T  # [Mq, Mk]
        ranked = np.sort(C.numpy().ravel())[::-1]  # pairs, largest first
        reached = np.cumsum(ranked)
        total, positive = float(C.sum()), float(C.clamp_min(0).sum())
        row, col = C.sum(1).clamp_min(0), C.sum(0).clamp_min(0)
        scores = att["scores"][b, h, t, : t + 1].double()
        out.append(types.SimpleNamespace(
            doc=b, head=h, key_head=kh, t=t, s=s, C=C, weight=float(weight[b, h, t, s]),
            dl=float(scores[s] - scores.mean()), max_score=float(scores.abs().max()),
            total=total, abs=float(C.abs().sum()), pos=positive,
            n80=int(np.argmax(reached >= 0.8 * positive)) + 1 if positive > 0 else 0,
            nsuff=int(np.argmax(reached >= 0.8 * total)) + 1 if total > 0 else -1,
            cq=(row / row.sum() if row.sum() > 0 else row).numpy(),
            ck=(col / col.sum() if col.sum() > 0 else col).numpy()))
    return out


def _direct_links(run, arm):
    """``_links_by_definition`` of an arm of the module run (cached)."""
    if arm not in run.cache:
        run.cache[arm] = _links_by_definition(run.sess, _folded(run.sess, arm))
    return run.cache[arm]


# ---------------------------------------------------------------------------- the stage as a whole
def test_run_evaluation_reports_what_it_did(run):
    arms = [a.name for a in run.sess.cfg.arms]
    assert run.summary == {"evaluated": [[0, a] for a in arms], "skipped": [],
                           "missing_weights": [[1, a] for a in arms]}
    paths = run.sess.paths
    assert paths.baselines_json.exists() and paths.baselines_npz.exists()
    assert all(paths.eval_json(0, a).exists() and paths.eval_npz(0, a).exists() for a in arms)
    assert not paths.eval_json(1, "A1").exists()
    res, _ = _load(run.sess, "A1")
    for key in ("experiment", "config_sha256", "provenance", "seed", "arm", "arm_spec", "n_docs", "seq_len",
                "offsets", "n_parameters", "fidelity", "rates", "credit", "shards", "noise_recheck", "timing_s",
                "weights_sha256"):
        assert key in res, key
    assert res["seed"] == 0 and res["arm"] == "A1" and res["arm_spec"]["rate_cap"] == 0.2
    assert res["n_docs"] == 5 and res["seq_len"] == 32 and res["offsets"] == [0, 16, 32]
    assert res["weights_sha256"] == sha256_file(paths.weights(0, "A1"))
    # parameter count: from the arm's meta.json (A1), from the weights' metadata (A4), else unknown
    assert res["n_parameters"] == 777
    assert _load(run.sess, "A4")[0]["n_parameters"] == 4321 and _load(run.sess, "IDENT")[0]["n_parameters"] is None


def test_array_shapes_and_dtypes(run):
    g = run.sess.adapter.geometry
    Hq, Hk, M = g.n_q_heads, g.n_k_heads, 2 * g.d_head
    res, arr = _load(run.sess, "A1")
    L = res["credit"]["n_links"]
    expect = {
        "kl_next_tok": ((3, 5, 32), np.float32), "kl_attn_tok": ((3, 5, 32), np.float32),
        "kl_attn_doc_head": ((3, 5, Hq), np.float32), "ce_delta_doc": ((3, 5), np.float32),
        "out_nmse_doc": ((3, 5), np.float32),
        "rate_q": ((3, Hq, M), np.float32), "rate_k": ((3, Hk, M), np.float32),
        "rate_q_stratum": ((3, Hq, M), np.float32), "rate_k_stratum": ((3, Hk, M), np.float32),
        "rate_q_stream": ((Hq, M), np.float32), "rate_k_stream": ((Hk, M), np.float32),
        "credit_q_doc": ((5, Hq, M), np.float32), "credit_k_doc": ((5, Hk, M), np.float32),
        "n_links_doc_head": ((5, Hq), np.int32),
        "link_doc": ((L,), np.int32), "link_head": ((L,), np.uint8), "link_t": ((L,), np.int16),
        "link_s": ((L,), np.int16), "link_weight": ((L,), np.float32), "link_dl": ((L,), np.float32),
        "link_total": ((L,), np.float32), "link_abs": ((L,), np.float32), "link_pos": ((L,), np.float32),
        "link_n80": ((L,), np.int32), "link_nsuff": ((L,), np.int32), "link_dd": ((L,), np.float32),
        "link_ds": ((L,), np.float32), "link_sd": ((L,), np.float32),
        "cluster_q": ((Hq, M), np.int16), "cluster_k": ((Hk, M), np.int16),
        "cluster_q_union": ((Hq, 0), np.float32), "cluster_k_union": ((Hk, 0), np.float32),
    }
    assert set(arr) == set(expect)
    for name, (shape, dtype) in expect.items():
        assert arr[name].shape == shape and arr[name].dtype == dtype, name
    assert L > 100 and (arr["cluster_q"] == -1).all()


# ---------------------------------------------------------------------------- known answer
def test_identity_arm_is_the_known_answer(run):
    res, arr = _load(run.sess, "IDENT")
    for off in ("0", "16", "32"):
        fid = res["fidelity"][off]
        assert abs(fid["kl_next"]) < 1e-8 and abs(fid["kl_attn"]) < 1e-8
        assert abs(fid["ce_delta"]) < 1e-6 and fid["out_nmse"] < 1e-8
        assert max(abs(v) for v in fid["kl_attn_head"] + fid["kl_next_by_stratum"] + fid["kl_attn_by_stratum"]) < 1e-8
    assert np.abs(arr["kl_next_tok"]).max() < 1e-8 and np.abs(arr["kl_attn_tok"]).max() < 1e-8
    c = res["credit"]
    assert c["n_links"] > 100 and c["identity_max_rel_err"] < 1e-3
    # why the fixed bound is safe for this arm at any number of links: its scores are the native
    # ones, so every strong link has dl >= log((t + 1) w) >= log(9 * 0.3) (Jensen), far from 0
    jensen = np.log((arr["link_t"].astype(np.float64) + 1.0) * arr["link_weight"].astype(np.float64))
    assert (arr["link_dl"] >= jensen - 1e-5).all() and jensen.min() >= math.log(9 * 0.3) - 1e-6
    assert c["pair_share_ratio"] == pytest.approx(1.0, abs=1e-6)
    assert c["pair_share_median"] == pytest.approx(1.0, abs=1e-5)
    # half of the +/- neurons fire on any token: credit is defined on every link and sums to 1
    assert c["q"]["n_links_no_credit"] == 0 and c["k"]["n_links_no_credit"] == 0
    for side in ("q", "k"):
        assert arr[f"credit_{side}_doc"].sum() / c["n_links"] == pytest.approx(1.0, abs=1e-5)
        assert res["rates"][side]["mean"] == pytest.approx(0.5, abs=0.02)
    assert c["n_suff_undefined"] == 0  # the native head attends there, so the net score is positive


# ---------------------------------------------------------------------------- fidelity
@pytest.mark.parametrize("arm", ["A1", "A4", "LIN"])
def test_fidelity_matches_direct_recomputation(run, arm):
    sess = run.sess
    ad, model = sess.adapter, sess.model
    res, arr = _load(sess, arm)
    folded = _folded(sess, arm)
    strata = measure.strata_index(32, sess.cfg.eval.early_pos_edges)
    assert strata.tolist() == [0] * 8 + [1] * 8 + [2] * 16
    for oi, off in enumerate(sess.cfg.data.eval_offsets):
        ids = sess.pool.eval_windows(off)  # all five documents in one batch
        with torch.no_grad():
            x = ad.capture_x(model, ids)
            nat, rep = ad.attend_native(x), folded.attend(ad, x)
            base = model(input_ids=ids).logits
            with ad.replaced(lambda xx: folded.attend(ad, xx)["out"]):
                new = model(input_ids=ids).logits
        kl_next = _kl(base, new).numpy()
        kl_attn = _pattern_kl(nat["logp"], rep["logp"]).numpy()  # [docs, heads, T]
        lp, lq = torch.log_softmax(base.double(), -1), torch.log_softmax(new.double(), -1)
        ce = [-(l[:, :-1].gather(-1, ids[:, 1:, None]).squeeze(-1)).mean(1).numpy() for l in (lp, lq)]
        nmse = ((rep["out"] - nat["out"]).double().pow(2).sum(-1).mean(1)
                / nat["out"].double().pow(2).sum(-1).mean(1)).numpy()

        assert _close(arr["kl_next_tok"][oi], kl_next)
        assert _close(arr["kl_attn_tok"][oi], kl_attn.mean(1))
        assert _close(arr["kl_attn_doc_head"][oi], kl_attn.mean(2))
        assert _close(arr["ce_delta_doc"][oi], ce[1] - ce[0], atol=1e-6)
        assert _close(arr["out_nmse_doc"][oi], nmse)

        fid = res["fidelity"][str(off)]
        assert fid["kl_next"] > 1e-5 and fid["kl_attn"] > 1e-2 and fid["out_nmse"] > 1e-3  # a perturbed arm
        # the JSON numbers against the direct recomputation: means over documents, heads, positions
        assert fid["kl_next"] == pytest.approx(kl_next.mean(), rel=1e-4)
        assert fid["kl_attn"] == pytest.approx(kl_attn.mean(), rel=1e-4)
        assert _close(fid["kl_attn_head"], kl_attn.mean((0, 2)), rtol=1e-4)
        assert fid["ce_native"] == pytest.approx(ce[0].mean(), rel=1e-9)
        assert fid["ce_replaced"] == pytest.approx(ce[1].mean(), rel=1e-9)
        assert fid["ce_delta"] == pytest.approx((ce[1] - ce[0]).mean(), abs=1e-7)
        assert fid["ce_delta"] == pytest.approx(fid["ce_replaced"] - fid["ce_native"], abs=1e-12)
        assert fid["out_nmse"] == pytest.approx(nmse.mean(), rel=1e-4)
        # strata: means over the stratum's positions, and together they give back the overall mean
        for key, tok in (("kl_next_by_stratum", kl_next), ("kl_attn_by_stratum", kl_attn.mean(1))):
            assert len(fid[key]) == 3
            for s in range(3):
                assert fid[key][s] == pytest.approx(tok[:, strata == s].mean(), rel=1e-4)
            assert np.dot(fid[key], [8, 8, 16]) / 32 == pytest.approx(tok.mean(), rel=1e-4)
        # ... and the JSON holds the means of the stored arrays
        assert fid["kl_next"] == pytest.approx(arr["kl_next_tok"][oi].mean(dtype=np.float64), rel=1e-5)
        assert fid["kl_attn"] == pytest.approx(arr["kl_attn_doc_head"][oi].mean(dtype=np.float64), rel=1e-5)
        assert fid["ce_delta"] == pytest.approx(arr["ce_delta_doc"][oi].mean(dtype=np.float64), abs=1e-7)
        assert fid["kl_attn_by_stratum"][0] < fid["kl_attn"]  # position 0 has one key, its KL is 0
        assert np.abs(arr["kl_attn_tok"][oi][:, 0]).max() < 1e-12


def test_linear_control_has_fidelity_only(run):
    res, arr = _load(run.sess, "LIN")
    skipped = {"skipped": "identity activation"}
    assert res["rates"] == skipped and res["credit"] == skipped and res["shards"] == skipped
    assert set(arr) == {"kl_next_tok", "kl_attn_tok", "kl_attn_doc_head", "ce_delta_doc", "out_nmse_doc"}
    assert set(res["fidelity"]) == {"0", "16", "32"} and res["noise_recheck"]["n_docs"] == 5


# ---------------------------------------------------------------------------- firing rates
@pytest.mark.parametrize("arm", ["A1", "IDENT"])
def test_firing_rates_match_direct_recomputation(run, arm):
    sess = run.sess
    ad, model, ev = sess.adapter, sess.model, sess.cfg.eval
    res, arr = _load(sess, arm)
    folded = _folded(sess, arm)
    strata = measure.strata_index(32, ev.early_pos_edges)

    def fired(side, ids):  # independent of FoldedSide.forward_parts: z > 0  <=>  W x + b > 0
        x = ad.capture_x(model, ids)
        return (torch.einsum("btm,hnm->bthn", x, side.W) + side.b) > 0

    def same(stored, direct, n_tokens):
        """Equal, except for a single token whose pre-activation rounds the other way in a few neurons."""
        gap = np.abs(stored - direct.float().mean((0, 1)).numpy())
        return gap.max() <= 1.0 / n_tokens + 1e-7 and (gap > 1e-7).mean() <= 0.02

    for name, side in (("q", folded.q), ("k", folded.k)):
        r = res["rates"][name]
        for oi, off in enumerate(sess.cfg.data.eval_offsets):
            f = fired(side, sess.pool.eval_windows(off))
            assert same(arr[f"rate_{name}"][oi], f, 5 * 32), (name, off)
            if oi == 0:
                for s, n_positions in enumerate((8, 8, 16)):
                    in_stratum = f[:, torch.from_numpy(strata == s)]
                    assert same(arr[f"rate_{name}_stratum"][s], in_stratum, 5 * n_positions), (name, s)
                assert r["active_per_token"] == pytest.approx(float(f.sum(-1).float().mean()), abs=0.02)
            by = r["by_offset"][str(off)]
            assert by["mean"] == pytest.approx(float(f.float().mean()), abs=1e-3)  # against the direct firing
            assert by["mean"] == pytest.approx(arr[f"rate_{name}"][oi].mean(dtype=np.float64), rel=1e-6)
            assert by["n_dense"] == {str(t): int((arr[f"rate_{name}"][oi] >= t).sum()) for t in ev.dense_thresholds}
        assert same(arr[f"rate_{name}_stream"], fired(side, sess.pool.stream_val_ids()), 6 * 32), name

        # the JSON summary is a function of the stored rates (primary window unless stated)
        r0 = arr[f"rate_{name}"][0].astype(np.float64)
        assert set(r["n_dense"]) == {"0.1", "0.2", "0.5"}
        assert r["n_dense"] == {str(t): int((r0 >= t).sum()) for t in ev.dense_thresholds}
        assert r["n_dense"] == r["by_offset"]["0"]["n_dense"]
        assert r["n_dense"]["0.1"] >= r["n_dense"]["0.2"] >= r["n_dense"]["0.5"]
        assert r["mean"] == pytest.approx(r0.mean()) and r["max"] == pytest.approx(r0.max())
        assert r["median_nonzero"] == pytest.approx(np.median(r0[r0 > 0]))
        assert r["n_dead"] == int((r0 == 0).sum()) and r["n_neurons"] == r0.size
        assert r["active_per_token"] == pytest.approx(r0.sum() / r0.shape[0])
        assert _close(r["per_head"]["mean"], r0.mean(1), rtol=1e-9)
        assert r["per_head"]["n_dense"]["0.2"] == (r0 >= 0.2).sum(1).tolist()
        assert sum(r["per_head"]["n_dense"]["0.5"]) == r["n_dense"]["0.5"]
        rs = arr[f"rate_{name}_stratum"].astype(np.float64)
        assert _close(r["by_stratum"], rs.mean((1, 2)), rtol=1e-9)
        assert r["n_dense_by_stratum"]["0.2"] == (rs >= 0.2).sum((1, 2)).tolist()
        assert _close(np.tensordot([8, 8, 16], rs, axes=1) / 32, r0, atol=1e-6)  # strata add up to the window
        assert r["stream_val"]["mean"] == pytest.approx(arr[f"rate_{name}_stream"].mean(dtype=np.float64))
        assert r["stream_val"]["n_dense"]["0.2"] == int((arr[f"rate_{name}_stream"] >= 0.2).sum())
    if arm == "A1":  # both dense and sparse neurons exist, so the block shares below are not trivial
        assert 0 < res["rates"]["q"]["n_dense"]["0.2"] < res["rates"]["q"]["n_neurons"]


# ---------------------------------------------------------------------------- credit
@pytest.mark.parametrize("arm", ["A1", "A4"])
def test_credit_matches_one_link_at_a_time(run, arm):
    sess = run.sess
    g = sess.adapter.geometry
    res, arr = _load(sess, arm)
    c = res["credit"]
    links = _direct_links(run, arm)
    L = len(links)
    assert c["n_links"] == L == len(arr["link_doc"]) and not c["links_subsampled"] and c["n_link_records"] == L
    assert c["links_per_doc"] == pytest.approx(L / 5) and c["medians_over"] == "all_links"

    # per-link records: same links in the same order, same numbers
    for name, attr in (("link_doc", "doc"), ("link_head", "head"), ("link_t", "t"), ("link_s", "s")):
        assert arr[name].tolist() == [getattr(k, attr) for k in links], name
    for name, attr in (("link_weight", "weight"), ("link_dl", "dl"), ("link_total", "total"), ("link_abs", "abs"),
                       ("link_pos", "pos")):
        assert _close(arr[name], [getattr(k, attr) for k in links], rtol=1e-4, atol=1e-5), name
    for name, attr in (("link_n80", "n80"), ("link_nsuff", "nsuff")):  # counts: equal, except for a pair that
        gap = np.abs(arr[name] - np.array([getattr(k, attr) for k in links]))  # sits on the threshold itself
        assert gap.max() <= 1 and (gap > 0).mean() <= 0.02, name
    assert (arr["link_weight"] >= 0.3 - 1e-6).all() and (arr["link_t"] >= 8).all() and (arr["link_s"] >= 1).all()
    assert (arr["link_s"] <= arr["link_t"]).all()

    # credit accumulation: shares of every link land on its document, its head and the key head it reads
    Hq, Hk, M = g.n_q_heads, g.n_k_heads, 2 * g.d_head
    cq, ck, n = np.zeros((5, Hq, M)), np.zeros((5, Hk, M)), np.zeros((5, Hq), dtype=int)
    for k in links:
        cq[k.doc, k.head] += k.cq
        ck[k.doc, k.key_head] += k.ck
        n[k.doc, k.head] += 1
    assert np.array_equal(arr["n_links_doc_head"], n) and c["n_links_head"] == n.sum(0).tolist()
    assert _close(arr["credit_q_doc"], cq, rtol=1e-4, atol=1e-5)
    assert _close(arr["credit_k_doc"], ck, rtol=1e-4, atol=1e-5)

    # block sums with the dense sets of the primary window
    dense_q = torch.from_numpy(arr["rate_q"][0].astype(np.float64) >= 0.2)
    dense_k = torch.from_numpy(arr["rate_k"][0].astype(np.float64) >= 0.2)
    block = {"dd": [], "ds": [], "sd": [], "ss": []}
    for k in links:
        dq, dk = dense_q[k.head], dense_k[k.key_head]
        block["dd"].append(float(k.C[dq][:, dk].sum()))
        block["ds"].append(float(k.C[dq][:, ~dk].sum()))
        block["sd"].append(float(k.C[~dq][:, dk].sum()))
        block["ss"].append(float(k.C[~dq][:, ~dk].sum()))
    for key in ("dd", "ds", "sd"):
        assert _close(arr[f"link_{key}"], block[key], rtol=1e-4, atol=1e-5), key
    total = sum(k.total for k in links)
    for key in ("dd", "ds", "sd", "ss"):
        assert c["block_share"][key] == pytest.approx(sum(block[key]) / total, rel=1e-5, abs=1e-7), key
    assert sum(c["block_share"].values()) == pytest.approx(1.0, abs=1e-9)
    assert min(abs(v) for v in c["block_share"].values()) > 1e-3  # all four blocks are populated

    # aggregates over links
    dl = sum(k.dl for k in links)
    assert c["pair_share_ratio"] == pytest.approx(total / dl, rel=1e-6)
    assert c["pair_share_ratio"] == pytest.approx(
        arr["link_total"].sum(dtype=np.float64) / arr["link_dl"].sum(dtype=np.float64), rel=1e-5)
    t64, d64, a64 = (arr[k].astype(np.float64) for k in ("link_total", "link_dl", "link_abs"))
    assert c["pair_share_median"] == pytest.approx(np.median(t64 / d64))
    assert c["cancellation_median"] == pytest.approx(np.median(a64 / np.abs(t64)))
    assert c["cancellation_median"] == pytest.approx(np.median([k.abs / abs(k.total) for k in links]), rel=1e-5)
    assert c["cancellation_median"] >= 1.0
    assert c["n80_pos_median"] == np.median(arr["link_n80"])
    defined = arr["link_nsuff"] >= 0
    assert c["n_suff_undefined"] == int((~defined).sum()) == sum(k.total <= 0 for k in links)
    assert c["n_suff_net_median"] == np.median(arr["link_nsuff"][defined])
    for h in range(Hq):
        sel = arr["link_head"] == h
        assert sel.sum() == c["n_links_head"][h] > 0
        ph = c["per_head"]
        assert ph["cancellation_median"][h] == pytest.approx(np.median(a64[sel] / np.abs(t64[sel])))
        assert ph["n80_pos_median"][h] == np.median(arr["link_n80"][sel])
        assert ph["n_suff_net_median"][h] == np.median(arr["link_nsuff"][sel & defined])
        assert ph["pair_share_ratio"][h] == pytest.approx(
            sum(k.total for k in links if k.head == h) / sum(k.dl for k in links if k.head == h), rel=1e-6)

    # source summaries per side from the stored credit and the stored rates
    for side, direct in (("q", cq), ("k", ck)):
        s = c[side]
        p = arr[f"credit_{side}_doc"].sum(0, dtype=np.float64) / L
        rate = arr[f"rate_{side}"][0].astype(np.float64)
        assert s["n_links_no_credit"] == sum(1 for k in links if getattr(k, "c" + side).sum() == 0)
        assert p.sum() == pytest.approx(1.0 - s["n_links_no_credit"] / L, abs=1e-5)
        assert direct.sum() == pytest.approx(L - s["n_links_no_credit"], abs=1e-6)
        p = p / p.sum()
        for t in (0.1, 0.2, 0.5):
            assert s["dense_credit"][str(t)] == pytest.approx(p[rate >= t].sum(), abs=1e-6)
            for h in range(p.shape[0]):
                assert s["per_head"]["dense_credit"][str(t)][h] == pytest.approx(
                    p[h][rate[h] >= t].sum() / p[h].sum(), abs=1e-6)
        assert s["credit_weighted_rate"] == pytest.approx((p * rate).sum(), abs=1e-6)
        ordered = np.sort(p.ravel())[::-1]
        assert s["top10_share"] == pytest.approx(ordered[:10].sum(), abs=1e-6)
        assert s["n80_neurons"] == int(np.searchsorted(np.cumsum(ordered), 0.8 - 1e-9) + 1)
        assert s["median_rate_nonzero"] == pytest.approx(np.median(rate[rate > 0]))
        assert s["median_rate_nonzero"] == res["rates"][side]["median_nonzero"]
        assert 0.0 <= s["dense_credit"]["0.5"] <= s["dense_credit"]["0.2"] <= s["dense_credit"]["0.1"] <= 1.0 + 1e-12
        assert 0.05 < s["dense_credit"]["0.2"] < 0.95  # neither all nor none of the credit sits on dense neurons


def test_pairs_carry_the_whole_score_only_without_a_dense_path(run):
    plain, dense = _load(run.sess, "A1")[0]["credit"], _load(run.sess, "A4")[0]["credit"]
    for arm in ("IDENT", "A1"):
        links = _direct_links(run, arm)
        # without a dense path the pairs of a link sum to its centred score up to the float32
        # rounding of the scores: a tiny fraction of the scores of the query row, at any scale ...
        assert max(abs(k.total - k.dl) / k.max_score for k in links) < 1e-5
        # ... and identity_max_rel_err is that gap relative to |dl|, largest over the links
        expected = max(abs(k.total - k.dl) / max(abs(k.dl), 1e-6) for k in links)
        assert _load(run.sess, arm)[0]["credit"]["identity_max_rel_err"] == pytest.approx(expected, rel=1e-6)
    # a rounding diagnostic, not a bound on the pair arithmetic: it is largest where |dl| is small,
    # and a perturbed arm has native strong links with small |dl| (the identity arm has none)
    assert min(abs(k.dl) for k in _direct_links(run, "A1")) < 0.5 < min(abs(k.dl) for k in _direct_links(run, "IDENT"))
    assert plain["pair_share_ratio"] == pytest.approx(1.0, abs=1e-6)
    assert max(abs(v - 1.0) for v in plain["per_head"]["pair_share_ratio"]) < 1e-5
    assert dense["identity_max_rel_err"] is None
    assert abs(dense["pair_share_ratio"] - 1.0) > 1e-2 and abs(dense["pair_share_median"] - 1.0) > 1e-2
    # what the pairs do not carry is exactly the dense path: direct per-link residual is not zero
    links = _direct_links(run, "A4")
    assert np.median([abs(k.total - k.dl) for k in links]) > 1e-2


# ---------------------------------------------------------------------------- baselines
def test_baselines_match_direct_recomputation(run):
    sess = run.sess
    ad, model, ev = sess.adapter, sess.model, sess.cfg.eval
    Hq = ad.geometry.n_q_heads
    base = read_json(sess.paths.baselines_json)
    with np.load(sess.paths.baselines_npz) as f:
        arr = {k: f[k] for k in f.files}
    assert {k: (v.shape, v.dtype) for k, v in arr.items()} == {
        "surprisal": ((3, 5, 32), np.float32), "prior_entropy": ((3, 5, 32), np.float32),
        "strong_links_doc_head": ((3, 5, Hq), np.int32), "attn_entropy_doc_head": ((3, 5, Hq), np.float32),
        "kl_next_mean_abl_doc": ((5,), np.float32), "kl_next_uniform_doc": ((5,), np.float32),
        "kl_attn_uniform_doc": ((5,), np.float32), "noise_kl_next_doc": ((5,), np.float32)}
    assert base["n_docs"] == 5 and base["offsets"] == [0, 16, 32] and base["seq_len"] == 32
    assert "config_sha256" in base and "provenance" in base

    with torch.no_grad():  # mean attention output over ALL tokens of the held-out stream, one batch
        stream_out = ad.attend_native(ad.capture_x(model, sess.pool.stream_val_ids()))["out"]
        mean_out = stream_out.double().mean((0, 1)).float()
    T = 32
    log_steps = torch.arange(1, T + 1, dtype=torch.float64).log()
    for oi, off in enumerate([0, 16, 32]):
        ids = sess.pool.eval_windows(off)
        nat = measure.native_pass(model, ad, ids)
        sur, ent = measure.surprisal_and_prior_entropy(nat["logits"], ids)
        assert _close(arr["surprisal"][oi], sur.numpy(), rtol=1e-6, atol=1e-6)
        assert _close(arr["prior_entropy"][oi], ent.numpy(), rtol=1e-6, atol=1e-6)
        assert np.isnan(arr["surprisal"][oi][:, 0]).all() and not np.isnan(arr["surprisal"][oi][:, 1:]).any()
        ce = base["native"]["ce"][str(off)]
        assert ce == pytest.approx(float(measure.ce_from_logits(nat["logits"], ids).mean()), rel=1e-9)
        assert ce == pytest.approx(np.nanmean(arr["surprisal"][oi].astype(np.float64)), rel=1e-6)

        counts = _strong_links_by_definition(nat["logp"].double().exp(), ev).sum((2, 3)).numpy()  # [docs, heads]
        assert counts.sum() > 0 and np.array_equal(arr["strong_links_doc_head"][oi], counts)

        p = nat["logp"].double().exp()
        entropy = -torch.where(p > 0, p * p.log(), torch.zeros_like(p)).sum(-1)  # [docs, heads, T]
        assert _close(arr["attn_entropy_doc_head"][oi], entropy.mean(-1).numpy(), rtol=1e-5, atol=1e-6)

        with torch.no_grad(), ad.replaced(lambda x: mean_out.expand_as(x)):
            ablated = model(input_ids=ids).logits
        kl_abl = _kl(nat["logits"], ablated)
        assert base["mean_ablation"]["by_offset"][str(off)] == pytest.approx(float(kl_abl.mean()), rel=1e-4)
        if oi > 0:
            continue
        assert _close(arr["kl_next_mean_abl_doc"], kl_abl.mean(1).numpy())
        assert base["mean_ablation"]["kl_next"] == base["mean_ablation"]["by_offset"]["0"] > 1e-4
        # KL precision control: the first batch (3 documents), float32 against float64
        lp32, lq32 = torch.log_softmax(nat["logits"][:3], -1), torch.log_softmax(ablated[:3], -1)
        kl32, kl64 = float((lp32.exp() * (lp32 - lq32)).sum(-1).mean()), float(kl_abl[:3].mean())
        got32, got64 = base["kl_dtype"]["float32"], base["kl_dtype"]["float64"]
        assert got64 == pytest.approx(kl64, rel=1e-9) and got32 == pytest.approx(kl32, rel=1e-6)
        # each is the number its name says: nearer to its own direct value than to the other one
        assert kl32 != kl64 and abs(got32 - kl32) < abs(got32 - kl64) and abs(got64 - kl64) < abs(got64 - kl32)
        assert got32 == pytest.approx(got64, rel=1e-3)

        # uniform attention: KL(native || uniform over t+1 keys) = log(t+1) - entropy, exactly
        identity = (log_steps[None, None, :] - entropy).mean((1, 2)).numpy()
        assert _close(arr["kl_attn_uniform_doc"], identity, rtol=1e-5, atol=1e-7)
        assert _close(arr["kl_attn_uniform_doc"], log_steps.mean().item() - arr["attn_entropy_doc_head"][0].mean(1),
                      rtol=1e-5, atol=1e-6)
        uniform = torch.ones(T, T).tril() / torch.arange(1, T + 1)[:, None]
        with torch.no_grad(), ad.replaced(lambda x: ad.mix(uniform.expand(x.shape[0], Hq, T, T), ad.native_v(x))):
            flat = model(input_ids=ids).logits
        assert _close(arr["kl_next_uniform_doc"], _kl(nat["logits"], flat).mean(1).numpy())
        u = base["uniform_attention"]
        assert u["kl_attn"] == pytest.approx(arr["kl_attn_uniform_doc"].mean(dtype=np.float64), rel=1e-6)
        assert u["kl_next"] == pytest.approx(arr["kl_next_uniform_doc"].mean(dtype=np.float64), rel=1e-6)
        assert u["kl_attn"] > 0.05 and u["kl_next"] > 1e-5

        n = base["native"]
        assert n["strong_links_head"] == counts.sum(0).tolist()
        assert n["strong_links_per_doc"] == pytest.approx(counts.sum() / 5)
        assert n["strong_links_per_24_docs"] == pytest.approx(24 * counts.sum() / 5)

    noise = base["noise_floor"]
    assert noise["batch_sizes"] == [3, 2] and "skipped" not in noise
    assert 0 <= noise["kl_next_mean"] <= noise["kl_next_max"] < 1e-8 and abs(noise["kl_attn_mean"]) < 1e-8
    assert np.abs(arr["noise_kl_next_doc"]).max() < 1e-8
    assert noise["kl_next_mean"] == pytest.approx(arr["noise_kl_next_doc"].mean(dtype=np.float64), abs=1e-12)

    known = base["identity_known_answer"]
    assert abs(known["kl_next"]) < 1e-6 and abs(known["kl_attn"]) < 1e-6
    assert 0 <= known["identity_rel_err_q"] < 1e-4 and 0 <= known["identity_rel_err_k"] < 1e-4
    assert known["n_docs"] == 5 and known["n_calib_tokens"] == 6 * (32 - 4)  # stream positions >= calib_min_pos


def test_identity_known_answer_draws_a_fixed_subset_of_a_long_stream(tmp_path, tiny_neox, monkeypatch):
    """More calibration tokens than the limit: a reproducible random subset, kept in stream order."""
    sess = _session(tmp_path, "neox", tiny_neox, arms=[ArmSpec(name="A1", rate_cap=0.2)], batch_docs=2)
    ad = sess.adapter
    with torch.no_grad():  # every admissible row: positions >= calib_min_pos of the six stream sequences
        full = ad.capture_x(sess.model, sess.pool.stream_val_ids())[:, 4:].reshape(-1, ad.geometry.d_model)
    assert full.shape[0] == 6 * 28
    seen, seeds = [], []
    real = evaluate.fit_basis

    def spy(adapter, x, seed):
        seen.append(x.clone())
        seeds.append(seed)
        return real(adapter, x, seed=seed, max_iter=15)  # tiny random models never converge

    monkeypatch.setattr(evaluate, "fit_basis", spy)
    monkeypatch.setattr(evaluate, "IDENTITY_CALIB_TOKENS", 120)
    with precision.measurement_mode():
        first = evaluate._identity_known_answer(sess)
        second = evaluate._identity_known_answer(sess)
    assert first["n_calib_tokens"] == 120 and seen[0].shape == (120, ad.geometry.d_model)
    assert first["n_docs"] == 4  # the first 2 * batch_docs of the five documents
    assert torch.equal(seen[0], seen[1]) and first == second
    distance = (seen[0][:, None, :] - full[None, :, :]).abs().amax(-1)  # [kept, all rows]
    where = distance.argmin(1)
    assert distance.gather(1, where[:, None]).max() < 1e-5  # every kept row is a row of the stream ...
    assert (where[1:] > where[:-1]).all()  # ... each once, in stream order
    assert where.tolist() != list(range(120))  # and not simply the head of the stream
    drawn = torch.randperm(168, generator=torch.Generator().manual_seed(0))[:120]
    assert where.tolist() == sorted(drawn.tolist())  # the documented draw: generator seeded 0
    # the known answer does not depend on which tokens calibrate the basis
    assert abs(first["kl_next"]) < 1e-6 and abs(first["kl_attn"]) < 1e-6
    assert max(first["identity_rel_err_q"], first["identity_rel_err_k"]) < 1e-4

    monkeypatch.setattr(evaluate, "IDENTITY_CALIB_TOKENS", 168)  # exactly at the limit: every row
    with precision.measurement_mode():
        assert evaluate._identity_known_answer(sess)["n_calib_tokens"] == 168
    assert (seen[2] - full).abs().max() < 1e-5
    assert seeds == [0, 0, 0]  # the basis of the specification: fit_basis(adapter, x, seed=0)


def test_arm_evaluation_agrees_with_the_baselines(run):
    """The arms and the baselines see the same native strong links and the same native
    cross-entropy as a recomputation from the definitions: links from the native attention
    weights, cross-entropy from the model's own logits (all documents in one batch)."""
    sess = run.sess
    ad, model, ev = sess.adapter, sess.model, sess.cfg.eval
    base = read_json(sess.paths.baselines_json)
    with np.load(sess.paths.baselines_npz) as f:
        links_base = f["strong_links_doc_head"]
    for oi, off in enumerate(sess.cfg.data.eval_offsets):
        ids = sess.pool.eval_windows(off)
        with torch.no_grad():
            weight = ad.attend_native(ad.capture_x(model, ids))["logp"].double().exp()
            logits = model(input_ids=ids).logits.double()
        counts = _strong_links_by_definition(weight, ev).sum((2, 3)).numpy()  # [docs, heads]
        ce = float(-torch.log_softmax(logits[:, :-1], -1).gather(-1, ids[:, 1:, None]).mean())
        assert counts.sum() > (100 if oi == 0 else 0) and np.array_equal(links_base[oi], counts)
        assert base["native"]["ce"][str(off)] == pytest.approx(ce, rel=1e-6)
        for arm in ("IDENT", "A1", "A4", "LIN"):
            assert _load(sess, arm)[0]["fidelity"][str(off)]["ce_native"] == pytest.approx(ce, rel=1e-6)
        if oi == 0:
            assert base["native"]["strong_links_per_doc"] == pytest.approx(counts.sum() / 5)
            for arm in ("IDENT", "A1", "A4"):
                res, arr = _load(sess, arm)
                assert np.array_equal(arr["n_links_doc_head"], counts)  # the same native links in every arm
                assert res["credit"]["links_per_doc"] == pytest.approx(counts.sum() / 5)
    for arm in ("IDENT", "A1", "A4"):
        res = _load(sess, arm)[0]
        # the per-arm measurement does not depend on the batch composition either
        noise = res["noise_recheck"]
        assert noise["n_docs"] == 5 and noise["batch_sizes"] == [3, 2] and "skipped" not in noise
        assert max(noise["kl_next_max_abs_diff"], noise["kl_attn_max_abs_diff"]) < 1e-8
        assert noise["kl_next_mean_abs_diff"] <= noise["kl_next_max_abs_diff"]


# ---------------------------------------------------------------------------- planted cases
def test_noise_floor_pairs_documents_across_two_batch_compositions(tmp_path, tiny_neox, monkeypatch):
    """Plant a known dependence on the batch size and recover it document by document."""
    sess = _session(tmp_path, "neox", tiny_neox, arms=[ArmSpec(name="A1", rate_cap=0.2)])
    ad, ids = sess.adapter, sess.pool.eval_windows(0)
    clean = measure.native_pass(sess.model, ad, ids)

    def planted(logits, logp, batch):
        logits, logp = logits.clone(), logp.clone()
        logits[..., 0] += 2.0 * batch  # token 0 gets likelier with the batch size ...
        logp[..., 1:, 0] += 0.5 * batch  # ... and the sink gets more attention
        return logits, torch.log_softmax(logp, -1)

    real = measure.native_pass

    def fake(model, adapter, batch_ids):
        out = dict(real(model, adapter, batch_ids))
        out["logits"], out["logp"] = planted(out["logits"], out["logp"], batch_ids.shape[0])
        return out

    monkeypatch.setattr(measure, "native_pass", fake)
    kl_next, kl_attn = evaluate._noise_floor(sess, ids, 3, 2)
    assert kl_next.shape == (5, 32) and kl_attn.shape == (5,)
    for d in range(5):
        size_a, size_b = _batch_size_of(d, 3, 5), _batch_size_of(d, 2, 5)
        la, pa = planted(clean["logits"][d], clean["logp"][d], size_a)
        lb, pb = planted(clean["logits"][d], clean["logp"][d], size_b)
        assert _close(kl_next[d], _kl(la, lb).numpy(), rtol=1e-6, atol=1e-10)
        # (the kernel re-normalises the float32 patterns in float64, the definition here does not)
        assert kl_attn[d] == pytest.approx(float(_pattern_kl(pa, pb).mean()), rel=1e-4, abs=1e-10)
        assert (kl_next[d].max() > 1e-3) == (size_a != size_b)
    sizes = [(_batch_size_of(d, 3, 5), _batch_size_of(d, 2, 5)) for d in range(5)]
    assert sizes == [(3, 2), (3, 2), (3, 2), (2, 2), (2, 1)]

    # the stored summary of the baselines, measured under the same planted dependence
    noise = evaluate.run_baselines(sess)["noise_floor"]
    assert noise["batch_sizes"] == [3, 2] and "skipped" not in noise
    assert noise["kl_next_mean"] == pytest.approx(kl_next.mean(), rel=1e-9)
    assert noise["kl_next_max"] == pytest.approx(kl_next.max(), rel=1e-9) and kl_next.max() > kl_next.mean() > 1e-3
    assert noise["kl_attn_mean"] == pytest.approx(kl_attn.mean(), rel=1e-9) and kl_attn.mean() > 1e-4
    with np.load(sess.paths.baselines_npz) as f:
        assert _close(f["noise_kl_next_doc"], kl_next.mean(1), rtol=1e-6, atol=0.0)
    assert evaluate._segments(5, 3, 2) == [(0, 2), (2, 3), (3, 4), (4, 5)]
    assert evaluate._segments(16, 8, 5) == [(0, 5), (5, 8), (8, 10), (10, 15), (15, 16)]
    assert evaluate._segments(4, 8, 5) == [(0, 4)]


@pytest.mark.parametrize("batch_docs, noise_sizes", [(3, [3, 2]), (2, [2, 3])])
def test_noise_recheck_sees_a_planted_batch_dependence(tmp_path, tiny_neox, monkeypatch, batch_docs, noise_sizes):
    """The hooked model and the native pattern are made to depend on the batch size: the re-check
    reports exactly the differences of the per-document means between the two compositions."""
    spec = ArmSpec(name="A1", rate_cap=0.2)
    sess = _session(tmp_path, "neox", tiny_neox, arms=[spec], batch_docs=batch_docs, noise_batch_sizes=noise_sizes)
    folded = make_arm_weights(sess, 0, spec)
    ad, ids = sess.adapter, sess.pool.eval_windows(0)
    real_logits, real_native = measure.logits_with, measure.native_pass
    clean = real_native(sess.model, ad, ids)
    replaced = real_logits(sess.model, ad, ids, lambda x: folded.attend(ad, x)["out"])
    with torch.no_grad():
        replaced_logp = folded.attend(ad, clean["x"])["logp"]

    def tilt(logp, batch):  # the sink gets more attention with the batch size
        logp = logp.clone()
        logp[..., 1:, 0] += 0.5 * batch
        return torch.log_softmax(logp, -1)

    def fake_logits(model, adapter, batch_ids, out_fn):  # token 0 gets likelier with the batch size
        logits = real_logits(model, adapter, batch_ids, out_fn).clone()
        logits[..., 0] += 1.5 * batch_ids.shape[0]
        return logits

    def fake_native(model, adapter, batch_ids):
        out = dict(real_native(model, adapter, batch_ids))
        out["logp"] = tilt(out["logp"], batch_ids.shape[0])
        return out

    monkeypatch.setattr(measure, "logits_with", fake_logits)
    monkeypatch.setattr(measure, "native_pass", fake_native)
    noise = evaluate.evaluate_arm(sess, 0, "A1")["noise_recheck"]

    def kl_next_doc(d, batch):
        q = replaced[d].clone()
        q[:, 0] += 1.5 * batch
        return float(_kl(clean["logits"][d], q).mean())

    def kl_attn_doc(d, batch):
        return float(_pattern_kl(tilt(clean["logp"][d], batch), replaced_logp[d]).mean())

    # the first pass cuts all five documents into batches of batch_docs, the re-check the first n
    n = min(2 * batch_docs, 5)
    sizes = [(_batch_size_of(d, batch_docs, 5), _batch_size_of(d, noise_sizes[1], n)) for d in range(n)]
    assert sizes == {3: [(3, 2), (3, 2), (3, 2), (2, 2), (2, 1)], 2: [(2, 3), (2, 3), (2, 3), (2, 1)]}[batch_docs]
    d_next = [abs(kl_next_doc(d, a) - kl_next_doc(d, b)) for d, (a, b) in enumerate(sizes)]
    d_attn = [abs(kl_attn_doc(d, a) - kl_attn_doc(d, b)) for d, (a, b) in enumerate(sizes)]
    assert noise["n_docs"] == n and noise["batch_sizes"] == [batch_docs, noise_sizes[1]] and "skipped" not in noise
    assert noise["kl_next_max_abs_diff"] == pytest.approx(max(d_next), rel=1e-6) and max(d_next) > 1e-2
    assert noise["kl_next_mean_abs_diff"] == pytest.approx(sum(d_next) / n, rel=1e-6)
    assert noise["kl_attn_max_abs_diff"] == pytest.approx(max(d_attn), rel=1e-3, abs=1e-6) and max(d_attn) > 1e-2
    assert noise["kl_attn_mean_abs_diff"] == pytest.approx(sum(d_attn) / n, rel=1e-3, abs=1e-6)
    assert all(d_next[d] == 0.0 for d, (a, b) in enumerate(sizes) if a == b)  # same batch size, same number


def test_identical_batch_compositions_are_recorded_not_measured(tmp_path, tiny_neox):
    """Two batch sizes that cut the documents the same way cannot show batch dependence."""
    spec = ArmSpec(name="A1", rate_cap=0.2)
    sess = _session(tmp_path, "neox", tiny_neox, arms=[spec], batch_docs=8, noise_batch_sizes=[8, 5])
    make_arm_weights(sess, 0, spec)
    base = evaluate.run_baselines(sess)  # five documents: one batch either way
    noise = base["noise_floor"]
    assert noise["skipped"] and noise["batch_sizes"] == [8, 5]
    assert all(math.isnan(as_float(noise[k])) for k in ("kl_next_mean", "kl_next_max", "kl_attn_mean"))
    with np.load(sess.paths.baselines_npz) as f:
        assert np.isnan(f["noise_kl_next_doc"]).all()
    again = evaluate.evaluate_arm(sess, 0, "A1")["noise_recheck"]
    assert again["skipped"] and again["n_docs"] == 5 and again["batch_sizes"] == [8, 5]
    assert all(math.isnan(as_float(again[k])) for k in again if k.endswith("_diff")) and len(again) == 7


def test_shard_clusters_of_planted_decoders():
    e = torch.eye(6)
    turn = lambda deg: math.cos(math.radians(deg)) * e[0] + math.sin(math.radians(deg)) * e[1]  # noqa: E731
    dec = torch.zeros(2, 8, 6)
    # head 0: neurons 6 and 2 are parallel (different length); 1 - 4 - 7 form a chain whose ends are
    # 50 degrees apart (cosine 0.64) but each 25 degrees (cosine 0.906) from the middle; 3 is the
    # negative of 2 (cosine -1); 0 is alone; 5 has a zero decoder
    dec[0, 2], dec[0, 6], dec[0, 3] = e[2], 5.0 * e[2], -e[2]
    dec[0, 1], dec[0, 4], dec[0, 7] = turn(0), turn(25), turn(50)
    dec[0, 0] = e[5]
    # head 1: no two rows within the threshold
    dec[1, :6] = e
    dec[1, 6], dec[1, 7] = e[0] + e[1], e[2] - e[3]  # cosine 0.707 with their neighbours
    ids = evaluate.shard_clusters(dec, 0.9)
    assert ids.dtype == np.int16 and ids.shape == (2, 8)
    assert ids[0].tolist() == [-1, 0, 1, -1, 0, -1, 1, 0]  # numbered by smallest member: {1,4,7} then {2,6}
    assert (ids[1] == -1).all()
    assert evaluate.shard_clusters(dec, 0.95)[0].tolist() == [-1, -1, 0, -1, -1, -1, 0, -1]  # the chain breaks
    assert evaluate.shard_clusters(dec, 1.0)[0].tolist() == [-1, -1, 0, -1, -1, -1, 0, -1]  # cosine == threshold
    assert evaluate.shard_clusters(dec, 0.6)[0].tolist() == [-1, 0, 1, -1, 0, -1, 1, 0]
    # at 0.7 head 1 has {0, 1, 6} and {2, 7}; neuron 3 points away from neuron 7 (cosine -0.707)
    assert evaluate.shard_clusters(dec, 0.7)[1].tolist() == [0, 0, 1, -1, -1, -1, 0, 1]


@pytest.mark.parametrize("arch", ARCHS)
def test_shard_cluster_is_found_with_its_union_rate(arch, tmp_path, tiny_neox, tiny_qwen):
    """Planted shards: sparse neurons of one head that write the same direction and, taken
    together, fire densely - and, on the query side, a second cluster of rarely firing neurons
    in the same head."""
    spec = ArmSpec(name="A1", rate_cap=0.2)
    sess = _session(tmp_path, arch, tiny_neox if arch == "neox" else tiny_qwen, arms=[spec])
    folded = make_arm_weights(sess, 0, spec, save=False)
    x = sess.adapter.capture_x(sess.model, sess.pool.eval_windows(0))
    one_token = 1.0 / (5 * 32) + 1e-7
    planted = {}
    for name, side, head, size in (("q", folded.q, 1, 2), ("k", folded.k, folded.k.n_heads - 1, 3)):
        fired = side.acts(x)[:, :, head] > 0  # [docs, T, M]; firing does not depend on the decoder
        rate = fired.float().mean((0, 1))
        groups = [sorted([int(i) for i in torch.argsort(rate, descending=True) if rate[i] < 0.19][:size])]
        if name == "q":  # the two neurons that fire least, but fire
            groups.append(sorted([int(i) for i in torch.argsort(rate) if rate[i] > 0 and int(i) not in groups[0]][:2]))
        for members in groups:
            for m in members[1:]:  # the same direction as the first member, another length
                side.dec[head, m] = (1.0 + m) * side.dec[head, members[0]]
        planted[name] = (side, head, [(tuple(g), float(fired[:, :, g].any(-1).float().mean())) for g in groups])
    _store(sess, "A1", folded)
    res = evaluate.evaluate_arm(sess, 0, "A1")
    _, arr = _load(sess, "A1")

    for name, (side, head, groups) in planted.items():
        ids, union = arr[f"cluster_{name}"], arr[f"cluster_{name}_union"]
        # the partition equals an independent union-find over the decoder cosines
        unit = torch.nn.functional.normalize(side.dec.double(), dim=-1)
        clusters = []
        for h in range(side.n_heads):
            parent = list(range(side.n_neurons))

            def find(i):
                while parent[i] != i:
                    i = parent[i]
                return i

            for i, j in (unit[h] @ unit[h].T >= 0.9).nonzero().tolist():
                parent[find(i)] = find(j)
            found_groups = {}
            for i in range(side.n_neurons):
                found_groups.setdefault(find(i), []).append(i)
            expected = sorted(tuple(v) for v in found_groups.values() if len(v) > 1)
            found = [tuple(np.flatnonzero(ids[h] == c).tolist()) for c in range(ids[h].max() + 1)]
            assert found == expected, (name, h)  # also: numbered in the order of their smallest member
            assert (ids[h] >= -1).all() and ((ids[h] == -1).sum() + sum(len(v) for v in expected)) == side.n_neurons
            clusters.append(expected)
        assert sorted(clusters[head]) == sorted(members for members, _ in groups)  # exactly the planted ones

        # union firing rate of a cluster: tokens on which ANY member fires
        for members, direct_union in groups:
            cid = ids[head, members[0]]
            assert union[head, cid] == pytest.approx(direct_union, abs=one_token)
            rates = arr[f"rate_{name}"][0, head, list(members)]
            assert rates.max() < union[head, cid] <= rates.sum() + 1e-6  # more than each member, at most all together
        members, _ = groups[0]
        rates = arr[f"rate_{name}"][0, head, list(members)]
        assert (rates < 0.2).all() and union[head, ids[head, members[0]]] >= 0.2  # sparse shards, dense as a whole

        n_head = [len(v) for v in clusters]
        assert union.shape == (side.n_heads, max(n_head)) and union.dtype == np.float32
        for h in range(side.n_heads):  # NaN beyond a head's own clusters, measured values inside
            assert not np.isnan(union[h, :n_head[h]]).any() and np.isnan(union[h, n_head[h]:]).all()
        s = res["shards"][name]
        assert s["n_clusters"] == sum(n_head) >= len(groups) and s["per_head"]["n_clusters"] == n_head
        assert s["max_union_rate"] == pytest.approx(float(np.nanmax(union)))
        dense = np.nan_to_num(union.astype(np.float64), nan=-1.0) >= 0.2
        assert s["n_dense_union"] == int(dense.sum()) >= 1 and s["per_head"]["n_dense_union"] == dense.sum(1).tolist()
        assert s["per_head"]["n_dense_union"][head] >= 1
        assert s["cos_threshold"] == 0.9 and s["dense_threshold"] == 0.2
        # the clusters do not change what a neuron's own rate is
        n_dense_head = res["rates"][name]["per_head"]["n_dense"]["0.2"][head]
        assert n_dense_head == int((arr[f"rate_{name}"][0, head].astype(np.float64) >= 0.2).sum())
    # two clusters of one head with different union rates: the summary holds the larger one, and one is dense
    union_q = arr["cluster_q_union"]
    assert res["shards"]["q"]["per_head"]["n_clusters"][1] == 2 and np.nanmax(union_q) > np.nanmin(union_q) + 0.05
    assert res["shards"]["q"]["n_dense_union"] == 1 and res["shards"]["q"]["max_union_rate"] >= 0.2


def test_a_rate_exactly_at_the_dense_threshold_is_dense(tmp_path, tiny_neox):
    """Rates are multiples of 1/160 here, and 0.25 = 40/160 is exact in float32 and float64.  A
    query neuron that fires on exactly 40 of the 160 tokens, and its twin (same firing, decoder
    in the same direction), are dense under the threshold 0.25 (">= tau", SPEC section 3): in
    the block sums of every link and, as a shard cluster with union rate 0.25, in the union count."""
    spec = ArmSpec(name="A1", rate_cap=0.2)
    sess = _session(tmp_path, "neox", tiny_neox, arms=[spec], dense_thresholds=[0.1, 0.25, 0.5], dense_primary=0.25)
    folded = make_arm_weights(sess, 0, spec, save=False)
    side, head = folded.q, 1
    with torch.no_grad():
        x = sess.adapter.capture_x(sess.model, sess.pool.eval_windows(0))
        pre = torch.einsum("btd,md->btm", x, side.W[head]).reshape(-1, side.n_neurons).double()  # [160, M], no bias
    top = pre.sort(0, descending=True).values
    m = int((top[39] - top[40]).argmax())  # a threshold halfway between its 40th and 41st largest
    assert top[39, m] - top[40, m] > 1e-3
    twin = (m + 1) % side.n_neurons
    side.b[head, m] = side.b[head, twin] = -float(top[39, m] + top[40, m]) / 2
    side.W[head, twin] = side.W[head, m]
    side.dec[head, twin] = 2.0 * side.dec[head, m]
    _store(sess, "A1", folded)
    res = evaluate.evaluate_arm(sess, 0, "A1")
    _, arr = _load(sess, "A1")
    rate_q, rate_k = (arr[f"rate_{s}"][0].astype(np.float64) for s in ("q", "k"))
    assert rate_q[head, m] == rate_q[head, twin] == 0.25
    assert res["rates"]["q"]["n_dense"]["0.25"] == int((rate_q >= 0.25).sum())

    # block sums of every link against the definitions, with the planted pair in the dense set ...
    links = _links_by_definition(sess, _folded(sess, "A1"))
    dense_q, dense_k = torch.from_numpy(rate_q >= 0.25), torch.from_numpy(rate_k >= 0.25)

    def blocks(dq):
        return {key: [float(k.C[dq[k.head] == rows][:, dense_k[k.key_head] == cols].sum()) for k in links]
                for key, rows, cols in (("dd", True, True), ("ds", True, False), ("sd", False, True))}

    for key, expected in blocks(dense_q).items():
        assert _close(arr[f"link_{key}"], expected, rtol=1e-4, atol=1e-5), key
    # ... where it carries part of the score: outside the dense set the sums would differ
    outside = dense_q.clone()
    outside[head, [m, twin]] = False
    moved = np.abs(np.array(blocks(outside)["ds"]) - arr["link_ds"])
    assert moved.max() > 1e-2

    # the planted cluster: the two neurons, firing together on exactly 40 tokens
    cid = arr["cluster_q"][head, m]
    assert cid >= 0 and arr["cluster_q"][head, twin] == cid and (arr["cluster_q"][head] == cid).sum() == 2
    union = arr["cluster_q_union"].astype(np.float64)
    assert union[head, cid] == 0.25
    shards = res["shards"]["q"]
    assert shards["n_dense_union"] == int((np.nan_to_num(union, nan=-1.0) >= 0.25).sum()) >= 1
    assert shards["per_head"]["n_dense_union"][head] == int((np.nan_to_num(union[head], nan=-1.0) >= 0.25).sum())


def test_links_without_any_pair_are_counted_not_hidden(tmp_path, tiny_neox):
    """A head whose query neurons never fire: its links have an all-zero pair matrix."""
    spec = ArmSpec(name="A1", rate_cap=0.2)
    sess = _session(tmp_path, "neox", tiny_neox, arms=[spec])
    folded = make_arm_weights(sess, 0, spec, save=False)
    folded.q.b[2] = -1e3
    _store(sess, "A1", folded)
    res = evaluate.evaluate_arm(sess, 0, "A1")
    _, arr = _load(sess, "A1")
    c = res["credit"]
    silent = arr["link_head"] == 2
    n_silent = int(silent.sum())
    assert n_silent == c["n_links_head"][2] > 0
    assert (arr["rate_q"][:, 2] == 0).all() and res["rates"]["q"]["n_dead"] >= 32
    assert res["rates"]["q"]["per_head"]["mean"][2] == 0.0
    for name, value in (("link_total", 0), ("link_abs", 0), ("link_pos", 0), ("link_dl", 0), ("link_n80", 0),
                        ("link_nsuff", -1), ("link_dd", 0), ("link_ds", 0), ("link_sd", 0)):
        assert (arr[name][silent] == value).all(), name  # zero queries: uniform attention, centred score 0
    assert c["q"]["n_links_no_credit"] == n_silent == c["k"]["n_links_no_credit"]
    assert arr["credit_q_doc"][:, 2].sum() == 0 and arr["credit_k_doc"][:, 2].sum() == 0
    L = c["n_links"]
    assert arr["credit_q_doc"].sum(dtype=np.float64) / L == pytest.approx(1.0 - n_silent / L, abs=1e-5)
    # undefined per-head quantities are NaN, never zero
    ph = c["per_head"]
    assert all(math.isnan(as_float(ph[k][2])) for k in ("cancellation_median", "n_suff_net_median", "pair_share_ratio"))
    assert ph["n80_pos_median"][2] == 0.0  # zero pairs reach 80 % of a zero positive mass (kernel definition)
    assert all(math.isnan(as_float(c[s]["per_head"]["dense_credit"]["0.2"][2])) for s in ("q", "k"))
    assert all(not math.isnan(as_float(ph["cancellation_median"][h])) for h in (0, 1, 3))
    # pooled summaries stay those of a distribution over the links that have credit
    assert c["n_suff_undefined"] >= n_silent and c["identity_max_rel_err"] < 1e-3
    live = ~silent
    assert c["cancellation_median"] == pytest.approx(
        np.median(arr["link_abs"][live].astype(np.float64) / np.abs(arr["link_total"][live].astype(np.float64))))
    p = arr["credit_q_doc"].sum(0, dtype=np.float64)
    assert c["q"]["dense_credit"]["0.2"] == pytest.approx(p[arr["rate_q"][0] >= 0.2].sum() / p.sum(), abs=1e-6)
    r0 = arr["rate_q"][0].astype(np.float64)  # the median firing rate is that of the neurons that fire at all
    assert c["q"]["median_rate_nonzero"] == pytest.approx(np.median(r0[r0 > 0]))
    assert np.median(r0) < np.median(r0[r0 > 0])


@pytest.mark.parametrize("arch, heads", [("neox", (2,)), ("qwen", (0, 1))])
def test_key_tensors_are_not_carried_over_to_the_next_document(arch, heads, tmp_path, tiny_neox, tiny_qwen,
                                                               monkeypatch):
    """Only links of query heads that read ONE key head: consecutive groups of links then have
    the same key head in different documents.  Without a dense path the pairs of a link sum to
    its centred score - with the key vectors of another document they would not."""
    spec = ArmSpec(name="A1", rate_cap=0.2)
    sess = _session(tmp_path, arch, tiny_neox if arch == "neox" else tiny_qwen, arms=[spec])
    make_arm_weights(sess, 0, spec)
    assert len({sess.adapter.geometry.q_to_k[h] for h in heads}) == 1
    real = measure.strong_links

    def only(logp, *settings):
        links = real(logp, *settings)
        return links[torch.isin(links[:, 1], torch.tensor(heads))]

    monkeypatch.setattr(measure, "strong_links", only)
    res = evaluate.evaluate_arm(sess, 0, "A1")
    _, arr = _load(sess, "A1")
    c = res["credit"]
    assert set(arr["link_head"].tolist()) == set(heads) and set(arr["link_doc"].tolist()) == {0, 1, 2, 3, 4}
    assert [n > 0 for n in c["n_links_head"]] == [h in heads for h in range(len(c["n_links_head"]))]
    assert c["identity_max_rel_err"] < 1e-3 and c["pair_share_ratio"] == pytest.approx(1.0, abs=1e-6)
    assert _close(arr["link_total"], arr["link_dl"], rtol=1e-3, atol=1e-5)


@pytest.mark.parametrize("shift", [100.0, None])
def test_identity_error_is_the_largest_relative_gap_over_links(tmp_path, tiny_neox, monkeypatch, shift):
    """Plant a known gap between the pair sums and the centred score: every centred score is
    shifted by a constant, or (``None``) is exactly zero, where the floor of the denominator
    takes over."""
    spec = ArmSpec(name="A1", rate_cap=0.2)
    sess = _session(tmp_path, "neox", tiny_neox, arms=[spec])
    make_arm_weights(sess, 0, spec)
    real = credit.centred_logit

    def planted(scores, t_idx, s_idx):
        dl = real(scores, t_idx, s_idx)
        return torch.zeros_like(dl) if shift is None else dl + shift

    monkeypatch.setattr(credit, "centred_logit", planted)
    c = evaluate.evaluate_arm(sess, 0, "A1")["credit"]
    _, arr = _load(sess, "A1")
    # the expected numbers from the definitions: pair sums and centred scores recomputed link by link
    links = _links_by_definition(sess, _folded(sess, "A1"))
    total = np.array([k.total for k in links])
    dl = np.zeros(len(links)) if shift is None else np.array([k.dl for k in links]) + shift
    gap = np.abs(total - dl) / np.maximum(np.abs(dl), 1e-6)
    assert c["n_links"] == len(gap) > 100 and _close(arr["link_dl"], dl, rtol=1e-6, atol=1e-5)
    assert as_float(c["identity_max_rel_err"]) == pytest.approx(gap.max(), rel=1e-6)
    assert gap.max() > 1.005 * np.median(gap)  # the largest gap, not a typical one
    if shift is None:
        assert gap.max() == pytest.approx(np.abs(total).max() * 1e6, rel=1e-12)  # the floor of the denominator
        assert math.isinf(as_float(c["pair_share_ratio"]))  # recorded, not hidden
    else:
        assert c["pair_share_ratio"] == pytest.approx(total.sum() / dl.sum(), rel=1e-6) and c["pair_share_ratio"] < 0.2


def test_arm_without_dense_neurons_has_no_block_shares(tmp_path, tiny_neox):
    spec = ArmSpec(name="A1", rate_cap=0.2)
    sess = _session(tmp_path, "neox", tiny_neox, arms=[spec])
    folded = make_arm_weights(sess, 0, spec, save=False)
    folded.q.b.sub_(2.0)  # thresholds far out: every neuron fires rarely
    folded.k.b.sub_(2.0)
    _store(sess, "A1", folded)
    res = evaluate.evaluate_arm(sess, 0, "A1")
    _, arr = _load(sess, "A1")
    assert res["rates"]["q"]["n_dense"]["0.2"] == 0 == res["rates"]["k"]["n_dense"]["0.2"]
    assert 0 < res["rates"]["q"]["max"] < 0.2
    c = res["credit"]
    assert c["block_share"] is None and c["n_links"] == len(arr["link_dd"]) > 0
    assert all(np.isnan(arr[k]).all() for k in ("link_dd", "link_ds", "link_sd"))
    assert not np.isnan(arr["link_total"]).any()
    assert c["q"]["dense_credit"]["0.2"] == 0.0 and c["q"]["dense_credit"]["0.1"] >= 0.0


def test_link_cap_subsamples_the_records_but_not_the_aggregates(tmp_path, tiny_qwen):
    spec = ArmSpec(name="A1", rate_cap=0.2)
    full = _session(tmp_path / "full", "qwen", tiny_qwen, arms=[spec], name="full")
    capped = _session(tmp_path / "capped", "qwen", tiny_qwen, arms=[spec], name="capped", max_link_records=60)
    folded = make_arm_weights(full, 0, spec)
    _store(capped, "A1", folded)  # the very same weights
    assert all(torch.equal(v, _folded(full, "A1").state()[k]) and torch.equal(v, _folded(capped, "A1").state()[k])
               for k, v in folded.state().items())
    a, b = evaluate.evaluate_arm(full, 0, "A1")["credit"], evaluate.evaluate_arm(capped, 0, "A1")["credit"]
    arr_a, arr_b = _load(full, "A1")[1], _load(capped, "A1")[1]
    assert a["n_links"] == b["n_links"] > 400
    assert (a["links_subsampled"], a["n_link_records"], a["medians_over"]) == (False, a["n_links"], "all_links")
    assert (b["links_subsampled"], b["n_link_records"], b["medians_over"]) == (True, 60, "kept_subset")
    # everything that is not a median over links still uses all links
    for key in ("n_links_head", "links_per_doc", "pair_share_ratio", "identity_max_rel_err", "n_suff_undefined",
                "block_share", "q", "k"):
        assert a[key] == b[key], key
    assert a["per_head"]["pair_share_ratio"] == b["per_head"]["pair_share_ratio"]
    for key in ("credit_q_doc", "credit_k_doc", "n_links_doc_head", "rate_q"):
        assert np.array_equal(arr_a[key], arr_b[key]), key
    # the kept records are 60 distinct records of the full list, in the same order
    def ident(arr):
        return list(zip(*(arr[k].tolist() for k in ("link_doc", "link_head", "link_t", "link_s"))))

    all_links, kept = ident(arr_a), ident(arr_b)
    where = [all_links.index(k) for k in kept]
    assert len(kept) == 60 == len(set(where)) and where == sorted(where)
    for key in evaluate.LINK_DTYPES:
        assert np.array_equal(arr_a[key][where], arr_b[key], equal_nan=True), key
    assert len(set(arr_b["link_doc"].tolist())) == 5  # a uniform draw of 60 from ~500 reaches every document
    # medians are those of the kept records
    assert b["n80_pos_median"] == np.median(arr_b["link_n80"])
    assert b["cancellation_median"] == pytest.approx(
        np.median(arr_b["link_abs"].astype(np.float64) / np.abs(arr_b["link_total"].astype(np.float64))))
    # and the draw is reproducible
    evaluate.evaluate_arm(capped, 0, "A1", force=True)
    assert np.array_equal(_load(capped, "A1")[1]["link_t"], arr_b["link_t"])


def test_credit_pass_keeps_one_rotary_table(tmp_path, tiny_qwen, monkeypatch):
    """The credit kernels rotate every chunk of links at its own query positions.  No float64
    rotary table per distinct length may be built, nor left in the session's adapter (up to
    seq_len of them, about 1 GB for Qwen3-1.7B): one table of seq_len positions, sliced, gives
    the very same numbers, whether the kernels get ``_credit_adapter``'s copy or the session's
    adapter itself (which keeps one table per dtype and device)."""
    spec = ArmSpec(name="A1", rate_cap=0.2)
    sess = _session(tmp_path, "qwen", tiny_qwen, arms=[spec], link_chunk=5)  # chunks end at many positions
    make_arm_weights(sess, 0, spec)
    ad = sess.adapter
    real = type(ad)._build_rope_tables
    built = []

    def spy(self, T, dtype):
        built.append((T, dtype, self is ad))
        return real(self, T, dtype)

    monkeypatch.setattr(type(ad), "_build_rope_tables", spy)
    first = evaluate.evaluate_arm(sess, 0, "A1")
    assert first["credit"]["n_links"] > 100
    assert [(T, own) for T, dtype, own in built if dtype == torch.float64] == [(32, False)]
    assert all(cos.dtype != torch.float64 for cos, _ in ad._rope_cache.values())
    stored = _load(sess, "A1")[1]

    # the session's adapter itself (what the kernels see without ``_credit_adapter``): one table as well
    built.clear()
    monkeypatch.setattr(evaluate, "_credit_adapter", lambda adapter, T: adapter)
    again = evaluate.evaluate_arm(sess, 0, "A1", force=True)
    assert [(T, own) for T, dtype, own in built if dtype == torch.float64] == [(32, True)]
    assert [tuple(cos.shape) for cos, _ in ad._rope_cache.values() if cos.dtype == torch.float64] == [(32, 16)]
    assert again["credit"] == first["credit"]
    for key in [*evaluate.LINK_DTYPES, "credit_q_doc", "credit_k_doc"]:
        assert np.array_equal(_load(sess, "A1")[1][key], stored[key], equal_nan=True), key


# ---------------------------------------------------------------------------- plumbing
def test_second_run_skips_and_force_recomputes(tmp_path, tiny_neox, monkeypatch, precision_sandbox):
    arms = [ArmSpec(name="A1", rate_cap=0.2), ArmSpec(name="LIN", activation="identity", init="random", rate_cap=None)]
    sess = _session(tmp_path, "neox", tiny_neox, arms=arms)
    for spec in arms:
        make_arm_weights(sess, 0, spec)
    paths = sess.paths
    files = [paths.baselines_json, paths.baselines_npz, paths.eval_json(0, "A1"), paths.eval_npz(0, "A1"),
             paths.eval_json(0, "LIN"), paths.eval_npz(0, "LIN")]
    identity = lambda: [(f.stat().st_ino, f.stat().st_mtime_ns, f.read_bytes()) for f in files]  # noqa: E731

    # IEEE float32 products and no gradients inside every model pass, whatever the process had set
    # (here "medium": bfloat16 products on CPU, TF32 on CUDA), and everything restored afterwards
    seen = []
    real = measure.native_pass

    def spy(model, adapter, ids):
        seen.append((*_precision_view(), _backend_precision()[:2], _cpu_matmul_error() < 1e-3, torch.is_grad_enabled()))
        return real(model, adapter, ids)

    monkeypatch.setattr(measure, "native_pass", spy)
    torch.set_float32_matmul_precision("medium")
    torch.backends.cudnn.allow_tf32 = True
    before = (_precision_view(), _backend_precision())
    assert before[0] == (True, True, "medium")
    first = evaluate.run_evaluation(sess)
    assert (_precision_view(), _backend_precision()) == before
    ieee = ("ieee", "ieee") if _backend_precision()[0] is not None else (None, None)
    assert len(seen) > 20 and set(seen) == {(False, False, "highest", ieee, True, False)}
    monkeypatch.setattr(measure, "native_pass", real)

    assert first == {"evaluated": [[0, "A1"], [0, "LIN"]], "skipped": [], "missing_weights": []}
    one = identity()
    stored = read_json(paths.eval_json(0, "A1"))
    assert evaluate.run_evaluation(sess) == {"evaluated": [], "skipped": [[0, "A1"], [0, "LIN"]], "missing_weights": []}
    assert identity() == one and evaluate.evaluate_arm(sess, 0, "A1") == stored
    assert evaluate.run_baselines(sess) == read_json(paths.baselines_json)
    assert evaluate.run_evaluation(sess, arms=["LIN"], seeds=[0]) == {"evaluated": [], "skipped": [[0, "LIN"]],
                                                                    "missing_weights": []}
    assert evaluate.run_evaluation(sess, force=True, arms=["LIN"]) == {"evaluated": [[0, "LIN"]], "skipped": [],
                                                                     "missing_weights": []}
    two = identity()
    # force on one arm: the baselines and that arm are written again, the other arm is left alone
    assert [x[:2] != y[:2] for x, y in zip(one, two)] == [True, True, False, False, True, True]
    third = evaluate.run_evaluation(sess, force=True)
    assert third == first
    three = identity()
    assert all(x[:2] != y[:2] for x, y in zip(two, three))  # every file was written again
    again = read_json(paths.eval_json(0, "A1"))
    for key in ("fidelity", "rates", "credit", "shards", "noise_recheck", "weights_sha256"):
        assert again[key] == stored[key], key  # and the measurement is deterministic
    with pytest.raises(ValueError, match="unknown arms"):
        evaluate.run_evaluation(sess, arms=["A9"])


def test_result_computed_from_other_inputs_is_refused(tmp_path, tiny_neox):
    spec = ArmSpec(name="A1", rate_cap=0.2)
    sess = _session(tmp_path, "neox", tiny_neox, arms=[spec])
    make_arm_weights(sess, 0, spec)
    old = evaluate.evaluate_arm(sess, 0, "A1")
    base = evaluate.run_baselines(sess)

    make_arm_weights(sess, 0, spec, perturb=0.1)  # "retrained": other weights in the same place
    with pytest.raises(RuntimeError, match="weights_sha256 differ.*force=True"):
        evaluate.evaluate_arm(sess, 0, "A1")
    with pytest.raises(RuntimeError, match="force=True"):
        evaluate.run_evaluation(sess)
    assert read_json(sess.paths.eval_json(0, "A1")) == old  # nothing was overwritten
    new = evaluate.evaluate_arm(sess, 0, "A1", force=True)
    assert new["weights_sha256"] == sha256_file(sess.paths.weights(0, "A1")) != old["weights_sha256"]
    assert new["fidelity"]["0"]["kl_attn"] != old["fidelity"]["0"]["kl_attn"]
    assert evaluate.evaluate_arm(sess, 0, "A1") == new
    assert evaluate.run_baselines(sess) == base  # the baselines do not depend on the weights

    sess.pool.manifest["content_sha256"] = {"eval_docs": "0" * 64}  # another token pool behind the same paths
    for call in (lambda: evaluate.run_baselines(sess), lambda: evaluate.evaluate_arm(sess, 0, "A1"),
                 lambda: evaluate.run_evaluation(sess)):
        with pytest.raises(RuntimeError, match="pool_sha256 differ.*force=True"):
            call()
    assert read_json(sess.paths.baselines_json) == base
    assert evaluate.run_evaluation(sess, force=True) == {"evaluated": [[0, "A1"]], "skipped": [], "missing_weights": []}
    assert read_json(sess.paths.baselines_json)["pool_sha256"] == {"eval_docs": "0" * 64}
    assert evaluate.run_evaluation(sess) == {"evaluated": [], "skipped": [[0, "A1"]], "missing_weights": []}

    sess.cfg.eval.link_min_weight = 0.31  # another config
    with pytest.raises(RuntimeError, match="config_sha256 differ.*force=True"):
        evaluate.run_baselines(sess)
    with pytest.raises(RuntimeError, match="config_sha256 differ.*force=True"):
        evaluate.evaluate_arm(sess, 0, "A1")
    with pytest.raises(FileNotFoundError):
        evaluate.evaluate_arm(sess, 1, "A1")


def test_no_strong_links_is_recorded_not_filled_in(tmp_path, tiny_neox):
    """Windows shorter than the first admissible query position: there is no strong link."""
    spec = ArmSpec(name="A1", rate_cap=0.2)
    sess = _session(tmp_path, "neox", tiny_neox, arms=[spec], link_min_query_pos=32)
    make_arm_weights(sess, 0, spec)
    assert evaluate.run_evaluation(sess)["evaluated"] == [[0, "A1"]]
    native = read_json(sess.paths.baselines_json)["native"]
    assert native["strong_links_per_doc"] == 0.0 and native["strong_links_head"] == [0, 0, 0, 0]
    with np.load(sess.paths.baselines_npz) as f:
        assert not f["strong_links_doc_head"].any()
    res, arr = _load(sess, "A1")
    c = res["credit"]
    nan = lambda v: math.isnan(as_float(v))  # noqa: E731
    assert c["skipped"] == "no strong links" and c["n_links"] == 0 and c["n_links_head"] == [0, 0, 0, 0]
    assert c["links_per_doc"] == 0.0 and c["n_link_records"] == 0 and not c["links_subsampled"]
    assert c["n_suff_undefined"] == 0
    assert all(nan(c[k]) for k in ("identity_max_rel_err", "pair_share_ratio", "pair_share_median",
                                   "cancellation_median", "n80_pos_median", "n_suff_net_median"))
    assert all(nan(v) for values in c["per_head"].values() for v in values) and len(c["per_head"]) == 4
    assert all(nan(v) for v in c["block_share"].values()) and set(c["block_share"]) == {"dd", "ds", "sd", "ss"}
    for side in ("q", "k"):
        s = c[side]
        assert all(nan(v) for v in s["dense_credit"].values())
        assert nan(s["credit_weighted_rate"]) and nan(s["top10_share"])
        assert s["n80_neurons"] == -1 and s["n_links_no_credit"] == 0
        assert all(nan(v) for values in s["per_head"]["dense_credit"].values() for v in values)
        assert not nan(s["median_rate_nonzero"])  # a property of the rates, not of the links
        assert not arr[f"credit_{side}_doc"].any()
    assert not arr["n_links_doc_head"].any()
    for name, dtype in evaluate.LINK_DTYPES.items():
        assert arr[name].shape == (0,) and arr[name].dtype == dtype, name
    # everything that does not need links is measured as usual
    assert res["fidelity"]["0"]["kl_attn"] > 1e-2 and res["rates"]["q"]["n_dense"]["0.2"] > 0
    assert set(res["shards"]) == {"q", "k"} and "skipped" not in res["rates"]


def test_weights_that_do_not_fit_the_config_are_refused(tmp_path, tiny_neox):
    arms = [ArmSpec(name="A1", rate_cap=0.2), ArmSpec(name="K2", rate_cap=0.2, extra_neurons=3),
            ArmSpec(name="A3", rate_cap=0.2, static_bias=True),
            ArmSpec(name="A4", rate_cap=0.2, static_bias=True, dense_rank=2),
            ArmSpec(name="LIN", activation="identity", init="random", rate_cap=None)]
    sess = _session(tmp_path, "neox", tiny_neox, arms=arms)
    plain = make_arm_weights(sess, 0, arms[0], save=False)
    biased = make_arm_weights(sess, 0, arms[2], save=False)
    ranked = make_arm_weights(sess, 0, arms[3], save=False)
    wider = make_arm_weights(sess, 0, arms[1], save=False)
    for arm, folded, message in (("K2", plain, "neurons"), ("A1", wider, "neurons"), ("A3", plain, "static bias"),
                                 ("A4", biased, "rank"), ("A3", ranked, "rank"), ("LIN", plain, "activation"),
                                 ("A1", biased, "static bias")):
        _store(sess, arm, folded)
        with pytest.raises(ValueError, match=message):
            evaluate.evaluate_arm(sess, 0, arm)
        assert not sess.paths.eval_json(0, arm).exists() and not sess.paths.eval_npz(0, arm).exists()
    plain.k.dec[1, 3, 0] = float("nan")
    _store(sess, "A1", plain)
    with pytest.raises(ValueError, match="non-finite"):
        evaluate.evaluate_arm(sess, 0, "A1")


def test_window_offsets_are_checked_before_anything_runs(tmp_path, tiny_neox):
    cfg = tiny_cfg(name="order", arms=[ArmSpec(name="A1", rate_cap=0.2)], seeds=(0,))
    cfg.data.eval_offsets = [16, 0]  # the primary window must be index 0 of every offset-indexed array
    sess = make_session(tmp_path, arch="neox", cfg=cfg, model=tiny_neox)
    with pytest.raises(ValueError, match="eval_offsets"):
        evaluate.run_baselines(sess)
    make_arm_weights(sess, 0, cfg.arms[0])
    with pytest.raises(ValueError, match="eval_offsets"):
        evaluate.evaluate_arm(sess, 0, "A1")
    cfg.data.eval_offsets = [0, 40]  # 40 + 32 tokens do not fit the stored 64 tokens of a document
    for call in (lambda: evaluate.run_baselines(sess), lambda: evaluate.evaluate_arm(sess, 0, "A1")):
        with pytest.raises(ValueError, match="stored document length"):
            call()
    assert not sess.paths.baselines_json.exists() and not sess.paths.eval_json(0, "A1").exists()


def test_session_requirements_are_checked_before_anything_runs(tmp_path, tiny_neox):
    spec = ArmSpec(name="A1", rate_cap=0.2)

    def refused(name, message, model=tiny_neox, drop_pool=False, **eval_overrides):
        sess = _session(tmp_path, "neox", model, arms=[spec], name=name, **eval_overrides)
        if drop_pool:
            sess.pool = None
        with pytest.raises(ValueError, match=message):
            evaluate.run_baselines(sess)
        assert not sess.paths.baselines_json.exists() and not sess.paths.baselines_npz.exists()

    refused("one_size", "noise_batch_sizes", noise_batch_sizes=[3])
    refused("zero_size", "noise_batch_sizes", noise_batch_sizes=[3, 0])
    refused("no_batch", "batch_docs", batch_docs=0)
    refused("no_chunk", "link_chunk", link_chunk=0)
    refused("negative_cap", "max_link_records", max_link_records=-1)
    refused("cos_zero", "cluster_cos", cluster_cos=0.0)
    refused("cos_large", "cluster_cos", cluster_cos=1.5)
    refused("no_pool", "token pool", drop_pool=True)
    refused("training", "eval mode", model=make_tiny_gptneox().train())
    refused("float64", "float32", model=make_tiny_gptneox().double())
    # ... and a session that meets them runs
    assert evaluate.run_baselines(_session(tmp_path, "neox", tiny_neox, arms=[spec], name="fine"))["n_docs"] == 5


def test_measurement_mode_restores_every_switch(precision_sandbox):
    def check(expected_before, legacy_view_restored=True):
        before, backends = _precision_view(), _backend_precision()
        if expected_before is not None:
            assert before[:2] == expected_before[:2] and before[2] in (expected_before[2], None)
        with pytest.raises(KeyError), precision.measurement_mode():  # restored even when the body fails
            inside = _precision_view()
            assert inside == (False, False, "highest") and not torch.is_grad_enabled()
            assert _backend_precision()[:2] in ((None, None), ("ieee", "ieee"))  # cuBLAS and oneDNN products
            assert _cpu_matmul_error() < 1e-3  # IEEE float32 products on this CPU, whatever was set before
            assert precision.reduced_precision_left() == {}
            with precision.measurement_mode():  # nesting is harmless
                assert _precision_view() == inside
            assert _precision_view() == inside
            raise KeyError("boom")
        assert _backend_precision() == backends and torch.is_grad_enabled()
        if legacy_view_restored:
            assert _precision_view() == before

    for cudnn in (True, False):
        for matmul_precision in ("highest", "high", "medium"):  # set by name; "medium" = bfloat16 products on CPU
            torch.set_float32_matmul_precision(matmul_precision)
            torch.backends.cudnn.allow_tf32 = cudnn
            assert _precision_view()[2] == matmul_precision
            check((matmul_precision != "highest", cudnn, matmul_precision))
        for matmul in (True, False):  # set by the switch
            torch.set_float32_matmul_precision("highest")
            torch.backends.cuda.matmul.allow_tf32 = matmul
            check((matmul, cudnn, "high" if matmul else "highest"))
        # what a stage that manages only the cuBLAS switch leaves behind after "medium": newer torch
        # versions cannot report the precision then; the mode must neither fail nor change anything
        torch.set_float32_matmul_precision("medium")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = True
        check((True, cudnn, "high"))
    if _backend_precision()[1] is None:
        return  # no per-backend settings in this torch version
    # set through the per-backend settings: oneDNN in bfloat16 or cuBLAS in TF32 alone (the legacy
    # precision cannot be reported then), and everything in bfloat16 through the generic setting
    for name, value in (("mkldnn", "bf16"), ("cuda", "tf32")):
        torch.set_float32_matmul_precision("highest")
        getattr(torch.backends, name).matmul.fp32_precision = value
        check(None)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.fp32_precision = "none"
    torch.backends.mkldnn.matmul.fp32_precision = "none"
    torch.backends.fp32_precision = "bf16"
    assert _backend_precision()[1] == "bf16"
    # every setting comes back with its value; the legacy cuDNN switch, which torch refuses to
    # report in this state, reads False afterwards (the value the measurement gave it, which agrees
    # with the settings put back; see precision.ieee_float32)
    check(None, legacy_view_restored=False)
    assert _backend_precision()[1] == "bf16"


def test_measurement_does_not_start_in_reduced_precision(precision_sandbox, monkeypatch):
    """A float32 setting that does not take IEEE precision stops the measurement before it starts
    (here a oneDNN setting that stays at bfloat16 whatever is written to it), and everything is
    put back."""
    class Stuck:
        fp32_precision = property(lambda self: "bf16", lambda self, value: None)

    real = precision.fp32_backend_settings
    monkeypatch.setattr(precision, "fp32_backend_settings", lambda: {**real(), "mkldnn.matmul": Stuck()})
    torch.set_float32_matmul_precision("medium")
    before, backends = _precision_view(), _backend_precision()
    with pytest.raises(RuntimeError, match="IEEE precision.*mkldnn.matmul"), precision.measurement_mode():
        pytest.fail("the measurement ran")
    assert (_precision_view(), _backend_precision()) == (before, backends) and torch.is_grad_enabled()


def test_measurement_sets_the_matrix_product_backends_itself(precision_sandbox, monkeypatch):
    """Where torch has per-backend settings, the measurement sets the matrix products of cuBLAS
    and oneDNN to "ieee" itself, also where the float32 matmul precision does not reach them
    (here a ``set_float32_matmul_precision`` that does nothing)."""
    if _backend_precision()[1] is None:
        pytest.skip("no per-backend float32 settings in this torch version")
    torch.set_float32_matmul_precision("medium")
    before = _backend_precision()
    monkeypatch.setattr(torch, "set_float32_matmul_precision", lambda precision: None)
    with precision.measurement_mode():
        assert _backend_precision()[:2] == ("ieee", "ieee") and _cpu_matmul_error() < 1e-3
    assert _backend_precision() == before  # (the legacy precision cannot be set back by name here)


@pytest.mark.parametrize("arch", ARCHS)
def test_measurements_do_not_follow_a_reduced_float32_precision(arch, tmp_path, tiny_neox, tiny_qwen,
                                                                 precision_sandbox):
    """A process that set the float32 matmul precision "medium" (oneDNN then multiplies float32
    matrices in bfloat16 on CPU, cuBLAS in TF32): the known answers stay at float32 rounding
    (in bfloat16 they are 1e-7 to 1e-4) and every number equals that of a process that left the
    precision at "highest"."""
    spec = ArmSpec(name="IDENT", init="ica_identity", rate_cap=None)
    results = {}
    for matmul_precision in ("highest", "medium"):
        torch.set_float32_matmul_precision("highest")
        sess = _session(tmp_path / matmul_precision, arch, tiny_neox if arch == "neox" else tiny_qwen, arms=[spec])
        make_arm_weights(sess, 0, spec, perturb=0.0)  # the same weights in both runs
        torch.set_float32_matmul_precision(matmul_precision)
        results[matmul_precision] = (evaluate.run_baselines(sess), evaluate.evaluate_arm(sess, 0, "IDENT"))
        assert torch.get_float32_matmul_precision() == matmul_precision
    (base, arm), (base_m, arm_m) = results["highest"], results["medium"]
    known = base_m["identity_known_answer"]
    assert abs(known["kl_next"]) < 1e-10 and abs(known["kl_attn"]) < 1e-10
    assert abs(arm_m["fidelity"]["0"]["kl_next"]) < 1e-10 and abs(arm_m["fidelity"]["0"]["kl_attn"]) < 1e-10
    for key in ("native", "identity_known_answer", "mean_ablation", "uniform_attention", "kl_dtype", "noise_floor"):
        assert base_m[key] == base[key], key
    for key in ("fidelity", "rates", "credit", "shards", "noise_recheck"):
        assert arm_m[key] == arm[key], key


def test_small_helpers():
    assert evaluate._median(np.array([3.0, np.nan, 1.0, np.inf])) == 3.0
    assert math.isnan(evaluate._median(np.array([np.nan]))) and math.isnan(evaluate._median(np.zeros(0)))
    tok = np.arange(12, dtype=np.float64).reshape(2, 6)
    assert evaluate._stratum_means(tok, np.array([0, 0, 1, 1, 1, 1]), 3)[:2] == [3.5, 6.5]
    assert math.isnan(evaluate._stratum_means(tok, np.array([0, 0, 1, 1, 1, 1]), 3)[2])  # empty stratum
    assert evaluate._n_dense(np.array([0.1, 0.2, np.float32(0.2), 0.19999, 0.5]), [0.2, 0.5]) == {"0.2": 3, "0.5": 1}
    blank = evaluate._nan(2, 3)
    assert blank.shape == (2, 3) and blank.dtype == np.float64 and np.isnan(blank).all()
    # entropy of causal patterns: uniform rows give log(t + 1), a one-hot row gives 0
    T = 5
    mask = torch.ones(T, T, dtype=torch.bool).tril()
    logp = torch.log_softmax(torch.zeros(1, 1, T, T).masked_fill(~mask, float("-inf")), -1)
    assert torch.allclose(evaluate._pattern_entropy(logp)[0, 0], torch.arange(1, T + 1).double().log(), atol=1e-12)
    peaked = torch.full((1, 1, T, T), float("-inf"))
    peaked[0, 0, torch.arange(T), 0] = 0.0
    assert evaluate._pattern_entropy(peaked).abs().max() == 0
    scores = torch.randn(2, 3, T, T, generator=torch.Generator().manual_seed(0))
    rand = torch.log_softmax(scores.masked_fill(~mask, float("-inf")), -1)
    p = rand.double().exp()
    direct = -(p * torch.where(p > 0, p.log(), torch.zeros_like(p))).sum(-1)
    assert torch.allclose(evaluate._pattern_entropy(rand), direct, atol=1e-6)
    # float32 KL control against the float64 measure
    a = torch.randn(2, 4, 11, generator=torch.Generator().manual_seed(1))
    b = torch.randn(2, 4, 11, generator=torch.Generator().manual_seed(2))
    kl32 = evaluate._kl_float32(a, b)
    assert kl32.dtype == torch.float32 and torch.allclose(kl32.double(), measure.kl_from_logits(a, b), atol=1e-5)
    # one document at a time gives the same as the whole batch
    assert torch.allclose(evaluate._per_doc(measure.kl_from_logits, a, b), measure.kl_from_logits(a, b), atol=1e-15)
