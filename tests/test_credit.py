"""Pair contributions: the neuron pairs must add up to the centred attention logit exactly."""

from __future__ import annotations

import pytest
import torch

from conftest import make_session, tiny_cfg
from dauerfeuer import credit, measure
from dauerfeuer.config import ArmSpec
from dauerfeuer.init_ica import build_student, fit_basis


def _folded(sess, spec, seed=0):
    ad = sess.adapter
    xc = ad.capture_x(sess.model, sess.pool.stream_val_ids()).reshape(-1, ad.geometry.d_model)
    basis = fit_basis(ad, xc, seed=seed, max_iter=15)
    student, _ = build_student(spec, ad, basis, xc, seed)
    with torch.no_grad():  # move away from the init so that nothing is special
        for p in student.parameters():
            p.add_(0.05 * torch.randn_like(p) * p.abs().mean())
    return student.eval().fold()


@pytest.mark.parametrize("arch", ["neox", "qwen"])
@pytest.mark.parametrize("dense", [False, True])
def test_pairs_sum_to_centred_logit(tmp_path, arch, dense):
    sess = make_session(tmp_path, arch=arch)
    ad, g = sess.adapter, sess.adapter.geometry
    spec = ArmSpec(name="t", rate_cap=0.2, static_bias=dense, dense_rank=2 if dense else 0)
    folded = _folded(sess, spec)
    if dense:
        for side in (folded.q, folded.k):
            side.dp_bias.normal_(0, 0.5)
            side.dp_B.normal_(0, 0.5)
    ids = sess.pool.eval_windows(0)[:2]
    x = ad.capture_x(sess.model, ids).double()
    f64 = type(folded)(q=_to64(folded.q), k=_to64(folded.k), activation=folded.activation)
    ad64 = _adapter64(ad)
    zq, q_neuron, q_dense = f64.q.forward_parts(x)
    zk, k_neuron, k_dense = f64.k.forward_parts(x)
    att = f64.attend(ad64, x)
    T = ids.shape[1]
    t_idx = torch.tensor([T - 1, T - 3, 9, 5])
    s_idx = torch.tensor([3, T - 4, 9, 0])
    for b in range(2):
        for h in range(g.n_q_heads):
            kh = g.q_to_k[h]
            qd = None if att["q_denom"] is None else att["q_denom"][b, :, h]
            kd = None if att["k_denom"] is None else att["k_denom"][b, :, kh]
            C = credit.link_pair_matrix(ad64, f64, h, zq[b, :, h], zk[b, :, kh], qd, kd, t_idx, s_idx)
            assert C.shape == (4, f64.q.n_neurons, f64.k.n_neurons)
            dl = credit.centred_logit(att["scores"][b, h], t_idx, s_idx)
            if not dense:
                assert torch.allclose(C.sum((1, 2)), dl, atol=1e-9, rtol=1e-9)
            else:
                # with a dense path the pairs explain only part of the centred logit ...
                assert not torch.allclose(C.sum((1, 2)), dl, atol=1e-6)
                # ... and exactly the part that remains when the dense path is switched off
                # at the SAME normalisation denominators
                q_t, _ = ad64.post("q", q_neuron, denom=att["q_denom"])
                k_t, _ = ad64.post("k", k_neuron, denom=att["k_denom"])
                s_neuron = ad64.scores(q_t, k_t)
                dl_n = credit.centred_logit(s_neuron[b, h], t_idx, s_idx)
                assert torch.allclose(C.sum((1, 2)), dl_n, atol=1e-9, rtol=1e-9)


def _to64(side):
    return type(side)(**{k: (v.double() if isinstance(v, torch.Tensor) else v) for k, v in side.__dict__.items()})


def _adapter64(ad):
    import copy

    out = copy.copy(ad)
    out._rope_cache = {}
    for name in ("Wq", "bq", "Wk", "bk", "Wv", "bv", "Wo", "bo", "q_norm_weight", "k_norm_weight"):
        t = getattr(ad, name, None)
        if t is not None:
            setattr(out, name, t.double())
    return out


def test_link_metrics_by_hand():
    C = torch.tensor([[[10.0, -9.0], [0.0, 0.0]],      # the source's own example: +10 and -9
                      [[4.0, 3.0], [2.0, 1.0]],
                      [[-1.0, -2.0], [0.5, 0.0]]])
    m = credit.link_metrics(C)
    assert m["total"].tolist() == [1.0, 10.0, -2.5]
    assert m["abs"].tolist() == [19.0, 10.0, 3.5]
    assert m["pos"].tolist() == [10.0, 10.0, 0.5]
    assert m["cancel"].tolist() == pytest.approx([19.0, 1.0, 1.4])
    assert m["n80_pos"].tolist() == [1, 3, 1]          # 10 >= 8;  4+3+2 = 9 >= 8;  0.5 >= 0.4
    assert m["n_suff_net"].tolist() == [1, 3, -1]      # 10 >= 0.8;  9 >= 8;  undefined (net <= 0)
    assert m["cq"][0].tolist() == [1.0, 0.0] and m["ck"][0].tolist() == [1.0, 0.0]   # column sums 10, -9
    assert m["cq"][1].tolist() == pytest.approx([0.7, 0.3]) and m["ck"][1].tolist() == pytest.approx([0.6, 0.4])
    assert m["cq"][2].tolist() == [0.0, 1.0] and m["ck"][2].tolist() == [0.0, 0.0]   # no positive column


def test_centred_logit_matches_measure_centered():
    s = torch.randn(7, 7, dtype=torch.float64)
    c, _ = measure.centered(s)
    t_idx, s_idx = torch.tensor([6, 4, 2]), torch.tensor([1, 4, 0])
    assert torch.allclose(credit.centred_logit(s, t_idx, s_idx), c[t_idx, s_idx])


def test_credit_summary():
    p = torch.tensor([0.5, 0.2, 0.2, 0.1])
    r = torch.tensor([0.6, 0.25, 0.05, 0.15])
    s = credit.credit_summary(p, r, [0.1, 0.2, 0.5])
    assert s["dense_credit"]["0.2"] == pytest.approx(0.7) and s["dense_credit"]["0.5"] == pytest.approx(0.5)
    assert s["dense_credit"]["0.1"] == pytest.approx(0.8)
    assert s["credit_weighted_rate"] == pytest.approx(0.5 * 0.6 + 0.2 * 0.25 + 0.2 * 0.05 + 0.1 * 0.15)
    assert s["n80_neurons"] == 3 and s["top10_share"] == pytest.approx(1.0)
    assert credit.credit_summary(torch.zeros(3), torch.zeros(3), [0.2])["n80_neurons"] == -1
