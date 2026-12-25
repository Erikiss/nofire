"""Known-answer tests for the reduced-rank regression from sufficient statistics."""

from __future__ import annotations

import math

import pytest
import torch

from dauerfeuer.rrr import fit_rrr


def _moments(X: torch.Tensor, Y: torch.Tensor):
    """Means and centred second moments of raw data ``X`` ``[N, m]``, ``Y`` ``[N, d]``."""
    xm, ym = X.mean(0), Y.mean(0)
    Xc, Yc = X - xm, Y - ym
    N = X.shape[0]
    return xm, ym, Xc.T @ Xc / N, Xc.T @ Yc / N, Yc.T @ Yc / N


def _data(N=600, m=9, d=6, rank=None, noise=0.3, seed=0):
    """Correlated inputs with a non-zero mean and a linear map (optionally of low rank) plus noise."""
    g = torch.Generator().manual_seed(seed)
    mix = torch.randn(m, m, generator=g, dtype=torch.float64)
    X = torch.randn(N, m, generator=g, dtype=torch.float64) @ mix + 2.0 * torch.randn(m, generator=g,
                                                                                         dtype=torch.float64)
    if rank is None:
        B0 = torch.randn(m, d, generator=g, dtype=torch.float64)
    else:
        left = torch.linalg.qr(torch.randn(m, rank, generator=g, dtype=torch.float64)).Q
        right = torch.linalg.qr(torch.randn(d, rank, generator=g, dtype=torch.float64)).Q
        strength = torch.linspace(3.0, 2.0, rank, dtype=torch.float64)
        B0 = (left * strength) @ right.T
    Y = X @ B0 + torch.randn(d, generator=g, dtype=torch.float64) + noise * torch.randn(N, d, generator=g,
                                                                                         dtype=torch.float64)
    return X, Y, B0


def _predict(fit, key, X, xm, ym):
    return ym + ((X - xm) @ fit["A"][key].T) @ fit["V"][key].T


def _r2(Y, Y_hat, ym):
    return 1.0 - float((Y - Y_hat).pow(2).sum() / (Y - ym).pow(2).sum())


def test_full_rank_equals_lstsq_on_raw_data():
    X, Y, _ = _data()
    xm, ym, cxx, cxy, cyy = _moments(X, Y)
    fit = fit_rrr(cxx, cxy, cyy, [1, 2], ridge_rel=0.0)
    design = torch.cat((X, torch.ones(X.shape[0], 1, dtype=torch.float64)), 1)  # with intercept
    sol = torch.linalg.lstsq(design, Y).solution
    assert fit["A"]["lin"].shape == (6, 9) and torch.equal(fit["V"]["lin"], torch.eye(6, dtype=torch.float64))
    assert torch.allclose(fit["A"]["lin"].T, sol[:-1], atol=1e-9, rtol=1e-9)
    assert torch.allclose(_predict(fit, "lin", X, xm, ym), design @ sol, atol=1e-9, rtol=1e-9)
    assert fit["r2"]["lin"] == pytest.approx(_r2(Y, design @ sol, ym), abs=1e-10)
    # the default ridge (1e-6, relative) changes the solution only marginally
    ridged = fit_rrr(cxx, cxy, cyy, [1, 2])
    assert torch.allclose(ridged["A"]["lin"], fit["A"]["lin"], atol=1e-3, rtol=1e-3)
    assert not torch.equal(ridged["A"]["lin"], fit["A"]["lin"])


def test_planted_rank2_map_is_recovered():
    X, Y, B0 = _data(N=4000, m=12, d=8, rank=2, noise=0.05)
    xm, ym, cxx, cxy, cyy = _moments(X, Y)
    fit = fit_rrr(cxx, cxy, cyy, [1, 2, 4])
    assert fit["A"][2].shape == (2, 12) and fit["V"][2].shape == (8, 2)
    assert fit["r2"][2] > 0.99
    assert fit["r2"][1] < fit["r2"][2] - 0.15            # rank 1 is clearly worse
    assert fit["r2"][4] - fit["r2"][2] < 1e-3            # nothing left beyond rank 2
    B2 = fit["A"][2].T @ fit["V"][2].T
    assert float((B2 - B0).norm() / B0.norm()) < 0.02
    # the writing directions span the planted output subspace
    planted = torch.linalg.svd(B0, full_matrices=False).Vh[:2].T          # [d, 2] orthonormal
    proj_fit = fit["V"][2] @ fit["V"][2].T
    assert torch.allclose(proj_fit, planted @ planted.T, atol=0.02)
    assert _r2(Y, _predict(fit, 2, X, xm, ym), ym) == pytest.approx(fit["r2"][2], abs=1e-4)


@pytest.mark.parametrize("r", [1, 2, 3, 5])
def test_rank_r_truncation_is_optimal_and_r2_is_explained_variance(r):
    X, Y, _ = _data(N=500, m=10, d=6, noise=1.0, seed=3)
    xm, ym, cxx, cxy, cyy = _moments(X, Y)
    fit = fit_rrr(cxx, cxy, cyy, [r], ridge_rel=0.0)
    Y_hat = _predict(fit, r, X, xm, ym)
    # classical result: the best rank-r map gives the rank-r truncated SVD of the fitted values
    Xc, Yc = X - xm, Y - ym
    fitted = Xc @ torch.linalg.lstsq(Xc, Yc).solution
    U, s, Vh = torch.linalg.svd(fitted, full_matrices=False)
    best = ym + (U[:, :r] * s[:r]) @ Vh[:r]
    assert torch.allclose(Y_hat, best, atol=1e-8, rtol=1e-8)
    assert fit["r2"][r] == pytest.approx(_r2(Y, Y_hat, ym), abs=1e-10)
    # no random map of the same rank does better
    g = torch.Generator().manual_seed(r)
    sse = float((Y - Y_hat).pow(2).sum())
    for _ in range(20):
        other = fit["A"][r].T + 0.05 * torch.randn(10, r, generator=g, dtype=torch.float64)
        write = fit["V"][r] + 0.05 * torch.randn(6, r, generator=g, dtype=torch.float64)
        assert float((Y - ym - (Xc @ other) @ write.T).pow(2).sum()) > sse


def test_ranks_are_nested_and_writing_directions_orthonormal():
    X, Y, _ = _data(N=800, m=11, d=8, noise=0.7, seed=5)
    _, _, cxx, cxy, cyy = _moments(X, Y)
    ranks = [1, 2, 4, 8]
    fit = fit_rrr(cxx, cxy, cyy, ranks)
    r2 = [fit["r2"][r] for r in ranks]
    assert all(b >= a - 1e-12 for a, b in zip(r2, r2[1:])) and r2[-1] <= fit["r2"]["lin"] + 1e-12
    assert r2[-1] == pytest.approx(fit["r2"]["lin"], abs=1e-12)   # rank d is the full fit
    for lo, hi in zip(ranks, ranks[1:]):
        assert torch.equal(fit["V"][hi][:, :lo], fit["V"][lo])
        assert torch.equal(fit["A"][hi][:lo], fit["A"][lo])
    V = fit["V"][8]
    assert torch.allclose(V.T @ V, torch.eye(8, dtype=torch.float64), atol=1e-10)
    # reproducible orientation: the largest entry of every writing direction is positive
    assert bool((V.gather(0, V.abs().argmax(0, keepdim=True)) > 0).all())
    # rank d reproduces the full-rank map
    assert torch.allclose(fit["A"][8].T @ V.T, fit["A"]["lin"].T, atol=1e-9)


def test_identity_metric_equals_default():
    X, Y, _ = _data(seed=7)
    _, _, cxx, cxy, cyy = _moments(X, Y)
    base = fit_rrr(cxx, cxy, cyy, [1, 3])
    for scale in (1.0, 4.0):   # a multiple of the identity is the same metric up to a constant
        alt = fit_rrr(cxx, cxy, cyy, [1, 3], metric=scale * torch.eye(6, dtype=torch.float64))
        for key in (1, 3, "lin"):
            assert torch.allclose(alt["A"][key].T @ alt["V"][key].T, base["A"][key].T @ base["V"][key].T,
                                  atol=1e-10, rtol=1e-10)
            assert alt["r2"][key] == pytest.approx(base["r2"][key], abs=1e-12)


@pytest.mark.parametrize("metric_rank", [6, 3])
def test_metric_truncation_minimises_the_weighted_error(metric_rank):
    X, Y, _ = _data(N=700, m=9, d=6, noise=0.8, seed=11)
    xm, ym, cxx, cxy, cyy = _moments(X, Y)
    g = torch.Generator().manual_seed(1)
    root = torch.randn(6, metric_rank, generator=g, dtype=torch.float64)
    G = root @ root.T                                    # full rank or rank-deficient metric
    gw, gv = torch.linalg.eigh(G)
    g_half = (gv * gw.clamp_min(0).sqrt()) @ gv.T
    r = 2
    weighted = fit_rrr(cxx, cxy, cyy, [r], ridge_rel=0.0, metric=G)
    plain = fit_rrr(cxx, cxy, cyy, [r], ridge_rel=0.0)
    # known answer: the plain fit on the transformed outputs y' = y G^(1/2)
    Yt = Y @ g_half
    _, _, _, cxyt, cyyt = _moments(X, Yt)
    ref = fit_rrr(cxx, cxyt, cyyt, [r], ridge_rel=0.0)
    B_w = weighted["A"][r].T @ weighted["V"][r].T
    assert torch.allclose(B_w @ g_half, ref["A"][r].T @ ref["V"][r].T, atol=1e-8, rtol=1e-8)
    assert weighted["r2"][r] == pytest.approx(ref["r2"][r], abs=1e-10)
    assert weighted["r2"]["lin"] == pytest.approx(ref["r2"]["lin"], abs=1e-10)
    assert torch.allclose(weighted["A"]["lin"], plain["A"]["lin"])      # full rank ignores the metric

    def loss(fit, weight):
        err = (Y - _predict(fit, r, X, xm, ym)) @ weight
        return float(err.pow(2).sum())

    eye = torch.eye(6, dtype=torch.float64)
    assert loss(weighted, g_half) <= loss(plain, g_half) * (1 + 1e-12)
    assert loss(plain, eye) <= loss(weighted, eye) * (1 + 1e-12)
    assert loss(weighted, g_half) < loss(plain, g_half) * 0.999          # and the two really differ


def test_batched_statistics_equal_one_shot_fit():
    X, Y, _ = _data(N=1000, m=7, d=5, seed=13)
    _, _, cxx, cxy, cyy = _moments(X, Y)
    one_shot = fit_rrr(cxx, cxy, cyy, [1, 2, 4])
    # raw sums accumulated over uneven batches, centred once at the end
    n, sx, sy = 0, torch.zeros(7, dtype=torch.float64), torch.zeros(5, dtype=torch.float64)
    sxx = torch.zeros(7, 7, dtype=torch.float64)
    sxy = torch.zeros(7, 5, dtype=torch.float64)
    syy = torch.zeros(5, 5, dtype=torch.float64)
    for lo, hi in ((0, 130), (130, 131), (131, 700), (700, 1000)):
        xb, yb = X[lo:hi], Y[lo:hi]
        n += hi - lo
        sx += xb.sum(0)
        sy += yb.sum(0)
        sxx += xb.T @ xb
        sxy += xb.T @ yb
        syy += yb.T @ yb
    xm, ym = sx / n, sy / n
    batched = fit_rrr(sxx / n - torch.outer(xm, xm), sxy / n - torch.outer(xm, ym),
                      syy / n - torch.outer(ym, ym), [1, 2, 4])
    for key in (1, 2, 4, "lin"):
        assert torch.allclose(batched["A"][key], one_shot["A"][key], atol=1e-9, rtol=1e-9)
        assert torch.allclose(batched["V"][key], one_shot["V"][key], atol=1e-9, rtol=1e-9)
        assert batched["r2"][key] == pytest.approx(one_shot["r2"][key], abs=1e-11)


def test_empty_block_gives_zero_maps_and_nan_r2():
    X, _, _ = _data()
    _, _, cxx, _, _ = _moments(X, X[:, :4])
    zero_xy = torch.zeros(9, 4, dtype=torch.float64)
    zero_yy = torch.zeros(4, 4, dtype=torch.float64)
    for metric in (None, torch.eye(4, dtype=torch.float64)):
        fit = fit_rrr(cxx, zero_xy, zero_yy, [1, 3], metric=metric)
        assert fit["A"][3].shape == (3, 9) and fit["V"][3].shape == (4, 3) and fit["A"]["lin"].shape == (4, 9)
        assert all(float(fit["A"][k].abs().max()) == 0.0 for k in (1, 3, "lin"))
        assert all(float(fit["V"][k].abs().max()) == 0.0 for k in (1, 3))
        assert all(math.isnan(fit["r2"][k]) for k in (1, 3, "lin"))


def test_block_with_fewer_output_directions_than_the_rank():
    """A block that writes along one direction has one component, whatever rank is asked for."""
    X, _, _ = _data(N=400, m=8, d=5, seed=17)
    g = torch.Generator().manual_seed(2)
    w = torch.randn(8, generator=g, dtype=torch.float64)
    v = torch.randn(5, generator=g, dtype=torch.float64)
    Y = torch.outer(X @ w + 0.3, v)                      # exactly linear, rank 1
    xm, ym, cxx, cxy, cyy = _moments(X, Y)
    fit = fit_rrr(cxx, cxy, cyy, [1, 4], ridge_rel=0.0)
    assert float(fit["A"][4][1:].abs().max()) == 0.0 and float(fit["V"][4][:, 1:].abs().max()) == 0.0
    assert torch.equal(fit["A"][4][:1], fit["A"][1]) and torch.equal(fit["V"][4][:, :1], fit["V"][1])
    assert fit["r2"][1] == pytest.approx(1.0, abs=1e-10) and fit["r2"][4] == pytest.approx(1.0, abs=1e-10)
    assert torch.allclose(_predict(fit, 1, X, xm, ym), Y, atol=1e-8)
    # reading direction = w up to the scale of v, writing direction = +-v / |v|
    cos_w = torch.nn.functional.cosine_similarity(fit["A"][1][0], w, dim=0)
    cos_v = torch.nn.functional.cosine_similarity(fit["V"][1][:, 0], v, dim=0)
    assert abs(float(cos_w)) == pytest.approx(1.0, abs=1e-8) and abs(float(cos_v)) == pytest.approx(1.0, abs=1e-8)


def test_reported_r2_under_ridge_matches_the_documented_identity():
    X, Y, _ = _data(N=300, m=9, d=6, noise=0.5, seed=19)
    xm, ym, cxx, cxy, cyy = _moments(X, Y)
    ridge = 0.05
    fit = fit_rrr(cxx, cxy, cyy, [2], ridge_rel=ridge)
    lam = ridge * float(torch.trace(cxx)) / 9
    for key in (2, "lin"):
        true_r2 = _r2(Y, _predict(fit, key, X, xm, ym), ym)
        B_r = fit["A"][key].T @ fit["V"][key].T
        gap = 2 * lam * float(B_r.pow(2).sum()) / float(torch.trace(cyy))
        assert fit["r2"][key] == pytest.approx(true_r2 - gap, abs=1e-10)
        assert gap > 1e-4                                 # the correction is not vacuous here


def test_input_validation():
    X, Y, _ = _data()
    _, _, cxx, cxy, cyy = _moments(X, Y)
    with pytest.raises(TypeError):
        fit_rrr(cxx.float(), cxy, cyy, [1])
    with pytest.raises(ValueError):
        fit_rrr(cxx, cxy, cyy, [7])                       # rank above d = 6
    with pytest.raises(ValueError):
        fit_rrr(cxx, cxy, cyy, [0])
    with pytest.raises(ValueError):
        fit_rrr(cxx, cxy, cyy, [2, 2])
    with pytest.raises(ValueError):
        fit_rrr(cxx, cxy.T, cyy, [1])                     # shapes do not fit together
    with pytest.raises(ValueError):
        fit_rrr(cxx, cxy, cyy, [1], ridge_rel=-1.0)
    skew = torch.eye(6, dtype=torch.float64)
    skew[0, 1] = 0.5
    with pytest.raises(ValueError):
        fit_rrr(cxx, cxy, cyy, [1], metric=skew)
    with pytest.raises(ValueError):
        fit_rrr(cxx, cxy, cyy, [1], metric=-torch.eye(6, dtype=torch.float64))
    bad = cxy.clone()
    bad[0, 0] = float("nan")
    with pytest.raises(ValueError):
        fit_rrr(cxx, bad, cyy, [1])
    # a singular input covariance needs the ridge
    Xs = torch.cat((X, X[:, :1]), 1)                      # duplicated column
    _, _, cxx_s, cxy_s, cyy_s = _moments(Xs, Y)
    cxx_s[-1], cxx_s[:, -1] = cxx_s[0], cxx_s[:, 0]       # make the duplicate exact
    with pytest.raises(ValueError):
        fit_rrr(cxx_s, cxy_s, cyy_s, [1], ridge_rel=0.0)
    assert fit_rrr(cxx_s, cxy_s, cyy_s, [1])["r2"][1] > 0
