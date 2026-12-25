"""Known answers for the cell model of centred maps (measure.cell_gram, measure.cv_r2_cells)."""
import numpy as np
import pytest
import torch

from dauerfeuer import measure


def _mask(T: int, key_min: int, query_min: int) -> np.ndarray:
    t = np.arange(T)[:, None]
    s = np.arange(T)[None, :]
    return (s <= t) & (s >= key_min) & (t >= query_min)


def _centre(maps: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Centre every query of ``maps`` [..., T, T] over its admissible keys; zero elsewhere."""
    m = mask.astype(np.float64)
    cnt = np.maximum(m.sum(-1, keepdims=True), 1.0)
    mean = (maps * m).sum(-1, keepdims=True) / cnt
    return (maps - mean) * m


def _design(mask: np.ndarray, cell_of) -> tuple[np.ndarray, list[tuple[int, int]], int]:
    """Explicit design of "one value per cell + one constant per query" over the admissible
    entries: rows = entries, columns = cells then queries."""
    entries = [(int(t), int(s)) for t, s in zip(*np.nonzero(mask))]
    cells = sorted({cell_of(t, s) for t, s in entries})
    col = {c: i for i, c in enumerate(cells)}
    queries = sorted({t for t, _ in entries})
    qcol = {t: len(cells) + i for i, t in enumerate(queries)}
    X = np.zeros((len(entries), len(cells) + len(queries)))
    for r, (t, s) in enumerate(entries):
        X[r, col[cell_of(t, s)]] = 1.0
        X[r, qcol[t]] = 1.0
    return X, entries, len(cells)


def _brute_cv_r2(maps: np.ndarray, folds: list[int], mask: np.ndarray, cell_of) -> float:
    """2-fold CV R2 by explicit least squares on the raw (uncentred) maps of one head; the
    reference sum of squares is that of the centred maps."""
    X, entries, _ = _design(mask, cell_of)
    ti = np.array([t for t, _ in entries])
    si = np.array([s for _, s in entries])
    y = {f: [maps[i][ti, si] for i in range(len(maps)) if folds[i] == f] for f in (0, 1)}
    cen = _centre(maps, mask)
    sst = float((cen ** 2).sum())
    sse = 0.0
    for f in (0, 1):
        o = 1 - f
        # fit cell values on fold o: stack the documents, per-document query constants
        n_o = len(y[o])
        n_cells = X.shape[1] - len({int(t) for t in ti})
        Xo = np.zeros((n_o * len(entries), n_cells + n_o * (X.shape[1] - n_cells)))
        for k in range(n_o):
            Xo[k * len(entries):(k + 1) * len(entries), :n_cells] = X[:, :n_cells]
            q0 = n_cells + k * (X.shape[1] - n_cells)
            Xo[k * len(entries):(k + 1) * len(entries), q0:q0 + X.shape[1] - n_cells] = X[:, n_cells:]
        beta = np.linalg.lstsq(Xo, np.concatenate(y[o]), rcond=None)[0]
        cell_vals = beta[:n_cells]
        # evaluate on fold f: each document keeps its own best per-query constants
        for yf in y[f]:
            resid = yf - X[:, :n_cells] @ cell_vals
            Q = X[:, n_cells:]
            g = np.linalg.lstsq(Q, resid, rcond=None)[0]
            sse += float(((resid - Q @ g) ** 2).sum())
    return 1.0 - sse / sst


def _sums(cen: np.ndarray, folds: list[int], w_cells: np.ndarray, mask: np.ndarray, cell_index) -> tuple:
    """Per-fold sums over the admissible entries of each cell and sums of squares."""
    K = w_cells.shape[1]
    sums = np.zeros((2, K))
    ss = np.zeros(2)
    for i, f in enumerate(folds):
        for t, s in zip(*np.nonzero(mask)):
            sums[f, cell_index(int(t), int(s))] += cen[i, t, s]
        ss[f] += float((cen[i] ** 2).sum())
    nd = np.array([folds.count(0), folds.count(1)], dtype=np.float64)
    return sums, ss, nd


@pytest.mark.parametrize("key_min,query_min", [(1, 3), (0, 1), (1, 0)])
def test_gram_matches_explicit_projection(key_min, query_min):
    T = 9
    mask = _mask(T, key_min, query_min)
    w = measure.distance_cells(mask)
    G = measure.cell_gram(w)
    entries = list(zip(*np.nonzero(mask)))
    D = np.zeros((len(entries), T))
    C = np.zeros((len(entries), len(entries)))
    for r, (t, s) in enumerate(entries):
        D[r, t - s] = 1.0
        same = [q for q, (t2, _) in enumerate(entries) if t2 == t]
        for q in same:
            C[r, q] = (1.0 if q == r else 0.0) - 1.0 / len(same)
    assert np.allclose(G, D.T @ C @ D, atol=1e-12)


@pytest.mark.parametrize("key_min,query_min", [(1, 3), (0, 1)])
def test_cv_r2_matches_brute_force_least_squares(key_min, query_min):
    T, n_docs = 8, 6
    rng = np.random.default_rng(1)
    mask = _mask(T, key_min, query_min)
    d = np.arange(T)[:, None] - np.arange(T)[None, :]
    maps = rng.normal(size=(n_docs, T, T)) + 2.0 * np.exp(-np.clip(d, 0, None) / 3.0)[None]
    folds = [i % 2 for i in range(n_docs)]
    cen = _centre(maps, mask)
    w = measure.distance_cells(mask)
    sums, ss, nd = _sums(cen, folds, w, mask, lambda t, s: t - s)
    got = float(measure.cv_r2_cells(sums, ss, nd, measure.cell_gram(w)))
    want = _brute_cv_r2(maps, folds, mask, lambda t, s: t - s)
    assert got == pytest.approx(want, abs=1e-10)

    if key_min == 0:  # the sink model: distance cells for s >= 1 plus one cell per query for s = 0
        ws = measure.sink_cells(mask)
        cell = lambda t, s: (T + t) if s == 0 else (t - s)  # noqa: E731
        sums_s, ss_s, nd_s = _sums(cen, folds, ws, mask, cell)
        got_s = float(measure.cv_r2_cells(sums_s, ss_s, nd_s, measure.cell_gram(ws)))
        assert got_s == pytest.approx(_brute_cv_r2(maps, folds, mask, cell), abs=1e-10)


PROFILES = {
    "previous token": lambda d: np.where(d == 1, 5.0, 0.0),
    "narrow decay": lambda d: 5 * np.exp(-d / 20),
    "broad decay": lambda d: 5 * np.exp(-d / 200),
    "linear": lambda d: -0.01 * d,
    "log": lambda d: -np.log1p(d),
}


def _profile_maps(T: int, n_docs: int, noise: float, rng) -> np.ndarray:
    d = (np.arange(T)[:, None] - np.arange(T)[None, :]).clip(0, None).astype(np.float64)
    prof = np.stack([fn(d) for fn in PROFILES.values()])  # [H, T, T]
    maps = prof[None] + rng.normal(size=(n_docs, len(PROFILES), T, 1)) * 3.0  # per-query constants
    return maps + noise * rng.normal(size=maps.shape[:2] + (T, T))


def _accumulate(maps: np.ndarray, mask: np.ndarray, cells: np.ndarray) -> tuple:
    """Vectorised per-fold sums for maps [n_docs, H, T, T] (documents alternate folds)."""
    cen = _centre(maps, mask)
    t_idx, s_idx = np.nonzero(mask)
    K = cells.shape[1]
    H = maps.shape[1]
    sums = np.zeros((2, H, K))
    ss = np.zeros((2, H))
    nd = np.zeros(2)
    T = mask.shape[0]
    cell_ix = np.where(s_idx >= 1, t_idx - s_idx, T + t_idx) if K == 2 * T else t_idx - s_idx
    for i in range(maps.shape[0]):
        f = i % 2
        vals = cen[i][:, t_idx, s_idx]
        for h in range(H):
            sums[f, h] += np.bincount(cell_ix, weights=vals[h], minlength=K)
        ss[f] += (vals ** 2).sum(-1)
        nd[f] += 1
    return sums, ss, nd


@pytest.mark.parametrize("key_min,query_min", [(1, 16), (0, 1)])
def test_pure_distance_heads_give_one_at_every_width(key_min, query_min):
    T = 96
    rng = np.random.default_rng(2)
    mask = _mask(T, key_min, query_min)
    maps = _profile_maps(T, 4, 0.0, rng)
    w = measure.distance_cells(mask)
    r2 = measure.cv_r2_cells(*_accumulate(maps, mask, w), measure.cell_gram(w))
    assert np.allclose(r2, 1.0, atol=1e-9), r2
    if key_min == 0:
        # distance profile plus an arbitrary sink value per query (the same in every document):
        # the sink model explains all
        maps_sink = maps.copy()
        maps_sink[..., :, 0] += rng.normal(size=(1, len(PROFILES), T)) * 2.0
        ws = measure.sink_cells(mask)
        r2s = measure.cv_r2_cells(*_accumulate(maps_sink, mask, ws), measure.cell_gram(ws))
        assert np.allclose(r2s, 1.0, atol=1e-9), r2s


def test_one_mean_per_distance_of_centred_maps_falls_short():
    """Documents the error that the per-query constant removes: the plain model "one mean per
    distance of the centred map" stays below 1 for a broad profile."""
    T = 96
    rng = np.random.default_rng(3)
    mask = _mask(T, 1, 16)
    maps = _profile_maps(T, 4, 0.0, rng)
    w = measure.distance_cells(mask)
    sums, ss, nd = _accumulate(maps, mask, w)
    plain = 1 - sum(ss[f] - 2 * ((sums[1 - f] / (w.sum(0) * nd[1 - f]).clip(1)) * sums[f]).sum(-1)
                    + ((sums[1 - f] / (w.sum(0) * nd[1 - f]).clip(1)) ** 2 * w.sum(0) * nd[f]).sum(-1)
                    for f in (0, 1)) / ss.sum(0)
    names = list(PROFILES)
    assert plain[names.index("linear")] < 0.9
    assert measure.cv_r2_cells(sums, ss, nd, measure.cell_gram(w))[names.index("linear")] == pytest.approx(1.0)


def test_noise_gives_zero_and_a_planted_half_gives_half():
    T = 96
    rng = np.random.default_rng(4)
    mask = _mask(T, 1, 16)
    w = measure.distance_cells(mask)
    G = measure.cell_gram(w)
    noise = rng.normal(size=(8, 3, T, T))
    r2_noise = measure.cv_r2_cells(*_accumulate(noise, mask, w), G)
    assert np.all(np.abs(r2_noise) < 0.05), r2_noise

    d = (np.arange(T)[:, None] - np.arange(T)[None, :]).clip(0, None).astype(np.float64)
    prof = np.stack([5 * np.exp(-d / 20), -0.01 * d, -np.log1p(d)])
    part = _centre(np.broadcast_to(prof, (8, 3, T, T)).copy(), mask)
    nz = _centre(rng.normal(size=(8, 3, T, T)), mask)
    scale = np.sqrt((part ** 2).sum((0, 2, 3)) / (nz ** 2).sum((0, 2, 3)))
    mix = prof[None] + nz * scale[None, :, None, None]
    r2_mix = measure.cv_r2_cells(*_accumulate(mix, mask, w), G)
    assert np.all(np.abs(r2_mix - 0.5) < 0.05), r2_mix


def test_undefined_cases_are_nan():
    T = 12
    mask = _mask(T, 1, 2)
    w = measure.distance_cells(mask)
    G = measure.cell_gram(w)
    sums = np.zeros((2, 1, T))
    assert np.isnan(measure.cv_r2_cells(sums, np.zeros((2, 1)), np.array([1.0, 1.0]), G)).all()
    assert np.isnan(measure.cv_r2_cells(sums, np.ones((2, 1)), np.array([2.0, 0.0]), G)).all()


def test_inputs_are_checked():
    with pytest.raises(ValueError):
        measure.distance_cells(np.ones((4, 4), dtype=bool))  # keys after the query
    with pytest.raises(ValueError):
        measure.cell_gram(-np.ones((2, 2)))
    G = measure.cell_gram(measure.distance_cells(_mask(6, 1, 1)))
    with pytest.raises(ValueError):
        measure.cv_r2_cells(np.zeros((2, 5)), np.zeros(2), np.ones(2), G)


def test_torch_inputs_are_accepted():
    T = 10
    mask = torch.from_numpy(_mask(T, 1, 2))
    w = measure.distance_cells(mask)
    G = measure.cell_gram(w)
    out = measure.cv_r2_cells(torch.zeros(2, 3, T), torch.ones(2, 3), torch.tensor([1.0, 1.0]), G)
    assert out.shape == (3,)


def test_factor_gram_matches_explicit_projection_and_reduces_to_cell_gram():
    T = 8
    mask = _mask(T, 1, 2)
    t = np.arange(T)[:, None].repeat(T, 1)
    s = np.arange(T)[None, :].repeat(T, 0)
    dist, key = (t - s).clip(0, None), s
    G1 = measure.factor_gram(mask, [(dist, T)])
    assert np.allclose(G1, measure.cell_gram(measure.distance_cells(mask)), atol=1e-12)
    G2 = measure.factor_gram(mask, [(dist, T), (key, T)])
    entries = list(zip(*np.nonzero(mask)))
    D = np.zeros((len(entries), 2 * T))
    C = np.zeros((len(entries), len(entries)))
    for r, (tt, ss) in enumerate(entries):
        D[r, tt - ss] = 1.0
        D[r, T + ss] = 1.0
        same = [q for q, (t2, _) in enumerate(entries) if t2 == tt]
        for q in same:
            C[r, q] = (1.0 if q == r else 0.0) - 1.0 / len(same)
    assert G2.shape == (2 * T, 2 * T)
    assert np.allclose(G2, D.T @ C @ D, atol=1e-12)


def test_absolute_key_position_model_separates_sink_heads_from_content():
    """A head that favours a fixed key position (a secondary sink) has almost no distance R2
    but is fully explained by distance + absolute key position; noise is explained by neither."""
    T, n_docs = 96, 6
    rng = np.random.default_rng(5)
    mask = _mask(T, 1, 16)
    t = np.arange(T)[:, None].repeat(T, 1)
    s = np.arange(T)[None, :].repeat(T, 0)
    dist, key = (t - s).clip(0, None), s
    sink1 = np.where(s == 1, 4.0, 0.0) + np.where(s == 2, 1.5, 0.0)
    mix = -0.01 * dist + np.where(s == 1, 3.0, 0.0)
    maps = np.stack([np.broadcast_to(sink1, (n_docs, T, T)), np.broadcast_to(mix, (n_docs, T, T)),
                     rng.normal(size=(n_docs, T, T))], axis=1) + rng.normal(size=(n_docs, 3, T, 1))
    cen = _centre(maps, mask)
    t_idx, s_idx = np.nonzero(mask)
    sums_d, sums_k = np.zeros((2, 3, T)), np.zeros((2, 3, T))
    ss, nd = np.zeros((2, 3)), np.zeros(2)
    for i in range(n_docs):
        f = i % 2
        vals = cen[i][:, t_idx, s_idx]
        for h in range(3):
            sums_d[f, h] += np.bincount(t_idx - s_idx, weights=vals[h], minlength=T)
            sums_k[f, h] += np.bincount(s_idx, weights=vals[h], minlength=T)
        ss[f] += (vals ** 2).sum(-1)
        nd[f] += 1
    r2_dist = measure.cv_r2_cells(sums_d, ss, nd, measure.factor_gram(mask, [(dist, T)]))
    r2_pos = measure.cv_r2_cells(np.concatenate([sums_d, sums_k], -1), ss, nd, measure.factor_gram(mask, [(dist, T), (key, T)]))
    assert r2_dist[0] < 0.1 and r2_pos[0] == pytest.approx(1.0, abs=1e-9)
    assert r2_pos[1] == pytest.approx(1.0, abs=1e-9) and r2_dist[1] < 0.9
    assert abs(r2_pos[2]) < 0.05
