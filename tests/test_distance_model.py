"""Known answers for the cell models of centred maps: the numerics (measure.cell_gram,
measure.factor_gram, measure.cv_r2_cells) and the accumulator that the characterisation and the
comparison use (characterize.DistanceR2: r2, r2_pos, r2_key, r2_sink)."""
import numpy as np
import pytest
import torch

from dauerfeuer import characterize as ch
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


def _cells(cell_of, t: int, s: int) -> tuple:
    """The cells of entry (t, s): ``cell_of`` returns one cell or a tuple of cells (one per factor)."""
    c = cell_of(t, s)
    return c if isinstance(c, tuple) else (c,)


def _design(mask: np.ndarray, cell_of) -> tuple[np.ndarray, list[tuple[int, int]], int]:
    """Explicit design of "one value per cell (of every factor) + one constant per query" over
    the admissible entries: rows = entries, columns = cells then queries."""
    entries = [(int(t), int(s)) for t, s in zip(*np.nonzero(mask))]
    cells = sorted({c for t, s in entries for c in _cells(cell_of, t, s)})
    col = {c: i for i, c in enumerate(cells)}
    queries = sorted({t for t, _ in entries})
    qcol = {t: len(cells) + i for i, t in enumerate(queries)}
    X = np.zeros((len(entries), len(cells) + len(queries)))
    for r, (t, s) in enumerate(entries):
        for c in _cells(cell_of, t, s):
            X[r, col[c]] = 1.0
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


# --------------------------------------------------------------------------- the accumulator
# The same known answers through characterize.DistanceR2 (r2, r2_pos, r2_key, r2_sink).
def _class_r2(maps: np.ndarray, key_min: int, query_min: int, folds=None) -> tuple[dict, ch.DistanceR2]:
    """Every model's R2 (numpy) of maps ``[N, H, T, T]`` (float64) fed to a ``characterize.DistanceR2``."""
    N, H, T, _ = maps.shape
    acc = ch.DistanceR2(H, T, key_min=key_min, query_min=query_min)
    acc.update(torch.from_numpy(np.ascontiguousarray(maps)), [i % 2 for i in range(N)] if folds is None else folds)
    out = {"r2": acc.r2().numpy(), "r2_pos": acc.r2_pos().numpy(), "r2_key": acc.r2_key().numpy()}
    if key_min == 0:
        out["r2_sink"] = acc.r2_sink().numpy()
    return out, acc


def _grid(T: int) -> tuple[np.ndarray, np.ndarray]:
    """Distance ``t - s`` (clipped at 0) and key position ``s`` of every entry of a ``[T, T]`` map."""
    t = np.arange(T)[:, None].repeat(T, 1)
    s = np.arange(T)[None, :].repeat(T, 0)
    return (t - s).clip(0, None), s


@pytest.mark.parametrize("key_min,query_min", [(1, 16), (0, 1)])
def test_accumulator_gives_one_for_pure_distance_heads_at_every_width(key_min, query_min):
    """Known answer of the corrected model through the class: scores f(t - s) + g(t) (per-query
    constants included) give r2 = 1 and r2_pos = 1 for profiles from the previous token to a
    linear trend.  The class before the correction (one mean per distance of the centred maps)
    gave 0.79 (keys s >= 1) and 0.75 (all keys) for 5 exp(-d/200) here."""
    T = 96
    rng = np.random.default_rng(12)
    maps = _profile_maps(T, 4, 0.0, rng)
    r2, _ = _class_r2(maps, key_min, query_min)
    assert np.allclose(r2["r2"], 1.0, atol=1e-9), r2["r2"]
    assert np.allclose(r2["r2_pos"], 1.0, atol=1e-9), r2["r2_pos"]
    if key_min == 0:
        assert np.allclose(r2["r2_sink"], 1.0, atol=1e-9), r2["r2_sink"]


def test_accumulator_separates_key_position_heads_from_distance_heads():
    """A head that favours fixed keys (a second sink at keys 1 and 2) and a head with an
    arbitrary key profile a(s): r2_key = r2_pos = 1, but the distance explains almost nothing.
    A head f(t - s) + a(s) + g(t): only r2_pos is 1."""
    T, N = 96, 6
    rng = np.random.default_rng(13)
    dist, key = _grid(T)
    sink = np.where(key == 1, 4.0, 0.0) + np.where(key == 2, 1.5, 0.0)
    a = rng.normal(size=T)[key]  # an arbitrary (non-linear) function of the key position
    both = 5.0 * np.exp(-dist / 5.0) + 2.0 * a
    heads = np.stack([sink, a, both])  # [3, T, T]
    maps = heads[None] + 3.0 * rng.normal(size=(N, 3, T, 1))  # plus a constant per document and query
    r2, _ = _class_r2(maps, 1, 16)
    assert np.allclose(r2["r2_key"][:2], 1.0, atol=1e-9) and np.allclose(r2["r2_pos"], 1.0, atol=1e-9)
    assert r2["r2"][0] < 0.1 and r2["r2"][1] < 0.2  # below the old content threshold: a sink head looked like content
    assert r2["r2"][2] < 0.9 and r2["r2_key"][2] < 0.9  # neither factor alone explains the sum


@pytest.mark.parametrize("key_min,query_min", [(0, 1), (1, 16)])
def test_accumulator_sink_head(key_min, query_min):
    """Distance profiles plus an arbitrary value per query position at the sink key s = 0 (the
    same in every document): with all keys the sink model explains everything and the distance
    model does not; without the sink key (primary variant) the distance model explains all."""
    T = 96
    rng = np.random.default_rng(14)
    maps = _profile_maps(T, 4, 0.0, rng)
    maps[..., :, 0] += rng.normal(size=(1, len(PROFILES), T)) * 4.0
    r2, _ = _class_r2(maps, key_min, query_min)
    if key_min == 0:
        assert np.allclose(r2["r2_sink"], 1.0, atol=1e-9), r2["r2_sink"]
        assert (r2["r2"] < 0.99).all(), r2["r2"]
    else:
        assert np.allclose(r2["r2"], 1.0, atol=1e-9), r2["r2"]


def test_per_query_constants_change_nothing():
    """The softmax ignores a constant per document and query, and so does every model: adding
    large random constants changes neither the statistics nor any R2."""
    T, N, H = 48, 6, 3
    rng = np.random.default_rng(15)
    dist, key = _grid(T)
    base = np.stack([5.0 * np.exp(-dist / 30.0), np.where(key == 1, 3.0, 0.0), np.zeros((T, T))])
    maps = base[None] + rng.normal(size=(N, H, T, T))
    shifted = maps + 1e3 * rng.normal(size=(N, H, T, 1))
    for key_min, query_min in ((1, 8), (0, 1)):
        r2_a, acc_a = _class_r2(maps, key_min, query_min)
        r2_b, acc_b = _class_r2(shifted, key_min, query_min)
        for name in ("sum_dist", "sum_key", "sum_sq", "sum_sink"):
            assert torch.allclose(getattr(acc_a, name), getattr(acc_b, name), rtol=1e-9, atol=1e-8), name
        for name, value in r2_a.items():
            assert np.allclose(value, r2_b[name], atol=1e-10), name


@pytest.mark.parametrize("key_min,query_min", [(1, 3), (0, 1), (1, 0)])
def test_accumulator_equals_explicit_least_squares(key_min, query_min):
    """r2, r2_pos, r2_key (and r2_sink) of the class == explicit least squares with one constant
    per document and query, on maps with distance, key and sink structure plus noise."""
    T, N, H = 9, 5, 3
    rng = np.random.default_rng(16)
    mask = _mask(T, key_min, query_min)
    dist, key = _grid(T)
    base = np.stack([2.0 * np.exp(-dist / 3.0), rng.normal(size=T)[key], np.zeros((T, T))])
    maps = base[None] + 0.8 * rng.normal(size=(N, H, T, T)) + rng.normal(size=(N, H, T, 1))
    maps[:, :, :, 0] += 1.5 * rng.normal(size=(1, H, T))
    folds = [0, 1, 1, 0, 1]
    r2, _ = _class_r2(maps, key_min, query_min, folds)
    models = {"r2": lambda t, s: t - s, "r2_key": lambda t, s: s, "r2_pos": lambda t, s: (t - s, T + s)}
    if key_min == 0:
        models["r2_sink"] = lambda t, s: (T + t) if s == 0 else (t - s)
    for name, cell_of in models.items():
        want = [_brute_cv_r2(maps[:, h], folds, mask, cell_of) for h in range(H)]
        assert np.allclose(r2[name], want, atol=1e-10), (name, r2[name], want)


def test_accumulator_noise_gives_zero_and_a_planted_half_gives_half():
    T = 96
    rng = np.random.default_rng(17)
    mask = _mask(T, 1, 16)
    r2_noise, _ = _class_r2(rng.normal(size=(8, 3, T, T)), 1, 16)
    for name, value in r2_noise.items():
        assert np.all(np.abs(value) < 0.05), (name, value)
    dist, _ = _grid(T)
    prof = np.stack([5 * np.exp(-dist / 20), -0.01 * dist, -np.log1p(dist)])
    part = _centre(np.broadcast_to(prof, (8, 3, T, T)).copy(), mask)
    nz = _centre(rng.normal(size=(8, 3, T, T)), mask)
    scale = np.sqrt((part ** 2).sum((0, 2, 3)) / (nz ** 2).sum((0, 2, 3)))  # noise of the same centred variance
    r2_mix, _ = _class_r2(prof[None] + nz * scale[None, :, None, None], 1, 16)
    assert np.all(np.abs(r2_mix["r2"] - 0.5) < 0.05), r2_mix["r2"]
    assert np.all(np.abs(r2_mix["r2_pos"] - 0.5) < 0.05), r2_mix["r2_pos"]


def test_accumulator_sums_float32_maps_in_float64():
    """The score maps of the model pass are float32; every statistic must be the float64 sum of
    the float32 centred scores that ``update`` returns.  Known answer by explicit numpy sums.
    With key offsets of size 3e4 the per-key sums reach 3e6, where float32 partial sums would be
    off by about 0.1-0.4 (measured); float64 sums agree to rounding."""
    T, N, H = 64, 4, 2
    rng = np.random.default_rng(19)
    dist, key = _grid(T)
    maps = (3e4 * rng.normal(size=T)[key] + rng.normal(size=(N, H, T, T))).astype(np.float32)
    folds = [0, 1, 1, 0]
    for key_min, query_min in ((1, 8), (0, 1)):
        acc = ch.DistanceR2(H, T, key_min=key_min, query_min=query_min)
        centred = acc.update(torch.from_numpy(maps), folds)
        assert centred.dtype == torch.float32
        c = centred.double().numpy()  # exact copies of the float32 values
        mask = _mask(T, key_min, query_min)
        for f in (0, 1):
            docs = [i for i in range(N) if folds[i] == f]
            want = {"sum_key": c[docs].sum((0, 2)),
                    "sum_dist": np.stack([np.bincount(dist[mask], weights=c[docs][:, h][:, mask].sum(0), minlength=T)
                                          for h in range(H)]),
                    "sum_sq": (c[docs] ** 2).sum((0, 2, 3)),
                    "sum_sink": c[docs][:, :, :, 0].sum(0) if key_min == 0 else np.zeros((H, T))}
            assert np.abs(want["sum_key"]).max() > 1e6  # the premise: float32 sums would be off here
            for name, value in want.items():
                got = getattr(acc, name)[f].numpy()
                assert got.dtype == np.float64
                assert np.allclose(got, value, rtol=1e-12, atol=1e-6), (name, np.abs(got - value).max())


def test_raw_statistics_rebuild_the_accumulator():
    """``raw()`` holds everything the models need: ``from_raw`` gives the same R2 of every model
    and the same profile; the returned arrays are copies; the Gram matrices of a model are built
    once per (T, key_min, query_min), equal an explicit computation and cannot be modified."""
    T, N, H = 40, 6, 2
    rng = np.random.default_rng(18)
    maps = rng.normal(size=(N, H, T, T)) + 2.0 * np.exp(-_grid(T)[0] / 4.0)
    for key_min, query_min in ((1, 8), (0, 1)):
        r2, acc = _class_r2(maps, key_min, query_min)
        raw = acc.raw()
        assert set(raw) == set(ch.DistanceR2.RAW_FIELDS)
        assert int(raw["key_min"]) == key_min and int(raw["query_min"]) == query_min
        again = ch.DistanceR2.from_raw({name: np.asarray(value) for name, value in raw.items()})
        r2_again = {"r2": again.r2().numpy(), "r2_pos": again.r2_pos().numpy(), "r2_key": again.r2_key().numpy()}
        if key_min == 0:
            r2_again["r2_sink"] = again.r2_sink().numpy()
        for name, value in r2.items():
            assert np.array_equal(value, r2_again[name]), name
        assert torch.allclose(again.profile(), acc.profile(), rtol=0.0, atol=0.0, equal_nan=True)
        before = raw["sum_dist"].copy()
        acc.update(torch.from_numpy(maps[:1]), 0)
        assert np.array_equal(raw["sum_dist"], before)  # a copy, not a view of the accumulator
    with pytest.raises(ValueError):
        ch.DistanceR2.from_raw({**raw, "sum_key": np.zeros((2, H, T + 1))})
    with pytest.raises(ValueError):
        ch.DistanceR2.from_raw({name: value for name, value in raw.items() if name != "sum_key"})
    # the Gram matrix of every model: built once, shared, read-only, equal to an explicit computation
    dist, key = _grid(T)
    mask = _mask(T, 1, 8)
    a, b = ch.DistanceR2(H, T, key_min=1, query_min=8), ch.DistanceR2(3, T, key_min=1, query_min=8)
    a.r2_pos(), b.r2_pos()
    G, Gp = a._gram("pos")
    assert G is b._gram("pos")[0] and Gp is b._gram("pos")[1]
    assert np.allclose(G, measure.factor_gram(mask, [(dist, T), (key, T)]), atol=1e-12)
    with pytest.raises(ValueError):
        G[0, 0] = 1.0
