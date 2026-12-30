"""Fixed classification and controls for V18 and V19."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import load_config

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "pythia410m_core.yaml"
SEED = 1819
N_CONTROLS = 20


def fit(x):
    from diptest import diptest
    from sklearn.mixture import GaussianMixture
    from threadpoolctl import threadpool_limits

    # The first layer supplies a known point mass. Include a start at that
    # mass as well as ordinary k-means starts, using the same variance floor.
    samples = x[:, None]
    with threadpool_limits(limits=1):
        def gmm(n, starts=1, **kw):
            return GaussianMixture(n, random_state=SEED, n_init=starts, reg_covar=1e-6,
                                   tol=1e-7, max_iter=1000, **kw).fit(samples)
        one, two = gmm(1), gmm(2, 20)
        if np.count_nonzero(x == 0) > 1:
            extra = gmm(2, means_init=np.array([[0.], [x.mean()]]),
                        precisions_init=np.array([[[1e6]], [[1 / x.var()]]]))
            two = max((two, extra), key=lambda m: m.score(samples))
        if not one.converged_ or not two.converged_:
            raise ValueError("GMM failed to converge")
        bic1, bic2 = one.bic(samples), two.bic(samples)
        order = np.argsort(two.means_.ravel())
        labels = (two.predict(samples) == order[1] if bic1 - bic2 > 10
                  else x > np.median(x))
    dip, p = diptest(x)
    stats = dict(bic1=bic1, bic2=bic2, delta_bic=bic1 - bic2, dip=dip, p=p,
                 weights=two.weights_[order], means=two.means_.ravel()[order],
                 stds=np.sqrt(two.covariances_.ravel()[order]),
                 quantiles=np.quantile(x, [.05, .25, .5, .75, .95]))
    return stats, labels


def classify(rows):
    k, m = rows["K"], rows["M"]
    dense = rows["rate"].astype(np.float64) >= load_config(CONFIG).eval.dense_primary
    if not (np.isfinite(k).all() and (k > 0).all() and np.isfinite(m).all()
            and (~dense).any(1).all() and (rows["reconstruction"] < .001).all()):
        raise ValueError("Invalid reconstruction, metric or empty control stratum")
    # Embedding is the only source in layer zero. Remove numerical noise.
    if not np.allclose(k[0], 1, atol=1e-4):
        raise ValueError("Layer 0 must have K=1")
    k[0] = 1.
    medians = np.array([np.median(layer[~d]) for layer, d in zip(k, dense)])
    log_ratio = np.log(k / medians[:, None])
    result, labels = fit(log_ratio[dense])
    group = np.full(dense.shape, -1, dtype=np.int8)
    group[dense] = labels
    result.update(n=dense.sum(), k_controls=medians, M_dense=np.median(m[dense]),
                  M_controls=np.median(m[~dense]), without_layer0=fit(log_ratio[1:][dense[1:]])[0],
                  counts={str(i): (group == i).sum(1) for i in (-1, 0, 1)})
    rows.update(log_ratio=log_ratio, group=group)
    return result


def groups(group):
    return {"high": group == 1, "low": group == 0, "all": group >= 0}


def controls(group):
    """Independent groups. No duplicate units within any one control."""
    rng = np.random.default_rng(SEED)
    masks = {}
    for name, chosen in groups(group).items():
        need = chosen.sum(1)
        available = group < 0
        if (need > available.sum(1)).any():
            continue
        masks[name] = np.zeros((N_CONTROLS, *group.shape), bool)
        for mask in masks[name]:
            for layer, count in enumerate(need):
                options = np.flatnonzero(available[layer])
                mask[layer, rng.choice(options, count, replace=False)] = True
    return masks


def intervals(rows, metrics):
    """Percentile bootstrap of mean per-neuron failure rates, paired across conditions."""
    rng = np.random.default_rng(SEED)
    summary = {}
    for name, chosen in groups(rows["group"]).items():
        if name == "all":
            continue
        x = np.stack([rows[k][chosen] for k in metrics], axis=1).astype(float)
        indices = rng.integers(len(x), size=(1000, len(x)))
        draws = np.concatenate([x[idx].mean(1) for idx in np.split(indices, 20)])
        summary[name] = dict(zip(metrics, np.vstack([x.mean(0), np.quantile(draws, [.025, .975], axis=0)]).T))
    return summary


def reduced_groups(group):
    """Supplement only. Retain as much of each stratum as can be matched."""
    rng = np.random.default_rng(SEED + 1)
    available = group < 0
    for name, chosen in groups(group).items():
        target = chosen.sum(1)
        counts = np.minimum(target, available.sum(1))
        if np.array_equal(counts, target):
            continue

        def draw(pool):
            mask = np.zeros_like(pool)
            for i, n in enumerate(counts):
                mask[i, rng.choice(np.flatnonzero(pool[i]), n, replace=False)] = True
            return mask

        yield name, draw(chosen), np.stack([draw(available) for _ in range(N_CONTROLS)])
