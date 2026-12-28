"""Exploratory token associations. Resample whole documents, paired across all measurements."""

from __future__ import annotations

import numpy as np

from .collect import tercile_labels
from .stats import bootstrap_weights

# Exploratory choices. The support rule is applied to distinct token positions, not windows.
MIN_SWITCHES = 30
MIN_DOCUMENTS = 10
PATHS = ("A4r1", "A4r2", "A4r4", "A4r8")
BUDGET = ("A2", "A2dense")
SIDES = ("q", "k")


def native_states(h, surprisal, onsets):
    """H[t] describes the next prediction. S[t] and prior H both refer to token t."""
    if not (np.isfinite(h).all() and np.isfinite(surprisal[:, 1:]).all()
            and np.isnan(surprisal[:, 0]).all()):
        raise ValueError("Invalid native values or first-token alignment")
    prior = np.full_like(h, np.nan)
    prior[:, 1:] = h[:, :-1]

    # Exploratory assumption: equally weighted z scores over predicted tokens of this offset.
    def z(a):
        v = a[:, 1:].astype(np.float64)
        return (v - v.mean()) / (v.std() or 1.0)

    u = np.full(h.shape, np.nan)
    u[:, 1:] = (z(prior) + z(surprisal)) / 2
    threshold = float(np.quantile(u[:, 1:], 0.70))
    return dict(h=h, prior_h=prior, surprisal=surprisal, u=u, high_u=u >= threshold,
                switch=onsets), threshold


def draws(n_docs, reps, seed):
    """Row zero gives the observed estimate, other rows are document bootstrap weights."""
    return np.vstack([np.full(n_docs, 1 / n_docs), bootstrap_weights(n_docs, reps, seed)])


def interval(values):
    """One scalar and its percentile interval. Empty or singular draws stay undefined."""
    valid = values[1:][np.isfinite(values[1:])]
    if not np.isfinite(values[0]):
        return None
    lo, hi = np.quantile(valid, [0.025, 0.975]) if len(valid) else (None, None)
    return dict(value=float(values[0]), lo=lo, hi=hi, n_boot=len(valid))


def _ratio(num, den):
    return np.divide(num, den, out=np.full_like(num, np.nan, dtype=float), where=den > 0)


def _center(x, edges):
    """Remove a separate intercept for each document x position stratum, ignoring missing t=0."""
    out = x.astype(np.float64, copy=True)
    for part in np.split(out, edges, axis=1):
        if part.size:
            ok = np.isfinite(part)
            mu = _ratio(np.nansum(part, axis=1), ok.sum(axis=1))
            part -= mu[:, None]
    return np.nan_to_num(out)


def series(tokens, masks):
    """Yield named [doc,time,head] outcomes with head indices. Always pair within a head.

    The first axis of every stored mask is head. Empty subgroups have no comparison:
    omit that head on BOTH sides of the contrast, even for the separate slopes.
    """
    heads = np.arange(tokens["ka_gap"].shape[-1])
    for arm in PATHS:
        for side in SIDES:
            key = f"{arm}_{side}_norm"
            yield key, tokens[key], heads
    for arm in ("A1", *BUDGET):
        for side in SIDES:
            prefix = f"{arm}_{side}_"
            yield prefix + "count", tokens[prefix + "count"], heads
            if arm == "A1":
                continue
            mask = masks[arm][side]
            n = mask.sum(-1)
            m = mask.shape[-1] - n
            use = np.flatnonzero((n > 0) & (m > 0))
            if not len(use):
                continue
            for kind in ("rate", "mean"):
                if kind == "rate":  # percentage of the neurons in this group firing
                    d = tokens[prefix + "dense_count"][..., use] * (100.0 / n[use])
                    s = tokens[prefix + "sparse_count"][..., use] * (100.0 / m[use])
                else:
                    d = tokens[prefix + "dense_mean"][..., use]
                    s = tokens[prefix + "sparse_mean"][..., use]
                yield prefix + "dense_" + kind, d, use
                yield prefix + "sparse_" + kind, s, use
                yield prefix + "diff_" + kind, d - s, use


def _design(state, edges, weights):
    h = _center(state["h"], edges)
    prior = _center(state["prior_h"], edges)
    high = state["high_u"]
    low = np.isfinite(state["u"]) & ~high
    ones = np.ones_like(h)
    factors = np.stack([ones, h, prior, high, low], axis=1)
    denominators = (factors ** 2).sum(axis=-1)
    return factors, weights @ denominators


def _effects(y, heads, design, weights):
    """Slopes via centered cross products, group means via ratios of token totals."""
    factors, denominators = design
    if not np.isfinite(y).all():
        raise ValueError("Non-finite measurement in a non-empty group")
    sums = np.einsum("dkt,dth->dkh", factors, y, dtype=np.float64)
    # First column is the equally weighted mean over eligible heads.
    sums = np.concatenate([sums.mean(axis=2, keepdims=True), sums], axis=2)
    num = (weights @ sums.reshape(len(sums), -1)).reshape(len(weights), *sums.shape[1:])
    mean, h, prior, high, low = _ratio(num, denominators[:, :, None]).transpose(1, 0, 2)
    stats = dict(mean=mean, beta_h=h, beta_prior=prior, high=high, low=low, delta_u=high - low)
    return {key: {name: interval(value[:, i]) for name, value in stats.items()}
            for i, key in enumerate(["all", *map(str, heads)])}


def _joint(x, y, weights):
    """Partial slopes from the resampled normal equations. No pseudo-inverse for confounded fits."""
    def cross(a, b):
        xy = a.swapaxes(1, 2) @ b
        return (weights @ xy.reshape(len(xy), -1)).reshape(len(weights), *xy.shape[1:])

    xx, xy = cross(x, x), cross(x, y)
    good = np.linalg.matrix_rank(xx) == x.shape[2]
    beta = np.full_like(xy, np.nan)
    beta[good] = np.linalg.solve(xx[good], xy[good])
    return beta


def ka_analysis(state, gap, classes, edges, weights):
    """Reproduce the grid split, then separate H and S on exactly the same query positions."""
    if not np.isfinite(gap).all():
        raise ValueError("Non-finite KA gap")
    groups = {"all": np.arange(gap.shape[-1])}
    if classes is not None:
        if len(classes) != gap.shape[-1]:
            raise ValueError("Expected one class per query head")
        groups.update({c: np.flatnonzero(np.asarray(classes) == c) for c in sorted(set(classes))})
    y = np.stack([gap[..., idx].mean(-1, dtype=np.float64) for idx in groups.values()], axis=2)
    predictors = {key: state[key].astype(np.float64) for key in ("prior_h", "surprisal")}
    # Saved grid baselines stop at H[T-2]. Do not impute H[T-1] or drop the last query.
    models = {"prior_and_surprisal": 2}
    if "h" in state:
        predictors["h"] = state["h"].astype(np.float64)
        predictors["h"][:, 0] = np.nan  # same support as S, unlike the path analysis
        models["with_current"] = 3
    residual = predictors["surprisal"] - predictors["prior_h"]
    terciles, fits = {}, {}
    for key, x in {**predictors, "residual": residual}.items():
        labels, boundaries = tercile_labels(x)
        if key == "surprisal":
            s_labels = labels
        means, counts = [], []
        for i in range(3):
            mask = labels == i
            counts.append(int(mask.sum()))
            num = weights @ np.einsum("dt,dth->dh", mask, y)
            means.append(_ratio(num, weights @ mask.sum(1, keepdims=True)))
        terciles[key] = dict(edges=boundaries, counts=counts, groups={
            name: dict(means=[interval(m[:, i]) for m in means],
                       upper_minus_lower=interval(means[2][:, i] - means[0][:, i]))
            for i, name in enumerate(groups)})
    x = np.stack([_center(a, edges) for a in predictors.values()], axis=2)
    for label, p in models.items():
        beta = _joint(x[..., :p], y, weights)
        fits[label] = {name: {key: interval(beta[:, j, i])
                              for j, key in enumerate(list(predictors)[:p])}
                       for i, name in enumerate(groups)}
        if p == 2:
            parts = _tercile_parts(x[..., :2], y, beta, s_labels, weights, groups)
    return dict(terciles=terciles, fits=fits, surprisal_trend=parts)


def _tercile_parts(x, y, beta, labels, weights, groups):
    """Put the two slopes on the scale of the observed high-minus-low S gap.

    Use the same within-stratum predictors as in the fitted model. The remainder
    includes differences in document/stratum composition and lack of linear fit.
    """
    means = []
    values = np.concatenate((x, y), axis=2)
    for label in (0, 2):
        mask = labels == label
        sums = np.einsum("dt,dth->dh", mask, values)
        means.append(_ratio(weights @ sums, weights @ mask.sum(1, keepdims=True)))
    diff = means[1] - means[0]
    h, s = (diff[:, :2, None] * beta).transpose(1, 0, 2)
    other = diff[:, 2:] - h - s
    return {name: dict(prior_h=interval(h[:, i]), surprisal=interval(s[:, i]),
                       difference=interval(h[:, i] - s[:, i]), remainder=interval(other[:, i]))
            for i, name in enumerate(groups)}


def switch_sums(y, events):
    """Per-document sums at the two ends of the same transitions. No pair crosses a window."""
    before = np.einsum("dt,dt->d", events[:, 1:], y[:, :-1], dtype=np.float64)
    after = np.einsum("dt,dt->d", events[:, 1:], y[:, 1:], dtype=np.float64)
    return np.column_stack([before, after])


def switch_analysis(sums, counts, weights):
    """One pair per distinct event. Resample documents including those without events."""
    n, docs = int(counts.sum()), int(np.count_nonzero(counts))
    out = dict(n=n, documents=docs, estimates={})
    if n < MIN_SWITCHES or docs < MIN_DOCUMENTS:
        return out
    for name, pair in sums.items():
        before, onset = _ratio(weights @ pair, weights @ counts[:, None]).T
        out["estimates"][name] = dict(before=interval(before), onset=interval(onset),
                                      delta=interval(onset - before))
    return out


def switch_controls(totals, counts, weights):
    """Keep the original event comparison and bootstrap the subgroup contrast jointly."""
    groups = {name: switch_analysis(totals[name], n, weights) for name, n in counts.items()}
    primary = groups.pop("all")
    contrast = {}
    if groups["colon"]["estimates"] and groups["other"]["estimates"]:
        for metric in totals["all"]:
            deltas = []
            for name in ("colon", "other"):
                before, after = totals[name][metric].T
                deltas.append(_ratio(weights @ (after - before), weights @ counts[name]))
            contrast[metric] = interval(deltas[0] - deltas[1])
    return dict(primary, groups=groups, colon_minus_other=contrast)


def analyze_window(state, tokens, masks, classes, edges, weights, events, switch_totals):
    """Process one offset for one seed. Only the distinct event pairs span offsets."""
    design = _design(state, edges, weights)
    effects = {}
    for group, mask in events.items():
        switch_totals[group]["h"] += switch_sums(state["h"], mask)
    for key, y, heads in series(tokens, masks):
        effects[key] = _effects(y, heads, design, weights)
        head_mean = y.mean(axis=2, dtype=np.float64)
        for group, mask in events.items():
            switch_totals[group][key] += switch_sums(head_mean, mask)
    return dict(effects=effects, ka=ka_analysis(state, tokens["ka_gap"], classes, edges, weights))
