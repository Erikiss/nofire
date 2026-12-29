"""Observable coordinates, six implications and paired document inference."""

from __future__ import annotations

import numpy as np

from .entropie_stats import MIN_DOCUMENTS, MIN_SWITCHES, draws, interval
from .nullpunkt_bootstrap import median_tail
from .nullpunkt_stats import REPS, judge

PERMUTATIONS = 199
ALPHA = .05
SHARE = .5
RNG = 0
ONTOLOGY = {
    "intervention": ["seed", "stage", "reference=A2"],
    "KA": ["document", "head", "head_class", "key", "sink=0"],
    "KN": ["document", "query", "target=query+1", "sentence_start", "word_class",
           "word_internal", "language_anchor", "script", "script_change", "split_byte"],
}
# One rule per row. A coordinate can provide independent evidence for the same label.
RULES = {
    "sink": ("Nullpunkt-Artefakt", "KA(key=0) > 0.5 * KA and KA > 0"),
    "form": ("Form-Läsion", "KN(closed) > KN(frequency-matched open)"),
    "inside": ("Form-Läsion", "KN(word-internal) > KN(word-start)"),
    "content": ("Inhalts-Läsion", "KN(frequency-matched open) > KN(closed)"),
    "switch": ("Switching", "KN(script-change or language-change) > KN(continuity)"),
    "tail": ("multifokal", "KN+(top 1%) > 0.5 * KN+"),
}
PLAN = dict(ontology=ONTOLOGY, rules=RULES, share=SHARE, top_fraction=.01,
            bootstrap_documents=REPS, seed=RNG, permutations=PERMUTATIONS, alpha=ALPHA,
            ties=dict(rtol=1e-12, atol=1e-14),
            support_per_group=dict(tokens=MIN_SWITCHES, documents=MIN_DOCUMENTS),
            selection="positive damage and margin: even point estimates > 0, odd paired 95% lower bounds > 0",
            randomization="within document, shuffle target labels or random key among first 32 "
                          "for queries >=31; one-sided plus-one p <= .05; tail invariant",
            document_split="even fit, odd inference; tasks use two separate sets of 30",
            decision="all lower limits >0: supported; any upper limit <0: refuted; otherwise open")


def ratio(a, b):
    return np.divide(a, b, out=np.full_like(a, np.nan, dtype=float), where=b > 0)


def effects(kn, pair, weights):
    """Two possibly unbalanced groups. Missing support must never count as a zero."""
    means, sizes = [], []
    for mask in pair:
        n = mask.sum(1)
        sizes.append([int(n.sum()), int(np.count_nonzero(n))])
        means.append(ratio(weights @ (kn * mask).sum(1), weights @ n))
    contrast = means[0] - means[1]
    if any(n < MIN_SWITCHES or d < MIN_DOCUMENTS for n, d in sizes):
        contrast[:] = np.nan
    return contrast, dict(support=sizes, means=[interval(m) for m in means])


def _null(kn, pairs, keys):
    """Use the same permutations across coordinates. Control for document identity."""
    rng = np.random.default_rng(RNG)
    usable = {k: (a / a.sum() - b / b.sum()).ravel() for k, (a, b) in pairs.items()
              if a.any() and b.any()}
    null = {k: [] for k in usable}
    if usable:
        matrix = np.stack(list(usable.values()))
        for _ in range(PERMUTATIONS):
            shuffled = rng.permuted(kn, axis=1)
            for k, x in zip(usable, matrix @ shuffled.ravel()):
                null[k].append(x)
    ix = rng.integers(keys.shape[1], size=(PERMUTATIONS, len(keys)))
    null["sink"] = keys[np.arange(len(keys)), ix].mean(1)
    return null


def _evidence(kn, keys, pairs, weights):
    total = weights @ keys.sum(1)
    positive = np.maximum(kn, 0)
    counts = np.rint(weights * len(kn)).astype(int)
    _, tail = median_tail(positive, counts)
    mass = weights @ positive.mean(1)
    margins = dict(sink=weights @ keys[:, 0] - SHARE * total, tail=tail - SHARE * mass)
    details = {"sink": dict(total=interval(total), share=interval(ratio(weights @ keys[:, 0], total))),
               "tail": dict(share=interval(ratio(tail, mass)))}
    for key, pair in pairs.items():
        margins[key], details[key] = effects(kn, pair, weights)
    return margins, details


def select(kn, keys, pairs):
    """Pass only even rows here. No thresholds are estimated from the test fold."""
    margins, _ = _evidence(kn, keys, pairs, np.full((1, len(kn)), 1 / len(kn)))
    return [k for k, x in margins.items() if x[0] > 0 and (k != "sink" or keys.sum() > 0)
            and (k not in pairs or kn[pairs[k][0]].mean() > 0)]


def test_rules(kn, keys, early, pairs, selected):
    """Apply frozen rules to odd rows only. Early keys have exactly equal query exposure."""
    weights = draws(len(kn), REPS, RNG)
    margins, details = _evidence(kn, keys, pairs, weights)
    null = _null(kn, pairs, early)
    records = {}
    for key, x in margins.items():
        p = random_mean = None
        if key in null and np.isfinite(x[0]):
            observed = early[:, 0].mean() if key == "sink" else x[0]
            # Identical labelings can differ by roundoff across reduction orders.
            samples = np.asarray(null[key])
            random_mean = float(samples.mean())
            at_least = (samples >= observed) | np.isclose(samples, observed, **PLAN["ties"])
            p = float((1 + np.count_nonzero(at_least)) / (PERMUTATIONS + 1))
        comparisons = {"margin": x}
        if key == "sink":
            comparisons["total"] = weights @ keys.sum(1)
        if key in pairs and np.isfinite(x[0]):
            mask = pairs[key][0]
            comparisons["damage"] = ratio(weights @ (kn * mask).sum(1), weights @ mask.sum(1))
        decision = judge(comparisons)
        fires = (key in selected and decision["status"] == "bestätigt"
                 and (key == "tail" or (p is not None and p <= ALPHA)))
        records[key] = dict(**details[key], **decision, even=key in selected, p_random=p,
                            null_mean=random_mean, fires=fires)
    return records


def pairs_for(masks, coords, fold):
    """The primary lexical contrast uses words only. Punctuation is reported separately."""
    form = masks["matched_closed"], masks["matched_open"]
    pairs = dict(form=form, content=form[::-1], inside=(coords["word_internal"], coords["word_start"]),
                 switch=(coords["switch"], coords["stable"]))
    return {k: (a[fold::2], b[fold::2]) for k, (a, b) in pairs.items()}


def pooled(rows):
    """Pool seeds at the same sites. Include the differential lesion in the rule table."""
    from .nullpunkt_stats import _pool

    data = _pool(rows)
    data["delta"] = {k: data["1"][k] - data["0"][k] for k in data["0"]}
    return data


def evaluate(rows, masks, coords, selected=None):
    pairs = pairs_for(masks, coords, int(selected is not None))
    data = pooled(rows)
    if selected is None:
        return {k: select(row["kn"], row["keys"], pairs) for k, row in data.items()}
    return {k: test_rules(**row, pairs=pairs, selected=selected[k]) for k, row in data.items()}
