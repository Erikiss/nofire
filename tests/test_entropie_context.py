"""Exploratory Q2. Offline checks for exact matching and head-paired resampling."""

import numpy as np
import pytest

from dauerfeuer.entropie_context import context_effects
from dauerfeuer.entropie_report import render_context
from dauerfeuer.entropie_stats import draws


def _example():
    bit = np.tile([0, 1], (3, 6))
    count = np.tile([1, 1, 2, 2, 3, 3], (3, 2))
    h = 20 * np.arange(3)[:, None] + 8 * (np.arange(12) >= 6) + bit
    h[1:] += 2 * count[1:]
    u = bit.astype(float)
    u[:, 0] = np.nan
    state = dict(h=h, high_u=u > 0, u=u)

    # Head 0 has one dense and three sparse neurons. Head 1 has two of each
    # and no comparison within document 0. Heads 2 and 3 lack one group.
    mask = np.array([[1, 0, 0, 0], [1, 1, 0, 0], [0, 0, 0, 0], [1, 1, 1, 1]], bool)
    total = np.repeat(count[..., None], 4, axis=-1).astype(np.int16)
    total[0, :, 1] = 1 + bit[0]
    dense = np.zeros_like(total)
    dense[..., 0] = bit
    dense[1:, :, 0] = 1 - bit[1:]
    dense[..., 1] = bit + (total[..., 1] == 3)
    dense[..., 3] = count
    tokens, masks = {}, {}
    for arm in ("A2", "A2dense"):
        masks[arm] = {"q": mask, "k": mask}
        for side in ("q", "k"):
            tokens[f"{arm}_{side}_count"] = total
            tokens[f"{arm}_{side}_dense_count"] = dense
    return state, tokens, masks


def test_conditional_regressions_and_fixed_head_bootstrap():
    state, tokens, masks = _example()
    weights = draws(3, 150, 2)
    result = context_effects(state, tokens, masks, [6], weights)
    assert set(result) == {"A2_q", "A2_k", "A2dense_q", "A2dense_k"}
    arm = result["A2_q"]
    assert arm["eligible_heads"] == 2

    # Holding the count fixed, a single swap changes the difference by
    # 100 + 100/3 points for head 0, and 50 + 50 points for head 1.
    first = (2 * weights[:, 0] - 1) * (100 + 100 / 3)
    paired = ((first + 100) / 2)[weights[:, 0] < 1]
    lo, hi = np.quantile(paired[1:], [0.025, 0.975])
    assert len(paired) < len(weights)
    # Dropping t=0 also removes t=1 from support because its cell is now a singleton.
    for field, per_doc in (("beta_h", 12), ("delta_u", 10)):
        fit = arm[field]
        assert fit["estimate"] == pytest.approx(dict(value=paired[0], lo=lo, hi=hi, n_boot=len(paired) - 1))
        assert (fit["heads"], fit["documents"], fit["tokens"], fit["head_tokens"]) == (
            2, 3, 3 * per_doc, 5 * per_doc)
        assert fit["per_head"]["0"]["estimate"]["value"] == pytest.approx(first[0])
        assert fit["per_head"]["1"]["estimate"]["value"] == pytest.approx(100.)
        assert fit["per_head"]["1"]["documents"] == 2
    assert "A2dense | k" in "\n".join(render_context(result))


def test_between_cell_variation_alone_does_not_identify_a_slope():
    state, tokens, masks = _example()
    total = tokens["A2_q_count"]
    total[..., 1] = total[..., 0]
    tokens["A2_q_dense_count"][..., 1] = total[..., 1] > 1
    state["h"] = (total[..., 0] + np.arange(3)[:, None] + (np.arange(12) >= 6)) * 0.1
    state["high_u"] = total[..., 0] == 1
    state["u"][:, 1:] = state["high_u"][:, 1:]
    masks["A2dense"]["k"] = np.zeros_like(masks["A2"]["q"])
    tokens["A2dense_k_dense_count"] = np.zeros_like(total)
    result = context_effects(state, tokens, masks, [6], draws(3, 20, 1))
    assert result["A2dense_k"]["eligible_heads"] == 0
    assert result["A2_q"]["eligible_heads"] == 2
    for arm in result.values():
        for field in ("beta_h", "delta_u"):
            assert arm[field]["tokens"] == arm[field]["heads"] == arm[field]["documents"] == 0
            assert arm[field]["estimate"] is None
