"""Known-answer tests for the adapters: our attention arithmetic must equal the library's."""

from __future__ import annotations

import pytest
import torch

from dauerfeuer.adapters import make_adapter


@pytest.mark.parametrize("which", ["neox", "qwen"])
@pytest.mark.parametrize("layer", [0, 1, 2])
def test_self_check_matches_library(which, layer, tiny_neox, tiny_qwen, ids):
    model = tiny_neox if which == "neox" else tiny_qwen
    adapter = make_adapter(model, layer)
    report = adapter.self_check(model, ids, rtol=1e-4)
    assert report["rel_err_attn_out"] < 1e-4
    assert report["rel_err_hook"] < 1e-6  # the library's own output hooked back in
    assert report["rel_err_logits"] < 1e-4  # tiny models barely amplify rounding differences
    assert abs(report["kl_native_vs_rehooked"]) < 1e-9
    assert 0.0 <= report["kl_noise"] < 1e-9 and report["rel_err_logits_noise"] < 1e-4


@pytest.mark.parametrize("which", ["neox", "qwen"])
def test_self_check_judges_each_part(which, tiny_neox, tiny_qwen, ids, monkeypatch):
    """Each judged part of the self-check must be able to fail on its own."""
    model = tiny_neox if which == "neox" else tiny_qwen
    adapter = make_adapter(model, 1)
    with pytest.raises(AssertionError, match="self-check failed"):  # part 3: the KL is judged
        adapter.self_check(model, ids, kl_tol=-1.0)

    true_attend = adapter.attend_native

    def off_by_a_permille(x):  # part 1: our block 0.1 % off
        out = dict(true_attend(x))
        out["out"] = out["out"] * 1.001
        return out

    monkeypatch.setattr(adapter, "attend_native", off_by_a_permille)
    with pytest.raises(AssertionError, match="self-check failed"):
        adapter.self_check(model, ids)
    monkeypatch.setattr(adapter, "attend_native", true_attend)

    true_replaced = adapter.replaced

    def leaky_hook(fn, record=None):  # part 2: a hook that is not transparent
        # (not a constant offset: LayerNorm would remove that before the logits)
        def leak(x):
            out = fn(x)
            return out + 0.1 * out.flip(-1)
        return true_replaced(leak, record)

    monkeypatch.setattr(adapter, "replaced", leaky_hook)
    with pytest.raises(AssertionError, match="self-check failed"):
        adapter.self_check(model, ids)
    monkeypatch.setattr(adapter, "replaced", true_replaced)
    adapter.self_check(model, ids)  # and the intact adapter passes


@pytest.mark.parametrize("which", ["neox", "qwen"])
def test_geometry(which, tiny_neox, tiny_qwen):
    model = tiny_neox if which == "neox" else tiny_qwen
    g = make_adapter(model, 1).geometry
    assert g.d_model == 64 and g.d_head == 16 and g.n_q_heads == 4
    if which == "neox":
        assert g.n_k_heads == 4 and g.q_to_k == (0, 1, 2, 3)
        assert g.rotary_dims == 4 and not g.qk_norm and g.native_qk_bias
    else:
        assert g.n_k_heads == 2 and g.q_to_k == (0, 0, 1, 1)
        assert g.rotary_dims == 16 and g.qk_norm and not g.native_qk_bias


@pytest.mark.parametrize("which", ["neox", "qwen"])
def test_capture_x_equals_full_forward_input(which, tiny_neox, tiny_qwen, ids):
    model = tiny_neox if which == "neox" else tiny_qwen
    adapter = make_adapter(model, 2)
    x_prefix = adapter.capture_x(model, ids)
    x_full = adapter.capture_native(model, ids)["x"]
    assert torch.allclose(x_prefix, x_full, atol=1e-6)


@pytest.mark.parametrize("which", ["neox", "qwen"])
def test_replacement_changes_logits_and_is_removed(which, tiny_neox, tiny_qwen, ids):
    model = tiny_neox if which == "neox" else tiny_qwen
    adapter = make_adapter(model, 1)
    base = model(input_ids=ids).logits
    with adapter.replaced(lambda x: torch.zeros(*x.shape[:2], adapter.geometry.d_model)):
        changed = model(input_ids=ids).logits
    after = model(input_ids=ids).logits
    assert (changed - base).abs().max() > 1e-4
    assert torch.equal(after, base)


@pytest.mark.parametrize("which", ["neox", "qwen"])
def test_post_is_linear_with_fixed_denominator(which, tiny_neox, tiny_qwen, ids):
    """Credit decomposition needs: post(sum of parts) == sum of post(parts) at fixed denominators."""
    model = tiny_neox if which == "neox" else tiny_qwen
    adapter = make_adapter(model, 1)
    x = adapter.capture_x(model, ids)
    q = adapter.native_q(x)
    full, den = adapter.post("q", q)
    a = torch.randn_like(q)
    part1, _ = adapter.post("q", a, denom=den)
    part2, _ = adapter.post("q", q - a, denom=den)
    assert torch.allclose(part1 + part2, full, atol=1e-4, rtol=1e-4)


def test_rope_is_relative(tiny_neox):
    """Scores from rotated vectors depend on positions only through their difference."""
    adapter = make_adapter(tiny_neox, 0)
    d = adapter.geometry.d_head
    torch.manual_seed(0)
    q, k = torch.randn(d), torch.randn(d)
    def score(t, s):
        return float((adapter.rope(q, torch.tensor(t)) * adapter.rope(k, torch.tensor(s))).sum())
    assert abs(score(7, 3) - score(27, 23)) < 1e-4
    assert abs(score(7, 3) - score(7, 4)) > 1e-4


@pytest.mark.network
def test_pythia70m_self_check():
    from dauerfeuer.adapters import load_model

    model, tok = load_model("EleutherAI/pythia-70m")
    ids = tok("The quick brown fox jumps over the lazy dog. " * 6, return_tensors="pt").input_ids[:, :64]
    for layer in (0, 3, 5):
        report = make_adapter(model, layer).self_check(model, ids)
        assert report["rel_err_attn_out"] < 2e-4
        assert report["rel_err_hook"] < 2e-4
        assert report["kl_native_vs_rehooked"] < 1e-6
