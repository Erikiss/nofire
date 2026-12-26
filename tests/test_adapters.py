"""Known-answer tests for the adapters: our attention arithmetic must equal the library's."""

from __future__ import annotations

import dataclasses

import pytest
import torch

from dauerfeuer.adapters import make_adapter, rotate_half

ROPE_DIMS = (8, 16, 32, 128)
MAX_POSITIONS = 1024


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


def _table_of_length(rot: int, base: float, T: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The rotary table of exactly ``T`` positions, as the adapter built one per length before
    it kept one table per dtype: float32 angles, cos and sin (a float64 table is this one,
    converted)."""
    inv_freq = 1.0 / (base ** (torch.arange(0, rot, 2, dtype=torch.float32) / rot))
    freqs = torch.arange(T, dtype=torch.float32)[:, None] * inv_freq[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def _count_builds(monkeypatch, adapter) -> list[tuple[int, torch.dtype]]:
    """Every rotary table the adapter's class builds from now on, as (positions, dtype)."""
    built = []
    real = type(adapter)._build_rope_tables

    def spy(self, T, dtype):
        built.append((T, dtype))
        return real(self, T, dtype)

    monkeypatch.setattr(type(adapter), "_build_rope_tables", spy)
    return built


@pytest.mark.parametrize("which", ["neox", "qwen"])
def test_rope_table_slices_equal_tables_of_their_own_length(which, tiny_neox, tiny_qwen, monkeypatch):
    """Every length from 1 to 1024 positions, asked in an order in which the kept table both
    grows and is sliced: bit for bit the table of that length alone, float32 and float64, for
    several rotary widths.  A table is built only when more positions are asked than it holds
    (the records of the order), each time of exactly the length asked."""
    model = tiny_neox if which == "neox" else tiny_qwen
    order = (torch.randperm(MAX_POSITIONS, generator=torch.Generator().manual_seed(0)) + 1).tolist()
    records = [T for i, T in enumerate(order) if T > max(order[:i], default=0)]
    assert 3 < len(records) and order[0] < MAX_POSITIONS  # it grows, and slices before and after
    built = _count_builds(monkeypatch, make_adapter(model, 1))
    for rot in ROPE_DIMS:
        adapter = make_adapter(model, 1)
        adapter.geometry = dataclasses.replace(adapter.geometry, rotary_dims=rot)
        built.clear()
        for T in order:
            ref_cos, ref_sin = _table_of_length(rot, adapter.geometry.rope_base, T)
            for dtype in (torch.float32, torch.float64):
                cos, sin = adapter.rope_tables(T, dtype)
                assert cos.shape == sin.shape == (T, rot) and cos.dtype == sin.dtype == dtype
                assert torch.equal(cos, ref_cos.to(dtype)) and torch.equal(sin, ref_sin.to(dtype)), (rot, T, dtype)
        assert built == [(T, dtype) for T in records for dtype in (torch.float32, torch.float64)]


@pytest.mark.parametrize("which", ["neox", "qwen"])
def test_rope_keeps_one_table_per_dtype_however_many_lengths_are_asked(which, tiny_neox, tiny_qwen):
    """The credit kernels rotate at explicit positions and ask for ``max(pos) + 1`` positions,
    a different length almost every time; forward passes ask for their sequence length.  After
    hundreds of such calls the adapter holds one table per dtype (on its one device) of the
    most positions asked, and every rotation is bit for bit the one with a table of the call's
    own length."""
    model = tiny_neox if which == "neox" else tiny_qwen
    adapter = make_adapter(model, 1)
    g = adapter.geometry
    rot = g.rotary_dims

    def rotated(v, cos, sin):  # the rotation of ``rope`` with the given tables
        out = v[..., :rot] * cos + rotate_half(v[..., :rot]) * sin
        return torch.cat((out, v[..., rot:]), dim=-1)

    gen = torch.Generator().manual_seed(0)
    most = {torch.float32: 0, torch.float64: 0}
    for i in range(400):
        dtype = (torch.float32, torch.float64)[i % 2]
        if i % 10 == 9:  # a forward pass over a sequence of T positions
            T = int(torch.randint(1, 200, (1,), generator=gen))
            v = torch.randn(2, T, g.n_q_heads, g.d_head, generator=gen, dtype=dtype)
            cos, sin = (t.to(dtype)[:, None, :] for t in _table_of_length(rot, g.rope_base, T))
            assert torch.equal(adapter.rope(v), rotated(v, cos, sin))
        else:  # the write vectors of a chunk of links, rotated at their positions
            T = int(torch.randint(1, MAX_POSITIONS + 1, (1,), generator=gen))
            pos = torch.randint(0, T, (6, 5), generator=gen)
            pos[2, 3] = T - 1
            v = torch.randn(6, 5, g.d_head, generator=gen, dtype=dtype)
            cos, sin = (t.to(dtype)[pos] for t in _table_of_length(rot, g.rope_base, T))
            assert torch.equal(adapter.rope(v, pos), rotated(v, cos, sin))
        most[dtype] = max(most[dtype], T)
    held = {key: (tuple(cos.shape), tuple(sin.shape)) for key, (cos, sin) in adapter._rope_cache.items()}
    assert held == {(dtype, "cpu"): ((n, rot), (n, rot)) for dtype, n in most.items()}


@pytest.mark.parametrize("which", ["neox", "qwen"])
def test_moving_the_adapter_drops_the_rotary_tables_of_its_old_device(which, tiny_neox, tiny_qwen):
    """Tables are kept per (dtype, device): moving the adapter drops the tables of the device it
    leaves (nothing keeps them alive there), and tables are built on the new device.  ("meta" is
    the other device a machine without a GPU has; the model itself stays where it is.)"""
    model = tiny_neox if which == "neox" else tiny_qwen
    adapter = make_adapter(model, 1)
    rot = adapter.geometry.rotary_dims
    adapter.rope_tables(40, torch.float64)
    adapter.rope_tables(10, torch.float32)
    held = {key: tuple(cos.shape) for key, (cos, _) in adapter._rope_cache.items()}
    assert held == {(torch.float64, "cpu"): (40, rot), (torch.float32, "cpu"): (10, rot)}
    assert adapter.to("meta") is adapter and adapter.device.type == "meta"
    assert adapter._rope_cache == {}
    cos, sin = adapter.rope_tables(20, torch.float32)
    assert cos.device.type == sin.device.type == "meta" and cos.shape == sin.shape == (20, rot)
    assert cos.dtype == sin.dtype == torch.float32
    held = {key: tuple(cos.shape) for key, (cos, _) in adapter._rope_cache.items()}
    assert held == {(torch.float32, "meta"): (20, rot)}
    assert all(p.device.type == "cpu" for p in model.parameters())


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
