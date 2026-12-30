"""Independent native NeoX and explicit small-tensor checks, entirely offline."""

from contextlib import ExitStack

import numpy as np
import pytest
import torch

from dauerfeuer import carmichael_stats as stats
from dauerfeuer.carmichael_components import reference, statistics
from dauerfeuer.carmichael_probe import intervene


@pytest.fixture
def model():
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1819)
        net = GPTNeoXForCausalLM(GPTNeoXConfig(
            vocab_size=39, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
            num_attention_heads=4, max_position_embeddings=128, attn_implementation="sdpa",
        )).eval().requires_grad_(False)
        for name, p in net.named_parameters():
            if name.endswith("bias"):
                p.normal_(std=.012)
            elif "layernorm" in name:
                p.uniform_(.6, 1.4)
        return net


def test_reference_matches_native_and_explicit_components(model):
    docs = np.random.default_rng(14).integers(0, 39, (5, 17))
    rows = reference(model, docs, batch_size=2)
    layers = model.gpt_neox.layers
    heads, pre, outputs = [], [], []
    with ExitStack() as s:
        for layer in layers:
            s.enter_context(layer.attention.dense.register_forward_pre_hook(
                lambda _, args: heads.append(args[0])))
            s.enter_context(layer.mlp.dense_h_to_4h.register_forward_hook(
                lambda _, args, y: pre.append(y)))
            s.enter_context(layer.mlp.register_forward_hook(lambda _, args, y: outputs.append(y)))
        hidden = model.gpt_neox(torch.from_numpy(docs), use_cache=False,
                                output_hidden_states=True).hidden_states

    parts = [hidden[0]]
    h = model.config.num_attention_heads
    for i, layer in enumerate(layers):
        ln, linear = layer.post_attention_layernorm, layer.mlp.dense_h_to_4h
        sigma = (hidden[i].var(-1, correction=0, keepdim=True) + ln.eps).sqrt()
        a = torch.stack([((x - x.mean(-1, keepdim=True)) * ln.weight / sigma) @ linear.weight.T
                         for x in parts]).flatten(1, 2).double()
        b = linear(ln.bias)
        p = pre[i].flatten(0, 1).double()
        torch.testing.assert_close(a.sum(0) + b, p, atol=2e-6, rtol=1e-5)
        expected = dict(K=a.var(1).sum(0) / p.var(0), M=p.mean(0) / p.std(0, correction=0),
                        F=(b + a.mean(1).sum(0)).abs() / p.abs().mean(0),
                        rate=(p > 0).float().mean(0), below=(p < 0).float().mean(0),
                        activation=torch.nn.functional.gelu(p).mean(0))
        for key, value in expected.items():
            np.testing.assert_allclose(rows[key][i], value, rtol=2e-5, atol=2e-6, err_msg=key)
        out = layer.attention.dense
        parts.extend(x @ w.T + out.bias / h for x, w in
                     zip(heads[i].chunk(h, -1), out.weight.chunk(h, 1)))
        parts.append(outputs[i])

    # An omitted upstream signal must stop the run, even if its bias was retained.
    with pytest.raises(ValueError, match="reconstruction"):
        statistics(layers[1], hidden[1], [(hidden[0], None)], h, pre[1].flatten(0, 1), None)


def test_mean_intervention_and_first_copy_target(model):
    rng = np.random.default_rng(7)
    text = torch.from_numpy(rng.integers(0, 39, (3, 13)))
    repeat = torch.from_numpy(rng.integers(0, 39, (21, 50))).repeat(1, 2)
    mask = rng.random((3, 64)) < .3
    means = rng.normal(size=mask.shape)
    observed = intervene(model, text, repeat, mask, means)
    base = intervene(model, text, repeat, None, None)

    def direct(tokens, start):
        lp = model(tokens, use_cache=False).logits[:, :-1].log_softmax(-1)
        return -lp.gather(-1, tokens[:, 1:, None])[:, start-1:].double().mean().item()

    np.testing.assert_allclose(base, [direct(text, 1), direct(repeat, 50)], atol=1e-6)
    # Fold the selected constants into output biases, eliminating the corresponding columns.
    for layer, sel, avg in zip(model.gpt_neox.layers, mask, means):
        out = layer.mlp.dense_4h_to_h
        out.bias.add_(out.weight[:, sel] @ torch.tensor(avg[sel], dtype=out.weight.dtype))
        out.weight[:, sel] = 0
    np.testing.assert_allclose(observed, [direct(text, 1), direct(repeat, 50)], atol=1e-6)
    assert not np.allclose(observed, base)


def test_control_strata_and_dense_boundary(monkeypatch):
    monkeypatch.setattr(stats, "fit", lambda x: ({}, x > 0))
    k = np.array([[1.] * 6, [9., 1., 4., 5., 6., 7.]])
    rows = dict(K=k, M=k.copy(), reconstruction=np.zeros(2),
                rate=np.array([[.2, .199, 0, 0, 0, 0], [.8, .2, 0, 0, 0, 0]]))
    result = stats.classify(rows)
    np.testing.assert_equal(result["k_controls"], [1., 5.5])
    group = rows["group"]
    np.testing.assert_equal(group, [[0, -1, -1, -1, -1, -1], [1, 0, -1, -1, -1, -1]])
    controls = stats.controls(group)
    for key, counts in {"high": [0, 1], "low": [1, 1], "all": [1, 2]}.items():
        assert not controls[key][:, group >= 0].any()
        np.testing.assert_equal(controls[key].sum(2), [counts] * 20)
    # Four distinct controls cannot be drawn from a pool of two.
    sparse = np.array([[0, 0, 1, 1, -1, -1], [-1, 1, -1, -1, -1, -1]])
    assert "all" not in stats.controls(sparse)
    (name, subset, matched), = stats.reduced_groups(sparse)
    assert name == "all" and not subset[sparse < 0].any() and not matched[:, sparse >= 0].any()
    np.testing.assert_equal(subset.sum(1), [2, 1])
    np.testing.assert_equal(matched.sum(2), [[2, 1]] * 20)


def test_neuron_bootstrap_excludes_controls():
    rows = dict(group=np.array([[1, 0, -1], [1, -1, 0]]),
                below=np.array([[0., .3, np.nan], [1., np.nan, .3]]))
    results = stats.intervals(rows, ["below"])
    np.testing.assert_allclose(results["high"]["below"], [.5, 0., 1.])
    np.testing.assert_allclose(results["low"]["below"], [.3, .3, .3])


@pytest.mark.parametrize("size,matched_name", [("70m", "low"), ("160m", "high")])
def test_archive_and_counterexamples(size, matched_name):
    from dauerfeuer.carmichael import LEDGER, LEDGER_SHA
    from dauerfeuer.utils import read_json, sha256_file

    root = stats.CONFIG.parents[1]
    folder = root / "checks" / "carmichael"
    summary = read_json(folder / f"{size}.json")
    assert summary["ledger"] == LEDGER and sha256_file(root / "ledger.md") == LEDGER_SHA
    a, b = summary["A"], summary["B"]
    with np.load(folder / f"{size}.npz") as f:
        rows = dict(f)
    g = rows["group"]
    np.testing.assert_array_equal(g >= 0, rows["rate"] >= .20)
    assert max(rows["reconstruction"]) < .001
    assert a["delta_bic"] == a["bic1"] - a["bic2"] > 10  # V19
    # Check membership via posterior odds, independently of the sklearn fit.
    x = rows["log_ratio"][g >= 0, None]
    sd = np.array(a["stds"])
    score = np.log(a["weights"] / sd) - .5 * ((x - a["means"]) / sd) ** 2
    np.testing.assert_array_equal(g[g >= 0], score.argmax(1))
    # Each model violates a different necessary condition of V18.
    control = np.array(b[matched_name + "_controls"])
    assert control.shape == (20, 2)
    wins = b[matched_name][1] > control[:, 1].max()
    assert wins == (matched_name == "low")
    for name, group in stats.groups(g).items():
        feasible = np.all(group.sum(1) <= (g < 0).sum(1))
        assert feasible == (name == matched_name)
        if not feasible:
            assert b[name + "_controls"] == []
            assert len(summary["supplement"][name + "_controls"]) == 20
            name = "subset_" + name
            assert not np.any(rows[name] & ~group)
            group = rows[name]
        masks = rows[name + "_controls"]
        assert len(masks) == 20 and not masks[:, g >= 0].any()
        assert (masks.sum(2) == group.sum(1)).all()
    for name, mask in (("low", g == 0), ("high", g == 1)):
        for metric, (mean, lo, hi) in summary["C"]["rates"][name].items():
            assert lo <= mean <= hi
            assert mean == pytest.approx(rows[metric][mask].mean(dtype=float))
