"""Offline tests of Hu interventions on tiny random SDPA decoders."""

import numpy as np
import pytest
import torch

from dauerfeuer.anker import PLAN, prepare
from dauerfeuer.anker_cause import decision, log_width, observe, strongest, summarize
from dauerfeuer.anker_model import forward, mask
from dauerfeuer.anker_search import gate, loss_matrix, recovery, select


def model(kind, layers=4):
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM, Qwen2Config, Qwen2ForCausalLM
    opts = dict(hidden_size=32, intermediate_size=64, num_attention_heads=4,
                num_hidden_layers=layers, vocab_size=100, attn_implementation="sdpa")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        if kind == "qwen":
            m = Qwen2ForCausalLM(Qwen2Config(num_key_value_heads=2, **opts))
        else:
            m = GPTNeoXForCausalLM(GPTNeoXConfig(use_parallel_residual=True, **opts))
    return m.eval().requires_grad_(False)


@pytest.mark.parametrize("kind", ("qwen", "pythia"))
def test_equal_singleton_first_and_isolated_states(kind):
    m = model(kind)
    ids = torch.tensor([[7, 0, 4, 2, 1, 7, 8], [8, 1, 2, 2, 9, 8, 0]])
    traces = [{}, {}, {}, {}]
    for trace, data, mode, pos in zip(traces, [ids[:, :1], ids, ids, ids],
                                      ["full", "causal", "isolated", "full"], [0, 0, 5, 5]):
        forward(m, data, mode=mode, pos=pos, trace=trace)
    for i, expected in traces[0]["states"].items():
        for t in traces[1:3]:
            torch.testing.assert_close(t["states"][i], expected, rtol=1e-5, atol=1e-7)
        assert not torch.allclose(traces[3]["states"][i], expected)
    causal = forward(m, ids)
    target = m(ids, use_cache=False).logits
    body = m.model if kind == "qwen" else m.gpt_neox
    norm = body.norm if kind == "qwen" else body.final_layer_norm
    torch.testing.assert_close(m.get_output_embeddings()(norm(causal)), target)


def test_masks_open_only_the_requested_row():
    assert mask("causal", 7, "cpu") is None
    assert mask("full", 7, "cpu").eq(0).all()
    opened = mask("open", 7, "cpu")[0, 0].isfinite()
    assert opened[0].all() and torch.equal(opened[1:], torch.ones(7, 7).tril()[1:].bool())
    isolated = mask("isolated", 7, "cpu")[0, 0].isfinite()
    assert isolated[5].sum() == 1 and isolated[5, 5] and isolated.sum() == 43


def test_post_activation_edit_and_whole_mlp_are_local():
    m = model("pythia")
    ids = torch.arange(7)[None]
    trace = {}
    base = forward(m, ids, pos=5, trace=trace, stop=1)
    changed = forward(m, ids, pos=5, edits=[(0, 3, -9.)], stop=1)
    delta = torch.zeros_like(base)
    delta[:, 5] = (-9.-trace["acts"][0][:, 3]) * m.gpt_neox.layers[0].mlp.dense_4h_to_h.weight[:, 3]
    torch.testing.assert_close(changed-base, delta)
    zero = forward(m, ids, pos=5, zero_mlp=[0], stop=1)
    torch.testing.assert_close(zero[:, :5], base[:, :5])
    torch.testing.assert_close(zero[:, 5], base[:, 5]-trace["mlp"][0])


@pytest.mark.parametrize("mode", ("open", "causal"))
def test_sink_and_final_loss_match_reference(mode):
    m = model("pythia")
    ids = torch.arange(42)[None]
    y = torch.tensor([1])
    obs = observe(m, ids, y, 0, mode=mode)
    additive = mask(mode, 42, "cpu")
    if additive is None:
        additive = torch.full((1, 1, 42, 42), -torch.inf).triu(1)
    m.config._attn_implementation = "eager"
    ref = m(ids, attention_mask=additive, output_attentions=True, use_cache=False)
    expected = torch.stack([a[..., 0].double().mean(1) for a in ref.attentions], dim=1)
    torch.testing.assert_close(obs["sink"], expected.mean(2), atol=1e-7, rtol=1e-5)
    torch.testing.assert_close(obs["sink32"], expected[:, :, 32:].mean(2), atol=1e-7, rtol=1e-5)
    assert obs["loss"].item() == pytest.approx(-ref.logits[0, -1].log_softmax(0)[1].item(), abs=1e-6)


def test_paired_losses_and_search():
    m = model("pythia")
    ids = torch.arange(36).reshape(3, 12)
    sel = select(m, ids[:, 0:1], ids[:, 1:2])
    matrix = loss_matrix(m, ids, sel, lengths=(6, 11), batch_tokens=20)
    assert matrix.shape == (3, 2, 4)
    for j, t in enumerate((6, 11)):
        ref = m(ids[:, :t]).logits[:, -1].double().log_softmax(-1)
        np.testing.assert_allclose(matrix[:, j, 0], -ref[torch.arange(3), ids[:, t]].numpy(), atol=1e-6)
    assert recovery(np.array([[1., 1.04, .5, .1]]))["edit_recovery"] is None
    known = dict(layer=2, neuron=813, value=-1673.169)
    assert gate(known, {"edit_recovery": .899})
    assert not gate(known, {"edit_recovery": .2})
    assert not gate(dict(known, neuron=1), {"edit_recovery": .899})


def test_paired_v22_ledger_and_gates(tmp_path):
    assert prepare(tmp_path).head == PLAN
    baseline = np.arange(1., 12.)[:, None] * np.ones((11, 12)) / 15
    arms = {name: dict(sink=ratio*baseline, sink32=ratio*baseline, loss=np.arange(11.))
            for name, ratio in dict(base=1., five=.9, open=.4, mlp=.8, control=.1).items()}
    stats = summarize(arms)
    assert decision(stats) == "bestätigt"
    assert strongest(stats, []) == dict(name="open", neurons=[])
    stats["open"]["reduction_sink"].update(lo=.5, hi=.7)
    assert decision(stats) == "offen"
    stats["five"]["reduction_sink"].update(lo=.6, hi=.8)
    assert decision(stats) == "widerlegt"
    assert log_width([.01, .1, 1., 10.], [0., .1, .9, 1.]) == pytest.approx(np.log(10.))
    assert log_width([.01, .1, 1., 10.], [0., .95, .2, 1.]) is None


def test_independent_hooks_with_shared_frozen_weights():
    from dauerfeuer.anker_model import parallel_docs

    m = model("pythia")
    ids = torch.arange(60).reshape(5, 12)

    def work(replica, rows):
        assert replica.gpt_neox.embed_in.weight is m.gpt_neox.embed_in.weight
        return forward(replica, ids[rows], edits=[(1, 13, 100.)])

    parallel = torch.cat(parallel_docs(m, len(ids), 3, work))
    torch.testing.assert_close(parallel, work(m, slice(None)))
    assert not torch.allclose(parallel, forward(m, ids))


def test_dose_bootstrap_and_hidden_vector_removal(tmp_path):
    from dauerfeuer.anker_export import export
    from dauerfeuer.utils import atomic_save_npz, read_json, sha256_file, write_json

    chain = prepare(tmp_path)
    curve = dict(doses=[.01, .1, 1., 3.], sink=[.2, .3, .4, .5], cosine=[0., .5, 1., .98])
    for i, (weight, cosine) in enumerate(zip(curve["sink"], curve["cosine"])):
        key = f"cause_dose_{i:02d}"
        path = chain.dest / f"{key}.npz"
        vectors = np.tile([cosine, np.sqrt(1.-cosine**2)], (4, 1))
        sink = np.full((4, 11), weight)
        atomic_save_npz(path, direction=vectors, loss=np.zeros(4), sink=sink, sink32=sink)
        chain.append(key, sha256=sha256_file(path))
    write_json(chain.dest / "senke.json", dict(dose=curve))
    export(chain)
    with np.load(chain.dest / "position0.npz") as f:
        assert not any("direction" in k for k in f.files)
        assert f["dose_cosine"].shape == (4, 4)
    result = read_json(chain.dest / "dose.json")
    assert result["width_difference"]["undefined_draws"] == 0
    assert result["width_difference"]["value"] > 0
    assert (chain.dest / "dose.png").stat().st_size > 0
