"""Offline tests of byte edges, causal attribution, and release checks."""

import numpy as np
import pytest
import torch

from dauerfeuer import communities_llama as llama


class Tokenizer:
    """Tiny ByteLevel vocabulary with a merged ASCII token and a split UTF-8 letter."""

    bos_token_id = 0
    all_special_ids = [0]
    added_tokens_decoder = {}
    chars = ["<BOS>", "a", "b", "ab", "Ã", "©", "â", "Ĥ", "¯"]

    def convert_ids_to_tokens(self, i):
        return self.chars[i]

    def convert_tokens_to_ids(self, c):
        return self.chars.index(c)

    def __call__(self, text, **kwargs):
        assert kwargs == {"add_special_tokens": True, "split_special_tokens": True}
        return {"input_ids": [0] + {"ab": [3], "abé": [3, 4, 5], "aba": [3, 1]}[text]}

    def decode(self, ids, **kwargs):
        return f"prediction-{ids[0]}"


def test_byte_edge_mapping_never_reads_through_a_token():
    raw = "abé".encode()
    ids, ends = llama.encode_window(Tokenizer(), raw)
    assert ids == [0, 3, 4, 5]
    # Pythia splits 'ab' where Llama merges it, then merges both bytes of a letter.
    rows, exact, identical = llama.align([0, 1, 2, 4], ends)
    np.testing.assert_array_equal(rows, [0, 1, 3])
    np.testing.assert_array_equal(exact, [False, True, True])
    assert not identical.any()
    np.testing.assert_array_equal(llama.align([0, 2, 3, 4], ends)[2], [True, True, True])
    # Both models split the same UTF-8 letter, but Pythia also merges an ASCII byte.
    np.testing.assert_array_equal(llama.align([0, 1, 3, 4], ends)[2], [False, False, True])


def test_window_preserves_both_partial_characters():
    raw = b"\xa9ab\xe2\x82"
    ids, ends = llama.encode_window(Tokenizer(), raw)
    assert ids == [0, 5, 3, 6, 7]
    np.testing.assert_array_equal(ends, [0, 1, 3, 4, 5])
    with pytest.raises(UnicodeDecodeError):
        llama.encode_window(Tokenizer(), b"a\xa9b")
    broken = Tokenizer()
    broken.chars = [*broken.chars]
    broken.chars[3] = "ba"
    with pytest.raises(ValueError, match="changed"):
        llama.encode_window(broken, b"ab")


def test_alignment_rejects_different_total_bytes():
    with pytest.raises(ValueError, match="boundaries"):
        llama.align([0, 1, 2], [0, 1, 3])


@pytest.fixture
def model():
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(73)
    cfg = LlamaConfig(vocab_size=32, hidden_size=32, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2,
                      intermediate_size=48, max_position_embeddings=64)
    return LlamaForCausalLM(cfg).eval().requires_grad_(False)


def _prefix(model, ids):
    # Independent reference: a normal all-position backward, only one scalar objective.
    inputs = []
    handles = [layer.mlp.down_proj.register_forward_pre_hook(lambda _, x: inputs.append(x[0]))
               for layer in model.model.layers]
    try:
        emb = model.model.embed_tokens(torch.tensor([ids])).requires_grad_(True)
        lp = model(inputs_embeds=emb, use_cache=False).logits[0, -1].log_softmax(-1)
        grad = torch.autograd.grad(lp.max(), inputs)
    finally:
        for handle in handles:
            handle.remove()
    h = torch.stack([x.detach()[0, -1] for x in inputs])
    score = h * torch.stack([g[0, -1] for g in grad])
    top = score.abs().topk(5, -1).indices + torch.arange(len(inputs))[:, None] * h.shape[1]
    return lp.detach(), h.flatten(), top


def test_replay_matches_independent_prefix_gradients(model, monkeypatch):
    ids = [0, 3, 4, 1, 2, 7, 5]
    members = [9, 88, 22, 113]
    monkeypatch.setitem(llama.SETTINGS, "block_rows", 3)
    result = llama._harvest(model, ids, members)
    assert np.isnan(result["surprisal"][0])
    for t in range(len(ids)):
        lp, activations, top = _prefix(model, ids[:t + 1])
        np.testing.assert_allclose(result["h"][t], -lp.exp() @ lp, atol=1e-6)
        if t + 1 < len(ids):
            np.testing.assert_allclose(result["surprisal"][t + 1], -lp[ids[t + 1]], atol=1e-6)
        np.testing.assert_allclose(result["activation"][t], activations[members], atol=1e-7)
        np.testing.assert_array_equal(result["top"][t], top)


def test_future_bytes_cannot_change_an_aligned_state(model):
    args = model, Tokenizer()
    a = llama.measure(*args, "abé".encode(), [0, 1, 2, 4], [4, 1, 115])
    b = llama.measure(*args, b"aba", [0, 1, 2, 3], [4, 1, 115])
    for k in a:
        np.testing.assert_allclose(a[k][:2], b[k][:2], atol=2e-6)
    empty = llama.measure(*args, b"aba", [0, 1, 2, 3], [])
    assert empty["activation"].shape == (3, 0)
    np.testing.assert_array_equal(empty["top"], b["top"])
    assert np.isnan(a["surprisal"][0])
    np.testing.assert_array_equal(a["exact"], [False, True, True])


def test_release_check_passes_then_rejects_wrong_kl_and_wrong_assignment(model):
    tok = Tokenizer()
    ids, _ = llama.encode_window(tok, b"ab")
    lp, _, top = _prefix(model, ids)
    width = model.config.intermediate_size
    columns = (top[1, :2] - width).tolist()
    removed = llama._prompt_logp(model, ids, [(1, columns)])
    assert not torch.equal(lp, removed)
    prompt = dict(id=llama.SETTINGS["kat_prompt"], t="ab", b=[[0, float(lp.max().exp())]],
                  n=float(lp.exp() @ (lp - removed)))
    detail = dict(id=llama.SETTINGS["kat_community"], prompts=[prompt],
                  tokens=[tok.decode([int(lp.argmax())])], main_span={"layers": [1]},
                  neurons=[dict(layer=1, idx=c) for c in columns])
    assert llama.known_answer(model, tok, detail)["active_members"] == 2
    prompt["n"] += 1
    with pytest.raises(ValueError, match="release check"):
        llama.known_answer(model, tok, detail)
    prompt["n"] -= 1
    detail["neurons"].pop()
    with pytest.raises(ValueError, match="release check"):
        llama.known_answer(model, tok, detail)
