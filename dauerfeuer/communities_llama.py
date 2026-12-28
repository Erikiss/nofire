"""Causal Llama bridge. See docs/communities.md for sources and assumptions."""

from __future__ import annotations

import codecs
from pathlib import Path

import numpy as np
import torch

from .entropie_script import _token_bytes

# neuron-communities 31b1720, neuron_communities/config.py.
MODEL_ID = "meta-llama/Llama-3.1-8B"
D_MLP = 14336
N_LAYERS = 32
TOP_K = 5
MIN_PRESENT = 2
SETTINGS = dict(model=MODEL_ID, layers=N_LAYERS, width=D_MLP, top_k=TOP_K,
                min_present=MIN_PRESENT, score="act_ga", dtype="bfloat16",
                block_rows=256, max_attention_pairs=524288, kat_community="212167",
                kat_prompt="p4690102", probability_atol=0.08, kl_atol=0.30)


def load_model(snapshot: Path, device="cuda"):
    """Load the original local HF snapshot only. No implicit network fallback."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not Path(snapshot).is_dir():
        raise FileNotFoundError(snapshot)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        snapshot, torch_dtype=torch.bfloat16, use_safetensors=True, local_files_only=True
    )
    cfg = model.config
    if model.dtype != torch.bfloat16:
        raise ValueError("Llama weights must be bfloat16")
    if (cfg.model_type, cfg.num_hidden_layers, cfg.intermediate_size, cfg.hidden_act) != (
            "llama", N_LAYERS, D_MLP, "silu") or tokenizer.bos_token_id != cfg.bos_token_id:
        raise ValueError("Unexpected Llama architecture or tokenizer")
    return model.eval().requires_grad_(False).to(device), tokenizer


def _byte_ids(tokenizer, data):
    """Use individual ByteLevel symbols for incomplete characters at window edges."""
    if not data:
        return []
    # Invert entropie_script._token_bytes. Do not assume the token IDs are byte values.
    direct = {*range(33, 127), *range(161, 173), *range(174, 256)}
    rest = sorted(set(range(256)) - direct)
    return [tokenizer.convert_tokens_to_ids(chr(b if b in direct else 256 + rest.index(b)))
            for b in data]


def encode_window(tokenizer, raw):
    """BOS + exactly the input bytes, including partial UTF-8, with verified byte ends."""
    left = 0
    while left < len(raw) and raw[left] & 0xC0 == 0x80:
        left += 1
    if left > 3:
        raise ValueError("Invalid UTF-8 at window start")
    text, used = codecs.utf_8_decode(raw[left:], "strict", False)
    ids = tokenizer(text, add_special_tokens=True, split_special_tokens=True)["input_ids"]
    if not ids or ids[0] != tokenizer.bos_token_id:
        raise ValueError("Missing Llama BOS")
    ids = [ids[0], *_byte_ids(tokenizer, raw[:left]), *ids[1:],
           *_byte_ids(tokenizer, raw[left + used:])]
    pieces = _token_bytes(tokenizer, np.asarray(ids))
    parts = [pieces[i] for i in ids]
    if parts[0] or not all(parts[1:]) or b"".join(parts) != raw:
        raise ValueError("Llama tokenization changed the window bytes")
    return ids, np.cumsum([len(p) for p in parts])


def align(starts, ends):
    """Map each Pythia right edge to the last complete Llama token (BOS ends at 0)."""
    starts, ends = np.asarray(starts), np.asarray(ends)
    if (starts[0] != 0 or ends[0] != 0 or starts[-1] != ends[-1]
            or np.any(np.diff(starts) < 0) or np.any(np.diff(ends) <= 0)):
        raise ValueError("Incompatible token boundaries")
    rows = np.searchsorted(ends, starts[1:], side="right") - 1
    exact = (rows > 0) & (ends[rows] == starts[1:])
    identical = exact & (ends[rows - 1] == starts[:-1])
    return rows, exact, identical


def _attention(attn, x, cache, rope, blocked):
    """CachedTail.step_logits over many independent targets sharing a frozen prefix."""
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

    # Heads are grouped under the corresponding KV head. No path through other targets.
    rows = len(x)
    key, value = cache
    heads, dim = key.shape[1], key.shape[-1]
    q = attn.q_proj(x).view(1, rows, -1, dim).transpose(1, 2)
    k = attn.k_proj(x).view(1, rows, heads, dim).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, *rope)
    q = q.reshape(heads, -1, rows, dim)
    groups = q.shape[1]
    v = attn.v_proj(x).view(rows, heads, dim).transpose(0, 1)[:, None]
    past = q.flatten(1, 2) @ key[0].transpose(1, 2)
    past = past.view(heads, groups, rows, -1).masked_fill(blocked, -torch.inf)
    own = (q * k[0, :, None]).sum(-1, keepdim=True)
    weights = torch.softmax((torch.cat([past, own], -1) * dim**-0.5).float(), -1).to(x.dtype)
    y = weights[..., :-1].flatten(1, 2) @ value[0]
    y = y.view_as(q) + weights[..., -1:] * v
    return attn.o_proj(y.permute(2, 0, 1, 3).reshape(rows, -1))


@torch.enable_grad()
def _attribute(model, clean, rp0, h0, positions, members):
    """Differentiate the model's own top-1 log probability, separately for each target."""
    layers = model.model.layers
    inputs = [h0.detach().requires_grad_(True)]
    down = layers[0].mlp.down_proj
    x = rp0 - down(h0) + down(inputs[0])
    rope = model.model.rotary_emb(x[None], positions[None])
    blocked = torch.arange(clean.last_hidden_state.shape[1], device=x.device) >= positions[:, None]
    cache = clean.past_key_values
    for index, layer in enumerate(layers[1:], 1):
        if hasattr(cache, "layers"):
            kv = cache.layers[index].keys, cache.layers[index].values
        else:  # transformers 4.51
            kv = cache[index]
        x = x + _attention(layer.self_attn, layer.input_layernorm(x), kv, rope, blocked)
        z = layer.post_attention_layernorm(x)
        mlp = layer.mlp
        # The exact input of mlp.down_proj, as captured by harvest/attribution.py.
        inputs.append(mlp.act_fn(mlp.gate_proj(z)) * mlp.up_proj(z))
        x = x + mlp.down_proj(inputs[-1])
    logits = model.lm_head(model.model.norm(x))
    loss = torch.log_softmax(logits.float(), -1).max(-1).values
    grads = torch.autograd.grad(loss.sum(), inputs)
    width = h0.shape[-1]
    top, maxima = [], []
    for layer, (h, grad) in enumerate(zip(inputs, grads)):
        score = (h.detach().float() * grad.float()).abs()
        scores, indices = torch.topk(score, TOP_K, -1)
        maxima.append(scores)
        top.append(indices + layer * width)
    if not torch.isfinite(torch.stack(maxima)).all():
        raise ValueError("Non-finite Llama attribution")
    values = (torch.cat([h.detach() for h in inputs], -1).index_select(1, members)
              if members.numel() else h0.new_empty(len(h0), 0))
    return torch.stack(top, 1).int(), values


@torch.no_grad()
def _harvest(model, ids, members):
    """Clean full-window H and S plus memory-bounded target-only attribution."""
    device = model.device
    tokens = torch.tensor(ids, device=device, dtype=torch.long)
    members = torch.as_tensor(members, dtype=torch.long, device=device)
    layer0 = model.model.layers[0]
    capture = {}

    def save_residual(module, inputs, result):
        capture["rp"] = result[0] if isinstance(result, tuple) else result

    def save_neurons(module, inputs):
        capture["h"] = inputs[0]

    hook = layer0.register_forward_hook(save_residual)
    pre = layer0.mlp.down_proj.register_forward_pre_hook(save_neurons)
    try:
        clean = model.model(input_ids=tokens[None], use_cache=True)
    finally:
        hook.remove()
        pre.remove()

    size = len(ids)
    entropy = torch.empty(size, device=device, dtype=torch.float32)
    surprise = torch.full_like(entropy, torch.nan)
    top, activation = [], []
    block = max(1, min(SETTINGS["block_rows"], SETTINGS["max_attention_pairs"] // size))
    for lo in range(0, size, block):
        hi = min(lo + block, size)
        lp = model.lm_head(clean.last_hidden_state[0, lo:hi]).float().log_softmax(-1)
        entropy[lo:hi] = -(lp.exp() * lp).sum(-1)
        nxt = tokens[lo + 1:hi + 1]
        surprise[lo + 1:hi + 1] = -lp[:len(nxt)].gather(1, nxt[:, None]).flatten()
        del lp
        indices, values = _attribute(model, clean, capture["rp"][0, lo:hi], capture["h"][0, lo:hi],
                                     torch.arange(lo, hi, device=device), members)
        top.append(indices)
        activation.append(values)
    if not torch.isfinite(entropy).all() or not torch.isfinite(surprise[1:]).all():
        raise ValueError("Non-finite Llama entropy or surprisal")
    return dict(h=entropy.cpu().numpy(), surprisal=surprise.cpu().numpy(),
                top=torch.cat(top).cpu().numpy(), activation=torch.cat(activation).float().cpu().numpy())


def measure(model, tokenizer, raw, starts, members):
    """Return one aligned row per Pythia token, with global top-k IDs and selected raw h."""
    ids, ends = encode_window(tokenizer, raw)
    rows, exact, identical = align(starts, ends)
    signals = _harvest(model, ids, members)
    return dict(exact=exact, identical=identical, **{k: v[rows] for k, v in signals.items()})


@torch.no_grad()
def _prompt_logp(model, ids, ablate=()):
    """Span-local necessity: intervene on the last position only."""
    hooks = []
    try:
        for layer, columns in ablate:
            def remove(module, inputs, indices=columns):
                h = inputs[0].clone()
                h[:, -1, indices] = 0
                return (h,)

            hooks.append(model.model.layers[layer].mlp.down_proj.register_forward_pre_hook(remove))
        hidden = model.model(input_ids=torch.tensor([ids], device=model.device), use_cache=False)
        return model.lm_head(hidden.last_hidden_state[0, -1]).float().log_softmax(-1)
    finally:
        for hook in hooks:
            hook.remove()


def known_answer(model, tokenizer, detail):
    """Check an uncut compact-v2 prompt before opening experimental windows."""
    prompt = next((p for p in detail["prompts"] if p["id"] == SETTINGS["kat_prompt"]), None)
    if detail["id"] != SETTINGS["kat_community"] or not prompt or prompt.get("c"):
        raise ValueError("Missing uncut reference prompt")
    ids, _ = encode_window(tokenizer, prompt["t"].encode("utf-8"))
    neurons = detail["neurons"]
    ablate = [(layer, [n["idx"] for n in neurons if n["layer"] == layer])
              for layer in detail["main_span"]["layers"]]
    base = _prompt_logp(model, ids)
    removed = _prompt_logp(model, ids, ablate)
    kl = float((base.exp() * (base - removed)).sum())
    token, prob = prompt["b"][0]
    prediction = tokenizer.decode([int(base.argmax())], clean_up_tokenization_spaces=False)
    probability_error = abs(float(base.max().exp()) - prob)
    kl_error = abs(kl - prompt["n"])
    width = model.config.intermediate_size
    members = [n["layer"] * width + n["idx"] for n in neurons]
    active = _harvest(model, ids, members)["top"][-1]
    matches = int(np.isin(active, members).sum())
    result = dict(top_token_matches=prediction == detail["tokens"][token], active_members=matches,
                  probability_error=probability_error, kl_error=kl_error)
    if not (result["top_token_matches"] and probability_error <= SETTINGS["probability_atol"]
            and kl_error <= SETTINGS["kl_atol"] and matches >= MIN_PRESENT):
        raise ValueError(f"Failed Llama release check: {result}")
    return result
