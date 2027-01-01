"""Frozen models, row masks and position-local interventions for the anchor study."""

from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import torch
from tokenizers import Tokenizer

from .adapters import freeze
from .entstehung_models import CHECKPOINTS, MODELS
from .entstehung_prefix import layer_step, positions
from .utils import sha256_file

# binhu02/cm-neuron a0aa3b4, configs/models.json and manifests/tokenizers.json.
QWEN = ("060db6499f32faf8b98477b0a26969ef7d8b9987",
        "88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342")
TOKENIZERS = {"qwen": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
              "main": "c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624"}


def local(models, key, filename):
    if models is not None:
        return models / str(key) / filename
    from huggingface_hub import hf_hub_download
    repo, revision, _ = pin(key)
    return Path(hf_hub_download(repo, filename, revision=revision, local_files_only=True))


def pin(key):
    if key == "qwen":
        return "Qwen/Qwen2.5-0.5B", *QWEN
    if isinstance(key, int):
        return "EleutherAI/pythia-410m", *CHECKPOINTS[key]
    size = "410m" if key == "main" else key
    return "EleutherAI/pythia-" + size, *MODELS[size]


def load_model(models, key):
    from transformers import AutoModelForCausalLM

    repo, revision, digest = pin(key)
    path = local(models, key, "model.safetensors")
    if sha256_file(path) != digest:
        raise ValueError(f"Unexpected weights for {key}")
    model = AutoModelForCausalLM.from_pretrained(path.parent, local_files_only=True, use_safetensors=True,
                                                torch_dtype=torch.float32, attn_implementation="sdpa")
    if key != "qwen" and not (model.config.model_type == "gpt_neox" and model.config.use_parallel_residual):
        raise ValueError("Expected parallel Pythia")
    tok_key = "qwen" if key == "qwen" else "main"  # shared Pythia vocabulary
    path = local(models, tok_key, "tokenizer.json")
    if sha256_file(path) != TOKENIZERS[tok_key]:
        raise ValueError("Unexpected tokenizer")
    tokenizer = Tokenizer.from_file(str(path))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    return freeze(model), tokenizer, dict(repo=repo, revision=revision, weights=digest,
                                          config=sha256_file(local(models, key, "config.json")),
                                          tokenizer=TOKENIZERS[tok_key])


def mask(mode, length, device, pos=5):
    if mode == "causal":
        return None
    additive = torch.zeros(length, length, device=device, dtype=torch.float32)
    if mode == "open":
        additive.fill_(-torch.inf).triu_(1)
        additive[0] = 0
    elif mode == "isolated":
        additive[pos] = -torch.inf
        additive[pos, pos] = 0
    elif mode != "full":
        raise ValueError(mode)
    return additive[None, None]


def body_of(model):
    return model.gpt_neox if hasattr(model, "gpt_neox") else model.model


def projection(layer):
    return layer.mlp.dense_4h_to_h if hasattr(layer, "attention") else layer.mlp.down_proj


def sink_mass(qkv, heads, rotary, additive):
    """Reconstruct GPT-NeoX probabilities from the same QKV used by SDPA."""
    from transformers.models.gpt_neox.modeling_gpt_neox import apply_rotary_pos_emb

    q, k, _ = qkv.unflatten(-1, (heads, -1)).transpose(1, 2).chunk(3, dim=-1)
    q, k = apply_rotary_pos_emb(q, k, *rotary)
    scores = (q @ k.transpose(-1, -2)).mul_(q.size(-1) ** -0.5)
    if additive is None:
        scores.masked_fill_(torch.ones(scores.shape[-2:], device=q.device, dtype=torch.bool).triu_(1), -torch.inf)
    else:
        scores.add_(additive)
    return scores.softmax(-1)[..., 0].mean(1, dtype=torch.float64)


def forward(model, ids, *, mode="causal", pos=0, edits=(), stop=None, trace=None, probe=None,
            zero_mlp=(), sinks=None, direction=None):
    """Return the residual before final normalization. Capture only requested diagnostics."""
    if model.training or model.config._attn_implementation != "sdpa":
        raise ValueError("Frozen SDPA model required")
    body = body_of(model)
    residual = model.get_input_embeddings()(ids)
    position_ids, rotary = positions(body, residual)
    additive = mask(mode, ids.size(1), ids.device, pos)
    changes = defaultdict(list)
    for layer, neuron, value in edits:
        changes[layer].append((neuron, value))
    if trace is not None:
        trace.update(embedding=residual[:, pos].clone(), states={}, acts={}, mlp={})

    for i, block in enumerate(body.layers[:stop]):
        def activate(module, args):
            x = args[0]
            if probe is not None and i in probe:
                x = x + probe[i]
            if i in changes:
                x = x.clone()
                for index, value in changes[i]:
                    x[:, pos, index] = value
            if trace is not None:
                trace["acts"][i] = x[:, pos].clone()
            return (x,)

        def output(module, args, y):
            if i in zero_mlp:
                y = y.clone()
                y[:, pos] = 0  # include output bias
            if trace is not None:
                trace["mlp"][i] = y[:, pos].clone()
            return y

        def capture(module, args, qkv):
            sinks.append(sink_mass(qkv, model.config.num_attention_heads, rotary, additive))

        with ExitStack() as hooks:
            if trace is not None or i in changes or probe is not None:
                hooks.callback(projection(block).register_forward_pre_hook(activate).remove)
            if trace is not None or i in zero_mlp:
                hooks.callback(block.mlp.register_forward_hook(output).remove)
            if sinks is not None:
                hooks.callback(block.attention.query_key_value.register_forward_hook(capture).remove)
            residual = layer_step(block, residual, position_ids, rotary, additive)
        if trace is not None:
            trace["states"][i] = residual[:, pos].clone()
        if direction is not None and i == direction["layer"]:
            direction["x"] = body.layers[i + 1].input_layernorm(residual[:, pos])
    return residual


def intervention_args(intervention):
    name = intervention["name"]
    if name == "open":
        return dict(mode="open")
    if name == "mlp":
        return dict(zero_mlp=(5, 6, 7))
    if name == "five":
        return dict(edits=[(i, j, 0.) for i, j in intervention["neurons"]])
    raise ValueError(name)


def prefix(model, ids, intervention):
    x = forward(model, ids, stop=10, **intervention_args(intervention))
    return model.gpt_neox.layers[10].input_layernorm(x)


def parallel_docs(model, count, workers, work):
    """Split independent documents in order. Share weights but never hooks."""
    from concurrent.futures import ThreadPoolExecutor
    from copy import deepcopy

    workers = min(count, workers)
    if workers == 1:
        return [work(model, slice(0, count))]
    # Each worker needs its own module tree because hooks capture a specific
    # intervention and output buffers. The frozen Parameters are read-only.
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Document workers require a frozen model")
    shared = {id(p): p for p in model.parameters()}
    replicas = [model] + [deepcopy(model, shared.copy()) for _ in range(workers - 1)]

    @torch.no_grad()
    def chunk(i):
        return work(replicas[i], slice(i * count // workers, (i+1) * count // workers))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(chunk, range(workers)))
