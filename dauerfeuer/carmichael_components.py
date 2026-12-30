"""Native parallel GPT-NeoX MLPs. Compute component variances without a tokens × units × heads array."""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import torch

from .utils import sha256_file

# EleutherAI/pythia-{size}-deduped, revision, model.safetensors and config.json hashes
FINAL = {
    "70m": ("e93a9faa9c77e5d09219f6c868bfc7a1bd65593c",
            "3da388330e4549156d76b58d6d268c63cd005e9336b4f4d2d378421e7b7a33fd",
            "002050231a9b1ec3ac77aa6b9b3bbdc4d923f4068a7dd33b8da72a9bd6ad9a43"),
    "160m": ("582159a2dfe3e712a8d47ae83dec95ae3bde8e7e",
             "bbaae5c00917b163baa499fc8eb64859ee0c850c5fdecfc32f4d70dc07213575",
             "76eb275107220e450d31258f792a2efcbee109d8b62ae0088260057dec06362f"),
}


def load(size, root=Path("data")):
    from transformers import GPTNeoXForCausalLM
    from huggingface_hub import hf_hub_download

    rev, *hashes = FINAL[size]
    name = f"EleutherAI/pythia-{size}-deduped"
    folder = root / size
    for filename, digest in zip(("model.safetensors", "config.json"), hashes):
        if not (folder / filename).exists():
            hf_hub_download(name, filename, revision=rev, local_dir=folder)
        if sha256_file(folder / filename) != digest:
            raise ValueError(f"Unexpected {filename} for {name}")
    model = GPTNeoXForCausalLM.from_pretrained(
        folder, local_files_only=True, use_safetensors=True, dtype=torch.float32, attn_implementation="sdpa")
    if not model.config.use_parallel_residual or model.config.hidden_act != "gelu":
        raise ValueError("Expected parallel NeoX with GELU")
    return model.eval().requires_grad_(False)


def covariance(x):
    """Population covariance. Center first, accumulate block Gram matrices in double."""
    x.sub_(x.mean(0))
    return sum((block.T @ block).double() for block in x.split(4096)) / len(x)


def moments(streams, inv, heads):
    """Sum component covariances in residual space. Keep heads separate even within a block."""
    width = streams[0][0].size(-1)
    gram = torch.zeros(width, width, dtype=torch.float64)
    mean = torch.zeros(width, dtype=torch.float64)
    for x, projection in streams:
        scaled = x.flatten(0, 1) * inv
        if projection is None:  # embedding or whole MLP, including its output bias
            mean += scaled.mean(0, dtype=torch.float64)
            gram += covariance(scaled)
        else:
            # One affine coordinate per head for its equal share of the output bias.
            parts = scaled.chunk(heads, dim=-1)
            for y, weight in zip(parts, projection.weight.chunk(heads, dim=1)):
                p = torch.cat((weight, projection.bias[:, None] / heads), 1).double()
                z = torch.cat((y, inv), 1)
                mean += p @ z.mean(0, dtype=torch.float64)
                gram.addmm_(p @ covariance(z), p.T)
    return mean, gram


def statistics(layer, x, streams, heads, pre, activation):
    norm = layer.post_attention_layernorm
    linear = layer.mlp.dense_h_to_4h
    inv = torch.rsqrt(x.flatten(0, 1).var(1, correction=0, keepdim=True) + norm.eps)
    w = linear.weight * norm.weight
    w = w - w.mean(1, keepdim=True)  # move center() onto the linear form
    b = linear.bias + linear.weight @ norm.bias

    # Independently sum the source tensors before the shared linear map.
    # This reconstruction never uses x except for the frozen LayerNorm scale.
    summed = torch.zeros_like(x)
    for raw, projection in streams:
        summed.add_(raw if projection is None else projection(raw))
    recon = (summed.flatten(0, 1) * inv) @ w.T + b
    error = recon.sub_(pre).abs_().div_(pre.abs())
    error[pre == 0] = torch.inf
    median = float(np.median(error.numpy(), overwrite_input=True))
    if not median < 1e-3:
        raise ValueError(f"Relative reconstruction error {median}, abort")
    del summed, recon, error
    mu, gram = moments(streams, inv, heads)
    w = w.double()
    numerator = ((w @ gram) * w).sum(1)
    var, avg = torch.var_mean(pre, dim=0, correction=0)
    return dict(K=numerator / var, M=avg / var.sqrt(),
                F=(b + w @ mu).abs() / pre.abs().mean(0, dtype=torch.float64),
                rate=(pre > 0).float().mean(0), below=(pre < 0).float().mean(0),
                activation=activation, reconstruction=median)


@torch.inference_mode()
def reference(model, docs, batch_size=4):
    """Walk the actual SDPA blocks in layer order to bound peak memory."""
    start = time.perf_counter()
    body = model.gpt_neox
    x = body.embed_in(torch.as_tensor(docs, dtype=torch.long))
    rotary = body.rotary_emb(x, torch.arange(x.size(1))[None])
    streams, rows = [(x, None)], []
    for index, layer in enumerate(body.layers):
        out, heads, mlp = (torch.empty_like(x) for _ in range(3))
        pre = x.new_empty(len(docs), x.size(1), model.config.intermediate_size)
        total = torch.zeros(pre.size(-1), dtype=torch.float64)
        for i in range(0, len(docs), batch_size):
            sl = slice(i, i + batch_size)
            def capture_head(module, args):
                heads[sl].copy_(args[0])

            hook = layer.attention.dense.register_forward_pre_hook(capture_head)
            try:
                attn = layer.attention(layer.input_layernorm(x[sl]), attention_mask=None,
                                       position_embeddings=rotary)[0]
            finally:
                hook.remove()
            pre[sl] = layer.mlp.dense_h_to_4h(layer.post_attention_layernorm(x[sl]))
            post = layer.mlp.act(pre[sl])
            total += post.sum((0, 1), dtype=torch.float64)
            mlp[sl] = layer.mlp.dense_4h_to_h(post)
            out[sl] = mlp[sl] + attn + x[sl]
        row = statistics(layer, x, streams, model.config.num_attention_heads, pre.flatten(0, 1),
                         total / docs.size)
        rows.append(row)
        print(index, "median error", row["reconstruction"], "time", round(time.perf_counter()-start, 1), flush=True)
        streams.extend([(heads, layer.attention.dense), (mlp, None)])
        x = out
        del pre
    return {k: np.stack([np.asarray(r[k]) for r in rows]) for k in rows[0]}
