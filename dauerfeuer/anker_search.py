"""Hu (2612.47381), Appendix A, and last-token recovery on matched prefixes."""

from __future__ import annotations

import csv
import re
import time

import numpy as np
import torch
import torch.nn.functional as F

from .anker_model import body_of, forward, projection
from .utils import sha256_file, sha256_text

HU_FILES = {"pile.parquet": "a1a9475a8684ac8f1b17a36eccb2ec49c127edd7aae9beb2f240726972d93f31",
            "pile_documents.csv": "b9bcb79baea6fffb2949f13511432d34f62b725709f05c60921385e569210394"}
LENGTHS = (64, 256, 512)
CONDITIONS = ("causal", "full", "isolated", "edit")


def hu_documents(root, tokenizer, split, count, length):
    import pyarrow.parquet as pq
    for name, digest in HU_FILES.items():
        if sha256_file(root / name) != digest:
            raise ValueError(f"Expected Hu's pinned {name}")
    texts = pq.read_table(root / "pile.parquet", columns=["text"])["text"]
    ids = []
    with (root / "pile_documents.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] != split:
                continue
            text = texts[int(r["pile_row"])].as_py().strip()
            if sha256_text(text) != r["sha256"]:
                raise ValueError("Wrong Pile row")
            tokens = tokenizer.encode(text, add_special_tokens=False).ids
            if len(tokens) < length:
                raise ValueError("Short Pile row")
            ids.append(tokens[:length])
            if len(ids) == count:
                return torch.tensor(ids)
    raise ValueError("Insufficient documents")


def singletons(tokenizer):
    vocab = {}
    for n in range(min(tokenizer.get_vocab_size(), 60000)):
        word = tokenizer.id_to_token(n) or ""
        if re.fullmatch("[Ġ▁][A-Za-z]{3,}", word):
            vocab.setdefault(word[1:].lower(), n)
    if len(vocab) < 512:
        raise ValueError("Insufficient distinct words")
    ids = np.random.default_rng(0).permutation(list(vocab.values())[:15000])
    return torch.from_numpy(ids[:512, None]).chunk(2)


def select(model, locate, choose):
    """Apply the signed fallback exactly as in cm-neuron a0aa3b4, calibrate.py."""
    body, first, second = body_of(model), {}, {}
    half = len(body.layers) // 2
    forward(model, locate, mode="full", trace=first, stop=half)
    m = torch.stack([first["embedding"], *first["states"].values()]).mean(1)
    d = int(m[-1].abs().argmax())
    s = int(m[:, d].abs().diff().argmax())
    candidates = range(max(s - 1, 0), min(s + 2, len(body.layers)))
    forward(model, choose, mode="full", trace=second, stop=max(candidates) + 1)
    direction = F.normalize(second["states"][s].mean(0), dim=0)
    score = {i: second["acts"][i].mean(0) * (projection(body.layers[i]).weight.T @ direction)
             for i in candidates}
    totals = {i: float(c.double().sum()) for i, c in score.items()}
    peak = max(totals.values())
    passed = peak > .2 * abs(float(m[-1, d]))
    if passed:
        strong = [i for i in candidates if totals[i] > .2 * peak]
        layer, last = strong[0], strong[-1]
        neuron = int(score[layer].abs().argmax())
    else:
        layer = last = max(candidates, key=lambda i: float(score[i].max()))
        neuron = int(score[layer].argmax())
    value = float(second["acts"][layer][:, neuron].median())
    # Split the actual jump along d, including both output biases. For a change
    # in sign |after|-|before| need not equal |after-before|; report both.
    mlp = float(first["mlp"][s][:, d].double().mean())
    delta = float(m[s + 1, d] - m[s, d])
    own = float(first["acts"][layer][:, neuron].double().mean() *
                projection(body.layers[layer]).weight[d, neuron]) if layer == s else 0.
    return dict(jump_layer=s, coordinate=d, tracked=float(m[-1, d]), layer=layer, neuron=neuron,
                value=value, threshold_met=passed, last_contributing_layer=last,
                share=float(score[layer][neuron]) / totals[layer] if totals[layer] else None,
                projections=totals, jump=dict(before=float(m[s, d]), after=float(m[s + 1, d]),
                delta=delta, mlp=mlp, attention=delta - mlp, direct=own,
                direct_share=own / delta if delta else None))


def last_loss(model, x, target):
    body = body_of(model)
    norm = body.final_layer_norm if hasattr(body, "final_layer_norm") else body.norm
    logits = model.get_output_embeddings()(norm(x))
    return F.cross_entropy(logits.double(), target, reduction="none")


def loss_matrix(model, ids, selection, lengths=LENGTHS, batch_tokens=1024, verbose=True):
    """Per document x length x condition. Share one causal run across all lengths."""
    edit = (selection["layer"], selection["neuron"], selection["value"])
    result = torch.empty(len(ids), len(lengths), len(CONDITIONS), dtype=torch.float64)
    start = time.monotonic()
    for c, mode in enumerate(CONDITIONS):
        for j, length in enumerate(lengths):
            if mode == "causal" and length != max(lengths):
                continue
            batch = max(1, batch_tokens // length)
            for first in range(0, len(ids), batch):
                rows = slice(first, first + batch)
                tokens = ids[rows, :length]
                residual = forward(model, tokens, mode="full" if mode == "edit" else mode,
                                   edits=[edit] if mode == "edit" else (), pos=5)
                if mode == "causal":
                    for k, size in enumerate(lengths):
                        result[rows, k, c] = last_loss(model, residual[:, size-1], ids[rows, size])
                else:
                    result[rows, j, c] = last_loss(model, residual[:, -1], ids[rows, length])
                if verbose and first == 0:
                    print(mode, length, "first batch", batch, round(time.monotonic()-start, 2), flush=True)
            if verbose:
                print(mode, length, "done", round(time.monotonic()-start, 2), flush=True)
    if not result.isfinite().all():
        raise ValueError("Nonfinite loss")
    return result.numpy()


def recovery(losses):
    causal, full, isolated, edited = losses.mean(axis=0)
    excess = full - causal
    return dict(zip(CONDITIONS, (causal, full, isolated, edited)), excess=excess,
                isolation_recovery=(full - isolated) / excess if excess >= .1 else None,
                edit_recovery=(full - edited) / excess if excess >= .1 else None)


def summarize(losses, lengths):
    return {**{str(n): recovery(losses[:, i]) for i, n in enumerate(lengths)},
            "pooled": recovery(losses.mean(axis=1))}


def known_neuron(selection):
    return (selection["layer"] == 2 and selection["neuron"] == 813
            and abs(selection["value"] + 1673.169) <= 1)


def gate(selection, pooled):
    r = pooled["edit_recovery"]
    return known_neuron(selection) and r is not None and .80 <= r <= 1.
