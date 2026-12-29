"""Llama act_ga with discontinuous RoPE positions, and the shared null for A."""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import torch

from .communities_llama import D_MLP, MIN_PRESENT, N_LAYERS, SETTINGS, TOP_K
from .communities_null import REPLICATES, SWEEPS

SEED = 11212
THRESHOLD = .001


@contextmanager
def capture(model):
    """Capture layer 0 once during the no-grad pass that populates the KV cache."""
    first = {}

    def residual(module, inputs, out):
        first["rp"] = out[0] if isinstance(out, tuple) else out

    def neurons(module, inputs):
        first["h"] = inputs[0]

    layer = model.model.layers[0]
    hook = layer.register_forward_hook(residual)
    pre = layer.mlp.down_proj.register_forward_pre_hook(neurons)
    try:
        yield first
    finally:
        hook.remove()
        pre.remove()


def _kv(cache, index):
    if hasattr(cache, "layers"):
        return cache.layers[index].keys, cache.layers[index].values
    return cache[index]


def _attention(attn, x, key, value, rope, blocked):
    """Batched communities_llama._attention, separate causal mask per suffix."""
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

    b, rows = x.shape[:2]
    heads, dim = key.shape[1], key.shape[-1]
    q = attn.q_proj(x).view(b, rows, -1, dim).transpose(1, 2)
    k = attn.k_proj(x).view(b, rows, heads, dim).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, *rope)
    q = q.reshape(b, heads, -1, rows, dim)
    v = attn.v_proj(x).view(b, rows, heads, dim).transpose(1, 2)[:, :, None]
    past = q.flatten(2, 3) @ key.detach().transpose(-1, -2)
    past = past.view(*q.shape[:-1], -1).masked_fill(blocked[:, None, None], -torch.inf)
    own = (q * k[:, :, None]).sum(-1, keepdim=True)
    weights = ((torch.cat((past, own), -1) * dim**-.5).float().softmax(-1)).to(x.dtype)
    y = weights[..., :-1].flatten(2, 3) @ value.detach()
    y = y.view_as(q) + weights[..., -1:] * v
    return attn.o_proj(y.permute(0, 3, 1, 2, 4).reshape(b, rows, -1))


@torch.enable_grad()
def _block(model, first, cache, positions, mask, lo, hi, rows, prefix):
    # The cache has no slot for a gap in position_ids. Block the selected
    # physical row and everything after it, then add a differentiable own KV.
    batch = torch.arange(lo, hi, device=positions.device)
    ix = (batch[:, None], rows)
    rp, h = first["rp"][ix], first["h"][ix]
    layers = model.model.layers
    inputs = [h.detach().requires_grad_(True)]
    down = layers[0].mlp.down_proj
    x = rp - down(h) + down(inputs[0])
    rope = model.model.rotary_emb(x, positions[ix])
    blocked = torch.arange(prefix + positions.shape[1], device=x.device) >= prefix + rows[..., None]
    if mask is not None:
        blocked |= ~mask[batch, None, :].bool()
    for index, layer in enumerate(layers[1:], 1):
        key, value = _kv(cache, index)
        x = x + _attention(layer.self_attn, layer.input_layernorm(x),
                           key[lo:hi], value[lo:hi], rope, blocked)
        z = layer.post_attention_layernorm(x)
        mlp = layer.mlp
        inputs.append(mlp.act_fn(mlp.gate_proj(z)) * mlp.up_proj(z))
        x = x + mlp.down_proj(inputs[-1])
    logits = model.lm_head(model.model.norm(x))
    loss = logits.float().log_softmax(-1).max(-1).values.sum()
    grads = torch.autograd.grad(loss, inputs)
    top, finite = [], []
    for layer, (activation, grad) in enumerate(zip(inputs, grads)):
        scores, indices = (activation.detach().float() * grad.float()).abs().topk(TOP_K, -1)
        finite.append(torch.isfinite(scores).all())
        top.append(indices + layer * h.shape[-1])
    return torch.stack(top, 2).int(), torch.stack(finite).all()


def attribute(model, first, cache, positions, start=0, stop=None, mask=None, rows=None):
    """Global top IDs [batch, selected rows, layers, top k], with a frozen prefix.

    Pass the updated cache including the suffix, positions [B,T] of the suffix
    alone, and an optional validity mask [B,P+T] over the entire physical cache.
    rows [B,R] selects suffix indices instead of the default slice start:stop.
    The clean forward and caller must use no_grad, not inference_mode.
    """
    b, t = positions.shape
    length = _kv(cache, 0)[0].shape[-2]
    if length < t or first["h"].shape[:2] != (b, t) or (mask is not None and mask.shape != (b, length)):
        raise ValueError("Expected suffix states and a complete physical KV cache")
    if rows is None:
        rows = torch.arange(t, device=positions.device)[start:stop].expand(b, -1)
    limit = max(1, min(SETTINGS["block_rows"], SETTINGS["max_attention_pairs"] // length))
    batch_step = min(b, max(1, limit // rows.shape[1]))
    outputs, finite = [], []
    for lo in range(0, b, batch_step):
        hi = min(b, lo + batch_step)
        chunks = []
        for selected in rows[lo:hi].split(limit // (hi - lo), dim=1):
            top, ok = _block(model, first, cache, positions, mask, lo, hi, selected, length - t)
            chunks.append(top)
            finite.append(ok)
        outputs.append(torch.cat(chunks, 1))
    if not torch.stack(finite).all():
        raise ValueError("Non-finite Llama attribution")
    return torch.cat(outputs, 0)


class Communities:
    """One neuron may contribute to several released communities."""

    def __init__(self, rows):
        selected = [r for r in rows if r["gamma"] == 256 and len(r["members"]) >= MIN_PRESENT]
        if not selected:
            raise ValueError("No testable communities at gamma 256")
        self.ids = [r["id"] for r in selected]
        links = {}
        depth = []
        for group, row in enumerate(selected):
            members = np.asarray(row["members"])
            depth.append(np.mean(members // D_MLP))
            for neuron in members:
                links.setdefault(neuron, []).append(group)
        self.layers = sorted({i // D_MLP for i in links})
        # The extra column of the histogram absorbs padding and nonmembers.
        table = np.full((N_LAYERS * D_MLP, max(map(len, links.values()))), len(selected), np.int32)
        for neuron, targets in links.items():
            table[neuron, :len(targets)] = targets
        self.table = torch.from_numpy(table)
        self.early = torch.from_numpy(np.asarray(depth) < 8)
        self.late = torch.from_numpy(np.asarray(depth) >= 15)

    def _active(self, top):
        self.table = self.table.to(top.device)
        targets = self.table[top].flatten(1).long()
        counts = top.new_zeros((len(targets), len(self.ids) + 1), dtype=torch.int32)
        counts.scatter_add_(1, targets, torch.ones_like(targets, dtype=counts.dtype))
        return counts[:, :-1] >= MIN_PRESENT

    def activity(self, top):
        """Return boolean tensors by layer stratum for paired readout in B."""
        active = self._active(top.reshape(-1, *top.shape[-2:])).reshape(*top.shape[:-2], -1)
        self.early, self.late = self.early.to(top.device), self.late.to(top.device)
        return dict(all=active, early=active[..., self.early], late=active[..., self.late])

    def totals(self, top, doc, n_docs):
        out = top.new_zeros((n_docs, len(self.ids)), dtype=torch.int32)
        for rows, index in zip(top.split(8192), doc.split(8192)):
            out.index_add_(0, index, self._active(rows).int())
        return out


def _trade(rows, rng):
    """communities_null._trade specialized to unpadded top-5 rows, on device.

    Each disjoint pair keeps its intersection. Independently permute the free
    entries among the free slots. Every column and row sum therefore stays fixed.
    """
    n, width = rows.shape
    if n < 2:
        return
    for _ in range(SWEEPS):
        order = torch.randperm(n, device=rows.device, generator=rng)[:2 * (n // 2)]
        pair = rows.index_select(0, order).view(-1, 2 * width)
        same = pair[:, :width, None] == pair[:, None, width:]
        fixed = torch.cat((same.any(2), same.any(1)), 1)
        key = torch.rand(pair.shape, device=rows.device, generator=rng, dtype=torch.float64)
        shuffled = pair.gather(1, key.masked_fill_(fixed, 2.).argsort(1))
        rank = (~fixed).cumsum(1).sub_(1).clamp_min_(0)
        moved = torch.where(fixed, pair, shuffled.gather(1, rank))
        rows.index_copy_(0, order, moved.view(-1, width))


def _shares(counts, weights):
    """Counts [observed + nulls, docs, groups]. Re-test each paired draw."""
    totals = weights @ counts.transpose(0, 1).flatten(1).double()
    totals = totals.view(len(weights), len(counts), -1)
    return (totals[:, 0] > totals[:, 1:].amax(1)).double().mean(1).cpu().numpy()


def _zone(groups, top, doc, weights, rng):
    # A single complete layer draw serves every community, including groups
    # with overlapping membership. Each replicate starts from the observed rows.
    observed = top[:, groups.layers].transpose(0, 1).contiguous()
    counts = [groups.totals(observed.transpose(0, 1), doc, weights.shape[1])]
    for _ in range(REPLICATES):
        sample = observed.clone()
        for layer in sample:
            _trade(layer, rng)
        counts.append(groups.totals(sample.transpose(0, 1), doc, weights.shape[1]))
    return _shares(torch.stack(counts), weights)


def _summary(values):
    valid = np.isfinite(values[1:])
    return dict(value=float(values[0]) if np.isfinite(values[0]) else None,
                ci95=np.quantile(values[1:], [.025, .975]).tolist() if valid.all() else None,
                undefined_draws=int((~valid).sum()))


def _ratio(free, random):
    ratio = _summary(np.divide(free, random, out=np.full_like(free, np.nan), where=random > 0))
    ratio.update(V11="offen", V12="offen")
    if ratio["ci95"] is not None and ratio["value"] is not None:
        lo, hi = ratio["ci95"]
        if hi <= .5:
            ratio["V11"] = "bestätigt"
        elif lo > .5:
            ratio["V11"] = "widerlegt"
        if lo >= .9:
            ratio["V12"] = "bestätigt"
        elif hi < .9:
            ratio["V12"] = "widerlegt"
    return ratio


@torch.no_grad()
def absence(groups, tops, mass, favorite=None, device="cuda"):
    """Test A on lists of complete documents, one row per next-token prediction.

    Each row of tops has the global IDs [layers, top k], mass is p + z and
    favorite indicates whether the model's own top ID belongs to p.
    """
    n = len(tops)
    sizes = np.array([len(x) for x in tops])
    if not n or not sizes.sum() or [len(x) for x in mass] != sizes.tolist():
        raise ValueError("Expected one mass for each prediction")
    risk = np.concatenate(mass)
    # Match the roundoff tolerance of the four-account check.
    if (risk.shape != (sizes.sum(),) or not np.isfinite(risk).all()
            or np.any((risk < 0) | (risk > 1 + 1e-5))):
        raise ValueError("Invalid phantom masses")
    top = np.concatenate(tops)
    if top.shape != (len(risk), N_LAYERS, TOP_K) or top.dtype.kind not in "iu":
        raise ValueError("Incomplete top-k table")
    # Invalid global IDs would silently trade members across layers.
    for layer in groups.layers:
        entries = top[:, layer]
        if (entries.min() < layer * D_MLP or entries.max() >= (layer + 1) * D_MLP
                or np.any(np.diff(np.sort(entries, axis=1), axis=1) == 0)):
            raise ValueError("Expected distinct top-k IDs in the correct layer")
    doc = np.repeat(np.arange(n), sizes)
    free = risk <= THRESHOLD
    random = np.zeros_like(free)
    sampling = np.random.default_rng(SEED)
    start = 0
    for size in sizes:
        k = free[start:start + size].sum()
        random[start + sampling.choice(size, k, replace=False)] = True
        start += size
    draws = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), size=2000)
    weights = torch.as_tensor(np.vstack((np.ones(n), draws)), device=device)
    rng = torch.Generator(device=device).manual_seed(SEED)
    zones, shares = {}, {}
    for name, index in (("free", free), ("random", random), ("rest", ~free)):
        if index.any():
            shares[name] = _zone(groups, torch.as_tensor(top[index], device=device),
                                 torch.as_tensor(doc[index], device=device), weights, rng)
        else:
            shares[name] = np.full(len(weights), np.nan)
        zones[name] = dict(positions=int(index.sum()), documents=len(np.unique(doc[index])),
                           **_summary(shares[name]))
    result = dict(seed=SEED, positions=len(risk), communities=len(groups.ids),
                  threshold=THRESHOLD, sweeps=SWEEPS, replicates=REPLICATES,
                  zones=zones, ratio=_ratio(shares["free"], shares["random"]))
    if favorite is not None:
        if [len(x) for x in favorite] != sizes.tolist():
            raise ValueError("Expected one favorite flag for each prediction")
        events = np.concatenate(favorite)
        result["favorite_p"] = dict(count=int(events.sum()), rate=float(events.mean()))
    return result
