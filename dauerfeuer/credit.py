"""Pair contributions and neuron credit on strong attention links (definitions of the source).

For a link (query position t, key position s) of query head h the centred attention-logit
advantage is

    dl(t, s) = l(t, s) - 1/(t+1) * sum_{p <= t} l(t, p),     l(t, p) = <q(t), k(p)> * scaling

and, holding the RMSNorm denominators of the forward pass fixed, it decomposes exactly into
contributions of (query neuron a, key neuron b):

    C[a, b] = scaling * < qt_a(t),  kt_b(s) - 1/(t+1) * sum_{p <= t} kt_b(p) >

with qt_a(t) = post_q(z_a(t) * dec_a) and kt_b(p) = post_k(z_b(p) * dec_b): the neurons'
write vectors after the frozen normalisation (fixed denominators) and rotary rotation.
Dense-path terms (static bias, low-rank map) are not part of C.
"""

from __future__ import annotations

import torch

from .adapters.base import AttentionAdapter
from .neurons import FoldedQK


@torch.no_grad()
def write_vectors(adapter: AttentionAdapter, side: str, z: torch.Tensor, dec: torch.Tensor,
                  denom: torch.Tensor | None, pos: torch.Tensor) -> torch.Tensor:
    """Per-neuron write vectors after the frozen post-operations.

    ``z`` ``[N, M]`` activations at ``N`` (position) rows, ``dec`` ``[M, d]`` decoder rows of
    one head, ``denom`` ``[N, 1]`` the fixed normalisation denominators of that head at those
    positions (``None`` for models without q/k norm), ``pos`` ``[N]`` the token positions.
    Returns ``[N, M, d]``."""
    raw = z[:, :, None] * dec[None].to(z.dtype)
    den = None if denom is None else denom.reshape(-1, 1, 1).to(z.dtype)
    tilde, _ = adapter.post(side, raw, denom=den, pos=pos[:, None].expand(z.shape[0], z.shape[1]))
    return tilde


@torch.no_grad()
def centred_key_vectors(kt: torch.Tensor) -> torch.Tensor:
    """Running mean over key positions: ``kt`` ``[T, M, d]`` -> ``kbar[t] = mean_{p<=t} kt[p]``."""
    steps = torch.arange(1, kt.shape[0] + 1, device=kt.device, dtype=kt.dtype)
    return kt.cumsum(0) / steps[:, None, None]


@torch.no_grad()
def link_pair_matrix(adapter: AttentionAdapter, folded: FoldedQK, head: int,
                     zq: torch.Tensor, zk: torch.Tensor,
                     q_denom: torch.Tensor | None, k_denom: torch.Tensor | None,
                     t_idx: torch.Tensor, s_idx: torch.Tensor,
                     kt: torch.Tensor | None = None, kbar: torch.Tensor | None = None) -> torch.Tensor:
    """Pair contributions ``C`` ``[L, Mq, Mk]`` for ``L`` links of ONE document and ONE query head.

    ``zq`` ``[T, Mq]``: activations of the head's query neurons at every position of the
    document; ``zk`` ``[T, Mk]``: activations of the key neurons of key head
    ``q_to_k[head]``; ``q_denom`` / ``k_denom`` ``[T, 1]``: forward-pass denominators of that
    query head / key head (``None`` without q/k norm).  ``kt`` / ``kbar`` may be passed to
    reuse the key-side tensors across chunks of links (see :func:`key_tensors`)."""
    g = adapter.geometry
    kh = g.q_to_k[head]
    if kt is None or kbar is None:
        kt, kbar = key_tensors(adapter, folded, kh, zk, k_denom)
    qt = write_vectors(adapter, "q", zq[t_idx], folded.q.dec[head],
                       None if q_denom is None else q_denom[t_idx], t_idx)  # [L, Mq, d]
    kc = kt[s_idx] - kbar[t_idx]  # [L, Mk, d]
    return torch.einsum("lad,lbd->lab", qt, kc) * g.scaling


@torch.no_grad()
def key_tensors(adapter: AttentionAdapter, folded: FoldedQK, key_head: int, zk: torch.Tensor,
                k_denom: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
    """Key-side write vectors ``[T, Mk, d]`` of one key head in one document and their
    running means."""
    T = zk.shape[0]
    pos = torch.arange(T, device=zk.device)
    kt = write_vectors(adapter, "k", zk, folded.k.dec[key_head], k_denom, pos)
    return kt, centred_key_vectors(kt)


@torch.no_grad()
def link_metrics(C: torch.Tensor) -> dict[str, torch.Tensor]:
    """Per-link summaries of pair matrices ``C`` ``[L, Mq, Mk]``.

    total       sum of all pair contributions (the neuron-pair part of the centred score)
    abs         sum of absolute contributions
    pos         positive mass, sum of the positive contributions
    cancel      abs / |total|                                    (inf where total == 0)
    n80_pos     pairs (largest first) needed to reach 80 % of the positive mass (0 if none)
    n_suff_net  pairs (largest first) needed to reach 80 % of the net score (-1 if total <= 0)
    cq, ck      positive row / column sums normalised to 1 per link ([L, Mq], [L, Mk]);
                all-zero where a link has no positive row / column sum
    """
    L = C.shape[0]
    flat = C.reshape(L, -1)
    total = flat.sum(1)
    abs_sum = flat.abs().sum(1)
    pos = flat.clamp_min(0).sum(1)
    srt = flat.sort(dim=1, descending=True).values
    cum = srt.cumsum(1)
    tol = 1e-6 * abs_sum.clamp_min(1e-30)

    def first_reach(target: torch.Tensor) -> torch.Tensor:
        hit = cum >= (target - tol)[:, None]
        return torch.where(hit.any(1), hit.float().argmax(1) + 1, torch.full_like(total, -1.0)).long()

    n80 = torch.where(pos > 0, first_reach(0.8 * pos), torch.zeros(L, dtype=torch.long, device=C.device))
    nsuff = torch.where(total > 0, first_reach(0.8 * total), torch.full((L,), -1, dtype=torch.long,
                                                                         device=C.device))
    rq = C.sum(2).clamp_min(0)
    rk = C.sum(1).clamp_min(0)
    cq = rq / rq.sum(1, keepdim=True).clamp_min(1e-30)
    ck = rk / rk.sum(1, keepdim=True).clamp_min(1e-30)
    cancel = abs_sum / total.abs()
    return {"total": total, "abs": abs_sum, "pos": pos, "cancel": cancel, "n80_pos": n80,
            "n_suff_net": nsuff, "cq": cq, "ck": ck}


@torch.no_grad()
def centred_logit(scores: torch.Tensor, t_idx: torch.Tensor, s_idx: torch.Tensor) -> torch.Tensor:
    """``dl(t, s)`` for links of one head of one document; ``scores`` ``[T, T]`` (unmasked)."""
    rows = scores[t_idx]  # [L, T]
    T = scores.shape[-1]
    keys = torch.arange(T, device=scores.device)
    allowed = keys[None, :] <= t_idx[:, None]
    mean = (rows * allowed).sum(1) / (t_idx + 1).to(rows.dtype)
    return rows.gather(1, s_idx[:, None]).squeeze(1) - mean


def credit_summary(p: torch.Tensor, rate: torch.Tensor, thresholds: list[float]) -> dict:
    """Source summaries for one side.  ``p``: credit per neuron (any shape, sums to 1 over all
    neurons of the side), ``rate``: firing rate per neuron (same shape)."""
    p, rate = p.flatten().double(), rate.flatten().double()
    tot = float(p.sum())
    nan = float("nan")
    if tot <= 0:
        return {"dense_credit": {str(t): nan for t in thresholds}, "credit_weighted_rate": nan,
                "top10_share": nan, "n80_neurons": -1}
    p = p / tot
    srt = p.sort(descending=True).values
    n80 = int((srt.cumsum(0) < 0.8 - 1e-12).sum()) + 1
    return {"dense_credit": {str(t): float(p[rate >= t].sum()) for t in thresholds},
            "credit_weighted_rate": float((p * rate).sum()),
            "top10_share": float(srt[:10].sum()), "n80_neurons": n80}
