"""Per-query sink, temperature and residual KA in nats (float64)."""

from __future__ import annotations

import torch

from .measure import pattern_kl64

PARTS = ("dimmer", "temperature", "reorder")
FIELDS = ("ka", *PARTS, "null", "beta", "sink_p", "sink_q")


def _project(p, scores, masked):
    """Find beta by safeguarded Newton iteration on the log partition.

    On the content keys x is log Q centred under P. The derivative of
    logsumexp(beta*x) is E_beta[x], its curvature Var_beta[x]. At its minimum,
    KL(r_beta || r_Q) = logsumexp(x) - logsumexp(beta*x). The dual expression
    avoids multiplying tiny moment residuals by large beta. A constant score
    has no identifiable temperature and we report the identity beta = 1.
    """
    scores = scores.masked_fill(masked, -torch.inf)
    x = scores - scores.amax(-1, keepdim=True)
    span = -x.masked_fill(masked, 0.).amin(-1)
    scale = torch.where(span > 0., span, 1.)
    x = x / scale[:, None]
    x.masked_fill_(masked, 0.)
    x -= (x * p).sum(-1, keepdim=True)
    x.masked_fill_(masked, 0.)
    # Solve in units of score range, also for nearly uniform rows.
    a = scale.clone()
    low, high = torch.full_like(a, -torch.inf), torch.full_like(a, torch.inf)
    move = high.clone()
    solution = torch.empty_like(a)
    indices = torch.arange(a.numel(), device=a.device)
    active, mask = x, masked
    for step in range(96):
        prob = (active * a[:, None]).masked_fill_(mask, -torch.inf).softmax(-1)
        weighted = prob * active
        moment = weighted.sum(-1)
        var = (weighted * active).sum(-1) - moment.square()
        converged = moment.abs() * a.abs().clamp_min(1.) <= 2e-12
        # Compact only occasionally to avoid synchronizing a GPU on each step.
        if step % 4 == 3:
            solution[indices] = a
            pending = (~converged).nonzero().flatten()
            if not pending.numel():
                break
            indices = indices[pending]
            active, mask = x[indices], masked[indices]
            a, moment, var, low, high, move = (v[pending] for v in (a, moment, var, low, high, move))
            converged = converged[pending]
        low = torch.where(moment < 0., a, low)
        high = torch.where(moment > 0., a, high)
        # Allow negative beta. Before bracketing, limit how far a vanishing
        # curvature can send us. Afterwards bisect on overshoot.
        radius = 2. * a.abs().clamp_min(1.)
        candidate = a - (moment / var.clamp_min(1e-300)).clamp(-radius, radius)
        outside = (candidate <= low) | (candidate >= high)
        # With tiny curvature at both ends of the bracket, Newton can bounce between
        # them forever. Bisect unless each step is at most half the previous one.
        outside |= low.isfinite() & high.isfinite() & ((candidate - a).abs() > .5 * move)
        candidate = torch.where(outside, (low + high) * .5, candidate)
        move = (candidate - a).abs()
        a = torch.where(converged, a, candidate)
    else:
        raise ArithmeticError("Temperature moment did not converge")
    before = (x * scale[:, None]).masked_fill_(masked, -torch.inf).logsumexp(-1)
    after = (x * solution[:, None]).masked_fill_(masked, -torch.inf).logsumexp(-1)
    return solution / scale, (before - after).clamp_min_(0.)


def _block(a, b, draws, generator):
    """Rows with at least one admissible content key, in bounded-size blocks."""
    ka = pattern_kl64(a, b)
    a, b = a.double(), b.double()
    lp, lq = a[:, 1:].log_softmax(-1), b[:, 1:].log_softmax(-1)
    a, b = a.log_softmax(-1), b.log_softmax(-1)
    # Do not obtain log(content mass) via log(1 - sink) or obtain log r
    # by subtracting two very large numbers when the sink dominates.
    rp, rq = a[:, 1:].logsumexp(-1), b[:, 1:].logsumexp(-1)
    sink_p, sink_q = a[:, 0].exp(), b[:, 0].exp()
    mass = rp.exp()
    dimmer = (sink_p * (a[:, 0] - b[:, 0]) + mass * (rp - rq)).clamp_min_(0.)
    masked = lp.isneginf()
    p = lp.exp()
    error = (lq - lp).masked_fill_(masked, 0.)
    mean = (p * error).sum(-1)
    beta, temp = _project(p, lq, masked)
    temp *= mass
    reorder = (-mass * mean - temp).clamp_min_(0.)
    null = torch.zeros_like(temp)
    if draws:
        # Only r_Q changes. The Bernoulli term and the native mass stay fixed.
        error -= mean[:, None]
        for _ in range(draws):
            signs = torch.randint(2, p.shape, device=p.device, generator=generator, dtype=torch.int8)
            logits = lp + error * signs.mul_(2).sub_(1)
            null += _project(p, logits, masked)[1]
        null *= mass / draws
    return dict(ka=ka, dimmer=dimmer, temperature=temp, reorder=reorder, null=null,
                beta=beta, sink_p=sink_p, sink_q=sink_q)


@torch.no_grad()
def decompose(logp, logq, *, seed=0, draws=8, open_first=False):
    """Split [B,H,T,T] causal log patterns into [B,H,T] tensors.

    Future keys must be -inf, except query zero when open_first is requested.
    Raw temperature and reorder are nonnegative. Correct by subtracting 'null'
    from temperature and adding it to reorder, without truncating signed values.
    With no content keys or a constant arm, beta defaults to 1.
    """
    if (logp.shape != logq.shape or logp.ndim != 4 or logp.size(-1) != logp.size(-2)
            or not logp.numel() or draws < 0):
        raise ValueError("Expected matching nonempty square causal patterns and nonnegative draws")
    batch, heads, size, _ = logp.shape
    expected = torch.ones((size, size), dtype=torch.bool, device=logp.device).triu_(1)
    if open_first:
        expected[0] = False
    for v in (logp, logq):
        if not torch.equal(v.isneginf(), expected.expand_as(v)) or not v[..., 0, 0].isfinite().all():
            raise ValueError("Unexpected attention mask or invalid first query")
    generator = torch.Generator(device=logp.device).manual_seed(seed)
    out = {key: torch.zeros((batch, heads, size), dtype=torch.float64, device=logp.device)
           for key in FIELDS}
    for key in ("beta", "sink_p", "sink_q"):
        out[key][..., 0] = 1.
    # Skip the masked upper triangle in tiles. Use all keys in an open row 0.
    budget = 2**21 if logp.is_cuda else 2**18
    width = max(1, budget // (batch * heads * size))
    tiles = [(start, min(size, start + width)) for start in range(1, size, width)]
    if open_first and size > 1:
        # Draw signs for this extra query last. Queries 1..T-1 then get the
        # same signs in the original and intervened model.
        tiles.append((0, 1))
    for start, stop in tiles:
        keys = size if start == 0 else stop
        a, b = (v[..., start:stop, :keys].reshape(-1, keys) for v in (logp, logq))
        values = _block(a, b, draws, generator)
        for key, value in values.items():
            out[key][..., start:stop] = value.reshape(batch, heads, -1)
    if (not torch.isfinite(torch.stack(list(out.values()))).all()
            or not torch.allclose(sum(out[k] for k in PARTS), out["ka"], atol=1e-10, rtol=1e-12)):
        raise ArithmeticError("Invalid per-query temperature split")
    return out
