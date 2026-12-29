"""CPU controls for V8. A dense Q/K coordinate changes only the odds of key zero."""

from __future__ import annotations

import torch

from .nullpunkt_ufr_stats import brake, masses

CLASSES = ["positional", "mixed", "content"]


def patterns(native, intact, zero, length=8):
    """At query t>0 there are t identical other keys. The sparse sink score is log(t) + logit(z).

    The third coordinate on both Q and K adds logit(a) - logit(z) at key zero.
    Deleting that pair leaves every sparse activation and every non-sink score unchanged.
    """
    t = torch.arange(length, dtype=torch.float64)
    future = t[:, None] < t[None, :]
    sparse_q = torch.stack([t.clamp_min(1).log(), torch.ones_like(t), torch.zeros_like(t)], dim=1)
    dense_q = torch.zeros_like(sparse_q)
    dense_q[:, 2] = 1

    def logits(sink):
        return torch.logit(torch.as_tensor(sink, dtype=t.dtype))

    sparse_k = torch.zeros(len(CLASSES), length, 3, dtype=t.dtype)
    sparse_k[:, 0, 0] = 1
    sparse_k[:, 0, 1] = logits(zero)

    def pattern(sink):
        q, k = sparse_q, sparse_k
        if sink is not None:
            dense_k = torch.zeros_like(sparse_k)
            dense_k[:, 0, 2] = logits(sink) - logits(zero)
            q, k = q + dense_q, k + dense_k
        scores = q @ k.transpose(-1, -2)
        return scores.masked_fill(future, -torch.inf).log_softmax(-1)[None]

    return pattern(native), pattern(intact), pattern(None)


def toy():
    cases = {"Bremse": (.5, .6, .2), "nur Senkenabfall": (.1, .6, .2),
             "Gleichstand mit nativ": (.2, .6, .2), "Gegenrichtung": (.5, .1, .2)}
    results = {}
    for name, sinks in cases.items():
        rows = masses(*patterns(*sinks), query_min=1, strong_min=.3)
        results[name] = brake({"0": rows}, CLASSES, seed=0)["pooled"]["groups"]["all"]["decision"]
    return results


if __name__ == "__main__":
    for name, result in toy().items():
        b, c = (result["contrasts"][k]["value"] for k in ("sink_drop", "content_excess"))
        print(f"{name}  ΔB {b:+.2f}  ΔC {c:+.2f}  {result['status']}".replace(".", ","))
