"""CPU positive and negative controls. The unobserved next word is encoded by a prefix cue."""

import numpy as np
import torch

from . import laesion_rules as rules
from .measure import kl_from_logits
from .nullpunkt_measure import key_terms
from .nullpunkt_laesion_stats import sink_summary


def toy():
    # Causal single-head attention. All non-sink keys are interchangeable.
    n, t = 24, 100
    time = torch.arange(t)
    other = (time[None, :] <= time[:, None]) & (time[None, :] > 0)

    def pattern(sink):
        scores = torch.zeros(t, t, dtype=torch.float64).masked_fill(~other, -torch.inf)
        scores[:, 0] = (time.clamp_min(1).double() * sink / (1 - sink)).log()
        return scores.log_softmax(-1)

    p = pattern(.8)
    delta = key_terms(p, pattern(.01))[0] - key_terms(p, pattern(.6))[0]
    keys = np.tile(delta.mean(0).numpy(), (n, 1))
    early = np.tile(delta[31:, :32].mean(0).numpy(), (n, 1))

    # A two-word decoder. Alternating cues predict the following target perfectly.
    target = torch.arange(t + 1).repeat(n, 1) % 2
    cue = 1 - target[:, :-1]
    logits = torch.stack([1 - cue, cue], -1).double() * 4
    assert torch.equal(logits.argmax(-1), target[:, 1:])
    closed = target[:, 1:].bool().numpy()
    pairs = {k: (closed, ~closed) for k in ("form", "inside", "switch")}
    pairs["content"] = (~closed, closed)
    w = rules.draws(n // 2, rules.REPS, rules.RNG)

    def v5(a):
        per_doc = np.stack([a[:, 0], a[:, 1:].sum(1), a.sum(1)], axis=1)
        return sink_summary(per_doc[:, None], ["mixed"], w)["all"]

    result = v5(keys[1::2])
    assert result["decision"]["status"] == "bestätigt"
    assert v5(-keys[1::2])["decision"]["status"] == "widerlegt"
    assert v5(keys[1::2, ::-1])["decision"]["status"] == "widerlegt"
    def split(i):
        return {k: (a[i::2], b[i::2]) for k, (a, b) in pairs.items()}

    labels = {}
    for name, mask in (("closed", closed), ("open", ~closed), ("spike", np.zeros_like(closed)),
                       ("intact", np.zeros_like(closed))):
        if name == "spike":
            mask[np.arange(n), (np.arange(n) // 2) % 2] = True
        lesioned = torch.where(torch.as_tensor(mask)[..., None], -logits, logits)
        kn = kl_from_logits(logits, lesioned).numpy()
        selected = rules.select(kn[::2], keys[::2], split(0))
        rec = rules.test_rules(kn[1::2], keys[1::2], early[1::2], split(1), selected)
        labels[name] = sorted(k for k, v in rec.items() if v["fires"])
    assert labels == dict(closed=["form", "inside", "sink", "switch"], open=["content", "sink"],
                          spike=["sink", "tail"], intact=["sink"]), labels
    return dict(V5=result["share"]["value"], V6=labels)


if __name__ == "__main__":
    print(toy())
