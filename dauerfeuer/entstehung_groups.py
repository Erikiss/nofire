"""Layer-matched controls for the two kinds of head interventions."""

import numpy as np

from .entstehung_io import LAYER


def head_sets(induction, previous, width=16, draws=10):
    """Draw as many other heads per layer, excluding both experimental groups."""
    groups = {}
    excluded = [set() for _ in range(LAYER)]
    for label, pairs in (("induction", induction), ("previous", previous)):
        by_layer = {}
        for i, h in pairs:
            if i >= LAYER:
                continue
            if i < 0 or not 0 <= h < width or h in excluded[i]:
                raise ValueError("Overlapping or invalid head groups")
            excluded[i].add(h)
            by_layer.setdefault(i, []).append(h)
        if by_layer:
            groups[label] = {i: sorted(heads) for i, heads in sorted(by_layer.items())}
    n = sum(map(len, groups.get("induction", {}).values()))
    if sum(map(len, groups.get("previous", {}).values())) != (n or 4):
        raise ValueError("Wrong number of previous-token heads")
    for label, seed, prefix in (("induction", 1314, "control"), ("previous", 1315, "previous_control")):
        if label not in groups:
            continue
        rng = np.random.default_rng(seed)
        for j in range(draws):
            selected = {}
            for i, heads in groups[label].items():
                pool = sorted(set(range(width)) - excluded[i])
                if len(pool) < len(heads):
                    raise ValueError("Insufficient layer-matched controls")
                selected[i] = sorted(rng.choice(pool, len(heads), replace=False).tolist())
            groups[f"{prefix}_{j:02d}"] = selected
    return groups
