"""Rebuild the aggregate anchor from the verified 410M Colab export (offline)."""

import argparse
from pathlib import Path

from dauerfeuer.utils import read_json, sha256_file, write_json
from dauerfeuer.zug_measure import GROUPS

SOURCE = "e39c7c9da75639a6c9b74a3cc2a3b9627e3a7ded1e5285956244613d6c1df4f6"


def extract(path):
    if sha256_file(path) != SOURCE:
        raise ValueError("Unexpected 410M source")
    src = read_json(path)
    if src["budget_failures"] or set(src["controls"]) != {"0/A2", "0/L0", "1/A2", "2/A2"}:
        raise ValueError("Incomplete controls")
    rows = {}
    for seed in range(3):
        for name in ("A1", "A2", "P0", "P4", "P8"):
            key = f"{seed}/{name}"
            arm = src["arms"][key]
            rows[key] = {g: dict(q=both["q"]["count"], k=both["k"]["count"],
                                 ka=arm["groups"][g]["ka"], kn=arm["groups"][g]["kn"])
                         for g, both in arm["dense"].items()}
            if sum(rows[key][g][s] for g in GROUPS if g != "all" for s in ("q", "k")) != arm["count"]:
                raise ValueError("Inconsistent 410M totals")
    return dict(source_sha256=SOURCE, pool_sha256=src["references"]["pool_sha256"],
                heads_sha256=src["references"]["heads_sha256"], groups=GROUPS, width_per_side=128,
                rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    write_json(args.target, extract(args.source))
