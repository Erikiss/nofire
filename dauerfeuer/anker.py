"""Exploratory anchor and temperature experiments. See docs/anker.md."""

import argparse
from pathlib import Path

from .communities_io import Ledger

CHECKS = Path(__file__).resolve().parents[1] / "checks" / "anker"
PLAN = "ca2901113c36fcccb94bff05600c85c012918e2c13cd34ced5f2d5ada494555e"


def prepare(out):
    dest = out / "explorativ" / "anker"
    dest.mkdir(parents=True, exist_ok=True)
    chain = Ledger(dest)
    frozen = Ledger(CHECKS)
    if not chain.entries:
        for entry in frozen.entries[:4]:
            chain.append(entry["event"], **entry["data"])
    if len(chain.entries) < 4 or (chain.entries[4]["previous"] if len(chain.entries) > 4 else chain.head) != PLAN:
        raise ValueError("Missing or modified V20-V22 plan")
    return chain


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("senke", "temperatur"), required=True)
    for name in ("out", "data-root", "models", "grid-root"):
        p.add_argument("--" + name, type=Path, required=name in ("out", "data-root"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--n-docs", type=int, default=64)
    p.add_argument("--n-sink", type=int, default=64)
    args = p.parse_args()
    ledger = prepare(args.out)
    if args.stage == "senke":
        from .anker_export import export
        from .anker_report import report
        from .anker_senke import run
        if args.device != "cpu" or not 1 <= min(args.n_docs, args.n_sink) <= max(args.n_docs, args.n_sink) <= 200:
            p.error("Use CPU and 1 to 200 documents")
        run(args.out, args.data_root, args.models, ledger, n_docs=args.n_docs, n_sink=args.n_sink)
        report(ledger)
        export(ledger)
    else:
        from .anker_cause import qualifying
        from .anker_temperatur import run
        run(args.out, args.data_root, args.models, args.device, ledger,
            intervention=qualifying(ledger, CHECKS), grid_root=args.grid_root)


if __name__ == "__main__":
    main()
