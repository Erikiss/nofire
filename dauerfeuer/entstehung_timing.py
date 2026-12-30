"""Read the verified native series, select checkpoints and apply the timing guard."""

from __future__ import annotations

import numpy as np

from .communities_io import Ledger
from .entstehung_io import CHECKPOINTS, PLAN
from .utils import read_json, sha256_file


def series(dest):
    chain = Ledger(dest)
    if len(chain.entries) < 3 or chain.entries[2]["previous"] != PLAN:
        raise ValueError("Missing V13 and V14")
    rows = {}
    for step, (revision, weights) in CHECKPOINTS.items():
        parts = {}
        for kind in ("proxy", "native"):
            rec, = [r for r in chain.get(kind) if r["step"] == step]
            path = dest / f"{kind}_{step}.json"
            if sha256_file(path) != rec["sha256"] or (rec["revision"], rec["weights"]) != (revision, weights):
                raise ValueError(f"Wrong {kind} record at {step}")
            parts[kind] = read_json(path)
            if parts[kind]["step"] != step:
                raise ValueError("Mismatched step")
        if sha256_file(dest / f"native_{step}.npz") != rec["raw"]:
            raise ValueError("Changed document statistics")
        proxy = parts["proxy"]
        table = proxy["table"]
        rows[step] = dict(heads=proxy["heads"], maximum=np.max(proxy["scores"]),
                          sink=np.mean(table["attn_sink"]), links=sum(table["n_links"]),
                          static_mm=np.mean(table["static_share_mm"]),
                          static_any=1 - np.mean(table["static_share_cc"]), **parts["native"])
    return rows


def selection(rows):
    steps = sorted(rows)
    cutoff = rows[steps[-1]]["uniform"] * .1
    first = next((i for i, step in enumerate(steps) if rows[step]["heads"]), None)
    window = steps[first-1:first+2] if first else []
    skipped = [s for s in window if s != 0 and rows[s]["uniform"] < cutoff]
    return dict(threshold=cutoff, window=window, skipped=skipped,
                train=sorted({0, *window} - set(skipped)),
                reversion=bool(first is not None and any(not rows[s]["heads"] for s in steps[first:])))


def timing(plan, e1):
    def result(reason, v13="offen", v14="offen"):
        return dict(V13=v13, V14=v14, reason=reason)

    n0 = e1.get(0, {}).get("n_dense")
    if n0 is None:
        return result("missing_step0")
    if np.sum(n0):
        return result("dense_at_initialization")
    if len(plan["window"]) != 3 or plan["reversion"]:
        return result("no_unique_transition")
    if plan["skipped"] or plan["window"][0] == 0:
        return result("no_evaluable_window")
    if not all(s in e1 for s in plan["window"]):
        return result("incomplete_window")
    last = plan["window"][0]
    state = e1.get(last, {}).get("state")
    if state == "erfüllt":
        return result("E1_present", "widerlegt", "bestätigt")
    if state == "widerlegt":
        return result("E1_absent", "bestätigt", "widerlegt")
    return result("E1_open")
