"""Paired comparison of two sets of stored rows: the same experiments (same key, so the same
simulated bundles) analysed by two versions of the rule code.

    python checks/kennlinie/compare.py OLD NEW [--changed changed.json]

OLD and NEW are result files or directories as for ``tables.py`` (rows of ``run.py --seeds 3``;
5-seed rows are compared on each of their four verdicts).  Per cell: the number of pairs, the
verdict transitions, and the exact two-sided McNemar test (binomial test on the discordant pairs)
for "Ja" against "kein Ja" and for "Nein" against "kein Nein".  ``--changed`` writes the keys of
every changed verdict (to explain each one, e.g. by re-running it with one change of the code
reverted).
"""
from __future__ import annotations

import argparse
import collections
import json
import sys

from tables import de_p, load, mcnemar_exact, sh_s, tau_s


def verdicts(row: dict) -> dict[str, str]:
    """label -> verdict: '' for a 3-seed row, '3', '3st', '5', '5st' for a 5-seed row."""
    return {"": row["v"]} if "v" in row else {k: a["v"] for k, a in row["a"].items()}


def compare(old: dict, new: dict) -> tuple[str, list[dict]]:
    pairs = collections.defaultdict(list)
    for key, r_new in new.items():
        r_old = old.get(key)
        if r_old is None:
            continue
        vo, vn = verdicts(r_old), verdicts(r_new)
        for lab in vn:
            if lab in vo:
                w, t, sh, i, S = key
                pairs[(w, t, sh, S, lab)].append((key, vo[lab], vn[lab]))
    lines = ["| Welt | τ | gem. Anteil | Seeds | Paare | Ja alt / neu | Nein alt / neu | Übergänge (alt → neu) | "
             "Ja → kein Ja | kein Ja → Ja | McNemar p (Ja) | Nein → kein Nein | kein Nein → Nein | McNemar p (Nein) |",
             "|:---|---:|---:|:---|---:|---:|---:|:---|---:|---:|---:|---:|---:|---:|"]
    changed = []
    for cell in sorted(pairs, key=lambda c: (c[0], c[1], c[2], c[3], c[4])):
        ps = pairs[cell]
        tr = collections.Counter((a, b) for _, a, b in ps)
        b_ja = sum(a == "ja" and b != "ja" for _, a, b in ps)
        c_ja = sum(a != "ja" and b == "ja" for _, a, b in ps)
        b_ne = sum(a == "nein" and b != "nein" for _, a, b in ps)
        c_ne = sum(a != "nein" and b == "nein" for _, a, b in ps)
        w, t, sh, S, lab = cell
        trs = ", ".join(f"{a}→{b} {k}" for (a, b), k in sorted(tr.items()) if a != b) or "keine Änderung"
        ja = f"{sum(a == 'ja' for _, a, _ in ps)} / {sum(b == 'ja' for _, _, b in ps)}"
        ne = f"{sum(a == 'nein' for _, a, _ in ps)} / {sum(b == 'nein' for _, _, b in ps)}"
        lines.append(f"| {w} | {tau_s(t)} | {sh_s(sh)} | {S}{' ' + lab if lab else ''} | {len(ps)} | {ja} | {ne} | {trs} | {b_ja} | "
                     f"{c_ja} | {de_p(mcnemar_exact(b_ja, c_ja))} | {b_ne} | {c_ne} | {de_p(mcnemar_exact(b_ne, c_ne))} |")
        changed += [{"key": list(k), "label": lab, "old": a, "new": b} for k, a, b in ps if a != b]
    n = sum(len(p) for p in pairs.values())
    lines.append("")
    lines.append(f"Paare: {n}, geänderte Urteile: {len(changed)}.")
    return "\n".join(lines), changed


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="paired comparison of two sets of stored rows")
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--changed", default=None, help="write the changed verdicts (JSON) here")
    a = ap.parse_args(argv)
    old, new = load([a.old])["rows"], load([a.new])["rows"]
    text, changed = compare(old, new)
    print(text)
    if a.changed:
        with open(a.changed, "w") as fh:
            json.dump(changed, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
