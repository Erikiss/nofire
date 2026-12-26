"""Field-by-field comparison of two sets of rows of checks/kennlinie/run.py, paired by key.

    python checks/kennlinie/field_compare.py OLD NEW [--json out.json]

OLD and NEW are result files or directories (tables.load).  Every field of a row is compared
except ``cv`` (the rule code's hash) and ``sec`` (the time); a 5-seed row is compared on every
field of each of its four analyses ``a.3``, ``a.3st``, ``a.5``, ``a.5st``.  Prints the number of
paired rows and, per field, how many rows differ, with up to five examples; ``--json`` writes
every difference.  A row of NEW without a partner in OLD is counted and listed.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))       # tables.py of this directory
from tables import load  # noqa: E402

SKIP = {"cv", "sec"}


def flat(row: dict) -> dict:
    out = {}
    for k, v in row.items():
        if k in SKIP:
            continue
        if k == "a":
            for lab, sub in v.items():
                for kk, vv in sub.items():
                    out[f"a.{lab}.{kk}"] = vv
        else:
            out[k] = v
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    old, new = load([a.old])["rows"], load([a.new])["rows"]
    n, unpaired = 0, []
    diff = collections.Counter()
    examples = collections.defaultdict(list)
    every = []
    for key, r_new in sorted(new.items()):
        r_old = old.get(key)
        if r_old is None:
            unpaired.append(key)
            continue
        n += 1
        fo, fn = flat(r_old), flat(r_new)
        for f in sorted(set(fo) | set(fn)):
            if fo.get(f, "<missing>") != fn.get(f, "<missing>"):
                diff[f] += 1
                every.append({"key": list(key), "field": f, "old": fo.get(f, "<missing>"), "new": fn.get(f, "<missing>")})
                if len(examples[f]) < 5:
                    examples[f].append((key, fo.get(f, "<missing>"), fn.get(f, "<missing>")))
    print(f"paired rows: {n}; rows of NEW without a partner in OLD: {len(unpaired)}")
    print(f"fields that differ (rows): {dict(diff) if diff else 'none'}")
    for f, ex in examples.items():
        print(f"  {f}:")
        for e in ex:
            print(f"    {e}")
    if unpaired:
        print("unpaired:", unpaired[:10])
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(every, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
