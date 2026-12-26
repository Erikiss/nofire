"""Paired comparison of two sets of stored rows: the same experiments (same key, so the same
simulated bundles) analysed by two versions of the rule code.

    python checks/kennlinie/compare.py OLD NEW [--changed changed.json]

OLD and NEW are result files or directories as for ``tables.py`` (rows of ``run.py --seeds 3``;
5-seed rows are compared on each of their four verdicts).  Per cell: the number of pairs, the
verdict transitions, and the exact two-sided McNemar test (binomial test on the discordant pairs)
for "Ja" against "kein Ja" and for "Nein" against "kein Nein".  ``--changed`` writes the keys of
every changed verdict (to explain each one, e.g. by re-running it with one change of the code
reverted).

Completeness.  The experiments a side asked for are the selection of every ``run.py`` invocation
recorded in its files (the ``argv`` of each ``_meta`` row with event "start", read with run.py's own
parser and :func:`run.selection`) and every experiment that has a row there (a file without
``_meta`` rows, such as ``reference/``, asked for exactly the experiments it holds).  Every
experiment that both sides asked for must have one verdict row on each side, with the same
analyses (a 5-seed row: 3, 3st, 5, 5st).  It does not when a side has only error rows for it
(``run.py`` writes one for every analysis that raises, since wave 2c also for every input problem
the rule code names), when a side asked for it and never computed it (a run stopped by
``--seconds``), when the analyses of the two rows differ, or when a side's rows of it disagree in
their verdicts (``tables.load``, "conflicts").  The output names, per side, the experiments with a
verdict, the error rows and the experiments with only error rows, and the experiments that only
that side asked for (no defect: a run of a subset), then every experiment of these kinds (the first
``SHOW`` keys of each).  Exit status 1 if the comparison is incomplete in this sense, else 0.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys

import run
from tables import de_p, load, mcnemar_exact, sh_s, tau_s

SHOW = 10          # keys listed for each kind of gap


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


# --------------------------------------------------------------------------- completeness
def asked(data: dict) -> set[tuple]:
    """The experiments one side asked for (module docstring, "Completeness"); ``data`` as
    ``tables.load`` returns it."""
    keys = set(data["rows"]) | {run.row_key(r) for r in data["errors"]}
    for f, m in data["meta"]:
        if m.get("event") != "start":
            continue
        try:
            a = run.parser().parse_args(m["argv"])
        except SystemExit as exc:            # argparse ends the process on an argv it cannot read
            raise ValueError(f"{f}: the _meta row of a run does not hold an argv of run.py: {m.get('argv')}") from exc
        keys |= set(run.selection(a))
    return keys


def _key_text(key: tuple) -> str:
    w, t, sh, i, S = key
    return f"{w} τ {tau_s(t)} {sh_s(sh)} S {S} idx {i}"


def _listing(keys: list[tuple]) -> str:
    more = f", … ({len(keys) - SHOW} weitere)" if len(keys) > SHOW else ""
    return f"{len(keys)} ({', '.join(_key_text(k) for k in keys[:SHOW])}{more})"


def completeness(old: dict, new: dict) -> tuple[str, bool]:
    """Which experiments the comparison of ``old`` and ``new`` (each as ``tables.load`` returns it)
    covers (module docstring, "Completeness"): a German text and whether it is complete."""
    data = {"ALT": old, "NEU": new}
    ask = {side: asked(d) for side, d in data.items()}
    both = ask["ALT"] & ask["NEU"]
    missing = {side: sorted(both - set(d["rows"])) for side, d in data.items()}
    analyses = sorted(k for k in both if k in old["rows"] and k in new["rows"]
                      and set(verdicts(old["rows"][k])) != set(verdicts(new["rows"][k])))
    conflicts = {side: sorted(set(d["conflicts"]) & both) for side, d in data.items()}
    lines = [f"- Experimente, die beide Seiten rechnen sollten: {len(both)}; mit Urteil auf beiden Seiten: "
             f"{len(both - set(missing['ALT']) - set(missing['NEU']))}."]
    first_error = {}
    for side, d in data.items():
        with_error = {run.row_key(r) for r in d["errors"]}
        only = with_error - set(d["rows"])
        for r in d["errors"]:
            if run.row_key(r) in only and side not in first_error:
                first_error[side] = f"{_key_text(run.row_key(r))}: {r['error'][:200]}"
        lines.append(f"- {side}: Experimente mit Urteil: {len(d['rows'])}; Fehlerzeilen: {len(d['errors'])}; "
                     f"Experimente mit Fehlerzeile: {len(with_error)}, davon ohne Urteil: {len(only)}; "
                     f"Experimente mit widersprüchlichen Urteilen: {len(set(d['conflicts']))}; "
                     f"Experimente, die nur diese Seite rechnen sollte: {len(ask[side] - both)}.")
    gaps = []
    for side in ("NEU", "ALT"):
        if missing[side]:
            err = f"; erste Fehlermeldung: {first_error[side]}" if side in first_error else ""
            lines.append(f"- Ohne Urteil in {side}: {_listing(missing[side])}{err}")
            gaps.append(f"ohne Urteil in {side}: {len(missing[side])}")
    if analyses:
        lines.append(f"- Andere Auswertungen in ALT und NEU: {_listing(analyses)}")
        gaps.append(f"andere Auswertungen: {len(analyses)}")
    for side in ("ALT", "NEU"):
        if conflicts[side]:
            lines.append(f"- Widersprüchliche Urteile in {side}: {_listing(conflicts[side])}")
            gaps.append(f"widersprüchliche Urteile in {side}: {len(conflicts[side])}")
    paired = both - set(missing["ALT"]) - set(missing["NEU"]) - set(analyses) - set(conflicts["ALT"]) \
        - set(conflicts["NEU"])
    lines.append("")
    lines.append(f"Der Vergleich ist unvollständig ({'; '.join(gaps)}); vollständig gepaart: {len(paired)} von "
                 f"{len(both)} Experimenten. Status 1." if gaps else "Der Vergleich ist vollständig.")
    head = ("Vollständigkeit (gerechnet werden sollten: die Auswahl jedes Aufrufs von run.py laut seiner "
            "`_meta`-Zeile und jedes Experiment mit einer Zeile; bei einer Datei ohne `_meta`-Zeilen nur ihre Zeilen):")
    return "\n".join([head, ""] + lines), not gaps


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="paired comparison of two sets of stored rows")
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--changed", default=None, help="write the changed verdicts (JSON) here")
    a = ap.parse_args(argv)
    old, new = load([a.old]), load([a.new])
    text, changed = compare(old["rows"], new["rows"])
    gaps, complete = completeness(old, new)
    print(text)
    print()
    print(gaps)
    if a.changed:
        with open(a.changed, "w") as fh:
            json.dump(changed, fh, indent=1)
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
