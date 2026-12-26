"""Tables of the operating characteristic from the stored rows (``run.py``).

    python checks/kennlinie/tables.py [RESULTS ...] [--out checks/kennlinie/tables.md]

RESULTS are result files or directories (default: ``results/`` next to this file); every
``*.jsonl.gz`` in a directory is read.  Each cell (world, tau, shared, seeds) uses its balanced
prefix: the experiments idx 0 .. N-1 with N the largest multiple of 9 for which all of them are
present, so that every (sg, su) setting appears equally often.

Two analyses change the rule after the fact and are exact on the stored rows:

* rule 4 without the demand that E1, E2 and E4 hold in "Deckel 5 %": ``decide_rows`` repeats
  ``verdict.decide`` on the stored states (chain checks not passed, variants not run, the six
  conditions, the contradictions per condition and variant, the states in "Deckel 5 %") with and
  without that demand; with it, it must give the stored verdict in every row (checked);
* the staged seeds ("gestuft"): the 3-seed verdict, and the 5-seed verdict where that is "nicht
  entscheidbar" -- an upper bound, since the text tops up only when the seed criterion or the
  "in jedem Seed" clauses are the reason.

The seed criterion "nur Vorzeichen und gepaarter t-Test" and the 3-of-5-seed analysis come from
the simulation itself (``run.py --seeds 5``).

The alternative "Sperre nur bei L_m < 0 in jedem Seed" of section 13 (``negative_gap_lock:
jeder_seed``) is counted on the stored rows of the experiments in which the lock kept the main
analysis from a Nein (counterfactual ``cf.lock``): :func:`lock_needs_every_seed` reads from the
stored per-seed values whether the alternative lifts that lock (Table 8).
"""
from __future__ import annotations

import argparse
import collections
import glob
import gzip
import json
import math
import os
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
WORLD_ORDER = ["H1", "H2", "N1", "N2g0", "N2g2", "N2g5", "N3", "N4", "N5", "N6", "A1", "A2", "A3", "A4"]
TAUS = (0.01, 0.02, 0.05)
SHARED = (0.0, 3.0)
SU = (0.05, 0.15, 0.30)
CONDS = ("E1", "E2", "E4", "E3", "Kap", "Unt")          # order of the condition string "c"
COND_TEXT = {"E1": "E1", "E2": "E2", "E4": "E4", "E3": "E3", "Kap": "Kapazität", "Unt": "Unterraum"}
EXPECT = {"H1": "Ja", "H2": "Ja oder ne, nie Nein", "N1": "Nein", "N2g0": "Nein oder ne", "N2g2": "Nein oder ne",
          "N2g5": "Nein oder ne", "N3": "Nein oder ne", "N4": "Nein", "N5": "Nein", "N6": "Nein",
          "A1": "nie Ja; Nein nur über E2", "A2": "meist ne", "A3": "ne", "A4": "ne"}
WRONG = {"H1": ("nein",), "H2": ("nein",), "A3": ("ja", "nein"), "A4": ("ja", "nein")}
NEIN_RIGHT = ("N1", "N2g0", "N2g2", "N2g5", "N3", "N4", "N5", "N6", "A1")
Z95 = 1.959963984540054


# --------------------------------------------------------------------------- reading
def _read_gz(path: str) -> list[dict]:
    """Rows of a multi-member gzip JSONL file; a cut-off last member contributes its complete lines."""
    data, text = open(path, "rb").read(), b""
    while data:
        d = zlib.decompressobj(wbits=31)
        try:
            text += d.decompress(data)
        except zlib.error:
            break
        if not d.eof:
            break
        data = d.unused_data
    rows = []
    for line in text.split(b"\n"):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def load(paths: list[str]) -> dict:
    files = []
    for p in paths:
        files += sorted(glob.glob(os.path.join(p, "*.jsonl.gz"))) if os.path.isdir(p) else [p]
    rows, meta, errors, conflicts = {}, [], [], []
    for f in files:
        for r in _read_gz(f):
            if "_meta" in r:
                meta.append((os.path.basename(f), r["_meta"]))
                continue
            if "error" in r:
                errors.append(r)
                continue
            key = (r["w"], float(r["t"]), float(r["sh"]), int(r["i"]), int(r["S"]))
            if key in rows and _verdicts(rows[key]) != _verdicts(r):
                conflicts.append(key)
            rows.setdefault(key, r)
    return {"files": files, "rows": rows, "meta": meta, "errors": errors, "conflicts": conflicts}


def _verdicts(r: dict):
    return r["v"] if "v" in r else tuple(sorted((k, a["v"]) for k, a in r["a"].items()))


def balanced(rows: dict, step: int = 9) -> tuple[dict, dict]:
    """cell (w, t, sh, S) -> rows with idx < N (N: largest multiple of ``step`` with idx 0..N-1 present)."""
    by = collections.defaultdict(dict)
    for (w, t, sh, i, S), r in rows.items():
        by[(w, t, sh, S)][i] = r
    out, info = {}, {}
    for cell, rs in by.items():
        n = 0
        while n in rs:
            n += 1
        nb = n // step * step
        out[cell] = [rs[i] for i in range(nb)]
        info[cell] = (len(rs), nb)
    return out, info


# --------------------------------------------------------------------------- the rule on stored states
def decide_rows(r: dict, cap5_demand: bool = True) -> str:
    """``verdict.decide`` repeated on the stored states of one row (see the module docstring)."""
    if r["ch"] or r["nr"]:
        return "ne"
    st = dict(zip(CONDS, r["c"]))
    refuted = [k for k in CONDS if st[k] == "F"]
    if refuted:
        return "nein" if any(k not in r["x"] for k in refuted) else "ne"
    if all(st[k] == "P" for k in CONDS):
        against_yes = any(v != "dense_by_threshold" for vs in r["x"].values() for v in vs)
        if against_yes or (cap5_demand and r["c5"] != "PPP"):
            return "ne"
        return "ja"
    return "ne"


def is_wrong(world: str, v: str, rests_on) -> bool:
    if world in NEIN_RIGHT + ("A2",):
        return v == "ja" or (world == "A1" and v == "nein" and list(rests_on) != ["E2"])
    return v in WRONG.get(world, ())


def lock_needs_every_seed(r: dict) -> bool:
    """Does the alternative of section 13, row "Sperre „L_m < 0 belegt“" (``negative_gap_lock:
    jeder_seed``: "Die Sperre greift nur, wenn L_m < 0 zusätzlich in jedem Seed als Punktschätzung
    gilt") lift the lock of the main analysis of row ``r``?  True iff no measure with "L_m < 0
    belegt" (``neg``) has L_m < 0 in every seed.

    Read from the stored per-seed relative gaps ``l`` (``run.py``: l_m(σ) = L_m(σ) / KL_m(A1)(σ),
    the per-seed values of the test l_m, rounded to four places): l_m(σ) has the sign of L_m(σ),
    the per-seed value of the test L_m that ``endpoints.Family.shown`` compares with 0, because
    the per-seed mean of KL_m(A1) is positive.  A negative value that rounds to zero is stored as
    -0.0 and keeps its sign (``math.copysign``).  Raises ValueError if a measure of ``neg`` has no
    stored per-seed values or an unknown one (None): its sign cannot be read then."""
    for m in r["neg"]:
        values = (r.get("l") or {}).get(m)
        if not values or any(v is None for v in values):
            raise ValueError(f"row {r.get('w')} τ {r.get('t')} {r.get('sh')} idx {r.get('i')}: no per-seed l_{m} "
                             f"of a measure with L_{m} < 0 belegt: {values}")
        if all(math.copysign(1.0, v) < 0 for v in values):
            return False
    return True


# --------------------------------------------------------------------------- formatting
def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value: 2 * P(X <= min(b, c)), X ~ Bin(b + c, 1/2), at most 1."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2.0 ** n)


def de_p(p: float) -> str:
    """A p-value in German notation: '0,45', '0,031', '4·10⁻⁸'."""
    if p >= 0.01:
        return de(p, 2 if p >= 0.1 else 3)
    e = math.floor(math.log10(p))
    m = p / 10 ** e
    sup = str(e).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"{de(m, 0) if round(m, 1) == round(m) else de(m, 1)}·10{sup}"


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + Z95 * Z95 / n
    c = (p + Z95 * Z95 / (2 * n)) / d
    h = Z95 * math.sqrt(p * (1 - p) / n + Z95 * Z95 / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def de(x: float, nd: int = 1) -> str:
    """A number with a decimal comma."""
    if x != x:
        return "–"
    return f"{x:.{nd}f}".replace(".", ",").replace("-", "−")


def pct(k: int, n: int, nd: int = 1) -> str:
    return de(100.0 * k / n, nd) if n else "–"


def pci(k: int, n: int, nd: int = 1) -> str:
    """'66,7 [62,6; 70,5]': percentage with its 95 % Wilson interval."""
    if not n:
        return "–"
    lo, hi = wilson(k, n)
    return f"{pct(k, n, nd)} [{de(100 * lo, nd)}; {de(100 * hi, nd)}]"


def tau_s(t: float) -> str:
    return f"{de(100 * t, 0)} %"


def sh_s(sh: float) -> str:
    return "ohne" if sh == 0 else f"{de(sh, 0)} τ"


def table(head: list[str], rows: list[list], align: str | None = None) -> str:
    align = align or "l" + "r" * (len(head) - 1)
    sep = ["---:" if a == "r" else ":---" for a in align]
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join(sep) + "|"]
    lines += ["| " + " | ".join(str(x) for x in row) + " |" for row in rows]
    return "\n".join(lines)


# --------------------------------------------------------------------------- the tables
def counts(rs: list[dict], key=lambda r: r["v"]) -> collections.Counter:
    return collections.Counter(key(r) for r in rs)


def t_runs(data: dict, info: dict) -> str:
    """One line per invocation of run.py (its start and end rows)."""
    rows, open_, recomputed = [], {}, []

    def options(argv: list) -> dict:
        return {argv[i]: argv[i + 1] for i in range(len(argv) - 1) if argv[i].startswith("--")}

    for f, m in data["meta"]:
        if m.get("event") == "start":
            open_[f] = m
        elif m.get("event") == "end":
            s = open_.pop(f, {})
            opt = options(s.get("argv", []))
            rows.append([f"`{f}`", s.get("time", "?").replace("T", " ").rstrip("Z"), opt.get("--worlds", "alle"),
                         opt.get("--n", "?"), opt.get("--seeds", "3"), m["done"], de(m["seconds"] / 60.0, 0),
                         "ja" if m.get("stopped_by_budget") else "nein", m.get("cv", "?")])
        elif m.get("event") == "recompute_cf":
            opt = options(m.get("argv", []))
            rows.append([f"`{f}`", m.get("time", "?").replace("T", " ").rstrip("Z"),
                         f"{opt.get('--worlds', 'alle')}: nur Gegenproben neu (A2 nicht austrainiert)",
                         opt.get("--n", "?"), "3", m["rows"], de(m["seconds"] / 60.0, 0), "nein", m.get("cv", "?")])
            recomputed.append((m["rows"], len(m["changed"])))
    for f, s in open_.items():
        rows.append([f"`{f}`", s.get("time", "?"), "(ohne Ende: abgebrochen)", "", "", "", "", "", s.get("cv", "?")])
    cv_rows = sorted({r.get("cv") for r in data["rows"].values()})
    out = table(["Datei", "Start (UTC)", "Welten", "n je Zelle", "Seeds", "Experimente", "Minuten",
                 "Zeitgrenze erreicht", "Code (cv)"], rows, "lllrrrrll")
    out += (f"\n\nZeilen: {len(data['rows'])}, Fehlerzeilen: {len(data['errors'])}, widersprüchliche Doppel: "
            f"{len(data['conflicts'])}. Code der Zeilen (cv): {', '.join(str(c) for c in cv_rows)}.")
    if recomputed:
        out += (f" Gegenproben nachgerechnet (`run.py --recompute-cf`): {sum(n for n, _ in recomputed)} Zeilen, "
                f"davon {sum(k for _, k in recomputed)} mit geänderter Gegenprobe; alle übrigen Felder kamen gleich heraus.")
    return out


def t_all(cells: dict) -> str:
    rows = []
    for w in WORLD_ORDER:
        for t in TAUS:
            for sh in SHARED:
                rs = cells.get((w, t, sh, 3))
                if not rs:
                    continue
                c, n = counts(rs), len(rs)
                wrong = sum(is_wrong(w, r["v"], r["ro"]) for r in rs)
                rows.append([w, tau_s(t), sh_s(sh), n, pci(c["ja"], n), pci(c["nein"], n), pci(c["ne"], n),
                             pci(wrong, n), EXPECT[w]])
    return table(["Welt", "τ", "gem. Anteil", "n", "Ja %", "Nein %", "ne %", "falsch %", "richtig wäre"], rows,
                 "lllrrrrrl")


def t_h1(cells: dict) -> str:
    rows = []
    for t in TAUS:
        for sh in SHARED:
            rs = cells.get(("H1", t, sh, 3), [])
            if not rs:
                continue
            c, n = counts(rs), len(rs)
            rows.append([tau_s(t), sh_s(sh), n, pci(c["ja"], n), c["nein"], pci(c["ne"], n)])
    return table(["τ", "gem. Anteil", "n", "Ja % [95 %]", "Nein", "ne %"], rows, "llrrrr")


def t_false_yes(cells: dict) -> str:
    rows = []
    for w in WORLD_ORDER[2:]:
        rs = [r for (ww, t, sh, S), x in cells.items() if ww == w and S == 3 for r in x]
        if not rs:
            continue
        n, k = len(rs), sum(r["v"] == "ja" for r in rs)
        lo, hi = wilson(k, n)
        per = []
        for t in TAUS:
            for sh in SHARED:
                x = cells.get((w, t, sh, 3), [])
                if x:
                    per.append(f"{sum(r['v'] == 'ja' for r in x)}/{len(x)}")
        rows.append([w, EXPECT[w], n, k, f"{pct(k, n, 2)} [{de(100 * lo, 2)}; {de(100 * hi, 2)}]", " · ".join(per)])
    return table(["Welt", "richtig wäre", "n", "Ja", "Ja % [95 %]", "Ja je Zelle (τ 1, 2, 5 %; je ohne / mit gem. Anteil)"],
                 rows, "llrrrl")


def t_a4(cells: dict) -> tuple[str, list[str]]:
    rows, listing = [], []
    for t in TAUS:
        for sh in SHARED:
            rs = cells.get(("A4", t, sh, 3), [])
            if not rs:
                continue
            n = len(rs)
            k = sum(r["v"] == "ja" for r in rs)
            k0 = sum(decide_rows(r, cap5_demand=False) == "ja" for r in rs)
            e2 = sum(r["c5"][1:2] == "P" for r in rs)
            rows.append([tau_s(t), sh_s(sh), n, pci(k, n), pci(k0, n), pci(e2, n)])
            for r in rs:
                if r["v"] == "ja":
                    listing.append(_describe(r))
    return table(["τ", "gem. Anteil", "n", "Ja % mit Regel 4", "Ja % ohne die Forderung (nachträglich)",
                  "E2 erfüllt in „Deckel 5 %“"], rows, "llrrrr"), listing


def _describe(r: dict) -> str:
    l5 = r.get("l5", {})
    seeds = "; ".join(f"{m} " + "/".join(de(x, 3) if x is not None else "–" for x in l5.get(m, [])) for m in ("KA", "KN"))
    main = "; ".join(f"{m} " + "/".join(de(x, 3) if x is not None else "–" for x in r.get("l", {}).get(m, []))
                     for m in ("KA", "KN"))
    return (f"- {r['w']}, τ = {tau_s(r['t'])}, gem. Anteil {sh_s(r['sh'])}, idx {r['i']} (sg {de(r['sg'], 2)}, "
            f"su {de(r['su'], 2)}): M* = {{{', '.join(r['ms'])}}}; l_m je Seed {main}; in „Deckel 5 %“ {seeds}, "
            f"L_m > 0 belegt (KA, KN): {r.get('L5', '?')}")


def t_a3(cells: dict, cells5: dict) -> str:
    rows = []
    for t in TAUS:
        for sh in SHARED:
            rs = cells.get(("A3", t, sh, 3), [])
            if not rs:
                continue
            n, k = len(rs), sum(r["v"] == "ja" for r in rs)
            r5 = cells5.get(("A3", t, sh, 5), [])
            k3 = sum(r["a"]["3"]["v"] == "ja" for r in r5)
            k5 = sum(r["a"]["5"]["v"] == "ja" for r in r5)
            rows.append([tau_s(t), sh_s(sh), n, pci(k, n), len(r5) or "–", pci(k3, len(r5)) if r5 else "–",
                         pci(k5, len(r5)) if r5 else "–"])
    return table(["τ", "gem. Anteil", "n (3 Seeds)", "Ja % (3 Seeds)", "n (5-Seed-Experimente)",
                  "Ja % mit ihren Seeds 0–2", "Ja % mit 5 Seeds"], rows, "llrrrrr")


def t_su(cells: dict) -> str:
    rows = []
    for t in TAUS:
        rs = [r for sh in SHARED for r in cells.get(("H1", t, sh, 3), [])]
        row = [tau_s(t)]
        for su in SU:
            x = [r for r in rs if abs(r["su"] - su) < 1e-9]
            row.append(pci(sum(r["v"] == "ja" for r in x), len(x)) + f" (n {len(x)})")
        x = [r for r in rs if abs(r["su"] - 0.30) < 1e-9]
        n = len(x)
        both = sum(set(r["ms"]) == {"KA", "KN"} for r in x)
        rka = sum(r["RKA"][4] == "1" for r in x)
        rkn = sum(r["RKN"][4] == "1" for r in x)
        e3 = sum(r["c"][3] == "P" for r in x)
        row += [pct(both, n, 0), pct(rka, n, 0), pct(rkn, n, 0), pct(e3, n, 0)]
        rows.append(row)
    return table(["τ", "Ja % bei su 0,05", "Ja % bei su 0,15", "Ja % bei su 0,30",
                  "su 0,30: M* = {KA, KN} %", "su 0,30: R_KA(8) > 0,5 belegt %", "su 0,30: R_KN(8) > 0,5 belegt %",
                  "su 0,30: E3 erfüllt %"], rows, "lrrrrrrr")


def t_n3(cells: dict) -> str:
    rows = []
    for t in TAUS:
        for sh in SHARED:
            rs = cells.get(("N3", t, sh, 3), [])
            if not rs:
                continue
            n = len(rs)
            c = counts(rs)
            rests = counts([r for r in rs if r["v"] == "nein"], key=lambda r: "+".join(r["ro"]))
            ms = [r for r in rs if r["ms"]]
            allcc = sum(set(r["cc"]) >= {0, 1, 2, 4, 8} for r in ms)
            alllh = sum(set(r["lh"]) >= {0, 1, 2, 4, 8} for r in ms)
            rows.append([tau_s(t), sh_s(sh), n, pci(c["nein"], n), pci(c["ja"], n),
                         ", ".join(f"{k or '–'} {v}" for k, v in rests.most_common()) or "–",
                         f"{allcc}/{len(ms)}", f"{alllh}/{len(ms)}"])
    return table(["τ", "gem. Anteil", "n", "Nein % [95 %]", "Ja %", "Nein ruht auf",
                  "„kann nicht tragen“ in jedem Rang (mit M*)", "Vorsprung < halbe Lücke in jedem Seed und Rang (mit M*)"],
                 rows, "llrrrlrr")


def _lock_prevents_no(r: dict) -> bool:
    """The lock "L_m < 0 belegt" kept the main analysis from a Nein (counterfactual ``cf.lock``)."""
    return r["v"] != "nein" and r["cf"]["lock"] == "nein"


def lock_counts(cells: dict) -> dict:
    """Per world (3-seed cells): ``(x, y)``, y the experiments in which the lock kept the main
    analysis from a Nein (``cf.lock`` "nein", the verdict not), x those of them in which the
    alternative "Sperre nur bei L_m < 0 in jedem Seed" lifts that lock (:func:`lock_needs_every_seed`)."""
    out = {}
    for w in WORLD_ORDER:
        rs = [r for t in TAUS for sh in SHARED for r in cells.get((w, t, sh, 3), [])]
        if rs:
            locked = [r for r in rs if _lock_prevents_no(r)]
            out[w] = (sum(lock_needs_every_seed(r) for r in locked), len(locked))
    return out


def lock_sentence(counts: dict) -> str:
    """The count of :func:`lock_counts` in words: the worlds in which a Nein is right
    (:data:`NEIN_RIGHT`; there the alternative gives back right Neins) and the other worlds (H1, H2,
    A2, A3, A4).  The lock only keeps E2 from "widerlegt", so a Nein it prevented rests on E2, and
    the gap of those worlds is real (in A3 in two of the three seeds; in A2 only a Nein through
    Kapazität is right): there it gives back wrong Neins, "falschen Nein" (the text of Table 8: "In
    den Welten H, A2, A3 und A4 wäre das Nein falsch").  Without any 3-seed experiment (``counts``
    empty, e.g. a file of 5-seed rows) it says so instead of ending in ": .", as it did before."""
    def part(worlds: list[str], what: str) -> str:
        x, y = sum(counts[w][0] for w in worlds), sum(counts[w][1] for w in worlds)
        each = ", ".join(f"{w} {counts[w][0]} von {counts[w][1]}" for w in worlds if counts[w][1])
        return f"{x} der {y} verhinderten {what} zurück ({each})" if y else "verhinderte die Sperre kein Nein"
    out = "Sperre nur bei L_m < 0 in jedem Seed (Abschnitt 13, `negative_gap_lock: jeder_seed`): "
    if not counts:
        return out + "keine 3-Seed-Experimente."
    right = [w for w in WORLD_ORDER if w in counts and w in NEIN_RIGHT]
    other = [w for w in WORLD_ORDER if w in counts and w not in NEIN_RIGHT]
    if right:
        out += f"in den Welten, in denen ein Nein richtig ist ({', '.join(right)}), {part(right, 'richtigen Nein')}"
    if other:
        out += (("; in den übrigen Welten" if right else "in den Welten") + f" ({', '.join(other)}) "
                + part(other, "falschen Nein"))
    return out + "."


def t_withdrawn(cells: dict) -> str:
    rows = []
    locks = lock_counts(cells)
    for w in WORLD_ORDER:
        train = train_yes = rstar = n = 0
        per = []
        for t in TAUS:
            for sh in SHARED:
                rs = cells.get((w, t, sh, 3), [])
                if not rs:
                    continue
                a = sum(_lock_prevents_no(r) for r in rs)
                b = sum(r["v"] != "nein" and r["cf"]["train"] == "nein" for r in rs)
                if w in NEIN_RIGHT:
                    per.append(a + b)
                train += b
                train_yes += sum(r["v"] != "ja" and r["cf"]["train"] == "ja" for r in rs)
                rstar += sum(r["v"] != "ja" and r["cf"]["rstar"] == "ja" for r in rs)
                n += len(rs)
        if not n:
            continue
        back, lock = locks[w]
        rows.append([w, n, lock, back, train, (max(per) if per else "–"), train_yes, rstar, pct(rstar, n, 2)])
    out = table(["Welt", "n", "Sperre „L_m < 0 belegt“ verhindert ein Nein",
                 "davon zurück, wenn L_m < 0 in jedem Seed gelten muss", "„nicht austrainiert“ verhindert ein Nein",
                 "höchstens je Zelle (Sperre und nicht austrainiert)", "„nicht austrainiert“ verhindert ein Ja",
                 "unbekanntes r* verhindert ein Ja", "dasselbe in %"], rows, "lrrrrrrrr")
    out += "\n\n" + lock_sentence(locks)
    per_cell = []
    for w in NEIN_RIGHT:
        row, n = [w], set()
        for t in TAUS:
            for sh in SHARED:
                rs = cells.get((w, t, sh, 3), [])
                n.add(len(rs))
                a = sum(r["v"] != "nein" and r["cf"]["lock"] == "nein" for r in rs)
                b = sum(r["v"] != "nein" and r["cf"]["train"] == "nein" for r in rs)
                row.append(f"{a} / {b}" if rs else "–")
        if n != {0}:
            per_cell.append(row[:1] + ["/".join(str(x) for x in sorted(n))] + row[1:])
    out += ("\n\nTabelle 8c: Je Zelle, in den Welten, in denen ein Nein richtig ist: Sperre / nicht austrainiert "
            "(Zahl der Experimente, in denen sie ein richtiges Nein verhindern).\n\n"
            + table(["Welt", "n je Zelle"] + [f"τ {tau_s(t)}, {sh_s(sh)}" for t in TAUS for sh in SHARED],
                    per_cell, "lrrrrrrr"))
    lines = []
    for w in WORLD_ORDER:
        for t in TAUS:
            for sh in SHARED:
                rs = cells.get((w, t, sh, 3), [])
                lk = [r["i"] for r in rs if _lock_prevents_no(r)]
                lk_back = [r["i"] for r in rs if _lock_prevents_no(r) and lock_needs_every_seed(r)]
                tr = [r["i"] for r in rs if r["v"] != "nein" and r["cf"]["train"] == "nein"]
                tr_yes = [r["i"] for r in rs if r["v"] != "ja" and r["cf"]["train"] == "ja"]
                rk = [r["i"] for r in rs if r["v"] != "ja" and r["cf"]["rstar"] == "ja"]
                for what, ids in (("Sperre", lk), ("Sperre, zurück mit „L_m < 0 in jedem Seed“", lk_back),
                                  ("nicht austrainiert", tr), ("nicht austrainiert, Ja", tr_yes),
                                  ("r* unbekannt", rk)):
                    if ids:
                        lines.append(f"- {w}, τ = {tau_s(t)}, gem. Anteil {sh_s(sh)}, {what}: idx "
                                     + ", ".join(str(i) for i in sorted(ids)) + f" (von {len(rs)})")
    return out + "\n\nDie Experimente einzeln:\n\n" + ("\n".join(lines) or "- keine")


def t_negative(cells: dict) -> str:
    """How often "L_m < 0 belegt" holds for some measure where the true gap is 0 or small."""
    rows = []
    for w in ("N1", "N2g0", "A1", "N2g2", "N2g5"):
        for t in TAUS:
            rs = [r for sh in SHARED for r in cells.get((w, t, sh, 3), [])]
            if not rs:
                continue
            row = [w, tau_s(t), len(rs), pci(sum(bool(r["neg"]) for r in rs), len(rs))]
            for su in SU:
                x = [r for r in rs if abs(r["su"] - su) < 1e-9]
                row.append(pct(sum(bool(r["neg"]) for r in x), len(x), 0) + f" % (n {len(x)})")
            rows.append(row)
    return table(["Welt", "τ", "n", "L_m < 0 belegt für ein Maß, % [95 %]", "bei su 0,05", "bei su 0,15", "bei su 0,30"],
                 rows, "llrrrrr")


def t_seeds(cells5: dict) -> str:
    rows = []
    for w in ("H1", "A3", "A4"):
        for sh in SHARED:
            rs = cells5.get((w, 0.05, sh, 5), [])
            n = len(rs)
            if not n:
                continue

            def ja(f):
                return pci(sum(f(r) == "ja" for r in rs), n, 0)

            rows.append([w, sh_s(sh), n, ja(lambda r: r["a"]["3"]["v"]), ja(lambda r: r["a"]["5"]["v"]),
                         ja(lambda r: r["a"]["3st"]["v"]), ja(lambda r: r["a"]["5st"]["v"]),
                         ja(lambda r: r["a"]["3"]["v"] if r["a"]["3"]["v"] != "ne" else r["a"]["5"]["v"]),
                         ja(lambda r: r["a"]["3st"]["v"] if r["a"]["3st"]["v"] != "ne" else r["a"]["5st"]["v"]),
                         sum(a["v"] == "nein" for r in rs for a in r["a"].values())])
    out = table(["Welt", "gem. Anteil", "n", "3 Seeds", "5 Seeds", "3 Seeds, nur VZ+t", "5 Seeds, nur VZ+t",
                 "gestuft", "gestuft, nur VZ+t", "Nein (alle Spalten)"], rows, "llrrrrrrrr")
    pairs = []
    for w in ("H1", "A3", "A4"):
        for sh in SHARED:
            rs = cells5.get((w, 0.05, sh, 5), [])
            if not rs:
                continue
            row = [w, sh_s(sh), len(rs)]
            for a, b in (("3", "5"), ("3st", "5st"), ("3", "3st"), ("5", "5st")):
                lost = sum(r["a"][a]["v"] == "ja" and r["a"][b]["v"] != "ja" for r in rs)
                won = sum(r["a"][a]["v"] != "ja" and r["a"][b]["v"] == "ja" for r in rs)
                row.append(f"−{lost} / +{won} (p {de_p(mcnemar_exact(lost, won))})")
            pairs.append(row)
    out += ("\n\nTabelle 9b: Paarweise in denselben Experimenten. Ja verloren / Ja gewonnen beim Übergang, "
            "exakter McNemar-Test (zweiseitig).\n\n"
            + table(["Welt", "gem. Anteil", "n", "3 → 5 Seeds (Wortlaut)", "3 → 5 Seeds (nur VZ+t)",
                     "Wortlaut → VZ+t (3 Seeds)", "Wortlaut → VZ+t (5 Seeds)"], pairs, "llrrrrr"))
    return out


def t_reasons(cells: dict) -> str:
    rows = []
    for w in ("H1", "H2", "N3", "A2", "A3", "A4"):
        for t in TAUS:
            for sh in SHARED:
                und = [r for r in cells.get((w, t, sh, 3), []) if r["v"] == "ne"]
                if not und:
                    continue
                c = counts(und, key=lambda r: " ".join(r["rs"]))
                top = "; ".join(f"{pct(k, len(und), 0)} % {s}" for s, k in c.most_common(3))
                rows.append([w, tau_s(t), sh_s(sh), len(und), top])
    return table(["Welt", "τ", "gem. Anteil", "ne", "häufigste Gründe (Anteil an ne)"], rows, "lllrl")


def check_decide(cells: dict) -> str:
    rs = [r for (w, t, sh, S), x in cells.items() if S == 3 for r in x]
    bad = [r for r in rs if decide_rows(r) != r["v"]]
    return f"{len(rs) - len(bad)} von {len(rs)} Zeilen; Abweichungen: {len(bad)}"


def build(paths: list[str], step: int = 9) -> str:
    data = load(paths)
    cells_all, info = balanced(data["rows"], step)
    cells = {k: v for k, v in cells_all.items() if k[3] == 3}
    cells5 = {k: v for k, v in cells_all.items() if k[3] == 5}
    dropped = sum(n - nb for n, nb in info.values())
    a4, a4_list = t_a4(cells)
    parts = [
        "# Kennlinie der Regel: Tabellen",
        "",
        "Erzeugt von `tables.py` aus den gespeicherten Zeilen. Prozentwerte mit 95-%-Intervall nach Wilson "
        "in eckigen Klammern. ne = nicht entscheidbar. τ = armeigene Seed-Streuung in % von KL(A1); "
        "gem. Anteil = gemeinsame Seed-Streuung der Arme eines Seeds (0 oder 3 τ). Jede Zelle nutzt "
        + ("die Experimente idx 0 bis N − 1, N ein Vielfaches von 9 (jede Einstellung von sg und su gleich oft). "
           if step == 9 else "alle Experimente idx 0 bis N − 1 (ohne Ausgleich der Einstellungen; nur zur Probe). ")
        + f"Dafür blieben {dropped} Zeilen am Ende von Zellen unbenutzt.",
        "",
        "## Tabelle 0: Läufe und Code",
        "",
        t_runs(data, info),
        "",
        "Nachgerechnete Regel: `verdict.decide` auf den gespeicherten Zuständen gibt das gespeicherte Urteil in "
        + check_decide(cells) + ".",
        "",
        "## Tabelle 1: Alle Urteile",
        "",
        "Falsch ist ein Ja in den Welten N und A, ein Nein in H1, H2, A3 und A4, in A1 ein Nein, das nicht allein "
        "auf E2 ruht.",
        "",
        t_all(cells),
        "",
        "## Tabelle 2: Die Hypothese stimmt (H1)",
        "",
        "Lücke 25 %, Rückgewinn bis 90 %, Kontrolle bis 8 %.",
        "",
        t_h1(cells),
        "",
        "## Tabelle 3: Ja in Welten, in denen eine Bedingung falsch ist",
        "",
        "Alle Zellen einer Welt zusammen.",
        "",
        t_false_yes(cells),
        "",
        "## Tabelle 4: A2 fällt in einem von drei Seeds aus (A3)",
        "",
        "Links die Experimente mit drei Seeds. Rechts eigene Experimente mit fünf Seeds; ihre Seeds 0 bis 2 "
        "enthalten den ausgefallenen Seed. Beide Auswertungen mit dem Seed-Kriterium nach Wortlaut.",
        "",
        t_a3(cells, cells5),
        "",
        "## Tabelle 5: Der Deckel 5 % kostet nichts (A4)",
        "",
        "Ohne die Forderung aus Regel 4 (E1, E2 und E4 auch in „Deckel 5 %“ erfüllt): nachträglich auf "
        "dieselben Experimente angewandt, exakt aus den gespeicherten Zuständen.",
        "",
        a4,
        "",
        "Die Ja-Fälle in A4:",
        "",
        "\n".join(a4_list) or "- keine",
        "",
        "## Tabelle 6: Armeigenes Dokument-Rauschen (H1)",
        "",
        "su = log-Standardabweichung des armeigenen Dokument-Rauschens von KA (KN: 1,5 su). Beide Werte des "
        "gemeinsamen Anteils zusammen.",
        "",
        t_su(cells),
        "",
        "## Tabelle 7: Pfad und Kontrolle bringen gleich viel (N3)",
        "",
        "Richtig ist ein Nein über Kapazität. Die letzten zwei Spalten zählen die Experimente mit M*: "
        "„kann nicht tragen“ heißt R < 0,5 belegt oder d < 0,10 belegt, für jedes Maß in M*.",
        "",
        t_n3(cells),
        "",
        "## Tabelle 8: Was ein richtiges Urteil zurücknimmt",
        "",
        "Gegenprobe im selben Experiment: das Urteil, wenn eine Voraussetzung als gegeben gilt (`run.py`, cf). "
        "Gezählt sind die Experimente, in denen das Urteil kein Nein ist, mit der Voraussetzung aber Nein wäre "
        "(Sperre: E2 widerlegt bis auf „für kein Maß ist L_m < 0 belegt“; nicht austrainiert: A2 gilt als "
        "austrainiert, also gelten die Widerlegungen von E1, E2, E4 und des Teils „Block“ von Unterraum, die nur "
        "daran scheitern, Abschnitt 4), und die, in denen es kein Ja ist, mit der Voraussetzung aber Ja wäre "
        "(nicht austrainiert: seit dem Regelcode von Welle 3b ist mit einem nicht austrainierten A2 auch E3 und "
        "Kapazität nicht erfüllt und r* unbekannt, Abschnitt 4, und die Gegenprobe hebt auch das auf; r*: mit "
        "bekanntem r*, dem kleinsten tragenden Rang, wo ein kleinerer Rang weder auswertbar noch gekürzt ist). "
        "„Davon zurück“: die Experimente der Spalte davor, in denen kein Maß mit „L_m < 0 belegt“ in jedem Seed "
        "L_m < 0 hat (aus den gespeicherten l_m je Seed, die das Vorzeichen von L_m tragen). Dort hebt die "
        "Alternative aus Abschnitt 13 die Sperre der Hauptanalyse auf, und es gilt das Nein der Gegenprobe; die "
        "Varianten stehen dabei, wie sie mit der Vorgabe gerechnet sind. In den Welten H, A2, A3 und A4 wäre das "
        "Nein falsch; die Spalte „höchstens je Zelle“ gilt nur für die Welten, in denen ein Nein richtig ist.",
        "",
        t_withdrawn(cells),
        "",
        "Tabelle 8b: Wie oft „L_m < 0 belegt“ für mindestens ein Maß gilt, wo die wahre Lücke 0 ist (N1, N2g0), "
        "0,01 (A1), 0,02 oder 0,05 (N2g2, N2g5). Beide Werte des gemeinsamen Anteils zusammen. Der Bootstrap zieht "
        "Dokumente; die Seed-Streuung steckt fest im Schätzer und nicht in seinem Fehler, und dieser Test hat "
        "keine Klausel „in jedem Seed“.",
        "",
        t_negative(cells),
        "",
        "## Tabelle 9: Drei oder fünf Seeds, Seed-Kriterium nach Wortlaut oder nur Vorzeichen und t-Test (τ = 5 %)",
        "",
        "Ja % [95 %]. Dieselben Experimente mit fünf Seeds, ausgewertet mit den Seeds 0 bis 2 und mit allen "
        "fünf, je mit dem Seed-Kriterium nach Wortlaut und mit „nur Vorzeichen und gepaarter t-Test“ (VZ+t). "
        "Gestuft: das Urteil mit drei Seeds, wo es ne ist das mit fünf (obere Schranke).",
        "",
        t_seeds(cells5),
        "",
        "## Tabelle 10: Gründe für „nicht entscheidbar“",
        "",
        "Codes: U = unklar, A = nicht auswertbar, F = widerlegt, C5:Bedingung:Zustand = in „Deckel 5 %“ nicht "
        "erfüllt (Regel 4), XP = eine Variante widerspricht einem Ja, XF = einem Nein.",
        "",
        t_reasons(cells),
        "",
    ]
    return "\n".join(parts)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Tables of the Kennlinie from stored rows")
    ap.add_argument("results", nargs="*", default=[os.path.join(HERE, "results")])
    ap.add_argument("--out", default=os.path.join(HERE, "tables.md"))
    ap.add_argument("--all", action="store_true", help="use every contiguous row, not a multiple of 9 (smoke tests)")
    a = ap.parse_args(argv)
    text = build(a.results, 1 if a.all else 9)
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write(text)
    print(f"written {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
