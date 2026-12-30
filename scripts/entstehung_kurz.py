"""Kurzfassung des GPU-Teils: python scripts/entstehung_kurz.py OUT. Liest nur summary.json, braucht kein Projekt."""

import json
from pathlib import Path
import sys

CASES = (("table", "nur das Token selbst (Tabelle)"), ("induction", "ohne Kopierköpfe"), ("previous", "ohne Vorgänger-Köpfe"),
         ("no_zero", "ohne Position 0"), ("zero_self", "nur Position 0 und selbst"), ("self", "nur sich selbst"))


def percent(row):
    if not row or row.get("value") is None:
        return "nicht bestimmbar"
    text = f"{100 * row['value']:5.1f} %"
    return text if row.get("lo") is None else text + f" [{100 * row['lo']:.1f} bis {100 * row['hi']:.1f}]"


def case(ka, name):
    cases = ka["token" if name == "table" else "context"]["cases"]
    return cases[name]["f"] if name in cases else None


def lines(summary):
    final, timing = summary.get("final"), summary.get("timing") or {}
    yield "ENTSTEHUNG DES DAUERFEUERS, Ergebnis der GPU"
    yield f"Fertiges Netz:  V13 {final['V13']}, V14 {final['V14']}" if final else "Fertiges Netz:  noch nicht ausgewertet"
    yield f"Zeitpunkt:      V13 {timing.get('V13')}, V14 {timing.get('V14')} (Grund: {timing.get('reason')})"
    for step, row in sorted(summary["steps"].items(), key=lambda kv: int(kv[0])):
        yield ""
        dense = [sum(s["n_dense"]) for s in row["seeds"]]
        yield f"Schritt {step}: E1 {row['E1']['state']}, dichte Neuronen je Seed {dense} von 4096, {row.get('seconds', 0) / 60:.0f} min"
        yield "  Fremder Anteil am dichten Block (KA)"
        for name, label in CASES:
            values = [case(s["KA"], name) for s in row["seeds"]]
            if any(values):
                yield f"    {label:32s} " + " | ".join(percent(v) for v in values)
        readers = [s["readers"] for s in row["seeds"] if "readers" in s]
        for key, label in (("induction", "Köpfe {} von Schicht 10"), ("other", "übrige Köpfe von Schicht 10")):
            if readers:
                name = label.format(", ".join(map(str, readers[0][key]["heads"])))
                yield f"    Tabelle, nur {name:19s} " + " | ".join(percent(case(r[key]["KA"], "table")) for r in readers)
        yield "  Verschiebung der vier Konten in Prozentpunkten (c kanonisch, p Phantom, z Zwilling, a anderer Text), erster Seed"
        for name, label in (("mean", "auf Mittelwert"), ("median", "auf Median"), ("zero", "entfernt")):
            p = row["seeds"][0]["phantoms"][name]
            c, *rest = (100 * v for v in p["delta_cpza"])
            extra = p["excess_p_plus_z"]
            yield (f"    Dauerfeuer {label:15s} c {c:+.2f}  p {rest[0]:+.3f}  z {rest[1]:+.3f}  a {rest[2]:+.2f}"
                   + (f"  (p und z über ihrem Anteil: {100 * extra:+.3f})" if extra is not None else ""))
    if summary.get("missing"):
        yield f"\nNoch ohne A2: {summary['missing']}"


if __name__ == "__main__":
    path = Path(sys.argv[1]) / "explorativ" / "entstehung" / "summary.json"
    print("\n".join(lines(json.loads(path.read_text(encoding="utf-8")))))
