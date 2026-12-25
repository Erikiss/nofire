"""The decision rule: three outcomes from tri-state checks.

The rule itself is fixed in ``docs/praeregistrierung.md``; this module is its literal
implementation and nothing else (how each state is computed lives in ``endpoints.py``).

    chain        the measuring chain: must hold completely, otherwise nothing is decided
    conditions   the claims of the hypothesis; "ja" needs all of them
    robustness   the same core claims under other thresholds / windows / starting points:
                 a confident contradiction makes any verdict undecidable
"""

from __future__ import annotations

from .stats import FAIL, NA, PASS, UNCLEAR

JA, NEIN, UNDECIDED = "ja", "nein", "nicht_entscheidbar"

CHAIN = ("self_check", "pool_identity", "known_answer_identity", "known_answer_linear", "noise_floor",
         "cap_holds", "budget_parity", "calibration")
CONDITIONS = ("dauerfeuer", "gap", "few_components", "recovery", "beats_capacity", "same_subspace")
ROBUSTNESS = ("thresholds", "windows", "path_dependence")

LABELS = {
    "self_check": "Adapter reproduziert das native Modell",
    "pool_identity": "alle Ergebnisse stammen von denselben Tokens und derselben Konfiguration",
    "known_answer_identity": "bekannte Antwort: exakte Identität ergibt KL null",
    "known_answer_linear": "bekannte Antwort: lineare Neuanpassung erreicht KL nahe null",
    "noise_floor": "Rauschboden liegt weit unter den Effekten",
    "cap_holds": "der Deckel hält in Arm 1",
    "budget_parity": "Arm 2 hat pro Token so viele aktive Neuronen wie Arm 1",
    "calibration": "Kalibrierung an Qwen3-1.7B liegt in der Größenordnung von Tabelle 7",
    "dauerfeuer": "in Arm 2 entsteht Dauerfeuer",
    "gap": "der Deckel kostet Treue (Lücke zwischen Arm 1 und Arm 2)",
    "few_components": "wenige Komponenten ersetzen das Dauerfeuer",
    "recovery": "ein dichter Pfad von kleinem Rang holt den Großteil der Lücke zurück",
    "beats_capacity": "der dichte Pfad schlägt die Kapazitätskontrolle",
    "same_subspace": "die Seeds finden denselben Unterraum",
    "thresholds": "Kernaussagen halten bei Deckel 5 % und bei „dicht“ ab 10 %",
    "windows": "Kernaussagen halten bei verschobenen Fenstern",
    "path_dependence": "Kernaussagen hängen nicht vom Startpunkt des Budget-Arms ab",
}


def decide(chain: dict[str, str], conditions: dict[str, str], robustness: dict[str, str]) -> dict:
    """Map check states to the verdict.

    1. Any chain check that is not ``pass`` (failed, unclear or not run) -> not decidable.
    2. Otherwise any condition that fails with confidence -> "nein" (conditions downstream of
       a failed one are ``na`` and do not matter), unless a robustness check contradicts it.
    3. Otherwise all conditions pass -> "ja", unless a robustness check contradicts it.
    4. Otherwise (something is unclear, nothing fails) -> not decidable.
    """
    for group, keys, given in (("chain", CHAIN, chain), ("conditions", CONDITIONS, conditions),
                               ("robustness", ROBUSTNESS, robustness)):
        unknown = set(given) - set(keys)
        missing = set(keys) - set(given)
        if unknown or missing:
            raise ValueError(f"{group}: unknown {sorted(unknown)}, missing {sorted(missing)}")
        bad = {k: v for k, v in given.items() if v not in (PASS, FAIL, UNCLEAR, NA)}
        if bad:
            raise ValueError(f"{group}: not a state: {bad}")

    broken = [k for k in CHAIN if chain[k] != PASS]
    contradicted = [k for k in ROBUSTNESS if robustness[k] == FAIL]
    failed = [k for k in CONDITIONS if conditions[k] == FAIL]
    open_ = [k for k in CONDITIONS if conditions[k] in (UNCLEAR, NA)]
    caveats = [k for k in ROBUSTNESS if robustness[k] in (UNCLEAR, NA)]

    if broken:
        verdict, reasons = UNDECIDED, [f"Messkette: {LABELS[k]} [{chain[k]}]" for k in broken]
    elif failed:
        if contradicted:
            verdict = UNDECIDED
            reasons = [f"widerlegt: {LABELS[k]}" for k in failed] + \
                      [f"aber nicht robust: {LABELS[k]}" for k in contradicted]
        else:
            verdict, reasons = NEIN, [f"widerlegt: {LABELS[k]}" for k in failed]
    elif not open_:
        if contradicted:
            verdict, reasons = UNDECIDED, [f"nicht robust: {LABELS[k]}" for k in contradicted]
        else:
            verdict, reasons = JA, [f"erfüllt: {LABELS[k]}" for k in CONDITIONS]
    else:
        verdict, reasons = UNDECIDED, [f"offen: {LABELS[k]} [{conditions[k]}]" for k in open_]
    return {"verdict": verdict, "reasons": reasons,
            "caveats": [f"nicht geprüft oder unklar: {LABELS[k]} [{robustness[k]}]" for k in caveats],
            "chain": dict(chain), "conditions": dict(conditions), "robustness": dict(robustness)}
