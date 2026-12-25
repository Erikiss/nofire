"""The decision rule: three outcomes from tri-state checks.

The rule itself is fixed in ``docs/praeregistrierung.md``, section 7; this module is its literal
implementation and nothing else (how each state is computed lives in ``endpoints.py``).

    chain        the measuring chain: every check must pass, otherwise nothing is decided
    conditions   the six claims of the hypothesis; "ja" needs all of them, "nein" one refutation
    variants     the same conditions under a changed convention (other cap, other windows, other
                 definition of "dense", other starting point).  A variant CONTRADICTS a condition
                 when the condition has the opposite state there (pass against fail).

    1. a chain check that is not ``pass`` or is missing            -> not decidable
    2. a variant that did not run                                   -> not decidable
    3. a refuted condition                                          -> "nein", as long as at least
       one refuted condition is contradicted by no variant; otherwise not decidable
    4. all six conditions pass                                      -> "ja", as long as no variant
       contradicts a condition; otherwise not decidable
    5. anything else                                                -> not decidable
"""

from __future__ import annotations

from .stats import FAIL, NA, PASS, UNCLEAR

JA, NEIN, UNDECIDED = "ja", "nein", "nicht_entscheidbar"

CHAIN = ("adapter", "data", "known_answer_identity", "known_answer_linear", "credit_arithmetic", "scale",
         "noise_floor", "cap_holds", "budget_parity", "completeness", "calibration")
CONDITIONS = ("dauerfeuer", "gap", "few_components", "recovery", "beats_capacity", "same_subspace")

# variant -> the conditions it repeats (section 6, "Varianten")
VARIANTS = {
    "cap5": ("dauerfeuer", "gap", "few_components"),
    "windows": ("gap", "recovery", "beats_capacity"),
    "dense_by_window": ("dauerfeuer", "few_components"),
    "dense_by_threshold": ("dauerfeuer", "few_components"),
    "start": ("dauerfeuer", "gap", "few_components"),
}
# variants that can weaken a "nein" but never a "ja": for a "ja" the source's definition of
# "dense" applies, and 10 % / 50 % only move what counts as dense
NEVER_AGAINST_YES = ("dense_by_threshold",)

LABELS = {
    "adapter": "Adapter reproduziert das native Modell",
    "data": "alle Ergebnisse stammen von denselben Tokens und derselben Konfiguration, kein Auswertungstext im Trainingspool",
    "known_answer_identity": "bekannte Antwort: exakte Identität ergibt KL null",
    "known_answer_linear": "bekannte Antwort: lineare Neuanpassung erreicht KL nahe null",
    "credit_arithmetic": "Credit-Arithmetik: Paarbeiträge summieren sich zum zentrierten Logit",
    "scale": "Skala: A1 ist besser als Mittelwert-Ablation und gleichverteilte Attention",
    "noise_floor": "Rauschboden liegt weit unter den Effekten",
    "cap_holds": "der Deckel hält in A1",
    "budget_parity": "A2 hat pro Token nicht mehr aktive Neuronen als A1",
    "completeness": "A1 und A2 sind in jedem Seed gelaufen",
    "calibration": "Kalibrierung an Qwen3-1.7B liegt in der Größenordnung von Tabelle 7",
    "dauerfeuer": "in A2 entsteht Dauerfeuer",
    "gap": "der Deckel kostet Treue (Lücke zwischen A1 und A2)",
    "few_components": "wenige Komponenten ersetzen das Dauerfeuer",
    "recovery": "ein dichter Pfad holt den Großteil der Lücke zurück",
    "beats_capacity": "der dichte Pfad schlägt seine Kapazitätskontrolle",
    "same_subspace": "die Seeds finden dieselbe Funktion",
    "cap5": "Deckel 5 %",
    "windows": "verschobene Fenster",
    "dense_by_window": "dichte Menge nach den Feuerraten anderer Fenster",
    "dense_by_threshold": "„dicht“ ab 10 % und ab 50 %",
    "start": "Startpunkt des Budget-Arms (A2dense)",
}
STATE_LABELS = {PASS: "erfüllt", FAIL: "widerlegt", UNCLEAR: "unklar", NA: "nicht auswertbar"}
VERDICT_LABELS = {JA: "Ja", NEIN: "Nein", UNDECIDED: "nicht entscheidbar"}
_STATES = (PASS, FAIL, UNCLEAR, NA)


def _check_states(group: str, given: dict[str, str], known) -> None:
    unknown = set(given) - set(known)
    if unknown:
        raise ValueError(f"{group}: unknown keys {sorted(unknown)}")
    bad = {k: v for k, v in given.items() if v not in _STATES}
    if bad:
        raise ValueError(f"{group}: not a state: {bad}")


def contradictions(conditions: dict[str, str], variants: dict[str, dict]) -> dict[str, list[str]]:
    """``condition -> ["variant: reading", ...]`` for every reading of a variant in which a
    condition that passes (fails) in the main analysis fails (passes)."""
    out: dict[str, list[str]] = {}
    opposite = {PASS: FAIL, FAIL: PASS}
    for name in VARIANTS:
        for reading, states in (variants.get(name, {}).get("readings") or {}).items():
            for cond, state in states.items():
                if opposite.get(conditions.get(cond, UNCLEAR)) == state:
                    out.setdefault(cond, []).append(f"{name}: {reading}")
    return out


def decide(chain: dict[str, str], conditions: dict[str, str], variants: dict[str, dict],
           notes: list[str] | None = None) -> dict:
    """Map the states to the verdict.

    ``chain``       check -> state; a missing check counts as not passed
    ``conditions``  condition -> state; all six are required (``na`` = cannot be evaluated because
                    a precondition is missing, which the rule treats like ``unclear``)
    ``variants``    variant -> ``{"ran": bool, "readings": {label: {condition: state}}}``.  A
                    variant has one reading per changed convention (e.g. "ab 10 %", "ab 50 %").
                    A missing variant counts as not run.
    ``notes``       caveats fixed in advance that stand next to the verdict without changing it
    """
    _check_states("chain", chain, CHAIN)
    _check_states("conditions", conditions, CONDITIONS)
    missing = set(CONDITIONS) - set(conditions)
    if missing:
        raise ValueError(f"conditions: missing {sorted(missing)}")
    unknown = set(variants) - set(VARIANTS)
    if unknown:
        raise ValueError(f"variants: unknown keys {sorted(unknown)}")
    for name, entry in variants.items():
        for reading, states in (entry.get("readings") or {}).items():
            _check_states(f"variant {name} ({reading})", states, VARIANTS[name])

    broken = [k for k in CHAIN if chain.get(k) != PASS]
    not_run = [k for k in VARIANTS if not variants.get(k, {}).get("ran")]
    refuted = [k for k in CONDITIONS if conditions[k] == FAIL]
    open_ = [k for k in CONDITIONS if conditions[k] in (UNCLEAR, NA)]
    against = contradictions(conditions, variants)
    against_yes = {c: [r for r in rs if r.split(":")[0] not in NEVER_AGAINST_YES] for c, rs in against.items()}
    against_yes = {c: rs for c, rs in against_yes.items() if rs}
    standing = [k for k in refuted if k not in against]

    if broken:
        verdict = UNDECIDED
        reasons = [f"Messkette: {LABELS[k]} [{STATE_LABELS.get(chain.get(k), 'fehlt')}]" for k in broken]
    elif not_run:
        verdict, reasons = UNDECIDED, [f"Variante nicht gelaufen: {LABELS[k]}" for k in not_run]
    elif refuted:
        reasons = [f"widerlegt: {LABELS[k]}" for k in refuted]
        reasons += [f"dem widerspricht eine Variante ({', '.join(against[k])}): {LABELS[k]}"
                    for k in refuted if k in against]
        verdict = NEIN if standing else UNDECIDED
    elif not open_:
        if against_yes:
            verdict = UNDECIDED
            reasons = [f"eine Variante widerspricht ({', '.join(rs)}): {LABELS[k]}" for k, rs in against_yes.items()]
        else:
            verdict, reasons = JA, [f"erfüllt: {LABELS[k]}" for k in CONDITIONS]
    else:
        verdict, reasons = UNDECIDED, [f"{STATE_LABELS[conditions[k]]}: {LABELS[k]}" for k in open_]
    return {"verdict": verdict, "verdict_label": VERDICT_LABELS[verdict], "reasons": reasons,
            "rests_on": standing if verdict == NEIN else [],
            "contradictions": against, "notes": list(notes or []),
            "chain": {k: chain.get(k) for k in CHAIN}, "conditions": dict(conditions),
            "variants": {k: variants.get(k, {"ran": False, "readings": {}}) for k in VARIANTS}}
