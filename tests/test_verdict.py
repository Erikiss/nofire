"""The decision rule of docs/praeregistrierung.md, section 7, on planted states."""

from __future__ import annotations

import pytest

from dauerfeuer import verdict
from dauerfeuer.stats import FAIL, NA, PASS, UNCLEAR
from dauerfeuer.verdict import JA, NEIN, UNDECIDED


def chain(**changes):
    return {**{k: PASS for k in verdict.CHAIN}, **changes}


def conditions(**changes):
    return {**{k: PASS for k in verdict.CONDITIONS}, **changes}


def variants(**readings):
    """All variants ran; ``readings``: variant -> {reading label: {condition: state}}."""
    out = {name: {"ran": True, "readings": {"alle": {c: UNCLEAR for c in conds}}}
           for name, conds in verdict.VARIANTS.items()}
    for name, value in readings.items():
        out[name] = {"ran": True, "readings": value}
    return out


CAP5_MET = {"5 %": {c: PASS for c in verdict.VARIANTS["cap5"]}}


def yes_variants(**readings):
    """Like :func:`variants`, with E1, E2 and E4 met in the variant Deckel 5 %, which a Ja needs
    (section 7, rule 4)."""
    return variants(**{"cap5": CAP5_MET, **readings})


def test_all_conditions_met_is_a_yes():
    out = verdict.decide(chain(), conditions(), yes_variants())
    assert out["verdict"] == JA and out["verdict_label"] == "Ja" and not out["contradictions"]
    assert len(out["reasons"]) == len(verdict.CONDITIONS)


def test_a_broken_or_missing_chain_check_decides_nothing():
    for bad in (FAIL, UNCLEAR, NA):
        assert verdict.decide(chain(noise_floor=bad), conditions(), variants())["verdict"] == UNDECIDED
        assert verdict.decide(chain(calibration=bad), conditions(gap=FAIL), variants())["verdict"] == UNDECIDED
    partial = chain()
    del partial["known_answer_linear"]
    out = verdict.decide(partial, conditions(), variants())
    assert out["verdict"] == UNDECIDED and "fehlt" in out["reasons"][0] and out["chain"]["known_answer_linear"] is None


def test_a_variant_that_did_not_run_decides_nothing():
    for name in verdict.VARIANTS:
        v = variants()
        v[name] = {"ran": False, "readings": {}}
        assert verdict.decide(chain(), conditions(), v)["verdict"] == UNDECIDED
        assert verdict.decide(chain(), conditions(gap=FAIL), v)["verdict"] == UNDECIDED
        del v[name]                                             # missing altogether = not run
        out = verdict.decide(chain(), conditions(), v)
        assert out["verdict"] == UNDECIDED and out["variants"][name] == {"ran": False, "readings": {}}
    assert verdict.decide(chain(), conditions(), {})["verdict"] == UNDECIDED


@pytest.mark.parametrize("cond", verdict.CONDITIONS)
def test_one_refuted_condition_is_a_no(cond):
    out = verdict.decide(chain(), conditions(**{cond: FAIL}), variants())
    assert out["verdict"] == NEIN and out["rests_on"] == [cond]


def test_a_no_does_not_need_the_other_conditions():
    rest = {c: NA for c in verdict.CONDITIONS if c != "dauerfeuer"}
    out = verdict.decide(chain(), conditions(dauerfeuer=FAIL, **rest), variants())
    assert out["verdict"] == NEIN


def test_unclear_or_not_evaluable_conditions_decide_nothing():
    for state in (UNCLEAR, NA):
        out = verdict.decide(chain(), conditions(recovery=state), variants())
        assert out["verdict"] == UNDECIDED and "holt den Großteil" in out["reasons"][0]
    # the reproducible gap that fails only the seed criterion: gap unclear, everything downstream not evaluable
    out = verdict.decide(chain(), conditions(gap=UNCLEAR, recovery=NA, beats_capacity=NA, same_subspace=UNCLEAR),
                         variants())
    assert out["verdict"] == UNDECIDED


def test_a_variant_that_contradicts_takes_a_yes_away():
    v = variants(cap5={"5 %": {"dauerfeuer": PASS, "gap": FAIL, "few_components": PASS}})
    out = verdict.decide(chain(), conditions(), v)
    assert out["verdict"] == UNDECIDED and out["contradictions"] == {"gap": ["cap5: 5 %"]}
    v = yes_variants(windows={"ab 512 und ab 1024": {"gap": PASS, "recovery": PASS, "beats_capacity": PASS},
                              "ohne 0 bis 31": {"gap": FAIL}})
    assert verdict.decide(chain(), conditions(), v)["verdict"] == UNDECIDED   # one reading is enough
    v = yes_variants(start={"A2dense": {"dauerfeuer": UNCLEAR, "gap": UNCLEAR}})
    assert verdict.decide(chain(), conditions(), v)["verdict"] == JA          # unclear is no contradiction


def test_the_dense_threshold_can_weaken_a_no_but_never_a_yes():
    thresholds = {"ab 10 %": {"dauerfeuer": PASS, "few_components": FAIL},
                  "ab 50 %": {"dauerfeuer": FAIL, "few_components": PASS}}
    out = verdict.decide(chain(), conditions(), yes_variants(dense_by_threshold=thresholds))
    assert out["verdict"] == JA and set(out["contradictions"]) == {"dauerfeuer", "few_components"}
    # not replaceable at 20 %, replaceable at 50 %: the only reason for the No is contradicted
    out = verdict.decide(chain(), conditions(few_components=FAIL), variants(dense_by_threshold=thresholds))
    assert out["verdict"] == UNDECIDED and out["contradictions"]["few_components"] == ["dense_by_threshold: ab 50 %"]
    # the same definition of dense by other firing rates does count against a Yes
    v = yes_variants(dense_by_window={"Fenster ab 512": {"dauerfeuer": FAIL, "few_components": UNCLEAR}})
    assert verdict.decide(chain(), conditions(), v)["verdict"] == UNDECIDED


@pytest.mark.parametrize("state", [FAIL, UNCLEAR, NA, None])
@pytest.mark.parametrize("cond", verdict.VARIANTS["cap5"])
def test_a_yes_needs_e1_e2_e4_met_with_cap_5_percent(cond, state):
    # 7, rule 4: "Sind alle sechs erfüllt und sind E1, E2 und E4 auch in der Variante Deckel 5 %
    # erfüllt: Ja ...".  6, Varianten: "Für ein Ja genügt bei der Variante Deckel 5 % nicht, dass sie
    # nicht widerspricht: Dort müssen E1, E2 und E4 erfüllt sein".  None: the reading lacks the condition.
    reading = {**CAP5_MET["5 %"], cond: state}
    if state is None:
        del reading[cond]
    out = verdict.decide(chain(), conditions(), yes_variants(cap5={"5 %": reading}))
    label = verdict.STATE_LABELS.get(state, "fehlt")
    assert out["verdict"] == UNDECIDED and out["rests_on"] == []
    assert out["reasons"][0] == f"Deckel 5 %: {verdict.LABELS[cond]} nicht erfüllt [{label}]"
    if state == FAIL:      # refuted at 5 % is also a contradiction, reported next to it
        assert out["contradictions"] == {cond: ["cap5: 5 %"]} and len(out["reasons"]) == 2
    else:
        assert out["contradictions"] == {} and len(out["reasons"]) == 1


def test_cap_5_percent_must_be_met_in_every_reading_and_only_for_a_yes():
    # a second reading in which E2 is unclear takes the Ja away
    v = yes_variants(cap5={**CAP5_MET, "zweite": {"dauerfeuer": PASS, "gap": UNCLEAR, "few_components": PASS}})
    out = verdict.decide(chain(), conditions(), v)
    assert out["verdict"] == UNDECIDED
    assert out["reasons"] == ["Deckel 5 %: der Deckel kostet Treue (Lücke zwischen A1 und A2) nicht erfüllt [unklar]"]
    # a variant that ran without readings has nothing met
    v = yes_variants()
    v["cap5"] = {"ran": True, "readings": {}}
    out = verdict.decide(chain(), conditions(), v)
    assert out["verdict"] == UNDECIDED
    assert out["reasons"] == [f"Deckel 5 %: {verdict.LABELS[c]} nicht erfüllt [fehlt]" for c in verdict.VARIANTS["cap5"]]
    # the other variants only must not contradict: unclear there leaves the Ja standing
    assert verdict.decide(chain(), conditions(), yes_variants())["verdict"] == JA
    # 8: "Ein Nein muss sich bei 5 % nicht wiederholen": rule 3 does not look at E1, E2 and E4 at 5 %
    for state in (UNCLEAR, NA):
        v = variants(cap5={"5 %": {c: state for c in verdict.VARIANTS["cap5"]}})
        assert verdict.decide(chain(), conditions(recovery=FAIL), v)["verdict"] == NEIN
    # with a main condition open, the open condition is the reason, as before
    out = verdict.decide(chain(), conditions(recovery=UNCLEAR), variants())
    assert out["reasons"] == [f"unklar: {verdict.LABELS['recovery']}"]


def test_a_no_stands_while_one_refutation_is_uncontradicted():
    v = variants(start={"A2dense": {"dauerfeuer": PASS, "gap": PASS}})
    out = verdict.decide(chain(), conditions(gap=FAIL), v)
    assert out["verdict"] == UNDECIDED and out["rests_on"] == []
    out = verdict.decide(chain(), conditions(gap=FAIL, same_subspace=FAIL), v)
    assert out["verdict"] == NEIN and out["rests_on"] == ["same_subspace"]
    # two refuted conditions, each contradicted by a different variant
    v = variants(dense_by_threshold={"ab 10 %": {"dauerfeuer": PASS, "few_components": UNCLEAR}},
                 windows={"ab 512 und ab 1024": {"gap": PASS, "recovery": NA, "beats_capacity": NA}})
    out = verdict.decide(chain(), conditions(dauerfeuer=FAIL, gap=FAIL), v)
    assert out["verdict"] == UNDECIDED and set(out["contradictions"]) == {"dauerfeuer", "gap"}
    # a variant that agrees with the No changes nothing
    v = variants(cap5={"5 %": {"dauerfeuer": FAIL, "gap": FAIL, "few_components": NA}})
    assert verdict.decide(chain(), conditions(gap=FAIL), v)["verdict"] == NEIN


def test_notes_stand_next_to_the_verdict_without_changing_it():
    out = verdict.decide(chain(), conditions(), yes_variants(), notes=["Kontrolle mit einem Seed."])
    assert out["verdict"] == JA and out["notes"] == ["Kontrolle mit einem Seed."]


def test_inputs_are_checked():
    with pytest.raises(ValueError, match="unknown"):
        verdict.decide(chain(nesting=PASS), conditions(), variants())
    with pytest.raises(ValueError, match="missing"):
        verdict.decide(chain(), {"gap": PASS}, variants())
    with pytest.raises(ValueError, match="not a state"):
        verdict.decide(chain(), conditions(gap="yes"), variants())
    with pytest.raises(ValueError, match="unknown"):
        verdict.decide(chain(), conditions(), {**variants(), "seeds": {"ran": True, "readings": {}}})
    with pytest.raises(ValueError, match="unknown"):          # a variant cannot speak about a condition it does not repeat
        verdict.decide(chain(), conditions(), variants(start={"A2dense": {"same_subspace": FAIL}}))


def test_every_name_has_a_german_label():
    for key in (*verdict.CHAIN, *verdict.CONDITIONS, *verdict.VARIANTS):
        assert verdict.LABELS[key]
    assert set(verdict.NEVER_AGAINST_YES) <= set(verdict.VARIANTS)
    for conds in verdict.VARIANTS.values():
        assert set(conds) <= set(verdict.CONDITIONS)
