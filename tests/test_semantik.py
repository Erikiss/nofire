import numpy as np

from dauerfeuer import semantik
from dauerfeuer.entropie_stats import draws, ka_analysis


def _native(rng, docs, length):
    s, p, h = (rng.gamma(2.0, 1.0, (docs, length)) for _ in range(3))
    s[:, 0] = p[:, 0] = np.nan
    return {"surprisal": s, "prior_h": p, "h": h}


def test_base_split_matches_entropy_run():
    """Without categories the split reproduces the entropy run's surprisal trend."""
    rng = np.random.default_rng(0)
    docs, length, edges = 30, 40, (8, 16)
    native = _native(rng, docs, length)
    gap = 0.01 * np.nan_to_num(native["surprisal"])[..., None] + rng.normal(0, 0.02, (docs, length, 3))
    weights = draws(docs, 50, 0)
    ref = ka_analysis(native, gap, None, edges, weights)["surprisal_trend"]["all"]
    valid = np.isfinite(native["surprisal"])
    labels, _ = semantik.tercile_labels(np.where(valid, native["surprisal"], np.nan))
    fit = semantik.Fit(gap.mean(-1), [native["surprisal"], native["prior_h"]],
                       semantik._cells(docs, length, edges), valid, weights)
    split = fit.split(labels)
    assert np.isclose(split["contrib"][0, 0], ref["surprisal"]["value"])
    assert np.isclose(split["contrib"][0, 1], ref["prior_h"]["value"])
    assert np.isclose(split["rest"][0], ref["remainder"]["value"])
    assert np.isclose(split["comp"][0] + split["within"][0], split["rest"][0])


def test_token_kinds_and_full_seed():
    pieces = {0: b"def f():", 1: b"\n", 2: b"    return", 3: b" 42", 4: b";", 5: b"\n", 6: b"sudo",
              7: b" apt-get", 8: b" error", 9: b" \xc3\xa9", 10: b"", 11: b"  "}
    row = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])
    flags, themes, raw, starts = semantik.token_kinds(pieces, row)
    assert flags["code"][:5].all() and not flags["code"][6]
    assert flags["linux"][6:10].all() and flags["fehler"][8]
    assert flags["zahl"][3] and flags["nicht_ascii"][9] and flags["leer"][11] and flags["satzzeichen"][4]
    assert not any(flags[k][10] for k in semantik.TOKEN_KINDS)
    assert themes == {"linux": False, "fehler": False} and starts[-1] == len(raw)
    assert "⟦ error⟧" in semantik._context(raw, starts, 8)

    rng = np.random.default_rng(1)
    docs, length = 24, 12
    native = _native(rng, docs, length)
    kinds = {k: rng.random((docs, length)) < 0.3 for k in semantik.TOKEN_KINDS}
    groups = {"Pile: A": np.arange(docs) < 10, "Thema linux": np.zeros(docs, dtype=bool)}
    out = semantik.analyze_seed(rng.normal(size=(docs, length)), rng.normal(size=(docs, length)),
                                rng.uniform(0, 100, (docs, length)), native, kinds, groups, (4, 8),
                                draws(docs, 20, 0))
    rec = out["outcomes"]["gap_inhalt"]
    assert rec["rest"]["value"] is not None and set(rec["rest_by_model"]) == {
        "basis", "mit_H", "mit_Kategorien", "mit_beidem", "mit_H_vorab", "mit_H_neu", "mit_H_codes"}
    assert out["residual"]["dicht_q"].shape == (docs, length)
    res = dict(offset=0, reps=20, seeds={"0": out, "1": out}, wheel={k: [] for k in ("gap_plus", "gap_minus", "dicht_minus")})
    out.pop("residual")
    assert "## 4. Glücksrad" in semantik.render(res)


def test_post_hoc_kinds():
    pieces = {0: b"Go", 1: b"alk", 2: b"ickers", 3: b" Go", 4: b"alk"}
    flags = semantik.token_kinds(pieces, np.array([0, 1, 2, 3, 4]))[0]
    assert flags["wortinneres"].tolist() == [False, True, True, False, True]
    assert flags["wiederholung"].tolist() == [False, False, False, False, False]
    flags = semantik.token_kinds(pieces, np.array([0, 1, 0, 1]))[0]
    assert flags["wiederholung"].tolist() == [False, False, False, True]


def test_letter_codes():
    pieces = {0: b" primer", 1: b" ATGCGT", 2: b"ACGTTA", 3: b" and", 4: b" MKTAYIAKQ", 5: b"RQISFVKSH",
              6: b" DNA", 7: b" x", 8: b" CHARACTER", 9: b"ISTICS"}
    row = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    flags = semantik.token_kinds(pieces, row)[0]
    assert flags["gencode"].tolist() == [False, True, True] + [False] * 7
    assert flags["aminosaeure"][4:6].all() and not flags["aminosaeure"][1:3].any()
    assert flags["abkuerzung"][6] and not flags["abkuerzung"][7] and flags["einzelbuchstabe"][7]
    letters = semantik.letter_counts(pieces, row[None, :])
    assert letters.shape == (1, 10, 26) and letters[0, 6].sum() == 3 and letters[0, 1, 0] == 1

    rng = np.random.default_rng(2)
    docs, length = 24, 12
    native = _native(rng, docs, length)
    kinds = {k: rng.random((docs, length)) < 0.3 for k in semantik.TOKEN_KINDS}
    out = semantik.analyze_seed(rng.normal(size=(docs, length)), rng.normal(size=(docs, length)),
                                rng.uniform(0, 100, (docs, length)), native, kinds, {}, (4, 8),
                                draws(docs, 20, 0), rng.poisson(1.0, (docs, length, 26)).astype(float))
    rec = out["outcomes"]["dicht_q"]
    assert "mit_H_buchstaben" in rec["rest_by_model"] and len(rec["buchstaben"]) == 26
    out.pop("residual")
    res = dict(offset=1024, reps=20, seeds={"0": out}, wheel={k: [] for k in ("gap_plus", "gap_minus", "dicht_minus")},
               beispiele={"gencode": [dict(subset="PubMed Central", context="x⟦ATG⟧y")]})
    text = semantik.render(res)
    assert "## 5. Buchstaben" in text and "Buchstabentafel" in text and "x⟦ATG⟧y" in text
