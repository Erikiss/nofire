"""Offline checks of selection, closing balances and the two-stage protocol."""

from __future__ import annotations

import json

import numpy as np
import pytest

from dauerfeuer import communities as cli, communities_analysis as analysis, semantik
from dauerfeuer.communities_io import Ledger
from dauerfeuer.communities_pythia import Window
from dauerfeuer.communities_selection import choose
from dauerfeuer.communities_stats import (EDGES, Partial, accounts, check_books, history, holm,
                                          variant_rows)
from dauerfeuer.entropie_stats import draws


def sample(seed=1):
    rng = np.random.default_rng(seed)
    shape = (16, 145)
    h, s = rng.normal(size=(2, *shape))
    prior = np.roll(h, 1, axis=1)
    prior[:, 0] = s[:, 0] = np.nan
    native = dict(h=h, prior_h=prior, surprisal=s)
    kinds = {k: rng.random(shape) > .65 for k in
             (*semantik.POST_HOC, "zahl", "abkuerzung", "einzelbuchstabe", "switch", "nicht_ascii")}
    letters = rng.poisson(.1, size=(*shape, 26))
    groups = np.repeat(["one", "two"], 8)
    overlap = np.arange(16) < 2
    x = rng.integers(0, 3, size=shape)
    outcomes = {0: {k: rng.normal(size=shape) + x for k in analysis.OUTCOMES}}
    heads = {0: {k: rng.normal(size=(*shape, 3)) + x[..., None] for k in ("q", "k")}}
    raw = [bytes(ord("a") + i for i in row) for row in x]
    starts = np.tile(np.arange(shape[1]+1), (len(x), 1))
    win = Window(raw, starts, native, kinds, letters, groups, overlap, outcomes, heads, 0,
                 {"manifest": "same"}, dict(overlap=2, seeds={}))
    return win, x


def test_account_totals_match_semantik_and_split_composition():
    win, x = sample()
    y = win.outcomes[0]["gap_alle"]
    base = dict(win.native, signal=x)
    valid = np.isfinite(base["surprisal"])
    w = draws(len(y), 20, 0)
    cells = semantik._cells(*y.shape, EDGES)
    reference = semantik.Fit(y, list(base.values()), cells, valid, w).split(win.labels)
    result = accounts(y, base, base, valid, win.labels, w)
    for name, key in [("obs", "observed"), ("within", "unexplained"), ("comp", "composition")]:
        np.testing.assert_allclose(reference[name], result[key])
    np.testing.assert_allclose(reference["contrib"].T, list(result["within"].values()))
    np.testing.assert_allclose(sum(result["between"].values()) + result["unassigned"],
                               result["composition"])
    np.testing.assert_allclose(sum(result["within"].values()) + result["composition"]
                               + result["unexplained"], result["observed"])


def test_bad_entry_cannot_cancel_in_total():
    y = np.array([[1., -1.]])
    with pytest.raises(ValueError, match="Unbalanced"):
        check_books(y, [np.zeros_like(y)], np.ones_like(y, bool), np.zeros_like(y))


@pytest.mark.parametrize("between", [False, True])
def test_bootstrapped_partial_matches_ols(between):
    win, x = sample()
    valid = np.isfinite(win.native["surprisal"])
    y = win.outcomes[0]["dicht_q"]
    w = draws(len(x), 4, 20)
    score = Partial(valid, win.native, y[..., None], w, between).score(x[..., None])
    cells = semantik._cells(*valid.shape, EDGES)
    for i, row in enumerate(w):
        keep = np.repeat(np.arange(len(x)), np.rint(row * len(x)).astype(int))

        def transform(a):
            return semantik._center(a, cells, valid)[int(between)][keep][valid[keep]]

        cols = [transform(v) for v in win.native.values()]
        if between:
            cols += [transform(cells % 3 == k) for k in range(3)]
        c = np.column_stack(cols)

        def residual(a):
            z = transform(a)
            return z - c @ np.linalg.lstsq(c, z, rcond=None)[0]
        assert score[i, 0, 0] == pytest.approx(np.corrcoef(residual(y), residual(x))[0, 1])


def test_history_is_strict_resets_and_does_not_count_empty_pairs():
    n = np.array([[[2], [3], [2], [0], [0], [0]], [[0], [0], [2], [0], [3], [3]]])
    before, age, repeated, statement = history(n)
    np.testing.assert_array_equal(before[..., 0], [[0, 1, 2, 3, 3, 3], [0, 0, 0, 1, 1, 2]])
    np.testing.assert_array_equal(age[..., 0], [[0, 1, 1, 1, 2, 3], [0, 0, 0, 1, 2, 1]])
    assert np.argwhere(repeated).tolist() == [[0, 2]]
    assert statement.tolist() == [[3], [3]]
    n[:, 4:] = 100
    for a, b in zip(history(n)[:3], (before, age, repeated)):
        np.testing.assert_array_equal(a[:, :4], b[:, :4])


def test_swaps_and_holm():
    group = np.array([0, 0, 1, 1, 1, 2])
    donor, ok = variant_rows(group, 1)
    assert (group[donor] == group).all() and ok.sum() == 5
    assert (donor[ok] != np.flatnonzero(ok)).all()
    np.testing.assert_allclose(holm([.02, .01, np.nan, .35]), [.06, .04, np.nan, .7])


def test_emergence_uses_paired_draws_and_linear_reference():
    r = np.array([-.6, -.4, -.5, -.7])
    result = analysis.compare(r, r / 2, -r, np.c_[r / 3, r], np.c_[r / 2, r / 4])
    assert result["advantage"]["value"] == pytest.approx(.3)
    assert result["nonlinear"]["value"] == 0
    assert result["matched"]["advantage"]["value"] == pytest.approx(.2)
    assert result["curveball"]["tail"] == pytest.approx(1/3)


def test_only_select_on_zero():
    with pytest.raises(ValueError, match="offset 0"):
        choose(None, None, None, 1024)


def test_bad_bridge_aborts():
    win, _ = sample()
    exact = np.ones_like(win.native["h"], bool)
    with pytest.raises(ValueError, match="bridge check"):
        analysis.check_bridge(win, dict(identical=exact, exact=exact, h=-win.native["h"]),
                              draws(len(exact), 20, 0))


def test_hash_chain_includes_last_row(tmp_path):
    ledger = Ledger(tmp_path)
    ledger.append("a", x=1)
    first = ledger.head
    ledger.append("b", x=2)
    assert Ledger(tmp_path).entries[-1]["previous"] == first
    ledger.path.write_bytes(ledger.path.read_bytes().replace(b'"x":2', b'"x":3'))
    with pytest.raises(ValueError, match="hash chain"):
        Ledger(tmp_path)


@pytest.fixture
def study(tmp_path, monkeypatch):
    """Real orchestration, regressions and reports. Stub only the external inputs and GPU."""
    dest = tmp_path / "explorativ" / "communities"
    offsets = []
    rows = [dict(id=str(i), gamma=g, members=[i * 2, i * 2 + 1])
            for i, g in enumerate((256, 64, 1024))]
    monkeypatch.setattr(cli, "versions", lambda: {})
    monkeypatch.setattr(cli, "REPS", 160)
    monkeypatch.setattr(cli, "release", lambda path: (rows, {}, {}))
    monkeypatch.setattr(cli, "snapshot", lambda path: (path, {}))
    monkeypatch.setattr(cli.llama, "load_model", lambda p: (None, None))
    monkeypatch.setattr(cli.llama, "known_answer", lambda *args: {"passed": True})

    def load(out, data, offset):
        if offset:
            assert [r["event"] for r in Ledger(dest).entries][-2:] == ["auswahl", "erklaerungen"]
        offsets.append(offset)
        return sample(12 + offset)[0]

    def harvest(win, model, tokenizer, groups, scale):
        x = np.array([list(row) for row in win.raw]) - ord("a")
        top = np.random.default_rng(3).integers(10, 14000, (*x.shape, 1, 5))
        top[..., 0, 0] = np.where(x >= 1, 0, 2)
        top[..., 0, 1] = np.where(x >= 2, 1, 4)
        top[..., 0, 2] = np.where(x == 0, 3, 5)
        exact = np.ones_like(x, bool)
        exact[:, ::7] = False
        h = win.native["h"] + np.random.default_rng(5).normal(size=x.shape) * .1
        s = np.random.default_rng(7).normal(size=x.shape)
        return dict(top=top, h=h, surprisal=s, identical=exact, exact=exact,
                    z=np.repeat(x[..., None], len(groups), -1)), {str(i): [0., 1.] for i in range(6)}

    monkeypatch.setattr(cli, "load_window", load)
    monkeypatch.setattr(cli, "harvest", harvest)

    def run(stage):
        return cli.run(tmp_path, tmp_path, tmp_path, stage)
    return run, dest, offsets


def test_end_to_end_and_frozen_selection(study):
    run, dest, offsets = study
    train = run("auswahl")
    assert offsets == [0]
    assert Ledger(dest).entries[-1]["event"] == "auswahl"
    with pytest.raises(ValueError, match="already frozen"):
        run("auswahl")
    rules = {r["id"]: dict(explanation="Endet mit a.", pattern="a$") for r in train["selected"]}
    (dest / "erklaerungen.json").write_text(json.dumps(rules))
    test = run("pruefung")
    assert offsets == [0, 1024]
    assert train["selection_sha256"] == test["selection_sha256"]
    assert set(test["analysis"]["books"]) == {"256", "64", "1024"}
    assert test["analysis"]["emergence"]
    assert test["selection_sha256"] in (dest / "bericht.md").read_text()
    assert "nicht entscheidbar" in (dest / "bericht.md").read_text().splitlines()[2]
    assert json.loads((dest / "summary.json").read_text())["offset"] == 1024
    assert Ledger(dest).entries[-1]["event"] == "bestaetigung"


@pytest.mark.parametrize("problem", ["missing", "tamper", "chain", "rules"])
def test_abort_before_reading_holdout(study, problem):
    run, dest, offsets = study
    if problem != "missing":
        run("auswahl")
        if problem == "tamper":
            with (dest / "auswahl.json").open("a") as f:
                f.write(" ")
        elif problem == "chain":
            ledger = dest / "ledger.jsonl"
            ledger.write_bytes(ledger.read_bytes().replace(b"eingaben_0", b"eingaben_1"))
        elif problem == "rules":
            (dest / "erklaerungen.json").write_text("{}")
    with pytest.raises(ValueError):
        run("pruefung")
    assert 1024 not in offsets


def test_f7_no_activity_is_not_an_estimate_of_zero():
    win, x = sample()
    valid = np.isfinite(win.native["surprisal"])
    result = analysis.ledger_models(win.outcomes[0]["gap_alle"], valid, win.native, ["A"],
                                    (x > 0)[..., None] / 2, (x > 0)[..., None].astype(int),
                                    win.labels, draws(len(x), 10, 0))
    assert result["changes"]["F1_unexplained"] is not None
    assert result["changes"]["F7_unexplained"] is None
    assert result["changes"]["F7_unassigned"] is None


def test_different_rules_cannot_be_used_on_retry(tmp_path):
    ledger = Ledger(tmp_path)
    rules = {"17": dict(explanation="Earlier line", pattern="a$")}
    ledger.bind_rules(b"first", rules, "fixed")
    ledger.bind_rules(b"first", rules, "fixed")
    assert len(ledger.entries) == 1
    with pytest.raises(ValueError, match="changed"):
        Ledger(tmp_path).bind_rules(b"second", rules, "fixed")


def test_calibration_keeps_training_moments(monkeypatch):
    win, _ = sample()
    groups = [dict(members=[1, 2])]
    delta = 0

    def measure(model, tokenizer, raw, starts, members):
        a = np.column_stack([np.arange(len(raw)) + delta, np.full(len(raw), 12.)])
        return dict(activation=a, h=np.ones(len(raw)))

    monkeypatch.setattr(cli.llama, "measure", measure)
    _, scale = cli.harvest(win, None, None, groups, None)
    delta = 4
    ll, _ = cli.harvest(win, None, None, groups, scale)
    t = np.arange(win.starts.shape[1] - 1)
    np.testing.assert_allclose(ll["z"][0, :, 0], .5 * (t + delta - t.mean()) / t.std(), rtol=1e-6)


def test_release_hash_blocks_wrong_detail(tmp_path, monkeypatch):
    from hashlib import sha256
    from dauerfeuer import communities_io as io

    cid = cli.llama.SETTINGS["kat_community"]
    row = dict(id=cid, gamma=256, total=dict(n_neurons=2))
    index = dict(model="Llama-3.1-8B", stats=dict(gammas=[256, 64, 1024]), communities=[row])
    detail = dict(**row, format="compact-v2", neurons=[dict(layer=0, idx=1), dict(layer=1, idx=2)])
    (tmp_path / "communities").mkdir()
    name = f"communities/{cid}.json"
    manifest = tmp_path / "manifest.tsv"
    lines = ["path\tbytes\tsha256"]
    for path, obj in (("index.json", index), (name, detail)):
        raw = json.dumps(obj).encode()
        (tmp_path / path).write_bytes(raw)
        lines.append(f"{path}\t{len(raw)}\t{sha256(raw).hexdigest()}")
    manifest.write_text("\n".join(lines))
    monkeypatch.setattr(io, "MANIFEST", manifest)
    rows, _, files = io.release(tmp_path)
    assert len(files) == 2 and rows[0]["members"] == [1, 14338]
    (tmp_path / name).write_bytes(raw.replace(b'"idx": 2', b'"idx": 3'))
    with pytest.raises(ValueError, match="checksum"):
        io.release(tmp_path)


def test_missing_support_leaves_no_claim():
    win, x = sample()
    valid = np.zeros_like(x, bool)
    w = draws(len(valid), 10, 0)
    score = Partial(valid, win.native, x[..., None], w).score(x[..., None])
    assert np.isnan(score).all()
    assert accounts(x, win.native, win.native, valid, win.labels, w) is None


def test_singular_within_model_keeps_estimable_composition():
    win, x = sample()
    valid = np.isfinite(win.native["surprisal"])
    w = draws(len(x), 10, 0)
    result = accounts(win.outcomes[0]["gap_alle"], dict(win.native, duplicate=win.native["h"]),
                      win.native, valid, win.labels, w)
    assert np.isnan(result["unexplained"]).all()
    assert np.isfinite(result["unassigned"]).all()
