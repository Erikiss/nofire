"""Offline checks on synthetic tokens, including the publication gate and report."""

import json
from hashlib import sha256

import numpy as np
import pytest
import torch

from conftest import make_arm_weights, make_session, tiny_cfg
from dauerfeuer import data, decompose, evaluate, measure, nullpunkt, train
from dauerfeuer import nullpunkt_measure as nm
from dauerfeuer import nullpunkt_stats as stats
from dauerfeuer.communities_io import Ledger, canonical
from dauerfeuer.neurons import save_folded
from dauerfeuer.paths import RunPaths
from dauerfeuer.utils import read_json, sha256_file, write_json


def test_key_terms_are_nonnegative_and_reproduce_every_query():
    rng = torch.Generator().manual_seed(37)
    scores = torch.randn((2, 5, 11, 11), generator=rng)
    mask = torch.ones(11, 11).triu(1).bool()
    a = scores.masked_fill(mask, -torch.inf)
    b = (20 * scores.flip(-1)).masked_fill(mask, -torch.inf)
    b[1, 0, -1, 0] = -10000  # exp underflows, the log ratio is still finite
    a[0, 0, -1, 0] = -torch.inf  # p=0, q>0
    p, q = (torch.log_softmax(x, -1) for x in (a, b))
    expected = measure.pattern_kl64(p, q)
    terms, low, high = nm.key_terms(p, q)
    assert terms.min() >= 0 and torch.isfinite(terms).all()
    assert not (low & high).any() and not (low | high)[..., mask].any()
    assert terms[..., mask].count_nonzero() == 0 and high[0, 0, -1, 0] and low[1, 0, -1, 0]
    torch.testing.assert_close(terms.sum(-1), expected, atol=1e-11, rtol=0)
    under, over = nm.split_ka(p, q, expected)
    torch.testing.assert_close(under + over, expected, atol=1e-11, rtol=0)
    with pytest.raises(RuntimeError, match="Per-key"):
        nm.split_ka(p, q, expected + 1e-5)


def test_under_and_over_on_known_distribution():
    p, q = torch.tensor([[.75, .25], [.25, .75]], dtype=torch.float64)
    terms, low, high = nm.key_terms(p.log(), q.log())
    np.testing.assert_allclose(terms, [.75 * np.log(3) - .5, .5 - .25 * np.log(3)])
    assert low.tolist() == [True, False] and high.tolist() == [False, True]


def test_befund_rounding_ka_by_seed_and_kn_pooled():
    checks = {str(i): {"KA": {"damage": {k: v[i] for k, v in nullpunkt.REFERENCE["KA"].items()}},
                       "KN": {"damage": {"0": .21 + i * .005, "1": .09 + i * .01}}} for i in range(3)}
    nullpunkt.check_reference(checks)
    checks["1"]["KN"]["damage"]["0"] += .003
    with pytest.raises(ValueError, match="KN"):
        nullpunkt.check_reference(checks)
    checks["1"]["KN"]["damage"]["0"] -= .003
    checks["0"]["KA"]["damage"]["1"] += .006
    checks["1"]["KA"]["damage"]["1"] -= .006
    with pytest.raises(ValueError, match="KA"):
        nullpunkt.check_reference(checks)


def _planted(tail):
    # Six identical windows, exactly one large loss per window in the mean arm.
    intact = np.full((6, 100), .1)
    mean = np.full_like(intact, 1.)
    mean[:, 0] += tail
    values = {"A2": intact, "0": np.full_like(intact, 1.1), "1": mean,
              "0.25": np.full(6, .9), "0.5": np.full(6, .8), "0.75": np.full(6, 1.), "1.5": np.full(6, 2.),
              "A3": np.full(3, .12), "fit_KA": np.full(3, .2), "fit_KN": np.full(3, .25)}
    kn = dict(values, **{"1": mean * .01})
    under = {"A2": np.full(6, .05), "0": np.full(6, .55), "1": np.full(6, .55 + tail / 100)}
    return dict(KA=values, KN=kn, under=under)


def test_prediction_criteria_and_paired_holdout():
    rows = {g: _planted(t) for g, t in zip(nm.GROUPS, (40, 60, 40, 20))}
    rows["all"]["KA"]["0"][::2] = 1.2  # changes N1, must never change N2
    results = stats.analyze({0: rows, 1: rows}, bootstrap_seed=42)
    assert results["pooled"] == results["0"] == results["1"]
    result = results["pooled"]
    assert {v: record["status"] for v, record in result["predictions"]["all"].items()} == {
        v: "bestätigt" for v in ("V1", "V2", "V3", "V4")}
    group = result["groups"]["all"]
    assert group["scale"]["KA"]["0"]["value"] == pytest.approx(1.05)
    comparison = group["holdout"]["KA"]["0"]["minus_fit"]
    assert comparison["value"] == pytest.approx(.9) and comparison["n_boot"] == 2000
    assert comparison["lo"] == pytest.approx(comparison["hi"])
    put = group["put"]["KA"]
    assert put["kl"]["1"]["under_share"]["value"] == pytest.approx(.95 / 1.4)
    assert put["damage"]["1"]["under_share"]["value"] == pytest.approx(.90 / 1.3)
    assert put["damage"]["1"]["tail_share"]["value"] == pytest.approx(40.9 / 130)
    assert put["difference"]["mean"]["value"] == pytest.approx(.25)
    # The six extreme tokens are paired with three odd and three even zero-arm scores.
    assert put["difference"]["paired_tail"]["value"] == pytest.approx((3 * 39.9 + 3 * 39.8) / 600)


def test_invalid_test_kl_is_no_result():
    rows = {g: _planted(5) for g in nm.GROUPS}
    rows["all"]["KN"]["fit_KN"][0] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        stats.analyze({0: rows}, bootstrap_seed=42)


def test_local_model_loader_freezes_original_weights(tmp_path, tiny_neox):
    tiny_neox.save_pretrained(tmp_path)
    cfg = tiny_cfg()
    cfg.model.name = str(tmp_path)
    copy = nullpunkt._model(cfg, "cpu")
    assert not copy.training
    for loaded, source in zip(copy.parameters(), tiny_neox.parameters(), strict=True):
        assert torch.equal(loaded, source) and not loaded.requires_grad and loaded.dtype == torch.float32


def test_crossing_zero_is_open_and_one_clear_violation_refutes():
    assert stats.judge({"x": np.array([0., -1, 1])})["status"] == "offen"
    assert stats.judge({"x": np.zeros(100)})["status"] == "offen"
    assert stats.judge({"x": np.ones(100), "y": -np.ones(100)})["status"] == "widerlegt"


@pytest.fixture()
def synthetic_run(tmp_path, monkeypatch):
    cfg = tiny_cfg(seeds=(0, 1, 2))
    cfg.design.characterization = "test_heads"
    sess = make_session(tmp_path, cfg=cfg)
    sess.pool.manifest["fingerprint"] = data.pool_fingerprint(cfg)
    sess.pool.save(sess.pool_dir)
    folder = RunPaths.make(tmp_path, cfg.design.characterization).characterize_dir
    write_json(folder / "heads.json", dict(model=cfg.model.name, revision=cfg.model.revision,
                                          choice=dict(layer=cfg.model.layer, head_classes=[
                                              "mixed", "positional", "content", "mixed"])))
    ka, kn, dense = [], [], []
    identity = train._metadata_identity(train._identity(sess))
    for seed in cfg.seeds:
        for arm in ("A2", "A3"):
            folded = make_arm_weights(sess, seed, cfg.arm(arm), save=False)
            for side in nm.SIDES:
                folded.side(side).b[:, 0] += 5
            save_folded(str(sess.paths.weights(seed, arm)), folded, dict(identity, seed=seed, arm=arm))
        evaluate.evaluate_arm(sess, seed, "A2")
        decompose.decompose_arm(sess, seed, "A2")
        with np.load(sess.paths.decompose_npz(seed, "A2")) as ref:
            dense.append([int(ref[f"dense_mask_{side}"][0].sum()) for side in nm.SIDES])
            for values, field in ((ka, "kl_attn_doc_head"), (kn, "kl_next_doc")):
                kl = ref[field][0, 0, :3].astype(float)
                values.append((kl[1:] - kl[0]).reshape(2, -1).mean(1))
    monkeypatch.setattr(nullpunkt, "REFERENCE", {
        "KA": dict(zip(("0", "1"), np.array(ka).T.tolist())),
        "KN": dict(zip(("0", "1"), np.mean(kn, axis=0).tolist()))})
    monkeypatch.setattr(nullpunkt, "load_config", lambda _: cfg)
    monkeypatch.setattr(nullpunkt, "CONFIG_SHA", sess.sha)
    monkeypatch.setattr(nullpunkt, "DENSE_COUNTS", dense)
    monkeypatch.setattr(nullpunkt, "HEADS", {"mixed": [0, 3], "positional": [1], "content": [2]})
    monkeypatch.setattr(nullpunkt, "pick_device", lambda: sess.device)
    monkeypatch.setitem(nm.FIT, "epochs", 1)
    dest = tmp_path / "explorativ" / "nullpunkt"

    def fake_model(*args):
        book = Ledger(dest)
        assert book.entries[0]["event"] == "vorhersagen"
        assert set(book.get("vorhersagen")[0]["predictions"]) == set(stats.PREDICTIONS)
        return sess.model

    monkeypatch.setattr(nullpunkt, "_model", fake_model)
    return tmp_path, sess.pool_dir, dest


def test_all_outputs_and_chain(synthetic_run):
    out, pool, dest = synthetic_run
    before = {p: sha256_file(p) for p in out.rglob("*") if p.is_file()}
    nullpunkt.run(out, pool)
    assert {p for p in out.rglob("*") if p.is_file()} - before.keys() == {
        dest / name for name in ("bericht.md", "summary.json", "ledger.jsonl")}
    assert all(sha256_file(p) == h for p, h in before.items())
    ledger = Ledger(dest)
    assert [e["event"] for e in ledger.entries] == [
        "vorhersagen", "eingaben", "messung_abgleich", "abgleich_bestanden", "abschluss"]
    record = read_json(dest / "summary.json")
    report = (dest / "bericht.md").read_text()
    plan = ledger.entries[0]
    assert record["plan"] == plan["data"] and set(record["results"]) == {"0", "1", "2", "pooled"}
    assert record["plan_sha256"] == sha256(canonical(plan)).hexdigest()
    assert record["plan_sha256"] in report and "nicht entscheidbar" in report
    assert all(label in report for label in ("positionell", "gemischt", "inhaltlich", "V4", "N1", "A3"))
    assert ledger.get("abschluss")[0]["summary_sha256"] == sha256_file(dest / "summary.json")
    assert ledger.get("abschluss")[0]["report_sha256"] == sha256_file(dest / "bericht.md")
    lines = ledger.path.read_bytes().splitlines()
    tampered = json.loads(lines[0])
    tampered["data"]["reps"] = 1
    ledger.path.write_bytes(canonical(tampered) + b"\n")
    with pytest.raises(ValueError, match="hash chain"):
        nullpunkt.run(out, pool)


def test_befund_mismatch_stops_before_any_fit(synthetic_run, monkeypatch):
    out, pool, dest = synthetic_run
    nullpunkt.REFERENCE["KA"]["0"][2] += .1
    monkeypatch.setattr(nullpunkt, "fit_even", lambda *a: pytest.fail("premature fit"))
    with pytest.raises(ValueError, match="befund"):
        nullpunkt.run(out, pool)
    assert [p.name for p in dest.iterdir()] == ["ledger.jsonl"]
    ledger = Ledger(dest)
    assert ledger.get("abbruch") and not ledger.get("abgleich_bestanden")
