"""Three seeds through the CPU map, ledger, report, resume and intervention code."""
from contextlib import contextmanager
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dauerfeuer import fliessgleichgewicht as run
from dauerfeuer.adapters import make_adapter
from dauerfeuer.communities_io import Ledger
from dauerfeuer.fliessgleichgewicht_teile import compare, signature
from dauerfeuer.neurons import FoldedQK, FoldedSide


def test_ledger_written_before_failed_access(tmp_path, monkeypatch):
    dest = tmp_path / run.DEST

    def refused(*args, **kwargs):
        first, = Ledger(dest).entries
        assert first["event"] == "vorhersagen"
        assert first["data"]["plan"] == run.protocol()
        raise FileNotFoundError("no inputs")

    monkeypatch.setattr(run, "inputs", refused)
    with pytest.raises(FileNotFoundError):
        run.run(tmp_path, phase="cpu")
    ledger = Ledger(dest)
    assert ledger.get("abbruch")[0]["error"] == "FileNotFoundError"
    ledger.path.write_bytes(ledger.path.read_bytes().replace(b"1900", b"1800"))
    with pytest.raises(ValueError, match="hash chain"):
        Ledger(dest)


def test_direction_rule():
    def ci(lo, hi, n=2000):
        return dict(lo=lo, hi=hi, n_boot=n)
    assert run.decision({}) == "offen"
    assert run.decision(dict(first=ci(0, 1))) == "offen"
    assert run.decision(dict(first=ci(.1, 1, 1899))) == "offen"
    assert run.decision(dict(first=ci(.1, 1), missing=None)) == "offen"
    assert run.decision(dict(first=ci(.1, 1), second=ci(.2, 1))) == "bestätigt"
    assert run.decision(dict(first=ci(.1, 1), second=ci(-1, -.1), missing=None)) == "widerlegt"


def test_part_assignment_is_frozen():
    rng = np.random.default_rng(0)
    z = {o: rng.normal(size=(9, 100, 6)) for o in (0, 1024)}
    a = signature(z, [[0, 1, 2], [3, 4, 5]])
    b = signature(z, [[3, 4, 5], [0, 1, 2]])
    w = np.ones((10, 9))
    result = compare(a, b, w)
    assert result["order"] == [1, 0]
    assert result["cosine"][0]["value"] == pytest.approx(1.)
    b[1024] *= -1
    result = compare(a, b, w)
    assert result["order"] == [1, 0]
    assert result["cosine"][0]["value"] == pytest.approx(-1.)


def _fixture(model):
    ad = make_adapter(model, 1)
    rng = np.random.default_rng(8)
    d, t = 10, 48
    ids = {o: rng.integers(0, 257, (d, t)) for o in (0, 1024)}
    x = {o: ad.capture_x(model, torch.from_numpy(a)).numpy() for o, a in ids.items()}
    classes = ["content", "mixed", "mixed", "positional"]

    def side():
        return FoldedSide(W=torch.from_numpy(rng.normal(size=(4, 10, 64)).astype("f")/8),
                          b=torch.zeros(4, 10), dec=torch.from_numpy(rng.normal(size=(4, 10, 16)).astype("f")/3))

    weights = {(s, a): FoldedQK(side(), side()) for s in run.SEEDS for a in run.BUDGET}
    masks = {(s, a, k): np.tile(np.arange(10) < 6, (4, 1)) for s, a in weights for k in run.SIDES}
    conditions = {}
    for o in ids:
        mid = np.indices((d, t))[1] < t//2
        conditions[o] = dict(alle=np.ones_like(mid), wortinneres=mid, ausserhalb=~mid,
                             wiederholung=np.roll(mid, 9, 1), u_hoch=np.roll(mid, 14, 1),
                             leer=np.zeros_like(mid))

    def heads(s, a, k):
        for h in range(4):
            yield h, {o: weights[s, a].side(k).acts(torch.from_numpy(x[o]))[:, :, h].numpy() for o in ids}

    cfg = SimpleNamespace(eval=SimpleNamespace(rrr_ridge=1e-6, block_docs=6, bootstrap_seed=0))
    return SimpleNamespace(cfg=cfg, ids=ids, x=x, model=model, adapter=ad, classes=classes, heads=heads,
                           masks=masks, weights=weights, conditions=conditions, hashes={}, checks={}, reference={})


def test_cpu_then_resume(tmp_path, tiny_neox, monkeypatch):
    data = _fixture(tiny_neox)
    calls = []

    @contextmanager
    def inputs(*args, capture):
        calls.append(capture)
        yield data

    monkeypatch.setattr(run, "inputs", inputs)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    dest = tmp_path / run.DEST
    cpu = run.run(tmp_path, phase="cpu")
    assert cpu["decisions"]["V12"] == "offen" and "effects" not in cpu
    assert len(cpu["predictions"]["V10"]) == 12
    assert cpu["support"]["1024"]["leer"]["pairs"] == 0
    assert cpu["study"]["0"]["A2"]["q"]["replacement"]["correlation"]
    assert cpu["study"]["1"]["A2dense"]["q"]["across"]
    result = run.run(tmp_path, phase="wirkung", batch_effects=5)
    assert calls == [True, False]
    assert result["effects"] and result["predictions"]["V12"]["mean"]
    assert result["plan_sha256"] == cpu["plan_sha256"]
    assert "nicht entscheidbar" in (dest / "bericht.md").read_text()
    assert (dest / "zustandskarte.png").read_bytes().startswith(b"\x89PNG")
    assert json.loads((dest / "summary.json").read_text()) == result
    assert len(Ledger(dest).get("abschluss")) == 2
    (dest / "cpu.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="changed CPU result"):
        run.run(tmp_path, phase="wirkung")


def test_v13_keeps_only_complete_condition_pairs_per_draw():
    from dauerfeuer.fliessgleichgewicht_karte import _v13_correlation
    x = {k: np.full(4, float(k)) for k in range(4)}
    y = {k: a.copy() for k, a in x.items()}
    x[0][1] = x[0][2] = y[1][2] = np.nan
    summary, r = _v13_correlation(x, y, np.ones((4, 1)))
    np.testing.assert_allclose(r, [1, 1, np.nan, 1])
    assert summary["correlation"]["n_boot"] == 2
    assert list(summary["bootstrap_condition_counts"]) == [0, 0, 1, 1, 1]


def test_all_seeds_must_share_the_same_part():
    from dauerfeuer.fliessgleichgewicht_teile import recurrence
    rng = np.random.default_rng(56)
    a = {k: rng.standard_normal((5, 50, 2)) for k in (0, 1024)}
    b = {k: v[..., ::-1] for k, v in a.items()}
    c = {k: v.copy() for k, v in a.items()}
    c[1024][:, :, 0] *= -1
    result = recurrence([a, b, c], np.ones((10, 5)))
    assert result["order_seed1"] == [1, 0] and result["order_seed2"] == [0, 1]
    assert result["weakest"][0]["value"] == pytest.approx(-1)
    assert result["weakest"][1]["value"] == pytest.approx(1)


def test_committed_ledger_matches_pre_data_plan():
    record = Ledger(run.Path(run.__file__).resolve().parents[1] / "checks/fliessgleichgewicht")
    assert record.get("vorhersagen")[-1]["plan"] == run.protocol()
