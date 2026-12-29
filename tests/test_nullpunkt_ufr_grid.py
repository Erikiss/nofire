"""Offline end-to-end comparison with the original Nullpunkt engine."""

import numpy as np
import pytest
import torch

from conftest import make_tiny_gptneox
from test_nullpunkt import synthetic_run
from dauerfeuer import measure, nullpunkt, nullpunkt_measure, nullpunkt_ufr
from dauerfeuer import nullpunkt_ufr_stats as stats
from dauerfeuer.adapters import make_adapter
from dauerfeuer.communities_io import Ledger
from dauerfeuer.paths import RunPaths
from dauerfeuer.pool import EVAL_DOCS_FILE
from dauerfeuer.utils import read_json, sha256_file


def _loader(calls):
    def load(cfg, device):
        model = make_tiny_gptneox().to(device)
        # A pre-hook also counts passes stopped early to extract the layer input.
        model.register_forward_pre_hook(lambda *_: calls.append(torch.is_grad_enabled()))
        return model
    return load


def test_same_grid_and_forward_passes_with_v8(synthetic_run, monkeypatch):
    out, pool, original = synthetic_run
    dest = out / "explorativ" / "communities" / "nullpunkt_ufr"
    old_calls, new_calls = [], []
    monkeypatch.setattr(nullpunkt, "_model", _loader(old_calls))
    nullpunkt.run(out, pool)
    baseline = read_json(original / "summary.json")
    before = {p: sha256_file(p) for p in out.rglob("*") if p.is_file()}
    read_docs = nullpunkt._documents

    def checked_read(*args):
        book = Ledger(dest)
        assert [e["event"] for e in book.entries] == ["vorhersagen"]
        plan = book.get("vorhersagen")[0]
        assert plan["predictions"]["V8"] == stats.V8
        assert plan["rules"]["V8"] == stats.RULE
        assert plan["n2_recovery"] == stats.N2_RULE
        return read_docs(*args)

    monkeypatch.setattr(nullpunkt, "_documents", checked_read)
    monkeypatch.setattr(nullpunkt, "_model", _loader(new_calls))
    nullpunkt_ufr.run(out, pool)
    assert old_calls and old_calls == new_calls
    assert {p for p in out.rglob("*") if p.is_file()} - before.keys() == {
        dest / name for name in ("bericht.md", "summary.json", "ledger.jsonl")}
    assert all(sha256_file(p) == h for p, h in before.items())

    record = read_json(dest / "summary.json")
    for field in ("checks", "fits", "results"):
        assert record[field] == baseline[field]
    ledger = Ledger(dest)
    assert ledger.get("vorhersagen") == [record["plan"]]
    assert ledger.get("abschluss")[0]["summary_sha256"] == sha256_file(dest / "summary.json")
    assert ledger.get("abschluss")[0]["report_sha256"] == sha256_file(dest / "bericht.md")
    assert "V8" in (dest / "bericht.md").read_text(encoding="utf-8")

    # Independently evaluate native key zero over all documents, including the short last batch.
    cfg = nullpunkt.load_config(nullpunkt.CONFIG)
    ids = torch.from_numpy(np.load(pool / EVAL_DOCS_FILE)[:, :cfg.data.seq_len]).long()
    model = make_tiny_gptneox()
    ad = make_adapter(model, cfg.model.layer)
    native = measure.native_pass(model, ad, ids)
    sink = native["logp"].double().softmax(-1)[:, :, cfg.eval.link_min_query_pos:, 0].mean((0, 2))
    for seed in cfg.seeds:
        grid = nullpunkt.load_seed(RunPaths.make(out, cfg.name), cfg, seed, torch.device("cpu"),
                                  ad.geometry, sha256_file(pool / EVAL_DOCS_FILE))
        observed = record["v8"][str(seed)]["groups"]["all"]["mass"]
        for stage in ("A2", "zero"):
            q, k = [grid.a2.side(s)(native["x"], None if stage == "A2" else ~grid.masks[s]) for s in ("q", "k")]
            prob = ad.attend(native["x"], q, k)["logp"].double().softmax(-1)
            target = prob[:, :, cfg.eval.link_min_query_pos:, 0].mean().item()
            assert observed["sink_" + stage]["value"] == pytest.approx(target)
            assert observed["content_" + stage]["value"] == pytest.approx(1 - target)
    for group, heads in dict(nullpunkt.HEADS, all=list(range(len(sink)))).items():
        summary = record["v8"]["pooled"]["groups"][group]
        assert summary["heads"] == heads
        assert summary["mass"]["sink_native"]["value"] == pytest.approx(sink[heads].mean().item())
        for metric in ("KA", "KN"):
            holdout = baseline["results"]["pooled"]["groups"][group]["holdout"][metric]
            recovery = record["recovery"]["pooled"][group][metric]
            zero = holdout["0"]["damage"]["value"]
            assert recovery["damage"]["zero"]["value"] == pytest.approx(zero)
            for label, arm in (("fit", "fit_" + metric), ("mean", "1")):
                share = recovery["shares"][label]
                if zero > 0:
                    assert share["value"] == pytest.approx(1 - holdout[arm]["damage"]["value"] / zero)
                else:
                    assert share is None  # Ablation can improve the synthetic random student.


def test_ufr_reference_failure_stops_before_fit(synthetic_run, monkeypatch):
    out, pool, _ = synthetic_run
    dest = out / "explorativ" / "communities" / "nullpunkt_ufr"
    monkeypatch.setattr(nullpunkt, "_model", _loader([]))
    nullpunkt.REFERENCE["KA"]["0"][2] += .1
    monkeypatch.setattr(nullpunkt_measure, "fit_even", lambda *a: pytest.fail("premature fit"))
    with pytest.raises(ValueError, match="befund"):
        nullpunkt_ufr.run(out, pool)
    assert list(dest.iterdir()) == [dest / "ledger.jsonl"]
    ledger = Ledger(dest)
    assert ledger.get("abbruch") and not ledger.get("abgleich_bestanden")


def test_changed_prediction_prevents_restart(tmp_path):
    dest = tmp_path / nullpunkt_ufr.DEST
    dest.mkdir(parents=True)
    book = Ledger(dest)
    book.append("vorhersagen", predictions={"V8": stats.V8})
    book.path.write_bytes(book.path.read_bytes().replace(b"V8", b"V9"))
    with pytest.raises(ValueError, match="hash chain"):
        nullpunkt_ufr.run(tmp_path, tmp_path)
