"""No network or pretrained weights needed."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from dauerfeuer import characterize as ch
from dauerfeuer import laesion_scaling as run
from dauerfeuer import laesion_scaling_stats as stats
from dauerfeuer.communities_io import Ledger
from dauerfeuer.utils import read_json, sha256_file, write_json
from conftest import make_tiny_gptneox


def test_reference_and_geometry():
    assert [stats.relative_layer(n) for n in [6, 12, 24, 16, 24]] == [2, 5, 10, 7, 10]
    reference = read_json(run.HEADS)
    row = reference["table"]["10"]
    result = dict(heads={k: np.asarray(row[k]) for k in ("attn_sink", "r2_dist", "r2_pos")},
                  head_classes=reference["choice"]["head_classes"], layer=10)
    assert max(stats.check_reference(result, reference).values()) == 0
    result["heads"]["attn_sink"][0] += .01
    with pytest.raises(ValueError, match="reproduce"):
        stats.check_reference(result, reference)


def test_sink_is_separate_and_even_length_median():
    p = torch.tensor([[[1., 0., 0.], [.75, .25, 0.], [.5, .1, .4]]])
    # Lengths 10, 2, 8. The median of tokens after position zero is 5.
    values = torch.tensor([[[6., 8.]], [[0., 2.]], [[8., 0.]]])
    sink, ratio, profile = stats.readouts(p.log(), values, 1)
    assert sink.item() == pytest.approx(.625)
    assert ratio.item() == pytest.approx(2.)
    np.testing.assert_allclose(profile, [[.9, .1]], atol=1e-7)
    logp = p.log()
    logp[0, 1] = torch.tensor([0., -1000., -torch.inf])
    np.testing.assert_allclose(stats.readouts(logp, values, 1)[2], profile)
    with pytest.raises(ValueError, match="norm ratio"):
        stats.readouts(p.log(), values * 0, 1)


def test_power_law_and_mismatched_held_out_shapes():
    # Unit mass at d+1 = 1, 2, 4; N = 1, 4, 16.
    profiles = np.repeat(np.eye(5)[[0, 1, 3], None, :], 2, axis=1)
    sizes = [1, 4, 16]
    ok = stats.collapse(sizes, profiles)
    assert ok["alpha"] == pytest.approx(.5)
    assert ok["after"] < 1e-7 < ok["before"]
    assert ok["verdict"] == "bestätigt"
    profiles[:, 1] = profiles[0, 0]
    mismatch = stats.collapse(sizes, profiles)
    assert mismatch["alpha"] == ok["alpha"]
    assert mismatch["verdict"] == "widerlegt"
    assert stats.collapse(sizes[:2], profiles[:2])["verdict"] == "offen"
    assert stats.collapse(sizes, profiles[:, ::-1])["verdict"] == "widerlegt"
    with pytest.raises(ValueError, match="once"):
        stats.collapse([1, 4, 4], profiles)


def test_early_checkpoints_never_count_as_sizes():
    models = {k: dict(parameters=i + 1) for i, k in enumerate(run.MODELS)}
    profiles = {k: {"content": np.eye(10)[[i, i]]} for i, k in enumerate(run.MODELS)}
    fit = run._fit(models, profiles)
    assert fit["content"]["models"] == run.FINAL
    assert fit["content"]["verdict"] == "bestätigt"
    assert fit["mixed"]["verdict"] == "offen"
    del models["1b"]
    assert run._fit(models, profiles)["content"]["verdict"] == "offen"


def test_cpu_command_ledger_and_resume(tmp_path, monkeypatch):
    ids = np.random.default_rng(6).integers(0, 257, (4, 15), dtype=np.int32)
    np.save(tmp_path / run.EVAL_DOCS_FILE, ids)
    reference = tmp_path / "heads.json"
    write_json(reference, dict(min_query_pos=2, char_docs=4, seq_len=12,
                              pool_sha256=dict(eval_docs=sha256_file(tmp_path / run.EVAL_DOCS_FILE))))
    monkeypatch.setattr(run, "HEADS", reference)
    dest = tmp_path / "explorativ" / "communities" / "nullpunkt_laesion" / "skalierung"

    def fake_model(key, device):
        ledger = Ledger(dest)
        assert [e["event"] for e in ledger.entries] == ["vorhersagen", "start", "eingaben"]
        assert ledger.get("vorhersagen")[0]["rules"] == stats.RULE
        return make_tiny_gptneox(), dict(parameters=42)

    monkeypatch.setattr(run, "_model", fake_model)
    first = run.run(tmp_path, tmp_path, ["70m"], torch.device("cpu"))
    row = first["results"]["70m"]
    assert sum(r["n"] for r in row["classes"].values()) == 4
    assert row["adapter_relative_error"] < ch.ADAPTER_CHECK_RTOL
    assert np.all((row["heads"]["xi"] >= 1) & (row["heads"]["xi"] <= 11))
    assert "70m" in (dest / "bericht.md").read_text(encoding="utf-8")
    run.run(tmp_path, tmp_path, ["70m"], torch.device("cpu"))
    assert len(Ledger(dest).get("messung")) == 1
    (dest / "70m.json").write_text("{}")
    with pytest.raises(ValueError, match="Changed V7"):
        run.run(tmp_path, tmp_path, ["70m"], torch.device("cpu"))
    np.save(tmp_path / run.EVAL_DOCS_FILE, ids[::-1])
    with pytest.raises(ValueError, match="evaluation pool"):
        run.run(tmp_path, tmp_path, ["70m"], torch.device("cpu"))


def test_plots_use_verified_heldout_curves(tmp_path):
    from dauerfeuer.laesion_scaling_plot import draw, load_snapshot

    ledger = Ledger(tmp_path)
    with pytest.raises(ValueError, match="Finish"):
        load_snapshot(tmp_path)
    models, profiles = {}, {}
    for i, key in enumerate(run.FINAL):
        profiles[key] = {"mixed": np.eye(10)[[i, i+1]]}
        models[key] = dict(parameters=i+1)
        archive = tmp_path / f"{key}.npz"
        np.savez(archive, **profiles[key])
        ledger.append("messung", model=key, curves=sha256_file(archive))
    path = tmp_path / "summary.json"
    write_json(path, dict(results=models, collapse=run._fit(models, profiles)))
    ledger.append("abschluss", summary=sha256_file(path))
    assert load_snapshot(tmp_path)[1]["70m"]["mixed"].argmax() == 1
    draw(tmp_path)
    assert (tmp_path / "reichweite.png").read_bytes().startswith(b"\x89PNG")
    archive.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed distance"):
        draw(tmp_path)
