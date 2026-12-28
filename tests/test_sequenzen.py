"""Exploratory CLI smoke test with synthetic compressed sources and a tiny frozen model."""

import json

import numpy as np
import pytest
import torch
import zstandard as zstd

from test_entropie import ByteTokenizer, _archive, _arms
from test_sequenzen_select import _Tokenizer
from dauerfeuer import data, entropie, precision, sequenzen, sequenzen_measure, sequenzen_report
from dauerfeuer.sequenzen_select import Window
from dauerfeuer.utils import atomic_save_npz, read_json, sha256_file, write_json


def test_cli_reads_grid_checks_references_and_suppresses_small_group(tmp_path, monkeypatch):
    sess, pool = _archive(tmp_path)
    cfg = sess.cfg
    cfg.seeds = [0, 1, 2]
    test, val = "test.jsonl.zst", "val.jsonl.zst"
    cfg.data.eval_files, cfg.data.train_files = [test], [val]
    n, m = cfg.data.eval_docs, cfg.data.stream_val_seqs
    # The test manifest excludes n + m records. Eight qualifying test records
    # and two validation records reach the reporting threshold for only one kind.
    texts = [f"excluded.{i}" for i in range(n + m)]
    texts += [(str(i) + "." + "ACGT" * 5).ljust(32, ".") for i in range(8)]
    texts += [(str(i) + "." + "DE" * 10).ljust(32, ".") for i in range(9)]
    extra = [(str(i) + "." + "ACGT" * 5).ljust(32, ".") for i in (8, 9)]
    for name, docs in ((test, texts), (val, extra)):
        raw = "".join(json.dumps({"text": s}) + "\n" for s in docs)
        (tmp_path / name).write_bytes(zstd.ZstdCompressor().compress(raw.encode()))
    monkeypatch.setattr(data, "resolve_file", lambda dataset, filename, revision: tmp_path / filename)
    manifest = sess.pool.manifest
    manifest.update(fingerprint=data.pool_fingerprint(cfg),
                    eval_doc_meta=[dict(file=test, index=i) for i in range(n)],
                    stream_val_doc_meta=[dict(file=test, index=i) for i in range(n, n + m)],
                    counts={"train": {"last_doc": dict(file=val, index=0)}},
                    files={k: dict(sha256=sha256_file(tmp_path / k)) for k in (test, val)})
    write_json(pool / "manifest.json", manifest)
    with precision.measurement_mode():
        _arms(sess)
    monkeypatch.setattr(entropie, "load_model", lambda *args: (sess.model, ByteTokenizer()))
    entropie.run(cfg, tmp_path, pool, device="cpu", reps=5)
    monkeypatch.setattr(sequenzen_measure, "load_model", lambda *args: (sess.model, _Tokenizer()))
    monkeypatch.setattr(sequenzen, "load_config", lambda *args: cfg)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    before = {p: sha256_file(p) for p in tmp_path.rglob("*") if p.is_file()}
    cmd = ["--out", str(tmp_path), "--data-root", str(pool.parent)]
    sequenzen.main(cmd)
    assert {p: sha256_file(p) for p in before} == before
    dest = tmp_path / "explorativ" / "sequenzen"
    result = read_json(dest / "summary.json")
    assert result["check"]["passed"] and result["scan"]["excluded"] == n + m
    assert (result["device"], result["reps"], result["bootstrap_seed"]) == ("cpu", 2000, 0)
    assert result["groups"]["aminosaeure"] == dict(documents=9, paired_documents=9)
    g = result["groups"]["gencode"]
    assert g["documents"] == 10 and g["tokens"] == 200 and g["other_tokens"] == 110
    assert [r["in_train_range"] for r in g["windows"]] == [False] * 8 + [True, False]
    assert set(g["seeds"]) == {"0", "1", "2"}
    for seed, stats in g["seeds"].items():
        assert stats["gap_inhalt"]["heads"] == 1
        assert stats["gap_alle"]["adjusted"]["difference"]["n_boot"] == 2000
        assert stats["dicht_q"]["raw"]["difference"] is not None
    report = (dest / "bericht.md").read_text()
    assert "explorativ" in report and "Δ bereinigt" in report and "| Aminosäurefolgen | 9 | 9 |" in report

    # A bad preflight must not start any Pile download or leave a stale success report.
    file = dest.parent / "entropie" / "offset0" / "native.npz"
    with np.load(file) as a:
        native = dict(a)
    native["h"][0, 0] += 1
    atomic_save_npz(file, **native)
    monkeypatch.setattr(data, "resolve_file", lambda *args: pytest.fail("unexpected Pile access"))
    with pytest.raises(RuntimeError, match="tolerances"):
        sequenzen.main(cmd)
    assert "Abgleich fehlgeschlagen" in (dest / "bericht.md").read_text()
    assert "groups" not in read_json(dest / "summary.json")


def test_combined_windows_are_measured_once_and_unpaired_do_not_count():
    rng = np.random.default_rng(42)
    n, length = 10, 300
    masks = {"gencode": np.arange(length) >= 250, "aminosaeure": np.arange(length) < 201}
    windows = [Window("test", i, 0, np.zeros(length, int), masks, rng.poisson(.2, (length, 20)), False)
               for i in range(n)]
    only = Window("val", 0, 0, np.zeros(length, int), {"gencode": np.ones(length, bool)}, None, False)
    calls = []

    def measure(ids):
        calls.append(ids.shape)
        native = {k: rng.normal(size=ids.shape) for k in ("surprisal", "prior_h", "h")}
        values = {k: rng.uniform(size=(*ids.shape, 1))
                  for k in ("ka_gap", "A2_q", "A2_k", "A2dense_q", "A2dense_k")}
        return native, {0: values}

    result = sequenzen._groups(dict(gencode=windows + [only], aminosaeure=windows), measure, ["content"], [50], 20)
    assert calls == [(n, length)]
    assert result["gencode"]["documents"] == 11 and result["gencode"]["paired_documents"] == 10
    aa = result["aminosaeure"]
    assert aa["tokens"] == 2000 and aa["seeds"]["0"]["dicht_q"]["letters"]["spearman"]["n_boot"] == 20
    lines = []
    sequenzen_report._letters(lines, aa, 2000)
    assert "Spearmans ρ" in "\n".join(lines)
    small = sequenzen._groups(dict(gencode=windows[:9] + [only], aminosaeure=[]), measure, ["content"], [], 20)
    assert len(calls) == 1 and "seeds" not in small["gencode"]
