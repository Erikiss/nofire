"""Offline primary-window replay and paired whole-document statistics."""

import json

import numpy as np
import pytest
import torch

from dauerfeuer import anker_temperatur as temp, anker_temperatur_stats as stats, measure
from dauerfeuer.communities_io import Ledger
from dauerfeuer.neurons import FoldedQK, FoldedSide, save_folded
from dauerfeuer.utils import atomic_save_npz, read_json, sha256_file, write_json


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def test_bootstrap_uses_pooled_signed_gaps_and_corrects_the_null():
    x = np.zeros((5, 3, 3, 16, len(stats.FIELDS)))
    # Different seed denominators. Only the pooled ratio is 0.1 after correction.
    for seed, gap in enumerate((.2, .4, .6)):
        x[:, seed, 0, :, :5] = [gap, .1, .12, gap - .22, .08]
    # Make raw contributions nonnegative while preserving each difference.
    x[:, :, :, :, [0, 3]] += .04
    x[:, :, 1, stats.GROUPS["content"], :5] = [.8, .1, .1, .6, 0.]
    x[:, :, 2] = x[:, :, 0]  # A1 - A3 is undefined as a fraction
    result = stats.summarize(x)
    primary = result["base"]["primary"]["pooled"]["contrasts"]
    assert primary["A2"]["shares"]["temperature"]["value"] == pytest.approx(.1)
    assert primary["A2"]["shares"]["reorder"]["lo"] == pytest.approx(.65)
    assert primary["A3"]["shares"]["temperature"] is None
    assert result["base"]["content"]["pooled"]["contrasts"]["A2"]["gap"]["hi"] < 0
    assert result["V20"] == "widerlegt"
    assert result["V21"] == "bestätigt"
    assert stats.summarize(x * 0)["V21"] == "offen"


def test_interval_boundaries_and_change_of_sign():
    def decision(temp_lo, temp_hi, reorder_lo, reorder_hi):
        shares = {name: dict(lo=lo, hi=hi) for name, (lo, hi) in
                  zip(stats.PARTS, [(0, .1), (temp_lo, temp_hi), (reorder_lo, reorder_hi)])}
        return stats.decisions(dict(gap=dict(lo=.1, value=.2), shares=shares))

    assert decision(.5, .6, .3, .4)["V20"] == "offen"
    assert decision(.6, .7, .3, .4) == dict(V20="bestätigt", V21="widerlegt", follow_up=True)
    assert decision(.15, .25, .6, .7)["V21"] == "offen"
    assert decision(.1, .2, .3, .4)["V21"] == "widerlegt"
    assert stats._ratio(np.ones(3), np.array([3., -1., 2.])) is None


def test_key_changes_are_paired_by_document():
    dense = np.array([[[True, False]]])
    a = np.array([[[[True, False]]], [[[False, True]]], [[[True, True]]]])
    b = ~a
    assert stats.key_switches(a, b, dense) == [[0, 0, 0, 2, 1, 1, 2]]


def _fixture(monkeypatch, root):
    """Make a tiny extracted grid, using the normal adapter as an independent KA reference."""
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

    torch.manual_seed(7)
    model = GPTNeoXForCausalLM(GPTNeoXConfig(
        num_hidden_layers=11, hidden_size=128, num_attention_heads=16, vocab_size=30,
        intermediate_size=96, max_position_embeddings=32, attn_implementation="sdpa")).eval().requires_grad_(False)
    cfg = temp.load_config(temp.CONFIG)
    cfg.data.eval_docs, cfg.data.seq_len, cfg.data.eval_offsets = 2, 6, [0]
    cfg.eval.link_min_query_pos = 2
    ids = torch.randint(0, 30, (2, 6))
    adapter = temp.make_adapter(model, cfg.model.layer)
    x = adapter.capture_x(model, ids)
    native = adapter.attend_native(x)["logp"]
    paths = temp.RunPaths.make(root, cfg.name)
    pool = read_json(temp.HEADS)["pool_sha256"]

    def side(static):
        bias = torch.randn(16, 8) if static else None
        return FoldedSide(torch.randn(16, 16, 128) * .04, torch.randn(16, 16),
                          torch.randn(16, 16, 8) * .1, dp_bias=bias)

    for seed in temp.SEEDS:
        for name in temp.ARMS:
            arm = FoldedQK(side(name == "A3"), side(name == "A3"))
            identity = dict(seed=seed, arm=name, config_sha256=temp.config_sha(cfg), experiment=cfg.name)
            weights, npz = paths.weights(seed, name), paths.eval_npz(seed, name)
            save_folded(str(weights), arm, dict(**identity, pool_sha256=json.dumps(pool)))
            ka = measure.pattern_kl64(native, arm.attend(adapter, x)["logp"]).mean(-1)
            rates = np.zeros((1, 16, 16), dtype=np.float32)
            rates.flat[:temp.DENSE_COUNTS[seed][1]] = .2
            atomic_save_npz(npz, kl_attn_doc_head=ka.numpy()[None], rate_k=rates)
            write_json(paths.eval_json(seed, name), dict(**identity, pool_sha256=pool, n_docs=2, seq_len=6,
                       offsets=[0], npz_sha256=sha256_file(npz), weights_sha256=sha256_file(weights)))
    monkeypatch.setattr(temp, "load_config", lambda _: cfg)
    monkeypatch.setattr(temp, "CONFIG_SHA", temp.config_sha(cfg))
    monkeypatch.setattr(temp.entstehung_io, "documents", lambda _: ids.numpy())
    monkeypatch.setattr(temp.entstehung_io, "snapshot", lambda *_: (None, {}))
    monkeypatch.setattr(temp.entstehung_io, "load", lambda *_: model)
    return paths


def test_offline_grid_with_gate_open_first_row_and_restart(monkeypatch, tmp_path):
    grid = tmp_path / "archive"
    paths = _fixture(monkeypatch, grid)
    dest = tmp_path / "explorativ" / "anker"
    dest.mkdir(parents=True)

    def run():
        return temp.run(tmp_path, tmp_path, None, "cpu", Ledger(dest), grid_root=grid,
                        intervention=dict(name="open", neurons=[]))

    row = run()
    assert len(row["grid_check"]) == 9
    assert row["results"]["sinks"]["native"]["shift"]["value"] < 0
    late = row["results"]["sinks_late"]["native"]["base"]["value"]
    assert late < row["results"]["sinks"]["native"]["base"]["value"]
    assert (dest / "temperatur.md").is_file()
    assert len((dest / "anker_keys.tsv").read_text().splitlines()) == 1 + sum(n for _, n in temp.DENSE_COUNTS)
    # Do not recompute completed blocks or silently accept a changed one.
    monkeypatch.setattr(temp, "_document", lambda *_: pytest.fail("block not reused"))
    npz = dest / "temperatur" / "basis_000.npz"
    assert run()["results"] == row["results"]
    npz.write_bytes(b"bad")
    with pytest.raises(ValueError, match="Changed block"):
        run()
    paths.weights(0, "A3").write_bytes(b"bad")
    with pytest.raises(ValueError, match="Wrong grid record"):
        run()


def test_preflight_halts_before_null_draws(monkeypatch, tmp_path):
    paths = _fixture(monkeypatch, tmp_path)
    file = paths.eval_npz(2, "A3")
    with np.load(file) as archive:
        ka = archive["kl_attn_doc_head"]
    ka[0, 0, 0] += 2 * temp.GRID_ATOL  # too small to detect by averaging over heads
    atomic_save_npz(file, kl_attn_doc_head=ka)
    sidecar = paths.eval_json(2, "A3")
    write_json(sidecar, dict(read_json(sidecar), npz_sha256=sha256_file(file)))
    ledger = Ledger(tmp_path)
    with pytest.raises(ValueError, match="Grid KA mismatch for 2/A3"):
        temp.run(tmp_path, tmp_path, None, "cpu", ledger)
    assert not ledger.get("temperatur_abgleich")
    assert not (tmp_path / "temperatur.json").exists()
