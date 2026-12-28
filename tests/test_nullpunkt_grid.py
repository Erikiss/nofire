"""Check grid loading, interventions and fits against a tiny CPU decomposition."""

import shutil

import numpy as np
import pytest
import torch

from conftest import make_arm_weights, make_session
from dauerfeuer import decompose, evaluate, measure, nullpunkt_measure as nm, train
from dauerfeuer.neurons import FoldedQK, FoldedSide, load_folded, save_folded
from dauerfeuer.nullpunkt_grid import load_seed
from dauerfeuer.paths import RunPaths
from dauerfeuer.utils import read_json, sha256_file, write_json


@pytest.fixture(scope="module")
def grid_session(tmp_path_factory):
    sess = make_session(tmp_path_factory.mktemp("grid"))
    sess.pool.save(sess.pool_dir)
    identity = train._metadata_identity(train._identity(sess))
    for arm in ("A2", "A3"):
        folded = make_arm_weights(sess, 0, sess.cfg.arm(arm), save=False)
        if arm == "A2":
            folded.q.b[:, 0] += 5
            folded.k.b[:, 0] += 5
        save_folded(str(sess.paths.weights(0, arm)), folded, dict(identity, seed="0", arm=arm))
    evaluate.evaluate_arm(sess, 0, "A2")
    decompose.decompose_arm(sess, 0, "A2")
    return sess


@pytest.fixture()
def inputs(grid_session, tmp_path):
    sess = grid_session
    paths = RunPaths.make(tmp_path, sess.cfg.name)
    # Only these four files are available to the loader.
    for folder in ("arms", "decompose"):
        shutil.copytree(sess.paths.seed_dir(0) / folder, paths.seed_dir(0) / folder)
    return dict(paths=paths, cfg=sess.cfg, seed=0, device=sess.device, geometry=sess.adapter.geometry,
                digest=sess.pool.manifest["content_sha256"]["eval_docs"])


def test_primary_mask_stream_mean_and_native_kl(grid_session, inputs):
    sess = grid_session
    paths = inputs["paths"]
    before = {p: sha256_file(p) for p in paths.root.rglob("*") if p.is_file()}
    grid = load_seed(**inputs)
    assert before == {p: sha256_file(p) for p in paths.root.rglob("*") if p.is_file()}
    assert sorted(before.values()) == sorted(grid.hashes.values())
    assert grid.a3.q.dp_bias is not None and grid.a3.k.dp_bias is not None
    x = sess.adapter.capture_x(sess.model, sess.pool.stream_val_ids())
    with np.load(sess.paths.eval_npz(0, "A2")) as ref:
        for side in ("q", "k"):
            dense = torch.from_numpy(ref[f"rate_{side}"][0]).double() >= sess.cfg.eval.dense_primary
            assert dense.any() and torch.equal(grid.masks[side], dense)
            mean = grid.a2.side(side)(x, dense).mean((0, 1))
            torch.testing.assert_close(grid.means[side], mean)
    with np.load(paths.decompose_npz(0, "A2")) as ref:
        for i, stage in enumerate(("intact", "none", "mean")):
            np.testing.assert_allclose(grid.ka[i].mean(-1), ref[f"kl_attn_tok_{stage}"].mean(1), rtol=1e-6)
            np.testing.assert_allclose(grid.kn[i], ref[f"kl_next_tok_{stage}"].mean(1), rtol=1e-6)


@pytest.mark.parametrize("field", ["weights_sha256", "npz_sha256", "config_sha256", "pool_sha256"])
def test_mismatched_grid_aborts(inputs, field):
    file = inputs["paths"].decompose_json(0, "A2")
    record = read_json(file)
    record[field] = {"eval_docs": "wrong"} if field == "pool_sha256" else "wrong"
    write_json(file, record)
    with pytest.raises(ValueError, match="mismatch|inconsistent"):
        load_seed(**inputs)


def test_a3_from_different_pilot_aborts(inputs):
    file = str(inputs["paths"].weights(0, "A3"))
    a3, meta = load_folded(file)
    save_folded(file, a3, dict(meta, settings_sha256="different"))
    with pytest.raises(ValueError, match="weight metadata"):
        load_seed(**inputs)


def test_reproduce_original_decomposition(grid_session, inputs):
    sess, grid = grid_session, load_seed(**inputs)
    ids = sess.pool.eval_windows(0)
    check, kn = nm.reproduce(sess.model, sess.adapter, ids, grid, batch=2)
    for metric, ref in (("KA", grid.ka), ("KN", grid.kn)):
        assert check[metric]["max_error"] < 1e-5
        for i, stage in ((1, "0"), (2, "1")):
            assert check[metric]["damage"][stage] == pytest.approx((ref[i] - ref[0]).mean(), abs=1e-6)
    with np.load(sess.paths.decompose_npz(0, "A2")) as ref:
        for key, stage in (("A2", "intact"), ("0", "none"), ("1", "mean")):
            np.testing.assert_allclose(kn[key], ref[f"kl_next_tok_{stage}"], atol=1e-6)


@pytest.mark.parametrize("metric", ["KA", "KN"])
def test_reproduction_aborts_on_one_corrupt_document(grid_session, inputs, metric):
    sess, grid = grid_session, load_seed(**inputs)
    if metric == "KA":
        grid.ka[1, -1, 0] += 2 * nm.GRID_ATOL
    else:
        grid.kn[2, -1] += 2 * nm.GRID_ATOL
    with pytest.raises(ValueError, match=f"{metric} mismatch"):
        nm.reproduce(sess.model, sess.adapter, sess.pool.eval_windows(0), grid, batch=2)


def test_both_fits_use_even_rows_only_and_leave_weights_frozen(grid_session, inputs, monkeypatch):
    monkeypatch.setitem(nm.FIT, "epochs", 1)
    sess, grid = grid_session, load_seed(**inputs)
    ids = sess.pool.eval_windows(0)
    original = [*sess.model.parameters(), *grid.a2.state().values(), *grid.means.values()]
    before = [t.clone() for t in original]
    fits, report = nm.fit_even(sess.model, sess.adapter, ids, grid.a2, grid.masks, grid.means)
    # An embedding lookup on even one held-out token would now fail.
    ids[1::2] = sess.model.config.vocab_size
    repeated, other = nm.fit_even(sess.model, sess.adapter, ids, grid.a2, grid.masks, grid.means)
    assert report == other and set(report) == {"KA", "KN"}
    for metric, details in report.items():
        scores = details["training_kl"]
        assert scores["fit"] != scores["1"]
        assert scores[details["selected"]] == min(scores.values())
        for side in ("q", "k"):
            assert torch.equal(fits[f"fit_{metric}"][side], repeated[f"fit_{metric}"][side])
    assert not sess.model.training
    for old, new in zip(before, original):
        assert not new.requires_grad and new.grad is None and torch.equal(old, new)


def test_fit_does_not_chase_unrotated_key_roundoff(grid_session, inputs, monkeypatch):
    monkeypatch.setitem(nm.FIT, "epochs", 1)
    sess, grid = grid_session, load_seed(**inputs)
    rotated = sess.adapter.geometry.rotary_dims
    seen = []
    objective = nm._objective

    def observe(model, ad, block, a2, masks, constants, metric):
        if torch.is_grad_enabled():
            assert torch.equal(constants["k"][:, rotated:], grid.means["k"][:, rotated:])
            seen.append(metric)
        return objective(model, ad, block, a2, masks, constants, metric)

    monkeypatch.setattr(nm, "_objective", observe)
    nm.fit_even(sess.model, sess.adapter, sess.pool.eval_windows(0), grid.a2, grid.masks, grid.means)
    assert seen.count("KA") == seen.count("KN") == 2


def test_both_optimizers_recover_a_planted_shift(grid_session):
    """Encode native projections as paired ReLUs and hold out a known raw bias."""
    model, ad = grid_session.model, grid_session.adapter
    arms, masks, means = {}, {}, {}
    for side in nm.SIDES:
        weight, bias = getattr(ad, "W" + side), getattr(ad, "b" + side)
        heads, width, _ = weight.shape
        identity = torch.eye(width).expand(heads, -1, -1)
        enc = torch.cat([weight, -weight, torch.zeros_like(weight[:, :1])], dim=1)
        dec = torch.cat([identity, -identity, bias[:, None]], dim=1)
        b = torch.zeros(heads, 2 * width + 1)
        b[:, -1] = 1
        arms[side] = FoldedSide(enc, b, dec)
        masks[side] = b.bool()
        means[side] = bias * 1.5  # intentionally misspecified starting point
    a2 = FoldedQK(**arms)
    ids = grid_session.pool.stream_val_ids().repeat(4, 1)
    _, report = nm.fit_even(model, ad, ids, a2, masks, means)
    for target in ("KA", "KN"):
        scores = report[target]["training_kl"]
        assert scores["fit"] < min(scores["0"], scores["1"])


def test_baseline_selected_on_training_is_exactly_tied_on_holdout(grid_session, inputs):
    sess, grid = grid_session, load_seed(**inputs)
    ids = sess.pool.eval_windows(0)
    _, baseline = nm.reproduce(sess.model, sess.adapter, ids, grid, batch=2)
    fits = {"fit_KA": nm._scaled(grid.means, "0"), "fit_KN": grid.means}
    rows = nm.measure_seed(sess.model, sess.adapter, ids, grid, ["mixed", "content", "positional", "mixed"],
                           fits, baseline, batch=2)
    for data in rows.values():
        for metric in ("KA", "KN"):
            for fit, stage in (("fit_KA", "0"), ("fit_KN", "1")):
                np.testing.assert_array_equal(data[metric][fit], data[metric][stage][1::2].mean(1))


@torch.no_grad()
def test_head_classes_against_raw_qk_interventions(grid_session, inputs):
    sess, grid = grid_session, load_seed(**inputs)
    model, ad, ids = sess.model, sess.adapter, sess.pool.eval_windows(0)
    classes = ["mixed", "content", "positional", "mixed"]
    fits = {stage: {s: factor * mu for s, mu in grid.means.items()}
            for stage, factor in (("fit_KA", .3), ("fit_KN", .6))}
    _, baseline = nm.reproduce(model, ad, ids, grid, batch=2)
    rows = nm.measure_seed(model, ad, ids, grid, classes, fits, baseline, batch=2)
    assert set(rows) == {"all", *classes}
    for stage in ("A2", *nm.SCALE, "fit_KA", "fit_KN", "A3"):
        block = ids[1::2] if stage in (*fits, "A3") else ids
        native = measure.native_pass(model, ad, block)
        x = native["x"]
        for group, data in rows.items():
            # Substitute raw vectors before rotation, leaving the other heads at intact A2.
            selected = [h for h, cls in enumerate(classes) if group == "all" or group == cls]
            raw = {s: grid.a2.side(s)(x) for s in ("q", "k")}
            for side in raw:
                if stage == "A2":
                    continue
                if stage == "A3":
                    other = grid.a3.side(side)(x)
                else:
                    value = fits[stage][side] if stage in fits else float(stage) * grid.means[side]
                    other = grid.a2.side(side)(x, ~grid.masks[side]) + value
                raw[side][:, :, selected] = other[:, :, selected]
            att = ad.attend(x, raw["q"], raw["k"])
            ka = measure.pattern_kl64(native["logp"], att["logp"])[:, selected].mean(1)
            with ad.replaced(lambda _: att["out"]):
                logits = model(input_ids=block, use_cache=False).logits
            kn = measure.kl_from_logits(native["logits"], logits)
            for metric, values in (("KA", ka), ("KN", kn)):
                expected = values if stage in ("A2", "0", "1") else values.mean(1)
                np.testing.assert_allclose(data[metric][stage], expected.numpy(), atol=1e-6)
