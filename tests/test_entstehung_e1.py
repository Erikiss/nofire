"""E1 under primary-only access, including the sparse-link corner case."""

from io import BytesIO
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pytest

from dauerfeuer import entstehung_e1 as e1
from dauerfeuer.config import config_to_dict, load_config
from dauerfeuer.paths import RunPaths
from dauerfeuer.utils import read_json, sha256_file, write_json


def _run(root, *, dense=True, links=0, dc=.25, objective=.9):
    cfg = load_config("configs/pythia410m_checkpoints.yaml")
    cfg.eval.bootstrap_reps = 5000
    cfg.data.eval_docs = n = 16
    paths = RunPaths.make(root, cfg.name)
    write_json(paths.config_json, dict(config=config_to_dict(cfg)))
    for arm in ("A1", "A2"):
        info = dict(seed=0, arm=arm, experiment=cfg.name, config_sha256=e1.collect.config_sha256(cfg))
        write_json(paths.arm_meta(0, arm), dict(info, steps=100, heldout_loss=1 if arm == "A1" else objective))
        w = paths.weights(0, arm)
        w.write_bytes(arm.encode())
        p = paths.eval_npz(0, arm)
        p.parent.mkdir(exist_ok=True)
        rate = np.array([[.20 if dense else .19, .04]])
        data = {"kl_next_tok": np.ones((n, cfg.data.seq_len)), "kl_attn_tok": np.ones((n, cfg.data.seq_len)),
                "rate_q": rate, "rate_k": np.zeros_like(rate)}
        credit = np.tile([dc * links, (1 - dc) * links], (n, 1, 1))
        with ZipFile(p, "w", ZIP_DEFLATED) as z:
            for key, row in data.items():
                # Header lists all offsets. Only the primary payload is physically present.
                content = BytesIO()
                np.save(content, np.repeat(row[None].astype(np.float32), 3, 0))
                z.writestr(key + ".npy", content.getvalue()[:-2 * row.size * 4])
            for key, row in dict(credit_q_doc=credit, credit_k_doc=credit,
                                 n_links_doc_head=np.full((n, 1), links)).items():
                content = BytesIO()
                np.save(content, row)
                z.writestr(key + ".npy", content.getvalue())
        write_json(paths.eval_json(0, arm), dict(
            info, offsets=cfg.data.eval_offsets, n_docs=n, seq_len=cfg.data.seq_len,
            weights_sha256=sha256_file(w), npz_sha256=sha256_file(p),
            rates={s: dict(mean=.1, n_neurons=2, per_head={"n_dense": {"0.2": [int(dense and s == "q")]}})
                   for s in ("q", "k")},
            credit=dict(n_links=n * links, q=dict(n_links_positive_mass=n * links),
                        k=dict(n_links_positive_mass=n * links)),
            fidelity={"0": dict(kl_next=1., kl_attn=1.)}))
    return paths


def _kl(ka=1., kn=1.):
    return {"KA": np.full((1, 16), ka), "KN": np.full((1, 16), kn)}


def test_empty_credit_denominator_still_allows_removal_route(tmp_path):
    paths = _run(tmp_path)
    result = e1.evaluate(paths, [0], _kl(ka=1.4), intact_kl=_kl())
    assert result["state"] == "erfüllt"
    assert result["family_size"] == 52
    assert result["n_dense"] == [[1, 0]]
    assert result["details"]["dauerfeuer"]["by_damage"] == ["KA"]
    assert result["details"]["dauerfeuer"]["by_credit"] == []
    assert result["tests"]["main:DC_q"]["n_boot"] == 0
    assert result["heads"][0]["k"]["dc"] == [None]
    # Small removal damage alone cannot refute E1 if the shares are undefined.
    assert e1.evaluate(paths, [0], _kl())["state"] == "unklar"


@pytest.mark.parametrize("dense,links,dc,objective,state", [
    (True, 4, .25, .9, "erfüllt"),
    (True, 4, .01, .9, "widerlegt"),
    (False, 0, 0, .9, "widerlegt"),
    (False, 0, 0, 1.2, "unklar"),
])
def test_credit_and_refutation_gate(tmp_path, dense, links, dc, objective, state):
    paths = _run(tmp_path, dense=dense, links=links, dc=dc, objective=objective)
    result = e1.evaluate(paths, [0], _kl())
    assert result["state"] == state
    assert result["details"]["training_gap_grows"] is None
    if links:
        assert result["tests"]["main:DC_q"]["value"] == pytest.approx(dc)
        assert result["tests"]["main:DC_k"]["value"] == 0


def test_input_checks_and_missing_masks(tmp_path):
    paths = _run(tmp_path)
    with pytest.raises(ValueError, match="primary KN"):
        e1.evaluate(paths, [0], _kl(), intact_kl=_kl(kn=.8))
    entry = paths.eval_json(0, "A2")
    write_json(entry, dict(read_json(entry), offsets=[512, 0]))
    with pytest.raises(ValueError, match="rates"):
        e1.dense_masks(paths, 0)
    entry.unlink()
    result = e1.evaluate(paths, [0], _kl())
    assert result["state"] == "unklar" and result["n_dense"] is None


def test_training_gap_growth_blocks_refutation(tmp_path):
    paths = _run(tmp_path, dense=False)
    paths.train_dir(0).mkdir()
    for phase, arm in enumerate(("A1", "A2"), 1):
        paths.train_log(0, phase).write_text(
            f'{{"step":70,"arm":"{arm}","loss_pattern":1,"loss_output":0}}\n'
            f'{{"step":95,"arm":"{arm}","loss_pattern":{1 if arm == "A1" else .9},"loss_output":0}}\n')
    result = e1.evaluate(paths, [0], _kl())
    assert result["details"]["training_gap_grows"]
    assert result["state"] == "unklar"


def test_half_gap_veto_in_any_seed():
    # Both DC and both damage ratios are small. One seed still spends more
    # than half of the well-established KA gap, so absence remains open.
    ones = np.ones((3, 16))
    damage = np.array([.01, .01, .07])[:, None]
    cap, budget = dict(KA=1.1 * ones, KN=ones), dict(KA=ones, KN=ones)
    arms = {name: dict(seeds=[0, 1, 2], kl={"primary": kl}, objective=np.ones(3))
            for name, kl in [("A1", cap), ("A2", budget)]}
    stages = {m: np.stack([ones, ones + damage], axis=1) for m in ("KA", "KN")}
    block = dict(n_dense=np.ones((3, 2)), dc_num=np.zeros((3, 2, 16)), dc_den=ones, kl_stage=stages)
    design = dict(cap="A1", budget="A2", path={}, capacity={})
    result = e1._decision(dict(arms=arms, blocks={"A2": {"primary": block}}, design=design),
                          e1.stats.bootstrap_weights(16, 5000, 0))
    assert result["details"]["removal_against_gap"]["M_L"] == ["KA"]
    assert not result["details"]["removal_against_gap"]["below_half_gap"]
    assert result["state"] == "unklar"
