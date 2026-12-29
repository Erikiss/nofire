"""Exercise the lesion runner on a local three-seed GPT-NeoX grid."""

from hashlib import sha256

import numpy as np
import pytest
import torch

from conftest import make_arm_weights, make_session, tiny_cfg
from dauerfeuer import data, decompose, evaluate, nullpunkt, train
from dauerfeuer import nullpunkt_laesion as lesion
from dauerfeuer import nullpunkt_tasks as tasks
from dauerfeuer.communities_io import Ledger, canonical
from dauerfeuer.neurons import load_folded, save_folded
from dauerfeuer.paths import RunPaths
from dauerfeuer.utils import read_json, sha256_file, write_json


class _Tokenizer:
    eos_token_id = 0
    all_special_ids = []
    added_tokens_decoder = {}

    def convert_ids_to_tokens(self, i):
        return self.decode([i]).replace(" ", "Ġ")

    def decode(self, ids, **kwargs):
        # Distinguish first-word proficiency from free-generation proficiency.
        if not ids:
            return ""
        if len(ids) > 1:
            return " Ich mag "
        return (" the", " day", ",", " of", " time")[ids[0] % 5]


def _battery(model):
    # Query zero attends only to itself, making its top answer invariant to
    # Q/K replacement. Plant perfect screening hits except for base64_copy.
    ids = torch.arange(tasks.N)[:, None]
    top = model(input_ids=ids, use_cache=False).logits[:, 0].argmax(-1).tolist()
    items = {}
    for task in ("copy", "upper", "hex", "base64_copy", "switch", "stay"):
        rows = []
        for i, token in enumerate(top):
            other = (token + 1) % model.config.vocab_size
            target = other if task == "base64_copy" else token
            rows.append(([i], [target], [other] if task in tasks.LANGUAGE_TASKS else []))
        # Score a separate set of prompts where the Q/K maps can matter.
        rows.extend(([i + tasks.N, 1], [2], [3] if task in tasks.LANGUAGE_TASKS else [])
                    for i in range(tasks.N))
        items[task] = rows
    return items


@pytest.fixture
def grid(tmp_path, monkeypatch):
    cfg = tiny_cfg(seeds=(0, 1, 2))
    cfg.eval.batch_docs = tasks.N
    cfg.design.characterization = "test_heads"
    sess = make_session(tmp_path, cfg=cfg)
    sess.pool.manifest["fingerprint"] = data.pool_fingerprint(cfg)
    sess.pool.save(sess.pool_dir)
    folder = RunPaths.make(tmp_path, cfg.design.characterization).characterize_dir
    classes = ["mixed", "positional", "content", "mixed"]
    write_json(folder / "heads.json", dict(model=cfg.model.name, revision=cfg.model.revision,
                                          choice=dict(layer=cfg.model.layer, head_classes=classes)))
    ka, kn, dense = [], [], []
    identity = train._metadata_identity(train._identity(sess))
    for seed in cfg.seeds:
        for name in ("A1", "A2", "A3"):
            arm = make_arm_weights(sess, seed, cfg.arm(name), save=False)
            if name == "A2":
                for side in ("q", "k"):
                    arm.side(side).b[:, 0] += 5
            save_folded(str(sess.paths.weights(seed, name)), arm, dict(identity, seed=seed, arm=name))
        evaluate.evaluate_arm(sess, seed, "A2")
        decompose.decompose_arm(sess, seed, "A2")
        with np.load(sess.paths.decompose_npz(seed, "A2")) as ref:
            dense.append([int(ref[f"dense_mask_{side}"][0].sum()) for side in ("q", "k")])
            for values, field in ((ka, "kl_attn_doc_head"), (kn, "kl_next_doc")):
                kl = ref[field][0, 0, :3].astype(float)
                values.append((kl[1:] - kl[0]).reshape(2, -1).mean(1))

    monkeypatch.setattr(nullpunkt, "REFERENCE", {
        "KA": dict(zip(("0", "1"), np.array(ka).T.tolist())),
        "KN": dict(zip(("0", "1"), np.mean(kn, axis=0).tolist()))})
    monkeypatch.setattr(nullpunkt, "HEADS", {"mixed": [0, 3], "positional": [1], "content": [2]})
    monkeypatch.setattr(nullpunkt, "CONFIG_SHA", sess.sha)
    monkeypatch.setattr(nullpunkt, "DENSE_COUNTS", dense)
    monkeypatch.setattr(nullpunkt, "_model", lambda *_: sess.model)
    monkeypatch.setattr(lesion, "load_config", lambda _: cfg)
    monkeypatch.setattr(lesion, "pick_device", lambda: sess.device)
    items = _battery(sess.model)
    monkeypatch.setattr(tasks, "battery", lambda _: items)
    monkeypatch.setattr(tasks, "TASKS", tuple(items))
    monkeypatch.setattr(lesion, "BATTERY_SHA", tasks.battery_hash(items))
    dest = tmp_path / lesion.DEST

    def tokenizer(_):
        book = Ledger(dest)
        assert book.entries[0]["event"] == "vorhersagen"
        assert set(book.get("vorhersagen")[0]["predictions"]) == {"V5", "V6"}
        return _Tokenizer()

    monkeypatch.setattr(lesion, "_tokenizer", tokenizer)
    return tmp_path, sess, dest


def test_lesion_grid_outputs_and_gates(grid):
    out, sess, dest = grid
    before = {p: sha256_file(p) for p in out.rglob("*") if p.is_file()}
    lesion.run(out, sess.pool_dir)
    assert {p for p in out.rglob("*") if p.is_file()} - before.keys() == {
        dest / name for name in ("bericht.md", "summary.json", "ledger.jsonl", "laesion.png", "koordinaten.npz",
                                 *(f"karte_{s}_{p}.npz" for s in range(3) for p in range(2)))}
    with np.load(dest / "karte_0_1.npz", allow_pickle=False) as data:
        for stage in ("A1", "0", "1", "0.75", "sparse_0"):
            key = data[stage + "_keys"]
            query = data[stage + "_query"]
            np.testing.assert_allclose(key.sum(-1), query.mean(-1), atol=1e-6)
            np.testing.assert_allclose(key[..., 0], data[stage + "_sink"].mean(-1), atol=1e-6)
            assert data[stage + "_kn"].shape == query[:, 0].shape
    assert all(sha256_file(p) == h for p, h in before.items())

    ledger = Ledger(dest)  # re-read and validate every link
    assert [row["event"] for row in ledger.entries] == [
        "vorhersagen", "eingaben", "messung_abgleich", "abgleich_bestanden", "grundleistung", "regelauswahl", "abschluss"]
    summary = read_json(dest / "summary.json")
    assert len(summary["plan"]["symbolic"]["rules"]) == 6
    for name, digest in summary["files"].items():
        assert sha256_file(dest / name) == digest
    selected = ledger.get("regelauswahl")[0]["selected"]
    for k, rules in summary["rules"].items():
        assert set(selected[k]) == {r for r, v in rules.items() if v["even"]}
    plan = ledger.entries[0]
    assert summary["plan"] == plan["data"]
    assert summary["plan_sha256"] == sha256(canonical(plan)).hexdigest()
    assert summary["checks"] == ledger.get("messung_abgleich")[0]["checks"]
    nullpunkt.check_reference(summary["checks"])
    assert summary["inputs"]["grid"]["2"]["A1"] == sha256_file(sess.paths.weights(2, "A1"))
    selection = summary["selection"]
    assert selection["tasks"]["copy"]["hits"] == {k: tasks.N for k in ("native", "A2_0", "A2_1", "A2_2")}
    # Ineligible even with perfect screening vs. eligible but no ability.
    assert not selection["tasks"]["hex"]["keep"] and selection["tasks"]["hex"]["hits"]["native"] == tasks.N
    assert not selection["tasks"]["base64_copy"]["keep"] and not selection["tasks"]["base64_copy"]["hits"]["native"]
    assert selection["free"]["switch"]["keep"] and not selection["free"]["stay"]["keep"]
    assert set(summary["results"]) == {"0", "1", "2", "pooled"}
    for row in summary["results"].values():
        assert set(row["tasks"]) == {"copy", "upper", "switch", "stay"}
        assert set(row["free"]) == {"switch"}
        assert {"A2", "A1", "0", "1", "alpha_1", "dense_0", "sparse_0"} <= row["stages"].keys()
        assert row["stages"]["A2"]["kn"]["value"] == 0
        assert row["stages"]["0"]["comparisons"]["words"]["missing"]  # too few documents

    report = (dest / "bericht.md").read_text()
    assert all(word in report for word in (summary["plan_sha256"], "nicht entscheidbar", "V5", "V6", "gestrichen"))
    assert ledger.get("abschluss")[0]["summary_sha256"] == sha256_file(dest / "summary.json")
    assert ledger.get("abschluss")[0]["report_sha256"] == sha256_file(dest / "bericht.md")


def test_wrong_reference_stops_before_screening(grid, monkeypatch):
    out, sess, dest = grid
    nullpunkt.REFERENCE["KA"]["1"][2] += .1
    monkeypatch.setattr(lesion, "_select", lambda *a: pytest.fail("screening before reference check"))
    with pytest.raises(ValueError, match="befund"):
        lesion.run(out, sess.pool_dir)
    assert [p.name for p in dest.iterdir()] == ["ledger.jsonl"]
    assert [row["event"] for row in Ledger(dest).entries] == [
        "vorhersagen", "eingaben", "messung_abgleich", "abbruch"]


def test_a1_metadata_must_match_same_seed(grid):
    out, sess, dest = grid
    path = str(sess.paths.weights(1, "A1"))
    arm, meta = load_folded(path)
    save_folded(path, arm, dict(meta, seed="0"))
    with pytest.raises(ValueError, match="A1 incompatible"):
        lesion.run(out, sess.pool_dir)
    assert [p.name for p in dest.iterdir()] == ["ledger.jsonl"]
    assert [row["event"] for row in Ledger(dest).entries] == ["vorhersagen", "abbruch"]
