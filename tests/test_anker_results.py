"""Verify the published CPU evidence offline. No model weights or texts."""

import numpy as np
import pytest

from dauerfeuer.anker import CHECKS, PLAN, prepare
from dauerfeuer.anker_cause import decision, qualifying, strongest, summarize
from dauerfeuer.anker_export import dose_stats
from dauerfeuer.anker_model import pin
from dauerfeuer.anker_report import tables
from dauerfeuer.anker_search import gate, summarize as losses
from dauerfeuer.communities_io import Ledger
from dauerfeuer.entstehung_models import CHECKPOINTS
from dauerfeuer.utils import read_json, sha256_file


def test_cpu_records_and_recovery():
    chain = Ledger(CHECKS)
    assert chain.entries[4]["previous"] == PLAN
    for key in ["qwen", "70m", "160m", "main", *CHECKPOINTS]:
        row = read_json(CHECKS / f"search_{key}.json")
        assert row["inputs"]["weights"] == pin(key)[2]
        with np.load(CHECKS / f"search_{key}.npz", allow_pickle=False) as raw:
            result = losses(raw["losses"], row["lengths"])
        for length, estimates in result.items():
            assert row["losses"][length] == pytest.approx(estimates)
        if key == "qwen":
            assert gate(row["selection"], result["pooled"])
    assert sha256_file(CHECKS / "teil1.md") == chain.get("tables")[-1]["sha256"]
    assert (CHECKS / "teil1.md").read_text().endswith(tables(chain))


def test_paired_interventions_and_temperature_handoff(tmp_path):
    chain = Ledger(CHECKS)
    record = read_json(CHECKS / "senke.json")
    for name, digest in chain.get("summary")[-1]["sha256"].items():
        assert sha256_file(CHECKS / name) == digest
    with np.load(CHECKS / "position0.npz", allow_pickle=False) as data:
        arms = {name: {k: data[f"cause_{name}_{k}"] for k in ("sink", "sink32", "loss")}
                for name in record["arms"]}
        curve = dose_stats(data, record["dose"])
    stats = summarize(arms)
    for name, arm in stats.items():
        for key in ("reduction_sink", "reduction_sink32", "loss_change"):
            assert arm[key] == pytest.approx(record["arms"][name][key])
    assert decision(stats) == record["V22"] == "offen"
    expected = strongest(stats, record["selection"]["neurons"])
    assert qualifying(prepare(tmp_path), CHECKS) == expected == {"name": "open", "neurons": []}
    assert curve["width_difference"]["undefined_draws"] == 0
    np.testing.assert_allclose(curve["width_difference"]["ci"],
                               read_json(CHECKS / "dose.json")["width_difference"]["ci"])
    assert curve["width_difference"]["value"] > 0 and not record["dose"]["faster"]
