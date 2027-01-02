"""The size comparison must use the primary head rule from the 410M grid."""

import json
from pathlib import Path

import numpy as np

from conftest import make_session
from dauerfeuer import characterize as ch
from dauerfeuer.phasen_heads import _partition, classify


def test_fixed_layer_matches_full_characterization(tmp_path):
    sess = make_session(tmp_path)
    # The odd batch size (3) catches accidental restarts of the parity at each batch.
    result = classify(sess)
    ids = sess.pool.eval_windows(0)[:4]
    reference = ch.characterize_model(sess.model, ids, None, device=sess.device, **ch._char_settings(sess.cfg))
    assert result["layer"] == 1
    assert (result["n_docs"], result["key_min"], result["query_min"]) == (4, 1, 8)
    assert result["groups"]["all"] == list(range(4))
    for metric in ("r2_dist", "r2_pos"):
        np.testing.assert_allclose([v[metric] for v in result["heads"]],
                                   reference["table"][1][metric], atol=1e-12, rtol=0)
    json.dumps(result, allow_nan=False)


def test_410m_partition_matches_archived_labels():
    path = Path(__file__).resolve().parents[1] / "checks" / "charakterisierung" / "heads.json"
    stored = json.loads(path.read_text())
    metrics = stored["table"]["10"]
    result = _partition(metrics["r2_dist"], metrics["r2_pos"])
    assert [v["group"] for v in result["heads"]] == stored["choice"]["head_classes"]
    assert result["groups"]["positional"] == [1, 5, 10, 11, 14]
    assert result["groups"]["content"] == [0, 3, 4, 7, 9]


def test_no_quantile_fallback_and_strict_json():
    result = _partition([.21, .23, np.nan], [.27, .28, np.nan])
    assert result["groups"] == dict(all=[0, 1, 2], content=[], positional=[], mixed=[0, 1, 2])
    assert result["heads"][2]["r2_dist"] is None
    json.dumps(result, allow_nan=False)
    assert _partition([.50, .49], [.10, .10])["groups"]["positional"] == [0]
