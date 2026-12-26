"""Known-answer tests of the calibration fingerprint (dauerfeuer/pins.py; docs/praeregistrierung.md,
section 10, "Kalibrierung": the calibration that counts is the one whose report exists before the
first training step of the main grid, and its fingerprint stands in every meta.json of the main
grid).  Standard library and the repository's own JSON helpers only."""

from __future__ import annotations

import hashlib
import math

import pytest

from dauerfeuer import pins
from dauerfeuer.paths import RunPaths
from dauerfeuer.utils import read_json, write_json

# a failed calibration report as ``dauerfeuer report`` writes it, with keys outside the fingerprint
REPORT = {"experiment": "cal", "passed": False, "outside_factor3": ["n80"], "checks": {"KN": True, "n80": False},
          "values": {"KN": 0.5, "n80": math.nan}, "pending": [], "reference": {"KN": 0.4}, "seeds": [0]}
# its decisive content, canonical JSON written out by hand (sorted keys, the non-finite float as its string)
CANONICAL = ('{"checks": {"KN": true, "n80": false}, "experiment": "cal", "outside_factor3": ["n80"], "passed": false, '
             '"values": {"KN": 0.5, "n80": "nan"}}')
KNOWN = "ce7faa1bab1e6046ecbd62d2c6e943df72254548050dc1388425e7c73a744aec"  # SHA-256 of CANONICAL


def test_the_fingerprint_is_the_hash_of_the_decisive_content():
    """Known answer: SHA-256 of the canonical JSON of the keys ``experiment``, ``passed``,
    ``outside_factor3``, ``checks`` and ``values`` (written out by hand above); a missing key
    counts as null."""
    assert pins.CALIBRATION_KEYS == ("experiment", "passed", "outside_factor3", "checks", "values")
    assert hashlib.sha256(CANONICAL.encode("utf-8")).hexdigest() == KNOWN
    assert pins.calibration_fingerprint(REPORT) == KNOWN
    nulls = '{"checks": null, "experiment": null, "outside_factor3": null, "passed": null, "values": null}'
    assert pins.calibration_fingerprint({}) == hashlib.sha256(nulls.encode("utf-8")).hexdigest()
    assert pins.calibration_fingerprint(dict.fromkeys(pins.CALIBRATION_KEYS)) == pins.calibration_fingerprint({})


@pytest.mark.parametrize("key, other", [("experiment", "cal2"), ("passed", True), ("passed", None),
                                        ("outside_factor3", []), ("checks", {"KN": True, "n80": True}),
                                        ("values", {"KN": 0.5, "n80": 4000.0}), ("values", {"KN": 0.5000001,
                                                                                           "n80": math.nan})])
def test_every_decisive_key_changes_the_fingerprint(key, other):
    """A different value of any key of the fingerprint gives another fingerprint (also a value
    that differs in the seventh digit, and a key removed: null)."""
    assert pins.calibration_fingerprint({**REPORT, key: other}) != KNOWN
    assert pins.calibration_fingerprint({k: v for k, v in REPORT.items() if k != key}) != KNOWN


def test_other_keys_and_the_order_of_keys_do_not_change_it():
    """Keys outside :data:`pins.CALIBRATION_KEYS` (pending items, the reference, a time stamp, the
    provenance) and the order of keys, also inside the values, leave the fingerprint unchanged."""
    extra = {**REPORT, "pending": ["x"], "written_at": "2026-12-26T12:00:00", "provenance": {"git": "abc"}}
    assert pins.calibration_fingerprint(extra) == KNOWN
    reordered = {k: REPORT[k] for k in reversed(list(REPORT))}
    reordered["checks"] = {"n80": False, "KN": True}
    reordered["values"] = {"n80": math.nan, "KN": 0.5}
    assert list(reordered) != list(REPORT) and pins.calibration_fingerprint(reordered) == KNOWN


def test_non_finite_numbers_hash_as_their_strings_and_are_told_apart():
    """A non-finite float hashes as its string (``str(x)``: "nan", "inf", "-inf"), so a report with
    NaN or infinite values has a fingerprint (canonical JSON has no NaN) and NaN, inf and -inf
    are told apart; a finite number stays a number ("1.0" the string differs from 1.0)."""
    fingerprints = {name: pins.calibration_fingerprint({**REPORT, "values": {"n80": value}})
                    for name, value in (("nan", math.nan), ("inf", math.inf), ("-inf", -math.inf), ("one", 1.0))}
    assert len(set(fingerprints.values())) == 4
    for name in ("nan", "inf", "-inf"):
        assert fingerprints[name] == pins.calibration_fingerprint({**REPORT, "values": {"n80": name}})
    assert fingerprints["one"] != pins.calibration_fingerprint({**REPORT, "values": {"n80": "1.0"}})


def test_the_fingerprint_of_a_report_file_survives_writing_it_again(tmp_path):
    """``read_calibration_fingerprint`` reads ``runs/<name>/report/calibration.json`` under the
    output root and hashes its decisive content as read back: writing the same result again
    (another ``dauerfeuer report``: ``write_json`` of the content read back, NaN included) leaves
    it unchanged, and so does a file of the same content in another layout (key order,
    indentation).  A changed result changes it."""
    path = pins.calibration_report_path(tmp_path, "cal")
    assert path == RunPaths.make(tmp_path, "cal").report_dir / "calibration.json"
    write_json(path, REPORT)
    first = pins.read_calibration_fingerprint(tmp_path, "cal")
    assert first == pins.calibration_fingerprint(read_json(path)) and len(first) == 64
    for _ in range(2):
        write_json(path, read_json(path))
        assert pins.read_calibration_fingerprint(tmp_path, "cal") == first
    text = path.read_text(encoding="utf-8")
    lines = text.replace("\n", " ").replace("  ", " ")
    path.write_text(lines, encoding="utf-8")  # same content, one line
    assert path.read_text(encoding="utf-8") != text and pins.read_calibration_fingerprint(tmp_path, "cal") == first
    write_json(path, {**read_json(path), "passed": True})
    assert pins.read_calibration_fingerprint(tmp_path, "cal") not in (first, None)


def test_no_report_no_fingerprint(tmp_path):
    """None (no calibration in the measuring chain) when the report is missing, unreadable (not
    JSON, or a directory where the file should be) or not a JSON object; a report of another
    experiment's name is looked up under that name only."""
    assert pins.read_calibration_fingerprint(tmp_path, "cal") is None
    path = pins.calibration_report_path(tmp_path, "cal")
    path.parent.mkdir(parents=True)
    for content in ("{not json", "", "[1, 2]", '"text"', "null", "3"):
        path.write_text(content, encoding="utf-8")
        assert pins.read_calibration_fingerprint(tmp_path, "cal") is None, content
    path.unlink()
    path.mkdir()
    assert pins.read_calibration_fingerprint(tmp_path, "cal") is None
    path.rmdir()
    write_json(path, REPORT)
    assert pins.read_calibration_fingerprint(tmp_path, "cal") is not None
    assert pins.read_calibration_fingerprint(tmp_path, "other") is None


def test_a_report_that_is_not_an_object_is_refused():
    """``calibration_fingerprint`` takes the parsed report, a JSON object; anything else raises
    ``TypeError`` naming its type."""
    for doc, name in (([1], "list"), ("cal", "str"), (None, "NoneType"), (3, "int")):
        with pytest.raises(TypeError, match=f"a calibration report is a JSON object, got {name}"):
            pins.calibration_fingerprint(doc)
