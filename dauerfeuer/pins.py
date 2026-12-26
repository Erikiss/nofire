"""Fingerprints that tie the main grid to what was decided before its first training step.

docs/praeregistrierung.md, section 10 ("Kalibrierung"): for the measuring chain counts the last
calibration run whose report exists before the first training step of the main grid; a later
calibration run is exploratory and does not change the row "Kalibrierung".  The training of a
main-grid arm records the fingerprint of the calibration report it finds when it starts
(``calibration_sha256`` in its meta.json, :mod:`dauerfeuer.train`); the collector compares it
with the report it reads (:mod:`dauerfeuer.collect`) and treats any difference as a missing
calibration.

The fingerprint hashes only the decisive content of ``report/calibration.json``
(:data:`CALIBRATION_KEYS`), read back from the file, so that writing the same result again
(another run of ``dauerfeuer report``) does not change it.  Standard library only (no torch, no
numpy), like the collector.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

from .paths import RunPaths

CALIBRATION_FILE = "calibration.json"
CALIBRATION_KEYS = ("experiment", "passed", "outside_factor3", "checks", "values")


def _canonical(x: Any) -> Any:
    """JSON-safe copy of ``x`` with sorted-key dicts handled by json.dumps; a non-finite float
    becomes its Python string ("nan", "inf", "-inf").  The fingerprint is taken of the report as
    ``utils.read_json`` returns it, which decodes the "NaN" that ``utils.write_json`` writes back
    into a float nan; a reader that leaves "NaN" a string would get another fingerprint."""
    if isinstance(x, float):
        return x if math.isfinite(x) else str(x)
    if isinstance(x, dict):
        return {str(k): _canonical(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_canonical(v) for v in x]
    return x


def calibration_fingerprint(doc: dict) -> str:
    """SHA-256 of the decisive content of a calibration report (the parsed content of
    ``report/calibration.json``): the keys of :data:`CALIBRATION_KEYS`, a missing key as null."""
    if not isinstance(doc, dict):
        raise TypeError(f"a calibration report is a JSON object, got {type(doc).__name__}")
    content = {k: _canonical(doc.get(k)) for k in CALIBRATION_KEYS}
    text = json.dumps(content, sort_keys=True, allow_nan=False, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def calibration_report_path(out_root: str | Path, name: str) -> Path:
    """``runs/<name>/report/calibration.json`` under ``out_root``."""
    return RunPaths.make(out_root, name).report_dir / CALIBRATION_FILE


def read_calibration_fingerprint(out_root: str | Path, name: str) -> str | None:
    """:func:`calibration_fingerprint` of the calibration report of the experiment ``name``
    under ``out_root``; None if the file is missing, unreadable or not a JSON object."""
    path = calibration_report_path(out_root, name)
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return calibration_fingerprint(doc) if isinstance(doc, dict) else None
