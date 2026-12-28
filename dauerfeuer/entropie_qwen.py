"""Exploratory Q4 replication on Qwen3-1.7B. Read only saved baselines and evaluations."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import re
from zipfile import BadZipFile
import zlib

import numpy as np

from .config import load_config
from .data import pool_fingerprint
from .entropie_stats import draws, interval, ka_analysis
from .paths import RunPaths
from .session import config_sha
from .utils import read_json, sha256_file

_CONFIGS = Path(__file__).resolve().parents[1] / "configs"


class _Mismatch(ValueError):
    """Only our own messages, never paths or malformed file contents, may enter the report."""


def _read_arm(out, cfg, arm):
    """Bind the sidecars to both NPZs and to the config (including the frozen LM revision)."""
    paths = RunPaths.make(out, cfg.name)
    base = read_json(paths.baselines_json)
    ev = read_json(paths.eval_json(0, arm))
    data = cfg.data
    shape = (len(data.eval_offsets), data.eval_docs, data.seq_len)
    expected = dict(experiment=cfg.name, config_sha256=config_sha(cfg), pool_fingerprint=pool_fingerprint(cfg),
                    n_docs=data.eval_docs, seq_len=data.seq_len, offsets=list(data.eval_offsets))
    for record, file in ((base, paths.baselines_npz), (ev, paths.eval_npz(0, arm))):
        if any(record.get(k) != v for k, v in expected.items()):
            raise _Mismatch(f"{arm} hat unpassende Modell-, Pool- oder Fensterangaben.")
        if record["npz_sha256"] != sha256_file(file):
            raise _Mismatch(f"Eine NPZ-Prüfsumme für {arm} stimmt nicht.")
    if (ev["arm"] != arm or ev["seed"] != 0 or ev["arm_spec"] != asdict(cfg.arm(arm))
            or ev["pool_sha256"] != base["pool_sha256"] or ev["links_sha256"] != base["links_sha256"]):
        raise _Mismatch(f"Arm, Seed oder Bezug zur nativen Messung stimmt für {arm} nicht.")
    digest = ev["pool_sha256"]["eval_docs"]
    if not all(re.fullmatch(r"[a-f0-9]{64}", s) for s in (digest, ev["weights_sha256"])):
        raise _Mismatch(f"Ungültige Kennung der Dokumente oder Gewichte für {arm}.")

    with np.load(paths.baselines_npz, allow_pickle=False) as arrays:
        native = {"prior_h": arrays["prior_entropy"], "surprisal": arrays["surprisal"]}
    for x in native.values():
        if (x.shape != shape or x.dtype != np.float32 or not np.isnan(x[..., 0]).all()
                or not np.isfinite(x[..., 1:]).all()):
            raise _Mismatch(f"Fehlerhafte Werte oder Tokenpositionen in den nativen Daten für {arm}.")
    with np.load(paths.eval_npz(0, arm), allow_pickle=False) as arrays:
        ka = arrays["kl_attn_tok"]
    if ka.shape != shape or ka.dtype != np.float32 or not np.isfinite(ka).all():
        raise _Mismatch(f"Fehlerhafte KA-Werte für {arm}.")
    source = dict(experiment=cfg.name, config_sha256=ev["config_sha256"], eval_docs_sha256=digest,
                  baselines_npz_sha256=base["npz_sha256"], eval_npz_sha256=ev["npz_sha256"],
                  recorded_weights_sha256=ev["weights_sha256"])
    return source, native, ka.astype(np.float64)


def qwen_analysis(out, reps):
    """The two independent experiments must describe the same Qwen documents and native LM."""
    try:
        cap = load_config(_CONFIGS / "qwen3_calibration.yaml")
        budget = load_config(_CONFIGS / "qwen3_arm2.yaml")
        if (cap.model != budget.model or cap.data != budget.data or cap.seeds != [0] or budget.seeds != [0]
                or budget.arm("A2").budget_from != f"{cap.name}:A1"):
            raise _Mismatch("Die Qwen-Konfigurationen passen nicht zusammen.")
        a1, native, ka1 = _read_arm(out, cap, "A1")
        a2, check, ka2 = _read_arm(out, budget, "A2")
        if a1["eval_docs_sha256"] != a2["eval_docs_sha256"]:
            raise _Mismatch("A1 und A2 verwenden verschiedene Auswertungsdokumente.")
        if a1["recorded_weights_sha256"] == a2["recorded_weights_sha256"]:
            raise _Mismatch("A1 und A2 verweisen auf identische Gewichte.")
        # Allow small numerical differences between two native forward passes.
        errors = {k: float(np.abs(x[..., 1:] - check[k][..., 1:]).max()) for k, x in native.items()}
        if max(errors.values()) > 1e-4:
            raise _Mismatch("Die nativen Messungen weichen um mehr als 0,0001 Nat voneinander ab.")
    except FileNotFoundError:
        return dict(status="missing", reason="Mindestens eine Qwen-Eingabedatei fehlt.")
    except _Mismatch as exc:
        return dict(status="invalid", reason=str(exc))
    except (OSError, EOFError, BadZipFile, zlib.error, KeyError, TypeError, AttributeError, ValueError):
        return dict(status="invalid", reason="Die Qwen-Eingabedateien sind unlesbar oder unvollständig.")

    data, ev = cap.data, cap.eval
    weights = draws(data.eval_docs, reps, ev.bootstrap_seed)
    windows = {}
    for i, offset in enumerate(data.eval_offsets):
        # The saved KA is already averaged over query heads. The singleton axis only
        # conveys this average, with no transfer of Pythia head labels to Qwen.
        gap = ka1[i] - ka2[i]
        state = {k: x[i] for k, x in native.items()}
        stats = ka_analysis(state, gap[..., None], None, ev.early_pos_edges, weights)
        stats["mean_gap"] = interval(weights @ gap.mean(axis=1))
        windows[offset] = stats
    return dict(status="available", exploratory=True, model=cap.model.name, revision=cap.model.revision,
                layer=cap.model.layer, seed=0, documents=data.eval_docs, length=data.seq_len,
                bootstrap_seed=ev.bootstrap_seed, reps=reps, position_edges=list(ev.early_pos_edges),
                sources={"A1": a1, "A2": a2}, native_max_abs=errors, windows=windows)
