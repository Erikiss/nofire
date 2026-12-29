"""Native Pythia scaling, no training. Run with --out OUT --data-root DATA."""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
import time

import numpy as np
import torch

from . import characterize as ch
from .adapters import freeze
from .communities_io import Ledger
from .config import load_config
from .entropie import CONFIG
from .laesion_scaling_stats import GROUPS, REFERENCE_ATOL, RULE, check_reference, collapse, measure, relative_layer
from .pool import EVAL_DOCS_FILE
from .session import data_tag
from .utils import atomic_save_npz, atomic_write_text, log, provenance, read_json, sha256_file, write_json

HEADS = CONFIG.parents[1] / "checks" / "charakterisierung" / "heads.json"
# Public HF revisions and model.safetensors SHA-256, verified via resolve/<sha>/model.safetensors.
MODELS = {
    "70m": ["a39f36b100fe8a5377810d56c3f4789b9c53ac42", "ebfa4e2f18696ebd83716a0d39fe2c025f2ff8483f72a83ca59c475692fc9d15"],
    "160m": ["50f5173d932e8e61f858120bcb800b97af589f46", "29d2e457a664e41c12c735f20a36dc0956a665f614a54ce5db21a32e75965270"],
    "410m": ["9879c9b5f8bea9051dcb0e68dff21493d67e9d4f", "3e09001631bb18ec8a6f4522f8e6ab26a53099e69228f9822adc91bfbe27511b"],
    "1b": ["f73d7dcc545c8bd326d8559c8ef84ffe92fea6b2", "7e6dff44849e036a73296368e663bd9420009977f03a8d4d747b234264f37107"],
    "1.4b": ["fedc38a16eea3bd36a96b906d78d11d2ce18ed79", "ad4388632e922d0c58c23cb315292d516deb70af0573f9c1543ce84158bff59c"],
    "410m-step4000": ["bbae7110cd5c6718b1e655c87a455527760a4f6b", "3b9d93d63fa30abb83503c33e02ff9671202f4da358a5ed47aa123b3427de91d"],
    "410m-step16000": ["8446851c14ad5b18ec87ab6ecf9c1a068346293b", "1d3b5176e12886e00546119571cba4c48ad3d66c920e632216431f33cd882bed"],
    "410m-step64000": ["37bf1f8c73edcdf706fa955c6fb4bf9927f88386", "d5c2f8ba697b84dca4c35e77c8e26da3264e0f70b7a350134afd39804b90b8f4"],
}
FINAL = [k for k in MODELS if "-step" not in k]


def plan():
    return dict(V7="Positive size exponent and collapse of distance distributions, separately by head class",
                rules=RULE, models=MODELS, size="number of parameters including embeddings, final only",
                layer="floor(21*n_layers/48)", sink="mean attention to key 0",
                value="mean document ratio ||v0|| / median_{s>=1} ||vs||",
                xi="mean 1+t-s given s>=1 per query, then mean over queries, documents, heads",
                fit="OLS of log xi on log N on even rows, all five finals measured, omit empty classes",
                test="odd rows, pairwise CDF RMSE integrated over log distance / log T, "
                     "scale by (N/geometric_mean_N)^alpha vs unscaled; both RMSE bounds required",
                head_classification="two-fold document parity CV, fixed thresholds per checkpoint",
                position_min=ch.POSITIONAL_MIN_R2, content_max=ch.CONTENT_MAX_R2_POS,
                reference_atol=REFERENCE_ATOL, heads_sha256=sha256_file(HEADS),
                source_sha256={p.name: sha256_file(p) for p in (
                    Path(__file__), Path(__file__).with_name("laesion_scaling_stats.py"), Path(ch.__file__))})


def _inputs(root, reference):
    path = root / EVAL_DOCS_FILE
    if not path.exists():
        path = root / data_tag(load_config(CONFIG)) / EVAL_DOCS_FILE
    if sha256_file(path) != reference["pool_sha256"]["eval_docs"]:
        raise ValueError("Expected exactly the evaluation pool from heads.json")
    docs = np.load(path, allow_pickle=False)
    return torch.from_numpy(docs[:reference["char_docs"], :reference["seq_len"]].astype(np.int64))


def _model(key, device):
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM

    name = "EleutherAI/pythia-" + key.split("-")[0]
    revision, digest = MODELS[key]
    config, weights = [Path(hf_hub_download(name, fn, revision=revision))
                       for fn in ("config.json", "model.safetensors")]
    if config.parent != weights.parent or sha256_file(weights) != digest:
        raise ValueError(f"Wrong snapshot for {key}")
    options = dict(local_files_only=True, use_safetensors=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(config.parent, dtype=torch.float32, **options)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(config.parent, torch_dtype=torch.float32, **options)
    n = sum(p.numel() for p in model.parameters())
    # Both capture_x and the float64 adapter check exit before the following blocks.
    # Discard their weights before allocating the double-precision copy.
    end = relative_layer(model.config.num_hidden_layers) + 1
    model.gpt_neox.layers = model.gpt_neox.layers[:end]
    return freeze(model).to(device), dict(name=name, parameters=n, revision=revision,
                                         weights_sha256=digest, config_sha256=sha256_file(config))


def _fit(results, profiles):
    fits = {}
    for group in GROUPS:
        keys = [k for k in FINAL if k in profiles and group in profiles[k]]
        if not set(FINAL) <= set(results):
            fit = dict(verdict="offen", reason="Größenreihe unvollständig")
        else:
            fit = collapse([results[k]["parameters"] for k in keys], [profiles[k][group] for k in keys])
        fits[group] = dict(models=keys, **fit)
    return fits


def report(summary):
    lines = ["# Nachtrag · V7", "", "Native Pythia-Modelle, 64 Dokumente mit je 1 024 Tokens. "
             "Die Klassen werden je Stand neu bestimmt. Ein Strich bezeichnet eine leere Klasse.", "",
             "| Modell | Schicht | Klasse | Heads | Senke | V₀ / Median | R² Abstand | R² Position | ξ (Tokens) |",
             "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for key, row in summary["results"].items():
        for group, label in GROUPS.items():
            metrics = row["classes"].get(group)
            values = (f"{metrics['n']} | " + " | ".join(f"{metrics[k]:.4f}" for k in
                      ("attn_sink", "v_ratio", "r2_dist", "r2_pos", "xi")) if metrics else "0 | – | – | – | – | –")
            lines.append(f"| {key} | {row['layer']} | {label} | {values} |")
    lines += ["", "## Zusammenfallen der Kurven", "",
              "Nur Endstände. α auf geraden Dokumenten, Abstand der Verteilungsfunktionen auf ungeraden. "
              "V7 wird je Klasse geprüft. Die Zeitreihe ist rein beschreibend.", ""]
    for group, fit in summary["collapse"].items():
        numbers = (f"α = {fit['alpha']:.3f}, R² des Potenzgesetzes = {fit['log_r2']:.3f}, "
                   f"RMSE vorher {fit['before']:.4f}, nachher {fit['after']:.4f}"
                   if "before" in fit else fit["reason"])
        lines.append(f"- {GROUPS[group]} ({len(fit['models'])} Größen) – {fit['verdict']} ({numbers})")
    return "\n".join(lines) + "\n"


def run(out, data_root, only, device):
    dest = out / "explorativ" / "communities" / "nullpunkt_laesion" / "skalierung"
    dest.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(dest)
    spec = plan()
    if ledger.entries and ledger.get("vorhersagen") != [spec]:
        raise ValueError("V7 plan or code changed; choose a new output directory")
    if not ledger.entries:
        ledger.append("vorhersagen", **spec)
    ledger.append("start", models=list(only), device=str(device), provenance=provenance())
    try:
        ref = read_json(HEADS)
        ids = _inputs(data_root, ref)
        ledger.append("eingaben", eval_sha256=ref["pool_sha256"]["eval_docs"], shape=list(ids.shape),
                      min_query=ref["min_query_pos"])
        cached = {r["model"]: r for r in ledger.get("messung")}
        results, profiles = {}, {}
        for key in MODELS:
            record, curves = dest / f"{key}.json", dest / f"{key}.npz"
            if key in cached:
                if (sha256_file(record) != cached[key]["record"] or sha256_file(curves) != cached[key]["curves"]):
                    raise ValueError(f"Changed V7 measurement for {key}")
                results[key] = read_json(record)
                with np.load(curves, allow_pickle=False) as data:
                    profiles[key] = dict(data)
            elif key in only:
                log(f"V7: {key} on {device}")
                start = time.monotonic()
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                model, meta = _model(key, device)
                row, profiles[key] = measure(model, ids, ref["min_query_pos"], device)
                if key == "410m":
                    row["reference_max_errors"] = check_reference(row, ref)
                del model
                gc.collect()
                peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
                results[key] = dict(**row, **meta, device=str(device), elapsed_seconds=time.monotonic() - start,
                                    peak_cuda_bytes=peak)
                write_json(record, results[key])
                atomic_save_npz(curves, **profiles[key])
                ledger.append("messung", model=key, record=sha256_file(record), curves=sha256_file(curves))
        summary = dict(plan=spec, results=results, collapse=_fit(results, profiles),
                       missing=[k for k in MODELS if k not in results])
        write_json(dest / "summary.json", summary)
        atomic_write_text(dest / "bericht.md", report(summary))
        ledger.append("abschluss", summary=sha256_file(dest / "summary.json"), report=sha256_file(dest / "bericht.md"))
        return summary
    except Exception as exc:
        ledger.append("abbruch", error=type(exc).__name__)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--only", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    run(args.out, args.data_root, args.only, torch.device(args.device))


if __name__ == "__main__":
    main()
