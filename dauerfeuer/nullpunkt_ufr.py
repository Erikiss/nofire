"""Run Nullpunkt N1–N4 with signed V8 weights and the N2 recovery fraction, offline."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from . import decompose, measure, nullpunkt as base, nullpunkt_measure as nm
from . import nullpunkt_stats as stats, nullpunkt_ufr_stats as ufr, precision
from .communities_io import Ledger
from .entropie_report import CLASSES, _ci, _table
from .nullpunkt_report import render as render_nullpunkt
from .paths import RunPaths
from .session import config_sha
from .utils import atomic_write_text, log, provenance, sha256_file, write_json

DEST = Path("explorativ/communities/nullpunkt_ufr")


def protocol(cfg):
    """Device-independent part of the first ledger entry."""
    return dict(predictions={**stats.PREDICTIONS, "V8": ufr.V8}, rules={**stats.RULES, "V8": ufr.RULE},
                n2_recovery=ufr.N2_RULE, depth=ufr.DEPTH, model=cfg.model.name, revision=cfg.model.revision,
                config_sha256=base.CONFIG_SHA, layer=cfg.model.layer, seeds=list(cfg.seeds), heads=base.HEADS,
                query_min=cfg.eval.link_min_query_pos, strong_min=cfg.eval.link_min_weight,
                scale=list(nm.SCALE.values()), fit=nm.FIT, fit_split="even", test_split="odd",
                zero_based=True, offset=0, bootstrap_seed=cfg.eval.bootstrap_seed, reps=stats.REPS,
                reference=base.REFERENCE, atol=base.ATOL, grid_atol=nm.GRID_ATOL, split_atol=nm.SPLIT_ATOL)


@torch.no_grad()
def reproduce(model, ad, ids, grid, plan):
    """Same three baselines as nullpunkt_measure.reproduce, retaining A2 until the zero stage.

    Capture the actual normalized weights before reducing to KL. A KL archive cannot recover
    their signs. Release the patterns immediately, and only analyze after all grid checks pass.
    """
    ka = np.empty_like(grid.ka)
    kn = {s: np.empty(tuple(ids.shape)) for s in nm.BASE}
    records = []
    for sl, block in measure.batches(ids, plan["batch"], ad.device):
        nat = measure.native_pass(model, ad, block)
        for i, stage in enumerate(nm.BASE):
            if stage == "A2":
                att = grid.a2.attend(ad, nat["x"], v=nat["v"])
                intact = att["logp"]
            else:
                att = nm._replace(ad, grid.a2, grid.masks, nm._scaled(grid.means, stage), nat["x"], nat["v"])
            if stage == "0":
                records.append(ufr.masses(nat["logp"], intact, att["logp"], plan["query_min"], plan["strong_min"]))
                del intact
            ka[i, sl] = decompose._attn_kl(nat["logp"], att["logp"]).mean(-1).cpu().numpy()
            kn[stage][sl] = nm._kn(model, ad, block, nat, att["out"]).cpu().numpy()
            del att
        del nat
    check = {}
    kn_doc = np.stack([kn[s].mean(1) for s in nm.BASE])
    for metric, actual, ref in (("KA", ka, grid.ka), ("KN", kn_doc, grid.kn)):
        error = float(np.abs(actual - ref).max())
        if not error <= nm.GRID_ATOL:
            raise ValueError(f"{metric} mismatch with main grid: max absolute error {error} > {nm.GRID_ATOL}")
        damage = {s: float((actual[i] - actual[0]).mean()) for i, s in enumerate(nm.BASE) if i}
        check[metric] = dict(max_error=error, damage=damage)
    return check, kn, {k: np.concatenate([r[k] for r in records]) for k in records[0]}


def _run(cfg, paths, data_root, device, ledger, plan):
    if config_sha(cfg) != base.CONFIG_SHA or list(cfg.seeds) != [0, 1, 2]:
        raise ValueError("Expected the unmodified main grid from docs/befund.md")
    docs, digest = base._documents(cfg, paths, data_root)
    ids = torch.from_numpy(docs[:, :cfg.data.seq_len].astype(np.int64))
    classes, heads_hash = base._head_classes(cfg, paths.out_root)
    model = base._model(cfg, device)
    ad = base.make_adapter(model, cfg.model.layer).to(device)
    if len(classes) != ad.geometry.n_q_heads or any(
            [h for h, c in enumerate(classes) if c == group] != indices for group, indices in base.HEADS.items()):
        raise ValueError("Missing or inconsistent head classes")
    grids = {str(s): base.load_seed(paths, cfg, s, device, ad.geometry, digest) for s in cfg.seeds}
    sizes = [[int(g.masks[s].sum()) for s in nm.SIDES] for g in grids.values()]
    if sizes != base.DENSE_COUNTS:
        raise ValueError(f"A2 masks disagree with docs/befund.md: {sizes}")
    inputs = dict(model=cfg.model.name, revision=cfg.model.revision, layer=cfg.model.layer,
                  experiment=cfg.name, config_sha256=config_sha(cfg), eval_docs_sha256=digest,
                  heads_sha256=heads_hash, head_classes=classes, documents=len(ids), length=ids.shape[1],
                  dense_counts=sizes, grid={s: g.hashes for s, g in grids.items()})
    ledger.append("eingaben", **inputs)
    checks, baselines, records = {}, {}, {}
    with precision.measurement_mode():
        adapter_check = ad.self_check(model, ids[:2].to(device))
        for s, grid in grids.items():
            log(f"Seed {s}: reproducing the main grid and recording attention weights")
            checks[s], baselines[s], records[s] = reproduce(model, ad, ids, grid, plan)
    ledger.append("messung_abgleich", checks=checks, adapter=adapter_check)
    base.check_reference(checks)
    ledger.append("abgleich_bestanden")

    training, measurements = {}, {}
    for seed, grid in grids.items():
        log(f"Seed {seed}: fitting on even rows")
        fits, training[seed] = nm.fit_even(model, ad, ids, grid.a2, grid.masks, grid.means)
        with precision.measurement_mode():
            measurements[seed] = nm.measure_seed(model, ad, ids, grid, classes, fits, baselines[seed], plan["batch"])
    rng = plan["bootstrap_seed"]
    log(f"Bootstrap: {stats.REPS} whole-document draws")
    return dict(inputs=inputs, adapter=adapter_check, checks=checks, fits=training,
                results=stats.analyze(measurements, rng), recovery=ufr.recovery(measurements, rng),
                v8=ufr.brake(records, classes, rng))


def render(result):
    plan = result["plan"]
    v8 = result["v8"]
    rule = plan["rules"]["V8"].replace("query_min", str(plan["query_min"]))
    rule = rule.replace("strong_min", str(plan["strong_min"]).replace(".", ","))
    lines = ["# Nullpunkt der Ablation mit V8", "",
             "**Explorativ. Das Studienurteil bleibt „nicht entscheidbar“.**", "",
             "## V8 · Bremst der dichte Block?", "",
             plan["predictions"]["V8"], "", f"Im Seed-Mittel ist V8 **{v8['pooled']['decision']['status']}**.",
             "", rule, "", plan["v8_precision"].replace("split_atol", str(plan["split_atol"])), "",
             f"Fenster 0 umfasst {result['inputs']['documents']} Dokumente. Die Klammern zeigen "
             f"95-%-Intervalle aus {plan['reps']} gepaarten Ziehungen.", "",
             "Da B + C = 1, vergleicht der zweite Kontrast die Senke zusätzlich mit dem nativen Modell. "
             "Ein Gewinn in Summe kann mit Verlusten auf den stärksten Keys einhergehen. "
             "Für den Saldo auf starken Keys zählt eine Query ohne solche Keys mit null. "
             "Die Gewichte messen weder das Feuern der übrigen Neuronen noch den Value-Beitrag.", ""]
    contrasts, levels, recovery = [], [], []
    for key, data in v8.items():
        seed = "Mittel" if key == "pooled" else key
        for group, row in data["groups"].items():
            label = [seed, CLASSES[group]]
            decision, mass = row["decision"], row["mass"]
            contrasts.append([*label, *[_ci(decision["contrasts"][k]) for k in ("sink_drop", "content_excess")],
                              _ci(mass["strong"]), decision["status"]])
            levels.append([*label, *[_ci(mass[k]) for k in ("sink_native", "sink_A2", "sink_zero", "content_native",
                                                            "content_A2", "content_zero", "gain", "loss")]])
            for metric, rec in result["recovery"][key][group].items():
                recovery.append([*label, metric, _ci(rec["damage"]["zero"]), _ci(rec["shares"]["mean"]),
                                 _ci(rec["shares"]["fit"]), rec["valid_draws"]])
    _table(lines, ["Seed", "Heads", "B(A2) − B(Null)", "C(Null) − C(nativ)", "Saldo auf starken Keys",
                   "Richtung"], contrasts)
    lines.extend(["Gewinn und Verlust summieren positive und negative Änderungen gegenüber nativ auf "
                  "Inhalts-Keys getrennt als Beträge. Ihre Differenz ergibt den zweiten Kontrast.", ""])
    _table(lines, ["Seed", "Heads", "B nativ", "B A2", "B Null", "C nativ", "C A2", "C Null",
                   "Gewinn", "Verlust"], levels)
    lines.extend(["## N2 · Anteil des durch eine Konstante vermiedenen Schadens", "", plan["n2_recovery"], "",
                  "Anteile als Bruch. Negative Werte bedeuten Mehrschaden, Werte über eins Verbesserung "
                  "gegenüber A2. Ein Strich bedeutet nicht schätzbar. Gültig zählt die Bootstrap-Ziehungen "
                  "mit positivem Nenner.", ""])
    _table(lines, ["Seed", "Heads", "Maß", "S(Null) in Nat", "Anteil Mittelwert", "Anteil Fit", "Gültig"], recovery)
    # Render the original four predictions with the original report's fixed contrast vocabulary.
    original = dict(result, plan=dict(plan, predictions=stats.PREDICTIONS))
    lines.append(render_nullpunkt(original).replace("# Nullpunkt der Ablation", "## Nullpunkt · N1–N4", 1))
    return "\n".join(lines)


def run(out, data_root):
    start = time.monotonic()
    cfg = base.load_config(base.CONFIG)
    paths = RunPaths.make(out, cfg.name)
    dest = paths.out_root / DEST
    dest.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(dest)
    device = base.pick_device()
    plan = dict(**protocol(cfg), v8_precision=ufr.PRECISION,
                batch=cfg.eval.batch_docs if device.type == "cuda" else 2,
                device=str(device), provenance=provenance(), source_sha256={
                    p.name: sha256_file(p) for p in (Path(__file__), Path(ufr.__file__))})
    ledger.append("vorhersagen", **plan)
    digest = ledger.head
    summary, report = dest / "summary.json", dest / "bericht.md"
    try:
        summary.unlink(missing_ok=True)
        report.unlink(missing_ok=True)
        result = _run(cfg, paths, data_root, device, ledger, plan)
        result.update(exploratory=True, plan=plan, plan_sha256=digest, elapsed_seconds=time.monotonic() - start,
                      peak_cuda_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None)
        text = render(result)
        write_json(summary, result)
        atomic_write_text(report, text)
        ledger.append("abschluss", plan_sha256=digest, summary_sha256=sha256_file(summary),
                      report_sha256=sha256_file(report))
    except Exception as exc:
        ledger.append("abbruch", plan_sha256=digest, error=type(exc).__name__)
        raise
    log(f"Done: {report}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    args = parser.parse_args()
    run(args.out, args.data_root)


if __name__ == "__main__":
    main()
