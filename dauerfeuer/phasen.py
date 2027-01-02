"""Resumable single-layer Pythia-1.4B experiment, started by scripts.phasen_colab."""

from __future__ import annotations

import argparse
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import torch

from . import gates, phasen_training as training, train, zug_measure as zm
from .communities_io import canonical
from .phasen_heads import classify
from .phasen_stats import ARMS, ANCHOR_SHA, SEEDS, arm_summary, reference, summarize
from .utils import atomic_save_npz, log, read_json, sha256_file, write_json


def immutable(path, data):
    if path.exists():
        if read_json(path) != data:
            raise ValueError(f"Geänderte Eingaben oder Umgebung für {path}. Bitte Originalstand verwenden.")
    else:
        write_json(path, data)


def identity(sess):
    src = Path(__file__).parent
    code = {p.relative_to(src).as_posix(): sha256_file(p) for p in src.rglob("*.py")}
    device = torch.cuda.get_device_name(sess.device) if sess.device.type == "cuda" else str(sess.device)
    # A100 40 and 80 GB have the same compute capability. Keep the exact board in each benchmark.
    return dict(code=sha256(canonical(code)).hexdigest(), config=sess.sha, anchor=ANCHOR_SHA,
                pool=sess.stamp()["pool_sha256"], device="A100" if "A100" in device else device,
                torch=str(torch.__version__),
                transformers=version("transformers"))


def head_groups(sess, saved, run):
    path = saved / "heads.json"
    if not path.is_file():
        write_json(path, classify(sess))
    immutable(saved / "heads_check.json", dict(run=run, sha256=sha256_file(path)))
    data = read_json(path)
    groups = data["groups"]
    expected = list(range(sess.adapter.geometry.n_q_heads))
    if (groups["all"] != expected or data["layer"] != sess.cfg.model.layer
            or sorted(groups["content"] + groups["positional"] + groups["mixed"]) != expected):
        raise ValueError("Wrong head inventory")
    log("Head-Klassen " + " · ".join(f"{k} {v}" for k, v in groups.items() if k != "all"))
    return groups


def cap_control(meta):
    rates = meta["heldout_rates"]
    fractions = [rates[s]["frac_over_cap"] for s in "qk"]
    counts = [rates[s]["n_dense"] for s in "qk"]
    return dict(frac_over=fractions, n_dense=counts,
                holds=gates.cap_holds(dict(n_dense=counts, frac_over=fractions)))


def replay(sess, saved, run, groups, seed, name):
    log(f"Seed {seed} · {name} · prüfe Gewichte und messe Fenster 0 …")
    folded, meta = zm.trained(sess, seed, name)
    files = sess.paths
    stamp = dict(run=run, seed=seed, arm=name, weights=sha256_file(files.weights(seed, name)),
                 meta=sha256_file(files.arm_meta(seed, name)))
    if name != "A1" and (meta["budget"]["source"] != "A1" or meta["budget"]["source_weights_sha256"]
                          != train._weights_sha256(files.weights(seed, "A1"))):
        raise ValueError(f"Falsche Budgetquelle für {seed}/{name}")
    # Empty classes are missing. In particular KN for them is not a measured zero.
    nonempty = {g: hs for g, hs in groups.items() if hs}
    row = zm.replay(sess, folded, saved / "messung" / str(seed) / name, stamp,
                    split=False, groups=nonempty)
    return row, meta


def run_session(sess, saved):
    run = identity(sess)
    immutable(saved / "lauf.json", run)
    groups = head_groups(sess, saved, run)
    bench = sess.paths.bench_json
    current = torch.cuda.get_device_name(sess.device) if sess.device.type == "cuda" else str(sess.device)
    if not bench.exists() or read_json(bench)["device"] != current:
        training.bench(sess)
    timing = read_json(bench)
    if timing["config_sha256"] != sess.sha or timing["device"] != current:
        raise ValueError("Unexpected benchmark")
    devices = saved / "benchmarks.json"
    logbook = read_json(devices) if devices.exists() else {}
    logbook[current] = timing
    write_json(devices, logbook)
    rows, budgets, caps, done = {}, {}, {}, {}
    for seed in SEEDS:
        for name in ARMS:
            if name in ("A1", "A2"):
                training.train_arm(sess, seed, name)
            key = f"{seed}/{name}"
            row, meta = replay(sess, saved, run, groups, seed, name)
            rows[seed, name] = row
            if name == "A1":
                caps[key] = cap_control(meta)
                if not caps[key]["holds"]:
                    log(f"Achtung, Deckel verletzt in {key}. Größenvergleich bleibt offen.")
            else:
                b = budgets[key] = zm.budget(row, rows[seed, "A1"], meta)
                if not all(d["used"] and d["within"] for d in b.values()):
                    log(f"Achtung, Budgetabweichung in {key}. Zugehörige Kurve bleibt offen.")
            done[key] = arm_summary(row, groups)
            log(f"{len(done)}/15 ausgewertet · {key} · KA {row['ka'].mean():.5f} · "
                f"{zm.count(row)} dichte Neuronen")
            write_json(saved / "zwischenstand.json", dict(arms=done, groups=groups, budgets=budgets, caps=caps))
    log("Vergleiche Rang 8 und 16 über gepaarte Dokumente und Seeds …")
    result = summarize(rows, groups, budgets)
    if not all(v["holds"] for v in caps.values()):
        result["excluded"] = list(ARMS[1:])
        result["curves"] = {}
    result.update(caps=caps, bench=timing, benchmarks=logbook, run=run)
    write_json(saved / "ergebnisse.json", result)
    # Document-level errors, and per-head neuron rates. The bundle contains no tokens or weights.
    atomic_save_npz(saved / "messwerte.npz", **{
        f"s{s}_{a}_{k}": v for (s, a), row in rows.items() for k, v in row.items()
        if k.startswith(("kn_", "rate_")) or k == "ka"})
    return result


def run(out, saved):
    from .phasen_report import publish
    ref = reference()
    sess = training.open_run(out, "cuda")
    if sess.stamp()["pool_sha256"] != ref["pool_sha256"] or sess.cfg.eval.dense_primary != .2:
        raise ValueError("The 410M and 1.4B inputs or density thresholds differ")
    result = run_session(sess, saved)
    publish(saved, result)
    log(f"Fertig · {saved / 'bericht.md'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--saved", type=Path, required=True)
    args = parser.parse_args()
    run(args.out, args.saved)
