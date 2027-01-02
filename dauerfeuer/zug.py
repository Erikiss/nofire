"""Run the controlled Pythia experiments. See docs/zug_rueckgabe.md."""

from __future__ import annotations

import argparse
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import torch

from . import zug_measure as zm, zug_training as training
from .anker_temperatur import _arm
from .communities_io import Ledger, canonical
from .nullpunkt import DENSE_COUNTS
from .paths import RunPaths
from .utils import atomic_write_text, log, read_json, sha256_file, write_json
from .zug_report import render
from .zug_stats import SEEDS, summarize
from .zug_training_inputs import REPO, STRENGTHS, core_config, open_run

REFERENCE = ("A1", "A2", "A3", "A4r1", "A4r2", "A4r4", "A4r8")
CHECKS = REPO / "checks" / "zug"
HEAD = "899cb539395718129aa40b7a88e87bad0132c3430d37068ebd230fbf4ccd0ea8"


def predictions():
    ledger = Ledger(CHECKS)
    if ledger.head != HEAD or [r["event"] for r in ledger.entries] != [f"V{i}" for i in range(33, 40)]:
        raise ValueError("Wrong prediction chain")
    return {r["event"]: r["data"]["prediction"] for r in ledger.entries}


def inventory(root, backup):
    """The same archive that supplied A1 also supplies the paired comparison arms."""
    inputs = read_json(root / "training_inputs.json")
    grid = RunPaths.make(backup, core_config().name)
    files = dict(inputs["grid"])
    for seed in SEEDS:
        for name in REFERENCE:
            for file in (grid.weights(seed, name), grid.eval_json(seed, name), grid.eval_npz(seed, name)):
                files.setdefault(file.relative_to(backup).as_posix(), None)
    for path, expected in files.items():
        actual = sha256_file(backup / path)
        if expected and expected != actual:
            raise ValueError(f"Changed grid file: {path}")
        files[path] = actual
    manifest = "".join(f"{digest}  {path}\n" for path, digest in sorted(files.items()))
    target = root / "hauptdateien.sha256"
    if target.exists() and target.read_text() != manifest:
        raise ValueError("Changed grid since the first inventory")
    atomic_write_text(target, manifest)
    return grid


def _identity(root, sess):
    src = Path(__file__).parent
    code = {p.relative_to(src).as_posix(): sha256_file(p) for p in src.rglob("*.py")}
    device = torch.cuda.get_device_name(sess.device) if sess.device.type == "cuda" else str(sess.device)
    return dict(code=sha256(canonical(code)).hexdigest(), transformers=version("transformers"),
                archive=sha256_file(root / "hauptdateien.sha256"), inputs=sha256_file(root / "training_inputs.json"),
                torch=str(torch.__version__), device=device, predictions=HEAD, config=sess.sha)


def replay_grid(root, sess, grid, seed, name, identity):
    digest = sess.pool.manifest["content_sha256"]["eval_docs"]
    folded, _, _, _ = _arm(grid, core_config(), seed, name, sess.adapter.geometry, sess.device, digest)
    folder = root / "messung" / "core" / str(seed) / name
    values = zm.replay(sess, folded, folder, dict(identity, seed=seed, grid=name), split=name == "A1")
    zm.verify_grid(values, grid.eval_npz(seed, name))
    if name == "A2" and [int(values[f"dense_{s}"].sum()) for s in zm.SIDES] != DENSE_COUNTS[seed]:
        raise ValueError("Wrong reference density in archived A2")
    return values


def _record(root, sess, seed, name, identity, rows, budgets):
    log(f"{sess.cfg.name} replay seed {seed}, {name}")
    folded, meta = zm.trained(sess, seed, name)
    path = root / "messung" / sess.cfg.name / str(seed) / name
    inputs = dict(identity, seed=seed, arm=name, weights=sha256_file(sess.paths.weights(seed, name)),
                  meta=sha256_file(sess.paths.arm_meta(seed, name)))
    values = zm.replay(sess, folded, path, inputs, links=name in STRENGTHS)
    rows[seed, name] = values
    budgets[f"{seed}/{name}"] = zm.budget(values, rows[seed, "A1"], meta)
    return values


def run_part(root, sess, part, grid, rows, budgets, controls):
    """Check every seed of the known answer before training the rest of this grid."""
    identity = _identity(root, sess)
    path = root / f"lauf_{part}.json"
    if path.exists() and read_json(path) != identity:
        raise ValueError("Changed environment, code or inputs. Resume the original run or use a fresh output root.")
    write_json(path, identity)
    control = training.CONTROLS[sess.cfg.name]
    for seed in sess.cfg.seeds:
        if part == "punkt":
            for name in ("A1", "A2"):
                key = "A1" if name == "A1" else "A2_alt"
                rows[seed, key] = replay_grid(root, sess, grid, seed, name, identity)
        reference = rows[seed, "A2_alt" if part == "punkt" else "P0"]
        training.train_arm(sess, seed, control)
        observed = _record(root, sess, seed, control, identity, rows, budgets)
        label = f"{seed}/{control}"
        controls[label] = zm.check_control(observed, reference, label)
        log(f"Passed {label}: {controls[label]}")
    for seed in sess.cfg.seeds:
        if part == "punkt":
            for name in REFERENCE[2:]:
                rows[seed, name] = replay_grid(root, sess, grid, seed, name, identity)
        training.train_seed(sess, seed)
        for arm in sess.cfg.arms:
            if arm.name != control:
                _record(root, sess, seed, arm.name, identity, rows, budgets)


def cpu_result():
    cpu = read_json(CHECKS / "teil1.json")
    if cpu["ledger"] != HEAD:
        raise ValueError("CPU results were not bound to V33–V39")
    if cpu["seeds_sha256"] != sha256_file(CHECKS / "teil1_seeds.json"):
        raise ValueError("Changed CPU trials")
    return cpu


def report(root, result):
    cpu = cpu_result()
    result["predictions"].update(cpu["predictions"])
    result["cpu"] = list(cpu["decisions"])
    result["cpu_sha256"] = cpu["seeds_sha256"]
    if (root / "teil1.json").is_file():
        merged = read_json(root / "teil1.json")
        if merged.get("source_sha256") == cpu["seeds_sha256"]:
            if (merged["ledger"] != HEAD or merged["predictions"] != cpu["predictions"] or
                    merged["pending"] or merged["seeds_sha256"] != sha256_file(root / "teil1_seeds.json")):
                raise ValueError("Changed or incomplete PC supplement")
            result["supplement_sha256"] = merged["seeds_sha256"]
            result["cpu"].append("Alle K-Stufen mit je fünf Seeds stehen in [Teil 1](teil1.md).")
    result["ledger"] = HEAD
    result["references"] = read_json(root / "training_inputs.json")
    result["grid_sha256"] = sha256_file(root / "hauptdateien.sha256")
    write_json(root / "ergebnisse.json", result)
    atomic_write_text(root / "bericht.md", render(result, predictions()))


def run(out, backup, part, device):
    predictions()
    root = out / "explorativ" / "zug"
    grid = inventory(root, backup)
    if part == "inputs":
        return
    if part == "zug" and not (root / "ergebnisse.json").is_file():
        raise ValueError("Run punkt first or choose both")
    cpu_result()
    rows, budgets, controls, timing = {}, {}, {}, {}
    for which in ("punkt", "zug"):
        sess = open_run(out, which, device)
        gpu = torch.cuda.get_device_name(sess.device) if sess.device.type == "cuda" else str(sess.device)
        if not sess.paths.bench_json.exists() or read_json(sess.paths.bench_json)["device"] != gpu:
            training.bench(sess)
        bench = read_json(sess.paths.bench_json)
        if bench["config_sha256"] != sess.sha:
            raise ValueError("Wrong bench config")
        timing[which] = {k: bench[k] for k in ("device", "steps_timed", "hours_per_seed", "hours_total")}
        run_part(root, sess, which, grid, rows, budgets, controls)
        del sess
        if which == "zug" or part != "zug":
            result = summarize(rows, budgets, controls)
            result["bench"] = dict(timing)
            report(root, result)
            log(f"Report: {root / 'bericht.md'}")
        if part == "punkt":
            break


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--grid-root", type=Path, required=True)
    p.add_argument("--part", choices=("inputs", "punkt", "zug", "both"), default="both")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    run(args.out, args.grid_root, args.part, args.device)


if __name__ == "__main__":
    main()
