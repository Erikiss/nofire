"""Pythia-1.4B. Use the ordinary two-phase trainer and a fresh, seed-local A1."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from . import data, train
from .config import ExperimentCfg, load_config
from .laesion_scaling import MODELS
from .paths import DATA_ROOT_ENV, RunPaths
from .session import Session, open_session
from .utils import log, write_json
from .zug_training_inputs import CONFIGS, _pool_hashes, core_config

NAME = "pythia14b_phasen"
ARMS = ("A1", "A2", "P0", "P8", "P16")


def config() -> ExperimentCfg:
    core = core_config()
    cfg = load_config(CONFIGS / f"{NAME}.yaml")
    model = replace(core.model, name="EleutherAI/pythia-1.4b", revision=MODELS["1.4b"][0])
    if (cfg.name != NAME or cfg.model != model or cfg.design.kind != "exploratory" or cfg.pilot is not None
            or any(getattr(cfg, key) != getattr(core, key) for key in ("seeds", "data", "train", "eval"))
            or tuple(a.name for a in cfg.arms) != ARMS):
        raise ValueError("Unexpected Pythia-1.4B experiment plan")
    for arm in cfg.arms:
        source = core.arm("A1" if arm.name == "A1" else "A2")
        expected = replace(source, name=arm.name, role=arm.role, lr_scale=3., cap_coef=1.,
                           static_bias=arm.name.startswith("P"), dense_rank={"P8": 8, "P16": 16}.get(arm.name, 0))
        if arm != expected:
            raise ValueError(f"Unexpected recipe for {arm.name}")
    return cfg


def open_run(out: Path, device: str = "cuda") -> Session:
    """Use the verified local HF cache. Fingerprints differ by model, token bytes must match."""
    from huggingface_hub.constants import HF_HUB_OFFLINE

    if not HF_HUB_OFFLINE:
        raise ValueError("Prepare the cache first and set HF_HUB_OFFLINE=1")
    out, cfg = Path(out), config()
    if RunPaths.make(out, cfg.name).data_root != out / "data":
        raise ValueError(f"Unset {DATA_ROOT_ENV} to keep the token pool local")
    log("Prüfe den Token-Pool oder baue ihn aus dem lokalen Cache auf …")
    data.run_prepare_data(cfg, out)
    _pool_hashes(cfg, out)
    log("Trainings-, Validierungs- und Testdaten stimmen mit Pythia-410M überein. Lade Pythia-1,4B …")
    sess = open_session(cfg, out, device)
    g = sess.adapter.geometry
    if (g.layer, g.n_layers, g.n_q_heads, g.n_k_heads, g.d_head, g.d_model) != (10, 24, 16, 16, 128, 2048):
        raise ValueError("Unexpected Pythia-1.4B geometry")
    return sess


def bench(sess: Session, steps: int = 20) -> dict:
    """Standard extrapolation. The four budget arms share a single frozen prefix."""
    result = train.benchmark(sess, steps)
    hours = result["hours_phase1_per_seed"] + result["hours_phase2_per_seed"]
    result.update(hours_per_seed=hours, hours_total=hours * len(sess.cfg.seeds))
    if sess.device.type != "cuda":
        result["peak_memory_bytes"] = None
    write_json(sess.paths.bench_json, result)
    log(f"{result['device']}, Training geschätzt {hours:.2f} h je Seed, {result['hours_total']:.2f} h insgesamt. "
        "Die vier Budgetarme sind mit dem Aufwand von A1 angesetzt. Ohne Vorbereitung, Sicherung und Messung.")
    return result


def train_arm(sess: Session, seed: int, name: str) -> None:
    """Train or resume the requested arm's entire phase. A1 must finish before the budget group."""
    if seed not in sess.cfg.seeds or name not in ARMS:
        raise ValueError(f"Unplanned arm or seed {seed}/{name}")
    phase = sess.cfg.arm(name).phase
    if phase == 2:
        if not sess.paths.train_done(seed, 1).is_file():
            raise RuntimeError(f"Train A1 first for seed {seed}")
        # The default trainer discards stale phase 2 products. Preserve them for inspection instead.
        stale = train._stale_phase2(sess, seed, train._source_hashes(sess, seed))
        if stale:
            raise RuntimeError(f"Changed budget source for seed {seed}: {stale}")
    status = train.run_training(sess, seeds=[seed], phases=[phase])
    if status["diverged"] or status["not_trained"]:
        raise RuntimeError(f"Incomplete phase {phase} for seed {seed}: {status}")
