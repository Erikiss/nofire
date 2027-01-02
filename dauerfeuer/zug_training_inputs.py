"""Read-only validation of the archived grid and isolation of the new training runs."""

from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
import shutil

from . import data, train
from .config import ExperimentCfg, load_config
from .paths import DATA_ROOT_ENV, RunPaths
from .pool import EVAL_DOCS_FILE, MANIFEST_FILE, STREAM_VAL_FILE, TRAIN_FILE
from .session import Session, config_sha, data_tag, open_session
from .utils import log, read_json, sha256_file, write_json

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "configs"
HEADS = REPO / "checks" / "charakterisierung" / "heads.json"
CORE_SHA = "eeab6cee3fe79e4d92dd7f662a06ec28821708cde3eccef35018f7185aa99313"
# Verified against the original seed 0 A1 weights and a fresh format-2 rebuild.
CORE_STREAM_SHA = "0f22c2e4a28e03fa8f21c1973ef53de910cb00439d8ee9408a2dde2b29c4ed58"
STRENGTHS = {f"L{x:g}": x for x in (0., .01, .03, .1, .3, 1., 3., 10.)}
POOL_FILES = dict(train=TRAIN_FILE, stream_val=STREAM_VAL_FILE, eval_docs=EVAL_DOCS_FILE)


def core_config() -> ExperimentCfg:
    cfg = load_config(CONFIGS / "pythia410m_core.yaml")
    if config_sha(cfg) != CORE_SHA:
        raise ValueError("Main grid config_sha256 differs from docs/nachtrag.md")
    return cfg


def config(part: str) -> ExperimentCfg:
    """Arm names encode lambda, so every strength is bound by the ordinary config hash."""
    core = core_config()
    names = {"punkt": ["P0", "P1", "P2", "P4", "P8", "A2"], "zug": list(STRENGTHS)}
    name = f"pythia410m_{part}"
    if part not in names:
        raise ValueError(f"Unknown experiment: {part}")
    cfg = load_config(CONFIGS / f"{name}.yaml")
    if (cfg.name != name or cfg.pilot is not None or cfg.design.kind != "exploratory"
            or any(getattr(cfg, k) != getattr(core, k) for k in ("model", "data", "train", "eval"))
            or cfg.seeds != (core.seeds if part == "punkt" else [0])
            or [a.name for a in cfg.arms] != names[part]):
        raise ValueError(f"Unexpected plan for {name}")
    for arm in cfg.arms:
        expected = replace(core.arm("A2"), name=arm.name, role=arm.role, lr_scale=3., cap_coef=1.,
                           static_bias=arm.name != "A2", budget_from=f"{core.name}:A1",
                           dense_rank=int(arm.name[1:]) if arm.name.startswith("P") else 0)
        if arm != expected:
            raise ValueError(f"Unexpected budget recipe for {arm.name}")
    return cfg


def _check_seed(grid: RunPaths, cfg: ExperimentCfg, seed: int, manifest: dict) -> list[Path]:
    """Check both metadata records, the A1 header and the A1 tensor hash saved by A2."""
    weight = grid.weights(seed, "A1")
    stamp = dict(experiment=cfg.name, config_sha256=config_sha(cfg), seed=seed,
                 steps=cfg.training_steps(), pool_sha256=manifest["content_sha256"],
                 pool_fingerprint=manifest["fingerprint"], trainer_format=train.TRAINER_FORMAT)
    expected = train._metadata_identity(dict(stamp, arm="A1"))
    if train._differing(train._weights_metadata(weight), expected):
        raise ValueError(f"Wrong A1 weight metadata: {weight}")
    for name in ("A1", "A2"):
        path = grid.arm_meta(seed, name)
        meta = read_json(path)
        spec = replace(cfg.arm(name), lr_scale=3., cap_coef=1.)
        if (train._differing(meta, dict(stamp, arm=name, arm_spec=asdict(spec), cap_coef=1.))
                or meta.get("diverged") or meta.get("not_trained")
                or train._differing(meta["settings"], dict(lr_factor=3., coef=1.))
                or meta["lr"] != dict(matrices=cfg.train.lr * 3, vectors=cfg.train.lr * 3,
                                      thresholds=cfg.train.lr_threshold * 3)):
            raise ValueError(f"Expected complete recipe C with factor 3 and coefficient 1: {path}")
    budget = meta["budget"]
    if budget["source"] != "A1" or budget["source_weights_sha256"] != train._weights_sha256(weight):
        raise ValueError(f"Original A2 used other A1 weights for seed {seed}")
    return [weight, grid.arm_meta(seed, "A1"), grid.arm_meta(seed, "A2")]


def _root(out: Path) -> Path:
    root = Path(out) / "explorativ" / "zug"
    if RunPaths.make(root, "pythia410m_punkt").data_root != root / "data":
        raise ValueError(f"Unset {DATA_ROOT_ENV} to keep the rebuilt pool under {root}")
    return root


def core_pool_hashes() -> dict[str, str]:
    """The characterization used a packed stream. The grid uses one window per document."""
    shared = read_json(HEADS)["pool_sha256"]
    return dict(train=shared["train"], eval_docs=shared["eval_docs"], stream_val=CORE_STREAM_SHA)


def _pool_hashes(cfg, root):
    pool = root / "data" / data_tag(cfg)
    data.check_pool(cfg, pool)
    expected = core_pool_hashes()
    if (read_json(pool / MANIFEST_FILE)["content_sha256"] != expected
            or {k: sha256_file(pool / f) for k, f in POOL_FILES.items()} != expected):
        raise ValueError("Token arrays disagree with the manifest or the pinned format-2 grid")
    return expected


def _snapshot(cfg):
    from huggingface_hub import hf_hub_download
    from .anker_model import TOKENIZERS, pin

    name, revision, digest = pin("main")
    if (cfg.model.name, cfg.model.revision) != (name, revision):
        raise ValueError("Unexpected model revision")
    names = ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "model.safetensors")
    hashes = {f: sha256_file(hf_hub_download(name, f, revision=revision, local_files_only=True)) for f in names}
    if hashes["model.safetensors"] != digest or hashes["tokenizer.json"] != TOKENIZERS["main"]:
        raise ValueError("Wrong Pythia snapshot")
    return hashes


def prepare_data(out: Path, grid_root: Path) -> dict:
    """Rebuild from the local HF cache. Never write into the source tree."""
    from huggingface_hub.constants import HF_HUB_OFFLINE

    if not HF_HUB_OFFLINE:
        raise ValueError("Cache the pinned dataset and snapshot first, then set HF_HUB_OFFLINE=1")
    root, grid_root = _root(out), Path(grid_root)
    cfg = core_config()
    grid = RunPaths.make(grid_root, cfg.name)
    manifest_path = grid_root / "pools_ohne_training" / data_tag(cfg) / MANIFEST_FILE
    if not manifest_path.exists():
        manifest_path = grid_root / "data" / data_tag(cfg) / MANIFEST_FILE
    data.check_pool(cfg, manifest_path.parent)
    manifest = read_json(manifest_path)
    if manifest["content_sha256"] != core_pool_hashes():
        raise ValueError("Grid manifest differs from the pinned format-2 token pool")
    sources = [manifest_path]
    for seed in cfg.seeds:
        sources.extend(_check_seed(grid, cfg, seed, manifest))
    files = {p.relative_to(grid_root).as_posix(): sha256_file(p) for p in sources}
    inputs = dict(grid=files, core_sha256=config_sha(cfg), heads_sha256=sha256_file(HEADS),
                  model=_snapshot(cfg), files=manifest["files"], pool_sha256=manifest["content_sha256"])
    receipt = root / "training_inputs.json"
    if receipt.exists() and read_json(receipt) != inputs:
        raise ValueError("Training inputs changed since preparation")
    # train._prepare_budgets resolves its source relative to the experiment output root.
    for src in sources[1:]:
        if src.parent.name != "A1":
            continue
        rel = src.relative_to(grid_root)
        dest = root / rel
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            temp = dest.with_suffix(dest.suffix + ".tmp")
            shutil.copyfile(src, temp)
            temp.replace(dest)
        if sha256_file(dest) != files[rel.as_posix()]:
            raise ValueError(f"A1 copy differs from archive: {rel}")
    data.run_prepare_data(config("punkt"), root, force=True)
    rebuilt = read_json(root / "data" / data_tag(cfg) / MANIFEST_FILE)
    if any(rebuilt.get(k) != v for k, v in manifest.items() if k != "provenance"):
        raise ValueError("Rebuilt token manifest differs from archive")
    _pool_hashes(cfg, root)
    write_json(receipt, inputs)
    log(f"Checked grid, A2 recipe and rebuilt token pool. SHA-256: {receipt}")
    return inputs


def open_run(out: Path, part: str, device: str = "cuda") -> Session:
    """Verify the actual bytes again, including a possibly resumed session."""
    from huggingface_hub.constants import HF_HUB_OFFLINE

    if not HF_HUB_OFFLINE:
        raise ValueError("Resume with HF_HUB_OFFLINE=1 and the pinned snapshot in the cache")
    root, cfg = _root(out), config(part)
    inputs = read_json(root / "training_inputs.json")
    if (inputs["core_sha256"] != CORE_SHA or inputs["heads_sha256"] != sha256_file(HEADS)
            or inputs["model"] != _snapshot(cfg) or inputs["pool_sha256"] != _pool_hashes(cfg, root)):
        raise ValueError("Changed model, corpus or grid")
    grid = RunPaths.make(root, "pythia410m_core")
    for seed in cfg.seeds:
        for p in (grid.weights(seed, "A1"), grid.arm_meta(seed, "A1")):
            if sha256_file(p) != inputs["grid"][p.relative_to(root).as_posix()]:
                raise ValueError(f"Changed A1: {p}")
    return open_session(cfg, root, device)
