"""Experiment configuration (YAML -> dataclasses, strict about unknown keys).

Nothing in here is a guessed path or dataset name: dataset ids and file names in the
shipped configs were verified against the Hugging Face hub (see docs/quellenpruefung.md);
everything that is an assumption about the original recipe is listed in
docs/entscheidungen.md and repeated as a comment in the config files.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    pass


def _build(cls, data: dict[str, Any], where: str):
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ConfigError(f"{where}: expected a mapping, got {type(data).__name__}")
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise ConfigError(f"{where}: unknown keys {sorted(unknown)} (allowed: {sorted(names)})")
    return cls(**data)


@dataclass
class ArmSpec:
    """One trained replacement of the query and key maps of a layer."""

    name: str
    activation: str = "relu"  # "relu" | "identity" (identity = linear refit control)
    extra_neurons: int = 0  # randomly initialised neurons on top of 2 * d_head (capacity control)
    init: str = "ica_quantile"  # "ica_quantile" | "ica_identity" | "random"
    rate_cap: float | None = 0.07  # per-neuron firing-rate cap; None = no per-neuron cap
    budget_from: str | None = None  # arm whose realised mean firing rates are this arm's budget
    static_bias: bool = False  # learned constant vector added to q and to k
    dense_rank: int = 0  # rank of a linear map from x added to q and to k
    k_pin: bool = True  # standardise key pre-activations per neuron (batch stats + EMA)
    q_pin: bool = False
    init_rate: float | None = None  # firing rate targeted by the quantile init (default: 0.07)
    budget_ramp_frac: float = 0.0  # anneal the budget from the initial rate to its target over this
    #                                fraction of the steps (used when starting dense, "from above")
    lr_scale: float = 1.0  # multiplier on train.lr / train.lr_vec for this arm (pilot runs)
    cap_coef: float | None = None  # overrides train.cap_coef for this arm (pilot runs)
    role: str = ""  # free text shown in reports

    def __post_init__(self) -> None:
        if self.activation not in ("relu", "identity"):
            raise ConfigError(f"arm {self.name}: activation must be relu or identity")
        if self.init not in ("ica_quantile", "ica_identity", "random"):
            raise ConfigError(f"arm {self.name}: unknown init {self.init!r}")
        if self.rate_cap is not None and not (0.0 < self.rate_cap < 1.0):
            raise ConfigError(f"arm {self.name}: rate_cap must be in (0, 1)")
        if self.rate_cap is not None and self.budget_from is not None:
            raise ConfigError(f"arm {self.name}: use either rate_cap or budget_from, not both")
        if self.dense_rank < 0 or self.extra_neurons < 0:
            raise ConfigError(f"arm {self.name}: dense_rank and extra_neurons must be >= 0")
        if self.activation == "identity" and (self.rate_cap is not None or self.budget_from is not None):
            raise ConfigError(f"arm {self.name}: the linear control has no firing rate to constrain")
        if not (0.0 <= self.budget_ramp_frac < 1.0):
            raise ConfigError(f"arm {self.name}: budget_ramp_frac must be in [0, 1)")
        if self.budget_ramp_frac > 0 and self.budget_from is None:
            raise ConfigError(f"arm {self.name}: budget_ramp_frac needs budget_from")
        if self.lr_scale <= 0:
            raise ConfigError(f"arm {self.name}: lr_scale must be positive")
        if self.activation == "identity" and self.init != "random":
            raise ConfigError(f"arm {self.name}: the linear control must start from init=random "
                              "(an ICA start would already be the exact native map)")

    @property
    def phase(self) -> int:
        """Arms with a budget are trained after the arm that defines it."""
        return 2 if self.budget_from else 1

    @property
    def target_init_rate(self) -> float:
        if self.init_rate is not None:
            return self.init_rate
        return self.rate_cap if self.rate_cap is not None else 0.07

    @property
    def has_dense_path(self) -> bool:
        return self.static_bias or self.dense_rank > 0


@dataclass
class ModelCfg:
    name: str  # Hugging Face model id
    layer: int  # 0-indexed transformer block whose Q/K maps are replaced
    revision: str | None = None  # Hugging Face revision (e.g. a Pythia training checkpoint "step98000")


@dataclass
class DataCfg:
    dataset: str  # Hugging Face dataset id
    train_files: list[str] = field(default_factory=list)  # files of the training stream
    eval_files: list[str] = field(default_factory=list)  # files with held-out documents
    revision: str | None = None  # dataset revision (commit hash) the file listing was verified at
    text_column: str = "text"
    separator_token: str | None = None  # token placed between documents of a packed stream
    #                                     (default: the tokenizer's EOS token)
    streaming: bool = False  # read the files over HTTP instead of downloading them (smoke test)
    allow_short: bool = False  # accept a smaller pool if the source runs out (smoke test only)
    seq_len: int = 1024
    train_tokens: int = 100_000_000  # tokens in the training pool (one pass = one run)
    stream_val_seqs: int = 256  # held-out packed-stream sequences (rates/budget, regressions)
    eval_docs: int = 200  # held-out documents for KL, credit and bootstrap
    eval_min_tokens: int = 2048  # documents must be at least this long (allows shifted windows)
    eval_offsets: list[int] = field(default_factory=lambda: [0, 512, 1024])  # window starts in a document
    tag: str = ""  # sub-directory name for the prepared pool (default: derived)

    def __post_init__(self) -> None:
        if max(self.eval_offsets) + self.seq_len > self.eval_min_tokens:
            raise ConfigError("data: eval_min_tokens must cover max(eval_offsets) + seq_len")
        if 0 not in self.eval_offsets:
            raise ConfigError("data: eval_offsets must contain 0 (document start is the primary window)")


@dataclass
class TrainCfg:
    batch_seqs: int = 16  # sequences per step (x seq_len tokens = the global batch of the rate cap)
    lr: float = 1e-3  # AdamW learning rate for matrices
    lr_vec: float | None = None  # learning rate for biases / gains / static bias (default: lr)
    betas: tuple[float, float] = (0.9, 0.99)
    weight_decay: float = 0.0
    warmup_frac: float = 0.02
    decay_start_frac: float = 0.75  # flat until here, then rsqrt decay times (1 - sqrt(u)) cooldown
    w_pattern: float = 1.0  # weight of KL(native pattern || replacement pattern)
    w_output: float = 1.0  # weight of the normalised error of the attention block output
    cap_coef: float = 10.0  # coefficient of the firing-rate hinge (see docs/entscheidungen.md)
    retract: bool = True  # keep per-head Frobenius norms of encoder / decoder at their initial value
    grad_clip: float | None = 1.0
    prefix_autocast: str = "bfloat16"  # dtype of the frozen prefix on GPU ("float32" disables autocast)
    calib_seqs: int = 128  # sequences used for ICA, quantile thresholds and gains
    calib_min_pos: int = 16  # positions below this are skipped for calibration statistics
    ckpt_every: int = 250  # steps between checkpoints
    log_every: int = 50
    optimizer: str = "adamw"  # "adamw" | "normuonh" (experimental, see dauerfeuer/optim.py)
    max_steps: int | None = None  # stop early (smoke tests); default: one pass over the pool
    pin_momentum: float = 0.05

    def __post_init__(self) -> None:
        self.betas = tuple(self.betas)  # type: ignore[assignment]
        if self.optimizer not in ("adamw", "normuonh"):
            raise ConfigError("train.optimizer must be adamw or normuonh")
        if self.prefix_autocast not in ("bfloat16", "float16", "float32"):
            raise ConfigError("train.prefix_autocast must be bfloat16, float16 or float32")


@dataclass
class EvalCfg:
    batch_docs: int = 8
    link_min_weight: float = 0.30  # strong link: native attention weight >= this ...
    link_min_query_pos: int = 32  # ... at a query position >= this ...
    link_exclude_key0: bool = True  # ... onto a key position > 0 (position 0 = sink)
    dense_thresholds: list[float] = field(default_factory=lambda: [0.10, 0.20, 0.50])
    dense_primary: float = 0.20
    early_pos_edges: list[int] = field(default_factory=lambda: [32, 128])  # strata [0,32) [32,128) [128,T)
    max_links_per_head_doc: int = 400  # cap on stored per-link records (all links enter the averages)
    neighbor_sets: int = 40  # random sparse-neuron sets per dense block (neighbour control)
    neighbor_sets_logits: int = 10  # of those, how many also get a full-model (next-token) measurement
    neighbor_credit_tol: float = 0.10  # relative tolerance when matching total credit
    rrr_ranks: list[int] = field(default_factory=lambda: [1, 2, 4, 8])
    rrr_ridge: float = 1e-6  # relative ridge of the reduced-rank regression
    cluster_cos: float = 0.9  # decoder cosine above which neurons count as one "shard cluster"
    noise_batch_sizes: list[int] = field(default_factory=lambda: [8, 5])  # two batch compositions
    max_link_records: int = 1_500_000  # per-link records kept per arm (aggregates use all links)
    link_chunk: int = 256  # links per chunk in the pair-credit computation
    block_docs: int = 48  # documents for the logit-block analysis and the subspace comparison
    char_docs: int = 64  # documents for the native head characterisation
    paircheck_links: int = 200  # strong links probed by the pair-vs-co-activation control
    paircheck_resamples: int = 8  # counterfactual tokens per probed link
    bootstrap_reps: int = 10_000
    bootstrap_seed: int = 0

    def __post_init__(self) -> None:
        if self.dense_primary not in self.dense_thresholds:
            raise ConfigError("eval.dense_primary must be one of eval.dense_thresholds")


@dataclass
class ExperimentCfg:
    name: str
    model: ModelCfg
    data: DataCfg
    arms: list[ArmSpec]
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2])
    train: TrainCfg = field(default_factory=TrainCfg)
    eval: EvalCfg = field(default_factory=EvalCfg)
    notes: str = ""

    def arm(self, name: str) -> ArmSpec:
        for a in self.arms:
            if a.name == name:
                return a
        raise KeyError(name)

    def arms_in_phase(self, phase: int) -> list[ArmSpec]:
        return [a for a in self.arms if a.phase == phase]

    def validate(self) -> None:
        names = [a.name for a in self.arms]
        if len(set(names)) != len(names):
            raise ConfigError("arm names must be unique")
        for a in self.arms:
            if a.budget_from is not None:
                if a.budget_from not in names:
                    raise ConfigError(f"arm {a.name}: budget_from={a.budget_from!r} is not an arm")
                if self.arm(a.budget_from).phase != 1:
                    raise ConfigError(f"arm {a.name}: budget source must be a phase-1 arm")
        if len(set(self.seeds)) != len(self.seeds):
            raise ConfigError("seeds must be unique")


def load_config(path: str | Path) -> ExperimentCfg:
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    allowed = {f.name for f in dataclasses.fields(ExperimentCfg)}
    unknown = set(raw) - allowed
    if unknown:
        raise ConfigError(f"{path}: unknown top-level keys {sorted(unknown)}")
    for key in ("name", "model", "data", "arms"):
        if key not in raw:
            raise ConfigError(f"{path}: missing required key {key!r}")
    cfg = ExperimentCfg(
        name=raw["name"],
        model=_build(ModelCfg, raw["model"], "model"),
        data=_build(DataCfg, raw["data"], "data"),
        arms=[_build(ArmSpec, a, f"arms[{i}]") for i, a in enumerate(raw["arms"])],
        seeds=list(raw.get("seeds", [0, 1, 2])),
        train=_build(TrainCfg, raw.get("train"), "train"),
        eval=_build(EvalCfg, raw.get("eval"), "eval"),
        notes=raw.get("notes", ""),
    )
    cfg.validate()
    return cfg


def config_to_dict(cfg: ExperimentCfg) -> dict[str, Any]:
    return dataclasses.asdict(cfg)
