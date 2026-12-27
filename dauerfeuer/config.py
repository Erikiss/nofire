"""Experiment configuration (YAML -> dataclasses, strict about unknown keys).

Nothing in here is a guessed path or dataset name: dataset ids and file names in the
shipped configs were verified against the Hugging Face hub (see docs/quellenpruefung.md);
everything that is an assumption about the original recipe is listed in
docs/entscheidungen.md and repeated as a comment in the config files.

Every rejection is a ``ConfigError`` (a ``ValueError``) whose message names the key.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    pass


# Ranks of the dense path the analysis knows (``endpoints.RANKS``; tests/test_configs.py checks
# that the two agree): design.path takes the ranks > 0, design.capacity all of them.
DESIGN_RANKS = (0, 1, 2, 4, 8)
# What a design belongs to (``DesignCfg.kind``): the confirmatory grid, the calibration, an
# exploratory experiment (docs/praeregistrierung.md, section 9), the smoke test.
DESIGN_KINDS = ("main_grid", "calibration", "exploratory", "smoke")
# Sizes of DataCfg: integers when the DataCfg is built, >= 1 in a valid config.
DATA_SIZES = ("seq_len", "train_tokens", "stream_val_seqs", "eval_docs", "eval_min_tokens")
# The switches of the decision rule (RuleCfg; docs/praeregistrierung.md, section 13): per key the
# allowed values, the default ("Vorgabe") first.  The rule code takes the same keys and values
# (endpoints.RULE_DEFAULTS, endpoints.normalise_rule; tests/test_configs.py checks that they agree).
RULE_VALUES = {
    "seed_criterion": ("wortlaut_plus", "vorzeichen_t"),
    "sesoi": ("an", "wortlaut"),
    "uncovered_blocks": ("nicht_erfuellt", "vorbehalt"),
    "block_path": ("vorbehalt", "bedingung"),
    "negative_gap_lock": ("belegt", "jeder_seed"),
}
# Top-level keys of a ``budgets.json`` besides the budget sources (train.py writes the stamp of
# the session, the training identity and these): an arm whose name is one of them cannot be a
# budget source.
RESERVED_BUDGET_KEYS = ("experiment", "config_sha256", "pool_sha256", "pool_fingerprint", "provenance",
                        "student_format", "settings_sha256", "trainer_format", "seed", "n_tokens", "weights_sha256",
                        "matmul_tf32")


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


def _need(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _int_list(value: Any, key: str, allow_empty: bool = False) -> list[int]:
    """``value`` as a list of distinct integers (a ``ConfigError`` naming ``key`` otherwise)."""
    _need(isinstance(value, (list, tuple)) and all(_is_int(v) for v in value),
          f"{key} must be a list of integers, got {value!r}")
    _need(allow_empty or len(value) > 0, f"{key} must not be empty")
    _need(len(set(value)) == len(value), f"{key} must not name an entry twice, got {list(value)}")
    return list(value)


def budget_source(text: str) -> tuple[str | None, str]:
    """``(experiment, arm)`` of a ``budget_from`` value: ``(None, arm)`` for an arm of the same
    config, ``(experiment, arm)`` for ``"<experiment>:<arm>"`` (the trained arm of another
    experiment under the same output root, same seed)."""
    if ":" not in text:
        return None, text
    experiment, _, arm = text.partition(":")
    return experiment, arm


@dataclass
class ArmSpec:
    """One trained replacement of the query and key maps of a layer."""

    name: str
    activation: str = "relu"  # "relu" | "identity" (identity = linear refit control)
    extra_neurons: int = 0  # randomly initialised neurons on top of 2 * d_head (capacity control)
    init: str = "ica_quantile"  # "ica_quantile" | "ica_identity" | "random"
    rate_cap: float | None = 0.07  # per-neuron firing-rate cap; None = no per-neuron cap
    # arm whose realised mean firing rates per head are this arm's budget: an arm of this config, or
    # "<experiment>:<arm>", the trained arm of another experiment under the same output root (same seed)
    budget_from: str | None = None
    # "equal": the mean rate of each head is held AT its budget (two-sided hinge, docs/praeregistrierung.md,
    # section "Aufbau"); "max": at most the budget (one-sided). Only meaningful with budget_from.
    budget_mode: str = "equal"
    static_bias: bool = False  # learned constant vector added to q and to k
    dense_rank: int = 0  # rank of a linear map from x added to q and to k
    k_pin: bool = True  # standardise key pre-activations per neuron (batch stats + EMA)
    q_pin: bool = False
    # every side without pinning reads x - (mean of the calibration inputs) (init_ica.build_student);
    # false: both sides keep a zero centre and read x (docs/praeregistrierung.md, sections 2 and 13)
    center_inputs: bool = True
    init_rate: float | None = None  # firing rate targeted by the quantile init (default: 0.07)
    budget_ramp_frac: float = 0.0  # anneal the budget from the initial rate to its target over this
    #                                fraction of the steps (used when starting dense, "from above")
    # multiplier on train.lr / train.lr_vec / train.lr_threshold and hinge coefficient of this arm; a config with a pilot
    # leaves both alone (the pilot chooses them per family, train.resolve_settings)
    lr_scale: float = 1.0
    cap_coef: float | None = None  # overrides train.cap_coef for this arm
    seeds: list[int] | None = None  # seeds this arm is trained for (None: every seed of the config)
    role: str = ""  # free text shown in reports

    def __post_init__(self) -> None:
        where = f"arms[{self.name}]"
        _need(isinstance(self.name, str) and self.name != "", f"arm name must be a non-empty string, got {self.name!r}")
        _need(self.activation in ("relu", "identity"), f"{where}.activation must be relu or identity")
        _need(self.init in ("ica_quantile", "ica_identity", "random"), f"{where}.init: unknown init {self.init!r}")
        _need(self.rate_cap is None or (_is_number(self.rate_cap) and 0.0 < self.rate_cap < 1.0),
              f"{where}.rate_cap must be in (0, 1) or null")
        _need(self.rate_cap is None or self.budget_from is None,
              f"{where}: use either rate_cap or budget_from, not both")
        if self.budget_from is not None:
            _need(isinstance(self.budget_from, str) and self.budget_from != "",
                  f"{where}.budget_from must be an arm name or \"<experiment>:<arm>\"")
            experiment, arm = budget_source(self.budget_from)
            _need(experiment is None or (experiment != "" and arm != "" and ":" not in arm),
                  f"{where}.budget_from={self.budget_from!r}: an external budget source is \"<experiment>:<arm>\"")
        _need(self.budget_mode in ("equal", "max"), f"{where}.budget_mode must be equal or max")
        _need(self.budget_mode == "equal" or self.budget_from is not None,
              f"{where}.budget_mode={self.budget_mode!r} needs budget_from (an arm without a budget has no budget mode)")
        _need(_is_int(self.dense_rank) and self.dense_rank >= 0, f"{where}.dense_rank must be an integer >= 0")
        _need(_is_int(self.extra_neurons) and self.extra_neurons >= 0, f"{where}.extra_neurons must be an integer >= 0")
        _need(not (self.activation == "identity" and (self.rate_cap is not None or self.budget_from is not None)),
              f"{where}: the linear control has no firing rate to constrain (rate_cap and budget_from must be null)")
        _need(_is_number(self.budget_ramp_frac) and 0.0 <= self.budget_ramp_frac < 1.0,
              f"{where}.budget_ramp_frac must be in [0, 1)")
        _need(self.budget_ramp_frac == 0 or self.budget_from is not None, f"{where}.budget_ramp_frac needs budget_from")
        _need(self.init_rate is None or (_is_number(self.init_rate) and 0.0 < self.init_rate < 1.0),
              f"{where}.init_rate must be in (0, 1) or null")
        _need(_is_number(self.lr_scale) and self.lr_scale > 0, f"{where}.lr_scale must be positive")
        _need(self.cap_coef is None or (_is_number(self.cap_coef) and self.cap_coef >= 0),
              f"{where}.cap_coef must be >= 0 or null")
        _need(not (self.activation == "identity" and self.init != "random"),
              f"{where}.init: the linear control must start from init=random "
              "(an ICA start would already be the exact native map)")
        _need(isinstance(self.center_inputs, bool),
              f"{where}.center_inputs must be true or false, got {self.center_inputs!r}")
        if self.seeds is not None:
            self.seeds = _int_list(self.seeds, f"{where}.seeds")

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

    def __post_init__(self) -> None:
        _need(isinstance(self.name, str) and self.name != "", "model.name must be a non-empty string")
        _need(_is_int(self.layer) and self.layer >= 0, f"model.layer must be an integer >= 0, got {self.layer!r}")


@dataclass
class DataCfg:
    dataset: str  # Hugging Face dataset id
    train_files: list[str] = field(default_factory=list)  # files of the training stream
    eval_files: list[str] = field(default_factory=list)  # files with held-out documents
    revision: str | None = None  # dataset revision (commit hash) the file listing was verified at
    text_column: str = "text"
    separator_token: str | None = None  # token placed between documents of the training stream
    #                                     (default: the tokenizer's EOS token)
    streaming: bool = False  # read the files over HTTP instead of downloading them (smoke test)
    allow_short: bool = False  # accept a smaller pool if the source runs out (smoke test only)
    seq_len: int = 1024
    train_tokens: int = 100_000_000  # tokens in the training pool (one pass = one run)
    stream_val_seqs: int = 256  # held-out documents after the evaluation documents, the first seq_len
    #                             tokens of each, one sequence per document (rates/budget, regressions)
    eval_docs: int = 200  # held-out documents for KL, credit and bootstrap
    eval_min_tokens: int = 2048  # evaluation and stream_val documents must be at least this long
    #                              (allows shifted windows); at least seq_len
    eval_offsets: list[int] = field(default_factory=lambda: [0, 512, 1024])  # window starts in a document
    tag: str = ""  # sub-directory name for the prepared pool (default: derived)

    def __post_init__(self) -> None:
        # the sizes must be integers here (the window arithmetic below); that they are >= 1 is checked
        # by ExperimentCfg.validate and by the data check of prepare-data (data.prepare_pool)
        for key in DATA_SIZES:
            value = getattr(self, key)
            _need(_is_int(value), f"data.{key} must be an integer, got {value!r}")
        offsets = _int_list(self.eval_offsets, "data.eval_offsets")
        _need(all(o >= 0 for o in offsets), "data.eval_offsets must be >= 0")
        _need(max(offsets) + self.seq_len <= self.eval_min_tokens,
              "data.eval_min_tokens must cover max(data.eval_offsets) + data.seq_len")
        _need(0 in offsets, "data.eval_offsets must contain 0 (document start is the primary window)")


@dataclass
class TrainCfg:
    batch_seqs: int = 16  # sequences per step (x seq_len tokens = the global batch of the rate cap)
    lr: float = 1e-3  # AdamW learning rate for matrices
    lr_vec: float | None = None  # learning rate for biases / gains / static bias (default: lr); thresholds of
    #                                ReLU arms only while lr_threshold is null
    # learning rate of the thresholds (``enc_b``) of ReLU arms in a group of their own; None: they
    # stay in the vector group (lr_vec)
    lr_threshold: float | None = None
    # straight-through carrier of the firing-rate hinges (train._carrier): "preact" = mean
    # pre-activation on a side without pinning (gradient into threshold and encoder rows),
    # "threshold" = the threshold on every side (gradient into the threshold only)
    hinge_carrier: str = "preact"
    cap_margin: float = 1.0  # the cap hinge aims at rate_cap / cap_margin; rate_cap itself is what is checked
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
        _need(self.optimizer in ("adamw", "normuonh"), "train.optimizer must be adamw or normuonh")
        _need(self.prefix_autocast in ("bfloat16", "float16", "float32"),
              "train.prefix_autocast must be bfloat16, float16 or float32")
        for key in ("batch_seqs", "calib_seqs", "ckpt_every", "log_every"):
            value = getattr(self, key)
            _need(_is_int(value) and value >= 1, f"train.{key} must be an integer >= 1, got {value!r}")
        _need(_is_int(self.calib_min_pos) and self.calib_min_pos >= 0, "train.calib_min_pos must be an integer >= 0")
        _need(self.max_steps is None or (_is_int(self.max_steps) and self.max_steps >= 1),
              f"train.max_steps must be an integer >= 1 or null, got {self.max_steps!r}")
        _need(_is_number(self.lr) and self.lr > 0, "train.lr must be positive")
        _need(self.lr_vec is None or (_is_number(self.lr_vec) and self.lr_vec > 0), "train.lr_vec must be positive or null")
        _need(self.lr_threshold is None or (_is_number(self.lr_threshold) and self.lr_threshold > 0),
              "train.lr_threshold must be positive or null")
        _need(self.hinge_carrier in ("preact", "threshold"),
              f"train.hinge_carrier must be 'preact' or 'threshold', got {self.hinge_carrier!r}")
        _need(_is_number(self.cap_margin) and math.isfinite(self.cap_margin) and self.cap_margin >= 1.0,
              f"train.cap_margin must be a finite number >= 1, got {self.cap_margin!r}")
        _need(len(self.betas) == 2 and all(_is_number(b) and 0.0 <= b < 1.0 for b in self.betas),
              "train.betas must be two numbers in [0, 1)")
        for key in ("weight_decay", "w_pattern", "w_output", "cap_coef"):
            value = getattr(self, key)
            _need(_is_number(value) and value >= 0, f"train.{key} must be >= 0")
        _need(_is_number(self.warmup_frac) and 0.0 <= self.warmup_frac < 1.0, "train.warmup_frac must be in [0, 1)")
        _need(_is_number(self.decay_start_frac) and 0.0 < self.decay_start_frac <= 1.0
              and self.warmup_frac <= self.decay_start_frac,
              "train.decay_start_frac must be in (0, 1] and not below train.warmup_frac")
        _need(self.grad_clip is None or (_is_number(self.grad_clip) and self.grad_clip > 0),
              "train.grad_clip must be positive or null")
        _need(_is_number(self.pin_momentum) and 0.0 < self.pin_momentum <= 1.0, "train.pin_momentum must be in (0, 1]")


@dataclass
class EvalCfg:
    batch_docs: int = 8
    link_min_weight: float = 0.30  # strong link: native attention weight >= this ...
    link_min_query_pos: int = 32  # ... at a query position >= this ...
    link_exclude_key0: bool = True  # ... onto a key position > 0 (position 0 = sink)
    dense_thresholds: list[float] = field(default_factory=lambda: [0.10, 0.20, 0.50])
    dense_primary: float = 0.20
    early_pos_edges: list[int] = field(default_factory=lambda: [32, 128])  # strata [0,32) [32,128) [128,T)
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
    bootstrap_reps: int = 100_000  # bootstrap resamples of the mean-based quantities
    bootstrap_reps_median: int = 10_000  # bootstrap resamples of the median-based quantities
    bootstrap_seed: int = 0

    def __post_init__(self) -> None:
        _need(self.dense_primary in self.dense_thresholds, "eval.dense_primary must be one of eval.dense_thresholds")
        _need(all(_is_number(t) and 0.0 < t <= 1.0 for t in self.dense_thresholds),
              "eval.dense_thresholds must be firing rates in (0, 1]")
        for key in ("batch_docs", "neighbor_sets", "link_chunk", "block_docs", "char_docs", "paircheck_links",
                    "paircheck_resamples", "bootstrap_reps", "bootstrap_reps_median"):
            value = getattr(self, key)
            _need(_is_int(value) and value >= 1, f"eval.{key} must be an integer >= 1, got {value!r}")
        for key in ("neighbor_sets_logits", "max_link_records", "bootstrap_seed", "link_min_query_pos"):
            value = getattr(self, key)
            _need(_is_int(value) and value >= 0, f"eval.{key} must be an integer >= 0, got {value!r}")
        _need(self.neighbor_sets_logits <= self.neighbor_sets, "eval.neighbor_sets_logits must be <= eval.neighbor_sets")
        edges = _int_list(self.early_pos_edges, "eval.early_pos_edges", allow_empty=True)
        _need(edges == sorted(edges) and all(e > 0 for e in edges),
              f"eval.early_pos_edges must be strictly increasing and > 0, got {edges}")
        ranks = _int_list(self.rrr_ranks, "eval.rrr_ranks")
        _need(all(r >= 1 for r in ranks), "eval.rrr_ranks must be >= 1")
        sizes = _int_list(self.noise_batch_sizes, "eval.noise_batch_sizes")
        _need(len(sizes) == 2 and all(s >= 1 for s in sizes), "eval.noise_batch_sizes must be two integers >= 1")
        _need(_is_number(self.link_min_weight) and 0.0 < self.link_min_weight <= 1.0,
              "eval.link_min_weight must be in (0, 1]")
        _need(_is_number(self.neighbor_credit_tol) and self.neighbor_credit_tol >= 0, "eval.neighbor_credit_tol must be >= 0")
        _need(_is_number(self.rrr_ridge) and self.rrr_ridge >= 0, "eval.rrr_ridge must be >= 0")
        _need(_is_number(self.cluster_cos) and 0.0 < self.cluster_cos <= 1.0, "eval.cluster_cos must be in (0, 1]")


@dataclass
class DesignCfg:
    """Which arm plays which role in the confirmatory analysis, and what kind of experiment the
    design belongs to.

    ``kind`` (:data:`DESIGN_KINDS`): "main_grid" is the confirmatory grid of
    docs/praeregistrierung.md, sections 5 to 7 (it needs ``calibration``, the experiment whose
    report holds the calibration result); "calibration" is the calibration against the
    published numbers (it needs ``reference``); "exploratory" is an experiment of section 9;
    "smoke" is the function test of the chain and the rule.  None (a design built in code
    without a kind, or no design section at all) is not the main grid.  A design section of a
    config file must name its kind (:func:`config_from_dict`), and may leave it null only if it
    gives nothing else (:func:`load_config`).

    Every role is optional: the report applies the decision rule only where the roles it
    needs are present (a calibration config has only the cap arm and is reported
    descriptively), and which roles a main grid may lack is section 12's business, not the
    config's (a main grid without the arms of ranks 2 and 4, the cut section 12 allows,
    loads).  ``ExperimentCfg.validate`` checks that an arm fits the role it is given.  The
    pilot (``dauerfeuer.pilot``) builds its rounds from the roles cap, budget, linear, the path
    arm and capacity control of the largest rank that has both, and the 5 % pair alt_cap and
    alt_budget (docs/praeregistrierung.md, section 10)."""

    kind: str | None = None  # one of DESIGN_KINDS; None: not the main grid
    cap: str | None = None  # Arm 1: per-neuron cap, the reference of every comparison
    budget: str | None = None  # Arm 2: budget cap, same start as the cap arm
    budget_dense_start: str | None = None  # the budget arm started dense (path-dependence control)
    bias: str | None = None  # Arm 3: cap + static bias
    path: dict[int, str] = field(default_factory=dict)  # Arm 4 by rank of the linear map
    capacity: dict[int, str] = field(default_factory=dict)  # capacity control by rank (0: for the bias arm)
    linear: str | None = None  # known answer: linear refit
    alt_cap: str | None = None  # cap arm at the alternative cap (threshold control)
    alt_budget: str | None = None  # its budget arm
    # published numbers this experiment is compared with (calibration)
    reference: dict[str, float] = field(default_factory=dict)
    # name of the experiment (same output root) whose report holds the calibration result
    calibration: str | None = None
    # name of the experiment (same output root) whose characterize/heads.json holds the head classes
    # of the exploratory tables
    characterization: str | None = None

    def __post_init__(self) -> None:
        _need(isinstance(self.reference, dict), "design.reference must be a mapping of numbers")
        try:
            self.reference = {str(k): float(v) for k, v in self.reference.items()}
        except (TypeError, ValueError) as err:
            raise ConfigError("design.reference must be a mapping of numbers") from err
        for name in ("path", "capacity"):
            raw = getattr(self, name) or {}
            _need(isinstance(raw, dict), f"design.{name} must map ranks to arm names")
            try:
                setattr(self, name, {int(r): str(a) for r, a in raw.items()})
            except (TypeError, ValueError) as err:
                raise ConfigError(f"design.{name}: ranks must be integers") from err
        unknown = sorted(r for r in self.path if r not in DESIGN_RANKS[1:])
        _need(not unknown, f"design.path: ranks {unknown} are not ranks of the analysis {list(DESIGN_RANKS[1:])}")
        unknown = sorted(r for r in self.capacity if r not in DESIGN_RANKS)
        _need(not unknown, f"design.capacity: ranks {unknown} are not ranks of the analysis {list(DESIGN_RANKS)}")
        for name in ("cap", "budget", "budget_dense_start", "bias", "linear", "alt_cap", "alt_budget", "calibration",
                     "characterization"):
            value = getattr(self, name)
            _need(value is None or (isinstance(value, str) and value != ""),
                  f"design.{name} must be a name or null, got {value!r}")
        _need(self.kind is None or (isinstance(self.kind, str) and self.kind in DESIGN_KINDS),
              f"design.kind must be one of {list(DESIGN_KINDS)}, got {self.kind!r}")
        _need(self.kind != "main_grid" or self.calibration is not None,
              "design.kind main_grid needs design.calibration (the experiment whose report holds the calibration "
              "result)")
        _need(self.kind != "calibration" or bool(self.reference),
              "design.kind calibration needs design.reference (the published numbers it is checked against)")

    def named_arms(self) -> list[str]:
        single = [self.cap, self.budget, self.budget_dense_start, self.bias, self.linear, self.alt_cap,
                  self.alt_budget]
        return [a for a in single if a] + list(self.path.values()) + list(self.capacity.values())


@dataclass
class PilotCfg:
    """Where learning-rate factor and hinge coefficient of the arms come from
    (docs/praeregistrierung.md, section "Pilot und Kalibrierung").

    ``source = None``: this experiment has a pilot of its own (``dauerfeuer pilot``), trained
    with ``seed`` for ``steps`` steps; ``source = "<experiment>"``: the settings are those chosen
    by the pilot of that experiment (same output root).  Either way training reads them from the
    ``pilot_choice.json`` of the experiment that ran the pilot (``train.resolve_settings``)."""

    seed: int = 100
    steps: int | None = None
    source: str | None = None

    def __post_init__(self) -> None:
        _need(_is_int(self.seed), f"pilot.seed must be an integer, got {self.seed!r}")
        if self.source is None:
            _need(_is_int(self.steps) and self.steps >= 1,
                  f"pilot.steps must be an integer >= 1 for a pilot of its own, got {self.steps!r}")
        else:
            _need(isinstance(self.source, str) and self.source != "", "pilot.source must be an experiment name")
            _need(self.steps is None, "pilot.steps must be null when pilot.source names another experiment's pilot")


@dataclass
class RuleCfg:
    """The switches of the decision rule that docs/praeregistrierung.md, section 13, leaves to a
    decision before the first step of the main grid ("die Punkte der Entscheidungsregel als
    Schalter im Abschnitt ``rule`` der Konfiguration"); without a decision the default holds.
    The report passes them to the rule code (``endpoints.analyse(..., rule=dataclasses.asdict(
    cfg.rule))``).  Every key takes one of two values (:data:`RULE_VALUES`), the default first:

    seed_criterion     ``wortlaut_plus``: the seed criterion is the wording of the brief plus
                       sign and paired t-test; ``vorzeichen_t``: sign and paired t-test only,
                       wherever the seed criterion applies
    sesoi              ``an``: an established gap below 10 % is a "Nein" (smallest relevant
                       effect); ``wortlaut``: every gap above the seed noise counts (E2 and
                       Kapazität drop "≥ 0,10" in the row "erfüllt")
    uncovered_blocks   ``nicht_erfuellt``: blocks without comparison set can make the
                       specificity of E4 untestable; ``vorbehalt``: they stay out of it, and
                       their largest share stands as a caveat next to the verdict
    block_path         ``vorbehalt``: F between block and path is a caveat; ``bedingung``: it is
                       part of the condition Unterraum
    negative_gap_lock  ``belegt``: E2 is neither met nor refuted while L_m < 0 is established
                       for a measure; ``jeder_seed``: the lock holds only if in addition
                       L_m < 0 in every seed as a point estimate

    The section is part of the configuration hash (:func:`config_to_dict`): a switch changed
    after the first training step fails the check "Daten"."""

    seed_criterion: str = "wortlaut_plus"
    sesoi: str = "an"
    uncovered_blocks: str = "nicht_erfuellt"
    block_path: str = "vorbehalt"
    negative_gap_lock: str = "belegt"

    def __post_init__(self) -> None:
        self.check()

    def check(self) -> None:
        """Every switch has one of its values (a ``ConfigError`` naming the key and the allowed
        values otherwise)."""
        for key, values in RULE_VALUES.items():
            value = getattr(self, key)
            _need(isinstance(value, str) and value in values,
                  f"rule.{key} must be one of {list(values)} (docs/praeregistrierung.md, section 13), got {value!r}")


@dataclass
class ExperimentCfg:
    name: str
    model: ModelCfg
    data: DataCfg
    arms: list[ArmSpec]
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2])
    train: TrainCfg = field(default_factory=TrainCfg)
    eval: EvalCfg = field(default_factory=EvalCfg)
    design: DesignCfg = field(default_factory=DesignCfg)
    rule: RuleCfg = field(default_factory=RuleCfg)
    pilot: PilotCfg | None = None
    notes: str = ""

    def arm(self, name: str) -> ArmSpec:
        for a in self.arms:
            if a.name == name:
                return a
        raise KeyError(name)

    def arms_in_phase(self, phase: int) -> list[ArmSpec]:
        return [a for a in self.arms if a.phase == phase]

    def arm_seeds(self, name: str) -> list[int]:
        """Seeds the arm ``name`` is planned for, in the order of the config's seeds
        (``KeyError`` for an unknown arm)."""
        spec = self.arm(name)
        return list(self.seeds) if spec.seeds is None else [s for s in self.seeds if s in spec.seeds]

    def planned(self, seed: int, name: str) -> bool:
        """Whether the config plans to train arm ``name`` with ``seed`` (``KeyError`` for an
        unknown arm)."""
        return int(seed) in self.arm_seeds(name)

    def validate(self) -> None:
        _need(isinstance(self.name, str) and self.name != "" and ":" not in self.name,
              f"name must be a non-empty string without ':', got {self.name!r}")
        self.seeds = _int_list(self.seeds, "seeds")
        names = [a.name for a in self.arms]
        _need(len(names) > 0, "arms must not be empty")
        _need(len(set(names)) == len(names), "arm names must be unique")
        for a in self.arms:
            where = f"arms[{a.name}]"
            if a.seeds is not None:
                extra = [s for s in a.seeds if s not in self.seeds]
                _need(not extra, f"{where}.seeds {extra} are not seeds of the config {self.seeds}")
            if a.budget_from is None:
                continue
            experiment, source = budget_source(a.budget_from)
            if experiment is not None:
                _need(experiment != self.name, f"{where}.budget_from={a.budget_from!r} names this experiment; "
                                               f"write budget_from: {source}")
                continue
            _need(source in names, f"{where}.budget_from={a.budget_from!r} is not an arm")
            src = self.arm(source)
            _need(src.phase == 1, f"{where}.budget_from: the budget source {source} must be an arm without a budget")
            _need(src.activation == "relu", f"{where}.budget_from: the budget source {source} has no firing rates "
                                            f"(activation {src.activation})")
            _need(source not in RESERVED_BUDGET_KEYS,
                  f"{where}.budget_from: the arm name {source!r} collides with a reserved key of budgets.json")
            missing = [s for s in self.arm_seeds(a.name) if s not in self.arm_seeds(source)]
            _need(not missing, f"{where}.seeds: seeds {missing} are not planned for its budget source {source}")
        free = [a.name for a in self.arms if a.activation == "relu" and a.rate_cap is None and a.budget_from is None]
        _need(not free, f"arms {free}: a ReLU arm needs rate_cap or budget_from (an unconstrained ReLU arm is not "
                        "part of the design)")
        for key in DATA_SIZES:
            value = getattr(self.data, key)
            _need(value >= 1, f"data.{key} must be an integer >= 1, got {value!r}")
        edges = self.eval.early_pos_edges
        _need(edges == sorted(set(edges)) and (not edges or (0 < edges[0] and edges[-1] < self.data.seq_len)),
              f"eval.early_pos_edges must be strictly increasing with 0 < first and last < data.seq_len "
              f"({self.data.seq_len}), got {edges}")
        _need(0 <= self.eval.link_min_query_pos < self.data.seq_len,
              f"eval.link_min_query_pos must be in [0, data.seq_len) = [0, {self.data.seq_len}), "
              f"got {self.eval.link_min_query_pos}")
        _need(self.train.calib_min_pos < self.data.seq_len,
              f"train.calib_min_pos ({self.train.calib_min_pos}) leaves no position of a {self.data.seq_len}-token "
              "sequence")
        _need(isinstance(self.rule, RuleCfg), "rule must be a mapping of the switches of the decision rule")
        self.rule.check()
        self._validate_pilot()
        self._validate_design()

    def training_steps(self) -> int:
        """Steps of one training run as the config plans it: one pass over the token pool,
        ``(data.train_tokens // data.seq_len) // train.batch_seqs`` (the pool holds that many
        whole sequences), or ``train.max_steps`` if smaller (``train.total_steps`` counts the
        sequences of the pool actually built)."""
        steps = (self.data.train_tokens // self.data.seq_len) // self.train.batch_seqs
        return steps if self.train.max_steps is None else min(steps, self.train.max_steps)

    def _validate_pilot(self) -> None:
        p = self.pilot
        if p is None:
            return
        _need(isinstance(p, PilotCfg), "pilot must be a mapping with seed, steps and source")
        tuned = ([f"arms[{a.name}].lr_scale" for a in self.arms if a.lr_scale != 1.0]
                 + [f"arms[{a.name}].cap_coef" for a in self.arms if a.cap_coef is not None])
        _need(not tuned, f"{tuned} are set, but the pilot chooses them (a config with a pilot leaves lr_scale at 1 "
                         "and cap_coef unset)")
        if p.source is None:
            _need(p.seed not in self.seeds, f"pilot.seed {p.seed} is one of the seeds of the config {self.seeds}")
            _need(self.design.cap is not None, "pilot: a pilot of its own needs design.cap (its rounds are built from "
                                               "the design roles)")
            # the pilot trains a fraction of the training length (docs/praeregistrierung.md, section
            # "Pilot und Kalibrierung": 20 %); a round can train no more than one pass over the pool
            # (train.total_steps), so more steps would silently be fewer
            length = self.training_steps()
            _need(p.steps <= length, f"pilot.steps {p.steps} exceeds the training length of the config, {length} "
                                     "steps (one pass of data.train_tokens // data.seq_len sequences in batches of "
                                     "train.batch_seqs, or train.max_steps if smaller)")
        else:
            _need(p.source != self.name, "pilot.source names this experiment; a pilot of its own is "
                                         "pilot: {seed: ..., steps: ...}")

    def _validate_design(self) -> None:
        """An arm must structurally be what its role says (a mislabelled arm would silently
        change the meaning of every contrast).  In the main grid (``kind`` main_grid) the two
        build choices of docs/praeregistrierung.md, section 13, are the same in all arms: every
        arm has the same ``center_inputs``, and every arm with ``budget_from`` the same
        ``budget_mode`` (the error names the arms of each value)."""
        d = self.design
        names = {a.name for a in self.arms}
        missing = [a for a in d.named_arms() if a not in names]
        _need(not missing, f"design: unknown arms {missing}")
        _need(len(set(d.named_arms())) == len(d.named_arms()), "design: an arm can play only one role")

        def need(cond: bool, text: str) -> None:
            _need(cond, f"design: {text}")

        def plain_cap(arm: ArmSpec) -> bool:
            return (arm.activation == "relu" and arm.rate_cap is not None and not arm.has_dense_path
                    and arm.extra_neurons == 0)

        others = [d.budget, d.budget_dense_start, d.bias, d.linear] + list(d.path.values()) + list(d.capacity.values())
        if d.cap is None:
            need(not any(others), "every role except the alternative-cap pair needs design.cap")
        else:
            cap = self.arm(d.cap)
            need(plain_cap(cap), f"cap arm {cap.name} must be a plain per-neuron-cap arm")
            same_recipe = lambda a: (a.activation == "relu" and a.rate_cap == cap.rate_cap  # noqa: E731
                                     and a.init == cap.init and a.lr_scale == cap.lr_scale
                                     and a.cap_coef == cap.cap_coef)
            if d.budget:
                b = self.arm(d.budget)
                need(b.budget_from == cap.name and not b.has_dense_path and b.extra_neurons == 0
                     and b.init == cap.init and b.budget_ramp_frac == 0,
                     f"budget arm {b.name} must take its budget from {cap.name} and start like it")
            if d.budget_dense_start:
                b = self.arm(d.budget_dense_start)
                need(b.budget_from == cap.name and b.init == "ica_identity" and not b.has_dense_path
                     and b.extra_neurons == 0,
                     f"dense-start arm {b.name} must take its budget from {cap.name} and use init=ica_identity")
            if d.bias:
                a = self.arm(d.bias)
                need(same_recipe(a) and a.static_bias and a.dense_rank == 0 and a.extra_neurons == 0,
                     f"bias arm {a.name} must be the cap arm plus a static bias")
            for rank, name in d.path.items():
                a = self.arm(name)
                need(rank > 0 and same_recipe(a) and a.static_bias and a.dense_rank == rank and a.extra_neurons == 0,
                     f"path arm {name} must be the cap arm plus static bias plus a rank-{rank} map")
            for rank, name in d.capacity.items():
                a = self.arm(name)
                need(rank >= 0 and same_recipe(a) and not a.has_dense_path and a.extra_neurons > 0,
                     f"capacity arm {name} must be the cap arm plus extra capped neurons")
                need(rank == 0 or rank in d.path, f"capacity arm {name}: no path arm of rank {rank}")
            if d.linear:
                need(self.arm(d.linear).activation == "identity", f"linear arm {d.linear} must have activation=identity")
        need((d.alt_cap is None) == (d.alt_budget is None), "alt_cap and alt_budget come as a pair")
        if d.alt_cap:
            a, b = self.arm(d.alt_cap), self.arm(d.alt_budget)
            need(plain_cap(a) and b.budget_from == a.name and not b.has_dense_path and b.extra_neurons == 0,
                 f"{a.name} / {b.name} must be a plain cap arm and its budget arm")
            if d.cap:
                need(a.rate_cap != self.arm(d.cap).rate_cap, "the alternative cap must differ from the primary cap")
        if d.kind == "main_grid":
            # docs/praeregistrierung.md, section 13: "die Zentrierung über center_inputs und die
            # Budget-Hinge über budget_mode, beide in allen Armen gleich"
            for key, arms in (("center_inputs", self.arms),
                              ("budget_mode", [a for a in self.arms if a.budget_from is not None])):
                by_value: dict[Any, list[str]] = {}
                for a in arms:
                    by_value.setdefault(getattr(a, key), []).append(a.name)
                need(len(by_value) <= 1,
                     f"kind main_grid: {key} must be the same in every arm"
                     + (" with budget_from" if key == "budget_mode" else "")
                     + " (Abschnitt 13: in allen Armen), got "
                     + "; ".join(f"{value!r} in {names}" for value, names in by_value.items()))

    def path_parameters(self, rank: int, d_model: int, d_head: int) -> int:
        """Extra parameters per head and side of the dense path (static bias + rank-r map)."""
        return d_head + rank * (d_model + d_head)

    def neuron_parameters(self, d_model: int, d_head: int) -> int:
        """Parameters of one neuron: encoder row, threshold, decoder row."""
        return d_model + 1 + d_head


def load_config(path: str | Path) -> ExperimentCfg:
    """The validated config of a YAML config file (:func:`config_from_dict`), which in addition
    must name the kind of every design that gives anything: a design section with ``kind: null``
    and any other entry that is not null or empty (a role, ``reference``, ``calibration`` or
    ``characterization``) is refused with a ``ConfigError`` naming ``design.kind``.  A design
    section that gives nothing may keep ``kind: null`` (what :func:`config_to_dict` writes for
    ``DesignCfg()``), as may the ``config.json`` of a run directory, which
    :func:`config_from_dict` reads."""
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    design = raw.get("design") if isinstance(raw, dict) else None
    if isinstance(design, dict) and "kind" in design and design["kind"] is None:
        given = [key for key, value in design.items() if key != "kind" and value not in (None, {}, [])]
        if given:
            raise ConfigError(f"{path}: design.kind is null, but the design section gives {given}: a config file names "
                              f"the kind of its experiment, one of {list(DESIGN_KINDS)}")
    return config_from_dict(raw, str(path))


def config_from_dict(raw: Any, where: str = "config") -> ExperimentCfg:
    """The validated config of a mapping: the content of a YAML config file, or a config as
    :func:`config_to_dict` wrote it (e.g. the ``config`` entry of a run directory's
    ``config.json``).  ``ConfigError`` naming ``where`` and the key for anything invalid.

    A design section (``design`` present and not null) must contain the key ``kind``
    (:class:`DesignCfg`): one of :data:`DESIGN_KINDS`, or null, which is what
    :func:`config_to_dict` writes for a design built in code without a kind (so that the round
    trip through ``config.json`` is exact) and means "not the main grid"; a config file
    (:func:`load_config`) may give null only for a design that gives nothing else.  Without a
    design section the design is ``DesignCfg()``, kind None.  The section ``rule``
    (:class:`RuleCfg`) is optional: without it (or with a key left out) every switch keeps its
    default, as in the ``config.json`` of a run directory written before the section existed."""
    if not isinstance(raw, dict):
        raise ConfigError(f"{where}: top level must be a mapping")
    allowed = {f.name for f in dataclasses.fields(ExperimentCfg)}
    unknown = set(raw) - allowed
    if unknown:
        raise ConfigError(f"{where}: unknown top-level keys {sorted(unknown)}")
    for key in ("name", "model", "data", "arms"):
        if key not in raw:
            raise ConfigError(f"{where}: missing required key {key!r}")
    if not isinstance(raw["arms"], list):
        raise ConfigError(f"{where}: arms must be a list")
    if isinstance(raw.get("design"), dict) and "kind" not in raw["design"]:
        raise ConfigError(f"{where}: design.kind is missing: a design section names the kind of its experiment, one "
                          f"of {list(DESIGN_KINDS)}")
    cfg = ExperimentCfg(
        name=raw["name"],
        model=_build(ModelCfg, raw["model"], "model"),
        data=_build(DataCfg, raw["data"], "data"),
        arms=[_build(ArmSpec, a, f"arms[{i}]") for i, a in enumerate(raw["arms"])],
        seeds=list(raw.get("seeds", [0, 1, 2])),
        train=_build(TrainCfg, raw.get("train"), "train"),
        eval=_build(EvalCfg, raw.get("eval"), "eval"),
        design=_build(DesignCfg, raw.get("design"), "design"),
        rule=_build(RuleCfg, raw.get("rule"), "rule"),
        pilot=None if raw.get("pilot") is None else _build(PilotCfg, raw["pilot"], "pilot"),
        notes=raw.get("notes", ""),
    )
    cfg.validate()
    return cfg


def config_to_dict(cfg: ExperimentCfg) -> dict[str, Any]:
    return dataclasses.asdict(cfg)
