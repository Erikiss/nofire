"""The shipped experiment configs: every file loads, holds what the design says, and the
capacity arithmetic of the capacity controls is right.

Expected values are written out here as literals, not derived from the files or from the
dataclass defaults, wherever they define the experiment (arms, data, grid)."""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import types
import typing
from pathlib import Path

import pytest
import yaml

from dauerfeuer import collect, endpoints, gates, pilot
from dauerfeuer import data as D
from dauerfeuer.cli import resolve_config
from dauerfeuer.config import (DESIGN_RANKS, RULE_VALUES, ConfigError, DataCfg, DesignCfg, EvalCfg, ExperimentCfg,
                               PilotCfg, RuleCfg, TrainCfg, config_from_dict, config_to_dict, load_config)
from dauerfeuer.neurons import QKSide
from dauerfeuer.session import data_tag
from dauerfeuer.train import total_steps

CONFIGS = Path(__file__).resolve().parent.parent / "configs"
DOCS = Path(__file__).resolve().parent.parent / "docs"
NAMES = {  # file -> experiment name
    "smoke_pythia70m.yaml": "smoke_pythia70m",
    "pythia410m_core.yaml": "pythia410m_core",
    "pythia410m_punkt.yaml": "pythia410m_punkt",
    "pythia410m_zug.yaml": "pythia410m_zug",
    "pythia14b_phasen.yaml": "pythia14b_phasen",
    "pythia410m_characterize.yaml": "pythia410m_characterize",
    "pythia410m_checkpoints.yaml": "pythia410m_ckpt_step10000",
    "qwen3_calibration.yaml": "qwen3_calibration",
    "qwen3_arm2.yaml": "qwen3_arm2",
}
PYTHIA410M = ["pythia410m_core.yaml", "pythia410m_characterize.yaml", "pythia410m_checkpoints.yaml",
              "pythia410m_punkt.yaml", "pythia410m_zug.yaml"]
QWEN3 = ["qwen3_calibration.yaml", "qwen3_arm2.yaml"]
REVISIONS = {  # model -> commit of branch main, pinned in the configs (VERIFIED on the hub)
    "EleutherAI/pythia-410m": "9879c9b5f8bea9051dcb0e68dff21493d67e9d4f",
    "EleutherAI/pythia-1.4b": "fedc38a16eea3bd36a96b906d78d11d2ce18ed79",
    "EleutherAI/pythia-70m": "a39f36b100fe8a5377810d56c3f4789b9c53ac42",
    "Qwen/Qwen3-1.7B": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
}
DATASET = "monology/pile-uncopyrighted"
DATASET_REVISION = "3be90335b66f24456a5d6659d9c8d208c0357119"
FILE_FACTS = {  # size in bytes and sha256, as the hub reports them for the pinned revision
    "val.jsonl.zst": (338_045_152, "db5e5d1532bf8dc33a6589b50ecba1a8c96f7b4b9cb343d168e603c393007c26"),
    "test.jsonl.zst": (337_771_483, "a6cafe820e9c350af95b57ec75d35d7c8b479de2eb87caabe6fb6b567e639c3a"),
}
FULL_DATA = dict(dataset=DATASET, train_files=["val.jsonl.zst"], eval_files=["test.jsonl.zst"],
                 revision=DATASET_REVISION, text_column="text", separator_token=None, streaming=False,
                 allow_short=False, seq_len=1024, train_tokens=100_000_000, stream_val_seqs=256, eval_docs=200,
                 eval_min_tokens=2048, eval_offsets=[0, 512, 1024], tag="")

# an arm of the training configs without any other option: 2 x d_head ReLU neurons, ICA start at the
# 7 % quantile, key pinning and, since recipe C (docs/nachtrag.md, 27.12.2026), query pinning
PLAIN = dict(activation="relu", extra_neurons=0, init="ica_quantile", rate_cap=0.07, budget_from=None,
             budget_mode="equal", static_bias=False, dense_rank=0, k_pin=True, q_pin=True, center_inputs=True,
             init_rate=None, budget_ramp_frac=0.0, lr_scale=1.0, cap_coef=None, seeds=None)
KINDS = {  # file -> design.kind (None: the file has no design section)
    "smoke_pythia70m.yaml": "smoke",
    "pythia410m_core.yaml": "main_grid",
    "pythia410m_punkt.yaml": "exploratory",
    "pythia410m_zug.yaml": "exploratory",
    "pythia14b_phasen.yaml": "exploratory",
    "pythia410m_characterize.yaml": None,
    "pythia410m_checkpoints.yaml": "exploratory",
    "qwen3_calibration.yaml": "calibration",
    "qwen3_arm2.yaml": "exploratory",
}
CORE = [  # (name, what differs from PLAIN, role)
    ("A1", {}, "Arm 1: per-neuron cap 7 % (source recipe)"),
    ("A3", dict(static_bias=True), "Arm 3: cap + static bias in q and k"),
    ("A4r1", dict(static_bias=True, dense_rank=1), "Arm 4: cap + bias + rank-1 path"),
    ("A4r2", dict(static_bias=True, dense_rank=2), "Arm 4: rank 2"),
    ("A4r4", dict(static_bias=True, dense_rank=4), "Arm 4: rank 4"),
    ("A4r8", dict(static_bias=True, dense_rank=8), "Arm 4: rank 8"),
    ("K0", dict(extra_neurons=1), "capacity control for Arm 3 (+1 neuron >= 64 parameters)"),
    ("K1", dict(extra_neurons=2), "capacity control for rank 1 (+2 neurons)"),
    ("K2", dict(extra_neurons=3), "capacity control for rank 2 (+3 neurons)"),
    ("K4", dict(extra_neurons=5), "capacity control for rank 4 (+5 neurons)"),
    ("K8", dict(extra_neurons=9), "capacity control for rank 8 (+9 neurons)"),
    ("A1c5", dict(rate_cap=0.05), "threshold control: per-neuron cap 5 %"),
    ("LIN", dict(activation="identity", init="random", rate_cap=None, q_pin=False),
     "known answer: linear refit without ReLU"),
    ("A2", dict(rate_cap=None, budget_from="A1"), "Arm 2: budget cap (mean rate per head and side held at Arm 1's)"),
    ("A2c5", dict(rate_cap=None, budget_from="A1c5", init_rate=0.05), "threshold control: budget from the 5 % arm"),
    ("A2dense", dict(rate_cap=None, budget_from="A1", init="ica_identity", budget_ramp_frac=0.3),
     "hysteresis control: budget arm started dense"),
]


def _load(filename: str) -> ExperimentCfg:
    return load_config(CONFIGS / filename)


def _arm(name: str, changes: dict, role: str) -> dict:
    return {"name": name, **PLAIN, **changes, "role": role}


def _arms(cfg: ExperimentCfg) -> list[dict]:
    return [dataclasses.asdict(a) for a in cfg.arms]


def _without_role(arms: list[dict]) -> list[dict]:
    assert all(a["role"] for a in arms), "every arm says what it is for"
    return [{k: v for k, v in a.items() if k != "role"} for a in arms]


def _steps(cfg: ExperimentCfg) -> int:
    """Optimiser steps of one training phase as ``train.total_steps`` computes them, for the
    pool that ``prepare-data`` builds for ``cfg`` (``train_tokens // seq_len`` sequences)."""
    pool = types.SimpleNamespace(n_train=cfg.data.train_tokens // cfg.data.seq_len)
    return total_steps(types.SimpleNamespace(cfg=cfg, model=object(), adapter=object(), pool=pool))


def _header(filename: str) -> str:
    """The comment block at the top of a config file as one line: comment marks, list dashes
    and line breaks removed, runs of white space collapsed."""
    lines = []
    for line in (CONFIGS / filename).read_text(encoding="utf-8").splitlines():
        if not line.startswith("#"):
            break
        lines.append(re.sub(r"^#\s*(-\s+)?", "", line))
    return " ".join(" ".join(lines).split())


def _check_types(value, hint, where: str) -> None:
    """``value`` has exactly the type the dataclass annotation ``hint`` names (an int where a
    float is expected changes the config hash, a string where a number is expected is a bug)."""
    origin = typing.get_origin(hint)
    if origin in (typing.Union, types.UnionType):
        inner = [a for a in typing.get_args(hint) if a is not type(None)]
        assert len(inner) == 1 and len(typing.get_args(hint)) == 2, f"{where}: unexpected annotation {hint}"
        if value is not None:
            _check_types(value, inner[0], where)
    elif origin in (list, tuple):
        assert type(value) is origin, f"{where}: {value!r} is not a {origin.__name__}"
        for i, item in enumerate(value):
            _check_types(item, typing.get_args(hint)[0], f"{where}[{i}]")
    elif origin is dict:
        assert type(value) is dict, f"{where}: {value!r} is not a dict"
        key_hint, item_hint = typing.get_args(hint)
        for key, item in value.items():
            _check_types(key, key_hint, f"{where} key {key!r}")
            _check_types(item, item_hint, f"{where}[{key!r}]")
    elif dataclasses.is_dataclass(hint):
        assert type(value) is hint, f"{where}: {value!r} is not a {hint.__name__}"
        hints = typing.get_type_hints(hint)
        for f in dataclasses.fields(hint):
            _check_types(getattr(value, f.name), hints[f.name], f"{where}.{f.name}")
    else:
        assert type(value) is hint, f"{where}: {value!r} is a {type(value).__name__}, expected {hint.__name__}"


# ---------------------------------------------------------------------------- all files
def test_the_expected_config_files_exist():
    assert set(NAMES) == {p.name for p in CONFIGS.glob("*.yaml")}  # the pilot has no config file of its own


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("*.yaml")), ids=lambda p: p.name)
def test_every_config_loads_validates_and_is_consistent(path):
    cfg = load_config(path)  # load_config validates arms, seeds and design roles
    cfg.validate()
    if path.name in NAMES:
        assert cfg.name == NAMES[path.name]
    _check_types(cfg, ExperimentCfg, path.name)
    text = path.read_text(encoding="utf-8")
    assert "VERIFIED" in text and "ASSUMPTION:" in text, "comments must separate verified facts from assumptions"

    data, train, ev = cfg.data, cfg.train, cfg.eval
    # the data source that was verified on the hub, pinned to a commit
    assert (data.dataset, data.revision) == (DATASET, DATASET_REVISION)
    assert (data.train_files, data.eval_files) == (["val.jsonl.zst"], ["test.jsonl.zst"])
    assert data.text_column == "text" and data.allow_short is False
    # sizes fit together
    n_train = data.train_tokens // data.seq_len
    assert n_train >= train.batch_seqs >= 1 and train.calib_seqs <= n_train
    assert 0 <= train.calib_min_pos < data.seq_len
    assert sorted(data.eval_offsets) == data.eval_offsets and data.eval_offsets[0] == 0
    assert data.eval_offsets[-1] + data.seq_len <= data.eval_min_tokens
    edges = ev.early_pos_edges
    assert edges == sorted(set(edges)) and 0 < edges[0] and edges[-1] < data.seq_len
    assert 0 <= ev.link_min_query_pos < data.seq_len
    assert max(ev.block_docs, ev.char_docs, ev.batch_docs, *ev.noise_batch_sizes) <= data.eval_docs
    assert ev.neighbor_sets_logits <= ev.neighbor_sets
    assert all(a.rate_cap in (None, 0.05, 0.07) for a in cfg.arms)
    # the model is pinned to a commit, except in the template of the training checkpoints
    if path.name != "pythia410m_checkpoints.yaml":
        assert cfg.model.revision == REVISIONS[cfg.model.name]
    # learning-rate factor and hinge coefficient come from a pilot, never from the file
    if cfg.pilot is not None:
        assert all(a.lr_scale == 1.0 and a.cap_coef is None for a in cfg.arms)
        if cfg.pilot.source is None:
            assert cfg.pilot.seed == 100 and cfg.pilot.seed not in cfg.seeds and cfg.design.cap is not None


def _headings(doc: Path) -> set[str]:
    """Titles of the Markdown headings of ``doc`` without their number ("## 10. Pilot und
    Kalibrierung", "## 6 Modelle" and "### 2.5 ..." give "Pilot und Kalibrierung", "Modelle", ...)."""
    titles = set()
    for line in doc.read_text(encoding="utf-8").splitlines():
        match = re.match(r"#{1,6}\s+(?:\d+(?:\.\d+)*\.?\s+)?(\S.*?)\s*$", line)
        if match:
            titles.add(match.group(1))
    return titles


CITATION = re.compile(r'docs/(\w+)\.md,\s+sections?\s+("[^"]+"(?:(?:,\s+|,?\s+and\s+)"[^"]+")*)')
NUMBERED_CITATION = re.compile(r"docs/\w+\.md,?\s+sections?\s+\d")


def test_citations_of_the_design_documents_name_sections_that_exist():
    """Finding F5 of the wave-1 review: the documents under docs/ are drafts whose sections get
    renumbered, so the configs and the code of the data package cite a section by its title, and
    that title has to be a heading of the cited document."""
    sample = ('see docs/entscheidungen.md, section "Messung" and '
              'docs/praeregistrierung.md, sections "Aufbau" and "Kontrollen"')
    assert [(m.group(1), re.findall(r'"([^"]+)"', m.group(2))) for m in CITATION.finditer(sample)] == [
        ("entscheidungen", ["Messung"]), ("praeregistrierung", ["Aufbau", "Kontrollen"])]
    assert NUMBERED_CITATION.search("docs/praeregistrierung.md, " + "section 10")
    assert {"Pilot und Kalibrierung", "Modelle", "E1 Dauerfeuer in Arm 2"} <= (
        _headings(DOCS / "praeregistrierung.md") | _headings(DOCS / "quellenpruefung.md"))

    files = [*sorted(CONFIGS.glob("*.yaml")), Path(__file__), Path(__file__).with_name("test_data.py"),
             Path(D.__file__)]
    cited = []
    for path in files:
        # comment lines joined, so that a citation broken over two lines is one string
        text = " ".join(line.strip().lstrip("#").strip() for line in path.read_text(encoding="utf-8").splitlines())
        assert not NUMBERED_CITATION.search(text), f"{path.name} cites a section of docs/ by its number"
        for match in CITATION.finditer(text):
            titles = _headings(DOCS / f"{match.group(1)}.md")
            for title in re.findall(r'"([^"]+)"', match.group(2)):
                assert title in titles, f"{path.name}: docs/{match.group(1)}.md has no section {title!r}"
                cited.append((path.name, match.group(1), title))
    assert {("pythia410m_core.yaml", "entscheidungen", "Das Rezept: übernommen, offen, gefüllt"),
            ("pythia410m_core.yaml", "praeregistrierung", "Primäre Endpunkte und Bedingungen"),
            ("pythia410m_core.yaml", "praeregistrierung", "Pilot und Kalibrierung"),
            ("pythia410m_characterize.yaml", "praeregistrierung", "Wahl der Schicht"),
            ("qwen3_calibration.yaml", "praeregistrierung", "Pilot und Kalibrierung"),
            ("qwen3_arm2.yaml", "praeregistrierung", "Explorativ")} <= set(cited)


def test_type_check_notices_what_yaml_gets_wrong():
    """PyYAML reads ``1e-3`` as a string and ``16.0`` as a float; ``load_config`` accepts both."""
    cfg = _load("pythia410m_core.yaml")
    _check_types(cfg, ExperimentCfg, "core")
    for section, key, bad in (("train", "lr", "1e-3"), ("train", "batch_seqs", 16.0), ("train", "cap_coef", 10),
                              ("eval", "rrr_ridge", "1e-6"), ("data", "eval_offsets", [0, 512.0]),
                              ("data", "streaming", 0), ("eval", "bootstrap_reps", True)):
        broken = _load("pythia410m_core.yaml")
        setattr(getattr(broken, section), key, bad)
        with pytest.raises(AssertionError, match=key):
            _check_types(broken, ExperimentCfg, "core")
    broken = _load("pythia410m_core.yaml")
    broken.arms[3].dense_rank = "2"
    with pytest.raises(AssertionError, match="dense_rank"):
        _check_types(broken, ExperimentCfg, "core")


# ---------------------------------------------------------------------------- main grid
def test_core_config_holds_the_design():
    cfg = _load("pythia410m_core.yaml")
    assert _arms(cfg) == [_arm(*spec) for spec in CORE]
    assert [a.name for a in cfg.arms_in_phase(1)] == [name for name, _, _ in CORE[:13]]
    assert [a.name for a in cfg.arms_in_phase(2)] == ["A2", "A2c5", "A2dense"]
    assert cfg.seeds == [0, 1, 2]
    assert dataclasses.asdict(cfg.model) == {"name": "EleutherAI/pythia-410m", "layer": 10,
                                             "revision": "9879c9b5f8bea9051dcb0e68dff21493d67e9d4f"}
    assert dataclasses.asdict(cfg.data) == FULL_DATA
    # one pass over the pool: 97,656 sequences of 1,024 tokens in 6,103 steps of 16 sequences
    assert cfg.data.train_tokens // cfg.data.seq_len == 97_656
    assert cfg.train.max_steps is None and cfg.train.batch_seqs == 16
    assert _steps(cfg) == 6103
    # the pilot (docs/praeregistrierung.md, section "Pilot und Kalibrierung"): seed 100, 20 % of the steps
    assert cfg.pilot == PilotCfg(seed=100, steps=1220, source=None)
    assert cfg.pilot.steps == int(0.2 * _steps(cfg))

    text = (CONFIGS / "pythia410m_core.yaml").read_text(encoding="utf-8")
    assert 'layer: 10  # VERIFIED: chosen by the preregistered rule (docs/praeregistrierung.md, section "Wahl der Schicht"; docs/charakterisierung.md)' in text
    for part in ("1024 + 1 + 64 = 1089", "64 + 1088 r", "64 / 1152 / 2240 / 4416 / 8768", "1 / 2 / 3 / 5 / 9"):
        assert part in text, f"capacity arithmetic comment lacks {part!r}"


def test_core_config_writes_every_setting_out():
    raw = yaml.safe_load((CONFIGS / "pythia410m_core.yaml").read_text(encoding="utf-8"))
    for section, cls in (("data", DataCfg), ("train", TrainCfg), ("eval", EvalCfg)):
        assert set(raw[section]) == {f.name for f in dataclasses.fields(cls)}, section
    cfg = _load("pythia410m_core.yaml")
    # the values are the dataclass defaults, except the checkpoint interval, the precision of the
    # frozen prefix (docs/entscheidungen.md, section "Messung": float16 for Pythia, bfloat16 for Qwen3)
    # and the recipe change of docs/nachtrag.md (27.12.2026; the defaults keep the recipe before it)
    assert dataclasses.asdict(cfg.train) == {**dataclasses.asdict(TrainCfg()), "ckpt_every": 500,
                                             "prefix_autocast": "float16", "lr_threshold": 1e-2,
                                             "hinge_carrier": "threshold", "cap_margin": 1.15}
    assert dataclasses.asdict(cfg.eval) == dataclasses.asdict(EvalCfg())
    assert dataclasses.asdict(cfg.data) == dataclasses.asdict(DataCfg(
        dataset=DATASET, revision=DATASET_REVISION, train_files=["val.jsonl.zst"], eval_files=["test.jsonl.zst"]))
    # the values the design documents name
    assert (cfg.train.batch_seqs, cfg.train.lr, cfg.train.cap_coef, cfg.train.optimizer) == (16, 1e-3, 10.0, "adamw")
    assert (cfg.train.warmup_frac, cfg.train.decay_start_frac, cfg.train.pin_momentum) == (0.02, 0.75, 0.05)
    assert (cfg.train.w_pattern, cfg.train.w_output, cfg.train.log_every) == (1.0, 1.0, 50)
    assert (cfg.eval.link_min_weight, cfg.eval.link_min_query_pos, cfg.eval.link_exclude_key0) == (0.30, 32, True)
    assert (cfg.eval.dense_primary, cfg.eval.dense_thresholds) == (0.20, [0.10, 0.20, 0.50])
    assert (cfg.eval.rrr_ranks, cfg.eval.bootstrap_reps, cfg.eval.neighbor_sets) == ([1, 2, 4, 8], 100_000, 40)
    assert cfg.eval.bootstrap_reps_median == 10_000


def test_core_design_roles():
    cfg = _load("pythia410m_core.yaml")
    assert dataclasses.asdict(cfg.design) == dict(
        kind="main_grid", cap="A1", budget="A2", budget_dense_start="A2dense", bias="A3",
        path={1: "A4r1", 2: "A4r2", 4: "A4r4", 8: "A4r8"}, capacity={0: "K0", 1: "K1", 2: "K2", 4: "K4", 8: "K8"},
        linear="LIN", alt_cap="A1c5", alt_budget="A2c5", reference={}, calibration="qwen3_calibration",
        characterization="pythia410m_characterize")
    assert sorted(cfg.design.named_arms()) == sorted(a.name for a in cfg.arms)  # every arm has exactly one role
    assert cfg.design.calibration == _load("qwen3_calibration.yaml").name
    assert cfg.design.characterization == _load("pythia410m_characterize.yaml").name
    # ranks of the path arms are the ranks of the decomposition
    assert sorted(cfg.design.path) == cfg.eval.rrr_ranks == [1, 2, 4, 8]


def _side_parameters(n_neurons: int, d_model: int, d_head: int, **kw) -> int:
    """Trainable parameters of one head of one side (the real module, one head)."""
    return sum(p.numel() for p in QKSide(1, n_neurons, d_model, d_head, **kw).parameters())


@pytest.mark.parametrize("filename,d_model,d_head", [("pythia410m_core.yaml", 1024, 64),
                                                     ("smoke_pythia70m.yaml", 512, 64)])
def test_capacity_controls_cover_their_dense_path(filename, d_model, d_head):
    """A capacity control has at least as many extra parameters as the dense path it controls
    for, and less than one neuron more than needed (per head and side)."""
    cfg = _load(filename)
    neuron = d_model + 1 + d_head  # encoder row, threshold, decoder row
    assert cfg.neuron_parameters(d_model, d_head) == neuron
    n_base = 2 * d_head
    base = _side_parameters(n_base, d_model, d_head)
    assert cfg.design.capacity, "no capacity control"
    for rank, name in cfg.design.capacity.items():
        control = cfg.arm(name)
        dense = cfg.arm(cfg.design.bias if rank == 0 else cfg.design.path[rank])
        assert (dense.static_bias, dense.dense_rank, dense.extra_neurons) == (True, rank, 0)
        path = d_head + rank * (d_model + d_head)  # static bias + rank-r map x -> q
        assert cfg.path_parameters(rank, d_model, d_head) == path
        # the same two numbers from the parameter shapes of the module
        assert _side_parameters(n_base, d_model, d_head, static_bias=True, dense_rank=rank) - base == path
        extra = _side_parameters(n_base + control.extra_neurons, d_model, d_head) - base
        assert extra == control.extra_neurons * neuron
        spare = control.extra_neurons * neuron - path
        assert 0 <= spare < neuron, f"{name}: {control.extra_neurons} neurons for a path of {path} parameters"


def test_capacity_arithmetic_of_pythia410m_by_hand():
    """The numbers of the comment in configs/pythia410m_core.yaml, counted on the module."""
    cfg = _load("pythia410m_core.yaml")
    base = _side_parameters(128, 1024, 64)  # 2 x d_head neurons on one head and side
    assert _side_parameters(129, 1024, 64) - base == 1089  # one neuron: 1024 + 1 + 64
    path = [_side_parameters(128, 1024, 64, static_bias=True, dense_rank=r) - base for r in (0, 1, 2, 4, 8)]
    assert path == [64, 1152, 2240, 4416, 8768]  # 64 + 1088 r
    extra = [cfg.arm(name).extra_neurons for name in ("K0", "K1", "K2", "K4", "K8")]
    assert extra == [1, 2, 3, 5, 9]
    assert [e * 1089 for e in extra] == [1089, 2178, 3267, 5445, 9801]
    # smallest covering number of neurons: one fewer would not be enough
    assert all((e - 1) * 1089 < p <= e * 1089 for e, p in zip(extra, [64, 1152, 2240, 4416, 8768]))


# ---------------------------------------------------------------------------- pilot and calibration
def test_pilot_grid_is_that_of_the_preregistration():
    """docs/praeregistrierung.md, section "Pilot und Kalibrierung": learning-rate factor 0.3, 1, 3
    x hinge coefficient 1, 10, 100; at the edge one more column (0.1 or 10) or row (0.1 or
    1000).  The pilot builds its rounds from the constants of dauerfeuer/gates.py."""
    assert (gates.GRID_LR, gates.GRID_COEF) == ((0.3, 1.0, 3.0), (1.0, 10.0, 100.0))
    assert (gates.EXTEND_LR, gates.EXTEND_COEF) == ({0.3: 0.1, 3.0: 10.0}, {1.0: 0.1, 100.0: 1000.0})
    assert pilot._base_grid(True) == [{"lr_factor": x, "coef": y} for x in (0.3, 1.0, 3.0) for y in (1.0, 10.0, 100.0)]
    assert pilot._base_grid(False) == [{"lr_factor": x} for x in (0.3, 1.0, 3.0)]
    # the roles of the main grid: stage 2 adds the path arm of rank 8 and the control with 9 neurons;
    # stage 1 trains the 5 % cap arm and stage 2 its budget arm at every setting as well (section 10)
    core = _load("pythia410m_core.yaml")
    roles = pilot._roles(core)
    assert {k: getattr(v, "name", v) for k, v in roles.items()} == {
        "cap": "A1", "budget": "A2", "linear": "LIN", "path": "A4r8", "capacity": "K8", "path_rank": 8,
        "alt_cap": "A1c5", "alt_budget": "A2c5"}
    assert roles["capacity"].extra_neurons == 9
    stage1 = pilot.round_config(core, "s1", [pilot._variant(core.arm("A1"), "cap_l0p3_c1", 0.3, 1.0)], core.pilot.steps)
    assert (stage1.name, stage1.seeds, stage1.train.max_steps) == ("pythia410m_core__pilot_s1", [100], 1220)
    assert data_tag(stage1) == data_tag(core) and D.pool_fingerprint(stage1) == D.pool_fingerprint(core)


def test_design_ranks_are_those_of_the_analysis():
    assert DESIGN_RANKS == endpoints.RANKS == (0, 1, 2, 4, 8)


def test_qwen_calibration():
    """docs/praeregistrierung.md, section "Pilot und Kalibrierung": Qwen3-1.7B, layer 12, a pilot
    of its own with the cap arm only (rules 1 and 4), then one run of Arm 1 (seed 0); compared
    with Table 7 of the source."""
    cfg = _load("qwen3_calibration.yaml")
    core = _load("pythia410m_core.yaml")
    assert dataclasses.asdict(cfg.model) == {"name": "Qwen/Qwen3-1.7B", "layer": 12,
                                             "revision": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"}
    assert dataclasses.asdict(cfg.data) == {**FULL_DATA, "separator_token": "<|endoftext|>"}
    assert cfg.seeds == [0]
    assert _arms(cfg) == [_arm("A1", {}, "Arm 1 (source recipe): per-neuron cap 7 %")]
    assert dataclasses.asdict(cfg.train) == {**dataclasses.asdict(core.train), "prefix_autocast": "bfloat16"}
    assert cfg.eval == core.eval and cfg.train.ckpt_every == 500 and cfg.train.log_every == 50
    raw = yaml.safe_load((CONFIGS / "qwen3_calibration.yaml").read_text(encoding="utf-8"))
    assert raw["train"]["prefix_autocast"] == "bfloat16"  # written out: it must not follow a changed default
    assert cfg.design == DesignCfg(kind="calibration", cap="A1",
                                   reference={"KN": 0.0062, "KA": 0.200, "n80": 322.0, "cancellation": 1.60})
    assert cfg.design.reference == gates.TABLE7
    assert cfg.pilot == PilotCfg(seed=100, steps=1220, source=None) and _steps(cfg) == 6103
    roles = pilot._roles(cfg)
    assert roles["cap"].name == "A1" and [roles[k] for k in ("budget", "linear", "path", "capacity")] == [None] * 4
    text = (CONFIGS / "qwen3_calibration.yaml").read_text(encoding="utf-8")
    assert "layer: 12  # ASSUMPTION: 0-indexed" in text and 'SOURCE: "layer 12"' in text
    assert 'SOURCE: Table 7, row "Ours (7% cap)"' in text


def test_qwen_arm2_is_exploratory_and_takes_the_calibration_s_arm_1():
    cfg = _load("qwen3_arm2.yaml")
    cal = _load("qwen3_calibration.yaml")
    assert cfg.model == cal.model and cfg.data == cal.data and cfg.train == cal.train and cfg.eval == cal.eval
    assert _without_role(_arms(cfg)) == _without_role([
        _arm("A2", dict(rate_cap=None, budget_from="qwen3_calibration:A1"), "-"),
        _arm("A1c5", dict(rate_cap=0.05), "-"),
        _arm("A2c5", dict(rate_cap=None, budget_from="A1c5", init_rate=0.05), "-")])
    assert cfg.seeds == [0] == cal.seeds  # the external budget source is the calibration's arm of the same seed
    assert cfg.pilot == PilotCfg(seed=100, steps=None, source="qwen3_calibration")
    assert cfg.design == DesignCfg(kind="exploratory")  # no role in the confirmatory analysis
    assert [a.name for a in cfg.arms_in_phase(1)] == ["A1c5"] and [a.name for a in cfg.arms_in_phase(2)] == ["A2", "A2c5"]


def test_headers_say_how_the_pilot_runs():
    """The configs are the preregistered ones (no header names a difference any more), and the
    headers name the commands in the order they run."""
    for path in sorted(CONFIGS.glob("*.yaml")):
        assert "NOT THE PREREGISTERED" not in path.read_text(encoding="utf-8"), path.name
        assert "pythia410m_pilot.yaml" not in path.read_text(encoding="utf-8"), path.name
    for name in ("pythia410m_core.yaml", "qwen3_calibration.yaml"):
        header = _header(name)
        order = [header.index(f"dauerfeuer {cmd} --config configs/{name} --out <output root>")
                 for cmd in ("prepare-data", "pilot", "run-all")]
        assert order == sorted(order), name
    assert "dauerfeuer run-all --config configs/smoke_pythia70m.yaml --out <output root> --accept-pilot-blockers" \
        in _header("smoke_pythia70m.yaml")
    assert "rules 1 and 4" in _header("qwen3_calibration.yaml")
    assert '"qwen3_calibration:A1"' in _header("qwen3_arm2.yaml")


def test_checkpoint_template_and_revision_override():
    path = CONFIGS / "pythia410m_checkpoints.yaml"
    cfg = load_config(path)
    core = _load("pythia410m_core.yaml")
    assert cfg.name == "pythia410m_ckpt_step10000"
    assert dataclasses.asdict(cfg.model) == {"name": "EleutherAI/pythia-410m", "layer": 10, "revision": "step10000"}
    assert _arms(cfg) == [dataclasses.asdict(core.arm("A1")), dataclasses.asdict(core.arm("A2"))]
    assert cfg.seeds == [0] and cfg.data == core.data
    assert cfg.train == core.train and cfg.eval == core.eval and cfg.train.ckpt_every == 500
    assert cfg.design == DesignCfg(kind="exploratory", cap="A1", budget="A2")
    assert cfg.pilot == PilotCfg(seed=100, steps=None, source="pythia410m_core")  # the settings of the main grid
    assert "--revision" in path.read_text(encoding="utf-8")

    # the command line replaces the revision and the suffix of the name; the token pool stays the same
    other = resolve_config(argparse.Namespace(config=str(path), revision="step98000", data_root=None))
    assert (other.name, other.model.revision) == ("pythia410m_ckpt_step98000", "step98000")
    assert (data_tag(other), D.pool_fingerprint(other)) == (data_tag(cfg), D.pool_fingerprint(cfg))
    same = resolve_config(argparse.Namespace(config=str(path), revision=None, data_root=None))
    assert (same.name, same.model.revision) == ("pythia410m_ckpt_step10000", "step10000")


def test_characterisation_config_shares_model_and_data_with_the_core_config():
    cfg = _load("pythia410m_characterize.yaml")
    core = _load("pythia410m_core.yaml")
    assert cfg.model == core.model and cfg.data == core.data and cfg.eval == core.eval
    assert _arms(cfg) == [dataclasses.asdict(core.arm("A1"))] and cfg.seeds == [0]
    assert cfg.design == DesignCfg()
    text = (CONFIGS / "pythia410m_characterize.yaml").read_text(encoding="utf-8")
    assert "refuses a changed config" in text and "AFTER the characterisation" in text
    assert "layer: 10  # irrelevant for this run" in text


def test_smoke_config():
    cfg = _load("smoke_pythia70m.yaml")
    core = _load("pythia410m_core.yaml")
    assert dataclasses.asdict(cfg.model) == {"name": "EleutherAI/pythia-70m", "layer": 3,
                                             "revision": "a39f36b100fe8a5377810d56c3f4789b9c53ac42"}
    assert dataclasses.asdict(cfg.data) == {
        **FULL_DATA, "streaming": True, "allow_short": False, "seq_len": 128, "train_tokens": 8192,
        "stream_val_seqs": 12, "eval_docs": 8, "eval_min_tokens": 384, "eval_offsets": [0, 128, 256]}
    assert cfg.seeds == [0, 1]
    # every role of the main grid in miniature, the arms as in the main grid
    names = ["A1", "A3", "A4r1", "A4r2", "K0", "K1", "K2", "A1c5", "LIN", "A2", "A2c5", "A2dense"]
    assert _arms(cfg) == [dataclasses.asdict(core.arm(n)) for n in names]
    assert dataclasses.asdict(cfg.train) == {
        **dataclasses.asdict(TrainCfg()), "batch_seqs": 8, "max_steps": 8, "ckpt_every": 4, "log_every": 2,
        "calib_seqs": 16, "prefix_autocast": "float32", "lr": 1e-3,
        "lr_threshold": 1e-2, "hinge_carrier": "threshold", "cap_margin": 1.15}  # recipe of docs/nachtrag.md
    assert dataclasses.asdict(cfg.eval) == {
        **dataclasses.asdict(EvalCfg()), "batch_docs": 4, "link_min_query_pos": 32, "early_pos_edges": [32, 64],
        "neighbor_sets": 4, "neighbor_sets_logits": 2, "block_docs": 4, "char_docs": 4, "paircheck_links": 12,
        "paircheck_resamples": 2, "bootstrap_reps": 500, "noise_batch_sizes": [4, 3]}
    # 8 steps are exactly one pass over the 64 sequences
    assert cfg.data.train_tokens // cfg.data.seq_len // cfg.train.batch_seqs == cfg.train.max_steps == 8
    assert cfg.design == DesignCfg(kind="smoke", cap="A1", budget="A2", budget_dense_start="A2dense", bias="A3",
                                   path={1: "A4r1", 2: "A4r2"}, capacity={0: "K0", 1: "K1", 2: "K2"}, linear="LIN",
                                   alt_cap="A1c5", alt_budget="A2c5")
    assert sorted(cfg.design.named_arms()) == sorted(names)
    assert cfg.pilot == PilotCfg(seed=100, steps=4, source=None)
    roles = pilot._roles(cfg)
    assert (roles["path"].name, roles["capacity"].name, roles["path_rank"]) == ("A4r2", "K2", 2)


def test_pythia410m_configs_share_one_token_pool():
    cfgs = {name: _load(name) for name in NAMES}
    core = cfgs["pythia410m_core.yaml"]
    assert data_tag(core) == "monology-pile-uncopyrighted__EleutherAI-pythia-410m__L1024__N100000000"
    for name in PYTHIA410M:
        assert cfgs[name].data == core.data and cfgs[name].model.name == core.model.name, name
        assert data_tag(cfgs[name]) == data_tag(core), name
        assert D.pool_fingerprint(cfgs[name]) == D.pool_fingerprint(core), name
    calibration = cfgs["qwen3_calibration.yaml"]
    for name in QWEN3:
        assert data_tag(cfgs[name]) == data_tag(calibration), name
        assert D.pool_fingerprint(cfgs[name]) == D.pool_fingerprint(calibration), name
    # Smoke, Qwen3 and Pythia-1.4B have pools of their own.
    larger = cfgs["pythia14b_phasen.yaml"]
    assert larger.data == core.data and larger.model.name == "EleutherAI/pythia-1.4b"
    assert data_tag(larger) != data_tag(core) and D.pool_fingerprint(larger) != D.pool_fingerprint(core)
    tags = {data_tag(c) for c in cfgs.values()}
    prints = {D.pool_fingerprint(c) for c in cfgs.values()}
    assert len(tags) == 4 and len(prints) == 4
    assert len({c.name for c in cfgs.values()}) == len(cfgs)  # no two files share a run directory


# ---------------------------------------------------------------------------- against the hub
@pytest.mark.network
def test_configs_name_things_that_exist_on_the_hub():
    """Models, revisions, dataset files and the separator token of the configs exist as the
    comments in the files say."""
    from huggingface_hub import HfApi
    from transformers import AutoConfig

    api = HfApi()
    info = api.dataset_info(DATASET, revision=DATASET_REVISION, files_metadata=True)
    assert info.sha == DATASET_REVISION and not info.private and not info.gated
    files = {s.rfilename: s for s in info.siblings}
    for name, (size, sha256) in FILE_FACTS.items():
        assert (files[name].size, files[name].lfs.sha256) == (size, sha256), name
    assert sum(1 for f in files if f.startswith("train/") and f.endswith(".jsonl.zst")) == 30

    layers = {}
    for name, (n_layers, d_model, n_heads) in {"EleutherAI/pythia-410m": (24, 1024, 16),
                                               "EleutherAI/pythia-70m": (6, 512, 8),
                                               "EleutherAI/pythia-1.4b": (24, 2048, 16),
                                               "Qwen/Qwen3-1.7B": (28, 2048, 16)}.items():
        model_info = api.model_info(name)
        assert not model_info.private and not model_info.gated, name
        assert model_info.sha == REVISIONS[name], f"{name}: branch main has moved on from the pinned commit"
        config = AutoConfig.from_pretrained(name)
        shape = (config.num_hidden_layers, config.hidden_size, config.num_attention_heads)
        assert shape == (n_layers, d_model, n_heads), name
        layers[name] = n_layers
    for filename in NAMES:
        cfg = _load(filename)
        assert 0 <= cfg.model.layer < layers[cfg.model.name], filename

    steps = [b.name for b in api.list_repo_refs("EleutherAI/pythia-410m").branches if b.name.startswith("step")]
    assert len(steps) == 154 and {"step0", "step1", "step512", "step1000", "step10000", "step143000"} <= set(steps)
    assert _load("pythia410m_checkpoints.yaml").model.revision in steps

    pythia = D.load_tokenizer("EleutherAI/pythia-410m", None)
    assert D.separator(_load("pythia410m_core.yaml").data, pythia) == (0, "<|endoftext|>")
    assert len(pythia) == len(D.load_tokenizer("EleutherAI/pythia-410m", "step10000"))
    qwen = D.load_tokenizer("Qwen/Qwen3-1.7B", None)
    assert D.separator(_load("qwen3_calibration.yaml").data, qwen) == (151643, "<|endoftext|>")
    assert qwen.eos_token == "<|im_end|>" and qwen.bos_token is None


@pytest.mark.network
def test_pythia410m_has_the_same_tokenizer_files_in_every_revision():
    """The pool fingerprint leaves the model revision out, so all checkpoints of
    configs/pythia410m_checkpoints.yaml share the pool of the core config.  That holds only if
    every revision has the same tokenizer files (content hashes as the hub reports them)."""
    from concurrent.futures import ThreadPoolExecutor

    from huggingface_hub import HfApi

    api, repo = HfApi(), "EleutherAI/pythia-410m"
    names = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
    revisions = sorted(b.name for b in api.list_repo_refs(repo).branches)
    assert len(revisions) == 155 and "main" in revisions  # 154 checkpoints and main

    def tokenizer_files(revision: str) -> tuple:
        info = api.model_info(repo, revision=revision, files_metadata=True)
        return tuple(sorted((s.rfilename, s.blob_id) for s in info.siblings if s.rfilename in names))

    with ThreadPoolExecutor(max_workers=4) as pool:
        files = dict(zip(revisions, pool.map(tokenizer_files, revisions)))
    assert len(files["main"]) == len(names)
    assert {revision for revision, found in files.items() if found != files["main"]} == set()


# ---------------------------------------------------------------------------- validation
def _arm_entry(doc: dict, name: str) -> dict:
    return next(a for a in doc["arms"] if a["name"] == name)


@pytest.mark.parametrize("change, message", [
    (lambda d: d["train"].update(max_steps=-1), r"train\.max_steps must be an integer >= 1 or null, got -1"),
    (lambda d: d["train"].update(log_every=0), r"train\.log_every must be an integer >= 1, got 0"),
    (lambda d: d["train"].update(ckpt_every=0), r"train\.ckpt_every must be an integer >= 1, got 0"),
    (lambda d: d["train"].update(calib_min_pos=128), r"train\.calib_min_pos \(128\) leaves no position"),
    (lambda d: d["data"].update(stream_val_seqs=0), r"data\.stream_val_seqs must be an integer >= 1, got 0"),
    (lambda d: d["eval"].update(early_pos_edges=[32, 128]),
     r"eval\.early_pos_edges must be strictly increasing with 0 < first and last < data\.seq_len \(128\)"),
    (lambda d: d["eval"].update(early_pos_edges=[64, 32]), r"eval\.early_pos_edges must be strictly increasing"),
    (lambda d: d["eval"].update(link_min_query_pos=128), r"eval\.link_min_query_pos must be in \[0, data\.seq_len\)"),
    (lambda d: d["design"]["path"].update({3: "A4r1"}), r"design\.path: ranks \[3\] are not ranks of the analysis"),
    (lambda d: d["design"]["capacity"].update({16: "K0"}), r"design\.capacity: ranks \[16\] are not ranks"),
    (lambda d: d["pilot"].update(seed=0), r"pilot\.seed 0 is one of the seeds of the config"),
    (lambda d: d["pilot"].update(steps=0), r"pilot\.steps must be an integer >= 1 for a pilot of its own"),
    (lambda d: d["pilot"].update(source="other"), r"pilot\.steps must be null when pilot\.source names another"),
    # the pilot cannot train more steps than one run of the config (smoke: 64 sequences in batches of 8)
    (lambda d: d["pilot"].update(steps=10 ** 9), r"pilot\.steps 1000000000 exceeds the training length of the "
                                                  r"config, 8 steps"),
    (lambda d: d["train"].update(max_steps=3), r"pilot\.steps 4 exceeds the training length of the config, 3 steps"),
    (lambda d: _arm_entry(d, "A1").update(lr_scale=3.0), r"\['arms\[A1\]\.lr_scale'\] are set, but the pilot chooses them"),
    (lambda d: _arm_entry(d, "A3").update(cap_coef=100.0), r"\['arms\[A3\]\.cap_coef'\] are set, but the pilot chooses"),
    (lambda d: _arm_entry(d, "A1").update(budget_mode="max"), r"arms\[A1\]\.budget_mode='max' needs budget_from"),
    (lambda d: _arm_entry(d, "A2").update(budget_mode="at"), r"arms\[A2\]\.budget_mode must be equal or max"),
    (lambda d: _arm_entry(d, "A1c5").update(seeds=[0, 5]), r"arms\[A1c5\]\.seeds \[5\] are not seeds of the config"),
    (lambda d: _arm_entry(d, "A2").update(budget_from="x:"), r"arms\[A2\]\.budget_from='x:': an external budget source"),
    # the centring switch is a real bool (the dump quotes the string "no", so it is read back as a string)
    (lambda d: _arm_entry(d, "A1").update(center_inputs="no"), r"arms\[A1\]\.center_inputs must be true or false, "
                                                                r"got 'no'"),
    (lambda d: _arm_entry(d, "A3").update(center_inputs=0), r"arms\[A3\]\.center_inputs must be true or false, got 0"),
    (lambda d: _arm_entry(d, "LIN").update(center_inputs=1), r"arms\[LIN\]\.center_inputs must be true or false, "
                                                               r"got 1"),
    # design.kind: required in a design section, one of four values, main grid and calibration need their partner
    (lambda d: d["design"].pop("kind"), r"bad\.yaml: design\.kind is missing: a design section names the kind of its "
                                        r"experiment, one of \['main_grid', 'calibration', 'exploratory', 'smoke'\]"),
    (lambda d: d.update(design={}), r"design\.kind is missing"),
    (lambda d: d["design"].update(kind="main"), r"design\.kind must be one of \['main_grid', 'calibration', "
                                                r"'exploratory', 'smoke'\], got 'main'"),
    (lambda d: d["design"].update(kind=True), r"design\.kind must be one of .*, got True"),
    (lambda d: d["design"].update(kind="main_grid"), r"design\.kind main_grid needs design\.calibration"),
    (lambda d: d["design"].update(kind="calibration"), r"design\.kind calibration needs design\.reference"),
    # the switches of the decision rule (docs/praeregistrierung.md, section "Was Erik vor dem Start anders
    # entscheiden kann"): two values each, the error names them
    (lambda d: d.update(rule={"seed_criterion": "vorzeichen"}),
     r"rule\.seed_criterion must be one of \['wortlaut_plus', 'vorzeichen_t'\] \(docs/praeregistrierung\.md, section "
     r"13\), got 'vorzeichen'"),
    (lambda d: d.update(rule={"sesoi": "aus"}), r"rule\.sesoi must be one of \['an', 'wortlaut'\]"),
    (lambda d: d.update(rule={"uncovered_blocks": None}),
     r"rule\.uncovered_blocks must be one of \['nicht_erfuellt', 'vorbehalt'\] .*, got None"),
    (lambda d: d.update(rule={"block_path": True}), r"rule\.block_path must be one of \['vorbehalt', 'bedingung'\]"),
    (lambda d: d.update(rule={"negative_gap_lock": "jeder seed"}),
     r"rule\.negative_gap_lock must be one of \['belegt', 'jeder_seed'\]"),
    (lambda d: d.update(rule={"sesoi_rows": "an"}), r"rule: unknown keys \['sesoi_rows'\]"),
    (lambda d: d.update(rule=["an"]), r"rule: expected a mapping, got list"),
    # the main grid: centring in all arms alike, the budget hinge in all budget arms alike (same section)
    (lambda d: (d["design"].update(kind="main_grid", calibration="c"), _arm_entry(d, "A3").update(center_inputs=False)),
     r"design: kind main_grid: center_inputs must be the same in every arm \(Abschnitt 13: in allen Armen\), got "
     r"True in \['A1', 'A4r1', 'A4r2', 'K0', 'K1', 'K2', 'A1c5', 'LIN', 'A2', 'A2c5', 'A2dense'\]; False in "
     r"\['A3'\]"),
    (lambda d: (d["design"].update(kind="main_grid", calibration="c"), _arm_entry(d, "A2c5").update(budget_mode="max")),
     r"design: kind main_grid: budget_mode must be the same in every arm with budget_from \(Abschnitt 13: in allen "
     r"Armen\), got 'equal' in \['A2', 'A2dense'\]; 'max' in \['A2c5'\]"),
])
def test_every_rejection_names_its_key(tmp_path, change, message):
    """The validation gaps closed in wave 2 (``load_config``, as a user reaches them): each
    rejection is a ``ConfigError`` whose message names the key."""
    doc = config_to_dict(_load("smoke_pythia70m.yaml"))
    load_config(_write(tmp_path / "ok.yaml", doc))  # the shipped config itself is valid
    change(doc)
    with pytest.raises(ConfigError, match=message):
        load_config(_write(tmp_path / "bad.yaml", doc))


def _write(path: Path, doc: dict) -> Path:
    path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------- shipped settings of wave 2b
def test_every_shipped_config_links_from_position_32_centres_every_arm_and_names_its_kind():
    """Strong links count from query position 32 (docs/praeregistrierung.md, section "Messgrößen"); every
    arm reads its input centred (``center_inputs`` true, the default, in every shipped config; section
    "Aufbau"); every design section names its kind, written out in the file (the checkpoints and Qwen3's
    Arm 2 are exploratory: section "Explorativ")."""
    assert set(KINDS) == set(NAMES)
    for name, kind in KINDS.items():
        cfg = _load(name)
        assert cfg.eval.link_min_query_pos == 32, name
        assert [a.center_inputs for a in cfg.arms] == [True] * len(cfg.arms), name
        assert cfg.design.kind == kind, name
        raw = yaml.safe_load((CONFIGS / name).read_text(encoding="utf-8"))
        assert ("design" in raw) == (kind is not None), name
        if kind is not None:
            assert raw["design"]["kind"] == kind, name
    assert _load("pythia410m_core.yaml").design.calibration == "qwen3_calibration"
    assert _load("qwen3_calibration.yaml").design.reference == gates.TABLE7


@pytest.mark.parametrize("kind, extra", [("main_grid", {"calibration": "some_calibration"}),
                                         ("calibration", {"reference": {"KN": 0.0062}}),
                                         ("exploratory", {}), ("smoke", {})])
def test_every_design_kind_loads_and_survives_the_round_trip(tmp_path, kind, extra):
    """Each kind a config file may give its design (``DESIGN_KINDS``; null: the next test) loads,
    and ``config_to_dict`` -> YAML -> ``load_config`` gives the same config."""
    doc = config_to_dict(_load("smoke_pythia70m.yaml"))
    doc["design"].update(kind=kind, **extra)
    cfg = load_config(_write(tmp_path / "k.yaml", doc))
    assert cfg.design.kind == kind and config_to_dict(cfg) == doc
    again = load_config(_write(tmp_path / "again.yaml", config_to_dict(cfg)))
    assert config_to_dict(again) == doc
    # without a design section there is no kind, and nothing to refuse
    bare = {k: v for k, v in doc.items() if k != "design"}
    bare["arms"] = [a for a in doc["arms"] if a["name"] == "A1"]
    bare["pilot"] = None
    assert load_config(_write(tmp_path / "bare.yaml", bare)).design == DesignCfg()
    assert load_config(_write(tmp_path / "null.yaml", {**bare, "design": None})).design == DesignCfg()


def test_a_null_kind_is_refused_in_a_config_file_whose_design_gives_anything(tmp_path):
    """``design.kind`` null is what ``config_to_dict`` writes for a design built in code without a
    kind: the round trip through a run directory's ``config.json`` (``config_to_dict`` -> JSON ->
    ``config_from_dict``) is exact, roles and all.  A config file (``load_config``) may give null
    only for a design that gives nothing else (the dump of ``DesignCfg()``); with a role, a
    reference, a calibration or a characterization it is refused, naming design.kind and what the
    section gives -- otherwise a file with the roles of the main grid would be judged as not the
    main grid."""
    doc = config_to_dict(_load("smoke_pythia70m.yaml"))
    doc["design"]["kind"] = None
    cfg = config_from_dict(json.loads(json.dumps(doc)), "config.json")
    assert cfg.design.kind is None and cfg.design.path == {1: "A4r1", 2: "A4r2"} and config_to_dict(cfg) == doc
    with pytest.raises(ConfigError, match=re.escape(
            f"{tmp_path / 'null.yaml'}: design.kind is null, but the design section gives ['cap', 'budget', "
            "'budget_dense_start', 'bias', 'path', 'capacity', 'linear', 'alt_cap', 'alt_budget']: a config file "
            "names the kind of its experiment, one of ['main_grid', 'calibration', 'exploratory', 'smoke']")):
        load_config(_write(tmp_path / "null.yaml", doc))
    bare = {k: v for k, v in doc.items() if k != "design"}
    bare["arms"] = [a for a in doc["arms"] if a["name"] == "A1"]
    bare["pilot"] = None
    empty = config_to_dict(dataclasses.replace(cfg, design=DesignCfg()))["design"]
    assert empty["kind"] is None and empty["path"] == {} and empty["reference"] == {}
    for entry in ({"cap": "A1"}, {"path": {1: "A1"}}, {"capacity": {0: "A1"}}, {"reference": {"KN": 0.0062}},
                  {"calibration": "some_calibration"}, {"characterization": "some_characterization"}):
        with pytest.raises(ConfigError, match=re.escape(f"design.kind is null, but the design section gives "
                                                        f"{list(entry)}: a config file names the kind")):
            load_config(_write(tmp_path / "one.yaml", {**bare, "design": {**empty, **entry}}))
    # a design section that gives nothing keeps null, in full or as the kind alone
    nothing = {**bare, "design": empty}
    assert config_to_dict(load_config(_write(tmp_path / "empty.yaml", nothing))) == nothing
    assert load_config(_write(tmp_path / "kind.yaml", {**bare, "design": {"kind": None}})).design == DesignCfg()


# ---------------------------------------------------------------------------- the switches of the decision rule
RULE_DEFAULT = {"seed_criterion": "wortlaut_plus", "sesoi": "an", "uncovered_blocks": "nicht_erfuellt",
                "block_path": "vorbehalt", "negative_gap_lock": "belegt"}
RULE_ALTERNATIVE = {"seed_criterion": "vorzeichen_t", "sesoi": "wortlaut", "uncovered_blocks": "vorbehalt",
                    "block_path": "bedingung", "negative_gap_lock": "jeder_seed"}


def test_the_rule_switches_and_their_defaults_are_those_of_section_13_and_of_the_rule_code():
    """docs/praeregistrierung.md, section "Was Erik vor dem Start anders entscheiden kann": five
    points of the decision rule, each a switch with the "Vorgabe" as default and one alternative.
    The rule code takes the same keys and values
    (``endpoints.RULE_VALUES``, ``RULE_DEFAULTS``, ``normalise_rule``)."""
    assert RULE_VALUES == {key: (RULE_DEFAULT[key], RULE_ALTERNATIVE[key]) for key in RULE_DEFAULT}
    assert dataclasses.asdict(RuleCfg()) == RULE_DEFAULT
    assert [f.name for f in dataclasses.fields(RuleCfg)] == list(RULE_DEFAULT)
    assert {k: tuple(v) for k, v in endpoints.RULE_VALUES.items()} == RULE_VALUES
    assert endpoints.RULE_DEFAULTS == RULE_DEFAULT
    assert endpoints.normalise_rule(dataclasses.asdict(RuleCfg(**RULE_ALTERNATIVE))) == RULE_ALTERNATIVE
    # a config without a rule section has the defaults (every shipped config but the core config)
    for name in NAMES:
        assert dataclasses.asdict(_load(name).rule) == RULE_DEFAULT, name


def test_the_core_config_writes_its_rule_switches_out_with_the_alternative_named():
    """configs/pythia410m_core.yaml holds the section ``rule`` with every switch at its default,
    and one comment per switch that names the alternative and the row of the section (the row
    may continue on the next comment line)."""
    text = (CONFIGS / "pythia410m_core.yaml").read_text(encoding="utf-8")
    raw = yaml.safe_load(text)
    assert raw["rule"] == RULE_DEFAULT
    assert dataclasses.asdict(_load("pythia410m_core.yaml").rule) == RULE_DEFAULT
    rows = {"seed_criterion": "Seed-Kriterium", "sesoi": "Kleinster relevanter Effekt",
            "uncovered_blocks": "Nachbarn ohne Vergleich", "block_path": "Block und Pfad", "negative_gap_lock": "Sperre"}
    lines = text.splitlines()
    for key, value in RULE_DEFAULT.items():
        at = [i for i, line in enumerate(lines) if line.startswith(f"  {key}: {value}  # alternative ")]
        assert len(at) == 1, key
        comment = lines[at[0]].split("#", 1)[1]
        if lines[at[0] + 1].startswith("  # "):
            comment += " " + lines[at[0] + 1].split("#", 1)[1].strip()
        assert comment.startswith(f" alternative {RULE_ALTERNATIVE[key]}: ") and f'(row "{rows[key]}")' in comment, key


@pytest.mark.parametrize("rule", [RULE_ALTERNATIVE, {"sesoi": "wortlaut"}, {}])
def test_the_rule_section_survives_the_round_trip_and_changes_the_configuration_hash(tmp_path, rule):
    """``rule`` is part of ``config_to_dict`` (YAML and a run directory's config.json read it back
    the same) and therefore of the configuration hash: a switch changed after the first training
    step fails the check "Daten" through the hash.  A key left out keeps its default."""
    doc = config_to_dict(_load("smoke_pythia70m.yaml"))
    assert doc["rule"] == RULE_DEFAULT
    base = collect.config_sha256(_load("smoke_pythia70m.yaml"))
    doc["rule"] = dict(rule)
    cfg = load_config(_write(tmp_path / "r.yaml", doc))
    want = {**RULE_DEFAULT, **rule}
    assert dataclasses.asdict(cfg.rule) == want and config_to_dict(cfg)["rule"] == want
    assert config_from_dict(json.loads(json.dumps(config_to_dict(cfg))), "config.json") == cfg
    assert (collect.config_sha256(cfg) == base) == (want == RULE_DEFAULT)
    # a run directory's config.json written before the section existed reads as the defaults
    old = {k: v for k, v in config_to_dict(cfg).items() if k != "rule"}
    assert dataclasses.asdict(config_from_dict(old, "config.json").rule) == RULE_DEFAULT


def test_every_combination_of_the_rule_switches_survives_the_round_trip_with_its_own_hash(tmp_path):
    """All 2^5 = 32 combinations of the five switches of section 13 ("Was Erik vor dem Start
    anders entscheiden kann"): each, written to a config file and read back (YAML) and through a
    run directory's config.json (JSON), is the same configuration with those switches, and the
    32 configuration hashes are 32 different values; the one of the defaults is the hash of the
    config as shipped (without a rule section)."""
    shipped = _load("smoke_pythia70m.yaml")
    doc = config_to_dict(shipped)
    keys = list(RULE_DEFAULT)
    hashes = {}
    for n in range(2 ** len(keys)):
        rule = {key: RULE_VALUES[key][(n >> i) & 1] for i, key in enumerate(keys)}
        cfg = load_config(_write(tmp_path / f"rule{n}.yaml", {**doc, "rule": rule}))
        assert dataclasses.asdict(cfg.rule) == rule and config_to_dict(cfg)["rule"] == rule
        assert config_from_dict(json.loads(json.dumps(config_to_dict(cfg))), "config.json") == cfg
        hashes[n] = collect.config_sha256(cfg)
    assert len(hashes) == 32 and len(set(hashes.values())) == 32
    assert hashes[0] == collect.config_sha256(shipped)


def test_a_rule_switch_set_in_code_is_checked_by_validate():
    """``ExperimentCfg.validate`` checks the switches again (a RuleCfg changed after it was built)."""
    cfg = _load("smoke_pythia70m.yaml")
    cfg.rule.sesoi = "aus"
    with pytest.raises(ConfigError, match=r"rule\.sesoi must be one of \['an', 'wortlaut'\]"):
        cfg.validate()
    cfg.rule = {"sesoi": "an"}
    with pytest.raises(ConfigError, match=r"rule must be a mapping of the switches of the decision rule"):
        cfg.validate()


@pytest.mark.parametrize("kind, extra", [("exploratory", {}), ("smoke", {}),
                                         ("calibration", {"reference": {"KN": 0.0062}})])
def test_outside_the_main_grid_the_build_choices_may_differ_between_arms(tmp_path, kind, extra):
    """docs/praeregistrierung.md, section "Was Erik vor dem Start anders entscheiden kann" ("beide
    in allen Armen gleich") binds the main grid only: an exploratory
    experiment, the smoke test and the calibration may compare arms with and without centring
    and with both budget hinges."""
    doc = config_to_dict(_load("smoke_pythia70m.yaml"))
    doc["design"].update(kind=kind, **extra)
    _arm_entry(doc, "A3").update(center_inputs=False)
    _arm_entry(doc, "A2c5").update(budget_mode="max")
    cfg = load_config(_write(tmp_path / "k.yaml", doc))
    assert (cfg.arm("A3").center_inputs, cfg.arm("A2c5").budget_mode) == (False, "max")
    # the same choices in every arm are a main grid as well
    doc["design"].update(kind="main_grid", calibration="c", reference={})
    for arm in doc["arms"]:
        arm["center_inputs"] = False
        if arm["budget_from"] is not None:
            arm["budget_mode"] = "max"
    cfg = load_config(_write(tmp_path / "main.yaml", doc))
    assert {a.center_inputs for a in cfg.arms} == {False}
    assert {a.budget_mode for a in cfg.arms if a.budget_from} == {"max"}


def test_the_schedule_of_the_source_is_marked_as_our_reading():
    """``train.decay_start_frac``: the comment of every config that marks the value marks it as an
    ASSUMPTION (our reading of the source's schedule), not as SOURCE (ZAHL-06)."""
    marked = 0
    for name in NAMES:
        for line in (CONFIGS / name).read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("decay_start_frac:") and "#" in line:
                marked += 1
                comment = line.split("#", 1)[1]
                assert comment.strip().startswith("ASSUMPTION: our reading of the source's schedule"), (name, line)
                assert "SOURCE" not in comment, (name, line)
    assert marked >= 1


@pytest.mark.parametrize("filename", ["pythia410m_core.yaml", "qwen3_calibration.yaml", "qwen3_arm2.yaml",
                                      "pythia410m_checkpoints.yaml", "smoke_pythia70m.yaml"])
def test_training_configs_carry_recipe_b(filename):
    """Every config that trains uses the recipe of docs/nachtrag.md (27.12.2026): hinges on the
    thresholds only, a threshold learning rate of 1e-2 times the pilot's factor, cap margin 1.15."""
    t = load_config(CONFIGS / filename).train
    assert (t.hinge_carrier, t.lr_threshold, t.cap_margin) == ("threshold", pytest.approx(1e-2), pytest.approx(1.15))
