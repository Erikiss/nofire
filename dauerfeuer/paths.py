"""Where every file of an experiment lives.

One output root holds prepared data and all runs::

    <out>/data/<tag>/                    token pools (see data.py), shared by experiments
                                         (or $DAUERFEUER_DATA_ROOT/<tag>/)
    <out>/runs/<experiment>/             everything of one experiment config
        config.json                      resolved config + its hash
        selfcheck.json                   adapter self-check against the library forward pass
        pilot_choice.json                settings chosen by the pilot of this experiment (pilot.py)
        baselines.json / baselines.npz   native-model quantities (noise floor, scales, surprisal)
        stats/xstats.npz                 mean and covariance of the layer input on held-out stream
        characterize/                    native head characterisation
        seed<k>/basis.pt                 ICA basis of this seed
        seed<k>/train/phase<p>.*         checkpoint, log, done marker; budgets.json
        seed<k>/arms/<arm>/              weights.safetensors + meta.json (intermediate state)
        seed<k>/eval/<arm>.json|.npz     compact result files (no activations)
        seed<k>/decompose/<arm>.json|.npz
        seed<k>/paircheck/<arm>.json
        compare/subspace.json|.npz       cross-arm / cross-seed comparisons
        report/                          tables, figures and the verdict, rebuilt on CPU

Result files (everything except checkpoints and weights) are small enough to be copied
around; the report stage needs nothing else.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DATA_ROOT_ENV = "DAUERFEUER_DATA_ROOT"


@dataclass(frozen=True)
class RunPaths:
    out_root: Path
    experiment: str

    @staticmethod
    def make(out_root: str | Path, experiment: str) -> "RunPaths":
        return RunPaths(Path(out_root), experiment)

    # ------------------------------------------------------------------ experiment level
    @property
    def data_root(self) -> Path:
        """Token pools.  ``DAUERFEUER_DATA_ROOT`` (set by ``--data-root``) moves them off the
        output root, e.g. onto the local disk of a Colab machine while results go to Drive;
        a pool is a deterministic function of config, dataset revision and tokenizer."""
        override = os.environ.get(DATA_ROOT_ENV)
        return Path(override) if override else self.out_root / "data"

    @property
    def root(self) -> Path:
        return self.out_root / "runs" / self.experiment

    @property
    def config_json(self) -> Path:
        return self.root / "config.json"

    @property
    def selfcheck_json(self) -> Path:
        return self.root / "selfcheck.json"

    @property
    def pilot_choice_json(self) -> Path:
        return self.root / "pilot_choice.json"

    @property
    def baselines_json(self) -> Path:
        return self.root / "baselines.json"

    @property
    def baselines_npz(self) -> Path:
        return self.root / "baselines.npz"

    @property
    def xstats_npz(self) -> Path:
        return self.root / "stats" / "xstats.npz"

    @property
    def characterize_dir(self) -> Path:
        return self.root / "characterize"

    @property
    def compare_json(self) -> Path:
        return self.root / "compare" / "subspace.json"

    @property
    def compare_npz(self) -> Path:
        return self.root / "compare" / "subspace.npz"

    @property
    def report_dir(self) -> Path:
        return self.root / "report"

    @property
    def bench_json(self) -> Path:
        return self.root / "bench.json"

    # ------------------------------------------------------------------ seed level
    def seed_dir(self, seed: int) -> Path:
        return self.root / f"seed{seed}"

    def basis(self, seed: int) -> Path:
        return self.seed_dir(seed) / "basis.pt"

    def train_dir(self, seed: int) -> Path:
        return self.seed_dir(seed) / "train"

    def train_ckpt(self, seed: int, phase: int) -> Path:
        return self.train_dir(seed) / f"phase{phase}.ckpt.pt"

    def train_log(self, seed: int, phase: int) -> Path:
        return self.train_dir(seed) / f"phase{phase}.log.jsonl"

    def train_done(self, seed: int, phase: int) -> Path:
        return self.train_dir(seed) / f"phase{phase}.done.json"

    def budgets(self, seed: int) -> Path:
        return self.train_dir(seed) / "budgets.json"

    # ------------------------------------------------------------------ arm level
    def arm_dir(self, seed: int, arm: str) -> Path:
        return self.seed_dir(seed) / "arms" / arm

    def weights(self, seed: int, arm: str) -> Path:
        return self.arm_dir(seed, arm) / "weights.safetensors"

    def arm_meta(self, seed: int, arm: str) -> Path:
        return self.arm_dir(seed, arm) / "meta.json"

    def eval_json(self, seed: int, arm: str) -> Path:
        return self.seed_dir(seed) / "eval" / f"{arm}.json"

    def eval_npz(self, seed: int, arm: str) -> Path:
        return self.seed_dir(seed) / "eval" / f"{arm}.npz"

    def decompose_json(self, seed: int, arm: str) -> Path:
        return self.seed_dir(seed) / "decompose" / f"{arm}.json"

    def decompose_npz(self, seed: int, arm: str) -> Path:
        return self.seed_dir(seed) / "decompose" / f"{arm}.npz"

    def paircheck_json(self, seed: int, arm: str) -> Path:
        return self.seed_dir(seed) / "paircheck" / f"{arm}.json"
