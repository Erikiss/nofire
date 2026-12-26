"""Run `dauerfeuer characterize` with
  1. the corrected distance R2 (model f(t - s) + g(t), via dauerfeuer.measure),
  2. two extra metrics per head: r2_pos (f(t - s) + a(s) + g(t): distance plus absolute key
     position) and r2_key (a(s) + g(t): absolute key position alone),
  3. the raw sufficient statistics of every distance accumulator written to
     $CHAR_RAW_OUT/raw_stats.npz, so that any later change of the model or of the class rule
     can be recomputed without another pass of the model.
Nothing in the repository is changed; the patch lives in this process only.
"""
import os
import sys

import numpy as np
import torch

from dauerfeuer import characterize, measure
from dauerfeuer.characterize import DistanceR2, _LayerStats

_CACHE: dict = {}
RAW: list = []


def _factors(T: int):
    t = np.arange(T)[:, None].repeat(T, 1)
    s = np.arange(T)[None, :].repeat(T, 0)
    return (t - s).clip(0, None), s


def _gram(acc: DistanceR2, kind: str):
    key = (kind, acc.seq_len, acc.key_min, acc.query_min)
    if key not in _CACHE:
        m = acc.mask.detach().cpu().numpy()
        T = acc.seq_len
        dist, keypos = _factors(T)
        if kind == "dist":
            G = measure.cell_gram(measure.distance_cells(m))
        elif kind == "sink":
            G = measure.cell_gram(measure.sink_cells(m))
        elif kind == "pos":
            G = measure.factor_gram(m, [(dist, T), (keypos, T)])
        elif kind == "key":
            G = measure.factor_gram(m, [(keypos, T)])
        else:
            raise ValueError(kind)
        _CACHE[key] = (G, measure.gram_pinv(G))
    return _CACHE[key]


def _cv(acc: DistanceR2, sums: torch.Tensor, kind: str) -> torch.Tensor:
    G, Gp = _gram(acc, kind)
    return torch.from_numpy(measure.cv_r2_cells(sums, acc.sum_sq, acc.n_docs, G, Gp))


def r2(self) -> torch.Tensor:
    return _cv(self, self.sum_dist, "dist")


def r2_sink(self) -> torch.Tensor:
    if self.key_min != 0:
        raise ValueError("the sink model needs maps that include key 0 (key_min == 0)")
    return _cv(self, torch.cat([self.sum_dist - self.sum_sink, self.sum_sink], dim=-1), "sink")


def r2_pos(self) -> torch.Tensor:
    return _cv(self, torch.cat([self.sum_dist, self.sum_key], dim=-1), "pos")


def r2_key(self) -> torch.Tensor:
    return _cv(self, self.sum_key, "key")


_orig_update = DistanceR2.update


@torch.no_grad()
def update(self, scores, fold):
    c = _orig_update(self, scores, fold)
    if not hasattr(self, "sum_key"):
        self.sum_key = torch.zeros_like(self.sum_dist)
    B = c.shape[0]
    folds = [int(fold)] * B if isinstance(fold, int) else [int(f) for f in fold]
    for b, f in enumerate(folds):
        # c is zero outside the admissible entries, so the sum over queries is the per-key sum
        self.sum_key[f] += c[b].sum(-2, dtype=torch.float64)
    return c


_orig_result = _LayerStats.result


def result(self):
    row, profile = _orig_result(self)
    row["r2_pos"] = r2_pos(self.primary).tolist()
    row["r2_key"] = r2_key(self.primary).tolist()
    raw = {}
    for name in ("primary", "all_keys", "block_mm"):
        acc = getattr(self, name)
        raw[name] = {"sum_dist": acc.sum_dist.cpu().numpy(), "sum_sq": acc.sum_sq.cpu().numpy(),
                     "sum_key": acc.sum_key.cpu().numpy(), "sum_sink": acc.sum_sink.cpu().numpy(),
                     "n_docs": acc.n_docs.cpu().numpy(), "key_min": acc.key_min, "query_min": acc.query_min}
    RAW.append(raw)
    return row, profile


_orig_characterize_model = characterize.characterize_model


def characterize_model(*args, **kwargs):
    RAW.clear()
    out = _orig_characterize_model(*args, **kwargs)
    dest = os.environ.get("CHAR_RAW_OUT")
    if dest:
        arrays = {"layers": np.asarray(out["layers"], dtype=np.int16)}
        for layer, raw in zip(out["layers"], RAW):
            for name, d in raw.items():
                for key, value in d.items():
                    arrays[f"L{layer}_{name}_{key}"] = np.asarray(value)
        np.savez_compressed(os.path.join(dest, "raw_stats.npz"), **arrays)
    return out


def install() -> None:
    DistanceR2.r2 = r2
    DistanceR2.r2_sink = r2_sink
    DistanceR2.r2_pos = r2_pos
    DistanceR2.r2_key = r2_key
    DistanceR2.update = update
    _LayerStats.result = result
    characterize.characterize_model = characterize_model


if __name__ == "__main__":
    install()
    from dauerfeuer.cli import main
    sys.exit(main(sys.argv[1:]))
