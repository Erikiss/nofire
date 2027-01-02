"""Calibrate a learned six-dot code. Inputs never include a target cell."""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

CELL, B, K, R, VOCAB = 26, 90, 91, 92, 98
WIDTH, HEADS, LENGTH = 64, 8, 20
ARMS = ([("soft", beta) for beta in (0, .1, .3, 1, 3, 10, 30)]
        + [("hard", 0), ("hard", 10), ("sham", 1), ("sham", 10)])
# Standard six-dot Braille a..z, with dot 1 the least significant bit.
LETTERS = torch.tensor([sum(1 << (int(d) - 1) for d in dots) for dots in
                        ("1 12 14 145 15 124 1245 125 24 245 "
                         "13 123 134 1345 135 1234 12345 1235 234 2345 "
                         "136 1236 2456 1346 13456 1356").split()])
BITS = (torch.arange(64)[:, None] >> torch.arange(6)) & 1
PAIRS = (BITS[LETTERS] == 0).nonzero()


def _masked_pull(h, y, prototypes):
    """Fixed-shape reduction to avoid a device sync for a variable number of cells."""
    cells = (y >= CELL) & (y < B)
    target = prototypes[(y - CELL).clamp(0, 63)]
    error = (h - target).square().sum(-1)
    return (error * cells).sum() / cells.sum().clamp_min(1)


@dataclass
class Data:
    x: torch.Tensor
    y: torch.Tensor
    test_x: torch.Tensor
    test_y: torch.Tensor
    heldout: torch.Tensor
    probe_x: torch.Tensor
    probe_y: torch.Tensor
    probe_pos: torch.Tensor


def data(seed: int, pc: bool = False) -> Data:
    """Keep the pair split, inputs and ordering independent of the model and arm."""
    gen = torch.Generator().manual_seed(seed)
    while True:
        pairs = PAIRS[torch.randperm(len(PAIRS), generator=gen)]
        allowed = [pairs[18:, 0][pairs[18:, 1] == dot] for dot in range(6)]
        if min(map(len, allowed)) >= 2:  # every mode must allow new words
            break
    heldout = pairs[:0 if pc else 18]

    def sample(n, mode):
        alphabet = allowed[mode - R] if mode >= R else torch.arange(26)
        letters = alphabet[torch.randint(len(alphabet), (n, LENGTH - 1), generator=gen)]
        x = torch.cat((torch.full((n, 1), mode), letters), 1)
        y = torch.full_like(x, -100)
        if mode == K:
            y[:, 1:] = letters
        else:
            add = 0 if mode == B else 1 << (mode - R)
            y[:, 1:] = CELL + (LETTERS[letters] | add)
        return x, y

    def words(counts):
        xs, ys = zip(*(sample(n, B + i) for i, n in enumerate(counts)))
        order = torch.randperm(sum(counts), generator=gen)
        return torch.cat(xs)[order], torch.cat(ys)[order]

    x, y = words([4000, 4000] if pc else [2500, 2500] + [500] * 6)
    training = {row.tobytes() for row in x[:, 1:].numpy()}
    while True:
        test_x, test_y = words([512, 512] if pc else [512, 512] + [128] * 6)
        if not any(row.tobytes() in training for row in test_x[:, 1:].numpy()):
            break
    # One unfamiliar pair in an otherwise familiar R word, at a random location.
    pos = torch.randint(1, LENGTH, (len(heldout), 64), generator=gen)
    probe = torch.empty(len(heldout), 64, LENGTH, dtype=torch.long)
    for i, (letter, dot) in enumerate(heldout.tolist()):
        probe[i] = sample(64, R + dot)[0]
        probe[i, torch.arange(64), pos[i]] = letter
    labels = CELL + (LETTERS[heldout[:, 0]] | (1 << heldout[:, 1]))
    return Data(x, y, test_x, test_y, heldout, probe.flatten(0, 1),
                labels.repeat_interleave(64), pos.flatten())


class Block(nn.Module):
    """Expose the three residual / preactivation nodes used for PC inference."""

    def __init__(self, aligned=False):
        super().__init__()
        self.aligned = aligned
        self.ln1 = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.out = nn.Linear(WIDTH, WIDTH)
        self.ln2 = nn.LayerNorm(WIDTH)
        self.up = nn.Linear(WIDTH, 4 * WIDTH)
        self.down = nn.Linear(4 * WIDTH, WIDTH)

    def attend(self, x):
        n, t, _ = x.shape
        qkv = self.qkv(self.ln1(x)).view(n, t, 3, HEADS, WIDTH // HEADS)
        if self.aligned:
            # Mask out other letters, which would reveal R_d via alphabet frequencies.
            # Two-key softmax in closed form; the mode token attends only to itself.
            q, k, v = qkv.unbind(2)
            delta = (q * (k[:, :1] - k)).sum(-1, keepdim=True)
            weight = torch.sigmoid(delta * (WIDTH // HEADS) ** -.5)
            att = v + weight * (v[:, :1] - v)
            return x + self.out(att.reshape(n, t, WIDTH))
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        att = F.scaled_dot_product_attention(q, k, v)
        return x + self.out(att.transpose(1, 2).reshape(n, t, WIDTH))

    def expand(self, y):
        return self.up(self.ln2(y))

    def project(self, y, preact):
        return y + self.down(F.gelu(preact))

    def forward(self, x):
        y = self.attend(x)
        return self.project(y, self.expand(y))


class Braille(nn.Module):
    def __init__(self, arm="soft", aligned=False):
        super().__init__()
        self.token = nn.Embedding(VOCAB, WIDTH)
        self.position = nn.Parameter(torch.randn(LENGTH, WIDTH) * .02)
        self.blocks = nn.ModuleList([Block(aligned), Block(aligned)])
        self.norm = nn.LayerNorm(WIDTH)
        self.output = nn.Linear(WIDTH, VOCAB)
        self.hard = arm == "hard"
        bits = BITS
        if arm == "sham":
            bits = bits[torch.randperm(64, generator=torch.Generator().manual_seed(0))]
        self.register_buffer("code", torch.cat([torch.ones(64, 1), bits], dim=1))
        # Only the toy with a pull or hard readout needs these seven vectors.
        self.u = nn.Parameter(torch.randn(7, WIDTH) * .02)

    def embed(self, ids):
        return self.token(ids) + self.position

    def forward(self, ids):
        h = self.embed(ids)
        for block in self.blocks:
            h = block(h)
        return h

    def readout(self, h):
        h = self.norm(h)
        if not self.hard:
            return self.output(h)
        w, b = self.output.weight, self.output.bias
        # Cell rows depend solely on the seven learned vectors. No free cell biases.
        rows = torch.cat((w[:CELL], self.code @ self.u, w[B:]))
        bias = torch.cat((b[:CELL], b.new_zeros(64), b[B:]))
        return F.linear(h, rows, bias)

    def loss(self, x, y, beta):
        h = self(x)
        loss = F.cross_entropy(self.readout(h).flatten(0, 1), y.flatten())
        if beta:
            if y.is_cuda:
                return loss + beta * _masked_pull(h, y, self.code @ self.u)
            cells = (y >= CELL) & (y < B)
            if cells.any():
                target = (self.code @ self.u)[y[cells] - CELL]
                loss = loss + beta * (h[cells] - target).square().sum(-1).mean()
        return loss


def geometry(h, labels, seed):
    """Fit leave-one-cell-out additive predictions on observed centroids only."""
    g = torch.Generator().manual_seed(seed)
    ids, groups = labels.unique(sorted=True, return_inverse=True)
    buckets = [h[groups == i].double() for i in range(len(ids))]
    means = torch.stack([v.mean(0) for v in buckets])
    design = torch.cat((torch.ones(len(ids), 1), BITS[ids]), 1).double()
    predicted = []
    for i, row in enumerate(design):
        keep = ids != ids[i]
        predicted.append(row @ torch.linalg.lstsq(design[keep], means[keep], driver="gels").solution)
    sse = (means - torch.stack(predicted)).square().sum()
    r2 = 1 - sse / (means - means.mean(0)).square().sum()
    corr = []
    for _ in range(20):
        halves = []
        for values in buckets:
            order = torch.randperm(len(values), generator=g)
            left, right = values[order].chunk(2)
            halves.append(torch.stack((left.mean(0), right.mean(0))))
        centroids = torch.stack(halves, 1)
        corr.append(torch.corrcoef(centroids.flatten(1))[0, 1])
    centers = means.new_full((64, WIDTH), torch.nan)
    centers[ids] = means
    return centers, float(r2), float(torch.stack(corr).mean())


def intervention_split(heldout, seed):
    """For 1a, fit on 36 known pairs. Score the other 36 including all 18 unseen."""
    gen = torch.Generator().manual_seed(seed + 200)
    known = ~(PAIRS[:, None] == heldout).all(-1).any(-1)
    rows = known.nonzero().flatten()
    while True:
        chosen = rows[torch.randperm(len(rows), generator=gen)[:36]]
        selected = torch.zeros(len(PAIRS), dtype=torch.bool)
        selected[chosen] = True
        if PAIRS[selected, 1].unique().numel() == PAIRS[~selected, 1].unique().numel() == 6:
            return PAIRS[selected], PAIRS[~selected]


def intervene(model, h, letters, centers, seed, heldout):
    """Hold out disjoint letter-dot pairs for each direction. Test on B positions."""
    gen = torch.Generator().manual_seed(seed)
    curves = []
    if len(heldout):
        fit_pairs, other_pairs = intervention_split(heldout, seed)
    alpha = torch.arange(21, dtype=h.dtype)[:, None, None] / 10.
    for dot in range(6):
        if len(heldout):
            train = fit_pairs[fit_pairs[:, 1] == dot, 0]
            test = other_pairs[other_pairs[:, 1] == dot, 0]
        else:
            # PC learns only B/K. Restrict both ends to B-representable labels.
            src = PAIRS[PAIRS[:, 1] == dot, 0]
            dst = LETTERS[src] | (1 << dot)
            src = src[torch.isfinite(centers[dst]).all(1)]
            if len(src) < 2:
                continue
            train, test = src[torch.randperm(len(src), generator=gen)].chunk(2)
        base = LETTERS[train]
        direction = (centers[base | (1 << dot)] - centers[base]).mean(0)
        if not torch.isfinite(direction).all():
            raise ValueError("Missing centroid for a fitted direction")
        for letter in test:
            z = h[letters == letter]
            logits = model.readout(z[None] + alpha * direction.to(h))
            target = CELL + (LETTERS[letter] | (1 << dot))
            curves.append((logits.argmax(-1) == target).double().mean(1))
    return torch.stack(curves).mean(0).tolist(), len(curves)


@torch.no_grad()
def metrics(model: Braille, corpus: Data, seed: int) -> dict:
    x, y = corpus.test_x, corpus.test_y
    h = torch.cat([model(batch) for batch in x.split(64)])
    hit = (model.readout(h).argmax(-1) == y)[:, 1:]
    mode = x[:, 0]
    results = {"B": float(hit[mode == B].double().mean()), "K": float(hit[mode == K].double().mean())}
    cells = (y >= CELL) & (y < B)
    centers, results["r2"], results["lookup"] = geometry(h[cells], y[cells] - CELL, seed)
    results["pull"], results["pull_pairs"] = intervene(
        model, h[mode == B, 1:], x[mode == B, 1:], centers, seed, corpus.heldout)
    results["observed_cells"] = int(y[cells].unique().numel())
    if len(corpus.heldout):
        results["R"] = float(hit[mode >= R].double().mean())
        for d in range(6):
            results[f"R_{d + 1}"] = float(hit[mode == R + d].double().mean())
        probes = torch.cat([model(batch) for batch in corpus.probe_x.split(64)])
        pred = model.readout(probes[torch.arange(len(probes)), corpus.probe_pos]).argmax(-1)
        truth = corpus.probe_y
        correct = (pred == truth).double()
        valid = (pred >= CELL) & (pred < B)
        # Retain all probes, treating noncell predictions as blank for Hamming loss.
        bits = BITS[torch.where(valid, pred - CELL, 0)]
        wrong = (bits != BITS[truth - CELL]).sum(1)
        results.update(kaleidoscope=float(correct.mean()), wrong_dots=float(wrong.double().mean()),
                       noncell=float((~valid).double().mean()),
                       heldout=[[chr(97 + l), d + 1] for l, d in corpus.heldout.tolist()],
                       pair_hits=correct.view(-1, 64).mean(1).tolist())
    return results


def fit(arm, beta, seed, device="cpu"):
    corpus = data(seed)
    torch.manual_seed(seed)
    model = Braille(arm, aligned=True).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, fused=True)
    order = torch.Generator().manual_seed(seed + 100)
    # Generate the same permutations on both backends and transfer only once.
    x, y = corpus.x.to(device), corpus.y.to(device)
    schedule = torch.stack([torch.randperm(len(x), generator=order) for _ in range(8)]).to(device)
    for epoch in schedule:
        for rows in epoch.split(32):
            opt.zero_grad(set_to_none=True)
            loss = model.loss(x[rows], y[rows], beta)
            loss.backward()
            opt.step()
    result = dict(arm=arm, beta=beta, seed=seed, **metrics(model.cpu(), corpus, seed))
    if x.is_cuda:
        result["device"] = "cuda"
    return result


def _run(job):
    folder, arm, beta, seed, device = job
    path = folder / f"{arm}_{beta:g}_{seed}.json"
    if path.exists():
        row = json.loads(path.read_text())
        if (row["arm"], row["beta"], row["seed"], row["pull_pairs"]) != (arm, beta, seed, 36):
            raise ValueError(f"Unexpected result in {path}")
        return row
    start = time.monotonic()
    torch.set_num_threads(1)
    result = fit(arm, beta, seed, device)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)
    print(f"{path.name} {time.monotonic() - start:.1f}s "
          f"B={result['B']:.4f} K={result['K']:.4f} R={result['R']:.4f} "
          f"heldout={result['kaleidoscope']:.4f}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                        help="Training backend for unfinished trials. Metrics always run on CPU.")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requires a CUDA-enabled PyTorch installation and GPU")
    folder = args.out / "explorativ" / "zug" / "braille"
    folder.mkdir(parents=True, exist_ok=True)

    def jobs(hard):
        return [(folder, arm, beta, seed, args.device)
                for arm, beta in ARMS if (arm == "hard") == hard
                for seed in range(5)]

    # A process forked after CUDA initialization cannot use CUDA.
    ctx = get_context("spawn") if args.device == "cuda" else None
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
        controls = list(pool.map(_run, jobs(True)))
        for beta in (0, 10):
            scores = [r["kaleidoscope"] for r in controls if r["beta"] == beta]
            if np.mean(scores) < .90:
                raise RuntimeError(f"Failed hard-cone control at beta={beta}")
        list(pool.map(_run, jobs(False)))


if __name__ == "__main__":
    main()
