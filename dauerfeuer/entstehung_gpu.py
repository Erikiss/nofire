"""Evaluate frozen A2 weights. No training, no allocation on import."""

from __future__ import annotations

import numpy as np
import torch

from . import measure
from .entstehung_block import Table, book, calibration, dense, estimates
from .entstehung_difference import difference
from .entstehung_io import LAYER
from .entstehung_stats import FRACTIONS
from .entstehung_prefix import MODES, layer_step, positions, prefix

METRICS = ("KA", "KN")
PHANTOMS = ("all", "mean", "median", "zero")


def median(values, width=32):
    """Exact coordinate-wise median with bounded sorting workspace."""
    rows = values.flatten(0, 1).flatten(1)
    parts = []
    for x in rows.split(width, dim=1):
        ordered = x.T.contiguous().sort(dim=-1).values
        parts.append((ordered[:, (len(rows)-1)//2] + ordered[:, len(rows)//2]) * .5)
    return torch.cat(parts).reshape(values.shape[2:])


def fit_reference(model, arm, masks, fit, layer=LAYER):
    table = Table(fit)
    h = model.config.num_attention_heads
    totals = torch.zeros(layer, h, model.config.hidden_size // h, device=fit.device, dtype=torch.float64)
    values = []
    for ids in fit.split(2):
        x = prefix(model, ids, totals=totals, layer=layer)
        y = dense(arm, masks, x)
        table.add(ids, y)
        values.append(y)
    table.finish()
    return table, median(torch.cat(values)), (totals / fit.numel()).float()


class Document:
    """One normal residual and MLP branch for all changes to raw Q and K.

    GPT-NeoX uses a parallel MLP. Replaying the suffix from the modified
    attention output avoids recomputing the entire prefix for each dose.
    """

    def __init__(self, model, ad, ids, arm, masks):
        self.model, self.ad = model, ad
        self.layer = ad.geometry.layer
        block = model.gpt_neox.layers[self.layer]
        if not block.use_parallel_residual or model.training or len(ids) != 1:
            raise ValueError("Expected one document and frozen parallel GPT-NeoX")
        saved = []
        hook = block.input_layernorm.register_forward_pre_hook(lambda mod, args: saved.append(args[0]))
        try:
            record = ad.capture_native(model, ids)
        finally:
            hook.remove()
        self.residual, = saved
        self.mlp = block.mlp(block.post_attention_layernorm(self.residual))
        self.pos, self.rotary = positions(model.gpt_neox, self.residual)
        self.x = record["x"]
        self.v = ad.native_v(self.x)
        self.sparse = dense(arm, masks, self.x, keep=True)
        self.native_logp = ad.attend_native(self.x)["logp"]
        self.logits = record["logits"]

    def suffix(self, output):
        body = self.model.gpt_neox
        x = self.mlp + output + self.residual
        for block in body.layers[self.layer + 1:]:
            x = layer_step(block, x, self.pos, self.rotary)
        return self.model.get_output_embeddings()(body.final_layer_norm(x))

    def replace(self, y):
        # Only y can come from a modified prefix, never x, V, the MLP or sparse neurons.
        q, k = (self.sparse + y).unbind(-3)
        att = self.ad.attend(self.x, q, k, v=self.v)
        logits = self.suffix(att["out"])
        ka = measure.pattern_kl64(self.native_logp, att["logp"]).mean()
        kn = sum(measure.kl_from_logits(p, q).sum()
                 for p, q in zip(self.logits.split(128, 1), logits.split(128, 1))) / logits.shape[1]
        return torch.stack((ka, kn)), logits


def measure_doc(model, ad, arm, masks, tokens, vocab, table, med, means, groups, y, other, check=False):
    layer = ad.geometry.layer
    ref = Document(model, ad, tokens, arm, masks)
    ids = tokens[0].tolist()
    lists = vocab.book(ids)
    values, mass = {}, {}

    def score(name, block):
        kl, logits = ref.replace(block)
        values[name] = kl
        account = "mean" if name == f"full_{len(FRACTIONS)-1}" else name
        if account in PHANTOMS:
            mass[account] = book(logits[0], ids, lists)
        return logits

    clean_q, clean_k = y.unbind(-3)

    def score_sides(name, block):
        # Share the modified prefix, donor position and eligibility across all
        # three measurements. On the untouched side retain the clean dense A2
        # contribution. Document.replace always adds the original sparse part.
        score(name, block)
        q, k = block.unbind(-3)
        values["q_" + name] = ref.replace(torch.stack((q, clean_k), dim=-3))[0]
        values["k_" + name] = ref.replace(torch.stack((clean_q, k), dim=-3))[0]

    if check:
        torch.testing.assert_close(y, dense(arm, masks, ref.x))
    actual = score("all", y)
    if check:
        # Independent reference including the entire upstream model and the
        # usual unsplit A2 path through AttentionAdapter.replaced.
        expected = measure.logits_with(model, ad, tokens, lambda x: arm.attend(ad, x)["out"])
        # Per-logit errors can be large after the suffix even at negligible
        # distributional error (AttentionAdapter.self_check).
        kl = measure.kl_from_logits(expected, actual).mean()
        if not float(kl) < 1e-6:
            raise AssertionError(f"Full A2 vs split A2 KN: {float(kl)}")
        del expected
        out = ad.attend(ref.x, *(ref.sparse + y).unbind(-3), v=ref.v)["out"]
        replay = measure.logits_with(model, ad, tokens, lambda x: out)
        error = (replay - actual).abs().max() / replay.abs().mean().clamp_min(1e-12)
        if not float(error) < 2e-4:
            raise AssertionError(f"Suffix replay error: {float(error)}")
        del replay
    del actual
    fitted, eligible = table.lookup(tokens, y)
    score_sides("table", fitted)
    for key, value in calibration(y, table, eligible, other):
        score_sides(key, value)
    score("zero", torch.zeros_like(y))
    score("median", med)
    for mode in MODES[1:]:
        score_sides(mode, dense(arm, masks, prefix(model, tokens, mode, layer=layer)))
    for key, heads in groups.items():
        changed = prefix(model, tokens, selected=heads, means=means, layer=layer)
        score_sides(key, dense(arm, masks, changed))
    metrics = torch.stack(list(values.values())).cpu().numpy()
    if not np.isfinite(metrics).all():
        raise ValueError("Nonfinite A2 divergence")
    return dict(zip(values, metrics)) | {f"accounts_{k}": v for k, v in mass.items()} | {
        "coverage": float(eligible.float().mean())}


def transfers(data):
    """Expected gain if the loss from c went to p, z, a in their old proportions."""
    masses = {k: data[f"accounts_{k}"].mean(0) for k in PHANTOMS}
    original = masses["all"]
    rows = {}
    for case, new in masses.items():
        diff = new - original
        expected = -diff[0] * original[1:] / (1 - original[0]) if original[0] < 1 else None
        excess = diff[1:] - expected if expected is not None else None
        rows[case] = dict(cpza=new, delta_cpza=diff, expected_pza=expected, excess_pza=excess,
                          excess_p_plus_z=excess[:2].sum() if excess is not None else None)
    return rows


def _metric(data, groups, j, side=""):
    """Use the same intact A2 for S and a separate dose-response curve per side."""
    intact = data["all"][:, j]
    doses = [f"{kind}_{i}" for kind in ("eligible", "full") for i in range(1, len(FRACTIONS))]
    damage = {name: data[side + name][:, j] - intact for name in ("table", *doses, *MODES[1:], *groups)}
    damage["all"] = np.zeros_like(intact)
    row = estimates(damage, (*MODES, *groups))
    row["intact"] = intact.mean()
    if not side:
        row.update(zero_damage=(data["zero"][:, j] - intact).mean(),
                   median_damage=(data["median"][:, j] - intact).mean())

    cases = row["context"]["cases"]
    for name, prefix, output in (("induction", "control_", "comparison"),
                                 ("previous", "previous_control_", "previous_comparison")):
        if name in groups:
            controls = [cases[k]["f"]["value"] for k in groups if k.startswith(prefix)]
            observed = cases[name]["f"]["value"]
            if controls and observed is not None and None not in controls:
                row[output] = dict(controls_median=np.median(controls),
                                   n_controls_ge=sum(x >= observed for x in controls))
    if "previous" in groups and "induction" in groups:
        curve = np.column_stack([damage["all"]] + [damage[f"full_{i}"] for i in range(1, len(FRACTIONS))])
        row["previous_minus_induction"] = difference(curve, damage["previous"], damage["induction"])
    return row


def summarize_seed(data, groups):
    result = dict(phantoms=transfers(data), coverage=data["coverage"].mean(), groups=groups)
    result["sides"] = {s: {key: _metric(data, groups, j, s + "_") for j, key in enumerate(METRICS)}
                       for s in ("q", "k")}
    for j, key in enumerate(METRICS):
        result[key] = _metric(data, groups, j)
    return result
