"""Exploratory E1 on primary windows of the existing A1 and A2 runs.

Only the first slice of each offset-indexed array is requested from the ZIP
stream. The credit arrays have no offset axis (evaluate._credit_pass). The
full collect.collect would also read other windows and the decomposition.
"""

from __future__ import annotations

from hashlib import sha256
from zipfile import ZipFile

import numpy as np

from . import collect, endpoints as ep, stats
from .config import EvalCfg, config_from_dict
from .paths import RunPaths
from .utils import read_json, sha256_file


def _first(archive, key):
    """Read exactly one contiguous offset from a numeric np.savez_compressed member."""
    with archive.open(key + ".npy") as stream:
        fmt = np.lib.format
        read_header = {(1, 0): fmt.read_array_header_1_0, (2, 0): fmt.read_array_header_2_0}
        shape, fortran, dtype = read_header[fmt.read_magic(stream)](stream)
        if len(shape) != 3 or min(shape) < 1 or fortran or dtype != np.float32:
            raise ValueError(f"Expected C-contiguous [offset, ..., ...] float32 for {key}")
        n = shape[1] * shape[2]
        row = np.frombuffer(stream.read(n * dtype.itemsize), dtype=dtype, count=n)
        if not np.isfinite(row).all():
            raise ValueError(f"Nonfinite primary {key}")
        return row.reshape(shape[1:]).astype(np.float64)


def dense_masks(paths: RunPaths, seed: int) -> dict[str, np.ndarray]:
    """A2 primary masks, including empty sides. The first offset must be zero."""
    entry = read_json(paths.eval_json(seed, "A2"))
    if (entry["seed"] != seed or entry["arm"] != "A2" or entry["offsets"][0] != 0
            or entry["weights_sha256"] != sha256_file(paths.weights(seed, "A2"))):
        raise ValueError("A2 rates do not match the run")
    with ZipFile(paths.eval_npz(seed, "A2")) as archive:
        rates = {s: _first(archive, "rate_" + s) for s in ep.SIDES}
    if any(np.any((r < 0) | (r > 1)) for r in rates.values()):
        raise ValueError("Invalid firing rate")
    threshold = EvalCfg().dense_primary
    masks = {s: r >= threshold for s, r in rates.items()}
    for side, mask in masks.items():
        expected = entry["rates"][side]["per_head"]["n_dense"][str(threshold)]
        if not np.array_equal(mask.sum(-1), expected):
            raise ValueError(f"Inconsistent primary {side} mask")
    return masks


def _credit(path, masks, n_docs, summary):
    """Numerator and denominator by document, and head summaries for each side."""
    num, den, heads = [], [], {}
    with np.load(path, allow_pickle=False) as arrays:
        links = arrays["n_links_doc_head"]
        for side, mask in masks.items():
            credit = arrays[f"credit_{side}_doc"].astype(np.float64)
            if (credit.shape != (n_docs, *mask.shape) or credit.shape[:2] != links.shape
                    or not np.isfinite(credit).all() or (credit < 0).any()
                    or (credit.sum(-1) > links + 1e-3).any()):
                raise ValueError(f"Invalid {side} credit on primary links")
            dense = np.einsum("dhm,hm->dh", credit, mask)
            total = credit.sum(-1)
            num.append(dense.sum(1))
            den.append(total.sum(1))
            if (links.sum() != summary["n_links"]
                    or round(total.sum()) != summary[side]["n_links_positive_mass"]):
                raise ValueError(f"Inconsistent {side} credit denominator")
            heads[side] = dict(n_dense=mask.sum(1), links=links.sum(0),
                               positive_links=np.rint(total.sum(0)).astype(int),
                               dc=[a / b if b else None for a, b in zip(dense.sum(0), total.sum(0))])
    return np.stack(num), np.stack(den), heads


def _arm(reader, name):
    """Read only the inputs to E1 and the M_L proviso, checking the run stamps."""
    rows, objectives = [], []
    paths = reader.paths
    for seed in reader.seeds:
        meta = read_json(paths.arm_meta(seed, name))
        ev = read_json(paths.eval_json(seed, name))
        for record in (meta, ev):
            if (record["seed"] != seed or record["arm"] != name or record["config_sha256"] != reader.sha
                    or record["experiment"] != paths.experiment):
                raise ValueError(f"Mismatched run for {name}, seed {seed}")
        if (ev["offsets"][0] != 0 or ev["n_docs"] != reader.D or ev["seq_len"] != reader.T
                or ev["weights_sha256"] != sha256_file(paths.weights(seed, name))):
            raise ValueError(f"Mismatched primary evaluation for {name}, seed {seed}")
        kl = {}
        with ZipFile(paths.eval_npz(seed, name)) as archive:
            for m, key in collect.KL_KEY.items():
                tok = _first(archive, key + "_tok")
                if tok.shape != (reader.D, reader.T) or not np.isclose(
                        tok.mean(), ev["fidelity"]["0"][key], rtol=collect.FIDELITY_RTOL, atol=0):
                    raise ValueError(f"Inconsistent {m} for {name}, seed {seed}")
                kl[m] = tok.mean(1)
        rows.append(kl)
        objectives.append(collect.finite(meta.get("heldout_loss")))
        # Only training_gap and parity consume these records, neither loads the full evaluation.
        rate = {s: ev["rates"][s]["mean"] * ev["rates"][s]["n_neurons"] for s in ep.SIDES}
        reader.runs[name, seed] = collect._Run(seed, name, meta, ev, ev["npz_sha256"],
                                                {"primary": kl}, relu={"rate_sum_eval": rate})
    return dict(seeds=reader.seeds, kl={"primary": {m: np.stack([r[m] for r in rows]) for m in ep.MEASURES}},
                objective=None if None in objectives else np.array(objectives))


def _decision(bundle, weights):
    """Keep the registered 52 slots, including uncomputed tests. Let endpoints apply E1."""
    fam = ep.Family("main", ep.MAIN_FAMILY)
    rd = ep.Reading("main", ("dauerfeuer", "gap"), "A1", "A2",
                    other_start=bundle["design"].get("budget_dense_start"))
    ep.add_tests(fam, rd, bundle, weights)
    # SK normally enters via E4. We only have the intact and removal stages.
    block = bundle["blocks"]["A2"]["primary"]
    for m in ep.MEASURES:
        intact = block["kl_stage"][m][:, 0]
        ep._add_ratio(fam, f"main:SK_{m}", ep._damage(block, m, "none"), intact, weights, ep.SESOI)
    fam.close()
    result = ep.reading_states(fam, rd, bundle)
    state = {stats.PASS: "erfüllt", stats.FAIL: "widerlegt", stats.UNCLEAR: "unklar"}
    details = result["details"]
    details["training_gap_grows"] = ep.training_gap_grows(bundle)
    return dict(state=state[result["states"]["dauerfeuer"]], n_dense=details["dauerfeuer"]["n_dense"],
                details=details, tests=fam.table(), family_size=fam.size)


def evaluate(paths: RunPaths, seeds, zero_kl, *, intact_kl=None):
    """Absolute KA and KN under removal, shape [seed, document]. No model or disk writes."""
    seeds = list(seeds)
    try:
        masks = [dense_masks(paths, s) for s in seeds]
    except FileNotFoundError as exc:
        return dict(state="unklar", n_dense=None, missing=str(exc.filename))
    counts = np.array([[pair[s].sum() for s in ep.SIDES] for pair in masks])
    try:
        cfg = config_from_dict(read_json(paths.config_json)["config"])
        if (cfg.name != paths.experiment or seeds != cfg.seeds or cfg.data.eval_offsets[0] != 0
                or cfg.eval.dense_primary != EvalCfg().dense_primary):
            raise ValueError("Expected the complete run at the original primary threshold")
        reader = collect._Collector(cfg, paths.out_root)
        arms = {name: _arm(reader, name) for name in ("A1", "A2")}
        credits = [_credit(paths.eval_npz(s, "A2"), mask, reader.D, reader.runs["A2", s].ev["credit"])
                   for s, mask in zip(seeds, masks)]
    except FileNotFoundError as exc:
        return dict(state="unklar", n_dense=counts.tolist(), missing=str(exc.filename))
    parity = {}
    other = cfg.design.budget_dense_start
    if other and all(path(s, other).is_file() for s in seeds
                     for path in (paths.eval_npz, paths.eval_json, paths.arm_meta, paths.weights)):
        arms[other] = _arm(reader, other)
        check = reader.parity(other, [reader.runs[other, s] for s in seeds])
        if check and not any(np.isnan(v).any() for v in check.values()):
            parity[other] = check
    stages = {}
    for m, ref in arms["A2"]["kl"]["primary"].items():
        baseline = ref if intact_kl is None else np.asarray(intact_kl[m])
        zero = np.asarray(zero_kl[m])
        if (baseline.shape != ref.shape or zero.shape != ref.shape or not np.isfinite(zero).all()
                or not np.allclose(baseline.mean(1), ref.mean(1), rtol=collect.INTACT_RTOL, atol=0)):
            raise ValueError(f"Check primary {m} against the original evaluation")
        stages[m] = np.stack([baseline, zero], axis=1)
    num, den, heads = zip(*credits)
    block = dict(n_dense=counts, dc_num=np.stack(num), dc_den=np.stack(den), kl_stage=stages)
    bundle = dict(design=reader.design, arms=arms, blocks={"A2": {"primary": block}},
                  training_gap=reader.training_gap(), chain={"budget": parity})
    w = stats.bootstrap_weights(reader.D, cfg.eval.bootstrap_reps, cfg.eval.bootstrap_seed)
    result = _decision(bundle, w)
    primary = [pair[side] for pair in masks for side in ep.SIDES]
    primary.extend(a["kl"]["primary"][m] for a in arms.values() for m in ep.MEASURES)
    result.update(heads=heads, training_gap=bundle["training_gap"], primary_sha256=sha256(
        b"".join(x.tobytes() for x in (*primary, *num, *den, *stages.values()))).hexdigest())
    return collect.jsonable(result)
