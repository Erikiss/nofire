"""Position-zero tests, paired V22 intervals and conditional dose response."""

from __future__ import annotations

import resource
import time

import numpy as np
import torch
import torch.nn.functional as F

from .anker_five import select_five
from .anker_model import forward, intervention_args, load_model, parallel_docs
from .anker_search import hu_documents, last_loss, singletons
from .communities_io import Ledger
from .config import load_config
from .entropie import CONFIG
from .entstehung_io import documents
from .laesion_scaling import HEADS
from .precision import measurement_mode
from .session import data_tag
from .utils import atomic_save_npz, read_json, sha256_file, write_json

MIN_QUERY = read_json(HEADS)["min_query_pos"]
ACTIVE = ("five", "mlp", "open")


def inputs(root, n):
    ids = documents(root)[:n]
    path = root / "eval_docs.npy"
    if not path.is_file():
        path = root / data_tag(load_config(CONFIG)) / path.name
    if sha256_file(path) != read_json(HEADS)["pool_sha256"]["eval_docs"]:
        raise ValueError("Expected the original document pool for next-token targets")
    # The model only receives window 0. The next token is a label, never an input.
    labels = np.load(path, allow_pickle=False, mmap_mode="r")[:n, ids.shape[1]].copy()
    return torch.from_numpy(ids).long(), torch.from_numpy(labels).long()


def observe(model, tokens, targets, layer, **kwargs):
    mass, direction = [], {"layer": layer}
    x = forward(model, tokens, sinks=mass, direction=direction, **kwargs)
    weights = torch.stack(mass, dim=1)
    return dict(sink=weights.mean(-1), sink32=weights[:, :, MIN_QUERY:].mean(-1),
                loss=last_loss(model, x[:, -1], targets), direction=direction["x"])


def _checked(ledger, event, path):
    if not ledger.get(event):
        return False
    record, = ledger.get(event)
    if sha256_file(path) != record["sha256"]:
        raise ValueError(f"Changed file {path.name}")
    return True


def _save_record(ledger, event, path, started):
    ledger.append(event, sha256=sha256_file(path), seconds=round(time.monotonic()-started, 2),
                  peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def measure(ledger, model, ids, labels, layer, name, **kwargs):
    path = ledger.dest / f"cause_{name}.npz"
    if not _checked(ledger, f"cause_{name}", path):
        started = time.monotonic()
        workers = ledger.get("pythia_plan")[0]["workers"]

        def compute(replica, subset):
            rows = []
            for i in range(subset.start, subset.stop):
                rows.append(observe(replica, ids[i:i+1], labels[i:i+1], layer, **kwargs))
                if subset.start == 0 and (i == 0 or (i+1) % 8 == 0):
                    print(name, "worker 1", i+1, "of", subset.stop, round(time.monotonic()-started, 2), flush=True)
            return rows

        blocks = parallel_docs(model, len(ids), workers, compute)
        rows = [row for block in blocks for row in block]
        arrays = {key: torch.cat([r[key] for r in rows]).numpy() for key in rows[0]}
        if not all(np.isfinite(a).all() for a in arrays.values()):
            raise ArithmeticError("Nonfinite causal measurement")
        atomic_save_npz(path, **arrays)
        _save_record(ledger, f"cause_{name}", path, started)
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def interval(x):
    lo, hi = np.quantile(x[1:], [.025, .975])
    return dict(value=float(x[0]), lo=float(lo), hi=float(hi))


def summarize(arms):
    n = len(arms["base"]["loss"])
    rng = np.random.default_rng(0)
    draws = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1/n), 2000)]) / n
    result = {}
    for key, arm in arms.items():
        loss = draws @ arm["loss"]
        stats = dict(loss=interval(loss), loss_change=interval(loss - draws @ arms["base"]["loss"]))
        for field in ("sink", "sink32"):
            values = draws @ arm[field]
            baseline = draws @ arms["base"][field][:, 10]
            stats[field] = [interval(x) for x in values.T]
            stats["reduction_" + field] = interval(1 - values[:, 10]/baseline)
        result[key] = stats
    return result


def decision(stats):
    five, opened = [stats[key]["reduction_sink"] for key in ("five", "open")]
    if five["hi"] < .5 and opened["lo"] > .5:
        return "bestätigt"
    if five["lo"] > .5 or opened["hi"] < .5:
        return "widerlegt"
    return "offen"


def strongest(stats, neurons):
    reductions = {k: stats[k]["reduction_sink"]["value"] for k in ACTIVE}
    best = max(reductions, key=reductions.get)
    if reductions[best] < .5:
        return None
    return dict(name=best, neurons=neurons if best == "five" else [])


def qualifying(ledger, checks):
    """Require a completed task 3 locally or a verified copy from the CPU run."""
    source = ledger if ledger.get("senke") else Ledger(checks)
    path = source.dest / "senke.json"
    if not _checked(source, "senke", path):
        raise ValueError("Task 3 result required")
    record = read_json(path)
    return strongest(record["arms"], record["selection"]["neurons"])


def log_width(doses, y):
    """10–90 width vs. log dose. Avoid an onset claim for multiple crossings."""
    if abs(y[-1] - y[0]) < 1e-12:
        return None
    normalized = (np.asarray(y)-y[0]) / (y[-1]-y[0])
    points = []
    for q in (.1, .9):
        hits = np.flatnonzero(np.diff(normalized >= q))
        if len(hits) != 1:
            return None
        i = int(hits[0])
        points.append(np.interp(q, normalized[i:i+2], np.log(doses[i:i+2])))
    return float(points[1]-points[0])


def dose(ledger, model, ids, labels, selection, five):
    doses = np.unique(np.append(np.geomspace(.001, 3., 17), 1.))
    layer, neuron = five["neurons"][0]
    others = [(i, j, 0.) for i, j in five["neurons"][1:]]
    series = [measure(ledger, model, ids, labels, layer, f"dose_{i:02d}",
                      edits=[(layer, neuron, float(a)*selection["value"]), *others])
              for i, a in enumerate(doses)]
    ref = torch.from_numpy(series[int(np.argmax(doses == 1.))]["direction"]).double()
    cosines = [float(F.cosine_similarity(torch.from_numpy(x["direction"]).double(), ref).mean())
               for x in series]
    sinks = [float(x["sink"][:, 10].mean()) for x in series]
    sw, cw = log_width(doses, sinks), log_width(doses, cosines)
    return dict(doses=doses.tolist(), sink=sinks, cosine=cosines, width_sink=sw, width_cosine=cw,
                faster=sw < cw if sw is not None and cw is not None else None)


def cause(data_root, models, ledger, n):
    path = ledger.dest / "senke.json"
    if _checked(ledger, "senke", path):
        return
    from .anker_senke import measurement

    started = time.monotonic()
    selection = measurement("main", data_root, models, ledger, ledger.get("senke_plan")[0]["n_docs"])["selection"]
    ids, labels = inputs(data_root, n)
    model, tokenizer, _ = load_model(models, "main")
    with measurement_mode():
        order = ledger.dest / "five.json"
        if not _checked(ledger, "five", order):
            reference = hu_documents(data_root, tokenizer, "reference", 256, 64)
            five = select_five(model, selection, singletons(tokenizer)[1], reference)
            write_json(order, five)
            _save_record(ledger, "five", order, started)
        five = read_json(order)
        layer = selection["layer"]
        arms = {"base": measure(ledger, model, ids, labels, layer, "base")}
        for case in ACTIVE:
            kwargs = intervention_args(dict(name=case, neurons=five["neurons"]))
            arms[case] = measure(ledger, model, ids, labels, layer, case, **kwargs)
        for i, neurons in enumerate(five["controls"]):
            key = f"control_{i:02d}"
            arms[key] = measure(ledger, model, ids, labels, layer, key,
                                **intervention_args(dict(name="five", neurons=neurons)))
        stats = summarize(arms)
        curve = None
        if stats["five"]["reduction_sink"]["value"] >= .25:
            curve = dose(ledger, model, ids, labels, selection, five)
    write_json(path, dict(arms=stats, selection=five, docs=n, length=ids.size(1), min_query=MIN_QUERY,
                          V22=decision(stats), dose=curve, intervention=strongest(stats, five["neurons"])))
    _save_record(ledger, "senke", path, started)
    print("V22", decision(stats), flush=True)
