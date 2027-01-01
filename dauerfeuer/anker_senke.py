"""CPU measurements with a mandatory Qwen positive control."""

from __future__ import annotations

import gc
from pathlib import Path
import resource
import time

import numpy as np
import torch
import transformers

from .anker_model import load_model, parallel_docs, pin
from .anker_search import HU_FILES, LENGTHS, gate, hu_documents, known_neuron, loss_matrix, select, singletons, summarize
from .entstehung_io import CHECKPOINTS, CHECKS, documents
from .gegenereignis_tokens import WINDOW_SHA
from .precision import measurement_mode
from .utils import atomic_save_npz, read_json, sha256_file, write_json


def measurement(key, data_root, models, ledger, n, workers=1):
    dest = ledger.dest
    files = [dest / f"search_{key}.{suffix}" for suffix in ("json", "npz")]
    event = f"search_{key}"
    if ledger.get(event):
        if [sha256_file(f) for f in files] != ledger.get(event)[0]["sha256"]:
            raise ValueError(f"Changed search files for {key}")
        return read_json(files[0])
    start = time.monotonic()
    print("Loading", key, flush=True)
    model, tokenizer, meta = load_model(models, key)
    lengths = (256,) if key in CHECKPOINTS and key != 143000 else LENGTHS
    if key == "qwen":
        ids = hu_documents(data_root, tokenizer, "evaluation", n, 513)
    else:
        ids = torch.from_numpy(documents(data_root)[:n]).long()
    with measurement_mode():
        selection = select(model, *singletons(tokenizer))
        print(key, selection, flush=True)
        if key == "qwen" and not known_neuron(selection):
            ledger.append("stop_search", selection={**selection, "projections": list(selection["projections"].values())})
            raise ValueError("Qwen search failed. Stop.")

        def compute(replica, rows):
            return loss_matrix(replica, ids[rows], selection, lengths, verbose=rows.start == 0)

        losses = np.concatenate(parallel_docs(model, n, workers, compute))
    row = dict(key=key, inputs=meta, docs=n, lengths=lengths, selection=selection, losses=summarize(losses, lengths))
    if key in CHECKPOINTS:
        row["sink"] = read_json(CHECKS / "cpu.json")["steps"][str(key)]["sink"]
    write_json(files[0], row)
    atomic_save_npz(files[1], losses=losses)
    ledger.append(event, sha256=[sha256_file(f) for f in files], seconds=round(time.monotonic()-start, 2),
                  peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print(key, row["losses"]["pooled"], flush=True)
    return read_json(files[0])


def run(out, data_root, models, ledger, *, n_docs=64, n_sink=64):
    spec = dict(torch=str(torch.__version__), transformers=transformers.__version__, numpy=np.__version__,
                threads=torch.get_num_threads(), qwen_docs=64, n_docs=n_docs, n_sink=n_sink,
                hu=HU_FILES, window=WINDOW_SHA, cpu=sha256_file(CHECKS / "cpu.json"),
                models={str(k): list(pin(k)) for k in ["qwen", "70m", "160m", "main", *CHECKPOINTS]})
    if not ledger.get("senke_plan"):
        ledger.append("senke_plan", **spec)
    elif ledger.get("senke_plan") != [spec]:
        raise ValueError("Changed run settings")
    qwen = measurement("qwen", data_root, models, ledger, 64)
    if not gate(qwen["selection"], qwen["losses"]["pooled"]):
        raise ValueError("Qwen positive control failed. Stop.")
    workers = min(4, torch.get_num_threads())
    source = {name: sha256_file(Path(__file__).with_name(f"anker_{name}.py"))
              for name in ("cause", "model", "search", "senke", "five")}
    details = dict(workers=workers, threads_per_worker=1, code=source)
    if not ledger.get("pythia_plan"):
        ledger.append("pythia_plan", **details)
    elif ledger.get("pythia_plan") != [details]:
        raise ValueError("Changed Pythia implementation or worker count")
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        _pythia(data_root, models, ledger, n_docs, n_sink, workers)
    finally:
        torch.set_num_threads(previous)


def _pythia(data_root, models, ledger, n_docs, n_sink, workers):
    for key in ["70m", "160m", "main", *CHECKPOINTS]:
        gc.collect()
        measurement(key, data_root, models, ledger, n_docs, workers)
    from .anker_cause import cause
    cause(data_root, models, ledger, n_sink)
