"""Local release validation and append-only experiment record."""

from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path

from .communities_llama import D_MLP, SETTINGS
from .communities_selection import GAMMAS
from .utils import read_json, sha256_file

RELEASE = "2026-11-12-4c7e9dd"
MANIFEST = Path(__file__).resolve().parents[1] / "docs" / "communities_release.tsv"


def release(root: Path):
    """Verify the bytes actually parsed. Only checksums, paths and sizes ship here."""
    hashes, rows = {}, []
    records = MANIFEST.read_text(encoding="ascii").splitlines()
    for line in records[1:]:
        name, size, digest = line.split("\t")
        raw = (root / name).read_bytes()
        if len(raw) != int(size) or sha256(raw).hexdigest() != digest:
            raise ValueError(f"Release checksum mismatch: {name}")
        hashes[name] = digest
        data = json.loads(raw)
        if name == "index.json":
            if data["model"] != "Llama-3.1-8B" or set(data["stats"]["gammas"]) != set(GAMMAS):
                raise ValueError("Unexpected model or resolutions")
            index = {f"communities/{r['id']}.json": r for r in data["communities"]}
            continue
        ref = index.pop(name)
        members = [n["layer"] * D_MLP + n["idx"] for n in data["neurons"]]
        if (data["id"] != ref["id"] or data["gamma"] != ref["gamma"]
                or data["format"] != "compact-v2" or data["gamma"] not in GAMMAS
                or len(members) != len(set(members)) or len(members) != ref["total"]["n_neurons"]
                or any(not 0 <= n["layer"] <= 29 or not 0 <= n["idx"] < D_MLP for n in data["neurons"])):
            raise ValueError(f"Release detail disagrees with index: {name}")
        if data["id"] == SETTINGS["kat_community"]:
            detail = data
        if len(members) >= 2:
            rows.append(dict(id=data["id"], gamma=data["gamma"], members=members))
    if index:
        raise ValueError("Missing community details")
    return rows, detail, hashes


def canonical(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


class Ledger:
    def __init__(self, dest):
        self.dest = dest
        self.path = dest / "ledger.jsonl"
        self.entries = []
        self.head = "0" * 64
        if self.path.exists():
            for raw in self.path.read_bytes().splitlines(keepends=True):
                row = json.loads(raw)
                if canonical(row) + b"\n" != raw:
                    raise ValueError("Corrupt ledger encoding")
                digest = row.pop("sha256")
                if row["previous"] != self.head or digest != sha256(canonical(row)).hexdigest():
                    raise ValueError("Invalid ledger hash chain")
                self.head = digest
                self.entries.append(row)

    def append(self, event, **data):
        row = dict(previous=self.head, event=event, data=data)
        digest = sha256(canonical(row)).hexdigest()
        with self.path.open("ab") as file:
            file.write(canonical(dict(**row, sha256=digest)) + b"\n")
            file.flush()
            os.fsync(file.fileno())
        self.head = digest
        self.entries.append(row)

    def get(self, event):
        return [e["data"] for e in self.entries if e["event"] == event]

    def frozen(self, settings):
        entries = self.get("auswahl")
        if len(entries) != 1 or self.get("bestaetigung"):
            raise ValueError("Need exactly one selection and no prior confirmation")
        entry = entries[0]
        i = next(i for i, e in enumerate(self.entries) if e["event"] == "auswahl")
        if [e["event"] for e in self.entries[:i]][-2:] != ["eingaben_0", "pruefungen_0"]:
            raise ValueError("Incomplete selection checks")
        for name, digest in entry["files"].items():
            if sha256_file(self.dest / name) != digest:
                raise ValueError(f"Changed selection file: {name}")
        if not {"auswahl.json", "beispiele.json", "auswahl_summary.json"} <= entry["files"].keys():
            raise ValueError("Incomplete selection record")
        choice = read_json(self.dest / "auswahl.json")
        if (choice["settings"] != settings or choice["offset"] != 0 or not choice["selected"]
                or choice["inputs"] != self.get("eingaben_0")[-1]):
            raise ValueError("Selection, settings or inputs changed")
        return choice, entry["files"]["auswahl.json"]

    def bind_rules(self, raw, rules, digest):
        record = dict(selection=digest, file_sha256=sha256(raw).hexdigest(), rules=rules)
        old = self.get("erklaerungen")
        if old:
            if old != [record]:
                raise ValueError("Explanations changed after commitment")
        else:
            self.append("erklaerungen", **record)
