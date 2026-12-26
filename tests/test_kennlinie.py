"""checks/kennlinie, the operating characteristic of the rule (section 14 of the preregistration).

- ``sim.py`` writes the inputs in the form the rule code reads since wave 2b (neighbour control per
  query head, neighbour values of F as pairs of neighbour and block, the plan in the design) and
  derives them from the layer form without a new random number: the layer form, the variances of
  the document noise and the state of the generator after the bundle are those of ``sim.py`` at
  commit 4f98f41 (known answers in :data:`LAYER_FORM`, made with :func:`fingerprint` from that
  file), and the per-head form is what ``add_head_keys`` of
  ``tests/test_endpoints_rule_variants_gates.py`` derives from the layer form.
- ``run.py`` makes an analysis in which the rule code names an input problem an error row, never a
  row with a verdict, and ends with status 5 when an experiment ended in an error row; it records
  the argv it was given, from which ``compare.py`` reads which experiments a run asked for.
- ``compare.py`` names every experiment that both sides asked for and that lacks a verdict on a
  side, and ends with status 1 then.
"""
from __future__ import annotations

import copy
import gzip
import hashlib
import importlib.util
import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

from dauerfeuer import endpoints

ROOT = Path(__file__).resolve().parents[1]
KL = ROOT / "checks" / "kennlinie"
sys.path.insert(0, str(KL))                  # run.py imports sim, compare.py imports run and tables
import compare  # noqa: E402
import run  # noqa: E402
import sim  # noqa: E402
import tables  # noqa: E402

for _mod in (compare, run, sim, tables):
    assert Path(_mod.__file__).resolve().parent == KL.resolve(), _mod.__file__


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


add_head_keys = _load("_rule_variants_gates_for_kennlinie", ROOT / "tests" / "test_endpoints_rule_variants_gates.py").add_head_keys

NEW_DESIGN = ("kind", "planned", "n_docs", "n_docs_subspace", "n_draws", "n_nb_f", "full_plan")
NEW_NEIGHBORS = ("ka_damage_head", "covered", "ka_dense_head", "uncovered_damage_share")


def fingerprint(x) -> str:
    """SHA-256 over a canonical encoding of ``x``: dicts with their keys sorted (by type name and
    repr), lists and tuples in order, arrays and numpy scalars with dtype, shape and bytes, floats
    with their IEEE bytes, ints, bools, strings and None.  Equal fingerprints mean the same
    structure and the same numbers bit for bit."""
    h = hashlib.sha256()

    def walk(v) -> None:
        if isinstance(v, dict):
            h.update(b"{%d" % len(v))
            for k in sorted(v, key=lambda k: (type(k).__name__, repr(k))):
                walk(k)
                walk(v[k])
            h.update(b"}")
        elif isinstance(v, (list, tuple)):
            h.update(b"[%d" % len(v) if isinstance(v, list) else b"(%d" % len(v))
            for y in v:
                walk(y)
            h.update(b"]")
        elif isinstance(v, np.ndarray):
            h.update(f"a{v.dtype.str}{v.shape}".encode())
            h.update(np.ascontiguousarray(v).tobytes())
        elif isinstance(v, np.generic):                  # before float: np.float64 is a float
            h.update(f"g{v.dtype.str}".encode())
            h.update(v.tobytes())
        elif isinstance(v, bool):                        # before int: a bool is an int
            h.update(b"T" if v else b"F")
        elif isinstance(v, int):
            h.update(b"i%d;" % v)
        elif isinstance(v, float):
            h.update(b"f" + struct.pack("<d", v))
        elif isinstance(v, str):
            h.update(b"s" + v.encode() + b"\0")
        elif v is None:
            h.update(b"N")
        else:
            raise TypeError(f"no canonical encoding for {type(v).__name__}")

    walk(x)
    return h.hexdigest()


def layer_form(bundle: dict) -> dict:
    """The bundle in the form ``sim.py`` wrote before wave 2c: without the design keys and the
    per-head neighbour arrays that wave 2c added, and with every neighbour value of F as the
    neighbour's sums alone.  The input is not changed."""
    out = dict(bundle)
    out["design"] = {k: v for k, v in bundle["design"].items() if k not in NEW_DESIGN}
    if "neighbors" in bundle:
        out["neighbors"] = {k: v for k, v in bundle["neighbors"].items() if k not in NEW_NEIGHBORS}
    out["subspace"] = dict(bundle["subspace"])
    out["subspace"]["neighbors"] = {p: [e["nb"] for e in v] for p, v in bundle["subspace"]["neighbors"].items()}
    return out


def build(mod, key: tuple):
    """``mod.bundle_for(*key)`` and the state of the generator it drew from, after the call."""
    made = []
    real = np.random.default_rng

    def capture(seed):
        g = real(seed)
        made.append(g)
        return g

    np.random.default_rng = capture
    try:
        bundle, sg, su = mod.bundle_for(*key)
    finally:
        np.random.default_rng = real
    assert len(made) == 1, key
    return bundle, sg, su, made[0].bit_generator.state


# key -> fingerprints, from sim.py at commit 4f98f41 (SHA-256 88f8ff64d310f090d893011d17760142f24aab12fb2e7365426599f7c6c22ae5):
# (bundle, sg, su), the generator state after the bundle, the 3-seed slice of a 5-seed bundle (else None)
LAYER_FORM = {
    ('H1', 0.02, 3.0, 7, 3): ("34807e296eb9c29a5e28a53fdf1d4bf42ca5434db96d89bc586cfa1b4f153481",
                              "a8baccee524915ff1bbcfd27ee109fe0c74af3c967c30a7a8103d92ba4004f14",
                              None),
    ('H2', 0.02, 3.0, 7, 3): ("504c4dc73a582131d20d7d2fc0a6264ad415e870a2affd5811817a41b494f0c7",
                              "fe51c6af42d6e6635e67fdf9e913a0918cc1d101255a0613a95ba45d1edc86a1",
                              None),
    ('N1', 0.02, 3.0, 7, 3): ("e396cf140cbca3fffa6dd0de36ce4ce6d69f5d2565281c6434a0e572b6592da8",
                              "172e6ecdcb11ebf2861f8c9c81fd1473d83910ec52929f5763fb13646bbdb71b",
                              None),
    ('N2g0', 0.02, 3.0, 7, 3): ("643066546d82fe3f152cb6d2570a927aaa89de5a196808ec335a56446e396df3",
                                "5272bc734e61afe1b099ddc20439e41c5b523d885f403b280fdff3daac699ed6",
                                None),
    ('N2g2', 0.02, 3.0, 7, 3): ("117f2839f13b7e3b5bb31fd4b2569890c5ca2eb89bc71ff42c0a5f2494a8a741",
                                "e98202e187a391b3ae60b927ca857db50d0b8f8abb32a4df914793e762d05b65",
                                None),
    ('N2g5', 0.02, 3.0, 7, 3): ("7018a9f48af45bd78b626db100d99cd6ff731c0889d6f49436dcfa011f9c9e35",
                                "f7c073c567b9bb6798bfc5dc848d24b7ee694c53983cc21f20c80f2db7c00cc7",
                                None),
    ('N3', 0.02, 3.0, 7, 3): ("757dfb2d54f4f6c928408d2e868fb8f77a4b09bfa453892dc16f84a417752c67",
                              "d9d3b4c33133e1c49ef510b592bdc2ab03c76e848ed16a9d810ae54bcfd7c7c7",
                              None),
    ('N4', 0.02, 3.0, 7, 3): ("d3e548189eb1e70155e81244e2abb5c08111b9bfeda198cd30a2f8b34cd2c9ea",
                              "2439581fc1677610afd21f98a535f85dd14229580a6bc739fda4c7abd53c07bc",
                              None),
    ('N5', 0.02, 3.0, 7, 3): ("c3143dfe7542698e9150c8d9cb737a43acd02a7353498d1d6fc0c31d5cb04263",
                              "29a30400b2155de0eb47761f4f0ec5cdf631c5271a7cbecabcb3e3c34d4b8af8",
                              None),
    ('N6', 0.02, 3.0, 7, 3): ("aea38b43f0018963464d12a19037366ebf0d051cc57b72a573c4a70d8e2a501a",
                              "130655859fe9557f3f7207ee05e4c7e835ccbee4f13d7fc9ff961dd7c563d882",
                              None),
    ('A1', 0.02, 3.0, 7, 3): ("5fed4336953934aef0da3bc0cdd228df45e15186b48952be72517ee1b1f7c95d",
                              "d91ba4f62ff2c231384f4147a5074f95f52ef59766b18140667cf15cc53da33b",
                              None),
    ('A2', 0.02, 3.0, 7, 3): ("4044fcc9709a11edf386f96d5fabaf091f00f35a5b5dfa3525e02aaf1479f069",
                              "69a43b33ba0b62cacd6d3d3e1ed4ae9d35239d60412d63c4141f2cda42369a3f",
                              None),
    ('A3', 0.02, 3.0, 7, 3): ("5c93c7dad5a5fa0d3e0f63b1f6216f3ff5f5ba7d24e0181e53a05646d3aedcaf",
                              "577ce6e7e7fb677c057803f4fe7b715c441ef04ea1778ba859f613eb2854e1af",
                              None),
    ('A4', 0.02, 3.0, 7, 3): ("f48eb8901022eab96a8b302b0452c0dceb864243aace3439630b339f10d5c5cf",
                              "a71b6be3937b2d366b65bbee58451e4208f0f22ff946ecb7c53e8dafff10fb47",
                              None),
    ('H1', 0.01, 0.0, 0, 3): ("65f5cadcb333c38ab0733051870beef2a3ecad0cef2322368dfe56053f2ad1d9",
                              "ef45b9414b5628cb60bffea67ca930f586fe51b268c069cb594a7baa9c235eee",
                              None),
    ('A3', 0.05, 0.0, 4, 3): ("d855de0b5cb1579826666fa50d15913c4f128f54d97a68c46856f6e9e5f708a5",
                              "6b3daf98a4e93899bcec122b98020a054bac32b4f0995cd205fdec6fff2d7dc1",
                              None),
    ('H1', 0.05, 0.0, 1, 5): ("1eb688dff06cea35b56fb0f98635ee38ab90b3b5fc3aea83cd41a8a044f4dd0e",
                              "8314c82512d9a40b7a1dfbe7d964ff58ab031b3e5a7b083d5a99057559136da5",
                              "b504ecb76dfb942ebdebd2e881109e36f1874eb6f0a76b5f4b0718c3e5315494"),
    ('A3', 0.05, 3.0, 9, 5): ("597ceb34eb48b80615bc6f5afe81601cb76189b84888658cb6eae3136d3badfc",
                              "30e8becdb55962796d6bb2c621ea92c1f20b8a997340b1e7c46ed9db71c61b03",
                              "36cf180c1687a25f6794920132cbcf6900c31b5b8e21df47cda7fda56d7c1754"),
    ('A4', 0.05, 3.0, 2, 5): ("50f38f1e267bbe33aee2da14b8ee64cb774e6a6ab991335c9526bf5653a55b89",
                              "6b2207847b23f16c148a67e60c9115e7c40813ad83183bec427678192562b6f9",
                              "853f991d11b6ec968a89fda2d3669e3492b36104eb6d71da9b7a00c7782b9f74"),
}


@pytest.mark.parametrize("key", list(LAYER_FORM), ids=lambda k: "-".join(map(str, k)))
def test_layer_form_and_random_stream_are_those_of_4f98f41(key):
    bundle, sg, su, state = build(sim, key)
    want_bundle, want_state, want_slice = LAYER_FORM[key]
    assert fingerprint((layer_form(bundle), sg, su)) == want_bundle
    assert fingerprint(state) == want_state
    if key[4] == 5:
        assert fingerprint(layer_form(sim.slice_seeds(bundle, 3))) == want_slice


@pytest.mark.parametrize("key", list(LAYER_FORM), ids=lambda k: "-".join(map(str, k)))
def test_per_head_form_is_add_head_keys_of_the_layer_form(key):
    """Every key that add_head_keys derives, bit for bit; the design keys of wave 2c are the only
    other keys (also in the 3-seed slice of a 5-seed bundle, which adds ``full_plan``)."""
    bundle, _, _ = sim.bundle_for(*key)
    pairs = [(bundle, NEW_DESIGN[:-1])] + ([(sim.slice_seeds(bundle, 3), NEW_DESIGN)] if key[4] == 5 else [])
    for b, design_keys in pairs:
        assert {k for k in b["design"] if k in NEW_DESIGN} == set(design_keys)
        ref = add_head_keys(copy.deepcopy(layer_form(b)))
        got = dict(b, design={k: v for k, v in b["design"].items() if k not in NEW_DESIGN})
        assert fingerprint(got) == fingerprint(ref), key


def test_per_head_form_known_answer():
    """A hand-made layer-form bundle: two seeds, three draws, four documents."""
    ka = np.ones((2, 7, 4))
    for k in range(1, 7):
        ka[0, k] = 1.0 + k * np.array([1.0, 2.0, 3.0, 6.0])     # seed 0: mean of stage - intact = 3k
        ka[1, k] = 1.0 + 0.5 * k                                 # seed 1: 0.5k
    dmg = np.arange(2 * 3 * 6, dtype=np.float64).reshape(2, 3, 6)
    blk = {"xy": np.array([1.0]), "xx": np.array([2.0]), "yy": np.array([3.0])}
    nbs = [{"xy": np.array([float(i)]), "xx": np.array([1.0]), "yy": np.array([1.0])} for i in range(3)]
    b = {"design": {"budget": "A2"}, "blocks": {"A2": {"primary": {"kl_stage": {"KA": ka}}}},
         "neighbors": {"ka_damage": dmg, "uncovered_share": np.zeros(2)},
         "subspace": {"block": {"0-1": blk}, "neighbors": {"0-1": nbs}}}
    sim._per_head_form(b)
    nb = b["neighbors"]
    assert nb["ka_damage_head"].shape == (2, 3, 6, 2)
    assert np.array_equal(nb["ka_damage_head"][..., 0], dmg) and np.array_equal(nb["ka_damage_head"][..., 1], dmg)
    assert nb["covered"].dtype == bool and nb["covered"].shape == (2, 3, 2) and nb["covered"].all()
    want = np.array([[3.0 * k for k in range(1, 7)], [0.5 * k for k in range(1, 7)]])
    assert nb["ka_dense_head"].shape == (2, 6, 2)
    assert np.array_equal(nb["ka_dense_head"][..., 0], want) and np.array_equal(nb["ka_dense_head"][..., 1], want)
    assert np.array_equal(nb["uncovered_damage_share"], np.zeros(2))
    assert [e["nb"] is nbs[i] for i, e in enumerate(b["subspace"]["neighbors"]["0-1"])] == [True] * 3
    assert all(set(e) == {"nb", "block"} and e["block"] is blk for e in b["subspace"]["neighbors"]["0-1"])


@pytest.mark.parametrize("S", [3, 5])
def test_design_known_answer(S):
    b, _, _ = sim.bundle_for("H1", 0.02, 3.0, 4, S)
    d = b["design"]
    assert d["kind"] == "main_grid"
    assert d["planned"] == {a: list(range(S)) for a in b["arms"]} and len(d["planned"]) == 16
    assert d["n_docs"] == 200 == b["arms"]["A1"]["kl"]["primary"]["KA"].shape[1]
    assert d["n_draws"] == 40 == b["neighbors"]["ka_damage"].shape[1]
    assert d["n_nb_f"] == 10 == len(b["subspace"]["neighbors"]["0-1"])
    assert d["n_docs_subspace"] == 48 == len(b["subspace"]["block"]["0-1"]["xx"])
    assert "full_plan" not in d


def test_slice_plan_known_answer():
    """A plan with the 5 % pair cut to seed 3 (outside the kept seeds)."""
    b, _, _ = sim.bundle_for("H1", 0.05, 0.0, 1, 5)
    b["design"]["planned"]["A1c5"] = [3]
    b["design"]["planned"]["A2c5"] = [3]
    plan = copy.deepcopy(b["design"]["planned"])
    s = sim.slice_seeds(b, 3)
    want = {a: [0, 1, 2] for a in b["arms"] if a not in ("A1c5", "A2c5")}
    assert s["design"]["planned"] == want
    assert s["design"]["full_plan"] == {"seeds": [0, 1, 2, 3, 4], "planned": plan}
    assert b["design"]["planned"] == plan and "full_plan" not in b["design"]        # the input is not changed
    s2 = sim.slice_seeds(s, 2)
    assert s2["design"]["full_plan"] == {"seeds": [0, 1, 2, 3, 4], "planned": plan}   # the whole plan stays
    assert s2["design"]["planned"] == {a: [0, 1] for a in want}
    assert fingerprint(sim.slice_seeds(b, 5)["design"]) == fingerprint(b["design"])


def test_slice_keeps_every_neighbour_array():
    b, _, _ = sim.bundle_for("H1", 0.05, 3.0, 2, 5)
    s = sim.slice_seeds(b, 3)
    assert set(s["neighbors"]) == set(b["neighbors"]) == {"ka_damage", "uncovered_share", *NEW_NEIGHBORS}
    for k, x in b["neighbors"].items():
        assert fingerprint(np.asarray(x)[:3]) == fingerprint(s["neighbors"][k]), k


@pytest.mark.parametrize("key", [("H1", 0.02, 0.0, 3, 3), ("N1", 0.02, 0.0, 3, 3), ("N6", 0.02, 0.0, 3, 3),
                                 ("A3", 0.05, 3.0, 9, 5)], ids=lambda k: "-".join(map(str, k)))
def test_the_rule_code_names_no_input_problem(key):
    b, _, _ = sim.bundle_for(*key)
    for bb in [b] + ([sim.slice_seeds(b, 3)] if key[4] == 5 else []):
        res = endpoints.analyse(bb, reps=200, reps_median=50, boot_seed=0)
        assert res["input_problems"] == [], (key, res["input_problems"][:3])


# ------------------------------------------------------------------------------------------- run.py
@pytest.fixture
def few_reps(monkeypatch):
    """run.py's analyses with a small bootstrap (the guard and the rows' form do not depend on it)."""
    monkeypatch.setattr(run, "REPS", 200)
    monkeypatch.setattr(run, "REPS_MEDIAN", 50)
    run._CV["cv"] = run._import_package(None)["cv"]


def _in_layer_form(real):
    def bundle_for(*key):
        b, sg, su = real(*key)
        return layer_form(b), sg, su
    return bundle_for


def test_an_input_problem_makes_an_error_row(monkeypatch, few_reps):
    key = ("H1", 0.01, 0.0, 0, 3)
    row = run.experiment(key)
    assert "error" not in row and row["v"] in ("ja", "nein", "ne")
    monkeypatch.setattr(run.sim, "bundle_for", _in_layer_form(sim.bundle_for))
    row = run.experiment(key)
    assert "input problems" in row["error"] and "v" not in row and "c" not in row


def read_rows(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def test_run_exit_status_and_recorded_argv(tmp_path, monkeypatch, few_reps, capsys):
    """Status 0 with a verdict; status 5 when the experiment ends in an error row (and again when the
    same command retries it); the start row records the argv given, which compare.asked reads."""
    good, bad = tmp_path / "good.jsonl.gz", tmp_path / "bad.jsonl.gz"
    argv = ["--worlds", "H1", "--taus", "0.02", "--shared", "0", "--n", "1", "--procs", "1"]
    assert run.main(["--out", str(good)] + argv) == 0
    starts = [r["_meta"] for r in read_rows(good) if "_meta" in r and r["_meta"]["event"] == "start"]
    assert [m["argv"] for m in starts] == [["--out", str(good)] + argv]
    assert compare.asked(tables.load([str(good)])) == {("H1", 0.02, 0.0, 0, 3)}
    monkeypatch.setattr(run.sim, "bundle_for", _in_layer_form(sim.bundle_for))
    assert run.main(["--out", str(bad)] + argv) == 5
    assert run.main(["--out", str(bad)] + argv) == 5
    err = capsys.readouterr().err
    assert err.count("1 of 1 experiments ended in an error row") == 2 and "input problems" in err
    got = tables.load([str(bad)])
    assert got["rows"] == {} and len(got["errors"]) == 2


# --------------------------------------------------------------------------------------- compare.py
def start(path: Path, n: int, worlds="H1", taus="0.02", shared="0", seeds=3, first=0) -> dict:
    argv = ["--out", str(path), "--worlds", worlds, "--taus", taus, "--shared", shared, "--n", str(n),
            "--start", str(first), "--seeds", str(seeds)]
    return {"_meta": {"event": "start", "argv": argv}}


def row(i: int, v: str = "ja", w="H1", t=0.02, sh=0.0, S=3) -> dict:
    return {"w": w, "t": t, "sh": sh, "i": i, "S": S, "v": v}


def err(i: int, w="H1", t=0.02, sh=0.0, S=3) -> dict:
    return {"w": w, "t": t, "sh": sh, "i": i, "S": S, "error": "ValueError('the rule code names 1 input problems')"}


def write(path: Path, rows: list[dict]) -> str:
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    return str(path)


def test_compare_complete(tmp_path, capsys):
    old = write(tmp_path / "old.jsonl.gz", [start(tmp_path / "old.jsonl.gz", 4)] + [row(i) for i in range(4)])
    new = write(tmp_path / "new.jsonl.gz", [start(tmp_path / "new.jsonl.gz", 2)] + [row(0), row(1, "ne")])
    assert compare.main([old, new]) == 0
    out = capsys.readouterr().out
    assert "Paare: 2, geänderte Urteile: 1." in out
    assert "Experimente, die beide Seiten rechnen sollten: 2; mit Urteil auf beiden Seiten: 2." in out
    assert "Experimente, die nur diese Seite rechnen sollte: 2." in out          # ALT: idx 2, 3
    assert out.rstrip().endswith("Der Vergleich ist vollständig.")


def test_compare_names_experiments_without_a_verdict(tmp_path, capsys):
    """NEU: idx 0 a verdict, idx 1 only error rows (two: a retry), idx 2 asked for and never computed;
    idx 3 an error row and then a verdict (complete)."""
    old = write(tmp_path / "old.jsonl.gz", [start(tmp_path / "old.jsonl.gz", 4)] + [row(i) for i in range(4)])
    new = write(tmp_path / "new.jsonl.gz", [start(tmp_path / "new.jsonl.gz", 4), row(0), err(1), err(1), err(3),
                                            row(3)])
    assert compare.main([old, new]) == 1
    out = capsys.readouterr().out
    assert "Paare: 2, geänderte Urteile: 0." in out
    assert "Experimente, die beide Seiten rechnen sollten: 4; mit Urteil auf beiden Seiten: 2." in out
    assert ("NEU: Experimente mit Urteil: 2; Fehlerzeilen: 3; Experimente mit Fehlerzeile: 2, davon ohne Urteil: 1; "
            "Experimente mit widersprüchlichen Urteilen: 0; Experimente, die nur diese Seite rechnen sollte: 0.") in out
    assert "Ohne Urteil in NEU: 2 (H1 τ 2 % ohne S 3 idx 1, H1 τ 2 % ohne S 3 idx 2); erste Fehlermeldung: " \
           "H1 τ 2 % ohne S 3 idx 1: ValueError" in out
    assert "Ohne Urteil in ALT" not in out
    assert "Der Vergleich ist unvollständig (ohne Urteil in NEU: 2); vollständig gepaart: 2 von 4 Experimenten. " \
           "Status 1." in out


def test_compare_conflict_and_other_analyses(tmp_path, capsys):
    """A side whose rows of one experiment disagree, and a 5-seed pair whose analyses differ."""
    five = {"w": "H1", "t": 0.05, "sh": 0.0, "i": 0, "S": 5}
    a_old = {k: {"v": "ja"} for k in ("3", "3st", "5", "5st")}
    a_new = {k: {"v": "ja"} for k in ("3", "5")}
    old = write(tmp_path / "old.jsonl.gz", [row(0), row(0, "ne"), dict(five, a=a_old)])
    new = write(tmp_path / "new.jsonl.gz", [row(0), dict(five, a=a_new)])
    assert compare.main([old, new]) == 1
    out = capsys.readouterr().out
    assert "Widersprüchliche Urteile in ALT: 1 (H1 τ 2 % ohne S 3 idx 0)" in out
    assert "Andere Auswertungen in ALT und NEU: 1 (H1 τ 5 % ohne S 5 idx 0)" in out
    assert "vollständig gepaart: 0 von 2 Experimenten. Status 1." in out


def test_compare_rejects_a_start_row_without_an_argv_of_run_py(tmp_path):
    bad = write(tmp_path / "bad.jsonl.gz", [{"_meta": {"event": "start", "argv": ["--worlds", "H1"]}}, row(0)])
    with pytest.raises(ValueError, match="does not hold an argv of run.py"):
        compare.asked(tables.load([bad]))
