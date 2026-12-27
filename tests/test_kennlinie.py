"""checks/kennlinie, the operating characteristic of the rule (section 14 of the preregistration).

- ``sim.py`` writes the inputs in the form the rule code reads since wave 2b (neighbour control per
  query head, neighbour values of F as pairs of neighbour and block, the plan in the design) and
  derives them from the layer form without a new random number: the layer form, the variances of
  the document noise and the state of the generator after the bundle are those of ``sim.py`` at
  commit 4f98f41 (known answers in :data:`LAYER_FORM`, made with :func:`fingerprint` from that
  file), and the per-head form is what ``add_head_keys`` of
  ``tests/test_endpoints_rule_variants_gates.py`` derives from the layer form.  Since wave 3b it
  also writes A1's smoothed fidelity error at the end (``training_gap["cap_end"]``, a constant), so
  that the trigger "A2 holt noch auf" of section 4 is checked and does not fire, and the budget
  arms' numbers on the evaluation documents lie within [0.95, 1.05] (section 5, E2).
- ``run.py`` makes an analysis in which the rule code names an input problem an error row, never a
  row with a verdict, and ends with status 5 when an experiment ended in an error row; it records
  the argv it was given, from which ``compare.py`` reads which experiments a run asked for.  Its
  alternative seed criterion is the rule switch of section 13 and gives the analysis of the
  monkeypatch it replaces; its counterfactuals follow the consequences that section 4 gives an A2
  that is not trained out since wave 3b.
- ``tables.py`` counts, from the stored per-seed values, the experiments in which the alternative
  "Sperre nur bei L_m < 0 in jedem Seed" of section 13 gives back a Nein that the lock prevented,
  and says so in words also without 3-seed rows; ``tables.md`` is what it makes of ``results/``.
- ``results_fest/`` holds the rows of the rule code that is frozen (``rerun.sh``), its
  ``tables.md`` is what ``tables.py`` makes of them, and its rule code is the package's.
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
NEW_TRAINING_GAP = ("cap_end",)                 # wave 3b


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
    per-head neighbour arrays that wave 2c added and the key of ``training_gap`` that wave 3b
    added, and with every neighbour value of F as the neighbour's sums alone.  The input is not
    changed."""
    out = dict(bundle)
    out["design"] = {k: v for k, v in bundle["design"].items() if k not in NEW_DESIGN}
    out["training_gap"] = {k: v for k, v in bundle["training_gap"].items() if k not in NEW_TRAINING_GAP}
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
    """Every key that add_head_keys derives, bit for bit; the design keys of wave 2c and
    ``training_gap["cap_end"]`` of wave 3b are the only other keys (also in the 3-seed slice of a
    5-seed bundle, which adds ``full_plan``)."""
    bundle, _, _ = sim.bundle_for(*key)
    pairs = [(bundle, NEW_DESIGN[:-1])] + ([(sim.slice_seeds(bundle, 3), NEW_DESIGN)] if key[4] == 5 else [])
    for b, design_keys in pairs:
        assert {k for k in b["design"] if k in NEW_DESIGN} == set(design_keys)
        assert {k for k in b["training_gap"] if k in NEW_TRAINING_GAP} == set(NEW_TRAINING_GAP)
        ref = add_head_keys(copy.deepcopy(layer_form(b)))
        got = dict(b, design={k: v for k, v in b["design"].items() if k not in NEW_DESIGN},
                   training_gap={k: v for k, v in b["training_gap"].items() if k not in NEW_TRAINING_GAP})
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


@pytest.mark.parametrize("S", [3, 5])
@pytest.mark.parametrize("world", sim.WORLD_ORDER)
def test_training_gap_and_eval_parity_known_answer(world, S):
    """Wave 3b: ``training_gap`` with A1's error at the end, 1.0.  The trigger "A2 holt noch auf"
    of section 4 is then checked: 0.09 - max(0.10, 0) = -0.01 is not above 0.25 x 0.10 nor above
    0.025 x 1.0, so it does not fire (False, not None); the caveat "Die Lücke schrumpft noch"
    (0.09 < 0.5 x 0.10) does not hold.  Every budget arm's numbers on the evaluation documents are
    0.99 (world A1: 1.02) per seed and side, within [0.95, 1.05] (section 5, E2)."""
    b, _, _ = sim.bundle_for(world, 0.02, 3.0, 4, S)
    assert b["training_gap"] == {"gap_75": 0.10, "gap_end": 0.09, "cap_end": 1.0}
    assert endpoints.training_gap_grows(b) is False and endpoints.training_gap_shrinks(b) is False
    assert set(b["chain"]["budget"]) == {"A2", "A2dense", "A2c5"}
    want = 1.02 if world == "A1" else 0.99
    for arm, v in b["chain"]["budget"].items():
        assert np.array_equal(v["active_ratio_eval"], np.full((S, 2), want)), arm
        assert 0.95 <= v["active_ratio_eval"].min() and v["active_ratio_eval"].max() <= 1.05, arm
    s = sim.slice_seeds(b, 3)
    assert s["training_gap"] == b["training_gap"] and endpoints.training_gap_grows(s) is False


@pytest.mark.parametrize("world", sim.WORLD_ORDER)
def test_the_growth_trigger_is_checked_and_the_eval_demands_of_e2_hold(world):
    """In the analysis of every world: "A2 holt noch auf" checked and False, no "Auslöser nicht
    prüfbar" among the caveats not checked; E2's demands on the evaluation documents hold
    (``eval_ratio_ok``: at most 105 %, ``eval_budget_used``: at least 95 %) and the budget is used
    on the held-out stream."""
    b, _, _ = sim.bundle_for(world, 0.02, 0.0, 5, 3)
    res = endpoints.analyse(b, reps=200, reps_median=50, boot_seed=0)
    assert res["input_problems"] == []
    assert res["main"]["training_gap_grows"] is False
    assert not [c for c in res["caveats_not_checked"] if c.startswith("Auslöser nicht prüfbar")]
    gap = res["main"]["gap"]
    assert (gap["eval_ratio_ok"], gap["eval_budget_used"], gap["budget_arm_uses_budget"]) == (True, True, True)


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


def _old_monkeypatch_analysis(bundle: dict) -> dict:
    """The analysis as ``run.py`` made the alternative seed criterion before wave 3b: a
    monkeypatch of ``stats.seed_criterion`` with "met" = consistent sign and paired t-test (clauses
    1 and 3), accepting the keyword ``mode`` that the rule code passes since wave 3b."""
    from dauerfeuer import stats
    orig = stats.seed_criterion

    def crit(a, b, mode=None):
        out = orig(a, b)
        if out["met"] is None:
            return out
        return {**out, "met": bool(out["consistent_sign"] and out["paired_t"])}
    stats.seed_criterion = crit
    try:
        return endpoints.analyse(bundle, reps=run.REPS, reps_median=run.REPS_MEDIAN, boot_seed=run.BOOT_SEED)
    finally:
        stats.seed_criterion = orig


def test_the_alternative_seed_criterion_is_the_rule_switch():
    """``run.analyse(b, "st")`` is the analysis with ``seed_criterion: vorzeichen_t`` (section 13),
    "pre" the one with the defaults; both name their rule.  Known answers: the analysis of the old
    monkeypatch, every key but ``rule`` bit for bit, and the verdicts of the stored row of H1,
    τ 5 %, 3 τ, idx 3 (``results/seeds5.jsonl.gz``, rule code 2e1c46b with the monkeypatch): with
    three seeds "ne" and with the alternative "ja", the same with five seeds."""
    run._import_package(None)
    b, _, _ = sim.bundle_for("H1", 0.05, 3.0, 3, 5)
    for bb, want in ((sim.slice_seeds(b, 3), ("ne", "ja")), (b, ("ne", "ja"))):
        pre, st = run.analyse(bb), run.analyse(bb, "st")
        assert pre["rule"] == endpoints.RULE_DEFAULTS
        assert st["rule"] == {**endpoints.RULE_DEFAULTS, "seed_criterion": "vorzeichen_t"}
        assert (run.VERDICT[pre["verdict"]], run.VERDICT[st["verdict"]]) == want
        old = _old_monkeypatch_analysis(bb)
        assert old.pop("rule") == endpoints.RULE_DEFAULTS
        assert fingerprint({k: v for k, v in st.items() if k != "rule"}) == fingerprint(old)
    with pytest.raises(ValueError, match="criterion must be one of"):
        run.analyse(b, "vorzeichen_t")


def test_a_five_seed_experiment_has_its_four_analyses():
    """Before wave 3b the monkeypatch took no ``mode`` and every 5-seed experiment became an error
    row with the rule code of wave 3b.  Known answer: the verdicts of the stored row (see above)."""
    run._CV["cv"] = run._import_package(None)["cv"]
    row = run.experiment(("H1", 0.05, 3.0, 3, 5))
    assert "error" not in row, row.get("error")
    assert {a: r["v"] for a, r in row["a"].items()} == {"3": "ne", "3st": "ja", "5": "ne", "5st": "ja"}


def test_counterfactuals_of_an_a2_that_is_not_trained_out():
    """H1, τ 1 %, idx 54: A2 is not trained out (by chance), and the ranks 2, 4 and 8 carry by the
    tests.  Since wave 3b the rule withdraws the fulfilments of E3, Kapazität and with r* that of
    Unterraum (section 4): "ne".  ``cf.train`` lifts that: the verdict of the rule code before wave
    3b, "ja" (stored row, ``results/h1_a3_a4.jsonl.gz``: "ja", conditions PPPPPP, r* 2).  r* is
    unknown because A2 is not trained out, not because of a smaller rank, so ``cf.rstar`` is the
    verdict (before the fix: the error row "min() iterable argument is empty")."""
    run._CV["cv"] = run._import_package(None)["cv"]
    row = run.experiment(("H1", 0.01, 0.0, 54, 3))
    assert "error" not in row, row.get("error")
    assert (row["v"], row["c"], row["tr"], row["ru"], row["rk"], row["cr"]) == ("ne", "PPPUUU", 0, 1, None, [])
    assert row["cf"] == {"lock": "ne", "train": "ja", "rstar": "ne"}


@pytest.fixture(scope="module")
def stored_rows() -> dict:
    """The stored rows of ``results/`` (rule code 2e1c46b) by key (world, tau, shared, idx, seeds)."""
    return tables.load([str(KL / "results")])["rows"]


def _a2_trained_out(monkeypatch) -> None:
    """Make the rule code count every budget arm as trained out (the premise ``cf.train`` lifts)."""
    real = endpoints.trained_out

    def trained_out(bundle, budget, cap, other_start=None):
        return True if budget == bundle["design"]["budget"] else real(bundle, budget, cap, other_start)
    monkeypatch.setattr(endpoints, "trained_out", trained_out)


def test_cf_rstar_where_a_smaller_rank_keeps_r_star_unknown(stored_rows):
    """H1, τ 2 %, ohne, idx 172: A2 is trained out, only rank 8 carries by the tests, and the control
    of rank 1 is not evaluable, so r* is unknown because of a smaller rank (section 5, Kapazität;
    ``r_star_unknown_reason`` "smaller_rank"), the part "Pfad" of Unterraum is unclear, and the
    verdict is "ne".  ``cf.rstar`` evaluates the part "Pfad" at rank 8 and gives the Ja that this
    experiment adds to the Table 8 column "unbekanntes r* verhindert ein Ja" (section 14: 16 of
    3 240); A2 is trained out, so ``cf.train`` is the verdict.  Known answer: the stored row (rule
    code 2e1c46b) has the same verdict, conditions, r* and counterfactuals."""
    run._import_package(None)
    key = ("H1", 0.02, 0.0, 172, 3)
    b, _, _ = sim.bundle_for(*key)
    res = run.analyse(b)
    main = res["main"]
    assert (main["budget_arm_trained_out"], main["carrying_ranks"], main["r_star"],
            main["r_star_unknown_reason"]) == (True, [8], None, "smaller_rank")
    assert main["ranks_usable"][1] == {"path": True, "control": False} and main["ranks_cut"] == []
    rec = run.compact(b, res)
    assert (rec["v"], rec["c"], rec["rs"], rec["tr"], rec["rk"], rec["ru"], rec["cr"]) == \
        ("ne", "PPPPPU", ["U:Unt"], 1, None, 1, [8])
    assert rec["cf"] == {"lock": "ne", "train": "ne", "rstar": "ja"}
    old = stored_rows[key]
    assert {f: old[f] for f in ("v", "c", "rs", "tr", "rk", "ru", "cr", "cf")} == \
        {f: rec[f] for f in ("v", "c", "rs", "tr", "rk", "ru", "cr", "cf")}


def test_a_path_refutation_of_unterraum_needs_a_trained_out_a2(stored_rows, monkeypatch):
    """N5 (F of block and path 0,10: Unterraum false), τ 2 %, ohne, idx 91: A2 is not trained out
    (by chance), and the ranks 4 and 8 carry by the tests.  With the rule code of 2e1c46b r* was 4
    and Unterraum refuted through the part "Pfad" (stored row: "nein", conditions PPPPPF, r* 4, the
    Nein rests on Unterraum).  Since wave 3b r* is unknown while A2 is not trained out (section 4),
    so the part "Pfad" is unclear; the part "Block" refutes nothing with such an A2; E3 and
    Kapazität are unclear: "ne", conditions PPPUUU.  ``cf.train`` lifts the premise (r* 4 again)
    and gives "nein", the verdict of the analysis in which the rule code counts A2 as trained out;
    r* is unknown because of A2, not a smaller rank, so ``cf.rstar`` is the verdict."""
    run._import_package(None)
    key = ("N5", 0.02, 0.0, 91, 3)
    old = stored_rows[key]
    assert (old["v"], old["c"], old["rs"], old["tr"], old["rk"], old["cr"], old["ro"]) == \
        ("nein", "PPPPPF", ["F:Unt"], 0, 4, [4, 8], ["Unt"])
    b, _, _ = sim.bundle_for(*key)
    res = run.analyse(b)
    main = res["main"]
    assert (main["budget_arm_trained_out"], main["r_star"], main["r_star_unknown_reason"],
            main["carrying_ranks"], main["carrying_ranks_withdrawn_not_trained_out"]) == \
        (False, None, "not_trained_out", [], [4, 8])
    assert run._r_star_trained(main) == 4
    rec = run.compact(b, res)
    assert (rec["v"], rec["c"], rec["rs"], rec["rk"], rec["ru"], rec["cr"], rec["ro"]) == \
        ("ne", "PPPUUU", ["U:E3", "U:Kap", "U:Unt"], None, 1, [], [])
    assert rec["cf"] == {"lock": "ne", "train": "nein", "rstar": "ne"}
    _a2_trained_out(monkeypatch)
    forced = run.analyse(b)
    assert forced["main"]["r_star"] == 4 and forced["conditions"]["same_subspace"] == "fail"
    assert run.VERDICT[forced["verdict"]] == rec["cf"]["train"] == "nein"


def test_no_counterfactual_lifts_an_unknown_r_star_with_both_reasons(monkeypatch):
    """N6 (E4 false), τ 1 %, ohne, idx 36: A2 is not trained out, the ranks 2, 4 and 8 carry by the
    tests, and the control of rank 1 is not evaluable, so r* is unknown for both reasons; the rule
    code names "not_trained_out".  ``cf.train`` lifts only that premise: r* stays unknown
    (``_r_star_trained`` None, the same r* as the analysis in which the rule code counts A2 as
    trained out) and the verdict is the Nein of E4; ``cf.rstar`` is the verdict.  One of the two
    such experiments of the stored runs (README, "Was die Regel ändert")."""
    run._import_package(None)
    b, _, _ = sim.bundle_for("N6", 0.01, 0.0, 36, 3)
    res = run.analyse(b)
    main = res["main"]
    assert (main["budget_arm_trained_out"], main["r_star_unknown_reason"],
            main["carrying_ranks_withdrawn_not_trained_out"]) == (False, "not_trained_out", [2, 4, 8])
    assert main["ranks_usable"][1] == {"path": True, "control": False} and run._r_star_trained(main) is None
    assert (run.VERDICT[res["verdict"]], run.counterfactuals(b, res)) == ("ne", {"lock": "ne", "train": "nein",
                                                                               "rstar": "ne"})
    _a2_trained_out(monkeypatch)
    forced = run.analyse(b)
    assert forced["main"]["r_star"] is None and forced["main"]["r_star_unknown_reason"] == "smaller_rank"
    assert run.VERDICT[forced["verdict"]] == "nein"


@pytest.mark.parametrize("key,cf", [(("N2g0", 0.02, 3.0, 0, 3), "lock"), (("N2g5", 0.02, 0.0, 6, 3), "train")],
                         ids=["lock", "train"])
def test_a_counterfactual_refutation_of_e2_needs_the_budget_used_on_the_evaluation_documents(key, cf):
    """Section 5, E2 "widerlegt" (wave 3b): also at least 95 % of A1's active neurons on the
    evaluation documents.  N2g0 idx 0: only the lock keeps E2 from "widerlegt" (``cf.lock`` "nein");
    N2g5 idx 6: only an A2 that is not trained out (``cf.train`` "nein", nothing else withdrawn).
    With A2 at 94 % on the evaluation documents E2 is not refuted even with the premise lifted: the
    counterfactual is the verdict, "ne"."""
    run._import_package(None)
    b, _, _ = sim.bundle_for(*key)
    res = run.analyse(b)
    assert run.VERDICT[res["verdict"]] == "ne" and run.counterfactuals(b, res)[cf] == "nein"
    b["chain"]["budget"]["A2"]["active_ratio_eval"] = np.full((3, 2), 0.94)
    res = run.analyse(b)
    assert res["main"]["gap"]["eval_budget_used"] is False and res["main"]["gap"]["eval_ratio_ok"] is True
    assert run.VERDICT[res["verdict"]] == "ne" and run.counterfactuals(b, res) == {"lock": "ne", "train": "ne",
                                                                                   "rstar": "ne"}


def test_r_star_of_a_trained_out_a2_known_answer():
    """``run._r_star_trained``: the smallest withdrawn carrying rank if every smaller rank is
    evaluable (path arm and control) or cut (section 5, Kapazität)."""
    ok = {r: {"path": True, "control": True} for r in endpoints.RANKS}
    main = {"budget_arm_trained_out": False, "carrying_ranks_withdrawn_not_trained_out": [2, 4, 8],
            "ranks_usable": ok, "ranks_cut": []}
    assert run._r_star_trained(main) == 2
    assert run._r_star_trained({**main, "budget_arm_trained_out": None}) == 2
    no_ctrl_1 = {**ok, 1: {"path": True, "control": False}}
    assert run._r_star_trained({**main, "ranks_usable": no_ctrl_1}) is None
    no_2_4 = {**ok, 2: {"path": False, "control": False}, 4: {"path": False, "control": True}}
    assert run._r_star_trained({**main, "carrying_ranks_withdrawn_not_trained_out": [8], "ranks_usable": no_2_4}) is None
    assert run._r_star_trained({**main, "carrying_ranks_withdrawn_not_trained_out": [8], "ranks_usable": no_2_4,
                                "ranks_cut": [2, 4]}) == 8
    assert run._r_star_trained({**main, "carrying_ranks_withdrawn_not_trained_out": []}) is None
    with pytest.raises(ValueError):
        run._r_star_trained({**main, "budget_arm_trained_out": True})


def test_a_rule_code_without_rule_switches_is_refused(monkeypatch):
    """The rule code of 2e1c46b (no ``rule`` in ``analyse``) would make every experiment an error
    row; ``run.py`` refuses it at the start and names the harness that runs it."""
    monkeypatch.delattr(endpoints, "normalise_rule")
    with pytest.raises(RuntimeError, match="has no rule switches.*98a8d80"):
        run._import_package(None)


def test_counterfactuals_need_the_default_rule():
    run._import_package(None)
    b, _, _ = sim.bundle_for("H1", 0.02, 0.0, 0, 3)
    with pytest.raises(ValueError, match="default rule"):
        run.counterfactuals(b, run.analyse(b, "st"))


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


# ---------------------------------------------------------------------------------------- tables.py
def test_lock_needs_every_seed_known_answer():
    """Section 13, row "Sperre „L_m < 0 belegt“", alternative "nur bei L_m < 0 in jedem Seed": the
    lock of a row stays iff a measure with "L_m < 0 belegt" has l_m < 0 in every seed (stored l_m
    per seed has the sign of L_m); a zero is not below zero, a stored -0.0 is (a negative value
    rounded to four places)."""
    r = {"neg": ["KA"], "l": {"KA": [-0.1, -0.2, -0.3], "KN": [0.1, 0.2, 0.3]}}
    assert tables.lock_needs_every_seed(r) is False
    assert tables.lock_needs_every_seed({**r, "l": {"KA": [-0.1, 0.0, -0.3]}}) is True
    assert tables.lock_needs_every_seed({**r, "l": {"KA": [-0.1, -0.0, -0.3]}}) is False
    assert tables.lock_needs_every_seed({**r, "l": {"KA": [-0.1, 0.2, -0.3]}}) is True
    both = {"neg": ["KA", "KN"], "l": {"KA": [-0.1, 0.2, -0.3], "KN": [-0.1, -0.2, -0.3]}}
    assert tables.lock_needs_every_seed(both) is False
    both["l"]["KN"] = [-0.1, -0.2, 0.01]
    assert tables.lock_needs_every_seed(both) is True
    assert tables.lock_needs_every_seed({"neg": [], "l": {}}) is True
    for l in ({"KN": [-0.1, -0.2, -0.3]}, {"KA": [-0.1, None, -0.3]}, {"KA": []}):
        with pytest.raises(ValueError, match="no per-seed l_KA"):
            tables.lock_needs_every_seed({**r, "l": l})


def _cf_row(i: int, v: str, lock: str = "ne", train: str = "ne", rstar: str = "ne", neg=(), ka=(0.1, 0.1, 0.1)) -> dict:
    return {"i": i, "v": v, "cf": {"lock": lock, "train": train, "rstar": rstar}, "neg": list(neg),
            "l": {"KA": list(ka), "KN": [0.1, 0.1, 0.1]}}


def test_table_8_known_answer():
    """Hand-made rows.  N2g0, τ 2 %, ohne: the lock prevents a Nein in idx 0 (KA below zero in one
    seed only: given back) and idx 1 (KA below zero in every seed: not given back), "nicht
    austrainiert" one in idx 2; τ 5 %: the lock one more (given back, idx 3).  H1: "nicht
    austrainiert" prevents a Ja (idx 0), an unknown r* one (idx 1)."""
    cells = {("N2g0", 0.02, 0.0, 3): [_cf_row(0, "ne", lock="nein", neg=["KA"], ka=(-0.1, 0.1, 0.1)),
                                      _cf_row(1, "ne", lock="nein", neg=["KA"], ka=(-0.1, -0.0, -0.2)),
                                      _cf_row(2, "ne", train="nein"), _cf_row(4, "nein", lock="nein", neg=["KA"])],
             ("N2g0", 0.05, 0.0, 3): [_cf_row(3, "ne", lock="nein", neg=["KA"], ka=(0.0, -0.1, -0.1))],
             ("H1", 0.02, 0.0, 3): [_cf_row(0, "ne", train="ja"), _cf_row(1, "ne", rstar="ja"), _cf_row(2, "ja")]}
    assert tables.lock_counts(cells) == {"N2g0": (2, 3), "H1": (0, 0)}
    out = tables.t_withdrawn(cells)
    assert "| N2g0 | 5 | 3 | 2 | 1 | 3 | 0 | 0 | 0,00 |" in out
    assert "| H1 | 3 | 0 | 0 | 0 | – | 1 | 1 | 33,33 |" in out
    assert ("Sperre nur bei L_m < 0 in jedem Seed (Abschnitt 13, `negative_gap_lock: jeder_seed`): in den Welten, in "
            "denen ein Nein richtig ist (N2g0), 2 der 3 verhinderten richtigen Nein zurück (N2g0 2 von 3); in den "
            "übrigen Welten (H1) verhinderte die Sperre kein Nein.") in out
    assert "- N2g0, τ = 2 %, gem. Anteil ohne, Sperre, zurück mit „L_m < 0 in jedem Seed“: idx 0 (von 4)" in out
    assert "- H1, τ = 2 %, gem. Anteil ohne, nicht austrainiert, Ja: idx 0 (von 3)" in out


def test_lock_count_of_the_stored_results():
    """Section 13, row "Sperre „L_m < 0 belegt“": the alternative "gab ... 44 der 107 richtigen Nein
    zurück, die die Sperre dort verhinderte" -- from the stored rows (rule code 2e1c46b, 3 seeds,
    the balanced cells of the tables), per world."""
    cells, _ = tables.balanced(tables.load([str(KL / "results")])["rows"])
    counts = tables.lock_counts(cells)
    assert {w: c for w, c in counts.items() if c != (0, 0)} == {"N2g0": (18, 53), "N2g2": (8, 20), "N2g5": (1, 3),
                                                                 "A1": (17, 31)}
    assert set(counts) == set(tables.WORLD_ORDER)
    assert "44 der 107 verhinderten richtigen Nein zurück (N2g0 18 von 53, N2g2 8 von 20, N2g5 1 von 3, A1 17 von 31)" \
        in tables.lock_sentence(counts)


LOCK_HEAD = "Sperre nur bei L_m < 0 in jedem Seed (Abschnitt 13, `negative_gap_lock: jeder_seed`): "


def test_lock_sentence_without_3_seed_rows():
    """Rows with five seeds only (``tables.py --all`` on a file of 5-seed rows): no cell for the
    count.  Before the fix the sentence ended in ": ."; Table 8 then has its rows and this line."""
    assert tables.lock_sentence({}) == LOCK_HEAD + "keine 3-Seed-Experimente."
    cells = {("H1", 0.05, 0.0, 5): [{"i": 0, "a": {"3": {"v": "ne"}}}]}
    assert tables.lock_counts(cells) == {}
    assert LOCK_HEAD + "keine 3-Seed-Experimente." in tables.t_withdrawn(cells)


def test_lock_sentence_calls_a_nein_given_back_where_a_nein_is_wrong_a_wrong_one():
    """In H1, H2, A2, A3 and A4 the gap is real, and the lock only keeps E2 from "widerlegt": a Nein
    the alternative gives back there is wrong.  Before the fix the sentence called it "Nein" and,
    without a world in which a Nein is right, began with "; in den übrigen Welten"."""
    assert tables.lock_sentence({"N1": (0, 0), "H1": (1, 2), "A3": (0, 1)}) == LOCK_HEAD + (
        "in den Welten, in denen ein Nein richtig ist (N1), verhinderte die Sperre kein Nein; in den übrigen Welten "
        "(H1, A3) 1 der 3 verhinderten falschen Nein zurück (H1 1 von 2, A3 0 von 1).")
    assert tables.lock_sentence({"A3": (0, 1)}) == LOCK_HEAD + (
        "in den Welten (A3) 0 der 1 verhinderten falschen Nein zurück (A3 0 von 1).")
    assert tables.lock_sentence({"A4": (0, 0), "H1": (0, 0)}) == LOCK_HEAD + (
        "in den Welten (H1, A4) verhinderte die Sperre kein Nein.")


def test_the_stored_tables_are_those_of_the_stored_rows():
    """``tables.md`` is what ``tables.py`` makes of ``results/`` (README, "Dateien"), so that the
    README and section 14 can cite it.  In wave 3b ``tables.py`` gained the Table 8 columns "davon
    zurück ..." and "„nicht austrainiert“ verhindert ein Ja" and the lock count, which the README
    cites, while ``tables.md`` stayed as before.  After a change of ``tables.py`` or ``results/``:
    ``python checks/kennlinie/tables.py``."""
    made = tables.build([str(KL / "results")]).splitlines()
    stored = (KL / "tables.md").read_text(encoding="utf-8").splitlines()
    first = next((i for i, (a, b) in enumerate(zip(stored, made)) if a != b), min(len(stored), len(made)))
    assert stored == made, (f"tables.md differs from what tables.py makes of results/ from line {first + 1} "
                            f"on; run python checks/kennlinie/tables.py")


def test_the_tables_of_the_frozen_rule_code_are_those_of_its_rows():
    """``results_fest/`` is what ``rerun.sh`` wrote with the rule code that is frozen (README, "Gegen
    einen späteren Codestand prüfen"), and section 14 of the preregistration cites its tables:
    ``results_fest/tables.md`` is what ``tables.py`` makes of the rows there."""
    made = tables.build([str(KL / "results_fest")]).splitlines()
    stored = (KL / "results_fest" / "tables.md").read_text(encoding="utf-8").splitlines()
    first = next((i for i, (a, b) in enumerate(zip(stored, made)) if a != b), min(len(stored), len(made)))
    assert stored == made, (f"results_fest/tables.md differs from what tables.py makes of results_fest/ from "
                            f"line {first + 1} on; run python checks/kennlinie/tables.py "
                            f"checks/kennlinie/results_fest --out checks/kennlinie/results_fest/tables.md")


def test_the_rows_of_results_fest_are_those_of_the_rule_code_of_the_package():
    """Section 14 gives the operating characteristic of the rule code that is frozen.  Every row of
    ``results_fest/`` carries the ``cv`` of the four rule files of the package, and every start row
    their SHA-256.  After a change of a rule file the numbers there no longer describe the rule: run
    ``checks/kennlinie/rerun.sh`` with the new code, replace ``results_fest/`` and, once the
    preregistration is frozen, name the change in the Nachtrag."""
    cv = run.code_version(str(ROOT / "dauerfeuer"))
    got = tables.load([str(KL / "results_fest")])
    assert len(got["rows"]) == 17496 and not got["errors"] and not got["conflicts"]
    assert {r["cv"] for r in got["rows"].values()} == {cv["cv"]}, (
        "the rule code of the package is not the one of results_fest/; run checks/kennlinie/rerun.sh")
    starts = [m for _, m in got["meta"] if m.get("event") == "start"]
    assert len(starts) == 4
    assert all(m["cv"] == cv["cv"] and m["sha256"] == cv["sha256"] for m in starts)
