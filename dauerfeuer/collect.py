"""The result files of one experiment as the bundle of :mod:`dauerfeuer.endpoints` and as the
descriptive tables of the report.

The report is built from the result files alone, on any machine: this module reads JSON and
NPZ files with json and numpy and imports only the pure modules ``config``, ``paths``,
``endpoints``, ``gates`` and ``pins``; nothing here imports torch or opens a model.  Every file is
read once, as bytes; the SHA-256 of these bytes is recorded under ``inputs`` and the same bytes
are parsed.

:func:`collect` ``(cfg, out_root, seeds=None)`` returns (``seeds``: a subset of the config's
seeds, for an interim report that is no finding; see :func:`collect`)

    bundle       the bundle of ``endpoints.analyse`` (layout: module docstring of
                 ``dauerfeuer/endpoints.py``; its ``design`` is :func:`design_of`), or None when
                 the design names no cap or no budget arm (the experiment is then reported
                 descriptively)
    tables       the descriptive tables of the report (:meth:`_Collector.tables`)
    pilot        the pilot of the experiment (:meth:`_Collector.pilot`), or None without one
    calibration  for an experiment with ``design.reference``: its calibration check
                 (:meth:`_Collector.own_calibration`, written to ``report/calibration.json`` by
                 the report); for one with ``design.calibration``: the content of that
                 experiment's ``report/calibration.json``; None otherwise
    problems     German sentences: everything that is missing, set aside or inconsistent
    inputs       {path relative to the output root: SHA-256} of every file that was read

Conventions
-----------
``S`` = the seeds an arm is planned for (``cfg.arm_seeds``, in config order), ``D`` =
``data.eval_docs`` evaluation documents in the order of the token pool, ``T`` = ``data.seq_len``;
a measure ``m`` is ``KN`` (next-token KL, ``kl_next`` in the files) or ``KA`` (attention KL,
``kl_attn``).  A run is one (seed, arm).

A run whose ``meta.json`` records that it did not run -- ``diverged`` (``{step, error}``) or
``not_trained`` (``{reason}``: its budget source did not run), both written by the training,
which keeps no weights of such an arm -- is named once under problems and did not run; its
missing files are not named besides (:meth:`_Collector.read_run`, the table ``runs``).

A run is usable when its ``meta.json``, evaluation JSON and evaluation NPZ exist and agree: the
same seed and arm; the evaluation's offsets, documents and window length are the config's; the
evaluation NPZ is the file its JSON was written with (``npz_sha256``, the SHA-256 of the NPZ's
bytes) and holds, offset by offset, the KL means the JSON reports (relative tolerance
:data:`FIDELITY_RTOL`); and, where the weights file is still there, the evaluation was computed
from it (``weights_sha256``).  An NPZ file that cannot be read (a damaged member included) makes
its run unusable, it never stops the report.  ``baselines.npz`` (strong links per document and
head, the tercile labels) is used only if it is the file ``baselines.json`` was written with
(``npz_sha256``).  A run of a budget-role arm (``design.budget``, ``alt_budget``,
``budget_dense_start``) also needs its decomposition: JSON and NPZ, the NPZ the one the JSON
names (``npz_sha256``), computed from the same weights and the same evaluation NPZ, with the
definitions of "dense" the config implies (:func:`definitions_of`).  An arm enters the bundle
only with a usable run for every planned seed.

Bundle quantities
-----------------
``arms[a]["kl"][reading][m]`` ``[S, D]``, float64, from the evaluation NPZ's per-token KL
``kl_next_tok`` / ``kl_attn_tok`` ``[n_off, D, T]`` (the latter is already the mean over the
query heads):

    primary   mean over the T positions of the window at offset 0
    shifted   mean over the other offsets of the per-document means of their windows (only
              with at least two offsets)
    late      mean over the positions t >= ``eval.link_min_query_pos`` of the window at offset 0

``arms[a]["objective"]`` ``[S]``: ``heldout_loss`` of ``meta.json``.

``blocks[a][definition]`` for the budget-role arms; the definitions in the order of the
decomposition's ``def_names``, every dense mask checked against the evaluation's rates
(``float64(rate) >= tau``, the rule of the evaluation and decomposition stages):

    n_dense [S, 2]         dense neurons per side (q, k): sum of ``dense_mask_{q,k}``
    dc_num [S, 2, D]       per document the credit of the dense neurons: ``credit_{q,k}_doc`` of
                           the evaluation NPZ summed over the dense neurons of every head
    dc_den [S, 2, D]       per document and side the strong links with positive mass: the sum
                           of ``credit_{q,k}_doc`` over all neurons (float64), the denominator of
                           the evaluation's ``dense_credit`` (``dense_credit_denominator``).  A
                           link whose positive mass on a side is 0 carries no credit there and
                           is not counted (prereg section 3, "Credit")
    kl_stage[m] [S, 7, D]  scope "both", the stages looked up by name in ``stage_names``, in the
                           order of ``endpoints.STAGES``: KN from ``kl_next_doc``, KA from
                           ``kl_attn_doc_head`` averaged over the query heads

``neighbors`` (role budget), from the decomposition NPZ and JSON; the intact arm is
``kl_attn_doc_head`` (primary definition, scope both, stage intact), the stages of the draws are
looked up by ``nb_stage_names`` and put in the order of ``endpoints.STAGES[1:]``:

    ka_damage [S, n_draws, 6]        mean over documents and query heads of the RAW
                                     ``nb_kl_attn_doc_head`` minus the same mean of the intact arm
    ka_damage_head [S, n_draws, 6, Hq]  the same per query head: mean over documents only
    covered [S, n_draws, Hq]         ``nb_covered_head`` (bool): every dense block the head reads
                                     has a comparison set in the draw
    ka_dense_head [S, 6, Hq]         mean over documents of ``kl_attn_doc_head`` (primary
                                     definition, scope both, stages none .. r8 by
                                     ``stage_names``) minus the intact arm's, per query head
    uncovered_share [S]              ``neighbors.uncovered_share`` of the decomposition JSON
    uncovered_damage_share [S]       ``neighbors.uncovered_damage_share`` (NaN, and a problem,
                                     where the JSON lacks it or records no finite share in [0, 1];
                                     NaN where it records null, a problem -- quoting
                                     ``skipped["neighbors/damage"]`` -- only for a seed whose
                                     primary definition has a dense neuron: without one the share
                                     is null by design)
    links_differ [S]                 bool: the strong links of the seed's evaluation are not those
                                     of baselines.json (``links_sha256`` differs or is missing on
                                     either side).  The neighbour sets were drawn to match the
                                     credit of those links, so the neighbour control of such a
                                     seed is not used: its ``ka_damage``, ``ka_damage_head``,
                                     ``uncovered_share`` and ``uncovered_damage_share`` are NaN,
                                     and every neighbour value of F of a pair with it is None
                                     (see ``subspace``); ``covered`` and the dense blocks' own
                                     ``ka_dense_head`` (not link-based) stay as read

``subspace``: the comparison NPZ's ``f_sums`` ``[n_cmp, 3, 2, n_docs]`` summed over the
query-position split (both splits together are all query positions), keyed by the records of
``f_comparisons``; a pair is ``"s1-s2"`` in the order of the config's seeds (``xx`` and ``yy``
exchanged where the record holds the pair the other way round).  A neighbour draw is
``{"nb": sums, "block": sums}``: per document the sums ``xy, xx, yy`` of ``f_sums_head``
``[n_cmp, 3, n_docs, Hq]`` over the query heads the record lists as ``covered_heads`` (covered
in the draw in both seeds), for the neighbour record and for the block record of the same pair
over the same heads; the draw is unknown (None) without ``covered_heads`` or ``f_sums_head``
(named) or without the block record.  Every draw of a pair with a seed whose budget-arm run has
strong links that are not those of baselines.json is None (its neighbour control is not used,
``neighbors["links_differ"]``; named once, in the problem of that run).  Only records that
:meth:`_Collector.subspace` accepts enter it: the design's arms for the kind and rank, seeds the
config plans for those arms, usable runs, inputs recorded and equal to the files of those runs,
no duplicate.

``links[a][seed]`` for the cap arm and every path arm (rank 0: ``design.bias``): ``doc``,
``cancellation`` = ``link_abs / |link_total|`` (NaN where the total is 0) and ``n80`` (NaN where
the file marks it undefined with -1), float64.  The identity of the links (``link_doc``,
``link_head``, ``link_t``, ``link_s``) must agree for all these arms within a seed; if it does
not, ``links`` is left out.  The ``doc`` array is shared by the arms of a seed.

``chain``: :meth:`_Collector.chain`;  ``training_gap``: :meth:`_Collector.training_gap`.

Nothing is filled in: a quantity whose files are missing or inconsistent is left out and named
under ``problems``; arrays are passed as the files hold them (never cut, padded or completed),
and the rule code decides what is unknown.

Memory: the per-document arrays are small; the largest part are the per-link records (at most
``eval.max_link_records`` per run) of the cap arm and the path arms, three float64 arrays per run
plus one shared ``doc`` array per seed, held until the bundle is analysed.
"""

from __future__ import annotations

import ast
import hashlib
import io
import json
import math
import os
import tempfile
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import endpoints, gates, pins
from .config import ExperimentCfg, config_to_dict
from .paths import RunPaths

NAN = float("nan")
SIDES = endpoints.SIDES
MEASURES = endpoints.MEASURES
STAGES = endpoints.STAGES
KL_KEY = {"KN": "kl_next", "KA": "kl_attn"}          # measure -> name in the result files
# the strings utils.write_json writes for non-finite floats
NONFINITE = {"NaN": NAN, "Infinity": math.inf, "-Infinity": -math.inf}
BUDGET_ROLES = ("budget", "alt_budget", "budget_dense_start")
STAMP_KEYS = ("experiment", "config_sha256", "pool_sha256", "pool_fingerprint", "provenance")
# evaluation NPZ against its JSON: the NPZ stores the per-token KL as float32, the JSON the
# float64 means of the same values
FIDELITY_RTOL = 1e-5
# intact arm of the decomposition against the evaluation's primary KL (two passes over the same
# documents with the same weights): a larger relative difference of the means is named
INTACT_RTOL = 1e-2
# the training gap (prereg section 7, "geglättet"): logged steps with step / steps in these
# half-open intervals ("die letzten 5 % vor 75 % und vor 100 % der Schritte")
GAP_WINDOWS = {"gap_75": (0.70, 0.75), "gap_end": (0.95, 1.0)}
# the name of that quantity in the problems
GAP_NAME = "Lücke im Treue-Fehler der Trainings-Batches"
# arrays of the decomposition NPZ that only the descriptive table "Block und Nachbarn" reads
# (:meth:`_Collector._descriptive_arrays`)
DESCRIPTIVE_ARRAYS = ("nb_kl_next_doc", "nb_fully_matched", "nb_valid_head", "blk_r2_dist", "nb_blk_r2_dist",
                      "block_names")
# a ratio of signed sums is NaN when |denominator| < RATIO_GUARD_REL * sum |terms|, as
# evaluate.RATIO_GUARD_REL for the block shares of the evaluation JSON
RATIO_GUARD_REL = 1e-6
LINK_ID = ("link_doc", "link_head", "link_t", "link_s")
TERCILE_KEYS = ("surprisal", "surprisal_minus_prior_entropy")
# why one side (arm, seed) of an F record of the comparison cannot be used: the reason in the table
# and the problem that names the runs
SIDE_REASONS = {"unplanned": "Seed für den Arm nicht geplant", "unusable": "Lauf unbrauchbar",
                "unrecorded": "Eingaben nicht festgehalten", "stale": "aus anderen Dateien berechnet",
                "subset": "Seed nicht unter den ausgewerteten"}
# why a neighbour record of F with a seed of the budget arm whose strong links are not those of
# baselines.json is not used (its neighbour sets were drawn to match the credit of those links); the
# same reason in the table of the neighbour summary of that seed
NB_LINKS_REASON = "Nachbarkontrolle des Seeds nicht verwendet: seine starken Links sind nicht die von baselines.json"
# why the neighbour summary of a seed of the budget arm is not used when the bundle holds no neighbour
# control (:meth:`_Collector.bundle_neighbors` names the cause as a problem)
NB_ABSENT_REASON = "Nachbarkontrolle des Budget-Arms nicht im Bündel (der Grund steht bei den Problemen)"
# why the table "Block und Nachbarn" has no number for a seed of the budget arm none of whose neighbour
# draws has a valid query head -- covered and reading a dense block (``nb_valid_head``): E4 counts no
# such draw, its sums over the covered heads hold only heads where nothing was replaced (W3e B.2)
NB_UNCOVERED_REASON = ("in keiner Nachbarziehung des Seeds ist ein Query-Head gedeckt, der einen dichten Block liest; "
                       "E4 zählt keine solche Ziehung")
# why the parts of that table that are taken over the covered heads of a draw are unknown
NB_COVERED_MISSING = "welche Heads in den Nachbarziehungen abgedeckt sind, fehlt (nb_covered_head)"
# why the parts of that table that need to know which draws enter it (a draw with a valid query head) are
# unknown
NB_VALID_MISSING = ("welche Heads in den Nachbarziehungen gedeckt sind und einen dichten Block lesen, fehlt "
                    "(nb_valid_head)")
# what of that table stays unknown without nb_valid_head in the planned form, in the problem that names it: the
# part KA and the number of uncovered draws; the next-token KL and the distance R² do not need it
# (:meth:`_Collector._block_neighbor_table`; review of wave 3e, B-3)
NB_VALID_UNKNOWN = ("in Block und Nachbarn bleiben damit der Teil KA und die Zahl der Nachbarziehungen ohne gedeckten "
                    "Query-Head, der einen dichten Block liest, unbekannt (Next-Token-KL und Abstands-R² brauchen es "
                    "nicht)")
# the families of the pilot whose next-best setting pilot_choice.json records as "<family>_nearest"
# when none of their settings holds: the cap families (docs/praeregistrierung.md, section 10, rule 4;
# gates.choose_family gives them the nearness of rule 4)
PILOT_NEAREST = ("cap", "alt_cap")
# the stages whose GPU the report names, in pipeline order (docs/praeregistrierung.md, section 12,
# "Verteilung auf GPUs": "Jede Ergebnisdatei hält die GPU ihres Prozesses fest, und der Bericht nennt die
# Typen"; W3d H.1): the baselines, per seed and arm the training (meta.json), the evaluation, the
# decomposition and the pair check, and the comparison
GPU_STAGES = ("baselines", "training", "evaluation", "decomposition", "paircheck", "comparison")
# "Alle Läufe des Hauptrasters samt Baselines laufen auf GPUs eines Typs": every stage but the comparison,
# which may run on CPU (W3d H.2)
GPU_GRID_STAGES = GPU_STAGES[:-1]
GPU_CPU = "CPU"                # the process had no CUDA (provenance ``cuda`` false); counts as a type
GPU_UNKNOWN = "unbekannt"      # the file records no provenance, or no GPU in it; no type
# the caveat next to the verdict when the baselines and the runs of the main grid ran on more than one
# GPU type (section 12: "Laufen Teile des Hauptrasters auf einem anderen Typ, steht das als Vorbehalt
# neben dem Urteil; das Urteil selbst ändert sich dadurch nicht"); never a failure of the chain
GPU_CAVEAT = "Messaufbau: Das Hauptraster lief auf mehreren GPU-Typen ({types}). Abschnitt 12 verlangt einen."
# that caveat when its trigger cannot be checked: a file of the baselines or of a run of the main grid names no
# GPU (:data:`GPU_UNKNOWN`) and the known types are at most one, so the caveat is not already triggered (section 7:
# "Lässt sich sein Auslöser nicht prüfen, weil ein Wert fehlt, und tritt er nach den bekannten Werten nicht schon
# ein, nennt der Bericht ihn als ungeprüft"; review of wave 3e, B-1); next to the verdict, never a chain failure
GPU_NOT_CHECKED = ("Vorbehalt nicht prüfbar: Ob die Baselines und die Läufe des Hauptrasters alle auf einem GPU-Typ "
                   "liefen, ist unbekannt ({n} Ergebnisdatei(en) ohne GPU-Angabe).")
SIDE_PROBLEMS = {
    SIDE_REASONS["unplanned"]: "Der Vergleich F enthält {names}: die Konfiguration plant diesen Seed für den Arm nicht; "
                               "diese Vergleiche fehlen.",
    SIDE_REASONS["unusable"]: "Der Vergleich F mit {names} fehlt: der Lauf ist unbrauchbar (siehe oben).",
    SIDE_REASONS["unrecorded"]: "Der Vergleich F hält für {names} nicht fest, aus welchen Dateien er berechnet wurde "
                                "(inputs); diese Vergleiche fehlen.",
    SIDE_REASONS["stale"]: "Der Vergleich F wurde für {names} aus anderen Dateien berechnet als den hier gelesenen; "
                           "diese Vergleiche fehlen.",
}
# a side outside the evaluated seed subset is left out without a problem (only the table names it)


# ============================================================================ plain values
def gpu_of(obj: dict) -> str:
    """The GPU type of a result file, from its ``provenance`` (``utils.provenance``, written by
    ``Session.stamp`` into every result file): :data:`GPU_CPU` where ``cuda`` is false (the
    process had no CUDA), else ``gpu`` (the name of the process's CUDA device 0, runs of white
    space as one space); :data:`GPU_UNKNOWN` without a provenance or without a GPU name in it."""
    prov = obj.get("provenance")
    if not isinstance(prov, dict):
        return GPU_UNKNOWN
    if prov.get("cuda") is False:
        return GPU_CPU
    gpu = prov.get("gpu")
    name = " ".join(gpu.split()) if isinstance(gpu, str) else ""
    return name or GPU_UNKNOWN


def number(x: Any) -> float | None:
    """One JSON value as a float: an int or float (not a bool), or one of the strings
    ``"NaN"``, ``"Infinity"``, ``"-Infinity"`` that ``utils.write_json`` writes for non-finite
    floats; None for anything else (missing, null, text, a list)."""
    if x is None or isinstance(x, (bool, np.bool_)):
        return None
    if isinstance(x, (int, float, np.integer, np.floating)):
        return float(x)
    if isinstance(x, str):
        return NONFINITE.get(x)
    return None


def finite(x: Any) -> float | None:
    """:func:`number` if it is finite, else None."""
    v = number(x)
    return v if v is not None and math.isfinite(v) else None


def whole(x: Any) -> bool:
    """Whether a JSON value is an integer (not a bool, not a float with an integral value)."""
    return isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_))


def numbers(x: Any) -> np.ndarray | None:
    """A JSON number or (nested, rectangular) list of numbers as a float64 array, the strings of
    non-finite floats mapped (:func:`number`); None if it is not one."""
    def conv(v):
        if isinstance(v, (list, tuple)):
            return [conv(u) for u in v]
        f = number(v)
        if f is None:
            raise ValueError(f"not a number: {v!r}")
        return f

    try:
        return np.asarray(conv(x), dtype=np.float64)
    except (ValueError, TypeError):
        return None


def seed_stats(values: list[float | None]) -> dict:
    """Mean and sample standard deviation (ddof 1) over the finite values (one per seed), with
    their number ``n``; None where there are too few values."""
    v = np.asarray([x for x in values if x is not None and math.isfinite(x)], dtype=np.float64)
    return {"mean": float(v.mean()) if v.size else None, "sd": float(v.std(ddof=1)) if v.size > 1 else None,
            "n": int(v.size)}


def ratio(x: float, ref: float) -> float:
    """``x / ref`` with ``x / 0 = inf`` for ``x > 0`` and ``0 / 0 = 0``; NaN if either is NaN (the
    convention of the budget parity in ``train`` and ``pilot``)."""
    if math.isnan(x) or math.isnan(ref):
        return NAN
    if ref == 0:
        return math.inf if x > 0 else 0.0
    return x / ref


def guarded_ratio(num: np.ndarray, den: np.ndarray) -> float:
    """``sum(num) / sum(den)``, NaN when ``|sum(den)| < RATIO_GUARD_REL * sum(|den|)`` (also when
    there are no terms)."""
    num, den = np.asarray(num, dtype=np.float64), np.asarray(den, dtype=np.float64)
    total, scale = float(den.sum()), float(np.abs(den).sum())
    if not scale > 0 or abs(total) < RATIO_GUARD_REL * scale:
        return NAN
    return float(num.sum()) / total


# ============================================================================ writing
def jsonable(obj: Any) -> Any:
    """``obj`` as plain JSON values: numpy scalars and arrays as Python numbers and lists, tuples
    as lists, paths as strings, non-finite floats as the strings ``"NaN"``, ``"Infinity"`` and
    ``"-Infinity"`` (the format of ``utils.write_json``), mapping keys as strings.  Raises for
    two keys of one mapping that become the same string, and for any other type."""
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            key = str(k)
            if key in out:
                raise ValueError(f"two keys of one mapping are both written as {key!r}")
            out[key] = jsonable(v)
        return out
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        if math.isnan(f):
            return "NaN"
        if math.isinf(f):
            return "Infinity" if f > 0 else "-Infinity"
        return f
    if obj is None or isinstance(obj, str):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"cannot write a {type(obj).__name__} as JSON")


def write_text(path: str | os.PathLike, text: str) -> None:
    """Write ``text`` atomically (temporary file in the same directory, fsync, ``os.replace``)."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=dst.parent, prefix=dst.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dst)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def write_json(path: str | os.PathLike, obj: Any) -> None:
    """``obj`` as JSON in the layout of ``utils.write_json`` (indent 1, sorted keys, non-finite
    floats as strings), written atomically."""
    write_text(path, json.dumps(jsonable(obj), indent=1, sort_keys=True, allow_nan=False) + "\n")


# ============================================================================ the configuration
def config_sha256(cfg: ExperimentCfg) -> str:
    """The configuration hash every result file carries (``session.config_sha``)."""
    text = json.dumps(config_to_dict(cfg), sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def pool_format_version() -> int:
    """``data.POOL_FORMAT_VERSION``, read from the source of ``dauerfeuer/data.py`` (importing
    that module imports torch).  RuntimeError if the module has no integer assignment of it at
    the top level."""
    tree = ast.parse(Path(__file__).with_name("data.py").read_text(encoding="utf-8"))
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        if any(isinstance(t, ast.Name) and t.id == "POOL_FORMAT_VERSION" for t in targets) and node.value is not None:
            value = ast.literal_eval(node.value)
            if isinstance(value, int) and not isinstance(value, bool):
                return value
    raise RuntimeError("dauerfeuer/data.py assigns no integer POOL_FORMAT_VERSION at the top level")


def definitions_of(cfg: ExperimentCfg) -> list[dict]:
    """The definitions of "dense" of the decomposition stage, in its order
    (``decompose.block_definitions``; that module imports torch): ``primary`` (offset 0,
    ``eval.dense_primary``), ``thr<NN>`` for every other threshold (offset 0, ``NN`` the
    threshold in percent), ``win<off>`` for every other offset (``eval.dense_primary``) and
    ``stream`` (the held-out stream, ``eval.dense_primary``); each ``{name, source, tau}``."""
    primary = float(cfg.eval.dense_primary)
    defs = [{"name": "primary", "source": "offset:0", "tau": primary}]
    defs += [{"name": f"thr{round(100.0 * float(t), 6):g}", "source": "offset:0", "tau": float(t)}
             for t in cfg.eval.dense_thresholds if float(t) != primary]
    defs += [{"name": f"win{int(o)}", "source": f"offset:{int(o)}", "tau": primary} for o in cfg.data.eval_offsets if o != 0]
    defs.append({"name": "stream", "source": "stream", "tau": primary})
    return defs


def subset_seeds(cfg: ExperimentCfg, seeds: list[int] | None) -> list[int]:
    """The seeds a collection covers, in config order: every seed of the config (``seeds`` None),
    or the subset ``seeds`` (an interim report on the seeds that ran first; the finding is the
    report on all planned seeds).  ValueError for an empty subset, a seed twice or a seed the
    config does not have."""
    every = [int(s) for s in cfg.seeds]
    if seeds is None:
        return every
    chosen = [int(s) for s in seeds]
    if not chosen or len(set(chosen)) != len(chosen):
        raise ValueError(f"the seed subset {chosen} is empty or names a seed twice")
    foreign = [s for s in chosen if s not in every]
    if foreign:
        raise ValueError(f"the seed subset names the seeds {foreign}, which the config does not have (seeds {every})")
    return [s for s in every if s in chosen]


def design_of(cfg: ExperimentCfg, seeds: list[int] | None = None) -> dict | None:
    """The ``design`` of the bundle, or None if the config names no cap or no budget arm.

    ``kind`` = ``design.kind`` of the config (``main_grid``, ``exploratory``, ``smoke``,
    ``calibration`` or None); roles as in ``cfg.design``; ``path`` = ``{0: design.bias}`` (if
    set) and ``design.path``; the planned sizes ``n_docs`` (``data.eval_docs``),
    ``n_docs_subspace`` (``eval.block_docs``), ``n_draws`` (``eval.neighbor_sets``) and ``n_nb_f``
    = min(``endpoints.N_NEIGHBOR_F``, ``eval.neighbor_sets``) (F is computed for the first 10
    draws, as far as there are draws); ``planned`` = every arm of the config with the seeds it is
    planned for (``cfg.arm_seeds``), restricted to the subset ``seeds`` (:func:`subset_seeds`) if
    one is given: an arm planned for none of them is not planned.  For a proper subset the design
    also carries ``full_plan`` = ``{"seeds": every seed of the config, "planned": the plan of the
    whole config}``: the analysis judges the cuts of section 12 against it, because a cut stands
    in the configuration (``endpoints.cuts_not_allowed``)."""
    d = cfg.design
    if d.cap is None or d.budget is None:
        return None
    every, chosen = subset_seeds(cfg, None), subset_seeds(cfg, seeds)
    path = {0: d.bias} if d.bias else {}
    path.update({int(r): a for r, a in sorted(d.path.items())})
    full = {a.name: [int(s) for s in cfg.arm_seeds(a.name)] for a in cfg.arms}
    planned = {name: [s for s in got if s in chosen] for name, got in full.items()}
    out = {"kind": d.kind, "cap": d.cap, "budget": d.budget, "budget_dense_start": d.budget_dense_start,
           "linear": d.linear, "alt_cap": d.alt_cap, "alt_budget": d.alt_budget, "path": path,
           "capacity": {int(r): a for r, a in sorted(d.capacity.items())},
           "n_docs": int(cfg.data.eval_docs), "n_docs_subspace": int(cfg.eval.block_docs),
           "n_draws": int(cfg.eval.neighbor_sets), "n_nb_f": min(endpoints.N_NEIGHBOR_F, int(cfg.eval.neighbor_sets)),
           "planned": {name: got for name, got in planned.items() if got}}
    if chosen != every:
        out["full_plan"] = {"seeds": every, "planned": {name: got for name, got in full.items() if got}}
    return out


def tercile_labels(values: np.ndarray) -> tuple[np.ndarray, list[float]]:
    """Terciles of the finite entries of ``values``: the edges ``e1, e2`` are their 1/3 and 2/3
    quantiles (numpy's linear interpolation); the label of an entry is 0 below ``e1``, 1 in
    ``[e1, e2)``, 2 from ``e2`` on, and -1 where it is not finite.  Without finite entries every
    label is -1 and the edges are NaN."""
    v = np.asarray(values, dtype=np.float64)
    ok = np.isfinite(v)
    if not ok.any():
        return np.full(v.shape, -1, dtype=np.int8), [NAN, NAN]
    edges = np.quantile(v[ok], [1.0 / 3.0, 2.0 / 3.0])
    labels = np.full(v.shape, -1, dtype=np.int8)
    labels[ok] = np.searchsorted(edges, v[ok], side="right").astype(np.int8)
    return labels, [float(e) for e in edges]


def by_label(values: np.ndarray, labels: np.ndarray, n: int = 3) -> list[float]:
    """Mean of the finite ``values`` per label 0..n-1 (NaN for a label without values)."""
    v = np.asarray(values, dtype=np.float64)
    out = []
    for k in range(n):
        sel = (labels == k) & np.isfinite(v)
        out.append(float(v[sel].mean()) if sel.any() else NAN)
    return out


# ============================================================================ one run
@dataclass
class _Run:
    """What the bundle and the tables take from one usable (seed, arm)."""

    seed: int
    arm: str
    meta: dict
    ev: dict
    eval_npz_sha256: str
    readings: dict                    # {reading: {m: [D] float64}}
    relu: dict | None = None          # firing and credit numbers of a ReLU arm
    links: dict | None = None         # {"cancellation", "n80"} [L] float64 (link arms)
    dec: dict | None = None           # the decomposition (budget-role arms)
    terciles: dict = field(default_factory=dict)   # exploratory per-tercile numbers


class _Collector:
    """Reads the result files of one experiment; see the module docstring."""

    def __init__(self, cfg: ExperimentCfg, out_root: str | os.PathLike, seeds: list[int] | None = None) -> None:
        self.cfg = cfg
        self.out_root = Path(out_root)
        self.paths = RunPaths.make(out_root, cfg.name)
        self.sha = config_sha256(cfg)                # of the full config, also for a seed subset
        self.seeds = subset_seeds(cfg, seeds)
        self.design = design_of(cfg, seeds)
        self.offsets = [int(o) for o in cfg.data.eval_offsets]
        self.D, self.T = int(cfg.data.eval_docs), int(cfg.data.seq_len)
        self.inputs: dict[str, str] = {}
        self.stamps: dict[str, dict] = {}        # files whose content entered the bundle
        # stage -> GPU type -> the result files of that stage computed on it (:meth:`gpu_seen`)
        self.gpus: dict[str, dict[str, list[str]]] = {stage: {} for stage in GPU_STAGES}
        self.problems: list[str] = []
        self.data_reasons: list[str] = []        # why the data check fails
        self.unchecked_weights: list[str] = []
        self.runs: dict[tuple[str, int], _Run] = {}
        self.baselines: dict | None = None
        self.base_links: np.ndarray | None = None    # [D, Hq] strong links, offset 0
        self.labels: dict[str, np.ndarray] = {}      # tercile labels [D, T]
        self.edges: dict[str, list[float]] = {}
        self.link_doc: dict[int, np.ndarray] = {}    # per seed: link_doc (float64) shared by the link arms
        self.link_ref: dict[int, tuple[str, tuple]] = {}   # per seed: (arm, identity arrays)
        self.link_mismatch: list[str] = []
        self.dc_den: dict[tuple[str, int], np.ndarray] = {}   # [2, D] links with positive mass per side
        self.links_unusable: set[tuple[str, int]] = set()      # runs whose links are not the baselines'
        # runs whose meta.json records that they did not run: {"status": "diverged", "step", "error"} or
        # {"status": "not_trained", "reason"}
        self.not_run: dict[tuple[str, int], dict] = {}
        self.not_run_pins: dict[tuple[str, int], Any] = {}
        self._pin: dict | None = None                           # :meth:`calibration_pin`, once computed
        self.code_seen: dict[str, dict[str, list[str]]] = {}   # module -> code SHA-256 -> files
        self._calibration: dict[str, dict | None] = {}
        self._pilot_file: tuple[dict | None, Path | None] | None = None   # :meth:`read_pilot_file`, once read
        d = cfg.design
        roles = {role: getattr(d, role) for role in BUDGET_ROLES}
        self.budget_roles = {name: role for role, name in roles.items() if name}
        self.link_arms = ([d.cap] + ([d.bias] if d.bias else []) + list(d.path.values())) if self.design else []

    def arm_seeds(self, arm: str) -> list[int]:
        """The seeds ``arm`` is planned for (``cfg.arm_seeds``, config order) within the seeds of
        this collection (:func:`subset_seeds`)."""
        return [int(s) for s in self.cfg.arm_seeds(arm) if int(s) in self.seeds]

    # ------------------------------------------------------------------ files
    def rel(self, path: str | os.PathLike) -> str:
        return Path(os.path.relpath(path, self.out_root)).as_posix()

    def problem(self, text: str) -> None:
        if text not in self.problems:
            self.problems.append(text)

    def data_fails(self, text: str) -> None:
        """A reason why the check "Daten" fails; also a problem."""
        if text not in self.data_reasons:
            self.data_reasons.append(text)
        self.problem(f"Datenprüfung: {text}")

    def _bytes(self, path: Path) -> bytes | None:
        try:
            data = Path(path).read_bytes()
        except FileNotFoundError:
            return None
        self.inputs[self.rel(path)] = hashlib.sha256(data).hexdigest()
        return data

    def file_sha(self, path: Path) -> str | None:
        """SHA-256 of a file that is not parsed (a weights file), read in chunks."""
        h = hashlib.sha256()
        try:
            with open(path, "rb") as f:
                for block in iter(lambda: f.read(1 << 20), b""):
                    h.update(block)
        except FileNotFoundError:
            return None
        self.inputs[self.rel(path)] = h.hexdigest()
        return h.hexdigest()

    def read_json(self, path: Path) -> dict | None:
        """The JSON object in ``path``; None if the file does not exist or is not a JSON object
        (the latter named under problems)."""
        data = self._bytes(path)
        if data is None:
            return None
        try:
            obj = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as err:
            self.problem(f"{self.rel(path)} ist kein lesbares JSON ({err}); nicht verwendet.")
            return None
        if not isinstance(obj, dict):
            self.problem(f"{self.rel(path)} enthält kein JSON-Objekt; nicht verwendet.")
            return None
        return obj

    def read_npz(self, path: Path, required: tuple, optional: tuple = ()) -> tuple[dict, str] | None:
        """The arrays ``required`` (and those of ``optional`` that exist) of the NPZ file
        ``path`` and the SHA-256 of its bytes; None if the file does not exist, cannot be read
        (no zip archive, a damaged or truncated member, a member that is not an array) or lacks
        a required array (the latter two named under problems)."""
        data = self._bytes(path)
        if data is None:
            return None
        try:
            with np.load(io.BytesIO(data), allow_pickle=False) as z:
                missing = [k for k in required if k not in z.files]
                if missing:
                    self.problem(f"{self.rel(path)}: es fehlen die Felder {', '.join(missing)}; nicht verwendet.")
                    return None
                arrays = {k: z[k] for k in dict.fromkeys((*required, *optional)) if k in z.files}
        # what numpy and zipfile raise for damaged bytes (NotImplementedError: a damaged header
        # names an unknown zip version or compression method)
        except (ValueError, OSError, EOFError, zipfile.BadZipFile, zlib.error, NotImplementedError) as err:
            self.problem(f"{self.rel(path)} ist keine lesbare NPZ-Datei ({err}); nicht verwendet.")
            return None
        return arrays, self.inputs[self.rel(path)]

    def entered(self, path: Path, obj: dict) -> None:
        """``obj`` (read from ``path``) enters the bundle: its stamp takes part in the data check
        and its ``code_sha256`` in :meth:`code_agrees`."""
        self.stamps[self.rel(path)] = {k: obj.get(k) for k in STAMP_KEYS}
        self.code_of(path, obj)

    def code_of(self, path: Path, obj: dict) -> None:
        """Note the ``code_sha256`` (``{module: SHA-256 of its source file}``) that the result
        JSON ``obj`` (read from ``path``) records, if it records one."""
        code = obj.get("code_sha256")
        if not isinstance(code, dict):
            return
        rel = self.rel(path)
        for module, digest in code.items():
            files = self.code_seen.setdefault(str(module), {}).setdefault(str(digest), [])
            if rel not in files:
                files.append(rel)

    def gpu_seen(self, stage: str, path: Path, obj: dict) -> None:
        """Note the GPU type (:func:`gpu_of`) of the result file ``obj`` (read from ``path``) of
        ``stage`` (:data:`GPU_STAGES`) for the table ``gpus``."""
        files = self.gpus[stage].setdefault(gpu_of(obj), [])
        rel = self.rel(path)
        if rel not in files:
            files.append(rel)

    def code_agrees(self) -> None:
        """Every result JSON that records the code of a module (``code_sha256``) records the same
        SHA-256 for it.  A disagreement is named under problems with the modules and the files
        of each version; it excludes nothing."""
        parts = []
        for module in sorted(self.code_seen):
            versions = self.code_seen[module]
            if len(versions) > 1:
                parts.append(f"{module}: " + "; ".join(f"{digest[:12]} in {', '.join(sorted(files))}"
                                                       for digest, files in sorted(versions.items())))
        if parts:
            self.problem("Die Ergebnisdateien wurden mit verschiedenem Code berechnet (code_sha256): "
                         + " | ".join(parts) + ". Die Werte werden trotzdem verwendet.")

    # ------------------------------------------------------------------ baselines
    def read_baselines(self) -> None:
        """``baselines.json`` and ``baselines.npz``: the chain's native numbers, the pool facts,
        the strong links per document and head (offset 0) and the tercile labels of the query
        tokens (offset 0): by surprisal and by surprisal minus prior entropy.  The NPZ is used
        only if it is the file the JSON was written with (``npz_sha256``); the JSON carries its
        own stamp and is used either way."""
        p = self.paths
        bj = self.read_json(p.baselines_json)
        if bj is None:
            self.problem(f"{self.rel(p.baselines_json)} fehlt: Skalen, Rauschboden, Identitätsantwort und "
                         "Daten des Token-Pools fehlen in der Messkette.")
            return
        wrong = [f"{k} = {bj.get(k)!r}" for k, want in (("n_docs", self.D), ("seq_len", self.T), ("offsets", self.offsets))
                 if bj.get(k) != want]
        if wrong:
            self.problem(f"{self.rel(p.baselines_json)} passt nicht zur Konfiguration ({'; '.join(wrong)}); nicht verwendet.")
            return
        self.baselines = bj
        self.entered(p.baselines_json, bj)
        self.gpu_seen("baselines", p.baselines_json, bj)
        got = self.read_npz(p.baselines_npz, ("strong_links_doc_head",), ("surprisal", "prior_entropy"))
        if got is None:
            self.problem(f"{self.rel(p.baselines_npz)} fehlt oder ist unbrauchbar: Linkzahlen und Terzile fehlen.")
            return
        if bj.get("npz_sha256") != got[1]:
            self.problem(f"{self.rel(p.baselines_npz)} ist nicht die Datei, mit der {self.rel(p.baselines_json)} "
                         "geschrieben wurde (npz_sha256): Linkzahlen und Terzile fehlen.")
            return
        arrays = got[0]
        links = arrays["strong_links_doc_head"]
        heads = ((bj.get("native") or {}).get("strong_links_head"))
        if links.ndim != 3 or links.shape[:2] != (len(self.offsets), self.D) or heads is None \
                or [int(v) for v in links[0].astype(np.int64).sum(axis=0)] != heads:
            self.problem(f"{self.rel(p.baselines_npz)} passt nicht zu {self.rel(p.baselines_json)} "
                         "(starke Links je Head); nicht verwendet.")
            return
        self.base_links = links[0].astype(np.int64)
        sur, ent = arrays.get("surprisal"), arrays.get("prior_entropy")
        shape = (len(self.offsets), self.D, self.T)
        if sur is None or ent is None or sur.shape != shape or ent.shape != shape:
            self.problem(f"{self.rel(p.baselines_npz)}: Surprisal und vorherige Entropie fehlen; keine Terzile.")
            return
        s0 = sur[0].astype(np.float64)
        for key, values in zip(TERCILE_KEYS, (s0, s0 - ent[0].astype(np.float64))):
            self.labels[key], self.edges[key] = tercile_labels(values)

    # ------------------------------------------------------------------ runs
    def read_run(self, seed: int, arm: str) -> _Run | None:
        """One (seed, arm) if it is usable (module docstring), else None with the reason under
        problems.  A run whose ``meta.json`` records ``diverged`` (``{step, error}``, written by
        the training) is named as diverged, one that records ``not_trained`` (``{reason}``: the
        training did not train it because its budget source did not run) as not trained; either
        did not run and is recorded in ``not_run``, and its missing files (the training keeps no
        weights of such an arm) are not named besides.  The strong links of a ReLU
        run's evaluation (``links_sha256``) must be those of ``baselines.json``; otherwise the
        run's link-based numbers (dense credit, the denominator of DC, the link records and,
        for the run of the budget arm, its neighbour control) are not used
        (:meth:`links_of_run`, ``links_unusable``; the neighbour control is set aside by
        :meth:`bundle_neighbors` and :meth:`subspace`)."""
        cfg, p, D, T = self.cfg, self.paths, self.D, self.T
        spec = cfg.arm(arm)
        where = f"{arm}, Seed {seed}"
        files = (p.arm_meta(seed, arm), p.eval_json(seed, arm), p.eval_npz(seed, arm))
        if files[0].exists():
            meta = self.read_json(files[0])
            diverged = meta.get("diverged") if meta is not None else None
            not_trained = meta.get("not_trained") if meta is not None else None
            if diverged is not None or not_trained is not None:
                # the training writes the calibration pin into these meta files as well, and its GPU
                self.not_run_pins[(arm, seed)] = meta.get("calibration_sha256")
                self.gpu_seen("training", files[0], meta)
            if diverged is not None:
                step, error = ((diverged.get("step"), diverged.get("error")) if isinstance(diverged, dict)
                               else (None, diverged))
                self.not_run[(arm, seed)] = {"status": "diverged", "step": step, "error": error}
                self.problem(f"{where}: Lauf divergiert bei Schritt {step}: {error}; der Lauf gilt als nicht gelaufen.")
                return None
            if not_trained is not None:
                reason = not_trained.get("reason") if isinstance(not_trained, dict) else not_trained
                reason = "ohne Angabe eines Grundes" if reason in (None, "") else str(reason)
                self.not_run[(arm, seed)] = {"status": "not_trained", "reason": reason}
                self.problem(f"{where}: der Lauf wurde nicht trainiert ({reason}).")
                return None
        missing = [self.rel(f) for f in files if not f.exists()]
        if missing:
            self.problem(f"{where}: {', '.join(missing)} fehlt; der Lauf gilt als nicht gelaufen.")
            return None
        meta, ev = self.read_json(files[0]), self.read_json(files[1])
        if meta is None or ev is None:
            return None
        wrong = [f"{name}: {key} = {obj.get(key)!r}" for name, obj in (("meta.json", meta), ("Auswertung", ev))
                 for key, want in (("seed", seed), ("arm", arm)) if obj.get(key) != want]
        wrong += [f"Auswertung: {key} = {ev.get(key)!r} statt {want!r}"
                  for key, want in (("offsets", self.offsets), ("n_docs", D), ("seq_len", T)) if ev.get(key) != want]
        if wrong:
            self.problem(f"{where}: die Dateien gehören nicht zu diesem Lauf ({'; '.join(wrong)}); "
                         "der Lauf gilt als nicht gelaufen.")
            return None
        weights = p.weights(seed, arm)
        wsha = self.file_sha(weights) if weights.exists() else None
        if wsha is None:
            self.unchecked_weights.append(where)
        elif ev.get("weights_sha256") != wsha:
            self.problem(f"{where}: die Auswertung wurde aus anderen Gewichten berechnet als denen in "
                         f"{self.rel(weights)} (weights_sha256); der Lauf gilt als nicht gelaufen.")
            return None

        relu = spec.activation == "relu"
        keys = ["kl_next_tok", "kl_attn_tok"]
        if relu:
            keys += ["rate_q", "rate_k", "rate_q_stream", "rate_k_stream", "credit_q_doc", "credit_k_doc",
                     "n_links_doc_head"]
        if arm in self.link_arms:
            keys += [*LINK_ID, "link_total", "link_abs", "link_n80"]
        if self.budget_roles.get(arm) == "budget" and self.labels:
            keys += ["link_doc", "link_t", "link_total", "link_dd", "link_ds", "link_sd"]
        got = self.read_npz(files[2], tuple(dict.fromkeys(keys)))
        if got is None:
            self.problem(f"{where}: die NPZ-Datei der Auswertung ist unbrauchbar; der Lauf gilt als nicht gelaufen.")
            return None
        arrays, npz_sha = got
        if ev.get("npz_sha256") != npz_sha:
            self.problem(f"{where}: {self.rel(files[2])} ist nicht die Datei, mit der {self.rel(files[1])} geschrieben "
                         "wurde (npz_sha256); der Lauf gilt als nicht gelaufen.")
            return None
        readings = self._readings(where, ev, arrays)
        if readings is None:
            return None
        run = _Run(seed=seed, arm=arm, meta=meta, ev=ev, eval_npz_sha256=npz_sha, readings=readings)
        if arm in (cfg.design.cap, cfg.design.budget) and self.labels:
            run.terciles["kl"] = {key: {m: by_label(arrays[f"{KL_KEY[m]}_tok"][0], lab) for m in MEASURES}
                                  for key, lab in self.labels.items()}
        dec_files: list[tuple[Path, dict]] = []
        if relu:
            run.relu = self._relu_numbers(where, ev, arrays)
            if run.relu is None:
                return None
            if not self.links_of_run(arm, where, ev):
                self.links_unusable.add((arm, seed))
                run.relu["dense_credit"] = {s: NAN for s in SIDES}
                run.relu["dc_den"] = np.full_like(run.relu["dc_den"], NAN)
            if arm in self.budget_roles:
                run.dec = self.read_decomposition(run, arrays, dec_files)
                if run.dec is None:
                    return None
            if self.budget_roles.get(arm) == "budget" and self.labels and (arm, seed) not in self.links_unusable:
                run.terciles["block_share"] = self._block_share_terciles(arrays)
            run.relu.pop("arrays")
        if arm in self.link_arms and (arm, seed) not in self.links_unusable:
            self._links(run, arrays)
        self.entered(files[0], meta)
        self.entered(files[1], ev)
        self.gpu_seen("training", files[0], meta)
        self.gpu_seen("evaluation", files[1], ev)
        for path, obj in dec_files:
            self.entered(path, obj)
            self.gpu_seen("decomposition", path, obj)
        return run

    def _readings(self, where: str, ev: dict, arrays: dict) -> dict | None:
        """The KL readings of one run (module docstring), after the NPZ has been tied to its
        JSON; None (and a problem) if the arrays have the wrong shape or do not match."""
        n_off, D, T = len(self.offsets), self.D, self.T
        tok = {m: arrays[f"{KL_KEY[m]}_tok"] for m in MEASURES}
        if any(a.shape != (n_off, D, T) for a in tok.values()):
            self.problem(f"{where}: die KL je Token hat nicht die Form [{n_off}, {D}, {T}]; der Lauf gilt als "
                         "nicht gelaufen.")
            return None
        bad = []
        fidelity = ev.get("fidelity") if isinstance(ev.get("fidelity"), dict) else {}
        for oi, off in enumerate(self.offsets):
            fid = fidelity.get(str(off)) if isinstance(fidelity.get(str(off)), dict) else {}
            for m in MEASURES:
                want, have = finite(fid.get(KL_KEY[m])), float(tok[m][oi].astype(np.float64).mean())
                if want is None or not math.isclose(have, want, rel_tol=FIDELITY_RTOL, abs_tol=0.0):
                    bad.append(f"{m} bei Offset {off}: NPZ {have:.6g}, JSON {want}")
        if bad:
            self.problem(f"{where}: die NPZ-Datei der Auswertung passt nicht zu ihrem JSON ({'; '.join(bad)}); "
                         "der Lauf gilt als nicht gelaufen.")
            return None
        L = int(self.cfg.eval.link_min_query_pos)
        readings: dict[str, dict] = {"primary": {}, "shifted": {}, "late": {}}
        for m in MEASURES:
            t64 = tok[m].astype(np.float64)
            readings["primary"][m] = t64[0].mean(axis=1)
            if n_off >= 2:
                readings["shifted"][m] = t64[1:].mean(axis=2).mean(axis=0)
            if L < T:
                readings["late"][m] = t64[0, :, L:].mean(axis=1)
        readings = {rd: v for rd, v in readings.items() if v}
        bad = [f"{rd}/{m}" for rd, v in readings.items() for m, x in v.items() if not np.isfinite(x).all()]
        if bad:
            self.problem(f"{where}: nicht endliche KL in den Lesarten {', '.join(bad)} (bleiben unbekannt).")
        return readings

    def _relu_numbers(self, where: str, ev: dict, arrays: dict) -> dict | None:
        """Firing and credit numbers of a ReLU run: summed offset-0 rates per side; per side the
        links with positive mass ``dc_den`` ``[2, D]`` = per document the credit summed over all
        neurons (float64; a link with positive mass contributes 1, one without contributes 0,
        prereg section 3, "Credit"); the dense credit at ``eval.dense_primary`` per side = credit
        of the neurons with offset-0 rate >= tau summed over documents, divided by the sum of
        ``dc_den`` of that side (the evaluation's ``dense_credit_denominator``; NaN if it is
        0); the strong links per document and head and their total ``n_links``; per side
        ``n_links_no_mass`` = ``n_links`` minus the rounded number of links with positive mass.
        A number of links with positive mass above ``n_links`` by more than 1e-3 is named.
        ``arrays`` (rates and credit, for the decomposition) is removed by the caller.  None
        (and a problem) if the shapes do not fit together."""
        n_off, D = len(self.offsets), self.D
        rate = {s: arrays[f"rate_{s}"] for s in SIDES}
        stream = {s: arrays[f"rate_{s}_stream"] for s in SIDES}
        credit = {s: arrays[f"credit_{s}_doc"] for s in SIDES}
        links = arrays["n_links_doc_head"]
        ok = all(rate[s].ndim == 3 and rate[s].shape[0] == n_off and stream[s].shape == rate[s].shape[1:]
                 and credit[s].shape == (D, *rate[s].shape[1:]) for s in SIDES)
        ok = ok and links.shape == (D, rate["q"].shape[1])
        if not ok:
            self.problem(f"{where}: Feuerraten, Credit und Linkzahlen der Auswertung haben unvereinbare Formen; "
                         "der Lauf gilt als nicht gelaufen.")
            return None
        links = links.astype(np.int64)
        total = int(links.sum())
        tau = float(self.cfg.eval.dense_primary)
        dense_credit, no_mass = {}, {}
        den = np.stack([credit[s].astype(np.float64).sum(axis=(1, 2)) for s in SIDES])     # [2, D]
        assert den.shape == (len(SIDES), D), den.shape
        for j, s in enumerate(SIDES):
            dense = rate[s][0].astype(np.float64) >= tau
            num = float(np.einsum("dhm,hm->", credit[s].astype(np.float64), dense))
            with_mass = float(den[j].sum())
            dense_credit[s] = num / with_mass if with_mass > 0 else NAN
            if with_mass > total + 1e-3:
                self.problem(f"{where}: auf der Seite {s} haben {with_mass:.6g} Links positive Masse, mehr als die "
                             f"{total} starken Links; die Summe des Credits je Link ist nicht 1.")
            no_mass[s] = total - int(round(with_mass))
        return {"rate_sum_eval": {s: float(rate[s][0].astype(np.float64).sum()) for s in SIDES},
                "dense_credit": dense_credit, "n_links_doc_head": links, "n_links": total, "dc_den": den,
                "n_links_no_mass": no_mass, "arrays": {"rate": rate, "stream": stream, "credit": credit}}

    def links_of_run(self, arm: str, where: str, ev: dict) -> bool:
        """Are the strong links of a ReLU run's evaluation those of ``baselines.json``: both
        record ``links_sha256`` (evaluate.links_sha256 of the strong-link list) and they are
        equal?  False (and a problem) otherwise; without ``baselines.json`` nothing is compared
        and True is returned (its absence is named by :meth:`read_baselines`).  The problem names
        what is not used: dense credit, the denominator of DC and the link records, and for a run
        of the budget arm (role "budget", whose neighbour sets were drawn to match the credit of
        its strong links) also its neighbour control (the neighbour draws, the shares without
        comparison set and the neighbour values of F)."""
        if self.baselines is None:
            return True
        want, got = self.baselines.get("links_sha256"), ev.get("links_sha256")
        if isinstance(want, str) and want and got == want:
            return True
        why = ("baselines.json hält keine starken Links fest (links_sha256)" if not (isinstance(want, str) and want)
               else "die Auswertung hält ihre starken Links nicht fest (links_sha256)" if got is None
               else "die Auswertung wurde auf anderen starken Links gerechnet als baselines.json (links_sha256)")
        if self.budget_roles.get(arm) == "budget":
            self.problem(f"{where}: {why}; dichter Kredit, Nenner von DC, Link-Datensätze und Nachbarkontrolle "
                         "(Nachbarziehungen, Anteile ohne Vergleichsmenge, Nachbarwerte von F) dieses Laufs werden "
                         "nicht verwendet.")
        else:
            self.problem(f"{where}: {why}; dichter Kredit, Nenner von DC und Link-Datensätze dieses Laufs werden nicht "
                         "verwendet.")
        return False

    def read_decomposition(self, run: _Run, arrays: dict, entered: list) -> dict | None:
        """The decomposition of a budget-role run (module docstring): blocks per definition,
        the neighbour draws (role budget) and the per-token damage of the primary block by
        tercile (role budget, exploratory).  None (and a problem) if it is missing or does not
        belong to the run; ``entered`` receives the files to stamp once the run is accepted."""
        cfg, p, D = self.cfg, self.paths, self.D
        seed, arm, where = run.seed, run.arm, f"{run.arm}, Seed {run.seed}"
        jpath, zpath = p.decompose_json(seed, arm), p.decompose_npz(seed, arm)
        missing = [self.rel(f) for f in (jpath, zpath) if not f.exists()]
        if missing:
            self.problem(f"{where}: {', '.join(missing)} fehlt; ein Budget-Arm ohne Zerlegung gilt als nicht gelaufen.")
            return None
        dj = self.read_json(jpath)
        role = self.budget_roles[arm]
        optional = ("nb_kl_attn_doc_head", "nb_stage_names", "nb_covered_head", "kl_next_tok_none",
                    "kl_next_tok_intact", "kl_attn_tok_none", "kl_attn_tok_intact", *DESCRIPTIVE_ARRAYS) \
            if role == "budget" else ()
        got = self.read_npz(zpath, ("def_names", "def_source", "def_tau", "dense_mask_q", "dense_mask_k", "kl_next_doc",
                                    "kl_attn_doc_head", "computed", "stage_names", "scope_names"), optional)
        if dj is None or got is None:
            self.problem(f"{where}: die Zerlegung ist unbrauchbar; ein Budget-Arm ohne Zerlegung gilt als nicht gelaufen.")
            return None
        z, zsha = got
        if dj.get("npz_sha256") != zsha:
            self.problem(f"{where}: {self.rel(zpath)} ist nicht die Datei, mit der {self.rel(jpath)} geschrieben "
                         "wurde (npz_sha256); die Zerlegung ist unbrauchbar, der Lauf gilt als nicht gelaufen.")
            return None
        if dj.get("seed") != seed or dj.get("arm") != arm or dj.get("n_docs") != D:
            self.problem(f"{where}: {self.rel(jpath)} gehört zu einem anderen Lauf (seed, arm, n_docs); der Lauf "
                         "gilt als nicht gelaufen.")
            return None
        for key, want, what in (("weights_sha256", run.ev.get("weights_sha256"), "anderen Gewichten"),
                                ("eval_npz_sha256", run.eval_npz_sha256, "einer anderen Auswertung")):
            if dj.get(key) != want:
                self.data_fails(f"{where}: die Zerlegung wurde aus {what} berechnet als die gelesene ({key}).")
                self.problem(f"{where}: Zerlegung und Auswertung passen nicht zusammen; der Lauf gilt als nicht gelaufen.")
                return None
        defs = definitions_of(cfg)
        names = [str(x) for x in z["def_names"]]
        sources = [str(x) for x in z["def_source"]]
        taus = [float(x) for x in np.asarray(z["def_tau"], dtype=np.float64)]
        if names != [d["name"] for d in defs] or sources != [d["source"] for d in defs] \
                or taus != [d["tau"] for d in defs]:
            self.problem(f"{where}: die Definitionen von „dicht“ der Zerlegung ({names}) sind nicht die der "
                         f"Konfiguration ({[d['name'] for d in defs]}); der Lauf gilt als nicht gelaufen.")
            return None
        stage_names = [str(x) for x in z["stage_names"]]
        scope_names = [str(x) for x in z["scope_names"]]
        if any(s not in stage_names for s in STAGES) or "both" not in scope_names:
            self.problem(f"{where}: der Zerlegung fehlen Stufen oder der Bereich „both“ ({stage_names}, "
                         f"{scope_names}); der Lauf gilt als nicht gelaufen.")
            return None
        idx, both = [stage_names.index(s) for s in STAGES], scope_names.index("both")
        rel = run.relu["arrays"]
        n_def, Hq = len(defs), rel["rate"]["q"].shape[1]
        kn, ka, computed = z["kl_next_doc"], z["kl_attn_doc_head"], z["computed"]
        masks = {s: z[f"dense_mask_{s}"] for s in SIDES}
        shapes_ok = (kn.shape == (n_def, len(scope_names), len(stage_names), D)
                     and ka.shape == (n_def, len(scope_names), len(stage_names), D, Hq)
                     and computed.shape == (n_def, len(scope_names), len(stage_names))
                     and all(masks[s].shape == (n_def, *rel["rate"][s].shape[1:]) for s in SIDES))
        if not shapes_ok:
            self.problem(f"{where}: die Felder der Zerlegung haben nicht die Formen der Auswertung; der Lauf gilt "
                         "als nicht gelaufen.")
            return None
        credit64 = {s: rel["credit"][s].astype(np.float64) for s in SIDES}
        blocks: dict[str, dict] = {}
        for i, d in enumerate(defs):
            src = d["source"]
            rate = {s: rel["stream"][s] if src == "stream" else rel["rate"][s][self.offsets.index(int(src.split(":")[1]))]
                    for s in SIDES}
            mask = {s: masks[s][i].astype(bool) for s in SIDES}
            if any(not np.array_equal(mask[s], rate[s].astype(np.float64) >= d["tau"]) for s in SIDES):
                self.problem(f"{where}: die dichten Neuronen der Definition {d['name']} in der Zerlegung sind nicht "
                             "die der Feuerraten der Auswertung; diese Definition fehlt.")
                continue
            if not computed[i, both, idx].all():
                self.problem(f"{where}: die Zerlegung hat für die Definition {d['name']} nicht alle Stufen "
                             "berechnet (bleiben unbekannt).")
            n_dense = np.array([int(mask[s].sum()) for s in SIDES], dtype=np.int64)
            kl_stage = {"KN": kn[i, both][idx].astype(np.float64),
                        "KA": ka[i, both][idx].astype(np.float64).mean(axis=-1)}
            if n_dense.sum() > 0 and not all(np.isfinite(v).all() for v in kl_stage.values()):
                self.problem(f"{where}: nicht endliche KL in den Stufen der Definition {d['name']} "
                             "(bleiben unbekannt).")
            blocks[d["name"]] = {
                "n_dense": n_dense,
                "dc_num": np.stack([np.einsum("dhm,hm->d", credit64[s], mask[s]) for s in SIDES]),
                "kl_stage": kl_stage,
            }
        primary = blocks.get("primary")
        if primary is not None:
            for m in MEASURES:
                a, b = float(primary["kl_stage"][m][0].mean()), float(run.readings["primary"][m].mean())
                if not math.isclose(a, b, rel_tol=INTACT_RTOL):
                    self.problem(f"{where}: der unveränderte Arm der Zerlegung hat {m} = {a:.6g}, die Auswertung "
                                 f"{b:.6g} (relative Abweichung über {INTACT_RTOL:g}).")
        out = {"json": dj, "npz_sha256": zsha, "blocks": blocks, "neighbors": None, "terciles": {}, "descriptive": None}
        if role == "budget":
            # a seed without a dense neuron under the primary definition has no dense block: its
            # shares without comparison set are NaN by design (unknown if the primary definition
            # could not be read)
            has_block = primary is None or int(primary["n_dense"].sum()) > 0
            out["neighbors"] = self._neighbors(where, dj, z, ka[0, both], stage_names, Hq, has_block)
            out["descriptive"] = self._descriptive_arrays(where, z, kn[0, both], stage_names, Hq,
                                                          None if out["neighbors"] is None
                                                          else out["neighbors"]["ka_damage"].shape[0])
            if self.labels:
                out["terciles"] = self._damage_terciles(z)
        entered.append((jpath, dj))
        return out

    def _neighbors(self, where: str, dj: dict, z: dict, ka_both: np.ndarray, stage_names: list[str],
                   Hq: int, has_block: bool) -> dict | None:
        """The neighbour draws of one seed of the budget arm (module docstring): ``ka_damage``
        ``[n_draws, 6]``, ``ka_damage_head`` ``[n_draws, 6, Hq]``, ``covered`` ``[n_draws, Hq]``
        (None, and a problem, without ``nb_covered_head`` of that form), ``ka_dense_head``
        ``[6, Hq]``, ``uncovered_share`` (NaN, and a problem, where the JSON records none) and
        ``uncovered_damage_share`` (NaN, and a problem, where the JSON lacks it or records no
        finite share in [0, 1]; NaN where it records null, a problem -- with the reason of
        ``skipped["neighbors/damage"]`` -- only for a seed with a dense block, ``has_block``: the
        decomposition records null for a seed without one by design, and the rule reads the share
        only for the seeds with a block).  ``ka_both``: ``kl_attn_doc_head`` of the primary
        definition in scope both, ``[n_stage, D, Hq]``, its stages named by ``stage_names``.  None
        (and a problem) without the draws."""
        nb, names, cov = z.get("nb_kl_attn_doc_head"), z.get("nb_stage_names"), z.get("nb_covered_head")
        need = list(STAGES[1:])
        if nb is None or names is None:
            self.problem(f"{where}: der Zerlegung fehlt die Nachbarkontrolle.")
            return None
        names = [str(x) for x in names]
        if any(s not in names for s in need) or nb.ndim != 4 or nb.shape[1] != len(names) or nb.shape[2:] != (self.D, Hq):
            self.problem(f"{where}: die Nachbarkontrolle der Zerlegung hat nicht die erwartete Form; sie fehlt.")
            return None
        n_draws = nb.shape[0]
        intact64 = ka_both[stage_names.index("intact")].astype(np.float64)              # [D, Hq]
        intact, intact_head = float(intact64.mean()), intact64.mean(axis=0)
        damage = np.stack([nb[:, names.index(s)].astype(np.float64).mean(axis=(1, 2)) for s in need], axis=1) - intact
        damage_head = (np.stack([nb[:, names.index(s)].astype(np.float64).mean(axis=1) for s in need], axis=1)
                       - intact_head[None, None, :])
        dense_head = np.stack([(ka_both[stage_names.index(s)].astype(np.float64) - intact64).mean(axis=0)
                               for s in need])
        assert damage.shape == (n_draws, len(need)) and damage_head.shape == (n_draws, len(need), Hq), damage_head.shape
        assert dense_head.shape == (len(need), Hq), dense_head.shape
        covered = None
        if cov is None or cov.dtype != np.bool_ or cov.shape != (n_draws, Hq):
            self.problem(f"{where}: der Zerlegung fehlt, welche Heads in den Nachbarziehungen abgedeckt sind "
                         f"(nb_covered_head [{n_draws}, {Hq}], bool); die Nachbarkontrolle je Head fehlt.")
        else:
            covered = cov.copy()
        nbj = dj.get("neighbors") if isinstance(dj.get("neighbors"), dict) else {}
        unc = number(nbj.get("uncovered_share"))
        if unc is None:
            self.problem(f"{where}: der Zerlegung fehlt der Anteil des Credits ohne Vergleichsmenge (uncovered_share).")
        unc_damage = finite(nbj.get("uncovered_damage_share"))
        if "uncovered_damage_share" not in nbj:
            self.problem(f"{where}: der Zerlegung fehlt der Anteil des Schadens ohne Vergleichsmenge "
                         "(uncovered_damage_share).")
        elif nbj["uncovered_damage_share"] is None:
            if has_block:
                skipped = dj.get("skipped") if isinstance(dj.get("skipped"), dict) else {}
                why = skipped.get("neighbors/damage")
                self.problem(f"{where}: die Zerlegung hält keinen Anteil des Schadens ohne Vergleichsmenge fest "
                             f"(uncovered_damage_share ist null){f': {why}' if why else ''}.")
        elif unc_damage is None or not 0.0 <= unc_damage <= 1.0:
            unc_damage = None
            self.problem(f"{where}: der Anteil des Schadens ohne Vergleichsmenge der Zerlegung ist "
                         f"{json.dumps(nbj['uncovered_damage_share'])}, kein Anteil zwischen 0 und 1 "
                         "(uncovered_damage_share); er gilt als unbekannt.")
        return {"ka_damage": damage, "ka_damage_head": damage_head, "covered": covered, "ka_dense_head": dense_head,
                "uncovered_share": NAN if unc is None else unc,
                "uncovered_damage_share": NAN if unc_damage is None else unc_damage}

    def _descriptive_arrays(self, where: str, z: dict, kn_both: np.ndarray, stage_names: list[str], Hq: int,
                            n_draws: int | None) -> dict:
        """What the descriptive table "Block und Nachbarn" (:meth:`_block_neighbor_table`) needs
        of one seed of the budget arm besides the per-head attention KL of :meth:`_neighbors`:

            kn_intact      next-token KL of the intact arm (primary definition, scope both), mean
                           over the documents
            kn_block [6]   the same with the dense blocks replaced, stages ``STAGES[1:]``, minus
                           ``kn_intact``
            kn_draws       ``[n_draws_logits, 6]``: per neighbour draw among the first
                           ``n_draws_logits`` the mean over the documents of ``nb_kl_next_doc``
                           minus ``kn_intact`` where the draw is fully matched
                           (``nb_fully_matched``: every dense block has its set; in another draw
                           some dense block keeps its place, so the next-token KL of the layer is
                           no counterpart of the dense blocks'), NaN for every other draw; None
                           without the arrays in the planned form (``kn_reason`` says why)
            valid          ``[n_draws, Hq]`` bool, ``nb_valid_head``: the query heads of each draw
                           that are covered and read at least one dense block (decompose
                           ``_head_coverage``); a draw without such a head enters no spread of the
                           table (W3e B.2).  None without the array in that form (``n_draws``
                           None: without the neighbour draws)
            r2             the distance R² as read: ``names`` (the logit blocks, ``block_names``),
                           ``block`` ``[n_block, Hq]`` (``blk_r2_dist``) and ``draws``
                           ``[n_r2, n_block, Hq]`` (``nb_blk_r2_dist`` of the first ``n_r2 <=
                           n_draws`` draws, NaN for a head not valid in the draw), float64; None
                           without the arrays in the planned form (``r2_reason``).
                           :func:`_r2_same_heads` takes the means over the same heads

        ``kn_both``: ``kl_next_doc`` of the primary definition in scope both, ``[n_stage, D]``,
        its stages named by ``stage_names``.  ``n_draws``: the neighbour draws of
        :meth:`_neighbors` (None without them).  Missing or misshapen arrays are named once."""
        D, need = self.D, list(STAGES[1:])
        kn64 = kn_both.astype(np.float64)
        intact = float(kn64[stage_names.index("intact")].mean())
        out: dict[str, Any] = {"kn_intact": intact,
                               "kn_block": np.array([float(kn64[stage_names.index(s)].mean()) - intact for s in need]),
                               "kn_draws": None, "kn_reason": None, "valid": None, "r2": None, "r2_reason": None}
        # nb_valid_head has its own problem: without it only the part KA and the number of uncovered draws are
        # unknown (review of wave 3e, B-3)
        missing = [k for k in DESCRIPTIVE_ARRAYS if k not in z and k != "nb_valid_head"]
        if missing:
            self.problem(f"{where}: der Zerlegung fehlen die Felder {', '.join(missing)}; Block und Nachbarn sind dort "
                         "nicht beschrieben (bleiben unbekannt).")
        valid = z.get("nb_valid_head")
        if valid is None:
            self.problem(f"{where}: der Zerlegung fehlt das Feld nb_valid_head; {NB_VALID_UNKNOWN}.")
        elif n_draws is not None:
            if valid.dtype != np.bool_ or valid.shape != (n_draws, Hq):
                self.problem(f"{where}: nb_valid_head der Zerlegung hat nicht die geplante Form [{n_draws}, {Hq}] "
                             f"(bool); {NB_VALID_UNKNOWN}.")
            else:
                out["valid"] = valid.copy()
        nb_next, matched, names = z.get("nb_kl_next_doc"), z.get("nb_fully_matched"), z.get("nb_stage_names")
        if nb_next is None or matched is None or names is None or n_draws is None:
            out["kn_reason"] = "Felder der Nachbarziehungen für die Next-Token-KL fehlen"
        else:
            names = [str(x) for x in names]
            n_logit = nb_next.shape[0] if nb_next.ndim == 3 else -1
            if (nb_next.ndim != 3 or nb_next.shape[1:] != (len(names), D) or not 0 <= n_logit <= n_draws
                    or any(st not in names for st in need) or matched.dtype != np.bool_ or matched.shape != (n_draws,)):
                out["kn_reason"] = "Felder der Nachbarziehungen für die Next-Token-KL nicht in der geplanten Form"
                self.problem(f"{where}: nb_kl_next_doc und nb_fully_matched der Zerlegung haben nicht die geplante "
                             "Form; die Next-Token-KL der Nachbarn bleibt unbekannt.")
            else:
                draws = np.stack([nb_next[:, names.index(st)].astype(np.float64).mean(axis=1) for st in need],
                                 axis=1) - intact                                    # [n_logit, 6]
                draws[~matched[:n_logit]] = NAN
                out["kn_draws"] = draws
        blk, nb_blk, block_names = z.get("blk_r2_dist"), z.get("nb_blk_r2_dist"), z.get("block_names")
        if blk is None or nb_blk is None or block_names is None:
            out["r2_reason"] = "Felder des Abstands-R² fehlen"
        else:
            block_names = [str(x) for x in block_names]
            n_b = len(block_names)
            if (blk.shape != (n_b, Hq) or nb_blk.ndim != 3 or nb_blk.shape[1:] != (n_b, Hq)
                    or (n_draws is not None and nb_blk.shape[0] > n_draws)):
                out["r2_reason"] = "Felder des Abstands-R² nicht in der geplanten Form"
                self.problem(f"{where}: blk_r2_dist und nb_blk_r2_dist der Zerlegung haben nicht die geplante Form; das "
                             "Abstands-R² von Block und Nachbarn bleibt unbekannt.")
            else:
                out["r2"] = {"names": block_names, "block": blk.astype(np.float64), "draws": nb_blk.astype(np.float64)}
        return out

    def _damage_terciles(self, z: dict) -> dict:
        """Exploratory: the per-token damage of removing the primary block (scope both, stage
        none minus intact) of the budget arm, mean per tercile of the query tokens."""
        out = {}
        for key, lab in self.labels.items():
            out[key] = {}
            for m in MEASURES:
                none, intact = z.get(f"{KL_KEY[m]}_tok_none"), z.get(f"{KL_KEY[m]}_tok_intact")
                if none is None or intact is None or none.shape != lab.shape or intact.shape != lab.shape:
                    continue
                out[key][m] = by_label(none.astype(np.float64) - intact.astype(np.float64), lab)
        return out

    def _block_share_terciles(self, arrays: dict) -> dict:
        """Exploratory: the dense block's share of the centred logit of the stored strong links of
        the budget arm per tercile of the query token, sum of (dd + ds + sd) over sum of the
        totals (guarded as the evaluation's block shares)."""
        doc, t = arrays["link_doc"].astype(np.int64), arrays["link_t"].astype(np.int64)
        total = arrays["link_total"].astype(np.float64)
        block = sum(arrays[k].astype(np.float64) for k in ("link_dd", "link_ds", "link_sd"))
        out = {}
        for key, lab in self.labels.items():
            if doc.size and (doc.max() >= lab.shape[0] or t.max() >= lab.shape[1] or doc.min() < 0 or t.min() < 0):
                continue
            link_lab = lab[doc, t]
            out[key] = [guarded_ratio(block[link_lab == k], total[link_lab == k]) for k in range(3)]
        return out

    def _links(self, run: _Run, arrays: dict) -> None:
        """Per-link values of a link arm; the identity is compared with the first link arm of the
        same seed."""
        ident = tuple(arrays[k] for k in LINK_ID)
        ref = self.link_ref.get(run.seed)
        if ref is None:
            self.link_ref[run.seed] = (run.arm, ident)
            self.link_doc[run.seed] = ident[0].astype(np.float64)
        elif any(a.shape != b.shape or not np.array_equal(a, b) for a, b in zip(ident, ref[1])):
            self.link_mismatch.append(f"Seed {run.seed}: {run.arm} gegen {ref[0]}")
        total = arrays["link_total"].astype(np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            canc = np.where(total == 0, NAN, arrays["link_abs"].astype(np.float64) / np.abs(total))
        n80 = arrays["link_n80"].astype(np.float64)
        n80[arrays["link_n80"] < 0] = NAN
        run.links = {"cancellation": canc, "n80": n80}

    # ------------------------------------------------------------------ the arms
    def read_all_runs(self) -> None:
        for spec in self.cfg.arms:
            for seed in self.arm_seeds(spec.name):
                run = self.read_run(int(seed), spec.name)
                if run is not None:
                    self.runs[(spec.name, int(seed))] = run
                    if run.relu is not None:
                        self.dc_den[(spec.name, int(seed))] = run.relu["dc_den"]

    def complete(self, arm: str) -> list[_Run] | None:
        """The runs of an arm for all its planned seeds within this collection (config order);
        None if one of them is missing, or if the arm is planned for none of these seeds (an arm
        of a seed subset that the configuration plans only for other seeds is not planned here)."""
        seeds = self.arm_seeds(arm)
        runs = [self.runs.get((arm, int(s))) for s in seeds]
        return None if not seeds or any(r is None for r in runs) else runs

    def links_agree(self) -> None:
        """The strong links per document and head agree for every ReLU run and with the
        baselines (they are a property of the native model); a disagreement fails the data
        check."""
        arrays = [(f"{a}, Seed {s}", run.relu["n_links_doc_head"]) for (a, s), run in self.runs.items()
                  if run.relu is not None]
        if self.base_links is not None:
            arrays.insert(0, ("baselines", self.base_links))
        if not arrays:
            return
        ref_name, ref = arrays[0]
        differ = [name for name, a in arrays[1:] if a.shape != ref.shape or not np.array_equal(a, ref)]
        if differ:
            self.data_fails(f"die starken Links je Dokument und Head sind nicht überall dieselben "
                            f"({', '.join(differ[:5])}{' …' if len(differ) > 5 else ''} gegen {ref_name}).")

    def bundle_arms(self) -> dict:
        out = {}
        for spec in self.cfg.arms:
            runs = self.complete(spec.name)
            if runs is None:
                continue
            readings = [rd for rd in runs[0].readings if all(rd in r.readings for r in runs)]
            out[spec.name] = {
                "seeds": [r.seed for r in runs],
                "kl": {rd: {m: np.stack([r.readings[rd][m] for r in runs]) for m in MEASURES} for rd in readings},
                "objective": np.array([NAN if number(r.meta.get("heldout_loss")) is None
                                       else number(r.meta.get("heldout_loss")) for r in runs]),
            }
        return out

    def bundle_blocks(self) -> dict:
        """The blocks of every budget-role arm with a usable run for each planned seed (module
        docstring); ``dc_den`` ``[S, 2, D]`` per run and side (NaN for a run whose strong links
        are not those of baselines.json)."""
        out: dict[str, dict] = {}
        for arm in self.budget_roles:
            runs = self.complete(arm)
            if runs is None:
                continue
            out[arm] = {}
            for d in definitions_of(self.cfg):
                name = d["name"]
                if any(name not in r.dec["blocks"] for r in runs):
                    self.problem(f"{arm}: der Block der Definition {name} fehlt in mindestens einem Seed; er fehlt im "
                                 "Bündel.")
                    continue
                parts = [r.dec["blocks"][name] for r in runs]
                den = np.stack([self.dc_den[(arm, r.seed)] for r in runs]).astype(np.float64)
                assert den.shape == (len(runs), len(SIDES), self.D), den.shape
                out[arm][name] = {
                    "n_dense": np.stack([b["n_dense"] for b in parts]),
                    "dc_num": np.stack([b["dc_num"] for b in parts]),
                    "dc_den": den,
                    "kl_stage": {m: np.stack([b["kl_stage"][m] for b in parts]) for m in MEASURES},
                }
        return out

    def bundle_neighbors(self) -> dict | None:
        """The neighbour control of the budget arm (module docstring), None (and a problem) where a
        seed lacks it or the seeds disagree in the number of draws.  ``links_differ`` [S] marks
        the seeds whose run has strong links that are not those of baselines.json
        (``links_unusable``, named by :meth:`links_of_run`); their link-based arrays
        (``ka_damage``, ``ka_damage_head``, ``uncovered_share``, ``uncovered_damage_share``) are
        NaN, ``covered`` and ``ka_dense_head`` stay; every other seed's values are those read."""
        budget = self.cfg.design.budget
        runs = self.complete(budget) if budget else None
        if runs is None:
            return None
        parts = [r.dec["neighbors"] for r in runs]
        if any(p is None for p in parts):
            self.problem(f"{budget}: die Nachbarkontrolle fehlt in mindestens einem Seed; sie fehlt im Bündel.")
            return None
        n_draws = {p["ka_damage"].shape[0] for p in parts}
        if len(n_draws) != 1:
            self.problem(f"{budget}: die Seeds haben verschieden viele Nachbarziehungen {sorted(n_draws)}; die "
                         "Nachbarkontrolle fehlt im Bündel.")
            return None
        if n_draws != {int(self.cfg.eval.neighbor_sets)}:
            self.problem(f"{budget}: {n_draws.pop()} Nachbarziehungen je Seed statt der geplanten "
                         f"{self.cfg.eval.neighbor_sets}.")
        out = {"ka_damage": np.stack([p["ka_damage"] for p in parts]),
               "uncovered_share": np.array([p["uncovered_share"] for p in parts], dtype=np.float64),
               "uncovered_damage_share": np.array([p["uncovered_damage_share"] for p in parts], dtype=np.float64)}
        # the per-head arrays enter only when every seed has them (the rule code names their absence)
        for key in ("ka_damage_head", "covered", "ka_dense_head"):
            if all(p[key] is not None for p in parts) and len({p[key].shape for p in parts}) == 1:
                out[key] = np.stack([p[key] for p in parts])
        # the neighbour sets of a seed were drawn to match the credit of its strong links: with links
        # that are not those of baselines.json its neighbour control is not used (endpoints reads NaN as
        # unknown and links_differ as the reason)
        differ = np.array([(budget, r.seed) in self.links_unusable for r in runs], dtype=bool)
        for key in ("ka_damage", "ka_damage_head", "uncovered_share", "uncovered_damage_share"):
            if key in out:
                out[key][differ] = NAN
        out["links_differ"] = differ
        return out

    def bundle_links(self) -> dict:
        if self.link_mismatch:
            self.problem("Die starken Links der Arme stimmen innerhalb eines Seeds nicht überein ("
                         + "; ".join(self.link_mismatch) + "); E5 hat keine Links.")
            return {}
        out: dict[str, dict] = {}
        for arm in self.link_arms:
            runs = self.complete(arm)
            if runs is None:
                continue
            # a run whose strong links are not those of baselines.json gives no link records
            got = {r.seed: {"doc": self.link_doc[r.seed], **r.links} for r in runs if r.links is not None}
            if got:
                out[arm] = got
        return out

    # ------------------------------------------------------------------ subspace
    def subspace(self) -> tuple[dict | None, list[dict]]:
        """The F sums of the comparison stage (module docstring) and all its records for the
        tables.

        A record is used when its kind is known and its arms are the design's for its kind and
        rank; each of its two sides (arm, seed) is planned by the config (:meth:`_compared_run`),
        is a usable run here, and the comparison stage recorded the files it read for it
        (``inputs``: weights, decomposition NPZ), all of them the files of that run
        (``weights_sha256`` of its evaluation, ``npz_sha256`` of its decomposition); it compares
        two different seeds (``block_vs_path``: one seed, ``seed_a == seed_b``); it carries a draw
        number exactly when it is a neighbour draw; and no other record that passes these checks
        has its key (kind, rank, pair or seed, draw).  The neighbour draws of a pair with a seed
        whose budget-arm run has strong links that are not those of baselines.json
        (``links_unusable``) are not used: the pair keeps one entry per draw, each None, and its
        records enter the table as not used (:data:`NB_LINKS_REASON`; the problem is the one of
        :meth:`links_of_run`).  Every record enters the table with ``used`` and ``reason``
        (German; None when used); the other reasons are also named under problems."""
        p, seeds = self.paths, [int(s) for s in self.cfg.seeds]
        if not p.compare_json.exists() or not p.compare_npz.exists():
            self.problem(f"{self.rel(p.compare_json)} oder {self.rel(p.compare_npz)} fehlt: kein Vergleich der "
                         "Funktion über Seeds (F).")
            return None, []
        cj = self.read_json(p.compare_json)
        got = self.read_npz(p.compare_npz, ("f_sums",), ("f_sums_head",))
        if cj is None or got is None:
            return None, []
        f_sums, zsha = got[0]["f_sums"], got[1]
        f_head = got[0].get("f_sums_head")
        records = cj.get("f_comparisons")
        if cj.get("compare_npz_sha256") != zsha:
            self.problem(f"{self.rel(p.compare_npz)} ist nicht die Datei, mit der {self.rel(p.compare_json)} "
                         "geschrieben wurde (compare_npz_sha256); kein F.")
            return None, []
        if not isinstance(records, list) or f_sums.ndim != 4 or f_sums.shape[:3] != (len(records), 3, 2):
            self.problem(f"{self.rel(p.compare_json)}: f_comparisons und f_sums passen nicht zusammen; kein F.")
            return None, []
        if f_head is not None and (f_head.ndim != 4 or f_head.shape[:3] != (len(records), 3, f_sums.shape[3])):
            self.problem(f"{self.rel(p.compare_npz)}: f_sums_head hat nicht die Form [{len(records)}, 3, "
                         f"{f_sums.shape[3]}, Hq]; die Werte der Nachbarziehungen (F über die abgedeckten Heads) "
                         "sind unbekannt.")
            f_head = None
        elif f_head is None and any(isinstance(r, dict) and r.get("kind") == "neighbors" for r in records):
            self.problem(f"{self.rel(p.compare_npz)}: f_sums_head fehlt; die Werte der Nachbarziehungen (F über die "
                         "abgedeckten Heads) sind unbekannt.")
        recorded: dict[tuple, list[tuple]] = {}            # (arm, seed) -> [(file, sha256)] read by the stage
        for item in cj.get("inputs") if isinstance(cj.get("inputs"), list) else []:
            if isinstance(item, dict) and isinstance(item.get("arm"), str) and whole(item.get("seed")):
                recorded.setdefault((item["arm"], item["seed"]), []).append((item.get("file"), item.get("sha256")))
        d = self.design or {}
        path_arm = d.get("path", {})
        order = {s: i for i, s in enumerate(seeds)}
        expected = {"block": lambda r: (d.get("budget"),) * 2, "block_full": lambda r: (d.get("budget"),) * 2,
                    "neighbors": lambda r: (d.get("budget"),) * 2, "path": lambda r: (path_arm.get(r),) * 2,
                    "path_full": lambda r: (path_arm.get(r),) * 2,
                    "block_vs_path": lambda r: (d.get("budget"), path_arm.get(r))}
        sides: dict[str, set] = {}                         # side problem -> {(arm, seed)}
        table: list[dict] = []
        found: dict[tuple, list[tuple]] = {}               # key -> [(record number, where, sums)]
        swapped: dict[int, bool] = {}                      # record number -> pair held the other way round
        for i, rec in enumerate(records):
            rec = rec if isinstance(rec, dict) else {}
            entry = {k: rec.get(k) for k in ("kind", "rank", "draw", "arm_a", "seed_a", "arm_b", "seed_b",
                                             "f", "f_early", "f_late", "covered_heads")}
            table.append(entry)
            kind, rank, draw = entry["kind"], entry["rank"], entry["draw"]
            sa, sb, aa, ab = entry["seed_a"], entry["seed_b"], entry["arm_a"], entry["arm_b"]
            reason = None
            if not (isinstance(kind, str) and kind in expected and (rank is None or whole(rank))
                    and None not in expected[kind](rank) and (aa, ab) == expected[kind](rank)):
                reason = "Art, Rang oder Arme nicht die des Designs"
            elif not (whole(sa) and whole(sb)):
                reason = "Seeds keine ganzen Zahlen"
            else:
                for side in ((aa, sa), (ab, sb)):
                    why = self._compared_run(*side, recorded.get(side))
                    if why is not None:
                        sides.setdefault(why, set()).add(side)
                        reason = reason or why
            if reason is None:
                if kind == "neighbors" and not (whole(draw) and draw >= 0):
                    reason = "Nachbarziehung ohne Nummer"
                elif kind != "neighbors" and draw is not None:
                    reason = "Nummer einer Ziehung bei einem Vergleich ohne Ziehungen"
                elif kind == "block_vs_path" and sa != sb:
                    reason = "zwei Seeds in einem Vergleich innerhalb eines Seeds"
                elif kind != "block_vs_path" and sa == sb:
                    reason = "ein Seed mit sich selbst verglichen"
            if reason is not None:
                entry.update(used=False, reason=reason)
                if reason not in SIDE_REASONS.values():
                    self.problem(f"Vergleich F Nr. {i} ({kind}, Rang {rank}, Arme {aa}/{ab}, Seeds {sa}/{sb}): "
                                 f"{reason}; nicht verwendet.")
                continue
            xy, xx, yy = (f_sums[i, j].astype(np.float64).sum(axis=0) for j in range(3))
            if kind == "block_vs_path":
                key: tuple = (kind, rank, sa, None)
                where, sums = sa, {"xy": xy, "xx": xx, "yy": yy}
            else:
                first, second = (sa, sb) if order[sa] < order[sb] else (sb, sa)
                where = f"{first}-{second}"
                sums = {"xy": xy, "xx": xx, "yy": yy} if first == sa else {"xy": xy, "xx": yy, "yy": xx}
                key = (kind, rank, where, draw)
                swapped[i] = first != sa
            found.setdefault(key, []).append((i, where, sums))
        for why, runs in sides.items():
            if why == SIDE_REASONS["subset"]:
                continue
            names = ", ".join(f"{a}/Seed {s}" for a, s in sorted(runs, key=str))
            self.problem(SIDE_PROBLEMS[why].format(names=names))
        sub: dict[str, dict] = {"block": {}, "block_full": {}, "neighbors": {}, "path": {}, "path_full": {},
                                "block_vs_path": {}}
        nb_draws: dict[str, dict[int, int]] = {}           # pair -> {draw: record number}
        block_record: dict[str, int] = {}                  # pair -> record number of the block F
        for (kind, rank, _, draw), hits in found.items():
            if len(hits) > 1:
                numbers_ = ", ".join(str(i) for i, _, _ in hits)
                self.problem(f"Vergleich F: ({kind}, Rang {rank}, {hits[0][1]}, Ziehung {draw}) kommt {len(hits)}-mal "
                             f"vor (Nr. {numbers_}); alle fehlen.")
                for i, _, _ in hits:
                    table[i].update(used=False, reason="kommt mehrfach vor")
                continue
            i, where, sums = hits[0]
            table[i].update(used=True, reason=None)
            if kind in ("block", "block_full"):
                sub[kind][where] = sums
                if kind == "block":
                    block_record[where] = i
            elif kind == "neighbors":
                nb_draws.setdefault(where, {})[draw] = i
            else:
                sub[kind].setdefault(int(rank), {})[where] = sums
        # the neighbour sets of a budget-arm seed were drawn to match the credit of its strong links: with
        # links that are not those of baselines.json every neighbour value of F with that seed is unknown
        not_used = {s for a, s in self.links_unusable if a == d.get("budget")}
        for pair, draws in nb_draws.items():
            if sorted(draws) != list(range(len(draws))):
                self.problem(f"Vergleich F der Nachbarn, Paar {pair}: die Ziehungen {sorted(draws)} sind nicht die "
                             "ersten in Folge.")
            if any(table[i]["seed_a"] in not_used or table[i]["seed_b"] in not_used for i in draws.values()):
                for i in draws.values():
                    table[i].update(used=False, reason=NB_LINKS_REASON)
                sub["neighbors"][pair] = [None] * len(draws)
                continue
            sub["neighbors"][pair] = [self._neighbor_value(records, f_head, swapped, draws[k], block_record.get(pair))
                                      for k in sorted(draws)]
        self.entered(p.compare_json, cj)
        self.gpu_seen("comparison", p.compare_json, cj)
        return sub, table

    def _neighbor_value(self, records: list, f_head: np.ndarray | None, swapped: dict[int, bool], i: int,
                        i_block: int | None) -> dict | None:
        """One neighbour draw of F (record ``i``): ``{"nb": sums, "block": sums}``, the per-document
        sums ``xy, xx, yy`` of ``f_head`` over the query heads the record lists as covered
        (``covered_heads``), for the record and for the block record ``i_block`` of the same
        pair, each with ``xx`` and ``yy`` exchanged where its record holds the pair the other way
        round.  None if the block record is missing, without ``f_sums_head`` (named once by
        :meth:`subspace`), or (and a problem) without a valid ``covered_heads`` (distinct query
        heads in ascending order)."""
        rec = records[i]
        where = f"Vergleich F Nr. {i} (Nachbarn, Ziehung {rec.get('draw')}, Seeds {rec.get('seed_a')}/{rec.get('seed_b')})"
        heads = rec.get("covered_heads")
        if f_head is None:
            return None
        Hq = f_head.shape[3]
        if not (isinstance(heads, list) and all(whole(h) and 0 <= h < Hq for h in heads)
                and heads == sorted(set(heads))):
            self.problem(f"{where}: die Ziehung nennt keine gültigen abgedeckten Heads (covered_heads = {heads!r}); "
                         "ihr Wert ist unbekannt.")
            return None
        if i_block is None:
            return None

        def sums(k: int) -> dict:
            xy, xx, yy = (f_head[k, j][:, heads].astype(np.float64).sum(axis=-1) for j in range(3))
            return {"xy": xy, "xx": yy, "yy": xx} if swapped[k] else {"xy": xy, "xx": xx, "yy": yy}
        return {"nb": sums(i), "block": sums(i_block)}

    def _compared_run(self, arm: Any, seed: Any, recorded: list[tuple] | None) -> str | None:
        """Why the side (arm, seed) of an F record cannot be used (a value of
        :data:`SIDE_REASONS`), or None: the config plans ``seed`` for ``arm``, the run is usable
        here, and the comparison stage recorded the files it read for it, each the file of this
        run (``weights``: the evaluation's ``weights_sha256``; ``decompose_npz``: the
        decomposition's ``npz_sha256``; any other file cannot be matched)."""
        if arm not in {a.name for a in self.cfg.arms} or not whole(seed) or not self.cfg.planned(seed, arm):
            return SIDE_REASONS["unplanned"]
        if int(seed) not in self.seeds:
            return SIDE_REASONS["subset"]
        run = self.runs.get((arm, seed))
        if run is None:
            return SIDE_REASONS["unusable"]
        if not recorded:
            return SIDE_REASONS["unrecorded"]
        have = {"weights": run.ev.get("weights_sha256"), "decompose_npz": (run.dec or {}).get("npz_sha256")}
        if any(have.get(f) is None or have.get(f) != sha for f, sha in recorded):
            return SIDE_REASONS["stale"]
        return None

    # ------------------------------------------------------------------ the measuring chain
    def chain(self, arms: dict) -> dict:
        """Raw numbers of the measuring chain (``endpoints.chain_states``) for the arms that
        entered the bundle:

        adapter_rel_err     max(``rel_err_attn_out``, ``rel_err_hook``) of ``selfcheck.json``;
        adapter_kl          its ``kl_native_vs_rehooked``; ``rel_err_logits``,
                            ``rel_err_logits_noise``, ``kl_noise`` reported next to them
        identity_kl         ``identity_known_answer`` of baselines.json (KN: kl_next, KA: kl_attn)
        scale               ``mean_ablation.kl_next`` and ``uniform_attention.kl_attn``
        noise_native        ``noise_floor.kl_next_mean`` and ``kl_attn_mean``
        noise_arm[a][m]     [S] ``noise_recheck.kl_*_max_abs_diff`` of the evaluation JSON
        credit_arith[a]     [S] ``credit.arith_max_rel`` (ReLU arms)
        cap[a]              arms with a per-neuron cap: ``dense_credit`` [S, 2] (credit of the
                            neurons with offset-0 rate >= ``eval.dense_primary`` as a share of the
                            strong links with positive mass on the side, :meth:`_relu_numbers`;
                            NaN for a run whose strong links are not the baselines') and
                            ``frac_over`` [S, 2]
                            (meta.json ``heldout_rates[side].frac_over_cap``)
        budget[a]           arms with a budget from an arm of this config:
                            ``active_ratio_stream`` [S, 2] = meta ``rate_mean * n_neurons`` (the
                            sum of the held-out stream rates, as ``pilot`` computes it) of the arm
                            over that of its source, ``head_ratio_max`` [S, 2] = max over heads of
                            meta ``rate_head`` over ``budget[side].target``, ``active_ratio_eval``
                            [S, 2] = summed offset-0 rates of the evaluation, arm over source; all
                            three with :func:`ratio` (x / 0 = inf for x > 0, 0 / 0 = 0).  A ratio
                            of +inf (a head firing over a budget of 0, a side of the source
                            without active neuron where the arm has some) breaks the parity and is
                            named as a problem (:meth:`parity`)
        calibration         see :meth:`calibration_for_chain`
        data_ok             set by :func:`collect` after everything has been read"""
        ch: dict[str, Any] = {}
        sc = self.read_json(self.paths.selfcheck_json)
        if sc is None:
            self.problem(f"{self.rel(self.paths.selfcheck_json)} fehlt: die Prüfung des Adapters fehlt.")
        else:
            self.selfcheck_stamp(sc)
            a, b, kl = (finite(sc.get(k)) for k in ("rel_err_attn_out", "rel_err_hook", "kl_native_vs_rehooked"))
            if a is None or b is None or kl is None:
                self.problem(f"{self.rel(self.paths.selfcheck_json)}: die Zahlen der Adapterprüfung sind unvollständig.")
            if a is not None and b is not None:
                ch["adapter_rel_err"] = max(a, b)
            if kl is not None:
                ch["adapter_kl"] = kl
            for k in ("rel_err_logits", "rel_err_logits_noise", "kl_noise"):
                if number(sc.get(k)) is not None:
                    ch[k] = number(sc.get(k))
        bj = self.baselines
        if bj is not None:
            def get(*path):
                x = bj
                for k in path:
                    x = x.get(k) if isinstance(x, dict) else None
                return finite(x)

            ident = {"KN": get("identity_known_answer", "kl_next"), "KA": get("identity_known_answer", "kl_attn")}
            scale = {"KN_mean_ablation": get("mean_ablation", "kl_next"), "KA_uniform": get("uniform_attention", "kl_attn")}
            noise = {"KN": get("noise_floor", "kl_next_mean"), "KA": get("noise_floor", "kl_attn_mean")}
            for key, value in (("identity_kl", ident), ("scale", scale), ("noise_native", noise)):
                if all(v is not None for v in value.values()):
                    ch[key] = value
                else:
                    self.problem(f"baselines.json: {key} ist unvollständig oder nicht endlich.")
        ch["noise_arm"], ch["credit_arith"], ch["cap"], ch["budget"] = {}, {}, {}, {}
        for name, info in arms.items():
            runs = [self.runs[(name, s)] for s in info["seeds"]]
            spec = self.cfg.arm(name)
            ch["noise_arm"][name] = {m: np.array([_value(r.ev, "noise_recheck", f"{KL_KEY[m]}_max_abs_diff")
                                                  for r in runs]) for m in MEASURES}
            if spec.activation != "relu":
                continue
            ch["credit_arith"][name] = np.array([_value(r.ev, "credit", "arith_max_rel") for r in runs])
            if spec.rate_cap is not None:
                ch["cap"][name] = {
                    "dense_credit": np.array([[r.relu["dense_credit"][s] for s in SIDES] for r in runs]),
                    "frac_over": np.array([[self._heldout(r, s, "frac_over_cap") for s in SIDES] for r in runs]),
                }
            if spec.budget_from is not None:
                parity = self.parity(name, runs)
                if parity is not None:
                    ch["budget"][name] = parity
        for key in ("noise_arm", "credit_arith"):
            for name, value in ch[key].items():
                vals = np.concatenate([np.ravel(v) for v in (value.values() if isinstance(value, dict) else [value])])
                if not np.isfinite(vals).all():
                    self.problem(f"{name}: {key} ist nicht in jedem Seed bekannt.")
        cal = self.calibration_for_chain()
        if cal is not None:
            ch["calibration"] = cal
        return ch

    def selfcheck_stamp(self, sc: dict) -> None:
        """``selfcheck.json`` is one of the stamped files of the data check: it enters the stamps
        (:meth:`entered`), and it fails the data check, with the reason, without the stamp of
        the session (``experiment``, ``config_sha256``, ``pool_sha256``: session.SELFCHECK_STAMP
        without ``pool_fingerprint``, which a pool without fingerprint does not record) or with
        another experiment or configuration than the one read.  Another token pool than the
        other files' is named by :meth:`data_ok`."""
        path = self.paths.selfcheck_json
        rel = self.rel(path)
        self.entered(path, sc)
        missing = [k for k in ("experiment", "config_sha256", "pool_sha256") if k not in sc]
        if missing:
            self.data_fails(f"{rel} trägt den Stempel der Sitzung nicht (es fehlen {', '.join(missing)}); die "
                            "Prüfung des Adapters ist keiner Sitzung dieser Konfiguration zuzuordnen.")
            return
        other = [k for k, want in (("experiment", self.cfg.name), ("config_sha256", self.sha)) if sc.get(k) != want]
        if other:
            self.data_fails(f"{rel} trägt den Stempel einer anderen Sitzung ({', '.join(other)} anders); die Prüfung "
                            "des Adapters gehört nicht zu dieser Konfiguration.")

    @staticmethod
    def _heldout(run: _Run, side: str, key: str) -> float:
        v = number(((run.meta.get("heldout_rates") or {}).get(side) or {}).get(key))
        return NAN if v is None else v

    def parity(self, name: str, runs: list[_Run]) -> dict | None:
        """The budget parity numbers of a budget arm (see :meth:`chain`); None (and a problem)
        if its source is not an arm of this config or a source run is missing.  A ratio of +inf
        is named: a head that fires over a budget of 0, and per number of active neurons (held-out
        stream, evaluation documents) the seeds and sides on which the source has no active
        neuron while the arm has some."""
        source = self.cfg.arm(name).budget_from
        if ":" in source:
            self.problem(f"{name}: die Budgetquelle {source} liegt in einem anderen Experiment; die Budget-Parität "
                         "ist hier nicht berechnet.")
            return None
        src = [self.runs.get((source, r.seed)) for r in runs]
        if any(s is None for s in src):
            self.problem(f"{name}: der Lauf der Budgetquelle {source} fehlt in mindestens einem Seed; keine "
                         "Budget-Parität.")
            return None
        stream, head, evald = [], [], []
        for r, s in zip(runs, src):
            row_s, row_h, row_e = [], [], []
            for side in SIDES:
                active = self._heldout(r, side, "rate_mean") * self._heldout(r, side, "n_neurons")
                row_s.append(ratio(active, self._heldout(s, side, "rate_mean") * self._heldout(s, side, "n_neurons")))
                heads = numbers(((r.meta.get("heldout_rates") or {}).get(side) or {}).get("rate_head"))
                target = numbers((((r.meta.get("budget") or {}).get(side)) or {}).get("target"))
                if heads is None or target is None or heads.shape != target.shape or heads.size == 0:
                    row_h.append(NAN)
                else:
                    # a head over a budget of 0 (inf) breaks the parity whatever the others are; any
                    # other unknown head leaves the largest ratio unknown
                    per_head = [ratio(float(h), float(t)) for h, t in zip(heads, target)]
                    row_h.append(math.inf if math.inf in per_head else NAN if any(map(math.isnan, per_head))
                                 else max(per_head))
                row_e.append(ratio(r.relu["rate_sum_eval"][side], s.relu["rate_sum_eval"][side]))
            stream.append(row_s)
            head.append(row_h)
            evald.append(row_e)
        out = {"active_ratio_stream": np.array(stream), "head_ratio_max": np.array(head),
               "active_ratio_eval": np.array(evald)}
        if np.isinf(out["head_ratio_max"]).any():
            self.problem(f"{name}: ein Head feuert, obwohl sein Budget 0 ist (Verhältnis unendlich); die "
                         "Budget-Parität hält nicht.")
        for key, where in (("active_ratio_stream", "auf dem zurückgehaltenen Strom"),
                           ("active_ratio_eval", "auf den Auswertungsdokumenten")):
            silent = [f"Seed {r.seed}, Seite {side}" for i, r in enumerate(runs) for j, side in enumerate(SIDES)
                      if math.isinf(out[key][i, j])]
            if silent:
                self.problem(f"{name}: die Budgetquelle {source} hat {where} keine aktiven Neuronen, {name} schon "
                             f"({'; '.join(silent)}; Verhältnis unendlich); die Budget-Parität hält nicht.")
        return out

    def calibration_for_chain(self) -> dict | None:
        """``chain["calibration"]`` of an experiment with ``design.calibration``: ``passed`` and
        ``outside_factor3`` of that experiment's ``report/calibration.json`` when the main grid
        started with this report (:meth:`calibration_pin`: every run records its fingerprint),
        ``passed`` is a yes or no and ``outside_factor3`` a yes or no -- or None in a calibration
        that has failed (``passed`` False) and of which it is unknown whether a value lies outside
        a factor 3: it failed before any value was checked (``gates.failed_calibration``), or a
        value of its run is missing and no known one lies outside (``gates.calibration_check``,
        W3e B.3); ``endpoints`` names that caveat as not checkable (section 7) next to the failed
        check.  None otherwise (the check is then missing)."""
        got = self.main_calibration()
        if got is None:
            return None
        pinned = self.calibration_pin()["agrees"]
        passed, outside = got.get("passed"), got.get("outside_factor3")
        if not pinned or not isinstance(passed, bool) or not (
                isinstance(outside, bool) or (passed is False and outside is None)):
            return None
        return {"passed": passed, "outside_factor3": outside}

    def calibration_pin(self) -> dict | None:
        """Whether the main grid started with the calibration that is there now
        (docs/praeregistrierung.md, section 10: "Für die Messkette zählt der letzte
        Kalibrierungslauf, dessen Bericht vor dem ersten Trainingsschritt des Hauptrasters
        vorliegt; sein Fingerabdruck steht in jeder meta.json des Hauptrasters"; ``pins``).  For
        an experiment with ``design.calibration`` (None otherwise):

            current   ``pins.calibration_fingerprint`` of the calibration report read by
                      :meth:`main_calibration` (the same bytes, read once), None without a
                      usable report
            runs      {arm: {seed: the ``calibration_sha256`` its meta.json records, None
                      where it records none}} for every run of this collection that is usable
                      or whose meta.json records that it did not run (``diverged``,
                      ``not_trained``: the training writes the pin into these as well); a run
                      unusable for another reason is left out (its files do not belong
                      together, named under problems)
            agrees    True iff there is a current fingerprint and every one of these runs
                      records it (a run without the key -- trained before the pin, or without
                      a calibration -- does not agree); None without a usable report (its
                      absence is named by :meth:`main_calibration`)

        A disagreement is named once under problems, and the chain has no calibration
        (:meth:`calibration_for_chain`)."""
        name = self.cfg.design.calibration
        if name is None:
            return None
        if self._pin is not None:
            return self._pin
        cal = self.main_calibration()
        current = None if cal is None else pins.calibration_fingerprint(cal)
        runs: dict[str, dict[int, Any]] = {}
        for spec in self.cfg.arms:
            for seed in self.arm_seeds(spec.name):
                key = (spec.name, int(seed))
                if key in self.runs or key in self.not_run_pins:
                    recorded = (self.runs[key].meta.get("calibration_sha256") if key in self.runs
                                else self.not_run_pins[key])
                    runs.setdefault(spec.name, {})[int(seed)] = recorded if isinstance(recorded, str) else None
        agrees = None
        if current is not None:
            other: dict[str | None, dict[str, list[int]]] = {}       # fingerprint -> arm -> seeds
            for arm, by_seed in runs.items():
                for seed, recorded in by_seed.items():
                    if recorded != current:
                        other.setdefault(recorded, {}).setdefault(arm, []).append(seed)
            agrees = not other
            if other:
                n_runs = sum(len(v) for v in runs.values())
                n_other = sum(len(seeds) for by_arm in other.values() for seeds in by_arm.values())
                parts = [f"{'keinen' if fp is None else fp[:12]}: " + ", ".join(
                    f"{arm} (Seed{'s' if len(seeds) > 1 else ''} {', '.join(map(str, seeds))})"
                    for arm, seeds in by_arm.items())
                    for fp, by_arm in sorted(other.items(), key=lambda kv: (kv[0] is not None, kv[0] or ""))]
                self.problem("Die Kalibrierung, mit der das Hauptraster gestartet ist, ist nicht die, die jetzt vorliegt "
                             f"(Fingerabdruck jetzt {current[:12]}; {n_runs - n_other} von {n_runs} Läufen halten ihn "
                             f"fest, die übrigen halten {'; '.join(parts)}): die Kalibrierung fehlt in der Messkette.")
        self._pin = {"experiment": name, "current": current, "runs": runs, "agrees": agrees}
        return self._pin

    def main_calibration(self) -> dict | None:
        """The content of ``report/calibration.json`` of the experiment ``design.calibration``
        (read once); None without that role or without a usable file (named under problems)."""
        name = self.cfg.design.calibration
        if name is None:
            return None
        if "file" not in self._calibration:
            self._calibration["file"] = self._read_calibration_file(name)
        return self._calibration["file"]

    def _read_calibration_file(self, name: str) -> dict | None:
        path = RunPaths.make(self.out_root, name).report_dir / "calibration.json"
        cal = self.read_json(path)
        if cal is None:
            self.problem(f"{self.rel(path)} fehlt: die Kalibrierung fehlt in der Messkette.")
            return None
        if cal.get("experiment") != name:
            self.problem(f"{self.rel(path)} gehört zum Experiment {cal.get('experiment')!r}, nicht zu {name}; "
                         "die Kalibrierung fehlt in der Messkette.")
            return None
        if cal.get("passed") is None:
            pending = "; ".join(str(x) for x in cal.get("pending") or []) or "ohne Angabe"
            self.problem(f"Die Kalibrierung ({name}) steht aus: {pending}.")
        return cal

    # ------------------------------------------------------------------ the data check
    def data_ok(self) -> bool | None:
        """The check "Daten" (section 6): every file whose content entered the bundle carries this
        experiment, this configuration's hash and one and the same non-empty token-pool hash
        (and pool fingerprint, where recorded), which is the pool recorded in baselines.json;
        the pool was built with the copy check (``text_separation`` recorded) by this format
        version of the data module; the strong links agree everywhere; and the decompositions
        and comparisons were computed from the files read.  False with the reasons under
        problems; None if baselines.json is missing and nothing else failed."""
        stamps = self.stamps
        other = sorted(rel for rel, st in stamps.items() if st.get("config_sha256") != self.sha)
        if other:
            self.data_fails(f"{len(other)} Ergebnisdatei(en) gehören zu einer anderen Konfiguration als der gelesenen "
                            f"(config_sha256), z. B. {other[0]}.")
        other = sorted(rel for rel, st in stamps.items() if st.get("experiment") != self.cfg.name)
        if other:
            self.data_fails(f"{len(other)} Ergebnisdatei(en) tragen ein anderes Experiment, z. B. {other[0]}.")
        pools = {json.dumps(st.get("pool_sha256"), sort_keys=True) for st in stamps.values()}
        unrecorded = sorted(rel for rel, st in stamps.items() if not st.get("pool_sha256"))
        if unrecorded:
            self.data_fails(f"der Token-Pool ist in {len(unrecorded)} Ergebnisdatei(en) nicht festgehalten "
                            f"(pool_sha256 leer), z. B. {unrecorded[0]}.")
        elif len(pools) > 1:
            self.data_fails("die Ergebnisdateien stammen aus verschiedenen Token-Pools (pool_sha256).")
        fingerprints = {json.dumps(st.get("pool_fingerprint"), sort_keys=True) for st in stamps.values()
                        if st.get("pool_fingerprint") is not None}
        if len(fingerprints) > 1:
            self.data_fails("die Ergebnisdateien nennen verschiedene Fingerabdrücke des Token-Pools.")
        bj = self.baselines
        if bj is None:
            return False if self.data_reasons else None
        pool = bj.get("pool") if isinstance(bj.get("pool"), dict) else {}
        if not pool.get("content_sha256"):
            self.data_fails("baselines.json hält die Hashes des Token-Pools nicht fest (pool.content_sha256).")
        elif not unrecorded and pools != {json.dumps(pool["content_sha256"], sort_keys=True)}:
            self.data_fails("die Ergebnisdateien nennen einen anderen Token-Pool als baselines.json.")
        if fingerprints and pool.get("fingerprint") is not None \
                and fingerprints != {json.dumps(pool["fingerprint"], sort_keys=True)}:
            self.data_fails("die Ergebnisdateien nennen einen anderen Fingerabdruck des Token-Pools als baselines.json.")
        if pool.get("text_separation") is None:
            self.data_fails("baselines.json hält nicht fest, dass der Pool mit der Kopienprüfung gebaut wurde "
                            "(pool.text_separation).")
        version = pool_format_version()
        if pool.get("format_version") != version:
            self.data_fails(f"das Format des Token-Pools ist {pool.get('format_version')!r}, nicht {version} "
                            "(data.POOL_FORMAT_VERSION).")
        return not self.data_reasons

    # ------------------------------------------------------------------ training gap
    def training_gap(self) -> dict | None:
        """``{"gap_75", "gap_end", "cap_end"}`` (docs/praeregistrierung.md, sections 4 and 7: the
        smoothed gap in the fidelity error on the training batches): the gap of the fidelity
        error on the training batches, cap arm minus budget arm (``w_pattern * loss_pattern +
        w_output * loss_output`` of the training logs, without the hinge), at the logged steps
        that both arms have; per seed the mean over the steps ``s`` with ``s / steps`` in
        ``[0.70, 0.75)`` (``gap_75``) and in ``[0.95, 1)`` (``gap_end``) (``steps`` of meta.json;
        a record's ``step`` counts from 0, its loss is measured after ``step`` updates), then the
        mean over the seeds.  ``cap_end``: the cap arm's own fidelity error on the training
        batches over the same steps as ``gap_end`` (per seed the mean over the steps of the end
        window, then the mean over the seeds), the level against which the rule measures a gap
        that still grows (``endpoints.training_gap_grows``).  None (and a problem) if, for some
        seed, a run of the two arms is unusable, its meta.json names no number of steps, or a
        log, a record or a window is missing."""
        cfg = self.cfg
        cap, budget = cfg.design.cap, cfg.design.budget
        if cap is None or budget is None:
            return None
        w_p, w_o = float(cfg.train.w_pattern), float(cfg.train.w_output)
        per_seed: dict[str, list[float]] = {k: [] for k in (*GAP_WINDOWS, "cap_end")}
        logs: dict[tuple[int, int], list[dict] | None] = {}
        for seed in [s for s in self.arm_seeds(budget) if s in self.arm_seeds(cap)]:
            fid, steps = {}, set()
            for arm in (cap, budget):
                run = self.runs.get((arm, int(seed)))
                if run is None:
                    self.problem(f"{GAP_NAME}: der Lauf {arm}, Seed {seed} ist unbrauchbar (siehe oben); "
                                 "nicht geprüft.")
                    return None
                if not whole(run.meta.get("steps")) or run.meta["steps"] < 1:
                    self.problem(f"{GAP_NAME}: meta.json von {arm}, Seed {seed} nennt keine Zahl der "
                                 f"Schritte (steps = {run.meta.get('steps')!r}); nicht geprüft.")
                    return None
                steps.add(int(run.meta["steps"]))
                phase = cfg.arm(arm).phase
                if (seed, phase) not in logs:
                    logs[(seed, phase)] = self._log(int(seed), phase)
                records = logs[(seed, phase)]
                if records is None:
                    self.problem(f"{GAP_NAME}: das Trainingsprotokoll von Seed {seed}, Phase {phase} "
                                 "fehlt; nicht geprüft.")
                    return None
                values = {}
                for rec in records:
                    if rec.get("arm") != arm or not whole(rec.get("step")):
                        continue
                    lp, lo = finite(rec.get("loss_pattern")), finite(rec.get("loss_output"))
                    if lp is not None and lo is not None:
                        values[rec["step"]] = w_p * lp + w_o * lo
                fid[arm] = values
            if len(steps) != 1:
                self.problem(f"{GAP_NAME}: {cap} und {budget} haben in Seed {seed} verschieden viele "
                             f"Schritte {sorted(steps)}; nicht geprüft.")
                return None
            total = steps.pop()
            common = sorted(set(fid[cap]) & set(fid[budget]))
            for key, (lo, hi) in GAP_WINDOWS.items():
                sel = [s for s in common if lo * total <= s < hi * total]
                if not sel:
                    self.problem(f"{GAP_NAME}: Seed {seed} hat im Fenster {lo:.0%} bis {hi:.0%} der "
                                 "Schritte keinen protokollierten Schritt beider Arme; nicht geprüft.")
                    return None
                per_seed[key].append(float(np.mean([fid[cap][s] - fid[budget][s] for s in sel])))
                if key == "gap_end":
                    per_seed["cap_end"].append(float(np.mean([fid[cap][s] for s in sel])))
        if not per_seed["gap_75"]:
            return None
        return {k: float(np.mean(v)) for k, v in per_seed.items()}

    def _log(self, seed: int, phase: int) -> list[dict] | None:
        """The complete records of a training log (a line that does not parse is dropped, as
        ``train.read_log`` does); None if the log does not exist."""
        data = self._bytes(self.paths.train_log(seed, phase))
        if data is None:
            return None
        out = []
        for line in data.decode("utf-8", errors="replace").splitlines():
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if isinstance(rec, dict):
                out.append(rec)
        return out

    # ------------------------------------------------------------------ calibration and pilot
    def own_calibration(self) -> dict | None:
        """The calibration check of an experiment with ``design.reference`` (section 10):
        ``gates.calibration_check(values, pilot_choice)`` with ``values`` of the cap arm's single
        planned seed: KN and KA (``fidelity["0"]`` of the evaluation JSON), ``n80`` and
        ``cancellation`` (``credit.n80_pos_median``, ``credit.cancellation_median``),
        ``cap_holds`` (:meth:`calibration_values`: dense credit at most 1 % on each side),
        ``KN_mean_ablation`` and ``KA_uniform`` (baselines.json); and ``pilot_choice`` the
        choice of the cap family recomputed from the experiment's ``pilot_choice.json`` by
        rules 1 and 4 (:meth:`calibration_pilot`; not final while that file is missing).
        Reported, not judged: strong links per 24 documents, the pair share.  None without
        ``design.reference``.

        Two states fail before any value is checked (``passed`` False, ``pending`` [], no check,
        ``outside_factor3`` None: unknown; ``gates.failed_calibration``): a configuration
        without a cap arm or whose cap arm does not plan exactly one seed (named under problems;
        ``gates.calibration_check`` is not asked), and a pilot whose final choice holds neither a
        chosen nor a next-best setting (``gates.no_calibration_setting``; the reason
        ``gates.NO_CALIBRATION_SETTING`` comes from ``gates.calibration_check``): Arm 1 has no
        setting to run with, so its run is not asked for, and a run of it that exists anyway
        (trained from another choice) does not count: named under problems, its values not read.
        ``problems``: the reasons of ``gates.calibration_check`` first, then what the collector
        names here."""
        cfg = self.cfg
        if not cfg.design.reference:
            return None
        out: dict[str, Any] = {"experiment": cfg.name, "config_sha256": self.sha, "arm": cfg.design.cap,
                               "seed": None, "values": {}, "reported": {}, "pilot": None, "problems": []}
        reference = {k: float(v) for k, v in cfg.design.reference.items()}
        if reference != {k: float(v) for k, v in gates.TABLE7.items()}:
            text = (f"design.reference {reference} ist nicht Tabelle 7 der Quelle {dict(gates.TABLE7)} "
                    "(gates.TABLE7); keine Prüfung.")
            self.problem(f"Kalibrierung: {text}")
            return {**out, "passed": None, "outside_factor3": None, "pending": [], "problems": [text]}
        cap = cfg.design.cap
        seeds = self.arm_seeds(cap) if cap else []
        pilot_choice = self.calibration_pilot()
        values = None
        if cap is None or len(seeds) != 1:
            text = (f"die Kalibrierung braucht einen Deckel-Arm mit genau einem geplanten Seed (Arm {cap}, "
                    f"Seeds {list(seeds)}).")
            out["problems"].append(text)
            self.problem(f"Kalibrierung: {text}")
            # a configuration error is no missing run: the calibration has failed, not pending
            return {**_with_check(out, gates.failed_calibration([], pilot_choice)), "values_read": {},
                    "pilot": pilot_choice}
        seed = int(seeds[0])
        out["seed"] = seed
        run = self.runs.get((cap, seed))
        if gates.no_calibration_setting(pilot_choice):
            if run is not None:
                text = (f"der Lauf {cap}, Seed {seed} liegt vor, zählt aber nicht: der Pilot der Kalibrierung hat "
                        "keine Einstellung geliefert, mit der Arm 1 laufen kann.")
                out["problems"].append(text)
                self.problem(f"Kalibrierung: {text}")
        elif run is None:
            text = f"der Lauf {cap}, Seed {seed} fehlt oder ist unbrauchbar."
            out["problems"].append(text)
            self.problem(f"Kalibrierung: {text}")
        else:
            values = self.calibration_values(run)
            out["reported"] = {
                "strong_links_per_24_docs": finite(((self.baselines or {}).get("native") or {}).get(
                    "strong_links_per_24_docs")),
                "pair_share_ratio": finite((run.ev.get("credit") or {}).get("pair_share_ratio")),
                "pair_share_median": finite((run.ev.get("credit") or {}).get("pair_share_median")),
            }
        out = _with_check(out, gates.calibration_check(values, pilot_choice))
        out["values_read"] = values or {}
        out["pilot"] = pilot_choice
        return out

    def calibration_values(self, run: _Run) -> dict:
        """The values of the calibration check (:meth:`own_calibration`) from the cap arm's run:
        ``KN``, ``KA``, ``n80``, ``cancellation``, ``KN_mean_ablation``, ``KA_uniform`` (None
        where unknown), ``dense_credit`` and ``frac_over`` per side (q, k), and ``cap_holds``,
        the calibration's "der Deckel hält" (docs/praeregistrierung.md, section 10: "Dichte
        Neuronen tragen je Seite höchstens 1 % des Credits (wie in der Quelle); der Anteil der
        Neuronen über dem 1,15-Fachen des Deckels wird berichtet und entscheidet nicht"): the
        dense credit of both sides is known and at most ``endpoints.CHAIN_LIMITS
        ["cap_dense_credit"]``.  ``frac_over`` (meta.json ``heldout_rates[side].frac_over_cap``)
        is reported only."""
        fid = ((run.ev.get("fidelity") or {}).get("0")) or {}
        credit = run.ev.get("credit") or {}
        dc = [run.relu["dense_credit"][s] for s in SIDES] if run.relu else [NAN, NAN]
        fo = [self._heldout(run, s, "frac_over_cap") for s in SIDES]
        holds = all(math.isfinite(x) and x <= endpoints.CHAIN_LIMITS["cap_dense_credit"] for x in dc)
        bj = self.baselines or {}
        return {"KN": finite(fid.get("kl_next")), "KA": finite(fid.get("kl_attn")),
                "n80": finite(credit.get("n80_pos_median")), "cancellation": finite(credit.get("cancellation_median")),
                "cap_holds": bool(holds), "dense_credit": dc, "frac_over": fo,
                "KN_mean_ablation": finite((bj.get("mean_ablation") or {}).get("kl_next")),
                "KA_uniform": finite((bj.get("uniform_attention") or {}).get("kl_attn"))}

    def pilot_experiment(self) -> str | None:
        p = self.cfg.pilot
        return None if p is None else (p.source or self.cfg.name)

    def read_pilot_file(self) -> tuple[dict | None, Path | None]:
        """The ``pilot_choice.json`` of :meth:`pilot_experiment` and its path, read once (the
        calibration check and :meth:`pilot` both use it): ``(None, None)`` without a pilot,
        ``(None, path)`` while the file is missing or no JSON object."""
        if self._pilot_file is None:
            name = self.pilot_experiment()
            if name is None:
                self._pilot_file = (None, None)
            else:
                path = RunPaths.make(self.out_root, name).pilot_choice_json
                self._pilot_file = (self.read_json(path), path)
        return self._pilot_file

    def calibration_pilot(self) -> dict:
        """The choice of the cap family of the calibration's own pilot (docs/praeregistrierung.md,
        section 10, "Kalibrierung": "Gewählt wird nach den Regeln 1 und 4"), recomputed with
        ``gates.choose_family("cap", arms)`` from the arms of family ``cap`` in its
        ``pilot_choice.json``: rule 1 with the fallback extension towards the setting that
        misses the cap least and the next-best setting of rule 4 (``nearest``).  Not final
        (``final`` False, the reason named under problems) without a pilot in the config, while
        the file is missing, when it holds no arm of the cap family (every setting of the base
        grid is then missing) and when those arms are not complete records."""
        def not_final(missing: list[dict]) -> dict:
            return {"chosen": None, "nearest": None, "nearest_at_edge": False, "final": False, "missing": missing,
                    "extend": [], "at_edge": False, "eligible": 0, "outside_grid": []}

        choice_file, path = self.read_pilot_file()
        if path is None:
            self.problem("Kalibrierung: die Konfiguration hat keinen Piloten; die Wahl der Einstellung ist nicht "
                         "geprüft.")
            return not_final([])
        if choice_file is None:
            self.problem(f"Kalibrierung: {self.rel(path)} fehlt; die Wahl des Piloten ist nicht endgültig.")
            return not_final([])
        arms = [a for a in choice_file.get("arms") or [] if isinstance(a, dict) and a.get("family") == "cap"]
        if not arms:
            self.problem(f"Kalibrierung: {self.rel(path)} hält keinen Arm der Familie cap; die Wahl des Piloten ist "
                         "nicht endgültig.")
            return not_final([{"lr_factor": x, "coef": y} for x in gates.GRID_LR for y in gates.GRID_COEF])
        try:
            return gates.choose_family("cap", arms)
        except (KeyError, ValueError, TypeError) as err:
            self.problem(f"Kalibrierung: die Arme der Familie cap in {self.rel(path)} sind unvollständig ({err}); die "
                         "Wahl des Piloten ist nicht endgültig.")
            return not_final([])

    def pilot(self) -> dict | None:
        """The pilot of the experiment (``cfg.pilot``; ``source`` names the experiment whose pilot
        it uses), recomputed by the rules of docs/praeregistrierung.md, section 10:

            experiment   the experiment whose ``pilot_choice.json`` is read
            file         its content (None while it is missing)
            recomputed   per family of ``gates.PILOT_FAMILIES`` (cap, budget, linear, alt_cap,
                         alt_budget) with arms in the file: ``gates.choose_family(family, arms)``,
                         the rule section 10 gives that family (cap families by rules 1 and 4
                         with the fallback extension and the next-best setting ``nearest``,
                         budget families by rule 2, the linear control by rule 3)
            consistent   True if every recomputed choice is final and the file holds it: its
                         entry ``<family>`` has the learning-rate factor and coefficient of the
                         recomputed ``chosen`` (null where no setting holds), and for the cap
                         families (:data:`PILOT_NEAREST`) its entry ``<family>_nearest`` those of
                         the recomputed ``nearest`` where no setting holds (null otherwise; a
                         file without the key holds null), and no family has an entry without
                         arms of that family in the file; None while the file is missing

        Every difference is named under problems.  None without a pilot."""
        choice_file, path = self.read_pilot_file()
        if path is None:
            return None
        out: dict[str, Any] = {"experiment": self.pilot_experiment(), "file": choice_file, "recomputed": {},
                               "consistent": None}
        if choice_file is None:
            self.problem(f"{self.rel(path)} fehlt: der Pilot ist nicht abgeschlossen.")
            return out
        where = self.rel(path)
        arms = [a for a in choice_file.get("arms") or [] if isinstance(a, dict)]
        consistent = True
        for family in gates.PILOT_FAMILIES:
            members = [a for a in arms if a.get("family") == family]
            entries = {family: choice_file.get(family)}
            if family in PILOT_NEAREST:
                entries[f"{family}_nearest"] = choice_file.get(f"{family}_nearest")
            if not members:
                held = [key for key, value in entries.items() if value is not None]
                if held:
                    consistent = False
                    self.problem(f"Pilot: {where} hält {', '.join(held)}, aber keinen Arm der Familie {family}; nicht "
                                 "nachgerechnet.")
                continue
            try:
                result = gates.choose_family(family, members)
            except (KeyError, ValueError, TypeError) as err:
                self.problem(f"Pilot: die Arme der Familie {family} sind unvollständig ({err}).")
                consistent = False
                continue
            out["recomputed"][family] = result
            if not result["final"]:
                consistent = False
                self.problem(f"Pilot: nach den Armen in {where} ist die Wahl der Familie {family} nicht endgültig "
                             f"({len(result['missing'])} Einstellung(en) des Grundrasters ohne Ergebnis, "
                             f"{len(result['extend'])} Einstellung(en) der Erweiterung ausstehend).")
                continue
            want = {family: result["chosen"]}
            if family in PILOT_NEAREST:
                want[f"{family}_nearest"] = result["nearest"] if result["chosen"] is None else None
            for key, stored in entries.items():
                if not _same_choice(stored, want[key]):
                    consistent = False
                    what = (f"die Wahl der Familie {family}" if key == family
                            else f"die nächstbeste Einstellung der Familie {family} ({key})")
                    self.problem(f"Pilot: {what} in {where} ist nicht die nachgerechnete (gespeichert "
                                 f"{_setting_text(stored)}; nachgerechnet {_setting_text(want[key])}).")
        out["consistent"] = consistent
        return out

    # ------------------------------------------------------------------ tables
    def tables(self, arms: dict, sub_table: list[dict], gap: dict | None, chain: dict,
               neighbors: dict | None) -> dict:
        """The descriptive tables (plain values):

        runs           per arm: planned seeds, seeds with a usable run, complete or not, and
                       ``not_run`` {seed: record} for the seeds whose meta.json records that the
                       run did not run (``{"status": "diverged", "step", "error"}`` or
                       ``{"status": "not_trained", "reason"}``)
        arms           per arm and seed (and mean / sample SD over seeds): KN, KA per window
                       (mean over all tokens), per position stratum, the objective and its parts,
                       parameters, rates, the credit summary of the evaluation (the source's
                       Table-1 quantities, with the dense credit over the links with positive mass
                       computed here next to the evaluation's own number, and per side the links
                       without positive mass), the medians over strong links,
                       the block shares and the shard summary
        blocks         per budget-role arm, definition and seed: dense neurons per side and per
                       head, the block's share of its head's credit per head (decomposition
                       JSON; NaN for a run whose strong links are not those of baselines.json,
                       like every link-based number of that run), DC per side (sum of dc_num
                       over sum of dc_den) and the damage per stage (mean over documents of the
                       stage minus intact)
        block_neighbors  "Block und Nachbarn", descriptive (:meth:`_block_neighbor_table`)
        neighbors      per seed of the budget arm: the neighbour summary of the decomposition
                       (the shares of credit and damage without comparison set, the blocks
                       without one, the credit ratio per block and the draw counts) as read,
                       with ``used`` (whether the seed's neighbour control enters the bundle
                       with its values: ``neighbors``, the bundle's neighbour section, is not
                       None and the seed's strong links are those of baselines.json) and
                       ``reason`` (German, None when used: :data:`NB_LINKS_REASON` for a seed
                       whose links differ, else :data:`NB_ABSENT_REASON`)
        subspace       every F record of the comparison file, in its order (kind, rank, draw,
                       arms, seeds, F values, the covered query heads of a neighbour draw), with
                       ``used`` (whether it entered the bundle) and ``reason`` (German, None when
                       used; :meth:`subspace`)
        paircheck      per arm and seed: the summary of the pair-or-co-activation control
        logit_blocks   per seed of the budget arm: covariance shares and distance R2 per block
        parity         per budget arm, seed and side: the three parity ratios and the meta
                       constraint
        training_gap   the training gap (None if not computed)
        calibration_pin  :meth:`calibration_pin` (None without ``design.calibration``)
        exploratory    head classes, terciles, documents without overlap
        provenance     commits, clean tree and times of the files that entered the bundle
        gpus           the GPU types of the stages, the caveat of section 12 and whether it could not be
                       checked (:meth:`_gpu_table`)"""
        cfg = self.cfg
        out: dict[str, Any] = {"runs": {}, "arms": {}, "blocks": {}, "neighbors": {}, "subspace": sub_table,
                               "paircheck": {}, "logit_blocks": {}, "parity": {}, "training_gap": gap,
                               "unchecked_weights": list(self.unchecked_weights)}
        for spec in cfg.arms:
            planned = [int(s) for s in self.arm_seeds(spec.name)]
            usable = [s for s in planned if (spec.name, s) in self.runs]
            out["runs"][spec.name] = {"planned": planned, "usable": usable, "complete": usable == planned,
                                      "in_bundle": spec.name in arms, "role": spec.role,
                                      "design_role": _design_role(cfg, spec.name),
                                      "not_run": {s: dict(self.not_run[(spec.name, s)]) for s in planned
                                                  if (spec.name, s) in self.not_run}}
            if usable:
                out["arms"][spec.name] = self._arm_table(spec.name, usable)
        for arm in self.budget_roles:
            runs = [self.runs[(arm, s)] for s in self.arm_seeds(arm) if (arm, s) in self.runs]
            if runs:
                out["blocks"][arm] = self._block_table(arm, runs)
        budget = cfg.design.budget
        for run in [self.runs[(budget, s)] for s in self.arm_seeds(budget) if (budget, s) in self.runs] if budget else []:
            dj = run.dec["json"]
            nb = dj.get("neighbors") if isinstance(dj.get("neighbors"), dict) else {}
            out["neighbors"][run.seed] = {k: nb.get(k) for k in ("n_draws", "n_draws_logits", "n_draws_fully_matched",
                                                                 "uncovered_share", "uncovered_damage_share",
                                                                 "uncovered_blocks", "matched_frac", "target_ratio",
                                                                 "credit_ratio_mean", "n_zero_credit_mean")}
            blocks = out["neighbors"][run.seed]["uncovered_blocks"]
            if isinstance(blocks, dict):            # the sides in the order q, k (the JSON stores them sorted)
                out["neighbors"][run.seed]["uncovered_blocks"] = {s: blocks.get(s) for s in SIDES}
            # the summary is the decomposition's as read; whether the rule gets this seed's neighbour control
            reason = (NB_LINKS_REASON if (budget, run.seed) in self.links_unusable
                      else NB_ABSENT_REASON if neighbors is None else None)
            out["neighbors"][run.seed].update(used=reason is None, reason=reason)
            bl = dj.get("blocks_logit") if isinstance(dj.get("blocks_logit"), dict) else {}
            per_head = bl.get("per_head") if isinstance(bl.get("per_head"), dict) else {}
            out["logit_blocks"][run.seed] = {
                part: {block: _mean_finite(v) for block, v in (per_head.get(part) or {}).items()}
                for part in ("cov_share", "var_ratio", "r2_dist") if isinstance(per_head.get(part), dict)}
            out["logit_blocks"][run.seed]["r2_dist_full"] = _mean_finite(per_head.get("r2_dist_full"))
            out["logit_blocks"][run.seed]["r2_dist_native"] = _mean_finite(per_head.get("r2_dist_native"))
        for name, parity in (chain.get("budget") or {}).items():
            seeds = [int(s) for s in self.arm_seeds(name)]
            out["parity"][name] = {s: {side: {k: float(parity[k][i, j]) for k in parity} for j, side in enumerate(SIDES)}
                                   for i, s in enumerate(seeds)}
            for s in seeds:
                constraint = self.runs[(name, s)].meta.get("constraint") or {}
                out["parity"][name][s]["constraint_met"] = constraint.get("met")
        out["block_neighbors"] = self._block_neighbor_table(neighbors)
        out["calibration_pin"] = self.calibration_pin()
        out["paircheck"] = self._paircheck_table()
        out["exploratory"] = self._exploratory(arms)
        out["provenance"] = self._provenance()
        out["gpus"] = self._gpu_table()          # after the pair checks, which note their GPU when shown
        return out

    def _arm_table(self, arm: str, seeds: list[int]) -> dict:
        tau = str(float(self.cfg.eval.dense_primary))
        per_seed = {}
        for s in seeds:
            r = self.runs[(arm, s)]
            fid = r.ev.get("fidelity") or {}
            row: dict[str, Any] = {
                "KN": finite((fid.get("0") or {}).get("kl_next")), "KA": finite((fid.get("0") or {}).get("kl_attn")),
                "KN_by_window": {o: finite((fid.get(str(o)) or {}).get("kl_next")) for o in self.offsets},
                "KA_by_window": {o: finite((fid.get(str(o)) or {}).get("kl_attn")) for o in self.offsets},
                "KN_by_stratum": (fid.get("0") or {}).get("kl_next_by_stratum"),
                "KA_by_stratum": (fid.get("0") or {}).get("kl_attn_by_stratum"),
                "readings": {rd: {m: float(np.mean(v)) for m, v in x.items()} for rd, x in r.readings.items()},
                "ce_delta": finite((fid.get("0") or {}).get("ce_delta")),
                "out_nmse": finite((fid.get("0") or {}).get("out_nmse")),
                "objective": finite(r.meta.get("heldout_loss")),
                "pattern_kl": finite(r.meta.get("heldout_pattern_kl")),
                "output_nmse": finite(r.meta.get("heldout_output_nmse")),
                "n_parameters": r.ev.get("n_parameters"), "steps": r.meta.get("steps"),
                "noise_recheck": {k: number(v) for k, v in (r.ev.get("noise_recheck") or {}).items()
                                  if k.endswith("_abs_diff")},
            }
            if r.relu is not None:
                rates, credit = r.ev.get("rates") or {}, r.ev.get("credit") or {}
                row["rates"] = {side: {k: (rates.get(side) or {}).get(k)
                                       for k in ("mean", "active_per_token", "n_dense", "n_dead_stream", "n_dead_eval",
                                                 "n_neurons", "median_nonzero", "max")} for side in SIDES}
                row["heldout_rates"] = {side: {k: self._heldout(r, side, k) for k in ("rate_mean", "frac_over_cap",
                                                                                     "n_dense", "n_neurons")}
                                        for side in SIDES}
                row["credit"] = {k: credit.get(k) for k in ("n_links", "links_per_doc", "cancellation_median",
                                                            "n80_pos_median", "n_suff_net_median", "pair_share_ratio",
                                                            "pair_share_median", "arith_max_rel", "links_subsampled",
                                                            "medians_over", "block_share")}
                row["credit_side"] = {side: {"dense_credit_positive_mass": r.relu["dense_credit"][side],
                                             "dense_credit_evaluation": ((credit.get(side) or {}).get("dense_credit")
                                                                         or {}).get(tau),
                                             "n_links_no_mass": r.relu["n_links_no_mass"][side],
                                             **{k: (credit.get(side) or {}).get(k) for k in
                                                ("credit_weighted_rate", "top10_share", "n80_neurons",
                                                 "median_rate_nonzero", "n_links_no_credit")}}
                                      for side in SIDES}
                shards = r.ev.get("shards") or {}
                row["shards"] = {side: {k: (shards.get(side) or {}).get(k)
                                        for k in ("n_clusters", "n_dense_union", "max_union_rate")} for side in SIDES}
            per_seed[s] = row
        summary = {k: seed_stats([per_seed[s][k] for s in seeds])
                   for k in ("KN", "KA", "objective", "pattern_kl", "output_nmse", "ce_delta")}
        summary["by_window"] = {m: {o: seed_stats([per_seed[s][f"{m}_by_window"][o] for s in seeds])
                                    for o in self.offsets} for m in MEASURES}
        return {"per_seed": per_seed, "summary": summary}

    def _block_table(self, arm: str, runs: list[_Run]) -> dict:
        out: dict[str, dict] = {}
        for d in definitions_of(self.cfg):
            name = d["name"]
            rows = {}
            for r in runs:
                blk = r.dec["blocks"].get(name)
                if blk is None:
                    continue
                dj = r.dec["json"]
                info = ((dj.get("blocks") or {}).get(name)) if isinstance(dj.get("blocks"), dict) else None
                info = info if isinstance(info, dict) else {}
                den = self.dc_den[(arm, r.seed)].sum(axis=1)          # links with positive mass per side
                # the per-head credit is computed on the run's own strong links: not used when they are
                # not those of baselines.json, like the dense credit and DC of the run
                set_aside = (arm, r.seed) in self.links_unusable
                rows[r.seed] = {
                    "n_dense": {side: int(blk["n_dense"][j]) for j, side in enumerate(SIDES)},
                    "dc": {side: float(blk["dc_num"][j].sum()) / float(den[j]) if den[j] > 0 else NAN
                           for j, side in enumerate(SIDES)},
                    "per_head": {side: {"n_dense_head": (info.get(side) or {}).get("n_dense_head"),
                                        "credit_head": NAN if set_aside else (info.get(side) or {}).get("credit_head")}
                                 for side in SIDES},
                    "damage": {m: {stage: float(np.mean(blk["kl_stage"][m][j] - blk["kl_stage"][m][0]))
                                   for j, stage in enumerate(STAGES) if j > 0} for m in MEASURES},
                }
            out[name] = rows
        return out

    def _block_neighbor_table(self, neighbors: dict | None) -> dict:
        """"Block und Nachbarn", descriptive (docs/praeregistrierung.md, section 6, Nachbarn:
        "Berichtet für Block und Nachbarn: Entfernungsschaden, Restschaden je Stufe und der
        Anteil der Varianz des Logit-Beitrags, den der relative Abstand erklärt"); no rule reads
        it.  ``neighbors``: the bundle's neighbour section (None without one).

        ``reference``: ``KA`` = KA(A2), the attention KL of the budget arm's intact arm
        (primary definition, scope both), mean over the seeds with a usable run and over the
        documents, as E4's noise floor takes it (``endpoints.neighbor_specificity``); ``KN`` the
        same for the next-token KL; ``floor`` = ``endpoints.NOISE_REL`` times each (for KA the
        floor of E4: 0.1 % of KA(A2)); ``seeds`` the seeds they come from.

        ``seeds[seed]`` for every planned seed of the budget arm: ``status`` "known", "no_block"
        (no dense neuron under the primary definition: nothing to describe) or "unknown" with
        ``reason`` (German): the run is unusable or did not run, the primary definition is
        missing, its strong links are not those of baselines.json (:data:`NB_LINKS_REASON`), the
        bundle holds no neighbour control (:data:`NB_ABSENT_REASON`) or no neighbour draw of the
        seed is covered (:data:`NB_UNCOVERED_REASON`, with ``n_draws`` and
        ``n_uncovered_draws``); an unknown seed has no other numbers.  A draw ``j`` is covered when
        it has a valid query head, ``nb_valid_head[j].any()`` (:meth:`_descriptive_arrays`: a head
        that is covered -- every dense block it reads has its set, ``V_j`` -- and reads at least
        one dense block).  An uncovered draw holds the intact arm's value at every head of
        ``V_j``, which reads no dense block: E4 never counts it (its sums over ``V_j`` are 0, no
        removal above the floor), so it enters no spread of the seed (W3c G.3, with the criterion
        of W3e B.2).  A known seed has ``n_draws`` (the stored draws) and ``n_uncovered_draws``:
        the uncovered draws (None without ``nb_valid_head``).  And three parts, each None with
        ``<part>_reason`` where its arrays are missing or not in the planned form:

            KA        per covered neighbour draw ``j``, over its covered query heads ``V_j`` as E4
                      measures them (sums with sign over ``V_j`` divided by the number of query
                      heads): ``neighbors`` = ``sum_{V_j} ka_damage_head[j, stage]``, ``block`` =
                      ``sum_{V_j} ka_dense_head[stage]``, at every stage (``none``: the removal
                      damage; ``mean`` to ``r8``: the residual damage), as a share of KA(A2);
                      ``neighbors_ratio`` / ``block_ratio``: residual / removal at the stages
                      ``mean`` to ``r8``, only for the draws whose removal lies above the floor (a
                      draw E4 would count for that side).  Each as median, minimum and maximum
                      over the draws with a finite value and their number ``n``
                      (:data:`NB_COVERED_MISSING` without ``nb_covered_head``,
                      :data:`NB_VALID_MISSING` without ``nb_valid_head``: which draws enter is
                      then unknown)
            KN        the next-token KL of the layer: ``block`` (all dense blocks replaced, one
                      value per stage) and its ``block_ratio`` (where the removal lies above the
                      floor), as shares of KN(A2); ``neighbors`` / ``neighbors_ratio`` as for KA
                      over the fully matched draws among the first ``n_draws_logits`` that are
                      covered (``n_draws_logits``, ``n_fully_matched``; :meth:`_descriptive_arrays`).
                      In a seed with a dense block a fully matched draw is always covered -- every
                      head that reads a dense block is then valid -- so this part does not need
                      ``nb_valid_head``; where it is there, the uncovered draws are left out all
                      the same
            r2_dist   the share of variance of the logit contribution that the relative distance
                      explains, per logit block, block and neighbours over the same heads
                      (:func:`_r2_same_heads`, W3c G.4): per draw ``j`` among the first ones
                      (``nb_blk_r2_dist``) the means of ``blk_r2_dist`` and of
                      ``nb_blk_r2_dist[j]`` over the heads of ``V_j`` at which both are finite;
                      ``blocks`` / ``neighbors`` the medians of these means over the draws that
                      have such a head (``n``), ``n_left_out`` the draws that have none
                      (:data:`NB_COVERED_MISSING` without ``nb_covered_head``)"""
        budget = self.cfg.design.budget
        out: dict[str, Any] = {"reference": None, "seeds": {}}
        if not budget:
            return out
        runs = {int(s): self.runs.get((budget, int(s))) for s in self.arm_seeds(budget)}
        ref_runs = {s: r for s, r in runs.items() if r is not None and "primary" in r.dec["blocks"]}
        ka_ref = (float(np.mean([r.dec["blocks"]["primary"]["kl_stage"]["KA"][0].mean() for r in ref_runs.values()]))
                  if ref_runs else NAN)
        kn_intact = [r.dec["descriptive"]["kn_intact"] for r in ref_runs.values() if r.dec["descriptive"] is not None]
        kn_ref = float(np.mean(kn_intact)) if kn_intact else NAN
        floor = {"KA": endpoints.NOISE_REL * ka_ref, "KN": endpoints.NOISE_REL * kn_ref}
        out["reference"] = {"KA": ka_ref, "KN": kn_ref, "floor": floor, "seeds": sorted(ref_runs)}
        stages = list(STAGES[1:])

        def share(x: np.ndarray, ref: float) -> np.ndarray:
            return np.asarray(x, dtype=np.float64) / ref if math.isfinite(ref) and ref > 0 else np.full_like(x, NAN)

        def ratios(sums: np.ndarray, lim: float) -> np.ndarray:
            """[..., 6] -> [..., 5]: residual / removal where the removal lies above ``lim``."""
            removal = sums[..., :1]
            ok = np.isfinite(removal) & (removal > lim) if math.isfinite(lim) else np.zeros_like(removal, dtype=bool)
            with np.errstate(divide="ignore", invalid="ignore"):
                return np.where(ok, sums[..., 1:] / np.where(ok, removal, 1.0), NAN)

        for seed, run in runs.items():
            row: dict[str, Any] = {"status": "unknown", "reason": None}
            out["seeds"][seed] = row
            primary = None if run is None else run.dec["blocks"].get("primary")
            if run is None:
                row["reason"] = "Lauf des Budget-Arms unbrauchbar oder nicht gelaufen (der Grund steht bei den Problemen)"
                continue
            if primary is None:
                row["reason"] = "die primäre Definition von „dicht“ fehlt in der Zerlegung"
                continue
            if int(primary["n_dense"].sum()) == 0:
                row.update(status="no_block", reason="kein dichtes Neuron unter der primären Definition")
                continue
            if (budget, seed) in self.links_unusable:
                row["reason"] = NB_LINKS_REASON
                continue
            if neighbors is None or run.dec["neighbors"] is None:
                row["reason"] = NB_ABSENT_REASON
                continue
            nbr, desc = run.dec["neighbors"], run.dec["descriptive"]
            covered = nbr["covered"]                                                   # [n, Hq] or None
            valid = None if desc is None else desc["valid"]                            # [n, Hq] or None
            n_draws = int(nbr["ka_damage"].shape[0])
            # a draw without a valid query head (covered and reading a dense block) is uncovered: its covered
            # heads V_j read no dense block and hold the intact arm's value, E4 never counts it, so it enters no
            # spread (W3e B.2; W3c G.3 took a draw with V_j empty)
            entered = None if valid is None else valid.any(axis=-1)                   # [n]
            n_uncovered = None if entered is None else int((~entered).sum())
            if n_draws and n_uncovered == n_draws:
                row.update(reason=NB_UNCOVERED_REASON, n_draws=n_draws, n_uncovered_draws=n_uncovered)
                continue
            row.update(status="known", n_draws=n_draws, n_uncovered_draws=n_uncovered)
            if covered is None or entered is None:
                row.update(KA=None, KA_reason=NB_COVERED_MISSING if covered is None else NB_VALID_MISSING)
            else:
                cov = covered[entered][:, None, :]                                     # [n_entered, 1, Hq]
                Hq = cov.shape[-1]
                nb_sum = np.where(cov, nbr["ka_damage_head"][entered], 0.0).sum(axis=-1) / Hq     # [n_entered, 6]
                blk_sum = np.where(cov, nbr["ka_dense_head"][None], 0.0).sum(axis=-1) / Hq
                row["KA"] = {
                    "neighbors": {st: _spread(share(nb_sum[:, i], ka_ref)) for i, st in enumerate(stages)},
                    "block": {st: _spread(share(blk_sum[:, i], ka_ref)) for i, st in enumerate(stages)},
                    "neighbors_ratio": {st: _spread(v) for st, v in zip(stages[1:], ratios(nb_sum, floor["KA"]).T)},
                    "block_ratio": {st: _spread(v) for st, v in zip(stages[1:], ratios(blk_sum, floor["KA"]).T)}}
                row["KA_reason"] = None
            kd = None if desc is None else desc["kn_draws"]
            if kd is None:
                row.update(KN=None, KN_reason=(desc or {}).get("kn_reason") or "Felder fehlen")
            else:
                if entered is not None:
                    kd = np.where(entered[:kd.shape[0], None], kd, NAN)
                kb = desc["kn_block"]
                row["KN"] = {
                    "n_draws_logits": int(kd.shape[0]), "n_fully_matched": int(np.isfinite(kd[:, 0]).sum()),
                    "block": {st: float(v) for st, v in zip(stages, share(kb, kn_ref))},
                    "block_ratio": {st: float(v) for st, v in zip(stages[1:], ratios(kb, floor["KN"]))},
                    "neighbors": {st: _spread(share(kd[:, i], kn_ref)) for i, st in enumerate(stages)},
                    "neighbors_ratio": {st: _spread(v) for st, v in zip(stages[1:], ratios(kd, floor["KN"]).T)}}
                row["KN_reason"] = None
            r2 = None if desc is None else desc["r2"]
            if r2 is None:
                row.update(r2_dist=None, r2_reason=(desc or {}).get("r2_reason") or "Felder fehlen")
            elif covered is None:
                row.update(r2_dist=None, r2_reason=NB_COVERED_MISSING)
            else:
                row.update(r2_dist=_r2_same_heads(r2["names"], r2["block"], r2["draws"], covered), r2_reason=None)
        return out

    def _paircheck_table(self) -> dict:
        """Per arm (cap, budget) and seed the pair-or-co-activation control (prereg section 6):
        the probed links, the classified ones, the chance value given the query side (per link
        and its mean) next to the one under independence, per query head the probed and the
        classified links, the links without verdict by reason (``no_pair``, ``self_link``,
        ``key_silent``), the classes and the known answer; ``{"stale": [...]}`` for a file that
        does not belong to the run read here.  A run that did not run (``not_run``) has no pair
        check and no entry."""
        out: dict[str, dict] = {}
        for arm in [a for a in (self.cfg.design.cap, self.cfg.design.budget) if a]:
            for seed in self.arm_seeds(arm):
                if (arm, int(seed)) in self.not_run:      # did not run: named once, by read_run
                    continue
                path = self.paths.paircheck_json(seed, arm)
                pj = self.read_json(path)
                if pj is None:
                    self.problem(f"{arm}, Seed {seed}: {self.rel(path)} fehlt (Kontrolle „Paar oder Gleichlauf“).")
                    continue
                self.code_of(path, pj)
                run = self.runs.get((arm, int(seed)))
                stale = []
                if pj.get("config_sha256") != self.sha:
                    stale.append("andere Konfiguration")
                if run is None:
                    stale.append("Lauf unbrauchbar")
                else:
                    if pj.get("weights_sha256") != run.ev.get("weights_sha256"):
                        stale.append("andere Gewichte")
                    if pj.get("eval_npz_sha256") != run.eval_npz_sha256:
                        stale.append("andere Auswertung")
                if stale:
                    self.problem(f"{arm}, Seed {seed}: {self.rel(path)} passt nicht ({', '.join(stale)}); nicht gezeigt.")
                    out.setdefault(arm, {})[int(seed)] = {"stale": stale}
                    continue
                self.gpu_seen("paircheck", path, pj)
                summary = pj.get("summary") if isinstance(pj.get("summary"), dict) else {}
                links = pj.get("links") if isinstance(pj.get("links"), dict) else {}
                out.setdefault(arm, {})[int(seed)] = {
                    "n_links": pj.get("n_links"), "skipped": pj.get("skipped"),
                    "excluded": {k: pj.get(f"n_{k}") for k in ("no_pair", "self_link", "key_silent")},
                    "chance_given_query": links.get("chance_given_query"),
                    **{k: summary.get(k) for k in ("n_classified", "frac_shared_context", "mean_chance_given_query",
                                                   "mean_chance", "n_links_per_head", "n_classified_per_head",
                                                   "by_class", "known_answer")}}
        return out

    def _exploratory(self, arms: dict) -> dict:
        cfg = self.cfg
        out: dict[str, Any] = {"head_classes": self._head_classes(), "terciles": None, "overlap": None}
        if self.labels:
            ter: dict[str, Any] = {"edges": self.edges, "kl": {}, "block_share": {}, "damage": {}}
            for arm in [a for a in (cfg.design.cap, cfg.design.budget) if a]:
                runs = [self.runs[(arm, s)] for s in self.arm_seeds(arm) if (arm, s) in self.runs]
                if runs:
                    ter["kl"][arm] = {r.seed: r.terciles.get("kl") for r in runs}
            budget = cfg.design.budget
            for r in [self.runs[(budget, s)] for s in self.arm_seeds(budget) if (budget, s) in self.runs] if budget else []:
                ter["block_share"][r.seed] = r.terciles.get("block_share")
                ter["damage"][r.seed] = (r.dec or {}).get("terciles")
            out["terciles"] = ter
        pool = ((self.baselines or {}).get("pool") or {}) if isinstance((self.baselines or {}).get("pool"), dict) else {}
        overlap = pool.get("eval_train_overlap")
        if self.baselines is None or not isinstance(overlap, dict) or not isinstance(overlap.get("docs"), list):
            out["overlap"] = {"recorded": False}
        else:
            docs = sorted({int(x["doc"]) for x in overlap["docs"] if isinstance(x, dict) and isinstance(x.get("doc"), int)
                           and 0 <= x["doc"] < self.D})
            keep = np.ones(self.D, dtype=bool)
            keep[docs] = False
            ov: dict[str, Any] = {"recorded": True, "ngram": overlap.get("ngram"), "docs": docs,
                                  "n_kept": int(keep.sum()), "arms": {}}
            for arm in [a for a in (cfg.design.cap, cfg.design.budget) if a and a in arms]:
                kl = arms[arm]["kl"]["primary"]
                ov["arms"][arm] = {m: {"all": seed_stats([float(v.mean()) for v in kl[m]]),
                                       "without_overlap": seed_stats([float(v[keep].mean()) if keep.any() else None
                                                                      for v in kl[m]])}
                                   for m in MEASURES}
            out["overlap"] = ov
        return out

    def _head_classes(self) -> dict:
        """Exploratory by head class: classes of the experiment's layer from the characterisation
        named by ``design.characterization``; per query head the attention KL of the cap, budget
        and path arms (``fidelity["0"].kl_attn_head``, mean over seeds) and the removal damage of
        the budget arm's primary block (``per_head_attn.primary.none`` minus ``intact.kl_attn_head``
        of the decomposition, mean over seeds); per class the means over its heads and the
        recovery of every path arm as a ratio of sums over the class's heads,
        ``sum(KA_cap - KA_path) / sum(KA_cap - KA_budget)``."""
        cfg = self.cfg
        name = cfg.design.characterization
        if name is None:
            return {"available": False, "reason": "design.characterization ist nicht gesetzt"}
        path = RunPaths.make(self.out_root, name).characterize_dir / "heads.json"
        hj = self.read_json(path)
        if hj is None:
            self.problem(f"{self.rel(path)} fehlt: keine Head-Klassen.")
            return {"available": False, "reason": f"{self.rel(path)} fehlt"}
        choice = hj.get("choice") if isinstance(hj.get("choice"), dict) else {}
        wrong = [f"{k} {hj.get(k)!r}" for k, want in (("model", cfg.model.name), ("revision", cfg.model.revision))
                 if hj.get(k) != want]
        if choice.get("layer") != cfg.model.layer:
            wrong.append(f"gewählte Schicht {choice.get('layer')!r} statt {cfg.model.layer}")
        classes = choice.get("head_classes")
        if wrong or not isinstance(classes, list):
            reason = f"{self.rel(path)} passt nicht ({'; '.join(wrong) or 'keine Klassen'})"
            self.problem(f"Keine Head-Klassen: {reason}.")
            return {"available": False, "reason": reason}
        d = cfg.design
        arms = [a for a in [d.cap, d.budget, d.bias, *d.path.values()] if a]
        ka = {}
        for arm in arms:
            vals = [numbers(((self.runs[(arm, s)].ev.get("fidelity") or {}).get("0") or {}).get("kl_attn_head"))
                    for s in self.arm_seeds(arm) if (arm, s) in self.runs]
            vals = [v for v in vals if v is not None and v.shape == (len(classes),)]
            if vals:
                ka[arm] = np.mean(vals, axis=0)
        damage = None
        if d.budget:
            parts = []
            for s in self.arm_seeds(d.budget):
                run = self.runs.get((d.budget, s))
                if run is None:
                    continue
                dj = run.dec["json"]
                none = numbers((((dj.get("per_head_attn") or {}).get("primary")) or {}).get("none"))
                intact = numbers((dj.get("intact") or {}).get("kl_attn_head"))
                if none is not None and intact is not None and none.shape == intact.shape == (len(classes),):
                    parts.append(none - intact)
            if parts:
                damage = np.mean(parts, axis=0)
        per_class: dict[str, dict] = {}
        for cls in sorted(set(classes)):
            sel = np.array([c == cls for c in classes])
            row: dict[str, Any] = {"n_heads": int(sel.sum()), "KA": {a: float(v[sel].mean()) for a, v in ka.items()}}
            if damage is not None:
                row["damage_none"] = float(damage[sel].mean())
            if d.cap in ka and d.budget in ka:
                gap = float((ka[d.cap][sel] - ka[d.budget][sel]).sum())
                row["recovery"] = {a: (float((ka[d.cap][sel] - ka[a][sel]).sum()) / gap if gap != 0 else NAN)
                                   for a in ka if a not in (d.cap, d.budget)}
            per_class[cls] = row
        return {"available": True, "source": self.rel(path), "classes": classes,
                "per_head": {"KA": {a: v.tolist() for a, v in ka.items()},
                             "damage_none": None if damage is None else damage.tolist()},
                "per_class": per_class}

    def _provenance(self) -> dict:
        """Code and time of the files whose content entered the bundle (their ``provenance``):
        the recorded commits (``+dirty``: written from a tree with uncommitted changes), the number
        of distinct commits without that mark, whether any was dirty, the number of files whose
        commit is not recorded or ``unknown``, the first and last ``time_utc``, and the number of
        files."""
        commits, times, unknown = set(), [], 0
        for st in self.stamps.values():
            prov = st.get("provenance") if isinstance(st.get("provenance"), dict) else {}
            git = prov.get("git")
            if git is None or str(git) == "unknown":
                unknown += 1
            else:
                commits.add(str(git))
            if isinstance(prov.get("time_utc"), str):
                times.append(prov["time_utc"])
        return {"commits": sorted(commits), "n_commits": len({c.removesuffix("+dirty") for c in commits}),
                "dirty": any(c.endswith("+dirty") for c in commits), "unknown": unknown,
                "first_utc": min(times) if times else None, "last_utc": max(times) if times else None,
                "n_files": len(self.stamps)}

    def _gpu_table(self) -> dict:
        """The GPU types of the experiment (docs/praeregistrierung.md, section 12, "Verteilung auf
        GPUs"; W3d H.1 and H.2), from the ``provenance`` of its result files (:func:`gpu_of`):

            stages   {stage: {GPU type: [result files]}} for every stage of :data:`GPU_STAGES`:
                     ``baselines.json`` when it is used; per seed and arm the ``meta.json`` of
                     a usable run or of one that records that it did not run (training), the
                     evaluation JSON and the decomposition JSON of a usable run, and the pair
                     check where it is shown (it belongs to the run read here); the comparison
                     JSON when it is used.  GPU types and files sorted
            types    the GPU types of the baselines and the runs (:data:`GPU_GRID_STAGES`: the
                     comparison is left out, it may run on CPU), sorted; :data:`GPU_CPU` counts
                     as a type, :data:`GPU_UNKNOWN` does not
            caveat   :data:`GPU_CAVEAT` naming these types when the experiment is the main grid
                     (``design.kind`` main_grid) and there is more than one: a caveat next to the
                     verdict, never a failure of the chain, and no verdict changes; None
                     otherwise
            not_checked
                     :data:`GPU_NOT_CHECKED` with the number of files of the baselines and the
                     runs whose GPU is :data:`GPU_UNKNOWN`, when the experiment is the main grid,
                     there is such a file and the caveat is not already triggered (at most one
                     known type): section 7, "Lässt sich sein Auslöser nicht prüfen, weil ein
                     Wert fehlt, und tritt er nach den bekannten Werten nicht schon ein, nennt der
                     Bericht ihn als ungeprüft" (review of wave 3e, B-1); None otherwise"""
        stages = {stage: {gpu: sorted(files) for gpu, files in sorted(self.gpus[stage].items())}
                  for stage in GPU_STAGES}
        types = sorted({gpu for stage in GPU_GRID_STAGES for gpu in self.gpus[stage] if gpu != GPU_UNKNOWN})
        main_grid = self.cfg.design.kind == "main_grid"
        caveat = GPU_CAVEAT.format(types=", ".join(types)) if main_grid and len(types) > 1 else None
        unknown = sum(len(self.gpus[stage].get(GPU_UNKNOWN, [])) for stage in GPU_GRID_STAGES)
        not_checked = GPU_NOT_CHECKED.format(n=unknown) if main_grid and unknown and caveat is None else None
        return {"stages": stages, "types": types, "caveat": caveat, "not_checked": not_checked}


def _value(obj: dict, *path: str) -> float:
    """The number at ``path`` in nested dicts (:func:`number`), NaN where there is none."""
    x: Any = obj
    for key in path:
        x = x.get(key) if isinstance(x, dict) else None
    v = number(x)
    return NAN if v is None else v


def _same_number(a: Any, b: Any) -> bool:
    x, y = number(a), number(b)
    if x is None or y is None:
        return x is None and y is None
    return math.isclose(x, y, rel_tol=1e-9)


def _same_choice(stored: Any, arm: dict | None) -> bool:
    """Does the entry ``stored`` of ``pilot_choice.json`` name the setting of the recomputed
    ``arm`` (:meth:`_Collector.pilot`): both None, or a mapping with the same learning-rate
    factor and coefficient (:func:`_same_number`; neither has a coefficient for the linear
    control)."""
    if stored is None or arm is None:
        return stored is None and arm is None
    return isinstance(stored, dict) and all(_same_number(stored.get(k), arm.get(k)) for k in ("lr_factor", "coef"))


def _setting_text(entry: Any) -> str:
    """A setting of the pilot in a problem (German): "keine" for None, else its learning-rate
    factor and (where it has one) its coefficient; anything but a mapping as it is."""
    if entry is None:
        return "keine"
    if not isinstance(entry, dict):
        return repr(entry)

    def text(x: Any) -> str:
        v = number(x)
        return repr(x) if v is None else f"{v:g}"

    parts = [f"lr-Faktor {text(entry.get('lr_factor'))}"]
    if "coef" in entry:
        parts.append(f"Koeffizient {text(entry.get('coef'))}")
    return ", ".join(parts)


def _mean_finite(x: Any) -> float | None:
    v = numbers(x)
    if v is None or v.size == 0 or not np.isfinite(v).any():
        return None
    return float(v[np.isfinite(v)].mean())


def _nan_median(a: np.ndarray) -> float:
    """Median of the finite entries of the array ``a``; NaN without one."""
    v = np.asarray(a, dtype=np.float64)
    v = v[np.isfinite(v)]
    return float(np.median(v)) if v.size else NAN


def _r2_same_heads(names: list[str], block: np.ndarray, draws: np.ndarray, covered: np.ndarray) -> dict:
    """The distance R² of "Block und Nachbarn" (docs/praeregistrierung.md, section 6, Nachbarn:
    "Berichtet für Block und Nachbarn: ... der Anteil der Varianz des Logit-Beitrags, den der
    relative Abstand erklärt"), block and neighbours like for like (W3c G.4).  ``block``
    ``[n_block, Hq]`` (``blk_r2_dist``), ``draws`` ``[n, n_block, Hq]`` (``nb_blk_r2_dist`` of the
    first ``n`` draws), ``covered`` ``[n_draws >= n, Hq]`` (``nb_covered_head``, the heads ``V_j``
    of draw ``j``).  For logit block ``b`` and draw ``j`` the heads ``H_jb`` are those of ``V_j``
    at which ``block[b]`` and ``draws[j, b]`` are both finite; per draw the mean of each over
    ``H_jb``.  Returns per block name: ``blocks`` and ``neighbors``, the medians of these means
    over the draws with a non-empty ``H_jb`` (NaN without one), ``n`` the number of those draws and
    ``n_left_out`` the number of draws with an empty ``H_jb`` (left out, counted)."""
    n = draws.shape[0]
    common = covered[:n, None, :] & np.isfinite(block)[None] & np.isfinite(draws)       # [n, n_block, Hq]
    count = common.sum(axis=-1)                                                          # [n, n_block]
    with np.errstate(invalid="ignore", divide="ignore"):
        block_mean = np.where(common, block[None], 0.0).sum(axis=-1) / count              # NaN where count == 0
        draw_mean = np.where(common, draws, 0.0).sum(axis=-1) / count
    return {"blocks": {b: _nan_median(block_mean[:, i]) for i, b in enumerate(names)},
            "neighbors": {b: _nan_median(draw_mean[:, i]) for i, b in enumerate(names)},
            "n": {b: int((count[:, i] > 0).sum()) for i, b in enumerate(names)},
            "n_left_out": {b: int((count[:, i] == 0).sum()) for i, b in enumerate(names)}}


def _with_check(out: dict, check: dict) -> dict:
    """The calibration report ``out`` of :meth:`_Collector.own_calibration` with a result of
    ``gates.calibration_check`` (or ``gates.failed_calibration``): every key of ``check``, and
    ``problems`` the reasons of ``check`` followed by the collector's own (``out["problems"]``)."""
    return {**out, **check, "problems": [*check["problems"], *out["problems"]]}


def _spread(a: np.ndarray) -> dict:
    """Median, minimum and maximum of the finite entries of the array ``a`` and their number
    ``n``; the three None without a finite entry."""
    v = np.asarray(a, dtype=np.float64)
    v = v[np.isfinite(v)]
    if not v.size:
        return {"median": None, "min": None, "max": None, "n": 0}
    return {"median": float(np.median(v)), "min": float(v.min()), "max": float(v.max()), "n": int(v.size)}


def _design_role(cfg: ExperimentCfg, arm: str) -> str | None:
    d = cfg.design
    for role in ("cap", "budget", "budget_dense_start", "bias", "linear", "alt_cap", "alt_budget"):
        if getattr(d, role) == arm:
            return role
    for rank, name in d.path.items():
        if name == arm:
            return f"path[{rank}]"
    for rank, name in d.capacity.items():
        if name == arm:
            return f"capacity[{rank}]"
    return None


# ============================================================================ entry point
def collect(cfg: ExperimentCfg, out_root: str | os.PathLike, seeds: list[int] | None = None) -> dict:
    """The bundle, tables, pilot, calibration, problems and inputs of one experiment (module
    docstring).  ``seeds``: a subset of the config's seeds (an interim report on the seeds that
    ran first, no finding): the bundle's seeds are these (config order), every arm is planned for its
    planned seeds among them (an arm planned for none of them is not planned), only their runs
    are read; the stamps are still checked against the full config (its ``config_sha256``)."""
    c = _Collector(cfg, out_root, seeds)
    c.read_baselines()
    c.read_all_runs()
    c.links_agree()
    bundle = None
    sub_table: list[dict] = []
    chain: dict = {}
    gap = None
    if c.design is not None:
        arms = c.bundle_arms()
        subspace, sub_table = c.subspace()
        chain = c.chain(arms)
        gap = c.training_gap()
        bundle = {"seeds": list(c.seeds), "design": c.design, "arms": arms,
                  "blocks": c.bundle_blocks(), "neighbors": c.bundle_neighbors(),
                  "subspace": subspace, "links": c.bundle_links(), "chain": chain}
        if gap is not None:
            bundle["training_gap"] = gap
        missing = [a for a in c.design["planned"] if a not in arms]
        if missing:
            c.problem(f"Nicht für alle geplanten Seeds vollständig und damit nicht gelaufen: {', '.join(missing)}.")
    else:
        arms = c.bundle_arms()
        c.problem("Das Design nennt keinen Deckel- und Budget-Arm: keine Auswertung nach der Regel, nur Beschreibung.")
    calibration = c.own_calibration()
    if calibration is None:
        calibration = c.main_calibration()
    pilot = c.pilot()
    data_ok = c.data_ok()
    if bundle is not None:
        if data_ok is None:
            c.problem("Die Datenprüfung ist ohne baselines.json nicht möglich.")
        else:
            chain["data_ok"] = data_ok
    if c.unchecked_weights:
        c.problem(f"Für {len(c.unchecked_weights)} Läufe fehlt die Gewichtsdatei; ob ihre Auswertung zu ihrem Training "
                  "gehört, ist nicht geprüft.")
    tables = c.tables(arms, sub_table, gap, chain, None if bundle is None else bundle["neighbors"])
    c.code_agrees()                      # after the tables: the pair checks record their code as well
    tables["data_check"] = {"ok": data_ok, "reasons": list(c.data_reasons)}
    tables["chain_extra"] = {k: chain.get(k) for k in ("rel_err_logits", "rel_err_logits_noise", "kl_noise")
                             if k in chain}
    return {"bundle": bundle, "tables": tables, "pilot": pilot, "calibration": calibration,
            "problems": list(c.problems), "inputs": dict(sorted(c.inputs.items()))}
