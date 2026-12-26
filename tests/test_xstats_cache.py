"""Cached layer-input statistics (``measure.load_or_compute_xstats``): a statistics file is used
only for the token ids and the layer it was computed from; any other file, or one that cannot be
read, is computed again, with IEEE float32 products whatever the caller has set."""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import io
import json
import zipfile

import numpy as np
import pytest
import torch

from dauerfeuer import measure
from dauerfeuer.adapters import make_adapter
from dauerfeuer.utils import atomic_save_npz

RECORD = ("ids_sha256", "ids_shape", "layer", "geometry")


@pytest.fixture()
def computed(monkeypatch):
    """Every call of ``measure.compute_xstats`` from now on, as (layer, shape of the ids)."""
    calls = []
    real = measure.compute_xstats

    def spy(model, adapter, ids, batch=8):
        calls.append((adapter.geometry.layer, tuple(ids.shape)))
        return real(model, adapter, ids, batch)

    monkeypatch.setattr(measure, "compute_xstats", spy)
    return calls


def _ids(seed: int, shape=(6, 32)) -> torch.Tensor:
    return torch.randint(0, 257, shape, generator=torch.Generator().manual_seed(seed))


def _by_definition(model, adapter, ids) -> tuple[np.ndarray, np.ndarray, int]:
    """Mean and covariance of the layer input over every token of ``ids``, from the definition."""
    with torch.no_grad():
        x = adapter.capture_x(model, ids).double().reshape(-1, adapter.geometry.d_model)
    mean = x.mean(0)
    return mean.numpy(), ((x - mean).T @ (x - mean) / x.shape[0]).numpy(), x.shape[0]


def _assert_stats_of(stats, model, adapter, ids) -> None:
    mean, cov, n = _by_definition(model, adapter, ids)
    assert int(stats["n"]) == n == ids.numel()
    assert np.allclose(stats["mean"], mean, rtol=1e-9, atol=1e-12)
    assert np.allclose(stats["cov"], cov, rtol=1e-9, atol=1e-12)


def _record_of(adapter, ids) -> dict[str, np.ndarray]:
    """The record a statistics file of ``ids`` must carry, from first principles: SHA-256 of the
    token ids as int64 in C order, their shape, the layer and the geometry as JSON."""
    tokens = np.ascontiguousarray(ids.numpy().astype(np.int64))
    return {"ids_sha256": np.asarray(hashlib.sha256(tokens.tobytes()).hexdigest()),
            "ids_shape": np.asarray(ids.shape, dtype=np.int64),
            "layer": np.asarray(adapter.geometry.layer, dtype=np.int64),
            "geometry": np.asarray(json.dumps(dataclasses.asdict(adapter.geometry), sort_keys=True))}


def _assert_record_of(stats, adapter, ids) -> None:
    record = _record_of(adapter, ids)
    assert str(stats["ids_sha256"]) == str(record["ids_sha256"])
    assert stats["ids_shape"].tolist() == list(ids.shape)
    assert int(stats["layer"]) == adapter.geometry.layer
    assert json.loads(str(stats["geometry"])) == json.loads(str(record["geometry"]))


def _file(path) -> dict[str, np.ndarray]:
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def _same(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)


@pytest.fixture()
def precision_sandbox():
    """Lets a test change torch's process-wide float32 precision and puts it back (through torch's
    own snapshot of its settings where it has one)."""
    snapshot = getattr(torch.backends, "_get_fp32_precision_state", None)
    state = snapshot() if snapshot is not None else torch.get_float32_matmul_precision()
    yield
    if snapshot is not None:
        torch.backends._set_fp32_precision_state(state)
    else:
        torch.set_float32_matmul_precision(state)


def test_the_same_ids_are_loaded_not_computed_again(tmp_path, tiny_qwen, computed, capsys):
    adapter = make_adapter(tiny_qwen, 1)
    ids = _ids(0)
    path = tmp_path / "stats" / "xstats.npz"
    first = measure.load_or_compute_xstats(path, tiny_qwen, adapter, ids, batch=4)
    assert computed == [(1, (6, 32))]
    assert set(first) == {"mean", "cov", "n", *RECORD} and _same(_file(path), first)
    _assert_stats_of(first, tiny_qwen, adapter, ids)
    _assert_record_of(first, adapter, ids)
    capsys.readouterr()
    # the same token ids as another tensor, of another integer dtype, with another batch size and a
    # fresh adapter of the same layer: the file is used as it is
    mtime = path.stat().st_mtime_ns
    for same_ids, batch, same_adapter in ((ids.clone(), 4, adapter),
                                          (ids.to(torch.int32), 2, make_adapter(tiny_qwen, 1))):
        again = measure.load_or_compute_xstats(path, tiny_qwen, same_adapter, same_ids, batch=batch)
        assert computed == [(1, (6, 32))] and _same(again, first)
    assert path.stat().st_mtime_ns == mtime and capsys.readouterr().out == ""


def test_other_ids_another_cut_another_layer_or_geometry_are_computed_again(tmp_path, tiny_qwen, tiny_neox,
                                                                            computed, capsys):
    path = tmp_path / "xstats.npz"
    qwen1, qwen2, neox2 = make_adapter(tiny_qwen, 1), make_adapter(tiny_qwen, 2), make_adapter(tiny_neox, 2)
    ids0, ids1 = _ids(0), _ids(1)
    measure.load_or_compute_xstats(path, tiny_qwen, qwen1, ids0)
    capsys.readouterr()
    sha = {name: hashlib.sha256(t.numpy().astype(np.int64).tobytes()).hexdigest()[:12]
           for name, t in (("ids0", ids0), ("ids1", ids1))}
    steps = [  # (model, adapter, ids, what the log line must say, what it must not say)
        (tiny_qwen, qwen1, ids1, [f"token ids with SHA-256 {sha['ids0']}... on file, {sha['ids1']}... now"],
         ["shape", "layer", "geometry"]),
        # the same tokens in the same order, cut into sequences of another length: other positions
        (tiny_qwen, qwen1, ids1.reshape(12, 16), ["token ids of shape [6, 32] on file, [12, 16] now"],
         ["SHA-256", "layer", "geometry"]),
        (tiny_qwen, qwen2, ids1.reshape(12, 16), ["layer 1 on file, 2 now"], ["SHA-256", "shape", "geometry"]),
        (tiny_neox, neox2, ids1.reshape(12, 16), ["geometry: ", "arch 'qwen3' on file, 'gpt_neox' now",
                                                  "rotary_dims 16 on file, 4 now"], ["SHA-256", "shape", "layer "]),
    ]
    previous = _file(path)
    for i, (model, adapter, ids, says, not_says) in enumerate(steps):
        stats = measure.load_or_compute_xstats(path, model, adapter, ids)
        assert len(computed) == i + 2 and computed[-1] == (adapter.geometry.layer, tuple(ids.shape))
        out = capsys.readouterr().out
        head = f"layer-input statistics in {path} are computed again: "
        assert out.count("\n") == 1 and head in out
        why = out.split(head, 1)[1]
        assert all(s in why for s in says) and not any(s in why for s in not_says), why
        _assert_stats_of(stats, model, adapter, ids)
        _assert_record_of(stats, adapter, ids)
        assert _same(_file(path), stats)  # overwritten
        assert not np.allclose(stats["mean"], previous["mean"])  # and the statistics did change
        previous = stats
        assert _same(measure.load_or_compute_xstats(path, model, adapter, ids), stats)  # then used as it is
        assert len(computed) == i + 2 and capsys.readouterr().out == ""


@pytest.mark.parametrize("kept", [("mean", "cov", "n"), ("mean", "n", *RECORD)], ids=["old format", "incomplete"])
def test_a_file_without_its_record_or_incomplete_is_computed_again(kept, tmp_path, tiny_neox, computed, capsys):
    """A file as written before the record was kept (or one that lost an array) holds numbers of
    unknown origin: here deliberately wrong ones, which must not come back."""
    adapter = make_adapter(tiny_neox, 1)
    ids = _ids(0)
    d = adapter.geometry.d_model
    planted = {"mean": np.full(d, 0.5), "cov": np.eye(d), "n": np.asarray(ids.numel()),
               **_record_of(adapter, ids)}
    path = tmp_path / "xstats.npz"
    atomic_save_npz(path, **{k: planted[k] for k in kept})
    stats = measure.load_or_compute_xstats(path, tiny_neox, adapter, ids)
    assert computed == [(1, (6, 32))]
    out = capsys.readouterr().out
    missing = [k for k in ("mean", "cov", "n", *RECORD) if k not in kept]
    assert f"are computed again: the file lacks {', '.join(missing)}" in out
    _assert_stats_of(stats, tiny_neox, adapter, ids)
    _assert_record_of(stats, adapter, ids)
    assert _same(_file(path), stats)
    assert _same(measure.load_or_compute_xstats(path, tiny_neox, adapter, ids), stats) and len(computed) == 1


def test_what_the_callers_read_is_there(tmp_path, tiny_qwen):
    """``decompose`` and ``subspace`` read ``mean``, ``cov`` and ``n`` of the returned arrays and
    the SHA-256 of the file; both stay as they were for a file that is used as it is."""
    from dauerfeuer.utils import sha256_file

    adapter = make_adapter(tiny_qwen, 1)
    ids = _ids(0)
    path = tmp_path / "xstats.npz"
    xs = measure.load_or_compute_xstats(path, tiny_qwen, adapter, ids)
    d = adapter.geometry.d_model
    assert np.asarray(xs["mean"], dtype=np.float64).shape == (d,) and int(xs["n"]) == ids.numel()
    assert torch.from_numpy(np.asarray(xs["cov"], dtype=np.float64)).shape == (d, d)
    digest = sha256_file(path)
    assert _same(measure.load_or_compute_xstats(path, tiny_qwen, adapter, ids), xs) and sha256_file(path) == digest


def _bf16_products_on_cpu() -> bool:
    """Whether float32 matrix products on this CPU run in bfloat16 under the settings in force
    (a product of 256 x 256 standard normal matrices: about 4e-5 off the float64 product in IEEE
    float32, about 0.2 in bfloat16)."""
    gen = torch.Generator().manual_seed(0)
    a, b = torch.randn(256, 256, generator=gen), torch.randn(256, 256, generator=gen)
    return float((a @ b - (a.double() @ b.double()).float()).abs().max()) > 1e-2


@contextlib.contextmanager
def _precision_medium():
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("medium")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(previous)


REDUCED = {  # what a caller may have set when it asks for the statistics (subspace asks outside any measurement)
    "precision medium": _precision_medium,
    "autocast bfloat16": lambda: torch.autocast("cpu", dtype=torch.bfloat16),
}


@pytest.mark.parametrize("reduced", list(REDUCED))
def test_statistics_come_from_ieee_float32_products_whatever_the_caller_set(reduced, tmp_path, tiny_qwen, tiny_neox,
                                                                           computed, precision_sandbox):
    """The known answer: the statistics computed under the default float32 settings (IEEE
    products), bit for bit, also when the caller has set the precision "medium" (oneDNN then
    multiplies in bfloat16 on CPU: relative deviations of about 5e-3 in mean and covariance) or
    runs inside autocast.  The caller's setting is in force again afterwards, and a later call
    under the default settings uses the file as it is."""
    for name, model in (("qwen", tiny_qwen), ("neox", tiny_neox)):
        adapter = make_adapter(model, 2)
        ids = _ids(0)
        path = tmp_path / f"{name}.npz"
        reference = measure.compute_xstats(model, adapter, ids)
        with REDUCED[reduced]():
            bf16 = _bf16_products_on_cpu()
            if bf16:  # the setting does reduce the precision here: computed under it, the statistics differ
                assert not np.allclose(measure.compute_xstats(model, adapter, ids)["cov"], reference["cov"], rtol=1e-4)
            stats = measure.load_or_compute_xstats(path, model, adapter, ids)
            assert _bf16_products_on_cpu() == bf16  # in force again
        assert reduced == "precision medium" or bf16  # autocast multiplies in bfloat16 on every CPU
        for key in ("mean", "cov", "n"):
            assert np.array_equal(stats[key], reference[key]), (name, key)
        _assert_record_of(stats, adapter, ids)
        calls = len(computed)
        assert _same(measure.load_or_compute_xstats(path, model, adapter, ids), stats) and len(computed) == calls


def _npy(array: np.ndarray) -> bytes:
    """One array as an npy file (what ``np.save`` writes)."""
    buf = io.BytesIO()
    np.save(buf, array)
    return buf.getvalue()


def _zip_of_raw_bytes(arrays: dict[str, np.ndarray]) -> bytes:
    """An npz-like archive whose members are not npy files (numpy hands them out as raw bytes)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for key, value in arrays.items():
            z.writestr(f"{key}.npy", np.asarray(value).tobytes())
    return buf.getvalue()


def _flipped(raw: bytes, at: int, n: int = 16) -> bytes:
    return raw[:at] + bytes(b ^ 0x5A for b in raw[at:at + n]) + raw[at + n:]


DAMAGES = {  # what the file holds instead of the archive written before, and how the log line names the error
    "truncated": (lambda raw, stats: raw[: len(raw) // 2], ("BadZipFile",)),
    "empty": (lambda raw, stats: b"", ("EOFError",)),
    "not an archive": (lambda raw, stats: b"layer-input statistics\n" * 8, ("ValueError",)),
    # compressed data changed in the middle: the CRC check or zlib notices it
    "corrupted data": (lambda raw, stats: _flipped(raw, len(raw) // 2), ("BadZipFile", "(error: ")),
    "a single array": (lambda raw, stats: _npy(stats["cov"]), ("a single array, not an npz archive",)),
    "raw bytes": (lambda raw, stats: _zip_of_raw_bytes(stats), ("as raw bytes, not as arrays",)),
}


@pytest.mark.parametrize("damage", list(DAMAGES))
def test_a_file_that_cannot_be_read_is_computed_again(damage, tmp_path, tiny_qwen, computed, capsys):
    """A statistics file left truncated or empty (an interrupted copy of a run root, a full disk)
    or replaced by something that is not an npz archive of arrays is computed again and
    overwritten, with a log line saying why."""
    adapter = make_adapter(tiny_qwen, 1)
    ids = _ids(0)
    path = tmp_path / "xstats.npz"
    first = measure.load_or_compute_xstats(path, tiny_qwen, adapter, ids)
    capsys.readouterr()
    make, errors = DAMAGES[damage]
    path.write_bytes(make(path.read_bytes(), first))
    stats = measure.load_or_compute_xstats(path, tiny_qwen, adapter, ids)
    assert len(computed) == 2
    out = capsys.readouterr().out
    assert out.count("\n") == 1 and f"{path} are computed again: the file cannot be read (" in out, out
    assert any(error in out for error in errors), out
    _assert_stats_of(stats, tiny_qwen, adapter, ids)
    _assert_record_of(stats, adapter, ids)
    assert _same(_file(path), stats) and _same(stats, first)
    assert _same(measure.load_or_compute_xstats(path, tiny_qwen, adapter, ids), stats) and len(computed) == 2
