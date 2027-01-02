"""Exercise the mounted-Drive workflow without any remote service or accelerator."""

from hashlib import sha256
from pathlib import Path
import subprocess
from zipfile import ZipFile

import pytest

from dauerfeuer import zug_archive, zug_training_inputs as inputs
from dauerfeuer.utils import read_json, write_json
from scripts import zug_cache as cache, zug_colab as colab, zug_drive as search
from test_zug_archive import _fixture as tiny_archive


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    content = tmp_path / "content"
    drive = content / "drive"
    my = drive / "MyDrive"
    my.mkdir(parents=True)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "empty"))
    for key in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        monkeypatch.delenv(key, raising=False)
    return content, drive, my


def sources(dest, monkeypatch):
    for i, name in enumerate(cache.DATA_SHA):
        payload = f"split {i}".encode()
        digest = sha256(payload).hexdigest()
        monkeypatch.setitem(cache.DATA_SHA, name, digest)
        monkeypatch.setitem(cache.DATA_SIZE, name, len(payload))
        path = (dest / "nested" / name if i == 0 else
                dest / "hub" / "datasets--monology--pile-uncopyrighted" / "blobs" / digest)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    (dest / "hub/models--EleutherAI--pythia-410m").mkdir()


def test_recursive_discovery_with_duplicates_and_shared_drive(workspace, monkeypatch, tmp_path):
    content, drive, my = workspace
    store = colab.Storage(content, drive)
    grid = my / "Projekte" / "Studie" / "sicherung"
    grid.mkdir(parents=True)
    archive = tiny_archive(tmp_path, monkeypatch)
    (grid / search.ARCHIVE).write_bytes(b"x" * archive.stat().st_size)
    archive.rename(grid / "alternative.tgz")
    (my / "val.jsonl.zst").write_bytes(b"wrong!!")
    shared = drive / "Shareddrives" / "Forschung"
    sources(shared, monkeypatch)
    root, models = search.discover([my, drive / "Shareddrives"], store.out, store.cache, [store.saved])
    assert (shared / "hub") in models
    assert root == store.root / "hauptarchiv"
    assert len((store.root / "hauptdateien.sha256").read_text().splitlines()) == 70
    for name in cache.DATA_SHA:
        assert sha256(cache.dataset_path(store.cache, name).read_bytes()).hexdigest() == cache.DATA_SHA[name]
    assert (my / "val.jsonl.zst").read_bytes() == b"wrong!!"
    assert not (root / "escaped").exists()


@pytest.mark.parametrize("pool", ["data", "pools_ohne_training"])
def test_unpacked_and_incomplete_trees(workspace, monkeypatch, pool):
    content, _, my = workspace
    folder = my / "verschachtelt" / "df_out_c"
    for name in zug_archive.filenames():
        file = folder / name.replace("pools_ohne_training/", pool + "/")
        file.parent.mkdir(parents=True, exist_ok=True)
        file.touch()
        if name.endswith("manifest.json"):
            manifest = file
            write_json(file, {"content_sha256": read_json(inputs.HEADS)["pool_sha256"]})
    sources(my, monkeypatch)
    seen = []
    monkeypatch.setattr(search, "_check_seed", lambda paths, cfg, seed, manifest: seen.append(seed))
    out = content / "OUT"
    cache_dir = out / colab.SUB / "local-hub"
    assert not search._is_grid(folder) and not seen
    write_json(manifest, {"content_sha256": inputs.core_pool_hashes()})
    result, _ = search.discover([my], out, cache_dir)
    assert result == folder and seen == [0, 1, 2]
    (folder / "runs/pythia410m_core/seed1/arms/A2/meta.json").unlink()
    with pytest.raises(FileNotFoundError, match="Hauptraster"):
        search.discover([my], out, cache_dir)


def fake_pc(store):
    write_json(store.root / "pc/full3_0.json", {"seed": 0})
    for name in colab.PC:
        write_json(store.root / name, {"pending": {}, "pc_devices": {"cpu": 35, "cuda": 35}})
    store.save()


def test_one_click_includes_controls_and_resume(workspace, tmp_path, monkeypatch):
    content, drive, my = workspace
    sources(my, monkeypatch)
    tiny_archive(tmp_path, monkeypatch).rename(my / search.ARCHIVE)
    calls = []

    def fake_run(store, module, *args):
        calls.append((module, *args))
        if module == "zug_cpu":
            fake_pc(store)
        elif module == "zug_training":
            assert (store.root / "hauptdateien.sha256").exists()
            write_json(store.root / "training_inputs.json", {})
        elif module == "zug":
            for name in (*colab.BENCH, *colab.RESULTS, *colab.PINNED[2:]):
                write_json(store.root / name, {"stage": "test"})
        store.save()

    monkeypatch.setattr(colab, "stage_model", lambda cache_dir, models: calls.append(("model",)))
    monkeypatch.setattr(colab, "_run", fake_run)
    colab.run(content, drive, "NVIDIA A100")
    assert [c[0] for c in calls] == ["zug_cpu", "model", "zug_training", "zug"]
    assert calls[0][1:] == ("--complete-on", "cuda")
    assert calls[2][1:3] == ("prepare-data", "--grid-root")
    assert calls[3][1:4] == ("--part", "both", "--grid-root")
    saved = my / colab.RUN / colab.SUB
    with ZipFile(saved / "punkt-und-zug-alle.zip") as z:
        assert set(z.namelist()) == set(colab.PC + colab.BENCH + colab.PINNED + colab.RESULTS)
    resumed = colab.Storage(tmp_path / "new-vm", drive)
    assert (resumed.root / "pc/full3_0.json").exists()
    assert (resumed.root / colab.BENCH[0]).exists()
    assert (resumed.root / "lauf_zug.json").exists()
    write_json(resumed.root / "training_inputs.json", {"modified": True})
    with pytest.raises(ValueError, match="Eingaben"):
        resumed.save()
    assert read_json(saved / "training_inputs.json") == {}


@pytest.mark.parametrize("gpu", ["T4", "A100"])
def test_no_pythia_without_correct_device_and_sources(workspace, monkeypatch, gpu):
    content, drive, my = workspace

    def only_pc(store, module, *args):
        assert module == "zug_cpu"
        fake_pc(store)

    monkeypatch.setattr(colab, "_run", only_pc)
    monkeypatch.setattr(colab, "stage_model", lambda *args: pytest.fail("No model without inputs"))
    failure = RuntimeError if gpu == "T4" else FileNotFoundError
    with pytest.raises(failure, match="A100" if gpu == "T4" else "val.jsonl.zst"):
        colab.run(content, drive, gpu)
    assert (my / colab.RUN / colab.SUB / "punkt-und-zug-teil1.zip").is_file()


def test_child_uses_local_cache_and_stops_on_failure(workspace, monkeypatch):
    content, drive, _ = workspace
    store = colab.Storage(content, drive)
    monkeypatch.setenv("DAUERFEUER_DATA_ROOT", "unwanted")

    class Child:
        def __init__(self, cmd, env):
            assert "DAUERFEUER_DATA_ROOT" not in env
            assert env["HF_HUB_OFFLINE"] == "1"
            assert Path(env["HF_HUB_CACHE"]) == store.cache
            assert cmd[-1] == store.out

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def wait(self, timeout):
            return 1

    monkeypatch.setattr(subprocess, "Popen", Child)
    with pytest.raises(subprocess.CalledProcessError):
        colab._run(store, "zug")


def test_drive_shortcut_cycle_and_outside_links(workspace, monkeypatch, tmp_path):
    content, drive, my = workspace
    shared = drive / ".shortcut-targets-by-id" / "opaque" / "shared"
    sources(shared, monkeypatch)
    (my / "Daten").symlink_to(shared, target_is_directory=True)
    (shared / "back").symlink_to(my, target_is_directory=True)
    hidden = tmp_path / "other"
    hidden.mkdir()
    (my / "outside").symlink_to(hidden, target_is_directory=True)
    paths = [p.resolve() for p, _ in search._folders([my], [], [])]
    assert shared in paths and hidden not in paths and paths.count(my) == 1
    assert len(paths) == len(set(paths))


def test_grid_before_download_and_local_split_preserved(workspace, monkeypatch, tmp_path):
    content, drive, my = workspace
    store = colab.Storage(content, drive)
    calls = []
    monkeypatch.setattr(cache, "download_split", lambda *args: calls.append(args))
    saved = store.saved / "cache"
    with pytest.raises(FileNotFoundError, match="Hauptraster") as err:
        search.discover([my], store.out, store.cache, download_cache=saved)
    assert not calls and "val.jsonl.zst" not in str(err.value)
    tiny_archive(tmp_path, monkeypatch).rename(my / search.ARCHIVE)
    sources(my, monkeypatch)
    (my / "nested/val.jsonl.zst").unlink()
    with pytest.raises(FileNotFoundError, match="val.jsonl.zst"):
        search.discover([my], store.out, store.cache)
    assert not calls
    search.discover([my], store.out, store.cache, download_cache=saved)
    assert calls == [("val.jsonl.zst", store.cache, saved)]


def test_finished_braille_is_verified_and_skipped(workspace, monkeypatch):
    content, drive, my = workspace
    store = colab.Storage(content, drive)
    ref = colab.cpu_result()
    for name in colab.PC:
        path = store.saved / name
        path.write_bytes(b"fixture")
    seeds = store.saved / "teil1_seeds.json"
    from dauerfeuer.zug_pc import ARMS
    write_json(seeds, {arm: [dict(seed=i, arm=arm) for i in range(5)] for arm in ARMS})
    write_json(store.saved / "teil1.json", dict(ref, pending={}, source_sha256=ref["seeds_sha256"],
                                                seeds_sha256=colab.sha256_file(seeds)))
    assert store.restore_braille()
    assert (store.root / seeds.name).read_bytes() == seeds.read_bytes()
    monkeypatch.setattr(colab, "_run", lambda *a: pytest.fail("Braille may not run again"))
    with pytest.raises(FileNotFoundError, match="Hauptraster"):
        colab.run(content, drive, "A100", allow_pile_download=True)
    seeds.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Braille"):
        store.restore_braille()
