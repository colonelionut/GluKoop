"""Tests for Stage 2c: job identities and their files."""

import json
from dataclasses import asdict, fields, replace
from pathlib import Path

import numpy as np
import pytest

from glukoop import runner
from glukoop.patients import load_patients
from glukoop.runner import Job, jobs, run_all, run_job
from glukoop.simulate import job_inputs, simulate

ROOT = Path("out")
BASE = Job(
    simulator="S2008",
    level=0,
    noise_scale=1.0,
    patient_index=3,
    replicate=0,
    days=29,
    seed=0,
)
# One change per field, each of the field's own type.
CHANGED = {
    "simulator": "hovorka",
    "level": 1,
    "noise_scale": 2.0,
    "patient_index": 4,
    "replicate": 1,
    "days": 2,
    "seed": 1,
}


def test_every_field_is_changed():
    assert set(CHANGED) == {f.name for f in fields(Job)}


def test_paths_are_unique():
    variants = [BASE] + [replace(BASE, **{k: v}) for k, v in CHANGED.items()]
    paths = [job.path(ROOT) for job in variants]
    assert len(set(paths)) == len(variants) == 8


def test_same_job_same_path():
    again = Job("S2008", 0, 1.0, 3, 0, 29, 0)
    assert again == BASE
    assert again.path(ROOT) == BASE.path(ROOT)


def test_name_golden_value():
    assert BASE.name == "S2008_L0_n1_p03_r00_d29_s0"


def test_int_and_float_noise_scale_give_the_same_name():
    assert replace(BASE, noise_scale=1).name == BASE.name


def test_path_is_a_path_under_root():
    path = BASE.path("out")
    assert isinstance(path, Path)
    assert path.parent == ROOT
    assert path.suffix == ".npz"


# One short simulation, shared by the run_job tests: a day takes ~3 s.
SHORT = replace(BASE, days=1)


@pytest.fixture(scope="module")
def done(tmp_path_factory):
    root = tmp_path_factory.mktemp("runs")
    return root, run_job(SHORT, root)


def test_run_job_writes_its_path_and_nothing_else(done):
    root, path = done
    assert path == SHORT.path(root)
    assert list(root.iterdir()) == [path]  # no temporary file left


def test_run_job_matches_a_direct_simulation(done):
    _, path = done
    carbs, noise = job_inputs(
        SHORT.seed, SHORT.patient_index, SHORT.replicate, SHORT.days
    )
    patient = load_patients()[SHORT.patient_index]
    out = simulate(patient, carbs, noise, SHORT.noise_scale)
    with np.load(path, allow_pickle=False) as data:
        assert set(data.files) == set(out) | {"meta"}
        for key, values in out.items():
            np.testing.assert_array_equal(data[key], values)


def test_metadata_is_readable_without_pickle(done):
    _, path = done
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(data["meta"].item())
    assert meta["job"] == asdict(SHORT)
    assert set(meta["versions"]) == {"simglucose", "numpy", "scipy"}
    assert meta["commit"]
    assert "dirty" in meta


def test_run_job_skips_a_finished_job(done, monkeypatch):
    root, path = done
    before = path.stat().st_mtime_ns

    def fail(*args, **kwargs):
        raise AssertionError("a finished job was simulated again")

    monkeypatch.setattr(runner, "simulate", fail)
    assert run_job(SHORT, root) == path
    assert path.stat().st_mtime_ns == before


def test_run_job_refuses_an_unsupported_setting(tmp_path):
    with pytest.raises(ValueError):
        run_job(replace(SHORT, simulator="hovorka"), tmp_path)
    assert not any(tmp_path.iterdir())


def test_primary_grid():
    grid = list(jobs())
    assert len(grid) == 180
    assert all(job.replicate == 0 for job in grid[:30])
    assert len({job.name for job in grid}) == 180


def test_crash_leaves_no_file(tmp_path, monkeypatch):
    def crash(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(runner.np, "savez", crash)
    with pytest.raises(OSError, match="disk full"):
        run_job(SHORT, tmp_path)
    assert not list(tmp_path.glob("*.tmp"))
    assert not SHORT.path(tmp_path).exists()


def test_stale_tmp_is_ignored(tmp_path):
    stale = SHORT.path(tmp_path).with_suffix(".npz.123.tmp")
    stale.write_bytes(b"left by a killed worker")
    path = run_job(SHORT, tmp_path)
    assert path.exists()
    with np.load(path, allow_pickle=False) as data:
        assert "meta" in data.files


def test_one_and_two_workers_give_identical_files(tmp_path):
    grid = list(jobs(replicates=[0], patient_indices=[0, 1], days=1))
    one, two = tmp_path / "one", tmp_path / "two"
    assert run_all(grid, one, workers=1) == []
    assert run_all(grid, two, workers=2) == []
    for job in grid:
        with (
            np.load(job.path(one), allow_pickle=False) as a,
            np.load(job.path(two), allow_pickle=False) as b,
        ):
            assert a.files == b.files
            for key in a.files:
                np.testing.assert_array_equal(a[key], b[key])


def test_a_failed_job_does_not_stop_the_others(tmp_path):
    bad = replace(SHORT, simulator="hovorka")
    failed = run_all([SHORT, bad], tmp_path, workers=1)
    assert [job for job, _ in failed] == [bad]
    assert isinstance(failed[0][1], ValueError)
    assert SHORT.path(tmp_path).exists()
