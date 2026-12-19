"""Tests for the train/lockbox split and its access rules (Stage 3).

Everything runs on fake files in tmp_path: no test creates or reads
anything under the real data/, and none touches replicates 1-5 there.
"""

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest

from glukoop import data
from glukoop.data import (
    SIGNALS,
    SPLIT,
    TOTAL,
    identical_days,
    load_development,
    load_train,
    open_lockbox,
    split_file,
)
from glukoop.runner import Job
from glukoop.simulate import STEPS_PER_DAY as S

R0 = Job("S2008", 0, 1, patient_index=4, replicate=0, days=29, seed=0)
R1 = replace(R0, replicate=1)
REAL_LOAD = np.load


def fake_raw(tmp_path, job, seed=0):
    """A 29-day raw file of job under tmp_path/raw; returns its signals."""
    rng = np.random.default_rng(seed)
    signals = {key: rng.uniform(0, 100, TOTAL) for key in SIGNALS}
    meta = {"job": asdict(job), "commit": "abc", "dirty": False}
    data._write(job.path(tmp_path / "raw"), signals, meta)
    return signals


def split(tmp_path, job, seed=0):
    signals = fake_raw(tmp_path, job, seed)
    digest = split_file(job, raw=tmp_path / "raw", root=tmp_path / "data")
    return signals, digest


@pytest.fixture
def lockbox(tmp_path):
    """Two official jobs split under tmp_path, with their manifest."""
    jobs = [R1, replace(R1, patient_index=5)]
    lines = []
    for i, job in enumerate(jobs):
        _, digest = split(tmp_path, job, seed=i)
        lines.append(f"{digest}  lockbox/{job.name}.npz\n")
    manifest = tmp_path / "lockbox.sha256"
    manifest.write_text("".join(sorted(lines)))
    paths = {
        "root": tmp_path / "data",
        "manifest": manifest,
        "log": tmp_path / "access.log",
    }
    return jobs, paths


@pytest.fixture
def unfrozen(monkeypatch):
    monkeypatch.setattr(data, "frozen", lambda: False)


@pytest.fixture
def is_frozen(monkeypatch):
    monkeypatch.setattr(data, "frozen", lambda: True)


def log_lines(paths):
    return paths["log"].read_text().splitlines()


# 1-4: split_file


def test_split_file(tmp_path):
    signals, digest = split(tmp_path, R0)
    root = tmp_path / "data"
    train, train_meta = data._read(R0.path(root / "train"))
    test, test_meta = data._read(R0.path(root / "lockbox"))
    for key in SIGNALS:
        assert train[key].shape == (SPLIT,) == (22 * S,)
        assert test[key].shape == (TOTAL - SPLIT,) == (7 * S,)
        np.testing.assert_array_equal(
            np.concatenate([train[key], test[key]]), signals[key]
        )
    assert (train_meta["part"], train_meta["steps"]) == ("train", [0, SPLIT])
    assert (test_meta["part"], test_meta["steps"]) == (
        "lockbox",
        [SPLIT, TOTAL],
    )
    assert train_meta["job"] == asdict(R0) and train_meta["commit"] == "abc"
    assert digest == data._sha256(R0.path(root / "lockbox"))


def test_rerun_does_not_rewrite(tmp_path):
    _, first = split(tmp_path, R0)
    root = tmp_path / "data"
    paths = [R0.path(root / part) for part in ("train", "lockbox")]
    times = [p.stat().st_mtime_ns for p in paths]
    again = split_file(R0, raw=tmp_path / "raw", root=root)
    assert again == first
    assert [p.stat().st_mtime_ns for p in paths] == times


def test_identical_day_is_rejected(tmp_path):
    signals = fake_raw(tmp_path, R0)
    carbs = signals["carbs"]
    carbs[25 * S : 26 * S] = carbs[3 * S : 4 * S]
    with pytest.raises(ValueError, match=r"25 .*\b3\b"):
        identical_days(signals)
    data._write(R0.path(tmp_path / "raw"), signals, {"job": asdict(R0)})
    with pytest.raises(ValueError, match="25"):
        split_file(R0, raw=tmp_path / "raw", root=tmp_path / "data")
    assert not (tmp_path / "data").exists()


def test_distinct_days_pass(tmp_path):
    identical_days(fake_raw(tmp_path, R0))


def test_file_of_another_job(tmp_path):
    fake_raw(tmp_path, R0)
    other = replace(R0, patient_index=7)
    (tmp_path / "raw" / f"{R0.name}.npz").rename(other.path(tmp_path / "raw"))
    with pytest.raises(ValueError, match="not of"):
        split_file(other, raw=tmp_path / "raw", root=tmp_path / "data")


# 5-6: loading for training and development


def test_load_train_does_not_touch_lockbox(tmp_path, monkeypatch):
    signals, _ = split(tmp_path, R1)

    def guarded(path, *args, **kwargs):
        # The parent folder, not the whole path: tmp_path has the test name.
        if Path(path).parent.name == "lockbox":
            raise AssertionError(f"lockbox read: {path}")
        return REAL_LOAD(path, *args, **kwargs)

    monkeypatch.setattr(np, "load", guarded)
    train, meta = load_train(R1, root=tmp_path / "data")
    assert meta["part"] == "train"
    for key in SIGNALS:
        np.testing.assert_array_equal(train[key], signals[key][:SPLIT])


def test_load_development(tmp_path):
    signals, _ = split(tmp_path, R0)
    whole, meta = load_development(R0, root=tmp_path / "data")
    assert meta["steps"] == [0, TOTAL] and "part" not in meta
    for key in SIGNALS:
        assert whole[key].shape == (29 * S,)
        np.testing.assert_array_equal(whole[key], signals[key])
    split(tmp_path, R1)
    with pytest.raises(ValueError, match="replicate 0"):
        load_development(R1, root=tmp_path / "data")


# 7-12: opening the lockbox


def test_open_without_freeze(lockbox, unfrozen):
    jobs, paths = lockbox
    with pytest.raises(PermissionError, match="not frozen"):
        open_lockbox(jobs, "final evaluation", **paths)
    assert not paths["log"].exists()


def test_open_development_replicate(tmp_path, lockbox, is_frozen):
    jobs, paths = lockbox
    _, digest = split(tmp_path, R0)
    # r00 in the manifest too, so only the replicate rule can refuse it.
    with open(paths["manifest"], "a") as f:
        f.write(f"{digest}  lockbox/{R0.name}.npz\n")
    for asked in ([R0], [*jobs, R0], []):
        with pytest.raises(PermissionError, match="official replicates"):
            open_lockbox(asked, "final evaluation", **paths)
    assert not paths["log"].exists()


def test_wrong_hash(lockbox, is_frozen):
    jobs, paths = lockbox
    text = paths["manifest"].read_text()
    flipped = "1" if text[0] != "1" else "2"
    paths["manifest"].write_text(flipped + text[1:])
    with pytest.raises(PermissionError, match="does not match"):
        open_lockbox(jobs, "final evaluation", **paths)
    assert not paths["log"].exists()


def test_job_missing_from_manifest(lockbox, is_frozen):
    jobs, paths = lockbox
    lines = paths["manifest"].read_text().splitlines(keepends=True)
    paths["manifest"].write_text(lines[0])
    with pytest.raises(PermissionError):
        open_lockbox(jobs, "final evaluation", **paths)
    assert not paths["log"].exists()


def test_open_once(tmp_path, lockbox, is_frozen):
    jobs, paths = lockbox
    out = open_lockbox(jobs, "final evaluation", **paths)
    assert set(out) == set(jobs)
    for i, job in enumerate(jobs):
        rng = np.random.default_rng(i)  # the same draws as fake_raw
        expected = {key: rng.uniform(0, 100, TOTAL) for key in SIGNALS}
        signals, meta = out[job]
        assert meta["job"] == asdict(job) and meta["steps"] == [0, TOTAL]
        for key in SIGNALS:
            np.testing.assert_array_equal(signals[key], expected[key])

    (line,) = log_lines(paths)
    entry = json.loads(line)
    assert set(entry) == {
        "time",
        "commit",
        "freeze_commit",
        "reason",
        "jobs",
        "sha256_of_job_list",
    }
    assert entry["reason"] == "final evaluation" and entry["jobs"] == 2
    assert entry["time"].endswith("+00:00")

    # 11: a second opening is refused and leaves the log as it was.
    with pytest.raises(PermissionError, match="already opened"):
        open_lockbox(jobs, "again", **paths)
    assert log_lines(paths) == [line]


def test_logged_before_reading(lockbox, is_frozen, monkeypatch):
    jobs, paths = lockbox

    def broken(*args, **kwargs):
        raise OSError("disk failure")

    monkeypatch.setattr(np, "load", broken)
    with pytest.raises(OSError, match="disk failure"):
        open_lockbox(jobs, "final evaluation", **paths)
    assert len(log_lines(paths)) == 1


def test_reason_required(lockbox, is_frozen):
    jobs, paths = lockbox
    with pytest.raises(ValueError):
        open_lockbox(jobs, "  ", **paths)
    assert not paths["log"].exists()


def test_split_read_back_is_checked(tmp_path, monkeypatch):
    fake_raw(tmp_path, R0)
    real = data._read_part

    def corrupted(job, root, part):
        signals, meta = real(job, root, part)
        if part == "lockbox":
            signals["cgm"] = signals["cgm"].copy()
            signals["cgm"][100] += 1.0
        return signals, meta

    monkeypatch.setattr(data, "_read_part", corrupted)
    with pytest.raises(AssertionError, match="cgm"):
        split_file(R0, raw=tmp_path / "raw", root=tmp_path / "data")


# 13: atomic writes


def test_atomic_write(tmp_path, monkeypatch):
    fake_raw(tmp_path, R0)

    def broken(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(np, "savez", broken)
    with pytest.raises(OSError, match="disk full"):
        split_file(R0, raw=tmp_path / "raw", root=tmp_path / "data")
    left = [p for p in (tmp_path / "data").rglob("*") if p.is_file()]
    assert left == []


def test_frozen_is_false_here():
    """This repository has no protocol-freeze tag yet."""
    if data.runner.git("tag", "-l", data.FREEZE_TAG):
        pytest.skip("the freeze tag exists")
    assert data.frozen() is False
