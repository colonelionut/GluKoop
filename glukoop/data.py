"""Stage 3: the train/lockbox split of the simulation files, and their loading.

On disk::

    data/raw/primary/<name>.npz      the 29-day originals (split_file only)
    data/primary/train/<name>.npz    steps [0, 22S): 21 training days + embargo
    data/primary/lockbox/<name>.npz  steps [22S, 29S): the test days
    docs/lockbox.sha256              hashes of the lockbox files (in git)
    docs/lockbox_access.log          one JSON line per opening (in git)

Training and tuning code use load_train only. load_development reads the
whole series of the development replicate (seed 0, replicate 0). Only the
Stage 6 script calls open_lockbox, which logs the opening before it reads.

This module computes no IOB/COB, normalizes nothing and cuts no d-day
windows (that is splits.py).
"""

import hashlib
import json
import os
import subprocess
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from glukoop import runner
from glukoop.simulate import STEPS_PER_DAY
from glukoop.splits import TEST_END, TEST_START

SPLIT = TEST_START  # 22 S: first lockbox step
TOTAL = TEST_END  # 29 S: length of a simulation
SIGNALS = ("gp", "gsc", "cgm", "insulin", "carbs", "rescue")
DATA = Path("data/primary")
RAW = Path("data/raw/primary")
MANIFEST = Path("docs/lockbox.sha256")
ACCESS_LOG = Path("docs/lockbox_access.log")
FREEZE_TAG = "protocol-freeze"
PARTS = {"train": (0, SPLIT), "lockbox": (SPLIT, TOTAL)}
TEST_DAY_INDICES = range(SPLIT // STEPS_PER_DAY, TOTAL // STEPS_PER_DAY)


def _read(path):
    """All arrays of a file, read into memory, and its metadata."""
    with np.load(path, allow_pickle=False) as data:
        signals = {k: data[k] for k in data.files if k != "meta"}
        meta = json.loads(data["meta"].item())
    return signals, meta


def _check(signals, meta, job, steps):
    """The file belongs to job and has every signal, each of length steps."""
    if meta.get("job") != asdict(job):
        raise ValueError(f"file of {meta.get('job')}, not of {job.name}")
    missing = set(SIGNALS) - set(signals)
    if missing:
        raise ValueError(f"{job.name}: missing {sorted(missing)}")
    for key in SIGNALS:
        if signals[key].shape != (steps,):
            raise ValueError(
                f"{job.name}: {key} has shape {signals[key].shape}, "
                f"not ({steps},)"
            )


def _write(path, signals, meta):
    """Atomic write, as in runner.run_job."""
    runner.write_npz(path, signals, meta)


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _part_path(job, root, part):
    return job.path(Path(root) / part)


def _read_part(job, root, part):
    """One part of a split file, checked against its job and its steps."""
    start, stop = PARTS[part]
    signals, meta = _read(_part_path(job, root, part))
    _check(signals, meta, job, stop - start)
    if meta.get("part") != part or meta.get("steps") != [start, stop]:
        raise ValueError(f"{job.name}: not the {part} part")
    return signals, meta


def _whole(train, lockbox):
    """Train and lockbox parts joined back into the 29-day series."""
    (ts, tm), (ls, _) = train, lockbox
    signals = {k: np.concatenate([ts[k], ls[k]]) for k in SIGNALS}
    meta = {k: v for k, v in tm.items() if k != "part"}
    meta["steps"] = [0, TOTAL]
    return signals, meta


def identical_days(signals, days=TEST_DAY_INDICES):
    """Raise ValueError if a test day's carbs equal those of an earlier day.

    days are the test-day indices (22-28, i.e. days 23-29); each is compared
    with every training or embargo day (indices 0-21). Exact equality on
    purpose: meals are random, so an exact copy means a reused seed. Carbs,
    not CGM: sensor noise could hide a copy in CGM.
    """
    carbs = np.asarray(signals["carbs"])
    S = STEPS_PER_DAY

    def day(i):
        return carbs[i * S : (i + 1) * S]

    for i in days:
        for j in range(SPLIT // S):
            if np.array_equal(day(i), day(j)):
                raise ValueError(f"day index {i} is identical to {j}")


def split_file(job, raw=RAW, root=DATA):
    """Split one raw file into its train and lockbox parts.

    A part that already exists is never rewritten (its hash would change:
    np.savez stores the time in the zip archive), so an interrupted run can
    be resumed. Both parts are read back and checked against the original.
    Returns the SHA-256 of the lockbox file.
    """
    signals, meta = _read(job.path(raw))
    _check(signals, meta, job, TOTAL)
    identical_days(signals)
    for part, (start, stop) in PARTS.items():
        path = _part_path(job, root, part)
        if not path.exists():
            piece = {k: signals[k][start:stop] for k in SIGNALS}
            _write(path, piece, {**meta, "part": part, "steps": [start, stop]})

    train = _read_part(job, root, "train")
    lockbox = _read_part(job, root, "lockbox")
    whole, whole_meta = _whole(train, lockbox)
    for key in SIGNALS:
        np.testing.assert_array_equal(whole[key], signals[key], err_msg=key)
    if {k: v for k, v in whole_meta.items() if k != "steps"} != meta:
        raise ValueError(f"{job.name}: the metadata changed in the split")
    return _sha256(_part_path(job, root, "lockbox"))


def load_train(job, root=DATA):
    """The 21 training days and the embargo of job: steps [0, 22S).

    Any replicate; training and tuning use only these data.
    """
    return _read_part(job, root, "train")


def load_development(job, root=DATA):
    """The whole 29-day series of the development replicate (seed 0).

    Not logged: anything may be done on seed 0 (PROTOCOL.md, Stage 5).
    """
    if job.replicate != 0:
        raise ValueError(
            f"only replicate 0 is for development, not {job.replicate}"
        )
    signals, meta = _whole(
        _read_part(job, root, "train"), _read_part(job, root, "lockbox")
    )
    _check(signals, meta, job, TOTAL)
    return signals, meta


def _git_ok(*args):
    """Whether a git command run in the package succeeds."""
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=Path(runner.__file__).parent,
            capture_output=True,
        )
    except OSError:
        return False
    return result.returncode == 0


def frozen():
    """The freeze tag exists, is an ancestor of HEAD, and the tree is clean."""
    return (
        bool(runner.git("tag", "-l", FREEZE_TAG))
        and _git_ok("merge-base", "--is-ancestor", FREEZE_TAG, "HEAD")
        and runner.dirty() is False
    )


def _manifest(path):
    """{relative path: sha256} from a file in sha256sum's format."""
    entries = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            digest, name = line.split("  ", 1)
            entries[name] = digest
    return entries


def _openings(log):
    log = Path(log)
    if not log.exists():
        return []
    return [line for line in log.read_text().splitlines() if line.strip()]


def open_lockbox(jobs, reason, root=DATA, manifest=MANIFEST, log=ACCESS_LOG):
    """The whole series of the official jobs; the one opening of the lockbox.

    Only the Stage 6 script calls this. Any failed check raises
    PermissionError, before anything is logged or loaded. The opening is
    logged (and synced to disk) before any data file is read, so it stays
    on record even if reading fails.
    """
    jobs = list(jobs)
    if not reason or not str(reason).strip():
        raise ValueError("a reason is required")
    if not jobs or any(job.replicate == 0 for job in jobs):
        raise PermissionError(
            "the lockbox is opened for official replicates (1-5) only"
        )
    if not frozen():
        raise PermissionError(
            f"not frozen: needs the tag {FREEZE_TAG} in the history of HEAD "
            "and a clean tree"
        )
    if _openings(log):
        raise PermissionError(f"the lockbox was already opened (see {log})")
    try:
        expected = _manifest(manifest)
    except (OSError, ValueError) as error:
        raise PermissionError(f"cannot read {manifest}: {error}") from error
    for job in jobs:
        path = _part_path(job, root, "lockbox")
        name = f"lockbox/{path.name}"
        if name not in expected or not path.exists():
            raise PermissionError(f"{name} is not in {manifest}")
        if _sha256(path) != expected[name]:
            raise PermissionError(f"{name} does not match {manifest}")

    names = "\n".join(sorted(job.name for job in jobs))
    entry = {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit": runner.commit(),
        "freeze_commit": runner.git("rev-list", "-n", "1", FREEZE_TAG),
        "reason": str(reason),
        "jobs": len(jobs),
        "sha256_of_job_list": hashlib.sha256(names.encode()).hexdigest(),
    }
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as f:
        f.write(json.dumps(entry) + "\n")
        f.flush()
        os.fsync(f.fileno())

    out = {}
    for job in jobs:
        whole = _whole(
            _read_part(job, root, "train"), _read_part(job, root, "lockbox")
        )
        _check(*whole, job, TOTAL)
        out[job] = whole
    return out
