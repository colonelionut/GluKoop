"""Stage 2c: one job per simulation, run in parallel and resumable."""

import argparse
import json
import multiprocessing
import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from functools import cache
from importlib.metadata import version
from pathlib import Path

import numpy as np

from glukoop.patients import load_patients
from glukoop.simulate import job_inputs, simulate

# What run_job can simulate so far; anything else would be written under
# a name that claims a setting the data was not made with.
SUPPORTED = {("S2008", 0)}
PACKAGES = ("simglucose", "numpy", "scipy")


@dataclass(frozen=True)
class Job:
    """Identity of one simulation: every input of the pure function."""

    simulator: str
    level: int
    noise_scale: float
    patient_index: int
    replicate: int
    days: int
    seed: int

    @property
    def name(self):
        """File stem; everything that changes the data is part of it.

        A unique key only, never parsed back: a simulator name may contain
        "_". The truth about a job is the metadata stored in its file.
        """
        return (
            f"{self.simulator}_L{self.level}_n{self.noise_scale:g}"
            f"_p{self.patient_index:02d}_r{self.replicate:02d}"
            f"_d{self.days}_s{self.seed}"
        )

    def path(self, root):
        """Where this job's file lives under root."""
        return Path(root) / f"{self.name}.npz"


@cache
def patients():
    """The standard patients, read from the CSV files once per process."""
    return load_patients()


def git(*args):
    """Output of a git command run in the package, or None outside git."""
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


@cache
def commit():
    """Hash of the checked-out commit, or "unknown" outside git."""
    return git("rev-parse", "HEAD") or "unknown"


@cache
def dirty():
    """Whether the working tree differs from the commit; None outside git.

    Cached, so a process reports the tree as it was when it started.
    """
    status = git("status", "--porcelain")
    return None if status is None else bool(status)


def metadata(job):
    """Everything needed to tell which job and which code made a file."""
    return {
        "job": asdict(job),
        "versions": {p: version(p) for p in PACKAGES},
        "commit": commit(),
        "dirty": dirty(),
    }


def run_job(job, root):
    """Simulate one job into its file under root; skip it if done.

    The write is atomic (write_npz), so a file at job.path(root) is always
    complete.
    """
    path = job.path(root)
    if path.exists():
        return path
    if (job.simulator, job.level) not in SUPPORTED:
        raise ValueError(f"not supported yet: {job.simulator} {job.level}")

    patient = patients()[job.patient_index]
    carbs, noise = job_inputs(
        job.seed, job.patient_index, job.replicate, job.days
    )
    out = simulate(patient, carbs, noise, job.noise_scale)
    write_npz(path, out, metadata(job))
    return path


def write_npz(path, signals, meta):
    """Write signals and meta (a JSON-able dict) to path, atomically.

    The file is written to a temporary name in the same directory, then
    renamed, so a file at path is always complete.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "wb") as f:  # a handle: savez adds no .npz
            meta = np.array(json.dumps(meta))  # unicode, no pickle
            np.savez(f, meta=meta, **signals)
            f.flush()
            os.fsync(f.fileno())  # on disk before the rename makes it final
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def jobs(replicates=range(6), patient_indices=range(30), days=29):
    """The primary grid (S2008, level 0, noise x1, seed 0).

    Replicates are the outer loop, so a partial run covers every patient.
    """
    for replicate in replicates:
        for patient_index in patient_indices:
            yield Job(
                simulator="S2008",
                level=0,
                noise_scale=1,
                patient_index=patient_index,
                replicate=replicate,
                days=days,
                seed=0,
            )


def warm_up():
    """Pool initializer: read the patients and the git state once.

    Workers ignore Ctrl+C: the main process handles it and stops them,
    instead of each worker printing its own traceback.
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    patients()
    commit()
    dirty()


def clock(seconds):
    """Seconds as h:mm:ss."""
    minutes, s = divmod(round(seconds), 60)
    return f"{minutes // 60}:{minutes % 60:02d}:{s:02d}"


def run_all(grid, root, workers):
    """Run jobs in a process pool; return the (job, error) pairs that failed.

    A failed job does not stop the others; its file is simply not written,
    so the next run retries it. Ctrl+C cancels the queue and stops the
    running jobs at once; finished files stay valid for the resume.
    """
    grid = list(grid)
    # One thread per process: the workers already use every core.
    os.environ["OMP_NUM_THREADS"] = "1"
    context = multiprocessing.get_context("spawn")
    failed = []
    start = time.monotonic()
    pool = ProcessPoolExecutor(
        workers, mp_context=context, initializer=warm_up
    )
    try:
        futures = {pool.submit(run_job, job, root): job for job in grid}
        for done, future in enumerate(as_completed(futures), 1):
            job = futures[future]
            try:
                future.result()
            except Exception as error:
                failed.append((job, error))
                print(f"FAILED {job.name}: {error!r}", file=sys.stderr)
            elapsed = time.monotonic() - start
            left = elapsed / done * (len(grid) - done)
            print(
                f"{done}/{len(grid)}  elapsed {clock(elapsed)}"
                f"  left ~{clock(left)}",
                flush=True,
            )
    except KeyboardInterrupt:
        # shutdown(wait=False) still lets the running jobs finish, and the
        # interpreter waits for them at exit: stop them. The pool has no
        # public way to do this, and shutdown() forgets its processes, so
        # take them first. A killed job leaves only a *.tmp file.
        processes = list((pool._processes or {}).values())
        pool.shutdown(wait=False, cancel_futures=True)
        for process in processes:
            process.terminate()
        print("interrupted; run again to resume", file=sys.stderr)
        raise
    pool.shutdown()
    if failed:
        print(f"{len(failed)} of {len(grid)} jobs failed:", file=sys.stderr)
        for job, error in failed:
            print(f"  {job.name}: {error!r}", file=sys.stderr)
    return failed


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run the primary grid.")
    parser.add_argument("--root", type=Path, default=Path("data/raw/primary"))
    # One core left free for other work while the grid runs.
    workers = max(1, (os.cpu_count() or 1) - 1)
    parser.add_argument("--workers", type=int, default=workers)
    args = parser.parse_args(argv)
    try:
        failed = run_all(jobs(), args.root, args.workers)
    except KeyboardInterrupt:
        return 130  # the shell's code for "stopped by Ctrl+C"
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
