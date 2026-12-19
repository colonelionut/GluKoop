"""Move the primary grid to data/raw/primary and split it: train + lockbox.

Run from the repository root:

    PYTHONPATH=. python scripts/split_lockbox.py

Resumable: files already moved stay put, parts already written are not
rewritten. Writes docs/lockbox.sha256, which can be checked with

    cd data/primary && sha256sum -c ../../docs/lockbox.sha256
"""

import os
import sys

from glukoop.data import DATA, MANIFEST, RAW, split_file
from glukoop.runner import jobs


def move_to_raw(job):
    """Move one simulation file from data/primary to data/raw/primary."""
    src, dst = job.path(DATA), job.path(RAW)
    if dst.exists():
        if src.exists():
            raise FileExistsError(f"{job.name} is in both {DATA} and {RAW}")
        return
    if not src.exists():
        raise FileNotFoundError(f"{job.name} is in neither {DATA} nor {RAW}")
    os.replace(src, dst)


def main():
    tmp = [p for root in (DATA, RAW) for p in root.rglob("*.tmp")]
    if tmp:
        print(f"{len(tmp)} .tmp files left by an interrupted run:", *tmp)
        return 1
    grid = list(jobs())
    RAW.mkdir(parents=True, exist_ok=True)
    for job in grid:
        move_to_raw(job)

    lines = []
    for job in grid:
        # split_file raises on an identical day or a failed read-back.
        digest = split_file(job)
        lines.append(f"{digest}  lockbox/{job.name}.npz\n")
    lines.sort(key=lambda line: line.split("  ", 1)[1])
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text("".join(lines))
    print(
        f"{len(grid)} files: 0 identical days, "
        f"{len(grid)} concatenation checks passed; hashes in {MANIFEST}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
