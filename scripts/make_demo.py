"""Stage 8: copy part of the official files to demo/, small enough to hand in.

    PYTHONPATH=. python scripts/make_demo.py

The interface reads data/evaluation/official/ if it exists and demo/
otherwise. The demo has replicate 1 of all 30 patients, and replicate 2 of the
six below. These were chosen to show different cases, not to favor a model:
EDMD gains on child#005 and loses on child#003.
"""

import shutil
import sys

from app.store import DEMO, OFFICIAL
from glukoop.runner import jobs, patients

TWICE = (
    "child#003",
    "child#005",
    "adolescent#001",
    "adolescent#002",
    "adult#001",
    "adult#002",
)


def main():
    twice = [i for i, p in enumerate(patients()) if p.name in TWICE]
    chosen = [
        *jobs(replicates=[1]),
        *jobs(replicates=[2], patient_indices=twice),
    ]
    files = [
        job.path(OFFICIAL / folder)
        for job in chosen
        for folder in ("signals", "models")
    ]
    files.append(OFFICIAL / "results.json")
    missing = [path for path in files if not path.exists()]
    if missing:
        print(f"{len(missing)} files missing, first: {missing[0]}")
        return 1
    for path in files:
        target = DEMO / path.relative_to(OFFICIAL)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    size = sum(path.stat().st_size for path in files) / 1e6
    print(f"{len(files)} files, {size:.1f} MB, in {DEMO}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
