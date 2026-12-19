"""Check the files of the primary grid: complete, well formed, one commit."""

import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

from glukoop.runner import jobs
from glukoop.simulate import STEPS_PER_DAY

SIGNALS = {"gp", "gsc", "cgm", "insulin", "carbs", "rescue"}

def check(job, root):
    """Return (summary line, problems) for one job's file."""
    path = job.path(root)
    if not path.exists():
        return "", ["missing"]
    problems = []
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != SIGNALS | {"meta"}:
            return "", ["keys"]
        meta = json.loads(data["meta"].item())
        n = job.days * STEPS_PER_DAY
        for key in sorted(SIGNALS):
            if data[key].shape != (n,) or not np.isfinite(data[key]).all():
                problems.append(f"bad {key}")
        cgm, rescue = data["cgm"], data["rescue"]
        line = (
            f"p{job.patient_index:02d} r{job.replicate}  "
            f"cgm {cgm.min():6.1f}-{cgm.max():6.1f}  "
            f"<70 {100 * np.mean(cgm < 70):5.2f}%  "
            f"rescue {int((rescue > 0).sum()):3d}"
        )
    if meta["job"] != asdict(job):
        problems.append("job meta")
    if meta["dirty"] is not False:
        problems.append(f"dirty={meta['dirty']}")
    return f"{line}  {meta['commit'][:8]}", problems


def main(argv):
    root = Path(argv[1]) if len(argv) > 1 else Path("data/raw/primary")
    grid = list(jobs())
    commits, bad = set(), 0
    for job in grid:
        line, problems = check(job, root)
        if line:
            commits.add(line.rsplit(" ", 1)[1])
        if problems:
            bad += 1
        print(line or job.name, *problems)
    names = {job.path(root).name for job in grid}
    extra = sorted(p.name for p in root.glob("*.npz") if p.name not in names)
    tmp = len(list(root.glob("*.tmp")))
    print(f"\n{len(grid)} expected, {bad} with problems, "
          f"{len(extra)} unexpected files, {tmp} .tmp files")
    print(f"commits: {sorted(commits)}")
    return 1 if bad or extra else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
