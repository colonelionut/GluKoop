"""Stage 1 check: source hashes and 24-hour steady-state drift of all patients.

Run from the project root: python check_drift.py
"""

import time

import numpy as np

from glukoop.patients import load_patients, source_hashes, steady_state_drift

print(source_hashes())
start = time.time()
drifts = {}
for p in load_patients():
    drifts[p.name] = steady_state_drift(p)
    print(f"{p.name:16s} {drifts[p.name]:.3e} mg/dL")
values = np.array(list(drifts.values()))
print(
    f"max {values.max():.3e}  median {np.median(values):.3e}  "
    f"time {time.time() - start:.0f} s"
)
