"""Stage 5 on replicate 0: run the tuning, save it, describe the choices.

For each of the 30 patients, each d and each model: the 36 validation
scores, the chosen configuration and the final model, refitted on the d
days. Only the development replicate is read, and only its first 21 days.

Run from the project root (about a minute):

    PYTHONPATH=. python scripts/tune_seed0.py

Writes, in data/ (not tracked by git):

    tune_seed0.csv         one row per patient, d and model (480)
    tune_seed0_scores.csv  every score (17280), to check the selection

and prints how often each value was chosen. No error is printed and no
model is compared with another: a validation score is the smallest of 36,
so it is optimistic, and it is not a result of the study.
"""

import os

# Before numpy is imported: with one BLAS thread the results do not depend
# on the number of cores.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import argparse
import csv
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from glukoop.data import load_development
from glukoop.filters import TAU_COB, TAU_IOB
from glukoop.predictor_inputs import window_series
from glukoop.runner import jobs, patients
from glukoop.simulate import STEPS_PER_DAY
from glukoop.splits import D_GRID, TRAIN_END, train_window
from glukoop.tuning import (
    LAM_GRID,
    MODELS,
    P_GRID,
    Q_GRID,
    RANK_GRID,
    configs,
    grid_scores,
    refit,
    select,
)

OUT = Path("data")
N_CONFIGS = 36
# The largest modulus of the learned eigenvalues; for DMDc, all are learned.
RHO = {"arx": "rho_g", "arx_iob_cob": "rho_g", "edmd": "rho_M"}
CHOICE = ("patient", "d", "model", "p", "q", "reg", "score", "failed")
FIELDS = (*CHOICE, "n", "dof", "cond", "rho")
SCORE_FIELDS = ("patient", "d", "model", "p", "q", "reg", "score")


def training_days(job):
    """The signals of days 1-21; the later days are dropped at once."""
    signals, _ = load_development(job)
    return {key: x[:TRAIN_END] for key, x in signals.items()}


def final_model(config, series, d, label):
    """The refitted model, checked, as the last fields of a row."""
    model = refit(config, series, d)
    if not (np.isfinite(model.A).all() and np.isfinite(model.B).all()):
        raise RuntimeError(f"{label}: A or B is not finite")
    n = model.info["n"]
    if n != STEPS_PER_DAY * d - max(config.p, config.q):
        raise RuntimeError(f"{label}: {n} rows in the final fit")
    return {
        "n": n,
        "dof": model.info["dof"],
        "cond": model.info["cond"],
        "rho": model.info[RHO.get(config.model, "rho_A")],
    }


def tune(job):
    """The rows of both files for the patient of job."""
    patient = patients()[job.patient_index]
    signals = training_days(job)
    chosen, scored = [], []
    for d in D_GRID:
        series = window_series(
            signals, train_window(d).start, patient.basal, TAU_IOB, TAU_COB
        )
        for name in MODELS:
            key = {"patient": patient.name, "d": d, "model": name}
            grid, scores = configs(name), grid_scores(name, series, d)
            scored += [
                {**key, "p": c.p, "q": c.q, "reg": c.reg, "score": float(s)}
                for c, s in zip(grid, scores, strict=True)
            ]
            best = select(grid, scores)
            row = {**key, "failed": best is None}
            if best is not None:
                label = f"{patient.name}, d = {d}, {name}"
                row.update(scored[-N_CONFIGS:][best])
                row.update(final_model(grid[best], series, d, label))
            chosen.append(row)
    return chosen, scored


def check(chosen, scored):
    """Stop if a case is missing or repeated."""
    names = [patient.name for patient in patients()]
    cases = {(n, d, m) for n in names for d in D_GRID for m in MODELS}
    seen = Counter((r["patient"], r["d"], r["model"]) for r in chosen)
    if len(chosen) != 480 or set(seen) != cases:
        raise RuntimeError(f"{len(chosen)} rows, {len(seen)} cases, not 480")
    seen = Counter((r["patient"], r["d"], r["model"]) for r in scored)
    if set(seen) != cases or set(seen.values()) != {N_CONFIGS}:
        raise RuntimeError(f"{len(scored)} scores, not 36 for each case")


def ties(scores):
    """Cases whose smallest score, if finite, is reached more than once."""
    best = scores.min(axis=1, keepdims=True)
    return int(
        ((scores == best).sum(axis=1) > 1)[np.isfinite(best[:, 0])].sum()
    )


def summary(chosen, scored):
    """The choices of each model, as printed lines."""
    lines = []
    for name in MODELS:
        rows = [r for r in chosen if r["model"] == name]
        good = [r for r in rows if not r["failed"]]
        scores = np.array([r["score"] for r in scored if r["model"] == name])
        lines += ["", f"{name}: {len(rows)} cases"]
        regs = RANK_GRID if name == "dmdc" else LAM_GRID
        for field, grid in (("p", P_GRID), ("q", Q_GRID), ("reg", regs)):
            count = Counter(r[field] for r in good)
            low, high = count[min(grid)], count[max(grid)]
            lines.append(
                f"  {field:<4}"
                + "".join(f"{f'{v:g}: {count[v]}':>12}" for v in sorted(grid))
                + f"   at an edge {low + high}/{len(good)}"
                f" (lowest {low}, highest {high})"
            )
        lines.append(
            f"  scores inf: {np.count_nonzero(np.isinf(scores))}"
            f"/{scores.size}, failed models: {len(rows) - len(good)}, "
            f"exact ties: {ties(scores.reshape(-1, N_CONFIGS))}"
        )
    return lines


def write(path, fields, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Stage 5 on replicate 0.")
    parser.add_argument("--out", type=Path, default=OUT, help="a directory")
    args = parser.parse_args(argv)
    start = time.monotonic()
    chosen, scored = [], []
    for job in jobs(replicates=[0]):
        rows, scores = tune(job)
        chosen += rows
        scored += scores
    check(chosen, scored)
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "tune_seed0.csv", FIELDS, chosen)
    write(args.out / "tune_seed0_scores.csv", SCORE_FIELDS, scored)
    print("Configurations chosen on the validation day, replicate 0")
    print("\n".join(summary(chosen, scored)))
    print(
        f"\n{len(chosen)} rows and {len(scored)} scores written to "
        f"{args.out}/ in {time.monotonic() - start:.0f} s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
