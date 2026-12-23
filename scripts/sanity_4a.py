"""Stage 4a sanity check: the linear models on replicate 0, one fixed setting.

Do the linear predictors give results that make physical sense? Nothing is
chosen here: p = q = 12 and lam = 1 are not a selection (the grid and the
selection rule are Stage 5), and no definition may change because of these
numbers. EDMD is not run.

For each of the 30 patients and each d, the models are fitted on
tune_window(d) and scored against CGM on the origins of the validation day.
Only the development replicate is read, and only its first 21 days.

Run from the project root (well under a minute):

    PYTHONPATH=. python scripts/sanity_4a.py

Writes data/sanity_4a.csv (not tracked by git) and prints a summary.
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
from pathlib import Path

import numpy as np

from glukoop.data import load_development
from glukoop.filters import TAU_COB, TAU_IOB
from glukoop.predictor_inputs import window_series
from glukoop.predictors import KINDS, fit, persistence, predict, rmse
from glukoop.runner import jobs, patients
from glukoop.splits import (
    D_GRID,
    SCORE_HORIZON,
    TRAIN_END,
    train_window,
    tune_window,
    validation_origins,
)

OUT = Path("data/sanity_4a.csv")
P = Q = 12
LAM = 1.0
# At 120 min the target of the last origins would leave the validation day.
MINUTES = (15, 30, 60)
MODELS = ("persistence", *KINDS)
SCORES = tuple(f"rmse_{m}" for m in MINUTES)
INFO = ("dof", "cond", "rho_g")
FIELDS = ("patient", "d", "model", *SCORES, "nonfinite", *INFO)


def training_days(job):
    """The signals of days 1-21; the later days are dropped at once."""
    signals, _ = load_development(job)
    return {key: x[:TRAIN_END] for key, x in signals.items()}


def check(job):
    """One row (a dict) per d and model for the patient of job."""
    patient = patients()[job.patient_index]
    signals = training_days(job)
    origins = validation_origins()
    rows = []
    for d in D_GRID:
        series = window_series(
            signals, train_window(d).start, patient.basal, TAU_IOB, TAU_COB
        )
        for name in MODELS:
            if name == "persistence":
                info = {}
                pred = persistence(series, origins, SCORE_HORIZON)
            else:
                model = fit(series, tune_window(d), P, Q, LAM, name)
                info = model.info
                pred = predict(model, series, origins, SCORE_HORIZON)
            row = {"patient": patient.name, "d": d, "model": name}
            for minutes, field in zip(MINUTES, SCORES, strict=True):
                row[field] = rmse(pred, series["g"], origins, minutes)
            row["nonfinite"] = int(np.count_nonzero(~np.isfinite(pred)))
            row.update({key: info.get(key, "") for key in INFO})
            rows.append(row)
    return rows


def values(rows, field, **where):
    """A column of the rows that match where, as an array."""
    return np.array(
        [
            row[field]
            for row in rows
            if all(row[key] == value for key, value in where.items())
        ],
        dtype=float,
    )


def summary(rows):
    """The checks of the specification, as printed lines."""
    n = len({row["patient"] for row in rows})
    lines = [
        f"{n} patients, replicate 0, p = q = {P}, lam = {LAM:g}",
        "",
        "Median RMSE against CGM (mg/dL) on the validation day",
        f"{'d':>3} {'model':<12}"
        + "".join(f"{f'{m} min':>9}" for m in MINUTES)
        + f"{'dof':>7}{'cond':>10}{'max rho_g':>11}",
    ]
    for d in D_GRID:
        for name in MODELS:
            at = {"d": d, "model": name}
            line = f"{d:>3} {name:<12}" + "".join(
                f"{np.median(values(rows, s, **at)):9.1f}" for s in SCORES
            )
            if name != "persistence":
                line += (
                    f"{np.median(values(rows, 'dof', **at)):7.1f}"
                    f"{np.median(values(rows, 'cond', **at)):10.1e}"
                    f"{values(rows, 'rho_g', **at).max():11.4f}"
                )
            lines.append(line)

    lines += ["", "Checks (number of patients)"]
    last = SCORES[-1]
    for d in D_GRID:
        base = values(rows, last, d=d, model="persistence")
        for name in KINDS:
            at = {"d": d, "model": name}
            r = np.stack([values(rows, s, **at) for s in SCORES])
            better = np.count_nonzero(r[-1] < base)
            rising = np.count_nonzero((np.diff(r, axis=0) > 0).all(axis=0))
            stable = np.count_nonzero(values(rows, "rho_g", **at) < 1)
            lines.append(
                f"{d:>3} {name:<12} beats persistence at 60 min {better}/{n}"
                f"   RMSE rises with the horizon {rising}/{n}"
                f"   rho_g < 1 {stable}/{n}"
            )
    low = values(rows, last, model="persistence")
    lines += [
        f"persistence at 60 min: {low.min():.1f} to {low.max():.1f} mg/dL",
        f"non-finite predictions: {int(values(rows, 'nonfinite').sum())}",
    ]
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description="Stage 4a sanity check.")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    start = time.monotonic()
    rows = []
    for job in jobs(replicates=[0]):
        rows += check(job)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print("\n".join(summary(rows)))
    print(f"written {args.out} in {time.monotonic() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
