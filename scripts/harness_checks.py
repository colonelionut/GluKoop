"""The two synthetic checks of the harness (PROTOCOL.md, Stage 6).

    null      a purely linear system: EDMD must not come out superior.
              Guards against a false positive of the whole pipeline.
    positive  the same system with insulin action proportional to glucose:
              EDMD must come out superior at d = 21. Guards against a false
              negative: a pipeline that can never find a gain.

Each has 30 synthetic patients, one replicate of 29 days, and goes through
the code of the real evaluation: tuning, refit, prediction from the test
origins, RMSE at 60 minutes, stats.primary. No simulation file is read.

The criterion of the positive control is read on the quiet origins, those
with no meal and no bolus in the scored hour after the step of the origin.
Over all origins it cannot be met by any model: the error comes mostly from
the future meals, which nobody knows, and even the true equations do not
beat the linear model there. The null test must hold on both sets.

Run from the project root (about a minute):

    PYTHONPATH=. python scripts/harness_checks.py

Exit code 1 if a check fails.
"""

import os

# Before numpy is imported: with one BLAS thread the results do not depend
# on the number of cores.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import sys

import numpy as np

from glukoop.evaluation import (
    check_prefix,
    fit_cases,
    predict_cases,
    score,
)
from glukoop.filters import TAU_COB, TAU_IOB, exponential_trace
from glukoop.simulate import SAMPLE_TIME, STEPS_PER_DAY
from glukoop.splits import D_GRID, SCORE_HORIZON, TEST_END, TEST_START
from glukoop.stats import primary, relative_difference

SEED = 0
PATIENTS = 30
BASAL = 0.015  # U/min
LEVEL = 120.0  # mg/dL, the basal glucose
CARB_RATIO = 10.0  # g/U
MEAL_HOURS = (7.0, 12.5, 19.0)
KINDS = ("null", "positive")
PAIR = ("edmd", "arx_iob_cob")


def synthetic(kind, index):
    """The signals of one synthetic patient, as a simulation file has them.

    g_{k+1} = g_k + a (120 - g_k) + m COB_k - s IOB_k w + e_k, with w = 1
    in the null system and w = g_k / 120 in the positive one. There is no
    sensor noise and no delay: gp = gsc = cgm = g.
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, not {kind!r}")
    rng = np.random.default_rng([SEED, index])
    a, m = rng.uniform(0.02, 0.05), rng.uniform(3.0, 5.0)
    s = CARB_RATIO * m * rng.uniform(0.6, 0.9)
    carbs, bolus = np.zeros(TEST_END), np.zeros(TEST_END)
    for day in range(TEST_END // STEPS_PER_DAY):
        for hour in MEAL_HOURS:
            k = day * STEPS_PER_DAY + round(hour * 60 / SAMPLE_TIME)
            k += rng.integers(-12, 13)
            carbs[k] = rng.uniform(30, 90)
            # as in the simulations, the bolus comes one step later
            bolus[k + 1] = carbs[k] / CARB_RATIO * rng.uniform(0.5, 1.5)
    iob = exponential_trace(exponential_trace(bolus, TAU_IOB), TAU_IOB)
    cob = exponential_trace(carbs, TAU_COB)
    e = rng.normal(0, 2.0, TEST_END)
    g = np.full(TEST_END, LEVEL)
    for k in range(TEST_END - 1):
        w = g[k] / LEVEL if kind == "positive" else 1.0
        g[k + 1] = g[k] + a * (LEVEL - g[k]) + m * cob[k] - s * iob[k] * w
        g[k + 1] += e[k]
    if g.min() <= 0:
        raise RuntimeError(f"{kind} {index}: glucose reaches {g.min():.1f}")
    return {
        "gp": g,
        "gsc": g.copy(),
        "cgm": g.copy(),
        "insulin": BASAL * SAMPLE_TIME + bolus,
        "carbs": carbs,
        "rescue": np.zeros(TEST_END),
    }


def quiet(whole, origins):
    """Which origins have no meal or bolus in steps k + 1 ... k + 11.

    These are the inputs that act on the 60-minute target and that no
    predictor knows; the input of step k itself is known.
    """
    active = (whole["carbs"] > 0) | (
        whole["insulin"] > BASAL * SAMPLE_TIME + 1e-9
    )
    return np.array(
        [not active[k + 1 : k + SCORE_HORIZON].any() for k in origins]
    )


def rmse_pairs(kind, index):
    """{(set of origins, d): (RMSE of EDMD, RMSE of ARX + IOB/COB)}."""
    whole = synthetic(kind, index)
    train = {key: x[:TEST_START] for key, x in whole.items()}
    cases = fit_cases(train, BASAL)
    check_prefix(train, whole, BASAL)
    arrays = predict_cases(whole, BASAL, cases)
    keep = quiet(whole, arrays["origins"])
    out = {}
    for d in D_GRID:
        names = [f"{model}_d{d:02d}" for model in PAIR]
        part = {key: arrays[key][keep] for key in (*names, "origins")}
        for label, a in (("all", arrays), ("quiet", {**arrays, **part})):
            out[label, d] = tuple(score(a, model, d) for model in PAIR)
    return out


def analysis(pairs, label):
    """stats.primary on one set of origins; one replicate per patient."""
    return primary(
        np.column_stack(
            [
                relative_difference(
                    [[pair[label, d][0]] for pair in pairs],
                    [[pair[label, d][1]] for pair in pairs],
                )
                for d in D_GRID
            ]
        )
    )


def passes(kind, results):
    """The criteria of PROTOCOL.md, Stage 6."""
    if kind == "null":
        return not any(
            r.superior or r.clinical for rows in results.values() for r in rows
        )
    return results["quiet"][-1].superior


def main():
    ok = True
    for kind in KINDS:
        pairs = [rmse_pairs(kind, index) for index in range(PATIENTS)]
        results = {label: analysis(pairs, label) for label in ("all", "quiet")}
        good = passes(kind, results)
        ok = ok and good
        print(f"{kind}: {'PASS' if good else 'FAIL'}")
        for label, rows in results.items():
            print(f"  {label} origins")
            for r in rows:
                print(
                    f"    d = {r.d:2d}  delta {r.estimate:+.3f} "
                    f"[{r.low:+.3f}; {r.high:+.3f}]  {r.category}"
                )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
