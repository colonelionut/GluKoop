"""Tier 2: the IOB/COB time constants, by the rule in PROTOCOL.md (Stage 3).

Impulse experiments on the 30 patients, with no predictor and no simulated
replicate. Insulin: the response of X (insulin action on glucose
utilization) to a bolus from the basal steady state. Carbohydrates: the
rate of appearance Ra after a meal of the median size of the meal
generator. Each response is the difference from a basal-only control run.
Its mean residence time T gives tau = -dt / ln(1 - dt / T), dt = 5 min.

Run from the repository root, only once the rule is committed:

    PYTHONPATH=. python scripts/time_constants.py

Writes docs/time_constants.md; it does not change the protocol.
"""

import sys
from pathlib import Path

import numpy as np
from simglucose.patient.t1dpatient import Action, T1DPatient

from glukoop.filters import mean_residence_time, tau_from_mrt
from glukoop.meals import daily_meals
from glukoop.patients import State, load_patients
from glukoop.simulate import SAMPLE_TIME

OUT = Path("docs/time_constants.md")
BOLUSES = (1.0, 5.0)  # U: X is linear in insulin, so T must not change
INSULIN_MINUTES = 24 * 60
MEAL_MINUTES = 12 * 60
MAX_MINUTES = 8 * 24 * 60  # give up rather than cut an open tail
TAIL = 1e-3  # the last value must be below TAIL * max(r)
CONVERGED = 1e-3  # relative change of T between two doublings
MEAL_SEED = 0  # the meal-size sample; not a simulation seed
MEAL_DAYS = 10_000


def run(patient, minutes, bolus=0.0, meal=0.0):
    """States at t = 0, 1, ..., minutes (min); input in minutes 0-4.

    As in simulate.simulate: the bolus is spread over the first step at
    bolus / SAMPLE_TIME U/min on top of basal, and the meal is announced at
    minute 0 and eaten by the patient model at 5 g/min.
    """
    sim = T1DPatient(patient.params)
    states = [np.array(sim.state, dtype=float)]
    for m in range(minutes):
        extra = bolus / SAMPLE_TIME if m < SAMPLE_TIME else 0.0
        cho = meal if m == 0 else 0.0
        sim.step(Action(CHO=cho, insulin=patient.basal + extra))
        states.append(np.array(sim.state, dtype=float))
    return np.array(states)


def rate_of_appearance(patient, states):
    """Ra = f kabs Q_gut / BW (mg/kg/min), as in T1DPatient.model."""
    p = patient.params
    return p.f * p.kabs * states[:, State.QGUT] / p.BW


def insulin_response(patient, bolus, minutes):
    control, test = run(patient, minutes), run(patient, minutes, bolus=bolus)
    return test[:, State.X] - control[:, State.X]


def meal_response(patient, grams, minutes):
    control = rate_of_appearance(patient, run(patient, minutes))
    test = rate_of_appearance(patient, run(patient, minutes, meal=grams))
    return test - control


def closed_mrt(response, minutes):
    """T of response(minutes), doubling the duration until T has converged.

    T weights the response by t, so it is sensitive to the tail: a small
    last value is not enough. The duration doubles until the tail is
    closed and T changes by less than CONVERGED between two doublings;
    the longer run's T is returned.
    """
    previous = None
    while True:
        r = response(minutes)
        T = mean_residence_time(r, 1.0)  # one sample per minute
        closed = abs(r[-1]) < TAIL * r.max()
        if closed and previous is not None:
            if abs(T - previous) < CONVERGED * T:
                return T
        if minutes * 2 > MAX_MINUTES:
            raise RuntimeError(f"T not converged after {minutes} minutes")
        previous = T if closed else None
        minutes *= 2


def meal_sizes():
    """All meals of the generator over MEAL_DAYS days (g)."""
    rng = np.random.default_rng(MEAL_SEED)
    meals = np.concatenate([daily_meals(rng) for _ in range(MEAL_DAYS)])
    return meals[meals > 0]


def experiments(patient, sizes):
    """T (min) of insulin and of the median, smallest and largest meal."""
    ts = [
        closed_mrt(
            lambda n, b=b: insulin_response(patient, b, n), INSULIN_MINUTES
        )
        for b in BOLUSES
    ]
    if not np.allclose(ts, ts[0], rtol=1e-6, atol=0):
        raise AssertionError(f"{patient.name}: T depends on the bolus {ts}")
    meals = {
        name: closed_mrt(
            lambda n, g=g: meal_response(patient, g, n), MEAL_MINUTES
        )
        for name, g in sizes.items()
    }
    return ts[0], meals


def summary(values):
    v = np.asarray(values)
    return np.median(v), v.min(), v.max()


def tau(T):
    if not T > SAMPLE_TIME:
        raise ValueError(f"T = {T} min is not above dt = {SAMPLE_TIME} min")
    return tau_from_mrt(T, SAMPLE_TIME)


def report(sizes, rows):
    ins = [r[1] for r in rows]
    med = [r[2]["median"] for r in rows]
    t_ins, t_med = summary(ins)[0], summary(med)[0]
    lines = [
        "# IOB/COB time constants (Tier 2)",
        "",
        "Written by `scripts/time_constants.py`, by the rule in PROTOCOL.md",
        "(Stage 3, Derived inputs). T is the mean residence time of the",
        "response, from the start of the input step;",
        f"tau = -dt / ln(1 - dt / T), dt = {SAMPLE_TIME} min.",
        "",
        f"Meal sizes from `daily_meals` ({MEAL_DAYS} days, seed "
        f"{MEAL_SEED}, {len(sizes['all'])} meals): median "
        f"{sizes['median']:g} g, smallest {sizes['smallest']:g} g, largest "
        f"{sizes['largest']:g} g. Insulin: boluses of "
        f"{' and '.join(f'{b:g}' for b in BOLUSES)} U give the same T "
        "(rtol 1e-6).",
        "",
        "| | T insulin (min) | T meal, median size (min) |",
        "|---|---:|---:|",
    ]
    for label, i in (("median", 0), ("min", 1), ("max", 2)):
        lines.append(
            f"| {label} | {summary(ins)[i]:.1f} | {summary(med)[i]:.1f} |"
        )
    lines += [
        # IOB has two identical stages in cascade (glukoop.filters): each
        # carries half of the mean delay, so its tau comes from T / 2.
        "| **tau** (from the median; for IOB, of one stage, from T / 2) "
        f"| **{tau(t_ins / 2):.1f}** | **{tau(t_med):.1f}** |",
        "",
        "## Per patient",
        "",
        "The smallest and largest meals are a sensitivity check only",
        "(Ra is nonlinear in the meal size); they choose nothing.",
        "",
        "| Patient | T insulin | T meal median | T meal smallest "
        "| T meal largest |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, t, meals in rows:
        lines.append(
            f"| {name} | {t:.1f} | {meals['median']:.1f} "
            f"| {meals['smallest']:.1f} | {meals['largest']:.1f} |"
        )
    return "\n".join(lines) + "\n"


def main():
    all_meals = meal_sizes()
    grams = {
        "median": float(np.median(all_meals)),
        "smallest": float(all_meals.min()),
        "largest": float(all_meals.max()),
    }
    print(", ".join(f"{k} meal {v:g} g" for k, v in grams.items()))
    rows = []
    for patient in load_patients():
        t, meals = experiments(patient, grams)
        rows.append((patient.name, t, meals))
        print(
            f"{patient.name:16s} T insulin {t:6.1f}  T meal "
            + "  ".join(f"{k} {v:6.1f}" for k, v in meals.items())
        )
    OUT.write_text(report({**grams, "all": all_meals}, rows))
    print(f"written {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
