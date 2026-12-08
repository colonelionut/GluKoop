"""Figures for docs/simglucose_audit.md.

Development replicate only (seed 0, replicate 0) and no predictor, as the
protocol allows before the freeze. Run from the project root:

    python scripts/make_audit_figures.py
"""

from datetime import datetime, timedelta
from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from simglucose.actuator.pump import InsulinPump
from simglucose.controller.basal_bolus_ctrller import BBController
from simglucose.patient.t1dpatient import Action, T1DPatient
from simglucose.sensor.cgm import CGMSensor
from simglucose.simulation.env import T1DSimEnv
from simglucose.simulation.scenario import CustomScenario

from glukoop.patients import GROUPS, State, load_patients
from glukoop.simulate import SAMPLE_TIME, STEPS_PER_DAY, job_inputs, simulate

OUT = Path("docs/figures")
PATIENTS = load_patients()
INDEX = {p.name: i for i, p in enumerate(PATIENTS)}
DAYS = 3
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.grid": True,
        "grid.color": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "savefig.dpi": 150,
    }
)


def days_axis(n):
    return np.arange(n) * SAMPLE_TIME / 1440


def run_three_days(args):
    name, rescue = args
    carbs, noise = job_inputs(0, INDEX[name], 0, DAYS)
    return simulate(PATIENTS[INDEX[name]], carbs, noise, 1, rescue)["gp"]


def run_single_meal(args):
    i, grams = args
    steps = 8 * 60 // SAMPLE_TIME
    carbs = np.zeros(steps * SAMPLE_TIME)
    carbs[0] = grams  # announced at t = 0, bolused at the next step
    gp = simulate(PATIENTS[i], carbs, np.zeros(steps), 0, rescue=False)["gp"]
    return gp[-1] - PATIENTS[i].params.Gb


def run_native(name):
    """The same meals through simglucose's own loop (its own noise)."""
    carbs, _ = job_inputs(0, INDEX[name], 0, DAYS)
    meals = [
        (timedelta(minutes=int(m)), float(carbs[m]))
        for m in np.flatnonzero(carbs)
    ]
    env = T1DSimEnv(
        T1DPatient.withName(name),
        CGMSensor.withName("GuardianRT", seed=1),
        InsulinPump.withName("Insulet"),
        CustomScenario(datetime(2026, 1, 1), meals),
    )
    ctrl, gp = BBController(), []
    obs, reward, done, info = env.reset()
    gp.append(env.patient.state[State.GP] / PATIENTS[INDEX[name]].params.Vg)
    while len(gp) < DAYS * STEPS_PER_DAY and not done:
        obs, reward, done, info = env.step(
            ctrl.policy(obs, reward, done, **info)
        )
        gp.append(
            env.patient.state[State.GP] / PATIENTS[INDEX[name]].params.Vg
        )
    return np.array(gp)


def hypo_lines(ax):
    for level, va in ((70, "bottom"), (54, "top")):
        ax.axhline(level, color=MUTED, lw=0.8, ls="--")
        ax.annotate(
            f"{level} mg/dL",
            (0, level),
            xytext=(2, 2 if va == "bottom" else -2),
            textcoords="offset points",
            va=va,
            color=MUTED,
            fontsize=8,
        )


def figure_rescue(pool):
    names = ("child#008", "child#004")
    runs = pool.map(
        run_three_days, [(n, r) for n in names for r in (False, True)]
    )
    fig, axes = plt.subplots(2, 1, figsize=(7.5, 5.3), sharex=True)
    for ax, name, (off, on) in zip(axes, names, (runs[:2], runs[2:])):
        t = days_axis(len(off))
        ax.plot(
            t,
            off,
            color=ORANGE,
            lw=1.5,
            label="simglucose as is (no treatment)",
        )
        ax.plot(t, on, color=BLUE, lw=1.5, label="with the 15-15 rule")
        hypo_lines(ax)
        ax.set_title(name, loc="left", color=INK)
        ax.set_ylabel("plasma glucose (mg/dL)")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        frameon=False,
        loc="upper center",
        ncol=2,
    )
    axes[-1].set_xlabel("day")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT / "rescue_before_after.png")


def figure_dose(pool):
    grams = (20, 45, 80)
    jobs = [(i, g) for i in range(len(PATIENTS)) for g in grams]
    end = np.array(pool.map(run_single_meal, jobs)).reshape(len(PATIENTS), 3)
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 3), sharey=True)
    for ax, group in zip(axes, GROUPS):
        for i, p in enumerate(PATIENTS):
            if p.group == group:
                ax.plot(grams, end[i], color=BLUE, lw=1, marker="o", ms=4)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_title(group, loc="left", color=INK)
        ax.set_xticks(grams)
        ax.set_xlabel("meal with its bolus (g)")
    axes[0].set_ylabel("glucose 8 h later minus Gb (mg/dL)")
    fig.tight_layout()
    fig.savefig(OUT / "dose_mismatch.png")


def figure_validation(pool):
    name = "child#004"
    ours = pool.apply_async(run_three_days, ((name, False),))
    native = run_native(name)
    ours = ours.get()
    fig, ax = plt.subplots(figsize=(7.5, 3))
    ax.plot(
        days_axis(len(native)),
        native,
        color=ORANGE,
        lw=1.5,
        label="simglucose's own loop",
    )
    ax.plot(days_axis(len(ours)), ours, color=BLUE, lw=1.5, label="our loop")
    hypo_lines(ax)
    ax.set_title(
        f"{name}, same meals, no hypoglycemia treatment", loc="left", color=INK
    )
    ax.set_xlabel("day")
    ax.set_ylabel("plasma glucose (mg/dL)")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "loop_validation.png")


def figure_delays():
    p = PATIENTS[INDEX["adult#001"]]
    sim, minutes = T1DPatient(p.params), 120
    ra, gp, gs = (np.empty(minutes) for _ in range(3))
    for m in range(minutes):
        sim.step(Action(CHO=50.0 if m == 0 else 0.0, insulin=p.basal))
        x = sim.state
        ra[m] = p.params.f * p.params.kabs * x[State.QGUT] / p.params.BW
        gp[m] = p.plasma_glucose(x) - p.params.Gb
        gs[m] = p.subcutaneous_glucose(x) - p.params.Gb
    t = np.arange(1, minutes + 1)
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(7.5, 4.5), sharex=True, height_ratios=(1, 1.4)
    )
    top.plot(t, ra, color=BLUE, lw=1.5)
    top.set_ylabel("mg/kg/min")
    top.set_title(
        "adult#001, 50 g meal at t = 0, basal insulin only: "
        "glucose entering the blood from the gut",
        loc="left",
        color=INK,
    )
    for y, color, label, offset, ha in (
        (gp, ORANGE, "plasma glucose (the truth)", (-6, 4), "right"),
        (
            gs,
            AQUA,
            "subcutaneous glucose (what the CGM sees)",
            (6, -4),
            "left",
        ),
    ):
        bottom.plot(t, y, color=color, lw=1.5, label=label)
        k = int(np.argmax(y > 5))
        bottom.plot(t[k], y[k], "o", color=color, ms=5)
        bottom.annotate(
            f"+5 mg/dL at {t[k]} min",
            (t[k], y[k]),
            xytext=offset,
            textcoords="offset points",
            ha=ha,
            va="bottom" if ha == "right" else "top",
            color=INK,
            fontsize=8,
        )
    bottom.set_ylabel("rise above Gb (mg/dL)")
    bottom.set_xlabel("minutes after the meal starts")
    bottom.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "meal_delays.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool() as pool:
        figure_rescue(pool)
        figure_dose(pool)
        figure_validation(pool)
    figure_delays()
