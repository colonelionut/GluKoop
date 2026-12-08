"""Stage 2b: our simulation loop around simglucose's T1DPatient."""

import numpy as np
import pandas as pd
from simglucose.patient.t1dpatient import Action, T1DPatient
from simglucose.sensor.noise_gen import CGMNoise

from glukoop.meals import MINUTES_PER_DAY, daily_meals, job_seed
from glukoop.patients import PARAMS_DIR

SAMPLE_TIME = 5  # min, the CGM period (GuardianRT)
STEPS_PER_DAY = MINUTES_PER_DAY // SAMPLE_TIME  # 288
SENSOR = (
    pd.read_csv(PARAMS_DIR / "sensor_params.csv")
    .set_index("Name")
    .loc["GuardianRT"]
)
TARGET = 140  # mg/dL, BBController's correction target
CORRECTION_ABOVE = 150  # mg/dL, correct only above this CGM value

# Hypoglycemia treatment, the ADA "15-15 rule": 15 g of fast carbs when
# glucose is below 70 mg/dL, recheck after 15 minutes, repeat if still low.
RESCUE_BELOW = 70  # mg/dL, CGM
RESCUE_CARBS = 15.0  # g
RESCUE_WAIT = 15 // SAMPLE_TIME  # steps before the next rescue is allowed

# Exact comparison on purpose: the CSV stores the period as a whole number.
if SENSOR["sample_time"] != SAMPLE_TIME:
    raise ValueError("SAMPLE_TIME differs from the sensor's sample time")


def job_inputs(seed, patient_index, replicate, days):
    """Meals (g per minute) and sensor noise (mg/dL per step) of one job.

    Both depend only on (seed, patient, replicate): every noise level
    gets the same meals and the same noise realization.
    """
    meal_seed, noise_seed = job_seed(seed, patient_index, replicate).spawn(2)
    rng = np.random.default_rng(meal_seed)
    carbs = np.concatenate([daily_meals(rng) for _ in range(days)])
    gen = CGMNoise(SENSOR, seed=int(noise_seed.generate_state(1)[0]))
    noise = np.array([next(gen) for _ in range(days * STEPS_PER_DAY)])
    return carbs, noise


def simulate(patient, carbs, noise, noise_scale, rescue=True):
    """Run one patient; return the signals recorded at every step t = 5k.

    gp, gsc, cgm are instantaneous values at t = 5k (mg/dL), recorded
    before the inputs of step k; insulin (U), carbs and rescue (g) are
    what was delivered and announced over [5k, 5k + 5). Meals and rescue
    carbs are kept apart: which of them a predictor sees is decided by
    the information rule (Stage 3), not by the simulation. rescue=False
    turns the hypoglycemia treatment off (simglucose's behavior); it is
    used only to document why the treatment is needed.
    """
    n = len(noise)
    if len(carbs) != n * SAMPLE_TIME:
        raise ValueError("carbs must have SAMPLE_TIME entries per step")
    keys = ("gp", "gsc", "cgm", "insulin", "carbs", "rescue")
    out = {key: np.zeros(n) for key in keys}
    sim = T1DPatient(patient.params)
    next_rescue = 0  # first step at which a rescue is allowed
    for k in range(n):
        t = k * SAMPLE_TIME
        out["gp"][k] = patient.plasma_glucose(sim.state)
        out["gsc"][k] = patient.subcutaneous_glucose(sim.state)
        cgm = out["gsc"][k] + noise_scale * noise[k]
        out["cgm"][k] = min(max(cgm, SENSOR["min"]), SENSOR["max"])

        # BBController learns of a meal one step late, as in simglucose.
        meal = carbs[t - SAMPLE_TIME : t].sum() if k > 0 else 0.0
        bolus = 0.0
        if meal > 0:
            bolus = meal / patient.carbs_ratio
            if out["cgm"][k] > CORRECTION_ABOVE:
                bolus += (out["cgm"][k] - TARGET) / patient.correction_factor
        rate = patient.basal + bolus / SAMPLE_TIME  # bolus spread over step

        # Rescue carbs: eaten at once, never bolused (only meals are).
        low = out["cgm"][k] < RESCUE_BELOW
        if rescue and low and k >= next_rescue:
            out["rescue"][k] = RESCUE_CARBS
            next_rescue = k + RESCUE_WAIT

        for m in range(t, t + SAMPLE_TIME):
            cho = carbs[m] + (out["rescue"][k] if m == t else 0.0)
            sim.step(Action(CHO=cho, insulin=rate))
        out["insulin"][k] = rate * SAMPLE_TIME
        out["carbs"][k] = carbs[t : t + SAMPLE_TIME].sum()
    return out
