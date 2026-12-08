"""Stage 2a: random daily meals and the seeds that drive them."""

import numpy as np
from scipy.stats import truncnorm

MINUTES_PER_DAY = 24 * 60  # simglucose's patient model steps 1 minute

# The meal table of simglucose's RandomScenario, same numbers.
# Times are in minutes after midnight, carbs in grams.
# (probability, earliest, latest, mean time, sd time, mean carbs, sd carbs)
MEAL_TABLE = (
    (0.95, 300, 540, 420, 60, 45, 10),  # breakfast, 5:00-9:00
    (0.30, 540, 600, 570, 30, 10, 5),  # snack, 9:00-10:00
    (0.95, 600, 840, 720, 60, 70, 10),  # lunch, 10:00-14:00
    (0.30, 840, 960, 900, 30, 10, 5),  # snack, 14:00-16:00
    (0.95, 960, 1200, 1080, 60, 80, 10),  # dinner, 16:00-20:00
    (0.30, 1200, 1380, 1290, 30, 10, 5),  # snack, 20:00-23:00
)


def job_seed(seed, patient_index, replicate):
    """Seed of one (patient, replicate) pair, independent of run order.

    It ignores the noise level, the tier and the simulator on purpose:
    runs that differ only in those share the same meals and the same
    noise realization (common random numbers), so any difference
    between them comes from the factor being varied, not from luck.
    """
    return np.random.SeedSequence(seed, spawn_key=(patient_index, replicate))


def daily_meals(rng):
    """Carbs announced at each minute of one day (g), length 1440.

    Minute resolution, as in simglucose. The simulation loop sums these
    over each 5-minute window to get the logged input u_k.
    """
    carbs = np.zeros(MINUTES_PER_DAY)
    for p, lo, hi, mu, sd, g_mu, g_sd in MEAL_TABLE:
        if rng.random() >= p:
            continue
        a, b = (lo - mu) / sd, (hi - mu) / sd  # bounds in sd units
        t = truncnorm.rvs(a, b, loc=mu, scale=sd, random_state=rng)
        carbs[round(float(t))] += max(round(rng.normal(g_mu, g_sd)), 0)
    return carbs
