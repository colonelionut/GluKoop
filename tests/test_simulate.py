"""Tests for Stage 2: meals, seeds and the simulation loop."""

import numpy as np
import pytest

from glukoop.meals import MINUTES_PER_DAY, daily_meals, job_seed
from glukoop.patients import load_patients
from glukoop.simulate import SAMPLE_TIME, job_inputs, simulate

PATIENT = load_patients()[10]  # adult#001, Gb = 138.6 mg/dL
STEPS = 72  # 6 hours: long enough for one meal, short enough to be fast
BASAL_STEP = PATIENT.basal * SAMPLE_TIME  # U of basal insulin per step


def test_job_inputs_reproducible():
    a, b = job_inputs(0, 3, 1, 2), job_inputs(0, 3, 1, 2)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


@pytest.mark.parametrize("other", [(1, 3, 1), (0, 4, 1), (0, 3, 2)])
def test_job_inputs_differ_between_jobs(other):
    a, b = job_inputs(0, 3, 1, 2), job_inputs(*other, 2)
    assert not np.array_equal(a[0], b[0])
    assert not np.array_equal(a[1], b[1])


def test_no_test_day_repeats_a_training_day():
    # Any repeated day in a 29-day simulation would leak into the test.
    for patient_index in range(30):
        rng = np.random.default_rng(job_seed(0, patient_index, 1))
        days = [daily_meals(rng).tobytes() for _ in range(29)]
        assert len(set(days)) == 29


def test_steady_state_without_meals():
    out = simulate(PATIENT, np.zeros(STEPS * SAMPLE_TIME), np.zeros(STEPS), 1)
    # Same tolerance and reason as in Stage 1: integrator error only.
    assert np.allclose(out["gp"], PATIENT.params.Gb, rtol=0, atol=1e-3)
    assert np.allclose(out["insulin"], BASAL_STEP, rtol=1e-12)
    assert not out["rescue"].any()  # glucose never low: no rescue


def test_meal_timing_and_bolus():
    carbs = np.zeros(STEPS * SAMPLE_TIME)
    carbs[62] = 50.0  # minute 62 lies in step 12 = [60, 65)
    out = simulate(PATIENT, carbs, np.zeros(STEPS), 0)
    assert np.isclose(out["carbs"][12], 50.0) and np.isclose(
        out["carbs"].sum(), 50.0
    )
    # The bolus comes one step late, as in simglucose.
    assert np.isclose(out["insulin"][12], BASAL_STEP, rtol=1e-12)
    bolus = 50.0 / PATIENT.carbs_ratio  # CGM ~ Gb < 150: no correction
    assert np.isclose(out["insulin"][13], BASAL_STEP + bolus, rtol=1e-12)
    # The meal (minute 62) has not acted yet at t = 60.
    assert np.isclose(out["gp"][12], PATIENT.params.Gb, rtol=0, atol=1e-3)
    assert out["gp"].max() > PATIENT.params.Gb + 20


def test_noise_free_cgm_is_subcutaneous_glucose():
    carbs, noise = job_inputs(0, 10, 1, 1)
    out = simulate(PATIENT, carbs[: STEPS * SAMPLE_TIME], noise[:STEPS], 0)
    assert np.array_equal(out["cgm"], out["gsc"])
    assert len(carbs) == MINUTES_PER_DAY


def test_rescue_carbs_follow_the_15_15_rule():
    # A sensor stuck far below 70 mg/dL triggers a rescue every 15 minutes.
    steps = 12  # 1 hour
    noise = np.full(steps, -200.0)  # CGM clipped at 39 mg/dL
    out = simulate(PATIENT, np.zeros(steps * SAMPLE_TIME), noise, 1)
    expected = np.zeros(steps)
    expected[::3] = 15.0  # steps 0, 3, 6, 9
    assert np.array_equal(out["rescue"], expected)
    assert not out["carbs"].any()  # rescue carbs are not logged as meals
    assert np.allclose(out["insulin"], BASAL_STEP, rtol=1e-12)  # no bolus
    assert out["gp"][-1] > PATIENT.params.Gb + 10  # and they are eaten


def test_carbs_length_is_checked():
    with pytest.raises(ValueError):
        simulate(PATIENT, np.zeros(10), np.zeros(STEPS), 0)
