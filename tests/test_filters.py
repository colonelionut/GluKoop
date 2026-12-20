"""Tests for the IOB/COB filters (Stage 3).

The time constants 60 and 120 min are test data, not the chosen values:
those are Tier 2 parameters, fixed later on replicate 0.
"""

from pathlib import Path

import numpy as np
import pytest

from glukoop.filters import (
    T_INSULIN,
    T_MEAL,
    TAU_COB,
    TAU_IOB,
    cob,
    decay,
    exponential_trace,
    iob,
    iob_stages,
    mean_residence_time,
    tau_from_mrt,
)
from glukoop.simulate import SAMPLE_TIME, STEPS_PER_DAY

TAUS = (60.0, 120.0)
BASAL = 0.0134  # U/min, of the order of a standard patient's basal rate
TOL = {"rtol": 1e-12, "atol": 1e-12}
DATA = Path(__file__).resolve().parent.parent / "data" / "primary"


def close(actual, expected, **tol):
    np.testing.assert_allclose(actual, expected, **{**TOL, **tol})


def impulse(n, m, size=1.0):
    u = np.zeros(n)
    u[m] = size
    return u


# 1-2: decay


def test_decay_values():
    alphas = [decay(tau) for tau in (1.0, 5.0, *TAUS, 1e4)]
    assert all(0 < a < 1 for a in alphas)
    assert alphas == sorted(alphas) and len(set(alphas)) == len(alphas)
    assert decay(SAMPLE_TIME) == np.exp(-1.0)
    assert decay(1e12) == pytest.approx(1.0)
    assert decay(1e-3) == pytest.approx(0.0)


@pytest.mark.parametrize("tau", [0, -1, np.inf, np.nan])
def test_decay_rejects(tau):
    with pytest.raises(ValueError):
        decay(tau)


# 3-10: exponential_trace


@pytest.mark.parametrize("tau", TAUS)
def test_unit_impulse(tau):
    a = decay(tau)
    x = exponential_trace(impulse(50, 0), tau)
    j = np.arange(49)
    assert x[0] == 0.0
    close(x[1:], (1 - a) * a**j)


@pytest.mark.parametrize("c", [0.0, 0.7, 3.0])
def test_x0_is_first_output(c):
    x = exponential_trace(np.array([5.0, 1.0, 2.0]), 60.0, x0=c)
    assert x[0] == c


@pytest.mark.parametrize("tau", TAUS)
def test_dc_gain(tau):
    a, c, n = decay(tau), 2.5, 5000
    x = exponential_trace(np.full(n, c), tau)
    close(x, c * (1 - a ** np.arange(n)))
    # alpha**n is about 1e-18 here: rounding over n steps sets the tolerance.
    close(x[-1], c, atol=1e-9)


def test_tiny_tau_is_a_one_step_delay():
    u = np.random.default_rng(0).uniform(0, 3, 40)
    x = exponential_trace(u, 1e-2, x0=0.4)
    assert x[0] == 0.4
    close(x[1:], u[:-1])


@pytest.mark.parametrize("tau", TAUS)
def test_causality(tau):
    m = 17
    u = np.random.default_rng(1).uniform(0, 3, 40)
    v = u.copy()
    v[m] += 1.0
    x, y = exponential_trace(u, tau), exponential_trace(v, tau)
    np.testing.assert_array_equal(x[: m + 1], y[: m + 1])
    assert y[m + 1] != x[m + 1]


@pytest.mark.parametrize("tau", TAUS)
def test_continuity(tau):
    a, n = decay(tau), 23
    u = np.random.default_rng(2).uniform(0, 3, 60)
    whole = exponential_trace(u, tau, x0=0.3)
    first = exponential_trace(u[:n], tau, x0=0.3)
    x_n = a * first[-1] + (1 - a) * u[n - 1]  # the recurrence, by hand
    second = exponential_trace(u[n:], tau, x0=x_n)
    close(np.concatenate([first, second]), whole)


@pytest.mark.parametrize("tau", TAUS)
def test_linearity(tau):
    rng = np.random.default_rng(3)
    u, v = rng.uniform(0, 3, (2, 50))
    left = exponential_trace(2.0 * u + 0.5 * v, tau)
    right = 2.0 * exponential_trace(u, tau) + 0.5 * exponential_trace(v, tau)
    close(left, right)


def test_input_not_modified():
    u = np.random.default_rng(4).uniform(0, 3, 30)
    saved = u.copy()
    exponential_trace(u, 60.0, x0=1.0)
    iob(u + BASAL * SAMPLE_TIME, BASAL, 60.0)
    cob(u, 60.0)
    np.testing.assert_array_equal(u, saved)


def test_length_and_empty():
    assert exponential_trace(np.ones(7), 60.0).shape == (7,)
    assert exponential_trace(np.array([]), 60.0, x0=1.0).shape == (0,)
    assert exponential_trace([], 60.0).shape == (0,)


# 11-14: iob


@pytest.mark.parametrize("tau", TAUS)
def test_basal_gives_zero(tau):
    x = iob(np.full(100, BASAL * SAMPLE_TIME), BASAL, tau)
    assert np.all(x == 0.0)


def test_basal_without_factor_is_rejected():
    with pytest.raises(ValueError, match="below basal"):
        iob(np.full(100, BASAL), BASAL, 60.0)


@pytest.mark.parametrize("tau", TAUS)
def test_bolus(tau):
    a, b, m, n = decay(tau), 4.2, 30, 120
    insulin = np.full(n, BASAL * SAMPLE_TIME)
    insulin[m] += b
    x = iob(insulin, BASAL, tau)
    j = np.arange(1, n - m)
    # Two stages: zero through m + 1, then b (j - 1) (1 - a)^2 a^(j - 2).
    assert np.all(x[: m + 2] == 0.0)
    close(x[m + 1 :], b * (j - 1) * (1 - a) ** 2 * a ** (j - 2.0))


@pytest.mark.parametrize("tau", TAUS)
def test_bolus_first_stage(tau):
    a, b, m, n = decay(tau), 4.2, 30, 120
    insulin = np.full(n, BASAL * SAMPLE_TIME)
    insulin[m] += b
    x1, x = iob_stages(insulin, BASAL, tau)
    j = np.arange(1, n - m)
    assert np.all(x1[: m + 1] == 0.0)
    close(x1[m + 1 :], b * (1 - a) * a ** (j - 1))
    np.testing.assert_array_equal(x, iob(insulin, BASAL, tau))


@pytest.mark.parametrize("tau", (*TAUS, TAU_IOB))
def test_iob_is_the_composition(tau):
    rng = np.random.default_rng(5)
    step = BASAL * SAMPLE_TIME
    insulin = step + np.where(rng.random(300) < 0.05, rng.uniform(0, 2), 0)
    excess = np.maximum(insulin - step, 0.0)
    once = exponential_trace(excess, tau)
    np.testing.assert_array_equal(
        iob(insulin, BASAL, tau), exponential_trace(once, tau)
    )
    x1, x = iob_stages(insulin, BASAL, tau)
    np.testing.assert_array_equal(x1, once)
    np.testing.assert_array_equal(x, exponential_trace(once, tau))


@pytest.mark.parametrize("tau", TAUS)
def test_iob_causality(tau):
    # iob_k depends on inputs up to k - 2, iob1_k on those up to k - 1.
    m, step = 17, BASAL * SAMPLE_TIME
    u = step + np.random.default_rng(6).uniform(0, 3, 40)
    v = u.copy()
    v[m] += 1.0
    (x1, x), (y1, y) = iob_stages(u, BASAL, tau), iob_stages(v, BASAL, tau)
    np.testing.assert_array_equal(x1[: m + 1], y1[: m + 1])
    assert y1[m + 1] > x1[m + 1]
    np.testing.assert_array_equal(x[: m + 2], y[: m + 2])
    assert y[m + 2] > x[m + 2]


def test_iob_dc_gain_and_mean_delay():
    n, step = STEPS_PER_DAY * 10, BASAL * SAMPLE_TIME
    insulin = np.full(n, step)
    insulin[0] += 1.0
    x1, x = iob_stages(insulin, BASAL, TAU_IOB)
    # The convention of mean_residence_time, on one stage: from the start
    # of the input step, a stage has mean delay T / 2.
    close(x1.sum(), 1.0, rtol=1e-9)
    close(mean_residence_time(x1, SAMPLE_TIME), T_INSULIN / 2, rtol=1e-6)
    # Two stages: DC gain 1, mean delay 2 dt / (1 - alpha) = T.
    assert x[0] == x[1] == 0.0
    close(x.sum(), 1.0, rtol=1e-9)
    close(mean_residence_time(x, SAMPLE_TIME), T_INSULIN, rtol=1e-6)
    close(SAMPLE_TIME * 2 / (1 - decay(TAU_IOB)), T_INSULIN, rtol=1e-12)


def test_cob_mean_delay():
    x = cob(impulse(STEPS_PER_DAY * 10, 0), TAU_COB)
    close(x.sum(), 1.0, rtol=1e-9)
    close(mean_residence_time(x, SAMPLE_TIME), T_MEAL, rtol=1e-6)


def test_time_constants():
    # 65.12 catches T instead of T / 2 (that would be 132.8).
    assert TAU_IOB == pytest.approx(65.118, abs=0.01)
    assert TAU_COB == pytest.approx(110.181, abs=0.01)
    assert TAU_IOB == tau_from_mrt(T_INSULIN / 2, SAMPLE_TIME)
    assert TAU_COB == tau_from_mrt(T_MEAL, SAMPLE_TIME)
    assert decay(TAU_IOB) == pytest.approx(1 - 2 * SAMPLE_TIME / T_INSULIN)


def test_rounding_below_basal_passes():
    insulin = np.full(20, BASAL * SAMPLE_TIME)
    insulin[5] -= 1e-15
    assert insulin[5] - BASAL * SAMPLE_TIME < 0  # really below
    assert np.all(iob(insulin, BASAL, 60.0) == 0.0)


# 15: cob


@pytest.mark.parametrize("tau", TAUS)
def test_cob_meal(tau):
    a, c, m, n = decay(tau), 45.0, 12, 100
    x = cob(impulse(n, m, c), tau)
    j = np.arange(1, n - m)
    assert np.all(x[: m + 1] == 0.0)
    close(x[m + 1 :], c * (1 - a) * a ** (j - 1))


# 16: validation


BAD_SIGNALS = {
    "2-D": np.ones((3, 2)),
    "nan": np.array([1.0, np.nan]),
    "inf": np.array([1.0, np.inf]),
    "negative": np.array([1.0, -0.1]),
}


@pytest.mark.parametrize("u", BAD_SIGNALS.values(), ids=BAD_SIGNALS)
def test_bad_signals(u):
    with pytest.raises(ValueError, match=r"^u "):
        exponential_trace(u, 60.0)
    with pytest.raises(ValueError, match="carbs"):
        cob(u, 60.0)
    with pytest.raises(ValueError, match="insulin"):
        iob(u + BASAL * SAMPLE_TIME, BASAL, 60.0)


@pytest.mark.parametrize("x0", [-0.1, np.nan, np.inf])
def test_bad_x0(x0):
    with pytest.raises(ValueError, match="x0"):
        exponential_trace(np.ones(5), 60.0, x0=x0)


@pytest.mark.parametrize("basal", [0.0, -0.01, np.nan, np.inf])
def test_bad_basal(basal):
    with pytest.raises(ValueError, match="basal"):
        iob(np.ones(5), basal, 60.0)


@pytest.mark.parametrize("tau", [0, -1, np.inf, np.nan])
def test_bad_tau_in_filters(tau):
    with pytest.raises(ValueError):
        iob(np.full(5, BASAL * SAMPLE_TIME), BASAL, tau)
    with pytest.raises(ValueError):
        cob(np.ones(5), tau)


# Mean residence time: the matching rule of the time constants


@pytest.mark.parametrize("tau", (*TAUS, 7.0, 400.0))
def test_mrt_of_the_filter_gives_tau_back(tau):
    a = decay(tau)
    # alpha**n < 1e-30: the tail is closed.
    n = int(np.ceil(-30 * np.log(10) / np.log(a)))
    r = exponential_trace(impulse(n, 0), tau)
    T = mean_residence_time(r, SAMPLE_TIME)
    close(T, SAMPLE_TIME / (1 - a), rtol=1e-10)
    close(tau_from_mrt(T, SAMPLE_TIME), tau, rtol=1e-10)


@pytest.mark.parametrize("T", [SAMPLE_TIME, 1.0, 0.0, -3.0, np.inf, np.nan])
def test_tau_from_mrt_rejects(T):
    with pytest.raises(ValueError):
        tau_from_mrt(T, SAMPLE_TIME)


@pytest.mark.parametrize(
    "r", [np.zeros(10), np.array([0.0, 1.0, -2.0]), np.array([1.0, np.nan])]
)
def test_mrt_rejects(r):
    with pytest.raises(ValueError):
        mean_residence_time(r, SAMPLE_TIME)


# 17: real data, replicate 0 only (replicates 1-5 are never read here),
# through load_development, which refuses any other replicate.


def r00_job():
    from glukoop.runner import jobs

    (job,) = jobs(replicates=[0], patient_indices=[0])
    return job


def r00_exists():
    job = r00_job()
    return all(job.path(DATA / part).exists() for part in ("train", "lockbox"))


@pytest.mark.skipif(not r00_exists(), reason="no split simulation data")
def test_real_data_r00():
    from glukoop.data import load_development
    from glukoop.runner import patients

    job = r00_job()
    assert job.replicate == 0
    signals, _ = load_development(job, root=DATA)
    insulin, carbs, rescue = (
        signals[k] for k in ("insulin", "carbs", "rescue")
    )
    n = 29 * STEPS_PER_DAY
    assert n == 8352
    basal = patients()[job.patient_index].basal
    for tau in TAUS:
        # Level 0: the predictor sees meals plus rescue carbs.
        for x in (iob(insulin, basal, tau), cob(carbs + rescue, tau)):
            assert x.shape == (n,)
            assert np.isfinite(x).all() and (x >= 0).all()
