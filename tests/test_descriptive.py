"""glukoop/descriptive.py: every analysis on data with a known answer."""

from types import SimpleNamespace

import numpy as np
import pytest

from glukoop import descriptive as ds

RNG = np.random.default_rng(0)


def test_bands_at_their_limits():
    g = [69.9, 70, 180, 180.1, 250, 250.1]
    assert ds.band(g).tolist() == [0, 1, 1, 2, 2, 3]
    with pytest.raises(ValueError):
        ds.band([np.nan])


def test_tertiles_have_equal_sizes():
    x = RNG.permutation(300).astype(float)
    t = ds.tertile(x)
    assert np.bincount(t).tolist() == [100, 100, 100]
    assert x[t == 0].max() < x[t == 1].min() < x[t == 2].min()


def test_calibration_recovers_the_line_and_its_direction():
    pred = RNG.uniform(60, 300, 500)
    alpha, beta = ds.calibration(pred, 12 + 1.3 * pred)
    assert (alpha, beta) == pytest.approx((12, 1.3))
    # A prediction shrunk towards the mean is too smooth: beta above 1.
    true = RNG.uniform(60, 300, 500)
    assert ds.calibration(150 + 0.5 * (true - 150), true)[1] > 1


def test_bland_altman_signs_bands_and_limits():
    true = np.array([60.0, 60, 60, 100, 100, 200, 300, 300])
    e = np.array([10.0, 12, 14, 0, 2, 5, -20, -30])
    out = ds.bland_altman(true + e, true)
    assert out["<70"]["bias"] == pytest.approx(12)
    assert out["<70"]["high"] == pytest.approx(12 + 1.96 * 2)
    assert out["<70"]["low"] == pytest.approx(12 - 1.96 * 2)
    assert out[">250"]["bias"] == pytest.approx(-25)
    assert out["180-250"] == {
        "n": 1, "bias": None, "sd": None, "low": None, "high": None
    }  # fmt: skip
    assert out["all"]["n"] == 8


@pytest.mark.parametrize("steps", [0, 5, 24])
def test_time_lag_is_the_delay_of_the_prediction(steps):
    gp = np.convolve(RNG.normal(size=3000), np.ones(12), "same")
    target = np.arange(100, 2900)
    rows = [ds.lag_correlations(gp[target - steps], target, gp)] * 2
    assert ds.time_lag(rows) == 5 * steps


def test_time_lag_averages_the_correlations_not_the_lags():
    a, b = np.zeros(25), np.zeros(25)
    a[2], a[6], b[10], b[6] = 0.9, 0.8, 0.9, 0.8
    assert ds.time_lag([a, b]) == 30


def test_decomposition_adds_up():
    n = 200_000
    gp = RNG.uniform(80, 200, n)
    gsc = gp + RNG.normal(0, 3, n)
    cgm = gsc + RNG.normal(0, 4, n)
    out = ds.decomposition(gp + RNG.normal(0, 10, n), cgm, gsc, gp)
    assert out["model"] == pytest.approx(100, rel=0.02)
    assert out["delay"] == pytest.approx(9, abs=0.5)
    assert out["noise"] == pytest.approx(16, abs=0.5)
    total = out["noise"] + out["delay"] + out["model"]
    assert total == pytest.approx(out["rmse_cgm"] ** 2)


def test_state_map_finds_the_cell_and_drops_small_ones():
    n = 900
    now = np.where(np.arange(n) % 2, 100.0, 300.0)
    now[:49] = 60.0
    iob = RNG.permutation(n).astype(float)
    true = RNG.uniform(80, 200, n)
    high = (now == 300) & (iob >= 600)
    sign = RNG.choice([-1, 1], n)
    base = true + 10 * sign
    edmd = true + np.where(high, 4, 10) * sign
    diff, count = ds.state_map(edmd, base, true, now, iob)
    assert diff[3, 2] == pytest.approx(-6)
    assert np.isnan(diff[0]).all() and np.isnan(diff[2]).all()
    kept = np.delete(diff[[1, 3]].ravel(), 5)
    np.testing.assert_allclose(kept, 0, atol=1e-12)
    assert count.sum() == n and count[0].sum() == 49


def test_impulse_sum_is_the_response_to_one_unit():
    p = 1
    A = np.array([[1.0, 0, 0], [0.2, 0.9, -0.5], [0, 0, 0.8]])
    B = np.array([[0.0, 0], [0.1, 0.3], [1.0, 0]])
    got = ds.impulse_sum(SimpleNamespace(A=A, B=B, p=p))
    for col in range(2):
        x, total = B[:, col], 0.0
        for _ in range(24):
            total += x[p]
            x = A @ x
        assert got[col] == pytest.approx(total)
    assert got[0] < 0 < got[1]
    assert (B == [[0.0, 0], [0.1, 0.3], [1.0, 0]]).all()
