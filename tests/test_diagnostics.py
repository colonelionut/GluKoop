"""scripts/diagnostics.py: quiet horizons, rank, and stale products."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import diagnostics as dg  # noqa: E402

from glukoop import edmd, runner  # noqa: E402
from glukoop.filters import TAU_COB, TAU_IOB  # noqa: E402
from glukoop.predictor_inputs import window_series  # noqa: E402
from glukoop.simulate import SAMPLE_TIME  # noqa: E402
from glukoop.splits import D_GRID, TEST_END, TEST_START  # noqa: E402
from glukoop.splits import test_origins as all_origins  # noqa: E402

BASAL = 0.01
ORIGINS = np.asarray(all_origins())


def signals(n=TEST_END, meals=()):
    s = {
        "carbs": np.zeros(n),
        "rescue": np.zeros(n),
        "insulin": np.full(n, BASAL * SAMPLE_TIME),
    }
    s["carbs"][list(meals)] = 40.0
    return s


@pytest.mark.parametrize("steps", [1, 6, 12, 24])
def test_still_origins_have_no_input_before_the_target(steps):
    k = TEST_START + 500
    keep = dg.still(signals(meals=[k]), ORIGINS, BASAL, steps)
    expected = np.arange(k - steps + 1, k)  # k is in o + 1 ... o + steps - 1
    np.testing.assert_array_equal(ORIGINS[~keep], expected)


def test_deficient_needs_a_condition_number_beyond_precision():
    assert not dg.deficient({"cond": 1e6, "n": 5000, "columns": 60})
    assert dg.deficient({"cond": 1e16, "n": 800, "columns": 60})
    assert dg.deficient({"cond": np.inf, "n": 800, "columns": 60})


def model_and_series():
    rng = np.random.default_rng(0)
    n = 288 * 4
    s = signals(n, meals=range(60, n, 70))
    s["insulin"][61::70] += 3.0
    s["cgm"] = 140 + np.cumsum(rng.normal(size=n)) + 5 * np.sin(np.arange(n))
    series = window_series(s, 0, BASAL, TAU_IOB, TAU_COB)
    return edmd.fit(series, range(288 * 3), 3, 6, 1e-2), series


def test_the_trajectory_is_the_one_of_the_predictions():
    model, series = model_and_series()
    k = np.arange(900, 1000)
    Z = dg.trajectory(model, series, k, (1, 12, 24))
    pred = edmd.predict(model, series, k, 24)
    for h, state in Z.items():
        g = model.scaler.sigma["g"] * state[:, model.p] + model.scaler.mu["g"]
        np.testing.assert_allclose(g, pred[:, h - 1], rtol=1e-12)


def test_staleness_is_zero_for_a_perfect_model(monkeypatch):
    """With the true state after h steps, neither product misses anything."""
    model, series = model_and_series()
    k = np.arange(900, 1000)
    keep = {h: np.arange(k.size) % 2 == 0 for h in dg.STEPS}

    def perfect(model, series, origins, steps):
        return {h: edmd.lift(model, series, origins + h)[0] for h in steps}

    monkeypatch.setattr(dg, "trajectory", perfect)
    for pair in dg.staleness(model, series, k, keep).values():
        np.testing.assert_allclose(pair, 0, atol=1e-20)

    def wrong_products(model, series, origins, steps):
        out = perfect(model, series, origins, steps)
        for Z in out.values():
            Z[:, -6:] = 0
        return out

    monkeypatch.setattr(dg, "trajectory", wrong_products)
    for old, new in dg.staleness(model, series, k, keep).values():
        assert (old > 0.9).all()
        np.testing.assert_allclose(new, 0, atol=1e-20)


def test_fading_scores_each_set_at_its_own_horizon():
    files, known = {}, {}
    for job in runner.jobs(replicates=[1]):
        basal = runner.patients()[job.patient_index].basal
        s = signals(meals=range(TEST_START + 100, TEST_END, 288))
        s["insulin"][:] = basal * SAMPLE_TIME
        gp = np.random.default_rng(1).uniform(80, 200, TEST_END - TEST_START)
        a = {"gp": gp, "origins": ORIGINS}
        for d in D_GRID:
            for name, size in (("edmd", 8.0), ("arx_iob_cob", 10.0)):
                pred = np.empty((ORIGINS.size, 24))
                for h in range(1, 25):
                    quiet = dg.still(s, ORIGINS, basal, h)
                    bad = 500.0 if name == "edmd" else 1.0
                    true = gp[ORIGINS - TEST_START + h]
                    pred[:, h - 1] = true + np.where(quiet, size, bad)
                a[f"{name}_d{d:02d}"] = pred
        files[job], known[job] = a, s
    out = dg.fading(files, known)
    for minutes in dg.MINUTES:
        for d in D_GRID:
            got = out["still"][str(minutes)][str(d)]
            assert got["estimate"] == pytest.approx(-0.2)
            assert got["better"] == 30
            assert out["all"][str(minutes)][str(d)]["estimate"] > 1
