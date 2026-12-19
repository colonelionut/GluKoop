"""Smoke tests of scripts/time_constants.py: the experiments, not T itself.

The values of T are computed only by the script, after the rule is
committed (Tier 2). Here a few minutes of each run check the plumbing.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from glukoop.patients import State, load_patients

SCRIPT = Path(__file__).resolve().parent.parent / "scripts/time_constants.py"


@pytest.fixture(scope="module")
def tc():
    spec = importlib.util.spec_from_file_location("time_constants", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def patient():
    return load_patients()[0]


def test_run_shape_and_start(tc, patient):
    states = tc.run(patient, 10)
    assert states.shape == (11, 13)
    np.testing.assert_array_equal(states[0], patient.params.iloc[2:15])


def test_insulin_response_is_causal(tc, patient):
    r = tc.insulin_response(patient, 1.0, 20)
    assert r.shape == (21,) and np.isfinite(r).all()
    assert r[0] == 0.0  # nothing before the bolus
    assert r[-1] > 0  # X rises after a bolus


def test_meal_response(tc, patient):
    r = tc.meal_response(patient, 45.0, 30)
    assert r[0] == 0.0 and r[-1] > 0
    ra = tc.rate_of_appearance(patient, tc.run(patient, 3, meal=45.0))
    assert ra.shape == (4,)


def test_control_is_deterministic(tc, patient):
    a, b = tc.run(patient, 15), tc.run(patient, 15)
    np.testing.assert_array_equal(a[:, State.X], b[:, State.X])


def test_meal_sizes_are_positive(tc, monkeypatch):
    monkeypatch.setattr(tc, "MEAL_DAYS", 20)
    sizes = tc.meal_sizes()
    assert sizes.size > 0 and (sizes > 0).all()
