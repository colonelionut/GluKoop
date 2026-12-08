"""Tests for Stage 1: the 30 standard virtual patients."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest
from simglucose.patient.t1dpatient import T1DPatient

from glukoop.patients import (
    GROUPS,
    load_patients,
    source_hashes,
    steady_state_drift,
)

# Hashes of the source CSV files of simglucose==0.2.11, recorded in
# PROTOCOL.md. A hash cannot be split, hence the long lines.
EXPECTED_HASHES = {
    "vpatient_params.csv": "662f3b684d160fdf485edd1d7196dd1cd85c14b53650b030fdb86aaa05bb2e50",  # noqa: E501
    "Quest.csv": "30c73a4a0e406a8d8c08b33cf3e7573b9cee40f1d56b12bbe5c3aab3c73935b5",  # noqa: E501
    "sensor_params.csv": "a8b514dde8ccaae1e5ec07c127fcadbfce05db03d1f95a1eecb0c97035e9872c",  # noqa: E501
}

# Six orders of magnitude above the observed numerical drift (~1e-9 mg/dL),
# three below the resolution of a CGM sensor (~1 mg/dL); see PROTOCOL.md,
# Stage 1.
DRIFT_TOLERANCE = 1e-3

PATIENTS = load_patients()


def test_sources_unchanged():
    assert source_hashes() == EXPECTED_HASHES


def test_population():
    names = [p.name for p in PATIENTS]
    assert len(PATIENTS) == 30
    assert len(set(names)) == 30
    for group in GROUPS:
        assert sum(p.group == group for p in PATIENTS) == 10


def test_therapy_parameters_positive():
    for p in PATIENTS:
        assert p.carbs_ratio > 0
        assert p.correction_factor > 0
        assert p.basal > 0


def test_patient_is_frozen():
    with pytest.raises(FrozenInstanceError):
        PATIENTS[0].carbs_ratio = 1.0


@pytest.mark.parametrize("patient", PATIENTS, ids=lambda p: p.name)
def test_initial_plasma_glucose_is_basal(patient):
    # Checks the State index and the unit conversion: G_p(x0) must equal Gb.
    # rtol covers the finite number of digits in the CSV.
    state = T1DPatient(patient.params).state
    assert np.isclose(
        patient.plasma_glucose(state), patient.params.Gb, rtol=1e-9
    )


@pytest.mark.parametrize("patient", PATIENTS, ids=lambda p: p.name)
def test_steady_state(patient):
    assert steady_state_drift(patient) < DRIFT_TOLERANCE
