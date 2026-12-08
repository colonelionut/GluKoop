"""Stage 1: the 30 standard virtual patients shipped with simglucose."""

from dataclasses import dataclass
from enum import IntEnum
from hashlib import sha256
from importlib.resources import files

import numpy as np
import pandas as pd
from simglucose.patient.t1dpatient import Action, T1DPatient

# Located inside the installed package, so no hard-coded paths.
PARAMS_DIR = files("simglucose") / "params"
SOURCES = ("vpatient_params.csv", "Quest.csv", "sensor_params.csv")
GROUPS = ("adolescent", "adult", "child")


class State(IntEnum):
    """Indices of the 13-dimensional simglucose state vector.

    state[k] starts at the CSV column x0_{k+1}: Python counts from 0, the CSV
    from 1. Units and meanings are in docs/simglucose_parameters.md.
    """

    QSTO1 = 0  # x0_ 1: glucose in the stomach, solid phase (mg)
    QSTO2 = 1  # x0_ 2: glucose in the stomach, liquid phase (mg)
    QGUT = 2  # x0_ 3: glucose in the intestine (mg)
    GP = 3  # x0_ 4: glucose mass in plasma (mg/kg)
    GT = 4  # x0_ 5: glucose mass in tissues (mg/kg)
    IP = 5  # x0_ 6: insulin mass in plasma (pmol/kg)
    X = 6  # x0_ 7: insulin action on glucose utilization (pmol/L)
    I1 = 7  # x0_ 8: delayed insulin signal, first stage (pmol/L)
    ID = 8  # x0_ 9: delayed insulin signal acting on the liver (pmol/L)
    IL = 9  # x0_10: insulin mass in the liver (pmol/kg)
    ISC1 = 10  # x0_11: subcutaneous insulin, first compartment (pmol/kg)
    ISC2 = 11  # x0_12: subcutaneous insulin, second compartment (pmol/kg)
    GS = 12  # x0_13: glucose mass in the subcutaneous tissue (mg/kg)


@dataclass(frozen=True)
class Patient:
    """A virtual patient: physiological parameters plus therapy settings.

    Frozen, so that no code can modify a patient during a run.
    `params` stays a pandas Series because T1DPatient expects exactly that;
    generated patients (Stage 1b) will go through the same code.
    """

    name: str
    group: str
    params: pd.Series
    carbs_ratio: float  # g/U
    correction_factor: float  # mg/dL per U

    @property
    def basal(self):
        """Steady-state basal insulin rate, in U/min."""
        # u2ss is in pmol/(kg·min); 1 U = 6000 pmol.
        return self.params.u2ss * self.params.BW / 6000

    def plasma_glucose(self, state):
        """Plasma glucose G_p, in mg/dL: the clinical ground truth."""
        return state[State.GP] / self.params.Vg

    def subcutaneous_glucose(self, state):
        """Noise-free subcutaneous glucose G_sc, in mg/dL.

        This is what simglucose calls "BG", although it is not plasma glucose.
        """
        return state[State.GS] / self.params.Vg


def source_hashes():
    """SHA-256 of the source CSV files: proof of the population and sensor."""
    return {
        f: sha256((PARAMS_DIR / f).read_bytes()).hexdigest() for f in SOURCES
    }


def load_patients():
    """Load the 30 standard patients, in the order of the CSV file."""
    p = pd.read_csv(PARAMS_DIR / SOURCES[0])
    q = pd.read_csv(PARAMS_DIR / SOURCES[1]).set_index("Name")
    return [
        Patient(
            name=r.Name,
            group=r.Name.split("#")[0],
            params=r,
            carbs_ratio=float(q.at[r.Name, "CR"]),
            correction_factor=float(q.at[r.Name, "CF"]),
        )
        for _, r in p.iterrows()
    ]


def steady_state_drift(patient, minutes=24 * 60):
    """Max deviation of G_p from Gb (mg/dL), with no meals and basal insulin.

    A patient at steady state should not move; a large drift means the initial
    state in the CSV is not a true equilibrium for the given basal rate.
    """
    sim = T1DPatient(patient.params)
    action = Action(CHO=0.0, insulin=patient.basal)
    gp = np.empty(minutes + 1)  # includes the initial point, before any step
    gp[0] = patient.plasma_glucose(sim.state)
    for k in range(1, minutes + 1):
        sim.step(action)  # simglucose advances in steps of 1 minute
        gp[k] = patient.plasma_glucose(sim.state)
    return np.max(np.abs(gp - patient.params.Gb))
