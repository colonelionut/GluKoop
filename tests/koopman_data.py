"""Synthetic data for the tests of EDMD and DMDc (not a test module).

The system has the nonlinearity of the minimal model, the product g IOB:

    g_{k+1} = g_k + 0.03 (120 - g_k) - S g_k IOB_k + M COB_k + noise

with rare boluses and meals, in the format and the units of window_series.
"""

from pathlib import Path

import numpy as np

from glukoop.filters import TAU_COB, TAU_IOB, exponential_trace

DATA = Path(__file__).resolve().parent.parent / "data" / "primary"
N = 900
WINDOW = range(100, 700)
S, M = 0.2, 0.6  # per U and step, mg/dL per g


def make_bilinear(seed=0, n=N, noise=0.0):
    rng = np.random.default_rng(seed)
    i = np.where(rng.random(n) < 0.06, rng.uniform(0.2, 2.0, n), 0.0)
    c = np.where(rng.random(n) < 0.05, rng.uniform(10, 60, n), 0.0)
    iob1 = exponential_trace(i, TAU_IOB)
    iob = exponential_trace(iob1, TAU_IOB)
    cob = exponential_trace(c, TAU_COB)
    e = noise * rng.standard_normal(n)
    g = np.full(n, 120.0)
    for k in range(n - 1):
        g[k + 1] = g[k] + 0.03 * (120 - g[k]) + e[k]
        g[k + 1] += -S * g[k] * iob[k] + M * cob[k]
    return {"g": g, "i": i, "c": c, "iob1": iob1, "iob": iob, "cob": cob}


def copies(series):
    return {key: x.copy() for key, x in series.items()}


def garbage_outside(series, window, seed=9):
    """series with every value outside window replaced."""
    rng = np.random.default_rng(seed)
    out = copies(series)
    for x in out.values():
        x[: window.start] = rng.uniform(-1e3, 1e3, window.start)
        x[window.stop :] = rng.uniform(-1e3, 1e3, x.size - window.stop)
    return out


def r00_job():
    """The job of adult#001, replicate 0 (never another replicate)."""
    from glukoop.runner import jobs, patients

    names = [patient.name for patient in patients()]
    (job,) = jobs(replicates=[0], patient_indices=[names.index("adult#001")])
    return job


def r00_exists():
    job = r00_job()
    return all(job.path(DATA / part).exists() for part in ("train", "lockbox"))


def r00_series(d):
    """The series of the d-day window of adult#001, days 1-21 only."""
    from glukoop.data import load_development
    from glukoop.predictor_inputs import window_series
    from glukoop.runner import patients
    from glukoop.splits import TRAIN_END, train_window

    job = r00_job()
    assert job.replicate == 0
    signals, _ = load_development(job, root=DATA)
    signals = {key: x[:TRAIN_END] for key, x in signals.items()}
    basal = patients()[job.patient_index].basal
    start = train_window(d).start
    return window_series(signals, start, basal, TAU_IOB, TAU_COB)
