"""Stage 8: the data behind the interface. No Qt here, so it can be tested.

Everything is read from the files written by scripts/evaluate.py and
scripts/analyze.py. Nothing is fitted, and no official number is changed:
the forecasts are those of the saved models on the saved signals.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from glukoop import data, evaluation, runner
from glukoop.descriptive import impulse_sum
from glukoop.edmd import learned_eigenvalues
from glukoop.filters import TAU_COB, TAU_IOB
from glukoop.predictor_inputs import window_series
from glukoop.predictors import column, persistence, rmse
from glukoop.simulate import SAMPLE_TIME, STEPS_PER_DAY
from glukoop.splits import D_GRID, TEST_START, test_origins, train_window
from glukoop.tuning import predict

OFFICIAL = evaluation.ROOT / "official"
DEMO = Path(__file__).resolve().parent.parent / "demo"
REPLICATES = range(1, 6)
MINUTES = (5, 10, 15, 30, 60, 120)
NAMES = {
    "edmd": "EDMD (Koopman)",
    "arx_iob_cob": "ARX + IOB/COB",
    "arx": "ARX",
    "dmdc": "DMDc",
    "persistence": "Persistence",
}


def default_root():
    """The full official results if they are here, else the demo files."""
    return OFFICIAL if (OFFICIAL / "signals").is_dir() else DEMO


def clock(step):
    """An absolute step as (test day, "hh:mm")."""
    day, rest = divmod(step - TEST_START, STEPS_PER_DAY)
    minutes = rest * SAMPLE_TIME
    return day + 1, f"{minutes // 60:02d}:{minutes % 60:02d}"


@dataclass(eq=False)
class Session:
    """One patient and replicate: signals, final models and forecasts."""

    job: runner.Job
    signals: dict
    cases: dict
    basal: float
    _forecasts: dict = field(default_factory=dict)

    def model(self, name, d):
        """The final model, or None for persistence and a failed tuning."""
        return None if name == "persistence" else self.cases[d, name].model

    def forecast(self, name, d):
        """(1992, 24) in mg/dL: one row per test origin. Computed once."""
        if (name, d) not in self._forecasts:
            start = train_window(d).start
            series = window_series(
                self.signals, start, self.basal, TAU_IOB, TAU_COB
            )
            origins, model = test_origins(), self.model(name, d)
            if name == "persistence":
                pred = persistence(series, origins)
            elif model is None:
                pred = np.full((len(origins), column(120) + 1), np.nan)
            else:
                pred = predict(model, series, origins, column(120) + 1)
            self._forecasts[name, d] = pred
        return self._forecasts[name, d]

    def ahead(self, name, d, minutes):
        """(steps, values): what was forecast for each step, minutes before."""
        h = column(minutes) + 1
        steps = np.asarray(test_origins()) + h
        return steps, self.forecast(name, d)[:, h - 1]

    def error(self, name, d, minutes):
        """(steps, forecast minus true plasma glucose)."""
        steps, values = self.ahead(name, d, minutes)
        return steps, values - self.signals["gp"][steps]

    def rmse(self, name, d, minutes):
        """Against G_p over the test days, as the primary endpoint."""
        return rmse(
            self.forecast(name, d),
            self.signals["gp"],
            test_origins(),
            minutes,
        )

    def parameters(self, name, d):
        """{label: text}: what the tuning chose and what the fit learned."""
        case = None if name == "persistence" else self.cases[d, name]
        out = dict.fromkeys(
            (
                "p (glucose lags)",
                "q (input lags)",
                "λ (ridge)",
                "Rank (DMDc)",
                "Effective parameters",
                "Spectral radius",
                "Insulin lowers glucose",
            ),
            "–",
        )
        if case is not None and not case.failed:
            m = case.model
            out["p (glucose lags)"] = str(m.p)
            out["q (input lags)"] = str(m.q)
            if m.lam is not None:
                out["λ (ridge)"] = f"{m.lam:g}"
            if m.rank is not None:
                out["Rank (DMDc)"] = str(m.rank)
            out["Effective parameters"] = f"{m.info['dof']:.1f}"
            radius = np.abs(eigenvalues(m)).max()
            out["Spectral radius"] = f"{radius:.4f}"
            sign = impulse_sum(m)[0] < 0
            out["Insulin lowers glucose"] = "yes" if sign else "NO"
        for minutes in MINUTES:
            value = self.rmse(name, d, minutes)
            out[f"RMSE at {minutes} min"] = f"{value:.2f}"
        return out


def eigenvalues(model):
    """The learned eigenvalues: AR roots, and the products for EDMD.

    The known rows (the constant, the lags of the inputs, the filters) are
    left out, except for DMDc, which learns the whole matrix.
    """
    if model.kind == "edmd":
        return learned_eigenvalues(model)
    if model.kind == "dmdc":
        return np.linalg.eigvals(model.A)
    block = slice(1, model.p + 1)
    return np.linalg.eigvals(model.A[block, block])


class Store:
    """The jobs that can be shown from one results folder."""

    def __init__(self, root=None):
        self.root = Path(root) if root is not None else default_root()
        self.jobs = {
            (job.patient_index, job.replicate): job
            for job in runner.jobs(replicates=REPLICATES)
            if job.path(self.root / "signals").exists()
            and job.path(self.root / "models").exists()
        }
        if not self.jobs:
            raise FileNotFoundError(
                f"no signals and models in {self.root}: run "
                "scripts/make_demo.py where the official results are"
            )

    def patients(self):
        """[(patient_index, name)] with at least one replicate."""
        names = runner.patients()
        return [(i, names[i].name) for i in sorted({i for i, _ in self.jobs})]

    def replicates(self, patient_index):
        return sorted(r for i, r in self.jobs if i == patient_index)

    def load(self, patient_index, replicate):
        job = self.jobs[patient_index, replicate]
        whole, _ = evaluation._read(job.path(self.root / "signals"), job)
        signals = {key: whole[key] for key in data.SIGNALS}
        cases = evaluation.load_cases(job.path(self.root / "models"), job)
        basal = runner.patients()[patient_index].basal
        return Session(job, signals, cases, basal)

    def results(self):
        """The official results of analyze.py, or None without them."""
        path = self.root / "results.json"
        if not path.exists():
            return None
        results = json.loads(path.read_text(encoding="utf-8"))
        if results["d"] != list(D_GRID):
            raise ValueError(f"{path}: d = {results['d']}, not {D_GRID}")
        return results
