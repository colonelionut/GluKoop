"""Stage 5: every model chooses its configuration on the validation day.

    scores = grid_scores(name, series, d)          # (36,), as configs(name)
    best = select(configs(name), scores)           # an index, or None
    model = refit(configs(name)[best], series, d)  # on all d days

For one patient and one d, each of the 36 configurations is fitted on the
first d - 1 days of the window and scored by the RMSE at 60 minutes against
CGM on the last training day. The chosen one is fitted again, scaler
included, on the d days.

series is the output of window_series started at train_window(d).start; one
series serves every model.

This is also the only module that knows in which module a model lives:
fit_path and predict take any of MODELS. The evaluation, the statistics and
the interface use them, not predictors, edmd and dmdc directly.
"""

from dataclasses import dataclass

import numpy as np

from glukoop import dmdc, edmd, predictors
from glukoop.predictors import rmse
from glukoop.simulate import SAMPLE_TIME
from glukoop.splits import (
    SCORE_HORIZON,
    train_window,
    tune_window,
    validation_origins,
)

MODELS = ("arx", "arx_iob_cob", "edmd", "dmdc")
P_GRID = (3, 6, 12)
Q_GRID = (6, 12, 24)
LAM_GRID = (1e-4, 1e-2, 1.0, 1e2)  # arx, arx_iob_cob, edmd
RANK_GRID = (0.25, 0.5, 0.75, 1.0)  # dmdc: fractions of the full rank

SCORE_MINUTES = SCORE_HORIZON * SAMPLE_TIME


# The grid


@dataclass(frozen=True)
class Config:
    """One configuration; reg is lam, or the rank fraction for dmdc."""

    model: str
    p: int
    q: int
    reg: float


def _known(name):
    if name not in MODELS:
        raise ValueError(f"model must be one of {MODELS}, not {name!r}")
    return name


def _orders():
    """The pairs (p, q), from the simplest: by p + q, then by p."""
    pairs = [(p, q) for p in P_GRID for q in Q_GRID]
    return sorted(pairs, key=lambda pair: (sum(pair), pair[0]))


def _regs(name):
    """The regularizations of a model, from the strongest.

    A large lam makes a ridge model simpler; a large fraction of the rank
    makes DMDc more complex.
    """
    if _known(name) == "dmdc":
        return sorted(RANK_GRID)
    return sorted(LAM_GRID, reverse=True)


def configs(name):
    """The 36 configurations of a model, from the simplest.

    The order is the tie-break of PROTOCOL.md (Stage 5, Selection rule):
    smaller p + q, then smaller p, then stronger regularization.
    """
    regs = _regs(name)
    return [Config(name, p, q, reg) for p, q in _orders() for reg in regs]


# One interface for every model


def fit_path(name, series, window, p, q, regs):
    """One model per regularization, in the order of regs, from one SVD."""
    if _known(name) == "edmd":
        return edmd.fit_path(series, window, p, q, regs)
    if name == "dmdc":
        return dmdc.fit_path(series, window, p, q, regs)
    return predictors.fit_path(series, window, p, q, regs, name)


def predict(model, series, origins, H):
    """Predictions in mg/dL, shape (n, H), by the module of model.kind."""
    module = {"edmd": edmd, "dmdc": dmdc}.get(_known(model.kind), predictors)
    return module.predict(model, series, origins, H)


# Scores, selection, refit


def grid_scores(name, series, d):
    """The validation score of every configuration, as configs(name).

    inf for a model whose predictions at 60 minutes are not finite. An
    exception in a fit is a bug, not a bad score: it is not caught.
    """
    regs, origins = _regs(name), validation_origins()
    scores = []
    for p, q in _orders():
        for model in fit_path(name, series, tune_window(d), p, q, regs):
            pred = predict(model, series, origins, SCORE_HORIZON)
            scores.append(rmse(pred, series["g"], origins, SCORE_MINUTES))
    return np.array(scores)


def select(configs, scores):
    """The index of the smallest score; the first one if several are equal.

    configs go from the simplest to the most complex, so the first is the
    simplest. Only exactly equal scores are a tie. None if every score is
    inf: the model failed, which is counted and reported.
    """
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 1 or scores.size != len(configs) or scores.size == 0:
        raise ValueError(
            f"{len(configs)} configurations and scores of shape {scores.shape}"
        )
    if np.isnan(scores).any() or (scores < 0).any():
        raise ValueError("a score is NaN or negative: rmse gives neither")
    best = int(np.argmin(scores))
    return best if np.isfinite(scores[best]) else None


def refit(config, series, d):
    """The final model: config fitted on all d days, with a new scaler.

    For dmdc the fraction applies to the full rank of the new data matrix,
    so the rank may differ from that of the tuning model.
    """
    (model,) = fit_path(
        config.model, series, train_window(d), config.p, config.q, [config.reg]
    )
    return model
