"""Stage 7: the descriptive analyses of the errors (PROTOCOL.md).

Every function takes plain arrays and fits nothing that goes back into a
model: a fit on test data may describe the errors, never correct them.
Glucose is in mg/dL. e = prediction - truth.
"""

import numpy as np

from glukoop.predictors import Linear
from glukoop.simulate import SAMPLE_TIME
from glukoop.splits import HORIZON

BANDS = ("<70", "70-180", "180-250", ">250")
TERTILES = ("low", "middle", "high")
MAX_LAG = 24  # steps
MIN_ORIGINS = 50  # of a patient, in a cell of the state map


def band(glucose):
    """0 below 70, 1 in [70, 180], 2 in (180, 250], 3 above 250 mg/dL."""
    g = np.asarray(glucose, dtype=float)
    if not np.isfinite(g).all():
        raise ValueError("glucose is not finite")
    return (g >= 70).astype(int) + (g > 180) + (g > 250)


def tertile(x):
    """0, 1, 2: the third of its own sample that each value belongs to."""
    x = np.asarray(x, dtype=float)
    return np.searchsorted(np.quantile(x, [1 / 3, 2 / 3]), x, side="left")


def calibration(pred, true):
    """(alpha, beta) of true = alpha + beta pred, by least squares."""
    pred, true = np.asarray(pred, float), np.asarray(true, float)
    x = pred - pred.mean()
    beta = (x @ (true - true.mean())) / (x @ x)
    return float(true.mean() - beta * pred.mean()), float(beta)


def bland_altman(pred, true):
    """{band or "all": {n, bias, sd, low, high}} of e, by the true glucose.

    The limits are bias -+ 1.96 sd; they need two values, and are None
    otherwise.
    """
    e, where = np.asarray(pred) - np.asarray(true), band(true)
    out = {}
    for name, keep in [("all", np.full(e.size, True))] + [
        (name, where == i) for i, name in enumerate(BANDS)
    ]:
        part = e[keep]
        if part.size < 2:
            out[name] = {"n": int(part.size)} | dict.fromkeys(
                ("bias", "sd", "low", "high")
            )
            continue
        mu, sd = float(part.mean()), float(part.std(ddof=1))
        out[name] = {
            "n": int(part.size),
            "bias": mu,
            "sd": sd,
            "low": mu - 1.96 * sd,
            "high": mu + 1.96 * sd,
        }
    return out


def lag_correlations(pred, target, gp):
    """corr(pred for t, gp at t - l) for l = 0 ... MAX_LAG, one replicate.

    target holds the steps t; gp is the whole series, so that the same
    predictions are used at every lag.
    """
    target = np.asarray(target)
    if target.min() < MAX_LAG:
        raise ValueError("the truth does not reach back far enough")
    return np.array(
        [
            np.corrcoef(pred, gp[target - ell])[0, 1]
            for ell in range(MAX_LAG + 1)
        ]
    )


def time_lag(correlations):
    """Minutes, from one row of lag_correlations per replicate."""
    return int(np.mean(correlations, axis=0).argmax()) * SAMPLE_TIME


def decomposition(pred, cgm, gsc, gp):
    """The three RMSE and the parts of the MSE against CGM.

    model is the MSE against G_p. noise and delay may be negative.
    """
    mse = {
        key: float(np.mean((np.asarray(pred) - true) ** 2))
        for key, true in (("cgm", cgm), ("gsc", gsc), ("gp", gp))
    }
    return {
        **{f"rmse_{key}": value**0.5 for key, value in mse.items()},
        "noise": mse["cgm"] - mse["gsc"],
        "delay": mse["gsc"] - mse["gp"],
        "model": mse["gp"],
    }


def state_map(edmd, base, true, cgm_now, iob_now):
    """(difference, n), each 4 bands x 3 tertiles, for one patient.

    difference is RMSE(edmd) - RMSE(base) in mg/dL; NaN under MIN_ORIGINS.
    The band is that of the CGM at the origin, not of the target.
    """
    rows, cols = band(cgm_now), tertile(iob_now)
    diff = np.full((len(BANDS), len(TERTILES)), np.nan)
    count = np.zeros(diff.shape, dtype=int)
    for i, j in np.ndindex(diff.shape):
        keep = (rows == i) & (cols == j)
        count[i, j] = keep.sum()
        if count[i, j] >= MIN_ORIGINS:
            a, b = (
                np.sqrt(np.mean((p[keep] - true[keep]) ** 2))
                for p in (edmd, base)
            )
            diff[i, j] = a - b
    return diff, count


def impulse_sum(model: Linear, steps=HORIZON):
    """h_1 + ... + h_24 with h_j = C A^(j-1) B, for (insulin, carbs).

    In normalized coordinates: the scales are positive, so the signs are
    those of the physical response. C selects row p, the glucose.
    """
    total, X = np.zeros(2), np.array(model.B)
    for _ in range(steps):
        total += X[model.p]
        X = model.A @ X
    return total
