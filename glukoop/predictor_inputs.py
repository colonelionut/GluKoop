"""Stage 4: the input series the predictors see, and the state x_k of the
models.

The series are computed from the signals recorded in Stage 2c.

The state
---------
For an origin k, with p lags of g and q - 1 lags of each input:

    x_k = [1, g_{k-p+1} ... g_k, i_{k-q+1} ... i_{k-1},
           c_{k-q+1} ... c_{k-1}, IOB_k, COB_k]
    u_k = [i_k, c_k]

dim x = 1 + p + 2 (q - 1) + 2. Within each block the lag decreases to
the right: the oldest sample comes first, the newest last (..., g_{k-1},
g_k). The companion matrix of Stage 4b relies on this order, and
state_names gives it.

The builder only indexes: it scales nothing. The caller standardizes the
five series first (per key, with the scaler of the fit), and the target
g~_{k+1} = target(...) comes from the same scaled g, so that iterating
the one-step model stays coherent. Everything is float64.

window_series also returns iob1, the first of the two IOB stages: it is in
the propagated state (the rollout needs it to carry IOB exactly over the
horizon), but not in x_k, so SERIES leaves it out.
"""

import operator

import numpy as np

from glukoop.filters import _as_signal, cob, exponential_trace
from glukoop.simulate import SAMPLE_TIME

LEVELS = (0, 1)
INPUTS = ("insulin", "carbs", "rescue")


def announced(signals, level):
    """The announced carbohydrates (g per step) of an information level.

    Level 0 (primary): the predictor knows meals and rescue carbs.
    Level 1: it knows only the meals.
    """
    if level not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}, not {level}")
    carbs = _as_signal(signals["carbs"], "carbs")
    if level == 1:
        return carbs.copy()
    return carbs + _as_signal(signals["rescue"], "rescue")


def excess(insulin, basal):
    """Insulin above basal, max(insulin - basal * SAMPLE_TIME, 0)."""
    insulin = _as_signal(insulin, "insulin")
    basal = float(basal)
    if not np.isfinite(basal) or basal <= 0:
        raise ValueError(f"basal must be finite and > 0, not {basal}")
    step_basal = basal * SAMPLE_TIME  # U per step
    x = insulin - step_basal
    if (x < -1e-9 * step_basal).any():
        raise ValueError(
            "insulin below basal: is insulin in U per step and basal in U/min?"
        )
    return np.maximum(x, 0.0)


def window_series(signals, start, basal, tau_iob, tau_cob, level=0):
    """The series of inputs a predictor sees, from step start on.

    Indices are absolute: every array has the length of the recording, is
    NaN before start and finite from start. IOB (both stages, iob1 and iob)
    and COB start from 0 at start, because the device has only the window.
    tau_iob is the time constant of one IOB stage, the same for both.

    start must be an integer: a float raises TypeError instead of being
    truncated. level=True passes as level 1, since True == 1.
    """
    g = _as_signal(signals["cgm"], "cgm")
    n = g.size
    for key in INPUTS:
        if np.shape(signals[key]) != (n,):
            raise ValueError(f"{key} must have shape ({n},)")
    start = operator.index(start)  # an index: 1.9 is a bug of the caller
    if not 0 <= start < n:
        raise ValueError(f"start must be in [0, {n}), not {start}")

    part = {k: np.asarray(signals[k])[start:] for k in INPUTS}
    i = excess(part["insulin"], basal)
    c = announced(part, level)
    iob1 = exponential_trace(i, tau_iob, x0=0.0)
    raw = {
        "g": g[start:],
        "i": i,
        "c": c,
        "iob1": iob1,
        "iob": exponential_trace(iob1, tau_iob, x0=0.0),
        "cob": cob(c, tau_cob),
    }
    out = {}
    for key, x in raw.items():
        full = np.full(n, np.nan)
        full[start:] = x
        out[key] = full
    return out


SERIES = ("g", "i", "c", "iob", "cob")


def _orders(p, q):
    """p >= 1 lags of g, q >= 1 (q = 1: no input lag, only u_k)."""
    p, q = operator.index(p), operator.index(q)
    if p < 1 or q < 1:
        raise ValueError(f"p and q must be >= 1, not p={p}, q={q}")
    return p, q


def state_dim(p, q):
    p, q = _orders(p, q)
    return 1 + p + 2 * (q - 1) + 2


def state_names(p, q):
    """The column names of x, in order, e.g. "g[k-1]"; u is input_names.

    Lag decreasing within each block: g[k-p+1], ..., g[k-1], g[k].
    """
    p, q = _orders(p, q)

    def lag(key, j):
        return f"{key}[k]" if j == 0 else f"{key}[k-{j}]"

    return (
        ["1"]
        + [lag("g", j) for j in reversed(range(p))]
        + [lag("i", j) for j in reversed(range(1, q))]
        + [lag("c", j) for j in reversed(range(1, q))]
        + ["iob[k]", "cob[k]"]
    )


def input_names():
    """The column names of u."""
    return ["i[k]", "c[k]"]


def _series(series):
    """The five series as 1-D float64 arrays of one length (NaN allowed)."""
    out = {key: np.asarray(series[key], dtype=np.float64) for key in SERIES}
    n = out["g"].size
    for key, x in out.items():
        if x.shape != (n,):
            raise ValueError(f"{key} must have shape ({n},), not {x.shape}")
    return out, n


def _origins(origins, n, first, last):
    """Origins as a 1-D intp array, each in [first, n - last)."""
    k = np.asarray(origins)
    if k.size == 0:
        return np.zeros(0, dtype=np.intp)
    if k.ndim != 1 or k.dtype.kind not in "iu":
        raise ValueError("origins must be a 1-D sequence of integers")
    k = k.astype(np.intp)
    if k.min() < first or k.max() >= n - last:
        raise ValueError(
            f"origins must be in [{first}, {n - last}), "
            f"not [{k.min()}, {k.max()}]"
        )
    return k


def _lags(x, k, depth, skip):
    """Columns x_{k-depth+1} ... x_{k-skip}, oldest first, one row per k.

    sliding_window_view row r holds x_r ... x_{r+depth-1}, so row
    k - depth + 1 is x_{k-depth+1} ... x_k; the last skip columns are
    dropped. Fancy indexing copies the view.
    """
    if depth <= skip:
        return np.zeros((k.size, 0))
    windows = np.lib.stride_tricks.sliding_window_view(x, depth)
    return windows[k - depth + 1, : depth - skip]


def _finite(a, what):
    if not np.isfinite(a).all():
        rows = np.flatnonzero(~np.isfinite(a).all(axis=1))
        raise ValueError(
            f"{what} has NaN at {rows.size} origin(s), the first at row "
            f"{rows[0]}: does the history reach before the window?"
        )


def state(series, origins, p, q):
    """X (one row x_k per origin) and U (one row u_k), both float64.

    series: the output of window_series (scaled or not), absolute indices.
    origins: step indices k, e.g. splits.train_origins(d, lag) with
    lag >= max(p, q) - 1, so that no lag reaches before the window. A lag
    or an input that falls on a NaN step raises ValueError instead of
    entering the fit.

    X has shape (m, state_dim(p, q)) and U (m, 2), both C-contiguous
    copies, safe to hand to an SVD.
    """
    p, q = _orders(p, q)
    s, n = _series(series)
    k = _origins(origins, n, first=max(p, q) - 1, last=0)
    if k.size == 0:
        return np.zeros((0, state_dim(p, q))), np.zeros((0, 2))
    X = np.empty((k.size, state_dim(p, q)), dtype=np.float64)
    X[:, 0] = 1.0
    blocks = (
        _lags(s["g"], k, p, 0),
        _lags(s["i"], k, q, 1),
        _lags(s["c"], k, q, 1),
        s["iob"][k, None],
        s["cob"][k, None],
    )
    col = 1
    for b in blocks:
        X[:, col : col + b.shape[1]] = b
        col += b.shape[1]
    assert col == X.shape[1]
    U = np.ascontiguousarray(np.column_stack([s["i"][k], s["c"][k]]))
    _finite(X, "x")
    _finite(U, "u")
    return X, U


def target(series, origins):
    """g_{k+1} for each origin k (the same, scaled or not, g as in x)."""
    s, n = _series(series)
    k = _origins(origins, n, first=0, last=1)
    y = s["g"][k + 1].copy()
    _finite(y[:, None], "target")
    return y
