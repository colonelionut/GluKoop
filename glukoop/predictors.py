"""Stage 4: persistence, ARX and ARX + IOB/COB, behind one interface.

    models = fit_path(series, window, p, q, lams, kind)
    model = fit(series, window, p, q, lam, kind)
    pred = predict(model, series, origins, H)      # (n, H), mg/dL
    pred = persistence(series, origins, H)         # (n, H), mg/dL

series is the output of window_series, in physical units: scaling happens
inside fit and predict, with the scaler of the model. pred[:, h - 1] is the
prediction of g_{k+h}; column(minutes) gives that index.

ARX and ARX + IOB/COB are the same fit with a mask on the columns of the
regression, so ARX is nested in ARX + IOB/COB by construction.

The propagated state
--------------------
In normalized coordinates (one scaler per physical signal), with x_k and
u_k from predictor_inputs.state::

    z_k = [x_k, iob1_k],        v_k = [i_k, c_k],
    z_{k+1} = A z_k + B v_k,    dim z = p + 2 q + 2.

====================  =================  ============================
block                 indices in z       next value
====================  =================  ============================
constant              0                  1
lags of g             1 ... p - 1        shift
g_{k+1} (newest)      p                  LEARNED: b0, beta
lags of i             p+1 ... p+q-1      shift; the newest is i_k
lags of c             p+q ... p+2q-2     shift; the newest is c_k
IOB                   p + 2q - 1         filter, driven by IOB1
COB                   p + 2q             filter, driven by c
IOB1                  p + 2q + 1         filter, driven by i
====================  =================  ============================

Only row p is learned, by ridge regression with an unpenalized intercept.
IOB1 is never a regressor: its coefficient in row p is exactly 0. With
q = 1 the blocks of input lags are empty.

A is block triangular (nothing but the g rows depends on g), so its
eigenvalues are 1, alpha_I twice, alpha_C, 2 (q - 1) zeros and the roots of
the AR polynomial. Only the last are learned; info["rho_g"] is their
largest modulus. The spectrum is never read from eig(A): the double alpha_I
and the zeros are defective, and eig scatters them.

Unstable models are propagated as they are (PROTOCOL.md, Stage 4): the
predictions are neither clipped nor replaced, and may be inf or NaN.
"""

import operator
from dataclasses import dataclass

import numpy as np

from glukoop.filters import TAU_COB, TAU_IOB, decay
from glukoop.predictor_inputs import (
    _finite,
    _orders,
    _origins,
    state,
    state_dim,
    target,
)
from glukoop.simulate import SAMPLE_TIME
from glukoop.splits import HORIZON, fit_origins

SIGNALS = ("g", "i", "c", "iob1", "iob", "cob")
KINDS = ("arx", "arx_iob_cob")


# Scalers


@dataclass(frozen=True)
class Scaler:
    """Mean and standard deviation of each signal, on the fit window."""

    mu: dict[str, float]
    sigma: dict[str, float]


def _window(window, n):
    """window as a slice; a range of consecutive steps inside [0, n)."""
    if not isinstance(window, range) or window.step != 1:
        raise ValueError(f"window must be a range of step 1, not {window!r}")
    if len(window) == 0:
        raise ValueError(f"empty window {window}")
    if window.start < 0 or window.stop > n:
        raise ValueError(f"{window} is not inside [0, {n})")
    return slice(window.start, window.stop)


def _signals(series, keys):
    """The signals keys of series, as 1-D float64 arrays of one length."""
    missing = [key for key in keys if key not in series]
    if missing:
        raise ValueError(f"series has no {missing}")
    out = {key: np.asarray(series[key], dtype=np.float64) for key in keys}
    shapes = {key: x.shape for key, x in out.items()}
    if len(set(shapes.values())) != 1 or out[keys[0]].ndim != 1:
        raise ValueError(f"signals must be 1-D, of one length, not {shapes}")
    return out


def fit_scaler(series, window):
    """The scaler of all six signals on every step of window (ddof = 0).

    window is a range of splits: train_window(d) for the final fit,
    tune_window(d) for tuning. The burn-in steps count: the device has
    them. Nothing outside window is read.
    """
    signals = _signals(series, SIGNALS)
    rows = _window(window, signals["g"].size)
    mu, sigma = {}, {}
    for key, full in signals.items():
        x = full[rows]
        if not np.isfinite(x).all():
            raise ValueError(
                f"{key} is not finite in {window}: does the window begin "
                "before the start of window_series?"
            )
        m, s = float(np.mean(x)), float(np.std(x))
        # A constant signal has s of the order of the rounding of its mean.
        if s <= 1e-12 * max(1.0, abs(m)):
            raise ValueError(f"{key} is constant in {window}")
        mu[key], sigma[key] = m, s
    return Scaler(mu, sigma)


def scale(series, scaler):
    """(v - mu) / sigma for every signal of scaler: new arrays, NaN kept."""
    signals = _signals(series, tuple(scaler.mu))
    return {
        key: (x - scaler.mu[key]) / scaler.sigma[key]
        for key, x in signals.items()
    }


# Ridge regression


def _penalty(lam):
    lam = float(lam)
    if not np.isfinite(lam) or lam < 0:
        raise ValueError(f"lam must be finite and >= 0, not {lam}")
    return lam


class Ridge:
    """min ||Y - 1 b0' - F beta||^2 + lam n ||beta||^2, for many lam.

    One SVD of the centered F serves every lam and every column of Y
    (PROTOCOL.md, Numerical conventions, 1). The intercept b0 is not
    penalized, so F must not contain the constant.
    """

    def __init__(self, F, Y):
        F = np.asarray(F, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64)
        if Y.ndim == 1:
            Y = Y[:, None]
        if F.ndim != 2 or Y.ndim != 2 or F.shape[0] != Y.shape[0]:
            raise ValueError(f"F {F.shape} and Y {Y.shape} do not match")
        if 0 in F.shape or 0 in Y.shape:
            raise ValueError(f"F {F.shape} or Y {Y.shape} is empty")
        if not np.isfinite(F).all() or not np.isfinite(Y).all():
            raise ValueError("F and Y must be finite")
        self.n, self.d = F.shape
        self._f_mean, self._y_mean = F.mean(axis=0), Y.mean(axis=0)
        U, self._s, self._Vt = np.linalg.svd(
            F - self._f_mean, full_matrices=False
        )
        self._UtY = U.T @ (Y - self._y_mean)

    def _kept(self):
        """The components above the rounding of the SVD, as in lstsq."""
        eps = np.finfo(np.float64).eps
        return self._s > self._s[0] * max(self.n, self.d) * eps

    def solve(self, lam):
        """(b0, beta), of shapes (t,) and (d, t).

        lam = 0 gives the minimum-norm least-squares solution; it is for
        the tests, the grid of the protocol begins at 1e-4.
        """
        lam, s = _penalty(lam), self._s
        gain = np.zeros_like(s)
        if lam == 0:
            kept = self._kept()
            gain[kept] = 1 / s[kept]
        else:
            gain = s / (s**2 + lam * self.n)
        beta = self._Vt.T @ (gain[:, None] * self._UtY)
        return self._y_mean - self._f_mean @ beta, beta

    def dof(self, lam):
        """Effective degrees of freedom, without the intercept."""
        lam, s2 = _penalty(lam), self._s**2
        if lam == 0:
            return float(np.count_nonzero(self._kept()))
        return float(np.sum(s2 / (s2 + lam * self.n)))

    @property
    def cond(self):
        """Condition number of the centered F; inf if it is singular."""
        if self._s[-1] == 0:
            return float("inf")
        return float(self._s[0] / self._s[-1])


# The linear system


@dataclass(frozen=True, eq=False)  # == on arrays has no single truth value
class Linear:
    """A fitted model z_{k+1} = A z_k + B v_k, in normalized coordinates.

    A and B are read-only: copy them to build another model. Two models are
    equal only if they are the same object.

    lam is None for DMDc and rank is None for every other model. info:
    dof, cond, n (rows of the fit), columns (of the regression, without the
    constant), rho_g (largest modulus of the AR roots) and rho_A.
    """

    kind: str
    p: int
    q: int
    lam: float | None
    rank: int | None
    A: np.ndarray
    B: np.ndarray
    scaler: Scaler
    info: dict


def _filter_row(alpha, sy, my, sw, mw):
    """y_{k+1} = alpha y_k + (1 - alpha) w_k in normalized coordinates.

    Returns the coefficients of y~, of w~ and of the constant.
    """
    beta = 1 - alpha
    return alpha, beta * sw / sy, ((alpha - 1) * my + beta * mw) / sy


def _known_rows(p, q, scaler):
    """A and B with every exact row; row p, the glucose, is left at 0."""
    nx = state_dim(p, q)
    iob, cob, iob1 = nx - 2, nx - 1, nx
    A, B = np.zeros((nx + 1, nx + 1)), np.zeros((nx + 1, 2))
    A[0, 0] = 1.0
    for j in range(1, p):
        A[j, j + 1] = 1.0
    if q > 1:  # q = 1: no input lags, and p + q - 1 would be the row of g
        for col, newest in enumerate((p + q - 1, p + 2 * q - 2)):
            for j in range(newest - (q - 2), newest):
                A[j, j + 1] = 1.0
            B[newest, col] = 1.0

    mu, sigma = scaler.mu, scaler.sigma
    a_i, a_c = decay(TAU_IOB), decay(TAU_COB)

    def row(alpha, y, w):
        return _filter_row(alpha, sigma[y], mu[y], sigma[w], mu[w])

    A[iob, iob], A[iob, iob1], A[iob, 0] = row(a_i, "iob", "iob1")
    A[cob, cob], B[cob, 1], A[cob, 0] = row(a_c, "cob", "c")
    A[iob1, iob1], B[iob1, 0], A[iob1, 0] = row(a_i, "iob1", "i")
    return A, B


def _mask(kind, p, q):
    """The columns of [x without the constant, u] that kind regresses on."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, not {kind!r}")
    nx = state_dim(p, q)
    keep = np.ones(nx - 1 + 2, dtype=bool)
    if kind == "arx":
        keep[[nx - 3, nx - 2]] = False  # IOB and COB, the last two of x
    return keep


def _with_glucose_row(A, B, p, b0, coef):
    """Read-only copies of A and B with the learned row.

    coef is on [x[1:], u].
    """
    A, B = A.copy(), B.copy()
    A[p, 0] = b0
    A[p, 1:-1] = coef[:-2]  # the last column, IOB1, stays 0
    B[p] = coef[-2:]
    A.setflags(write=False)  # frozen=True does not protect the contents
    B.setflags(write=False)
    return A, B


def _radius(A, p):
    """Largest modulus of the eigenvalues of the g block (the AR roots)."""
    return float(np.abs(np.linalg.eigvals(A[1 : p + 1, 1 : p + 1])).max())


def _check_filters(series, window):
    """The IOB/COB series obey the filters that the rollout uses.

    A series built with another tau would be fitted on one filter and
    propagated with another, without any visible error.
    """
    signals = _signals(series, SIGNALS)
    rows = _window(window, signals["g"].size)
    s = {key: x[rows] for key, x in signals.items()}
    a_i, a_c = decay(TAU_IOB), decay(TAU_COB)
    filters = (("iob1", "i", a_i), ("iob", "iob1", a_i), ("cob", "c", a_c))
    for y, w, a in filters:
        after = a * s[y][:-1] + (1 - a) * s[w][:-1]
        # Rounding is about 1e-16 of the peak; another tau shows at 1e-3.
        if (np.abs(s[y][1:] - after) > 1e-9 * np.abs(s[y]).max()).any():
            raise ValueError(
                f"{y} does not follow its filter in {window}: was "
                "window_series called with TAU_IOB and TAU_COB?"
            )


def fit_path(series, window, p, q, lams, kind):
    """One model per lam, in the order of lams, from a single SVD.

    window is train_window(d) for the final fit and tune_window(d) for
    tuning; scaler and coefficients use only the steps of window.
    """
    p, q = _orders(p, q)
    keep = _mask(kind, p, q)
    lams = [_penalty(lam) for lam in lams]
    scaler = fit_scaler(series, window)
    _check_filters(series, window)
    rows = fit_origins(window, max(p, q) - 1)
    if len(rows) == 0:
        raise ValueError(f"{window} is too short for p = {p}, q = {q}")

    s = scale(series, scaler)
    X, U = state(s, rows, p, q)
    F = np.hstack([X[:, 1:], U])[:, keep]
    ridge = Ridge(F, target(s, rows))

    A0, B0 = _known_rows(p, q, scaler)
    models = []
    for lam in lams:
        b0, beta = ridge.solve(lam)
        coef = np.zeros(keep.size)
        coef[keep] = beta[:, 0]
        A, B = _with_glucose_row(A0, B0, p, b0[0], coef)
        rho_g = _radius(A, p)
        info = {
            "dof": ridge.dof(lam),
            "cond": ridge.cond,
            "n": ridge.n,
            "columns": ridge.d,
            "rho_g": rho_g,
            # The other eigenvalues are 1 (the constant), the filter poles
            # in (0, 1) and zeros.
            "rho_A": max(1.0, rho_g),
        }
        models.append(Linear(kind, p, q, lam, None, A, B, scaler, info))
    return models


def fit(series, window, p, q, lam, kind):
    """The model of one lam; see fit_path."""
    return fit_path(series, window, p, q, [lam], kind)[0]


# Prediction


def _horizon(H):
    H = operator.index(H)
    if not 1 <= H <= HORIZON:
        raise ValueError(f"H must be in [1, {HORIZON}], not {H}")
    return H


def _rollout(A, B, Z, v0, vf, p, H):
    """Normalized g over H steps, for all origins (rows of Z) at once.

    v0 (one row per origin) is the real input of step k, known at k and
    applied at k; vf is the assumed input of every later step. An unstable
    model may overflow: inf and NaN are returned as they are.
    """
    out = np.empty((Z.shape[0], H))
    with np.errstate(over="ignore", invalid="ignore"):
        for j in range(H):
            Z = Z @ A.T + (v0 if j == 0 else vf) @ B.T
            out[:, j] = Z[:, p]
    return out


def predict(model, series, origins, H=HORIZON):
    """Predictions in mg/dL, shape (n, H): column h - 1 is g_{k+h}.

    Only the steps up to k are used. After k, insulin is basal and there
    are no carbohydrates: 0 in physical units, which is not 0 in normalized
    ones.
    """
    H = _horizon(H)
    p, q, scaler = model.p, model.q, model.scaler
    s = scale(series, scaler)
    X, U = state(s, origins, p, q)
    k = _origins(origins, s["g"].size, first=max(p, q) - 1, last=0)
    iob1 = s["iob1"][k, None]
    _finite(iob1, "iob1")
    mu, sigma = scaler.mu, scaler.sigma
    vf = np.array([(0.0 - mu[key]) / sigma[key] for key in ("i", "c")])
    out = _rollout(model.A, model.B, np.hstack([X, iob1]), U, vf, p, H)
    with np.errstate(over="ignore", invalid="ignore"):
        return sigma["g"] * out + mu["g"]


def persistence(series, origins, H=HORIZON):
    """g_k repeated over the horizon, shape (n, H), mg/dL. No fit."""
    H = _horizon(H)
    g = _signals(series, ("g",))["g"]
    now = g[_origins(origins, g.size, first=0, last=0), None]
    _finite(now, "g")
    return np.repeat(now, H, axis=1)


def system(model):
    """(A, B, C) in normalized coordinates; C, one row, selects g_k."""
    C = np.zeros((1, model.A.shape[0]))
    C[0, model.p] = 1.0
    return model.A, model.B, C


# Scoring


def column(minutes):
    """The column of a prediction array for a horizon in minutes."""
    minutes = operator.index(minutes)
    h, rest = divmod(minutes, SAMPLE_TIME)
    if rest or not 1 <= h <= HORIZON:
        raise ValueError(
            f"minutes must be a multiple of {SAMPLE_TIME} in "
            f"[{SAMPLE_TIME}, {HORIZON * SAMPLE_TIME}], not {minutes}"
        )
    return h - 1


def rmse(pred, truth, origins, minutes):
    """RMSE at one horizon against truth, a signal with absolute indices.

    inf if a prediction at that horizon is not finite (a failed model). A
    truth that is not finite is an error of the caller: ValueError.
    """
    col = column(minutes)
    pred = np.asarray(pred, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    if truth.ndim != 1:
        raise ValueError(f"truth must be 1-D, not {truth.ndim}-D")
    k = _origins(origins, truth.size, first=0, last=col + 1)
    if k.size == 0:
        raise ValueError("no origins to score")
    if pred.ndim != 2 or pred.shape[0] != k.size or pred.shape[1] <= col:
        raise ValueError(
            f"pred has shape {pred.shape}: {k.size} rows and more than "
            f"{col} columns are needed"
        )
    y = truth[k + col + 1]
    _finite(y[:, None], "truth")
    if not np.isfinite(pred[:, col]).all():
        return float("inf")
    with np.errstate(over="ignore"):
        return float(np.sqrt(np.mean((pred[:, col] - y) ** 2)))
