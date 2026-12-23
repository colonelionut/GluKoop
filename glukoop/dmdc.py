"""Stage 4b: DMD with control (DMDc), the published baseline.

    models = fit_path(series, window, p, q, fractions)
    model = fit(series, window, p, q, fraction)
    pred = predict(model, series, origins, H)      # (n, H), mg/dL

The interface is that of glukoop.predictors, with the fraction of the full
rank in place of lam. The method is used as in the literature: the whole of
[A B] is learned, the shift and filter rows included, and the
regularization is a truncated SVD, not ridge. There are no exact rows, no
nesting, and DMDc is outside the ablation ladder.

With x_k and u_k from predictor_inputs.state on the normalized series (no
IOB1), one column per fit row::

    Omega = [X; U] ~ U_r S_r V_r',      [A B] = X' V_r S_r^-1 U_r'.

- One truncation, on Omega. The second projection of Proctor et al., on the
  basis of X', only serves the reduced model of the dynamic modes, which is
  not used here.
- Rank: r = max(1, round(fraction * full)), where full is the numerical
  rank of Omega. round is Python's: a half goes to the even integer.
- The constant is a row of x like any other. Its row is learned, so after a
  truncation A[0, 0] is no longer 1, and the constant drifts over the
  horizon. That is how the method behaves; info["constant"] reports it.

The code keeps one row per step, so its data matrix is Omega'.
"""

import numpy as np

from glukoop.predictor_inputs import _orders, state
from glukoop.predictors import (
    Linear,
    _check_filters,
    _horizon,
    _rollout,
    fit_scaler,
    scale,
)
from glukoop.splits import HORIZON, fit_origins

TIE = 1e-8  # relative gap under which two singular values are equal


def _fraction(fraction):
    fraction = float(fraction)
    if not 0 < fraction <= 1:  # also refuses NaN
        raise ValueError(f"fraction must be in (0, 1], not {fraction}")
    return fraction


class Truncated:
    """[A B] of x_{k+1} = A x_k + B u_k for many ranks, from one SVD.

    X, U and X1 have one row per step: x_k, u_k and x_{k+1}.
    """

    def __init__(self, X, U, X1):
        X, U, X1 = (np.asarray(M, dtype=np.float64) for M in (X, U, X1))
        if any(M.ndim != 2 or M.shape[0] != X.shape[0] for M in (X, U, X1)):
            raise ValueError(
                f"X {X.shape}, U {U.shape} and X1 {X1.shape} do not match"
            )
        if X.shape != X1.shape or 0 in X.shape:
            raise ValueError(f"X {X.shape} and X1 {X1.shape} do not match")
        omega = np.hstack([X, U])
        if not np.isfinite(omega).all() or not np.isfinite(X1).all():
            raise ValueError("X, U and X1 must be finite")
        self.n, self.d = omega.shape
        self._nx = X.shape[1]
        left, self._s, self._Vt = np.linalg.svd(omega, full_matrices=False)
        self._target = left.T @ X1
        eps = np.finfo(np.float64).eps
        kept = self._s > self._s[0] * max(omega.shape) * eps
        self.full_rank = int(np.count_nonzero(kept))
        if self.full_rank == 0:
            raise ValueError("X and U are zero")

    def rank(self, fraction):
        """The rank kept for a fraction of the full one, at least 1.

        A cut among equal singular values is moved after the last of them:
        inside the group the basis is arbitrary, so the model would depend
        on rounding errors, i.e. on the machine.
        """
        r = max(1, round(_fraction(fraction) * self.full_rank))
        s = self._s
        while r < self.full_rank and s[r] > s[r - 1] * (1 - TIE):
            r += 1
        return r

    def solve(self, r):
        """(A, B) from the r largest singular values."""
        if not 1 <= r <= self.full_rank:
            raise ValueError(f"r must be in [1, {self.full_rank}], not {r}")
        gain = self._target[:r] / self._s[:r, None]
        AB = (self._Vt[:r].T @ gain).T
        return AB[:, : self._nx].copy(), AB[:, self._nx :].copy()

    @property
    def cond(self):
        """Condition number of Omega, before any truncation."""
        if self._s[-1] == 0:
            return float("inf")
        return float(self._s[0] / self._s[-1])


def fit_path(series, window, p, q, fractions):
    """One model per fraction, in the order given, from a single SVD.

    window is train_window(d) for the final fit and tune_window(d) for
    tuning; scaler and coefficients use only the steps of window.

    info: dof (the rank kept: the coefficients of a row that are free),
    cond, n, columns, full_rank, fraction, constant (A[0, 0]) and rho_A,
    the spectral radius of A. A has no known block here.
    """
    p, q = _orders(p, q)
    fractions = [_fraction(f) for f in fractions]
    scaler = fit_scaler(series, window)
    _check_filters(series, window)
    origins = fit_origins(window, max(p, q) - 1)
    if len(origins) == 0:
        raise ValueError(f"{window} is too short for p = {p}, q = {q}")

    s = scale(series, scaler)
    k = np.asarray(origins)
    X, U = state(s, k, p, q)
    # The last k + 1 is the last step of window (fit_origins).
    X1, _ = state(s, k + 1, p, q)
    svd = Truncated(X, U, X1)

    models = []
    for fraction in fractions:
        r = svd.rank(fraction)
        A, B = svd.solve(r)
        A.setflags(write=False)
        B.setflags(write=False)
        info = {
            "dof": float(r),
            "cond": svd.cond,
            "n": svd.n,
            "columns": svd.d,
            "full_rank": svd.full_rank,
            "fraction": fraction,
            "constant": float(A[0, 0]),
            "rho_A": float(np.abs(np.linalg.eigvals(A)).max()),
        }
        models.append(Linear("dmdc", p, q, None, r, A, B, scaler, info))
    return models


def fit(series, window, p, q, fraction):
    """The model of one fraction; see fit_path."""
    return fit_path(series, window, p, q, [fraction])[0]


def predict(model, series, origins, H=HORIZON):
    """Predictions in mg/dL, shape (n, H): column h - 1 is g_{k+h}.

    As predictors.predict, on the state x_k: the input of step k is real,
    the later ones are 0 in physical units (basal insulin, no
    carbohydrates).
    """
    H = _horizon(H)
    s = scale(series, model.scaler)
    X, U = state(s, origins, model.p, model.q)
    mu, sigma = model.scaler.mu, model.scaler.sigma
    vf = np.array([(0.0 - mu[key]) / sigma[key] for key in ("i", "c")])
    out = _rollout(model.A, model.B, X, U, vf, model.p, H)
    with np.errstate(over="ignore", invalid="ignore"):
        return sigma["g"] * out + mu["g"]
