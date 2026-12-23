"""Stage 4b: the Koopman predictor, structured EDMD.

    models = fit_path(series, window, p, q, lams)
    model = fit(series, window, p, q, lam)
    pred = predict(model, series, origins, H)      # (n, H), mg/dL

The interface is that of glukoop.predictors, and so are the scalers, the
ridge regression, the exact rows and the rollout. EDMD is ARX + IOB/COB with
six quadratic observables added to the state.

The dictionary
--------------
From the normalized series g, IOB (the output of the cascade, not its first
stage) and COB, at every step::

    psi = [g^2, g IOB, g COB, IOB^2, IOB COB, COB^2],

each standardized again with its own scaler, on the same window. g IOB is
the term with a clear physical meaning: insulin acts in proportion to
glucose. The other products complete the quadratic monomials.

The lifted state
----------------
::

    zE_k = [z_k, psi_k],    zE_{k+1} = A zE_k + B v_k,

with z_k = [x_k, iob1_k] as in glukoop.predictors, of dimension
nz = p + 2 q + 2; psi has the indices nz ... nz + 5.

- Learned: row p (glucose) and the six rows of psi, by one ridge regression
  of [g_{k+1}, psi_{k+1}] on [x_k without the constant, psi_k, u_k]. IOB1 is
  not a regressor: its coefficient is exactly 0 in the seven rows.
- Exact: all the other rows, those of ARX + IOB/COB, with 0 on psi.

The prediction is linear in the lifted state. psi is computed from the data
once, at the origin; afterwards it comes from its learned rows. The products
are never recomputed (no re-lifting).

Diagnostics (info)
------------------
dof, cond, n, columns as for ARX, and

- closure: for each observable, 1 - R^2 of its row on the fit rows. Near 0,
  the row is almost closed; the dictionary is an invariant subspace only if
  all of them are.
- rho_M: the largest modulus of the learned eigenvalues, those of
  M = A[J, J] with J the lags of g and psi. No exact row depends on these,
  so A is block triangular and the rest of its spectrum is known.
- rho_A = max(1, rho_M).

Unstable models are propagated as they are, as in glukoop.predictors.
"""

from dataclasses import dataclass
from itertools import combinations_with_replacement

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
from glukoop.predictors import (
    Linear,
    Ridge,
    Scaler,
    _check_filters,
    _horizon,
    _known_rows,
    _penalty,
    _rollout,
    _window,
    fit_scaler,
    scale,
)
from glukoop.splits import HORIZON, fit_origins

# The order of psi in the state, and the two factors of each product.
OBSERVABLES = {
    "gg": ("g", "g"),
    "gi": ("g", "iob"),
    "gc": ("g", "cob"),
    "ii": ("iob", "iob"),
    "ic": ("iob", "cob"),
    "cc": ("cob", "cob"),
}
N_PSI = len(OBSERVABLES)


@dataclass(frozen=True, eq=False)
class Edmd(Linear):
    """A Linear model on the lifted state; psi_scaler scales the products.

    scaler is that of the signals, as for ARX. A and B are read-only.
    """

    psi_scaler: Scaler


# The dictionary


def _products(s):
    """The six products of the normalized series s, not yet standardized."""
    return {key: s[a] * s[b] for key, (a, b) in OBSERVABLES.items()}


def fit_psi_scaler(s, window):
    """The scaler of the products on every step of window (ddof = 0).

    s holds the normalized series. The rules are those of fit_scaler, and
    nothing outside window is read.
    """
    rows = _window(window, s["g"].size)
    mu, sigma = {}, {}
    for key, full in _products(s).items():
        x = full[rows]
        if not np.isfinite(x).all():
            raise ValueError(f"{key} is not finite in {window}")
        mu[key], sigma[key] = float(np.mean(x)), float(np.std(x))
        if sigma[key] <= 1e-12 * max(1.0, abs(mu[key])):
            raise ValueError(f"{key} is constant in {window}")
    return Scaler(mu, sigma)


def observables(s, psi_scaler):
    """psi at every step of the normalized series s, shape (steps, 6)."""
    scaled = scale(_products(s), psi_scaler)
    return np.column_stack([scaled[key] for key in OBSERVABLES])


# The fit


def _learned(p, q):
    """The learned rows (g, then psi) and J, the block of the spectrum."""
    nz = state_dim(p, q) + 1
    psi = list(range(nz, nz + N_PSI))
    return [p, *psi], [*range(1, p + 1), *psi]


def _exact_rows(p, q, scaler):
    """A and B of the lifted state with the rows of ARX + IOB/COB.

    The learned rows are left at 0, and so are the columns of psi.
    """
    A0, B0 = _known_rows(p, q, scaler)
    nz = A0.shape[0]
    A, B = np.zeros((nz + N_PSI, nz + N_PSI)), np.zeros((nz + N_PSI, 2))
    A[:nz, :nz], B[:nz] = A0, B0
    return A, B


def _with_learned_rows(A, B, p, q, b0, beta):
    """Read-only copies of A and B with the seven learned rows.

    b0 (7,) and beta (d, 7) are the solution of the regression on
    [x[1:], psi, u]: one column per row, g first.
    """
    A, B = A.copy(), B.copy()
    rows, _ = _learned(p, q)
    nx = state_dim(p, q)
    A[rows, 0] = b0
    A[rows, 1:nx] = beta[: nx - 1].T
    A[rows, nx + 1 :] = beta[nx - 1 : -2].T  # column nx, IOB1, stays 0
    B[rows] = beta[-2:].T
    A.setflags(write=False)
    B.setflags(write=False)
    return A, B


def _closure(F, Psi, b0, beta):
    """1 - R^2 of each psi row on the fit rows; NaN if psi is constant."""
    left = np.sum((Psi - b0 - F @ beta) ** 2, axis=0)
    total = np.sum((Psi - Psi.mean(axis=0)) ** 2, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        share = np.where(total > 0, left / total, np.nan)
    return dict(zip(OBSERVABLES, share.tolist(), strict=True))


def fit_path(series, window, p, q, lams):
    """One model per lam, in the order of lams, from a single SVD.

    series is the output of window_series, in physical units. window is
    train_window(d) for the final fit and tune_window(d) for tuning; both
    scalers and the coefficients use only the steps of window. The same
    penalty lam n applies to the seven learned rows.
    """
    p, q = _orders(p, q)
    lams = [_penalty(lam) for lam in lams]
    scaler = fit_scaler(series, window)
    _check_filters(series, window)
    origins = fit_origins(window, max(p, q) - 1)
    if len(origins) == 0:
        raise ValueError(f"{window} is too short for p = {p}, q = {q}")

    s = scale(series, scaler)
    psi_scaler = fit_psi_scaler(s, window)
    psi = observables(s, psi_scaler)
    k = np.asarray(origins)
    X, U = state(s, k, p, q)
    F = np.hstack([X[:, 1:], psi[k], U])
    # The last k + 1 is the last step of window (fit_origins).
    Y = np.column_stack([target(s, k), psi[k + 1]])
    ridge = Ridge(F, Y)

    A0, B0 = _exact_rows(p, q, scaler)
    _, J = _learned(p, q)
    models = []
    for lam in lams:
        b0, beta = ridge.solve(lam)
        A, B = _with_learned_rows(A0, B0, p, q, b0, beta)
        rho_M = float(np.abs(np.linalg.eigvals(A[np.ix_(J, J)])).max())
        info = {
            "dof": ridge.dof(lam),
            "cond": ridge.cond,
            "n": ridge.n,
            "columns": ridge.d,
            "closure": _closure(F, Y[:, 1:], b0[1:], beta[:, 1:]),
            "rho_M": rho_M,
            "rho_A": max(1.0, rho_M),
        }
        models.append(
            Edmd("edmd", p, q, lam, None, A, B, scaler, info, psi_scaler)
        )
    return models


def fit(series, window, p, q, lam):
    """The model of one lam; see fit_path."""
    return fit_path(series, window, p, q, [lam])[0]


# Prediction


def lift(model, series, origins):
    """zE_k and v_k at the origins: the only place where psi is computed.

    Both are normalized, one row per origin, and use only steps up to k.
    """
    p, q = model.p, model.q
    s = scale(series, model.scaler)
    X, U = state(s, origins, p, q)
    k = _origins(origins, s["g"].size, first=max(p, q) - 1, last=0)
    iob1 = s["iob1"][k, None]
    _finite(iob1, "iob1")
    # The factors of the products are in X, so psi[k] is finite, too.
    psi = observables(s, model.psi_scaler)[k]
    return np.hstack([X, iob1, psi]), U


def predict(model, series, origins, H=HORIZON):
    """Predictions in mg/dL, shape (n, H): column h - 1 is g_{k+h}.

    As predictors.predict, on the lifted state: the input of step k is
    real, the later ones are 0 in physical units (basal insulin, no
    carbohydrates).
    """
    H = _horizon(H)
    Z, U = lift(model, series, origins)
    mu, sigma = model.scaler.mu, model.scaler.sigma
    vf = np.array([(0.0 - mu[key]) / sigma[key] for key in ("i", "c")])
    out = _rollout(model.A, model.B, Z, U, vf, model.p, H)
    with np.errstate(over="ignore", invalid="ignore"):
        return sigma["g"] * out + mu["g"]


# Diagnostics


def learned_eigenvalues(model):
    """The eigenvalues of M: p for the lags of g and 6 for psi."""
    _, J = _learned(model.p, model.q)
    return np.linalg.eigvals(model.A[np.ix_(J, J)])


def lattice_distance(model, linear):
    """Distance of each learned eigenvalue to the lattice of linear.

    linear is an ARX + IOB/COB model. If the dictionary spanned an
    invariant subspace, the eigenvalues of the quadratic observables would
    be products of two linear ones: the AR roots, alpha_I and alpha_C. The
    lattice holds the AR roots and all such products. A description of the
    model, not a test. In the order of learned_eigenvalues.
    """
    p = linear.p
    roots = np.linalg.eigvals(linear.A[1 : p + 1, 1 : p + 1])
    poles = [*roots, decay(TAU_IOB), decay(TAU_COB)]
    pairs = [a * b for a, b in combinations_with_replacement(poles, 2)]
    lattice = np.array([*roots, *pairs])
    values = learned_eigenvalues(model)
    return np.abs(values[:, None] - lattice).min(axis=1)


def count_outside(pred, low=0.0, high=1000.0):
    """How many predictions are outside [low, high] mg/dL or not finite.

    Counted and reported; the predictions are not changed.
    """
    pred = np.asarray(pred, dtype=np.float64)
    return int(np.count_nonzero(~((pred >= low) & (pred <= high))))
