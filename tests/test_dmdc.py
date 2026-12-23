"""Tests for DMDc (Stage 4b), the published baseline."""

import warnings
from dataclasses import replace

import numpy as np
import pytest
from koopman_data import (
    WINDOW,
    N,
    copies,
    garbage_outside,
    make_bilinear,
    r00_exists,
    r00_series,
)
from numpy.testing import assert_allclose, assert_array_equal

from glukoop import predictors, splits
from glukoop.dmdc import Truncated, fit, fit_path, predict
from glukoop.filters import exponential_trace
from glukoop.predictor_inputs import state, state_dim
from glukoop.predictors import fit_scaler, rmse, scale, system
from glukoop.splits import HORIZON, SCORE_HORIZON

FRACTIONS = (0.25, 0.5, 0.75, 1.0)
ORDERS = [(1, 1), (3, 1), (3, 6), (12, 24)]


@pytest.fixture(scope="module")
def noisy():
    return make_bilinear(seed=1, noise=2.0)


def matrices(series, p, q, window=WINDOW):
    """The fit matrices X, U and X1, one row per step."""
    s = scale(series, fit_scaler(series, window))
    k = np.arange(window.start + max(p, q) - 1, window.stop - 1)
    X, U = state(s, k, p, q)
    return X, U, state(s, k + 1, p, q)[0]


def known_system(n=300, seed=0):
    """Data of a known x+ = A x + B u; the inputs excite every direction."""
    rng = np.random.default_rng(seed)
    A = np.array([[0.8, 0.2, 0.0], [-0.1, 0.7, 0.3], [0.0, 0.1, 0.5]])
    B = np.array([[1.0, 0.0], [0.5, -1.0], [0.0, 2.0]])
    U, x = rng.standard_normal((n, 2)), np.zeros((n + 1, 3))
    for k in range(n):
        x[k + 1] = A @ x[k] + B @ U[k]
    return A, B, x[:-1], U, x[1:]


# 1 and 2: the operator


@pytest.mark.parametrize("p,q", ORDERS)
def test_full_rank_is_least_squares(noisy, p, q):
    X, U, X1 = matrices(noisy, p, q)
    omega = np.c_[X, U]
    AB = np.linalg.lstsq(omega, X1, rcond=None)[0].T
    model = fit(noisy, WINDOW, p, q, 1.0)
    nx = state_dim(p, q)
    assert model.A.shape == (nx, nx) and model.B.shape == (nx, 2)
    assert model.rank == model.info["full_rank"] == nx + 2
    # atol: the entries of a shift row are 0 or 1 up to rounding times cond
    found = np.c_[model.A, model.B]
    assert_allclose(found, AB, rtol=1e-9, atol=1e-10)


def test_recovers_a_known_system():
    A, B, X, U, X1 = known_system()
    svd = Truncated(X, U, X1)
    assert svd.full_rank == svd.rank(1.0) == 5
    found_A, found_B = svd.solve(5)
    assert_allclose(found_A, A, atol=1e-8)
    assert_allclose(found_B, B, atol=1e-8)


@pytest.mark.parametrize("r", [1, 2, 3, 4, 5])
def test_truncation_by_the_definition(r):
    # [A B] = X' V_r S_r^-1 U_r', with Omega one column per step
    _, _, X, U, X1 = known_system()
    X1 = X1 + 0.1 * np.random.default_rng(1).standard_normal(X1.shape)
    left, s, Vt = np.linalg.svd(np.vstack([X.T, U.T]), full_matrices=False)
    AB = X1.T @ Vt[:r].T @ np.diag(1 / s[:r]) @ left[:, :r].T
    A, B = Truncated(X, U, X1).solve(r)
    assert_allclose(np.c_[A, B], AB, atol=1e-12)
    # and it is the pseudoinverse of the truncated Omega
    omega = left[:, :r] @ np.diag(s[:r]) @ Vt[:r]
    pinv = np.linalg.pinv(omega, rcond=1e-10)
    assert_allclose(np.c_[A, B], X1.T @ pinv, atol=1e-10)


# 3: the rank


@pytest.mark.parametrize("p,q", ORDERS)
def test_rank_grows_with_the_fraction(noisy, p, q):
    svd = Truncated(*matrices(noisy, p, q))
    ranks = [svd.rank(f) for f in np.linspace(1e-6, 1, 60)]
    assert ranks[0] == 1 and ranks[-1] == svd.full_rank
    assert all(a <= b for a, b in zip(ranks, ranks[1:], strict=False))
    path = fit_path(noisy, WINDOW, p, q, FRACTIONS)
    full = p + 2 * q + 3
    assert [m.rank for m in path] == [
        max(1, round(f * full)) for f in FRACTIONS
    ]


def test_rank_of_a_deficient_matrix():
    # A repeated column: the full rank is the numerical one, and the
    # solution has the minimum norm, as lstsq.
    _, _, X, U, X1 = known_system()
    X, X1 = np.c_[X, X[:, 0]], np.c_[X1, X1[:, 0]]
    svd = Truncated(X, U, X1)
    assert svd.d == 6 and svd.full_rank == svd.rank(1.0) == 5
    assert svd.cond > 1e14
    A, B = svd.solve(5)
    AB = np.linalg.lstsq(np.c_[X, U], X1, rcond=None)[0].T
    assert_allclose(np.c_[A, B], AB, atol=1e-10)
    with pytest.raises(ValueError, match="r must be"):
        svd.solve(6)
    with pytest.raises(ValueError, match="r must be"):
        svd.solve(0)


def test_cond_of_a_zero_column():
    _, _, X, U, X1 = known_system()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        svd = Truncated(np.c_[0 * X[:, 0], X], U, np.c_[0 * X[:, 0], X1])
        assert svd.cond == np.inf
        assert svd.full_rank == 5


# The constant and the diagnostics


def test_constant_row_is_learned(noisy):
    path = fit_path(noisy, WINDOW, 3, 6, FRACTIONS)
    for model in path:
        assert model.info["constant"] == model.A[0, 0]
    assert_allclose(path[-1].A[0], np.eye(state_dim(3, 6))[0], atol=1e-10)
    assert abs(path[0].A[0, 0] - 1) > 1e-6


def test_info(noisy):
    p, q = 3, 6
    X, U, _ = matrices(noisy, p, q)
    for model, f in zip(
        fit_path(noisy, WINDOW, p, q, FRACTIONS), FRACTIONS, strict=True
    ):
        info = model.info
        assert (model.kind, model.lam) == ("dmdc", None)
        assert (info["n"], info["columns"]) == (594, 18)
        assert info["dof"] == model.rank and info["fraction"] == f
        assert_allclose(info["cond"], np.linalg.cond(np.c_[X, U]), rtol=1e-9)
        assert info["rho_A"] == np.abs(np.linalg.eigvals(model.A)).max()


# 5: one step, and the rollout


@pytest.mark.parametrize("fraction", FRACTIONS)
@pytest.mark.parametrize("p,q", ORDERS)
def test_one_step_is_the_regression(noisy, p, q, fraction):
    # Independent of Truncated: least squares on the r leading scores.
    model = fit(noisy, WINDOW, p, q, fraction)
    X, U, X1 = matrices(noisy, p, q)
    omega = np.c_[X, U]
    Vt = np.linalg.svd(omega, full_matrices=False)[2][: model.rank]
    scores = omega @ Vt.T
    fitted = scores @ np.linalg.lstsq(scores, X1[:, p], rcond=None)[0]
    k = np.arange(WINDOW.start + max(p, q) - 1, WINDOW.stop - 1)
    pred = predict(model, noisy, k, 1)[:, 0]
    mu, sigma = model.scaler.mu["g"], model.scaler.sigma["g"]
    assert_allclose(pred, sigma * fitted + mu, rtol=1e-10, atol=1e-9)


@pytest.mark.parametrize("fraction", [0.5, 1.0])
@pytest.mark.parametrize("p,q", ORDERS)
def test_rollout_against_naive_loop(noisy, p, q, fraction):
    model = fit(noisy, WINDOW, p, q, fraction)
    mu, sigma = model.scaler.mu, model.scaler.sigma
    s = scale(noisy, model.scaler)
    origins = [40, 101, 350, 351, 698, N - 1]
    pred = predict(model, noisy, origins)
    assert pred.shape == (6, HORIZON)
    for row, k in zip(pred, origins, strict=True):
        x = state(s, [k], p, q)[0][0]
        i, c = noisy["i"][k], noisy["c"][k]  # the real input at k ...
        for value in row:
            u = [
                (i - mu["i"]) / sigma["i"],
                (c - mu["c"]) / sigma["c"],
            ]
            x = model.A @ x + model.B @ u
            i = c = 0.0  # ... then basal insulin and no carbohydrates
            assert_allclose(
                value, sigma["g"] * x[p] + mu["g"], rtol=1e-10, atol=1e-8
            )


def test_full_rank_keeps_the_exact_structure(noisy):
    # At f = 1 without noise in the shifts, the learned shift and constant
    # rows are the exact ones; a truncation breaks them.
    p, q = 3, 6
    exact, _ = predictors._known_rows(p, q, fit_scaler(noisy, WINDOW))
    shifts = [j for j in range(p + 2 * q - 1) if j != p]
    nx = state_dim(p, q)
    whole = fit(noisy, WINDOW, p, q, 1.0).A
    assert_allclose(whole[shifts], exact[shifts, :nx], atol=1e-10)
    cut = fit(noisy, WINDOW, p, q, 0.5).A
    assert np.abs(cut[shifts] - exact[shifts, :nx]).max() > 1e-2


# 4: leaks and causality


def same_model(a, b):
    assert (a.kind, a.p, a.q, a.rank) == (b.kind, b.p, b.q, b.rank)
    assert_array_equal(a.A, b.A)
    assert_array_equal(a.B, b.B)
    assert a.scaler == b.scaler and a.info == b.info


@pytest.mark.parametrize("fraction", [0.5, 1.0])
@pytest.mark.parametrize("p,q", ORDERS)
def test_fit_leak(noisy, p, q, fraction):
    # Bit for bit: nothing outside the window reaches the model.
    same_model(
        fit(garbage_outside(noisy, WINDOW), WINDOW, p, q, fraction),
        fit(noisy, WINDOW, p, q, fraction),
    )


@pytest.mark.parametrize("p,q", ORDERS)
def test_prediction_is_causal(noisy, p, q):
    model = fit(noisy, WINDOW, p, q, 0.75)
    rng = np.random.default_rng(4)
    for k in (150, 698, 699, 780, N - 1):
        base = predict(model, noisy, [k])
        size = N - k - 1
        for future in (np.full(size, np.nan), rng.uniform(-1e3, 1e3, size)):
            series = copies(noisy)
            for x in series.values():
                x[k + 1 :] = future
            assert_array_equal(predict(model, series, [k]), base)


# The interface


def test_fit_path_is_fit(noisy):
    fractions = [1.0, 0.25, 0.75, 0.5]
    path = fit_path(noisy, WINDOW, 3, 6, fractions)
    assert [m.info["fraction"] for m in path] == fractions
    for model, f in zip(path, fractions, strict=True):
        same_model(model, fit(noisy, WINDOW, 3, 6, f))


def test_model(noisy):
    model = fit(noisy, WINDOW, 3, 6, 0.75)
    A, B, C = system(model)
    s = scale(noisy, model.scaler)
    assert (C @ state(s, [300], 3, 6)[0][0])[0] == s["g"][300]
    for M in (A, B):
        with pytest.raises(ValueError, match="read-only"):
            M[0, 0] = 2.0
    # the predict of the wrong module fails: its state has IOB1
    with pytest.raises(ValueError):
        predictors.predict(model, noisy, [300])


def test_unstable_model_is_not_clipped(noisy):
    model = fit(noisy, WINDOW, 3, 6, 1.0)
    A = model.A.copy()
    A[3, 3] = 1e40
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pred = predict(replace(model, A=A), noisy, [300, 301])
        assert rmse(pred, noisy["g"], [300, 301], 60) == np.inf


def test_extreme_predictions_are_kept(noisy):
    # A row of g that is a constant: 1e3, -1e3 or 1e307 sigma above mu.
    model = fit(noisy, WINDOW, 3, 6, 1.0)
    mu, sigma = model.scaler.mu["g"], model.scaler.sigma["g"]
    B = model.B.copy()
    B[3] = 0.0
    for level in (1e3, -1e3, 1e307):
        A = model.A.copy()
        A[3] = 0.0
        A[3, 0] = level
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            pred = predict(replace(model, A=A, B=B), noisy, [300], 1)
        with np.errstate(over="ignore"):
            expected = np.float64(sigma) * (level * 1.0) + mu
        assert_allclose(pred, expected, rtol=1e-12)
    assert pred[0, 0] == np.inf


def test_inputs_not_modified(noisy):
    before = copies(noisy)
    predict(fit(noisy, WINDOW, 3, 6, 0.5), noisy, range(200, 300))
    for key, x in before.items():
        assert_array_equal(noisy[key], x)


def test_validation(noisy):
    for bad in (0, -0.5, 1.01, np.nan, np.inf):
        with pytest.raises(ValueError, match="fraction"):
            fit(noisy, WINDOW, 3, 6, bad)
    model = fit(noisy, WINDOW, 3, 6, 0.5)
    for bad in ([4], [N], [300.0]):
        with pytest.raises(ValueError, match="origins"):
            predict(model, noisy, bad)
    for H, error in ((0, ValueError), (25, ValueError), (12.0, TypeError)):
        with pytest.raises(error):
            predict(model, noisy, [300], H)
    with pytest.raises(ValueError, match="empty window"):
        fit(noisy, range(100, 100), 3, 6, 1.0)


@pytest.mark.parametrize("key,tau", [("iob", 130.0), ("cob", 100.0)])
def test_fit_refuses_other_filters(noisy, key, tau):
    # DMDc learns its filter rows, but its inputs must be those of the others
    source = {"iob": "iob1", "cob": "c"}[key]
    series = {**noisy, key: exponential_trace(noisy[source], tau)}
    with pytest.raises(ValueError, match=f"{key} does not follow"):
        fit(series, WINDOW, 3, 6, 1.0)


def test_operator_validation():
    _, _, X, U, X1 = known_system()
    bad = X.copy()
    bad[3, 0] = np.nan
    for args in (
        (X, U[:-1], X1),
        (X, U, X1[:, :2]),
        (X[:, 0], U, X1),
        (bad, U, X1),
        (X, U, bad),
        (0 * X, 0 * U, X1),
    ):
        with pytest.raises(ValueError):
            Truncated(*args)


@pytest.mark.skipif(not r00_exists(), reason="no split simulation data")
@pytest.mark.parametrize("d", [3, 21])
def test_real_data_r00(d):
    series = r00_series(d)
    origins = splits.validation_origins()
    for model in fit_path(series, splits.tune_window(d), 12, 12, FRACTIONS):
        assert np.isfinite(model.A).all() and np.isfinite(model.B).all()
        assert model.info["n"] == (d - 1) * 288 - 12
        assert model.info["full_rank"] == 39
        # An unstable model is a failure to report (inf), not an exception.
        pred = predict(model, series, origins, SCORE_HORIZON)
        assert pred.shape == (276, 12)
        score = rmse(pred, series["g"], origins, 60)
        assert np.isfinite(score) == np.isfinite(pred[:, 11]).all()


def test_a_cut_among_equal_singular_values_keeps_the_group():
    # Four equal singular values, between 5 and 1. The columns of omega
    # are orthogonal; half of the full rank, 3, would cut the group in two.
    rng = np.random.default_rng(0)
    basis = np.linalg.qr(rng.normal(size=(50, 6)))[0]
    omega = basis * [5.0, 2.0, 2.0, 2.0, 2.0, 1.0]
    X1 = rng.normal(size=(50, 4))
    svd = Truncated(omega[:, :4], omega[:, 4:], X1)
    assert svd.full_rank == 6
    assert svd.rank(0.5) == 5
    assert svd.rank(0.1) == 1  # a cut before the group stays
    assert svd.rank(1.0) == 6
    order = rng.permutation(50)
    again = Truncated(omega[order, :4], omega[order, 4:], X1[order])
    for one, two in zip(
        svd.solve(5), again.solve(again.rank(0.5)), strict=True
    ):
        assert_allclose(one, two, atol=1e-12)
