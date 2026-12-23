"""Tests for the linear predictors (Stage 4a).

Groups: 1 scalers, 2 ridge, 3 system and rollout, 4 models, scoring,
5 replicate 0 (skipped without data). The first groups use a small
synthetic ARX whose coefficients are known.
"""

import warnings
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from glukoop import splits
from glukoop.filters import TAU_COB, TAU_IOB, decay, exponential_trace
from glukoop.predictor_inputs import state, state_dim, state_names, target
from glukoop.predictors import (
    KINDS,
    SIGNALS,
    Ridge,
    Scaler,
    _filter_row,
    _known_rows,
    _with_glucose_row,
    column,
    fit,
    fit_path,
    fit_scaler,
    persistence,
    predict,
    rmse,
    scale,
    system,
)
from glukoop.splits import HORIZON, SCORE_HORIZON, TRAIN_END

DATA = Path(__file__).resolve().parent.parent / "data" / "primary"
N = 900
WINDOW = range(100, 700)
G0 = 120.0  # mg/dL, the basal level of the synthetic ARX
ORDERS = [(p, q) for p in (1, 3, 12) for q in (1, 6, 24)]


def ar_coefficients(p):
    """a[0] on g_k, a[1] on g_{k-1}, ...; the roots are in (0.5, 0.95)."""
    return -np.poly(np.linspace(0.55, 0.92, p))[1:]


def make_arx(seed=0, n=N, p=3, q=4, noise=0.0):
    """A series of a known ARX, in the format of window_series.

    g_{k+1} = c + sum a_j g_{k-j} + sum bi_j i_{k-j} + sum bc_j c_{k-j}
    + noise, with rare boluses and meals, in physical units. Before the
    start, g is at its basal level and there are no inputs.
    """
    rng = np.random.default_rng(seed)
    i = np.where(rng.random(n) < 0.06, rng.uniform(0.2, 2.0, n), 0.0)
    c = np.where(rng.random(n) < 0.05, rng.uniform(10, 60, n), 0.0)
    a = ar_coefficients(p)
    bi, bc = -3.0 * 0.7 ** np.arange(q), 0.1 * 0.6 ** np.arange(q)
    const = G0 * (1 - a.sum())
    pad = max(p, q)
    g = np.full(n + pad, G0)
    ip, cp = np.r_[np.zeros(pad), i], np.r_[np.zeros(pad), c]
    e = noise * rng.standard_normal(n + pad)
    for k in range(pad, n + pad - 1):
        g[k + 1] = const + e[k]
        g[k + 1] += sum(a[j] * g[k - j] for j in range(p))
        g[k + 1] += sum(bi[j] * ip[k - j] for j in range(q))
        g[k + 1] += sum(bc[j] * cp[k - j] for j in range(q))
    iob1 = exponential_trace(i, TAU_IOB)
    series = {
        "g": g[pad:],
        "i": i,
        "c": c,
        "iob1": iob1,
        "iob": exponential_trace(iob1, TAU_IOB),
        "cob": exponential_trace(c, TAU_COB),
    }
    return series, {"const": const, "a": a, "bi": bi, "bc": bc}


def physical(model):
    """The coefficients of row g in physical units, lag 0 first."""
    p, q, mu, sigma = model.p, model.q, model.scaler.mu, model.scaler.sigma
    row, sg = model.A[p], sigma["g"]

    def coef(values, key):
        return np.asarray(values, dtype=float) * sg / sigma[key]

    i0, c0 = p + 1, p + q  # first input lag of each block
    out = {
        "a": row[1 : p + 1][::-1].copy(),
        "bi": coef(np.r_[model.B[p, 0], row[i0 : i0 + q - 1][::-1]], "i"),
        "bc": coef(np.r_[model.B[p, 1], row[c0 : c0 + q - 1][::-1]], "c"),
        "iob": coef(row[p + 2 * q - 1], "iob"),
        "cob": coef(row[p + 2 * q], "cob"),
    }
    out["const"] = (
        mu["g"]
        + sg * row[0]
        - out["a"].sum() * mu["g"]
        - out["bi"].sum() * mu["i"]
        - out["bc"].sum() * mu["c"]
        - out["iob"] * mu["iob"]
        - out["cob"] * mu["cob"]
    )
    return out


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


@pytest.fixture(scope="module")
def noisy():
    return make_arx(seed=1, noise=2.0)[0]


# Group 1: scalers


def test_scaler_is_mean_and_std(noisy):
    scaler = fit_scaler(noisy, WINDOW)
    assert set(scaler.mu) == set(scaler.sigma) == set(SIGNALS)
    assert set(SIGNALS) == {"g", "i", "c", "iob1", "iob", "cob"}
    for key in SIGNALS:
        x = noisy[key][100:700]
        assert scaler.mu[key] == np.mean(x)
        assert scaler.sigma[key] == np.std(x)  # ddof = 0


def test_scale_and_back(noisy):
    scaler = fit_scaler(noisy, WINDOW)
    s = scale(noisy, scaler)
    assert set(s) == set(SIGNALS)
    for key in SIGNALS:
        assert_allclose(s[key][100:700].mean(), 0.0, atol=1e-12)
        assert_allclose(s[key][100:700].std(), 1.0, rtol=1e-12)
        back = scaler.sigma[key] * s[key] + scaler.mu[key]
        # Rounding is relative to mu and sigma, not to a value near 0.
        atol = 1e-12 * (abs(scaler.mu[key]) + scaler.sigma[key])
        assert_allclose(back, noisy[key], rtol=1e-12, atol=atol)


def test_scale_keeps_nan_and_input(noisy):
    series = copies(noisy)
    for x in series.values():
        x[:100] = np.nan
    before = copies(series)
    s = scale(series, fit_scaler(series, WINDOW))
    for key in SIGNALS:
        assert np.isnan(s[key][:100]).all()
        assert np.isfinite(s[key][100:]).all()
        s[key][:] = -1.0
        assert_array_equal(series[key], before[key])


def test_scaler_leak(noisy):
    # Bit for bit: nothing outside the window is read.
    assert fit_scaler(garbage_outside(noisy, WINDOW), WINDOW) == fit_scaler(
        noisy, WINDOW
    )


@pytest.mark.parametrize("step", [100, 699])
def test_scaler_reads_both_ends_of_the_window(noisy, step):
    series = copies(noisy)
    series["g"][step] += 50.0
    changed = fit_scaler(series, WINDOW)
    assert changed.mu["g"] != fit_scaler(noisy, WINDOW).mu["g"]


@pytest.mark.parametrize("value", [0.0, 0.1, 1e6])
@pytest.mark.parametrize("key", SIGNALS)
def test_scaler_constant_signal(noisy, key, value):
    series = copies(noisy)
    series[key][100:700] = value
    with pytest.raises(ValueError, match=rf"^{key} is constant.*100, 700"):
        fit_scaler(series, WINDOW)


def test_scaler_threshold_is_relative(noisy):
    # Limit: sigma <= 1e-12 max(1, |mu|), so 1e-6 for a mean of 1e6.
    series = copies(noisy)
    wave = np.tile([-1.0, 1.0], N // 2)
    series["g"] = 1e6 + 1e-7 * wave
    with pytest.raises(ValueError, match="^g is constant"):
        fit_scaler(series, WINDOW)
    series["g"] = 1e6 + 1e-4 * wave
    # near 1e6, a float64 is spaced by 1e-10
    assert_allclose(fit_scaler(series, WINDOW).sigma["g"], 1e-4, rtol=1e-5)


@pytest.mark.parametrize("key", SIGNALS)
def test_scaler_nan(noisy, key):
    series = copies(noisy)
    series[key][100] = np.nan
    with pytest.raises(ValueError, match=rf"^{key} is not finite"):
        fit_scaler(series, WINDOW)
    fit_scaler(series, range(101, 700))


@pytest.mark.parametrize(
    "window",
    [
        range(100, 100),
        range(700, 100),
        range(-5, 100),
        range(100, N + 1),
        range(100, 700, 2),
        slice(100, 700),
        [100, 101, 102],
    ],
    ids=["empty", "reversed", "negative", "past-end", "step", "slice", "list"],
)
def test_scaler_bad_window(noisy, window):
    with pytest.raises(ValueError):
        fit_scaler(noisy, window)


def test_scaler_is_frozen(noisy):
    with pytest.raises(FrozenInstanceError):
        fit_scaler(noisy, WINDOW).mu = {}


def test_missing_signal(noisy):
    series = {k: x for k, x in noisy.items() if k != "iob1"}
    with pytest.raises(ValueError, match="iob1"):
        fit_scaler(series, WINDOW)
    with pytest.raises(ValueError, match="iob1"):
        scale(series, fit_scaler(noisy, WINDOW))


def test_signals_of_different_length(noisy):
    with pytest.raises(ValueError, match="one length"):
        fit_scaler({**noisy, "iob1": noisy["iob1"][:-1]}, WINDOW)


# Group 2: ridge


def regression(seed=0, n=80, d=6, t=1):
    """F with columns of different means and scales, two of them close."""
    rng = np.random.default_rng(seed)
    F = rng.standard_normal((n, d)) * np.geomspace(0.3, 5, d) + np.arange(d)
    F[:, 1] = F[:, 0] + 0.05 * rng.standard_normal(n)
    Y = F @ rng.standard_normal((d, t)) + 3.0 + rng.standard_normal((n, t))
    return F, Y


def test_ridge_zero_is_least_squares():
    F, Y = regression()
    b0, beta = Ridge(F, Y).solve(0)
    theta = np.linalg.lstsq(np.c_[np.ones(80), F], Y, rcond=None)[0]
    assert b0.shape == (1,) and beta.shape == (6, 1)
    # cond is about 1e2: rounding is far below 1e-9
    assert_allclose(b0, theta[0], rtol=1e-9)
    assert_allclose(beta, theta[1:], rtol=1e-9)


@pytest.mark.parametrize("lam", [1e-4, 1e-2, 1.0, 1e2])
def test_ridge_is_the_augmented_problem(lam):
    # PROTOCOL.md, Numerical conventions, 1
    F, Y = regression(t=2)
    n, d = F.shape
    D = np.eye(d + 1)
    D[0, 0] = 0.0  # the intercept is not penalized
    M = np.r_[np.c_[np.ones(n), F], np.sqrt(lam * n) * D]
    rhs = np.r_[Y, np.zeros((d + 1, 2))]
    theta = np.linalg.lstsq(M, rhs, rcond=None)[0]
    b0, beta = Ridge(F, Y).solve(lam)
    assert_allclose(b0, theta[0], rtol=1e-9)
    assert_allclose(beta, theta[1:], rtol=1e-9)


@pytest.mark.parametrize("lam", [0, 1e-2, 1e2])
def test_ridge_intercept_is_not_penalized(lam):
    F, Y = regression()
    b0, beta = Ridge(F, Y).solve(lam)
    b1, moved = Ridge(F, Y + 1000.0).solve(lam)
    # Rounding of Y + 1000, about 1e-13 per entry, amplified by cond.
    assert_allclose(moved, beta, rtol=1e-9, atol=1e-10)
    assert_allclose(b1, b0 + 1000.0, rtol=1e-11)


def test_ridge_large_penalty():
    F, Y = regression()
    b0, beta = Ridge(F, Y).solve(1e12)
    assert_allclose(beta, 0.0, atol=1e-9)
    assert_allclose(b0 + F @ beta, np.full((80, 1), Y.mean()), rtol=1e-8)


def test_ridge_dof():
    F, Y = regression()
    ridge = Ridge(F, Y)
    assert ridge.dof(0) == 6
    path = [ridge.dof(lam) for lam in (0, 1e-4, 1e-2, 1.0, 1e2, 1e4)]
    assert all(a > b > 0 for a, b in zip(path, path[1:], strict=False))
    # the trace of the hat matrix, from the definition
    Fc = F - F.mean(axis=0)
    H = Fc @ np.linalg.solve(Fc.T @ Fc + 0.5 * 80 * np.eye(6), Fc.T)
    assert_allclose(ridge.dof(0.5), np.trace(H), rtol=1e-9)


def test_ridge_many_targets():
    F, Y = regression(t=7)
    b0, beta = Ridge(F, Y).solve(1e-2)
    assert b0.shape == (7,) and beta.shape == (6, 7)
    for j in range(7):
        b0j, betaj = Ridge(F, Y[:, j]).solve(1e-2)
        assert_allclose(b0[j], b0j[0], rtol=1e-12)
        assert_allclose(beta[:, j], betaj[:, 0], rtol=1e-12)


def test_ridge_row_order():
    F, Y = regression()
    order = np.random.default_rng(3).permutation(80)
    b0, beta = Ridge(F, Y).solve(1e-2)
    b1, other = Ridge(F[order], Y[order]).solve(1e-2)
    assert_allclose(b1, b0, rtol=1e-10)
    assert_allclose(other, beta, rtol=1e-10)


def test_ridge_rank_deficient():
    # A repeated and a constant column: minimum norm at 0, as lstsq.
    F, Y = regression(d=4)
    F = np.c_[F, F[:, 0], np.full(80, 0.1)]
    ridge = Ridge(F, Y)
    assert ridge.dof(0) == 4
    Fc, Yc = F - F.mean(axis=0), Y - Y.mean(axis=0)
    expected = np.linalg.lstsq(Fc, Yc, rcond=None)[0]
    b0, beta = ridge.solve(0)
    assert_allclose(beta, expected, rtol=1e-9, atol=1e-12)
    for lam in (0, 1e-4):
        b0, beta = ridge.solve(lam)
        assert_allclose(beta[4], beta[0], rtol=1e-9)
        assert_allclose(beta[5], 0.0, atol=1e-10)
    assert ridge.cond > 1e14


def test_ridge_fewer_rows_than_columns():
    F, Y = regression(n=5, d=9)
    ridge = Ridge(F, Y)
    assert ridge.dof(0) == 4  # centering takes one
    b0, beta = ridge.solve(1e-2)
    assert beta.shape == (9, 1) and np.isfinite(beta).all()


def test_ridge_cond():
    F, Y = regression()
    Fc = F - F.mean(axis=0)
    assert_allclose(Ridge(F, Y).cond, np.linalg.cond(Fc), rtol=1e-9)
    assert Ridge(np.ones((5, 2)), np.arange(5.0)).cond == np.inf


def test_ridge_input_kept():
    F, Y = regression()
    F0, Y0 = F.copy(), Y.copy()
    Ridge(F, Y).solve(1.0)
    assert_array_equal(F, F0)
    assert_array_equal(Y, Y0)


@pytest.mark.parametrize("lam", [-1e-9, -1, np.nan, np.inf])
def test_ridge_bad_penalty(lam):
    ridge = Ridge(*regression())
    with pytest.raises(ValueError, match="lam"):
        ridge.solve(lam)
    with pytest.raises(ValueError, match="lam"):
        ridge.dof(lam)


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_ridge_not_finite(value):
    F, Y = regression()
    for k in range(2):
        data = [F.copy(), Y.copy()]
        data[k][3, 0] = value
        with pytest.raises(ValueError, match="finite"):
            Ridge(*data)


def test_ridge_bad_shapes():
    F, Y = regression()
    for args in ((F, Y[:-1]), (F[:, 0], Y), (F[:0], Y[:0]), (F[:, :0], Y)):
        with pytest.raises(ValueError):
            Ridge(*args)


# Group 3: the system and the rollout


def naive_rollout(model, series, k, H):
    """The ARX equation and the filters in physical units, plain loops."""
    f = physical(model)
    p, q = model.p, model.q
    a_i, a_c = decay(TAU_IOB), decay(TAU_COB)
    g = [series["g"][k - j] for j in range(p)]  # lag 0 first
    i = [series["i"][k - j] for j in range(q)]
    c = [series["c"][k - j] for j in range(q)]
    iob1, iob, cob = (series[key][k] for key in ("iob1", "iob", "cob"))
    out = []
    for _ in range(H):
        new = f["const"] + f["iob"] * iob + f["cob"] * cob
        new += sum(x * y for x, y in zip(f["a"], g, strict=True))
        new += sum(x * y for x, y in zip(f["bi"], i, strict=True))
        new += sum(x * y for x, y in zip(f["bc"], c, strict=True))
        iob = a_i * iob + (1 - a_i) * iob1
        iob1 = a_i * iob1 + (1 - a_i) * i[0]
        cob = a_c * cob + (1 - a_c) * c[0]
        g = [new] + g[:-1]
        i = [0.0] + i[:-1]  # basal from now on, no carbohydrates
        c = [0.0] + c[:-1]
        out.append(new)
    return out


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("p,q", ORDERS)
def test_rollout_against_naive_loop(noisy, p, q, kind):
    model = fit(noisy, WINDOW, p, q, 1e-2, kind)
    # origins right after inputs, before, inside and after the window
    origins = [40, 101, 350, 351, 352, 698, 750, N - 1]
    pred = predict(model, noisy, origins)
    assert pred.shape == (8, HORIZON)
    naive = [naive_rollout(model, noisy, k, HORIZON) for k in origins]
    # 24 steps of rounding, at the scale of the 100 mg/dL of g
    assert_allclose(pred, naive, rtol=1e-9, atol=1e-7)


def test_one_step_error_is_the_noise(noisy):
    # A prediction of g_{k+1}, not of g_k: without a penalty and at the true
    # orders, only the noise of the generator (2 mg/dL) is left.
    rows = splits.fit_origins(WINDOW, 3)
    model = fit(noisy, WINDOW, 3, 4, 0, "arx")
    error = rmse(predict(model, noisy, rows, 1), noisy["g"], rows, 5)
    # 596 rows: the standard error of a deviation is 3%
    assert_allclose(error, 2.0, rtol=0.1)
    assert rmse(persistence(noisy, rows, 1), noisy["g"], rows, 5) > 6


def filter_block(p, q):
    """Indices of the constant, IOB, COB and IOB1 in z."""
    return [0, p + 2 * q - 1, p + 2 * q, p + 2 * q + 1]


@pytest.mark.parametrize("p,q", [(1, 1), (3, 6)])
def test_normalized_filters(noisy, p, q):
    # PROTOCOL.md, Stage 4: propagate the exact rows, denormalize, compare.
    scaler = fit_scaler(noisy, WINDOW)
    A, B = _known_rows(p, q, scaler)
    J = filter_block(p, q)
    s = scale(noisy, scaler)
    for k in (100, 333):
        z = np.array([1.0] + [s[key][k] for key in ("iob", "cob", "iob1")])
        for j in range(1, HORIZON + 1):
            v = [s["i"][k + j - 1], s["c"][k + j - 1]]
            z = A[np.ix_(J, J)] @ z + B[J] @ v
            assert z[0] == 1.0
            for value, key in zip(z[1:], ("iob", "cob", "iob1"), strict=True):
                mu, sigma = scaler.mu[key], scaler.sigma[key]
                assert_allclose(
                    sigma * value + mu,
                    noisy[key][k + j],
                    rtol=1e-10,
                    # near 0 the rounding is that of mu and sigma
                    atol=1e-13 * (abs(mu) + sigma),
                )


def test_filter_row_by_hand():
    pole, gain, offset = _filter_row(0.75, 2.0, 3.0, 5.0, 7.0)
    # y = 2 y~ + 3, w = 5 w~ + 7, y+ = 0.75 y + 0.25 w
    assert (pole, gain) == (0.75, 0.625)
    assert offset == (0.75 * 3 + 0.25 * 7 - 3) / 2


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("p,q", [(1, 1), (3, 4), (12, 6)])
def test_one_step_is_the_regression(noisy, p, q, kind):
    model = fit(noisy, WINDOW, p, q, 1e-2, kind)
    rows = splits.fit_origins(WINDOW, max(p, q) - 1)
    s = scale(noisy, model.scaler)
    X, U = state(s, rows, p, q)
    names = state_names(p, q)[1:]
    used = [
        col
        for col, name in enumerate(names)
        if kind != "arx" or name not in ("iob[k]", "cob[k]")
    ]
    F = np.c_[X[:, 1:][:, used], U]
    b0, beta = Ridge(F, target(s, rows)).solve(1e-2)
    expected = model.scaler.sigma["g"] * (b0 + F @ beta) + model.scaler.mu["g"]
    pred = predict(model, noisy, rows, H=1)
    assert pred.shape == (len(rows), 1)
    assert_allclose(pred, expected, rtol=1e-11)
    assert model.info["n"] == len(rows)
    assert model.info["columns"] == F.shape[1]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("key", ["i", "c"])
def test_input_of_step_0_is_real(noisy, key, kind):
    model, k = fit(noisy, WINDOW, 3, 6, 1e-2, kind), 400
    base = predict(model, noisy, [k])
    now = copies(noisy)
    now[key][k] += 1.0
    assert (predict(model, now, [k]) != base).all()
    later = copies(noisy)
    later[key][k + 1] += 1.0
    assert_array_equal(predict(model, later, [k]), base)


@pytest.mark.parametrize("kind", KINDS)
def test_basal_state_is_an_equilibrium(noisy, kind):
    # Zero future input is (0 - mu) / sigma, not 0, in normalized units.
    model = fit(noisy, WINDOW, 3, 6, 1e-2, kind)
    f = physical(model)
    level = f["const"] / (1 - f["a"].sum())
    basal = {key: np.zeros(50) for key in SIGNALS}
    basal["g"] = np.full(50, level)
    pred = predict(model, basal, [30])
    # rounding, amplified by the gain 1 / (1 - sum a), below 1e3 here
    assert_allclose(pred, level, rtol=1e-10)


def test_spectrum_by_blocks(noisy):
    p, q = 3, 6
    model = fit(noisy, WINDOW, p, q, 1e-2, "arx_iob_cob")
    A = model.A
    lags_g = np.arange(1, p + 1)
    registers = np.arange(p + 1, p + 2 * q - 1)
    filters = np.array(filter_block(p, q))
    # Block triangular: outside its own rows, g enters nowhere, and the
    # filters do not see the registers.
    others = np.r_[registers, filters]
    assert not A[np.ix_(others, lags_g)].any()
    assert not A[np.ix_(filters, registers)].any()
    assert not A[np.ix_(registers, filters)].any()
    assert lags_g.size + others.size == A.shape[0]

    # The learned part: the companion matrix against np.roots.
    roots = np.roots(np.r_[1.0, -A[p, 1 : p + 1][::-1]])
    eig = np.linalg.eigvals(A[np.ix_(lags_g, lags_g)])
    assert_allclose(
        np.sort_complex(eig), np.sort_complex(roots), rtol=1e-9, atol=1e-12
    )
    assert_allclose(model.info["rho_g"], abs(roots).max(), rtol=1e-9)
    assert model.info["rho_A"] == max(1.0, model.info["rho_g"])

    # The filters: 1, alpha_C and the double (Jordan) alpha_I, hence 1e-6.
    eig = np.sort(np.linalg.eigvals(A[np.ix_(filters, filters)]).real)
    a_i, a_c = decay(TAU_IOB), decay(TAU_COB)
    assert_allclose(eig, [a_i, a_i, a_c, 1.0], atol=1e-6)

    # The registers are nilpotent: they forget an input after q - 1 steps.
    R = A[np.ix_(registers, registers)]
    assert not np.linalg.matrix_power(R, q - 1).any()
    assert np.linalg.matrix_power(R, q - 2).any()


@pytest.mark.parametrize("p,q", [(1, 1), (1, 2), (3, 1), (2, 3), (12, 24)])
def test_exact_rows_shift_the_state(noisy, p, q):
    # Every exact row, over one real step: A z_k + B v_k = z_{k+1}.
    scaler = fit_scaler(noisy, WINDOW)
    A, B = _known_rows(p, q, scaler)
    nz = p + 2 * q + 2
    assert A.shape == (nz, nz) and B.shape == (nz, 2)
    assert nz == state_dim(p, q) + 1
    assert not A[p].any() and not B[p].any()  # left to the regression
    s = scale(noisy, scaler)
    k = np.arange(300, 420)
    X, U = state(s, k, p, q)
    X1, _ = state(s, k + 1, p, q)
    now = np.c_[X, s["iob1"][k]] @ A.T + U @ B.T
    after = np.c_[X1, s["iob1"][k + 1]]
    exact = np.arange(nz) != p
    # shifts are copies; the filters round at 1e-16 of their peak
    assert_allclose(now[:, exact], after[:, exact], rtol=0, atol=1e-12)
    shifts = np.arange(1, p + 2 * q - 1)
    shifts = shifts[shifts != p]
    assert_array_equal(now[:, shifts], after[:, shifts])


def test_unstable_model_is_not_clipped(noisy):
    model = fit(noisy, WINDOW, 3, 4, 1e-2, "arx")
    A = model.A.copy()
    A[3, 3] = 1e40
    bad = replace(model, A=A)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pred = predict(bad, noisy, [300, 301])
        assert rmse(pred, noisy["g"], [300, 301], 60) == np.inf
    assert np.isfinite(pred[:, 0]).all()
    assert not np.isfinite(pred[:, -1]).any()


# Group 4: the models


def test_recovers_a_known_arx():
    # Exact only without noise, at lam = 0 and at the true, small orders:
    # with more lags the noise-free data are singular.
    series, true = make_arx(seed=2, p=3, q=4)
    model = fit(series, WINDOW, 3, 4, 0, "arx")
    found = physical(model)
    for key in ("a", "bi", "bc", "const"):
        assert_allclose(found[key], true[key], rtol=1e-9, err_msg=key)
    assert found["iob"] == found["cob"] == 0.0
    assert_allclose(model.info["rho_g"], 0.92, rtol=1e-8)


def test_arx_error_shrinks_with_data():
    def error(n):
        errors = []
        for seed in range(8):
            series, true = make_arx(seed=seed, n=n, noise=2.0)
            model = fit(series, range(n), 3, 4, 0, "arx")
            errors.append(np.linalg.norm(physical(model)["a"] - true["a"]))
        return np.median(errors)

    # 16 times the data: the standard error falls by 4, 2 leaves a margin
    assert error(6400) < error(400) / 2


def test_arx_does_not_see_iob_cob(noisy):
    p, q = 3, 6
    arx = fit(noisy, WINDOW, p, q, 1e-2, "arx")
    both = fit(noisy, WINDOW, p, q, 1e-2, "arx_iob_cob")
    iob, cob, iob1 = p + 2 * q - 1, p + 2 * q, p + 2 * q + 1
    assert_array_equal(arx.A[p, [iob, cob, iob1]], 0.0)
    assert (both.A[p, [iob, cob]] != 0).all()
    assert both.A[p, iob1] == 0.0  # propagated, never a regressor
    assert both.info["columns"] == arx.info["columns"] + 2
    # everything but the row of g is the same
    rest = np.arange(arx.A.shape[0]) != p
    assert_array_equal(arx.A[rest], both.A[rest])
    assert_array_equal(arx.B[rest], both.B[rest])


@pytest.mark.parametrize("p,q", [(1, 1), (3, 6)])
def test_nesting(noisy, p, q):
    # ARX is ARX + IOB/COB with 0 in place of the IOB and COB columns ...
    arx = fit(noisy, WINDOW, p, q, 1e-2, "arx")
    s = scale(noisy, arx.scaler)
    rows = splits.fit_origins(WINDOW, max(p, q) - 1)
    X, U = state(s, rows, p, q)
    F = np.c_[X[:, 1:], U]
    F[:, [-4, -3]] = 0.0
    b0, beta = Ridge(F, target(s, rows)).solve(1e-2)
    assert_allclose(beta[[-4, -3]], 0.0, atol=1e-14)
    beta[[-4, -3]] = 0.0
    A, B = _with_glucose_row(
        *_known_rows(p, q, arx.scaler), p, b0[0], beta[:, 0]
    )
    nested = replace(arx, kind="arx_iob_cob", A=A, B=B)
    # ... and gives the same trajectory over the 24 steps.
    k = np.arange(100, 800)
    # atol: the synthetic g crosses 0, and rounding is that of 100 mg/dL
    assert_allclose(
        predict(nested, noisy, k),
        predict(arx, noisy, k),
        rtol=1e-11,
        atol=1e-9,
    )


def test_iob_cob_never_raise_the_training_loss(noisy):
    p, q, lam = 3, 6, 1e-2
    rows = splits.fit_origins(WINDOW, q - 1)

    def loss(kind):
        m = fit(noisy, WINDOW, p, q, lam, kind)
        error = predict(m, noisy, rows, 1)[:, 0] - target(noisy, rows)
        size = np.sum(m.A[p, 1:] ** 2) + np.sum(m.B[p] ** 2)
        return np.mean((error / m.scaler.sigma["g"]) ** 2) + lam * size

    assert loss("arx_iob_cob") <= loss("arx") * (1 + 1e-12)


def same_model(a, b):
    assert (a.kind, a.p, a.q, a.lam, a.rank) == (
        b.kind,
        b.p,
        b.q,
        b.lam,
        b.rank,
    )
    assert_array_equal(a.A, b.A)
    assert_array_equal(a.B, b.B)
    assert a.scaler == b.scaler
    assert a.info == b.info


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("p,q", [(3, 6), (12, 24)])
def test_fit_leak(noisy, p, q, kind):
    # Bit for bit: nothing outside the window reaches the coefficients.
    same_model(
        fit(garbage_outside(noisy, WINDOW), WINDOW, p, q, 1e-2, kind),
        fit(noisy, WINDOW, p, q, 1e-2, kind),
    )


def test_fit_uses_the_last_step_of_the_window(noisy):
    series = copies(noisy)
    series["g"][699] += 1.0  # the target of the last row only
    A = fit(series, WINDOW, 3, 6, 1e-2, "arx").A
    assert (A != fit(noisy, WINDOW, 3, 6, 1e-2, "arx").A).any()


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("p,q", [(1, 1), (3, 6), (12, 24)])
def test_prediction_is_causal(noisy, p, q, kind):
    # The most important test of the stage: nothing after k is read.
    model = fit(noisy, WINDOW, p, q, 1e-2, kind)
    rng = np.random.default_rng(4)
    for k in (150, 698, 699, 780, N - 1):
        base = predict(model, noisy, [k])
        for future in (np.nan, None):
            series = copies(noisy)
            for x in series.values():
                size = N - k - 1
                x[k + 1 :] = future or rng.uniform(-1e3, 1e3, size)
            assert_array_equal(predict(model, series, [k]), base)
        # the same with the recording cut at k
        cut = {key: x[: k + 1] for key, x in noisy.items()}
        assert_array_equal(predict(model, cut, [k]), base)


def test_prediction_reads_g_at_k(noisy):
    model = fit(noisy, WINDOW, 3, 6, 1e-2, "arx")
    series = copies(noisy)
    series["g"][300] += 1.0
    assert (
        predict(model, series, [300], 3) != predict(model, noisy, [300], 3)
    ).all()


@pytest.mark.parametrize("H", [1, 12, 24])
def test_persistence(noisy, H):
    origins = [0, 7, 300, N - 1]
    pred = persistence(noisy, origins, H)
    assert pred.shape == (4, H)
    for j in range(H):
        assert_array_equal(pred[:, j], noisy["g"][origins])


def test_persistence_checks_origins(noisy):
    series = copies(noisy)
    series["g"][5] = np.nan
    for bad in ([-1], [N], [3.0], [True], [5]):
        with pytest.raises(ValueError):
            persistence(series, bad)
    with pytest.raises(ValueError):
        persistence(series, [6], 25)


@pytest.mark.parametrize("kind", KINDS)
def test_fit_path_is_fit(noisy, kind):
    lams = [1e2, 1e-4, 1.0, 1e-2]
    path = fit_path(noisy, WINDOW, 3, 6, lams, kind)
    assert [m.lam for m in path] == lams
    for model, lam in zip(path, lams, strict=True):
        same_model(model, fit(noisy, WINDOW, 3, 6, lam, kind))
    assert path[0].info["dof"] < path[1].info["dof"]
    assert path[0].A is not path[1].A


def test_model_is_read_only(noisy):
    models = fit_path(noisy, WINDOW, 3, 6, [1e-2, 1.0], "arx")
    for model in models:
        for M in (model.A, model.B, *system(model)[:2]):
            with pytest.raises(ValueError, match="read-only"):
                M[0, 0] = 2.0
        A = model.A.copy()  # a copy is how another model is built
        A[0, 0] = 2.0
        assert model.A[0, 0] == 1.0


def test_model_equality_is_identity(noisy):
    a, b = (fit(noisy, WINDOW, 3, 6, 1.0, "arx") for _ in range(2))
    assert a == a
    assert a != b
    assert len({a, b}) == 2


def test_horizons_agree(noisy):
    model = fit(noisy, WINDOW, 3, 6, 1e-2, "arx_iob_cob")
    whole = predict(model, noisy, range(200, 260))
    assert whole.shape == (60, 24)
    short = predict(model, noisy, range(200, 260), SCORE_HORIZON)
    assert_array_equal(short, whole[:, :12])


def test_origins_are_independent(noisy):
    model = fit(noisy, WINDOW, 3, 6, 1e-2, "arx_iob_cob")
    k = [500, 200, 500, 321]
    together = predict(model, noisy, k)
    for row, origin in zip(together, k, strict=True):
        # BLAS may order the sums differently for one row
        assert_allclose(row, predict(model, noisy, [origin])[0], rtol=1e-12)
    for empty in ([], range(0)):
        assert predict(model, noisy, empty).shape == (0, 24)
        assert persistence(noisy, empty).shape == (0, 24)


def test_system(noisy):
    model = fit(noisy, WINDOW, 3, 6, 1e-2, "arx_iob_cob")
    A, B, C = system(model)
    nz = 3 + 2 * 6 + 2
    assert A.shape == (nz, nz) and B.shape == (nz, 2) and C.shape == (1, nz)
    s = scale(noisy, model.scaler)
    X, _ = state(s, [300], 3, 6)
    assert (C @ np.r_[X[0], s["iob1"][300]])[0] == s["g"][300]
    # C A^(h-1) B is the response of the predictions to one more unit
    more = copies(noisy)
    more["i"][300] += 1.0
    gain = predict(model, more, [300]) - predict(model, noisy, [300])
    h = [(C @ np.linalg.matrix_power(A, j) @ B)[0, 0] for j in range(24)]
    unit = model.scaler.sigma["g"] / model.scaler.sigma["i"]
    # a difference of numbers near 100: 1e-14 of them, times 24 steps
    assert_allclose(gain[0], unit * np.array(h), atol=1e-10)


def test_inputs_not_modified(noisy):
    before = copies(noisy)
    model = fit(noisy, WINDOW, 3, 6, 1.0, "arx_iob_cob")
    A, B = model.A.copy(), model.B.copy()
    predict(model, noisy, range(200, 300))
    persistence(noisy, [200])[:] = -1.0
    for key in SIGNALS:
        assert_array_equal(noisy[key], before[key])
    assert_array_equal(model.A, A)
    assert_array_equal(model.B, B)


@pytest.mark.parametrize("key,tau", [("iob", 130.0), ("cob", 100.0)])
def test_fit_refuses_other_filters(noisy, key, tau):
    # The rollout uses TAU_IOB and TAU_COB: the series must, too.
    source = {"iob": "iob1", "cob": "c"}[key]
    series = {**noisy, key: exponential_trace(noisy[source], tau)}
    with pytest.raises(ValueError, match=f"{key} does not follow"):
        fit(series, WINDOW, 3, 6, 1.0, "arx")


@pytest.mark.parametrize("kind", ["ARX", "persistence", "edmd", "dmdc", None])
def test_bad_kind(noisy, kind):
    with pytest.raises(ValueError, match="kind"):
        fit(noisy, WINDOW, 3, 6, 1.0, kind)


@pytest.mark.parametrize(
    "p,q,error",
    [(0, 1, ValueError), (1, 0, ValueError), (3.0, 6, TypeError)],
)
def test_bad_orders(noisy, p, q, error):
    with pytest.raises(error):
        fit(noisy, WINDOW, p, q, 1.0, "arx")


@pytest.mark.parametrize("lam", [-1.0, np.nan, np.inf])
def test_bad_lam(noisy, lam):
    with pytest.raises(ValueError, match="lam"):
        fit_path(noisy, WINDOW, 3, 6, [1.0, lam], "arx")


@pytest.mark.parametrize(
    "H,error",
    [(0, ValueError), (25, ValueError), (-1, ValueError), (12.0, TypeError)],
)
def test_bad_horizon(noisy, H, error):
    model = fit(noisy, WINDOW, 3, 6, 1.0, "arx")
    with pytest.raises(error):
        predict(model, noisy, [300], H)
    with pytest.raises(error):
        persistence(noisy, [300], H)


def test_bad_prediction_origins(noisy):
    model = fit(noisy, WINDOW, 3, 6, 1.0, "arx")
    for bad in ([4], [N], [-1], [300.0], [True], [[300]]):
        with pytest.raises(ValueError, match="origins"):
            predict(model, noisy, bad)
    predict(model, noisy, [5])  # max(p, q) - 1


@pytest.mark.parametrize("key", SIGNALS)
def test_prediction_needs_finite_history(noisy, key):
    model = fit(noisy, WINDOW, 3, 6, 1.0, "arx_iob_cob")
    series = copies(noisy)
    series[key][300] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        predict(model, series, [299, 300])
    with pytest.raises(ValueError, match=key):
        predict(model, {k: x for k, x in noisy.items() if k != key}, [300])


def test_window_too_short(noisy):
    # inputs at every step, so that a short window has a scaler
    rng = np.random.default_rng(5)
    i, c = rng.uniform(0, 1, (2, N))
    iob1 = exponential_trace(i, TAU_IOB)
    series = {
        "g": noisy["g"],
        "i": i,
        "c": c,
        "iob1": iob1,
        "iob": exponential_trace(iob1, TAU_IOB),
        "cob": exponential_trace(c, TAU_COB),
    }
    # lag 23 and the target: the first window with a row has 25 steps
    with pytest.raises(ValueError, match="too short"):
        fit(series, range(100, 124), 3, 24, 1.0, "arx")
    assert fit(series, range(100, 125), 3, 24, 1.0, "arx").info["n"] == 1


# Scoring


def test_column():
    assert column(60) == SCORE_HORIZON - 1 == 11
    assert column(5) == 0
    assert column(120) == HORIZON - 1
    for bad in (0, -5, 7, 125):
        with pytest.raises(ValueError, match="minutes"):
            column(bad)
    with pytest.raises(TypeError):
        column(60.0)


def test_rmse_alignment():
    truth = 1000.0 + np.arange(200.0) ** 1.5
    origins = np.array([10, 50, 175])
    pred = np.stack([truth[origins + h] for h in range(1, 25)], axis=1)
    for minutes in (5, 60, 120):
        assert rmse(pred, truth, origins, minutes) == 0.0
    off = pred + np.array([[3.0], [0.0], [-4.0]])
    assert_allclose(rmse(off, truth, origins, 60), np.sqrt(25 / 3))
    with pytest.raises(ValueError, match="origins"):
        rmse(pred, truth, origins + 1, 120)  # the last target is outside


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf, 1e200])
def test_rmse_failed_model(value):
    truth = np.full(100, 120.0)
    pred = np.full((3, 24), 121.0)
    pred[1, 11] = value
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert rmse(pred, truth, [1, 2, 3], 60) == np.inf
    # the horizon that is scored decides
    assert rmse(pred, truth, [1, 2, 3], 30) == 1.0


def test_rmse_rejects():
    truth, pred = np.full(100, 120.0), np.full((2, 12), 120.0)
    with pytest.raises(ValueError, match="shape"):
        rmse(pred, truth, [1, 2, 3], 60)
    with pytest.raises(ValueError, match="shape"):
        rmse(pred, truth, [1, 2], 65)  # H = 12 stops at 60 min
    with pytest.raises(ValueError, match="no origins"):
        rmse(pred[:0], truth, [], 60)
    truth[14] = np.nan
    with pytest.raises(ValueError, match="truth"):
        rmse(pred, truth, [1, 2], 60)


# Group 5: replicate 0 only, as in test_predictor_inputs.py


def r00_job():
    from glukoop.runner import jobs, patients

    names = [patient.name for patient in patients()]
    index = names.index("adult#001")
    (job,) = jobs(replicates=[0], patient_indices=[index])
    return job


def r00_exists():
    job = r00_job()
    return all(job.path(DATA / part).exists() for part in ("train", "lockbox"))


@pytest.mark.skipif(not r00_exists(), reason="no split simulation data")
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("d", [3, 21])
def test_real_data_r00(d, kind):
    from glukoop.data import load_development
    from glukoop.predictor_inputs import window_series
    from glukoop.runner import patients

    p = q = 12
    job = r00_job()
    assert job.replicate == 0
    signals, _ = load_development(job, root=DATA)
    signals = {key: x[:TRAIN_END] for key, x in signals.items()}
    basal = patients()[job.patient_index].basal
    series = window_series(
        signals, splits.train_window(d).start, basal, TAU_IOB, TAU_COB
    )
    origins = splits.validation_origins()
    # the burn-in takes 11 rows and the target the last one
    for window, days in (
        (splits.train_window(d), d),
        (splits.tune_window(d), d - 1),
    ):
        model = fit(series, window, p, q, 1.0, kind)
        assert model.info["n"] == days * 288 - 12
        assert model.A.shape == (38, 38) and model.B.shape == (38, 2)
        assert np.isfinite(model.A).all() and np.isfinite(model.B).all()
        pred = predict(model, series, origins, SCORE_HORIZON)
        assert pred.shape == (276, 12)
        assert np.isfinite(pred).all()


def test_scaler_type():
    # a plain value: equal fields, equal scalers
    assert Scaler({"g": 1.0}, {"g": 2.0}) == Scaler({"g": 1.0}, {"g": 2.0})
