"""Tests for structured EDMD (Stage 4b): the Koopman predictor."""

import warnings
from dataclasses import replace

import numpy as np
import pytest
from koopman_data import (
    WINDOW,
    N,
    S,
    copies,
    garbage_outside,
    make_bilinear,
    r00_exists,
    r00_series,
)
from numpy.testing import assert_allclose, assert_array_equal

from glukoop import edmd, predictors, splits
from glukoop.edmd import (
    OBSERVABLES,
    Edmd,
    count_outside,
    fit,
    fit_path,
    lattice_distance,
    learned_eigenvalues,
    lift,
    observables,
    predict,
)
from glukoop.filters import TAU_COB, TAU_IOB, decay, exponential_trace
from glukoop.predictor_inputs import state, target
from glukoop.predictors import Ridge, fit_scaler, rmse, scale, system
from glukoop.splits import HORIZON, SCORE_HORIZON

ORDERS = [(1, 1), (3, 1), (1, 6), (3, 6), (12, 24)]
KEYS = ["gg", "gi", "gc", "ii", "ic", "cc"]
LAM = 1e-2


@pytest.fixture(scope="module")
def noisy():
    return make_bilinear(seed=1, noise=2.0)


def layout(p, q):
    """Every block of the lifted state, written out by hand."""
    nz = p + 2 * q + 2
    return {
        "one": [0],
        "g": list(range(1, p + 1)),
        "registers": list(range(p + 1, p + 2 * q - 1)),
        "iob": p + 2 * q - 1,
        "cob": p + 2 * q,
        "iob1": p + 2 * q + 1,
        "psi": list(range(nz, nz + 6)),
        "size": nz + 6,
    }


def rows_of(p, q):
    return np.array(splits.fit_origins(WINDOW, max(p, q) - 1))


# The dictionary


def test_observables_by_hand(noisy):
    # Products of the normalized series, standardized once more.
    model = fit(noisy, WINDOW, 3, 6, LAM)
    w = slice(100, 700)
    g, iob, cob = (
        (noisy[key] - noisy[key][w].mean()) / noisy[key][w].std()
        for key in ("g", "iob", "cob")
    )
    raw = [g * g, g * iob, g * cob, iob * iob, iob * cob, cob * cob]
    psi = observables(scale(noisy, model.scaler), model.psi_scaler)
    assert psi.shape == (N, 6) and list(OBSERVABLES) == KEYS
    for j, (key, x) in enumerate(zip(KEYS, raw, strict=True)):
        assert_allclose(model.psi_scaler.mu[key], x[w].mean(), rtol=1e-11)
        assert_allclose(model.psi_scaler.sigma[key], x[w].std(), rtol=1e-11)
        # rounding at the scale of the peaks, about 10
        expected = (x - x[w].mean()) / x[w].std()
        assert_allclose(psi[:, j], expected, rtol=1e-11, atol=1e-12)
        assert_allclose(psi[w, j].mean(), 0, atol=1e-12)
        assert_allclose(psi[w, j].std(), 1, rtol=1e-12)


def test_signal_scaler_is_that_of_arx(noisy):
    assert fit(noisy, WINDOW, 3, 6, LAM).scaler == fit_scaler(noisy, WINDOW)


def test_constant_product():
    # g = +-1 around its mean: not constant itself, but its square is.
    series = make_bilinear(seed=1)
    series["g"] = 120.0 + np.tile([-1.0, 1.0], N // 2)
    with pytest.raises(ValueError, match="^gg is constant"):
        fit(series, WINDOW, 1, 1, LAM)


# 1: a system with a finite Koopman representation


def test_finite_koopman_representation():
    # x+ = alpha x, g+ = a g + c x^2: [1, g, x, x^2] is invariant, and x^2
    # evolves with alpha^2. The rows of g and x^2 are learned by the ridge.
    alpha, a, c = 0.9, 0.7, 0.4
    rng = np.random.default_rng(0)
    g, x = rng.uniform(-2, 2, (2, 400))
    F = np.c_[g, x, x**2]
    Y = np.c_[a * g + c * x**2, (alpha * x) ** 2]
    b0, beta = Ridge(F, Y).solve(1e-12)
    A = np.zeros((4, 4))
    A[0, 0], A[2, 2] = 1.0, alpha
    A[[1, 3], 0] = b0
    A[[1, 3], 1:] = beta.T
    eig = np.sort(np.linalg.eigvals(A).real)
    # the penalty moves the coefficients by about lam = 1e-12
    assert_allclose(eig, np.sort([1, a, alpha, alpha**2]), atol=1e-8)
    assert_allclose(A[1], [0, a, 0, c], atol=1e-8)


def test_recovers_the_bilinear_term():
    # The generator is exactly linear in [1, g, IOB, COB, g IOB]: EDMD
    # finds its row, and the physical coefficient of g IOB is -S.
    series = make_bilinear(seed=2)
    model = fit(series, WINDOW, 1, 1, 0)
    rows = rows_of(1, 1)
    pred = predict(model, series, rows, 1)
    assert_allclose(pred[:, 0], series["g"][rows + 1], rtol=1e-10)
    gi = layout(1, 1)["psi"][KEYS.index("gi")]
    scales = model.psi_scaler.sigma["gi"] * model.scaler.sigma["iob"]
    assert_allclose(model.A[1, gi] / scales, -S, rtol=1e-9)
    others = [j for j in layout(1, 1)["psi"] if j != gi]
    assert_allclose(model.A[1, others], 0, atol=1e-10)
    # without the product, a linear model cannot
    arx = predictors.fit(series, WINDOW, 1, 1, 0, "arx_iob_cob")
    assert rmse(predictors.predict(arx, series, rows, 1), series["g"], rows, 5)
    left = (
        target(series, rows) - predictors.predict(arx, series, rows, 1)[:, 0]
    )
    assert np.abs(left).max() > 0.1


# 2: nesting


@pytest.mark.parametrize("p,q", ORDERS)
def test_nesting(noisy, p, q):
    # Row g of ARX + IOB/COB and 0 on psi: the same 24 steps, whatever the
    # rows of psi are.
    arx = predictors.fit(noisy, WINDOW, p, q, LAM, "arx_iob_cob")
    model = fit(noisy, WINDOW, p, q, LAM)
    at = layout(p, q)
    nz = at["size"] - 6
    A, B = model.A.copy(), model.B.copy()
    A[p], B[p] = 0.0, arx.B[p]
    A[p, :nz] = arx.A[p]
    rng = np.random.default_rng(3)
    A[at["psi"]] = rng.standard_normal((6, at["size"]))
    B[at["psi"]] = rng.standard_normal((6, 2))
    k = np.arange(100, 880)
    # atol: rounding at the scale of 100 mg/dL
    assert_allclose(
        predict(replace(model, A=A, B=B), noisy, k),
        predictors.predict(arx, noisy, k),
        rtol=1e-12,
        atol=1e-10,
    )


def test_products_never_raise_the_training_loss(noisy):
    p, q = 3, 6
    rows = rows_of(p, q)

    def loss(model, module):
        error = module.predict(model, noisy, rows, 1)[:, 0]
        error = (error - target(noisy, rows)) / model.scaler.sigma["g"]
        size = np.sum(model.A[p, 1:] ** 2) + np.sum(model.B[p] ** 2)
        return np.mean(error**2) + LAM * size

    arx = predictors.fit(noisy, WINDOW, p, q, LAM, "arx_iob_cob")
    model = fit(noisy, WINDOW, p, q, LAM)
    assert loss(model, edmd) <= loss(arx, predictors) * (1 + 1e-12)


# 3: one step is the regression


@pytest.mark.parametrize("p,q", ORDERS)
def test_one_step_is_the_regression(noisy, p, q):
    model = fit(noisy, WINDOW, p, q, LAM)
    rows = rows_of(p, q)
    s = scale(noisy, model.scaler)
    psi = observables(s, model.psi_scaler)
    X, U = state(s, rows, p, q)
    F = np.c_[X[:, 1:], psi[rows], U]
    # one ridge per target, each with the same lam
    expected = []
    for y in (s["g"][rows + 1], *psi[rows + 1].T):
        b0, beta = Ridge(F, y).solve(LAM)
        expected.append((b0 + F @ beta)[:, 0])
    Z, V = lift(model, noisy, rows)
    after = Z @ model.A.T + V @ model.B.T
    learned = [p, *layout(p, q)["psi"]]
    assert_allclose(
        after[:, learned], np.transpose(expected), rtol=1e-10, atol=1e-11
    )
    g = model.scaler.sigma["g"] * after[:, p] + model.scaler.mu["g"]
    assert_allclose(predict(model, noisy, rows, 1)[:, 0], g, rtol=1e-13)
    assert model.info["n"] == len(rows)
    assert model.info["columns"] == F.shape[1] == p + 2 * q + 8
    assert_allclose(model.info["dof"], Ridge(F, X[:, 1]).dof(LAM), rtol=1e-9)
    assert_allclose(
        model.info["cond"], np.linalg.cond(F - F.mean(axis=0)), rtol=1e-6
    )


# 4 and 5: the structure of A


@pytest.mark.parametrize("p,q", ORDERS)
def test_exact_rows_are_those_of_arx(noisy, p, q):
    model = fit(noisy, WINDOW, p, q, LAM)
    arx = predictors.fit(noisy, WINDOW, p, q, LAM, "arx_iob_cob")
    at = layout(p, q)
    nz = at["size"] - 6
    assert model.A.shape == (nz + 6, nz + 6) and model.B.shape == (nz + 6, 2)
    exact = [j for j in range(nz) if j != p]
    assert_array_equal(model.A[exact, :nz], arx.A[exact])
    assert_array_equal(model.A[exact, nz:], 0.0)
    assert_array_equal(model.B[exact], arx.B[exact])
    learned = [p, *at["psi"]]
    assert_array_equal(model.A[learned, at["iob1"]], 0.0)
    others = [j for j in range(nz + 6) if j != at["iob1"]]
    assert (model.A[np.ix_(learned, others)] != 0).all()
    assert (model.B[learned] != 0).all()


@pytest.mark.parametrize("p,q", ORDERS)
def test_block_triangular(noisy, p, q):
    model = fit(noisy, WINDOW, p, q, LAM)
    at = layout(p, q)
    J = at["g"] + at["psi"]
    rest = [j for j in range(at["size"]) if j not in J]
    assert not model.A[np.ix_(rest, J)].any()
    values = learned_eigenvalues(model)
    assert values.shape == (p + 6,)
    direct = np.linalg.eigvals(model.A[np.ix_(J, J)])
    assert_array_equal(values, direct)
    assert model.info["rho_M"] == np.abs(direct).max()
    assert model.info["rho_A"] == max(1.0, model.info["rho_M"])
    # The trace is the sum of all eigenvalues: 1, alpha_I twice, alpha_C,
    # the zeros of the registers and those of M.
    known = 1 + 2 * decay(TAU_IOB) + decay(TAU_COB)
    assert_allclose(np.trace(model.A), known + values.sum().real, rtol=1e-10)


# The rollout


def naive_rollout(model, series, k, H):
    """Plain loops: the filters in physical units, psi by its own rows."""
    p, q, A, B = model.p, model.q, model.A, model.B
    at, mu, sigma = layout(p, q), model.scaler.mu, model.scaler.sigma
    a_i, a_c = decay(TAU_IOB), decay(TAU_COB)

    def norm(key, v):
        return (v - mu[key]) / sigma[key]

    g = [norm("g", series["g"][k - j]) for j in reversed(range(p))]
    i = [series["i"][k - j] for j in reversed(range(q))]
    c = [series["c"][k - j] for j in reversed(range(q))]
    iob1, iob, cob = (series[key][k] for key in ("iob1", "iob", "cob"))
    values = {"g": g[-1], "iob": norm("iob", iob), "cob": norm("cob", cob)}
    psi = [
        (values[a] * values[b] - model.psi_scaler.mu[key])
        / model.psi_scaler.sigma[key]
        for key, (a, b) in OBSERVABLES.items()
    ]
    out = []
    for _ in range(H):
        x = [1.0, *g]
        x += [norm("i", v) for v in i[:-1]] + [norm("c", v) for v in c[:-1]]
        x += [norm("iob", iob), norm("cob", cob), 0.0, *psi]
        u = [norm("i", i[-1]), norm("c", c[-1])]
        new = [
            sum(a * b for a, b in zip(A[r], x, strict=True))
            + sum(a * b for a, b in zip(B[r], u, strict=True))
            for r in (p, *at["psi"])
        ]
        iob = a_i * iob + (1 - a_i) * iob1
        iob1 = a_i * iob1 + (1 - a_i) * i[-1]
        cob = a_c * cob + (1 - a_c) * c[-1]
        g, psi = g[1:] + [new[0]], new[1:]
        i, c = i[1:] + [0.0], c[1:] + [0.0]  # basal, no carbohydrates
        out.append(sigma["g"] * new[0] + mu["g"])
    return out


@pytest.mark.parametrize("p,q", ORDERS)
def test_rollout_against_naive_loop(noisy, p, q):
    model = fit(noisy, WINDOW, p, q, LAM)
    origins = [40, 101, 350, 351, 352, 698, 750, N - 1]
    pred = predict(model, noisy, origins)
    assert pred.shape == (8, HORIZON)
    naive = [naive_rollout(model, noisy, k, HORIZON) for k in origins]
    # 24 steps of rounding, at the scale of 100 mg/dL
    assert_allclose(pred, naive, rtol=1e-9, atol=1e-7)


@pytest.mark.parametrize("key", ["i", "c"])
def test_input_of_step_0_is_real(noisy, key):
    model, k = fit(noisy, WINDOW, 3, 6, LAM), 400
    base = predict(model, noisy, [k])
    now = copies(noisy)
    now[key][k] += 1.0
    assert (predict(model, now, [k]) != base).all()


# 6: leaks and causality


def same_model(a, b):
    assert (a.kind, a.p, a.q, a.lam) == (b.kind, b.p, b.q, b.lam)
    assert_array_equal(a.A, b.A)
    assert_array_equal(a.B, b.B)
    assert a.scaler == b.scaler and a.psi_scaler == b.psi_scaler
    assert a.info == b.info


@pytest.mark.parametrize("p,q", ORDERS)
def test_fit_leak(noisy, p, q):
    # Bit for bit: nothing outside the window reaches the model.
    same_model(
        fit(garbage_outside(noisy, WINDOW), WINDOW, p, q, LAM),
        fit(noisy, WINDOW, p, q, LAM),
    )


def test_fit_with_nan_before_the_window(noisy):
    # as window_series gives it
    series = copies(noisy)
    for x in series.values():
        x[: WINDOW.start] = np.nan
    same_model(fit(series, WINDOW, 3, 6, LAM), fit(noisy, WINDOW, 3, 6, LAM))


@pytest.mark.parametrize("p,q", ORDERS)
def test_prediction_is_causal(noisy, p, q):
    model = fit(noisy, WINDOW, p, q, LAM)
    rng = np.random.default_rng(4)
    for k in (150, 698, 699, 780, N - 1):
        base = predict(model, noisy, [k])
        size = N - k - 1
        for future in (np.full(size, np.nan), rng.uniform(-1e3, 1e3, size)):
            series = copies(noisy)
            for x in series.values():
                x[k + 1 :] = future
            assert_array_equal(predict(model, series, [k]), base)


# Diagnostics


def test_closure(noisy):
    model = fit(noisy, WINDOW, 3, 6, LAM)
    rows = rows_of(3, 6)
    Z, V = lift(model, noisy, rows)
    after = Z @ model.A.T + V @ model.B.T
    psi = observables(scale(noisy, model.scaler), model.psi_scaler)[rows + 1]
    assert list(model.info["closure"]) == KEYS
    for j, key in enumerate(KEYS):
        error = psi[:, j] - after[:, layout(3, 6)["psi"][j]]
        share = np.sum(error**2) / np.sum((psi[:, j] - psi[:, j].mean()) ** 2)
        assert_allclose(model.info["closure"][key], share, rtol=1e-9)
        assert 0 < share < 1


def test_closure_of_a_closed_row():
    # COB+ = a COB + (1 - a) c. Between meals its square is closed, at a
    # meal it is not: with every input 0, cc is exact and gc is not.
    series = make_bilinear(seed=1)
    a_c = decay(TAU_COB)
    for key in ("c", "i"):
        # a constant signal has no scaler: one tiny last input
        series[key] = np.zeros(N)
        series[key][WINDOW.stop - 1] = 1e-9
    series["iob1"] = exponential_trace(series["i"], TAU_IOB, x0=0.5)
    series["iob"] = exponential_trace(series["iob1"], TAU_IOB, x0=0.3)
    series["cob"] = exponential_trace(series["c"], TAU_COB, x0=20.0)
    assert_allclose(series["cob"][101] / series["cob"][100], a_c)
    closure = fit(series, WINDOW, 1, 1, 0).info["closure"]
    assert closure["cc"] < 1e-15
    assert closure["gc"] > 1e-12


def test_lattice_distance(noisy):
    # A model whose psi are true products: diagonal rows on the lattice.
    arx = predictors.fit(noisy, WINDOW, 1, 1, LAM, "arx_iob_cob")
    model = fit(noisy, WINDOW, 1, 1, LAM)
    a, a_i, a_c = arx.A[1, 1], decay(TAU_IOB), decay(TAU_COB)
    products = [a * a, a * a_i, a * a_c, a_i * a_i, a_i * a_c, a_c * a_c]
    A = model.A.copy()
    A[[1, *layout(1, 1)["psi"]]] = 0.0
    A[1, 1] = a
    for j, value in zip(layout(1, 1)["psi"], products, strict=True):
        A[j, j] = value
    exact = replace(model, A=A)
    assert_allclose(lattice_distance(exact, arx), 0, atol=1e-14)
    A[layout(1, 1)["psi"][5]] *= 2.0
    far = lattice_distance(replace(model, A=A), arx)
    assert np.count_nonzero(far > 0.5) == 1
    assert lattice_distance(fit(noisy, WINDOW, 3, 6, LAM), arx).shape == (9,)


def test_count_outside():
    pred = [[0.0, 1000.0, 500.0], [-1e-9, 1000.1, np.nan], [np.inf, 1, -5]]
    assert count_outside(pred) == 5
    assert count_outside(np.full((3, 24), 120.0)) == 0


def test_unstable_model_is_not_clipped(noisy):
    model = fit(noisy, WINDOW, 3, 4, LAM)
    A = model.A.copy()
    A[-1, -1] = 1e40
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pred = predict(replace(model, A=A), noisy, [300, 301])
        assert rmse(pred, noisy["g"], [300, 301], 60) == np.inf
    assert np.isfinite(pred[:, 0]).all()
    assert not np.isfinite(pred[:, -1]).any()
    assert count_outside(pred) > 0


# The interface


def test_model_fields(noisy):
    model = fit(noisy, WINDOW, 3, 6, LAM)
    assert isinstance(model, Edmd) and isinstance(model, predictors.Linear)
    assert (model.kind, model.lam, model.rank) == ("edmd", LAM, None)
    A, B, C = system(model)
    Z, _ = lift(model, noisy, [300])
    assert (C @ Z[0])[0] == scale(noisy, model.scaler)["g"][300]
    for M in (A, B):
        with pytest.raises(ValueError, match="read-only"):
            M[0, 0] = 2.0
    assert model != fit(noisy, WINDOW, 3, 6, LAM)
    # the predict of the wrong module fails instead of ignoring psi
    with pytest.raises(ValueError):
        predictors.predict(model, noisy, [300])


def test_fit_path_is_fit(noisy):
    lams = [1e2, 1e-4, 1.0, 1e-2]
    path = fit_path(noisy, WINDOW, 3, 6, lams)
    assert [m.lam for m in path] == lams
    for model, lam in zip(path, lams, strict=True):
        same_model(model, fit(noisy, WINDOW, 3, 6, lam))
    assert path[0].info["dof"] < path[1].info["dof"]


def test_origins_and_horizons(noisy):
    model = fit(noisy, WINDOW, 3, 6, LAM)
    k = [500, 200, 500, 321]
    whole = predict(model, noisy, k)
    assert_array_equal(predict(model, noisy, k, SCORE_HORIZON), whole[:, :12])
    for row, origin in zip(whole, k, strict=True):
        # BLAS may order the sums differently for one row
        assert_allclose(row, predict(model, noisy, [origin])[0], rtol=1e-11)
    assert predict(model, noisy, []).shape == (0, 24)


def test_extreme_predictions_are_kept(noisy):
    # A row of g that is a constant: 1e3, -1e3 or 1e307 sigma above mu.
    model = fit(noisy, WINDOW, 3, 4, LAM)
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
    predict(fit(noisy, WINDOW, 3, 6, LAM), noisy, range(200, 300))
    for key, x in before.items():
        assert_array_equal(noisy[key], x)


def test_validation(noisy):
    model = fit(noisy, WINDOW, 3, 6, LAM)
    for bad in ([4], [N], [-1], [300.0], [True]):
        with pytest.raises(ValueError, match="origins"):
            predict(model, noisy, bad)
    for H, error in ((0, ValueError), (25, ValueError), (12.0, TypeError)):
        with pytest.raises(error):
            predict(model, noisy, [300], H)
    for lam in (-1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="lam"):
            fit(noisy, WINDOW, 3, 6, lam)
    with pytest.raises(ValueError, match="p and q"):
        fit(noisy, WINDOW, 0, 6, LAM)
    with pytest.raises(ValueError, match="empty window"):
        fit(noisy, range(100, 100), 3, 6, LAM)
    other = {**noisy, "iob": exponential_trace(noisy["iob1"], 130.0)}
    with pytest.raises(ValueError, match="iob does not follow"):
        fit(other, WINDOW, 3, 6, LAM)
    for key in noisy:
        series = copies(noisy)
        series[key][300] = np.nan
        with pytest.raises(ValueError, match="NaN"):
            predict(model, series, [300])


# 7: replicate 0


@pytest.mark.skipif(not r00_exists(), reason="no split simulation data")
@pytest.mark.parametrize("d", [3, 21])
def test_real_data_r00(d):
    series = r00_series(d)
    origins = splits.validation_origins()
    for model in fit_path(series, splits.tune_window(d), 12, 12, [1e-4, 1.0]):
        assert model.A.shape == (44, 44) and model.B.shape == (44, 2)
        assert np.isfinite(model.A).all() and np.isfinite(model.B).all()
        assert model.info["n"] == (d - 1) * 288 - 12
        # An unstable model is a failure to report (inf), not an exception.
        pred = predict(model, series, origins, SCORE_HORIZON)
        assert pred.shape == (276, 12)
        score = rmse(pred, series["g"], origins, 60)
        assert np.isfinite(score) == np.isfinite(pred[:, 11]).all()
