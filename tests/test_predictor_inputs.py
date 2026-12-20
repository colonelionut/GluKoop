"""Tests for the predictor inputs (Stage 4).

The time constants are of the order of those in docs/time_constants.md;
here they are test data.
"""

import re
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from glukoop import splits
from glukoop.filters import cob, decay, exponential_trace, iob, iob_stages
from glukoop.predictor_inputs import (
    SERIES,
    announced,
    excess,
    input_names,
    state,
    state_dim,
    state_names,
    target,
    window_series,
)
from glukoop.simulate import SAMPLE_TIME, STEPS_PER_DAY
from glukoop.splits import D_GRID, TRAIN_DAYS, TRAIN_END

BASAL = 0.0134  # U/min, as in test_filters
STEP = BASAL * SAMPLE_TIME  # U per step at basal
TAU_I = 133.0
TAU_C = 110.0
RTOL = 1e-12
KEYS = {"g", "i", "c", "iob1", "iob", "cob"}
DATA = Path(__file__).resolve().parent.parent / "data" / "primary"


def make(n=600, seed=0):
    """Synthetic signals: basal, rare boluses, rare meals, a few rescues."""
    rng = np.random.default_rng(seed)
    cgm = np.clip(100 + 15 * rng.standard_normal(n), 40.0, None)
    insulin = np.full(n, STEP)
    bolus = rng.random(n) < 0.05
    insulin[bolus] += rng.uniform(0.1, 1.0, bolus.sum())
    carbs = np.zeros(n)
    meal = rng.random(n) < 0.03
    carbs[meal] = rng.uniform(20, 60, meal.sum())
    rescue = np.zeros(n)
    rescue[rng.choice(n, size=3, replace=False)] = 15.0
    return {"cgm": cgm, "insulin": insulin, "carbs": carbs, "rescue": rescue}


def run(signals, start=0, level=0):
    return window_series(signals, start, BASAL, TAU_I, TAU_C, level=level)


# announced


def test_announced_levels():
    s = make()
    assert_array_equal(announced(s, 0), s["carbs"] + s["rescue"])
    assert_array_equal(announced(s, 1), s["carbs"])


@pytest.mark.parametrize("level", [0, 1])
def test_announced_is_a_copy(level):
    s = make()
    before = {k: v.copy() for k, v in s.items()}
    c = announced(s, level)
    assert c is not s["carbs"] and c is not s["rescue"]
    c[:] = -1.0
    for k in s:
        assert_array_equal(s[k], before[k])


# True is left out on purpose: True == 1, so it passes as level 1.
@pytest.mark.parametrize("level", [-1, 2, "0", None])
def test_announced_bad_level(level):
    with pytest.raises(ValueError, match="level"):
        announced(make(), level)


@pytest.mark.parametrize(
    "carbs",
    [
        np.array([1.0, -1.0, 0.0]),
        np.array([1.0, np.nan, 0.0]),
        np.zeros((3, 1)),
    ],
    ids=["negative", "nan", "2-D"],
)
def test_announced_bad_carbs(carbs):
    with pytest.raises(ValueError, match="carbs"):
        announced({"carbs": carbs, "rescue": np.zeros(3)}, 0)


# excess


def test_excess_at_basal_is_zero():
    assert_array_equal(excess(np.full(10, STEP), BASAL), np.zeros(10))


def test_excess_bolus():
    u = np.full(10, STEP)
    u[4] += 0.5
    expected = np.zeros(10)
    expected[4] = 0.5
    assert_allclose(excess(u, BASAL), expected, rtol=RTOL, atol=1e-15)


def test_excess_rounding_passes():
    u = np.full(10, STEP)
    u[3] = STEP * (1 - 1e-12)
    assert_array_equal(excess(u, BASAL), np.zeros(10))


def test_excess_deficit_fails():
    u = np.full(10, STEP)
    u[3] = STEP * (1 - 1e-6)
    with pytest.raises(ValueError, match="below basal"):
        excess(u, BASAL)


def test_excess_wrong_units():
    # basal in U/min passed where U per step is expected: factor 5 forgotten
    with pytest.raises(ValueError, match="below basal"):
        excess(np.full(10, BASAL), BASAL)


@pytest.mark.parametrize("basal", [0.0, -0.01, np.nan, np.inf])
def test_excess_bad_basal(basal):
    with pytest.raises(ValueError, match="basal"):
        excess(np.full(10, STEP), basal)


def test_excess_nonnegative_and_input_kept():
    u = make()["insulin"]
    before = u.copy()
    x = excess(u, BASAL)
    assert (x >= 0).all()
    assert_array_equal(u, before)


# window_series


def test_keys_and_shapes():
    out = run(make())
    assert set(out) == KEYS
    for x in out.values():
        assert x.shape == (600,)


@pytest.mark.parametrize("start", [0, 1, 100, 599])
def test_nan_before_finite_after(start):
    out = run(make(), start)
    for k, x in out.items():
        assert np.isnan(x[:start]).all(), k
        assert np.isfinite(x[start:]).all(), k
        assert x[start:].size == 600 - start


@pytest.mark.parametrize("start", [0, 1, 100, 599])
def test_filters_are_zero_at_start(start):
    out = run(make(), start)
    assert out["iob1"][start] == 0.0
    assert out["iob"][start] == 0.0
    assert out["cob"][start] == 0.0


@pytest.mark.parametrize("level", [0, 1])
def test_signals_pass_through(level):
    s, start = make(), 100
    out = run(s, start, level)
    tail = {k: v[start:] for k, v in s.items()}
    assert_array_equal(out["g"][start:], s["cgm"][start:])
    assert_array_equal(out["i"][start:], excess(tail["insulin"], BASAL))
    assert_array_equal(out["c"][start:], announced(tail, level))


@pytest.mark.parametrize("start", [0, 100])
def test_equivalent_to_filters(start):
    s = make()
    out = run(s, start)
    c = s["carbs"][start:] + s["rescue"][start:]
    assert_allclose(
        out["iob"][start:],
        iob(s["insulin"][start:], BASAL, TAU_I),
        rtol=RTOL,
    )
    assert_allclose(
        out["iob1"][start:],
        iob_stages(s["insulin"][start:], BASAL, TAU_I)[0],
        rtol=RTOL,
    )
    assert_array_equal(
        out["iob"][start:], exponential_trace(out["iob1"][start:], TAU_I)
    )
    assert_allclose(out["cob"][start:], cob(c, TAU_C), rtol=RTOL)


def test_recurrence_by_hand():
    s = make()
    s["insulin"][:] = STEP
    t0, B = 50, 0.7
    s["insulin"][t0] += B
    out = run(s)
    a = decay(TAU_I)
    # Causal: the bolus delivered at t0 is not in iob1 at t0 ...
    assert_array_equal(out["iob1"][: t0 + 1], np.zeros(t0 + 1))
    assert_allclose(out["iob1"][t0 + 1], (1 - a) * B, rtol=RTOL)
    assert_allclose(out["iob1"][t0 + 2], a * (1 - a) * B, rtol=RTOL)
    # ... and reaches iob one step later, through the second stage.
    assert_array_equal(out["iob"][: t0 + 2], np.zeros(t0 + 2))
    assert_allclose(out["iob"][t0 + 2], (1 - a) ** 2 * B, rtol=RTOL)
    assert_allclose(out["iob"][t0 + 3], 2 * a * (1 - a) ** 2 * B, rtol=RTOL)


def test_strictly_causal():
    s = make()
    base = run(s, 100)
    for k in (100, 250, 597):
        t = {key: v.copy() for key, v in s.items()}
        t["insulin"][k] += 1.0
        t["carbs"][k] += 30.0
        out = run(t, 100)
        for f in ("iob1", "cob"):
            assert_array_equal(out[f][: k + 1], base[f][: k + 1])
            assert out[f][k + 1] > base[f][k + 1]
        # two stages: one step more
        assert_array_equal(out["iob"][: k + 2], base["iob"][: k + 2])
        assert out["iob"][k + 2] > base["iob"][k + 2]


@pytest.mark.parametrize("m", [101, 300, 599])
@pytest.mark.parametrize("level", [0, 1])
def test_prefix_invariance(m, level):
    s, start = make(), 100
    full = run(s, start, level)
    cut = run({k: v[:m] for k, v in s.items()}, start, level)
    for k in KEYS:
        assert_array_equal(full[k][:m], cut[k])


def test_levels():
    s, start = make(), 100
    s["rescue"][150] = 15.0  # a rescue inside the window, whatever the seed
    out0, out1 = run(s, start, 0), run(s, start, 1)
    assert_allclose(
        out0["c"][start:] - out1["c"][start:],
        s["rescue"][start:],
        rtol=RTOL,
        atol=1e-12,
    )
    assert_allclose(
        out1["cob"][start:],
        cob(s["carbs"][start:], TAU_C),
        rtol=RTOL,
    )
    assert (out0["cob"][151:] > out1["cob"][151:]).all()


def test_start_dependence_is_exact():
    # Two starts s1 < s2, m = k - s2, d = (series from s1) - (from s2):
    #   d1_k = a^m d1_s2,   d_k = a^m d_s2 + m (1 - a) a^(m-1) d1_s2,
    # with d1_s2 = iob1_s1[s2] and d_s2 = iob_s1[s2] (the s2 start is 0).
    n, s1, s2 = 1200, 100, 300
    s = make(n)
    a_out, b_out = run(s, s1), run(s, s2)
    a1, b1 = a_out["iob1"], b_out["iob1"]
    a2, b2 = a_out["iob"], b_out["iob"]
    assert a1[s2] > 0 and a2[s2] > 0  # a bolus before s2 is still on board
    m = np.arange(n - s2)
    alpha = decay(TAU_I)
    peak = np.nanmax(a1)
    assert_allclose(
        a1[s2:] - b1[s2:],
        alpha**m * a1[s2],
        rtol=RTOL,
        atol=1e-12 * peak,
    )
    assert_allclose(
        a2[s2:] - b2[s2:],
        alpha**m * a2[s2] + m * (1 - alpha) * alpha ** (m - 1.0) * a1[s2],
        rtol=RTOL,
        atol=1e-12 * peak,
    )
    later = s2 + 2 * STEPS_PER_DAY
    for x, y in ((a1, b1), (a2, b2)):
        assert abs(x[later] - y[later]) < 1e-8 * peak


# validation


@pytest.mark.parametrize("level", [-1, 2, "0", None])
def test_window_bad_level(level):
    with pytest.raises(ValueError, match="level"):
        run(make(), 0, level)


@pytest.mark.parametrize("start", [-1, 600])
def test_window_bad_start(start):
    with pytest.raises(ValueError, match="start"):
        run(make(), start)


@pytest.mark.parametrize("start", [1.9, 1.0])
def test_window_float_start(start):
    with pytest.raises(TypeError):
        run(make(), start)


def test_window_numpy_int_start():
    s = make()
    assert_array_equal(run(s, np.int64(100))["iob"], run(s, 100)["iob"])


def test_window_length_mismatch():
    s = make()
    s["insulin"] = s["insulin"][:-1]
    with pytest.raises(ValueError, match="insulin"):
        run(s)


@pytest.mark.parametrize("key", ["cgm", "insulin", "carbs", "rescue"])
def test_window_missing_key(key):
    s = make()
    del s[key]
    with pytest.raises(KeyError):
        run(s)


@pytest.mark.parametrize("value", [np.nan, -1.0])
def test_window_bad_cgm(value):
    s = make()
    s["cgm"][10] = value
    with pytest.raises(ValueError, match="cgm"):
        run(s)


def test_window_insulin_below_basal():
    s = make()
    s["insulin"][200] = 0.5 * STEP
    with pytest.raises(ValueError, match="below basal"):
        run(s, 100)


# isolation


def test_window_input_not_modified():
    s = make()
    before = {k: v.copy() for k, v in s.items()}
    run(s, 100)
    for k in s:
        assert_array_equal(s[k], before[k])


def test_window_output_is_not_a_view():
    s = make()
    before = s["cgm"].copy()
    out = run(s, 0)
    out["g"][:] = -1.0
    assert_array_equal(s["cgm"], before)


# real data: replicate 0 only, as in test_filters.py


def r00_job():
    from glukoop.runner import jobs

    (job,) = jobs(replicates=[0], patient_indices=[0])
    return job


def r00_exists():
    job = r00_job()
    return all(job.path(DATA / part).exists() for part in ("train", "lockbox"))


def r00_basal(job):
    from glukoop.runner import patients

    return patients()[job.patient_index].basal


@pytest.mark.skipif(not r00_exists(), reason="no split simulation data")
@pytest.mark.parametrize("d", D_GRID)
def test_real_data_r00(d):
    from glukoop.data import load_development

    job = r00_job()
    assert job.replicate == 0
    signals, _ = load_development(job, root=DATA)
    start = (TRAIN_DAYS - d) * STEPS_PER_DAY
    out = window_series(signals, start, r00_basal(job), TAU_I, TAU_C)
    for k, x in out.items():
        assert x.shape == (29 * STEPS_PER_DAY,)
        assert np.isnan(x[:start]).all(), k
        assert np.isfinite(x[start:]).all(), k
    assert (out["iob"][start:] >= 0).all()


@pytest.mark.skipif(not r00_exists(), reason="no split simulation data")
@pytest.mark.parametrize("d", D_GRID)
def test_real_data_r00_prefix(d):
    from glukoop.data import load_development, load_train

    job = r00_job()
    basal = r00_basal(job)
    train, _ = load_train(job, root=DATA)
    whole, _ = load_development(job, root=DATA)
    start = (TRAIN_DAYS - d) * STEPS_PER_DAY
    cut = window_series(train, start, basal, TAU_I, TAU_C)
    full = window_series(whole, start, basal, TAU_I, TAU_C)
    m = train["cgm"].size
    assert m == TRAIN_END + STEPS_PER_DAY  # 22 S
    for k in KEYS:
        assert_array_equal(full[k][:m], cut[k])


# state: an index-coded series
#
# Every value says where it comes from: key code + time index, e.g.
# g[17] = 1017, i[17] = 2017. A column taken from the wrong series or the
# wrong step is visible at once, and no two series share a value.

N = 60
CODE = {"g": 1000.0, "i": 2000.0, "c": 3000.0, "iob": 4000.0, "cob": 5000.0}
NAME = re.compile(r"^(g|i|c|iob|cob)\[k(?:-(\d+))?\]$")


def coded(n=N):
    t = np.arange(n, dtype=np.float64)
    return {key: CODE[key] + t for key in SERIES}


def code(key, t):
    return CODE[key] + t


def parse(name):
    """'g[k-2]' -> ('g', 2), 'iob[k]' -> ('iob', 0)."""
    m = NAME.match(name)
    assert m, name
    return m.group(1), int(m.group(2) or 0)


def naive_state(s, origins, p, q):
    """The definition, with plain loops."""
    X, U = [], []
    for k in origins:
        row = [1.0]
        for j in range(p - 1, -1, -1):
            row.append(s["g"][k - j])
        for key in ("i", "c"):
            for j in range(q - 1, 0, -1):
                row.append(s[key][k - j])
        row += [s["iob"][k], s["cob"][k]]
        X.append(row)
        U.append([s["i"][k], s["c"][k]])
    m = len(X)
    return (
        np.array(X, dtype=np.float64).reshape(m, 1 + p + 2 * (q - 1) + 2),
        np.array(U, dtype=np.float64).reshape(m, 2),
    )


def first(p, q):
    return max(p, q) - 1


PQ = [(p, q) for p in (1, 2, 5) for q in (1, 2, 4)]


# alignment


@pytest.mark.parametrize("p,q", PQ)
def test_state_alignment(p, q):
    s = coded()
    origins = range(first(p, q), N)
    X, U = state(s, origins, p, q)
    assert X.shape == (len(origins), state_dim(p, q))
    assert U.shape == (len(origins), 2)
    for r, k in enumerate(origins):
        row = [1.0]
        row += [code("g", k - j) for j in range(p - 1, -1, -1)]
        row += [code("i", k - j) for j in range(q - 1, 0, -1)]
        row += [code("c", k - j) for j in range(q - 1, 0, -1)]
        row += [code("iob", k), code("cob", k)]
        assert_array_equal(X[r], row)
        assert_array_equal(U[r], [code("i", k), code("c", k)])


@pytest.mark.parametrize("p,q", PQ)
def test_state_names_do_not_lie(p, q):
    s = coded()
    k = np.arange(first(p, q), N)
    X, U = state(s, k, p, q)
    names = state_names(p, q)
    assert len(names) == state_dim(p, q) == X.shape[1]
    assert len(set(names)) == len(names)
    assert names[0] == "1"
    assert_array_equal(X[:, 0], np.ones(k.size))
    for col, name in enumerate(names[1:], start=1):
        key, j = parse(name)
        assert_array_equal(X[:, col], code(key, k - j), err_msg=name)
    for col, name in enumerate(input_names()):
        key, j = parse(name)
        assert j == 0
        assert_array_equal(U[:, col], code(key, k), err_msg=name)


def test_state_names_exact():
    assert state_names(3, 3) == [
        "1",
        "g[k-2]",
        "g[k-1]",
        "g[k]",
        "i[k-2]",
        "i[k-1]",
        "c[k-2]",
        "c[k-1]",
        "iob[k]",
        "cob[k]",
    ]
    assert input_names() == ["i[k]", "c[k]"]


# dimensions


@pytest.mark.parametrize("p", [1, 2, 5])
def test_state_q1_has_no_input_lag(p):
    names = state_names(p, 1)
    assert not any(n.startswith(("i[", "c[")) for n in names)
    X, _ = state(coded(), range(first(p, 1), N), p, 1)
    assert X.shape[1] == 1 + p + 2


@pytest.mark.parametrize("q", [1, 2, 4])
def test_state_p1_is_only_g_k(q):
    names = state_names(1, q)
    assert [n for n in names if n.startswith("g[")] == ["g[k]"]


@pytest.mark.parametrize("p", range(1, 8))
@pytest.mark.parametrize("q", range(1, 8))
def test_state_dim_formula(p, q):
    assert state_dim(p, q) == 1 + p + 2 * (q - 1) + 2
    assert len(state_names(p, q)) == state_dim(p, q)


@pytest.mark.parametrize("p,q", [(2.0, 2), (2, 2.0), (1.5, 1), (1, 1.5)])
def test_state_float_orders(p, q):
    # an order is an index: 1.9 is a bug of the caller, not 1
    with pytest.raises(TypeError):
        state_dim(p, q)
    with pytest.raises(TypeError):
        state_names(p, q)
    with pytest.raises(TypeError):
        state(coded(), [10], p, q)


@pytest.mark.parametrize("p,q", [(0, 1), (1, 0), (-1, 2)])
def test_state_bad_orders(p, q):
    with pytest.raises(ValueError, match="p and q"):
        state_dim(p, q)
    with pytest.raises(ValueError, match="p and q"):
        state(coded(), [10], p, q)


# u_k is not in x: x and u would be exactly collinear (the protocol rule)


@pytest.mark.parametrize("p,q", PQ)
def test_state_u_not_in_x(p, q):
    X, U = state(coded(), range(first(p, q), N), p, q)
    for col in range(X.shape[1]):
        for j in range(2):
            assert not np.array_equal(X[:, col], U[:, j]), (
                state_names(p, q)[col],
                input_names()[j],
            )
    assert not {"i[k]", "c[k]"} & set(state_names(p, q))


# causality


@pytest.mark.parametrize("p,q", [(5, 4), (1, 1), (2, 4)])
def test_state_future_does_not_enter(p, q):
    s = coded()
    rng = np.random.default_rng(1)
    for k in (first(p, q), 20, N - 2, N - 1):
        X, U = state(s, [k], p, q)
        t = {key: v.copy() for key, v in s.items()}
        for key in SERIES:
            t[key][k + 1 :] = rng.uniform(-1e3, 1e3, N - k - 1)
        Xt, Ut = state(t, [k], p, q)
        assert_array_equal(Xt, X)
        assert_array_equal(Ut, U)


@pytest.mark.parametrize("key,col", [("i", 0), ("c", 1)])
def test_state_input_at_k_is_only_in_u(key, col):
    p, q, k = 3, 4, 30
    s = coded()
    X, U = state(s, [k], p, q)
    t = {kk: v.copy() for kk, v in s.items()}
    t[key][k] += 7.0
    Xt, Ut = state(t, [k], p, q)
    assert_array_equal(Xt, X)
    assert Ut[0, col] == U[0, col] + 7.0
    assert Ut[0, 1 - col] == U[0, 1 - col]


def _bolus_changes(lag, p=3, q=3, start=100, k=200):
    """The columns of x_k that a bolus at k - lag changes, and u_k moved?"""
    sig = make()
    X, U = state(run(sig, start), [k], p, q)
    sig2 = {key: v.copy() for key, v in sig.items()}
    sig2["insulin"][k - lag] += 0.5
    X2, U2 = state(run(sig2, start), [k], p, q)
    names = state_names(p, q)
    changed = {names[j] for j in np.flatnonzero(X2[0] != X[0])}
    return changed, X, X2, names, not np.array_equal(U2, U)


def test_state_insulin_at_k_minus_1_is_only_a_lag():
    # Two IOB stages: the bolus at k - 1 is in iob1_k, not yet in iob_k.
    changed, *_, u_moved = _bolus_changes(1)
    assert changed == {"i[k-1]"}
    assert not u_moved


def test_state_insulin_at_k_minus_2_moves_iob():
    changed, X, X2, names, u_moved = _bolus_changes(2)
    assert changed == {"i[k-2]", "iob[k]"}
    col = names.index("iob[k]")
    assert X2[0, col] > X[0, col]
    assert not u_moved


@pytest.mark.parametrize("m", [20, 41, 59])
@pytest.mark.parametrize("p,q", [(5, 4), (2, 1)])
def test_state_prefix_invariance(m, p, q):
    start = 100
    full = run(make(), start)
    cut = {key: v[: start + m] for key, v in full.items()}
    k = np.arange(start + first(p, q), start + m)
    Xf, Uf = state(full, k, p, q)
    Xc, Uc = state(cut, k, p, q)
    assert_array_equal(Xc, Xf)
    assert_array_equal(Uc, Uf)
    # and the same rows as the whole set of origins
    allk = np.arange(start + first(p, q), 600)
    Xa, Ua = state(full, allk, p, q)
    assert_array_equal(Xa[: k.size], Xc)
    assert_array_equal(Ua[: k.size], Uc)


# target


def test_target_is_next_g():
    s = coded()
    k = np.arange(0, N - 1)
    assert_array_equal(target(s, k), code("g", k + 1))


def test_target_last_origin_fails():
    with pytest.raises(ValueError, match="origins"):
        target(coded(), [N - 1])


def test_target_origin_zero():
    assert_array_equal(target(coded(), [0]), [code("g", 1)])


def test_target_scales_with_g():
    s = run(make(), 100)
    k = np.arange(100, 599)
    a, b = 0.037, -4.2
    scaled = {key: v.copy() for key, v in s.items()}
    scaled["g"] = a * s["g"] + b
    assert_allclose(target(scaled, k), a * target(s, k) + b, rtol=RTOL)


def test_target_is_a_copy():
    s = coded()
    before = s["g"].copy()
    y = target(s, [3, 4, 5])
    y[:] = -1.0
    assert_array_equal(s["g"], before)


# origins


def test_origin_below_first_fails():
    with pytest.raises(ValueError, match="origins"):
        state(coded(), [3], 5, 1)
    state(coded(), [4], 5, 1)


@pytest.mark.parametrize("p,q", PQ)
def test_origin_first_boundary(p, q):
    state(coded(), [first(p, q)], p, q)
    if first(p, q) > 0:
        with pytest.raises(ValueError, match="origins"):
            state(coded(), [first(p, q) - 1], p, q)


@pytest.mark.parametrize(
    "origins",
    [
        [-1],
        [10, -3],
        [10.0, 11.0],
        np.array([10.5]),
        [True, False],
        np.array([True]),
        np.array([[10, 11]]),
        [N],
    ],
    ids=[
        "negative",
        "negative-late",
        "float",
        "float-array",
        "bool",
        "bool-array",
        "2-D",
        "past-end",
    ],
)
def test_bad_origins(origins):
    with pytest.raises(ValueError, match="origins"):
        state(coded(), origins, 2, 2)


@pytest.mark.parametrize("p,q", [(1, 1), (5, 4)])
@pytest.mark.parametrize(
    "origins",
    [[], np.array([], dtype=np.intp), range(0)],
    ids=["list", "array", "range"],
)
def test_empty_origins(p, q, origins):
    X, U = state(coded(), origins, p, q)
    assert X.shape == (0, state_dim(p, q))
    assert U.shape == (0, 2)
    assert X.dtype == U.dtype == np.float64
    assert target(coded(), origins).shape == (0,)


def test_origins_range_and_int64():
    s = coded()
    ref = state(s, [10, 11, 12], 3, 3)
    for origins in (
        range(10, 13),
        np.arange(10, 13, dtype=np.int64),
        np.arange(10, 13, dtype=np.int32),
        [np.int64(10), np.int64(11), np.int64(12)],
    ):
        X, U = state(s, origins, 3, 3)
        assert_array_equal(X, ref[0])
        assert_array_equal(U, ref[1])


def test_origins_unsorted_and_repeated():
    s = coded()
    origins = [30, 7, 30, 12, 7]
    X, U = state(s, origins, 3, 2)
    for r, k in enumerate(origins):
        Xk, Uk = state(s, [k], 3, 2)
        assert_array_equal(X[r], Xk[0])
        assert_array_equal(U[r], Uk[0])
    assert_array_equal(target(s, origins), code("g", np.array(origins) + 1))


# the NaN guard, on window_series


@pytest.mark.parametrize("p,q", [(5, 3), (3, 5), (4, 4), (2, 1)])
def test_nan_guard_window_start(p, q):
    start = 100
    s = run(make(), start)
    with pytest.raises(ValueError, match="NaN"):
        state(s, [start + max(p, q) - 2], p, q)
    X, U = state(s, [start + max(p, q) - 1], p, q)
    assert np.isfinite(X).all() and np.isfinite(U).all()


def test_nan_guard_g_lags_before_start():
    # p > q: it is g that reaches before the window
    start, p, q = 100, 5, 3
    with pytest.raises(ValueError, match="x has NaN"):
        state(run(make(), start), [start + p - 2], p, q)


def test_nan_guard_middle_of_g():
    p, q, bad = 3, 2, 30
    s = coded()
    s["g"][bad] = np.nan
    for k in range(first(p, q), N):
        touches = k - p + 1 <= bad <= k
        if touches:
            with pytest.raises(ValueError, match="NaN"):
                state(s, [k], p, q)
        else:
            X, _ = state(s, [k], p, q)
            assert np.isfinite(X).all()


def test_nan_guard_reports_first_row():
    # p = 2: g[30] is g[k] at k = 30 and g[k-1] at k = 31, so rows 2 and 3
    # have NaN and the message names the first of them.
    s = coded()
    s["g"][30] = np.nan
    with pytest.raises(
        ValueError, match=r"at 2 origin\(s\), the first at row 2"
    ):
        state(s, [10, 20, 30, 31], 2, 1)


@pytest.mark.parametrize("key", ["i", "c"])
def test_nan_guard_u(key):
    s = coded()
    s[key][30] = np.nan
    with pytest.raises(ValueError, match="u has NaN"):
        state(s, [30], 1, 1)


def test_nan_guard_target():
    s = coded()
    s["g"][31] = np.nan
    with pytest.raises(ValueError, match="target"):
        target(s, [29, 30])
    target(s, [29, 31])


# isolation and layout


def test_state_layout():
    X, U = state(coded(), [30, 7, 12], 5, 4)
    for a in (X, U):
        assert a.dtype == np.float64
        assert a.flags["C_CONTIGUOUS"]


def test_state_output_is_not_a_view():
    s = coded()
    before = {k: v.copy() for k, v in s.items()}
    X, U = state(s, range(4, N), 5, 4)
    X[:] = -1.0
    U[:] = -1.0
    for k in SERIES:
        assert_array_equal(s[k], before[k])


def test_state_int_series():
    s = {key: (CODE[key] + np.arange(N)).astype(np.int64) for key in SERIES}
    X, U = state(s, range(3, N), 4, 2)
    Xf, Uf = state(coded(), range(3, N), 4, 2)
    assert X.dtype == U.dtype == np.float64
    assert_array_equal(X, Xf)
    assert_array_equal(U, Uf)
    assert target(s, [3]).dtype == np.float64


def test_state_length_mismatch():
    s = coded()
    s["cob"] = s["cob"][:-1]
    with pytest.raises(ValueError, match="cob"):
        state(s, [10], 2, 2)


# randomized, against the naive definition


@pytest.mark.parametrize("seed", range(20))
def test_state_random_against_naive(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(20, 200))
    s = {key: rng.standard_normal(n) for key in SERIES}
    p, q = int(rng.integers(1, 9)), int(rng.integers(1, 9))
    lo = first(p, q)
    origins = rng.integers(lo, n, size=int(rng.integers(1, 3 * n)))
    X, U = state(s, origins, p, q)
    Xn, Un = naive_state(s, origins, p, q)
    assert_array_equal(X, Xn)
    assert_array_equal(U, Un)
    ok = origins[origins < n - 1]
    assert_array_equal(target(s, ok), s["g"][ok + 1])


# integration with window_series


@pytest.mark.parametrize("p,q", [(3, 3), (1, 1), (6, 2)])
def test_state_iob_cob_from_window_series(p, q):
    start = 100
    s = run(make(), start)
    k = np.arange(start + first(p, q), 600)
    X, U = state(s, k, p, q)
    names = state_names(p, q)
    assert_array_equal(X[:, names.index("iob[k]")], s["iob"][k])
    assert_array_equal(X[:, names.index("cob[k]")], s["cob"][k])
    assert_array_equal(U, np.column_stack([s["i"][k], s["c"][k]]))
    assert_array_equal(X, naive_state(s, k, p, q)[0])


# real data, r00


@pytest.mark.skipif(not r00_exists(), reason="no split simulation data")
@pytest.mark.parametrize("d", D_GRID)
def test_real_data_r00_state(d):
    from glukoop.data import load_development

    p = q = 12
    lag = max(p, q) - 1
    job = r00_job()
    signals, _ = load_development(job, root=DATA)
    start = (TRAIN_DAYS - d) * STEPS_PER_DAY
    s = window_series(signals, start, r00_basal(job), TAU_I, TAU_C)
    for origins in (
        splits.train_origins(d, lag),
        splits.tune_origins(d, lag),
        splits.validation_origins(),
        splits.test_origins(),  # its history reaches into the embargo
    ):
        X, U = state(s, origins, p, q)
        assert X.shape == (len(origins), state_dim(p, q))
        assert U.shape == (len(origins), 2)
        assert np.isfinite(X).all() and np.isfinite(U).all()
        y = target(s, origins)
        assert y.shape == (len(origins),)
        assert np.isfinite(y).all()
