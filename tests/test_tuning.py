"""Tests for the hyperparameter tuning (Stage 5).

The windows are written as numbers of steps (288 per day; the validation
day is day 21, steps 20 * 288 to 21 * 288), not with the functions of
splits, so that a wrong window in tuning.py does not hide itself.
"""

from collections import Counter

import numpy as np
import pytest
from koopman_data import make_bilinear, r00_exists, r00_series
from numpy.testing import assert_allclose, assert_array_equal

from glukoop import dmdc, edmd, predictors, tuning
from glukoop.tuning import (
    MODELS,
    Config,
    configs,
    fit_path,
    grid_scores,
    predict,
    refit,
    select,
)

DAY = 288
PAIRS = [
    (3, 6),
    (6, 6),
    (3, 12),
    (6, 12),
    (12, 6),
    (12, 12),
    (3, 24),
    (6, 24),
    (12, 24),
]


@pytest.fixture(scope="module")
def series():
    return make_bilinear(seed=1, n=21 * DAY, noise=3.0)


def direct_fit(name, series, window, p, q, reg):
    """The model from its own module, without tuning.py."""
    if name == "edmd":
        return edmd.fit(series, window, p, q, reg)
    if name == "dmdc":
        return dmdc.fit(series, window, p, q, reg)
    return predictors.fit(series, window, p, q, reg, name)


def direct_predict(name, model, series, origins):
    module = {"edmd": edmd, "dmdc": dmdc}.get(name, predictors)
    return module.predict(model, series, origins, 24)


# The grid


@pytest.mark.parametrize("name", MODELS)
def test_equal_budget(name):
    grid = configs(name)
    assert len(grid) == len(set(grid)) == 36
    assert all(config.model == name for config in grid)


def test_models():
    assert MODELS == ("arx", "arx_iob_cob", "edmd", "dmdc")


@pytest.mark.parametrize("name", MODELS)
def test_order_is_from_simple_to_complex(name):
    # Opposite senses: a large lam is simple, a large rank is complex.
    regs = [0.25, 0.5, 0.75, 1.0] if name == "dmdc" else [100, 1, 1e-2, 1e-4]
    expected = [Config(name, p, q, reg) for p, q in PAIRS for reg in regs]
    assert configs(name) == expected


# Scores


@pytest.mark.parametrize("d", [3, 7])
@pytest.mark.parametrize("name", MODELS)
def test_scores_against_a_direct_computation(series, name, d):
    scores, grid = grid_scores(name, series, d), configs(name)
    assert scores.shape == (36,) and np.isfinite(scores).all()
    window = range((21 - d) * DAY, 20 * DAY)
    origins = np.arange(20 * DAY, 21 * DAY - 12)
    assert origins.size == 276
    # both ends of the grid, and every regularization somewhere
    for index in (0, 5, 10, 19, 21, 30, 35):
        c = grid[index]
        model = direct_fit(name, series, window, c.p, c.q, c.reg)
        assert model.info["n"] == DAY * (d - 1) - max(c.p, c.q)
        pred = direct_predict(name, model, series, origins)
        error = pred[:, 11] - series["g"][origins + 12]  # 60 minutes
        assert_allclose(scores[index], np.sqrt(np.mean(error**2)), rtol=1e-12)


@pytest.mark.parametrize("name", MODELS)
def test_scores_leak(series, name):
    # Bit for bit: neither the steps before the window nor those after
    # day 21 are read. NaN would reach the scores, or raise.
    d = 3
    start = (21 - d) * DAY
    dirty = {}
    for key, x in series.items():
        x = np.r_[x, np.full(DAY, np.nan)]
        x[:start] = np.nan
        dirty[key] = x
    assert_array_equal(
        grid_scores(name, dirty, d), grid_scores(name, series, d)
    )


def test_failed_model(series, monkeypatch):
    def unstable(model, series, origins, H):
        return np.full((len(origins), H), np.inf)

    monkeypatch.setattr(predictors, "predict", unstable)
    scores = grid_scores("arx", series, 3)
    assert_array_equal(scores, np.full(36, np.inf))
    assert select(configs("arx"), scores) is None


@pytest.mark.parametrize("error", [ValueError, np.linalg.LinAlgError])
def test_an_exception_is_not_a_score(series, monkeypatch, error):
    def broken(*args):
        raise error("a bug")

    monkeypatch.setattr(edmd, "fit_path", broken)
    with pytest.raises(error, match="a bug"):
        grid_scores("edmd", series, 3)


# Selection: numbers only


def pick(scores):
    return select([Config("arx", 3, 6, 1.0)] * len(scores), scores)


def test_select():
    inf = np.inf
    assert pick([3.0, 1.0, 2.0]) == 1
    assert pick([2.0] * 36) == 0
    assert pick([3.0, 1.0, 2.0, 1.0]) == 1  # the first of two equal minima
    assert pick([inf, inf, 9.0, inf]) == 2
    assert pick([inf, 1e300]) == 1
    assert isinstance(pick([1.0, 2.0]), int)


def test_select_has_no_tolerance():
    assert pick([1.0, np.nextafter(1.0, 0.0)]) == 1


def test_select_failed_model():
    assert pick([np.inf] * 36) is None


@pytest.mark.parametrize("bad", [np.nan, -1.0, -np.inf])
def test_select_impossible_scores(bad):
    for scores in ([bad, 1.0], [1.0, bad], [np.inf, bad]):
        with pytest.raises(ValueError, match="NaN or negative"):
            pick(scores)


def test_select_lengths():
    grid = configs("arx")
    for args in ((grid, [1.0] * 35), ([], []), (grid, [[1.0]] * 36)):
        with pytest.raises(ValueError, match="scores of shape"):
            select(*args)


# The final model


@pytest.mark.parametrize("d", [3, 21])
@pytest.mark.parametrize("name", MODELS)
def test_refit_uses_all_days(series, name, d):
    for p, q, reg in ((3, 24, 1.0), (12, 6, 0.25 if name == "dmdc" else 1e-4)):
        model = refit(Config(name, p, q, reg), series, d)
        window = range((21 - d) * DAY, 21 * DAY)
        direct = direct_fit(name, series, window, p, q, reg)
        assert_array_equal(model.A, direct.A)
        assert_array_equal(model.B, direct.B)
        assert model.scaler == direct.scaler
        assert (model.kind, model.p, model.q) == (name, p, q)
        assert model.info["n"] == DAY * d - max(p, q)


# The common interface


@pytest.mark.parametrize("name", MODELS)
def test_interface(series, name):
    window, regs = range(18 * DAY, 20 * DAY), [1.0, 0.25]
    origins = np.arange(20 * DAY, 20 * DAY + 5)
    models = fit_path(name, series, window, 3, 6, regs)
    assert len(models) == 2
    for model, reg in zip(models, regs, strict=True):
        direct = direct_fit(name, series, window, 3, 6, reg)
        assert model.kind == name
        assert_array_equal(model.A, direct.A)
        assert_array_equal(
            predict(model, series, origins, 24),
            direct_predict(name, direct, series, origins),
        )


@pytest.mark.parametrize("name", ["persistence", "ARX", "", None])
def test_unknown_model(series, name):
    with pytest.raises(ValueError, match="model must be one of"):
        configs(name)
    with pytest.raises(ValueError, match="model must be one of"):
        fit_path(name, series, range(18 * DAY, 20 * DAY), 3, 6, [1.0])
    with pytest.raises(ValueError, match="model must be one of"):
        grid_scores(name, series, 3)

    class Other:
        kind = name

    with pytest.raises(ValueError, match="model must be one of"):
        predict(Other(), series, [6000], 12)


def test_one_svd_per_pair(series, monkeypatch):
    calls = Counter()
    original = edmd.fit_path

    def counted(series, window, p, q, regs):
        calls[p, q] += 1
        return original(series, window, p, q, regs)

    monkeypatch.setattr(tuning.edmd, "fit_path", counted)
    grid_scores("edmd", series, 3)
    assert calls == Counter(PAIRS)


# Replicate 0


@pytest.mark.skipif(not r00_exists(), reason="no split simulation data")
@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("d", [3, 21])
def test_real_data_r00(name, d):
    real = r00_series(d)
    scores, grid = grid_scores(name, real, d), configs(name)
    assert np.isfinite(scores).all()
    model = refit(grid[select(grid, scores)], real, d)
    assert np.isfinite(model.A).all() and np.isfinite(model.B).all()
