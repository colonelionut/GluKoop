"""Tests for the timeline: training, validation, embargo and test steps."""

import pytest

from glukoop import splits
from glukoop.simulate import STEPS_PER_DAY as S
from glukoop.splits import (
    D_GRID,
    HORIZON,
    SCORE_HORIZON,
    embargo,
    train_origins,
    train_window,
    tune_origins,
    tune_window,
    validation,
    validation_origins,
)

# splits.test and splits.test_origins are used through the module:
# imported by name, pytest would collect them as tests.

# A reasonable maximum lag depth: 2 hours, the longest input lag q.
LAG = 24


def test_constants():
    assert D_GRID == (3, 7, 14, 21)
    assert HORIZON == 24
    assert SCORE_HORIZON == 12


def test_partition_of_the_simulation():
    days = list(train_window(21)) + list(embargo()) + list(splits.test())
    assert days == list(range(29 * S))


@pytest.mark.parametrize("d", D_GRID)
def test_window_length_and_end(d):
    window = train_window(d)
    assert len(window) == d * S
    assert window.stop == embargo().start


def test_golden_values():
    assert train_window(3).start == 5184
    assert splits.test().start == 6336
    assert splits.test().stop == 8352


def test_same_gap_to_test_for_every_d():
    gaps = {splits.test().start - train_window(d).stop for d in D_GRID}
    assert len(gaps) == 1


def test_windows_are_nested():
    for small, large in zip(D_GRID, D_GRID[1:]):
        assert set(train_window(small)) < set(train_window(large))


@pytest.mark.parametrize("d", D_GRID)
def test_tune_then_validation_rebuild_the_window(d):
    tune, val = tune_window(d), validation()
    assert len(tune) == (d - 1) * S
    assert tune.stop == val.start  # no overlap, no gap
    assert list(tune) + list(val) == list(train_window(d))


@pytest.mark.parametrize("d", D_GRID)
def test_embargo_keeps_training_away_from_test(d):
    origins = train_origins(d, LAG)
    assert min(splits.test()) - max(origins) >= S
    targets = range(origins.start + 1, origins.stop + 1)
    assert not set(targets) & set(embargo())
    assert set(targets) <= set(train_window(d))


@pytest.mark.parametrize("d", D_GRID)
def test_train_origins_skip_the_burn_in(d):
    origins = train_origins(d, LAG)
    assert min(origins) - LAG == train_window(d).start


def test_negative_lag_is_rejected():
    with pytest.raises(ValueError):
        train_origins(3, -1)


def test_test_origins():
    origins = splits.test_origins()
    assert len(origins) == 1992
    assert max(origins) + HORIZON in splits.test()
    assert max(origins) + 1 + HORIZON not in splits.test()


@pytest.mark.parametrize("d", [5, 22])
def test_unknown_d_is_rejected(d):
    with pytest.raises(ValueError):
        train_window(d)


@pytest.mark.parametrize("d", D_GRID)
def test_tune_origins_stay_before_the_validation_day(d):
    origins = tune_origins(d, LAG)
    assert min(origins) - LAG == tune_window(d).start
    targets = range(origins.start + 1, origins.stop + 1)
    assert set(targets) <= set(tune_window(d))
    assert not set(targets) & set(validation())


def test_validation_origins():
    origins = validation_origins()
    assert min(origins) == validation().start
    assert len(origins) == S - SCORE_HORIZON  # 276
    assert max(origins) + SCORE_HORIZON in validation()
    assert max(origins) + 1 + SCORE_HORIZON not in validation()
