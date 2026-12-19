"""Stage 3: the timeline of each 29-day simulation, in steps.

Every function returns a range of step indices, upper end excluded.
"""

from glukoop.simulate import SAMPLE_TIME, STEPS_PER_DAY

TRAIN_DAYS = 21  # days 1-21: the training window is the last d of them
EMBARGO_DAYS = 1  # day 22: no training target may fall here
TEST_DAYS = 7  # days 23-29: the lockbox
D_GRID = (3, 7, 14, 21)  # training lengths d, in days
HORIZON = 120 // SAMPLE_TIME  # steps: the 2-hour prediction horizon
SCORE_HORIZON = 60 // SAMPLE_TIME  # steps: tuning is scored at 60 minutes

TRAIN_END = TRAIN_DAYS * STEPS_PER_DAY
TEST_START = TRAIN_END + EMBARGO_DAYS * STEPS_PER_DAY
TEST_END = TEST_START + TEST_DAYS * STEPS_PER_DAY


def train_window(d):
    """The d training days immediately before the embargo."""
    if d not in D_GRID:
        raise ValueError(f"d must be one of {D_GRID}, not {d}")
    return range(TRAIN_END - d * STEPS_PER_DAY, TRAIN_END)


def validation():
    """The last training day: hyperparameters are chosen here."""
    return range(TRAIN_END - STEPS_PER_DAY, TRAIN_END)


def tune_window(d):
    """The first d - 1 days of the window: the tuning models learn here."""
    return range(train_window(d).start, validation().start)


def embargo():
    """The day between training and test."""
    return range(TRAIN_END, TEST_START)


def test():
    """The test days (lockbox)."""
    return range(TEST_START, TEST_END)


def test_origins():
    """Origins whose whole horizon lies inside the test days."""
    return range(TEST_START, TEST_END - HORIZON)


def fit_origins(window, lag):
    """Steps k of window whose target k + 1 is still in it, after burn-in.

    lag is the maximum lag depth: the first lag samples, whose lags would
    reach before the window, are dropped. The device has only the window.
    """
    if lag < 0:
        raise ValueError(f"lag must be >= 0, not {lag}")
    return range(window.start + lag, window.stop - 1)


def train_origins(d, lag):
    """Training steps of the final model, refitted on all d days."""
    return fit_origins(train_window(d), lag)


def tune_origins(d, lag):
    """Training steps of the tuning models: targets before validation."""
    return fit_origins(tune_window(d), lag)


def validation_origins():
    """Origins of the validation day whose 60-minute target is in it.

    Their history may reach into the days before, as on a device.
    """
    day = validation()
    return range(day.start, day.stop - SCORE_HORIZON)
