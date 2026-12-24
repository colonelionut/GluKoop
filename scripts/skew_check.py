"""What a strongly skewed delta does to the error rates of the tests.

    PYTHONPATH=. python scripts/skew_check.py      # seconds

The signed-rank tests assume that delta is symmetric over the patients.
Here delta is a shifted exponential (skewness 2), to either side, for 30
patients, with its true pseudomedian exactly on the limit, where a claim is
wrong. Prints how often the claim is made at one d, before the Holm
correction, next to the nominal level. A symmetric normal is the reference.
"""

import sys

import numpy as np
from scipy.optimize import brentq
from scipy.stats import wilcoxon

from glukoop.stats import ALPHA, ALPHA_CLINICAL, MARGIN, N_PATIENTS

RUNS = 40_000
SD = 0.05  # that of delta
BATCH = 4_000

# Pseudomedian of the unit exponential: the median of (X + Y) / 2, where
# X + Y has the distribution function 1 - (1 + s) exp(-s).
CENTER = brentq(lambda s: 0.5 - (1 + s) * np.exp(-s), 0.1, 5) / 2


def sample(rng, shape, kind):
    """Pseudomedian 0, standard deviation SD."""
    if kind == "normal":
        return SD * rng.normal(size=shape)
    side = {"to the right": 1, "to the left": -1}[kind]
    return side * SD * (rng.exponential(size=shape) - CENTER)


def p(x, side):
    return wilcoxon(x, alternative=side, method="exact", axis=1).pvalue


def rates(kind, seed=0):
    rng = np.random.default_rng(seed)
    clinical = upper = lower = 0
    for _ in range(RUNS // BATCH):
        x = sample(rng, (BATCH, N_PATIENTS), kind)
        clinical += np.sum(p(x, "less") < ALPHA_CLINICAL)  # delta = x - MARGIN
        for sign in (1, -1):
            delta = x + sign * MARGIN
            both = np.maximum(
                p(delta + MARGIN, "greater"), p(delta - MARGIN, "less")
            )
            if sign == 1:
                upper += np.sum(both < ALPHA)
            else:
                lower += np.sum(both < ALPHA)
    return clinical / RUNS, max(upper, lower) / RUNS


def main():
    print(f"{RUNS} runs, {N_PATIENTS} patients; rate of wrong claims")
    print(f"{'delta':<16}{'better by 5%':>14}{'equivalent':>14}")
    print(f"{'nominal':<16}{ALPHA_CLINICAL:>14.1%}{ALPHA:>14.1%}")
    for kind in ("normal", "to the right", "to the left"):
        a, b = rates(kind)
        print(f"{kind:<16}{a:>14.1%}{b:>14.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
