"""Stage 7: the primary analysis, as functions of numbers only.

    delta = relative_difference(rmse_edmd, rmse_base)   # one d, (30,)
    results = primary(delta_by_d)                       # (30, 4) -> 4 rows
    d_clin = threshold([r.clinical for r in results], D_GRID)

No files and no models. The definitions are those of PROTOCOL.md, Stage 5,
Tier 1. NEGATIVE delta means that EDMD has the smaller error, i.e. that
EDMD is better.
"""

from dataclasses import dataclass
from functools import cache

import numpy as np
from scipy.stats import wilcoxon

from glukoop.splits import D_GRID

N_PATIENTS = 30
MARGIN = 0.05
ALPHA = 0.05  # statistical superiority, equivalence
ALPHA_CLINICAL = 0.025  # clinical superiority, one-sided
FAILED = 1e6  # delta of a failed model: the last rank (first, if negative)

BETTER_MARGIN = "better by at least 5%"
BETTER_SMALL = "better, but by less than 5%"
BETTER_UNCLEAR = "better, size of the gain unclear"
EQUIVALENT = "equivalent within 5%"
WORSE = "worse"
INCONCLUSIVE = "inconclusive"


# The effect


def relative_difference(rmse_edmd, rmse_base):
    """delta_i of every patient, for one d.

    Both have one row per patient and one column per replicate. Each RMSE
    is averaged over the replicates first, and only then is the ratio
    taken: (mean EDMD - mean base) / mean base.

    An RMSE of inf is a failed model. delta is then +(1e6 + i) if only
    EDMD fails for patient i, -(1e6 + i) if only the baseline does, and 0
    if both do.
    """
    edmd = np.asarray(rmse_edmd, dtype=np.float64)
    base = np.asarray(rmse_base, dtype=np.float64)
    if edmd.ndim != 2 or edmd.shape != base.shape or 0 in edmd.shape:
        raise ValueError(
            f"two (patients, replicates) arrays, not {edmd.shape}, "
            f"{base.shape}"
        )
    if np.isnan(edmd).any() or np.isnan(base).any():
        raise ValueError("an RMSE is NaN: a failed model has inf")
    if (edmd < 0).any() or (base <= 0).any():
        raise ValueError("an RMSE is negative, or 0 for the baseline")
    edmd, base = edmd.mean(axis=1), base.mean(axis=1)
    bad_edmd, bad_base = np.isinf(edmd), np.isinf(base)
    ok = ~(bad_edmd | bad_base)
    delta = np.zeros(edmd.size)
    delta[ok] = (edmd[ok] - base[ok]) / base[ok]
    rank = FAILED + np.arange(edmd.size)
    delta[bad_edmd & ~bad_base] = rank[bad_edmd & ~bad_base]
    delta[bad_base & ~bad_edmd] = -rank[bad_base & ~bad_edmd]
    return delta


# Estimate and interval


@cache
def _critical(n, alpha):
    """The largest k with P(T <= k) <= alpha / 2, or -1 if there is none.

    T is the signed-rank statistic of n values without ties or zeros: the
    sum of a random subset of 1 ... n. Counted exactly.
    """
    counts = [1]
    for rank in range(1, n + 1):
        shifted = [0] * rank + counts
        counts = [
            a + b for a, b in zip(counts + [0] * rank, shifted, strict=True)
        ]
    total, below, k = 2**n, 0, -1
    for value, count in enumerate(counts):
        below += count
        if below / total > alpha / 2:
            break
        k = value
    return k


def hodges_lehmann(x, alpha=0.05):
    """(estimate, low, high): the pseudomedian and its exact interval.

    The estimate is the median of the Walsh averages (x_i + x_j) / 2,
    i <= j. The limits are the (k + 1)-th smallest and largest of them,
    with k from the exact null distribution, so the interval excludes 0
    exactly when the two-sided signed-rank test rejects at alpha. They are
    infinite if n is too small for that level.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or x.size == 0 or not np.isfinite(x).all():
        raise ValueError("x must be a non-empty 1-D array of finite values")
    i, j = np.triu_indices(x.size)
    walsh = np.sort((x[i] + x[j]) / 2)
    k = _critical(x.size, alpha)
    if k < 0:
        low, high = -np.inf, np.inf
    else:
        low, high = walsh[k], walsh[walsh.size - 1 - k]
    return float(np.median(walsh)), float(low), float(high)


# Tests


def holm(p):
    """Holm-adjusted p-values, in the original order."""
    p = np.asarray(p, dtype=np.float64)
    if p.ndim != 1 or p.size == 0 or not ((p >= 0) & (p <= 1)).all():
        raise ValueError(f"p must be a 1-D array in [0, 1], not {p}")
    order = np.argsort(p, kind="stable")
    steps = p[order] * (p.size - np.arange(p.size))
    out = np.empty(p.size)
    out[order] = np.minimum(np.maximum.accumulate(steps), 1.0)
    return out


def _p(x, alternative):
    return float(wilcoxon(x, alternative=alternative, method="exact").pvalue)


def p_clinical(delta):
    """H1: the pseudomedian of delta is below -MARGIN."""
    return _p(delta + MARGIN, "less")


def p_statistical(delta):
    """H1: the pseudomedian of delta is not 0."""
    return _p(delta, "two-sided")


def p_equivalence(delta):
    """TOST. H1: the pseudomedian of delta is inside (-MARGIN, MARGIN)."""
    return max(_p(delta + MARGIN, "greater"), _p(delta - MARGIN, "less"))


# The primary analysis


@dataclass(frozen=True)
class Result:
    """One d. The p-values are Holm-adjusted; raw holds the original ones,
    in the order clinical, statistical, equivalence."""

    d: int
    estimate: float
    low: float
    high: float
    p_clinical: float
    p_statistical: float
    p_equivalence: float
    raw: tuple[float, float, float]
    clinical: bool  # better by at least the margin
    superior: bool  # better, by any amount
    inferior: bool
    equivalent: bool
    category: str


def category(clinical, superior, inferior, equivalent):
    """The label of the protocol's table (Reading the tests together)."""
    if inferior:
        return WORSE
    if clinical:
        return BETTER_MARGIN
    if superior:
        return BETTER_SMALL if equivalent else BETTER_UNCLEAR
    return EQUIVALENT if equivalent else INCONCLUSIVE


def primary(delta):
    """One Result per d; delta has 30 rows (patients) and a column per d.

    Each family of tests (clinical, statistical, equivalence) is corrected
    with Holm over the values of d, separately. The interval is not
    adjusted: it describes the size of the effect, the tests decide.
    """
    delta = np.asarray(delta, dtype=np.float64)
    if delta.shape != (N_PATIENTS, len(D_GRID)):
        raise ValueError(
            f"delta must have shape {(N_PATIENTS, len(D_GRID))}, "
            f"not {delta.shape}"
        )
    if not np.isfinite(delta).all():
        raise ValueError("delta must be finite (see relative_difference)")
    raw = np.array(
        [[p_clinical(x), p_statistical(x), p_equivalence(x)] for x in delta.T]
    )
    adjusted = np.column_stack([holm(family) for family in raw.T])
    results = []
    for j, d in enumerate(D_GRID):
        estimate, low, high = hodges_lehmann(delta[:, j])
        clin, stat, equi = (float(p) for p in adjusted[j])
        flags = {
            "clinical": clin < ALPHA_CLINICAL,
            "superior": stat < ALPHA and estimate < 0,
            "inferior": stat < ALPHA and estimate > 0,
            "equivalent": equi < ALPHA,
        }
        results.append(
            Result(
                d=d,
                estimate=estimate,
                low=low,
                high=high,
                p_clinical=clin,
                p_statistical=stat,
                p_equivalence=equi,
                raw=tuple(float(p) for p in raw[j]),
                **flags,
                category=category(**flags),
            )
        )
    return results


def threshold(holds, d_grid=D_GRID):
    """The smallest d at which holds is true, there and at every larger d.

    None if there is none. d_clin: holds = [r.clinical ...]; d_stat:
    [r.superior ...].
    """
    holds, d_grid = list(holds), list(d_grid)
    if len(holds) != len(d_grid) or not holds:
        raise ValueError(f"{len(holds)} values for {len(d_grid)} lengths d")
    if d_grid != sorted(set(d_grid)):
        raise ValueError(f"d_grid must increase, not {d_grid}")
    found = None
    for d, true in zip(reversed(d_grid), reversed(holds), strict=True):
        if not true:
            break
        found = d
    return found
