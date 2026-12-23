"""Tests for the primary analysis (Stage 7).

Negative delta: EDMD is better. The numbers written by hand come from the
definitions in PROTOCOL.md, not from the code.
"""

from itertools import combinations, product

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from glukoop.stats import (
    ALPHA,
    ALPHA_CLINICAL,
    MARGIN,
    _critical,
    category,
    hodges_lehmann,
    holm,
    p_clinical,
    p_equivalence,
    p_statistical,
    primary,
    relative_difference,
    threshold,
)

D = (3, 7, 14, 21)
X8 = np.array([-0.12, -0.09, -0.07, -0.03, 0.01, 0.02, -0.055, -0.04])


def test_constants():
    assert (MARGIN, ALPHA, ALPHA_CLINICAL) == (0.05, 0.05, 0.025)


# The effect


def test_sign():
    # EDMD with 90% of the error of the baseline is better: delta < 0.
    base = np.random.default_rng(0).uniform(10, 60, (30, 5))
    delta = relative_difference(0.9 * base, base)
    assert_allclose(delta, -0.1, rtol=1e-12)
    # the effect varies a little between patients, as it always does
    jitter = np.random.default_rng(1).normal(0, 0.005, (30, 4))
    for r in primary(-0.1 + jitter):
        assert r.category == "better by at least 5%"
        assert r.estimate < 0 and r.superior and not r.inferior
    for r in primary(0.1 + jitter):
        assert r.category == "worse"
        assert r.estimate > 0 and not r.superior and not r.clinical


def test_average_before_the_ratio():
    edmd, base = np.array([[10.0, 90.0]]), np.array([[20.0, 60.0]])
    # means 50 and 40; the mean of the ratios would be 0
    assert_allclose(relative_difference(edmd, base), [0.25])
    assert_allclose(np.mean((edmd - base) / base), 0.0, atol=1e-15)


def test_relative_to_the_baseline():
    assert_allclose(relative_difference([[30.0]], [[40.0]]), [-0.25])
    assert_allclose(relative_difference([[40.0]], [[30.0]]), [1 / 3])


def test_failed_models():
    inf = np.inf
    edmd = np.array([[1.0, inf], [1, 1], [inf, 1], [1, 1], [inf, inf]])
    base = np.array([[2.0, 2.0], [inf, 2], [2, inf], [2, 2], [2, 2]])
    delta = relative_difference(edmd, base)
    assert_array_equal(delta, [1e6, -1e6 - 1, 0.0, -0.5, 1e6 + 4])


def test_a_failure_of_edmd_counts_against_it():
    rng = np.random.default_rng(2)
    base = rng.uniform(20, 40, (30, 5))
    edmd = base * rng.uniform(0.86, 0.92, (30, 1))
    good = relative_difference(edmd, base)
    edmd[[3, 8], 2] = np.inf
    bad = relative_difference(edmd, base)
    assert p_clinical(bad) > p_clinical(good)
    assert hodges_lehmann(bad)[0] > hodges_lehmann(good)[0]
    base[5, 0] = np.inf
    worse_base = relative_difference(edmd, base)
    assert worse_base[5] == -1e6 - 5


@pytest.mark.parametrize(
    "edmd,base",
    [
        ([[np.nan]], [[1.0]]),
        ([[1.0]], [[np.nan]]),
        ([[1.0]], [[0.0]]),
        ([[1.0]], [[-1.0]]),
        ([[-1.0]], [[1.0]]),
        ([[1.0, 2.0]], [[1.0]]),
        ([1.0], [1.0]),
        (np.ones((0, 5)), np.ones((0, 5))),
    ],
)
def test_bad_rmse(edmd, base):
    with pytest.raises(ValueError):
        relative_difference(edmd, base)


# Holm


def test_holm_by_hand():
    assert_allclose(
        holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02], rtol=1e-12
    )
    assert_allclose(holm([0.5, 0.4, 0.9, 0.01]), [1, 1, 1, 0.04], rtol=1e-12)
    assert_allclose(holm([0.02]), [0.02])


def test_holm_against_the_step_down_procedure():
    # An adjusted p is below alpha exactly when the procedure rejects.
    rng = np.random.default_rng(3)
    for _ in range(500):
        p = rng.uniform(0, 0.1, 4) ** rng.uniform(0.5, 2)
        rejected = np.zeros(4, dtype=bool)
        for step, index in enumerate(np.argsort(p)):
            if p[index] > 0.05 / (4 - step):
                break
            rejected[index] = True
        assert_array_equal(holm(p) <= 0.05, rejected)


@pytest.mark.parametrize("p", [[], [0.1, np.nan], [-0.1], [1.1], [[0.1]]])
def test_holm_rejects(p):
    with pytest.raises(ValueError):
        holm(p)


# Estimate and interval


def test_hodges_lehmann_by_hand():
    estimate, low, high = hodges_lehmann(X8)
    assert_allclose([estimate, low, high], [-0.04875, -0.09, -0.005])
    assert p_statistical(X8) == 0.0390625


def test_critical_value():
    assert _critical(30, 0.05) == 137
    # The table of the signed-rank test, two-sided 5%.
    table = {6: 0, 7: 2, 8: 3, 9: 5, 10: 8, 15: 25, 20: 52, 25: 89}
    for n, k in table.items():
        assert _critical(n, 0.05) == k
    assert _critical(5, 0.05) == -1


@pytest.mark.parametrize("n", [6, 9, 11])
def test_critical_value_by_enumeration(n):
    sums = [
        sum(subset)
        for size in range(n + 1)
        for subset in combinations(range(1, n + 1), size)
    ]
    k = _critical(n, 0.05)
    assert np.mean(np.array(sums) <= k) <= 0.025
    assert np.mean(np.array(sums) <= k + 1) > 0.025


def test_positions_for_30_patients():
    # The 138th smallest and the 328th of the 465 Walsh averages.
    x = np.random.default_rng(4).normal(size=30)
    walsh = sorted((x[i] + x[j]) / 2 for i in range(30) for j in range(i, 30))
    assert len(walsh) == 465
    assert hodges_lehmann(x) == (walsh[232], walsh[137], walsh[327])


def test_small_sample_has_no_interval():
    assert hodges_lehmann([1.0, 2.0]) == (1.5, -np.inf, np.inf)


@pytest.mark.parametrize("x", [[], [1.0, np.nan], [np.inf], [[1.0]]])
def test_hodges_lehmann_rejects(x):
    with pytest.raises(ValueError):
        hodges_lehmann(x)


def vectors(seed, count, n=30):
    """Random delta whose tests fall on both sides of every threshold."""
    rng = np.random.default_rng(seed)
    for _ in range(count):
        center, width = rng.uniform(-0.12, 0.08), rng.uniform(0.01, 0.15)
        shape = rng.choice(["normal", "skewed", "heavy"])
        if shape == "normal":
            x = rng.normal(size=n)
        elif shape == "skewed":
            x = rng.exponential(size=n) - 0.7
        else:
            x = rng.standard_t(2, size=n)
        yield center + width * x


def test_duality():
    # Catches an interval shifted by one position: the interval and the
    # tests are the same statement.
    seen = np.zeros(4, dtype=int)
    for x in vectors(5, 4000):
        _, low, high = hodges_lehmann(x)
        clinical = p_clinical(x) <= 0.025
        different = p_statistical(x) <= 0.05
        assert (high < -0.05) == clinical
        assert (low > 0 or high < 0) == different
        seen += [clinical, not clinical, different, not different]
    assert (seen > 200).all()


# The tests


def test_p_values_by_enumeration():
    # The exact null distribution: all signs of the ranks, n = 8.
    def exact(x, side):
        ranks = np.argsort(np.argsort(np.abs(x))) + 1
        observed = ranks[x > 0].sum()
        signs = np.array(list(product([0, 1], repeat=x.size)))
        sums = signs @ np.arange(1, x.size + 1)
        less, more = np.mean(sums <= observed), np.mean(sums >= observed)
        both = min(1.0, 2 * min(less, more))
        return {"less": less, "greater": more, "two-sided": both}[side]

    x = np.array([-0.121, -0.093, -0.074, -0.03, 0.013, 0.022, -0.055, 0.031])
    assert_allclose(p_clinical(x), exact(x + 0.05, "less"))
    assert_allclose(p_statistical(x), exact(x, "two-sided"))
    greater, less = exact(x + 0.05, "greater"), exact(x - 0.05, "less")
    assert greater != less
    assert_allclose(p_equivalence(x), max(greater, less))
    assert_allclose(p_equivalence(-x), max(greater, less))


# The primary analysis


def column(center, width, seed=0):
    # centred, so that the pseudomedian is close to center
    x = np.random.default_rng(seed).normal(size=30)
    x = (x - np.median(x)) / x.std()
    return center + width * x


CASES = {
    "better by at least 5%": column(-0.12, 0.03),
    "better, but by less than 5%": column(-0.02, 0.015),
    "better, size of the gain unclear": column(-0.06, 0.06),
    "equivalent within 5%": column(0.0, 0.03),
    "worse": column(0.03, 0.02),
    "inconclusive": column(-0.01, 0.2),
}


@pytest.mark.parametrize("label", CASES)
def test_categories(label):
    # the same vector at every d, so Holm multiplies the p-values by 4
    x = CASES[label]
    results = primary(np.column_stack([x] * 4))
    assert [r.d for r in results] == list(D)
    for r in results:
        assert r.category == label
        assert_allclose(r.raw[0], p_clinical(x))
        assert_allclose(r.p_clinical, min(1, 4 * p_clinical(x)))
        assert_allclose(r.p_statistical, min(1, 4 * p_statistical(x)))
        assert_allclose(r.p_equivalence, min(1, 4 * p_equivalence(x)))
        assert (r.estimate, r.low, r.high) == hodges_lehmann(x)


def test_category_table():
    # the rows of the protocol's table; worse wins over everything
    table = {
        (True, True, False, False): "better by at least 5%",
        (False, True, False, True): "better, but by less than 5%",
        (False, True, False, False): "better, size of the gain unclear",
        (False, False, False, True): "equivalent within 5%",
        (False, False, True, True): "worse",
        (False, False, True, False): "worse",
        (False, False, False, False): "inconclusive",
    }
    for flags, label in table.items():
        assert category(*flags) == label


def test_each_family_has_its_own_correction():
    delta = np.column_stack(
        [
            column(c, w, seed)
            for seed, (c, w) in enumerate(
                [(-0.07, 0.04), (-0.065, 0.05), (-0.02, 0.05), (-0.09, 0.05)]
            )
        ]
    )
    results = primary(delta)
    for family, test in enumerate((p_clinical, p_statistical, p_equivalence)):
        raw = [test(x) for x in delta.T]
        assert_allclose([r.raw[family] for r in results], raw)
        got = [
            (r.p_clinical, r.p_statistical, r.p_equivalence)[family]
            for r in results
        ]
        assert_allclose(got, holm(raw))
        assert got != raw


def test_decisions_use_the_adjusted_p():
    # raw p-values near 0.03, adjusted near 0.12: no superiority
    x = next(v for v in vectors(6, 5000) if 0.02 < p_statistical(v) < 0.045)
    for r in primary(np.column_stack([x] * 4)):
        assert r.raw[1] < 0.05 < r.p_statistical
        assert not r.superior and not r.inferior


def test_the_clinical_level_is_0025():
    # the adjusted p falls between the two levels: not clinically superior
    x = next(v for v in vectors(8, 5000) if 0.007 < p_clinical(v) < 0.012)
    for r in primary(np.column_stack([x] * 4)):
        assert 0.025 < r.p_clinical < 0.05
        assert not r.clinical


def test_impossible_combinations():
    columns = list(vectors(7, 4000))
    count = 0
    for k in range(0, 4000, 4):
        for r in primary(np.column_stack(columns[k : k + 4])):
            assert not (r.clinical and not r.superior)
            assert not (r.clinical and r.equivalent)
            assert not (r.superior and r.inferior)
            count += r.clinical
    assert count > 100


def test_primary_rejects():
    good = np.column_stack([CASES["worse"]] * 4)
    primary(good)
    bad = good.copy()
    bad[3, 2] = np.nan
    for delta in (bad, good[:29], good[:, :3], good.T, good[:, 0]):
        with pytest.raises(ValueError):
            primary(delta)


# The thresholds


@pytest.mark.parametrize(
    "holds,expected",
    [
        ([1, 1, 1, 1], 3),
        ([0, 0, 0, 0], None),
        ([0, 1, 0, 1], 21),  # a gap at 14
        ([0, 0, 0, 1], 21),
        ([1, 1, 1, 0], None),
        ([0, 0, 1, 1], 14),
        ([1, 0, 1, 1], 14),
    ],
)
def test_threshold(holds, expected):
    assert threshold([bool(h) for h in holds], D) == expected


def test_threshold_rejects():
    for args in (([True] * 3, D), ([], []), ([True, True], (7, 3))):
        with pytest.raises(ValueError):
            threshold(*args)
