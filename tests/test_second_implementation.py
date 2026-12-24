"""The statistics and the tuning, written a second time.

Independent of glukoop/stats.py and glukoop/tuning.py: the p-values come
from SciPy, the interval from its definition, and the grid search from
separate fits. A mistake would have to be made twice to pass.
"""

import numpy as np
import pytest
from scipy.stats import wilcoxon

from glukoop import data, dmdc, edmd, predictors, runner, splits, stats, tuning
from glukoop.filters import TAU_COB, TAU_IOB
from glukoop.predictor_inputs import window_series


def holm(p):
    p, out, running = np.asarray(p), np.empty(len(p)), 0.0
    for i, j in enumerate(np.argsort(p, kind="stable")):
        running = max(running, (len(p) - i) * p[j])
        out[j] = min(1.0, running)
    return out


def interval(x):
    """Walsh averages between the exact 2.5% limits of the null."""
    n = len(x)
    ways = np.zeros(n * (n + 1) // 2 + 1)
    ways[0] = 1
    for r in range(1, n + 1):
        ways[r:] = ways[r:] + ways[:-r].copy()
    k = int(np.sum(np.cumsum(ways) / 2.0**n <= 0.025)) - 1
    i, j = np.triu_indices(n)
    w = np.sort((x[i] + x[j]) / 2)
    return np.median(w), w[k], w[len(w) - 1 - k]


def second(delta):
    def p(x, side):
        return wilcoxon(x, alternative=side, method="exact").pvalue

    columns = delta.T
    clinical = holm([p(x + 0.05, "less") for x in columns])
    statistical = holm([p(x, "two-sided") for x in columns])
    equivalence = holm(
        [max(p(x + 0.05, "greater"), p(x - 0.05, "less")) for x in columns]
    )
    return clinical, statistical, equivalence


@pytest.mark.parametrize("seed", range(40))
def test_statistics(seed):
    rng = np.random.default_rng(seed)
    center = rng.uniform(-0.12, 0.08, 4)
    delta = center + rng.uniform(0.01, 0.08) * rng.gumbel(size=(30, 4))
    clinical, statistical, equivalence = second(delta)
    for i, r in enumerate(stats.primary(delta)):
        assert r.p_clinical == pytest.approx(clinical[i], rel=1e-12)
        assert r.p_statistical == pytest.approx(statistical[i], rel=1e-12)
        assert r.p_equivalence == pytest.approx(equivalence[i], rel=1e-12)
        estimate, low, high = interval(delta[:, i])
        assert r.estimate == pytest.approx(estimate, abs=1e-15)
        assert (r.low, r.high) == pytest.approx((low, high), abs=1e-15)
        assert r.clinical == (clinical[i] < 0.025)
        assert r.superior == (statistical[i] < 0.05 and estimate < 0)


def best(name, series, d):
    """(p, q, reg) and score of the best configuration, by brute force."""
    module = {"edmd": edmd, "dmdc": dmdc}.get(name, predictors)
    extra = () if name in ("edmd", "dmdc") else (name,)
    regs = (0.25, 0.5, 0.75, 1.0) if name == "dmdc" else (100, 1, 0.01, 1e-4)
    k = np.asarray(splits.validation_origins())
    found = []
    for p in (3, 6, 12):
        for q in (6, 12, 24):
            for i, reg in enumerate(regs):
                window = splits.tune_window(d)
                m = module.fit(series, window, p, q, reg, *extra)
                e = module.predict(m, series, k, 12)[:, 11]
                e = e - series["g"][k + 12]
                found.append(
                    (np.sqrt(np.mean(e**2)), p + q, p, i, (p, q, reg))
                )
    return min(found)


FIRST = next(runner.jobs(replicates=[0]))
HERE = all(FIRST.path(data.DATA / part).exists() for part in data.PARTS)


@pytest.mark.skipif(not HERE, reason="no split simulation data")
@pytest.mark.parametrize("name", tuning.MODELS)
def test_tuning(name):
    signals, _ = data.load_development(FIRST)
    basal = runner.patients()[FIRST.patient_index].basal
    series = window_series(
        signals, splits.train_window(7).start, basal, TAU_IOB, TAU_COB
    )
    grid = tuning.configs(name)
    scores = tuning.grid_scores(name, series, 7)
    i = tuning.select(grid, scores)
    score, *_, choice = best(name, series, 7)
    assert (grid[i].p, grid[i].q, grid[i].reg) == choice
    assert scores[i] == pytest.approx(score, rel=1e-9)
