"""scripts/quiet_origins.py: which origins are quiet, and what is scored."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import quiet_origins as q  # noqa: E402

from glukoop import runner  # noqa: E402
from glukoop.predictors import column  # noqa: E402
from glukoop.simulate import SAMPLE_TIME  # noqa: E402
from glukoop.splits import (  # noqa: E402
    D_GRID,
    TEST_END,
    TEST_START,
)
from glukoop.splits import (
    test_origins as all_origins,
)

BASAL = 0.01
ORIGINS = np.asarray(all_origins())
K = 1000 + TEST_START


def signals():
    return {
        "carbs": np.zeros(TEST_END),
        "rescue": np.zeros(TEST_END),
        "insulin": np.full(TEST_END, BASAL * SAMPLE_TIME),
    }


@pytest.mark.parametrize("key", ["carbs", "rescue", "insulin"])
def test_only_inputs_after_the_origin_and_before_the_target_count(key):
    s = signals()
    s[key][K] += 1.0
    loud = ORIGINS[~q.quiet(s, ORIGINS, BASAL)]
    # K is one of the steps k + 1 ... k + 11.
    np.testing.assert_array_equal(loud, np.arange(K - 11, K))


def test_basal_insulin_is_quiet_and_a_small_bolus_is_not():
    s = signals()
    s["insulin"][K] += 1e-9
    assert q.quiet(s, ORIGINS, BASAL).all()
    s["insulin"][K] += 0.01
    assert not q.quiet(s, ORIGINS, BASAL).all()


def prediction_files(gain):
    """30 patients; on quiet origins the error of EDMD is gain times 10."""
    rng = np.random.default_rng(0)
    s = signals()
    s["carbs"][TEST_START + 100 :: 288] = 50
    keep = q.quiet(s, ORIGINS, BASAL)
    files, known = {}, {}
    for job in runner.jobs(replicates=[1]):
        gp = rng.uniform(80, 200, TEST_END - TEST_START)
        a = {"gp": gp, "origins": ORIGINS}
        for d in D_GRID:
            for name in q.PAIR:
                size = 10 * (gain if name == "edmd" else 1)
                error = np.where(keep, size, 500 if name == "edmd" else 1)
                error = error * (1 + job.patient_index / 1000)
                pred = np.zeros((ORIGINS.size, 24))
                at = ORIGINS - TEST_START + 12
                pred[:, column(60)] = gp[at] + error
                a[f"{name}_d{d:02d}"] = pred
        files[job] = a
        basal = runner.patients()[job.patient_index].basal
        own = {**s, "insulin": np.full(TEST_END, basal * SAMPLE_TIME)}
        known[job] = own
    return files, known, keep


def test_only_the_quiet_origins_are_scored():
    files, known, keep = prediction_files(gain=0.8)
    out = q.analysis(files, known)
    np.testing.assert_allclose(out["delta"], -0.2, atol=1e-9)
    assert out["quiet_origins"]["min"] == keep.sum() < ORIGINS.size
    n, m = keep.sum(), (~keep).sum()
    share = out["error_share"]["arx_iob_cob"][0]["median"]
    assert share == pytest.approx(100 * n / (100 * n + m))
    assert "quiet origins" in q.report(out)


def test_no_quiet_origin_is_an_error():
    files, known, _ = prediction_files(gain=1.0)
    for s in known.values():
        s["carbs"][:] = 1.0
    with pytest.raises(ValueError, match="no quiet origin"):
        q.analysis(files, known)
