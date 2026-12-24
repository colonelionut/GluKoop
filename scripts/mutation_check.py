"""Do the tests notice a mistake? Plants one at a time and runs them.

    python scripts/mutation_check.py      # a few minutes

Each entry of MUTATIONS replaces one piece of code by a wrong one, in a
temporary copy of the project: the repository itself is never changed. The
mistake is caught if the tests of that file fail. Exit code 1 if one is not.
"""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TESTS = {
    "glukoop/stats.py": "tests/test_stats.py",
    "glukoop/tuning.py": "tests/test_tuning.py",
    "glukoop/evaluation.py": "tests/test_evaluation.py",
    "glukoop/descriptive.py": "tests/test_descriptive.py",
    "scripts/quiet_origins.py": "tests/test_quiet_origins.py",
    "scripts/diagnostics.py": "tests/test_diagnostics.py",
}

# (file, right, wrong)
MUTATIONS = [
    (
        "glukoop/stats.py",
        "edmd.mean(axis=1), base.mean(axis=1)",
        "np.median(edmd,axis=1), np.median(base,axis=1)",
    ),  # noqa: E501
    (
        "glukoop/stats.py",
        "(edmd[ok] - base[ok]) / base[ok]",
        "(edmd[ok] - base[ok]) / edmd[ok]",
    ),  # noqa: E501
    ("glukoop/stats.py", "below / total > alpha / 2", "below / total > alpha"),  # noqa: E501
    (
        "glukoop/stats.py",
        "walsh[walsh.size - 1 - k]",
        "walsh[walsh.size - k - 2]",
    ),  # noqa: E501
    (
        "glukoop/stats.py",
        "p[order] * (p.size - np.arange(p.size))",
        "p[order] * p.size",
    ),  # noqa: E501
    (
        "glukoop/stats.py",
        '_p(delta + MARGIN, "less")',
        '_p(delta - MARGIN, "less")',
    ),  # noqa: E501
    (
        "glukoop/stats.py",
        "return max(_p(delta + MARGIN",
        "return min(_p(delta + MARGIN",
    ),  # noqa: E501
    ("glukoop/stats.py", "clin < ALPHA_CLINICAL", "clin < ALPHA"),  # noqa: E501
    ("glukoop/stats.py", "stat < ALPHA and estimate < 0", "stat < ALPHA"),  # noqa: E501
    (
        "glukoop/stats.py",
        "holm(family) for family in raw.T",
        "family for family in raw.T",
    ),  # noqa: E501
    (
        "glukoop/stats.py",
        "        if not true:\n            break\n        found = d",
        "        if true:\n            found = d",
    ),  # noqa: E501
    (
        "glukoop/stats.py",
        "delta[bad_edmd & ~bad_base] = rank",
        "delta[bad_edmd & ~bad_base] = -rank",
    ),  # noqa: E501
    ("glukoop/tuning.py", "tune_window(d), p, q", "train_window(d), p, q"),  # noqa: E501
    (
        "glukoop/tuning.py",
        "train_window(d), config.p",
        "tune_window(d), config.p",
    ),  # noqa: E501
    (
        "glukoop/tuning.py",
        'rmse(pred, series["g"]',
        'rmse(pred, series["g"] * 1.01',
    ),  # noqa: E501
    (
        "glukoop/tuning.py",
        "sorted(LAM_GRID, reverse=True)",
        "sorted(LAM_GRID)",
    ),  # noqa: E501
    (
        "glukoop/tuning.py",
        "return sorted(RANK_GRID)",
        "return sorted(RANK_GRID, reverse=True)",
    ),  # noqa: E501
    ("glukoop/tuning.py", "(sum(pair), pair[0])", "(sum(pair), -pair[0])"),  # noqa: E501
    ("glukoop/tuning.py", "np.argmin(scores)", "np.argmax(scores)"),  # noqa: E501
    (
        "glukoop/evaluation.py",
        "x[:TEST_START] for key",
        "x[:TEST_END] for key",
    ),  # noqa: E501
    ("glukoop/evaluation.py", "first = TEST_START", "first = TEST_START - 1"),  # noqa: E501
    (
        "glukoop/evaluation.py",
        "            if openings:\n",
        "            if False:\n",
    ),  # noqa: E501
    (
        "glukoop/evaluation.py",
        "            if not data.frozen():",
        "            if False:",
    ),  # noqa: E501
    (
        "glukoop/evaluation.py",
        "replicates=range(1, 6)",
        "replicates=range(0, 6)",
    ),  # noqa: E501
    (
        "glukoop/evaluation.py",
        "        check_prefix(source.training(job)",
        "        (lambda *a: None)(source.training(job)",
    ),  # noqa: E501
    ("glukoop/evaluation.py", "np.roll(order, 1)", "np.roll(order, 0)"),  # noqa: E501
    (
        "glukoop/evaluation.py",
        "            if openings != 1:",
        "            if False:",
    ),  # noqa: E501
    ("glukoop/evaluation.py", "    source.ready(resume)\n", "    pass\n"),  # noqa: E501
    (
        "glukoop/evaluation.py",
        "np.full((origins.size, HORIZON), np.nan)",
        "np.zeros((origins.size, HORIZON))",
    ),  # noqa: E501
    ("glukoop/descriptive.py", "(g >= 70)", "(g > 70)"),  # noqa: E501
    ("glukoop/descriptive.py", "(g > 180)", "(g >= 180)"),  # noqa: E501
    ("glukoop/descriptive.py", "(g > 250)", "(g >= 250)"),  # noqa: E501
    ("glukoop/descriptive.py", "(x @ x)", "(x @ x + 9e5)"),  # noqa: E501
    (
        "glukoop/descriptive.py",
        "np.asarray(pred) - np.asarray(true), band(true)",
        "np.asarray(true) - np.asarray(pred), band(true)",
    ),  # noqa: E501
    ("glukoop/descriptive.py", "band(true)\n", "band(pred)\n"),  # noqa: E501
    ("glukoop/descriptive.py", "ddof=1", "ddof=0"),  # noqa: E501
    (
        "glukoop/descriptive.py",
        '1.96 * sd,\n            "high"',
        '2.5 * sd,\n            "high"',
    ),  # noqa: E501
    ("glukoop/descriptive.py", "gp[target - ell]", "gp[target]"),  # noqa: E501
    (
        "glukoop/descriptive.py",
        "np.mean(correlations, axis=0).argmax()",
        "np.max(correlations, axis=0).argmax()",
    ),  # noqa: E501
    (
        "glukoop/descriptive.py",
        'mse["cgm"] - mse["gsc"]',
        'mse["gsc"] - mse["cgm"]',
    ),  # noqa: E501
    (
        "glukoop/descriptive.py",
        'mse["gsc"] - mse["gp"]',
        'mse["cgm"] - mse["gp"]',
    ),  # noqa: E501
    ("glukoop/descriptive.py", "diff[i, j] = a - b", "diff[i, j] = b - a"),  # noqa: E501
    ("glukoop/descriptive.py", ">= MIN_ORIGINS", ">= 0"),  # noqa: E501
    ("glukoop/descriptive.py", "X = model.A @ X", "X = X"),  # noqa: E501
    ("glukoop/descriptive.py", "[1 / 3, 2 / 3]", "[1 / 4, 3 / 4]"),  # noqa: E501
    ("scripts/quiet_origins.py", "active[k + 1 :", "active[k :"),  # noqa: E501
    ("scripts/quiet_origins.py", "active[k + 1 :", "active[k + 2 :"),  # noqa: E501
    (
        "scripts/quiet_origins.py",
        "k + SCORE_HORIZON]",
        "k + SCORE_HORIZON + 1]",
    ),  # noqa: E501
    (
        "scripts/quiet_origins.py",
        "k + SCORE_HORIZON]",
        "k + SCORE_HORIZON - 1]",
    ),  # noqa: E501
    (
        "scripts/quiet_origins.py",
        '        | (np.asarray(signals["rescue"]) > 0)\n',
        "",
    ),  # noqa: E501
    (
        "scripts/quiet_origins.py",
        '(np.asarray(signals["carbs"]) > 0)',
        '(np.asarray(signals["carbs"]) > 1e9)',
    ),  # noqa: E501
    ("scripts/quiet_origins.py", "> MAX_EXCESS", "> 1e9"),  # noqa: E501
    ("scripts/quiet_origins.py", "MAX_EXCESS = 1e-6", "MAX_EXCESS = 0"),  # noqa: E501
    ("scripts/quiet_origins.py", "compare(part,", "compare(files,"),  # noqa: E501
    (
        "scripts/quiet_origins.py",
        "arrays[name][keep]",
        "arrays[name][~keep][:keep.sum()]",
    ),  # noqa: E501
    (
        "scripts/diagnostics.py",
        "before[k + steps] == before[k + 1]",
        "before[k + steps] == before[k]",
    ),  # noqa: E501
    (
        "scripts/diagnostics.py",
        "before[k + steps] == before[k + 1]",
        "before[k + steps + 1] == before[k + 1]",
    ),  # noqa: E501
    ("scripts/diagnostics.py", "* EPS < 1", "* EPS < 1e9"),  # noqa: E501
    ("scripts/diagnostics.py", "(v if h == 1 else vf)", "vf"),  # noqa: E501
    (
        "scripts/diagnostics.py",
        "-mu[key] / sigma[key]",
        "0 * mu[key] / sigma[key]",
    ),  # noqa: E501
    ("scripts/diagnostics.py", "psi[origins[rows] + h]", "psi[origins[rows]]"),  # noqa: E501
    ("scripts/diagnostics.py", "Z[:, nx + 1 :]", "Z[:, nx : nx + 6]"),  # noqa: E501
    (
        "scripts/diagnostics.py",
        'a["origins"][rows] - TEST_START + h',
        'a["origins"][rows] - TEST_START',
    ),  # noqa: E501
    (
        "scripts/diagnostics.py",
        'if name == "still" else slice(None)',
        'if name == "all" else slice(None)',
    ),  # noqa: E501
]


def run(folder, test):
    """The exit code of pytest: 0 all passed, 1 some failed."""
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-x", test],
        cwd=folder,
        capture_output=True,
        env={**os.environ, "OMP_NUM_THREADS": "1"},
    ).returncode


def main():
    root = Path(__file__).resolve().parents[1]
    missed = 0
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "copy"
        copy.mkdir()
        for name in ("glukoop", "scripts", "tests", "docs"):
            shutil.copytree(
                root / name,
                copy / name,
                ignore=shutil.ignore_patterns("__pycache__"),
            )
        shutil.copy(root / "pyproject.toml", copy)
        for test in TESTS.values():
            if run(copy, test) != 0:
                raise SystemExit(f"{test} fails without any mistake")
        for name, right, wrong in MUTATIONS:
            path = copy / name
            code = path.read_text()
            if code.count(right) != 1:
                raise SystemExit(f"{name}: not found once: {right!r}")
            path.write_text(code.replace(right, wrong))
            caught = run(copy, TESTS[name]) == 1
            path.write_text(code)
            missed += not caught
            print("caught" if caught else "MISSED", name, repr(right)[:60])
    print(f"{len(MUTATIONS) - missed} of {len(MUTATIONS)} mistakes caught")
    return 1 if missed else 0


if __name__ == "__main__":
    sys.exit(main())
