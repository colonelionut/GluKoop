"""Tests for the final evaluation (Stage 6), its scripts and its order.

Everything runs on synthetic patients in tmp_path, with a small grid. No
test opens the real lockbox or reads anything under the real data/.
"""

import importlib.util
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from glukoop import data, evaluation, runner, tuning
from glukoop.evaluation import (
    PREDICTORS,
    Source,
    check_prefix,
    fit_cases,
    load_cases,
    load_predictions,
    permutation_ratio,
    permuted,
    predict_cases,
    run,
    save_cases,
    score,
)
from glukoop.predictors import rmse
from glukoop.runner import Job
from glukoop.splits import D_GRID, TEST_END, TEST_START
from glukoop.splits import test_origins as origins_of_the_test
from glukoop.tuning import MODELS

R1 = Job("S2008", 0, 1, patient_index=4, replicate=1, days=29, seed=0)
JOBS = (R1, replace(R1, patient_index=5))
OPEN_LOCKBOX = data.open_lockbox  # used on temporary paths only
CASES = {(d, name) for d in D_GRID for name in MODELS}


def script(name):
    path = Path(__file__).resolve().parent.parent / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


harness = script("harness_checks")
analyze = script("analyze")


def patient_signals(job):
    """A synthetic patient with the basal rate of the job's patient."""
    out = harness.synthetic("positive", job.patient_index)
    basal = evaluation._basal(job) - harness.BASAL
    out["insulin"] = out["insulin"] + basal * 5
    # three different glucose signals, as in the simulations
    rng = np.random.default_rng(job.patient_index)
    out["cgm"] = out["cgm"] + rng.normal(0, 3, TEST_END)
    out["gsc"] = np.roll(out["gp"], 2)
    return out


@pytest.fixture(scope="module")
def signals():
    return {job: patient_signals(job) for job in JOBS}


def shrink_the_grid(patch):
    patch.setattr(tuning, "P_GRID", (3, 6))
    patch.setattr(tuning, "Q_GRID", (6,))
    patch.setattr(tuning, "LAM_GRID", (1e-2, 1.0))
    patch.setattr(tuning, "RANK_GRID", (0.5, 1.0))


@pytest.fixture(autouse=True)
def small_grid(monkeypatch):
    shrink_the_grid(monkeypatch)


@pytest.fixture(autouse=True)
def lockbox_is_out_of_reach(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a test called open_lockbox")

    monkeypatch.setattr(data, "open_lockbox", refuse)


def cut(whole):
    return {key: x[:TEST_START] for key, x in whole.items()}


def source(signals, events=None, **changes):
    events = [] if events is None else events

    def opening(jobs):
        events.append("open")
        return {job: (signals[job], {}) for job in jobs}

    fields = {
        "mode": "test",
        "jobs": JOBS,
        "ready": lambda resume: None,
        "training": lambda job: cut(signals[job]),
        "opening": opening,
    }
    return Source(**{**fields, **changes})


def quiet_run(*args, **kwargs):
    run(*args, say=lambda line: None, **kwargs)


@pytest.fixture(scope="module")
def finished(signals, tmp_path_factory):
    """One complete run, shared by the tests that only read it."""
    out = tmp_path_factory.mktemp("run") / "out"
    with pytest.MonkeyPatch.context() as patch:
        shrink_the_grid(patch)
        quiet_run(source(signals), out)
    return out


# The files


def test_keys_and_shapes(finished):
    for job in JOBS:
        arrays, meta = load_predictions(finished, job)
        expected = {f"{m}_d{d:02d}" for m in PREDICTORS for d in D_GRID}
        iob = {f"iob_d{d:02d}" for d in D_GRID}
        assert set(arrays) == expected | iob | {"gp", "gsc", "cgm", "origins"}
        for key in expected:
            assert arrays[key].shape == (1992, 24)
            assert arrays[key].dtype == np.float64
            assert np.isfinite(arrays[key]).all()
        assert_array_equal(arrays["origins"], np.arange(22 * 288, 8328))
        assert meta["job"] == asdict(job) and meta["mode"] == "test"
        assert {"commit", "dirty", "freeze_commit", "versions"} <= set(meta)
        assert {(c["d"], c["name"]) for c in meta["cases"]} == CASES
        assert not any(c["failed"] for c in meta["cases"])


def test_truth_and_iob_are_those_of_the_test_days(finished, signals):
    arrays, _ = load_predictions(finished, R1)
    for key in ("gp", "gsc", "cgm"):
        assert_array_equal(arrays[key], signals[R1][key][TEST_START:])
    for d in D_GRID:
        series = evaluation._series(signals[R1], evaluation._basal(R1), d)
        k = np.asarray(origins_of_the_test())
        assert_array_equal(arrays[f"iob_d{d:02d}"], series["iob"][k])


def test_score_from_the_file_is_the_direct_one(finished, signals):
    arrays, _ = load_predictions(finished, R1)
    origins = origins_of_the_test()
    for name in PREDICTORS:
        for truth, minutes in (("gp", 60), ("cgm", 60), ("gp", 120)):
            pred = arrays[f"{name}_d07"]
            direct = rmse(pred, signals[R1][truth], origins, minutes)
            assert score(arrays, name, 7, truth, minutes) == direct
            by_hand = [
                pred[r, minutes // 5 - 1]
                - signals[R1][truth][k + minutes // 5]
                for r, k in enumerate(origins)
            ]
            assert np.isclose(np.sqrt(np.mean(np.square(by_hand))), direct)


def test_models_survive_the_disk(signals, tmp_path):
    basal = evaluation._basal(R1)
    cases = fit_cases(cut(signals[R1]), basal)
    save_cases(tmp_path / "m.npz", R1, cases)
    loaded = load_cases(tmp_path / "m.npz", R1)
    assert set(loaded) == set(cases) == CASES
    for key, case in cases.items():
        again = loaded[key]
        assert (again.config, again.score) == (case.config, case.score)
        assert type(again.model) is type(case.model)
        assert_array_equal(again.model.A, case.model.A)
        assert_array_equal(again.model.B, case.model.B)
        assert again.model.scaler == case.model.scaler
        assert again.model.info == case.model.info
        assert (again.model.lam, again.model.rank) == (
            case.model.lam,
            case.model.rank,
        )
    first = predict_cases(signals[R1], basal, cases)
    second = predict_cases(signals[R1], basal, loaded)
    for key in first:
        assert_array_equal(first[key], second[key])
    with pytest.raises(ValueError, match="file of"):
        load_cases(tmp_path / "m.npz", JOBS[1])


def test_the_final_model_is_the_refit(signals):
    # the d days, not the d - 1 of the tuning
    cases = fit_cases(cut(signals[R1]), evaluation._basal(R1))
    for (d, _), case in cases.items():
        lag = max(case.config.p, case.config.q)
        assert case.model.info["n"] == 288 * d - lag


# Nothing after day 21 reaches a model


def test_test_days_do_not_influence_the_models(signals, tmp_path):
    changed = {}
    for job in JOBS:
        rng = np.random.default_rng(1)
        changed[job] = {key: x.copy() for key, x in signals[job].items()}
        for x in changed[job].values():
            x[TEST_START:] = x[TEST_START:] + rng.uniform(1, 50)
    quiet_run(source(signals), tmp_path / "a")
    quiet_run(source(changed), tmp_path / "b")
    for job in JOBS:
        a = load_cases(job.path(tmp_path / "a" / "models"), job)
        b = load_cases(job.path(tmp_path / "b" / "models"), job)
        for key in CASES:
            assert_array_equal(a[key].model.A, b[key].model.A)
            assert_array_equal(a[key].model.B, b[key].model.B)
            assert a[key].score == b[key].score


def test_embargo_does_not_influence_the_models(signals):
    train = cut(signals[R1])
    other = {key: x.copy() for key, x in train.items()}
    for x in other.values():
        x[21 * 288 :] += 7.0
    a = fit_cases(train, evaluation._basal(R1))
    b = fit_cases(other, evaluation._basal(R1))
    for key in CASES:
        assert_array_equal(a[key].model.A, b[key].model.A)
        assert_array_equal(a[key].model.B, b[key].model.B)


def test_days_before_the_window_do_not_influence_the_models(signals):
    # with d days of records, the filters start at the first of them
    train = cut(signals[R1])
    other = {key: x.copy() for key, x in train.items()}
    for x in other.values():
        x[: 18 * 288] += 7.0
    a = fit_cases(train, evaluation._basal(R1))
    b = fit_cases(other, evaluation._basal(R1))
    for name in MODELS:
        assert_array_equal(a[3, name].model.A, b[3, name].model.A)
        assert_array_equal(a[3, name].model.B, b[3, name].model.B)
        assert not np.array_equal(a[7, name].model.A, b[7, name].model.A)


def test_a_prediction_does_not_see_the_future(signals):
    basal = evaluation._basal(R1)
    cases = fit_cases(cut(signals[R1]), basal)
    whole = signals[R1]
    before = predict_cases(whole, basal, cases)
    row = 700
    k = TEST_START + row
    other = {key: x.copy() for key, x in whole.items()}
    for key, x in other.items():
        # CGM is known up to k, the inputs of step k are announced
        x[k + 1 :] += 11.0
    after = predict_cases(other, basal, cases)
    for d, name in CASES:
        key = f"{name}_d{d:02d}"
        assert_array_equal(before[key][: row + 1], after[key][: row + 1])
        assert not np.array_equal(before[key][row + 1], after[key][row + 1])


def test_check_prefix(signals):
    train, whole = cut(signals[R1]), signals[R1]
    basal = evaluation._basal(R1)
    check_prefix(train, whole, basal)
    for key in ("cgm", "carbs"):
        wrong = {k: x.copy() for k, x in whole.items()}
        wrong[key][20 * 288] += 1e-9
        with pytest.raises(RuntimeError, match="differs from training"):
            check_prefix(train, wrong, basal)


# The order


def test_a_failure_in_the_tuning_leaves_the_lockbox_closed(
    signals, tmp_path, monkeypatch
):
    events = []
    real = evaluation.fit_cases

    def broken(train, basal):
        events.append("fit")
        if events.count("fit") == 2:
            raise RuntimeError("bug")
        return real(train, basal)

    monkeypatch.setattr(evaluation, "fit_cases", broken)
    with pytest.raises(RuntimeError, match="bug"):
        quiet_run(source(signals, events), tmp_path / "out")
    assert events == ["fit", "fit"]


def test_the_models_are_on_disk_before_the_opening(signals, tmp_path):
    out = tmp_path / "out"

    def opening(jobs):
        assert list(jobs) == list(JOBS)
        for job in jobs:
            load_cases(job.path(out / "models"), job)
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        quiet_run(source(signals, opening=opening), out)
    assert not (out / "signals").exists()


def test_resume_after_a_failure_in_the_predictions(
    signals, finished, tmp_path, monkeypatch
):
    out, events = tmp_path / "out", []
    real = evaluation.predict_cases

    def broken(*args):
        # every signal is on disk before the first prediction
        for job in JOBS:
            saved, _ = data._read(job.path(out / "signals"))
            assert set(saved) == set(data.SIGNALS)
            for key, x in saved.items():
                assert_array_equal(x, signals[job][key])
        raise RuntimeError("bug")

    monkeypatch.setattr(evaluation, "predict_cases", broken)
    with pytest.raises(RuntimeError, match="bug"):
        quiet_run(source(signals, events), out)
    assert events == ["open"]

    monkeypatch.setattr(evaluation, "predict_cases", real)
    with pytest.raises(FileExistsError):
        quiet_run(source(signals, events), out)
    quiet_run(source(signals, events), out, resume=True)
    assert events == ["open"]  # never a second time
    for job in JOBS:
        a, _ = load_predictions(finished, job)
        b, meta = load_predictions(out, job)
        assert meta["resumed"] is True
        for key in a:
            assert_array_equal(a[key], b[key])


def test_no_overwriting(signals, finished, tmp_path):
    before = {p: p.stat().st_mtime_ns for p in finished.rglob("*.npz")}
    events = []
    with pytest.raises(FileExistsError):
        quiet_run(source(signals, events), finished)
    with pytest.raises(FileExistsError):  # the predictions are there
        quiet_run(source(signals, events), finished, resume=True)
    with pytest.raises(FileNotFoundError, match="nothing to resume"):
        quiet_run(source(signals, events), tmp_path / "new", resume=True)
    assert events == []
    assert before == {p: p.stat().st_mtime_ns for p in finished.rglob("*.npz")}


def test_free_space(signals, tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "FREE_BYTES", 10**18)
    events = []
    with pytest.raises(OSError, match="GB free"):
        quiet_run(source(signals, events), tmp_path / "out")
    assert events == []


def test_ready_comes_first(signals, tmp_path):
    def ready(resume):
        raise PermissionError("not frozen")

    events = []
    with pytest.raises(PermissionError):
        quiet_run(source(signals, events, ready=ready), tmp_path / "out")
    assert events == [] and not (tmp_path / "out").exists()


def test_with_the_real_opening_on_temporary_files(
    signals, finished, tmp_path, monkeypatch
):
    lines = []
    for job in JOBS:
        raw = job.path(tmp_path / "raw")
        runner.write_npz(raw, signals[job], {"job": asdict(job)})
        digest = data.split_file(job, tmp_path / "raw", tmp_path / "data")
        lines.append(f"{digest}  lockbox/{job.name}.npz\n")
    (tmp_path / "sha256").write_text("".join(lines))
    log = tmp_path / "access.log"
    monkeypatch.setattr(data, "frozen", lambda: True)

    def opening(jobs):
        return OPEN_LOCKBOX(
            jobs,
            "test",
            root=tmp_path / "data",
            manifest=tmp_path / "sha256",
            log=log,
        )

    def training(job):
        assert log.exists() == (tmp_path / "out" / "signals").exists()
        return data.load_train(job, root=tmp_path / "data")[0]

    made = source(signals, opening=opening, training=training)
    quiet_run(made, tmp_path / "out")
    assert len(log.read_text().splitlines()) == 1
    for job in JOBS:
        a, _ = load_predictions(finished, job)
        b, _ = load_predictions(tmp_path / "out", job)
        for key in a:
            assert_array_equal(a[key], b[key])
    with pytest.raises(PermissionError, match="already opened"):
        quiet_run(made, tmp_path / "again")


# The two sources


def test_official_conditions(tmp_path, monkeypatch):
    official = evaluation.official()
    assert len(official.jobs) == 150
    assert {job.replicate for job in official.jobs} == {1, 2, 3, 4, 5}
    log = tmp_path / "access.log"
    monkeypatch.setattr(data, "ACCESS_LOG", log)
    monkeypatch.setattr(data, "DATA", tmp_path / "data")
    monkeypatch.setattr(data, "frozen", lambda: False)
    with pytest.raises(PermissionError, match="not frozen"):
        official.ready(False)
    with pytest.raises(PermissionError, match="0 openings"):
        official.ready(True)
    monkeypatch.setattr(data, "frozen", lambda: True)
    with pytest.raises(FileNotFoundError, match="150 train"):
        official.ready(False)
    for part in ("train", "lockbox"):
        (tmp_path / "data" / part).mkdir(parents=True)
        for job in official.jobs:
            job.path(tmp_path / "data" / part).touch()
    official.ready(False)
    log.write_text("{}\n")
    with pytest.raises(PermissionError, match="already opened"):
        official.ready(False)
    monkeypatch.setattr(data, "frozen", lambda: False)
    official.ready(True)  # a fix is committed after the freeze


def test_the_official_opening_is_the_lockbox(monkeypatch):
    calls = []
    monkeypatch.setattr(
        data, "open_lockbox", lambda jobs, reason: calls.append((jobs, reason))
    )
    official = evaluation.official()
    official.opening(official.jobs)
    assert calls == [(official.jobs, evaluation.REASON)]


def test_the_rehearsal_reads_replicate_0_only(signals, monkeypatch):
    rehearsal = evaluation.rehearsal()
    assert {job.replicate for job in rehearsal.jobs} == {0}
    # and its models are given days 1-22 only
    monkeypatch.setattr(
        data, "load_development", lambda job: (signals[R1], {})
    )
    for x in rehearsal.training(rehearsal.jobs[0]).values():
        assert x.size == TEST_START


def test_the_run_stops_if_the_opened_days_do_not_match(signals, tmp_path):
    changed = {
        job: {key: x.copy() for key, x in signals[job].items()} for job in JOBS
    }
    changed[JOBS[0]]["cgm"][20 * 288] += 1.0

    def training(job):
        return cut(signals[job])

    with pytest.raises(RuntimeError, match="differs from training"):
        quiet_run(source(changed, training=training), tmp_path / "out")


# Models that fail


def test_a_model_that_fails_in_the_tuning(signals, tmp_path, monkeypatch):
    real = evaluation.grid_scores

    def scores(name, series, d):
        out = real(name, series, d)
        return np.full_like(out, np.inf) if (name, d) == ("edmd", 7) else out

    monkeypatch.setattr(evaluation, "grid_scores", scores)
    quiet_run(source(signals), tmp_path / "out")
    arrays, meta = load_predictions(tmp_path / "out", R1)
    failed = {(c["d"], c["name"]) for c in meta["cases"] if c["failed"]}
    assert failed == {(7, "edmd")}
    assert np.isnan(arrays["edmd_d07"]).all()
    assert score(arrays, "edmd", 7) == np.inf
    assert np.isfinite(score(arrays, "edmd", 14))
    signals_on_disk, _ = data._read(R1.path(tmp_path / "out" / "signals"))
    analyze.check_file(arrays, meta, signals_on_disk, R1, "test")


def test_a_model_that_diverges(signals, tmp_path, monkeypatch):
    real = evaluation.predict

    def diverging(model, series, origins, H):
        out = real(model, series, origins, H)
        if model.kind == "dmdc":
            out[3, 15:] = np.inf  # finite up to 75 minutes
        return out

    monkeypatch.setattr(evaluation, "predict", diverging)
    quiet_run(source(signals), tmp_path / "out")
    arrays, meta = load_predictions(tmp_path / "out", R1)
    assert score(arrays, "dmdc", 3, minutes=120) == np.inf
    assert np.isfinite(score(arrays, "dmdc", 3, minutes=60))
    signals_on_disk, _ = data._read(R1.path(tmp_path / "out" / "signals"))
    analyze.check_file(arrays, meta, signals_on_disk, R1, "test")


# The permutation test


def test_permuted_has_no_fixed_point():
    for n in (2, 3, 10, 1992):
        source_of = permuted(n)
        assert sorted(source_of) == list(range(n))
        assert (source_of != np.arange(n)).all()
    assert_array_equal(permuted(1992), permuted(1992))
    with pytest.raises(ValueError):
        permuted(1)


def test_permutation_ratio(finished):
    arrays, _ = load_predictions(finished, R1)
    pred, k = arrays["edmd_d21"], arrays["origins"]
    truth = arrays["gp"][k - TEST_START + 12]
    rows = permuted(k.size)
    direct = np.sqrt(np.mean((pred[rows, 11] - truth) ** 2))
    ratio = permutation_ratio(arrays, "edmd", 21)
    assert np.isclose(ratio, direct / score(arrays, "edmd", 21))
    assert ratio > 1.2


# analyze.py


def test_analyze_finds_a_damaged_file(finished, signals):
    arrays, meta = load_predictions(finished, R1)
    truth = signals[R1]
    analyze.check_file(arrays, meta, truth, R1, "test")
    with pytest.raises(RuntimeError, match="mode"):
        analyze.check_file(arrays, meta, truth, R1, "official")
    for key, place in (
        ("edmd_d07", (5, 5)),
        ("persistence_d21", (5, 5)),
        ("gp", 9),
        ("origins", 0),
    ):
        broken = {k: x.copy() for k, x in arrays.items()}
        if key == "edmd_d07":
            broken[key][place] = np.nan
        else:
            broken[key][place] += 1
        with pytest.raises(RuntimeError):
            analyze.check_file(broken, meta, truth, R1, "test")


def fake_files(factor):
    """Prediction arrays for 150 jobs whose RMSE are known exactly."""
    rng = np.random.default_rng(0)
    origins = np.arange(TEST_START, TEST_START + 50)
    files = {}
    for job in runner.jobs(replicates=range(1, 6)):
        gp = rng.uniform(80, 200, 100)
        base = 20 + job.patient_index + job.replicate
        arrays = {"gp": gp, "gsc": gp, "cgm": gp, "origins": origins}
        rows = np.arange(50)[:, None] + np.arange(1, 25)
        for d in D_GRID:
            for name in PREDICTORS:
                size = base * (factor[d] if name == "edmd" else 1.0)
                arrays[f"{name}_d{d:02d}"] = gp[rows] + size
        files[job] = arrays
    return files


def test_the_direction_of_the_result():
    # EDMD with 1.10, 1.00 +, 0.90, 0.80 of the error of the baseline
    files = fake_files({3: 1.1, 7: 1.001, 14: 0.9, 21: 0.8})
    table = analyze.rmse_table(files, "arx", 3, "gp", 60)
    assert table.shape == (30, 5)
    expected = 20 + np.arange(30)[:, None] + np.arange(1, 6)
    np.testing.assert_allclose(table, expected)
    out = analyze.compare(files, *analyze.PRIMARY)
    # equal delta for all patients: exact ties, but the direction is clear
    estimates = [r["estimate"] for r in out["results"]]
    np.testing.assert_allclose(estimates, [0.1, 0.001, -0.1, -0.2])
    assert [r["category"] for r in out["results"]][0] == "worse"
    assert out["results"][3]["category"] == "better by at least 5%"
    assert (out["d_clin"], out["d_stat"]) == (14, 14)


def test_analyze_needs_every_patient():
    files = fake_files({d: 1.0 for d in D_GRID})
    files.pop(next(iter(files)))
    with pytest.raises(RuntimeError, match="missing"):
        analyze.rmse_table(files, "edmd", 3, "gp", 60)


def test_the_secondary_list_is_that_of_the_protocol():
    assert analyze.PRIMARY == ("arx_iob_cob", "gp", 60)
    assert set(analyze.SECONDARY) == {
        ("arx_iob_cob", "gp", 30),
        ("arx_iob_cob", "gp", 120),
        ("arx_iob_cob", "cgm", 60),
        ("arx_iob_cob", "gsc", 60),
        ("arx", "gp", 60),
        ("dmdc", "gp", 60),
        ("persistence", "gp", 60),
    }


def test_the_rehearsal_does_not_print_the_contrast(
    tmp_path, monkeypatch, capsys
):
    files = fake_files({3: 1.1, 7: 1.0, 14: 0.9, 21: 0.8})
    files = {job: a for job, a in files.items() if job.replicate == 1}
    metas = [{"commit": "c", "freeze_commit": None, "resumed": False}]
    metas[0]["cases"] = []
    monkeypatch.setattr(evaluation, "ROOT", tmp_path)
    monkeypatch.setattr(analyze, "load", lambda *args: (files, metas))
    (tmp_path / "rehearsal").mkdir()
    analyze.main(["--rehearsal"])
    printed = capsys.readouterr().out
    for word in ("edmd", "arx", "delta", "category", "better", "worse"):
        assert word not in printed.lower()
    saved = json.loads((tmp_path / "rehearsal/DO_NOT_OPEN.json").read_text())
    assert len(saved["secondary"]) == 7
