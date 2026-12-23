"""Stage 6: the final evaluation, and its rehearsal on seed 0.

    run(source, out)                    # rehearsal or official
    run(source, out, resume=True)       # again, from the saved signals

The order protects the lockbox, which can be opened only once:

1. every model is tuned and refitted, from the training parts only;
2. the final models are written to out/models/;
3. only then are the test days opened, all jobs at once;
4. at once, the six signals of every job go to out/signals/;
5. the predictions from every test origin go to out/predictions/, one file
   per job.

A failure in 1-2, the long part, leaves the lockbox closed. A failure in 5
finds the signals on disk: the run is repeated from them, without a second
opening. The six signals are kept, not only the three of glucose, because
insulin and carbohydrates are inputs of the predictors.

The rehearsal and the official run differ only in their Source: which jobs,
where the training days come from, and how the test days are opened.
"""

import shutil
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from glukoop import data, runner
from glukoop.edmd import Edmd
from glukoop.filters import TAU_COB, TAU_IOB
from glukoop.predictor_inputs import window_series
from glukoop.predictors import Linear, Scaler, persistence, rmse
from glukoop.splits import (
    D_GRID,
    HORIZON,
    TEST_END,
    TEST_START,
    test_origins,
    train_window,
)
from glukoop.tuning import (
    MODELS,
    Config,
    configs,
    grid_scores,
    predict,
    refit,
    select,
)

PREDICTORS = ("persistence", *MODELS)
TRUTHS = ("gp", "gsc", "cgm")
ROOT = Path("data/evaluation")
REASON = "DPP primary analysis: final evaluation on replicates 1-5"
FREE_BYTES = 3 * 10**9  # about 1.2 GB are written
PERMUTATION_SEED = 0


# Where the data come from


@dataclass(frozen=True)
class Source:
    """The only difference between the rehearsal and the official run.

    ready(resume) raises if the run may not start: it is called before any
    computation. training(job) gives the signals of days 1-22; opening(jobs)
    gives {job: (signals, meta)} over the 29 days, and is called once.
    """

    mode: str
    jobs: tuple
    ready: Callable
    training: Callable
    opening: Callable


def _files_exist(jobs):
    """Both parts of every job are on disk; no file is read."""
    for part in data.PARTS:
        missing = _missing(data.DATA / part, jobs)
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} {part} files missing, e.g. {missing[0]}"
            )


def rehearsal():
    """Replicate 0, which may be read whole at any time."""
    jobs = tuple(runner.jobs(replicates=[0]))

    def ready(resume):
        _files_exist(jobs)

    def training(job):
        signals, _ = data.load_development(job)
        return {key: x[:TEST_START] for key, x in signals.items()}

    def opening(jobs):
        return {job: data.load_development(job) for job in jobs}

    return Source("rehearsal", jobs, ready, training, opening)


def official():
    """Replicates 1-5. opening opens the lockbox: once, for good."""
    jobs = tuple(runner.jobs(replicates=range(1, 6)))

    def ready(resume):
        # open_lockbox checks the first two again. Here they are checked
        # before the models are fitted, not after.
        openings = len(data._openings(data.ACCESS_LOG))
        if resume:
            # The log, and the commit of a fix, come after the freeze, so
            # a clean tree is not asked for. The lockbox stays closed.
            if openings != 1:
                raise PermissionError(f"{openings} openings logged, not 1")
        else:
            if not data.frozen():
                raise PermissionError(
                    f"not frozen: needs the tag {data.FREEZE_TAG} in the "
                    "history of HEAD and a clean tree"
                )
            if openings:
                raise PermissionError("the lockbox was already opened")
        _files_exist(jobs)

    def training(job):
        return data.load_train(job)[0]

    def opening(jobs):
        return data.open_lockbox(jobs, REASON)

    return Source("official", jobs, ready, training, opening)


# Tuning and refit of one job


@dataclass(frozen=True, eq=False)
class Case:
    """The outcome of the tuning for one d and one model.

    config and model are None if every configuration failed.
    """

    config: Config | None
    score: float
    model: Linear | None

    @property
    def failed(self):
        return self.model is None


def _series(signals, basal, d):
    start = train_window(d).start
    return window_series(signals, start, basal, TAU_IOB, TAU_COB)


def fit_cases(train, basal):
    """{(d, name): Case} for one patient and replicate.

    train holds the signals of days 1-22; day 22, the embargo, is used by
    no window. An exception is a bug and is not caught.
    """
    cases = {}
    for d in D_GRID:
        series = _series(train, basal, d)
        for name in MODELS:
            grid, scores = configs(name), grid_scores(name, series, d)
            best = select(grid, scores)
            if best is None:
                cases[d, name] = Case(None, float("inf"), None)
                continue
            model = refit(grid[best], series, d)
            if not (np.isfinite(model.A).all() and np.isfinite(model.B).all()):
                raise RuntimeError(f"d = {d}, {name}: A or B is not finite")
            cases[d, name] = Case(grid[best], float(scores[best]), model)
    return cases


# The models on disk


def _label(name, d):
    return f"{name}_d{d:02d}"


def _describe(d, name, case):
    """The JSON-able part of a case. Python writes floats exactly."""
    return {
        "d": d,
        "name": name,
        "failed": case.failed,
        "score": case.score,
        "config": None if case.failed else asdict(case.config),
    }


def save_cases(path, job, cases):
    """The final models of a job: A and B, scalers, info and choice."""
    arrays, described = {}, []
    for (d, name), case in cases.items():
        entry = _describe(d, name, case)
        if not case.failed:
            m = case.model
            arrays[f"A_{_label(name, d)}"] = m.A
            arrays[f"B_{_label(name, d)}"] = m.B
            entry["lam"], entry["rank"] = m.lam, m.rank
            entry["info"], entry["scaler"] = m.info, asdict(m.scaler)
            if isinstance(m, Edmd):
                entry["psi_scaler"] = asdict(m.psi_scaler)
        described.append(entry)
    runner.write_npz(
        path, arrays, {**runner.metadata(job), "cases": described}
    )


def _read(path, job):
    """The arrays and the metadata of a file, checked against its job."""
    signals, meta = data._read(path)
    if meta.get("job") != asdict(job):
        raise ValueError(f"{path}: file of {meta.get('job')}")
    return signals, meta


def load_cases(path, job):
    """The inverse of save_cases, bit for bit."""
    arrays, meta = _read(path, job)
    cases = {}
    for entry in meta["cases"]:
        d, name = entry["d"], entry["name"]
        if entry["failed"]:
            cases[d, name] = Case(None, entry["score"], None)
            continue
        config = Config(**entry["config"])
        A, B = (arrays[f"{M}_{_label(name, d)}"] for M in "AB")
        A.setflags(write=False)
        B.setflags(write=False)
        fields = (
            name,
            config.p,
            config.q,
            entry["lam"],
            entry["rank"],
            A,
            B,
            Scaler(**entry["scaler"]),
            entry["info"],
        )
        if name == "edmd":
            model = Edmd(*fields, Scaler(**entry["psi_scaler"]))
        else:
            model = Linear(*fields)
        cases[d, name] = Case(config, entry["score"], model)
    return cases


# Predictions of one job


def check_prefix(train, whole, basal):
    """On days 1-22 the predictors see what they saw in training."""
    for d in D_GRID:
        before, after = _series(train, basal, d), _series(whole, basal, d)
        for key, x in before.items():
            if not np.array_equal(x, after[key][: x.size], equal_nan=True):
                raise RuntimeError(f"d = {d}: {key} differs from training")


def predict_cases(whole, basal, cases):
    """The arrays of a prediction file, from the 29-day signals.

    <model>_d<dd>: (1992, 24) predictions in mg/dL, float64, for the five
    predictors; NaN for a model that failed in the tuning. A prediction
    that is not finite is kept as it is. gp, gsc, cgm: the truth on the
    test steps. origins: absolute steps. iob_d<dd>: IOB at the origins.
    """
    origins = np.asarray(test_origins())
    test = slice(TEST_START, TEST_END)
    out = {key: np.asarray(whole[key])[test] for key in TRUTHS}
    out["origins"] = origins
    for d in D_GRID:
        series = _series(whole, basal, d)
        out[f"iob_d{d:02d}"] = series["iob"][origins]
        out[_label("persistence", d)] = persistence(series, origins)
        for name in MODELS:
            case = cases[d, name]
            if case.failed:
                pred = np.full((origins.size, HORIZON), np.nan)
            else:
                pred = predict(case.model, series, origins, HORIZON)
            out[_label(name, d)] = pred
    return out


# The run


def _basal(job):
    return runner.patients()[job.patient_index].basal


def _missing(folder, jobs):
    return [job.name for job in jobs if not job.path(folder).exists()]


def _empty(folder):
    return not folder.exists() or not any(folder.iterdir())


def prepare(out, jobs, resume=False):
    """Refuse to start where something could be overwritten or lost."""
    out = Path(out)
    if resume:
        missing = _missing(out / "signals", jobs)
        if missing:
            raise FileNotFoundError(
                f"nothing to resume: {len(missing)} signal files missing"
            )
        if not _empty(out / "predictions"):
            raise FileExistsError(f"move {out / 'predictions'} away first")
        missing = _missing(out / "models", jobs)
        if missing and not _empty(out / "models"):
            raise FileNotFoundError(
                f"{len(missing)} models missing: move {out / 'models'} away "
                "to fit all of them again"
            )
    elif not _empty(out):
        raise FileExistsError(
            f"{out} is not empty: if it has all the signals, use --resume; "
            "if the test days were never opened, move it away and start again"
        )
    parent = out
    while not parent.exists():
        parent = parent.parent
    if shutil.disk_usage(parent).free < FREE_BYTES:
        raise OSError(f"less than {FREE_BYTES / 1e9:g} GB free at {parent}")


def run(source, out, resume=False, say=print):
    """The whole evaluation of source into the folder out.

    With resume, the signals come from out/signals instead of the opening,
    and the models from out/models if they are there; the predictions are
    all computed again, so that one version of the code makes them all.
    """
    out, jobs = Path(out), list(source.jobs)
    source.ready(resume)
    prepare(out, jobs, resume)
    models, signals = out / "models", out / "signals"

    if resume and not _empty(models):
        say("models: read from disk")
    else:
        for i, job in enumerate(jobs, 1):
            cases = fit_cases(source.training(job), _basal(job))
            save_cases(job.path(models), job, cases)
            say(f"models {i}/{len(jobs)}  {job.name}")
    # Read back before the opening: what is on disk is what will be used.
    cases = {job: load_cases(job.path(models), job) for job in jobs}

    if not resume:
        say(f"opening the test days of {len(jobs)} jobs ({source.mode})")
        opened = source.opening(jobs)
        for job in jobs:
            whole = {key: opened[job][0][key] for key in data.SIGNALS}
            meta = {**runner.metadata(job), "steps": [0, TEST_END]}
            runner.write_npz(job.path(signals), whole, meta)
        del opened
        say("signals: saved")

    freeze = runner.git("rev-list", "-n", "1", data.FREEZE_TAG)
    for i, job in enumerate(jobs, 1):
        whole, _ = _read(job.path(signals), job)
        check_prefix(source.training(job), whole, _basal(job))
        meta = {
            **runner.metadata(job),
            "mode": source.mode,
            "resumed": resume,
            "freeze_commit": freeze,
            "cases": [
                _describe(d, name, case)
                for (d, name), case in cases[job].items()
            ],
        }
        runner.write_npz(
            job.path(out / "predictions"),
            predict_cases(whole, _basal(job), cases[job]),
            meta,
        )
        say(f"predictions {i}/{len(jobs)}  {job.name}")


# Reading the predictions (Stage 7)


def load_predictions(out, job):
    """The arrays and the metadata of the prediction file of a job."""
    return _read(job.path(Path(out) / "predictions"), job)


def score(arrays, name, d, truth="gp", minutes=60):
    """RMSE over the test origins; inf if a prediction is not finite."""
    first = TEST_START  # the truth arrays begin at the first test step
    return rmse(
        arrays[_label(name, d)],
        arrays[truth],
        arrays["origins"] - first,
        minutes,
    )


def permuted(n, seed=PERMUTATION_SEED):
    """For each of n origins, another one: a random cycle, no fixed point."""
    if n < 2:
        raise ValueError("a permutation without fixed points needs n >= 2")
    order = np.random.default_rng(seed).permutation(n)
    source = np.empty(n, dtype=np.intp)
    source[order] = np.roll(order, 1)
    return source


def permutation_ratio(arrays, name, d):
    """RMSE with the predictions permuted among the origins, over RMSE."""
    label = _label(name, d)
    shuffled = {**arrays, label: arrays[label][permuted(len(arrays[label]))]}
    return score(shuffled, name, d) / score(arrays, name, d)
