# GluKoop

**Repository:** <https://github.com/colonelionut/GluKoop>

**Author:** Ionuț-Alexandru Colonel, group 324CD (individual project, DPP)

People with type 1 diabetes dose insulin based on where their blood glucose is
heading, so artificial pancreas systems rely on personalized models that predict
glucose, usually linear ones. GluKoop compares a Koopman-based predictor (structured
EDMD) with personalized linear predictors (ARX, DMD with control) on virtual
patients from the UVA/Padova simulator (`simglucose`). It asks one question:

> How much training data does a Koopman-based predictor need to outperform
> personalized linear predictors, if it can outperform them at all?

The full study design (pre-registered decisions, statistics, phases) is in
[`PROTOCOL.md`](PROTOCOL.md), the interpretation of the results in
[`CONCLUSIONS.md`](CONCLUSIONS.md). For a short presentation of the whole project
(method, results, limits, future work, usage of AI), start with
[`OVERVIEW.md`](OVERVIEW.md). This file covers installing and running the code.

## The application

A desktop application replays the glucose forecasts of five models on 30 virtual
patients. You choose the patient, the days of training data, the horizon and the
models, then watch the forecasts next to the true glucose. Other tabs show the
parameters of the models, their eigenvalues and the results of the study.

![Forecasts of two models next to the true glucose](docs/screenshots/forecast.jpg)

![Results of the study](docs/screenshots/study_results.jpg)

**Quick start** (Linux, macOS or WSL, Python 3.12 or newer):

```bash
make install
make run
```

The files in `demo/` are enough; nothing else has to be downloaded. On Ubuntu or WSL,
Qt also needs `sudo apt install libxcb-cursor0`. The commands without `make` are in
"Installation" and "Running".

**Languages and technologies:** Python; PyQt6 and matplotlib (interface, charts); NumPy
and SciPy (models, statistics); pandas and `simglucose` (virtual patients); pytest and
ruff (tests, code style); Git and GitHub.

## Result

**Not within 21 days, in this simulator.** At 60 minutes, EDMD and the best linear
model (ARX with insulin and carbohydrates on board) are equivalent within 5%, for the
typical patient, with 3, 7, 14 and 21 days of training data. With 21 days, a typical gain
above about 1.6% is ruled out. A few patients gain more.

| Days | EDMD against ARX + IOB/COB (negative: EDMD better) | 95% interval |
|---|---|---|
| 3 | +0.3% | [-0.7; +1.3] |
| 7 | -0.3% | [-1.4; +0.5] |
| 14 | -0.6% | [-1.5; 0.0] |
| 21 | -0.6% | [-1.6; 0.0] |

Secondary: from 14 days on, EDMD is better by about 1.5% at 30 minutes, and by about 2%
at 60 minutes when no meal, rescue or bolus comes in the predicted hour; at 7 days both
are borderline. The second analysis was fixed before the test data were opened, but after
the same comparison had been seen on the development data. The study uses virtual patients
only.

## Status

| Stage | Contents | Status |
|-------|----------|--------|
| 1 | The 30 virtual patients, source hashes, steady-state check | done |
| 2 | Simulation of the primary grid: 180 files (30 patients x 6 replicates), job runner; results in [`docs/primary_simulation.md`](docs/primary_simulation.md) | done |
| 3 | Timeline of training, validation, embargo and lockbox days; causal IOB/COB filters; train/lockbox split of the simulation files, with the hashes of the lockbox; IOB/COB time constants (IOB: two stages of τ = 65.1 min each, COB: τ = 110.2 min; [`docs/time_constants.md`](docs/time_constants.md)) | done |
| 4 | Inputs and predictors: input series and state builder; persistence, ARX and ARX + IOB/COB; structured EDMD (the Koopman predictor); DMDc. | done |
| 5 | Tuning on the last training day, 36 configurations per model | done |
| 6 | Final evaluation: 150 official files, lockbox opened once on 2026-12-23 | done |
| 7 | Primary and secondary comparisons, quiet-time analysis | done |
| 7 | Descriptive analyses: calibration, Bland–Altman, time lag, error decomposition, state map, impulse signs | done |
| 8 | Graphical interface: replay of the forecasts, comparison of the models, study results | done |

The first phase (DPP, 31 December 2026) covers the primary analysis on UVA/Padova;
see "Scope and phases" in the protocol.

## Installation

Requires Python 3.12 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --no-deps -r requirements.txt
```

Two pitfalls, both from `simglucose==0.2.11`:

- **Use `--no-deps`.** A plain `pip install -r requirements.txt` fails with
  `ResolutionImpossible`: the package metadata of `simglucose` demands
  `gym==0.9.4`, which no longer installs on current Python, plus `gymnasium` and
  `pathos`, which the code paths we use do not need. `requirements.txt` pins
  everything that is needed, including `gym==0.26.2`, which `simglucose` imports.
  `gym` prints a deprecation notice on import; it is harmless.
- **Keep `setuptools` below 81.** `simglucose` imports `pkg_resources`, which was
  removed in `setuptools` 81. `requirements.txt` pins `setuptools==80.10.2`; do not
  upgrade it.

`pip check` will report the `simglucose` requirements above as broken; this is
expected.

## Project structure

```
glukoop/
  patients.py          Stage 1: load the 30 patients, source hashes, steady state
  meals.py             Stage 2: meal and noise inputs of a job
  simulate.py          Stage 2: our simulation loop (15-15 rescue rule, CGM sensor)
  runner.py            Stage 2: one job per simulation, parallel and resumable
  splits.py            Stage 3: timeline of training, validation, embargo and test days
  filters.py           Stage 3: causal IOB/COB filters, mean residence time of a response
  data.py              Stage 3: train/lockbox split of the files, loading, lockbox opening
  predictor_inputs.py  Stage 4: input series of the predictors, state x_k and target
  predictors.py        Stage 4: scalers, ridge regression, rollout, RMSE; persistence, ARX, ARX + IOB/COB
  edmd.py              Stage 4: structured EDMD, the Koopman predictor, and its diagnostics
  dmdc.py              Stage 4: DMD with control, the published baseline
  tuning.py            Stage 5: the grid, the selection rule and the refit
  evaluation.py        Stage 6: the final evaluation and its rehearsal on replicate 0
  stats.py             Stage 7: signed-rank tests, intervals, Holm, equivalence, categories
  descriptive.py       Stage 7: the descriptive analyses of the errors
tests/
  test_patients.py, test_simulate.py, test_runner.py, test_splits.py,
  test_filters.py, test_data.py, test_time_constants.py, test_predictor_inputs.py,
  test_predictors.py, test_edmd.py, test_dmdc.py, test_tuning.py,
  test_evaluation.py, test_stats.py, test_quiet_origins.py, test_descriptive.py,
  test_diagnostics.py, test_app.py
  test_second_implementation.py  the statistics and the tuning, written a second time
  koopman_data.py      synthetic data shared by test_edmd.py and test_dmdc.py (no tests)
Makefile               make install, make run, make test
app/                   Stage 8: the graphical interface (PyQt6 + matplotlib)
  store.py             reads the saved signals, models and results; no Qt
  theme.py             the looks: colors, fonts, equations
  frame.py             the title bar and the edges of the window
  charts.py            the charts
  window.py            the window, its tabs and the replay
scripts/
  pilots.py            exploratory trials, development replicate only
  make_demo.py         Stage 8: copies part of the official files to demo/
  check_runs.py        checks the 180 simulation files of the primary grid
  make_audit_figures.py  figures of the simulator audit
  split_lockbox.py     Stage 3: splits every file into training and lockbox parts
  time_constants.py    Stage 3: computes the IOB/COB time constants (Tier 2)
  sanity_4a.py         Stage 4: checks the linear predictors on the development replicate
  tune_seed0.py        Stage 5: the choices of the tuning on the development replicate
  harness_checks.py    Stage 6: null test and positive control on synthetic systems
  evaluate.py          Stage 6: the final evaluation (opened the lockbox, once)
  analyze.py           Stage 7: the primary and secondary comparisons
  quiet_origins.py     Stage 7: the comparison when no input follows
  describe.py          Stage 7: the descriptive analyses
  describe_figures.py  Stage 7: their figures
  diagnostics.py       Stage 7: diagnostics of the fitted models; why the gain fades
  mutation_check.py    plants mistakes in a copy of the code; the tests must catch them
  skew_check.py        error rates of the tests when the differences are skewed
docs/
  simglucose_parameters.md   meaning, unit and role of every patient parameter
  simglucose_audit.md        audit of the simulator, with figures
  primary_simulation.md      what the primary simulation produced, and what may affect training
  time_constants.md          the IOB/COB time constants, with the table of the 30 patients
  lockbox.sha256             SHA-256 hash of every lockbox file
  lockbox_access.log         the opening of the lockbox
  screenshots/               the interface
demo/                  all 30 patients, one or two replicates, for the interface
data/                  simulation output (not tracked by git), see "Data"
check_drift.py         Stage 1 check: 24-hour steady-state drift of all patients
OVERVIEW.md            the project in short: start here
PROTOCOL.md            study protocol (pre-registration), official results, amendments
CONCLUSIONS.md         what the results mean, and their limits
requirements.txt       pinned environment
pyproject.toml         pytest and ruff settings
```

## Data

The simulation files are not tracked by git. Their layout:

```
data/raw/primary/<name>.npz     the 29-day originals, read by split_lockbox.py only
data/primary/train/<name>.npz   days 1-22: training days and embargo
data/primary/lockbox/<name>.npz days 23-29: the test days
data/evaluation/official/       signals, models, predictions and results
```

There are 180 files, one per patient and replicate (replicate 0 is the
development replicate; 1-5 are the official ones). Training and tuning code read
the training part (`glukoop.data.load_train`); the development replicate is read
whole by `load_development`, which refuses any other replicate. The lockbox is
opened once, by the final evaluation script, only after `protocol-freeze`;
`docs/lockbox.sha256` records the hash of every lockbox file, and the opening is
logged in `docs/lockbox_access.log` (see "Lockbox and development data" in the
protocol).

The data and the fitted models of all 30 patients can be downloaded (73 MB) from
[the `data-v1` release](https://github.com/colonelionut/GluKoop/releases/download/data-v1/glukoop_data.tar.gz).
Extract the archive in the project folder: `tar xzf glukoop_data.tar.gz`. It is
optional, since the interface also works with `demo/`. The predictions are not
included; in a git clone, `scripts/evaluate.py --resume` computes them again.

SHA-256: `b5983d1f7ded8a50bcd67e7d772e81320038fb9ac952860f817d2b4b6cd87c22`

## Predictors

Each fitted predictor has the same three functions: `fit_path` (one SVD for the whole
grid of the regularization), `fit` (one value) and `predict` (all origins at
once, in mg/dL). A model is used with the `predict` of its own module.

| Predictor | Module | Regularization |
|---|---|---|
| Persistence | `glukoop/predictors.py` (`persistence`) | none, no fit |
| ARX | `glukoop/predictors.py`, `kind="arx"` | ridge, `lam` |
| ARX + IOB/COB | `glukoop/predictors.py`, `kind="arx_iob_cob"` | ridge, `lam` |
| Structured EDMD | `glukoop/edmd.py` | ridge, `lam` |
| DMDc | `glukoop/dmdc.py` | truncated SVD, `fraction` of the full rank |

For example, for one patient of the development replicate and d = 7 days:

```python
from glukoop import edmd
from glukoop.data import load_development
from glukoop.filters import TAU_COB, TAU_IOB
from glukoop.predictor_inputs import window_series
from glukoop.runner import jobs, patients
from glukoop.splits import train_window, tune_window, validation_origins

job = next(jobs(replicates=[0]))
signals, _ = load_development(job)
basal = patients()[job.patient_index].basal
series = window_series(
    signals, train_window(7).start, basal, TAU_IOB, TAU_COB
)
model = edmd.fit(series, tune_window(7), p=12, q=12, lam=1.0)
pred = edmd.predict(model, series, validation_origins())  # (276, 24), mg/dL
```

`pred[:, h - 1]` is the prediction h steps (5 h minutes) after each origin. The
values of p, q and lam are only an example: the configuration is selected in
Stage 5. The definitions are in Stage 4 of the protocol.

## Contribution

This is an individual project: the idea, the research question, the design decisions, the
official run and the review of the results are mine. I worked with AI assistants (Claude,
and Gemini in the early phase), which also wrote part of the code, most of the tests and
the interface. What was done by whom, file by file, is in "Usage of AI" in
[`OVERVIEW.md`](OVERVIEW.md).

## Difficulties and how they were solved

- **The simulator gave impossible data.** Some virtual children fell to a glucose of
  0 mg/dL and stayed there, because it has no natural defense against hypoglycemia. A
  treatment rule was added (15 g of fast carbohydrates below 70 mg/dL) before any model
  saw the data.
- **`simglucose` does not install on current Python.** It demands a version of `gym` that
  no longer installs. Every package is pinned and installed with `--no-deps`.
- **DMDc gave different results on two computers.** The cut in the SVD could fall among
  equal singular values, where rounding errors decide the model. Such a group is now kept
  whole.
- **A fair comparison.** Against a simple linear model, EDMD seemed 5-7% better. Most of
  that came from knowing the active insulin and carbohydrates, so the main comparison
  uses a linear model that knows them, too.
- **Not fooling ourselves.** The test data were locked, and the rules were fixed before
  they were opened, once.

The mistakes that could not be fixed, such as a tuning grid that was too narrow, are in
"Mistakes made during the research" in [`OVERVIEW.md`](OVERVIEW.md).

## Related exploratory work

As part of the GlucoWatch (GlucoseDAO) open-source workshop, I contributed a
Koopman-based glucose forecaster, merged as
[PR #32](https://github.com/GlucoseDAO/glucowatch/pull/32). It is an EDMD with
a 19-entry dictionary (a constant, 12 glucose lags and 6 quadratic terms). Its
operator was first fitted on 30 UVA/Padova virtual patients only; after
evaluation on real data, the maintainers refitted it on 1,356 real MetaboNet
training subjects (PR #43).

The forecaster was evaluated on real CGM data, by me on the MetaboNet v1.3 test
split (351 subjects) and by the maintainers on 165 held-out people. This work is
exploratory: it was not pre-registered, and its data, horizons (30-120 minutes)
and metrics (MARD, RMSE) differ from the primary analysis, so its numbers are
not comparable with it. Main findings:

- Against the app's previous linear trend, the simulation-fitted model was better
  for 155 / 160 / 165 of 165 people at 30 / 60 / 120 min (MARD 21.7% vs 31.5% at
  60 min).
- It trails the trained forecasters (CITRAS-FM, Kron LSTM, Timestral) by 2.2 /
  4.3 / 6.4 MARD points, even when they use glucose only, and on stable glucose
  histories it was behind last value at 60-120 minutes.
- With the same 19-entry dictionary refitted on real data, Koopman is
  practically equal to a linear AR model on one hour of glucose (RMSE 22.56 /
  37.07 / 49.68 vs 22.69 / 37.35 / 49.85 mg/dL); a richer dictionary of 400
  random features improves on the linear model by about 3%.
- Refitting the same dictionary on real data instead of simulation lowers RMSE
  by 9.4% / 5.7% / 3.1%, which is a measurable simulator-to-real gap, not a
  total failure.

On real data, then, Koopman is roughly equivalent to linear predictors. This is
consistent with the equivalence margin of the protocol (+-5%), but it is not a
test of it, and the primary analysis does not guarantee the same ordering on
real data (see "Limitations" in the protocol).

## Running

From the project root, with the environment activated:

```bash
pytest                  # all tests (a few minutes: the runner tests simulate)
python check_drift.py   # source hashes and steady-state drift of the 30 patients
ruff check .            # lint
```

The primary simulation (180 files in `data/raw/primary/`, about one hour on 5
workers) is resumable: if it is interrupted with Ctrl+C, run it again and it
continues. Do not run `pytest` while it is running.

```bash
python -m glukoop.runner                      # default: all cores but one
python -m glukoop.runner --workers 5
PYTHONPATH=. python scripts/check_runs.py     # verify the 180 files
```

The scripts import the package, so they are run from the project root with
`PYTHONPATH=.`. Both steps below were run once and need not be repeated:

```bash
PYTHONPATH=. python scripts/split_lockbox.py     # training / lockbox split, hashes
PYTHONPATH=. python scripts/time_constants.py    # writes docs/time_constants.md
```

The sanity check of the linear predictors reads only the development replicate and
takes a few seconds. It writes `data/sanity_4a.csv` (not tracked by git) and prints
a summary; its fixed setting (p = q = 12, λ = 1) is not a selection:

```bash
PYTHONPATH=. python scripts/sanity_4a.py
```

### Graphical interface

```bash
python -m app
```

Choose a patient, a replicate, the training days, the horizon and a model, then up to
two models to compare it with. "Play" replays the test days as a device would live
them. The other tabs show the parameters for 3, 7, 14 and 21 days, the learned
eigenvalues and the official results.

The interface reads `data/evaluation/official/` if it exists, and `demo/` otherwise;
another folder is given with `--root`. `--theme` chooses the look:
`blackboard` (default), `monitor` or `paper`. The window draws its own title bar; with
`--native-frame` the system draws it. The demo files (replicate 1 of all 30
patients, replicate 2 of six of them) are copied from the official ones by
`PYTHONPATH=. python scripts/make_demo.py`.

On Ubuntu or WSL2, Qt also needs `sudo apt install libxcb-cursor0`.

### Evaluation and analysis

The rehearsal runs the whole evaluation on the development replicate and can be
repeated at any time (move `data/evaluation/rehearsal` away first):

```bash
PYTHONPATH=. python scripts/tune_seed0.py
PYTHONPATH=. python scripts/harness_checks.py
PYTHONPATH=. python scripts/evaluate.py --rehearsal
PYTHONPATH=. python scripts/analyze.py --rehearsal
```

The official evaluation, `scripts/evaluate.py` without `--rehearsal`, was run once on
2026-12-23 and refuses to run again: the lockbox opens only once. The analyses read
the predictions it saved in `data/evaluation/official/` (not tracked by git), fit
nothing, and can be repeated:

```bash
PYTHONPATH=. python scripts/analyze.py
PYTHONPATH=. python scripts/quiet_origins.py
PYTHONPATH=. python scripts/describe.py
PYTHONPATH=. python scripts/describe_figures.py   # writes docs/figures/
PYTHONPATH=. python scripts/diagnostics.py
```

`pytest` also needs the project root as the working directory.
