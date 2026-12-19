# GluKoop

People with type 1 diabetes dose insulin based on where their blood glucose is
heading, so artificial pancreas systems rely on personalized models that predict
glucose, usually linear ones. GluKoop compares a Koopman-based predictor (structured
EDMD) with personalized linear predictors (ARX, DMD with control) on virtual
patients from the UVA/Padova simulator (`simglucose`). It asks one question:

> How much training data does a Koopman-based predictor need to outperform
> personalized linear predictors, if it can outperform them at all?

The full study design (pre-registered decisions, statistics, phases) is in
[`PROTOCOL.md`](PROTOCOL.md). This file covers installing and running the code.

## Status

| Stage | Contents | Status |
|-------|----------|--------|
| 1 | The 30 virtual patients, source hashes, steady-state check | done |
| 2 | Simulation and scenarios | next |
| 3–7 | Data splits, predictors, tuning, evaluation, statistics | planned |
| 8 | Graphical interface | planned |

The first phase (DPP, 31 December 2027) covers the primary analysis on UVA/Padova;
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
tests/
  test_patients.py     Stage 1 tests
docs/
  simglucose_parameters.md   meaning, unit and role of every patient parameter
check_drift.py         Stage 1 check: 24-hour steady-state drift of all patients
PROTOCOL.md            study protocol (pre-registration)
requirements.txt       pinned environment
pyproject.toml         pytest and ruff settings
```

## Running

From the project root, with the environment activated:

```bash
pytest                  # all tests (about 1.5 minutes)
python check_drift.py   # source hashes and steady-state drift of the 30 patients
ruff check .            # lint
```
