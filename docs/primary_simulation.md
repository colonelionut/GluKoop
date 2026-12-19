# Primary simulation: what was produced

Descriptive record of the Stage 2c run. It contains simulator output only:
no predictor was fitted and no model comparison was made. Replicates 1-5
are not used for any model before `protocol-freeze`; the statistics below
describe the simulator, not the research question.

## The run

- Grid: UVA/Padova S2008, level 0, noise x1, 30 patients x 6 replicates
  (0 = development, 1-5 = official), 29 days each, seed 0 -> 180 files in
  `data/primary/` (not tracked by git).
- Code: commit `51ea194a5413adb1ac7f2b6f6efbbde6aae74ed0`, working tree
  clean (`dirty = False` in every file).
- Environment: `simglucose 0.2.11`, `numpy 2.5.5`, `scipy 1.18.1`.
- Run: `python -m glukoop.runner`, 5 workers, elapsed [fill from ~/run.log].
- Check: `PYTHONPATH=. python scripts/check_runs.py` -> 180 expected,
  0 problems, 0 unexpected files, 0 `.tmp` files, one commit.

## Checks passed (all 180 files)

- Keys `gp, gsc, cgm, insulin, carbs, rescue, meta`; 8352 steps (29 x 288)
  each; no NaN or inf.
- The `job` metadata of every file matches its name.
- 180 distinct meal sequences (one per patient and replicate).
- CGM within [39, 600]; insulin never negative; every patient's rescue
  total is a multiple of 15 g (15-15 rule).

## Distribution over the 180 files (per file: min / median / max)

| Quantity | min | median | max |
|---|---|---|---|
| Time in 70-180 mg/dL (CGM, %) | 39.4 | 87.1 | 99.8 |
| Time below 70 mg/dL (CGM, %) | 0.0 | 1.7 | 7.0 |
| Plasma glucose G_p, minimum (mg/dL) | 0.1 | 54.5 | 92.0 |
| Plasma glucose G_p, maximum (mg/dL) | 165.2 | 260.3 | 772.1 |
| CGM maximum (mg/dL) | 189.8 | 276.3 | 600.0 |
| Steps with rescue carbohydrates | 0 | 57.5 | 223 |
| Carbohydrates per day (g) | 175.8 | 194.7 | 210.3 |
| Insulin per day (U) | 15.9 | 36.8 | 72.7 |

By group (median over files; groups assumed from patient index: 0-9
adolescents, 10-19 adults, 20-29 children, [confirm in `patients.py`]):

| Group | Time 70-180 (%) | Time < 70 (%) | Rescue steps | Insulin/day (U) |
|---|---|---|---|---|
| Adolescents | 83.4 | 1.2 | 42.5 | 36.7 |
| Adults | 96.2 | 0.6 | 22.0 | 56.8 |
| Children | 78.8 | 3.9 | 132.0 | 20.8 |

## Known features of the data (reported, nothing excluded)

- **Patient 27 (probably child#008).** G_p peaks at 671-772 mg/dL in all
  six replicates, above the sensor's 600 mg/dL ceiling; CGM is clipped at
  600 (52 steps in the training days of replicate 0). Time in range is
  39-43%. In replicate 2, G_p falls to 0.1 mg/dL for 8 steps (below 20):
  the 15-15 rule acts on CGM, which is delayed and floored at 39. Both
  are properties of the data-generating setup (see Limitations in
  `PROTOCOL.md`); no patient or replicate is excluded.
- **Sensor floor.** CGM at 39 mg/dL occurs in the training days of
  replicate 0 for patients 3 and 8 (3 steps each), 22 and 25 (2 each) and
  27 (6).

## Development replicate (seed 0) only: inputs for Tier 2

Computed on replicate 0; no model involved. Method: per patient, the
insulin above its median (the basal) regressed on carbohydrates at lags
0-2; R^2 reported. A first look, not the final Tier 2 value.

- **Insulin-carbohydrate collinearity.** Median R^2 0.98; 24 of 30
  patients above 0.95, 10 above 0.99; lowest: patient 27 (0.77), then
  patients 6 and 29 (0.92). As the protocol anticipates, the separate
  effects of insulin and carbohydrates are poorly identifiable.
- **Stationarity.** The slope of the daily mean CGM over days 1-22 lies
  between -0.82 and +0.68 mg/dL per day. The test week's mean differs from
  the training days' by at most 1.04 SD of the daily means (patient 10).
- **Events in the 3 training days of d = 3** (days 19-21): 8-13 meals
  (median 11) and 0-20 rescue steps (median 4.5) per patient. Little
  excitation for the longest input lags at d = 3.

## What may affect training (observations before any model exists)

Written before any predictor was fitted; these are expectations from the
data and the protocol's design, to be checked against the results, not
findings. None changes the protocol or excludes anything.

1. **Insulin and carbohydrates are nearly collinear** (R^2 of the bolus on
   carbohydrates: median 0.98 on replicate 0). The separate input
   coefficients of ARX, ARX + IOB/COB and EDMD are poorly identifiable; a
   model may learn the wrong sign for one of them without losing
   open-loop accuracy. Ridge limits the variance, and the protocol
   already requires the condition number and numerical rank of each data
   matrix to be reported. The check of the impulse-response signs
   (physiological consistency) is deferred to SCSS, so the DPP report
   cannot say whether the learned signs are right; it should say so.
2. **Little excitation at d = 3.** The three training days hold 8-13
   meals and 0-20 rescue steps per patient (replicate 0), and tuning uses
   a model trained on 2 days. With input lags up to 24 steps the number of
   columns is large next to the number of events, so d = 3 is expected to
   favor simple configurations and to show high variance for the larger
   models (see Limitations: tuning at d = 3).
3. **Patient 27 is an outlier case.** CGM saturates at 600 mg/dL and
   G_p exceeds it in all six replicates; in replicate 2 G_p reaches
   0.1 mg/dL. Clipped CGM is nonlinear and non-Gaussian, so linear
   predictors and EDMD may behave differently here than elsewhere. The
   patient stays in the analysis (no post-hoc exclusions) and is reported
   with its own diagnostics.
4. **The population is heterogeneous.** Time in range spans 39-100% and
   rescue steps 0-223 per file; children differ from adults in insulin per
   day and hypoglycemia. This is why the effect measure is relative per
   patient (delta_i); per-group results stay descriptive.
5. **Sensor floor and ceiling.** CGM is floored at 39 mg/dL (a few steps in
   five patients, replicate 0) and clipped at 600 mg/dL (patient 27).

What is not a concern, from replicate 0: no drift between the training and
test days (daily-mean slope within -0.82 to +0.68 mg/dL per day; the test
week differs from the training days by at most 1.04 SD).

Not yet verified: that the models behave as designed (nesting, recovery of
known eigenvalues, stability of the 24-step iteration). Those are the unit
tests of Stages 4 and 6, not properties of the data.