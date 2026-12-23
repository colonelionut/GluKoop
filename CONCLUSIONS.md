# Conclusions so far

State on 2026-12-23, before `protocol-freeze`. The definitions are in
[`PROTOCOL.md`](PROTOCOL.md); this file only collects results. If the two
disagree, the protocol is right.

## In short

- **The research question has no answer yet.** Nobody knows whether, or from how
  many days, structured EDMD beats ARX + IOB/COB. The lockbox is closed, no model
  has read replicates 1–5. The contrast on seed 0 was opened once, by the assistant
  that reviewed the code (see the amendments in the protocol).
- **The pipeline is ready.** It runs end to end on seed 0, an independent analysis
  gives the same results. On synthetic patients it reports no gain where there is
  none, and finds one where it exists and meals do not hide it.
- **One finding affects how the result must be read.** At 60 minutes, much of the
  error comes from meals that start after the prediction is made. No model knows
  them, and they can hide a real advantage of EDMD (section 4).
- **The last three decisions** before the freeze are taken (section 7).

## 1. The data (Stages 1–3)

180 simulations: 30 virtual patients (UVA/Padova S2008) × 6 replicates × 29 days.
Details: [`docs/primary_simulation.md`](docs/primary_simulation.md),
[`docs/simglucose_audit.md`](docs/simglucose_audit.md),
[`docs/time_constants.md`](docs/time_constants.md).

| Quantity | Result |
|---|---|
| Files with problems | 0 of 180 |
| Time in 70–180 mg/dL, per file (min / median / max) | 39.4 / 87.1 / 99.8% |
| Time below 70 mg/dL, per file (min / median / max) | 0.0 / 1.7 / 7.0% |
| τ of IOB (each of two stages) and of COB | 65.1 and 110.2 min |

- **Without hypoglycemia treatment the simulator is not usable.** Glucose reached
  0 mg/dL in child#008. The 15-15 rule fixes this: over the same 3 days, the lowest
  value of any patient is 40.9 mg/dL. In the full 29-day runs there is still one
  excursion, child#008 in replicate 2, down to 0.1 mg/dL for 8 steps.
- **child#008 is extreme:** plasma glucose peaks at 671–772 mg/dL, above the
  sensor's ceiling of 600. It is kept in the analysis.
- **IOB needs two stages.** One filter explains a mean 50% of the variance of the
  insulin action, two in cascade 94%.
- **Insulin and carbohydrates are almost collinear.** The correlation between a meal
  and the insulin one step later has a median of 0.97 (range 0.82–1.00). It is exact
  for adolescent#006 and adult#007 at d = 3. Predictions are not harmed, but the
  separate effects of insulin and carbohydrates are poorly identified.

## 2. The models and the tuning on seed 0 (Stages 4–5)

- **The linear models make sense.** With one fixed setting, not a selection
  (p = q = 12, λ = 1), ARX and ARX + IOB/COB both beat persistence at 60 minutes
  against CGM in 29 of 30 patients, at every d.
- **Numerically stable.** No prediction was non-finite. ρ_M exceeds 1 in 31 of
  4320 EDMD fits, all with λ ≤ 10⁻².
- **Tuning: 480 cases, no failures.** How often each value was chosen, out of 120
  per model:

| Model | p = 3 / 6 / 12 | q = 6 / 12 / 24 | Regularization, weakest to strongest |
|---|---|---|---|
| ARX | 37 / 21 / 62 | 5 / 28 / 87 | λ = 10⁻⁴: 63, 10⁻²: 47, 1: 10, 10²: 0 |
| ARX + IOB/COB | 51 / 15 / 54 | 17 / 19 / 84 | λ = 10⁻⁴: 59, 10⁻²: 51, 1: 10, 10²: 0 |
| EDMD | 49 / 20 / 51 | 19 / 16 / 85 | λ = 10⁻⁴: 59, 10⁻²: 52, 1: 9, 10²: 0 |
| DMDc | 42 / 31 / 47 | 24 / 27 / 69 | rank 100%: 71, 75%: 24, 50%: 21, 25%: 4 |

Two edges of the grid are chosen often: q = 24 in 58–73% of the cases and
λ = 10⁻⁴ in 49–53%. The best values may lie outside the grid. This holds about
equally for EDMD and ARX + IOB/COB, so it does not obviously favor either one.

## 3. Checks of the pipeline (Stages 6–7)

| Check | Result |
|---|---|
| Test suite, `ruff` | 891 passed, clean |
| Errors planted in the Stage 6–7 code | 42 of 42 caught (38 at first; tests were added for the other 4) |
| Statistics rewritten independently: 8 comparisons × 4 d | same categories; δ, p and intervals differ by less than 10⁻¹⁵ |
| Rehearsal on seed 0 | 30 files, 1992 origins each, no failed model, 33 s |
| Second rehearsal | identical bit for bit |
| Choices compared with the separate tuning script | 480 of 480 identical |
| Permutation test on seed 0 | pass: RMSE × 1.34 at least, × 2.06 median |
| Null test and positive control | pass; the first version of the positive control failed (section 4) |

The official run has five times the files, so it should take about 3 minutes.

**False positives of the tests.** Simulated with 1500 studies per row, 30 patients,
four values of d. Each number is the chance of at least one wrong claim:

| Distribution of δ | EDMD "superior" | EDMD "worse" | "Better by at least 5%" (limit 2.5%) | "Equivalent" (limit 5%) |
|---|---|---|---|---|
| Symmetric | 2.2% | 2.3% | 2.2% | 3.6% |
| Strongly skewed | 3.6% | 1.5% | **3.6%** | **6.3%** |

The first two columns share one limit of 5%. The signed-rank test assumes that δ is
symmetric; if it is strongly skewed across patients, the error rates go slightly
above their limits. The simulation error is about 0.4–0.6 percentage points.

## 4. The main finding: future meals can hide a gain

Two synthetic systems with 30 patients each, through the code of the real
evaluation. One is linear, so EDMD has nothing to gain. In the other, insulin acts
in proportion to glucose, which is the nonlinearity EDMD is built for. **These are
synthetic data, not a result about the virtual patients of the study.**

"Quiet" origins are those with no meal and no bolus in the scored hour, apart from
the input known at the origin. δ at 60 minutes, negative when EDMD is better:

| d | Linear, all | Linear, quiet | Nonlinear, all | Nonlinear, quiet |
|---|---|---|---|---|
| 3 | +0.006 [+0.001; +0.011] | +0.038 [+0.020; +0.057] | +0.014 [+0.007; +0.021] | −0.012 [−0.038; +0.011] |
| 7 | +0.006 [+0.003; +0.009] | +0.013 [+0.006; +0.021] | +0.017 [+0.011; +0.021] | **−0.031 [−0.055; −0.008]** |
| 14 | +0.004 [+0.003; +0.006] | +0.004 [−0.003; +0.011] | +0.016 [+0.012; +0.020] | **−0.024 [−0.042; −0.008]** |
| 21 | +0.003 [+0.001; +0.004] | −0.000 [−0.006; +0.005] | +0.013 [+0.010; +0.017] | **−0.033 [−0.048; −0.018]** |

1. **The positive control failed at first.** It asked EDMD to win over all origins,
   and EDMD was 1.3% worse at d = 21.
2. **That criterion could not be met.** On 12 of these patients, even the true
   equations with the true parameters were 2.5% worse than ARX + IOB/COB over all
   origins, because they too assume no future meals. Over the quiet origins they
   were 6.5% better, and EDMD 1.9% better.
3. **The control now uses the quiet origins,** and passes. It was redefined with
   these numbers known. It shows that the pipeline can detect a gain; it is not
   independent evidence for EDMD. The failure is recorded in the amendments.

**How large is this effect in the study's own data?** Seed 0, ARX + IOB/COB only,
d = 21, 60 minutes, against G_p; here rescue carbohydrates also count as an input:

| Over the 30 patients | Median | Range |
|---|---|---|
| Share of origins that are quiet | 80% | 69–86% |
| Share of the squared error on quiet origins | 38% | 13–74% |
| RMSE, all origins (mg/dL) | 22.7 | 10.2–82.7 |
| RMSE, quiet origins | 15.4 | 8.4–47.2 |
| RMSE, the other origins | 36.1 | 12.6–141.3 |

If EDMD gained only on quiet origins, its RMSE there would have to fall by a median
of **14%** (7–50% across patients) to reach the 5% margin overall. Whether it gains
on the other origins too is unknown.

## 5. How to read the official result

| Result | What it will mean |
|---|---|
| d_clin exists | EDMD is better by at least 5% from d_clin days on |
| Better, by less than 5% | A real gain, too small to matter by our margin |
| Equivalent at d = 21 | Linear models are sufficient for this task, **with future meals unknown** |
| Worse at small d, equivalent at large d | The extra terms cost data |
| Inconclusive | The data cannot decide |

"Equivalent" or "inconclusive" would therefore not show that EDMD fails to capture
the nonlinearity: it may capture it where unknown meals do not dominate the error.
"Better" would hold for this simulator, not automatically for real patients.

## 6. Limits of these conclusions

- Everything above comes from synthetic patients or from the simulator output,
  almost all of it from seed 0. None of it is an official result.
- The synthetic systems are simpler than S2008: they have no sensor noise and no
  delay between plasma and sensor. Their effect sizes do not transfer to the study.
- Data and truth come from the same simulator, so EDMD may recover part of its
  structure (the "inverse crime" of the protocol's Limitations).
- The descriptive analyses (calibration, Bland–Altman, time lag, error map, impulse
  response) are defined in the protocol but not implemented. They read only saved
  files, so they can be written after the opening.
- `docs/primary_simulation.md` says that the check of the impulse-response signs is
  deferred to SCSS. That is out of date: the protocol has it in the DPP.

## 7. Decided before the freeze

1. **The quiet origins are a secondary analysis.** Same comparison, 60 minutes,
   G_p; the primary analysis and the 5% margin stay as they are. It
   separates "no gain" from "a gain hidden by meals". Defined in the protocol; the
   code is still to be written.
2. **The effect of a skewed δ** is in the protocol's Limitations.
3. **The grids are kept,** although q = 24 and λ = 10⁻⁴ are chosen often.

Then:

- Reread the definitions added to the protocol on 2026-12-23: failed models,
  Bland–Altman, time lag, error map, impulse response.
- Commit everything. Any untracked file, such as `glukoop_stage3.txt`, blocks the
  opening. Change nothing, this file included, between the tag and the run.
- Keep `data/evaluation/rehearsal/DO_NOT_OPEN.json` closed until the tag exists.
- After the tag, `scripts/evaluate.py` without `--rehearsal` is the official run and
  opens the lockbox, once. If it fails after the opening, use `--resume`.

## Where the numbers come from

| Section | Source |
|---|---|
| 1 | the three files in `docs/`; the collinearity and the variance of the IOB cascade, `PROTOCOL.md` |
| 2 | `scripts/sanity_4a.py`, `scripts/tune_seed0.py`, amendments in `PROTOCOL.md` |
| 3 | `pytest`; `scripts/evaluate.py --rehearsal`; `scripts/analyze.py --rehearsal` |
| 4, δ table | `scripts/harness_checks.py` |
| 3, planted errors, independent statistics and false positives; 4, true equations and seed 0 table | one-off scripts, not in the repository |
