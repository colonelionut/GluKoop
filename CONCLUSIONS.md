# GluKoop: conclusions

State on 2026-12-23, after the official evaluation. The definitions are in
`PROTOCOL.md`; if the two disagree, the protocol is right. This file can be read on
its own.

## In short

**Question.** For predicting glucose 60 minutes ahead in type 1 diabetes, from how
many days of one patient's data does a structured Koopman model (EDMD) beat the best
linear model given the same information?

**Answer.** Not within 21 days, in this simulator. At 3, 7, 14 and 21 days, EDMD and
the linear model (ARX with insulin and carbohydrates on board) are **equivalent
within 5%** for the typical patient. Estimated differences are between −0.6% and +0.3%.
The data say more than the 5% margin: with 21 days, the 95% interval is [−1.6%; 0.0%], so
a typical gain above about 1.6% is ruled out. A real gain of about 0.6% is possible, but
too small to matter.
A few patients gain more: from 7 days on, 3 or 4 of the 30 gain over 5%, and none loses
that much.

**Where EDMD does better.** All of these are secondary results:

- **Hours with no new input:** when no meal, rescue or bolus comes in the predicted
  hour, EDMD is better by about 2% from 14 days on; at 7 days the evidence is
  borderline. Whether the gain reaches 5% is
  unclear. These are about 80% of all prediction times. **Exploratory:** almost all of
  this gain comes from the child patients (section 4.5).
- **At 30 minutes:** better by about 1.5% from 14 days on, and by less than 5%; at 7 days
  the evidence is borderline.
- **Against weaker baselines at 60 minutes:** better than plain ARX (5–7%), DMDc
  (about 2%) and persistence (about 40%).

**Reading.** The results fit this picture: the quadratic terms capture something real,
but much of the 60-minute error comes from meals and insulin that no model knows in
advance, and this covers the gain. This is an interpretation, not a proven cause.

All patients are virtual. Nothing here shows what happens on real patients.

## 1. Study design

| Item | Choice |
|---|---|
| Patients | 30 virtual patients, UVA/Padova S2008 (`simglucose`): 10 adolescents, 10 adults, 10 children |
| Data | 5 official replicates per patient, 29 days each, one sample every 5 min; replicate 0 for development only |
| Therapy | constant basal insulin, meal boluses, 15-15 treatment of hypoglycemia |
| Training lengths d | 3, 7, 14, 21 days, all ending on day 21 |
| Embargo / test | day 22 unused; days 23–29 are the test, 1992 prediction times per file |
| Models see | CGM (with sensor noise), insulin, announced carbohydrates, up to the present |
| Models do not see | future meals, boluses and rescues: they assume none |
| Scored against | true plasma glucose G_p, at 60 minutes |
| Primary comparison | EDMD against ARX + IOB/COB |
| Statistical unit | the patient (n = 30); RMSE averaged over the 5 replicates first |

**Effect.** For each patient, δ = (RMSE of EDMD − RMSE of the baseline) / RMSE of the
baseline. **Negative δ: EDMD is better.** The tables give the Hodges–Lehmann estimate
(pseudomedian over patients) and its exact 95% interval.

**Tests**, each family Holm-corrected over the four values of d:

- better by at least 5%: one-sided signed-rank test, α = 0.025;
- better by any amount: two-sided signed-rank test, α = 0.05;
- equivalent within ±5%: two one-sided tests (TOST), α = 0.05.

`d_clin` and `d_stat` are the smallest d from which EDMD is better by at least 5%, or
by any amount, there and at every larger d. The intervals are not Holm-adjusted; the
tests decide. The 5% margin was chosen in advance; it is not an established clinical
threshold.

**What was fixed in advance.** The question, endpoint, margin and tests were frozen
before any model existed. The models, grids and all analyses in sections 3–5 were
frozen by the tag `protocol-freeze` before the test days were opened. Two gaps in the
first freeze, the level of the equivalence tests and the treatment of failed models,
were filled in between and logged; no model failed. The test days were opened once.

## 2. The models

| Model | Idea |
|---|---|
| Persistence | glucose stays at its last CGM value |
| ARX | linear in past glucose, insulin and carbohydrates; ridge regression |
| **ARX + IOB/COB** | the same, plus insulin and carbohydrates on board |
| **Structured EDMD** | the same inputs as ARX + IOB/COB, plus the six quadratic products of (g, IOB, COB) |
| DMDc | the linear state of ARX + IOB/COB, fitted by a truncated SVD |

- **EDMD contains ARX + IOB/COB** as a special case. The comparison therefore
  isolates the value of the quadratic terms.
- **Why these products:** insulin action depends on glucose × active insulin, the
  nonlinearity of the classic minimal model.
- **Structure:** lag shifts and the IOB/COB filters are known exactly and are written
  into A and B. Only the glucose row and the six quadratic rows are learned.
- **Prediction is linear in the lifted state,** z₊ = Az + Bu, for 24 steps, without
  recomputing the products from the predicted glucose. This keeps the model usable in
  linear MPC, but may cost accuracy.
- **IOB** is two filters in cascade, τ = 65.1 min each; **COB** is one, τ = 110.2 min.
- **Tuning** per patient, replicate and d, on the last training day, 36 configurations
  per model: p ∈ {3, 6, 12} glucose lags, q ∈ {6, 12, 24} input lags, four
  regularization values.

## 3. Official primary result

EDMD against ARX + IOB/COB, 60 minutes, G_p, all prediction times:

| d | δ | 95% interval | p, ≥ 5% better | p, any difference | p, equivalence | Category |
|---|---|---|---|---|---|---|
| 3 | +0.3% | [−0.7; +1.3] | 1 | 0.76 | 1.6 × 10⁻⁵ | equivalent within 5% |
| 7 | −0.3% | [−1.4; +0.5] | 1 | 0.76 | 3.5 × 10⁻⁴ | equivalent within 5% |
| 14 | −0.6% | [−1.5; 0.0] | 1 | 0.21 | 3.5 × 10⁻⁴ | equivalent within 5% |
| 21 | −0.6% | [−1.6; 0.0] | 1 | 0.21 | 3.5 × 10⁻⁴ | equivalent within 5% |

- **The difference is borderline, the size is not.** The Holm-adjusted p of 0.21 at
  d = 14 and 21 comes from a smallest unadjusted p of about 0.05. EDMD may be truly better by
  about 0.6%. What the data exclude, at every d, is a typical gain above about 1.6%.
- **The 5% margin** was fixed in advance but has no clinical basis. The conclusion does not
  hang on it: at these four d, the interval lies within ±1.6%.

**d_clin: none. d_stat: none.** By the protocol, equivalence at d = 21 means that
linear predictors are sufficient for this task. This is a positive finding of
equivalence, not a failure to find a difference.

Mean RMSE at 60 minutes against G_p, mg/dL:

| Model | d = 3 | 7 | 14 | 21 |
|---|---|---|---|---|
| Persistence | 45.11 | 45.11 | 45.11 | 45.11 |
| ARX | 28.65 | 28.22 | 28.11 | 27.94 |
| ARX + IOB/COB | 27.14 | 26.72 | 26.56 | 26.53 |
| EDMD | 27.12 | 26.34 | 26.11 | 26.04 |
| DMDc | 27.72 | 26.89 | 26.83 | 26.70 |

- **Equivalence is about the typical patient, not about each one.** The tests concern
  the center of the 30 differences:

  | Patients of 30 | d = 3 | 7 | 14 | 21 |
  |---|---|---|---|---|
  | EDMD better by more than 5% | 2 | 4 | 3 | 3 |
  | within 5% | 26 | 26 | 27 | 27 |
  | EDMD worse by more than 5% | 2 | 0 | 0 | 0 |

- **It does not depend on the test.** As a check made after the results, equivalence was
  tested again on the mean (t-test) and with the sign test, neither of which is the
  planned test:

  | | d = 3 | 7 | 14 | 21 |
  |---|---|---|---|---|
  | Mean δ | −0.1% | −1.6% | −2.0% | −2.0% |
  | p, t-test on the mean | 2.0 × 10⁻⁷ | 6.9 × 10⁻⁴ | 0.0030 | 0.0033 |
  | p, sign test | 4.3 × 10⁻⁷ | 3.0 × 10⁻⁵ | 4.2 × 10⁻⁶ | 4.2 × 10⁻⁶ |

  These p-values are not Holm-adjusted; they stay below 0.01 when they are. The mean is
  further from 0 than the pseudomedian because of the few patients who gain most.
- **Most of the improvement is linear.** At d = 21, going from persistence to ARX
  saves 17.2 mg/dL, adding IOB/COB 1.4, and adding the quadratic terms 0.5. ARX was
  not formally tested against ARX + IOB/COB.
- **More data helps little after 7 days,** for every model.
- **No model failed** in any of the 150 files.

## 4. Official secondary results

### 4.1 Hours with no new input ("quiet" times)

A prediction time is quiet if no meal, no rescue and no bolus comes in the following
5–55 minutes. The input of the present step is known to the models and is allowed. The
models and predictions are those of section 3; only the scored times differ.

| d | δ | 95% interval | p, ≥ 5% better | p, any difference | p, equivalence | Category |
|---|---|---|---|---|---|---|
| 3 | −0.2% | [−2.8; +2.2] | 1 | 0.86 | 0.007 | equivalent within 5% |
| 7 | **−2.4%** | [−5.0; −0.3] | 1 | 0.05 | 0.075 | better, size unclear |
| 14 | **−2.2%** | [−5.7; −0.8] | 1 | 0.015 | 0.096 | better, size unclear |
| 21 | **−2.3%** | [−5.8; −0.8] | 1 | 0.0035 | 0.096 | better, size unclear |

**d_clin: none. d_stat: 7.**

| Over the quiet times | d = 3 | 7 | 14 | 21 |
|---|---|---|---|---|
| Mean RMSE, EDMD (mg/dL) | 17.97 | 16.80 | 16.45 | 16.42 |
| Mean RMSE, ARX + IOB/COB | 18.11 | 17.55 | 17.28 | 17.28 |
| Share of EDMD's squared error, median | 40.6% | 37.7% | 36.8% | 36.7% |

- **Quiet times are the majority:** a median of 1594 of 1992 per file (1349–1738).
  Yet they hold only about 37–41% of the squared error. The other 20% of times hold
  the rest.
- **The evidence is weakest at d = 7,** where p is 0.05 after rounding, just under the
  limit. By the protocol d_stat is 7; "from 14 days, 7 borderline" is the safer reading.
- **This analysis was defined with the most knowledge of the data** (section 8, point 7).
- **The mean gains more than the typical patient.** At d = 21 the mean RMSE falls by
  5.0%, but δ is −2.3%, because the gain is concentrated in some patients
  (section 4.5).
- **It is not a rule for using the model.** Whether the next hour is quiet is not
  known when the prediction is made. Rescues also depend on glucose itself, so
  leaving those hours out selects partly on the outcome, for both models alike.

### 4.2 Other horizons and other ground truths

EDMD against ARX + IOB/COB:

| Comparison | d = 3 | 7 | 14 | 21 | d_stat |
|---|---|---|---|---|---|
| **30 min, G_p** | −0.3% (equivalent) | **−1.3%** | **−1.6%** | **−1.4%** | **7** |
| 120 min, G_p | +0.3% | −0.3% | −0.5% | −0.1% | none |
| 60 min, CGM | +0.7% | −0.2% | −0.5% | −0.4% | none |
| 60 min, interstitial glucose | +0.5% | −0.6% | −1.0% | −1.0% | none |

- **At 30 minutes** the category from 7 days on is "better, but by less than 5%", with
  p = 0.037, 0.00046 and 0.00028. At d = 3, p = 0.57.
- **All the other rows** are "equivalent within 5%" at every d.

### 4.3 Other baselines, 60 minutes, G_p

| EDMD against | d = 3 | 7 | 14 | 21 | Category at every d |
|---|---|---|---|---|---|
| ARX | −4.8% | −5.6% | −6.6% | −6.4% | better, size unclear |
| DMDc | −2.1% | −1.8% | −2.1% | −2.2% | better, but by less than 5% |
| Persistence | −38.5% | −40.5% | −41.4% | −41.6% | better by at least 5% |

**The gain over plain ARX must not be credited to Koopman.** EDMD also has IOB and
COB, which plain ARX lacks. Once ARX has them too, the gain at 60 minutes all but
disappears (section 3).

### 4.4 How much weight the secondary results carry

There are eight secondary comparisons. Holm corrects within each one, over d, but not
across them. As a rough check, made **after** seeing the results, multiplying the
p-values by 8 leaves these below 0.05:

- quiet times: d = 21 (0.028), but not 14 (0.12) or 7;
- 30 minutes: d = 14 and 21, but not 7 (0.30);
- against ARX and persistence: every d; against DMDc: none.

### 4.5 Exploratory: the gain comes from the children

**Post hoc.** The patients were split by age group after the results were known. The
protocol does not define this comparison and it has no test. It suggests a hypothesis;
it does not confirm one.

Median δ over the 10 patients of each group, and how many of the 10 have δ < 0:

| Times | Group | d = 3 | 7 | 14 | 21 |
|---|---|---|---|---|---|
| Quiet | **Children** | **−7.4%** (9) | **−7.9%** (9) | **−9.6%** (9) | **−10.6%** (9) |
| Quiet | Adolescents | +1.7% (3) | +0.9% (3) | −1.6% (6) | −1.0% (7) |
| Quiet | Adults | +1.5% (3) | +0.7% (4) | −1.1% (7) | −0.9% (8) |
| All | Children | −1.0% (8) | −1.6% (7) | −1.3% (7) | −2.2% (7) |
| All | Adolescents | +1.3% (2) | +0.8% (4) | −0.3% (5) | −0.5% (5) |
| All | Adults | +0.5% (3) | +0.3% (5) | −0.4% (6) | −0.4% (7) |

Each child, quiet times (δ in %):

| Child | d = 3 | 7 | 14 | 21 |
|---|---|---|---|---|
| #001 | −3.7 | −3.3 | −8.1 | −8.8 |
| #002 | −0.4 | −2.6 | −1.8 | −0.9 |
| **#003** | −11.4 | **+2.5** | **+6.4** | **+5.6** |
| #004 | −13.0 | −19.2 | −20.1 | −17.1 |
| #005 | −24.3 | −30.6 | −31.6 | −31.2 |
| #006 | −3.7 | −8.0 | −6.1 | −10.3 |
| #007 | −11.8 | −26.6 | −29.6 | −31.1 |
| **#008** | **+10.9** | −3.1 | −0.2 | −0.8 |
| #009 | −9.9 | −10.7 | −13.3 | −11.2 |
| #010 | −4.8 | −7.8 | −11.1 | −10.8 |

- **It is not one extreme patient.** At d = 21, seven of the ten children gain more
  than 5%. child#008, the extreme one (section 7), gains almost nothing. On
  replicate 0, leaving it out does not change the fall of the mean RMSE (4.9%).
- **It is uneven.** #005 and #007 gain about 30%, #002 and #008 about 1%, and #003
  loses from 7 days on.
- **Five meal scenarios, not new children.** The same pattern appeared on replicate 0,
  but with the same 10 virtual children.

**The main alternative explanation is the meals.** Every patient gets the same
adult-sized meals, a 24 kg child as much as a 111 kg adult. The children's glucose is
therefore the least stable:

| Group, median over files | Time in 70–180 mg/dL | Time below 70 | Rescue steps |
|---|---|---|---|
| Adults | 96.2% | 0.6% | 22 |
| Adolescents | 83.4% | 1.2% | 42.5 |
| Children | 78.8% | 3.9% | 132 |

A product such as glucose × insulin is nearly linear when glucose barely moves, and
matters more when it swings. The gain may thus follow glucose variability, not age, and
may come from meals that no real child would eat. Against this simple reading, the
adolescents also vary more than the adults, yet gain about as little.

### 4.6 What the errors look like

These analyses are defined in the protocol, use the predictions of section 3 and carry
no test. Values are medians over the 30 patients, at 60 minutes against G_p.

**Where EDMD gains.** RMSE of EDMD minus RMSE of ARX + IOB/COB (mg/dL), by the glucose
and the insulin on board (IOB) at the time of prediction, for d = 21, with the number of
patients behind each cell:

| CGM, mg/dL | IOB low | IOB middle | IOB high |
|---|---|---|---|
| above 250 | **−5.3** (6) | too few (2) | **−3.5** (11) |
| 180–250 | −0.6 (18) | −0.4 (16) | −0.9 (26) |
| 70–180 | 0.0 (30) | +0.1 (30) | −0.5 (30) |
| below 70 | +1.3 (13) | +1.3 (17) | **−4.9** (7) |

![RMSE difference by glucose and insulin on board](docs/figures/state_map.png)

- **The prediction made in advance is confirmed only in part.** Before any EDMD was run,
  the protocol predicted any gain at high glucose with high IOB. EDMD does gain there, at
  every d (−1.0, −2.1, −3.8, −3.5). But it gains as much in two cells that were not
  predicted: low glucose with high IOB, and, at d = 21, high glucose with low IOB.
- **With high IOB, EDMD is never behind:** the difference is below 0 in all four glucose
  bands and at every d.
- **In the normal range there is almost nothing to gain.** That range holds most of the
  prediction times, which is why the overall result is equivalence.
- **A possible reading, made after the results.** A linear model misses a product
  g × IOB most where both are far from their means, that is, in the corners of the map.
  Three of the four corners show a gain; the fourth, low glucose with low IOB, a small
  loss. The outer cells rest on few patients, and not the same ones.

![Difference of every patient, by age group](docs/figures/delta_by_patient.png)

**How good the predictions are, d = 21:**

| | Persistence | ARX | ARX + IOB/COB | EDMD | DMDc |
|---|---|---|---|---|---|
| Calibration slope β (ideal 1) | 0.45 | 0.85 | 0.87 | 0.88 | 0.84 |
| Effective delay, min | 70 | 30 | 25 | 25 | 25 |
| Mean error when G_p < 70, mg/dL | +40 | +30 | +25 | +25 | +24 |
| Mean error when G_p > 250, mg/dL | −98 | −42 | −42 | −42 | −38 |
| Half-width of the limits of agreement, mg/dL | 72 | 49 | 45 | 43 | 43 |

- **Every model misses hypoglycemia.** When glucose turns out below 70 mg/dL, the
  predictions are about 25–30 mg/dL too high, EDMD like the linear models. Some of this is
  expected, because the times are chosen by their outcome, but none of these models
  could be used as a hypoglycemia alarm as it is.
- **Predictions are slightly too extreme** (β below 1), not too smooth.
- **Sensor noise** makes up about 20% of the squared error measured against CGM. The
  delay between blood and sensor has the opposite sign (about −37%): the models learn
  from CGM and follow it better than they follow the blood.

**Do the models understand insulin?** Share of the 150 fitted models in which insulin
lowers glucose, by the sum of the impulse response:

| | d = 3 | 7 | 14 | 21 |
|---|---|---|---|---|
| ARX | 69% | 81% | 87% | 88% |
| ARX + IOB/COB | 79% | 86% | 91% | 92% |
| EDMD | 78% | 85% | 89% | 91% |
| DMDc | 75% | 79% | 80% | 79% |

Carbohydrates raise glucose in 96–100% of them. **About one EDMD in eleven, even with 21
days, has learned that insulin raises glucose.** This hardly hurts prediction, because
meals and boluses come together, but such a model must not be used to choose insulin
doses. The quadratic terms do not solve this.

### 4.7 Why the gain fades with the horizon

**Post hoc**, after an external review; no test. Over all prediction times, the gain of
EDMD shrinks from 30 to 120 minutes. Two explanations were possible: unknown meals and
insulin cover it, or the quadratic terms, exact only at the start, go stale while the
prediction runs forward. The second set of rows keeps only the times with no input at all
before the target, so the first explanation cannot act there. Estimates of δ and,
in brackets, how many of the 30 patients gain:

| Times | Horizon | d = 3 | 7 | 14 | 21 |
|---|---|---|---|---|---|
| All | 30 min | −0.3% (15) | −1.3% (22) | −1.6% (26) | −1.4% (26) |
| All | 60 min | +0.3% (13) | −0.3% (16) | −0.6% (18) | −0.6% (19) |
| All | 120 min | +0.3% (11) | −0.3% (14) | −0.5% (17) | −0.1% (16) |
| No input before the target | 30 min | −0.8% (16) | −1.7% (20) | −1.7% (26) | −1.5% (27) |
| No input before the target | 60 min | −0.2% (15) | −2.4% (16) | −2.2% (22) | −2.3% (24) |
| No input before the target | 120 min | +0.5% (13) | −2.6% (19) | −2.8% (19) | −2.5% (18) |

- **Without new inputs, the gain does not fade.** From 7 days on it stays at about 2–3% up
  to two hours. This supports the first explanation. The times kept differ from one horizon
  to the next, so the rows are not a perfect comparison.
- **The quadratic terms do go stale.** The product glucose × IOB, carried forward by the
  model, misses 14% of its variance after 30 minutes, 25% after 60 and 77% after 120
  (d = 21). Rebuilding it from the predicted glucose and IOB would miss 9%, 16% and 43%.
  Yet in a quick trial on replicate 0, rebuilding the products at every step did not improve
  the predictions at 60 minutes.
- **One step ahead, the dictionary is almost closed:** the products miss 0.3–8% of their
  variance in 5 minutes.

### 4.8 Health of the fitted models

- **Conditioning.** The median condition number is 150–200 for every model. With 3 days,
  the data matrix is singular in 13 of 150 cases (12 for DMDc), and with 7 days in 3:
  insulin and carbohydrates are then exactly collinear. With 14 and 21 days, never.
- **Stability.** No EDMD or ARX + IOB/COB model is unstable; ARX is in 3 of 600 fits, by
  less than 0.2%.
- **Impossible predictions.** Of all predictions up to 2 hours, below 0.03% for EDMD and
  0.05% for ARX + IOB/COB fall outside 0–1000 mg/dL. They were kept as they are.

## 5. Every situation at a glance

| Situation | Does EDMD win? | Size |
|---|---|---|
| Best linear model, 60 min, all times (**primary**) | no, equivalent | −0.6% to +0.3% |
| Best linear model, 60 min, quiet times | yes, from 14 days; 7 borderline | about 2%; 5% not shown |
| The same, children only (**exploratory, post hoc**) | 9 of 10, at every d | median 7–11% |
| Best linear model, 30 min | yes, from 14 days; 7 borderline | about 1.5% |
| Best linear model, 120 min | no, equivalent | −0.5% to +0.3% |
| Best linear model, scored on CGM or interstitial glucose | no, equivalent | −1.0% to +0.7% |
| Only 3 days of data | no, not against the best linear model | – |
| Plain ARX, without IOB/COB | yes, at every d | 5–7% |
| DMDc | yes, at every d | about 2% |
| Persistence | yes, at every d | about 40% |

## 6. Supporting evidence

**Development replicate.** The same analyses on replicate 0, which is not part of the
official data, gave the same categories for the two comparisons below:

| d | Primary, replicate 0 | Primary, official | Quiet, replicate 0 | Quiet, official |
|---|---|---|---|---|
| 3 | +0.3% | +0.3% | −1.0% | −0.2% |
| 7 | −1.0% | −0.3% | −3.5% | −2.4% |
| 14 | −0.7% | −0.6% | −3.0% | −2.2% |
| 21 | −0.5% | −0.6% | −3.0% | −2.3% |

Same patients, so this is not an independent sample of patients.

**Synthetic systems with a known answer** (30 synthetic patients each, δ at 60 min):

| d | Linear, all | Linear, quiet | Nonlinear, all | Nonlinear, quiet |
|---|---|---|---|---|
| 3 | +0.6% | +3.8% | +1.4% | −1.2% |
| 7 | +0.6% | +1.3% | +1.7% | **−3.1%** |
| 14 | +0.4% | +0.4% | +1.6% | **−2.4%** |
| 21 | +0.3% | 0.0% | +1.3% | **−3.3%** |

- When the true system is linear, EDMD never wins. When insulin acts in proportion to
  glucose, it wins only in quiet times.
- **Even the true equations lose over all times.** On 12 of these patients they were
  2.5% worse than ARX + IOB/COB over all times, and 6.5% better over quiet ones: they
  too assume no future meals.
- **The quiet criterion came from here.** The first version of this check asked EDMD
  to win over all times and failed. It was redefined with these numbers known, so it
  shows that the pipeline can detect a gain; it is not independent evidence for EDMD.

**Checks of the code:**

| Check | Result |
|---|---|
| Automated tests | 891 passed before the freeze; more were added with each later analysis |
| Errors planted in the evaluation code | 42 of 42 caught, then 29 of 29 in a separate review; with the later scripts, 64 of 64 in `scripts/mutation_check.py` |
| Tuning and statistics written a second time | same primary results on replicate 0, to 10⁻¹³ |
| Predictions shuffled among times (replicate 0) | RMSE rises at least 1.34 times, median 2.06 |
| Null test on the linear system | passes: no false win |

The review found one fault, corrected before the freeze: DMDc could depend on rounding
errors when singular values were equal. EDMD and ARX were not affected.

## 7. The data and the tuning

| Quantity, over 180 simulations | Result |
|---|---|
| Files with problems | 0 |
| Time in 70–180 mg/dL, per file (min / median / max) | 39.4 / 87.1 / 99.8% |
| Time below 70 mg/dL, per file (min / median / max) | 0.0 / 1.7 / 7.0% |

- **child#008 is extreme:** plasma glucose peaks at 671–772 mg/dL, above the sensor's
  ceiling of 600, and in replicate 2 falls to 0.1 mg/dL for 8 steps. It is kept; the
  analysis is rank-based.
- **IOB needs two stages.** One filter explains on average 50% of the variance of the
  simulator's insulin action, two in cascade 94%.
- **Insulin and carbohydrates are almost collinear,** because each bolus follows a
  meal: median correlation 0.97 (0.82–1.00). Their separate effects are poorly
  identified.
- **Two edges of the grid are chosen often** on replicate 0: q = 24 (2 hours of
  inputs) in 58–73% of cases and λ = 10⁻⁴ in 49–53%, at similar rates for EDMD and
  ARX + IOB/COB. It was kept as planned, which turned out to cost accuracy (section 8,
  point 11).

## 8. Limits

1. **Same simulator for data and truth.** EDMD's products resemble the simulator's own
   equations, so it may do better here than on real data ("inverse crime").
2. **One simulator, one therapy, 30 virtual patients.** S2008 has no
   counterregulation, exercise, illness, stress or day-to-day change of insulin
   sensitivity.
3. **IOB/COB time constants come from the simulator's internal states,** which no real
   device measures. All models that use them share them.
4. **Carbohydrates are announced exactly.** Real estimates are wrong, and some meals
   are never announced.
5. **One dictionary.** The result is about six quadratic products propagated linearly,
   not about Koopman methods in general.
6. **Skewed δ.** The signed-rank test assumes symmetry over patients. In a simulation
   with strong skew (`scripts/skew_check.py`), the false-claim rate rose to 3.5% for
   "better by at least 5%" (limit 2.5%) and to 6.0% for equivalence (limit 5%). The equivalence p-values here
   are far below the limit, and two other tests agree, the sign test without that
   assumption (section 3).
7. **The development contrast was opened early.** The replicate-0 comparison was meant
   to stay closed until the freeze. The AI assistant (Claude) that reviewed the code
   opened it first, to check it against a second implementation. No decision about the
   primary analysis changed after that. The text defining the quiet-time analysis was
   written after it, though the analysis had been proposed before. See the protocol's
   amendments.
8. **The freeze is not publicly timestamped.** `protocol-freeze` (commit `90af9c1`) was
   a local tag when the test days were opened, and it was pushed a day later. It and
   `tier1-freeze-v2` are lightweight tags, which carry no date of their own. The next phase
   will push a dated tag before opening its test days.
9. **Adult-sized meals for children.** They make the children's glucose swing more than
   is realistic, exactly where EDMD gains most (section 4.5).
10. **RMSE is not safety.** All models overestimate glucose when it is below 70 mg/dL
   (section 4.6), and the detection of hypoglycemia was not evaluated.
11. **The grid was too narrow.** A check on replicate 0, after the results, allowed input
   lags up to 4 hours and λ down to 10⁻⁶. From 7 days on, the test error of both models fell
   by about 5%, and δ stayed between −1.2% and +0.2%. So both models could have been better,
   while the comparison between them hardly changed. The official data were not rerun.
12. **One-step training.** In another trial on replicate 0, fitting the models directly for
   the 60-minute target lowered the error of the linear model by about 6%, far more than
   the quadratic terms do. How a model is trained matters more here than its dictionary.

## 9. What can and cannot be claimed

**Supported:**

> In 30 virtual patients, structured EDMD and ARX with IOB/COB are equivalent within 5%
> at 60 minutes for the typical patient, with 3 to 21 days of data. When no meal or bolus follows, EDMD is
> better by about 2% from 14 days on.

**Not supported:**

- "Koopman is better", without the condition;
- "Koopman is better by at least 5%" than the best linear model, in any situation that
  was tested;
- "Koopman is better for children": a post hoc observation on 10 virtual patients;
- "the two models are equally good for every patient";
- "Koopman does not work", or "the nonlinearity does not matter";
- "future meals cause the lost gain": supported by sections 4.1 and 4.7, but not proved;
- anything about real patients.

## 10. Could EDMD do better on real data?

Unknown, and this study cannot tell. There are reasons in both directions.

**For:** real physiology has nonlinearities that S2008 lacks, and the gain appears
where the unknown inputs are absent. A system that is told about coming meals might
recover some of it.

**Against:** real data have missing samples, wrong carbohydrate counts, unannounced
meals, exercise and changing insulin sensitivity. That adds error no model can
predict, which is what seems to hide the gain here. The advantage of a dictionary
similar to the simulator's equations would also be lost.

**What a fair test would need:** the same strong baseline (ARX with IOB/COB), the same
information for both models, a protocol fixed in advance, IOB/COB constants from
published values, and patients never used in development.

## 11. Questions for experts

1. Is ARX with IOB/COB the right linear baseline, or is there a stronger standard one?
2. Which margin in RMSE would be clinically meaningful at 60 minutes? Is a gain of
   about 2% in quiet hours of any practical use?
3. Is the quiet-time analysis a fair way to separate model error from unknown inputs?
   Would giving every model the true future inputs be better?
4. Would another dictionary (delayed products, saturating insulin action, learned
   observables) or recomputing the products at each step be worth testing first?
5. Should the models be trained directly for the 60-minute error rather than for one
   step ahead? EDMD contains ARX + IOB/COB, so with the same penalty it can never have a
   higher training loss, but that is the loss of one step. The score comes from 12
   iterated steps, where nothing guarantees it. This may be why EDMD does not win with
   3 days.
6. Which real dataset would allow a fair test, with reliable insulin and meal records,
   and with enough children?
7. Is the gain in children more likely physiology, or glucose variability caused by
   oversized meals? The coefficient of variation (%CV) is the
   usual measure of variability; is it the right one here?

## 12. Still to do

- Proposed for later, with the hypotheses fixed first: children with meals scaled to
  their size; whether the gain grows with glucose variability at any age; a direct test
  of the difference between age groups. The generated patients of Stage 1b can show
  which parameters matter, but they are built from the same 10 originals per age group,
  so they cannot confirm the finding. That needs another simulator or real patients.
- Later (SCSS): predictions with known future inputs, prediction intervals, detection
  of hypoglycemia, a second simulator.

## Where the numbers come from

| Section | Source |
|---|---|
| 3, 4.2, 4.3 | `scripts/analyze.py`, `data/evaluation/official/results.json` |
| 4.1 | `scripts/quiet_origins.py`, `data/evaluation/official/quiet_origins.json` |
| 4.4 | the p-values above, multiplied by 8 |
| 4.7, 4.8 | `scripts/diagnostics.py`, `data/evaluation/official/diagnostics.json` |
| 4.7 (rebuilding), 8.11, 8.12 | `scripts/pilots.py`, replicate 0 only, exploratory |
| 4.6 | `scripts/describe.py`, `scripts/describe_figures.py`, `data/evaluation/official/descriptive.json` |
| 4.5 | the δ of each patient in the two JSON files above; group table from `docs/primary_simulation.md` |
| 6 | the same scripts with `--rehearsal`; `scripts/harness_checks.py`; `pytest` |
| 7 | the reports in `docs/`; `scripts/tune_seed0.py`; `PROTOCOL.md` |
| 6 (planted errors, second implementation) | `scripts/mutation_check.py`, `tests/test_second_implementation.py`; the first 42 errors and the true equations came from one-off scripts that are not in the repository |
| 8.6 | `scripts/skew_check.py` |
