# Overview of the research conducted

**In short.** We built a Koopman-based glucose predictor (EDMD) and compared it with
linear predictors on 30 virtual patients with type 1 diabetes. At 60 minutes, it is
equivalent to the best linear one within 5%, with 3 to 21 days of training data. It has
a small advantage at 30 minutes and in quiet hours. All of this holds for simulated
patients and still has to be checked on real ones.

## Scope

The goal of this research was to build a glucose predictor based on Koopman theory and
to compare it with established predictors. Five predictors were evaluated:

1. Persistence (the forecast is the last known value)
2. ARX
3. ARX + IOB/COB (the strongest linear baseline)
4. Structured EDMD (Extended Dynamic Mode Decomposition), our Koopman-based
   predictor
5. DMDc (Dynamic Mode Decomposition with Control)

## The Koopman operator

The Koopman operator describes a *nonlinear* dynamical system (such as the
glucose-insulin dynamics) in a *linear* way. It does not act on the state x, but on
functions of the state: if the system moves x to F(x), then (Kf)(x) = f(F(x)). This is
linear in f, even when F is not linear. The price is that the operator is generally
infinite-dimensional, so in practice we work with finite approximations. EDMD is one of
them.

### How Koopman differs from other ML methods

Many ML methods, such as neural networks, learn a nonlinear map directly in the
original state space. EDMD first adds chosen nonlinear functions of the state and then
learns a model that is linear in this larger space. Training is therefore a linear
regression, and the model can be analyzed with linear algebra. The weak point is the
choice of functions: a poor or small dictionary gives only a rough approximation.

### Why it fits this problem

The effect of insulin depends on the glucose level, so it behaves like a product of the
two. A linear model can only approximate such a product, while EDMD can include it as an
extra term (glucose x IOB) and stay linear in the larger space.

## Terms

- **ARX.** A linear model that predicts glucose from its own past and from the
  inputs (insulin and carbohydrates).
- **IOB, COB.** Insulin / carbohydrates on board, i.e. what was already taken but
  has not fully acted yet.
- **EDMD.** A model that adds nonlinear terms (e.g. glucose x IOB) to the state and
  then learns a linear model on this larger state.
- **RMSE / MARD.** Root mean squared error, in mg/dL / mean absolute relative
  difference, in percent. Lower is better for both.
- **DMDc.** A linear model with inputs that can keep only the main directions in the
  data, found by the Singular Value Decomposition (SVD).
- **G_p, d.** The true plasma glucose in the simulator / the number of training days.

## Research question

> How much training data does a Koopman-based predictor need to outperform
> personalized linear predictors, if it can outperform them at all?

## Method

Each of the 30 virtual patients of simglucose (the UVA/Padova simulator) was simulated 5
times, for 29 days: up to 21 days for training, 1 buffer day and 7 test days. All
predictors saw only what a real device would see, so future meals were unknown to them.
The primary error is measured at 60 minutes, against the true plasma glucose. The
protocol was frozen before the official evaluation, which was run once. More details are
in `PROTOCOL.md`.

### Why 21 days for training?

The protocol compares 3, 7, 14 and 21 days, to cover both short and longer periods of
data collection. The results later showed that 21 days were enough to see the curve
flatten: from 14 to 21 days, the error of EDMD falls only from 26.11 to 26.04 mg/dL.

## Answer

On the 30 virtual patients of simglucose, at our primary horizon of 60 minutes, no
amount of data between 3 and 21 days was enough: EDMD and ARX + IOB/COB are
equivalent within a 5% margin.

**What "equivalent within 5%" means.** For each patient, we calculate by how much
larger or smaller the error of EDMD is, relative to the error of ARX + IOB/COB. The
5% margin (about 1.3 mg/dL) was fixed in Stage 5 of the protocol, before the models of
this study were written. It is a convention *about average prediction error, not a
medical threshold*. The two models are called equivalent only if a statistical test
shows that the typical difference lies between -5% and +5%. At 21 days, the typical
difference is -0.6%, with a 95% confidence interval from -1.6% to 0.0%, well inside the
margin.

In secondary analyses, EDMD does have a small advantage from 7 days of data on:

- about 1.5% at 30 minutes;
- about 2% at 60 minutes, when no meal, rescue or bolus comes in the predicted
  hour.

The evidence for these two gains is weakest at 7 days and strongest at 21.

More can be seen in the first table in `README.md`; the full results are in
`CONCLUSIONS.md`.

## Results

Mean RMSE at 60 minutes against G_p, mg/dL:

| Model | d = 3 | 7 | 14 | 21 |
|---|---|---|---|---|
| Persistence | 45.11 | 45.11 | 45.11 | 45.11 |
| ARX | 28.65 | 28.22 | 28.11 | 27.94 |
| ARX + IOB/COB | 27.14 | 26.72 | 26.56 | 26.53 |
| EDMD | 27.12 | 26.34 | 26.11 | 26.04 |
| DMDc | 27.72 | 26.89 | 26.83 | 26.70 |

### Error by glucose range

Mean error at 60 minutes (prediction minus true value, mg/dL), d = 21, median over
patients:

| True glucose (mg/dL) | ARX + IOB/COB | EDMD |
|---|---|---|
| Below 70 (hypoglycemia) | +25 | +25 |
| 70-180 (target range) | +1 | 0 |
| 180-250 | -19 | -18 |
| Above 250 | -42 | -42 |

Both models predict too high when glucose is low and too low when it is high. Part of
this is expected, because the rows are chosen by the true outcome. Still, neither model
could be used as a hypoglycemia alarm as it is.

## Why the result matters

By the rules fixed in the protocol, linear predictors are sufficient for this task.
The result is still interesting, for the following reasons:

- **The gain can be traced.** Structured EDMD contains ARX + IOB/COB and adds
  only 6 quadratic monomials. The nonlinear terms are the only ingredient added;
  EDMD receives no extra information.
- **The baseline is strong.** Against plain ARX, EDMD is better by about 5-7%
  at 60 minutes. Most of that gain comes from IOB/COB, not from Koopman, which
  only the comparison with ARX + IOB/COB can reveal.
- **The EDMD is deliberately simple.** It uses a small dictionary and no
  relifting (the nonlinear terms are not recomputed at each predicted step). The
  result shows what a minimal nonlinearity brings, not the limit of Koopman methods
  (for more, see "Is a better model possible?").

## Limitations

- **Simulated data.** The IOB/COB time constants were calibrated on the
  simulator, and the EDMD dictionary resembles its equations. The results still
  have to be checked on real patient data.
- **Patients are ideal.** Meals are counted exactly and hypoglycemia is always
  treated at once. Real life has much more noise.
- **Adult-sized meals for children.** All patients get the same meals, so the glucose of
  the children swings more than is realistic. This may explain why EDMD gained most on
  them (an exploratory observation).
- **Average error is not clinical safety.** RMSE weighs an error of 20 mg/dL the same
  at 75 as at 200 mg/dL. Equivalence within 5% is a statement about average error, so
  it does not show that the models are equally safe. The analysis by glucose range is
  only descriptive, and errors were not studied by time since the last meal.

## Mistakes made during the research

In the order of how much they could have changed the conclusion:

1. **The first simulations were not realistic.** Some virtual children fell to a glucose
   of 0 mg/dL and stayed there, because the simulator has no natural defense against
   hypoglycemia. Every model would have learned from impossible data. *Fix:* the "15-15
   rule" (15 g of fast carbohydrates below 70 mg/dL), added before any model saw the data.
2. **The tuning was too limited.** The grid of settings was too narrow, which was found
   only after the official evaluation. On the development data, a wider grid lowered the
   error of both models by about 5%, so both could have been better. The comparison
   hardly changed (between -1.2% and +0.2%). *Fix:* none here. The official evaluation was
   not rerun, and the limitation is reported.
3. **A development result was seen too early.** While reviewing the code, Claude opened the
   comparison between EDMD and the linear model on the development data, before the
   protocol was frozen. The grid was not changed because
   of it, and the official test data were still locked, but the text of one secondary
   analysis (quiet hours) was finalized afterwards. *Fix:* recorded in the amendments of
   `PROTOCOL.md`.

## Future proposals

### Is a better model possible?

Probably, but the evidence suggests a few percent, not a different league. This evidence
comes from separate, exploratory work: a lighter Koopman model that I contributed to the
open-source app GlucoWatch
([PR #32](https://github.com/GlucoseDAO/glucowatch/pull/32)), evaluated on real patient
data (MetaboNet, 351 subjects). The model and the data differ from those above, so the
numbers cannot be compared directly.

| Ingredient | Change in RMSE at 30 / 60 / 120 min |
|---|---|
| Real data instead of simulation, same 19-entry dictionary | -9.4% / -5.7% / -3.1% |
| Richer dictionary (400 random Fourier features) over linear | -2.7% / -3.6% / -3.2% |
| Extra inputs (6 h context, insulin, carbohydrates, time of day) | -0.4% / -0.6% / -0.9% |
| Adaptation to the person (returning subjects) | about -2% to -4% |

Source: the evaluation posted as a follow-up to PR #32.

Three conclusions follow. The largest single gain was removing the simulator-to-real
gap, not adding model capacity. Insulin and carbohydrate inputs add little over the
glucose history in these data. This differs from the simulator, where IOB/COB brought
most of the gain over ARX; the models and the data differ, so the cause is not
established. And the trained forecasters (CITRAS-FM, Kron LSTM, Timestral) stay
2.2 / 4.3 / 6.4 MARD points ahead of the light Koopman model even on glucose alone, so
some of the remaining headroom is in how the glucose history is used, not in the
inputs. Whether a Koopman model can close that gap is open.

### Proposals

1. **Real patient data.** Repeat the research question on real data, with a protocol
   fixed in advance.
2. **More realistic simulation.** For the student research conference (SCSS): errors in
   counting carbohydrates, day-to-day variation of insulin absorption, different noise
   levels, meals scaled to body size, and a second simulator (the Hovorka model).
3. **Clinical evaluation.** Compare the models before meals, 1-2 hours after meals and
   near hypoglycemia, with a margin fixed in advance for each case.
4. **Personalization.** Adapting a shared operator to one person's own history, by
   ridge toward the population weights, helped returning subjects. This links directly
   to the project's question of how many days of data are needed.
5. **A richer model.** A larger dictionary, relifting or a probabilistic layer might
   increase the advantage of EDMD. This remains to be tested in later stages of the
   research.

None of these is part of the primary analysis. Anything run after its result is
known is reported as secondary or exploratory.

## Usage of AI

The main LLM used for this project was Anthropic's Claude (mainly Opus 5.5 and, towards
the end, Opus 5.6), as a research assistant and search engine. Google's Gemini Pro was used
in the early phase. Claude helped to organize the project in stages, to write, edit and
summarize text, and to generate code. I (@colonelionut) reviewed the final text and code
and edited them where necessary.

- **Idea and early research.** I first became interested in the Koopman operator in
  summer 2026 and did the early research mostly on my own, with help from Gemini. I
  started from epidemic models and a cart-pole system, and chose glucose prediction after
  looking for a real problem in several fields. In autumn, Claude helped me narrow down
  the topic, find related papers and run a first pilot.
- **Prediction code.** Roughly 75% of the code in `predictors.py`, `predictor_inputs.py`,
  `edmd.py`, `dmdc.py`, `filters.py`, `tuning.py` and `simulate.py` was written by me,
  following specifications discussed with Claude. The rest was written or edited by
  Claude, which also reviewed the code.
- **Tests.** Tests are roughly half of the project's code. The decision to test almost
  everything was mine. At first, I wanted to catch impossible values, such as a glucose
  that drops to 0 mg/dL and stays there (see "Mistakes made during the research"). The
  idea then grew into testing all the code, for scientific rigor. The test cases were
  discussed with Claude, which proposed many of them and wrote most of the code. I
  reviewed and ran them.
- **Evaluation, statistics and plots.** I decided how the models are evaluated, after
  discussing it with Claude, which proposed part of the statistical tests and implemented
  them. The plotting code was also generated with the help of Claude. I take
  responsibility for all these decisions.
- **Scripts.** Claude helped to write the scripts that automate the simulations, the data
  collection and the analysis. I ran them and checked that they work as intended.
- **Verification.** I ran the official evaluation and reviewed the results presented here.
  The code was also checked with automated tests, with errors planted on purpose and with
  a second implementation of the tuning and the statistics. The last two were done by
  Claude.
- **Graphical interface.** I decided what it shows and how it works; the code and its
  tests were generated by Claude, and I tried it on the official results.