# GluKoop: study protocol

> **Status, 2026-12-23: frozen and run.** The text of this protocol was frozen by the
> tag `protocol-freeze` and the DPP lockbox has been opened, once. Everything except
> this note, the section "Official results" and the last rows of the amendments, those from
> "Freeze and opening" on,
> is the frozen text, unchanged. The interpretation is in `CONCLUSIONS.md`.

The Koopman operator is an important tool for nonlinear systems: it represents
nonlinear dynamics through a linear, though infinite-dimensional, operator acting
on functions of the state (observables). An important application is type 1
diabetes, where patients must administer insulin themselves. The right insulin
dose depends on how blood glucose will evolve, which is a significant difficulty,
since glucose dynamics are nonlinear and differ greatly between individuals.
Artificial pancreas systems therefore rely on personalized models that predict
future glucose levels, most commonly linear ones.

Such predictors are tested in silico on the UVA/Padova Type 1 Diabetes Simulator,
which the FDA accepted in 2008 as a substitute for preclinical animal testing of
certain insulin treatments, including closed-loop algorithms. Its latest versions
(S2013, S2017) are distributed commercially as T1DMS and require a paid license
and MATLAB. The open-source alternative is simglucose, a Python implementation of
the 2008 version (S2008) with 30 virtual patients.

The aim of this project is to answer the following question:

    "How much training data does a Koopman-based predictor need to outperform
    personalized linear predictors, if it can outperform them at all?"

### Guiding principle

Priority zero is the validity of the final conclusion: getting as close as possible
to the true answer to the research question. This is not the same as making any
predictor as accurate as possible. Whenever a design choice trades predictive
performance for a clearer, more trustworthy comparison, we choose the clearer
comparison. A well-supported negative result ("linear predictors are sufficient") is
as valuable as a positive one.

### Pipeline

1. Virtual patients (1b: extended population, secondary)
2. Simulation and scenarios
3. Data splits and information rules
4. Inputs and predictors
5. Hyperparameter tuning
6. Final evaluation
7. Metrics and statistical analysis
8. Graphical interface

## Scope and phases

The project is delivered in phases. Every analysis below is fixed now, before any
model code exists, whichever phase it belongs to; a phase only decides when an
analysis is run and when its test data are opened.

| Phase | Deadline | Contents |
|-------|----------|----------|
| DPP | 2026-12-31 | Stages 1–7 on UVA/Padova S2008 (`simglucose`), level 0, noise ×1: the **primary analysis** (Stage 5), all five predictors, all four training lengths, the secondary metrics against CGM and G_sc, the error decomposition, the descriptive analyses and the physiological consistency check (Stage 7). A first version of the graphical interface (Stage 8). |
| SCSS | to be confirmed | Level 1 (real-life variability); noise ×0 and ×2; replication on the Hovorka model; the event error rate; the IOB/COB sensitivity analysis; the pre-registered secondary analyses of Stage 7 (conformal prediction intervals, oracle predictor). |
| Later | follow-up research | A revised simulation setup (realistic eating patterns, unannounced carbohydrates, food-dependent absorption); Stage 1b (extended population); replication on the Identifiable Virtual Patient and Sorensen models; the neural Koopman model; Koopman-based MPC. |

Rules that follow from the split:

- **One primary analysis.** Only the DPP primary analysis answers the research
  question. Everything run in SCSS or later is secondary and is reported as such,
  whatever its result.
- **One lockbox per phase.** Each phase has its own test files (Stage 6). Opening
  the DPP lockbox opens only the level-0, noise-×1 test days on UVA/Padova; the
  SCSS test days stay closed until SCSS.
- **No changes between phases.** The DPP result will be known before SCSS is run,
  so SCSS analyses cannot be adjusted to it: anything changed after the DPP opening
  is logged as an amendment and labeled post hoc.

## Stage 1: Virtual patients

The study uses all 30 virtual patients shipped with `simglucose==0.2.11`
(`adolescent#001–010`, `adult#001–010`, `child#001–010`), taken from
`params/vpatient_params.csv` and `params/Quest.csv`, with the sensor noise
parameters of `params/sensor_params.csv`. The SHA-256 hashes of the three files
are recorded, so every result can be traced back to the exact same population and
sensor. Of the 46 physiological parameters, 40 vary between patients; all
are strictly positive. The simulator actually uses 32 of them; the others are basal
values or bookkeeping from the original identification. The meaning, unit and role
of every column and state are documented in `docs/simglucose_parameters.md`.

- **No post-hoc exclusions.** A patient is excluded only if its simulation fails
  numerically; every exclusion is reported.
- **Age groups.** The primary analysis uses all 30 patients. Per-group results
  (n = 10 each) are descriptive only, since that sample size has little
  statistical power.
- **Sanity check.** With no meals and steady-state basal insulin (`u2ss`), every
  patient must stay at its basal glucose `Gb` for 24 hours, within a tolerance of
  10⁻³ mg/dL. The observed drift is at most 2.4 · 10⁻⁹ mg/dL (median
  4.2 · 10⁻¹⁰): numerical error from the finite digits of the CSV and the
  integrator tolerance, kept bounded because the equilibrium is stable. The
  tolerance is six orders of magnitude above this numerical noise and three below
  the resolution of a CGM sensor (about 1 mg/dL), so it catches any real error (a
  wrong unit, a wrongly recomputed steady state) and nothing else.
- **Source hashes (SHA-256, `simglucose==0.2.11`).**
  `vpatient_params.csv`: `662f3b684d160fdf485edd1d7196dd1cd85c14b53650b030fdb86aaa05bb2e50`;
  `Quest.csv`: `30c73a4a0e406a8d8c08b33cf3e7573b9cee40f1d56b12bbe5c3aab3c73935b5`;
  `sensor_params.csv`: `a8b514dde8ccaae1e5ec07c127fcadbfce05db03d1f95a1eecb0c97035e9872c`.
  A test checks them at every run.

### Sensor and sampling

Glucose is measured with the GuardianRT sensor model, sampled every 5 minutes
(288 samples per day), with the sensor noise model of `simglucose` unchanged.

The number of samples is not the amount of information. Glucose is highly
autocorrelated at a 5-minute step, so what identifies a patient's dynamics is
the excitation in the data (meals and insulin boluses, a few events per day),
not the raw sample count. A faster sensor would make this worse: the poles of
the discrete-time model would move closer to 1 and the regression would become
more ill-conditioned. As a secondary, diagnostic analysis, we report for each
patient and each training length the condition number and the numerical rank of
the data matrix used to fit each model.

## Stage 1b: Extended virtual population (secondary)

The primary analysis uses only the 30 standard patients. To study how the results
vary between patients, we also generate new virtual patients from the standard
ones. Generated patients are used only in secondary analyses, which are left for
the follow-up research (see Scope and phases); this decision was taken before any
primary result was seen.

### Generation

1. **Log-parameters.** Only the parameters the simulator uses are generated: the
   28 that vary between patients, minus those tied to the steady state (`kp1`, `Ib`,
   `u2ss`), which are recomputed (step 3). They are strictly positive, so they are
   log-transformed and modeled as multivariate normal, separately for each age
   group. Constant parameters are copied unchanged; columns the simulator does not
   use are recomputed from the steady state or dropped.
2. **Covariance.** Each age group has 10 patients and 25 generated parameters
   (n < p), so the sample covariance is singular (rank at most 9). It is estimated with
   Ledoit–Wolf shrinkage, which is full rank. A truncated SVD was rejected: it
   would confine every new patient to the 9-dimensional span of the 10 originals.
3. **Steady state.** Quantities fixed by the steady-state conditions (initial state,
   basal insulin rate and the basal values they imply) are recomputed by setting
   the model's derivatives to zero, never sampled. Validation: applying the same
   procedure to the 30 standard patients must reproduce their published values.
4. **Therapy parameters.** In `simglucose`, CR and CF follow no fixed clinical rule
   (CR · TDI ranges from about 250 to 920, CF · TDI from about 440 to 1440). For new
   patients, log CR and log CF are obtained from a regression on the log daily
   basal insulin, fitted on the 30 standard patients, plus a resampled residual.
5. **Plausibility filter.** Each candidate is simulated for 7 days under the level-0
   scenario. It is kept only if it shows no numerical failure and its mean glucose,
   time below 70 mg/dL and time above 250 mg/dL all lie within the range observed
   for the standard patients of its age group, widened by 10%. The rejection rate is
   reported.

### Size and validation

- 100 accepted patients per age group (300 in total), with one meal scenario each.
- The distributions of clinical summaries (mean glucose, time in range, total daily
  insulin, CR, CF) are compared between generated and standard patients.

### What generated patients can and cannot show

All generated patients of an age group carry the information of only 10 originals:
generating more of them does not make the population more realistic. Confidence
intervals for population-level results are therefore computed by bootstrapping the
original patients (resample the 10 originals, regenerate the population, rerun),
not by treating the 300 generated patients as independent.

## Stage 2: Simulation and scenarios

It's our turn to choose what happens to our patients during a day. A scenario has
four components: the meals, the insulin therapy, the sensor noise and the length of
the simulation. Simulating a patient means integrating its equations under these
inputs, which yields the time series of glucose, insulin and carbohydrates.

`simglucose` provides the following:

- **Meals** (`RandomScenario`). Up to 6 meals per day: breakfast, lunch, dinner and
  3 snacks. Each meal occurs with a fixed probability, at a normally distributed
  time, with a normally distributed carbohydrate amount:

  | Meal      | Probability | Mean time (± SD) | Carbohydrates (mean ± SD) |
  |-----------|-------------|------------------|---------------------------|
  | Breakfast | 0.95        | 07:00 ± 60 min   | 45 ± 10 g                 |
  | Snack     | 0.30        | 09:30 ± 30 min   | 10 ± 5 g                  |
  | Lunch     | 0.95        | 12:00 ± 60 min   | 70 ± 10 g                 |
  | Snack     | 0.30        | 15:00 ± 30 min   | 10 ± 5 g                  |
  | Dinner    | 0.95        | 18:00 ± 60 min   | 80 ± 10 g                 |
  | Snack     | 0.30        | 21:30 ± 30 min   | 10 ± 5 g                  |

- **Therapy** (`BBController`). Basal insulin is constant, at the patient's
  steady-state rate `u2ss · BW / 6000` U/min. The bolus is `carbs / CR`, plus a
  correction `(G − 140) / CF` only when glucose is above 150 mg/dL, where G is the
  CGM reading. `CR` and `CF` are patient-specific, from `Quest.csv`. The controller
  acts every 5 minutes and learns of a meal only after the step in which it was
  announced, so the bolus starts 1–5 minutes after the meal and is delivered
  evenly over the next 5-minute step. It never treats a hypoglycemia.
- **Eating.** A meal is announced as a single amount; the patient model then eats
  it at a constant 5 g/min (`EAT_RATE`), so a 70 g lunch lasts 14 minutes.
  Digestion (stomach, then gut) adds a further delay: across the 30 patients, a
  50 g meal raises plasma glucose by 5 mg/dL only 9–26 minutes after it starts.
- **Hypoglycemia treatment (added by us).** When CGM falls below 70 mg/dL, the
  patient eats 15 g of fast carbohydrates and treats again only if CGM is still
  below 70 mg/dL 15 minutes later: the "15-15 rule" of the American Diabetes
  Association. Rescue carbohydrates are never bolused and are recorded separately
  from meals. Without this rule, `BBController` and S2008 (which has no
  counterregulation) let plasma glucose fall to 0 mg/dL and stay there; the
  evidence is in `docs/simglucose_audit.md`.

One could say that these representations do not reflect reality: carbohydrate
counting is perfect, the bolus is an exact scaled copy of the meal, and the
patient's physiology is identical every day. This is why the simulation is run at
two levels of fidelity:

- **Level 0 (S2008, ideal patient).** The default `simglucose` setting described
  above, plus the hypoglycemia treatment applied exactly by the guideline,
  immediately, day and night. This is the easiest case for any model, and the
  setting of the primary analysis (DPP).
- **Level 1 (S2008 with real-life variability; SCSS).** On top of level 0:
  carbohydrate-counting errors (the bolus is computed from a declared amount drawn
  uniformly between −30% and +20% of the true amount), day-to-day variation of the
  insulin absorption parameters `kd`, `ka1`, `ka2` (±30%), an intraday profile
  of insulin sensitivity, and real-life hypoglycemia treatment (overtreatment,
  delayed or missed treatment at night, rescue carbohydrates not logged), with
  values taken from the published literature.

All level-1 values are fixed here, before any simulation is run.

For the purpose of this project, we fix the following:

- **Length.** One continuous 29-day simulation per patient: up to 21 days for
  training, a 1-day embargo, and 7 days for testing. For a training length
  d ∈ {3, 7, 14, 21} days, the model is trained on the d days immediately before
  the embargo, so the gap to the test set is the same for every d.
  Hyperparameters are tuned on the last training day; the model is then refitted
  on the full d days.
- **Seeds.** Derived deterministically from (patient, replicate, component), with
  separate seeds for meals and for sensor noise. The test days come later in the
  same continuous simulation, so their meals differ from the training meals; an
  automated test checks that no test day is identical to a training day.
- **Replicates.** 5 meal scenarios per patient, to separate between-patient from
  between-scenario variability. The statistical unit remains the patient: results
  are averaged over replicates.
- **Noise.** The primary analysis uses the unmodified GuardianRT noise model (×1).
  Noise robustness is tested in SCSS by scaling the noise by ×0 and ×2. Each noise
  level is a separate simulation, not noise rescaled afterwards: `BBController`
  computes its correction boluses from CGM, so the noise changes the insulin given
  and therefore the whole trajectory.
- **Reproducibility.** Identical seeds must produce bit-identical time series in
  the same environment (same machine and package versions, pinned in
  `requirements.txt`). Across environments, floating-point operations may run in a
  different order, so the series must agree within a numerical tolerance.
- **Recorded signals.** At every 5-minute step, the simulation engine records three
  glucose signals:

  | Signal | Meaning                                         | Source                                  |
  |--------|-------------------------------------------------|-----------------------------------------|
  | G_p    | Plasma glucose: the clinical ground truth       | `state[3] / Vg`                         |
  | G_sc   | Subcutaneous glucose, noise-free                | `state[12] / Vg`                        |
  | CGM    | G_sc plus sensor noise: what a device measures  | clip(G_sc + s · ε, 39, 600)             |

  All three are instantaneous values at t = 5k, read in our own loop (below);
  s ∈ {0, 1, 2} is the noise level and ε the GuardianRT noise. Note that what
  `simglucose` calls `BG` is not plasma glucose: it is subcutaneous glucose,
  which follows plasma glucose with a delay (dG_sc/dt = k_sc · (G_p − G_sc)).
  The logged inputs at step k are the insulin delivered over [5k, 5k + 5) (U,
  basal plus bolus) and the carbohydrates announced in that window (g).

### Our simulation loop

The patient model is `simglucose`'s `T1DPatient`, unchanged. The loop around it
(meals, sensor, controller) is our own, because `simglucose`'s loop does not record
plasma glucose and does not let us control the random numbers. The rule: **by
default, our loop does what `simglucose` does; it departs from it only where
`simglucose` is wrong or contradicts this protocol, and every departure is listed
here.**

| `simglucose`                                                                 | Our loop                                                                     | Why                                                                                       |
|------------------------------------------------------------------------------|------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------|
| Glucose and CGM recorded as 5-minute averages (the CGM average mixes 4/5 of the previous reading with 1/5 of the new one) | Instantaneous values at t = 5k; the controller also reads the instantaneous CGM | No device produces the averaged signal, and the ground truth must refer to a precise time |
| Sensor noise drawn from the sensor's own random generator, one per simulation | The same noise model (`CGMNoise`), seeded by us; CGM = G_sc + s · ε with the same ε for every s | Common random numbers: noise levels ×0, ×1, ×2 differ only in s, not in luck            |
| `RandomScenario` draws meals from its table (and discards the first day's scenario when the simulation starts at midnight) | Our own generator, with the same table, at the same 1-minute resolution, seeded from (patient, replicate) | Order-independent seeds; meals shared across noise levels, fidelity levels and simulators |
| Pump rounds each rate to 0.05 pmol/min (intended: 0.05 U)                    | No rounding                                                                  | The rounding is about 10⁻⁵ U/min and has no measurable effect                            |
| No hypoglycemia treatment; the episode is stopped when glucose falls below 10 mg/dL | The 15-15 rule on CGM; rescue carbohydrates never bolused, recorded apart from meals | Without it, plasma glucose reaches 0 mg/dL and stays there (S2008 has no counterregulation), and a 29-day series cannot be stopped |

The evidence for these departures, with figures, is in `docs/simglucose_audit.md`.

### Computation

A 24-hour simulation of one patient takes about 3 seconds on one core of the
development machine. The primary setting alone (level 0, noise ×1) is
30 patients × 6 replicates (seed 0 and 1–5) × 29 days = 5220 patient-days, about
4.4 hours on one core; every further fidelity level, noise level or simulator adds
as much again. Parallelism is therefore part of the design from the start:

- **One job, one simulation.** A job is one (simulator, level, noise, patient,
  replicate) simulation. Jobs share no state and run in a process pool on all cores
  (6 on the development machine, so under an hour for the primary setting).
- **Order-independent seeds.** Seeds are derived from the job's identity only,
  never from the order in which jobs run or from the worker that runs them. A test
  checks that 1 worker and N workers produce bit-identical files.
- **One file per job, written atomically** (to a temporary name, then renamed), so
  an interrupted run resumes by skipping the jobs already done.
- Model fitting and tuning (Stage 5) are parallelized the same way, per (patient,
  replicate).

### What do we compare against?

The comparison is between predictors, not simulators. The Koopman-based predictor
is compared against the personalized linear predictors used in artificial pancreas
research today (ARX and DMD with control), with the persistence model as a floor.

The simulators only generate the data on which the predictors are compared. To
make sure a result is not an artifact of one simulator's equations, the same
comparison is repeated on structurally different simulators:

- **UVA/Padova S2008** (`simglucose`): primary analysis (DPP);
- **Hovorka** (Cambridge model): replication in this project (SCSS);
- **Identifiable Virtual Patient** (Kanderian) and **Sorensen**: replication
  planned for the follow-up research.

Within this project, the Hovorka result is reported with the same effect measure
and test as the primary analysis, as a secondary result. Over the full research
programme, an effect is considered replicated if it has the same sign and its
confidence interval excludes 0 on at least 3 of the 4 simulators.

The operational setup of the Hovorka simulation (implementation, virtual patients,
mapping of meals and therapy) is a Tier 2 decision (Stage 5): it is fixed before
the SCSS official runs, without looking at any model comparison on Hovorka data.

## Stage 3: Data splits and information rules

After the simulation, we have to organize the data so that no predictor can use
information it would not have in reality. At every moment, a predictor must see
exactly what a real device would see at that moment: not more. Only then can we
make predictions and compare the results of different predictors fairly.

### Timeline (per patient and replicate)

| Days                   | Role                                                                                     |
|------------------------|------------------------------------------------------------------------------------------|
| 1–21                   | Training window: the last d days are used, d ∈ {3, 7, 14, 21}                            |
| last day of the window | Validation: hyperparameters are chosen here, then the model is refitted on all d days    |
| 22                     | Embargo: no training target may fall here                                                |
| 23–29                  | Test (lockbox): used only by the final evaluation                                        |

### Information rule

At time k, a predictor sees glucose, insulin and carbohydrates up to and including
k. Over the prediction horizon, future inputs are set to the constant basal rate and
zero carbohydrates. Future meals and boluses are never visible: in `simglucose`, the
bolus is computed from the meal, so a future bolus would reveal a future meal.

Rescue carbohydrates are part of the carbohydrate record at level 0 (the ideal
patient logs them) and are invisible to every predictor at level 1 (in real life
they are rarely logged).

The only glucose signal a predictor ever sees is CGM, in training, tuning and
testing alike. The true glucose signals (G_p and G_sc) exist only in simulation:
no real device has them, so they are used exclusively by the final evaluation.

### Derived inputs: IOB and COB

Insulin on board (IOB) and carbohydrates on board (COB) are not extra information:
they are computed from the same insulin and carbohydrate records, so they obey the
same rule.

- **Causal filters only.** IOB_k and COB_k are the active reserves entering step k:
  they depend only on inputs up to k − 1. The current input u_k is known at time k
  and enters the models once, through their input term (Stage 4). Over the
  prediction horizon, the first step uses the real u_k; the following steps use the
  assumed future inputs (basal insulin, zero carbohydrates), never the real ones.
- **Fixed, not learned.** Their time constants are frozen before the official runs
  (Stage 5) and are the same for every predictor, so they are not fitted on the
  training days.
- **Only the data the device has.** With d days of training data, a device has
  recorded exactly those d days. All lags and filters for training are therefore
  computed from the start of the d-day window: the filters start from their basal
  steady state, and the first samples whose lags would reach before the window are
  dropped (burn-in). For the test, the filters run continuously from the start of
  the training window, through the embargo, into the test days, as on a real device.
- **Definitions.** IOB is the filtered insulin above the patient's basal rate,
  starting at 0; COB is the filtered announced carbohydrates (meals and rescue at
  level 0), starting at 0. Both are built from the first-order filter with unit
  DC gain, x_k = α x_{k−1} + (1 − α) u_{k−1}, Δt = 5 min. COB is one such filter.
  IOB is two identical filters in cascade: the first stage IOB¹ filters the
  insulin, and IOB filters IOB¹. In S2008, the insulin action X follows a bolus
  through four linear compartments and peaks 55–120 min after it, whereas a single
  first-order filter peaks at once; the cascade has the same mean delay and a
  delayed peak, which matters for the quadratic observable g · IOB of EDMD
  (Stage 4). Both stages start at 0. Working on the
  excess over basal leaves the linear models unchanged (the unpenalized intercept
  absorbs the constant) and keeps the quadratic observables of EDMD better
  conditioned; it matches the minimal model, where insulin action is defined
  relative to basal. On real data, the basal rate follows an hourly program, and
  the excess is taken against that program.
- **One series per training length.** Since the filters start at the beginning of
  the d-day window, IOB and COB are different series for different d, and so are
  the scalers: both are computed separately for each d. Starting the filters
  before the window would give a predictor records that a device with only d days
  of data does not have.
- **Rule for the time constants (Tier 2).** Each time constant is matched to the
  simulator's own pathway from input to effect, by impulse experiments on the 30
  patients, without any predictor and without any simulated replicate. For
  insulin, the response is the insulin action on glucose utilization X (simglucose
  state x7) after a bolus given from the basal steady state; for carbohydrates, it
  is the rate of appearance of glucose Ra after a meal of the median size of the
  meal generator, eaten as the generator eats it. Each response is taken as the
  difference from a basal-only control run of the same patient, over a duration
  doubled until its mean residence time T = Σ t r(t) / Σ r(t), measured from the
  start of the input step, changes by less than 0.1%. Since insulin kinetics are
  linear, boluses of 1 U and 5 U must give the same T; this is checked. A
  first-order stage has mean delay Δt / (1 − α), so for COB α = 1 − Δt / T and
  τ = −Δt / ln(1 − Δt / T). The two stages of IOB together have mean delay
  2Δt / (1 − α), so each stage has α = 1 − 2Δt / T. The median of T over the 30
  patients gives one constant per filter for all patients and predictors. The spread across patients, and T for the smallest
  and largest meals of the generator (Ra is nonlinear in the meal size), are
  reported but choose nothing. These values use simulator states that no real
  device has; on real data, published values for insulin action and carbohydrate
  absorption would take their place (see Limitations).

**Result (2026-12-19, `docs/time_constants.md`).** The medians over the 30
patients are T_insulin = 135.3 min and T_meal = 112.7 min (the median meal, 58 g),
so τ_COB = 110.2 min (α_C = 0.9556) and, for each of the two IOB stages,
α_I = 1 − 2Δt / T_insulin = 0.92609, i.e. τ_I = 65.1 min. (A single first-order
IOB would have had τ = 132.8 min, the value first written on 2026-12-19; T
itself is unchanged.) Across
patients, T_insulin ranges from 90.2 min (child#003) to 216.4 min (adult#001) and
T_meal from 76.4 min (child#009) to 183.5 min (adult#008), a factor of about 2.4
for both. The meal size matters little: for the smallest (1 g) and the largest
(117 g) meal of the generator, T_meal shifts by −5.3 to −6.0 min and by +5.9 to
+7.6 min respectively, depending on the patient. Boluses of 1 U and 5 U gave
the same T (relative tolerance 10⁻⁶). Both τ are Tier 2 constants, common to all
patients and predictors, and are frozen with `protocol-freeze`.

### Prediction origins

Predictions are made from every 5-minute sample of the test window whose full
2-hour horizon (24 steps) lies inside the test window: 7 · 288 − 24 = 1992 origins
per patient and replicate. The history before an origin may reach into the embargo
day, since a real device would have those past measurements; it is never used for
training.

On the validation day (Stage 5), a configuration is scored from every origin k of
the day whose 60-minute target k + 12 is still in the day: 288 − 12 = 276 origins.
Their history may reach into the days before. The model being scored is trained on
the first d − 1 days of the window only, so all its training targets fall before
the validation day.

### Preprocessing

Everything learned from data (normalization, regularization, ARX orders, SVD
truncation rank) is fitted on the d training days only and then applied unchanged
elsewhere. Normalization uses one scaler per physical signal (glucose, insulin,
carbohydrates, IOB, COB, and IOB¹, which is propagated but is not a regressor),
applied identically to all lags of that signal: separate
scalers per lag would break the exact shift structure of the models (Stage 4).
A scaler is the mean and the standard deviation (with denominator n) of the signal
over every step of the window the model is fitted on, burn-in included: the d
training days for the final model, the first d − 1 of them for tuning. A signal
that is constant or not finite in the window is an error, not a special case.
Hyperparameters are selected by RMSE at 60 minutes against CGM on the validation
day.

### Lockbox and development data

- An extra development replicate (seed 0), simulated in the same way, is used for
  all debugging and exploration. It is not part of the final analysis.
- The test days are kept in a separate file. `scripts/split_lockbox.py` splits
  every simulation file, right after the simulation and before any training code
  exists, into a training part (days 1–22, training and embargo) and a lockbox
  part (days 23–29); the 29-day originals stay in `data/raw/primary/` and are read
  by that script only. The script checks that the two parts rebuild the original
  exactly and that no test day repeats a training day, and records the SHA-256
  hash of every lockbox file in `docs/lockbox.sha256`.
- Training and tuning code read only the training part (`glukoop.data.load_train`);
  the whole series of the development replicate is read by `load_development`,
  which refuses any other replicate. Only the final evaluation opens the lockbox
  (`open_lockbox`): it refuses to run before `protocol-freeze`, with a modified
  tree, for the development replicate, or for a file whose hash does not match,
  and it writes the opening to `docs/lockbox_access.log` before reading any data.
  A second opening is refused: the final log must show exactly one.
- Automated tests check that training and test indices are disjoint, at least 288
  steps apart; that the scaler was fitted on training indices only; and that no
  test day is identical to a training day.

## Stage 4: Inputs and predictors

We now decide what information every predictor receives and how each one turns it
into a prediction. To put this into perspective, the predictors are students taking
the same exam: the questions and the curriculum are identical for everybody, and
only their way of solving differs. If one predictor received more information than
another, we could not tell whether it won thanks to its method or thanks to its
information.

### Common inputs

At time k, every predictor receives the same state x_k, built only from data up to
k (Stage 3):

- glucose lags: g_k, g_{k−1}, …, g_{k−p+1};
- strictly past inputs: insulin and carbohydrates u_{k−1}, …, u_{k−q+1};
- insulin on board (IOB_k) and carbohydrates on board (COB_k), computed from inputs
  up to k − 1 with fixed filters (Stage 3) whose time constants are set before
  any model is fitted.

The current input u_k = (i_k, c_k) is not part of x_k: it enters exactly once,
through the input term of each model. Putting u_k both in x_k and in the input term
would duplicate the same column in the regression (exact collinearity). This
convention matches the `simglucose` loop: at step k the device observes g_k, the
input u_k is applied, and the patient moves to g_{k+1}.

In the code (`glukoop/predictor_inputs.py`), the state and the input are the vectors

    x_k = [1, g_{k−p+1}, …, g_k, i_{k−q+1}, …, i_{k−1}, c_{k−q+1}, …, c_{k−1}, IOB_k, COB_k]
    u_k = [i_k, c_k]

of dimension 1 + p + 2(q − 1) + 2, each block running from the oldest sample to the
newest; the shift rows of Stage 4 are written for this order. Here g is the CGM
signal, i the insulin above basal and c the announced carbohydrates of the
information level (Stage 3). The first usable origin of a window is max(p, q) − 1
steps after its start, so that no lag reaches before the window, and the target of
origin k is g_{k+1}. The first IOB stage, IOB¹_k, is not a regressor: it is part
of the propagated state only, so that IOB can be propagated exactly over the
horizon (Structure of the lifted model). The builder only indexes the series: the caller standardizes
them first, with the scalers of the fit (Stage 3, Preprocessing).

### Predictors

0. **Persistence.** ĝ_{k+j} = g_k. Any useful model must beat it.
1. **ARX.** g_{k+1} = a_0 + Σ a_i g_{k−i} + Σ b_iᵀ u_{k−i}, fitted by ridge
   regression on raw input lags.
2. **ARX + IOB/COB.** The same equation, with IOB_k and COB_k as extra regressors.
3. **Koopman (structured EDMD).** The state is lifted into a dictionary
   z = ψ(x) = [x ; ψ_nl(x)], where x contains the constant 1, the glucose lags,
   the input lags, IOB and COB, and ψ_nl contains the quadratic monomials of
   (g_k, IOB_k, COB_k). The lifted state evolves linearly, z_{k+1} = A z_k + B u_k,
   and ĝ = C z, where C selects g from z.
4. **DMDc (classic, external baseline).** x_{k+1} = A x_k + B u_k on the delay
   state, with [A B] = X′ [X; U]⁺, where the pseudoinverse is computed by an SVD
   truncated at rank r, as published by Proctor et al. It is evaluated as the
   method is used in the literature: the truncation acts on the whole of [A B],
   including the rows that only shift lags. There is one truncation, on
   Ω = [X; U]. The second projection of Proctor et al., on the basis of X′, only
   serves the reduced model of the dynamic modes and is not applied. The full rank
   is the numerical rank of Ω (singular values above s_max · max(dim Ω) · ε, with ε
   the float64 precision), and a fraction f of it gives r = max(1, round(f · full
   rank)), a half rounding to the even integer. If the cut falls among equal singular
   values (relative gap below 10⁻⁸), the whole group is kept: inside it the basis is
   arbitrary and the model would depend on rounding errors. The constant is a row like any
   other, so after a truncation its learned row is no longer exactly 1 ← 1; this is
   how the method behaves, and A[0, 0] is reported.

The quadratic terms are physiologically motivated: insulin action depends on the
product of glucose and active insulin, which is exactly the nonlinearity of the
classic minimal model of glucose kinetics.

### Structure of the lifted model

Most rows of A and B are known exactly and are never estimated:

- **Shift rows.** Each lag moves one step back (g_{k−1} ← g_k, u_{k−1} ← u_k, …):
  a 1 in the corresponding position, 0 elsewhere.
- **Filter rows.** IOB¹_{k+1} = α_I IOB¹_k + β_I i_k, IOB_{k+1} = α_I IOB_k +
  β_I IOB¹_k and COB_{k+1} = α_C COB_k + β_C c_k, with β = 1 − α and the frozen
  constants. The propagated state of every model that uses IOB therefore carries
  IOB¹_k as one extra coordinate, with a coefficient of exactly 0 in every learned
  row; it is never a regressor. Since the models work on normalized signals
  (ṽ = (v − μ_v) / σ_v, with one scaler per series, IOB¹ included), these rows are
  written in normalized coordinates, e.g.

      IÕB_{k+1} = α_I IÕB_k + (β_I σ_IOB¹ / σ_IOB) IÕB¹_k + ((α_I − 1) μ_IOB + β_I μ_IOB¹) / σ_IOB · 1

  The pole is unchanged, the input coefficient is rescaled, and the offset falls
  on the column of the constant 1. The rows of IOB¹ (input ĩ_k) and COB (input c̃_k)
  have the same form. A unit test checks that propagating in normalized
  coordinates and denormalizing reproduces the physical filters to machine
  precision.
- **Constant row.** 1 ← 1.

Only two groups of rows are learned from data, by ridge regression with the same
penalty λn: the glucose row g_{k+1}, and the 6 rows of the quadratic observables
ψ_nl(x_{k+1}), which are not exact linear functions of (z_k, u_k) because the
dictionary is not Koopman-invariant. The intercept (the coefficient of the
constant 1) is never penalized, in any model.

The 6 quadratic observables are standardized separately, on the training days,
after being built from the normalized (g̃_k, IÕB_k, CÕB_k). Products of
standardized signals are not standardized themselves: COB is zero most of the day
with sharp peaks at meals, so CÕB_k² has a nonzero mean and a variance far above 1.
Since the ridge penalty is not invariant to column scale, unscaled quadratic
columns would be penalized unequally. Standardizing them also improves the
conditioning of the data matrix, and it leaves the nesting below unchanged, since
the linear columns keep exactly the same scaling as in ARX + IOB/COB.

Fitting all rows jointly would be wrong: the ridge penalty cannot tell a known
coefficient from an uncertain one, so it would shrink the exact shift and filter
coefficients, making the model forget its own lags and damp IOB/COB within a few
steps. The structured fit avoids this and has three consequences:

1. Propagation stays purely linear, z_{k+1} = A z_k + B u_k, with no re-lifting,
   as required by the follow-up MPC (Korda and Mezić).
2. The spectrum of A is interpretable: the filter poles α_I (twice) and α_C, the poles at
   the origin of the input delay registers, the eigenvalue 1 of the constant, and
   the poles learned from the patient's data.
3. The nesting below holds exactly, over the whole 24-step trajectory.

The double pole α_I of the IOB cascade is defective (a Jordan block of size 2), so
its two computed eigenvalues split by about the square root of the rounding error,
around 10⁻⁸. The spectrum test compares them with α_I at a tolerance of 10⁻⁶,
not at machine precision.

**Propagated state, as implemented (`glukoop/predictors.py`).** The state that is
iterated is z_k = [x_k, IOB¹_k], of dimension p + 2q + 2, in normalized
coordinates, with the input v_k = [ĩ_k, c̃_k]. ARX and ARX + IOB/COB share this
state, the exact rows and the code of the fit; they differ only in the columns the
regression may use. For ARX, the coefficients of IOB and COB in the glucose row are
exactly 0, so it is nested in ARX + IOB/COB by construction. A is block triangular:
the constant, the filters and the input registers do not depend on glucose. The
spectrum is therefore read block by block, never from the eigenvalues of the whole
of A, because the zeros of the registers are defective as well. For each fit we
report the largest modulus of the learned poles (ρ_g, the roots of the AR
polynomial), since the spectral radius of A is never below 1 (the constant), and
the effective degrees of freedom and the condition number of the regression.

**Lifted state, as implemented (`glukoop/edmd.py`).** EDMD iterates [z_k, ψ_k], of
dimension p + 2q + 8, where ψ_k holds the six standardized products in the order
g̃², g̃·IÕB, g̃·CÕB, IÕB², IÕB·CÕB, CÕB², with IOB the output of the cascade. The
seven learned rows come from one ridge regression with seven targets, on x_k without
the constant, ψ_k and u_k, with the same λn. The exact rows are those of
ARX + IOB/COB, with 0 on ψ. ψ is computed from data only at the origin; over the
horizon it follows its learned rows. For each fit we report, besides the
quantities above, the closure residual of each observable, 1 − R² of its row on the
fit rows (near 0 means almost closed), and ρ_M, the largest modulus of the learned
eigenvalues, those of the block of A on the glucose lags and ψ. We also count the
predictions outside [0, 1000] mg/dL. None of these diagnostics selects or changes a
model.

### Why the comparison is fair

The three main predictors are nested:

ARX ⊂ ARX + IOB/COB ⊂ structured EDMD

If the nonlinear coefficients in the glucose row of EDMD are set to zero, EDMD
produces exactly the same 24-step trajectory as ARX + IOB/COB. On training data, at
the same λ, EDMD can therefore never have a higher penalized loss. On test data,
the question becomes a clean bias–variance trade-off: do the extra dimensions
reduce bias more than they add variance, given d days of data? This is exactly
what the learning curve over d measures.

### Ablation ladder

ARX (raw inputs) → ARX + IOB/COB → structured EDMD

Each step adds exactly one ingredient (the derived features, then the
nonlinearity), so any gain can be attributed to it. Classic DMDc stands outside
the ladder, as a published baseline.

### Multi-step prediction and stability

- Predictions up to 2 hours (24 steps) are obtained by iterating each model. For
  EDMD, the lifted state is propagated linearly, without re-lifting at each step,
  as in the Koopman-based MPC framework of Korda and Mezić; this is the form the
  follow-up MPC controller will use.
- The first step uses the real input u_k. Every later step uses the assumed input,
  zero insulin above basal and zero carbohydrates, which in normalized coordinates
  is (0 − μ) / σ, not 0.
- Predictions are never clipped or replaced. A prediction that is not finite gives
  an RMSE of +∞ at that horizon (Stage 5, Selection rule).
- No post-hoc stabilization: a model whose spectral radius exceeds 1 is reported
  and evaluated as it is.
- The neural Koopman model (learned observables, PyTorch) is an optional extension
  and is not part of the primary analysis.

### Design choices

- **Small dictionary.** The nonlinear part of the dictionary contains only the
  quadratic monomials of (g_k, IOB_k, COB_k). A larger dictionary might predict
  better, but with only a few hundred samples per patient it would add variance and
  worsen conditioning: if EDMD then lost, we could not tell whether the Koopman idea
  or the dictionary had failed. Following the guiding principle, we keep the
  dictionary whose results have a single interpretation.
- **IOB/COB time constants.** They are fixed before the test data are opened and
  are the same for every predictor. In SCSS, a sensitivity analysis (time
  constants varied by ±50%) checks whether the conclusions depend on their exact
  values.

## Stage 5: Hyperparameter tuning

Every predictor chooses its configuration (lags, regularization) on the validation
day, before seeing any test data. To put this into perspective, this is the time the
students get to study before the exam: everybody gets the same amount. If one model
were allowed to try many more configurations than another, it could win simply by
having had more attempts.

### Equal budget

Every predictor except persistence gets exactly 36 configurations: the same 9
combinations of shared lags, times 4 values of one model-specific regularization
knob.

| Hyperparameter        | Values                            | Used by         |
|-----------------------|-----------------------------------|-----------------|
| Glucose lags p        | 3, 6, 12 (15, 30, 60 min)         | ARX, DMDc, EDMD |
| Input lags q          | 6, 12, 24 (30 min, 1 h, 2 h)      | ARX, DMDc, EDMD |
| Ridge λ               | 10⁻⁴, 10⁻², 1, 10²                | ARX, EDMD       |
| SVD truncation rank r | 25%, 50%, 75%, 100% of full rank  | DMDc            |

The ridge penalty is scaled by the number of training samples n
(‖Y − ΘZ‖² + λ n ‖Θ‖²), so that a given λ means the same amount of regularization
for every training length d. Without this scaling, the same λ would regularize
3 days of data much more strongly than 21, distorting the learning curve.

### Selection rule

- Configurations are selected separately for each patient, replicate and training
  length d, by RMSE at 60 minutes against CGM on the validation day (multi-step,
  iterated predictions, as in Stage 4). The selected configuration is then refitted
  on all d days.
- Ties (exactly equal scores) are broken in favor of the simpler configuration:
  smaller p + q, then smaller p, then stronger regularization (larger λ, or smaller
  rank fraction for DMDc).
- A configuration whose validation predictions are not finite is scored as +∞. If
  every configuration of a model fails, the model is recorded as failed for that
  case: failures are counted and reported, never excluded.
- As a diagnostic, we report how often the selected value lies at the edge of its
  grid. The grid is not changed after the official runs.
- At d = 3, the configuration is chosen with a model trained on only 2 days, which
  favors simple configurations (see Limitations).

### What is frozen, and when

The development replicate (seed 0) is not independent of the official replicates:
it uses the same 30 patients with different meals, and the difference between
models is dominated by between-patient variation. Looking at the Koopman-versus-
linear contrast on seed 0 would therefore reveal most of the official result.
Decisions are split into two tiers accordingly.

**Tier 1: inferential decisions, frozen blind, before any model code is written.**

- **The primary analysis:** UVA/Padova S2008 (`simglucose`), level 0, noise ×1,
  all 30 patients, official replicates 1–5. Every other simulator, level, noise
  level, metric, horizon or pair of predictors is secondary.
- **The primary endpoint:** RMSE at 60 minutes against G_p, structured EDMD versus
  ARX + IOB/COB, at each training length d ∈ {3, 7, 14, 21}.
- **The effect measure:** the relative difference per patient,
  δ_i = (RMSE_EDMD,i − RMSE_base,i) / RMSE_base,i, where each RMSE is first
  averaged over the patient's replicates. Negative δ_i means EDMD is better.
  Working on δ_i keeps patients with small and large errors (children versus
  adults) on the same scale.
- **Failed models.** A model fails for a patient and replicate if every tuning
  configuration failed or if a prediction at the scored horizon is not finite, so
  its RMSE does not exist. Nobody is excluded for it. If EDMD fails in at least one
  replicate and the baseline in none, δ_i takes the worst rank, a very large
  positive value; if only the baseline fails, a very large negative one; if both
  fail, δ_i = 0. In the code the large values are ±(10⁶ + i), with i the index of
  the patient, so that they are not tied. A zero is dropped by the signed-rank test
  against 0 but counts as "within the margin" in the equivalence test, so the
  number of failures of each model is always reported next to the result. The same
  rule applies to every secondary comparison.
- **Statistical versus clinical superiority.** In simulation, the variability
  between patients is small, so with 30 patients and 5 replicates even a 1%
  improvement can be statistically significant. The research question asks when
  Koopman is worth using, not when it is better by any measurable amount, so two
  kinds of superiority are defined, with the same margin of 5% as the equivalence
  test below:
  - **Clinical superiority (primary).** For each d, a one-sided Wilcoxon
    signed-rank test of H0: pseudomedian(δ_i) ≥ −0.05 against
    H1: pseudomedian(δ_i) < −0.05 (the test on δ_i + 0.05 < 0), at level
    α = 0.025. EDMD is clinically superior at d if the Holm-adjusted p-value is
    below α: it is better by at least 5%.
  - **Statistical superiority (secondary).** For each d, a two-sided Wilcoxon
    signed-rank test on δ_i against 0, at level α = 0.05. EDMD is statistically
    superior at d if the Holm-adjusted p-value is below α and the Hodges–Lehmann
    estimate of δ_i is negative; it is inferior if the p-value is below α and the
    estimate is positive.
  - Every test comes with the Hodges–Lehmann estimate of δ_i (the median of the
    Walsh averages (δ_i + δ_j) / 2, i ≤ j) and its 95% confidence interval,
    obtained by inverting the Wilcoxon signed-rank test (order statistics of the
    Walsh averages, from the exact null distribution). Test, estimate and interval
    therefore all refer to the same quantity, the pseudomedian of δ_i; a bootstrap
    interval for the ordinary median would not. Before Holm adjustment, the
    interval agrees with the tests: its upper bound is below −0.05 exactly when the
    one-sided clinical test rejects at 0.025, and it excludes 0 exactly when the
    two-sided test rejects at 0.05. The decisions are made by the Holm-adjusted
    tests; the interval describes the size of the effect.
- **The families for multiple comparisons:** three families of four tests, one
  test per d, each corrected with Holm: the clinical superiority tests (primary),
  the statistical superiority tests, and the equivalence tests below.
- **The thresholds.** Both are defined the same way, as the smallest
  d ∈ {3, 7, 14, 21} such that the property holds at d and at every larger d in the
  grid:
  - **d_clin (primary, the answer to the research question):** the threshold for
    clinical superiority, i.e. from how many days EDMD is better by at least 5%.
  - **d_stat (secondary):** the threshold for statistical superiority, i.e. from
    how many days EDMD is better by any detectable amount.

  If d_clin does not exist, the answer is "not within 21 days", and the
  equivalence test at d = 21 decides between "linear predictors are sufficient"
  (equivalence shown) and "inconclusive" (equivalence not shown). Any d at which
  EDMD is inferior is reported as such.
- **Reading the tests together.** At each d, the result is reported in one of
  these categories, decided by the Holm-adjusted tests above:

  | Clinical superiority | Statistical superiority | Equivalence | Reported as                      |
  |----------------------|-------------------------|-------------|----------------------------------|
  | yes                  | yes                     | no          | better by at least 5%            |
  | no                   | yes                     | yes         | better, but by less than 5%      |
  | no                   | yes                     | no          | better, size of the gain unclear |
  | no                   | no                      | yes         | equivalent within 5%             |
  | no                   | inferior                | any         | worse                            |
  | no                   | no                      | no          | inconclusive                     |

- **The equivalence margin:** 5% of the RMSE of ARX + IOB/COB, per patient, which on the
  relative scale is simply δ_i ∈ (−0.05, +0.05). Equivalence (TOST) is tested with
  two one-sided Wilcoxon signed-rank tests, on δ_i + 0.05 > 0 and on
  δ_i − 0.05 < 0, each at level α = 0.05. TOST is an intersection–union test, so the pair
  needs no multiplicity correction of its own; its p-value is the larger of the two,
  and that p-value enters the Holm correction across the four d. Like every Wilcoxon
  test, it is a statement about the pseudomedian of δ_i, not its mean. The margin's
  scale comes from the data, without anyone having to look at the contrast to
  choose it.
- **Secondary results** (other metrics, horizons, predictors, simulators, levels and
  noise levels) are reported with the same effect measure, test and Holm correction
  across d, but no conclusion about the research question is drawn from them.
- **The pre-registered secondary analyses of Stage 7** (conformal prediction
  intervals, oracle predictor), exactly as written there.

**Tier 2: operational parameters, calibrated on seed 0, before the freeze.**
None of them involves the comparison between models.

- The grid above and the IOB/COB time constants (chosen once, common to all
  predictors).
- How often insulin and carbohydrates are collinear in the data. On seed 0, the
  bolus of a meal comes one step after it, and the correlation between i_{k+1} and
  c_k over the d-day window has a median of 0.97 over the 30 patients at every d
  (range 0.82–1.00). It is exact, i.e. the data matrix is singular, for 2 of the 30
  patients at d = 3 (adolescent#006 and adult#007) and for none at d ≥ 7.
- The rules of the event error rate (SCSS), set by counting hypoglycemic episodes
  in G_p, without any model. They are fixed before the SCSS lockbox is opened, not
  before `protocol-freeze`: nothing in the DPP uses them.
- The operational setup of the Hovorka simulation (SCSS).

**Rule for seed 0:** anything may be looked at, except the difference between
Koopman and the linear models, until Tier 1 is frozen. Once Tier 1 is frozen, the
code, including EDMD, is developed and debugged on seed 0; nothing seen then can
influence an inferential decision.

Tier 1 is frozen by the git tag `tier1-freeze`, which dates it and cannot be moved
without the change being visible. The amendment of 2026-12-08 (hypoglycemia
treatment at level 0), made before any predictor existed, is frozen by
`tier1-freeze-v2`. Tier 2 is frozen by a second tag,
`protocol-freeze`, before any official replicate is used by any model; the
simulation itself depends on no Tier 2 parameter. From that point on, nothing in
Stages 1–5 changes.

## Stage 6: Final evaluation

Each phase has its own lockbox (see Scope and phases): the test files of the
conditions run in that phase. Each lockbox is opened once, by a single script,
after everything before it is frozen; the log must show exactly one opening per
lockbox.

### Preconditions

- Tier 1 and Tier 2 are frozen, and the commit hashes of both freeze tags are
  recorded.
- All unit tests pass: steady state of the 30 patients, source hashes, reproduction
  from identical seeds (bit-identical in the same environment), EDMD recovering the known eigenvalues of a system with a
  finite Koopman representation, the nesting test (EDMD with zero nonlinear
  coefficients reproduces ARX + IOB/COB over 24 steps), the normalized-filter test,
  and the split and scaler checks of Stage 3.
- Three harness checks pass. The null test and the permutation test were defined
  here before they were run; the positive control was redefined after its first
  version failed (see the amendments):
  - **Null test** (`scripts/harness_checks.py`). 30 synthetic patients with purely
    linear dynamics, g_{k+1} = g_k + a (120 − g_k) + m COB_k − s IOB_k + e_k, with
    random a, m, s, meals and boluses per patient, e_k ~ N(0, 2²) mg/dL, 29 days,
    one replicate, a fixed seed. They go through the code of the evaluation:
    tuning, refit, prediction from the test origins and the primary analysis. It
    passes if EDMD is superior, statistically or clinically, at no d, over all
    test origins and over the quiet ones defined below. Being worse is allowed:
    without a nonlinearity, the extra terms only cost variance.
  - **Positive control** (same script). The same system with insulin action
    proportional to glucose, s IOB_k g_k / 120. It passes if EDMD is statistically
    superior at d = 21 over the quiet origins: those with no meal and no bolus in
    the steps k + 1 … k + 11, i.e. in the scored hour, apart from the known input of
    step k. Over all origins the result is printed, without a criterion. The null
    test guards against a false positive of the pipeline, this one against a false
    negative.
  - **Permutation test** (`scripts/analyze.py --rehearsal`, on seed 0). The
    predictions of the test origins are permuted among the origins with a fixed
    seed, so that every target receives the prediction of another origin. For each
    of the two models of the primary endpoint and at each d, it passes if the RMSE
    at 60 minutes against G_p rises for all 30 patients and the median rise is at
    least 50%. The ratios are printed pooled over the two models, because printed
    apart they would reveal the contrast.
- A full rehearsal on seed 0 passes: the evaluation script runs end to end with
  the same code, and only the sources of the data differ. Its contrast between
  models is written to a file that is not opened before `protocol-freeze`.
- The official replicates (1–5) are simulated.

### Procedure

For every simulator, fidelity level and noise level of the phase, and every
patient, replicate, training length d and predictor, the script fits the model with the configuration selected
in Stage 5 and predicts from every test origin over the full 2-hour horizon. It
stores the raw predictions together with the three glucose signals (G_p, G_sc,
CGM), the selected configuration, the seeds and the freeze commit hash. Model
failures are stored as failures.

The order matters. Tuning and refitting are done for every case, from the training
parts only, and the final models are on disk before the lockbox is opened. Right
after the opening, and before any prediction, the six recorded signals of every
file are saved over the whole 29 days: G_p, G_sc and CGM are the truth, and
insulin, carbohydrates and rescue are needed to compute the predictors' inputs
again.

Stage 7 reads only these stored predictions: no model is refitted after the lockbox
is opened.

### If a bug is found after the opening

The bug is fixed, the fix is logged in the protocol amendments, and the whole
evaluation is rerun. The corrected results are the primary ones; the amendment and
the difference it made are reported. The rerun, like a restart after a crash, reads
the signals saved at the opening (`scripts/evaluate.py --resume`): there is no
second opening of the lockbox.

## Stage 7: Metrics and statistical analysis

### Ground truth

Predictions are scored against the true glucose, which only a simulation can
provide. Since sensor noise at time k+h is approximately independent of what a
predictor knows at time k,

    MSE against CGM ≈ MSE against G_sc + σ²(sensor noise)

The noise adds the same constant to every model and shrinks the relative
differences between them. For example, true MSEs of 100 and 150 (a 33% gap) become
200 and 250 against CGM (a 20% gap) when the noise variance is 100. Scoring against
the truth reveals differences that scoring against CGM hides.

- **Primary metric:** RMSE at 60 minutes against plasma glucose G_p.
- **Secondary metric:** the same RMSE against CGM, for comparability with studies
  on real data, where only CGM exists.
- **Secondary comparisons (DPP).** The complete list, each with the effect measure,
  the three families of tests and the Holm correction of the primary endpoint:
  EDMD versus ARX + IOB/COB at 30 and at 120 minutes against G_p, and at 60 minutes
  against CGM and against G_sc; at 60 minutes against G_p, EDMD versus ARX, versus
  DMDc and versus persistence. None of them answers the research question.
- **Quiet origins (DPP, secondary).** EDMD versus ARX + IOB/COB at 60 minutes against
  G_p, with the same models and predictions, only over the test origins k that have
  no input in the steps k + 1 … k + 11: meal carbohydrates 0, rescue carbohydrates 0
  and insulin above basal at most 10⁻⁶ U in each of them. The input of step k itself
  is allowed, since the predictors know it. The RMSE is computed per patient and
  replicate over its quiet origins; everything after that (mean over replicates, δ,
  the three families of tests, Holm, d_clin and d_stat) is as in the primary
  endpoint. The number of quiet origins and their share of the squared error are
  reported. It separates "no gain" from "a gain hidden by meals nobody knows"; it
  does not replace the primary result, whatever it shows. It needs only the saved
  signals and predictions.
- **Error decomposition:** comparing the scores against CGM, G_sc and G_p separates
  the share of the error due to sensor noise (CGM → G_sc) from the share due to the
  physiological delay (G_sc → G_p).
- **Information horizon.** Predictors see only CGM, which lags plasma glucose by
  the subcutaneous time constant 1/k_sc (7–20 minutes across the 30 patients). At
  the 60-minute primary horizon, a predictor therefore estimates G_p about
  67–80 minutes after its last direct information about it. This makes the task
  harder for every predictor alike, so the comparison stays fair, and it is what a
  real device faces. Part of every model's error comes from the sensor, not from
  the model; the error decomposition above measures that part.
- **Event error rate (SCSS):** an event-level metric modeled on the word error rate used
  in speech recognition, (S + D + I) / N, computed on G_p. A deletion is a real
  hypoglycemia the predictor missed, an insertion is a false alarm, a substitution
  is an event of the wrong type or predicted too late, and N is the number of real
  events.

### Descriptive analyses of the errors

These are computed after the lockbox is opened and never feed back into any model.
A fit on test data may describe the errors; it may never correct the predictions.
Unless stated otherwise, each is computed at 60 minutes against G_p, for each d,
model and patient, over the test origins of the five replicates together, and is
reported as the median and the range over the 30 patients.

- **Calibration:** the regression G_p = α + β · ĝ. Ideally β = 1 and α = 0; β > 1
  means the predictions are too smooth (they underestimate peaks and dips), α ≠ 0
  means a systematic bias. Ordinary least squares, one fit per patient.
- **Bland–Altman analysis:** the error as a function of the glucose level, with
  limits of agreement μ ± 1.96σ, to check whether errors grow in the hypoglycemic
  range. μ and σ are the mean and the standard deviation of ĝ − G_p, over all
  origins and within the bands of the true G_p at the target: below 70, 70–180,
  above 180 up to 250, above 250 mg/dL.
- **Time lag:** the lag that maximizes the cross-correlation between prediction and
  truth, i.e. how many minutes a predictor effectively runs behind: the ℓ, from 0
  to 24 steps, with the largest Pearson correlation between ĝ for time t and G_p at
  time t − ℓ. The correlation is computed within each replicate and averaged over
  the five.
- **Error decomposition.** As the mean squared errors add up and the RMSE do not,
  the shares are the differences MSE_CGM − MSE_Gsc (sensor noise) and
  MSE_Gsc − MSE_Gp (physiological delay), next to the three RMSE.
- **Where EDMD gains or loses.** For each patient, the test origins are grouped by
  the CGM value at the origin (below 70, 70–180, 180–250, above 250 mg/dL) and by
  the tertile of IOB_k among that patient's test origins. In each cell we report
  the median over patients of the difference RMSE_EDMD − RMSE_ARX+IOB/COB at
  60 minutes against G_p, with the number of origins behind it. Cells with fewer
  than 50 origins for a patient are left out for that patient. The origins of the
  five replicates are taken together, also for the tertiles, and the bands are
  those of the Bland–Altman analysis. No test is run on
  this map; it describes where in the state space the primary result comes from.
  The structure of S2008 predicts any gain in the cells of high glucose and high
  IOB, where insulin action scales with glucose; this prediction is written here
  before any EDMD has been run.

### Physiological consistency

A model can predict well in open loop and still be useless for control if its
response to an input has the wrong sign. For every linear model in lifted
coordinates, the impulse response h_j = C A^{j−1} B (j = 1, …, 24) is computed
directly from (A, B, C), and we report the share of patients for which insulin
lowers glucose and carbohydrates raise it. The sign is that of the sum
h_1 + … + h_24, taken separately for insulin and for carbohydrates, and the share is
the percentage of the 150 cases (30 patients, 5 replicates) at each d, for each of
the four fitted models.

This check matters specifically in our data: under `BBController`, every meal bolus
equals carbs / CR, so the insulin and carbohydrate columns are almost collinear.
Only correction boluses, basal insulin and the rescue carbohydrates (which carry no
bolus) break the collinearity, and the carbohydrate-counting errors of level 1
break it further. The net effect of a meal
with its bolus is identifiable; the separate effects of insulin and carbohydrates
are poorly identifiable, and a model may even learn that insulin raises glucose.
This does not hurt open-loop prediction under the same therapy, but it would break
the follow-up MPC, which changes insulin independently of meals.

### Pre-registered secondary analyses (SCSS)

Both analyses are fixed here, before any result exists; neither enters the primary
analysis or the thresholds d_clin and d_stat.

**Prediction intervals (split conformal).** For every predictor, case and horizon
h ∈ {30, 60, 120} minutes:

- The calibration set is the validation day. The model is the one fitted on the
  first d − 1 days with the selected configuration (the fit already used for
  tuning), so the calibration residuals are out of sample.
- The score is |CGM_{k+h} − ĝ_{k+h}|, against CGM, the only signal a device has.
  With n calibration origins, the half-width q is the ⌈(n + 1) · 0.9⌉-th smallest
  score; the interval at a test origin is ĝ_{k+h} ± q, with nominal coverage 90%.
  The interval is applied, unchanged, to the predictions of the model refitted on
  all d days.
- We report the empirical coverage against CGM (what the method targets) and
  against G_p, and the mean width. The widths of EDMD and ARX + IOB/COB are
  compared with the same effect measure and test as the primary analysis, on the
  relative width difference per patient, Holm-corrected across d.
- Coverage is checked, not assumed: residuals are autocorrelated, the test week
  follows the calibration day, and the refitted model differs slightly from the
  calibrated one, so exchangeability holds only approximately. At d = 3, the
  calibration model is trained on 2 days.

**Oracle predictor.** At each test origin, the UVA/Padova model of the patient,
with its true parameters, starts from the true simulator state and is propagated
under the same assumed future inputs as every predictor (basal insulin, no new
meals). The true state is more than the state vector: `T1DPatient` also holds the
meal being eaten (`planned_meal`, `is_eating`, `_last_Qsto`, `_last_foodtaken`,
`_last_action`) and the integrator's state. The oracle therefore starts from a
complete copy of the `T1DPatient` object (`copy.deepcopy`), so a meal already
announced at k continues to be eaten, as it does in reality; the device knows that
meal from its announcement. A unit test checks that the copy and the original,
given the same inputs, produce identical trajectories. Its error against G_p comes
only from the unknown future meals and boluses, with no model or state error. It uses information no device has, so it is
a reference, never a competitor, and it enters no test. We report, for each
predictor, the share of the persistence-to-oracle gap it closes at 60 minutes:
(RMSE_persistence − RMSE_model) / (RMSE_persistence − RMSE_oracle). The oracle is
not a strict lower bound: a model could learn the typical timing of meals, which
the oracle ignores.

### Still to be fixed before the SCSS lockbox is opened

- The exact rules of the event error rate (SCSS, Tier 2, calibrated on seed 0): the
  hypoglycemia threshold (70 mg/dL), the minimum duration of an episode, the
  minimum separation between two episodes, and the time tolerance for matching a
  predicted event to a real one.

## Stage 8: Graphical interface

A desktop application (PyQt6, matplotlib) that shows saved results and decides
nothing. It fits no model, runs no test and changes no file.

- **Input.** The signals, the final models and `results.json` of the official
  evaluation, or a copy of a few of them (`demo/`). The forecasts are computed again
  from the saved models; a test checks that they equal those of Stage 6.
- **Forecast.** For a patient, a replicate, a training length d and up to three
  models: the measured and the true glucose, the 2-hour forecast from a chosen moment,
  meals, insulin and the error at one horizon. The replay moves that moment through the
  test days. What happens later is hidden unless the user asks for it.
- **Parameters and eigenvalues.** What the tuning chose and what the fit learned, for
  every d. They describe one patient and one replicate, and the window says so.
- **Study results.** The primary comparison and the mean errors, as in Stage 7.

## Limitations

Known in advance, and reported with the results:

- **Tuning at d = 3.** Hyperparameters are chosen on the last training day, so at
  d = 3 the selection uses a model trained on only 2 days, which favors simple
  configurations (few lags, strong regularization). The rule is the same for every
  predictor, so the comparison stays fair, but the d = 3 results may understate
  what a richer model could do with 3 days of data.
- **Simulated eating.** Meals follow `simglucose`'s standard `RandomScenario`
  table for every patient: three main meals with probability 0.95 and mean sizes
  that do not depend on body weight (a 24 kg child and a 111 kg adult have the
  same mean dinner). Real eating is more irregular: skipped breakfasts, larger
  evening meals, small unannounced carbohydrates (a coffee with milk). Every meal
  is eaten at 5 g/min, whatever the food, and absorption does not depend on the
  glycemic index. We keep the standard setup for comparability with prior
  `simglucose` studies; since all predictors are evaluated on identical meal
  sequences, this limits external validity, not the fairness of the contrast.
- **Simulator.** S2008 has no counterregulation and was validated on single
  meals; we simulate 29 continuous days, as is common practice with `simglucose`.
  The meal boluses of `BBController` overshoot on net in all 30 patients, most of
  all in children, who need up to 95 g/day of rescue carbohydrates; child#008
  also reaches plasma glucose above the sensor's 600 mg/dL ceiling, which
  `BBController` corrects only at meals (`docs/simglucose_audit.md`). These are
  properties of the data-generating setup, shared by all predictors.
- **Phases.** SCSS is run after the DPP result is known. All SCSS analyses are fixed
  in this protocol beforehand, but the operational setup of the Hovorka simulation
  (Tier 2) is fixed later, with the DPP result already known.
- **Simulator-to-real transfer.** The training data, the test data and the ground
  truth all come from the same simulator (UVA/Padova S2008). A structured EDMD with
  a dictionary in (g, IOB, COB) can therefore recover part of the simulator's own
  structure (an "inverse crime"): randomizing meals and sensor noise randomizes the
  inputs, not the equations that generate the data. All predictors see identical
  data, so the contrast between them stays valid, but the result is conditional on
  the simulator and does not guarantee that the same ordering holds on real data.
  An exploratory check on real data is described in the README ("Related
  exploratory work"); it is not part of the pre-registered analysis.
- **Time constants from the simulator.** The IOB/COB time constants are matched to
  states of the simulator (insulin action, rate of appearance) that no real device
  measures. They are the same for every predictor, so the comparison stays fair,
  but on real data they would come from published values instead.
- **Filters start at the window.** With d days of data, the filters of IOB and COB
  start from zero at the first day of the window (Stage 3), so in its first hours
  they underestimate the reserve that was in fact active: after n steps the
  missing part falls below 5% after 5.25 h for IOB (two stages, α_I = 0.92609; the
  part left after n steps is α_I^(n−1) (α_I + n (1 − α_I))) and after 5.5 h for
  COB (α_C^n, τ = 110.2 min). That is about 7% and 8% of the window at d = 3, and
  about 1% at d = 21. This is what a device with only
  d days of records would compute, and it is identical for every predictor that
  uses IOB and COB, including both models of the primary endpoint; it does
  handicap ARX + IOB/COB and EDMD slightly against raw ARX at small d, since only
  the rows whose lags reach before the window are dropped.
- **Skewed differences.** The signed-rank test and its interval assume that δ is
  symmetric across patients. If it is strongly skewed, the error rates can go
  somewhat above their nominal levels. The distribution of δ is therefore shown
  for every d next to the result; the tests are not changed.

## Numerical conventions

These rules apply to all the code; they are also the checklist for code review.

1. **No normal equations.** Least-squares problems are never solved through
   (XᵀX)⁻¹Xᵀy, which squares the condition number: κ(XᵀX) = κ(X)². Glucose lags
   are almost collinear, so κ(X) is large, and squaring it would destroy most of
   the 16 significant digits of a float64. Least squares go through
   `np.linalg.lstsq` (SVD on X itself). Ridge regression is solved as the
   augmented least-squares problem [X ; √(λn) · D] θ ≈ [y ; 0], where D is the
   identity with a zero for the unpenalized intercept, or, equivalently, through
   the SVD of the centered data: with X_c = U diag(s) Vᵀ and y_c the columns and
   the target minus their means over the fit rows, β = V diag(s / (s² + λn)) Uᵀ y_c
   and the intercept is ȳ − x̄ᵀβ. The second form is the one used in the code,
   because a single SVD then serves the whole grid of λ; a unit test checks that
   it gives the same coefficients as the augmented problem.
2. **Integer time.** Time is always an integer step index k. Minutes and days are
   computed from it, never the other way round, so no data are ever indexed by a
   floating-point time.
3. **No float equality.** Floating-point results are compared with an explicit
   tolerance (`np.isclose`, `np.allclose`), and the reason for each tolerance is
   written next to it.
4. **Pinned environment.** Package versions are pinned in `requirements.txt`, so
   that results are reproducible bit for bit in the same environment.

## Official results

*Added after the opening. This section reports; it defines nothing.*

### Freeze and opening

| Item | Value |
|---|---|
| `tier1-freeze` | commit `0ba4995` |
| `tier1-freeze-v2` | commit `79578f0` |
| `protocol-freeze` | commit `90af9c1` |
| Opening of the DPP lockbox | 2026-12-23, once, recorded in `docs/lockbox_access.log` |
| Evaluation | 150 files (30 patients × 5 replicates), 1992 test origins each, 2 min 38 s, no restart |
| Failed models | 0 in the tuning, 0 at 60 minutes, for every model |

Before the freeze: 891 tests passed; the null test, the positive control (second
version) and the permutation test passed (RMSE × 1.34 at least, × 2.06 median); the
full rehearsal on seed 0 passed.

### Primary analysis

EDMD against ARX + IOB/COB, RMSE at 60 minutes against G_p. δ is the Hodges–Lehmann
estimate; negative means that EDMD is better. The p-values are Holm-adjusted over d.

| d | δ | 95% interval | p clinical | p statistical | p equivalence | Category |
|---|---|---|---|---|---|---|
| 3 | +0.003 | [−0.007; +0.013] | 1 | 0.76 | 1.6 × 10⁻⁵ | equivalent within 5% |
| 7 | −0.003 | [−0.014; +0.005] | 1 | 0.76 | 3.5 × 10⁻⁴ | equivalent within 5% |
| 14 | −0.006 | [−0.015; +0.000] | 1 | 0.21 | 3.5 × 10⁻⁴ | equivalent within 5% |
| 21 | −0.006 | [−0.016; +0.000] | 1 | 0.21 | 3.5 × 10⁻⁴ | equivalent within 5% |

**d_clin does not exist and d_stat does not exist.** By the rules of Stage 5, the
answer to the research question is "not within 21 days", and equivalence at d = 21
means that **linear predictors are sufficient** for this task.

Mean RMSE at 60 minutes against G_p, mg/dL:

| Model | d = 3 | 7 | 14 | 21 |
|---|---|---|---|---|
| Persistence | 45.11 | 45.11 | 45.11 | 45.11 |
| ARX | 28.65 | 28.22 | 28.11 | 27.94 |
| ARX + IOB/COB | 27.14 | 26.72 | 26.56 | 26.53 |
| EDMD | 27.12 | 26.34 | 26.11 | 26.04 |
| DMDc | 27.72 | 26.89 | 26.83 | 26.70 |

### Secondary comparisons

None of them answers the research question. Each cell gives δ and its 95% interval;
the category follows below the table.

| EDMD against | d = 3 | 7 | 14 | 21 | d_clin | d_stat |
|---|---|---|---|---|---|---|
| ARX + IOB/COB, 30 min, G_p | −0.003 [−0.022; +0.009] | −0.013 [−0.027; −0.003] | −0.016 [−0.027; −0.008] | −0.014 [−0.027; −0.008] | none | 7 |
| ARX + IOB/COB, 120 min, G_p | +0.003 [−0.006; +0.011] | −0.003 [−0.014; +0.007] | −0.005 [−0.016; +0.003] | −0.001 [−0.014; +0.005] | none | none |
| ARX + IOB/COB, 60 min, CGM | +0.007 [−0.005; +0.019] | −0.002 [−0.014; +0.007] | −0.005 [−0.016; +0.002] | −0.004 [−0.016; +0.002] | none | none |
| ARX + IOB/COB, 60 min, G_sc | +0.005 [−0.010; +0.022] | −0.006 [−0.022; +0.006] | −0.010 [−0.024; −0.001] | −0.010 [−0.027; −0.001] | none | none |
| ARX, 60 min, G_p | −0.048 [−0.077; −0.028] | −0.056 [−0.083; −0.037] | −0.066 [−0.089; −0.048] | −0.064 [−0.086; −0.047] | none | 3 |
| DMDc, 60 min, G_p | −0.021 [−0.048; −0.003] | −0.018 [−0.038; −0.003] | −0.021 [−0.055; −0.005] | −0.022 [−0.044; −0.005] | none | 3 |
| Persistence, 60 min, G_p | −0.385 [−0.413; −0.355] | −0.405 [−0.431; −0.376] | −0.414 [−0.439; −0.385] | −0.416 [−0.441; −0.386] | 3 | 3 |

Holm-adjusted p-values, in the order d = 3, 7, 14, 21:

| EDMD against | p clinical | p statistical | p equivalence |
|---|---|---|---|
| ARX + IOB/COB, 30 min, G_p | 1; 1; 1; 1 | 0.57; 0.037; 0.00046; 0.00028 | 0.00027; 0.0024; 0.0024; 0.0024 |
| ARX + IOB/COB, 120 min, G_p | 1; 1; 1; 1 | 1; 1; 0.88; 1 | 7.1e-08; 8.6e-07; 5e-05; 5e-05 |
| ARX + IOB/COB, 60 min, CGM | 1; 1; 1; 1 | 0.64; 0.64; 0.63; 0.64 | 4e-06; 0.00047; 0.00047; 0.00047 |
| ARX + IOB/COB, 60 min, G_sc | 1; 1; 1; 1 | 0.52; 0.52; 0.12; 0.12 | 5.4e-05; 0.0012; 0.0012; 0.0012 |
| ARX, 60 min, G_p | 0.57; 0.52; 0.16; 0.16 | 1.8e-05; 6.1e-07; 6.1e-07; 1.4e-07 | 1; 1; 1; 1 |
| DMDc, 60 min, G_p | 1; 1; 1; 1 | 0.033; 0.02; 0.019; 0.019 | 0.037; 0.012; 0.048; 0.037 |
| Persistence, 60 min, G_p | 3.7e-09 at every d | 7.5e-09 at every d | 1; 1; 1; 1 |

Categories: at 30 minutes, equivalent within 5% at d = 3 and better by less than 5%
from d = 7; at 120 minutes and at 60 minutes against CGM and G_sc, equivalent within 5%
at every d; against ARX, better with the size unclear at every d; against DMDc, better
by less than 5% at every d; against persistence, better by at least 5% at every d.

### Quiet origins

EDMD against ARX + IOB/COB, 60 minutes, G_p, only origins with no input in the steps
k + 1 … k + 11:

| d | δ | 95% interval | p clinical | p statistical | p equivalence | Category |
|---|---|---|---|---|---|---|
| 3 | −0.002 | [−0.028; +0.022] | 1 | 0.86 | 0.007 | equivalent within 5% |
| 7 | −0.024 | [−0.050; −0.003] | 1 | 0.05 | 0.075 | better, size of the gain unclear |
| 14 | −0.022 | [−0.057; −0.008] | 1 | 0.015 | 0.096 | better, size of the gain unclear |
| 21 | −0.023 | [−0.058; −0.008] | 1 | 0.0035 | 0.096 | better, size of the gain unclear |

d_clin does not exist; **d_stat = 7**. At d = 7 the p-value is 0.05 after rounding and
just below the limit before it.

| Over the quiet origins | d = 3 | 7 | 14 | 21 |
|---|---|---|---|---|
| Mean RMSE, EDMD (mg/dL) | 17.97 | 16.80 | 16.45 | 16.42 |
| Mean RMSE, ARX + IOB/COB | 18.11 | 17.55 | 17.28 | 17.28 |
| Share of the squared error, EDMD, median | 40.6% | 37.7% | 36.8% | 36.7% |
| Share of the squared error, ARX + IOB/COB, median | 39.2% | 37.5% | 38.0% | 38.0% |

Quiet origins per file: median 1594 of 1992, range 1349–1738.

### Descriptive analyses

Median over the 30 patients, at 60 minutes against G_p. The ranges and the other bands
are printed by `scripts/describe.py`.

| | d | Persistence | ARX | ARX + IOB/COB | EDMD | DMDc |
|---|---|---|---|---|---|---|
| Calibration, β | 3 | 0.45 | 0.85 | 0.85 | 0.85 | 0.82 |
| | 21 | 0.45 | 0.85 | 0.87 | 0.88 | 0.84 |
| Calibration, α (mg/dL) | 3 | 73 | 23 | 21 | 22 | 29 |
| | 21 | 73 | 21 | 19 | 18 | 24 |
| Bland–Altman, mean error (mg/dL) | 21 | 1 | −2 | −2 | −2 | −2 |
| … G_p below 70 | 21 | 40 | 30 | 25 | 25 | 24 |
| … G_p 70–180 | 21 | 6 | 0 | 1 | 0 | 0 |
| … G_p 180–250 | 21 | −38 | −22 | −19 | −18 | −17 |
| … G_p above 250 | 21 | −98 | −42 | −42 | −42 | −38 |
| Limits of agreement, half-width (mg/dL) | 21 | 72 | 49 | 45 | 43 | 43 |
| Time lag (min) | 21 | 70 | 30 | 25 | 25 | 25 |
| Share of MSE against CGM: sensor noise | 21 | 4% | 18% | 20% | 22% | 21% |
| … physiological delay | 21 | −24% | −37% | −36% | −38% | −38% |
| … error against G_p | 21 | 120% | 120% | 120% | 120% | 120% |

The shares are medians taken separately, so they need not add up to 100%. The delay is
negative because the models follow the CGM, on which they are fitted, more closely than
G_p.

RMSE of EDMD minus RMSE of ARX + IOB/COB, mg/dL (patients behind the cell):

| CGM at the origin | IOB tertile | d = 3 | 7 | 14 | 21 |
|---|---|---|---|---|---|
| below 70 | low | +1.16 (13) | +1.43 (13) | +0.54 (13) | +1.34 (13) |
| | middle | +0.20 (17) | +1.51 (17) | +0.94 (17) | +1.31 (17) |
| | high | −3.56 (7) | −3.92 (7) | −4.90 (7) | −4.86 (7) |
| 70–180 | low | +0.26 (30) | +0.07 (30) | +0.09 (30) | +0.02 (30) |
| | middle | +0.14 (30) | +0.03 (30) | −0.04 (30) | +0.06 (30) |
| | high | −0.27 (30) | −0.34 (30) | −0.36 (30) | −0.51 (30) |
| 180–250 | low | +0.40 (18) | −0.98 (18) | −1.14 (18) | −0.62 (18) |
| | middle | +0.70 (16) | −0.02 (16) | −0.37 (16) | −0.42 (16) |
| | high | −0.05 (26) | −0.44 (26) | −0.55 (26) | −0.92 (26) |
| above 250 | low | −0.93 (6) | −2.09 (6) | −3.17 (6) | −5.33 (6) |
| | middle | +1.81 (2) | −0.09 (2) | −0.20 (2) | −0.63 (2) |
| | high | −1.00 (11) | −2.13 (11) | −3.81 (11) | −3.46 (11) |

The gain predicted in Stage 7, at high glucose and high IOB, is there at every d, but it
is not the only one: EDMD gains as much at low glucose with high IOB.

Physiological consistency, percentage of the 150 cases with the right sign (insulin /
carbohydrates):

| Model | d = 3 | 7 | 14 | 21 |
|---|---|---|---|---|
| ARX | 69 / 97 | 81 / 99 | 87 / 100 | 88 / 100 |
| ARX + IOB/COB | 79 / 98 | 86 / 99 | 91 / 100 | 92 / 100 |
| EDMD | 78 / 97 | 85 / 99 | 89 / 100 | 91 / 100 |
| DMDc | 75 / 96 | 79 / 99 | 80 / 99 | 79 / 99 |

### Diagnostics of the fitted models

From `scripts/diagnostics.py`. Medians over the 150 models of each cell; the ranges are
printed by the script.

| | d | ARX | ARX + IOB/COB | EDMD | DMDc |
|---|---|---|---|---|---|
| Condition number | 3 | 204 | 186 | 182 | 183 |
| | 7 | 196 | 169 | 161 | 172 |
| | 14 | 197 | 165 | 157 | 169 |
| | 21 | 190 | 157 | 152 | 167 |
| Singular data matrices, of 150 | 3 | 13 | 13 | 13 | 12 |
| | 7 | 3 | 3 | 3 | 3 |
| | 14, 21 | 0 | 0 | 0 | 0 |
| Effective degrees of freedom (rank for DMDc) | 3 | 37.9 | 30.9 | 36.4 | 29 |
| | 21 | 49 | 39.4 | 49.2 | 39 |
| Largest pole (ρ_g, ρ_g, ρ_M, ρ_A) | 3 | 0.956 | 0.960 | 0.965 | 1.000 |
| | 21 | 0.963 | 0.964 | 0.970 | 1.000 |
| Models with it above 1, of 600 | all | 3 | 0 | 0 | 248 |
| Predictions outside [0, 1000], of 7,171,200 | 3 | 564 | 3494 | 1979 | 4811 |
| | 7 | 334 | 1951 | 965 | 3319 |
| | 14 | 278 | 2175 | 795 | 3748 |
| | 21 | 142 | 2224 | 651 | 3683 |

The pole of DMDc includes the constant, whose learned row is close to 1 ← 1; above 1 means
by less than 10⁻⁴ in every case.

Closure residual of EDMD, 1 − R² of one step, median:

| d | g² | g·IOB | g·COB | IOB² | IOB·COB | COB² |
|---|---|---|---|---|---|---|
| 3 | 0.026 | 0.010 | 0.066 | 0.002 | 0.014 | 0.034 |
| 7 | 0.024 | 0.011 | 0.072 | 0.003 | 0.017 | 0.039 |
| 14 | 0.025 | 0.012 | 0.078 | 0.003 | 0.018 | 0.041 |
| 21 | 0.027 | 0.011 | 0.082 | 0.003 | 0.019 | 0.042 |

The post hoc analysis of the horizon (amendment of 2026-12-24) is in section 4.7 of
`CONCLUSIONS.md`.

## Protocol amendments

Before the freeze, the protocol may change; every change is logged here. After the
freeze, any deviation is logged here and reported, never hidden.

| Date       | Change                                                                       |
|------------|------------------------------------------------------------------------------|
| 2026-12-01 | Initial protocol |
| 2026-12-05 | Parameter reference added (`docs/simglucose_parameters.md`); Stage 1b restricted to the 25 free parameters the simulator uses. |
| 2026-12-05 | Steady-state tolerance (10⁻³ mg/dL) and source hashes recorded (Stage 1); reproducibility claim restricted to the same environment (Stages 2, 6); numerical conventions added. |
| 2026-12-05 | Scope and phases added (DPP, SCSS, later); one lockbox per phase. Primary analysis fixed (UVA/Padova, level 0, noise ×1); α = 0.05; Holm families (four superiority tests, four TOST tests, one per d); threshold d* defined. Tier 1 frozen by the tag `tier1-freeze`. Computation plan (Stage 2). Pre-registered secondary analyses: conformal prediction intervals and oracle predictor (Stage 7). Limitations section. Protocol moved from `README.md` to `PROTOCOL.md`. |
| 2026-12-05 | Clinical superiority (δ_i < −0.05, one-sided Wilcoxon, α = 0.025) made primary, with threshold d_clin; statistical superiority kept as secondary, with threshold d_stat; three Holm families; table for reading the tests together (Stage 5). |
| 2026-12-05 | Confidence interval changed from a bootstrap interval for the median to the Hodges–Lehmann interval (inversion of the Wilcoxon test), consistent with the test and estimator (Stage 5). Oracle starts from a full copy of the `T1DPatient` object, including the meal in progress (Stage 7). |
| 2026-12-07 | Stage 2 corrected to what `simglucose` actually does (bolus timing, eating at 5 g/min); our own simulation loop and its departures from `simglucose` listed; recorded signals defined as instantaneous values from our loop; information horizon added to the ground truth (Stage 7); simulated eating added to the limitations; revised simulation setup added to later work. No change to the primary analysis. |
| 2026-12-08 | Hypoglycemia treatment added to level 0 (15-15 rule on CGM, rescue carbohydrates never bolused, recorded apart from meals, visible to predictors at level 0) and real-life hypoglycemia treatment to level 1, because without it plasma glucose reaches 0 mg/dL in S2008 under `BBController`. Decided on simulated glucose traces of the development replicate only; no predictor existed. Changes the definition of level 0 (Tier 1), so Tier 1 is re-frozen by `tier1-freeze-v2`. Also: bolus delay corrected to 1–5 minutes; sensor parameters hashed (Stage 1); simulator limitations added; audit with figures in `docs/simglucose_audit.md`. |
| 2026-12-19 | DPP deadline set to 2026-12-31 (was 2027-01-13); the event error rate, the IOB/COB sensitivity analysis, the conformal prediction intervals and the oracle predictor moved from the DPP to SCSS, while the secondary metrics against CGM and G_sc, the error decomposition, the descriptive analyses and the physiological consistency check of Stage 7 stay in the DPP. "Simulator-to-real transfer" added to Limitations. Related exploratory work on real data (GlucoWatch/MetaboNet) is described in `README.md` only: it is exploratory and post hoc, not part of the pre-registered analysis, and influences no frozen decision. Tier 1 unchanged (no new freeze tag). |
| 2026-12-19 | Validation origins fixed (Stage 3, Prediction origins): every origin of the validation day whose 60-minute target is still in the day (276 origins); the tuning model is trained on the first d − 1 days of the window, with all targets before the validation day. Operational (Tier 2), before `protocol-freeze`; no predictor was run. Tier 1 unchanged. |
| 2026-12-19 | IOB/COB defined (insulin above basal and announced carbohydrates, filtered from 0, unit DC gain); rule for their time constants fixed before any of them was computed (Stage 3, Derived inputs). Lockbox implemented as a split of each file right after the simulation (Stage 3, Lockbox and development data); no training code existed. Official replicates 1–5 were simulated (Stage 2c) before `protocol-freeze`: the simulation depends on no Tier 2 parameter, and no model, tuning or comparison has used them; the freeze sentence of Stage 5 now says so. "Simulator-to-real transfer" moved into Limitations. All operational (Tier 2), before `protocol-freeze`; no predictor was run. Tier 1 unchanged. |
| 2026-12-19 | Time constants computed by the Stage 3 rule: τ_IOB = 132.8 min, τ_COB = 110.2 min (Tier 2); the result, with its spread across patients, is in Stage 3 and `docs/time_constants.md`. No predictor was run. Tier 1 unchanged. |
| 2026-12-20 | Stage 4 inputs implemented in `glukoop/predictor_inputs.py`; the layout of the state vector is written in Stage 4 (Common inputs). Stage 3: IOB, COB and the scalers are computed separately for each d. Limitations: the filters start at the window. Numerical conventions: ridge may also be solved through the SVD of the centered data, equivalent to the augmented least-squares form. Stage 7: the event error rate and the IOB/COB sensitivity analysis marked SCSS, as in the scope table. All operational (Tier 2), before `protocol-freeze`; no predictor was run. Tier 1 unchanged. |
| 2026-12-20 | IOB redefined as two identical first-order filters in cascade, each with α_I = 1 − 2Δt / T_insulin (Stage 3); T_insulin and the rule for it are unchanged, COB is unchanged. Decided from the structure of S2008 alone: on the 30 patients' insulin subsystem, a single filter explained a mean 50% of the variance of the insulin action X over 20 days of boluses, the cascade 94%. No predictor and no simulated replicate was used. The first stage is a propagated state, not a regressor (Stage 4). Stage 7: map of where EDMD gains or loses, by CGM band and IOB tertile, descriptive, with its expected pattern written before any EDMD run. Operational (Tier 2), before `protocol-freeze`; no predictor was run. Tier 1 unchanged. |
| 2026-12-23 | Persistence, ARX and ARX + IOB/COB implemented in `glukoop/predictors.py`, as defined in Stage 4: no definition, filter, grid or selection rule changed. Written down as implemented: the scalers (IOB¹ has one too; standard deviation with denominator n; computed on every step of the fit window, burn-in included, which is the first d − 1 days for tuning) in Stage 3, Preprocessing; the propagated state, the spectrum read by blocks and the assumed future input in normalized coordinates in Stage 4. First run of any predictor: `scripts/sanity_4a.py`, on the development replicate only, days 1–21, with p = q = 12 and λ = 1, a fixed setting and not a selection. Seen there, against CGM on the validation day: both linear models beat persistence at 60 minutes in 29 of 30 patients at every d, and no prediction was non-finite. Because ARX was worse than persistence at 15 minutes, the same setting was also run with the other three λ of the grid, to tell a bug from the penalty: at λ = 10⁻⁴ and 10⁻², ARX beats persistence at 15 minutes in all 30 patients (d = 21). Nothing was changed because of these numbers. EDMD and DMDc are not implemented and were not run. Operational (Tier 2), before `protocol-freeze`. Tier 1 unchanged. |
| 2026-12-23 | Structured EDMD (`glukoop/edmd.py`) and DMDc (`glukoop/dmdc.py`) implemented as defined in Stage 4: no dictionary, filter, grid or selection rule changed. Clarified for DMDc, before any comparison: a single truncation, on Ω, without the projection on the basis of X′; the definition of the full rank and of the rounding of r; the constant row is learned. Written down for EDMD: the order of the lifted state, the closure residual, ρ_M and the count of predictions outside [0, 1000] mg/dL, all descriptive. Both were run on the development replicate only, days 1–21, over the whole grid of Stage 5, to check that they are finite and to read the diagnostics. The errors of EDMD and DMDc were not computed, so the Koopman-versus-linear contrast has not been seen. Seen there: no non-finite prediction; ρ_M > 1 in 31 of 4320 EDMD fits, all at λ ≤ 10⁻²; for two patients (adolescent#006, adult#007) the 2-day tuning window of d = 3 has only meal boluses and no rescue, so the insulin lags repeat the carbohydrate lags exactly and the data matrix is singular, which ridge and the numerical rank both handle. Nothing was changed because of these numbers. Operational (Tier 2), before `protocol-freeze`. Tier 1 unchanged. |
| 2026-12-23 | Stage 5, Selection rule: the order of the tie-break made complete (p + q, then p, then regularization); "fewer lags" did not order pairs such as (3, 12) and (6, 6). Written before the tuning code was run on the project's data; in a separate check on 12 patients of the development replicate, no tie occurred. On those patients q = 24, the edge of its grid, was selected in 60–75% of the cases; the grid was kept. Operational (Tier 2), before `protocol-freeze`. Tier 1 unchanged. |
| 2026-12-23 | Completed before the freeze, before the harness checks and the rehearsal were run. Stage 5: the level of the two TOST tests written as a number (α = 0.05, as in the rest of Tier 1); how a failed model enters the tests; the collinearity of insulin and carbohydrates on seed 0; the rules of the event error rate moved to before the SCSS lockbox, since only the SCSS uses them. The grids were kept: on seed 0 (30 patients, 4 values of d), q = 24 was selected in 58–73% of the cases depending on the model, λ = 10⁻⁴ in 49–53% and λ = 10² never. Stage 6: the null test and the permutation test defined, a positive control added, the order of the final evaluation, and the rerun from the saved signals instead of a second opening. Stage 7: the secondary comparisons listed; calibration, Bland–Altman, time lag, error decomposition, error map and impulse response defined exactly. The first two points complete Tier 1 where it was silent; no decision of Tier 1 is changed. In the project's code, the Koopman-versus-linear contrast on seed 0 has been neither printed nor used for any of these decisions. |
| 2026-12-23 | Stage 6, positive control redefined after it failed. Its first version asked for statistical superiority of EDMD at d = 21 over all test origins; EDMD came out worse there, δ = +0.013 [+0.010; +0.017]. A diagnosis on 12 of the synthetic patients showed that no model could have passed: at 60 minutes the error comes mostly from meals that start after the origin, and even the true equations with the true parameters, under the same assumption of no future meals, were 2.5% worse than ARX + IOB/COB. Over the origins with no meal or bolus in the scored hour, the true equations were 6.5% better and EDMD 1.9% better. The criterion is now read on those origins, and the null test must hold on them too. The new version was chosen with these numbers known, so it shows that the pipeline can detect a gain, and is not independent evidence for EDMD. Synthetic data only; no model, grid, endpoint or test of the study was changed. Operational (Tier 2), before `protocol-freeze`. Tier 1 unchanged. |
| 2026-12-23 | Stage 4, DMDc: a truncation that falls among equal singular values keeps the whole group. Found by repeating the seed-0 tuning on a second machine: ARX, ARX + IOB/COB and EDMD agreed to 10⁻¹², but 81 of 4320 DMDc scores did not, and one of the 120 DMDc choices changed (adult#003, d = 14). With the rule, permuting the rows of Ω moves no score by more than 10⁻⁹; without it, 82 move, by up to 17%. DMDc enters only a secondary comparison; the models of the primary endpoint are unchanged. Operational (Tier 2), before `protocol-freeze`. Tier 1 unchanged. |
| 2026-12-23 | The file with the seed-0 contrast (`DO_NOT_OPEN.json`) was opened before `protocol-freeze`, by the AI assistant (Claude) that reviewed the code, to check it against a second implementation; the review also recomputed the contrast. The primary results agreed to 10⁻¹³. The DMDc rule above was proposed after that. No decision about the primary endpoint, its tests, the margin, the grids or the dictionary was changed because of it. |
| 2026-12-23 | Stage 7: the comparison over the quiet origins added as a secondary analysis, and the effect of a skewed δ added to Limitations. Both were proposed in `CONCLUSIONS.md` before the seed-0 contrast was opened; their text was written after that, by the assistant that had seen the contrast over all origins. EDMD and ARX + IOB/COB had not been compared over the quiet origins of any virtual patient. The grids are kept. The code of the quiet-origin analysis may be written after the opening, because it reads only saved files and is fully defined here. Operational (Tier 2), before `protocol-freeze`. Tier 1 unchanged. |
| 2026-12-23 | Freeze and opening. `protocol-freeze` was set on commit `90af9c1` and the DPP lockbox was opened once, for the 150 official files, right after. The evaluation ran to the end without a crash, a bug fix or a rerun. The tag was local at the opening: it had not been pushed, so its date is not publicly verifiable. |
| 2026-12-23 | After the opening: the quiet-origin analysis implemented in `scripts/quiet_origins.py`, exactly as defined in Stage 7 before the opening, with tests in `tests/test_quiet_origins.py`. It was run on seed 0 first, then on the official predictions; nothing was changed in between. The primary results were already known when it was written. It also prints the mean RMSE over the quiet origins, which Stage 7 does not ask for; this is descriptive and has no test. |
| 2026-12-23 | After the opening: the section "Official results" and the status note at the top added. No definition, test, margin, grid or model was changed after the freeze, and nothing was refitted. |
| 2026-12-24 | After the opening: the descriptive analyses implemented in `glukoop/descriptive.py` and `scripts/describe.py`, as defined in Stage 7 before the opening, rehearsed on seed 0 and then run on the official predictions; their results added to "Official results". No test was run on them. `protocol-freeze` was pushed on this day. |
| 2026-12-24 | After the opening, following an external review. (1) The diagnostics that Stages 1 and 4 promise for every fitted model, and that were missing from the results, are computed by `scripts/diagnostics.py` from the saved models; the rank is given as the number of singular data matrices. (2) **Post hoc**, to explain why the gain of EDMD shrinks from 30 to 120 minutes: δ at 30, 60 and 120 minutes over the origins with no input before the target, and the share of the variance of each product missed after 1, 6, 12 and 24 steps, by the propagated product and by the product rebuilt from the propagated signals. Defined and rehearsed on seed 0, written here before being run on the official predictions; no test is run. (3) A clarification of Stage 4: the statement that EDMD can never have a higher penalized loss holds for the one-step training loss only, not for the 12-step error that is scored. |
| 2026-12-24 | After the opening: results of `scripts/diagnostics.py` added. Exploratory trials for the next phase added in `scripts/pilots.py`, on the development replicate only: other ways to train the models and a wider grid. They showed that the frozen grid was too narrow; the official evaluation was not rerun and no result changes. |
| 2026-12-25 | Stage 8 written, with the first version of the interface (`app/`). It only shows saved results: no analysis, model or number changes. |
