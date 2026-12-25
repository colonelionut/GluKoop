# Overview of the research conducted

**

**The Koopman operator.** A *linear* operator that represents *nonlinear*,
dynamical systems (such as glucose-insulin dynamic), that is infinite-dimensional,
for which there is no overarching framework

**Comparasion with other ML techniques.**

**Tradeoffs.**

**Why is works for GluKoop.**

**Where it fails.**



**Scope.** The goal of this research was to build a glucose predictor based on
Koopman theory and to compare it with established predictors. Five predictors
were evaluated:

1. Persistence
2. ARX
3. ARX + IOB/COB (the strongest linear baseline)
4. Structured EDMD (Extended Dynamic Mode Decomposition), our Koopman-based
   predictor
5. DMDc (Dynamic Mode Decomposition with Control)

**Terms.** 
- **ARX.** a linear model that predicts glucose from its own past 
and from the inputs (insulin and carbohydrates)
- **IOB, COB.** insulin / carbohydrates on board, i.e. what was already taken but has not fully acted yet
- **EDMD.** a model that adds nonlinear terms (e.g. glucose x IOB) to the state and then learns a linear model on this larger state.
- **RMSE/MARD.** root mean squared error, in mg/dL / mean absolute relative difference, in percent; Lower is better for both.
- **DMDc.** data-driven method for learning low-order input-output dynamics from time-series data when external controls or inputs are present
- **CGM.**  Continuous Glucose Monitoring 
- **SVD.** Singular Value Decomposition (find simple explanation)
- **Conditioning number.*** TODO



**Research question.**

> How much training data does a Koopman-based predictor need to outperform
> personalized linear predictors, if it can outperform them at all?

**Method.** what was done with the 30 patients (simulating, testing, etc.)

**Why 21 days for training?**



**Answer.** On the 30 virtual patients of simglucose, at our primary horizon of
60 minutes, no amount of data between 3 and 21 days was enough: EDMD and
ARX + IOB/COB are equivalent within a 5% margin. Being equivalent within
5% margin means that, for each patient, we calculate by how much larger or 
smaller the error of EDMD is, relative to the eror of ARX + IOB/COB. Before 
stage 5, it was estabilshed that differences smaller than 5% (or 1.3 mg/dL)
are a convention *about average prediction errors, not a medical threshold*.
The two models are called equivalent only if a statistical test shows that the 
typical difference lies between -5% and +5%. At 21 days, the typical difference
is -0.6%, with a 95% confidence interval from -1.6% to 0.0%, well inside the margin


In secondary analyses, EDMD does have a small advantage from 7 days of data on:

- about 1.5% at 30 minutes;
- about 2% at 60 minutes, when no meal, rescue or bolus comes in the predicted
  hour.

More can be seen in the first table in `README.md`.

# Results
Todo: RMSE table for all five models 

## Error by glucose range



## Why the result matters

One might argue that linear predictors are therefore "enough". The result is
still interesting, for the following reasons:

- **The gain can be traced.** Structured EDMD contains ARX + IOB/COB and adds
  only 6 quadratic monomials. Any difference between the two therefore comes
  from the nonlinear terms, not from extra information.
- **The baseline is strong.** Against plain ARX, EDMD is better by about 5-7%
  at 60 minutes. Most of that gain comes from IOB/COB, not from Koopman, which
  only the comparison with ARX + IOB/COB can reveal.
- **The EDMD is deliberately simple.** It uses a small dictionary and no
  relifting. The result shows what a minimal nonlinearity brings, not the limit
  of Koopman methods (for more, see "Is a better model possible")

The evidence for these two gains is weakest at 7 days and strongest at 21. Full results in `CONCLUSIONS.md`

# Limitations

- **Simulated data.** The IOB/COB time constants were calibrated on the
  simulator, and the EDMD dictionary resembles its equations. The results still
  have to be checked on real patient data.
- **Patients are ideal.** Meals are counted exactly and hypoglycemia is always 
  treated at once. Real life has much more noise. 
- **Average error is not clinical safety.** RMSE weighs an error of 20 mg/dL the same at 75 as at  200 mg/dL. Equivalence within 5% is a statement about average error, so it does not show that the models are equally safe. The analysis by glucose range is only descriptive, and errors were not studied by time since the last meal

# Mistakes made during the research



# Exploratory work on real data

## Future proposals

### Is a better model possible?

Yes, but the evidence suggests a few percent, not a different league. The real-data
results above (MetaboNet, 351 subjects) bound what each ingredient can bring:

| Ingredient | Gain in RMSE at 30 / 60 / 120 min | Source |
|---|---|---|
| Real data instead of simulation, same 19-entry dictionary | -9.4% / -5.7% / -3.1% | PR #32 follow-up |
| Richer dictionary (400 random Fourier features) over linear | -2.7% / -3.6% / -3.2% | PR #32 follow-up |
| Extra inputs (6 h context, insulin, carbohydrates, time of day) | -0.4% / -0.6% / -0.9% | PR #32 follow-up |
| Adaptation to the person (returning subjects) | about -2% to -4% | PR #32 follow-up |

Three conclusions follow. The largest single gain was removing the
simulator-to-real gap, not adding model capacity. Insulin and carbohydrate inputs
add little over the glucose history in these data. And the trained forecasters
(CITRAS-FM, Kron LSTM, Timestral) stay 2.2 / 4.3 / 6.4 MARD points ahead of the
light Koopman model even on glucose alone, so some of the remaining headroom is in
how the glucose history is used, not in the inputs. Whether a Koopman model can
close that gap is open. Note that a squared-error fit favors RMSE over MARD; a
refit weighting each target by 1/y^2, or fitting in log glucose, may serve MARD
better.

### Proposals

1. **More realistic simulation.** The SCSS phase of the protocol adds real-life
   variability (carbohydrate-counting errors, day-to-day insulin absorption,
   realistic hypoglycemia treatment), noise at x0 and x2, and a replication on the
   Hovorka model. Later phases add unannounced carbohydrates and food-dependent
   absorption, and replication on two further simulators, so that a result is not an
   artifact of one set of equations.
  
2. **Personalization.** Adapting a shared operator to one person's own history, by
   ridge toward the population weights, helped returning subjects. This links
   directly to the project's question of how many days of data are needed.

 3.**A richer model.** A larger dictionary, relifting or a probabilistic layer
  might increase the advantage of EDMD. This remains to be tested in more ad-
  vanced stages of the research (SCSS and in the future)

None of these is part of the primary analysis. Anything run after its result is
known is reported as secondary. 