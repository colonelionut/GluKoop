# Overview of the research conducted

**

**Scope.** The goal of this research was to build a glucose predictor based on
Koopman theory and to compare it with established predictors. Five predictors
were evaluated:

1. Persistence
2. ARX
3. ARX + IOB/COB (the strongest linear baseline)
4. Structured EDMD (Extended Dynamic Mode Decomposition), our Koopman-based
   predictor
5. DMDc (Dynamic Mode Decomposition with Control)

**Research question.**

> How much training data does a Koopman-based predictor need to outperform
> personalized linear predictors, if it can outperform them at all?

**Answer.** On the 30 virtual patients of simglucose, at our primary horizon of
60 minutes, no amount of data between 3 and 21 days was enough: EDMD and
ARX + IOB/COB are equivalent within a 5% margin.

In secondary analyses, EDMD does have a small advantage from 7 days of data on:

- about 1.5% at 30 minutes;
- about 2% at 60 minutes, when no meal, rescue or bolus comes in the predicted
  hour.

More can be seen in the first table in `README.md`.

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
  of Koopman methods.

# Limitations and next steps

- **Simulated data.** The IOB/COB time constants were calibrated on the
  simulator, and the EDMD dictionary resembles its equations. The results still
  have to be checked on real patient data.
- **A richer model.** A larger dictionary, relifting or a probabilistic layer
  might increase the advantage of EDMD. This remains to be tested in more ad-
  vanced stages of the research (SCSS and in the future)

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

None of these is part of the primary analysis. Anything run after its result is
known is reported as secondary. 