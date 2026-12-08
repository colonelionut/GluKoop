# Audit of the simulator

What we found when we ran `simglucose` (UVA/Padova S2008) through our own
simulation loop, and what we changed because of it. The decisions are recorded in
`PROTOCOL.md` (Stage 2, "Our simulation loop", and the amendment of 2026-12-08);
this document gives the evidence behind them.

Every number and figure here comes from the development replicate (seed 0,
replicate 0), 3 simulated days per patient, sensor noise ×1, and involves no
predictor, as the protocol allows before the freeze. All figures are regenerated
by:

    python scripts/make_audit_figures.py

## 1. Our loop reproduces `simglucose`'s own loop

![Our loop and simglucose's loop on the same meals](figures/loop_validation.png)

The same meals were run through `simglucose`'s own loop (`T1DSimEnv` with
`BBController`) and through ours, both without hypoglycemia treatment. The two
trajectories of child#004 are almost indistinguishable: minimum plasma glucose
22.6 mg/dL in ours, 23.7 in `simglucose`'s; 329 and 326 of the 864 steps below
54 mg/dL. The small differences come from the sensor noise (a different random
realization) and from `simglucose` averaging CGM over 5 minutes, which changes
the correction boluses slightly. Everything below is therefore a property of the
simulator, not of our code.

## 2. Without treatment, the simulated glucose falls to 0 mg/dL

![Plasma glucose with and without hypoglycemia treatment](figures/rescue_before_after.png)

`BBController` gives insulin for meals and never treats a hypoglycemia, and S2008
has no counterregulation (glucagon), so once glucose is low nothing brings it
back. Over 3 days, without treatment:

| Group       | Lowest G_p (mg/dL) | Median time < 54 mg/dL | Worst patient, time < 54 mg/dL |
|-------------|--------------------|------------------------|--------------------------------|
| adolescents | 47.2               | 0.0%                   | 4.4%                           |
| adults      | 30.6               | 0.0%                   | 8.7%                           |
| children    | 0.0                | 4.7%                   | 52.3%                          |

13 of the 30 patients fall below 54 mg/dL at least once. child#008 reaches
0 mg/dL on day 2 and stays there, even though it keeps eating. No living patient
has a glucose of 0 mg/dL: this is the model leaving its domain of validity, and
the equation for plasma glucose in `simglucose` shows why it happens:

    dG_p/dt = max(EGP, 0) + Ra − U_ii − E − k₁·G_p + k₂·G_t
    dG_p/dt ← 0 whenever G_p < 0

- the brain's glucose use U_ii = F_snc is a constant, so it keeps draining
  plasma glucose however little is left;
- with high insulin, endogenous production EGP becomes negative and is cut to
  0; without counterregulation, nothing makes the liver release glucose;
- the second line, a guard against negative glucose, freezes G_p as soon as it
  drops below 0, and since it multiplies the whole derivative by zero, even the
  glucose from new meals (Ra) can no longer raise it. G_p = 0 is an absorbing
  state: once there, the simulated patient never comes back. `simglucose`'s own loop stops the
episode when glucose falls below 10 mg/dL; our 29-day series cannot be stopped,
and the protocol forbids excluding a patient whose simulation does not fail
numerically (Stage 1).

## 3. Why: the meal bolus overshoots, most of all in children

![Glucose 8 hours after a single meal with its bolus](figures/dose_mismatch.png)

Each patient was given a single meal (20, 45 or 80 g) with its `BBController`
bolus, then nothing for 8 hours. If carbohydrate ratio (CR) and bolus matched the
patient's physiology, glucose would return close to its basal value Gb. It does
not: in all 30 patients it ends below Gb, and the deficit grows with the size of
the meal.

| Group       | 20 g meal: median (range), mg/dL | 80 g meal: median (range), mg/dL |
|-------------|----------------------------------|----------------------------------|
| adolescents | −12.2 (−28.4 to −1.6)            | −45.1 (−80.0 to −4.2)            |
| adults      | −9.0 (−23.9 to −7.3)             | −33.3 (−60.4 to −26.0)           |
| children    | −22.6 (−50.9 to −6.2)            | −65.7 (−102.0 to −25.2)          |

Four effects add up:

1. **The bolus is too large on net.** The CR values in `Quest.csv` follow no fixed
   clinical rule (see Stage 1b of the protocol); the 2013 version of the simulator
   introduced new rules for CR and CF precisely to comply better with clinical
   definitions [1].
2. **No counterregulation.** S2008 has no glucagon response, so glucose stays low
   once it gets there. The 2013 version added a model of counterregulation and a
   nonlinear glucose response in hypoglycemia, after clinical trials showed a
   different frequency of hypoglycemic events than S2008 predicted [1, 2].
3. **Adult meals for every patient.** The meal table is the same for a 24 kg child
   and a 111 kg adult, so children get the largest meals relative to their size.
4. **Two smaller effects.** Large meals push glucose above the renal threshold,
   so part of the glucose is excreted while the bolus still covers all of it; and
   child#008's basal glucose (151.3 mg/dL) is above the correction threshold of
   `BBController` (150 mg/dL), so every one of its meals gets an extra 0.37 U.

The simulation also runs outside the domain on which S2008 was validated (single
meals): we simulate 29 continuous days, as is common practice with `simglucose`.

## 4. The fix: the 15-15 rule

When CGM falls below 70 mg/dL, the patient eats 15 g of fast carbohydrates and
waits 15 minutes before treating again, as the American Diabetes Association
recommends [3]. The rule reads CGM, as a person reacts to what the sensor shows.
Rescue carbohydrates are never bolused, and they are recorded separately from
meals, so the information rule (Stage 3) decides who sees them. The values come
from the guideline and were fixed before the result below was seen; they are not
tuned to it.

With the rule, over the same 3 days:

- only 3 of the 30 patients go below 54 mg/dL at all, and the worst (child#008)
  spends 1.9% of the time there; the lowest plasma glucose of any patient is
  40.9 mg/dL;
- the median amount of rescue carbohydrates is 12.5 g/day for adults, 22.5 g/day
  for adolescents and 60 g/day for children (up to 95 g/day).

At level 0 the patient is ideal: it treats exactly by the guideline, immediately,
day and night. Real behavior is less tidy (about half of the patients in one
small study treated as recommended, most of the others overtreated [4], and many
nocturnal episodes go unnoticed [5]); this belongs to level 1 (SCSS).

**What the fix does not solve.** The rescue amounts of the children are a symptom
of the dose mismatch of section 3, not a cure for it. child#008 also reaches
621 mg/dL of plasma glucose, above the sensor's ceiling of 600 mg/dL:
`BBController` corrects high glucose only at meals. Following our rule (do what
`simglucose` does unless it is wrong or contradicts the protocol), we do not add a
correction that `simglucose` does not have; both facts are listed in the
limitations.

## 5. Delays between a meal and what the sensor sees

![Glucose entering the blood, plasma and subcutaneous glucose after a meal](figures/meal_delays.png)

A meal reaches the sensor only after two delays. Digestion first: for adult#001,
glucose entering the blood peaks about 30 minutes after a 50 g meal starts, and
plasma glucose has risen by 5 mg/dL only after 16 minutes (9–26 minutes across
the 30 patients). The subcutaneous compartment second: the CGM signal follows
plasma glucose with a time constant 1/k_sc of 13 minutes for this patient (7–20
minutes across the 30 patients), and crosses +5 mg/dL 7 minutes later. This is
why the protocol defines an information horizon (Stage 7): at the 60-minute
primary horizon, a predictor estimates plasma glucose 67–80 minutes after its
last direct information about it.

## References

1. Dalla Man C, Micheletto F, Lv D, Breton M, Kovatchev B, Cobelli C. The
   UVA/PADOVA Type 1 Diabetes Simulator: New Features. *J Diabetes Sci Technol*
   2014;8(1):26–34. https://pmc.ncbi.nlm.nih.gov/articles/PMC4454102/
2. Visentin R, Dalla Man C, Kovatchev B, Cobelli C. The University of
   Virginia/Padova type 1 diabetes simulator matches the glucose traces of a
   clinical trial. *Diabetes Technol Ther* 2014.
   https://pmc.ncbi.nlm.nih.gov/articles/PMC4074748/
3. American Diabetes Association. Hypoglycemia guidelines (based on the
   Standards of Care in Diabetes, 2025).
   https://professional.diabetes.org/sites/dpro/files/2025-05/hypoglycemia-hcp-5-27-25.pdf
4. Martyn-Nemeth P et al. Hypoglycaemic treatment adherence and the association
   with psychological, self-management and glycaemic characteristics in adults
   with type 1 diabetes. *Nursing Open* 2019.
   https://pmc.ncbi.nlm.nih.gov/articles/PMC6650663/
5. Review of nocturnal hypoglycemia in people with diabetes on insulin therapy.
   https://fis.uni-bamberg.de/bitstreams/49694ed9-5f9b-4fc7-b9df-27dfd05ccfc9/download
