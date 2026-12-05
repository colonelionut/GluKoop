# The simglucose patient model (UVA/Padova S2008)

Reference for `params/vpatient_params.csv` and for the equations in
`simglucose/patient/t1dpatient.py` (`simglucose==0.2.11`). The model is a system of
13 ordinary differential equations, integrated in steps of 1 minute.

## State vector

Python indexes from 0, the CSV columns from 1: `state[k]` starts at `x0_{k+1}`.

| Index | CSV column | Symbol | Meaning                                         | Unit        |
|-------|------------|--------|-------------------------------------------------|-------------|
| 0     | `x0_ 1`    | Qsto1  | Glucose in the stomach, solid phase             | mg          |
| 1     | `x0_ 2`    | Qsto2  | Glucose in the stomach, liquid phase            | mg          |
| 2     | `x0_ 3`    | Qgut   | Glucose in the intestine                        | mg          |
| 3     | `x0_ 4`    | Gp     | Glucose mass in plasma                          | mg/kg       |
| 4     | `x0_ 5`    | Gt     | Glucose mass in insulin-sensitive tissues       | mg/kg       |
| 5     | `x0_ 6`    | Ip     | Insulin mass in plasma                          | pmol/kg     |
| 6     | `x0_ 7`    | X      | Insulin action on glucose utilization           | pmol/L      |
| 7     | `x0_ 8`    | I1     | Delayed insulin signal, first stage             | pmol/L      |
| 8     | `x0_ 9`    | Id     | Delayed insulin signal acting on the liver      | pmol/L      |
| 9     | `x0_10`    | Il     | Insulin mass in the liver                       | pmol/kg     |
| 10    | `x0_11`    | Isc1   | Subcutaneous insulin, first compartment         | pmol/kg     |
| 11    | `x0_12`    | Isc2   | Subcutaneous insulin, second compartment        | pmol/kg     |
| 12    | `x0_13`    | Gs     | Glucose mass in the subcutaneous tissue         | mg/kg       |

Concentrations follow by dividing by a volume: plasma glucose G_p = Gp / Vg and
subcutaneous glucose G_sc = Gs / Vg (mg/dL), plasma insulin I = Ip / Vi (pmol/L).

The initial state of every patient is its steady state with an empty stomach and
basal insulin: `x0_ 1`–`x0_ 3` are 0, `x0_ 4` = `x0_13` = `Gpb`, `x0_11` = `isc1ss`,
`x0_12` = `isc2ss`, and `Gb` = `Gpb` / `Vg`.

## Main equations

Glucose in plasma and tissues:

    dGp/dt = max(EGP, 0) + Ra − Fsnc − E − k1 · Gp + k2 · Gt
    dGt/dt = −(Vm0 + Vmx · X) · Gt / (Km0 + Gt) + k1 · Gp − k2 · Gt

with endogenous production EGP = kp1 − kp2 · Gp − kp3 · Id, rate of appearance of
meal glucose Ra = f · kabs · Qgut / BW, and renal excretion E = ke1 · (Gp − ke2)
when Gp > ke2, else 0.

Insulin action and kinetics:

    dX/dt   = −p2u · X + p2u · (I − Ib)
    dIp/dt  = −(m2 + m4) · Ip + m1 · Il + ka1 · Isc1 + ka2 · Isc2
    dIl/dt  = −(m1 + m30) · Il + m2 · Ip
    dIsc1/dt = u − (ka1 + kd) · Isc1
    dIsc2/dt = kd · Isc1 − ka2 · Isc2

Sensor compartment:

    dGs/dt = ksc · (Gp − Gs)

The nonlinearities that matter for this project are the Michaelis–Menten uptake
term, with the product X · Gt (insulin action times glucose), the threshold of renal
excretion, and the meal-size-dependent gastric emptying rate.

## Parameters

"ODE" marks the parameters the simulator actually uses. The others are basal values
or bookkeeping from the identification of the original model: they are consistent
with the steady state, but changing them does not change the simulation.

| Group                     | Column       | Meaning                                                    | Unit                    | ODE |
|---------------------------|--------------|------------------------------------------------------------|-------------------------|-----|
| Identification            | `Name`       | Patient name                                               |                         |     |
|                           | `i`          | Index in the original population (not used)                |                         |     |
|                           | `patient_history` | Always 0 (not used)                                   |                         |     |
| Body                      | `BW`         | Body weight                                                | kg                      | yes |
| Glucose kinetics          | `Vg`         | Distribution volume of glucose                             | dL/kg                   | yes |
|                           | `k1`, `k2`   | Exchange rates between plasma and tissues                  | 1/min                   | yes |
|                           | `Gb`         | Basal plasma glucose                                       | mg/dL                   |     |
|                           | `Gpb`, `Gtb` | Basal glucose mass in plasma and tissues                   | mg/kg                   |     |
| Insulin kinetics          | `Vi`         | Distribution volume of insulin                             | L/kg                    | yes |
|                           | `m1`, `m2`, `m4`, `m30` | Insulin transfer and degradation rates (liver, plasma, periphery) | 1/min      | yes |
|                           | `Ib`         | Basal plasma insulin                                       | pmol/L                  | yes |
|                           | `Ipb`, `Ilb` | Basal insulin mass in plasma and liver                     | pmol/kg                 |     |
|                           | `HEb`        | Basal hepatic insulin extraction (constant 0.6)            | –                       |     |
|                           | `m5`, `CL`   | Coefficients of the original hepatic extraction model      |                         |     |
| Endogenous production     | `kp1`        | Extrapolated production at zero glucose and insulin        | mg/(kg·min)             | yes |
|                           | `kp2`        | Liver sensitivity to glucose                               | 1/min                   | yes |
|                           | `kp3`        | Liver sensitivity to insulin                               | mg/(kg·min) per pmol/L  | yes |
|                           | `ki`         | Rate of the delayed insulin signal                         | 1/min                   | yes |
|                           | `EGPb`       | Basal endogenous glucose production                        | mg/(kg·min)             |     |
| Glucose utilization       | `Fsnc`       | Insulin-independent utilization (constant 1)               | mg/(kg·min)             | yes |
|                           | `Vm0`        | Insulin-independent part of the maximal uptake rate        | mg/(kg·min)             | yes |
|                           | `Vmx`        | Insulin sensitivity of the maximal uptake rate             | mg/(kg·min) per pmol/L  | yes |
|                           | `Km0`        | Michaelis–Menten constant of uptake                        | mg/kg                   | yes |
|                           | `p2u`        | Rate of insulin action on utilization                      | 1/min                   | yes |
|                           | `Rdb`        | Basal rate of glucose disappearance                        | mg/(kg·min)             |     |
|                           | `PCRb`       | Basal value from the original identification (not used)    |                         |     |
| Renal excretion           | `ke1`        | Glomerular filtration rate (constant 0.0005)               | 1/min                   | yes |
|                           | `ke2`        | Renal threshold (constant 339)                             | mg/kg                   | yes |
| Meal absorption           | `kmax`, `kmin` | Maximal and minimal gastric emptying rates               | 1/min                   | yes |
|                           | `kabs`       | Intestinal absorption rate                                 | 1/min                   | yes |
|                           | `b`, `d`     | Shape of the gastric emptying curve                        | –                       | yes |
|                           | `f`          | Fraction of absorbed glucose reaching plasma (constant 0.9) | –                      | yes |
|                           | `dosekempt`  | Reference meal of the original model, 90 g (not used)      | mg                      |     |
| Subcutaneous insulin      | `kd`         | Transfer rate between the two subcutaneous compartments    | 1/min                   | yes |
|                           | `ka1`, `ka2` | Absorption rates into plasma                               | 1/min                   | yes |
|                           | `u2ss`       | Steady-state basal insulin infusion                        | pmol/(kg·min)           | yes |
|                           | `isc1ss`, `isc2ss` | Steady-state subcutaneous insulin                    | pmol/kg                 |     |
| Sensor                    | `ksc`        | Rate of glucose transfer from plasma to the subcutaneous tissue | 1/min              | yes |

The meanings of `m5`, `CL` and `PCRb` come from the original identification and are
not documented in `simglucose`; the simulator does not use them.

## Consequences for this project

- **Stage 1.** The steady-state check compares G_p with `Gb`, which the simulator
  does not use: it is a consistency check between the CSV and the dynamics.
- **Stage 1b.** Only the parameters marked "ODE" shape the simulation. Among them,
  `kp1`, `Ib` and `u2ss` are tied to the steady state (setting all derivatives to
  zero) and must be recomputed for a generated patient rather than sampled, together
  with the initial state.
- **Stages 2 and 7.** The ground truth G_p comes from `state[3]`, the sensor signal
  from `state[12]` plus noise.