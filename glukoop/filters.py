r"""Stage 3: the causal IOB/COB filters.

Insulin on board (IOB) and carbohydrates on board (COB) are first-order
exponential traces of the inputs. They are regressors of ARX + IOB/COB and
variables of the EDMD dictionary. The functions are pure: arrays in, arrays
out. They read no files, learn nothing from data, and know nothing about
days, windows or the lockbox.

The filter
----------
Given x_0, for k >= 1::

    x_k = alpha * x_{k-1} + (1 - alpha) * u_{k-1},
    alpha = exp(-dt / tau),

with dt = SAMPLE_TIME minutes and tau in minutes.

Gain: beta = 1 - alpha, so the DC gain is 1 and the trace has the unit of
its input (U per step, g per step). It is not the "amount on board": that
would be x / (1 - alpha). The scale does not matter, because regressors are
standardized on the training days (Stage 4).

Causality: x_k depends only on u_0 ... u_{k-1}, so it is known at origin k.
The input of step k enters the models separately, as lag 0. Alignment, as in
simulate.simulate: cgm[k] is measured before the inputs of step k, and
insulin[k], carbs[k] are delivered over [5k, 5k + 5).

How it is applied (PROTOCOL.md, Stage 3): a device has recorded only the d
training days, so for training the filter starts from x0 = 0 at the start of
the d-day window; for the test it runs continuously from there, through the
embargo, into the test days. 0 is correct only at the start of a series,
where it is the basal steady state of IOB and the empty stomach of COB.
Splitting a series changes nothing if the second part starts from the
carried state x_n (the continuity test checks this); restarting from 0
would forget earlier boluses and meals.

Definitions
-----------
- IOB: insulin above the patient's basal rate, filtered, starting from 0.
- COB: the announced carbohydrates, filtered, starting from 0. Which
  carbohydrates are announced is the information rule of the level, decided
  by the caller; at level 0, for example::

      cob(data["carbs"] + data["rescue"], tau_cob)

Note for real data: the basal rate follows an hourly program, so the excess
must be taken against that program, not against a constant.

Time constants: tau_IOB and tau_COB are Tier 2 parameters, fixed on
replicate 0 without a model (see PROTOCOL.md). They have no defaults here.
"""

import numpy as np
from scipy.signal import lfilter

from glukoop.simulate import SAMPLE_TIME


def decay(tau):
    """The pole alpha = exp(-SAMPLE_TIME / tau) of a time constant (min)."""
    tau = float(tau)
    if not np.isfinite(tau) or tau <= 0:
        raise ValueError(f"tau must be finite and > 0, not {tau}")
    return float(np.exp(-SAMPLE_TIME / tau))


def _as_signal(u, name):
    """A 1-D float array of finite, non-negative values; u is not changed."""
    u = np.asarray(u, dtype=float)
    if u.ndim != 1:
        raise ValueError(f"{name} must be 1-D, not {u.ndim}-D")
    if not np.isfinite(u).all():
        raise ValueError(f"{name} must be finite")
    if (u < 0).any():
        raise ValueError(f"{name} must be >= 0")
    return u


def exponential_trace(u, tau, x0=0.0):
    """x_0 = x0, x_k = alpha x_{k-1} + (1 - alpha) u_{k-1}; same length as u.

    The final state x_n is not returned: a continuation computes it from
    the recurrence and passes it as x0.
    """
    u = _as_signal(u, "u")
    x0 = float(x0)
    if not np.isfinite(x0) or x0 < 0:
        raise ValueError(f"x0 must be finite and >= 0, not {x0}")
    a = decay(tau)
    if u.size == 0:
        return np.zeros(0)
    # Transposed direct form II with b_0 = 0: y_0 = z_0 = x0, then the
    # recurrence. The impulse and tiny-tau tests check this.
    y, _ = lfilter([0.0, 1 - a], [1.0, -a], u, zi=[x0])
    return y


def iob(insulin, basal, tau):
    """Insulin above basal, filtered from 0.

    insulin is in U per step, basal in U/min (as Patient.basal gives it).
    """
    insulin = _as_signal(insulin, "insulin")
    basal = float(basal)
    if not np.isfinite(basal) or basal <= 0:
        raise ValueError(f"basal must be finite and > 0, not {basal}")
    step_basal = basal * SAMPLE_TIME  # U per step
    excess = insulin - step_basal
    # Level 0 never delivers below basal: a real deficit is a bug or a unit
    # error (basal in U/min passed as U per step). Rounding is tolerated.
    if (excess < -1e-9 * step_basal).any():
        raise ValueError(
            "insulin below basal: is insulin in U per step and basal in U/min?"
        )
    return exponential_trace(np.maximum(excess, 0.0), tau, x0=0.0)


def cob(carbs, tau):
    """Announced carbohydrates (g per step), filtered from 0.

    Which carbohydrates are announced is decided by the caller (the
    information rule of the level), so this function is the same for all
    levels. At level 0 the caller passes carbs + rescue.
    """
    return exponential_trace(_as_signal(carbs, "carbs"), tau, x0=0.0)


def mean_residence_time(r, dt):
    """T = sum(t r) / sum(r), with r[k] the response at t = k dt (min).

    t = 0 is the start of the input step, so r[0] is the response before
    any input arrived (0 for a causal system). Sampling at the ends of the
    intervals, with r[0] = 0 and a closed tail, is the trapezoidal rule.
    For the filter's impulse response this gives exactly dt / (1 - alpha).
    """
    r = np.asarray(r, dtype=float)
    dt = float(dt)
    if r.ndim != 1 or not np.isfinite(r).all():
        raise ValueError("r must be 1-D and finite")
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError(f"dt must be finite and > 0, not {dt}")
    total = r.sum()
    if not total > 0:
        raise ValueError(f"the response must have a positive sum, not {total}")
    t = dt * np.arange(r.size)
    return float((t * r).sum() / total)


def tau_from_mrt(T, dt):
    """The tau whose filter has mean delay T: alpha = 1 - dt / T."""
    T, dt = float(T), float(dt)
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError(f"dt must be finite and > 0, not {dt}")
    if not np.isfinite(T) or T <= dt:
        raise ValueError(f"T must be finite and > dt = {dt}, not {T}")
    return float(-dt / np.log(1 - dt / T))
