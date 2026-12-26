"""Quick trials for the next phase, on the development replicate only.

    PYTHONPATH=. python scripts/pilots.py        # about two minutes

EXPLORATORY: written after the official results, never run on replicates
1-5, no test. Everything is scored like the primary endpoint (60 minutes,
G_p, the test origins), with every configuration chosen on the validation
day of the same replicate.

1. Training. The models of the study learn one step and iterate it 12
   times. Against them: EDMD with the products rebuilt at every step, and
   ridge regressions fitted directly on the glucose 60 minutes ahead, with
   and without the six products.
2. Grid. The frozen grid against one with q up to 48 and lam down to 1e-6.
"""

import sys

import numpy as np

from glukoop import data, edmd, evaluation, predictors, runner
from glukoop.predictor_inputs import state, state_dim
from glukoop.predictors import Ridge, fit_scaler, scale
from glukoop.splits import (
    D_GRID,
    SCORE_HORIZON,
    test_origins,
    train_window,
    tune_window,
    validation_origins,
)
from glukoop.stats import N_PATIENTS, hodges_lehmann

H = SCORE_HORIZON
P = (3, 6, 12)
FROZEN = ((6, 12, 24), (1e2, 1.0, 1e-2, 1e-4))
WIDE = ((6, 12, 24, 36, 48), (1e2, 1.0, 1e-2, 1e-4, 1e-6))
TEST = np.asarray(test_origins())
VALID = np.asarray(validation_origins())


# Each family returns {lam: function from origins to predictions, mg/dL}


def linear(series, window, p, q, lams):
    kind = "arx_iob_cob"
    models = predictors.fit_path(series, window, p, q, lams, kind)
    return {
        lam: lambda k, m=m: predictors.predict(m, series, k, H)[:, -1]
        for lam, m in zip(lams, models, strict=True)
    }


def lifted(series, window, p, q, lams):
    models = edmd.fit_path(series, window, p, q, lams)
    return {
        lam: lambda k, m=m: edmd.predict(m, series, k, H)[:, -1]
        for lam, m in zip(lams, models, strict=True)
    }


def rebuild(model, series, origins):
    """EDMD with the products recomputed from g, IOB and COB at each step."""
    Z, v = edmd.lift(model, series, origins)
    nx = state_dim(model.p, model.q)
    mu, sigma = model.scaler.mu, model.scaler.sigma
    vf = np.array([-mu[key] / sigma[key] for key in ("i", "c")])
    for h in range(H):
        Z = Z @ model.A.T + (v if h == 0 else vf) @ model.B.T
        parts = {"g": Z[:, model.p], "iob": Z[:, nx - 2], "cob": Z[:, nx - 1]}
        parts["g"] = np.clip(parts["g"], -50, 50)  # an unstable run
        Z[:, nx + 1 :] = edmd.observables(parts, model.psi_scaler)
    return sigma["g"] * Z[:, model.p] + mu["g"]


def rebuilt(series, window, p, q, lams):
    models = edmd.fit_path(series, window, p, q, lams)
    return {
        lam: lambda k, m=m: rebuild(m, series, k)
        for lam, m in zip(lams, models, strict=True)
    }


def direct(products):
    def family(series, window, p, q, lams):
        scaler = fit_scaler(series, window)
        s = scale(series, scaler)
        psi = None
        if products:
            psi = edmd.observables(s, edmd.fit_psi_scaler(s, window))

        def features(k):
            X, U = state(s, k, p, q)
            blocks = [X[:, 1:], U] + ([psi[k]] if products else [])
            return np.hstack(blocks)

        # The target k + 12 is inside the window, too.
        k = np.arange(window[0] + max(p, q) - 1, window[-1] + 1 - H)
        ridge = Ridge(features(k), s["g"][k + H][:, None])

        def predictor(lam):
            b0, beta = ridge.solve(lam)

            def run(k):
                y = (features(k) @ beta + b0)[:, 0]
                return scaler.sigma["g"] * y + scaler.mu["g"]

            return run

        return {lam: predictor(lam) for lam in lams}

    return family


FAMILIES = {
    "ARX + IOB/COB": linear,
    "EDMD": lifted,
    "EDMD, rebuilt products": rebuilt,
    "direct, linear": direct(False),
    "direct, with products": direct(True),
}


def rms(e):
    return float(np.sqrt(np.mean(e**2)))


def tuned(family, signals, series, d, grids):
    """Test RMSE after the choice of the best configuration of each grid."""
    qs = sorted({q for grid in grids for q in grid[0]})
    lams = sorted({lam for grid in grids for lam in grid[1]}, reverse=True)
    scores = {}
    for p in P:
        for q in qs:
            models = family(series, tune_window(d), p, q, lams)
            for lam, model in models.items():
                error = model(VALID) - series["g"][VALID + H]
                scores[p, q, lam] = rms(error)
    out = []
    for q_grid, lam_grid in grids:
        allowed = [c for c in scores if c[1] in q_grid and c[2] in lam_grid]
        p, q, lam = min(
            allowed, key=lambda c: (scores[c], c[0] + c[1], c[0], -c[2])
        )
        model = family(series, train_window(d), p, q, [lam])[lam]
        out.append(rms(model(TEST) - signals["gp"][TEST + H]))
    return out


def line(new, old):
    delta = new / old - 1
    estimate, low, high = hodges_lehmann(delta)
    return (
        f"{100 * estimate:+5.1f}% [{100 * low:+.1f}; {100 * high:+.1f}], "
        f"better for {(delta < 0).sum()} of {len(delta)}"
    )


def main():
    days = (7, 21)
    one = {(n, d): np.empty(N_PATIENTS) for n in FAMILIES for d in days}
    pair = ("ARX + IOB/COB", "EDMD")
    two = {(n, d): np.empty((N_PATIENTS, 2)) for n in pair for d in D_GRID}
    for job in runner.jobs(replicates=[0]):
        signals, _ = data.load_development(job)
        basal = runner.patients()[job.patient_index].basal
        for d in D_GRID:
            series = evaluation._series(signals, basal, d)
            for name, family in FAMILIES.items():
                grids = (FROZEN, WIDE) if name in pair else (FROZEN,)
                if name not in pair and d not in days:
                    continue
                errors = tuned(family, signals, series, d, grids)
                if name in pair:
                    two[name, d][job.patient_index] = errors
                if d in days:
                    one[name, d][job.patient_index] = errors[0]

    print("Replicate 0, exploratory. Negative: better.")
    base = "ARX + IOB/COB"
    for d in days:
        print(f"\n1. Training, d = {d}, against {base}")
        for name in FAMILIES:
            mean = one[name, d].mean()
            text = "" if name == base else line(one[name, d], one[base, d])
            print(f"  {name:<24}{mean:6.2f} mg/dL  {text}")
        a, b = one["direct, with products", d], one["direct, linear", d]
        print(f"  products, both direct   {'':>14}{line(a, b)}")
    print("\n2. Grid")
    for d in D_GRID:
        print(f"  d = {d}")
        for name in pair:
            x = two[name, d]
            print(
                f"    wide against frozen, {name:<14}{line(x[:, 1], x[:, 0])}"
            )
        for j, grid in enumerate(("frozen", "wide")):
            x, y = two["EDMD", d][:, j], two[base, d][:, j]
            print(f"    EDMD against linear, {grid:<14}{line(x, y)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
