"""Stage 7: diagnostics of the fitted models, and why the gain fades.

    PYTHONPATH=. python scripts/diagnostics.py --rehearsal   # replicate 0
    PYTHONPATH=. python scripts/diagnostics.py               # official

Reads only the files saved by scripts/evaluate.py, fits nothing, and writes
diagnostics.json next to them. No test is run.

Part 1 is what Stages 1 and 4 of PROTOCOL.md promise for every fitted model:
condition number and rank deficiency of its data matrix, effective degrees
of freedom, largest learned pole, closure residuals, and the number of
predictions outside [0, 1000] mg/dL.

Parts 2 and 3 are POST HOC (amendment of 2026-12-24). The gain of EDMD
shrinks from 30 to 120 minutes. Either the unknown inputs hide it, or the
products, which are exact only at the origin, go stale over the horizon.

2. delta at 30, 60 and 120 minutes, over all origins and over those with no
   input before the target, k + 1 ... k + h - 1. If only the inputs hid the
   gain, it would not shrink over the second set.
3. Over the same origins, the share of the variance of each product, h steps
   ahead, that is missed by the propagated product, and by the product
   rebuilt from the propagated g, IOB and COB.
"""

import argparse
import json
import sys

import numpy as np
from analyze import load
from quiet_origins import MAX_EXCESS

from glukoop import evaluation
from glukoop.edmd import OBSERVABLES, count_outside, lift, observables
from glukoop.predictor_inputs import excess, state_dim
from glukoop.predictors import column, scale
from glukoop.simulate import SAMPLE_TIME
from glukoop.splits import D_GRID, TEST_START
from glukoop.stats import N_PATIENTS, hodges_lehmann, relative_difference
from glukoop.tuning import MODELS

MINUTES = (30, 60, 120)
STEPS = (1, 6, 12, 24)
PAIR = ("edmd", "arx_iob_cob")
EPS = np.finfo(np.float64).eps


# Part 1


def deficient(info):
    """Singular to working precision: s_min <= s_max max(n, columns) eps."""
    return not info["cond"] * max(info["n"], info["columns"]) * EPS < 1


def pole(info):
    """The largest modulus of the learned poles."""
    return next(info[k] for k in ("rho_M", "rho_g", "rho_A") if k in info)


def spread(values):
    x = np.asarray(values, dtype=float)
    return [float(f(x)) for f in (np.median, np.min, np.max)]


def promised(cases, files):
    out = {}
    for m in MODELS:
        out[m] = {}
        for d in D_GRID:
            models = [c[d, m].model for c in cases.values()]
            info = [x.info for x in models]
            label = f"{m}_d{d:02d}"
            entry = {
                "cond": spread([i["cond"] for i in info]),
                "deficient": sum(map(deficient, info)),
                "dof": spread([i["dof"] for i in info]),
                "pole": spread([pole(i) for i in info]),
                "unstable": sum(pole(i) > 1 for i in info),
                "outside": sum(
                    count_outside(a[label]) for a in files.values()
                ),
                "predictions": sum(a[label].size for a in files.values()),
                "models": len(info),
            }
            if m == "dmdc":
                entry["rank"] = spread([x.rank for x in models])
                entry["full_rank"] = spread([i["full_rank"] for i in info])
            if m == "edmd":
                entry["closure"] = {
                    key: spread([i["closure"][key] for i in info])
                    for key in OBSERVABLES
                }
            out[m][str(d)] = entry
    return out


# Part 2


def still(signals, origins, basal, steps):
    """The origins with no input in the steps k + 1 ... k + steps - 1."""
    active = (
        (np.asarray(signals["carbs"]) > 0)
        | (np.asarray(signals["rescue"]) > 0)
        | (excess(signals["insulin"], basal) > MAX_EXCESS)
    )
    before = np.concatenate([[0], np.cumsum(active)])
    k = np.asarray(origins)
    return before[k + steps] == before[k + 1]


def fading(files, signals):
    """{"all" or "still": {minutes: {d: estimate, patients better}}}"""
    replicates = sorted({job.replicate for job in files})
    out = {"all": {}, "still": {}, "origins": {}}
    for minutes in MINUTES:
        h = minutes // SAMPLE_TIME
        keep = {
            job: still(signals[job], a["origins"], evaluation._basal(job), h)
            for job, a in files.items()
        }
        out["origins"][str(minutes)] = spread([k.sum() for k in keep.values()])
        for name in ("all", "still"):
            out[name][str(minutes)] = {}
            for d in D_GRID:
                table = np.full((2, N_PATIENTS, len(replicates)), np.nan)
                for job, a in files.items():
                    rows = keep[job] if name == "still" else slice(None)
                    at = a["origins"][rows] - TEST_START + h
                    for i, model in enumerate(PAIR):
                        pred = a[f"{model}_d{d:02d}"][rows, column(minutes)]
                        e = pred - a["gp"][at]
                        j = replicates.index(job.replicate)
                        table[i, job.patient_index, j] = np.sqrt(np.mean(e**2))
                delta = relative_difference(*table)
                estimate, low, high = hodges_lehmann(delta)
                out[name][str(minutes)][str(d)] = {
                    "estimate": estimate,
                    "low": low,
                    "high": high,
                    "better": int((delta < 0).sum()),
                }
    return out


# Part 3


def trajectory(model, series, origins, steps):
    """The lifted state, normalized, after each number of steps."""
    Z, v = lift(model, series, origins)
    mu, sigma = model.scaler.mu, model.scaler.sigma
    vf = np.array([-mu[key] / sigma[key] for key in ("i", "c")])
    out = {}
    for h in range(1, max(steps) + 1):
        Z = Z @ model.A.T + (v if h == 1 else vf) @ model.B.T
        if h in steps:
            out[h] = Z
    return out


def staleness(model, series, origins, keep):
    """{steps: [missed by the propagated products, by the rebuilt ones]}

    keep[h] selects the origins with no input before k + h. Each entry has
    one share, 1 - R^2, per product.
    """
    s = scale(series, model.scaler)
    psi = observables(s, model.psi_scaler)
    nx = state_dim(model.p, model.q)
    out = {}
    for h, Z in trajectory(model, series, origins, STEPS).items():
        rows = keep[h]
        true, Z = psi[origins[rows] + h], Z[rows]
        parts = {"g": Z[:, model.p], "iob": Z[:, nx - 2], "cob": Z[:, nx - 1]}
        rebuilt = observables(parts, model.psi_scaler)
        total = np.sum((true - true.mean(axis=0)) ** 2, axis=0)
        out[h] = [
            np.sum((guess - true) ** 2, axis=0) / total
            for guess in (Z[:, nx + 1 :], rebuilt)
        ]
    return out


def stale(cases, signals, origins):
    shares = {(d, h): [] for d in D_GRID for h in STEPS}
    for job, own in cases.items():
        basal = evaluation._basal(job)
        keep = {h: still(signals[job], origins, basal, h) for h in STEPS}
        for d in D_GRID:
            series = evaluation._series(signals[job], basal, d)
            got = staleness(own[d, "edmd"].model, series, origins, keep)
            for h, value in got.items():
                shares[d, h].append(value)
    return {
        str(d): {
            str(h * SAMPLE_TIME): {
                name: dict(
                    zip(
                        OBSERVABLES,
                        np.median(np.array(shares[d, h])[:, i], 0).tolist(),
                        strict=True,
                    )
                )
                for i, name in enumerate(("propagated", "rebuilt"))
            }
            for h in STEPS
        }
        for d in D_GRID
    }


# Printing


def show(value, form="{:.3g}"):
    a, b, c = (form.format(v) for v in value)
    return f"{a} [{b}; {c}]"


def report(out):
    lines = ["1. Diagnostics: median [min; max] over the fitted models"]
    for m, by_d in out["models"].items():
        lines.append(f"\n{m}")
        for d, e in by_d.items():
            lines.append(
                f"  d = {d:>2}  cond {show(e['cond'])}, singular "
                f"{e['deficient']}/{e['models']}; dof {show(e['dof'])}; "
                f"pole {show(e['pole'], '{:.4f}')}, above 1: {e['unstable']}; "
                f"outside 0-1000: {e['outside']} of {e['predictions']}"
            )
            if "rank" in e:
                lines.append(
                    f"          rank {show(e['rank'])} of "
                    f"{show(e['full_rank'])}"
                )
    lines.append("\nEDMD, closure residual 1 - R^2 of one step, median")
    names = [str(key) for key in OBSERVABLES]
    lines.append("  d   " + "".join(f"{n:>10}" for n in names))
    for d, e in out["models"]["edmd"].items():
        cells = "".join(f"{e['closure'][n][0]:10.4f}" for n in OBSERVABLES)
        lines.append(f"  {d:<4}" + cells)

    lines += [
        "",
        "2. POST HOC. EDMD against ARX + IOB/COB, G_p: delta in % (patients "
        "better, of 30)",
        "   for d = " + ", ".join(map(str, D_GRID)),
    ]
    for name, what in (("all", "all"), ("still", "no input before target")):
        for minutes, by_d in out["fading"][name].items():
            cells = "".join(
                f"{100 * v['estimate']:+8.1f} ({v['better']:2d})"
                for v in by_d.values()
            )
            lines.append(f"  {what:<23}{minutes:>4} min{cells}")

    lines += [
        "",
        "3. POST HOC. No input before the target. Share of the variance of "
        "g IOB missed,",
        "   propagated / rebuilt from propagated g and IOB, median",
    ]
    key = list(OBSERVABLES)[1]
    for d, by_h in out["stale"].items():
        cells = "".join(
            f"{m:>5} min {v['propagated'][key]:.2f}/{v['rebuilt'][key]:.2f}"
            for m, v in by_h.items()
        )
        lines.append(f"  d = {d:>2}{cells}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Model diagnostics.")
    parser.add_argument("--rehearsal", action="store_true")
    args = parser.parse_args(argv)
    make = evaluation.rehearsal if args.rehearsal else evaluation.official
    source = make()
    folder = evaluation.ROOT / source.mode
    files, _ = load(source, folder)
    signals = {
        job: evaluation._read(job.path(folder / "signals"), job)[0]
        for job in files
    }
    cases = {
        job: evaluation.load_cases(job.path(folder / "models"), job)
        for job in files
    }
    origins = next(iter(files.values()))["origins"]
    out = {
        "models": promised(cases, files),
        "fading": fading(files, signals),
        "stale": stale(cases, signals, origins),
    }
    path = folder / "diagnostics.json"
    path.write_text(json.dumps(out, indent=1))
    print(report(out))
    print(f"\nwritten to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
