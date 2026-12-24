"""Stage 7: the descriptive analyses, at 60 minutes. No test is run.

    PYTHONPATH=. python scripts/describe.py --rehearsal   # replicate 0
    PYTHONPATH=. python scripts/describe.py               # official

Reads only the files saved by scripts/evaluate.py and writes
descriptive.json next to them; scripts/describe_figures.py draws it. The
definitions are in PROTOCOL.md, Stage 7. The origins of the replicates of a
patient are taken together, except for the time lag.
"""

import argparse
import json
import sys

import numpy as np
from analyze import PRIMARY, load, require, rmse_table

from glukoop import descriptive as ds
from glukoop import evaluation
from glukoop.predictors import column
from glukoop.splits import D_GRID, SCORE_HORIZON, TEST_START
from glukoop.stats import N_PATIENTS, relative_difference
from glukoop.tuning import MODELS

PREDICTORS = evaluation.PREDICTORS


def gather(files, signals):
    """[patient]: the series that the analyses need, joined over replicates."""
    patients = []
    for i in range(N_PATIENTS):
        own = [job for job in files if job.patient_index == i]
        require(own, f"patient {i} is missing")
        origins = files[own[0]]["origins"]
        at = origins - TEST_START + SCORE_HORIZON
        join = np.concatenate
        entry = {
            key: join([files[j][key][at] for j in own])
            for key in evaluation.TRUTHS
        }
        entry["now"] = join([signals[j]["cgm"][origins] for j in own])
        entry["target"] = origins + SCORE_HORIZON
        entry["whole"] = [signals[j]["gp"] for j in own]
        entry["iob"] = {
            d: join([files[j][f"iob_d{d:02d}"] for j in own]) for d in D_GRID
        }
        entry["pred"] = {
            (m, d): join(
                [files[j][f"{m}_d{d:02d}"][:, column(60)] for j in own]
            )
            for m in PREDICTORS
            for d in D_GRID
        }
        for key, x in entry["pred"].items():
            require(np.isfinite(x).all(), f"patient {i}, {key}: not finite")
        patients.append(entry)
    return patients


def lag(entry, model, d):
    parts = np.split(entry["pred"][model, d], len(entry["whole"]))
    return ds.time_lag(
        [
            ds.lag_correlations(x, entry["target"], gp)
            for x, gp in zip(parts, entry["whole"], strict=True)
        ]
    )


def by_model(patients, analyse):
    """{model: {d: [one value per patient]}}"""
    return {
        m: {str(d): [analyse(x, m, d) for x in patients] for d in D_GRID}
        for m in PREDICTORS
    }


def maps(patients):
    """{d: median difference, patients and origins behind each cell}"""
    out = {}
    for d in D_GRID:
        pairs = [
            ds.state_map(
                x["pred"]["edmd", d],
                x["pred"]["arx_iob_cob", d],
                x["gp"],
                x["now"],
                x["iob"][d],
            )
            for x in patients
        ]
        diff = np.array([p[0] for p in pairs])
        used = np.isfinite(diff)
        count = np.where(used, np.array([p[1] for p in pairs]), 0)
        median = [
            [
                float(np.median(diff[used[:, i, j], i, j]))
                if used[:, i, j].any()
                else None
                for j in range(diff.shape[2])
            ]
            for i in range(diff.shape[1])
        ]
        out[str(d)] = {
            "median": median,
            "patients": used.sum(axis=0).tolist(),
            "origins": count.sum(axis=0).tolist(),
        }
    return out


def consistency(folder, jobs):
    """{model: {d: percentage of cases with the right sign}}"""
    sums = {(m, d): [] for m in MODELS for d in D_GRID}
    for job in jobs:
        cases = evaluation.load_cases(job.path(folder / "models"), job)
        for m, d in sums:
            sums[m, d].append(ds.impulse_sum(cases[d, m].model))
    out = {}
    for m in MODELS:
        out[m] = {}
        for d in D_GRID:
            s = np.array(sums[m, d])
            right = np.column_stack([s[:, 0] < 0, s[:, 1] > 0])
            out[m][str(d)] = {
                "insulin": 100 * float(right[:, 0].mean()),
                "carbs": 100 * float(right[:, 1].mean()),
                "both": 100 * float(right.all(axis=1).mean()),
                "cases": len(s),
            }
    return out


def deltas(files):
    """delta of the primary endpoint: [patient][d]."""
    base, truth, minutes = PRIMARY
    return np.column_stack(
        [
            relative_difference(
                rmse_table(files, "edmd", d, truth, minutes),
                rmse_table(files, base, d, truth, minutes),
            )
            for d in D_GRID
        ]
    ).tolist()


def analysis(files, signals, folder):
    patients = gather(files, signals)

    def fit(x, m, d):
        return ds.calibration(x["pred"][m, d], x["gp"])

    def limits(x, m, d):
        return ds.bland_altman(x["pred"][m, d], x["gp"])

    def parts(x, m, d):
        return ds.decomposition(x["pred"][m, d], x["cgm"], x["gsc"], x["gp"])

    return {
        "d": list(D_GRID),
        "delta": deltas(files),
        "calibration": by_model(patients, fit),
        "bland_altman": by_model(patients, limits),
        "time_lag": by_model(patients, lag),
        "decomposition": by_model(patients, parts),
        "state_map": maps(patients),
        "consistency": consistency(folder, list(files)),
    }


# Printing


def spread(values, form="{:.2f}"):
    x = np.array([v for v in values if v is not None], dtype=float)
    if not x.size:
        return "-"
    a, b, c = (form.format(v) for v in (np.median(x), x.min(), x.max()))
    return f"{a} [{b}; {c}]"


def rows(title, table, cell):
    lines = ["", title]
    for m, by_d in table.items():
        cells = "  ".join(f"{cell(by_d[str(d)]):>22}" for d in D_GRID)
        lines.append(f"  {m:<12}{cells}")
    return lines


def report(out):
    lines = [
        "At 60 min against G_p: median [min; max] over the patients,",
        "for d = " + ", ".join(map(str, D_GRID)),
    ]
    c = out["calibration"]
    lines += rows(
        "Calibration, beta (ideal 1; above 1: too smooth)",
        c,
        lambda v: spread([x[1] for x in v]),
    )
    lines += rows(
        "Calibration, alpha, mg/dL (ideal 0)",
        c,
        lambda v: spread([x[0] for x in v], "{:.0f}"),
    )
    for name in ("all", *ds.BANDS):
        lines += rows(
            f"Bland-Altman, mean error, mg/dL, true G_p {name}",
            out["bland_altman"],
            lambda v, name=name: spread(
                [x[name]["bias"] for x in v], "{:.0f}"
            ),
        )
    lines += rows(
        "Bland-Altman, half-width of the limits of agreement, mg/dL",
        out["bland_altman"],
        lambda v: spread([1.96 * x["all"]["sd"] for x in v], "{:.0f}"),
    )
    lines += rows(
        "Time lag, minutes", out["time_lag"], lambda v: spread(v, "{:.0f}")
    )
    for key, what in (
        ("noise", "sensor noise"),
        ("delay", "physiological delay"),
        ("model", "error against G_p"),
    ):
        lines += rows(
            f"Part of the MSE against CGM, %: {what}",
            out["decomposition"],
            lambda v, key=key: spread(
                [100 * x[key] / x["rmse_cgm"] ** 2 for x in v], "{:.0f}"
            ),
        )
    lines += [
        "",
        "Where EDMD gains (-) or loses (+): median RMSE difference to "
        "ARX + IOB/COB, mg/dL",
        "rows: CGM at the origin; columns: IOB tertile; (patients)",
    ]
    for d, m in out["state_map"].items():
        lines.append(f"  d = {d}" + "".join(f"{t:>14}" for t in ds.TERTILES))
        for i, name in enumerate(ds.BANDS):
            cells = "".join(
                f"{'-' if v is None else f'{v:+.2f}':>9} ({n:2d})"
                for v, n in zip(m["median"][i], m["patients"][i], strict=True)
            )
            lines.append(f"  {name:<8}{cells}")
    lines += [
        "",
        "Right sign of the impulse response, % of the cases "
        "(insulin / carbs / both)",
    ]
    for m, by_d in out["consistency"].items():
        cells = "  ".join(
            "{insulin:5.0f} /{carbs:4.0f} /{both:4.0f}".format(**by_d[str(d)])
            for d in D_GRID
        )
        lines.append(f"  {m:<12}{cells}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Descriptive analyses.")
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
    out = analysis(files, signals, folder)
    path = folder / "descriptive.json"
    path.write_text(json.dumps(out, indent=1))
    print(report(out))
    print(f"\nwritten to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
