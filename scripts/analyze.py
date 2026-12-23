"""Stage 7: the primary and the secondary comparisons.

    PYTHONPATH=. python scripts/analyze.py --rehearsal   # checks only
    PYTHONPATH=. python scripts/analyze.py               # OFFICIAL

Reads only the predictions saved by scripts/evaluate.py; fits nothing.

With --rehearsal nothing about the models is printed except the checks: the
contrast on seed 0 would reveal most of the official result (PROTOCOL.md,
Stage 5). It is written to data/evaluation/rehearsal/DO_NOT_OPEN.json, which
stays closed until the tag protocol-freeze exists.

The official results are printed and written to
data/evaluation/official/results.json.
"""

import argparse
import json
import sys
from dataclasses import asdict

import numpy as np

from glukoop import data, evaluation
from glukoop.evaluation import (
    PREDICTORS,
    TRUTHS,
    load_predictions,
    permutation_ratio,
    score,
)
from glukoop.predictors import column
from glukoop.splits import (
    D_GRID,
    HORIZON,
    TEST_END,
    TEST_START,
    test_origins,
)
from glukoop.stats import N_PATIENTS, primary, relative_difference, threshold
from glukoop.tuning import MODELS

PRIMARY = ("arx_iob_cob", "gp", 60)  # baseline, truth, minutes
SECONDARY = (  # PROTOCOL.md, Stage 7: the complete list
    ("arx_iob_cob", "gp", 30),
    ("arx_iob_cob", "gp", 120),
    ("arx_iob_cob", "cgm", 60),
    ("arx_iob_cob", "gsc", 60),
    ("arx", "gp", 60),
    ("dmdc", "gp", 60),
    ("persistence", "gp", 60),
)
PERMUTED = ("edmd", "arx_iob_cob")
MIN_MEDIAN_RATIO = 1.5  # the median RMSE rises by at least 50%


# Checks of the files


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def check_file(arrays, meta, signals, job, mode):
    """One prediction file: complete, and consistent with its signals."""
    name = job.name
    require(meta["mode"] == mode, f"{name}: made in mode {meta['mode']}")
    origins = np.asarray(test_origins())
    require(origins.size == 1992, "the test origins changed")
    require(np.array_equal(arrays["origins"], origins), f"{name}: origins")
    for key in TRUTHS:
        true = signals[key][TEST_START:TEST_END]
        require(np.array_equal(arrays[key], true), f"{name}: {key}")
    failed = {(c["d"], c["name"]): c["failed"] for c in meta["cases"]}
    require(
        set(failed) == {(d, m) for d in D_GRID for m in MODELS},
        f"{name}: cases",
    )
    now = np.repeat(signals["cgm"][origins, None], HORIZON, axis=1)
    for d in D_GRID:
        for model in PREDICTORS:
            pred = arrays[f"{model}_d{d:02d}"]
            label = f"{name}, d = {d}, {model}"
            require(pred.shape == (origins.size, HORIZON), f"{label}: shape")
            require(pred.dtype == np.float64, f"{label}: {pred.dtype}")
            if failed.get((d, model)):
                require(np.isnan(pred).all(), f"{label}: failed, not NaN")
            else:
                # inf is a model that diverged: kept, and scored as failed
                require(not np.isnan(pred).any(), f"{label}: NaN")
        same = np.array_equal(arrays[f"persistence_d{d:02d}"], now)
        require(same, f"{name}, d = {d}: persistence is not the CGM")


def load(source, out):
    """{job: arrays}, checked, and the metadata of the files."""
    folder = out / "predictions"
    names = {path.name for path in folder.glob("*")}
    require(
        names == {f"{job.name}.npz" for job in source.jobs},
        f"{folder}: {len(names)} files, not the {len(source.jobs)} expected",
    )
    files, metas = {}, []
    for job in source.jobs:
        arrays, meta = load_predictions(out, job)
        signals, _ = evaluation._read(job.path(out / "signals"), job)
        check_file(arrays, meta, signals, job, source.mode)
        files[job] = arrays
        metas.append(meta)
    for key in ("commit", "freeze_commit", "dirty", "versions", "resumed"):
        values = {json.dumps(meta[key]) for meta in metas}
        require(len(values) == 1, f"files with different {key}: {values}")
    return files, metas


# Errors


def rmse_table(files, model, d, truth, minutes):
    """One row per patient, one column per replicate; inf is a failure."""
    replicates = sorted({job.replicate for job in files})
    table = np.full((N_PATIENTS, len(replicates)), np.nan)
    for job, arrays in files.items():
        j = replicates.index(job.replicate)
        value = score(arrays, model, d, truth, minutes)
        table[job.patient_index, j] = value
    require(not np.isnan(table).any(), "a patient or a replicate is missing")
    return table


def compare(files, base, truth, minutes):
    """EDMD against base: the Results of primary, d_clin and d_stat."""
    delta = np.column_stack(
        [
            relative_difference(
                rmse_table(files, "edmd", d, truth, minutes),
                rmse_table(files, base, d, truth, minutes),
            )
            for d in D_GRID
        ]
    )
    results = primary(delta)
    return {
        "base": base,
        "truth": truth,
        "minutes": minutes,
        "delta": delta.tolist(),
        "results": [asdict(r) for r in results],
        "d_clin": threshold([r.clinical for r in results]),
        "d_stat": threshold([r.superior for r in results]),
    }


def failures(files, metas):
    """Per model: cases failed in tuning, and non-finite up to 60 minutes."""
    out = {}
    for model in MODELS:
        tuned = sum(
            c["failed"]
            for m in metas
            for c in m["cases"]
            if c["name"] == model
        )
        diverged = sum(
            not np.isfinite(a[f"{model}_d{d:02d}"][:, column(60)]).all()
            for a in files.values()
            for d in D_GRID
        )
        out[model] = {"tuning": tuned, "at 60 min": diverged}
    return out


def everything(files, metas):
    means = {
        model: [
            float(rmse_table(files, model, d, "gp", 60).mean()) for d in D_GRID
        ]
        for model in PREDICTORS
    }
    return {
        "d": list(D_GRID),
        "commit": metas[0]["commit"],
        "freeze_commit": metas[0]["freeze_commit"],
        "resumed": metas[0]["resumed"],
        "primary": compare(files, *PRIMARY),
        "secondary": [compare(files, *item) for item in SECONDARY],
        "failures": failures(files, metas),
        "mean_rmse_gp_60": means,
    }


# The permutation test (seed 0)


def permutation_test(files):
    """(passed, ratios): pooled over the models, so no contrast is shown."""
    ratios = np.array(
        [
            [
                [permutation_ratio(a, model, d) for a in files.values()]
                for d in D_GRID
            ]
            for model in PERMUTED
        ]
    )
    require(np.isfinite(ratios).all(), "a model failed: no permutation test")
    good = (ratios.min(axis=2) > 1) & (
        np.median(ratios, axis=2) >= MIN_MEDIAN_RATIO
    )
    return bool(good.all()), ratios.ravel()


# Printing


def table(comparison):
    lines = [
        "   d    delta   95% interval        p clin   p stat   p equiv"
        "  category"
    ]
    for r in comparison["results"]:
        lines.append(
            f"  {r['d']:2d}  {r['estimate']:+7.3f}  "
            f"[{r['low']:+.3f}; {r['high']:+.3f}]  "
            f"{r['p_clinical']:8.2g} {r['p_statistical']:8.2g} "
            f"{r['p_equivalence']:8.2g}  {r['category']}"
        )
    lines.append(
        f"  d_clin = {comparison['d_clin']}, d_stat = {comparison['d_stat']}"
    )
    return lines


def report(results):
    first = results["primary"]
    lines = [
        "PRIMARY: EDMD against ARX + IOB/COB, RMSE at 60 min against G_p",
        "(negative delta: EDMD is better; p-values are Holm-adjusted)",
        *table(first),
        "",
        "Mean RMSE at 60 min against G_p, mg/dL, for d = "
        + ", ".join(map(str, D_GRID)),
    ]
    for model, values in results["mean_rmse_gp_60"].items():
        lines.append(
            f"  {model:<12}" + "".join(f"{value:9.2f}" for value in values)
        )
    lines.append("")
    for model, count in results["failures"].items():
        lines.append(
            f"  {model:<12} failures: {count['tuning']} in the tuning, "
            f"{count['at 60 min']} at 60 min"
        )
    for item in results["secondary"]:
        lines += [
            "",
            f"Secondary: EDMD against {item['base']}, {item['minutes']} min, "
            f"against {item['truth']}",
            *table(item),
        ]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="The primary analysis.")
    parser.add_argument("--rehearsal", action="store_true")
    args = parser.parse_args(argv)
    make = evaluation.rehearsal if args.rehearsal else evaluation.official
    source = make()
    out = evaluation.ROOT / source.mode

    files, metas = load(source, out)
    print(f"{len(files)} files, {len(test_origins())} origins each: checked")
    results = everything(files, metas)
    if args.rehearsal:
        total = sum(sum(c.values()) for c in results["failures"].values())
        print(f"failed models, all models together: {total}")
        passed, ratios = permutation_test(files)
        print(
            f"permutation test: {'PASS' if passed else 'FAIL'}  (ratios: "
            f"smallest {ratios.min():.2f}, median {np.median(ratios):.2f})"
        )
        path = out / "DO_NOT_OPEN.json"
        path.write_text(json.dumps(results, indent=1))
        print(f"contrast written to {path}: closed until {data.FREEZE_TAG}")
        return 0 if passed else 1
    path = out / "results.json"
    path.write_text(json.dumps(results, indent=1))
    print(report(results))
    print(f"\nwritten to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
