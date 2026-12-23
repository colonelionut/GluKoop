"""Stage 7, secondary: EDMD against ARX + IOB/COB over the quiet origins.

    PYTHONPATH=. python scripts/quiet_origins.py --rehearsal   # replicate 0
    PYTHONPATH=. python scripts/quiet_origins.py               # official

A test origin k is quiet if no input comes in the steps k + 1 ... k + 11: no
meal, no rescue, and insulin above basal of at most 1e-6 U. The input of step
k is allowed, since the predictors know it (PROTOCOL.md, Stage 7).

Reads only the files saved by scripts/evaluate.py, fits nothing, and writes
quiet_origins.json next to them. The primary result stays the one printed by
scripts/analyze.py, whatever this shows.
"""

import argparse
import json
import sys

import numpy as np
from analyze import PRIMARY, compare, load, table

from glukoop import evaluation
from glukoop.predictor_inputs import excess
from glukoop.predictors import column
from glukoop.splits import D_GRID, SCORE_HORIZON, TEST_START

PAIR = ("edmd", "arx_iob_cob")
MAX_EXCESS = 1e-6  # U per step: below any bolus, above rounding errors


def quiet(signals, origins, basal):
    """Which origins have no input in the steps k + 1 ... k + 11."""
    active = (
        (np.asarray(signals["carbs"]) > 0)
        | (np.asarray(signals["rescue"]) > 0)
        | (excess(signals["insulin"], basal) > MAX_EXCESS)
    )
    return np.array(
        [not active[k + 1 : k + SCORE_HORIZON].any() for k in origins]
    )


def restrict(arrays, keep):
    """A prediction file with only the origins in keep, for the pair."""
    if not keep.any():
        raise ValueError("no quiet origin")
    names = [f"{model}_d{d:02d}" for model in PAIR for d in D_GRID]
    return {
        "gp": arrays["gp"],
        "origins": arrays["origins"][keep],
        **{name: arrays[name][keep] for name in names},
    }


def error_share(arrays, keep, name, d):
    """The part of the squared error at 60 min that quiet origins hold."""
    target = arrays["gp"][arrays["origins"] - TEST_START + SCORE_HORIZON]
    pred = arrays[f"{name}_d{d:02d}"][:, column(60)]
    squared = (pred - target) ** 2
    return float(squared[keep].sum() / squared.sum())


def spread(values):
    return {
        "median": float(np.median(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def analysis(files, signals):
    """The comparison, with the number and the weight of quiet origins.

    files and signals are {job: arrays}. Counts and shares are per file.
    """
    keep = {
        job: quiet(signals[job], a["origins"], evaluation._basal(job))
        for job, a in files.items()
    }
    part = {job: restrict(a, keep[job]) for job, a in files.items()}
    return {
        **compare(part, *PRIMARY),
        "quiet_origins": spread([k.sum() for k in keep.values()]),
        "origins_per_file": int(next(iter(keep.values())).size),
        "error_share": {
            name: [
                spread(
                    [
                        error_share(a, keep[j], name, d)
                        for j, a in files.items()
                    ]
                )
                for d in D_GRID
            ]
            for name in PAIR
        },
        "mean_rmse": {
            name: [
                float(
                    np.mean(
                        [evaluation.score(a, name, d) for a in part.values()]
                    )
                )
                for d in D_GRID
            ]
            for name in PAIR
        },
    }


def report(out):
    count = out["quiet_origins"]
    lines = [
        "SECONDARY: EDMD against ARX + IOB/COB, 60 min, G_p, quiet origins",
        "(negative delta: EDMD is better; p-values are Holm-adjusted)",
        *table(out),
        "",
        f"Quiet origins per file, of {out['origins_per_file']}: median "
        f"{count['median']:.0f}, range {count['min']:.0f}-{count['max']:.0f}",
        "Mean RMSE over them, mg/dL, for d = " + ", ".join(map(str, D_GRID)),
    ]
    for name, values in out["mean_rmse"].items():
        lines.append(f"  {name:<12}" + "".join(f"{v:9.2f}" for v in values))
    lines.append("Their share of the squared error, median over the files")
    for name, values in out["error_share"].items():
        lines.append(
            f"  {name:<12}" + "".join(f"{v['median']:9.1%}" for v in values)
        )
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="The quiet origins.")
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
    out = analysis(files, signals)
    path = folder / "quiet_origins.json"
    path.write_text(json.dumps(out, indent=1))
    print(report(out))
    print(f"\nwritten to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
