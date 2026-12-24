"""Stage 7: figures of the descriptive analyses.

    PYTHONPATH=. python scripts/describe_figures.py --rehearsal
    PYTHONPATH=. python scripts/describe_figures.py

Reads descriptive.json (scripts/describe.py) and quiet_origins.json
(scripts/quiet_origins.py). The official figures go to docs/figures/, those
of the rehearsal to data/evaluation/rehearsal/figures/.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize

from glukoop.descriptive import BANDS, TERTILES
from glukoop.evaluation import ROOT

# Order of the patient file; colours safe for colour-blind readers.
GROUPS = (
    ("Adolescents", slice(0, 10), "#0072B2", "o"),
    ("Adults", slice(10, 20), "#6B6B6B", "s"),
    ("Children", slice(20, 30), "#D55E00", "^"),
)
MODELS = (
    ("arx", "ARX", "#6B6B6B", "s", ":"),
    ("arx_iob_cob", "ARX + IOB/COB", "#0072B2", "o", "--"),
    ("edmd", "EDMD", "#D55E00", "^", "-"),
    ("dmdc", "DMDc", "#007A5A", "D", "-."),
)
STYLE = {
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.titlelocation": "left",
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.frameon": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
}
FEW = 5  # patients: under this, a cell of the map is hatched
LIMIT = 6  # mg/dL, end of the colour scale of the map


def deltas(all_origins, quiet, days):
    """Delta of every patient, by age group, over all and quiet origins."""
    fig, axes = plt.subplots(
        1, 2, figsize=(7.2, 3.6), sharey=True, layout="constrained"
    )
    spread = np.linspace(-0.09, 0.09, 10)
    titles = (
        "All prediction times",
        "No meal, rescue or bolus in the next hour",
    )
    for ax, delta, title in zip(
        axes, (all_origins, quiet), titles, strict=True
    ):
        ax.axhspan(-5, 5, color="#E6E6E6", lw=0, zorder=0, label="Within 5%")
        ax.axhline(0, color="black", lw=0.8, zorder=1)
        for g, (name, rows, color, marker) in enumerate(GROUPS):
            for i in range(len(days)):
                x = i + (g - 1) * 0.27
                y = np.sort(100 * delta[rows, i])
                ax.scatter(
                    x + spread,
                    y,
                    s=14,
                    marker=marker,
                    color=color,
                    alpha=0.65,
                    lw=0,
                    label=name if i == 0 else None,
                )
                ax.plot(
                    [x - 0.12, x + 0.12], [np.median(y)] * 2, color, lw=2.2
                )
        ax.set_xticks(range(len(days)), days)
        ax.set_xlabel("Days of training data")
        ax.set_title(title)
    axes[0].set_ylabel("RMSE difference, EDMD minus\nARX + IOB/COB (%)")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncols=4,
    )
    return fig


def number(v):
    """One decimal, with a sign unless it rounds to 0."""
    text = f"{v:+.1f}".replace("-", "\N{MINUS SIGN}")
    return "0.0" if text[1:] == "0.0" else text


def state_map(maps, days):
    """Median RMSE difference by CGM at the origin and IOB tertile."""
    fig, axes = plt.subplots(
        1, len(days), figsize=(7.2, 2.9), sharey=True, layout="constrained"
    )
    norm = Normalize(-LIMIT, LIMIT)
    for ax, d in zip(axes, days, strict=True):
        m = maps[str(d)]
        value = np.array(m["median"], dtype=float)  # None becomes NaN
        image = ax.imshow(value, cmap="PuOr_r", norm=norm, aspect="auto")
        for (i, j), v in np.ndenumerate(value):
            n = m["patients"][i][j]
            if n < FEW:
                ax.add_patch(
                    plt.Rectangle(
                        (j - 0.5, i - 0.5), 1, 1, fc="white", ec="#BBBBBB",
                        hatch="////", lw=0,
                    )
                )  # fmt: skip
                continue
            dark = abs(v) > 0.7 * LIMIT
            ax.text(
                j, i, f"{number(v)}\nn = {n}", ha="center", va="center",
                fontsize=8, color="white" if dark else "black",
            )  # fmt: skip
        ax.set_xticks(range(3), ("low", "mid", "high"))
        ax.set_title(f"{d} days")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        ax.invert_yaxis()
    assert len(TERTILES) == 3
    axes[0].set_yticks(range(len(BANDS)), BANDS)
    axes[0].set_ylabel("CGM at prediction time (mg/dL)")
    fig.supxlabel(
        "Insulin on board, third of the patient's own values", size=9
    )
    bar = fig.colorbar(image, ax=axes, extend="both", ticks=[-6, -3, 0, 3, 6])
    bar.set_label("EDMD minus ARX + IOB/COB,\nRMSE (mg/dL)")
    return fig


def consistency(table, days):
    """Share of the cases in which the impulse response has the right sign."""
    fig, axes = plt.subplots(
        1, 2, figsize=(7.2, 3.0), sharey=True, layout="constrained"
    )
    titles = ("Insulin lowers glucose", "Carbohydrates raise glucose")
    for ax, key, title in zip(axes, ("insulin", "carbs"), titles, strict=True):
        for name, label, color, marker, dash in MODELS:
            y = [table[name][str(d)][key] for d in days]
            ax.plot(
                range(len(days)), y, dash, color=color, marker=marker, ms=5,
                label=label, clip_on=False,
            )  # fmt: skip
        ax.set_xticks(range(len(days)), days)
        ax.set_xlabel("Days of training data")
        ax.set_title(title)
        ax.set_ylim(0, 104)
        ax.grid(axis="y", color="#E5E5E5", lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Fitted models with\nthe right sign (%)")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncols=4,
    )
    return fig


def draw(folder):
    """{file name: figure}"""
    out = json.loads((folder / "descriptive.json").read_text())
    quiet = json.loads((folder / "quiet_origins.json").read_text())
    days = out["d"]
    with plt.rc_context(STYLE):
        return {
            "delta_by_patient.png": deltas(
                np.array(out["delta"]), np.array(quiet["delta"]), days
            ),
            "state_map.png": state_map(out["state_map"], days),
            "impulse_signs.png": consistency(out["consistency"], days),
        }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Figures of Stage 7.")
    parser.add_argument("--rehearsal", action="store_true")
    args = parser.parse_args(argv)
    folder = ROOT / ("rehearsal" if args.rehearsal else "official")
    target = folder / "figures" if args.rehearsal else Path("docs/figures")
    target.mkdir(parents=True, exist_ok=True)
    for name, fig in draw(folder).items():
        with plt.rc_context(STYLE):
            fig.savefig(target / name, dpi=300)
        plt.close(fig)
        print(target / name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
