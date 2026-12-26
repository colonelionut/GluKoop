"""Stage 8: the charts. Each one is a matplotlib canvas inside Qt."""

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MultipleLocator

from app import theme
from app.store import NAMES, clock, eigenvalues
from glukoop.predictors import column
from glukoop.simulate import SAMPLE_TIME, STEPS_PER_DAY
from glukoop.splits import D_GRID, HORIZON, TEST_END, TEST_START

PAST = 12 * 60 // SAMPLE_TIME  # steps shown before now
AHEAD = HORIZON + 3


class Chart(FigureCanvasQTAgg):
    def __init__(self):
        surface = theme.active().surface
        super().__init__(Figure(layout="constrained", facecolor=surface))

    def style(self, ax, ylabel=None):
        t = theme.active()
        ax.set_facecolor(t.surface)
        ax.grid(axis="y", color=t.grid, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(t.line)
        ax.tick_params(colors=t.muted, labelsize=theme.small())
        if ylabel:
            ax.set_ylabel(ylabel, color=t.muted, fontsize=theme.small())


class ForecastChart(Chart):
    """Glucose, inputs and error around "now". One column, or one per model.

    show() builds the axes; move() only shifts them and changes the data,
    so the replay never runs a model.
    """

    def resizeEvent(self, event):
        self.figure.set_layout_engine("constrained")
        super().resizeEvent(event)

    def draw(self):
        # The layout is the slow part of a frame: compute it once.
        super().draw()
        self.figure.set_layout_engine("none")

    def show(self, session, names, d, minutes, side_by_side):
        self.session, self.d, self.minutes = session, d, minutes
        groups = [[name] for name in names] if side_by_side else [names]
        self.figure.clear()
        self.figure.set_layout_engine("constrained")
        axes = self.figure.subplots(
            4,
            len(groups),
            sharex=True,
            sharey="row",
            squeeze=False,
            height_ratios=(5, 1, 1, 1.8),
        )
        self.columns = [
            self._column(axes[:, i], group, i == 0, len(groups))
            for i, group in enumerate(groups)
        ]

    def _column(self, axes, names, first, n_columns):
        s, gp = self.session.signals, self.session.signals["gp"]
        test = slice(TEST_START, TEST_END)
        glucose, carbs, insulin, error = axes
        labels = ("mg/dL", "carbs, g", "insulin, U", "error, mg/dL")
        for ax, label in zip(axes, labels, strict=True):
            self.style(ax, label if first else None)

        glucose.axhspan(70, 180, color=theme.active().target, zorder=0)
        top = 1.15 * max(240, gp[test].max(), s["cgm"][test].max())
        glucose.set_ylim(min(30, gp[test].min() - 10), top)
        art = {"axes": axes, "names": names, "models": {}}
        (art["cgm"],) = glucose.plot(
            [],
            [],
            ".",
            color=theme.active().sensor,
            markersize=3,
            label="CGM (measured)",
        )
        (art["future"],) = glucose.plot(
            [], [], ":", color=theme.active().ink, linewidth=1.3, alpha=0.6
        )
        (art["gp"],) = glucose.plot(
            [],
            [],
            color=theme.active().truth,
            linewidth=1.8,
            label="True plasma glucose",
        )
        theme.glow(art["gp"], 1.8)
        worst = 0
        for name in names:
            color, style = (
                theme.active().models[name],
                "--" if name == "persistence" else "-",
            )
            # The chosen model, the first name, is drawn above the others.
            order = 3 + (len(names) - names.index(name)) / 10
            line = {"color": color, "linestyle": style, "zorder": order}
            (trace,) = glucose.plot([], [], **line, linewidth=1.1, alpha=0.65)
            (fan,) = glucose.plot(
                [], [], **line, linewidth=2.6, label=NAMES[name]
            )
            theme.glow(fan, 2.6)
            (dot,) = glucose.plot(
                [],
                [],
                "o",
                color=color,
                markersize=8,
                mec=theme.active().surface,
                mew=1.5,
                zorder=order + 1,
            )
            (err,) = error.plot([], [], **line, linewidth=1.6)
            art["models"][name] = (trace, fan, dot, err)
            _, e = self.session.error(name, self.d, self.minutes)
            if np.isfinite(e).any():
                worst = max(worst, np.nanpercentile(np.abs(e), 99.5))
        handles = glucose.get_legend_handles_labels()[0]
        legend = glucose.legend(
            handles=[*handles[1:], art["cgm"]],  # last: it can be hidden
            loc="upper left",
            fontsize=theme.small(),
            frameon=False,
            ncols=5 if n_columns == 1 else 2,
            borderpad=0,
        )

        art["sensor"] = (legend.legend_handles[-1], legend.get_texts()[-1])

        food = s["carbs"][test] + s["rescue"][test]
        carbs.set_ylim(0, max(food.max() * 1.15, 1))
        insulin.set_ylim(0, max(s["insulin"][test].max() * 1.15, 0.1))
        art["carbs"] = carbs.vlines(
            [], 0, 0, color=theme.active().meal, linewidth=2.5
        )
        art["rescue"] = carbs.vlines(
            [], 0, 0, color=theme.active().rescue, linewidth=2.5
        )
        art["insulin"] = insulin.vlines(
            [], 0, 0, color=theme.active().insulin, linewidth=2
        )
        limit = max(20, worst * 1.05)
        error.set_ylim(-limit, limit)
        error.axhline(0, color=theme.active().line, linewidth=1)
        art["now"] = [
            ax.axvline(0, color=theme.active().line, linewidth=1)
            for ax in axes
        ]
        return art

    def move(self, now, reveal):
        """Draw the state of the device at the absolute step now."""
        self._time_axis(24, lambda x, _: clock(round(x))[1])
        self._show_sensor(True)
        s, row = self.session.signals, now - TEST_START
        past = np.arange(now - PAST, now + 1)
        stop = min(now + AHEAD, TEST_END - 1)
        future = np.arange(now, stop + 1)
        seen = np.arange(past[0], (stop if reveal else now) + 1)
        for art in self.columns:
            art["cgm"].set_data(past, s["cgm"][past])
            art["gp"].set_data(past, s["gp"][past])
            shown = future if reveal else future[:0]
            art["future"].set_data(shown, s["gp"][shown])
            for key in ("carbs", "rescue", "insulin"):
                k = seen[s[key][seen] > 0]
                art[key].set_segments(
                    [((x, 0), (x, y)) for x, y in zip(k, s[key][k])]
                )
            for name, (trace, fan, dot, err) in art["models"].items():
                path = self.session.forecast(name, self.d)[row]
                ahead = now + 1 + np.arange(HORIZON)
                fan.set_data(np.r_[now, ahead], np.r_[s["cgm"][now], path])
                h = column(self.minutes)
                dot.set_data([ahead[h]], [path[h]])
                steps, values = self.session.ahead(name, self.d, self.minutes)
                keep = (steps >= past[0]) & (steps <= now)
                trace.set_data(steps[keep], values[keep])
                trace.set(linewidth=1.1, alpha=0.65)
                steps, e = self.session.error(name, self.d, self.minutes)
                err.set_data(steps[keep], e[keep])
            for line in art["now"]:
                line.set_xdata([now, now])
            art["axes"][0].set_xlim(now - PAST, now + AHEAD)
        self.draw_idle()

    def whole(self):
        """All the test days: the truth and what had been forecast."""

        def day(x, _):
            return f"Day {clock(round(x))[0]}" if x < TEST_END else ""

        self._time_axis(STEPS_PER_DAY, day)
        self._show_sensor(False)
        s, test = self.session.signals, np.arange(TEST_START, TEST_END)
        for art in self.columns:
            art["cgm"].set_data([], [])
            art["future"].set_data([], [])
            art["gp"].set_data(test, s["gp"][test])
            for key in ("carbs", "rescue", "insulin"):
                k = test[s[key][test] > 0]
                art[key].set_segments(
                    [((x, 0), (x, y)) for x, y in zip(k, s[key][k])]
                )
            for name, (trace, fan, dot, err) in art["models"].items():
                fan.set_data([], [])
                dot.set_data([], [])
                trace.set_data(*self.session.ahead(name, self.d, self.minutes))
                trace.set(linewidth=1.5, alpha=0.9)
                err.set_data(*self.session.error(name, self.d, self.minutes))
            for line in art["now"]:
                line.set_xdata([TEST_START, TEST_START])
            art["axes"][0].set_xlim(TEST_START, TEST_END)
        self.draw_idle()

    def _show_sensor(self, visible):
        for art in self.columns:
            for item in art["sensor"]:
                item.set_visible(visible)

    def _time_axis(self, spacing, label):
        for art in self.columns:
            axis = art["axes"][-1].xaxis
            axis.set_major_locator(MultipleLocator(spacing))
            axis.set_major_formatter(FuncFormatter(label))


class LearningCurve(Chart):
    """RMSE of the chosen patient against the days of training data."""

    def show(self, session, names, minutes):
        self.figure.clear()
        ax = self.figure.subplots()
        self.style(ax, f"RMSE at {minutes} min, mg/dL")
        for name in names:
            y = [session.rmse(name, d, minutes) for d in D_GRID]
            style = "--" if name == "persistence" else "-"
            ax.plot(
                D_GRID,
                y,
                style,
                color=theme.active().models[name],
                linewidth=2,
                marker="o",
                markersize=8,
                mec=theme.active().surface,
                mew=1.5,
                label=NAMES[name],
            )
        ax.set_xticks(D_GRID)
        ax.set_xlabel(
            "days of training data",
            color=theme.active().muted,
            fontsize=theme.small(),
        )
        ax.margins(y=0.2)
        ax.legend(fontsize=theme.small(), frameon=False)
        self.draw_idle()


class EigenvalueChart(Chart):
    """The learned eigenvalues in the complex plane, one panel per model."""

    def show(self, session, names, d):
        self.figure.clear()
        names = [n for n in names if session.model(n, d) is not None]
        if not names:
            self.draw_idle()
            return
        axes = self.figure.subplots(
            1, len(names), squeeze=False, sharex=True, sharey=True
        )[0]
        circle = np.exp(1j * np.linspace(0, 2 * np.pi, 400))
        for ax, name in zip(axes, names, strict=True):
            self.style(ax, "imaginary part" if ax is axes[0] else None)
            ax.plot(
                circle.real,
                circle.imag,
                color=theme.active().line,
                linewidth=1,
            )
            z = eigenvalues(session.model(name, d))
            ax.plot(
                z.real,
                z.imag,
                "o",
                color=theme.active().models[name],
                markersize=8,
                mec=theme.active().surface,
                mew=1.2,
            )
            ax.set(aspect="equal", xlim=(-1.15, 1.15), ylim=(-1.15, 1.15))
            ax.set_xlabel(
                "real part", color=theme.active().muted, fontsize=theme.small()
            )
            ax.set_title(
                f"{NAMES[name]}\nlargest modulus {np.abs(z).max():.4f}",
                fontsize=theme.small() + 1.5,
                color=theme.active().ink,
            )
        self.draw_idle()


class DeltaChart(Chart):
    """The primary result: δ, its interval and the ±5% margin."""

    def show(self, primary):
        self.figure.clear()
        ax = self.figure.subplots()
        self.style(ax)
        ax.grid(axis="x", color=theme.active().grid, linewidth=0.8)
        ax.axvspan(-5, 5, color=theme.active().target, zorder=0)
        ax.axvline(0, color=theme.active().line, linewidth=1)
        for x in (-5, 5):
            ax.axvline(
                x, color=theme.active().line, linewidth=1, linestyle="--"
            )
        color = theme.active().models["edmd"]
        delta = 100 * np.asarray(primary["delta"])
        for y, r in enumerate(primary["results"]):
            jitter = np.linspace(-0.16, 0.16, len(delta))
            ax.plot(
                delta[:, y],
                y + 0.02 + jitter,
                "o",
                color=theme.active().sensor,
                markersize=3.5,
            )
            ax.plot([100 * r["low"], 100 * r["high"]], [y, y], color=color)
            ax.plot(
                100 * r["estimate"],
                y,
                "o",
                color=color,
                markersize=9,
                mec=theme.active().surface,
                mew=1.5,
            )
        ax.set_yticks(
            range(len(primary["results"])),
            [f"{r['d']} days" for r in primary["results"]],
        )
        ax.invert_yaxis()
        ax.set_xlabel(
            "δ: error of EDMD relative to ARX + IOB/COB, %   "
            "(left: EDMD is better)",
            color=theme.active().muted,
            fontsize=theme.small(),
        )
        self.draw_idle()
