"""The interface: its data layer, and the window without a screen."""

import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PyQt6")

from PyQt6.QtCore import QPointF, Qt  # noqa: E402
from PyQt6.QtWidgets import QApplication, QPushButton  # noqa: E402

from app import theme  # noqa: E402
from app.store import MINUTES, NAMES, Store, clock, eigenvalues  # noqa: E402
from app.window import MAX_COMPARED, MainWindow  # noqa: E402
from glukoop import evaluation, runner, splits  # noqa: E402
from glukoop.splits import D_GRID, TEST_END, TEST_START  # noqa: E402
from glukoop.tuning import MODELS, Config, refit  # noqa: E402

PATIENT = 3


def signals(basal):
    """29 days that look like a patient; nothing is simulated."""
    rng = np.random.default_rng(1)
    t = np.arange(TEST_END)
    gp = (
        140
        + 45 * np.sin(2 * np.pi * t / 90)
        + np.cumsum(rng.normal(0, 0.05, t.size))
    )
    carbs = np.where(rng.random(t.size) < 0.015, 50.0, 0.0)
    return {
        "gp": gp,
        "gsc": gp,
        "cgm": gp + rng.normal(0, 3, t.size),
        "insulin": 5 * basal + np.roll(carbs, 1) / 10,
        "carbs": carbs,
        "rescue": np.zeros(t.size),
    }


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    """A results folder: two replicates of one patient, and results.json."""
    folder = tmp_path_factory.mktemp("results")
    basal = runner.patients()[PATIENT].basal
    whole = signals(basal)
    cases = {}
    for d in D_GRID:
        series = evaluation._series(whole, basal, d)
        for name in MODELS:
            config = Config(name, 3, 6, 0.5 if name == "dmdc" else 1e-2)
            model = refit(config, series, d)
            cases[d, name] = evaluation.Case(config, 1.0, model)
    cases[3, "arx"] = evaluation.Case(None, float("inf"), None)  # a failure
    for job in runner.jobs(replicates=(1, 4), patient_indices=[PATIENT]):
        meta = runner.metadata(job)
        runner.write_npz(job.path(folder / "signals"), whole, meta)
        evaluation.save_cases(job.path(folder / "models"), job, cases)
    row = {"estimate": 0.0, "low": -0.01, "high": 0.01, "category": "x"}
    results = {
        "d": list(D_GRID),
        "primary": {
            "delta": np.zeros((30, 4)).tolist(),
            "results": [{"d": d, **row} for d in D_GRID],
        },
        "mean_rmse_gp_60": {"edmd": [1.0, 2.0, 3.0, 4.0]},
    }
    (folder / "results.json").write_text(json.dumps(results))
    return folder


@pytest.fixture(scope="module")
def session(root):
    return Store(root).load(PATIENT, 1)


@pytest.fixture
def window(root):
    app = QApplication.instance() or QApplication([])
    window = MainWindow(Store(root))
    window.app = app  # Qt needs a reference to stay alive
    window.show()
    yield window
    window.pause()
    window.close()


def test_store_lists_only_complete_jobs(root):
    store = Store(root)
    assert store.patients() == [(PATIENT, "adolescent#004")]
    assert store.replicates(PATIENT) == [1, 4]


def test_store_without_files(tmp_path):
    with pytest.raises(FileNotFoundError, match="make_demo"):
        Store(tmp_path)


def test_clock():
    assert clock(TEST_START) == (1, "00:00")
    assert clock(TEST_START + 288 + 13) == (2, "01:05")


def test_forecasts_are_those_of_the_evaluation(session):
    official = evaluation.predict_cases(
        session.signals, session.basal, session.cases
    )
    for d in D_GRID:
        for name in evaluation.PREDICTORS:
            expected = official[f"{name}_d{d:02d}"]
            np.testing.assert_array_equal(session.forecast(name, d), expected)


def test_rmse_is_the_one_of_the_evaluation(session):
    arrays = evaluation.predict_cases(
        session.signals, session.basal, session.cases
    )
    for minutes in MINUTES:
        expected = evaluation.score(arrays, "edmd", 7, "gp", minutes)
        assert session.rmse("edmd", 7, minutes) == expected


def test_a_past_forecast_is_placed_at_its_target(session):
    steps, values = session.ahead("arx_iob_cob", 21, 60)
    assert steps[0] == splits.test_origins()[0] + 12
    assert values[5] == session.forecast("arx_iob_cob", 21)[5, 11]
    at, error = session.error("arx_iob_cob", 21, 60)
    assert at[5] == steps[5]
    assert error[5] == values[5] - session.signals["gp"][steps[5]]


def test_parameters(session):
    edmd, dmdc = (session.parameters(n, 7) for n in ("edmd", "dmdc"))
    assert (edmd["p (glucose lags)"], edmd["λ (ridge)"]) == ("3", "0.01")
    assert edmd["Rank (DMDc)"] == "–" and dmdc["Rank (DMDc)"] != "–"
    assert session.parameters("persistence", 7)["Spectral radius"] == "–"
    assert session.parameters("arx", 3)["RMSE at 60 min"] == "inf"


@pytest.mark.parametrize("name, n", [("arx_iob_cob", 3), ("edmd", 3 + 6)])
def test_only_learned_eigenvalues(session, name, n):
    assert eigenvalues(session.model(name, 7)).size == n


def test_every_choice_can_be_shown(window):
    window.compared["persistence"].setChecked(True)
    for tab in range(window.tabs.count()):
        window.tabs.setCurrentIndex(tab)
        for box in (window.days, window.model, window.minutes):
            for i in range(box.count()):
                box.setCurrentIndex(i)
        window.app.processEvents()
        window.grab()


@pytest.mark.parametrize("name", theme.THEMES)
def test_every_theme(root, name):
    app = QApplication.instance() or QApplication([])
    try:
        theme.use(name, app)
        window = MainWindow(Store(root))
        for key in NAMES:
            assert not theme.equation(key).isNull()
            assert key in theme.active().models
        for tab in range(window.tabs.count()):
            window.tabs.setCurrentIndex(tab)
            window.grab()
        window.close()
    finally:
        theme.use("blackboard", app)


def test_at_most_two_models_are_compared(window):
    for box in window.compared.values():
        if box.isEnabled():
            box.setChecked(True)
    assert len(window.names) == 1 + MAX_COMPARED
    window.model.setCurrentIndex(1)  # now one of the compared models
    assert window.names[0] == "arx_iob_cob"
    assert len(set(window.names)) == len(window.names)


def test_the_future_is_hidden_until_asked(window):
    window.slider.setValue(500)
    (art,) = window.chart.columns
    now = window.now
    assert art["gp"].get_xdata()[-1] == now
    assert art["future"].get_xdata().size == 0
    trace, fan, _, error = art["models"]["edmd"]
    assert trace.get_xdata()[-1] == error.get_xdata()[-1] == now
    expected = window.session.forecast("edmd", 21)[500]
    np.testing.assert_array_equal(fan.get_ydata()[1:], expected)
    window.reveal.setChecked(True)
    assert art["future"].get_xdata()[-1] > now


def test_side_by_side_has_one_column_per_model(window):
    window.side.setChecked(True)
    assert [c["names"] for c in window.chart.columns] == [
        ["edmd"],
        ["arx_iob_cob"],
    ]


def test_replay_moves_and_stops_at_the_end(window):
    window.slider.setValue(window.slider.maximum() - 1)
    window.toggle()
    assert window.timer.isActive()
    window.pending = 3.0
    window.tick()
    assert window.slider.value() == window.slider.maximum()
    assert not window.timer.isActive()
    assert window.whole.isChecked()  # it ends with the whole week
    window.toggle()  # from the end, it starts again
    assert window.slider.value() == 0
    assert not window.whole.isChecked()


def test_whole_week_shows_the_truth_and_every_forecast(window):
    window.whole.setChecked(True)
    (art,) = window.chart.columns
    np.testing.assert_array_equal(
        art["gp"].get_ydata(),
        window.session.signals["gp"][TEST_START:TEST_END],
    )
    for name in window.names:
        trace, fan, _, error = art["models"][name]
        steps, values = window.session.ahead(name, 21, 60)
        np.testing.assert_array_equal(trace.get_xdata(), steps)
        np.testing.assert_array_equal(trace.get_ydata(), values)
        assert error.get_xdata().size == steps.size
        assert len(fan.get_xdata()) == 0
    window.slider.setValue(700)  # and back to one moment
    assert not window.whole.isChecked()
    assert art["gp"].get_xdata()[-1] == window.now


def test_the_whole_week_stays_when_the_model_changes(window):
    window.whole.setChecked(True)
    window.model.setCurrentIndex(3)
    assert window.whole.isChecked()
    (art,) = window.chart.columns
    assert art["gp"].get_xdata().size == TEST_END - TEST_START


def test_a_click_leaves_the_whole_week(window):
    window.whole.setChecked(True)
    window.jump(SimpleNamespace(inaxes=True, xdata=TEST_START + 600.2))
    assert window.slider.value() == 600
    assert not window.whole.isChecked()


def test_leaving_the_forecast_tab_pauses(window):
    window.toggle()
    window.tabs.setCurrentIndex(1)
    assert not window.timer.isActive()


def test_the_chosen_model_is_drawn_on_top(window):
    window.whole.setChecked(True)
    (art,) = window.chart.columns
    chosen, other = (art["models"][n][0] for n in window.names)
    assert chosen.get_zorder() > other.get_zorder()


def test_own_frame(window):
    assert window.windowFlags() & Qt.WindowType.FramelessWindowHint
    frame, edge = window.centralWidget(), Qt.Edge
    right, bottom = frame.width() - 1, frame.height() - 1
    assert not frame.edges(QPointF(200, 200))
    assert frame.edges(QPointF(0, 200)) == edge.LeftEdge
    corner = frame.edges(QPointF(right, bottom))
    assert corner == edge.RightEdge | edge.BottomEdge
    maximize = window.findChild(QPushButton, "maximize")
    maximize.click()
    assert window.isMaximized()
    assert not frame.edges(QPointF(0, 200))  # nothing to resize
    maximize.click()
    assert not window.isMaximized()
    window.findChild(QPushButton, "close").click()
    assert not window.isVisible()


def test_native_frame(root):
    app = QApplication.instance() or QApplication([])
    window = MainWindow(Store(root), native_frame=True)
    assert not window.windowFlags() & Qt.WindowType.FramelessWindowHint
    assert window.findChild(QPushButton, "close") is None
    window.close()
    app.processEvents()
