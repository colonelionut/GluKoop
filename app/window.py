"""Stage 8: the main window: choices, tabs and the replay."""

from PyQt6.QtCore import QElapsedTimer, Qt, QTimer
from PyQt6.QtGui import QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QPushButton,
    QSlider,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app import theme
from app.charts import (
    DeltaChart,
    EigenvalueChart,
    ForecastChart,
    LearningCurve,
)
from app.frame import EDGE, Frame, TitleBar
from app.store import MINUTES, NAMES, clock
from glukoop.predictors import column
from glukoop.simulate import SAMPLE_TIME
from glukoop.splits import D_GRID, test_origins

MAX_COMPARED = 2
FRAME = 40  # ms between two frames of the replay, if the computer can
SPEEDS = {"1 h/s": 1, "2 h/s": 2, "4 h/s": 4, "8 h/s": 8}
CAPTION = (
    "Thick line: the forecast made now. Thin line: what was forecast for "
    "each moment {} min before it. Red bars: rescue carbohydrates. The "
    "models never see future meals. Click the chart to go to a moment; "
    "Space plays and pauses."
)
WHOLE = (
    "The true glucose of the whole test week and, in color, what each model "
    "had forecast for that moment, {} min before it. Click the chart to go "
    "to a moment."
)
ONE_PATIENT = (
    "One patient and one replicate: an illustration, not the result of the "
    "study (see the tab “Study results”)."
)


def table():
    widget = QTableWidget()
    widget.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    widget.setAlternatingRowColors(True)
    return widget


def fill(widget, header, rows):
    """rows: [(label, [text, ...])], one text per column of header."""
    widget.clear()
    widget.setColumnCount(len(header))
    widget.setRowCount(len(rows))
    widget.setHorizontalHeaderLabels(header)
    widget.setVerticalHeaderLabels([label for label, _ in rows])
    for i, (_, texts) in enumerate(rows):
        for j, text in enumerate(texts):
            item = QTableWidgetItem(text)
            item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            widget.setItem(i, j, item)
    mode = QHeaderView.ResizeMode
    widget.horizontalHeader().setSectionResizeMode(mode.Stretch)
    widget.verticalHeader().setMinimumWidth(110)


class Card(QFrame):
    """A small title above a large value."""

    def __init__(self):
        super().__init__()
        self.setObjectName("card")
        self.title, self.value = QLabel(), QLabel()
        self.title.setObjectName("muted")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 7, 14, 7)
        layout.setSpacing(0)
        layout.addWidget(self.title)
        layout.addWidget(self.value)

    def show_text(self, title, value, color=None):
        t = theme.active()
        self.title.setText(title)
        self.value.setText(value)
        self.value.setStyleSheet(f"font-size: {t.size + 11}px;")
        side = f"border-left: 4px solid {color};" if color else ""
        self.setStyleSheet(f"QFrame#card {{ {side} }}")


def heading(text):
    label = QLabel(text)
    label.setObjectName("heading")
    return label


class MainWindow(QMainWindow):
    def __init__(self, store, native_frame=False):
        super().__init__()
        self.store, self.session = store, None
        self.origins = test_origins()
        self.setWindowTitle("GluKoop: Koopman-based glucose prediction")
        if not native_frame:
            self.setWindowFlag(Qt.WindowType.FramelessWindowHint)
        self.resize(1280, 860)

        self.timer = QTimer(self, interval=FRAME)
        self.timer.timeout.connect(self.tick)
        self.elapsed, self.pending = QElapsedTimer(), 0.0

        self.tabs = QTabWidget()
        self.tabs.addTab(self.forecast_tab(), "Forecast")
        self.tabs.addTab(self.parameters_tab(), "Parameters by days")
        self.tabs.addTab(self.eigenvalues_tab(), "Eigenvalues")
        self.tabs.addTab(self.results_tab(), "Study results")
        self.tabs.currentChanged.connect(self.refresh)
        body = Frame()
        outer, layout = QVBoxLayout(body), QHBoxLayout()
        outer.setContentsMargins(14, EDGE, 14, 14)
        outer.setSpacing(EDGE)
        if not native_frame:
            outer.addWidget(TitleBar(self.windowTitle()))
        outer.addLayout(layout, 1)
        layout.setSpacing(18)
        self.box = self.choices()
        layout.addWidget(self.box)
        layout.addWidget(self.tabs, 1)
        self.setCentralWidget(body)
        QShortcut(QKeySequence("Space"), self, self.toggle)
        self.change_patient()

    # The widgets

    def choices(self):
        self.patient, self.replicate = QComboBox(), QComboBox()
        self.days, self.model = QComboBox(), QComboBox()
        self.minutes = QComboBox()
        for index, name in self.store.patients():
            self.patient.addItem(name, index)
        for d in D_GRID:
            self.days.addItem(f"{d} days", d)
        self.days.setCurrentIndex(len(D_GRID) - 1)
        for minutes in MINUTES:
            self.minutes.addItem(f"{minutes} min", minutes)
        self.minutes.setCurrentIndex(MINUTES.index(60))
        for key, name in NAMES.items():
            self.model.addItem(name, key)
        self.compared = {k: QCheckBox(name) for k, name in NAMES.items()}
        self.compared["arx_iob_cob"].setChecked(True)

        self.patient.currentIndexChanged.connect(self.change_patient)
        self.replicate.currentIndexChanged.connect(self.change_session)
        self.days.currentIndexChanged.connect(self.refresh)
        self.minutes.currentIndexChanged.connect(self.refresh)
        self.model.currentIndexChanged.connect(self.change_models)
        for box in self.compared.values():
            box.toggled.connect(self.change_models)

        self.equation = QLabel()
        panel = QFrame()
        panel.setObjectName("panel")
        panel.setFixedWidth(330)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(20, 18, 20, 18)
        title = QLabel("GluKoop")
        title.setObjectName("title")
        layout.addWidget(title)
        layout.addWidget(heading("Koopman-based glucose prediction"))
        layout.addSpacing(16)
        for text, widget in (
            ("Patient", self.patient),
            ("Replicate", self.replicate),
            ("Training data", self.days),
            ("Horizon", self.minutes),
            ("Model", self.model),
        ):
            layout.addWidget(heading(text))
            layout.addWidget(widget)
            layout.addSpacing(5)
        layout.addSpacing(10)
        layout.addWidget(heading(f"Compare with (at most {MAX_COMPARED})"))
        for name, box in self.compared.items():
            box.setObjectName(name)
            layout.addWidget(box)
        layout.addStretch()
        layout.addWidget(self.equation)
        return panel

    def forecast_tab(self):
        self.chart = ForecastChart()
        self.chart.mpl_connect("button_press_event", self.jump)
        self.cards = [Card() for _ in range(MAX_COMPARED + 4)]
        self.caption = QLabel()
        self.caption.setObjectName("muted")
        self.caption.setWordWrap(True)
        self.side = QCheckBox("Side by side")
        self.side.toggled.connect(self.refresh)
        self.reveal = QCheckBox("Show what happens next")
        self.reveal.toggled.connect(self.move)
        self.whole = QCheckBox("Whole week")
        self.whole.toggled.connect(self.change_view)

        self.play = QPushButton("Play")
        self.play.setObjectName("play")
        self.play.clicked.connect(self.toggle)
        self.speed = QComboBox()
        for text, hours in SPEEDS.items():
            self.speed.addItem(text, hours)
        self.speed.setCurrentIndex(1)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, len(self.origins) - 1)
        self.slider.setPageStep(12)
        self.slider.setValue(12 * 9)
        self.slider.valueChanged.connect(self.go)

        page = QWidget()
        layout = QVBoxLayout(page)
        options, replay = QHBoxLayout(), QHBoxLayout()
        cards = QHBoxLayout()
        for card in self.cards:
            cards.addWidget(card)
        cards.addStretch()
        options.addStretch()
        options.setSpacing(22)
        options.addWidget(self.side)
        options.addWidget(self.reveal)
        options.addWidget(self.whole)
        replay.addWidget(self.play)
        replay.addWidget(self.speed)
        replay.addWidget(self.slider, 1)
        layout.addLayout(cards)
        layout.addLayout(options)
        layout.addWidget(self.chart, 1)
        layout.addWidget(self.caption)
        layout.addLayout(replay)
        return page

    def parameters_tab(self):
        self.parameters, self.curve = table(), LearningCurve()
        split = QSplitter(Qt.Orientation.Vertical)
        split.addWidget(self.parameters)
        split.addWidget(self.curve)
        split.setSizes([460, 280])
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.addWidget(split, 1)
        layout.addWidget(QLabel(ONE_PATIENT))
        return page

    def eigenvalues_tab(self):
        self.eigen = EigenvalueChart()
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.addWidget(self.eigen, 1)
        text = QLabel(
            "Learned eigenvalues of A. Inside the unit circle, a deviation "
            "dies out; the closer to the circle, the slower. Persistence has "
            "no matrix. DMDc also learns the constant, so its largest "
            "eigenvalue is close to 1."
        )
        text.setWordWrap(True)
        layout.addWidget(text)
        return page

    def results_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        results = self.store.results()
        if results is None:
            layout.addWidget(
                QLabel(f"No results.json in {self.store.root}."),
                alignment=Qt.AlignmentFlag.AlignCenter,
            )
            return page
        primary = results["primary"]
        title = QLabel(
            "<b>EDMD against ARX + IOB/COB, 30 virtual patients, error at "
            "60 minutes.</b> Large dot and line: typical difference and its "
            "95% interval. Small dots: the patients. Band: the ±5% margin."
        )
        title.setWordWrap(True)
        self.delta = DeltaChart()
        self.delta.show(primary)
        verdict, means = table(), table()
        fill(
            verdict,
            ["Typical δ", "95% interval", "Conclusion"],
            [
                (
                    f"{r['d']} days",
                    [
                        f"{100 * r['estimate']:+.1f}%",
                        f"{100 * r['low']:+.1f}% to {100 * r['high']:+.1f}%",
                        r["category"],
                    ],
                )
                for r in primary["results"]
            ],
        )
        for j in (1, 2):
            verdict.horizontalHeader().setSectionResizeMode(
                j, QHeaderView.ResizeMode.ResizeToContents
            )
        fill(
            means,
            [f"{d} d" for d in results["d"]],
            [
                (NAMES[name], [f"{x:.2f}" for x in values])
                for name, values in results["mean_rmse_gp_60"].items()
            ],
        )
        tables = QHBoxLayout()
        for text, widget, width in (
            ("Primary comparison", verdict, 6),
            ("Mean RMSE at 60 minutes, mg/dL, by days", means, 5),
        ):
            box = QGroupBox(text)
            QVBoxLayout(box).addWidget(widget)
            tables.addWidget(box, width)
        layout.addWidget(title)
        layout.addWidget(self.delta, 3)
        layout.addLayout(tables, 2)
        return page

    # The state

    @property
    def names(self):
        """The chosen model first, then the ones it is compared with."""
        main = self.model.currentData()
        others = [k for k, b in self.compared.items() if b.isChecked()]
        return [main, *(k for k in others if k != main)]

    @property
    def now(self):
        return self.origins[self.slider.value()]

    def change_patient(self):
        self.replicate.blockSignals(True)
        self.replicate.clear()
        for r in self.store.replicates(self.patient.currentData()):
            self.replicate.addItem(str(r), r)
        self.replicate.blockSignals(False)
        self.change_session()

    def change_session(self):
        self.session = self.store.load(
            self.patient.currentData(), self.replicate.currentData()
        )
        self.change_models()

    def change_models(self):
        main = self.model.currentData()
        full = len(self.names) - 1 >= MAX_COMPARED
        for key, box in self.compared.items():
            on = box.isChecked() and key != main
            box.setEnabled(key != main and (on or not full))
        picture = theme.equation(main, self.devicePixelRatioF())
        width = 288 * self.devicePixelRatioF()
        if picture.width() > width:
            smooth = Qt.TransformationMode.SmoothTransformation
            picture = picture.scaledToWidth(round(width), smooth)
        self.equation.setPixmap(picture)
        self.refresh()

    def refresh(self):
        """Build the visible tab again; the others wait until shown."""
        if self.session is None:
            return
        d, minutes = self.days.currentData(), self.minutes.currentData()
        tab = self.tabs.currentIndex()
        self.box.setEnabled(tab != 3)  # the study has no choices
        if tab != 0:
            self.pause()
        if tab == 0:
            side = self.side.isChecked()
            self.chart.show(self.session, self.names, d, minutes, side)
            self.move()
        elif tab == 1:
            self.show_parameters(minutes)
        elif tab == 2:
            self.eigen.show(self.session, self.names, d)

    def show_parameters(self, minutes):
        columns = [(name, d) for name in self.names for d in D_GRID]
        values = [self.session.parameters(name, d) for name, d in columns]
        fill(
            self.parameters,
            [f"{NAMES[name]}\n{d} days" for name, d in columns],
            [(label, [v[label] for v in values]) for label in values[0]],
        )
        self.curve.show(self.session, self.names, minutes)

    def move(self):
        if self.session is None:
            return
        minutes = self.minutes.currentData()
        if self.whole.isChecked():
            self.chart.whole()
            self.caption.setText(WHOLE.format(minutes))
            self.show_errors(minutes)
        else:
            self.chart.move(self.now, self.reveal.isChecked())
            self.caption.setText(CAPTION.format(minutes))
            self.show_readout()

    def go(self):
        """The slider moved: back from the whole week to that moment."""
        if self.whole.isChecked():
            self.whole.setChecked(False)
        else:
            self.move()

    def change_view(self, whole):
        if whole:
            self.pause()
        self.reveal.setEnabled(not whole)
        self.move()

    def show_errors(self, minutes):
        d, models = self.days.currentData(), theme.active().models
        self.show_cards(
            [
                ("One patient, one replicate", "Test days 1–7"),
                *(
                    (
                        f"RMSE at {minutes} min, {NAMES[name]}",
                        f"{self.session.rmse(name, d, minutes):.1f} mg/dL",
                        models[name],
                    )
                    for name in self.names
                ),
            ]
        )

    def show_readout(self):
        now, minutes = self.now, self.minutes.currentData()
        h, (day, time) = column(minutes) + 1, clock(now)
        s, d = self.session.signals, self.days.currentData()
        models, row = theme.active().models, self.slider.value()
        cards = [
            (f"Test day {day}", time),
            ("Sensor now", f"{s['cgm'][now]:.0f}"),
        ]
        for name in self.names:
            value = self.session.forecast(name, d)[row, h - 1]
            title = f"In {minutes} min, {NAMES[name]}"
            cards.append((title, f"{value:.0f}", models[name]))
        if self.reveal.isChecked():
            truth = f"{s['gp'][now + h]:.0f}"
            title = f"In {minutes} min, truth"
            cards.append((title, truth, theme.active().truth))
        self.show_cards(cards)

    def show_cards(self, texts):
        for i, card in enumerate(self.cards):
            card.setVisible(i < len(texts))
            if i < len(texts):
                card.show_text(*texts[i])

    # The replay

    def toggle(self):
        if self.timer.isActive():
            self.pause()
        elif self.tabs.currentIndex() == 0:
            if self.slider.value() == self.slider.maximum():
                self.slider.setValue(0)
            self.whole.setChecked(False)
            self.play.setText("Pause")
            self.pending = 0.0
            self.elapsed.start()
            self.timer.start()

    def pause(self):
        self.timer.stop()
        self.play.setText("Play")

    def tick(self):
        per_second = self.speed.currentData() * 60 / SAMPLE_TIME
        self.pending += per_second * self.elapsed.restart() / 1000
        steps = int(self.pending)
        self.pending -= steps
        if steps:
            self.slider.setValue(self.slider.value() + steps)
        if self.slider.value() == self.slider.maximum():
            self.whole.setChecked(True)  # the replay ends with the overview

    def jump(self, event):
        """A click on the chart moves "now" there."""
        if event.inaxes is not None:
            self.whole.setChecked(False)
            self.slider.setValue(round(event.xdata) - self.origins.start)
