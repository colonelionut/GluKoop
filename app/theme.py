"""Stage 8: the looks of the interface: colors, fonts and equations.

The line colors of "blackboard" are those of manim, the animation library of
3Blue1Brown (https://github.com/3b1b/manim, MIT license).
"""

import io
import tempfile
from dataclasses import dataclass
from pathlib import Path

import matplotlib
from matplotlib.figure import Figure
from matplotlib.patheffects import Normal, Stroke
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import (
    QColor,
    QFontDatabase,
    QPainter,
    QPalette,
    QPixmap,
    QPolygonF,
)

FONTS = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
EQUATIONS = {
    "edmd": r"$\psi(x_{k+1}) \;\approx\; A\,\psi(x_k) + B\,u_k$",
    "arx_iob_cob": r"$g_{k+1} = \sum_i a_i\,g_{k-i} + \sum_i b_i^{\top}"
    r"u_{k-i} + c^{\top}(\mathrm{IOB}_k, \mathrm{COB}_k)$",
    "arx": r"$g_{k+1} = \sum_i a_i\,g_{k-i} + \sum_i b_i^{\top} u_{k-i}$",
    "dmdc": r"$x_{k+1} \;\approx\; A\,x_k + B\,u_k$",
    "persistence": r"$\hat{g}_{k+h} = g_k$",
}


@dataclass(frozen=True)
class Theme:
    window: str  # behind everything
    panel: str  # sidebar and cards
    surface: str  # behind the charts
    ink: str
    muted: str
    grid: str
    line: str  # axes, borders
    target: str  # 70-180 mg/dL, the ±5% margin
    truth: str
    sensor: str
    meal: str
    rescue: str
    insulin: str
    accent: str
    models: dict
    font: str = "DejaVu Sans"
    size: int = 13
    glow: bool = False


def _models(edmd, linear, arx, dmdc, persistence):
    return {
        "edmd": edmd,
        "arx_iob_cob": linear,
        "arx": arx,
        "dmdc": dmdc,
        "persistence": persistence,
    }


THEMES = {
    "blackboard": Theme(
        window="#0b0d11",
        panel="#14181f",
        surface="#0b0d11",
        ink="#f2f0e8",
        muted="#9aa0aa",
        grid="#1c212a",
        line="#59616e",
        target="#10201c",
        truth="#ffffff",
        sensor="#6c7480",
        meal="#cd853f",
        rescue="#fc6255",
        insulin="#9cdceb",
        accent="#58c4dd",
        models=_models("#58c4dd", "#f4d345", "#83c167", "#d147bd", "#888888"),
        font="STIXGeneral",
        size=16,
        glow=True,
    ),
    "monitor": Theme(
        window="#101820",
        panel="#18232e",
        surface="#18232e",
        ink="#e8eef4",
        muted="#8fa1b3",
        grid="#223140",
        line="#56697c",
        target="#1a3034",
        truth="#ffffff",
        sensor="#6d8194",
        meal="#c9a27a",
        rescue="#eb6263",
        insulin="#9fb3c8",
        accent="#338ced",
        models=_models("#338ced", "#e76624", "#00a888", "#c04a8f", "#8497a8"),
    ),
    "paper": Theme(
        window="#f4f1ea",
        panel="#fffdf8",
        surface="#fffdf8",
        ink="#22201c",
        muted="#6f6a60",
        grid="#ebe6da",
        line="#c9c2b2",
        target="#eef3e6",
        truth="#22201c",
        sensor="#aaa496",
        meal="#7a5c3e",
        rescue="#d23b3c",
        insulin="#4c4a45",
        accent="#257de0",
        models=_models("#257de0", "#f47230", "#00b894", "#9b2d6f", "#8a867c"),
        font="STIXGeneral",
        size=16,
    ),
}
_active = THEMES["blackboard"]


def active():
    return _active


def use(name, app):
    """Choose the theme, before any window or chart is made."""
    global _active
    _active = t = THEMES[name]
    prefix = "STIXGeneral" if t.font == "STIXGeneral" else "DejaVuSans"
    for path in FONTS.glob(f"{prefix}*.ttf"):
        QFontDatabase.addApplicationFont(str(path))
    matplotlib.rcParams.update(
        {"font.family": t.font, "mathtext.fontset": "cm", "text.color": t.ink}
    )
    app.setPalette(_palette(t))
    app.setStyleSheet(_sheet(t, _arrow(t.muted)))


def small():
    """The size of the text in the charts, in points."""
    return 11.5 if active().font == "STIXGeneral" else 9


def glow(line, width):
    """A soft halo behind a line, if the theme has one."""
    if active().glow:
        color = line.get_color()
        line.set_path_effects(
            [
                Stroke(linewidth=width * 3.6, foreground=color, alpha=0.13),
                Stroke(linewidth=width * 2.1, foreground=color, alpha=0.20),
                Normal(),
            ]
        )
    return line


def equation(name, ratio=1.0):
    """The equation of a model, as a picture for a label."""
    figure = Figure(facecolor="none")
    figure.text(0, 0, EQUATIONS[name], fontsize=17, color=active().ink)
    data = io.BytesIO()
    figure.savefig(data, dpi=96 * ratio, bbox_inches="tight", pad_inches=0.04)
    picture = QPixmap()
    picture.loadFromData(data.getvalue())
    picture.setDevicePixelRatio(ratio)
    return picture


def _palette(t):
    """For the parts that the style sheet does not reach."""
    palette, role = QPalette(), QPalette.ColorRole
    for r, color in (
        (role.Window, t.window),
        (role.WindowText, t.ink),
        (role.Base, t.surface),
        (role.AlternateBase, t.panel),
        (role.Text, t.ink),
        (role.Button, t.panel),
        (role.ButtonText, t.ink),
        (role.ToolTipBase, t.panel),
        (role.ToolTipText, t.ink),
        (role.Highlight, t.accent),
        (role.Mid, t.line),
    ):
        palette.setColor(r, QColor(color))
    return palette


def _arrow(color):
    """The path of a small picture: a style sheet cannot draw an arrow."""
    picture = QPixmap(20, 20)
    picture.fill(Qt.GlobalColor.transparent)
    painter = QPainter(picture)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(color))
    corners = [QPointF(3, 6), QPointF(17, 6), QPointF(10, 15)]
    painter.drawPolygon(QPolygonF(corners))
    painter.end()
    path = Path(tempfile.gettempdir()) / f"glukoop_{color[1:]}.png"
    picture.save(str(path))
    return path.as_posix()


def _sheet(t, arrow):
    boxes = "".join(
        f"QCheckBox#{name}::indicator:checked {{ background: {color};"
        f" border-color: {color}; }}"
        for name, color in t.models.items()
    )
    return f"""
    * {{ font-family: "{t.font}"; font-size: {t.size}px; color: {t.ink}; }}
    QMainWindow, QMessageBox, QWidget#body {{ background: {t.window}; }}
    QLabel {{ background: transparent; }}
    QLabel#title {{ font-size: {t.size + 14}px; }}
    QLabel#muted, QLabel#heading {{ color: {t.muted}; }}
    QFrame#panel, QFrame#card {{ background: {t.panel};
        border: 1px solid {t.grid}; border-radius: 10px; }}
    QComboBox, QPushButton {{ background: {t.window};
        border: 1px solid {t.line}; border-radius: 7px; padding: 5px 10px; }}
    QComboBox:hover, QPushButton:hover {{ border-color: {t.accent}; }}
    QComboBox::drop-down {{ border: none; width: 24px; }}
    QComboBox::down-arrow {{ image: url("{arrow}"); width: 10px;
        height: 10px; }}
    QComboBox QAbstractItemView {{ background: {t.panel};
        border: 1px solid {t.line}; selection-background-color: {t.line};
        selection-color: {t.ink}; }}
    QPushButton[frame="true"] {{ background: transparent; border: none;
        border-radius: 6px; padding: 0; color: {t.muted};
        font-family: "DejaVu Sans"; font-size: 15px; }}
    QPushButton[frame="true"]:hover {{ background: {t.line};
        color: {t.ink}; }}
    QPushButton#close:hover {{ background: {t.rescue}; color: #ffffff; }}
    QPushButton#play {{ background: {t.accent}; color: {t.window};
        border: none; padding: 7px 20px; font-weight: bold; }}
    QCheckBox {{ spacing: 8px; }}
    QCheckBox:disabled, QComboBox:disabled {{ color: {t.line}; }}
    QCheckBox::indicator {{ width: 13px; height: 13px; border-radius: 4px;
        border: 1px solid {t.muted}; }}
    QCheckBox::indicator:checked {{ background: {t.accent};
        border-color: {t.accent}; }}
    QCheckBox::indicator:disabled {{ border-color: {t.line}; }}
    {boxes}
    QTabWidget::pane {{ border: none; }}
    QTabWidget, QTabWidget > QWidget, QSplitter {{
        background: {t.window}; }}
    QTabBar::tab {{ background: transparent; color: {t.muted};
        padding: 8px 4px; margin-right: 26px;
        border-bottom: 2px solid transparent; }}
    QTabBar::tab:selected {{ color: {t.ink};
        border-bottom: 2px solid {t.accent}; }}
    QTabBar::tab:hover {{ color: {t.ink}; }}
    QSlider::groove:horizontal {{ height: 4px; border-radius: 2px;
        background: {t.line}; }}
    QSlider::sub-page:horizontal {{ height: 4px; border-radius: 2px;
        background: {t.accent}; }}
    QSlider::handle:horizontal {{ width: 16px; margin: -6px 0;
        border-radius: 8px; background: {t.ink}; }}
    QTableWidget {{ background: {t.surface}; gridline-color: {t.grid};
        border: none; alternate-background-color: {t.panel}; }}
    QHeaderView, QHeaderView::section, QTableCornerButton::section {{
        background: {t.surface}; color: {t.muted}; border: none; }}
    QHeaderView::section:horizontal {{ padding: 4px 6px; }}
    QHeaderView::section:vertical {{ padding: 0 14px 0 6px; }}
    QGroupBox {{ border: none; margin-top: 24px; }}
    QGroupBox::title {{ subcontrol-origin: margin; color: {t.muted}; }}
    """
