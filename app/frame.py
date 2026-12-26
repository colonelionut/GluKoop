"""Stage 8: our own title bar and edges, in the colors of the theme.

The window system draws its own title bar in its own colors (white under
WSL), which a program cannot change. So the window has none, and moving and
resizing are handed back to the window system from here.
"""

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QWidget

EDGE = 7  # px around the window where the mouse resizes it
CURSORS = {
    Qt.Edge.LeftEdge: Qt.CursorShape.SizeHorCursor,
    Qt.Edge.RightEdge: Qt.CursorShape.SizeHorCursor,
    Qt.Edge.BottomEdge: Qt.CursorShape.SizeVerCursor,
    Qt.Edge.TopEdge: Qt.CursorShape.SizeVerCursor,
    Qt.Edge.LeftEdge | Qt.Edge.BottomEdge: Qt.CursorShape.SizeBDiagCursor,
    Qt.Edge.RightEdge | Qt.Edge.TopEdge: Qt.CursorShape.SizeBDiagCursor,
    Qt.Edge.RightEdge | Qt.Edge.BottomEdge: Qt.CursorShape.SizeFDiagCursor,
    Qt.Edge.LeftEdge | Qt.Edge.TopEdge: Qt.CursorShape.SizeFDiagCursor,
}


def toggle_maximized(window):
    if window.isMaximized():
        window.showNormal()
    else:
        window.showMaximized()


class TitleBar(QWidget):
    """The title and the three buttons. Dragging it moves the window."""

    def __init__(self, title):
        super().__init__()
        self.setFixedHeight(34)
        label = QLabel(title)
        label.setObjectName("muted")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(96, 0, 0, 0)  # as wide as the buttons
        layout.setSpacing(0)
        layout.addStretch()
        layout.addWidget(label)
        layout.addStretch()
        for name, text, action in (
            ("minimize", "–", lambda: self.window().showMinimized()),
            ("maximize", "□", lambda: toggle_maximized(self.window())),
            ("close", "×", lambda: self.window().close()),
        ):
            button = QPushButton(text)
            button.setObjectName(name)
            button.setProperty("frame", True)
            button.setFixedSize(32, 28)
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            button.setAccessibleName(name)
            button.clicked.connect(action)
            layout.addWidget(button)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.window().windowHandle().startSystemMove()

    def mouseDoubleClickEvent(self, event):
        toggle_maximized(self.window())


class Frame(QWidget):
    """The content of a window without a border: its margins resize it."""

    def __init__(self):
        super().__init__()
        self.setObjectName("body")
        self.setMouseTracking(True)

    def edges(self, point):
        """The edges of the window under a point, or no edge."""
        found = Qt.Edge(0)
        if self.window().isMaximized():
            return found
        if point.x() < EDGE:
            found |= Qt.Edge.LeftEdge
        if point.x() >= self.width() - EDGE:
            found |= Qt.Edge.RightEdge
        if point.y() < EDGE:
            found |= Qt.Edge.TopEdge
        if point.y() >= self.height() - EDGE:
            found |= Qt.Edge.BottomEdge
        return found

    def mouseMoveEvent(self, event):
        edges = self.edges(event.position())
        self.setCursor(CURSORS.get(edges, Qt.CursorShape.ArrowCursor))

    def mousePressEvent(self, event):
        edges = self.edges(event.position())
        if edges and event.button() == Qt.MouseButton.LeftButton:
            self.window().windowHandle().startSystemResize(edges)
