"""
AnnotationEngine Desktop - Zoom Widget
"""
from PySide6.QtWidgets import QWidget, QHBoxLayout, QPushButton, QComboBox
from PySide6.QtCore import Signal, Slot, QSize
from PySide6.QtGui import QIcon

from annotation_engine.ui.icons import themed_icon


class ZoomWidget(QWidget):
    """Zoom control widget for the annotation toolbar."""

    zoomChanged = Signal(float)

    def __init__(self, canvas=None, parent=None):
        super().__init__(parent)

        self.canvas = canvas
        self._updating = False
        self.setupUI()

    def setupUI(self):
        layout = QHBoxLayout(self)
        # Small right margin so "Fit" does not sit flush against the window edge.
        layout.setContentsMargins(4, 0, 10, 0)
        layout.setSpacing(2)

        # Zoom out button (icon only; matches the toolbar's icon actions)
        self.zoom_out_btn = QPushButton()
        self.zoom_out_btn.setFixedSize(26, 26)
        self.zoom_out_btn.setIconSize(QSize(16, 16))
        self.zoom_out_btn.setToolTip("Zoom Out (Ctrl+-)")
        out_icon = themed_icon("zoom-out.svg", size=16)
        if out_icon.isNull():
            self.zoom_out_btn.setText("−")
        else:
            self.zoom_out_btn.setIcon(out_icon)
        self.zoom_out_btn.clicked.connect(self.zoomOut)
        layout.addWidget(self.zoom_out_btn)

        # Zoom combo box
        self.zoom_combo = QComboBox()
        self.zoom_combo.setEditable(True)
        self.zoom_combo.addItems([
            "12.5%", "25%", "33%", "50%", "67%",
            "75%", "100%", "150%", "200%", "300%", "400%"
        ])
        self.zoom_combo.setCurrentText("100%")
        self.zoom_combo.activated.connect(self.onZoomComboActivated)
        self.zoom_combo.lineEdit().editingFinished.connect(self.onZoomTextEntered)
        layout.addWidget(self.zoom_combo)

        # Zoom in button (icon only)
        self.zoom_in_btn = QPushButton()
        self.zoom_in_btn.setFixedSize(26, 26)
        self.zoom_in_btn.setIconSize(QSize(16, 16))
        self.zoom_in_btn.setToolTip("Zoom In (Ctrl++)")
        in_icon = themed_icon("zoom-in.svg", size=16)
        if in_icon.isNull():
            self.zoom_in_btn.setText("+")
        else:
            self.zoom_in_btn.setIcon(in_icon)
        self.zoom_in_btn.clicked.connect(self.zoomIn)
        layout.addWidget(self.zoom_in_btn)

        # Fit button
        self.fit_btn = QPushButton("Fit")
        self.fit_btn.setFixedSize(40, 26)
        self.fit_btn.setToolTip("Fit to Window (Ctrl+0)")
        self.fit_btn.clicked.connect(self.zoomFit)
        layout.addWidget(self.fit_btn)

    def refreshIcons(self):
        """Re-tint the +/- buttons for the current theme."""
        for button, name, fallback in (
            (self.zoom_out_btn, "zoom-out.svg", "\u2212"),
            (self.zoom_in_btn, "zoom-in.svg", "+"),
        ):
            icon = themed_icon(name, size=16)
            if icon.isNull():
                button.setIcon(QIcon())
                button.setText(fallback)
            else:
                button.setIcon(icon)

    def setZoom(self, zoom: float):
        """Set the displayed zoom level without re-applying it."""
        self._updating = True
        try:
            text = f"{int(round(zoom * 100))}%"
            index = self.zoom_combo.findText(text)
            if index >= 0:
                self.zoom_combo.setCurrentIndex(index)
            else:
                self.zoom_combo.setCurrentText(text)
        finally:
            self._updating = False

    def zoomIn(self):
        """Zoom in."""
        if self.canvas:
            self.canvas.zoomIn()

    def zoomOut(self):
        """Zoom out."""
        if self.canvas:
            self.canvas.zoomOut()

    def zoomFit(self):
        """Fit to window."""
        if self.canvas:
            self.canvas.zoomFit()

    @Slot(int)
    def onZoomComboActivated(self, index: int):
        """Apply a zoom level chosen from the dropdown."""
        if self._updating:
            return
        self._applyZoomText(self.zoom_combo.itemText(index))

    @Slot()
    def onZoomTextEntered(self):
        """Handle manual zoom text entry."""
        if self._updating:
            return
        self._applyZoomText(self.zoom_combo.currentText())

    def _applyZoomText(self, text: str):
        zoom = self._parseZoom(text)
        if zoom is None:
            if self.canvas:
                self.setZoom(self.canvas.scale)
            return

        if self.canvas:
            self.canvas.setZoom(zoom)
        else:
            self.setZoom(zoom)
        self.zoomChanged.emit(zoom)

    @staticmethod
    def _parseZoom(text: str) -> float | None:
        text = (text or "").strip()
        if not text:
            return None
        try:
            if text.endswith('%'):
                zoom = float(text[:-1]) / 100.0
            else:
                value = float(text)
                # Treat bare values above 10 as percentages ("150" -> 1.5).
                zoom = value / 100.0 if value > 10 else value
        except ValueError:
            return None
        return zoom if zoom > 0 else None
