"""Shared Standard / Low-spec performance control for auto-annotate tabs."""

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QComboBox, QLabel, QVBoxLayout, QWidget

from annotation_engine.services.device import (
    detect_hardware_profile,
    is_low_spec,
)
from annotation_engine.ui.theme import set_role

STANDARD = "standard"
LOW_SPEC = "low_spec"

DEFAULT_NOTE = (
    "Low-spec mode uses a smaller input, caps CPU threads and releases the "
    "model after the run. Use it on machines with little memory."
)
DEFAULT_LOCKED_NOTE = (
    "Low-spec mode is enforced on this machine (smaller input, capped "
    "threads, CPU-safe)."
)


class PerformancePreset(QWidget):
    """Combo + explanation with auto-detect, lock and persistence.

    On a machine the hardware profile flags as low-spec the control is locked
    to the low-spec preset; on capable hardware the user may choose and the
    choice is remembered under ``settings_key``.
    """

    def __init__(self, settings_key: str, parent=None, *,
                 note: str = DEFAULT_NOTE,
                 locked_note: str = DEFAULT_LOCKED_NOTE):
        super().__init__(parent)
        self.settings_key = settings_key
        self.profile = detect_hardware_profile()
        self.locked = is_low_spec(self.profile)

        self.combo = QComboBox()
        self.combo.addItem("Standard", STANDARD)
        self.combo.addItem("Low-spec (safer)", LOW_SPEC)
        self.combo.setCurrentIndex(1 if self.locked else 0)

        self.note = QLabel(locked_note if self.locked else note)
        set_role(self.note, "muted")
        self.note.setWordWrap(True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addWidget(self.combo)
        layout.addWidget(self.note)

        if self.locked:
            self.combo.setEnabled(False)
            self.combo.setToolTip(
                "This machine was detected as low-spec and is locked to the "
                "low-spec preset."
            )
        else:
            self._restore()
            self.combo.currentIndexChanged.connect(self._save)

    def _restore(self):
        saved = QSettings().value(self.settings_key, STANDARD)
        wanted = LOW_SPEC if saved == LOW_SPEC else STANDARD
        index = self.combo.findData(wanted)
        self.combo.setCurrentIndex(max(index, 0))

    def _save(self, *args):
        if self.locked:
            return
        QSettings().setValue(
            self.settings_key, self.combo.currentData() or STANDARD
        )

    def isLowSpec(self) -> bool:
        return self.combo.currentData() == LOW_SPEC

    def setLowSpec(self, low_spec: bool):
        """Programmatically select a preset (used when restoring a run)."""
        index = self.combo.findData(LOW_SPEC if low_spec else STANDARD)
        if index >= 0 and self.combo.isEnabled():
            self.combo.setCurrentIndex(index)
