"""Application-wide tracker for the last deliberate user-input timestamp.

The adaptive CPU-thread governor needs to know whether the user is actively
driving the GUI. Qt has no built-in "last input time", so a single event filter
on the application records press/key/wheel/touch events; passive things such as
hover, programmatic signals, window activation, or a tab change with no input
event do not count.
"""
import time
from typing import Optional

from PySide6.QtCore import QEvent, QObject

from annotation_engine.services import device as device_service

# Event types that represent a deliberate user interaction. MouseMove and
# HoverMove are intentionally excluded (hovering is not active work).
_INPUT_EVENT_NAMES = (
    "MouseButtonPress",
    "MouseButtonDblClick",
    "Wheel",
    "KeyPress",
    "TouchBegin",
    "TabletPress",
)


def _input_event_types() -> frozenset:
    types = []
    for name in _INPUT_EVENT_NAMES:
        value = getattr(QEvent.Type, name, None)
        if value is not None:
            types.append(value)
    return frozenset(types)


_INPUT_EVENTS = _input_event_types()

_monitor: Optional["InputMonitor"] = None


class InputMonitor(QObject):
    """Records the time of the last deliberate user input on the application."""

    def __init__(self, app):
        super().__init__(app)
        self._app = app
        app.installEventFilter(self)

    def eventFilter(self, obj, event):
        if event.type() in _INPUT_EVENTS:
            device_service.set_gui_last_input(time.monotonic())
        return False


def install_input_monitor(app=None) -> Optional[InputMonitor]:
    """Install one input monitor for the running QApplication."""
    global _monitor
    if _monitor is not None:
        return _monitor
    if app is None:
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance()
    if app is None:
        return None
    _monitor = InputMonitor(app)
    return _monitor
