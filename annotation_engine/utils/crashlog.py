"""Global crash/exception logging for the desktop application.

``main()`` only wraps *startup* in a try/except, so an exception raised inside a
Qt slot while the event loop runs (a mouse handler, a menu action, a model
callback, a job signal handler) never reaches the log file.  In practice the
traceback goes to stderr and is lost, and the user sees either silent wrong
behaviour or a dead window.

This module installs three hooks so those failures are captured:

* ``sys.excepthook`` -- exceptions escaping the main thread;
* ``threading.excepthook`` -- exceptions escaping non-Qt worker threads
  (SFTP prefetch, paramiko, and so on);
* a Qt message handler -- ``qWarning``/``qCritical``/``qFatal`` diagnostics
  such as "QThread: Destroyed while thread is still running".

It can also show a "Something went wrong" dialog. That part is *opt-in*
(:func:`install_crash_dialog`) and thread-safe: worker-thread crashes are
posted to a reporter object that lives on the GUI thread, and main-thread
crashes are deferred to the next event-loop turn, so the dialog is never shown
from inside an exception unwind. When the dialog is not installed -- or during
shutdown -- the hooks stay log-only.

Each installer is idempotent, so calling it twice does not stack handlers.
"""
from __future__ import annotations

import logging
import sys
import threading
import time
import traceback
from typing import Optional

_installed_excepthook = False
_installed_thread_hook = False
_installed_qt_handler = False

# Crash-dialog state. ``_reporter`` is a QObject created on the GUI thread;
# worker threads reach it by emitting its signal (Qt queues the slot).
_reporter = None
_installed_dialog = False
_dialog_open = False
_shutting_down = False
_last_dialog_time = 0.0

# A short cooldown stops a cascade of identical failures from reopening the
# dialog the instant the previous one is dismissed.
_DIALOG_COOLDOWN_SECONDS = 2.0


def _log_file_path() -> str:
    """Best-effort path of the application log, shown in the dialog."""
    try:
        from annotation_engine.config import APP_NAME, LOGS_DIR

        return str(LOGS_DIR / f"{APP_NAME.lower()}.log")
    except Exception:  # pragma: no cover - config import is a hard dependency
        return "logs/annotationengine.log"


def _show_crash_box(heading: str, detail: str) -> bool:
    """Show the modal crash dialog. Return True when the user chose Quit.

    Kept as a module-level function so tests can monkeypatch it instead of
    driving a real modal box offscreen.
    """
    from PySide6.QtWidgets import QMessageBox

    box = QMessageBox()
    box.setIcon(QMessageBox.Icon.Critical)
    box.setWindowTitle("Something went wrong")
    box.setText(heading)
    box.setInformativeText(
        "The error has been written to the log file:\n" + _log_file_path()
    )
    box.setDetailedText(detail)
    box.setStandardButtons(
        QMessageBox.StandardButton.Close | QMessageBox.StandardButton.Abort
    )
    box.button(QMessageBox.StandardButton.Close).setText("Continue")
    box.button(QMessageBox.StandardButton.Abort).setText("Quit")
    box.exec()
    return box.clickedButton() is box.button(QMessageBox.StandardButton.Abort)


def _mark_shutting_down() -> None:
    """Switch the hooks to log-only once the application starts closing."""
    global _shutting_down
    _shutting_down = True


def _notify_crash(exc_type, exc, tb) -> None:
    """Offer a crash to the dialog reporter, if one is installed.

    Never raises: a broken dialog path must not mask the original exception.
    """
    reporter = _reporter
    if reporter is None or _shutting_down:
        return
    try:
        text = str(exc)
        heading = f"{exc_type.__name__}: {text}" if text else exc_type.__name__
        detail = "".join(traceback.format_exception(exc_type, exc, tb))
        detail += "\n\nLog file: " + _log_file_path()

        if threading.current_thread() is threading.main_thread():
            # Defer: showing a modal box inside the unwind would re-enter the
            # event loop before the exception has finished propagating. Calling
            # the slot directly from the timer runs it on the GUI thread on the
            # next event-loop turn.
            from PySide6.QtCore import QTimer

            QTimer.singleShot(0, lambda: reporter.report(heading, detail))
        else:
            # Emitting from a worker thread is safe; the reporter's slot is
            # queued onto the GUI thread.
            reporter.crash.emit(heading, detail)
    except Exception:  # pragma: no cover - defensive
        logging.getLogger(__name__).debug("Crash dialog dispatch failed", exc_info=True)


def install_excepthook(logger: Optional[logging.Logger] = None) -> None:
    """Route uncaught main-thread and worker-thread exceptions to *logger*."""
    global _installed_excepthook, _installed_thread_hook
    logger = logger or logging.getLogger(__name__)

    if not _installed_excepthook:
        original = sys.excepthook

        def _handle(exc_type, exc, tb):
            if issubclass(exc_type, KeyboardInterrupt):
                original(exc_type, exc, tb)
                return
            try:
                logger.critical(
                    "Uncaught exception", exc_info=(exc_type, exc, tb)
                )
            finally:
                _notify_crash(exc_type, exc, tb)
                # Keep the console traceback: developers still run from a
                # terminal, and it does no harm when stderr is detached.
                original(exc_type, exc, tb)

        sys.excepthook = _handle
        _installed_excepthook = True

    if not _installed_thread_hook and hasattr(threading, "excepthook"):
        def _thread_handle(args):
            name = getattr(getattr(args, "thread", None), "name", "?")
            logger.critical(
                "Uncaught exception in thread %r",
                name,
                exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
            )
            _notify_crash(args.exc_type, args.exc_value, args.exc_traceback)

        threading.excepthook = _thread_handle
        _installed_thread_hook = True


def install_qt_message_handler(logger: Optional[logging.Logger] = None) -> None:
    """Route Qt diagnostics to *logger* at matching severity levels."""
    global _installed_qt_handler
    if _installed_qt_handler:
        return

    logger = logger or logging.getLogger(__name__)
    try:
        from PySide6.QtCore import QtMsgType, qInstallMessageHandler
    except ImportError:  # pragma: no cover - PySide6 is a hard dependency
        return

    def _handle(mode, _context, message):
        if mode == QtMsgType.QtFatalMsg:
            logger.critical("Qt fatal: %s", message)
        elif mode == QtMsgType.QtCriticalMsg:
            logger.error("Qt critical: %s", message)
        elif mode == QtMsgType.QtWarningMsg:
            logger.warning("Qt warning: %s", message)
        # QtDebugMsg / QtInfoMsg are noise; let them go.

    qInstallMessageHandler(_handle)
    _installed_qt_handler = True


def install_crash_dialog(logger: Optional[logging.Logger] = None) -> None:
    """Install the optional "Something went wrong" dialog.

    Must be called on the GUI thread *after* ``QApplication`` exists, so the
    reporter and its slot belong to the GUI thread. Idempotent. If there is no
    ``QApplication`` yet it does nothing and the hooks stay log-only; call it
    again later to enable the dialog.
    """
    global _reporter, _installed_dialog
    if _installed_dialog:
        return

    try:
        from PySide6.QtWidgets import QApplication
    except ImportError:  # pragma: no cover - PySide6 is a hard dependency
        return

    app = QApplication.instance()
    if app is None:
        return

    logger = logger or logging.getLogger(__name__)
    _reporter = _build_reporter(logger)
    app.aboutToQuit.connect(_mark_shutting_down)
    _installed_dialog = True


def _build_reporter(logger: Optional[logging.Logger] = None):
    """Build the GUI-thread crash reporter.

    The QObject subclass is defined here (not at module scope) so importing
    ``crashlog`` never requires a ``QApplication``. ``report`` is connected to
    the ``crash`` signal with a queued connection, so a worker thread's emit is
    delivered on the GUI thread.
    """
    from PySide6.QtCore import QObject, Qt, Signal, Slot
    from PySide6.QtWidgets import QApplication

    class _CrashReporter(QObject):
        crash = Signal(str, str)

        def __init__(self, log):
            super().__init__()
            self._logger = log
            self.crash.connect(self.report, Qt.ConnectionType.QueuedConnection)

        @Slot(str, str)
        def report(self, heading: str, detail: str):
            global _dialog_open, _last_dialog_time
            if _shutting_down or _dialog_open:
                return
            now = time.monotonic()
            if now - _last_dialog_time < _DIALOG_COOLDOWN_SECONDS:
                self._logger.debug("Crash dialog suppressed by cooldown")
                return
            _dialog_open = True
            _last_dialog_time = now
            try:
                if _show_crash_box(heading, detail):
                    app = QApplication.instance()
                    if app is not None:
                        app.quit()
            except Exception:  # pragma: no cover - defensive
                self._logger.exception("Crash dialog failed")
            finally:
                _dialog_open = False

    return _CrashReporter(logger or logging.getLogger(__name__))


def install_all(logger: Optional[logging.Logger] = None, *,
                show_dialog: bool = False) -> None:
    """Install every crash hook. Safe to call once from ``main()``.

    Pass ``show_dialog=True`` to also enable the crash dialog (requires a
    ``QApplication`` to already exist).
    """
    install_excepthook(logger)
    install_qt_message_handler(logger)
    if show_dialog:
        install_crash_dialog(logger)
