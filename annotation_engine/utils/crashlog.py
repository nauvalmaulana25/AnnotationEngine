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

It is deliberately **log-only**. Showing a ``QMessageBox`` from an arbitrary
thread inside the hook risks re-entrancy and shutdown crash-loops; a GUI prompt
belongs in a separate change that hops back to the GUI thread.

Each installer is idempotent, so calling it twice does not stack handlers.
"""
from __future__ import annotations

import logging
import sys
import threading
from typing import Optional

_installed_excepthook = False
_installed_thread_hook = False
_installed_qt_handler = False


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


def install_all(logger: Optional[logging.Logger] = None) -> None:
    """Install every crash hook. Safe to call once from ``main()``."""
    install_excepthook(logger)
    install_qt_message_handler(logger)
