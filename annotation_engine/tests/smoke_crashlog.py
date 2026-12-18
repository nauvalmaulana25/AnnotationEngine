"""Headless smoke test for the global crash-logging hooks.

Covers ``annotation_engine.utils.crashlog``:

* uncaught worker-thread exceptions are logged (``threading.excepthook``);
* Qt warnings are routed through the log (``qInstallMessageHandler``);
* the main-thread hook replaces ``sys.excepthook``;
* the installers are idempotent (a second call does not stack handlers).
"""
import os
import sys
import tempfile
import threading
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from PySide6.QtWidgets import QApplication

app = QApplication([])

from annotation_engine.utils import crashlog

TMP = Path(tempfile.mkdtemp(prefix="ae_crashlog_"))
LOG_PATH = TMP / "crash.log"

failures = []


def check(name, cond, extra=""):
    if cond:
        print(f"PASS {name}")
    else:
        print(f"FAIL {name} {extra}")
        failures.append(name)


import logging

logger = logging.getLogger("ae.crashlog.test")
logger.setLevel(logging.DEBUG)
logger.propagate = False
handler = logging.FileHandler(LOG_PATH, mode="w", encoding="utf-8")
handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
logger.addHandler(handler)


def read_log() -> str:
    handler.flush()
    try:
        return LOG_PATH.read_text(encoding="utf-8")
    except OSError:
        return ""


# --------------------------------------------------------- main-thread hook
default_hook = sys.excepthook
crashlog.install_excepthook(logger)
check("sys.excepthook was replaced", sys.excepthook is not default_hook)

# ------------------------------------------------------- idempotency guard
first_hook = sys.excepthook
crashlog.install_excepthook(logger)
check("install_excepthook is idempotent", sys.excepthook is first_hook)

# -------------------------------------------------- worker-thread exceptions
def _boom():
    raise RuntimeError("thread kaboom")


worker = threading.Thread(target=_boom, name="ae-test-worker")
worker.start()
worker.join()

log_text = read_log()
check("worker-thread exception is logged",
      "Uncaught exception in thread" in log_text, log_text)
check("worker-thread log names the thread",
      "ae-test-worker" in log_text, log_text)
check("worker-thread log carries the message",
      "thread kaboom" in log_text, log_text)

# ------------------------------------------------------- Qt warning routing
before = len(read_log())
crashlog.install_qt_message_handler(logger)
from PySide6.QtCore import QtMsgType, qInstallMessageHandler, qWarning  # noqa: E402

qWarning("crashlog-test-warning")
log_text = read_log()
check("Qt warning is routed to the log",
      "crashlog-test-warning" in log_text, log_text)
check("Qt warning is tagged as a warning",
      "Qt warning" in log_text, log_text)

# Restore the process-default Qt handler so nothing else is swallowed.
qInstallMessageHandler(None)

# --------------------------------------------------------- install_all wiring
crashlog._installed_qt_handler = False  # allow re-install for the combined entry
crashlog.install_all(logger)
check("install_all installs the qt handler",
      crashlog._installed_qt_handler is True)

# ------------------------------------------------------- crash dialog (opt-in)
check("the dialog is not installed by default", crashlog._reporter is None)

crashlog.install_all(logger, show_dialog=True)
first_reporter = crashlog._reporter
check("install_all(show_dialog=True) installs the reporter",
      first_reporter is not None)
crashlog.install_crash_dialog(logger)
check("install_crash_dialog is idempotent", crashlog._reporter is first_reporter)

# Capture the box instead of driving a real modal dialog offscreen.
calls = []
_orig_show_box = crashlog._show_crash_box


def _fake_box(heading, detail):
    calls.append((heading, detail))
    return False


crashlog._show_crash_box = _fake_box
try:
    # A worker-thread crash is queued onto the GUI thread.
    crashlog._last_dialog_time = 0.0
    worker2 = threading.Thread(target=_boom, name="ae-dialog-worker")
    worker2.start()
    worker2.join()
    app.processEvents()
    check("worker-thread crash reaches the dialog",
          any("thread kaboom" in heading for heading, _ in calls), calls)
    check("crash detail carries the traceback",
          any("Traceback" in detail for _, detail in calls), calls)

    # Main-thread dispatch defers through the event loop as well.
    calls.clear()
    crashlog._last_dialog_time = 0.0
    try:
        raise ValueError("main kaboom")
    except ValueError:
        exc_type, exc, tb = sys.exc_info()
        crashlog._notify_crash(exc_type, exc, tb)
    app.processEvents()
    check("main-thread crash reaches the dialog",
          any("main kaboom" in heading for heading, _ in calls), calls)

    # Shutting down degrades to log-only.
    calls.clear()
    crashlog._last_dialog_time = 0.0
    crashlog._mark_shutting_down()
    try:
        raise RuntimeError("quiet kaboom")
    except RuntimeError:
        exc_type, exc, tb = sys.exc_info()
        crashlog._notify_crash(exc_type, exc, tb)
    app.processEvents()
    check("shutdown suppresses the crash dialog", calls == [], calls)
    crashlog._shutting_down = False
finally:
    crashlog._show_crash_box = _orig_show_box

print()
if failures:
    print(f"FINAL_CRASHLOG_FAILED: {failures}")
    sys.exit(1)
print("FINAL_CRASHLOG_OK")
