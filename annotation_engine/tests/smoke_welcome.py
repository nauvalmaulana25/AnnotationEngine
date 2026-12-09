"""Headless smoke test for returning to the welcome screen.

Regression: ``showWelcomeDialog()`` opened a modal dialog parented to the
visible main window.  A modal dialog blocks input but does not hide its
parent, so the editor (toolbar, image grid, canvas, labels panel) stayed
painted around the welcome screen.  The window must be hidden while the
dialog runs and restored afterwards.
"""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

TMP = Path(tempfile.mkdtemp(prefix="ae_welcome_"))

import annotation_engine.config as config
config.DATABASE_PATH = TMP / "test.db"
config.PROJECTS_DIR = TMP / "projects"
import annotation_engine.core.database as dbm
dbm.DATABASE_PATH = config.DATABASE_PATH

from PySide6.QtGui import QColor, QPixmap
from PySide6.QtWidgets import QApplication, QDialog

app = QApplication([])
failures = []


def check(name, cond, extra=""):
    if cond:
        print(f"PASS {name}")
    else:
        print(f"FAIL {name} {extra}")
        failures.append(name)


import annotation_engine.ui.main_window as mw
import annotation_engine.ui.welcome_window as ww

# The constructor must not open a real dialog; individual tests restore the
# real method when they need it.
real_show_welcome = mw.MainWindow.showWelcomeDialog
mw.MainWindow.showWelcomeDialog = lambda self: None
mw.QMessageBox.warning = staticmethod(lambda *a, **k: 0)
mw.QMessageBox.information = staticmethod(lambda *a, **k: 0)
mw.QMessageBox.critical = staticmethod(lambda *a, **k: 0)
mw.QMessageBox.question = staticmethod(lambda *a, **k: mw.QMessageBox.Discard)


def make_project(name, filename, size=(200, 150)):
    pid = dbm.create_project(name, TMP / "projects")
    base = Path(dbm.get_project(pid)["base_path"])
    (base / "images").mkdir(parents=True, exist_ok=True)
    pixmap = QPixmap(*size)
    pixmap.fill(QColor("#dbeafe"))
    pixmap.save(str(base / "images" / filename))
    image_id = dbm.add_image(
        pid, filename, f"images/{filename}", size[0], size[1]
    )
    return pid, image_id


pid_a, image_a = make_project("WelcomeA", "a.png")
pid_b, image_b = make_project("WelcomeB", "b.png")

window = mw.MainWindow()
window.resize(1400, 900)
# Visit B first so it has a "last image" recorded; the switch test then
# verifies that reopening it restores that image rather than nothing.
window.loadProject(pid_b)
window.loadImage(image_b)
window.loadProject(pid_a)
window.loadImage(image_a)
window.show()
app.processEvents()

check("editor is visible before returning to the welcome screen",
      window.isVisible())


# --------------------------------------------------------------- helpers
def run_welcome(decision, selected=None, quit_requested=False):
    """Run the real showWelcomeDialog with a scripted dialog decision.

    Returns a dict describing what the dialog saw while ``exec()`` ran, so
    the test can assert on the parent's visibility at that moment.
    """
    seen = {}
    original_exec = ww.WelcomeWindow.exec

    def fake_exec(self):
        seen["parent_visible"] = self.parent().isVisible()
        seen["parent"] = self.parent()
        seen["has_active_project"] = bool(
            self.parent() and getattr(self.parent(), "current_project_id", None)
        )
        self.selected_project_id = selected
        self.quit_requested = quit_requested
        return decision

    ww.WelcomeWindow.exec = fake_exec
    try:
        real_show_welcome(window)
    finally:
        ww.WelcomeWindow.exec = original_exec
    app.processEvents()
    return seen


# ------------------------------------------- editor hidden during dialog
seen = run_welcome(QDialog.DialogCode.Rejected)
check("welcome dialog is parented to the main window",
      seen.get("parent") is window, seen.get("parent"))
check("editor window is hidden while the welcome dialog runs",
      seen.get("parent_visible") is False, seen.get("parent_visible"))
check("the welcome dialog still offers 'Back to Current Project'",
      seen.get("has_active_project") is True)
check("editor comes back after dismissing the welcome dialog",
      window.isVisible())
check("dismissing keeps the current project loaded",
      window.current_project_id == pid_a, window.current_project_id)
check("dismissing keeps the current image loaded",
      window.current_image_id == image_a, window.current_image_id)

# --------------------------------------------- switching to a new project
seen = run_welcome(QDialog.DialogCode.Accepted, selected=pid_b)
check("editor is hidden while choosing a different project",
      seen.get("parent_visible") is False, seen.get("parent_visible"))
check("editor comes back after opening another project", window.isVisible())
check("the chosen project is now loaded",
      window.current_project_id == pid_b, window.current_project_id)
check("the new project's last image is restored",
      window.current_image_id == image_b, window.current_image_id)

# ------------------------------------------------- reopening the same one
seen = run_welcome(QDialog.DialogCode.Accepted, selected=pid_b)
check("reopening the same project also restores the editor",
      window.isVisible() and window.current_project_id == pid_b)

# -------------------------------------------------- no project on startup
# The startup path must not show the window early: main.py owns the first
# show(). Simulate it by hiding the window and asking for a project.
window.hide()
app.processEvents()
seen = run_welcome(QDialog.DialogCode.Accepted, selected=pid_a)
check("a hidden window is not shown by the welcome flow",
      not window.isVisible())
check("a hidden window still loads the chosen project",
      window.current_project_id == pid_a, window.current_project_id)
window.show()
app.processEvents()

# ------------------------------------- closing a project returns home
seen = run_welcome(QDialog.DialogCode.Accepted, selected=pid_a)
window.closeProject()
app.processEvents()
check("closing a project leaves the editor visible again", window.isVisible())
check("closing a project clears the project id",
      window.current_project_id is None, window.current_project_id)

# The window is now on the welcome screen; reopen a project for teardown.
seen = run_welcome(QDialog.DialogCode.Accepted, selected=pid_a)
check("picking a project from the post-close welcome screen restores the editor",
      window.isVisible() and window.current_project_id == pid_a)

# --------------------------------------------------------------- teardown
window.annotations_dirty = False
window.close()

print()
if failures:
    print(f"FINAL_WELCOME_FAILED: {failures}")
    sys.exit(1)
print("FINAL_WELCOME_OK")
