"""Headless smoke test for the zoom controls living in the top toolbar."""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

TMP = Path(tempfile.mkdtemp(prefix="ae_zoom_"))

import annotation_engine.config as config
config.DATABASE_PATH = TMP / "test.db"
config.PROJECTS_DIR = TMP / "projects"
import annotation_engine.core.database as dbm
dbm.DATABASE_PATH = config.DATABASE_PATH

from PySide6.QtGui import QColor, QPixmap
from PySide6.QtWidgets import QApplication, QToolBar

app = QApplication([])
failures = []


def check(name, cond, extra=""):
    if cond:
        print(f"PASS {name}")
    else:
        print(f"FAIL {name} {extra}")
        failures.append(name)


import annotation_engine.ui.main_window as mw

mw.MainWindow.showWelcomeDialog = lambda self: None
mw.QMessageBox.warning = staticmethod(lambda *a, **k: 0)
mw.QMessageBox.information = staticmethod(lambda *a, **k: 0)
mw.QMessageBox.critical = staticmethod(lambda *a, **k: 0)

pid = dbm.create_project("ZoomToolbar", TMP / "projects")
base = Path(dbm.get_project(pid)["base_path"])
(base / "images").mkdir(parents=True, exist_ok=True)
path = base / "images" / "a.png"
pixmap = QPixmap(1200, 800)
pixmap.fill(QColor("#dbeafe"))
pixmap.save(str(path))
image_id = dbm.add_image(pid, "a.png", "images/a.png", 1200, 800)

window = mw.MainWindow()
app.processEvents()

# ------------------------------------------------------------ placement
zoom = window.zoom_widget
toolbar = window.zoom_toolbar
check("zoom widget lives in a toolbar", isinstance(toolbar, QToolBar))
check("zoom widget is a child of the zoom toolbar",
      toolbar.isAncestorOf(zoom), zoom.parent())
check("zoom controls are no longer floating over the canvas",
      zoom.parent() is not window.canvas_scroll_area.viewport())
check("zoom toolbar sits in the top area",
      window.toolBarArea(toolbar) == mw.Qt.TopToolBarArea,
      window.toolBarArea(toolbar))
check("zoom toolbar is fixed in place",
      not toolbar.isMovable() and not toolbar.isFloatable())
check("zoom toolbar has an object name for saved window state",
      bool(toolbar.objectName()), toolbar.objectName())
check("zoom toolbar is distinct from the annotation toolbar",
      toolbar is not window.toolbar)
check("plus and minus are icon buttons, not text",
      not zoom.zoom_in_btn.text() and not zoom.zoom_out_btn.text()
      and not zoom.zoom_in_btn.icon().isNull()
      and not zoom.zoom_out_btn.icon().isNull())
check("fit button stays a text button", zoom.fit_btn.text() == "Fit")
check("zoom controls start disabled without a project",
      not zoom.isEnabled())

# ------------------------------------------------------------ enablement
window.loadProject(pid)
app.processEvents()
check("zoom controls enable with a project", zoom.isEnabled())

window.loadImage(image_id)
app.processEvents()
window.show()
app.processEvents()

# ------------------------------------------------------------ behaviour
check("loadImage fits the image", window.canvas.scale > 0)
start = window.canvas.scale
zoom.zoom_in_btn.click()
app.processEvents()
zoomed_in = window.canvas.scale
check("plus button zooms in", zoomed_in > start, (start, zoomed_in))

zoom.zoom_out_btn.click()
app.processEvents()
check("minus button zooms back out",
      abs(window.canvas.scale - start) < 1e-6, window.canvas.scale)

zoom.zoom_combo.setCurrentText("250%")
zoom.onZoomTextEntered()
app.processEvents()
check("typed percentage applies", abs(window.canvas.scale - 2.5) < 1e-6,
      window.canvas.scale)
check("status bar mirrors the zoom",
      window.status_bar.zoom_label.text() == "250%",
      window.status_bar.zoom_label.text())

zoom.fit_btn.click()
app.processEvents()
check("fit button re-fits the view", window.canvas.scale < 2.5,
      window.canvas.scale)
check("fit updates the combo",
      zoom.zoom_combo.currentText() == f"{int(round(window.canvas.scale * 100))}%",
      zoom.zoom_combo.currentText())

# The toolbar must not squeeze the controls into unusable sizes.
fit_width = zoom.fit_btn.width()
for width in (1400, 1150, 980, 860):
    window.resize(width, 780)
    app.processEvents()
    check(f"zoom stays visible at {width}px", zoom.isVisible(),
          window.width())
    check(f"fit button is not clipped at {width}px",
          zoom.fit_btn.width() >= fit_width and zoom.fit_btn.width() >= 18,
          zoom.fit_btn.width())
    right_edge = zoom.mapTo(window, zoom.rect().topRight()).x()
    check(f"zoom hugs the right edge at {width}px",
          right_edge >= window.width() - 20, (right_edge, window.width()))

# ------------------------------------------------------------ teardown
window.closeProject()
app.processEvents()
check("closing the project disables the zoom controls", not zoom.isEnabled())

window.annotations_dirty = False
window.close()

print()
if failures:
    print(f"FINAL_ZOOM_TOOLBAR_FAILED: {failures}")
    sys.exit(1)
print("FINAL_ZOOM_TOOLBAR_OK")
