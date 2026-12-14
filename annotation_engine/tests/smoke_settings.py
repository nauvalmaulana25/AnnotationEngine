"""Headless smoke test for the new Settings entries (thumbnail size, split)."""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

TMP = Path(tempfile.mkdtemp(prefix="ae_settings_"))

import annotation_engine.config as config
config.DATABASE_PATH = TMP / "test.db"
config.PROJECTS_DIR = TMP / "projects"
config.THUMBNAIL_CACHE_DIR = TMP / "thumbs"
import annotation_engine.core.database as dbm
dbm.DATABASE_PATH = config.DATABASE_PATH

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

app = QApplication([])
# Keep the test's QSettings out of the user's real configuration.
app.setOrganizationName("AnnotationEngineTest")
app.setApplicationName("AnnotationEngineTest")

failures = []


def check(name, cond, extra=""):
    if cond:
        print(f"PASS {name}")
    else:
        print(f"FAIL {name} {extra}")
        failures.append(name)


settings = QSettings()
settings.remove("thumbnail_size")
settings.remove("default_split")

# ------------------------------------------------------------ settings dialog
from annotation_engine.ui.dialogs.settings_dialog import SettingsDialog

dialog = SettingsDialog()
sizes = [
    dialog.thumbnail_size.itemData(i)
    for i in range(dialog.thumbnail_size.count())
]
check("thumbnail presets are 120/180/256", sizes == [120, 180, 256], sizes)
check("thumbnail defaults to 180",
      dialog.thumbnail_size.currentData() == 180,
      dialog.thumbnail_size.currentData())

dialog.thumbnail_size.setCurrentIndex(dialog.thumbnail_size.findData(256))
dialog.default_split.setCurrentIndex(dialog.default_split.findData("val"))
dialog.saveSettings()

check("saving stores the thumbnail size",
      int(settings.value("thumbnail_size")) == 256,
      settings.value("thumbnail_size"))
check("saving stores the default split",
      settings.value("default_split") == "val",
      settings.value("default_split"))

# ---------------------------------------------------------- import dialog seed
from annotation_engine.ui.dialogs.import_images import ImportImagesDialog

import_dialog = ImportImagesDialog(project_id=None)
check("import dialog seeds the stored split",
      import_dialog.split_combo.currentData() == "val",
      import_dialog.split_combo.currentData())
check("import dialog keeps the None option first",
      import_dialog.split_combo.itemData(0) is None,
      import_dialog.split_combo.itemData(0))
import_dialog.close()

# --------------------------------------------------------- window applies size
import annotation_engine.ui.main_window as mw

mw.MainWindow.showWelcomeDialog = lambda self: None
mw.MainWindow._prewarmAutoAnnotate = lambda self: None

window = mw.MainWindow()
window._applyThumbnailSize()
grid = window.sidebar.image_grid
check("window applies the stored thumbnail size",
      grid.model.thumbnail_size.width() == 256
      and grid.grid_delegate.thumb_size == 256,
      (grid.model.thumbnail_size.width(), grid.grid_delegate.thumb_size))

# An out-of-range stored value falls back to the default rather than 0.
settings.setValue("thumbnail_size", 9999)
window._applyThumbnailSize()
check("invalid thumbnail size falls back to 180",
      grid.model.thumbnail_size.width() == 180,
      grid.model.thumbnail_size.width())

window.annotations_dirty = False
window.close()

settings.remove("thumbnail_size")
settings.remove("default_split")

print()
if failures:
    print(f"FINAL_SETTINGS_FAILED: {failures}")
    sys.exit(1)
print("FINAL_SETTINGS_OK")
