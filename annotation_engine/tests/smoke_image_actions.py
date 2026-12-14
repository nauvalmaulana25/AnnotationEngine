"""Headless smoke test for the grid's bulk split / delete actions."""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

TMP = Path(tempfile.mkdtemp(prefix="ae_actions_"))

import annotation_engine.config as config
config.DATABASE_PATH = TMP / "test.db"
config.PROJECTS_DIR = TMP / "projects"
config.THUMBNAIL_CACHE_DIR = TMP / "thumbs"
import annotation_engine.core.database as dbm
dbm.DATABASE_PATH = config.DATABASE_PATH

from PySide6.QtGui import QPixmap, QColor
from PySide6.QtWidgets import QApplication

app = QApplication([])
failures = []


def check(name, cond, extra=""):
    if cond:
        print(f"PASS {name}")
    else:
        print(f"FAIL {name} {extra}")
        failures.append(name)


# ---------------------------------------------------------------- fixture
pid = dbm.create_project("Actions", TMP / "projects")
base = Path(dbm.get_project(pid)["base_path"])
(base / "images").mkdir(parents=True, exist_ok=True)
(base / "labels").mkdir(parents=True, exist_ok=True)
for name in ("a.png", "b.png", "c.png"):
    pm = QPixmap(40, 30)
    pm.fill(QColor("white"))
    pm.save(str(base / "images" / name))
    dbm.add_image(pid, name, f"images/{name}", 40, 30, 0, "train")

images = dbm.get_project_images(pid)
ids = [image["id"] for image in images]

# Give each image an annotation and a mirrored label file, so delete can check
# both the row and the file.
for image in images:
    dbm.save_annotation(image["id"], {
        "version": "5.4.1", "flags": {},
        "imagePath": f"../images/{image['filename']}",
        "imageData": None, "imageHeight": 30, "imageWidth": 40,
        "shapes": [{"label": "box", "shape_type": "rectangle",
                    "points": [[1, 1], [9, 9]], "flags": {}, "group_id": None,
                    "description": "", "mask": None}],
    })
    (base / "labels" / f"{Path(image['filename']).stem}.json").write_text("{}")

# ---------------------------------------------------------------- window
import annotation_engine.ui.main_window as mw
import annotation_engine.ui.main_window_mixins.image_actions as ia

mw.MainWindow.showWelcomeDialog = lambda self: None
mw.MainWindow._prewarmAutoAnnotate = lambda self: None

window = mw.MainWindow()
window.loadProject(pid)
app.processEvents()

check("window loaded every image", len(window._project_images) == 3,
      len(window._project_images))

# ---------------------------------------------------------------- reassign
window.reassignSplitForImages([ids[0], ids[1]], "val")
splits = {image["id"]: image["split"] for image in dbm.get_project_images(pid)}
check("reassign sets the chosen split",
      splits[ids[0]] == "val" and splits[ids[1]] == "val", splits)
check("reassign leaves other images alone", splits[ids[2]] == "train", splits)

window.reassignSplitForImages([ids[0]], None)
splits = {image["id"]: image["split"] for image in dbm.get_project_images(pid)}
check("reassign can clear a split to unassigned", splits[ids[0]] is None,
      splits)
grid_splits = {
    image["id"]: image["split"] for image in window.sidebar.image_grid.model.images
}
check("reassign updates the grid rows in place",
      grid_splits[ids[0]] is None and grid_splits[ids[1]] == "val",
      grid_splits)

# ---------------------------------------------------------------- delete
window.loadImage(ids[1])
app.processEvents()
check("image b is open before delete", window.current_image_id == ids[1],
      window.current_image_id)

# Auto-confirm the delete prompt.
_real_question = ia.QMessageBox.question
ia.QMessageBox.question = staticmethod(
    lambda *args, **kwargs: ia.QMessageBox.Yes
)
try:
    window.deleteSelectedImages([ids[1], ids[2]])
finally:
    ia.QMessageBox.question = _real_question

remaining = [image["id"] for image in dbm.get_project_images(pid)]
check("delete removes the rows", remaining == [ids[0]], remaining)
check("delete drops the annotation",
      dbm.get_annotation(ids[1]) is None and dbm.get_annotation(ids[2]) is None)
check("delete removes mirrored label files",
      not (base / "labels" / "b.json").exists()
      and not (base / "labels" / "c.json").exists())
check("deleting the open image clears the canvas",
      window.current_image_id is None and not window.canvas.shapes,
      window.current_image_id)
check("grid reflects the deletion",
      len(window.sidebar.image_grid.model.images) == 1,
      len(window.sidebar.image_grid.model.images))

# A cancelled confirmation deletes nothing.
ia.QMessageBox.question = staticmethod(
    lambda *args, **kwargs: ia.QMessageBox.Cancel
)
try:
    window.deleteSelectedImages([ids[0]])
finally:
    ia.QMessageBox.question = _real_question
check("cancelling the prompt keeps the image",
      len(dbm.get_project_images(pid)) == 1,
      len(dbm.get_project_images(pid)))

window.annotations_dirty = False
window.close()

print()
if failures:
    print(f"FINAL_IMAGE_ACTIONS_FAILED: {failures}")
    sys.exit(1)
print("FINAL_IMAGE_ACTIONS_OK")
