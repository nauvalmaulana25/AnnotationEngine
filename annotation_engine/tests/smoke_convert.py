"""Headless smoke test for Convert Segments to Bounding Boxes."""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

TMP = Path(tempfile.mkdtemp(prefix="ae_convert_"))

import annotation_engine.config as config
config.DATABASE_PATH = TMP / "test.db"
config.PROJECTS_DIR = TMP / "projects"
import annotation_engine.core.database as dbm
dbm.DATABASE_PATH = config.DATABASE_PATH

from PySide6.QtCore import QSettings
from PySide6.QtGui import QColor, QPixmap
from PySide6.QtWidgets import QApplication, QDialogButtonBox

app = QApplication([])
failures = []


def check(name, cond, extra=""):
    if cond:
        print(f"PASS {name}")
    else:
        print(f"FAIL {name} {extra}")
        failures.append(name)


def polygon(label, points, **extra):
    return {"label": label, "points": points, "shape_type": "polygon",
            "flags": {}, "group_id": None, "description": "", "mask": None,
            **extra}


def rectangle(label, points, **extra):
    return {"label": label, "points": points, "shape_type": "rectangle",
            "flags": {}, "group_id": None, "description": "", "mask": None,
            **extra}


def point(label, x, y):
    return {"label": label, "points": [[x, y]], "shape_type": "point",
            "flags": {}, "group_id": None, "description": "", "mask": None}


# ------------------------------------------------------- canvas conversion
from annotation_engine.ui.canvas import AnnotationCanvas

triangle = [[10, 10], [60, 10], [60, 40]]
shapes = [
    polygon("seg", triangle, group_id=4, flags={"occluded": True},
            description="keep"),
    rectangle("seg", [[0, 0], [5, 5]]),
    point("pt", 3, 3),
    {"label": "ln", "points": [[0, 0], [9, 9]], "shape_type": "line",
     "flags": {}, "group_id": None, "description": "", "mask": None},
    polygon("seg", triangle, locked=True),
]

converted, skipped = AnnotationCanvas.countConvertibleShapeDicts(
    shapes, "rectangle"
)
check("counts convertible segments", converted == 1, converted)
check("counts skipped points, lines and locked shapes", skipped == 3, skipped)

out, converted, skipped = AnnotationCanvas.convertShapeDicts(
    shapes, "rectangle"
)
check("one shape converted", converted == 1, converted)
check("three shapes skipped", skipped == 3, skipped)
check("converted shape is a rectangle", out[0]["shape_type"] == "rectangle",
      out[0]["shape_type"])
check("rectangle keeps the segment's bounds",
      out[0]["points"] == [[10.0, 10.0], [60.0, 10.0], [60.0, 40.0]]
      or out[0]["points"] == [[10, 10], [60, 40]],
      out[0]["points"])
check("label preserved", out[0]["label"] == "seg", out[0]["label"])
check("group id preserved", out[0]["group_id"] == 4, out[0]["group_id"])
check("flags preserved", out[0]["flags"] == {"occluded": True},
      out[0]["flags"])
check("description preserved", out[0]["description"] == "keep",
      out[0]["description"])
check("point left untouched", out[2]["shape_type"] == "point",
      out[2]["shape_type"])
check("line left untouched", out[3]["shape_type"] == "line",
      out[3]["shape_type"])
check("locked shape left untouched", out[4]["shape_type"] == "polygon",
      out[4]["shape_type"])
check("input list is not mutated",
      [s["shape_type"] for s in shapes] ==
      ["polygon", "rectangle", "point", "line", "polygon"],
      [s["shape_type"] for s in shapes])

# Already-rectangle shapes are ignored, not reported as skipped.
_, converted, skipped = AnnotationCanvas.convertShapeDicts(
    [rectangle("seg", [[0, 0], [5, 5]])], "rectangle"
)
check("a rectangle is not counted as converted", converted == 0, converted)
check("a rectangle is not counted as skipped", skipped == 0, skipped)

# Label filter narrows the run.
out, converted, skipped = AnnotationCanvas.convertShapeDicts(
    [polygon("cat", triangle), polygon("dog", triangle)],
    "rectangle", {"dog"},
)
check("label filter converts only the chosen label", converted == 1, converted)
check("label filter leaves the other label alone",
      out[0]["shape_type"] == "polygon", out[0]["shape_type"])
check("label filter converts the chosen one",
      out[1]["shape_type"] == "rectangle", out[1]["shape_type"])

# Index filter restricts to the selection.
out, converted, skipped = AnnotationCanvas.convertShapeDicts(
    [polygon("a", triangle), polygon("b", triangle), polygon("c", triangle)],
    "rectangle", None, {1},
)
check("index filter converts only the selected position", converted == 1,
      converted)
check("index filter keeps the others as segments",
      [s["shape_type"] for s in out] == ["polygon", "rectangle", "polygon"],
      [s["shape_type"] for s in out])

# A circle converts to its bounding box too.
circle = {"label": "c", "points": [[50, 50], [70, 50]], "shape_type": "circle",
          "flags": {}, "group_id": None, "description": "", "mask": None}
out, converted, _ = AnnotationCanvas.convertShapeDicts([circle], "rectangle")
check("a circle converts to a box", converted == 1, converted)
check("circle box type", out[0]["shape_type"] == "rectangle",
      out[0]["shape_type"])

# --------------------------------------------------------------- dialog
from annotation_engine.ui.dialogs.convert_to_bbox import (
    CONVERT_SCOPE_ALL,
    CONVERT_SCOPE_CURRENT,
    CONVERT_SCOPE_IMAGES,
    CONVERT_SCOPE_SHAPES,
    ConvertToBBoxDialog,
)

QSettings().remove("annotation/convert_scope")

image_shapes = [polygon("seg", triangle), point("pt", 1, 1)]
dialog = ConvertToBBoxDialog(
    None,
    annotations={10: image_shapes, 11: image_shapes, 12: []},
    labels=["seg", "pt"],
    current_image_id=10,
    selected_image_ids=[11],
    selected_shapes=[image_shapes[0], image_shapes[1]],
    image_count=3,
)
scopes = [dialog.scope_combo.itemData(i)
          for i in range(dialog.scope_combo.count())]
check("dialog offers four scopes",
      scopes == [CONVERT_SCOPE_CURRENT, CONVERT_SCOPE_SHAPES,
                 CONVERT_SCOPE_IMAGES, CONVERT_SCOPE_ALL],
      scopes)
check("dialog defaults to the current image",
      dialog.scope() == CONVERT_SCOPE_CURRENT, dialog.scope())
check("scope labels carry their counts",
      "2 on this image" in dialog.scope_combo.itemText(1)
      and "(1)" in dialog.scope_combo.itemText(2)
      and "(3)" in dialog.scope_combo.itemText(3),
      [dialog.scope_combo.itemText(i) for i in range(4)])

check("current-image count", dialog.counts() == (1, 1, 1), dialog.counts())
dialog.scope_combo.setCurrentIndex(
    dialog.scope_combo.findData(CONVERT_SCOPE_SHAPES)
)
check("selected-shapes count", dialog.counts() == (1, 1, 1), dialog.counts())
dialog.scope_combo.setCurrentIndex(
    dialog.scope_combo.findData(CONVERT_SCOPE_IMAGES)
)
check("selected-images count", dialog.counts() == (1, 1, 1), dialog.counts())
dialog.scope_combo.setCurrentIndex(
    dialog.scope_combo.findData(CONVERT_SCOPE_ALL)
)
check("all-images count", dialog.counts() == (2, 2, 2), dialog.counts())
check("preview describes the run",
      "Will convert 2 shape(s) in 2 image(s)" in dialog.preview_label.text(),
      dialog.preview_label.text())

# Unticking a label narrows the run; unticking everything disables Convert.
dialog.label_boxes["seg"].setChecked(False)
check("unticking a label removes its shapes", dialog.counts()[0] == 0,
      dialog.counts())
ok_button = dialog.buttons.button(QDialogButtonBox.Ok)
check("Convert disabled when nothing converts", not ok_button.isEnabled())
dialog.label_boxes["seg"].setChecked(True)
check("Convert re-enabled once a label is back", ok_button.isEnabled())

dialog._setAllLabels(False)
check("None clears every label", dialog.selectedLabels() == [],
      dialog.selectedLabels())
dialog._setAllLabels(True)
check("All restores every label", sorted(dialog.selectedLabels()) ==
      ["pt", "seg"], dialog.selectedLabels())

# Scope is remembered for the next run.
dialog.scope_combo.setCurrentIndex(
    dialog.scope_combo.findData(CONVERT_SCOPE_ALL)
)
dialog.accept()
check("scope is remembered", str(QSettings().value(
    "annotation/convert_scope")) == CONVERT_SCOPE_ALL,
    QSettings().value("annotation/convert_scope"))
reopened = ConvertToBBoxDialog(
    None, annotations={10: image_shapes}, labels=["seg"],
    current_image_id=10, selected_image_ids=[], selected_shapes=[],
    image_count=1,
)
check("scope survives reopening", reopened.scope() == CONVERT_SCOPE_ALL,
      reopened.scope())

# Unavailable scopes are disabled rather than hidden.
empty = ConvertToBBoxDialog(
    None, annotations={}, labels=["seg"], current_image_id=None,
    selected_image_ids=[], selected_shapes=[], image_count=0,
)
model = empty.scope_combo.model()
enabled = [model.item(i).isEnabled()
           for i in range(empty.scope_combo.count())]
check("scopes without anything to act on are disabled",
      enabled == [False, False, False, False], enabled)
QSettings().remove("annotation/convert_scope")

# --------------------------------------------------------- window wiring
import annotation_engine.ui.main_window as mw

mw.MainWindow.showWelcomeDialog = lambda self: None
messages = []


def _record(kind):
    def handler(parent, title, text, *args, **kwargs):
        messages.append((kind, title, text))
        return 0
    return handler


for kind in ("information", "warning", "critical"):
    setattr(mw.QMessageBox, kind, staticmethod(_record(kind)))

project_id = dbm.create_project("Convert", TMP / "projects")
base = Path(dbm.get_project(project_id)["base_path"])
(base / "images").mkdir(parents=True, exist_ok=True)
image_ids = []
for name in ("a.png", "b.png", "c.png"):
    path = base / "images" / name
    pixmap = QPixmap(320, 240)
    pixmap.fill(QColor("white"))
    pixmap.save(str(path))
    image_ids.append(dbm.add_image(project_id, name, f"images/{name}", 320, 240))

for image_id, path in zip(image_ids, ("../images/a.png",
                                      "../images/b.png",
                                      "../images/c.png")):
    dbm.save_annotation(image_id, {
        "version": "5.4.1", "flags": {}, "imagePath": path,
        "imageData": None, "imageHeight": 240, "imageWidth": 320,
        "shapes": [polygon("seg", triangle), point("pt", 1, 1)],
    })

window = mw.MainWindow()
window.resize(1100, 800)
window.show()
app.processEvents()
window.loadProject(project_id)
app.processEvents()
window.loadImage(image_ids[0])
app.processEvents()

check("convert action is enabled with a project open",
      window.toolbar.convert_to_bbox_action.isEnabled())
check("convert action offers a scope",
      "…" in window.toolbar.convert_to_bbox_action.text(),
      window.toolbar.convert_to_bbox_action.text())

# Selected images scope writes only those images.
window._applyConvertToBBox(CONVERT_SCOPE_IMAGES, {"seg"}, [image_ids[1]])
app.processEvents()
other = dbm.get_annotation(image_ids[1])["data"]["shapes"]
check("selected image was converted",
      [s["shape_type"] for s in other] == ["rectangle", "point"],
      [s["shape_type"] for s in other])
untouched = dbm.get_annotation(image_ids[2])["data"]["shapes"]
check("unselected image is untouched",
      [s["shape_type"] for s in untouched] == ["polygon", "point"],
      [s["shape_type"] for s in untouched])

# Current image is a single undoable edit.
window.canvas.loadShapes(dbm.get_annotation(image_ids[0])["data"]["shapes"])
window.canvas._resetHistory()
window._applyConvertToBBox(CONVERT_SCOPE_CURRENT, {"seg"}, [image_ids[0]])
app.processEvents()
current = window.canvas.getShapesData()
check("current image converted in the canvas",
      [s["shape_type"] for s in current] == ["rectangle", "point"],
      [s["shape_type"] for s in current])
check("current-image conversion is undoable", window.canvas.canUndo())
window.canvas.undo()
app.processEvents()
check("undo restores the segments",
      [s["shape_type"] for s in window.canvas.getShapesData()]
      == ["polygon", "point"],
      [s["shape_type"] for s in window.canvas.getShapesData()])
window.canvas.redo()
app.processEvents()

# Selected-shapes scope only converts the selection.
window.canvas.loadShapes([
    polygon("seg", triangle),
    polygon("seg", [[100, 100], [150, 100], [150, 140]]),
    point("pt", 1, 1),
])
window.canvas._resetHistory()
window.canvas.select_shapes(shapes=[window.canvas.shapes[1]])
window._applyConvertToBBox(CONVERT_SCOPE_SHAPES, {"seg"}, [image_ids[0]])
app.processEvents()
types = [s["shape_type"] for s in window.canvas.getShapesData()]
check("selected-shapes scope converts only the selection",
      types == ["polygon", "rectangle", "point"], types)

# All-images scope covers every annotated image.
for image_id, path in zip(image_ids, ("../images/a.png",
                                      "../images/b.png",
                                      "../images/c.png")):
    dbm.save_annotation(image_id, {
        "version": "5.4.1", "flags": {}, "imagePath": path,
        "imageData": None, "imageHeight": 240, "imageWidth": 320,
        "shapes": [polygon("seg", triangle)],
    })
window.current_image_id = None
window.loadImage(image_ids[0])
app.processEvents()
window._applyConvertToBBox(CONVERT_SCOPE_ALL, {"seg"}, list(image_ids))
app.processEvents()
# The current image is written through the canvas, so its database copy
# lands on the autosave timer rather than immediately.
window._flushAutosave()
app.processEvents()
all_types = [
    [s["shape_type"] for s in dbm.get_annotation(i)["data"]["shapes"]]
    for i in image_ids
]
check("all-images scope converts every image",
      all(types == ["rectangle"] for types in all_types), all_types)
check("all-images run is reported",
      "Converted" in (window.status_bar.currentMessage() or ""),
      window.status_bar.currentMessage())

# Running again finds nothing to do rather than failing.
window._applyConvertToBBox(CONVERT_SCOPE_ALL, {"seg"}, list(image_ids))
app.processEvents()
check("a second run reports nothing to convert",
      "Nothing to convert" in (window.status_bar.currentMessage() or ""),
      window.status_bar.currentMessage())

# The label JSON mirrors the database.
check("converted shapes reached the label file",
      (base / "labels" / "b.json").exists())

window.annotations_dirty = False
window.close()

print()
if failures:
    print(f"FINAL_CONVERT_FAILED: {failures}")
    sys.exit(1)
print("FINAL_CONVERT_OK")
