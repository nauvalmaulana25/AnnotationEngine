"""Headless smoke test for OBB arrow rotation (geometry, sidebar, canvas)."""
import math
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

TMP = Path(tempfile.mkdtemp(prefix="ae_obb_dir_"))

import annotation_engine.config as config
config.DATABASE_PATH = TMP / "test.db"
config.PROJECTS_DIR = TMP / "projects"
import annotation_engine.core.database as dbm
dbm.DATABASE_PATH = config.DATABASE_PATH

import numpy as np
from PySide6.QtGui import QColor, QPixmap
from PySide6.QtWidgets import QApplication

app = QApplication([])
failures = []


def check(name, cond, extra=""):
    if cond:
        print(f"PASS {name}")
    else:
        print(f"FAIL {name} {extra}")
        failures.append(name)


# ---------------------------------------------------------------- geometry
from annotation_engine.services.obb_refine import (
    SQUARE_TOLERANCE, canonical_oriented_points, first_edge_angle,
    long_axis_angle, rotate_obb_points,
)


def arrow(points):
    """Full 0-360 direction of the first edge (what LabelMe rotates to)."""
    dx = points[1][0] - points[0][0]
    dy = points[1][1] - points[0][1]
    return math.degrees(math.atan2(dy, dx)) % 360


def angle_between(a, b):
    diff = abs(a - b) % 360
    return min(diff, 360 - diff)


def corners(points):
    return sorted((round(x, 6), round(y, 6)) for x, y in points)


# The shape reported for image 4 of the syauqi ganteng project.
legacy = [[1597.803833, 365.529785], [1637.321045, 775.614502],
          [210.933716, 913.066406], [171.416504, 502.981689]]
ring = canonical_oriented_points(legacy)

check("canonical ring keeps every corner", corners(ring) == corners(legacy),
      ring)
check("canonical arrow follows the hull",
      angle_between(arrow(ring), 354.5) < 1.0, round(arrow(ring), 1))

expected_cycle = [84.5, 174.5, 264.5, 354.5]
for press, want in enumerate(expected_cycle, start=1):
    ring = rotate_obb_points(ring, 90)
    check(f"clockwise press {press} -> {want} deg",
          angle_between(arrow(ring), want) < 1.0, round(arrow(ring), 1))
    check(f"press {press} keeps the rectangle",
          corners(ring) == corners(legacy), ring)

check("four presses restore the original order",
      np.array_equal(
          rotate_obb_points(
              rotate_obb_points(canonical_oriented_points(legacy), 90), 270
          ),
          np.asarray(canonical_oriented_points(legacy)),
      ))

anticlockwise = rotate_obb_points(canonical_oriented_points(legacy), -90)
check("anticlockwise press goes up",
      angle_between(arrow(anticlockwise), 264.5) < 1.0, round(arrow(anticlockwise), 1))

check("rotation ignores non-four-point shapes",
      rotate_obb_points([[0, 0], [1, 1], [2, 2]], 90).tolist()
      == [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
check("rotation by 0 is a no-op",
      np.array_equal(rotate_obb_points(ring, 0), np.asarray(ring)))
check("rotation keeps the array shape LabelMe expects",
      rotate_obb_points(ring, 90).shape == (4, 2),
      rotate_obb_points(ring, 90).shape)
check("rotation by 180 flips the arrow",
      angle_between(arrow(rotate_obb_points(ring, 180)), (arrow(ring) + 180) % 360) < 1.0)

# Tolerance regression: a hull of aspect 1.2 whose short edge points right
# must still start on its long edge (this is what produced perpendicular
# arrows when the tolerance was 1.5).
hull = [[0.0, 0.0], [300.0, 0.0], [300.0, 250.0], [0.0, 250.0]]
ordered = canonical_oriented_points(hull)
check("aspect 1.2 hull starts on the long edge",
      angle_between(first_edge_angle(ordered), long_axis_angle(ordered)) < 1e-6,
      (first_edge_angle(ordered), long_axis_angle(ordered)))
check("tolerance is tight", SQUARE_TOLERANCE <= 1.05, SQUARE_TOLERANCE)

square = [[0.0, 0.0], [200.0, 0.0], [200.0, 200.0], [0.0, 200.0]]
square_arrow = arrow(canonical_oriented_points(square))
check("a true square defaults to pointing right",
      angle_between(square_arrow, 0.0) < 1.0, round(square_arrow, 1))

# ---------------------------------------------------------------- sidebar
from annotation_engine.ui.widgets.label_list import LabelListWidget

widget = LabelListWidget()
widget.addLabel("boat")
widget.addLabel("dock")
widget.syncFromShapes([
    {"label": "boat", "shape_type": "oriented_rectangle", "points": legacy},
    {"label": "boat", "shape_type": "oriented_rectangle", "points": legacy},
    {"label": "dock", "shape_type": "rectangle", "points": [[0, 0], [5, 5]]},
])


def row(label):
    item = widget._findItem(label)
    return widget.list_widget.itemWidget(item, 0) if item else None


boat_row, dock_row = row("boat"), row("dock")
check("oriented-box label shows rotate buttons",
      not boat_row.rotate_cw_btn.isHidden()
      and not boat_row.rotate_ccw_btn.isHidden())
check("plain label hides rotate buttons",
      dock_row.rotate_cw_btn.isHidden() and dock_row.rotate_ccw_btn.isHidden())
check("sidebar detects oriented labels", widget.labelHasOrientedBoxes("boat")
      and not widget.labelHasOrientedBoxes("dock"))

requests = []
widget.obbRotateRequested.connect(lambda label, deg: requests.append((label, deg)))
boat_row.rotate_cw_btn.click()
boat_row.rotate_ccw_btn.click()
check("buttons emit the label and step",
      requests == [("boat", 90), ("boat", -90)], requests)

widget.syncFromShapes([
    {"label": "boat", "shape_type": "polygon", "points": [[0, 0], [1, 1], [2, 2]]},
])
check("buttons hide once the label has no oriented boxes",
      row("boat").rotate_cw_btn.isHidden())
widget.close()

# ---------------------------------------------------------------- canvas
import annotation_engine.ui.main_window as mw

mw.MainWindow.showWelcomeDialog = lambda self: None
mw.QMessageBox.warning = staticmethod(lambda *a, **k: 0)
mw.QMessageBox.information = staticmethod(lambda *a, **k: 0)
mw.QMessageBox.critical = staticmethod(lambda *a, **k: 0)

pid = dbm.create_project("ObbDirection", TMP / "projects")
base = Path(dbm.get_project(pid)["base_path"])
(base / "images").mkdir(parents=True, exist_ok=True)
path = base / "images" / "a.png"
pixmap = QPixmap(320, 240)
pixmap.fill(QColor("white"))
pixmap.save(str(path))
image_id = dbm.add_image(pid, "a.png", "images/a.png", 320, 240)

window = mw.MainWindow()
window.current_project_id = pid
window.loadImage(image_id)
app.processEvents()

obb = lambda label, pts, **extra: {
    "label": label, "points": pts, "group_id": None, "description": "",
    "shape_type": "oriented_rectangle", "flags": {}, "mask": None, **extra,
}
other = {"label": "dock", "points": [[1, 1], [9, 9]], "group_id": None,
         "description": "", "shape_type": "rectangle", "flags": {},
         "mask": None}

window.canvas.applyShapes([
    obb("boat", canonical_oriented_points(legacy)),
    obb("boat", canonical_oriented_points(hull)),
    other,
])
app.processEvents()

before = window.canvas.getShapesData()
turn_count = window.canvas.rotateObbDirectionByLabel("boat", 90)
after = window.canvas.getShapesData()
app.processEvents()

check("rotates every oriented box of the label", turn_count == 2, turn_count)
check("rectangles are left alone", after[2]["points"] == other["points"], after[2])
check("boxes keep their corners",
      corners(after[0]["points"]) == corners(before[0]["points"]),
      after[0]["points"])
check("arrows advanced 90 degrees",
      angle_between(arrow(after[0]["points"]), (arrow(before[0]["points"]) + 90) % 360) < 1.0,
      (round(arrow(before[0]["points"]), 1), round(arrow(after[0]["points"]), 1)))
check("manual direction is flagged",
      all(s["flags"].get("direction") == "manual"
          for s in after if s["shape_type"] == "oriented_rectangle"),
      [s["flags"] for s in after])

check("rotation is undoable", window.canvas.canUndo())
window.canvas.undo()
app.processEvents()
restored = window.canvas.getShapesData()
check("undo restores the previous order",
      restored[0]["points"] == before[0]["points"], restored[0]["points"])
window.canvas.redo()
app.processEvents()

# Selection wins over the whole label.
window.canvas.select_shapes(shapes=[window.canvas.shapes[0]])
app.processEvents()
single = window.canvas.rotateObbDirectionByLabel("boat", 90)
app.processEvents()
check("selection limits the rotation to the selected box", single == 1, single)

# Locked shapes are skipped.
window.canvas.select_shapes(shapes=[])
window.canvas.shapes[0].locked = True
window.canvas.shapes[1].locked = True
app.processEvents()
check("locked boxes are not rotated",
      window.canvas.rotateObbDirectionByLabel("boat", 90) == 0)
window.canvas.shapes[0].locked = False
window.canvas.shapes[1].locked = False

check("unknown label is a no-op",
      window.canvas.rotateObbDirectionByLabel("nope", 90) == 0)

# ---------------------------------------------------------------- persistence
window.saveAnnotation(silent=True)
stored = dbm.get_annotation(image_id)["data"]["shapes"]
check("rotation reaches the database",
      all(s["flags"].get("direction") == "manual"
          for s in stored if s["shape_type"] == "oriented_rectangle"),
      [s["flags"] for s in stored])
label_file = base / "labels" / "a.json"
check("rotation reaches the label file",
      label_file.exists() and "manual" in label_file.read_text())

# ---------------------------------------------------------------- migration
from annotation_engine.scripts import normalize_obb

manual_shape = {
    "label": "boat", "points": legacy, "group_id": None, "description": "",
    "shape_type": "oriented_rectangle",
    "flags": {"direction": "manual"}, "mask": None,
}
kept, changed = normalize_obb.normalize_shapes([manual_shape])
check("migration leaves manual directions alone",
      changed == 0 and kept[0]["points"] == legacy, (changed, kept[0]["points"]))

auto_shape = dict(manual_shape, flags={})
fixed, changed = normalize_obb.normalize_shapes([auto_shape])
check("migration still normalises unflagged shapes",
      changed == 1 and angle_between(arrow(fixed[0]["points"]), 354.5) < 1.0,
      fixed[0]["points"])

window.annotations_dirty = False
window.close()

print()
if failures:
    print(f"FINAL_OBB_DIRECTION_FAILED: {failures}")
    sys.exit(1)
print("FINAL_OBB_DIRECTION_OK")