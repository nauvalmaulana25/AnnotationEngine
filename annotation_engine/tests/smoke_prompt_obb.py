"""Headless smoke test for Prompt OBB geometry, tab and window wiring."""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

TMP = Path(tempfile.mkdtemp(prefix="ae_prompt_obb_"))

import annotation_engine.config as config
config.DATABASE_PATH = TMP / "test.db"
config.PROJECTS_DIR = TMP / "projects"
import annotation_engine.core.database as dbm
dbm.DATABASE_PATH = config.DATABASE_PATH

import cv2
import numpy as np
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtGui import QColor, QPixmap
from PySide6.QtWidgets import QApplication, QMessageBox

app = QApplication([])
failures = []


def check(name, cond, extra=""):
    if cond:
        print(f"PASS {name}")
    else:
        print(f"FAIL {name} {extra}")
        failures.append(name)


def wait(ms=300):
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


def polygon_area(points):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return 0.5 * abs(sum(
        xs[i] * ys[(i + 1) % len(points)] - xs[(i + 1) % len(points)] * ys[i]
        for i in range(len(points))
    ))


# ------------------------------------------------------- geometry
from annotation_engine.services.mobile_sam import (
    MIN_MASK_AREA, MobileSAMService, mask_to_oriented_points,
)
from annotation_engine.services.obb_refine import (
    canonical_oriented_points, fallback_rectangle_shape, first_edge_angle,
    long_axis_angle, oriented_shape,
)


def filled_rect(center, size, angle, shape=(240, 320)):
    mask = np.zeros(shape, dtype=np.uint8)
    corners = cv2.boxPoints((center, size, angle)).astype(np.int32)
    cv2.fillPoly(mask, [corners], 255)
    return mask


rotated = filled_rect((160, 120), (80, 30), 30)
corners = mask_to_oriented_points(rotated)
check("rotated mask yields four corners", len(corners) == 4, corners)
check("rotated corners have the mask's area",
      abs(polygon_area(corners) - 80 * 30) <= 0.10 * (80 * 30),
      polygon_area(corners))
check("corner order is deterministic",
      mask_to_oriented_points(rotated) == corners)
check("first edge follows the long axis",
      abs(first_edge_angle(corners) - long_axis_angle(corners)) < 1e-6,
      (first_edge_angle(corners), long_axis_angle(corners)))

axis = filled_rect((160, 120), (100, 50), 0)
axis_corners = mask_to_oriented_points(axis)
check("axis-aligned mask keeps its bounds",
      min(p[0] for p in axis_corners) >= 109
      and max(p[0] for p in axis_corners) <= 211
      and min(p[1] for p in axis_corners) >= 94
      and max(p[1] for p in axis_corners) <= 146, axis_corners)

check("empty mask produces no box",
      mask_to_oriented_points(np.zeros((50, 50), dtype=np.uint8)) == [])
tiny = np.zeros((10, 10), dtype=np.uint8)
tiny[4:6, 4:6] = 1
check("speckle below the area floor is ignored",
      MIN_MASK_AREA == 16.0 and mask_to_oriented_points(tiny) == [])

# ------------------------------------------------------- arrow direction
# LabelMe draws the direction arrow along points[0] -> points[1]
# (labelme/_shape/_oriented_rectangle.py).  A hull that rises to the right
# must therefore start on its long, rightward edge, not the short one.


def angle_between(a, b):
    diff = abs(a - b) % 180
    return min(diff, 180 - diff)


def labelme_arrow_angle(points):
    """Mirror LabelMe's own arrow computation exactly."""
    import numpy as _np

    edge = _np.array(points[1]) - _np.array(points[0])
    return float(_np.degrees(_np.arctan2(edge[1], edge[0]))) % 180


# A ship-like bar: long side 400 px, short side 120 px, tilted like image 4.
for tilt, expected in ((-5.5, 174.5), (5.5, 5.5), (-40.0, 140.0), (40.0, 40.0)):
    mask = filled_rect((320, 240), (400, 120), tilt, shape=(480, 640))
    pts = mask_to_oriented_points(mask)
    arrow = labelme_arrow_angle(pts)
    axis = long_axis_angle(pts)
    check(f"arrow follows the hull at {tilt:+.1f} deg",
          angle_between(arrow, axis) < 2.0,
          (round(arrow, 1), round(axis, 1)))
    check(f"arrow points right at {tilt:+.1f} deg",
          angle_between(arrow, expected) < 2.0,
          (round(arrow, 1), expected))

# The same rectangle rotated by a degree must not flip the arrow.
previous = None
for tilt in range(-8, 9):
    mask = filled_rect((320, 240), (400, 120), tilt, shape=(480, 640))
    arrow = labelme_arrow_angle(mask_to_oriented_points(mask))
    if previous is not None:
        check(f"arrow stable across tilt {tilt:+d} deg",
              angle_between(arrow, previous) < 3.0,
              (round(previous, 1), round(arrow, 1)))
    previous = arrow

# A vertical hull resolves to "down" rather than flipping to the left.
vertical = filled_rect((320, 240), (400, 120), 89.5, shape=(480, 640))
vertical_arrow = labelme_arrow_angle(mask_to_oriented_points(vertical))
check("vertical hull points down",
      angle_between(vertical_arrow, 90.0) < 3.0, round(vertical_arrow, 1))

# Degenerate input is refused rather than silently mis-ordered.
check("canonical ordering needs four corners",
      canonical_oriented_points([[0, 0], [1, 1], [2, 2]]) == [])
check("canonical ordering preserves the rectangle",
      sorted(map(tuple, canonical_oriented_points(
          [[0, 0], [10, 0], [10, 5], [0, 5]])))
      == sorted([(0.0, 0.0), (10.0, 0.0), (10.0, 5.0), (0.0, 5.0)]))

# The exact stored shape from the reported image (id 2674) is re-ordered
# without moving any corner.
reported = [[1597.803833, 365.529785], [1637.321045, 775.614502],
            [210.933716, 913.066406], [171.416504, 502.981689]]
reported_fixed = canonical_oriented_points(reported)
check("reported box is re-ordered, not reshaped",
      sorted(map(tuple, reported_fixed)) == sorted(map(tuple, reported)),
      reported_fixed)
check("reported box arrow now follows the hull",
      angle_between(first_edge_angle(reported_fixed), 174.5) < 2.0,
      round(first_edge_angle(reported_fixed), 1))
check("reported box arrow no longer points down",
      angle_between(first_edge_angle(reported_fixed), 84.5) > 80,
      round(first_edge_angle(reported_fixed), 1))

# ------------------------------------------------------- shape helpers
shape = oriented_shape("car", corners)
check("oriented shape is a rotated rectangle",
      shape["shape_type"] == "oriented_rectangle"
      and shape["label"] == "car", shape)
check("oriented corners are floats",
      all(isinstance(v, float) for point in shape["points"] for v in point),
      shape["points"])
check("oriented shape starts on the long axis",
      angle_between(first_edge_angle(shape["points"]),
                    long_axis_angle(shape["points"])) < 1e-6,
      shape["points"])
fallback = fallback_rectangle_shape("boat", [10, 20, 30, 50])
check("fallback shape is an axis-aligned rectangle",
      fallback["shape_type"] == "rectangle"
      and fallback["points"] == [[10.0, 20.0], [30.0, 50.0]], fallback)
check("empty label becomes 'object'",
      oriented_shape("", corners)["label"] == "object")

# ------------------------------------------------------- segment_oriented
service = MobileSAMService("/nonexistent/mobile_sam.pt", device="cpu",
                           auto_download=False)
first = filled_rect((100, 100), (60, 20), 15)
second = np.zeros_like(first)
service.segment = lambda image_path, boxes, progress_callback=None, min_score=0.0: [
    first, second,
]
entries = service.segment_oriented(
    "/tmp/img.png",
    [[1, 1, 10, 10], [2, 2, 20, 20]],
    ["car", "boat"],
)
check("oriented entries keep prompt order and labels",
      len(entries) == 1 and entries[0][0] == 0 and entries[0][1] == "car",
      entries)
check("empty mask is recorded as skipped",
      service.last_skipped_labels == ["boat"], service.last_skipped_labels)
check("oriented entry carries four corners",
      len(entries[0][2]) == 4, entries[0][2])

# ------------------------------------------------------- dialog tab
from annotation_engine.ui.dialogs import auto_annotate as aa
from annotation_engine.ui.dialogs.auto_annotate import AutoAnnotateDialog

dialog = AutoAnnotateDialog(labels=["car", "boat"])
titles = [dialog.tabs.tabText(i) for i in range(dialog.tabs.count())]
check("Prompt OBB is its own tab",
      titles[1] == "Prompt OBB" and titles[0] == "Grounding DINO", titles)
check("run is disabled before a prompt is typed",
      not dialog.prompt_obb_btn.isEnabled())

dialog.prompt_obb_prompt.setText("car, boat")
app.processEvents()
check("run enables once a prompt exists", dialog.prompt_obb_btn.isEnabled())

dialog.sam_model_present = lambda: True
payloads = []
dialog.runPromptObb.connect(payloads.append)
dialog._emitPromptObb()
check("payload carries prompts and thresholds",
      payloads and payloads[0]["prompts"] == ["car", "boat"]
      and payloads[0]["threshold"] == 0.3
      and payloads[0]["min_mask_score"] == 0.25
      and payloads[0]["fallback_box"] is True, payloads)
check("payload carries a scope",
      payloads and payloads[0]["scope"] in ("current", "selected", "all"),
      payloads)

original_mode = dialog.gdino_mode
dialog.gdino_mode = "cloud"
all_index = dialog.prompt_obb_scope.findData("all")
dialog.prompt_obb_scope.setCurrentIndex(all_index)
dialog._emitPromptObb()
check("cloud mode forces the current image",
      payloads[-1]["scope"] == "current", payloads[-1])
dialog.gdino_mode = original_mode

runs_before = len(payloads)
downloads = []
dialog.downloadMobileSAM.connect(lambda: downloads.append(1))
dialog.sam_model_present = lambda: False
real_question = QMessageBox.question
QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.Yes)
try:
    dialog._emitPromptObb()
finally:
    QMessageBox.question = real_question
check("missing MobileSAM requests a download instead of running",
      downloads and len(payloads) == runs_before, (downloads, len(payloads)))
dialog.sam_model_present = lambda: True

real_sam_status = aa.prompt_obb_tab.mobile_sam_status
aa.prompt_obb_tab.mobile_sam_status = lambda: {
    "present": True, "path": TMP / "models" / "mobile_sam.pt", "size": 4096,
}
dialog.refreshPromptObbStatus()
check("status reports a ready MobileSAM",
      "ready" in dialog.prompt_obb_status.text().lower()
      and dialog.prompt_obb_download_btn.isHidden(),
      dialog.prompt_obb_status.text())
aa.prompt_obb_tab.mobile_sam_status = lambda: {
    "present": False, "path": TMP / "models" / "mobile_sam.pt", "size": 0,
}
dialog.refreshPromptObbStatus()
check("status offers a download when MobileSAM is missing",
      "not downloaded" in dialog.prompt_obb_status.text().lower()
      and not dialog.prompt_obb_download_btn.isHidden(),
      dialog.prompt_obb_status.text())
aa.prompt_obb_tab.mobile_sam_status = real_sam_status
dialog.close()

# ------------------------------------------------------- window integration
import annotation_engine.ui.main_window as mw

mw.MainWindow.showWelcomeDialog = lambda self: None
mw.QMessageBox.warning = staticmethod(lambda *a, **k: 0)
mw.QMessageBox.critical = staticmethod(lambda *a, **k: 0)
mw.QMessageBox.information = staticmethod(lambda *a, **k: 0)

pid = dbm.create_project("PromptOBB", TMP / "projects")
base = Path(dbm.get_project(pid)["base_path"])
(base / "images").mkdir(parents=True, exist_ok=True)
image_ids = []
for name in ("a.png", "b.png"):
    path = base / "images" / name
    pixmap = QPixmap(320, 240)
    pixmap.fill(QColor("white"))
    pixmap.save(str(path))
    image_ids.append(dbm.add_image(pid, name, f"images/{name}", 320, 240))

window = mw.MainWindow()
window.current_project_id = pid
window.loadImage(image_ids[0])
app.processEvents()
window._grounding_dino_mode = "local"
window._syncGridAnnotations = lambda: None


class FakeDetector:
    device_description = "CPU"

    def detect(self, image_path, prompts, threshold, progress_callback=None):
        return [{"label": prompts[0], "score": 0.9, "box": [10, 20, 90, 60]}]


class FakeSegmenter:
    device_description = "CPU"

    def __init__(self, entries):
        self.entries = entries
        self.calls = []

    def segment_oriented(self, image_path, boxes, labels,
                         progress_callback=None, min_score=0.0):
        self.calls.append((boxes, labels, min_score))
        return list(self.entries)


oriented_corners = [[10.0, 20.0], [90.0, 24.0], [88.0, 58.0], [8.0, 54.0]]
window.localGroundingDinoService = lambda device: FakeDetector()
window.mobileSamService = lambda device: FakeSegmenter(
    [(0, "car", oriented_corners)]
)
window.runPromptObb({
    "prompts": ["car"], "threshold": 0.3, "min_mask_score": 0.25,
    "fallback_box": True, "scope": "current", "device": "cpu",
})
wait(800)

canvas_shapes = window.canvas.getShapesData()
check("pipeline writes an oriented rectangle",
      len(canvas_shapes) == 1
      and canvas_shapes[0]["shape_type"] == "oriented_rectangle"
      and canvas_shapes[0]["label"] == "car", canvas_shapes)
check("oriented write is undoable", window.canvas.canUndo())
check("prompt_obb job settled", window._prompt_obb_job is None)

# Fallback: no mask -> keep the DINO box as a plain rectangle.
window.loadImage(image_ids[1])
app.processEvents()
window.mobileSamService = lambda device: FakeSegmenter([])
window.runPromptObb({
    "prompts": ["boat"], "threshold": 0.3, "min_mask_score": 0.25,
    "fallback_box": True, "scope": "current", "device": "cpu",
})
wait(800)
fallback_shapes = window.canvas.getShapesData()
check("missing mask falls back to an axis-aligned rectangle",
      len(fallback_shapes) == 1
      and fallback_shapes[0]["shape_type"] == "rectangle"
      and fallback_shapes[0]["label"] == "boat", fallback_shapes)

# Without the fallback, unusable masks are counted and dropped.
captured = []
real_apply = window._applyGeneratedShapes
window._applyGeneratedShapes = (
    lambda result, engine: captured.append((engine, result)) or 0
)
try:
    window.runPromptObb({
        "prompts": ["bird"], "threshold": 0.3, "min_mask_score": 0.25,
        "fallback_box": False, "scope": "all", "device": "cpu",
    })
    wait(800)
finally:
    window._applyGeneratedShapes = real_apply

result = captured[-1][1] if captured else {}
check("dropped boxes are counted when fallback is off",
      captured and captured[-1][0] == "Prompt OBB"
      and result.get("dropped_count") == 2
      and result.get("fallback_count") == 0, result)

# Empty prompts never enqueue a job.
window.runPromptObb({"prompts": [], "scope": "current"})
check("empty prompt is a no-op", captured and len(captured) == 1, captured)


class _DialogStub:
    def __init__(self):
        self.running = []

    def setPromptObbRunning(self, running):
        self.running.append(running)

    def setProgress(self, *_args):
        pass


stub = _DialogStub()
window._auto_annotate_dialog = stub
window._prompt_obb_job = "job"
window._finishManagedJob("prompt_obb")
check("job completion clears the running state",
      window._prompt_obb_job is None and stub.running == [False], stub.running)
window._auto_annotate_dialog = None

window.annotations_dirty = False
window.close()

# ------------------------------------------------------- migration
from annotation_engine.scripts import normalize_obb

legacy = [[1597.803833, 365.529785], [1637.321045, 775.614502],
          [210.933716, 913.066406], [171.416504, 502.981689]]
dbm.save_annotation(image_ids[0], {
    "version": "5.4.1", "flags": {}, "imageData": None,
    "imagePath": "../images/a.png", "imageWidth": 320, "imageHeight": 240,
    "shapes": [
        {"label": "boat", "points": legacy, "group_id": None,
         "description": "", "shape_type": "oriented_rectangle",
         "flags": {}, "mask": None},
        {"label": "box", "points": [[1, 1], [9, 9]], "group_id": None,
         "description": "", "shape_type": "rectangle",
         "flags": {}, "mask": None},
    ],
})

project = dbm.get_project(pid)
dry = normalize_obb.normalize_project(project, dry_run=True)
check("dry run reports the legacy box",
      dry["changed"] == 1 and dry["images"] == 1, dry)
still_legacy = dbm.get_annotation(image_ids[0])["data"]["shapes"][0]["points"]
check("dry run writes nothing", still_legacy == legacy, still_legacy)

applied = normalize_obb.normalize_project(project)
fixed_shapes = dbm.get_annotation(image_ids[0])["data"]["shapes"]
check("migration rewrites one shape", applied["changed"] == 1, applied)
check("migration keeps every corner",
      sorted(map(tuple, fixed_shapes[0]["points"])) == sorted(map(tuple, legacy)),
      fixed_shapes[0]["points"])
check("migration points the arrow along the hull",
      angle_between(first_edge_angle(fixed_shapes[0]["points"]), 174.5) < 2.0,
      round(first_edge_angle(fixed_shapes[0]["points"]), 1))
check("migration leaves other shape types alone",
      fixed_shapes[1]["points"] == [[1, 1], [9, 9]], fixed_shapes[1])
check("migration is idempotent",
      normalize_obb.normalize_project(project)["changed"] == 0)

print()
if failures:
    print(f"FINAL_PROMPT_OBB_FAILED: {failures}")
    sys.exit(1)
print("FINAL_PROMPT_OBB_OK")