"""Headless smoke test for YOLO service, dialog tab and wiring (no downloads)."""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

TMP = Path(tempfile.mkdtemp(prefix="ae_yolo_"))

import annotation_engine.config as config
config.DATABASE_PATH = TMP / "test.db"
config.PROJECTS_DIR = TMP / "projects"
import annotation_engine.core.database as dbm
dbm.DATABASE_PATH = config.DATABASE_PATH

import numpy as np
from PySide6.QtCore import QEventLoop, QSettings, QTimer
from PySide6.QtGui import QColor, QPixmap
from PySide6.QtWidgets import QApplication

from annotation_engine.services.device import HardwareProfile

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


# ------------------------------------------------------- service conversion
from annotation_engine.services.yolo_service import (
    COCO_KEYPOINTS, LOW_SPEC_IMGSZ, LOW_SPEC_MAX_DET, STANDARD_IMGSZ,
    STANDARD_MAX_DET, YOLOService, predict_options, yolo_engine_key,
)

check("COCO-17 keypoint names hardcoded", len(COCO_KEYPOINTS) == 17,
      len(COCO_KEYPOINTS))

service = YOLOService("/nonexistent/yolo11n.pt", device="cpu")

NAMES = {0: "person", 1: "car"}


class _Boxes:
    def __init__(self, xyxy, conf, cls):
        self.xyxy = np.asarray(xyxy, dtype=np.float32)
        self.conf = np.asarray(conf, dtype=np.float32)
        self.cls = np.asarray(cls, dtype=np.float32)


class _DetectResult:
    def __init__(self, boxes):
        self.boxes = boxes


det = service._detect_shapes(
    _DetectResult(_Boxes(
        [[10, 10, 50, 60], [100, 20, 200, 90]],
        [0.9, 0.8], [0, 1],
    )),
    NAMES, None,
)
check("detect emits a rectangle per box", len(det) == 2, det)
check("detect rectangle uses corners",
      det[0]["shape_type"] == "rectangle"
      and det[0]["points"] == [[10.0, 10.0], [50.0, 60.0]], det[0])
check("detect labels from names",
      [s["label"] for s in det] == ["person", "car"], [s["label"] for s in det])

det_person = service._detect_shapes(
    _DetectResult(_Boxes(
        [[10, 10, 50, 60], [100, 20, 200, 90]],
        [0.9, 0.8], [0, 1],
    )),
    NAMES, {"person"},
)
check("detect filters to ticked classes",
      [s["label"] for s in det_person] == ["person"],
      [s["label"] for s in det_person])


class _Masks:
    def __init__(self, xy):
        self.xy = xy


class _SegResult:
    def __init__(self, xy, cls):
        self.masks = _Masks(xy)
        self.boxes = _Boxes(None, None, cls)


seg = service._segment_shapes(
    _SegResult(
        [np.array([[0, 0], [10, 0], [10, 10], [0, 10]], np.float32),
         np.array([[50, 50], [60, 50]], np.float32)],  # < 3 points: dropped
        [0, 1],
    ),
    NAMES, None,
)
check("segment converts masks to polygons", len(seg) == 1, seg)
check("segment drops degenerate contours",
      seg[0]["shape_type"] == "polygon" and len(seg[0]["points"]) == 4, seg)


class _Keypoints:
    def __init__(self, xy, conf):
        self.xy = np.asarray(xy, dtype=np.float32)
        self.conf = np.asarray(conf, dtype=np.float32)


class _PoseResult:
    def __init__(self, xy, conf, cls):
        self.keypoints = _Keypoints(xy, conf)
        self.boxes = _Boxes(None, None, cls)


pose = service._pose_shapes(
    _PoseResult(
        [[[5, 5], [6, 6]] + [[0, 0]] * 15],  # person 0: nose + left_eye
        [[0.9, 0.8] + [0.0] * 15],
        [0],
    ),
    NAMES, None,
)
check("pose emits one point per valid keypoint", len(pose) == 2, pose)
check("pose labels keypoint + class",
      [s["label"] for s in pose] == ["person_nose", "person_left_eye"],
      [s["label"] for s in pose])
check("pose groups keypoints per person",
      all(s["group_id"] == 0 for s in pose), [s["group_id"] for s in pose])
check("pose points are single-point shapes",
      all(s["shape_type"] == "point" for s in pose),
      [s["shape_type"] for s in pose])


class _Obb:
    def __init__(self, corners, cls):
        self.xyxyxyxy = np.asarray(corners, dtype=np.float32)
        self.cls = np.asarray(cls, dtype=np.float32)


class _ObbResult:
    def __init__(self, corners, cls):
        self.obb = _Obb(corners, cls)


obb = service._obb_shapes(
    _ObbResult([[[16.0, 303.0], [31.1, 287.8], [4.7, 261.6], [-10.4, 276.9]]],
               [0]),
    NAMES, None,
)
check("obb maps to oriented_rectangle", len(obb) == 1, obb)
check("obb keeps 4 raw corners (no clamp)",
      obb[0]["shape_type"] == "oriented_rectangle"
      and len(obb[0]["points"]) == 4
      and abs(obb[0]["points"][3][0] - (-10.4)) < 1e-3, obb[0])


# ------------------------------------------------------- predict + fake model
class _FakeModel:
    task = "detect"
    names = {0: "person", 1: "car"}

    def __init__(self):
        self.calls = []

        class _Inner:
            def to(self, device):
                pass

        self.model = _Inner()

    def predict(self, source=None, conf=None, iou=None, device=None,
                verbose=False, imgsz=None, max_det=None):
        self.calls.append({
            "conf": conf, "iou": iou, "device": device,
            "imgsz": imgsz, "max_det": max_det,
        })
        if conf == 0.0:  # sentinel for "no detections"
            return []
        return [_DetectResult(_Boxes(
            [[1, 1, 9, 9], [20, 20, 30, 30]], [0.9, 0.8], [0, 1]
        ))]


fake = _FakeModel()
service._model = fake
shapes = service.predict("/tmp/img.png", ["person"], 0.5, 0.4)
check("predict filters and forwards conf/iou",
      fake.calls and fake.calls[0]["conf"] == 0.5
      and fake.calls[0]["iou"] == 0.4, fake.calls)
check("predict returns only ticked classes",
      [s["label"] for s in shapes] == ["person"], [s["label"] for s in shapes])
check("standard preset passes 640 / 300",
      fake.calls and fake.calls[0]["imgsz"] == STANDARD_IMGSZ
      and fake.calls[0]["max_det"] == STANDARD_MAX_DET, fake.calls)

service._model = _FakeModel()
low_shapes = service.predict(
    "/tmp/img.png", ["person"], 0.5, 0.4, low_spec=True
)
check("low-spec preset passes 416 / 100",
      service._model.calls
      and service._model.calls[0]["imgsz"] == LOW_SPEC_IMGSZ
      and service._model.calls[0]["max_det"] == LOW_SPEC_MAX_DET,
      service._model.calls)
check("low-spec input is stride aligned",
      LOW_SPEC_IMGSZ % 32 == 0, LOW_SPEC_IMGSZ)
check("predict_options switch on low_spec",
      predict_options(False) == {
          "imgsz": STANDARD_IMGSZ, "max_det": STANDARD_MAX_DET,
      }
      and predict_options(True) == {
          "imgsz": LOW_SPEC_IMGSZ, "max_det": LOW_SPEC_MAX_DET,
      })
check("engine key is per checkpoint",
      yolo_engine_key("/models/yolo11n-seg.pt") == "yolo:yolo11n-seg.pt"
      and yolo_engine_key("") == "yolo",
      yolo_engine_key("/models/yolo11n-seg.pt"))
service.unload()
check("unload releases the model", service._model is None)

service._model = _FakeModel()
empty = service.predict("/tmp/img.png", ["person"], 0.0, 0.4)
check("empty results do not crash", empty == [], empty)


# ------------------------------------------------------- classify is rejected
class _ClassifyModel(_FakeModel):
    task = "classify"


service._model = _ClassifyModel()
cls_shapes = service.predict("/tmp/img.png", None, 0.25, 0.45)
check("classify model produces no shapes", cls_shapes == [], cls_shapes)


# ------------------------------------------------------- OBB dispatch
class _FakeObbModel(_FakeModel):
    task = "obb"
    names = {0: "plane", 1: "ship"}

    def predict(self, source=None, conf=None, iou=None, device=None,
                verbose=False, imgsz=None, max_det=None):
        self.calls.append({
            "conf": conf, "iou": iou, "device": device,
            "imgsz": imgsz, "max_det": max_det,
        })
        return [_ObbResult(
            [[[10.0, 10.0], [20.0, 8.0], [22.0, 20.0], [12.0, 22.0]]],
            [0],
        )]


service._model = _FakeObbModel()
obb_pred = service.predict("/tmp/img.png", ["plane"], 0.25, 0.45)
check("predict dispatches OBB models", len(obb_pred) == 1, obb_pred)
check("predict keeps OBB orientation",
      obb_pred and obb_pred[0]["shape_type"] == "oriented_rectangle"
      and obb_pred[0]["label"] == "plane", obb_pred)
service._model = _FakeObbModel()
check("predict filters OBB classes",
      service.predict("/tmp/img.png", ["ship"], 0.25, 0.45) == [])


# ------------------------------------------------------- model manager
from annotation_engine.services import model_manager as mm

models_dir = TMP / "models"
models_dir.mkdir(parents=True, exist_ok=True)
(models_dir / "yolo11n.pt").write_bytes(b"x")
(models_dir / "yolo11n-seg.pt").write_bytes(b"x")
(models_dir / "yolo11n-obb.pt").write_bytes(b"x")
(models_dir / "mobile_sam.pt").write_bytes(b"x")
(models_dir / "notes.txt").write_bytes(b"x")
original_models_dir = mm.MODELS_DIR
mm.MODELS_DIR = models_dir
try:
    listed = mm.list_yolo_models()
    check("list_yolo_models scans MODELS_DIR for .pt",
          sorted(Path(p).name for p in listed)
          == ["yolo11n-obb.pt", "yolo11n-seg.pt", "yolo11n.pt"], listed)
    check("list_yolo_models ignores non-pt files",
          all(p.endswith(".pt") for p in listed), listed)
    check("list_yolo_models keeps OBB checkpoints",
          "yolo11n-obb.pt" in {Path(p).name for p in listed}, listed)
    check("list_yolo_models excludes MobileSAM",
          "mobile_sam.pt" not in {Path(p).name for p in listed}, listed)
finally:
    mm.MODELS_DIR = original_models_dir

try:
    mm.download_yolo_model("not-a-real-model.pt")
    check("unknown preset raises", False, "no exception raised")
except mm.ModelDownloadError:
    check("unknown preset raises", True)


# ------------------------------------------------------- dialog tab
from annotation_engine.ui.dialogs import auto_annotate as aa
import annotation_engine.ui.dialogs.auto_annotate.yolo_tab as yolo_tab_mod
from annotation_engine.ui.dialogs.auto_annotate import (
    AutoAnnotateDialog, YOLO_SCOPE_CURRENT, YOLO_SCOPE_SELECTED,
    YOLO_SCOPE_UNANNOTATED, YOLO_SCOPE_ALL,
)
from annotation_engine.ui.dialogs.auto_annotate import performance as yolo_perf

# Keep the preset checks deterministic: no local YOLO weights, and preset
# placeholders point at a path that cannot exist.
real_list_yolo = aa.yolo_tab.list_yolo_models
real_yolo_model_path = aa.yolo_tab.yolo_model_path
aa.yolo_tab.list_yolo_models = lambda: []
aa.yolo_tab.yolo_model_path = lambda name: TMP / "no-models" / Path(name).name

dialog = AutoAnnotateDialog()
check("YOLO run disabled before load", not dialog.yolo_btn.isEnabled())
check("YOLO offers a disabled selected-images scope",
      [dialog.yolo_scope.itemData(i) for i in range(dialog.yolo_scope.count())]
      == [YOLO_SCOPE_CURRENT, YOLO_SCOPE_SELECTED, YOLO_SCOPE_UNANNOTATED,
          YOLO_SCOPE_ALL]
      and not dialog.yolo_scope.model().item(1).isEnabled(),
      [dialog.yolo_scope.itemData(i) for i in range(dialog.yolo_scope.count())])
check("YOLO tab has the shared performance control",
      hasattr(dialog, "yolo_performance")
      and hasattr(dialog.yolo_performance, "isLowSpec"))

dialog.setYoloModelInfo("detect", {0: "person", 1: "car"})
check("YOLO label checkboxes populate from model names",
      sorted(dialog.yolo_label_boxes) == ["car", "person"],
      list(dialog.yolo_label_boxes))
check("YOLO labels default to all checked",
      sorted(dialog.selectedYoloLabels()) == ["car", "person"],
      dialog.selectedYoloLabels())
check("YOLO task label shows the task",
      "detect" in dialog.yolo_task_label.text(), dialog.yolo_task_label.text())
check("YOLO run enabled after load", dialog.yolo_btn.isEnabled())

dialog.setYoloModelInfo("obb", {0: "plane", 1: "ship"})
check("OBB task gets a friendly name",
      "Oriented boxes" in dialog.yolo_task_label.text(),
      dialog.yolo_task_label.text())
check("OBB classes populate the checklist",
      sorted(dialog.yolo_label_boxes) == ["plane", "ship"],
      list(dialog.yolo_label_boxes))
check("OBB run enabled after load", dialog.yolo_btn.isEnabled())

model_names = [
    Path(dialog.yolo_model_combo.itemData(i)).name
    for i in range(dialog.yolo_model_combo.count())
]
check("YOLO dropdown offers the OBB preset",
      "yolo11n-obb.pt" in model_names, model_names)
obb_index = next(
    i for i in range(dialog.yolo_model_combo.count())
    if Path(dialog.yolo_model_combo.itemData(i)).name == "yolo11n-obb.pt"
)
dialog.yolo_model_combo.setCurrentIndex(obb_index)
app.processEvents()
check("missing preset shows a download prompt",
      "not downloaded" in dialog.yolo_model_status.text(),
      dialog.yolo_model_status.text())
check("download button shown for a missing preset",
      not dialog.yolo_download_btn.isHidden())

downloads = []
dialog.downloadYoloModel.connect(downloads.append)
dialog._emitDownloadYoloModel()
check("download emits the OBB preset path",
      downloads and Path(downloads[0]['model_path']).name == "yolo11n-obb.pt",
      downloads)

fake_model = TMP / "custom-detector.pt"
fake_model.write_bytes(b"x" * 4096)
dialog.yolo_model_combo.addItem(fake_model.name, str(fake_model))
dialog.yolo_model_combo.setCurrentIndex(dialog.yolo_model_combo.count() - 1)
app.processEvents()
check("present checkpoint reports ready",
      "ready" in dialog.yolo_model_status.text().lower(),
      dialog.yolo_model_status.text())
check("download button hidden for a present checkpoint",
      dialog.yolo_download_btn.isHidden())

dialog.setYoloModelInfo("classify", {0: "a", 1: "b"})
check("classify model keeps run disabled", not dialog.yolo_btn.isEnabled())
check("classify model reports unsupported",
      "not supported" in dialog.yolo_task_label.text(),
      dialog.yolo_task_label.text())
dialog.close()
aa.yolo_tab.list_yolo_models = real_list_yolo
aa.yolo_tab.yolo_model_path = real_yolo_model_path


# ------------------------------------------------------- window integration
import annotation_engine.ui.main_window as mw
import annotation_engine.ui.main_window_mixins.auto_annotate as mw_auto

mw.MainWindow.showWelcomeDialog = lambda self: None

_messages = []


def _record(kind):
    def handler(parent, title, text, *a, **k):
        _messages.append((kind, text))
        return 0
    return handler


mw.QMessageBox.warning = staticmethod(_record("warning"))
mw.QMessageBox.critical = staticmethod(_record("critical"))
mw.QMessageBox.information = staticmethod(_record("info"))

project_id = dbm.create_project("YOLO", TMP / "projects")
base = Path(dbm.get_project(project_id)["base_path"])
(base / "images").mkdir(parents=True, exist_ok=True)
image_ids = []
for name in ("a.png", "b.png"):
    path = base / "images" / name
    pixmap = QPixmap(320, 240)
    pixmap.fill(QColor("white"))
    pixmap.save(str(path))
    image_ids.append(dbm.add_image(project_id, name, f"images/{name}", 320, 240))

window = mw.MainWindow()
window.current_project_id = project_id
window.loadImage(image_ids[0])
app.processEvents()

# Direct-write helper writes through the DB.
new_rect = {"label": "person", "points": [[1, 1], [20, 20]],
            "shape_type": "rectangle", "flags": {}, "group_id": None,
            "description": "", "mask": None}
new_point = {"label": "person_nose", "points": [[5, 5]],
             "shape_type": "point", "flags": {}, "group_id": 0,
             "description": "", "mask": None}

grid_refreshes = []
window._syncGridAnnotations = lambda: grid_refreshes.append(1)

window._applyYoloResult({"results": {
    image_ids[0]: [new_rect, new_point],
    image_ids[1]: [new_rect],
}})

canvas_shapes = window.canvas.getShapesData()
check("current image appended undoably",
      len(canvas_shapes) == 2 and window.canvas.canUndo(),
      len(canvas_shapes))
check("current image keeps the generated labels",
      sorted(s["label"] for s in canvas_shapes) == ["person", "person_nose"],
      [s["label"] for s in canvas_shapes])
other_shapes = dbm.get_annotation(image_ids[1])["data"]["shapes"]
check("other image written directly", len(other_shapes) == 1
      and other_shapes[0]["label"] == "person", other_shapes)
check("grid refreshed for other images", len(grid_refreshes) == 1,
      grid_refreshes)

# Cache keyed by (model_path, device).
s1 = window.yoloService("/m/yolo11n.pt", "cpu")
s2 = window.yoloService("/m/yolo11n.pt", "cpu")
s3 = window.yoloService("/m/yolo11n.pt", "cuda:0")
check("yolo service cached by path+device", s1 is s2 and s1 is not s3)

# ------------------------------------------------- YOLO run: low-spec + resume
from contextlib import contextmanager

stale_image = dict(dbm.get_image(image_ids[1]))
stale_image["width"] = None
stale_image["height"] = None
window._saveShapesForImage(stale_image, [new_rect])
saved_payload = dbm.get_annotation(image_ids[1])["data"]
check("saving shapes refreshes missing dimensions from the DB",
      saved_payload.get("imageWidth") == 320
      and saved_payload.get("imageHeight") == 240,
      saved_payload)

run_model = TMP / "run-yolo.pt"
run_model.write_bytes(b"x" * 1024)
run_model_b = TMP / "other-yolo.pt"
run_model_b.write_bytes(b"x" * 1024)


class FakeYoloService:
    def __init__(self, fail_on=None):
        self.calls = []
        self.loads = 0
        self.unloaded = 0
        self.fail_on = fail_on

    def load(self, progress_callback=None):
        self.loads += 1
        if progress_callback is not None:
            progress_callback(100, "loaded")
        return {"task": "detect", "names": {0: "person"}}

    def predict(self, image_path, labels, conf, iou,
                progress_callback=None, *, low_spec=False):
        self.calls.append({
            "path": str(image_path), "labels": list(labels),
            "conf": conf, "iou": iou, "low_spec": low_spec,
        })
        if self.fail_on is not None and len(self.calls) == self.fail_on:
            raise InterruptedError("Job cancelled")
        if progress_callback is not None:
            progress_callback(100, "done")
        return [dict(new_rect)]

    def unload(self):
        self.unloaded += 1


thread_flags = []


@contextmanager
def fake_inference_threads(low_spec):
    thread_flags.append(low_spec)
    yield


real_run_job = window._runBackgroundJob
real_yolo_service = window.yoloService
real_is_low = mw_auto.is_low_spec
real_threads = mw_auto.inference_threads
run_results = []
run_errors = []


def run_yolo_now(job_type, worker, on_done, on_error, title=""):
    try:
        result = worker(progress_callback=lambda p, m: None)
    except Exception as exc:
        run_errors.append(str(exc))
        on_error(str(exc))
        return "job"
    run_results.append(result)
    on_done(result)
    window._finishManagedJob(job_type)
    return "job"


window._runBackgroundJob = run_yolo_now
mw_auto.inference_threads = fake_inference_threads
window.annotations_dirty = False

# Low-spec on weak hardware forces CPU, thread cap and unload.
model_key = yolo_engine_key(str(run_model))
other_key = yolo_engine_key(str(run_model_b))
dbm.clear_engine_done(project_id, model_key)
dbm.clear_engine_done(project_id, other_key)
dbm.delete_annotation(image_ids[0])
dbm.delete_annotation(image_ids[1])
dbm.save_annotation(image_ids[0], {"shapes": [new_rect]})
dbm.save_annotation(image_ids[1], {"shapes": []})
check("unannotated scope reads saved shapes for a model",
      window._resolveScopeImageIds(
          "unannotated", engine=model_key
      ) == [image_ids[1]],
      window._resolveScopeImageIds(
          "unannotated", engine=model_key
      ))
check("unannotated scope is not per checkpoint",
      window._resolveScopeImageIds(
          "unannotated", engine=other_key
      ) == [image_ids[1]],
      window._resolveScopeImageIds(
          "unannotated", engine=other_key
      ))
made_devices = []
low_service = FakeYoloService()


def low_service_factory(path, device=None):
    made_devices.append(device)
    return low_service


window.yoloService = low_service_factory
mw_auto.is_low_spec = lambda: True
thread_flags.clear()
window.runYolo({
    "model_path": str(run_model), "labels": ["person"],
    "conf": 0.3, "iou": 0.4, "scope": "all",
    "device": "cuda:0", "low_spec": False,
})
check("low-spec YOLO forces CPU on weak hardware",
      made_devices == ["cpu"], made_devices)
check("low-spec YOLO predicts with the preset",
      len(low_service.calls) == 2
      and all(c["low_spec"] for c in low_service.calls),
      low_service.calls)
check("low-spec YOLO caps CPU threads",
      thread_flags == [True], thread_flags)
check("low-spec YOLO unloads the model",
      low_service.unloaded == 1, low_service.unloaded)
check("low-spec YOLO marks every image done",
      dbm.engine_done_ids(project_id, model_key) == set(image_ids),
      dbm.engine_done_ids(project_id, model_key))
check("low-spec YOLO completes its run record",
      dbm.get_resumable_engine_run(project_id, "yolo") is None)
status = window.status_bar.currentMessage()
check("low-spec YOLO status names the preset",
      "YOLO:" in status and "(low-spec)" in status, status)
check("unannotated scope skips images with saved shapes",
      window._resolveScopeImageIds(
          "unannotated", engine=model_key
      ) == [], "expected none")
check("unannotated scope ignores checkpoint bookkeeping",
      window._resolveScopeImageIds(
          "unannotated", engine=other_key
      ) == [], "expected none")

# Standard run keeps the chosen device and does not unload.
mw_auto.is_low_spec = lambda: False
dbm.clear_engine_done(project_id, model_key)
std_devices = []
thread_flags.clear()
std_service = FakeYoloService()


def std_service_factory(path, device=None):
    std_devices.append(device)
    return std_service


window.yoloService = std_service_factory
window.runYolo({
    "model_path": str(run_model), "labels": ["person"],
    "conf": 0.3, "iou": 0.4, "scope": "all",
    "device": "cuda:0", "low_spec": False,
})
check("standard YOLO keeps the chosen device",
      std_devices == ["cuda:0"], std_devices)
check("standard YOLO predicts without low-spec",
      len(std_service.calls) == 2
      and not any(c["low_spec"] for c in std_service.calls),
      std_service.calls)
check("standard YOLO does not unload",
      std_service.unloaded == 0, std_service.unloaded)

# Cancel after the first non-open image keeps progress and resumes.
dbm.clear_engine_done(project_id, model_key)
ordered_ids = [img["id"] for img in dbm.get_project_images(project_id)]
window.annotations_dirty = False
window.loadImage(ordered_ids[1])
app.processEvents()
thread_flags.clear()
cancel_service = FakeYoloService(fail_on=2)
window.yoloService = lambda path, device=None: cancel_service
critical_before = len([m for m in _messages if m[0] == "critical"])
run_errors.clear()
window.runYolo({
    "model_path": str(run_model), "labels": ["person"],
    "conf": 0.3, "iou": 0.4, "scope": "all",
    "device": "cpu", "low_spec": False,
})
check("cancelled YOLO keeps finished images",
      dbm.engine_done_ids(project_id, model_key) == {ordered_ids[0]},
      dbm.engine_done_ids(project_id, model_key))
check("cancelled YOLO leaves a resumable run",
      dbm.get_resumable_engine_run(project_id, "yolo") is not None)
check("cancelled YOLO reports progress saved",
      "interrupted" in window.status_bar.currentMessage().lower(),
      window.status_bar.currentMessage())
check("cancelled YOLO shows no critical dialog",
      len([m for m in _messages if m[0] == "critical"]) == critical_before,
      _messages[-2:])

resume_service = FakeYoloService()
window.yoloService = lambda path, device=None: resume_service
window.runYolo({
    "model_path": str(run_model), "labels": ["person"],
    "conf": 0.3, "iou": 0.4, "scope": "unannotated",
    "device": "cpu", "low_spec": False, "resume": True,
})
resumed_paths = [Path(c["path"]).name for c in resume_service.calls]
remaining = dbm.get_image(ordered_ids[1])["filename"]
check("YOLO resume processes only remaining images",
      resumed_paths == [remaining], resumed_paths)
check("YOLO resume completes the done set",
      dbm.engine_done_ids(project_id, model_key) == set(image_ids),
      dbm.engine_done_ids(project_id, model_key))
check("YOLO resume completes the run record",
      dbm.get_resumable_engine_run(project_id, "yolo") is None)

window._runBackgroundJob = real_run_job
window.yoloService = real_yolo_service
mw_auto.is_low_spec = real_is_low
mw_auto.inference_threads = real_threads
window.loadImage(image_ids[0])

# Download wiring: the dialog signal becomes a managed 'yolo_download' job.
class _DialogStub:
    def __init__(self):
        self.running = []
        self.refreshed = 0

    def setYoloRunning(self, running):
        self.running.append(running)

    def _refreshYoloModels(self):
        self.refreshed += 1

    def refreshYoloStatus(self):
        self.refreshed += 1

    def setProgress(self, *_args):
        pass


stub = _DialogStub()
window._auto_annotate_dialog = stub
jobs = []
real_run_job = window._runBackgroundJob
real_download = mw_auto.download_yolo_model


def fake_run_job(job_type, worker, on_done, on_error, title=""):
    result = worker(progress_callback=None)
    jobs.append((job_type, result))
    on_done(result)
    window._finishManagedJob(job_type)
    return "job"


mw_auto.download_yolo_model = lambda name, progress_callback=None: (
    TMP / "models" / name
)
window._runBackgroundJob = fake_run_job
try:
    window.downloadYoloModel(
        {'model_path': str(TMP / "models" / "yolo11n-obb.pt")}
    )
finally:
    window._runBackgroundJob = real_run_job
    mw_auto.download_yolo_model = real_download
    window._auto_annotate_dialog = None

check("download handler runs a yolo_download job",
      jobs and jobs[0][0] == "yolo_download", jobs)
check("download handler saves under the preset name",
      jobs and Path(jobs[0][1]).name == "yolo11n-obb.pt", jobs)
check("download handler refreshes the YOLO tab",
      stub.refreshed >= 2, stub.refreshed)
check("download handler clears the running state",
      stub.running and stub.running[0] is True
      and stub.running[-1] is False, stub.running)

window.annotations_dirty = False
window.close()

# -------------------------------------------- dialog: performance + scope
real_list_yolo = yolo_tab_mod.list_yolo_models
real_yolo_model_path = yolo_tab_mod.yolo_model_path
yolo_tab_mod.list_yolo_models = lambda: [str(run_model), str(run_model_b)]
yolo_tab_mod.yolo_model_path = (
    lambda name: TMP / "no-models" / Path(name).name
)
real_perf_is_low = yolo_perf.is_low_spec
real_perf_profile = yolo_perf.detect_hardware_profile
QSettings().remove("auto_annotate/yolo_performance")

yolo_perf.is_low_spec = lambda profile=None: False
yolo_perf.detect_hardware_profile = lambda: HardwareProfile(
    True, False, 6.0, 16.0, 8,
)
dialog = AutoAnnotateDialog(project_id=project_id)
app.processEvents()
check("standard machine unlocks YOLO performance",
      dialog.yolo_performance.combo.isEnabled()
      and not dialog.yolo_performance.isLowSpec())
unannotated_index = dialog.yolo_scope.findData(YOLO_SCOPE_UNANNOTATED)
check("unannotated scope shows saved-shape count",
      dialog.yolo_scope.itemText(unannotated_index)
      == "Unannotated images (0)",
      dialog.yolo_scope.itemText(unannotated_index))

other_index = dialog.yolo_model_combo.findData(str(run_model_b))
dialog.yolo_model_combo.setCurrentIndex(other_index)
app.processEvents()
check("unannotated count does not depend on the checkpoint",
      dialog.yolo_scope.itemText(unannotated_index)
      == "Unannotated images (0)",
      dialog.yolo_scope.itemText(unannotated_index))

dbm.save_annotation(image_ids[1], {"shapes": []})
dialog.updateScopeCounts()
check("unannotated count treats empty shapes as unannotated",
      dialog.yolo_scope.itemText(unannotated_index)
      == "Unannotated images (1)",
      dialog.yolo_scope.itemText(unannotated_index))
dbm.save_annotation(image_ids[1], {"shapes": [new_rect]})
dialog.updateScopeCounts()
check("unannotated count refreshes from saved shapes",
      dialog.yolo_scope.itemText(unannotated_index)
      == "Unannotated images (0)",
      dialog.yolo_scope.itemText(unannotated_index))

dialog.setYoloModelInfo("detect", {0: "person"})
emitted = []
dialog.runYolo.connect(emitted.append)
dialog.yolo_performance.combo.setCurrentIndex(
    dialog.yolo_performance.combo.findData("low_spec")
)
dialog._emitRunYolo()
check("YOLO run payload carries low_spec",
      emitted and emitted[0].get("low_spec") is True, emitted)
dialog.close()

dialog2 = AutoAnnotateDialog(project_id=project_id)
app.processEvents()
check("YOLO performance choice is remembered",
      dialog2.yolo_performance.isLowSpec())
dialog2.close()
QSettings().setValue("auto_annotate/yolo_performance", "standard")

# Weak hardware locks the YOLO preset; resume restores the saved settings.
yolo_perf.is_low_spec = lambda profile=None: True
yolo_perf.detect_hardware_profile = lambda: HardwareProfile(
    False, False, None, 16.0, 8,
)
dialog3 = AutoAnnotateDialog(project_id=project_id)
app.processEvents()
check("weak machine locks YOLO performance",
      not dialog3.yolo_performance.combo.isEnabled()
      and dialog3.yolo_performance.isLowSpec())
dialog3.setYoloRunning(True)
dialog3.setYoloRunning(False)
check("locked performance stays disabled after a run",
      not dialog3.yolo_performance.combo.isEnabled())
resume_payloads = []
dialog3.runYolo.connect(resume_payloads.append)
dialog3._startYoloResume({
    "model_path": str(run_model), "labels": ["person"],
    "conf": 0.3, "iou": 0.4, "low_spec": True,
})
check("resume restores the saved run settings",
      resume_payloads
      and resume_payloads[0].get("resume") is True
      and resume_payloads[0].get("scope") == "unannotated"
      and resume_payloads[0].get("low_spec") is True
      and resume_payloads[0].get("model_path") == str(run_model)
      and resume_payloads[0].get("labels") == ["person"],
      resume_payloads)
dialog3.close()

yolo_tab_mod.list_yolo_models = real_list_yolo
yolo_tab_mod.yolo_model_path = real_yolo_model_path
yolo_perf.is_low_spec = real_perf_is_low
yolo_perf.detect_hardware_profile = real_perf_profile

print()
if failures:
    print(f"FINAL_YOLO_FAILED: {failures}")
    sys.exit(1)
print("FINAL_YOLO_OK")
