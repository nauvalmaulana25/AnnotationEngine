"""Headless smoke test for Grounding DINO remote batch controller integration."""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

TMP = Path(tempfile.mkdtemp(prefix="ae_remote_batch_ctl_"))

import annotation_engine.config as config
config.DATABASE_PATH = TMP / "test.db"
config.PROJECTS_DIR = TMP / "projects"
config.MODELS_DIR = TMP / "models"
import annotation_engine.utils.encryption as encryption_module
encryption_module.APP_DATA_DIR = TMP
import annotation_engine.core.database as dbm
dbm.DATABASE_PATH = config.DATABASE_PATH

from PySide6.QtCore import QSettings
QSettings.setDefaultFormat(QSettings.IniFormat)
QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(TMP))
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


import annotation_engine.services.remote_inference as ri
import annotation_engine.ui.main_window as mw
import annotation_engine.ui.main_window_mixins.auto_annotate as mw_auto

mw.MainWindow.showWelcomeDialog = lambda self: None
mw.MainWindow._prewarmAutoAnnotate = lambda self: None

messages = []


def _record(kind):
    def handler(parent, title, text, *a, **k):
        messages.append((kind, text))
        return QMessageBox.Ok
    return handler


mw.QMessageBox.warning = staticmethod(_record("warning"))
mw.QMessageBox.critical = staticmethod(_record("critical"))
mw.QMessageBox.information = staticmethod(_record("info"))

window = mw.MainWindow()
window._syncGridAnnotations = lambda: None
_orig_run_job = window._runBackgroundJob
_orig_factory = window.localGroundingDinoService


def run_now(job_type, worker, on_done, on_error, *, title):
    try:
        result = worker(progress_callback=lambda percent, message: None)
    except InterruptedError:
        on_error("Job cancelled")
        return "test-job"
    except Exception as exc:
        on_error(str(exc))
        return "test-job"
    on_done(result)
    return "test-job"


window._runBackgroundJob = run_now


def new_project(tag, count=5):
    pid = dbm.create_project(tag, TMP / "projects")
    base = Path(dbm.get_project(pid)["base_path"])
    (base / "images").mkdir(parents=True, exist_ok=True)
    ids = []
    names = []
    for index in range(count):
        name = f"img{index}.png"
        path = base / "images" / name
        pixmap = QPixmap(64, 48)
        pixmap.fill(QColor("white"))
        pixmap.save(str(path))
        ids.append(dbm.add_image(pid, name, f"images/{name}", 64, 48))
        names.append(name)
    window.current_project_id = pid
    window.loadImage(ids[-1])
    return pid, ids, names


class FakeBatchDino:
    device = "remote"
    device_description = "Remote GPU (Colab / API)"

    def __init__(self):
        self.batch_sizes = []
        self.request_ids = []
        self.behavior = {}  # image_path basename -> "error"/"auth"
        self.unloaded = False

    def detect(self, *a, **k):
        raise AssertionError("remote Grounding DINO should use detect_batch")

    def detect_batch(self, items, prompts, threshold=0.3,
                     progress_callback=None):
        self.batch_sizes.append(len(items))
        results = {}
        for item in items:
            name = Path(item.get("image_path")).name
            self.request_ids.append(item["request_id"])
            mode = self.behavior.get(name)
            if mode == "auth":
                raise ri.RemoteAuthError("invalid token", status_code=401)
            if mode == "error":
                results[item["request_id"]] = {
                    "status": "error",
                    "request_id": item["request_id"],
                    "error": {
                        "code": "inference_failed",
                        "message": "item failed",
                    },
                }
                continue
            results[item["request_id"]] = {
                "status": "ok",
                "request_id": item["request_id"],
                "detections": [{
                    "label": "cat", "score": 0.9,
                    "box": [1, 2, 20, 30],
                }],
                "image_size": [64, 48],
                "inference_ms": 10.0,
                "timing": {
                    "encode_ms": 1.0, "http_ms": 12.0,
                    "server_inference_ms": 10.0, "transfer_ms": 2.0,
                    "rescale_ms": 0.5, "total_ms": 13.5,
                },
            }
        if progress_callback:
            progress_callback(100, "batch done")
        return results

    def unload(self):
        self.unloaded = True


window._runBackgroundJob = run_now
QSettings().setValue(ri.REMOTE_URL_SETTING_KEY, "https://worker.example.com")
QSettings().setValue(ri.REMOTE_TOKEN_SETTING_KEY, "")
fake = FakeBatchDino()
window.localGroundingDinoService = (
    lambda device=None, low_spec=False, remote_config=None: fake
)

# ------------------------------------------------- chunking 5 images -> 4 + 1
pid, ids, names = new_project("BATCH_CTL", count=5)
messages.clear()
window.runGroundingDINO({
    "prompts": ["cat"], "threshold": 0.3, "scope": "all",
    "device": "remote", "low_spec": False,
})
check("remote Grounding DINO chunks tasks into batches of at most 4",
      fake.batch_sizes == [4, 1], fake.batch_sizes)
check("batch request ids are the image ids in order",
      fake.request_ids == [str(i) for i in ids], fake.request_ids)
check("all images are annotated and marked done",
      dbm.engine_done_ids(pid, "grounding_dino") == set(ids)
      and all(len(dbm.get_annotation(i)["data"]["shapes"]) == 1 for i in ids),
      dbm.engine_done_ids(pid, "grounding_dino"))
check("remote batch timing aggregates per-item timings",
      "remote 5/5 ok" in (window.status_bar.currentMessage() or "")
      and "avg/img total" in (window.status_bar.currentMessage() or ""),
      window.status_bar.currentMessage())
check("remote batch client unloaded after job", fake.unloaded)

# ------------------------------------------------- per-item error isolation
pid, ids, names = new_project("BATCH_ERR", count=5)
fake = FakeBatchDino()
fake.behavior[names[1]] = "error"
window.localGroundingDinoService = (
    lambda device=None, low_spec=False, remote_config=None: fake
)
messages.clear()
window.runGroundingDINO({
    "prompts": ["cat"], "threshold": 0.3, "scope": "all",
    "device": "remote", "low_spec": False,
})
check("one batch item error does not stop other items",
      fake.batch_sizes == [4, 1]
      and not dbm.get_annotation(ids[1])
      and dbm.engine_done_ids(pid, "grounding_dino") == set(ids) - {ids[1]}
      and all(len(dbm.get_annotation(i)["data"]["shapes"]) == 1
              for i in ids if i != ids[1]),
      (fake.batch_sizes, dbm.engine_done_ids(pid, "grounding_dino")))
check("per-item batch failure reported without fatal dialog",
      "1 image(s) failed" in (window.status_bar.currentMessage() or "")
      and not any(kind == "critical" for kind, _t in messages),
      (window.status_bar.currentMessage(), messages))

# ------------------------------------------------- fatal auth error at chunk 2
pid, ids, names = new_project("BATCH_AUTH", count=5)
fake = FakeBatchDino()
fake.behavior[names[4]] = "auth"
window.localGroundingDinoService = (
    lambda device=None, low_spec=False, remote_config=None: fake
)
messages.clear()
window.runGroundingDINO({
    "prompts": ["cat"], "threshold": 0.3, "scope": "all",
    "device": "remote", "low_spec": False,
})
check("auth failure in a later chunk aborts the job",
      fake.batch_sizes == [4, 1]
      and dbm.engine_done_ids(pid, "grounding_dino") == set(ids[:4])
      and not dbm.get_annotation(ids[4]),
      (fake.batch_sizes, dbm.engine_done_ids(pid, "grounding_dino")))
check("first completed chunk remains written before auth abort",
      all(len(dbm.get_annotation(i)["data"]["shapes"]) == 1 for i in ids[:4]))
check("auth abort is resumable and shows a fatal dialog",
      dbm.get_resumable_engine_run(pid, "grounding_dino") is not None
      and any(kind == "critical" and "invalid token" in text
              for kind, text in messages),
      messages)

# Resume finishes the remaining image.
fake = FakeBatchDino()
window.localGroundingDinoService = (
    lambda device=None, low_spec=False, remote_config=None: fake
)
window.runGroundingDINO({
    "prompts": ["cat"], "threshold": 0.3, "scope": "unannotated",
    "device": "remote", "low_spec": False, "resume": True,
})
check("resume after batch auth failure processes only remaining image",
      fake.batch_sizes == [1]
      and fake.request_ids == [str(ids[4])]
      and dbm.engine_done_ids(pid, "grounding_dino") == set(ids)
      and dbm.get_resumable_engine_run(pid, "grounding_dino") is None,
      (fake.batch_sizes, fake.request_ids,
       dbm.engine_done_ids(pid, "grounding_dino")))

# ------------------------------------------------------- MobileSAM batch
rect_shape = {
    "label": "cat", "points": [[10, 10], [80, 80]],
    "shape_type": "rectangle", "flags": {}, "group_id": None,
    "description": "", "mask": None,
}
pid, ids, names = new_project("BATCH_SAM", count=5)
for image_id in ids:
    dbm.save_annotation(image_id, {"shapes": [dict(rect_shape)]})


class FakeBatchSam:
    device_description = "Remote GPU (Colab / API)"

    def __init__(self):
        self.batch_sizes = []
        self.error_rid = None
        self.unloaded = False

    def segment_labeled_batch(self, items, min_score=0.0,
                              progress_callback=None):
        self.batch_sizes.append(len(items))
        results = {}
        for item in items:
            if item["request_id"] == self.error_rid:
                results[item["request_id"]] = {
                    "status": "error",
                    "request_id": item["request_id"],
                    "error": {"code": "inference_failed",
                              "message": "sam item failed"},
                }
                continue
            results[item["request_id"]] = {
                "status": "ok",
                "request_id": item["request_id"],
                "entries": [(0, "cat",
                             [[11.0, 11.0], [70.0, 11.0],
                              [70.0, 70.0], [11.0, 70.0]])],
                "skipped": [],
                "skipped_labels": [],
                "image_size": [64, 48],
                "inference_ms": 8.0,
                "timing": {
                    "encode_ms": 1.0, "http_ms": 9.0,
                    "server_inference_ms": 8.0, "transfer_ms": 1.0,
                    "rescale_ms": 0.5, "total_ms": 10.5,
                },
            }
        return results

    def unload(self):
        self.unloaded = True


fake_sam_b = FakeBatchSam()
fake_sam_b.error_rid = str(ids[1])
window.mobileSamService = (
    lambda device=None, remote_config=None: fake_sam_b
)
messages.clear()
window.runMobileSam({
    "source": "all", "labels": ["cat"], "device": "remote",
    "low_spec": False, "remove_boxes": False,
})
window.mobileSamService = None  # restored below
check("remote MobileSAM chunks 5 images into batches of 4 and 1",
      fake_sam_b.batch_sizes == [4, 1], fake_sam_b.batch_sizes)
check("MobileSAM batch error only skips its own image",
      len(dbm.get_annotation(ids[0])["data"]["shapes"]) == 2
      and len(dbm.get_annotation(ids[1])["data"]["shapes"]) == 1
      and len(dbm.get_annotation(ids[2])["data"]["shapes"]) == 2,
      [(i, len(dbm.get_annotation(i)["data"]["shapes"])) for i in ids])
check("MobileSAM batch unloads client and reports timing",
      fake_sam_b.unloaded
      and "remote 4/5 ok" in (window.status_bar.currentMessage() or "")
      and "1 image(s) failed" in (window.status_bar.currentMessage() or ""),
      window.status_bar.currentMessage())

# ------------------------------------------------------- YOLO-E batch
pid, ids, names = new_project("BATCH_YOLOE", count=5)


class FakeBatchYoloe:
    device_description = "Remote GPU (Colab / API)"

    def __init__(self):
        self.batch_sizes = []
        self.error_rid = None
        self.prepared = []
        self.unloaded = False

    def prepare(self, prompts, report=None):
        self.prepared.append(list(prompts))
        return {"prompts": list(prompts)}

    def predict_batch(self, items, labels=None, conf=0.25, iou=0.45,
                      output="polygon", progress_callback=None):
        self.batch_sizes.append(len(items))
        results = {}
        for item in items:
            if item["request_id"] == self.error_rid:
                results[item["request_id"]] = {
                    "status": "error",
                    "request_id": item["request_id"],
                    "error": {"code": "inference_failed",
                              "message": "yoloe item failed"},
                }
                continue
            results[item["request_id"]] = {
                "status": "ok",
                "request_id": item["request_id"],
                "shapes": [{
                    "label": "cat",
                    "points": [[5.0, 5.0], [30.0, 5.0], [30.0, 30.0]],
                    "group_id": None, "description": "",
                    "shape_type": "polygon", "flags": {}, "mask": None,
                }],
                "image_size": [64, 48],
                "inference_ms": 7.0,
                "timing": {
                    "encode_ms": 1.0, "http_ms": 8.0,
                    "server_inference_ms": 7.0, "transfer_ms": 1.0,
                    "rescale_ms": 0.5, "total_ms": 9.5,
                },
            }
        return results

    def unload(self):
        self.unloaded = True


fake_yoloe_b = FakeBatchYoloe()
fake_yoloe_b.error_rid = str(ids[2])
window.yoloeService = (
    lambda model_path, device=None, remote_config=None: fake_yoloe_b
)
messages.clear()
window.runYoloe({
    "model_path": "/tmp/yoloe.pt", "mode": "text",
    "prompts": ["cat"], "device": "remote", "scope": "all",
})
window.yoloeService = None
check("remote YOLO-E chunks 5 images into batches of 4 and 1",
      fake_yoloe_b.batch_sizes == [4, 1], fake_yoloe_b.batch_sizes)
check("YOLO-E batch error only skips its own image",
      len(dbm.get_annotation(ids[0])["data"]["shapes"]) == 1
      and dbm.get_annotation(ids[2]) is None
      and len(dbm.get_annotation(ids[4])["data"]["shapes"]) == 1,
      [(i, bool(dbm.get_annotation(i))) for i in ids])
check("YOLO-E batch unloads client and reports timing",
      fake_yoloe_b.unloaded
      and "remote 4/5 ok" in (window.status_bar.currentMessage() or "")
      and "1 image(s) failed" in (window.status_bar.currentMessage() or ""),
      window.status_bar.currentMessage())

# ------------------------------------------------------- Prompt OBB batch
pid, ids, names = new_project("BATCH_OBB", count=5)
obb_batch_calls = []


class FakeBatchObb:
    def __init__(self, config):
        self.config = config
        self.device_description = "Remote GPU (Colab / API)"
        self.unloaded = False
        obb_batch_calls.append(("init", config))

    def run_batch(self, items, prompts, threshold=0.3, min_mask_score=0.0,
                  fallback_box=True, progress_callback=None):
        obb_batch_calls.append(("run_batch", len(items)))
        results = {}
        for item in items:
            if item["request_id"] == str(ids[3]):
                results[item["request_id"]] = {
                    "status": "error",
                    "request_id": item["request_id"],
                    "error": {"code": "inference_failed",
                              "message": "obb item failed"},
                }
                continue
            results[item["request_id"]] = {
                "status": "ok",
                "request_id": item["request_id"],
                "shapes": [{
                    "label": "cat",
                    "points": [[10.0, 10.0], [50.0, 10.0],
                               [50.0, 50.0], [10.0, 50.0]],
                    "group_id": None, "description": "",
                    "shape_type": "oriented_rectangle", "flags": {},
                    "mask": None,
                }],
                "fallback_count": 1,
                "dropped_count": 0,
                "image_size": [64, 48],
                "inference_ms": 12.0,
                "timing": {
                    "encode_ms": 1.0, "http_ms": 14.0,
                    "server_inference_ms": 12.0, "transfer_ms": 2.0,
                    "rescale_ms": 0.5, "total_ms": 15.5,
                },
            }
        return results

    def unload(self):
        self.unloaded = True


orig_remote_obb_b = mw_auto.RemotePromptObbService
mw_auto.RemotePromptObbService = FakeBatchObb
messages.clear()
window.runPromptObb({
    "prompts": ["cat"], "threshold": 0.3, "min_mask_score": 0.2,
    "fallback_box": True, "device": "remote", "scope": "all",
})
mw_auto.RemotePromptObbService = orig_remote_obb_b
check("remote Prompt OBB chunks 5 images into batches of 4 and 1",
      [entry[0] for entry in obb_batch_calls]
      == ["init", "run_batch", "run_batch"]
      and [entry[1] for entry in obb_batch_calls[1:]] == [4, 1],
      obb_batch_calls)
check("Prompt OBB batch error only skips its own image",
      len(dbm.get_annotation(ids[0])["data"]["shapes"]) == 1
      and dbm.get_annotation(ids[3]) is None
      and len(dbm.get_annotation(ids[4])["data"]["shapes"]) == 1,
      [(i, bool(dbm.get_annotation(i))) for i in ids])
check("Prompt OBB batch reports timing and fallback counts",
      "remote 4/5 ok" in (window.status_bar.currentMessage() or "")
      and "1 image(s) failed" in (window.status_bar.currentMessage() or ""),
      window.status_bar.currentMessage())

# ------------------------------------------------- performance settings
pid, ids, names = new_project("PERF_SETTINGS", count=5)
QSettings().setValue(ri.REMOTE_BATCH_SIZE_SETTING_KEY, 2)
QSettings().setValue(ri.REMOTE_PREFETCH_SETTING_KEY, 0)
QSettings().setValue(ri.REMOTE_MAX_IN_FLIGHT_SETTING_KEY, 2)
QSettings().setValue(ri.REMOTE_FAST_SIZE_SETTING_KEY, 640)
QSettings().setValue(ri.REMOTE_FP16_SETTING_KEY, "1")
perf_configs = []


class PerfDino(FakeBatchDino):
    pass


perf_fake = PerfDino()


def perf_factory(device=None, low_spec=False, remote_config=None):
    perf_configs.append(remote_config)
    return perf_fake


window.localGroundingDinoService = perf_factory
window.runGroundingDINO({
    "prompts": ["cat"], "threshold": 0.3, "scope": "all",
    "device": "remote", "low_spec": False,
})
check("controller applies batch_size and performance settings",
      perf_configs
      and perf_configs[0].batch_size == 2
      and perf_configs[0].prefetch == 0
      and perf_configs[0].max_in_flight == 2
      and perf_configs[0].max_image_side == 640
      and perf_configs[0].use_amp is True,
      perf_configs[0] if perf_configs else None)
check("controller chunks by configured batch_size (2 -> 2+2+1)",
      perf_fake.batch_sizes == [2, 2, 1],
      perf_fake.batch_sizes)
for key in (
    ri.REMOTE_BATCH_SIZE_SETTING_KEY, ri.REMOTE_PREFETCH_SETTING_KEY,
    ri.REMOTE_MAX_IN_FLIGHT_SETTING_KEY, ri.REMOTE_FAST_SIZE_SETTING_KEY,
    ri.REMOTE_FP16_SETTING_KEY,
):
    QSettings().remove(key)

window.localGroundingDinoService = _orig_factory
window._runBackgroundJob = _orig_run_job
window.annotations_dirty = False
window.close()

print()
if failures:
    print(f"FINAL_REMOTE_BATCH_CONTROLLER_FAILED: {failures}")
    sys.exit(1)
print("FINAL_REMOTE_BATCH_CONTROLLER_OK")
