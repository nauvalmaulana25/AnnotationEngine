"""Headless smoke test for remote controller integration (Batch 6)."""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

TMP = Path(tempfile.mkdtemp(prefix="ae_remote_ctl_"))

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
from PySide6.QtWidgets import QApplication

app = QApplication([])
failures = []


def check(name, cond, extra=""):
    if cond:
        print(f"PASS {name}")
    else:
        print(f"FAIL {name} {extra}")
        failures.append(name)


def expect_raises(name, exc_type, fn):
    try:
        fn()
    except exc_type:
        check(name, True)
    except Exception as exc:
        check(name, False, repr(exc))
    else:
        check(name, False, f"expected {exc_type.__name__}")


import annotation_engine.services.remote_inference as ri
import annotation_engine.ui.main_window as mw
import annotation_engine.ui.main_window_mixins.auto_annotate as mw_auto

mw.MainWindow.showWelcomeDialog = lambda self: None
mw.MainWindow._prewarmAutoAnnotate = lambda self: None

_messages = []


def _record(kind):
    def handler(parent, title, text, *a, **k):
        _messages.append((kind, text))
        return 0
    return handler


mw.QMessageBox.warning = staticmethod(_record("warning"))
mw.QMessageBox.critical = staticmethod(_record("critical"))
mw.QMessageBox.information = staticmethod(_record("info"))

pid = dbm.create_project("REMOTE", TMP / "projects")
base = Path(dbm.get_project(pid)["base_path"])
(base / "images").mkdir(parents=True, exist_ok=True)
image_ids = []
for name in ("a.png", "b.png"):
    path = base / "images" / name
    pixmap = QPixmap(320, 240)
    pixmap.fill(QColor("white"))
    pixmap.save(str(path))
    image_ids.append(dbm.add_image(pid, name, f"images/{name}", 320, 240))

shape_rect = {
    "label": "cat", "points": [[10, 10], [80, 80]],
    "shape_type": "rectangle", "flags": {}, "group_id": None,
    "description": "", "mask": None,
}
dbm.save_annotation(image_ids[0], {"shapes": [shape_rect]})
dbm.save_annotation(image_ids[1], {"shapes": []})

window = mw.MainWindow()
window.current_project_id = pid
window.loadImage(image_ids[0])
app.processEvents()
window._syncGridAnnotations = lambda: None

# ------------------------------------------------- encrypted remote settings
token = "very-secret-token"
QSettings().setValue(ri.REMOTE_URL_SETTING_KEY, "https://worker.example.com/")
QSettings().setValue(ri.REMOTE_TOKEN_SETTING_KEY, window.encryption.encrypt(token))
raw_token = QSettings().value(ri.REMOTE_TOKEN_SETTING_KEY, "")
check("remote token is stored encrypted, not plaintext",
      raw_token and raw_token != token and token not in str(raw_token),
      raw_token)
remote_cfg = window._remoteInferenceConfig()
check("remote config loads URL and decrypts token",
      remote_cfg.url == "https://worker.example.com/" and remote_cfg.token == token,
      (remote_cfg.url, bool(remote_cfg.token)))
check("remote config repr hides the token",
      token not in repr(remote_cfg))

missing_cfg = window._requireRemoteConfig({"remote_url": "", "remote_token": ""})
check("empty remote URL is rejected before a job",
      missing_cfg is None
      and any("URL is empty" in text for _, text in _messages),
      _messages)

# ------------------------------------------------------------- service factories
svc = window.localGroundingDinoService("remote", low_spec=False)
check("Grounding DINO factory returns remote adapter",
      isinstance(svc, ri.RemoteGroundingDINOService))
svc.unload()
svc = window.mobileSamService("remote")
check("MobileSAM factory returns remote adapter",
      isinstance(svc, ri.RemoteMobileSAMService))
svc.unload()
svc = window.yoloeService("/tmp/model.pt", "remote")
check("YOLO-E factory returns remote adapter with model path",
      isinstance(svc, ri.RemoteYOLOEService)
      and svc.model_path == "/tmp/model.pt")
svc.unload()
expect_raises("custom YOLO factory refuses remote", ri.RemoteConfigError,
              lambda: window.yoloService("/tmp/model.pt", "remote"))
expect_raises("DINOv2 factory refuses remote", ri.RemoteConfigError,
              lambda: window.dinov2Service("remote"))

# ------------------------------------------------- run_now worker helper
_orig_run_job = window._runBackgroundJob


def run_now(job_type, worker, on_done, on_error, *, title):
    try:
        result = worker(progress_callback=lambda percent, message: None)
    except Exception as exc:
        on_error(str(exc))
        return "test-job"
    on_done(result)
    return "test-job"


# ------------------------------------------ Grounding DINO remote + low-spec
class FakeRemoteDino:
    device = "remote"
    device_description = "Remote GPU (Colab / API)"
    def __init__(self):
        self.paths = []
        self.unloaded = False
    def detect(self, image_path, prompts, threshold=0.3, progress_callback=None):
        self.paths.append(str(image_path))
        return [{"label": "cat", "score": 0.9, "box": [1, 2, 20, 30]}]
    def unload(self):
        self.unloaded = True


fake_dino = FakeRemoteDino()
dino_factory_calls = []


def fake_dino_factory(device=None, low_spec=False, remote_config=None):
    dino_factory_calls.append((device, low_spec, remote_config))
    return fake_dino


orig_factory = window.localGroundingDinoService
window.localGroundingDinoService = fake_dino_factory
window._runBackgroundJob = run_now
_orig_is_low = mw_auto.is_low_spec
mw_auto.is_low_spec = lambda: True
_orig_threads = mw_auto.inference_threads
_orig_memory = mw_auto.maybe_collect_memory
_orig_idle = mw_auto.gui_idle_thread_count
_thread_calls = []
_memory_calls = []
_idle_calls = []
mw_auto.inference_threads = lambda low_spec: (
    _thread_calls.append(low_spec) or _orig_threads(low_spec)
)
mw_auto.maybe_collect_memory = lambda: _memory_calls.append(1)
mw_auto.gui_idle_thread_count = lambda: _idle_calls.append(1) or 1
_orig_create = mw_auto.create_engine_run
captured_configs = []


def capture_create(project_id, engine, cfg, order):
    captured_configs.append((engine, dict(cfg)))
    return _orig_create(project_id, engine, cfg, order)


mw_auto.create_engine_run = capture_create

window.runGroundingDINO({
    "prompts": ["cat"], "device": "remote", "low_spec": False,
    "scope": "all",
})

mw_auto.is_low_spec = _orig_is_low
mw_auto.inference_threads = _orig_threads
mw_auto.maybe_collect_memory = _orig_memory
mw_auto.gui_idle_thread_count = _orig_idle
mw_auto.create_engine_run = _orig_create
window.localGroundingDinoService = orig_factory
window._runBackgroundJob = _orig_run_job

check("remote Grounding DINO bypasses low-spec CPU forcing",
      len(dino_factory_calls) == 1
      and dino_factory_calls[0][0] == "remote"
      and dino_factory_calls[0][1] is False,
      dino_factory_calls)
check("remote Grounding DINO receives decrypted config",
      dino_factory_calls
      and dino_factory_calls[0][2] is not None
      and dino_factory_calls[0][2].token == token)
check("remote Grounding DINO skips local thread/memory helpers",
      not _thread_calls and not _memory_calls and not _idle_calls,
      (_thread_calls, _memory_calls, _idle_calls))
check("remote Grounding DINO processes images",
      len(fake_dino.paths) == 2, fake_dino.paths)
check("remote Grounding DINO unloads client after run",
      fake_dino.unloaded)
check("engine run stores remote device without URL or token",
      captured_configs
      and captured_configs[0][1].get("device") == "remote"
      and "remote_url" not in captured_configs[0][1]
      and "remote_token" not in captured_configs[0][1]
      and token not in str(captured_configs[0][1])
      and "worker.example.com" not in str(captured_configs[0][1]),
      captured_configs)

# Invalid URL must stop Grounding DINO before any run/worker is created.
QSettings().setValue(ri.REMOTE_URL_SETTING_KEY, "")
_messages.clear()
captured_configs.clear()
fake_dino.paths.clear()
fake_dino.unloaded = False
window.localGroundingDinoService = fake_dino_factory
window._runBackgroundJob = run_now
window.runGroundingDINO({
    "prompts": ["cat"], "device": "remote", "low_spec": False,
    "scope": "all",
})
window.localGroundingDinoService = orig_factory
window._runBackgroundJob = _orig_run_job
check("invalid remote URL blocks the Grounding DINO job",
      not captured_configs and not fake_dino.paths and not fake_dino.unloaded
      and any("URL is empty" in text for _, text in _messages),
      (captured_configs, fake_dino.paths, _messages))
QSettings().setValue(ri.REMOTE_URL_SETTING_KEY, "https://worker.example.com/")

# ------------------------------------------------------ MobileSAM remote
class FakeRemoteSam:
    device_description = "Remote GPU (Colab / API)"
    last_skipped_labels = []
    def __init__(self):
        self.calls = []
        self.unloaded = False
    def segment_labeled(self, image_path, boxes, labels, report=None,
                        min_score=0.0):
        self.calls.append((image_path, boxes, labels, min_score))
        return [(0, "cat", [[11, 11], [70, 11], [70, 70], [11, 70]])]
    def unload(self):
        self.unloaded = True


fake_sam = FakeRemoteSam()
sam_factory_calls = []


def fake_sam_factory(device=None, remote_config=None):
    sam_factory_calls.append((device, remote_config))
    return fake_sam


orig_sam_factory = window.mobileSamService
window.mobileSamService = fake_sam_factory
window._runBackgroundJob = run_now
window.runMobileSam({
    "source": "existing", "labels": ["cat"], "device": "remote",
    "low_spec": False, "remove_boxes": False,
})
window.mobileSamService = orig_sam_factory
window._runBackgroundJob = _orig_run_job
check("remote MobileSAM receives config and unloads after run",
      len(sam_factory_calls) == 1
      and sam_factory_calls[0][1] is not None
      and sam_factory_calls[0][1].token == token
      and fake_sam.unloaded
      and len(fake_sam.calls) == 1,
      (sam_factory_calls, fake_sam.unloaded, fake_sam.calls))

# ------------------------------------------------------ YOLO-E remote
class FakeRemoteYoloe:
    device_description = "Remote GPU (Colab / API)"
    def __init__(self):
        self.prepared = []
        self.predicted = []
        self.unloaded = False
    def prepare(self, prompts, report=None):
        self.prepared.append(list(prompts))
        return {"prompts": list(prompts)}
    def predict(self, image_path, labels, conf, iou, output, report=None):
        self.predicted.append((image_path, conf, iou, output))
        return []
    def unload(self):
        self.unloaded = True


fake_yoloe = FakeRemoteYoloe()
yoloe_factory_calls = []


def fake_yoloe_factory(model_path, device=None, remote_config=None):
    yoloe_factory_calls.append((model_path, device, remote_config))
    return fake_yoloe


orig_yoloe_factory = window.yoloeService
window.yoloeService = fake_yoloe_factory
window._runBackgroundJob = run_now
window.runYoloe({
    "model_path": "/tmp/yoloe.pt", "mode": "text",
    "prompts": ["cat"], "device": "remote", "scope": "all",
})
window.runYoloe({
    "model_path": "/tmp/yoloe.pt", "mode": "visual",
    "reference_image_ids": [image_ids[0]], "device": "remote",
    "scope": "all",
})
window.yoloeService = orig_yoloe_factory
window._runBackgroundJob = _orig_run_job
check("remote YOLO-E text uses remote factory and unloads",
      len(yoloe_factory_calls) == 1
      and yoloe_factory_calls[0][2] is not None
      and fake_yoloe.prepared == [["cat"]]
      and fake_yoloe.unloaded
      and len(fake_yoloe.predicted) == 2,
      (yoloe_factory_calls, fake_yoloe.prepared, fake_yoloe.unloaded))
check("remote YOLO-E visual mode is rejected before a job",
      any("text prompts only" in text for _, text in _messages),
      _messages)

# ------------------------------------------------------ Prompt OBB remote
remote_obb_calls = []


class FakeRemoteObb:
    def __init__(self, config):
        self.config = config
        self.unloaded = False
        self.device_description = "Remote GPU (Colab / API)"
        remote_obb_calls.append(("init", config))
    def run(self, image_path, prompts, threshold=0.3, min_mask_score=0.0,
            fallback_box=True, progress_callback=None):
        remote_obb_calls.append((
            "run", str(image_path), list(prompts), threshold,
            min_mask_score, fallback_box,
        ))
        return {
            "shapes": [{
                "label": "cat",
                "points": [[10.0, 10.0], [50.0, 10.0], [50.0, 50.0], [10.0, 50.0]],
                "group_id": None, "description": "",
                "shape_type": "oriented_rectangle", "flags": {}, "mask": None,
            }],
            "fallback_count": 1,
            "dropped_count": 0,
        }
    def unload(self):
        self.unloaded = True


orig_remote_obb = mw_auto.RemotePromptObbService
mw_auto.RemotePromptObbService = FakeRemoteObb
orig_dino_factory2 = window.localGroundingDinoService
orig_sam_factory2 = window.mobileSamService


def _should_not_call(*a, **k):
    raise AssertionError("local service must not be created in remote mode")


window.localGroundingDinoService = _should_not_call
window.mobileSamService = _should_not_call
window._runBackgroundJob = run_now
window.runPromptObb({
    "prompts": ["cat"], "threshold": 0.4, "min_mask_score": 0.2,
    "fallback_box": True, "device": "remote", "scope": "all",
    "image_ids": [image_ids[0]],
})
window.localGroundingDinoService = orig_dino_factory2
window.mobileSamService = orig_sam_factory2
window._runBackgroundJob = _orig_run_job
mw_auto.RemotePromptObbService = orig_remote_obb
check("remote Prompt OBB uses combined adapter once per image",
      [entry[0] for entry in remote_obb_calls]
      == ["init", "run", "run"]
      and remote_obb_calls[1][3] == 0.4
      and remote_obb_calls[1][4] == 0.2
      and remote_obb_calls[1][5] is True,
      remote_obb_calls)

# ------------------------------------------------------ unsupported remote paths
_messages.clear()
calls_before = len(captured_configs)
window._runBackgroundJob = run_now
window.runYolo({
    "model_path": "/tmp/yolo.pt", "labels": ["cat"],
    "device": "remote", "scope": "all",
})
window.loadYoloModel({"model_path": "/tmp/yolo.pt", "device": "remote"})
window.runKeypoints({"device": "remote", "scope": "all"})
window._runBackgroundJob = _orig_run_job
check("unsupported remote engines warn and do not start jobs",
      any("custom YOLO" in text for _, text in _messages)
      and any("keypoints" in text for _, text in _messages)
      and not captured_configs[calls_before:],
      _messages)

window.annotations_dirty = False
window.close()

print()
if failures:
    print(f"FINAL_REMOTE_CONTROLLER_FAILED: {failures}")
    sys.exit(1)
print("FINAL_REMOTE_CONTROLLER_OK")
