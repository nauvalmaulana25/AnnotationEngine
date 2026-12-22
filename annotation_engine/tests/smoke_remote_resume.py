"""Headless smoke test for remote resume, cancellation and fatal errors."""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

TMP = Path(tempfile.mkdtemp(prefix="ae_remote_resume_"))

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


import annotation_engine.services.device as dev
import annotation_engine.services.remote_inference as ri
import annotation_engine.ui.main_window as mw
import annotation_engine.ui.main_window_mixins.auto_annotate as mw_auto
from annotation_engine.ui.dialogs.auto_annotate.dialog import AutoAnnotateDialog

mw.MainWindow.showWelcomeDialog = lambda self: None
mw.MainWindow._prewarmAutoAnnotate = lambda self: None

messages = []


def _warn(parent, title, text, *a, **k):
    messages.append(("warning", text))
    return QMessageBox.Ok


def _critical(parent, title, text, *a, **k):
    messages.append(("critical", text))
    return QMessageBox.Ok


mw.QMessageBox.warning = staticmethod(_warn)
mw.QMessageBox.critical = staticmethod(_critical)
mw.QMessageBox.information = staticmethod(
    lambda parent, title, text, *a, **k: QMessageBox.Ok
)

# ------------------------------------------------- dialog resume restores remote
QSettings().clear()
QSettings().setValue(ri.REMOTE_URL_SETTING_KEY, "https://new-tunnel.example.com/")
encryption = encryption_module.EncryptionManager()
QSettings().setValue(
    ri.REMOTE_TOKEN_SETTING_KEY, encryption.encrypt("new-token")
)
dialog = AutoAnnotateDialog(None, None, labels=["cat"])
local_index = dialog.device_combo.findData(dev.DEVICE_AUTO)
dialog.device_combo.setCurrentIndex(local_index)
emitted = []
dialog.runGroundingDINO.connect(emitted.append)
dialog._startGroundingDinoResume({
    "prompts": ["cat"], "threshold": 0.3, "low_spec": True,
    "device": "remote", "scope_kind": "all",
}, low_spec=True)
check("resuming a remote run selects the remote device",
      dialog.selectedDevice() == "remote",
      dialog.selectedDevice())
check("resume emits remote device with fresh URL/token and low_spec false",
      emitted
      and emitted[0].get("device") == "remote"
      and emitted[0].get("remote_url") == "https://new-tunnel.example.com/"
      and emitted[0].get("remote_token") == "new-token"
      and emitted[0].get("low_spec") is False
      and emitted[0].get("resume") is True,
      emitted)
check("resume opens the remote panel",
      not dialog.remote_panel.isHidden()
      and not dialog.gdino_performance.isEnabled())
dialog.done(0)

# ------------------------------------------------------- project/window helper
window = mw.MainWindow()
window._syncGridAnnotations = lambda: None
_orig_is_low = mw_auto.is_low_spec
mw_auto.is_low_spec = lambda: True  # simulate a weak laptop
_orig_remote_dino_factory = window.localGroundingDinoService
_orig_remote_yoloe_factory = window.yoloeService
_orig_run_job = window._runBackgroundJob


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


def new_project(tag):
    pid = dbm.create_project(tag, TMP / "projects")
    base = Path(dbm.get_project(pid)["base_path"])
    (base / "images").mkdir(parents=True, exist_ok=True)
    ids = []
    for name in ("a.png", "b.png"):
        path = base / "images" / name
        pixmap = QPixmap(200, 150)
        pixmap.fill(QColor("white"))
        pixmap.save(str(path))
        ids.append(dbm.add_image(pid, name, f"images/{name}", 200, 150))
    window.current_project_id = pid
    return pid, ids


class FakeRemoteDino:
    device = "remote"
    device_description = "Remote GPU (Colab / API)"

    def __init__(self):
        self.calls = []
        self.fail_on = {}
        self.interrupt_on = set()
        self.unloaded = False

    def detect(self, image_path, prompts, threshold=0.3,
               progress_callback=None, *, encoded=None):
        raise AssertionError("remote Grounding DINO should use detect_batch")

    def detect_batch(self, items, prompts, threshold=0.3,
                     progress_callback=None):
        results = {}
        for item in items:
            name = Path(item.get("image_path")).name
            self.calls.append(name)
            if name in self.interrupt_on:
                raise InterruptedError()
            if name in self.fail_on:
                failure = self.fail_on[name]
                if isinstance(failure, ri.RemoteInferenceError):
                    raise failure
                results[item["request_id"]] = {
                    "status": "error",
                    "request_id": item["request_id"],
                    "error": {
                        "code": "inference_failed",
                        "message": str(failure),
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
            }
        if progress_callback:
            progress_callback(100, "batch done")
        return results

    def unload(self):
        self.unloaded = True


# ------------------------------------ resume after URL change processes remainder
pid, ids = new_project("RESUME")
window.loadImage(ids[1])  # open image = b
dbm.upsert_engine_done(pid, "grounding_dino", ids[0])
run_id = dbm.create_engine_run(pid, "grounding_dino", {
    "prompts": ["cat"], "threshold": 0.3, "low_spec": True,
    "device": "remote", "scope_kind": "all",
}, ids)
QSettings().setValue(
    ri.REMOTE_URL_SETTING_KEY, "https://changed-tunnel.example.com/"
)
QSettings().setValue(
    ri.REMOTE_TOKEN_SETTING_KEY, encryption.encrypt("changed-token")
)
fake = FakeRemoteDino()
factory_configs = []


def fake_factory(device=None, low_spec=False, remote_config=None):
    factory_configs.append((device, low_spec, remote_config))
    return fake


window.localGroundingDinoService = fake_factory
messages.clear()
window.runGroundingDINO({
    "prompts": ["cat"], "threshold": 0.3, "scope": "unannotated",
    "device": "remote", "low_spec": True, "resume": True,
    "remote_url": "https://changed-tunnel.example.com/",
    "remote_token": "changed-token",
})
check("remote resume uses the new URL/token from the current session",
      len(factory_configs) == 1
      and factory_configs[0][0] == "remote"
      and factory_configs[0][1] is False
      and factory_configs[0][2].url == "https://changed-tunnel.example.com/"
      and factory_configs[0][2].token == "changed-token",
      factory_configs)
check("resume processes only the remaining image",
      fake.calls == ["b.png"], fake.calls)
check("resume completes the run",
      dbm.engine_done_ids(pid, "grounding_dino") == set(ids)
      and dbm.get_resumable_engine_run(pid, "grounding_dino") is None,
      (dbm.engine_done_ids(pid, "grounding_dino"),
       dbm.get_resumable_engine_run(pid, "grounding_dino")))
check("remote resume unloads the remote client",
      fake.unloaded)
_row = dbm.get_database().fetch_one(
    "SELECT config FROM engine_runs WHERE id = ?", (run_id,)
)
check("resume does not write URL/token into engine_runs",
      "changed-tunnel" not in (_row["config"] or "")
      and "changed-token" not in (_row["config"] or "")
      and '"device": "remote"' in (_row["config"] or ""),
      _row["config"] if _row else None)

# ------------------------------------ resume with no URL fails before processing
pid, ids = new_project("NONURL")
window.loadImage(ids[1])
dbm.upsert_engine_done(pid, "grounding_dino", ids[0])
run_id = dbm.create_engine_run(pid, "grounding_dino", {
    "prompts": ["cat"], "threshold": 0.3, "low_spec": False,
    "device": "remote", "scope_kind": "all",
}, ids)
QSettings().remove(ri.REMOTE_URL_SETTING_KEY)
QSettings().remove(ri.REMOTE_TOKEN_SETTING_KEY)
fake = FakeRemoteDino()
factory_configs.clear()
window.localGroundingDinoService = fake_factory
messages.clear()
window.runGroundingDINO({
    "prompts": ["cat"], "threshold": 0.3, "scope": "unannotated",
    "device": "remote", "low_spec": False, "resume": True,
    "remote_url": "", "remote_token": "",
})
check("resume without a URL stops before the worker",
      not fake.calls and not factory_configs
      and any("URL is empty" in text for _k, text in messages),
      (fake.calls, factory_configs, messages))
check("run remains resumable after missing-URL rejection",
      dbm.get_resumable_engine_run(pid, "grounding_dino") is not None
      and dbm.engine_done_ids(pid, "grounding_dino") == {ids[0]},
      (dbm.get_resumable_engine_run(pid, "grounding_dino"),
       dbm.engine_done_ids(pid, "grounding_dino")))

# ------------------------------------ cancellation discards an unfinished chunk
pid, ids = new_project("CANCEL")
window.loadImage(ids[1])  # open = b
fake = FakeRemoteDino()
fake.interrupt_on.add("b.png")
window.localGroundingDinoService = fake_factory
messages.clear()
window.runGroundingDINO({
    "prompts": ["cat"], "threshold": 0.3, "scope": "all",
    "device": "remote", "low_spec": False,
    "remote_url": "https://worker.example.com", "remote_token": "t",
})
check("cancellation discards the unfinished batch items",
      fake.calls == ["a.png", "b.png"]
      and dbm.engine_done_ids(pid, "grounding_dino") == set()
      and not dbm.get_annotation(ids[0])
      and not dbm.get_annotation(ids[1]),
      (fake.calls, dbm.engine_done_ids(pid, "grounding_dino")))
check("cancellation leaves the run resumable and unloads the client",
      dbm.get_resumable_engine_run(pid, "grounding_dino") is not None
      and fake.unloaded)
check("cancellation reports progress saved",
      "interrupted" in (window.status_bar.currentMessage() or "").lower(),
      window.status_bar.currentMessage())

# Finish the interrupted run.
fake = FakeRemoteDino()
fake.calls = []
window.localGroundingDinoService = fake_factory
window.runGroundingDINO({
    "prompts": ["cat"], "threshold": 0.3, "scope": "unannotated",
    "device": "remote", "low_spec": False, "resume": True,
    "remote_url": "https://worker.example.com", "remote_token": "t",
})
check("cancelled run resumes and finishes the remaining images",
      fake.calls == ["a.png", "b.png"]
      and dbm.engine_done_ids(pid, "grounding_dino") == set(ids)
      and dbm.get_resumable_engine_run(pid, "grounding_dino") is None,
      (fake.calls, dbm.engine_done_ids(pid, "grounding_dino")))

# ------------------------------------ per-image error continues the batch
pid, ids = new_project("PERIMAGE")
window.loadImage(ids[1])  # open = b
fake = FakeRemoteDino()
fake.fail_on["a.png"] = RuntimeError("server 500 on one image")
window.localGroundingDinoService = fake_factory
messages.clear()
window.runGroundingDINO({
    "prompts": ["cat"], "threshold": 0.3, "scope": "all",
    "device": "remote", "low_spec": False,
    "remote_url": "https://worker.example.com", "remote_token": "t",
})
check("one image error does not stop the remote batch",
      fake.calls == ["a.png", "b.png"]
      and not dbm.get_annotation(ids[0])
      and len(dbm.get_annotation(ids[1])["data"]["shapes"]) == 1
      and dbm.engine_done_ids(pid, "grounding_dino") == {ids[1]},
      (fake.calls, dbm.engine_done_ids(pid, "grounding_dino")))
check("per-image failure is reported without a fatal dialog",
      not any(kind == "critical" for kind, _t in messages)
      and "1 image(s) failed" in (window.status_bar.currentMessage() or ""),
      (messages, window.status_bar.currentMessage()))

# ------------------------------------ auth error aborts the whole batch
pid, ids = new_project("AUTH")
window.loadImage(ids[1])
fake = FakeRemoteDino()
fake.fail_on["a.png"] = ri.RemoteAuthError("bad token", status_code=401)
window.localGroundingDinoService = fake_factory
messages.clear()
window.runGroundingDINO({
    "prompts": ["cat"], "threshold": 0.3, "scope": "all",
    "device": "remote", "low_spec": False,
    "remote_url": "https://worker.example.com", "remote_token": "bad",
})
check("remote auth error aborts before processing more images",
      fake.calls == ["a.png"]
      and not dbm.get_annotation(ids[0])
      and not dbm.get_annotation(ids[1])
      and not dbm.engine_done_ids(pid, "grounding_dino"),
      (fake.calls, dbm.engine_done_ids(pid, "grounding_dino")))
check("auth failure shows a fatal dialog and unloads the client",
      fake.unloaded
      and any(kind == "critical" and "bad token" in text
              for kind, text in messages),
      messages)
check("auth failure leaves the run resumable",
      dbm.get_resumable_engine_run(pid, "grounding_dino") is not None)

# ------------------------------------ YOLO-E auth error aborts its batch
pid, ids = new_project("YOLOAUTH")


class FakeRemoteYoloe:
    device_description = "Remote GPU (Colab / API)"

    def __init__(self):
        self.calls = []
        self.unloaded = False

    def prepare(self, prompts, report=None):
        return {"prompts": list(prompts)}

    def predict_batch(self, items, labels=None, conf=0.25, iou=0.45,
                      output="polygon", progress_callback=None):
        for item in items[:1]:
            self.calls.append(item.get("request_id"))
            raise ri.RemoteAuthError("bad token", status_code=401)
        return {}

    def unload(self):
        self.unloaded = True


fake_yoloe = FakeRemoteYoloe()


def fake_yoloe_factory(model_path, device=None, remote_config=None):
    return fake_yoloe


window.yoloeService = fake_yoloe_factory
messages.clear()
window.runYoloe({
    "model_path": "/tmp/yoloe.pt", "mode": "text", "prompts": ["cat"],
    "device": "remote", "scope": "all",
    "remote_url": "https://worker.example.com", "remote_token": "bad",
})
check("YOLO-E auth error aborts the batch on the first image",
      fake_yoloe.calls == [str(ids[0])] and fake_yoloe.unloaded,
      (fake_yoloe.calls, fake_yoloe.unloaded, ids))
check("YOLO-E auth failure surfaces as a fatal dialog",
      any(kind == "critical" and "bad token" in text
          for kind, text in messages),
      messages)

window.localGroundingDinoService = _orig_remote_dino_factory
window.yoloeService = _orig_remote_yoloe_factory
window._runBackgroundJob = _orig_run_job
mw_auto.is_low_spec = _orig_is_low
window.annotations_dirty = False
window.close()

print()
if failures:
    print(f"FINAL_REMOTE_RESUME_FAILED: {failures}")
    sys.exit(1)
print("FINAL_REMOTE_RESUME_OK")
