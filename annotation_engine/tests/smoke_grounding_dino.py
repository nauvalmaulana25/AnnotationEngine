"""Headless smoke test for Grounding DINO (local + CPU thread safeguard + resume)."""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

TMP = Path(tempfile.mkdtemp(prefix="ae_gdino_"))

import annotation_engine.config as config
config.DATABASE_PATH = TMP / "test.db"
config.PROJECTS_DIR = TMP / "projects"
config.MODELS_DIR = TMP / "models"
import annotation_engine.core.database as dbm
dbm.DATABASE_PATH = config.DATABASE_PATH

from PySide6.QtCore import QEventLoop, QTimer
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

def wait(ms=300):
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()

# ------------------------------------------------------- CPU thread safeguard
from unittest.mock import patch
import torch

from annotation_engine.services import device as dev

for _cores, _expected in (
    (1, 1), (2, 1), (3, 2), (4, 2), (5, 2),
    (6, 3), (8, 4), (12, 6), (16, 8), (32, 8),
):
    with patch.object(dev, "_available_cpus", return_value=_cores):
        check(f"{_cores}-core CPU thread cap = {_expected}",
              dev.cpu_thread_limit() == _expected, dev.cpu_thread_limit())

# Affinity-aware count: a restricted process must not be overcounted.
with patch.object(dev.os, "sched_getaffinity",
                  side_effect=OSError("unsupported")):
    with patch.object(dev.os, "cpu_count", return_value=6):
        check("available cpus falls back to cpu_count",
              dev._available_cpus() == 6, dev._available_cpus())
with patch.object(dev.os, "sched_getaffinity", return_value=set(range(8))):
    with patch.object(dev.os, "cpu_count", return_value=16):
        check("available cpus respects affinity",
              dev._available_cpus() == 8, dev._available_cpus())

_expected_limit = dev.cpu_thread_limit()
_applied_limit = dev.apply_cpu_thread_safeguard()
check("torch intra-op threads follow the CPU cap",
      torch.get_num_threads() <= _expected_limit
      and _applied_limit == _expected_limit,
      (torch.get_num_threads(), _expected_limit, _applied_limit))
check("torch inter-op threads stay pinned to one",
      torch.get_num_interop_threads() == 1,
      torch.get_num_interop_threads())

# Resolving a job straight to CPU must also apply the cap.
with patch.object(dev, "_available_cpus", return_value=4):
    dev._torch_threads_configured = False
    dev.resolve_device("cpu")
    check("CPU resolve applies the thread safeguard",
          torch.get_num_threads() == 2, torch.get_num_threads())
dev.apply_cpu_thread_safeguard()

# ------------------------------------------------------- RAM pressure guard
import gc as _gc
_orig_gc_collect = _gc.collect
_collect_calls = []
_gc.collect = lambda: _collect_calls.append(1)
_orig_pressure = dev.memory_pressure_percent
dev.memory_pressure_percent = lambda: 90.0
check("RAM guard collects above threshold", dev.maybe_collect_memory() is True)
dev.memory_pressure_percent = lambda: 40.0
check("RAM guard skips below threshold", dev.maybe_collect_memory() is False)
check("RAM guard collected once", len(_collect_calls) == 1, _collect_calls)
dev.memory_pressure_percent = lambda: None
check("RAM guard no-ops when unreadable", dev.maybe_collect_memory() is False)
dev.memory_pressure_percent = _orig_pressure
_gc.collect = _orig_gc_collect

# ------------------------------------------------------- local service detect
from annotation_engine.services import grounding_dino as gd

# Cloud backend must be gone.
check("cloud service removed", not hasattr(gd, "GroundingDINOService"))
check("cloud sync removed", not hasattr(gd, "GroundingDINOSync"))
check("httpx no longer imported", "httpx" not in open(gd.__file__).read())

class FakeTokenizer:
    def __init__(self):
        self.calls = 0
        self.texts = []

    def __call__(self, text, return_tensors=None, **kwargs):
        self.calls += 1
        self.texts.append(text)
        ids = torch.tensor([[1, 2, 3]])
        return {
            "input_ids": ids,
            "token_type_ids": torch.zeros_like(ids),
            "attention_mask": torch.ones_like(ids),
        }


class FakeImageProcessor:
    def __init__(self):
        self.calls = 0
        self.last_kwargs = {}
        self.image_mean = [0.485, 0.456, 0.406]

    def __call__(self, images, return_tensors=None, **kwargs):
        self.calls += 1
        self.last_kwargs = kwargs
        return {
            "pixel_values": torch.zeros((1, 3, 4, 4)),
            "pixel_mask": torch.ones((1, 4, 4), dtype=torch.long),
        }


class FakeProcessor:
    def __init__(self, boxes, scores, labels):
        self.boxes = torch.tensor(boxes, dtype=torch.float32)
        self.scores = torch.tensor(scores, dtype=torch.float32)
        self.labels = labels
        self.tokenizer = FakeTokenizer()
        self.image_processor = FakeImageProcessor()
    def post_process_grounded_object_detection(
        self, outputs, input_ids, threshold=None, text_threshold=None,
        target_sizes=None
    ):
        return [{
            "boxes": self.boxes, "scores": self.scores,
            "text_labels": self.labels,
        }]

class FakeModel:
    def __init__(self):
        self.calls = 0
    def __call__(self, **inputs):
        self.calls += 1
        return "outputs"
    def eval(self):
        pass

img = TMP / "gdino_test.png"
px = QPixmap(100, 80)
px.fill(QColor("white"))
px.save(str(img))

model = FakeModel()
service = gd.LocalGroundingDINOService(device="cpu")
service._processor = FakeProcessor(
    [[10, 20, 30, 40], [50, 60, 70, 80]], [0.9, 0.5], ["cat", "dog"],
)
service._model = model
dets = service.detect(str(img), ["cat", "dog"], 0.3)
check("local detect returns boxes", len(dets) == 2, dets)
check("one forward pass for several prompts", model.calls == 1, model.calls)
check("labels mapped back to prompts",
      [d["label"] for d in dets] == ["cat", "dog"],
      [d["label"] for d in dets])
check("local detect box format",
      dets[0]["box"] == [10.0, 20.0, 30.0, 40.0], dets)
check("local detect keeps score",
      abs(dets[1]["score"] - 0.5) < 1e-5, dets[1]["score"])
check("standard mode passes no size override",
      "size" not in service._processor.image_processor.last_kwargs,
      service._processor.image_processor.last_kwargs)

# The text half is tokenized once and reused across images.
service.detect(str(img), ["cat", "dog"], 0.3)
check("text tokenized once per run",
      service._processor.tokenizer.calls == 1,
      service._processor.tokenizer.calls)
check("image half runs once per image",
      service._processor.image_processor.calls == 2,
      service._processor.image_processor.calls)

# Fused labels fall back to the first contained prompt.
check("fused label resolves to a prompt",
      gd.LocalGroundingDINOService._resolve_label(
          "chair table", {"chair": "chair", "table": "table"}, ["chair", "table"]
      ) == "chair")

# ------------------------------------------------------- result application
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

pid = dbm.create_project("GDINO", TMP / "projects")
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

grid_refreshes = []
window._syncGridAnnotations = lambda: grid_refreshes.append(1)

# ------------------------------------------------- shape-based unannotated scope
shape_rect = {"label": "cat", "points": [[1, 2], [20, 30]],
              "shape_type": "rectangle", "flags": {}, "group_id": None,
              "description": "", "mask": None}
dbm.save_annotation(image_ids[0], {"shapes": [shape_rect]})
dbm.save_annotation(image_ids[1], {"shapes": []})
check("empty annotation row still counts as unannotated",
      dbm.unannotated_image_ids(pid) == [image_ids[1]],
      dbm.unannotated_image_ids(pid))
check("unannotated scope reads saved shapes without checkpoints",
      window._resolveScopeImageIds(
          "unannotated", engine="grounding_dino"
      ) == [image_ids[1]],
      window._resolveScopeImageIds(
          "unannotated", engine="grounding_dino"
      ))

# ------------------------------------------------- run: all scope, standard
class FakeDinoService:
    device_description = "cpu"
    def __init__(self):
        self.paths = []
    def detect(self, image_path, prompts, threshold=0.3, progress_callback=None):
        self.paths.append(str(image_path))
        return [{"label": "cat", "score": 0.9, "box": [1, 2, 20, 30]}]
    def unload(self):
        pass

fake_dino = FakeDinoService()
window.localGroundingDinoService = lambda device=None, remote_config=None: fake_dino
_orig_run_job = window._runBackgroundJob
_ram_calls = []
_orig_ram_guard = mw_auto.maybe_collect_memory
mw_auto.maybe_collect_memory = lambda: _ram_calls.append(1)

def _run_now(job_type, worker, on_done, on_error, *, title):
    on_done(worker(progress_callback=lambda percent, message: None))
    return "test-job"

window._runBackgroundJob = _run_now
window.runGroundingDINO({
    "prompts": ["cat"], "threshold": 0.3, "scope": "all",
    "device": "cpu",
})
window._runBackgroundJob = _orig_run_job
mw_auto.maybe_collect_memory = _orig_ram_guard

check("RAM guard runs once per processed image",
      len(_ram_calls) == 2, _ram_calls)

check("all scope processes every image", len(fake_dino.paths) == 2, fake_dino.paths)
other = dbm.get_annotation(image_ids[1])["data"]["shapes"]
check("non-open image written incrementally",
      len(other) == 1 and other[0]["label"] == "cat", other)
done = dbm.engine_done_ids(pid, "grounding_dino")
check("both images marked done", done == {image_ids[0], image_ids[1]}, done)
check("run completed recorded",
      dbm.get_resumable_engine_run(pid, "grounding_dino") is None)
check("grid refreshed", len(grid_refreshes) >= 1, grid_refreshes)
check("status reports annotated count",
      "2 image(s) annotated" in (window.status_bar.currentMessage() or ""),
      window.status_bar.currentMessage())

# ------------------------------------------------- unannotated scope is empty
_messages.clear()
fake_dino.paths = []
window.runGroundingDINO({
    "prompts": ["cat"], "threshold": 0.3, "scope": "unannotated",
    "device": "cpu",
})
check("unannotated scope skips done images", fake_dino.paths == [], fake_dino.paths)
check("empty unannotated warns",
      any("no unannotated images" in t for _, t in _messages), _messages)

# ------------------------------------------------- resume from remaining image
# Clear the done set, mark only image b as done, and record an interrupted run.
dbm.clear_engine_done(pid, "grounding_dino")
dbm.upsert_engine_done(pid, "grounding_dino", image_ids[0])
run_id = dbm.create_engine_run(pid, "grounding_dino", {
    "prompts": ["cat"], "threshold": 0.3, "low_spec": True,
    "device": "cpu", "scope_kind": "all",
}, image_ids)

fake_dino.paths = []
window._runBackgroundJob = _run_now
window.runGroundingDINO({
    "prompts": ["cat"], "threshold": 0.3, "scope": "unannotated",
    "device": "cpu", "resume": True,
})
window._runBackgroundJob = _orig_run_job
check("resume processes only the unannotated image",
      len(fake_dino.paths) == 1 and fake_dino.paths[0].endswith("b.png"),
      fake_dino.paths)
done = dbm.engine_done_ids(pid, "grounding_dino")
check("resume completes the run",
      done == {image_ids[0], image_ids[1]} and
      dbm.get_resumable_engine_run(pid, "grounding_dino") is None,
      done)

# ---------------------------------------- dialog flush + live shape-based count
dbm.delete_annotation(image_ids[0])
dbm.delete_annotation(image_ids[1])
window.annotations_dirty = True
created_dialogs = []
_real_exec = mw_auto.AutoAnnotateDialog.exec
mw_auto.AutoAnnotateDialog.exec = (
    lambda self: created_dialogs.append(self) or 0
)
try:
    window.showAutoAnnotate()
finally:
    mw_auto.AutoAnnotateDialog.exec = _real_exec
app.processEvents()
flushed = dbm.get_annotation(image_ids[0])
check("showAutoAnnotate flushes unsaved canvas edits",
      bool(flushed and flushed["data"].get("shapes")), flushed)
dialog_flush = created_dialogs[0]
gdino_idx = dialog_flush.gdino_scope.findData("unannotated")
yolo_idx = dialog_flush.yolo_scope.findData("unannotated")
check("dialog counts shapes saved before opening",
      dialog_flush.gdino_scope.itemText(gdino_idx)
      == "Unannotated images (1)",
      dialog_flush.gdino_scope.itemText(gdino_idx))
check("YOLO dialog uses the same shape-based count",
      dialog_flush.yolo_scope.itemText(yolo_idx)
      == "Unannotated images (1)",
      dialog_flush.yolo_scope.itemText(yolo_idx))
dialog_flush.close()

window.annotations_dirty = False
window.close()

# ----------------------------------------------------------- dialog scopes
import annotation_engine.ui.dialogs.auto_annotate as aa

dialog = aa.AutoAnnotateDialog()
app.processEvents()
check("dialog no longer has a GDINO performance combo",
      not hasattr(dialog, "gdino_performance"))
check("scope includes unannotated",
      [dialog.gdino_scope.itemData(i) for i in range(dialog.gdino_scope.count())]
      == ["current", "selected", "unannotated", "all"],
      [dialog.gdino_scope.itemData(i) for i in range(dialog.gdino_scope.count())])
dialog.close()

# Prompt parsing + emission
dialog = aa.AutoAnnotateDialog()
app.processEvents()
emitted = []
dialog.runGroundingDINO.connect(emitted.append)
dialog.gdino_prompt.setText("person,  car , dog")
dialog._emitGroundingDino()
check("prompts are split and trimmed",
      emitted and emitted[0]["prompts"] == ["person", "car", "dog"], emitted)
check("emit carries threshold", emitted and "threshold" in emitted[0])
check("emit carries scope", emitted and "scope" in emitted[0])
check("emit omits removed low_spec key",
      emitted and "low_spec" not in emitted[0], emitted)
dialog.close()

# Grounding DINO tab count tracks saved shapes live.
dialog_count = aa.AutoAnnotateDialog(project_id=pid)
app.processEvents()
count_idx = dialog_count.gdino_scope.findData("unannotated")
check("Grounding DINO count reads saved shapes",
      dialog_count.gdino_scope.itemText(count_idx)
      == "Unannotated images (1)",
      dialog_count.gdino_scope.itemText(count_idx))
dbm.save_annotation(image_ids[1], {"shapes": [shape_rect]})
dialog_count.updateScopeCounts()
check("Grounding DINO count refreshes after a manual save",
      dialog_count.gdino_scope.itemText(count_idx)
      == "Unannotated images (0)",
      dialog_count.gdino_scope.itemText(count_idx))
check("Grounding DINO disables an empty unannotated scope",
      not dialog_count.gdino_scope.model().item(count_idx).isEnabled())
dialog_count.close()

print()
if failures:
    print(f"FINAL_GROUNDING_DINO_FAILED: {failures}")
    sys.exit(1)
print("FINAL_GROUNDING_DINO_OK")
