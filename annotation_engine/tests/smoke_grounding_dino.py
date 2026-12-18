"""Headless smoke test for Grounding DINO (local + low-spec + resume)."""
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

# ------------------------------------------------------- hardware profile
from annotation_engine.services import device as dev
from annotation_engine.services.device import HardwareProfile, is_low_spec, performance_default

check("cpu-only is low spec",
      is_low_spec(HardwareProfile(False, False, None, 16.0, 8)))
check("big gpu + ram is standard",
      not is_low_spec(HardwareProfile(True, False, 6.0, 16.0, 8)))
check("weak gpu is low spec",
      is_low_spec(HardwareProfile(True, False, 2.0, 16.0, 8)))
check("low ram is low spec",
      is_low_spec(HardwareProfile(True, False, 6.0, 4.0, 8)))

_orig_is_low_spec = dev.is_low_spec
dev.is_low_spec = lambda profile=None: False
check("performance default = standard when capable",
      dev.performance_default() == "standard")
dev.is_low_spec = lambda profile=None: True
check("performance default = low_spec when restricted",
      dev.performance_default() == "low_spec")
dev.is_low_spec = _orig_is_low_spec

# ------------------------------------------------------- GUI-idle thread governor
from unittest.mock import patch

dev.reset_gui_governor()
_active = dev.ui_active_thread_count()
_t = 1000.0
dev.set_gui_last_input(_t)
check("governor stays at active cap right after input",
      dev.gui_idle_thread_count(_t) == _active,
      dev.gui_idle_thread_count(_t))
check("governor waits for idle+settle before widening",
      dev.gui_idle_thread_count(_t + dev.GUI_IDLE_THRESHOLD_S + 0.1)
      == _active,
      dev.gui_idle_thread_count(_t + dev.GUI_IDLE_THRESHOLD_S + 0.1))
_idle_t = _t + dev.GUI_IDLE_THRESHOLD_S + dev.THREAD_SWITCH_SETTLE_S + 0.1
check("governor widens once GUI is idle",
      dev.gui_idle_thread_count(_idle_t) == dev.ui_idle_thread_count(),
      dev.gui_idle_thread_count(_idle_t))
# A single brief click during idle does not immediately rebuild the backend.
dev.set_gui_last_input(_idle_t)
check("brief click keeps wide thread pool",
      dev.gui_idle_thread_count(_idle_t + 0.5)
      == dev.ui_idle_thread_count(),
      dev.gui_idle_thread_count(_idle_t + 0.5))
# Sustained interaction narrows back to the active cap after the settle window.
_t2 = _idle_t + 1.0
dev.set_gui_last_input(_t2)
dev.gui_idle_thread_count(_t2)
_t2 += dev.THREAD_SWITCH_SETTLE_S + 0.2
dev.set_gui_last_input(_t2)
check("sustained interaction narrows to active cap",
      dev.gui_idle_thread_count(_t2) == _active,
      dev.gui_idle_thread_count(_t2))
check("low_spec_thread_count stays conservative",
      dev.low_spec_thread_count()
      == max(1, min(dev._available_cpus() - 1, dev.LOW_SPEC_MAX_THREADS)),
      dev.low_spec_thread_count())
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
dev.reset_gui_governor()

# Low-thread CPUs must never be oversubscribed by either regime.
for _cores, _expect_active, _expect_idle in (
    (2, 1, 1), (4, 3, 3), (6, 4, 4), (8, 4, 4), (12, 4, 6), (16, 4, 8),
):
    with patch.object(dev, "_available_cpus", return_value=_cores):
        dev.reset_gui_governor()
        _ok = (
            dev.low_spec_thread_count() == _expect_active
            and dev.ui_active_thread_count() == _expect_active
            and dev.ui_idle_thread_count() == _expect_idle
        )
        check(f"{_cores}-core caps active={_expect_active} idle={_expect_idle}",
              _ok,
              (dev.low_spec_thread_count(),
               dev.ui_idle_thread_count()))
        # Even idle, a 2-core machine stays at 1 thread.
        dev.set_gui_last_input(2000.0)
        _active_now = dev.gui_idle_thread_count(2000.0)
        _idle_start = 2000.0 + dev.GUI_IDLE_THRESHOLD_S + 0.1
        dev.gui_idle_thread_count(_idle_start)
        _idle_now = dev.gui_idle_thread_count(
            _idle_start + dev.THREAD_SWITCH_SETTLE_S + 0.1
        )
        check(f"{_cores}-core governor never oversubscribes",
              _active_now == _expect_active and _idle_now == _expect_idle,
              (_active_now, _idle_now))
dev.reset_gui_governor()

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
import torch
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

# Low-spec passes a smaller input size.
low_model = FakeModel()
low_service = gd.LocalGroundingDINOService(device="cpu", low_spec=True)
low_service._processor = FakeProcessor(
    [[10, 20, 30, 40]], [0.9], ["cat"],
)
low_service._model = low_model
low_service.detect(str(img), ["cat"], 0.3)
check("low-spec passes reduced size",
      low_service._processor.image_processor.last_kwargs.get("size")
      == gd.LOW_SPEC_SIZE,
      low_service._processor.image_processor.last_kwargs)

# Fused labels fall back to the first contained prompt.
check("fused label resolves to a prompt",
      gd.LocalGroundingDINOService._resolve_label(
          "chair table", {"chair": "chair", "table": "table"}, ["chair", "table"]
      ) == "chair")

# ------------------------------------------------------- ONNX CPU low-spec path
import shutil as _shutil
from types import SimpleNamespace
import numpy as _np

class FakeTorchModel:
    def __init__(self, name="torch"):
        self.name = name
        self.moved_to = []
        self.eval_called = False
    def to(self, device):
        self.moved_to.append(device)
        return self
    def eval(self):
        self.eval_called = True
    def __call__(self, **inputs):
        return "torch-outputs"

class FakeOrtSession:
    def __init__(self, path, fail=False, threads=None):
        self.path = str(path)
        self.fail = fail
        self.threads = threads
        self.feeds = []
        self._inputs = [SimpleNamespace(name="input_ids")]
    def get_inputs(self):
        return self._inputs
    def run(self, output_names, feed):
        self.feeds.append(feed)
        if self.fail:
            raise RuntimeError("ort run failed")
        return (
            _np.zeros((1, 1, 4), dtype=_np.float32),
            _np.zeros((1, 1, 4), dtype=_np.float32),
        )

_export_calls = []
_sessions = []

def fake_export(model, destination_dir, progress_callback=None):
    destination_dir = Path(destination_dir)
    destination_dir.mkdir(parents=True, exist_ok=True)
    path = destination_dir / gd.ONNX_MODEL_FILENAME
    path.write_bytes(b"fake-onnx")
    _export_calls.append((model, destination_dir))
    return path

def fake_create_session(path, threads=None):
    session = FakeOrtSession(path, threads=threads)
    _sessions.append(session)
    return session

_orig_load_processor = gd._load_processor
_orig_load_torch = gd._load_torch_model
_orig_export_onnx = gd._export_onnx_model
_orig_create_session = gd._create_onnx_session
gd._load_processor = lambda model_id, token=None: FakeProcessor(
    [[1, 2, 3, 4]], [0.9], ["cat"],
)
try:
    onnx_dir = gd.grounding_dino_onnx_dir(gd.GROUNDING_DINO_MODEL_ID)
    _shutil.rmtree(onnx_dir, ignore_errors=True)

    # CPU + low-spec selects ONNX and exports once into MODELS_DIR.
    export_model = FakeTorchModel("export")
    gd._load_torch_model = lambda model_id, token=None: export_model
    gd._export_onnx_model = fake_export
    gd._create_onnx_session = fake_create_session
    onnx_service = gd.LocalGroundingDINOService(device="cpu", low_spec=True)
    onnx_service.load()
    check("low-spec CPU uses ONNX Runtime",
          onnx_service._use_onnx
          and isinstance(onnx_service._onnx_session, FakeOrtSession))
    check("ONNX export happens on first low-spec load",
          len(_export_calls) == 1 and _export_calls[0][0] is export_model,
          _export_calls)
    check("ONNX export cached in MODELS_DIR",
          (onnx_dir / gd.ONNX_MODEL_FILENAME).is_file(),
          list(onnx_dir.glob("*")) if onnx_dir.exists() else "missing")
    check("ONNX load drops the PyTorch model", onnx_service._model is None)
    dets_onnx = onnx_service.detect(str(img), ["cat"], 0.3)
    check("ONNX detect returns detections",
          len(dets_onnx) == 1 and dets_onnx[0]["label"] == "cat", dets_onnx)
    check("ONNX detect feeds the session",
          bool(_sessions) and bool(_sessions[0].feeds), _sessions)

    # Second load reuses the cache instead of re-exporting.
    _export_calls.clear()
    _sessions.clear()
    onnx_service2 = gd.LocalGroundingDINOService(device="cpu", low_spec=True)
    onnx_service2.load()
    check("ONNX cache is reused on later loads",
          not _export_calls and bool(_sessions)
          and _sessions[0].path.endswith(gd.ONNX_MODEL_FILENAME),
          (_export_calls, [s.path for s in _sessions]))
    check("ONNX cache directory tracks the configured frame size",
          onnx_dir.name.endswith(f"-onnx-{gd.ONNX_INPUT_SIZE}")
          and gd.ONNX_DIR_SUFFIX == f"-onnx-{gd.ONNX_INPUT_SIZE}",
          (onnx_dir.name, gd.ONNX_DIR_SUFFIX))

    # A corrupt cache is discarded and rebuilt once instead of forcing the
    # slower PyTorch path forever.
    corrupt_path = onnx_dir / gd.ONNX_MODEL_FILENAME
    corrupt_path.write_bytes(b"not-a-real-onnx")
    _export_calls.clear()
    _heal_attempts = []

    def heal_session(path, threads=None):
        _heal_attempts.append(Path(path))
        if len(_heal_attempts) == 1:
            raise RuntimeError("InvalidProtobuf: corrupt model")
        renamed = FakeOrtSession(path, threads=threads)
        _sessions.append(renamed)
        return renamed

    gd._create_onnx_session = heal_session
    gd._load_torch_model = lambda model_id, token=None: FakeTorchModel(
        "heal",
    )
    heal_service = gd.LocalGroundingDINOService(device="cpu", low_spec=True)
    heal_service.load()
    check("corrupt ONNX cache is discarded and re-exported",
          heal_service._use_onnx
          and len(_export_calls) == 1
          and corrupt_path.read_bytes() == b"fake-onnx",
          (len(_export_calls), [str(p) for p in _heal_attempts]))

    # A missing/broken onnxruntime must not throw away a valid cache.
    def import_error_session(path, threads=None):
        raise ImportError("onnxruntime unavailable")

    _export_calls.clear()
    gd._create_onnx_session = import_error_session
    gd._load_torch_model = lambda model_id, token=None: FakeTorchModel(
        "no-ort",
    )
    no_ort_service = gd.LocalGroundingDINOService(
        device="cpu", low_spec=True,
    )
    no_ort_service.load()
    check("broken ONNX Runtime keeps the cached model",
          not no_ort_service._use_onnx
          and no_ort_service._onnx_disabled
          and corrupt_path.is_file()
          and not _export_calls,
          (corrupt_path.is_file(), _export_calls))

    # Temp export dirs from crashed exports are removed; a live exporter's
    # dir (current PID) is preserved.
    stale_dir = onnx_dir.with_name(f"{onnx_dir.name}.tmp-999999")
    live_dir = onnx_dir.with_name(f"{onnx_dir.name}.tmp-{os.getpid()}")
    stale_dir.mkdir(parents=True, exist_ok=True)
    (stale_dir / "partial").write_bytes(b"x")
    live_dir.mkdir(parents=True, exist_ok=True)
    gd._onnx._cleanup_stale_export_dirs(onnx_dir)
    check("stale ONNX export dirs are cleaned up",
          not stale_dir.exists() and live_dir.exists(),
          (stale_dir.exists(), live_dir.exists()))
    _shutil.rmtree(live_dir, ignore_errors=True)

    gd._create_onnx_session = fake_create_session

    # Thread governor: set_threads rebuilds the ONNX session, keeps processor.
    _processor_before = onnx_service2._processor
    _sessions.clear()
    _target_threads = (onnx_service2._threads or 4) + 4
    check("set_threads rebuilds the ONNX session",
          onnx_service2.set_threads(_target_threads) is True
          and bool(_sessions)
          and _sessions[-1].threads == _target_threads,
          ([s.threads for s in _sessions], _target_threads))
    check("set_threads keeps the processor",
          onnx_service2._processor is _processor_before)
    # Short tails skip the costly session rebuild.
    _sessions.clear()
    check("retune skips rebuild on short tail",
          onnx_service2.retune_threads(_target_threads + 1, remaining_images=1)
          is False and not _sessions, _sessions)
    check("retune rebuilds when enough images remain",
          onnx_service2.retune_threads(_target_threads + 1, remaining_images=10)
          is True and bool(_sessions), _sessions)

    # unload drops ONNX state.
    onnx_service.unload()
    check("unload clears ONNX model state",
          onnx_service._model is None and onnx_service._onnx_session is None
          and onnx_service._processor is None and not onnx_service._use_onnx)

    # Standard mode keeps PyTorch even when ONNX is available.
    torch_service = gd.LocalGroundingDINOService(device="cpu", low_spec=False)
    torch_model = FakeTorchModel("standard")
    gd._load_torch_model = lambda model_id, token=None: torch_model
    _export_calls.clear()
    _sessions.clear()
    torch_service.load()
    check("standard CPU path stays on PyTorch",
          torch_service._model is torch_model
          and torch_service._onnx_session is None
          and not torch_service._use_onnx
          and not _export_calls and not _sessions)

    # Low-spec + CUDA also stays on PyTorch (ONNX is CPU-only).
    cuda_service = gd.LocalGroundingDINOService(device="cpu", low_spec=True)
    cuda_service.device = "cuda:0"
    cuda_model = FakeTorchModel("cuda")
    gd._load_torch_model = lambda model_id, token=None: cuda_model
    cuda_service.load()
    check("low-spec on GPU does not force ONNX",
          not cuda_service._use_onnx and cuda_service._model is cuda_model
          and cuda_service._onnx_session is None)

    # Export failure falls back to PyTorch instead of breaking the run.
    _shutil.rmtree(onnx_dir, ignore_errors=True)
    def broken_export(model, destination_dir, progress_callback=None):
        raise RuntimeError("onnx export failed")
    gd._export_onnx_model = broken_export
    fallback_model = FakeTorchModel("fallback")
    gd._load_torch_model = lambda model_id, token=None: fallback_model
    fallback_service = gd.LocalGroundingDINOService(device="cpu", low_spec=True)
    fallback_service.load()
    check("ONNX export failure falls back to PyTorch",
          fallback_service._model is fallback_model
          and not fallback_service._use_onnx
          and fallback_service._onnx_disabled)

    # Inference failure mid-run also falls back to PyTorch.
    onnx_dir.mkdir(parents=True, exist_ok=True)
    (onnx_dir / gd.ONNX_MODEL_FILENAME).write_bytes(b"fake-onnx")
    gd._create_onnx_session = (
        lambda path, threads=None: FakeOrtSession(path, fail=True)
    )
    run_fallback_model = FakeTorchModel("run-fallback")
    gd._load_torch_model = lambda model_id, token=None: run_fallback_model
    run_fallback_service = gd.LocalGroundingDINOService(
        device="cpu", low_spec=True,
    )
    run_fallback_service.load()
    dets_fallback = run_fallback_service.detect(str(img), ["cat"], 0.3)
    check("ONNX inference failure falls back to PyTorch",
          len(dets_fallback) == 1
          and run_fallback_service._model is run_fallback_model
          and not run_fallback_service._use_onnx
          and run_fallback_service._onnx_disabled, dets_fallback)
finally:
    gd._load_processor = _orig_load_processor
    gd._load_torch_model = _orig_load_torch
    gd._export_onnx_model = _orig_export_onnx
    gd._create_onnx_session = _orig_create_session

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
window.localGroundingDinoService = lambda device, low_spec=False: fake_dino
_orig_is_low = mw_auto.is_low_spec
mw_auto.is_low_spec = lambda: False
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
    "device": "cpu", "low_spec": False,
})
window._runBackgroundJob = _orig_run_job
mw_auto.is_low_spec = _orig_is_low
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
    "device": "cpu", "low_spec": False,
})
check("unannotated scope skips done images", fake_dino.paths == [], fake_dino.paths)
check("empty unannotated warns",
      any("no unannotated images" in t for _, t in _messages), _messages)

# ------------------------------------------------- resume from remaining image
# Clear the done set, mark only image b as done, and record an interrupted run.
dbm.clear_engine_done(pid, "grounding_dino")
dbm.upsert_engine_done(pid, "grounding_dino", image_ids[0])
run_id = dbm.create_engine_run(pid, "grounding_dino", {
    "prompts": ["cat"], "threshold": 0.3, "low_spec": False,
    "device": "cpu", "scope_kind": "all",
}, image_ids)

fake_dino.paths = []
window._runBackgroundJob = _run_now
window.runGroundingDINO({
    "prompts": ["cat"], "threshold": 0.3, "scope": "unannotated",
    "device": "cpu", "low_spec": False, "resume": True,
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

aa.grounding_dino_tab.is_low_spec = lambda profile=None: False
aa.grounding_dino_tab.detect_hardware_profile = lambda: HardwareProfile(
    True, False, 6.0, 16.0, 8,
)
dialog = aa.AutoAnnotateDialog()
app.processEvents()
check("dialog has a performance combo", hasattr(dialog, "gdino_performance"))
check("standard machine unlocks performance combo",
      dialog.gdino_performance.isEnabled())
check("scope includes unannotated",
      [dialog.gdino_scope.itemData(i) for i in range(dialog.gdino_scope.count())]
      == ["current", "selected", "unannotated", "all"],
      [dialog.gdino_scope.itemData(i) for i in range(dialog.gdino_scope.count())])
dialog.close()

aa.grounding_dino_tab.is_low_spec = lambda profile=None: True
aa.grounding_dino_tab.detect_hardware_profile = lambda: HardwareProfile(
    False, False, None, 16.0, 8,
)
dialog = aa.AutoAnnotateDialog()
app.processEvents()
check("low-spec machine locks performance to low-spec",
      not dialog.gdino_performance.isEnabled()
      and dialog.gdino_performance.currentData() == "low_spec")
dialog.close()

# Prompt parsing + emission
aa.grounding_dino_tab.is_low_spec = lambda profile=None: False
aa.grounding_dino_tab.detect_hardware_profile = lambda: HardwareProfile(
    True, False, 6.0, 16.0, 8,
)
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
check("emit carries low_spec", emitted and "low_spec" in emitted[0])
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
