"""Headless smoke test for YOLO-E service, dialog tab and wiring (no downloads)."""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

TMP = Path(tempfile.mkdtemp(prefix="ae_yoloe_"))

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


# ------------------------------------------------------- prompt sanitizing
from annotation_engine.services.yoloe_service import (
    MIN_POLYGON_POINTS,
    OUTPUT_POLYGON,
    OUTPUT_RECTANGLE,
    YOLOEService,
    sanitize_prompts,
)

check("prompts are stripped, deduped and ordered",
      sanitize_prompts(" wheel, door ,wheel,, person ")
      == ["wheel", "door", "person"],
      sanitize_prompts(" wheel, door ,wheel,, person "))
check("prompt lists are accepted", sanitize_prompts(["a", " b "]) == ["a", "b"])
try:
    sanitize_prompts(" , ,")
    check("empty prompts raise", False, "no exception")
except ValueError:
    check("empty prompts raise", True)


# ------------------------------------------------------- result conversion
service = YOLOEService("/nonexistent/yoloe-26n-seg.pt", device="cpu")
service._classes = ["person", "car"]

NAMES_IDS = [0, 1]


class _Boxes:
    def __init__(self, xyxy=None, cls=None):
        self.xyxy = (
            np.asarray(xyxy, dtype=np.float32) if xyxy is not None else None
        )
        self.cls = np.asarray(cls, dtype=np.float32)


class _Masks:
    def __init__(self, xy):
        self.xy = xy


class _Result:
    def __init__(self, boxes, masks=None):
        self.boxes = boxes
        self.masks = masks


poly = _Result(
    _Boxes([[0, 0, 10, 10], [5, 5, 20, 20]], NAMES_IDS),
    _Masks([
        np.array([[0, 0], [10, 0], [10, 10], [0, 10]], np.float32),
        np.array([[1, 1], [2, 2]], np.float32),  # too few points: dropped
    ]),
)
shapes = service._shapes_from_result(poly, OUTPUT_POLYGON)
check("polygon output emits one shape per valid mask", len(shapes) == 1, shapes)
check("polygon uses the prompt name",
      shapes[0]["label"] == "person" and shapes[0]["shape_type"] == "polygon",
      shapes[0])
check("polygon points are copied in pixel coordinates",
      shapes[0]["points"][0] == [0.0, 0.0]
      and len(shapes[0]["points"]) == 4, shapes[0]["points"])
check("degenerate mask threshold is exposed", MIN_POLYGON_POINTS == 3)

rects = service._shapes_from_result(poly, OUTPUT_RECTANGLE)
check("rectangle output emits one per box", len(rects) == 2, rects)
check("rectangle uses box corners and class labels",
      rects[1]["points"] == [[5.0, 5.0], [20.0, 20.0]]
      and [s["label"] for s in rects] == ["person", "car"], rects)

boxes_only = _Result(_Boxes([[1, 2, 3, 4]], [0]))
fallback = service._shapes_from_result(boxes_only, OUTPUT_POLYGON)
check("polygon output falls back to boxes without masks",
      len(fallback) == 1 and fallback[0]["shape_type"] == "rectangle",
      fallback)
check("empty results produce no shapes",
      service._shapes_from_result(_Result(None), OUTPUT_POLYGON) == [])


# ------------------------------------------------------- prompt preparation
from annotation_engine.services import yoloe_service as ys

downloads = []
_real_ensure = ys.ensure_yoloe_text_encoder
ys.ensure_yoloe_text_encoder = (
    lambda variant, progress_callback=None:
    downloads.append(variant)
)


class _InnerModel:
    text_model = "mobileclip2:b"

    def __init__(self):
        self.cache_flag = None
        # Pretend a previous run already attached the encoder.
        self.clip_model = object()

    def get_text_pe(self, labels, cache_clip_model=False):
        self.cache_flag = cache_clip_model
        return np.zeros((1, len(labels), 4), dtype=np.float32)


class _FakeYoloe:
    def __init__(self):
        self.model = _InnerModel()
        self.set_calls = []
        self.predict_calls = []
        self.names = {}

    def set_classes(self, labels, embeddings):
        self.set_calls.append((list(labels), embeddings))
        self.names = {i: name for i, name in enumerate(labels)}

    def predict(self, **kwargs):
        self.predict_calls.append(kwargs)
        return [_Result(
            _Boxes([[0, 0, 10, 10]], [0]),
            _Masks([np.array([[0, 0], [10, 0], [10, 0]], np.float32)]),
        )]


fake = _FakeYoloe()
service._model = fake
events = []
prepared = service.prepare(["person", " person ", "car"], lambda p, m: events.append((p, m)))
check("prepare downloads the inferred encoder",
      downloads == ["mobileclip2:b"], downloads)
check("prepare encodes prompts with the cached encoder",
      fake.model.cache_flag is True, fake.model.cache_flag)
check("prepare sets sanitized classes",
      fake.set_calls and fake.set_calls[-1][0] == ["person", "car"],
      fake.set_calls)
check("prepare records the class list", service._classes == ["person", "car"],
      service._classes)
check("prepare reports progress", events and events[-1][0] == 100, events)

shapes2 = service.predict("/tmp/frame.png", None, 0.25, 0.45, OUTPUT_POLYGON)
check("predict reuses prepared classes without re-encoding", len(fake.set_calls) == 1,
      len(fake.set_calls))
check("predict returns shapes", len(shapes2) == 1 and shapes2[0]["label"] == "person",
      shapes2)
check("predict forwards device and thresholds",
      fake.predict_calls[-1]["conf"] == 0.25
      and fake.predict_calls[-1]["iou"] == 0.45
      and "device" in fake.predict_calls[-1], fake.predict_calls[-1])
ys.ensure_yoloe_text_encoder = _real_ensure


# ------------------------------------------------------- visual prompts
class _VisualInner:
    def __init__(self):
        self.set_calls = []

    def set_classes(self, labels, embeddings):
        self.set_calls.append((list(labels), embeddings))


class _VisualWrapper:
    def __init__(self):
        self.model = _VisualInner()
        self.predictor = object()
        self.overrides = {"imgsz": 640}


visual_service = YOLOEService("/nonexistent/yoloe-26n-seg.pt", device="cpu")
visual_model = _VisualWrapper()
visual_service._model = visual_model
visual_service._visual_embeddings = (
    lambda image_path, prompts, labels:
    np.ones((1, len(labels), 4), dtype=np.float32)
)

visual_specs = [
    {"image_path": "/ref/a.png", "prompts": [
        {"bbox": [0, 0, 10, 10], "label": "wheel"},
        {"bbox": [1, 1, 5, 5], "label": "door"},
    ]},
    {"image_path": "/ref/b.png", "prompts": [
        {"bbox": [0, 0, 8, 8], "label": "door"},
        {"bbox": [2, 2, 9, 9], "label": "wheel"},
    ]},
]
visual_events = []
visual_info = visual_service.prepare_visual(
    visual_specs, lambda p, m: visual_events.append((p, m))
)
check("visual prompts keep the first reference's label order",
      visual_info["prompts"] == ["wheel", "door"], visual_info)
check("visual prompts install classes on the model",
      visual_model.model.set_calls
      and visual_model.model.set_calls[-1][0] == ["wheel", "door"],
      visual_model.model.set_calls)
check("visual prompts reset a stale predictor",
      visual_model.predictor is None)
check("visual prompts report progress",
      visual_events and visual_events[-1][0] == 100, visual_events)

# Mixed label sets cannot be averaged row-for-row; the first wins.
visual_service.prepare_visual(
    visual_specs + [{
        "image_path": "/ref/c.png",
        "prompts": [{"bbox": [0, 0, 3, 3], "label": "sign"}],
    }],
    None,
)
check("incompatible visual references fall back to the first",
      visual_service._classes == ["wheel", "door"],
      visual_service._classes)
try:
    visual_service.prepare_visual([], None)
    check("visual prompts require at least one box", False, "no exception")
except ValueError:
    check("visual prompts require at least one box", True)

# Regression: YOLO-E's visual prompt is box-based.  A reference that carries
# a polygon (a hand-drawn outline or a MobileSAM mask) must produce exactly the
# same embedding as the same reference with only a box.  Sending the polygon
# instead collapsed detection confidence from ~0.85 to ~0.15 on real data.
from annotation_engine.services.keypoint_references import visual_prompt_specs

captured_prompts = {}


def capture_embeddings(image_path, prompts, labels):
    captured_prompts["prompts"] = prompts
    return np.ones((1, len(labels), 4), dtype=np.float32)


visual_service._visual_embeddings = capture_embeddings
visual_service.prepare_visual([{
    "image_path": "/ref/d.png",
    "prompts": [{
        "bbox": [0, 0, 10, 10], "label": "wheel",
        "polygon": [[0, 0], [10, 0], [10, 10]], "refined": True,
    }],
}], None)
check("visual prompts drop any outline and keep the box",
      captured_prompts["prompts"] == [{"bbox": [0.0, 0.0, 10.0, 10.0],
                                       "label": "wheel"}],
      captured_prompts.get("prompts"))

polygon_reference = {
    "image_path": "/ref/p.png",
    "objects": [{
        "label": "wheel",
        "shape": {"shape_type": "polygon", "points": [[0, 0], [9, 0], [9, 9]]},
        "bbox": [0.0, 0.0, 9.0, 9.0],
        "polygon": [[0.0, 0.0], [9.0, 0.0], [9.0, 9.0]],
        "keypoints": [],
    }],
}
check("a polygon reference yields a plain box prompt",
      visual_prompt_specs(polygon_reference) == [{
          "image_path": "/ref/p.png",
          "prompts": [{"bbox": [0.0, 0.0, 9.0, 9.0], "label": "wheel"}],
      }],
      visual_prompt_specs(polygon_reference))

# The embedding itself must be identical with and without the outline.  This
# is the check that fails if a mask prompt path is ever reintroduced.
real_checkpoint = Path(config.MODELS_DIR) / "yoloe-26n-seg.pt"
if real_checkpoint.is_file():
    import torch
    from PIL import Image, ImageDraw

    real_dir = TMP / "real"
    real_dir.mkdir(exist_ok=True)
    sample = Image.new("RGB", (320, 240), (30, 30, 30))
    draw = ImageDraw.Draw(sample)
    draw.ellipse((80, 60, 220, 190), fill=(200, 70, 70))
    sample_path = real_dir / "sample.png"
    sample.save(sample_path)

    prompt_service = YOLOEService(str(real_checkpoint), device="cpu")
    prompt_service.load()
    prompt_inner = prompt_service._model.model
    prompt_inner.model[-1].nc = 1
    prompt_inner.names = ["object0"]

    box = [80, 60, 220, 190]
    outline = [
        [160, 60], [205, 95], [220, 125], [205, 160],
        [160, 190], [115, 160], [100, 125], [115, 95],
    ]
    box_vpe = prompt_service._visual_embeddings(
        str(sample_path),
        [{"bbox": box, "label": "object0"}],
        ["object0"],
    )
    check("a box prompt produces a visual embedding",
          tuple(box_vpe.shape) == (1, 1, prompt_inner.model[-1].embed),
          tuple(box_vpe.shape))

    outline_vpe = prompt_service._visual_embeddings(
        str(sample_path),
        [{"bbox": box, "label": "object0", "polygon": outline,
          "refined": True, "shape_type": "polygon"}],
        ["object0"],
    )
    check("an outline prompt yields the same embedding as its box",
          torch.allclose(box_vpe, outline_vpe),
          float(torch.nn.functional.cosine_similarity(
              box_vpe.flatten(), outline_vpe.flatten(), dim=0)))

    # Install the embedding as the model's class prompt, then detect.  Without
    # set_classes the head still holds the checkpoint's own vocabulary.
    prompt_service.prepare_visual([{
        "image_path": str(sample_path),
        "prompts": [{"bbox": box, "label": "object0"}],
    }], None)
    detection = prompt_service._predict(str(sample_path), 0.25, 0.45)[0]
    check("a box prompt still detects the reference object",
          detection.boxes is not None and len(detection.boxes) >= 1,
          0 if detection.boxes is None else len(detection.boxes))
    prompt_service.unload()


# ------------------------------------------------------- model manager
from annotation_engine.services import model_manager as mm

models_dir = TMP / "models"
models_dir.mkdir(parents=True, exist_ok=True)
(models_dir / "yolo11n.pt").write_bytes(b"x")
(models_dir / "yoloe-26n-seg.pt").write_bytes(b"x")
original_models_dir = mm.MODELS_DIR
mm.MODELS_DIR = models_dir
try:
    listed = mm.list_yolo_models()
    check("YOLO list excludes YOLO-E checkpoints",
          [Path(p).name for p in listed] == ["yolo11n.pt"], listed)
    check("YOLO-E list finds its own checkpoints",
          [Path(p).name for p in mm.list_yoloe_models()] == ["yoloe-26n-seg.pt"],
          mm.list_yoloe_models())
    check("preset sizes are recorded",
          "yoloe-26n-seg.pt" in mm.YOLO_PRESET_SIZES
          and "yoloe-26s-seg.pt" in mm.YOLO_PRESET_SIZES,
          list(mm.YOLO_PRESET_SIZES))
    check("checkpoint status resolves a bare name under MODELS_DIR",
          mm.yoloe_model_status("yolo11n.pt")["path"]
          == models_dir / "yolo11n.pt",
          mm.yoloe_model_status("yolo11n.pt"))
    check("checkpoint status accepts an absolute path",
          mm.yoloe_model_status(str(models_dir / "yoloe-26n-seg.pt"))["path"]
          == models_dir / "yoloe-26n-seg.pt")

    check("26-family checkpoints use MobileCLIP2",
          mm.yoloe_text_variant("yoloe-26s-seg.pt") == "mobileclip2:b")
    check("older checkpoints use MobileCLIP-BLT",
          mm.yoloe_text_variant("yoloe-v8s-seg.pt") == "mobileclip:blt")

    # A tiny fake encoder lets the download path run without 254 MB of data.
    mm.YOLOE_TEXT_ENCODERS["test-encoder"] = ("test_encoder.ts", 8)
    payload = b"12345678"

    class _Response:
        def __init__(self, data):
            self.data = data
            self.headers = {"content-length": str(len(data))}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def raise_for_status(self):
            pass

        def iter_content(self, chunk_size):
            yield self.data

    real_get = mm.requests.get
    mm.requests.get = lambda *a, **k: _Response(payload)
    try:
        saved = mm.download_yoloe_text_encoder("test-encoder")
        check("text encoder download lands in MODELS_DIR",
              saved == models_dir / "test_encoder.ts" and saved.read_bytes() == payload,
              saved)
        check("text encoder status reports ready",
              mm.yoloe_text_encoder_status("test-encoder")["present"])

        def cancel(percent, message):
            raise InterruptedError("cancelled")

        try:
            mm.download_yoloe_text_encoder("test-encoder", progress_callback=cancel)
            check("cancelled download propagates InterruptedError", False,
                  "no exception")
        except InterruptedError:
            check("cancelled download propagates InterruptedError", True)
        check("cancelled download leaves no partial file",
              not (models_dir / "test_encoder.ts.part").exists())
    finally:
        mm.requests.get = real_get
        del mm.YOLOE_TEXT_ENCODERS["test-encoder"]
finally:
    mm.MODELS_DIR = original_models_dir


# ------------------------------------------------------- dialog tab
from annotation_engine.ui.dialogs import auto_annotate as aa

# Keep the test independent of whatever checkpoints happen to be installed.
real_list = aa.yoloe_tab.list_yoloe_models
real_model_status = aa.yoloe_tab.yoloe_model_status
real_encoder_status = aa.yoloe_tab.yoloe_text_encoder_status
aa.yoloe_tab.list_yoloe_models = lambda: []
aa.yoloe_tab.yoloe_model_status = lambda path: {
    "path": Path(path), "present": False, "size": 0, "expected_size": None,
}
aa.yoloe_tab.yoloe_text_encoder_status = lambda variant: {
    "path": Path("/tmp/mobileclip2_b.ts"), "present": False, "size": 0,
    "expected_size": 253_794_476, "variant": variant,
}

dialog = aa.AutoAnnotateDialog(labels=["wheel", "door"])
check("YOLO-E run is disabled before a model is ready",
      not dialog.yoloe_btn.isEnabled())
dialog.yoloe_prompt.setText("wheel, door")
check("prompts alone do not enable the run", not dialog.yoloe_btn.isEnabled())
check("both presets are offered in the dropdown",
      {"yoloe-26n-seg.pt", "yoloe-26s-seg.pt"}.issubset(
          {Path(dialog.yoloe_model_combo.itemData(i)).name
           for i in range(dialog.yoloe_model_combo.count())}),
      [dialog.yoloe_model_combo.itemData(i)
       for i in range(dialog.yoloe_model_combo.count())])
dialog._useProjectLabels()
check("project labels fill the prompt box",
      dialog.yoloe_prompt.text() == "wheel, door", dialog.yoloe_prompt.text())
check("output defaults to polygons",
      dialog.yoloe_output.currentData() == aa.YOLOE_OUTPUT_POLYGON,
      dialog.yoloe_output.currentData())
dialog.close()

# Ready state is driven by the two model checks.
aa.yoloe_tab.yoloe_model_status = lambda path: {
    "path": Path(path), "present": True, "size": 11_710_443,
    "expected_size": 11_710_443,
}
aa.yoloe_tab.yoloe_text_encoder_status = lambda variant: {
    "path": Path("/tmp/mobileclip2_b.ts"), "present": True,
    "size": 253_794_476, "expected_size": 253_794_476,
    "variant": variant,
}
dialog2 = aa.AutoAnnotateDialog(labels=["wheel"])
dialog2.yoloe_prompt.setText("wheel, door")
dialog2.refreshYoloeStatus()
check("run enables when checkpoint and encoder are ready",
      dialog2.yoloe_btn.isEnabled())

check("YOLO-E offers a disabled selected-images scope",
      [dialog2.yoloe_scope.itemData(i)
       for i in range(dialog2.yoloe_scope.count())]
      == [aa.YOLO_SCOPE_CURRENT, aa.YOLO_SCOPE_SELECTED,
          aa.YOLO_SCOPE_ALL]
      and not dialog2.yoloe_scope.model().item(1).isEnabled(),
      [dialog2.yoloe_scope.itemData(i)
       for i in range(dialog2.yoloe_scope.count())])

payloads = []
dialog2.runYoloe.connect(payloads.append)
dialog2._emitRunYoloe()
check("run emits one payload", len(payloads) == 1, payloads)
check("payload carries prompts and output",
      payloads and payloads[0]["prompts"] == ["wheel", "door"]
      and payloads[0]["output"] == "polygon", payloads)
check("payload carries thresholds, scope and device",
      payloads and payloads[0]["conf"] == 0.25
      and payloads[0]["iou"] == 0.45
      and payloads[0]["scope"] == aa.YOLO_SCOPE_CURRENT
      and "device" in payloads[0], payloads)
dialog2.setYoloeRunning(True)
check("running disables the run button", not dialog2.yoloe_btn.isEnabled())
dialog2.setYoloeRunning(False)
check("finishing re-enables the run button", dialog2.yoloe_btn.isEnabled())
dialog2.close()

# Visual mode uses a reference image's saved object boxes instead of text.
from PySide6.QtCore import QSettings

QSettings().remove("auto_annotate/yoloe_references/7")
candidate = {
    "image_id": 7,
    "filename": "ref.png",
    "image_path": "/tmp/ref.png",
    "width": 100,
    "height": 100,
    "objects": [{
        "label": "wheel",
        "shape": {},
        "bbox": [0.0, 0.0, 10.0, 10.0],
        "polygon": [[0, 0], [10, 0], [10, 10], [0, 10]],
        "keypoints": [],
    }],
    "orphan_keypoints": [],
    "state": "object_only",
}
dialog3 = aa.AutoAnnotateDialog(
    None, 7, [7], labels=["wheel"], reference_candidates=[candidate]
)
dialog3.refreshYoloeStatus()
dialog3.yoloe_prompt_mode.setCurrentIndex(
    dialog3.yoloe_prompt_mode.findData("visual")
)
check("visual mode hides the text prompt row",
      dialog3.yoloe_prompt_row.isHidden())
check("visual mode shows the reference picker",
      not dialog3.yoloe_reference_row.isHidden())
check("visual mode enables the run with an object reference",
      dialog3.yoloe_btn.isEnabled())
visual_payloads = []
dialog3.runYoloe.connect(visual_payloads.append)
dialog3._emitRunYoloe()
check("visual payload carries the mode and reference",
      visual_payloads
      and visual_payloads[0]["mode"] == "visual"
      and visual_payloads[0]["reference_image_id"] == 7
      and visual_payloads[0]["reference_image_ids"] == [7]
      and visual_payloads[0]["prompts"] == [], visual_payloads)
dialog3.close()

# A second reference can be ticked; both ids reach the window.
second_candidate = dict(candidate)
second_candidate["image_id"] = 8
second_candidate["filename"] = "ref2.png"
dialog3 = aa.AutoAnnotateDialog(
    None, 7, [7], labels=["wheel"],
    reference_candidates=[candidate, second_candidate],
)
dialog3.refreshYoloeStatus()
dialog3.yoloe_prompt_mode.setCurrentIndex(
    dialog3.yoloe_prompt_mode.findData("visual")
)
dialog3.yoloe_reference_list.setCheckedIds([7, 8])
multi_payloads = []
dialog3.runYoloe.connect(multi_payloads.append)
dialog3._emitRunYoloe()
check("YOLO-E visual mode accepts several references",
      multi_payloads
      and multi_payloads[0]["reference_image_ids"] == [7, 8],
      multi_payloads)
dialog3.close()
QSettings().remove("auto_annotate/yoloe_references/7")

aa.yoloe_tab.list_yoloe_models = real_list
aa.yoloe_tab.yoloe_model_status = real_model_status
aa.yoloe_tab.yoloe_text_encoder_status = real_encoder_status


# ------------------------------------------------------- window integration
import annotation_engine.ui.main_window as mw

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

project_id = dbm.create_project("YOLO-E", TMP / "projects")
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

polygon = {"label": "wheel", "points": [[1, 1], [20, 1], [20, 20]],
           "shape_type": "polygon", "flags": {}, "group_id": None,
           "description": "", "mask": None}
rectangle = {"label": "wheel", "points": [[2, 2], [30, 30]],
             "shape_type": "rectangle", "flags": {}, "group_id": None,
             "description": "", "mask": None}

grid_refreshes = []
window._syncGridAnnotations = lambda: grid_refreshes.append(1)

window._applyYoloeResult({"results": {
    image_ids[0]: [polygon],
    image_ids[1]: [rectangle],
}, "device": "cpu"})

canvas_shapes = window.canvas.getShapesData()
check("YOLO-E appends to the current image undoably",
      len(canvas_shapes) == 1 and window.canvas.canUndo(), canvas_shapes)
check("YOLO-E keeps the prompt label",
      canvas_shapes[0]["label"] == "wheel", canvas_shapes)
other = dbm.get_annotation(image_ids[1])["data"]["shapes"]
check("YOLO-E writes other images directly",
      len(other) == 1 and other[0]["shape_type"] == "rectangle", other)
check("YOLO-E refreshes the grid", len(grid_refreshes) == 1, grid_refreshes)
check("YOLO-E reports the device",
      "cpu" in (window.status_bar.currentMessage() or ""),
      window.status_bar.currentMessage())

s1 = window.yoloeService("/m/yoloe-26n-seg.pt", "cpu")
s2 = window.yoloeService("/m/yoloe-26n-seg.pt", "cpu")
s3 = window.yoloeService("/m/yoloe-26n-seg.pt", "cuda:0")
check("YOLO-E service cached by path+device", s1 is s2 and s1 is not s3)

window.annotations_dirty = False
window.close()


print()
if failures:
    print(f"FAILED {len(failures)}: {failures}")
    sys.exit(1)
print("FINAL_YOLOE_OK")
