"""Remote GPU worker for AnnotationEngine (Google Colab / Kaggle / generic Linux GPU / FastAPI).

Stateless HTTP compute service: receives one compressed image plus JSON
parameters per request, runs the selected model on the worker GPU, and
returns JSON geometry in the uploaded image's coordinate space. Uploaded
bytes stay in RAM, are never written to disk, and are dropped after the
response is built.

Run locally for tests:

    WORKER_TOKEN=secret uvicorn colab_worker.worker_server:app

Security: every endpoint requires ``Authorization: Bearer <token>`` unless
``WORKER_ALLOW_ANONYMOUS_LOCALHOST=1`` is set and the caller is on loopback.
"""
import hmac
import inspect
import io
import json
import logging
import math
import os
import secrets
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from fastapi import Depends, FastAPI, File, Form, Header, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from PIL import Image
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = logging.getLogger("annotation_engine.worker")

API_VERSION = "1"
DEFAULT_MAX_UPLOAD_BYTES = 12 * 1024 * 1024
DEFAULT_MAX_PIXELS = 40_000_000
MAX_PROMPTS = 64
MAX_BOXES = 200
MAX_BATCH_SIZE = 4
# Upper bound for opt-in GPU inference concurrency; default remains 1.
MAX_GPU_CONCURRENCY = 4


# --------------------------------------------------------------------------
# Settings & errors
# --------------------------------------------------------------------------
@dataclass
class WorkerSettings:
    """Configuration for one worker process."""

    token: str = ""
    allow_anonymous_localhost: bool = False
    models_dir: str = "annotation_engine_models"
    device: str = "cuda:0"
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES
    max_pixels: int = DEFAULT_MAX_PIXELS
    gpu_name: str = ""
    vram_gb: Optional[float] = None
    gpu_concurrency: int = 1


def settings_from_env() -> WorkerSettings:
    """Build settings from environment variables, generating a token if absent."""
    token = os.environ.get("WORKER_TOKEN") or secrets.token_urlsafe(32)
    allow_anon = os.environ.get(
        "WORKER_ALLOW_ANONYMOUS_LOCALHOST", ""
    ).strip().lower() in ("1", "true", "yes")
    try:
        max_upload = int(
            os.environ.get("WORKER_MAX_UPLOAD_BYTES", DEFAULT_MAX_UPLOAD_BYTES)
        )
    except ValueError:
        max_upload = DEFAULT_MAX_UPLOAD_BYTES
    try:
        max_pixels = int(
            os.environ.get("WORKER_MAX_PIXELS", DEFAULT_MAX_PIXELS)
        )
    except ValueError:
        max_pixels = DEFAULT_MAX_PIXELS
    try:
        gpu_concurrency = int(os.environ.get("WORKER_GPU_CONCURRENCY", "1"))
    except ValueError:
        gpu_concurrency = 1
    gpu_concurrency = max(1, min(MAX_GPU_CONCURRENCY, gpu_concurrency))
    return WorkerSettings(
        token=token,
        allow_anonymous_localhost=allow_anon,
        models_dir=os.environ.get(
            "WORKER_MODELS_DIR", "annotation_engine_models"
        ),
        device=os.environ.get("WORKER_DEVICE", "cuda:0"),
        max_upload_bytes=max_upload,
        max_pixels=max_pixels,
        gpu_concurrency=gpu_concurrency,
    )


class ApiError(Exception):
    """Error surfaced to the client in the stable JSON error shape."""

    def __init__(self, status_code: int, code: str, message: str):
        super().__init__(message)
        self.status_code = int(status_code)
        self.code = str(code)
        self.message = str(message)


def _detect_gpu() -> Tuple[str, Optional[float]]:
    """Best-effort GPU name and VRAM in GB; empty/None when unavailable."""
    try:
        import torch

        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            return str(name), props.total_memory / (1024 ** 3)
    except Exception:
        pass
    return "", None


# --------------------------------------------------------------------------
# Lazy model registry
# --------------------------------------------------------------------------
class ModelRegistry:
    """Lazily loads one backend per model name under a per-model lock.

    Model weights stay resident for the life of the worker process, so the
    first request pays the cold-start and subsequent requests reuse VRAM.
    A global inference lock serializes GPU forward passes to prevent CUDA
    OOM and shared-state races (e.g. YOLO-E set_classes).
    """

    def __init__(self, settings: WorkerSettings, backends: Optional[Mapping[str, Any]] = None):
        self.settings = settings
        self._provided = dict(backends or {})
        self._loaded: Dict[str, Any] = {}
        self._load_locks: Dict[str, threading.Lock] = {}
        self._guard = threading.Lock()
        try:
            concurrency = int(getattr(settings, "gpu_concurrency", 1) or 1)
        except (TypeError, ValueError):
            concurrency = 1
        self.gpu_concurrency = max(
            1, min(MAX_GPU_CONCURRENCY, concurrency)
        )
        # A bounded semaphore with default 1 behaves like the original GPU
        # lock. Higher values are opt-in via WORKER_GPU_CONCURRENCY for
        # controlled concurrency experiments and require enough VRAM.
        self.inference_slot = threading.BoundedSemaphore(self.gpu_concurrency)

    def loaded_models(self) -> List[str]:
        return sorted(self._loaded)

    def _lock_for(self, name: str) -> threading.Lock:
        with self._guard:
            return self._load_locks.setdefault(name, threading.Lock())

    def get(self, name: str):
        if name in self._loaded:
            return self._loaded[name]
        with self._lock_for(name):
            if name in self._loaded:
                return self._loaded[name]
            backend = self._provided.get(name)
            if backend is None:
                backend = self._build_real(name)
                self._provided[name] = backend
            self._loaded[name] = backend
            return backend

    def _build_real(self, name: str):
        if name == "grounding_dino":
            return _TransformersGroundingDINO(self.settings)
        if name == "mobile_sam":
            return _UltralyticsMobileSAM(self.settings)
        if name == "yoloe":
            return _UltralyticsYOLOE(self.settings)
        raise ApiError(500, "unknown_model", f"No backend for {name!r}")


# --------------------------------------------------------------------------
# Standalone geometry helpers
# --------------------------------------------------------------------------
def _clamp(value: float, high: float) -> float:
    return max(0.0, min(float(high), float(value)))


def _clamp_box(box, width: int, height: int) -> Optional[List[float]]:
    if not isinstance(box, (list, tuple)) or len(box) < 4:
        return None
    try:
        x1, y1, x2, y2 = (float(v) for v in box[:4])
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        return None
    low_x, high_x = sorted((x1, x2))
    low_y, high_y = sorted((y1, y2))
    x1 = _clamp(low_x, width)
    x2 = _clamp(high_x, width)
    y1 = _clamp(low_y, height)
    y2 = _clamp(high_y, height)
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def _clamp_points(points, width: int, height: int) -> Optional[List[List[float]]]:
    if not isinstance(points, (list, tuple)):
        return None
    result: List[List[float]] = []
    for point in points:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            return None
        try:
            x, y = float(point[0]), float(point[1])
        except (TypeError, ValueError):
            return None
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        result.append([_clamp(x, width), _clamp(y, height)])
    return result


def _polygon_area(points: Sequence[Sequence[float]]) -> float:
    if len(points) < 3:
        return 0.0
    total = 0.0
    count = len(points)
    for index in range(count):
        x1, y1 = points[index][0], points[index][1]
        x2, y2 = points[(index + 1) % count][0], points[(index + 1) % count][1]
        total += x1 * y2 - x2 * y1
    return abs(total) / 2.0


def _canonical_oriented_points(corners) -> List[List[float]]:
    """Order four corners so the first edge is the long axis (LabelMe arrow)."""
    if not isinstance(corners, (list, tuple)) or len(corners) != 4:
        return []
    points = []
    for corner in corners:
        try:
            points.append((float(corner[0]), float(corner[1])))
        except (TypeError, ValueError, IndexError, KeyError):
            return []
    if not all(math.isfinite(c) for point in points for c in point):
        return []
    cx = sum(p[0] for p in points) / 4.0
    cy = sum(p[1] for p in points) / 4.0
    ring = sorted(points, key=lambda p: math.atan2(p[1] - cy, p[0] - cx))

    edges = []
    for index in range(4):
        ax, ay = ring[index]
        bx, by = ring[(index + 1) % 4]
        edges.append((bx - ax, by - ay, math.hypot(bx - ax, by - ay)))
    longest_length = max(edge[2] for edge in edges)
    equally_long = longest_length / 1.02

    def score(edge):
        dx, dy, length = edge
        return (
            length >= equally_long,
            dx > 1e-6,
            abs(dx) <= 1e-6 and dy > 0,
            length,
        )

    start = max(range(4), key=lambda index: score(edges[index]))
    ordered = ring[start:] + ring[:start]
    return [[float(x), float(y)] for x, y in ordered]


def _normalize_polygon(points, width, height):
    clamped = _clamp_points(points, width, height)
    if not clamped or len(clamped) < 3 or _polygon_area(clamped) <= 0.0:
        return None
    return clamped


def _normalize_oriented(points, width, height):
    clamped = _clamp_points(points, width, height)
    if not clamped or len(clamped) != 4:
        return None
    ordered = _canonical_oriented_points(clamped)
    if not ordered or _polygon_area(ordered) <= 0.0:
        return None
    return ordered


def _normalize_rectangle(points, width, height):
    clamped = _clamp_points(points, width, height)
    if not clamped or len(clamped) != 2:
        return None
    (x1, y1), (x2, y2) = clamped
    x1, x2 = min(x1, x2), max(x1, x2)
    y1, y2 = min(y1, y2), max(y1, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    return [[x1, y1], [x2, y2]]


# --------------------------------------------------------------------------
# Request validation helpers
# --------------------------------------------------------------------------
def _finite_float(value, name: str, low: Optional[float] = None,
                  high: Optional[float] = None) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ApiError(422, "invalid_field", f"{name} must be a number.")
    if not math.isfinite(number):
        raise ApiError(422, "invalid_field", f"{name} must be finite.")
    if low is not None and number < low:
        raise ApiError(422, "invalid_field", f"{name} must be >= {low}.")
    if high is not None and number > high:
        raise ApiError(422, "invalid_field", f"{name} must be <= {high}.")
    return number


def _json_list(raw: str, name: str) -> list:
    try:
        data = json.loads(raw or "[]")
    except (TypeError, ValueError):
        raise ApiError(422, "invalid_field", f"{name} must be valid JSON.")
    if not isinstance(data, list):
        raise ApiError(422, "invalid_field", f"{name} must be a JSON list.")
    return data


def _parse_prompts(raw: str) -> List[str]:
    data = _json_list(raw, "prompts")
    prompts = []
    for item in data:
        if not isinstance(item, str):
            raise ApiError(422, "invalid_field", "Prompts must be strings.")
        text = item.strip()
        if text:
            prompts.append(text)
    if not prompts:
        raise ApiError(422, "invalid_field", "At least one prompt is required.")
    if len(prompts) > MAX_PROMPTS:
        raise ApiError(422, "invalid_field", f"At most {MAX_PROMPTS} prompts allowed.")
    return prompts


def _parse_boxes(raw: str) -> List[List[float]]:
    data = _json_list(raw, "boxes")
    if len(data) > MAX_BOXES:
        raise ApiError(422, "invalid_field", f"At most {MAX_BOXES} boxes allowed.")
    boxes: List[List[float]] = []
    for index, item in enumerate(data):
        if not isinstance(item, (list, tuple)) or len(item) != 4:
            raise ApiError(422, "invalid_field", f"Box {index} must be [x1, y1, x2, y2].")
        values = []
        for value in item:
            if isinstance(value, bool):
                raise ApiError(422, "invalid_field", f"Box {index} must be numeric.")
            try:
                number = float(value)
            except (TypeError, ValueError):
                raise ApiError(422, "invalid_field", f"Box {index} must be numeric.")
            if not math.isfinite(number):
                raise ApiError(422, "invalid_field", f"Box {index} must be finite.")
            values.append(number)
        boxes.append(values)
    return boxes


def _parse_labels(raw: str) -> List[str]:
    data = _json_list(raw, "labels")
    labels = []
    for item in data:
        if not isinstance(item, str):
            raise ApiError(422, "invalid_field", "Labels must be strings.")
        labels.append(item.strip())
    return labels


def _parse_batch_manifest(raw: str,
                          max_items: int = MAX_BATCH_SIZE) -> List[Tuple[str, Mapping]]:
    """Validate a batch manifest: a bounded list of items with unique ids."""
    data = _json_list(raw, "items")
    if not data:
        raise ApiError(422, "invalid_field", "items must not be empty.")
    if len(data) > max_items:
        raise ApiError(
            422, "batch_too_large",
            f"At most {max_items} items are allowed per batch.",
        )
    entries: List[Tuple[str, Mapping]] = []
    seen_ids = set()
    for index, item in enumerate(data):
        if not isinstance(item, Mapping):
            raise ApiError(
                422, "invalid_field", f"Item {index} must be a JSON object."
            )
        request_id = item.get("request_id")
        if not isinstance(request_id, str) or not request_id.strip():
            raise ApiError(
                422, "invalid_field",
                f"Item {index} must include a non-empty request_id.",
            )
        request_id = request_id.strip()
        if request_id in seen_ids:
            raise ApiError(
                422, "invalid_field",
                f"Duplicate request_id {request_id!r} in batch.",
            )
        seen_ids.add(request_id)
        entries.append((request_id, item))
    return entries


def _batch_item_prompts(item: Mapping) -> List[str]:
    if "prompts" not in item:
        raise ApiError(422, "invalid_field", "Item is missing prompts.")
    return _parse_prompts(json.dumps(item.get("prompts")))


def _batch_item_boxes(item: Mapping) -> List[List[float]]:
    if "boxes" not in item:
        raise ApiError(422, "invalid_field", "Item is missing boxes.")
    return _parse_boxes(json.dumps(item.get("boxes")))


def _batch_item_labels(item: Mapping) -> List[str]:
    if "labels" not in item:
        return []
    return _parse_labels(json.dumps(item.get("labels")))


def _batch_item_model_name(item: Mapping) -> str:
    model_name = item.get("model_name")
    if not isinstance(model_name, str):
        raise ApiError(422, "invalid_field", "model_name must be a string.")
    if (
        not model_name
        or Path(model_name).name != model_name
        or not model_name.endswith(".pt")
        or ".." in model_name
    ):
        raise ApiError(
            422, "invalid_field",
            "model_name must be a simple .pt filename.",
        )
    return model_name


def _batch_item_use_amp(item: Mapping) -> bool:
    value = item.get("use_amp", False)
    if not isinstance(value, bool):
        raise ApiError(422, "invalid_field", "use_amp must be a boolean.")
    return value


def _invoke_backend(fn, *args, use_amp: bool = False, **kwargs):
    """Call a backend function, passing ``use_amp`` only if it supports it."""
    if use_amp:
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            params = {}
        if "use_amp" in params:
            return fn(*args, use_amp=True, **kwargs)
    return fn(*args, **kwargs)


async def _read_image(upload: UploadFile, settings: WorkerSettings):
    """Read and validate an uploaded image without touching disk."""
    data = await upload.read(settings.max_upload_bytes + 1)
    if len(data) > settings.max_upload_bytes:
        raise ApiError(
            413, "payload_too_large",
            f"Upload exceeds {settings.max_upload_bytes} bytes.",
        )
    if not data:
        raise ApiError(422, "invalid_image", "Empty image upload.")
    try:
        with Image.open(io.BytesIO(data)) as source:
            image = source.convert("RGB")
            image.load()
    except Exception:
        raise ApiError(422, "invalid_image", "Upload is not a readable image.")
    finally:
        data = None
    width, height = image.size
    if width < 1 or height < 1 or width * height > settings.max_pixels:
        image.close()
        raise ApiError(
            413, "image_too_large",
            f"Image exceeds {settings.max_pixels} pixels.",
        )
    return image, width, height


# --------------------------------------------------------------------------
# Real model backends (lazy imports: importing this module stays cheap)
# --------------------------------------------------------------------------
class _TransformersGroundingDINO:
    """Grounding DINO text-prompt detector backed by transformers."""

    MODEL_ID = "IDEA-Research/grounding-dino-tiny"

    def __init__(self, settings: WorkerSettings):
        self.settings = settings
        self._processor = None
        self._model = None
        self._device = "cpu"
        self._load_lock = threading.Lock()

    def _ensure(self):
        if self._model is not None:
            return self._model
        with self._load_lock:
            if self._model is not None:
                return self._model
            import torch
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

            device = self.settings.device
            self._processor = AutoProcessor.from_pretrained(self.MODEL_ID)
            self._model = AutoModelForZeroShotObjectDetection.from_pretrained(
                self.MODEL_ID
            )
            if device.startswith("cuda") and torch.cuda.is_available():
                self._model.to(device)
                self._device = device
            self._model.eval()
            return self._model

    def _parse_result(self, result, folded: Dict[str, str],
                      ordered: List[str]) -> List[Dict]:
        detections = []
        boxes = result.get("boxes")
        if boxes is None or len(boxes) == 0:
            return detections
        score_list = (
            result.get("scores").cpu().tolist()
            if result.get("scores") is not None
            else [1.0] * len(boxes)
        )
        labels = list(result.get("text_labels") or result.get("labels") or [])
        for index, box in enumerate(boxes.cpu().tolist()):
            raw = str(labels[index] if index < len(labels) else "").strip()
            label = raw
            low = raw.lower()
            if low in folded:
                label = folded[low]
            else:
                for prompt in ordered:
                    if prompt.lower() in low:
                        label = prompt
                        break
            score = (
                float(score_list[index])
                if index < len(score_list) else 1.0
            )
            detections.append({
                "label": label or ordered[0],
                "score": max(0.0, min(1.0, score)),
                "box": [float(v) for v in box],
            })
        return detections

    def detect_batch(self, images: List[Image.Image], prompts: List[str],
                     threshold: float, use_amp: bool = False) -> List[List[Dict]]:
        """Run one forward pass over several images sharing prompts."""
        import torch

        if not images:
            return []
        model = self._ensure()
        folded = {p.strip().lower(): p.strip() for p in prompts if p.strip()}
        if not folded:
            return [[] for _ in images]
        ordered = list(folded.values())
        text = " ".join(f"{key}." for key in folded)
        texts = [text] * len(images)
        inputs = self._processor(
            images=images, text=texts, return_tensors="pt", padding=True,
        )
        inputs = {
            key: value.to(self._device) if hasattr(value, "to") else value
            for key, value in inputs.items()
        }
        amp_enabled = bool(
            use_amp and str(self._device).startswith("cuda")
            and torch.cuda.is_available()
        )
        with torch.inference_mode():
            with torch.autocast(
                device_type="cuda", dtype=torch.float16,
                enabled=amp_enabled,
            ):
                outputs = model(**inputs)
        results = self._processor.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            threshold=threshold,
            text_threshold=0.25,
            target_sizes=[(image.height, image.width) for image in images],
        )
        return [
            self._parse_result(result, folded, ordered)
            for result in results
        ]

    def detect(self, image: Image.Image, prompts: List[str], threshold: float,
               use_amp: bool = False):
        return self.detect_batch(
            [image], prompts, threshold, use_amp=use_amp,
        )[0]


class _UltralyticsMobileSAM:
    """MobileSAM mask predictor backed by Ultralytics."""

    def __init__(self, settings: WorkerSettings):
        self.settings = settings
        self._model = None
        self._device = 0 if settings.device.startswith("cuda") else "cpu"
        self._load_lock = threading.Lock()

    def _ensure(self):
        if self._model is not None:
            return self._model
        with self._load_lock:
            if self._model is not None:
                return self._model
            from ultralytics import SAM

            model_path = Path(self.settings.models_dir) / "mobile_sam.pt"
            model_path.parent.mkdir(parents=True, exist_ok=True)
            self._model = SAM(str(model_path))
            return self._model

    def _predict(self, image, boxes, use_amp: bool = False):
        import numpy as np

        model = self._ensure()
        array = np.array(image)
        return model.predict(
            source=array, bboxes=[list(b) for b in boxes],
            device=self._device, conf=0.0, verbose=False,
            half=bool(use_amp and self._device != "cpu"),
        )

    def segment(self, image: Image.Image, boxes: List[List[float]],
                labels: List[str], min_score: float, mode: str,
                use_amp: bool = False):
        import numpy as np

        if not boxes:
            return []
        results = self._predict(image, boxes, use_amp=use_amp)
        masks = getattr(results[0], "masks", None) if results else None
        if masks is None or len(masks) == 0:
            return []
        conf = getattr(masks, "conf", None)
        scores = conf.cpu().numpy().tolist() if conf is not None else [1.0] * len(masks)
        arrays = masks.data.cpu().numpy()
        output = []
        for index in range(min(len(boxes), len(arrays), len(scores))):
            score = float(scores[index])
            if min_score > 0 and score < min_score:
                continue
            mask = (arrays[index] > 0.5).astype(np.uint8)
            if mode == "oriented":
                corners = _mask_oriented_points(mask)
                if corners:
                    output.append({
                        "index": index,
                        "label": labels[index] if index < len(labels) else "",
                        "score": max(0.0, min(1.0, score)),
                        "points": corners,
                    })
                continue
            polygon = _mask_polygon(mask)
            if polygon:
                output.append({
                    "index": index,
                    "label": labels[index] if index < len(labels) else "",
                    "score": max(0.0, min(1.0, score)),
                    "points": polygon,
                })
        return output


def _mask_polygon(mask) -> List[List[float]]:
    import cv2

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 16.0:
        return []
    epsilon = 0.002 * cv2.arcLength(contour, True)
    simplified = cv2.approxPolyDP(contour, epsilon, True)
    points = [[float(p[0][0]), float(p[0][1])] for p in simplified]
    return points if len(points) >= 3 else []


def _mask_oriented_points(mask) -> List[List[float]]:
    import cv2

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 16.0:
        return []
    corners = cv2.boxPoints(cv2.minAreaRect(contour))
    return [[float(x), float(y)] for x, y in corners]


class _UltralyticsYOLOE:
    """YOLO-E text-prompt predictor backed by Ultralytics."""

    def __init__(self, settings: WorkerSettings):
        self.settings = settings
        self._model = None
        self._model_name = None
        self._device = 0 if settings.device.startswith("cuda") else "cpu"
        self._classes: List[str] = []
        self._load_lock = threading.Lock()

    def _ensure(self, model_name: str):
        if self._model is not None and self._model_name == model_name:
            return self._model
        with self._load_lock:
            if self._model is not None and self._model_name == model_name:
                return self._model
            from ultralytics import YOLOE

            model_path = Path(self.settings.models_dir) / model_name
            model_path.parent.mkdir(parents=True, exist_ok=True)
            self._model = YOLOE(str(model_path))
            self._model_name = model_name
            self._classes = []
            return self._model

    def _shapes_from_result(self, result, output: str) -> List[Dict]:
        shapes = []
        boxes = getattr(result, "boxes", None)
        masks = getattr(result, "masks", None)
        classes = boxes.cls.cpu().numpy().tolist() if boxes is not None else []
        xyxy = boxes.xyxy.cpu().numpy().tolist() if boxes is not None else []
        polygons = masks.xy if masks is not None else None

        def label_for(index: int) -> str:
            cls_id = int(classes[index]) if index < len(classes) else -1
            return self._classes[cls_id] if 0 <= cls_id < len(self._classes) else "object"

        if output == "polygon" and polygons:
            for index, polygon in enumerate(polygons):
                points = [[float(p[0]), float(p[1])] for p in polygon]
                if len(points) >= 3:
                    shapes.append({
                        "label": label_for(index), "shape_type": "polygon",
                        "points": points,
                    })
            if shapes:
                return shapes
        for index, box in enumerate(xyxy):
            shapes.append({
                "label": label_for(index), "shape_type": "rectangle",
                "points": [[float(box[0]), float(box[1])],
                           [float(box[2]), float(box[3])]],
            })
        return shapes

    def predict_batch(self, images: List[Image.Image], model_name: str,
                      prompts: List[str], conf: float, iou: float,
                      output: str, use_amp: bool = False) -> List[List[Dict]]:
        """Run one YOLO-E predict call over images sharing model and prompts."""
        import numpy as np

        if not images:
            return []
        model = self._ensure(model_name)
        if self._classes != prompts:
            model.set_classes(prompts)
            self._classes = list(prompts)
        results = model.predict(
            source=[np.array(image) for image in images],
            conf=conf, iou=iou, device=self._device, verbose=False,
            half=bool(use_amp and self._device != "cpu"),
        )
        return [
            self._shapes_from_result(result, output)
            for result in (results or [])
        ]

    def predict(self, image: Image.Image, model_name: str, prompts: List[str],
                conf: float, iou: float, output: str,
                use_amp: bool = False):
        return self.predict_batch(
            [image], model_name, prompts, conf, iou, output,
            use_amp=use_amp,
        )[0]


# --------------------------------------------------------------------------
# App factory
# --------------------------------------------------------------------------
def create_app(settings: Optional[WorkerSettings] = None,
               backends: Optional[Mapping[str, Any]] = None) -> FastAPI:
    """Create the FastAPI worker app.

    ``backends`` lets tests inject fakes for ``grounding_dino``,
    ``mobile_sam`` and ``yoloe``; production builds the real backends lazily.
    """
    settings = settings or settings_from_env()
    registry = ModelRegistry(settings, backends)
    app = FastAPI(title="AnnotationEngine Remote Worker", docs_url=None,
                  redoc_url=None, openapi_url=None)
    app.state.settings = settings
    app.state.registry = registry

    if not settings.gpu_name:
        name, vram = _detect_gpu()
        settings.gpu_name = name
        settings.vram_gb = vram

    # ---------------------------------------------------------- error shape
    @app.exception_handler(ApiError)
    async def _api_error(request: Request, exc: ApiError):
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"code": exc.code, "message": exc.message}},
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError):
        return JSONResponse(
            status_code=422,
            content={"error": {
                "code": "invalid_request",
                "message": "Request fields are missing or invalid.",
            }},
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(request: Request, exc: StarletteHTTPException):
        codes = {
            401: "unauthorized", 403: "forbidden", 404: "not_found",
            405: "method_not_allowed", 413: "payload_too_large",
            415: "unsupported_media_type", 422: "invalid_request",
        }
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {
                "code": codes.get(exc.status_code, "http_error"),
                "message": str(exc.detail or "Request failed."),
            }},
        )

    @app.exception_handler(Exception)
    async def _unhandled_error(request: Request, exc: Exception):
        # Never echo request bodies (images/form data) into logs or responses.
        logger.exception("Unhandled worker error on %s", request.url.path)
        return JSONResponse(
            status_code=500,
            content={"error": {
                "code": "internal_error",
                "message": "Worker inference failed.",
            }},
        )

    def _is_localhost(request: Request) -> bool:
        host = request.client.host if request.client else ""
        return host in ("127.0.0.1", "::1", "localhost", "testclient")

    def require_auth(request: Request,
                     authorization: str = Header(default="")) -> None:
        if settings.token:
            expected = f"Bearer {settings.token}"
            if not authorization or not hmac.compare_digest(
                authorization, expected
            ):
                raise ApiError(401, "unauthorized", "Invalid or missing bearer token.")
            return
        if settings.allow_anonymous_localhost and _is_localhost(request):
            return
        if not settings.token:
            raise ApiError(
                403, "token_not_configured",
                "Worker token is not configured and anonymous access is off.",
            )
        raise ApiError(401, "unauthorized", "Invalid or missing bearer token.")

    # ---------------------------------------------------------- per-model work
    def _error_item(request_id, code, message):
        return {
            "request_id": request_id,
            "status": "error",
            "error": {"code": code, "message": message},
        }

    def _convert_grounding_dino(raw, width, height):
        detections = []
        for item in raw or []:
            if not isinstance(item, Mapping):
                continue
            label = item.get("label")
            if label is None or str(label).strip() == "":
                continue
            box = _clamp_box(item.get("box"), width, height)
            if box is None:
                continue
            try:
                score = float(item.get("score", 0.0))
            except (TypeError, ValueError):
                score = 0.0
            if not math.isfinite(score):
                score = 0.0
            detections.append({
                "label": str(label).strip(),
                "score": max(0.0, min(1.0, score)),
                "box": box,
            })
        return detections

    def _run_grounding_dino(img, width, height, prompt_list, threshold_value,
                            use_amp=False):
        started = time.perf_counter()
        backend = registry.get("grounding_dino")
        with registry.inference_slot:
            raw = _invoke_backend(
                backend.detect, img, prompt_list, threshold_value,
                use_amp=use_amp,
            )
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return {
            "detections": _convert_grounding_dino(raw, width, height),
            "image_size": [width, height],
            "inference_ms": elapsed_ms,
        }

    def _run_grounding_dino_batch(valid_items):
        """Run homogeneous items via the model's batch API when available.

        Items sharing prompts and threshold are sent in one backend call under
        the GPU lock. Any batch-level failure falls back to per-item calls so
        a single bad image cannot fail the whole group.
        """
        results: Dict[int, Dict] = {}
        groups: Dict[Tuple, List[Dict]] = {}
        for item in valid_items:
            key = (
                tuple(item["prompts"]), item["threshold"],
                bool(item.get("use_amp")),
            )
            groups.setdefault(key, []).append(item)
        for (prompts_tuple, threshold_value, use_amp_value), group in groups.items():
            backend = registry.get("grounding_dino")
            batch_fn = getattr(backend, "detect_batch", None)
            if len(group) > 1 and callable(batch_fn):
                try:
                    started = time.perf_counter()
                    with registry.inference_slot:
                        raws = _invoke_backend(
                            batch_fn, [entry["img"] for entry in group],
                            list(prompts_tuple), threshold_value,
                            use_amp=use_amp_value,
                        )
                    elapsed_ms = (
                        time.perf_counter() - started
                    ) * 1000.0
                    if not isinstance(raws, list) or len(raws) != len(group):
                        raise ValueError(
                            "batch backend returned the wrong result count"
                        )
                    converted = []
                    for entry, raw in zip(group, raws):
                        if not isinstance(raw, list):
                            raise ValueError(
                                "batch backend returned a non-list result"
                            )
                        converted.append(_convert_grounding_dino(
                            raw, entry["width"], entry["height"],
                        ))
                    per_item_ms = round(elapsed_ms / len(group), 2)
                    for entry, detections in zip(group, converted):
                        results[entry["index"]] = {
                            "request_id": entry["request_id"],
                            "status": "ok",
                            "detections": detections,
                            "image_size": [
                                entry["width"], entry["height"],
                            ],
                            "inference_ms": per_item_ms,
                        }
                    continue
                except Exception:
                    logger.warning(
                        "Batched Grounding DINO failed; falling back to "
                        "per-item inference", exc_info=True,
                    )
            for entry in group:
                try:
                    result = _run_grounding_dino(
                        entry["img"], entry["width"], entry["height"],
                        entry["prompts"], entry["threshold"],
                        use_amp=entry.get("use_amp", False),
                    )
                    results[entry["index"]] = {
                        "request_id": entry["request_id"],
                        "status": "ok",
                        **result,
                    }
                except Exception:
                    logger.exception(
                        "Grounding DINO failed for batch item %s",
                        entry["request_id"],
                    )
                    results[entry["index"]] = _error_item(
                        entry["request_id"], "inference_failed",
                        "Worker inference failed for this item.",
                    )
        return results

    def _run_mobile_sam(img, width, height, box_list, label_list,
                        score_floor, mode, use_amp=False):
        usable = []
        skipped = []
        for index, box in enumerate(box_list):
            clamped = _clamp_box(box, width, height)
            if clamped is None:
                skipped.append(index)
                continue
            usable.append((index, clamped))
        started = time.perf_counter()
        results: List[Dict] = []
        if usable:
            backend = registry.get("mobile_sam")
            with registry.inference_slot:
                raw = _invoke_backend(
                    backend.segment,
                    img,
                    [box for _i, box in usable],
                    [label_list[i] if i < len(label_list) else ""
                     for i, _b in usable],
                    score_floor,
                    mode,
                    use_amp=use_amp,
                )
            for item in raw or []:
                if not isinstance(item, Mapping):
                    continue
                slot = item.get("index")
                if not isinstance(slot, int) or not 0 <= slot < len(usable):
                    continue
                original_index = usable[slot][0]
                points = (
                    _normalize_oriented(item.get("points"), width, height)
                    if mode == "oriented"
                    else _normalize_polygon(item.get("points"), width, height)
                )
                if points is None:
                    skipped.append(original_index)
                    continue
                try:
                    score = float(item.get("score", 1.0))
                except (TypeError, ValueError):
                    score = 1.0
                results.append({
                    "index": original_index,
                    "label": str(item.get("label") or ""),
                    "score": max(0.0, min(1.0, score))
                    if math.isfinite(score) else 0.0,
                    "points": points,
                })
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        results.sort(key=lambda item: item["index"])
        return {
            "results": results,
            "skipped": sorted(set(skipped)),
            "image_size": [width, height],
            "inference_ms": elapsed_ms,
        }

    def _run_prompt_obb(img, width, height, prompt_list, threshold_value,
                        mask_floor, fallback_box, use_amp=False):
        started = time.perf_counter()
        detector = registry.get("grounding_dino")
        segmenter = registry.get("mobile_sam")
        shapes = []
        fallback_count = 0
        dropped_count = 0
        with registry.inference_slot:
            raw_detections = _invoke_backend(
                detector.detect, img, prompt_list, threshold_value,
                use_amp=use_amp,
            )
            usable = []
            for item in raw_detections or []:
                if not isinstance(item, Mapping):
                    continue
                box = _clamp_box(item.get("box"), width, height)
                if box is None:
                    continue
                raw_label = item.get("label")
                if raw_label is None or not str(raw_label).strip():
                    continue
                label = str(raw_label).strip()
                usable.append((box, label))
            if usable:
                raw_entries = _invoke_backend(
                    segmenter.segment,
                    img,
                    [box for box, _label in usable],
                    [label for _box, label in usable],
                    mask_floor,
                    "oriented",
                    use_amp=use_amp,
                ) or []
                produced = {}
                for entry in raw_entries:
                    if not isinstance(entry, Mapping):
                        continue
                    slot = entry.get("index")
                    if not isinstance(slot, int) or not 0 <= slot < len(usable):
                        continue
                    corners = _normalize_oriented(
                        entry.get("points"), width, height,
                    )
                    if corners is None:
                        continue
                    label = str(entry.get("label") or usable[slot][1])
                    produced[slot] = (label, corners)
                for slot, (box, label) in enumerate(usable):
                    if slot in produced:
                        lab, corners = produced[slot]
                        shapes.append({
                            "label": lab,
                            "shape_type": "oriented_rectangle",
                            "points": corners,
                        })
                    elif fallback_box:
                        shapes.append({
                            "label": label,
                            "shape_type": "rectangle",
                            "points": [[box[0], box[1]], [box[2], box[3]]],
                        })
                        fallback_count += 1
                    else:
                        dropped_count += 1
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return {
            "shapes": shapes,
            "fallback_count": fallback_count,
            "dropped_count": dropped_count,
            "image_size": [width, height],
            "inference_ms": elapsed_ms,
        }

    def _convert_yoloe_shapes(raw, width, height, output):
        shapes = []
        for item in raw or []:
            if not isinstance(item, Mapping):
                continue
            shape_type = str(item.get("shape_type") or output)
            if shape_type not in ("polygon", "rectangle"):
                continue
            label = str(item.get("label") or "object").strip() or "object"
            if shape_type == "polygon":
                points = _normalize_polygon(item.get("points"), width, height)
            else:
                points = _normalize_rectangle(item.get("points"), width, height)
            if points is None:
                continue
            shapes.append({
                "label": label, "shape_type": shape_type, "points": points,
            })
        return shapes

    def _run_yoloe(img, width, height, model_name, prompt_list, conf_value,
                   iou_value, output, use_amp=False):
        started = time.perf_counter()
        backend = registry.get("yoloe")
        with registry.inference_slot:
            raw = _invoke_backend(
                backend.predict,
                img, model_name, prompt_list, conf_value, iou_value, output,
                use_amp=use_amp,
            )
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return {
            "shapes": _convert_yoloe_shapes(raw, width, height, output),
            "image_size": [width, height],
            "inference_ms": elapsed_ms,
        }

    def _run_yoloe_batch(valid_items):
        """Run homogeneous YOLO-E items via batch predict when available."""
        results: Dict[int, Dict] = {}
        groups: Dict[Tuple, List[Dict]] = {}
        for item in valid_items:
            key = (
                item["model_name"], tuple(item["prompts"]), item["conf"],
                item["iou"], item["output"], bool(item.get("use_amp")),
            )
            groups.setdefault(key, []).append(item)
        for (model_name, prompts_tuple, conf_value, iou_value,
             output, use_amp_value), group in groups.items():
            backend = registry.get("yoloe")
            batch_fn = getattr(backend, "predict_batch", None)
            if len(group) > 1 and callable(batch_fn):
                try:
                    started = time.perf_counter()
                    with registry.inference_slot:
                        raws = _invoke_backend(
                            batch_fn, [entry["img"] for entry in group],
                            model_name, list(prompts_tuple),
                            conf_value, iou_value, output,
                            use_amp=use_amp_value,
                        )
                    elapsed_ms = (
                        time.perf_counter() - started
                    ) * 1000.0
                    if not isinstance(raws, list) or len(raws) != len(group):
                        raise ValueError(
                            "batch backend returned the wrong result count"
                        )
                    converted = []
                    for entry, raw in zip(group, raws):
                        if not isinstance(raw, list):
                            raise ValueError(
                                "batch backend returned a non-list result"
                            )
                        converted.append(_convert_yoloe_shapes(
                            raw, entry["width"], entry["height"], output,
                        ))
                    per_item_ms = round(elapsed_ms / len(group), 2)
                    for entry, shapes in zip(group, converted):
                        results[entry["index"]] = {
                            "request_id": entry["request_id"],
                            "status": "ok",
                            "shapes": shapes,
                            "image_size": [
                                entry["width"], entry["height"],
                            ],
                            "inference_ms": per_item_ms,
                        }
                    continue
                except Exception:
                    logger.warning(
                        "Batched YOLO-E failed; falling back to per-item "
                        "inference", exc_info=True,
                    )
            for entry in group:
                try:
                    result = _run_yoloe(
                        entry["img"], entry["width"], entry["height"],
                        entry["model_name"], entry["prompts"],
                        entry["conf"], entry["iou"], entry["output"],
                        use_amp=entry.get("use_amp", False),
                    )
                    results[entry["index"]] = {
                        "request_id": entry["request_id"],
                        "status": "ok",
                        **result,
                    }
                except Exception:
                    logger.exception(
                        "YOLO-E failed for batch item %s", entry["request_id"],
                    )
                    results[entry["index"]] = _error_item(
                        entry["request_id"], "inference_failed",
                        "Worker inference failed for this item.",
                    )
        return results

    # ---------------------------------------------------------- endpoints
    @app.get("/health")
    def health(request: Request, _: None = Depends(require_auth)):
        return {
            "status": "ok",
            "api_version": API_VERSION,
            "device": settings.device,
            "gpu_name": settings.gpu_name,
            "vram_gb": settings.vram_gb,
            "gpu_concurrency": registry.gpu_concurrency,
            "loaded_models": registry.loaded_models(),
        }

    @app.post("/v1/grounding-dino/detect")
    async def grounding_dino_detect(
        request: Request,
        image: UploadFile = File(...),
        prompts: str = Form(...),
        threshold: float = Form(0.3),
        use_amp: bool = Form(False),
        _: None = Depends(require_auth),
    ):
        prompt_list = _parse_prompts(prompts)
        threshold_value = _finite_float(threshold, "threshold", 0.0, 1.0)
        img, width, height = await _read_image(image, settings)
        try:
            result = _run_grounding_dino(
                img, width, height, prompt_list, threshold_value,
                use_amp=use_amp,
            )
        finally:
            img.close()
        return {"api_version": API_VERSION, **result}

    @app.post("/v1/grounding-dino/detect-batch")
    async def grounding_dino_detect_batch(
        request: Request,
        images: List[UploadFile] = File(...),
        items: str = Form(...),
        _: None = Depends(require_auth),
    ):
        entries = _parse_batch_manifest(items)
        if len(images) != len(entries):
            raise ApiError(
                422, "invalid_field",
                "images and items must have the same number of entries.",
            )
        results_by_index: Dict[int, Dict] = {}
        valid_items: List[Dict] = []
        opened_images: List[Image.Image] = []
        batch_started = time.perf_counter()
        try:
            for index, (upload, (request_id, item)) in enumerate(
                zip(images, entries)
            ):
                try:
                    prompt_list = _batch_item_prompts(item)
                    threshold_value = _finite_float(
                        item.get("threshold", 0.3), "threshold", 0.0, 1.0,
                    )
                    use_amp_value = _batch_item_use_amp(item)
                    img, width, height = await _read_image(upload, settings)
                    opened_images.append(img)
                    valid_items.append({
                        "index": index,
                        "request_id": request_id,
                        "img": img,
                        "width": width,
                        "height": height,
                        "prompts": prompt_list,
                        "threshold": threshold_value,
                        "use_amp": use_amp_value,
                    })
                except ApiError as exc:
                    results_by_index[index] = _error_item(
                        request_id, exc.code, exc.message,
                    )
                except Exception:
                    logger.exception(
                        "Batch Grounding DINO rejected item %s", request_id,
                    )
                    results_by_index[index] = _error_item(
                        request_id, "inference_failed",
                        "Worker inference failed for this item.",
                    )
            results_by_index.update(
                _run_grounding_dino_batch(valid_items)
            )
            results = [
                results_by_index.get(index) or _error_item(
                    entries[index][0], "inference_failed",
                    "Worker inference failed for this item.",
                )
                for index in range(len(entries))
            ]
        finally:
            for img in opened_images:
                img.close()
        return {
            "api_version": API_VERSION,
            "results": results,
            "batch_inference_ms": round(
                (time.perf_counter() - batch_started) * 1000.0, 2,
            ),
        }

    @app.post("/v1/mobile-sam/segment")
    async def mobile_sam_segment(
        request: Request,
        image: UploadFile = File(...),
        boxes: str = Form(...),
        labels: str = Form("[]"),
        min_score: float = Form(0.0),
        mode: str = Form("polygon"),
        use_amp: bool = Form(False),
        _: None = Depends(require_auth),
    ):
        if mode not in ("polygon", "oriented"):
            raise ApiError(422, "invalid_field", "mode must be polygon or oriented.")
        box_list = _parse_boxes(boxes)
        label_list = _parse_labels(labels)
        score_floor = _finite_float(min_score, "min_score", 0.0, 1.0)
        img, width, height = await _read_image(image, settings)
        try:
            result = _run_mobile_sam(
                img, width, height, box_list, label_list, score_floor, mode,
                use_amp=use_amp,
            )
        finally:
            img.close()
        return {"api_version": API_VERSION, **result}

    @app.post("/v1/mobile-sam/segment-batch")
    async def mobile_sam_segment_batch(
        request: Request,
        images: List[UploadFile] = File(...),
        items: str = Form(...),
        _: None = Depends(require_auth),
    ):
        entries = _parse_batch_manifest(items)
        if len(images) != len(entries):
            raise ApiError(
                422, "invalid_field",
                "images and items must have the same number of entries.",
            )
        results = []
        batch_started = time.perf_counter()
        for upload, (request_id, item) in zip(images, entries):
            try:
                mode = item.get("mode", "polygon")
                if mode not in ("polygon", "oriented"):
                    raise ApiError(
                        422, "invalid_field",
                        "mode must be polygon or oriented.",
                    )
                box_list = _batch_item_boxes(item)
                label_list = _batch_item_labels(item)
                score_floor = _finite_float(
                    item.get("min_score", 0.0), "min_score", 0.0, 1.0,
                )
                use_amp_value = _batch_item_use_amp(item)
                img, width, height = await _read_image(upload, settings)
                try:
                    result = _run_mobile_sam(
                        img, width, height, box_list, label_list,
                        score_floor, mode, use_amp=use_amp_value,
                    )
                finally:
                    img.close()
                results.append({
                    "request_id": request_id, "status": "ok", **result,
                })
            except ApiError as exc:
                results.append({
                    "request_id": request_id,
                    "status": "error",
                    "error": {"code": exc.code, "message": exc.message},
                })
            except Exception:
                logger.exception(
                    "Batch MobileSAM failed for item %s", request_id,
                )
                results.append({
                    "request_id": request_id,
                    "status": "error",
                    "error": {
                        "code": "inference_failed",
                        "message": "Worker inference failed for this item.",
                    },
                })
        return {
            "api_version": API_VERSION,
            "results": results,
            "batch_inference_ms": round(
                (time.perf_counter() - batch_started) * 1000.0, 2,
            ),
        }

    @app.post("/v1/prompt-obb/detect")
    async def prompt_obb_detect(
        request: Request,
        image: UploadFile = File(...),
        prompts: str = Form(...),
        threshold: float = Form(0.3),
        min_mask_score: float = Form(0.0),
        fallback_box: bool = Form(True),
        use_amp: bool = Form(False),
        _: None = Depends(require_auth),
    ):
        prompt_list = _parse_prompts(prompts)
        threshold_value = _finite_float(threshold, "threshold", 0.0, 1.0)
        mask_floor = _finite_float(min_mask_score, "min_mask_score", 0.0, 1.0)
        img, width, height = await _read_image(image, settings)
        try:
            result = _run_prompt_obb(
                img, width, height, prompt_list, threshold_value,
                mask_floor, fallback_box, use_amp=use_amp,
            )
        finally:
            img.close()
        return {"api_version": API_VERSION, **result}

    @app.post("/v1/prompt-obb/detect-batch")
    async def prompt_obb_detect_batch(
        request: Request,
        images: List[UploadFile] = File(...),
        items: str = Form(...),
        _: None = Depends(require_auth),
    ):
        entries = _parse_batch_manifest(items)
        if len(images) != len(entries):
            raise ApiError(
                422, "invalid_field",
                "images and items must have the same number of entries.",
            )
        results = []
        batch_started = time.perf_counter()
        for upload, (request_id, item) in zip(images, entries):
            try:
                prompt_list = _batch_item_prompts(item)
                threshold_value = _finite_float(
                    item.get("threshold", 0.3), "threshold", 0.0, 1.0,
                )
                mask_floor = _finite_float(
                    item.get("min_mask_score", 0.0),
                    "min_mask_score", 0.0, 1.0,
                )
                fallback_box = item.get("fallback_box", True)
                if not isinstance(fallback_box, bool):
                    raise ApiError(
                        422, "invalid_field", "fallback_box must be a boolean."
                    )
                use_amp_value = _batch_item_use_amp(item)
                img, width, height = await _read_image(upload, settings)
                try:
                    result = _run_prompt_obb(
                        img, width, height, prompt_list, threshold_value,
                        mask_floor, fallback_box, use_amp=use_amp_value,
                    )
                finally:
                    img.close()
                results.append({
                    "request_id": request_id, "status": "ok", **result,
                })
            except ApiError as exc:
                results.append({
                    "request_id": request_id,
                    "status": "error",
                    "error": {"code": exc.code, "message": exc.message},
                })
            except Exception:
                logger.exception(
                    "Batch Prompt OBB failed for item %s", request_id,
                )
                results.append({
                    "request_id": request_id,
                    "status": "error",
                    "error": {
                        "code": "inference_failed",
                        "message": "Worker inference failed for this item.",
                    },
                })
        return {
            "api_version": API_VERSION,
            "results": results,
            "batch_inference_ms": round(
                (time.perf_counter() - batch_started) * 1000.0, 2,
            ),
        }

    @app.post("/v1/yoloe/predict")
    async def yoloe_predict(
        request: Request,
        image: UploadFile = File(...),
        model_name: str = Form(...),
        prompts: str = Form(...),
        conf: float = Form(0.25),
        iou: float = Form(0.45),
        output: str = Form("polygon"),
        use_amp: bool = Form(False),
        _: None = Depends(require_auth),
    ):
        if (
            not model_name
            or Path(model_name).name != model_name
            or not model_name.endswith(".pt")
            or ".." in model_name
        ):
            raise ApiError(422, "invalid_field", "model_name must be a simple .pt filename.")
        if output not in ("polygon", "rectangle"):
            raise ApiError(422, "invalid_field", "output must be polygon or rectangle.")
        prompt_list = _parse_prompts(prompts)
        conf_value = _finite_float(conf, "conf", 0.0, 1.0)
        iou_value = _finite_float(iou, "iou", 0.0, 1.0)
        img, width, height = await _read_image(image, settings)
        try:
            result = _run_yoloe(
                img, width, height, model_name, prompt_list,
                conf_value, iou_value, output, use_amp=use_amp,
            )
        finally:
            img.close()
        return {"api_version": API_VERSION, **result}

    @app.post("/v1/yoloe/predict-batch")
    async def yoloe_predict_batch(
        request: Request,
        images: List[UploadFile] = File(...),
        items: str = Form(...),
        _: None = Depends(require_auth),
    ):
        entries = _parse_batch_manifest(items)
        if len(images) != len(entries):
            raise ApiError(
                422, "invalid_field",
                "images and items must have the same number of entries.",
            )
        results_by_index: Dict[int, Dict] = {}
        valid_items: List[Dict] = []
        opened_images: List[Image.Image] = []
        batch_started = time.perf_counter()
        try:
            for index, (upload, (request_id, item)) in enumerate(
                zip(images, entries)
            ):
                try:
                    model_name = _batch_item_model_name(item)
                    output = item.get("output", "polygon")
                    if output not in ("polygon", "rectangle"):
                        raise ApiError(
                            422, "invalid_field",
                            "output must be polygon or rectangle.",
                        )
                    prompt_list = _batch_item_prompts(item)
                    conf_value = _finite_float(
                        item.get("conf", 0.25), "conf", 0.0, 1.0,
                    )
                    iou_value = _finite_float(
                        item.get("iou", 0.45), "iou", 0.0, 1.0,
                    )
                    use_amp_value = _batch_item_use_amp(item)
                    img, width, height = await _read_image(upload, settings)
                    opened_images.append(img)
                    valid_items.append({
                        "index": index,
                        "request_id": request_id,
                        "img": img,
                        "width": width,
                        "height": height,
                        "model_name": model_name,
                        "prompts": prompt_list,
                        "conf": conf_value,
                        "iou": iou_value,
                        "output": output,
                        "use_amp": use_amp_value,
                    })
                except ApiError as exc:
                    results_by_index[index] = _error_item(
                        request_id, exc.code, exc.message,
                    )
                except Exception:
                    logger.exception(
                        "Batch YOLO-E rejected item %s", request_id,
                    )
                    results_by_index[index] = _error_item(
                        request_id, "inference_failed",
                        "Worker inference failed for this item.",
                    )
            results_by_index.update(_run_yoloe_batch(valid_items))
            results = [
                results_by_index.get(index) or _error_item(
                    entries[index][0], "inference_failed",
                    "Worker inference failed for this item.",
                )
                for index in range(len(entries))
            ]
        finally:
            for img in opened_images:
                img.close()
        return {
            "api_version": API_VERSION,
            "results": results,
            "batch_inference_ms": round(
                (time.perf_counter() - batch_started) * 1000.0, 2,
            ),
        }

    return app


# Module-level app for `uvicorn colab_worker.worker_server:app`; the token is
# generated from the environment (or securely at random) when first imported.
app = create_app()


if __name__ == "__main__":
    import uvicorn

    settings = app.state.settings
    print(f"Worker API token: {settings.token}")
    uvicorn.run(app, host="127.0.0.1", port=8000)
