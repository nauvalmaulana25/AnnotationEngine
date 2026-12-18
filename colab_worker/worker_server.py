"""Remote GPU worker for AnnotationEngine (Google Colab / FastAPI).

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
    return WorkerSettings(
        token=token,
        allow_anonymous_localhost=allow_anon,
        models_dir=os.environ.get(
            "WORKER_MODELS_DIR", "annotation_engine_models"
        ),
        device=os.environ.get("WORKER_DEVICE", "cuda:0"),
        max_upload_bytes=max_upload,
        max_pixels=max_pixels,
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
        self.inference_lock = threading.Lock()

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

    def _ensure(self):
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

    def detect(self, image: Image.Image, prompts: List[str], threshold: float):
        import torch

        model = self._ensure()
        folded = {p.strip().lower(): p.strip() for p in prompts if p.strip()}
        if not folded:
            return []
        ordered = list(folded.values())
        text = " ".join(f"{key}." for key in folded)
        inputs = self._processor(images=image, text=text, return_tensors="pt")
        inputs = {
            key: value.to(self._device) if hasattr(value, "to") else value
            for key, value in inputs.items()
        }
        with torch.inference_mode():
            outputs = model(**inputs)
        result = self._processor.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            threshold=threshold,
            text_threshold=0.25,
            target_sizes=[(image.height, image.width)],
        )[0]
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


class _UltralyticsMobileSAM:
    """MobileSAM mask predictor backed by Ultralytics."""

    def __init__(self, settings: WorkerSettings):
        self.settings = settings
        self._model = None
        self._device = 0 if settings.device.startswith("cuda") else "cpu"

    def _ensure(self):
        if self._model is not None:
            return self._model
        from ultralytics import SAM

        model_path = Path(self.settings.models_dir) / "mobile_sam.pt"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        self._model = SAM(str(model_path))
        return self._model

    def _predict(self, image, boxes):
        import numpy as np

        model = self._ensure()
        array = np.array(image)
        return model.predict(
            source=array, bboxes=[list(b) for b in boxes],
            device=self._device, conf=0.0, verbose=False,
        )

    def segment(self, image: Image.Image, boxes: List[List[float]],
                labels: List[str], min_score: float, mode: str):
        import numpy as np

        if not boxes:
            return []
        results = self._predict(image, boxes)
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

    def _ensure(self, model_name: str):
        if self._model is not None and self._model_name == model_name:
            return self._model
        from ultralytics import YOLOE

        model_path = Path(self.settings.models_dir) / model_name
        model_path.parent.mkdir(parents=True, exist_ok=True)
        self._model = YOLOE(str(model_path))
        self._model_name = model_name
        self._classes = []
        return self._model

    def predict(self, image: Image.Image, model_name: str, prompts: List[str],
                conf: float, iou: float, output: str):
        import numpy as np

        model = self._ensure(model_name)
        if self._classes != prompts:
            model.set_classes(prompts)
            self._classes = list(prompts)
        results = model.predict(
            source=np.array(image), conf=conf, iou=iou,
            device=self._device, verbose=False,
        )
        if not results:
            return []
        result = results[0]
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

    # ---------------------------------------------------------- endpoints
    @app.get("/health")
    def health(request: Request, _: None = Depends(require_auth)):
        return {
            "status": "ok",
            "api_version": API_VERSION,
            "device": settings.device,
            "gpu_name": settings.gpu_name,
            "vram_gb": settings.vram_gb,
            "loaded_models": registry.loaded_models(),
        }

    @app.post("/v1/grounding-dino/detect")
    async def grounding_dino_detect(
        request: Request,
        image: UploadFile = File(...),
        prompts: str = Form(...),
        threshold: float = Form(0.3),
        _: None = Depends(require_auth),
    ):
        prompt_list = _parse_prompts(prompts)
        threshold_value = _finite_float(threshold, "threshold", 0.0, 1.0)
        img, width, height = await _read_image(image, settings)
        started = time.perf_counter()
        backend = registry.get("grounding_dino")
        with registry.inference_lock:
            raw = backend.detect(img, prompt_list, threshold_value)
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        img.close()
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
        return {
            "api_version": API_VERSION,
            "detections": detections,
            "image_size": [width, height],
            "inference_ms": elapsed_ms,
        }

    @app.post("/v1/mobile-sam/segment")
    async def mobile_sam_segment(
        request: Request,
        image: UploadFile = File(...),
        boxes: str = Form(...),
        labels: str = Form("[]"),
        min_score: float = Form(0.0),
        mode: str = Form("polygon"),
        _: None = Depends(require_auth),
    ):
        if mode not in ("polygon", "oriented"):
            raise ApiError(422, "invalid_field", "mode must be polygon or oriented.")
        box_list = _parse_boxes(boxes)
        label_list = _parse_labels(labels)
        score_floor = _finite_float(min_score, "min_score", 0.0, 1.0)
        img, width, height = await _read_image(image, settings)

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
            with registry.inference_lock:
                raw = backend.segment(
                    img,
                    [box for _i, box in usable],
                    [label_list[i] if i < len(label_list) else "" for i, _b in usable],
                    score_floor,
                    mode,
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
                    "score": max(0.0, min(1.0, score)) if math.isfinite(score) else 0.0,
                    "points": points,
                })
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        img.close()
        results.sort(key=lambda item: item["index"])
        return {
            "api_version": API_VERSION,
            "results": results,
            "skipped": sorted(set(skipped)),
            "image_size": [width, height],
            "inference_ms": elapsed_ms,
        }

    @app.post("/v1/prompt-obb/detect")
    async def prompt_obb_detect(
        request: Request,
        image: UploadFile = File(...),
        prompts: str = Form(...),
        threshold: float = Form(0.3),
        min_mask_score: float = Form(0.0),
        fallback_box: bool = Form(True),
        _: None = Depends(require_auth),
    ):
        prompt_list = _parse_prompts(prompts)
        threshold_value = _finite_float(threshold, "threshold", 0.0, 1.0)
        mask_floor = _finite_float(min_mask_score, "min_mask_score", 0.0, 1.0)
        img, width, height = await _read_image(image, settings)
        started = time.perf_counter()
        detector = registry.get("grounding_dino")
        segmenter = registry.get("mobile_sam")
        shapes = []
        fallback_count = 0
        dropped_count = 0
        with registry.inference_lock:
            raw_detections = detector.detect(img, prompt_list, threshold_value)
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
                raw_entries = segmenter.segment(
                    img,
                    [box for box, _label in usable],
                    [label for _box, label in usable],
                    mask_floor,
                    "oriented",
                ) or []
                produced = {}
                for entry in raw_entries:
                    if not isinstance(entry, Mapping):
                        continue
                    slot = entry.get("index")
                    if not isinstance(slot, int) or not 0 <= slot < len(usable):
                        continue
                    corners = _normalize_oriented(entry.get("points"), width, height)
                    if corners is None:
                        continue
                    label = str(entry.get("label") or usable[slot][1])
                    produced[slot] = (label, corners)
                for slot, (box, label) in enumerate(usable):
                    if slot in produced:
                        lab, corners = produced[slot]
                        shapes.append({
                            "label": lab, "shape_type": "oriented_rectangle",
                            "points": corners,
                        })
                    elif fallback_box:
                        shapes.append({
                            "label": label, "shape_type": "rectangle",
                            "points": [[box[0], box[1]], [box[2], box[3]]],
                        })
                        fallback_count += 1
                    else:
                        dropped_count += 1
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        img.close()
        return {
            "api_version": API_VERSION,
            "shapes": shapes,
            "fallback_count": fallback_count,
            "dropped_count": dropped_count,
            "image_size": [width, height],
            "inference_ms": elapsed_ms,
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
        started = time.perf_counter()
        backend = registry.get("yoloe")
        with registry.inference_lock:
            raw = backend.predict(
                img, model_name, prompt_list, conf_value, iou_value, output,
            )
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        img.close()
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
        return {
            "api_version": API_VERSION,
            "shapes": shapes,
            "image_size": [width, height],
            "inference_ms": elapsed_ms,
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
