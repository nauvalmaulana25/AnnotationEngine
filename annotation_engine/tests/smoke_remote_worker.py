"""Headless smoke test for the Colab FastAPI worker + notebook template."""
import ast
import io
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from PIL import Image

from colab_worker import worker_server as ws

TMP = Path(tempfile.mkdtemp(prefix="ae_worker_"))
failures = []


def check(name, cond, extra=""):
    if cond:
        print(f"PASS {name}")
    else:
        print(f"FAIL {name} {extra}")
        failures.append(name)


def jpeg(width=64, height=48, color=(120, 30, 30)):
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buffer, format="JPEG")
    return buffer.getvalue()


AUTH = {"Authorization": "Bearer test-token"}
TOKEN = "test-token"


def error_code(response):
    try:
        body = response.json()
    except Exception:
        return None, body if 'body' in dir() else None
    err = body.get("error") or {}
    return err.get("code"), err.get("message")


# ----------------------------------------------------------- settings helper
with mock.patch.dict(os.environ, {}, clear=True):
    generated = ws.settings_from_env()
check("settings generate a strong random token when env token is absent",
      len(generated.token) >= 32 and generated.device == "cuda:0")
with mock.patch.dict(os.environ, {}, clear=True):
    second = ws.settings_from_env()
check("generated tokens differ between processes", generated.token != second.token)

with mock.patch.dict(os.environ, {
    "WORKER_TOKEN": "env-token",
    "WORKER_DEVICE": "cpu",
    "WORKER_MODELS_DIR": "/tmp/models",
    "WORKER_MAX_UPLOAD_BYTES": "2048",
    "WORKER_MAX_PIXELS": "100000",
    "WORKER_GPU_CONCURRENCY": "2",
    "WORKER_ALLOW_ANONYMOUS_LOCALHOST": "0",
}, clear=True):
    configured = ws.settings_from_env()
check("settings read env overrides",
      configured.token == "env-token"
      and configured.device == "cpu"
      and configured.models_dir == "/tmp/models"
      and configured.max_upload_bytes == 2048
      and configured.max_pixels == 100000
      and configured.gpu_concurrency == 2
      and configured.allow_anonymous_localhost is False,
      configured)
with mock.patch.dict(os.environ, {}, clear=True):
    default_concurrency = ws.settings_from_env()
check("GPU concurrency defaults to 1",
      default_concurrency.gpu_concurrency == 1,
      default_concurrency.gpu_concurrency)
with mock.patch.dict(os.environ, {
    "WORKER_GPU_CONCURRENCY": "99",
}, clear=True):
    clamped = ws.settings_from_env()
check("GPU concurrency is clamped to the supported maximum",
      clamped.gpu_concurrency == ws.MAX_GPU_CONCURRENCY,
      clamped.gpu_concurrency)
with mock.patch.dict(os.environ, {
    "WORKER_GPU_CONCURRENCY": "bogus",
}, clear=True):
    bogus = ws.settings_from_env()
check("invalid GPU concurrency falls back to 1",
      bogus.gpu_concurrency == 1, bogus.gpu_concurrency)

# ----------------------------------------------------------- fake model backends
class FakeDino:
    def __init__(self):
        self.calls = []

    def detect(self, image, prompts, threshold):
        self.calls.append((image.size, list(prompts), threshold))
        return [
            {"label": "Person", "score": 0.82, "box": [10, 20, 300, 200]},
            {"label": "Huge", "score": 1.5, "box": [-5, -5, 70, 60]},
            {"label": "Degenerate", "score": 0.9, "box": [30, 30, 30, 40]},
            {"label": "", "score": 0.9, "box": [1, 1, 10, 10]},
        ]


class FakeSam:
    def __init__(self):
        self.calls = []
        self.drop_index = None

    def segment(self, image, boxes, labels, min_score, mode):
        self.calls.append((image.size, len(boxes), list(labels), min_score, mode))
        output = []
        for index, box in enumerate(boxes):
            if self.drop_index == index:
                continue
            x1, y1, x2, y2 = box
            points = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
            if mode == "polygon":
                points.append([(x1 + x2) / 2.0, y2])
            output.append({
                "index": index,
                "label": labels[index] if index < len(labels) else "",
                "score": 0.9,
                "points": points,
            })
        return output


class FakeYoloe:
    def __init__(self):
        self.calls = []

    def predict(self, image, model_name, prompts, conf, iou, output):
        self.calls.append((model_name, list(prompts), conf, iou, output))
        if output == "rectangle":
            return [
                {"label": "person", "shape_type": "rectangle",
                 "points": [[-4, 2], [40, 60]]},
                {"label": "bad", "shape_type": "rectangle",
                 "points": [[10, 10], [10, 20]]},
            ]
        return [
            {"label": "person", "shape_type": "polygon",
             "points": [[2, 2], [50, 2], [50, 40], [2, 40]]},
            {"label": "short", "shape_type": "polygon",
             "points": [[1, 1], [2, 2]]},
        ]


from fastapi.testclient import TestClient

settings = ws.WorkerSettings(
    token=TOKEN, device="cuda:0", models_dir=str(TMP / "models"),
    gpu_name="Tesla T4", vram_gb=15.0,
)
dino = FakeDino()
sam = FakeSam()
yoloe = FakeYoloe()
app = ws.create_app(settings, backends={
    "grounding_dino": dino, "mobile_sam": sam, "yoloe": yoloe,
})
client = TestClient(app)
JPEG = jpeg()


def post(path, *, data=None, files=None, headers=AUTH):
    if files is None:
        files = {"image": ("image.jpg", JPEG, "image/jpeg")}
    return client.post(path, data=data or {}, files=files, headers=headers)


# ----------------------------------------------------------- auth & error shape
response = client.get("/health")
code, message = error_code(response)
check("missing bearer token returns 401 with stable error shape",
      response.status_code == 401 and code == "unauthorized" and message,
      (response.status_code, response.text))
response = client.get("/health", headers={"Authorization": "Bearer wrong"})
check("wrong bearer token returns 401",
      response.status_code == 401
      and response.json()["error"]["code"] == "unauthorized")
response = client.get("/health", headers={"Authorization": TOKEN})
check("raw token without Bearer prefix is rejected",
      response.status_code == 401, response.status_code)

response = client.get("/health", headers=AUTH)
body = response.json()
check("health responds with status, version, device and GPU info",
      response.status_code == 200
      and body["status"] == "ok"
      and body["api_version"] == ws.API_VERSION == "1"
      and body["device"] == "cuda:0"
      and body["gpu_name"] == "Tesla T4"
      and body["vram_gb"] == 15.0
      and body["gpu_concurrency"] == 1
      and body["loaded_models"] == [],
      body)

response = client.get("/does-not-exist", headers=AUTH)
check("unknown path returns structured 404",
      response.status_code == 404
      and response.json()["error"]["code"] == "not_found",
      response.text)
response = client.post("/health", headers=AUTH)
check("wrong method returns structured 405",
      response.status_code == 405
      and response.json()["error"]["code"] == "method_not_allowed",
      response.text)

# Anonymous localhost mode only when explicitly enabled and no token configured.
anon_app = ws.create_app(ws.WorkerSettings(
    token="", allow_anonymous_localhost=True, device="cpu",
))
anon_client = TestClient(anon_app)
check("anonymous localhost mode allows /health when explicitly enabled",
      anon_client.get("/health").status_code == 200)
closed_app = ws.create_app(ws.WorkerSettings(
    token="", allow_anonymous_localhost=False, device="cpu",
))
closed = TestClient(closed_app).get("/health")
check("worker with no token and no localhost opt-in refuses requests",
      closed.status_code == 403
      and closed.json()["error"]["code"] == "token_not_configured",
      closed.text)
token_app = ws.create_app(ws.WorkerSettings(
    token="secret", allow_anonymous_localhost=True, device="cpu",
))
token_client = TestClient(token_app)
check("configured token still required even with localhost flag",
      token_client.get("/health").status_code == 401
      and token_client.get(
          "/health", headers={"Authorization": "Bearer secret"}
      ).status_code == 200)

# ----------------------------------------------------------- Grounding DINO
response = post(
    "/v1/grounding-dino/detect",
    data={"prompts": json.dumps(["Person", "car"]), "threshold": "0.35"},
)
body = response.json()
check("Grounding DINO returns validated, clamped, finite detections",
      response.status_code == 200
      and body["api_version"] == "1"
      and body["image_size"] == [64, 48]
      and len(body["detections"]) == 2
      and body["detections"][0] == {
          "label": "Person", "score": 0.82, "box": [10.0, 20.0, 64.0, 48.0],
      }
      and body["detections"][1] == {
          "label": "Huge", "score": 1.0, "box": [0.0, 0.0, 64.0, 48.0],
      }
      and isinstance(body["inference_ms"], float)
      and body["inference_ms"] >= 0.0,
      body)
check("Grounding DINO backend loaded once and called once",
      len(dino.calls) == 1
      and dino.calls[0][0] == (64, 48)
      and dino.calls[0][1] == ["Person", "car"]
      and dino.calls[0][2] == 0.35,
      dino.calls)
body = post(
    "/v1/grounding-dino/detect",
    data={"prompts": json.dumps(["Person"]), "threshold": "0.3"},
).json()
check("second request reuses cached model backend", len(dino.calls) == 2)
check("health lists lazily loaded models",
      client.get("/health", headers=AUTH).json()["loaded_models"]
      == ["grounding_dino"])

response = post(
    "/v1/grounding-dino/detect",
    data={"prompts": "not json", "threshold": "0.3"},
)
check("invalid prompts JSON returns structured 422",
      response.status_code == 422
      and response.json()["error"]["code"] == "invalid_field",
      response.text)
response = post(
    "/v1/grounding-dino/detect",
    data={"prompts": "[]", "threshold": "0.3"},
)
check("empty prompts are rejected", response.status_code == 422)
response = post(
    "/v1/grounding-dino/detect",
    data={"prompts": json.dumps(["a"]), "threshold": "1.5"},
)
check("out-of-range threshold is rejected with 422",
      response.status_code == 422
      and response.json()["error"]["code"] == "invalid_field")
response = post(
    "/v1/grounding-dino/detect",
    data={"prompts": json.dumps(["a"]), "threshold": "nan"},
)
check("NaN threshold is rejected with 422", response.status_code == 422,
      response.status_code)

response = post(
    "/v1/grounding-dino/detect",
    data={"prompts": json.dumps(["a"])},
    files={"image": ("bad.jpg", b"not-an-image", "image/jpeg")},
)
check("unreadable upload returns 422 invalid_image",
      response.status_code == 422
      and response.json()["error"]["code"] == "invalid_image",
      response.text)
response = post(
    "/v1/grounding-dino/detect",
    data={"prompts": json.dumps(["a"])},
    files={"image": ("empty.jpg", b"", "image/jpeg")},
)
check("empty upload returns 422 invalid_image", response.status_code == 422)
response = client.post(
    "/v1/grounding-dino/detect", data={"prompts": json.dumps(["a"])},
    headers=AUTH,
)
check("missing multipart image field returns structured 422",
      response.status_code == 422
      and response.json()["error"]["code"] == "invalid_request",
      response.text)

# ----------------------------------------------------------- MobileSAM
response = post(
    "/v1/mobile-sam/segment",
    data={
        "boxes": json.dumps([
            [10, 10, 40, 40], [50, 50, 50, 60], [5, 5, 90, 90],
        ]),
        "labels": json.dumps(["cat", "bad", "dog"]),
        "min_score": "0.2",
        "mode": "polygon",
    },
)
body = response.json()
check("MobileSAM polygon response clamps points and records skipped boxes",
      response.status_code == 200
      and body["api_version"] == "1"
      and body["image_size"] == [64, 48]
      and body["skipped"] == [1]
      and len(body["results"]) == 2
      and body["results"][0]["index"] == 0
      and body["results"][0]["label"] == "cat"
      and body["results"][0]["points"] == [
          [10.0, 10.0], [40.0, 10.0], [40.0, 40.0], [10.0, 40.0],
          [25.0, 40.0],
      ]
      and body["results"][1]["index"] == 2
      and all(0 <= p[0] <= 64 and 0 <= p[1] <= 48
              for r in body["results"] for p in r["points"]),
      body)

response = post(
    "/v1/mobile-sam/segment",
    data={
        "boxes": json.dumps([[10, 10, 40, 40]]),
        "labels": json.dumps(["cat"]),
        "mode": "oriented",
    },
)
body = response.json()
check("MobileSAM oriented mode returns canonical four-corner boxes",
      response.status_code == 200
      and len(body["results"]) == 1
      and len(body["results"][0]["points"]) == 4
      and body["results"][0]["points"][0] == [10.0, 10.0]
      and body["results"][0]["points"][1] == [40.0, 10.0],
      body)

response = post(
    "/v1/mobile-sam/segment",
    data={"boxes": json.dumps([[1, 1, 5, 5]]), "mode": "circle"},
)
check("MobileSAM invalid mode returns 422", response.status_code == 422)
response = post(
    "/v1/mobile-sam/segment",
    data={"boxes": json.dumps([[1, 2, 3]]), "mode": "polygon"},
)
check("MobileSAM malformed box returns 422",
      response.status_code == 422
      and response.json()["error"]["code"] == "invalid_field",
      response.text)

# ----------------------------------------------------------- Prompt OBB
sam.drop_index = 0
response = post(
    "/v1/prompt-obb/detect",
    data={
        "prompts": json.dumps(["cat", "dog"]),
        "threshold": "0.4", "min_mask_score": "0.25",
        "fallback_box": "true",
    },
)
body = response.json()
check("Prompt OBB falls back to a rectangle when a mask is missing",
      response.status_code == 200
      and body["fallback_count"] == 1
      and body["dropped_count"] == 0
      and len(body["shapes"]) == 2
      and any(s["shape_type"] == "rectangle"
              and s["points"] == [[10.0, 20.0], [64.0, 48.0]]
              for s in body["shapes"])
      and any(s["shape_type"] == "oriented_rectangle"
              and len(s["points"]) == 4
              for s in body["shapes"]),
      body)
response = post(
    "/v1/prompt-obb/detect",
    data={
        "prompts": json.dumps(["cat", "dog"]),
        "fallback_box": "false",
    },
)
body = response.json()
check("Prompt OBB drops instead of falling back when fallback_box is false",
      response.status_code == 200
      and body["fallback_count"] == 0
      and body["dropped_count"] == 1
      and len(body["shapes"]) == 1,
      body)
sam.drop_index = None

# ----------------------------------------------------------- YOLO-E
response = post(
    "/v1/yoloe/predict",
    data={
        "model_name": "yoloe-26s-seg.pt",
        "prompts": json.dumps(["person"]),
        "conf": "0.3", "iou": "0.5", "output": "polygon",
    },
)
body = response.json()
check("YOLO-E polygon response drops degenerate geometry",
      response.status_code == 200
      and body["api_version"] == "1"
      and body["image_size"] == [64, 48]
      and len(body["shapes"]) == 1
      and body["shapes"][0] == {
          "label": "person", "shape_type": "polygon",
          "points": [[2.0, 2.0], [50.0, 2.0], [50.0, 40.0], [2.0, 40.0]],
      },
      body)
response = post(
    "/v1/yoloe/predict",
    data={
        "model_name": "yoloe-26s-seg.pt",
        "prompts": json.dumps(["person"]),
        "output": "rectangle",
    },
)
body = response.json()
check("YOLO-E rectangle response clamps boxes",
      response.status_code == 200
      and body["shapes"] == [{
          "label": "person", "shape_type": "rectangle",
          "points": [[0.0, 2.0], [40.0, 48.0]],
      }],
      body)
check("YOLO-E backend receives model, prompts, thresholds and output",
      len(yoloe.calls) == 2
      and yoloe.calls[0] == (
          "yoloe-26s-seg.pt", ["person"], 0.3, 0.5, "polygon",
      ),
      yoloe.calls)
response = post(
    "/v1/yoloe/predict",
    data={"model_name": "../evil.pt", "prompts": json.dumps(["a"])},
)
check("YOLO-E rejects path-traversal model names",
      response.status_code == 422
      and response.json()["error"]["code"] == "invalid_field")
response = post(
    "/v1/yoloe/predict",
    data={"model_name": "sub/model.pt", "prompts": json.dumps(["a"])},
)
check("YOLO-E rejects nested model paths", response.status_code == 422)
response = post(
    "/v1/yoloe/predict",
    data={"model_name": "yoloe-26s-seg.pt", "prompts": json.dumps(["a"]),
          "output": "obb"},
)
check("YOLO-E rejects unsupported output", response.status_code == 422)

# ----------------------------------------------------------- batch endpoints
def post_batch(target, path, items, images, headers=AUTH):
    files = [
        ("images", (f"img{index}.jpg", data, "image/jpeg"))
        for index, data in enumerate(images)
    ]
    return target.post(
        path, data={"items": json.dumps(items)}, files=files, headers=headers,
    )


batch_dino = FakeDino()
batch_sam = FakeSam()
batch_yoloe = FakeYoloe()
batch_app = ws.create_app(ws.WorkerSettings(
    token=TOKEN, device="cuda:0", gpu_name="Tesla T4", vram_gb=15.0,
), backends={
    "grounding_dino": batch_dino, "mobile_sam": batch_sam,
    "yoloe": batch_yoloe,
})
batch_client = TestClient(batch_app)

dino_before = len(batch_dino.calls)
response = post_batch(
    batch_client, "/v1/grounding-dino/detect-batch",
    [
        {"request_id": "a", "prompts": ["Person"], "threshold": 0.35},
        {"request_id": "b", "prompts": ["Person"]},
        {"request_id": "c", "prompts": []},
    ],
    [JPEG, b"not-an-image", JPEG],
)
body = response.json()
check("batch Grounding DINO returns per-item status and request ids",
      response.status_code == 200
      and body["api_version"] == "1"
      and [r["request_id"] for r in body["results"]] == ["a", "b", "c"]
      and [r["status"] for r in body["results"]]
      == ["ok", "error", "error"]
      and [r["error"]["code"] for r in body["results"][1:]]
      == ["invalid_image", "invalid_field"]
      and isinstance(body["batch_inference_ms"], float)
      and body["results"][0]["image_size"] == [64, 48]
      and len(body["results"][0]["detections"]) == 2,
      body)
check("batch Grounding DINO calls backend only for valid items",
      len(batch_dino.calls) - dino_before == 1,
      len(batch_dino.calls) - dino_before)

sam_before = len(batch_sam.calls)
response = post_batch(
    batch_client, "/v1/mobile-sam/segment-batch",
    [
        {"request_id": "s1", "boxes": [[10, 10, 40, 40]],
         "labels": ["cat"], "mode": "polygon"},
        {"request_id": "s2", "boxes": [[1, 2, 3]], "mode": "polygon"},
    ],
    [JPEG, JPEG],
)
body = response.json()
check("batch MobileSAM isolates invalid item and returns results",
      response.status_code == 200
      and [r["status"] for r in body["results"]] == ["ok", "error"]
      and body["results"][1]["error"]["code"] == "invalid_field"
      and body["results"][0]["image_size"] == [64, 48]
      and body["results"][0]["results"][0]["index"] == 0
      and len(batch_sam.calls) - sam_before == 1,
      body)

response = post_batch(
    batch_client, "/v1/prompt-obb/detect-batch",
    [
        {"request_id": "o1", "prompts": ["cat"], "threshold": 0.4},
        {"request_id": "o2", "prompts": ["cat"], "fallback_box": "yes"},
    ],
    [JPEG, JPEG],
)
body = response.json()
check("batch Prompt OBB validates per-item fields and returns shapes",
      response.status_code == 200
      and [r["status"] for r in body["results"]] == ["ok", "error"]
      and body["results"][1]["error"]["code"] == "invalid_field"
      and body["results"][0]["image_size"] == [64, 48]
      and "shapes" in body["results"][0]
      and "fallback_count" in body["results"][0]
      and "dropped_count" in body["results"][0],
      body)

yoloe_before = len(batch_yoloe.calls)
response = post_batch(
    batch_client, "/v1/yoloe/predict-batch",
    [
        {"request_id": "y1", "model_name": "yoloe-26s-seg.pt",
         "prompts": ["person"], "output": "polygon"},
        {"request_id": "y2", "model_name": "../evil.pt",
         "prompts": ["person"], "output": "polygon"},
    ],
    [JPEG, JPEG],
)
body = response.json()
check("batch YOLO-E isolates invalid model_name and returns shapes",
      response.status_code == 200
      and [r["status"] for r in body["results"]] == ["ok", "error"]
      and body["results"][1]["error"]["code"] == "invalid_field"
      and body["results"][0]["image_size"] == [64, 48]
      and len(body["results"][0]["shapes"]) >= 1
      and len(batch_yoloe.calls) - yoloe_before == 1,
      body)

# Batch-level manifest/request errors.
five_items = [
    {"request_id": f"id-{i}", "prompts": ["a"]} for i in range(ws.MAX_BATCH_SIZE + 1)
]
response = post_batch(
    batch_client, "/v1/grounding-dino/detect-batch",
    five_items, [JPEG] * len(five_items),
)
check("batch over MAX_BATCH_SIZE is rejected with batch_too_large",
      response.status_code == 422
      and response.json()["error"]["code"] == "batch_too_large",
      response.text)
response = post_batch(
    batch_client, "/v1/grounding-dino/detect-batch",
    [{"request_id": "a", "prompts": ["a"]}], [JPEG, JPEG],
)
check("batch image/item count mismatch is rejected",
      response.status_code == 422
      and response.json()["error"]["code"] == "invalid_field",
      response.text)
response = post_batch(
    batch_client, "/v1/grounding-dino/detect-batch",
    [{"request_id": "same", "prompts": ["a"]},
     {"request_id": "same", "prompts": ["a"]}],
    [JPEG, JPEG],
)
check("duplicate request_id is rejected at batch level",
      response.status_code == 422
      and response.json()["error"]["code"] == "invalid_field",
      response.text)
response = post_batch(
    batch_client, "/v1/grounding-dino/detect-batch",
    [{"prompts": ["a"]}], [JPEG],
)
check("missing request_id is rejected at batch level",
      response.status_code == 422
      and response.json()["error"]["code"] == "invalid_field",
      response.text)
response = post_batch(
    batch_client, "/v1/grounding-dino/detect-batch", [], [JPEG],
)
check("empty batch items are rejected",
      response.status_code == 422
      and response.json()["error"]["code"] == "invalid_field",
      response.text)
response = post_batch(
    batch_client, "/v1/grounding-dino/detect-batch",
    [{"request_id": "a", "prompts": ["a"]}], [JPEG],
    headers={},
)
check("batch endpoint requires bearer authentication",
      response.status_code == 401
      and response.json()["error"]["code"] == "unauthorized",
      response.text)

# Per-item inference failure must not abort later items.
class FlakyBatchDino:
    def __init__(self):
        self.calls = 0
    def detect(self, image, prompts, threshold):
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("secret batch failure detail")
        return [{"label": "person", "score": 0.8, "box": [2, 2, 20, 20]}]


flaky_app = ws.create_app(ws.WorkerSettings(token=TOKEN), backends={
    "grounding_dino": FlakyBatchDino(),
})
flaky_client = TestClient(flaky_app, raise_server_exceptions=False)
response = post_batch(
    flaky_client, "/v1/grounding-dino/detect-batch",
    [{"request_id": "x", "prompts": ["a"]},
     {"request_id": "y", "prompts": ["a"]}],
    [JPEG, JPEG],
)
body = response.json()
check("batch inference error is per-item and does not abort later items",
      response.status_code == 200
      and body["results"][0]["status"] == "error"
      and body["results"][0]["error"]["code"] == "inference_failed"
      and "secret" not in response.text
      and body["results"][1]["status"] == "ok"
      and len(body["results"][1]["detections"]) == 1,
      body)

# use_amp hint is forwarded only to backends that support it.
class AmpDino:
    def __init__(self):
        self.seen = []

    def detect(self, image, prompts, threshold, use_amp=False):
        self.seen.append(("single", use_amp))
        return [{"label": "a", "score": 0.8, "box": [1, 1, 10, 10]}]

    def detect_batch(self, images, prompts, threshold, use_amp=False):
        self.seen.append(("batch", len(images), use_amp))
        return [[{"label": "a", "score": 0.8, "box": [1, 1, 10, 10]}]
                for _ in images]


amp_dino = AmpDino()
amp_app = ws.create_app(ws.WorkerSettings(token=TOKEN),
                        backends={"grounding_dino": amp_dino})
amp_client = TestClient(amp_app)
response = amp_client.post(
    "/v1/grounding-dino/detect",
    data={"prompts": json.dumps(["a"]), "use_amp": "true"},
    files={"image": ("x.jpg", JPEG, "image/jpeg")},
    headers=AUTH,
)
check("single endpoint forwards use_amp hint to backend",
      response.status_code == 200 and amp_dino.seen == [("single", True)],
      (response.status_code, amp_dino.seen))
amp_dino.seen.clear()
response = post_batch(
    amp_client, "/v1/grounding-dino/detect-batch",
    [{"request_id": "a1", "prompts": ["a"], "use_amp": True},
     {"request_id": "a2", "prompts": ["a"], "use_amp": True}],
    [JPEG, JPEG],
)
check("batch endpoint groups and forwards use_amp hint",
      response.status_code == 200
      and amp_dino.seen == [("batch", 2, True)],
      (response.status_code, amp_dino.seen))
response = post_batch(
    amp_client, "/v1/grounding-dino/detect-batch",
    [{"request_id": "a1", "prompts": ["a"], "use_amp": "yes"}],
    [JPEG],
)
check("batch endpoint rejects non-boolean use_amp",
      response.status_code == 200
      and "status" in response.json()["results"][0]
      and response.json()["results"][0]["status"] == "error",
      response.text)

# ----------------------------------------------- Batch 4 model batching
class BatchDino:
    def __init__(self):
        self.detect_calls = 0
        self.batch_calls = []

    def detect(self, image, prompts, threshold):
        self.detect_calls += 1
        return [{
            "label": prompts[0], "score": 0.8,
            "box": [1, 1, image.width - 1, image.height - 1],
        }]

    def detect_batch(self, images, prompts, threshold):
        self.batch_calls.append((len(images), tuple(prompts), threshold))
        return [[{
            "label": prompts[0], "score": 0.8,
            "box": [1, 1, image.width - 1, image.height - 1],
        }] for image in images]


batch_dino4 = BatchDino()
b4_app = ws.create_app(ws.WorkerSettings(token=TOKEN), backends={
    "grounding_dino": batch_dino4,
})
b4_client = TestClient(b4_app)
IMG_A = jpeg(64, 48)
IMG_B = jpeg(80, 40)
response = post_batch(
    b4_client, "/v1/grounding-dino/detect-batch",
    [{"request_id": "g1", "prompts": ["person"], "threshold": 0.4},
     {"request_id": "g2", "prompts": ["person"], "threshold": 0.4}],
    [IMG_A, IMG_B],
)
body = response.json()
check("homogeneous Grounding DINO batch uses one model batch call",
      response.status_code == 200
      and batch_dino4.batch_calls == [(2, ("person",), 0.4)]
      and batch_dino4.detect_calls == 0
      and [r["status"] for r in body["results"]] == ["ok", "ok"]
      and body["results"][0]["detections"][0]["box"] == [1.0, 1.0, 63.0, 47.0]
      and body["results"][1]["detections"][0]["box"] == [1.0, 1.0, 79.0, 39.0]
      and body["results"][0]["inference_ms"] >= 0
      and body["results"][1]["inference_ms"] >= 0,
      (batch_dino4.batch_calls, batch_dino4.detect_calls, body))

batch_dino4.batch_calls.clear()
batch_dino4.detect_calls = 0
response = post_batch(
    b4_client, "/v1/grounding-dino/detect-batch",
    [{"request_id": "h1", "prompts": ["person"]},
     {"request_id": "h2", "prompts": ["car"]}],
    [IMG_A, IMG_B],
)
body = response.json()
check("heterogeneous Grounding DINO items fall back to per-item calls",
      response.status_code == 200
      and batch_dino4.batch_calls == []
      and batch_dino4.detect_calls == 2
      and [r["status"] for r in body["results"]] == ["ok", "ok"]
      and batch_dino4.batch_calls == [],
      (batch_dino4.batch_calls, batch_dino4.detect_calls, body))


class FailingBatchDino:
    def __init__(self):
        self.batch_calls = 0
        self.detect_calls = 0

    def detect_batch(self, images, prompts, threshold):
        self.batch_calls += 1
        raise RuntimeError("batch failure secret")

    def detect(self, image, prompts, threshold):
        self.detect_calls += 1
        if image.width == 80:
            raise RuntimeError("single item secret")
        return [{"label": prompts[0], "score": 0.7,
                 "box": [2, 2, 20, 20]}]


fallback_dino = FailingBatchDino()
fb_app = ws.create_app(ws.WorkerSettings(token=TOKEN), backends={
    "grounding_dino": fallback_dino,
})
fb_client = TestClient(fb_app, raise_server_exceptions=False)
response = post_batch(
    fb_client, "/v1/grounding-dino/detect-batch",
    [{"request_id": "f1", "prompts": ["person"]},
     {"request_id": "f2", "prompts": ["person"]}],
    [IMG_A, IMG_B],
)
body = response.json()
check("failed Grounding DINO batch falls back per item and isolates errors",
      response.status_code == 200
      and fallback_dino.batch_calls == 1
      and fallback_dino.detect_calls == 2
      and body["results"][0]["status"] == "ok"
      and body["results"][1]["status"] == "error"
      and body["results"][1]["error"]["code"] == "inference_failed"
      and "secret" not in response.text,
      (fallback_dino.batch_calls, fallback_dino.detect_calls, body))


class BatchYoloe:
    def __init__(self):
        self.predict_calls = 0
        self.batch_calls = []

    def predict(self, image, model_name, prompts, conf, iou, output):
        self.predict_calls += 1
        return [{
            "label": prompts[0], "shape_type": "rectangle",
            "points": [[1, 1], [image.width - 1, image.height - 1]],
        }]

    def predict_batch(self, images, model_name, prompts, conf, iou, output):
        self.batch_calls.append((len(images), model_name, tuple(prompts),
                                 conf, iou, output))
        return [[{
            "label": prompts[0], "shape_type": "rectangle",
            "points": [[1, 1], [image.width - 1, image.height - 1]],
        }] for image in images]


batch_yoloe4 = BatchYoloe()
by_app = ws.create_app(ws.WorkerSettings(token=TOKEN), backends={
    "yoloe": batch_yoloe4,
})
by_client = TestClient(by_app)
response = post_batch(
    by_client, "/v1/yoloe/predict-batch",
    [{"request_id": "y1", "model_name": "yoloe-26n-seg.pt",
      "prompts": ["person"], "output": "rectangle"},
     {"request_id": "y2", "model_name": "yoloe-26n-seg.pt",
      "prompts": ["person"], "output": "rectangle"}],
    [IMG_A, IMG_B],
)
body = response.json()
check("homogeneous YOLO-E batch uses one batch predict call",
      response.status_code == 200
      and len(batch_yoloe4.batch_calls) == 1
      and batch_yoloe4.batch_calls[0][0] == 2
      and batch_yoloe4.batch_calls[0][1] == "yoloe-26n-seg.pt"
      and batch_yoloe4.predict_calls == 0
      and [r["status"] for r in body["results"]] == ["ok", "ok"]
      and body["results"][0]["shapes"][0]["points"]
      == [[1.0, 1.0], [63.0, 47.0]]
      and body["results"][1]["shapes"][0]["points"]
      == [[1.0, 1.0], [79.0, 39.0]],
      (batch_yoloe4.batch_calls, batch_yoloe4.predict_calls, body))

batch_yoloe4.batch_calls.clear()
batch_yoloe4.predict_calls = 0
response = post_batch(
    by_client, "/v1/yoloe/predict-batch",
    [{"request_id": "z1", "model_name": "yoloe-26n-seg.pt",
      "prompts": ["person"], "output": "rectangle"},
     {"request_id": "z2", "model_name": "yoloe-26n-seg.pt",
      "prompts": ["car"], "output": "rectangle"}],
    [IMG_A, IMG_B],
)
body = response.json()
check("heterogeneous YOLO-E items fall back to per-item predict",
      response.status_code == 200
      and batch_yoloe4.batch_calls == []
      and batch_yoloe4.predict_calls == 2
      and [r["status"] for r in body["results"]] == ["ok", "ok"],
      (batch_yoloe4.batch_calls, batch_yoloe4.predict_calls, body))

# Batch endpoints for models without a safe batch API stay per item.
class TwoItemSam:
    def __init__(self):
        self.calls = 0

    def segment(self, image, boxes, labels, min_score, mode):
        self.calls += 1
        x1, y1, x2, y2 = boxes[0]
        return [{
            "index": 0, "label": labels[0] if labels else "", "score": 0.9,
            "points": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
        }]


two_item_sam = TwoItemSam()
sam_b4_app = ws.create_app(ws.WorkerSettings(token=TOKEN), backends={
    "mobile_sam": two_item_sam,
})
response = post_batch(
    TestClient(sam_b4_app), "/v1/mobile-sam/segment-batch",
    [{"request_id": "s1", "boxes": [[1, 1, 20, 20]], "mode": "polygon"},
     {"request_id": "s2", "boxes": [[2, 2, 30, 30]], "mode": "polygon"}],
    [IMG_A, IMG_B],
)
body = response.json()
check("MobileSAM batch falls back to per-item segmentation safely",
      response.status_code == 200
      and two_item_sam.calls == 2
      and [r["status"] for r in body["results"]] == ["ok", "ok"]
      and len(body["results"]) == 2,
      (two_item_sam.calls, body))

# GPU inference lock must serialize two concurrent batch requests too.
import threading
import time as _time


class SlowBatchDino:
    def __init__(self):
        self.active = 0
        self.max_active = 0
        self.lock = threading.Lock()
        self.calls = 0

    def detect(self, image, prompts, threshold):
        raise AssertionError("batch path should be used")

    def detect_batch(self, images, prompts, threshold):
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.calls += 1
        _time.sleep(0.08)
        with self.lock:
            self.active -= 1
        return [[{
            "label": prompts[0], "score": 0.8,
            "box": [1, 1, image.width - 1, image.height - 1],
        }] for image in images]


slow_dino = SlowBatchDino()
slow_app = ws.create_app(ws.WorkerSettings(token=TOKEN), backends={
    "grounding_dino": slow_dino,
})
_errors = []


def _call_batch():
    try:
        client = TestClient(slow_app)
        response = post_batch(
            client, "/v1/grounding-dino/detect-batch",
            [{"request_id": "c1", "prompts": ["person"]},
             {"request_id": "c2", "prompts": ["person"]}],
            [IMG_A, IMG_B],
        )
        if response.status_code != 200:
            _errors.append(response.status_code)
    except Exception as exc:
        _errors.append(repr(exc))


threads = [threading.Thread(target=_call_batch) for _ in range(2)]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()
check("GPU inference lock serializes concurrent batch requests",
      not _errors and slow_dino.calls == 2 and slow_dino.max_active == 1,
      (_errors, slow_dino.calls, slow_dino.max_active))

# Opt-in GPU concurrency allows bounded overlap; it remains bounded at the
# configured limit and defaults to serialized behavior above.
slow_dino2 = SlowBatchDino()
slow_app2 = ws.create_app(ws.WorkerSettings(
    token=TOKEN, gpu_concurrency=2,
), backends={"grounding_dino": slow_dino2})
_errors2 = []


def _call_batch_concurrency2():
    try:
        client = TestClient(slow_app2)
        response = post_batch(
            client, "/v1/grounding-dino/detect-batch",
            [{"request_id": "d1", "prompts": ["person"]},
             {"request_id": "d2", "prompts": ["person"]}],
            [IMG_A, IMG_B],
        )
        if response.status_code != 200:
            _errors2.append(response.status_code)
    except Exception as exc:
        _errors2.append(repr(exc))


threads2 = [threading.Thread(target=_call_batch_concurrency2)
            for _ in range(3)]
for thread in threads2:
    thread.start()
for thread in threads2:
    thread.join()
check("gpu_concurrency=2 allows two concurrent requests but not three",
      not _errors2 and slow_dino2.calls == 3
      and slow_dino2.max_active == 2,
      (_errors2, slow_dino2.calls, slow_dino2.max_active))

# ----------------------------------------------------------- size limits
small_app = ws.create_app(ws.WorkerSettings(
    token=TOKEN, max_upload_bytes=100, max_pixels=100_000,
), backends={"grounding_dino": FakeDino()})
small = TestClient(small_app)
response = small.post(
    "/v1/grounding-dino/detect",
    data={"prompts": json.dumps(["a"])},
    files={"image": ("x.jpg", JPEG, "image/jpeg")},
    headers=AUTH,
)
check("oversized upload is rejected with 413 payload_too_large",
      response.status_code == 413
      and response.json()["error"]["code"] == "payload_too_large",
      response.text)
pixel_app = ws.create_app(ws.WorkerSettings(
    token=TOKEN, max_upload_bytes=10_000_000, max_pixels=100,
), backends={"grounding_dino": FakeDino()})
response = TestClient(pixel_app).post(
    "/v1/grounding-dino/detect",
    data={"prompts": json.dumps(["a"])},
    files={"image": ("x.jpg", JPEG, "image/jpeg")},
    headers=AUTH,
)
check("oversized pixel count is rejected with 413 image_too_large",
      response.status_code == 413
      and response.json()["error"]["code"] == "image_too_large",
      response.text)

# ----------------------------------------------------------- lazy backend load
class ExplodingBackend:
    def detect(self, *args, **kwargs):
        raise RuntimeError("secret internal detail")


boom_app = ws.create_app(ws.WorkerSettings(token=TOKEN),
                         backends={"grounding_dino": ExplodingBackend()})
boom = TestClient(boom_app, raise_server_exceptions=False)
response = boom.post(
    "/v1/grounding-dino/detect",
    data={"prompts": json.dumps(["a"])},
    files={"image": ("x.jpg", JPEG, "image/jpeg")},
    headers=AUTH,
)
check("inference exceptions become structured 500 without leaking details",
      response.status_code == 500
      and response.json()["error"]["code"] == "internal_error"
      and "secret internal detail" not in response.text,
      response.text)

# Lazy loading: an unused backend must not appear in /health.
lazy_dino = FakeDino()
lazy_sam = FakeSam()
lazy_app = ws.create_app(ws.WorkerSettings(token=TOKEN), backends={
    "grounding_dino": lazy_dino, "mobile_sam": lazy_sam, "yoloe": FakeYoloe(),
})
lazy = TestClient(lazy_app)
check("models are not loaded until their endpoint is called",
      lazy.get("/health", headers=AUTH).json()["loaded_models"] == [])
lazy.post(
    "/v1/mobile-sam/segment",
    data={"boxes": json.dumps([[1, 1, 5, 5]]), "mode": "polygon"},
    files={"image": ("x.jpg", JPEG, "image/jpeg")},
    headers=AUTH,
)
check("calling one endpoint loads only that model",
      lazy.get("/health", headers=AUTH).json()["loaded_models"]
      == ["mobile_sam"])

# ----------------------------------------------------------- notebook template
nb_path = Path(__file__).resolve().parent.parent.parent / "colab_worker" / \
    "annotation_engine_worker.ipynb"
nb = json.loads(nb_path.read_text())
sources = ["".join(cell.get("source") or []) for cell in nb["cells"]]
joined = "\n".join(sources)
check("notebook is valid nbformat 4 JSON with cells",
      nb.get("nbformat") == 4 and len(nb["cells"]) >= 6,
      nb.get("nbformat"))
check("notebook installs FastAPI worker dependencies incl. python-multipart",
      "python-multipart" in joined and "uvicorn" in joined
      and "cloudflared" in joined and "CLIP.git" in joined)
check("notebook starts cloudflared quick tunnel",
      "cloudflared" in joined and '"tunnel"' in joined and '"--url"' in joined
      and "trycloudflare" in joined)
check("notebook generates a random bearer token at startup",
      "secrets.token_urlsafe" in joined and "WORKER_TOKEN" in joined)
check("notebook embeds the worker server source",
      "%%writefile worker_server.py" in joined
      and "@app.post(\"/v1/grounding-dino/detect\")" in joined
      and "@app.post(\"/v1/grounding-dino/detect-batch\")" in joined
      and "@app.post(\"/v1/mobile-sam/segment-batch\")" in joined
      and "@app.post(\"/v1/prompt-obb/detect-batch\")" in joined
      and "@app.post(\"/v1/yoloe/predict-batch\")" in joined
      and "hmac.compare_digest" in joined)
server_file = (nb_path.parent / "worker_server.py").read_text()
write_cell = next(s for s in sources if s.startswith("%%writefile worker_server.py"))
embedded = write_cell.split("\n", 1)[1]
check("worker_server.py and the notebook-embedded copy are identical",
      embedded.rstrip("\n") == server_file.rstrip("\n"),
      (len(embedded), len(server_file)))

# Batch 4: the portable launcher helper is embedded identically too, and the
# notebook handles both Colab and Kaggle instead of hardcoding Colab paths.
check("notebook embeds the portable launcher helper",
      "%%writefile worker_launcher.py" in joined
      and "def detect_environment(" in joined
      and "def runtime_paths(" in joined)
launcher_file = (nb_path.parent / "worker_launcher.py").read_text()
launcher_cell = next(
    s for s in sources if s.startswith("%%writefile worker_launcher.py")
)
embedded_launcher = launcher_cell.split("\n", 1)[1]
check("worker_launcher.py and the notebook-embedded copy are identical",
      embedded_launcher.rstrip("\n") == launcher_file.rstrip("\n"),
      (len(embedded_launcher), len(launcher_file)))
launcher_tree = ast.parse(launcher_file)
top_level_imports = set()
for node in launcher_tree.body:
    if isinstance(node, ast.Import):
        top_level_imports.update(alias.name.split(".")[0] for alias in node.names)
    elif isinstance(node, ast.ImportFrom) and node.module:
        top_level_imports.add(node.module.split(".")[0])
check("launcher helper module stays free of platform SDK imports",
      not (top_level_imports & {"torch", "google", "kaggle"}),
      sorted(top_level_imports))
check("notebook installs and downloads via Python, not shell magics",
      "subprocess.check_call" in joined
      and "!pip" not in joined and "!wget" not in joined
      and "download_cloudflared(PATHS[\"cloudflared_bin\"]" in joined)
check("notebook cells handle both Colab and Kaggle environments",
      all(token in joined for token in (
          'if name == "colab":', 'elif name == "kaggle":',
          "/content", "/kaggle/working",
      ))
      and 'ENVIRONMENT == "kaggle"' in joined
      and 'PATHS["environment"] != "colab"' in joined
      and "Skipped (not Colab)" in joined)
run_cells = [
    s for s in sources
    if "build_uvicorn_command" in s and "health_ok" in s
]
check("notebook has exactly one portable run cell",
      len(run_cells) == 1, len(run_cells))
run_source = run_cells[0] if run_cells else ""
check("run cell uses the detected work dir instead of /content paths",
      "runtime_paths()" in run_source
      and "WORK_DIR" in run_source
      and "build_uvicorn_command(PORT, WORK_DIR)" in run_source
      and "cwd=WORK_DIR" in run_source
      and "/content" not in run_source,
      run_source[:200])
check("run cell starts tunnel from the detected cloudflared binary",
      "build_cloudflared_command(CLOUDFLARED_BIN, PORT)" in run_source
      and "trycloudflare" in run_source)
check("run cell refuses batch/commit notebook runs",
      "is_batch_notebook()" in run_source
      and "Save & Run All" in run_source
      and "Run this notebook interactively and keep the cell running."
      in run_source)
check("notebook has no hardcoded bearer token",
      "test-token" not in joined and "Bearer secret" not in joined)
check("notebook documents the Phase 1 scope",
      "Phase 1" in joined and "YOLO-E text prompts" in joined)

print()
if failures:
    print(f"FINAL_REMOTE_WORKER_FAILED: {failures}")
    sys.exit(1)
print("FINAL_REMOTE_WORKER_OK")
