"""Headless smoke test for the Colab FastAPI worker + notebook template."""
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
    "WORKER_ALLOW_ANONYMOUS_LOCALHOST": "0",
}, clear=True):
    configured = ws.settings_from_env()
check("settings read env overrides",
      configured.token == "env-token"
      and configured.device == "cpu"
      and configured.models_dir == "/tmp/models"
      and configured.max_upload_bytes == 2048
      and configured.max_pixels == 100000
      and configured.allow_anonymous_localhost is False,
      configured)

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
      and "@app.post(\"/v1/prompt-obb/detect\")" in joined
      and "@app.post(\"/v1/yoloe/predict\")" in joined
      and "hmac.compare_digest" in joined)
server_file = (nb_path.parent / "worker_server.py").read_text()
write_cell = next(s for s in sources if s.startswith("%%writefile worker_server.py"))
embedded = write_cell.split("\n", 1)[1]
check("worker_server.py and the notebook-embedded copy are identical",
      embedded.rstrip("\n") == server_file.rstrip("\n"),
      (len(embedded), len(server_file)))
check("notebook has no hardcoded bearer token",
      "test-token" not in joined and "Bearer secret" not in joined)
check("notebook documents the Phase 1 scope",
      "Phase 1" in joined and "YOLO-E text prompts" in joined)

print()
if failures:
    print(f"FINAL_REMOTE_WORKER_FAILED: {failures}")
    sys.exit(1)
print("FINAL_REMOTE_WORKER_OK")
