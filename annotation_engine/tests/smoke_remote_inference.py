"""Headless smoke test for the remote inference transport layer."""
import io
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import httpx
from PIL import Image

from annotation_engine.services import remote_inference as ri

TMP = Path(tempfile.mkdtemp(prefix="ae_remote_"))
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
    except Exception as exc:  # unexpected type
        check(name, False, repr(exc))
    else:
        check(name, False, f"expected {exc_type.__name__}")


# ------------------------------------------------------------ URL validation
check("URL is normalized with https default",
      ri.normalize_server_url("  worker.example.com/  ")
      == "https://worker.example.com")
check("URL keeps path prefix without trailing slash",
      ri.normalize_server_url("http://127.0.0.1:8000/api/")
      == "http://127.0.0.1:8000/api")
expect_raises("empty URL is rejected", ri.RemoteConfigError,
              lambda: ri.normalize_server_url("   "))
expect_raises("non-http scheme is rejected", ri.RemoteConfigError,
              lambda: ri.normalize_server_url("ftp://worker.example.com"))
expect_raises("URL credentials are rejected", ri.RemoteConfigError,
              lambda: ri.normalize_server_url("https://u:p@worker.example.com"))
expect_raises("URL query is rejected", ri.RemoteConfigError,
              lambda: ri.normalize_server_url("https://worker.example.com/?x=1"))

cfg = ri.RemoteConfig(url="https://worker.example.com", token="secret-token")
check("config repr hides the bearer token", "secret-token" not in repr(cfg))

# ------------------------------------------------------------ health + auth
seen = []


def health_handler(request):
    seen.append(request)
    return httpx.Response(200, json={
        "status": "ok", "device": "cuda:0", "gpu_name": "Tesla T4",
        "vram_gb": 15.0, "loaded_models": [],
    })


transport = httpx.MockTransport(health_handler)
with ri.RemoteInferenceClient(cfg, transport=transport) as client:
    payload = client.health()
check("health returns the worker description",
      payload.get("gpu_name") == "Tesla T4", payload)
check("health calls GET /health",
      seen and seen[0].method == "GET"
      and seen[0].url == "https://worker.example.com/health",
      seen[0].url if seen else None)
check("bearer token is sent in the header",
      seen and seen[0].headers.get("authorization") == "Bearer secret-token",
      seen[0].headers if seen else None)

noauth_seen = []


def noauth_handler(request):
    noauth_seen.append(request)
    return httpx.Response(200, json={"status": "ok"})


with ri.RemoteInferenceClient(
    ri.RemoteConfig(url="https://worker.example.com"),
    transport=httpx.MockTransport(noauth_handler),
) as client:
    client.health()
check("no Authorization header when token is empty",
      "authorization" not in noauth_seen[0].headers,
      dict(noauth_seen[0].headers))

attempts = {"n": 0}


def unauthorized_handler(request):
    attempts["n"] += 1
    return httpx.Response(401, json={"error": {"code": "unauthorized"}})


attempts["n"] = 0
with ri.RemoteInferenceClient(
    ri.RemoteConfig(
        url="https://worker.example.com", token="bad",
        max_retries=3, retry_backoff_s=0,
    ),
    transport=httpx.MockTransport(unauthorized_handler),
) as client:
    expect_raises("401 raises RemoteAuthError", ri.RemoteAuthError,
                  client.health)
check("401 is not retried", attempts["n"] == 1, attempts["n"])

# --------------------------------------------------- retries and status map
retry_state = {"n": 0}


def flaky_handler(request):
    retry_state["n"] += 1
    if retry_state["n"] <= 2:
        raise httpx.ConnectError("connection refused", request=request)
    return httpx.Response(200, json={"status": "ok"})


with ri.RemoteInferenceClient(
    ri.RemoteConfig(
        url="https://worker.example.com", max_retries=2,
        retry_backoff_s=0,
    ),
    transport=httpx.MockTransport(flaky_handler),
) as client:
    result = client.health()
check("connect errors are retried up to max_retries",
      result.get("status") == "ok" and retry_state["n"] == 3,
      retry_state["n"])

retry_state["n"] = 0


def always_down(request):
    retry_state["n"] += 1
    raise httpx.ConnectError("still down", request=request)


with ri.RemoteInferenceClient(
    ri.RemoteConfig(
        url="https://worker.example.com", max_retries=2,
        retry_backoff_s=0,
    ),
    transport=httpx.MockTransport(always_down),
) as client:
    expect_raises("exhausted connection retries raise",
                  ri.RemoteConnectionError, client.health)
check("connection retry stops after max_retries",
      retry_state["n"] == 3, retry_state["n"])

status_state = {"n": 0}


def unavailable_then_ok(request):
    status_state["n"] += 1
    if status_state["n"] == 1:
        return httpx.Response(503, text="warming up")
    return httpx.Response(200, json={"status": "ok"})


with ri.RemoteInferenceClient(
    ri.RemoteConfig(
        url="https://worker.example.com", max_retries=2,
        retry_backoff_s=0,
    ),
    transport=httpx.MockTransport(unavailable_then_ok),
) as client:
    result = client.health()
check("GET 503 is retried", status_state["n"] == 2 and result, status_state)

post_state = {"n": 0}


def post_503(request):
    post_state["n"] += 1
    return httpx.Response(503, text="busy")


with ri.RemoteInferenceClient(
    ri.RemoteConfig(
        url="https://worker.example.com", max_retries=2,
        retry_backoff_s=0,
    ),
    transport=httpx.MockTransport(post_503),
) as client:
    expect_raises("POST 503 surfaces as response error",
                  ri.RemoteResponseError,
                  lambda: client.request_json("POST", "/v1/test",
                                              data={"a": "b"}))
check("completed POST is never retried", post_state["n"] == 1, post_state)

# ------------------------------------------------------- response validation
def bad_json(request):
    return httpx.Response(200, text="<html>not json</html>")


with ri.RemoteInferenceClient(
    ri.RemoteConfig(url="https://worker.example.com"),
    transport=httpx.MockTransport(bad_json),
) as client:
    expect_raises("malformed JSON raises RemoteResponseError",
                  ri.RemoteResponseError, client.health)

with ri.RemoteInferenceClient(
    ri.RemoteConfig(url="https://worker.example.com"),
    transport=httpx.MockTransport(
        lambda request: httpx.Response(200, json=["not", "an", "object"])
    ),
) as client:
    expect_raises("non-object JSON raises RemoteResponseError",
                  ri.RemoteResponseError, client.health)

with ri.RemoteInferenceClient(
    ri.RemoteConfig(url="https://worker.example.com"),
    transport=httpx.MockTransport(
        lambda request: httpx.Response(200, json={"status": "error"})
    ),
) as client:
    expect_raises("unhealthy status raises RemoteResponseError",
                  ri.RemoteResponseError, client.health)


def unprocessable(request):
    return httpx.Response(422, json={"error": {"message": "prompts missing"}})


with ri.RemoteInferenceClient(
    ri.RemoteConfig(url="https://worker.example.com"),
    transport=httpx.MockTransport(unprocessable),
) as client:
    try:
        client.request_json("POST", "/v1/test", data={"a": "b"})
    except ri.RemoteResponseError as exc:
        _status = exc.status_code
        _detail = str(exc)
    else:
        _status, _detail = None, ""
check("422 surfaces status and server detail",
      _status == 422 and "prompts missing" in _detail, (_status, _detail))


def redirect_handler(request):
    return httpx.Response(307, headers={"Location": "https://evil.example/x"})


with ri.RemoteInferenceClient(
    ri.RemoteConfig(url="https://worker.example.com", token="t"),
    transport=httpx.MockTransport(redirect_handler),
) as client:
    expect_raises("redirects are not followed",
                  ri.RemoteResponseError, client.health)

closed = ri.RemoteInferenceClient(
    ri.RemoteConfig(url="https://worker.example.com"),
    transport=httpx.MockTransport(health_handler),
)
closed.close()
closed.close()
expect_raises("closed client refuses requests", ri.RemoteConfigError,
              closed.health)

# ----------------------------------------------------------- multipart posts
form_seen = []


def echo_handler(request):
    form_seen.append(request)
    return httpx.Response(200, json={"results": []})


encoded = ri.EncodedImage(
    data=b"\xff\xd8\xff\xd9", filename="image.jpg",
    orig_w=1200, orig_h=800, sent_w=600, sent_h=400,
)
with ri.RemoteInferenceClient(
    ri.RemoteConfig(url="https://worker.example.com"),
    transport=httpx.MockTransport(echo_handler),
) as client:
    client.post_image("/v1/mobile-sam/segment", encoded, {
        "prompts": ["person", "car"],
        "threshold": 0.3,
        "fallback_box": True,
    })
_req = form_seen[0]
_body = _req.read()
check("post_image sends multipart with JPEG file",
      _req.headers["content-type"].startswith("multipart/form-data")
      and b'name="image"' in _body and b"image/jpeg" in _body,
      _req.headers.get("content-type"))
check("post_image JSON-encodes list fields and lowercases booleans",
      b'"person"' in _body and b"true" in _body, _body[:200])
check("post_image routes to the endpoint path",
      _req.url == "https://worker.example.com/v1/mobile-sam/segment",
      _req.url)

# ------------------------------------------------------------ image encoding
img_path = TMP / "wide.png"
Image.new("RGB", (1200, 800), (200, 30, 30)).save(img_path)
prepared = ri.prepare_image(img_path, max_side=600)
check("image is resized to the max long side",
      (prepared.orig_w, prepared.orig_h) == (1200, 800)
      and (prepared.sent_w, prepared.sent_h) == (600, 400),
      (prepared.orig_w, prepared.orig_h,
       prepared.sent_w, prepared.sent_h))
_decoded = Image.open(io.BytesIO(prepared.data))
check("encoded image is a valid JPEG at sent size",
      _decoded.format == "JPEG" and _decoded.size == (600, 400),
      (_decoded.format, _decoded.size))
check("small images are not upscaled",
      ri.prepare_image(img_path, max_side=2000).sent_w == 1200)

exif_path = TMP / "rotated.jpg"
_exif_img = Image.new("RGB", (400, 200), (10, 200, 10))
_exif = _exif_img.getexif()
_exif[274] = 6  # rotate 90 CW on display
_exif_img.save(exif_path, "JPEG", exif=_exif)
rotated = ri.prepare_image(exif_path, max_side=100)
check("EXIF orientation swaps dimensions before resizing",
      (rotated.orig_w, rotated.orig_h) == (200, 400)
      and (rotated.sent_w, rotated.sent_h) == (50, 100),
      (rotated.orig_w, rotated.orig_h,
       rotated.sent_w, rotated.sent_h))

bad_path = TMP / "bad.jpg"
bad_path.write_bytes(b"not an image")
expect_raises("unreadable image raises RemoteImageError",
              ri.RemoteImageError, lambda: ri.prepare_image(bad_path))

# -------------------------------------------------------- coordinate scaling
sample = ri.EncodedImage(
    data=b"", filename="image.jpg",
    orig_w=1200, orig_h=800, sent_w=600, sent_h=400,
)
check("box is scaled to sent coordinates",
      ri.box_to_sent(sample, [0, 0, 1200, 800])
      == [0.0, 0.0, 600.0, 400.0])
check("box is scaled back to original coordinates",
      ri.box_to_original(sample, [10, 20, 300, 200])
      == [20.0, 40.0, 600.0, 400.0])
check("rescaled box is clamped to the image",
      ri.box_to_original(sample, [-10, -10, 700, 500])
      == [0.0, 0.0, 1200.0, 800.0])
check("degenerate and malformed boxes are rejected",
      ri.box_to_original(sample, [100, 100, 100, 200]) is None
      and ri.box_to_original(sample, [300, 100, 100, 200]) is None
      and ri.box_to_original(sample, [1, 2, 3]) is None
      and ri.box_to_original(sample, ["x", 1, 2, 3]) is None)
check("points scale to sent coordinates",
      ri.points_to_sent(sample, [[1200, 800], [0, 0]])
      == [[600.0, 400.0], [0.0, 0.0]])
check("points scale back and are clamped",
      ri.points_to_original(sample, [[10, 10], [-5, 500]])
      == [[20.0, 20.0], [0.0, 800.0]])
check("invalid point shapes are rejected",
      ri.points_to_original(sample, [[1, 2], [3]]) is None
      and ri.points_to_original(sample, [["a", 2]]) is None)

# ------------------------------------------------------- image_size checking
check("matching image_size is accepted",
      ri.validate_image_size({"image_size": [600, 400]}, sample)
      == (600, 400))
expect_raises("mismatched image_size is rejected",
              ri.RemoteResponseError,
              lambda: ri.validate_image_size({"image_size": [800, 600]},
                                             sample))
expect_raises("missing image_size is rejected",
              ri.RemoteResponseError,
              lambda: ri.validate_image_size({}, sample))
expect_raises("invalid image_size is rejected",
              ri.RemoteResponseError,
              lambda: ri.validate_image_size({"image_size": [0, 400]},
                                             sample))

# ------------------------------------------------------- Grounding DINO adapter
gdino_image = TMP / "gdino_wide.jpg"
Image.new("RGB", (1200, 800), (90, 120, 150)).save(gdino_image)
gdino_requests = []
gdino_health_seen = []


def gdino_handler(request):
    if request.url.path == "/health":
        gdino_health_seen.append(request)
        return httpx.Response(200, json={
            "status": "ok", "gpu_name": "Tesla T4",
            "loaded_models": ["grounding_dino"],
        })
    gdino_requests.append(request)
    body = request.read().decode("utf-8", "replace")
    return httpx.Response(200, json={
        "api_version": "1",
        "image_size": [600, 400],
        "detections": [
            {
                "label": "person",
                "score": 0.82,
                "box": [10, 20, 300, 200],
            },
            {
                "label": "car",
                "score": 1.4,
                "box": [0, 0, 600, 400],
            },
            {
                "label": "ignored",
                "score": 0.5,
                "box": [50, 50, 50, 80],
            },
        ],
        "inference_ms": 84.2,
    })


gdino_cfg = ri.RemoteConfig(url="https://worker.example.com", token="t")
gdino = ri.RemoteGroundingDINOService(
    gdino_cfg, transport=httpx.MockTransport(gdino_handler),
    max_image_side=600,
)
progress_events = []
detections = gdino.detect(
    str(gdino_image), ["Person", "Car"], 0.35,
    lambda percent, message: progress_events.append((percent, message)),
)
check("remote Grounding DINO calls its endpoint",
      len(gdino_requests) == 1
      and gdino_requests[0].method == "POST"
      and gdino_requests[0].url.path == "/v1/grounding-dino/detect",
      gdino_requests[0].url if gdino_requests else None)
_gdino_body = gdino_requests[0].read().decode("utf-8", "replace")
check("remote Grounding DINO sends prompts JSON and threshold",
      b'["Person", "Car"]' in gdino_requests[0].content
      or '["Person", "Car"]' in _gdino_body,
      _gdino_body[:300])
check("remote Grounding DINO sends the threshold field",
      'name="threshold"' in _gdino_body and "0.35" in _gdino_body,
      _gdino_body[:300])
check("remote Grounding DINO maps labels to prompt casing",
      [d["label"] for d in detections] == ["Person", "Car"],
      [d["label"] for d in detections])
check("remote Grounding DINO rescales boxes to original coordinates",
      detections[0]["box"] == [20.0, 40.0, 600.0, 400.0]
      and detections[1]["box"] == [0.0, 0.0, 1200.0, 800.0],
      [d["box"] for d in detections])
check("remote Grounding DINO clamps scores and drops bad boxes",
      detections[0]["score"] == 0.82
      and detections[1]["score"] == 1.0
      and len(detections) == 2,
      detections)
check("remote Grounding DINO reports progress",
      progress_events and progress_events[-1][0] == 100
      and "Found 2 objects" in progress_events[-1][1],
      progress_events)
_gdino_timing = gdino.last_timing
check("remote Grounding DINO records timing fields",
      isinstance(_gdino_timing, dict)
      and set(_gdino_timing) == {
          "encode_ms", "http_ms", "server_inference_ms", "transfer_ms",
          "rescale_ms", "total_ms",
      }
      and _gdino_timing["server_inference_ms"] == 84.2
      and _gdino_timing["encode_ms"] >= 0
      and _gdino_timing["http_ms"] >= 0
      and _gdino_timing["rescale_ms"] >= 0
      and _gdino_timing["total_ms"] >= _gdino_timing["http_ms"]
      and abs(_gdino_timing["total_ms"] - (
          _gdino_timing["encode_ms"] + _gdino_timing["http_ms"]
          + _gdino_timing["rescale_ms"]
      )) <= 0.05
      and abs(_gdino_timing["transfer_ms"] - max(
          0.0, _gdino_timing["http_ms"] - _gdino_timing["server_inference_ms"]
      )) <= 0.01,
      _gdino_timing)

gdino_requests.clear()
empty = gdino.detect(str(gdino_image), ["  "], 0.3)
check("remote Grounding DINO empty prompts skip the network",
      empty == [] and not gdino_requests and gdino.last_timing is None,
      (empty, gdino.last_timing))
expect_raises("invalid threshold is rejected", ri.RemoteConfigError,
              lambda: gdino.detect(str(gdino_image), ["person"], 1.5))
expect_raises("unreadable image fails before upload", ri.RemoteImageError,
              lambda: gdino.detect(str(TMP / "missing.jpg"), ["person"], 0.3))
check("failed local preprocessing does not call the worker",
      not gdino_requests)

# Response contract failures.
def _gdino_response(payload):
    return ri.RemoteGroundingDINOService(
        gdino_cfg,
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json=payload)
        ),
        max_image_side=600,
    ).detect(str(gdino_image), ["person"], 0.3)


expect_raises("missing api_version is rejected", ri.RemoteResponseError,
              lambda: _gdino_response({
                  "image_size": [600, 400], "detections": [],
              }))
expect_raises("mismatched image_size is rejected", ri.RemoteResponseError,
              lambda: _gdino_response({
                  "api_version": "1", "image_size": [1024, 682],
                  "detections": [],
              }))
expect_raises("missing detections list is rejected", ri.RemoteResponseError,
              lambda: _gdino_response({
                  "api_version": "1", "image_size": [600, 400],
              }))
expect_raises("non-object detection is rejected", ri.RemoteResponseError,
              lambda: _gdino_response({
                  "api_version": "1", "image_size": [600, 400],
                  "detections": ["bad"],
              }))
expect_raises("empty detection label is rejected", ri.RemoteResponseError,
              lambda: _gdino_response({
                  "api_version": "1", "image_size": [600, 400],
                  "detections": [{"label": " ", "score": 0.5,
                                  "box": [1, 1, 10, 10]}],
              }))
expect_raises("non-numeric score is rejected", ri.RemoteResponseError,
              lambda: _gdino_response({
                  "api_version": "1", "image_size": [600, 400],
                  "detections": [{"label": "a", "score": "high",
                                  "box": [1, 1, 10, 10]}],
              }))

_no_ms_service = ri.RemoteGroundingDINOService(
    gdino_cfg,
    transport=httpx.MockTransport(lambda request: httpx.Response(200, json={
        "api_version": "1", "image_size": [600, 400], "detections": [],
    })),
    max_image_side=600,
)
_no_ms_service.detect(str(gdino_image), ["person"], 0.3)
check("missing inference_ms defaults server time to zero",
      _no_ms_service.last_timing["server_inference_ms"] == 0.0
      and _no_ms_service.last_timing["transfer_ms"]
      == _no_ms_service.last_timing["http_ms"],
      _no_ms_service.last_timing)
_no_ms_service.unload()

check("remote Grounding DINO health check works",
      gdino.health().get("gpu_name") == "Tesla T4" and gdino_health_seen)
gdino.unload()
check("remote Grounding DINO unload closes its client",
      gdino._client is None and gdino.last_timing is None)
gdino_requests.clear()
gdino.detect(str(gdino_image), ["person"], 0.3)
gdino.unload()
check("remote Grounding DINO can be reused after unload",
      len(gdino_requests) == 1)

# ------------------------------------------------------------ MobileSAM adapter
ms_image = TMP / "sam_wide.jpg"
Image.new("RGB", (1200, 800), (30, 90, 190)).save(ms_image)
ms_requests = []
ms_mode = {"mode": "polygon", "payload": None}


def mobile_sam_handler(request):
    if request.url.path == "/health":
        return httpx.Response(200, json={
            "status": "ok", "gpu_name": "Tesla T4",
        })
    ms_requests.append(request)
    if ms_mode["payload"] is not None:
        return httpx.Response(200, json=ms_mode["payload"])
    if ms_mode["mode"] == "polygon":
        return httpx.Response(200, json={
            "api_version": "1",
            "image_size": [600, 400],
            "results": [{
                "index": 0,
                "label": "Person",
                "score": 0.91,
                "points": [[10, 10], [100, 10], [100, 100], [10, 100]],
            }],
            "skipped": [1],
            "inference_ms": 42.5,
        })
    return httpx.Response(200, json={
        "api_version": "1",
        "image_size": [600, 400],
        "results": [{
            "index": 0,
            "label": "Person",
            "score": 0.91,
            "points": [[100, 50], [200, 50], [200, 150], [100, 150]],
        }],
        "skipped": [],
        "inference_ms": 42.5,
    })


ms_cfg = ri.RemoteConfig(url="https://worker.example.com", token="t")
sam = ri.RemoteMobileSAMService(
    ms_cfg, transport=httpx.MockTransport(mobile_sam_handler),
    max_image_side=600,
)
ms_progress = []
ms_boxes = [
    [120, 80, 600, 400],
    [50, 50, 50, 60],
    [600, 400, 1200, 800],
]
ms_labels = ["Person", "Degenerate", "Car"]
entries = sam.segment_labeled(
    str(ms_image), ms_boxes, ms_labels,
    lambda percent, message: ms_progress.append((percent, message)),
    min_score=0.2,
)
_sam_req = ms_requests[0]
_sam_body = _sam_req.read()
check("remote MobileSAM calls its endpoint",
      _sam_req.url.path == "/v1/mobile-sam/segment"
      and _sam_req.method == "POST",
      _sam_req.url)
check("remote MobileSAM scales prompt boxes and filters degenerate ones",
      b'[[60.0, 40.0, 300.0, 200.0], [300.0, 200.0, 600.0, 400.0]]'
      in _sam_body,
      _sam_body[:500])
check("remote MobileSAM sends labels, min_score and mode",
      b'["Person", "Car"]' in _sam_body
      and b'name="min_score"' in _sam_body and b"0.2" in _sam_body
      and b'name="mode"' in _sam_body and b"polygon" in _sam_body,
      _sam_body[:500])
check("remote MobileSAM rescales polygons and preserves prompt index",
      entries == [(
          0, "Person",
          [[20.0, 20.0], [200.0, 20.0], [200.0, 200.0], [20.0, 200.0]],
      )],
      entries)
check("remote MobileSAM tracks skipped labels and indices",
      sam.last_skipped_labels == ["Degenerate", "Car"]
      and sam.last_skipped == [1, 2],
      (sam.last_skipped_labels, sam.last_skipped))
check("remote MobileSAM reports progress",
      ms_progress and ms_progress[-1][0] == 100
      and "Generated 1 mask(s)" in ms_progress[-1][1],
      ms_progress)
_sam_timing = sam.last_timing
check("remote MobileSAM records timing with server inference time",
      isinstance(_sam_timing, dict)
      and _sam_timing["server_inference_ms"] == 42.5
      and _sam_timing["total_ms"] >= _sam_timing["http_ms"] >= 0
      and _sam_timing["encode_ms"] >= 0,
      _sam_timing)

ms_requests.clear()
ms_mode["mode"] = "oriented"
oriented = sam.segment_oriented(str(ms_image), [ms_boxes[0]], ["Person"])
check("remote MobileSAM oriented mode requests oriented",
      b'name="mode"' in ms_requests[0].read()
      and b"oriented" in ms_requests[0].content,
      ms_requests[0].content[:300])
check("remote MobileSAM rescales oriented corners to original space",
      len(oriented) == 1 and oriented[0][0] == 0
      and oriented[0][1] == "Person"
      and sorted(oriented[0][2]) == [
          [200.0, 100.0], [200.0, 300.0],
          [400.0, 100.0], [400.0, 300.0],
      ],
      oriented)
check("remote MobileSAM canonicalizes oriented corner order",
      oriented and oriented[0][2][0] == [200.0, 100.0]
      and oriented[0][2][1] == [400.0, 100.0],
      oriented[0][2] if oriented else None)

ms_requests.clear()
ms_mode["mode"] = "polygon"
ms_mode["payload"] = {
    "api_version": "1",
    "image_size": [600, 400],
    "results": [{
        "index": 0,
        "label": "",
        "score": 0.91,
        "points": [[10, 10], [100, 10], [100, 100], [10, 100]],
    }],
    "skipped": [],
}
polygons = sam.segment_polygons(str(ms_image), [ms_boxes[0]])
ms_mode["payload"] = None
check("remote MobileSAM segment_polygons returns polygons",
      len(polygons) == 1 and len(polygons[0]) == 4
      and b"polygon" in ms_requests[0].read(), polygons)

ms_requests.clear()
empty_sam = sam.segment_labeled(str(ms_image), [], [])
check("remote MobileSAM empty boxes skip the network",
      empty_sam == [] and not ms_requests)
check("remote MobileSAM health works",
      sam.health().get("gpu_name") == "Tesla T4")
expect_raises("invalid min_score is rejected", ri.RemoteConfigError,
              lambda: sam.segment_labeled(str(ms_image), [ms_boxes[0]], ["a"],
                                          min_score=float("nan")))
expect_raises("unreadable image fails before upload", ri.RemoteImageError,
              lambda: sam.segment_labeled(str(TMP / "nope.jpg"),
                                          [ms_boxes[0]], ["a"]))

# Malformed / contract-breaking MobileSAM responses.
def _sam_response(payload, mode="polygon"):
    ms_mode["mode"] = mode
    ms_mode["payload"] = payload
    try:
        return sam.segment_labeled(str(ms_image), [ms_boxes[0]], ["Person"])
    finally:
        ms_mode["payload"] = None


expect_raises("MobileSAM missing api_version is rejected",
              ri.RemoteResponseError,
              lambda: _sam_response({
                  "image_size": [600, 400], "results": [], "skipped": [],
              }))
expect_raises("MobileSAM mismatched image_size is rejected",
              ri.RemoteResponseError,
              lambda: _sam_response({
                  "api_version": "1", "image_size": [1200, 800],
                  "results": [], "skipped": [],
              }))
expect_raises("MobileSAM non-list results is rejected",
              ri.RemoteResponseError,
              lambda: _sam_response({
                  "api_version": "1", "image_size": [600, 400],
                  "results": {}, "skipped": [],
              }))
expect_raises("MobileSAM out-of-range result index is rejected",
              ri.RemoteResponseError,
              lambda: _sam_response({
                  "api_version": "1", "image_size": [600, 400],
                  "results": [{
                      "index": 5, "label": "Person", "points": [],
                  }], "skipped": [],
              }))
expect_raises("MobileSAM duplicate result index is rejected",
              ri.RemoteResponseError,
              lambda: _sam_response({
                  "api_version": "1", "image_size": [600, 400],
                  "results": [
                      {"index": 0, "label": "a", "points": []},
                      {"index": 0, "label": "b", "points": []},
                  ], "skipped": [],
              }))
expect_raises("MobileSAM out-of-range skipped index is rejected",
              ri.RemoteResponseError,
              lambda: _sam_response({
                  "api_version": "1", "image_size": [600, 400],
                  "results": [], "skipped": [3],
              }))
expect_raises("MobileSAM non-numeric score is rejected",
              ri.RemoteResponseError,
              lambda: _sam_response({
                  "api_version": "1", "image_size": [600, 400],
                  "results": [{
                      "index": 0, "label": "a", "score": "bad",
                      "points": [[1, 1], [2, 2], [3, 1]],
                  }], "skipped": [],
              }))

# Unusable polygon points are skipped, uncovered boxes are recorded too.
bad_geom = _sam_response({
    "api_version": "1", "image_size": [600, 400],
    "results": [{
        "index": 0, "label": "Person",
        "points": [[1, 1], [2, 2]],
    }],
    "skipped": [],
})
check("MobileSAM records bad geometry and omitted boxes as skipped",
      bad_geom == []
      and sam.last_skipped_labels == ["Person"]
      and sam.last_skipped == [0],
      (bad_geom, sam.last_skipped_labels, sam.last_skipped))

sam.unload()
check("remote MobileSAM unload closes its client", sam._client is None)

# ------------------------------------------------------------ Prompt OBB adapter
obb_image = TMP / "obb_wide.jpg"
Image.new("RGB", (1200, 800), (150, 60, 30)).save(obb_image)
obb_requests = []
obb_payload = {"set": None}


def prompt_obb_handler(request):
    if request.url.path == "/health":
        return httpx.Response(200, json={
            "status": "ok", "gpu_name": "Tesla T4",
        })
    obb_requests.append(request)
    if obb_payload["set"] is not None:
        return httpx.Response(200, json=obb_payload["set"])
    return httpx.Response(200, json={
        "api_version": "1",
        "image_size": [600, 400],
        "shapes": [
            {
                "label": "Boat",
                "shape_type": "oriented_rectangle",
                "points": [[100, 50], [200, 50], [200, 150], [100, 150]],
            },
            {
                "label": "Person",
                "shape_type": "rectangle",
                "points": [[20, 30], [120, 180]],
            },
            {
                "label": "Bad",
                "shape_type": "oriented_rectangle",
                "points": [[1, 1], [2, 2]],
            },
        ],
        "fallback_count": 1,
        "dropped_count": 2,
        "inference_ms": 130.0,
    })


obb_cfg = ri.RemoteConfig(url="https://worker.example.com", token="t")
obb = ri.RemotePromptObbService(
    obb_cfg, transport=httpx.MockTransport(prompt_obb_handler),
    max_image_side=600,
)
obb_progress = []
obb_result = obb.run(
    str(obb_image), ["Boat", "Person"],
    threshold=0.4, min_mask_score=0.25, fallback_box=True,
    progress_callback=lambda percent, message: obb_progress.append(
        (percent, message)
    ),
)
_obb_req = obb_requests[0]
_obb_body = _obb_req.read()
check("remote Prompt OBB calls the combined endpoint once",
      len(obb_requests) == 1
      and _obb_req.url.path == "/v1/prompt-obb/detect",
      _obb_req.url)
check("remote Prompt OBB sends prompts and numeric/bool fields",
      b'["Boat", "Person"]' in _obb_body
      and b'name="threshold"' in _obb_body and b"0.4" in _obb_body
      and b'name="min_mask_score"' in _obb_body and b"0.25" in _obb_body
      and b'name="fallback_box"' in _obb_body and b"true" in _obb_body,
      _obb_body[:500])
check("remote Prompt OBB returns fallback and dropped counts",
      obb_result["fallback_count"] == 1
      and obb_result["dropped_count"] == 2,
      obb_result)
check("remote Prompt OBB converts oriented and rectangle shapes",
      len(obb_result["shapes"]) == 2
      and obb_result["shapes"][0]["shape_type"] == "oriented_rectangle"
      and obb_result["shapes"][1]["shape_type"] == "rectangle",
      obb_result["shapes"])
_oriented_points = obb_result["shapes"][0]["points"]
_rectangle_points = obb_result["shapes"][1]["points"]
check("remote Prompt OBB rescales and canonicalizes oriented points",
      sorted(_oriented_points) == [
          [200.0, 100.0], [200.0, 300.0],
          [400.0, 100.0], [400.0, 300.0],
      ] and _oriented_points[0] == [200.0, 100.0]
      and _oriented_points[1] == [400.0, 100.0],
      _oriented_points)
check("remote Prompt OBB rescales rectangle boxes",
      _rectangle_points == [[40.0, 60.0], [240.0, 360.0]],
      _rectangle_points)
check("remote Prompt OBB shape dicts match controller format",
      obb_result["shapes"][0]["label"] == "Boat"
      and obb_result["shapes"][1]["label"] == "Person"
      and all(
          set(shape) >= {
              "label", "points", "group_id", "description",
              "shape_type", "flags", "mask",
          }
          for shape in obb_result["shapes"]
      ),
      obb_result["shapes"])
check("remote Prompt OBB drops malformed geometry but keeps counts",
      len(obb_result["shapes"]) == 2)
check("remote Prompt OBB reports progress",
      obb_progress and obb_progress[-1][0] == 100
      and "Found 2 shape(s)" in obb_progress[-1][1],
      obb_progress)
_obb_timing = obb.last_timing
check("remote Prompt OBB records timing with server inference time",
      isinstance(_obb_timing, dict)
      and _obb_timing["server_inference_ms"] == 130.0
      and _obb_timing["total_ms"] >= _obb_timing["http_ms"] >= 0
      and _obb_timing["rescale_ms"] >= 0,
      _obb_timing)

obb_requests.clear()
empty_obb = obb.run(str(obb_image), ["  "])
check("remote Prompt OBB empty prompts skip the network",
      empty_obb == {"shapes": [], "fallback_count": 0, "dropped_count": 0}
      and not obb_requests, empty_obb)
expect_raises("Prompt OBB invalid threshold is rejected",
              ri.RemoteConfigError,
              lambda: obb.run(str(obb_image), ["boat"], threshold=2.0))
expect_raises("Prompt OBB invalid mask score is rejected",
              ri.RemoteConfigError,
              lambda: obb.run(str(obb_image), ["boat"], min_mask_score=-0.1))
expect_raises("Prompt OBB unreadable image fails before upload",
              ri.RemoteImageError,
              lambda: obb.run(str(TMP / "missing_obb.jpg"), ["boat"]))

# Prompt OBB contract failures.
def _obb_response(payload):
    obb_payload["set"] = payload
    try:
        return obb.run(str(obb_image), ["boat"])
    finally:
        obb_payload["set"] = None


expect_raises("Prompt OBB missing api_version is rejected",
              ri.RemoteResponseError,
              lambda: _obb_response({
                  "image_size": [600, 400], "shapes": [],
                  "fallback_count": 0, "dropped_count": 0,
              }))
expect_raises("Prompt OBB missing shapes list is rejected",
              ri.RemoteResponseError,
              lambda: _obb_response({
                  "api_version": "1", "image_size": [600, 400],
                  "fallback_count": 0, "dropped_count": 0,
              }))
expect_raises("Prompt OBB unknown shape_type is rejected",
              ri.RemoteResponseError,
              lambda: _obb_response({
                  "api_version": "1", "image_size": [600, 400],
                  "shapes": [{
                      "label": "a", "shape_type": "polygon",
                      "points": [[1, 1], [2, 2], [3, 1]],
                  }],
                  "fallback_count": 0, "dropped_count": 0,
              }))
expect_raises("Prompt OBB missing fallback_count is rejected",
              ri.RemoteResponseError,
              lambda: _obb_response({
                  "api_version": "1", "image_size": [600, 400],
                  "shapes": [], "dropped_count": 0,
              }))
expect_raises("Prompt OBB boolean count is rejected",
              ri.RemoteResponseError,
              lambda: _obb_response({
                  "api_version": "1", "image_size": [600, 400],
                  "shapes": [], "fallback_count": True,
                  "dropped_count": 0,
              }))

check("remote Prompt OBB health works",
      obb.health().get("gpu_name") == "Tesla T4")
obb.unload()
check("remote Prompt OBB unload closes its client", obb._client is None)

# ------------------------------------------------------------ YOLO-E adapter
yoloe_image = TMP / "yoloe_wide.jpg"
Image.new("RGB", (1200, 800), (60, 60, 140)).save(yoloe_image)
yoloe_requests = []
yoloe_payload = {"set": None, "output": "polygon"}


def yoloe_handler(request):
    if request.url.path == "/health":
        return httpx.Response(200, json={
            "status": "ok", "gpu_name": "Tesla T4",
        })
    yoloe_requests.append(request)
    if yoloe_payload["set"] is not None:
        return httpx.Response(200, json=yoloe_payload["set"])
    if yoloe_payload["output"] == "rectangle":
        shapes = [{
            "label": "person",
            "shape_type": "rectangle",
            "points": [[20, 30], [120, 180]],
        }]
    else:
        shapes = [
            {
                "label": "person",
                "shape_type": "polygon",
                "points": [[10, 10], [100, 10], [100, 100]],
            },
            {
                "label": "bad",
                "shape_type": "polygon",
                "points": [[1, 1], [2, 2]],
            },
        ]
    return httpx.Response(200, json={
        "api_version": "1",
        "image_size": [600, 400],
        "shapes": shapes,
        "inference_ms": 55.0,
    })


yoloe_cfg = ri.RemoteConfig(url="https://worker.example.com", token="t")
yoloe = ri.RemoteYOLOEService(
    yoloe_cfg, "/models/yoloe-26s-seg.pt",
    transport=httpx.MockTransport(yoloe_handler),
    max_image_side=600,
)
check("remote YOLO-E derives the upload model_name from the path",
      yoloe.model_name == "yoloe-26s-seg.pt", yoloe.model_name)
yoloe_progress = []
prepared = yoloe.prepare(
    ["person", "person", " car ", ""],
    lambda percent, message: yoloe_progress.append((percent, message)),
)
check("remote YOLO-E prepare deduplicates prompts locally",
      prepared == {"prompts": ["person", "car"]},
      prepared)
expect_raises("YOLO-E prepare rejects empty prompts", ri.RemoteConfigError,
              lambda: yoloe.prepare([" ", ""]))
expect_raises("YOLO-E visual mode is rejected in Phase 1",
              ri.RemoteConfigError,
              lambda: yoloe.prepare_visual([{"image_path": "x"}]))
check("remote YOLO-E empty/visual prep does not call the network",
      not yoloe_requests)

yoloe_requests.clear()
yoloe_payload["output"] = "polygon"
yoloe_shapes = yoloe.predict(
    str(yoloe_image), None, conf=0.3, iou=0.5, output="polygon",
    progress_callback=lambda percent, message: yoloe_progress.append(
        (percent, message)
    ),
)
_req = yoloe_requests[0]
_body = _req.read()
check("remote YOLO-E calls its endpoint",
      _req.method == "POST" and _req.url.path == "/v1/yoloe/predict",
      _req.url)
check("remote YOLO-E sends model_name and prompts JSON",
      b'name="model_name"' in _body
      and b"yoloe-26s-seg.pt" in _body
      and b'["person", "car"]' in _body,
      _body[:500])
check("remote YOLO-E sends conf, iou and output",
      b'name="conf"' in _body and b"0.3" in _body
      and b'name="iou"' in _body and b"0.5" in _body
      and b'name="output"' in _body and b"polygon" in _body,
      _body[:500])
check("remote YOLO-E rescales polygons and drops invalid ones",
      yoloe_shapes == [{
          "label": "person",
          "points": [[20.0, 20.0], [200.0, 20.0], [200.0, 200.0]],
          "group_id": None,
          "description": "",
          "shape_type": "polygon",
          "flags": {},
          "mask": None,
      }],
      yoloe_shapes)
check("remote YOLO-E reports progress",
      yoloe_progress and yoloe_progress[-1][0] == 100
      and "Found 1 shape(s)" in yoloe_progress[-1][1],
      yoloe_progress)
_yoloe_timing = yoloe.last_timing
check("remote YOLO-E records timing with server inference time",
      isinstance(_yoloe_timing, dict)
      and _yoloe_timing["server_inference_ms"] == 55.0
      and _yoloe_timing["total_ms"] >= _yoloe_timing["http_ms"] >= 0
      and _yoloe_timing["encode_ms"] >= 0,
      _yoloe_timing)

yoloe_requests.clear()
yoloe_payload["output"] = "rectangle"
rect_shapes = yoloe.predict(str(yoloe_image), ["person"], 0.25, 0.45,
                            output="rectangle")
check("remote YOLO-E rectangle output sends the rectangle mode",
      b"rectangle" in yoloe_requests[0].read(), rect_shapes)
check("remote YOLO-E rescales rectangle boxes to original coordinates",
      rect_shapes == [{
          "label": "person",
          "points": [[40.0, 60.0], [240.0, 360.0]],
          "group_id": None,
          "description": "",
          "shape_type": "rectangle",
          "flags": {},
          "mask": None,
      }],
      rect_shapes)
check("remote YOLO-E health works",
      yoloe.health().get("gpu_name") == "Tesla T4")

expect_raises("YOLO-E invalid output is rejected", ri.RemoteConfigError,
              lambda: yoloe.predict(str(yoloe_image), None, output="obb"))
expect_raises("YOLO-E invalid conf is rejected", ri.RemoteConfigError,
              lambda: yoloe.predict(str(yoloe_image), None, conf=1.5))
expect_raises("YOLO-E invalid iou is rejected", ri.RemoteConfigError,
              lambda: yoloe.predict(str(yoloe_image), None, iou=-0.1))
expect_raises("YOLO-E predict before prepare is rejected",
              ri.RemoteConfigError,
              lambda: ri.RemoteYOLOEService(
                  yoloe_cfg, "m.pt",
                  transport=httpx.MockTransport(yoloe_handler),
              ).predict(str(yoloe_image), None))
expect_raises("YOLO-E unreadable image fails before upload",
              ri.RemoteImageError,
              lambda: yoloe.predict(str(TMP / "missing_yoloe.jpg"), None))

# YOLO-E contract failures.
def _yoloe_response(payload):
    yoloe_payload["set"] = payload
    try:
        return yoloe.predict(str(yoloe_image), None)
    finally:
        yoloe_payload["set"] = None


expect_raises("YOLO-E missing api_version is rejected",
              ri.RemoteResponseError,
              lambda: _yoloe_response({
                  "image_size": [600, 400], "shapes": [],
              }))
expect_raises("YOLO-E mismatched image_size is rejected",
              ri.RemoteResponseError,
              lambda: _yoloe_response({
                  "api_version": "1", "image_size": [1200, 800],
                  "shapes": [],
              }))
expect_raises("YOLO-E non-list shapes is rejected",
              ri.RemoteResponseError,
              lambda: _yoloe_response({
                  "api_version": "1", "image_size": [600, 400],
                  "shapes": {},
              }))
expect_raises("YOLO-E unknown shape_type is rejected",
              ri.RemoteResponseError,
              lambda: _yoloe_response({
                  "api_version": "1", "image_size": [600, 400],
                  "shapes": [{
                      "label": "person", "shape_type": "oriented_rectangle",
                      "points": [[1, 1], [2, 2], [3, 1], [1, 2]],
                  }],
              }))
expect_raises("YOLO-E invalid label is rejected",
              ri.RemoteResponseError,
              lambda: _yoloe_response({
                  "api_version": "1", "image_size": [600, 400],
                  "shapes": [{
                      "label": 42, "shape_type": "polygon",
                      "points": [[1, 1], [2, 2], [3, 1]],
                  }],
              }))

yoloe.unload()
check("remote YOLO-E unload closes client and clears prompts",
      yoloe._client is None and yoloe._prompts == [])
yoloe_requests.clear()
yoloe_payload["output"] = "polygon"
yoloe.predict(str(yoloe_image), ["person"], output="polygon")
check("remote YOLO-E predict works after unload",
      len(yoloe_requests) == 1)

# ------------------------------------------------------- image prefetch (Batch 2)
pf_one = TMP / "pf_one.jpg"
pf_two = TMP / "pf_two.png"
pf_three = TMP / "pf_three.jpg"
Image.new("RGB", (200, 100), (40, 80, 120)).save(pf_one)
Image.new("RGB", (300, 300), (120, 80, 40)).save(pf_two)
Image.new("RGB", (160, 240), (80, 120, 40)).save(pf_three)

with ri.ImagePrefetcher(
    [pf_one, pf_two, pf_three], max_side=100,
) as prefetcher:
    check("prefetcher caps buffered prepared images at two",
          prefetcher._queue.maxsize == 2 and len(prefetcher) == 3,
          prefetcher._queue.maxsize)
    pf_results = [prefetcher.take(), prefetcher.take(), prefetcher.take()]
    check("prefetcher preserves input order and resizes each image",
          [(img.orig_w, img.orig_h, img.sent_w, img.sent_h)
           for img in pf_results]
          == [(200, 100, 100, 50), (300, 300, 100, 100),
              (160, 240, 67, 100)],
          [(img.orig_w, img.orig_h, img.sent_w, img.sent_h)
           for img in pf_results])
    check("prefetcher records encode time on each prepared image",
          all(isinstance(img.encode_ms, float) and img.encode_ms >= 0
              for img in pf_results),
          [img.encode_ms for img in pf_results])
    try:
        prefetcher.take()
    except StopIteration:
        _pf_exhausted = True
    else:
        _pf_exhausted = False
    check("prefetcher signals exhaustion after the last image",
          _pf_exhausted)

missing_pf = TMP / "missing_pf.jpg"
with ri.ImagePrefetcher(
    [pf_one, missing_pf, pf_two], max_side=100,
) as prefetcher:
    first = prefetcher.take()
    try:
        prefetcher.take()
    except ri.RemoteImageError:
        _pf_error = True
    else:
        _pf_error = False
    after_error = prefetcher.take()
check("prefetcher yields per-image encode errors in order and continues",
      _pf_error
      and first.sent_w == 100
      and after_error.sent_w == 100,
      _pf_error)

cancel_prefetch = ri.ImagePrefetcher(
    [pf_one, pf_two, pf_three, pf_one, pf_two, pf_three], max_side=100,
)
cancel_prefetch.cancel()
try:
    cancel_prefetch.take()
except InterruptedError:
    _pf_cancelled = True
else:
    _pf_cancelled = False
cancel_prefetch.close()
cancel_prefetch.close()
check("cancelled prefetcher wakes consumer and stops producing",
      _pf_cancelled and not cancel_prefetch._thread.is_alive()
      and cancel_prefetch._queue.empty(),
      (_pf_cancelled, cancel_prefetch._thread.is_alive()))

# Adapters consume pre-encoded images without re-encoding and keep timing.
gdino_encoded = ri.prepare_image(str(gdino_image), max_side=600)
_gdino_encoded_bytes = gdino_encoded.data
_gdino_seen_bytes = []


def gdino_encoded_handler(request):
    _gdino_seen_bytes.append(b"image/jpeg" in request.read())
    return httpx.Response(200, json={
        "api_version": "1", "image_size": [600, 400],
        "detections": [], "inference_ms": 12.0,
    })


service_encoded = ri.RemoteGroundingDINOService(
    gdino_cfg, transport=httpx.MockTransport(gdino_encoded_handler),
    max_image_side=600,
)
service_encoded.detect(
    str(TMP / "does-not-exist.jpg"), ["person"], 0.3,
    encoded=gdino_encoded,
)
check("pre-encoded adapter skips local image read and keeps encode time",
      service_encoded.last_timing
      and service_encoded.last_timing["encode_ms"]
      == gdino_encoded.encode_ms
      and service_encoded.last_timing["server_inference_ms"] == 12.0
      and _gdino_seen_bytes == [True]
      and len(_gdino_encoded_bytes) > 0,
      (service_encoded.last_timing, _gdino_seen_bytes))
service_encoded.unload()

# MobileSAM, Prompt OBB and YOLO-E accept pre-encoded images too.
encoded_for_sam = ri.prepare_image(str(ms_image), max_side=600)
sam_encoded = ri.RemoteMobileSAMService(
    ms_cfg, transport=httpx.MockTransport(lambda request: httpx.Response(
        200, json={
            "api_version": "1", "image_size": [600, 400],
            "results": [], "skipped": [], "inference_ms": 9.0,
        },
    )),
    max_image_side=600,
)
sam_encoded.segment_labeled(
    str(TMP / "no-such-sam.jpg"), [[10, 10, 40, 40]], ["cat"],
    encoded=encoded_for_sam,
)
check("remote MobileSAM accepts a pre-encoded image and timing",
      sam_encoded.last_timing
      and sam_encoded.last_timing["encode_ms"]
      == encoded_for_sam.encode_ms
      and sam_encoded.last_timing["server_inference_ms"] == 9.0,
      sam_encoded.last_timing)
sam_encoded.unload()

encoded_for_obb = ri.prepare_image(str(obb_image), max_side=600)
obb_encoded = ri.RemotePromptObbService(
    cfg, transport=httpx.MockTransport(lambda request: httpx.Response(
        200, json={
            "api_version": "1", "image_size": [600, 400],
            "shapes": [], "fallback_count": 0, "dropped_count": 0,
            "inference_ms": 7.0,
        },
    )),
    max_image_side=600,
)
obb_encoded.run(
    str(TMP / "no-such-obb.jpg"), ["cat"], encoded=encoded_for_obb,
)
check("remote Prompt OBB accepts a pre-encoded image and timing",
      obb_encoded.last_timing
      and obb_encoded.last_timing["encode_ms"]
      == encoded_for_obb.encode_ms
      and obb_encoded.last_timing["server_inference_ms"] == 7.0,
      obb_encoded.last_timing)
obb_encoded.unload()

encoded_for_yoloe = ri.prepare_image(str(yoloe_image), max_side=600)
yoloe_encoded = ri.RemoteYOLOEService(
    yoloe_cfg, "/models/yoloe-26s-seg.pt",
    transport=httpx.MockTransport(lambda request: httpx.Response(
        200, json={
            "api_version": "1", "image_size": [600, 400],
            "shapes": [], "inference_ms": 6.0,
        },
    )),
    max_image_side=600,
)
yoloe_encoded.prepare(["person"])
yoloe_encoded.predict(
    str(TMP / "no-such-yoloe.jpg"), None, 0.25, 0.45, "polygon",
    encoded=encoded_for_yoloe,
)
check("remote YOLO-E accepts a pre-encoded image and timing",
      yoloe_encoded.last_timing
      and yoloe_encoded.last_timing["encode_ms"]
      == encoded_for_yoloe.encode_ms
      and yoloe_encoded.last_timing["server_inference_ms"] == 6.0,
      yoloe_encoded.last_timing)
yoloe_encoded.unload()

# ------------------------------------------------------- batch adapters (Batch 5)
# post_image_batch multipart + client-side validation.
batch_seen = []


def batch_echo_handler(request):
    batch_seen.append(request)
    return httpx.Response(200, json={
        "api_version": "1", "results": [], "batch_inference_ms": 5.0,
    })


batch_cfg = ri.RemoteConfig(url="https://worker.example.com", token="t")
batch_encoded_a = ri.prepare_image(str(pf_one), max_side=100)
batch_encoded_b = ri.prepare_image(str(pf_two), max_side=100)

with ri.RemoteInferenceClient(
    batch_cfg, transport=httpx.MockTransport(batch_echo_handler),
) as batch_client:
    batch_client.post_image_batch("/v1/grounding-dino/detect-batch", [
        {"request_id": "a", "encoded": batch_encoded_a,
         "fields": {"prompts": ["person"], "threshold": 0.3}},
        {"request_id": "b", "encoded": batch_encoded_b,
         "fields": {"prompts": ["person"], "threshold": 0.3}},
    ])
_batch_body = batch_seen[0].read()
check("post_image_batch uploads repeated images and items manifest",
      batch_seen[0].url.path == "/v1/grounding-dino/detect-batch"
      and batch_seen[0].headers["content-type"].startswith("multipart/form-data")
      and _batch_body.count(b'name="images"') == 2
      and b'name="items"' in _batch_body
      and b'"request_id": "a"' in _batch_body
      and b'"request_id": "b"' in _batch_body,
      _batch_body[:600])

expect_raises("post_image_batch rejects empty items", ri.RemoteConfigError,
              lambda: batch_client.post_image_batch("/v1/x-batch", []))
expect_raises("post_image_batch rejects too many items", ri.RemoteConfigError,
              lambda: batch_client.post_image_batch(
                  "/v1/x-batch",
                  [{"request_id": f"r{i}", "encoded": batch_encoded_a}
                   for i in range(5)],
              ))
expect_raises("post_image_batch rejects duplicate request_id",
              ri.RemoteConfigError,
              lambda: batch_client.post_image_batch("/v1/x-batch", [
                  {"request_id": "dup", "encoded": batch_encoded_a},
                  {"request_id": "dup", "encoded": batch_encoded_b},
              ]))
expect_raises("post_image_batch rejects empty request_id",
              ri.RemoteConfigError,
              lambda: batch_client.post_image_batch("/v1/x-batch", [
                  {"request_id": " ", "encoded": batch_encoded_a},
              ]))
expect_raises("post_image_batch rejects non-encoded images",
              ri.RemoteConfigError,
              lambda: batch_client.post_image_batch("/v1/x-batch", [
                  {"request_id": "a", "encoded": "nope"},
              ]))

# Grounding DINO batch: mixed outcomes, order and timing.
gdino_batch_requests = []


def gdino_batch_handler(request):
    gdino_batch_requests.append(request)
    return httpx.Response(200, json={
        "api_version": "1",
        "batch_inference_ms": 100.0,
        "results": [
            {"request_id": "ok1", "status": "ok",
             "image_size": [600, 400], "inference_ms": 30.0,
             "detections": [{"label": "person", "score": 0.8,
                             "box": [10, 20, 300, 200]}],
             "api_version": "1"},
            {"request_id": "workererr", "status": "error",
             "error": {"code": "invalid_image",
                       "message": "Upload is not a readable image."}},
            {"request_id": "badgeom", "status": "ok",
             "image_size": [1024, 682], "inference_ms": 10.0,
             "detections": []},
        ],
    })


gdino_batch = ri.RemoteGroundingDINOService(
    gdino_cfg, transport=httpx.MockTransport(gdino_batch_handler),
    max_image_side=600,
)
missing_batch_image = str(TMP / "missing_batch_img.jpg")
expect_raises("Grounding DINO batch rejects more than MAX_BATCH_SIZE items",
              ri.RemoteConfigError,
              lambda: gdino_batch.detect_batch(
                  [{"request_id": f"r{i}", "image_path": str(gdino_image)}
                   for i in range(5)],
                  ["Person"], 0.35,
              ))
gdino_batch_requests.clear()
batch_dets = gdino_batch.detect_batch([
    {"request_id": "ok1", "image_path": str(gdino_image)},
    {"request_id": "missing", "image_path": missing_batch_image},
    {"request_id": "workererr", "image_path": str(gdino_image)},
    {"request_id": "badgeom", "image_path": str(gdino_image)},
], ["Person"], 0.35)
check("Grounding DINO batch isolates local, worker and geometry errors",
      list(batch_dets) == ["ok1", "missing", "workererr", "badgeom"]
      and batch_dets["ok1"]["status"] == "ok"
      and batch_dets["ok1"]["detections"] == [{
          "label": "Person", "score": 0.8,
          "box": [20.0, 40.0, 600.0, 400.0],
      }]
      and batch_dets["missing"]["status"] == "error"
      and batch_dets["missing"]["error"]["code"] == "invalid_image"
      and batch_dets["workererr"]["status"] == "error"
      and batch_dets["workererr"]["error"]["code"] == "invalid_image"
      and batch_dets["badgeom"]["status"] == "error"
      and batch_dets["badgeom"]["error"]["code"] == "invalid_response",
      batch_dets)
check("Grounding DINO batch omits locally failed image from upload",
      len(gdino_batch_requests) == 1
      and gdino_batch_requests[0].read().count(b'name="images"') == 3,
      len(gdino_batch_requests))
check("Grounding DINO batch records per-item and aggregate timing",
      gdino_batch.last_batch_timing
      and gdino_batch.last_batch_timing["images"] == 4
      and gdino_batch.last_batch_timing["sent"] == 3
      and gdino_batch.last_batch_timing["ok"] == 1
      and gdino_batch.last_batch_timing["failed"] == 3
      and gdino_batch.last_batch_timing["batch_inference_ms"] == 100.0
      and set(gdino_batch.last_timings) == {"ok1"}
      and batch_dets["ok1"]["timing"]["server_inference_ms"] == 30.0
      and batch_dets["ok1"]["image_size"] == [600, 400],
      gdino_batch.last_batch_timing)
gdino_batch.unload()

# Missing result id -> per-item error; malformed envelope -> batch error.
def _gdino_batch_payload(payload, items=None):
    return ri.RemoteGroundingDINOService(
        gdino_cfg,
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json=payload)
        ),
        max_image_side=600,
    ).detect_batch(
        items if items is not None else [
            {"request_id": "a", "image_path": str(gdino_image)},
            {"request_id": "b", "image_path": str(gdino_image)},
        ],
        ["person"], 0.3,
    )


missing_result = _gdino_batch_payload({
    "api_version": "1", "results": [
        {"request_id": "a", "status": "ok", "image_size": [600, 400],
         "inference_ms": 5.0, "detections": []},
    ],
})
check("missing batch item becomes per-item missing_result error",
      missing_result["a"]["status"] == "ok"
      and missing_result["b"]["status"] == "error"
      and missing_result["b"]["error"]["code"] == "missing_result",
      missing_result)
expect_raises("batch response missing results list is rejected",
              ri.RemoteResponseError,
              lambda: _gdino_batch_payload({
                  "api_version": "1", "batch_inference_ms": 1.0,
              }))
expect_raises("batch response with unexpected request_id is rejected",
              ri.RemoteResponseError,
              lambda: _gdino_batch_payload({
                  "api_version": "1", "results": [
                      {"request_id": "zzz", "status": "ok",
                       "image_size": [600, 400], "detections": []},
                  ],
              }))
expect_raises("batch response with duplicate request_id is rejected",
              ri.RemoteResponseError,
              lambda: _gdino_batch_payload({
                  "api_version": "1", "results": [
                      {"request_id": "a", "status": "ok",
                       "image_size": [600, 400], "detections": []},
                      {"request_id": "a", "status": "ok",
                       "image_size": [600, 400], "detections": []},
                  ],
              }))
expect_raises("batch response with wrong api_version is rejected",
              ri.RemoteResponseError,
              lambda: _gdino_batch_payload({
                  "api_version": "2", "results": [],
              }))
malformed_detections = _gdino_batch_payload({
    "api_version": "1", "results": [
        {"request_id": "a", "status": "ok",
         "image_size": [600, 400],
         "detections": "not-a-list"},
        {"request_id": "b", "status": "ok",
         "image_size": [600, 400],
         "detections": []},
    ],
})
check("malformed item geometry becomes per-item invalid_response error",
      malformed_detections["a"]["status"] == "error"
      and malformed_detections["a"]["error"]["code"] == "invalid_response"
      and malformed_detections["b"]["status"] == "ok",
      malformed_detections)
expect_raises("batch requires at least one item", ri.RemoteConfigError,
              lambda: _gdino_batch_payload(
                  {"api_version": "1", "results": []}, items=[]))

# Auth error propagates as fatal for the batch.
def gdino_batch_auth_handler(request):
    return httpx.Response(401, json={
        "error": {"code": "unauthorized", "message": "bad token"},
    })


auth_batch = ri.RemoteGroundingDINOService(
    gdino_cfg, transport=httpx.MockTransport(gdino_batch_auth_handler),
    max_image_side=600,
)
expect_raises("batch auth failure raises RemoteAuthError",
              ri.RemoteAuthError,
              lambda: auth_batch.detect_batch(
                  [{"request_id": "a", "image_path": str(gdino_image)}],
                  ["person"], 0.3,
              ))
expect_raises("batch size over limit raises before upload",
              ri.RemoteConfigError,
              lambda: auth_batch.detect_batch(
                  [{"request_id": f"r{i}", "image_path": str(gdino_image)}
                   for i in range(5)],
                  ["person"], 0.3,
              ))

# MobileSAM batch (labeled + oriented) and local invalid-box skipping.
sam_batch_requests = []


def sam_batch_handler(request):
    sam_batch_requests.append(request)
    body = request.read()
    if b'"request_id": "o1"' in body:
        return httpx.Response(200, json={
            "api_version": "1", "batch_inference_ms": 15.0,
            "results": [
                {"request_id": "o1", "status": "ok",
                 "image_size": [600, 400], "inference_ms": 15.0,
                 "results": [{"index": 0, "label": "cat", "score": 0.9,
                              "points": [[100, 50], [200, 50],
                                         [200, 150], [100, 150]]}],
                 "skipped": []},
            ],
        })
    return httpx.Response(200, json={
        "api_version": "1", "batch_inference_ms": 20.0,
        "results": [
            {"request_id": "s1", "status": "ok", "image_size": [600, 400],
             "inference_ms": 20.0,
             "results": [{"index": 0, "label": "cat", "score": 0.9,
                          "points": [[10, 10], [100, 10], [100, 100],
                                     [10, 100]]}],
             "skipped": []},
        ],
    })


sam_batch = ri.RemoteMobileSAMService(
    ms_cfg, transport=httpx.MockTransport(sam_batch_handler),
    max_image_side=600,
)
sam_results = sam_batch.segment_labeled_batch([
    {"request_id": "s1", "image_path": str(ms_image),
     "boxes": [[10, 10, 100, 100], [5, 5, 5, 20]],
     "labels": ["cat", "bad"]},
    {"request_id": "s2", "image_path": str(ms_image),
     "boxes": []},
], min_score=0.1)
check("MobileSAM batch rescales polygons and maps indices",
      list(sam_results) == ["s1", "s2"]
      and sam_results["s1"]["status"] == "ok"
      and sam_results["s1"]["entries"] == [(
          0, "cat",
          [[20.0, 20.0], [200.0, 20.0], [200.0, 200.0], [20.0, 200.0]],
      )]
      and sam_results["s1"]["skipped"] == [1]
      and sam_results["s1"]["skipped_labels"] == ["bad"]
      and sam_results["s1"]["image_size"] == [600, 400]
      and sam_results["s2"]["status"] == "ok"
      and sam_results["s2"]["entries"] == []
      and sam_results["s2"]["skipped"] == []
      and len(sam_batch_requests) == 1
      and sam_batch_requests[0].read().count(b'name="images"') == 1,
      sam_results)

sam_batch_requests.clear()
sam_oriented = sam_batch.segment_oriented_batch([
    {"request_id": "o1", "image_path": str(ms_image),
     "boxes": [[10, 10, 100, 100]], "labels": ["cat"]},
])
check("MobileSAM oriented batch requests oriented mode and canonicalizes",
      b"oriented" in sam_batch_requests[0].read()
      and sam_oriented["o1"]["status"] == "ok"
      and len(sam_oriented["o1"]["entries"]) == 1
      and len(sam_oriented["o1"]["entries"][0][2]) == 4
      and sam_oriented["o1"]["entries"][0][2][0] == [200.0, 100.0]
      and sam_oriented["o1"]["entries"][0][2][1] == [400.0, 100.0],
      sam_oriented)

# Prompt OBB batch.
obb_batch_requests = []


def obb_batch_handler(request):
    obb_batch_requests.append(request)
    return httpx.Response(200, json={
        "api_version": "1", "batch_inference_ms": 80.0,
        "results": [
            {"request_id": "p1", "status": "ok", "image_size": [600, 400],
             "inference_ms": 40.0,
             "shapes": [{"label": "Boat",
                         "shape_type": "oriented_rectangle",
                         "points": [[100, 50], [200, 50], [200, 150],
                                    [100, 150]]}],
             "fallback_count": 1, "dropped_count": 0},
            {"request_id": "p2", "status": "error",
             "error": {"code": "inference_failed",
                       "message": "Worker inference failed for this item."}},
        ],
    })


obb_batch = ri.RemotePromptObbService(
    cfg, transport=httpx.MockTransport(obb_batch_handler), max_image_side=600,
)
obb_results = obb_batch.run_batch([
    {"request_id": "p1", "image_path": str(obb_image)},
    {"request_id": "p2", "image_path": str(obb_image)},
], ["Boat", "Person"], threshold=0.4, min_mask_score=0.2,
    fallback_box=True)
check("Prompt OBB batch returns shapes, counts and isolated item error",
      list(obb_results) == ["p1", "p2"]
      and obb_results["p1"]["status"] == "ok"
      and len(obb_results["p1"]["shapes"]) == 1
      and obb_results["p1"]["shapes"][0]["shape_type"]
      == "oriented_rectangle"
      and obb_results["p1"]["fallback_count"] == 1
      and obb_results["p1"]["dropped_count"] == 0
      and obb_results["p2"]["status"] == "error"
      and obb_results["p2"]["error"]["code"] == "inference_failed"
      and len(obb_batch_requests) == 1,
      obb_results)

# YOLO-E batch.
yoloe_batch_requests = []


def yoloe_batch_handler(request):
    yoloe_batch_requests.append(request)
    return httpx.Response(200, json={
        "api_version": "1", "batch_inference_ms": 60.0,
        "results": [
            {"request_id": "y1", "status": "ok", "image_size": [600, 400],
             "inference_ms": 25.0,
             "shapes": [{"label": "person", "shape_type": "polygon",
                         "points": [[10, 10], [100, 10], [100, 100]]}]},
            {"request_id": "y2", "status": "ok", "image_size": [600, 400],
             "inference_ms": 25.0, "shapes": []},
        ],
    })


yoloe_batch = ri.RemoteYOLOEService(
    yoloe_cfg, "/models/yoloe-26s-seg.pt",
    transport=httpx.MockTransport(yoloe_batch_handler), max_image_side=600,
)
yoloe_batch.prepare(["person"])
yoloe_results = yoloe_batch.predict_batch([
    {"request_id": "y1", "image_path": str(yoloe_image)},
    {"request_id": "y2", "image_path": str(yoloe_image)},
])
check("YOLO-E batch returns rescaled shapes and timing",
      list(yoloe_results) == ["y1", "y2"]
      and yoloe_results["y1"]["status"] == "ok"
      and yoloe_results["y1"]["shapes"] == [{
          "label": "person",
          "points": [[20.0, 20.0], [200.0, 20.0], [200.0, 200.0]],
          "group_id": None, "description": "", "shape_type": "polygon",
          "flags": {}, "mask": None,
      }]
      and yoloe_results["y2"]["status"] == "ok"
      and yoloe_results["y2"]["shapes"] == []
      and yoloe_results["y1"]["timing"]["server_inference_ms"] == 25.0
      and yoloe_batch.last_batch_timing["ok"] == 2
      and yoloe_batch.last_batch_timing["failed"] == 0
      and yoloe_batch.last_batch_timing["images"] == 2
      and len(yoloe_batch_requests) == 1,
      (yoloe_results, yoloe_batch.last_batch_timing))

# MobileSAM worker indices use the caller's original box index space.
sam_original_index = ri.RemoteMobileSAMService(
    ms_cfg,
    transport=httpx.MockTransport(lambda request: httpx.Response(200, json={
        "api_version": "1", "image_size": [600, 400],
        "results": [{"index": 2, "label": "Car", "score": 0.9,
                     "points": [[10, 10], [100, 10], [100, 100],
                                [10, 100]]}],
        "skipped": [0],
        "inference_ms": 5.0,
    })),
    max_image_side=600,
)
orig_entries = sam_original_index.segment_labeled(
    str(ms_image), ms_boxes, ms_labels, min_score=0.0,
)
check("MobileSAM maps original-index results and skipped entries",
      orig_entries == [(
          2, "Car",
          [[20.0, 20.0], [200.0, 20.0], [200.0, 200.0], [20.0, 200.0]],
      )]
      and sam_original_index.last_skipped == [0, 1]
      and sam_original_index.last_skipped_labels
      == ["Degenerate", "Person"],
      (orig_entries, sam_original_index.last_skipped,
       sam_original_index.last_skipped_labels))
sam_original_index.unload()

# ------------------------------------------------- controlled concurrency
expect_raises("max_in_flight below 1 is rejected", ri.RemoteConfigError,
              lambda: ri.RemoteInferenceClient(
                  ri.RemoteConfig(url="https://x", max_in_flight=0),
              ))
expect_raises("max_in_flight above the limit is rejected",
              ri.RemoteConfigError,
              lambda: ri.RemoteInferenceClient(
                  ri.RemoteConfig(url="https://x", max_in_flight=5),
              ))

import threading
import time as _time


def _concurrency_probe(max_in_flight, callers=4):
    state = {"active": 0, "peak": 0, "done": 0}
    lock = threading.Lock()
    start = threading.Barrier(callers)

    def handler(request):
        with lock:
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
        _time.sleep(0.05)
        with lock:
            state["active"] -= 1
        return httpx.Response(200, json={"status": "ok"})

    with ri.RemoteInferenceClient(
        ri.RemoteConfig(url="https://x", max_in_flight=max_in_flight),
        transport=httpx.MockTransport(handler),
    ) as client:
        results = []

        def worker():
            start.wait()
            try:
                results.append(client.health().get("status"))
            except Exception as exc:
                results.append(type(exc).__name__)

        threads = [threading.Thread(target=worker) for _ in range(callers)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    return state["peak"], results


peak1, results1 = _concurrency_probe(1)
check("default max_in_flight=1 serializes shared-client requests",
      peak1 == 1 and results1 == ["ok"] * 4, (peak1, results1))
peak2, results2 = _concurrency_probe(2)
check("max_in_flight=2 allows two but not all four concurrent requests",
      peak2 == 2 and results2 == ["ok"] * 4, (peak2, results2))
peak4, results4 = _concurrency_probe(4, callers=4)
check("max_in_flight=4 allows four concurrent requests",
      peak4 == 4 and results4 == ["ok"] * 4, (peak4, results4))

print()
if failures:
    print(f"FINAL_REMOTE_INFERENCE_FAILED: {failures}")
    sys.exit(1)
print("FINAL_REMOTE_INFERENCE_OK")
