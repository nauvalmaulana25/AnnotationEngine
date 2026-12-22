"""High-risk hardening checks (Batch 11)."""
import asyncio
import io
import json
import math
import os
import sys
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from PIL import Image
from fastapi.testclient import TestClient

from annotation_engine.services import remote_inference as ri
from colab_worker import worker_server as ws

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


# Local service constructors must never silently accept a remote preference.
from annotation_engine.services.grounding_dino import LocalGroundingDINOService
from annotation_engine.services.mobile_sam import MobileSAMService
from annotation_engine.services.yoloe_service import YOLOEService
from annotation_engine.services.yolo_service import YOLOService

expect_raises("local Grounding DINO rejects remote", ValueError,
              lambda: LocalGroundingDINOService(device="remote"))
expect_raises("local MobileSAM rejects remote", ValueError,
              lambda: MobileSAMService(device="remote"))
expect_raises("local YOLO-E rejects remote", ValueError,
              lambda: YOLOEService("/tmp/none.pt", device="remote"))
expect_raises("local YOLO rejects remote", ValueError,
              lambda: YOLOService("/tmp/none.pt", device="remote"))

# Non-finite client geometry is rejected explicitly.
encoded = ri.EncodedImage(
    data=b"", filename="x.jpg", orig_w=100, orig_h=100,
    sent_w=50, sent_h=50,
)
check("non-finite boxes are rejected",
      ri.box_to_original(encoded, [math.nan, 0, 10, 10]) is None
      and ri.box_to_original(encoded, [0, 0, math.inf, 10]) is None
      and ri.box_to_sent(encoded, [0, 0, 10, -math.inf]) is None)
check("non-finite points are rejected",
      ri.points_to_original(
          encoded, [[math.nan, 0], [1, 1]],
      ) is None
      and ri.points_to_sent(encoded, [[0, math.inf]]) is None)


# Worker must close decoded images even when backend inference raises.
class TrackedImage:
    def __init__(self, width=64, height=48):
        self.size = (width, height)
        self.closed = False

    def close(self):
        self.closed = True


def _tracked_read_image_factory(store):
    async def fake_read(upload, settings):
        image = TrackedImage()
        store.append(image)
        return image, image.size[0], image.size[1]
    return fake_read


class BoomDino:
    def detect(self, *a, **k):
        raise RuntimeError("boom single")

    def detect_batch(self, *a, **k):
        raise RuntimeError("boom batch")


class BoomSam:
    def segment(self, *a, **k):
        raise RuntimeError("boom sam")

    def detect(self, *a, **k):
        raise RuntimeError("boom obb dino")


class BoomYoloe:
    def predict(self, *a, **k):
        raise RuntimeError("boom yoloe")


token = "hard-token"
headers = {"Authorization": f"Bearer {token}"}
jpeg_io = io.BytesIO()
Image.new("RGB", (64, 48), (10, 20, 30)).save(jpeg_io, format="JPEG")
JPEG = jpeg_io.getvalue()

app = ws.create_app(
    ws.WorkerSettings(token=token),
    backends={
        "grounding_dino": BoomDino(),
        "mobile_sam": BoomSam(),
        "yoloe": BoomYoloe(),
    },
)
client = TestClient(app, raise_server_exceptions=False)


def post_single(path, data, store):
    with mock.patch.object(
        ws, "_read_image", _tracked_read_image_factory(store),
    ):
        return client.post(
            path, data=data,
            files={"image": ("x.jpg", JPEG, "image/jpeg")},
            headers=headers,
        )


def post_batch(path, items, store, count=1):
    files = [("images", (f"x{i}.jpg", JPEG, "image/jpeg"))
             for i in range(count)]
    with mock.patch.object(
        ws, "_read_image", _tracked_read_image_factory(store),
    ):
        return client.post(
            path, data={"items": json.dumps(items)},
            files=files, headers=headers,
        )


single_store = []
response = post_single(
    "/v1/grounding-dino/detect", {"prompts": json.dumps(["a"])},
    single_store,
)
check("single endpoint closes image when backend raises",
      response.status_code == 500
      and len(single_store) == 1 and single_store[0].closed,
      (response.status_code, [img.closed for img in single_store]))

batch_store = []
response = post_batch(
    "/v1/grounding-dino/detect-batch",
    [{"request_id": "g1", "prompts": ["a"]}],
    batch_store, count=1,
)
check("Grounding DINO batch closes image when backend raises",
      response.status_code == 200
      and response.json()["results"][0]["status"] == "error"
      and batch_store and all(img.closed for img in batch_store),
      (response.status_code, [img.closed for img in batch_store]))

sam_store = []
response = post_batch(
    "/v1/mobile-sam/segment-batch",
    [{"request_id": "s1", "boxes": [[1, 1, 10, 10]],
      "mode": "polygon"}],
    sam_store, count=1,
)
check("MobileSAM batch closes image when backend raises",
      response.status_code == 200
      and response.json()["results"][0]["status"] == "error"
      and sam_store and all(img.closed for img in sam_store),
      (response.status_code, [img.closed for img in sam_store]))

obb_store = []
response = post_batch(
    "/v1/prompt-obb/detect-batch",
    [{"request_id": "o1", "prompts": ["a"]}],
    obb_store, count=1,
)
check("Prompt OBB batch closes image when backend raises",
      response.status_code == 200
      and response.json()["results"][0]["status"] == "error"
      and obb_store and all(img.closed for img in obb_store),
      (response.status_code, [img.closed for img in obb_store]))

yoloe_store = []
response = post_batch(
    "/v1/yoloe/predict-batch",
    [{"request_id": "y1", "model_name": "yoloe-26n-seg.pt",
      "prompts": ["a"], "output": "polygon"}],
    yoloe_store, count=1,
)
check("YOLO-E batch closes image when backend raises",
      response.status_code == 200
      and response.json()["results"][0]["status"] == "error"
      and yoloe_store and all(img.closed for img in yoloe_store),
      (response.status_code, [img.closed for img in yoloe_store]))

print()
if failures:
    print(f"FINAL_REMOTE_HARDENING_FAILED: {failures}")
    sys.exit(1)
print("FINAL_REMOTE_HARDENING_OK")
