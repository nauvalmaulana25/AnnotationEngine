"""Controlled concurrency experiment for the remote worker.

Runs a synthetic Grounding DINO backend (sleeping to simulate GPU work) behind
the real FastAPI worker app and measures four configurations:

- sequential single-image requests with GPU concurrency 1,
- batched requests sequentially with GPU concurrency 1,
- batched requests with HTTP concurrency 2 but worker GPU concurrency 1,
- batched requests with HTTP concurrency 2 and worker GPU concurrency 2.

The default configuration (``max_in_flight=1``, ``gpu_concurrency=1``) remains
serialized. This harness is for deciding whether to raise either knob on a
specific GPU/T4; it does not change controller defaults.

Usage:
    python -m colab_worker.benchmark_concurrency --images 12 --delay-ms 80
"""
import argparse
import io
import json
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient
from PIL import Image

from colab_worker import worker_server as ws

DEFAULT_TOKEN = "benchmark-token"


class SyntheticDino:
    """Sleeping backend that tracks peak concurrent inference calls."""

    def __init__(self, delay_s: float):
        self.delay_s = float(delay_s)
        self._lock = threading.Lock()
        self.active = 0
        self.peak_active = 0
        self.calls = 0

    def _enter(self):
        with self._lock:
            self.active += 1
            self.calls += 1
            self.peak_active = max(self.peak_active, self.active)

    def _leave(self):
        with self._lock:
            self.active -= 1

    def detect(self, image, prompts, threshold):
        self._enter()
        try:
            time.sleep(self.delay_s)
            return [{
                "label": prompts[0] if prompts else "object",
                "score": 0.9,
                "box": [1, 1, 20, 20],
            }]
        finally:
            self._leave()

    def detect_batch(self, images, prompts, threshold):
        self._enter()
        try:
            time.sleep(self.delay_s)
            return [[{
                "label": prompts[0] if prompts else "object",
                "score": 0.9,
                "box": [1, 1, 20, 20],
            }] for _ in images]
        finally:
            self._leave()


def _jpeg_bytes(width=64, height=48, color=(120, 30, 30)):
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buffer, format="JPEG")
    return buffer.getvalue()


def _run_configuration(
    *,
    name: str,
    items_count: int,
    batch_size: int,
    max_in_flight: int,
    gpu_concurrency: int,
    delay_s: float,
    images,
    headers,
) -> dict:
    backend = SyntheticDino(delay_s)
    app = ws.create_app(
        ws.WorkerSettings(
            token=DEFAULT_TOKEN,
            gpu_concurrency=gpu_concurrency,
            gpu_name="synthetic",
        ),
        backends={"grounding_dino": backend},
    )
    client_pool: "queue.Queue[TestClient]" = queue.Queue()
    created_clients = []
    for _ in range(max_in_flight):
        client = TestClient(app)
        client_pool.put(client)
        created_clients.append(client)

    chunks = [
        list(range(start, min(start + batch_size, items_count)))
        for start in range(0, items_count, batch_size)
    ]

    def post_chunk(chunk_indices):
        client = client_pool.get()
        try:
            items = [
                {"request_id": f"img-{index}", "prompts": ["person"]}
                for index in chunk_indices
            ]
            files = [
                ("images", (f"img-{index}.jpg", images[index], "image/jpeg"))
                for index in chunk_indices
            ]
            response = client.post(
                "/v1/grounding-dino/detect-batch",
                data={"items": json.dumps(items)},
                files=files,
                headers=headers,
            )
            return response.status_code, response
        finally:
            client_pool.put(client)

    statuses = []
    started = time.perf_counter()
    try:
        if max_in_flight <= 1:
            for chunk in chunks:
                status, response = post_chunk(chunk)
                statuses.append(status)
        else:
            with ThreadPoolExecutor(max_workers=max_in_flight) as pool:
                for status, response in pool.map(post_chunk, chunks):
                    statuses.append(status)
    finally:
        for client in created_clients:
            client.close()
    elapsed = time.perf_counter() - started
    return {
        "name": name,
        "images": items_count,
        "batch_size": batch_size,
        "requests": len(chunks),
        "max_in_flight": max_in_flight,
        "gpu_concurrency": gpu_concurrency,
        "elapsed_s": round(elapsed, 4),
        "images_per_s": round(items_count / elapsed, 2) if elapsed > 0 else 0.0,
        "backend_calls": backend.calls,
        "peak_backend_active": backend.peak_active,
        "statuses": sorted(set(statuses)),
        "all_ok": all(status == 200 for status in statuses),
    }


def run_experiment(
    *,
    images_count: int = 8,
    batch_size: int = 4,
    delay_ms: float = 50.0,
    http_concurrency: int = 2,
) -> list:
    """Run the four controlled configurations and return metric dicts."""
    images = [_jpeg_bytes() for _ in range(images_count)]
    headers = {"Authorization": f"Bearer {DEFAULT_TOKEN}"}
    delay_s = float(delay_ms) / 1000.0
    configs = [
        ("sequential_single_gpu1", 1, 1, 1),
        ("batch_sequential_gpu1", batch_size, 1, 1),
        ("batch_http2_gpu1", batch_size, http_concurrency, 1),
        ("batch_http2_gpu2", batch_size, http_concurrency, 2),
    ]
    return [
        _run_configuration(
            name=name,
            items_count=images_count,
            batch_size=batch_size,
            max_in_flight=in_flight,
            gpu_concurrency=gpu_conc,
            delay_s=delay_s,
            images=images,
            headers=headers,
        )
        for name, batch_size, in_flight, gpu_conc in configs
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--delay-ms", type=float, default=50.0)
    parser.add_argument("--http-concurrency", type=int, default=2)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    results = run_experiment(
        images_count=max(1, args.images),
        batch_size=max(1, min(ws.MAX_BATCH_SIZE, args.batch_size)),
        delay_ms=max(0.0, args.delay_ms),
        http_concurrency=max(1, min(4, args.http_concurrency)),
    )
    if args.json:
        print(json.dumps(results, indent=2))
        return results
    print(
        f"{'configuration':<24} {'req':>4} {'max_in_flight':>13} "
        f"{'gpu_conc':>8} {'peak':>5} {'elapsed_s':>10} {'img/s':>8}"
    )
    for row in results:
        print(
            f"{row['name']:<24} {row['requests']:>4} "
            f"{row['max_in_flight']:>13} {row['gpu_concurrency']:>8} "
            f"{row['peak_backend_active']:>5} {row['elapsed_s']:>10.4f} "
            f"{row['images_per_s']:>8.2f}"
        )
    return results


if __name__ == "__main__":
    main()
