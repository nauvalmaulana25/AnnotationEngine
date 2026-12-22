"""End-to-end benchmark for remote Grounding DINO inference.

Measures the full client -> worker -> client pipeline over an image set for:

- ``sequential_single``: one request per image, no prefetch (baseline),
- ``prefetch_single``: one request per image with background prefetch,
- ``batch2_prefetch``: batches of 2 images with prefetch,
- ``batch4_prefetch``: batches of 4 images with prefetch,

and optionally a sampled local baseline using ``LocalGroundingDINOService``.
The local CPU baseline is deliberately sampled (default 8 images), capped to
2 threads and required to be opted into (``--local-baseline``) so it cannot
saturate a laptop CPU or spin up loud fans for minutes. The full-estimate is
extrapolated from the sample.

The harness reuses the real production adapters (``RemoteGroundingDINOService``,
``ImagePrefetcher``, ``prepare_image``) and records:

- wall time and images/minute,
- per-image encode/transfer/server/rescale/total milliseconds,
- local result write time,
- success/failure counts and request count,
- peak process RAM when ``psutil`` is available.

Usage against a running worker (Colab or local):

    python -m colab_worker.benchmark_remote --url https://xxx.trycloudflare.com \\
        --token TOKEN --images-dir ./dataset --count 156 --output bench.json

Without ``--images-dir`` it generates deterministic synthetic images.
"""
import argparse
import csv
import io
import json
import os
import statistics
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from PIL import Image, ImageDraw

from annotation_engine.services.remote_inference import (
    DEFAULT_JPEG_QUALITY, DEFAULT_READ_TIMEOUT_S, ImagePrefetcher,
    RemoteConfig, RemoteGroundingDINOService, prepare_image,
)

DEFAULT_PROMPTS = ["person", "car", "dog"]


DEFAULT_LOCAL_SAMPLE = 8
MAX_LOCAL_SAMPLE_DEFAULT = 24
DEFAULT_LOCAL_THREADS = 2
MAX_LOCAL_THREADS = 4


def sample_images(image_paths, count: int) -> List[Path]:
    """Pick ``count`` evenly-spaced images (deterministic, preserves order)."""
    paths = list(image_paths)
    count = int(count)
    if count <= 0 or count >= len(paths) or not paths:
        return paths
    step = len(paths) / float(count)
    return [paths[int(index * step)] for index in range(count)]


def local_baseline_limits(
    sample, threads, total_images: int, allow_heavy: bool = False,
):
    """Clamp local benchmark sample count and CPU threads to safe values."""
    total = max(1, int(total_images))
    try:
        sample_value = int(sample)
    except (TypeError, ValueError):
        sample_value = DEFAULT_LOCAL_SAMPLE
    ceiling = total if allow_heavy else min(total, MAX_LOCAL_SAMPLE_DEFAULT)
    sample_value = max(1, min(ceiling, sample_value))
    try:
        thread_value = int(threads)
    except (TypeError, ValueError):
        thread_value = DEFAULT_LOCAL_THREADS
    thread_value = max(1, min(MAX_LOCAL_THREADS, thread_value))
    return sample_value, thread_value




def generate_dataset(directory, count: int = 156,
                     size=(640, 480)) -> List[Path]:
    """Create ``count`` deterministic varied JPEG images in ``directory``."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    width, height = size
    paths = []
    for index in range(count):
        path = directory / f"bench_{index:04d}.jpg"
        if not path.is_file():
            base = (
                (index * 37) % 200 + 30,
                (index * 73) % 200 + 30,
                (index * 19) % 200 + 30,
            )
            image = Image.new("RGB", (width, height), base)
            draw = ImageDraw.Draw(image)
            for offset in range(4):
                x = (index * 53 + offset * 137) % (width - 80)
                y = (index * 29 + offset * 91) % (height - 60)
                color = (
                    (base[0] + offset * 45) % 255,
                    (base[1] + offset * 70) % 255,
                    (base[2] + offset * 25) % 255,
                )
                draw.rectangle(
                    [x, y, x + 80, y + 60], fill=color, outline=(255, 255, 255),
                )
            image.save(path, format="JPEG", quality=88)
        paths.append(path)
    return paths


def collect_images(images_dir, count: int = 156) -> List[Path]:
    """Return up to ``count`` image files from ``images_dir`` or generate."""
    if not images_dir:
        directory = Path(tempfile.mkdtemp(prefix="ae_bench_"))
        return generate_dataset(directory, count)
    root = Path(images_dir)
    if not root.exists():
        raise FileNotFoundError(f"Images directory does not exist: {root}")
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    if root.is_file():
        return [root]
    files = sorted(
        path for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in extensions
    )
    if not files:
        return generate_dataset(root, count)
    if len(files) < count:
        # Reuse images cyclically to reach the requested count for benchmarks.
        files = [files[index % len(files)] for index in range(count)]
    return files[:count]


@dataclass
class ModeResult:
    name: str
    engine: str = "grounding_dino"
    device: str = ""
    images: int = 0
    successful: int = 0
    failed: int = 0
    requests: int = 0
    batch_size: int = 1
    prefetch: int = 0
    wall_s: float = 0.0
    images_per_minute: float = 0.0
    encode_ms: float = 0.0
    http_ms: float = 0.0
    server_inference_ms: float = 0.0
    transfer_ms: float = 0.0
    rescale_ms: float = 0.0
    total_ms: float = 0.0
    write_ms: float = 0.0
    peak_ram_mb: Optional[float] = None
    errors: List[str] = field(default_factory=list)

    def as_dict(self, failed_details: List[str]) -> Dict:
        data = {
            "name": self.name,
            "engine": self.engine,
            "device": self.device,
            "images": self.images,
            "successful": self.successful,
            "failed": self.failed,
            "requests": self.requests,
            "batch_size": self.batch_size,
            "prefetch": self.prefetch,
            "wall_s": round(self.wall_s, 3),
            "images_per_minute": round(self.images_per_minute, 2),
            "encode_ms": round(self.encode_ms, 2),
            "http_ms": round(self.http_ms, 2),
            "server_inference_ms": round(self.server_inference_ms, 2),
            "transfer_ms": round(self.transfer_ms, 2),
            "rescale_ms": round(self.rescale_ms, 2),
            "total_ms": round(self.total_ms, 2),
            "write_ms": round(self.write_ms, 2),
            "peak_ram_mb": (
                round(self.peak_ram_mb, 1)
                if self.peak_ram_mb is not None else None
            ),
        }
        if failed_details:
            data["failed_details"] = failed_details[:20]
        return data


def _ram_mb() -> Optional[float]:
    try:
        import psutil

        return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    except Exception:
        return None


def _write_result(handle, image_path, shapes) -> float:
    started = time.perf_counter()
    handle.write(json.dumps({
        "image": Path(image_path).name,
        "shapes": shapes,
    }) + "\n")
    handle.flush()
    return (time.perf_counter() - started) * 1000.0


def _accumulate(result: ModeResult, timing: Optional[dict]) -> None:
    if not isinstance(timing, dict):
        return
    for field in (
        "encode_ms", "http_ms", "server_inference_ms", "transfer_ms",
        "rescale_ms", "total_ms",
    ):
        try:
            value = float(timing.get(field) or 0.0)
        except (TypeError, ValueError):
            continue
        if value > 0:
            setattr(result, field, getattr(result, field) + value)


def fetch_worker_info(url: str, token: str = "", timeout: float = 15.0) -> Dict:
    """Fetch ``/health`` metadata from the worker (GPU name, VRAM, limits)."""
    config = RemoteConfig(
        url=url, token=token,
        connect_timeout=min(10.0, timeout),
        read_timeout=max(1.0, timeout),
        write_timeout=max(1.0, timeout),
        max_retries=0,
    )
    service = RemoteGroundingDINOService(config)
    try:
        return service.health()
    finally:
        service.unload()


def warmup_remote_worker(
    *,
    url: str,
    token: str,
    image_path: Path,
    prompts: List[str],
    threshold: float,
    max_image_side: int,
    jpeg_quality: int,
    use_amp: bool = False,
) -> float:
    """Run one untimed inference so model load/cold start is not measured."""
    config = RemoteConfig(
        url=url, token=token,
        max_image_side=max_image_side,
        jpeg_quality=jpeg_quality,
        use_amp=use_amp,
    )
    service = RemoteGroundingDINOService(config)
    started = time.perf_counter()
    try:
        service.detect(str(image_path), prompts, threshold)
    finally:
        service.unload()
    return time.perf_counter() - started


def run_remote_mode(
    *,
    name: str,
    url: str,
    token: str,
    image_paths: List[Path],
    prompts: List[str],
    threshold: float,
    batch_size: int,
    prefetch: int,
    max_image_side: int,
    jpeg_quality: int,
    use_amp: bool = False,
    output_dir: Optional[Path] = None,
) -> Dict:
    """Run one remote benchmark configuration and return metrics dict."""
    output_dir = Path(output_dir or tempfile.mkdtemp(prefix="ae_bench_out_"))
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{name}.jsonl"
    config = RemoteConfig(
        url=url,
        token=token,
        batch_size=batch_size,
        prefetch=max(0, prefetch),
        max_image_side=max_image_side,
        jpeg_quality=jpeg_quality,
        use_amp=use_amp,
    )
    service = RemoteGroundingDINOService(config)
    result = ModeResult(
        name=name, images=len(image_paths), batch_size=batch_size,
        prefetch=max(0, prefetch), device=service.device_description,
    )
    failed_details: List[str] = []
    prefetcher = None
    if prefetch > 0:
        prefetcher = ImagePrefetcher(
            [str(path) for path in image_paths],
            max_side=max_image_side,
            quality=jpeg_quality,
            max_prefetch=prefetch,
        )
    started = time.perf_counter()
    try:
        with output_path.open("w", encoding="utf-8") as handle:
            if batch_size <= 1:
                for path in image_paths:
                    try:
                        if prefetcher is not None:
                            shapes = service.detect(
                                str(path), prompts, threshold,
                                encoded=prefetcher.take(),
                            )
                        else:
                            shapes = service.detect(str(path), prompts, threshold)
                    except Exception as exc:
                        result.failed += 1
                        failed_details.append(f"{path.name}: {exc}")
                        continue
                    result.requests += 1
                    result.successful += 1
                    _accumulate(result, service.last_timing)
                    result.write_ms += _write_result(handle, path, shapes)
            else:
                for start in range(0, len(image_paths), batch_size):
                    chunk = image_paths[start:start + batch_size]
                    items = []
                    for path in chunk:
                        try:
                            encoded = (
                                prefetcher.take()
                                if prefetcher is not None
                                else prepare_image(
                                    str(path), max_side=max_image_side,
                                    quality=jpeg_quality,
                                )
                            )
                        except Exception as exc:
                            result.failed += 1
                            failed_details.append(f"{path.name}: {exc}")
                            continue
                        items.append({
                            "request_id": path.name,
                            "encoded": encoded,
                            "image_path": str(path),
                        })
                    if not items:
                        continue
                    result.requests += 1
                    try:
                        batch_results = service.detect_batch(
                            items, prompts, threshold,
                        )
                    except Exception as exc:
                        result.failed += len(items)
                        failed_details.append(f"batch: {exc}")
                        continue
                    for item in items:
                        path = item["image_path"]
                        outcome = batch_results.get(item["request_id"])
                        if not isinstance(outcome, dict) or (
                            outcome.get("status") != "ok"
                        ):
                            result.failed += 1
                            failed_details.append(
                                f"{Path(path).name}: "
                                f"{outcome.get('error') if isinstance(outcome, dict) else 'missing'}"
                            )
                            continue
                        result.successful += 1
                        _accumulate(result, outcome.get("timing"))
                        result.write_ms += _write_result(
                            handle, path, outcome.get("detections") or [],
                        )
    finally:
        wall = time.perf_counter() - started
        if prefetcher is not None:
            prefetcher.close()
        service.unload()
    result.wall_s = wall
    result.images_per_minute = (
        result.successful / wall * 60.0 if wall > 0 else 0.0
    )
    result.peak_ram_mb = _ram_mb()
    payload = result.as_dict(failed_details)
    payload["output_path"] = str(output_path)
    return payload


def run_local_baseline(
    *,
    name: str,
    image_paths: List[Path],
    prompts: List[str],
    threshold: float,
    device: str,
    low_spec: bool,
    sample_count: int = DEFAULT_LOCAL_SAMPLE,
    threads: int = DEFAULT_LOCAL_THREADS,
    allow_heavy: bool = False,
    output_dir: Optional[Path] = None,
) -> Dict:
    """Sampled local Grounding DINO baseline (CPU/ONNX or GPU).

    Runs only a bounded sample (default 8 images, max 24 unless
    ``allow_heavy``), caps CPU threads to 2 by default, and extrapolates the
    full-run time. This avoids sustained CPU saturation and loud laptop fans.
    """
    from annotation_engine.services.grounding_dino import (
        LocalGroundingDINOService,
    )

    output_dir = Path(output_dir or tempfile.mkdtemp(prefix="ae_bench_local_"))
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{name}.jsonl"
    total_images = len(image_paths)
    clamped_sample, clamped_threads = local_baseline_limits(
        sample_count, threads, total_images, allow_heavy=allow_heavy,
    )
    selected = sample_images(image_paths, clamped_sample)
    service = LocalGroundingDINOService(device=device, low_spec=low_spec)
    if str(device).startswith("cpu"):
        setter = getattr(service, "set_threads", None)
        if callable(setter):
            try:
                setter(clamped_threads)
            except Exception:
                pass
    result = ModeResult(
        name=name, images=len(selected), batch_size=1, prefetch=0,
        device=service.device_description,
    )
    failed_details: List[str] = []
    started = time.perf_counter()
    try:
        with output_path.open("w", encoding="utf-8") as handle:
            for path in selected:
                image_started = time.perf_counter()
                try:
                    detections = service.detect(str(path), prompts, threshold)
                except Exception as exc:
                    result.failed += 1
                    failed_details.append(f"{path.name}: {exc}")
                    continue
                result.requests += 1
                result.successful += 1
                result.total_ms += (
                    time.perf_counter() - image_started
                ) * 1000.0
                result.write_ms += _write_result(handle, path, detections)
    finally:
        wall = time.perf_counter() - started
        service.unload()
    result.wall_s = wall
    result.images_per_minute = (
        result.successful / wall * 60.0 if wall > 0 else 0.0
    )
    result.peak_ram_mb = _ram_mb()
    payload = result.as_dict(failed_details)
    payload["output_path"] = str(output_path)
    payload["sample_size"] = len(selected)
    payload["total_images"] = total_images
    payload["sampled"] = len(selected) < total_images
    payload["local_cpu_threads"] = (
        clamped_threads if str(device).startswith("cpu") else None
    )
    if result.successful:
        average_s = wall / result.successful
        payload["estimated_full_s"] = round(
            average_s * total_images, 2,
        )
    else:
        payload["estimated_full_s"] = None
    return payload


_REPEAT_FIELDS = (
    "wall_s", "images_per_minute", "encode_ms", "http_ms",
    "server_inference_ms", "transfer_ms", "rescale_ms", "total_ms",
    "write_ms",
)


def _aggregate_repeats(runs: List[Dict]) -> Dict:
    """Collapse repeated runs: primary values are medians plus min/max."""
    if not runs:
        return {}
    if len(runs) == 1:
        return dict(runs[0])
    base = dict(runs[-1])
    counts = [row.get("requests", 0) for row in runs]
    base["requests"] = int(statistics.median(counts))
    base["successful"] = int(statistics.median(
        row.get("successful", 0) for row in runs
    ))
    base["failed"] = int(statistics.median(
        row.get("failed", 0) for row in runs
    ))
    base["repeats"] = len(runs)
    base["run_values"] = {}
    for field in _REPEAT_FIELDS:
        values = [float(row.get(field) or 0.0) for row in runs]
        base[field] = round(statistics.median(values), 3)
        base[f"{field}_min"] = round(min(values), 3)
        base[f"{field}_max"] = round(max(values), 3)
        base["run_values"][field] = [round(v, 3) for v in values]
    return base


def _json_default_value(value):
    if isinstance(value, Path):
        return str(value)
    return value


def run_benchmark_report(
    *,
    url: str,
    token: str,
    image_paths: List[Path],
    prompts: Optional[List[str]] = None,
    threshold: float = 0.3,
    max_image_side: int = 1024,
    jpeg_quality: int = DEFAULT_JPEG_QUALITY,
    use_amp: bool = False,
    include_local: bool = False,
    local_device: str = "cpu",
    local_low_spec: bool = True,
    local_sample: int = DEFAULT_LOCAL_SAMPLE,
    local_threads: int = DEFAULT_LOCAL_THREADS,
    local_allow_heavy: bool = False,
    warmup: int = 1,
    repeats: int = 1,
    run_label: str = "",
    output_dir: Optional[Path] = None,
    worker_info: Optional[Dict] = None,
) -> Dict:
    """Run all remote modes and return a report with metadata.

    Warm-up runs once before timed measurements and is reported separately.
    ``repeats`` runs each mode multiple times and reports medians/min/max.
    """
    prompts = list(prompts or DEFAULT_PROMPTS)
    warmup_count = max(0, int(warmup))
    repeat_count = max(1, int(repeats))
    if worker_info is None:
        worker_info = fetch_worker_info(url, token)
    warmup_s = 0.0
    if warmup_count > 0 and image_paths:
        warmup_s = warmup_remote_worker(
            url=url, token=token, image_path=image_paths[0],
            prompts=prompts, threshold=threshold,
            max_image_side=max_image_side, jpeg_quality=jpeg_quality,
            use_amp=use_amp,
        )
    results = []
    for name, batch_size, prefetch in REMOTE_MODES:
        mode_runs = []
        for repeat_index in range(repeat_count):
            run_name = (
                name if repeat_count == 1
                else f"{name}_r{repeat_index + 1}"
            )
            mode_runs.append(run_remote_mode(
                name=run_name, url=url, token=token,
                image_paths=image_paths, prompts=prompts,
                threshold=threshold, batch_size=batch_size,
                prefetch=prefetch, max_image_side=max_image_side,
                jpeg_quality=jpeg_quality, use_amp=use_amp,
                output_dir=output_dir,
            ))
        aggregated = _aggregate_repeats(mode_runs)
        aggregated["name"] = name
        results.append(aggregated)
    if include_local:
        results.append(run_local_baseline(
            name=("local_cpu_onnx" if local_device == "cpu" and local_low_spec
                  else "local"),
            image_paths=image_paths, prompts=prompts, threshold=threshold,
            device=local_device, low_spec=local_low_spec,
            sample_count=local_sample, threads=local_threads,
            allow_heavy=local_allow_heavy, output_dir=output_dir,
        ))
    return {
        "run_label": run_label,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "worker": worker_info,
        "warmup_s": round(warmup_s, 3),
        "warmup": warmup_count,
        "repeats": repeat_count,
        "parameters": {
            "images": len(image_paths),
            "prompts": prompts,
            "threshold": threshold,
            "max_image_side": max_image_side,
            "jpeg_quality": jpeg_quality,
            "use_amp": use_amp,
            "local_sampled": include_local,
        },
        "results": results,
    }


REMOTE_MODES = (
    ("sequential_single", 1, 0),
    ("prefetch_single", 1, 2),
    ("batch2_prefetch", 2, 2),
    ("batch4_prefetch", 4, 2),
)


def run_benchmark(
    *,
    url: str,
    token: str,
    image_paths: List[Path],
    prompts: Optional[List[str]] = None,
    threshold: float = 0.3,
    max_image_side: int = 1024,
    jpeg_quality: int = DEFAULT_JPEG_QUALITY,
    use_amp: bool = False,
    include_local: bool = False,
    local_device: str = "cpu",
    local_low_spec: bool = True,
    local_sample: int = DEFAULT_LOCAL_SAMPLE,
    local_threads: int = DEFAULT_LOCAL_THREADS,
    local_allow_heavy: bool = False,
    warmup: int = 1,
    repeats: int = 1,
    run_label: str = "",
    output_dir: Optional[Path] = None,
    worker_info: Optional[Dict] = None,
) -> List[Dict]:
    """Backward-compatible wrapper returning the mode result list."""
    return run_benchmark_report(
        url=url, token=token, image_paths=image_paths, prompts=prompts,
        threshold=threshold, max_image_side=max_image_side,
        jpeg_quality=jpeg_quality, use_amp=use_amp,
        include_local=include_local, local_device=local_device,
        local_low_spec=local_low_spec, local_sample=local_sample,
        local_threads=local_threads, local_allow_heavy=local_allow_heavy,
        warmup=warmup, repeats=repeats, run_label=run_label,
        output_dir=output_dir, worker_info=worker_info,
    )["results"]


def load_result_rows(payload) -> List[Dict]:
    """Accept a report dict, a results list, or a single result dict."""
    if isinstance(payload, dict):
        if isinstance(payload.get("results"), list):
            return list(payload["results"])
        if "name" in payload:
            return [payload]
        return []
    if isinstance(payload, list):
        return [row for row in payload if isinstance(row, dict)]
    return []


def load_results_file(path):
    return load_result_rows(json.loads(Path(path).read_text(encoding="utf-8")))


def compare_results(
    remote_results: List[Dict],
    local_results: Optional[List[Dict]] = None,
) -> List[Dict]:
    """Build comparison rows with per-image metrics and speedups."""
    remote_rows = list(remote_results or [])
    local_rows = list(local_results or [])
    local_ref = None
    for row in local_rows:
        if row.get("name", "").startswith("local"):
            local_ref = row
            break
    if local_ref is None and local_rows:
        local_ref = local_rows[0]
    local_est_s = None
    if local_ref is not None:
        est = local_ref.get("estimated_full_s")
        if est is not None:
            local_est_s = float(est)
        else:
            local_est_s = float(local_ref.get("wall_s") or 0.0)
        if local_est_s <= 0:
            local_est_s = None
    sequential_wall = None
    for row in remote_rows:
        if row.get("name") == "sequential_single":
            sequential_wall = float(row.get("wall_s") or 0.0)
            break
    comparison = []
    for row in remote_rows:
        successful = int(row.get("successful") or 0)
        failed = int(row.get("failed") or 0)
        images = int(row.get("images") or (successful + failed))
        wall = float(row.get("wall_s") or 0.0)
        denom = max(1, successful)

        def per_image(field: str) -> Optional[float]:
            if successful <= 0:
                return None
            try:
                return round(float(row.get(field) or 0.0) / denom, 2)
            except (TypeError, ValueError):
                return None

        entry = {
            "name": row.get("name", ""),
            "images": images,
            "successful": successful,
            "failed": failed,
            "requests": int(row.get("requests") or 0),
            "success_rate": round(
                successful / images, 4,
            ) if images else 0.0,
            "wall_s": round(wall, 3),
            "images_per_minute": round(
                float(row.get("images_per_minute") or 0.0), 2,
            ),
            "avg_server_ms_per_image": per_image("server_inference_ms"),
            "avg_transfer_ms_per_image": per_image("transfer_ms"),
            "avg_encode_ms_per_image": per_image("encode_ms"),
            "avg_rescale_ms_per_image": per_image("rescale_ms"),
            "avg_total_ms_per_image": per_image("total_ms"),
            "avg_write_ms_per_image": per_image("write_ms"),
            "speedup_vs_local": (
                round(local_est_s / wall, 2)
                if local_est_s and wall > 0 else None
            ),
            "speedup_vs_remote_sequential": (
                round(sequential_wall / wall, 2)
                if sequential_wall and wall > 0 else None
            ),
        }
        if row.get("repeats"):
            entry["repeats"] = row.get("repeats")
            entry["wall_s_min"] = row.get("wall_s_min")
            entry["wall_s_max"] = row.get("wall_s_max")
        comparison.append(entry)
    for row in local_rows:
        name = row.get("name", "local")
        if any(item["name"] == name for item in comparison):
            continue
        wall = float(row.get("wall_s") or 0.0)
        successful = int(row.get("successful") or 0)
        images = int(row.get("images") or 0)
        estimated = row.get("estimated_full_s")
        comparison.append({
            "name": name,
            "images": int(row.get("total_images") or images),
            "sample_images": images,
            "successful": successful,
            "failed": int(row.get("failed") or 0),
            "requests": int(row.get("requests") or 0),
            "success_rate": round(successful / max(1, images), 4),
            "wall_s": round(wall, 3),
            "estimated_full_s": estimated,
            "images_per_minute": round(
                float(row.get("images_per_minute") or 0.0), 2,
            ),
            "avg_server_ms_per_image": None,
            "avg_transfer_ms_per_image": None,
            "avg_encode_ms_per_image": None,
            "avg_rescale_ms_per_image": None,
            "avg_total_ms_per_image": (
                round(float(row.get("total_ms") or 0.0)
                      / max(1, successful), 2)
                if successful else None
            ),
            "avg_write_ms_per_image": None,
            "speedup_vs_local": 1.0 if estimated else None,
            "speedup_vs_remote_sequential": None,
            "sampled": bool(row.get("sampled")),
            "local_cpu_threads": row.get("local_cpu_threads"),
        })
    return comparison


def format_comparison_markdown(
    comparison: List[Dict],
    *,
    worker_info: Optional[Dict] = None,
    parameters: Optional[Dict] = None,
    warmup_s: Optional[float] = None,
    run_label: str = "",
) -> str:
    worker = worker_info or {}
    params = parameters or {}
    lines = [f"# Remote Grounding DINO Benchmark{(' — ' + run_label) if run_label else ''}", ""]
    if worker:
        vram = worker.get("vram_gb")
        try:
            vram_text = f"{float(vram):.1f} GB"
        except (TypeError, ValueError):
            vram_text = "VRAM unknown"
        lines.append(
            "**Worker:** "
            f"{worker.get('gpu_name') or 'unknown'} ({vram_text}) · "
            f"device={worker.get('device')} · "
            f"gpu_concurrency={worker.get('gpu_concurrency', 1)}"
        )
    if params:
        lines.append(
            "**Parameters:** "
            f"images={params.get('images')} · "
            f"prompts={','.join(params.get('prompts') or [])} · "
            f"threshold={params.get('threshold')} · "
            f"max_image_side={params.get('max_image_side')} · "
            f"use_amp={params.get('use_amp')}"
        )
    if warmup_s is not None:
        lines.append(f"**Warm-up:** {warmup_s:.2f}s (excluded from timings)")
    lines += [
        "",
        "| Mode | OK | Fail | Req | Wall (s) | Img/min | "
        "Speedup vs Local | Speedup vs Sequential | "
        "Srv ms/img | Net ms/img | Total ms/img |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def fmt(value, digits=2):
        if value is None:
            return "n/a"
        return f"{value:.{digits}f}"

    def fmt_speedup(value):
        return "n/a" if value is None else f"{value:.2f}x"

    for row in comparison:
        wall = fmt(row.get("wall_s"))
        if row.get("estimated_full_s") is not None:
            wall = f"{wall} (est {row['estimated_full_s']:.2f})"
        lines.append(
            f"| {row.get('name')} | {row.get('successful')} | "
            f"{row.get('failed')} | {row.get('requests')} | {wall} | "
            f"{fmt(row.get('images_per_minute'), 1)} | "
            f"{fmt_speedup(row.get('speedup_vs_local'))} | "
            f"{fmt_speedup(row.get('speedup_vs_remote_sequential'))} | "
            f"{fmt(row.get('avg_server_ms_per_image'), 1)} | "
            f"{fmt(row.get('avg_transfer_ms_per_image'), 1)} | "
            f"{fmt(row.get('avg_total_ms_per_image'), 1)} |"
        )
    return "\n".join(lines) + "\n"


def write_comparison_csv(comparison: List[Dict], path) -> None:
    fields = [
        "name", "images", "successful", "failed", "requests",
        "success_rate", "wall_s", "estimated_full_s", "images_per_minute",
        "avg_server_ms_per_image", "avg_transfer_ms_per_image",
        "avg_encode_ms_per_image", "avg_rescale_ms_per_image",
        "avg_total_ms_per_image", "avg_write_ms_per_image",
        "speedup_vs_local", "speedup_vs_remote_sequential",
    ]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in comparison:
            writer.writerow(row)


def format_table(results: List[Dict]) -> str:
    lines = [
        f"{'mode':<20} {'ok':>4} {'fail':>4} {'req':>4} {'wall_s':>8} "
        f"{'img/min':>8} {'srv_ms':>8} {'net_ms':>8} {'tot_ms':>8}"
    ]
    for row in results:
        lines.append(
            f"{row['name']:<20} {row['successful']:>4} {row['failed']:>4} "
            f"{row['requests']:>4} {row['wall_s']:>8.2f} "
            f"{row['images_per_minute']:>8.1f} "
            f"{row['server_inference_ms']:>8.1f} "
            f"{row['transfer_ms']:>8.1f} {row['total_ms']:>8.1f}"
        )
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="", help="Worker base URL")
    parser.add_argument("--token", default="", help="Worker bearer token")
    parser.add_argument("--images-dir", default="",
                        help="Directory of images; generated if absent")
    parser.add_argument("--count", type=int, default=156)
    parser.add_argument("--prompts", default=",".join(DEFAULT_PROMPTS))
    parser.add_argument("--threshold", type=float, default=0.3)
    parser.add_argument("--max-image-side", type=int, default=1024)
    parser.add_argument("--use-amp", action="store_true")
    parser.add_argument("--warmup", type=int, default=1,
                        help="Untimed warm-up calls before measurement")
    parser.add_argument("--repeats", type=int, default=1,
                        help="Repeat each remote mode and report medians")
    parser.add_argument("--run-label", default="",
                        help="Label for reports, e.g. remote_t4")
    parser.add_argument("--local-baseline", action="store_true",
                        help="Also run a short sampled local baseline")
    parser.add_argument("--local-only", action="store_true",
                        help="Run only the sampled local baseline")
    parser.add_argument("--local-device", default="cpu")
    parser.add_argument("--local-standard", action="store_true")
    parser.add_argument("--local-sample", type=int,
                        default=DEFAULT_LOCAL_SAMPLE,
                        help="Local baseline images (default 8, max 24)")
    parser.add_argument("--local-threads", type=int,
                        default=DEFAULT_LOCAL_THREADS,
                        help="Local baseline CPU threads (default 2, max 4)")
    parser.add_argument("--allow-heavy-cpu", action="store_true",
                        help="Allow local sample above 24 images")
    parser.add_argument("--local-json", default="",
                        help="Local baseline JSON to include in comparison")
    parser.add_argument("--output", default="", help="Write JSON results here")
    parser.add_argument("--output-dir", default="",
                        help="Directory for per-image JSONL outputs")
    parser.add_argument("--compare-output", default="",
                        help="Write Markdown comparison report here")
    parser.add_argument("--compare-csv", default="",
                        help="Write CSV comparison table here")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    images = collect_images(args.images_dir, max(1, args.count))
    prompts = [p.strip() for p in args.prompts.split(",") if p.strip()]

    if args.local_only:
        local_only = run_local_baseline(
            name=("local_cpu_onnx"
                  if args.local_device == "cpu"
                  and not args.local_standard else "local"),
            image_paths=images, prompts=prompts,
            threshold=args.threshold, device=args.local_device,
            low_spec=not args.local_standard,
            sample_count=args.local_sample, threads=args.local_threads,
            allow_heavy=args.allow_heavy_cpu,
            output_dir=Path(args.output_dir) if args.output_dir else None,
        )
        report = {
            "run_label": args.run_label,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "worker": None,
            "warmup_s": 0.0,
            "parameters": {
                "images": len(images), "prompts": prompts,
                "threshold": args.threshold,
                "max_image_side": args.max_image_side,
                "use_amp": False,
            },
            "results": [local_only],
        }
        if args.output:
            Path(args.output).write_text(json.dumps(report, indent=2))
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(format_table([local_only]))
        return report

    if not args.url:
        parser.error("--url is required unless --local-only is used")

    worker_info = fetch_worker_info(args.url, args.token)
    report = run_benchmark_report(
        url=args.url, token=args.token, image_paths=images,
        prompts=prompts, threshold=args.threshold,
        max_image_side=max(256, min(2048, args.max_image_side)),
        use_amp=args.use_amp,
        include_local=args.local_baseline,
        local_device=args.local_device,
        local_low_spec=not args.local_standard,
        local_sample=args.local_sample,
        local_threads=args.local_threads,
        local_allow_heavy=args.allow_heavy_cpu,
        warmup=args.warmup,
        repeats=args.repeats,
        run_label=args.run_label,
        output_dir=Path(args.output_dir) if args.output_dir else None,
        worker_info=worker_info,
    )
    remote_rows = [
        row for row in report["results"]
        if not str(row.get("name", "")).startswith("local")
    ]
    local_rows = []
    if args.local_json:
        local_rows.extend(load_results_file(args.local_json))
    local_rows.extend(
        row for row in report["results"]
        if str(row.get("name", "")).startswith("local")
    )
    comparison = compare_results(remote_rows, local_rows)
    if args.compare_output:
        out = Path(args.compare_output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(format_comparison_markdown(
            comparison, worker_info=worker_info,
            parameters=report["parameters"],
            warmup_s=report["warmup_s"], run_label=args.run_label,
        ))
    if args.compare_csv:
        write_comparison_csv(comparison, args.compare_csv)
    if args.output:
        report["comparison"] = comparison
        Path(args.output).write_text(json.dumps(report, indent=2))
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_table(report["results"]))
        if comparison:
            print()
            print(format_comparison_markdown(
                comparison, worker_info=worker_info,
                parameters=report["parameters"],
                warmup_s=report["warmup_s"], run_label=args.run_label,
            ))
    return report

if __name__ == "__main__":
    main()
