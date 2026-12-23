"""Headless smoke test for the 156-image-capable remote benchmark harness."""
import json
import os
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import uvicorn

from colab_worker import benchmark_remote as bench
from colab_worker import worker_server as ws

failures = []


def check(name, cond, extra=""):
    if cond:
        print(f"PASS {name}")
    else:
        print(f"FAIL {name} {extra}")
        failures.append(name)


def _free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class _BenchDino:
    def detect(self, image, prompts, threshold, use_amp=False):
        time.sleep(0.005)
        return [{"label": "person", "score": 0.8, "box": [1, 1, 20, 20]}]

    def detect_batch(self, images, prompts, threshold, use_amp=False):
        time.sleep(0.005)
        return [[{"label": "person", "score": 0.8, "box": [1, 1, 20, 20]}]
                for _ in images]


def _start_worker():
    token = "bench-smoke-token"
    app = ws.create_app(
        ws.WorkerSettings(token=token, gpu_name="synthetic"),
        backends={"grounding_dino": _BenchDino()},
    )
    port = _free_port()
    config = uvicorn.Config(
        app, host="127.0.0.1", port=port, log_level="error",
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while time.time() < deadline and not getattr(server, "started", False):
        time.sleep(0.05)
    return server, thread, f"http://127.0.0.1:{port}", token


server, thread, url, token = _start_worker()
tmp = Path(tempfile.mkdtemp(prefix="ae_bench_"))
try:
    images = bench.generate_dataset(tmp / "dataset", count=8)
    check("dataset generator creates the requested image files",
          len(images) == 8 and all(path.is_file() for path in images),
          len(images))
    repeated = bench.collect_images(tmp / "dataset", count=10)
    check("collect_images pads to the requested count by reusing images",
          len(repeated) == 10 and repeated[0] == images[0],
          len(repeated))
    collapsed = bench.collect_images(tmp / "dataset", count=156)
    check("collect_images can build a 156-image list from a small folder",
          len(collapsed) == 156, len(collapsed))

    sampled = bench.sample_images(images, 3)
    check("sample_images picks evenly spaced images deterministically",
          sampled == [images[0], images[2], images[5]],
          sampled)
    from annotation_engine.services import device as dev

    check("local baseline defaults to a small sampled run",
          bench.local_baseline_limits(8, 2, 156) == (8, 2))
    with mock.patch.object(dev, "_available_cpus", return_value=16):
        check("local baseline caps threads to the CPU safeguard",
              bench.local_baseline_limits(156, 99, 156) == (24, 8)
              and bench.local_baseline_limits(
                  156, 8, 156, allow_heavy=True,
              ) == (156, 8),
              (bench.local_baseline_limits(156, 99, 156),
               bench.local_baseline_limits(
                   156, 8, 156, allow_heavy=True)))
    with mock.patch.object(dev, "_available_cpus", return_value=2):
        check("low-core local baseline stays at one thread",
              bench.local_baseline_limits(8, 4, 156) == (8, 1),
              bench.local_baseline_limits(8, 4, 156))

    class FakeLocalService:
        calls = 0
        threads = []

        def __init__(self, device="auto", **kwargs):
            self.device_description = "fake CPU"

        def set_threads(self, count):
            type(self).threads.append(count)

        def detect(self, path, prompts, threshold):
            type(self).calls += 1
            time.sleep(0.002)
            return [{"label": "person", "score": 0.8,
                     "box": [1, 1, 10, 10]}]

        def unload(self):
            pass

    with mock.patch(
        "annotation_engine.services.grounding_dino."
        "LocalGroundingDINOService",
        FakeLocalService,
    ):
        local_payload = bench.run_local_baseline(
            name="fake_local", image_paths=images,
            prompts=["person"], threshold=0.3, device="cpu",
            sample_count=3, threads=2,
            output_dir=tmp / "local_out",
        )
    check("local baseline runs only the sampled images with capped threads",
          FakeLocalService.calls == 3
          and FakeLocalService.threads == [2]
          and local_payload["sample_size"] == 3
          and local_payload["total_images"] == 8
          and local_payload["sampled"] is True
          and local_payload["local_cpu_threads"] == 2
          and local_payload["estimated_full_s"] is not None
          and local_payload["estimated_full_s"] > 0,
          (FakeLocalService.calls, FakeLocalService.threads,
           local_payload))
    local_lines = Path(local_payload["output_path"]).read_text().splitlines()
    check("local baseline writes only sampled JSONL rows",
          len(local_lines) == 3, len(local_lines))

    results = bench.run_benchmark(
        url=url, token=token, image_paths=images,
        prompts=["person"], threshold=0.3,
        output_dir=tmp / "out",
    )
    by_name = {row["name"]: row for row in results}
    check("benchmark runs all four remote modes",
          list(by_name) == [
              "sequential_single", "prefetch_single",
              "batch2_prefetch", "batch4_prefetch",
          ],
          list(by_name))
    check("all benchmark modes annotate every image",
          all(row["successful"] == 8
              and row["failed"] == 0 and row["images"] == 8
              for row in results), results)
    check("request counts reflect single vs batched calls",
          by_name["sequential_single"]["requests"] == 8
          and by_name["prefetch_single"]["requests"] == 8
          and by_name["batch2_prefetch"]["requests"] == 4
          and by_name["batch4_prefetch"]["requests"] == 2,
          {name: row["requests"] for name, row in by_name.items()})
    check("server inference ms is recorded from worker timing",
          all(row["server_inference_ms"] > 0 for row in results),
          {name: row["server_inference_ms"] for name, row in by_name.items()})
    check("wall time and images per minute are populated",
          all(row["wall_s"] > 0 and row["images_per_minute"] > 0
              for row in results),
          {name: row["wall_s"] for name, row in by_name.items()})
    check("per-mode JSONL output is written for each image",
          all(
              row["output_path"]
              and Path(row["output_path"]).is_file()
              and len(Path(row["output_path"]).read_text().splitlines()) == 8
              for row in results
          ),
          [row.get("output_path") for row in results])

    table = bench.format_table(results)
    check("table output mentions every mode",
          all(name in table for name in by_name), table)

    # Worker metadata fetch reports the live worker's health fields.
    info = bench.fetch_worker_info(url, token)
    check("fetch_worker_info returns worker GPU and concurrency metadata",
          info.get("status") == "ok"
          and info.get("gpu_name") == "synthetic"
          and info.get("api_version") == "1"
          and info.get("gpu_concurrency") == 1,
          info)

    # Report: warmup is excluded from measurement; repeats aggregate medians.
    report = bench.run_benchmark_report(
        url=url, token=token, image_paths=images[:4],
        prompts=["person"], threshold=0.3,
        warmup=1, repeats=2, run_label="t4-test",
        output_dir=tmp / "report_out",
        worker_info=info,
    )
    check("report carries worker metadata, parameters and warmup",
          report["run_label"] == "t4-test"
          and report["worker"]["gpu_name"] == "synthetic"
          and report["parameters"]["images"] == 4
          and report["warmup_s"] > 0
          and report["warmup"] == 1
          and report["repeats"] == 2,
          {k: report[k] for k in (
              "run_label", "warmup", "warmup_s", "repeats")})
    check("repeated modes expose median/min/max and run values",
          all(
              row.get("repeats") == 2
              and row.get("wall_s_min") <= row.get("wall_s") <= row.get("wall_s_max")
              and len(row.get("run_values", {}).get("wall_s", [])) == 2
              and row.get("successful") == 4
              for row in report["results"]
          ),
          [(row["name"], row.get("wall_s"), row.get("wall_s_min"),
            row.get("wall_s_max")) for row in report["results"]])

    # Comparison engine: per-image metrics and speedups.
    local_row = dict(local_payload)
    local_row["estimated_full_s"] = 100.0
    comparison = bench.compare_results(report["results"], [local_row])
    comp_by_name = {row["name"]: row for row in comparison}
    seq_wall = comp_by_name["sequential_single"]["wall_s"]
    batch4_wall = comp_by_name["batch4_prefetch"]["wall_s"]
    check("comparison computes speedups and per-image metrics",
          comp_by_name["sequential_single"]["speedup_vs_local"]
          == round(100.0 / seq_wall, 2)
          and comp_by_name["batch4_prefetch"]["speedup_vs_remote_sequential"]
          == round(seq_wall / batch4_wall, 2)
          and comp_by_name["sequential_single"]["success_rate"] == 1.0
          and comp_by_name["sequential_single"]["avg_server_ms_per_image"] > 0,
          comp_by_name)
    check("comparison includes local baseline row with extrapolation",
          "fake_local" in comp_by_name
          and comp_by_name["fake_local"]["estimated_full_s"] == 100.0
          and comp_by_name["fake_local"]["sampled"] is True,
          comp_by_name.get("fake_local"))
    check("comparison without local data marks speedup n/a",
          all(row["speedup_vs_local"] is None
              for row in bench.compare_results(report["results"], [])))

    md = bench.format_comparison_markdown(
        comparison, worker_info=info, parameters=report["parameters"],
        warmup_s=report["warmup_s"], run_label="t4-test",
    )
    check("markdown comparison includes worker, warmup and all modes",
          "synthetic" in md
          and "Warm-up" in md
          and all(name in md for name in (
              "sequential_single", "prefetch_single",
              "batch2_prefetch", "batch4_prefetch"))
          and "Speedup vs Sequential" in md,
          md)
    csv_path = tmp / "compare.csv"
    bench.write_comparison_csv(comparison, csv_path)
    csv_text = csv_path.read_text()
    check("CSV comparison writes header and a row per mode",
          "speedup_vs_local" in csv_text
          and "batch4_prefetch" in csv_text
          and len(csv_text.strip().splitlines()) == len(comparison) + 1,
          csv_text[:300])

    # load_results_file accepts both a report dict and a plain list.
    report_path = tmp / "report.json"
    report_path.write_text(json.dumps(report))
    loaded = bench.load_results_file(report_path)
    check("load_results_file reads a report wrapper",
          len(loaded) == len(report["results"])
          and loaded[0]["name"] == "sequential_single")
    list_path = tmp / "list.json"
    list_path.write_text(json.dumps(report["results"]))
    check("load_results_file reads a plain results list",
          len(bench.load_results_file(list_path)) == len(report["results"]))

    # CLI --local-only does not require a worker URL and stays sampled.
    class FakeCliLocal:
        calls = 0
        threads = []

        def __init__(self, device="auto", **kwargs):
            self.device_description = "fake CPU"

        def set_threads(self, count):
            type(self).threads.append(count)

        def detect(self, path, prompts, threshold):
            type(self).calls += 1
            time.sleep(0.002)
            return [{"label": "person", "score": 0.8,
                     "box": [1, 1, 10, 10]}]

        def unload(self):
            pass

    local_out = tmp / "cli_local.json"
    with mock.patch(
        "annotation_engine.services.grounding_dino."
        "LocalGroundingDINOService",
        FakeCliLocal,
    ):
        local_report = bench.main([
            "--local-only",
            "--images-dir", str(tmp / "dataset"),
            "--count", "8",
            "--local-sample", "3",
            "--local-threads", "2",
            "--output", str(local_out),
        ])
    check("--local-only runs sampled local baseline without a URL",
          FakeCliLocal.calls == 3
          and FakeCliLocal.threads == [2]
          and local_report["worker"] is None
          and local_out.is_file()
          and local_report["results"][0]["name"] == "local_cpu"
          and local_report["results"][0]["estimated_full_s"] is not None,
          (FakeCliLocal.calls, FakeCliLocal.threads,
           local_report["results"][0].get("estimated_full_s")))
    try:
        bench.main(["--images-dir", str(tmp / "dataset"), "--count", "2"],
                   )
    except SystemExit:
        _cli_error = True
    else:
        _cli_error = False
    check("CLI requires --url unless --local-only", _cli_error)
finally:
    server.should_exit = True
    thread.join(timeout=5)

print()
if failures:
    print(f"FINAL_REMOTE_BENCHMARK_FAILED: {failures}")
    sys.exit(1)
print("FINAL_REMOTE_BENCHMARK_OK")
