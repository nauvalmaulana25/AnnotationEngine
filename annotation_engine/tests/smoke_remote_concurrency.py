"""Headless smoke test for the controlled concurrency experiment harness."""
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from colab_worker import benchmark_concurrency as bench

failures = []


def check(name, cond, extra=""):
    if cond:
        print(f"PASS {name}")
    else:
        print(f"FAIL {name} {extra}")
        failures.append(name)


results = bench.run_experiment(
    images_count=4, batch_size=2, delay_ms=25.0, http_concurrency=2,
)
by_name = {row["name"]: row for row in results}
expected_names = [
    "sequential_single_gpu1",
    "batch_sequential_gpu1",
    "batch_http2_gpu1",
    "batch_http2_gpu2",
]
check("experiment runs all four controlled configurations",
      list(by_name) == expected_names, list(by_name))
check("all benchmark requests succeed",
      all(row["all_ok"] and row["statuses"] == [200]
          for row in results), results)
check("sequential single sends one request per image",
      by_name["sequential_single_gpu1"]["requests"] == 4
      and by_name["sequential_single_gpu1"]["batch_size"] == 1,
      by_name["sequential_single_gpu1"])
check("batching reduces request count with gpu_concurrency=1",
      by_name["batch_sequential_gpu1"]["requests"] == 2
      and by_name["batch_sequential_gpu1"]["peak_backend_active"] == 1,
      by_name["batch_sequential_gpu1"])
check("HTTP concurrency does not overlap GPU work when gpu_concurrency=1",
      by_name["batch_http2_gpu1"]["max_in_flight"] == 2
      and by_name["batch_http2_gpu1"]["peak_backend_active"] == 1,
      by_name["batch_http2_gpu1"])
check("gpu_concurrency=2 allows two overlapping backend calls",
      by_name["batch_http2_gpu2"]["peak_backend_active"] == 2,
      by_name["batch_http2_gpu2"])

print()
if failures:
    print(f"FINAL_REMOTE_CONCURRENCY_FAILED: {failures}")
    sys.exit(1)
print("FINAL_REMOTE_CONCURRENCY_OK")
