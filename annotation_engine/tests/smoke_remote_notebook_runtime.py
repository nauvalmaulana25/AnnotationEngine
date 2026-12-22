"""Portable notebook launcher helper checks (Batch 1)."""
import io
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from colab_worker import worker_launcher as wl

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


# Importing the helper must not pull in torch, Colab or Kaggle packages.
check("helper import does not load torch", "torch" not in sys.modules,
      sorted(m for m in sys.modules if m.split(".")[0] == "torch"))

never = lambda path: False  # noqa: E731 - test double for Path.exists

# --- environment detection -------------------------------------------------
check("detects Colab from COLAB_* env",
      wl.detect_environment({"COLAB_GPU": "0"}, exists=never) == "colab")
with mock.patch.dict(sys.modules, {"google.colab": mock.MagicMock()}):
    check("detects Colab from imported google.colab",
          wl.detect_environment({}, exists=never) == "colab")
check("detects Kaggle from KAGGLE_* env",
      wl.detect_environment({"KAGGLE_KERNEL_RUN_TYPE": "Interactive"},
                            exists=never) == "kaggle")
check("detects Colab from /content when no markers",
      wl.detect_environment({}, exists=lambda p: Path(p) == Path("/content"))
      == "colab")
check("detects Kaggle from /kaggle when no markers",
      wl.detect_environment({}, exists=lambda p: Path(p) == Path("/kaggle"))
      == "kaggle")
check("falls back to generic",
      wl.detect_environment({}, exists=never) == "generic")
check("Kaggle kernel markers win over stray COLAB_* env",
      wl.detect_environment(
          {"COLAB_RELEASE_TAG": "2026", "KAGGLE_URL_BASE": "https://kaggle"},
          exists=never) == "kaggle")
check("Kaggle T4 x2 image with Colab-derived env vars is Kaggle",
      wl.detect_environment({
          "COLAB_WARMUP_DEFAULTS": "1",
          "COLAB_RELEASE_TAG": (
              "release-colab-external-images_20261027-060057_RC00"
          ),
          "COLAB_JUPYTER_IP": "127.0.0.1",
          "COLAB_IMAGE_TYPE": "gpu",
          "COLAB_LANGUAGE_SERVER_PROXY": "/usr/colab/bin/language_service",
          "KAGGLE_URL_BASE": "https://www.kaggle.com",
          "KAGGLE_KERNEL_RUN_TYPE": "Interactive",
          "KAGGLE_DISABLE_GOOGLE_GENERATIVE_AI_INTEGRATION": "True",
      }, exists=never) == "kaggle")
check("pure Colab env without Kaggle kernel markers stays Colab",
      wl.detect_environment(
          {"COLAB_RELEASE_TAG": "release-colab", "COLAB_GPU": "0"},
          exists=never) == "colab")
check("Kaggle chosen when both /kaggle and /content exist",
      wl.detect_environment(
          {}, exists=lambda p: Path(p) in {Path("/kaggle"), Path("/content"),
                                           Path("/kaggle/working")})
      == "kaggle")
check("detects Kaggle from /kaggle/working when no markers",
      wl.detect_environment(
          {}, exists=lambda p: Path(p) == Path("/kaggle/working"))
      == "kaggle")

# --- runtime paths ---------------------------------------------------------
colab_paths = wl.runtime_paths({}, env_name="colab")
check("Colab paths live under /content",
      colab_paths["work_dir"] == Path("/content")
      and colab_paths["models_dir"] == Path("/content/annotation_engine_models")
      and colab_paths["log_path"] == Path("/content/worker_server.log")
      and colab_paths["cloudflared_bin"] == Path("/content/bin/cloudflared")
      and colab_paths["port"] == 8000
      and colab_paths["device"] == "cuda:0",
      colab_paths)

kaggle_paths = wl.runtime_paths({}, env_name="kaggle")
check("Kaggle paths live under /kaggle/working",
      kaggle_paths["work_dir"] == Path("/kaggle/working")
      and kaggle_paths["models_dir"]
      == Path("/kaggle/working/annotation_engine_models")
      and kaggle_paths["log_path"] == Path("/kaggle/working/worker_server.log")
      and kaggle_paths["cloudflared_bin"]
      == Path("/kaggle/working/bin/cloudflared"),
      kaggle_paths)

with tempfile.TemporaryDirectory() as raw_tmp:
    tmp = Path(raw_tmp)
    generic_paths = wl.runtime_paths({}, cwd=tmp, env_name="generic")
    check("generic paths use the given working directory",
          generic_paths["work_dir"] == tmp
          and generic_paths["models_dir"] == tmp / "annotation_engine_models"
          and generic_paths["log_path"] == tmp / "worker_server.log"
          and generic_paths["cloudflared_bin"] == tmp / "bin" / "cloudflared",
          generic_paths)

    overrides = wl.runtime_paths({
        "WORKER_MODELS_DIR": str(tmp / "custom_models"),
        "WORKER_PORT": "8123",
        "WORKER_DEVICE": "cuda:1",
        "WORKER_WORK_DIR": str(tmp / "run"),
        "WORKER_LOG_PATH": str(tmp / "logs" / "w.log"),
        "CLOUDFLARED_BIN": str(tmp / "cf"),
    }, env_name="kaggle")
    check("env overrides win over Kaggle defaults",
          overrides["models_dir"] == tmp / "custom_models"
          and overrides["port"] == 8123
          and overrides["device"] == "cuda:1"
          and overrides["work_dir"] == tmp / "run"
          and overrides["log_path"] == tmp / "logs" / "w.log"
          and overrides["cloudflared_bin"] == tmp / "cf",
          overrides)

    expect_raises("invalid WORKER_PORT is rejected", ValueError,
                  lambda: wl.runtime_paths({"WORKER_PORT": "abc"},
                                           env_name="colab"))
    expect_raises("out-of-range WORKER_PORT is rejected", ValueError,
                  lambda: wl.runtime_paths({"WORKER_PORT": "70000"},
                                           env_name="colab"))

# --- cloudflared -----------------------------------------------------------
check("x86_64 maps to linux-amd64",
      wl.cloudflared_asset("x86_64") == "cloudflared-linux-amd64")
check("aarch64 maps to linux-arm64",
      wl.cloudflared_asset("aarch64") == "cloudflared-linux-arm64")
check("arm64 maps to linux-arm64",
      wl.cloudflared_asset("arm64") == "cloudflared-linux-arm64")
expect_raises("unknown architecture is rejected", ValueError,
              lambda: wl.cloudflared_asset("mips"))

payload = b"FAKE-CLOUDFLARED-BINARY"
seen = {}


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def fake_urlopen(url, timeout=None):
    seen["url"] = url
    seen["timeout"] = timeout
    return FakeResponse(payload)


with tempfile.TemporaryDirectory() as raw_tmp:
    target = Path(raw_tmp) / "bin" / "cloudflared"
    with mock.patch.object(wl.urllib.request, "urlopen", fake_urlopen):
        result = wl.download_cloudflared(target, machine="x86_64")
    mode = target.stat().st_mode & 0o777
    check("download_cloudflared writes the binary and chmods 0755",
          result == target
          and target.read_bytes() == payload
          and mode == 0o755,
          (result, mode))
    check("download_cloudflared requests the matching release asset",
          seen.get("url", "").endswith("/cloudflared-linux-amd64")
          and seen.get("url", "").startswith("https://"),
          seen.get("url"))

# --- launch commands -------------------------------------------------------
with tempfile.TemporaryDirectory() as raw_tmp:
    tmp = Path(raw_tmp)
    bare = wl.build_uvicorn_command(8000, tmp)
    check("uvicorn command targets a standalone worker_server module",
          bare[0] == sys.executable
          and bare[1:5] == ["-m", "uvicorn", "worker_server:app", "--host"]
          and bare[5] == "127.0.0.1"
          and bare[6] == "--port"
          and bare[7] == "8000",
          bare)

    (tmp / "colab_worker").mkdir()
    (tmp / "colab_worker" / "worker_server.py").write_text("")
    packaged = wl.build_uvicorn_command(8888, tmp)
    check("uvicorn command adapts to a package checkout",
          "colab_worker.worker_server:app" in packaged
          and packaged[-1] == "8888",
          packaged)
    check("uvicorn command accepts an explicit module",
          "custom.worker:app" in wl.build_uvicorn_command(1, tmp, module="custom.worker:app"))

cf = wl.build_cloudflared_command("/tmp/cf", 8000)
check("cloudflared command is a quick tunnel with autoupdate disabled",
      cf == ["/tmp/cf", "tunnel", "--url", "http://127.0.0.1:8000",
             "--no-autoupdate"],
      cf)

# --- batch notebook detection ---------------------------------------------
check("Kaggle Batch run type is non-interactive",
      wl.is_batch_notebook({"KAGGLE_KERNEL_RUN_TYPE": "Batch"}))
check("Kaggle Save & Run All is non-interactive",
      wl.is_batch_notebook({"KAGGLE_KERNEL_RUN_TYPE": "Save & Run All"}))
check("Kaggle Interactive run type stays interactive",
      not wl.is_batch_notebook({"KAGGLE_KERNEL_RUN_TYPE": "Interactive"}))
check("plain environment stays interactive", not wl.is_batch_notebook({}))
check("WORKER_NONINTERACTIVE forces batch detection",
      wl.is_batch_notebook({"WORKER_NONINTERACTIVE": "1"}))

# --- device selection ------------------------------------------------------
class FakeCuda:
    def __init__(self, available, count=1, name="Tesla T4"):
        self._available = available
        self._count = count
        self._name = name

    def is_available(self):
        return self._available

    def device_count(self):
        return self._count

    def get_device_name(self, index=0):
        return self._name


class FakeTorch:
    def __init__(self, available, count=1, name="Tesla T4"):
        self.cuda = FakeCuda(available, count, name)


check("requested device always wins",
      wl.select_device(FakeTorch(False), requested="cuda:1") == "cuda:1")
check("CUDA availability selects cuda:0",
      wl.select_device(FakeTorch(True)) == "cuda:0")
check("missing CUDA falls back to cpu",
      wl.select_device(FakeTorch(False)) == "cpu")
broken = mock.MagicMock()
broken.cuda.is_available.side_effect = RuntimeError("no driver")
check("driver errors fall back to cpu", wl.select_device(broken) == "cpu")
check("device summary reports GPU count and choice",
      wl.describe_device(FakeTorch(True, 2, "Tesla T4"), "cuda:0")
      == "Tesla T4 x2 (using cuda:0)",
      wl.describe_device(FakeTorch(True, 2, "Tesla T4"), "cuda:0"))

# --- notebook setup cells (Batch 2) ---------------------------------------
nb_path = Path(__file__).resolve().parent.parent.parent / "colab_worker" / \
    "annotation_engine_worker.ipynb"
try:
    notebook = json.loads(nb_path.read_text())
    sources = ["".join(cell.get("source") or [])
               for cell in notebook.get("cells", [])]
    joined = "\n".join(sources)
    structure_ok = notebook.get("nbformat") == 4 and len(sources) >= 8
except Exception as exc:
    notebook, sources, joined, structure_ok = {}, [], "", False
    print("notebook load error:", repr(exc))
check("notebook is valid nbformat 4 JSON with the expected cells",
      structure_ok, (notebook.get("nbformat"), len(sources)))

launcher_cell = next(
    (text for text in sources if text.startswith("%%writefile worker_launcher.py")),
    "",
)
embedded_launcher = launcher_cell.split("\n", 1)[1] if launcher_cell else ""
launcher_file = (nb_path.parent / "worker_launcher.py").read_text()
check("notebook embeds the launcher helper identical to its source file",
      embedded_launcher.rstrip("\n") == launcher_file.rstrip("\n"),
      (len(embedded_launcher), len(launcher_file)))

setup_cell = next(
    (text for text in sources
     if "Python-driven setup" in text and "REQUIREMENTS" in text),
    "",
)
check("setup uses Python subprocess pip instead of shell magics",
      "subprocess.check_call(" in setup_cell
      and '"pip", "install"' in setup_cell
      and "!pip" not in setup_cell
      and "!wget" not in setup_cell,
      setup_cell[:400])
check("setup installs the worker dependencies and CLIP fork",
      all(name in setup_cell for name in (
          "fastapi>=0.110", "uvicorn[standard]>=0.29", "python-multipart",
          "ultralytics", "transformers", "opencv-python-headless",
          "git+https://github.com/ultralytics/CLIP.git",
      )))
check("setup downloads cloudflared through the launcher helper",
      "download_cloudflared(PATHS[\"cloudflared_bin\"]" in setup_cell
      and "runtime_paths()" in setup_cell
      and "platform.machine()" in setup_cell)
check("setup prints environment, runtime and path details",
      all(token in setup_cell for token in (
          "Environment :", "Python      :", "Platform    :",
          "Machine     :", "Models dir  :", "Cloudflared :",
      )))
check("setup failure guidance covers Kaggle internet and Colab",
      "Settings -> Internet -> On" in setup_cell
      and "Kaggle" in setup_cell
      and "Colab needs an internet-enabled runtime" in setup_cell)

drive_cell = next(
    (text for text in sources if "USE_DRIVE" in text and "drive.mount" in text),
    "",
)
check("Drive cell is opt-in and skips non-Colab hosts",
      "USE_DRIVE = False" in drive_cell
      and 'PATHS["environment"] != "colab"' in drive_cell
      and "Skipped (not Colab)" in drive_cell
      and "from google.colab import drive" in drive_cell)

launcher_index = sources.index(launcher_cell) if launcher_cell else -1
setup_index = sources.index(setup_cell) if setup_cell else -1
check("launcher helper is written before the setup cell runs",
      launcher_index != -1 and setup_index != -1
      and launcher_index < setup_index,
      (launcher_index, setup_index))
check("notebook still embeds the worker server and run cells",
      "%%writefile worker_server.py" in joined
      and "cloudflared" in joined
      and "trycloudflare" in joined)
check("notebook setup has no hardcoded bearer token or tunnel URL",
      "test-token" not in joined
      and "Bearer secret" not in joined)

# --- notebook run cell (Batch 3) ------------------------------------------
run_cell = next(
    (text for text in sources
     if "build_cloudflared_command" in text and "health_ok" in text),
    "",
)
check("run cell detects environment and paths through the launcher",
      "PATHS = runtime_paths()" in run_cell
      and any(f'{key} = ' in run_cell for key in (
          "WORK_DIR", "MODELS_DIR", "LOG_PATH", "CLOUDFLARED_BIN", "PORT"))
      and "ENVIRONMENT = PATHS[\"environment\"]" in run_cell)
check("run cell imports the platform helpers",
      all(name in run_cell for name in (
          "build_cloudflared_command", "build_uvicorn_command",
          "describe_device", "is_batch_notebook", "runtime_paths",
          "select_device",
      )))
check("run cell refuses batch/commit notebooks with clear guidance",
      "if is_batch_notebook():" in run_cell
      and "Save & Run All" in run_cell
      and "Run this notebook interactively and keep the cell running."
      in run_cell
      and "raise RuntimeError(" in run_cell)
check("run cell honors WORKER_DEVICE override and reports GPU selection",
      'os.environ.get("WORKER_DEVICE")' in run_cell
      and "select_device(_torch, requested=requested_device)" in run_cell
      and "GPU_SUMMARY = describe_device(_torch, DEVICE)" in run_cell)
check("run cell starts uvicorn in the detected working directory",
      "build_uvicorn_command(PORT, WORK_DIR)" in run_cell
      and "cwd=WORK_DIR" in run_cell
      and "WORKER_TOKEN" in run_cell and "WORKER_DEVICE" in run_cell
      and "WORKER_MODELS_DIR" in run_cell
      and 'WORKER_GPU_CONCURRENCY"] = "1"' in run_cell)
check("run cell runs an authenticated health check on the chosen port",
      'f"http://127.0.0.1:{PORT}/health"' in run_cell
      and 'f"Bearer {TOKEN}"' in run_cell)
check("run cell starts the tunnel via helper with the absolute binary",
      "build_cloudflared_command(CLOUDFLARED_BIN, PORT)" in run_cell
      and "trycloudflare" in run_cell
      and "cloudflared tunnel --url" not in run_cell)
check("run cell prints environment, GPU, models dir, URL and token",
      all(token in run_cell for token in (
          "Environment :", "GPU         :", "Models dir  :",
          "Server URL  :", "API Token   :",
      )))
check("run cell surfaces the worker log tail on failure",
      "LOG_PATH_OBJ.read_text" in run_cell
      and "show_server_log()" in run_cell)
check("run cell terminates both processes in finally",
      "stop_worker([tunnel, server], server_log)" in run_cell
      and "except KeyboardInterrupt" in run_cell
      and "finally:" in run_cell)
check("run cell has no hardcoded /content path",
      "/content/" not in run_cell
      and '"/content"' not in run_cell)
check("run cell preflights worker_server.py existence in work dir",
      "def worker_source_ready():" in run_cell
      and "WORK_DIR_PATH / \"worker_server.py\"" in run_cell
      and "if not worker_source_ready():" in run_cell
      and "Re-run the cell that writes worker_server.py" in run_cell)
check("run cell startup diagnostics include env/cwd/work_dir/command",
      "def launch_details():" in run_cell
      and "environment={ENVIRONMENT}, cwd={Path.cwd()}, work_dir={WORK_DIR}"
      in run_cell
      and "command={' '.join(build_uvicorn_command(PORT, WORK_DIR))}"
      in run_cell
      and "launch_details()" in run_cell)
check("run cell reports an empty worker log explicitly",
      "worker log is empty" in run_cell)

if failures:
    print(f"{len(failures)} FAILED: {failures}")
    sys.exit(1)
print("FINAL_REMOTE_NOTEBOOK_RUNTIME_OK")
