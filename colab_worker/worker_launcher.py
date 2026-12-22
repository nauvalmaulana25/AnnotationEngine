"""Portable launcher helpers for the remote GPU worker notebook.

The worker server itself is plain FastAPI and runs anywhere. This module only
holds the environment-specific glue needed by the notebook launcher so the same
notebook can run on Google Colab, Kaggle Notebooks, or a generic Linux GPU host.

Nothing platform-specific (``google.colab``, ``kaggle`` or ``torch``) is
imported at module load time. The helpers take an optional ``env`` mapping and
an optional ``torch_module`` so they can be unit-tested with fakes.

Environment overrides (always win over detected defaults):

``WORKER_MODELS_DIR``  model cache directory
``WORKER_PORT``        local Uvicorn port (default ``8000``)
``WORKER_DEVICE``      torch device string (default ``cuda:0`` when available)
``WORKER_WORK_DIR``    working directory used for the worker process
``WORKER_LOG_PATH``    worker log file
``CLOUDFLARED_BIN``    cloudflared executable path
``WORKER_NONINTERACTIVE``  truthy value forces batch-notebook detection
"""
from __future__ import annotations

import logging
import os
import platform
import shutil
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

logger = logging.getLogger("annotation_engine.worker_launcher")

CLOUDFLARED_RELEASE_URL = (
    "https://github.com/cloudflare/cloudflared/releases/latest/download/{asset}"
)
DEFAULT_PORT = 8000

_COLAB_ENV_PREFIX = "COLAB_"
_KAGGLE_ENV_PREFIX = "KAGGLE_"
# Definite Kaggle kernel markers. Kaggle's GPU images are derived from Colab
# images and set COLAB_* variables too (COLAB_RELEASE_TAG, COLAB_JUPYTER_IP,
# ...), so these kernel markers must be checked before any COLAB_* heuristic.
_KAGGLE_KERNEL_KEYS = (
    "KAGGLE_KERNEL_RUN_TYPE",
    "KAGGLE_URL_BASE",
    "KAGGLE_KERNEL_ID",
)
_BATCH_RUN_TYPES = {"batch", "commit", "save & run all", "save and run all"}


def detect_environment(
    env: Optional[Mapping[str, str]] = None,
    exists=Path.exists,
) -> str:
    """Return ``"colab"``, ``"kaggle"`` or ``"generic"``.

    Definite Kaggle kernel markers win over the Colab-derived environment
    variables present in Kaggle GPU images. Otherwise explicit markers win
    over the presence of the platform's well-known root directories. Kaggle
    has both ``/kaggle`` and ``/content`` directories, so ``/kaggle`` wins
    when falling back to directories.
    """
    source = os.environ if env is None else env

    if any(key in source for key in _KAGGLE_KERNEL_KEYS):
        return "kaggle"

    if "google.colab" in sys.modules:
        return "colab"
    if any(key.startswith(_COLAB_ENV_PREFIX) for key in source):
        return "colab"

    if _path_exists(exists, "/kaggle/working") or _path_exists(exists, "/kaggle"):
        return "kaggle"
    if _path_exists(exists, "/content"):
        return "colab"

    return "generic"


def runtime_paths(
    env: Optional[Mapping[str, str]] = None,
    cwd: Optional[os.PathLike | str] = None,
    env_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Build the worker's runtime configuration for the current environment."""
    source = dict(os.environ if env is None else env)
    name = env_name or detect_environment(source)

    if name == "colab":
        work_dir = Path("/content")
    elif name == "kaggle":
        work_dir = Path("/kaggle/working")
    else:
        name = "generic"
        work_dir = Path.cwd() if cwd is None else Path(cwd)

    work_dir = _env_path(source, "WORKER_WORK_DIR", work_dir)
    models_dir = _env_path(
        source, "WORKER_MODELS_DIR", work_dir / "annotation_engine_models"
    )
    log_path = _env_path(source, "WORKER_LOG_PATH", work_dir / "worker_server.log")
    cloudflared_bin = _env_path(
        source, "CLOUDFLARED_BIN", work_dir / "bin" / "cloudflared"
    )

    return {
        "environment": name,
        "work_dir": work_dir,
        "models_dir": models_dir,
        "log_path": log_path,
        "cloudflared_bin": cloudflared_bin,
        "port": _env_port(source),
        "device": source.get("WORKER_DEVICE") or "cuda:0",
    }


def cloudflared_asset(machine: Optional[str] = None) -> str:
    """Map a CPU architecture to the matching cloudflared release asset."""
    arch = (machine or platform.machine() or "").strip().lower()
    if arch in {"x86_64", "amd64", "x64"}:
        return "cloudflared-linux-amd64"
    if arch in {"aarch64", "arm64", "armv8", "armv8l"}:
        return "cloudflared-linux-arm64"
    raise ValueError(f"Unsupported CPU architecture for cloudflared: {machine!r}")


def download_cloudflared(
    destination: os.PathLike | str,
    machine: Optional[str] = None,
) -> Path:
    """Download cloudflared for this architecture and mark it executable."""
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    url = CLOUDFLARED_RELEASE_URL.format(asset=cloudflared_asset(machine))

    logger.info("Downloading cloudflared from %s", url)
    with urllib.request.urlopen(url, timeout=120) as response:
        with open(target, "wb") as handle:
            shutil.copyfileobj(response, handle)
    os.chmod(target, 0o755)
    return target


def build_uvicorn_command(
    port: int,
    work_dir: os.PathLike | str,
    module: Optional[str] = None,
) -> list[str]:
    """Return the argv that starts the worker with ``cwd=work_dir``.

    Notebooks normally write ``worker_server.py`` directly into the working
    directory, but a repository checkout exposes it as the ``colab_worker``
    package, so the module path adapts to what actually exists.
    """
    if module is None:
        root = Path(work_dir)
        if (root / "colab_worker" / "worker_server.py").is_file():
            module = "colab_worker.worker_server:app"
        else:
            module = "worker_server:app"
    return [
        sys.executable,
        "-m",
        "uvicorn",
        module,
        "--host",
        "127.0.0.1",
        "--port",
        str(int(port)),
    ]


def build_cloudflared_command(
    binary: os.PathLike | str,
    port: int,
) -> list[str]:
    """Return the argv for a Cloudflare Quick Tunnel to the local worker."""
    return [
        str(binary),
        "tunnel",
        "--url",
        f"http://127.0.0.1:{int(port)}",
        "--no-autoupdate",
    ]


def is_batch_notebook(env: Optional[Mapping[str, str]] = None) -> bool:
    """True when the notebook is running non-interactively.

    Kaggle's *Save & Run All* (commit) mode cannot host this worker because it
    runs forever; the launcher uses this flag to warn and refuse instead.
    """
    source = os.environ if env is None else env
    if _truthy(source.get("WORKER_NONINTERACTIVE")):
        return True
    run_type = str(source.get("KAGGLE_KERNEL_RUN_TYPE", "")).strip().lower()
    if not run_type or run_type == "interactive":
        return False
    return run_type in _BATCH_RUN_TYPES or "batch" in run_type or "commit" in run_type


def describe_device(torch_module: Any, device: str) -> str:
    """Human-readable GPU summary, e.g. ``"Tesla T4 x2 (using cuda:0)"``."""
    try:
        count = int(torch_module.cuda.device_count())
    except Exception:
        count = 0
    if count <= 0:
        return f"CPU (using {device})"
    try:
        name = torch_module.cuda.get_device_name(0)
    except Exception:
        name = "CUDA GPU"
    suffix = f" x{count}" if count > 1 else ""
    return f"{name}{suffix} (using {device})"


def select_device(
    torch_module: Any = None,
    requested: Optional[str] = None,
) -> str:
    """Pick the torch device, honouring an explicit request first."""
    if requested:
        return requested

    module = torch_module if torch_module is not None else _import_torch()
    if module is None:
        return "cpu"
    try:
        available = bool(module.cuda.is_available())
    except Exception:
        available = False
    if not available:
        return "cpu"

    device = "cuda:0"
    logger.info("Detected %s", describe_device(module, device))
    return device


def _import_torch() -> Any:
    try:
        import torch  # noqa: WPS433 - deliberately lazy, torch is optional
    except Exception:
        return None
    return torch


def _path_exists(exists, path: str) -> bool:
    try:
        return bool(exists(Path(path)))
    except Exception:
        return False


def _env_path(
    env: Mapping[str, str],
    key: str,
    default: Path,
) -> Path:
    value = env.get(key)
    return Path(value).expanduser() if value else default


def _env_port(env: Mapping[str, str]) -> int:
    raw = (env.get("WORKER_PORT") or "").strip()
    if not raw:
        return DEFAULT_PORT
    try:
        port = int(raw)
    except ValueError as exc:
        raise ValueError(f"WORKER_PORT must be an integer, got {raw!r}") from exc
    if not 1 <= port <= 65535:
        raise ValueError(f"WORKER_PORT out of range: {port}")
    return port


def _truthy(value: Optional[str]) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}
