"""
AnnotationEngine Desktop - Device Selection

One place that decides where inference runs, shared by every auto-annotation
service. Torch is imported lazily so importing this module (and therefore the
services package) stays cheap at application startup.
"""
import logging
import os
from dataclasses import dataclass
from typing import List, Optional

logger = logging.getLogger(__name__)

# Preference ids stored in settings and sent by the dialog.
DEVICE_AUTO = "auto"
DEVICE_CPU = "cpu"
# Explicit opt-in to a remote GPU worker (Colab / API). Never resolved to a
# local torch device and never selected by ``auto``: sending images off the
# machine must always be a deliberate choice.
DEVICE_REMOTE = "remote"


@dataclass(frozen=True)
class DeviceOption:
    """A selectable inference device."""

    id: str
    label: str
    is_accelerator: bool


def _torch():
    """Import torch on demand; it costs seconds to load."""
    set_cpu_thread_env()
    import torch

    _apply_torch_thread_safeguard(torch)
    return torch


def _cuda_available() -> bool:
    try:
        torch = _torch()
        return bool(torch.cuda.is_available() and torch.cuda.device_count() > 0)
    except Exception:  # torch missing or a broken CUDA install
        return False


def _mps_available() -> bool:
    try:
        torch = _torch()
        backend = getattr(torch.backends, "mps", None)
        return bool(backend is not None and backend.is_available())
    except Exception:
        return False


def _cuda_name(index: int) -> str:
    try:
        return _torch().cuda.get_device_name(index)
    except Exception:
        return f"CUDA device {index}"


def _cuda_memory_gb(index: int) -> Optional[float]:
    try:
        props = _torch().cuda.get_device_properties(index)
        return props.total_memory / (1024 ** 3)
    except Exception:
        return None


def cuda_memory_gb(index: int = 0) -> Optional[float]:
    """Total VRAM of a CUDA device in GB, or ``None`` when unavailable."""
    return _cuda_memory_gb(index)


# CPU thread safeguard. Local CPU inference is capped in tiers so a laptop
# stays responsive and does not run every core hot: small machines get the
# conservative 1-2 thread range, larger machines get half their cores up to
# a hard ceiling of 8.
CPU_SAFE_THREAD_CAP = 2
CPU_MULTICORE_THREAD_CAP = 8
CPU_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def _available_cpus() -> int:
    """Logical CPUs actually available to this process.

    On Linux ``os.cpu_count()`` ignores cgroup limits and CPU affinity, so a
    container or ``taskset``-restricted process can overcount. Prefer the
    affinity mask when the platform exposes one.
    """
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def cpu_thread_limit() -> int:
    """Return the static CPU inference thread cap for this machine.

    <= 4 cores: leave at least one core free, capped at 2 threads.
    > 4 cores: half the available cores, capped at 8 threads.
    """
    cores = _available_cpus()
    if cores <= 4:
        return max(1, min(cores - 1, CPU_SAFE_THREAD_CAP))
    return min(cores // 2, CPU_MULTICORE_THREAD_CAP)


_torch_threads_configured = False


def set_cpu_thread_env() -> int:
    """Set thread-count environment variables before OpenMP/torch initialize."""
    limit = cpu_thread_limit()
    for name in CPU_THREAD_ENV_VARS:
        os.environ.setdefault(name, str(limit))
    return limit


def _apply_torch_thread_safeguard(torch_module) -> int:
    """Cap torch threads once per process and keep inter-op at one."""
    global _torch_threads_configured
    limit = cpu_thread_limit()
    if not _torch_threads_configured:
        _torch_threads_configured = True
        try:
            torch_module.set_num_threads(limit)
        except Exception:
            logger.debug("Could not cap torch intra-op threads", exc_info=True)
        try:
            torch_module.set_num_interop_threads(1)
        except Exception:
            pass
        try:
            import cv2

            cv2.setNumThreads(1)
        except Exception:
            pass
    return limit


def apply_cpu_thread_safeguard() -> int:
    """Apply the CPU thread cap to env vars, OpenCV and torch."""
    global _torch_threads_configured
    limit = set_cpu_thread_env()
    try:
        import torch
    except Exception:
        return limit
    try:
        torch.set_num_threads(limit)
    except Exception:
        logger.debug("Could not cap torch intra-op threads", exc_info=True)
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass
    try:
        import cv2

        cv2.setNumThreads(1)
    except Exception:
        pass
    _torch_threads_configured = True
    return limit


# System RAM usage (percent) above which a batch worker reclaims Python garbage.
RAM_PRESSURE_THRESHOLD = 85.0


def memory_pressure_percent() -> Optional[float]:
    """Current system RAM usage as a percentage, or ``None`` when unreadable."""
    try:
        import psutil

        return float(psutil.virtual_memory().percent)
    except Exception:
        return None


def maybe_collect_memory(threshold: float = RAM_PRESSURE_THRESHOLD) -> bool:
    """Run ``gc.collect()`` when system RAM use is over ``threshold`` percent.

    Long batch jobs call this between images so a low-RAM machine can reclaim
    garbage released by the previous image before the next one allocates.
    Returns whether a collection ran; a missing psutil is a silent no-op.
    """
    percent = memory_pressure_percent()
    if percent is None or percent <= threshold:
        return False
    import gc

    gc.collect()
    logger.info("System RAM at %.0f%%; reclaimed Python objects", percent)
    return True


def is_remote_device(preference: str) -> bool:
    """Whether ``preference`` selects the remote GPU worker.

    Checked before :func:`resolve_device` because remote has no local torch
    device string: resolving it locally would silently fall back to CPU.
    """
    return (preference or "").strip().lower() == DEVICE_REMOTE


def auto_device_id() -> str:
    """Return the id ``auto`` resolves to on this machine."""
    if _cuda_available():
        return "cuda:0"
    if _mps_available():
        return "mps"
    return DEVICE_CPU


# Built once per session. Enumerating devices imports torch (about 1.2s), and
# the auto-annotate dialog needs the list the moment it opens.
_device_cache: Optional[List["DeviceOption"]] = None


def list_devices(*, refresh: bool = False) -> List[DeviceOption]:
    """List the devices a user can pick from, best first.

    ``auto`` is always first and reports what it would choose, so the default
    entry is informative rather than opaque.

    The result is cached after the first call; pass ``refresh`` to rebuild it
    (for example after a driver change).
    """
    global _device_cache
    if _device_cache is not None and not refresh:
        return list(_device_cache)
    _device_cache = _build_device_list()
    return list(_device_cache)


def prewarm_devices() -> List[DeviceOption]:
    """Populate the device cache ahead of time.

    Call this off the UI thread once a project is open so opening the
    auto-annotate dialog does not pay the torch import.
    """
    return list_devices(refresh=True)


def devices_ready() -> bool:
    """Whether the device list is already cached."""
    return _device_cache is not None


def _build_device_list() -> List[DeviceOption]:
    """Enumerate available devices; imports torch as a side effect."""
    options: List[DeviceOption] = []

    if _cuda_available():
        options.append(
            DeviceOption(
                id=DEVICE_AUTO,
                label=f"Auto ({_cuda_name(0)})",
                is_accelerator=True,
            )
        )
        for index in range(_torch().cuda.device_count()):
            options.append(
                DeviceOption(
                    id=f"cuda:{index}",
                    label=f"GPU {index}: {_cuda_name(index)}",
                    is_accelerator=True,
                )
            )
    elif _mps_available():
        options.append(
            DeviceOption(id=DEVICE_AUTO, label="Auto (Apple GPU)", is_accelerator=True)
        )
    else:
        options.append(
            DeviceOption(id=DEVICE_AUTO, label="Auto (CPU only)", is_accelerator=False)
        )

    if _mps_available() and not _cuda_available():
        options.append(
            DeviceOption(id="mps", label="Apple GPU (MPS)", is_accelerator=True)
        )

    # Offered on every machine: a GPU-less laptop is exactly the case remote
    # inference exists for. Selecting it never touches local hardware.
    options.append(
        DeviceOption(
            id=DEVICE_REMOTE,
            label="Remote GPU (Colab / API)",
            is_accelerator=True,
        )
    )
    options.append(DeviceOption(id=DEVICE_CPU, label="CPU", is_accelerator=False))
    return options


def resolve_device(preference: str = DEVICE_AUTO) -> str:
    """Resolve a preference id to a concrete device string.

    Unknown or unavailable choices fall back to CPU with a warning instead of
    raising, so a stale saved setting or a broken driver cannot stop a run.
    """
    preference = (preference or DEVICE_AUTO).strip().lower()

    if preference == DEVICE_REMOTE:
        # Not a torch/mps device: returned as-is so callers can hand it to the
        # remote adapters instead of a local service.
        return DEVICE_REMOTE

    if preference == DEVICE_CPU:
        # A CPU run must have the process thread cap applied even when the
        # user/job resolves straight to CPU without touching CUDA first.
        try:
            _torch()
        except Exception:
            pass
        return DEVICE_CPU

    if preference == DEVICE_AUTO:
        return auto_device_id()

    if preference.startswith("cuda"):
        if not _cuda_available():
            logger.warning(
                "CUDA device %r requested but CUDA is unavailable; using CPU",
                preference,
            )
            return DEVICE_CPU
        try:
            index = int(preference.split(":", 1)[1])
        except (IndexError, ValueError):
            index = 0
        if index >= _torch().cuda.device_count():
            logger.warning(
                "CUDA device %r requested but only %d present; using CPU",
                preference,
                _torch().cuda.device_count(),
            )
            return DEVICE_CPU
        return f"cuda:{index}"

    if preference == "mps":
        if _mps_available():
            return "mps"
        logger.warning("MPS requested but unavailable; using CPU")
        return DEVICE_CPU

    logger.warning("Unknown device preference %r; using auto", preference)
    return auto_device_id()


def torch_device(preference: str = DEVICE_AUTO):
    """Resolve a preference to a ``torch.device``.

    ``remote`` has no local torch device; passing it here is a programming
    error and raises rather than silently running locally.
    """
    if is_remote_device(preference):
        raise ValueError("Remote inference has no local torch device")
    return _torch().device(resolve_device(preference))


def ultralytics_device(preference: str = DEVICE_AUTO):
    """Convert a preference into what Ultralytics expects.

    Ultralytics wants a bare index for CUDA (``0``) and a name otherwise
    (``"cpu"``, ``"mps"``). ``remote`` is not a local Ultralytics device and
    raises so a remote run cannot accidentally load a local model.
    """
    if is_remote_device(preference):
        raise ValueError("Remote inference has no local Ultralytics device")
    resolved = resolve_device(preference)
    if resolved.startswith("cuda:"):
        try:
            return int(resolved.split(":", 1)[1])
        except ValueError:
            return 0
    return resolved


def describe_device(preference: str = DEVICE_AUTO) -> str:
    """Human-readable summary for status messages and tooltips."""
    if is_remote_device(preference):
        return "Remote GPU (Colab / API)"
    resolved = resolve_device(preference)
    if resolved.startswith("cuda:"):
        try:
            index = int(resolved.split(":", 1)[1])
            name = _cuda_name(index)
            memory = _cuda_memory_gb(index)
            if memory:
                return f"{name} ({memory:.1f} GB, CUDA)"
            return f"{name} (CUDA)"
        except Exception:
            return "CUDA GPU"
    if resolved == "mps":
        return "Apple GPU (MPS)"
    return "CPU"


def is_accelerator(preference: str = DEVICE_AUTO) -> bool:
    """Whether the resolved device is a GPU (local or remote)."""
    if is_remote_device(preference):
        return True
    return resolve_device(preference) != DEVICE_CPU
