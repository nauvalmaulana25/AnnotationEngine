"""
AnnotationEngine Desktop - Device Selection

One place that decides where inference runs, shared by every auto-annotation
service. Torch is imported lazily so importing this module (and therefore the
services package) stays cheap at application startup.
"""
import logging
import os
import sys
import time
from contextlib import contextmanager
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
    import torch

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


@dataclass(frozen=True)
class HardwareProfile:
    """What the machine looks like for auto-annotation sizing decisions."""

    has_cuda: bool
    has_mps: bool
    vram_gb: Optional[float]
    ram_gb: float
    cpu_count: int


# Thresholds that decide the low-spec preset. Kept as constants so they are
# cheap to tune without touching the detection logic.
LOW_SPEC_MIN_VRAM_GB = 4.0
LOW_SPEC_MIN_RAM_GB = 8.0
# Worker-side CPU thread cap in low-spec mode, leaving a core free for the UI.
LOW_SPEC_MAX_THREADS = 4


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


def low_spec_thread_count() -> int:
    """CPU thread cap used in low-spec mode, leaving a core for the UI."""
    cpu_count = _available_cpus()
    return max(1, min(cpu_count - 1, LOW_SPEC_MAX_THREADS))


# Adaptive CPU-thread governor for the GUI-idle case. While the user is
# interacting we keep the conservative low-spec cap so the UI stays responsive;
# once the GUI has been idle for a moment, inference may widen to all cores but
# one (the Qt event loop still needs a core). Both caps are derived from the
# actual core count: a 2-core laptop never gets 4 threads.
UI_ACTIVE_THREADS = LOW_SPEC_MAX_THREADS
GUI_IDLE_THRESHOLD_S = 1.5
# A regime switch must stay stable this long before we report it, so a single
# click during a batch cannot thrash the ONNX session's thread pool.
THREAD_SWITCH_SETTLE_S = 2.0

_gui_last_input: Optional[float] = None
_desired_threads: Optional[int] = None
_desired_since: float = 0.0
_reported_threads: int = low_spec_thread_count()


def ui_active_thread_count() -> int:
    """Thread cap while the user is interacting: the low-spec worker cap."""
    return low_spec_thread_count()


def ui_idle_thread_count() -> int:
    """Thread cap used when the GUI is idle: at most half the available CPUs.

    Kept conservative so sustained inference on a weak laptop doesn't run all
    cores hot. Never below the active cap, so 8-thread or smaller machines see
    no widening.
    """
    return max(ui_active_thread_count(), _available_cpus() // 2)


def set_gui_last_input(timestamp: Optional[float] = None) -> None:
    """Record when the user last interacted with the GUI.

    The UI layer feeds ``time.monotonic()`` timestamps here; keeping the
    policy free of Qt makes it cheap to unit test with fake clocks.
    """
    global _gui_last_input
    _gui_last_input = time.monotonic() if timestamp is None else float(timestamp)


def gui_last_input() -> Optional[float]:
    """Last deliberate GUI input timestamp, or ``None`` before any input."""
    return _gui_last_input


def _desired_gui_threads(now: float) -> int:
    if _gui_last_input is None:
        return ui_idle_thread_count()
    if now - _gui_last_input >= GUI_IDLE_THRESHOLD_S:
        return ui_idle_thread_count()
    return ui_active_thread_count()


def gui_idle_thread_count(now: Optional[float] = None) -> int:
    """Thread cap for the GUI's current activity state, with hysteresis.

    Returns ``UI_ACTIVE_THREADS`` while the user recently interacted and the
    idle (higher) cap after the GUI has been quiet for ``GUI_IDLE_THRESHOLD_S``.
    The reported value only changes after the desired regime has been stable
    for ``THREAD_SWITCH_SETTLE_S``, so an isolated click during a long batch
    does not rebuild the inference session.
    """
    global _desired_threads, _desired_since, _reported_threads
    now = time.monotonic() if now is None else float(now)
    desired = _desired_gui_threads(now)
    if desired != _desired_threads:
        _desired_threads = desired
        _desired_since = now
    if desired != _reported_threads and (
        now - _desired_since
    ) >= THREAD_SWITCH_SETTLE_S:
        _reported_threads = desired
    return _reported_threads


def reset_gui_governor() -> None:
    """Clear governor state (used by tests and fresh sessions)."""
    global _gui_last_input, _desired_threads, _desired_since, _reported_threads
    _gui_last_input = None
    _desired_threads = None
    _desired_since = 0.0
    _reported_threads = low_spec_thread_count()


@contextmanager
def inference_threads(low_spec: bool):
    """Cap torch threads while running and restore them afterwards.

    Inter-op threads are always pinned to one; high-level concerns such as the
    GUI keep other threads free. In low-spec mode the intra-op pool is capped
    too so a CPU-only forward pass cannot starve the UI.
    """
    import torch

    previous_interop = None
    previous_threads = None
    try:
        try:
            previous_interop = torch.get_num_interop_threads()
        except RuntimeError:
            previous_interop = None
        if low_spec:
            capped = low_spec_thread_count()
            try:
                previous_threads = torch.get_num_threads()
                torch.set_num_threads(capped)
            except RuntimeError:
                previous_threads = None
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        yield
    finally:
        if previous_interop is not None:
            try:
                torch.set_num_interop_threads(previous_interop)
            except RuntimeError:
                pass
        if previous_threads is not None:
            try:
                torch.set_num_threads(previous_threads)
            except RuntimeError:
                pass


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


def _system_ram_gb() -> float:
    """Total physical RAM in GB, or ``0.0`` when it cannot be read.

    Detecting RAM is intentionally dependency-free and best-effort: a value
    that cannot be read falls through to the other profile fields, and the
    low-spec decision still uses VRAM/accelerator presence.
    """
    try:
        if sys.platform.startswith('linux'):
            with open('/proc/meminfo', 'r', encoding='utf-8') as fh:
                for line in fh:
                    if line.startswith('MemTotal:'):
                        return int(line.split()[1]) / (1024 * 1024)
        elif sys.platform == 'darwin':
            page_size = os.sysconf('SC_PAGE_SIZE')
            pages = os.sysconf('SC_PHYS_PAGES')
            return (pages * page_size) / (1024 ** 3)
        elif sys.platform == 'win32':
            import ctypes

            class MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ('dwLength', ctypes.c_ulong),
                    ('dwMemoryLoad', ctypes.c_ulong),
                    ('ullTotalPhys', ctypes.c_ulonglong),
                    ('ullAvailPhys', ctypes.c_ulonglong),
                    ('ullTotalPageFile', ctypes.c_ulonglong),
                    ('ullAvailPageFile', ctypes.c_ulonglong),
                    ('ullTotalVirtual', ctypes.c_ulonglong),
                    ('ullAvailVirtual', ctypes.c_ulonglong),
                    ('ullAvailExtendedVirtual', ctypes.c_ulonglong),
                ]

            status = MemoryStatusEx()
            status.dwLength = ctypes.sizeof(MemoryStatusEx)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
            return status.ullTotalPhys / (1024 ** 3)
    except Exception:
        logger.warning("Could not read total system RAM", exc_info=True)
    return 0.0


def detect_hardware_profile() -> HardwareProfile:
    """Snapshot accelerator, VRAM, RAM and CPU counts.

    Called afresh when a decision matters (dialog open, job start) rather than
    cached, so a driver change or a copied setting cannot misclassify a
    machine.
    """
    has_cuda = _cuda_available()
    return HardwareProfile(
        has_cuda=has_cuda,
        has_mps=_mps_available(),
        vram_gb=_cuda_memory_gb(0) if has_cuda else None,
        ram_gb=_system_ram_gb(),
        cpu_count=os.cpu_count() or 1,
    )


def is_low_spec(profile: Optional[HardwareProfile] = None) -> bool:
    """Whether the machine should be restricted to the low-spec preset."""
    profile = profile or detect_hardware_profile()
    if not profile.has_cuda:
        return True
    if profile.vram_gb is None or profile.vram_gb < LOW_SPEC_MIN_VRAM_GB:
        return True
    if 0.0 < profile.ram_gb < LOW_SPEC_MIN_RAM_GB:
        return True
    return False


def performance_default() -> str:
    """The performance preset the hardware settles on: 'standard' / 'low_spec'."""
    return 'low_spec' if is_low_spec() else 'standard'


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
