"""
AnnotationEngine Desktop - Model Manager

Resolves and fetches the model weights the auto-annotation services need.

Weights live in ``MODELS_DIR`` (``config.py``), which is the platform's app data
directory, so they survive reinstalls and are shared by every project.
"""
import os
from pathlib import Path
from typing import Callable, List, Optional

import requests

from annotation_engine.config import MODELS_DIR

# MobileSAM checkpoint published as an Ultralytics asset. Ultralytics ships a
# ``mobile_sam.pt`` builder, so no extra package is needed to run it.
MOBILE_SAM_FILENAME = "mobile_sam.pt"
MOBILE_SAM_URL = (
    "https://github.com/ultralytics/assets/releases/download/v8.4.0/"
    + MOBILE_SAM_FILENAME
)
# Size of the published asset, used to reject truncated downloads.
MOBILE_SAM_SIZE = 40_728_226

# ".pt" files that live in MODELS_DIR but are not YOLO checkpoints. MobileSAM
# shares the folder, so the YOLO model picker must not offer it.
NON_YOLO_CHECKPOINTS = {MOBILE_SAM_FILENAME.lower()}

ProgressCallback = Optional[Callable[[int, str], None]]


class ModelDownloadError(RuntimeError):
    """Raised when a model file is missing and cannot be fetched."""


def mobile_sam_path() -> Path:
    """Return the on-disk location of the MobileSAM checkpoint."""
    return Path(MODELS_DIR) / MOBILE_SAM_FILENAME


def _is_complete(path: Path, expected_size: int) -> bool:
    """Whether ``path`` holds a complete download of the expected size."""
    try:
        return path.is_file() and path.stat().st_size == expected_size
    except OSError:
        return False


def _report(progress_callback: ProgressCallback, percent: int, message: str):
    if progress_callback is not None:
        progress_callback(percent, message)


def download_mobile_sam(
    *, force: bool = False, progress_callback: ProgressCallback = None
) -> Path:
    """Download the MobileSAM checkpoint into ``MODELS_DIR``.

    The bytes go to a ``.part`` sibling first and are moved into place only
    once the size checks out, so an interrupted download can never leave a
    half-written checkpoint that later fails deep inside the model loader.
    """
    target = mobile_sam_path()
    if not force and _is_complete(target, MOBILE_SAM_SIZE):
        _report(progress_callback, 100, f"MobileSAM already present: {target}")
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")

    _report(progress_callback, 0, f"Downloading MobileSAM to {target}")
    try:
        with requests.get(MOBILE_SAM_URL, stream=True, timeout=60) as response:
            response.raise_for_status()
            total = int(response.headers.get("content-length") or MOBILE_SAM_SIZE)
            written = 0
            with open(partial, "wb") as handle:
                for chunk in response.iter_content(chunk_size=1024 * 256):
                    if not chunk:
                        continue
                    handle.write(chunk)
                    written += len(chunk)
                    percent = int((written / max(total, 1)) * 100)
                    _report(
                        progress_callback,
                        min(percent, 99),
                        f"Downloading MobileSAM {written // 1024} KB",
                    )
    except InterruptedError:
        # Cancellation must not be reported as a failed download.
        partial.unlink(missing_ok=True)
        raise
    except Exception as exc:
        partial.unlink(missing_ok=True)
        raise ModelDownloadError(
            f"Could not download MobileSAM from {MOBILE_SAM_URL}: {exc}"
        ) from exc

    if partial.stat().st_size != MOBILE_SAM_SIZE:
        size = partial.stat().st_size
        partial.unlink(missing_ok=True)
        raise ModelDownloadError(
            f"MobileSAM download was incomplete ({size} of {MOBILE_SAM_SIZE} bytes)."
        )

    os.replace(partial, target)
    _report(progress_callback, 100, f"MobileSAM ready: {target}")
    return target


def ensure_mobile_sam(progress_callback: ProgressCallback = None) -> Path:
    """Return the MobileSAM checkpoint, downloading it when absent."""
    target = mobile_sam_path()
    if _is_complete(target, MOBILE_SAM_SIZE):
        return target
    return download_mobile_sam(progress_callback=progress_callback)


def mobile_sam_status() -> dict:
    """Describe the local MobileSAM state without touching the network."""
    target = mobile_sam_path()
    present = _is_complete(target, MOBILE_SAM_SIZE)
    return {
        "path": target,
        "present": present,
        "size": target.stat().st_size if target.is_file() else 0,
        "expected_size": MOBILE_SAM_SIZE,
    }


# YOLO weight presets offered for download. The files themselves can also be
# placed into MODELS_DIR manually (``list_yolo_models`` scans the directory).
YOLO_PRESET_URLS = {
    "yolo11n.pt": (
        "https://github.com/ultralytics/assets/releases/download/v8.3.0/"
        "yolo11n.pt"
    ),
    "yolo11n-seg.pt": (
        "https://github.com/ultralytics/assets/releases/download/v8.3.0/"
        "yolo11n-seg.pt"
    ),
    "yolo11n-pose.pt": (
        "https://github.com/ultralytics/assets/releases/download/v8.3.0/"
        "yolo11n-pose.pt"
    ),
    "yolo11n-obb.pt": (
        "https://github.com/ultralytics/assets/releases/download/v8.3.0/"
        "yolo11n-obb.pt"
    ),
    "yolo11n-cls.pt": (
        "https://github.com/ultralytics/assets/releases/download/v8.3.0/"
        "yolo11n-cls.pt"
    ),
    "yolo11s.pt": (
        "https://github.com/ultralytics/assets/releases/download/v8.3.0/"
        "yolo11s.pt"
    ),
    # YOLO-E open-vocabulary segmentation. The n/s scales cover the speed /
    # accuracy trade-off; larger scales can still be dropped into MODELS_DIR.
    "yoloe-26n-seg.pt": (
        "https://github.com/ultralytics/assets/releases/download/v8.4.0/"
        "yoloe-26n-seg.pt"
    ),
    "yoloe-26s-seg.pt": (
        "https://github.com/ultralytics/assets/releases/download/v8.4.0/"
        "yoloe-26s-seg.pt"
    ),
}

# Published sizes, used to reject truncated downloads (bytes).
YOLO_PRESET_SIZES = {
    "yoloe-26n-seg.pt": 11_710_443,
    "yoloe-26s-seg.pt": 31_072_171,
}

# Text encoders YOLO-E loads on the first ``set_classes()`` call. The variant
# string comes from the checkpoint's ``text_model`` attribute. Both files are
# published as Ultralytics assets and are cached in MODELS_DIR alongside the
# checkpoints instead of the process working directory.
YOLOE_TEXT_ENCODERS = {
    "mobileclip2:b": ("mobileclip2_b.ts", 253_794_476),
    "mobileclip:blt": ("mobileclip_blt.ts", 599_764_649),
}
DEFAULT_YOLOE_TEXT_VARIANT = "mobileclip2:b"
_YOLOE_ASSET_RELEASE = "v8.4.0"


def list_yolo_models(*, prefix: Optional[str] = None) -> List[str]:
    """Return the full paths of ``*.pt`` YOLO checkpoints in MODELS_DIR.

    YOLO-E checkpoints are excluded by default: they need the ``YOLOE`` loader
    and would fail in the plain YOLO tab. Pass ``prefix="yoloe"`` to list them.
    Other ``.pt`` assets in the same folder (MobileSAM) are never YOLO models
    and are filtered out as well.
    """
    models_dir = Path(MODELS_DIR)
    if not models_dir.is_dir():
        return []
    names = [
        p for p in models_dir.glob("*.pt")
        if p.is_file() and p.name.lower() not in NON_YOLO_CHECKPOINTS
    ]
    if prefix is None:
        names = [p for p in names if not p.name.lower().startswith("yoloe")]
    else:
        names = [p for p in names if p.name.lower().startswith(prefix.lower())]
    return sorted(str(p) for p in names)


def list_yoloe_models() -> List[str]:
    """Return the YOLO-E checkpoints present in MODELS_DIR."""
    return list_yolo_models(prefix="yoloe")


def yolo_model_path(name: str) -> Path:
    """Return the on-disk location of a YOLO checkpoint by filename."""
    return Path(MODELS_DIR) / Path(name).name


def yoloe_model_status(name: str) -> dict:
    """Describe a YOLO-E checkpoint without touching the network.

    ``name`` may be a filename (resolved under MODELS_DIR) or an absolute path
    chosen with the dialog's Browse button.
    """
    target = Path(name)
    if not target.is_absolute():
        target = yolo_model_path(str(target))
    expected = YOLO_PRESET_SIZES.get(target.name)
    present = target.is_file()
    if present and expected is not None:
        present = target.stat().st_size == expected
    return {
        "path": target,
        "present": present,
        "size": target.stat().st_size if target.is_file() else 0,
        "expected_size": expected,
    }


def yoloe_text_variant(model_name: str) -> str:
    """Infer which text encoder a checkpoint needs from its filename.

    YOLO-E 26 checkpoints use the smaller MobileCLIP2 encoder; the earlier
    YOLO-11/v8 releases use MobileCLIP-BLT. A browsed custom checkpoint falls
    back to the 26-era encoder, which is also the only one offered as a preset.
    """
    stem = Path(str(model_name)).name.lower()
    if "yoloe-26" in stem or "yoloe_26" in stem:
        return "mobileclip2:b"
    if stem.startswith(("yoloe-11", "yoloe_11", "yoloe-v8", "yoloe_v8")):
        return "mobileclip:blt"
    return DEFAULT_YOLOE_TEXT_VARIANT


def yoloe_text_encoder_path(variant: str = DEFAULT_YOLOE_TEXT_VARIANT) -> Path:
    """Return the on-disk location of a YOLO-E text encoder."""
    filename, _size = YOLOE_TEXT_ENCODERS.get(
        variant, YOLOE_TEXT_ENCODERS[DEFAULT_YOLOE_TEXT_VARIANT]
    )
    return Path(MODELS_DIR) / filename


def yoloe_text_encoder_status(
    variant: str = DEFAULT_YOLOE_TEXT_VARIANT,
) -> dict:
    """Describe the local state of a YOLO-E text encoder."""
    filename, expected = YOLOE_TEXT_ENCODERS.get(
        variant, YOLOE_TEXT_ENCODERS[DEFAULT_YOLOE_TEXT_VARIANT]
    )
    target = Path(MODELS_DIR) / filename
    present = _is_complete(target, expected)
    return {
        "path": target,
        "present": present,
        "size": target.stat().st_size if target.is_file() else 0,
        "expected_size": expected,
        "variant": variant,
    }


def configure_ultralytics_weights_dir() -> None:
    """Point Ultralytics' asset cache at MODELS_DIR.

    Without this, the YOLO-E text encoder and any auto-downloaded checkpoint
    would land in the process working directory (the repository root, when the
    app is launched from source).
    """
    try:
        from ultralytics.utils import SETTINGS

        # ``weights_dir`` is validated as a string by SettingsManager; a Path
        # raises TypeError and would be swallowed here.
        SETTINGS["weights_dir"] = str(MODELS_DIR)
    except Exception:
        # Ultralytics missing or its settings API changed; the explicit
        # download helpers below still place files in MODELS_DIR.
        pass


def download_yolo_model(
    name: str, *, progress_callback: ProgressCallback = None
) -> Path:
    """Download a preset YOLO checkpoint into MODELS_DIR.

    The bytes go to a ``.part`` sibling first and are moved into place only once
    the transfer matches the server's ``content-length``, so an interrupted
    download can never leave a half-written checkpoint behind.
    """
    url = YOLO_PRESET_URLS.get(Path(name).name)
    if url is None:
        raise ModelDownloadError(
            f"No download URL for YOLO model {name!r}; place the .pt file in "
            f"{MODELS_DIR} manually."
        )

    target = yolo_model_path(name)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")

    _report(progress_callback, 0, f"Downloading YOLO model to {target}")
    try:
        with requests.get(url, stream=True, timeout=60) as response:
            response.raise_for_status()
            total = int(response.headers.get("content-length") or 0)
            written = 0
            with open(partial, "wb") as handle:
                for chunk in response.iter_content(chunk_size=1024 * 256):
                    if not chunk:
                        continue
                    handle.write(chunk)
                    written += len(chunk)
                    if total:
                        percent = int((written / total) * 100)
                        _report(
                            progress_callback,
                            min(percent, 99),
                            f"Downloading {name} {written // 1024} KB",
                        )
    except InterruptedError:
        # Cancellation must not be reported as a failed download.
        partial.unlink(missing_ok=True)
        raise
    except Exception as exc:
        partial.unlink(missing_ok=True)
        raise ModelDownloadError(
            f"Could not download YOLO model from {url}: {exc}"
        ) from exc

    if total and written != total:
        partial.unlink(missing_ok=True)
        raise ModelDownloadError(
            f"YOLO download was incomplete ({written} of {total} bytes)."
        )
    expected = YOLO_PRESET_SIZES.get(Path(name).name)
    if expected is not None and partial.stat().st_size != expected:
        size = partial.stat().st_size
        partial.unlink(missing_ok=True)
        raise ModelDownloadError(
            f"YOLO download was incomplete ({size} of {expected} bytes)."
        )

    os.replace(partial, target)
    _report(progress_callback, 100, f"YOLO model ready: {target}")
    return target


def download_yoloe_text_encoder(
    variant: str = DEFAULT_YOLOE_TEXT_VARIANT,
    *, progress_callback: ProgressCallback = None,
) -> Path:
    """Download a YOLO-E text encoder into MODELS_DIR."""
    filename, expected = YOLOE_TEXT_ENCODERS.get(
        variant, YOLOE_TEXT_ENCODERS[DEFAULT_YOLOE_TEXT_VARIANT]
    )
    target = Path(MODELS_DIR) / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    url = (
        "https://github.com/ultralytics/assets/releases/download/"
        f"{_YOLOE_ASSET_RELEASE}/{filename}"
    )

    _report(progress_callback, 0, f"Downloading YOLO-E text encoder ({filename})")
    try:
        with requests.get(url, stream=True, timeout=60) as response:
            response.raise_for_status()
            total = int(response.headers.get("content-length") or expected)
            written = 0
            with open(partial, "wb") as handle:
                for chunk in response.iter_content(chunk_size=1024 * 512):
                    if not chunk:
                        continue
                    handle.write(chunk)
                    written += len(chunk)
                    percent = int((written / max(total, 1)) * 100)
                    _report(
                        progress_callback,
                        min(percent, 99),
                        f"Downloading text encoder {written // (1024 * 1024)} MB",
                    )
    except InterruptedError:
        partial.unlink(missing_ok=True)
        raise
    except Exception as exc:
        partial.unlink(missing_ok=True)
        raise ModelDownloadError(
            f"Could not download the YOLO-E text encoder from {url}: {exc}"
        ) from exc

    if partial.stat().st_size != expected:
        size = partial.stat().st_size
        partial.unlink(missing_ok=True)
        raise ModelDownloadError(
            f"YOLO-E text encoder download was incomplete "
            f"({size} of {expected} bytes)."
        )

    os.replace(partial, target)
    _report(progress_callback, 100, f"YOLO-E text encoder ready: {target}")
    return target


def ensure_yoloe_text_encoder(
    variant: str = DEFAULT_YOLOE_TEXT_VARIANT,
    *, progress_callback: ProgressCallback = None,
) -> Path:
    """Return the text encoder, downloading it when absent."""
    status = yoloe_text_encoder_status(variant)
    if status["present"]:
        return status["path"]
    return download_yoloe_text_encoder(
        variant, progress_callback=progress_callback
    )
