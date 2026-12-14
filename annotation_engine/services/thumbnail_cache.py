"""On-disk cache of pre-scaled grid thumbnails.

The in-memory ``ImageGridModel.thumbnails`` LRU makes a session smooth, but it
is empty on every launch, so reopening a large project re-decodes and
re-scales every image. This module persists the *base* (unannotated) thumbnail
as a small PNG keyed by image id and a content fingerprint, so the grid can
paint straight from disk.

Overlays are deliberately **not** cached here: they depend on annotations, the
active theme and label visibility, all of which change during a session. Only
the base image is stable enough to persist.

A fingerprint is what keeps a cache entry honest:

* file-backed image -> ``mtime_ns`` + ``file_size`` (an edited file misses);
* database-backed image -> ``file_size`` (a re-import writes a new row id, and
  the blob is otherwise immutable).

The cache is disposable: deleting it only costs a re-decode.
"""
import logging
import os
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QSize
from PySide6.QtGui import QImage, QPixmap

import annotation_engine.config as config
from annotation_engine.core.image_store import is_db_image

logger = logging.getLogger(__name__)

# Byte-identity marker so a half-written cache file is never mistaken for a
# complete one.
_TMP_SUFFIX = ".part"

# Total budget for the whole cache. Entries beyond it are evicted oldest-first
# on a best-effort basis, so the folder cannot grow without bound.
DEFAULT_LIMIT_BYTES = 512 * 1024 * 1024
# Enforce the budget every N writes rather than on every save (a full walk per
# thumbnail would cost more than the decode it is saving).
_ENFORCE_EVERY = 64
_writes_since_enforce = 0


def cache_root() -> Path:
    """Return the thumbnail cache directory.

    Read from ``config`` on every call so tests (and any future relocation) can
    patch it without reimporting this module.
    """
    return Path(getattr(config, 'THUMBNAIL_CACHE_DIR'))


def _size_px(size) -> int:
    """Normalise a ``QSize`` or integer to the square thumbnail edge in px."""
    if isinstance(size, QSize):
        return int(size.width())
    return int(size)


def _fingerprint(image: dict, project: Optional[dict]) -> Optional[str]:
    """Return a short, stable fingerprint for the image's bytes.

    Returns ``None`` when the bytes cannot be located (a file image whose file
    is missing), which tells the caller there is nothing to cache yet.
    """
    if is_db_image(image):
        # No mtime for a blob; its size changes only on a re-import.
        return f"db{int(image.get('file_size') or 0)}"

    if not project:
        return None
    path = Path(project['base_path']) / image['relative_path']
    try:
        stat = os.stat(path)
    except OSError:
        return None
    return f"f{stat.st_mtime_ns}-{stat.st_size}"


def thumb_cache_path(image: dict, project: Optional[dict],
                     size) -> Optional[Path]:
    """Return the cache file for one image at one thumbnail size."""
    if not image:
        return None
    fingerprint = _fingerprint(image, project)
    if fingerprint is None:
        return None
    edge = _size_px(size)
    project_id = image.get('project_id') or 0
    return (
        cache_root()
        / str(project_id)
        / f"{image.get('id')}_{fingerprint}_{edge}x{edge}.png"
    )


def load_thumb_image(path: Optional[Path]) -> Optional[QImage]:
    """Load a cached thumbnail as a ``QImage`` (thread-safe).

    A corrupt or empty file is treated as a miss and removed so it does not
    poison every subsequent paint.
    """
    if path is None:
        return None
    try:
        if not path.exists() or path.stat().st_size == 0:
            return None
    except OSError:
        return None
    image = QImage(str(path))
    if image.isNull():
        _remove(path)
        return None
    return image


def load_thumb_pixmap(path: Optional[Path]) -> Optional[QPixmap]:
    """Load a cached thumbnail as a ``QPixmap`` (UI thread only)."""
    image = load_thumb_image(path)
    if image is None:
        return None
    return QPixmap.fromImage(image)


def save_thumb(path: Optional[Path], image) -> None:
    """Persist a scaled thumbnail, atomically.

    Accepts a ``QImage`` or ``QPixmap``; ``QImage`` is preferred because the
    decode worker already produces one.
    """
    global _writes_since_enforce

    if path is None:
        return
    if isinstance(image, QPixmap):
        image = image.toImage()
    if image is None or image.isNull():
        return

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + _TMP_SUFFIX)
        if not image.save(str(tmp), "PNG"):
            _remove(tmp)
            return
        os.replace(tmp, path)
    except OSError as exc:
        logger.debug("Could not cache thumbnail %s: %s", path.name, exc)
        _remove(path.with_name(path.name + _TMP_SUFFIX))
        return

    _writes_since_enforce += 1
    if _writes_since_enforce >= _ENFORCE_EVERY:
        _writes_since_enforce = 0
        enforce_limit()


def enforce_limit(limit_bytes: int = DEFAULT_LIMIT_BYTES,
                  root: Optional[Path] = None) -> int:
    """Evict the oldest thumbnails until the cache fits ``limit_bytes``.

    Returns the number of files removed. Best-effort: any filesystem error is
    swallowed so a cleanup failure never breaks a paint.
    """
    root = root or cache_root()
    if not root.is_dir():
        return 0
    entries = []
    total = 0
    try:
        for path in root.rglob("*.png"):
            try:
                stat = path.stat()
            except OSError:
                continue
            entries.append((stat.st_mtime_ns, stat.st_size, path))
            total += stat.st_size
    except OSError:
        return 0

    if total <= limit_bytes:
        return 0

    entries.sort(key=lambda item: item[0])
    removed = 0
    for _mtime, size, path in entries:
        if total <= limit_bytes:
            break
        if _remove(path):
            total -= size
            removed += 1
    return removed


def purge_thumbnails(project_id: Optional[int] = None,
                     image_id: Optional[int] = None) -> None:
    """Delete cached thumbnails for one image, one project, or everything."""
    root = cache_root()
    if not root.is_dir():
        return

    try:
        if image_id is not None:
            # Without a project id, search every project directory.
            directories = (
                [root / str(project_id)] if project_id is not None
                else [d for d in root.iterdir() if d.is_dir()]
            )
            for directory in directories:
                if not directory.is_dir():
                    continue
                for path in directory.glob(f"{image_id}_*"):
                    _remove(path)
            return

        if project_id is not None:
            _empty(root / str(project_id))
            return

        for directory in list(root.iterdir()):
            if directory.is_dir():
                _empty(directory)
    except OSError as exc:
        logger.debug("Thumbnail cache purge skipped: %s", exc)


def cache_size(project_id: Optional[int] = None) -> int:
    """Total bytes currently cached (used by tests and diagnostics)."""
    root = cache_root()
    if project_id is not None:
        root = root / str(project_id)
    if not root.is_dir():
        return 0
    return sum(
        path.stat().st_size
        for path in root.rglob('*')
        if path.is_file()
    )


def _remove(path: Path) -> bool:
    """Delete one file, ignoring a missing/already-deleted one."""
    try:
        path.unlink()
        return True
    except OSError:
        return False


def _empty(directory: Path) -> None:
    """Delete every file in a directory, then the directory itself."""
    try:
        if not directory.is_dir():
            return
        for path in directory.iterdir():
            if path.is_file():
                _remove(path)
        directory.rmdir()
    except OSError:
        pass
