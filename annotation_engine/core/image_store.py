"""Resolve where an image's bytes live.

Projects can store images two ways, decided per image by ``images.storage``:

* ``'file'`` - the historical layout, bytes at ``<base_path>/<relative_path>``;
* ``'db'``   - bytes in the ``image_blobs`` table, with nothing in the project
  folder (this is what "backup off" means).

Every caller that needs a *path* (canvas, model runners, exports) goes through
:func:`resolve_image_path`, which materialises a database image into a scratch
cache under the app data directory. That cache is disposable: deleting it only
costs a re-write from the database.
"""
import logging
import os
from pathlib import Path
from typing import Optional

import annotation_engine.config as config

logger = logging.getLogger(__name__)

# Byte-identity marker so a half-written cache file is never mistaken for a
# complete one.
_TMP_SUFFIX = ".part"


def is_db_image(image: Optional[dict]) -> bool:
    """Whether an image row's bytes are stored in the database."""
    return bool(image) and (image.get('storage') or 'file') == 'db'


def cache_root() -> Path:
    """Return the scratch directory for database images.

    Read from ``config`` on every call so tests (and any future relocation)
    can patch it without reimporting this module.
    """
    return Path(getattr(config, 'DB_IMAGE_CACHE_DIR'))


def cache_path_for(image: dict) -> Path:
    """Return the deterministic cache path for one database image."""
    project_id = image.get('project_id') or 0
    filename = image.get('filename') or f"image_{image.get('id')}"
    # Keep the extension: some loaders sniff by suffix rather than by content.
    return cache_root() / str(project_id) / f"{image.get('id')}_{filename}"


def _materialise(image: dict) -> Optional[Path]:
    """Write an image blob to the cache and return its path.

    Writes to a sibling temp file and renames it into place, so a concurrent
    reader (an export worker, a second model job) never sees a partial file.
    """
    from annotation_engine.core.database import get_image_blob

    blob = get_image_blob(int(image['id']))
    if blob is None:
        return None

    target = cache_path_for(image)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size == len(blob):
        return target

    tmp = target.with_name(target.name + _TMP_SUFFIX)
    try:
        with open(tmp, 'wb') as handle:
            handle.write(blob)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, target)
    except OSError as exc:
        logger.warning("Could not materialise image %s: %s", image.get('id'), exc)
        try:
            tmp.unlink()
        except OSError:
            pass
        return None
    return target


def resolve_image_path(image: Optional[dict], project: Optional[dict] = None) -> Optional[str]:
    """Return a local filesystem path holding this image's bytes.

    Returns ``None`` when the bytes cannot be found (a database row whose blob
    is missing, or a file project whose file was moved). Callers already treat
    ``None`` as "cannot load", which is the correct outcome.
    """
    if not image:
        return None

    if not is_db_image(image):
        if project is None:
            from annotation_engine.core.database import get_project
            project = get_project(image.get('project_id'))
        if not project:
            return None
        return str(Path(project['base_path']) / image['relative_path'])

    resolved = _materialise(image)
    return str(resolved) if resolved is not None else None


def read_image_bytes(image: Optional[dict], project: Optional[dict] = None) -> Optional[bytes]:
    """Return the raw bytes of an image without materialising a file.

    Used by the grid thumbnails and by the backup toggle itself, both of which
    only need the content.
    """
    if not image:
        return None
    if is_db_image(image):
        from annotation_engine.core.database import get_image_blob
        return get_image_blob(int(image['id']))

    path = resolve_image_path(image, project)
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path, 'rb') as handle:
            return handle.read()
    except OSError:
        return None


def purge_cache(project_id: Optional[int] = None, image_id: Optional[int] = None) -> None:
    """Delete materialised copies, for one image, one project, or everything.

    Called when a project closes or is deleted, and after the backup toggle
    moves bytes back into the folder.
    """
    root = cache_root()
    if not root.exists():
        return

    def _remove(path: Path) -> None:
        try:
            path.unlink()
        except OSError:
            pass

    def _empty(directory: Path) -> None:
        try:
            for path in directory.iterdir():
                if path.is_file():
                    _remove(path)
            directory.rmdir()
        except OSError:
            pass

    try:
        if image_id is not None:
            project_dir = root / str(project_id or 0)
            if project_dir.is_dir():
                for path in project_dir.glob(f"{image_id}_*"):
                    _remove(path)
            return

        if project_id is not None:
            project_dir = root / str(project_id)
            if project_dir.is_dir():
                _empty(project_dir)
            return

        for project_dir in list(root.iterdir()):
            if project_dir.is_dir():
                _empty(project_dir)
    except OSError as exc:
        logger.debug("Cache purge skipped: %s", exc)


def cache_size(project_id: Optional[int] = None) -> int:
    """Total bytes currently materialised (used by tests and diagnostics)."""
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
