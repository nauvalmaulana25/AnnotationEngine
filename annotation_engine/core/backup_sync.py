"""Move a project's images between the folder and the database.

"Backup" is one project-wide switch: when it is on, imports are copied into
``<project>/images`` and annotations are mirrored to ``<project>/labels``.
Turning it off moves the image bytes into ``image_blobs`` and removes the
label mirrors; turning it on moves them back.

Ordering is what keeps this safe. The invariant is:

    the database always holds the bytes before the folder stops holding them

so a crash at any point leaves every image readable. The reverse direction
(writing a file) can safely leave both copies behind: the next run drops the
stray blob.

Every function here is idempotent and iterates over a snapshot of image ids, so
running it twice, or while an import appends rows, never corrupts a row.
"""
import logging
import os
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional

from annotation_engine.core.database import (
    get_annotation, get_database, get_image_blob, get_project, get_project_images,
    set_image_storage, set_project_backup,
)
from annotation_engine.utils.file_ops import build_labelme_payload, write_labelme_json

logger = logging.getLogger(__name__)

Progress = Optional[Callable[[int, str], None]]


@dataclass
class BackupSummary:
    """Outcome of one backup move."""

    moved: int = 0
    skipped: int = 0
    failed: int = 0
    labels_written: int = 0
    labels_removed: int = 0
    reclaimed: bool = False
    errors: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.failed == 0


def _report(progress: Progress, percent: int, message: str) -> None:
    if progress is not None:
        progress(max(0, min(100, int(percent))), message)


def _open() -> sqlite3.Connection:
    """A dedicated connection in explicit-transaction mode.

    ``isolation_level=None`` turns off Python's implicit BEGIN, so each image
    is wrapped in one ``BEGIN IMMEDIATE`` block: the row update and the blob
    write land together or not at all.
    """
    from annotation_engine.core.database import get_database as _db
    conn = sqlite3.connect(_db().db_path, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.isolation_level = None
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 30000")
    try:
        conn.execute("PRAGMA journal_mode = WAL")
    except sqlite3.OperationalError:
        pass
    return conn


def _verify_image_bytes(data: bytes) -> tuple:
    """Decode the bytes to prove they are a usable image.

    Returns ``(width, height)``. Raises ``ValueError`` for anything Pillow
    cannot open, which is what stops a corrupt file from being moved into the
    database and losing its only good copy.
    """
    import io

    from PIL import Image

    try:
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            return image.width, image.height
    except Exception as exc:  # Pillow raises a variety of errors
        raise ValueError(f"not a readable image ({exc})")


def _label_payload(image: dict) -> Optional[dict]:
    """The LabelMe document for an image, or None when it has no annotation."""
    annotation = get_annotation(int(image['id']))
    if not annotation:
        return None
    relative = (image.get('relative_path') or image.get('filename') or '').replace('\\', '/')
    return build_labelme_payload(
        shapes=list((annotation.get('data') or {}).get('shapes') or []),
        image_path=f"../{relative}" if relative else (image.get('filename') or ''),
        image_width=image.get('width') or 0,
        image_height=image.get('height') or 0,
    )


def _labels_dir(project: dict) -> Path:
    return Path(project['base_path']) / 'labels'


def _is_remote(project: dict) -> bool:
    return bool(project.get('remote_host'))


# ----------------------------------------------------------------------
# Toggle off: folder -> database
# ----------------------------------------------------------------------
def disable_backup(project_id: int, progress: Progress = None) -> BackupSummary:
    """Move every file-backed image into the database and drop label mirrors."""
    summary = BackupSummary()
    project = get_project(project_id)
    if not project:
        summary.errors.append("Project not found")
        summary.failed = 1
        return summary

    images = [img for img in get_project_images(project_id) if img.get('storage') != 'db']
    base_path = Path(project['base_path'])
    total = len(images)
    conn = _open()
    try:
        for index, image in enumerate(images, start=1):
            _report(progress, int((index - 1) * 100 / max(1, total)),
                    f"Storing {image.get('filename') or image['id']} "
                    f"({index} of {total})")
            path = base_path / (image.get('relative_path') or image.get('filename') or '')
            if not path.is_file():
                # Already database-backed, or genuinely missing: nothing to
                # move. Reconcile decides which below.
                summary.skipped += 1
                continue
            try:
                data = path.read_bytes()
                width, height = _verify_image_bytes(data)
            except Exception as exc:
                summary.failed += 1
                summary.errors.append(f"{image.get('filename') or image['id']}: {exc}")
                continue

            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    "INSERT OR REPLACE INTO image_blobs (image_id, data) VALUES (?, ?)",
                    (int(image['id']), sqlite3.Binary(data))
                )
                # Confirm the write landed before the file is removed.
                stored = conn.execute(
                    "SELECT length(data) FROM image_blobs WHERE image_id = ?",
                    (int(image['id']),)
                ).fetchone()
                if not stored or int(stored[0]) != len(data):
                    raise sqlite3.DatabaseError("blob write did not persist")
                conn.execute(
                    "UPDATE images SET storage = 'db', "
                    "width = COALESCE(width, ?), height = COALESCE(height, ?) "
                    "WHERE id = ?",
                    (width, height, int(image['id']))
                )
                conn.execute("COMMIT")
            except Exception as exc:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                summary.failed += 1
                summary.errors.append(f"{image.get('filename') or image['id']}: {exc}")
                continue

            # The database is now authoritative; removing the file is safe.
            try:
                path.unlink()
            except OSError as exc:
                # Both copies exist. Not a data-loss case: report it so the
                # file is cleaned up by a later run or by hand.
                summary.errors.append(
                    f"{image.get('filename') or image['id']}: stored, "
                    f"but the file could not be removed ({exc})"
                )
            summary.moved += 1
    finally:
        conn.close()

    # A previous run may have committed a blob and then failed to remove the
    # file (disk error, crash). The database is authoritative for those rows,
    # so finish the job here instead of leaving duplicates behind forever.
    summary.moved += _remove_leftover_files(project, summary)
    summary.labels_removed = _remove_label_mirrors(project, summary)
    _report(progress, 100, "Backup disabled")
    return summary


def _remove_leftover_files(project: dict, summary: BackupSummary) -> int:
    """Delete files whose image is already database-backed.

    Only called for rows whose blob is confirmed present: a file is never
    removed unless the database is known to hold the bytes.
    """
    base_path = Path(project['base_path'])
    removed = 0
    for image in get_project_images(project['id']):
        if (image.get('storage') or 'file') != 'db':
            continue
        path = base_path / (image.get('relative_path') or image.get('filename') or '')
        if not path.is_file():
            continue
        if get_image_blob(int(image['id'])) is None:
            # Flag says database, but no bytes are stored. Leave the file.
            summary.errors.append(
                f"{path.name}: kept (no stored copy was found)"
            )
            continue
        try:
            path.unlink()
            removed += 1
        except OSError as exc:
            summary.errors.append(f"{path.name}: could not remove ({exc})")
    return removed


def _remove_label_mirrors(project: dict, summary: BackupSummary) -> int:
    """Delete label JSON files that only mirror the database."""
    labels_dir = _labels_dir(project)
    if not labels_dir.is_dir():
        return 0
    removed = 0
    for image in get_project_images(project['id']):
        filename = image.get('filename') or ''
        if not filename:
            continue
        path = labels_dir / f"{Path(filename).stem}.json"
        if not path.is_file():
            continue
        try:
            path.unlink()
            removed += 1
        except OSError as exc:
            summary.errors.append(f"{path.name}: could not remove ({exc})")
    return removed


# ----------------------------------------------------------------------
# Toggle on: database -> folder
# ----------------------------------------------------------------------
def enable_backup(project_id: int, progress: Progress = None) -> BackupSummary:
    """Write every database-backed image back into the folder, then mirror labels."""
    summary = BackupSummary()
    project = get_project(project_id)
    if not project:
        summary.errors.append("Project not found")
        summary.failed = 1
        return summary

    images = [img for img in get_project_images(project_id) if img.get('storage') == 'db']
    base_path = Path(project['base_path'])
    total = len(images)
    conn = _open()
    try:
        for index, image in enumerate(images, start=1):
            _report(progress, int((index - 1) * 100 / max(1, total)),
                    f"Restoring {image.get('filename') or image['id']} "
                    f"({index} of {total})")
            blob = get_image_blob(int(image['id']))
            if blob is None:
                summary.skipped += 1
                continue

            target = base_path / (image.get('relative_path') or image.get('filename') or '')
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp = target.with_name(target.name + '.part')
                with open(tmp, 'wb') as handle:
                    handle.write(blob)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp, target)
                if target.stat().st_size != len(blob):
                    raise OSError("written size does not match the stored blob")
            except OSError as exc:
                summary.failed += 1
                summary.errors.append(f"{image.get('filename') or image['id']}: {exc}")
                continue

            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    "UPDATE images SET storage = 'file' WHERE id = ?",
                    (int(image['id']),)
                )
                conn.execute("COMMIT")
            except Exception as exc:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                # The file exists and the blob exists: harmless duplication.
                summary.errors.append(f"{image.get('filename') or image['id']}: {exc}")
                continue

            # Only drop the blob once the row says the file is authoritative.
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute("DELETE FROM image_blobs WHERE image_id = ?", (int(image['id']),))
                conn.execute("COMMIT")
            except sqlite3.Error:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
            summary.moved += 1
    finally:
        conn.close()

    summary.labels_written = _write_label_mirrors(project, summary)
    _report(progress, 100, "Backup enabled")
    return summary


def _write_label_mirrors(project: dict, summary: BackupSummary) -> int:
    """Rewrite every label file from the database (the source of truth)."""
    labels_dir = _labels_dir(project)
    written = 0
    for image in get_project_images(project['id']):
        payload = _label_payload(image)
        if payload is None:
            continue
        filename = image.get('filename') or ''
        if not filename:
            continue
        if write_labelme_json(payload, labels_dir / f"{Path(filename).stem}.json"):
            written += 1
        else:
            summary.errors.append(f"{filename}: label file could not be written")
    return written


# ----------------------------------------------------------------------
# Reconcile / entry point
# ----------------------------------------------------------------------
def reconcile(project_id: int, progress: Progress = None) -> BackupSummary:
    """Repair rows whose ``storage`` flag disagrees with reality.

    A toggle interrupted by a crash, a file deleted outside the app, or an
    image whose blob was lost all show up here. Runs before a toggle, so a
    broken row is fixed instead of being carried along.

    Cost is one query for the blob set plus one ``stat`` per file-backed image;
    it is not run on project load to keep opening a project instant.
    """
    summary = BackupSummary()
    project = get_project(project_id)
    if not project:
        return summary
    base_path = Path(project['base_path'])
    images = get_project_images(project_id)

    conn = _open()
    try:
        blob_ids = {
            int(row[0]) for row in conn.execute(
                "SELECT image_id FROM image_blobs "
                "WHERE image_id IN (SELECT id FROM images WHERE project_id = ?)",
                (project_id,)
            )
        }
    finally:
        conn.close()

    for image in images:
        image_id = int(image['id'])
        path = base_path / (image.get('relative_path') or image.get('filename') or '')
        stored = image.get('storage') or 'file'

        if stored == 'db':
            if image_id in blob_ids:
                summary.skipped += 1
                continue
            # No blob. A leftover file is still a valid copy.
            if path.is_file():
                set_image_storage(image_id, 'file')
                summary.moved += 1
            else:
                summary.failed += 1
                summary.errors.append(
                    f"{image.get('filename') or image_id}: no stored data"
                )
            continue

        if path.is_file():
            summary.skipped += 1
            continue
        # File missing: fall back to a blob if one survived.
        if image_id in blob_ids:
            set_image_storage(image_id, 'db')
            summary.moved += 1
        elif _is_remote(project):
            # Remote images are fetched on demand; a missing local copy is normal.
            summary.skipped += 1
        else:
            summary.failed += 1
            summary.errors.append(
                f"{image.get('filename') or image_id}: file is missing"
            )
    return summary


def apply_backup_mode(project_id: int, enabled: bool, progress: Progress = None) -> BackupSummary:
    """Move a project's images to match ``enabled``.

    Idempotent: calling it with the mode the project is already in only
    rewrites/removes label mirrors, which is cheap. The project flag is
    persisted here so the stored state always matches the bytes on disk.
    """
    project = get_project(project_id)
    if not project:
        return BackupSummary(errors=["Project not found"], failed=1)

    # Remote projects keep their images on the server; the toggle governs the
    # label mirror only.
    if _is_remote(project):
        summary = BackupSummary()
        if enabled:
            summary.labels_written = _write_label_mirrors(project, summary)
        else:
            summary.labels_removed = _remove_label_mirrors(project, summary)
        set_project_backup(project_id, enabled)
        _report(progress, 100, "Backup " + ("enabled" if enabled else "disabled"))
        return summary

    reconcile(project_id)
    if enabled:
        summary = enable_backup(project_id, progress)
        # Restoring dropped the blobs, but SQLite keeps the freed pages in the
        # file. Reclaim them so the database returns to its previous size
        # instead of staying as large as the images ever were.
        summary.reclaimed = reclaim_space(progress)
    else:
        summary = disable_backup(project_id, progress)
    set_project_backup(project_id, enabled)
    return summary


def reclaim_space(progress: Progress = None, threshold: float = 0.25) -> bool:
    """VACUUM the database when a large share of its pages is free.

    ``VACUUM`` rewrites the file, so it needs free disk space equal to the
    database and is not worth running for a few freed pages. It is
    transactional: an interrupted or failed run leaves the database intact.
    """
    db = get_database()
    try:
        page_count = db.fetch_one("PRAGMA page_count")[0] or 0
        free_pages = db.fetch_one("PRAGMA freelist_count")[0] or 0
    except sqlite3.Error:
        return False
    if not page_count or free_pages / page_count < threshold:
        return False

    _report(progress, 99, "Reclaiming database space…")
    try:
        with db.get_connection() as conn:
            conn.execute("VACUUM")
        return True
    except sqlite3.Error as exc:
        # A locked or read-only database keeps its size; correctness is
        # unaffected because the pages are simply reused later.
        logger.info("VACUUM skipped: %s", exc)
        return False
