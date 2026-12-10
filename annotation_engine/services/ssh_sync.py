"""
AnnotationEngine Desktop - SSH Project Sync

Uploads a remote project's LabelMe JSON files and, when the database changed
since the last successful sync, a consistent SQLite snapshot.

Everything here is synchronous and is meant to run on a ``JobQueue`` worker
thread, so the window keeps repainting during a long upload. Progress arrives
as ``(percent, message)``; the queue's callback raises ``InterruptedError``
when the user cancels, which unwinds the transfer.

Only changed files are uploaded. A per-project manifest beside the labels
records what the server last received (size plus local mtime), and one remote
directory listing confirms the server still holds each file at that size, so a
second sync with no edits moves no data at all. The database snapshot is
skipped unless the database file itself changed.
"""
import json
import os
import posixpath
import shutil
import sqlite3
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

MANIFEST_NAME = ".sync_manifest.json"
MANIFEST_VERSION = 1


@dataclass
class SyncSummary:
    """Outcome of one sync run."""

    uploaded: int = 0
    skipped: int = 0
    failed: List[str] = field(default_factory=list)
    db_uploaded: bool = False
    db_skipped: bool = False
    elapsed: float = 0.0
    total_files: int = 0

    @property
    def changed(self) -> bool:
        return bool(self.uploaded or self.db_uploaded)


def _empty_manifest() -> dict:
    return {"version": MANIFEST_VERSION, "files": {}, "db": None}


def _read_manifest(base_path: Path) -> dict:
    """Return the last-sync manifest, or an empty one when unusable."""
    path = Path(base_path) / MANIFEST_NAME
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return _empty_manifest()
    if not isinstance(data, dict) or data.get("version") != MANIFEST_VERSION:
        return _empty_manifest()
    data.setdefault("files", {})
    data.setdefault("db", None)
    return data


def _write_manifest(base_path: Path, manifest: dict) -> None:
    """Persist the manifest atomically so a crash cannot corrupt it."""
    path = Path(base_path) / MANIFEST_NAME
    partial = path.with_name(path.name + ".part")
    partial.write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    os.replace(partial, path)


def _stat_or_none(path: Path):
    try:
        return path.stat()
    except OSError:
        return None


def _fingerprint(stat_result) -> dict:
    return {"size": stat_result.st_size, "mtime_ns": stat_result.st_mtime_ns}


def _format_eta(remaining: float) -> str:
    if remaining < 1:
        return ""
    if remaining < 90:
        return f"~{int(remaining)} s remaining"
    return f"~{int(round(remaining / 60.0))} min remaining"


def _create_snapshot(db_path: Path, target: Path, on_step=None) -> int:
    """Copy the live database to ``target`` with SQLite's backup API.

    The backup API yields a consistent copy even while the UI keeps writing;
    copying the file directly could capture a half-written page.

    Two details matter. A read transaction pins a stable snapshot, so a write
    from another connection cannot restart the copy over and over (which used
    to hang the sync job, and with it the process on exit). ``on_step`` runs
    between chunks so a cancel is noticed instead of waiting for a large
    database to finish copying.
    """
    source = sqlite3.connect(str(db_path), timeout=30.0)
    try:
        source.execute("PRAGMA busy_timeout = 30000")
        source.execute("BEGIN")
        dest = sqlite3.connect(str(target))
        try:
            def progress(_status, remaining, total):
                if on_step is not None:
                    on_step(remaining, total)

            source.backup(dest, pages=256, progress=progress, sleep=0.01)
        finally:
            dest.close()
        source.execute("COMMIT")
    finally:
        source.close()
    return target.stat().st_size


def sync_project(project: dict, *, client_factory: Callable,
                 db_path, progress_callback: Optional[Callable] = None
                 ) -> SyncSummary:
    """Upload changed label files and, if needed, a database snapshot.

    ``client_factory`` must return a connected client owned by the calling
    thread (paramiko's ``SFTPClient`` is not thread-safe). ``progress_callback``
    receives ``(percent, message)`` and is called often enough to keep the
    progress bar live and to notice a cancellation promptly.
    """
    started = time.monotonic()
    summary = SyncSummary()

    def report(percent: int, message: str) -> None:
        if progress_callback is not None:
            progress_callback(max(0, min(100, int(percent))), message)

    base_path = Path(project["base_path"])
    remote_root = (project.get("remote_dir") or "").strip().rstrip("/")
    labels_dir = base_path / "labels"

    files: List[Path] = []
    if labels_dir.is_dir():
        files = sorted(p for p in labels_dir.glob("*.json") if p.is_file())
    summary.total_files = len(files)

    report(0, "Connecting to the server…")
    client = client_factory()
    if client is None:
        raise RuntimeError("Could not connect to the server.")

    temp_dir: Optional[Path] = None
    try:
        remote_labels = posixpath.join(remote_root, "labels")
        # One listing decides the whole skip set, so no per-file round trips.
        remote_sizes = client.list_files(remote_labels)

        manifest = _read_manifest(base_path)
        known = manifest.get("files") or {}

        local_stats: Dict[str, os.stat_result] = {}
        pending: List[Tuple[Path, os.stat_result]] = []
        for path in files:
            stat_result = _stat_or_none(path)
            if stat_result is None:
                continue
            local_stats[path.name] = stat_result
            entry = known.get(path.name) or {}
            unchanged = (
                remote_sizes.get(path.name) == stat_result.st_size
                and entry.get("size") == stat_result.st_size
                and entry.get("mtime_ns") == stat_result.st_mtime_ns
            )
            if unchanged:
                summary.skipped += 1
            else:
                pending.append((path, stat_result))

        db_stat = _stat_or_none(Path(db_path))
        db_fingerprint = _fingerprint(db_stat) if db_stat is not None else None
        db_changed = (
            db_fingerprint is not None and manifest.get("db") != db_fingerprint
        )

        snapshot_path: Optional[Path] = None
        snapshot_size = 0
        if db_changed:
            report(0, "Preparing database snapshot…")
            temp_dir = Path(tempfile.mkdtemp(prefix="ae_sync_"))
            snapshot_path = temp_dir / "annotation_engine.db"
            steps = {"n": 0}

            def snapshot_step(_remaining, _total):
                # Only every few chunks: this exists to notice a cancel, and
                # one signal per 256-page chunk would flood the dialog.
                steps["n"] += 1
                if steps["n"] % 8 == 0:
                    report(0, "Preparing database snapshot…")

            snapshot_size = _create_snapshot(
                Path(db_path), snapshot_path, on_step=snapshot_step
            )

        # Weighted units, not raw bytes: the database snapshot is one file but
        # usually dwarfs every label JSON, so byte weighting would pin the bar
        # at 0% for the whole label phase and then jump. Labels take the bulk
        # of the bar and the snapshot gets a visible slice of its own.
        label_units = float(len(pending))
        db_units = max(1.0, label_units * 0.25) if snapshot_path is not None else 0.0
        total_units = label_units + db_units
        done_units = 0.0
        last_percent = -1

        def label_with_eta(text: str) -> str:
            if total_units <= 0 or done_units <= 0:
                return text
            fraction = done_units / total_units
            if fraction <= 0:
                return text
            elapsed = time.monotonic() - started
            eta = _format_eta(elapsed / fraction - elapsed)
            return f"{text} · {eta}" if eta else text

        def advance(units: float, text: str, *, throttle: bool = False) -> None:
            nonlocal done_units, last_percent
            done_units = min(total_units, done_units + max(0.0, units))
            if total_units <= 0:
                percent = 100
            else:
                percent = int(done_units * 100 / total_units)
            # 100 is reserved for the final "done" report.
            percent = max(0, min(99, percent))
            if throttle and percent == last_percent:
                return
            last_percent = percent
            report(percent, label_with_eta(text))

        for index, (path, _stat) in enumerate(pending, start=1):
            remote = posixpath.join(remote_labels, path.name)
            text = f"Uploading {path.name} · {index} of {len(pending)}"
            try:
                uploaded = client.upload(path, remote)
            except InterruptedError:
                raise
            if uploaded:
                summary.uploaded += 1
            else:
                summary.failed.append(path.name)
            # Reported unconditionally so a cancel is noticed between files
            # even when the overall percentage does not move.
            advance(1.0, text)

        if snapshot_path is not None:
            remote_db = posixpath.join(remote_root, "annotation_engine.db")
            reported = 0

            def db_share(amount: int) -> float:
                if snapshot_size <= 0:
                    return db_units if amount else 0.0
                return db_units * amount / snapshot_size

            def on_db_bytes(transferred, _total):
                nonlocal reported
                transferred = int(transferred)
                delta = transferred - reported
                if delta <= 0:
                    return
                reported = transferred
                advance(db_share(delta), "Uploading database snapshot",
                        throttle=True)

            try:
                uploaded = client.upload(
                    snapshot_path, remote_db, callback=on_db_bytes
                )
            except InterruptedError:
                raise
            if uploaded:
                summary.db_uploaded = True
                advance(db_share(snapshot_size - reported),
                        "Uploading database snapshot")
            else:
                summary.failed.append("annotation_engine.db")
        else:
            summary.db_skipped = True

        # Record what the server now holds. Failed files keep their old entry
        # so the next sync retries them instead of skipping them.
        failed = set(summary.failed)
        manifest["files"] = {
            name: _fingerprint(stat_result)
            for name, stat_result in local_stats.items()
            if name not in failed
        }
        if summary.db_uploaded and db_fingerprint is not None:
            manifest["db"] = db_fingerprint
        manifest["last_sync"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        _write_manifest(base_path, manifest)

        progress_message = (
            "Sync complete" if summary.changed else "Everything is up to date"
        )
        try:
            report(100, progress_message)
        except InterruptedError:
            pass

        summary.elapsed = time.monotonic() - started
        return summary
    finally:
        try:
            client.close()
        except Exception:
            pass
        if temp_dir is not None:
            shutil.rmtree(temp_dir, ignore_errors=True)
