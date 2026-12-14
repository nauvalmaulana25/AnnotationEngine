"""Uploading a project to its server and backup mode."""

from pathlib import Path
from PySide6.QtWidgets import QMessageBox
from annotation_engine.core.database import (
    get_database, get_project, get_project_images, get_project_backup,
)
from annotation_engine.core.image_store import purge_cache
from annotation_engine.core.backup_sync import apply_backup_mode
from annotation_engine.ui.dialogs.progress_dialog import ProgressDialog
from annotation_engine.ui.dialogs.ssh_import import SSHImportDialog
from annotation_engine.services.ssh_sync import sync_project


class SyncMixin:

    def connectSSH(self):
        """Connect to a remote server and open the created project."""
        dialog = SSHImportDialog(self)
        if dialog.exec() and dialog.project_id:
            self.loadProject(dialog.project_id)

    def syncToServer(self):
        """Upload changed annotations and a DB snapshot to the server.

        The transfer runs on a worker thread: pushing hundreds of label files
        used to block the event loop, and the OS would label the window "Not
        Responding" long before it finished.
        """
        if not self.current_project_id:
            return
        project = get_project(self.current_project_id)
        if not project or not project.get('remote_host'):
            QMessageBox.information(
                self, "Sync to Server",
                "This project is not an SSH/remote project.",
            )
            return
        if self._sync_job is not None:
            self.status_bar.showMessage("A sync is already running…", 3000)
            return

        # Persist whatever is still pending before deciding what changed.
        self._flushAutosave()
        project_id = self.current_project_id
        db_path = get_database().db_path

        def worker(progress_callback=None):
            return sync_project(
                project,
                # A fresh connection: paramiko's SFTP client is not thread
                # safe, so the cached main-thread client must not be shared.
                client_factory=lambda: self._newSshClient(project_id),
                db_path=db_path,
                progress_callback=progress_callback,
            )

        self._sync_job = self._runBackgroundJob(
            'sync', worker, self._onSyncFinished, self._onSyncFailed,
            title="Syncing to Server",
        )

    def _onSyncFinished(self, summary):
        """Report a completed sync without blocking on a modal dialog."""
        self._closeSyncProgress()
        if summary is None:
            return

        parts = [f"{summary.uploaded} uploaded"]
        if summary.skipped:
            parts.append(f"{summary.skipped} unchanged")
        if summary.db_uploaded:
            parts.append("database snapshot")
        elif summary.db_skipped:
            parts.append("database unchanged")
        if summary.failed:
            parts.append(f"{len(summary.failed)} failed")

        if not summary.changed and not summary.failed:
            message = f"Everything is up to date ({summary.skipped} file(s))"
        else:
            message = f"Synced in {summary.elapsed:.1f}s — " + ", ".join(parts)
        self.status_bar.showMessage(message, 8000)

        if summary.failed:
            preview = "\n".join(summary.failed[:10])
            more = ""
            if len(summary.failed) > 10:
                more = f"\n… and {len(summary.failed) - 10} more"
            QMessageBox.warning(
                self, "Sync Partially Completed",
                f"{summary.uploaded} file(s) uploaded, {len(summary.failed)} "
                f"could not be sent:\n\n{preview}{more}",
            )

    def _onSyncFailed(self, message: str):
        """Report a failed or cancelled sync."""
        self._closeSyncProgress()
        text = message or "Unknown error"
        if "cancel" in text.lower():
            self.status_bar.showMessage("Sync cancelled", 5000)
            return
        QMessageBox.critical(
            self, "Sync Failed", f"Could not sync to server:\n{text}"
        )

    def _closeSyncProgress(self):
        """Close the sync progress dialog, if one is open."""
        dialog = self._sync_progress
        self._sync_progress = None
        if dialog is not None:
            try:
                dialog.close()
            except RuntimeError:
                pass

    # ------------------------------------------------------------------
    # Backup toggle (project-wide storage of images and label files)
    # ------------------------------------------------------------------
    def onBackupToggled(self, enabled: bool):
        """Move the project's images to match the new backup mode.

        Turning backup off copies image bytes into the database and then
        removes the files, so it is confirmed first. The move itself runs on a
        worker thread behind a progress dialog: a project can hold hundreds of
        megabytes, and blocking the UI thread would freeze the window.
        """
        if not self.current_project_id:
            return

        # One move at a time: a second run would iterate the same rows while
        # the first is still flipping them.
        if self._backup_job is not None:
            self.toolbar.setBackupEnabled(get_project_backup(self.current_project_id))
            return

        project = get_project(self.current_project_id)
        if not project:
            return

        remote = bool(project.get('remote_host'))
        if not enabled:
            image_count = len([
                img for img in get_project_images(self.current_project_id)
                if (img.get('storage') or 'file') != 'db'
            ])
            labels_dir = Path(project['base_path']) / 'labels'
            label_count = (
                len(list(labels_dir.glob('*.json')))
                if labels_dir.is_dir() else 0
            )
            if remote:
                detail = (
                    f"{label_count} label file(s) will be removed from the "
                    "project folder. Images stay on the server."
                )
            else:
                detail = (
                    f"{image_count} image file(s) and {label_count} label "
                    "file(s) will be removed from the project folder.\n\n"
                    "They are moved into the database first, so nothing is "
                    "lost, and enabling backup again restores them."
                )
            reply = QMessageBox.question(
                self, "Turn off backup?",
                f"{detail}\n\nContinue?",
                QMessageBox.Yes | QMessageBox.Cancel,
                QMessageBox.Cancel,
            )
            if reply != QMessageBox.Yes:
                # Put the toggle back without triggering the handler again.
                self.toolbar.setBackupEnabled(True)
                return

        # Persist edits before their label files are rewritten or removed.
        self._flushAutosave()

        project_id = self.current_project_id
        self.toolbar.setBackupBusy(True)
        self.status_bar.showMessage(
            "Enabling backup…" if enabled else "Disabling backup…", 0
        )

        # Moving hundreds of megabytes needs visible progress, and it must not
        # be cancellable halfway: a cancel would leave the project in a mode
        # the toolbar no longer reflects.
        self._backup_progress = ProgressDialog(
            "Updating backup",
            "Restoring images…" if enabled else "Moving images into the database…",
            self,
        )
        self._backup_progress.cancel_btn.setVisible(False)
        self._backup_progress.setBusy("Preparing…")
        self._backup_progress.show()

        def worker(progress_callback=None):
            return apply_backup_mode(project_id, bool(enabled), progress_callback)

        def on_done(summary):
            self._backup_job = None
            self._closeBackupProgress()
            self.toolbar.setBackupBusy(False)
            # apply_backup_mode persists the project flag itself, so the
            # toolbar state, the stored value and the bytes always agree.
            # Any materialised copy is stale now that the bytes moved.
            purge_cache(project_id)
            self._reloadAfterBackupMove(project_id)

            parts = []
            if summary.moved:
                parts.append(
                    f"{summary.moved} image(s) "
                    + ("restored" if enabled else "moved into the database")
                )
            if summary.labels_written:
                parts.append(f"{summary.labels_written} label file(s) written")
            if summary.labels_removed:
                parts.append(f"{summary.labels_removed} label file(s) removed")
            if summary.reclaimed:
                parts.append("database compacted")
            if summary.failed:
                parts.append(f"{summary.failed} failed")
            message = ", ".join(parts) or "Nothing to move"
            self.status_bar.showMessage(
                ("Backup enabled — " if enabled else "Backup disabled — ")
                + message,
                8000,
            )
            if summary.errors:
                preview = "\n".join(summary.errors[:8])
                if len(summary.errors) > 8:
                    preview += f"\n… and {len(summary.errors) - 8} more"
                QMessageBox.warning(
                    self, "Backup", 
                    f"{message}\n\nSome items need attention:\n{preview}"
                )

        def on_error(message: str):
            self._backup_job = None
            self._closeBackupProgress()
            self.toolbar.setBackupBusy(False)
            self.toolbar.setBackupEnabled(not enabled)
            self.status_bar.showMessage("Backup change failed", 6000)
            QMessageBox.critical(
                self, "Backup Failed",
                f"The backup change did not complete:\n{message}\n\n"
                "No images were deleted."
            )

        self._backup_job = self._runBackgroundJob(
            'backup_toggle', worker, on_done, on_error,
            title="Updating backup",
        )

    def _closeBackupProgress(self):
        """Dismiss the move's progress window (idempotent)."""
        if self._backup_progress is not None:
            self._backup_progress.close()
            self._backup_progress = None

    def _reloadAfterBackupMove(self, project_id: int):
        """Refresh whatever the move changed: thumbnails and the open image."""
        if project_id != self.current_project_id:
            return
        self.refreshImageGrid()
        image_id = self.current_image_id
        if image_id:
            # The canvas holds a decoded pixmap, so the open image keeps
            # working either way; reloading only re-reads the new location.
            self.current_image_id = None
            self.loadImage(image_id)
        self._updateEmptyProjectBanner()

    def _applyProjectBackupState(self, project_id: int):
        """Seed the toolbar toggle from the project row."""
        self.toolbar.setBackupEnabled(get_project_backup(project_id))
