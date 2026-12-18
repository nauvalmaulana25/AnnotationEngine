"""Exporting a project to a training format."""

import logging
import tempfile
from pathlib import Path
from PySide6.QtWidgets import QMessageBox
from annotation_engine.core.database import get_project
from annotation_engine.ui.dialogs.export_dialog import ExportDialog
from annotation_engine.services.export_service import ExportService

logger = logging.getLogger(__name__)


def _formatIssues(skipped: list, failed: list, limit: int = 5) -> str:
    """Summarise skipped/failed images for the export result dialog."""
    sections = []
    for label, records in (
        ("could not be read and were skipped", skipped or []),
        ("failed to export", failed or []),
    ):
        if not records:
            continue
        lines = [f"{len(records)} image(s) {label}:"]
        for record in records[:limit]:
            lines.append(f"  {record['filename']} — {record['reason']}")
        remaining = len(records) - limit
        if remaining > 0:
            lines.append(f"  … and {remaining} more")
        sections.append("\n".join(lines))
    return "\n\n".join(sections)


def _formatIssueDetails(skipped: list, failed: list) -> str:
    """Full, uncapped skip/failure list for the dialog's "Show Details" pane."""
    lines = []
    for label, records in (
        ("Skipped", skipped or []),
        ("Failed", failed or []),
    ):
        if not records:
            continue
        lines.append(f"{label} ({len(records)}):")
        for record in records:
            lines.append(f"  {record['filename']} — {record['reason']}")
        lines.append("")
    return "\n".join(lines).rstrip()


class ExportMixin:

    # Export
    def exportDataset(self):
        if not self.current_project_id:
            QMessageBox.warning(self, "No Project", "Please open a project first.")
            return
        
        dialog = ExportDialog(
            self, self.current_project_id, image_resolver=self.ensure_local_image
        )
        dialog.exportToServerRequested.connect(
            lambda options, d=dialog: self._exportToServer(options, d)
        )
        dialog.exportToLocalRequested.connect(
            lambda options, d=dialog: self._exportLocally(options, d)
        )
        self._export_dialog = dialog
        try:
            dialog.exec()
        finally:
            self._export_dialog = None

    def _exportImageResolver(self, project_id: int):
        """Return a thread-safe image resolver for background exports.

        Delegates to the shared remote resolver: it runs on a worker thread,
        so it keeps its own SSH connection and caches images into the
        project's local cache dir.
        """
        return self._remoteImageResolver(project_id)

    def _exportLocally(self, options: dict, dialog: ExportDialog):
        """Export to a local folder on a worker thread.

        Mirrors the SSH path: the export runs behind the shared job queue so a
        large project never freezes the window, and the dialog reports progress
        through ``setProgress``/``finishExport``.
        """
        if not self.current_project_id:
            return
        project_id = self.current_project_id
        output_dir = Path(options.get('output_dir') or '')

        def worker(progress_callback=None):
            resolver = self._exportImageResolver(project_id)
            try:
                service = ExportService(project_id, image_resolver=resolver)
                total_steps = max(
                    1,
                    int(bool(options.get('want_yolo')))
                    + int(bool(options.get('want_labelme'))),
                )
                step = 0

                def report(percent, message):
                    if progress_callback:
                        overall = int(
                            ((step + percent / 100) / total_steps) * 100
                        )
                        progress_callback(overall, message)

                if options.get('want_yolo'):
                    service.export_yolo(
                        output_dir / 'yolo',
                        use_split=options.get('use_split', True),
                        split_distribution=options.get('split_distribution'),
                        include_bboxes=options.get('include_bboxes', True),
                        include_obb=options.get('include_obb', True),
                        include_polygons=options.get(
                            'include_polygons', False
                        ),
                        include_keypoints=options.get(
                            'include_keypoints', False
                        ),
                        progress_callback=report,
                    )
                step += 1
                if options.get('want_labelme'):
                    service.export_labelme(
                        output_dir / 'labelme',
                        copy_images=True,
                        progress_callback=report,
                    )
                step += 1
                return {
                    'output_dir': str(output_dir),
                    'skipped': service.skipped,
                    'skipped_count': service.skipped_images,
                    'failed': service.failed,
                    'failed_count': service.failed_images,
                }
            finally:
                close = getattr(resolver, 'close', None)
                if close is not None:
                    close()

        def on_done(result: dict):
            message = f"Export finished:\n{result['output_dir']}"
            issues = _formatIssues(
                result.get('skipped'), result.get('failed')
            )
            if issues:
                message += f"\n\n{issues}"
            details = _formatIssueDetails(
                result.get('skipped'), result.get('failed')
            )
            dialog.finishExport(
                True, message, result['output_dir'], details=details
            )
            self.status_bar.showMessage(
                f"Export finished: {result['output_dir']}", 5000
            )

        def on_error(message: str):
            dialog.finishExport(False, f"Export failed:\n{message}")

        self._runBackgroundJob(
            'export', worker, on_done, on_error, title="Exporting dataset",
        )

    def _exportToServer(self, options: dict, dialog: ExportDialog):
        """Export into a local staging folder, then upload it to the server."""
        if not self.current_project_id:
            return
        project = get_project(self.current_project_id)
        if not project or not project.get('remote_host'):
            dialog.finishServerExport(False, "This project is not an SSH project.")
            return

        remote_path = (options.get('remote_path') or '').rstrip('/')
        if not remote_path:
            dialog.finishServerExport(False, "Enter a remote path.")
            return
        project_id = self.current_project_id

        def worker(progress_callback=None):
            staging = Path(tempfile.mkdtemp(prefix='ae_export_'))
            resolver = self._exportImageResolver(project_id)
            try:
                service = ExportService(project_id, image_resolver=resolver)
                total_steps = 2
                step = 0

                def report(percent, message):
                    if progress_callback:
                        overall = int(((step + percent / 100) / total_steps) * 100)
                        progress_callback(overall, message)

                if options.get('want_yolo'):
                    service.export_yolo(
                        staging / 'yolo',
                        use_split=options.get('use_split', True),
                        split_distribution=options.get('split_distribution'),
                        include_bboxes=options.get('include_bboxes', True),
                        include_obb=options.get('include_obb', True),
                        include_polygons=options.get('include_polygons', False),
                        include_keypoints=options.get('include_keypoints', False),
                        progress_callback=report,
                        output_root_override=remote_path,
                    )
                step = 1
                if options.get('want_labelme'):
                    service.export_labelme(
                        staging / 'labelme',
                        copy_images=True,
                        progress_callback=report,
                    )
                step = 2

                uploaded = 0
                client = self._newSshClient(project_id)
                if client is None:
                    raise RuntimeError("Could not connect to the server")
                try:
                    uploaded = client.upload_tree(
                        staging, remote_path, progress_callback
                    )
                finally:
                    client.close()
                return {
                    'uploaded': uploaded,
                    'skipped': service.skipped,
                    'skipped_count': service.skipped_images,
                    'failed': service.failed,
                    'failed_count': service.failed_images,
                    'remote_path': remote_path,
                }
            finally:
                close = getattr(resolver, 'close', None)
                if close is not None:
                    close()
                import shutil as _shutil

                _shutil.rmtree(staging, ignore_errors=True)

        def on_done(result: dict):
            message = f"Uploaded {result['uploaded']} file(s) to:\n{result['remote_path']}"
            issues = _formatIssues(
                result.get('skipped'), result.get('failed')
            )
            if issues:
                message += f"\n\n{issues}"
            details = _formatIssueDetails(
                result.get('skipped'), result.get('failed')
            )
            dialog.finishServerExport(
                True, message, result['remote_path'], details=details
            )
            self.status_bar.showMessage(
                f"Export uploaded to {result['remote_path']}", 5000
            )

        def on_error(message: str):
            dialog.finishServerExport(False, f"Export failed:\n{message}")

        self._runBackgroundJob(
            'export', worker, on_done, on_error, title="Exporting to server",
        )
