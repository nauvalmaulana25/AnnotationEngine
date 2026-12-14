"""Exporting a project to a training format."""

import logging
import os
import tempfile
from pathlib import Path
from PySide6.QtWidgets import QMessageBox
from annotation_engine.core.database import get_project
from annotation_engine.ui.dialogs.export_dialog import ExportDialog
from annotation_engine.services.export_service import ExportService

logger = logging.getLogger(__name__)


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

        Runs on a worker thread, so it must not touch the prefetcher (which
        owns a QThread) or the main-thread SSH client. It keeps one dedicated
        connection and caches files into the project's local cache dir.
        """
        project = get_project(project_id)
        if not project or not project.get('remote_host'):
            return self.ensure_local_image

        holder = {'client': None}

        def resolve(image: dict):
            local_path = os.path.join(project['base_path'], image['relative_path'])
            if os.path.exists(local_path):
                return local_path
            try:
                if holder['client'] is None:
                    holder['client'] = self._newSshClient(project_id)
                client = holder['client']
                if client is None:
                    return None
                remote_path = self._remotePathFor(image, project)
                if client.fetch(remote_path, local_path):
                    self._backfillFromFile(image, local_path)
                    return local_path
            except Exception as exc:
                logger.warning("Export fetch failed for %s: %s", image['id'], exc)
                holder['client'] = None
            return None

        resolve.close = lambda: (
            holder['client'].close() if holder['client'] is not None else None
        )
        return resolve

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
                    ok = service.export_yolo(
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
                    if not ok:
                        raise RuntimeError("YOLO export failed")
                step += 1
                if options.get('want_labelme'):
                    ok = service.export_labelme(
                        output_dir / 'labelme',
                        copy_images=True,
                        progress_callback=report,
                    )
                    if not ok:
                        raise RuntimeError("LabelMe export failed")
                step += 1
                return {
                    'output_dir': str(output_dir),
                    'skipped': service.skipped_images,
                }
            finally:
                close = getattr(resolver, 'close', None)
                if close is not None:
                    close()

        def on_done(result: dict):
            message = f"Export finished:\n{result['output_dir']}"
            if result.get('skipped'):
                message += (
                    f"\n\n{result['skipped']} image(s) could not be read and "
                    "were skipped."
                )
            dialog.finishExport(True, message, result['output_dir'])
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
                    ok = service.export_yolo(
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
                    if not ok:
                        raise RuntimeError("YOLO export failed")
                step = 1
                if options.get('want_labelme'):
                    ok = service.export_labelme(
                        staging / 'labelme',
                        copy_images=True,
                        progress_callback=report,
                    )
                    if not ok:
                        raise RuntimeError("LabelMe export failed")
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
                    'skipped': service.skipped_images,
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
            if result.get('skipped'):
                message += f"\n\n{result['skipped']} image(s) could not be fetched and were skipped."
            dialog.finishServerExport(True, message, result['remote_path'])
            self.status_bar.showMessage(
                f"Export uploaded to {result['remote_path']}", 5000
            )

        def on_error(message: str):
            dialog.finishServerExport(False, f"Export failed:\n{message}")

        self._runBackgroundJob(
            'export', worker, on_done, on_error, title="Exporting to server",
        )
