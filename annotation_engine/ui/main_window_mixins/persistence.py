"""Saving annotations and the autosave timer."""

from pathlib import Path
from typing import Optional
from PySide6.QtCore import QSettings, QTimer
from annotation_engine.core.database import (
    get_project, get_image, update_image, save_annotation, get_project_backup,
)
from annotation_engine.core.image_store import is_db_image
from annotation_engine.utils.file_ops import (
    build_labelme_payload, write_labelme_json,
)


class PersistenceMixin:

    def saveAnnotation(self, silent: bool = True):
        """Persist the current image's shapes to the database and label file.

        Autosave calls this with ``silent`` so routine edits do not flash a
        status message on every change.
        """
        if not self.current_image_id or not self.current_project_id:
            return
        
        shapes = self.canvas.getShapesData()
        image = get_image(self.current_image_id)
        if not image:
            return
        
        annotation_data = build_labelme_payload(
            shapes=shapes,
            image_path=self._labelImagePath(image),
            image_width=image['width'] or 0,
            image_height=image['height'] or 0,
        )
        
        save_annotation(self.current_image_id, annotation_data)
        update_image(self.current_image_id, has_annotation=1)
        self._writeLabelFile(image, annotation_data)
        self.annotations_dirty = False
        self.syncLabelsFromShapes()
        self._syncGridAnnotations()
        self._updateEmptyProjectBanner()
        if (
            not silent
            and self._reference_return_image_id == self.current_image_id
            and shapes
        ):
            # The user pressed Ctrl+S after annotating a reference: take them
            # back to the pipeline they started from.
            image_id = self.current_image_id
            self._reference_return_image_id = None
            QTimer.singleShot(
                0,
                lambda: self.showAutoAnnotate(
                    initial_tab="keypoints",
                    reference_image_id=image_id,
                ),
            )
        if not silent:
            self.status_bar.showMessage("Annotation saved", 2000)

    def _labelImagePath(self, image: dict) -> str:
        """Return the image path LabelMe should store in the label file.

        LabelMe resolves ``imagePath`` relative to the label file, and label
        files live in ``<project>/labels``, so the sibling images directory is
        reached with ``../images/<name>``.

        A database-backed image has no file in the project, so it is stored by
        filename alone rather than as a ``../images/...`` path that would not
        exist.
        """
        if is_db_image(image):
            return image.get('filename') or ''
        relative = (image.get('relative_path') or image.get('filename') or '').replace('\\', '/')
        return f"../{relative}" if relative else (image.get('filename') or '')

    def _labelFilePath(self, image: dict) -> Optional[Path]:
        """Return ``<project>/labels/<image stem>.json`` for an image."""
        project = get_project(self.current_project_id)
        if not project:
            return None
        filename = image.get('filename') or ''
        if not filename:
            return None
        return Path(project['base_path']) / 'labels' / f"{Path(filename).stem}.json"

    def _writeLabelFile(self, image: dict, payload: dict):
        """Mirror the annotation to a standard LabelMe JSON file.

        Skipped when the project stores labels only in the database; the
        toolbar's Backup toggle owns that choice.
        """
        if self.current_project_id and not get_project_backup(self.current_project_id):
            return
        label_path = self._labelFilePath(image)
        if label_path is not None:
            write_labelme_json(payload, label_path)

    def _markDirty(self):
        """Flag the annotation as changed and schedule an autosave."""
        if not self.current_image_id:
            return
        self.annotations_dirty = True
        # A zero interval means the user disabled autosave; edits are then only
        # written on an explicit save, an image switch or on close.
        if not self._suspend_autosave and self._autosave_interval_ms() > 0:
            self._autosave_timer.start()

    def _autosave_interval_ms(self) -> int:
        """The configured autosave delay in milliseconds (0 = disabled)."""
        try:
            seconds = int(QSettings().value("auto_save", 30, type=int))
        except (TypeError, ValueError):
            seconds = 30
        return max(0, seconds) * 1000

    def _applyAutosaveInterval(self):
        """Pick up a changed autosave interval from the settings dialog."""
        if self._autosave_timer is None:
            return
        self._autosave_timer.setInterval(self._autosave_interval_ms())
        if self._autosave_interval_ms() == 0:
            self._autosave_timer.stop()

    def _flushAutosave(self):
        """Persist pending edits now, if any."""
        self._autosave_timer.stop()
        if self.annotations_dirty:
            self.saveAnnotation(silent=True)

    def _afterShapeHistoryChange(self):
        """Refresh UI state after an undo/redo or bulk label deletion."""
        if not self.current_image_id:
            return
        self._markDirty()
        self.syncLabelsFromShapes()
        self.status_bar.setShapeCount(len(self.canvas.shapes))
