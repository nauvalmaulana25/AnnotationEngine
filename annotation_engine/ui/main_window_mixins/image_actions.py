"""Bulk actions on the images selected in the sidebar grid."""

from pathlib import Path

from PySide6.QtWidgets import QMessageBox

from annotation_engine.core.database import (
    delete_image, get_image, get_project, get_project_backup, set_image_split,
)
from annotation_engine.core.image_store import is_db_image


class ImageActionsMixin:

    def _selectedOrGivenImageIds(self, image_ids=None):
        """The ids to act on: an explicit list, else the grid selection."""
        ids = []
        for value in image_ids or []:
            try:
                ids.append(int(value))
            except (TypeError, ValueError):
                continue
        if ids:
            return ids
        return list(self.sidebar.getSelectedImageIds())

    def reassignSplitForImages(self, image_ids=None, split=None):
        """Assign (or clear) the split of the given/selected images."""
        ids = self._selectedOrGivenImageIds(image_ids)
        if not ids:
            return
        value = split if split in ('train', 'val', 'test') else None
        changed = sum(
            1 for image_id in ids if set_image_split(image_id, value)
        )
        # Update the rows in place: a full grid reload would clear the
        # selection and the cached thumbnails for a one-field change.
        self.sidebar.updateImageField(ids, 'split', value)
        label = value or "unassigned"
        self.status_bar.showMessage(
            f"{changed} image(s) assigned to {label}", 4000
        )

    def filterImagesByLabel(self, label, minimum=2):
        """Show images where ``label`` appears at least ``minimum`` times."""
        if not label:
            return
        self.sidebar.image_grid.applyLabelDuplicateFilter(label, minimum)
        self.status_bar.showMessage(
            f"Showing images with ≥{minimum} '{label}'", 4000
        )

    def deleteSelectedImages(self, image_ids=None):
        """Delete the given/selected images and their annotations."""
        ids = self._selectedOrGivenImageIds(image_ids)
        if not ids or not self.current_project_id:
            return

        reply = QMessageBox.question(
            self, "Delete Images",
            f"Delete {len(ids)} image(s) and their annotations?\n\n"
            "This cannot be undone.",
            QMessageBox.Yes | QMessageBox.Cancel,
            QMessageBox.Cancel,
        )
        if reply != QMessageBox.Yes:
            return

        project = get_project(self.current_project_id)
        backup_on = get_project_backup(self.current_project_id)
        labels_dir = (
            Path(project['base_path']) / 'labels'
            if project and backup_on else None
        )

        open_image_deleted = False
        deleted = 0
        for image_id in ids:
            image = get_image(image_id)
            if not image:
                continue
            # Remove the mirrored label file only for file-backed images: a
            # database-backed image has no mirror, and backup-off projects
            # keep labels in the database only.
            if labels_dir is not None and not is_db_image(image):
                stem = Path(image.get('filename') or '').stem
                if stem:
                    try:
                        (labels_dir / f"{stem}.json").unlink()
                    except OSError:
                        pass
            if delete_image(image_id):
                deleted += 1
                if image_id == self.current_image_id:
                    open_image_deleted = True

        if open_image_deleted:
            # The open image is gone: clear the canvas rather than leave a
            # dangling current_image_id for autosave/navigation to follow.
            self._autosave_timer.stop()
            self.current_image_id = None
            self.canvas.clear()
            self._label_counts = {}
            self.annotations_dirty = False
            self.syncLabelsFromShapes()
            self._updateWindowTitle(None)

        self.refreshImageGrid()
        self._updateEmptyProjectBanner()
        self.status_bar.showMessage(f"{deleted} image(s) deleted", 5000)
