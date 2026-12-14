"""Keeping the label list and the canvas in step."""

from typing import List
from PySide6.QtWidgets import QMessageBox
from annotation_engine.core.database import (
    save_project_labels, rename_label_in_project, label_in_use,
)
from annotation_engine.ui.dialogs.rename_label import RenameLabelDialog


class LabelsMixin:

    # Annotation handling
    def syncLabelsFromShapes(self):
        """Add any shape labels to the label list and refresh their counts."""
        shapes = self.canvas.getShapesData() if self.canvas else []
        previous_counts = dict(self._label_counts)
        self.label_list.syncFromShapes(shapes)

        counts: dict = {}
        for shape in shapes:
            label = shape.get('label') or ''
            if label:
                counts[label] = counts.get(label, 0) + 1
        self._label_counts = counts

        # A label whose last shape just disappeared is clutter: drop it, but
        # only when no other image still uses it.
        vacated = [
            label
            for label, before in previous_counts.items()
            if before > 0 and counts.get(label, 0) == 0
        ]
        if vacated:
            self._pruneVacatedLabels(vacated)

        self.canvas.setLabelColors(self.label_list.getLabelColors())
        self.canvas.applyLabelVisibilities(
            {
                label: bool(data.get('visible', True))
                for label, data in self.label_list.labels.items()
            }
        )
        self.status_bar.setShapeCount(len(shapes))
        self._pushGridLabelMeta()

    def _pruneVacatedLabels(self, labels: List[str]):
        """Remove label categories that no shape in any image uses anymore."""
        if not self.current_project_id:
            return
        for label in labels:
            if label not in self.label_list.labels:
                continue
            if self.label_list.labelCount(label) > 0:
                continue
            if label_in_use(
                self.current_project_id,
                label,
                exclude_image_id=self.current_image_id,
            ):
                continue
            self.label_list.removeLabel(label)

    def onShapeCreated(self, shape_data: dict):
        self._markDirty()
        self.syncLabelsFromShapes()
        self._maybeAutoSegment(shape_data)

    def onShapeModified(self, shape_data: dict):
        self._markDirty()
        self.syncLabelsFromShapes()

    def onShapeDeleted(self, shape_index: int):
        self._markDirty()
        self.syncLabelsFromShapes()

    def onCanvasSelectionChanged(self, selected_indices: List[int]):
        shapes = self.canvas.getShapesData() if self.canvas else []
        selected_labels = [
            shapes[i].get('label')
            for i in selected_indices
            if 0 <= i < len(shapes) and shapes[i].get('label')
        ]
        self.label_list.setSelectedLabels(selected_labels)
        self.status_bar.setShapeCount(len(shapes))
        self.toolbar.setDeleteEnabled(bool(selected_indices))
        self._refreshConvertToBBoxState()

    def onLabelSelected(self, label: str):
        self.canvas.setSelectedLabel(label)

    def onLabelVisibilityChanged(self, label: str, visible: bool):
        self.canvas.setLabelVisibility(label, visible)
        self._pushGridLabelMeta()

    def onLabelColorChanged(self, label: str, color: str):
        self.canvas.setLabelColors(self.label_list.getLabelColors())
        self._pushGridLabelMeta()

    def onCanvasMouseMoved(self, pos):
        self.status_bar.setCoordinates(pos.x(), pos.y())

    def onCanvasShapesChanged(self):
        """Refresh the UI after a canvas-initiated shape edit."""
        if self.current_image_id:
            self._afterShapeHistoryChange()
        else:
            self.syncLabelsFromShapes()
        self._refreshConvertToBBoxState()

    def _saveProjectLabels(self):
        """Persist the current label metadata for the active project."""
        if self._suspend_label_persistence or not self.current_project_id:
            return
        save_project_labels(
            self.current_project_id, self.label_list.getLabelState()
        )

    def onLabelRename(self, old_label: str):
        """Rename a label category, optionally across the whole project."""
        dialog = RenameLabelDialog(
            self,
            old_label=old_label,
            existing_labels=self.label_list.getLabels(),
            allow_scope=True,
            has_current_image=bool(self.current_image_id),
        )
        if not dialog.exec():
            return

        new_label = dialog.newLabel()
        if not new_label or new_label == old_label:
            return

        scope = dialog.scope()
        target_exists = new_label in self.label_list.getLabels()
        old_color = self.label_list.labelColor(old_label)

        # Does another image still need the old category? Renaming only this
        # image must not take the category (and its color) away from them.
        old_used_elsewhere = bool(
            self.current_project_id
            and label_in_use(
                self.current_project_id,
                old_label,
                exclude_image_id=self.current_image_id,
            )
        )

        # Register the new label first so the shape refresh that follows reuses
        # the intended color instead of a palette fallback.
        if not target_exists:
            self.label_list.addLabel(new_label, color=old_color)

        if scope == "project" and self.current_project_id:
            rename_label_in_project(
                self.current_project_id, old_label, new_label
            )
            self.canvas.renameLabelCategory(old_label, new_label)
            self.label_list.renameLabel(old_label, new_label)
        else:
            if self.current_image_id:
                self.canvas.renameLabelCategory(old_label, new_label)
            if not old_used_elsewhere:
                self.label_list.renameLabel(old_label, new_label)

        self._saveProjectLabels()
        self.syncLabelsFromShapes()

    def onLabelSelectShapes(self, label: str):
        self.canvas.selectShapesByLabel(label)

    def onLabelRotateObb(self, label: str, degrees: int):
        """Turn a label's oriented-box arrows; the rectangle stays put."""
        if not label or not self.canvas:
            return
        count = self.canvas.rotateObbDirectionByLabel(label, degrees)
        if not count:
            self.status_bar.showMessage(
                f"{label}: no oriented boxes to rotate", 3000
            )
            return
        self._afterShapeHistoryChange()
        arrow = "clockwise" if degrees > 0 else "anticlockwise"
        self.status_bar.showMessage(
            f"{label}: turned {count} box arrow(s) {arrow} 90°", 4000
        )

    def _selectCanvasShape(self, index: int) -> bool:
        """Select one shape by index; False when it no longer exists."""
        if not self.canvas or not (0 <= index < len(self.canvas.shapes)):
            return False
        try:
            self.canvas.select_shapes(shapes=[self.canvas.shapes[index]])
        except (AttributeError, TypeError):
            self.canvas.selected_shapes = [self.canvas.shapes[index]]
        self.canvas.update()
        return True

    def onInstanceClicked(self, index: int):
        """Select a single shape instance (a layer of a label) on the canvas."""
        self._selectCanvasShape(index)

    def onInstanceDelete(self, index: int):
        """Delete a single shape instance (a layer of a label)."""
        if not self._selectCanvasShape(index):
            return
        self.canvas.deleteSelected()

    def onInstanceRename(self, index: int):
        """Rename the label of one layer, leaving its siblings untouched."""
        if not self._selectCanvasShape(index):
            return
        shape = self.canvas.shapes[index]
        old_label = getattr(shape, 'label', '') or ''
        dialog = RenameLabelDialog(
            self,
            old_label=old_label,
            existing_labels=self.label_list.getLabels(),
            allow_scope=False,
            title="Rename Shape Label",
        )
        if not dialog.exec():
            return
        new_label = dialog.newLabel()
        if not new_label or new_label == old_label:
            return
        # Renaming to a label used elsewhere merges into it, exactly like the
        # category-wide rename does.
        self.canvas.renameSelectedShapesLabel(new_label)

    def onInstanceDuplicate(self, index: int):
        """Duplicate one layer."""
        if self._selectCanvasShape(index):
            self.canvas.duplicateSelectedShapes()

    def onInstanceCopy(self, index: int):
        """Copy one layer to the canvas clipboard."""
        if not self._selectCanvasShape(index):
            return
        count = self.canvas.copySelectedShapes()
        if count:
            self.status_bar.showMessage(f"Copied {count} shape(s)", 3000)

    def onInstanceConvert(self, index: int, target: str):
        """Convert one layer to another shape type."""
        if not self._selectCanvasShape(index):
            return
        if self.canvas.convertSelectedShapes(target):
            name = "bounding box" if target == 'rectangle' else target
            self.status_bar.showMessage(f"Converted to {name}", 4000)

    def onInstanceReorder(self, index: int, where: str):
        """Move one layer to the front or back of the stack."""
        if not self._selectCanvasShape(index):
            return
        to_front = where == 'front'
        if self.canvas.reorderSelectedShapes(to_front=to_front):
            self.status_bar.showMessage(
                "Moved layer to front" if to_front else "Moved layer to back",
                3000,
            )

    def onLabelDeleteShapes(self, label: str):
        if self.canvas.deleteShapesByLabel(label):
            self.label_list.removeLabel(label)
            self._afterShapeHistoryChange()

    def onLabelRemove(self, label: str):
        count = self.label_list.labelCount(label)
        if count > 0:
            reply = QMessageBox.question(
                self, "Remove Label",
                f"'{label}' is used by {count} shape(s).\n"
                "Delete those shapes and remove the label?",
                QMessageBox.Yes | QMessageBox.Cancel,
            )
            if reply != QMessageBox.Yes:
                return
            if not self.canvas.deleteShapesByLabel(label):
                return
        self.label_list.removeLabel(label)
        self._afterShapeHistoryChange()

    def onZoomChanged(self, zoom: float):
        self.zoom_widget.setZoom(zoom)
        self.status_bar.setZoom(zoom)
