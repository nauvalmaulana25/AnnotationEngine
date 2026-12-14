"""Selecting, loading and stepping through images."""

import os
from typing import Optional, List
from PySide6.QtWidgets import (
    QApplication, QMessageBox, QLineEdit, QTextEdit, QPlainTextEdit,
    QAbstractSpinBox, QComboBox, QAbstractItemView,
)
from PySide6.QtCore import Qt, QEvent
from annotation_engine.config import APP_NAME, APP_VERSION
from annotation_engine.core.database import (
    get_project, get_image, get_annotation, set_last_image_id,
)


class NavigationMixin:

    # Image management
    def onImageSelected(self, image_id: int):
        """Handle image selection from sidebar."""
        self.loadImage(image_id)

    def onImageDoubleClicked(self, image_id: int):
        """Handle image double-click."""
        self.loadImage(image_id)

    def onSelectionChanged(self, image_ids: List[int]):
        """Handle multi-selection change."""
        self.toolbar.setSelectionCount(len(image_ids))

    def setSelectImagesMode(self, enabled: bool):
        """Toggle click-to-select on the image grid."""
        self.sidebar.setSelectMode(enabled)
        if enabled:
            self.status_bar.showMessage(
                "Select images: click to add or remove, double-click to open",
                5000,
            )
        else:
            self.status_bar.showMessage("Select images off", 3000)

    def loadImage(self, image_id: int):
        """Load image into canvas."""
        if self.current_image_id == image_id:
            return
        
        # Persist pending edits before the canvas switches images; otherwise a
        # queued autosave would write the old shapes into the new image.
        if self.annotations_dirty and self.current_image_id:
            self._autosave_timer.stop()
            self.saveAnnotation(silent=True)
        
        image = get_image(image_id)
        if not image:
            return
        
        image_path = self.ensure_local_image(image)
        if not image_path or not os.path.exists(image_path):
            _project = get_project(self.current_project_id)
            _remote = bool(_project and _project.get('remote_host'))
            QMessageBox.warning(
                self, "Error",
                "The image could not be loaded"
                + (" (remote fetch failed)." if _remote else "."),
            )
            return
        
        if self.canvas.loadImage(image_path):
            self.current_image_id = image_id
            
            # Load existing annotation
            annotation = get_annotation(image_id)
            shapes = annotation['data'].get('shapes', []) if annotation else []
            self.canvas.loadShapes(shapes)
            # Switching images is not a label edit: start the count baseline
            # fresh so the new image never prunes labels from the old one.
            self._label_counts = {}
            self.syncLabelsFromShapes()
            self.status_bar.setShapeCount(len(self.canvas.shapes))
            
            self.annotations_dirty = False
            self.imageSelected.emit(image_id)
            self.status_bar.setImage(image)
            self._updateWindowTitle(image_id)
            # Remember where the user left off so reopening the project lands
            # on the same image.
            set_last_image_id(self.current_project_id, image_id)
            self.sidebar.setLastSeen(image_id)
            self.sidebar.revealImage(image_id)
            # Focus the canvas so drawing and arrow-key nudging work straight
            # away, without needing a click on the image first.
            self.canvas.setFocus(Qt.FocusReason.OtherFocusReason)
        else:
            QMessageBox.warning(self, "Error", "Failed to load image.")

    def _imageIndex(self, image_id: int) -> Optional[tuple]:
        """Return (index, total) for an image, or None when not found."""
        for i, image in enumerate(self._project_images, start=1):
            if image['id'] == image_id:
                return (i, len(self._project_images))
        return None

    def _updateWindowTitle(self, image_id: Optional[int] = None):
        """Refresh the title bar with the current image index, e.g. '2/98'."""
        if not self.current_project_id:
            self.setWindowTitle(f"{APP_NAME} v{APP_VERSION}")
            return
        project = get_project(self.current_project_id)
        name = project['name'] if project else ""
        position = self._imageIndex(image_id) if image_id is not None else None
        if position:
            index, total = position
            self.setWindowTitle(
                f"{APP_NAME} v{APP_VERSION} - {name} - {index}/{total}"
            )
        else:
            self.setWindowTitle(f"{APP_NAME} v{APP_VERSION} - {name}")

    def navigateImage(self, step: int):
        """Open the previous/next image in the grid's visible order.

        Three states matter, and they are easy to conflate:

        * nothing open yet -> step opens the first (or last) visible image;
        * the open image is visible -> step moves through the visible set;
        * the open image is *hidden* by a filter (e.g. "Has labels" while an
          unlabelled image is open) -> step must continue from that image's
          place in the full project order and land on the nearest visible
          image in that direction. Without this, both arrows fell through to
          the "nothing open" branch, so Right jumped to the first image while
          Left jumped to the last.
        """
        if not self.current_project_id or not step:
            return
        ids = self.sidebar.visibleImageIds()
        if not ids:
            return

        if self.current_image_id in ids:
            index = ids.index(self.current_image_id) + step
        elif self.current_image_id is None:
            # Nothing open yet: step opens the first (or last) image.
            index = 0 if step > 0 else len(ids) - 1
        else:
            # The open image exists but the active filter hides it. Walk the
            # unfiltered project order from its position until a visible image
            # turns up, mirroring the clamping of the in-set case.
            order = [image['id'] for image in self._project_images]
            if self.current_image_id not in order:
                index = 0 if step > 0 else len(ids) - 1
            else:
                visible = set(ids)
                position = order.index(self.current_image_id)
                while True:
                    position += step
                    if not 0 <= position < len(order):
                        return
                    if order[position] in visible:
                        break
                index = ids.index(order[position])

        if not 0 <= index < len(ids):
            return
        self.loadImage(ids[index])

    # ------------------------------------------------------------------
    # Image navigation
    # ------------------------------------------------------------------
    def eventFilter(self, obj, event):
        """Let Left/Right switch images when nothing is selected.

        Installed on the QApplication rather than the canvas: Qt only delivers
        key events to the focused widget, and the canvas is not focused until
        the user clicks it. Filtering at application level keeps navigation
        working wherever focus happens to be, while the guards below leave the
        keys alone in widgets that need them.
        """
        if event.type() == QEvent.Type.KeyPress:
            if event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right):
                if event.modifiers() not in (
                    Qt.KeyboardModifier.NoModifier,
                    Qt.KeyboardModifier.KeypadModifier,
                ):
                    return super().eventFilter(obj, event)
                # Check the focused widget, not `obj`: an unhandled key
                # propagates up the parent chain, so `obj` can be an ancestor
                # even though the key was pressed in a combo or text field.
                target = QApplication.focusWidget() or obj
                if self._widgetNeedsArrowKeys(target):
                    return super().eventFilter(obj, event)
                if QApplication.activeModalWidget() is not None:
                    return super().eventFilter(obj, event)
                if self._canvasAllowsArrowNavigation():
                    step = -1 if event.key() == Qt.Key.Key_Left else 1
                    self.navigateImage(step)
                    return True
        return super().eventFilter(obj, event)

    def _widgetNeedsArrowKeys(self, widget) -> bool:
        """Whether a focused widget uses the arrow keys itself.

        Text entry needs them for the caret, spin boxes and combos to change
        value, and item views to move their selection. The image grid is the
        deliberate exception: arrowing through it should open the image.
        """
        if isinstance(
            widget, (QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox, QComboBox)
        ):
            return True
        if isinstance(widget, QAbstractItemView):
            grid_view = getattr(getattr(self, "sidebar", None), "image_grid", None)
            return widget is not getattr(grid_view, "list_view", None)
        return False

    def _canvasAllowsArrowNavigation(self) -> bool:
        """Whether arrow keys should switch images instead of nudging."""
        if not self.current_project_id:
            return False
        if getattr(self.canvas, "is_drawing", False):
            return False
        selected = getattr(self.canvas, "selected_shapes", None) or []
        return not selected
