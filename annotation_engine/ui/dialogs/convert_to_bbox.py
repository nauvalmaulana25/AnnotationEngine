"""
AnnotationEngine Desktop - Convert Segments to Bounding Boxes Dialog
"""
from typing import Dict, List, Optional

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFrame, QHBoxLayout,
    QLabel, QPushButton, QScrollArea, QVBoxLayout, QWidget,
)

from annotation_engine.ui.canvas import AnnotationCanvas

# Image scopes, in the order they appear in the combo.
CONVERT_SCOPE_CURRENT = "current"
CONVERT_SCOPE_SHAPES = "shapes"
CONVERT_SCOPE_IMAGES = "images"
CONVERT_SCOPE_ALL = "all"

# Last chosen scope, so a repeat run does not need re-picking.
CONVERT_SCOPE_SETTING_KEY = "annotation/convert_scope"

# Height cap for the label checklist; projects can have many labels.
LABEL_LIST_MAX_HEIGHT = 130


class ConvertToBBoxDialog(QDialog):
    """Choose which segments to turn back into bounding boxes."""

    def __init__(
        self,
        parent=None,
        *,
        annotations: Optional[Dict[int, List[dict]]] = None,
        labels: Optional[List[str]] = None,
        current_image_id: Optional[int] = None,
        selected_image_ids: Optional[List[int]] = None,
        selected_shapes: Optional[List[dict]] = None,
        image_count: int = 0,
    ):
        super().__init__(parent)

        self.annotations = dict(annotations or {})
        self.labels = list(labels or [])
        self.current_image_id = current_image_id
        self.selected_image_ids = [
            int(i) for i in (selected_image_ids or [])
        ]
        self.selected_shapes = list(selected_shapes or [])
        self.image_count = int(image_count)

        self.setWindowTitle("Convert Segments to Bounding Boxes")
        self.setModal(True)
        self.setMinimumWidth(440)

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        intro = QLabel(
            "Replaces each segment with the smallest box that contains it. "
            "Points, lines and locked shapes are left alone."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        # ------------------------------------------------------------ scope
        layout.addWidget(QLabel("Convert:"))
        self.scope_combo = QComboBox()
        self.scope_combo.setToolTip(
            "Which images supply the segments to convert"
        )
        self._addScope(
            "Current image", CONVERT_SCOPE_CURRENT,
            bool(self.current_image_id),
        )
        self._addScope(
            f"Selected shapes ({len(self.selected_shapes)} on this image)",
            CONVERT_SCOPE_SHAPES,
            bool(self.current_image_id) and bool(self.selected_shapes),
        )
        self._addScope(
            f"Selected images ({len(self.selected_image_ids)})",
            CONVERT_SCOPE_IMAGES,
            bool(self.selected_image_ids),
        )
        self._addScope(
            f"All project images ({self.image_count})", CONVERT_SCOPE_ALL,
            self.image_count > 0,
        )
        self.scope_combo.currentIndexChanged.connect(self._updatePreview)
        layout.addWidget(self.scope_combo)

        # ----------------------------------------------------------- labels
        layout.addWidget(QLabel("Labels:"))
        self.label_boxes: Dict[str, QCheckBox] = {}
        container = QWidget()
        label_layout = QVBoxLayout(container)
        label_layout.setContentsMargins(0, 0, 0, 0)
        label_layout.setSpacing(2)
        for label in self.labels:
            box = QCheckBox(label)
            box.setChecked(True)
            box.stateChanged.connect(self._updatePreview)
            label_layout.addWidget(box)
            self.label_boxes[label] = box
        label_layout.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setMaximumHeight(LABEL_LIST_MAX_HEIGHT)
        scroll.setWidget(container)
        layout.addWidget(scroll)

        buttons_row = QHBoxLayout()
        buttons_row.setContentsMargins(0, 0, 0, 0)
        self.all_btn = QPushButton("All")
        self.all_btn.clicked.connect(lambda: self._setAllLabels(True))
        self.none_btn = QPushButton("None")
        self.none_btn.clicked.connect(lambda: self._setAllLabels(False))
        buttons_row.addWidget(self.all_btn)
        buttons_row.addWidget(self.none_btn)
        buttons_row.addStretch(1)
        self.label_summary = QLabel("")
        self.label_summary.setStyleSheet(
            "color: #6b7280; font-size: 12px;"
        )
        buttons_row.addWidget(self.label_summary)
        layout.addLayout(buttons_row)

        # ---------------------------------------------------------- preview
        self.preview_label = QLabel("")
        self.preview_label.setWordWrap(True)
        self.preview_label.setStyleSheet("color: #6b7280; font-size: 12px;")
        layout.addWidget(self.preview_label)

        # ---------------------------------------------------------- buttons
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel
        )
        self.buttons.button(QDialogButtonBox.Ok).setText("Convert")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)

        self._restoreScope()
        self._updatePreview()

    # ------------------------------------------------------------------
    # Scope helpers
    # ------------------------------------------------------------------
    def _addScope(self, text: str, value: str, enabled: bool):
        """Add a scope entry, keeping unavailable ones visible but disabled."""
        self.scope_combo.addItem(text, value)
        item_index = self.scope_combo.count() - 1
        model = self.scope_combo.model()
        item = model.item(item_index)
        if item is not None:
            item.setEnabled(enabled)

    def _firstEnabledScope(self) -> str:
        model = self.scope_combo.model()
        for index in range(self.scope_combo.count()):
            item = model.item(index)
            if item is not None and item.isEnabled():
                return self.scope_combo.itemData(index)
        return CONVERT_SCOPE_CURRENT

    def _restoreScope(self):
        """Select the remembered scope when it is available."""
        wanted = str(
            QSettings().value(CONVERT_SCOPE_SETTING_KEY, CONVERT_SCOPE_CURRENT)
        )
        model = self.scope_combo.model()
        for index in range(self.scope_combo.count()):
            if self.scope_combo.itemData(index) != wanted:
                continue
            item = model.item(index)
            if item is not None and item.isEnabled():
                self.scope_combo.setCurrentIndex(index)
                return
        # Remembered scope is unavailable: fall back to the first usable one.
        fallback = self._firstEnabledScope()
        for index in range(self.scope_combo.count()):
            if self.scope_combo.itemData(index) == fallback:
                self.scope_combo.setCurrentIndex(index)
                return

    def _setAllLabels(self, checked: bool):
        for box in self.label_boxes.values():
            box.setChecked(checked)
        self._updatePreview()

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------
    def scope(self) -> str:
        return self.scope_combo.currentData() or CONVERT_SCOPE_CURRENT

    def selectedLabels(self) -> List[str]:
        return [label for label, box in self.label_boxes.items()
                if box.isChecked()]

    def imageIds(self) -> List[int]:
        """Images this run will touch, given the chosen scope."""
        scope = self.scope()
        if scope in (CONVERT_SCOPE_CURRENT, CONVERT_SCOPE_SHAPES):
            return [self.current_image_id] if self.current_image_id else []
        if scope == CONVERT_SCOPE_IMAGES:
            return list(self.selected_image_ids)
        return list(self.annotations.keys())

    # ------------------------------------------------------------------
    # Preview
    # ------------------------------------------------------------------
    def counts(self) -> tuple:
        """Return ``(convertible, skipped, images_touched)``."""
        labels = set(self.selectedLabels())
        if not labels:
            return (0, 0, 0)

        total_convertible = 0
        total_skipped = 0
        touched = 0

        if self.scope() == CONVERT_SCOPE_SHAPES:
            convertible, skipped = AnnotationCanvas.countConvertibleShapeDicts(
                self.selected_shapes, "rectangle", labels
            )
            return (convertible, skipped, 1 if convertible else 0)

        for image_id in self.imageIds():
            shapes = self.annotations.get(image_id) or []
            convertible, skipped = AnnotationCanvas.countConvertibleShapeDicts(
                shapes, "rectangle", labels
            )
            total_convertible += convertible
            total_skipped += skipped
            if convertible:
                touched += 1
        return (total_convertible, total_skipped, touched)

    def _updatePreview(self, *args):
        chosen = len(self.selectedLabels())
        if self.label_boxes:
            self.label_summary.setText(
                f"{chosen} of {len(self.label_boxes)} label(s) selected"
            )
        else:
            self.label_summary.setText("No labels in this project yet")

        convertible, skipped, touched = self.counts()
        if convertible:
            text = (
                f"Will convert {convertible} shape(s) in {touched} image(s)."
            )
        else:
            text = "Nothing to convert with the current scope and labels."
        if skipped:
            text += (
                f" {skipped} shape(s) skipped (points, lines or locked)."
            )
        self.preview_label.setText(text)

        ok_button = self.buttons.button(QDialogButtonBox.Ok)
        ok_button.setEnabled(convertible > 0)

    # ------------------------------------------------------------------
    # Result
    # ------------------------------------------------------------------
    def accept(self):
        # Remember the scope for the next run before closing.
        QSettings().setValue(CONVERT_SCOPE_SETTING_KEY, self.scope())
        super().accept()
