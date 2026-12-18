"""MobileSAM tab: segment boxes that already exist in an image."""

from typing import List
from PySide6.QtWidgets import (
    QVBoxLayout, QFormLayout, QLabel, QPushButton, QComboBox, QDoubleSpinBox,
    QWidget, QCheckBox, QMessageBox, QFrame, QScrollArea,
)
from annotation_engine.services.model_manager import mobile_sam_status
from annotation_engine.ui.theme import set_role
from .common import (
    BOX_SOURCE_ALL, BOX_SOURCE_EXISTING, BOX_SOURCE_SELECTED,
    LABEL_LIST_MAX_HEIGHT,
)


class MobileSamTabMixin:

    def buildMobileSamTab(self, tabs):
        """Build the MobileSAM page and register it."""
        # MobileSAM tab
        sam_tab = QWidget()
        sam_layout = QFormLayout(sam_tab)
        
        self.sam_source = QComboBox()
        self.sam_source.addItem("Boxes in the current image", BOX_SOURCE_EXISTING)
        self._addScopeItem(
            self.sam_source,
            f"Boxes in selected images ({len(self.selected_images)})",
            BOX_SOURCE_SELECTED,
            bool(self.selected_images),
        )
        self.sam_source.addItem(self._allImagesText(), BOX_SOURCE_ALL)
        self.sam_source.setToolTip(
            "Which images supply the box prompts that MobileSAM segments"
        )
        sam_layout.addRow("Source:", self.sam_source)
        
        # The labels decide which boxes are used as prompts, and the resulting
        # masks inherit them. A checklist allows segmenting several classes in
        # one run; ticking everything is the equivalent of "all labels".
        self.sam_label_boxes = {}
        self.sam_label_container = QWidget()
        self.sam_label_layout = QVBoxLayout(self.sam_label_container)
        self.sam_label_layout.setContentsMargins(0, 0, 0, 0)
        self.sam_label_layout.setSpacing(2)

        self.sam_label_scroll = QScrollArea()
        self.sam_label_scroll.setWidgetResizable(True)
        self.sam_label_scroll.setFrameShape(QFrame.NoFrame)
        self.sam_label_scroll.setMaximumHeight(LABEL_LIST_MAX_HEIGHT)
        self.sam_label_scroll.setWidget(self.sam_label_container)

        self.sam_label_summary = QLabel("")
        set_role(self.sam_label_summary, "muted")

        sam_layout.addRow("Labels:", self.sam_label_scroll)
        sam_layout.addRow("", self.sam_label_summary)
        self.setLabels(self.labels)
        
        # This is a mask-confidence floor, not an IoU threshold: masks scoring
        # below it are skipped. 0.25 matches Ultralytics' own default, so a box
        # that Ultralytics would drop is also reported as skipped here.
        self.sam_iou = QDoubleSpinBox()
        self.sam_iou.setRange(0.0, 1.0)
        self.sam_iou.setValue(0.25)
        self.sam_iou.setSingleStep(0.05)
        self.sam_iou.setToolTip(
            "Masks whose confidence is below this value are skipped. "
            "Lower it to segment weak or ambiguous boxes."
        )
        sam_layout.addRow("Min mask confidence:", self.sam_iou)
        
        # A bbox exists only to prompt the model; once the mask exists it is
        # redundant. Only rectangles are removed, since a hand-drawn polygon
        # may carry detail the mask does not reproduce.
        self.sam_remove_boxes = QCheckBox(
            "Remove source boxes after segmentation"
        )
        self.sam_remove_boxes.setChecked(True)
        self.sam_remove_boxes.setToolTip(
            "Delete the rectangle prompts once their masks exist. Undoable on "
            "the current image only."
        )
        sam_layout.addRow("", self.sam_remove_boxes)
        
        self.sam_model_label = QLabel("")
        sam_layout.addRow("Model:", self.sam_model_label)
        
        self.sam_model_path_label = QLabel("")
        set_role(self.sam_model_path_label, "muted")
        self.sam_model_path_label.setWordWrap(True)
        sam_layout.addRow("", self.sam_model_path_label)
        
        self.sam_download_btn = QPushButton("Download MobileSAM model (39 MB)")
        self.sam_download_btn.setToolTip(
            "Fetch the checkpoint into the application models folder"
        )
        self.sam_download_btn.clicked.connect(self.downloadMobileSAM)
        sam_layout.addRow("", self.sam_download_btn)
        
        self.sam_btn = QPushButton("Run MobileSAM")
        self.sam_btn.clicked.connect(self._emitMobileSAM)
        sam_layout.addRow(self.sam_btn)
        
        tabs.addTab(sam_tab, "MobileSAM")


    def setLabels(self, labels: List[str]):
        """Rebuild the label checklist, keeping existing ticks where possible.

        A label the user has not seen before starts checked, so newly imported
        labels are included without an explicit "all labels" entry.
        """
        self.labels = list(labels or [])
        known = getattr(self, "sam_label_boxes", {}) or {}
        previously = {label for label, box in known.items() if box.isChecked()}

        # Drop the old rows before rebuilding.
        while self.sam_label_layout.count():
            item = self.sam_label_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self.sam_label_boxes = {}

        for label in self.labels:
            box = QCheckBox(label)
            # Known labels keep their tick; brand-new ones start selected.
            box.setChecked(label in previously if label in known else True)
            box.stateChanged.connect(self._updateLabelSummary)
            self.sam_label_layout.addWidget(box)
            self.sam_label_boxes[label] = box

        self.sam_label_layout.addStretch(1)
        self._updateLabelSummary()

    def selectedLabels(self) -> List[str]:
        """Labels currently ticked in the checklist."""
        boxes = getattr(self, "sam_label_boxes", {}) or {}
        return [label for label, box in boxes.items() if box.isChecked()]

    def _updateLabelSummary(self):
        """Show how many labels are selected next to the checklist."""
        boxes = getattr(self, "sam_label_boxes", {}) or {}
        if not boxes:
            self.sam_label_summary.setText("No labels in this project yet")
            return
        chosen = len(self.selectedLabels())
        self.sam_label_summary.setText(
            f"{chosen} of {len(boxes)} label(s) selected"
        )

    def refreshModelStatus(self):
        """Show whether the MobileSAM checkpoint is available locally."""
        if self._isRemoteMode():
            self.sam_model_label.setText("Runs on the remote GPU")
            set_role(self.sam_model_label, "success")
            self.sam_model_path_label.setText(
                "The remote worker loads MobileSAM; no local checkpoint is "
                "needed."
            )
            self.sam_download_btn.setVisible(False)
            if hasattr(self, "prompt_obb_status"):
                self.refreshPromptObbStatus()
            return

        status = mobile_sam_status()
        if status['present']:
            size_mb = status['size'] / (1024 * 1024)
            self.sam_model_label.setText(
                f"Model ready ({size_mb:.0f} MB)"
            )
            set_role(self.sam_model_label, "success")
            self.sam_model_path_label.setText(str(status['path']))
            self.sam_download_btn.setVisible(False)
        else:
            self.sam_model_label.setText("Model not downloaded")
            set_role(self.sam_model_label, "warning")
            self.sam_model_path_label.setText(
                f"Will be saved to: {status['path']}"
            )
            self.sam_download_btn.setVisible(True)
        # The Prompt OBB tab shows the same checkpoint state.
        if hasattr(self, "prompt_obb_status"):
            self.refreshPromptObbStatus()

    def _emitMobileSAM(self):
        """Collect the MobileSAM options and ask the window to run them."""
        if self._warnRemoteUrlMissing("MobileSAM"):
            return
        if not self._isRemoteMode() and not self.sam_model_present():
            reply = QMessageBox.question(
                self, "MobileSAM Model Missing",
                "The MobileSAM model is not downloaded yet.\n"
                "Download it now (about 39 MB)?",
                QMessageBox.Yes | QMessageBox.No
            )
            if reply != QMessageBox.Yes:
                return
            self.downloadMobileSAM.emit()
            return
        
        self.runMobileSAM.emit(self._payload({
            'source': self.sam_source.currentData(),
            'labels': self.selectedLabels(),
            'iou_threshold': self.sam_iou.value(),
            'remove_boxes': self.sam_remove_boxes.isChecked(),
            'image_ids': self.selected_images
        }))

    def sam_model_present(self) -> bool:
        """Whether the checkpoint is available locally."""
        return bool(mobile_sam_status()['present'])

    def setMobileSamRunning(self, running: bool):
        """Disable the MobileSAM controls while a run is in flight."""
        self.sam_btn.setEnabled(not running)
        self.sam_source.setEnabled(not running)
        self.sam_label_scroll.setEnabled(not running)
