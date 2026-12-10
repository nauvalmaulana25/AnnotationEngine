"""
AnnotationEngine Desktop - Auto Annotate Dialog
"""
import os
from pathlib import Path
from typing import List, Optional

from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QFormLayout, QLabel,
    QLineEdit, QPushButton, QComboBox, QDoubleSpinBox,
    QTabWidget, QWidget, QProgressBar, QHBoxLayout,
    QSpinBox, QCheckBox, QMessageBox, QFrame, QScrollArea,
    QFileDialog, QListWidget, QListWidgetItem, QAbstractItemView,
    QStyle, QStyleOptionViewItem
)
from PySide6.QtCore import Qt, QSettings, Signal, Slot

from annotation_engine.services.device import (
    DEVICE_AUTO,
    describe_device,
    list_devices,
    resolve_device,
)
from annotation_engine.services.model_manager import (
    YOLO_PRESET_SIZES,
    YOLO_PRESET_URLS,
    list_yolo_models,
    list_yoloe_models,
    mobile_sam_status,
    yolo_model_path,
    yoloe_model_status,
    yoloe_text_encoder_status,
    yoloe_text_variant,
)
from annotation_engine.services.grounding_dino import grounding_dino_mode
from annotation_engine.services.keypoint_references import (
    detect_keypoint_pairs,
    objects_for_prompts,
    objects_with_keypoints,
    reference_summary,
)

# Box sources offered on the MobileSAM tab.
BOX_SOURCE_EXISTING = "existing"
BOX_SOURCE_SELECTED = "selected"
BOX_SOURCE_ALL = "all"

# Image scope offered on the YOLO tab.
YOLO_SCOPE_CURRENT = "current"
YOLO_SCOPE_SELECTED = "selected"
YOLO_SCOPE_ALL = "all"

# YOLO-E can return masks (its strength) or plain boxes.
YOLOE_OUTPUT_POLYGON = "polygon"
YOLOE_OUTPUT_RECTANGLE = "rectangle"

# Height cap for the label checklist; projects can have many labels.
LABEL_LIST_MAX_HEIGHT = 130

# Bounds for the reference picker.  A row is ~48 px once the QSS item padding
# and margin are applied, so 150 px keeps three rows visible before the list
# scrolls.  Without a floor the list was the only flexible widget in the form
# and absorbed the whole height shortfall, collapsing to a single row.
REFERENCE_LIST_MIN_HEIGHT = 150
REFERENCE_LIST_MAX_HEIGHT = 290

# Settings key holding the last chosen inference device.
DEVICE_SETTING_KEY = "auto_annotate/device"
# Last chosen image scope for the keypoint tab.
KEYPOINT_SCOPE_SETTING_KEY = "auto_annotate/keypoint_scope"
# Ticked reference images, per project, for the keypoint and YOLO-E tabs.
KEYPOINT_REFERENCES_SETTING_KEY = "auto_annotate/keypoint_references/{project_id}"
YOLOE_REFERENCES_SETTING_KEY = "auto_annotate/yoloe_references/{project_id}"
# Whether mirrored keypoint labels (left_eye/right_eye) are assigned by side.
KEYPOINT_PAIRS_SETTING_KEY = "auto_annotate/keypoint_pairs/{project_id}"


def reference_label(candidate: dict) -> str:
    """Row text for a reference image: name plus readiness."""
    name = candidate.get("filename") or str(candidate.get("image_id"))
    return f"{name} — {reference_summary(candidate)}"


def reference_filter_button(text: str, slot) -> QPushButton:
    """A bulk-select button sized to its own label.

    These were capped at 64 px, but ``QPushButton`` adds 16 px of padding on
    each side plus a 1 px border, so the cap clipped the wider labels
    ("Objects", "Points", "Ready") at both ends: the button centres its text
    and paints the overflow off either edge.
    """
    button = QPushButton(text)
    button.clicked.connect(slot)
    return button


def scrollable_page(page: QWidget) -> QScrollArea:
    """Wrap a tall form page so it scrolls instead of dictating the height.

    A tab full of fixed-height controls otherwise sets the dialog's minimum
    height above the screen, and the flexible widgets inside it — the
    reference list — absorb the whole shortfall and collapse to one row.
    """
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.NoFrame)
    scroll.setWidget(page)
    return scroll


def load_reference_ids(key: str) -> List[int]:
    """Read a comma-separated image-id list from ``QSettings``."""
    if not key:
        return []
    raw = QSettings().value(key, "")
    if raw in (None, ""):
        return []
    values = raw if isinstance(raw, (list, tuple)) else str(raw).split(",")
    image_ids = []
    for value in values:
        try:
            image_ids.append(int(str(value).strip()))
        except (TypeError, ValueError):
            continue
    return image_ids


def store_reference_ids(key: str, image_ids: List[int]) -> None:
    """Persist the ticked reference ids for the next dialog open."""
    if not key:
        return
    QSettings().setValue(key, ",".join(str(int(i)) for i in image_ids))


class ReferenceListWidget(QListWidget):
    """Checkable list of reference images shared by the YOLO-E and keypoint tabs.

    The checkbox decides whether an image feeds the model, while the current
    row decides which image "Annotate…" opens.  Keeping the two separate is
    what makes few-shot usable: several images can be ticked, but only one is
    highlighted for editing.
    """

    checkedChanged = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._candidates = {}
        self.setMinimumWidth(320)
        self.setMinimumHeight(REFERENCE_LIST_MIN_HEIGHT)
        self.setMaximumHeight(REFERENCE_LIST_MAX_HEIGHT)
        self.setUniformItemSizes(True)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setToolTip(
            "Tick every image to use as a reference. Click a row to highlight "
            "it for Annotate…"
        )
        self.itemChanged.connect(self._onItemChanged)

    def _onItemChanged(self, _item):
        self.checkedChanged.emit()

    def mouseReleaseEvent(self, event):
        """Toggle a row's checkbox when the click misses the tiny indicator."""
        item = self.itemAt(event.position().toPoint())
        if item is not None:
            option = QStyleOptionViewItem()
            option.initFrom(self)
            option.rect = self.visualItemRect(item)
            option.features |= (
                QStyleOptionViewItem.ViewItemFeature.HasCheckIndicator
            )
            indicator = self.style().subElementRect(
                QStyle.SubElement.SE_ItemViewItemCheckIndicator, option, self
            )
            if not indicator.contains(event.position().toPoint()):
                item.setCheckState(
                    Qt.CheckState.Unchecked
                    if item.checkState() == Qt.CheckState.Checked
                    else Qt.CheckState.Checked
                )
        super().mouseReleaseEvent(event)

    def setCandidates(self, candidates, checked_ids=None):
        """Rebuild the list; keep the previous ticks unless told otherwise."""
        previous = self.checkedIds()
        wanted = set(previous if checked_ids is None else checked_ids)
        self._candidates = {
            int(candidate["image_id"]): candidate
            for candidate in (candidates or [])
        }
        self.blockSignals(True)
        self.clear()
        for candidate in candidates or []:
            image_id = int(candidate["image_id"])
            item = QListWidgetItem(reference_label(candidate))
            item.setData(Qt.UserRole, image_id)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(
                Qt.Checked if image_id in wanted else Qt.Unchecked
            )
            self.addItem(item)
        self.blockSignals(False)
        self.checkedChanged.emit()

    def checkedIds(self) -> List[int]:
        return [
            int(self.item(index).data(Qt.UserRole))
            for index in range(self.count())
            if self.item(index).checkState() == Qt.Checked
        ]

    def checkedCandidates(self) -> List[dict]:
        return [
            self._candidates[image_id]
            for image_id in self.checkedIds()
            if image_id in self._candidates
        ]

    def currentCandidate(self) -> Optional[dict]:
        item = self.currentItem()
        if item is None:
            return None
        return self._candidates.get(int(item.data(Qt.UserRole)))

    def setCheckedIds(self, image_ids, emit: bool = True) -> None:
        wanted = {int(image_id) for image_id in image_ids}
        self.blockSignals(True)
        for index in range(self.count()):
            item = self.item(index)
            item.setCheckState(
                Qt.Checked
                if int(item.data(Qt.UserRole)) in wanted
                else Qt.Unchecked
            )
        self.blockSignals(False)
        if emit:
            self.checkedChanged.emit()

    def checkAll(self, predicate=None) -> None:
        """Tick every row, or every row satisfying ``predicate``."""
        self.blockSignals(True)
        for index in range(self.count()):
            item = self.item(index)
            candidate = self._candidates.get(int(item.data(Qt.UserRole)))
            if predicate is not None and not (
                candidate and predicate(candidate)
            ):
                continue
            item.setCheckState(Qt.Checked)
        self.blockSignals(False)
        self.checkedChanged.emit()

    def clearChecks(self) -> None:
        self.setCheckedIds([])

    def selectFirstChecked(self) -> None:
        """Highlight the first ticked row so Annotate… has a target."""
        for index in range(self.count()):
            item = self.item(index)
            if item.checkState() == Qt.Checked:
                self.setCurrentItem(item)
                self.scrollToItem(item)
                return
        if self.count() and self.currentItem() is None:
            self.setCurrentRow(0)


class AutoAnnotateDialog(QDialog):
    """Dialog for auto-annotation (Grounding DINO, MobileSAM, DINOv2)."""
    
    # Signals
    runGroundingDINO = Signal(dict)
    runPromptObb = Signal(dict)
    runMobileSAM = Signal(dict)
    downloadMobileSAM = Signal()
    runKeypoints = Signal(dict)
    annotateReference = Signal(int)
    runYolo = Signal(dict)
    loadYoloModel = Signal(dict)
    downloadYoloModel = Signal(dict)
    runYoloe = Signal(dict)
    downloadYoloeModel = Signal(dict)
    downloadYoloeTextEncoder = Signal(dict)
    
    def __init__(self, parent=None, project_id=None, selected_images=None,
                 labels=None, annotated_count=None, reference_candidates=None,
                 initial_tab=None, reference_image_id=None):
        super().__init__(parent)
        
        self.project_id = project_id
        self.selected_images = selected_images or []
        self.labels = list(labels or [])
        self.annotated_count = annotated_count
        self.reference_candidates = list(reference_candidates or [])
        self.initial_tab = initial_tab
        self.reference_image_id = reference_image_id
        self._keypoint_references_key = (
            KEYPOINT_REFERENCES_SETTING_KEY.format(project_id=project_id)
            if project_id is not None else ""
        )
        self._yoloe_references_key = (
            YOLOE_REFERENCES_SETTING_KEY.format(project_id=project_id)
            if project_id is not None else ""
        )
        self._keypoint_pairs_key = (
            KEYPOINT_PAIRS_SETTING_KEY.format(project_id=project_id)
            if project_id is not None else ""
        )
        self._yoloe_running = False
        self._keypoints_running = False
        self._yoloe_model_present = False
        self._yoloe_encoder_present = False
        self._yoloe_reference_ready = False
        self._prompt_obb_running = False
        
        self.setWindowTitle("Auto Annotate")
        self.setModal(True)
        self.resize(800, 680)
        
        self.setupUI()
        self.refreshModelStatus()
        self._refreshYoloModels()
        self._refreshYoloeModels()
        self._refreshKeypointModels()
        self._refreshReferenceCombos()
        self._onYoloeModeChanged()
        self._onKeypointLocalizerChanged()
    
    # ------------------------------------------------------------------
    # Device selection
    # ------------------------------------------------------------------
    def setupDeviceRow(self, layout: QVBoxLayout):
        """Add the shared device selector used by every tab."""
        frame = QFrame()
        row = QHBoxLayout(frame)
        row.setContentsMargins(0, 4, 0, 4)
        
        row.addWidget(QLabel("Device:"))
        
        self.device_combo = QComboBox()
        for option in list_devices():
            self.device_combo.addItem(option.label, option.id)
        self.device_combo.setMinimumWidth(260)
        row.addWidget(self.device_combo)
        
        self.device_detail = QLabel("")
        self.device_detail.setStyleSheet("color: #6b7280; font-size: 12px;")
        row.addWidget(self.device_detail)
        row.addStretch(1)
        
        layout.addWidget(frame)
        
        self.restoreDevicePreference()
        self.device_combo.currentIndexChanged.connect(self._onDeviceChanged)
        self._onDeviceChanged()
    
    def restoreDevicePreference(self):
        """Select the device saved by a previous session."""
        saved = QSettings().value(DEVICE_SETTING_KEY, DEVICE_AUTO)
        index = self.device_combo.findData(saved)
        self.device_combo.setCurrentIndex(max(index, 0))
    
    def selectedDevice(self) -> str:
        """The device preference id currently chosen."""
        return self.device_combo.currentData() or DEVICE_AUTO
    
    def _onDeviceChanged(self, *args):
        """Persist the choice and refresh the descriptive label."""
        preference = self.selectedDevice()
        QSettings().setValue(DEVICE_SETTING_KEY, preference)
        self.device_detail.setText(describe_device(preference))
    
    def _payload(self, extra: dict) -> dict:
        """Attach the shared device choice to a tab's options."""
        return {**extra, 'device': self.selectedDevice()}
    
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
        status = mobile_sam_status()
        if status['present']:
            size_mb = status['size'] / (1024 * 1024)
            self.sam_model_label.setText(
                f"Model ready ({size_mb:.0f} MB)"
            )
            self.sam_model_label.setStyleSheet("color: #22c55e;")
            self.sam_model_path_label.setText(str(status['path']))
            self.sam_download_btn.setVisible(False)
        else:
            self.sam_model_label.setText("Model not downloaded")
            self.sam_model_label.setStyleSheet("color: #f59e0b;")
            self.sam_model_path_label.setText(
                f"Will be saved to: {status['path']}"
            )
            self.sam_download_btn.setVisible(True)
        # The Prompt OBB tab shows the same checkpoint state.
        if hasattr(self, "prompt_obb_status"):
            self.refreshPromptObbStatus()
    
    def setupUI(self):
        layout = QVBoxLayout(self)
        
        tabs = QTabWidget()
        self.tabs = tabs
        
        # Grounding DINO tab
        gdino_tab = QWidget()
        gdino_layout = QFormLayout(gdino_tab)
        
        # Inference mode is fixed by the hardware: local on a big GPU, else cloud.
        self.gdino_mode = grounding_dino_mode()
        mode_text = (
            "Local (GPU)" if self.gdino_mode == "local"
            else "Cloud (Hugging Face API)"
        )
        self.gdino_mode_label = QLabel(f"Mode: {mode_text}")
        self.gdino_mode_label.setStyleSheet("color: #6b7280; font-size: 12px;")
        gdino_layout.addRow("", self.gdino_mode_label)
        
        self.gdino_prompt = QLineEdit()
        self.gdino_prompt.setPlaceholderText(
            "e.g., person, car, dog, cat (comma-separated)"
        )
        gdino_layout.addRow("Prompts:", self.gdino_prompt)
        
        self.gdino_threshold = QDoubleSpinBox()
        self.gdino_threshold.setRange(0.0, 1.0)
        self.gdino_threshold.setValue(0.3)
        self.gdino_threshold.setSingleStep(0.05)
        gdino_layout.addRow("Confidence:", self.gdino_threshold)
        
        self.gdino_scope = QComboBox()
        self._addImageScopes(self.gdino_scope, "All images")
        if self.gdino_mode == "cloud":
            # Cloud offloads one image at a time.
            self.gdino_scope.setEnabled(False)
            self.gdino_scope.setCurrentIndex(0)
        gdino_layout.addRow("Images:", self.gdino_scope)
        
        self.gdino_device_note = QLabel(
            "Cloud mode processes one image at a time."
            if self.gdino_mode == "cloud"
            else "Local mode (GPU with at least 4 GB VRAM)."
        )
        self.gdino_device_note.setStyleSheet("color: #9ca3af; font-size: 12px;")
        self.gdino_device_note.setWordWrap(True)
        gdino_layout.addRow("", self.gdino_device_note)
        
        gdino_btn = QPushButton("Run Grounding DINO")
        gdino_btn.setDefault(True)
        gdino_btn.clicked.connect(self._emitGroundingDino)
        self.gdino_btn = gdino_btn
        gdino_layout.addRow(gdino_btn)
        
        tabs.addTab(gdino_tab, "Grounding DINO")
        
        # Prompt OBB tab: the Grounding DINO box seeds a MobileSAM mask, and
        # OpenCV fits the mask's minimum-area rotated rectangle.  Kept apart
        # from the plain Grounding DINO tab so the axis-aligned path is
        # untouched and the extra steps are explicit.
        self.prompt_obb_tab = QWidget()
        prompt_obb_layout = QFormLayout(self.prompt_obb_tab)
        
        self.prompt_obb_hint = QLabel(
            "Text prompt → Grounding DINO box → MobileSAM mask → "
            "minimum-area rotated box."
        )
        self.prompt_obb_hint.setStyleSheet("color: #6b7280; font-size: 12px;")
        self.prompt_obb_hint.setWordWrap(True)
        prompt_obb_layout.addRow("", self.prompt_obb_hint)
        
        self.prompt_obb_prompt = QLineEdit()
        self.prompt_obb_prompt.setPlaceholderText(
            "e.g., car, boat, solar panel (comma-separated)"
        )
        self.prompt_obb_prompt.textChanged.connect(
            self._updatePromptObbRunState
        )
        prompt_obb_layout.addRow("Prompts:", self.prompt_obb_prompt)
        
        self.prompt_obb_use_labels_btn = QPushButton("Use project labels")
        self.prompt_obb_use_labels_btn.setToolTip(
            "Fill the prompt box with this project's label list"
        )
        self.prompt_obb_use_labels_btn.clicked.connect(
            self._useProjectLabelsForPromptObb
        )
        prompt_obb_layout.addRow("", self.prompt_obb_use_labels_btn)
        
        self.prompt_obb_threshold = QDoubleSpinBox()
        self.prompt_obb_threshold.setRange(0.0, 1.0)
        self.prompt_obb_threshold.setValue(0.3)
        self.prompt_obb_threshold.setSingleStep(0.05)
        self.prompt_obb_threshold.setToolTip(
            "Grounding DINO score floor: boxes below this are not sent to "
            "MobileSAM."
        )
        prompt_obb_layout.addRow("Confidence:", self.prompt_obb_threshold)
        
        # Same semantics as the MobileSAM tab: a mask score floor, not an IoU
        # threshold.  Masks below it are skipped, which also drops their box.
        self.prompt_obb_mask_score = QDoubleSpinBox()
        self.prompt_obb_mask_score.setRange(0.0, 1.0)
        self.prompt_obb_mask_score.setValue(0.25)
        self.prompt_obb_mask_score.setSingleStep(0.05)
        self.prompt_obb_mask_score.setToolTip(
            "Masks whose confidence is below this value are skipped. "
            "Lower it to segment weak or ambiguous boxes."
        )
        prompt_obb_layout.addRow("Min mask confidence:", self.prompt_obb_mask_score)
        
        self.prompt_obb_fallback = QCheckBox(
            "Keep the Grounding DINO box when no mask is found"
        )
        self.prompt_obb_fallback.setChecked(True)
        self.prompt_obb_fallback.setToolTip(
            "Unusable masks fall back to the axis-aligned detection instead of "
            "dropping the object."
        )
        prompt_obb_layout.addRow("", self.prompt_obb_fallback)
        
        self.prompt_obb_scope = QComboBox()
        self._addImageScopes(self.prompt_obb_scope, "All project images")
        if self.gdino_mode == "cloud":
            # Cloud offloads one image at a time, exactly like the DINO tab.
            self.prompt_obb_scope.setEnabled(False)
            self.prompt_obb_scope.setCurrentIndex(0)
        prompt_obb_layout.addRow("Images:", self.prompt_obb_scope)
        
        self.prompt_obb_status = QLabel("")
        self.prompt_obb_status.setStyleSheet("color: #6b7280; font-size: 12px;")
        self.prompt_obb_status.setWordWrap(True)
        prompt_obb_layout.addRow("", self.prompt_obb_status)
        
        self.prompt_obb_download_btn = QPushButton("Download MobileSAM model")
        self.prompt_obb_download_btn.setToolTip(
            "Fetch the checkpoint into the application models folder"
        )
        self.prompt_obb_download_btn.clicked.connect(self.downloadMobileSAM)
        prompt_obb_layout.addRow("", self.prompt_obb_download_btn)
        
        self.prompt_obb_btn = QPushButton("Run Prompt OBB")
        self.prompt_obb_btn.setEnabled(False)
        self.prompt_obb_btn.clicked.connect(self._emitPromptObb)
        prompt_obb_layout.addRow(self.prompt_obb_btn)
        
        tabs.addTab(self.prompt_obb_tab, "Prompt OBB")
        
        # YOLO-E tab (open-vocabulary detection + segmentation)
        yoloe_tab = QWidget()
        yoloe_layout = QFormLayout(yoloe_tab)
        
        yoloe_model_row = QWidget()
        yoloe_model_row_layout = QHBoxLayout(yoloe_model_row)
        yoloe_model_row_layout.setContentsMargins(0, 0, 0, 0)
        
        self.yoloe_model_combo = QComboBox()
        self.yoloe_model_combo.setMinimumWidth(240)
        self.yoloe_model_combo.currentIndexChanged.connect(
            self.refreshYoloeStatus
        )
        yoloe_model_row_layout.addWidget(self.yoloe_model_combo, 1)
        
        self.yoloe_browse_btn = QPushButton("Browse…")
        self.yoloe_browse_btn.clicked.connect(self._onYoloeBrowse)
        yoloe_model_row_layout.addWidget(self.yoloe_browse_btn)
        
        self.yoloe_download_model_btn = QPushButton("Download")
        self.yoloe_download_model_btn.setToolTip(
            "Fetch the selected checkpoint into the models folder"
        )
        self.yoloe_download_model_btn.clicked.connect(
            self._emitDownloadYoloeModel
        )
        yoloe_model_row_layout.addWidget(self.yoloe_download_model_btn)
        
        yoloe_layout.addRow("Model:", yoloe_model_row)
        
        self.yoloe_model_status = QLabel("")
        self.yoloe_model_status.setStyleSheet("color: #6b7280; font-size: 12px;")
        self.yoloe_model_status.setWordWrap(True)
        yoloe_layout.addRow("", self.yoloe_model_status)
        
        self.yoloe_encoder_row = QWidget()
        encoder_row_layout = QHBoxLayout(self.yoloe_encoder_row)
        encoder_row_layout.setContentsMargins(0, 0, 0, 0)

        self.yoloe_encoder_status = QLabel("")
        self.yoloe_encoder_status.setStyleSheet("color: #6b7280; font-size: 12px;")
        self.yoloe_encoder_status.setWordWrap(True)
        encoder_row_layout.addWidget(self.yoloe_encoder_status, 1)

        self.yoloe_download_encoder_btn = QPushButton("Download")
        self.yoloe_download_encoder_btn.setToolTip(
            "YOLO-E needs a MobileCLIP text encoder for text prompts"
        )
        self.yoloe_download_encoder_btn.clicked.connect(
            self._emitDownloadYoloeEncoder
        )
        encoder_row_layout.addWidget(self.yoloe_download_encoder_btn)

        self.yoloe_encoder_label = QLabel("Text encoder:")
        yoloe_layout.addRow(self.yoloe_encoder_label, self.yoloe_encoder_row)

        self.yoloe_prompt_mode = QComboBox()
        self.yoloe_prompt_mode.addItem("Text prompts", "text")
        self.yoloe_prompt_mode.addItem("Visual reference", "visual")
        self.yoloe_prompt_mode.currentIndexChanged.connect(
            self._onYoloeModeChanged
        )
        yoloe_layout.addRow("Prompt source:", self.yoloe_prompt_mode)

        self.yoloe_reference_row = QWidget()
        reference_row_layout = QVBoxLayout(self.yoloe_reference_row)
        reference_row_layout.setContentsMargins(0, 0, 0, 0)

        # Several references can be ticked: SAVPE averages their embeddings,
        # which is the few-shot path the visual prompt mode is for.
        self.yoloe_reference_list = ReferenceListWidget()
        self.yoloe_reference_list.checkedChanged.connect(
            self._onYoloeReferencesChanged
        )
        self.yoloe_reference_list.currentItemChanged.connect(
            self._updateYoloeReferenceStatus
        )
        reference_row_layout.addWidget(self.yoloe_reference_list)

        reference_buttons = QHBoxLayout()
        reference_buttons.setContentsMargins(0, 0, 0, 0)
        for text, slot in (
            ("All", lambda: self._bulkCheck(self.yoloe_reference_list)),
            ("Ready", lambda: self._bulkCheck(
                self.yoloe_reference_list, objects_for_prompts
            )),
            ("None", self.yoloe_reference_list.clearChecks),
        ):
            reference_buttons.addWidget(
                reference_filter_button(text, slot)
            )

        self.yoloe_annotate_btn = QPushButton("Annotate…")
        self.yoloe_annotate_btn.setToolTip(
            "Open the highlighted image in the canvas and draw its "
            "objects/keypoints"
        )
        self.yoloe_annotate_btn.clicked.connect(
            self._emitAnnotateYoloeReference
        )
        reference_buttons.addWidget(self.yoloe_annotate_btn)
        reference_buttons.addStretch(1)
        reference_row_layout.addLayout(reference_buttons)

        self.yoloe_reference_label = QLabel("References:")
        yoloe_layout.addRow(
            self.yoloe_reference_label, self.yoloe_reference_row
        )

        self.yoloe_reference_status = QLabel("")
        self.yoloe_reference_status.setStyleSheet(
            "color: #6b7280; font-size: 12px;"
        )
        self.yoloe_reference_status.setWordWrap(True)
        yoloe_layout.addRow("", self.yoloe_reference_status)

        self.yoloe_prompt_row = QWidget()
        prompt_row_layout = QHBoxLayout(self.yoloe_prompt_row)
        prompt_row_layout.setContentsMargins(0, 0, 0, 0)

        self.yoloe_prompt = QLineEdit()
        self.yoloe_prompt.setPlaceholderText(
            "e.g., wheel, door, person (comma-separated)"
        )
        self.yoloe_prompt.textChanged.connect(self._updateYoloeRunState)
        prompt_row_layout.addWidget(self.yoloe_prompt, 1)
        
        self.yoloe_use_labels_btn = QPushButton("Use project labels")
        self.yoloe_use_labels_btn.setToolTip(
            "Fill the prompt box with this project's label list"
        )
        self.yoloe_use_labels_btn.clicked.connect(self._useProjectLabels)
        prompt_row_layout.addWidget(self.yoloe_use_labels_btn)

        self.yoloe_prompt_label = QLabel("Prompts:")
        yoloe_layout.addRow(self.yoloe_prompt_label, self.yoloe_prompt_row)
        
        self.yoloe_output = QComboBox()
        self.yoloe_output.addItem("Polygons (masks)", YOLOE_OUTPUT_POLYGON)
        self.yoloe_output.addItem("Rectangles (boxes)", YOLOE_OUTPUT_RECTANGLE)
        yoloe_layout.addRow("Output:", self.yoloe_output)
        
        self.yoloe_conf = QDoubleSpinBox()
        self.yoloe_conf.setRange(0.0, 1.0)
        self.yoloe_conf.setValue(0.25)
        self.yoloe_conf.setSingleStep(0.05)
        yoloe_layout.addRow("Confidence:", self.yoloe_conf)
        
        self.yoloe_iou = QDoubleSpinBox()
        self.yoloe_iou.setRange(0.0, 1.0)
        self.yoloe_iou.setValue(0.45)
        self.yoloe_iou.setSingleStep(0.05)
        yoloe_layout.addRow("IoU:", self.yoloe_iou)
        
        self.yoloe_scope = QComboBox()
        self._addImageScopes(self.yoloe_scope, "All project images")
        yoloe_layout.addRow("Images:", self.yoloe_scope)
        
        self.yoloe_btn = QPushButton("Run YOLO-E")
        self.yoloe_btn.setEnabled(False)
        self.yoloe_btn.clicked.connect(self._emitRunYoloe)
        yoloe_layout.addRow(self.yoloe_btn)
        
        # Visual-reference mode adds the picker, which pushes the form past a
        # laptop screen.  Scrolling it keeps the reference list at its floor
        # instead of letting the form dictate the dialog's minimum height.
        self.yoloe_page = yoloe_tab
        self.yoloe_tab = scrollable_page(yoloe_tab)
        tabs.addTab(self.yoloe_tab, "YOLO-E")
        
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
        self.sam_label_summary.setStyleSheet("color: #6b7280; font-size: 12px;")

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
        self.sam_model_path_label.setStyleSheet("color: #6b7280; font-size: 12px;")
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
        
        # YOLO tab
        yolo_tab = QWidget()
        yolo_layout = QFormLayout(yolo_tab)
        
        model_row = QWidget()
        model_row_layout = QHBoxLayout(model_row)
        model_row_layout.setContentsMargins(0, 0, 0, 0)
        
        self.yolo_model_combo = QComboBox()
        self.yolo_model_combo.setMinimumWidth(240)
        self.yolo_model_combo.currentIndexChanged.connect(
            self.refreshYoloStatus
        )
        model_row_layout.addWidget(self.yolo_model_combo, 1)
        
        self.yolo_browse_btn = QPushButton("Browse…")
        self.yolo_browse_btn.clicked.connect(self._onYoloBrowse)
        model_row_layout.addWidget(self.yolo_browse_btn)
        
        self.yolo_load_btn = QPushButton("Load")
        self.yolo_load_btn.clicked.connect(self._emitLoadYoloModel)
        model_row_layout.addWidget(self.yolo_load_btn)
        
        self.yolo_download_btn = QPushButton("Download")
        self.yolo_download_btn.setToolTip(
            "Fetch the selected checkpoint into the models folder"
        )
        self.yolo_download_btn.clicked.connect(self._emitDownloadYoloModel)
        model_row_layout.addWidget(self.yolo_download_btn)
        
        yolo_layout.addRow("Model:", model_row)
        
        self.yolo_task_label = QLabel("Not loaded")
        self.yolo_task_label.setStyleSheet("color: #6b7280; font-size: 12px;")
        yolo_layout.addRow("", self.yolo_task_label)
        
        self.yolo_model_status = QLabel("")
        self.yolo_model_status.setStyleSheet("color: #6b7280; font-size: 12px;")
        self.yolo_model_status.setWordWrap(True)
        yolo_layout.addRow("", self.yolo_model_status)
        
        self.yolo_label_boxes = {}
        self.yolo_label_container = QWidget()
        self.yolo_label_layout = QVBoxLayout(self.yolo_label_container)
        self.yolo_label_layout.setContentsMargins(0, 0, 0, 0)
        self.yolo_label_layout.setSpacing(2)
        
        self.yolo_label_scroll = QScrollArea()
        self.yolo_label_scroll.setWidgetResizable(True)
        self.yolo_label_scroll.setFrameShape(QFrame.NoFrame)
        self.yolo_label_scroll.setMaximumHeight(LABEL_LIST_MAX_HEIGHT)
        self.yolo_label_scroll.setWidget(self.yolo_label_container)
        
        self.yolo_label_summary = QLabel("")
        self.yolo_label_summary.setStyleSheet("color: #6b7280; font-size: 12px;")
        
        yolo_layout.addRow("Labels:", self.yolo_label_scroll)
        yolo_layout.addRow("", self.yolo_label_summary)
        
        self.yolo_conf = QDoubleSpinBox()
        self.yolo_conf.setRange(0.0, 1.0)
        self.yolo_conf.setValue(0.25)
        self.yolo_conf.setSingleStep(0.05)
        yolo_layout.addRow("Confidence:", self.yolo_conf)
        
        self.yolo_iou = QDoubleSpinBox()
        self.yolo_iou.setRange(0.0, 1.0)
        self.yolo_iou.setValue(0.45)
        self.yolo_iou.setSingleStep(0.05)
        yolo_layout.addRow("IoU:", self.yolo_iou)
        
        self.yolo_scope = QComboBox()
        self._addImageScopes(self.yolo_scope, "All project images")
        yolo_layout.addRow("Images:", self.yolo_scope)
        
        self.yolo_btn = QPushButton("Run YOLO")
        self.yolo_btn.setEnabled(False)
        self.yolo_btn.clicked.connect(self._emitRunYolo)
        yolo_layout.addRow(self.yolo_btn)
        
        tabs.addTab(yolo_tab, "YOLO")
        
        # Keypoints tab (YOLO-E localisation + centroid / DINOv2 transfer)
        keypoints_tab = QWidget()
        keypoints_layout = QFormLayout(keypoints_tab)

        self.keypoint_localizer = QComboBox()
        self.keypoint_localizer.addItem("YOLO-E text prompts", "text")
        self.keypoint_localizer.addItem("YOLO-E visual reference", "visual")
        self.keypoint_localizer.addItem(
            "Already-drawn objects (no detection)", "existing"
        )
        self.keypoint_localizer.currentIndexChanged.connect(
            self._onKeypointLocalizerChanged
        )
        keypoints_layout.addRow("Localize with:", self.keypoint_localizer)

        self.keypoint_localizer_hint = QLabel("")
        self.keypoint_localizer_hint.setWordWrap(True)
        self.keypoint_localizer_hint.setStyleSheet(
            "color: #6b7280; font-size: 12px;"
        )
        keypoints_layout.addRow("", self.keypoint_localizer_hint)

        self.keypoint_model_row = QWidget()
        keypoint_model_layout = QHBoxLayout(self.keypoint_model_row)
        keypoint_model_layout.setContentsMargins(0, 0, 0, 0)

        self.keypoint_model_combo = QComboBox()
        self.keypoint_model_combo.setMinimumWidth(260)
        keypoint_model_layout.addWidget(self.keypoint_model_combo, 1)

        self.keypoint_browse_btn = QPushButton("Browse…")
        self.keypoint_browse_btn.clicked.connect(self._onKeypointBrowse)
        keypoint_model_layout.addWidget(self.keypoint_browse_btn)

        self.keypoint_model_label = QLabel("YOLO-E model:")
        keypoints_layout.addRow(
            self.keypoint_model_label, self.keypoint_model_row
        )

        self.keypoint_prompt_row = QWidget()
        keypoint_prompt_layout = QHBoxLayout(self.keypoint_prompt_row)
        keypoint_prompt_layout.setContentsMargins(0, 0, 0, 0)

        self.keypoint_prompt = QLineEdit()
        self.keypoint_prompt.setPlaceholderText(
            "e.g., eye, lamp, wheel (comma-separated)"
        )
        self.keypoint_prompt.textChanged.connect(
            self._updateKeypointRunState
        )
        keypoint_prompt_layout.addWidget(self.keypoint_prompt, 1)

        self.keypoint_use_labels_btn = QPushButton("Use project labels")
        self.keypoint_use_labels_btn.clicked.connect(
            self._useProjectLabelsForKeypoints
        )
        keypoint_prompt_layout.addWidget(self.keypoint_use_labels_btn)

        self.keypoint_prompt_label = QLabel("Prompts:")
        keypoints_layout.addRow(
            self.keypoint_prompt_label, self.keypoint_prompt_row
        )

        self.keypoint_reference_row = QWidget()
        keypoint_reference_layout = QVBoxLayout(self.keypoint_reference_row)
        keypoint_reference_layout.setContentsMargins(0, 0, 0, 0)

        # Checkboxes, not a combo: DINOv2 averages several references, so the
        # picker lets the user tick more than one annotated image.
        self.keypoint_reference_list = ReferenceListWidget()
        self.keypoint_reference_list.checkedChanged.connect(
            self._onKeypointReferencesChanged
        )
        self.keypoint_reference_list.currentItemChanged.connect(
            self._updateKeypointReferenceStatus
        )
        keypoint_reference_layout.addWidget(self.keypoint_reference_list)

        keypoint_reference_buttons = QHBoxLayout()
        keypoint_reference_buttons.setContentsMargins(0, 0, 0, 0)
        for text, slot in (
            ("All", lambda: self._bulkCheck(self.keypoint_reference_list)),
            ("Objects", lambda: self._bulkCheck(
                self.keypoint_reference_list, objects_for_prompts
            )),
            ("Points", lambda: self._bulkCheck(
                self.keypoint_reference_list, objects_with_keypoints
            )),
            ("None", self.keypoint_reference_list.clearChecks),
        ):
            keypoint_reference_buttons.addWidget(
                reference_filter_button(text, slot)
            )

        self.keypoint_annotate_btn = QPushButton("Annotate…")
        self.keypoint_annotate_btn.setToolTip(
            "Open the highlighted image and draw its objects/keypoints"
        )
        self.keypoint_annotate_btn.clicked.connect(
            self._emitAnnotateKeypointReference
        )
        keypoint_reference_buttons.addWidget(self.keypoint_annotate_btn)
        keypoint_reference_buttons.addStretch(1)
        keypoint_reference_layout.addLayout(keypoint_reference_buttons)

        self.keypoint_reference_label = QLabel("References:")
        keypoints_layout.addRow(
            self.keypoint_reference_label, self.keypoint_reference_row
        )

        self.keypoint_reference_status = QLabel("")
        self.keypoint_reference_status.setStyleSheet(
            "color: #6b7280; font-size: 12px;"
        )
        self.keypoint_reference_status.setWordWrap(True)
        keypoints_layout.addRow("", self.keypoint_reference_status)

        # Mirrored keypoints (left_eye/right_eye) cannot be separated by one
        # argmax per label, so they are matched as a single class and the two
        # peaks are labelled by the side of the object they land on.
        self.keypoint_pair_row = QWidget()
        keypoint_pair_layout = QVBoxLayout(self.keypoint_pair_row)
        keypoint_pair_layout.setContentsMargins(0, 0, 0, 0)
        self.keypoint_pair_toggle = QCheckBox(
            "Assign left/right keypoints by side"
        )
        self.keypoint_pair_toggle.setChecked(self._loadKeypointPairing())
        self.keypoint_pair_toggle.setToolTip(
            "Left and right labels are matched as one class, then each point "
            "is labelled by the half of the object it lands in. Turn this off "
            "to give every label its own best match, which cannot tell the "
            "two sides apart."
        )
        self.keypoint_pair_toggle.toggled.connect(
            self._storeKeypointPairing
        )
        keypoint_pair_layout.addWidget(self.keypoint_pair_toggle)

        self.keypoint_pair_hint = QLabel("")
        self.keypoint_pair_hint.setWordWrap(True)
        self.keypoint_pair_hint.setStyleSheet(
            "color: #6b7280; font-size: 12px;"
        )
        keypoint_pair_layout.addWidget(self.keypoint_pair_hint)
        keypoints_layout.addRow("", self.keypoint_pair_row)

        self.keypoint_method = QComboBox()
        self.keypoint_method.addItem("DINOv2 keypoint matching", "dinov2")
        self.keypoint_method.addItem("Object mask centroid", "centroid")
        self.keypoint_method.addItem("Both (centroid + DINOv2)", "both")
        self.keypoint_method.currentIndexChanged.connect(
            self._updateKeypointRunState
        )
        keypoints_layout.addRow("Keypoint method:", self.keypoint_method)

        self.keypoint_centroid_label = QLineEdit("centroid")
        self.keypoint_centroid_label.setToolTip(
            "Label written on points produced by the mask-centroid path"
        )
        keypoints_layout.addRow(
            "Centroid label:", self.keypoint_centroid_label
        )

        self.keypoint_similarity = QDoubleSpinBox()
        self.keypoint_similarity.setRange(0.05, 0.99)
        self.keypoint_similarity.setValue(0.35)
        self.keypoint_similarity.setSingleStep(0.05)
        self.keypoint_similarity.setToolTip(
            "Minimum cosine similarity. Same-scene transfers often score "
            "0.3–0.8, so 0.35 is a good starting point."
        )
        keypoints_layout.addRow(
            "Similarity:", self.keypoint_similarity
        )

        self.keypoint_consensus = QSpinBox()
        self.keypoint_consensus.setRange(1, 10)
        self.keypoint_consensus.setValue(1)
        keypoints_layout.addRow(
            "Consensus votes:", self.keypoint_consensus
        )

        self.keypoint_margin = QSpinBox()
        self.keypoint_margin.setRange(0, 80)
        self.keypoint_margin.setValue(4)
        self.keypoint_margin.setSuffix(" px")
        keypoints_layout.addRow("Crop margin:", self.keypoint_margin)

        self.keypoint_scope = QComboBox()
        self._addImageScopes(self.keypoint_scope, "All project images")
        # Keypoint transfer is meant for the whole sequence, so default to all
        # images and remember the last explicit choice.  A remembered
        # "selected" scope is unusable when the grid selection is empty, so
        # fall back to all instead of showing a dead entry.
        saved_scope = QSettings().value(
            KEYPOINT_SCOPE_SETTING_KEY, YOLO_SCOPE_ALL
        )
        saved_index = self.keypoint_scope.findData(saved_scope)
        saved_item = (
            self.keypoint_scope.model().item(saved_index)
            if saved_index >= 0 else None
        )
        if saved_item is not None and saved_item.isEnabled():
            self.keypoint_scope.setCurrentIndex(saved_index)
        else:
            self.keypoint_scope.setCurrentIndex(
                max(0, self.keypoint_scope.findData(YOLO_SCOPE_ALL))
            )
        self.keypoint_scope.currentIndexChanged.connect(
            lambda *_: QSettings().setValue(
                KEYPOINT_SCOPE_SETTING_KEY,
                self.keypoint_scope.currentData(),
            )
        )
        keypoints_layout.addRow("Images:", self.keypoint_scope)

        self.keypoint_status = QLabel(
            "DINOv2 downloads on first use when matching is selected."
        )
        self.keypoint_status.setStyleSheet(
            "color: #9ca3af; font-size: 12px;"
        )
        self.keypoint_status.setWordWrap(True)
        keypoints_layout.addRow("", self.keypoint_status)

        self.keypoint_btn = QPushButton("Run keypoint transfer")
        self.keypoint_btn.setEnabled(False)
        self.keypoint_btn.clicked.connect(self._emitRunKeypoints)
        keypoints_layout.addRow(self.keypoint_btn)

        # The form is taller than a laptop screen.  Scrolling it keeps the
        # dialog at a usable size instead of letting the form dictate the
        # minimum height and squeeze the reference list to one row.
        self.keypoints_page = keypoints_tab
        self.keypoints_tab = scrollable_page(keypoints_tab)
        tabs.addTab(self.keypoints_tab, "Keypoints")
        
        layout.addWidget(tabs)
        
        # One device selector for every tab: the services share the hardware.
        self.setupDeviceRow(layout)
        
        # Progress
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)
        
        self.progress_label = QLabel("")
        layout.addWidget(self.progress_label)
        
        # Buttons
        buttons = QHBoxLayout()
        buttons.addStretch()
        
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        buttons.addWidget(close_btn)
        
        layout.addLayout(buttons)
    
    def _selectedImagesText(self) -> str:
        """Label for the selected-images scope, with the live count."""
        return f"Selected images ({len(self.selected_images)})"

    def _addScopeItem(self, combo, text: str, value: str, enabled: bool = True):
        """Add a scope entry, keeping unavailable ones visible but disabled."""
        combo.addItem(text, value)
        item = combo.model().item(combo.count() - 1)
        if item is not None:
            item.setEnabled(enabled)

    def _addImageScopes(self, combo, all_text: str):
        """Fill an Images combo: current, selected (if any), all."""
        combo.addItem("Current image", YOLO_SCOPE_CURRENT)
        self._addScopeItem(
            combo, self._selectedImagesText(), YOLO_SCOPE_SELECTED,
            bool(self.selected_images),
        )
        combo.addItem(all_text, YOLO_SCOPE_ALL)

    def _allImagesText(self) -> str:
        """Label for the all-images source, showing how many will run."""
        if self.annotated_count is None:
            return "All annotated images"
        return f"All annotated images ({self.annotated_count})"
    
    def _emitMobileSAM(self):
        """Collect the MobileSAM options and ask the window to run them."""
        if not self.sam_model_present():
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
    
    def _emitGroundingDino(self):
        """Collect the Grounding DINO options and ask the window to run them."""
        prompts = [
            p.strip() for p in self.gdino_prompt.text().split(',') if p.strip()
        ]
        if not prompts:
            QMessageBox.warning(
                self, "Grounding DINO", "Enter at least one prompt (comma-separated)."
            )
            return
        self.runGroundingDINO.emit(self._payload({
            'prompts': prompts,
            'threshold': self.gdino_threshold.value(),
            'scope': self.gdino_scope.currentData(),
            'image_ids': self.selected_images,
            'mode': self.gdino_mode,
        }))
    
    # ------------------------------------------------------------------
    # Prompt OBB (Grounding DINO -> MobileSAM -> min-area rotated box)
    # ------------------------------------------------------------------
    def _useProjectLabelsForPromptObb(self):
        """Fill the Prompt OBB prompt box from the project's label list."""
        if not self.labels:
            QMessageBox.information(
                self, "Prompt OBB", "This project has no labels yet."
            )
            return
        self.prompt_obb_prompt.setText(", ".join(self.labels))
    
    def _promptObbPrompts(self) -> List[str]:
        return [
            p.strip()
            for p in self.prompt_obb_prompt.text().split(',')
            if p.strip()
        ]
    
    def _updatePromptObbRunState(self, *args):
        """Run is available once a prompt exists and no job is in flight."""
        self.prompt_obb_btn.setEnabled(
            bool(self._promptObbPrompts()) and not self._prompt_obb_running
        )
    
    def _emitPromptObb(self):
        """Collect the Prompt OBB options and ask the window to run them."""
        prompts = self._promptObbPrompts()
        if not prompts:
            QMessageBox.warning(
                self, "Prompt OBB",
                "Enter at least one prompt (comma-separated).",
            )
            return
        
        if not self.sam_model_present():
            reply = QMessageBox.question(
                self, "MobileSAM Model Missing",
                "Prompt OBB needs the MobileSAM checkpoint (about 39 MB).\n"
                "Download it now?",
                QMessageBox.Yes | QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                return
            self.downloadMobileSAM.emit()
            return
        
        scope = self.prompt_obb_scope.currentData()
        if self.gdino_mode == "cloud":
            # The cloud backend processes one image at a time.
            scope = YOLO_SCOPE_CURRENT
        
        self.runPromptObb.emit(self._payload({
            'prompts': prompts,
            'threshold': self.prompt_obb_threshold.value(),
            'min_mask_score': self.prompt_obb_mask_score.value(),
            'fallback_box': self.prompt_obb_fallback.isChecked(),
            'scope': scope,
            'image_ids': self.selected_images,
        }))
    
    def setPromptObbRunning(self, running: bool):
        """Disable the Prompt OBB controls while a job is in flight."""
        self._prompt_obb_running = running
        for widget in (
            self.prompt_obb_btn, self.prompt_obb_prompt,
            self.prompt_obb_use_labels_btn, self.prompt_obb_threshold,
            self.prompt_obb_mask_score, self.prompt_obb_fallback,
            self.prompt_obb_scope, self.prompt_obb_download_btn,
        ):
            widget.setEnabled(not running)
        if not running and self.gdino_mode == "cloud":
            # The cloud backend stays single-image even after a run.
            self.prompt_obb_scope.setEnabled(False)
        self._updatePromptObbRunState()
    
    def refreshPromptObbStatus(self):
        """Describe the two models the Prompt OBB pipeline needs."""
        mode = (
            "Local (GPU)" if self.gdino_mode == "local"
            else "Cloud (Hugging Face API)"
        )
        status = mobile_sam_status()
        if status['present']:
            size_mb = status['size'] / (1024 * 1024)
            sam = f"MobileSAM ready ({size_mb:.0f} MB)"
            self.prompt_obb_download_btn.setVisible(False)
        else:
            sam = "MobileSAM not downloaded"
            self.prompt_obb_download_btn.setVisible(True)
        self.prompt_obb_status.setText(
            f"Grounding DINO: {mode} · {sam}"
        )
    
    def setMobileSamRunning(self, running: bool):
        """Disable the MobileSAM controls while a run is in flight."""
        self.sam_btn.setEnabled(not running)
        self.sam_source.setEnabled(not running)
        self.sam_label_scroll.setEnabled(not running)
    
    # ------------------------------------------------------------------
    # YOLO tab
    # ------------------------------------------------------------------
    def _refreshYoloModels(self):
        """Populate the YOLO dropdown with local files and download presets."""
        current = self.yolo_model_combo.currentData()
        local = list_yolo_models()
        present = {Path(p).name for p in local}

        self.yolo_model_combo.blockSignals(True)
        self.yolo_model_combo.clear()
        for path in local:
            self.yolo_model_combo.addItem(os.path.basename(path), path)
        # Offer the built-in presets even before they are downloaded, so the
        # Download button has something to act on. YOLO-E is served by its own
        # tab and must not leak into the plain-YOLO picker.
        for name in YOLO_PRESET_URLS:
            if name.startswith("yoloe") or name in present:
                continue
            self.yolo_model_combo.addItem(
                f"{name} (download)", str(yolo_model_path(name))
            )
        if current:
            index = self.yolo_model_combo.findData(current)
            if index >= 0:
                self.yolo_model_combo.setCurrentIndex(index)
        self.yolo_model_combo.blockSignals(False)
        self.refreshYoloStatus()

    def refreshYoloStatus(self):
        """Describe the selected checkpoint and offer a download when missing."""
        path = self._currentYoloModelPath()
        name = Path(path).name if path else ""
        if not path:
            self.yolo_model_status.setText("No checkpoint selected")
            self.yolo_model_status.setStyleSheet(
                "color: #f59e0b; font-size: 12px;"
            )
            self.yolo_download_btn.setVisible(False)
        elif Path(path).is_file():
            size_mb = Path(path).stat().st_size / (1024 * 1024)
            self.yolo_model_status.setText(
                f"Checkpoint ready ({size_mb:.1f} MB)"
            )
            self.yolo_model_status.setStyleSheet(
                "color: #22c55e; font-size: 12px;"
            )
            self.yolo_download_btn.setVisible(False)
        elif name in YOLO_PRESET_URLS:
            self.yolo_model_status.setText("Checkpoint not downloaded")
            self.yolo_model_status.setStyleSheet(
                "color: #f59e0b; font-size: 12px;"
            )
            self.yolo_download_btn.setVisible(True)
        else:
            self.yolo_model_status.setText(f"File not found: {path}")
            self.yolo_model_status.setStyleSheet(
                "color: #f59e0b; font-size: 12px;"
            )
            self.yolo_download_btn.setVisible(False)
    
    def _onYoloBrowse(self):
        """Pick an arbitrary ``.pt`` file and add it to the dropdown."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Select YOLO model", "", "PyTorch models (*.pt);;All files (*)"
        )
        if not path:
            return
        index = self.yolo_model_combo.findData(path)
        if index < 0:
            self.yolo_model_combo.addItem(os.path.basename(path), path)
            index = self.yolo_model_combo.count() - 1
        self.yolo_model_combo.setCurrentIndex(index)
        # A freshly picked model has no loaded weights yet.
        self.yolo_task_label.setText("Not loaded")
        self.yolo_btn.setEnabled(False)
        self.refreshYoloStatus()
    
    def _emitDownloadYoloModel(self):
        """Ask for the selected preset checkpoint to be downloaded."""
        path = self._currentYoloModelPath()
        name = Path(path).name if path else ""
        if not name:
            QMessageBox.information(self, "YOLO", "Pick a model file first.")
            return
        if Path(path).is_file():
            QMessageBox.information(
                self, "YOLO", "This checkpoint is already downloaded."
            )
            return
        if name not in YOLO_PRESET_URLS:
            QMessageBox.information(
                self, "YOLO",
                "This checkpoint is not one of the built-in presets.\n"
                "Download it manually and use Browse…",
            )
            return
        self.downloadYoloModel.emit({'model_path': path})
    
    def _currentYoloModelPath(self) -> str:
        return self.yolo_model_combo.currentData() or ""
    
    def _emitLoadYoloModel(self):
        path = self._currentYoloModelPath()
        if not path:
            QMessageBox.warning(
                self, "YOLO", "Pick a model file first (or browse for a .pt)."
            )
            return
        self.yolo_load_btn.setEnabled(False)
        self.yolo_task_label.setText("Loading…")
        self.loadYoloModel.emit(self._payload({'model_path': path}))
    
    def setYoloModelInfo(self, task: str, names: dict):
        """Populate the task line and label checklist after a model load."""
        self.yolo_load_btn.setEnabled(True)
        if task == "classify":
            self.yolo_task_label.setText(
                "Classify models are image-level and are not supported yet"
            )
            self.yolo_task_label.setStyleSheet("color: #f59e0b; font-size: 12px;")
            self.yolo_btn.setEnabled(False)
            return
        self.yolo_task_label.setStyleSheet("color: #6b7280; font-size: 12px;")
        
        if isinstance(names, dict):
            name_list = [names[k] for k in sorted(names)]
        else:
            name_list = list(names or [])
        
        # Rebuild the label checklist, re-using the previous selection.
        previous = set(self.selectedYoloLabels())
        while self.yolo_label_layout.count():
            item = self.yolo_label_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self.yolo_label_boxes = {}
        for name in name_list:
            box = QCheckBox(name)
            box.setChecked(name in previous if previous else True)
            box.stateChanged.connect(self._updateYoloLabelSummary)
            self.yolo_label_layout.addWidget(box)
            self.yolo_label_boxes[name] = box
        self.yolo_label_layout.addStretch(1)
        
        self.yolo_task_label.setText(
            f"Task: {'Oriented boxes' if task == 'obb' else task} · "
            f"{len(name_list)} classes"
        )
        self.yolo_btn.setEnabled(bool(name_list))
        self._updateYoloLabelSummary()
    
    def selectedYoloLabels(self) -> List[str]:
        """Labels currently ticked in the YOLO checklist."""
        return [
            name for name, box in self.yolo_label_boxes.items()
            if box.isChecked()
        ]
    
    def _updateYoloLabelSummary(self):
        boxes = self.yolo_label_boxes
        if not boxes:
            self.yolo_label_summary.setText("No labels loaded")
            return
        chosen = len(self.selectedYoloLabels())
        self.yolo_label_summary.setText(
            f"{chosen} of {len(boxes)} label(s) selected"
        )
    
    def _emitRunYolo(self):
        labels = self.selectedYoloLabels()
        if not labels:
            QMessageBox.warning(
                self, "YOLO", "Tick at least one label to run."
            )
            return
        self.runYolo.emit(self._payload({
            'model_path': self._currentYoloModelPath(),
            'labels': labels,
            'conf': self.yolo_conf.value(),
            'iou': self.yolo_iou.value(),
            'scope': self.yolo_scope.currentData(),
            'image_ids': self.selected_images,
        }))
    
    def setYoloRunning(self, running: bool):
        """Disable the YOLO controls while a load or run is in flight."""
        self.yolo_btn.setEnabled(not running and bool(self.yolo_label_boxes))
        self.yolo_load_btn.setEnabled(not running)
        self.yolo_browse_btn.setEnabled(not running)
        self.yolo_download_btn.setEnabled(not running)
        self.yolo_model_combo.setEnabled(not running)
    
    # ------------------------------------------------------------------
    # YOLO-E tab
    # ------------------------------------------------------------------
    def _refreshYoloeModels(self):
        """Populate the YOLO-E dropdown with local files and presets."""
        current = self.yoloe_model_combo.currentData()
        local = list_yoloe_models()
        present = {Path(p).name for p in local}

        self.yoloe_model_combo.blockSignals(True)
        self.yoloe_model_combo.clear()
        for path in local:
            self.yoloe_model_combo.addItem(os.path.basename(path), path)
        # Offer the built-in presets even before they are downloaded, so the
        # Download button has something to act on.
        for name in YOLO_PRESET_URLS:
            if name.startswith("yoloe") and name not in present:
                self.yoloe_model_combo.addItem(
                    f"{name} (download)", str(yolo_model_path(name))
                )
        if current:
            index = self.yoloe_model_combo.findData(current)
            if index >= 0:
                self.yoloe_model_combo.setCurrentIndex(index)
        self.yoloe_model_combo.blockSignals(False)
        self.refreshYoloeStatus()
    
    def _currentYoloeModelPath(self) -> str:
        return self.yoloe_model_combo.currentData() or ""
    
    def _currentYoloeTextVariant(self) -> str:
        return yoloe_text_variant(Path(self._currentYoloeModelPath()).name)
    
    def refreshYoloeStatus(self, *args):
        """Refresh checkpoint + text-encoder readiness and the Run button."""
        path = self._currentYoloeModelPath()
        name = Path(path).name if path else ""

        if not path:
            self._yoloe_model_present = False
            self.yoloe_model_status.setText("No YOLO-E checkpoint selected")
            self.yoloe_model_status.setStyleSheet(
                "color: #f59e0b; font-size: 12px;"
            )
            self.yoloe_download_model_btn.setVisible(False)
        else:
            status = yoloe_model_status(path)
            self._yoloe_model_present = bool(status["present"])
            if self._yoloe_model_present:
                size_mb = status["size"] / (1024 * 1024)
                self.yoloe_model_status.setText(
                    f"Checkpoint ready ({size_mb:.1f} MB)"
                )
                self.yoloe_model_status.setStyleSheet(
                    "color: #22c55e; font-size: 12px;"
                )
                self.yoloe_download_model_btn.setVisible(False)
            elif name in YOLO_PRESET_URLS:
                expected = YOLO_PRESET_SIZES.get(name)
                suffix = (
                    f" ({expected / (1024 * 1024):.1f} MB)"
                    if expected else ""
                )
                self.yoloe_model_status.setText(
                    f"Checkpoint not downloaded{suffix}"
                )
                self.yoloe_model_status.setStyleSheet(
                    "color: #f59e0b; font-size: 12px;"
                )
                self.yoloe_download_model_btn.setVisible(True)
            else:
                self.yoloe_model_status.setText(f"File not found: {path}")
                self.yoloe_model_status.setStyleSheet(
                    "color: #f59e0b; font-size: 12px;"
                )
                self.yoloe_download_model_btn.setVisible(False)

        encoder = yoloe_text_encoder_status(self._currentYoloeTextVariant())
        self._yoloe_encoder_present = bool(encoder["present"])
        expected_mb = encoder["expected_size"] / (1024 * 1024)
        if self._yoloe_encoder_present:
            size_mb = encoder["size"] / (1024 * 1024)
            self.yoloe_encoder_status.setText(
                f"Ready ({size_mb:.0f} MB) · {Path(encoder['path']).name}"
            )
            self.yoloe_encoder_status.setStyleSheet(
                "color: #22c55e; font-size: 12px;"
            )
            self.yoloe_download_encoder_btn.setVisible(False)
        else:
            self.yoloe_encoder_status.setText(
                f"Not downloaded ({expected_mb:.0f} MB) · "
                f"{Path(encoder['path']).name}"
            )
            self.yoloe_encoder_status.setStyleSheet(
                "color: #f59e0b; font-size: 12px;"
            )
            self.yoloe_download_encoder_btn.setVisible(True)

        self._updateYoloeRunState()
    
    def _onYoloeBrowse(self):
        """Pick an arbitrary YOLO-E ``.pt`` file and select it."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Select YOLO-E model", "", "PyTorch models (*.pt);;All files (*)"
        )
        if not path:
            return
        index = self.yoloe_model_combo.findData(path)
        if index < 0:
            self.yoloe_model_combo.addItem(os.path.basename(path), path)
            index = self.yoloe_model_combo.count() - 1
        self.yoloe_model_combo.setCurrentIndex(index)
    
    def _emitDownloadYoloeModel(self):
        path = self._currentYoloeModelPath()
        name = Path(path).name
        if name not in YOLO_PRESET_URLS:
            QMessageBox.information(
                self, "YOLO-E",
                "This checkpoint is not one of the built-in presets.\n"
                "Download it manually and use Browse…",
            )
            return
        self.downloadYoloeModel.emit({'model_path': path})
    
    def _emitDownloadYoloeEncoder(self):
        self.downloadYoloeTextEncoder.emit(
            {'variant': self._currentYoloeTextVariant()}
        )
    
    def _useProjectLabels(self):
        """Fill the prompt box from the project's label list."""
        if not self.labels:
            QMessageBox.information(
                self, "YOLO-E", "This project has no labels yet."
            )
            return
        self.yoloe_prompt.setText(", ".join(self.labels))
    
    def _yoloePrompts(self) -> List[str]:
        return [
            p.strip() for p in self.yoloe_prompt.text().split(',') if p.strip()
        ]
    
    def _updateYoloeRunState(self, *args):
        visual = self.yoloe_prompt_mode.currentData() == "visual"
        if visual:
            ready = (
                getattr(self, "_yoloe_model_present", False)
                and getattr(self, "_yoloe_reference_ready", False)
            )
        else:
            ready = (
                getattr(self, "_yoloe_model_present", False)
                and getattr(self, "_yoloe_encoder_present", False)
                and bool(self._yoloePrompts())
            )
        self.yoloe_btn.setEnabled(ready and not self._yoloe_running)
    
    def _emitRunYoloe(self):
        """Collect YOLO-E options and ask the window to run them."""
        visual = self.yoloe_prompt_mode.currentData() == "visual"
        prompts = [] if visual else self._yoloePrompts()
        if not visual and not prompts:
            QMessageBox.warning(
                self, "YOLO-E",
                "Enter at least one prompt (comma-separated).",
            )
            return
        if not self._yoloe_model_present:
            QMessageBox.information(
                self, "YOLO-E",
                "Download the YOLO-E checkpoint first.",
            )
            return
        if not visual and not self._yoloe_encoder_present:
            QMessageBox.information(
                self, "YOLO-E",
                "Download the YOLO-E text encoder first.",
            )
            return

        reference_image_ids: List[int] = []
        if visual:
            checked = self.yoloe_reference_list.checkedCandidates()
            usable = [
                candidate for candidate in checked
                if objects_for_prompts(candidate)
            ]
            if not usable:
                QMessageBox.information(
                    self, "YOLO-E",
                    "Tick a reference image with at least one object box or "
                    "polygon, or annotate it first.",
                )
                return
            reference_image_ids = [
                int(candidate["image_id"]) for candidate in usable
            ]
            store_reference_ids(
                self._yoloe_references_key, reference_image_ids
            )

        self.runYoloe.emit(self._payload({
            'model_path': self._currentYoloeModelPath(),
            'mode': 'visual' if visual else 'text',
            'reference_image_id': (
                reference_image_ids[0] if reference_image_ids else None
            ),
            'reference_image_ids': reference_image_ids,
            'prompts': prompts,
            'output': self.yoloe_output.currentData(),
            'conf': self.yoloe_conf.value(),
            'iou': self.yoloe_iou.value(),
            'scope': self.yoloe_scope.currentData(),
            'image_ids': self.selected_images,
        }))
    
    def setYoloeRunning(self, running: bool):
        """Disable the YOLO-E controls while a job is in flight."""
        self._yoloe_running = running
        for widget in (
            self.yoloe_btn, self.yoloe_model_combo, self.yoloe_browse_btn,
            self.yoloe_download_model_btn, self.yoloe_download_encoder_btn,
            self.yoloe_prompt, self.yoloe_use_labels_btn, self.yoloe_output,
            self.yoloe_conf, self.yoloe_iou, self.yoloe_scope,
            self.yoloe_prompt_mode, self.yoloe_reference_list,
            self.yoloe_annotate_btn,
        ):
            widget.setEnabled(not running)
        self._updateYoloeRunState()
    
    # ------------------------------------------------------------------
    # Reference selection shared by the YOLO-E and Keypoints tabs
    # ------------------------------------------------------------------
    def _refreshReferenceCombos(self):
        """Fill the YOLO-E and keypoint reference lists.

        The ticked set is restored from ``QSettings`` so a few-shot selection
        survives closing the dialog, reopening it after annotating a reference,
        or restarting the app.
        """
        candidates = self.reference_candidates or []
        candidate_ids = {int(c["image_id"]) for c in candidates}

        yoloe_checked = [
            image_id
            for image_id in load_reference_ids(self._yoloe_references_key)
            if image_id in candidate_ids
        ]
        if self.reference_image_id is not None:
            yoloe_checked = sorted(
                set(yoloe_checked) | {int(self.reference_image_id)}
            )
        if not yoloe_checked:
            yoloe_checked = self._defaultReferenceIds(
                objects_for_prompts
            )
        self.yoloe_reference_list.setCandidates(candidates, yoloe_checked)
        self.yoloe_reference_list.selectFirstChecked()

        keypoint_checked = [
            image_id
            for image_id in load_reference_ids(self._keypoint_references_key)
            if image_id in candidate_ids
        ]
        if self.reference_image_id is not None:
            keypoint_checked = sorted(
                set(keypoint_checked) | {int(self.reference_image_id)}
            )
        if not keypoint_checked:
            keypoint_checked = self._defaultKeypointReferences()
        self.keypoint_reference_list.setCandidates(
            candidates, keypoint_checked
        )
        self.keypoint_reference_list.selectFirstChecked()

        self._updateYoloeReferenceStatus()
        self._updateKeypointReferenceStatus()
        if self.initial_tab == "keypoints":
            self.tabs.setCurrentWidget(self.keypoints_tab)

    def _defaultReferenceIds(self, predicate) -> List[int]:
        """First candidate satisfying ``predicate``, else the first candidate."""
        candidates = self.reference_candidates or []
        for candidate in candidates:
            if predicate(candidate):
                return [int(candidate["image_id"])]
        if candidates:
            return [int(candidates[0]["image_id"])]
        return []

    def _defaultKeypointReferences(self) -> List[int]:
        """Which references start ticked on a fresh dialog.

        One reference is enough to start; the user ticks more for few-shot.
        Prefer an image that already has keypoints, then any annotated image,
        then whatever exists so the Annotate button has a target.
        """
        if self.reference_image_id is not None:
            return [int(self.reference_image_id)]
        return self._defaultReferenceIds(objects_with_keypoints)

    def _storeKeypointReferences(self):
        store_reference_ids(
            self._keypoint_references_key,
            self.keypoint_reference_list.checkedIds(),
        )

    def _loadKeypointPairing(self) -> bool:
        """Whether mirrored keypoint pairs are assigned by side (default on)."""
        if not self._keypoint_pairs_key:
            return True
        raw = QSettings().value(self._keypoint_pairs_key, "1")
        return str(raw).strip().lower() not in ("0", "false", "no", "off")

    def _storeKeypointPairing(self, checked: bool):
        if not self._keypoint_pairs_key:
            return
        QSettings().setValue(
            self._keypoint_pairs_key, "1" if checked else "0"
        )

    def _keypointPairs(self) -> List[tuple]:
        """Mirrored label pairs present in the ticked references."""
        labels = []
        for candidate in self._checkedKeypointReferences():
            for obj in objects_with_keypoints(candidate):
                for keypoint in obj.get("keypoints") or []:
                    label = keypoint.get("label")
                    if label:
                        labels.append(label)
        return detect_keypoint_pairs(labels)

    def _updateKeypointPairControls(self, *args):
        """Show the mirror-pair option only when it can do anything."""
        row = getattr(self, "keypoint_pair_row", None)
        if row is None:
            return
        pairs = self._keypointPairs()
        uses_dinov2 = self.keypoint_method.currentData() in ("dinov2", "both")
        row.setVisible(bool(pairs) and uses_dinov2)
        if not pairs:
            return
        described = ", ".join(
            f"{left} ↔ {right}" for left, right in pairs[:3]
        )
        if len(pairs) > 3:
            described += f" and {len(pairs) - 3} more"
        self.keypoint_pair_hint.setText(
            f"Mirror pairs: {described}. Each side is matched as one class, "
            "then labelled by the half of the object it lands on."
        )

    def _storeYoloeReferences(self):
        store_reference_ids(
            self._yoloe_references_key,
            self.yoloe_reference_list.checkedIds(),
        )

    def _onKeypointReferencesChanged(self):
        self._storeKeypointReferences()
        self._updateKeypointReferenceStatus()

    def _onYoloeReferencesChanged(self):
        self._storeYoloeReferences()
        self._updateYoloeReferenceStatus()

    @staticmethod
    def _bulkCheck(reference_list, predicate=None):
        """Tick every row (or every row matching ``predicate``)."""
        reference_list.checkAll(predicate=predicate)

    def _checkedKeypointReferences(self) -> List[dict]:
        """Reference dicts for every ticked keypoint reference."""
        return self.keypoint_reference_list.checkedCandidates()

    def _currentKeypointReference(self) -> Optional[dict]:
        return self.keypoint_reference_list.currentCandidate()

    def _currentYoloeReference(self) -> Optional[dict]:
        return self.yoloe_reference_list.currentCandidate()

    def _emitAnnotateYoloeReference(self):
        """Annotate the highlighted YOLO-E reference."""
        candidate = self._currentYoloeReference()
        if candidate is None:
            return
        self.annotateReference.emit(int(candidate["image_id"]))
        self.reject()

    def _emitAnnotateKeypointReference(self):
        """Annotate the highlighted keypoint reference."""
        candidate = self._currentKeypointReference()
        if candidate is None:
            return
        self.annotateReference.emit(int(candidate["image_id"]))
        self.reject()

    def _onYoloeModeChanged(self, *args):
        visual = self.yoloe_prompt_mode.currentData() == "visual"
        for widget in (
            self.yoloe_prompt_row, self.yoloe_prompt_label,
            self.yoloe_encoder_row, self.yoloe_encoder_label,
        ):
            widget.setVisible(not visual)
        for widget in (
            self.yoloe_reference_row, self.yoloe_reference_label,
            self.yoloe_reference_status,
        ):
            widget.setVisible(visual)
        self._updateYoloeRunState()

    def _updateYoloeReferenceStatus(self, *args):
        checked = self.yoloe_reference_list.checkedCandidates()
        current = self._currentYoloeReference()
        usable = [
            candidate for candidate in checked
            if objects_for_prompts(candidate)
        ]
        self._yoloe_reference_ready = bool(usable)

        if not checked:
            summary = "Tick at least one reference image."
        elif len(checked) == 1:
            summary = reference_summary(checked[0])
        else:
            summary = (
                f"{len(checked)} references selected · {len(usable)} with "
                "objects. Compatible label sets are averaged."
            )
        self.yoloe_reference_status.setText(summary)
        self.yoloe_annotate_btn.setEnabled(current is not None)
        self._updateYoloeRunState()

    # ------------------------------------------------------------------
    # Keypoints tab
    # ------------------------------------------------------------------
    def _refreshKeypointModels(self):
        """Populate the keypoint localizer model list."""
        current = self.keypoint_model_combo.currentData()
        self.keypoint_model_combo.clear()
        for path in list_yoloe_models():
            self.keypoint_model_combo.addItem(os.path.basename(path), path)
        if current:
            index = self.keypoint_model_combo.findData(current)
            if index >= 0:
                self.keypoint_model_combo.setCurrentIndex(index)

    def _onKeypointBrowse(self):
        """Pick an arbitrary YOLO-E checkpoint for keypoint localisation."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Select YOLO-E model", "", "PyTorch models (*.pt);;All files (*)"
        )
        if not path:
            return
        index = self.keypoint_model_combo.findData(path)
        if index < 0:
            self.keypoint_model_combo.addItem(os.path.basename(path), path)
            index = self.keypoint_model_combo.count() - 1
        self.keypoint_model_combo.setCurrentIndex(index)
        self._updateKeypointRunState()

    def _currentKeypointModelPath(self) -> str:
        return self.keypoint_model_combo.currentData() or ""

    def _onKeypointLocalizerChanged(self, *args):
        localizer = self.keypoint_localizer.currentData()
        text_mode = localizer == "text"
        for widget in (
            self.keypoint_prompt_row, self.keypoint_prompt_label,
        ):
            widget.setVisible(text_mode)
        for widget in (
            self.keypoint_model_row, self.keypoint_model_label,
        ):
            widget.setVisible(localizer != "existing")
        self.keypoint_localizer_hint.setText(
            {
                "text": (
                    "Detects objects from the text prompts, then transfers "
                    "keypoints onto them."
                ),
                "visual": (
                    "Detects objects using the ticked reference images as "
                    "visual examples, then transfers keypoints onto them."
                ),
                "existing": (
                    "Does not detect anything — it only adds keypoints to "
                    "objects already annotated on each target image."
                ),
            }.get(localizer, "")
        )
        self._updateKeypointRunState()

    def _updateKeypointReferenceStatus(self, *args):
        checked = self._checkedKeypointReferences()
        current = self._currentKeypointReference()

        if not checked:
            summary = "Tick at least one reference image."
        elif len(checked) == 1:
            summary = reference_summary(checked[0])
        else:
            ready = sum(
                1 for candidate in checked if candidate.get("state") == "ready"
            )
            summary = (
                f"{len(checked)} references selected · {ready} with keypoints. "
                "Compatible label sets are averaged."
            )
            if current is not None and current not in checked:
                summary += " Highlighted image is not ticked."
        self.keypoint_reference_status.setText(summary)
        self.keypoint_annotate_btn.setEnabled(current is not None)
        self._updateKeypointRunState()

    def _keypointPrompts(self) -> List[str]:
        return [
            p.strip()
            for p in self.keypoint_prompt.text().split(",")
            if p.strip()
        ]

    def _useProjectLabelsForKeypoints(self):
        if not self.labels:
            QMessageBox.information(
                self, "Keypoints", "This project has no labels yet."
            )
            return
        self.keypoint_prompt.setText(", ".join(self.labels))

    def _updateKeypointRunState(self, *args):
        self._updateKeypointPairControls()
        localizer = self.keypoint_localizer.currentData()
        method = self.keypoint_method.currentData()
        references = self._checkedKeypointReferences()

        has_prompts = any(
            objects_for_prompts(candidate) for candidate in references
        )
        has_keypoints = any(
            objects_with_keypoints(candidate) for candidate in references
        )

        ready = bool(references)
        if localizer in ("text", "visual"):
            path = self._currentKeypointModelPath()
            ready = ready and bool(path) and bool(
                yoloe_model_status(path)["present"]
            )
        if localizer == "text":
            ready = ready and bool(self._keypointPrompts())
        if localizer == "visual":
            ready = ready and has_prompts
        if method in ("dinov2", "both"):
            ready = ready and has_keypoints

        self.keypoint_btn.setEnabled(bool(ready) and not self._keypoints_running)

    def _emitRunKeypoints(self):
        """Validate and emit the keypoint pipeline options."""
        localizer = self.keypoint_localizer.currentData()
        method = self.keypoint_method.currentData()
        references = self._checkedKeypointReferences()

        if not references:
            QMessageBox.information(
                self, "Keypoints", "Tick at least one reference image."
            )
            return
        if localizer in ("text", "visual"):
            path = self._currentKeypointModelPath()
            if not path or not yoloe_model_status(path)["present"]:
                QMessageBox.information(
                    self, "Keypoints",
                    "Download a YOLO-E checkpoint first, or choose "
                    "“Already-drawn objects (no detection)”.",
                )
                return
        if localizer == "text" and not self._keypointPrompts():
            QMessageBox.warning(
                self, "Keypoints",
                "Enter at least one prompt (comma-separated).",
            )
            return
        if localizer == "visual" and not any(
            objects_for_prompts(candidate) for candidate in references
        ):
            QMessageBox.information(
                self, "Keypoints",
                "Select a reference image with an object box/polygon, or "
                "annotate it first.",
            )
            return
        if method in ("dinov2", "both") and not any(
            objects_with_keypoints(candidate) for candidate in references
        ):
            QMessageBox.information(
                self, "Keypoints",
                "DINOv2 matching needs at least one reference keypoint. "
                "Annotate a reference image or choose the centroid method.",
            )
            return

        self._storeKeypointReferences()
        self.runKeypoints.emit(self._payload({
            'localizer': localizer,
            'method': method,
            'model_path': self._currentKeypointModelPath(),
            'prompts': self._keypointPrompts(),
            'reference_image_id': int(references[0]['image_id']),
            'reference_image_ids': [
                int(candidate['image_id']) for candidate in references
            ],
            'similarity_threshold': self.keypoint_similarity.value(),
            'consensus_votes': self.keypoint_consensus.value(),
            'margin': self.keypoint_margin.value(),
            'centroid_label': (
                self.keypoint_centroid_label.text().strip() or "centroid"
            ),
            'scope': self.keypoint_scope.currentData(),
            'pair_keypoints': bool(self.keypoint_pair_toggle.isChecked()),
            'image_ids': self.selected_images,
        }))

    def setKeypointsRunning(self, running: bool):
        """Disable the keypoint controls while a run is in flight."""
        self._keypoints_running = running
        for widget in (
            self.keypoint_btn, self.keypoint_localizer,
            self.keypoint_model_combo, self.keypoint_browse_btn,
            self.keypoint_prompt, self.keypoint_use_labels_btn,
            self.keypoint_reference_list, self.keypoint_annotate_btn,
            self.keypoint_pair_toggle, self.keypoint_method,
            self.keypoint_centroid_label,
            self.keypoint_similarity, self.keypoint_consensus,
            self.keypoint_margin, self.keypoint_scope,
        ):
            widget.setEnabled(not running)
        self._updateKeypointRunState()

    def setGroundingDinoRunning(self, running: bool):
        """Disable the Grounding DINO controls while a run is in flight."""
        self.gdino_btn.setEnabled(not running)
    
    @Slot(int, str)
    def setProgress(self, value: int, message: str = ""):
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(value)
        if message:
            self.progress_label.setText(message)