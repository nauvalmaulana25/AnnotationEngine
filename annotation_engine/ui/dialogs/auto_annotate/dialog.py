"""The Auto Annotate dialog: one page per model, one shared device row."""

from typing import List

from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QLabel, QPushButton, QComboBox, QTabWidget,
    QProgressBar, QHBoxLayout, QFrame,
)
from PySide6.QtCore import QSettings, Signal, Slot
from annotation_engine.services.device import (
    DEVICE_AUTO, describe_device, list_devices,
)
from annotation_engine.services.keypoint_references import objects_for_prompts
from annotation_engine.ui.theme import set_role
from .common import (
    DEVICE_SETTING_KEY, KEYPOINT_PAIRS_SETTING_KEY,
    KEYPOINT_REFERENCES_SETTING_KEY, YOLOE_REFERENCES_SETTING_KEY,
    YOLO_SCOPE_ALL, YOLO_SCOPE_CURRENT, YOLO_SCOPE_SELECTED,
    load_reference_ids,
)
from .grounding_dino_tab import GroundingDinoTabMixin
from .prompt_obb_tab import PromptObbTabMixin
from .yoloe_tab import YoloeTabMixin
from .mobile_sam_tab import MobileSamTabMixin
from .yolo_tab import YoloTabMixin
from .keypoints_tab import KeypointsTabMixin


class AutoAnnotateDialog(
    GroundingDinoTabMixin,
    PromptObbTabMixin,
    YoloeTabMixin,
    MobileSamTabMixin,
    YoloTabMixin,
    KeypointsTabMixin,
    QDialog,
):
    """Dialog for auto-annotation (Grounding DINO, MobileSAM, DINOv2).

    Each model gets its own page, built by a ``build*Tab`` method contributed
    by the matching mixin.  The dialog itself owns only the shared device row,
    the progress bar and the signal plumbing that ``MainWindow`` consumes.
    """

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

    def setupUI(self):
        layout = QVBoxLayout(self)

        tabs = QTabWidget()
        self.tabs = tabs

        self.buildGroundingDinoTab(tabs)
        self.buildPromptObbTab(tabs)
        self.buildYoloeTab(tabs)
        self.buildMobileSamTab(tabs)
        self.buildYoloTab(tabs)
        self.buildKeypointsTab(tabs)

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
        set_role(self.device_detail, "muted")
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

    @staticmethod
    def _bulkCheck(reference_list, predicate=None):
        """Tick every row (or every row matching ``predicate``)."""
        reference_list.checkAll(predicate=predicate)

    @Slot(int, str)
    def setProgress(self, value: int, message: str = ""):
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(value)
        if message:
            self.progress_label.setText(message)
