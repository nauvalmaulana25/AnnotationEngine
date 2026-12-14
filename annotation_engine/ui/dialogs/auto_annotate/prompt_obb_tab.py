"""Prompt OBB tab: Grounding DINO box -> MobileSAM mask -> rotated box."""

from typing import List
from PySide6.QtWidgets import (
    QFormLayout, QLabel, QLineEdit, QPushButton, QComboBox, QDoubleSpinBox,
    QWidget, QCheckBox, QMessageBox,
)
from annotation_engine.services.model_manager import mobile_sam_status
from annotation_engine.ui.theme import set_role
from .common import YOLO_SCOPE_CURRENT


class PromptObbTabMixin:

    def buildPromptObbTab(self, tabs):
        """Build the Prompt OBB page and register it."""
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
        set_role(self.prompt_obb_hint, "muted")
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
        set_role(self.prompt_obb_status, "muted")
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
