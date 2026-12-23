"""Grounding DINO tab: text prompts to axis-aligned boxes."""

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QFormLayout, QLabel, QLineEdit, QPushButton, QComboBox, QDoubleSpinBox,
    QWidget, QMessageBox,
)
from annotation_engine.core.database import (
    engine_done_ids, get_resumable_engine_run, clear_engine_done,
    update_engine_run, unannotated_image_ids,
)
from annotation_engine.services.device import is_remote_device
from annotation_engine.ui.theme import set_role
from .common import (
    YOLO_SCOPE_ALL, YOLO_SCOPE_CURRENT,
    YOLO_SCOPE_SELECTED, YOLO_SCOPE_UNANNOTATED,
)


class GroundingDinoTabMixin:

    def buildGroundingDinoTab(self, tabs):
        """Build the Grounding DINO page and register it."""
        gdino_tab = QWidget()
        gdino_layout = QFormLayout(gdino_tab)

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
        self.gdino_scope.addItem("Current image", YOLO_SCOPE_CURRENT)
        self._addScopeItem(
            self.gdino_scope, self._selectedImagesText(),
            YOLO_SCOPE_SELECTED, bool(self.selected_images),
        )
        self._addScopeItem(
            self.gdino_scope, self._unannotatedImagesText(),
            YOLO_SCOPE_UNANNOTATED, self._unannotatedCount() > 0,
        )
        self.gdino_scope.addItem("All images", YOLO_SCOPE_ALL)
        gdino_layout.addRow("Images:", self.gdino_scope)

        self.gdino_device_note = QLabel(self._gdinoNoteText())
        set_role(self.gdino_device_note, "muted")
        self.gdino_device_note.setWordWrap(True)
        gdino_layout.addRow("", self.gdino_device_note)

        gdino_btn = QPushButton("Run Grounding DINO")
        gdino_btn.setDefault(True)
        gdino_btn.clicked.connect(self._emitGroundingDino)
        self.gdino_btn = gdino_btn
        gdino_layout.addRow(gdino_btn)

        tabs.addTab(gdino_tab, "Grounding DINO")

        QTimer.singleShot(0, self._offerGroundingDinoResume)

    # ---------------------------------------------------------------- device

    def _gdinoNoteText(self) -> str:
        if self._isRemoteMode():
            return "Inference runs on the remote GPU."
        return ""

    def refreshGroundingDinoStatus(self, *args):
        """Update the device note when switching between local and remote."""
        if not hasattr(self, "gdino_device_note"):
            return
        self.gdino_device_note.setText(self._gdinoNoteText())

    # ---------------------------------------------------------------- scopes

    def _unannotatedCount(self) -> int:
        """Images in this project that have no saved annotation shapes."""
        if self.project_id is None:
            return 0
        return len(unannotated_image_ids(self.project_id))

    def _unannotatedImagesText(self) -> str:
        return f"Unannotated images ({self._unannotatedCount()})"

    def updateGroundingDinoScopeCount(self):
        """Refresh the Unannotated scope label from saved shapes."""
        if not hasattr(self, "gdino_scope"):
            return
        index = self.gdino_scope.findData(YOLO_SCOPE_UNANNOTATED)
        if index < 0:
            return
        count = self._unannotatedCount()
        self.gdino_scope.setItemText(index, self._unannotatedImagesText())
        item = self.gdino_scope.model().item(index)
        if item is not None:
            item.setEnabled(count > 0)

    # ---------------------------------------------------------------- resume

    def _offerGroundingDinoResume(self):
        """Offer to continue an interrupted Grounding DINO run."""
        if self.project_id is None:
            return
        run = get_resumable_engine_run(self.project_id, "grounding_dino")
        if not run:
            return
        config = run.get("config") or {}
        done = engine_done_ids(self.project_id, "grounding_dino")
        remaining = [i for i in run.get("image_order") or [] if i not in done]
        total = run.get("total_count") or 0

        if not remaining:
            # Everything finished before the interrupt was noticed.
            update_engine_run(run["id"], "completed")
            return

        box = QMessageBox(self)
        box.setWindowTitle("Resume Grounding DINO")
        box.setIcon(QMessageBox.Question)
        box.setText(
            f"A previous Grounding DINO run was interrupted — "
            f"{len(remaining)}/{total} unannotated image(s) remaining."
        )
        box.setInformativeText("Continue from where it stopped?")
        continue_btn = box.addButton("Continue", QMessageBox.AcceptRole)
        box.addButton("Start over", QMessageBox.DestructiveRole)
        box.addButton("Cancel", QMessageBox.RejectRole)
        box.setDefaultButton(continue_btn)
        box.exec()

        clicked = box.clickedButton()
        if clicked is continue_btn:
            self._startGroundingDinoResume(config)
            return
        if box.buttonRole(clicked) == QMessageBox.DestructiveRole:
            clear_engine_done(self.project_id, "grounding_dino")
            update_engine_run(run["id"], "cancelled")
            return
        # Cancel: leave the checkpoint for a later resume.

    def _startGroundingDinoResume(self, config: dict):
        prompts = config.get("prompts") or []
        threshold = float(config.get("threshold") or 0.3)
        device = config.get("device") or "auto"
        # A remote run stays remote: select the remote device in the shared row
        # so the emitted payload carries the *current* dialog URL/token rather
        # than whatever local device happens to be selected.
        if is_remote_device(device) and hasattr(self, "device_combo"):
            remote_index = self.device_combo.findData(device)
            if remote_index >= 0:
                self.device_combo.setCurrentIndex(remote_index)
        self.gdino_prompt.setText(", ".join(prompts))
        self.gdino_threshold.setValue(threshold)
        self.gdino_scope.setCurrentIndex(
            self.gdino_scope.findData(YOLO_SCOPE_UNANNOTATED)
        )
        self.runGroundingDINO.emit(self._payload({
            'prompts': prompts,
            'threshold': threshold,
            'scope': YOLO_SCOPE_UNANNOTATED,
            'image_ids': self.selected_images,
            'resume': True,
        }))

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
        if self._warnRemoteUrlMissing("Grounding DINO"):
            return
        self.runGroundingDINO.emit(self._payload({
            'prompts': prompts,
            'threshold': self.gdino_threshold.value(),
            'scope': self.gdino_scope.currentData(),
            'image_ids': self.selected_images,
        }))

    def setGroundingDinoRunning(self, running: bool):
        """Disable the Grounding DINO controls while a run is in flight."""
        self.gdino_btn.setEnabled(not running)