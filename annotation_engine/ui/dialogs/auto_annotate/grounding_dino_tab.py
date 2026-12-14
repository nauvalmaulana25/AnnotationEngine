"""Grounding DINO tab: text prompts to axis-aligned boxes."""

from PySide6.QtWidgets import (
    QFormLayout, QLabel, QLineEdit, QPushButton, QComboBox, QDoubleSpinBox,
    QWidget, QMessageBox,
)
from annotation_engine.services.grounding_dino import grounding_dino_mode
from annotation_engine.ui.theme import set_role


class GroundingDinoTabMixin:

    def buildGroundingDinoTab(self, tabs):
        """Build the Grounding DINO page and register it."""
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
        set_role(self.gdino_mode_label, "muted")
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
        set_role(self.gdino_device_note, "muted")
        self.gdino_device_note.setWordWrap(True)
        gdino_layout.addRow("", self.gdino_device_note)
        
        gdino_btn = QPushButton("Run Grounding DINO")
        gdino_btn.setDefault(True)
        gdino_btn.clicked.connect(self._emitGroundingDino)
        self.gdino_btn = gdino_btn
        gdino_layout.addRow(gdino_btn)
        
        tabs.addTab(gdino_tab, "Grounding DINO")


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

    def setGroundingDinoRunning(self, running: bool):
        """Disable the Grounding DINO controls while a run is in flight."""
        self.gdino_btn.setEnabled(not running)
