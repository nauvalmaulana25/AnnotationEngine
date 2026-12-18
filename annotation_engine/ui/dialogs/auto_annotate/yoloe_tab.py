"""YOLO-E tab: open-vocabulary detection from text or visual prompts."""

import os
from pathlib import Path
from typing import List, Optional
from PySide6.QtWidgets import (
    QVBoxLayout, QFormLayout, QLabel, QLineEdit, QPushButton, QComboBox,
    QDoubleSpinBox, QWidget, QHBoxLayout, QMessageBox, QFileDialog,
)
from annotation_engine.services.model_manager import (
    YOLO_PRESET_SIZES, YOLO_PRESET_URLS, list_yoloe_models, yolo_model_path,
    yoloe_model_status, yoloe_text_encoder_status, yoloe_text_variant,
)
from annotation_engine.services.keypoint_references import (
    objects_for_prompts, reference_summary,
)
from annotation_engine.ui.theme import set_role
from .common import (
    ReferenceListWidget, YOLOE_OUTPUT_POLYGON, YOLOE_OUTPUT_RECTANGLE,
    reference_filter_button, scrollable_page, store_reference_ids,
)


class YoloeTabMixin:

    def buildYoloeTab(self, tabs):
        """Build the YOLO-E page and register it."""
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
        set_role(self.yoloe_model_status, "muted")
        self.yoloe_model_status.setWordWrap(True)
        yoloe_layout.addRow("", self.yoloe_model_status)
        
        self.yoloe_encoder_row = QWidget()
        encoder_row_layout = QHBoxLayout(self.yoloe_encoder_row)
        encoder_row_layout.setContentsMargins(0, 0, 0, 0)

        self.yoloe_encoder_status = QLabel("")
        set_role(self.yoloe_encoder_status, "muted")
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
        set_role(self.yoloe_reference_status, "muted")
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

        if self._isRemoteMode():
            visual = self.yoloe_prompt_mode.currentData() == "visual"
            if not name:
                self.yoloe_model_status.setText(
                    "No YOLO-E model selected"
                )
                set_role(self.yoloe_model_status, "warning")
            elif visual:
                self.yoloe_model_status.setText(
                    "Remote GPU supports text prompts only (Phase 1)"
                )
                set_role(self.yoloe_model_status, "warning")
            else:
                self.yoloe_model_status.setText(
                    f"Remote worker model: {name}"
                )
                set_role(self.yoloe_model_status, "success")
            self.yoloe_download_model_btn.setVisible(False)
            self.yoloe_encoder_status.setText(
                "Provided by the remote worker"
            )
            set_role(self.yoloe_encoder_status, "muted")
            self.yoloe_download_encoder_btn.setVisible(False)
            self._updateYoloeRunState()
            return

        if not path:
            self._yoloe_model_present = False
            self.yoloe_model_status.setText("No YOLO-E checkpoint selected")
            set_role(self.yoloe_model_status, "warning")
            self.yoloe_download_model_btn.setVisible(False)
        else:
            status = yoloe_model_status(path)
            self._yoloe_model_present = bool(status["present"])
            if self._yoloe_model_present:
                size_mb = status["size"] / (1024 * 1024)
                self.yoloe_model_status.setText(
                    f"Checkpoint ready ({size_mb:.1f} MB)"
                )
                set_role(self.yoloe_model_status, "success")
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
                set_role(self.yoloe_model_status, "warning")
                self.yoloe_download_model_btn.setVisible(True)
            else:
                self.yoloe_model_status.setText(f"File not found: {path}")
                set_role(self.yoloe_model_status, "warning")
                self.yoloe_download_model_btn.setVisible(False)

        encoder = yoloe_text_encoder_status(self._currentYoloeTextVariant())
        self._yoloe_encoder_present = bool(encoder["present"])
        expected_mb = encoder["expected_size"] / (1024 * 1024)
        if self._yoloe_encoder_present:
            size_mb = encoder["size"] / (1024 * 1024)
            self.yoloe_encoder_status.setText(
                f"Ready ({size_mb:.0f} MB) · {Path(encoder['path']).name}"
            )
            set_role(self.yoloe_encoder_status, "success")
            self.yoloe_download_encoder_btn.setVisible(False)
        else:
            self.yoloe_encoder_status.setText(
                f"Not downloaded ({expected_mb:.0f} MB) · "
                f"{Path(encoder['path']).name}"
            )
            set_role(self.yoloe_encoder_status, "warning")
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
        if self._isRemoteMode():
            if visual:
                ready = False
            else:
                ready = (
                    bool(self._currentYoloeModelPath())
                    and bool(self._yoloePrompts())
                )
        elif visual:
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
        if self._isRemoteMode():
            if visual:
                QMessageBox.warning(
                    self, "YOLO-E",
                    "Remote GPU supports YOLO-E text prompts only in "
                    "Phase 1; use text prompts or a local device.",
                )
                return
            if self._warnRemoteUrlMissing("YOLO-E"):
                return
            if not self._currentYoloeModelPath():
                QMessageBox.information(
                    self, "YOLO-E",
                    "Pick a YOLO-E checkpoint first.",
                )
                return
        else:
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

    def _storeYoloeReferences(self):
        store_reference_ids(
            self._yoloe_references_key,
            self.yoloe_reference_list.checkedIds(),
        )

    def _onYoloeReferencesChanged(self):
        self._storeYoloeReferences()
        self._updateYoloeReferenceStatus()

    def _currentYoloeReference(self) -> Optional[dict]:
        return self.yoloe_reference_list.currentCandidate()

    def _emitAnnotateYoloeReference(self):
        """Annotate the highlighted YOLO-E reference."""
        candidate = self._currentYoloeReference()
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
        if self._isRemoteMode():
            self.refreshYoloeStatus()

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
