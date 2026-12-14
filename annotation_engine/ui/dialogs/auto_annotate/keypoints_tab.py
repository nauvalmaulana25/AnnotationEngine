"""Keypoints tab: localise objects, then transfer keypoints onto them."""

import os
from typing import List, Optional
from PySide6.QtWidgets import (
    QVBoxLayout, QFormLayout, QLabel, QLineEdit, QPushButton, QComboBox,
    QDoubleSpinBox, QWidget, QHBoxLayout, QSpinBox, QCheckBox, QMessageBox,
    QFileDialog,
)
from PySide6.QtCore import QSettings
from annotation_engine.services.model_manager import (
    list_yoloe_models, yoloe_model_status,
)
from annotation_engine.services.keypoint_references import (
    detect_keypoint_pairs, objects_for_prompts, objects_with_keypoints,
    reference_summary,
)
from annotation_engine.ui.theme import set_role
from .common import (
    KEYPOINT_SCOPE_SETTING_KEY, ReferenceListWidget, YOLO_SCOPE_ALL,
    reference_filter_button, scrollable_page, store_reference_ids,
)


class KeypointsTabMixin:

    def buildKeypointsTab(self, tabs):
        """Build the Keypoints page and register it."""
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
        set_role(self.keypoint_localizer_hint, "muted")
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
        set_role(self.keypoint_reference_status, "muted")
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
        set_role(self.keypoint_pair_hint, "muted")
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
        set_role(self.keypoint_status, "muted")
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

    def _onKeypointReferencesChanged(self):
        self._storeKeypointReferences()
        self._updateKeypointReferenceStatus()

    def _checkedKeypointReferences(self) -> List[dict]:
        """Reference dicts for every ticked keypoint reference."""
        return self.keypoint_reference_list.checkedCandidates()

    def _currentKeypointReference(self) -> Optional[dict]:
        return self.keypoint_reference_list.currentCandidate()

    def _emitAnnotateKeypointReference(self):
        """Annotate the highlighted keypoint reference."""
        candidate = self._currentKeypointReference()
        if candidate is None:
            return
        self.annotateReference.emit(int(candidate["image_id"]))
        self.reject()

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
