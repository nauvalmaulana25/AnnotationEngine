"""YOLO tab: run a local Ultralytics checkpoint over a label subset."""

import os
from pathlib import Path
from typing import List
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QVBoxLayout, QFormLayout, QLabel, QPushButton, QComboBox, QDoubleSpinBox,
    QWidget, QHBoxLayout, QCheckBox, QMessageBox, QFrame, QScrollArea,
    QFileDialog,
)
from annotation_engine.core.database import (
    clear_engine_done, engine_done_ids, get_resumable_engine_run,
    update_engine_run, unannotated_image_ids,
)
from annotation_engine.services.model_manager import (
    YOLO_PRESET_URLS, list_yolo_models, yolo_model_path,
)
from annotation_engine.services.yolo_service import yolo_engine_key
from annotation_engine.ui.theme import set_role
from .common import (
    LABEL_LIST_MAX_HEIGHT, YOLO_PERFORMANCE_KEY, YOLO_SCOPE_ALL,
    YOLO_SCOPE_CURRENT, YOLO_SCOPE_SELECTED, YOLO_SCOPE_UNANNOTATED,
)
from .performance import PerformancePreset


class YoloTabMixin:

    def buildYoloTab(self, tabs):
        """Build the YOLO page and register it."""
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
        set_role(self.yolo_task_label, "muted")
        yolo_layout.addRow("", self.yolo_task_label)
        
        self.yolo_model_status = QLabel("")
        set_role(self.yolo_model_status, "muted")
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
        set_role(self.yolo_label_summary, "muted")
        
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
        self._addScopeItem(
            self.yolo_scope, "Current image", YOLO_SCOPE_CURRENT
        )
        self._addScopeItem(
            self.yolo_scope, self._selectedImagesText(), YOLO_SCOPE_SELECTED,
            bool(self.selected_images),
        )
        self._addScopeItem(
            self.yolo_scope, self._yoloUnannotatedImagesText(),
            YOLO_SCOPE_UNANNOTATED,
        )
        self.yolo_scope.addItem("All project images", YOLO_SCOPE_ALL)
        yolo_layout.addRow("Images:", self.yolo_scope)

        self.yolo_performance = PerformancePreset(
            YOLO_PERFORMANCE_KEY,
            note=(
                "Low-spec mode runs at 416 px with at most 100 detections, "
                "caps CPU threads and releases the model after the run."
            ),
            locked_note=(
                "Low-spec mode is enforced on this machine (416 px, max 100 "
                "detections, CPU-safe, model released after the run)."
            ),
        )
        yolo_layout.addRow("Performance:", self.yolo_performance)

        self.yolo_remote_note = QLabel("")
        set_role(self.yolo_remote_note, "warning")
        self.yolo_remote_note.setWordWrap(True)
        self.yolo_remote_note.setVisible(False)
        yolo_layout.addRow("", self.yolo_remote_note)

        self.yolo_btn = QPushButton("Run YOLO")
        self.yolo_btn.setEnabled(False)
        self.yolo_btn.clicked.connect(self._emitRunYolo)
        yolo_layout.addRow(self.yolo_btn)
        
        tabs.addTab(yolo_tab, "YOLO")
        QTimer.singleShot(0, self._offerYoloResume)


    # ---------------------------------------------------------------- scopes

    def _yoloUnannotatedCount(self) -> int:
        """Images in this project that have no saved annotation shapes."""
        if self.project_id is None:
            return 0
        return len(unannotated_image_ids(self.project_id))

    def _yoloUnannotatedImagesText(self) -> str:
        if self.project_id is None:
            return "Unannotated images"
        return f"Unannotated images ({self._yoloUnannotatedCount()})"

    def updateYoloScopeCount(self):
        """Refresh the Unannotated scope label after a run or model change."""
        if not hasattr(self, "yolo_scope"):
            return
        index = self.yolo_scope.findData(YOLO_SCOPE_UNANNOTATED)
        if index >= 0:
            self.yolo_scope.setItemText(
                index, self._yoloUnannotatedImagesText()
            )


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
        self.updateYoloScopeCount()
        remote = self._isRemoteMode()
        if hasattr(self, "yolo_remote_note"):
            self.yolo_remote_note.setVisible(remote)
            if remote:
                self.yolo_remote_note.setText(
                    "Remote GPU is not supported for custom YOLO yet "
                    "(Phase 2). Custom YOLO runs locally."
                )
            else:
                self.yolo_remote_note.setText("")
        path = self._currentYoloModelPath()
        name = Path(path).name if path else ""
        if not path:
            self.yolo_model_status.setText("No checkpoint selected")
            set_role(self.yolo_model_status, "warning")
            self.yolo_download_btn.setVisible(False)
        elif Path(path).is_file():
            size_mb = Path(path).stat().st_size / (1024 * 1024)
            self.yolo_model_status.setText(
                f"Checkpoint ready ({size_mb:.1f} MB)"
            )
            set_role(self.yolo_model_status, "success")
            self.yolo_download_btn.setVisible(False)
        elif name in YOLO_PRESET_URLS:
            self.yolo_model_status.setText("Checkpoint not downloaded")
            set_role(self.yolo_model_status, "warning")
            self.yolo_download_btn.setVisible(True)
        else:
            self.yolo_model_status.setText(f"File not found: {path}")
            set_role(self.yolo_model_status, "warning")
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
            set_role(self.yolo_task_label, "warning")
            self.yolo_btn.setEnabled(False)
            return
        set_role(self.yolo_task_label, "muted")
        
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
            'low_spec': self.yolo_performance.isLowSpec(),
        }))

    # ---------------------------------------------------------------- resume

    def _offerYoloResume(self):
        """Offer to continue an interrupted YOLO run."""
        if self.project_id is None:
            return
        run = get_resumable_engine_run(self.project_id, "yolo")
        if not run:
            return
        config = run.get("config") or {}
        model_path = config.get("model_path") or ""
        done = engine_done_ids(self.project_id, yolo_engine_key(model_path))
        remaining = [
            i for i in run.get("image_order") or [] if i not in done
        ]
        total = run.get("total_count") or len(run.get("image_order") or [])

        if not remaining:
            # Everything finished before the interrupt was noticed.
            update_engine_run(run["id"], "completed")
            return

        box = QMessageBox(self)
        box.setWindowTitle("Resume YOLO")
        box.setIcon(QMessageBox.Question)
        box.setText(
            f"A previous YOLO run was interrupted — "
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
            self._startYoloResume(config)
            return
        if box.buttonRole(clicked) == QMessageBox.DestructiveRole:
            clear_engine_done(
                self.project_id, yolo_engine_key(model_path)
            )
            update_engine_run(run["id"], "cancelled")
            self.updateYoloScopeCount()
            return
        # Cancel: leave the checkpoint for a later resume.

    def _startYoloResume(self, config: dict):
        """Restore the saved run settings and ask the window to continue."""
        model_path = config.get("model_path") or ""
        if not model_path or not Path(model_path).is_file():
            QMessageBox.warning(
                self, "YOLO",
                "The checkpoint used by the interrupted run is missing.\n"
                "Download it again or choose Start over.",
            )
            return
        labels = [
            name for name in (config.get("labels") or []) if name
        ]
        if not labels:
            QMessageBox.warning(
                self, "YOLO",
                "The interrupted run has no saved labels. Start over "
                "to configure a new run.",
            )
            return

        index = self.yolo_model_combo.findData(model_path)
        if index < 0:
            self.yolo_model_combo.addItem(
                os.path.basename(model_path), model_path
            )
            index = self.yolo_model_combo.count() - 1
        self.yolo_model_combo.setCurrentIndex(index)
        self.refreshYoloStatus()

        conf = float(config.get("conf") or 0.25)
        iou = float(config.get("iou") or 0.45)
        low_spec = bool(config.get("low_spec"))
        self.yolo_conf.setValue(conf)
        self.yolo_iou.setValue(iou)
        self.yolo_performance.setLowSpec(low_spec)
        self.yolo_scope.setCurrentIndex(
            self.yolo_scope.findData(YOLO_SCOPE_UNANNOTATED)
        )
        self.runYolo.emit(self._payload({
            'model_path': model_path,
            'labels': labels,
            'conf': conf,
            'iou': iou,
            'scope': YOLO_SCOPE_UNANNOTATED,
            'image_ids': self.selected_images,
            'low_spec': low_spec,
            'resume': True,
        }))

    def setYoloRunning(self, running: bool):
        """Disable the YOLO controls while a load or run is in flight."""
        self.yolo_btn.setEnabled(not running and bool(self.yolo_label_boxes))
        self.yolo_load_btn.setEnabled(not running)
        self.yolo_browse_btn.setEnabled(not running)
        self.yolo_download_btn.setEnabled(not running)
        self.yolo_model_combo.setEnabled(not running)
        self.yolo_scope.setEnabled(not running)
        self.yolo_performance.setEnabled(not running)
