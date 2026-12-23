"""The Auto Annotate dialog: one page per model, one shared device row."""

from typing import List

from PySide6.QtWidgets import (
    QApplication, QDialog, QVBoxLayout, QLabel, QPushButton, QComboBox,
    QTabWidget, QProgressBar, QHBoxLayout, QFrame, QLineEdit, QWidget,
    QMessageBox, QSpinBox, QDoubleSpinBox, QCheckBox, QScrollArea,
)
from PySide6.QtCore import QSettings, QThread, Signal, Slot
from annotation_engine.services.device import (
    DEVICE_AUTO, DEVICE_REMOTE, describe_device, is_remote_device, list_devices,
)
from annotation_engine.services.remote_inference import (
    DEFAULT_MAX_IMAGE_SIDE, DEFAULT_MAX_IN_FLIGHT, MAX_BATCH_SIZE,
    MAX_IN_FLIGHT_LIMIT, REMOTE_BATCH_SIZE_SETTING_KEY,
    REMOTE_FAST_SIZE_SETTING_KEY, REMOTE_FP16_SETTING_KEY,
    REMOTE_MAX_IN_FLIGHT_SETTING_KEY, REMOTE_PREFETCH_SETTING_KEY,
    REMOTE_TOKEN_SETTING_KEY, REMOTE_URL_SETTING_KEY, RemoteConfig,
    RemoteConfigError, RemoteInferenceClient, normalize_server_url,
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


# Health probes outlive the dialog when the user closes it mid-request, so the
# running QThread objects are kept alive here until their finished signal fires.
_ACTIVE_HEALTH_PROBES = set()

# Defaults for the remote performance controls (kept conservative).
DEFAULT_REMOTE_BATCH_SIZE = MAX_BATCH_SIZE
DEFAULT_REMOTE_PREFETCH = 2
DEFAULT_REMOTE_FAST_SIZE = DEFAULT_MAX_IMAGE_SIDE
DEFAULT_REMOTE_FP16 = False

# Keep the dialog frame away from the desktop edges so the title bar and the
# bottom close button stay reachable on short or DPI-scaled screens.
SCREEN_EDGE_MARGIN = 16
MIN_DIALOG_HEIGHT = 480


class _RemoteHealthProbe(QThread):
    """Run ``GET /health`` off the UI thread with short, non-retrying timeouts."""

    succeeded = Signal(dict)
    failed = Signal(str)

    def __init__(self, config: RemoteConfig, parent=None):
        super().__init__(parent)
        self._probe_config = config
        self.test_url = config.url
        self.test_token = config.token

    def run(self):
        client = None
        try:
            client = RemoteInferenceClient(self._probe_config)
            payload = client.health()
        except Exception as exc:
            self.failed.emit(str(exc))
            return
        finally:
            if client is not None:
                client.close()
        self.succeeded.emit(payload)


def _release_health_probe(probe):
    _ACTIVE_HEALTH_PROBES.discard(probe)
    probe.deleteLater()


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
        self._remote_health_probe = None
        self._remote_health_info = None
        self._remote_encryption_cache = None
        
        self.setWindowTitle("Auto Annotate")
        self.setModal(True)
        self.resize(800, 680)
        self.setMinimumSize(640, MIN_DIALOG_HEIGHT)
        self._height_before_expand = None
        self._screen_fit_applied = False
        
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

        # The body scrolls when the window is smaller than its content (for
        # example after expanding Advanced performance on a short/scaled
        # screen).  Progress and the Close row stay outside the scroll area
        # so they are always reachable.
        self.content_scroll = QScrollArea()
        self.content_scroll.setWidgetResizable(True)
        self.content_scroll.setFrameShape(QFrame.NoFrame)
        content = QWidget()
        self.content_layout = QVBoxLayout(content)
        self.content_layout.setContentsMargins(0, 0, 0, 0)

        tabs = QTabWidget()
        self.tabs = tabs

        self.buildGroundingDinoTab(tabs)
        self.buildPromptObbTab(tabs)
        self.buildYoloeTab(tabs)
        self.buildMobileSamTab(tabs)
        self.buildYoloTab(tabs)
        self.buildKeypointsTab(tabs)

        self.content_layout.addWidget(tabs, 1)

        # One device selector for every tab: the services share the hardware.
        self.setupDeviceRow(self.content_layout)
        self.content_scroll.setWidget(content)
        layout.addWidget(self.content_scroll, 1)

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

    def showEvent(self, event):
        """Fit the initially requested size into the available screen."""
        super().showEvent(event)
        if not self._screen_fit_applied:
            self._screen_fit_applied = True
            self._fit_to_screen()

    def _screen_available_geometry(self):
        screen = self.screen() or QApplication.primaryScreen()
        return screen.availableGeometry() if screen is not None else None

    def _frame_extras(self):
        """Return the window-manager frame overhead around the client area."""
        frame = self.frameGeometry()
        return (
            max(0, frame.width() - self.width()),
            max(0, frame.height() - self.height()),
        )

    def _max_client_size(self):
        avail = self._screen_available_geometry()
        if avail is None:
            return None
        extra_w, extra_h = self._frame_extras()
        max_w = max(200, avail.width() - extra_w - 2 * SCREEN_EDGE_MARGIN)
        max_h = max(
            MIN_DIALOG_HEIGHT,
            avail.height() - extra_h - 2 * SCREEN_EDGE_MARGIN,
        )
        return max_w, max_h

    def _keep_on_screen(self):
        """Shift the window so its frame stays inside the available screen."""
        avail = self._screen_available_geometry()
        if avail is None or not self.isVisible():
            return
        frame = self.frameGeometry()
        dx = 0
        dy = 0
        left = avail.left() + SCREEN_EDGE_MARGIN
        top = avail.top() + SCREEN_EDGE_MARGIN
        right = avail.right() - SCREEN_EDGE_MARGIN
        bottom = avail.bottom() - SCREEN_EDGE_MARGIN
        if frame.right() > right:
            dx = right - frame.right()
        if frame.left() + dx < left:
            dx = left - frame.left()
        if frame.bottom() > bottom:
            dy = bottom - frame.bottom()
        if frame.top() + dy < top:
            dy = top - frame.top()
        if dx or dy:
            self.move(self.x() + dx, self.y() + dy)

    def _fit_to_screen(self):
        """Clamp the dialog height to the screen, allowing body scrolling."""
        limits = self._max_client_size()
        if limits is not None:
            max_w, max_h = limits
            target_w = min(self.width(), max_w)
            target_h = max(
                min(self.height(), max_h), MIN_DIALOG_HEIGHT
            )
            if self.width() != target_w or self.height() != target_h:
                self.resize(target_w, target_h)
        self._keep_on_screen()

    def _preferred_dialog_height(self):
        """Height that fits the whole body without scrolling, plus chrome."""
        self.content_layout.activate()
        self.layout().activate()
        viewport_h = self.content_scroll.viewport().height()
        overhead = max(0, self.height() - viewport_h) if viewport_h else 0
        return overhead + self.content_layout.sizeHint().height()

    def _grow_for_content(self):
        """Grow to avoid a scrollbar when the screen has room for it."""
        if not self.isVisible():
            return
        desired = self._preferred_dialog_height()
        if desired <= self.height():
            return
        limits = self._max_client_size()
        max_h = limits[1] if limits is not None else desired
        min_h = max(self.minimumSizeHint().height(), MIN_DIALOG_HEIGHT)
        target = int(max(min_h, min(desired, max_h)))
        if target != self.height():
            self.resize(self.width(), target)
            self._keep_on_screen()

    def _onAdvancedToggled(self, checked):
        """Show the advanced controls and grow only while the screen allows."""
        content_layout = self.content_layout
        content_layout.activate()
        before = content_layout.minimumSize().height()
        self.remote_advanced_panel.setVisible(bool(checked))
        if not self.isVisible():
            return
        content_layout.activate()
        self.layout().activate()
        after = content_layout.minimumSize().height()
        delta = max(0, after - before)

        if checked:
            if self._height_before_expand is None:
                self._height_before_expand = self.height()
            desired = max(
                self.height() + delta, self._preferred_dialog_height()
            )
        else:
            previous = self._height_before_expand
            self._height_before_expand = None
            desired = (
                previous if previous is not None
                else self._preferred_dialog_height()
            )

        limits = self._max_client_size()
        max_h = limits[1] if limits is not None else desired
        min_h = max(self.minimumSizeHint().height(), MIN_DIALOG_HEIGHT)
        target = int(max(min_h, min(desired, max_h)))
        if target != self.height():
            self.resize(self.width(), target)
        self._keep_on_screen()


    def setupDeviceRow(self, layout: QVBoxLayout):
        """Add the shared device selector and the remote connection panel."""
        container = QFrame()
        container_layout = QVBoxLayout(container)
        container_layout.setContentsMargins(0, 4, 0, 4)
        container_layout.setSpacing(6)

        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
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
        container_layout.addLayout(row)

        self.remote_panel = self._buildRemotePanel()
        container_layout.addWidget(self.remote_panel)
        layout.addWidget(container)

        self.restoreDevicePreference()
        self._restoreRemoteFields()
        self.device_combo.currentIndexChanged.connect(self._onDeviceChanged)
        self._onDeviceChanged()

    # ------------------------------------------------------------- remote UI

    def _buildRemotePanel(self) -> QWidget:
        """Build the URL/token/Test Connection row shown in remote mode."""
        panel = QFrame()
        grid = QVBoxLayout(panel)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(4)

        url_row = QHBoxLayout()
        url_row.setContentsMargins(0, 0, 0, 0)
        url_row.addWidget(QLabel("Server URL:"))
        self.remote_url_edit = QLineEdit()
        self.remote_url_edit.setPlaceholderText(
            "https://your-colab-tunnel.trycloudflare.com"
        )
        self.remote_url_edit.editingFinished.connect(self._saveRemoteFields)
        self.remote_url_edit.textChanged.connect(self._onRemoteFieldsEdited)
        url_row.addWidget(self.remote_url_edit, 1)
        grid.addLayout(url_row)

        token_row = QHBoxLayout()
        token_row.setContentsMargins(0, 0, 0, 0)
        token_row.addWidget(QLabel("API Token:"))
        self.remote_token_edit = QLineEdit()
        self.remote_token_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.remote_token_edit.setPlaceholderText(
            "Bearer token printed by the worker notebook"
        )
        self.remote_token_edit.editingFinished.connect(self._saveRemoteFields)
        self.remote_token_edit.textChanged.connect(self._onRemoteFieldsEdited)
        token_row.addWidget(self.remote_token_edit, 1)
        self.remote_token_toggle = QPushButton("Show")
        self.remote_token_toggle.setCheckable(True)
        self.remote_token_toggle.setToolTip("Show or hide the API token")
        self.remote_token_toggle.toggled.connect(
            self._toggleRemoteTokenVisibility
        )
        token_row.addWidget(self.remote_token_toggle)
        grid.addLayout(token_row)

        self.remote_performance_panel = self._buildRemotePerformancePanel()
        grid.addWidget(self.remote_performance_panel)

        action_row = QHBoxLayout()
        action_row.setContentsMargins(0, 0, 0, 0)
        self.remote_test_btn = QPushButton("Test Connection")
        self.remote_test_btn.clicked.connect(
            self._startRemoteConnectionTest
        )
        action_row.addWidget(self.remote_test_btn)
        self.remote_config_status = QLabel("")
        set_role(self.remote_config_status, "muted")
        self.remote_config_status.setWordWrap(True)
        action_row.addWidget(self.remote_config_status, 1)
        grid.addLayout(action_row)

        panel.setVisible(False)
        return panel

    def _buildRemotePerformancePanel(self) -> QWidget:
        """Build advanced remote performance controls (hidden by default)."""
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        self.remote_advanced_toggle = QPushButton("Advanced performance")
        self.remote_advanced_toggle.setCheckable(True)
        self.remote_advanced_toggle.setToolTip(
            "Show remote batch, prefetch and precision controls"
        )
        layout.addWidget(self.remote_advanced_toggle)

        self.remote_advanced_panel = QWidget()
        form = QVBoxLayout(self.remote_advanced_panel)
        form.setContentsMargins(12, 0, 0, 0)
        form.setSpacing(4)

        batch_row = QHBoxLayout()
        batch_row.addWidget(QLabel("Batch size:"))
        self.remote_batch_size_spin = QSpinBox()
        self.remote_batch_size_spin.setRange(1, MAX_BATCH_SIZE)
        self.remote_batch_size_spin.setValue(DEFAULT_REMOTE_BATCH_SIZE)
        self.remote_batch_size_spin.setToolTip(
            "Images sent per remote batch request"
        )
        batch_row.addWidget(self.remote_batch_size_spin)
        form.addLayout(batch_row)

        prefetch_row = QHBoxLayout()
        prefetch_row.addWidget(QLabel("Prefetch images:"))
        self.remote_prefetch_spin = QSpinBox()
        self.remote_prefetch_spin.setRange(0, 4)
        self.remote_prefetch_spin.setValue(DEFAULT_REMOTE_PREFETCH)
        self.remote_prefetch_spin.setToolTip(
            "Prepare up to this many images ahead on the background encoder"
        )
        prefetch_row.addWidget(self.remote_prefetch_spin)
        form.addLayout(prefetch_row)

        inflight_row = QHBoxLayout()
        inflight_row.addWidget(QLabel("Concurrent requests:"))
        self.remote_inflight_spin = QSpinBox()
        self.remote_inflight_spin.setRange(1, MAX_IN_FLIGHT_LIMIT)
        self.remote_inflight_spin.setValue(DEFAULT_MAX_IN_FLIGHT)
        self.remote_inflight_spin.setToolTip(
            "Requests in flight; keep at 1 unless the worker is configured "
            "for GPU concurrency"
        )
        inflight_row.addWidget(self.remote_inflight_spin)
        form.addLayout(inflight_row)

        size_row = QHBoxLayout()
        size_row.addWidget(QLabel("Upload max side (px):"))
        self.remote_size_spin = QSpinBox()
        self.remote_size_spin.setRange(256, 2048)
        self.remote_size_spin.setSingleStep(64)
        self.remote_size_spin.setValue(DEFAULT_REMOTE_FAST_SIZE)
        self.remote_size_spin.setToolTip(
            "Longest side of the JPEG sent to the worker; smaller is faster"
        )
        size_row.addWidget(self.remote_size_spin)
        form.addLayout(size_row)

        self.remote_fp16_check = QCheckBox(
            "Request FP16/AMP on the remote worker (if supported)"
        )
        self.remote_fp16_check.setChecked(DEFAULT_REMOTE_FP16)
        self.remote_fp16_check.setToolTip(
            "Sends use_amp to the worker; ignored if the worker/model "
            "does not support it"
        )
        form.addWidget(self.remote_fp16_check)

        layout.addWidget(self.remote_advanced_panel)
        self.remote_advanced_toggle.toggled.connect(
            self._onAdvancedToggled
        )
        self.remote_advanced_panel.setVisible(False)
        return panel

    def _restoreRemoteFields(self):
        settings = QSettings()
        self.remote_url_edit.blockSignals(True)
        self.remote_url_edit.setText(
            str(settings.value(REMOTE_URL_SETTING_KEY, "") or "")
        )
        self.remote_url_edit.blockSignals(False)
        token = self._decryptRemoteToken(
            str(settings.value(REMOTE_TOKEN_SETTING_KEY, "") or "")
        )
        self.remote_token_edit.blockSignals(True)
        self.remote_token_edit.setText(token)
        self.remote_token_edit.blockSignals(False)
        self._restoreRemotePerformance()

    def _restoreRemotePerformance(self):
        """Restore remote performance controls from QSettings."""
        if not hasattr(self, "remote_batch_size_spin"):
            return
        settings = QSettings()

        def _int(key, default, low, high):
            try:
                value = int(settings.value(key, default))
            except (TypeError, ValueError):
                value = default
            return max(low, min(high, value))

        self.remote_batch_size_spin.setValue(_int(
            REMOTE_BATCH_SIZE_SETTING_KEY, DEFAULT_REMOTE_BATCH_SIZE,
            1, MAX_BATCH_SIZE,
        ))
        self.remote_prefetch_spin.setValue(_int(
            REMOTE_PREFETCH_SETTING_KEY, DEFAULT_REMOTE_PREFETCH, 0, 4,
        ))
        self.remote_inflight_spin.setValue(_int(
            REMOTE_MAX_IN_FLIGHT_SETTING_KEY, DEFAULT_MAX_IN_FLIGHT,
            1, MAX_IN_FLIGHT_LIMIT,
        ))
        self.remote_size_spin.setValue(_int(
            REMOTE_FAST_SIZE_SETTING_KEY, DEFAULT_REMOTE_FAST_SIZE,
            256, 2048,
        ))
        raw_fp16 = str(
            settings.value(REMOTE_FP16_SETTING_KEY, "")
        ).strip().lower()
        self.remote_fp16_check.setChecked(raw_fp16 in ("1", "true", "yes"))

    def _saveRemotePerformance(self, *args):
        """Persist remote performance controls to QSettings."""
        if not hasattr(self, "remote_batch_size_spin"):
            return
        settings = QSettings()
        settings.setValue(
            REMOTE_BATCH_SIZE_SETTING_KEY,
            int(self.remote_batch_size_spin.value()),
        )
        settings.setValue(
            REMOTE_PREFETCH_SETTING_KEY,
            int(self.remote_prefetch_spin.value()),
        )
        settings.setValue(
            REMOTE_MAX_IN_FLIGHT_SETTING_KEY,
            int(self.remote_inflight_spin.value()),
        )
        settings.setValue(
            REMOTE_FAST_SIZE_SETTING_KEY,
            int(self.remote_size_spin.value()),
        )
        settings.setValue(
            REMOTE_FP16_SETTING_KEY,
            "1" if self.remote_fp16_check.isChecked() else "0",
        )

    def remotePerformanceSettings(self) -> dict:
        """Current remote performance settings (for payloads/tests)."""
        return {
            "batch_size": int(getattr(
                self, "remote_batch_size_spin", None
            ) and self.remote_batch_size_spin.value()
                or DEFAULT_REMOTE_BATCH_SIZE),
            "prefetch": int(getattr(
                self, "remote_prefetch_spin", None
            ) and self.remote_prefetch_spin.value()
                or DEFAULT_REMOTE_PREFETCH),
            "max_in_flight": int(getattr(
                self, "remote_inflight_spin", None
            ) and self.remote_inflight_spin.value()
                or DEFAULT_MAX_IN_FLIGHT),
            "max_image_side": int(getattr(
                self, "remote_size_spin", None
            ) and self.remote_size_spin.value()
                or DEFAULT_REMOTE_FAST_SIZE),
            "use_amp": bool(
                getattr(self, "remote_fp16_check", None)
                and self.remote_fp16_check.isChecked()
            ),
        }

    def _remoteEncryption(self):
        if self._remote_encryption_cache is not None:
            return self._remote_encryption_cache
        parent = self.parent()
        encryption = getattr(parent, "encryption", None)
        if encryption is None:
            from annotation_engine.utils.encryption import EncryptionManager

            encryption = EncryptionManager()
        self._remote_encryption_cache = encryption
        return encryption

    def _decryptRemoteToken(self, raw: str) -> str:
        if not raw:
            return ""
        try:
            return self._remoteEncryption().decrypt(raw)
        except Exception:
            return ""

    def _saveRemoteFields(self, *args):
        """Persist the URL and the encrypted token to QSettings."""
        if not hasattr(self, "remote_url_edit"):
            return
        settings = QSettings()
        url = self.remote_url_edit.text().strip()
        settings.setValue(REMOTE_URL_SETTING_KEY, url)
        token = self.remote_token_edit.text().strip()
        try:
            encrypted = (
                self._remoteEncryption().encrypt(token) if token else ""
            )
        except Exception:
            # Never write a plaintext token if encryption fails.
            encrypted = ""
        settings.setValue(REMOTE_TOKEN_SETTING_KEY, encrypted)

    def _toggleRemoteTokenVisibility(self, visible: bool):
        if visible:
            self.remote_token_edit.setEchoMode(QLineEdit.EchoMode.Normal)
            self.remote_token_toggle.setText("Hide")
        else:
            self.remote_token_edit.setEchoMode(QLineEdit.EchoMode.Password)
            self.remote_token_toggle.setText("Show")

    def _onRemoteFieldsEdited(self, *args):
        # Any edit invalidates the previous health result and detaches an
        # in-flight probe so its late answer cannot overwrite the new fields.
        if self._remote_health_probe is not None:
            self._remote_health_probe = None
            self.remote_test_btn.setEnabled(True)
        self._remote_health_info = None
        self._refreshRemotePresentation()

    def _remoteHealthSummary(self, payload: dict) -> str:
        gpu = str(payload.get("gpu_name") or "Remote GPU")
        vram = payload.get("vram_gb")
        try:
            vram_value = float(vram) if vram is not None else None
        except (TypeError, ValueError):
            vram_value = None
        if vram_value and vram_value > 0:
            return f"Connected: {gpu} ({vram_value:.1f} GB)"
        return f"Connected: {gpu}"

    def _refreshRemotePresentation(self):
        """Update the detail label and URL/token readiness text."""
        if not hasattr(self, "remote_url_edit"):
            return
        remote = is_remote_device(self.selectedDevice())
        if not remote:
            self.remote_panel.setVisible(False)
            self.device_detail.setText(describe_device(self.selectedDevice()))
            return

        self.remote_panel.setVisible(True)
        if hasattr(self, "remote_performance_panel"):
            self.remote_performance_panel.setVisible(True)
        url = self.remote_url_edit.text().strip()
        token = self.remote_token_edit.text().strip()
        if self._remote_health_info:
            self.device_detail.setText(
                self._remoteHealthSummary(self._remote_health_info)
            )
            set_role(self.device_detail, "success")
        elif not url:
            self.device_detail.setText("Remote GPU — enter a server URL")
            set_role(self.device_detail, "warning")
        else:
            self.device_detail.setText("Remote GPU (Colab / API)")
            set_role(self.device_detail, "muted")

        parts = [
            f"URL: {'set' if url else 'missing'}",
            f"Token: {'set' if token else 'missing'}",
        ]
        self.remote_config_status.setText(" · ".join(parts))
        if not url:
            set_role(self.remote_config_status, "warning")
        elif token:
            set_role(self.remote_config_status, "muted")
        else:
            set_role(self.remote_config_status, "muted")
        self._grow_for_content()

    def _probeRemoteConfig(self) -> RemoteConfig:
        """Validate the fields and return a short-timeout probe config."""
        url = normalize_server_url(self.remote_url_edit.text())
        token = self.remote_token_edit.text().strip()
        if "\r" in token or "\n" in token:
            raise RemoteConfigError("API token must not contain line breaks.")
        return RemoteConfig(
            url=url,
            token=token,
            connect_timeout=5.0,
            read_timeout=20.0,
            write_timeout=10.0,
            pool_timeout=5.0,
            max_retries=0,
            retry_backoff_s=0.0,
        )

    def _startRemoteConnectionTest(self, *args):
        """Call ``GET /health`` off the UI thread without blocking the dialog."""
        if self._remote_health_probe is not None:
            return
        try:
            config = self._probeRemoteConfig()
        except RemoteConfigError as exc:
            self._remote_health_info = None
            self.remote_test_btn.setEnabled(True)
            self.device_detail.setText(f"Connection failed: {exc}")
            set_role(self.device_detail, "warning")
            return

        self._saveRemoteFields()
        self._remote_health_info = None
        self.remote_test_btn.setEnabled(False)
        self.remote_config_status.setText("Testing connection…")
        set_role(self.remote_config_status, "muted")

        probe = _RemoteHealthProbe(config)
        self._remote_health_probe = probe
        _ACTIVE_HEALTH_PROBES.add(probe)
        probe.succeeded.connect(
            lambda payload, p=probe: self._onRemoteHealthOk(payload, p)
        )
        probe.failed.connect(
            lambda message, p=probe: self._onRemoteHealthFailed(message, p)
        )
        probe.finished.connect(
            lambda p=probe: _release_health_probe(p)
        )
        probe.start()

    def _probeIsCurrent(self, probe) -> bool:
        try:
            current_url = normalize_server_url(self.remote_url_edit.text())
        except RemoteConfigError:
            current_url = None
        return (
            self._remote_health_probe is probe
            and probe.test_url == current_url
            and probe.test_token == self.remote_token_edit.text().strip()
        )

    def _onRemoteHealthOk(self, payload: dict, probe=None):
        if probe is not None and not self._probeIsCurrent(probe):
            return
        self._remote_health_probe = None
        self._remote_health_info = payload
        self.remote_test_btn.setEnabled(True)
        self._refreshRemotePresentation()

    def _onRemoteHealthFailed(self, message: str, probe=None):
        if probe is not None and not self._probeIsCurrent(probe):
            return
        self._remote_health_probe = None
        self._remote_health_info = None
        self.remote_test_btn.setEnabled(True)
        self._refreshRemotePresentation()
        if is_remote_device(self.selectedDevice()):
            self.device_detail.setText(f"Connection failed: {message}")
            set_role(self.device_detail, "warning")

    def restoreDevicePreference(self):
        """Select the device saved by a previous session."""
        saved = QSettings().value(DEVICE_SETTING_KEY, DEVICE_AUTO)
        index = self.device_combo.findData(saved)
        self.device_combo.setCurrentIndex(max(index, 0))

    def selectedDevice(self) -> str:
        """The device preference id currently chosen."""
        return self.device_combo.currentData() or DEVICE_AUTO

    def _isRemoteMode(self) -> bool:
        """Whether the shared device selector currently points at remote GPU."""
        combo = getattr(self, "device_combo", None)
        if combo is None:
            return False
        return is_remote_device(combo.currentData() or DEVICE_AUTO)

    def _warnRemoteUrlMissing(self, title: str) -> bool:
        """Show a warning when remote mode has no server URL.

        Returns whether the missing URL blocked the action. Tab run handlers
        call this before emitting their run signal so a job is never launched
        with an empty remote endpoint.
        """
        if not self._isRemoteMode():
            return False
        edit = getattr(self, "remote_url_edit", None)
        if edit is not None and edit.text().strip():
            return False
        QMessageBox.warning(
            self, title,
            "Enter the Remote GPU server URL in the shared Device row "
            "before running.",
        )
        return True

    def _refreshDeviceDependentStates(self):
        """Re-evaluate every tab's readiness after a device-mode switch."""
        for name in (
            "refreshGroundingDinoStatus",
            "refreshModelStatus",
            "refreshYoloeStatus",
            "refreshYoloStatus",
            "_updatePromptObbRunState",
            "_updateYoloeRunState",
            "_updateKeypointRunState",
        ):
            method = getattr(self, name, None)
            if callable(method):
                try:
                    method()
                except Exception:
                    pass

    def _onDeviceChanged(self, *args):
        """Persist the choice and refresh remote panel + tab readiness."""
        preference = self.selectedDevice()
        QSettings().setValue(DEVICE_SETTING_KEY, preference)
        self._refreshRemotePresentation()
        if is_remote_device(preference):
            set_role(self.device_detail, "muted")
        self._refreshDeviceDependentStates()

    def _payload(self, extra: dict) -> dict:
        """Attach the shared device choice and remote settings to options."""
        device = self.selectedDevice()
        payload = {**extra, 'device': device}
        if is_remote_device(device):
            self._saveRemoteFields()
            self._saveRemotePerformance()
            payload['remote_url'] = self.remote_url_edit.text().strip()
            payload['remote_token'] = self.remote_token_edit.text().strip()
            payload.update(self.remotePerformanceSettings())
        return payload

    def done(self, result):
        """Persist remote connection fields when the dialog closes."""
        self._saveRemoteFields()
        self._saveRemotePerformance()
        super().done(result)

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

    def updateScopeCounts(self):
        """Refresh shape-based scope counts for the tabs that offer them."""
        self.updateGroundingDinoScopeCount()
        self.updateYoloScopeCount()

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
